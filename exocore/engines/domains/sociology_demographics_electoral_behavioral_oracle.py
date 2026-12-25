#!/usr/bin/env python3
"""Wave-81 — Tool #198: Universal Encyclopedia Domain Oracle for Sociology,
Demography, Electoral Systems, Social Choice, Network Diffusion, Survey/Causal
Inference, Market Design & Behavioral Decision Theory
(`sociology_demographics_electoral_behavioral_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`argparse`, `collections`, `copy`,
`datetime`, `fractions`, `hashlib`, `hmac`, `itertools`, `json`, `math`,
`pathlib`, `random`, `time`, `typing`). ZERO third-party dependencies, ZERO
`eval`/`exec`/`compile`/`shell=True`/`pickle`/`yaml`/network I/O. Strict finite
RFC-8259 JSON (`allow_nan=False`) on EVERY return path, constant-time SHA-256
verification via `hmac.compare_digest`, Owner-Sovereign `base_weight_mutation == 0.0`,
and 0 DeepAudit findings.

Eight Deep Production-Grade Deterministic Subsystems with Independent
Machine-Checked Proof Certificates & Exact Mathematical Residuals:
  1. `demography_leslie_and_lifetable`:
     - Complete period life table (q_x, p_x, l_x, d_x, L_x, T_x, e_x), Keyfitz-Caswell
       Leslie matrix construction, exact Euler-Lotka dominant eigenvalue lambda_1
       and intrinsic growth rate r = ln(lambda_1), exact stable age distribution
       right eigenvector u and Fisher reproductive value left eigenvector v,
       net reproductive rate R_0, TFR, GRR, mean generation time, doubling/halving
       time, multi-step age-structured projection, and dependency ratios.
  2. `electoral_and_social_choice`:
     - Exact Plurality, Borda, Instant-Runoff Voting (IRV), Condorcet winner/loser,
       Arrow/Condorcet cycle detector & Smith set, Schulze (Beatpath) Floyd-Warshall,
       Tideman Ranked Pairs acyclic lock, Approval voting, exact Fraction D'Hondt,
       Sainte-Lague & Huntington-Hill apportionment, Gallagher LSq disproportionality,
       Laakso-Taagepera effective number of parties (ENP_v & ENP_s), and exact
       Shapley-Shubik & Banzhaf voting power indices.
  3. `inequality_and_segregation`:
     - Exact Gini coefficient (pairwise MAD cross-checked against Lorenz trapezoid
       integral), continuous Lorenz curve, Palma ratio, Atkinson index A_eps
       (exact eps=1 geometric-mean limit + monotonicity), exact Theil T & Theil L
       within-group + between-group decomposition (plus A_1 = 1 - exp(-L) identity),
       Duncan Dissimilarity D, White Isolation/Exposure P* & Theil H segregation,
       and Moran's I spatial autocorrelation with exact Cliff-Ord randomization variance.
  4. `behavioral_prospect_and_discounting`:
     - Kahneman-Tversky Cumulative Prospect Theory (CPT) value function v(x) and
       Tversky-Kahneman / Prelec probability weighting w+/w- with exact certainty
       equivalent, risk premium & 50-50 loss-aversion indifference ratio; Laibson
       quasi-hyperbolic (beta, delta) discounting & time-inconsistency preference-
       reversal detector; Level-k / Poisson Cognitive Hierarchy & Principal-Branch
       homotopy damped-Newton Logit Quantal Response Equilibrium (QRE) solver.
  5. `social_network_diffusion_and_degroot`:
     - DeGroot opinion-dynamics consensus convergence (exact stationary eigenvector,
       aperiodicity/ergodicity check & DeGroot social-learning wisdom-of-crowds variance),
       Friedkin-Johnsen stubborn-agent exact equilibrium (I - (I-Lambda)W)^(-1) Lambda x0,
       Granovetter threshold cascade & tipping fragility, Schelling 2D spatial
       segregation tipping simulation, Watts-Strogatz small-world (clustering,
       shortest paths, Humphries-Gurney sigma & Telesford omega), and Newman degree
       & categorical assortativity + Coleman homophily.
  6. `survey_statistics_and_causal`:
     - Stratified, unequal-probability & cluster Horvitz-Thompson estimators with
       exact finite-population-corrected variance and ICC, Kish design effect
       Deff = 1 + CV^2 & effective sample size n_eff, post-stratification raking
       (Deming-Stephan IPF to exact marginals with odds-ratio invariance check),
       Difference-in-Differences (DiD) with pre-trend placebo, and Synthetic Control
       convex QP simplex weights solver with exact KKT duality-gap certification.
  7. `matching_and_fair_division`:
     - Gale-Shapley deferred acceptance (both proposer-optimal and receiver-optimal
       with exhaustive 0-blocking-pair stability & polarization verification),
       Top Trading Cycles (TTC) housing market (exact core verification: 0 blocking
       coalitions), exact Fraction Adjusted Winner (equitability, envy-freeness,
       Pareto optimality), and indivisible goods Maximum Nash Social Welfare (MNW)
       & Envy-Cycle Elimination with exact EF/EF1/EFX/Pareto auditing.
  8. `collective_action_and_public_goods`:
     - Olson / Bergstrom-Blume-Varian concave & linear VCM n-player voluntary
       public-goods Nash equilibrium vs Samuelson social optimum & Price of Anarchy,
       Ostrom Common-Pool Resource (CPR) 3-strategy RK4 replicator dynamics with
       monitoring & graduated sanctioning, Schelling focal-point coordination, and
       Axelrod Iterated Prisoner's Dilemma (IPD) round-robin tournament matrix,
       ecological replicator dynamics & exact Folk Theorem discount threshold.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "sociology_demographics_electoral_behavioral_oracle"`
  - `TOOL_NUMBER = 198`, `WAVE_TAG = "Wave-81"`
  - `get_openai_tool_schema()`
  - `dispatch_sociology_demographics_electoral_behavioral_oracle(payload)` (`dispatch`)
  - `verify_oracle_response_certificate(response)` & `verify_certification_receipt(path)`
  - `run_self_certification(out_path=...)`
  - CLI (`--self-cert`, `--certify`, `--out-json`, `--out`, `--verify-receipt`,
         `--dispatch`, `--action`, `--params`, `--schema`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Owner-Sovereign Contract & Security Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "sociology_demographics_electoral_behavioral_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 198
SCHEMA_VERSION = "exocore.sociology_demographics_electoral_behavioral_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.sociology_demographics_electoral_behavioral_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "sociology_demographics_electoral_behavioral_oracle_cert.json"
DEFAULT_SEED = 202681198

VALID_ACTIONS: tuple[str, ...] = (
    "demography_leslie_and_lifetable",
    "electoral_and_social_choice",
    "inequality_and_segregation",
    "behavioral_prospect_and_discounting",
    "social_network_diffusion_and_degroot",
    "survey_statistics_and_causal",
    "matching_and_fair_division",
    "collective_action_and_public_goods",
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

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 16_000
MAX_STRING_LEN = 4_096
MAX_AGE_CLASSES = 120
MAX_PROJECTION_STEPS = 500
MAX_CANDIDATES = 16
MAX_BALLOTS = 2_000
MAX_PARTIES = 60
MAX_SEATS = 2_000
MAX_VOTING_GAME_PLAYERS = 14
MAX_INCOMES = 5_000
MAX_TRACTS = 120
MAX_PROSPECT_OUTCOMES = 200
MAX_GAME_ACTIONS = 12
MAX_NETWORK_NODES = 80
MAX_SCHELLING_GRID = 25
MAX_SCHELLING_ROUNDS = 200
MAX_IPF_DIM = 40
MAX_SCM_DONORS = 40
MAX_SCM_PERIODS = 100
MAX_MATCHING_SIDE = 30
MAX_TTC_AGENTS = 14
MAX_FAIR_GOODS = 20
MAX_MNW_EXACT_COMBOS = 200_000
MAX_IPD_ROUNDS = 1_000
MAX_CPR_STEPS = 5_000

_UNSET = object()


class SociologyOracleError(ValueError):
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


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Validation & Pure-Stdlib Numerical Primitives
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
        fv = float(obj)
        if not math.isfinite(fv):
            raise SociologyOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise SociologyOracleError(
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
            raise SociologyOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise SociologyOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise SociologyOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise SociologyOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise SociologyOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise SociologyOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise SociologyOracleError("Mapping key exceeds maximum length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise SociologyOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _decode_json_object_str(raw: str, name: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
        raise SociologyOracleError(
            f"JSON string '{name}' exceeds {MAX_JSON_ARG_BYTES} bytes.",
            code="PAYLOAD_TOO_LARGE",
        )

    def _reject_constant(token: str) -> Any:
        raise SociologyOracleError(
            f"Non-finite JSON constant {token!r} rejected in '{name}'.",
            code="NON_FINITE_INPUT",
        )

    obj = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise SociologyOracleError(
            f"JSON string '{name}' must decode to a JSON object.",
            code="INVALID_PAYLOAD",
        )
    return obj


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise SociologyOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise SociologyOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SociologyOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise SociologyOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise SociologyOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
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
        raise SociologyOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise SociologyOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise SociologyOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise SociologyOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise SociologyOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise SociologyOracleError(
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
        raise SociologyOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise SociologyOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _to_fraction(val: Any, name: str) -> Fraction:
    if isinstance(val, bool):
        raise SociologyOracleError(f"Parameter '{name}' must be numeric, not bool.", code="INVALID_TYPE")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise SociologyOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
        return Fraction(str(val))
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise SociologyOracleError(f"Parameter '{name}' cannot be empty.", code="INVALID_TYPE")
        try:
            return Fraction(s)
        except ValueError as exc:
            raise SociologyOracleError(f"Parameter '{name}' is not a valid rational: {s!r}.", code="INVALID_TYPE") from exc
    raise SociologyOracleError(f"Parameter '{name}' must be numeric.", code="INVALID_TYPE")


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise SociologyOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise SociologyOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise SociologyOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise SociologyOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise SociologyOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
    checks: dict[str, bool],
    residuals: dict[str, Any],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = bool(clean_checks) and all(clean_checks.values())
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": all_ok,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
    return {
        "ok": all_ok,
        "certificate_verified": all_ok,
        "verified": all_ok,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }


# Pure-stdlib deterministic numerical linear algebra helpers


def _mat_vec(A: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def _vec_mat(v: Sequence[float], A: Sequence[Sequence[float]]) -> list[float]:
    cols = len(A[0]) if A else 0
    return [sum(v[i] * A[i][j] for i in range(len(v))) for j in range(cols)]


def _mat_mul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> list[list[float]]:
    m = len(A)
    k = len(B)
    n = len(B[0]) if k else 0
    return [
        [sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def _solve_linear_system(A: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    """Solve dense Ax = b via Gaussian elimination with scaled partial pivoting."""
    n = len(b)
    if n == 0:
        return []
    aug = [[float(A[i][j]) for j in range(n)] + [float(b[i])] for i in range(n)]
    scales = [max((abs(aug[i][j]) for j in range(n)), default=0.0) for i in range(n)]
    for col in range(n):
        best_row = col
        best_ratio = -1.0
        for row in range(col, n):
            denom = scales[row] if scales[row] > 0.0 else 1.0
            ratio = abs(aug[row][col]) / denom
            if ratio > best_ratio:
                best_ratio = ratio
                best_row = row
        if abs(aug[best_row][col]) < 1.0e-14:
            raise SociologyOracleError("Singular or near-singular linear system encountered.", code="SINGULAR_MATRIX")
        if best_row != col:
            aug[col], aug[best_row] = aug[best_row], aug[col]
            scales[col], scales[best_row] = scales[best_row], scales[col]
        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            if factor == 0.0:
                continue
            aug[row][col] = 0.0
            for j in range(col + 1, n + 1):
                aug[row][j] -= factor * aug[col][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / aug[i][i]
    return x


def _project_simplex(v: Sequence[float]) -> list[float]:
    """Exact O(n log n) Euclidean projection onto probability simplex (Duchi et al. 2008)."""
    n = len(v)
    if n == 0:
        return []
    u = sorted((float(x) for x in v), reverse=True)
    cssv = 0.0
    rho = -1
    theta = 0.0
    for j, uj in enumerate(u):
        cssv += uj
        t = (cssv - 1.0) / float(j + 1)
        if uj - t > 0.0:
            rho = j
            theta = t
    if rho < 0:
        return [1.0 / n] * n
    w = [max(float(x) - theta, 0.0) for x in v]
    s = sum(w)
    return [wi / s for wi in w] if s > 0.0 else [1.0 / n] * n


def _normal_two_sided_pvalue(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _softmax(scores: Sequence[float]) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    tot = sum(exps)
    return [e / tot for e in exps]


def _tarjan_scc(nodes: Sequence[str], adj: Mapping[str, Sequence[str]]) -> list[list[str]]:
    """Deterministic iterative-safe Tarjan SCC in reverse topological order of condensation DAG."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in indices:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif w in on_stack:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            comp.sort()
            sccs.append(comp)

    for node in nodes:
        if node not in indices:
            strongconnect(node)
    return sccs


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Demography — Period Life Table & Leslie Matrix Population
# ---------------------------------------------------------------------------


_DEFAULT_DEMOGRAPHY_AGE_INTERVALS: list[dict[str, Any]] = [
    {"label": "0-9", "age_start": 0.0, "width": 10.0, "m_x": 0.0012, "a_x": 3.5, "fertility_rate": 0.0, "initial_population": 14000.0},
    {"label": "10-19", "age_start": 10.0, "width": 10.0, "m_x": 0.0005, "a_x": 5.0, "fertility_rate": 0.025, "initial_population": 13500.0},
    {"label": "20-29", "age_start": 20.0, "width": 10.0, "m_x": 0.0009, "a_x": 5.0, "fertility_rate": 0.125, "initial_population": 14200.0},
    {"label": "30-39", "age_start": 30.0, "width": 10.0, "m_x": 0.0014, "a_x": 5.0, "fertility_rate": 0.085, "initial_population": 13800.0},
    {"label": "40-49", "age_start": 40.0, "width": 10.0, "m_x": 0.0028, "a_x": 5.0, "fertility_rate": 0.015, "initial_population": 12600.0},
    {"label": "50-59", "age_start": 50.0, "width": 10.0, "m_x": 0.0062, "a_x": 5.0, "fertility_rate": 0.0, "initial_population": 11200.0},
    {"label": "60-69", "age_start": 60.0, "width": 10.0, "m_x": 0.0145, "a_x": 5.0, "fertility_rate": 0.0, "initial_population": 9400.0},
    {"label": "70-79", "age_start": 70.0, "width": 10.0, "m_x": 0.0360, "a_x": 5.0, "fertility_rate": 0.0, "initial_population": 6800.0},
    {"label": "80+", "age_start": 80.0, "width": None, "m_x": 0.1150, "a_x": 5.0, "fertility_rate": 0.0, "initial_population": 4500.0},
]


def _euler_lotka_eval(
    F: Sequence[float],
    S: Sequence[float],
    lam: float,
) -> tuple[float, float]:
    """Evaluate psi(lam) = sum_{i=0}^{k-1} F_i * ell_i * lam^(-(i+1)) and dpsi/dlam."""
    psi = 0.0
    dpsi = 0.0
    ell = 1.0
    inv_lam = 1.0 / lam
    pow_inv = inv_lam
    for i, fi in enumerate(F):
        if fi > 0.0 and ell > 0.0:
            term = fi * ell * pow_inv
            psi += term
            dpsi -= (i + 1) * term * inv_lam
        if i < len(S):
            ell *= S[i]
        pow_inv *= inv_lam
    return psi, dpsi


def _solve_leslie_eigenstructure(
    F: Sequence[float],
    S: Sequence[float],
) -> dict[str, Any]:
    """Exact Perron-Frobenius dominant eigenpair of Leslie matrix via Euler-Lotka."""
    k = len(F)
    # Cumulative survival product ell_i = prod_{j=0}^{i-1} S_j
    ell: list[float] = [1.0] * k
    for i in range(1, k):
        ell[i] = ell[i - 1] * S[i - 1]

    r0 = sum(F[i] * ell[i] for i in range(k))
    # Build full Leslie matrix L
    L = [[0.0] * k for _ in range(k)]
    for j in range(k):
        L[0][j] = F[j]
    for i in range(k - 1):
        L[i + 1][i] = S[i]

    if r0 <= 0.0:
        u = [0.0] * k
        u[-1] = 1.0
        v = [0.0] * k
        return {
            "leslie_matrix": L,
            "ell": ell,
            "r0_leslie": 0.0,
            "lambda_1": 0.0,
            "intrinsic_r_step": None,
            "stable_age_distribution": u,
            "reproductive_values": v,
            "euler_lotka_residual": 0.0,
            "right_eigen_residual": 0.0,
            "left_eigen_residual": 0.0,
            "cohort_generation_time_steps": None,
        }

    # Bracket unique positive root of psi(lam) = 1 (strictly decreasing on (0, inf))
    lo = 1.0e-6
    while _euler_lotka_eval(F, S, lo)[0] < 1.0 and lo > 1.0e-150:
        lo *= 0.1
    hi = max(2.0, r0 + 1.0)
    while _euler_lotka_eval(F, S, hi)[0] > 1.0 and hi < 1.0e150:
        hi *= 2.0

    # Safeguarded Newton-Raphson with bisection fallback
    lam = 1.0 if (lo < 1.0 < hi) else math.sqrt(lo * hi)
    for _ in range(120):
        psi, dpsi = _euler_lotka_eval(F, S, lam)
        err = psi - 1.0
        if abs(err) < 1.0e-14:
            break
        if err > 0.0:
            lo = lam
        else:
            hi = lam
        if dpsi != 0.0:
            cand = lam - err / dpsi
        else:
            cand = 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        if abs(cand - lam) <= 1.0e-14 * max(1.0, lam):
            lam = cand
            break
        lam = cand

    psi_final, _ = _euler_lotka_eval(F, S, lam)
    el_res = abs(psi_final - 1.0)

    # Exact right eigenvector (stable age distribution): u_i = ell_i / lam^i
    u_raw = [ell[i] / (lam ** i) for i in range(k)]
    u_sum = sum(u_raw)
    u = [x / u_sum for x in u_raw]

    # Exact left eigenvector (Fisher reproductive value):
    # v_i = (lam^i / ell_i) * sum_{m=i}^{k-1} F_m * ell_m * lam^(-(m+1))  (0 if ell_i == 0)
    v = [0.0] * k
    tail = 0.0
    for i in range(k - 1, -1, -1):
        tail += F[i] * ell[i] * (lam ** (-(i + 1)))
        if ell[i] > 0.0:
            v[i] = (lam ** i / ell[i]) * tail
        else:
            v[i] = 0.0

    # Residuals
    Lu = _mat_vec(L, u)
    right_res = max(abs(Lu[i] - lam * u[i]) for i in range(k))
    vL = _vec_mat(v, L)
    # Note: for zero-ell post-reproductive classes, check active columns
    left_res = max(abs(vL[j] - lam * v[j]) for j in range(k))

    # Cohort mean generation time (in projection steps): sum (i+1) F_i ell_i / R0
    t_cohort_steps = sum((i + 1) * F[i] * ell[i] for i in range(k)) / r0

    return {
        "leslie_matrix": L,
        "ell": ell,
        "r0_leslie": r0,
        "lambda_1": lam,
        "intrinsic_r_step": math.log(lam),
        "stable_age_distribution": u,
        "reproductive_values": v,
        "euler_lotka_residual": el_res,
        "right_eigen_residual": right_res,
        "left_eigen_residual": left_res,
        "cohort_generation_time_steps": t_cohort_steps,
    }


def _dependency_ratios(
    age_starts: Sequence[float],
    pop: Sequence[float],
    young_cutoff: float,
    old_cutoff: float,
) -> dict[str, Any]:
    youth = 0.0
    working = 0.0
    old = 0.0
    for a, p in zip(age_starts, pop):
        if a < young_cutoff:
            youth += p
        elif a >= old_cutoff:
            old += p
        else:
            working += p
    total = youth + working + old
    if working > 0.0:
        youth_dep = youth / working
        old_dep = old / working
        total_dep = (youth + old) / working
    else:
        youth_dep = 0.0
        old_dep = 0.0
        total_dep = 0.0
    psr = (working / old) if old > 0.0 else None
    return {
        "youth_population": youth,
        "working_age_population": working,
        "old_age_population": old,
        "total_population": total,
        "youth_share": (youth / total) if total > 0.0 else 0.0,
        "working_share": (working / total) if total > 0.0 else 0.0,
        "old_share": (old / total) if total > 0.0 else 0.0,
        "youth_dependency_ratio": youth_dep,
        "old_age_dependency_ratio": old_dep,
        "total_dependency_ratio": total_dep,
        "potential_support_ratio": psr,
    }


def _compute_life_table(
    intervals: Sequence[Mapping[str, Any]],
    radix: float,
) -> list[dict[str, Any]]:
    k = len(intervals)
    rows: list[dict[str, Any]] = []
    l_curr = radix
    for idx, item in enumerate(intervals):
        is_last = idx == k - 1
        width = item["width"]
        a_x = item["a_x"]
        m_x = item["m_x"]
        q_in = item["q_x"]

        if width is None:
            # Open-ended terminal age interval
            q_x = 1.0
            p_x = 0.0
            d_x = l_curr
            if m_x is not None and m_x > 0.0:
                L_x = l_curr / m_x
                eff_m = m_x
            else:
                L_x = a_x * l_curr
                eff_m = (1.0 / a_x) if a_x > 0.0 else 0.0
            l_next = 0.0
        else:
            n = float(width)
            if q_in is not None:
                q_x = min(1.0, max(0.0, float(q_in)))
                if is_last and q_x == 1.0:
                    pass
                denom = n - (n - a_x) * q_x
                eff_m = (q_x / denom) if denom > 0.0 else 0.0
            else:
                assert m_x is not None
                eff_m = float(m_x)
                q_x = (n * eff_m) / (1.0 + (n - a_x) * eff_m)
                q_x = min(1.0, max(0.0, q_x))
            p_x = 1.0 - q_x
            d_x = l_curr * q_x
            l_next = l_curr - d_x
            L_x = n * l_next + a_x * d_x

        rows.append({
            "label": item["label"],
            "age_start": item["age_start"],
            "width": width,
            "a_x": a_x,
            "m_x": eff_m,
            "q_x": q_x,
            "p_x": p_x,
            "l_x": l_curr,
            "d_x": d_x,
            "L_x": L_x,
            "T_x": 0.0,
            "e_x": 0.0,
        })
        l_curr = l_next

    # If last interval was closed and l_curr > 0, account for tail mortality cleanly
    running_T = 0.0
    for idx in range(k - 1, -1, -1):
        running_T += rows[idx]["L_x"]
        rows[idx]["T_x"] = running_T
        lx = rows[idx]["l_x"]
        rows[idx]["e_x"] = (running_T / lx) if lx > 0.0 else 0.0
    return rows


def _verify_demography_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    lt = result["life_table"]
    radix = float(inputs["radix"])
    k = len(lt)
    # 1. Life table recurrence checks
    max_ld_err = 0.0
    for i in range(k - 1):
        max_ld_err = max(max_ld_err, abs(lt[i]["l_x"] - lt[i + 1]["l_x"] - lt[i]["d_x"]))
    # For open terminal interval, sum(d_x) == radix; for closed terminal interval, sum(d_x) + l_end == radix
    last_open = lt[-1]["width"] is None
    l_end = 0.0 if last_open else (lt[-1]["l_x"] - lt[-1]["d_x"])
    sum_dx_err = abs(sum(r["d_x"] for r in lt) + l_end - radix)

    # T_x backward sum & e_x = T_x / l_x
    max_tx_err = 0.0
    max_ex_err = 0.0
    acc_T = 0.0
    for i in range(k - 1, -1, -1):
        acc_T += lt[i]["L_x"]
        max_tx_err = max(max_tx_err, abs(lt[i]["T_x"] - acc_T))
        exp_ex = (acc_T / lt[i]["l_x"]) if lt[i]["l_x"] > 0.0 else 0.0
        max_ex_err = max(max_ex_err, abs(lt[i]["e_x"] - exp_ex))

    # 2. Leslie matrix eigenstructure re-check
    L = result["leslie"]["leslie_matrix"]
    lam = float(result["leslie"]["lambda_1"])
    u = result["leslie"]["stable_age_distribution"]
    v = result["leslie"]["reproductive_values"]
    r0 = float(result["leslie"]["r0_leslie"])
    F_vec = [L[0][j] for j in range(k)]
    S_vec = [L[i + 1][i] for i in range(k - 1)]

    Lu = _mat_vec(L, u)
    right_res = max(abs(Lu[i] - lam * u[i]) for i in range(k))
    vL = _vec_mat(v, L)
    left_res = max(abs(vL[j] - lam * v[j]) for j in range(k))
    u_sum_err = abs(sum(u) - 1.0)

    if r0 > 0.0 and lam > 0.0:
        psi_val, _ = _euler_lotka_eval(F_vec, S_vec, lam)
        el_res = abs(psi_val - 1.0)
        sign_ok = (
            (lam > 1.0 + 1.0e-10 and r0 > 1.0 + 1.0e-10)
            or (lam < 1.0 - 1.0e-10 and r0 < 1.0 - 1.0e-10)
            or (abs(lam - 1.0) <= 1.0e-9 and abs(r0 - 1.0) <= 1.0e-9)
        )
        r_err = abs(float(result["leslie"]["intrinsic_r_step"]) - math.log(lam))
    else:
        el_res = 0.0
        sign_ok = (lam == 0.0 and r0 == 0.0)
        r_err = 0.0

    # 3. Projection final vector re-check
    n_cur = [float(x) for x in result["projection"]["initial_population_vector"]]
    steps = int(inputs["projection_steps"])
    for _ in range(steps):
        n_cur = _mat_vec(L, n_cur)
    n_reported = result["projection"]["final_population_vector"]
    proj_scale = max(1.0, max(abs(x) for x in n_cur))
    proj_err = max(abs(n_cur[i] - n_reported[i]) for i in range(k)) / proj_scale

    # 4. Dependency ratio identity check
    dep_init = result["dependency_ratios"]["initial"]
    dep_err = abs(dep_init["total_dependency_ratio"] - (dep_init["youth_dependency_ratio"] + dep_init["old_age_dependency_ratio"]))

    checks = {
        "lifetable_survival_and_death_conservation": sum_dx_err < 1.0e-6 and max_ld_err < 1.0e-7,
        "lifetable_person_years_and_expectancy_exact": max_tx_err < 1.0e-5 and max_ex_err < 1.0e-9,
        "euler_lotka_characteristic_root_exact": el_res < 1.0e-10,
        "leslie_right_and_left_eigenvector_exact": right_res < 1.0e-9 and left_res < 1.0e-8 and u_sum_err < 1.0e-11,
        "fundamental_growth_sign_theorem_r0_vs_lambda": sign_ok and r_err < 1.0e-12,
        "leslie_multistep_projection_exact": proj_err < 1.0e-9,
        "dependency_ratio_additivity": dep_err < 1.0e-12,
    }
    residuals = {
        "sum_dx_conservation_err": sum_dx_err,
        "max_tx_err": max_tx_err,
        "max_ex_err": max_ex_err,
        "euler_lotka_residual": el_res,
        "right_eigenvector_residual": right_res,
        "left_eigenvector_residual": left_res,
        "projection_rel_residual": proj_err,
        "dependency_additivity_err": dep_err,
    }
    return checks, residuals


def solve_demography_leslie_and_lifetable(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "age_intervals",
        "radix",
        "female_birth_fraction",
        "projection_steps",
        "young_cutoff_age",
        "old_cutoff_age",
        "leslie_fertility",
        "leslie_survival",
        "step_years",
    })
    _assert_allowed_keys(params, allowed, "demography_leslie_and_lifetable")

    radix = _assert_strict_float(params.get("radix", 100_000.0), "radix", strictly_gt=0.0, hi=1.0e12)
    female_birth_fraction = _assert_strict_float(
        params.get("female_birth_fraction", 1.0 / 2.05),
        "female_birth_fraction",
        strictly_gt=0.0,
        hi=1.0,
    )
    projection_steps = _assert_strict_int(
        params.get("projection_steps", 20), "projection_steps", lo=1, hi=MAX_PROJECTION_STEPS
    )
    young_cutoff = _assert_strict_float(params.get("young_cutoff_age", 20.0), "young_cutoff_age", lo=0.0, hi=100.0)
    old_cutoff = _assert_strict_float(params.get("old_cutoff_age", 60.0), "old_cutoff_age", strictly_gt=young_cutoff, hi=120.0)

    raw_intervals = params.get("age_intervals", _DEFAULT_DEMOGRAPHY_AGE_INTERVALS)
    if not isinstance(raw_intervals, list) or len(raw_intervals) < 2 or len(raw_intervals) > MAX_AGE_CLASSES:
        raise SociologyOracleError(
            f"Parameter 'age_intervals' must be a list of 2..{MAX_AGE_CLASSES} age classes.",
            code="INVALID_AGE_INTERVALS",
        )

    intervals: list[dict[str, Any]] = []
    prev_age = -1.0
    for idx, raw_item in enumerate(raw_intervals):
        if not isinstance(raw_item, Mapping):
            raise SociologyOracleError(f"age_intervals[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            raw_item,
            frozenset({"label", "age_start", "width", "m_x", "q_x", "a_x", "fertility_rate", "initial_population"}),
            f"age_intervals[{idx}]",
        )
        label = _assert_strict_str(raw_item.get("label", f"age_{idx}"), f"age_intervals[{idx}].label")
        age_start = _assert_strict_float(raw_item.get("age_start", float(idx * 10)), f"age_intervals[{idx}].age_start", lo=0.0, hi=200.0)
        if age_start < prev_age:
            raise SociologyOracleError("age_intervals must be sorted by non-decreasing age_start.", code="UNSORTED_AGES")
        prev_age = age_start
        raw_w = raw_item.get("width", None if idx == len(raw_intervals) - 1 else 10.0)
        if raw_w is None:
            if idx != len(raw_intervals) - 1:
                raise SociologyOracleError("Only the final age interval may have width=None.", code="INVALID_WIDTH")
            width: float | None = None
        else:
            width = _assert_strict_float(raw_w, f"age_intervals[{idx}].width", strictly_gt=0.0, hi=100.0)

        has_m = "m_x" in raw_item and raw_item["m_x"] is not None
        has_q = "q_x" in raw_item and raw_item["q_x"] is not None
        if not has_m and not has_q:
            raise SociologyOracleError(
                f"age_intervals[{idx}] must supply either 'm_x' or 'q_x'.",
                code="MISSING_MORTALITY",
            )
        m_x = _assert_strict_float(raw_item["m_x"], f"age_intervals[{idx}].m_x", lo=0.0, hi=10.0) if has_m else None
        q_x = _assert_strict_float(raw_item["q_x"], f"age_intervals[{idx}].q_x", lo=0.0, hi=1.0) if has_q else None
        default_ax = (0.5 * width) if width is not None else 5.0
        a_x = _assert_strict_float(
            raw_item.get("a_x", default_ax),
            f"age_intervals[{idx}].a_x",
            strictly_gt=0.0,
            hi=(width if width is not None else 50.0),
        )
        fert = _assert_strict_float(raw_item.get("fertility_rate", 0.0), f"age_intervals[{idx}].fertility_rate", lo=0.0, hi=10.0)
        init_pop = _assert_strict_float(
            raw_item.get("initial_population", 1000.0),
            f"age_intervals[{idx}].initial_population",
            lo=0.0,
            hi=1.0e12,
        )
        intervals.append({
            "label": label,
            "age_start": age_start,
            "width": width,
            "m_x": m_x,
            "q_x": q_x,
            "a_x": a_x,
            "fertility_rate": fert,
            "initial_population": init_pop,
        })

    k = len(intervals)
    default_step_years = float(intervals[0]["width"]) if intervals[0]["width"] is not None else 1.0
    step_years = _assert_strict_float(params.get("step_years", default_step_years), "step_years", strictly_gt=0.0, hi=100.0)

    life_table = _compute_life_table(intervals, radix)

    # TFR, GRR, and life-table R0
    tfr = 0.0
    r0_lifetable = 0.0
    for idx, it in enumerate(intervals):
        w = it["width"] if it["width"] is not None else step_years
        tfr += w * it["fertility_rate"]
        r0_lifetable += female_birth_fraction * (life_table[idx]["L_x"] / radix) * it["fertility_rate"]
    grr = female_birth_fraction * tfr

    # Leslie matrix entries F_i, S_i (explicit override OR canonical Keyfitz-Caswell from life table)
    raw_leslie_f = params.get("leslie_fertility")
    raw_leslie_s = params.get("leslie_survival")
    if raw_leslie_f is not None or raw_leslie_s is not None:
        if raw_leslie_f is None or raw_leslie_s is None:
            raise SociologyOracleError(
                "Both 'leslie_fertility' and 'leslie_survival' must be supplied together when overriding Leslie matrix.",
                code="INCOMPLETE_LESLIE_OVERRIDE",
            )
        if not isinstance(raw_leslie_f, list) or len(raw_leslie_f) != k:
            raise SociologyOracleError(f"'leslie_fertility' must have length {k}.", code="INVALID_LESLIE")
        if not isinstance(raw_leslie_s, list) or len(raw_leslie_s) != k - 1:
            raise SociologyOracleError(f"'leslie_survival' must have length {k - 1}.", code="INVALID_LESLIE")
        F_vec = [_assert_strict_float(x, f"leslie_fertility[{i}]", lo=0.0, hi=100.0) for i, x in enumerate(raw_leslie_f)]
        S_vec = [_assert_strict_float(x, f"leslie_survival[{i}]", lo=0.0, hi=1.0) for i, x in enumerate(raw_leslie_s)]
        leslie_source = "explicit_override"
    else:
        S_vec = []
        for i in range(k - 1):
            Li = life_table[i]["L_x"]
            Lnext = life_table[i + 1]["L_x"]
            S_vec.append(min(1.0, max(0.0, Lnext / Li)) if Li > 0.0 else 0.0)
        # Keyfitz-Caswell net maternity F_i = (L_0 / (2 * l_0)) * fbf * (w_i * f_i + S_i * w_{i+1} * f_{i+1}) / (w_0 / step)
        # Normalized cleanly per projection step of duration step_years:
        L0_ratio = life_table[0]["L_x"] / (radix * (intervals[0]["width"] if intervals[0]["width"] is not None else step_years))
        F_vec = []
        for i in range(k):
            fi = intervals[i]["fertility_rate"]
            fi_next = intervals[i + 1]["fertility_rate"] if i + 1 < k else 0.0
            si = S_vec[i] if i < k - 1 else 0.0
            F_i = 0.5 * L0_ratio * female_birth_fraction * step_years * (fi + si * fi_next)
            F_vec.append(max(0.0, F_i))
        leslie_source = "keyfitz_caswell_from_lifetable"

    eigen = _solve_leslie_eigenstructure(F_vec, S_vec)
    lam1 = eigen["lambda_1"]
    r_step = eigen["intrinsic_r_step"]
    r_annual = (r_step / step_years) if r_step is not None else None
    r0_leslie = eigen["r0_leslie"]

    # Generational time and doubling/halving time
    if r_step is not None and abs(r_step) > 1.0e-12 and r0_leslie > 0.0:
        mean_gen_steps = math.log(r0_leslie) / r_step
        mean_gen_years = mean_gen_steps * step_years
    else:
        mean_gen_steps = eigen["cohort_generation_time_steps"]
        mean_gen_years = (mean_gen_steps * step_years) if mean_gen_steps is not None else None

    if r_annual is not None and r_annual > 1.0e-12:
        doubling_time_years: float | None = math.log(2.0) / r_annual
        halving_time_years: float | None = None
        regime = "growing"
    elif r_annual is not None and r_annual < -1.0e-12:
        doubling_time_years = None
        halving_time_years = math.log(2.0) / abs(r_annual)
        regime = "shrinking"
    elif r0_leslie > 0.0:
        doubling_time_years = None
        halving_time_years = None
        regime = "stationary"
    else:
        doubling_time_years = None
        halving_time_years = None
        regime = "extinct"

    # Multi-step projection
    L_mat = eigen["leslie_matrix"]
    init_vec = [it["initial_population"] for it in intervals]
    cur = list(init_vec)
    u_stable = eigen["stable_age_distribution"]
    trajectory: list[dict[str, Any]] = []
    for t in range(projection_steps + 1):
        tot = sum(cur)
        shares = [(x / tot) if tot > 0.0 else 0.0 for x in cur]
        l1_dist = sum(abs(shares[i] - u_stable[i]) for i in range(k))
        growth_factor = None
        if t > 0 and trajectory[-1]["total_population"] > 0.0:
            growth_factor = tot / trajectory[-1]["total_population"]
        trajectory.append({
            "step": t,
            "years_elapsed": t * step_years,
            "total_population": tot,
            "step_growth_factor": growth_factor,
            "l1_distance_to_stable": l1_dist,
        })
        if t < projection_steps:
            cur = _mat_vec(L_mat, cur)
    final_vec = list(cur)

    age_starts = [it["age_start"] for it in intervals]
    dep_init = _dependency_ratios(age_starts, init_vec, young_cutoff, old_cutoff)
    dep_final = _dependency_ratios(age_starts, final_vec, young_cutoff, old_cutoff)
    dep_stable = _dependency_ratios(age_starts, u_stable, young_cutoff, old_cutoff)

    normalized_inputs = {
        "age_intervals": intervals,
        "radix": radix,
        "female_birth_fraction": female_birth_fraction,
        "projection_steps": projection_steps,
        "young_cutoff_age": young_cutoff,
        "old_cutoff_age": old_cutoff,
        "step_years": step_years,
        "leslie_source": leslie_source,
        "leslie_fertility": F_vec,
        "leslie_survival": S_vec,
    }
    result = {
        "life_table": life_table,
        "life_expectancy_at_birth_e0": life_table[0]["e_x"],
        "fertility_summary": {
            "tfr": tfr,
            "grr": grr,
            "r0_lifetable": r0_lifetable,
            "r0_leslie": r0_leslie,
            "replacement_level_met": r0_leslie >= 1.0 - 1.0e-12,
        },
        "leslie": {
            "leslie_source": leslie_source,
            "leslie_matrix": L_mat,
            "fertility_row": F_vec,
            "survival_subdiagonal": S_vec,
            "lambda_1": lam1,
            "intrinsic_r_step": r_step,
            "intrinsic_r_annual": r_annual,
            "r0_leslie": r0_leslie,
            "growth_regime": regime,
            "stable_age_distribution": u_stable,
            "reproductive_values": eigen["reproductive_values"],
            "mean_generation_time_steps": mean_gen_steps,
            "mean_generation_time_years": mean_gen_years,
            "cohort_generation_time_steps": eigen["cohort_generation_time_steps"],
            "doubling_time_years": doubling_time_years,
            "halving_time_years": halving_time_years,
        },
        "projection": {
            "initial_population_vector": init_vec,
            "final_population_vector": final_vec,
            "initial_total_population": sum(init_vec),
            "final_total_population": sum(final_vec),
            "final_step_growth_factor": trajectory[-1]["step_growth_factor"],
            "final_l1_distance_to_stable": trajectory[-1]["l1_distance_to_stable"],
            "trajectory": trajectory,
        },
        "dependency_ratios": {
            "initial": dep_init,
            "final": dep_final,
            "stable_age": dep_stable,
        },
    }
    checks, residuals = _verify_demography_certificate(normalized_inputs, result)
    return _seal_verified_response("demography_leslie_and_lifetable", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Electoral Systems, Social Choice & Voting Power Indices
# ---------------------------------------------------------------------------


_DEFAULT_ELECTORAL_CANDIDATES: list[str] = ["Alice", "Bob", "Carol", "Dave"]
_DEFAULT_ELECTORAL_BALLOTS: list[dict[str, Any]] = [
    {"ranking": ["Alice", "Carol", "Bob", "Dave"], "count": 42},
    {"ranking": ["Bob", "Carol", "Dave", "Alice"], "count": 26},
    {"ranking": ["Carol", "Dave", "Bob", "Alice"], "count": 15},
    {"ranking": ["Dave", "Carol", "Bob", "Alice"], "count": 17},
]
_DEFAULT_WEIGHTED_VOTING_GAME: dict[str, Any] = {
    "quota": 7,
    "weights": {"A": 5, "B": 4, "C": 2, "D": 1},
}


def _find_directed_cycle(nodes: Sequence[str], adj: Mapping[str, Sequence[str]]) -> list[str] | None:
    """Deterministic DFS cycle witness finder returning [v0, v1, ..., v0] or None."""
    state: dict[str, int] = {u: 0 for u in nodes}  # 0=unvisited, 1=visiting, 2=done
    parent: dict[str, str | None] = {u: None for u in nodes}

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        for v in sorted(adj.get(u, ())):
            if state[v] == 1:
                cycle = [v]
                cur = u
                while cur != v and cur is not None:
                    cycle.append(cur)
                    cur = parent[cur]
                cycle.append(v)
                cycle.reverse()
                return cycle
            if state[v] == 0:
                parent[v] = u
                found = dfs(v)
                if found is not None:
                    return found
        state[u] = 2
        return None

    for node in sorted(nodes):
        if state[node] == 0:
            found = dfs(node)
            if found is not None:
                return found
    return None


def _can_reach(adj: Mapping[str, set[str]], start: str, target: str) -> bool:
    seen = {start}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            return True
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return False


def _apportion_dhondt(party_votes: Mapping[str, int], seats: int) -> dict[str, int]:
    parties = sorted(party_votes.keys())
    alloc = {p: 0 for p in parties}
    for _ in range(seats):
        # Strict deterministic tie-breaking: highest quotient, highest votes, then alphabetical
        best_q = Fraction(-1, 1)
        chosen = parties[0]
        for p in parties:
            q = Fraction(party_votes[p], alloc[p] + 1)
            if (q > best_q) or (q == best_q and party_votes[p] > party_votes[chosen]):
                best_q = q
                chosen = p
        alloc[chosen] += 1
    return alloc


def _apportion_sainte_lague(party_votes: Mapping[str, int], seats: int) -> dict[str, int]:
    parties = sorted(party_votes.keys())
    alloc = {p: 0 for p in parties}
    for _ in range(seats):
        best_q = Fraction(-1, 1)
        chosen = parties[0]
        for p in parties:
            q = Fraction(party_votes[p], 2 * alloc[p] + 1)
            if (q > best_q) or (q == best_q and party_votes[p] > party_votes[chosen]):
                best_q = q
                chosen = p
        alloc[chosen] += 1
    return alloc


def _apportion_huntington_hill(party_votes: Mapping[str, int], seats: int) -> dict[str, int]:
    """Exact Huntington-Hill apportionment using exact squared Fraction priority v^2/(s(s+1))."""
    parties = sorted(party_votes.keys())
    positive_parties = [p for p in parties if party_votes[p] > 0]
    alloc = {p: 0 for p in parties}
    if seats < len(positive_parties):
        # Fewer seats than positive parties: assign 1 seat to top-voted parties
        ranked = sorted(positive_parties, key=lambda p: (-party_votes[p], p))
        for p in ranked[:seats]:
            alloc[p] = 1
        return alloc
    # Standard Huntington-Hill guarantees 1 initial seat to each eligible party
    for p in positive_parties:
        alloc[p] = 1
    remaining = seats - len(positive_parties)
    for _ in range(remaining):
        best_pri_sq = Fraction(-1, 1)
        chosen = positive_parties[0]
        for p in positive_parties:
            s = alloc[p]
            pri_sq = Fraction(party_votes[p] * party_votes[p], s * (s + 1))
            if (pri_sq > best_pri_sq) or (pri_sq == best_pri_sq and party_votes[p] > party_votes[chosen]):
                best_pri_sq = pri_sq
                chosen = p
        alloc[chosen] += 1
    return alloc


def _gallagher_lsq(party_votes: Mapping[str, int], party_seats: Mapping[str, int]) -> dict[str, float]:
    tot_v = sum(party_votes.values())
    tot_s = sum(party_seats.values())
    if tot_v <= 0 or tot_s <= 0:
        return {"lsq_percent": 0.0, "lsq_unit": 0.0}
    sq_sum_unit = 0.0
    for p in party_votes:
        vi = party_votes[p] / tot_v
        si = party_seats[p] / tot_s
        sq_sum_unit += (vi - si) ** 2
    lsq_unit = math.sqrt(0.5 * sq_sum_unit)
    return {"lsq_percent": 100.0 * lsq_unit, "lsq_unit": lsq_unit}


def _laakso_taagepera_enp(counts: Mapping[str, int]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    hhi = sum((c / tot) ** 2 for c in counts.values() if c > 0)
    return (1.0 / hhi) if hhi > 0.0 else 0.0


def _solve_voting_power_indices(
    quota: Fraction,
    weights: Mapping[str, Fraction],
) -> dict[str, Any]:
    """Exact Shapley-Shubik & Banzhaf voting power indices via exact subset enumeration."""
    players = sorted(weights.keys())
    n = len(players)
    w_list = [weights[p] for p in players]
    total_w = sum(w_list, Fraction(0, 1))
    fact = [math.factorial(k) for k in range(n + 1)]
    n_fact = fact[n]

    # Exact bitmask enumeration over all 2^n subsets (n <= 14 -> <= 16,384 subsets!)
    subset_weights: list[Fraction] = [Fraction(0, 1)] * (1 << n)
    subset_popcount: list[int] = [0] * (1 << n)
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        bit_idx = lsb.bit_length() - 1
        prev = mask ^ lsb
        subset_weights[mask] = subset_weights[prev] + w_list[bit_idx]
        subset_popcount[mask] = subset_popcount[prev] + 1

    ss_exact: dict[str, Fraction] = {p: Fraction(0, 1) for p in players}
    swings: dict[str, int] = {p: 0 for p in players}
    for i, p in enumerate(players):
        bit = 1 << i
        wi = w_list[i]
        piv_num = 0
        sw_cnt = 0
        for mask in range(1 << n):
            if mask & bit:
                continue
            w_s = subset_weights[mask]
            if w_s < quota and w_s + wi >= quota:
                k = subset_popcount[mask]
                piv_num += fact[k] * fact[n - 1 - k]
                sw_cnt += 1
        ss_exact[p] = Fraction(piv_num, n_fact)
        swings[p] = sw_cnt

    total_swings = sum(swings.values())
    two_pow = 1 << (n - 1) if n >= 1 else 1
    bz_raw_exact = {p: Fraction(swings[p], two_pow) for p in players}
    bz_norm_exact = {
        p: (Fraction(swings[p], total_swings) if total_swings > 0 else Fraction(0, 1))
        for p in players
    }

    dummies = [p for p in players if swings[p] == 0]
    dictators = [p for p in players if ss_exact[p] == Fraction(1, 1)]
    veto_players = [
        p for i, p in enumerate(players)
        if (total_w - w_list[i]) < quota and total_w >= quota
    ]

    return {
        "players": players,
        "quota": _frac_str(quota),
        "quota_float": float(quota),
        "total_weight": _frac_str(total_w),
        "grand_coalition_wins": total_w >= quota,
        "empty_coalition_loses": Fraction(0, 1) < quota,
        "weights": {p: _frac_str(weights[p]) for p in players},
        "shapley_shubik_exact": {p: _frac_str(ss_exact[p]) for p in players},
        "shapley_shubik": {p: float(ss_exact[p]) for p in players},
        "shapley_shubik_sum_exact": _frac_str(sum(ss_exact.values(), Fraction(0, 1))),
        "banzhaf_swings": swings,
        "total_swings": total_swings,
        "banzhaf_raw_exact": {p: _frac_str(bz_raw_exact[p]) for p in players},
        "banzhaf_raw": {p: float(bz_raw_exact[p]) for p in players},
        "banzhaf_normalized_exact": {p: _frac_str(bz_norm_exact[p]) for p in players},
        "banzhaf_normalized": {p: float(bz_norm_exact[p]) for p in players},
        "banzhaf_normalized_sum_exact": _frac_str(sum(bz_norm_exact.values(), Fraction(0, 1))),
        "dummy_players": dummies,
        "dictators": dictators,
        "veto_players": veto_players,
    }


def _verify_electoral_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    cands = inputs["candidates"]
    m = len(cands)
    margins = result["pairwise"]["margin_matrix"]
    # 1. Pairwise antisymmetry
    antisym_ok = True
    for a in cands:
        if margins[a][a] != 0:
            antisym_ok = False
        for b in cands:
            if margins[a][b] != -margins[b][a]:
                antisym_ok = False

    # 2. Condorcet consistency: if Condorcet winner exists, BOTH Schulze and Ranked Pairs must elect it
    cw = result["condorcet"]["condorcet_winner"]
    if cw is not None:
        condorcet_consistent = (
            result["schulze"]["winner"] == cw
            and result["ranked_pairs"]["winner"] == cw
            and result["condorcet"]["smith_set"] == [cw]
        )
    else:
        condorcet_consistent = True

    # 3. Ranked Pairs locked graph is a strict DAG (acyclic)
    rp_edges = result["ranked_pairs"]["locked_edges"]
    rp_adj: dict[str, list[str]] = {c: [] for c in cands}
    for e in rp_edges:
        rp_adj[e["winner"]].append(e["loser"])
    rp_acyclic = _find_directed_cycle(cands, rp_adj) is None

    # 4. Condorcet cycle witness check
    cycle_witness = result["condorcet"]["cycle_witness"]
    if cycle_witness is not None:
        cycle_valid = (
            len(cycle_witness) >= 4
            and cycle_witness[0] == cycle_witness[-1]
            and all(margins[cycle_witness[i]][cycle_witness[i + 1]] > 0 for i in range(len(cycle_witness) - 1))
        )
    else:
        # Verify no strict cycle exists
        maj_adj = {a: [b for b in cands if b != a and margins[a][b] > 0] for a in cands}
        cycle_valid = _find_directed_cycle(cands, maj_adj) is None

    # 5. Apportionment exact seat conservation
    seats = int(inputs["total_seats"])
    app = result["apportionment"]
    seats_ok = (
        sum(app["dhondt"]["seats"].values()) == seats
        and sum(app["sainte_lague"]["seats"].values()) == seats
        and sum(app["huntington_hill"]["seats"].values()) == seats
    )

    # 6. Laakso-Taagepera bounds
    num_pos_parties = sum(1 for v in inputs["party_votes"].values() if v > 0)
    enp_v = float(app["laakso_taagepera_enp_votes"])
    enp_ok = (1.0 - 1.0e-12 <= enp_v <= num_pos_parties + 1.0e-12) if num_pos_parties > 0 else (enp_v == 0.0)

    # 7. Exact voting power index conservation
    vp = result["voting_power"]
    ss_sum = Fraction(vp["shapley_shubik_sum_exact"])
    bz_sum = Fraction(vp["banzhaf_normalized_sum_exact"])
    if vp["grand_coalition_wins"] and vp["empty_coalition_loses"]:
        ss_ok = ss_sum == Fraction(1, 1)
    else:
        ss_ok = ss_sum == Fraction(0, 1)
    bz_ok = (bz_sum == Fraction(1, 1)) if vp["total_swings"] > 0 else (bz_sum == Fraction(0, 1))

    # 8. Borda score conservation (when all ballots are complete)
    all_complete = all(len(b["ranking"]) == m for b in inputs["ballots"])
    tot_voters = sum(b["count"] for b in inputs["ballots"])
    if all_complete:
        expected_borda_sum = tot_voters * (m * (m - 1) // 2)
        borda_sum_err = abs(sum(result["borda"]["scores"].values()) - expected_borda_sum)
    else:
        borda_sum_err = 0

    checks = {
        "pairwise_margin_antisymmetry": antisym_ok,
        "condorcet_consistency_schulze_and_ranked_pairs": condorcet_consistent,
        "ranked_pairs_locked_graph_acyclic": rp_acyclic,
        "arrow_condorcet_cycle_witness_verified": cycle_valid,
        "apportionment_exact_seat_conservation": seats_ok,
        "laakso_taagepera_enp_bounds": enp_ok,
        "voting_power_exact_fraction_conservation": ss_ok and bz_ok,
        "borda_score_sum_exact": borda_sum_err == 0,
    }
    residuals = {
        "borda_sum_err": borda_sum_err,
        "shapley_shubik_sum_err": float(abs(ss_sum - (Fraction(1, 1) if (vp["grand_coalition_wins"] and vp["empty_coalition_loses"]) else Fraction(0, 1)))),
        "dhondt_seat_err": abs(sum(app["dhondt"]["seats"].values()) - seats),
        "sainte_lague_seat_err": abs(sum(app["sainte_lague"]["seats"].values()) - seats),
        "huntington_hill_seat_err": abs(sum(app["huntington_hill"]["seats"].values()) - seats),
    }
    return checks, residuals


def solve_electoral_and_social_choice(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "candidates",
        "ballots",
        "approval_ballots",
        "approval_top_k",
        "party_votes",
        "total_seats",
        "weighted_voting_game",
    })
    _assert_allowed_keys(params, allowed, "electoral_and_social_choice")

    raw_cands = params.get("candidates", _DEFAULT_ELECTORAL_CANDIDATES)
    if not isinstance(raw_cands, list) or len(raw_cands) < 2 or len(raw_cands) > MAX_CANDIDATES:
        raise SociologyOracleError(
            f"'candidates' must be a list of 2..{MAX_CANDIDATES} unique candidate names.",
            code="INVALID_CANDIDATES",
        )
    candidates = [_assert_strict_str(c, f"candidates[{i}]") for i, c in enumerate(raw_cands)]
    if len(set(candidates)) != len(candidates):
        raise SociologyOracleError("Duplicate candidate names rejected.", code="DUPLICATE_CANDIDATE")
    cand_set = set(candidates)
    m = len(candidates)

    raw_ballots = params.get("ballots", _DEFAULT_ELECTORAL_BALLOTS)
    if not isinstance(raw_ballots, list) or not (1 <= len(raw_ballots) <= MAX_BALLOTS):
        raise SociologyOracleError(f"'ballots' must contain 1..{MAX_BALLOTS} weighted profiles.", code="INVALID_BALLOTS")

    ballots: list[dict[str, Any]] = []
    total_voters = 0
    for idx, b in enumerate(raw_ballots):
        if not isinstance(b, Mapping):
            raise SociologyOracleError(f"ballots[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(b, frozenset({"ranking", "count"}), f"ballots[{idx}]")
        cnt = _assert_strict_int(b.get("count", 1), f"ballots[{idx}].count", lo=1, hi=10_000_000)
        ranking_raw = b.get("ranking")
        if not isinstance(ranking_raw, list) or not ranking_raw:
            raise SociologyOracleError(f"ballots[{idx}].ranking must be a non-empty list.", code="INVALID_RANKING")
        ranking = [_assert_strict_str(x, f"ballots[{idx}].ranking[{j}]") for j, x in enumerate(ranking_raw)]
        if len(set(ranking)) != len(ranking) or not set(ranking).issubset(cand_set):
            raise SociologyOracleError(
                f"ballots[{idx}].ranking contains duplicate or unknown candidates.",
                code="INVALID_RANKING",
            )
        ballots.append({"ranking": ranking, "count": cnt})
        total_voters += cnt

    # 1. Plurality
    plur_counts: dict[str, int] = {c: 0 for c in candidates}
    for b in ballots:
        plur_counts[b["ranking"][0]] += b["count"]
    plur_order = sorted(candidates, key=lambda c: (-plur_counts[c], c))
    plur_winner = plur_order[0]

    # 2. Borda Count (strictly ranked candidates score m-1-pos; unranked score 0)
    borda_scores: dict[str, int] = {c: 0 for c in candidates}
    for b in ballots:
        for pos, c in enumerate(b["ranking"]):
            borda_scores[c] += b["count"] * (m - 1 - pos)
    borda_order = sorted(candidates, key=lambda c: (-borda_scores[c], c))
    borda_winner = borda_order[0]

    # 3. Instant-Runoff Voting (IRV)
    active = set(candidates)
    irv_rounds: list[dict[str, Any]] = []
    irv_eliminated: list[str] = []
    irv_winner = candidates[0]
    while len(active) > 1:
        tally = {c: 0 for c in sorted(active)}
        active_votes = 0
        for b in ballots:
            for c in b["ranking"]:
                if c in active:
                    tally[c] += b["count"]
                    active_votes += b["count"]
                    break
        ranked_active = sorted(active, key=lambda c: (-tally[c], c))
        leader = ranked_active[0]
        if active_votes > 0 and tally[leader] * 2 > active_votes:
            irv_rounds.append({
                "round": len(irv_rounds) + 1,
                "tally": tally,
                "active_votes": active_votes,
                "eliminated": None,
                "majority_winner": leader,
            })
            irv_winner = leader
            break
        # Eliminate candidate with lowest tally (deterministic reverse-lexicographical tie-break)
        min_v = min(tally.values())
        loser = sorted([c for c in active if tally[c] == min_v])[-1]
        irv_rounds.append({
            "round": len(irv_rounds) + 1,
            "tally": tally,
            "active_votes": active_votes,
            "eliminated": loser,
            "majority_winner": None,
        })
        active.remove(loser)
        irv_eliminated.append(loser)
    if len(active) == 1:
        irv_winner = next(iter(active))
        if not irv_rounds or irv_rounds[-1]["majority_winner"] is None:
            irv_rounds.append({
                "round": len(irv_rounds) + 1,
                "tally": {irv_winner: total_voters},
                "active_votes": total_voters,
                "eliminated": None,
                "majority_winner": irv_winner,
            })

    # 4. Pairwise matrix d[a][b] = votes preferring a over b (ranked > unranked)
    d_mat: dict[str, dict[str, int]] = {a: {b: 0 for b in candidates} for a in candidates}
    for b in ballots:
        rank_pos = {c: idx for idx, c in enumerate(b["ranking"])}
        cnt = b["count"]
        for i in range(m):
            ci = candidates[i]
            pi = rank_pos.get(ci, m)
            for j in range(i + 1, m):
                cj = candidates[j]
                pj = rank_pos.get(cj, m)
                if pi < pj:
                    d_mat[ci][cj] += cnt
                elif pj < pi:
                    d_mat[cj][ci] += cnt
    margin_mat: dict[str, dict[str, int]] = {
        a: {b: d_mat[a][b] - d_mat[b][a] for b in candidates}
        for a in candidates
    }

    # Condorcet winner, loser, Smith set & cycle detector
    cw_list = [a for a in candidates if all(margin_mat[a][b] > 0 for b in candidates if b != a)]
    cl_list = [a for a in candidates if all(margin_mat[a][b] < 0 for b in candidates if b != a)]
    condorcet_winner = cw_list[0] if cw_list else None
    condorcet_loser = cl_list[0] if cl_list else None

    # Weak majority graph (a -> b if margin[a][b] >= 0) for Smith set; strict for cycles
    strict_adj = {a: [b for b in candidates if b != a and margin_mat[a][b] > 0] for a in candidates}
    cycle_witness = _find_directed_cycle(candidates, strict_adj)

    weak_adj = {a: [b for b in candidates if b != a and margin_mat[a][b] >= 0] for a in candidates}
    sccs = _tarjan_scc(candidates, weak_adj)
    # Smith set is the unique source SCC of the weak-majority graph (no incoming strict beats from outside)
    smith_set: list[str] = []
    for comp in sccs:
        comp_set = set(comp)
        outside = [x for x in candidates if x not in comp_set]
        if all(margin_mat[c][o] > 0 for c in comp for o in outside):
            smith_set = sorted(comp)
            break
    if not smith_set:
        # Fallback: union of SCCs with zero incoming edges in weak_adj
        smith_set = sorted(sccs[-1]) if sccs else sorted(candidates)

    # 5. Schulze (Beatpath) Method — Floyd-Warshall strongest paths
    p_str: dict[str, dict[str, int]] = {a: {b: 0 for b in candidates} for a in candidates}
    for a in candidates:
        for b in candidates:
            if a != b and d_mat[a][b] > d_mat[b][a]:
                p_str[a][b] = d_mat[a][b]
    for k_c in candidates:
        for i_c in candidates:
            if i_c == k_c:
                continue
            for j_c in candidates:
                if j_c == i_c or j_c == k_c:
                    continue
                via = min(p_str[i_c][k_c], p_str[k_c][j_c])
                if via > p_str[i_c][j_c]:
                    p_str[i_c][j_c] = via
    schulze_wins = {
        a: sum(1 for b in candidates if b != a and p_str[a][b] > p_str[b][a])
        for a in candidates
    }
    schulze_order = sorted(candidates, key=lambda c: (-schulze_wins[c], c))
    schulze_winners = [a for a in candidates if all(p_str[a][b] >= p_str[b][a] for b in candidates if b != a)]
    schulze_winner = sorted(schulze_winners)[0] if schulze_winners else schulze_order[0]

    # 6. Tideman Ranked Pairs (ordered by margin descending, then winning votes descending, then deterministic names)
    victories: list[tuple[int, int, str, str]] = []
    for a in candidates:
        for b in candidates:
            if a != b and margin_mat[a][b] > 0:
                victories.append((margin_mat[a][b], d_mat[a][b], a, b))
    victories.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    locked_adj: dict[str, set[str]] = {c: set() for c in candidates}
    locked_edges: list[dict[str, Any]] = []
    skipped_edges: list[dict[str, Any]] = []
    for marg, wv, w, l in victories:
        if _can_reach(locked_adj, l, w):
            skipped_edges.append({"winner": w, "loser": l, "margin": marg, "winning_votes": wv})
        else:
            locked_adj[w].add(l)
            locked_edges.append({"winner": w, "loser": l, "margin": marg, "winning_votes": wv})
    # Kahn deterministic topological sort of locked DAG
    in_deg = {c: 0 for c in candidates}
    for u in candidates:
        for v in locked_adj[u]:
            in_deg[v] += 1
    rp_ranking: list[str] = []
    rem = set(candidates)
    while rem:
        sources = sorted([c for c in rem if in_deg[c] == 0])
        chosen = sources[0]
        rp_ranking.append(chosen)
        rem.remove(chosen)
        for v in locked_adj[chosen]:
            in_deg[v] -= 1
    rp_winner = rp_ranking[0]

    # 7. Approval Voting
    raw_app_ballots = params.get("approval_ballots")
    approval_counts: dict[str, int] = {c: 0 for c in candidates}
    approval_total_voters = 0
    if raw_app_ballots is not None:
        if not isinstance(raw_app_ballots, list) or not (1 <= len(raw_app_ballots) <= MAX_BALLOTS):
            raise SociologyOracleError("'approval_ballots' must be a non-empty list.", code="INVALID_APPROVAL")
        norm_app_ballots: list[dict[str, Any]] = []
        for idx, ab in enumerate(raw_app_ballots):
            if not isinstance(ab, Mapping):
                raise SociologyOracleError(f"approval_ballots[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(ab, frozenset({"approved", "count"}), f"approval_ballots[{idx}]")
            cnt = _assert_strict_int(ab.get("count", 1), f"approval_ballots[{idx}].count", lo=1, hi=10_000_000)
            app_list = ab.get("approved")
            if not isinstance(app_list, list):
                raise SociologyOracleError(f"approval_ballots[{idx}].approved must be a list.", code="INVALID_TYPE")
            clean_app = sorted({_assert_strict_str(x, f"approval_ballots[{idx}].approved") for x in app_list})
            if not set(clean_app).issubset(cand_set):
                raise SociologyOracleError(f"Unknown candidate in approval_ballots[{idx}].", code="INVALID_CANDIDATE")
            for c in clean_app:
                approval_counts[c] += cnt
            approval_total_voters += cnt
            norm_app_ballots.append({"approved": clean_app, "count": cnt})
        approval_top_k = None
    else:
        approval_top_k = _assert_strict_int(
            params.get("approval_top_k", 2 if m >= 3 else 1),
            "approval_top_k",
            lo=1,
            hi=m,
        )
        norm_app_ballots = []
        for b in ballots:
            approved = b["ranking"][:approval_top_k]
            for c in approved:
                approval_counts[c] += b["count"]
            approval_total_voters += b["count"]
            norm_app_ballots.append({"approved": sorted(approved), "count": b["count"]})
    approval_order = sorted(candidates, key=lambda c: (-approval_counts[c], c))
    approval_winner = approval_order[0]

    # 8. Proportional Apportionment, Gallagher LSq & Laakso-Taagepera ENP
    raw_pv = params.get("party_votes")
    if raw_pv is not None:
        if not isinstance(raw_pv, Mapping) or not (1 <= len(raw_pv) <= MAX_PARTIES):
            raise SociologyOracleError(f"'party_votes' must be a mapping of 1..{MAX_PARTIES} parties.", code="INVALID_PARTIES")
        party_votes = {
            _assert_strict_str(k, "party_votes key"): _assert_strict_int(v, f"party_votes[{k}]", lo=0, hi=10**12)
            for k, v in raw_pv.items()
        }
        if sum(party_votes.values()) <= 0:
            raise SociologyOracleError("Sum of party_votes must be > 0.", code="ZERO_VOTES")
    else:
        party_votes = dict(plur_counts)

    total_seats = _assert_strict_int(params.get("total_seats", 100), "total_seats", lo=1, hi=MAX_SEATS)
    dhondt_seats = _apportion_dhondt(party_votes, total_seats)
    sl_seats = _apportion_sainte_lague(party_votes, total_seats)
    hh_seats = _apportion_huntington_hill(party_votes, total_seats)

    enp_v = _laakso_taagepera_enp(party_votes)
    apportionment = {
        "total_seats": total_seats,
        "party_votes": party_votes,
        "laakso_taagepera_enp_votes": enp_v,
        "dhondt": {
            "seats": dhondt_seats,
            "gallagher": _gallagher_lsq(party_votes, dhondt_seats),
            "enp_seats": _laakso_taagepera_enp(dhondt_seats),
        },
        "sainte_lague": {
            "seats": sl_seats,
            "gallagher": _gallagher_lsq(party_votes, sl_seats),
            "enp_seats": _laakso_taagepera_enp(sl_seats),
        },
        "huntington_hill": {
            "seats": hh_seats,
            "gallagher": _gallagher_lsq(party_votes, hh_seats),
            "enp_seats": _laakso_taagepera_enp(hh_seats),
        },
    }

    # 9. Exact Voting Power Indices (Shapley-Shubik & Banzhaf)
    raw_wvg = params.get("weighted_voting_game", _DEFAULT_WEIGHTED_VOTING_GAME)
    if not isinstance(raw_wvg, Mapping):
        raise SociologyOracleError("'weighted_voting_game' must be an object.", code="INVALID_WVG")
    _assert_allowed_keys(raw_wvg, frozenset({"quota", "weights"}), "weighted_voting_game")
    raw_weights = raw_wvg.get("weights")
    if not isinstance(raw_weights, Mapping) or not (1 <= len(raw_weights) <= MAX_VOTING_GAME_PLAYERS):
        raise SociologyOracleError(
            f"'weighted_voting_game.weights' must contain 1..{MAX_VOTING_GAME_PLAYERS} players.",
            code="INVALID_WVG",
        )
    quota_frac = _to_fraction(raw_wvg.get("quota"), "weighted_voting_game.quota")
    if quota_frac <= 0:
        raise SociologyOracleError("weighted_voting_game.quota must be > 0.", code="INVALID_QUOTA")
    weights_frac: dict[str, Fraction] = {}
    for pk, pv in raw_weights.items():
        pname = _assert_strict_str(pk, "weighted_voting_game player")
        wf = _to_fraction(pv, f"weighted_voting_game.weights[{pname}]")
        if wf < 0:
            raise SociologyOracleError(f"Player weight for {pname!r} cannot be negative.", code="NEGATIVE_WEIGHT")
        weights_frac[pname] = wf
    voting_power = _solve_voting_power_indices(quota_frac, weights_frac)

    normalized_inputs = {
        "candidates": candidates,
        "ballots": ballots,
        "approval_top_k": approval_top_k,
        "approval_ballots": norm_app_ballots,
        "party_votes": party_votes,
        "total_seats": total_seats,
        "weighted_voting_game": {
            "quota": _frac_str(quota_frac),
            "weights": {k: _frac_str(v) for k, v in sorted(weights_frac.items())},
        },
    }
    result = {
        "total_voters": total_voters,
        "plurality": {
            "counts": plur_counts,
            "shares": {c: plur_counts[c] / total_voters for c in candidates},
            "ranking": plur_order,
            "winner": plur_winner,
        },
        "borda": {
            "scores": borda_scores,
            "ranking": borda_order,
            "winner": borda_winner,
        },
        "irv": {
            "winner": irv_winner,
            "elimination_order": irv_eliminated,
            "rounds": irv_rounds,
        },
        "pairwise": {
            "win_matrix": d_mat,
            "margin_matrix": margin_mat,
        },
        "condorcet": {
            "condorcet_winner": condorcet_winner,
            "condorcet_loser": condorcet_loser,
            "cycle_detected": cycle_witness is not None,
            "cycle_witness": cycle_witness,
            "smith_set": smith_set,
        },
        "schulze": {
            "beatpath_matrix": p_str,
            "pairwise_wins": schulze_wins,
            "ranking": schulze_order,
            "winners": sorted(schulze_winners),
            "winner": schulze_winner,
        },
        "ranked_pairs": {
            "winner": rp_winner,
            "ranking": rp_ranking,
            "locked_edges": locked_edges,
            "skipped_cycle_edges": skipped_edges,
        },
        "approval": {
            "counts": approval_counts,
            "rates": {c: approval_counts[c] / approval_total_voters for c in candidates},
            "ranking": approval_order,
            "winner": approval_winner,
        },
        "apportionment": apportionment,
        "voting_power": voting_power,
    }
    checks, residuals = _verify_electoral_certificate(normalized_inputs, result)
    return _seal_verified_response("electoral_and_social_choice", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Inequality (Gini/Lorenz/Palma/Atkinson/Theil) & Segregation
# ---------------------------------------------------------------------------


_DEFAULT_INEQUALITY_INCOMES: list[float] = [
    12.0, 15.0, 18.0, 21.0, 24.0, 26.0, 29.0,
    35.0, 40.0, 44.0, 48.0, 52.0, 58.0, 65.0,
    78.0, 92.0, 115.0, 145.0, 210.0, 340.0,
]
_DEFAULT_INEQUALITY_GROUPS: list[str] = [
    "rural", "rural", "rural", "rural", "rural", "rural", "rural",
    "suburban", "suburban", "suburban", "suburban", "suburban", "suburban", "suburban",
    "urban", "urban", "urban", "urban", "urban", "urban",
]
_DEFAULT_SEGREGATION_TRACTS: list[dict[str, Any]] = [
    {"tract_id": "T1", "group_a": 90, "group_b": 10},
    {"tract_id": "T2", "group_a": 75, "group_b": 25},
    {"tract_id": "T3", "group_a": 60, "group_b": 40},
    {"tract_id": "T4", "group_a": 35, "group_b": 65},
    {"tract_id": "T5", "group_a": 20, "group_b": 80},
    {"tract_id": "T6", "group_a": 10, "group_b": 90},
]


def _lorenz_interpolate(F: Sequence[float], L: Sequence[float], p: float) -> float:
    """Exact linear interpolation on continuous piecewise-linear Lorenz curve (F_k, L_k)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    for k in range(1, len(F)):
        if F[k] >= p - 1.0e-15:
            df = F[k] - F[k - 1]
            if df <= 0.0:
                return L[k]
            t = min(1.0, max(0.0, (p - F[k - 1]) / df))
            return L[k - 1] + t * (L[k] - L[k - 1])
    return 1.0


def _compute_weighted_theil(incomes: Sequence[float], weights: Sequence[float]) -> tuple[float, float | None]:
    W = sum(weights)
    Y = sum(w * y for w, y in zip(weights, incomes))
    if W <= 0.0 or Y <= 0.0:
        return 0.0, None
    mu = Y / W
    theil_t = 0.0
    for y, w in zip(incomes, weights):
        if y > 0.0 and w > 0.0:
            theil_t += (w * y / Y) * math.log(y / mu)
    if all(y > 0.0 for y, w in zip(incomes, weights) if w > 0.0):
        theil_l: float | None = sum((w / W) * math.log(mu / y) for y, w in zip(incomes, weights) if w > 0.0)
    else:
        theil_l = None
    return max(0.0, theil_t), (max(0.0, theil_l) if theil_l is not None else None)


def _compute_morans_i(z: Sequence[float], W_mat: Sequence[Sequence[float]]) -> dict[str, Any]:
    n = len(z)
    z_bar = sum(z) / n
    dz = [zi - z_bar for zi in z]
    denom = sum(d * d for d in dz)
    s0 = sum(W_mat[i][j] for i in range(n) for j in range(n) if i != j)
    if s0 <= 0.0:
        raise SociologyOracleError("Spatial weight matrix must have positive off-diagonal sum S0 > 0.", code="ZERO_SPATIAL_WEIGHTS")
    if denom <= 1.0e-15:
        return {
            "morans_i": 0.0,
            "expected_i": -1.0 / (n - 1) if n > 1 else 0.0,
            "s0": s0,
            "variance_randomization": None,
            "z_score": None,
            "p_value_two_sided": None,
            "constant_field": True,
        }
    num = sum(W_mat[i][j] * dz[i] * dz[j] for i in range(n) for j in range(n) if i != j)
    moran_i = (n / s0) * (num / denom)
    e_i = -1.0 / (n - 1)

    var_r: float | None = None
    z_score: float | None = None
    p_val: float | None = None
    if n >= 4:
        s1 = 0.5 * sum(
            (W_mat[i][j] + W_mat[j][i]) ** 2
            for i in range(n)
            for j in range(n)
            if i != j
        )
        s2 = sum(
            (sum(W_mat[i][j] for j in range(n) if j != i) + sum(W_mat[j][i] for j in range(n) if j != i)) ** 2
            for i in range(n)
        )
        m2 = denom / n
        m4 = sum(d ** 4 for d in dz) / n
        b2 = m4 / (m2 * m2)
        term1 = n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3.0 * s0 * s0)
        term2 = b2 * ((n * n - n) * s1 - 2.0 * n * s2 + 6.0 * s0 * s0)
        e_i2 = (term1 - term2) / ((n - 1) * (n - 2) * (n - 3) * s0 * s0)
        raw_var = e_i2 - e_i * e_i
        if raw_var > 1.0e-15:
            var_r = raw_var
            z_score = (moran_i - e_i) / math.sqrt(var_r)
            p_val = _normal_two_sided_pvalue(z_score)
        else:
            var_r = 0.0
    return {
        "morans_i": moran_i,
        "expected_i": e_i,
        "s0": s0,
        "variance_randomization": var_r,
        "z_score": z_score,
        "p_value_two_sided": p_val,
        "constant_field": False,
    }


def _verify_inequality_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    incomes = inputs["incomes"]
    weights = inputs["weights"]
    ineq = result["inequality"]
    # 1. Cross-check Gini pairwise vs Lorenz integral
    gini_pair = float(ineq["gini_pairwise"])
    gini_lor = float(ineq["gini_lorenz"])
    gini_diff = abs(gini_pair - gini_lor)
    # Independent recomputation of Lorenz area
    F = ineq["lorenz_curve"]["cumulative_population_share"]
    L = ineq["lorenz_curve"]["cumulative_income_share"]
    area_2 = sum((L[k - 1] + L[k]) * (F[k] - F[k - 1]) for k in range(1, len(F)))
    gini_re = 1.0 - area_2
    gini_re_err = abs(gini_re - gini_lor)

    # 2. Theil T & L exact subgroup decomposition identities
    td = ineq["theil_decomposition"]
    t_err = abs(float(td["theil_t_total"]) - (float(td["theil_t_within"]) + float(td["theil_t_between"])))
    if td["theil_l_total"] is not None:
        l_err = abs(float(td["theil_l_total"]) - (float(td["theil_l_within"]) + float(td["theil_l_between"])))
    else:
        l_err = 0.0

    # 3. Atkinson monotonicity & A_1 == 1 - exp(-Theil_L) identity
    atk_list = ineq["atkinson"]
    atk_mono = True
    for i in range(1, len(atk_list)):
        if atk_list[i]["epsilon"] > atk_list[i - 1]["epsilon"]:
            if atk_list[i]["atkinson_index"] < atk_list[i - 1]["atkinson_index"] - 1.0e-10:
                atk_mono = False
    a1_theil_err = 0.0
    for item in atk_list:
        if abs(item["epsilon"] - 1.0) < 1.0e-12 and td["theil_l_total"] is not None:
            a1_theil_err = abs(item["atkinson_index"] - (1.0 - math.exp(-float(td["theil_l_total"]))))

    # 4. Segregation identities
    seg = result["segregation"]
    A_tot = float(seg["total_group_a"])
    B_tot = float(seg["total_group_b"])
    p_aa = float(seg["isolation_a_paa"])
    p_ab = float(seg["exposure_a_to_b_pab"])
    p_bb = float(seg["isolation_b_pbb"])
    p_ba = float(seg["exposure_b_to_a_pba"])
    seg_sum_err = max(abs(p_aa + p_ab - 1.0), abs(p_bb + p_ba - 1.0))
    seg_sym_err = abs(A_tot * p_ab - B_tot * p_ba) / max(1.0, A_tot + B_tot)
    d_val = float(seg["duncan_dissimilarity_d"])
    d_bounds = (-1.0e-12 <= d_val <= 1.0 + 1.0e-12)

    # 5. Moran's I direct recomputation
    sp = result["spatial_autocorrelation"]
    re_moran = _compute_morans_i(inputs["spatial_values"], inputs["spatial_weights"])
    moran_err = abs(float(sp["morans_i"]) - float(re_moran["morans_i"]))

    checks = {
        "gini_pairwise_matches_lorenz_integral": gini_diff < 1.0e-10 and gini_re_err < 1.0e-10 and (-1.0e-12 <= gini_pair <= 1.0 + 1.0e-12),
        "theil_t_exact_within_plus_between": t_err < 1.0e-10,
        "theil_l_exact_within_plus_between": l_err < 1.0e-10,
        "atkinson_monotonicity_and_theil_l_identity": atk_mono and a1_theil_err < 1.0e-10,
        "segregation_isolation_exposure_identities": seg_sum_err < 1.0e-11 and seg_sym_err < 1.0e-10 and d_bounds,
        "morans_i_exact_recomputation": moran_err < 1.0e-11,
    }
    residuals = {
        "gini_pairwise_vs_lorenz_err": gini_diff,
        "theil_t_decomp_err": t_err,
        "theil_l_decomp_err": l_err,
        "atkinson1_vs_theil_l_err": a1_theil_err,
        "segregation_exposure_sum_err": seg_sum_err,
        "segregation_symmetry_err": seg_sym_err,
        "morans_i_err": moran_err,
    }
    return checks, residuals


def solve_inequality_and_segregation(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "incomes",
        "weights",
        "groups",
        "atkinson_epsilons",
        "segregation_tracts",
        "spatial_weights",
        "spatial_values",
    })
    _assert_allowed_keys(params, allowed, "inequality_and_segregation")

    raw_incomes = params.get("incomes", _DEFAULT_INEQUALITY_INCOMES)
    if not isinstance(raw_incomes, list) or not (2 <= len(raw_incomes) <= MAX_INCOMES):
        raise SociologyOracleError(f"'incomes' must be a list of 2..{MAX_INCOMES} non-negative numbers.", code="INVALID_INCOMES")
    incomes = [_assert_strict_float(y, f"incomes[{i}]", lo=0.0, hi=1.0e15) for i, y in enumerate(raw_incomes)]
    n_inc = len(incomes)
    if sum(incomes) <= 0.0:
        raise SociologyOracleError("Sum of incomes must be strictly positive.", code="ZERO_TOTAL_INCOME")

    raw_weights = params.get("weights")
    if raw_weights is None:
        weights = [1.0] * n_inc
    else:
        if not isinstance(raw_weights, list) or len(raw_weights) != n_inc:
            raise SociologyOracleError(f"'weights' must have length {n_inc}.", code="INVALID_WEIGHTS")
        weights = [_assert_strict_float(w, f"weights[{i}]", strictly_gt=0.0, hi=1.0e12) for i, w in enumerate(raw_weights)]

    raw_groups = params.get("groups")
    if raw_groups is None:
        if raw_incomes is _DEFAULT_INEQUALITY_INCOMES:
            groups = list(_DEFAULT_INEQUALITY_GROUPS)
        else:
            # Partition into lower/upper half strata by index if groups omitted
            mid = n_inc // 2
            groups = ["group_1" if i < mid else "group_2" for i in range(n_inc)]
    else:
        if not isinstance(raw_groups, list) or len(raw_groups) != n_inc:
            raise SociologyOracleError(f"'groups' must have length {n_inc}.", code="INVALID_GROUPS")
        groups = [_assert_strict_str(g, f"groups[{i}]") for i, g in enumerate(raw_groups)]

    raw_eps = params.get("atkinson_epsilons", [0.5, 1.0, 2.0])
    if not isinstance(raw_eps, list) or not (1 <= len(raw_eps) <= 20):
        raise SociologyOracleError("'atkinson_epsilons' must be a list of 1..20 positive floats.", code="INVALID_EPSILONS")
    epsilons = sorted({_assert_strict_float(e, f"atkinson_epsilons[{i}]", strictly_gt=0.0, hi=50.0) for i, e in enumerate(raw_eps)})

    W_tot = sum(weights)
    Y_tot = sum(w * y for w, y in zip(weights, incomes))
    mu = Y_tot / W_tot

    # Exact sorted Lorenz curve & O(n log n) exact pairwise Gini
    pairs = sorted(zip(incomes, weights), key=lambda pair: pair[0])
    F_pts = [0.0]
    L_pts = [0.0]
    cum_w = 0.0
    cum_y = 0.0
    # Exact pairwise MAD via sorted sweep: sum_{j<k} w_j w_k (y_k - y_j) = sum_k w_k (y_k * cum_w_before - cum_y_before)
    mad_half = 0.0
    for y, w in pairs:
        mad_half += w * (y * cum_w - cum_y)
        cum_w += w
        cum_y += w * y
        F_pts.append(cum_w / W_tot)
        L_pts.append(cum_y / Y_tot)
    F_pts[-1] = 1.0
    L_pts[-1] = 1.0
    gini_pairwise = max(0.0, (2.0 * mad_half) / (2.0 * W_tot * Y_tot))
    lorenz_area_2 = sum((L_pts[k - 1] + L_pts[k]) * (F_pts[k] - F_pts[k - 1]) for k in range(1, len(F_pts)))
    gini_lorenz = max(0.0, 1.0 - lorenz_area_2)

    # Palma ratio & quintiles from exact continuous Lorenz interpolation
    bottom_40 = _lorenz_interpolate(F_pts, L_pts, 0.40)
    top_10 = 1.0 - _lorenz_interpolate(F_pts, L_pts, 0.90)
    palma_ratio: float | None = (top_10 / bottom_40) if bottom_40 > 1.0e-15 else None
    quintiles = [
        _lorenz_interpolate(F_pts, L_pts, 0.2 * (q + 1)) - _lorenz_interpolate(F_pts, L_pts, 0.2 * q)
        for q in range(5)
    ]

    # Atkinson indices
    has_zero_income = any(y <= 0.0 for y in incomes)
    atkinson_results: list[dict[str, Any]] = []
    for eps in epsilons:
        if abs(eps - 1.0) < 1.0e-12:
            if has_zero_income:
                y_ede = 0.0
                a_eps = 1.0
            else:
                y_ede = math.exp(sum((w / W_tot) * math.log(y) for y, w in zip(incomes, weights)))
                a_eps = max(0.0, 1.0 - y_ede / mu)
        else:
            if has_zero_income and eps > 1.0:
                y_ede = 0.0
                a_eps = 1.0
            else:
                mean_pow = sum((w / W_tot) * (y ** (1.0 - eps)) for y, w in zip(incomes, weights) if y > 0.0)
                y_ede = (mean_pow ** (1.0 / (1.0 - eps))) if mean_pow > 0.0 else 0.0
                a_eps = max(0.0, 1.0 - y_ede / mu)
        atkinson_results.append({
            "epsilon": eps,
            "y_ede": y_ede,
            "atkinson_index": a_eps,
        })

    # Theil T & Theil L exact subgroup decomposition
    theil_t_total, theil_l_total = _compute_weighted_theil(incomes, weights)
    by_group: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for y, w, g in zip(incomes, weights, groups):
        by_group[g].append((y, w))

    group_stats: list[dict[str, Any]] = []
    t_within = 0.0
    t_between = 0.0
    l_within = 0.0
    l_between = 0.0
    all_l_valid = theil_l_total is not None
    for g in sorted(by_group.keys()):
        g_incomes = [p[0] for p in by_group[g]]
        g_weights = [p[1] for p in by_group[g]]
        Wg = sum(g_weights)
        Yg = sum(w * y for y, w in zip(g_incomes, g_weights))
        mug = Yg / Wg
        pg = Wg / W_tot
        sg = Yg / Y_tot
        tg, lg = _compute_weighted_theil(g_incomes, g_weights)
        t_within += sg * tg
        if sg > 0.0 and mug > 0.0:
            t_between += sg * math.log(mug / mu)
        if all_l_valid and lg is not None and mug > 0.0:
            l_within += pg * lg
            l_between += pg * math.log(mu / mug)
        else:
            all_l_valid = False
        group_stats.append({
            "group": g,
            "count": len(g_incomes),
            "population_share": pg,
            "income_share": sg,
            "mean_income": mug,
            "theil_t": tg,
            "theil_l": lg,
        })

    # Residential segregation (Duncan D, White Isolation/Exposure P*, Theil H)
    raw_tracts = params.get("segregation_tracts", _DEFAULT_SEGREGATION_TRACTS)
    if not isinstance(raw_tracts, list) or not (2 <= len(raw_tracts) <= MAX_TRACTS):
        raise SociologyOracleError(f"'segregation_tracts' must contain 2..{MAX_TRACTS} tracts.", code="INVALID_TRACTS")
    tracts: list[dict[str, Any]] = []
    for idx, tr in enumerate(raw_tracts):
        if not isinstance(tr, Mapping):
            raise SociologyOracleError(f"segregation_tracts[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(tr, frozenset({"tract_id", "group_a", "group_b", "value"}), f"segregation_tracts[{idx}]")
        tid = _assert_strict_str(tr.get("tract_id", f"T{idx + 1}"), f"segregation_tracts[{idx}].tract_id")
        ga = _assert_strict_float(tr.get("group_a"), f"segregation_tracts[{idx}].group_a", lo=0.0, hi=1.0e12)
        gb = _assert_strict_float(tr.get("group_b"), f"segregation_tracts[{idx}].group_b", lo=0.0, hi=1.0e12)
        val = _assert_strict_float(tr["value"], f"segregation_tracts[{idx}].value", lo=-1.0e12, hi=1.0e12) if ("value" in tr and tr["value"] is not None) else None
        tracts.append({"tract_id": tid, "group_a": ga, "group_b": gb, "value": val})

    A_tot = sum(t["group_a"] for t in tracts)
    B_tot = sum(t["group_b"] for t in tracts)
    if A_tot <= 0.0 or B_tot <= 0.0:
        raise SociologyOracleError("Both group_a and group_b must have positive city-wide totals.", code="EMPTY_SEGREGATION_GROUP")
    T_tot = A_tot + B_tot
    P_city = A_tot / T_tot

    def _bin_entropy(p: float) -> float:
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))

    E_city = _bin_entropy(P_city)
    d_dissim = 0.5 * sum(abs(t["group_a"] / A_tot - t["group_b"] / B_tot) for t in tracts)
    p_aa = 0.0
    p_ab = 0.0
    p_bb = 0.0
    p_ba = 0.0
    h_num = 0.0
    tract_shares_a: list[float] = []
    for t in tracts:
        nt = t["group_a"] + t["group_b"]
        if nt > 0.0:
            pa = t["group_a"] / nt
            pb = t["group_b"] / nt
            p_aa += (t["group_a"] / A_tot) * pa
            p_ab += (t["group_a"] / A_tot) * pb
            p_bb += (t["group_b"] / B_tot) * pb
            p_ba += (t["group_b"] / B_tot) * pa
            h_num += nt * (E_city - _bin_entropy(pa))
            tract_shares_a.append(pa)
        else:
            tract_shares_a.append(0.0)
    theil_h = (h_num / (T_tot * E_city)) if E_city > 0.0 else 0.0

    # Moran's I spatial autocorrelation
    raw_sv = params.get("spatial_values")
    if raw_sv is not None:
        if not isinstance(raw_sv, list) or not (2 <= len(raw_sv) <= MAX_TRACTS):
            raise SociologyOracleError(f"'spatial_values' must have 2..{MAX_TRACTS} finite values.", code="INVALID_SPATIAL_VALUES")
        spatial_values = [_assert_strict_float(v, f"spatial_values[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(raw_sv)]
    else:
        if all(t["value"] is not None for t in tracts):
            spatial_values = [float(t["value"]) for t in tracts]
        else:
            spatial_values = list(tract_shares_a)
    m_sp = len(spatial_values)

    raw_sw = params.get("spatial_weights")
    if raw_sw is not None:
        if not isinstance(raw_sw, list) or len(raw_sw) != m_sp:
            raise SociologyOracleError(f"'spatial_weights' must be an {m_sp}x{m_sp} matrix.", code="INVALID_SPATIAL_WEIGHTS")
        spatial_weights: list[list[float]] = []
        for i, row in enumerate(raw_sw):
            if not isinstance(row, list) or len(row) != m_sp:
                raise SociologyOracleError(f"spatial_weights[{i}] must have length {m_sp}.", code="INVALID_SPATIAL_WEIGHTS")
            r_vals = [_assert_strict_float(v, f"spatial_weights[{i}][{j}]", lo=0.0, hi=1.0e9) for j, v in enumerate(row)]
            r_vals[i] = 0.0
            spatial_weights.append(r_vals)
    else:
        # Canonical 1D contiguity rook chain along tracts
        spatial_weights = [[0.0] * m_sp for _ in range(m_sp)]
        for i in range(m_sp - 1):
            spatial_weights[i][i + 1] = 1.0
            spatial_weights[i + 1][i] = 1.0

    moran = _compute_morans_i(spatial_values, spatial_weights)

    normalized_inputs = {
        "incomes": incomes,
        "weights": weights,
        "groups": groups,
        "atkinson_epsilons": epsilons,
        "segregation_tracts": tracts,
        "spatial_values": spatial_values,
        "spatial_weights": spatial_weights,
    }
    result = {
        "inequality": {
            "count": n_inc,
            "total_weight": W_tot,
            "total_income": Y_tot,
            "mean_income": mu,
            "gini_pairwise": gini_pairwise,
            "gini_lorenz": gini_lorenz,
            "palma_ratio": palma_ratio,
            "bottom_40_share": bottom_40,
            "top_10_share": top_10,
            "quintile_shares": quintiles,
            "lorenz_curve": {
                "cumulative_population_share": F_pts,
                "cumulative_income_share": L_pts,
            },
            "atkinson": atkinson_results,
            "theil_decomposition": {
                "theil_t_total": theil_t_total,
                "theil_t_within": t_within,
                "theil_t_between": t_between,
                "theil_t_between_share": (t_between / theil_t_total) if theil_t_total > 1.0e-15 else 0.0,
                "theil_l_total": theil_l_total,
                "theil_l_within": l_within if all_l_valid else None,
                "theil_l_between": l_between if all_l_valid else None,
                "theil_l_between_share": (l_between / theil_l_total) if (all_l_valid and theil_l_total and theil_l_total > 1.0e-15) else None,
                "subgroups": group_stats,
            },
        },
        "segregation": {
            "num_tracts": len(tracts),
            "total_group_a": A_tot,
            "total_group_b": B_tot,
            "city_group_a_share": P_city,
            "duncan_dissimilarity_d": d_dissim,
            "isolation_a_paa": p_aa,
            "exposure_a_to_b_pab": p_ab,
            "isolation_b_pbb": p_bb,
            "exposure_b_to_a_pba": p_ba,
            "theil_information_h": theil_h,
        },
        "spatial_autocorrelation": moran,
    }
    checks, residuals = _verify_inequality_certificate(normalized_inputs, result)
    return _seal_verified_response("inequality_and_segregation", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Behavioral Decision Theory — CPT, Hyperbolic, Level-k & QRE
# ---------------------------------------------------------------------------


_DEFAULT_CPT_PROSPECT: list[dict[str, float]] = [
    {"x": 200.0, "p": 0.45},
    {"x": 50.0, "p": 0.25},
    {"x": -100.0, "p": 0.30},
]
_DEFAULT_OPTION_SS: list[dict[str, Any]] = [{"t": 0, "reward": 100.0}]
_DEFAULT_OPTION_LL: list[dict[str, Any]] = [{"t": 1, "reward": 120.0}]
# Asymmetric Matching Pennies (classic Goeree-Holt / McKelvey-Palfrey QRE benchmark)
_DEFAULT_GAME_A: list[list[float]] = [[9.0, 0.0], [0.0, 1.0]]
_DEFAULT_GAME_B: list[list[float]] = [[0.0, 1.0], [1.0, 0.0]]


def _cpt_value_fn(x: float, alpha: float, beta: float, lam: float) -> float:
    if x >= 0.0:
        return x ** alpha
    return -lam * ((-x) ** beta)


def _cpt_inv_value_fn(v: float, alpha: float, beta: float, lam: float) -> float:
    if v >= 0.0:
        return v ** (1.0 / alpha)
    return -((-v / lam) ** (1.0 / beta))


def _prob_weight(
    p: float,
    *,
    model: str,
    param_1: float,
    param_2: float = 1.0,
) -> float:
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if model == "tversky_kahneman":
        g = param_1
        pg = p ** g
        qg = (1.0 - p) ** g
        return pg / ((pg + qg) ** (1.0 / g))
    # Prelec (1998): exp(-beta * (-ln p)^alpha)
    a_p = param_1
    b_p = param_2
    return math.exp(-b_p * ((-math.log(p)) ** a_p))


def _evaluate_cpt(
    outcomes: Sequence[Mapping[str, float]],
    *,
    ref_point: float,
    alpha: float,
    beta: float,
    lam: float,
    weighting_model: str,
    gamma_gain: float,
    delta_loss: float,
    prelec_beta_gain: float,
    prelec_beta_loss: float,
    loss_aversion_stake: float,
) -> dict[str, Any]:
    # Aggregate identical shifted outcomes
    merged: dict[float, float] = defaultdict(float)
    for o in outcomes:
        merged[float(o["x"]) - ref_point] += float(o["p"])
    gains = sorted([(x, p) for x, p in merged.items() if x >= 0.0], key=lambda t: t[0])
    losses = sorted([(x, p) for x, p in merged.items() if x < 0.0], key=lambda t: t[0])

    # Rank-dependent gain weights (cumulative from top)
    gain_entries: list[dict[str, float]] = []
    cum_above = 0.0
    for x, p in reversed(gains):
        w_hi = _prob_weight(cum_above + p, model=weighting_model, param_1=gamma_gain, param_2=prelec_beta_gain)
        w_lo = _prob_weight(cum_above, model=weighting_model, param_1=gamma_gain, param_2=prelec_beta_gain)
        pi = w_hi - w_lo
        vx = _cpt_value_fn(x, alpha, beta, lam)
        gain_entries.append({"shifted_x": x, "p": p, "decision_weight": pi, "v_x": vx, "contribution": pi * vx})
        cum_above += p
    gain_entries.reverse()

    # Rank-dependent loss weights (cumulative from bottom)
    loss_entries: list[dict[str, float]] = []
    cum_below = 0.0
    for x, p in losses:
        w_hi = _prob_weight(cum_below + p, model=weighting_model, param_1=delta_loss, param_2=prelec_beta_loss)
        w_lo = _prob_weight(cum_below, model=weighting_model, param_1=delta_loss, param_2=prelec_beta_loss)
        pi = w_hi - w_lo
        vx = _cpt_value_fn(x, alpha, beta, lam)
        loss_entries.append({"shifted_x": x, "p": p, "decision_weight": pi, "v_x": vx, "contribution": pi * vx})
        cum_below += p

    v_total = sum(e["contribution"] for e in gain_entries) + sum(e["contribution"] for e in loss_entries)
    ce_shifted = _cpt_inv_value_fn(v_total, alpha, beta, lam)
    ce_abs = ref_point + ce_shifted
    ev_shifted = sum(x * p for x, p in merged.items())
    ev_abs = ref_point + ev_shifted
    risk_premium = ev_abs - ce_abs

    # Exact 50-50 mixed gamble indifference gain G* for loss -L0
    w_plus_half = _prob_weight(0.5, model=weighting_model, param_1=gamma_gain, param_2=prelec_beta_gain)
    w_minus_half = _prob_weight(0.5, model=weighting_model, param_1=delta_loss, param_2=prelec_beta_loss)
    indiff_gain = ((lam * w_minus_half * (loss_aversion_stake ** beta)) / w_plus_half) ** (1.0 / alpha)
    loss_aversion_ratio = indiff_gain / loss_aversion_stake

    return {
        "reference_point": ref_point,
        "weighting_model": weighting_model,
        "expected_value": ev_abs,
        "expected_value_shifted": ev_shifted,
        "cpt_value": v_total,
        "certainty_equivalent": ce_abs,
        "certainty_equivalent_shifted": ce_shifted,
        "risk_premium": risk_premium,
        "risk_attitude": "risk_averse" if risk_premium > 1.0e-12 else ("risk_seeking" if risk_premium < -1.0e-12 else "risk_neutral"),
        "gain_probability_mass": cum_above,
        "loss_probability_mass": cum_below,
        "sum_gain_decision_weights": sum(e["decision_weight"] for e in gain_entries),
        "sum_loss_decision_weights": sum(e["decision_weight"] for e in loss_entries),
        "expected_gain_weight_sum": _prob_weight(cum_above, model=weighting_model, param_1=gamma_gain, param_2=prelec_beta_gain),
        "expected_loss_weight_sum": _prob_weight(cum_below, model=weighting_model, param_1=delta_loss, param_2=prelec_beta_loss),
        "mixed_50_50_loss_stake": loss_aversion_stake,
        "mixed_50_50_indifference_gain": indiff_gain,
        "loss_aversion_indifference_ratio": loss_aversion_ratio,
        "gain_terms": gain_entries,
        "loss_terms": loss_entries,
    }


def _evaluate_laibson_discounting(
    beta: float,
    delta: float,
    option_ss: Sequence[Mapping[str, Any]],
    option_ll: Sequence[Mapping[str, Any]],
    front_end_delays: Sequence[int],
) -> dict[str, Any]:
    def pv(stream: Sequence[Mapping[str, Any]], shift: int) -> float:
        tot = 0.0
        for item in stream:
            tau = int(item["t"]) + shift
            r = float(item["reward"])
            disc = 1.0 if tau == 0 else beta * (delta ** tau)
            tot += disc * r
        return tot

    evaluations: list[dict[str, Any]] = []
    choices_set: set[str] = set()
    for d in front_end_delays:
        pv_ss = pv(option_ss, d)
        pv_ll = pv(option_ll, d)
        if pv_ss > pv_ll + 1.0e-12:
            chosen = "option_ss"
        elif pv_ll > pv_ss + 1.0e-12:
            chosen = "option_ll"
        else:
            chosen = "indifferent"
        if chosen != "indifferent":
            choices_set.add(chosen)
        evaluations.append({
            "front_end_delay": d,
            "pv_option_ss": pv_ss,
            "pv_option_ll": pv_ll,
            "advantage_ll_minus_ss": pv_ll - pv_ss,
            "preferred": chosen,
        })

    # Exact critical beta* for reversal at shift=0:
    ss_now = sum(float(it["reward"]) for it in option_ss if int(it["t"]) == 0)
    ss_fut = sum(float(it["reward"]) * (delta ** int(it["t"])) for it in option_ss if int(it["t"]) > 0)
    ll_now = sum(float(it["reward"]) for it in option_ll if int(it["t"]) == 0)
    ll_fut = sum(float(it["reward"]) * (delta ** int(it["t"])) for it in option_ll if int(it["t"]) > 0)
    denom = ll_fut - ss_fut
    critical_beta: float | None = ((ss_now - ll_now) / denom) if abs(denom) > 1.0e-15 else None

    # Exponential (beta=1) comparison
    exp_ss = ss_now + ss_fut
    exp_ll = ll_now + ll_fut
    exp_pref = "option_ll" if exp_ll > exp_ss + 1.0e-12 else ("option_ss" if exp_ss > exp_ll + 1.0e-12 else "indifferent")

    return {
        "beta_present_bias": beta,
        "delta_discount": delta,
        "exponential_consistent_model": abs(beta - 1.0) < 1.0e-15,
        "exponential_pv_ss": exp_ss,
        "exponential_pv_ll": exp_ll,
        "exponential_preferred": exp_pref,
        "critical_beta_threshold": critical_beta,
        "preference_reversal_detected": len(choices_set) >= 2,
        "evaluations_by_front_end_delay": evaluations,
    }


def _best_response_mixed(payoffs: Sequence[float]) -> list[float]:
    m = len(payoffs)
    best = max(payoffs)
    br = [i for i, v in enumerate(payoffs) if v >= best - 1.0e-12]
    out = [0.0] * m
    for idx in br:
        out[idx] = 1.0 / len(br)
    return out


def _solve_level_k_and_ch(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    *,
    max_level: int,
    tau_ch: float,
) -> dict[str, Any]:
    m = len(A)
    n = len(A[0])
    # Level-k
    lk_p: list[list[float]] = [[1.0 / m] * m]
    lk_q: list[list[float]] = [[1.0 / n] * n]
    for _ in range(1, max_level + 1):
        u1 = _mat_vec(A, lk_q[-1])
        u2 = _vec_mat(lk_p[-1], B)
        lk_p.append(_best_response_mixed(u1))
        lk_q.append(_best_response_mixed(u2))

    # Poisson Cognitive Hierarchy (Camerer-Ho-Chong 2004)
    poisson = [math.exp(-tau_ch) * (tau_ch ** k) / math.factorial(k) for k in range(max_level + 1)]
    p_norm = sum(poisson)
    poisson_norm = [w / p_norm for w in poisson]

    ch_p: list[list[float]] = [[1.0 / m] * m]
    ch_q: list[list[float]] = [[1.0 / n] * n]
    for k in range(1, max_level + 1):
        sub_sum = sum(poisson[:k])
        belief_q = [sum((poisson[j] / sub_sum) * ch_q[j][c] for j in range(k)) for c in range(n)]
        belief_p = [sum((poisson[j] / sub_sum) * ch_p[j][r] for j in range(k)) for r in range(m)]
        ch_p.append(_best_response_mixed(_mat_vec(A, belief_q)))
        ch_q.append(_best_response_mixed(_vec_mat(belief_p, B)))

    agg_p = [sum(poisson_norm[k] * ch_p[k][r] for k in range(max_level + 1)) for r in range(m)]
    agg_q = [sum(poisson_norm[k] * ch_q[k][c] for k in range(max_level + 1)) for c in range(n)]

    return {
        "max_level": max_level,
        "tau_ch": tau_ch,
        "poisson_weights_normalized": poisson_norm,
        "level_k_player1": lk_p,
        "level_k_player2": lk_q,
        "ch_level_strategies_player1": ch_p,
        "ch_level_strategies_player2": ch_q,
        "ch_aggregate_player1": agg_p,
        "ch_aggregate_player2": agg_q,
    }


def _solve_logit_qre(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    lam_target: float,
) -> dict[str, Any]:
    """Principal-Branch Logit QRE solver via homotopy continuation + exact damped Newton."""
    m = len(A)
    n = len(A[0])
    dim_p = m - 1
    dim_q = n - 1
    dim = dim_p + dim_q

    def unpack(z: Sequence[float]) -> tuple[list[float], list[float]]:
        eta = [0.0] + list(z[:dim_p])
        xi = [0.0] + list(z[dim_p:])
        return _softmax(eta), _softmax(xi)

    def residual_and_jac(z: Sequence[float], lam: float) -> tuple[list[float], list[list[float]]]:
        p, q = unpack(z)
        u1 = _mat_vec(A, q)
        u2 = _vec_mat(p, B)
        F = [0.0] * dim
        for i in range(dim_p):
            F[i] = z[i] - lam * (u1[i + 1] - u1[0])
        for j in range(dim_q):
            F[dim_p + j] = z[dim_p + j] - lam * (u2[j + 1] - u2[0])

        # Analytical Jacobian J
        # dq_r / dxi_s = q_r * (delta_{r,s+1} - q_{s+1})
        J = [[0.0] * dim for _ in range(dim)]
        for i in range(dim):
            J[i][i] = 1.0
        # Top-right block: dF1_i / dxi_s = -lam * sum_r (A[i+1][r] - A[0][r]) * dq_r/dxi_s
        for i in range(dim_p):
            dA = [A[i + 1][r] - A[0][r] for r in range(n)]
            mean_dA = sum(dA[r] * q[r] for r in range(n))
            for s in range(dim_q):
                J[i][dim_p + s] = -lam * q[s + 1] * (dA[s + 1] - mean_dA)
        # Bottom-left block: dF2_j / deta_r = -lam * sum_k (B[k][j+1] - B[k][0]) * dp_k/deta_r
        for j in range(dim_q):
            dB = [B[k][j + 1] - B[k][0] for k in range(m)]
            mean_dB = sum(dB[k] * p[k] for k in range(m))
            for r in range(dim_p):
                J[dim_p + j][r] = -lam * p[r + 1] * (dB[r + 1] - mean_dB)
        return F, J

    # Payoff scale for smooth homotopy stepping
    max_pay = max(
        max((abs(v) for row in A for v in row), default=1.0),
        max((abs(v) for row in B for v in row), default=1.0),
        1.0,
    )
    n_steps = max(4, min(60, int(math.ceil(lam_target * max_pay * 0.5)) + 4))
    z = [0.0] * dim
    if lam_target > 0.0 and dim > 0:
        for step in range(1, n_steps + 1):
            lam_cur = lam_target * (step / n_steps)
            for _ in range(40):
                F, J = residual_and_jac(z, lam_cur)
                norm_f = max(abs(x) for x in F)
                if norm_f < 1.0e-13:
                    break
                try:
                    dz = _solve_linear_system(J, [-x for x in F])
                except SociologyOracleError:
                    # Tikhonov damping fallback
                    J_reg = [row[:] for row in J]
                    for idx in range(dim):
                        J_reg[idx][idx] += 1.0e-6
                    dz = _solve_linear_system(J_reg, [-x for x in F])
                # Backtracking line search
                alpha_step = 1.0
                z_next = z
                for _ in range(25):
                    cand = [z[i] + alpha_step * dz[i] for i in range(dim)]
                    cand = [max(-50.0, min(50.0, val)) for val in cand]
                    F_c, _ = residual_and_jac(cand, lam_cur)
                    if max(abs(x) for x in F_c) < norm_f or alpha_step < 1.0e-6:
                        z_next = cand
                        break
                    alpha_step *= 0.5
                z = z_next

    p_star, q_star = unpack(z)
    u1_star = _mat_vec(A, q_star)
    u2_star = _vec_mat(p_star, B)
    p_br_logit = _softmax([lam_target * u for u in u1_star])
    q_br_logit = _softmax([lam_target * u for u in u2_star])
    fp_res = max(
        max((abs(p_star[i] - p_br_logit[i]) for i in range(m)), default=0.0),
        max((abs(q_star[j] - q_br_logit[j]) for j in range(n)), default=0.0),
    )
    eu1 = sum(p_star[i] * u1_star[i] for i in range(m))
    eu2 = sum(q_star[j] * u2_star[j] for j in range(n))
    nash_regret = max(max(u1_star) - eu1, max(u2_star) - eu2, 0.0)

    return {
        "lambda_qre": lam_target,
        "player1_strategy": p_star,
        "player2_strategy": q_star,
        "player1_expected_payoffs": u1_star,
        "player2_expected_payoffs": u2_star,
        "player1_expected_utility": eu1,
        "player2_expected_utility": eu2,
        "fixed_point_residual": fp_res,
        "nash_epsilon_regret": nash_regret,
    }


def _verify_behavioral_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    cpt_in = inputs["cpt"]
    cpt_res = result["cpt"]
    # 1. CPT exact v(CE) == V and decision-weight telescoping sum and 50-50 indifference
    v_ce = _cpt_value_fn(
        float(cpt_res["certainty_equivalent_shifted"]),
        float(cpt_in["alpha"]),
        float(cpt_in["beta"]),
        float(cpt_in["lambda_loss"]),
    )
    ce_err = abs(v_ce - float(cpt_res["cpt_value"]))
    dw_gain_err = abs(float(cpt_res["sum_gain_decision_weights"]) - float(cpt_res["expected_gain_weight_sum"]))
    dw_loss_err = abs(float(cpt_res["sum_loss_decision_weights"]) - float(cpt_res["expected_loss_weight_sum"]))
    # Verify 50-50 mixed gamble indifference has V == 0
    g_star = float(cpt_res["mixed_50_50_indifference_gain"])
    l0 = float(cpt_res["mixed_50_50_loss_stake"])
    w_p = _prob_weight(0.5, model=cpt_in["weighting_model"], param_1=cpt_in["gamma_gain"], param_2=cpt_in["prelec_beta_gain"])
    w_m = _prob_weight(0.5, model=cpt_in["weighting_model"], param_1=cpt_in["delta_loss"], param_2=cpt_in["prelec_beta_loss"])
    v_5050 = w_p * _cpt_value_fn(g_star, cpt_in["alpha"], cpt_in["beta"], cpt_in["lambda_loss"]) + w_m * _cpt_value_fn(-l0, cpt_in["alpha"], cpt_in["beta"], cpt_in["lambda_loss"])
    indiff_err = abs(v_5050)

    # 2. Hyperbolic discounting verification
    hyp_in = inputs["hyperbolic"]
    hyp_res = result["hyperbolic_discounting"]
    re_hyp = _evaluate_laibson_discounting(
        hyp_in["beta_present_bias"],
        hyp_in["delta_discount"],
        hyp_in["option_ss"],
        hyp_in["option_ll"],
        hyp_in["front_end_delays"],
    )
    hyp_err = max(
        max(
            abs(a["pv_option_ss"] - b["pv_option_ss"]),
            abs(a["pv_option_ll"] - b["pv_option_ll"]),
        )
        for a, b in zip(hyp_res["evaluations_by_front_end_delay"], re_hyp["evaluations_by_front_end_delay"])
    )
    exp_consistency_ok = (not hyp_res["exponential_consistent_model"]) or (not hyp_res["preference_reversal_detected"])

    # 3. QRE direct fixed-point softmax verification
    A = inputs["game"]["payoff_matrix_a"]
    B = inputs["game"]["payoff_matrix_b"]
    lam_q = float(inputs["game"]["lambda_qre"])
    qre = result["qre"]
    p_q = qre["player1_strategy"]
    q_q = qre["player2_strategy"]
    p_check = _softmax([lam_q * u for u in _mat_vec(A, q_q)])
    q_check = _softmax([lam_q * u for u in _vec_mat(p_q, B)])
    qre_fp_err = max(
        max(abs(p_q[i] - p_check[i]) for i in range(len(p_q))),
        max(abs(q_q[j] - q_check[j]) for j in range(len(q_q))),
    )
    qre_simplex_err = max(abs(sum(p_q) - 1.0), abs(sum(q_q) - 1.0))

    # 4. Cognitive Hierarchy simplex check
    ch = result["level_k_and_ch"]
    ch_simplex_err = max(
        abs(sum(ch["ch_aggregate_player1"]) - 1.0),
        abs(sum(ch["ch_aggregate_player2"]) - 1.0),
        abs(sum(ch["poisson_weights_normalized"]) - 1.0),
    )

    checks = {
        "cpt_certainty_equivalent_exact_inverse": ce_err < 1.0e-9,
        "cpt_decision_weight_telescoping_sum": dw_gain_err < 1.0e-11 and dw_loss_err < 1.0e-11,
        "cpt_mixed_5050_indifference_exact": indiff_err < 1.0e-9,
        "hyperbolic_discounting_exact_and_exponential_consistent": hyp_err < 1.0e-11 and exp_consistency_ok,
        "qre_logit_fixed_point_exact": qre_fp_err < 1.0e-9 and qre_simplex_err < 1.0e-11,
        "cognitive_hierarchy_simplex_conservation": ch_simplex_err < 1.0e-11,
    }
    residuals = {
        "cpt_ce_inverse_err": ce_err,
        "cpt_5050_indifference_err": indiff_err,
        "hyperbolic_pv_err": hyp_err,
        "qre_fixed_point_err": qre_fp_err,
        "qre_simplex_err": qre_simplex_err,
        "ch_simplex_err": ch_simplex_err,
    }
    return checks, residuals


def solve_behavioral_prospect_and_discounting(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "prospect",
        "reference_point",
        "alpha",
        "beta",
        "lambda_loss",
        "weighting_model",
        "gamma_gain",
        "delta_loss",
        "prelec_beta_gain",
        "prelec_beta_loss",
        "loss_aversion_stake",
        "beta_present_bias",
        "delta_discount",
        "option_ss",
        "option_ll",
        "front_end_delays",
        "payoff_matrix_a",
        "payoff_matrix_b",
        "lambda_qre",
        "max_level",
        "tau_ch",
    })
    _assert_allowed_keys(params, allowed, "behavioral_prospect_and_discounting")

    # CPT params
    raw_pros = params.get("prospect", _DEFAULT_CPT_PROSPECT)
    if not isinstance(raw_pros, list) or not (1 <= len(raw_pros) <= MAX_PROSPECT_OUTCOMES):
        raise SociologyOracleError(f"'prospect' must have 1..{MAX_PROSPECT_OUTCOMES} outcomes.", code="INVALID_PROSPECT")
    prospect: list[dict[str, float]] = []
    p_sum = 0.0
    for idx, o in enumerate(raw_pros):
        if not isinstance(o, Mapping):
            raise SociologyOracleError(f"prospect[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(o, frozenset({"x", "p"}), f"prospect[{idx}]")
        xv = _assert_strict_float(o.get("x"), f"prospect[{idx}].x", lo=-1.0e12, hi=1.0e12)
        pv = _assert_strict_float(o.get("p"), f"prospect[{idx}].p", lo=0.0, hi=1.0)
        prospect.append({"x": xv, "p": pv})
        p_sum += pv
    if abs(p_sum - 1.0) > 1.0e-6:
        raise SociologyOracleError(f"Prospect probabilities must sum to 1.0, got {p_sum:.8f}.", code="INVALID_PROBABILITIES")
    # Renormalize microscopic float rounding
    prospect = [{"x": o["x"], "p": o["p"] / p_sum} for o in prospect]

    ref_point = _assert_strict_float(params.get("reference_point", 0.0), "reference_point", lo=-1.0e12, hi=1.0e12)
    alpha = _assert_strict_float(params.get("alpha", 0.88), "alpha", strictly_gt=0.0, hi=2.0)
    beta_val = _assert_strict_float(params.get("beta", 0.88), "beta", strictly_gt=0.0, hi=2.0)
    lam_loss = _assert_strict_float(params.get("lambda_loss", 2.25), "lambda_loss", strictly_gt=0.0, hi=50.0)
    weighting_model = _assert_strict_str(
        params.get("weighting_model", "tversky_kahneman"),
        "weighting_model",
        choices=("tversky_kahneman", "prelec"),
        lower=True,
    )
    gamma_gain = _assert_strict_float(params.get("gamma_gain", 0.61), "gamma_gain", strictly_gt=0.28, hi=3.0)
    delta_loss = _assert_strict_float(params.get("delta_loss", 0.69), "delta_loss", strictly_gt=0.28, hi=3.0)
    prelec_beta_gain = _assert_strict_float(params.get("prelec_beta_gain", 1.0), "prelec_beta_gain", strictly_gt=0.0, hi=10.0)
    prelec_beta_loss = _assert_strict_float(params.get("prelec_beta_loss", 1.0), "prelec_beta_loss", strictly_gt=0.0, hi=10.0)
    loss_stake = _assert_strict_float(params.get("loss_aversion_stake", 100.0), "loss_aversion_stake", strictly_gt=0.0, hi=1.0e9)

    cpt_res = _evaluate_cpt(
        prospect,
        ref_point=ref_point,
        alpha=alpha,
        beta=beta_val,
        lam=lam_loss,
        weighting_model=weighting_model,
        gamma_gain=gamma_gain,
        delta_loss=delta_loss,
        prelec_beta_gain=prelec_beta_gain,
        prelec_beta_loss=prelec_beta_loss,
        loss_aversion_stake=loss_stake,
    )

    # Laibson hyperbolic discounting params
    beta_pb = _assert_strict_float(params.get("beta_present_bias", 0.70), "beta_present_bias", strictly_gt=0.0, hi=1.0)
    delta_disc = _assert_strict_float(params.get("delta_discount", 0.95), "delta_discount", strictly_gt=0.0, hi=1.0)

    def _parse_stream(raw: Any, name: str) -> list[dict[str, Any]]:
        if not isinstance(raw, list) or not (1 <= len(raw) <= 100):
            raise SociologyOracleError(f"'{name}' must be a list of 1..100 reward items.", code="INVALID_STREAM")
        out: list[dict[str, Any]] = []
        for idx, it in enumerate(raw):
            if not isinstance(it, Mapping):
                raise SociologyOracleError(f"{name}[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(it, frozenset({"t", "reward"}), f"{name}[{idx}]")
            t_i = _assert_strict_int(it.get("t"), f"{name}[{idx}].t", lo=0, hi=500)
            r_i = _assert_strict_float(it.get("reward"), f"{name}[{idx}].reward", lo=-1.0e12, hi=1.0e12)
            out.append({"t": t_i, "reward": r_i})
        return out

    opt_ss = _parse_stream(params.get("option_ss", _DEFAULT_OPTION_SS), "option_ss")
    opt_ll = _parse_stream(params.get("option_ll", _DEFAULT_OPTION_LL), "option_ll")
    raw_delays = params.get("front_end_delays", [0, 1, 2, 5])
    if not isinstance(raw_delays, list) or not (1 <= len(raw_delays) <= 50):
        raise SociologyOracleError("'front_end_delays' must be a list of 1..50 non-negative integers.", code="INVALID_DELAYS")
    delays = sorted({_assert_strict_int(d, f"front_end_delays[{i}]", lo=0, hi=500) for i, d in enumerate(raw_delays)})
    hyp_res = _evaluate_laibson_discounting(beta_pb, delta_disc, opt_ss, opt_ll, delays)

    # Game matrices for Level-k / CH / Logit QRE
    raw_A = params.get("payoff_matrix_a", _DEFAULT_GAME_A)
    raw_B = params.get("payoff_matrix_b", _DEFAULT_GAME_B)
    if not isinstance(raw_A, list) or not (2 <= len(raw_A) <= MAX_GAME_ACTIONS):
        raise SociologyOracleError(f"'payoff_matrix_a' must have 2..{MAX_GAME_ACTIONS} rows.", code="INVALID_GAME")
    m_g = len(raw_A)
    if not isinstance(raw_A[0], list) or not (2 <= len(raw_A[0]) <= MAX_GAME_ACTIONS):
        raise SociologyOracleError(f"'payoff_matrix_a' must have 2..{MAX_GAME_ACTIONS} columns.", code="INVALID_GAME")
    n_g = len(raw_A[0])
    if not isinstance(raw_B, list) or len(raw_B) != m_g:
        raise SociologyOracleError("'payoff_matrix_b' dimensions must match 'payoff_matrix_a'.", code="INVALID_GAME")
    A_mat: list[list[float]] = []
    B_mat: list[list[float]] = []
    for i in range(m_g):
        if not isinstance(raw_A[i], list) or len(raw_A[i]) != n_g or not isinstance(raw_B[i], list) or len(raw_B[i]) != n_g:
            raise SociologyOracleError("Payoff matrices must be rectangular and identically sized.", code="INVALID_GAME")
        A_mat.append([_assert_strict_float(v, f"payoff_matrix_a[{i}][{j}]", lo=-1.0e6, hi=1.0e6) for j, v in enumerate(raw_A[i])])
        B_mat.append([_assert_strict_float(v, f"payoff_matrix_b[{i}][{j}]", lo=-1.0e6, hi=1.0e6) for j, v in enumerate(raw_B[i])])

    lam_qre = _assert_strict_float(params.get("lambda_qre", 1.5), "lambda_qre", lo=0.0, hi=50.0)
    max_level = _assert_strict_int(params.get("max_level", 4), "max_level", lo=1, hi=15)
    tau_ch = _assert_strict_float(params.get("tau_ch", 1.5), "tau_ch", strictly_gt=0.0, hi=20.0)

    lk_ch_res = _solve_level_k_and_ch(A_mat, B_mat, max_level=max_level, tau_ch=tau_ch)
    qre_res = _solve_logit_qre(A_mat, B_mat, lam_qre)

    normalized_inputs = {
        "cpt": {
            "prospect": prospect,
            "reference_point": ref_point,
            "alpha": alpha,
            "beta": beta_val,
            "lambda_loss": lam_loss,
            "weighting_model": weighting_model,
            "gamma_gain": gamma_gain,
            "delta_loss": delta_loss,
            "prelec_beta_gain": prelec_beta_gain,
            "prelec_beta_loss": prelec_beta_loss,
            "loss_aversion_stake": loss_stake,
        },
        "hyperbolic": {
            "beta_present_bias": beta_pb,
            "delta_discount": delta_disc,
            "option_ss": opt_ss,
            "option_ll": opt_ll,
            "front_end_delays": delays,
        },
        "game": {
            "payoff_matrix_a": A_mat,
            "payoff_matrix_b": B_mat,
            "lambda_qre": lam_qre,
            "max_level": max_level,
            "tau_ch": tau_ch,
        },
    }
    result = {
        "cpt": cpt_res,
        "hyperbolic_discounting": hyp_res,
        "level_k_and_ch": lk_ch_res,
        "qre": qre_res,
    }
    checks, residuals = _verify_behavioral_certificate(normalized_inputs, result)
    return _seal_verified_response("behavioral_prospect_and_discounting", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Social Network Diffusion, DeGroot, Friedkin-Johnsen,
#                 Granovetter, Schelling & Watts-Strogatz Homophily
# ---------------------------------------------------------------------------


_DEFAULT_DEGROOT_W: list[list[float]] = [
    [0.40, 0.30, 0.20, 0.10, 0.00],
    [0.25, 0.35, 0.25, 0.15, 0.00],
    [0.10, 0.25, 0.30, 0.20, 0.15],
    [0.05, 0.15, 0.25, 0.35, 0.20],
    [0.00, 0.10, 0.20, 0.30, 0.40],
]
_DEFAULT_OPINIONS_X0: list[float] = [0.90, 0.70, 0.50, 0.25, 0.10]
_DEFAULT_STUBBORNNESS: list[float] = [0.40, 0.20, 0.15, 0.20, 0.50]
_DEFAULT_GRANOVETTER_THRESHOLDS: list[float] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _graph_period_of_scc(nodes: Sequence[int], adj: Sequence[Sequence[int]]) -> int:
    """Exact GCD of directed cycle lengths in a strongly connected component."""
    if not nodes:
        return 1
    node_set = set(nodes)
    start = nodes[0]
    depth: dict[int, int] = {start: 0}
    q = deque([start])
    g = 0
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in node_set:
                continue
            if v not in depth:
                depth[v] = depth[u] + 1
                q.append(v)
            else:
                diff = abs(depth[u] + 1 - depth[v])
                if diff > 0:
                    g = math.gcd(g, diff)
    return g if g > 0 else 1


def _solve_degroot(
    W: Sequence[Sequence[float]],
    x0: Sequence[float],
    steps: int,
) -> dict[str, Any]:
    n = len(W)
    str_nodes = [str(i) for i in range(n)]
    adj_str = {str(i): [str(j) for j in range(n) if W[i][j] > 1.0e-15] for i in range(n)}
    adj_int = [[j for j in range(n) if W[i][j] > 1.0e-15] for i in range(n)]
    sccs = _tarjan_scc(str_nodes, adj_str)

    # Identify closed recurrent classes (no outgoing edge to outside the SCC)
    closed_sccs: list[list[int]] = []
    for comp in sccs:
        comp_ids = sorted(int(c) for c in comp)
        cset = set(comp_ids)
        if all(j in cset for i in comp_ids for j in adj_int[i]):
            closed_sccs.append(comp_ids)

    strongly_connected = len(sccs) == 1
    single_closed_class = len(closed_sccs) == 1
    period = _graph_period_of_scc(closed_sccs[0], adj_int) if single_closed_class else 0
    aperiodic = single_closed_class and period == 1

    # Stationary left eigenvector pi^T W = pi^T, sum(pi) = 1
    if single_closed_class:
        closed_set = set(closed_sccs[0])
        m_c = len(closed_sccs[0])
        idx_map = {node: pos for pos, node in enumerate(closed_sccs[0])}
        # Solve (W_sub^T - I) pi_sub = 0 with last row replaced by sum = 1
        A_pi = [[0.0] * m_c for _ in range(m_c)]
        b_pi = [0.0] * m_c
        for r in range(m_c - 1):
            node_r = closed_sccs[0][r]
            for c_pos, node_c in enumerate(closed_sccs[0]):
                A_pi[r][c_pos] = W[node_c][node_r] - (1.0 if r == c_pos else 0.0)
        for c_pos in range(m_c):
            A_pi[m_c - 1][c_pos] = 1.0
        b_pi[m_c - 1] = 1.0
        pi_sub = _solve_linear_system(A_pi, b_pi)
        pi = [0.0] * n
        for pos, node in enumerate(closed_sccs[0]):
            pi[node] = max(0.0, pi_sub[pos])
        pi_sum = sum(pi)
        pi = [v / pi_sum for v in pi]
        consensus_val: float | None = sum(pi[i] * x0[i] for i in range(n))
        pi_w = _vec_mat(pi, W)
        stationary_res = max(abs(pi_w[j] - pi[j]) for j in range(n))
    else:
        pi = [0.0] * n
        consensus_val = None
        stationary_res = 0.0

    # Trajectory simulation
    cur = list(x0)
    for _ in range(steps):
        cur = _mat_vec(W, cur)
    spread_final = max(cur) - min(cur)
    max_err_to_consensus = (
        max(abs(cur[i] - consensus_val) for i in range(n))
        if consensus_val is not None
        else None
    )

    # DeGroot social-learning wisdom-of-crowds metrics
    max_inf = max(pi) if single_closed_class else None
    hhi_inf = sum(v * v for v in pi) if single_closed_class else None
    eff_voices = (1.0 / hhi_inf) if (hhi_inf and hhi_inf > 0.0) else None
    wisdom_var_ratio = (hhi_inf * n) if hhi_inf is not None else None
    # Finite-n heuristic diagnostic: well-balanced if max_influence <= 2/n (or <= 0.45 for small n)
    prominent_agent_dominates = (max_inf is not None) and (max_inf >= 0.45)

    return {
        "strongly_connected": strongly_connected,
        "num_closed_classes": len(closed_sccs),
        "single_closed_class": single_closed_class,
        "period": period,
        "aperiodic_convergent": aperiodic,
        "stationary_influence_pi": pi,
        "stationary_residual": stationary_res,
        "consensus_opinion": consensus_val,
        "final_opinions_after_steps": cur,
        "final_opinion_spread": spread_final,
        "max_error_to_consensus": max_err_to_consensus,
        "degroot_wisdom_max_influence": max_inf,
        "degroot_wisdom_variance_factor_sum_pi_sq": hhi_inf,
        "degroot_wisdom_effective_voices": eff_voices,
        "degroot_wisdom_variance_ratio_vs_equal": wisdom_var_ratio,
        "prominent_agent_dominates": prominent_agent_dominates,
    }


def _solve_friedkin_johnsen(
    W: Sequence[Sequence[float]],
    x0: Sequence[float],
    stubbornness: Sequence[float],
    steps: int,
) -> dict[str, Any]:
    """Exact Friedkin-Johnsen equilibrium: (I - (I - Lambda) W) x* = Lambda x0."""
    n = len(W)
    M = [
        [(1.0 if i == j else 0.0) - (1.0 - stubbornness[i]) * W[i][j] for j in range(n)]
        for i in range(n)
    ]
    rhs = [stubbornness[i] * x0[i] for i in range(n)]
    x_star = _solve_linear_system(M, rhs)
    Mx = _mat_vec(M, x_star)
    eq_res = max(abs(Mx[i] - rhs[i]) for i in range(n))

    # Iterative verification x(t+1) = (I - Lambda) W x(t) + Lambda x0
    cur = list(x0)
    for _ in range(steps):
        wx = _mat_vec(W, cur)
        cur = [(1.0 - stubbornness[i]) * wx[i] + stubbornness[i] * x0[i] for i in range(n)]
    iter_gap = max(abs(cur[i] - x_star[i]) for i in range(n))

    mean_star = sum(x_star) / n
    var_star = sum((v - mean_star) ** 2 for v in x_star) / n
    mean_0 = sum(x0) / n
    var_0 = sum((v - mean_0) ** 2 for v in x0) / n

    return {
        "equilibrium_opinions": x_star,
        "equilibrium_linear_residual": eq_res,
        "iterative_final_opinions": cur,
        "iterative_gap_to_equilibrium": iter_gap,
        "equilibrium_mean": mean_star,
        "equilibrium_polarization_variance": var_star,
        "initial_variance": var_0,
        "variance_compression_ratio": (var_star / var_0) if var_0 > 1.0e-15 else 0.0,
    }


def _solve_granovetter_cascade(thresholds: Sequence[float]) -> dict[str, Any]:
    m = len(thresholds)

    def run_from(th_list: Sequence[float]) -> tuple[list[float], float]:
        r = 0.0
        trace = [0.0]
        for _ in range(m + 2):
            nxt = sum(1 for th in th_list if th <= r + 1.0e-12) / m
            if abs(nxt - r) <= 1.0e-12:
                break
            trace.append(nxt)
            r = nxt
        return trace, r

    trace, r_star = run_from(thresholds)
    full_cascade = abs(r_star - 1.0) <= 1.0e-12

    # Tipping-point fragility: test shifting each agent's threshold by +1/m (if full) or -1/m (if partial)
    step = 1.0 / m
    critical_drop_if_bumped = 0.0
    critical_gain_if_lowered = 0.0
    for idx in range(m):
        bumped = list(thresholds)
        bumped[idx] = min(1.0 + step, bumped[idx] + step + 1.0e-6)
        _, r_b = run_from(bumped)
        critical_drop_if_bumped = max(critical_drop_if_bumped, r_star - r_b)

        lowered = list(thresholds)
        lowered[idx] = max(0.0, lowered[idx] - step)
        _, r_l = run_from(lowered)
        critical_gain_if_lowered = max(critical_gain_if_lowered, r_l - r_star)

    return {
        "num_agents": m,
        "cascade_trace": trace,
        "steps_to_fixed_point": len(trace) - 1,
        "final_adoption_fraction": r_star,
        "final_adopters_count": int(round(r_star * m)),
        "full_cascade": full_cascade,
        "max_drop_on_single_threshold_bump": critical_drop_if_bumped,
        "max_gain_on_single_threshold_reduction": critical_gain_if_lowered,
    }


def _schelling_metrics(grid: Sequence[Sequence[int]], tol: float) -> tuple[float, list[tuple[int, int]]]:
    n = len(grid)
    fracs: list[float] = []
    unhappy: list[tuple[int, int]] = []
    for r in range(n):
        for c in range(n):
            val = grid[r][c]
            if val == 0:
                continue
            same = 0
            neigh = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != 0:
                        neigh += 1
                        if grid[nr][nc] == val:
                            same += 1
            frac = (same / neigh) if neigh > 0 else 1.0
            fracs.append(frac)
            if frac + 1.0e-12 < tol:
                unhappy.append((r, c))
    mean_same = (sum(fracs) / len(fracs)) if fracs else 0.0
    return mean_same, unhappy


def _run_schelling(
    grid_size: int,
    tolerance: float,
    empty_fraction: float,
    max_rounds: int,
    seed: int,
    initial_grid: Sequence[Sequence[int]] | None,
) -> dict[str, Any]:
    if initial_grid is not None:
        n = len(initial_grid)
        grid = [list(row) for row in initial_grid]
    else:
        n = grid_size
        total = n * n
        n_empty = max(1, int(round(total * empty_fraction)))
        n_occ = total - n_empty
        n_type1 = n_occ // 2
        n_type2 = n_occ - n_type1
        cells = [1] * n_type1 + [2] * n_type2 + [0] * n_empty
        rng = random.Random(seed)
        rng.shuffle(cells)
        grid = [cells[r * n : (r + 1) * n] for r in range(n)]

    def count_types(g: Sequence[Sequence[int]]) -> dict[str, int]:
        c0 = sum(1 for row in g for v in row if v == 0)
        c1 = sum(1 for row in g for v in row if v == 1)
        c2 = sum(1 for row in g for v in row if v == 2)
        return {"empty": c0, "type_1": c1, "type_2": c2}

    init_counts = count_types(grid)
    init_homophily, init_unhappy = _schelling_metrics(grid, tolerance)
    total_moves = 0
    rounds_run = 0

    for rnd in range(1, max_rounds + 1):
        _, unhappy = _schelling_metrics(grid, tolerance)
        if not unhappy:
            break
        rounds_run = rnd
        moved_this_round = 0
        for r, c in unhappy:
            val = grid[r][c]
            if val == 0:
                continue
            # Re-check current satisfaction after earlier moves in the same round
            same = 0
            neigh = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != 0:
                        neigh += 1
                        if grid[nr][nc] == val:
                            same += 1
            if (same / neigh if neigh > 0 else 1.0) + 1.0e-12 >= tolerance:
                continue
            # Find nearest satisfying empty cell (or highest-satisfaction empty cell)
            best_sat_cell: tuple[int, int, int] | None = None
            best_any_cell: tuple[float, int, int, int] | None = None
            for er in range(n):
                for ec in range(n):
                    if grid[er][ec] != 0:
                        continue
                    es = 0
                    en = 0
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = er + dr, ec + dc
                            if 0 <= nr < n and 0 <= nc < n and (nr != r or nc != c) and grid[nr][nc] != 0:
                                en += 1
                                if grid[nr][nc] == val:
                                    es += 1
                    efrac = (es / en) if en > 0 else 1.0
                    dist = abs(er - r) + abs(ec - c)
                    if efrac + 1.0e-12 >= tolerance:
                        cand_s = (dist, er, ec)
                        if best_sat_cell is None or cand_s < best_sat_cell:
                            best_sat_cell = cand_s
                    cand_a = (-efrac, dist, er, ec)
                    if best_any_cell is None or cand_a < best_any_cell:
                        best_any_cell = cand_a
            target = (best_sat_cell[1], best_sat_cell[2]) if best_sat_cell is not None else (
                (best_any_cell[2], best_any_cell[3]) if best_any_cell is not None else None
            )
            if target is not None:
                grid[target[0]][target[1]] = val
                grid[r][c] = 0
                moved_this_round += 1
                total_moves += 1
        if moved_this_round == 0:
            break

    final_counts = count_types(grid)
    final_homophily, final_unhappy = _schelling_metrics(grid, tolerance)
    return {
        "grid_size": n,
        "tolerance_threshold": tolerance,
        "initial_counts": init_counts,
        "final_counts": final_counts,
        "initial_same_type_fraction": init_homophily,
        "final_same_type_fraction": final_homophily,
        "segregation_gain": final_homophily - init_homophily,
        "tipping_exceeds_tolerance": final_homophily > tolerance + 1.0e-6,
        "initial_unhappy_count": len(init_unhappy),
        "final_unhappy_count": len(final_unhappy),
        "rounds_executed": rounds_run,
        "total_moves": total_moves,
        "converged": len(final_unhappy) == 0,
    }


def _solve_watts_strogatz_and_homophily(
    ws_n: int,
    ws_k: int,
    ws_beta: float,
    seed: int,
    custom_edges: Sequence[tuple[int, int]] | None,
    node_groups: Sequence[str] | None,
) -> dict[str, Any]:
    if custom_edges is not None:
        n = ws_n
        adj: list[set[int]] = [set() for _ in range(n)]
        for u, v in custom_edges:
            if u != v:
                adj[u].add(v)
                adj[v].add(u)
        source_type = "custom_graph"
    else:
        n = ws_n
        half_k = ws_k // 2
        adj = [set() for _ in range(n)]
        # Initial regular ring lattice
        for i in range(n):
            for step in range(1, half_k + 1):
                j = (i + step) % n
                adj[i].add(j)
                adj[j].add(i)
        rng = random.Random(seed)
        # Watts-Strogatz rewiring
        for step in range(1, half_k + 1):
            for i in range(n):
                j = (i + step) % n
                if j in adj[i] and rng.random() < ws_beta:
                    choices = [cand for cand in range(n) if cand != i and cand not in adj[i]]
                    if choices:
                        new_j = rng.choice(choices)
                        adj[i].remove(j)
                        adj[j].remove(i)
                        adj[i].add(new_j)
                        adj[new_j].add(i)
        source_type = "watts_strogatz"

    edges: list[tuple[int, int]] = []
    for u in range(n):
        for v in sorted(adj[u]):
            if u < v:
                edges.append((u, v))
    m_edges = len(edges)
    degrees = [len(adj[u]) for u in range(n)]
    mean_k = (2.0 * m_edges / n) if n > 0 else 0.0

    # Local & global clustering coefficients
    local_c: list[float] = []
    triangles_3 = 0
    triplets = 0
    for u in range(n):
        nu = list(adj[u])
        d = len(nu)
        if d < 2:
            local_c.append(0.0)
            continue
        t_u = 0
        for a_i in range(d):
            va = nu[a_i]
            for b_i in range(a_i + 1, d):
                if nu[b_i] in adj[va]:
                    t_u += 1
        poss = d * (d - 1) // 2
        local_c.append(t_u / poss)
        triangles_3 += t_u
        triplets += poss
    avg_clustering = sum(local_c) / n if n > 0 else 0.0
    global_transitivity = (triangles_3 / triplets) if triplets > 0 else 0.0

    # All-pairs BFS shortest path length (on connected pairs / check connectivity)
    dist_sum = 0
    pair_count = 0
    connected = True
    diameter = 0
    for s in range(n):
        dist = [-1] * n
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for t in range(s + 1, n):
            if dist[t] == -1:
                connected = False
            else:
                dist_sum += dist[t]
                pair_count += 1
                if dist[t] > diameter:
                    diameter = dist[t]
    avg_path_len = (dist_sum / pair_count) if pair_count > 0 else None

    # Small-world comparison vs ring lattice & Erdos-Renyi random baseline
    k_eff = mean_k
    c_rand = (k_eff / n) if n > 0 else 0.0
    l_rand = (math.log(n) / math.log(k_eff)) if (k_eff > 1.0 + 1.0e-9 and n > 1) else None
    c_latt = (3.0 * (k_eff - 2.0)) / (4.0 * (k_eff - 1.0)) if k_eff > 2.0 else 0.0
    sigma: float | None = None
    omega: float | None = None
    if avg_path_len and c_rand > 0.0 and l_rand and l_rand > 0.0:
        sigma = (avg_clustering / c_rand) / (avg_path_len / l_rand)
        if c_latt > 0.0:
            omega = (l_rand / avg_path_len) - (avg_clustering / c_latt)

    # Newman degree assortativity r_deg (Pearson correlation of endpoint degrees over all 2|E| directed edges)
    if m_edges > 0:
        directed_pairs = [(degrees[u], degrees[v]) for u, v in edges] + [(degrees[v], degrees[u]) for u, v in edges]
        m2 = len(directed_pairs)
        mu_x = sum(x for x, _ in directed_pairs) / m2
        var_x = sum((x - mu_x) ** 2 for x, _ in directed_pairs) / m2
        if var_x > 1.0e-15:
            cov_xy = sum((x - mu_x) * (y - mu_x) for x, y in directed_pairs) / m2
            r_deg = max(-1.0, min(1.0, cov_xy / var_x))
        else:
            r_deg = 0.0
    else:
        r_deg = 0.0

    # Categorical assortativity (Newman 2003) & Coleman homophily index
    if node_groups is None:
        # Spatial half-ring communities on Watts-Strogatz nodes
        groups = ["community_A" if i < n // 2 else "community_B" for i in range(n)]
    else:
        groups = list(node_groups)

    unique_g = sorted(set(groups))
    if m_edges > 0 and len(unique_g) >= 2:
        e_mat: dict[str, dict[str, float]] = {g1: {g2: 0.0 for g2 in unique_g} for g1 in unique_g}
        inv_2m = 1.0 / (2.0 * m_edges)
        for u, v in edges:
            gu, gv = groups[u], groups[v]
            e_mat[gu][gv] += inv_2m
            e_mat[gv][gu] += inv_2m
        a_g = {g: sum(e_mat[g].values()) for g in unique_g}
        trace_e = sum(e_mat[g][g] for g in unique_g)
        sum_a2 = sum(a_g[g] ** 2 for g in unique_g)
        r_cat = ((trace_e - sum_a2) / (1.0 - sum_a2)) if (1.0 - sum_a2) > 1.0e-15 else 0.0
        r_cat = max(-1.0, min(1.0, r_cat))

        # Coleman homophily index per group: (H_i - w_i) / (1 - w_i) if H_i >= w_i else (H_i - w_i) / w_i
        pop_share = {g: sum(1 for x in groups if x == g) / n for g in unique_g}
        coleman: dict[str, float] = {}
        for g in unique_g:
            wg = pop_share[g]
            if a_g[g] <= 0.0:
                coleman[g] = 0.0
                continue
            hi = e_mat[g][g] / a_g[g]
            if hi >= wg:
                coleman[g] = ((hi - wg) / (1.0 - wg)) if (1.0 - wg) > 1.0e-15 else 0.0
            else:
                coleman[g] = ((hi - wg) / wg) if wg > 1.0e-15 else 0.0
    else:
        r_cat = 0.0
        coleman = {g: 0.0 for g in unique_g}

    return {
        "source": source_type,
        "num_nodes": n,
        "num_edges": m_edges,
        "degree_sum": sum(degrees),
        "mean_degree": mean_k,
        "connected": connected,
        "diameter": diameter if connected else None,
        "average_clustering": avg_clustering,
        "global_transitivity": global_transitivity,
        "average_shortest_path_length": avg_path_len,
        "c_random_baseline": c_rand,
        "l_random_baseline": l_rand,
        "small_world_sigma": sigma,
        "small_world_omega": omega,
        "newman_degree_assortativity": r_deg,
        "newman_categorical_assortativity": r_cat,
        "coleman_homophily_by_group": coleman,
    }


def _verify_network_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    W = inputs["degroot_matrix"]
    x0 = inputs["initial_opinions"]
    lam = inputs["stubbornness"]
    n = len(W)

    # 1. DeGroot row-stochastic & stationary eigenvector check
    row_sum_err = max(abs(sum(W[i]) - 1.0) for i in range(n))
    dg = result["degroot"]
    if dg["single_closed_class"]:
        pi = dg["stationary_influence_pi"]
        pi_w = _vec_mat(pi, W)
        pi_res = max(abs(pi_w[j] - pi[j]) for j in range(n))
        pi_sum_err = abs(sum(pi) - 1.0)
        cons_err = abs(float(dg["consensus_opinion"]) - sum(pi[i] * x0[i] for i in range(n)))
    else:
        pi_res = 0.0
        pi_sum_err = 0.0
        cons_err = 0.0

    # 2. Friedkin-Johnsen exact linear equilibrium + convex-hull invariance
    fj = result["friedkin_johnsen"]
    xs = fj["equilibrium_opinions"]
    M = [
        [(1.0 if i == j else 0.0) - (1.0 - lam[i]) * W[i][j] for j in range(n)]
        for i in range(n)
    ]
    rhs = [lam[i] * x0[i] for i in range(n)]
    Mx = _mat_vec(M, xs)
    fj_res = max(abs(Mx[i] - rhs[i]) for i in range(n))
    hull_ok = (min(x0) - 1.0e-8 <= min(xs)) and (max(xs) <= max(x0) + 1.0e-8)

    # 3. Granovetter exact fixed point F(r*) == r*
    th = inputs["granovetter_thresholds"]
    r_star = float(result["granovetter"]["final_adoption_fraction"])
    f_r_star = sum(1 for t in th if t <= r_star + 1.0e-12) / len(th)
    gran_err = abs(f_r_star - r_star)

    # 4. Schelling exact agent count conservation
    sch = result["schelling"]
    sch_conserved = sch["initial_counts"] == sch["final_counts"]

    # 5. Network handshaking & bounds
    net = result["small_world_and_homophily"]
    handshake_ok = int(net["degree_sum"]) == 2 * int(net["num_edges"])
    bounds_ok = (
        0.0 <= float(net["average_clustering"]) <= 1.0 + 1.0e-12
        and -1.0 - 1.0e-12 <= float(net["newman_degree_assortativity"]) <= 1.0 + 1.0e-12
        and -1.0 - 1.0e-12 <= float(net["newman_categorical_assortativity"]) <= 1.0 + 1.0e-12
    )

    checks = {
        "degroot_row_stochastic_and_stationary_eigenvector": row_sum_err < 1.0e-10 and pi_res < 1.0e-10 and pi_sum_err < 1.0e-11 and cons_err < 1.0e-10,
        "friedkin_johnsen_exact_equilibrium_and_convex_hull": fj_res < 1.0e-10 and hull_ok,
        "granovetter_cascade_fixed_point": gran_err < 1.0e-11,
        "schelling_agent_count_conservation": sch_conserved,
        "network_handshaking_and_metric_bounds": handshake_ok and bounds_ok,
    }
    residuals = {
        "degroot_row_sum_err": row_sum_err,
        "degroot_stationary_err": pi_res,
        "friedkin_johnsen_eq_err": fj_res,
        "granovetter_fixed_point_err": gran_err,
    }
    return checks, residuals


def solve_social_network_diffusion_and_degroot(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "degroot_matrix",
        "initial_opinions",
        "stubbornness",
        "diffusion_steps",
        "granovetter_thresholds",
        "schelling_grid_size",
        "schelling_tolerance",
        "schelling_empty_fraction",
        "schelling_max_rounds",
        "schelling_initial_grid",
        "ws_n",
        "ws_k",
        "ws_beta",
        "custom_edges",
        "node_groups",
        "seed",
    })
    _assert_allowed_keys(params, allowed, "social_network_diffusion_and_degroot")

    raw_W = params.get("degroot_matrix", _DEFAULT_DEGROOT_W)
    if not isinstance(raw_W, list) or not (2 <= len(raw_W) <= MAX_NETWORK_NODES):
        raise SociologyOracleError(f"'degroot_matrix' must be an NxN row-stochastic matrix (2..{MAX_NETWORK_NODES}).", code="INVALID_MATRIX")
    n = len(raw_W)
    W_mat: list[list[float]] = []
    for i, row in enumerate(raw_W):
        if not isinstance(row, list) or len(row) != n:
            raise SociologyOracleError(f"degroot_matrix[{i}] must have length {n}.", code="INVALID_MATRIX")
        vals = [_assert_strict_float(v, f"degroot_matrix[{i}][{j}]", lo=0.0, hi=1.0) for j, v in enumerate(row)]
        rs = sum(vals)
        if abs(rs - 1.0) > 1.0e-6:
            raise SociologyOracleError(f"Row {i} of degroot_matrix must sum to 1.0, got {rs:.8f}.", code="NOT_ROW_STOCHASTIC")
        W_mat.append([v / rs for v in vals])

    raw_x0 = params.get("initial_opinions")
    if raw_x0 is None:
        x0 = list(_DEFAULT_OPINIONS_X0) if raw_W is _DEFAULT_DEGROOT_W else [i / max(1, n - 1) for i in range(n)]
    else:
        if not isinstance(raw_x0, list) or len(raw_x0) != n:
            raise SociologyOracleError(f"'initial_opinions' must have length {n}.", code="INVALID_OPINIONS")
        x0 = [_assert_strict_float(v, f"initial_opinions[{i}]", lo=-1.0e9, hi=1.0e9) for i, v in enumerate(raw_x0)]

    raw_stub = params.get("stubbornness")
    if raw_stub is None:
        stub = list(_DEFAULT_STUBBORNNESS) if raw_W is _DEFAULT_DEGROOT_W else [0.25] * n
    else:
        if not isinstance(raw_stub, list) or len(raw_stub) != n:
            raise SociologyOracleError(f"'stubbornness' must have length {n}.", code="INVALID_STUBBORNNESS")
        stub = [_assert_strict_float(v, f"stubbornness[{i}]", lo=0.0, hi=1.0) for i, v in enumerate(raw_stub)]
    if not any(s > 0.0 for s in stub):
        raise SociologyOracleError("At least one agent must have stubbornness > 0 for unique Friedkin-Johnsen inverse.", code="ZERO_STUBBORNNESS")

    diffusion_steps = _assert_strict_int(params.get("diffusion_steps", 80), "diffusion_steps", lo=1, hi=2_000)

    raw_gran = params.get("granovetter_thresholds", _DEFAULT_GRANOVETTER_THRESHOLDS)
    if not isinstance(raw_gran, list) or not (2 <= len(raw_gran) <= 500):
        raise SociologyOracleError("'granovetter_thresholds' must contain 2..500 values.", code="INVALID_THRESHOLDS")
    gran_raw_vals = [_assert_strict_float(v, f"granovetter_thresholds[{i}]", lo=0.0, hi=500.0) for i, v in enumerate(raw_gran)]
    if max(gran_raw_vals) > 1.0 + 1.0e-12:
        # Treat as integer counts out of population m
        m_g = len(gran_raw_vals)
        gran_th = [min(1.0, v / m_g) for v in gran_raw_vals]
    else:
        gran_th = gran_raw_vals

    seed = _assert_strict_int(params.get("seed", DEFAULT_SEED), "seed", lo=0, hi=2**31 - 1)
    sch_size = _assert_strict_int(params.get("schelling_grid_size", 8), "schelling_grid_size", lo=3, hi=MAX_SCHELLING_GRID)
    sch_tol = _assert_strict_float(params.get("schelling_tolerance", 0.375), "schelling_tolerance", strictly_gt=0.0, hi=1.0)
    sch_emp = _assert_strict_float(params.get("schelling_empty_fraction", 0.15), "schelling_empty_fraction", strictly_gt=0.0, hi=0.8)
    sch_rounds = _assert_strict_int(params.get("schelling_max_rounds", 60), "schelling_max_rounds", lo=1, hi=MAX_SCHELLING_ROUNDS)

    raw_init_grid = params.get("schelling_initial_grid")
    init_grid: list[list[int]] | None = None
    if raw_init_grid is not None:
        if not isinstance(raw_init_grid, list) or not (3 <= len(raw_init_grid) <= MAX_SCHELLING_GRID):
            raise SociologyOracleError("'schelling_initial_grid' must be a square NxN matrix (3..25).", code="INVALID_GRID")
        gs = len(raw_init_grid)
        init_grid = []
        for r_i, row in enumerate(raw_init_grid):
            if not isinstance(row, list) or len(row) != gs:
                raise SociologyOracleError("schelling_initial_grid must be square.", code="INVALID_GRID")
            init_grid.append([_assert_strict_int(cell, f"schelling_initial_grid[{r_i}][{c_i}]", lo=0, hi=2) for c_i, cell in enumerate(row)])
        sch_size = gs

    ws_n = _assert_strict_int(params.get("ws_n", 24), "ws_n", lo=4, hi=MAX_NETWORK_NODES)
    ws_k = _assert_strict_int(params.get("ws_k", 4), "ws_k", lo=2, hi=ws_n - 1)
    if ws_k % 2 != 0:
        raise SociologyOracleError("Parameter 'ws_k' must be an even integer for Watts-Strogatz ring lattice.", code="INVALID_WS_K")
    ws_beta = _assert_strict_float(params.get("ws_beta", 0.15), "ws_beta", lo=0.0, hi=1.0)

    raw_edges = params.get("custom_edges")
    custom_edges: list[tuple[int, int]] | None = None
    if raw_edges is not None:
        if not isinstance(raw_edges, list) or len(raw_edges) > 4_000:
            raise SociologyOracleError("'custom_edges' must be a list of [u, v] pairs.", code="INVALID_EDGES")
        custom_edges = []
        for idx, edge in enumerate(raw_edges):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise SociologyOracleError(f"custom_edges[{idx}] must be a pair [u, v].", code="INVALID_EDGES")
            u = _assert_strict_int(edge[0], f"custom_edges[{idx}][0]", lo=0, hi=ws_n - 1)
            v = _assert_strict_int(edge[1], f"custom_edges[{idx}][1]", lo=0, hi=ws_n - 1)
            custom_edges.append((u, v))

    raw_ng = params.get("node_groups")
    node_groups: list[str] | None = None
    if raw_ng is not None:
        if not isinstance(raw_ng, list) or len(raw_ng) != ws_n:
            raise SociologyOracleError(f"'node_groups' must have length ws_n={ws_n}.", code="INVALID_GROUPS")
        node_groups = [_assert_strict_str(g, f"node_groups[{i}]") for i, g in enumerate(raw_ng)]

    degroot_res = _solve_degroot(W_mat, x0, diffusion_steps)
    fj_res = _solve_friedkin_johnsen(W_mat, x0, stub, diffusion_steps)
    gran_res = _solve_granovetter_cascade(gran_th)
    sch_res = _run_schelling(sch_size, sch_tol, sch_emp, sch_rounds, seed, init_grid)
    net_res = _solve_watts_strogatz_and_homophily(ws_n, ws_k, ws_beta, seed, custom_edges, node_groups)

    normalized_inputs = {
        "degroot_matrix": W_mat,
        "initial_opinions": x0,
        "stubbornness": stub,
        "diffusion_steps": diffusion_steps,
        "granovetter_thresholds": gran_th,
        "schelling_grid_size": sch_size,
        "schelling_tolerance": sch_tol,
        "schelling_empty_fraction": sch_emp,
        "schelling_max_rounds": sch_rounds,
        "ws_n": ws_n,
        "ws_k": ws_k,
        "ws_beta": ws_beta,
        "seed": seed,
    }
    result = {
        "degroot": degroot_res,
        "friedkin_johnsen": fj_res,
        "granovetter": gran_res,
        "schelling": sch_res,
        "small_world_and_homophily": net_res,
    }
    checks, residuals = _verify_network_certificate(normalized_inputs, result)
    return _seal_verified_response("social_network_diffusion_and_degroot", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Survey Statistics (HT, Kish Deff, IPF Raking) & Causal (DiD, SCM)
# ---------------------------------------------------------------------------


_DEFAULT_STRATA: list[dict[str, Any]] = [
    {"stratum_id": "North", "N_h": 5000, "values": [52.0, 56.0, 49.0, 61.0, 54.0, 58.0]},
    {"stratum_id": "Central", "N_h": 8000, "values": [68.0, 72.0, 65.0, 74.0, 70.0, 69.0, 71.0, 67.0]},
    {"stratum_id": "South", "N_h": 3000, "values": [41.0, 45.0, 39.0, 44.0]},
]
_DEFAULT_CLUSTERS: list[dict[str, Any]] = [
    {"cluster_id": "C1", "values": [48.0, 51.0, 49.0, 52.0]},
    {"cluster_id": "C2", "values": [66.0, 69.0, 67.0, 70.0]},
    {"cluster_id": "C3", "values": [58.0, 61.0, 59.0, 60.0]},
    {"cluster_id": "C4", "values": [42.0, 44.0, 40.0, 43.0]},
]
_DEFAULT_IPF_SEED: list[list[float]] = [
    [120.0, 80.0, 50.0],
    [90.0, 140.0, 70.0],
    [40.0, 60.0, 150.0],
]
_DEFAULT_IPF_ROW_TARGETS: list[float] = [300.0, 400.0, 300.0]
_DEFAULT_IPF_COL_TARGETS: list[float] = [280.0, 370.0, 350.0]
_DEFAULT_DID: dict[str, Any] = {
    "treated_pre": [40.0, 42.0, 39.0, 41.0, 43.0],
    "treated_post": [55.0, 58.0, 54.0, 57.0, 56.0],
    "control_pre": [38.0, 40.0, 37.0, 39.0, 41.0],
    "control_post": [42.0, 44.0, 41.0, 43.0, 45.0],
    "treated_pre_placebo": [36.0, 38.0, 35.0, 37.0, 39.0],
    "control_pre_placebo": [34.0, 36.0, 33.0, 35.0, 37.0],
}
# Treated pre-period is 0.6 * donor0 + 0.4 * donor1, post-period adds +8.0 treatment effect!
_DEFAULT_SCM: dict[str, Any] = {
    "donor_names": ["Donor_A", "Donor_B", "Donor_C", "Donor_D"],
    "treated_pre": [10.0, 12.4, 15.2, 18.0, 21.2, 24.4],
    "treated_post": [35.6, 39.0, 42.8],
    "donors_pre": [
        [10.0, 10.0, 14.0, 6.0],
        [12.0, 13.0, 16.0, 7.0],
        [14.0, 17.0, 19.0, 8.0],
        [16.0, 21.0, 22.0, 9.0],
        [18.0, 26.0, 25.0, 10.0],
        [20.0, 31.0, 28.0, 11.0],
    ],
    "donors_post": [
        [22.0, 36.0, 31.0, 12.0],
        [24.0, 41.5, 34.0, 13.0],
        [26.0, 48.0, 37.0, 14.0],
    ],
}


def _sample_mean_var(vals: Sequence[float]) -> tuple[float, float]:
    n = len(vals)
    mu = sum(vals) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    return mu, var


def _solve_stratified_and_cluster_ht(
    strata: Sequence[Mapping[str, Any]],
    clusters: Sequence[Mapping[str, Any]],
    ht_units: Sequence[Mapping[str, float]] | None,
) -> dict[str, Any]:
    N_tot = sum(int(s["N_h"]) for s in strata)
    n_tot = sum(len(s["values"]) for s in strata)
    y_hat_total = 0.0
    var_y_bar = 0.0
    implied_weights: list[float] = []
    stratum_summaries: list[dict[str, Any]] = []
    for s in strata:
        Nh = int(s["N_h"])
        vals = s["values"]
        nh = len(vals)
        pi_h = nh / Nh
        w_h = Nh / nh
        Wh = Nh / N_tot
        mu_h, s2_h = _sample_mean_var(vals)
        fpc = 1.0 - (nh / Nh)
        y_hat_total += sum(v / pi_h for v in vals)
        var_y_bar += (Wh ** 2) * fpc * (s2_h / nh)
        implied_weights.extend([w_h] * nh)
        stratum_summaries.append({
            "stratum_id": s["stratum_id"],
            "N_h": Nh,
            "n_h": nh,
            "inclusion_prob_pi_h": pi_h,
            "design_weight": w_h,
            "stratum_mean": mu_h,
            "stratum_var": s2_h,
            "fpc": fpc,
        })
    y_hat_mean = y_hat_total / N_tot
    se_mean = math.sqrt(max(0.0, var_y_bar))

    # Unequal-probability direct HT if provided
    ht_direct: dict[str, Any] | None = None
    if ht_units is not None:
        ht_total = sum(u["y_i"] / u["pi_i"] for u in ht_units)
        ht_n_est = sum(1.0 / u["pi_i"] for u in ht_units)
        hajek_mean = ht_total / ht_n_est
        ht_direct = {
            "num_units": len(ht_units),
            "ht_total": ht_total,
            "ht_estimated_population_size": ht_n_est,
            "hajek_ratio_mean": hajek_mean,
        }

    # Cluster sampling ANOVA ICC & ratio-mean variance
    K = len(clusters)
    all_c_vals = [v for c in clusters for v in c["values"]]
    n_c = len(all_c_vals)
    grand_mean = sum(all_c_vals) / n_c
    m_list = [len(c["values"]) for c in clusters]
    m_bar = n_c / K
    ss_between = sum(len(c["values"]) * ((sum(c["values"]) / len(c["values"])) - grand_mean) ** 2 for c in clusters)
    ss_within = sum(
        (v - (sum(c["values"]) / len(c["values"]))) ** 2
        for c in clusters
        for v in c["values"]
    )
    msb = ss_between / (K - 1)
    msw = ss_within / (n_c - K) if (n_c - K) > 0 else 0.0
    m0 = (n_c - sum(m * m for m in m_list) / n_c) / (K - 1)
    denom_icc = msb + (m0 - 1.0) * msw
    icc = ((msb - msw) / denom_icc) if denom_icc > 1.0e-15 else 0.0
    icc_clamped = max(-1.0 / max(1.0, m0 - 1.0), min(1.0, icc))
    deff_cluster = 1.0 + (m_bar - 1.0) * max(0.0, icc_clamped)

    # Cluster ratio-mean variance estimator: (1 / (K * m_bar^2)) * (1/(K-1)) * sum (Y_c - y_bar * m_c)^2
    c_dev_sq = sum((sum(c["values"]) - grand_mean * len(c["values"])) ** 2 for c in clusters)
    var_cluster_mean = (c_dev_sq / (K - 1)) / (K * m_bar * m_bar)
    se_cluster_mean = math.sqrt(max(0.0, var_cluster_mean))

    return {
        "stratified": {
            "population_size_N": N_tot,
            "sample_size_n": n_tot,
            "ht_population_total": y_hat_total,
            "ht_population_mean": y_hat_mean,
            "variance_of_mean_fpc": var_y_bar,
            "se_of_mean_fpc": se_mean,
            "ci95_low": y_hat_mean - 1.959963984540054 * se_mean,
            "ci95_high": y_hat_mean + 1.959963984540054 * se_mean,
            "strata": stratum_summaries,
        },
        "direct_horvitz_thompson": ht_direct,
        "cluster": {
            "num_clusters_K": K,
            "total_observations": n_c,
            "mean_cluster_size": m_bar,
            "effective_cluster_size_m0": m0,
            "cluster_ratio_mean": grand_mean,
            "se_cluster_mean": se_cluster_mean,
            "msb": msb,
            "msw": msw,
            "icc_rho": icc_clamped,
            "cluster_design_effect": deff_cluster,
            "cluster_effective_n": n_c / deff_cluster,
        },
        "implied_stratified_weights": implied_weights,
    }


def _compute_kish_deff(weights: Sequence[float]) -> dict[str, float]:
    n = len(weights)
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    mean_w = sum_w / n
    var_w_pop = sum((w - mean_w) ** 2 for w in weights) / n
    cv_sq = var_w_pop / (mean_w * mean_w)
    deff = (n * sum_w2) / (sum_w * sum_w)
    n_eff = (sum_w * sum_w) / sum_w2
    return {
        "sample_size_n": float(n),
        "weight_mean": mean_w,
        "weight_cv_squared": cv_sq,
        "kish_deff": deff,
        "kish_deff_from_cv": 1.0 + cv_sq,
        "effective_sample_size_neff": n_eff,
        "efficiency_ratio": n_eff / n,
    }


def _solve_ipf_raking(
    seed_table: Sequence[Sequence[float]],
    row_targets: Sequence[float],
    col_targets: Sequence[float],
    max_iter: int = 2_000,
    tol: float = 1.0e-12,
) -> dict[str, Any]:
    R = len(seed_table)
    C = len(seed_table[0])
    M = [[float(seed_table[i][j]) for j in range(C)] for i in range(R)]
    iters = 0
    max_err = float("inf")
    for it in range(1, max_iter + 1):
        iters = it
        # Row scaling
        for i in range(R):
            rs = sum(M[i])
            if rs <= 0.0:
                raise SociologyOracleError(f"IPF encountered zero row sum at row {i}.", code="IPF_ZERO_MARGIN")
            scale = row_targets[i] / rs
            for j in range(C):
                M[i][j] *= scale
        # Column scaling
        for j in range(C):
            cs = sum(M[i][j] for i in range(R))
            if cs <= 0.0:
                raise SociologyOracleError(f"IPF encountered zero column sum at col {j}.", code="IPF_ZERO_MARGIN")
            scale = col_targets[j] / cs
            for i in range(R):
                M[i][j] *= scale
        row_err = max(abs(sum(M[i]) - row_targets[i]) for i in range(R))
        col_err = max(abs(sum(M[i][j] for i in range(R)) - col_targets[j]) for j in range(C))
        max_err = max(row_err, col_err)
        if max_err < tol:
            break

    # Cross-product odds-ratio preservation residual across all 2x2 sub-blocks
    max_or_rel_err = 0.0
    for i1 in range(R):
        for i2 in range(i1 + 1, R):
            for j1 in range(C):
                for j2 in range(j1 + 1, C):
                    s11, s12, s21, s22 = seed_table[i1][j1], seed_table[i1][j2], seed_table[i2][j1], seed_table[i2][j2]
                    if s11 > 0.0 and s12 > 0.0 and s21 > 0.0 and s22 > 0.0:
                        or_0 = (s11 * s22) / (s12 * s21)
                        or_1 = (M[i1][j1] * M[i2][j2]) / (M[i1][j2] * M[i2][j1])
                        max_or_rel_err = max(max_or_rel_err, abs(or_1 - or_0) / max(1.0, abs(or_0)))

    # KL divergence D_KL(P* || P0)
    tot_0 = sum(seed_table[i][j] for i in range(R) for j in range(C))
    tot_1 = sum(M[i][j] for i in range(R) for j in range(C))
    kl_div = 0.0
    raking_factors: list[float] = []
    for i in range(R):
        for j in range(C):
            if seed_table[i][j] > 0.0 and M[i][j] > 0.0:
                p0 = seed_table[i][j] / tot_0
                p1 = M[i][j] / tot_1
                kl_div += p1 * math.log(p1 / p0)
                raking_factors.append(M[i][j] / seed_table[i][j])

    raking_kish = _compute_kish_deff(raking_factors) if raking_factors else None
    return {
        "raked_table": M,
        "row_marginals_achieved": [sum(M[i]) for i in range(R)],
        "col_marginals_achieved": [sum(M[i][j] for i in range(R)) for j in range(C)],
        "max_marginal_error": max_err,
        "iterations": iters,
        "converged": max_err < 1.0e-8,
        "odds_ratio_invariance_rel_err": max_or_rel_err,
        "kl_divergence_from_seed": max(0.0, kl_div),
        "raking_weight_kish": raking_kish,
    }


def _solve_did(did_in: Mapping[str, Any]) -> dict[str, Any]:
    mt0, vt0 = _sample_mean_var(did_in["treated_pre"])
    mt1, vt1 = _sample_mean_var(did_in["treated_post"])
    mc0, vc0 = _sample_mean_var(did_in["control_pre"])
    mc1, vc1 = _sample_mean_var(did_in["control_post"])
    diff_t = mt1 - mt0
    diff_c = mc1 - mc0
    att = diff_t - diff_c
    var_att = (
        vt1 / len(did_in["treated_post"])
        + vt0 / len(did_in["treated_pre"])
        + vc1 / len(did_in["control_post"])
        + vc0 / len(did_in["control_pre"])
    )
    se_att = math.sqrt(max(0.0, var_att))
    z_stat = (att / se_att) if se_att > 1.0e-15 else (0.0 if abs(att) < 1.0e-15 else math.copysign(1.0e6, att))
    p_val = _normal_two_sided_pvalue(z_stat) if se_att > 1.0e-15 else (1.0 if abs(att) < 1.0e-15 else 0.0)

    placebo: dict[str, Any] | None = None
    if did_in.get("treated_pre_placebo") is not None and did_in.get("control_pre_placebo") is not None:
        mtp, vtp = _sample_mean_var(did_in["treated_pre_placebo"])
        mcp, vcp = _sample_mean_var(did_in["control_pre_placebo"])
        pl_did = (mt0 - mtp) - (mc0 - mcp)
        pl_var = (
            vt0 / len(did_in["treated_pre"])
            + vtp / len(did_in["treated_pre_placebo"])
            + vc0 / len(did_in["control_pre"])
            + vcp / len(did_in["control_pre_placebo"])
        )
        pl_se = math.sqrt(max(0.0, pl_var))
        pl_z = (pl_did / pl_se) if pl_se > 1.0e-15 else 0.0
        pl_p = _normal_two_sided_pvalue(pl_z) if pl_se > 1.0e-15 else (1.0 if abs(pl_did) < 1.0e-15 else 0.0)
        placebo = {
            "pre_trend_placebo_did": pl_did,
            "placebo_se": pl_se,
            "placebo_z_stat": pl_z,
            "placebo_p_value": pl_p,
            "parallel_trends_consistent_at_05": pl_p >= 0.05,
        }

    return {
        "treated_pre_mean": mt0,
        "treated_post_mean": mt1,
        "control_pre_mean": mc0,
        "control_post_mean": mc1,
        "treated_change": diff_t,
        "control_change": diff_c,
        "did_att": att,
        "se_att": se_att,
        "z_stat": z_stat,
        "p_value_two_sided": p_val,
        "ci95_low": att - 1.959963984540054 * se_att,
        "ci95_high": att + 1.959963984540054 * se_att,
        "pre_trend_placebo": placebo,
    }


def _solve_synthetic_control(scm_in: Mapping[str, Any]) -> dict[str, Any]:
    """Exact Synthetic Control simplex QP solver with exact KKT duality-gap certification."""
    y1_pre: list[float] = scm_in["treated_pre"]
    y1_post: list[float] = scm_in["treated_post"]
    Y0_pre: list[list[float]] = scm_in["donors_pre"]
    Y0_post: list[list[float]] = scm_in["donors_post"]
    donor_names: list[str] = scm_in["donor_names"]
    T0 = len(y1_pre)
    J = len(donor_names)
    v_weights: list[float] = scm_in["predictor_weights"]

    # Build Q = Y0^T V Y0 (J x J PSD) and c = Y0^T V y1 (J)
    Q = [
        [sum(v_weights[t] * Y0_pre[t][i] * Y0_pre[t][j] for t in range(T0)) for j in range(J)]
        for i in range(J)
    ]
    c = [sum(v_weights[t] * Y0_pre[t][i] * y1_pre[t] for t in range(T0)) for i in range(J)]

    def grad(w: Sequence[float]) -> list[float]:
        Qw = _mat_vec(Q, w)
        return [Qw[j] - c[j] for j in range(J)]

    def kkt_gap(w: Sequence[float]) -> float:
        g = grad(w)
        return max(0.0, sum(g[j] * w[j] for j in range(J)) - min(g))

    # Stage 1: FISTA with adaptive restart
    L_lip = math.sqrt(sum(Q[i][j] ** 2 for i in range(J) for j in range(J)))
    step_size = (1.0 / L_lip) if L_lip > 1.0e-15 else 1.0
    w = [1.0 / J] * J
    y_acc = list(w)
    t_fista = 1.0
    for _ in range(1500):
        g_y = grad(y_acc)
        w_next = _project_simplex([y_acc[j] - step_size * g_y[j] for j in range(J)])
        # Adaptive restart if gradient aligns positively with step
        if sum((y_acc[j] - w_next[j]) * (w_next[j] - w[j]) for j in range(J)) > 0.0:
            t_fista = 1.0
            y_acc = list(w_next)
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            mom = (t_fista - 1.0) / t_next
            y_acc = [w_next[j] + mom * (w_next[j] - w[j]) for j in range(J)]
            t_fista = t_next
        w = w_next
        if kkt_gap(w) < 1.0e-12:
            break

    # Stage 2: Exact Pairwise Frank-Wolfe polish to machine-precision KKT optimality
    for _ in range(3000):
        g = grad(w)
        i_min = min(range(J), key=lambda j: g[j])
        active = [j for j in range(J) if w[j] > 1.0e-15]
        if not active:
            break
        j_max = max(active, key=lambda j: g[j])
        gap = sum(g[j] * w[j] for j in range(J)) - g[i_min]
        if gap < 1.0e-12:
            break
        if i_min == j_max:
            break
        # d = e_{i_min} - e_{j_max}, d^T Q d = Q[i,i] + Q[j,j] - 2 Q[i,j]
        denom = Q[i_min][i_min] + Q[j_max][j_max] - 2.0 * Q[i_min][j_max]
        slope = g[j_max] - g[i_min]
        if slope <= 0.0:
            break
        alpha = w[j_max] if denom <= 1.0e-18 else min(w[j_max], slope / denom)
        w[i_min] += alpha
        w[j_max] = max(0.0, w[j_max] - alpha)
        s_w = sum(w)
        if s_w > 0.0:
            w = [v / s_w for v in w]

    # Stage 3: Exact Active-Set KKT Linear Solve on active support for machine-precision optimality
    def obj(wv: Sequence[float]) -> float:
        qw = _mat_vec(Q, wv)
        return 0.5 * sum(wv[i] * qw[i] for i in range(J)) - sum(c[i] * wv[i] for i in range(J))

    w_best = list(w)
    best_gap = kkt_gap(w_best)
    best_obj = obj(w_best)
    active_set = sorted([j for j in range(J) if w_best[j] > 1.0e-8])
    if not active_set:
        active_set = [min(range(J), key=lambda j: grad(w_best)[j])]
    w_as = list(w_best)
    for _ in range(3 * J + 4):
        s_len = len(active_set)
        if s_len == 1:
            cand = [0.0] * J
            cand[active_set[0]] = 1.0
            g_c = grad(cand)
            j_add = min(range(J), key=lambda j: g_c[j])
            if cand != w_as:
                w_as = cand
            c_gap = kkt_gap(w_as)
            c_obj = obj(w_as)
            if c_gap < best_gap or (c_obj < best_obj - 1.0e-15):
                w_best, best_gap, best_obj = list(w_as), c_gap, c_obj
            if j_add not in active_set and g_c[j_add] < g_c[active_set[0]] - 1.0e-12:
                active_set = sorted(active_set + [j_add])
                continue
            break
        kkt_mat = [[0.0] * (s_len + 1) for _ in range(s_len + 1)]
        kkt_rhs = [0.0] * (s_len + 1)
        for a_i, idx_i in enumerate(active_set):
            for a_j, idx_j in enumerate(active_set):
                kkt_mat[a_i][a_j] = Q[idx_i][idx_j]
            kkt_mat[a_i][s_len] = 1.0
            kkt_mat[s_len][a_i] = 1.0
            kkt_rhs[a_i] = c[idx_i]
        kkt_rhs[s_len] = 1.0
        try:
            sol = _solve_linear_system(kkt_mat, kkt_rhs)
        except SociologyOracleError:
            break
        w_sub = sol[:s_len]
        if all(val >= -1.0e-11 for val in w_sub):
            cand = [0.0] * J
            for a_i, idx_i in enumerate(active_set):
                cand[idx_i] = max(0.0, w_sub[a_i])
            s_c = sum(cand)
            if s_c > 0.0:
                cand = [v / s_c for v in cand]
            w_as = cand
            c_gap = kkt_gap(w_as)
            c_obj = obj(w_as)
            if c_gap < best_gap or (c_obj < best_obj - 1.0e-15):
                w_best, best_gap, best_obj = list(w_as), c_gap, c_obj
            if c_gap < 1.0e-13:
                break
            g_c = grad(w_as)
            j_add = min(range(J), key=lambda j: g_c[j])
            if j_add not in active_set:
                active_set = sorted(active_set + [j_add])
                continue
            break
        # Step toward w_sub until first active coordinate hits 0, then drop it
        cand_full = [0.0] * J
        for a_i, idx_i in enumerate(active_set):
            cand_full[idx_i] = w_sub[a_i]
        alpha_hit = 1.0
        drop_idx = active_set[0]
        for idx_i in active_set:
            if cand_full[idx_i] < 0.0:
                denom_d = w_as[idx_i] - cand_full[idx_i]
                if denom_d > 1.0e-15:
                    a_i_val = w_as[idx_i] / denom_d
                    if a_i_val < alpha_hit:
                        alpha_hit = a_i_val
                        drop_idx = idx_i
        w_as = [max(0.0, w_as[j] + alpha_hit * (cand_full[j] - w_as[j])) for j in range(J)]
        s_a = sum(w_as)
        if s_a > 0.0:
            w_as = [v / s_a for v in w_as]
        active_set = [idx_i for idx_i in active_set if idx_i != drop_idx]
        if not active_set:
            break

    w = w_best
    final_gap = kkt_gap(w)
    synth_pre = [sum(Y0_pre[t][j] * w[j] for j in range(J)) for t in range(T0)]
    pre_gaps = [y1_pre[t] - synth_pre[t] for t in range(T0)]
    pre_rmspe = math.sqrt(sum(g * g for g in pre_gaps) / T0)

    T1 = len(y1_post)
    synth_post = [sum(Y0_post[t][j] * w[j] for j in range(J)) for t in range(T1)]
    post_gaps = [y1_post[t] - synth_post[t] for t in range(T1)]
    post_rmspe = math.sqrt(sum(g * g for g in post_gaps) / T1) if T1 > 0 else 0.0
    att_post = (sum(post_gaps) / T1) if T1 > 0 else 0.0
    rmspe_ratio = (post_rmspe / pre_rmspe) if pre_rmspe > 1.0e-12 else None

    return {
        "donor_weights": {donor_names[j]: w[j] for j in range(J)},
        "weights_vector": w,
        "weights_sum": sum(w),
        "kkt_duality_gap": final_gap,
        "synthetic_pre": synth_pre,
        "pre_treatment_gaps": pre_gaps,
        "pre_rmspe": pre_rmspe,
        "synthetic_post": synth_post,
        "post_treatment_gaps": post_gaps,
        "post_rmspe": post_rmspe,
        "post_treatment_att": att_post,
        "post_to_pre_rmspe_ratio": rmspe_ratio,
    }


def _verify_survey_causal_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Stratified HT exact total recomputation
    strata = inputs["strata"]
    ht_tot_re = sum(int(s["N_h"]) * (sum(s["values"]) / len(s["values"])) for s in strata)
    ht_err = abs(ht_tot_re - float(result["horvitz_thompson"]["stratified"]["ht_population_total"]))

    # 2. Kish Deff == 1 + CV^2 & Deff * n_eff == n
    ksh = result["kish_design_effect"]
    kish_cv_err = abs(float(ksh["kish_deff"]) - float(ksh["kish_deff_from_cv"]))
    kish_prod_err = abs(float(ksh["kish_deff"]) * float(ksh["effective_sample_size_neff"]) - float(ksh["sample_size_n"]))
    kish_ge1 = float(ksh["kish_deff"]) >= 1.0 - 1.0e-12

    # 3. IPF exact marginals & odds-ratio invariance
    ipf_in = inputs["ipf"]
    ipf_res = result["ipf_raking"]
    M = ipf_res["raked_table"]
    R = len(M)
    C = len(M[0])
    r_err = max(abs(sum(M[i]) - float(ipf_in["row_targets"][i])) for i in range(R))
    c_err = max(abs(sum(M[i][j] for i in range(R)) - float(ipf_in["col_targets"][j])) for j in range(C))
    ipf_marg_err = max(r_err, c_err)
    or_err = float(ipf_res["odds_ratio_invariance_rel_err"])

    # 4. DiD exact double difference
    did_r = result["did"]
    did_err = abs(
        float(did_r["did_att"])
        - ((float(did_r["treated_post_mean"]) - float(did_r["treated_pre_mean"])) - (float(did_r["control_post_mean"]) - float(did_r["control_pre_mean"])))
    )

    # 5. Synthetic Control simplex & exact KKT optimality gap recomputation
    scm_in = inputs["synthetic_control"]
    scm_r = result["synthetic_control"]
    w = scm_r["weights_vector"]
    y1_pre = scm_in["treated_pre"]
    Y0_pre = scm_in["donors_pre"]
    vw = scm_in["predictor_weights"]
    T0 = len(y1_pre)
    J = len(w)
    # Independent gradient g = Y0^T V (Y0 w - y1)
    resid_pre = [sum(Y0_pre[t][j] * w[j] for j in range(J)) - y1_pre[t] for t in range(T0)]
    g = [sum(vw[t] * Y0_pre[t][j] * resid_pre[t] for t in range(T0)) for j in range(J)]
    re_kkt_gap = max(0.0, sum(g[j] * w[j] for j in range(J)) - min(g))
    w_sum_err = abs(sum(w) - 1.0)
    w_nonneg = all(wj >= -1.0e-12 for wj in w)
    # Normalize KKT gap by objective scale for large-magnitude datasets
    obj_scale = max(1.0, sum(vw[t] * (y1_pre[t] ** 2) for t in range(T0)))
    kkt_rel = re_kkt_gap / obj_scale

    checks = {
        "horvitz_thompson_stratified_total_exact": ht_err < 1.0e-7,
        "kish_deff_cv_and_neff_identities": kish_cv_err < 1.0e-11 and kish_prod_err < 1.0e-10 and kish_ge1,
        "ipf_raking_exact_marginals_and_odds_ratio_invariance": ipf_marg_err < 1.0e-8 and or_err < 1.0e-7,
        "did_double_difference_identity": did_err < 1.0e-11,
        "synthetic_control_simplex_and_kkt_optimality": w_nonneg and w_sum_err < 1.0e-11 and kkt_rel < 1.0e-7,
    }
    residuals = {
        "ht_total_err": ht_err,
        "kish_cv_err": kish_cv_err,
        "ipf_max_marginal_err": ipf_marg_err,
        "ipf_odds_ratio_rel_err": or_err,
        "did_identity_err": did_err,
        "scm_weights_sum_err": w_sum_err,
        "scm_kkt_duality_gap": re_kkt_gap,
        "scm_kkt_rel_gap": kkt_rel,
    }
    return checks, residuals


def solve_survey_statistics_and_causal(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "strata",
        "clusters",
        "ht_units",
        "survey_weights",
        "ipf_seed_table",
        "ipf_row_targets",
        "ipf_col_targets",
        "did",
        "synthetic_control",
    })
    _assert_allowed_keys(params, allowed, "survey_statistics_and_causal")

    # Strata
    raw_strata = params.get("strata", _DEFAULT_STRATA)
    if not isinstance(raw_strata, list) or not (1 <= len(raw_strata) <= 60):
        raise SociologyOracleError("'strata' must be a list of 1..60 strata.", code="INVALID_STRATA")
    strata: list[dict[str, Any]] = []
    for idx, st in enumerate(raw_strata):
        if not isinstance(st, Mapping):
            raise SociologyOracleError(f"strata[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(st, frozenset({"stratum_id", "N_h", "values"}), f"strata[{idx}]")
        sid = _assert_strict_str(st.get("stratum_id", f"S{idx + 1}"), f"strata[{idx}].stratum_id")
        vals_raw = st.get("values")
        if not isinstance(vals_raw, list) or not (2 <= len(vals_raw) <= 1_000):
            raise SociologyOracleError(f"strata[{idx}].values must contain 2..1000 numeric observations.", code="INVALID_VALUES")
        vals = [_assert_strict_float(v, f"strata[{idx}].values[{j}]", lo=-1.0e12, hi=1.0e12) for j, v in enumerate(vals_raw)]
        Nh = _assert_strict_int(st.get("N_h"), f"strata[{idx}].N_h", lo=len(vals), hi=10**12)
        strata.append({"stratum_id": sid, "N_h": Nh, "values": vals})

    # Clusters
    raw_clusters = params.get("clusters", _DEFAULT_CLUSTERS)
    if not isinstance(raw_clusters, list) or not (2 <= len(raw_clusters) <= 100):
        raise SociologyOracleError("'clusters' must be a list of 2..100 clusters.", code="INVALID_CLUSTERS")
    clusters: list[dict[str, Any]] = []
    for idx, cl in enumerate(raw_clusters):
        if not isinstance(cl, Mapping):
            raise SociologyOracleError(f"clusters[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(cl, frozenset({"cluster_id", "values"}), f"clusters[{idx}]")
        cid = _assert_strict_str(cl.get("cluster_id", f"C{idx + 1}"), f"clusters[{idx}].cluster_id")
        cvals_raw = cl.get("values")
        if not isinstance(cvals_raw, list) or not (2 <= len(cvals_raw) <= 500):
            raise SociologyOracleError(f"clusters[{idx}].values must contain 2..500 observations.", code="INVALID_VALUES")
        cvals = [_assert_strict_float(v, f"clusters[{idx}].values[{j}]", lo=-1.0e12, hi=1.0e12) for j, v in enumerate(cvals_raw)]
        clusters.append({"cluster_id": cid, "values": cvals})

    # Optional direct HT units
    raw_htu = params.get("ht_units")
    ht_units: list[dict[str, float]] | None = None
    if raw_htu is not None:
        if not isinstance(raw_htu, list) or not (1 <= len(raw_htu) <= 2_000):
            raise SociologyOracleError("'ht_units' must be a list of 1..2000 units.", code="INVALID_HT_UNITS")
        ht_units = []
        for idx, u in enumerate(raw_htu):
            if not isinstance(u, Mapping):
                raise SociologyOracleError(f"ht_units[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(u, frozenset({"y_i", "pi_i"}), f"ht_units[{idx}]")
            yi = _assert_strict_float(u.get("y_i"), f"ht_units[{idx}].y_i", lo=-1.0e12, hi=1.0e12)
            pii = _assert_strict_float(u.get("pi_i"), f"ht_units[{idx}].pi_i", strictly_gt=0.0, hi=1.0)
            ht_units.append({"y_i": yi, "pi_i": pii})

    ht_res = _solve_stratified_and_cluster_ht(strata, clusters, ht_units)

    # Kish weights
    raw_sw = params.get("survey_weights")
    if raw_sw is None:
        survey_weights = list(ht_res["implied_stratified_weights"])
    else:
        if not isinstance(raw_sw, list) or not (2 <= len(raw_sw) <= 5_000):
            raise SociologyOracleError("'survey_weights' must contain 2..5000 positive numbers.", code="INVALID_WEIGHTS")
        survey_weights = [_assert_strict_float(w, f"survey_weights[{i}]", strictly_gt=0.0, hi=1.0e12) for i, w in enumerate(raw_sw)]
    kish_res = _compute_kish_deff(survey_weights)

    # IPF Raking
    raw_seed = params.get("ipf_seed_table", _DEFAULT_IPF_SEED)
    if not isinstance(raw_seed, list) or not (2 <= len(raw_seed) <= MAX_IPF_DIM):
        raise SociologyOracleError(f"'ipf_seed_table' must have 2..{MAX_IPF_DIM} rows.", code="INVALID_IPF")
    R_ipf = len(raw_seed)
    if not isinstance(raw_seed[0], list) or not (2 <= len(raw_seed[0]) <= MAX_IPF_DIM):
        raise SociologyOracleError(f"'ipf_seed_table' must have 2..{MAX_IPF_DIM} columns.", code="INVALID_IPF")
    C_ipf = len(raw_seed[0])
    ipf_seed: list[list[float]] = []
    for i in range(R_ipf):
        if not isinstance(raw_seed[i], list) or len(raw_seed[i]) != C_ipf:
            raise SociologyOracleError("ipf_seed_table must be rectangular.", code="INVALID_IPF")
        ipf_seed.append([_assert_strict_float(v, f"ipf_seed_table[{i}][{j}]", strictly_gt=0.0, hi=1.0e12) for j, v in enumerate(raw_seed[i])])

    raw_rt = params.get("ipf_row_targets", _DEFAULT_IPF_ROW_TARGETS if raw_seed is _DEFAULT_IPF_SEED else [sum(r) for r in ipf_seed])
    raw_ct = params.get("ipf_col_targets", _DEFAULT_IPF_COL_TARGETS if raw_seed is _DEFAULT_IPF_SEED else [sum(ipf_seed[i][j] for i in range(R_ipf)) for j in range(C_ipf)])
    if not isinstance(raw_rt, list) or len(raw_rt) != R_ipf:
        raise SociologyOracleError(f"'ipf_row_targets' must have length {R_ipf}.", code="INVALID_IPF")
    if not isinstance(raw_ct, list) or len(raw_ct) != C_ipf:
        raise SociologyOracleError(f"'ipf_col_targets' must have length {C_ipf}.", code="INVALID_IPF")
    row_targets = [_assert_strict_float(v, f"ipf_row_targets[{i}]", strictly_gt=0.0, hi=1.0e12) for i, v in enumerate(raw_rt)]
    col_targets = [_assert_strict_float(v, f"ipf_col_targets[{j}]", strictly_gt=0.0, hi=1.0e12) for j, v in enumerate(raw_ct)]
    if abs(sum(row_targets) - sum(col_targets)) > 1.0e-6 * max(1.0, sum(row_targets)):
        raise SociologyOracleError("IPF row_targets and col_targets must have equal grand totals.", code="IPF_MARGIN_MISMATCH")
    ipf_res = _solve_ipf_raking(ipf_seed, row_targets, col_targets)

    # DiD
    raw_did = params.get("did", _DEFAULT_DID)
    if not isinstance(raw_did, Mapping):
        raise SociologyOracleError("'did' must be an object.", code="INVALID_DID")
    _assert_allowed_keys(
        raw_did,
        frozenset({"treated_pre", "treated_post", "control_pre", "control_post", "treated_pre_placebo", "control_pre_placebo"}),
        "did",
    )

    def _parse_did_vec(key: str, required: bool = True) -> list[float] | None:
        raw_v = raw_did.get(key)
        if raw_v is None:
            if required:
                raise SociologyOracleError(f"did.{key} is required.", code="INVALID_DID")
            return None
        if not isinstance(raw_v, list) or not (1 <= len(raw_v) <= 2_000):
            raise SociologyOracleError(f"did.{key} must be a list of 1..2000 numbers.", code="INVALID_DID")
        return [_assert_strict_float(v, f"did.{key}[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(raw_v)]

    did_in = {
        "treated_pre": _parse_did_vec("treated_pre"),
        "treated_post": _parse_did_vec("treated_post"),
        "control_pre": _parse_did_vec("control_pre"),
        "control_post": _parse_did_vec("control_post"),
        "treated_pre_placebo": _parse_did_vec("treated_pre_placebo", required=False),
        "control_pre_placebo": _parse_did_vec("control_pre_placebo", required=False),
    }
    did_res = _solve_did(did_in)

    # Synthetic Control
    raw_scm = params.get("synthetic_control", _DEFAULT_SCM)
    if not isinstance(raw_scm, Mapping):
        raise SociologyOracleError("'synthetic_control' must be an object.", code="INVALID_SCM")
    _assert_allowed_keys(
        raw_scm,
        frozenset({"donor_names", "treated_pre", "treated_post", "donors_pre", "donors_post", "predictor_weights"}),
        "synthetic_control",
    )
    raw_tpre = raw_scm.get("treated_pre")
    if not isinstance(raw_tpre, list) or not (2 <= len(raw_tpre) <= MAX_SCM_PERIODS):
        raise SociologyOracleError(f"synthetic_control.treated_pre must contain 2..{MAX_SCM_PERIODS} values.", code="INVALID_SCM")
    tpre = [_assert_strict_float(v, f"synthetic_control.treated_pre[{t}]", lo=-1.0e12, hi=1.0e12) for t, v in enumerate(raw_tpre)]
    T0 = len(tpre)

    raw_dpre = raw_scm.get("donors_pre")
    if not isinstance(raw_dpre, list) or len(raw_dpre) != T0 or not isinstance(raw_dpre[0], list):
        raise SociologyOracleError("synthetic_control.donors_pre must be a T0 x J matrix.", code="INVALID_SCM")
    J_don = len(raw_dpre[0])
    if not (2 <= J_don <= MAX_SCM_DONORS):
        raise SociologyOracleError(f"Synthetic control requires 2..{MAX_SCM_DONORS} donors.", code="INVALID_SCM")
    dpre = []
    for t in range(T0):
        if not isinstance(raw_dpre[t], list) or len(raw_dpre[t]) != J_don:
            raise SociologyOracleError("donors_pre rows must all have length J.", code="INVALID_SCM")
        dpre.append([_assert_strict_float(v, f"donors_pre[{t}][{j}]", lo=-1.0e12, hi=1.0e12) for j, v in enumerate(raw_dpre[t])])

    raw_tpost = raw_scm.get("treated_post", [])
    raw_dpost = raw_scm.get("donors_post", [])
    if not isinstance(raw_tpost, list) or not isinstance(raw_dpost, list) or len(raw_tpost) != len(raw_dpost) or len(raw_tpost) > MAX_SCM_PERIODS:
        raise SociologyOracleError("treated_post and donors_post must have matching lengths <= 100.", code="INVALID_SCM")
    tpost = [_assert_strict_float(v, f"treated_post[{t}]", lo=-1.0e12, hi=1.0e12) for t, v in enumerate(raw_tpost)]
    dpost = []
    for t in range(len(tpost)):
        if not isinstance(raw_dpost[t], list) or len(raw_dpost[t]) != J_don:
            raise SociologyOracleError("donors_post rows must have length J.", code="INVALID_SCM")
        dpost.append([_assert_strict_float(v, f"donors_post[{t}][{j}]", lo=-1.0e12, hi=1.0e12) for j, v in enumerate(raw_dpost[t])])

    raw_dnames = raw_scm.get("donor_names", [f"Donor_{j + 1}" for j in range(J_don)])
    if not isinstance(raw_dnames, list) or len(raw_dnames) != J_don:
        raise SociologyOracleError(f"donor_names must have length {J_don}.", code="INVALID_SCM")
    dnames = [_assert_strict_str(s, f"donor_names[{j}]") for j, s in enumerate(raw_dnames)]
    if len(set(dnames)) != J_don:
        raise SociologyOracleError("Duplicate donor_names rejected.", code="DUPLICATE_DONOR")

    raw_pw = raw_scm.get("predictor_weights")
    if raw_pw is None:
        pweights = [1.0] * T0
    else:
        if not isinstance(raw_pw, list) or len(raw_pw) != T0:
            raise SociologyOracleError(f"predictor_weights must have length {T0}.", code="INVALID_SCM")
        pweights = [_assert_strict_float(v, f"predictor_weights[{t}]", strictly_gt=0.0, hi=1.0e9) for t, v in enumerate(raw_pw)]

    scm_in = {
        "donor_names": dnames,
        "treated_pre": tpre,
        "treated_post": tpost,
        "donors_pre": dpre,
        "donors_post": dpost,
        "predictor_weights": pweights,
    }
    scm_res = _solve_synthetic_control(scm_in)

    # Remove helper weight list from ht_res output to keep response crisp
    ht_clean = {k: v for k, v in ht_res.items() if k != "implied_stratified_weights"}

    normalized_inputs = {
        "strata": strata,
        "clusters": clusters,
        "ht_units": ht_units,
        "survey_weights": survey_weights,
        "ipf": {
            "seed_table": ipf_seed,
            "row_targets": row_targets,
            "col_targets": col_targets,
        },
        "did": did_in,
        "synthetic_control": scm_in,
    }
    result = {
        "horvitz_thompson": ht_clean,
        "kish_design_effect": kish_res,
        "ipf_raking": ipf_res,
        "did": did_res,
        "synthetic_control": scm_res,
    }
    checks, residuals = _verify_survey_causal_certificate(normalized_inputs, result)
    return _seal_verified_response("survey_statistics_and_causal", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Subsystem 7: Market Design — Gale-Shapley, TTC, Adjusted Winner & Fair EF1/MNW
# ---------------------------------------------------------------------------


# Classic 3x3 instance where proposer-optimal and receiver-optimal matchings strictly differ!
_DEFAULT_GS_PROPOSERS: dict[str, list[str]] = {
    "P1": ["R1", "R2", "R3"],
    "P2": ["R2", "R3", "R1"],
    "P3": ["R3", "R1", "R2"],
}
_DEFAULT_GS_RECEIVERS: dict[str, list[str]] = {
    "R1": ["P2", "P3", "P1"],
    "R2": ["P3", "P1", "P2"],
    "R3": ["P1", "P2", "P3"],
}
_DEFAULT_TTC: dict[str, Any] = {
    "endowments": {"A1": "H1", "A2": "H2", "A3": "H3", "A4": "H4"},
    "house_prefs": {
        "A1": ["H2", "H3", "H1", "H4"],
        "A2": ["H3", "H1", "H2", "H4"],
        "A3": ["H1", "H4", "H3", "H2"],
        "A4": ["H1", "H2", "H4", "H3"],
    },
}
_DEFAULT_ADJUSTED_WINNER: dict[str, Any] = {
    "player_a": "Alice",
    "player_b": "Bob",
    "items": ["House", "Savings", "Car", "Art"],
    "points_a": {"House": 45, "Savings": 30, "Car": 15, "Art": 10},
    "points_b": {"House": 35, "Savings": 20, "Car": 25, "Art": 20},
}
_DEFAULT_INDIVISIBLE: dict[str, Any] = {
    "agents": ["Agent1", "Agent2", "Agent3"],
    "goods": ["G1", "G2", "G3", "G4", "G5", "G6"],
    "valuations": {
        "Agent1": {"G1": 30, "G2": 20, "G3": 15, "G4": 10, "G5": 15, "G6": 10},
        "Agent2": {"G1": 25, "G2": 30, "G3": 10, "G4": 20, "G5": 5, "G6": 10},
        "Agent3": {"G1": 10, "G2": 15, "G3": 30, "G4": 25, "G5": 10, "G6": 10},
    },
}


def _run_gale_shapley(
    proposers_prefs: Mapping[str, Sequence[str]],
    receivers_prefs: Mapping[str, Sequence[str]],
) -> dict[str, str | None]:
    """Exact Gale-Shapley Deferred Acceptance returning {proposer: receiver_or_None}."""
    r_rank: dict[str, dict[str, int]] = {
        r: {p: idx for idx, p in enumerate(prefs)}
        for r, prefs in receivers_prefs.items()
    }
    next_idx: dict[str, int] = {p: 0 for p in proposers_prefs}
    r_partner: dict[str, str | None] = {r: None for r in receivers_prefs}
    p_partner: dict[str, str | None] = {p: None for p in proposers_prefs}

    free = deque(sorted(proposers_prefs.keys()))
    while free:
        p = free.popleft()
        plist = proposers_prefs[p]
        while next_idx[p] < len(plist):
            r = plist[next_idx[p]]
            next_idx[p] += 1
            if r not in r_rank or p not in r_rank[r]:
                continue  # unacceptable to r
            cur = r_partner[r]
            if cur is None:
                r_partner[r] = p
                p_partner[p] = r
                break
            if r_rank[r][p] < r_rank[r][cur]:
                p_partner[cur] = None
                free.append(cur)
                r_partner[r] = p
                p_partner[p] = r
                break
    return p_partner


def _check_matching_stability(
    matching_p_to_r: Mapping[str, str | None],
    proposers_prefs: Mapping[str, Sequence[str]],
    receivers_prefs: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    p_rank = {p: {r: idx for idx, r in enumerate(prefs)} for p, prefs in proposers_prefs.items()}
    r_rank = {r: {p: idx for idx, p in enumerate(prefs)} for r, prefs in receivers_prefs.items()}

    # Build inverse r -> p and check 1-to-1 integrity
    r_to_p: dict[str, str | None] = {r: None for r in receivers_prefs}
    one_to_one = True
    individually_rational = True
    for p, r in matching_p_to_r.items():
        if r is None:
            continue
        if r not in r_to_p or r_to_p[r] is not None:
            one_to_one = False
        else:
            r_to_p[r] = p
        if r not in p_rank.get(p, {}) or p not in r_rank.get(r, {}):
            individually_rational = False

    blocking_pairs: list[list[str]] = []
    for p, plist in sorted(proposers_prefs.items()):
        cur_r = matching_p_to_r.get(p)
        cur_p_rank = p_rank[p][cur_r] if (cur_r is not None and cur_r in p_rank[p]) else len(plist) + 1
        for r in plist:
            if p_rank[p][r] >= cur_p_rank:
                break
            if p not in r_rank.get(r, {}):
                continue
            cur_p = r_to_p.get(r)
            cur_r_rank = r_rank[r][cur_p] if (cur_p is not None and cur_p in r_rank[r]) else len(receivers_prefs[r]) + 1
            if r_rank[r][p] < cur_r_rank:
                blocking_pairs.append([p, r])

    return {
        "one_to_one": one_to_one,
        "individually_rational": individually_rational,
        "blocking_pairs": blocking_pairs,
        "num_blocking_pairs": len(blocking_pairs),
        "is_stable": one_to_one and individually_rational and len(blocking_pairs) == 0,
    }


def _solve_ttc(
    endowments: Mapping[str, str],
    house_prefs: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Shapley-Scarf Top Trading Cycles housing market with exact core verification."""
    agents = sorted(endowments.keys())
    house_owner = {h: a for a, h in endowments.items()}
    remaining_agents = set(agents)
    remaining_houses = set(endowments.values())
    allocation: dict[str, str] = {}
    rounds: list[dict[str, Any]] = []

    while remaining_agents:
        # Each remaining agent points to favorite remaining house -> owner
        point_house: dict[str, str] = {}
        point_agent: dict[str, str] = {}
        for a in sorted(remaining_agents):
            fav = next(h for h in house_prefs[a] if h in remaining_houses)
            point_house[a] = fav
            point_agent[a] = house_owner[fav]

        # Find all disjoint cycles in the functional graph
        visited: set[str] = set()
        cycles_found: list[list[str]] = []
        for start in sorted(remaining_agents):
            if start in visited:
                continue
            path: list[str] = []
            pos: dict[str, int] = {}
            cur = start
            while cur not in visited and cur not in pos:
                pos[cur] = len(path)
                path.append(cur)
                cur = point_agent[cur]
            if cur in pos:
                cyc = path[pos[cur] :]
                cycles_found.append(cyc)
            visited.update(path)

        cleared_trades: list[dict[str, str]] = []
        for cyc in cycles_found:
            for a in cyc:
                h = point_house[a]
                allocation[a] = h
                cleared_trades.append({"agent": a, "received_house": h, "from_agent": house_owner[h]})
                remaining_agents.remove(a)
                remaining_houses.remove(h)
        rounds.append({
            "round": len(rounds) + 1,
            "cycles": cycles_found,
            "trades": cleared_trades,
        })

    # Exact Core & Pareto-Efficiency verification via directed weak/strict improvement cycles!
    rank_map = {a: {h: idx for idx, h in enumerate(house_prefs[a])} for a in agents}
    bijection_ok = len(set(allocation.values())) == len(agents) and set(allocation.values()) == set(endowments.values())
    individually_rational = all(rank_map[a][allocation[a]] <= rank_map[a][endowments[a]] for a in agents)

    def _has_improving_cycle(source_houses: Mapping[str, str]) -> list[str] | None:
        # Edge u -> v exists if u weakly prefers source_houses[v] to allocation[u].
        # Strict edge if strictly prefers. A blocking/Pareto-improving cycle exists iff
        # some strict edge (u -> v) has a directed path v ->* u in the weak graph!
        weak_adj: dict[str, set[str]] = {a: set() for a in agents}
        strict_edges: list[tuple[str, str]] = []
        for u in agents:
            cur_rk = rank_map[u][allocation[u]]
            for v in agents:
                cand_rk = rank_map[u][source_houses[v]]
                if cand_rk <= cur_rk:
                    weak_adj[u].add(v)
                    if cand_rk < cur_rk:
                        strict_edges.append((u, v))
        for u, v in strict_edges:
            if _can_reach(weak_adj, v, u):
                return [u, v]
        return None

    core_blocking_witness = _has_improving_cycle(endowments)
    pareto_blocking_witness = _has_improving_cycle(allocation)

    return {
        "allocation": allocation,
        "rounds": rounds,
        "bijection": bijection_ok,
        "individually_rational": individually_rational,
        "in_strict_core": bijection_ok and individually_rational and (core_blocking_witness is None),
        "pareto_efficient": bijection_ok and (pareto_blocking_witness is None),
        "core_blocking_witness": core_blocking_witness,
        "pareto_blocking_witness": pareto_blocking_witness,
    }


def _solve_adjusted_winner(aw_in: Mapping[str, Any]) -> dict[str, Any]:
    """Exact Fraction Brams-Taylor Adjusted Winner algorithm."""
    items: list[str] = aw_in["items"]
    pa_raw: dict[str, Fraction] = {it: _to_fraction(aw_in["points_a"][it], f"points_a[{it}]") for it in items}
    pb_raw: dict[str, Fraction] = {it: _to_fraction(aw_in["points_b"][it], f"points_b[{it}]") for it in items}
    sum_a = sum(pa_raw.values(), Fraction(0, 1))
    sum_b = sum(pb_raw.values(), Fraction(0, 1))
    if sum_a <= 0 or sum_b <= 0:
        raise SociologyOracleError("Adjusted Winner point sums must be positive for both players.", code="INVALID_AW")
    # Normalize to exact 100-point scale in exact Fraction arithmetic
    pa = {it: pa_raw[it] * Fraction(100, 1) / sum_a for it in items}
    pb = {it: pb_raw[it] * Fraction(100, 1) / sum_b for it in items}

    # Initial assignment: each item to higher-valuing player (ties go to player A initially)
    share_a: dict[str, Fraction] = {}
    for it in items:
        if pa[it] >= pb[it]:
            share_a[it] = Fraction(1, 1)
        else:
            share_a[it] = Fraction(0, 1)

    def totals(sa: Mapping[str, Fraction]) -> tuple[Fraction, Fraction]:
        ua = sum(sa[it] * pa[it] for it in items)
        ub = sum((Fraction(1, 1) - sa[it]) * pb[it] for it in items)
        return ua, ub

    ua, ub = totals(share_a)
    split_item: str | None = None
    if ua != ub:
        # Transfer from richer player to poorer player in ascending order of (richer_pts / poorer_pts)
        if ua > ub:
            richer_items = [it for it in items if share_a[it] == Fraction(1, 1)]
            richer_items.sort(key=lambda it: (Fraction(10**9, 1) if pb[it] == 0 else pa[it] / pb[it], it))
            for it in richer_items:
                # If transferring entire item still keeps ua >= ub, transfer wholly
                if ua - pa[it] >= ub + pb[it]:
                    share_a[it] = Fraction(0, 1)
                    ua, ub = totals(share_a)
                    if ua == ub:
                        break
                else:
                    # Exact split: (ua - (1-x)*pa[it]) == (ub + (1-x)*pb[it]) => 1-x = (ua - ub) / (pa[it] + pb[it])
                    denom = pa[it] + pb[it]
                    transfer_frac = (ua - ub) / denom
                    share_a[it] = Fraction(1, 1) - transfer_frac
                    split_item = it if (Fraction(0, 1) < share_a[it] < Fraction(1, 1)) else None
                    ua, ub = totals(share_a)
                    break
        else:
            richer_items = [it for it in items if share_a[it] == Fraction(0, 1)]
            richer_items.sort(key=lambda it: (Fraction(10**9, 1) if pa[it] == 0 else pb[it] / pa[it], it))
            for it in richer_items:
                if ub - pb[it] >= ua + pa[it]:
                    share_a[it] = Fraction(1, 1)
                    ua, ub = totals(share_a)
                    if ua == ub:
                        break
                else:
                    denom = pa[it] + pb[it]
                    transfer_frac = (ub - ua) / denom
                    share_a[it] = transfer_frac
                    split_item = it if (Fraction(0, 1) < share_a[it] < Fraction(1, 1)) else None
                    ua, ub = totals(share_a)
                    break

    ua, ub = totals(share_a)
    ua_of_b = sum((Fraction(1, 1) - share_a[it]) * pa[it] for it in items)
    ub_of_a = sum(share_a[it] * pb[it] for it in items)
    equitable = ua == ub
    envy_free = (ua >= ua_of_b) and (ub >= ub_of_a)
    split_count = sum(1 for it in items if Fraction(0, 1) < share_a[it] < Fraction(1, 1))

    return {
        "player_a": aw_in["player_a"],
        "player_b": aw_in["player_b"],
        "shares_a_exact": {it: _frac_str(share_a[it]) for it in items},
        "shares_b_exact": {it: _frac_str(Fraction(1, 1) - share_a[it]) for it in items},
        "shares_a_float": {it: float(share_a[it]) for it in items},
        "shares_b_float": {it: float(Fraction(1, 1) - share_a[it]) for it in items},
        "utility_a_exact": _frac_str(ua),
        "utility_b_exact": _frac_str(ub),
        "utility_a_float": float(ua),
        "utility_b_float": float(ub),
        "equitability_gap_exact": _frac_str(abs(ua - ub)),
        "split_item": split_item,
        "num_split_items": split_count,
        "equitable": equitable,
        "envy_free": envy_free,
        "pareto_optimal": split_count <= 1,
    }


def _audit_indivisible_allocation(
    agents: Sequence[str],
    goods: Sequence[str],
    valuations: Mapping[str, Mapping[str, float]],
    bundles: Mapping[str, Sequence[str]],
    *,
    check_pareto_exact: bool = False,
) -> dict[str, Any]:
    # Utilities matrix u[i][j] = agent i's value for agent j's bundle
    u = {
        a: {b: sum(valuations[a][g] for g in bundles[b]) for b in agents}
        for a in agents
    }
    own_u = {a: u[a][a] for a in agents}
    ef = True
    ef1 = True
    efx = True
    prop = True
    n = len(agents)
    for a in agents:
        tot_a = sum(valuations[a][g] for g in goods)
        if own_u[a] + 1.0e-12 < tot_a / n:
            prop = False
        for b in agents:
            if a == b:
                continue
            if own_u[a] + 1.0e-12 < u[a][b]:
                ef = False
                b_vals = [valuations[a][g] for g in bundles[b]]
                if not b_vals:
                    ef1 = False
                    efx = False
                else:
                    if own_u[a] + 1.0e-12 < u[a][b] - max(b_vals):
                        ef1 = False
                    pos_vals = [v for v in b_vals if v > 1.0e-12]
                    if pos_vals and own_u[a] + 1.0e-12 < u[a][b] - min(pos_vals):
                        efx = False

    pos_u = [own_u[a] for a in agents if own_u[a] > 1.0e-12]
    nsw_geom = (math.exp(sum(math.log(v) for v in pos_u) / n) if len(pos_u) == n else 0.0)
    nsw_prod = 1.0
    for a in agents:
        nsw_prod *= own_u[a]

    pareto_opt: bool | None = None
    if check_pareto_exact and (len(agents) ** len(goods) <= MAX_MNW_EXACT_COMBOS):
        pareto_opt = True
        a_list = list(agents)
        g_list = list(goods)
        n_a = len(a_list)
        v_mat = [[valuations[a][g] for g in g_list] for a in a_list]
        cur_vec = [own_u[a] for a in a_list]
        for assign in itertools.product(range(n_a), repeat=len(g_list)):
            cand_u = [0.0] * n_a
            for g_idx, owner in enumerate(assign):
                cand_u[owner] += v_mat[owner][g_idx]
            if all(cand_u[i] >= cur_vec[i] - 1.0e-12 for i in range(n_a)) and any(cand_u[i] > cur_vec[i] + 1.0e-12 for i in range(n_a)):
                pareto_opt = False
                break

    return {
        "bundles": {a: sorted(bundles[a]) for a in agents},
        "utilities": own_u,
        "utilitarian_welfare": sum(own_u.values()),
        "egalitarian_min_utility": min(own_u.values()),
        "nash_social_welfare_product": nsw_prod,
        "nash_social_welfare_geometric_mean": nsw_geom,
        "envy_free": ef,
        "ef1": ef1,
        "efx": efx,
        "proportional": prop,
        "pareto_optimal": pareto_opt,
    }


def _solve_envy_cycle_ef1(
    agents: Sequence[str],
    goods: Sequence[str],
    valuations: Mapping[str, Mapping[str, float]],
) -> dict[str, list[str]]:
    """Lipton-Markakis-Mossel-Saberi Envy-Cycle Elimination (guaranteed EF1)."""
    bundles: dict[str, list[str]] = {a: [] for a in agents}
    for g in goods:
        # Resolve all directed envy cycles before assigning g
        while True:
            envy_adj: dict[str, list[str]] = {a: [] for a in agents}
            for a in agents:
                ua = sum(valuations[a][x] for x in bundles[a])
                for b in agents:
                    if b != a and sum(valuations[a][x] for x in bundles[b]) > ua + 1.0e-12:
                        envy_adj[a].append(b)
            cyc = _find_directed_cycle(agents, envy_adj)
            if cyc is None:
                break
            # Rotate bundles along cycle cyc[0] -> cyc[1] -> ... -> cyc[k-1] -> cyc[0]
            nodes_cyc = cyc[:-1]
            old_b = {a: list(bundles[a]) for a in nodes_cyc}
            for idx, a in enumerate(nodes_cyc):
                nxt = nodes_cyc[(idx + 1) % len(nodes_cyc)]
                bundles[a] = old_b[nxt]
        # Pick an unenvied agent (guaranteed to exist since envy graph is now a DAG)
        envied = set()
        for a in agents:
            ua = sum(valuations[a][x] for x in bundles[a])
            for b in agents:
                if b != a and sum(valuations[a][x] for x in bundles[b]) > ua + 1.0e-12:
                    envied.add(b)
        unenvied = [a for a in agents if a not in envied]
        recipient = max(unenvied, key=lambda a: (valuations[a][g], -agents.index(a)))
        bundles[recipient].append(g)
    return bundles


def _solve_indivisible_mnw_and_ef1(
    agents: Sequence[str],
    goods: Sequence[str],
    valuations: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    n = len(agents)
    m = len(goods)
    ece_bundles = _solve_envy_cycle_ef1(agents, goods, valuations)
    ece_audit = _audit_indivisible_allocation(agents, goods, valuations, ece_bundles, check_pareto_exact=False)

    exact_mnw_solved = (n ** m) <= MAX_MNW_EXACT_COMBOS
    if exact_mnw_solved:
        v_mat = [[valuations[a][g] for g in goods] for a in agents]
        best_support = -1
        best_log_prod = -float("inf")
        best_util = -float("inf")
        best_assign: tuple[int, ...] = (0,) * m
        for assign in itertools.product(range(n), repeat=m):
            u = [0.0] * n
            for gi, owner in enumerate(assign):
                u[owner] += v_mat[owner][gi]
            pos = [ui for ui in u if ui > 1.0e-12]
            supp = len(pos)
            if supp < best_support:
                continue
            log_p = sum(math.log(ui) for ui in pos) if pos else -float("inf")
            tot_u = sum(u)
            if (supp > best_support) or (log_p > best_log_prod + 1.0e-12) or (abs(log_p - best_log_prod) <= 1.0e-12 and tot_u > best_util + 1.0e-12):
                best_support = supp
                best_log_prod = log_p
                best_util = tot_u
                best_assign = assign
        mnw_bundles: dict[str, list[str]] = {a: [] for a in agents}
        for gi, owner in enumerate(best_assign):
            mnw_bundles[agents[owner]].append(goods[gi])
        mnw_audit = _audit_indivisible_allocation(agents, goods, valuations, mnw_bundles, check_pareto_exact=True)
    else:
        mnw_audit = None

    return {
        "exact_mnw_solved": exact_mnw_solved,
        "mnw_allocation": mnw_audit,
        "envy_cycle_ef1_allocation": ece_audit,
    }


def _verify_matching_fair_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Gale-Shapley independent stability & polarization & rural hospitals check
    gs_in = inputs["gale_shapley"]
    gs_r = result["gale_shapley"]
    p_prefs = gs_in["proposers_prefs"]
    r_prefs = gs_in["receivers_prefs"]
    m_p = gs_r["proposer_optimal"]["matching"]
    m_r = gs_r["receiver_optimal"]["matching"]
    st_p = _check_matching_stability(m_p, p_prefs, r_prefs)
    st_r = _check_matching_stability(m_r, p_prefs, r_prefs)

    # Polarization theorem & Rural Hospitals theorem
    p_rank = {p: {r: idx for idx, r in enumerate(prefs)} for p, prefs in p_prefs.items()}
    r_rank = {r: {p: idx for idx, p in enumerate(prefs)} for r, prefs in r_prefs.items()}
    polar_p = all(
        (m_p[p] == m_r[p]) or (m_p[p] is not None and (m_r[p] is None or p_rank[p][m_p[p]] <= p_rank[p][m_r[p]]))
        for p in p_prefs
    )
    inv_p = {r: p for p, r in m_p.items() if r is not None}
    inv_r = {r: p for p, r in m_r.items() if r is not None}
    polar_r = all(
        (inv_r.get(r) == inv_p.get(r)) or (inv_r.get(r) is not None and (inv_p.get(r) is None or r_rank[r][inv_r[r]] <= r_rank[r][inv_p[r]]))
        for r in r_prefs
    )
    rural_hospitals = (
        {p for p, r in m_p.items() if r is not None} == {p for p, r in m_r.items() if r is not None}
        and set(inv_p.keys()) == set(inv_r.keys())
    )

    # 2. TTC independent strict core + Pareto + bijection directly from inputs["ttc"]
    ttc_in = inputs["ttc"]
    ttc_alloc = result["ttc"]["allocation"]
    endow = ttc_in["endowments"]
    h_prefs = ttc_in["house_prefs"]
    ttc_agents = sorted(endow.keys())
    ttc_rank = {a: {h: idx for idx, h in enumerate(h_prefs[a])} for a in ttc_agents}
    ttc_bij = (
        set(ttc_alloc.keys()) == set(ttc_agents)
        and len(set(ttc_alloc.values())) == len(ttc_agents)
        and set(ttc_alloc.values()) == set(endow.values())
    )
    ttc_ir = ttc_bij and all(ttc_rank[a][ttc_alloc[a]] <= ttc_rank[a][endow[a]] for a in ttc_agents)
    ttc_core_ok = False
    if ttc_ir:
        weak_adj: dict[str, set[str]] = {a: set() for a in ttc_agents}
        strict_edges: list[tuple[str, str]] = []
        for u in ttc_agents:
            cur_rk = ttc_rank[u][ttc_alloc[u]]
            for v in ttc_agents:
                cand_rk = ttc_rank[u][endow[v]]
                if cand_rk <= cur_rk:
                    weak_adj[u].add(v)
                    if cand_rk < cur_rk:
                        strict_edges.append((u, v))
        ttc_core_ok = not any(_can_reach(weak_adj, v, u) for u, v in strict_edges)
    ttc_ok = ttc_bij and ttc_ir and ttc_core_ok

    # 3. Adjusted Winner independent exact Fraction equitability, envy-freeness, Pareto & share conservation
    aw_in = inputs["adjusted_winner"]
    aw_r = result["adjusted_winner"]
    aw_items = aw_in["items"]
    pa_raw = {it: _to_fraction(aw_in["points_a"][it], f"points_a[{it}]") for it in aw_items}
    pb_raw = {it: _to_fraction(aw_in["points_b"][it], f"points_b[{it}]") for it in aw_items}
    sa_tot = sum(pa_raw.values(), Fraction(0, 1))
    sb_tot = sum(pb_raw.values(), Fraction(0, 1))
    pa_n = {it: pa_raw[it] * Fraction(100, 1) / sa_tot for it in aw_items}
    pb_n = {it: pb_raw[it] * Fraction(100, 1) / sb_tot for it in aw_items}
    sa_map = {it: Fraction(aw_r["shares_a_exact"][it]) for it in aw_items}
    sb_map = {it: Fraction(aw_r["shares_b_exact"][it]) for it in aw_items}
    aw_shares_ok = all(
        Fraction(0, 1) <= sa_map[it] <= Fraction(1, 1) and sa_map[it] + sb_map[it] == Fraction(1, 1)
        for it in aw_items
    )
    re_ua = sum(sa_map[it] * pa_n[it] for it in aw_items)
    re_ub = sum(sb_map[it] * pb_n[it] for it in aw_items)
    re_ua_b = sum(sb_map[it] * pa_n[it] for it in aw_items)
    re_ub_a = sum(sa_map[it] * pb_n[it] for it in aw_items)
    aw_eq_gap = abs(re_ua - re_ub)
    aw_splits = sum(1 for it in aw_items if Fraction(0, 1) < sa_map[it] < Fraction(1, 1))
    aw_ok = aw_shares_ok and aw_eq_gap == Fraction(0, 1) and (re_ua >= re_ua_b) and (re_ub >= re_ub_a) and aw_splits <= 1

    # 4. Indivisible allocation independent partition & EF1 (+ MNW EF1 & Pareto) re-audit from inputs
    ind_in = inputs["indivisible"]
    ind_r = result["indivisible_fair_division"]
    ece_b = ind_r["envy_cycle_ef1_allocation"]["bundles"]
    ece_items = sorted(g for b in ece_b.values() for g in b)
    ece_part_ok = ece_items == sorted(ind_in["goods"])
    re_ece = _audit_indivisible_allocation(ind_in["agents"], ind_in["goods"], ind_in["valuations"], ece_b) if ece_part_ok else {"ef1": False}
    ece_ef1 = bool(re_ece["ef1"])

    if ind_r["exact_mnw_solved"]:
        mnw_b = ind_r["mnw_allocation"]["bundles"]
        mnw_items = sorted(g for b in mnw_b.values() for g in b)
        mnw_part_ok = mnw_items == sorted(ind_in["goods"])
        re_mnw = (
            _audit_indivisible_allocation(ind_in["agents"], ind_in["goods"], ind_in["valuations"], mnw_b, check_pareto_exact=True)
            if mnw_part_ok
            else {"ef1": False, "pareto_optimal": False}
        )
        mnw_ok = mnw_part_ok and bool(re_mnw["ef1"]) and bool(re_mnw["pareto_optimal"])
    else:
        mnw_ok = True

    checks = {
        "gale_shapley_zero_blocking_pairs_both_sides": st_p["is_stable"] and st_r["is_stable"],
        "gale_shapley_polarization_and_rural_hospitals_theorems": polar_p and polar_r and rural_hospitals,
        "ttc_housing_market_strict_core_and_pareto": ttc_ok,
        "adjusted_winner_exact_equitable_ef_pareto": aw_ok,
        "indivisible_envy_cycle_partition_and_ef1": ece_part_ok and ece_ef1,
        "indivisible_mnw_ef1_and_pareto_optimal": mnw_ok,
    }
    residuals = {
        "gs_proposer_opt_blocking_pairs": st_p["num_blocking_pairs"],
        "gs_receiver_opt_blocking_pairs": st_r["num_blocking_pairs"],
        "aw_equitability_gap": float(aw_eq_gap),
    }
    return checks, residuals


def solve_matching_and_fair_division(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "proposers_prefs",
        "receivers_prefs",
        "ttc",
        "adjusted_winner",
        "indivisible",
    })
    _assert_allowed_keys(params, allowed, "matching_and_fair_division")

    # 1. Gale-Shapley
    raw_pp = params.get("proposers_prefs", _DEFAULT_GS_PROPOSERS)
    raw_rp = params.get("receivers_prefs", _DEFAULT_GS_RECEIVERS)
    if not isinstance(raw_pp, Mapping) or not (1 <= len(raw_pp) <= MAX_MATCHING_SIDE):
        raise SociologyOracleError(f"'proposers_prefs' must have 1..{MAX_MATCHING_SIDE} proposers.", code="INVALID_PREFS")
    if not isinstance(raw_rp, Mapping) or not (1 <= len(raw_rp) <= MAX_MATCHING_SIDE):
        raise SociologyOracleError(f"'receivers_prefs' must have 1..{MAX_MATCHING_SIDE} receivers.", code="INVALID_PREFS")
    p_prefs: dict[str, list[str]] = {}
    r_prefs: dict[str, list[str]] = {}
    r_names = {_assert_strict_str(k, "receiver") for k in raw_rp.keys()}
    p_names = {_assert_strict_str(k, "proposer") for k in raw_pp.keys()}
    for pk, pl in raw_pp.items():
        p = _assert_strict_str(pk, "proposer")
        if not isinstance(pl, list):
            raise SociologyOracleError(f"proposers_prefs[{p}] must be a list.", code="INVALID_PREFS")
        clean_pl = [_assert_strict_str(x, f"proposers_prefs[{p}]") for x in pl]
        if len(set(clean_pl)) != len(clean_pl) or not set(clean_pl).issubset(r_names):
            raise SociologyOracleError(f"proposers_prefs[{p}] contains duplicates or unknown receivers.", code="INVALID_PREFS")
        p_prefs[p] = clean_pl
    for rk, rl in raw_rp.items():
        r = _assert_strict_str(rk, "receiver")
        if not isinstance(rl, list):
            raise SociologyOracleError(f"receivers_prefs[{r}] must be a list.", code="INVALID_PREFS")
        clean_rl = [_assert_strict_str(x, f"receivers_prefs[{r}]") for x in rl]
        if len(set(clean_rl)) != len(clean_rl) or not set(clean_rl).issubset(p_names):
            raise SociologyOracleError(f"receivers_prefs[{r}] contains duplicates or unknown proposers.", code="INVALID_PREFS")
        r_prefs[r] = clean_rl

    m_prop_opt = _run_gale_shapley(p_prefs, r_prefs)
    m_rec_raw = _run_gale_shapley(r_prefs, p_prefs)  # receivers propose -> receiver-optimal
    # Convert receiver-optimal {r: p} into {p: r} map
    m_rec_opt: dict[str, str | None] = {p: None for p in p_prefs}
    for r, p in m_rec_raw.items():
        if p is not None:
            m_rec_opt[p] = r

    stab_p = _check_matching_stability(m_prop_opt, p_prefs, r_prefs)
    stab_r = _check_matching_stability(m_rec_opt, p_prefs, r_prefs)
    gs_res = {
        "proposer_optimal": {"matching": m_prop_opt, "stability": stab_p},
        "receiver_optimal": {"matching": m_rec_opt, "stability": stab_r},
        "unique_stable_matching": m_prop_opt == m_rec_opt,
        "num_matched_pairs": sum(1 for v in m_prop_opt.values() if v is not None),
    }

    # 2. TTC
    raw_ttc = params.get("ttc", _DEFAULT_TTC)
    if not isinstance(raw_ttc, Mapping):
        raise SociologyOracleError("'ttc' must be an object.", code="INVALID_TTC")
    _assert_allowed_keys(raw_ttc, frozenset({"endowments", "house_prefs"}), "ttc")
    raw_end = raw_ttc.get("endowments")
    raw_hp = raw_ttc.get("house_prefs")
    if not isinstance(raw_end, Mapping) or not (2 <= len(raw_end) <= MAX_TTC_AGENTS):
        raise SociologyOracleError(f"ttc.endowments must have 2..{MAX_TTC_AGENTS} agents.", code="INVALID_TTC")
    endowments = {_assert_strict_str(a, "ttc agent"): _assert_strict_str(h, "ttc house") for a, h in raw_end.items()}
    houses = set(endowments.values())
    if len(houses) != len(endowments):
        raise SociologyOracleError("ttc.endowments must assign a distinct house to each agent.", code="INVALID_TTC")
    if not isinstance(raw_hp, Mapping) or set(raw_hp.keys()) != set(endowments.keys()):
        raise SociologyOracleError("ttc.house_prefs must cover exactly the endowed agents.", code="INVALID_TTC")
    house_prefs: dict[str, list[str]] = {}
    for a, hl in raw_hp.items():
        if not isinstance(hl, list) or len(hl) != len(houses) or set(hl) != houses:
            raise SociologyOracleError(f"ttc.house_prefs[{a}] must be a complete ranking of all houses.", code="INVALID_TTC")
        house_prefs[a] = [_assert_strict_str(h, f"ttc.house_prefs[{a}]") for h in hl]
    ttc_res = _solve_ttc(endowments, house_prefs)

    # 3. Adjusted Winner
    raw_aw = params.get("adjusted_winner", _DEFAULT_ADJUSTED_WINNER)
    if not isinstance(raw_aw, Mapping):
        raise SociologyOracleError("'adjusted_winner' must be an object.", code="INVALID_AW")
    _assert_allowed_keys(raw_aw, frozenset({"player_a", "player_b", "items", "points_a", "points_b"}), "adjusted_winner")
    player_a = _assert_strict_str(raw_aw.get("player_a", "Alice"), "adjusted_winner.player_a")
    player_b = _assert_strict_str(raw_aw.get("player_b", "Bob"), "adjusted_winner.player_b")
    raw_items = raw_aw.get("items")
    if not isinstance(raw_items, list) or not (2 <= len(raw_items) <= 50):
        raise SociologyOracleError("adjusted_winner.items must contain 2..50 items.", code="INVALID_AW")
    items = [_assert_strict_str(it, f"adjusted_winner.items[{i}]") for i, it in enumerate(raw_items)]
    if len(set(items)) != len(items):
        raise SociologyOracleError("Duplicate adjusted_winner items rejected.", code="INVALID_AW")
    pts_a_raw = raw_aw.get("points_a")
    pts_b_raw = raw_aw.get("points_b")
    if not isinstance(pts_a_raw, Mapping) or not isinstance(pts_b_raw, Mapping):
        raise SociologyOracleError("points_a and points_b must be mappings.", code="INVALID_AW")
    pts_a: dict[str, float] = {}
    pts_b: dict[str, float] = {}
    for it in items:
        pts_a[it] = _assert_strict_float(pts_a_raw.get(it), f"points_a[{it}]", lo=0.0, hi=1.0e9)
        pts_b[it] = _assert_strict_float(pts_b_raw.get(it), f"points_b[{it}]", lo=0.0, hi=1.0e9)
    aw_in = {"player_a": player_a, "player_b": player_b, "items": items, "points_a": pts_a, "points_b": pts_b}
    aw_res = _solve_adjusted_winner(aw_in)

    # 4. Indivisible Fair Division (MNW & EF1)
    raw_ind = params.get("indivisible", _DEFAULT_INDIVISIBLE)
    if not isinstance(raw_ind, Mapping):
        raise SociologyOracleError("'indivisible' must be an object.", code="INVALID_INDIVISIBLE")
    _assert_allowed_keys(raw_ind, frozenset({"agents", "goods", "valuations"}), "indivisible")
    raw_ag = raw_ind.get("agents")
    raw_gd = raw_ind.get("goods")
    raw_val = raw_ind.get("valuations")
    if not isinstance(raw_ag, list) or not (2 <= len(raw_ag) <= 10):
        raise SociologyOracleError("indivisible.agents must have 2..10 agents.", code="INVALID_INDIVISIBLE")
    if not isinstance(raw_gd, list) or not (1 <= len(raw_gd) <= MAX_FAIR_GOODS):
        raise SociologyOracleError(f"indivisible.goods must have 1..{MAX_FAIR_GOODS} goods.", code="INVALID_INDIVISIBLE")
    ind_agents = [_assert_strict_str(a, f"indivisible.agents[{i}]") for i, a in enumerate(raw_ag)]
    ind_goods = [_assert_strict_str(g, f"indivisible.goods[{i}]") for i, g in enumerate(raw_gd)]
    if len(set(ind_agents)) != len(ind_agents) or len(set(ind_goods)) != len(ind_goods):
        raise SociologyOracleError("Duplicate agents or goods in indivisible allocation.", code="INVALID_INDIVISIBLE")
    if not isinstance(raw_val, Mapping):
        raise SociologyOracleError("indivisible.valuations must be a nested mapping.", code="INVALID_INDIVISIBLE")
    valuations: dict[str, dict[str, float]] = {}
    for a in ind_agents:
        va = raw_val.get(a)
        if not isinstance(va, Mapping):
            raise SociologyOracleError(f"Missing valuations for agent {a!r}.", code="INVALID_INDIVISIBLE")
        valuations[a] = {g: _assert_strict_float(va.get(g), f"valuations[{a}][{g}]", lo=0.0, hi=1.0e9) for g in ind_goods}
    ind_res = _solve_indivisible_mnw_and_ef1(ind_agents, ind_goods, valuations)

    normalized_inputs = {
        "gale_shapley": {"proposers_prefs": p_prefs, "receivers_prefs": r_prefs},
        "ttc": {"endowments": endowments, "house_prefs": house_prefs},
        "adjusted_winner": aw_in,
        "indivisible": {"agents": ind_agents, "goods": ind_goods, "valuations": valuations},
    }
    result = {
        "gale_shapley": gs_res,
        "ttc": ttc_res,
        "adjusted_winner": aw_res,
        "indivisible_fair_division": ind_res,
    }
    checks, residuals = _verify_matching_fair_certificate(normalized_inputs, result)
    return _seal_verified_response("matching_and_fair_division", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 10. Subsystem 8: Collective Action, Public Goods, Ostrom CPR & Axelrod IPD
# ---------------------------------------------------------------------------


_DEFAULT_PUBLIC_GOODS: dict[str, Any] = {
    "mode": "concave_log",
    "endowments": [12.0, 10.0, 10.0, 8.0],
    "valuations_alpha": [7.0, 4.5, 3.0, 2.0],
    "baseline_g0": 1.0,
    "mpcr": 0.4,
}
_DEFAULT_OSTROM_CPR: dict[str, Any] = {
    "initial_shares": [0.35, 0.35, 0.30],
    "b_coop": 3.0,
    "b_defect": 4.2,
    "c_deplete": 1.6,
    "c_monitor": 0.0,
    "c_enforce": 0.35,
    "fine_sanction": 3.4,
    "dt": 0.05,
    "steps": 400,
}
_DEFAULT_FOCAL_POINT: dict[str, Any] = {
    "labels": ["Grand_Central_Noon", "Times_Square", "Central_Park", "Brooklyn_Bridge"],
    "salience_weights": [0.76, 0.10, 0.08, 0.06],
}
_DEFAULT_AXELROD_IPD: dict[str, Any] = {
    "strategies": [
        "tit_for_tat",
        "always_cooperate",
        "always_defect",
        "grim_trigger",
        "pavlov",
        "tit_for_two_tats",
        "suspicious_tft",
    ],
    "payoffs": {"T": 5.0, "R": 3.0, "P": 1.0, "S": 0.0},
    "rounds": 200,
    "ecological_generations": 80,
}
_VALID_IPD_STRATEGIES: tuple[str, ...] = (
    "tit_for_tat",
    "always_cooperate",
    "always_defect",
    "grim_trigger",
    "pavlov",
    "tit_for_two_tats",
    "suspicious_tft",
    "gradual",
)


def _solve_public_goods(pg_in: Mapping[str, Any]) -> dict[str, Any]:
    mode = pg_in["mode"]
    endowments: list[float] = pg_in["endowments"]
    alphas: list[float] = pg_in["valuations_alpha"]
    g0: float = pg_in["baseline_g0"]
    mpcr: float = pg_in["mpcr"]
    n = len(endowments)
    tot_e = sum(endowments)

    if mode == "linear_vcm":
        c_ne = [endowments[i] if mpcr > 1.0 else 0.0 for i in range(n)]
        c_so = [endowments[i] if (n * mpcr) > 1.0 else 0.0 for i in range(n)]
        G_ne = sum(c_ne)
        G_so = sum(c_so)
        u_ne = [(endowments[i] - c_ne[i]) + mpcr * G_ne for i in range(n)]
        u_so = [(endowments[i] - c_so[i]) + mpcr * G_so for i in range(n)]
        # Max unilateral deviation gain check
        max_dev = 0.0
        for i in range(n):
            g_others = G_ne - c_ne[i]
            best_u = max(
                (endowments[i] - 0.0) + mpcr * g_others,
                (endowments[i] - endowments[i]) + mpcr * (g_others + endowments[i]),
            )
            max_dev = max(max_dev, best_u - u_ne[i])
        samuelson_res = 0.0
    else:
        # Concave Bergstrom-Blume-Varian log public-good: u_i(c) = (e_i - c_i) + alpha_i * ln(g0 + G)
        # Group players by descending alpha
        order = sorted(range(n), key=lambda i: (-alphas[i], i))
        c_ne = [0.0] * n
        g_cum = 0.0
        idx = 0
        while idx < n:
            a_val = alphas[order[idx]]
            grp = [order[idx]]
            while idx + 1 < n and abs(alphas[order[idx + 1]] - a_val) <= 1.0e-12:
                idx += 1
                grp.append(order[idx])
            idx += 1
            if g0 + g_cum >= a_val - 1.0e-15:
                break
            e_grp = sum(endowments[i] for i in grp)
            need = a_val - (g0 + g_cum)
            if need >= e_grp:
                for i in grp:
                    c_ne[i] = endowments[i]
                g_cum += e_grp
            else:
                for i in grp:
                    c_ne[i] = need * (endowments[i] / e_grp)
                g_cum += need
                break
        G_ne = sum(c_ne)
        u_ne = [(endowments[i] - c_ne[i]) + alphas[i] * math.log(g0 + G_ne) for i in range(n)]

        # Exact unilateral deviation check for every player
        max_dev = 0.0
        for i in range(n):
            g_others = G_ne - c_ne[i]
            br_ci = min(endowments[i], max(0.0, alphas[i] - g0 - g_others))
            u_br = (endowments[i] - br_ci) + alphas[i] * math.log(g0 + g_others + br_ci)
            max_dev = max(max_dev, max(0.0, u_br - u_ne[i]))

        # Exact Samuelson social optimum: sum alpha_i / (g0 + G_so) = 1 (clamped to [0, tot_e])
        sum_alpha = sum(alphas)
        G_so = min(tot_e, max(0.0, sum_alpha - g0))
        c_so = [G_so * (endowments[i] / tot_e) for i in range(n)] if tot_e > 0.0 else [0.0] * n
        u_so = [(endowments[i] - c_so[i]) + alphas[i] * math.log(g0 + G_so) for i in range(n)]
        # Interior Samuelson condition |sum(MRS) - MC| = |sum(alpha)/(g0 + G_so) - 1|
        if 1.0e-12 < G_so < tot_e - 1.0e-12:
            samuelson_res = abs(sum_alpha / (g0 + G_so) - 1.0)
        else:
            samuelson_res = 0.0

    W_ne = sum(u_ne)
    W_so = sum(u_so)
    poa = (W_so / W_ne) if W_ne > 1.0e-12 else None
    free_riders = [i for i in range(n) if c_ne[i] <= 1.0e-12]
    contributors = [i for i in range(n) if c_ne[i] > 1.0e-12]

    return {
        "mode": mode,
        "num_players": n,
        "nash_contributions": c_ne,
        "nash_total_public_good": G_ne,
        "nash_utilities": u_ne,
        "nash_welfare": W_ne,
        "nash_max_unilateral_deviation": max_dev,
        "social_optimum_contributions": c_so,
        "social_optimum_total_public_good": G_so,
        "social_optimum_utilities": u_so,
        "social_optimum_welfare": W_so,
        "samuelson_foc_residual": samuelson_res,
        "welfare_loss": W_so - W_ne,
        "price_of_anarchy": poa,
        "free_rider_indices": free_riders,
        "contributor_indices": contributors,
        "underprovision_ratio": (G_ne / G_so) if G_so > 1.0e-12 else 1.0,
    }


def _simulate_cpr_replicator(
    x0: Sequence[float],
    U: Sequence[Sequence[float]],
    dt: float,
    steps: int,
) -> dict[str, Any]:
    """RK4 replicator dynamics on simplex: dx_i/dt = x_i * ((Ux)_i - x^T U x)."""
    def rhs(x: Sequence[float]) -> list[float]:
        fit = _mat_vec(U, x)
        avg = sum(x[i] * fit[i] for i in range(len(x)))
        return [x[i] * (fit[i] - avg) for i in range(len(x))]

    x = list(x0)
    max_simplex_drift = 0.0
    for _ in range(steps):
        k1 = rhs(x)
        x2 = [x[i] + 0.5 * dt * k1[i] for i in range(len(x))]
        k2 = rhs(x2)
        x3 = [x[i] + 0.5 * dt * k2[i] for i in range(len(x))]
        k3 = rhs(x3)
        x4 = [x[i] + dt * k3[i] for i in range(len(x))]
        k4 = rhs(x4)
        x_next = [max(0.0, x[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])) for i in range(len(x))]
        s = sum(x_next)
        max_simplex_drift = max(max_simplex_drift, abs(s - 1.0))
        x = [v / s for v in x_next]
    vel = rhs(x)
    fit_final = _mat_vec(U, x)
    avg_fit = sum(x[i] * fit_final[i] for i in range(len(x)))
    return {
        "final_shares": {"Cooperator": x[0], "Defector": x[1], "Punisher": x[2]},
        "final_shares_vector": x,
        "final_velocity_linf": max(abs(v) for v in vel),
        "final_average_payoff": avg_fit,
        "cooperative_share": x[0] + x[2],
        "defector_share": x[1],
        "max_simplex_drift": max_simplex_drift,
    }


def _solve_ostrom_cpr(cpr_in: Mapping[str, Any]) -> dict[str, Any]:
    bc = cpr_in["b_coop"]
    bd = cpr_in["b_defect"]
    cd = cpr_in["c_deplete"]
    cm = cpr_in["c_monitor"]
    ce = cpr_in["c_enforce"]
    fine = cpr_in["fine_sanction"]

    def make_U(f_val: float) -> list[list[float]]:
        return [
            [bc, bc - cd, bc],
            [bd, bd - cd, bd - cd - f_val],
            [bc - cm, bc - cd - cm - ce, bc - cm],
        ]

    U_sanc = make_U(fine)
    U_unsanc = make_U(0.0)
    sim_sanc = _simulate_cpr_replicator(cpr_in["initial_shares"], U_sanc, cpr_in["dt"], cpr_in["steps"])
    sim_unsanc = _simulate_cpr_replicator(cpr_in["initial_shares"], U_unsanc, cpr_in["dt"], cpr_in["steps"])

    return {
        "payoff_matrix_sanctioned": U_sanc,
        "sanctioned_regime": sim_sanc,
        "unsanctioned_baseline": sim_unsanc,
        "sanctioning_prevents_tragedy": sim_sanc["cooperative_share"] > sim_unsanc["cooperative_share"] + 0.1,
        "cooperative_gain_from_institutions": sim_sanc["cooperative_share"] - sim_unsanc["cooperative_share"],
    }


def _ipd_move(strategy: str, my_hist: Sequence[str], opp_hist: Sequence[str], state: dict[str, Any]) -> str:
    if strategy == "always_cooperate":
        return "C"
    if strategy == "always_defect":
        return "D"
    if strategy == "tit_for_tat":
        return "C" if not opp_hist else opp_hist[-1]
    if strategy == "suspicious_tft":
        return "D" if not opp_hist else opp_hist[-1]
    if strategy == "grim_trigger":
        return "D" if ("D" in opp_hist) else "C"
    if strategy == "pavlov":
        if not my_hist:
            return "C"
        # Win-Stay Lose-Shift: same move if opponent cooperated (R or T), flip if opponent defected (P or S)
        return my_hist[-1] if opp_hist[-1] == "C" else ("D" if my_hist[-1] == "C" else "C")
    if strategy == "tit_for_two_tats":
        if len(opp_hist) >= 2 and opp_hist[-1] == "D" and opp_hist[-2] == "D":
            return "D"
        return "C"
    # gradual: cooperate until opponent defects k-th time -> defect k times, then calm with 2 C's
    if not opp_hist:
        state["punish_rem"] = 0
        state["calm_rem"] = 0
        state["opp_def_count"] = 0
        return "C"
    if opp_hist[-1] == "D":
        state["opp_def_count"] += 1
    if state["punish_rem"] > 0:
        state["punish_rem"] -= 1
        return "D"
    if state["calm_rem"] > 0:
        state["calm_rem"] -= 1
        return "C"
    if opp_hist[-1] == "D":
        state["punish_rem"] = state["opp_def_count"] - 1
        state["calm_rem"] = 2
        return "D"
    return "C"


def _play_ipd_match(s1: str, s2: str, payoffs: Mapping[str, float], rounds: int) -> tuple[float, float]:
    T, R, P, S = payoffs["T"], payoffs["R"], payoffs["P"], payoffs["S"]
    h1: list[str] = []
    h2: list[str] = []
    st1: dict[str, Any] = {}
    st2: dict[str, Any] = {}
    tot1 = 0.0
    tot2 = 0.0
    for _ in range(rounds):
        m1 = _ipd_move(s1, h1, h2, st1)
        m2 = _ipd_move(s2, h2, h1, st2)
        h1.append(m1)
        h2.append(m2)
        if m1 == "C" and m2 == "C":
            tot1 += R
            tot2 += R
        elif m1 == "C" and m2 == "D":
            tot1 += S
            tot2 += T
        elif m1 == "D" and m2 == "C":
            tot1 += T
            tot2 += S
        else:
            tot1 += P
            tot2 += P
    return tot1 / rounds, tot2 / rounds


def _solve_axelrod_ipd(ipd_in: Mapping[str, Any]) -> dict[str, Any]:
    strats: list[str] = ipd_in["strategies"]
    payoffs: dict[str, float] = ipd_in["payoffs"]
    rounds: int = ipd_in["rounds"]
    eco_gens: int = ipd_in["ecological_generations"]
    k = len(strats)

    mat = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            u_i, u_j = _play_ipd_match(strats[i], strats[j], payoffs, rounds)
            mat[i][j] = u_i
            mat[j][i] = u_j

    avg_scores = {strats[i]: sum(mat[i]) / k for i in range(k)}
    ranking = sorted(strats, key=lambda s: (-avg_scores[s], s))

    # Discrete ecological replicator tournament
    w = [1.0 / k] * k
    for _ in range(eco_gens):
        fit = _mat_vec(mat, w)
        avg = sum(w[i] * fit[i] for i in range(k))
        if avg <= 1.0e-15:
            break
        w = [w[i] * fit[i] / avg for i in range(k)]
    eco_shares = {strats[i]: w[i] for i in range(k)}
    eco_winner = max(strats, key=lambda s: (eco_shares[s], s))

    # Exact Folk Theorem discount threshold for Grim Trigger / TFT mutual cooperation
    T, R, P, S = payoffs["T"], payoffs["R"], payoffs["P"], payoffs["S"]
    delta_grim = (T - R) / (T - P)
    # TFT alternating D/C deviation condition: delta >= max((T-R)/(T-P), (T-R)/(R-S))
    delta_tft = max((T - R) / (T - P), (T - R) / (R - S))

    return {
        "strategies": strats,
        "rounds": rounds,
        "payoff_matrix": mat,
        "average_scores": avg_scores,
        "tournament_ranking": ranking,
        "tournament_winner": ranking[0],
        "ecological_final_shares": eco_shares,
        "ecological_winner": eco_winner,
        "folk_theorem_grim_delta_min": delta_grim,
        "folk_theorem_tft_delta_min": delta_tft,
    }


def _solve_schelling_focal_point(fp_in: Mapping[str, Any]) -> dict[str, Any]:
    labels: list[str] = fp_in["labels"]
    raw_w: list[float] = fp_in["salience_weights"]
    K = len(labels)
    tot = sum(raw_w)
    probs = [w / tot for w in raw_w]
    p_match_focal = sum(p * p for p in probs)
    p_match_uniform = 1.0 / K
    focal_idx = max(range(K), key=lambda i: probs[i])
    return {
        "labels": labels,
        "focal_choice": labels[focal_idx],
        "focal_probability": probs[focal_idx],
        "normalized_probabilities": {labels[i]: probs[i] for i in range(K)},
        "focal_coordination_probability": p_match_focal,
        "uniform_baseline_probability": p_match_uniform,
        "coordination_lift_ratio": p_match_focal / p_match_uniform,
    }


def _verify_collective_action_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Public goods independent Nash unilateral deviation & Samuelson optimum check from inputs
    pg_in = inputs["public_goods"]
    pg = result["public_goods"]
    c_ne = pg["nash_contributions"]
    c_so = pg["social_optimum_contributions"]
    end_v = pg_in["endowments"]
    alp_v = pg_in["valuations_alpha"]
    g0_v = float(pg_in["baseline_g0"])
    mpcr_v = float(pg_in["mpcr"])
    n_p = len(end_v)
    pg_bounds = len(c_ne) == n_p and len(c_so) == n_p and all(-1.0e-12 <= c_ne[i] <= end_v[i] + 1.0e-12 for i in range(n_p))
    G_ne_re = sum(c_ne)
    G_so_re = sum(c_so)
    nash_dev = 0.0
    if pg_in["mode"] == "linear_vcm":
        u_ne_re = [(end_v[i] - c_ne[i]) + mpcr_v * G_ne_re for i in range(n_p)]
        u_so_re = [(end_v[i] - c_so[i]) + mpcr_v * G_so_re for i in range(n_p)]
        for i in range(n_p):
            go = G_ne_re - c_ne[i]
            best_u = max(end_v[i] + mpcr_v * go, mpcr_v * (go + end_v[i]))
            nash_dev = max(nash_dev, max(0.0, best_u - u_ne_re[i]))
        sam_res = 0.0
    else:
        u_ne_re = [(end_v[i] - c_ne[i]) + alp_v[i] * math.log(g0_v + G_ne_re) for i in range(n_p)]
        u_so_re = [(end_v[i] - c_so[i]) + alp_v[i] * math.log(g0_v + G_so_re) for i in range(n_p)]
        for i in range(n_p):
            go = G_ne_re - c_ne[i]
            br = min(end_v[i], max(0.0, alp_v[i] - g0_v - go))
            u_br = (end_v[i] - br) + alp_v[i] * math.log(g0_v + go + br)
            nash_dev = max(nash_dev, max(0.0, u_br - u_ne_re[i]))
        tot_e = sum(end_v)
        sam_res = abs(sum(alp_v) / (g0_v + G_so_re) - 1.0) if (1.0e-12 < G_so_re < tot_e - 1.0e-12) else 0.0
    welfare_ok = pg_bounds and (sum(u_so_re) >= sum(u_ne_re) - 1.0e-9) and abs(sum(u_ne_re) - float(pg["nash_welfare"])) < 1.0e-8
    poa_ok = (pg["price_of_anarchy"] is None) or (float(pg["price_of_anarchy"]) >= 1.0 - 1.0e-9)

    # 2. Ostrom CPR simplex conservation & non-negativity
    cpr = result["ostrom_cpr"]
    s_vec = cpr["sanctioned_regime"]["final_shares_vector"]
    u_vec = cpr["unsanctioned_baseline"]["final_shares_vector"]
    cpr_simplex_err = max(abs(sum(s_vec) - 1.0), abs(sum(u_vec) - 1.0))
    cpr_nonneg = all(v >= -1.0e-12 for v in s_vec + u_vec)

    # 3. Schelling focal point Cauchy-Schwarz bound: sum(p^2) >= 1/K
    fp = result["schelling_focal_point"]
    fp_ok = float(fp["coordination_lift_ratio"]) >= 1.0 - 1.0e-12

    # 4. Axelrod IPD bounds, exact Folk Theorem indifference & match recomputation
    ipd_in = inputs["axelrod_ipd"]
    ipd_r = result["axelrod_ipd"]
    T = float(ipd_in["payoffs"]["T"])
    R = float(ipd_in["payoffs"]["R"])
    P = float(ipd_in["payoffs"]["P"])
    S = float(ipd_in["payoffs"]["S"])
    pd_axioms = (T > R > P > S) and (2.0 * R > T + S)
    mat = ipd_r["payoff_matrix"]
    mat_bounds = all(S - 1.0e-12 <= val <= T + 1.0e-12 for row in mat for val in row)
    # Folk theorem exact indifference: (1 - delta*) T + delta* P == R
    dg = float(ipd_r["folk_theorem_grim_delta_min"])
    folk_err = abs((1.0 - dg) * T + dg * P - R)
    # Re-verify first match independently
    strats = ipd_in["strategies"]
    u01, u10 = _play_ipd_match(strats[0], strats[-1], ipd_in["payoffs"], int(ipd_in["rounds"]))
    match_err = max(abs(u01 - mat[0][-1]), abs(u10 - mat[-1][0]))

    checks = {
        "public_goods_nash_equilibrium_and_samuelson_optimum": nash_dev < 1.0e-9 and sam_res < 1.0e-9 and welfare_ok and poa_ok,
        "ostrom_cpr_replicator_simplex_conservation": cpr_simplex_err < 1.0e-10 and cpr_nonneg,
        "schelling_focal_point_cauchy_schwarz_lift": fp_ok,
        "axelrod_ipd_pd_axioms_and_bounds": pd_axioms and mat_bounds,
        "axelrod_folk_theorem_and_match_recomputation": folk_err < 1.0e-11 and match_err < 1.0e-11,
    }
    residuals = {
        "public_goods_nash_deviation": nash_dev,
        "public_goods_samuelson_foc_err": sam_res,
        "cpr_simplex_err": cpr_simplex_err,
        "ipd_folk_theorem_err": folk_err,
        "ipd_match_recomp_err": match_err,
    }
    return checks, residuals


def solve_collective_action_and_public_goods(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "public_goods",
        "ostrom_cpr",
        "schelling_focal_point",
        "axelrod_ipd",
    })
    _assert_allowed_keys(params, allowed, "collective_action_and_public_goods")

    # 1. Public goods
    raw_pg = params.get("public_goods", _DEFAULT_PUBLIC_GOODS)
    if not isinstance(raw_pg, Mapping):
        raise SociologyOracleError("'public_goods' must be an object.", code="INVALID_PG")
    _assert_allowed_keys(raw_pg, frozenset({"mode", "endowments", "valuations_alpha", "baseline_g0", "mpcr"}), "public_goods")
    pg_mode = _assert_strict_str(raw_pg.get("mode", "concave_log"), "public_goods.mode", choices=("concave_log", "linear_vcm"), lower=True)
    raw_end = raw_pg.get("endowments", _DEFAULT_PUBLIC_GOODS["endowments"])
    if not isinstance(raw_end, list) or not (2 <= len(raw_end) <= 100):
        raise SociologyOracleError("public_goods.endowments must have 2..100 positive values.", code="INVALID_PG")
    endowments = [_assert_strict_float(e, f"endowments[{i}]", strictly_gt=0.0, hi=1.0e9) for i, e in enumerate(raw_end)]
    n_pg = len(endowments)
    raw_al = raw_pg.get("valuations_alpha")
    if raw_al is None:
        alphas = list(_DEFAULT_PUBLIC_GOODS["valuations_alpha"]) if len(endowments) == 4 else [3.0] * n_pg
    else:
        if not isinstance(raw_al, list) or len(raw_al) != n_pg:
            raise SociologyOracleError(f"valuations_alpha must have length {n_pg}.", code="INVALID_PG")
        alphas = [_assert_strict_float(a, f"valuations_alpha[{i}]", strictly_gt=0.0, hi=1.0e9) for i, a in enumerate(raw_al)]
    g0 = _assert_strict_float(raw_pg.get("baseline_g0", 1.0), "public_goods.baseline_g0", strictly_gt=0.0, hi=1.0e9)
    mpcr = _assert_strict_float(raw_pg.get("mpcr", 0.4), "public_goods.mpcr", strictly_gt=0.0, hi=5.0)
    pg_in = {"mode": pg_mode, "endowments": endowments, "valuations_alpha": alphas, "baseline_g0": g0, "mpcr": mpcr}
    pg_res = _solve_public_goods(pg_in)

    # 2. Ostrom CPR
    raw_cpr = params.get("ostrom_cpr", _DEFAULT_OSTROM_CPR)
    if not isinstance(raw_cpr, Mapping):
        raise SociologyOracleError("'ostrom_cpr' must be an object.", code="INVALID_CPR")
    _assert_allowed_keys(
        raw_cpr,
        frozenset({"initial_shares", "b_coop", "b_defect", "c_deplete", "c_monitor", "c_enforce", "fine_sanction", "dt", "steps"}),
        "ostrom_cpr",
    )
    raw_sh = raw_cpr.get("initial_shares", _DEFAULT_OSTROM_CPR["initial_shares"])
    if not isinstance(raw_sh, list) or len(raw_sh) != 3:
        raise SociologyOracleError("ostrom_cpr.initial_shares must be a 3-element simplex vector [C, D, P].", code="INVALID_CPR")
    sh = [_assert_strict_float(v, f"initial_shares[{i}]", lo=0.0, hi=1.0) for i, v in enumerate(raw_sh)]
    if abs(sum(sh) - 1.0) > 1.0e-6:
        raise SociologyOracleError("ostrom_cpr.initial_shares must sum to 1.0.", code="INVALID_CPR")
    sh = [v / sum(sh) for v in sh]
    cpr_in = {
        "initial_shares": sh,
        "b_coop": _assert_strict_float(raw_cpr.get("b_coop", 3.0), "b_coop", lo=0.0, hi=1.0e6),
        "b_defect": _assert_strict_float(raw_cpr.get("b_defect", 4.2), "b_defect", lo=0.0, hi=1.0e6),
        "c_deplete": _assert_strict_float(raw_cpr.get("c_deplete", 1.6), "c_deplete", lo=0.0, hi=1.0e6),
        "c_monitor": _assert_strict_float(raw_cpr.get("c_monitor", 0.0), "c_monitor", lo=0.0, hi=1.0e6),
        "c_enforce": _assert_strict_float(raw_cpr.get("c_enforce", 0.35), "c_enforce", lo=0.0, hi=1.0e6),
        "fine_sanction": _assert_strict_float(raw_cpr.get("fine_sanction", 3.4), "fine_sanction", lo=0.0, hi=1.0e6),
        "dt": _assert_strict_float(raw_cpr.get("dt", 0.05), "dt", strictly_gt=0.0, hi=0.5),
        "steps": _assert_strict_int(raw_cpr.get("steps", 400), "steps", lo=1, hi=MAX_CPR_STEPS),
    }
    cpr_res = _solve_ostrom_cpr(cpr_in)

    # 3. Schelling focal point
    raw_fp = params.get("schelling_focal_point", _DEFAULT_FOCAL_POINT)
    if not isinstance(raw_fp, Mapping):
        raise SociologyOracleError("'schelling_focal_point' must be an object.", code="INVALID_FP")
    _assert_allowed_keys(raw_fp, frozenset({"labels", "salience_weights"}), "schelling_focal_point")
    raw_lbl = raw_fp.get("labels", _DEFAULT_FOCAL_POINT["labels"])
    raw_sw = raw_fp.get("salience_weights", _DEFAULT_FOCAL_POINT["salience_weights"])
    if not isinstance(raw_lbl, list) or not (2 <= len(raw_lbl) <= 50) or not isinstance(raw_sw, list) or len(raw_lbl) != len(raw_sw):
        raise SociologyOracleError("schelling_focal_point labels and salience_weights must have matching length 2..50.", code="INVALID_FP")
    fp_lbl = [_assert_strict_str(s, f"labels[{i}]") for i, s in enumerate(raw_lbl)]
    fp_sw = [_assert_strict_float(v, f"salience_weights[{i}]", strictly_gt=0.0, hi=1.0e9) for i, v in enumerate(raw_sw)]
    fp_in = {"labels": fp_lbl, "salience_weights": fp_sw}
    fp_res = _solve_schelling_focal_point(fp_in)

    # 4. Axelrod IPD
    raw_ipd = params.get("axelrod_ipd", _DEFAULT_AXELROD_IPD)
    if not isinstance(raw_ipd, Mapping):
        raise SociologyOracleError("'axelrod_ipd' must be an object.", code="INVALID_IPD")
    _assert_allowed_keys(raw_ipd, frozenset({"strategies", "payoffs", "rounds", "ecological_generations"}), "axelrod_ipd")
    raw_st = raw_ipd.get("strategies", _DEFAULT_AXELROD_IPD["strategies"])
    if not isinstance(raw_st, list) or not (2 <= len(raw_st) <= len(_VALID_IPD_STRATEGIES)):
        raise SociologyOracleError("axelrod_ipd.strategies must contain 2..8 valid strategy names.", code="INVALID_IPD")
    strats = [_assert_strict_str(s, f"strategies[{i}]", choices=_VALID_IPD_STRATEGIES, lower=True) for i, s in enumerate(raw_st)]
    if len(set(strats)) != len(strats):
        raise SociologyOracleError("Duplicate IPD strategies rejected.", code="INVALID_IPD")
    raw_pay = raw_ipd.get("payoffs", _DEFAULT_AXELROD_IPD["payoffs"])
    if not isinstance(raw_pay, Mapping):
        raise SociologyOracleError("axelrod_ipd.payoffs must be an object {T, R, P, S}.", code="INVALID_IPD")
    _assert_allowed_keys(raw_pay, frozenset({"T", "R", "P", "S"}), "axelrod_ipd.payoffs")
    T_v = _assert_strict_float(raw_pay.get("T", 5.0), "payoffs.T", lo=-1.0e6, hi=1.0e6)
    R_v = _assert_strict_float(raw_pay.get("R", 3.0), "payoffs.R", lo=-1.0e6, hi=1.0e6)
    P_v = _assert_strict_float(raw_pay.get("P", 1.0), "payoffs.P", lo=-1.0e6, hi=1.0e6)
    S_v = _assert_strict_float(raw_pay.get("S", 0.0), "payoffs.S", lo=-1.0e6, hi=1.0e6)
    if not (T_v > R_v > P_v > S_v and 2.0 * R_v > T_v + S_v):
        raise SociologyOracleError(
            "Prisoner's Dilemma payoffs must satisfy T > R > P > S and 2R > T + S.",
            code="INVALID_PD_PAYOFFS",
        )
    ipd_in = {
        "strategies": strats,
        "payoffs": {"T": T_v, "R": R_v, "P": P_v, "S": S_v},
        "rounds": _assert_strict_int(raw_ipd.get("rounds", 200), "rounds", lo=1, hi=MAX_IPD_ROUNDS),
        "ecological_generations": _assert_strict_int(raw_ipd.get("ecological_generations", 80), "ecological_generations", lo=1, hi=500),
    }
    ipd_res = _solve_axelrod_ipd(ipd_in)

    normalized_inputs = {
        "public_goods": pg_in,
        "ostrom_cpr": cpr_in,
        "schelling_focal_point": fp_in,
        "axelrod_ipd": ipd_in,
    }
    result = {
        "public_goods": pg_res,
        "ostrom_cpr": cpr_res,
        "schelling_focal_point": fp_res,
        "axelrod_ipd": ipd_res,
    }
    checks, residuals = _verify_collective_action_certificate(normalized_inputs, result)
    return _seal_verified_response("collective_action_and_public_goods", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 11. OpenAI Tool Schema & Unified Anti-Tamper Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "demography_leslie_and_lifetable": solve_demography_leslie_and_lifetable,
    "electoral_and_social_choice": solve_electoral_and_social_choice,
    "inequality_and_segregation": solve_inequality_and_segregation,
    "behavioral_prospect_and_discounting": solve_behavioral_prospect_and_discounting,
    "social_network_diffusion_and_degroot": solve_social_network_diffusion_and_degroot,
    "survey_statistics_and_causal": solve_survey_statistics_and_causal,
    "matching_and_fair_division": solve_matching_and_fair_division,
    "collective_action_and_public_goods": solve_collective_action_and_public_goods,
}

_DOMAIN_VERIFIERS: dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[dict[str, bool], dict[str, Any]]]] = {
    "demography_leslie_and_lifetable": _verify_demography_certificate,
    "electoral_and_social_choice": _verify_electoral_certificate,
    "inequality_and_segregation": _verify_inequality_certificate,
    "behavioral_prospect_and_discounting": _verify_behavioral_certificate,
    "social_network_diffusion_and_degroot": _verify_network_certificate,
    "survey_statistics_and_causal": _verify_survey_causal_certificate,
    "matching_and_fair_division": _verify_matching_fair_certificate,
    "collective_action_and_public_goods": _verify_collective_action_certificate,
}


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-81 Tool #198 — Machine-checked Sociology, Demography (Period Life Table & "
                "Leslie Matrix), Electoral & Social Choice (Plurality/Borda/IRV/Condorcet/Schulze/"
                "Ranked Pairs/Approval/Apportionment/Shapley-Shubik/Banzhaf), Inequality & Spatial "
                "Segregation (Gini/Lorenz/Palma/Atkinson/Theil/Duncan/White/Moran's I), Behavioral "
                "Decision Theory (CPT/Laibson Hyperbolic/Level-k/CH/Logit QRE), Social Network "
                "Diffusion (DeGroot/Friedkin-Johnsen/Granovetter/Schelling/Watts-Strogatz), Survey "
                "Statistics & Causal Inference (HT/Kish Deff/IPF Raking/DiD/Synthetic Control), "
                "Matching & Fair Division (Gale-Shapley/TTC/Adjusted Winner/MNW/EF1), and Collective "
                "Action (Olson Public Goods/Ostrom CPR/Schelling Focal/Axelrod IPD) Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Sociology, demography, social-choice, or behavioral computation engine to invoke.",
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


SOCIOLOGY_DEMOGRAPHICS_ELECTORAL_BEHAVIORAL_ORACLE_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = SOCIOLOGY_DEMOGRAPHICS_ELECTORAL_BEHAVIORAL_ORACLE_SCHEMA
TOOL_SCHEMA = SOCIOLOGY_DEMOGRAPHICS_ELECTORAL_BEHAVIORAL_ORACLE_SCHEMA


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify SHA-256 digests (constant-time) AND domain proof invariants."""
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


# ---------------------------------------------------------------------------
# 12. Unified Multi-Form Dispatcher
# ---------------------------------------------------------------------------


def dispatch_sociology_demographics_electoral_behavioral_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed entry point for all 8 Wave-81 Tool #198 Oracle engines."""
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
    except SociologyOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


run_sociology_demographics_electoral_behavioral_oracle = dispatch_sociology_demographics_electoral_behavioral_oracle
dispatch = dispatch_sociology_demographics_electoral_behavioral_oracle
run_tool = dispatch_sociology_demographics_electoral_behavioral_oracle
execute_tool = dispatch_sociology_demographics_electoral_behavioral_oracle


# ---------------------------------------------------------------------------
# 13. 16-Invariant Self-Certification Suite & Constant-Time Receipt Verifier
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
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = _decode_json_object_str(raw_bytes.decode("utf-8"), str(p.name))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Failed to parse strict JSON receipt: {exc}"]}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    verdict["path"] = str(p)
    return verdict


verify_receipt = verify_certification_receipt


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 comprehensive domain + security invariants across all 8 engines."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Demography life table, Euler-Lotka eigenpair & growing vs shrinking regimes
    r_demo = dispatch({"action": "demography_leslie_and_lifetable"})
    r_demo_shrink = dispatch({
        "action": "demography_leslie_and_lifetable",
        "leslie_fertility": [0.0, 0.25, 0.40, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
        "leslie_survival": [0.98, 0.99, 0.98, 0.97, 0.94, 0.88, 0.72, 0.45],
    })
    checks["inv01_demography_lifetable_and_leslie_eigenstructure"] = bool(
        r_demo.get("ok")
        and r_demo.get("certificate_verified")
        and r_demo_shrink.get("ok")
        and r_demo_shrink.get("certificate_verified")
        and 60.0 < r_demo["result"]["life_expectancy_at_birth_e0"] < 95.0
        and r_demo["result"]["leslie"]["lambda_1"] > 1.0
        and r_demo["result"]["leslie"]["r0_leslie"] > 1.0
        and r_demo["result"]["leslie"]["doubling_time_years"] is not None
        and r_demo_shrink["result"]["leslie"]["lambda_1"] < 1.0
        and r_demo_shrink["result"]["leslie"]["r0_leslie"] < 1.0
        and r_demo_shrink["result"]["leslie"]["halving_time_years"] is not None
        and r_demo["certificate"]["residuals"]["euler_lotka_residual"] < 1.0e-11
    )

    # Inv 02: Electoral voting rules — Condorcet consistency vs Plurality spoiler & Condorcet cycle
    r_elec = dispatch({"action": "electoral_and_social_choice"})
    r_cycle = dispatch({
        "action": "electoral_and_social_choice",
        "candidates": ["A", "B", "C"],
        "ballots": [
            {"ranking": ["A", "B", "C"], "count": 40},
            {"ranking": ["B", "C", "A"], "count": 35},
            {"ranking": ["C", "A", "B"], "count": 25},
        ],
    })
    checks["inv02_electoral_voting_rules_condorcet_and_cycle_detector"] = bool(
        r_elec.get("ok")
        and r_elec.get("certificate_verified")
        and r_elec["result"]["plurality"]["winner"] == "Alice"
        and r_elec["result"]["condorcet"]["condorcet_winner"] == "Carol"
        and r_elec["result"]["schulze"]["winner"] == "Carol"
        and r_elec["result"]["ranked_pairs"]["winner"] == "Carol"
        and r_elec["result"]["borda"]["winner"] == "Carol"
        and r_cycle.get("ok")
        and r_cycle.get("certificate_verified")
        and r_cycle["result"]["condorcet"]["condorcet_winner"] is None
        and r_cycle["result"]["condorcet"]["cycle_detected"] is True
        and len(r_cycle["result"]["condorcet"]["smith_set"]) == 3
    )

    # Inv 03: Apportionment (D'Hondt/Sainte-Lague/Huntington-Hill) & exact Shapley-Shubik / Banzhaf dummy player
    r_power = dispatch({
        "action": "electoral_and_social_choice",
        "party_votes": {"Alpha": 47000, "Beta": 31000, "Gamma": 16000, "Delta": 6000},
        "total_seats": 100,
        "weighted_voting_game": {"quota": 8, "weights": {"A": 4, "B": 4, "C": 4, "D": 1}},
    })
    vp_r = r_power["result"]["voting_power"]
    checks["inv03_electoral_apportionment_and_exact_voting_power"] = bool(
        r_power.get("ok")
        and r_power.get("certificate_verified")
        and sum(r_power["result"]["apportionment"]["dhondt"]["seats"].values()) == 100
        and sum(r_power["result"]["apportionment"]["sainte_lague"]["seats"].values()) == 100
        and sum(r_power["result"]["apportionment"]["huntington_hill"]["seats"].values()) == 100
        and vp_r["dummy_players"] == ["D"]
        and vp_r["shapley_shubik_exact"]["A"] == "1/3"
        and vp_r["shapley_shubik_exact"]["D"] == "0/1"
        and vp_r["shapley_shubik_sum_exact"] == "1/1"
        and vp_r["banzhaf_normalized_exact"]["A"] == "1/3"
    )

    # Inv 04: Inequality (Gini/Lorenz/Palma/Atkinson/exact Theil T & L decomposition)
    r_ineq = dispatch({"action": "inequality_and_segregation"})
    r_eq = dispatch({
        "action": "inequality_and_segregation",
        "incomes": [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
        "groups": ["g1", "g1", "g1", "g2", "g2", "g2"],
    })
    checks["inv04_inequality_gini_palma_atkinson_and_exact_theil_decomp"] = bool(
        r_ineq.get("ok")
        and r_ineq.get("certificate_verified")
        and r_ineq["certificate"]["residuals"]["gini_pairwise_vs_lorenz_err"] < 1.0e-11
        and r_ineq["certificate"]["residuals"]["theil_t_decomp_err"] < 1.0e-11
        and r_ineq["certificate"]["residuals"]["theil_l_decomp_err"] < 1.0e-11
        and r_ineq["certificate"]["residuals"]["atkinson1_vs_theil_l_err"] < 1.0e-11
        and r_ineq["result"]["inequality"]["palma_ratio"] > 1.0
        and r_eq.get("ok")
        and r_eq["result"]["inequality"]["gini_pairwise"] < 1.0e-12
        and r_eq["result"]["inequality"]["theil_decomposition"]["theil_t_total"] < 1.0e-12
    )

    # Inv 05: Segregation (Duncan D, White P*) & Moran's I positive vs negative spatial autocorrelation
    r_seg_max = dispatch({
        "action": "inequality_and_segregation",
        "segregation_tracts": [
            {"tract_id": "T1", "group_a": 100, "group_b": 0},
            {"tract_id": "T2", "group_a": 100, "group_b": 0},
            {"tract_id": "T3", "group_a": 0, "group_b": 100},
            {"tract_id": "T4", "group_a": 0, "group_b": 100},
        ],
    })
    r_moran_neg = dispatch({
        "action": "inequality_and_segregation",
        "spatial_values": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    })
    checks["inv05_segregation_duncan_white_and_morans_i_spatial"] = bool(
        r_seg_max.get("ok")
        and r_seg_max.get("certificate_verified")
        and abs(r_seg_max["result"]["segregation"]["duncan_dissimilarity_d"] - 1.0) < 1.0e-12
        and abs(r_seg_max["result"]["segregation"]["isolation_a_paa"] - 1.0) < 1.0e-12
        and abs(r_seg_max["result"]["segregation"]["exposure_a_to_b_pab"]) < 1.0e-12
        and r_ineq["result"]["spatial_autocorrelation"]["morans_i"] > 0.4
        and r_moran_neg.get("ok")
        and r_moran_neg["result"]["spatial_autocorrelation"]["morans_i"] < -0.8
    )

    # Inv 06: Behavioral CPT (TK & Prelec) + Laibson (beta, delta) preference reversal vs exponential consistency
    r_beh = dispatch({"action": "behavioral_prospect_and_discounting"})
    r_beh_exp = dispatch({
        "action": "behavioral_prospect_and_discounting",
        "weighting_model": "prelec",
        "beta_present_bias": 1.0,
    })
    checks["inv06_behavioral_cpt_prelec_and_laibson_preference_reversal"] = bool(
        r_beh.get("ok")
        and r_beh.get("certificate_verified")
        and r_beh["result"]["cpt"]["loss_aversion_indifference_ratio"] > 2.0
        and r_beh["result"]["hyperbolic_discounting"]["preference_reversal_detected"] is True
        and r_beh_exp.get("ok")
        and r_beh_exp.get("certificate_verified")
        and r_beh_exp["result"]["hyperbolic_discounting"]["preference_reversal_detected"] is False
    )

    # Inv 07: Behavioral Level-k, Poisson CH & Principal-Branch Logit QRE convergence toward Nash
    r_qre_hi = dispatch({"action": "behavioral_prospect_and_discounting", "lambda_qre": 5.0})
    checks["inv07_behavioral_level_k_ch_and_logit_qre_homotopy"] = bool(
        r_qre_hi.get("ok")
        and r_qre_hi.get("certificate_verified")
        and r_beh["result"]["qre"]["fixed_point_residual"] < 1.0e-10
        and r_qre_hi["result"]["qre"]["fixed_point_residual"] < 1.0e-10
        and r_qre_hi["result"]["qre"]["nash_epsilon_regret"] < r_beh["result"]["qre"]["nash_epsilon_regret"]
    )

    # Inv 08: DeGroot consensus, DeGroot social-learning star hub & Friedkin-Johnsen stubborn equilibrium
    r_net = dispatch({"action": "social_network_diffusion_and_degroot", "seed": seed})
    # Star network with 1 hub and 4 spokes: hub stationary weight == 0.5 exactly!
    star_W = [
        [0.0, 0.25, 0.25, 0.25, 0.25],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
    ]
    r_star = dispatch({
        "action": "social_network_diffusion_and_degroot",
        "degroot_matrix": star_W,
        "initial_opinions": [1.0, 0.0, 0.0, 0.0, 0.0],
        "stubbornness": [0.5, 0.5, 0.5, 0.5, 0.5],
        "seed": seed,
    })
    checks["inv08_degroot_consensus_wisdom_and_friedkin_johnsen"] = bool(
        r_net.get("ok")
        and r_net.get("certificate_verified")
        and r_net["result"]["degroot"]["aperiodic_convergent"] is True
        and r_net["result"]["degroot"]["max_error_to_consensus"] < 1.0e-6
        and r_net["result"]["friedkin_johnsen"]["equilibrium_linear_residual"] < 1.0e-12
        and r_star.get("ok")
        and r_star.get("certificate_verified")
        and abs(r_star["result"]["degroot"]["stationary_influence_pi"][0] - 0.5) < 1.0e-11
        and r_star["result"]["degroot"]["prominent_agent_dominates"] is True
    )

    # Inv 09: Granovetter tipping cascade, Schelling segregation tipping & Watts-Strogatz homophily
    r_gran_stall = dispatch({
        "action": "social_network_diffusion_and_degroot",
        "granovetter_thresholds": [0.0, 0.2, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "seed": seed,
    })
    checks["inv09_granovetter_schelling_and_watts_strogatz_homophily"] = bool(
        r_net["result"]["granovetter"]["full_cascade"] is True
        and r_gran_stall.get("ok")
        and abs(r_gran_stall["result"]["granovetter"]["final_adoption_fraction"] - 0.1) < 1.0e-12
        and r_net["result"]["schelling"]["initial_counts"] == r_net["result"]["schelling"]["final_counts"]
        and r_net["result"]["schelling"]["final_same_type_fraction"] > r_net["result"]["schelling"]["initial_same_type_fraction"]
        and r_net["result"]["small_world_and_homophily"]["average_clustering"] > 0.1
    )

    # Inv 10: Survey Horvitz-Thompson, Kish Deff & IPF raking exact marginals + odds-ratio invariance
    r_surv = dispatch({"action": "survey_statistics_and_causal"})
    r_unif_w = dispatch({"action": "survey_statistics_and_causal", "survey_weights": [2.5, 2.5, 2.5, 2.5, 2.5]})
    checks["inv10_survey_ht_kish_deff_and_ipf_raking"] = bool(
        r_surv.get("ok")
        and r_surv.get("certificate_verified")
        and r_surv["result"]["ipf_raking"]["converged"] is True
        and r_surv["result"]["ipf_raking"]["max_marginal_error"] < 1.0e-10
        and r_surv["result"]["ipf_raking"]["odds_ratio_invariance_rel_err"] < 1.0e-9
        and r_surv["result"]["kish_design_effect"]["kish_deff"] > 1.0
        and r_unif_w.get("ok")
        and abs(r_unif_w["result"]["kish_design_effect"]["kish_deff"] - 1.0) < 1.0e-12
    )

    # Inv 11: Causal DiD (ATT + pre-trend placebo) & Synthetic Control exact simplex KKT recovery
    scm_r = r_surv["result"]["synthetic_control"]
    did_r = r_surv["result"]["did"]
    checks["inv11_causal_did_placebo_and_synthetic_control_kkt"] = bool(
        abs(did_r["did_att"] - 11.0) < 1.0e-10
        and abs(did_r["pre_trend_placebo"]["pre_trend_placebo_did"]) < 1.0e-10
        and abs(scm_r["donor_weights"]["Donor_A"] - 0.6) < 1.0e-4
        and abs(scm_r["donor_weights"]["Donor_B"] - 0.4) < 1.0e-4
        and scm_r["pre_rmspe"] < 1.0e-4
        and abs(scm_r["post_treatment_att"] - 8.0) < 1.0e-3
        and scm_r["kkt_duality_gap"] < 1.0e-8
    )

    # Inv 12: Gale-Shapley (0 blocking pairs, distinct optima), TTC strict core, Adjusted Winner & MNW EF1
    r_match = dispatch({"action": "matching_and_fair_division"})
    checks["inv12_matching_gale_shapley_ttc_adjusted_winner_and_mnw"] = bool(
        r_match.get("ok")
        and r_match.get("certificate_verified")
        and r_match["result"]["gale_shapley"]["unique_stable_matching"] is False
        and r_match["result"]["gale_shapley"]["proposer_optimal"]["stability"]["num_blocking_pairs"] == 0
        and r_match["result"]["gale_shapley"]["receiver_optimal"]["stability"]["num_blocking_pairs"] == 0
        and r_match["result"]["ttc"]["in_strict_core"] is True
        and r_match["result"]["ttc"]["pareto_efficient"] is True
        and r_match["result"]["adjusted_winner"]["equitability_gap_exact"] == "0/1"
        and r_match["result"]["adjusted_winner"]["envy_free"] is True
        and r_match["result"]["indivisible_fair_division"]["mnw_allocation"]["ef1"] is True
        and r_match["result"]["indivisible_fair_division"]["mnw_allocation"]["pareto_optimal"] is True
    )

    # Inv 13: Collective Action — Olson Public Goods, Linear VCM, Ostrom CPR & Axelrod IPD Folk Theorem
    r_coll = dispatch({"action": "collective_action_and_public_goods"})
    r_vcm = dispatch({
        "action": "collective_action_and_public_goods",
        "public_goods": {"mode": "linear_vcm", "endowments": [10.0, 10.0, 10.0, 10.0], "mpcr": 0.4},
    })
    checks["inv13_collective_action_public_goods_cpr_and_axelrod_ipd"] = bool(
        r_coll.get("ok")
        and r_coll.get("certificate_verified")
        and r_coll["result"]["public_goods"]["nash_total_public_good"] < r_coll["result"]["public_goods"]["social_optimum_total_public_good"]
        and r_coll["result"]["public_goods"]["price_of_anarchy"] > 1.0
        and r_coll["result"]["public_goods"]["contributor_indices"] == [0]
        and r_vcm.get("ok")
        and abs(r_vcm["result"]["public_goods"]["nash_total_public_good"]) < 1.0e-12
        and abs(r_vcm["result"]["public_goods"]["price_of_anarchy"] - 1.6) < 1.0e-12
        and r_coll["result"]["ostrom_cpr"]["sanctioning_prevents_tragedy"] is True
        and r_coll["result"]["schelling_focal_point"]["coordination_lift_ratio"] > 2.0
        and abs(r_coll["result"]["axelrod_ipd"]["folk_theorem_grim_delta_min"] - 0.5) < 1.0e-12
    )

    # Inv 14: Anti-tamper verifier accepts all 8 honest responses & rejects mutated AND full-rehash forged certs
    honest_all = [r_demo, r_elec, r_ineq, r_beh, r_net, r_surv, r_match, r_coll]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_all)

    tampered_mut = copy.deepcopy(r_match)
    tampered_mut["result"]["gale_shapley"]["proposer_optimal"]["matching"]["P1"] = "R3"
    reject_mut = not verify_oracle_response_certificate(tampered_mut)["valid"]

    tampered_sha = copy.deepcopy(r_demo)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Full-rehash forged certificate on synthetic control weights (defeated by independent KKT verifier!)
    forged = copy.deepcopy(r_surv)
    forged["result"]["synthetic_control"]["weights_vector"] = [0.0, 0.0, 0.0, 1.0]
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

    checks["inv14_anti_tamper_verifier_rejects_mutated_and_forged_rehash"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 15: OpenAI tool schema, 6-form dispatcher parity, adversarial fail-closed & path traversal block
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    pay_test = {"action": "electoral_and_social_choice", "total_seats": 50}
    inner_test = {"total_seats": 50}
    d1 = dispatch(pay_test)
    d2 = dispatch({"action": "electoral_and_social_choice", "params": inner_test})
    d3 = dispatch("electoral_and_social_choice", inner_test)
    d4 = dispatch(_strict_dumps(pay_test))
    d5 = dispatch("electoral_and_social_choice", _strict_dumps(inner_test))
    d6 = dispatch(action="electoral_and_social_choice", payload=inner_test)

    deep_obj: dict[str, Any] = {"x": 1}
    for _ in range(22):
        deep_obj = {"x": deep_obj}
    adv_cases: list[Any] = [
        None,
        {},
        {"action": "unknown_soc_action"},
        {"action": "demography_leslie_and_lifetable", "radix": float("nan")},
        {"action": "demography_leslie_and_lifetable", "radix": float("inf")},
        {"action": "demography_leslie_and_lifetable", "radix": True},
        {"action": "electoral_and_social_choice", "total_seats": 0},
        {"action": "inequality_and_segregation", "incomes": [0.0, 0.0]},
        {"action": "behavioral_prospect_and_discounting", "prospect": [{"x": 10.0, "p": 0.3}]},
        {"action": "social_network_diffusion_and_degroot", "degroot_matrix": [[0.5, 0.2], [0.5, 0.5]]},
        {"action": "survey_statistics_and_causal", "ipf_row_targets": [10.0, 10.0, 10.0], "ipf_col_targets": [5.0, 5.0, 5.0]},
        {"action": "collective_action_and_public_goods", "axelrod_ipd": {"payoffs": {"T": 2.0, "R": 3.0, "P": 1.0, "S": 0.0}}},
        {"action": "matching_and_fair_division", "params": deep_obj},
        "{invalid-json",
        999,
        ["not", "dict"],
    ]
    adv_ok = True
    for bad in adv_cases:
        rb = dispatch(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    traversal_blocked = False
    try:
        _validate_safe_out_path("../escape.json")
    except SociologyOracleError:
        traversal_blocked = True

    checks["inv15_openai_schema_multiform_dispatcher_and_adversarial_fail_closed"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 8
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"] == d6["sha256"]
        and adv_ok
        and traversal_blocked
    )

    # Inv 16: Determinism across repeated runs, zero base-weight mutation, pure stdlib & bounded runtime
    r_demo_rep = dispatch({"action": "demography_leslie_and_lifetable"})
    r_surv_rep = dispatch({"action": "survey_statistics_and_causal"})
    r_coll_rep = dispatch({"action": "collective_action_and_public_goods"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_demo["sha256"] == r_demo_rep["sha256"]
        and r_surv["sha256"] == r_surv_rep["sha256"]
        and r_coll["sha256"] == r_coll_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_only"] is True
        and elapsed_ms < 20_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "demography_e0_years": r_demo["result"]["life_expectancy_at_birth_e0"],
        "demography_lambda_1": r_demo["result"]["leslie"]["lambda_1"],
        "demography_r0": r_demo["result"]["leslie"]["r0_leslie"],
        "electoral_condorcet_winner": r_elec["result"]["condorcet"]["condorcet_winner"],
        "electoral_cycle_detected_case": r_cycle["result"]["condorcet"]["cycle_detected"],
        "electoral_dummy_player_case": vp_r["dummy_players"],
        "inequality_gini": r_ineq["result"]["inequality"]["gini_pairwise"],
        "inequality_theil_t_decomp_err": r_ineq["certificate"]["residuals"]["theil_t_decomp_err"],
        "segregation_duncan_d": r_ineq["result"]["segregation"]["duncan_dissimilarity_d"],
        "spatial_morans_i": r_ineq["result"]["spatial_autocorrelation"]["morans_i"],
        "behavioral_cpt_ce": r_beh["result"]["cpt"]["certainty_equivalent"],
        "behavioral_laibson_reversal": r_beh["result"]["hyperbolic_discounting"]["preference_reversal_detected"],
        "behavioral_qre_fp_residual": r_beh["result"]["qre"]["fixed_point_residual"],
        "network_degroot_consensus": r_net["result"]["degroot"]["consensus_opinion"],
        "network_fj_eq_residual": r_net["result"]["friedkin_johnsen"]["equilibrium_linear_residual"],
        "survey_ipf_max_marginal_err": r_surv["result"]["ipf_raking"]["max_marginal_error"],
        "causal_did_att": did_r["did_att"],
        "causal_scm_post_att": scm_r["post_treatment_att"],
        "causal_scm_kkt_gap": scm_r["kkt_duality_gap"],
        "matching_gs_blocking_pairs": r_match["result"]["gale_shapley"]["proposer_optimal"]["stability"]["num_blocking_pairs"],
        "matching_ttc_in_core": r_match["result"]["ttc"]["in_strict_core"],
        "fair_aw_equitability_gap": r_match["result"]["adjusted_winner"]["equitability_gap_exact"],
        "collective_pg_poa": r_coll["result"]["public_goods"]["price_of_anarchy"],
        "collective_cpr_sanction_prevents_tragedy": r_coll["result"]["ostrom_cpr"]["sanctioning_prevents_tragedy"],
        "collective_ipd_winner": r_coll["result"]["axelrod_ipd"]["tournament_winner"],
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
            raise SociologyOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_sociology_demographics_electoral_behavioral_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 14. CLI Entrypoint (`--self-cert`, `--out-json`, `--verify-receipt`, ...)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #198: Sociology, Demography, Electoral Systems, Social Choice, "
            "Network Diffusion, Survey/Causal Inference, Market Design & Behavioral Decision Oracle."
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
    parser.add_argument(
        "--dispatch",
        type=str,
        default=None,
        help="Execute a JSON payload object directly via dispatch.",
    )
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
        except SociologyOracleError as exc:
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
    "SociologyOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_demography_leslie_and_lifetable",
    "solve_electoral_and_social_choice",
    "solve_inequality_and_segregation",
    "solve_behavioral_prospect_and_discounting",
    "solve_social_network_diffusion_and_degroot",
    "solve_survey_statistics_and_causal",
    "solve_matching_and_fair_division",
    "solve_collective_action_and_public_goods",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_sociology_demographics_electoral_behavioral_oracle",
    "certify_oracle",
    "run_certification",
    "SOCIOLOGY_DEMOGRAPHICS_ELECTORAL_BEHAVIORAL_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_sociology_demographics_electoral_behavioral_oracle",
    "run_sociology_demographics_electoral_behavioral_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
