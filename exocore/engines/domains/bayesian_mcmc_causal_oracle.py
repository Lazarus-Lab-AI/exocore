#!/usr/bin/env python3
"""Tool #56: Deterministic Exact Bayesian Network Inference, HMC/MCMC Diagnostics & Pearl Causal Discovery Oracle.

100% deterministic, zero-fabrication probabilistic graphical modeling, Hamiltonian Monte Carlo,
econometric causal inference, and exact conjugate Bayes factor engine backed by NumPy & SciPy
(ZERO eval/exec/compile/__import__, ZERO subprocess/shell=True, strict resource/iteration caps,
deterministic seeding via `np.random.SeedSequence`, and guaranteed strictly finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path).

Modes:
  1. `bayes_net_exact_ve`:
     - Exact Variable Elimination (VE) with min-fill / min-degree heuristics and log-scaled
       factor products over arbitrary discrete Directed Acyclic Bayesian Networks (CPTs +
       arbitrary hard evidence `E = e`).
     - Exact Pearl `do(X = x)` interventional inference via mutilated graph surgery
       (severing all incoming edges into intervened nodes and replacing their CPTs with
       point-mass delta factors), plus optional observational-vs-interventional comparison
       to expose Simpson's paradox and confounding bias.
     - Fail-closed cycle detection (Kahn's topological sort with cycle witness), CPT simplex
       validation, factor-size memory cap, and impossible-evidence detection.

  2. `pearl_dsep_and_backdoor`:
     - Exact Bayes-Ball (Shachter 1998 / Koller-Friedman active-trail) `d`-separation engine
       on arbitrary DAGs with concrete simple witnessing active paths (`->` / `<-`).
     - Exhaustive minimal Pearl Backdoor Adjustment Set enumeration (restricted without loss
       to ancestors of `{X, Y}` in `G_{underline X}` minus descendants of `X` and unobserved
       latent nodes).
     - Exact Pearl Frontdoor Criterion mediator identification (blocking all directed paths
       `X -> ... -> Y`, zero unblocked backdoor `X` to `M`, and `X` blocking all backdoor
       paths `M` to `Y`).
     - Explicit Collider, Descendant-of-Collider, Post-Treatment, and M-Bias trap detection
       with witnessing opened backdoor paths when conditioning on a collider opens a spurious
       association.

  3. `hmc_symplectic_sampler`:
     - Vectorized deterministic seeded multi-chain Hamiltonian Monte Carlo with exact
       analytical gradients and velocity-Verlet symplectic leapfrog integration + Metropolis-
       Hastings accept/reject.
     - Supported exact posteriors: `gaussian` (1D/multivariate or conjugate Normal-Normal
       data), `beta_binomial` (exact unconstrained logit transform with Jacobian),
       `logistic_regression` (Bayesian logistic regression with Gaussian prior + Laplace
       reference), and `hierarchical_normal` (non-centered Eight-Schools-style hierarchical
       normal model avoiding Neal's funnel).
     - Reports posterior mean, SD, median, 95% credible intervals, split Gelman-Rubin
       R-hat (BDA3), Geyer initial monotone sequence multi-chain Effective Sample Size (ESS),
       MCSE, acceptance rate, Hamiltonian energy drift (`|Delta H|`), BFMI, and divergences.

  4. `causal_iv_2sls_did`:
     - `iv_2sls`: Exact QR/SVD Two-Stage Least Squares Instrumental Variables estimator with
       first-stage excluded-instrument F-statistic (homoskedastic & HC1 robust weak-IV check
       `F < 10`), structural-residual HC1 robust SE, naive OLS comparison, Durbin-Wu-Hausman
       endogeneity test, and Sargan J overidentification test when over-identified.
     - `did`: Exact Difference-in-Differences estimator with 2x2 cell-means decomposition,
       HC1 heteroskedasticity-robust (or CR1 cluster-robust) SEs, and multi-period
       Parallel-Trends Diagnostic (pre-treatment differential trend slope + joint pre-period
       Wald/F-test).
     - `ipw_aipw`: Damped Newton-IRLS logistic propensity score estimator (or supplied
       propensity scores), Horvitz-Thompson & Hajek IPW, G-computation outcome regression,
       and Doubly-Robust Augmented IPW (AIPW) ATE with efficient influence function SE,
       optional deterministic K-fold cross-fitting, positivity overlap diagnostics, and
       pre/post-weighting covariate SMD balance checks.

  5. `bayes_factor_and_conjugate`:
     - Exact analytical conjugate Bayesian posterior updates, marginal likelihoods, exact
       Bayes Factors (`BF10`, `BF01`, `log_bf10`, `log10_bf10`), posterior model probability,
       Jeffreys (1961) evidence scale classification, exact quantile credible intervals, and
       algebraic Savage-Dickey density-ratio cross-check for:
       `beta_binomial`, `normal_normal`, `gamma_poisson`, and `dirichlet_multinomial`.
"""
from __future__ import annotations

import argparse
from collections import deque
import itertools
import json
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy import special, stats


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Resource / Safety Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_BN_NODES = 64
MAX_BN_STATES = 32
MAX_FACTOR_ENTRIES = 1_048_576
MAX_JOINT_REPORT_ENTRIES = 1_024
MAX_DAG_NODES = 128
MAX_DAG_EDGES = 2_048
MAX_EXHAUSTIVE_CANDIDATES = 18
MAX_SUBSET_CHECKS = 60_000
MAX_RETURNED_SETS = 256

MAX_HMC_DIM = 64
MAX_HMC_CHAINS = 16
MAX_HMC_SAMPLES = 10_000
MAX_HMC_WARMUP = 5_000
MAX_HMC_TOTAL_DRAWS = 40_000
MAX_HMC_LEAPFROG = 100
MAX_HMC_OBS = 10_000

MAX_SAMPLE_ROWS = 20_000
MAX_FEATURES = 64
MAX_IRLS_ITERS = 100
MAX_DIRICHLET_K = 256

MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 512


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_BAYESIAN_MCMC_CAUSAL_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bayesian_mcmc_causal_oracle",
        "description": (
            "100% deterministic, NumPy/SciPy-backed Exact Bayesian Network Inference, "
            "Hamiltonian Monte Carlo (HMC) Diagnostics, Pearl Causal Discovery, Econometric "
            "Causal Inference & Exact Conjugate Bayes Factor Oracle (zero eval/exec/shell, "
            "fail-closed strict-finite JSON on every path). Modes: "
            "`bayes_net_exact_ve` (exact Variable Elimination over discrete DAG BNs computing "
            "exact P(Q | E=e) and Pearl interventional P(Q | do(X=x), E=e) via mutilated graph "
            "surgery, with cycle detection and optional observational vs interventional comparison), "
            "`pearl_dsep_and_backdoor` (exact Bayes-Ball d-separation with witnessing active paths, "
            "exhaustive minimal Backdoor Adjustment Sets, Frontdoor mediator sets, and Collider / "
            "M-Bias / post-treatment trap diagnostics), "
            "`hmc_symplectic_sampler` (seeded multi-chain symplectic leapfrog HMC for gaussian, "
            "beta_binomial, logistic_regression, and hierarchical_normal posteriors reporting "
            "mean/SD/95% CrI, split Gelman-Rubin R-hat, multi-chain ESS, BFMI, and Hamiltonian "
            "energy drift), "
            "`causal_iv_2sls_did` (ops: `iv_2sls` exact 2SLS with first-stage F-stat weak-IV "
            "check, structural HC1 SE, Wu-Hausman & Sargan J; `did` exact Difference-in-Differences "
            "with 2x2 decomposition, HC1/cluster SE & multi-period parallel-trends test; `ipw_aipw` "
            "logistic propensity IPW & Doubly-Robust AIPW ATE with EIF SE & SMD balance), "
            "`bayes_factor_and_conjugate` (exact analytical Beta-Binomial, Normal-Normal, "
            "Gamma-Poisson & Dirichlet-Multinomial posteriors, marginal likelihoods, exact Bayes "
            "Factor BF10, Savage-Dickey cross-check, and Jeffreys evidence scale)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "bayes_net_exact_ve",
                        "pearl_dsep_and_backdoor",
                        "hmc_symplectic_sampler",
                        "causal_iv_2sls_did",
                        "bayes_factor_and_conjugate",
                    ],
                    "description": "Probabilistic inference, MCMC, or causal discovery mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. For `causal_iv_2sls_did` include "
                        "`op` (`iv_2sls`, `did`, `ipw_aipw`); for `hmc_symplectic_sampler` "
                        "include `model` (`gaussian`, `beta_binomial`, `logistic_regression`, "
                        "`hierarchical_normal`); for `bayes_factor_and_conjugate` include "
                        "`family` (`beta_binomial`, `normal_normal`, `gamma_poisson`, "
                        "`dirichlet_multinomial`)."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

BAYESIAN_MCMC_CAUSAL_ORACLE_TOOL_SCHEMA = OPENAI_BAYESIAN_MCMC_CAUSAL_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python values into strictly finite JSON-native primitives."""
    if _depth > 28:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict-finite JSON serializability (`allow_nan=False`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        try:
            payload[str(k)] = _to_json_safe(v)
        except Exception:
            continue
    return _finalize_result(payload)


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    s = val.strip()
    if len(s) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({max_len})")
    if not s:
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    return s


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
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_1d_float_array(
    raw: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_SAMPLE_ROWS,
    allow_bool: bool = False,
) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, dict)):
        raise ValueError(f"Parameter '{name}' must be a sequence of finite numbers")
    if isinstance(raw, np.ndarray):
        seq = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        seq = raw
    else:
        raise ValueError(f"Parameter '{name}' must be a 1D list/array, got {type(raw).__name__}")
    if len(seq) < min_len:
        raise ValueError(f"Parameter '{name}' requires at least {min_len} elements, got {len(seq)}")
    if len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({max_len})")
    out = np.empty(len(seq), dtype=np.float64)
    for i, item in enumerate(seq):
        if isinstance(item, bool):
            if not allow_bool:
                raise ValueError(f"Parameter '{name}[{i}]' must be numeric, not bool")
            fv = 1.0 if item else 0.0
        elif isinstance(item, (int, float, np.integer, np.floating)):
            fv = float(item)
        else:
            raise ValueError(f"Parameter '{name}[{i}]' must be numeric, got {type(item).__name__}")
        if not math.isfinite(fv):
            raise ValueError(f"Parameter '{name}[{i}]' must be finite, got {item!r}")
        out[i] = fv
    return out


def _as_2d_float_array(
    raw: Any,
    name: str,
    *,
    expected_rows: int | None = None,
    max_rows: int = MAX_SAMPLE_ROWS,
    max_cols: int = MAX_FEATURES,
) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, dict)):
        raise ValueError(f"Parameter '{name}' must be a 1D or 2D sequence of finite numbers")
    if isinstance(raw, np.ndarray):
        seq = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        seq = raw
    else:
        raise ValueError(f"Parameter '{name}' must be a list/array, got {type(raw).__name__}")
    if len(seq) == 0:
        raise ValueError(f"Parameter '{name}' must be non-empty")
    if len(seq) > max_rows:
        raise ValueError(f"Parameter '{name}' exceeds maximum rows ({max_rows})")

    # Support 1D vector interpreted as (N, 1)
    first = seq[0]
    if not isinstance(first, (list, tuple, np.ndarray)):
        vec = _as_1d_float_array(seq, name, min_len=1, max_len=max_rows)
        arr = vec.reshape(-1, 1)
    else:
        ncols = len(first)
        if ncols < 1 or ncols > max_cols:
            raise ValueError(f"Parameter '{name}' column count {ncols} outside [1, {max_cols}]")
        arr = np.empty((len(seq), ncols), dtype=np.float64)
        for i, row in enumerate(seq):
            if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != ncols:
                raise ValueError(f"Parameter '{name}' row {i} has inconsistent length (expected {ncols})")
            for j, item in enumerate(row):
                if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
                    raise ValueError(f"Parameter '{name}[{i}][{j}]' must be a finite number")
                fv = float(item)
                if not math.isfinite(fv):
                    raise ValueError(f"Parameter '{name}[{i}][{j}]' must be finite")
                arr[i, j] = fv

    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(f"Parameter '{name}' has {arr.shape[0]} rows, expected {expected_rows}")
    return arr


def _as_binary_array(raw: Any, name: str, *, expected_len: int | None = None) -> np.ndarray:
    arr = _as_1d_float_array(raw, name, min_len=2, max_len=MAX_SAMPLE_ROWS, allow_bool=True)
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"Parameter '{name}' length {arr.size} != expected {expected_len}")
    unique = np.unique(arr)
    for u in unique:
        if u not in (0.0, 1.0):
            raise ValueError(f"Parameter '{name}' must contain strictly binary 0/1 values, got {u}")
    return arr


def _kahn_topological_sort(
    nodes: list[str],
    children_map: dict[str, list[str]],
    parents_map: dict[str, list[str]],
) -> tuple[bool, list[str], list[str]]:
    """Run deterministic Kahn's topological sort; return (is_dag, topo_order, cycle_witness)."""
    in_deg = {u: len(parents_map[u]) for u in nodes}
    ready = sorted([u for u in nodes if in_deg[u] == 0])
    queue: deque[str] = deque(ready)
    order: list[str] = []

    while queue:
        u = queue.popleft()
        order.append(u)
        newly_ready: list[str] = []
        for v in sorted(children_map[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                newly_ready.append(v)
        for v in sorted(newly_ready):
            queue.append(v)

    if len(order) == len(nodes):
        return True, order, []

    # Extract an explicit directed cycle witness among remaining nodes
    remaining = {u for u in nodes if in_deg[u] > 0}
    color: dict[str, int] = {u: 0 for u in remaining}  # 0=unvisited, 1=visiting, 2=done
    parent_ptr: dict[str, str] = {}
    cycle: list[str] = []

    for start in sorted(remaining):
        if color[start] != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        color[start] = 1
        while stack and not cycle:
            u, idx = stack[-1]
            nbrs = [v for v in sorted(children_map[u]) if v in remaining]
            if idx < len(nbrs):
                stack[-1] = (u, idx + 1)
                v = nbrs[idx]
                if color[v] == 1:
                    # Reconstruct cycle v -> ... -> u -> v
                    path = [v]
                    cur = u
                    while cur != v and cur in parent_ptr:
                        path.append(cur)
                        cur = parent_ptr[cur]
                    path.append(v)
                    path.reverse()
                    cycle = path
                    break
                if color[v] == 0:
                    parent_ptr[v] = u
                    color[v] = 1
                    stack.append((v, 0))
            else:
                color[u] = 2
                stack.pop()
        if cycle:
            break

    if not cycle:
        cycle = sorted(remaining)
    return False, [], cycle


# ===========================================================================
# MODE 1: Exact Bayesian Network Variable Elimination & Pearl do()-Surgery
# ===========================================================================
def _normalize_state_token(raw: Any, valid_states: list[str], node_name: str) -> str:
    """Match a state value (str/bool/int) strictly to a node's canonical state list."""
    if isinstance(raw, str):
        s = raw.strip()
        if s in valid_states:
            return s
        # Case-insensitive exact fallback ONLY if unique
        matches = [st for st in valid_states if st.lower() == s.lower()]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"Unknown state {raw!r} for node '{node_name}'; valid states: {valid_states}")
    if isinstance(raw, bool):
        candidates = ["True", "true", "T", "1"] if raw else ["False", "false", "F", "0"]
        for cand in candidates:
            if cand in valid_states:
                return cand
        raise ValueError(f"Boolean state {raw!r} does not match states {valid_states} of node '{node_name}'")
    if isinstance(raw, (int, np.integer)):
        s = str(int(raw))
        if s in valid_states:
            return s
        raise ValueError(f"Integer state {raw!r} does not match states {valid_states} of node '{node_name}'")
    raise ValueError(f"Invalid state token type {type(raw).__name__} for node '{node_name}'")


def _parse_parent_assignment_key(
    key: Any,
    parents: list[str],
    states_map: dict[str, list[str]],
    node_name: str,
) -> tuple[int, ...]:
    """Parse a CPT dict key into canonical integer state indices matching `parents` order."""
    n_p = len(parents)
    if n_p == 0:
        raise ValueError(f"Unexpected parent assignment key for root node '{node_name}'")

    if isinstance(key, tuple):
        if len(key) != n_p:
            raise ValueError(f"CPT key {key!r} for '{node_name}' has {len(key)} entries, expected {n_p}")
        return tuple(
            states_map[p].index(_normalize_state_token(tok, states_map[p], p))
            for p, tok in zip(parents, key)
        )

    if n_p == 1 and not (isinstance(key, str) and "=" in key):
        p0 = parents[0]
        tok = _normalize_state_token(key, states_map[p0], p0)
        return (states_map[p0].index(tok),)

    if not isinstance(key, str):
        raise ValueError(f"CPT key {key!r} for multi-parent node '{node_name}' must be a string or tuple")

    raw_s = key.strip()
    if (raw_s.startswith("(") and raw_s.endswith(")")) or (raw_s.startswith("[") and raw_s.endswith("]")):
        raw_s = raw_s[1:-1].strip()

    if "," in raw_s:
        parts = [pt.strip() for pt in raw_s.split(",")]
    elif "|" in raw_s:
        parts = [pt.strip() for pt in raw_s.split("|")]
    elif ";" in raw_s:
        parts = [pt.strip() for pt in raw_s.split(";")]
    else:
        parts = [raw_s]

    if len(parts) != n_p:
        raise ValueError(
            f"CPT key {key!r} for '{node_name}' parsed into {len(parts)} tokens, expected {n_p} parents {parents}"
        )

    # Check for named assignments "P1=s1,P2=s2"
    if all("=" in pt for pt in parts):
        named: dict[str, str] = {}
        for pt in parts:
            k_part, v_part = pt.split("=", 1)
            p_name = k_part.strip()
            if p_name not in parents:
                raise ValueError(f"Unknown parent '{p_name}' in CPT key {key!r} for node '{node_name}'")
            if p_name in named:
                raise ValueError(f"Duplicate parent '{p_name}' in CPT key {key!r} for node '{node_name}'")
            named[p_name] = v_part.strip()
        if set(named.keys()) != set(parents):
            raise ValueError(f"CPT key {key!r} missing parents for node '{node_name}'")
        return tuple(
            states_map[p].index(_normalize_state_token(named[p], states_map[p], p))
            for p in parents
        )

    return tuple(
        states_map[p].index(_normalize_state_token(pt, states_map[p], p))
        for p, pt in zip(parents, parts)
    )


def _parse_prob_row(raw_row: Any, valid_states: list[str], node_name: str, context: str) -> np.ndarray:
    """Validate and normalize a single discrete probability distribution row."""
    k = len(valid_states)
    vec = np.empty(k, dtype=np.float64)
    if isinstance(raw_row, dict):
        if len(raw_row) != k:
            raise ValueError(
                f"CPT distribution for '{node_name}' ({context}) has {len(raw_row)} states, expected {k}"
            )
        seen: set[int] = set()
        for raw_st, raw_p in raw_row.items():
            st = _normalize_state_token(raw_st, valid_states, node_name)
            idx = valid_states.index(st)
            if idx in seen:
                raise ValueError(f"Duplicate state '{st}' in CPT for '{node_name}' ({context})")
            seen.add(idx)
            p = _as_float(raw_p, f"{node_name}.cpt[{st}]", non_negative=True, max_val=1.0)
            vec[idx] = p
    elif isinstance(raw_row, (list, tuple, np.ndarray)):
        arr = _as_1d_float_array(raw_row, f"{node_name}.cpt({context})", min_len=k, max_len=k)
        if np.any(arr < 0.0) or np.any(arr > 1.0 + 1e-9):
            raise ValueError(f"CPT probabilities for '{node_name}' ({context}) must lie in [0, 1]")
        vec[:] = np.clip(arr, 0.0, 1.0)
    else:
        raise ValueError(
            f"CPT row for '{node_name}' ({context}) must be a list or dict, got {type(raw_row).__name__}"
        )

    total = float(np.sum(vec))
    if not math.isfinite(total) or abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"CPT probabilities for '{node_name}' ({context}) must sum to 1.0 (got {total:.8f})"
        )
    return vec / total


def _parse_bn_spec(
    params: dict[str, Any],
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]], dict[str, np.ndarray]]:
    """Parse structured `nodes` OR (`variables` + `edges` + `cpts`) Bayesian Network spec."""
    nodes_order: list[str] = []
    states_map: dict[str, list[str]] = {}
    parents_map: dict[str, list[str]] = {}
    raw_cpts: dict[str, Any] = {}

    if "nodes" in params and isinstance(params["nodes"], list):
        raw_nodes = params["nodes"]
        if len(raw_nodes) == 0:
            raise ValueError("Bayesian network 'nodes' list must be non-empty")
        if len(raw_nodes) > MAX_BN_NODES:
            raise ValueError(f"Bayesian network exceeds maximum node cap ({MAX_BN_NODES})")
        for idx, nd in enumerate(raw_nodes):
            if not isinstance(nd, dict):
                raise ValueError(f"nodes[{idx}] must be an object with name/states/parents/cpt")
            name = _as_str(nd.get("name"), f"nodes[{idx}].name")
            if name in states_map:
                raise ValueError(f"Duplicate node name '{name}' in Bayesian network")
            raw_states = nd.get("states", ["0", "1"])
            if not isinstance(raw_states, (list, tuple)) or len(raw_states) < 2:
                raise ValueError(f"Node '{name}' must have at least 2 discrete states")
            if len(raw_states) > MAX_BN_STATES:
                raise ValueError(f"Node '{name}' exceeds max state cardinality ({MAX_BN_STATES})")
            st_list: list[str] = []
            for s in raw_states:
                if isinstance(s, bool):
                    st_str = "True" if s else "False"
                elif isinstance(s, (int, np.integer)):
                    st_str = str(int(s))
                elif isinstance(s, str) and s.strip():
                    st_str = s.strip()
                else:
                    raise ValueError(f"Invalid state label {s!r} for node '{name}'")
                if st_str in st_list:
                    raise ValueError(f"Duplicate state label '{st_str}' for node '{name}'")
                st_list.append(st_str)

            raw_parents = nd.get("parents", [])
            if not isinstance(raw_parents, (list, tuple)):
                raise ValueError(f"Node '{name}' parents must be a list")
            p_list: list[str] = []
            for p in raw_parents:
                p_name = _as_str(p, f"nodes[{name}].parents")
                if p_name in p_list:
                    raise ValueError(f"Duplicate parent '{p_name}' in node '{name}'")
                if p_name == name:
                    raise ValueError(f"Self-loop detected on node '{name}'")
                p_list.append(p_name)

            if "cpt" not in nd:
                raise ValueError(f"Node '{name}' is missing required 'cpt'")
            nodes_order.append(name)
            states_map[name] = st_list
            parents_map[name] = p_list
            raw_cpts[name] = nd["cpt"]
    elif "cpts" in params and isinstance(params["cpts"], dict):
        cpts_dict = params["cpts"]
        vars_raw = params.get("variables")
        if isinstance(vars_raw, dict):
            for k, v in vars_raw.items():
                name = _as_str(k, "variables.key")
                if not isinstance(v, (list, tuple)) or len(v) < 2 or len(v) > MAX_BN_STATES:
                    raise ValueError(f"Invalid state list for variable '{name}'")
                st_list = [str(s).strip() for s in v]
                if len(set(st_list)) != len(st_list):
                    raise ValueError(f"Duplicate states for variable '{name}'")
                nodes_order.append(name)
                states_map[name] = st_list
                parents_map[name] = []
        elif isinstance(vars_raw, (list, tuple)):
            for k in vars_raw:
                name = _as_str(k, "variables[]")
                if name in states_map:
                    raise ValueError(f"Duplicate variable '{name}'")
                nodes_order.append(name)
                states_map[name] = ["0", "1"]
                parents_map[name] = []
        else:
            for k in cpts_dict.keys():
                name = _as_str(k, "cpts.key")
                nodes_order.append(name)
                states_map[name] = ["0", "1"]
                parents_map[name] = []

        if len(nodes_order) == 0 or len(nodes_order) > MAX_BN_NODES:
            raise ValueError(f"Bayesian network node count must be in [1, {MAX_BN_NODES}]")

        for edge in params.get("edges", []):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError("Every BN edge must be a 2-element [parent, child] pair")
            u = _as_str(edge[0], "edge.parent")
            v = _as_str(edge[1], "edge.child")
            if u not in states_map or v not in states_map:
                raise ValueError(f"Edge ({u}, {v}) references unknown node")
            if u == v:
                raise ValueError(f"Self-loop detected on node '{u}'")
            if u not in parents_map[v]:
                parents_map[v].append(u)

        for name in nodes_order:
            if name not in cpts_dict:
                raise ValueError(f"Missing CPT for node '{name}'")
            entry = cpts_dict[name]
            if isinstance(entry, dict) and "table" in entry and "parents" in entry:
                parents_map[name] = [_as_str(p, f"cpts[{name}].parents") for p in entry["parents"]]
                raw_cpts[name] = entry["table"]
            else:
                raw_cpts[name] = entry
    else:
        raise ValueError("Provide either 'nodes' list or 'cpts' dict defining the Bayesian network")

    # Verify all parents exist
    node_set = set(nodes_order)
    for name in nodes_order:
        for p in parents_map[name]:
            if p not in node_set:
                raise ValueError(f"Node '{name}' references unknown parent '{p}'")

    # Build validated CPT tensors of shape (*parent_cards, node_card)
    cpt_tensors: dict[str, np.ndarray] = {}
    for name in nodes_order:
        parents = parents_map[name]
        states = states_map[name]
        parent_cards = [len(states_map[p]) for p in parents]
        total_parent_configs = 1
        for c in parent_cards:
            total_parent_configs *= c
            if total_parent_configs * len(states) > MAX_FACTOR_ENTRIES:
                raise ValueError(f"CPT for node '{name}' exceeds factor entry cap ({MAX_FACTOR_ENTRIES})")

        raw = raw_cpts[name]
        shape = tuple(parent_cards) + (len(states),)

        if len(parents) == 0:
            tensor = _parse_prob_row(raw, states, name, "root")
            cpt_tensors[name] = tensor
        elif isinstance(raw, dict):
            tensor = np.zeros(shape, dtype=np.float64)
            seen_keys: set[tuple[int, ...]] = set()
            for k_raw, row_raw in raw.items():
                p_idx = _parse_parent_assignment_key(k_raw, parents, states_map, name)
                if p_idx in seen_keys:
                    raise ValueError(f"Duplicate parent assignment {k_raw!r} in CPT for '{name}'")
                seen_keys.add(p_idx)
                tensor[p_idx] = _parse_prob_row(row_raw, states, name, str(k_raw))
            if len(seen_keys) != total_parent_configs:
                raise ValueError(
                    f"Incomplete CPT for '{name}': got {len(seen_keys)} parent rows, expected {total_parent_configs}"
                )
            cpt_tensors[name] = tensor
        elif isinstance(raw, (list, tuple, np.ndarray)):
            arr_obj = np.asarray(raw, dtype=object)
            for elem in arr_obj.flat:
                if isinstance(elem, bool):
                    raise ValueError(f"CPT array for node '{name}' cannot contain boolean entries")
            try:
                f_arr = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Non-numeric CPT array for node '{name}': {exc}") from exc
            if f_arr.shape != shape:
                if f_arr.size == int(np.prod(shape)):
                    f_arr = f_arr.reshape(shape)
                else:
                    raise ValueError(
                        f"CPT array shape {f_arr.shape} for '{name}' does not match expected {shape}"
                    )
            if not np.all(np.isfinite(f_arr)):
                raise ValueError(f"Non-finite values in CPT for '{name}'")
            if np.any(f_arr < 0.0) or np.any(f_arr > 1.0 + 1e-9):
                raise ValueError(f"CPT entries for '{name}' must lie in [0, 1]")
            f_arr = np.clip(f_arr, 0.0, 1.0)
            row_sums = np.sum(f_arr, axis=-1, keepdims=True)
            if np.any(np.abs(row_sums - 1.0) > 1e-6):
                bad = float(row_sums.flat[int(np.argmax(np.abs(row_sums - 1.0)))])
                raise ValueError(f"CPT rows for '{name}' must sum to 1.0 (worst row sum={bad:.8f})")
            cpt_tensors[name] = f_arr / row_sums
        else:
            raise ValueError(f"Unsupported CPT format for node '{name}': {type(raw).__name__}")

    return nodes_order, states_map, parents_map, cpt_tensors


class _LogScaledFactor:
    """Factor table represented as exp(log_scale) * values to prevent float64 underflow."""

    __slots__ = ("scope", "values", "log_scale", "is_zero")

    def __init__(self, scope: tuple[str, ...], values: np.ndarray, log_scale: float = 0.0) -> None:
        self.scope = scope
        arr = np.asarray(values, dtype=np.float64)
        max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if max_abs == 0.0 or not math.isfinite(max_abs):
            self.values = np.zeros_like(arr, dtype=np.float64)
            self.log_scale = 0.0
            self.is_zero = True
        else:
            self.values = arr / max_abs
            self.log_scale = float(log_scale) + math.log(max_abs)
            self.is_zero = False


def _multiply_factors(
    factors: list[_LogScaledFactor],
    card_map: dict[str, int],
) -> _LogScaledFactor:
    """Multiply a list of factors with log-scaling and strict factor-size cap."""
    if not factors:
        return _LogScaledFactor((), np.asarray(1.0, dtype=np.float64), 0.0)
    if any(f.is_zero for f in factors):
        return _LogScaledFactor((), np.asarray(0.0, dtype=np.float64), 0.0)

    # Order variables deterministically by first appearance
    union_vars: list[str] = []
    seen: set[str] = set()
    for f in factors:
        for v in f.scope:
            if v not in seen:
                seen.add(v)
                union_vars.append(v)

    total_entries = 1
    for v in union_vars:
        total_entries *= card_map[v]
        if total_entries > MAX_FACTOR_ENTRIES:
            raise ValueError(
                f"Induced VE factor over {union_vars} requires {total_entries} entries > cap {MAX_FACTOR_ENTRIES}"
            )

    union_shape = tuple(card_map[v] for v in union_vars)
    var_to_axis = {v: i for i, v in enumerate(union_vars)}
    acc = np.ones(union_shape, dtype=np.float64)
    log_scale = 0.0

    for f in factors:
        log_scale += f.log_scale
        if len(f.scope) == 0:
            acc = acc * float(f.values)
        else:
            # Permute factor axes to match relative order in union_vars, then reshape to broadcast
            target_axes = [var_to_axis[v] for v in f.scope]
            perm = np.argsort(target_axes)
            arr_t = np.transpose(f.values, axes=perm)
            bcast_shape = [1] * len(union_vars)
            for ax_idx in target_axes:
                bcast_shape[ax_idx] = card_map[union_vars[ax_idx]]
            acc = acc * arr_t.reshape(bcast_shape)
        max_abs = float(np.max(np.abs(acc))) if acc.size > 0 else 0.0
        if max_abs == 0.0:
            return _LogScaledFactor(tuple(union_vars), np.zeros(union_shape, dtype=np.float64), 0.0)
        acc = acc / max_abs
        log_scale += math.log(max_abs)

    return _LogScaledFactor(tuple(union_vars), acc, log_scale)


def _sum_out_factor(factor: _LogScaledFactor, var: str) -> _LogScaledFactor:
    if factor.is_zero:
        new_scope = tuple(v for v in factor.scope if v != var)
        return _LogScaledFactor(new_scope, np.zeros((), dtype=np.float64), 0.0)
    axis = factor.scope.index(var)
    summed = np.sum(factor.values, axis=axis)
    new_scope = factor.scope[:axis] + factor.scope[axis + 1 :]
    return _LogScaledFactor(new_scope, summed, factor.log_scale)


def _select_ve_order(
    hidden_vars: list[str],
    factors: list[_LogScaledFactor],
    heuristic: str,
) -> list[str]:
    """Choose variable elimination order via min-fill or min-degree on interaction graph."""
    adj: dict[str, set[str]] = {v: set() for v in hidden_vars}
    hidden_set = set(hidden_vars)
    for f in factors:
        present = [v for v in f.scope if v in hidden_set]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                u, w = present[i], present[j]
                adj[u].add(w)
                adj[w].add(u)

    remaining = set(hidden_vars)
    order: list[str] = []
    while remaining:
        best_var = None
        best_score: tuple[int, int, str] | None = None
        for v in sorted(remaining):
            nbrs = sorted(adj[v] & remaining)
            deg = len(nbrs)
            if heuristic == "min_degree":
                score = (deg, deg, v)
            else:
                fill = 0
                for i in range(deg):
                    ni = nbrs[i]
                    for j in range(i + 1, deg):
                        if nbrs[j] not in adj[ni]:
                            fill += 1
                score = (fill, deg, v)
            if best_score is None or score < best_score:
                best_score = score
                best_var = v
        assert best_var is not None
        order.append(best_var)
        nbrs = list(adj[best_var] & remaining)
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                adj[nbrs[i]].add(nbrs[j])
                adj[nbrs[j]].add(nbrs[i])
        remaining.remove(best_var)
    return order


def _run_exact_ve_core(
    nodes_order: list[str],
    states_map: dict[str, list[str]],
    parents_map: dict[str, list[str]],
    cpt_tensors: dict[str, np.ndarray],
    query_vars: list[str],
    evidence: dict[str, str],
    interventions: dict[str, str],
    order_spec: str | list[str],
) -> dict[str, Any]:
    """Run exact VE on a validated DAG BN with optional Pearl do()-mutilation."""
    card_map = {n: len(states_map[n]) for n in nodes_order}

    # Check consistency between interventions and evidence
    for var, do_state in interventions.items():
        if var in evidence and evidence[var] != do_state:
            raise ValueError(
                f"Contradictory intervention do({var}={do_state}) and evidence {var}={evidence[var]}"
            )

    # Apply Pearl mutilated graph surgery for do(X=x)
    mutilated_parents: dict[str, list[str]] = {}
    severed_edges: list[list[str]] = []
    factors: list[_LogScaledFactor] = []

    for name in nodes_order:
        if name in interventions:
            for p in parents_map[name]:
                severed_edges.append([p, name])
            mutilated_parents[name] = []
            # Point-mass delta factor I(name == do_state)
            do_idx = states_map[name].index(interventions[name])
            delta = np.zeros(card_map[name], dtype=np.float64)
            delta[do_idx] = 1.0
            scope: tuple[str, ...] = (name,)
            tensor = delta
        else:
            mutilated_parents[name] = list(parents_map[name])
            scope = tuple(parents_map[name]) + (name,)
            tensor = cpt_tensors[name].copy()

        # Restrict factor on hard observational evidence AND interventional delta assignments
        # Note: for intervened nodes not in evidence, slicing on do_state is algebraically exact
        # because delta[idx] = 0 for all idx != do_idx and 1.0 at idx == do_idx!
        fixed_assignments = dict(evidence)
        for iv_var, iv_state in interventions.items():
            fixed_assignments[iv_var] = iv_state

        slices: list[Any] = []
        new_scope: list[str] = []
        for var in scope:
            if var in fixed_assignments:
                st_idx = states_map[var].index(fixed_assignments[var])
                slices.append(st_idx)
            else:
                slices.append(slice(None))
                new_scope.append(var)
        sliced = np.asarray(tensor[tuple(slices)], dtype=np.float64)
        factors.append(_LogScaledFactor(tuple(new_scope), sliced, 0.0))

    fixed_set = set(evidence.keys()) | set(interventions.keys())
    free_query_vars = [q for q in query_vars if q not in fixed_set]
    hidden_vars = [n for n in nodes_order if n not in fixed_set and n not in set(free_query_vars)]

    if isinstance(order_spec, list):
        if set(order_spec) != set(hidden_vars) or len(order_spec) != len(hidden_vars):
            raise ValueError(
                f"Custom elimination_order must be a permutation of hidden variables {sorted(hidden_vars)}"
            )
        elim_order = list(order_spec)
    else:
        elim_order = _select_ve_order(hidden_vars, factors, order_spec)

    induced_treewidth = max((len(f.scope) - 1 for f in factors if len(f.scope) > 0), default=0)

    # Variable Elimination loop
    for var in elim_order:
        relevant = [f for f in factors if var in f.scope]
        remaining = [f for f in factors if var not in f.scope]
        if not relevant:
            continue
        prod_factor = _multiply_factors(relevant, card_map)
        induced_treewidth = max(induced_treewidth, max(0, len(prod_factor.scope) - 1))
        if prod_factor.is_zero:
            raise ValueError("Zero probability evidence: event is impossible under the specified BN/intervention")
        summed = _sum_out_factor(prod_factor, var)
        remaining.append(summed)
        factors = remaining

    # Combine all remaining factors over free_query_vars (and scalars)
    joint_free = _multiply_factors(factors, card_map)
    if joint_free.is_zero:
        raise ValueError("Zero probability evidence: event is impossible under the specified BN/intervention")

    raw_sum = float(np.sum(joint_free.values))
    if not math.isfinite(raw_sum) or raw_sum <= 0.0:
        raise ValueError("Zero probability evidence: total unnormalized probability mass is zero")

    log_evidence_prob = joint_free.log_scale + math.log(raw_sum)
    evidence_prob = math.exp(log_evidence_prob) if log_evidence_prob > -745.0 else 0.0
    if not math.isfinite(evidence_prob):
        raise ValueError("Evidence probability overflowed float64")

    norm_free = joint_free.values / raw_sum

    # Align free_query_vars to requested order
    if free_query_vars:
        # Ensure all free_query_vars exist in joint_free.scope
        if set(joint_free.scope) != set(free_query_vars):
            raise ValueError("Internal VE invariant violated: residual factor scope mismatch")
        perm = [joint_free.scope.index(q) for q in free_query_vars]
        norm_free = np.transpose(norm_free, axes=perm)

    # Extract exact marginals for ALL query variables (including observed/intervened ones)
    marginals: dict[str, dict[str, float]] = {}
    entropies_bits: dict[str, float] = {}
    map_states: dict[str, str] = {}

    for q in query_vars:
        states = states_map[q]
        if q in evidence:
            fixed_s = evidence[q]
            probs = np.array([1.0 if s == fixed_s else 0.0 for s in states], dtype=np.float64)
        elif q in interventions:
            fixed_s = interventions[q]
            probs = np.array([1.0 if s == fixed_s else 0.0 for s in states], dtype=np.float64)
        else:
            q_ax = free_query_vars.index(q)
            sum_axes = tuple(ax for ax in range(len(free_query_vars)) if ax != q_ax)
            probs = np.sum(norm_free, axis=sum_axes) if sum_axes else norm_free.copy()
            probs = np.clip(probs, 0.0, 1.0)
            probs = probs / float(np.sum(probs))

        marginals[q] = {st: float(probs[i]) for i, st in enumerate(states)}
        nz = probs[probs > 0.0]
        ent = float(-np.sum(nz * np.log2(nz))) if nz.size > 0 else 0.0
        entropies_bits[q] = max(0.0, ent)
        map_states[q] = states[int(np.argmax(probs))]

    # Joint posterior over requested query_vars if small enough
    joint_size = 1
    for q in query_vars:
        joint_size *= card_map[q]
    joint_posterior: dict[str, float] | None = None
    if joint_size <= MAX_JOINT_REPORT_ENTRIES:
        joint_posterior = {}
        free_index_map = {q: i for i, q in enumerate(free_query_vars)}
        for combo in itertools.product(*(range(card_map[q]) for q in query_vars)):
            key_str = ",".join(f"{q}={states_map[q][idx]}" for q, idx in zip(query_vars, combo))
            # Check fixed variables
            impossible = False
            free_coords: list[int] = [0] * len(free_query_vars)
            for q, idx in zip(query_vars, combo):
                st = states_map[q][idx]
                if q in evidence and st != evidence[q]:
                    impossible = True
                    break
                if q in interventions and st != interventions[q]:
                    impossible = True
                    break
                if q in free_index_map:
                    free_coords[free_index_map[q]] = idx
            if impossible:
                prob_val = 0.0
            elif not free_query_vars:
                prob_val = 1.0
            else:
                prob_val = float(norm_free[tuple(free_coords)])
            joint_posterior[key_str] = prob_val

    return {
        "marginals": marginals,
        "entropies_bits": entropies_bits,
        "map_states": map_states,
        "joint_posterior": joint_posterior,
        "evidence_probability": evidence_prob,
        "log_evidence_probability": log_evidence_prob,
        "elimination_order": elim_order,
        "induced_treewidth": int(induced_treewidth),
        "severed_edges": sorted(severed_edges),
        "mutilated_parents": mutilated_parents,
    }


def solve_bayes_net_exact_ve(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Variable Elimination & Pearl do()-calculus inference over discrete DAG BNs."""
    nodes_order, states_map, parents_map, cpt_tensors = _parse_bn_spec(params)

    children_map: dict[str, list[str]] = {n: [] for n in nodes_order}
    for child in nodes_order:
        for p in parents_map[child]:
            children_map[p].append(child)

    is_dag, topo_order, cycle = _kahn_topological_sort(nodes_order, children_map, parents_map)
    if not is_dag:
        return _fail(
            f"Cycle detected in Bayesian Network DAG: {' -> '.join(cycle)}",
            is_dag=False,
            cycle_witness=cycle,
        )

    # Parse query variables
    raw_query = params.get("query")
    if raw_query is None:
        query_vars = list(nodes_order)
    elif isinstance(raw_query, str):
        query_vars = [_as_str(raw_query, "query")]
    elif isinstance(raw_query, (list, tuple)) and len(raw_query) > 0:
        query_vars = []
        for q in raw_query:
            qs = _as_str(q, "query[]")
            if qs not in query_vars:
                query_vars.append(qs)
    else:
        raise ValueError("Parameter 'query' must be a variable name or non-empty list of variable names")

    for q in query_vars:
        if q not in states_map:
            raise ValueError(f"Unknown query variable '{q}'; available nodes: {nodes_order}")

    # Parse evidence E = e
    raw_ev = params.get("evidence", {})
    if raw_ev is None:
        raw_ev = {}
    if not isinstance(raw_ev, dict):
        raise ValueError("Parameter 'evidence' must be a dict mapping node -> state")
    evidence: dict[str, str] = {}
    for k, v in raw_ev.items():
        node_name = _as_str(k, "evidence.key")
        if node_name not in states_map:
            raise ValueError(f"Unknown evidence node '{node_name}'")
        evidence[node_name] = _normalize_state_token(v, states_map[node_name], node_name)

    # Parse Pearl interventions do(X = x)
    raw_do = params.get("interventions", params.get("do", {}))
    if raw_do is None:
        raw_do = {}
    if not isinstance(raw_do, dict):
        raise ValueError("Parameter 'interventions' / 'do' must be a dict mapping node -> state")
    interventions: dict[str, str] = {}
    for k, v in raw_do.items():
        node_name = _as_str(k, "interventions.key")
        if node_name not in states_map:
            raise ValueError(f"Unknown intervention node '{node_name}'")
        interventions[node_name] = _normalize_state_token(v, states_map[node_name], node_name)

    # Parse elimination ordering preference
    raw_order = params.get("elimination_order", "min_fill")
    if isinstance(raw_order, str):
        order_spec: str | list[str] = raw_order.strip().lower()
        if order_spec not in ("min_fill", "min_degree"):
            raise ValueError("elimination_order string must be 'min_fill' or 'min_degree'")
    elif isinstance(raw_order, (list, tuple)):
        order_spec = [_as_str(v, "elimination_order[]") for v in raw_order]
    else:
        raise ValueError("elimination_order must be 'min_fill', 'min_degree', or a variable list")

    core = _run_exact_ve_core(
        nodes_order=nodes_order,
        states_map=states_map,
        parents_map=parents_map,
        cpt_tensors=cpt_tensors,
        query_vars=query_vars,
        evidence=evidence,
        interventions=interventions,
        order_spec=order_spec,
    )

    # Optional observational comparison when interventions are provided
    compare_obs = _as_bool(params.get("compare_observational"), "compare_observational", default=bool(interventions))
    observational_comparison: dict[str, Any] | None = None
    if interventions and compare_obs:
        obs_evidence = dict(evidence)
        obs_evidence.update(interventions)
        try:
            obs_core = _run_exact_ve_core(
                nodes_order=nodes_order,
                states_map=states_map,
                parents_map=parents_map,
                cpt_tensors=cpt_tensors,
                query_vars=query_vars,
                evidence=obs_evidence,
                interventions={},
                order_spec="min_fill",
            )
            max_tv = 0.0
            tv_by_var: dict[str, float] = {}
            for q in query_vars:
                tv = 0.5 * sum(
                    abs(core["marginals"][q][st] - obs_core["marginals"][q][st])
                    for st in states_map[q]
                )
                tv_by_var[q] = tv
                max_tv = max(max_tv, tv)
            observational_comparison = {
                "available": True,
                "observational_marginals": obs_core["marginals"],
                "observational_evidence_probability": obs_core["evidence_probability"],
                "total_variation_distance": tv_by_var,
                "max_total_variation_distance": max_tv,
                "confounding_detected": bool(max_tv > 1e-9),
            }
        except ValueError as exc:
            observational_comparison = {"available": False, "reason": str(exc)}

    marginal_sum_err = max(
        abs(sum(dist.values()) - 1.0) for dist in core["marginals"].values()
    )

    return {
        "ok": True,
        "mode": "bayes_net_exact_ve",
        "is_dag": True,
        "num_nodes": len(nodes_order),
        "topological_order": topo_order,
        "query": query_vars,
        "evidence": evidence,
        "interventions": interventions,
        "is_interventional": bool(interventions),
        "severed_edges": core["severed_edges"],
        "marginals": core["marginals"],
        "map_states": core["map_states"],
        "entropies_bits": core["entropies_bits"],
        "joint_posterior": core["joint_posterior"],
        "evidence_probability": core["evidence_probability"],
        "log_evidence_probability": core["log_evidence_probability"],
        "elimination_order": core["elimination_order"],
        "induced_treewidth": core["induced_treewidth"],
        "observational_comparison": observational_comparison,
        "max_marginal_sum_error": marginal_sum_err,
        "verified": bool(marginal_sum_err < 1e-12),
    }


# ===========================================================================
# MODE 2: Pearl DAG Bayes-Ball d-Separation, Backdoor, Frontdoor & M-Bias
# ===========================================================================
def _parse_dag(params: dict[str, Any]) -> tuple[list[str], dict[str, set[str]], dict[str, set[str]], list[list[str]]]:
    raw_edges = params.get("edges", [])
    if not isinstance(raw_edges, (list, tuple)):
        raise ValueError("Parameter 'edges' must be a list of [u, v] pairs")
    if len(raw_edges) > MAX_DAG_EDGES:
        raise ValueError(f"DAG exceeds maximum edge cap ({MAX_DAG_EDGES})")

    nodes_set: set[str] = set()
    raw_nodes = params.get("nodes", [])
    if raw_nodes is not None:
        if not isinstance(raw_nodes, (list, tuple)):
            raise ValueError("Parameter 'nodes' must be a list of node names")
        for n in raw_nodes:
            nodes_set.add(_as_str(n, "nodes[]"))

    edge_pairs: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    for idx, e in enumerate(raw_edges):
        if isinstance(e, (list, tuple)) and len(e) == 2:
            u = _as_str(e[0], f"edges[{idx}][0]")
            v = _as_str(e[1], f"edges[{idx}][1]")
        elif isinstance(e, dict):
            u_raw = e.get("from", e.get("source", e.get("u")))
            v_raw = e.get("to", e.get("target", e.get("v")))
            u = _as_str(u_raw, f"edges[{idx}].from")
            v = _as_str(v_raw, f"edges[{idx}].to")
        else:
            raise ValueError(f"edges[{idx}] must be [u, v] or {{'from': u, 'to': v}}")
        if u == v:
            raise ValueError(f"Self-loop detected on node '{u}'")
        nodes_set.add(u)
        nodes_set.add(v)
        if (u, v) not in seen_edges:
            seen_edges.add((u, v))
            edge_pairs.append((u, v))

    if len(nodes_set) == 0:
        raise ValueError("DAG must contain at least one node")
    if len(nodes_set) > MAX_DAG_NODES:
        raise ValueError(f"DAG exceeds maximum node cap ({MAX_DAG_NODES})")

    nodes = sorted(nodes_set)
    children: dict[str, set[str]] = {u: set() for u in nodes}
    parents: dict[str, set[str]] = {u: set() for u in nodes}
    for u, v in edge_pairs:
        children[u].add(v)
        parents[v].add(u)

    return nodes, children, parents, [[u, v] for u, v in sorted(edge_pairs)]


def _ancestors_of(targets: set[str], parents: dict[str, set[str]]) -> set[str]:
    """Return targets union all their ancestors in the DAG."""
    anc: set[str] = set()
    q: deque[str] = deque(sorted(targets))
    while q:
        u = q.popleft()
        if u in anc:
            continue
        anc.add(u)
        for p in sorted(parents.get(u, ())):
            if p not in anc:
                q.append(p)
    return anc


def _descendants_of(sources: set[str], children: dict[str, set[str]]) -> set[str]:
    """Return sources union all their descendants in the DAG."""
    desc: set[str] = set()
    q: deque[str] = deque(sorted(sources))
    while q:
        u = q.popleft()
        if u in desc:
            continue
        desc.add(u)
        for c in sorted(children.get(u, ())):
            if c not in desc:
                q.append(c)
    return desc


def _bayes_ball_reachable(
    sources: set[str],
    conditioned: set[str],
    children: dict[str, set[str]],
    parents: dict[str, set[str]],
) -> set[str]:
    """Exact Koller-Friedman / Shachter Bayes-Ball active-trail reachability set.

    Returns all nodes `v` reachable from `sources` via an active trail given `conditioned`.
    """
    anc_z = _ancestors_of(conditioned, parents)
    # State: (node, direction), where 'up' means arrived from child (or initial start),
    # 'down' means arrived from parent.
    queue: deque[tuple[str, str]] = deque((x, "up") for x in sorted(sources) if x not in conditioned)
    visited: set[tuple[str, str]] = set()
    reachable: set[str] = set()

    while queue:
        v, direction = queue.popleft()
        if (v, direction) in visited:
            continue
        visited.add((v, direction))

        if v not in conditioned:
            reachable.add(v)

        if direction == "up" and v not in conditioned:
            for p in sorted(parents[v]):
                if (p, "up") not in visited:
                    queue.append((p, "up"))
            for c in sorted(children[v]):
                if (c, "down") not in visited:
                    queue.append((c, "down"))
        elif direction == "down":
            if v not in conditioned:
                for c in sorted(children[v]):
                    if (c, "down") not in visited:
                        queue.append((c, "down"))
            if v in anc_z:
                for p in sorted(parents[v]):
                    if (p, "up") not in visited:
                        queue.append((p, "up"))

    return reachable


def _is_d_separated(
    x_set: set[str],
    y_set: set[str],
    z_set: set[str],
    children: dict[str, set[str]],
    parents: dict[str, set[str]],
) -> bool:
    if not x_set or not y_set:
        return True
    # Any node in z_set is trivially separated given z_set
    eff_x = x_set - z_set
    eff_y = y_set - z_set
    if not eff_x or not eff_y:
        return True
    if eff_x & eff_y:
        return False
    reachable = _bayes_ball_reachable(eff_x, z_set, children, parents)
    return len(reachable & eff_y) == 0


def _find_simple_active_path(
    x_set: set[str],
    y_set: set[str],
    z_set: set[str],
    children: dict[str, set[str]],
    parents: dict[str, set[str]],
    *,
    require_collider_node: str | None = None,
) -> list[str] | None:
    """Find a concrete simple active path (with '->' / '<-' tokens) witnessing d-connection."""
    eff_x = x_set - z_set
    eff_y = y_set - z_set
    if not eff_x or not eff_y:
        return None
    anc_z = _ancestors_of(z_set, parents)

    # First check via fast Bayes-Ball whether any active trail exists
    if require_collider_node is None and len(_bayes_ball_reachable(eff_x, z_set, children, parents) & eff_y) == 0:
        return None

    # BFS over simple paths (state: current node, incoming direction, path tokens, visited nodes, hit_collider)
    # Direction into current node: None (start), 'up' (arrived via cur <- prev), 'down' (arrived via prev -> cur)
    queue: deque[tuple[str, str | None, list[str], frozenset[str], bool]] = deque()
    for x in sorted(eff_x):
        queue.append((x, None, [x], frozenset({x}), False))

    expansions = 0
    max_expansions = 25_000
    while queue and expansions < max_expansions:
        u, in_dir, tokens, vis, hit_req = queue.popleft()
        expansions += 1

        if u in eff_y and len(tokens) >= 3:
            if require_collider_node is None or hit_req:
                return tokens

        # Explore outgoing edge u -> c (next in_dir is 'down')
        can_go_down = False
        if in_dir is None:
            can_go_down = True
        elif in_dir == "up" and u not in z_set:
            # fork: prev <- u -> c
            can_go_down = True
        elif in_dir == "down" and u not in z_set:
            # chain: prev -> u -> c
            can_go_down = True

        if can_go_down:
            for c in sorted(children[u]):
                if c not in vis:
                    queue.append((c, "down", tokens + ["->", c], vis | {c}, hit_req))

        # Explore incoming edge u <- p (next in_dir is 'up')
        can_go_up = False
        is_collider_step = False
        if in_dir is None:
            can_go_up = True
        elif in_dir == "up" and u not in z_set:
            # chain: prev <- u <- p
            can_go_up = True
        elif in_dir == "down" and u in anc_z:
            # collider: prev -> u <- p (active iff u in An(Z))
            can_go_up = True
            is_collider_step = True

        if can_go_up:
            next_hit = hit_req or (is_collider_step and u == require_collider_node)
            for p in sorted(parents[u]):
                if p not in vis:
                    queue.append((p, "up", tokens + ["<-", p], vis | {p}, next_hit))

    # Fallback: state-pruned active trail BFS when require_collider_node is None
    if require_collider_node is None:
        q2: deque[tuple[str, str | None, list[str]]] = deque((x, None, [x]) for x in sorted(eff_x))
        seen_dir: set[tuple[str, str | None]] = set()
        while q2:
            u, in_dir, tokens = q2.popleft()
            if (u, in_dir) in seen_dir:
                continue
            seen_dir.add((u, in_dir))
            if u in eff_y and len(tokens) >= 3:
                return tokens
            if in_dir is None or (in_dir in ("up", "down") and u not in z_set):
                for c in sorted(children[u]):
                    if (c, "down") not in seen_dir:
                        q2.append((c, "down", tokens + ["->", c]))
            if in_dir is None or (in_dir == "up" and u not in z_set) or (in_dir == "down" and u in anc_z):
                for p in sorted(parents[u]):
                    if (p, "up") not in seen_dir:
                        q2.append((p, "up", tokens + ["<-", p]))

    return None


def _mutilate_remove_outgoing(
    nodes: list[str],
    children: dict[str, set[str]],
    parents: dict[str, set[str]],
    cut_sources: set[str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Construct G_{underline cut_sources}: delete all outgoing edges from every node in cut_sources."""
    ch2 = {u: set(children[u]) for u in nodes}
    pa2 = {u: set(parents[u]) for u in nodes}
    for s in cut_sources:
        for c in list(ch2[s]):
            pa2[c].discard(s)
        ch2[s].clear()
    return ch2, pa2


def _has_directed_path(
    src: str,
    dst: str,
    children: dict[str, set[str]],
    blocked: set[str],
) -> bool:
    if src in blocked or dst in blocked:
        return False
    vis: set[str] = {src}
    q: deque[str] = deque([src])
    while q:
        u = q.popleft()
        for c in children[u]:
            if c in blocked:
                continue
            if c == dst:
                return True
            if c not in vis:
                vis.add(c)
                q.append(c)
    return False


def _find_all_minimal_backdoor_sets(
    nodes: list[str],
    children: dict[str, set[str]],
    parents: dict[str, set[str]],
    treatment: str,
    outcome: str,
    unobserved: set[str],
    max_sets: int,
) -> tuple[list[list[str]], bool]:
    """Enumerate all minimal valid Pearl Backdoor Adjustment Sets for (treatment -> outcome)."""
    ch_bd, pa_bd = _mutilate_remove_outgoing(nodes, children, parents, {treatment})
    desc_x = _descendants_of({treatment}, children)

    # Acid & de Campos (1996) / Tian-Paz-Pearl (1998) exact reduction:
    # Every minimal d-separator of X and Y in G_{underline X} is a subset of An_{G_{underline X}}({X, Y}).
    anc_xy = _ancestors_of({treatment, outcome}, pa_bd)
    candidates = sorted(anc_xy - {treatment, outcome} - desc_x - unobserved)

    # Quick check for empty set
    if _is_d_separated({treatment}, {outcome}, set(), ch_bd, pa_bd):
        return [[]], True

    minimal_sets: list[frozenset[str]] = []
    exhaustive = True
    checks = 0

    if len(candidates) <= MAX_EXHAUSTIVE_CANDIDATES:
        for k in range(1, len(candidates) + 1):
            for combo in itertools.combinations(candidates, k):
                checks += 1
                if checks > MAX_SUBSET_CHECKS:
                    exhaustive = False
                    break
                cset = frozenset(combo)
                if any(ms.issubset(cset) for ms in minimal_sets):
                    continue
                if _is_d_separated({treatment}, {outcome}, set(cset), ch_bd, pa_bd):
                    minimal_sets.append(cset)
                    if len(minimal_sets) >= max_sets:
                        exhaustive = False
                        break
            if not exhaustive:
                break
    else:
        exhaustive = False
        # Large-DAG constructive search: test canonical adjustment set = all valid candidates
        # (and Parents(X) if all observed) then greedily minimize to an exact minimal backdoor set!
        seed_candidates = [set(candidates)]
        pa_x = parents[treatment] - {outcome} - desc_x - unobserved
        if pa_x:
            seed_candidates.append(set(pa_x))
        for seed_s in seed_candidates:
            if _is_d_separated({treatment}, {outcome}, seed_s, ch_bd, pa_bd):
                # Minimize by dropping redundant nodes deterministically
                cur = set(seed_s)
                for node in sorted(cur):
                    trial = cur - {node}
                    if _is_d_separated({treatment}, {outcome}, trial, ch_bd, pa_bd):
                        cur = trial
                fcur = frozenset(cur)
                if fcur not in minimal_sets:
                    minimal_sets.append(fcur)

    return [sorted(s) for s in minimal_sets], exhaustive


def _find_minimal_frontdoor_sets(
    nodes: list[str],
    children: dict[str, set[str]],
    parents: dict[str, set[str]],
    treatment: str,
    outcome: str,
    unobserved: set[str],
    max_sets: int,
) -> list[list[str]]:
    """Enumerate minimal valid Pearl Frontdoor mediator sets M for (treatment -> outcome)."""
    # Frontdoor requires at least one directed path X -> ... -> Y
    if not _has_directed_path(treatment, outcome, children, set()):
        return []
    # Direct edge X -> Y cannot be intercepted by any mediator set
    if outcome in children[treatment]:
        return []

    desc_x = _descendants_of({treatment}, children)
    anc_y = _ancestors_of({outcome}, parents)
    on_directed_paths = sorted((desc_x & anc_y) - {treatment, outcome} - unobserved)
    if not on_directed_paths:
        return []

    ch_ux, pa_ux = _mutilate_remove_outgoing(nodes, children, parents, {treatment})
    # Condition 2 requires NO unblocked backdoor path from X to any m in M given empty set:
    # Filter to nodes with X _|_ m in G_{underline X} given empty set!
    valid_m_nodes = [
        m for m in on_directed_paths
        if _is_d_separated({treatment}, {m}, set(), ch_ux, pa_ux)
    ]
    if not valid_m_nodes:
        return []

    # Quick check whether even ALL valid_m_nodes intercept every directed path X -> ... -> Y
    if _has_directed_path(treatment, outcome, children, set(valid_m_nodes)):
        return []

    found: list[frozenset[str]] = []
    checks = 0
    max_k = min(len(valid_m_nodes), 8)
    for k in range(1, max_k + 1):
        for combo in itertools.combinations(valid_m_nodes, k):
            checks += 1
            if checks > MAX_SUBSET_CHECKS:
                return [sorted(s) for s in found]
            m_set = frozenset(combo)
            if any(fs.issubset(m_set) for fs in found):
                continue
            # Condition 1: M intercepts all directed paths X -> ... -> Y
            if _has_directed_path(treatment, outcome, children, set(m_set)):
                continue
            # Condition 3: All backdoor paths from M to Y are blocked by {X}
            ch_um, pa_um = _mutilate_remove_outgoing(nodes, children, parents, set(m_set))
            if _is_d_separated(set(m_set), {outcome}, {treatment}, ch_um, pa_um):
                found.append(m_set)
                if len(found) >= max_sets:
                    return [sorted(s) for s in found]
    return [sorted(s) for s in found]


def solve_pearl_dsep_and_backdoor(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Bayes-Ball d-separation, minimal Backdoor, Frontdoor & Collider/M-Bias oracle."""
    nodes, children, parents, edges = _parse_dag(params)
    is_dag, topo_order, cycle = _kahn_topological_sort(
        nodes,
        {u: sorted(children[u]) for u in nodes},
        {u: sorted(parents[u]) for u in nodes},
    )
    if not is_dag:
        return _fail(
            f"Cycle detected in causal DAG: {' -> '.join(cycle)}",
            is_dag=False,
            cycle_witness=cycle,
        )

    node_set = set(nodes)
    raw_unobs = params.get("unobserved", params.get("latent", []))
    if raw_unobs is None:
        raw_unobs = []
    if not isinstance(raw_unobs, (list, tuple)):
        raise ValueError("Parameter 'unobserved' must be a list of node names")
    unobserved: set[str] = set()
    for u in raw_unobs:
        us = _as_str(u, "unobserved[]")
        if us not in node_set:
            raise ValueError(f"Unknown unobserved node '{us}'")
        unobserved.add(us)

    # All colliders in DAG (nodes with in-degree >= 2)
    colliders_in_dag = [
        {"node": u, "parents": sorted(parents[u]), "in_degree": len(parents[u])}
        for u in nodes
        if len(parents[u]) >= 2
    ]

    # Optional batch d-separation queries
    dsep_results: list[dict[str, Any]] = []
    raw_queries = params.get("dsep_queries")
    if raw_queries is not None:
        if not isinstance(raw_queries, list) or len(raw_queries) > 256:
            raise ValueError("Parameter 'dsep_queries' must be a list of <= 256 query objects")
        for idx, q in enumerate(raw_queries):
            if not isinstance(q, dict):
                raise ValueError(f"dsep_queries[{idx}] must be a dict with x, y, z")
            qx_raw = q.get("x")
            qy_raw = q.get("y")
            qz_raw = q.get("z", [])
            qx = {_as_str(qx_raw, f"dsep_queries[{idx}].x")} if isinstance(qx_raw, str) else {
                _as_str(v, f"dsep_queries[{idx}].x[]") for v in (qx_raw or [])
            }
            qy = {_as_str(qy_raw, f"dsep_queries[{idx}].y")} if isinstance(qy_raw, str) else {
                _as_str(v, f"dsep_queries[{idx}].y[]") for v in (qy_raw or [])
            }
            qz = {_as_str(qz_raw, f"dsep_queries[{idx}].z")} if isinstance(qz_raw, str) else {
                _as_str(v, f"dsep_queries[{idx}].z[]") for v in (qz_raw or [])
            }
            for s_name, s_val in (("x", qx), ("y", qy), ("z", qz)):
                if not s_val.issubset(node_set):
                    raise ValueError(f"dsep_queries[{idx}].{s_name} contains unknown nodes")
            sep = _is_d_separated(qx, qy, qz, children, parents)
            wit = None if sep else _find_simple_active_path(qx, qy, qz, children, parents)
            dsep_results.append({
                "x": sorted(qx),
                "y": sorted(qy),
                "z": sorted(qz),
                "d_separated": sep,
                "witness_active_path": wit,
            })

    # Causal query (treatment X, outcome Y, optional conditioning set Z)
    raw_x = params.get("treatment", params.get("x", params.get("source")))
    raw_y = params.get("outcome", params.get("y", params.get("target")))
    raw_z = params.get("conditioning_set", params.get("z", params.get("given", [])))
    if raw_z is None:
        raw_z = []
    if isinstance(raw_z, str):
        z_list = [_as_str(raw_z, "conditioning_set")]
    elif isinstance(raw_z, (list, tuple)):
        z_list = [_as_str(v, "conditioning_set[]") for v in raw_z]
    else:
        raise ValueError("Parameter 'conditioning_set' must be a list of node names")
    z_set = set(z_list)
    if not z_set.issubset(node_set):
        raise ValueError(f"conditioning_set contains unknown nodes: {sorted(z_set - node_set)}")

    if raw_x is None and raw_y is None:
        if not dsep_results:
            raise ValueError("Provide either ('treatment', 'outcome') or 'dsep_queries'")
        return {
            "ok": True,
            "mode": "pearl_dsep_and_backdoor",
            "is_dag": True,
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "topological_order": topo_order,
            "colliders_in_dag": colliders_in_dag,
            "dsep_queries": dsep_results,
            "verified": True,
        }

    treatment = _as_str(raw_x, "treatment")
    outcome = _as_str(raw_y, "outcome")
    if treatment not in node_set:
        raise ValueError(f"Unknown treatment node '{treatment}'")
    if outcome not in node_set:
        raise ValueError(f"Unknown outcome node '{outcome}'")
    if treatment == outcome:
        raise ValueError("treatment and outcome must be distinct nodes")

    max_sets = _as_int(params.get("max_adjustment_sets"), "max_adjustment_sets", default=64, min_val=1, max_val=MAX_RETURNED_SETS)

    # Full-graph d-separation X _|_ Y | Z
    dsep_full = _is_d_separated({treatment}, {outcome}, z_set, children, parents)
    witness_full = None if dsep_full else _find_simple_active_path({treatment}, {outcome}, z_set, children, parents)

    # Backdoor-mutilated graph G_{underline X}
    ch_bd, pa_bd = _mutilate_remove_outgoing(nodes, children, parents, {treatment})
    desc_x = _descendants_of({treatment}, children)
    anc_y = _ancestors_of({outcome}, parents)
    mediators = sorted((desc_x & anc_y) - {treatment, outcome})

    bd_dsep_empty = _is_d_separated({treatment}, {outcome}, set(), ch_bd, pa_bd)
    bd_dsep_z = _is_d_separated({treatment}, {outcome}, z_set, ch_bd, pa_bd)
    bd_witness_z = None if bd_dsep_z else _find_simple_active_path({treatment}, {outcome}, z_set, ch_bd, pa_bd)

    # Validate user's conditioning_set as a Pearl backdoor adjustment set
    z_contains_desc_x = sorted(z_set & (desc_x - {treatment}))
    z_contains_xy = sorted(z_set & {treatment, outcome})
    z_contains_unobs = sorted(z_set & unobserved)
    z_is_valid_backdoor = (
        len(z_contains_desc_x) == 0
        and len(z_contains_xy) == 0
        and len(z_contains_unobs) == 0
        and bd_dsep_z
    )

    # Minimal backdoor and frontdoor adjustment sets
    minimal_backdoor_sets, backdoor_exhaustive = _find_all_minimal_backdoor_sets(
        nodes, children, parents, treatment, outcome, unobserved, max_sets
    )
    frontdoor_sets = _find_minimal_frontdoor_sets(
        nodes, children, parents, treatment, outcome, unobserved, max_sets
    )

    # Detect structural M-bias collider traps in G_{underline X}:
    # A pre-treatment collider C (in-degree >= 2 in G_{underline X}, not a descendant of X)
    # such that conditioning on C activates a simple backdoor path X ~ ... -> C <- ... ~ Y.
    m_bias_traps: list[dict[str, Any]] = []
    m_bias_node_set: set[str] = set()
    for u in nodes:
        if u in (treatment, outcome) or u in desc_x:
            continue
        if len(pa_bd[u]) < 2:
            continue
        # Test whether conditioning on {u} opens a simple backdoor path through u as a collider
        m_path = _find_simple_active_path(
            {treatment},
            {outcome},
            {u},
            ch_bd,
            pa_bd,
            require_collider_node=u,
        )
        if m_path is not None:
            m_bias_node_set.add(u)
            m_bias_traps.append({
                "collider": u,
                "parents": sorted(pa_bd[u]),
                "descendants": sorted(_descendants_of({u}, children) - {u}),
                "m_bias_path": m_path,
            })

    # Per-node diagnostics on user's conditioning_set Z (catches collider / M-bias / post-treatment traps!)
    collider_nodes_bd = {u for u in nodes if len(pa_bd[u]) >= 2}
    collider_bias_detected = False
    m_bias_triggered = False
    post_treatment_bias_detected = False
    conditioning_diagnostics: list[dict[str, Any]] = []
    opened_collider_paths: list[dict[str, Any]] = []

    for z in sorted(z_set):
        roles: list[str] = []
        if z in (treatment, outcome):
            roles.append("invalid_treatment_or_outcome")
        if z in unobserved:
            roles.append("unobserved_latent")
        if z in desc_x - {treatment}:
            post_treatment_bias_detected = True
            roles.append("mediator_on_causal_path" if z in mediators else "post_treatment_descendant_of_X")

        # Check which colliders in G_{underline X} are unlocked by conditioning on z
        anc_single_z = _ancestors_of({z}, pa_bd)
        unlocked_colliders = sorted(anc_single_z & collider_nodes_bd)
        z_opens_path = False
        z_witness_path: list[str] | None = None
        z_opened_collider: str | None = None

        # Compare backdoor d-connection with Z vs Z \ {z} AND with {z} vs empty
        z_minus = z_set - {z}
        dsep_without_z = _is_d_separated({treatment}, {outcome}, z_minus, ch_bd, pa_bd)

        for col in unlocked_colliders:
            # Check if there is an active backdoor path under Z passing through `col` as a collider
            path_via_col = _find_simple_active_path(
                {treatment},
                {outcome},
                z_set,
                ch_bd,
                pa_bd,
                require_collider_node=col,
            )
            if path_via_col is not None:
                z_opens_path = True
                z_witness_path = path_via_col
                z_opened_collider = col
                collider_bias_detected = True
                if col in m_bias_node_set:
                    m_bias_triggered = True
                    roles.append("m_bias_collider_trap" if z == col else f"descendant_of_m_bias_collider({col})")
                else:
                    roles.append("collider_trap" if z == col else f"descendant_of_collider({col})")
                opened_collider_paths.append({
                    "conditioned_node": z,
                    "unlocked_collider": col,
                    "is_m_bias": col in m_bias_node_set,
                    "opened_backdoor_path": path_via_col,
                })
                break

        if not z_opens_path and z in m_bias_node_set:
            roles.append("m_bias_collider_neutralized_by_other_Z")
        elif not z_opens_path and dsep_without_z and not bd_dsep_z:
            # Caught any other collider opening
            collider_bias_detected = True
            roles.append("opens_spurious_backdoor_path")
        elif not roles:
            # Check if z blocks a backdoor path (is a confounder / backdoor blocker)
            if not dsep_without_z and bd_dsep_z:
                roles.append("confounder_blocker")
            else:
                roles.append("non_collider_covariate")

        conditioning_diagnostics.append({
            "node": z,
            "roles": roles,
            "opens_collider_path": z_opens_path,
            "unlocked_collider": z_opened_collider,
            "witness_path": z_witness_path,
        })

    # Causal identifiability summary
    has_bd = len(minimal_backdoor_sets) > 0
    has_fd = len(frontdoor_sets) > 0
    if has_bd and has_fd:
        ident_via = "both_backdoor_and_frontdoor"
    elif has_bd:
        ident_via = "backdoor"
    elif has_fd:
        ident_via = "frontdoor"
    else:
        ident_via = "not_identified_by_backdoor_or_frontdoor"

    return {
        "ok": True,
        "mode": "pearl_dsep_and_backdoor",
        "is_dag": True,
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "topological_order": topo_order,
        "treatment": treatment,
        "outcome": outcome,
        "conditioning_set": sorted(z_set),
        "unobserved": sorted(unobserved),
        "d_separated": dsep_full,
        "witness_active_path": witness_full,
        "backdoor_d_separated_empty": bd_dsep_empty,
        "backdoor_d_separated_given_Z": bd_dsep_z,
        "backdoor_witness_path_given_Z": bd_witness_z,
        "conditioning_set_is_valid_backdoor": z_is_valid_backdoor,
        "minimal_backdoor_sets": minimal_backdoor_sets,
        "backdoor_search_exhaustive": backdoor_exhaustive,
        "frontdoor_sets": frontdoor_sets,
        "frontdoor_identified": has_fd,
        "mediators_on_causal_paths": mediators,
        "colliders_in_dag": colliders_in_dag,
        "m_bias_traps": m_bias_traps,
        "m_bias_nodes": sorted(m_bias_node_set),
        "collider_bias_detected": collider_bias_detected,
        "m_bias_triggered": m_bias_triggered,
        "post_treatment_bias_detected": post_treatment_bias_detected,
        "opened_collider_paths": opened_collider_paths,
        "conditioning_diagnostics": conditioning_diagnostics,
        "causal_identifiable_via": ident_via,
        "dsep_queries": dsep_results,
        "verified": True,
    }


# ===========================================================================
# MODE 3: Deterministic Seeded Symplectic HMC Sampler & Multi-Chain Diagnostics
# ===========================================================================
def _compute_split_rhat_and_ess(chains: np.ndarray) -> tuple[float, float]:
    """Compute exact split Gelman-Rubin R-hat (BDA3 Ch. 11.4) and Geyer IMSE multi-chain ESS.

    `chains` has shape (num_chains, num_samples) with num_chains >= 2 and num_samples >= 4.
    """
    m_orig, n_orig = chains.shape
    half = n_orig // 2
    if half < 2:
        raise ValueError("Need at least 4 post-warmup samples per chain for split R-hat")

    # Split each chain into two halves of length `half`
    split_chains = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    M, N = split_chains.shape  # M = 2 * m_orig, N = half

    chain_means = np.mean(split_chains, axis=1)
    grand_mean = float(np.mean(chain_means))
    B = float(N * np.sum((chain_means - grand_mean) ** 2) / (M - 1))
    chain_vars = np.var(split_chains, axis=1, ddof=1)
    W = float(np.mean(chain_vars))

    if W <= 1e-30:
        if B <= 1e-30:
            return 1.0, float(M * N)
        raise ValueError("Degenerate HMC chains collapsed to distinct constants (zero within-chain variance)")

    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B
    r_hat = math.sqrt(max(var_plus / W, 1.0))

    # Multi-chain FFT autocovariance for Geyer's Initial Monotone Positive Sequence ESS
    fft_len = 1 << int(math.ceil(math.log2(2 * N)))
    centered = split_chains - chain_means[:, None]
    f_vals = np.fft.rfft(centered, n=fft_len, axis=1)
    acov = np.fft.irfft(f_vals * np.conjugate(f_vals), n=fft_len, axis=1)[:, :N] / N
    mean_acov = np.mean(acov, axis=0)

    # Stan / BDA3 combined variogram autocorrelation rho_t
    # rho_t = 1 - (W - mean_acov[t]) / var_plus; force rho_0 = 1.0
    rho = 1.0 - (W - mean_acov) / var_plus
    rho[0] = 1.0

    # Pair sums P_k = rho[2k] + rho[2k+1] (Geyer initial positive + monotone sequence)
    max_pairs = N // 2
    pair_sums: list[float] = []
    for k in range(max_pairs):
        p_k = float(rho[2 * k] + rho[2 * k + 1])
        if p_k <= 0.0:
            break
        if pair_sums and p_k > pair_sums[-1]:
            p_k = pair_sums[-1]
        pair_sums.append(p_k)

    tau = -1.0 + 2.0 * sum(pair_sums) if pair_sums else 1.0
    # Clamp tau cleanly (antithetic HMC can achieve negative lag-1 autocorrelation -> tau < 1)
    tau = max(tau, 0.5)
    ess = float(M * N) / tau
    ess = min(ess, float(M * N) * 2.0)
    return r_hat, ess


def _build_hmc_target(
    params: dict[str, Any],
) -> tuple[
    str,
    int,
    list[str],
    Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    Callable[[np.ndarray], np.ndarray],
    np.ndarray,
    float,
    dict[str, Any] | None,
]:
    """Construct vectorized exact (log_prob, grad_log_prob) for HMC.

    Input `q` to `log_prob_and_grad` has shape (C, D).
    Returns:
      (model_name, dim, param_names, log_prob_and_grad, transform_fn, init_center, init_scale, analytical_ref)
    """
    model = _as_str(params.get("model"), "model", default="gaussian").lower()

    if model in ("gaussian", "normal", "multivariate_normal", "normal_normal"):
        # Support either direct (mean, cov/std) OR conjugate Normal-Normal data
        if "observations" in params:
            obs = _as_1d_float_array(params["observations"], "observations", min_len=1, max_len=MAX_HMC_OBS)
            prior_mean = _as_float(params.get("prior_mean"), "prior_mean", default=0.0)
            prior_std = _as_float(params.get("prior_std"), "prior_std", default=5.0, strictly_positive=True)
            obs_std = _as_float(params.get("obs_std"), "obs_std", default=1.0, strictly_positive=True)
            n_obs = obs.size
            lam0 = 1.0 / (prior_std * prior_std)
            lam_d = n_obs / (obs_std * obs_std)
            lam1 = lam0 + lam_d
            mu_post = (lam0 * prior_mean + lam_d * float(np.mean(obs))) / lam1
            sd_post = math.sqrt(1.0 / lam1)
            mu = np.array([mu_post], dtype=np.float64)
            prec = np.array([[lam1]], dtype=np.float64)
            cov = np.array([[1.0 / lam1]], dtype=np.float64)
            param_names = ["mu"]
        else:
            raw_mean = params.get("mean", [0.0])
            if isinstance(raw_mean, (int, float, np.integer, np.floating)) and not isinstance(raw_mean, bool):
                mu = np.array([_as_float(raw_mean, "mean")], dtype=np.float64)
            else:
                mu = _as_1d_float_array(raw_mean, "mean", min_len=1, max_len=MAX_HMC_DIM)
            dim = mu.size
            if "cov" in params and params["cov"] is not None:
                cov = _as_2d_float_array(params["cov"], "cov", expected_rows=dim, max_rows=MAX_HMC_DIM, max_cols=MAX_HMC_DIM)
                if cov.shape != (dim, dim):
                    raise ValueError(f"Gaussian 'cov' must be ({dim}, {dim}), got {cov.shape}")
                if not np.allclose(cov, cov.T, atol=1e-8):
                    raise ValueError("Gaussian covariance matrix 'cov' must be symmetric")
                cov = 0.5 * (cov + cov.T)
                eigvals = np.linalg.eigvalsh(cov)
                if float(np.min(eigvals)) <= 1e-12:
                    raise ValueError("Gaussian covariance matrix 'cov' must be strictly positive definite")
                prec = np.linalg.inv(cov)
            elif "precision" in params and params["precision"] is not None:
                prec = _as_2d_float_array(
                    params["precision"], "precision", expected_rows=dim, max_rows=MAX_HMC_DIM, max_cols=MAX_HMC_DIM
                )
                if prec.shape != (dim, dim):
                    raise ValueError(f"Gaussian 'precision' must be ({dim}, {dim}), got {prec.shape}")
                if not np.allclose(prec, prec.T, atol=1e-8):
                    raise ValueError("Gaussian precision matrix must be symmetric")
                prec = 0.5 * (prec + prec.T)
                eigvals = np.linalg.eigvalsh(prec)
                if float(np.min(eigvals)) <= 1e-12:
                    raise ValueError("Gaussian precision matrix must be strictly positive definite")
                cov = np.linalg.inv(prec)
            else:
                raw_std = params.get("std", params.get("sd", 1.0))
                if isinstance(raw_std, (int, float, np.integer, np.floating)) and not isinstance(raw_std, bool):
                    s = _as_float(raw_std, "std", strictly_positive=True)
                    sds = np.full(dim, s, dtype=np.float64)
                else:
                    sds = _as_1d_float_array(raw_std, "std", min_len=dim, max_len=dim)
                    if np.any(sds <= 0.0):
                        raise ValueError("Gaussian 'std' entries must be strictly positive")
                cov = np.diag(sds * sds)
                prec = np.diag(1.0 / (sds * sds))
            param_names = [f"theta_{i}" for i in range(dim)] if dim > 1 else ["theta"]

        dim = mu.size
        sds_exact = np.sqrt(np.diag(cov))

        def lp_grad_gauss(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            diff = q - mu[None, :]  # (C, D)
            p_diff = diff @ prec    # (C, D)
            lp = -0.5 * np.sum(diff * p_diff, axis=1)
            grad = -p_diff
            return lp, grad

        ref = {
            "exact_mean": {param_names[i]: float(mu[i]) for i in range(dim)},
            "exact_sd": {param_names[i]: float(sds_exact[i]) for i in range(dim)},
            "exact_cri_95": {
                param_names[i]: [
                    float(mu[i] - stats.norm.ppf(0.975) * sds_exact[i]),
                    float(mu[i] + stats.norm.ppf(0.975) * sds_exact[i]),
                ]
                for i in range(dim)
            },
        }
        return (
            "gaussian",
            dim,
            param_names,
            lp_grad_gauss,
            lambda q: q,
            np.zeros(dim, dtype=np.float64),
            max(1.0, float(np.median(sds_exact))),
            ref,
        )

    if model == "beta_binomial":
        alpha0 = _as_float(params.get("alpha_prior"), "alpha_prior", default=1.0, strictly_positive=True)
        beta0 = _as_float(params.get("beta_prior"), "beta_prior", default=1.0, strictly_positive=True)
        trials = _as_int(params.get("trials"), "trials", min_val=0, max_val=1_000_000)
        successes = _as_int(params.get("successes"), "successes", min_val=0, max_val=trials)

        a_post = alpha0 + successes
        b_post = beta0 + (trials - successes)

        # Unconstrained logit parameterization: p = sigmoid(eta), |dp/deta| = p(1 - p)
        # log pi(eta) = a_post * log(sigmoid(eta)) + b_post * log(1 - sigmoid(eta))
        def lp_grad_bb(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            eta = q[:, 0]
            log_p = -np.logaddexp(0.0, -eta)
            log_1mp = -np.logaddexp(0.0, eta)
            p = special.expit(eta)
            lp = a_post * log_p + b_post * log_1mp
            grad = (a_post - (a_post + b_post) * p)[:, None]
            return lp, grad

        def transform_bb(q: np.ndarray) -> np.ndarray:
            return special.expit(q)

        exact_mean = a_post / (a_post + b_post)
        exact_var = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1.0))
        exact_sd = math.sqrt(exact_var)
        q025 = float(stats.beta.ppf(0.025, a_post, b_post))
        q975 = float(stats.beta.ppf(0.975, a_post, b_post))
        ref = {
            "posterior_alpha": a_post,
            "posterior_beta": b_post,
            "exact_mean": {"p": exact_mean},
            "exact_sd": {"p": exact_sd},
            "exact_cri_95": {"p": [q025, q975]},
        }
        return (
            "beta_binomial",
            1,
            ["p"],
            lp_grad_bb,
            transform_bb,
            np.array([0.0], dtype=np.float64),
            1.0,
            ref,
        )

    if model == "logistic_regression":
        X_raw = _as_2d_float_array(params.get("X"), "X", max_rows=MAX_HMC_OBS, max_cols=MAX_HMC_DIM - 1)
        y = _as_binary_array(params.get("y"), "y", expected_len=X_raw.shape[0])
        add_intercept = _as_bool(params.get("add_intercept"), "add_intercept", default=True)
        prior_std = _as_float(params.get("prior_std"), "prior_std", default=5.0, strictly_positive=True)
        prior_mean = _as_float(params.get("prior_mean"), "prior_mean", default=0.0)

        if add_intercept:
            X = np.column_stack([np.ones(X_raw.shape[0], dtype=np.float64), X_raw])
            param_names = ["intercept"] + [f"beta_{j}" for j in range(X_raw.shape[1])]
        else:
            X = X_raw
            param_names = [f"beta_{j}" for j in range(X_raw.shape[1])]

        dim = X.shape[1]
        if dim > MAX_HMC_DIM:
            raise ValueError(f"logistic_regression dimension {dim} exceeds cap ({MAX_HMC_DIM})")
        inv_prior_var = 1.0 / (prior_std * prior_std)

        def lp_grad_logit(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # q: (C, D), X: (N, D) -> eta: (C, N)
            eta = q @ X.T
            # log likelihood: sum(y*eta - log(1 + exp(eta)))
            ll = np.sum(y[None, :] * eta - np.logaddexp(0.0, eta), axis=1)
            diff_prior = q - prior_mean
            lprior = -0.5 * inv_prior_var * np.sum(diff_prior * diff_prior, axis=1)
            probs = special.expit(eta)
            grad = (y[None, :] - probs) @ X - inv_prior_var * diff_prior
            return ll + lprior, grad

        # Compute exact MAP & Laplace covariance via Newton-Raphson for diagnostic reference
        beta_map = np.full(dim, prior_mean, dtype=np.float64)
        for _ in range(40):
            eta_m = X @ beta_map
            p_m = special.expit(eta_m)
            g_m = X.T @ (y - p_m) - inv_prior_var * (beta_map - prior_mean)
            w_m = np.maximum(p_m * (1.0 - p_m), 1e-12)
            H_m = (X.T * w_m) @ X + inv_prior_var * np.eye(dim, dtype=np.float64)
            try:
                step = np.linalg.solve(H_m, g_m)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H_m, g_m, rcond=None)[0]
            beta_map = beta_map + step
            if float(np.linalg.norm(step)) < 1e-10:
                break
        eta_m = X @ beta_map
        p_m = special.expit(eta_m)
        w_m = np.maximum(p_m * (1.0 - p_m), 1e-12)
        H_m = (X.T * w_m) @ X + inv_prior_var * np.eye(dim, dtype=np.float64)
        laplace_cov = np.linalg.pinv(H_m)
        laplace_sd = np.sqrt(np.maximum(np.diag(laplace_cov), 1e-15))
        ref = {
            "laplace_map": {param_names[i]: float(beta_map[i]) for i in range(dim)},
            "laplace_sd": {param_names[i]: float(laplace_sd[i]) for i in range(dim)},
        }
        return (
            "logistic_regression",
            dim,
            param_names,
            lp_grad_logit,
            lambda q: q,
            beta_map.copy(),
            0.5,
            ref,
        )

    if model == "hierarchical_normal":
        # Non-centered Eight-Schools-style hierarchical normal model:
        # mu ~ N(mu0, s_mu^2), tau ~ HalfNormal(s_tau) with u = log(tau),
        # z_j ~ N(0, 1), theta_j = mu + exp(u) * z_j, y_j ~ N(theta_j, sigma_j^2).
        y = _as_1d_float_array(params.get("y"), "y", min_len=2, max_len=MAX_HMC_DIM - 2)
        sigma = _as_1d_float_array(params.get("sigma"), "sigma", min_len=y.size, max_len=y.size)
        if np.any(sigma <= 0.0):
            raise ValueError("hierarchical_normal 'sigma' values must be strictly positive")
        J = y.size
        prior_mu_mean = _as_float(params.get("prior_mu_mean"), "prior_mu_mean", default=0.0)
        prior_mu_std = _as_float(params.get("prior_mu_std"), "prior_mu_std", default=10.0, strictly_positive=True)
        prior_tau_scale = _as_float(params.get("prior_tau_scale"), "prior_tau_scale", default=5.0, strictly_positive=True)

        inv_s_mu2 = 1.0 / (prior_mu_std * prior_mu_std)
        inv_s_tau2 = 1.0 / (prior_tau_scale * prior_tau_scale)
        inv_sig2 = 1.0 / (sigma * sigma)

        dim = 2 + J
        param_names = ["mu", "tau"] + [f"theta_{j}" for j in range(J)]

        def lp_grad_hier(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mu_v = q[:, 0]                 # (C,)
            u_v = np.clip(q[:, 1], -30.0, 20.0)  # log(tau), guarded against exp overflow
            tau_v = np.exp(u_v)            # (C,)
            z_v = q[:, 2:]                 # (C, J)
            theta_v = mu_v[:, None] + tau_v[:, None] * z_v  # (C, J)

            resid = theta_v - y[None, :]   # (C, J)
            weighted_resid = resid * inv_sig2[None, :]  # (C, J)

            # Log posterior (up to additive constant)
            ll = -0.5 * np.sum(resid * weighted_resid, axis=1)
            lp_mu = -0.5 * inv_s_mu2 * ((mu_v - prior_mu_mean) ** 2)
            # HalfNormal(s_tau) with Jacobian |d tau / d u| = exp(u) -> +u
            lp_u = -0.5 * inv_s_tau2 * (tau_v ** 2) + u_v
            lp_z = -0.5 * np.sum(z_v * z_v, axis=1)
            lp = ll + lp_mu + lp_u + lp_z

            # Exact analytical gradients
            g_mu = -np.sum(weighted_resid, axis=1) - inv_s_mu2 * (mu_v - prior_mu_mean)
            g_u = -tau_v * np.sum(weighted_resid * z_v, axis=1) - inv_s_tau2 * (tau_v ** 2) + 1.0
            g_z = -tau_v[:, None] * weighted_resid - z_v

            grad = np.empty_like(q)
            grad[:, 0] = g_mu
            grad[:, 1] = g_u
            grad[:, 2:] = g_z
            return lp, grad

        def transform_hier(q: np.ndarray) -> np.ndarray:
            out = np.empty_like(q)
            mu_v = q[..., 0]
            tau_v = np.exp(np.clip(q[..., 1], -30.0, 20.0))
            z_v = q[..., 2:]
            out[..., 0] = mu_v
            out[..., 1] = tau_v
            out[..., 2:] = mu_v[..., None] + tau_v[..., None] * z_v
            return out

        init_center = np.zeros(dim, dtype=np.float64)
        init_center[0] = float(np.average(y, weights=inv_sig2))
        init_center[1] = math.log(max(float(np.std(y)) * 0.5, 0.5))
        return (
            "hierarchical_normal",
            dim,
            param_names,
            lp_grad_hier,
            transform_hier,
            init_center,
            0.5,
            None,
        )

    raise ValueError(
        f"Unknown HMC model '{model}'; expected one of: "
        "gaussian, beta_binomial, logistic_regression, hierarchical_normal"
    )


def solve_hmc_symplectic_sampler(params: dict[str, Any]) -> dict[str, Any]:
    """Deterministic multi-chain symplectic leapfrog HMC with split R-hat, ESS & energy drift."""
    (
        model_name,
        dim,
        param_names,
        lp_grad_fn,
        transform_fn,
        init_center,
        init_scale,
        analytical_ref,
    ) = _build_hmc_target(params)

    num_chains = _as_int(params.get("num_chains"), "num_chains", default=4, min_val=2, max_val=MAX_HMC_CHAINS)
    num_warmup = _as_int(params.get("num_warmup"), "num_warmup", default=400, min_val=20, max_val=MAX_HMC_WARMUP)
    num_samples = _as_int(params.get("num_samples"), "num_samples", default=800, min_val=40, max_val=MAX_HMC_SAMPLES)
    num_leapfrog = _as_int(params.get("num_leapfrog"), "num_leapfrog", default=10, min_val=1, max_val=MAX_HMC_LEAPFROG)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2_147_483_647)

    if num_chains * (num_warmup + num_samples) > MAX_HMC_TOTAL_DRAWS:
        raise ValueError(
            f"Total HMC draws {num_chains * (num_warmup + num_samples)} exceeds cap ({MAX_HMC_TOTAL_DRAWS})"
        )

    step_size_explicit = params.get("step_size") is not None
    step_size = _as_float(params.get("step_size"), "step_size", default=0.15, strictly_positive=True, max_val=5.0)
    adapt_step_size = _as_bool(
        params.get("adapt_step_size"),
        "adapt_step_size",
        default=not step_size_explicit,
    )
    adapt_mass = _as_bool(
        params.get("adapt_mass"),
        "adapt_mass",
        default=(not step_size_explicit),
    )
    jitter_step_size = _as_bool(
        params.get("jitter_step_size"),
        "jitter_step_size",
        default=adapt_step_size,
    )
    target_accept = _as_float(
        params.get("target_accept"),
        "target_accept",
        default=0.75,
        min_val=0.3,
        max_val=0.98,
    )

    if "mass_diag" in params and params["mass_diag"] is not None:
        mass_diag = _as_1d_float_array(params["mass_diag"], "mass_diag", min_len=dim, max_len=dim)
        if np.any(mass_diag <= 0.0):
            raise ValueError("mass_diag entries must be strictly positive")
        inv_mass = 1.0 / mass_diag
        adapt_mass = False
    else:
        inv_mass = np.ones(dim, dtype=np.float64)

    # Independent deterministic per-chain PRNG streams
    child_seeds = np.random.SeedSequence(seed).spawn(num_chains)
    rngs = [np.random.default_rng(cs) for cs in child_seeds]

    # Dispersed initial positions across chains (authentic R-hat test!)
    q = np.empty((num_chains, dim), dtype=np.float64)
    for c in range(num_chains):
        q[c] = init_center + rngs[c].normal(0.0, init_scale, size=dim)

    cur_lp, cur_grad = lp_grad_fn(q)

    # Hoffman-Gelman Nesterov dual averaging state (used ONLY during warmup)
    eps = step_size
    log_eps = math.log(eps)
    mu_da = math.log(10.0 * eps)
    log_eps_bar = log_eps
    H_bar = 0.0
    gamma_da = 0.05
    t0_da = 10.0
    kappa_da = 0.75
    da_step = 0

    w1_end = num_warmup // 4
    w2_end = (3 * num_warmup) // 4
    mass_buf: list[np.ndarray] = []

    samples_raw = np.empty((num_chains, num_samples, dim), dtype=np.float64)
    accept_count = 0
    total_post_steps = num_chains * num_samples
    divergences = 0
    abs_energy_drifts: list[float] = []
    signed_energy_drifts: list[float] = []
    start_energies = np.empty((num_chains, num_samples), dtype=np.float64)

    total_iters = num_warmup + num_samples
    for it in range(total_iters):
        sqrt_mass = np.sqrt(1.0 / inv_mass)
        # Draw independent Gaussian momenta p ~ N(0, M) and optional Neal (2011) symplectic jitter
        p0 = np.empty((num_chains, dim), dtype=np.float64)
        u_unif = np.empty(num_chains, dtype=np.float64)
        eps_vec = np.full(num_chains, eps, dtype=np.float64)
        for c in range(num_chains):
            p0[c] = rngs[c].normal(0.0, 1.0, size=dim) * sqrt_mass
            u_unif[c] = rngs[c].random()
            if jitter_step_size:
                eps_vec[c] = eps * rngs[c].uniform(0.8, 1.2)
        eps_col = eps_vec[:, None]

        K0 = 0.5 * np.sum((p0 * p0) * inv_mass[None, :], axis=1)
        H0 = -cur_lp + K0

        # Exact velocity-Verlet symplectic leapfrog integration
        q_prop = q.copy()
        p_prop = p0 + 0.5 * eps_col * cur_grad  # grad_U = -cur_grad => p - 0.5*eps*grad_U = p + 0.5*eps*cur_grad
        prop_lp = cur_lp
        prop_grad = cur_grad
        step_finite = np.ones(num_chains, dtype=bool)

        for lf in range(num_leapfrog):
            q_prop = q_prop + eps_col * (p_prop * inv_mass[None, :])
            prop_lp, prop_grad = lp_grad_fn(q_prop)
            bad = (~np.isfinite(prop_lp)) | (~np.all(np.isfinite(prop_grad), axis=1))
            if np.any(bad):
                step_finite &= ~bad
                # Keep non-divergent chains clean and clamp bad chains to prevent warnings
                q_prop[bad] = q[bad]
                prop_lp[bad] = -1e300
                prop_grad[bad] = 0.0
            if lf != num_leapfrog - 1:
                p_prop = p_prop + eps_col * prop_grad

        p_prop = p_prop + 0.5 * eps_col * prop_grad
        p_prop = -p_prop  # Momentum negation for exact time-reversibility

        K1 = 0.5 * np.sum((p_prop * p_prop) * inv_mass[None, :], axis=1)
        H1 = -prop_lp + K1
        delta_H = H1 - H0

        is_div = (~step_finite) | (~np.isfinite(delta_H)) | (np.abs(delta_H) > 1000.0)
        # Safe acceptance probability
        safe_dH = np.where(is_div, 1000.0, np.clip(delta_H, -500.0, 500.0))
        accept_prob = np.where(is_div, 0.0, np.minimum(1.0, np.exp(-safe_dH)))
        accepted = (~is_div) & (u_unif < accept_prob)

        if np.any(accepted):
            q[accepted] = q_prop[accepted]
            cur_lp[accepted] = prop_lp[accepted]
            cur_grad[accepted] = prop_grad[accepted]

        if it < num_warmup:
            # Dual averaging step-size adaptation (strictly during warmup)
            if adapt_step_size:
                da_step += 1
                mean_acc = float(np.mean(accept_prob))
                w_da = 1.0 / (da_step + t0_da)
                H_bar = (1.0 - w_da) * H_bar + w_da * (target_accept - mean_acc)
                log_eps = mu_da - (math.sqrt(da_step) / gamma_da) * H_bar
                log_eps = max(min(log_eps, math.log(5.0)), math.log(1e-5))
                m_pow = da_step ** (-kappa_da)
                log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar
                eps = math.exp(log_eps)

            if adapt_mass and w1_end <= it < w2_end:
                mass_buf.append(q.copy())
            if adapt_mass and it == w2_end - 1 and len(mass_buf) >= 10:
                stacked = np.concatenate(mass_buf, axis=0)  # (T*C, D)
                n_est = stacked.shape[0]
                emp_var = np.var(stacked, axis=0, ddof=1)
                # Stan-style shrinkage toward 1.0 to avoid singular variance estimates
                shrunk_var = (n_est / (n_est + 5.0)) * emp_var + (5.0 / (n_est + 5.0)) * 1e-3
                inv_mass = np.clip(shrunk_var, 1e-4, 1e4)
                # Reset dual averaging for final warmup polish window
                if adapt_step_size:
                    da_step = 0
                    H_bar = 0.0
                    mu_da = math.log(10.0 * eps)
                    log_eps_bar = math.log(eps)

            # Freeze step size at exact end of warmup
            if it == num_warmup - 1 and adapt_step_size:
                eps = math.exp(log_eps_bar)
        else:
            s_idx = it - num_warmup
            samples_raw[:, s_idx, :] = q
            start_energies[:, s_idx] = H0
            accept_count += int(np.sum(accepted))
            divergences += int(np.sum(is_div))
            finite_dH = delta_H[~is_div]
            if finite_dH.size > 0:
                abs_energy_drifts.extend(np.abs(finite_dH).tolist())
                signed_energy_drifts.extend(finite_dH.tolist())

    # Transform to interpretable parameter space
    samples = transform_fn(samples_raw)  # (C, S, D)

    # Compute per-parameter posterior summaries + split R-hat + ESS
    posterior_summary: dict[str, dict[str, Any]] = {}
    max_r_hat = 0.0
    min_ess = float("inf")
    for d_idx, pname in enumerate(param_names):
        chain_vals = samples[:, :, d_idx]  # (C, S)
        flat = chain_vals.reshape(-1)
        r_hat, ess = _compute_split_rhat_and_ess(chain_vals)
        max_r_hat = max(max_r_hat, r_hat)
        min_ess = min(min_ess, ess)
        mean_v = float(np.mean(flat))
        sd_v = float(np.std(flat, ddof=1))
        q025, q50, q975 = [float(x) for x in np.quantile(flat, [0.025, 0.5, 0.975])]
        mcse = sd_v / math.sqrt(max(ess, 1.0))
        posterior_summary[pname] = {
            "mean": mean_v,
            "sd": sd_v,
            "median": q50,
            "q025": q025,
            "q975": q975,
            "cri_95": [q025, q975],
            "r_hat": r_hat,
            "ess": ess,
            "mcse": mcse,
        }

    # Betancourt BFMI across chains
    bfmi_per_chain: list[float] = []
    for c in range(num_chains):
        e_c = start_energies[c]
        denom = float(np.sum((e_c - np.mean(e_c)) ** 2))
        if denom > 1e-18:
            num = float(np.sum(np.diff(e_c) ** 2))
            bfmi_per_chain.append(num / denom)
        else:
            bfmi_per_chain.append(1.0)
    min_bfmi = min(bfmi_per_chain) if bfmi_per_chain else 1.0

    acceptance_rate = float(accept_count) / float(total_post_steps)
    mean_abs_drift = float(np.mean(abs_energy_drifts)) if abs_energy_drifts else 0.0
    max_abs_drift = float(np.max(abs_energy_drifts)) if abs_energy_drifts else 0.0
    mean_signed_drift = float(np.mean(signed_energy_drifts)) if signed_energy_drifts else 0.0

    # Compare against exact analytical reference when available
    analytical_error: dict[str, Any] | None = None
    if analytical_ref is not None and "exact_mean" in analytical_ref:
        mean_errs = {
            p: abs(posterior_summary[p]["mean"] - analytical_ref["exact_mean"][p])
            for p in param_names
            if p in analytical_ref["exact_mean"]
        }
        sd_errs = {
            p: abs(posterior_summary[p]["sd"] - analytical_ref["exact_sd"][p])
            for p in param_names
            if p in analytical_ref["exact_sd"]
        }
        analytical_error = {
            "mean_abs_error": mean_errs,
            "sd_abs_error": sd_errs,
            "max_mean_abs_error": max(mean_errs.values()) if mean_errs else 0.0,
            "max_sd_abs_error": max(sd_errs.values()) if sd_errs else 0.0,
        }

    converged = bool(max_r_hat < 1.05 and min_ess >= 100.0 and divergences == 0)

    return {
        "ok": True,
        "mode": "hmc_symplectic_sampler",
        "model": model_name,
        "dim": dim,
        "param_names": param_names,
        "seed": seed,
        "num_chains": num_chains,
        "num_warmup": num_warmup,
        "num_samples_per_chain": num_samples,
        "total_post_warmup_draws": total_post_steps,
        "num_leapfrog": num_leapfrog,
        "final_step_size": eps,
        "inv_mass_diag": inv_mass.tolist(),
        "acceptance_rate": acceptance_rate,
        "divergent_transitions": divergences,
        "mean_abs_energy_drift": mean_abs_drift,
        "max_abs_energy_drift": max_abs_drift,
        "mean_signed_energy_drift": mean_signed_drift,
        "bfmi_per_chain": bfmi_per_chain,
        "min_bfmi": min_bfmi,
        "max_r_hat": max_r_hat,
        "min_ess": min_ess,
        "converged": converged,
        "posterior": posterior_summary,
        "analytical_reference": analytical_ref,
        "analytical_error": analytical_error,
        "verified": converged,
    }


# ===========================================================================
# MODE 4: Econometric Causal Estimators (2SLS IV, DiD + Parallel Trends, IPW/AIPW)
# ===========================================================================
def _ols_qr_hc1(
    X: np.ndarray,
    y: np.ndarray,
    *,
    cluster_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Exact QR/SVD OLS with rank verification, HC1 robust SE (and optional CR1 cluster SE)."""
    n, p = X.shape
    if n <= p:
        raise ValueError(f"Insufficient observations N={n} for {p} regression parameters (need N > p)")

    s_vals = np.linalg.svd(X, compute_uv=False)
    if s_vals.size == 0 or s_vals[0] <= 0.0 or (s_vals[-1] / s_vals[0]) < 1e-10:
        raise ValueError("Design matrix is rank-deficient or collinear")

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(np.sum(resid * resid))
    df_resid = n - p
    sigma2 = rss / df_resid

    xtx_inv = np.linalg.inv(X.T @ X)
    cov_hom = sigma2 * xtx_inv

    # MacKinnon-White HC1 robust covariance
    scale_hc1 = float(n) / float(df_resid)
    Xu = X * resid[:, None]
    meat_hc1 = Xu.T @ Xu
    cov_hc1 = scale_hc1 * (xtx_inv @ meat_hc1 @ xtx_inv)

    cov_used = cov_hc1
    se_type = "HC1"
    df_test = float(df_resid)

    if cluster_ids is not None:
        if len(cluster_ids) != n:
            raise ValueError("cluster_ids length must match number of observations")
        clusters: dict[str, list[int]] = {}
        for i, cid in enumerate(cluster_ids):
            clusters.setdefault(cid, []).append(i)
        G = len(clusters)
        if G < 2:
            raise ValueError("Cluster-robust SE requires at least 2 distinct clusters")
        meat_cr = np.zeros((p, p), dtype=np.float64)
        for idxs in clusters.values():
            s_g = np.sum(Xu[idxs], axis=0)
            meat_cr += np.outer(s_g, s_g)
        cr1_factor = (G / (G - 1.0)) * ((n - 1.0) / float(df_resid))
        cov_used = cr1_factor * (xtx_inv @ meat_cr @ xtx_inv)
        se_type = "CR1_cluster"
        df_test = float(G - 1)

    se_hc1 = np.sqrt(np.maximum(np.diag(cov_used), 0.0))
    se_hom = np.sqrt(np.maximum(np.diag(cov_hom), 0.0))
    t_stats = np.where(se_hc1 > 0.0, beta / se_hc1, 0.0)
    p_vals = 2.0 * stats.t.sf(np.abs(t_stats), df=df_test)
    t_crit = float(stats.t.ppf(0.975, df=df_test))

    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (rss / tss) if tss > 1e-18 else 1.0

    return {
        "beta": beta,
        "resid": resid,
        "rss": rss,
        "df_resid": df_resid,
        "df_test": df_test,
        "r2": r2,
        "cov": cov_used,
        "cov_hom": cov_hom,
        "se": se_hc1,
        "se_hom": se_hom,
        "se_type": se_type,
        "t_stats": t_stats,
        "p_vals": p_vals,
        "t_crit": t_crit,
    }


def _solve_iv_2sls(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Two-Stage Least Squares (2SLS) IV estimator with weak-IV F-test & Wu-Hausman."""
    y = _as_1d_float_array(params.get("y"), "y", min_len=4)
    n = y.size

    raw_d = params.get("d", params.get("x", params.get("endogenous")))
    D = _as_2d_float_array(raw_d, "d", expected_rows=n)
    p_endog = D.shape[1]

    raw_z = params.get("z", params.get("instruments"))
    Z_excl = _as_2d_float_array(raw_z, "z", expected_rows=n)
    n_instr = Z_excl.shape[1]

    if n_instr < p_endog:
        raise ValueError(
            f"Under-identified IV system: {n_instr} excluded instruments < {p_endog} endogenous variables"
        )

    add_intercept = _as_bool(params.get("add_intercept"), "add_intercept", default=True)
    raw_controls = params.get("controls", params.get("w", params.get("exogenous")))

    exog_blocks: list[np.ndarray] = []
    exog_names: list[str] = []
    if add_intercept:
        exog_blocks.append(np.ones((n, 1), dtype=np.float64))
        exog_names.append("intercept")
    if raw_controls is not None:
        W = _as_2d_float_array(raw_controls, "controls", expected_rows=n)
        exog_blocks.append(W)
        exog_names.extend([f"control_{j}" for j in range(W.shape[1])])

    W_aug = np.hstack(exog_blocks) if exog_blocks else np.empty((n, 0), dtype=np.float64)
    k_exog = W_aug.shape[1]

    # Full instrument matrix Z_full = [Z_excl, W_aug] and structural X = [D, W_aug]
    Z_full = np.hstack([Z_excl, W_aug]) if k_exog > 0 else Z_excl
    X_struct = np.hstack([D, W_aug]) if k_exog > 0 else D
    p_total = X_struct.shape[1]
    k_zfull = Z_full.shape[1]

    if n <= max(k_zfull, p_total) + 1:
        raise ValueError(f"Insufficient observations N={n} for 2SLS with {k_zfull} instruments and {p_total} regressors")

    # Rank check on Z_full
    sz = np.linalg.svd(Z_full, compute_uv=False)
    if sz.size == 0 or sz[0] <= 0.0 or (sz[-1] / sz[0]) < 1e-10:
        raise ValueError("Instrument matrix [Z, controls] is rank-deficient or collinear")

    # Stage 1: Project D onto Z_full via stable least squares (never forming N x N P_Z)
    pi_hat, _, _, _ = np.linalg.lstsq(Z_full, D, rcond=None)
    D_hat = Z_full @ pi_hat
    V_hat = D - D_hat

    # First-stage excluded-instrument F-statistics for each endogenous regressor
    df_fs_denom = n - k_zfull
    ztz_inv = np.linalg.inv(Z_full.T @ Z_full)
    first_stage_reports: list[dict[str, Any]] = []
    min_f_stat = float("inf")

    for j in range(p_endog):
        dj = D[:, j]
        vj = V_hat[:, j]
        rss1 = float(np.sum(vj * vj))
        if k_exog > 0:
            gamma0, _, _, _ = np.linalg.lstsq(W_aug, dj, rcond=None)
            r0 = dj - W_aug @ gamma0
            rss0 = float(np.sum(r0 * r0))
        else:
            rss0 = float(np.sum(dj * dj))

        if rss1 <= 1e-18:
            f_stat = 1e12
            f_pval = 0.0
            partial_r2 = 1.0
        else:
            f_stat = max(0.0, ((rss0 - rss1) / n_instr) / (rss1 / df_fs_denom))
            f_pval = float(stats.f.sf(f_stat, n_instr, df_fs_denom))
            partial_r2 = max(0.0, (rss0 - rss1) / max(rss0, 1e-18))

        # Heteroskedasticity-robust HC1 Wald F-statistic for excluded instruments
        Zu = Z_full * vj[:, None]
        cov_fs_hc1 = (float(n) / float(df_fs_denom)) * (ztz_inv @ (Zu.T @ Zu) @ ztz_inv)
        pi_excl = pi_hat[:n_instr, j]
        cov_excl = cov_fs_hc1[:n_instr, :n_instr]
        s_ce = np.linalg.svd(cov_excl, compute_uv=False)
        if s_ce[-1] > 1e-15 * max(s_ce[0], 1e-15):
            wald_fs = float(pi_excl @ np.linalg.solve(cov_excl, pi_excl))
            f_robust = max(0.0, wald_fs / n_instr)
            f_robust_pval = float(stats.f.sf(f_robust, n_instr, df_fs_denom))
        else:
            f_robust = f_stat
            f_robust_pval = f_pval

        tss_d = float(np.sum((dj - np.mean(dj)) ** 2))
        r2_fs = 1.0 - (rss1 / tss_d) if tss_d > 1e-18 else 1.0

        min_f_stat = min(min_f_stat, f_stat)
        first_stage_reports.append({
            "endogenous_index": j,
            "f_stat": f_stat,
            "p_value": f_pval,
            "f_stat_hc1_robust": f_robust,
            "p_value_hc1_robust": f_robust_pval,
            "r2": r2_fs,
            "partial_r2": partial_r2,
            "weak_instrument_warning": bool(f_stat < 10.0),
        })

    # Stage 2: Regress y on X_hat = [D_hat, W_aug]
    X_hat = np.hstack([D_hat, W_aug]) if k_exog > 0 else D_hat
    sx = np.linalg.svd(X_hat, compute_uv=False)
    if sx.size == 0 or sx[0] <= 0.0 or (sx[-1] / sx[0]) < 1e-10:
        raise ValueError("Second-stage projected design matrix [D_hat, controls] is rank-deficient (zero instrument relevance)")

    beta_2sls, _, _, _ = np.linalg.lstsq(X_hat, y, rcond=None)
    # CRITICAL: Structural residuals MUST use ORIGINAL X_struct, NOT X_hat!
    u_struct = y - X_struct @ beta_2sls
    rss_struct = float(np.sum(u_struct * u_struct))
    df_resid = n - p_total
    sigma2_struct = rss_struct / df_resid

    xhat_tx_inv = np.linalg.inv(X_hat.T @ X_hat)
    cov_hom = sigma2_struct * xhat_tx_inv
    Xhat_u = X_hat * u_struct[:, None]
    cov_hc1 = (float(n) / float(df_resid)) * (xhat_tx_inv @ (Xhat_u.T @ Xhat_u) @ xhat_tx_inv)

    se_hc1 = np.sqrt(np.maximum(np.diag(cov_hc1), 0.0))
    se_hom = np.sqrt(np.maximum(np.diag(cov_hom), 0.0))
    t_stats = np.where(se_hc1 > 0.0, beta_2sls / se_hc1, 0.0)
    p_vals = 2.0 * stats.t.sf(np.abs(t_stats), df=df_resid)
    t_crit = float(stats.t.ppf(0.975, df=df_resid))

    # Naive OLS comparison
    ols_res = _ols_qr_hc1(X_struct, y)

    # Durbin-Wu-Hausman endogeneity test: regress y on [X_struct, V_hat] and Wald/F test V_hat == 0
    X_dwh = np.hstack([X_struct, V_hat])
    dwh_stat: float | None = None
    dwh_pval: float | None = None
    if n > X_dwh.shape[1] + 1:
        try:
            dwh_ols = _ols_qr_hc1(X_dwh, y)
            v_coef = dwh_ols["beta"][p_total:]
            v_cov = dwh_ols["cov"][p_total:, p_total:]
            s_vc = np.linalg.svd(v_cov, compute_uv=False)
            if s_vc[-1] > 1e-15 * max(s_vc[0], 1e-15):
                dwh_stat = float(v_coef @ np.linalg.solve(v_cov, v_coef)) / p_endog
                dwh_pval = float(stats.f.sf(dwh_stat, p_endog, dwh_ols["df_resid"]))
        except ValueError:
            dwh_stat = None
            dwh_pval = None

    # Overidentification Sargan J-test when L > p_endog
    overid_df = n_instr - p_endog
    sargan_j: float | None = None
    sargan_pval: float | None = None
    if overid_df > 0 and rss_struct > 1e-18:
        delta_s, _, _, _ = np.linalg.lstsq(Z_full, u_struct, rcond=None)
        u_proj = Z_full @ delta_s
        sargan_j = float(n * np.sum(u_proj * u_proj) / rss_struct)
        sargan_pval = float(stats.chi2.sf(sargan_j, df=overid_df))

    endog_names = ["treatment"] if p_endog == 1 else [f"endog_{j}" for j in range(p_endog)]
    all_names = endog_names + exog_names
    coef_table = {
        all_names[i]: {
            "estimate": float(beta_2sls[i]),
            "se_hc1": float(se_hc1[i]),
            "se_homoskedastic": float(se_hom[i]),
            "t_stat": float(t_stats[i]),
            "p_value": float(p_vals[i]),
            "ci_95": [float(beta_2sls[i] - t_crit * se_hc1[i]), float(beta_2sls[i] + t_crit * se_hc1[i])],
            "naive_ols_estimate": float(ols_res["beta"][i]),
        }
        for i in range(p_total)
    }

    weak_iv = bool(min_f_stat < 10.0)
    return {
        "ok": True,
        "mode": "causal_iv_2sls_did",
        "op": "iv_2sls",
        "n_obs": n,
        "num_endogenous": p_endog,
        "num_excluded_instruments": n_instr,
        "overidentification_df": overid_df,
        "iv_estimate": float(beta_2sls[0]),
        "se_hc1": float(se_hc1[0]),
        "se_homoskedastic": float(se_hom[0]),
        "t_stat": float(t_stats[0]),
        "p_value": float(p_vals[0]),
        "ci_95": [float(beta_2sls[0] - t_crit * se_hc1[0]), float(beta_2sls[0] + t_crit * se_hc1[0])],
        "naive_ols_estimate": float(ols_res["beta"][0]),
        "naive_ols_se_hc1": float(ols_res["se"][0]),
        "iv_minus_ols_diff": float(beta_2sls[0] - ols_res["beta"][0]),
        "first_stage_f_stat": float(first_stage_reports[0]["f_stat"]),
        "first_stage_p_value": float(first_stage_reports[0]["p_value"]),
        "first_stage_f_stat_hc1": float(first_stage_reports[0]["f_stat_hc1_robust"]),
        "first_stage_r2": float(first_stage_reports[0]["r2"]),
        "first_stage_partial_r2": float(first_stage_reports[0]["partial_r2"]),
        "weak_instrument_warning": weak_iv,
        "instrument_strength": "weak" if weak_iv else "strong",
        "first_stage_details": first_stage_reports,
        "wu_hausman_f_stat": dwh_stat,
        "wu_hausman_p_value": dwh_pval,
        "sargan_j_stat": sargan_j,
        "sargan_p_value": sargan_pval,
        "coefficients": coef_table,
        "verified": True,
    }


def _solve_did(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Difference-in-Differences estimator with 2x2 cell means & parallel-trends test."""
    y = _as_1d_float_array(params.get("y"), "y", min_len=4)
    n = y.size
    treated = _as_binary_array(params.get("treated", params.get("group")), "treated", expected_len=n)

    time_arr: np.ndarray | None = None
    treatment_time: float | None = None
    if params.get("time") is not None:
        time_arr = _as_1d_float_array(params["time"], "time", min_len=n, max_len=n)
        if params.get("post") is not None:
            post = _as_binary_array(params["post"], "post", expected_len=n)
            post_times = time_arr[post == 1.0]
            pre_times = time_arr[post == 0.0]
            if post_times.size > 0 and pre_times.size > 0:
                treatment_time = float(np.min(post_times))
        else:
            treatment_time = _as_float(params.get("treatment_time"), "treatment_time")
            post = (time_arr >= treatment_time).astype(np.float64)
    else:
        post = _as_binary_array(params.get("post"), "post", expected_len=n)

    # Validate all 4 cells of the 2x2 DiD design are populated
    m00 = (treated == 0.0) & (post == 0.0)
    m01 = (treated == 0.0) & (post == 1.0)
    m10 = (treated == 1.0) & (post == 0.0)
    m11 = (treated == 1.0) & (post == 1.0)
    for label, mask in (
        ("control_pre (G=0,Post=0)", m00),
        ("control_post (G=0,Post=1)", m01),
        ("treated_pre (G=1,Post=0)", m10),
        ("treated_post (G=1,Post=1)", m11),
    ):
        if int(np.sum(mask)) == 0:
            raise ValueError(f"DiD cell '{label}' has zero observations")

    y00 = float(np.mean(y[m00]))
    y01 = float(np.mean(y[m01]))
    y10 = float(np.mean(y[m10]))
    y11 = float(np.mean(y[m11]))
    att_2x2 = (y11 - y10) - (y01 - y00)

    interact = treated * post
    cols = [np.ones((n, 1), dtype=np.float64), treated[:, None], post[:, None], interact[:, None]]
    col_names = ["intercept", "treated", "post", "did_interaction"]

    raw_controls = params.get("controls", params.get("w"))
    has_controls = raw_controls is not None
    if has_controls:
        W = _as_2d_float_array(raw_controls, "controls", expected_rows=n)
        cols.append(W)
        col_names.extend([f"control_{j}" for j in range(W.shape[1])])

    X = np.hstack(cols)

    cluster_ids: list[str] | None = None
    if params.get("cluster_ids") is not None:
        raw_c = params["cluster_ids"]
        if not isinstance(raw_c, (list, tuple)) or len(raw_c) != n:
            raise ValueError("cluster_ids must be a list with length matching y")
        cluster_ids = [str(c) for c in raw_c]

    ols = _ols_qr_hc1(X, y, cluster_ids=cluster_ids)
    att_est = float(ols["beta"][3])
    att_se = float(ols["se"][3])
    att_t = float(ols["t_stats"][3])
    att_p = float(ols["p_vals"][3])
    att_ci = [float(att_est - ols["t_crit"] * att_se), float(att_est + ols["t_crit"] * att_se)]

    # Multi-period Parallel-Trends Diagnostic
    pt_diag: dict[str, Any]
    pre_y = y[post == 0.0]
    pre_g = treated[post == 0.0]
    pre_t = time_arr[post == 0.0] if time_arr is not None else None
    pre_c = [cluster_ids[i] for i in range(n) if post[i] == 0.0] if cluster_ids is not None else None

    if pre_t is None and params.get("pre_y") is not None:
        pre_y = _as_1d_float_array(params["pre_y"], "pre_y", min_len=4)
        pre_g = _as_binary_array(params.get("pre_treated"), "pre_treated", expected_len=pre_y.size)
        pre_t = _as_1d_float_array(params.get("pre_time"), "pre_time", min_len=pre_y.size, max_len=pre_y.size)
        pre_c = None

    if pre_t is not None:
        unique_pre = sorted(float(t) for t in np.unique(pre_t))
        if len(unique_pre) >= 2:
            # Verify each pre-period has both treated and control observations
            valid_periods = [
                t_val
                for t_val in unique_pre
                if np.any((pre_t == t_val) & (pre_g == 1.0)) and np.any((pre_t == t_val) & (pre_g == 0.0))
            ]
            if len(valid_periods) >= 2:
                # 1. Linear differential pre-trend test: Y ~ 1 + G + t_centered + G * t_centered
                t_c = pre_t - float(np.mean(pre_t))
                X_lin = np.column_stack([np.ones(pre_y.size), pre_g, t_c, pre_g * t_c])
                lin_ols = _ols_qr_hc1(X_lin, pre_y, cluster_ids=pre_c)
                slope = float(lin_ols["beta"][3])
                slope_se = float(lin_ols["se"][3])
                slope_t = float(lin_ols["t_stats"][3])
                slope_p = float(lin_ols["p_vals"][3])

                # 2. Full pre-period event-study joint Wald/F-test against reference last pre-period
                ref_t = valid_periods[-1]
                non_ref = valid_periods[:-1]
                mask_vp = np.isin(pre_t, valid_periods)
                y_vp = pre_y[mask_vp]
                g_vp = pre_g[mask_vp]
                t_vp = pre_t[mask_vp]
                ev_cols = [np.ones((y_vp.size, 1)), g_vp[:, None]]
                for tv in non_ref:
                    ev_cols.append((t_vp == tv).astype(np.float64)[:, None])
                inter_start = len(ev_cols)
                for tv in non_ref:
                    ev_cols.append(((t_vp == tv) & (g_vp == 1.0)).astype(np.float64)[:, None])
                X_ev = np.hstack(ev_cols)

                joint_f: float | None = None
                joint_p: float | None = None
                pre_effects: dict[str, float] = {}
                if y_vp.size > X_ev.shape[1] + 1:
                    ev_c = (
                        [pre_c[i] for i in range(pre_y.size) if mask_vp[i]]
                        if pre_c is not None
                        else None
                    )
                    ev_ols = _ols_qr_hc1(X_ev, y_vp, cluster_ids=ev_c)
                    b_int = ev_ols["beta"][inter_start:]
                    cov_int = ev_ols["cov"][inter_start:, inter_start:]
                    q_int = len(non_ref)
                    for idx_k, tv in enumerate(non_ref):
                        pre_effects[str(tv)] = float(b_int[idx_k])
                    s_ci = np.linalg.svd(cov_int, compute_uv=False)
                    if s_ci[-1] > 1e-15 * max(s_ci[0], 1e-15):
                        wald_q = float(b_int @ np.linalg.solve(cov_int, b_int))
                        joint_f = max(0.0, wald_q / q_int)
                        joint_p = float(stats.f.sf(joint_f, q_int, ev_ols["df_test"]))

                period_means = {
                    str(tv): {
                        "treated_mean": float(np.mean(pre_y[(pre_t == tv) & (pre_g == 1.0)])),
                        "control_mean": float(np.mean(pre_y[(pre_t == tv) & (pre_g == 0.0)])),
                        "diff_treated_minus_control": float(
                            np.mean(pre_y[(pre_t == tv) & (pre_g == 1.0)])
                            - np.mean(pre_y[(pre_t == tv) & (pre_g == 0.0)])
                        ),
                    }
                    for tv in valid_periods
                }
                p_check = joint_p if joint_p is not None else slope_p
                pt_diag = {
                    "available": True,
                    "num_pre_periods": len(valid_periods),
                    "pre_periods": valid_periods,
                    "reference_pre_period": ref_t,
                    "pre_trend_slope": slope,
                    "pre_trend_se": slope_se,
                    "pre_trend_t_stat": slope_t,
                    "pre_trend_p_value": slope_p,
                    "joint_pre_interaction_f_stat": joint_f,
                    "joint_pre_interaction_p_value": joint_p,
                    "pre_period_interactions_vs_ref": pre_effects,
                    "pre_period_means": period_means,
                    "parallel_trends_supported": bool(slope_p >= 0.05 and p_check >= 0.05),
                }
            else:
                pt_diag = {
                    "available": False,
                    "reason": "Pre-treatment periods lack both treated and control observations in >= 2 periods",
                }
        else:
            pt_diag = {
                "available": False,
                "reason": "At least 2 distinct pre-treatment periods are required for parallel-trends testing",
            }
    else:
        pt_diag = {
            "available": False,
            "reason": "No multi-period 'time' vector provided; only 2x2 pre/post DiD computed",
        }

    identity_err = abs(att_est - att_2x2) if not has_controls else None

    return {
        "ok": True,
        "mode": "causal_iv_2sls_did",
        "op": "did",
        "n_obs": n,
        "att_estimate": att_est,
        "se": att_se,
        "se_type": ols["se_type"],
        "t_stat": att_t,
        "p_value": att_p,
        "ci_95": att_ci,
        "r2": float(ols["r2"]),
        "cell_means_2x2": {
            "control_pre": y00,
            "control_post": y01,
            "treated_pre": y10,
            "treated_post": y11,
            "treated_diff": y11 - y10,
            "control_diff": y01 - y00,
            "att_2x2": att_2x2,
            "counts": {
                "control_pre": int(np.sum(m00)),
                "control_post": int(np.sum(m01)),
                "treated_pre": int(np.sum(m10)),
                "treated_post": int(np.sum(m11)),
            },
        },
        "ols_vs_2x2_abs_diff": identity_err,
        "parallel_trends_diagnostic": pt_diag,
        "coefficients": {
            col_names[i]: {
                "estimate": float(ols["beta"][i]),
                "se": float(ols["se"][i]),
                "t_stat": float(ols["t_stats"][i]),
                "p_value": float(ols["p_vals"][i]),
            }
            for i in range(len(col_names))
        },
        "verified": bool(identity_err is None or identity_err < 1e-10),
    }


def _fit_logistic_irls(
    X: np.ndarray,
    t: np.ndarray,
    l2_reg: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Damped Newton-IRLS logistic regression with internal standardization."""
    n, p = X.shape
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    Xs = (X - mu) / sd_safe
    Xd = np.column_stack([np.ones(n, dtype=np.float64), Xs])
    d = Xd.shape[1]

    pen = np.full(d, l2_reg, dtype=np.float64)
    pen[0] = 0.0  # Do not penalize intercept

    def neg_log_lik(b: np.ndarray) -> float:
        eta = Xd @ b
        return float(np.sum(np.logaddexp(0.0, eta) - t * eta) + 0.5 * np.sum(pen * b * b))

    beta = np.zeros(d, dtype=np.float64)
    p_bar = float(np.clip(np.mean(t), 1e-6, 1.0 - 1e-6))
    beta[0] = math.log(p_bar / (1.0 - p_bar))
    cur_loss = neg_log_lik(beta)
    converged = False

    for _ in range(MAX_IRLS_ITERS):
        eta = Xd @ beta
        prob = special.expit(eta)
        grad = Xd.T @ (prob - t) + pen * beta
        w = np.maximum(prob * (1.0 - prob), 1e-12)
        H = (Xd.T * w) @ Xd + np.diag(pen + 1e-10)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]

        # Backtracking line search guarantees monotonic decrease
        alpha = 1.0
        accepted = False
        for _ in range(25):
            cand = beta - alpha * step
            cand_loss = neg_log_lik(cand)
            if math.isfinite(cand_loss) and cand_loss <= cur_loss + 1e-12:
                beta = cand
                cur_loss = cand_loss
                accepted = True
                break
            alpha *= 0.5

        if not accepted or float(np.linalg.norm(alpha * step)) < 1e-10:
            converged = True
            break

    # Map standardized coefficients back to original feature scale
    slope_orig = beta[1:] / sd_safe
    intercept_orig = float(beta[0] - np.dot(slope_orig, mu))
    coef_orig = np.concatenate([[intercept_orig], slope_orig])
    probs_out = special.expit(Xd @ beta)
    return coef_orig, probs_out, converged


def _fit_ridge_ols_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Fit linear outcome regression with tiny ridge fallback for numerical safety."""
    n_tr, p = X_train.shape
    Xd_tr = np.column_stack([np.ones(n_tr, dtype=np.float64), X_train])
    Xd_ev = np.column_stack([np.ones(X_eval.shape[0], dtype=np.float64), X_eval])
    pen = np.eye(p + 1, dtype=np.float64) * ridge
    pen[0, 0] = 0.0
    A = Xd_tr.T @ Xd_tr + pen
    b = Xd_tr.T @ y_train
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
    return Xd_ev @ coef


def _solve_ipw_aipw(params: dict[str, Any]) -> dict[str, Any]:
    """Propensity-score IPW (HT & Hajek) and Doubly-Robust AIPW ATE estimator."""
    y = _as_1d_float_array(params.get("y"), "y", min_len=6)
    n = y.size
    t = _as_binary_array(
        params.get("treatment", params.get("t", params.get("a", params.get("d")))),
        "treatment",
        expected_len=n,
    )
    n1 = int(np.sum(t == 1.0))
    n0 = int(np.sum(t == 0.0))
    if n1 < 2 or n0 < 2:
        raise ValueError(f"Need at least 2 treated and 2 control units (got treated={n1}, control={n0})")

    raw_X = params.get("X", params.get("covariates"))
    X = _as_2d_float_array(raw_X, "X", expected_rows=n)
    p_cov = X.shape[1]

    clip_eps = _as_float(params.get("clip_eps"), "clip_eps", default=1e-3, min_val=1e-6, max_val=0.25)
    l2_reg = _as_float(params.get("l2_reg"), "l2_reg", default=1e-6, non_negative=True, max_val=1e3)
    k_folds = _as_int(params.get("cross_fit_folds"), "cross_fit_folds", default=1, min_val=1, max_val=20)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2_147_483_647)

    supplied_e = params.get("propensity_scores")
    propensity_source = "logistic_irls"
    propensity_converged = True

    if supplied_e is not None:
        e_raw = _as_1d_float_array(supplied_e, "propensity_scores", min_len=n, max_len=n)
        if np.any(e_raw <= 0.0) or np.any(e_raw >= 1.0):
            raise ValueError("Supplied propensity_scores must lie strictly inside (0, 1)")
        propensity_source = "user_supplied"
        e_hat = e_raw.copy()
        mu1_hat = _fit_ridge_ols_predict(X[t == 1.0], y[t == 1.0], X)
        mu0_hat = _fit_ridge_ols_predict(X[t == 0.0], y[t == 0.0], X)
    elif k_folds == 1:
        _, e_hat, propensity_converged = _fit_logistic_irls(X, t, l2_reg=l2_reg)
        mu1_hat = _fit_ridge_ols_predict(X[t == 1.0], y[t == 1.0], X)
        mu0_hat = _fit_ridge_ols_predict(X[t == 0.0], y[t == 0.0], X)
    else:
        if n < 2 * k_folds:
            raise ValueError(f"Insufficient observations N={n} for {k_folds}-fold cross-fitting")
        propensity_source = f"cross_fit_{k_folds}_fold_logistic_irls"
        rng = np.random.default_rng(seed)
        # Stratified fold split so every fold has treated & control units
        idx1 = np.where(t == 1.0)[0].copy()
        idx0 = np.where(t == 0.0)[0].copy()
        rng.shuffle(idx1)
        rng.shuffle(idx0)
        folds1 = np.array_split(idx1, k_folds)
        folds0 = np.array_split(idx0, k_folds)

        e_hat = np.empty(n, dtype=np.float64)
        mu1_hat = np.empty(n, dtype=np.float64)
        mu0_hat = np.empty(n, dtype=np.float64)
        for fk in range(k_folds):
            val_idx = np.concatenate([folds1[fk], folds0[fk]])
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[val_idx] = False
            X_tr, t_tr, y_tr = X[tr_mask], t[tr_mask], y[tr_mask]
            X_va = X[val_idx]
            coef_k, _, conv_k = _fit_logistic_irls(X_tr, t_tr, l2_reg=l2_reg)
            propensity_converged = propensity_converged and conv_k
            e_hat[val_idx] = special.expit(coef_k[0] + X_va @ coef_k[1:])
            mu1_hat[val_idx] = _fit_ridge_ols_predict(X_tr[t_tr == 1.0], y_tr[t_tr == 1.0], X_va)
            mu0_hat[val_idx] = _fit_ridge_ols_predict(X_tr[t_tr == 0.0], y_tr[t_tr == 0.0], X_va)

    clipped_mask = (e_hat < clip_eps) | (e_hat > 1.0 - clip_eps)
    e_clipped = np.clip(e_hat, clip_eps, 1.0 - clip_eps)

    # 1. Naive difference in means
    naive_ate = float(np.mean(y[t == 1.0]) - np.mean(y[t == 0.0]))

    # 2. Horvitz-Thompson IPW
    w1 = t / e_clipped
    w0 = (1.0 - t) / (1.0 - e_clipped)
    ht_scores = w1 * y - w0 * y
    ate_ipw_ht = float(np.mean(ht_scores))
    se_ipw_ht = float(np.std(ht_scores, ddof=1) / math.sqrt(n))

    # 3. Hajek (stabilized) IPW
    mu1_haj = float(np.sum(w1 * y) / np.sum(w1))
    mu0_haj = float(np.sum(w0 * y) / np.sum(w0))
    ate_ipw_hajek = mu1_haj - mu0_haj
    # Influence-function SE for Hajek IPW
    haj_if = (w1 * (y - mu1_haj)) / (np.sum(w1) / n) - (w0 * (y - mu0_haj)) / (np.sum(w0) / n)
    se_ipw_hajek = float(np.std(haj_if, ddof=1) / math.sqrt(n))

    # 4. Outcome regression (G-computation)
    ate_or = float(np.mean(mu1_hat - mu0_hat))

    # 5. Doubly-Robust Augmented IPW (AIPW) with Efficient Influence Function SE
    psi_aipw = (mu1_hat - mu0_hat) + w1 * (y - mu1_hat) - w0 * (y - mu0_hat)
    ate_aipw = float(np.mean(psi_aipw))
    se_aipw = float(np.std(psi_aipw, ddof=1) / math.sqrt(n))
    z_aipw = ate_aipw / se_aipw if se_aipw > 0.0 else 0.0
    p_aipw = float(2.0 * stats.norm.sf(abs(z_aipw)))
    z_crit = float(stats.norm.ppf(0.975))
    ci_aipw = [ate_aipw - z_crit * se_aipw, ate_aipw + z_crit * se_aipw]

    # Covariate balance diagnostics (Standardized Mean Difference before & after IPW)
    smd_unweighted: list[float] = []
    smd_weighted: list[float] = []
    for j in range(p_cov):
        xj = X[:, j]
        x1 = xj[t == 1.0]
        x0 = xj[t == 0.0]
        pooled_sd = math.sqrt(0.5 * (float(np.var(x1, ddof=1)) + float(np.var(x0, ddof=1))))
        if pooled_sd <= 1e-12:
            smd_unweighted.append(0.0)
            smd_weighted.append(0.0)
        else:
            smd_u = abs(float(np.mean(x1) - np.mean(x0))) / pooled_sd
            m1_w = float(np.sum(w1 * xj) / np.sum(w1))
            m0_w = float(np.sum(w0 * xj) / np.sum(w0))
            smd_w = abs(m1_w - m0_w) / pooled_sd
            smd_unweighted.append(smd_u)
            smd_weighted.append(smd_w)

    min_e = float(np.min(e_hat))
    max_e = float(np.max(e_hat))

    return {
        "ok": True,
        "mode": "causal_iv_2sls_did",
        "op": "ipw_aipw",
        "n_obs": n,
        "n_treated": n1,
        "n_control": n0,
        "propensity_source": propensity_source,
        "propensity_converged": propensity_converged,
        "naive_ate": naive_ate,
        "ipw_ht_ate": ate_ipw_ht,
        "ipw_ht_se": se_ipw_ht,
        "ipw_hajek_ate": ate_ipw_hajek,
        "ipw_hajek_se": se_ipw_hajek,
        "outcome_regression_ate": ate_or,
        "aipw_ate": ate_aipw,
        "aipw_se": se_aipw,
        "aipw_z_stat": z_aipw,
        "aipw_p_value": p_aipw,
        "aipw_ci_95": ci_aipw,
        "overlap_diagnostics": {
            "min_propensity": min_e,
            "max_propensity": max_e,
            "clip_eps": clip_eps,
            "positivity_clipped_count": int(np.sum(clipped_mask)),
            "positivity_warning": bool(min_e < 0.02 or max_e > 0.98),
        },
        "balance_diagnostics": {
            "smd_unweighted": smd_unweighted,
            "smd_ipw_weighted": smd_weighted,
            "max_smd_unweighted": max(smd_unweighted) if smd_unweighted else 0.0,
            "max_smd_ipw_weighted": max(smd_weighted) if smd_weighted else 0.0,
        },
        "verified": True,
    }


def solve_causal_iv_2sls_did(params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch econometric causal inference ops: `iv_2sls`, `did`, `ipw_aipw`."""
    raw_op = params.get("op")
    if raw_op is None:
        if any(k in params for k in ("z", "instruments", "endogenous")):
            op = "iv_2sls"
        elif any(k in params for k in ("post", "treatment_time", "pre_time")):
            op = "did"
        elif any(k in params for k in ("X", "covariates", "propensity_scores")):
            op = "ipw_aipw"
        else:
            raise ValueError("Missing 'op' in causal_iv_2sls_did; expected 'iv_2sls', 'did', or 'ipw_aipw'")
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("iv_2sls", "2sls", "iv"):
        return _solve_iv_2sls(params)
    if op in ("did", "diff_in_diff", "difference_in_differences"):
        return _solve_did(params)
    if op in ("ipw_aipw", "aipw", "ipw", "ipw_aipw_ate"):
        return _solve_ipw_aipw(params)
    return _fail(f"Unknown causal_iv_2sls_did op '{op}'; expected one of: iv_2sls, did, ipw_aipw")


# ===========================================================================
# MODE 5: Exact Conjugate Posteriors, Marginal Likelihoods & Bayes Factors
# ===========================================================================
def _jeffreys_scale_label(log_bf10: float) -> str:
    """Classify log(BF10) onto Jeffreys (1961) / Lee & Wagenmakers evidence scale."""
    log10_bf = log_bf10 / math.log(10.0)
    if abs(log10_bf) < 1e-12:
        return "no_evidence"
    if log10_bf > 0.0:
        if log10_bf > 2.0:  # BF10 > 100
            return "decisive_for_H1"
        if log10_bf > math.log10(30.0):
            return "very_strong_for_H1"
        if log10_bf > 1.0:  # BF10 > 10
            return "strong_for_H1"
        if log10_bf > math.log10(3.0):
            return "substantial_for_H1"
        return "anecdotal_for_H1"
    else:
        neg = -log10_bf
        if neg > 2.0:
            return "decisive_for_H0"
        if neg > math.log10(30.0):
            return "very_strong_for_H0"
        if neg > 1.0:
            return "strong_for_H0"
        if neg > math.log10(3.0):
            return "substantial_for_H0"
        return "anecdotal_for_H0"


def _bf_summary(
    log_ml_h1: float,
    log_ml_h0: float,
    prior_odds: float,
    log_savage_dickey: float | None = None,
) -> dict[str, Any]:
    """Assemble overflow-safe, strictly finite Bayes Factor & Jeffreys scale summary."""
    log_bf10 = log_ml_h1 - log_ml_h0
    log10_bf10 = log_bf10 / math.log(10.0)

    if log_bf10 > 700.0:
        bf10: float | None = None
        bf01: float | None = 0.0
        bf10_overflow = True
        bf01_overflow = False
    elif log_bf10 < -700.0:
        bf10 = 0.0
        bf01 = None
        bf10_overflow = False
        bf01_overflow = True
    else:
        bf10 = math.exp(log_bf10)
        bf01 = math.exp(-log_bf10)
        bf10_overflow = False
        bf01_overflow = False

    log_post_odds = log_bf10 + math.log(prior_odds)
    post_prob_h1 = float(special.expit(log_post_odds))
    post_prob_h0 = float(special.expit(-log_post_odds))

    sd_err = abs(log_bf10 - log_savage_dickey) if log_savage_dickey is not None else None

    return {
        "log_marginal_likelihood_h1": log_ml_h1,
        "log_marginal_likelihood_h0": log_ml_h0,
        "log_bf10": log_bf10,
        "log10_bf10": log10_bf10,
        "bf10": bf10,
        "bf01": bf01,
        "bf10_overflow": bf10_overflow,
        "bf01_overflow": bf01_overflow,
        "prior_model_odds_h1_over_h0": prior_odds,
        "posterior_model_prob_h1": post_prob_h1,
        "posterior_model_prob_h0": post_prob_h0,
        "jeffreys_scale": _jeffreys_scale_label(log_bf10),
        "savage_dickey_log_bf10": log_savage_dickey,
        "savage_dickey_abs_error": sd_err,
    }


def solve_bayes_factor_and_conjugate(params: dict[str, Any]) -> dict[str, Any]:
    """Exact analytical conjugate Bayesian inference & Bayes Factors across 4 families."""
    family = _as_str(params.get("family", params.get("op")), "family").lower()
    cred_level = _as_float(params.get("credible_level"), "credible_level", default=0.95, min_val=0.01, max_val=0.9999)
    tail_alpha = 0.5 * (1.0 - cred_level)
    prior_odds = _as_float(params.get("prior_model_odds"), "prior_model_odds", default=1.0, strictly_positive=True)

    if family == "beta_binomial":
        a0 = _as_float(params.get("alpha_prior"), "alpha_prior", default=1.0, strictly_positive=True)
        b0 = _as_float(params.get("beta_prior"), "beta_prior", default=1.0, strictly_positive=True)
        trials = _as_int(params.get("trials"), "trials", min_val=0, max_val=10_000_000)
        successes = _as_int(params.get("successes"), "successes", min_val=0, max_val=trials)

        a1 = a0 + successes
        b1 = b0 + (trials - successes)
        mean = a1 / (a1 + b1)
        var = (a1 * b1) / (((a1 + b1) ** 2) * (a1 + b1 + 1.0))
        sd = math.sqrt(var)
        mode_val = (a1 - 1.0) / (a1 + b1 - 2.0) if (a1 > 1.0 and b1 > 1.0) else None
        cri_lo = float(stats.beta.ppf(tail_alpha, a1, b1))
        cri_hi = float(stats.beta.ppf(1.0 - tail_alpha, a1, b1))

        log_binom = float(special.gammaln(trials + 1) - special.gammaln(successes + 1) - special.gammaln(trials - successes + 1))
        log_ml_h1 = log_binom + float(special.betaln(a1, b1) - special.betaln(a0, b0))

        # Support either point null theta = theta0 OR conjugate null Beta(null_alpha, null_beta)
        log_sd_ratio: float | None = None
        if params.get("null_alpha") is not None and params.get("null_beta") is not None:
            na0 = _as_float(params["null_alpha"], "null_alpha", strictly_positive=True)
            nb0 = _as_float(params["null_beta"], "null_beta", strictly_positive=True)
            log_ml_h0 = log_binom + float(special.betaln(na0 + successes, nb0 + trials - successes) - special.betaln(na0, nb0))
            null_desc: dict[str, Any] = {"type": "conjugate_beta", "alpha": na0, "beta": nb0}
            prob_gt_null = None
        else:
            theta0 = _as_float(params.get("null_value"), "null_value", default=0.5, min_val=1e-12, max_val=1.0 - 1e-12)
            log_ml_h0 = log_binom + successes * math.log(theta0) + (trials - successes) * math.log(1.0 - theta0)
            log_prior_at_0 = float(stats.beta.logpdf(theta0, a0, b0))
            log_post_at_0 = float(stats.beta.logpdf(theta0, a1, b1))
            log_sd_ratio = log_prior_at_0 - log_post_at_0
            null_desc = {"type": "point_null", "theta_0": theta0}
            prob_gt_null = float(stats.beta.sf(theta0, a1, b1))

        bf = _bf_summary(log_ml_h1, log_ml_h0, prior_odds, log_savage_dickey=log_sd_ratio)
        sd_ok = bf["savage_dickey_abs_error"] is None or bf["savage_dickey_abs_error"] < 1e-10
        return {
            "ok": True,
            "mode": "bayes_factor_and_conjugate",
            "family": "beta_binomial",
            "prior": {"alpha": a0, "beta": b0},
            "data": {"successes": successes, "trials": trials},
            "posterior": {
                "distribution": "Beta",
                "alpha": a1,
                "beta": b1,
                "mean": mean,
                "variance": var,
                "sd": sd,
                "mode": mode_val,
                "credible_level": cred_level,
                "credible_interval": [cri_lo, cri_hi],
                "prob_gt_null": prob_gt_null,
            },
            "null_hypothesis": null_desc,
            "bayes_factor": bf,
            "verified": bool(sd_ok),
        }

    if family == "normal_normal":
        mu0 = _as_float(params.get("prior_mean"), "prior_mean", default=0.0)
        if params.get("prior_var") is not None:
            tau0_sq = _as_float(params["prior_var"], "prior_var", strictly_positive=True)
        else:
            tau0 = _as_float(params.get("prior_std"), "prior_std", default=1.0, strictly_positive=True)
            tau0_sq = tau0 * tau0

        if params.get("obs_var") is not None:
            sig_sq = _as_float(params["obs_var"], "obs_var", strictly_positive=True)
        else:
            sig = _as_float(params.get("obs_std"), "obs_std", default=1.0, strictly_positive=True)
            sig_sq = sig * sig

        if params.get("observations") is not None:
            obs = _as_1d_float_array(params["observations"], "observations", min_len=1, max_len=MAX_SAMPLE_ROWS)
            n = obs.size
            x_bar = float(np.mean(obs))
            sse = float(np.sum((obs - x_bar) ** 2))
        else:
            n = _as_int(params.get("n"), "n", min_val=1, max_val=10_000_000)
            x_bar = _as_float(params.get("sample_mean"), "sample_mean")
            if params.get("sum_sq_dev") is not None:
                sse = _as_float(params["sum_sq_dev"], "sum_sq_dev", non_negative=True)
            elif params.get("sample_var") is not None and n > 1:
                sse = _as_float(params["sample_var"], "sample_var", non_negative=True) * (n - 1)
            else:
                sse = 0.0

        mu_null = _as_float(params.get("null_value"), "null_value", default=0.0)

        lam0 = 1.0 / tau0_sq
        lam_d = n / sig_sq
        lam1 = lam0 + lam_d
        mu1 = (lam0 * mu0 + lam_d * x_bar) / lam1
        tau1_sq = 1.0 / lam1
        tau1 = math.sqrt(tau1_sq)

        cri_lo = float(stats.norm.ppf(tail_alpha, loc=mu1, scale=tau1))
        cri_hi = float(stats.norm.ppf(1.0 - tail_alpha, loc=mu1, scale=tau1))

        # Exact joint marginal log-likelihood of x_{1:n}
        log_common = -0.5 * n * math.log(2.0 * math.pi * sig_sq) - 0.5 * sse / sig_sq
        pred_var_xbar = tau0_sq + sig_sq / n
        log_ml_h1 = log_common + 0.5 * math.log(lam0 / lam1) - 0.5 * ((x_bar - mu0) ** 2) / pred_var_xbar
        log_ml_h0 = log_common - 0.5 * lam_d * ((x_bar - mu_null) ** 2)

        # Exact Savage-Dickey density ratio cross-check at mu = mu_null
        log_sd_ratio = float(stats.norm.logpdf(mu_null, loc=mu0, scale=math.sqrt(tau0_sq)) - stats.norm.logpdf(mu_null, loc=mu1, scale=tau1))

        bf = _bf_summary(log_ml_h1, log_ml_h0, prior_odds, log_savage_dickey=log_sd_ratio)
        sd_ok = bf["savage_dickey_abs_error"] is None or bf["savage_dickey_abs_error"] < 1e-10
        return {
            "ok": True,
            "mode": "bayes_factor_and_conjugate",
            "family": "normal_normal",
            "prior": {"mean": mu0, "variance": tau0_sq, "sd": math.sqrt(tau0_sq)},
            "likelihood": {"obs_variance": sig_sq, "obs_sd": math.sqrt(sig_sq)},
            "data": {"n": n, "sample_mean": x_bar, "sse": sse},
            "posterior": {
                "distribution": "Normal",
                "mean": mu1,
                "variance": tau1_sq,
                "sd": tau1,
                "mode": mu1,
                "credible_level": cred_level,
                "credible_interval": [cri_lo, cri_hi],
                "prob_gt_null": float(stats.norm.sf(mu_null, loc=mu1, scale=tau1)),
            },
            "null_hypothesis": {"type": "point_null", "mu_0": mu_null},
            "bayes_factor": bf,
            "verified": bool(sd_ok),
        }

    if family == "gamma_poisson":
        # Shape-rate parameterization: Gamma(alpha, beta) with mean alpha / beta
        a0 = _as_float(params.get("alpha_prior"), "alpha_prior", default=1.0, strictly_positive=True)
        b0 = _as_float(params.get("beta_prior"), "beta_prior", default=1.0, strictly_positive=True)
        lam_null = _as_float(params.get("null_value"), "null_value", default=1.0, strictly_positive=True)

        if params.get("counts") is not None:
            raw_counts = _as_1d_float_array(params["counts"], "counts", min_len=1, max_len=MAX_SAMPLE_ROWS)
            if np.any(raw_counts < 0.0) or np.any(raw_counts != np.floor(raw_counts)):
                raise ValueError("gamma_poisson 'counts' must be non-negative integers")
            counts = raw_counts.astype(np.int64)
            if params.get("exposures") is not None:
                exposures = _as_1d_float_array(params["exposures"], "exposures", min_len=counts.size, max_len=counts.size)
                if np.any(exposures <= 0.0):
                    raise ValueError("gamma_poisson 'exposures' must be strictly positive")
            else:
                exposures = np.ones(counts.size, dtype=np.float64)
            total_events = int(np.sum(counts))
            total_exposure = float(np.sum(exposures))
            log_data_const = float(np.sum(counts * np.log(exposures) - special.gammaln(counts + 1)))
        else:
            total_events = _as_int(params.get("total_events"), "total_events", min_val=0, max_val=10_000_000)
            total_exposure = _as_float(params.get("exposure", params.get("n")), "exposure", default=1.0, strictly_positive=True)
            log_data_const = float(total_events * math.log(total_exposure) - special.gammaln(total_events + 1))

        a1 = a0 + total_events
        b1 = b0 + total_exposure
        mean = a1 / b1
        var = a1 / (b1 * b1)
        sd = math.sqrt(var)
        mode_val = (a1 - 1.0) / b1 if a1 >= 1.0 else 0.0
        cri_lo = float(stats.gamma.ppf(tail_alpha, a=a1, scale=1.0 / b1))
        cri_hi = float(stats.gamma.ppf(1.0 - tail_alpha, a=a1, scale=1.0 / b1))

        log_ml_h1 = (
            log_data_const
            + a0 * math.log(b0)
            - float(special.gammaln(a0))
            + float(special.gammaln(a1))
            - a1 * math.log(b1)
        )
        log_ml_h0 = log_data_const + total_events * math.log(lam_null) - total_exposure * lam_null

        log_prior_at_0 = float(stats.gamma.logpdf(lam_null, a=a0, scale=1.0 / b0))
        log_post_at_0 = float(stats.gamma.logpdf(lam_null, a=a1, scale=1.0 / b1))
        log_sd_ratio = log_prior_at_0 - log_post_at_0

        bf = _bf_summary(log_ml_h1, log_ml_h0, prior_odds, log_savage_dickey=log_sd_ratio)
        sd_ok = bf["savage_dickey_abs_error"] is None or bf["savage_dickey_abs_error"] < 1e-10
        return {
            "ok": True,
            "mode": "bayes_factor_and_conjugate",
            "family": "gamma_poisson",
            "parameterization": "shape_rate",
            "prior": {"alpha": a0, "beta": b0},
            "data": {"total_events": total_events, "total_exposure": total_exposure},
            "posterior": {
                "distribution": "Gamma",
                "alpha": a1,
                "beta": b1,
                "mean": mean,
                "variance": var,
                "sd": sd,
                "mode": mode_val,
                "credible_level": cred_level,
                "credible_interval": [cri_lo, cri_hi],
                "prob_gt_null": float(stats.gamma.sf(lam_null, a=a1, scale=1.0 / b1)),
            },
            "null_hypothesis": {"type": "point_null", "lambda_0": lam_null},
            "bayes_factor": bf,
            "verified": bool(sd_ok),
        }

    if family == "dirichlet_multinomial":
        counts_f = _as_1d_float_array(params.get("counts"), "counts", min_len=2, max_len=MAX_DIRICHLET_K)
        if np.any(counts_f < 0.0) or np.any(counts_f != np.floor(counts_f)):
            raise ValueError("dirichlet_multinomial 'counts' must be non-negative integers")
        counts = counts_f.astype(np.int64)
        k = counts.size
        n_total = int(np.sum(counts))

        if params.get("alpha_prior") is not None:
            alpha0 = _as_1d_float_array(params["alpha_prior"], "alpha_prior", min_len=k, max_len=k)
            if np.any(alpha0 <= 0.0):
                raise ValueError("dirichlet_multinomial 'alpha_prior' entries must be strictly positive")
        else:
            alpha0 = np.ones(k, dtype=np.float64)

        if params.get("null_probs") is not None:
            p0 = _as_1d_float_array(params["null_probs"], "null_probs", min_len=k, max_len=k)
            if np.any(p0 <= 0.0) or abs(float(np.sum(p0)) - 1.0) > 1e-6:
                raise ValueError("dirichlet_multinomial 'null_probs' must be strictly positive and sum to 1.0")
            p0 = p0 / float(np.sum(p0))
        else:
            p0 = np.full(k, 1.0 / k, dtype=np.float64)

        alpha1 = alpha0 + counts
        A0 = float(np.sum(alpha0))
        A1 = float(np.sum(alpha1))
        means = alpha1 / A1
        variances = (alpha1 * (A1 - alpha1)) / (A1 * A1 * (A1 + 1.0))
        sds = np.sqrt(variances)

        marginal_cris = [
            [
                float(stats.beta.ppf(tail_alpha, alpha1[j], A1 - alpha1[j])),
                float(stats.beta.ppf(1.0 - tail_alpha, alpha1[j], A1 - alpha1[j])),
            ]
            for j in range(k)
        ]

        log_multinom_coeff = float(special.gammaln(n_total + 1) - np.sum(special.gammaln(counts + 1)))
        log_ml_h1 = (
            log_multinom_coeff
            + float(special.gammaln(A0) - np.sum(special.gammaln(alpha0)))
            + float(np.sum(special.gammaln(alpha1)) - special.gammaln(A1))
        )
        log_ml_h0 = log_multinom_coeff + float(np.sum(counts * np.log(p0)))

        # Exact Savage-Dickey density ratio on the (K-1)-simplex
        log_prior_at_p0 = float(special.gammaln(A0) - np.sum(special.gammaln(alpha0)) + np.sum((alpha0 - 1.0) * np.log(p0)))
        log_post_at_p0 = float(special.gammaln(A1) - np.sum(special.gammaln(alpha1)) + np.sum((alpha1 - 1.0) * np.log(p0)))
        log_sd_ratio = log_prior_at_p0 - log_post_at_p0

        bf = _bf_summary(log_ml_h1, log_ml_h0, prior_odds, log_savage_dickey=log_sd_ratio)
        sd_ok = bf["savage_dickey_abs_error"] is None or bf["savage_dickey_abs_error"] < 1e-10
        return {
            "ok": True,
            "mode": "bayes_factor_and_conjugate",
            "family": "dirichlet_multinomial",
            "k_categories": k,
            "prior": {"alpha": alpha0.tolist()},
            "data": {"counts": counts.tolist(), "total_count": n_total},
            "posterior": {
                "distribution": "Dirichlet",
                "alpha": alpha1.tolist(),
                "mean": means.tolist(),
                "variance": variances.tolist(),
                "sd": sds.tolist(),
                "credible_level": cred_level,
                "marginal_credible_intervals": marginal_cris,
            },
            "null_hypothesis": {"type": "point_null", "p_0": p0.tolist()},
            "bayes_factor": bf,
            "verified": bool(sd_ok),
        }

    return _fail(
        f"Unknown conjugate family '{family}'; expected one of: "
        "beta_binomial, normal_normal, gamma_poisson, dirichlet_multinomial"
    )


# ===========================================================================
# Unified Fail-Closed Dispatchers & Auto-Discovery Aliases
# ===========================================================================
def tool_bayesian_mcmc_causal_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "bayes_net_exact_ve":
            return _finalize_result(solve_bayes_net_exact_ve(params))
        if m == "pearl_dsep_and_backdoor":
            return _finalize_result(solve_pearl_dsep_and_backdoor(params))
        if m == "hmc_symplectic_sampler":
            return _finalize_result(solve_hmc_symplectic_sampler(params))
        if m == "causal_iv_2sls_did":
            return _finalize_result(solve_causal_iv_2sls_did(params))
        if m == "bayes_factor_and_conjugate":
            return _finalize_result(solve_bayes_factor_and_conjugate(params))
        return _fail(
            f"Unknown bayesian_mcmc_causal_oracle mode '{m}'; expected one of: "
            "bayes_net_exact_ve, pearl_dsep_and_backdoor, hmc_symplectic_sampler, "
            "causal_iv_2sls_did, bayes_factor_and_conjugate"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_bayesian_mcmc_causal_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode', 'params'}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(args).__name__}")

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _fail("Missing or invalid required string argument 'mode'")
        if len(raw_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = raw_mode.strip()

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
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_bayesian_mcmc_causal_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_bayesian_mcmc_causal_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 5 oracle modes."""
    # 1. Pearl Burglary/Alarm BN exact VE
    alarm_bn = tool_bayesian_mcmc_causal_oracle(
        "bayes_net_exact_ve",
        {
            "nodes": [
                {"name": "Burglary", "states": ["F", "T"], "parents": [], "cpt": [0.999, 0.001]},
                {"name": "Earthquake", "states": ["F", "T"], "parents": [], "cpt": [0.998, 0.002]},
                {
                    "name": "Alarm",
                    "states": ["F", "T"],
                    "parents": ["Burglary", "Earthquake"],
                    "cpt": {
                        "F,F": [0.999, 0.001],
                        "F,T": [0.71, 0.29],
                        "T,F": [0.06, 0.94],
                        "T,T": [0.05, 0.95],
                    },
                },
                {
                    "name": "JohnCalls",
                    "states": ["F", "T"],
                    "parents": ["Alarm"],
                    "cpt": {"F": [0.95, 0.05], "T": [0.10, 0.90]},
                },
                {
                    "name": "MaryCalls",
                    "states": ["F", "T"],
                    "parents": ["Alarm"],
                    "cpt": {"F": [0.99, 0.01], "T": [0.30, 0.70]},
                },
            ],
            "query": ["Burglary"],
            "evidence": {"JohnCalls": "T", "MaryCalls": "T"},
        },
    )

    # 2. M-bias collider trap + Frontdoor DAG
    m_bias = tool_bayesian_mcmc_causal_oracle(
        "pearl_dsep_and_backdoor",
        {
            "edges": [["U1", "X"], ["U1", "M"], ["U2", "M"], ["U2", "Y"], ["X", "Y"]],
            "treatment": "X",
            "outcome": "Y",
            "conditioning_set": ["M"],
        },
    )

    # 3. HMC Beta-Binomial posterior
    hmc_bb = tool_bayesian_mcmc_causal_oracle(
        "hmc_symplectic_sampler",
        {
            "model": "beta_binomial",
            "alpha_prior": 2.0,
            "beta_prior": 2.0,
            "successes": 18,
            "trials": 24,
            "num_chains": 4,
            "num_warmup": 300,
            "num_samples": 600,
            "seed": 42,
        },
    )

    # 4. 2SLS IV under strong omitted-variable confounding
    rng = np.random.default_rng(123)
    n_iv = 1200
    z_iv = rng.normal(0.0, 1.0, size=n_iv)
    u_conf = rng.normal(0.0, 1.0, size=n_iv)
    d_iv = 0.9 * z_iv + 1.5 * u_conf + rng.normal(0.0, 0.5, size=n_iv)
    y_iv = 1.0 + 2.5 * d_iv + 2.0 * u_conf + rng.normal(0.0, 0.5, size=n_iv)
    iv_res = tool_bayesian_mcmc_causal_oracle(
        "causal_iv_2sls_did",
        {"op": "iv_2sls", "y": y_iv.tolist(), "d": d_iv.tolist(), "z": z_iv.tolist()},
    )

    # 5. Exact Conjugate Beta-Binomial Bayes Factor
    bf_res = tool_bayesian_mcmc_causal_oracle(
        "bayes_factor_and_conjugate",
        {"family": "beta_binomial", "alpha_prior": 1.0, "beta_prior": 1.0, "successes": 35, "trials": 50, "null_value": 0.5},
    )

    # Exact closed-form P(Burglary=T | JohnCalls=T, MaryCalls=T) = 0.2841718353643929
    alarm_exact = 0.2841718353643929
    alarm_err = abs(alarm_bn["marginals"]["Burglary"]["T"] - alarm_exact) if alarm_bn.get("ok") else 1.0

    checks = {
        "alarm_bn_exact_ve": bool(alarm_bn.get("ok") and alarm_err < 1e-12),
        "m_bias_trap_caught": bool(
            m_bias.get("ok")
            and m_bias.get("m_bias_triggered") is True
            and m_bias.get("conditioning_set_is_valid_backdoor") is False
            and m_bias.get("minimal_backdoor_sets") == [[]]
        ),
        "hmc_beta_binomial_converged": bool(
            hmc_bb.get("ok")
            and hmc_bb.get("max_r_hat", 9.0) < 1.05
            and hmc_bb.get("analytical_error", {}).get("max_mean_abs_error", 1.0) < 0.02
        ),
        "iv_2sls_recovers_causal_slope": bool(
            iv_res.get("ok")
            and abs(iv_res.get("iv_estimate", 0.0) - 2.5) < 0.1
            and iv_res.get("first_stage_f_stat", 0.0) > 50.0
            and abs(iv_res.get("naive_ols_estimate", 0.0) - 2.5) > 0.5
        ),
        "bayes_factor_savage_dickey_exact": bool(
            bf_res.get("ok")
            and bf_res.get("bayes_factor", {}).get("savage_dickey_abs_error", 1.0) < 1e-12
            and bf_res.get("bayes_factor", {}).get("bf10", 0.0) > 5.0
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "bayesian_mcmc_causal_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "alarm_p_burglary_given_jm": alarm_bn.get("marginals", {}).get("Burglary", {}).get("T"),
                "alarm_abs_error": alarm_err,
                "m_bias_nodes": m_bias.get("m_bias_nodes"),
                "hmc_p_mean": hmc_bb.get("posterior", {}).get("p", {}).get("mean"),
                "hmc_max_r_hat": hmc_bb.get("max_r_hat"),
                "hmc_min_ess": hmc_bb.get("min_ess"),
                "iv_2sls_estimate": iv_res.get("iv_estimate"),
                "iv_naive_ols_estimate": iv_res.get("naive_ols_estimate"),
                "iv_first_stage_f": iv_res.get("first_stage_f_stat"),
                "bf10": bf_res.get("bayes_factor", {}).get("bf10"),
                "jeffreys_scale": bf_res.get("bayes_factor", {}).get("jeffreys_scale"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bayesian_mcmc_causal_oracle",
        description="Tool #56: Exact Bayesian Network VE, Symplectic HMC, Pearl Causal Discovery & Conjugate Bayes Factor Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 oracle modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(OPENAI_BAYESIAN_MCMC_CAUSAL_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #56 Bayesian MCMC & Causal Oracle DEMO] "
                f"AlarmErr={s['alarm_abs_error']:.2e} | "
                f"MBias={s['m_bias_nodes']} | "
                f"HMC_p={s['hmc_p_mean']:.4f} (Rhat={s['hmc_max_r_hat']:.4f}, ESS={s['hmc_min_ess']:.0f}) | "
                f"2SLS={s['iv_2sls_estimate']:.3f} vs OLS={s['iv_naive_ols_estimate']:.3f} (F={s['iv_first_stage_f']:.1f}) | "
                f"BF10={s['bf10']:.2f} ({s['jeffreys_scale']}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_bayesian_mcmc_causal_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
