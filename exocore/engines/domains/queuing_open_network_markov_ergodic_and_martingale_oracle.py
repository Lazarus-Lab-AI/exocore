#!/usr/bin/env python3
"""Wave-52C — Tool #151: Queuing Theory (Open Product-Form, Closed Gordon-Newell,
M/M/c, M/M/c/K, M/G/1), Markov Chain Ergodic/Spectral/Absorbing Analysis,
and Discrete-Time Martingale & Concentration Witness Oracle.

Pure Python Stdlib + NumPy ONLY (ZERO external dependencies, ZERO eval/exec/
compile/pickle/marshal/yaml/subprocess/network I/O, strict finite JSON
`allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Deterministic Subsystems:
  1. `open_product_form_network`:
     - Exact traffic equations: lambda = gamma + lambda * P (solved via
       (I - P^T) lambda = gamma with spectral-radius & condition checks).
     - Exact stability certificate (rho_i = lambda_i / (c_i * mu_i) < 1).
     - Exact per-node L_i = rho_i / (1 - rho_i) (single-server) or exact
       Erlang-C L_i (multi-server), L_q,i, W_i, W_q,i, P(N_i = 0), Var(N_i).
     - Flow conservation check (total external arrival = total exit rate),
       product-form state probability pi(n), and independent Little's Law
       certificate (L = Lambda * W where W = sum_i (lambda_i / Lambda) * W_i).

  2. `closed_gordon_newell_network`:
     - Exact overflow-immune scaled & log-domain Buzen convolution algorithm
       for normalizing constant G(N), marginal queue distributions P(N_i = k),
       utilizations U_i(N), throughputs X_i(N), queue lengths L_i(N), and
       waiting times W_i(N).
     - Completely independent exact Mean Value Analysis (MVA, Reiser &
       Lavenberg 1980) for L_i(N), W_i(N), X_i(N), U_i(N).
     - Machine-checked Buzen-vs-MVA cross-agreement (< 1e-10) and exact job
       conservation sum_i L_i(N) = N (plus optional brute-force state-space
       enumeration cross-check for small networks).

  3. Exact Classical Queues:
     - `mmc_erlang_c`: Overflow-free Erlang-B recursion + algebraic Erlang-C
       identity, log-space P_0 cross-check, L, L_q, W, W_q, Var(W_q), Var(W),
       tail wait probability P(W_q > t), birth-death detailed balance check,
       and Little's Law certificate.
     - `mmck_finite_capacity`: Exact finite-capacity M/M/c/K for ALL rho
       (< 1, = 1, > 1) via overflow-free log-space weights, exact blocking
       probability P_K, Erlang-B identity check when K = c, carried load
       L_s = lambda_eff / mu, full birth-death detailed balance on all K+1
       states, and Little's Law certificate.
     - `mg1_pollaczek_khinchine`: Exact Pollaczek-Khinchine mean waiting time
       W_q, W, L_q, L, residual-life identity, Takacs exact waiting time
       variance Var(W_q), Var(W), and queue-length variance Var(N) with
       Stieltjes moment feasibility enforcement (E[S^2] >= E[S]^2 and
       E[S] * E[S^3] >= E[S^2]^2), plus exact built-in named service
       distributions (exponential, deterministic, erlang_k, gamma, uniform,
       hyperexponential, discrete).

  4. `markov_chain_analysis` (DTMC & CTMC):
     - Exact stationary distribution (pi P = pi or pi Q = 0, sum pi = 1,
       pi >= 0) with uniqueness rank verification.
     - Tarjan SCC decomposition, closed/transient communicating classes,
       exact O(V + E) BFS-GCD periodicity, irreducibility & ergodicity checker.
     - Detailed balance AND independent spanning-tree fundamental-cycle
       Kolmogorov cycle criterion reversibility certificate (emitting concrete
       non-reversible cycle counterexamples when violated).
     - Exact SLEM, spectral gap, relaxation time, exact (n <= 16) or Fiedler
       sweep Cheeger conductance Phi_*, verified Cheeger / Lawler-Sokal
       inequality, reversible LPW mixing-time lower/upper bounds, Fill (1991)
       multiplicative-reversibilization bound for non-reversible chains, and
       empirical TV distance check via matrix_power.
     - Absorbing DTMC & CTMC fundamental matrix N = (I - Q_T)^{-1} or
       (-Q_TT)^{-1} for exact absorption probabilities B, expected absorption
       times t = N * 1, absorption-time variances, and general target-set
       expected hitting times.

  5. `martingale_concentration_witness`:
     - Exact finite filtration tree validation (DAG/cycle/probability checks),
       node-by-node conditional expectation & drift classification
       (martingale / submartingale / supermartingale / neither), and exact
       Doob decomposition X = X_0 + M + A.
     - Doob's Optional Stopping Theorem (OST) verification for bounded
       adapted stopping times (rejecting clairvoyant / non-adapted rules).
     - Ville's maximal inequality (exact first-hitting probability vs X_0/a),
       Azuma-Hoeffding (symmetric c_t and Hoeffding-range r_t), and Freedman
       (exact Bennett & Bernstein forms) tail bound certificates, cross-checked
       against exact tree path probabilities (plus direct parametric mode).

  6. Independent Machine-Checked Witness Verifier (`verify_queuing_markov_witness`)
     checking canonical SHA-256 digest AND independently re-verifying all
     equations, conservation laws, positivity, and bounds (rejecting both
     bit-tampered and re-signed mathematically forged witnesses).
"""
from __future__ import annotations

import argparse
from collections import deque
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
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "queuing_open_network_markov_ergodic_and_martingale_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-52C"
TOOL_NUMBER = 151
SCHEMA_VERSION = "exocore.queuing_markov_martingale.v1"
RECEIPT_SCHEMA_VERSION = "exocore.queuing_markov_martingale_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "queuing_open_network_markov_oracle_cert.json"
DEFAULT_SEED = 202652151

VALID_ACTIONS: tuple[str, ...] = (
    "open_product_form_network",
    "closed_gordon_newell_network",
    "mmc_erlang_c",
    "mmck_finite_capacity",
    "mg1_pollaczek_khinchine",
    "markov_chain_analysis",
    "martingale_concentration_witness",
    "verify_witness",
    "certify",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "pure_stdlib_numpy_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "read_only_telemetry": True,
}

# Hard fail-closed caps so adversarial inputs never hang or OOM
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 32
MAX_INPUT_NODES = 25_000
MAX_STRING_LEN = 16_384
MAX_ERROR_CHARS = 512

MAX_OPEN_QNET_NODES = 256
MAX_CLOSED_STATIONS = 128
MAX_CLOSED_JOBS = 2_000
MAX_SERVERS = 10_000
MAX_MMCK_CAPACITY = 20_000
MAX_MARKOV_STATES = 256
MAX_EXACT_CHEEGER_STATES = 16
MAX_TREE_NODES = 4_096
MAX_TREE_DEPTH = 64
MAX_PARAMETRIC_HORIZON = 100_000
MAX_BRUTE_FORCE_STATES = 5_000

TOL_EQ = 1e-9
TOL_STRICT = 1e-10
TOL_ZERO = 1e-12


class QueuingMarkovError(ValueError):
    """Structured domain validation / mathematical infeasibility error."""

    def __init__(
        self,
        error_code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = str(error_code)
        self.message = str(message)[:MAX_ERROR_CHARS]
        self.details = details if details is not None else {}


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Digest & Defensive Input Validation Helpers
# ---------------------------------------------------------------------------

def _sanitize_for_json(obj: Any) -> Any:
    """Convert numpy scalars/arrays to pure Python finite JSON types."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise QueuingMarkovError("NON_FINITE_OUTPUT", f"Non-finite float encountered: {v!r}")
        if v == 0.0:
            return 0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    raise QueuingMarkovError("UNSERIALIZABLE_TYPE", f"Cannot serialize object of type {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sign_witness(witness_body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical schema metadata and SHA-256 digest to a witness dict."""
    body = _sanitize_for_json(dict(witness_body))
    body.pop("witness_sha256", None)
    body["schema_version"] = SCHEMA_VERSION
    body["tool_name"] = TOOL_NAME
    body["module_version"] = MODULE_VERSION
    digest = _canonical_sha256(body)
    body["witness_sha256"] = digest
    return body


def _error_response(
    error_code: str,
    message: str,
    *,
    action: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error_code": str(error_code),
        "error": str(message)[:MAX_ERROR_CHARS],
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    if details:
        try:
            resp["details"] = _sanitize_for_json(details)
        except Exception:
            resp["details"] = {}
    return resp


def _check_input_structure(obj: Any, *, max_depth: int = MAX_INPUT_DEPTH, max_nodes: int = MAX_INPUT_NODES) -> None:
    """Iterative depth/size/string-length/finite-float guard against fuzzer bombs."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise QueuingMarkovError("INPUT_TOO_LARGE", f"Input exceeds max node budget ({max_nodes}).")
        if depth > max_depth:
            raise QueuingMarkovError("INPUT_TOO_DEEP", f"Input nesting exceeds max depth ({max_depth}).")
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise QueuingMarkovError("STRING_TOO_LONG", f"String length exceeds cap ({MAX_STRING_LEN}).")
        elif isinstance(cur, float):
            if not math.isfinite(cur):
                raise QueuingMarkovError("NON_FINITE_INPUT", f"Non-finite float in input: {cur!r}")
        elif isinstance(cur, (np.floating,)):
            if not math.isfinite(float(cur)):
                raise QueuingMarkovError("NON_FINITE_INPUT", f"Non-finite float in input: {cur!r}")
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise QueuingMarkovError("INVALID_KEY_TYPE", "JSON object keys must be strings.")
                if len(k) > MAX_STRING_LEN:
                    raise QueuingMarkovError("STRING_TOO_LONG", "Key string exceeds length cap.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _as_finite_float(val: Any, name: str, *, min_val: float | None = None, strict_min: bool = False, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise QueuingMarkovError("INVALID_TYPE", f"Parameter `{name}` must be a finite real number.")
    f = float(val)
    if not math.isfinite(f):
        raise QueuingMarkovError("NON_FINITE_INPUT", f"Parameter `{name}` must be finite (got {val!r}).")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise QueuingMarkovError("OUT_OF_RANGE", f"Parameter `{name}` must be > {min_val} (got {f}).")
        if not strict_min and not (f >= min_val):
            raise QueuingMarkovError("OUT_OF_RANGE", f"Parameter `{name}` must be >= {min_val} (got {f}).")
    if max_val is not None and not (f <= max_val):
        raise QueuingMarkovError("OUT_OF_RANGE", f"Parameter `{name}` must be <= {max_val} (got {f}).")
    return f


def _as_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise QueuingMarkovError("INVALID_TYPE", f"Parameter `{name}` must be an integer.")
    i = int(val)
    if min_val is not None and i < min_val:
        raise QueuingMarkovError("OUT_OF_RANGE", f"Parameter `{name}` must be >= {min_val} (got {i}).")
    if max_val is not None and i > max_val:
        raise QueuingMarkovError("OUT_OF_RANGE", f"Parameter `{name}` must be <= {max_val} (got {i}).")
    return i


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise QueuingMarkovError("INVALID_TYPE", f"Parameter `{name}` must be a boolean.")
    return val


def _as_float_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_OPEN_QNET_NODES,
    expected_len: int | None = None,
    min_val: float | None = None,
    strict_min: bool = False,
) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise QueuingMarkovError("INVALID_TYPE", f"Parameter `{name}` must be a 1-D list of numbers.")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len or len(seq) > max_len:
        raise QueuingMarkovError("INVALID_DIMENSION", f"Parameter `{name}` length must be in [{min_len}, {max_len}] (got {len(seq)}).")
    if expected_len is not None and len(seq) != expected_len:
        raise QueuingMarkovError("DIMENSION_MISMATCH", f"Parameter `{name}` must have length {expected_len} (got {len(seq)}).")
    arr = np.empty(len(seq), dtype=np.float64)
    for idx, item in enumerate(seq):
        arr[idx] = _as_finite_float(item, f"{name}[{idx}]", min_val=min_val, strict_min=strict_min)
    return arr


def _as_int_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_OPEN_QNET_NODES,
    expected_len: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> list[int]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise QueuingMarkovError("INVALID_TYPE", f"Parameter `{name}` must be a 1-D list of integers.")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len or len(seq) > max_len:
        raise QueuingMarkovError("INVALID_DIMENSION", f"Parameter `{name}` length must be in [{min_len}, {max_len}].")
    if expected_len is not None and len(seq) != expected_len:
        raise QueuingMarkovError("DIMENSION_MISMATCH", f"Parameter `{name}` must have length {expected_len} (got {len(seq)}).")
    return [_as_int(item, f"{name}[{idx}]", min_val=min_val, max_val=max_val) for idx, item in enumerate(seq)]


def _as_square_matrix(
    val: Any,
    name: str,
    *,
    min_dim: int = 1,
    max_dim: int = MAX_MARKOV_STATES,
    expected_dim: int | None = None,
) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise QueuingMarkovError("INVALID_TYPE", f"Parameter `{name}` must be a 2-D square matrix.")
    rows = val.tolist() if isinstance(val, np.ndarray) else list(val)
    n = len(rows)
    if n < min_dim or n > max_dim:
        raise QueuingMarkovError("INVALID_DIMENSION", f"Matrix `{name}` dimension must be in [{min_dim}, {max_dim}] (got {n}).")
    if expected_dim is not None and n != expected_dim:
        raise QueuingMarkovError("DIMENSION_MISMATCH", f"Matrix `{name}` must be {expected_dim}x{expected_dim} (got {n} rows).")
    mat = np.empty((n, n), dtype=np.float64)
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise QueuingMarkovError("INVALID_TYPE", f"Row {i} of `{name}` must be a list of numbers.")
        if len(row) != n:
            raise QueuingMarkovError("NON_SQUARE_MATRIX", f"Row {i} of `{name}` has length {len(row)} != {n}.")
        for j, item in enumerate(row):
            mat[i, j] = _as_finite_float(item, f"{name}[{i}][{j}]")
    return mat


def _logsumexp(log_vals: np.ndarray) -> float:
    if log_vals.size == 0:
        return float("-inf")
    m = float(np.max(log_vals))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(log_vals - m))))


def _validate_safe_out_path(raw_out: str) -> Path | None:
    if not isinstance(raw_out, str) or not raw_out.strip() or len(raw_out) > 1024:
        return None
    if "\x00" in raw_out:
        return None
    p = Path(raw_out)
    if not p.is_absolute():
        p = LAB_ROOT / p
    try:
        resolved = p.resolve()
        lab_resolved = LAB_ROOT.resolve()
        resolved.relative_to(lab_resolved)
    except Exception:
        return None
    return resolved


# ---------------------------------------------------------------------------
# 3. Core Math Primitives: Erlang-B, Erlang-C, SCC/Periodicity, Linear Solvers
# ---------------------------------------------------------------------------

def _erlang_b_exact(c: int, a: float) -> float:
    """Overflow-immune exact Erlang-B recursion B(c, a) for c >= 0, a >= 0."""
    if a == 0.0:
        return 0.0 if c > 0 else 1.0
    b = 1.0
    for k in range(1, c + 1):
        ab = a * b
        b = ab / (k + ab)
    return float(b)


def _mmc_metrics_core(lam: float, mu: float, c: int, wait_threshold: float | None = None) -> dict[str, Any]:
    """Exact overflow-free M/M/c (Erlang-C) computation."""
    a = lam / mu
    rho = a / c
    if rho >= 1.0 - 1e-15:
        raise QueuingMarkovError(
            "UNSTABLE_QUEUE",
            f"M/M/c queue is unstable: rho = lambda / (c * mu) = {rho:.12g} >= 1.",
            details={"arrival_rate": lam, "service_rate": mu, "servers": c, "offered_load": a, "utilization_rho": rho},
        )
    if lam == 0.0:
        out: dict[str, Any] = {
            "arrival_rate": 0.0,
            "service_rate": mu,
            "servers": c,
            "offered_load_a": 0.0,
            "utilization_rho": 0.0,
            "stable": True,
            "erlang_b": 0.0,
            "erlang_c": 0.0,
            "erlang_c_direct": 0.0,
            "erlang_c_identity_error": 0.0,
            "P0": 1.0,
            "L_q": 0.0,
            "L_s": 0.0,
            "L": 0.0,
            "W_q": 0.0,
            "W": 1.0 / mu,
            "var_W_q": 0.0,
            "var_W": 1.0 / (mu * mu),
            "littles_law_L_error": 0.0,
            "littles_law_Lq_error": 0.0,
            "detailed_balance_max_error": 0.0,
            "normalization_error": 0.0,
        }
        if wait_threshold is not None:
            out["wait_threshold"] = wait_threshold
            out["prob_Wq_gt_t"] = 0.0
        return out

    erlang_b = _erlang_b_exact(c, a)
    denom_c = 1.0 - rho * (1.0 - erlang_b)
    erlang_c = erlang_b / denom_c

    # Independent log-space computation of P0 and C(c, a) for cross-verification
    ks = np.arange(c, dtype=np.float64)
    log_a = math.log(a)
    lgamma_vec = np.array([math.lgamma(k + 1.0) for k in range(c)], dtype=np.float64)
    log_terms_pre = ks * log_a - lgamma_vec
    log_term_tail = c * log_a - math.lgamma(c + 1.0) - math.log(1.0 - rho)
    all_log_terms = np.empty(c + 1, dtype=np.float64)
    all_log_terms[:c] = log_terms_pre
    all_log_terms[c] = log_term_tail
    log_Z = _logsumexp(all_log_terms)

    p0 = math.exp(-log_Z)
    erlang_c_direct = math.exp(log_term_tail - log_Z)
    erlang_c_identity_err = abs(erlang_c - erlang_c_direct)

    # Exact metrics
    L_q = erlang_c * (rho / (1.0 - rho))
    L_s = a
    L = L_q + L_s
    rate_gap = c * mu - lam
    W_q = erlang_c / rate_gap
    W = W_q + 1.0 / mu

    # Exact variances: W_q is 0 w.p. (1 - C) and Exp(c*mu - lam) w.p. C
    var_W_q = erlang_c * (2.0 - erlang_c) / (rate_gap * rate_gap)
    var_W = var_W_q + 1.0 / (mu * mu)

    # Independent verification: Little's Law, normalization, and birth-death detailed balance
    littles_L_err = abs(L - lam * W)
    littles_Lq_err = abs(L_q - lam * W_q)

    # Check normalization & detailed balance on states 0 .. min(c + 20, c + 50)
    n_check = min(c + 20, 200)
    probs_check: list[float] = []
    for n in range(n_check + 1):
        if n < c:
            lp = n * log_a - math.lgamma(n + 1.0) - log_Z
        else:
            lp = c * log_a - math.lgamma(c + 1.0) + (n - c) * math.log(rho) - log_Z
        probs_check.append(math.exp(lp))

    db_max_err = 0.0
    for n in range(n_check):
        lhs = lam * probs_check[n]
        rhs = min(n + 1, c) * mu * probs_check[n + 1]
        scale = max(1.0, abs(lhs), abs(rhs))
        db_max_err = max(db_max_err, abs(lhs - rhs) / scale)

    norm_sum = float(np.sum(np.exp(log_terms_pre - log_Z))) + math.exp(log_term_tail - log_Z)
    norm_err = abs(norm_sum - 1.0)

    res: dict[str, Any] = {
        "arrival_rate": lam,
        "service_rate": mu,
        "servers": c,
        "offered_load_a": a,
        "utilization_rho": rho,
        "stable": True,
        "erlang_b": erlang_b,
        "erlang_c": erlang_c,
        "erlang_c_direct": erlang_c_direct,
        "erlang_c_identity_error": erlang_c_identity_err,
        "P0": p0,
        "L_q": L_q,
        "L_s": L_s,
        "L": L,
        "W_q": W_q,
        "W": W,
        "var_W_q": var_W_q,
        "var_W": var_W,
        "littles_law_L_error": littles_L_err,
        "littles_law_Lq_error": littles_Lq_err,
        "detailed_balance_max_error": db_max_err,
        "normalization_error": norm_err,
    }
    if wait_threshold is not None:
        res["wait_threshold"] = wait_threshold
        res["prob_Wq_gt_t"] = erlang_c * math.exp(-rate_gap * wait_threshold)
    return res


def _tarjan_scc(adj: list[list[int]]) -> list[list[int]]:
    """Iterative Tarjan strongly connected components algorithm (no recursion limit risk)."""
    n = len(adj)
    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            v, edge_idx = call_stack[-1]
            neighbors = adj[v]
            if edge_idx < len(neighbors):
                call_stack[-1] = (v, edge_idx + 1)
                w = neighbors[edge_idx]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    comp.sort()
                    sccs.append(comp)
    sccs.sort(key=lambda c: c[0])
    return sccs


def _scc_period_bfs_gcd(nodes: list[int], adj: list[list[int]]) -> int:
    """Exact period of a strongly connected directed graph via BFS-tree GCD theorem."""
    node_set = set(nodes)
    if len(nodes) == 1:
        u = nodes[0]
        return 1 if u in adj[u] else 0
    root = nodes[0]
    dist: dict[int, int] = {root: 0}
    q: deque[int] = deque([root])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w in node_set and w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)
    g = 0
    for u in nodes:
        du = dist[u]
        for w in adj[u]:
            if w in node_set:
                diff = abs(du + 1 - dist[w])
                if diff > 0:
                    g = math.gcd(g, diff)
    return g


def _analyze_directed_structure(adj: list[list[int]], is_ctmc: bool) -> dict[str, Any]:
    """Exact SCC, closed/transient classes, irreducibility, periodicity & ergodicity."""
    n = len(adj)
    sccs = _tarjan_scc(adj)
    node_to_scc: dict[int, int] = {}
    for cid, comp in enumerate(sccs):
        for v in comp:
            node_to_scc[v] = cid

    closed_classes: list[list[int]] = []
    transient_classes: list[list[int]] = []
    class_periods: list[int] = []
    absorbing_states: list[int] = []

    for cid, comp in enumerate(sccs):
        comp_set = set(comp)
        is_closed = True
        for u in comp:
            for w in adj[u]:
                if w not in comp_set:
                    is_closed = False
                    break
            if not is_closed:
                break
        if is_closed:
            closed_classes.append(comp)
            if len(comp) == 1:
                absorbing_states.append(comp[0])
            if is_ctmc:
                class_periods.append(1)
            else:
                class_periods.append(_scc_period_bfs_gcd(comp, adj))
        else:
            transient_classes.append(comp)

    is_irreducible = len(sccs) == 1 and len(closed_classes) == 1
    has_unique_stationary = len(closed_classes) == 1
    if is_irreducible:
        period = 1 if is_ctmc else class_periods[0]
        is_aperiodic = period == 1
        is_ergodic = is_aperiodic
    elif has_unique_stationary:
        period = 1 if is_ctmc else class_periods[0]
        is_aperiodic = period == 1
        is_ergodic = False
    else:
        period = None
        is_aperiodic = False
        is_ergodic = False

    return {
        "num_states": n,
        "sccs": sccs,
        "closed_classes": closed_classes,
        "transient_classes": transient_classes,
        "closed_class_periods": class_periods,
        "absorbing_states": sorted(absorbing_states),
        "is_irreducible": is_irreducible,
        "has_unique_stationary": has_unique_stationary,
        "period": period,
        "is_aperiodic": is_aperiodic,
        "is_ergodic": is_ergodic,
    }


def _solve_unique_stationary(mat: np.ndarray, *, is_ctmc: bool) -> tuple[np.ndarray, float]:
    """Solve unique stationary distribution pi*P = pi (DTMC) or pi*Q = 0 (CTMC), sum(pi)=1.

    Uses exact linear system with rank check (replacing one redundant balance
    equation by the normalization constraint sum(pi) = 1), falling back to SVD
    nullspace verification if needed.
    """
    n = mat.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64), 0.0

    A = mat.T.copy() if is_ctmc else (mat.T - np.eye(n, dtype=np.float64))
    # Replace the last row (which is strictly redundant since 1^T A = 0) with ones
    B = A.copy()
    B[-1, :] = 1.0
    rhs = np.zeros(n, dtype=np.float64)
    rhs[-1] = 1.0

    pi: np.ndarray | None = None
    try:
        cond = float(np.linalg.cond(B))
        if math.isfinite(cond) and cond < 1e13:
            pi = np.linalg.solve(B, rhs)
    except np.linalg.LinAlgError:
        pi = None

    if pi is None:
        # SVD fallback to check exact nullity == 1
        _, s, vt = np.linalg.svd(A)
        tol = max(1e-11, float(s[0]) * 1e-11) if s.size > 0 else 1e-11
        rank = int(np.sum(s > tol))
        if rank != n - 1:
            raise QueuingMarkovError(
                "SINGULAR_STATIONARY_SYSTEM",
                f"Stationary system does not have unique solution (rank={rank}, expected {n - 1}).",
            )
        cand = vt[-1, :]
        if float(np.sum(cand)) < 0.0:
            cand = -cand
        tot = float(np.sum(cand))
        if abs(tot) < 1e-14:
            raise QueuingMarkovError("SINGULAR_STATIONARY_SYSTEM", "Nullspace vector has zero sum.")
        pi = cand / tot

    if float(np.min(pi)) < -1e-9:
        raise QueuingMarkovError(
            "INVALID_STATIONARY_SIGN",
            f"Solved stationary vector has negative entry ({float(np.min(pi)):.3e}).",
        )
    pi = np.where(pi < 0.0, 0.0, pi)
    total = float(np.sum(pi))
    if not math.isfinite(total) or total <= 0.0:
        raise QueuingMarkovError("INVALID_STATIONARY_SUM", "Stationary vector sum is non-positive.")
    pi = pi / total

    res = float(np.max(np.abs(pi @ mat))) if is_ctmc else float(np.max(np.abs(pi @ mat - pi)))
    if res > 1e-8:
        raise QueuingMarkovError(
            "STATIONARY_RESIDUAL_EXCEEDED",
            f"Stationary balance residual too large: {res:.3e}.",
        )
    return pi, res


# ---------------------------------------------------------------------------
# 4. Subsystem 1: Open Product-Form Queuing Networks
# ---------------------------------------------------------------------------

def solve_open_product_form_network(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact Open Product-Form Queuing Network solver with traffic equations & Little's Law certificate."""
    if not isinstance(payload, Mapping):
        raise QueuingMarkovError("INVALID_PAYLOAD", "Payload must be a JSON object.")

    gamma = _as_float_vector(
        payload.get("external_arrivals"),
        "external_arrivals",
        min_len=1,
        max_len=MAX_OPEN_QNET_NODES,
        min_val=0.0,
    )
    m = int(gamma.size)
    mu = _as_float_vector(
        payload.get("service_rates"),
        "service_rates",
        expected_len=m,
        min_val=0.0,
        strict_min=True,
    )
    P = _as_square_matrix(
        payload.get("routing_matrix"),
        "routing_matrix",
        expected_dim=m,
    )
    if "servers" in payload and payload["servers"] is not None:
        servers = _as_int_vector(
            payload["servers"],
            "servers",
            expected_len=m,
            min_val=1,
            max_val=MAX_SERVERS,
        )
    else:
        servers = [1] * m

    sample_state: list[int] | None = None
    if "sample_state" in payload and payload["sample_state"] is not None:
        sample_state = _as_int_vector(
            payload["sample_state"],
            "sample_state",
            expected_len=m,
            min_val=0,
            max_val=100_000,
        )

    # Validate routing matrix substochasticity
    if float(np.min(P)) < -TOL_ZERO:
        raise QueuingMarkovError(
            "NEGATIVE_ROUTING_PROBABILITY",
            f"Routing matrix has negative entry: {float(np.min(P)):.6g}.",
        )
    P = np.where(P < 0.0, 0.0, P)
    row_sums = np.sum(P, axis=1)
    if float(np.max(row_sums)) > 1.0 + 1e-9:
        bad = int(np.argmax(row_sums))
        raise QueuingMarkovError(
            "NON_SUBSTOCHASTIC_ROUTING",
            f"Routing matrix row {bad} sums to {float(row_sums[bad]):.12g} > 1.",
        )
    exit_probs = np.clip(1.0 - row_sums, 0.0, 1.0)

    # Check spectral radius rho(P) < 1 (open network must drain; no closed traps)
    eigs_P = np.linalg.eigvals(P)
    spectral_radius_P = float(np.max(np.abs(eigs_P)))
    if spectral_radius_P >= 1.0 - 1e-11:
        raise QueuingMarkovError(
            "CLOSED_TRAP_ROUTING",
            f"Routing matrix spectral radius is {spectral_radius_P:.12g} >= 1; open network has a closed trap (I - P^T singular).",
            details={"spectral_radius_P": spectral_radius_P},
        )

    A = np.eye(m, dtype=np.float64) - P.T
    cond_A = float(np.linalg.cond(A))
    if not math.isfinite(cond_A) or cond_A > 1e13:
        raise QueuingMarkovError(
            "SINGULAR_TRAFFIC_EQUATIONS",
            f"Traffic equation matrix (I - P^T) is ill-conditioned/singular (cond={cond_A:.3e}).",
        )

    # Solve traffic equations: (I - P^T) lambda = gamma  <=>  lambda = gamma + lambda P
    lam = np.linalg.solve(A, gamma)
    lam = np.where((lam < 0.0) & (lam > -1e-12), 0.0, lam)
    if float(np.min(lam)) < 0.0:
        raise QueuingMarkovError("NEGATIVE_EFFECTIVE_ARRIVAL", "Solved effective arrival rate is negative.")

    traffic_residual = float(np.max(np.abs(lam - (gamma + lam @ P))))
    if traffic_residual > 1e-8 * max(1.0, float(np.max(lam))):
        raise QueuingMarkovError("TRAFFIC_EQUATION_RESIDUAL", f"Traffic residual too large: {traffic_residual:.3e}.")

    # Visit matrix V = (I - P)^{-1}: V[i, j] = expected visits to j starting from i
    V_mat = np.linalg.inv(np.eye(m, dtype=np.float64) - P)
    V_mat = np.where((V_mat < 0.0) & (V_mat > -1e-12), 0.0, V_mat)

    # Stability check: rho_i = lambda_i / (c_i * mu_i) < 1 for all i
    c_arr = np.array(servers, dtype=np.float64)
    rho = lam / (c_arr * mu)
    unstable_nodes = [i for i in range(m) if float(rho[i]) >= 1.0 - 1e-15]
    if unstable_nodes:
        raise QueuingMarkovError(
            "UNSTABLE_OPEN_QNET",
            f"Open product-form queuing network is unstable at node(s) {unstable_nodes} (max rho = {float(np.max(rho)):.12g} >= 1).",
            details={
                "stable": False,
                "effective_arrivals_lambda": lam.tolist(),
                "utilizations_rho": rho.tolist(),
                "unstable_nodes": unstable_nodes,
                "max_utilization": float(np.max(rho)),
            },
        )

    # Exact per-node queuing metrics (exact M/M/1 if c_i == 1, exact M/M/c Erlang-C if c_i > 1)
    L_nodes = np.zeros(m, dtype=np.float64)
    Lq_nodes = np.zeros(m, dtype=np.float64)
    W_nodes = np.zeros(m, dtype=np.float64)
    Wq_nodes = np.zeros(m, dtype=np.float64)
    P0_nodes = np.zeros(m, dtype=np.float64)
    var_N_nodes = np.zeros(m, dtype=np.float64)
    erlang_c_nodes = np.zeros(m, dtype=np.float64)

    for i in range(m):
        ci = servers[i]
        li = float(lam[i])
        mui = float(mu[i])
        ri = float(rho[i])
        if ci == 1:
            L_nodes[i] = ri / (1.0 - ri)
            Lq_nodes[i] = (ri * ri) / (1.0 - ri)
            W_nodes[i] = 1.0 / (mui - li)
            Wq_nodes[i] = ri / (mui - li)
            P0_nodes[i] = 1.0 - ri
            var_N_nodes[i] = ri / ((1.0 - ri) ** 2)
            erlang_c_nodes[i] = ri
        else:
            mmc = _mmc_metrics_core(li, mui, ci)
            L_nodes[i] = mmc["L"]
            Lq_nodes[i] = mmc["L_q"]
            W_nodes[i] = mmc["W"]
            Wq_nodes[i] = mmc["W_q"]
            P0_nodes[i] = mmc["P0"]
            erlang_c_nodes[i] = mmc["erlang_c"]
            # Exact variance of N_i for M/M/c via P_n moments
            a_i = li / mui
            if li == 0.0:
                var_N_nodes[i] = 0.0
            else:
                p0_i = mmc["P0"]
                e_n2 = 0.0
                log_a_i = math.log(a_i)
                log_p0_i = math.log(p0_i)
                for n_k in range(1, ci):
                    pk = math.exp(log_p0_i + n_k * log_a_i - math.lgamma(n_k + 1.0))
                    e_n2 += (n_k * n_k) * pk
                # Tail sum_{n=c}^inf n^2 * P_c * rho^(n-c) = P_c * sum_{k=0}^inf (c+k)^2 rho^k
                p_c = math.exp(log_p0_i + ci * log_a_i - math.lgamma(ci + 1.0))
                omr = 1.0 - ri
                s0 = 1.0 / omr
                s1 = ri / (omr * omr)
                s2 = ri * (1.0 + ri) / (omr ** 3)
                e_n2 += p_c * (ci * ci * s0 + 2.0 * ci * s1 + s2)
                var_N_nodes[i] = max(0.0, e_n2 - L_nodes[i] * L_nodes[i])

    # Network-level metrics & independent Little's Law certificate
    total_throughput = float(np.sum(gamma))
    total_exit_rate = float(np.dot(lam, exit_probs))
    flow_conservation_error = abs(total_throughput - total_exit_rate)
    total_L = float(np.sum(L_nodes))
    total_Lq = float(np.sum(Lq_nodes))

    if total_throughput > 0.0:
        visit_ratios = lam / total_throughput
        # Independent sojourn time from visit ratios & per-node sojourn times
        W_from_visits = float(np.dot(visit_ratios, W_nodes))
        W_from_littles = total_L / total_throughput
        littles_L_residual = abs(total_L - total_throughput * W_from_visits)
        littles_W_residual = abs(W_from_visits - W_from_littles)
    else:
        visit_ratios = np.zeros(m, dtype=np.float64)
        W_from_visits = 0.0
        W_from_littles = 0.0
        littles_L_residual = 0.0
        littles_W_residual = 0.0

    node_littles_residuals = [
        abs(float(L_nodes[i]) - float(lam[i]) * float(W_nodes[i]))
        for i in range(m)
    ]
    node_littles_max_err = max(node_littles_residuals) if node_littles_residuals else 0.0

    bottleneck_node = int(np.argmax(rho))
    max_rho = float(rho[bottleneck_node])
    stability_margin = 1.0 - max_rho
    max_throughput_scale = (1.0 / max_rho) if max_rho > 0.0 else None

    # Optional product-form queuing stationary probability pi(n) = prod_i pi_i(n_i)
    product_form_cert: dict[str, Any] | None = None
    if sample_state is not None:
        marginals: list[float] = []
        log_joint = 0.0
        for i in range(m):
            ni = sample_state[i]
            ci = servers[i]
            ri = float(rho[i])
            if ri == 0.0:
                pi_ni = 1.0 if ni == 0 else 0.0
            elif ci == 1:
                pi_ni = (1.0 - ri) * (ri ** ni)
            else:
                a_i = float(lam[i]) / float(mu[i])
                log_p0_i = math.log(float(P0_nodes[i]))
                if ni < ci:
                    pi_ni = math.exp(log_p0_i + ni * math.log(a_i) - math.lgamma(ni + 1.0))
                else:
                    pi_ni = math.exp(log_p0_i + ci * math.log(a_i) - math.lgamma(ci + 1.0) + (ni - ci) * math.log(ri))
            marginals.append(pi_ni)
            log_joint = (log_joint + math.log(pi_ni)) if (pi_ni > 0.0 and math.isfinite(log_joint)) else float("-inf")
        joint_prob = math.exp(log_joint) if math.isfinite(log_joint) else 0.0
        product_form_cert = {
            "sample_state": sample_state,
            "marginal_probs": marginals,
            "joint_product_form_prob": joint_prob,
            "is_empty_state_prob": float(np.prod(P0_nodes)),
        }

    witness_body: dict[str, Any] = {
        "ok": True,
        "witness_type": "open_product_form_network",
        "inputs": {
            "external_arrivals": gamma.tolist(),
            "service_rates": mu.tolist(),
            "routing_matrix": P.tolist(),
            "servers": servers,
            "sample_state": sample_state,
        },
        "results": {
            "num_nodes": m,
            "stable": True,
            "spectral_radius_P": spectral_radius_P,
            "exit_probabilities": exit_probs.tolist(),
            "effective_arrivals_lambda": lam.tolist(),
            "utilizations_rho": rho.tolist(),
            "visit_ratios": visit_ratios.tolist(),
            "mean_queue_lengths_L": L_nodes.tolist(),
            "mean_waiting_queue_lengths_Lq": Lq_nodes.tolist(),
            "mean_sojourn_times_W": W_nodes.tolist(),
            "mean_waiting_times_Wq": Wq_nodes.tolist(),
            "idle_probabilities_P0": P0_nodes.tolist(),
            "queue_length_variances": var_N_nodes.tolist(),
            "erlang_c_delay_probs": erlang_c_nodes.tolist(),
            "total_throughput_Lambda": total_throughput,
            "total_exit_rate": total_exit_rate,
            "total_mean_jobs_L": total_L,
            "total_mean_waiting_jobs_Lq": total_Lq,
            "mean_network_sojourn_time_W": W_from_visits,
            "mean_network_sojourn_time_W_littles": W_from_littles,
            "bottleneck_node": bottleneck_node,
            "max_utilization_rho": max_rho,
            "stability_margin": stability_margin,
            "max_throughput_scale_factor": max_throughput_scale,
            "empty_network_probability": float(np.prod(P0_nodes)),
            "visit_matrix": V_mat.tolist(),
            "product_form": product_form_cert,
        },
        "certificates": {
            "traffic_equation_max_residual": traffic_residual,
            "flow_conservation_error": flow_conservation_error,
            "littles_law_L_residual": littles_L_residual,
            "littles_law_W_residual": littles_W_residual,
            "node_littles_law_max_residual": node_littles_max_err,
            "littles_law_verified": bool(littles_L_residual <= TOL_EQ and node_littles_max_err <= TOL_EQ),
            "stability_verified": True,
        },
    }
    return _sign_witness(witness_body)


# ---------------------------------------------------------------------------
# 5. Subsystem 2: Closed Gordon-Newell Queuing Networks (Buzen + MVA)
# ---------------------------------------------------------------------------

def _buzen_convolution_exact(x: np.ndarray, N: int) -> dict[str, Any]:
    """Overflow-immune exact Buzen convolution in log-domain + scaled linear domain.

    Given relative traffic intensities x_i = e_i / mu_i > 0 and population N >= 1:
    Computes exact log G(n) for n = 0..N, marginal distributions P(N_i = k),
    utilizations U_i(N), throughputs X_i(N) / e_i = G(N-1)/G(N), mean queue
    lengths L_i(N) = sum_{k=1}^N P(N_i >= k).
    """
    M = int(x.size)
    s = float(np.max(x))
    x_scaled = x / s  # all in (0, 1], max == 1.0
    log_x_scaled = np.log(x_scaled)

    # Exact log-space Buzen recurrence:
    # log_g[m, n] = log(exp(log_g[m-1, n]) + x_scaled[m] * exp(log_g[m, n-1]))
    # Strictly positive summands => zero catastrophic cancellation and zero overflow!
    log_g = np.empty(N + 1, dtype=np.float64)
    # Base m = 0: g(1, n) = x_scaled[0]^n
    ns = np.arange(N + 1, dtype=np.float64)
    log_g[:] = ns * log_x_scaled[0]

    for m in range(1, M):
        lx_m = float(log_x_scaled[m])
        # g(m, 0) = 1 => log_g[0] = 0.0 unchanged
        for n in range(1, N + 1):
            a = float(log_g[n])
            b = lx_m + float(log_g[n - 1])
            if a >= b:
                log_g[n] = a + math.log1p(math.exp(b - a))
            else:
                log_g[n] = b + math.log1p(math.exp(a - b))

    # log G_scaled(n) = log_g[n]; log G_unscaled(n) = log_g[n] + n * log(s)
    log_s = math.log(s)
    log_G_unscaled = log_g + ns * log_s
    log_G_N = float(log_G_unscaled[N])
    log_G_scaled_N = float(log_g[N])

    G_N_finite = (-700.0 < log_G_N < 700.0)
    G_N = math.exp(log_G_N) if G_N_finite else None
    G_scaled_N = math.exp(log_G_scaled_N) if (-700.0 < log_G_scaled_N < 700.0) else None

    # System reference throughput X_sys = G(N-1) / G(N)
    X_sys = math.exp(float(log_G_unscaled[N - 1]) - log_G_N)

    U = np.zeros(M, dtype=np.float64)
    L = np.zeros(M, dtype=np.float64)
    marginals: list[list[float]] = []

    for i in range(M):
        lx_i = float(log_x_scaled[i])
        # P(N_i >= k) = x_scaled[i]^k * G_scaled(N - k) / G_scaled(N)
        tail_probs = np.empty(N + 1, dtype=np.float64)
        tail_probs[0] = 1.0
        for k in range(1, N + 1):
            lp = k * lx_i + float(log_g[N - k]) - log_G_scaled_N
            tail_probs[k] = math.exp(lp) if lp > -745.0 else 0.0
        U[i] = float(tail_probs[1])
        L[i] = float(np.sum(tail_probs[1:]))
        # Exact marginal P(N_i = k) = P(N_i >= k) - P(N_i >= k + 1)
        pmf = np.empty(N + 1, dtype=np.float64)
        pmf[:N] = np.maximum(0.0, tail_probs[:N] - tail_probs[1:])
        pmf[N] = float(tail_probs[N])
        marginals.append(pmf.tolist())

    return {
        "scale_s": s,
        "log_G_N": log_G_N,
        "G_N": G_N,
        "G_N_finite_float64": G_N_finite,
        "log_G_scaled_N": log_G_scaled_N,
        "G_scaled_N": G_scaled_N,
        "X_sys": X_sys,
        "U": U,
        "L": L,
        "marginals": marginals,
    }


def _mva_exact(e: np.ndarray, mu: np.ndarray, N: int) -> dict[str, Any]:
    """Independent exact Mean Value Analysis (Reiser & Lavenberg 1980)."""
    M = int(e.size)
    inv_mu = 1.0 / mu
    L = np.zeros(M, dtype=np.float64)
    W = np.zeros(M, dtype=np.float64)
    X = np.zeros(M, dtype=np.float64)
    X_sys = 0.0

    for n in range(1, N + 1):
        W = inv_mu * (1.0 + L)
        denom = float(np.dot(e, W))
        X_sys = float(n) / denom
        X = e * X_sys
        L = X * W

    U = X * inv_mu
    return {
        "X_sys": X_sys,
        "L": L,
        "W": W,
        "X": X,
        "U": U,
    }


def _enumerate_closed_state_space(x: np.ndarray, N: int) -> dict[str, Any]:
    """Brute-force composition enumeration over k_1 + ... + k_M = N for small networks."""
    M = int(x.size)
    # Count compositions C(N + M - 1, M - 1)
    n_states = math.comb(N + M - 1, M - 1)
    if n_states > MAX_BRUTE_FORCE_STATES:
        return {"enumerated": False, "state_space_size": n_states}

    s = float(np.max(x))
    x_s = x / s
    weights: list[float] = []
    states: list[tuple[int, ...]] = []

    def _gen(idx: int, rem: int, cur: list[int], w: float) -> None:
        if idx == M - 1:
            cur.append(rem)
            states.append(tuple(cur))
            weights.append(w * (float(x_s[idx]) ** rem))
            cur.pop()
            return
        xi = float(x_s[idx])
        p = 1.0
        for k in range(rem + 1):
            cur.append(k)
            _gen(idx + 1, rem - k, cur, w * p)
            cur.pop()
            p *= xi

    _gen(0, N, [], 1.0)
    w_arr = np.array(weights, dtype=np.float64)
    G_scaled = float(np.sum(w_arr))
    probs = w_arr / G_scaled
    log_G = math.log(G_scaled) + N * math.log(s)

    L_enum = np.zeros(M, dtype=np.float64)
    U_enum = np.zeros(M, dtype=np.float64)
    for st, pr in zip(states, probs):
        for i, ki in enumerate(st):
            L_enum[i] += ki * float(pr)
            if ki >= 1:
                U_enum[i] += float(pr)

    return {
        "enumerated": True,
        "state_space_size": n_states,
        "log_G_N": log_G,
        "L": L_enum.tolist(),
        "U": U_enum.tolist(),
    }


def solve_closed_gordon_newell_network(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact Closed Gordon-Newell Network: Buzen convolution cross-checked against MVA."""
    if not isinstance(payload, Mapping):
        raise QueuingMarkovError("INVALID_PAYLOAD", "Payload must be a JSON object.")

    N = _as_int(payload.get("num_jobs"), "num_jobs", min_val=1, max_val=MAX_CLOSED_JOBS)
    mu = _as_float_vector(
        payload.get("service_rates"),
        "service_rates",
        min_len=1,
        max_len=MAX_CLOSED_STATIONS,
        min_val=0.0,
        strict_min=True,
    )
    M = int(mu.size)

    has_P = "routing_matrix" in payload and payload["routing_matrix"] is not None
    has_e = "visit_ratios" in payload and payload["visit_ratios"] is not None
    if not has_P and not has_e:
        raise QueuingMarkovError(
            "MISSING_ROUTING_OR_VISITS",
            "Provide either `routing_matrix` (irreducible stochastic) or `visit_ratios` (strictly positive).",
        )

    P_list: list[list[float]] | None = None
    visit_eq_residual = 0.0

    if has_P:
        P = _as_square_matrix(payload["routing_matrix"], "routing_matrix", expected_dim=M)
        if float(np.min(P)) < -TOL_ZERO:
            raise QueuingMarkovError("INVALID_STOCHASTIC_MATRIX", "Closed routing matrix has negative entry.")
        P = np.where(P < 0.0, 0.0, P)
        row_sums = np.sum(P, axis=1)
        if float(np.max(np.abs(row_sums - 1.0))) > 1e-8:
            raise QueuingMarkovError(
                "INVALID_STOCHASTIC_MATRIX",
                f"Closed routing matrix rows must sum to 1 (max error {float(np.max(np.abs(row_sums - 1.0))):.3e}).",
            )
        # Verify irreducibility of closed routing graph
        adj = [[j for j in range(M) if P[i, j] > 1e-15] for i in range(M)]
        struct = _analyze_directed_structure(adj, is_ctmc=False)
        if not struct["is_irreducible"]:
            raise QueuingMarkovError(
                "REDUCIBLE_CLOSED_NETWORK",
                "Closed Gordon-Newell routing matrix must be irreducible (single communicating class).",
                details={"sccs": struct["sccs"], "closed_classes": struct["closed_classes"]},
            )
        pi_P, _ = _solve_unique_stationary(P, is_ctmc=False)
        if float(np.min(pi_P)) <= 0.0:
            raise QueuingMarkovError("ZERO_VISIT_RATIO", "Solved visit ratio is non-positive.")
        if has_e:
            e = _as_float_vector(payload["visit_ratios"], "visit_ratios", expected_len=M, min_val=0.0, strict_min=True)
            # Check consistency: e must be proportional to pi_P (i.e. e P = e)
            visit_eq_residual = float(np.max(np.abs(e @ P - e))) / max(1.0, float(np.max(e)))
            if visit_eq_residual > 1e-8:
                raise QueuingMarkovError(
                    "INCONSISTENT_VISIT_RATIOS",
                    f"Provided visit_ratios do not satisfy e P = e (relative residual {visit_eq_residual:.3e}).",
                )
        else:
            # Canonical normalization e_0 = 1.0
            e = pi_P / pi_P[0]
            visit_eq_residual = float(np.max(np.abs(e @ P - e))) / max(1.0, float(np.max(e)))
        P_list = P.tolist()
    else:
        e = _as_float_vector(payload["visit_ratios"], "visit_ratios", expected_len=M, min_val=0.0, strict_min=True)

    # Relative service demands x_i = e_i / mu_i
    x = e / mu

    # 1. Exact Buzen convolution
    buzen = _buzen_convolution_exact(x, N)
    X_buzen = e * buzen["X_sys"]
    L_buzen = buzen["L"]
    U_buzen = buzen["U"]
    W_buzen = L_buzen / X_buzen

    # 2. Independent exact Mean Value Analysis (MVA)
    mva = _mva_exact(e, mu, N)
    L_mva = mva["L"]
    W_mva = mva["W"]
    X_mva = mva["X"]
    U_mva = mva["U"]

    # Cross-verification metrics (< 1e-10 required!)
    max_diff_L = float(np.max(np.abs(L_buzen - L_mva)))
    max_diff_W = float(np.max(np.abs(W_buzen - W_mva)))
    max_diff_X = float(np.max(np.abs(X_buzen - X_mva)))
    max_diff_U = float(np.max(np.abs(U_buzen - U_mva)))
    # Relative errors for scale-invariant safety when rates are huge/tiny
    rel_diff_W = float(np.max(np.abs(W_buzen - W_mva) / np.maximum(1.0, np.abs(W_mva))))
    rel_diff_X = float(np.max(np.abs(X_buzen - X_mva) / np.maximum(1.0, np.abs(X_mva))))
    max_cross_err = max(max_diff_L, rel_diff_W, rel_diff_X, max_diff_U)

    job_conservation_buzen_err = abs(float(np.sum(L_buzen)) - float(N))
    job_conservation_mva_err = abs(float(np.sum(L_mva)) - float(N))
    marginal_norm_max_err = max(abs(sum(pmf) - 1.0) for pmf in buzen["marginals"])

    # Optional brute-force state enumeration cross-check for small networks
    include_enum = bool(payload.get("verify_enumeration", False))
    enum_cert: dict[str, Any] | None = None
    if include_enum or math.comb(N + M - 1, M - 1) <= 1_000:
        enum_raw = _enumerate_closed_state_space(x, N)
        if enum_raw["enumerated"]:
            enum_L_err = float(np.max(np.abs(np.array(enum_raw["L"]) - L_buzen)))
            enum_logG_err = abs(float(enum_raw["log_G_N"]) - float(buzen["log_G_N"]))
            enum_cert = {
                "enumerated": True,
                "state_space_size": enum_raw["state_space_size"],
                "log_G_N_diff": enum_logG_err,
                "L_max_diff": enum_L_err,
            }
        else:
            enum_cert = {"enumerated": False, "state_space_size": enum_raw["state_space_size"]}

    include_marginals = bool(payload.get("include_marginals", N <= 50))
    witness_body: dict[str, Any] = {
        "ok": True,
        "witness_type": "closed_gordon_newell_network",
        "inputs": {
            "num_jobs": N,
            "service_rates": mu.tolist(),
            "routing_matrix": P_list,
            "visit_ratios": e.tolist(),
        },
        "results": {
            "num_stations": M,
            "num_jobs": N,
            "visit_ratios": e.tolist(),
            "relative_demands_x": x.tolist(),
            "buzen": {
                "G_N": buzen["G_N"],
                "G_N_finite_float64": buzen["G_N_finite_float64"],
                "log_G_N": buzen["log_G_N"],
                "scale_s": buzen["scale_s"],
                "G_scaled_N": buzen["G_scaled_N"],
                "system_throughput_X_sys": buzen["X_sys"],
                "mean_queue_lengths_L": L_buzen.tolist(),
                "mean_waiting_times_W": W_buzen.tolist(),
                "throughputs_X": X_buzen.tolist(),
                "utilizations_U": U_buzen.tolist(),
                "marginal_distributions": buzen["marginals"] if include_marginals else None,
            },
            "mva": {
                "system_throughput_X_sys": mva["X_sys"],
                "mean_queue_lengths_L": L_mva.tolist(),
                "mean_waiting_times_W": W_mva.tolist(),
                "throughputs_X": X_mva.tolist(),
                "utilizations_U": U_mva.tolist(),
            },
            "bottleneck_station": int(np.argmax(x)),
            "asymptotic_throughput_bound_X_sys": float(1.0 / np.max(x)),
            "enumeration_crosscheck": enum_cert,
        },
        "certificates": {
            "visit_equation_residual": visit_eq_residual,
            "buzen_vs_mva_max_diff_L": max_diff_L,
            "buzen_vs_mva_max_diff_W": max_diff_W,
            "buzen_vs_mva_max_diff_X": max_diff_X,
            "buzen_vs_mva_max_diff_U": max_diff_U,
            "buzen_vs_mva_rel_diff_W": rel_diff_W,
            "buzen_vs_mva_rel_diff_X": rel_diff_X,
            "buzen_vs_mva_agreement": bool(max_cross_err < TOL_STRICT),
            "job_conservation_buzen_error": job_conservation_buzen_err,
            "job_conservation_mva_error": job_conservation_mva_err,
            "marginal_normalization_max_error": marginal_norm_max_err,
        },
    }
    return _sign_witness(witness_body)


# ---------------------------------------------------------------------------
# 6. Subsystem 3: Exact Classical Queues (M/M/c, M/M/c/K, M/G/1)
# ---------------------------------------------------------------------------

def solve_mmc_erlang_c(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact M/M/c (Erlang-C) queue oracle with overflow-free identities."""
    if not isinstance(payload, Mapping):
        raise QueuingMarkovError("INVALID_PAYLOAD", "Payload must be a JSON object.")
    lam = _as_finite_float(payload.get("arrival_rate"), "arrival_rate", min_val=0.0, strict_min=False)
    mu = _as_finite_float(payload.get("service_rate"), "service_rate", min_val=0.0, strict_min=True)
    c = _as_int(payload.get("servers", 1), "servers", min_val=1, max_val=MAX_SERVERS)
    wait_t: float | None = None
    if "wait_threshold" in payload and payload["wait_threshold"] is not None:
        wait_t = _as_finite_float(payload["wait_threshold"], "wait_threshold", min_val=0.0)

    metrics = _mmc_metrics_core(lam, mu, c, wait_threshold=wait_t)
    witness_body: dict[str, Any] = {
        "ok": True,
        "witness_type": "mmc_erlang_c",
        "inputs": {
            "arrival_rate": lam,
            "service_rate": mu,
            "servers": c,
            "wait_threshold": wait_t,
        },
        "results": metrics,
        "certificates": {
            "stability_verified": True,
            "erlang_c_identity_verified": bool(metrics["erlang_c_identity_error"] <= TOL_STRICT),
            "littles_law_verified": bool(
                metrics["littles_law_L_error"] <= TOL_EQ and metrics["littles_law_Lq_error"] <= TOL_EQ
            ),
            "detailed_balance_verified": bool(metrics["detailed_balance_max_error"] <= TOL_EQ),
            "normalization_verified": bool(metrics["normalization_error"] <= TOL_EQ),
        },
    }
    return _sign_witness(witness_body)


def solve_mmck_finite_capacity(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact M/M/c/K finite-capacity queue (including Erlang-B when K == c)."""
    if not isinstance(payload, Mapping):
        raise QueuingMarkovError("INVALID_PAYLOAD", "Payload must be a JSON object.")
    lam = _as_finite_float(payload.get("arrival_rate"), "arrival_rate", min_val=0.0, strict_min=False)
    mu = _as_finite_float(payload.get("service_rate"), "service_rate", min_val=0.0, strict_min=True)
    c = _as_int(payload.get("servers", 1), "servers", min_val=1, max_val=MAX_SERVERS)
    K = _as_int(payload.get("capacity"), "capacity", min_val=c, max_val=MAX_MMCK_CAPACITY)

    a = lam / mu
    rho = a / c

    if lam == 0.0:
        probs = np.zeros(K + 1, dtype=np.float64)
        probs[0] = 1.0
    else:
        log_a = math.log(a)
        log_rho = math.log(rho)
        log_u = np.empty(K + 1, dtype=np.float64)
        log_u[0] = 0.0
        for n in range(1, c + 1):
            log_u[n] = n * log_a - math.lgamma(n + 1.0)
        log_u_c = float(log_u[c])
        for n in range(c + 1, K + 1):
            log_u[n] = log_u_c + (n - c) * log_rho
        log_Z = _logsumexp(log_u)
        probs = np.exp(log_u - log_Z)

    ns = np.arange(K + 1, dtype=np.float64)
    P_block = float(probs[K])
    lam_eff = lam * (1.0 - P_block)
    L = float(np.dot(ns, probs))
    L_q = float(np.dot(np.maximum(0.0, ns - c), probs))
    L_s = float(np.dot(np.minimum(ns, float(c)), probs))
    W = (L / lam_eff) if lam_eff > 0.0 else (1.0 / mu)
    W_q = (L_q / lam_eff) if lam_eff > 0.0 else 0.0

    # Independent certificates
    norm_err = abs(float(np.sum(probs)) - 1.0)
    carried_load_err = abs(L_s - (lam_eff / mu))
    decomp_err = abs(L - (L_q + L_s))
    littles_L_err = abs(L - lam_eff * W) if lam_eff > 0.0 else 0.0
    littles_Lq_err = abs(L_q - lam_eff * W_q) if lam_eff > 0.0 else 0.0
    mean_service_gap_err = abs((W - W_q) - (1.0 / mu)) if lam_eff > 0.0 else 0.0

    db_max_err = 0.0
    for n in range(K):
        lhs = lam * float(probs[n])
        rhs = min(n + 1, c) * mu * float(probs[n + 1])
        scale = max(1.0, abs(lhs), abs(rhs))
        db_max_err = max(db_max_err, abs(lhs - rhs) / scale)

    is_erlang_b_loss = (K == c)
    erlang_b_ref = _erlang_b_exact(c, a) if is_erlang_b_loss else None
    erlang_b_err = abs(P_block - erlang_b_ref) if erlang_b_ref is not None else None

    include_probs = bool(payload.get("include_state_probabilities", K <= 256))
    witness_body: dict[str, Any] = {
        "ok": True,
        "witness_type": "mmck_finite_capacity",
        "inputs": {
            "arrival_rate": lam,
            "service_rate": mu,
            "servers": c,
            "capacity": K,
        },
        "results": {
            "offered_load_a": a,
            "offered_rho": rho,
            "effective_arrival_rate": lam_eff,
            "blocking_probability_PK": P_block,
            "P0": float(probs[0]),
            "L": L,
            "L_q": L_q,
            "L_s": L_s,
            "W": W,
            "W_q": W_q,
            "is_erlang_b_loss_system": is_erlang_b_loss,
            "erlang_b_reference": erlang_b_ref,
            "erlang_b_match_error": erlang_b_err,
            "state_probabilities": probs.tolist() if include_probs else None,
        },
        "certificates": {
            "normalization_error": norm_err,
            "detailed_balance_max_error": db_max_err,
            "carried_load_error": carried_load_err,
            "queue_decomposition_error": decomp_err,
            "littles_law_L_error": littles_L_err,
            "littles_law_Lq_error": littles_Lq_err,
            "service_time_gap_error": mean_service_gap_err,
            "erlang_b_verified": (erlang_b_err <= TOL_STRICT) if erlang_b_err is not None else None,
            "all_checks_passed": bool(
                norm_err <= TOL_EQ
                and db_max_err <= TOL_EQ
                and carried_load_err <= TOL_EQ
                and decomp_err <= TOL_EQ
                and littles_L_err <= TOL_EQ
                and (erlang_b_err is None or erlang_b_err <= TOL_STRICT)
            ),
        },
    }
    return _sign_witness(witness_body)


def _extract_mg1_moments(payload: Mapping[str, Any]) -> tuple[float, float, float, float | None, str]:
    """Extract validated (E[S], Var(S), E[S^2], optional E[S^3], dist_label)."""
    dist = payload.get("service_distribution")
    if dist is not None:
        if not isinstance(dist, str):
            raise QueuingMarkovError("INVALID_TYPE", "`service_distribution` must be a string.")
        d_low = dist.strip().lower()
        if d_low == "exponential":
            if "service_rate" in payload and payload["service_rate"] is not None:
                mu = _as_finite_float(payload["service_rate"], "service_rate", min_val=0.0, strict_min=True)
                m1 = 1.0 / mu
            else:
                m1 = _as_finite_float(payload.get("mean_service_time"), "mean_service_time", min_val=0.0, strict_min=True)
            var_s = m1 * m1
            m2 = 2.0 * m1 * m1
            m3 = 6.0 * (m1 ** 3)
            return m1, var_s, m2, m3, "exponential"
        if d_low == "deterministic":
            if "mean_service_time" in payload and payload["mean_service_time"] is not None:
                m1 = _as_finite_float(payload["mean_service_time"], "mean_service_time", min_val=0.0, strict_min=True)
            else:
                mu = _as_finite_float(payload.get("service_rate"), "service_rate", min_val=0.0, strict_min=True)
                m1 = 1.0 / mu
            return m1, 0.0, m1 * m1, m1 ** 3, "deterministic"
        if d_low in ("erlang_k", "erlang", "gamma"):
            k = _as_finite_float(payload.get("shape_k"), "shape_k", min_val=0.0, strict_min=True)
            if d_low in ("erlang_k", "erlang") and abs(k - round(k)) > 1e-12:
                raise QueuingMarkovError("INVALID_PARAMETER", "Erlang shape_k must be a positive integer.")
            if "mean_service_time" in payload and payload["mean_service_time"] is not None:
                m1 = _as_finite_float(payload["mean_service_time"], "mean_service_time", min_val=0.0, strict_min=True)
            else:
                mu = _as_finite_float(payload.get("service_rate"), "service_rate", min_val=0.0, strict_min=True)
                m1 = 1.0 / mu
            # Gamma(shape=k, scale=theta) with k*theta = m1: E[S^r] = theta^r * k(k+1)...(k+r-1)
            theta = m1 / k
            var_s = k * theta * theta
            m2 = k * (k + 1.0) * (theta ** 2)
            m3 = k * (k + 1.0) * (k + 2.0) * (theta ** 3)
            return m1, var_s, m2, m3, d_low
        if d_low == "uniform":
            lo = _as_finite_float(payload.get("low"), "low", min_val=0.0)
            hi = _as_finite_float(payload.get("high"), "high", min_val=0.0, strict_min=True)
            if hi <= lo:
                raise QueuingMarkovError("OUT_OF_RANGE", "Uniform distribution requires high > low >= 0.")
            m1 = 0.5 * (lo + hi)
            var_s = ((hi - lo) ** 2) / 12.0
            m2 = (lo * lo + lo * hi + hi * hi) / 3.0
            m3 = 0.25 * (lo + hi) * (lo * lo + hi * hi)
            return m1, var_s, m2, m3, "uniform"
        if d_low == "hyperexponential":
            probs = _as_float_vector(payload.get("branch_probs"), "branch_probs", min_len=1, max_len=64, min_val=0.0)
            rates = _as_float_vector(payload.get("branch_rates"), "branch_rates", expected_len=int(probs.size), min_val=0.0, strict_min=True)
            if abs(float(np.sum(probs)) - 1.0) > 1e-8:
                raise QueuingMarkovError("INVALID_PROBABILITIES", "Hyperexponential branch_probs must sum to 1.")
            m1 = float(np.sum(probs / rates))
            m2 = float(np.sum(2.0 * probs / (rates ** 2)))
            m3 = float(np.sum(6.0 * probs / (rates ** 3)))
            var_s = max(0.0, m2 - m1 * m1)
            return m1, var_s, m2, m3, "hyperexponential"
        if d_low == "discrete":
            vals = _as_float_vector(payload.get("support"), "support", min_len=1, max_len=256, min_val=0.0)
            probs = _as_float_vector(payload.get("probs"), "probs", expected_len=int(vals.size), min_val=0.0)
            if abs(float(np.sum(probs)) - 1.0) > 1e-8:
                raise QueuingMarkovError("INVALID_PROBABILITIES", "Discrete service probs must sum to 1.")
            m1 = float(np.dot(probs, vals))
            if m1 <= 0.0:
                raise QueuingMarkovError("OUT_OF_RANGE", "Mean service time E[S] must be strictly positive.")
            m2 = float(np.dot(probs, vals ** 2))
            m3 = float(np.dot(probs, vals ** 3))
            var_s = max(0.0, m2 - m1 * m1)
            return m1, var_s, m2, m3, "discrete"
        raise QueuingMarkovError("UNKNOWN_DISTRIBUTION", f"Unsupported service_distribution: {dist!r}")

    # Raw moment mode
    if "mean_service_time" in payload and payload["mean_service_time"] is not None:
        m1 = _as_finite_float(payload["mean_service_time"], "mean_service_time", min_val=0.0, strict_min=True)
    elif "service_rate" in payload and payload["service_rate"] is not None:
        mu = _as_finite_float(payload["service_rate"], "service_rate", min_val=0.0, strict_min=True)
        m1 = 1.0 / mu
    else:
        raise QueuingMarkovError("MISSING_PARAMETER", "Provide `mean_service_time` or `service_rate`.")

    has_var = "service_variance" in payload and payload["service_variance"] is not None
    has_m2 = "second_moment" in payload and payload["second_moment"] is not None
    has_cv2 = "cv_squared" in payload and payload["cv_squared"] is not None
    if not (has_var or has_m2 or has_cv2):
        raise QueuingMarkovError(
            "MISSING_SECOND_MOMENT",
            "Provide `service_variance`, `second_moment`, `cv_squared`, or `service_distribution`.",
        )

    m2_cands: list[float] = []
    if has_var:
        v = _as_finite_float(payload["service_variance"], "service_variance", min_val=0.0)
        m2_cands.append(v + m1 * m1)
    if has_m2:
        m2_in = _as_finite_float(payload["second_moment"], "second_moment", min_val=0.0)
        if m2_in < m1 * m1 - 1e-12 * max(1.0, m1 * m1):
            raise QueuingMarkovError(
                "IMPOSSIBLE_MOMENTS",
                f"Cauchy-Schwarz violated: second_moment ({m2_in}) < mean_service_time^2 ({m1 * m1}).",
            )
        m2_cands.append(max(m1 * m1, m2_in))
    if has_cv2:
        cv2 = _as_finite_float(payload["cv_squared"], "cv_squared", min_val=0.0)
        m2_cands.append((1.0 + cv2) * m1 * m1)

    m2 = m2_cands[0]
    for other in m2_cands[1:]:
        if abs(other - m2) > 1e-8 * max(1.0, m2):
            raise QueuingMarkovError("INCONSISTENT_MOMENTS", "Provided second-moment parameters are mutually inconsistent.")
    var_s = max(0.0, m2 - m1 * m1)

    m3: float | None = None
    if "third_moment" in payload and payload["third_moment"] is not None:
        m3 = _as_finite_float(payload["third_moment"], "third_moment", min_val=0.0)
        # Stieltjes moment condition for S >= 0: E[S] * E[S^3] >= (E[S^2])^2
        min_m3 = (m2 * m2) / m1
        if m3 < min_m3 - 1e-10 * max(1.0, min_m3):
            raise QueuingMarkovError(
                "IMPOSSIBLE_MOMENTS",
                f"Stieltjes moment condition violated: E[S^3]={m3} < E[S^2]^2/E[S]={min_m3}.",
            )
        m3 = max(min_m3, m3)

    return m1, var_s, m2, m3, "general_moments"


def solve_mg1_pollaczek_khinchine(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact M/G/1 Pollaczek-Khinchine mean & Takacs variance certificate."""
    if not isinstance(payload, Mapping):
        raise QueuingMarkovError("INVALID_PAYLOAD", "Payload must be a JSON object.")

    lam = _as_finite_float(payload.get("arrival_rate"), "arrival_rate", min_val=0.0, strict_min=False)
    m1, var_s, m2, m3, dist_label = _extract_mg1_moments(payload)

    rho = lam * m1
    if rho >= 1.0 - 1e-15:
        raise QueuingMarkovError(
            "UNSTABLE_QUEUE",
            f"M/G/1 queue is unstable: rho = lambda * E[S] = {rho:.12g} >= 1.",
            details={"arrival_rate": lam, "mean_service_time": m1, "utilization_rho": rho},
        )

    cv_squared = var_s / (m1 * m1)
    mean_residual_life = m2 / (2.0 * m1)
    # Two equivalent formulations of Pollaczek-Khinchine cross-checked
    W_q = (lam * m2) / (2.0 * (1.0 - rho))
    W_q_cv_form = (rho * m1 * (1.0 + cv_squared)) / (2.0 * (1.0 - rho))
    W_q_residual_form = (rho / (1.0 - rho)) * mean_residual_life
    pk_identity_err = max(abs(W_q - W_q_cv_form), abs(W_q - W_q_residual_form))

    W = W_q + m1
    L_q = lam * W_q
    L = rho + L_q
    littles_L_err = abs(L - lam * W)
    littles_Lq_err = abs(L_q - (lam * lam * m2) / (2.0 * (1.0 - rho)))

    # Exact Takacs second moment & variances if E[S^3] is available, plus Stieltjes lower bound
    min_possible_m3 = (m2 * m2) / m1
    var_Wq_lower_bound = (W_q * W_q) + (lam * min_possible_m3) / (3.0 * (1.0 - rho))
    second_moment_Wq: float | None = None
    var_W_q: float | None = None
    var_W: float | None = None
    var_N: float | None = None
    if m3 is not None:
        second_moment_Wq = 2.0 * (W_q * W_q) + (lam * m3) / (3.0 * (1.0 - rho))
        var_W_q = max(0.0, second_moment_Wq - W_q * W_q)
        var_W = var_W_q + var_s
        # Distributional Little's Law for FIFO M/G/1: Var(N) = lambda^2 * Var(W) + L
        var_N = (lam * lam) * var_W + L

    witness_body: dict[str, Any] = {
        "ok": True,
        "witness_type": "mg1_pollaczek_khinchine",
        "inputs": {
            "arrival_rate": lam,
            "service_distribution": dist_label,
            "mean_service_time": m1,
            "service_variance": var_s,
            "second_moment": m2,
            "third_moment": m3,
        },
        "results": {
            "utilization_rho": rho,
            "stable": True,
            "P0": 1.0 - rho,
            "cv_squared": cv_squared,
            "mean_residual_life": mean_residual_life,
            "W_q": W_q,
            "W": W,
            "L_q": L_q,
            "L": L,
            "second_moment_W_q": second_moment_Wq,
            "var_W_q": var_W_q,
            "var_W": var_W,
            "var_N": var_N,
            "stieltjes_min_third_moment": min_possible_m3,
            "var_W_q_stieltjes_lower_bound": var_Wq_lower_bound,
            "mean_busy_period": m1 / (1.0 - rho),
        },
        "certificates": {
            "stability_verified": True,
            "cauchy_schwarz_moments_verified": bool(m2 >= m1 * m1 - TOL_ZERO),
            "stieltjes_third_moment_verified": (m3 >= min_possible_m3 - 1e-10 * max(1.0, min_possible_m3)) if m3 is not None else None,
            "pollaczek_khinchine_identity_error": pk_identity_err,
            "littles_law_L_error": littles_L_err,
            "littles_law_Lq_error": littles_Lq_err,
            "exact_variance_certified": bool(m3 is not None),
        },
    }
    return _sign_witness(witness_body)


# ---------------------------------------------------------------------------
# 7. Subsystem 4: DTMC & CTMC Stationary, Ergodic, Reversibility, Spectral & Absorbing
# ---------------------------------------------------------------------------

def _kolmogorov_cycle_certificate(mat: np.ndarray, *, is_ctmc: bool) -> dict[str, Any]:
    """Independent Kolmogorov cycle criterion reversibility certificate via spanning tree.

    Checks support symmetry and fundamental-cycle log-ratio balance WITHOUT using pi,
    and reconstructs potential stationary vector pi_kolm when reversible, OR emits an
    explicit violating cycle witness when non-reversible.
    """
    n = mat.shape[0]
    tol_edge = 1e-15
    tol_cycle = 1e-8

    # 1. Check support symmetry: M[i,j] > 0 <=> M[j,i] > 0 (i != j)
    for i in range(n):
        for j in range(i + 1, n):
            mij = float(mat[i, j])
            mji = float(mat[j, i])
            if (mij > tol_edge) != (mji > tol_edge):
                return {
                    "kolmogorov_reversible": False,
                    "support_symmetric": False,
                    "reason": "asymmetric_transition_support",
                    "max_cycle_log_imbalance": None,
                    "fundamental_cycles_checked": 0,
                    "violation_witness": {
                        "type": "asymmetric_edge",
                        "edge": [i, j] if mij > tol_edge else [j, i],
                        "forward_rate": mij if mij > tol_edge else mji,
                        "reverse_rate": mji if mij > tol_edge else mij,
                    },
                    "reconstructed_pi_from_potentials": None,
                }

    # Build undirected adjacency on symmetric off-diagonal positive transitions
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and float(mat[i, j]) > tol_edge:
                adj[i].append(j)

    # BFS spanning forest + tree potentials phi(v): log(pi_v / pi_u) = log(M[u,v] / M[v,u])
    parent = [-1] * n
    depth = [-1] * n
    phi = [0.0] * n
    tree_edges: set[tuple[int, int]] = set()
    components = 0

    for root in range(n):
        if depth[root] != -1:
            continue
        components += 1
        depth[root] = 0
        phi[root] = 0.0
        q: deque[int] = deque([root])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if depth[v] == -1:
                    depth[v] = depth[u] + 1
                    parent[v] = u
                    phi[v] = phi[u] + math.log(float(mat[u, v]) / float(mat[v, u]))
                    tree_edges.add((min(u, v), max(u, v)))
                    q.append(v)

    def _extract_tree_path(src: int, dst: int) -> list[int]:
        p_src: list[int] = []
        p_dst: list[int] = []
        a, b = src, dst
        while depth[a] > depth[b]:
            p_src.append(a)
            a = parent[a]
        while depth[b] > depth[a]:
            p_dst.append(b)
            b = parent[b]
        while a != b:
            p_src.append(a)
            p_dst.append(b)
            a = parent[a]
            b = parent[b]
        p_src.append(a)
        p_dst.reverse()
        return p_src + p_dst

    # Check every non-tree edge (u, v) with u < v
    cycles_checked = 0
    max_log_imbalance = 0.0
    worst_violation: dict[str, Any] | None = None

    for u in range(n):
        for v in adj[u]:
            if u < v and (u, v) not in tree_edges:
                cycles_checked += 1
                w_uv = math.log(float(mat[u, v]) / float(mat[v, u]))
                imbalance = abs(phi[u] + w_uv - phi[v])
                if imbalance > max_log_imbalance:
                    max_log_imbalance = imbalance
                if imbalance > tol_cycle and worst_violation is None:
                    # Cycle: u -> v -> (tree path v .. u)
                    tree_path = _extract_tree_path(v, u)
                    cycle = [u] + tree_path
                    fwd_prod = 1.0
                    rev_prod = 1.0
                    for idx in range(len(cycle) - 1):
                        a_node, b_node = cycle[idx], cycle[idx + 1]
                        fwd_prod *= float(mat[a_node, b_node])
                        rev_prod *= float(mat[b_node, a_node])
                    worst_violation = {
                        "type": "kolmogorov_cycle_imbalance",
                        "cycle": cycle,
                        "forward_product": fwd_prod,
                        "reverse_product": rev_prod,
                        "log_ratio_imbalance": imbalance,
                    }

    is_rev = worst_violation is None
    reconstructed_pi: list[float] | None = None
    if is_rev and components == 1:
        phi_arr = np.array(phi, dtype=np.float64)
        log_z = _logsumexp(phi_arr)
        reconstructed_pi = np.exp(phi_arr - log_z).tolist()

    return {
        "kolmogorov_reversible": is_rev,
        "support_symmetric": True,
        "reason": "all_fundamental_cycles_balanced" if is_rev else "cycle_product_mismatch",
        "max_cycle_log_imbalance": max_log_imbalance,
        "fundamental_cycles_checked": cycles_checked,
        "violation_witness": worst_violation,
        "reconstructed_pi_from_potentials": reconstructed_pi,
    }


def _cheeger_conductance(
    mat: np.ndarray,
    pi: np.ndarray,
    *,
    is_ctmc: bool,
    fiedler_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact Cheeger conductance Phi_* for n <= 16, or Fiedler sweep upper bound for n > 16."""
    n = int(pi.size)
    if n <= 1:
        return {
            "exact": True,
            "conductance_phi": 1.0,
            "bottleneck_subset": [],
            "subset_stationary_mass": 0.0,
        }

    # Edge flow matrix F[i, j] = pi[i] * M[i, j] for i != j
    F = pi[:, None] * mat
    np.fill_diagonal(F, 0.0)
    # Symmetrize flow for conductance (note: for any S, Q(S, S^c) = Q(S^c, S) in stationarity!)
    F_sym = 0.5 * (F + F.T)

    best_phi = float("inf")
    best_subset: list[int] = []
    best_mass = 0.0

    if n <= MAX_EXACT_CHEEGER_STATES:
        # Enumerate all nonempty proper subsets S with 0 < pi(S) <= 0.5 + 1e-12
        # To avoid checking both S and S^c when pi(S) == 0.5, iterate 1 .. (2^n - 2)
        for mask in range(1, (1 << n) - 1):
            idx = [i for i in range(n) if (mask >> i) & 1]
            pi_S = float(np.sum(pi[idx]))
            if pi_S <= 1e-15 or pi_S > 0.5 + 1e-12:
                continue
            comp = [i for i in range(n) if not ((mask >> i) & 1)]
            cut_flow = float(np.sum(F_sym[np.ix_(idx, comp)]))
            phi_S = cut_flow / pi_S
            if phi_S < best_phi:
                best_phi = phi_S
                best_subset = idx
                best_mass = pi_S
        if not math.isfinite(best_phi):
            # Degenerate case where single state has pi_i > 0.5 and all others have mass 0
            best_phi = 0.0
        return {
            "exact": True,
            "conductance_phi": float(best_phi),
            "bottleneck_subset": best_subset,
            "subset_stationary_mass": best_mass,
        }

    # Sweep cut along Fiedler eigenvector (valid upper bound on Phi_*)
    order = np.argsort(fiedler_vec) if fiedler_vec is not None else np.arange(n)
    for k in range(1, n):
        idx = [int(i) for i in order[:k]]
        comp = [int(i) for i in order[k:]]
        pi_S = float(np.sum(pi[idx]))
        pi_C = float(np.sum(pi[comp]))
        if pi_S <= 1e-15 or pi_C <= 1e-15:
            continue
        cut_flow = float(np.sum(F_sym[np.ix_(idx, comp)]))
        denom = min(pi_S, pi_C)
        phi_S = cut_flow / denom
        if phi_S < best_phi:
            best_phi = phi_S
            best_subset = sorted(idx if pi_S <= pi_C else comp)
            best_mass = denom
    if not math.isfinite(best_phi):
        best_phi = 0.0
    return {
        "exact": False,
        "conductance_phi": float(best_phi),
        "bottleneck_subset": best_subset,
        "subset_stationary_mass": best_mass,
    }


def _absorbing_chain_analysis(mat: np.ndarray, *, is_ctmc: bool, absorbing_states: list[int]) -> dict[str, Any]:
    """Exact fundamental matrix N, absorption probabilities B, expected time & variance."""
    n = mat.shape[0]
    abs_set = set(absorbing_states)
    trans_states = [i for i in range(n) if i not in abs_set]

    if not absorbing_states:
        raise QueuingMarkovError("NO_ABSORBING_STATES", "Chain has no absorbing states for absorbing analysis.")
    if not trans_states:
        raise QueuingMarkovError("ALL_STATES_ABSORBING", "Every state is absorbing; there are no transient states.")

    Q_T = mat[np.ix_(trans_states, trans_states)]
    R = mat[np.ix_(trans_states, absorbing_states)]
    nt = len(trans_states)

    M_inv_target = (-Q_T) if is_ctmc else (np.eye(nt, dtype=np.float64) - Q_T)
    # Check non-singularity (ensures every transient state can reach an absorbing state)
    cond = float(np.linalg.cond(M_inv_target))
    if not math.isfinite(cond) or cond > 1e13:
        raise QueuingMarkovError(
            "SINGULAR_FUNDAMENTAL_MATRIX",
            "Transient submatrix is singular (closed non-absorbing recurrent class exists).",
            details={"transient_states": trans_states, "absorbing_states": absorbing_states},
        )
    if not is_ctmc:
        spec_Q = float(np.max(np.abs(np.linalg.eigvals(Q_T))))
        if spec_Q >= 1.0 - 1e-11:
            raise QueuingMarkovError(
                "SINGULAR_FUNDAMENTAL_MATRIX",
                f"Sub-stochastic transient matrix has spectral radius {spec_Q:.12g} >= 1 (closed recurrent trap).",
            )

    N_mat = np.linalg.inv(M_inv_target)
    inv_residual = float(np.max(np.abs(M_inv_target @ N_mat - np.eye(nt, dtype=np.float64))))
    if float(np.min(N_mat)) < -1e-9:
        raise QueuingMarkovError("INVALID_FUNDAMENTAL_MATRIX", "Computed fundamental matrix has negative entries.")
    N_mat = np.where(N_mat < 0.0, 0.0, N_mat)

    ones = np.ones(nt, dtype=np.float64)
    exp_time = N_mat @ ones
    if is_ctmc:
        var_time = 2.0 * (N_mat @ exp_time) - (exp_time ** 2)
        time_eq_residual = float(np.max(np.abs((-Q_T) @ exp_time - ones)))
    else:
        var_time = (2.0 * N_mat - np.eye(nt, dtype=np.float64)) @ exp_time - (exp_time ** 2)
        time_eq_residual = float(np.max(np.abs(exp_time - (ones + Q_T @ exp_time))))
    var_time = np.maximum(0.0, var_time)

    B_mat = N_mat @ R
    B_mat = np.where((B_mat < 0.0) & (B_mat > -1e-12), 0.0, B_mat)
    B_row_err = float(np.max(np.abs(np.sum(B_mat, axis=1) - 1.0)))
    if is_ctmc:
        B_eq_residual = float(np.max(np.abs(Q_T @ B_mat + R)))
    else:
        B_eq_residual = float(np.max(np.abs(B_mat - (R + Q_T @ B_mat))))

    return {
        "transient_states": trans_states,
        "absorbing_states": absorbing_states,
        "fundamental_matrix_N": N_mat.tolist(),
        "expected_absorption_times": exp_time.tolist(),
        "absorption_time_variances": var_time.tolist(),
        "absorption_probabilities_B": B_mat.tolist(),
        "certificates": {
            "fundamental_inverse_residual": inv_residual,
            "expected_time_equation_residual": time_eq_residual,
            "absorption_prob_row_sum_error": B_row_err,
            "absorption_prob_harmonic_residual": B_eq_residual,
            "fundamental_nonnegative": bool(float(np.min(N_mat)) >= -TOL_ZERO),
            "all_checks_passed": bool(
                inv_residual <= TOL_EQ
                and time_eq_residual <= TOL_EQ
                and B_row_err <= TOL_EQ
                and B_eq_residual <= TOL_EQ
            ),
        },
    }


def _target_hitting_times(mat: np.ndarray, target_states: list[int], *, is_ctmc: bool) -> dict[str, Any]:
    """Exact expected hitting times E_i[tau_S] to target set S from every state i."""
    n = mat.shape[0]
    target_set = sorted(set(target_states))
    if not target_set or any(s < 0 or s >= n for s in target_set):
        raise QueuingMarkovError("INVALID_TARGET_STATES", "target_states must be valid state indices in [0, n-1].")
    if len(target_set) == n:
        return {
            "target_states": target_set,
            "expected_hitting_times": [0.0] * n,
            "equation_residual": 0.0,
        }
    non_target = [i for i in range(n) if i not in set(target_set)]
    Q_T = mat[np.ix_(non_target, non_target)]
    nt = len(non_target)
    A = (-Q_T) if is_ctmc else (np.eye(nt, dtype=np.float64) - Q_T)
    cond = float(np.linalg.cond(A))
    if not math.isfinite(cond) or cond > 1e13:
        raise QueuingMarkovError(
            "UNREACHABLE_TARGET_STATES",
            "Target set is not reachable from all states (hitting-time system singular).",
        )
    h_T = np.linalg.solve(A, np.ones(nt, dtype=np.float64))
    if float(np.min(h_T)) < -1e-9:
        raise QueuingMarkovError("UNREACHABLE_TARGET_STATES", "Target set cannot be reached with probability 1.")
    h_T = np.maximum(0.0, h_T)
    res = float(np.max(np.abs(A @ h_T - 1.0)))
    full_h = [0.0] * n
    for idx, st in enumerate(non_target):
        full_h[st] = float(h_T[idx])
    return {
        "target_states": target_set,
        "expected_hitting_times": full_h,
        "equation_residual": res,
    }


def solve_markov_chain_analysis(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact DTMC & CTMC analysis: stationary, ergodicity, reversibility, spectral/Cheeger, absorbing."""
    if not isinstance(payload, Mapping):
        raise QueuingMarkovError("INVALID_PAYLOAD", "Payload must be a JSON object.")

    chain_type = payload.get("chain_type", "dtmc")
    if not isinstance(chain_type, str) or chain_type.strip().lower() not in ("dtmc", "ctmc"):
        raise QueuingMarkovError("INVALID_CHAIN_TYPE", "`chain_type` must be 'dtmc' or 'ctmc'.")
    is_ctmc = chain_type.strip().lower() == "ctmc"

    analysis_mode = payload.get("analysis_mode", "ergodic")
    if not isinstance(analysis_mode, str) or analysis_mode.strip().lower() not in ("ergodic", "absorbing", "structure", "full"):
        raise QueuingMarkovError(
            "INVALID_ANALYSIS_MODE",
            "`analysis_mode` must be one of 'ergodic', 'absorbing', 'structure', 'full'.",
        )
    mode = analysis_mode.strip().lower()

    if is_ctmc:
        raw_mat = payload.get("generator_matrix", payload.get("matrix"))
        mat = _as_square_matrix(raw_mat, "generator_matrix", min_dim=1, max_dim=MAX_MARKOV_STATES)
        n = mat.shape[0]
        # Validate CTMC generator: off-diag >= 0, diag <= 0, row sums == 0
        off_mask = ~np.eye(n, dtype=bool)
        if n > 1 and float(np.min(mat[off_mask])) < -TOL_ZERO:
            raise QueuingMarkovError(
                "INVALID_GENERATOR_MATRIX",
                f"CTMC generator has negative off-diagonal rate: {float(np.min(mat[off_mask])):.6g}.",
            )
        if float(np.max(np.diag(mat))) > TOL_ZERO:
            raise QueuingMarkovError(
                "INVALID_GENERATOR_MATRIX",
                f"CTMC generator has positive diagonal entry: {float(np.max(np.diag(mat))):.6g}.",
            )
        row_sums = np.sum(mat, axis=1)
        if float(np.max(np.abs(row_sums))) > 1e-8:
            raise QueuingMarkovError(
                "INVALID_GENERATOR_MATRIX",
                f"CTMC generator rows must sum to 0 (max error {float(np.max(np.abs(row_sums))):.3e}).",
            )
        # Clean tiny numerical noise
        mat = np.where(off_mask & (mat < 0.0), 0.0, mat)
        np.fill_diagonal(mat, -np.sum(np.where(off_mask, mat, 0.0), axis=1))
        adj = [[j for j in range(n) if i != j and mat[i, j] > 1e-15] for i in range(n)]
    else:
        raw_mat = payload.get("transition_matrix", payload.get("matrix"))
        mat = _as_square_matrix(raw_mat, "transition_matrix", min_dim=1, max_dim=MAX_MARKOV_STATES)
        n = mat.shape[0]
        if float(np.min(mat)) < -TOL_ZERO:
            raise QueuingMarkovError(
                "INVALID_STOCHASTIC_MATRIX",
                f"DTMC transition matrix has negative probability: {float(np.min(mat)):.6g}.",
            )
        mat = np.where(mat < 0.0, 0.0, mat)
        row_sums = np.sum(mat, axis=1)
        if float(np.max(np.abs(row_sums - 1.0))) > 1e-8:
            raise QueuingMarkovError(
                "INVALID_STOCHASTIC_MATRIX",
                f"DTMC rows must sum to 1 (max error {float(np.max(np.abs(row_sums - 1.0))):.3e}).",
            )
        adj = [[j for j in range(n) if mat[i, j] > 1e-15] for i in range(n)]

    mixing_eps = _as_finite_float(payload.get("mixing_epsilon", 0.25), "mixing_epsilon", min_val=1e-12, max_val=0.499999)
    target_states: list[int] | None = None
    if "target_states" in payload and payload["target_states"] is not None:
        target_states = _as_int_vector(payload["target_states"], "target_states", min_len=1, max_len=n, min_val=0, max_val=n - 1)

    structure = _analyze_directed_structure(adj, is_ctmc=is_ctmc)

    # Absorbing-only mode
    if mode == "absorbing":
        abs_res = _absorbing_chain_analysis(mat, is_ctmc=is_ctmc, absorbing_states=structure["absorbing_states"])
        hit_res = _target_hitting_times(mat, target_states, is_ctmc=is_ctmc) if target_states is not None else None
        witness_body: dict[str, Any] = {
            "ok": True,
            "witness_type": "markov_chain_analysis",
            "inputs": {
                "chain_type": "ctmc" if is_ctmc else "dtmc",
                "analysis_mode": mode,
                "matrix": mat.tolist(),
                "mixing_epsilon": mixing_eps,
                "target_states": target_states,
            },
            "results": {
                "structure": structure,
                "stationary": None,
                "reversibility": None,
                "spectral_and_mixing": None,
                "absorbing": abs_res,
                "hitting_times": hit_res,
            },
            "certificates": {
                "absorbing_verified": abs_res["certificates"]["all_checks_passed"],
                "fundamental_inverse_residual": abs_res["certificates"]["fundamental_inverse_residual"],
                "absorption_prob_row_sum_error": abs_res["certificates"]["absorption_prob_row_sum_error"],
            },
        }
        return _sign_witness(witness_body)

    # Structure-only mode (permits arbitrary reducible chains without requiring unique stationary)
    if mode == "structure":
        hit_res = _target_hitting_times(mat, target_states, is_ctmc=is_ctmc) if target_states is not None else None
        witness_body = {
            "ok": True,
            "witness_type": "markov_chain_analysis",
            "inputs": {
                "chain_type": "ctmc" if is_ctmc else "dtmc",
                "analysis_mode": mode,
                "matrix": mat.tolist(),
                "mixing_epsilon": mixing_eps,
                "target_states": target_states,
            },
            "results": {
                "structure": structure,
                "stationary": None,
                "reversibility": None,
                "spectral_and_mixing": None,
                "absorbing": None,
                "hitting_times": hit_res,
            },
            "certificates": {
                "structure_verified": True,
            },
        }
        return _sign_witness(witness_body)

    # Ergodic / Full mode: require unique stationary distribution (reject multi-closed-class reducible chains!)
    if not structure["has_unique_stationary"]:
        raise QueuingMarkovError(
            "REDUCIBLE_NON_UNIQUE_STATIONARY",
            f"Chain is reducible with {len(structure['closed_classes'])} closed communicating classes; stationary distribution is not unique.",
            details={
                "is_irreducible": False,
                "closed_classes": structure["closed_classes"],
                "transient_classes": structure["transient_classes"],
                "absorbing_states": structure["absorbing_states"],
            },
        )

    pi, stat_res = _solve_unique_stationary(mat, is_ctmc=is_ctmc)
    pi_min = float(np.min(pi))
    stat_sum_err = abs(float(np.sum(pi)) - 1.0)

    # Reversibility: Detailed Balance AND Kolmogorov Cycle Criterion
    # Note: detailed balance & Kolmogorov on strictly positive support (irreducible chains)
    if is_ctmc:
        flow_mat = pi[:, None] * mat
        off_mask = ~np.eye(n, dtype=bool)
        db_diff = np.abs(flow_mat - flow_mat.T)
        db_max_err = float(np.max(db_diff[off_mask])) if n > 1 else 0.0
    else:
        flow_mat = pi[:, None] * mat
        db_max_err = float(np.max(np.abs(flow_mat - flow_mat.T)))

    detailed_balance_holds = db_max_err <= 1e-8
    if structure["is_irreducible"]:
        kolm_cert = _kolmogorov_cycle_certificate(mat, is_ctmc=is_ctmc)
    else:
        # Unichain: restrict Kolmogorov cycle criterion to the recurrent support C = closed_classes[0]
        rec_nodes = structure["closed_classes"][0]
        rec_mat = mat[np.ix_(rec_nodes, rec_nodes)]
        kolm_cert = _kolmogorov_cycle_certificate(rec_mat, is_ctmc=is_ctmc)
        kolm_cert["evaluated_on_recurrent_support"] = rec_nodes
        if kolm_cert["reconstructed_pi_from_potentials"] is not None:
            full_rec_pi = [0.0] * n
            for idx_r, st_r in enumerate(rec_nodes):
                full_rec_pi[st_r] = float(kolm_cert["reconstructed_pi_from_potentials"][idx_r])
            kolm_cert["reconstructed_pi_from_potentials"] = full_rec_pi

    kolm_pi_diff: float | None = None
    if kolm_cert["reconstructed_pi_from_potentials"] is not None:
        kolm_pi_diff = float(np.max(np.abs(np.array(kolm_cert["reconstructed_pi_from_potentials"]) - pi)))

    # Spectral, Cheeger & Mixing-Time Analysis (for irreducible chains where pi_min > 0)
    spectral_res: dict[str, Any] | None = None
    if structure["is_irreducible"] and pi_min > 1e-15:
        sqrt_pi = np.sqrt(pi)
        inv_sqrt_pi = 1.0 / sqrt_pi
        is_rev = bool(detailed_balance_holds and kolm_cert["kolmogorov_reversible"])

        if not is_ctmc:
            if n == 1:
                spectral_res = {
                    "reversible_spectral_path": True,
                    "eigenvalues_real_sorted": [1.0],
                    "lambda_2": 0.0,
                    "slem": 0.0,
                    "absolute_spectral_gap": 1.0,
                    "right_spectral_gap": 1.0,
                    "relaxation_time": 1.0,
                    "cheeger": _cheeger_conductance(mat, pi, is_ctmc=False),
                    "cheeger_inequality_holds": True,
                    "mixing_epsilon": mixing_eps,
                    "mixing_time_lower_bound": 0.0,
                    "mixing_time_upper_bound": 0,
                    "mixing_time_lpw_upper_bound": 0.0,
                    "empirical_tv_at_upper_bound": 0.0,
                    "mixes": True,
                }
            else:
                # Additive reversibilization P_add = 0.5*(P + P_tilde) for Cheeger Fiedler sweep
                P_tilde = (pi[None, :] * mat.T) / pi[:, None]
                P_add = 0.5 * (mat + P_tilde)
                S_add = (sqrt_pi[:, None] * P_add) * inv_sqrt_pi[None, :]
                S_add = 0.5 * (S_add + S_add.T)
                evals_add, evecs_add = np.linalg.eigh(S_add)
                idx_desc = np.argsort(evals_add)[::-1]
                evals_add = evals_add[idx_desc]
                evecs_add = evecs_add[:, idx_desc]
                fiedler_vec = evecs_add[:, 1] * inv_sqrt_pi

                cheeger = _cheeger_conductance(mat, pi, is_ctmc=False, fiedler_vec=fiedler_vec)
                phi_star = cheeger["conductance_phi"]

                if is_rev:
                    S = (sqrt_pi[:, None] * mat) * inv_sqrt_pi[None, :]
                    S = 0.5 * (S + S.T)
                    evals = np.sort(np.linalg.eigvalsh(S))[::-1]
                    evals = np.clip(evals, -1.0, 1.0)
                    lambda_2 = float(evals[1])
                    lambda_n = float(evals[-1])
                    slem = float(max(abs(lambda_2), abs(lambda_n)))
                    abs_gap = max(0.0, 1.0 - slem)
                    right_gap = max(0.0, 1.0 - lambda_2)
                    # Cheeger inequality: Phi_*^2 / 2 <= 1 - lambda_2 <= 2 * Phi_*
                    if cheeger["exact"]:
                        cheeger_holds = bool((phi_star * phi_star) / 2.0 - 1e-8 <= right_gap <= 2.0 * phi_star + 1e-8)
                    else:
                        cheeger_holds = bool(right_gap <= 2.0 * phi_star + 1e-8)

                    if abs_gap > 1e-14:
                        t_rel = 1.0 / abs_gap
                        if slem <= 1e-15:
                            t_upper = 1
                            t_lower = 0.0
                            t_lpw_upper = 1.0
                        else:
                            log_slem = -math.log(slem)
                            num_u = math.log(1.0 / (2.0 * mixing_eps * math.sqrt(pi_min)))
                            t_upper = max(0, int(math.ceil(num_u / log_slem))) if num_u > 0.0 else 0
                            t_lpw_upper = t_rel * math.log(1.0 / (mixing_eps * pi_min))
                            # Exact lower bound from LPW Theorem 12.5 & bottleneck ratio
                            t_lower_spec = max(0.0, (t_rel - 1.0) * math.log(1.0 / (2.0 * mixing_eps)))
                            t_lower_cheeger = ((1.0 - 2.0 * mixing_eps) / (2.0 * phi_star)) if (cheeger["exact"] and phi_star > 0.0) else 0.0
                            t_lower = max(t_lower_spec, t_lower_cheeger)
                        mixes = True
                    else:
                        t_rel = None
                        t_upper = None
                        t_lpw_upper = None
                        t_lower = None
                        mixes = False

                    # Empirical TV check at t_upper via fast matrix_power
                    emp_tv: float | None = None
                    if t_upper is not None and t_upper <= 10_000_000:
                        Pt = np.linalg.matrix_power(mat, t_upper)
                        emp_tv = float(0.5 * np.max(np.sum(np.abs(Pt - pi[None, :]), axis=1)))

                    spectral_res = {
                        "reversible_spectral_path": True,
                        "eigenvalues_real_sorted": evals.tolist(),
                        "lambda_2": lambda_2,
                        "lambda_min": lambda_n,
                        "slem": slem,
                        "absolute_spectral_gap": abs_gap,
                        "right_spectral_gap": right_gap,
                        "relaxation_time": t_rel,
                        "cheeger": cheeger,
                        "cheeger_inequality_holds": cheeger_holds,
                        "mixing_epsilon": mixing_eps,
                        "mixing_time_lower_bound": t_lower,
                        "mixing_time_upper_bound": t_upper,
                        "mixing_time_lpw_upper_bound": t_lpw_upper,
                        "empirical_tv_at_upper_bound": emp_tv,
                        "mixes": mixes,
                    }
                else:
                    # Non-reversible DTMC: full complex spectrum + Fill (1991) multiplicative reversibilization
                    eigs = np.linalg.eigvals(mat)
                    mags = np.sort(np.abs(eigs))[::-1]
                    slem = float(min(1.0, mags[1]))
                    abs_gap = max(0.0, 1.0 - slem)

                    # Multiplicative reversibilization M = P * P_tilde (Fill 1991)
                    M_mult = mat @ P_tilde
                    S_mult = (sqrt_pi[:, None] * M_mult) * inv_sqrt_pi[None, :]
                    S_mult = 0.5 * (S_mult + S_mult.T)
                    evals_mult = np.sort(np.linalg.eigvalsh(S_mult))[::-1]
                    evals_mult = np.clip(evals_mult, 0.0, 1.0)
                    beta_mult = float(evals_mult[1])  # second eigenvalue of P * P_tilde
                    fill_gap = max(0.0, 1.0 - beta_mult)

                    # Additive reversibilization right spectral gap satisfies Cheeger inequality!
                    add_right_gap = max(0.0, 1.0 - float(evals_add[1]))
                    if cheeger["exact"]:
                        cheeger_holds = bool((phi_star * phi_star) / 2.0 - 1e-8 <= add_right_gap <= 2.0 * phi_star + 1e-8)
                    else:
                        cheeger_holds = bool(add_right_gap <= 2.0 * phi_star + 1e-8)

                    t_upper = None
                    t_lower = None
                    emp_tv = None
                    mixes = bool(structure["is_ergodic"])
                    if mixes and beta_mult < 1.0 - 1e-14:
                        if beta_mult <= 1e-15:
                            t_upper = 1
                        else:
                            num_u = 2.0 * math.log(1.0 / (2.0 * mixing_eps * math.sqrt(pi_min)))
                            t_upper = max(0, int(math.ceil(num_u / (-math.log(beta_mult))))) if num_u > 0.0 else 0
                        if cheeger["exact"] and phi_star > 0.0:
                            t_lower = (1.0 - 2.0 * mixing_eps) / (2.0 * phi_star)
                        else:
                            t_lower = 0.0
                        if t_upper is not None and t_upper <= 10_000_000:
                            Pt = np.linalg.matrix_power(mat, t_upper)
                            emp_tv = float(0.5 * np.max(np.sum(np.abs(Pt - pi[None, :]), axis=1)))
                    elif mixes and cheeger["exact"] and phi_star > 0.0:
                        t_lower = (1.0 - 2.0 * mixing_eps) / (2.0 * phi_star)

                    spectral_res = {
                        "reversible_spectral_path": False,
                        "eigenvalue_moduli_sorted": mags.tolist(),
                        "slem": slem,
                        "absolute_spectral_gap": abs_gap,
                        "fill_multiplicative_lambda2": beta_mult,
                        "fill_spectral_gap": fill_gap,
                        "additive_reversibilization_gap": add_right_gap,
                        "relaxation_time": (1.0 / abs_gap) if abs_gap > 1e-14 else None,
                        "cheeger": cheeger,
                        "cheeger_inequality_holds": cheeger_holds,
                        "mixing_epsilon": mixing_eps,
                        "mixing_time_lower_bound": t_lower,
                        "mixing_time_upper_bound": t_upper,
                        "empirical_tv_at_upper_bound": emp_tv,
                        "mixes": mixes,
                    }
        else:
            # CTMC spectral, Cheeger (Lawler-Sokal) & mixing bounds
            if n == 1:
                spectral_res = {
                    "reversible_spectral_path": True,
                    "eigenvalues_real_sorted": [0.0],
                    "spectral_gap_gamma": 0.0,
                    "q_max": 0.0,
                    "relaxation_time": 0.0,
                    "cheeger": _cheeger_conductance(mat, pi, is_ctmc=True),
                    "cheeger_inequality_holds": True,
                    "mixing_epsilon": mixing_eps,
                    "mixing_time_lower_bound": 0.0,
                    "mixing_time_upper_bound": 0.0,
                    "mixes": True,
                }
            else:
                q_max = float(np.max(-np.diag(mat)))
                Q_tilde = (pi[None, :] * mat.T) / pi[:, None]
                Q_add = 0.5 * (mat + Q_tilde)
                S_add = (sqrt_pi[:, None] * Q_add) * inv_sqrt_pi[None, :]
                S_add = 0.5 * (S_add + S_add.T)
                evals_add, evecs_add = np.linalg.eigh(S_add)
                idx_desc = np.argsort(evals_add)[::-1]
                evals_add = evals_add[idx_desc]
                evecs_add = evecs_add[:, idx_desc]
                fiedler_vec = evecs_add[:, 1] * inv_sqrt_pi

                cheeger = _cheeger_conductance(mat, pi, is_ctmc=True, fiedler_vec=fiedler_vec)
                phi_q = cheeger["conductance_phi"]

                if is_rev:
                    S_q = (sqrt_pi[:, None] * mat) * inv_sqrt_pi[None, :]
                    S_q = 0.5 * (S_q + S_q.T)
                    evals = np.sort(np.linalg.eigvalsh(S_q))[::-1]
                    gamma_q = max(0.0, -float(evals[1]))
                    t_rel = (1.0 / gamma_q) if gamma_q > 1e-14 else None
                    # Lawler-Sokal CTMC Cheeger inequality: Phi_Q^2 / (2 * q_max) <= gamma_Q <= 2 * Phi_Q
                    if cheeger["exact"] and q_max > 0.0:
                        cheeger_holds = bool((phi_q * phi_q) / (2.0 * q_max) - 1e-8 <= gamma_q <= 2.0 * phi_q + 1e-8)
                    else:
                        cheeger_holds = bool(gamma_q <= 2.0 * phi_q + 1e-8)

                    if gamma_q > 1e-14:
                        num_u = math.log(1.0 / (2.0 * mixing_eps * math.sqrt(pi_min)))
                        t_upper = max(0.0, num_u / gamma_q)
                        t_lower = max(0.0, math.log(1.0 / (2.0 * mixing_eps)) / gamma_q)
                    else:
                        t_upper = None
                        t_lower = None
                    spectral_res = {
                        "reversible_spectral_path": True,
                        "eigenvalues_real_sorted": evals.tolist(),
                        "spectral_gap_gamma": gamma_q,
                        "q_max": q_max,
                        "relaxation_time": t_rel,
                        "cheeger": cheeger,
                        "cheeger_inequality_holds": cheeger_holds,
                        "mixing_epsilon": mixing_eps,
                        "mixing_time_lower_bound": t_lower,
                        "mixing_time_upper_bound": t_upper,
                        "mixes": bool(gamma_q > 1e-14),
                    }
                else:
                    eigs = np.linalg.eigvals(mat)
                    reals = np.sort(np.real(eigs))[::-1]
                    gamma_q = max(0.0, -float(reals[1]))
                    add_gamma = max(0.0, -float(evals_add[1]))
                    if cheeger["exact"] and q_max > 0.0:
                        cheeger_holds = bool((phi_q * phi_q) / (2.0 * q_max) - 1e-8 <= add_gamma <= 2.0 * phi_q + 1e-8)
                    else:
                        cheeger_holds = bool(add_gamma <= 2.0 * phi_q + 1e-8)
                    # Continuous-time reversible additive gap controls L2 decay: ||P_t - pi||_2 <= e^{-add_gamma * t}
                    # Hence ||P_t(x,.) - pi||_TV <= 0.5 / sqrt(pi_min) * e^{-add_gamma * t} (Fill 1991 CTMC theorem!)
                    if add_gamma > 1e-14:
                        num_u = math.log(1.0 / (2.0 * mixing_eps * math.sqrt(pi_min)))
                        t_upper = max(0.0, num_u / add_gamma)
                    else:
                        t_upper = None
                    spectral_res = {
                        "reversible_spectral_path": False,
                        "eigenvalue_real_parts_sorted": reals.tolist(),
                        "spectral_gap_gamma": gamma_q,
                        "additive_reversibilization_gap": add_gamma,
                        "q_max": q_max,
                        "relaxation_time": (1.0 / gamma_q) if gamma_q > 1e-14 else None,
                        "cheeger": cheeger,
                        "cheeger_inequality_holds": cheeger_holds,
                        "mixing_epsilon": mixing_eps,
                        "mixing_time_lower_bound": None,
                        "mixing_time_upper_bound": t_upper,
                        "mixes": bool(gamma_q > 1e-14),
                    }

    # Mean return times (Kac's Lemma: E_i[tau_i^+] = 1 / pi_i for irreducible DTMC)
    kac_return_times = ([1.0 / float(p) for p in pi] if (not is_ctmc and structure["is_irreducible"] and pi_min > 1e-15) else None)

    hit_res = _target_hitting_times(mat, target_states, is_ctmc=is_ctmc) if target_states is not None else None
    abs_res = None
    if mode == "full" and structure["absorbing_states"] and len(structure["absorbing_states"]) < n:
        abs_res = _absorbing_chain_analysis(mat, is_ctmc=is_ctmc, absorbing_states=structure["absorbing_states"])

    rev_agree = bool(detailed_balance_holds == kolm_cert["kolmogorov_reversible"])

    witness_body = {
        "ok": True,
        "witness_type": "markov_chain_analysis",
        "inputs": {
            "chain_type": "ctmc" if is_ctmc else "dtmc",
            "analysis_mode": mode,
            "matrix": mat.tolist(),
            "mixing_epsilon": mixing_eps,
            "target_states": target_states,
        },
        "results": {
            "structure": structure,
            "stationary": {
                "pi": pi.tolist(),
                "pi_min": pi_min,
                "balance_max_residual": stat_res,
                "sum_error": stat_sum_err,
                "kac_mean_return_times": kac_return_times,
            },
            "reversibility": {
                "detailed_balance_holds": detailed_balance_holds,
                "detailed_balance_max_error": db_max_err,
                "kolmogorov_cycle_certificate": kolm_cert,
                "kolmogorov_reconstructed_pi_max_diff": kolm_pi_diff,
                "detailed_balance_matches_kolmogorov": rev_agree,
                "is_reversible": bool(detailed_balance_holds and kolm_cert["kolmogorov_reversible"]),
            },
            "spectral_and_mixing": spectral_res,
            "absorbing": abs_res,
            "hitting_times": hit_res,
        },
        "certificates": {
            "stationary_verified": bool(stat_res <= TOL_EQ and stat_sum_err <= TOL_EQ and pi_min >= -TOL_ZERO),
            "reversibility_criteria_consistent": rev_agree,
            "cheeger_inequality_verified": spectral_res["cheeger_inequality_holds"] if spectral_res is not None else None,
            "empirical_tv_within_epsilon": (
                bool(spectral_res["empirical_tv_at_upper_bound"] <= mixing_eps + 1e-12)
                if (spectral_res is not None and spectral_res.get("empirical_tv_at_upper_bound") is not None)
                else None
            ),
        },
    }
    return _sign_witness(witness_body)


# ---------------------------------------------------------------------------
# 8. Subsystem 5: Martingale, Doob OST, Ville, Azuma-Hoeffding & Freedman
# ---------------------------------------------------------------------------

def _freedman_bounds(V: float, M: float, eps: float) -> tuple[float, float]:
    """Return (freedman_bernstein_bound, freedman_exact_bennett_bound) for upper tail >= eps."""
    if eps <= 0.0:
        return 1.0, 1.0
    if V == 0.0:
        return 0.0, 0.0
    if M == 0.0:
        return 0.0, 0.0
    # Bernstein form: exp(-eps^2 / (2 * (V + M * eps / 3)))
    exp_bern = -(eps * eps) / (2.0 * (V + (M * eps) / 3.0))
    b_bern = math.exp(exp_bern) if exp_bern > -745.0 else 0.0
    # Exact Bennett-Freedman form: exp(-(V / M^2) * h(M * eps / V)), h(u) = (1+u)ln(1+u) - u
    u = (M * eps) / V
    h_u = (1.0 + u) * math.log1p(u) - u
    exp_benn = -(V / (M * M)) * h_u
    b_benn = math.exp(exp_benn) if exp_benn > -745.0 else 0.0
    return min(1.0, b_bern), min(1.0, b_benn)


def _solve_parametric_concentration(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Direct parametric Azuma-Hoeffding, Freedman & Ville concentration certificates."""
    eps = _as_finite_float(payload.get("tail_epsilon"), "tail_epsilon", min_val=0.0, strict_min=True)
    process_type = str(payload.get("process_type", "martingale")).strip().lower()
    if process_type not in ("martingale", "submartingale", "supermartingale"):
        raise QueuingMarkovError("INVALID_PROCESS_TYPE", "`process_type` must be martingale, submartingale, or supermartingale.")

    azuma_res: dict[str, Any] | None = None
    if "increment_bounds_c" in payload and payload["increment_bounds_c"] is not None:
        c_vec = _as_float_vector(
            payload["increment_bounds_c"],
            "increment_bounds_c",
            min_len=1,
            max_len=MAX_PARAMETRIC_HORIZON,
            min_val=0.0,
        )
        sum_c2 = float(np.sum(c_vec ** 2))
        if sum_c2 == 0.0:
            one_sided = 0.0
            two_sided = 0.0
        else:
            ex = -(eps * eps) / (2.0 * sum_c2)
            one_sided = math.exp(ex) if ex > -745.0 else 0.0
            two_sided = min(1.0, 2.0 * one_sided)
        azuma_res = {
            "horizon_T": int(c_vec.size),
            "sum_c_squared": sum_c2,
            "epsilon": eps,
            "upper_tail_bound": one_sided if process_type in ("martingale", "supermartingale") else None,
            "lower_tail_bound": one_sided if process_type in ("martingale", "submartingale") else None,
            "two_sided_bound": two_sided if process_type == "martingale" else None,
        }

    freedman_res: dict[str, Any] | None = None
    if "predictable_quadratic_variation_V" in payload and payload["predictable_quadratic_variation_V"] is not None:
        V = _as_finite_float(payload["predictable_quadratic_variation_V"], "predictable_quadratic_variation_V", min_val=0.0)
        M = _as_finite_float(payload.get("max_increment_M"), "max_increment_M", min_val=0.0)
        b_bern, b_benn = _freedman_bounds(V, M, eps)
        freedman_res = {
            "V": V,
            "M": M,
            "epsilon": eps,
            "upper_tail_bernstein_bound": b_bern if process_type in ("martingale", "supermartingale") else None,
            "upper_tail_exact_bennett_bound": b_benn if process_type in ("martingale", "supermartingale") else None,
            "two_sided_bernstein_bound": min(1.0, 2.0 * b_bern) if process_type == "martingale" else None,
            "two_sided_exact_bennett_bound": min(1.0, 2.0 * b_benn) if process_type == "martingale" else None,
            "bennett_tighter_than_bernstein": bool(b_benn <= b_bern + 1e-15),
        }

    ville_res: dict[str, Any] | None = None
    if "ville_threshold" in payload and payload["ville_threshold"] is not None:
        alpha = _as_finite_float(payload["ville_threshold"], "ville_threshold", min_val=0.0, strict_min=True)
        x0 = _as_finite_float(payload.get("initial_value_X0"), "initial_value_X0", min_val=0.0)
        applicable = process_type in ("martingale", "supermartingale")
        ville_res = {
            "applicable": applicable,
            "initial_value_X0": x0,
            "threshold_alpha": alpha,
            "ville_upper_bound": min(1.0, x0 / alpha) if applicable else None,
            "reason": "nonnegative_supermartingale_assumed" if applicable else "requires_supermartingale_or_martingale",
        }

    if azuma_res is None and freedman_res is None and ville_res is None:
        raise QueuingMarkovError(
            "MISSING_CONCENTRATION_INPUTS",
            "Provide `filtration_tree` OR parametric inputs (`increment_bounds_c`, `predictable_quadratic_variation_V`, `ville_threshold`).",
        )

    witness_body: dict[str, Any] = {
        "ok": True,
        "witness_type": "martingale_concentration_witness",
        "inputs": {
            "mode": "parametric",
            "process_type": process_type,
            "tail_epsilon": eps,
            "increment_bounds_c": payload.get("increment_bounds_c"),
            "predictable_quadratic_variation_V": payload.get("predictable_quadratic_variation_V"),
            "max_increment_M": payload.get("max_increment_M"),
            "ville_threshold": payload.get("ville_threshold"),
            "initial_value_X0": payload.get("initial_value_X0"),
        },
        "results": {
            "mode": "parametric",
            "azuma_hoeffding": azuma_res,
            "freedman": freedman_res,
            "ville": ville_res,
        },
        "certificates": {
            "all_bounds_valid_probabilities": True,
            "freedman_bennett_le_bernstein": freedman_res["bennett_tighter_than_bernstein"] if freedman_res else None,
        },
    }
    return _sign_witness(witness_body)


def _parse_and_validate_filtration_tree(tree_raw: Any) -> dict[str, Any]:
    """Strictly validate a rooted finite filtration tree (no cycles, no merges, valid probs)."""
    if not isinstance(tree_raw, Mapping):
        raise QueuingMarkovError("INVALID_FILTRATION_TREE", "`filtration_tree` must be a JSON object with `nodes`.")
    raw_nodes = tree_raw.get("nodes")
    if not isinstance(raw_nodes, (list, tuple)) or len(raw_nodes) == 0:
        raise QueuingMarkovError("INVALID_FILTRATION_TREE", "`filtration_tree.nodes` must be a non-empty list.")
    if len(raw_nodes) > MAX_TREE_NODES:
        raise QueuingMarkovError("TREE_TOO_LARGE", f"Filtration tree exceeds max node cap ({MAX_TREE_NODES}).")

    node_map: dict[str, dict[str, Any]] = {}
    order_ids: list[str] = []
    for idx, entry in enumerate(raw_nodes):
        if not isinstance(entry, Mapping):
            raise QueuingMarkovError("INVALID_TREE_NODE", f"Tree node at index {idx} must be a JSON object.")
        nid = entry.get("id")
        if not isinstance(nid, str) or not nid:
            raise QueuingMarkovError("INVALID_TREE_NODE", f"Tree node at index {idx} must have non-empty string `id`.")
        if nid in node_map:
            raise QueuingMarkovError("DUPLICATE_NODE_ID", f"Duplicate filtration tree node id: {nid!r}.")
        val = _as_finite_float(entry.get("value"), f"nodes[{nid}].value")
        raw_children = entry.get("children", [])
        if raw_children is None:
            raw_children = []
        if not isinstance(raw_children, (list, tuple)):
            raise QueuingMarkovError("INVALID_TREE_NODE", f"Node {nid!r} `children` must be a list.")
        children: list[tuple[str, float]] = []
        if len(raw_children) > 0:
            prob_sum = 0.0
            for c_idx, ch in enumerate(raw_children):
                if not isinstance(ch, Mapping):
                    raise QueuingMarkovError("INVALID_TREE_EDGE", f"Child {c_idx} of {nid!r} must be a JSON object.")
                cid = ch.get("id")
                if not isinstance(cid, str) or not cid:
                    raise QueuingMarkovError("INVALID_TREE_EDGE", f"Child {c_idx} of {nid!r} missing string `id`.")
                pr = _as_finite_float(ch.get("prob"), f"nodes[{nid}].children[{c_idx}].prob", min_val=0.0, max_val=1.0)
                prob_sum += pr
                children.append((cid, pr))
            if abs(prob_sum - 1.0) > 1e-8:
                raise QueuingMarkovError(
                    "INVALID_TRANSITION_PROBS",
                    f"Node {nid!r} child probabilities sum to {prob_sum:.12g} != 1.",
                )
        node_map[nid] = {"id": nid, "value": val, "children": children}
        order_ids.append(nid)

    root_id = tree_raw.get("root_id", order_ids[0])
    if not isinstance(root_id, str) or root_id not in node_map:
        raise QueuingMarkovError("INVALID_ROOT_ID", f"Unknown `root_id`: {root_id!r}.")

    # BFS from root to check tree structure (no cycles, no DAG shared children, no orphans, depth cap)
    depth: dict[str, int] = {root_id: 0}
    parent: dict[str, str | None] = {root_id: None}
    path_prob: dict[str, float] = {root_id: 1.0}
    bfs_order: list[str] = []
    q: deque[str] = deque([root_id])

    while q:
        u = q.popleft()
        bfs_order.append(u)
        du = depth[u]
        pu = path_prob[u]
        if du > MAX_TREE_DEPTH:
            raise QueuingMarkovError("TREE_TOO_DEEP", f"Filtration tree depth exceeds cap ({MAX_TREE_DEPTH}).")
        for cid, pr in node_map[u]["children"]:
            if cid not in node_map:
                raise QueuingMarkovError("MISSING_CHILD_NODE", f"Node {u!r} references missing child {cid!r}.")
            if cid in depth:
                raise QueuingMarkovError(
                    "NOT_A_TREE",
                    f"Node {cid!r} is reachable via multiple paths or a cycle; filtration must be a rooted tree.",
                )
            depth[cid] = du + 1
            if depth[cid] > MAX_TREE_DEPTH:
                raise QueuingMarkovError("TREE_TOO_DEEP", f"Filtration tree depth exceeds cap ({MAX_TREE_DEPTH}).")
            parent[cid] = u
            path_prob[cid] = pu * pr
            q.append(cid)

    if len(depth) != len(node_map):
        orphans = sorted(set(node_map.keys()) - set(depth.keys()))
        raise QueuingMarkovError("ORPHAN_TREE_NODES", f"Unreachable orphan node(s) in filtration tree: {orphans[:5]}.")

    leaves = [u for u in bfs_order if len(node_map[u]["children"]) == 0]
    internals = [u for u in bfs_order if len(node_map[u]["children"]) > 0]
    max_depth = max(depth.values())
    leaf_prob_sum = sum(path_prob[lf] for lf in leaves)
    if abs(leaf_prob_sum - 1.0) > 1e-8:
        raise QueuingMarkovError("INVALID_LEAF_PROB_SUM", f"Leaf path probabilities sum to {leaf_prob_sum:.12g} != 1.")

    return {
        "root_id": root_id,
        "nodes": node_map,
        "bfs_order": bfs_order,
        "depth": depth,
        "parent": parent,
        "path_prob": path_prob,
        "leaves": leaves,
        "internals": internals,
        "max_depth": max_depth,
        "leaf_prob_sum": leaf_prob_sum,
    }


def _resolve_stopping_frontier(tree: dict[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and resolve a bounded adapted stopping time tau to its prefix-free frontier F_tau."""
    nodes = tree["nodes"]
    root_id = tree["root_id"]
    depth = tree["depth"]
    parent = tree["parent"]
    path_prob = tree["path_prob"]

    # Option A: Explicit per-leaf stopping times map (strictly tests adaptedness / rejects clairvoyance!)
    if "stopping_times_by_leaf" in payload and payload["stopping_times_by_leaf"] is not None:
        raw_map = payload["stopping_times_by_leaf"]
        if not isinstance(raw_map, Mapping):
            raise QueuingMarkovError("INVALID_STOPPING_TIME", "`stopping_times_by_leaf` must be a dict mapping leaf_id -> int.")
        leaves_set = set(tree["leaves"])
        if set(raw_map.keys()) != leaves_set:
            raise QueuingMarkovError("INVALID_STOPPING_TIME", "`stopping_times_by_leaf` keys must match exact set of leaves.")
        leaf_tau: dict[str, int] = {}
        for lf in tree["leaves"]:
            t_val = _as_int(raw_map[lf], f"stopping_times_by_leaf[{lf}]", min_val=0, max_val=depth[lf])
            leaf_tau[lf] = t_val

        # Check F_t-adaptedness: if leaf l1 stops at ancestor u (t = depth[u]), EVERY leaf l2 descending from u
        # must ALSO stop at t = depth[u] (cannot peek into future children of u to decide whether to stop at u!).
        # Map every node to the set of (stopped_at_u: bool) implied by its descendant leaves.
        leaf_ancestors: dict[str, list[str]] = {}
        for lf in tree["leaves"]:
            chain: list[str] = []
            cur: str | None = lf
            while cur is not None:
                chain.append(cur)
                cur = parent[cur]
            chain.reverse()  # index == depth
            leaf_ancestors[lf] = chain

        node_decisions: dict[str, set[bool]] = {}
        frontier_set: set[str] = set()
        for lf, t_val in leaf_tau.items():
            chain = leaf_ancestors[lf]
            for d_idx in range(t_val + 1):
                anc = chain[d_idx]
                dec = (d_idx == t_val)
                s = node_decisions.setdefault(anc, set())
                s.add(dec)
                if len(s) > 1:
                    raise QueuingMarkovError(
                        "NON_ADAPTED_STOPPING_TIME",
                        f"Stopping rule is clairvoyant (not F_t-adapted) at node {anc!r} (depth {d_idx}): "
                        "descendant leaves disagree on whether to stop at this history.",
                        details={"conflict_node": anc, "conflict_depth": d_idx},
                    )
            frontier_set.add(chain[t_val])

        frontier = sorted(frontier_set, key=lambda x: (depth[x], x))
        return {"rule": "stopping_times_by_leaf", "adapted": True, "frontier": frontier}

    # Option B: Explicit stopping_nodes set
    if "stopping_nodes" in payload and payload["stopping_nodes"] is not None:
        raw_sn = payload["stopping_nodes"]
        if not isinstance(raw_sn, (list, tuple)):
            raise QueuingMarkovError("INVALID_STOPPING_TIME", "`stopping_nodes` must be a list of node IDs.")
        stop_set: set[str] = set()
        for item in raw_sn:
            if not isinstance(item, str) or item not in nodes:
                raise QueuingMarkovError("INVALID_STOPPING_TIME", f"Unknown node id in stopping_nodes: {item!r}.")
            stop_set.add(item)
        strict_cut = bool(payload.get("strict_stopping_cut", False))
        frontier = []
        stack: list[str] = [root_id]
        while stack:
            u = stack.pop()
            if u in stop_set:
                frontier.append(u)
            elif len(nodes[u]["children"]) == 0:
                if strict_cut:
                    raise QueuingMarkovError(
                        "INCOMPLETE_STOPPING_CUT",
                        f"Leaf {u!r} reached without hitting `stopping_nodes` under strict_stopping_cut=True.",
                    )
                frontier.append(u)
            else:
                for cid, _ in reversed(nodes[u]["children"]):
                    stack.append(cid)
        return {"rule": "stopping_nodes", "adapted": True, "frontier": frontier}

    # Option C: Stopping rule dict (barrier / max_time)
    if "stopping_rule" in payload and payload["stopping_rule"] is not None:
        rule = payload["stopping_rule"]
        if not isinstance(rule, Mapping):
            raise QueuingMarkovError("INVALID_STOPPING_RULE", "`stopping_rule` must be a JSON object.")
        rtype = str(rule.get("type", "")).strip().lower()
        if rtype == "barrier":
            upper = _as_finite_float(rule["upper"], "stopping_rule.upper") if rule.get("upper") is not None else None
            lower = _as_finite_float(rule["lower"], "stopping_rule.lower") if rule.get("lower") is not None else None
            if upper is None and lower is None:
                raise QueuingMarkovError("INVALID_STOPPING_RULE", "Barrier rule needs `upper` and/or `lower`.")
            frontier = []
            stack = [root_id]
            while stack:
                u = stack.pop()
                xv = nodes[u]["value"]
                hit = (upper is not None and xv >= upper - TOL_ZERO) or (lower is not None and xv <= lower + TOL_ZERO)
                if hit or len(nodes[u]["children"]) == 0:
                    frontier.append(u)
                else:
                    for cid, _ in reversed(nodes[u]["children"]):
                        stack.append(cid)
            return {"rule": "barrier", "adapted": True, "frontier": frontier}
        if rtype == "max_time":
            t_max = _as_int(rule.get("t_max"), "stopping_rule.t_max", min_val=0, max_val=tree["max_depth"])
            frontier = []
            stack = [root_id]
            while stack:
                u = stack.pop()
                if depth[u] >= t_max or len(nodes[u]["children"]) == 0:
                    frontier.append(u)
                else:
                    for cid, _ in reversed(nodes[u]["children"]):
                        stack.append(cid)
            return {"rule": "max_time", "adapted": True, "frontier": frontier}
        raise QueuingMarkovError("INVALID_STOPPING_RULE", f"Unsupported stopping_rule type: {rtype!r}.")

    # Default: stop at leaves (horizon T)
    return {"rule": "terminal_leaves", "adapted": True, "frontier": list(tree["leaves"])}


def solve_martingale_concentration_witness(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Discrete-time filtration tree martingale drift, Doob OST, Ville, Azuma-Hoeffding & Freedman."""
    if not isinstance(payload, Mapping):
        raise QueuingMarkovError("INVALID_PAYLOAD", "Payload must be a JSON object.")

    if "filtration_tree" not in payload or payload["filtration_tree"] is None:
        return _solve_parametric_concentration(payload)

    tree = _parse_and_validate_filtration_tree(payload["filtration_tree"])
    nodes = tree["nodes"]
    root_id = tree["root_id"]
    depth = tree["depth"]
    path_prob = tree["path_prob"]
    max_depth = tree["max_depth"]
    x0 = float(nodes[root_id]["value"])

    # 1. Exact conditional expectations, drift classification & Doob decomposition X = X_0 + M + A
    drifts: dict[str, float] = {}
    cond_exps: dict[str, float] = {}
    cond_vars: dict[str, float] = {}
    A_pred: dict[str, float] = {root_id: 0.0}
    M_mart: dict[str, float] = {root_id: 0.0}

    # Per-time-step increment envelopes c_t = max |X_t - X_{t-1}| and range [a_t, b_t]
    step_c = [0.0] * max_depth
    step_min_inc = [float("inf")] * max_depth
    step_max_inc = [float("-inf")] * max_depth
    max_inc_upper = 0.0
    max_inc_lower = 0.0
    max_inc_abs = 0.0

    for u in tree["bfs_order"]:
        xu = nodes[u]["value"]
        ch = nodes[u]["children"]
        t = depth[u]
        if not ch:
            # Stopped leaf contributes 0 increment at subsequent time steps t..max_depth-1
            for s_t in range(t, max_depth):
                step_min_inc[s_t] = min(step_min_inc[s_t], 0.0)
                step_max_inc[s_t] = max(step_max_inc[s_t], 0.0)
            continue

        e_next = sum(pr * nodes[cid]["value"] for cid, pr in ch)
        delta_u = e_next - xu
        cond_exps[u] = e_next
        drifts[u] = delta_u

        # Conditional variance Var(X_{t+1} - X_t | F_t) = E[(X_{t+1} - E[X_{t+1}|F_t])^2 | F_t]
        var_u = sum(pr * ((nodes[cid]["value"] - e_next) ** 2) for cid, pr in ch)
        cond_vars[u] = var_u

        # Doob decomposition propagation: A_c = A_u + delta_u (predictable!), M_c = X_c - X_0 - A_c
        for cid, _ in ch:
            xc = nodes[cid]["value"]
            inc = xc - xu
            step_c[t] = max(step_c[t], abs(inc))
            step_min_inc[t] = min(step_min_inc[t], inc)
            step_max_inc[t] = max(step_max_inc[t], inc)
            max_inc_upper = max(max_inc_upper, inc)
            max_inc_lower = max(max_inc_lower, -inc)
            max_inc_abs = max(max_inc_abs, abs(inc))
            A_pred[cid] = A_pred[u] + delta_u
            M_mart[cid] = xc - x0 - A_pred[cid]

    step_ranges = [
        (step_max_inc[t] - step_min_inc[t]) if (math.isfinite(step_min_inc[t]) and math.isfinite(step_max_inc[t])) else 0.0
        for t in range(max_depth)
    ]

    # Verify Doob martingale M is an exact martingale at every internal node
    doob_M_max_drift = 0.0
    for u in tree["internals"]:
        e_M_next = sum(pr * M_mart[cid] for cid, pr in nodes[u]["children"])
        doob_M_max_drift = max(doob_M_max_drift, abs(e_M_next - M_mart[u]))

    drift_vals = list(drifts.values())
    max_abs_drift = max((abs(d) for d in drift_vals), default=0.0)
    min_drift = min(drift_vals, default=0.0)
    max_drift = max(drift_vals, default=0.0)

    tol_drift = 1e-10
    is_martingale = max_abs_drift <= tol_drift
    is_submartingale = min_drift >= -tol_drift
    is_supermartingale = max_drift <= tol_drift

    if is_martingale:
        classification = "martingale"
    elif is_submartingale:
        classification = "submartingale"
    elif is_supermartingale:
        classification = "supermartingale"
    else:
        classification = "neither"

    # Predictable quadratic variation <X>_T along every leaf path
    leaf_pqv: dict[str, float] = {}
    for lf in tree["leaves"]:
        pqv = 0.0
        cur = tree["parent"][lf]
        while cur is not None:
            pqv += cond_vars[cur]
            cur = tree["parent"][cur]
        leaf_pqv[lf] = pqv
    V_max = max(leaf_pqv.values(), default=0.0)

    # 2. Doob's Optional Stopping Theorem (OST) on bounded stopping time tau
    stop_info = _resolve_stopping_frontier(tree, payload)
    frontier = stop_info["frontier"]
    frontier_prob_sum = sum(path_prob[u] for u in frontier)
    expected_X_tau = sum(path_prob[u] * nodes[u]["value"] for u in frontier)
    expected_tau = sum(path_prob[u] * depth[u] for u in frontier)
    ost_diff = expected_X_tau - x0

    ost_verified: bool | None
    if is_martingale:
        ost_verified = abs(ost_diff) <= 1e-9
    elif is_submartingale:
        ost_verified = ost_diff >= -1e-9
    elif is_supermartingale:
        ost_verified = ost_diff <= 1e-9
    else:
        ost_verified = None

    # 3. Exact Terminal Expectations & Tail Probabilities on the filtration tree
    terminal_vals = [(nodes[lf]["value"], path_prob[lf]) for lf in tree["leaves"]]
    expected_X_T = sum(v * p for v, p in terminal_vals)

    # Compute exact path maximum max_{0 <= t <= T} X_t for each leaf
    leaf_max_val: dict[str, float] = {}
    leaf_min_val: dict[str, float] = {}
    for lf in tree["leaves"]:
        cur: str | None = lf
        mx = float("-inf")
        mn = float("inf")
        while cur is not None:
            xv = nodes[cur]["value"]
            if xv > mx:
                mx = xv
            if xv < mn:
                mn = xv
            cur = tree["parent"][cur]
        leaf_max_val[lf] = mx
        leaf_min_val[lf] = mn

    min_all_values = min(nodes[u]["value"] for u in tree["bfs_order"])
    all_nonnegative = min_all_values >= -TOL_ZERO

    # 4. Ville's Maximal Inequality
    ville_res: dict[str, Any] | None = None
    if "ville_threshold" in payload and payload["ville_threshold"] is not None:
        alpha = _as_finite_float(payload["ville_threshold"], "ville_threshold", min_val=0.0, strict_min=True)
        # Exact first-crossing probability P(max_{0 <= t <= T} X_t >= alpha)
        exact_cross = sum(path_prob[lf] for lf in tree["leaves"] if leaf_max_val[lf] >= alpha - TOL_ZERO)
        if all_nonnegative and is_supermartingale:
            ville_bound = min(1.0, max(0.0, x0) / alpha)
            ville_res = {
                "applicable": True,
                "threshold_alpha": alpha,
                "initial_value_X0": x0,
                "exact_crossing_probability": exact_cross,
                "ville_upper_bound": ville_bound,
                "inequality_holds": bool(exact_cross <= ville_bound + 1e-10),
                "slack": ville_bound - exact_cross,
            }
        else:
            reason = "negative_value_present" if not all_nonnegative else "not_supermartingale"
            ville_res = {
                "applicable": False,
                "threshold_alpha": alpha,
                "initial_value_X0": x0,
                "exact_crossing_probability": exact_cross,
                "ville_upper_bound": None,
                "inequality_holds": None,
                "reason": reason,
            }

    # 5. Azuma-Hoeffding & Freedman Tail Bound Certificates
    tail_eps_raw = payload.get("tail_epsilon")
    if tail_eps_raw is not None:
        eps = _as_finite_float(tail_eps_raw, "tail_epsilon", min_val=0.0, strict_min=True)
    else:
        max_dev = max((abs(nodes[lf]["value"] - x0) for lf in tree["leaves"]), default=1.0)
        eps = max(0.5 * max_dev, 1.0) if max_dev > 0.0 else 1.0

    exact_upper_tail = sum(p for v, p in terminal_vals if (v - x0) >= eps - TOL_ZERO)
    exact_lower_tail = sum(p for v, p in terminal_vals if (v - x0) <= -eps + TOL_ZERO)
    exact_two_sided_tail = sum(p for v, p in terminal_vals if abs(v - x0) >= eps - TOL_ZERO)
    exact_max_upper_tail = sum(path_prob[lf] for lf in tree["leaves"] if (leaf_max_val[lf] - x0) >= eps - TOL_ZERO)
    exact_max_lower_tail = sum(path_prob[lf] for lf in tree["leaves"] if (x0 - leaf_min_val[lf]) >= eps - TOL_ZERO)

    sum_c2 = sum(c * c for c in step_c)
    sum_r2 = sum(r * r for r in step_ranges)

    def _azuma_exp(denom: float) -> float:
        if denom <= 0.0:
            return 0.0
        ex = -(eps * eps) / denom
        return math.exp(ex) if ex > -745.0 else 0.0

    az_sym_one = _azuma_exp(2.0 * sum_c2)
    az_range_one = _azuma_exp(0.5 * sum_r2)

    azuma_upper_sym = az_sym_one if is_supermartingale else None
    azuma_lower_sym = az_sym_one if is_submartingale else None
    azuma_two_sym = min(1.0, 2.0 * az_sym_one) if is_martingale else None
    azuma_upper_range = az_range_one if is_supermartingale else None
    azuma_lower_range = az_range_one if is_submartingale else None
    azuma_two_range = min(1.0, 2.0 * az_range_one) if is_martingale else None

    azuma_holds_checks: list[bool] = []
    if azuma_upper_sym is not None:
        azuma_holds_checks.append(exact_upper_tail <= azuma_upper_sym + 1e-10)
        azuma_holds_checks.append(exact_upper_tail <= azuma_upper_range + 1e-10)
    if azuma_lower_sym is not None:
        azuma_holds_checks.append(exact_lower_tail <= azuma_lower_sym + 1e-10)
        azuma_holds_checks.append(exact_lower_tail <= azuma_lower_range + 1e-10)
    if azuma_two_sym is not None:
        azuma_holds_checks.append(exact_two_sided_tail <= azuma_two_sym + 1e-10)
        azuma_holds_checks.append(exact_two_sided_tail <= azuma_two_range + 1e-10)

    azuma_res = {
        "epsilon": eps,
        "step_increment_bounds_c": step_c,
        "step_increment_ranges_r": step_ranges,
        "sum_c_squared": sum_c2,
        "sum_r_squared": sum_r2,
        "exact_upper_tail_prob": exact_upper_tail,
        "exact_lower_tail_prob": exact_lower_tail,
        "exact_two_sided_tail_prob": exact_two_sided_tail,
        "azuma_symmetric_upper_bound": azuma_upper_sym,
        "azuma_symmetric_lower_bound": azuma_lower_sym,
        "azuma_symmetric_two_sided_bound": azuma_two_sym,
        "hoeffding_range_upper_bound": azuma_upper_range,
        "hoeffding_range_lower_bound": azuma_lower_range,
        "hoeffding_range_two_sided_bound": azuma_two_range,
        "all_applicable_bounds_hold": all(azuma_holds_checks) if azuma_holds_checks else None,
    }

    # Freedman's inequality (supermartingale -> upper tail, submartingale -> lower tail, martingale -> both)
    freedman_applicable = bool(is_supermartingale or is_submartingale)
    if freedman_applicable:
        M_upper = max(0.0, max_inc_upper)
        M_lower = max(0.0, max_inc_lower)
        f_up_bern: float | None = None
        f_up_benn: float | None = None
        f_lo_bern: float | None = None
        f_lo_benn: float | None = None
        f_two_bern: float | None = None
        f_two_benn: float | None = None
        f_checks: list[bool] = []
        if is_supermartingale:
            f_up_bern, f_up_benn = _freedman_bounds(V_max, M_upper, eps)
            f_checks.append(exact_max_upper_tail <= f_up_bern + 1e-10)
            f_checks.append(exact_max_upper_tail <= f_up_benn + 1e-10)
        if is_submartingale:
            f_lo_bern, f_lo_benn = _freedman_bounds(V_max, M_lower, eps)
            f_checks.append(exact_max_lower_tail <= f_lo_bern + 1e-10)
            f_checks.append(exact_max_lower_tail <= f_lo_benn + 1e-10)
        if is_martingale:
            b2, bn2 = _freedman_bounds(V_max, max_inc_abs, eps)
            f_two_bern = min(1.0, 2.0 * b2)
            f_two_benn = min(1.0, 2.0 * bn2)
            f_checks.append(exact_two_sided_tail <= f_two_bern + 1e-10)
            f_checks.append(exact_two_sided_tail <= f_two_benn + 1e-10)
        freedman_res: dict[str, Any] = {
            "applicable": True,
            "epsilon": eps,
            "max_predictable_quadratic_variation_V": V_max,
            "max_upper_increment_M": M_upper,
            "max_lower_increment_M": M_lower,
            "max_abs_increment_M_abs": max_inc_abs,
            "exact_maximal_upper_tail_prob": exact_max_upper_tail,
            "exact_maximal_lower_tail_prob": exact_max_lower_tail,
            "exact_terminal_upper_tail_prob": exact_upper_tail,
            "exact_terminal_lower_tail_prob": exact_lower_tail,
            "upper_tail_bernstein_bound": f_up_bern,
            "upper_tail_exact_bennett_bound": f_up_benn,
            "lower_tail_bernstein_bound": f_lo_bern,
            "lower_tail_exact_bennett_bound": f_lo_benn,
            "two_sided_bernstein_bound": f_two_bern,
            "two_sided_exact_bennett_bound": f_two_benn,
            "all_bounds_hold": all(f_checks),
        }
    else:
        freedman_res = {
            "applicable": False,
            "reason": "requires_supermartingale_submartingale_or_martingale",
            "max_predictable_quadratic_variation_V": V_max,
            "all_bounds_hold": None,
        }

    witness_body: dict[str, Any] = {
        "ok": True,
        "witness_type": "martingale_concentration_witness",
        "inputs": {
            "mode": "filtration_tree",
            "filtration_tree": payload["filtration_tree"],
            "stopping_nodes": payload.get("stopping_nodes"),
            "stopping_rule": payload.get("stopping_rule"),
            "stopping_times_by_leaf": payload.get("stopping_times_by_leaf"),
            "strict_stopping_cut": bool(payload.get("strict_stopping_cut", False)),
            "ville_threshold": payload.get("ville_threshold"),
            "tail_epsilon": eps,
        },
        "results": {
            "mode": "filtration_tree",
            "num_nodes": len(nodes),
            "num_leaves": len(tree["leaves"]),
            "max_depth_T": max_depth,
            "initial_value_X0": x0,
            "expected_terminal_X_T": expected_X_T,
            "all_values_nonnegative": all_nonnegative,
            "drift_analysis": {
                "classification": classification,
                "is_martingale": is_martingale,
                "is_submartingale": is_submartingale,
                "is_supermartingale": is_supermartingale,
                "max_abs_drift": max_abs_drift,
                "min_drift": min_drift,
                "max_drift": max_drift,
                "node_drifts": drifts,
                "node_conditional_expectations": cond_exps,
                "node_conditional_variances": cond_vars,
            },
            "doob_decomposition": {
                "martingale_component_M": M_mart,
                "predictable_component_A": A_pred,
                "martingale_component_max_drift": doob_M_max_drift,
                "verified": bool(doob_M_max_drift <= 1e-10),
            },
            "optional_stopping": {
                "rule": stop_info["rule"],
                "adapted": stop_info["adapted"],
                "frontier_nodes": frontier,
                "frontier_prob_sum": frontier_prob_sum,
                "expected_X_tau": expected_X_tau,
                "expected_tau": expected_tau,
                "expected_X_tau_minus_X0": ost_diff,
                "ost_verified": ost_verified,
            },
            "ville": ville_res,
            "azuma_hoeffding": azuma_res,
            "freedman": freedman_res,
        },
        "certificates": {
            "tree_valid": True,
            "leaf_prob_sum_error": abs(tree["leaf_prob_sum"] - 1.0),
            "frontier_prob_sum_error": abs(frontier_prob_sum - 1.0),
            "doob_decomposition_verified": bool(doob_M_max_drift <= 1e-10),
            "ost_verified": ost_verified,
            "ville_verified": ville_res["inequality_holds"] if ville_res is not None else None,
            "azuma_verified": azuma_res["all_applicable_bounds_hold"],
            "freedman_verified": freedman_res["all_bounds_hold"],
        },
    }
    return _sign_witness(witness_body)


# ---------------------------------------------------------------------------
# 9. Subsystem 6: Independent Machine-Checked Witness Verifier
# ---------------------------------------------------------------------------

def verify_queuing_markov_witness(witness: Any) -> dict[str, Any]:
    """Independent machine-checked verifier for ALL oracle witnesses.

    Checks BOTH:
      1. Canonical SHA-256 digest integrity (detects any single-bit tampering), AND
      2. Independent mathematical re-verification of all equations, conservation
         laws, positivity, spectral/Cheeger inequalities, and martingale bounds
         (detects even re-signed forged witnesses!).
    """
    failures: list[str] = []
    checks: dict[str, bool] = {}

    if not isinstance(witness, Mapping):
        return {
            "ok": True,
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "tamper_detected": True,
            "checks": {"is_mapping": False},
            "failures": ["Witness must be a JSON object/dict."],
        }

    try:
        _check_input_structure(witness)
    except QueuingMarkovError as exc:
        return {
            "ok": True,
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "tamper_detected": True,
            "checks": {"structure_safe": False},
            "failures": [f"{exc.error_code}: {exc.message}"],
        }

    # 1. Cryptographic SHA-256 Digest Verification
    claimed_digest = witness.get("witness_sha256")
    digest_valid = False
    if isinstance(claimed_digest, str) and len(claimed_digest) == 64:
        try:
            body_copy = {k: v for k, v in witness.items() if k != "witness_sha256"}
            computed_digest = _canonical_sha256(body_copy)
            digest_valid = hmac.compare_digest(claimed_digest, computed_digest)
        except Exception as exc:
            failures.append(f"Canonical digest recomputation failed: {exc}")
            digest_valid = False
    else:
        failures.append("Missing or malformed 64-hex-char `witness_sha256`.")
    checks["sha256_digest_valid"] = digest_valid
    if not digest_valid:
        failures.append("SHA-256 digest mismatch (witness was tampered with).")

    wtype = witness.get("witness_type")
    inputs = witness.get("inputs")
    results = witness.get("results")
    if not isinstance(wtype, str) or not isinstance(inputs, Mapping) or not isinstance(results, Mapping):
        failures.append("Missing required fields `witness_type`, `inputs`, or `results`.")
        return {
            "ok": True,
            "valid": False,
            "digest_valid": digest_valid,
            "math_valid": False,
            "tamper_detected": True,
            "checks": checks,
            "failures": failures,
        }

    def _chk(name: str, cond: bool, msg: str) -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(msg)

    # 2. Independent Domain-Specific Equation & Conservation Law Re-Verification
    try:
        if wtype == "open_product_form_network":
            gamma = _as_float_vector(inputs["external_arrivals"], "external_arrivals", min_val=0.0)
            m = int(gamma.size)
            mu = _as_float_vector(inputs["service_rates"], "service_rates", expected_len=m, min_val=0.0, strict_min=True)
            P = _as_square_matrix(inputs["routing_matrix"], "routing_matrix", expected_dim=m)
            servers = _as_int_vector(inputs["servers"], "servers", expected_len=m, min_val=1, max_val=MAX_SERVERS)

            lam = _as_float_vector(results["effective_arrivals_lambda"], "lambda", expected_len=m, min_val=0.0)
            rho = _as_float_vector(results["utilizations_rho"], "rho", expected_len=m, min_val=0.0)
            L_nodes = _as_float_vector(results["mean_queue_lengths_L"], "L_nodes", expected_len=m, min_val=0.0)
            W_nodes = _as_float_vector(results["mean_sojourn_times_W"], "W_nodes", expected_len=m, min_val=0.0)
            total_L = _as_finite_float(results["total_mean_jobs_L"], "total_L", min_val=0.0)
            total_Lambda = _as_finite_float(results["total_throughput_Lambda"], "total_Lambda", min_val=0.0)
            W_net = _as_finite_float(results["mean_network_sojourn_time_W"], "W_net", min_val=0.0)

            _chk("routing_substochastic", float(np.min(P)) >= -TOL_ZERO and float(np.max(np.sum(P, axis=1))) <= 1.0 + 1e-8, "Routing matrix not substochastic.")
            traffic_err = float(np.max(np.abs(lam - (gamma + lam @ P))))
            _chk("traffic_equations", traffic_err <= 1e-8 * max(1.0, float(np.max(lam))), f"Traffic equation residual {traffic_err:.3e}.")
            rho_expected = lam / (np.array(servers, dtype=np.float64) * mu)
            _chk("rho_definition_and_stability", float(np.max(np.abs(rho - rho_expected))) <= 1e-9 and float(np.max(rho)) < 1.0, "Utilization mismatch or unstable rho >= 1.")

            # Independently verify node L_i and W_i
            node_L_err = 0.0
            node_W_err = 0.0
            for i in range(m):
                if servers[i] == 1:
                    L_ref = float(rho[i]) / (1.0 - float(rho[i]))
                    W_ref = 1.0 / (float(mu[i]) - float(lam[i]))
                else:
                    mmc_ref = _mmc_metrics_core(float(lam[i]), float(mu[i]), servers[i])
                    L_ref = mmc_ref["L"]
                    W_ref = mmc_ref["W"]
                node_L_err = max(node_L_err, abs(float(L_nodes[i]) - L_ref) / max(1.0, L_ref))
                node_W_err = max(node_W_err, abs(float(W_nodes[i]) - W_ref) / max(1.0, W_ref))
            _chk("node_queue_lengths_exact", node_L_err <= 1e-9, f"Node L_i mismatch ({node_L_err:.3e}).")
            _chk("node_sojourn_times_exact", node_W_err <= 1e-9, f"Node W_i mismatch ({node_W_err:.3e}).")

            exit_p = 1.0 - np.sum(P, axis=1)
            flow_err = abs(float(np.sum(gamma)) - float(np.dot(lam, exit_p)))
            _chk("flow_conservation", flow_err <= 1e-8 * max(1.0, total_Lambda), f"Flow conservation error {flow_err:.3e}.")
            _chk("total_throughput_exact", abs(total_Lambda - float(np.sum(gamma))) <= 1e-9, "Total throughput != sum(gamma).")
            _chk("total_L_sum_exact", abs(total_L - float(np.sum(L_nodes))) <= 1e-9 * max(1.0, total_L), "Total L != sum(L_i).")
            _chk("littles_law_network", abs(total_L - total_Lambda * W_net) <= 1e-8 * max(1.0, total_L), "Network Little's Law L = Lambda*W failed.")
            if total_Lambda > 0.0:
                W_visit_ref = float(np.dot(lam / total_Lambda, W_nodes))
                _chk("sojourn_visit_ratio_exact", abs(W_net - W_visit_ref) <= 1e-8 * max(1.0, W_visit_ref), "Network W != sum((lambda_i/Lambda)*W_i).")

        elif wtype == "closed_gordon_newell_network":
            N = _as_int(inputs["num_jobs"], "num_jobs", min_val=1, max_val=MAX_CLOSED_JOBS)
            mu = _as_float_vector(inputs["service_rates"], "service_rates", min_val=0.0, strict_min=True)
            M = int(mu.size)
            e = _as_float_vector(inputs["visit_ratios"], "visit_ratios", expected_len=M, min_val=0.0, strict_min=True)
            if inputs.get("routing_matrix") is not None:
                P = _as_square_matrix(inputs["routing_matrix"], "routing_matrix", expected_dim=M)
                _chk("routing_stochastic", float(np.min(P)) >= -TOL_ZERO and float(np.max(np.abs(np.sum(P, axis=1) - 1.0))) <= 1e-8, "Routing matrix not stochastic.")
                v_res = float(np.max(np.abs(e @ P - e))) / max(1.0, float(np.max(e)))
                _chk("visit_ratios_eigenvector", v_res <= 1e-8, f"Visit ratios fail e P = e (res={v_res:.3e}).")

            buz = results["buzen"]
            mva = results["mva"]
            Lb = _as_float_vector(buz["mean_queue_lengths_L"], "L_buzen", expected_len=M, min_val=0.0)
            Wb = _as_float_vector(buz["mean_waiting_times_W"], "W_buzen", expected_len=M, min_val=0.0)
            Xb = _as_float_vector(buz["throughputs_X"], "X_buzen", expected_len=M, min_val=0.0)
            Ub = _as_float_vector(buz["utilizations_U"], "U_buzen", expected_len=M, min_val=0.0)

            Lm = _as_float_vector(mva["mean_queue_lengths_L"], "L_mva", expected_len=M, min_val=0.0)
            Wm = _as_float_vector(mva["mean_waiting_times_W"], "W_mva", expected_len=M, min_val=0.0)
            Xm = _as_float_vector(mva["throughputs_X"], "X_mva", expected_len=M, min_val=0.0)
            Um = _as_float_vector(mva["utilizations_U"], "U_mva", expected_len=M, min_val=0.0)

            _chk("job_conservation_buzen", abs(float(np.sum(Lb)) - float(N)) <= 1e-8, "Buzen sum(L_i) != N.")
            _chk("job_conservation_mva", abs(float(np.sum(Lm)) - float(N)) <= 1e-8, "MVA sum(L_i) != N.")
            _chk("buzen_mva_L_agreement", float(np.max(np.abs(Lb - Lm))) < TOL_STRICT, "Buzen vs MVA L_i disagreement >= 1e-10.")
            _chk("buzen_mva_W_agreement", float(np.max(np.abs(Wb - Wm) / np.maximum(1.0, np.abs(Wm)))) < TOL_STRICT, "Buzen vs MVA W_i disagreement >= 1e-10.")
            _chk("buzen_mva_X_agreement", float(np.max(np.abs(Xb - Xm) / np.maximum(1.0, np.abs(Xm)))) < TOL_STRICT, "Buzen vs MVA X_i disagreement >= 1e-10.")
            _chk("buzen_mva_U_agreement", float(np.max(np.abs(Ub - Um))) < TOL_STRICT, "Buzen vs MVA U_i disagreement >= 1e-10.")
            _chk("node_littles_law", float(np.max(np.abs(Lm - Xm * Wm))) <= 1e-8 * max(1.0, float(N)), "Node Little's Law L_i = X_i W_i failed.")
            _chk("utilization_law", float(np.max(np.abs(Um - Xm / mu))) <= 1e-9, "Utilization law U_i = X_i / mu_i failed.")

            # Independent MVA recomputation check (catches consistent fake numbers!)
            mva_ref = _mva_exact(e, mu, N)
            _chk("independent_mva_recompute_L", float(np.max(np.abs(Lm - mva_ref["L"]))) <= 1e-9, "Claimed MVA L_i disagrees with independent recomputation.")
            _chk("independent_mva_recompute_X", float(np.max(np.abs(Xm - mva_ref["X"]) / np.maximum(1.0, mva_ref["X"]))) <= 1e-9, "Claimed MVA X_i disagrees with independent recomputation.")

        elif wtype == "mmc_erlang_c":
            lam = _as_finite_float(inputs["arrival_rate"], "arrival_rate", min_val=0.0)
            mu = _as_finite_float(inputs["service_rate"], "service_rate", min_val=0.0, strict_min=True)
            c = _as_int(inputs["servers"], "servers", min_val=1, max_val=MAX_SERVERS)
            wait_t = inputs.get("wait_threshold")
            ref = _mmc_metrics_core(lam, mu, c, wait_threshold=wait_t)
            for key in ("erlang_b", "erlang_c", "P0", "L_q", "L", "W_q", "W", "var_W_q", "var_W"):
                val = _as_finite_float(results[key], key, min_val=0.0)
                _chk(f"mmc_{key}_exact", abs(val - ref[key]) <= 1e-8 * max(1.0, abs(ref[key])), f"M/M/c `{key}` mismatch vs independent recomputation.")
            _chk("mmc_littles_law", abs(float(results["L"]) - lam * float(results["W"])) <= 1e-8 * max(1.0, float(results["L"])), "M/M/c Little's Law failed.")

        elif wtype == "mmck_finite_capacity":
            lam = _as_finite_float(inputs["arrival_rate"], "arrival_rate", min_val=0.0)
            mu = _as_finite_float(inputs["service_rate"], "service_rate", min_val=0.0, strict_min=True)
            c = _as_int(inputs["servers"], "servers", min_val=1, max_val=MAX_SERVERS)
            K = _as_int(inputs["capacity"], "capacity", min_val=c, max_val=MAX_MMCK_CAPACITY)
            ref = solve_mmck_finite_capacity({"arrival_rate": lam, "service_rate": mu, "servers": c, "capacity": K, "include_state_probabilities": True})["results"]
            for key in ("blocking_probability_PK", "effective_arrival_rate", "P0", "L", "L_q", "L_s", "W", "W_q"):
                val = _as_finite_float(results[key], key, min_val=0.0)
                _chk(f"mmck_{key}_exact", abs(val - ref[key]) <= 1e-8 * max(1.0, abs(ref[key])), f"M/M/c/K `{key}` mismatch.")
            if K == c:
                eb = _erlang_b_exact(c, lam / mu)
                _chk("erlang_b_identity", abs(float(results["blocking_probability_PK"]) - eb) <= TOL_STRICT, "M/M/c/c blocking prob != Erlang-B.")
            _chk("carried_load_identity", abs(float(results["L_s"]) - float(results["effective_arrival_rate"]) / mu) <= 1e-8, "Carried load L_s != lam_eff / mu.")
            if results.get("state_probabilities") is not None:
                p_arr = _as_float_vector(results["state_probabilities"], "state_probabilities", expected_len=K + 1, min_val=0.0, max_len=MAX_MMCK_CAPACITY + 1)
                _chk("state_probs_sum_one", abs(float(np.sum(p_arr)) - 1.0) <= 1e-9, "State probabilities do not sum to 1.")
                db_err = max(
                    (abs(lam * float(p_arr[k]) - min(k + 1, c) * mu * float(p_arr[k + 1])) / max(1.0, lam * float(p_arr[k])) for k in range(K)),
                    default=0.0,
                )
                _chk("birth_death_detailed_balance", db_err <= 1e-8, f"M/M/c/K birth-death detailed balance error {db_err:.3e}.")

        elif wtype == "mg1_pollaczek_khinchine":
            lam = _as_finite_float(inputs["arrival_rate"], "arrival_rate", min_val=0.0)
            m1 = _as_finite_float(inputs["mean_service_time"], "mean_service_time", min_val=0.0, strict_min=True)
            m2 = _as_finite_float(inputs["second_moment"], "second_moment", min_val=0.0)
            m3 = inputs.get("third_moment")
            rho = lam * m1
            _chk("mg1_stable", rho < 1.0, "M/G/1 rho >= 1.")
            _chk("mg1_cauchy_schwarz", m2 >= m1 * m1 - TOL_ZERO, "E[S^2] < E[S]^2.")
            Wq_ref = (lam * m2) / (2.0 * (1.0 - rho))
            W_ref = Wq_ref + m1
            Lq_ref = lam * Wq_ref
            L_ref = rho + Lq_ref
            _chk("pk_W_q_exact", abs(float(results["W_q"]) - Wq_ref) <= 1e-8 * max(1.0, Wq_ref), "Pollaczek-Khinchine W_q mismatch.")
            _chk("pk_W_exact", abs(float(results["W"]) - W_ref) <= 1e-8 * max(1.0, W_ref), "Pollaczek-Khinchine W mismatch.")
            _chk("pk_L_q_exact", abs(float(results["L_q"]) - Lq_ref) <= 1e-8 * max(1.0, Lq_ref), "Pollaczek-Khinchine L_q mismatch.")
            _chk("pk_L_exact", abs(float(results["L"]) - L_ref) <= 1e-8 * max(1.0, L_ref), "Pollaczek-Khinchine L mismatch.")
            _chk("pk_littles_law", abs(float(results["L"]) - lam * float(results["W"])) <= 1e-8 * max(1.0, L_ref), "M/G/1 Little's Law failed.")
            if m3 is not None:
                m3_f = _as_finite_float(m3, "third_moment", min_val=0.0)
                _chk("stieltjes_moment", m3_f * m1 >= m2 * m2 - 1e-9 * max(1.0, m2 * m2), "Stieltjes moment inequality violated.")
                var_Wq_ref = Wq_ref * Wq_ref + (lam * m3_f) / (3.0 * (1.0 - rho))
                var_W_ref = var_Wq_ref + max(0.0, m2 - m1 * m1)
                var_N_ref = (lam * lam) * var_W_ref + L_ref
                _chk("takacs_var_W_q_exact", abs(float(results["var_W_q"]) - var_Wq_ref) <= 1e-8 * max(1.0, var_Wq_ref), "Takacs Var(W_q) mismatch.")
                _chk("takacs_var_W_exact", abs(float(results["var_W"]) - var_W_ref) <= 1e-8 * max(1.0, var_W_ref), "Var(W) mismatch.")
                _chk("distributional_littles_var_N", abs(float(results["var_N"]) - var_N_ref) <= 1e-8 * max(1.0, var_N_ref), "Var(N) mismatch.")

        elif wtype == "markov_chain_analysis":
            is_ctmc = inputs["chain_type"] == "ctmc"
            mat = _as_square_matrix(inputs["matrix"], "matrix", max_dim=MAX_MARKOV_STATES)
            n = mat.shape[0]
            if is_ctmc:
                off = ~np.eye(n, dtype=bool)
                _chk("generator_valid", (n == 1 or float(np.min(mat[off])) >= -TOL_ZERO) and float(np.max(np.abs(np.sum(mat, axis=1)))) <= 1e-8, "Invalid CTMC generator.")
            else:
                _chk("stochastic_valid", float(np.min(mat)) >= -TOL_ZERO and float(np.max(np.abs(np.sum(mat, axis=1) - 1.0))) <= 1e-8, "Invalid DTMC transition matrix.")

            if results.get("stationary") is not None:
                pi = _as_float_vector(results["stationary"]["pi"], "pi", expected_len=n, min_val=0.0, max_len=MAX_MARKOV_STATES)
                _chk("stationary_sum_one", abs(float(np.sum(pi)) - 1.0) <= 1e-9, "Stationary vector sum != 1.")
                bal_res = float(np.max(np.abs(pi @ mat))) if is_ctmc else float(np.max(np.abs(pi @ mat - pi)))
                _chk("stationary_balance_equation", bal_res <= 1e-8, f"Stationary balance equation residual {bal_res:.3e}.")

                if results.get("reversibility") is not None:
                    rev_claimed = bool(results["reversibility"]["is_reversible"])
                    flow = pi[:, None] * mat
                    if is_ctmc:
                        db_err = float(np.max(np.abs(flow - flow.T)[~np.eye(n, dtype=bool)])) if n > 1 else 0.0
                    else:
                        db_err = float(np.max(np.abs(flow - flow.T)))
                    _chk("detailed_balance_matches_claim", (db_err <= 1e-8) == rev_claimed, f"Reversibility claim ({rev_claimed}) disagrees with detailed balance error ({db_err:.3e}).")

                if results.get("spectral_and_mixing") is not None:
                    sp = results["spectral_and_mixing"]
                    phi_c = float(sp["cheeger"]["conductance_phi"])
                    if sp["reversible_spectral_path"] and n > 1:
                        if is_ctmc:
                            gq = float(sp["spectral_gap_gamma"])
                            qm = float(sp["q_max"])
                            if sp["cheeger"]["exact"] and qm > 0.0:
                                _chk("ctmc_cheeger_inequality", (phi_c * phi_c) / (2.0 * qm) - 1e-8 <= gq <= 2.0 * phi_c + 1e-8, "CTMC Cheeger inequality failed.")
                        else:
                            rg = float(sp["right_spectral_gap"])
                            if sp["cheeger"]["exact"]:
                                _chk("dtmc_cheeger_inequality", (phi_c * phi_c) / 2.0 - 1e-8 <= rg <= 2.0 * phi_c + 1e-8, "DTMC Cheeger inequality failed.")
                    lo = sp.get("mixing_time_lower_bound")
                    hi = sp.get("mixing_time_upper_bound")
                    if lo is not None and hi is not None:
                        _chk("mixing_bounds_ordered", float(lo) <= float(hi) + 1e-9, f"Mixing lower ({lo}) > upper ({hi}).")

            if results.get("absorbing") is not None:
                ab = results["absorbing"]
                t_idx = ab["transient_states"]
                a_idx = ab["absorbing_states"]
                nt = len(t_idx)
                na = len(a_idx)
                N_mat = np.array(ab["fundamental_matrix_N"], dtype=np.float64)
                B_mat = np.array(ab["absorption_probabilities_B"], dtype=np.float64)
                t_vec = np.array(ab["expected_absorption_times"], dtype=np.float64)
                Q_T = mat[np.ix_(t_idx, t_idx)]
                R = mat[np.ix_(t_idx, a_idx)]
                M_inv = (-Q_T) if is_ctmc else (np.eye(nt, dtype=np.float64) - Q_T)
                _chk("fundamental_matrix_inverse", N_mat.shape == (nt, nt) and float(np.max(np.abs(M_inv @ N_mat - np.eye(nt)))) <= 1e-8, "Fundamental matrix inverse check failed.")
                _chk("fundamental_matrix_nonneg", float(np.min(N_mat)) >= -1e-9, "Fundamental matrix has negative entry.")
                _chk("absorption_probs_B_exact", B_mat.shape == (nt, na) and float(np.max(np.abs(B_mat - N_mat @ R))) <= 1e-8 and float(np.max(np.abs(np.sum(B_mat, axis=1) - 1.0))) <= 1e-8, "Absorption probabilities B = N R failed.")
                _chk("absorption_times_t_exact", t_vec.shape == (nt,) and float(np.max(np.abs(t_vec - N_mat @ np.ones(nt)))) <= 1e-8, "Expected absorption times t = N 1 failed.")

        elif wtype == "martingale_concentration_witness":
            if results.get("mode") == "filtration_tree":
                recomputed = solve_martingale_concentration_witness(inputs)
                ref_r = recomputed["results"]
                _chk("drift_classification_exact", results["drift_analysis"]["classification"] == ref_r["drift_analysis"]["classification"], "Drift classification mismatch.")
                _chk("ost_expected_X_tau_exact", abs(float(results["optional_stopping"]["expected_X_tau"]) - float(ref_r["optional_stopping"]["expected_X_tau"])) <= 1e-9, "Doob OST E[X_tau] mismatch.")
                _chk("frontier_prob_sum_one", abs(float(results["optional_stopping"]["frontier_prob_sum"]) - 1.0) <= 1e-9, "Stopping frontier prob sum != 1.")
                if results["drift_analysis"]["is_martingale"]:
                    _chk("ost_martingale_equality", abs(float(results["optional_stopping"]["expected_X_tau"]) - float(results["initial_value_X0"])) <= 1e-9, "Martingale OST E[X_tau] != X_0.")
                if results.get("ville") is not None and results["ville"]["applicable"]:
                    _chk("ville_inequality_holds", float(results["ville"]["exact_crossing_probability"]) <= float(results["ville"]["ville_upper_bound"]) + 1e-9, "Ville's inequality violated.")
                az = results["azuma_hoeffding"]
                if az["azuma_symmetric_upper_bound"] is not None:
                    _chk("azuma_upper_holds", float(az["exact_upper_tail_prob"]) <= float(az["azuma_symmetric_upper_bound"]) + 1e-9, "Azuma-Hoeffding upper bound violated.")
                    _chk("hoeffding_range_upper_holds", float(az["exact_upper_tail_prob"]) <= float(az["hoeffding_range_upper_bound"]) + 1e-9, "Hoeffding-range upper bound violated.")
                if az["azuma_symmetric_lower_bound"] is not None:
                    _chk("azuma_lower_holds", float(az["exact_lower_tail_prob"]) <= float(az["azuma_symmetric_lower_bound"]) + 1e-9, "Azuma-Hoeffding lower bound violated.")
                fr = results["freedman"]
                if fr["applicable"]:
                    if fr.get("upper_tail_bernstein_bound") is not None:
                        _chk("freedman_upper_bernstein_holds", float(fr["exact_maximal_upper_tail_prob"]) <= float(fr["upper_tail_bernstein_bound"]) + 1e-9, "Freedman upper Bernstein bound violated.")
                        _chk("freedman_upper_bennett_holds", float(fr["exact_maximal_upper_tail_prob"]) <= float(fr["upper_tail_exact_bennett_bound"]) + 1e-9, "Freedman upper Bennett bound violated.")
                    if fr.get("lower_tail_bernstein_bound") is not None:
                        _chk("freedman_lower_bernstein_holds", float(fr["exact_maximal_lower_tail_prob"]) <= float(fr["lower_tail_bernstein_bound"]) + 1e-9, "Freedman lower Bernstein bound violated.")
                        _chk("freedman_lower_bennett_holds", float(fr["exact_maximal_lower_tail_prob"]) <= float(fr["lower_tail_exact_bennett_bound"]) + 1e-9, "Freedman lower Bennett bound violated.")
                _chk("doob_decomp_exact", abs(float(results["doob_decomposition"]["martingale_component_max_drift"])) <= 1e-9, "Doob decomposition martingale component invalid.")
            else:
                recomputed = solve_martingale_concentration_witness(inputs)
                ref_r = recomputed["results"]
                if results.get("azuma_hoeffding") is not None:
                    az_c = results["azuma_hoeffding"]
                    az_r = ref_r["azuma_hoeffding"]
                    _chk("parametric_azuma_sum_c2", abs(float(az_c["sum_c_squared"]) - float(az_r["sum_c_squared"])) <= 1e-9, "Parametric Azuma sum_c^2 mismatch.")
                    for k in ("upper_tail_bound", "lower_tail_bound", "two_sided_bound"):
                        if az_r.get(k) is not None:
                            _chk(f"parametric_azuma_{k}", az_c.get(k) is not None and abs(float(az_c[k]) - float(az_r[k])) <= 1e-9, f"Parametric Azuma {k} mismatch.")
                if results.get("freedman") is not None:
                    fr_c = results["freedman"]
                    fr_r = ref_r["freedman"]
                    for k in ("upper_tail_bernstein_bound", "upper_tail_exact_bennett_bound", "two_sided_bernstein_bound", "two_sided_exact_bennett_bound"):
                        if fr_r.get(k) is not None:
                            _chk(f"parametric_freedman_{k}", fr_c.get(k) is not None and abs(float(fr_c[k]) - float(fr_r[k])) <= 1e-9, f"Parametric Freedman {k} mismatch.")
                if results.get("ville") is not None:
                    vi_c = results["ville"]
                    vi_r = ref_r["ville"]
                    if vi_r.get("ville_upper_bound") is not None:
                        _chk("parametric_ville_exact", vi_c.get("ville_upper_bound") is not None and abs(float(vi_c["ville_upper_bound"]) - float(vi_r["ville_upper_bound"])) <= 1e-9, "Parametric Ville bound mismatch.")
        else:
            failures.append(f"Unknown witness_type: {wtype!r}.")
            checks["known_witness_type"] = False
    except Exception as exc:
        failures.append(f"Independent verification raised {type(exc).__name__}: {exc}")
        checks["independent_recheck_no_error"] = False

    math_checks = {k: v for k, v in checks.items() if k != "sha256_digest_valid"}
    math_valid = bool(math_checks) and all(math_checks.values()) and not any(
        f for f in failures if "SHA-256" not in f and "witness_sha256" not in f
    )
    valid = bool(digest_valid and math_valid and len(failures) == 0)

    return {
        "ok": True,
        "valid": valid,
        "witness_type": wtype,
        "digest_valid": digest_valid,
        "math_valid": math_valid,
        "tamper_detected": not valid,
        "checks": checks,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------

QUEUING_MARKOV_MARTINGALE_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #151: Exact queuing networks (Open Product-Form + Little's Law, Closed Gordon-Newell "
            "Buzen convolution cross-verified with MVA), classical queues (M/M/c Erlang-C, M/M/c/K "
            "finite-capacity + Erlang-B, M/G/1 Pollaczek-Khinchine + Takacs variance), DTMC/CTMC "
            "stationary/ergodic/Kolmogorov-reversibility/spectral-Cheeger/absorbing-chain solver, "
            "and finite-filtration martingale drift / Doob OST / Ville / Azuma-Hoeffding / Freedman "
            "concentration witness oracle with SHA-256 independent verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Oracle action to execute.",
                },
                "payload": {
                    "type": "object",
                    "description": "Action-specific parameters object.",
                },
            },
            "required": ["action", "payload"],
            "additionalProperties": False,
        },
    },
}

OPENAI_TOOL_SCHEMA = QUEUING_MARKOV_MARTINGALE_ORACLE_SCHEMA
TOOL_SCHEMA = QUEUING_MARKOV_MARTINGALE_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(_strict_dumps(QUEUING_MARKOV_MARTINGALE_ORACLE_SCHEMA))


_DISPATCH_UNSET: Any = object()


def dispatch_queuing_open_network_markov_ergodic_and_martingale_oracle(
    action: Any,
    payload: Any = _DISPATCH_UNSET,
) -> dict[str, Any]:
    """Fuzzer-safe unified dispatcher.

    Supports both:
      - Primary signature: `dispatch_...(action: str, payload: dict)`
      - Envelope signature: `dispatch_...({"action": ..., "payload": ...})` (or `"params"`)
    Never raises uncaught exceptions; always returns strict-JSON-serializable dict.
    """
    raw_action: Any = action
    raw_payload: Any = payload
    try:
        # Support single-argument envelope or bare-action call when payload is omitted
        if payload is _DISPATCH_UNSET:
            if isinstance(action, Mapping):
                _check_input_structure(action)
                raw_action = action.get("action")
                if "payload" in action:
                    raw_payload = action.get("payload")
                elif "params" in action:
                    raw_payload = action.get("params")
                else:
                    raw_payload = {k: v for k, v in action.items() if k != "action"}
            elif isinstance(action, str) and action.lstrip().startswith("{"):
                if len(action.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _error_response("INPUT_TOO_LARGE", "JSON argument exceeds byte limit.")
                parsed = json.loads(action)
                if not isinstance(parsed, Mapping):
                    return _error_response("INVALID_PAYLOAD", "JSON argument must decode to an object.")
                _check_input_structure(parsed)
                raw_action = parsed.get("action")
                if "payload" in parsed:
                    raw_payload = parsed.get("payload")
                elif "params" in parsed:
                    raw_payload = parsed.get("params")
                else:
                    raw_payload = {k: v for k, v in parsed.items() if k != "action"}
            elif isinstance(action, str):
                raw_payload = {}
            else:
                return _error_response("INVALID_ACTION", "Action must be a non-empty string.")

        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("INVALID_ACTION", "Action must be a non-empty string.")
        act = raw_action.strip()

        if isinstance(raw_payload, str):
            if len(raw_payload.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _error_response("INPUT_TOO_LARGE", "Payload JSON string exceeds byte limit.", action=act)
            raw_payload = json.loads(raw_payload)

        if not isinstance(raw_payload, Mapping):
            return _error_response("INVALID_PAYLOAD", "Payload must be a dict/object.", action=act)

        _check_input_structure(raw_payload)

        if act == "open_product_form_network":
            return solve_open_product_form_network(raw_payload)
        if act == "closed_gordon_newell_network":
            return solve_closed_gordon_newell_network(raw_payload)
        if act == "mmc_erlang_c":
            return solve_mmc_erlang_c(raw_payload)
        if act == "mmck_finite_capacity":
            return solve_mmck_finite_capacity(raw_payload)
        if act == "mg1_pollaczek_khinchine":
            return solve_mg1_pollaczek_khinchine(raw_payload)
        if act == "markov_chain_analysis":
            return solve_markov_chain_analysis(raw_payload)
        if act == "martingale_concentration_witness":
            return solve_martingale_concentration_witness(raw_payload)
        if act == "verify_witness":
            target = raw_payload.get("witness", raw_payload) if isinstance(raw_payload, Mapping) else raw_payload
            return verify_queuing_markov_witness(target)
        if act == "certify":
            seed_val = _as_int(raw_payload.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2**31 - 1)
            cert = certify_queuing_markov_oracle(out_path=None, seed=seed_val)
            return {"ok": bool(cert["payload"]["all_invariants_passed"]), "certification": cert}

        return _error_response(
            "UNKNOWN_ACTION",
            f"Unsupported action {act!r}. Valid actions: {', '.join(VALID_ACTIONS)}.",
            action=act,
        )
    except QueuingMarkovError as exc:
        return _error_response(exc.error_code, exc.message, action=str(raw_action) if isinstance(raw_action, str) else None, details=exc.details)
    except json.JSONDecodeError as exc:
        return _error_response("INVALID_JSON", f"Malformed JSON input: {exc.msg}")
    except Exception as exc:
        return _error_response("INTERNAL_ERROR", f"{type(exc).__name__}: {exc}")


# Concise alias required by contract
dispatch_queuing_markov_oracle = dispatch_queuing_open_network_markov_ergodic_and_martingale_oracle
run_tool = dispatch_queuing_open_network_markov_ergodic_and_martingale_oracle
execute_tool = dispatch_queuing_open_network_markov_ergodic_and_martingale_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Certification Suite & Signed Receipt Verifier
# ---------------------------------------------------------------------------

def _build_binomial_tree(depth_T: int, x0: float, up: float, down: float, p_up: float) -> dict[str, Any]:
    """Build an exact finite binary filtration tree of depth T."""
    nodes: list[dict[str, Any]] = []
    q: deque[tuple[str, float, int]] = deque([("r", x0, 0)])
    while q:
        nid, val, d = q.popleft()
        if d < depth_T:
            uid = nid + "U"
            did = nid + "D"
            nodes.append({"id": nid, "value": val, "children": [{"id": uid, "prob": p_up}, {"id": did, "prob": 1.0 - p_up}]})
            q.append((uid, val + up, d + 1))
            q.append((did, val + down, d + 1))
        else:
            nodes.append({"id": nid, "value": val, "children": []})
    return {"root_id": "r", "nodes": nodes}


def certify_queuing_markov_oracle(
    *,
    out_path: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 mathematical & adversarial certification invariants and optionally seal signed JSON."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    # Inv 01: Open Product-Form Queuing Network with feedback & routing splits + Little's Law + product-form
    w_j1 = solve_open_product_form_network({
        "external_arrivals": [2.0, 1.0, 0.5, 0.0],
        "service_rates": [10.0, 8.0, 7.0, 9.0],
        "routing_matrix": [
            [0.0, 0.5, 0.2, 0.1],
            [0.1, 0.0, 0.4, 0.2],
            [0.0, 0.1, 0.0, 0.5],
            [0.2, 0.0, 0.1, 0.0],
        ],
        "sample_state": [1, 2, 0, 1],
    })
    v_j1 = verify_queuing_markov_witness(w_j1)
    checks["inv01_open_qnet_tandem_and_feedback_littles_law"] = bool(
        w_j1["ok"]
        and v_j1["valid"]
        and w_j1["certificates"]["traffic_equation_max_residual"] < 1e-12
        and w_j1["certificates"]["flow_conservation_error"] < 1e-12
        and w_j1["certificates"]["littles_law_L_residual"] < 1e-12
        and w_j1["results"]["product_form"]["joint_product_form_prob"] > 0.0
    )
    metrics["open_qnet_L"] = round(w_j1["results"]["total_mean_jobs_L"], 8)
    metrics["open_qnet_littles_err"] = w_j1["certificates"]["littles_law_L_residual"]

    # Inv 02: Multi-server Open Product-Form + unstable & closed-trap rejection
    w_j2 = solve_open_product_form_network({
        "external_arrivals": [5.0, 2.0, 1.0],
        "service_rates": [4.0, 6.0, 3.0],
        "servers": [2, 1, 3],
        "routing_matrix": [
            [0.0, 0.3, 0.4],
            [0.1, 0.0, 0.5],
            [0.0, 0.1, 0.0],
        ],
    })
    v_j2 = verify_queuing_markov_witness(w_j2)
    r_unstable = dispatch_queuing_markov_oracle("open_product_form_network", {
        "external_arrivals": [5.0, 1.0],
        "service_rates": [4.0, 10.0],
        "routing_matrix": [[0.0, 0.5], [0.2, 0.0]],
    })
    r_trap = dispatch_queuing_markov_oracle("open_product_form_network", {
        "external_arrivals": [1.0, 0.0],
        "service_rates": [10.0, 10.0],
        "routing_matrix": [[0.0, 1.0], [1.0, 0.0]],
    })
    checks["inv02_open_qnet_multiserver_and_stability_rejection"] = bool(
        w_j2["ok"]
        and v_j2["valid"]
        and w_j2["certificates"]["littles_law_L_residual"] < 1e-11
        and (not r_unstable["ok"] and r_unstable["error_code"] == "UNSTABLE_OPEN_QNET")
        and (not r_trap["ok"] and r_trap["error_code"] == "CLOSED_TRAP_ROUTING")
    )

    # Inv 03: Closed Gordon-Newell Buzen vs MVA exact (< 1e-10) + brute-force enumeration check
    w_gn1 = solve_closed_gordon_newell_network({
        "num_jobs": 15,
        "service_rates": [2.0, 3.5, 1.8, 4.2],
        "routing_matrix": [
            [0.0, 0.6, 0.4, 0.0],
            [0.2, 0.0, 0.3, 0.5],
            [0.5, 0.1, 0.0, 0.4],
            [0.7, 0.3, 0.0, 0.0],
        ],
    })
    v_gn1 = verify_queuing_markov_witness(w_gn1)
    w_gn_small = solve_closed_gordon_newell_network({
        "num_jobs": 6,
        "service_rates": [1.5, 2.5, 3.0],
        "visit_ratios": [1.0, 1.5, 0.8],
        "verify_enumeration": True,
    })
    enum_ok = bool(
        w_gn_small["results"]["enumeration_crosscheck"]["enumerated"]
        and w_gn_small["results"]["enumeration_crosscheck"]["L_max_diff"] < 1e-12
        and w_gn_small["results"]["enumeration_crosscheck"]["log_G_N_diff"] < 1e-12
    )
    checks["inv03_closed_gordon_newell_buzen_vs_mva_exact"] = bool(
        w_gn1["ok"]
        and v_gn1["valid"]
        and w_gn1["certificates"]["buzen_vs_mva_agreement"]
        and w_gn1["certificates"]["buzen_vs_mva_max_diff_L"] < 1e-12
        and w_gn1["certificates"]["buzen_vs_mva_max_diff_W"] < 1e-12
        and w_gn1["certificates"]["buzen_vs_mva_max_diff_X"] < 1e-12
        and w_gn1["certificates"]["job_conservation_buzen_error"] < 1e-12
        and enum_ok
    )
    metrics["gordon_newell_buzen_mva_max_diff_L"] = w_gn1["certificates"]["buzen_vs_mva_max_diff_L"]

    # Inv 04: Closed Gordon-Newell large N=200 extreme-scale overflow immunity
    w_gn_large = solve_closed_gordon_newell_network({
        "num_jobs": 200,
        "service_rates": [1e-3, 1.5e-3, 1e3, 2e-3],
        "visit_ratios": [1.0, 1.2, 0.5, 0.9],
    })
    v_gn_large = verify_queuing_markov_witness(w_gn_large)
    checks["inv04_closed_gordon_newell_large_N_overflow_immunity"] = bool(
        w_gn_large["ok"]
        and v_gn_large["valid"]
        and w_gn_large["certificates"]["buzen_vs_mva_agreement"]
        and w_gn_large["certificates"]["job_conservation_buzen_error"] < 1e-9
        and not w_gn_large["results"]["buzen"]["G_N_finite_float64"]
    )

    # Inv 05: M/M/c Erlang-C exact at c=1, c=4, and high c=120 + unstable rejection
    w_mm1 = solve_mmc_erlang_c({"arrival_rate": 3.0, "service_rate": 5.0, "servers": 1, "wait_threshold": 0.5})
    w_mmc4 = solve_mmc_erlang_c({"arrival_rate": 12.0, "service_rate": 4.0, "servers": 4, "wait_threshold": 0.25})
    w_mmc120 = solve_mmc_erlang_c({"arrival_rate": 110.0, "service_rate": 1.0, "servers": 120})
    r_mmc_bad = dispatch_queuing_markov_oracle("mmc_erlang_c", {"arrival_rate": 16.0, "service_rate": 4.0, "servers": 4})
    checks["inv05_mmc_erlang_c_exact_and_high_c_stability"] = bool(
        verify_queuing_markov_witness(w_mm1)["valid"]
        and verify_queuing_markov_witness(w_mmc4)["valid"]
        and verify_queuing_markov_witness(w_mmc120)["valid"]
        and abs(w_mm1["results"]["L"] - 1.5) < 1e-12
        and abs(w_mm1["results"]["erlang_c"] - 0.6) < 1e-12
        and w_mmc120["results"]["erlang_c_identity_error"] < 1e-12
        and (not r_mmc_bad["ok"] and r_mmc_bad["error_code"] == "UNSTABLE_QUEUE")
    )

    # Inv 06: M/M/c/K across rho < 1, rho = 1, rho > 1 + Erlang-B identity at K = c
    w_eb = solve_mmck_finite_capacity({"arrival_rate": 8.0, "service_rate": 2.0, "servers": 5, "capacity": 5})
    w_crit = solve_mmck_finite_capacity({"arrival_rate": 6.0, "service_rate": 2.0, "servers": 3, "capacity": 10})
    w_over = solve_mmck_finite_capacity({"arrival_rate": 15.0, "service_rate": 2.0, "servers": 3, "capacity": 12})
    checks["inv06_mmck_finite_capacity_and_erlang_b_identity"] = bool(
        verify_queuing_markov_witness(w_eb)["valid"]
        and verify_queuing_markov_witness(w_crit)["valid"]
        and verify_queuing_markov_witness(w_over)["valid"]
        and w_eb["certificates"]["erlang_b_verified"]
        and w_crit["certificates"]["all_checks_passed"]
        and w_over["certificates"]["all_checks_passed"]
        and w_over["results"]["blocking_probability_PK"] > 0.5
    )

    # Inv 07: M/G/1 Pollaczek-Khinchine mean, Takacs variance & special cases (M/M/1, M/D/1, H2)
    w_mg1_exp = solve_mg1_pollaczek_khinchine({"arrival_rate": 3.0, "service_distribution": "exponential", "service_rate": 5.0})
    w_mg1_det = solve_mg1_pollaczek_khinchine({"arrival_rate": 3.0, "service_distribution": "deterministic", "mean_service_time": 0.2})
    w_mg1_h2 = solve_mg1_pollaczek_khinchine({
        "arrival_rate": 1.0,
        "service_distribution": "hyperexponential",
        "branch_probs": [0.7, 0.3],
        "branch_rates": [5.0, 1.0],
    })
    r_bad_mom = dispatch_queuing_markov_oracle("mg1_pollaczek_khinchine", {
        "arrival_rate": 1.0, "mean_service_time": 0.5, "second_moment": 0.1,
    })
    # Exact M/D/1 variance formula: d^2 * rho * (4 - rho) / (12 * (1 - rho)^2)
    d_val, rho_val = 0.2, 0.6
    md1_var_exact = (d_val ** 2) * rho_val * (4.0 - rho_val) / (12.0 * ((1.0 - rho_val) ** 2))
    checks["inv07_mg1_pollaczek_khinchine_mean_variance_and_special_cases"] = bool(
        verify_queuing_markov_witness(w_mg1_exp)["valid"]
        and verify_queuing_markov_witness(w_mg1_det)["valid"]
        and verify_queuing_markov_witness(w_mg1_h2)["valid"]
        and abs(w_mg1_exp["results"]["W_q"] - w_mm1["results"]["W_q"]) < 1e-12
        and abs(w_mg1_exp["results"]["var_W_q"] - w_mm1["results"]["var_W_q"]) < 1e-12
        and abs(w_mg1_det["results"]["W_q"] - 0.5 * w_mg1_exp["results"]["W_q"]) < 1e-12
        and abs(w_mg1_det["results"]["var_W_q"] - md1_var_exact) < 1e-12
        and w_mg1_h2["results"]["cv_squared"] > 1.0
        and (not r_bad_mom["ok"] and r_bad_mom["error_code"] == "IMPOSSIBLE_MOMENTS")
    )

    # Inv 08: DTMC stationary, periodicity, ergodicity, detailed balance <-> Kolmogorov cycle
    # Reversible birth-death chain on 4 states
    P_rev = [
        [0.5, 0.5, 0.0, 0.0],
        [0.25, 0.5, 0.25, 0.0],
        [0.0, 0.25, 0.5, 0.25],
        [0.0, 0.0, 0.5, 0.5],
    ]
    # Periodic bipartite 4-cycle (period 2, irreducible, NOT ergodic)
    P_per = [
        [0.0, 0.5, 0.0, 0.5],
        [0.5, 0.0, 0.5, 0.0],
        [0.0, 0.5, 0.0, 0.5],
        [0.5, 0.0, 0.5, 0.0],
    ]
    # Non-reversible 3-cycle with symmetric support (violates Kolmogorov cycle product!)
    P_nonrev = [
        [0.1, 0.7, 0.2],
        [0.2, 0.1, 0.7],
        [0.7, 0.2, 0.1],
    ]
    w_d_rev = solve_markov_chain_analysis({"chain_type": "dtmc", "transition_matrix": P_rev})
    w_d_per = solve_markov_chain_analysis({"chain_type": "dtmc", "transition_matrix": P_per})
    w_d_nr = solve_markov_chain_analysis({"chain_type": "dtmc", "transition_matrix": P_nonrev})
    checks["inv08_dtmc_stationary_ergodicity_periodicity_and_reversibility"] = bool(
        verify_queuing_markov_witness(w_d_rev)["valid"]
        and verify_queuing_markov_witness(w_d_per)["valid"]
        and verify_queuing_markov_witness(w_d_nr)["valid"]
        and w_d_rev["results"]["structure"]["is_ergodic"]
        and w_d_rev["results"]["reversibility"]["is_reversible"]
        and w_d_rev["results"]["reversibility"]["kolmogorov_reconstructed_pi_max_diff"] < 1e-12
        and w_d_per["results"]["structure"]["is_irreducible"]
        and w_d_per["results"]["structure"]["period"] == 2
        and not w_d_per["results"]["structure"]["is_ergodic"]
        and not w_d_nr["results"]["reversibility"]["is_reversible"]
        and w_d_nr["results"]["reversibility"]["detailed_balance_matches_kolmogorov"]
        and w_d_nr["results"]["reversibility"]["kolmogorov_cycle_certificate"]["violation_witness"]["type"] == "kolmogorov_cycle_imbalance"
    )

    # Inv 09: CTMC generator stationary, Kolmogorov reversibility & Lawler-Sokal Cheeger
    Q_rev = [
        [-2.0, 2.0, 0.0],
        [1.0, -4.0, 3.0],
        [0.0, 1.5, -1.5],
    ]
    Q_nonrev = [
        [-4.0, 3.0, 1.0],
        [1.0, -4.0, 3.0],
        [3.0, 1.0, -4.0],
    ]
    w_c_rev = solve_markov_chain_analysis({"chain_type": "ctmc", "generator_matrix": Q_rev})
    w_c_nr = solve_markov_chain_analysis({"chain_type": "ctmc", "generator_matrix": Q_nonrev})
    checks["inv09_ctmc_generator_stationary_kolmogorov_and_cheeger"] = bool(
        verify_queuing_markov_witness(w_c_rev)["valid"]
        and verify_queuing_markov_witness(w_c_nr)["valid"]
        and w_c_rev["results"]["reversibility"]["is_reversible"]
        and w_c_rev["results"]["spectral_and_mixing"]["cheeger_inequality_holds"]
        and w_c_rev["results"]["reversibility"]["kolmogorov_reconstructed_pi_max_diff"] < 1e-12
        and not w_c_nr["results"]["reversibility"]["is_reversible"]
        and w_c_nr["results"]["reversibility"]["detailed_balance_matches_kolmogorov"]
        and w_c_nr["results"]["spectral_and_mixing"]["cheeger_inequality_holds"]
    )

    # Inv 10: DTMC spectral gap, exact Cheeger bottleneck, LPW mixing bounds & Fill non-reversible bound
    # 6-state lazy barbell (two 3-cliques joined by thin bridge)
    P_barbell = [
        [0.5, 0.25, 0.25, 0.0, 0.0, 0.0],
        [0.25, 0.5, 0.25, 0.0, 0.0, 0.0],
        [0.2, 0.2, 0.5, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.5, 0.2, 0.2],
        [0.0, 0.0, 0.0, 0.25, 0.5, 0.25],
        [0.0, 0.0, 0.0, 0.25, 0.25, 0.5],
    ]
    w_bar = solve_markov_chain_analysis({"chain_type": "dtmc", "transition_matrix": P_barbell, "mixing_epsilon": 0.25})
    sp_bar = w_bar["results"]["spectral_and_mixing"]
    sp_nr = w_d_nr["results"]["spectral_and_mixing"]
    checks["inv10_dtmc_spectral_gap_cheeger_and_mixing_time_bounds"] = bool(
        verify_queuing_markov_witness(w_bar)["valid"]
        and sp_bar["cheeger"]["exact"]
        and sp_bar["cheeger_inequality_holds"]
        and sp_bar["mixing_time_lower_bound"] <= sp_bar["mixing_time_upper_bound"]
        and sp_bar["empirical_tv_at_upper_bound"] <= 0.25 + 1e-12
        and sp_nr["empirical_tv_at_upper_bound"] <= 0.25 + 1e-12
    )
    metrics["barbell_cheeger_phi"] = round(sp_bar["cheeger"]["conductance_phi"], 6)
    metrics["barbell_spectral_gap"] = round(sp_bar["absolute_spectral_gap"], 6)

    # Inv 11: Absorbing DTMC (Gambler's Ruin exact formulas) & Absorbing CTMC fundamental matrix
    # Fair Gambler's Ruin on states {0, 1, 2, 3, 4} with 0 and 4 absorbing: B[i, 4] = i/4, E[tau_i] = i*(4-i)
    P_gr = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]
    w_abs_d = solve_markov_chain_analysis({"chain_type": "dtmc", "analysis_mode": "absorbing", "transition_matrix": P_gr})
    # Absorbing CTMC: 2-stage Erlang-like phase-type with absorbing state 2 (rates 2.0 and 3.0 => E[tau_0] = 1/2 + 1/3 = 5/6)
    Q_abs = [
        [-2.0, 2.0, 0.0],
        [0.0, -3.0, 3.0],
        [0.0, 0.0, 0.0],
    ]
    w_abs_c = solve_markov_chain_analysis({"chain_type": "ctmc", "analysis_mode": "absorbing", "generator_matrix": Q_abs})
    B_gr = w_abs_d["results"]["absorbing"]["absorption_probabilities_B"]
    t_gr = w_abs_d["results"]["absorbing"]["expected_absorption_times"]
    t_ctmc = w_abs_c["results"]["absorbing"]["expected_absorption_times"]
    v_ctmc = w_abs_c["results"]["absorbing"]["absorption_time_variances"]
    checks["inv11_absorbing_dtmc_and_ctmc_fundamental_matrix_hitting_times"] = bool(
        verify_queuing_markov_witness(w_abs_d)["valid"]
        and verify_queuing_markov_witness(w_abs_c)["valid"]
        and abs(B_gr[0][1] - 0.25) < 1e-12
        and abs(B_gr[1][1] - 0.5) < 1e-12
        and abs(B_gr[2][1] - 0.75) < 1e-12
        and abs(t_gr[0] - 3.0) < 1e-12
        and abs(t_gr[1] - 4.0) < 1e-12
        and abs(t_gr[2] - 3.0) < 1e-12
        and abs(t_ctmc[0] - (0.5 + 1.0 / 3.0)) < 1e-12
        and abs(v_ctmc[0] - (0.25 + 1.0 / 9.0)) < 1e-12
    )

    # Inv 12: Martingale / submartingale / supermartingale drift classification & Doob decomposition
    t_mart = _build_binomial_tree(4, 10.0, +1.0, -1.0, 0.5)
    t_sub = _build_binomial_tree(3, 10.0, +1.0, -1.0, 0.7)
    t_sup = _build_binomial_tree(3, 10.0, +1.0, -1.0, 0.3)
    w_m = solve_martingale_concentration_witness({"filtration_tree": t_mart, "tail_epsilon": 2.0})
    w_sub = solve_martingale_concentration_witness({"filtration_tree": t_sub, "tail_epsilon": 2.0})
    w_sup = solve_martingale_concentration_witness({"filtration_tree": t_sup, "tail_epsilon": 2.0, "ville_threshold": 12.0})
    checks["inv12_martingale_filtration_drift_and_doob_decomposition"] = bool(
        verify_queuing_markov_witness(w_m)["valid"]
        and verify_queuing_markov_witness(w_sub)["valid"]
        and verify_queuing_markov_witness(w_sup)["valid"]
        and w_m["results"]["drift_analysis"]["classification"] == "martingale"
        and w_sub["results"]["drift_analysis"]["classification"] == "submartingale"
        and w_sup["results"]["drift_analysis"]["classification"] == "supermartingale"
        and w_sub["certificates"]["doob_decomposition_verified"]
        and w_sup["certificates"]["doob_decomposition_verified"]
    )

    # Inv 13: Doob Optional Stopping (asymmetric barrier stopping) + Ville's maximal inequality (including tight equality)
    w_ost_m = solve_martingale_concentration_witness({
        "filtration_tree": t_mart,
        "stopping_rule": {"type": "barrier", "upper": 12.0, "lower": 9.0},
        "ville_threshold": 12.0,
    })
    w_ost_sub = solve_martingale_concentration_witness({
        "filtration_tree": t_sub,
        "stopping_rule": {"type": "barrier", "upper": 12.0, "lower": 9.0},
    })
    # Tight Ville equality: nonnegative martingale starting at 1.0 jumping to 0 (w.p. 1-1/a) or a=4 (w.p. 1/4)
    tight_ville_tree = {
        "root_id": "r",
        "nodes": [
            {"id": "r", "value": 1.0, "children": [{"id": "hit", "prob": 0.25}, {"id": "zero", "prob": 0.75}]},
            {"id": "hit", "value": 4.0, "children": []},
            {"id": "zero", "value": 0.0, "children": []},
        ],
    }
    w_ville_tight = solve_martingale_concentration_witness({"filtration_tree": tight_ville_tree, "ville_threshold": 4.0})
    # Clairvoyant non-adapted stopping time must be rejected!
    r_clair = dispatch_queuing_markov_oracle("martingale_concentration_witness", {
        "filtration_tree": _build_binomial_tree(2, 0.0, 1.0, -1.0, 0.5),
        "stopping_times_by_leaf": {"rUU": 1, "rUD": 2, "rDU": 2, "rDD": 2},
    })
    checks["inv13_doob_optional_stopping_and_ville_maximal_inequality"] = bool(
        verify_queuing_markov_witness(w_ost_m)["valid"]
        and verify_queuing_markov_witness(w_ost_sub)["valid"]
        and verify_queuing_markov_witness(w_ville_tight)["valid"]
        and w_ost_m["certificates"]["ost_verified"]
        and abs(w_ost_m["results"]["optional_stopping"]["expected_X_tau_minus_X0"]) < 1e-12
        and w_ost_sub["certificates"]["ost_verified"]
        and w_ost_sub["results"]["optional_stopping"]["expected_X_tau_minus_X0"] > 0.0
        and w_ville_tight["results"]["ville"]["inequality_holds"]
        and abs(w_ville_tight["results"]["ville"]["slack"]) < 1e-12
        and (not r_clair["ok"] and r_clair["error_code"] == "NON_ADAPTED_STOPPING_TIME")
    )

    # Inv 14: Azuma-Hoeffding & Freedman tail bounds (low-variance asymmetric martingale where Freedman << Azuma!)
    # Rare jump martingale: +9 w.p. 0.1, -1 w.p. 0.9 => E[d]=0, Var(d)=9, |d|<=9 (c=9, c^2=81 vs Var=9!)
    t_rare = _build_binomial_tree(5, 0.0, +9.0, -1.0, 0.1)
    w_conc = solve_martingale_concentration_witness({"filtration_tree": t_rare, "tail_epsilon": 12.0})
    f_bern = w_conc["results"]["freedman"]["upper_tail_bernstein_bound"]
    f_benn = w_conc["results"]["freedman"]["upper_tail_exact_bennett_bound"]
    az_sym = w_conc["results"]["azuma_hoeffding"]["azuma_symmetric_upper_bound"]
    checks["inv14_azuma_hoeffding_and_freedman_concentration_certificates"] = bool(
        verify_queuing_markov_witness(w_conc)["valid"]
        and w_conc["certificates"]["azuma_verified"]
        and w_conc["certificates"]["freedman_verified"]
        and f_benn <= f_bern + 1e-12
        and f_bern < az_sym
    )
    metrics["freedman_vs_azuma_ratio"] = round(f_bern / az_sym, 6) if az_sym > 0 else 0.0

    # Inv 15: Independent witness verifier rejects BOTH bit-tampering AND re-signed mathematical forgeries!
    tampered_bit = json.loads(_strict_dumps(w_j1))
    tampered_bit["results"]["total_mean_jobs_L"] += 0.01
    v_tamper_bit = verify_queuing_markov_witness(tampered_bit)

    forged_resigned = json.loads(_strict_dumps(w_j1))
    forged_resigned["results"]["total_mean_jobs_L"] += 0.5
    forged_resigned = _sign_witness(forged_resigned)  # valid SHA-256, WRONG math!
    v_forged = verify_queuing_markov_witness(forged_resigned)

    forged_gn = json.loads(_strict_dumps(w_gn1))
    forged_gn["results"]["buzen"]["mean_queue_lengths_L"][0] += 0.1
    forged_gn = _sign_witness(forged_gn)
    v_forged_gn = verify_queuing_markov_witness(forged_gn)

    checks["inv15_independent_witness_verifier_and_tamper_rejection"] = bool(
        (not v_tamper_bit["valid"] and not v_tamper_bit["digest_valid"] and v_tamper_bit["tamper_detected"])
        and (not v_forged["valid"] and v_forged["digest_valid"] and not v_forged["math_valid"])
        and (not v_forged_gn["valid"] and v_forged_gn["digest_valid"] and not v_forged_gn["math_valid"])
    )

    # Inv 16: Adversarial fuzzer hardening (clean structured errors, zero crashes/hangs, schema, determinism)
    deep_bomb: Any = {"x": 1}
    for _ in range(45):
        deep_bomb = {"nested": deep_bomb}
    adv_probes: list[tuple[Any, Any]] = [
        ("unknown_action", {}),
        ("", {}),
        (12345, {}),
        ("open_product_form_network", {"external_arrivals": [float("nan")], "service_rates": [1.0], "routing_matrix": [[0.0]]}),
        ("open_product_form_network", {"external_arrivals": [1.0], "service_rates": [-2.0], "routing_matrix": [[0.0]]}),
        ("open_product_form_network", {"external_arrivals": [1.0], "service_rates": [2.0], "routing_matrix": [[1.2]]}),
        ("open_product_form_network", {"external_arrivals": [True], "service_rates": [2.0], "routing_matrix": [[0.0]]}),
        ("closed_gordon_newell_network", {"num_jobs": 100_000, "service_rates": [1.0, 2.0], "visit_ratios": [1.0, 1.0]}),
        ("closed_gordon_newell_network", {"num_jobs": 5, "service_rates": [1.0, 2.0], "routing_matrix": [[1.0, 0.0], [0.0, 1.0]]}),
        ("mmc_erlang_c", {"arrival_rate": 5.0, "service_rate": 5.0, "servers": 1}),
        ("mmc_erlang_c", {"arrival_rate": 1.0, "service_rate": 2.0, "servers": 99_999}),
        ("mmck_finite_capacity", {"arrival_rate": 2.0, "service_rate": 1.0, "servers": 5, "capacity": 3}),
        ("mg1_pollaczek_khinchine", {"arrival_rate": 2.0, "mean_service_time": 0.6, "service_variance": 0.1}),
        ("mg1_pollaczek_khinchine", {"arrival_rate": 0.5, "mean_service_time": 1.0, "second_moment": 2.0, "third_moment": 3.0}),
        ("markov_chain_analysis", {"chain_type": "dtmc", "transition_matrix": [[0.5, 0.6], [0.5, 0.5]]}),
        ("markov_chain_analysis", {"chain_type": "ctmc", "generator_matrix": [[-1.0, 2.0], [1.0, -1.0]]}),
        ("markov_chain_analysis", {"chain_type": "dtmc", "transition_matrix": [[1.0, 0.0], [0.0, 1.0]]}),
        ("markov_chain_analysis", {"chain_type": "dtmc", "analysis_mode": "absorbing", "transition_matrix": [[0.5, 0.5], [0.5, 0.5]]}),
        ("martingale_concentration_witness", {"filtration_tree": {"nodes": [{"id": "a", "value": 0.0, "children": [{"id": "a", "prob": 1.0}]}]}}),
        ("open_product_form_network", deep_bomb),
    ]
    adv_rejected = 0
    max_probe_ms = 0.0
    for act_p, pay_p in adv_probes:
        tp0 = time.perf_counter()
        resp = dispatch_queuing_markov_oracle(act_p, pay_p)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        max_probe_ms = max(max_probe_ms, dt_ms)
        if isinstance(resp, dict) and resp.get("ok") is False and isinstance(resp.get("error_code"), str):
            adv_rejected += 1
    path_traversal_blocked = _validate_safe_out_path("../../../../etc/passwd") is None
    schema_ok = (
        get_openai_tool_schema()["function"]["name"] == TOOL_NAME
        and set(get_openai_tool_schema()["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
    )
    # Deterministic SHA-256 replay check
    w_j1_replay = solve_open_product_form_network(w_j1["inputs"])
    deterministic_sha = hmac.compare_digest(w_j1["witness_sha256"], w_j1_replay["witness_sha256"])
    checks["inv16_adversarial_fuzzer_hardening_and_schema_determinism"] = bool(
        adv_rejected == len(adv_probes)
        and max_probe_ms < 250.0
        and path_traversal_blocked
        and schema_ok
        and deterministic_sha
    )
    metrics["adversarial_probes_rejected"] = f"{adv_rejected}/{len(adv_probes)}"
    metrics["adversarial_max_probe_ms"] = round(max_probe_ms, 3)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    payload_doc: dict[str, Any] = {
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": {
            "status": "PASS" if all_passed else "FAIL",
            "invariants_ratio": f"{passed}/{total}",
            "elapsed_ms": elapsed_ms,
            "base_weight_mutation": 0.0,
            **metrics,
        },
        "elapsed_ms": elapsed_ms,
        "seed": int(seed),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
    }
    payload_sha256 = _canonical_sha256(payload_doc)

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def verify_certification_receipt(path: Path) -> dict[str, Any]:
    """Verify canonical SHA-256 integrity of a sealed certification receipt JSON on disk."""
    try:
        raw_bytes = path.read_bytes()
        doc = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt JSON is not an object."}
        claimed_payload_sha = doc.get("payload_sha256")
        claimed_receipt_sha = doc.get("receipt_sha256")
        payload_doc = doc.get("payload")
        if not isinstance(claimed_payload_sha, str) or not isinstance(claimed_receipt_sha, str) or not isinstance(payload_doc, Mapping):
            return {"valid": False, "error": "Receipt missing required fields."}
        comp_payload_sha = _canonical_sha256(payload_doc)
        body_no_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        comp_receipt_sha = _canonical_sha256(body_no_sig)
        valid = bool(
            hmac.compare_digest(claimed_payload_sha, comp_payload_sha)
            and hmac.compare_digest(claimed_receipt_sha, comp_receipt_sha)
            and bool(payload_doc.get("all_invariants_passed"))
        )
        return {
            "valid": valid,
            "payload_sha256": comp_payload_sha,
            "receipt_sha256": comp_receipt_sha,
            "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "file_bytes": len(raw_bytes),
            "invariants_passed": payload_doc.get("invariants_passed"),
            "invariants_total": payload_doc.get("invariants_total"),
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


certify_oracle = certify_queuing_markov_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-52C — Tool #151: Queuing Networks (Open Product-Form, Closed Gordon-Newell "
            "Buzen/MVA, M/M/c, M/M/c/K, M/G/1), DTMC/CTMC Ergodic/Spectral/Absorbing & "
            "Martingale Concentration Witness Oracle."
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
        help="Run 16-invariant certification suite and write SHA-256 signed audits/queuing_open_network_markov_oracle_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification suite without writing to disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON payload string for --action.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification JSON receipt.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("MISSING_ACTION", "Missing --action for run command."), indent=2))
            return 1
        res = dispatch_queuing_markov_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_queuing_markov_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("INVALID_OUT_PATH", "Output path escapes lab root or is invalid."), indent=2))
            return 1
        cert = certify_queuing_markov_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "tool_name": cert["tool_name"],
            "module_version": cert["module_version"],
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
    "QueuingMarkovError",
    "solve_open_product_form_network",
    "solve_closed_gordon_newell_network",
    "solve_mmc_erlang_c",
    "solve_mmck_finite_capacity",
    "solve_mg1_pollaczek_khinchine",
    "solve_markov_chain_analysis",
    "solve_martingale_concentration_witness",
    "verify_queuing_markov_witness",
    "QUEUING_MARKOV_MARTINGALE_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_queuing_open_network_markov_ergodic_and_martingale_oracle",
    "dispatch_queuing_markov_oracle",
    "run_tool",
    "execute_tool",
    "certify_queuing_markov_oracle",
    "certify_oracle",
    "verify_certification_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
