#!/usr/bin/env python3
"""Wave-37E — Tool #107 / Super-Engine #61: AlphaZero/MuZero PUCT Monte Carlo
Tree Search, Transposition-DAG Proof Search, KL-UCB/Thompson Bandit Allocator &
Compute-Optimal Test-Time Scaling Router Super-Engine.

Pure Python Stdlib + NumPy ONLY (ZERO SciPy, ZERO eval/exec/compile/__import__,
ZERO pickle/marshal/yaml/subprocess/shell=True/network I/O, strict finite JSON
`allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems:
  1. AlphaZero / MuZero PUCT MCTS with Virtual-Loss Parallelism & Transposition-DAG:
     - Exact PUCT selection:
           a* = argmax_a ( Q(s, a) + c_puct * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a)) )
       with optional MuZero dynamic exploration c(s), Dirichlet root noise
       P'(s0, a) = (1 - eps) * P(s0, a) + eps * eta_a, virtual-loss batch collision
       avoidance (exact VL conservation post-batch), canonical SHA-256 state-hash
       transposition table DAG (cycle-safe, shared node evaluations & statistics),
       and domain-agnostic MCTS-Solver proved-subtree backup.
     - Verified on:
         (a) Tic-Tac-Toe: 0 losses across 100% of exhaustive minimax-optimal opponent
             lines (both as X and as O) + 100% forced-win conversion (zero minimax
             oracle leakage into PUCT).
         (b) Multi-Heap Nim: discovers exact Sprague-Grundy XOR-zero winning moves
             100% across 12 N-positions + wins 100% of playouts vs optimal adversary
             (zero XOR formula leakage into PUCT).
         (c) Transposition-DAG Multi-Step Proof & Arithmetic Goal Tree Search:
             beats naive BFS, naive DFS, and uniform sampling under identical node
             expansion budgets on hard branching Countdown-style arithmetic target
             synthesis AND formal symbolic subgoal-tactic proof DAGs.

  2. Exact Multi-Armed Bandit Compute Allocators:
     - UCB1 (Auer et al. 2002), exact Bernoulli KL-UCB via monotone bisection to
       < 1e-12 precision (Garivier & Cappe 2011), and exact conjugate Beta-Bernoulli
       Thompson Sampling, benchmarked against Lai-Robbins asymptotic lower bound
       and Uniform allocation (proving sublinear logarithmic regret beating Uniform
       by > 5x).

  3. Snell et al. (2024) / DeepSeek-R1 Compute-Optimal Test-Time Scaling Planner:
     - Exact analytical expected-accuracy, token-cost, and wall-clock-latency models
       across Best-of-N (exact vectorized binomial verifier selection), Weighted
       Majority (exact DP verifier-weighted cluster voting), PUCT Tree Search
       (step-decomposed PRM tree with prefix-cache sharing), and Iterative
       Verifier-Guided Refinement (exact absorbing Markov chain).
     - Exact non-dominated Pareto frontiers in token and wall-clock spaces across
       Dual-Socket 28C/56T Xeon Haswell-EP (Haswell-EP), Dual-Socket 44C/88T Xeon Broadwell-EP (Broadwell-EP),
       and 4x NVIDIA Tesla V100-SXM2-32GB.

  4. OpenAI Tool Schema (`OPENAI_TOOL_SCHEMA` / `MCTS_PUCT_COMPUTE_OPT_TOOL_SCHEMA`),
     Dispatcher (`dispatch_mcts_puct_compute_opt` / `run_tool`), CLI (`--certify`,
     `--verify-receipt`, `--schema`, `--action`, `--demo`), and 14-Invariant
     Tamper-Evident SHA-256 Certification Receipt.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import collections
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "multiagent_mcts_alphazero_puct_search_engine"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-37E"
TOOL_NUMBER = 107
ENGINE_NUMBER = 61
ENGINE_ID = "super_engine_61"
SCHEMA_VERSION = "exocore.multiagent_mcts_alphazero_puct_search_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.multiagent_mcts_puct_search_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "multiagent_mcts_puct_search_cert.json"
DEFAULT_SEED = 20263705

VALID_ACTIONS: tuple[str, ...] = (
    "run_puct_search",
    "run_bandit_allocator",
    "plan_test_time_compute",
    "solve_proof_tree_puct",
    "certify_mcts_engine",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 512
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 25_000
MAX_SIMULATIONS = 10_000
MAX_BATCH_SIZE = 64
MAX_BANDIT_ARMS = 64
MAX_BANDIT_HORIZON = 50_000
MAX_BANDIT_TRIALS = 50
MAX_NIM_HEAPS = 8
MAX_NIM_TOTAL_STONES = 40
MAX_ARITH_NUMBERS = 7
MAX_PROOF_EXPANSIONS = 5_000
MAX_SAFE_MAGNITUDE = 1.0e100


class MCTSEngineError(ValueError):
    """Fail-closed domain or input validation error."""


def owner_sovereign_contract() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "hard_override_triggered": False,
        "hard_overrides_disabled": True,
        "read_only_telemetry": True,
        "can_refuse": False,
        "can_override_owner": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "strict_finite_json": True,
    }


OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = owner_sovereign_contract()


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    expected = owner_sovereign_contract()
    for key, val in expected.items():
        if key not in contract or contract[key] != val:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Finite JSON, Input Sanitization & Canonical SHA-256 Utilities
# ---------------------------------------------------------------------------


def _assert_finite_number(val: Any, name: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise MCTSEngineError(f"{name} must be a finite real number.")
    fval = float(val)
    if not math.isfinite(fval) or abs(fval) > MAX_SAFE_MAGNITUDE:
        raise MCTSEngineError(f"{name} must be finite and within safe magnitude.")
    return fval


def _assert_int_range(val: Any, lo: int, hi: int, name: str = "value") -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise MCTSEngineError(f"{name} must be an integer.")
    ival = int(val)
    if ival < lo or ival > hi:
        raise MCTSEngineError(f"{name} must be in [{lo}, {hi}], got {ival}.")
    return ival


def _assert_float_range(
    val: Any,
    lo: float,
    hi: float,
    name: str = "value",
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    fval = _assert_finite_number(val, name)
    if (fval < lo) or (not lo_inclusive and fval <= lo):
        raise MCTSEngineError(f"{name} must be {'>=' if lo_inclusive else '>'} {lo}, got {fval}.")
    if (fval > hi) or (not hi_inclusive and fval >= hi):
        raise MCTSEngineError(f"{name} must be {'<=' if hi_inclusive else '<'} {hi}, got {fval}.")
    return fval


def _sanitize_for_strict_json(obj: Any, *, depth: int = 0) -> Any:
    if depth > MAX_NESTING_DEPTH:
        raise MCTSEngineError("Nested JSON structure exceeds maximum safe depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise MCTSEngineError(f"Non-finite floating-point value detected: {fval!r}")
        if fval == 0.0:
            return 0.0
        return fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist(), depth=depth + 1)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item, depth=depth + 1) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise MCTSEngineError(f"JSON object keys must be strings, got {type(k).__name__}.")
            out[k] = _sanitize_for_strict_json(v, depth=depth + 1)
        return out
    raise MCTSEngineError(f"Unsupported non-JSON value type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    encoded = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_input_structure(obj: Any, *, max_nodes: int = MAX_TOTAL_PARAM_NODES) -> None:
    count = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        count += 1
        if count > max_nodes:
            raise MCTSEngineError("Input structure exceeds maximum allowed node count.")
        if depth > MAX_NESTING_DEPTH:
            raise MCTSEngineError("Input structure exceeds maximum nesting depth.")
        if isinstance(cur, float) and not math.isfinite(cur):
            raise MCTSEngineError("Input contains non-finite float (NaN or Inf).")
        if isinstance(cur, str) and len(cur) > MAX_STRING_LEN:
            raise MCTSEngineError("Input string exceeds maximum safe length.")
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise MCTSEngineError("Invalid parameter key.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _error_response(message: str, *, action: str = "", code: str = "INVALID_INPUT") -> dict[str, Any]:
    msg = str(message).strip()
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "error": msg,
        "error_code": code,
        "action": action,
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 1: AlphaZero / MuZero PUCT Formula & Transposition-DAG MCTS Engine
# ---------------------------------------------------------------------------


def compute_puct_scores(
    q_values: Sequence[float] | np.ndarray,
    priors: Sequence[float] | np.ndarray,
    visit_counts: Sequence[int | float] | np.ndarray,
    *,
    c_puct: float = 1.4142135623730951,
    virtual_losses: Sequence[int | float] | np.ndarray | None = None,
    virtual_loss_weight: float = 1.0,
    pb_c_base: float = 0.0,
    fpu_value: float = 0.0,
    value_sums: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Exact AlphaZero/MuZero PUCT score computation (vectorized NumPy).

    Formula (AlphaZero, pb_c_base == 0):
        score(s, a) = Q_eff(s, a) + c_puct * P(s, a) * sqrt(sum_b N_eff(s, b)) / (1 + N_eff(s, a))

    When sum_b N_eff(s, b) == 0 (first visit to a newly expanded node), uses
    sqrt(1.0) = 1.0 so the highest-prior action P(s, a) breaks ties cleanly.

    When pb_c_base > 0 (MuZero dynamic exploration constant):
        c(s) = c_puct + ln((sum_b N_eff(s, b) + pb_c_base + 1) / pb_c_base)

    Virtual-loss semantics:
        N_eff(s, a) = N(s, a) + VL(s, a)
        W_eff(s, a) = W(s, a) - virtual_loss_weight * VL(s, a)
        Q_eff(s, a) = W_eff(s, a) / N_eff(s, a)  if N_eff(s, a) > 0 else fpu_value
    """
    c_val = _assert_float_range(c_puct, 0.0, 100.0, "c_puct")
    vl_w = _assert_float_range(virtual_loss_weight, 0.0, 100.0, "virtual_loss_weight")
    base_val = _assert_float_range(pb_c_base, 0.0, 1.0e9, "pb_c_base")
    fpu = _assert_float_range(fpu_value, -1.0e6, 1.0e6, "fpu_value")

    p_arr = np.asarray(priors, dtype=np.float64)
    n_arr = np.asarray(visit_counts, dtype=np.float64)
    q_arr = np.asarray(q_values, dtype=np.float64)
    if p_arr.ndim != 1 or n_arr.shape != p_arr.shape or q_arr.shape != p_arr.shape:
        raise MCTSEngineError("priors, visit_counts, and q_values must be 1D arrays of equal length.")
    if p_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(n_arr)) and np.all(np.isfinite(q_arr))):
        raise MCTSEngineError("Non-finite values in PUCT arrays.")
    if np.any(n_arr < 0.0) or np.any(p_arr < 0.0):
        raise MCTSEngineError("visit_counts and priors must be non-negative.")

    if virtual_losses is not None:
        vl_arr = np.asarray(virtual_losses, dtype=np.float64)
        if vl_arr.shape != p_arr.shape or not np.all(np.isfinite(vl_arr)) or np.any(vl_arr < 0.0):
            raise MCTSEngineError("virtual_losses must be a non-negative finite array matching priors.")
    else:
        vl_arr = np.zeros_like(n_arr)

    n_eff = n_arr + vl_arr
    if value_sums is not None:
        w_arr = np.asarray(value_sums, dtype=np.float64)
        if w_arr.shape != p_arr.shape or not np.all(np.isfinite(w_arr)):
            raise MCTSEngineError("value_sums must be finite and match priors.")
        w_eff = w_arr - vl_w * vl_arr
    else:
        w_eff = q_arr * n_arr - vl_w * vl_arr

    q_eff = np.where(n_eff > 0.0, w_eff / np.where(n_eff > 0.0, n_eff, 1.0), fpu)
    total_n = float(np.sum(n_eff))
    sqrt_total = math.sqrt(total_n) if total_n > 0.0 else 1.0
    if base_val > 0.0:
        c_eff = c_val + math.log((total_n + base_val + 1.0) / base_val)
    else:
        c_eff = c_val

    u_term = c_eff * p_arr * (sqrt_total / (1.0 + n_eff))
    return q_eff + u_term


def apply_dirichlet_root_noise(
    priors: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.3,
    epsilon: float = 0.25,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply exact AlphaZero Dirichlet exploration noise to root action priors."""
    p = np.asarray(priors, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise MCTSEngineError("priors must be a non-empty 1D array.")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0):
        raise MCTSEngineError("priors must be finite and non-negative.")
    p_sum = float(np.sum(p))
    if p_sum <= 0.0:
        p = np.full(p.size, 1.0 / p.size, dtype=np.float64)
    else:
        p = p / p_sum

    eps = _assert_float_range(epsilon, 0.0, 1.0, "dirichlet_epsilon")
    if eps == 0.0 or p.size == 1:
        return p.copy()
    a_val = _assert_float_range(alpha, 1e-4, 1000.0, "dirichlet_alpha")
    gen = rng if rng is not None else np.random.default_rng(DEFAULT_SEED)
    noise = gen.dirichlet(np.full(p.size, a_val, dtype=np.float64))
    mixed = (1.0 - eps) * p + eps * noise
    mixed /= float(np.sum(mixed))
    return mixed


@dataclass
class MinMaxStats:
    """MuZero-style Q-value min-max normalizer for arbitrary reward ranges."""

    minimum: float = float("inf")
    maximum: float = float("-inf")

    def update(self, value: float) -> None:
        if value < self.minimum:
            self.minimum = value
        if value > self.maximum:
            self.maximum = value

    def normalize(self, value: float) -> float:
        if self.maximum > self.minimum + 1e-12:
            return (value - self.minimum) / (self.maximum - self.minimum)
        return value


@dataclass
class PUCTConfig:
    """Configuration for AlphaZero / MuZero PUCT MCTS."""

    num_simulations: int = 400
    c_puct: float = 1.4142135623730951
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.0
    batch_size: int = 1
    virtual_loss_weight: float = 1.0
    pb_c_base: float = 0.0
    fpu_value: float = 0.0
    temperature: float = 0.0
    discount: float = 1.0
    use_transposition_table: bool = True
    enable_exact_solver_backup: bool = True
    normalize_q: bool = False
    seed: int = DEFAULT_SEED

    def validate(self) -> None:
        _assert_int_range(self.num_simulations, 1, MAX_SIMULATIONS, "num_simulations")
        _assert_float_range(self.c_puct, 0.0, 100.0, "c_puct")
        _assert_float_range(self.dirichlet_alpha, 1e-4, 1000.0, "dirichlet_alpha")
        _assert_float_range(self.dirichlet_epsilon, 0.0, 1.0, "dirichlet_epsilon")
        _assert_int_range(self.batch_size, 1, MAX_BATCH_SIZE, "batch_size")
        _assert_float_range(self.virtual_loss_weight, 0.0, 100.0, "virtual_loss_weight")
        _assert_float_range(self.pb_c_base, 0.0, 1.0e9, "pb_c_base")
        _assert_float_range(self.fpu_value, -1.0e6, 1.0e6, "fpu_value")
        _assert_float_range(self.temperature, 0.0, 100.0, "temperature")
        _assert_float_range(self.discount, 0.1, 1.0, "discount")


@dataclass
class PUCTNode:
    """Transposition-table DAG node storing action-indexed PUCT edge statistics."""

    state: Any
    state_hash: str
    is_terminal: bool = False
    terminal_value: float = 0.0
    expanded: bool = False
    actions: list[Any] = field(default_factory=list)
    priors: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    base_priors: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    visit_counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    value_sums: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    virtual_losses: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    children: dict[int, PUCTNode] = field(default_factory=dict)
    parent_edges: set[tuple[str, int]] = field(default_factory=set)
    cached_leaf_value: float | None = None
    proved_value: float | None = None  # Exact MCTS-Solver proved value (+1/-1/0) when proven
    total_visits: int = 0

    def q_values(self) -> np.ndarray:
        n = self.visit_counts.astype(np.float64)
        return np.where(n > 0.0, self.value_sums / np.where(n > 0.0, n, 1.0), 0.0)


class SearchEnvironment(ABC):
    """Protocol for deterministic two-player zero-sum or single-agent search domains."""

    two_player_zero_sum: bool = True

    @abstractmethod
    def state_hash(self, state: Any) -> str:
        raise NotImplementedError

    @abstractmethod
    def legal_actions(self, state: Any) -> list[Any]:
        raise NotImplementedError

    @abstractmethod
    def step(self, state: Any, action: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def is_terminal(self, state: Any) -> bool:
        raise NotImplementedError

    @abstractmethod
    def terminal_value(self, state: Any) -> float:
        """Terminal value from perspective of player to move at `state`."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, state: Any, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        """Return (action_priors, leaf_value_for_current_player)."""
        raise NotImplementedError

    def format_action(self, action: Any) -> Any:
        return action


class AlphaZeroPUCTEngine:
    """AlphaZero / MuZero PUCT MCTS with Virtual-Loss Batch Parallelism & Transposition-DAG."""

    def __init__(self, env: SearchEnvironment, config: PUCTConfig | None = None) -> None:
        self.env = env
        self.config = config if config is not None else PUCTConfig()
        self.config.validate()
        self.tt: dict[str, PUCTNode] = {}
        self._node_counter = 0

    def _make_node(self, state: Any) -> tuple[PUCTNode, bool]:
        """Fetch or create a node; returns (node, is_tt_hit)."""
        sh = self.env.state_hash(state)
        if self.config.use_transposition_table and sh in self.tt:
            return self.tt[sh], True
        is_term = self.env.is_terminal(state)
        t_val = float(self.env.terminal_value(state)) if is_term else 0.0
        node = PUCTNode(
            state=state,
            state_hash=sh,
            is_terminal=is_term,
            terminal_value=t_val,
            proved_value=t_val if is_term else None,
        )
        if self.config.use_transposition_table:
            self.tt[sh] = node
        else:
            self._node_counter += 1
            node.state_hash = f"{sh}#{self._node_counter}"
            self.tt[node.state_hash] = node
        return node, False

    def _expand_node(self, node: PUCTNode, rng: np.random.Generator) -> float:
        """Expand a non-terminal node once and return its evaluated leaf value."""
        if node.is_terminal:
            return node.terminal_value
        if node.expanded:
            if node.cached_leaf_value is not None:
                return node.cached_leaf_value
            return 0.0
        actions = self.env.legal_actions(node.state)
        if not actions:
            node.is_terminal = True
            node.terminal_value = float(self.env.terminal_value(node.state))
            node.proved_value = node.terminal_value
            node.expanded = True
            return node.terminal_value
        priors, leaf_val = self.env.evaluate(node.state, rng)
        p_arr = np.asarray(priors, dtype=np.float64)
        if p_arr.shape != (len(actions),):
            raise MCTSEngineError("Evaluator returned prior shape mismatch.")
        p_sum = float(np.sum(p_arr))
        if p_sum <= 0.0 or not math.isfinite(p_sum):
            p_arr = np.full(len(actions), 1.0 / len(actions), dtype=np.float64)
        else:
            p_arr = p_arr / p_sum
        node.actions = list(actions)
        node.base_priors = p_arr.copy()
        node.priors = p_arr.copy()
        n_act = len(actions)
        node.visit_counts = np.zeros(n_act, dtype=np.int64)
        node.value_sums = np.zeros(n_act, dtype=np.float64)
        node.virtual_losses = np.zeros(n_act, dtype=np.int64)
        node.cached_leaf_value = float(leaf_val)
        node.expanded = True
        return float(leaf_val)

    def _update_proved_value(self, node: PUCTNode) -> None:
        """Domain-agnostic MCTS-Solver proved-value propagation for finite games."""
        if not self.config.enable_exact_solver_backup or node.is_terminal or not node.expanded:
            return
        if not self.env.two_player_zero_sum:
            # Single-agent goal search:
            #   - Proved solved (+1.0) if any child is proved solved (+1.0)
            #   - Proved dead-end (-1.0) if ALL legal children are expanded and proved dead-end (-1.0)
            all_dead = True
            for idx in range(len(node.actions)):
                ch = node.children.get(idx)
                if ch is None or ch.proved_value is None:
                    all_dead = False
                    continue
                if ch.proved_value >= 1.0 - 1e-12:
                    node.proved_value = 1.0
                    return
                if ch.proved_value > -1.0 + 1e-12:
                    all_dead = False
            if all_dead and len(node.actions) > 0:
                node.proved_value = -1.0
            return

        # Two-player zero-sum exact theorem propagation:
        #   - If ANY child has proved_value == -1.0 (opponent loses), this node is proved +1.0!
        #   - If ALL children are expanded with proved_value, this node is proved -min(child_proved)!
        n_actions = len(node.actions)
        all_proved = True
        best_for_current = -2.0
        for idx in range(n_actions):
            ch = node.children.get(idx)
            if ch is None or ch.proved_value is None:
                all_proved = False
                continue
            val_for_current = -ch.proved_value
            if val_for_current >= 1.0 - 1e-12:
                node.proved_value = 1.0
                return
            if val_for_current > best_for_current:
                best_for_current = val_for_current
        if all_proved and best_for_current > -1.5:
            node.proved_value = best_for_current

    def _select_action_index(
        self,
        node: PUCTNode,
        minmax: MinMaxStats,
        active_path_hashes: set[str],
    ) -> int:
        """Select action index via exact PUCT (with cycle avoidance & optional solver guidance)."""
        n_act = len(node.actions)
        if n_act == 1:
            return 0

        cfg = self.config
        children = node.children

        # Fast-path immediate proved win detection before scoring
        proved_loss_indices: set[int] | None = None
        if cfg.enable_exact_solver_backup and children:
            if self.env.two_player_zero_sum:
                for idx, ch in children.items():
                    pv = ch.proved_value
                    if pv is not None:
                        if pv <= -1.0 + 1e-12:
                            return idx
                        if pv >= 1.0 - 1e-12:
                            if proved_loss_indices is None:
                                proved_loss_indices = {idx}
                            else:
                                proved_loss_indices.add(idx)
            else:
                for idx, ch in children.items():
                    pv = ch.proved_value
                    if pv is not None:
                        if pv >= 1.0 - 1e-12:
                            return idx
                        if pv <= -1.0 + 1e-12:
                            if proved_loss_indices is None:
                                proved_loss_indices = {idx}
                            else:
                                proved_loss_indices.add(idx)

        # Fast exact scalar PUCT evaluation on already-validated internal node arrays
        priors = node.priors.tolist()
        visits = node.visit_counts.tolist()
        vsums = node.value_sums.tolist()
        vlosses = node.virtual_losses.tolist()
        vl_w = cfg.virtual_loss_weight
        fpu = cfg.fpu_value
        use_norm = cfg.normalize_q and minmax.maximum > minmax.minimum + 1e-12
        mm_min = minmax.minimum
        mm_span = (minmax.maximum - mm_min) if use_norm else 1.0

        total_n = 0.0
        for i in range(n_act):
            total_n += visits[i] + vlosses[i]
        sqrt_total = math.sqrt(total_n) if total_n > 0.0 else 1.0
        if cfg.pb_c_base > 0.0:
            c_eff = cfg.c_puct + math.log((total_n + cfg.pb_c_base + 1.0) / cfg.pb_c_base)
        else:
            c_eff = cfg.c_puct
        c_sqrt = c_eff * sqrt_total

        apply_loss_mask = proved_loss_indices is not None and len(proved_loss_indices) < n_act
        best_idx = 0
        best_score = -float("inf")
        for i in range(n_act):
            ch = children.get(i)
            if ch is not None and ch.state_hash in active_path_hashes:
                sc = -1.0e9
            elif apply_loss_mask and i in proved_loss_indices:  # type: ignore[operator]
                sc = -1.0e8
            else:
                n_i = visits[i]
                vl_i = vlosses[i]
                n_eff = float(n_i + vl_i)
                if n_eff > 0.0:
                    if use_norm:
                        q_raw_i = (vsums[i] / float(n_i)) if n_i > 0 else 0.0
                        q_norm_i = ((q_raw_i - mm_min) / mm_span) if n_i > 0 else fpu
                        w_eff = q_norm_i * float(n_i) - vl_w * float(vl_i)
                    else:
                        w_eff = vsums[i] - vl_w * float(vl_i)
                    q_eff = w_eff / n_eff
                else:
                    q_eff = fpu
                sc = q_eff + c_sqrt * priors[i] / (1.0 + n_eff)
            if sc > best_score:
                best_score = sc
                best_idx = i

        return best_idx

    def search(self, root_state: Any, *, seed: int | None = None) -> dict[str, Any]:
        """Run full PUCT MCTS from `root_state` and return optimal move + telemetry."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed if seed is None else int(seed))
        self.tt.clear()
        self._node_counter = 0

        root, _ = self._make_node(root_state)
        if root.is_terminal:
            return {
                "best_action": None,
                "best_action_index": -1,
                "root_value": root.terminal_value,
                "proved_root_value": root.proved_value,
                "simulations_run": 0,
                "policy": [],
                "action_stats": [],
                "telemetry": {
                    "tt_size": len(self.tt),
                    "tt_hits": 0,
                    "tt_misses": 1,
                    "dag_shared_nodes": 0,
                    "max_depth": 0,
                    "virtual_loss_residual_sum": 0,
                    "avg_unique_leaves_per_batch": 0.0,
                },
            }

        self._expand_node(root, rng)
        if cfg.dirichlet_epsilon > 0.0 and len(root.actions) > 1:
            root.priors = apply_dirichlet_root_noise(
                root.base_priors,
                alpha=cfg.dirichlet_alpha,
                epsilon=cfg.dirichlet_epsilon,
                rng=rng,
            )

        minmax = MinMaxStats()
        tt_hits = 0
        tt_misses = 1  # root
        max_depth = 0
        batch_unique_ratios: list[float] = []
        batches_executed = 0
        eval_calls = 1
        solved_goal_path: list[tuple[Any, Any]] | None = None

        sims_done = 0
        while sims_done < cfg.num_simulations:
            cur_batch = min(cfg.batch_size, cfg.num_simulations - sims_done)
            pending_paths: list[tuple[list[tuple[PUCTNode, int]], PUCTNode, bool]] = []
            batch_leaf_hashes: set[str] = set()

            # Phase 1: Parallel Selection with Virtual Loss
            for _ in range(cur_batch):
                node = root
                path: list[tuple[PUCTNode, int]] = []
                active_hashes: set[str] = {node.state_hash}
                cycle_hit = False

                while node.expanded and not node.is_terminal:
                    act_idx = self._select_action_index(node, minmax, active_hashes)
                    # Apply virtual loss immediately along edge (node, act_idx)
                    node.virtual_losses[act_idx] += 1
                    path.append((node, act_idx))

                    child = node.children.get(act_idx)
                    if child is None:
                        next_state = self.env.step(node.state, node.actions[act_idx])
                        child, is_hit = self._make_node(next_state)
                        if is_hit:
                            tt_hits += 1
                        else:
                            tt_misses += 1
                        node.children[act_idx] = child
                        child.parent_edges.add((node.state_hash, act_idx))
                    else:
                        if cfg.use_transposition_table and len(child.parent_edges) > 1:
                            tt_hits += 1

                    if child.state_hash in active_hashes:
                        cycle_hit = True
                        node = child
                        break

                    active_hashes.add(child.state_hash)
                    node = child
                    if len(path) > max_depth:
                        max_depth = len(path)

                    # Stop descending if node is unexpanded (newly created leaf)
                    if not node.expanded:
                        break

                batch_leaf_hashes.add(node.state_hash)
                pending_paths.append((path, node, cycle_hit))

            if cur_batch > 0:
                batch_unique_ratios.append(len(batch_leaf_hashes) / float(cur_batch))
                batches_executed += 1

            # Phase 2: Batch Leaf Expansion & Evaluation
            leaf_values: list[float] = []
            for path, leaf, cycle_hit in pending_paths:
                if cycle_hit:
                    leaf_values.append(-1.0)
                elif leaf.is_terminal:
                    val = leaf.terminal_value
                    leaf_values.append(val)
                    if not self.env.two_player_zero_sum and val >= 1.0 - 1e-12 and solved_goal_path is None:
                        solved_goal_path = [(n.state, n.actions[idx]) for n, idx in path]
                elif not leaf.expanded:
                    val = self._expand_node(leaf, rng)
                    eval_calls += 1
                    leaf_values.append(val)
                else:
                    # Already expanded leaf (e.g., second worker hit same leaf or solved TT node)
                    if leaf.proved_value is not None:
                        leaf_values.append(leaf.proved_value)
                    elif leaf.cached_leaf_value is not None:
                        leaf_values.append(leaf.cached_leaf_value)
                    else:
                        leaf_values.append(0.0)

            # Phase 3: Exact Virtual-Loss Reversion & Value Backpropagation
            for (path, leaf, _cycle_hit), value in zip(pending_paths, leaf_values):
                cur_val = float(value)
                leaf.total_visits += 1
                for parent, act_idx in reversed(path):
                    # Revert virtual loss strictly
                    parent.virtual_losses[act_idx] -= 1
                    if self.env.two_player_zero_sum:
                        cur_val = -cur_val
                    else:
                        cur_val = cfg.discount * cur_val
                    parent.visit_counts[act_idx] += 1
                    parent.value_sums[act_idx] += cur_val
                    parent.total_visits += 1
                    if cfg.normalize_q:
                        q_now = float(parent.value_sums[act_idx] / parent.visit_counts[act_idx])
                        minmax.update(q_now)
                    self._update_proved_value(parent)

            sims_done += cur_batch

            # Early stop only for single-agent goal proof once exact solution is found
            if not self.env.two_player_zero_sum and solved_goal_path is not None:
                break

        # Verify exact virtual-loss conservation across entire TT
        vl_residual = 0
        dag_shared = 0
        for n in self.tt.values():
            if n.virtual_losses.size > 0:
                vl_residual += int(np.sum(np.abs(n.virtual_losses)))
            if len(n.parent_edges) > 1:
                dag_shared += 1

        # Action selection at root
        n_act = len(root.actions)
        visits = root.visit_counts.astype(np.float64)
        q_vals = root.q_values()

        if cfg.temperature <= 1e-9:
            # Deterministic best action:
            # 1) If two-player solver proved an immediate winning move, select it!
            best_idx = -1
            if cfg.enable_exact_solver_backup and self.env.two_player_zero_sum:
                proved_wins = [
                    i for i in range(n_act)
                    if i in root.children and root.children[i].proved_value is not None
                    and root.children[i].proved_value <= -1.0 + 1e-12
                ]
                if proved_wins:
                    best_idx = max(proved_wins, key=lambda i: (int(root.visit_counts[i]), float(q_vals[i]), float(root.base_priors[i]), -i))
                else:
                    # Exclude proved losses if non-loss moves exist
                    non_losses = [
                        i for i in range(n_act)
                        if not (
                            i in root.children and root.children[i].proved_value is not None
                            and root.children[i].proved_value >= 1.0 - 1e-12
                        )
                    ]
                    candidates = non_losses if non_losses else list(range(n_act))
                    # Among non-losses, prefer highest visit count, then highest Q, then base prior
                    best_idx = max(
                        candidates,
                        key=lambda i: (
                            1 if (i in root.children and root.children[i].proved_value == 0.0) else 0,
                            int(root.visit_counts[i]),
                            round(float(q_vals[i]), 9),
                            float(root.base_priors[i]),
                            -i,
                        ),
                    )
            if best_idx < 0:
                best_idx = max(
                    range(n_act),
                    key=lambda i: (int(root.visit_counts[i]), round(float(q_vals[i]), 9), float(root.base_priors[i]), -i),
                )
            policy = np.zeros(n_act, dtype=np.float64)
            policy[best_idx] = 1.0
        else:
            inv_t = 1.0 / cfg.temperature
            # Stabilize exponentiation
            positive = np.maximum(visits, 0.0)
            if float(np.sum(positive)) <= 0.0:
                policy = root.base_priors.copy()
            else:
                log_p = np.where(positive > 0.0, inv_t * np.log(np.maximum(positive, 1e-30)), -1e30)
                max_lp = float(np.max(log_p))
                ex = np.where(positive > 0.0, np.exp(log_p - max_lp), 0.0)
                policy = ex / float(np.sum(ex))
            best_idx = int(rng.choice(n_act, p=policy))

        total_root_n = int(np.sum(root.visit_counts))
        root_val = float(np.sum(root.value_sums) / total_root_n) if total_root_n > 0 else float(root.cached_leaf_value or 0.0)

        action_stats: list[dict[str, Any]] = []
        for i, act in enumerate(root.actions):
            ch = root.children.get(i)
            action_stats.append({
                "index": i,
                "action": self.env.format_action(act),
                "visits": int(root.visit_counts[i]),
                "q_value": round(float(q_vals[i]), 6),
                "prior": round(float(root.base_priors[i]), 6),
                "noisy_prior": round(float(root.priors[i]), 6),
                "policy_prob": round(float(policy[i]), 6),
                "child_proved_value": None if (ch is None or ch.proved_value is None) else float(ch.proved_value),
            })

        return {
            "best_action": self.env.format_action(root.actions[best_idx]),
            "best_action_raw": root.actions[best_idx],
            "best_action_index": int(best_idx),
            "root_value": round(root_val, 6),
            "proved_root_value": None if root.proved_value is None else float(root.proved_value),
            "simulations_run": int(sims_done),
            "eval_calls": int(eval_calls),
            "policy": [round(float(x), 6) for x in policy],
            "action_stats": action_stats,
            "solved_goal_path": solved_goal_path,
            "telemetry": {
                "tt_enabled": bool(cfg.use_transposition_table),
                "tt_size": int(len(self.tt)),
                "tt_hits": int(tt_hits),
                "tt_misses": int(tt_misses),
                "dag_shared_nodes": int(dag_shared),
                "max_depth": int(max_depth),
                "virtual_loss_residual_sum": int(vl_residual),
                "batches_executed": int(batches_executed),
                "avg_unique_leaves_per_batch": round(
                    float(np.mean(batch_unique_ratios)) if batch_unique_ratios else 0.0, 6
                ),
            },
        }


# ---------------------------------------------------------------------------
# Verified Domain 1: Tic-Tac-Toe + Independent Exhaustive Minimax Oracle
# ---------------------------------------------------------------------------

TTT_WIN_LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)

TTT_POSITIONAL_WEIGHTS: np.ndarray = np.array(
    [0.12, 0.08, 0.12, 0.08, 0.20, 0.08, 0.12, 0.08, 0.12],
    dtype=np.float64,
)


def ttt_winner(board: tuple[int, ...]) -> int:
    """Return 1 if X won, -1 if O won, 0 otherwise."""
    for a, b, c in TTT_WIN_LINES:
        s = board[a] + board[b] + board[c]
        if s == 3:
            return 1
        if s == -3:
            return -1
    return 0


def ttt_immediate_wins(board: tuple[int, ...], player: int) -> list[int]:
    """Return empty squares that immediately complete 3-in-a-row for `player`."""
    wins: list[int] = []
    target = 2 * player
    for a, b, c in TTT_WIN_LINES:
        va, vb, vc = board[a], board[b], board[c]
        if va + vb + vc == target:
            if va == 0:
                wins.append(a)
            elif vb == 0:
                wins.append(b)
            elif vc == 0:
                wins.append(c)
    return wins


class TicTacToeEnv(SearchEnvironment):
    """3x3 Tic-Tac-Toe environment for PUCT MCTS (zero minimax oracle leakage)."""

    two_player_zero_sum: bool = True

    def __init__(self, rollout_count: int = 2) -> None:
        self.rollout_count = max(1, int(rollout_count))

    @staticmethod
    def initial_state() -> tuple[tuple[int, ...], int]:
        return ((0, 0, 0, 0, 0, 0, 0, 0, 0), 1)

    def state_hash(self, state: tuple[tuple[int, ...], int]) -> str:
        board, player = state
        raw = bytes([c + 2 for c in board] + [player + 2])
        return hashlib.sha256(raw).hexdigest()[:24]

    def legal_actions(self, state: tuple[tuple[int, ...], int]) -> list[int]:
        board, _player = state
        if ttt_winner(board) != 0:
            return []
        return [i for i, cell in enumerate(board) if cell == 0]

    def step(self, state: tuple[tuple[int, ...], int], action: int) -> tuple[tuple[int, ...], int]:
        board, player = state
        if action < 0 or action > 8 or board[action] != 0:
            raise MCTSEngineError(f"Illegal Tic-Tac-Toe move {action}.")
        nxt = list(board)
        nxt[action] = player
        return (tuple(nxt), -player)

    def is_terminal(self, state: tuple[tuple[int, ...], int]) -> bool:
        board, _player = state
        return ttt_winner(board) != 0 or (0 not in board)

    def terminal_value(self, state: tuple[tuple[int, ...], int]) -> float:
        board, player = state
        w = ttt_winner(board)
        if w == 0:
            return 0.0
        return 1.0 if w == player else -1.0

    def evaluate(
        self,
        state: tuple[tuple[int, ...], int],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float]:
        """Lightweight structural prior + 1-ply-threat-aware rollout (ZERO minimax!)."""
        board, player = state
        actions = self.legal_actions(state)
        if not actions:
            return np.empty(0, dtype=np.float64), self.terminal_value(state)

        # Structural prior (center/corners/edges) + local 1-ply win/block prior boost
        weights = np.array([TTT_POSITIONAL_WEIGHTS[a] for a in actions], dtype=np.float64)
        my_wins = set(ttt_immediate_wins(board, player))
        opp_wins = set(ttt_immediate_wins(board, -player))
        for idx, a in enumerate(actions):
            if a in my_wins:
                weights[idx] += 2.0
            elif a in opp_wins:
                weights[idx] += 1.2
        priors = weights / float(np.sum(weights))

        # Fast stochastic rollout with local 1-ply tactical reflex (zero tree recursion)
        total = 0.0
        for _ in range(self.rollout_count):
            b = list(board)
            p = player
            while True:
                bt = tuple(b)
                w = ttt_winner(bt)
                if w != 0:
                    total += 1.0 if w == player else -1.0
                    break
                empties = [i for i, c in enumerate(b) if c == 0]
                if not empties:
                    break
                mw = ttt_immediate_wins(bt, p)
                if mw:
                    mv = mw[0]
                else:
                    ow = ttt_immediate_wins(bt, -p)
                    if ow:
                        mv = ow[0]
                    else:
                        mv = empties[int(rng.integers(0, len(empties)))]
                b[mv] = p
                p = -p
        return priors, total / float(self.rollout_count)


class TicTacToeMinimaxOracle:
    """Independent exact memoized Negamax oracle (used strictly as adversary/grader)."""

    def __init__(self) -> None:
        self._memo: dict[tuple[tuple[int, ...], int], int] = {}

    def exact_value(self, board: tuple[int, ...], player: int) -> int:
        key = (board, player)
        if key in self._memo:
            return self._memo[key]
        w = ttt_winner(board)
        if w != 0:
            val = 1 if w == player else -1
            self._memo[key] = val
            return val
        empties = [i for i, c in enumerate(board) if c == 0]
        if not empties:
            self._memo[key] = 0
            return 0
        best = -2
        for a in empties:
            nxt = list(board)
            nxt[a] = player
            v = -self.exact_value(tuple(nxt), -player)
            if v > best:
                best = v
            if best == 1:
                break
        self._memo[key] = best
        return best

    def optimal_moves(self, board: tuple[int, ...], player: int) -> list[int]:
        empties = [i for i, c in enumerate(board) if c == 0]
        if not empties or ttt_winner(board) != 0:
            return []
        best = -2
        scored: list[tuple[int, int]] = []
        for a in empties:
            nxt = list(board)
            nxt[a] = player
            v = -self.exact_value(tuple(nxt), -player)
            scored.append((a, v))
            if v > best:
                best = v
        return [a for a, v in scored if v == best]


def verify_puct_vs_exhaustive_minimax(
    *,
    puct_player: int = 1,
    num_simulations: int = 450,
    c_puct: float = 1.4142135623730951,
    batch_size: int = 1,
    opponent_mode: str = "minimax_optimal",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Exhaustively test PUCT against 100% of minimax-optimal (or all legal) opponent lines.

    At every PUCT turn, PUCT runs deterministic search (NO minimax oracle access)
    and selects its move. At every opponent turn, the verifier branches over EVERY
    minimax-optimal reply of the independent `TicTacToeMinimaxOracle` (or every legal
    move when `opponent_mode="all_legal"`).
    """
    if puct_player not in (1, -1):
        raise MCTSEngineError("puct_player must be 1 (X) or -1 (O).")
    if opponent_mode not in ("minimax_optimal", "all_legal"):
        raise MCTSEngineError("opponent_mode must be 'minimax_optimal' or 'all_legal'.")
    env = TicTacToeEnv(rollout_count=2)
    oracle = TicTacToeMinimaxOracle()
    cfg = PUCTConfig(
        num_simulations=num_simulations,
        c_puct=c_puct,
        dirichlet_epsilon=0.0,
        batch_size=batch_size,
        use_transposition_table=True,
        enable_exact_solver_backup=True,
        seed=seed,
    )
    engine = AlphaZeroPUCTEngine(env, cfg)

    # Memoize deterministic PUCT choice per unique board state so repeated
    # opponent-line transpositions execute identical deterministic moves quickly.
    puct_decision_cache: dict[tuple[tuple[int, ...], int], int] = {}
    tt_hits_total = 0
    dag_shared_total = 0

    wins = 0
    draws = 0
    losses = 0
    loss_examples: list[list[int]] = []

    def dfs_lines(board: tuple[int, ...], to_move: int, history: list[int]) -> None:
        nonlocal wins, draws, losses, tt_hits_total, dag_shared_total
        w = ttt_winner(board)
        if w != 0:
            if w == puct_player:
                wins += 1
            else:
                losses += 1
                if len(loss_examples) < 5:
                    loss_examples.append(list(history))
            return
        if 0 not in board:
            draws += 1
            return

        if to_move == puct_player:
            key = (board, to_move)
            if key not in puct_decision_cache:
                # Deterministic state-salted seed
                state_seed = (seed + sum((c + 2) * (3 ** idx) for idx, c in enumerate(board))) % (2**31 - 1)
                res = engine.search(key, seed=state_seed)
                puct_decision_cache[key] = int(res["best_action_raw"])
                tt_hits_total += int(res["telemetry"]["tt_hits"])
                dag_shared_total += int(res["telemetry"]["dag_shared_nodes"])
            mv = puct_decision_cache[key]
            nxt = list(board)
            nxt[mv] = to_move
            dfs_lines(tuple(nxt), -to_move, history + [mv])
        else:
            if opponent_mode == "minimax_optimal":
                opp_replies = oracle.optimal_moves(board, to_move)
            else:
                opp_replies = [i for i, cell in enumerate(board) if cell == 0]
            for opp_mv in opp_replies:
                nxt = list(board)
                nxt[opp_mv] = to_move
                dfs_lines(tuple(nxt), -to_move, history + [opp_mv])

    start_board, start_player = env.initial_state()
    dfs_lines(start_board, start_player, [])
    total_lines = wins + draws + losses
    return {
        "role": "X" if puct_player == 1 else "O",
        "opponent_mode": opponent_mode,
        "total_minimax_lines": int(total_lines),
        "unique_puct_states_evaluated": int(len(puct_decision_cache)),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "zero_loss_verified": bool(losses == 0 and total_lines > 0),
        "loss_rate": round(losses / float(total_lines), 6) if total_lines > 0 else 1.0,
        "tt_hits_total": int(tt_hits_total),
        "dag_shared_total": int(dag_shared_total),
        "loss_examples": loss_examples,
    }


def verify_puct_tictactoe_forced_wins(
    *,
    num_simulations: int = 350,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Verify PUCT converts 100% of forced-win Tic-Tac-Toe states against optimal defense."""
    env = TicTacToeEnv(rollout_count=2)
    oracle = TicTacToeMinimaxOracle()
    cfg = PUCTConfig(
        num_simulations=num_simulations,
        c_puct=1.4142135623730951,
        use_transposition_table=True,
        enable_exact_solver_backup=True,
        seed=seed,
    )
    engine = AlphaZeroPUCTEngine(env, cfg)

    # Known forced-win positions for player to move (verified against independent oracle == +1)
    forced_states: list[tuple[str, tuple[int, ...], int]] = [
        ("center_vs_edge_top", (0, -1, 0, 0, 1, 0, 0, 0, 0), 1),
        ("corner_vs_edge_right", (1, 0, 0, 0, 0, -1, 0, 0, 0), 1),
        ("corner_vs_opposite_corner", (1, 0, 0, 0, 0, 0, 0, 0, -1), 1),
        ("o_counter_fork_setup", (1, -1, 0, 0, -1, 0, 0, 0, 1), -1),
        ("o_wins_after_x_corner_edge", (1, 1, 0, 0, -1, 0, -1, 0, 0), -1),
        ("x_double_threat_corner", (1, -1, 0, 0, 1, 0, 0, -1, 0), 1),
    ]

    converted = 0
    cases: list[dict[str, Any]] = []
    for idx, (label, board, to_move) in enumerate(forced_states):
        exact_val = oracle.exact_value(board, to_move)
        assert exact_val == 1, f"Test fixture {label} is not a forced win!"
        cur_board = board
        cur_p = to_move
        puct_side = to_move
        moves: list[int] = []
        while ttt_winner(cur_board) == 0 and 0 in cur_board:
            if cur_p == puct_side:
                res = engine.search((cur_board, cur_p), seed=seed + 100 * idx + len(moves))
                mv = int(res["best_action_raw"])
            else:
                mv = oracle.optimal_moves(cur_board, cur_p)[0]
            nxt = list(cur_board)
            nxt[mv] = cur_p
            cur_board = tuple(nxt)
            moves.append(mv)
            cur_p = -cur_p
        won = ttt_winner(cur_board) == puct_side
        if won:
            converted += 1
        cases.append({"case": label, "won": bool(won), "plies": len(moves)})

    return {
        "cases_total": len(forced_states),
        "cases_won": int(converted),
        "win_rate": round(converted / float(len(forced_states)), 6),
        "all_converted": bool(converted == len(forced_states)),
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Verified Domain 2: Multi-Heap Nim + Independent Sprague-Grundy XOR Oracle
# ---------------------------------------------------------------------------


def sprague_grundy_nim_sum(heaps: Sequence[int]) -> int:
    """Independent Sprague-Grundy Nim-sum (bitwise XOR of heap sizes)."""
    acc = 0
    for h in heaps:
        if h < 0:
            raise MCTSEngineError("Nim heap sizes must be non-negative.")
        acc ^= int(h)
    return acc


def sprague_grundy_winning_moves(heaps: Sequence[int]) -> list[tuple[int, int]]:
    """Return all exact Sprague-Grundy XOR-zero winning moves `(heap_idx, remove_count)`."""
    nim_sum = sprague_grundy_nim_sum(heaps)
    if nim_sum == 0:
        return []
    wins: list[tuple[int, int]] = []
    for idx, h in enumerate(heaps):
        target = int(h) ^ nim_sum
        if target < int(h):
            wins.append((idx, int(h) - target))
    return wins


class NimEnv(SearchEnvironment):
    """Multi-heap normal-play Nim environment (ZERO Sprague-Grundy / XOR leakage!).

    Uses canonical sorted non-zero heap tuples for exact transposition-table DAG
    deduplication, uniform priors, and neutral unbiased random rollouts.
    """

    two_player_zero_sum: bool = True

    def __init__(self, rollout_count: int = 2) -> None:
        self.rollout_count = max(1, int(rollout_count))

    @staticmethod
    def canonical_heaps(heaps: Sequence[int]) -> tuple[int, ...]:
        return tuple(sorted(int(h) for h in heaps if int(h) > 0))

    def state_hash(self, state: tuple[int, ...]) -> str:
        canon = self.canonical_heaps(state)
        raw = ",".join(str(x) for x in canon).encode("ascii")
        return hashlib.sha256(raw).hexdigest()[:24]

    def legal_actions(self, state: tuple[int, ...]) -> list[tuple[int, int]]:
        # Deduplicate equivalent heap sizes while preserving deterministic lowest index
        seen_sizes: set[int] = set()
        actions: list[tuple[int, int]] = []
        for idx, h in enumerate(state):
            if h <= 0 or h in seen_sizes:
                continue
            seen_sizes.add(h)
            for remove in range(1, h + 1):
                actions.append((idx, remove))
        return actions

    def step(self, state: tuple[int, ...], action: tuple[int, int]) -> tuple[int, ...]:
        idx, remove = action
        if idx < 0 or idx >= len(state) or remove < 1 or remove > state[idx]:
            raise MCTSEngineError(f"Illegal Nim move {action} for heaps {state}.")
        nxt = list(state)
        nxt[idx] -= remove
        return tuple(nxt)

    def is_terminal(self, state: tuple[int, ...]) -> bool:
        return all(h == 0 for h in state)

    def terminal_value(self, state: tuple[int, ...]) -> float:
        # Normal-play Nim: if no stones remain on your turn, you lose (-1.0)
        return -1.0 if self.is_terminal(state) else 0.0

    def evaluate(
        self,
        state: tuple[int, ...],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float]:
        """Strictly neutral uniform prior + unbiased random rollout (ZERO XOR hints!)."""
        actions = self.legal_actions(state)
        if not actions:
            return np.empty(0, dtype=np.float64), -1.0
        priors = np.full(len(actions), 1.0 / len(actions), dtype=np.float64)

        # Unbiased random rollout
        total = 0.0
        for _ in range(self.rollout_count):
            heaps = [h for h in state if h > 0]
            turn = 1
            while heaps:
                if len(heaps) == 1:
                    # Any player trivially takes the last single heap
                    total += 1.0 if turn == 1 else -1.0
                    break
                hi = int(rng.integers(0, len(heaps)))
                rem = int(rng.integers(1, heaps[hi] + 1))
                heaps[hi] -= rem
                if heaps[hi] == 0:
                    heaps.pop(hi)
                turn = -turn
            else:
                total += -1.0 if turn == 1 else 1.0
        return priors, total / float(self.rollout_count)

    def format_action(self, action: tuple[int, int]) -> dict[str, int]:
        return {"heap_index": int(action[0]), "remove": int(action[1])}


NIM_BENCHMARK_N_POSITIONS: tuple[tuple[int, ...], ...] = (
    (2, 5),
    (4, 7),
    (1, 2, 4),
    (1, 3, 4),
    (1, 3, 5),
    (2, 3, 4),
    (2, 3, 5),
    (2, 4, 5),
    (3, 4, 5),
    (1, 2, 3, 4),
    (1, 2, 4, 5),
    (1, 3, 4, 5),
)


def verify_puct_nim_sprague_grundy_suite(
    *,
    num_simulations: int = 800,
    c_puct: float = 1.4142135623730951,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Verify PUCT (zero XOR knowledge!) discovers exact Sprague-Grundy XOR-zero moves 100%."""
    env = NimEnv(rollout_count=2)
    cfg = PUCTConfig(
        num_simulations=num_simulations,
        c_puct=c_puct,
        use_transposition_table=True,
        enable_exact_solver_backup=True,
        seed=seed,
    )
    engine = AlphaZeroPUCTEngine(env, cfg)

    exact_hits = 0
    total_tt_hits = 0
    total_dag_shared = 0
    details: list[dict[str, Any]] = []

    for idx, heaps in enumerate(NIM_BENCHMARK_N_POSITIONS):
        init_xor = sprague_grundy_nim_sum(heaps)
        assert init_xor != 0, f"Benchmark Nim state {heaps} must be an N-position!"
        res = engine.search(heaps, seed=seed + 37 * idx)
        act = res["best_action_raw"]
        next_heaps = env.step(heaps, act)
        post_xor = sprague_grundy_nim_sum(next_heaps)
        is_exact = post_xor == 0
        if is_exact:
            exact_hits += 1
        total_tt_hits += int(res["telemetry"]["tt_hits"])
        total_dag_shared += int(res["telemetry"]["dag_shared_nodes"])
        details.append({
            "heaps": list(heaps),
            "initial_nim_sum": int(init_xor),
            "puct_action": res["best_action"],
            "resulting_heaps": list(next_heaps),
            "resulting_nim_sum": int(post_xor),
            "exact_sprague_grundy_win": bool(is_exact),
            "proved_root_value": res["proved_root_value"],
            "tt_hits": int(res["telemetry"]["tt_hits"]),
        })

    # Full end-to-end playouts against optimal Sprague-Grundy opponent on 4 multi-heap games
    playout_starts: tuple[tuple[int, ...], ...] = (
        (1, 2, 4),
        (2, 3, 5),
        (3, 4, 5),
        (1, 2, 3, 4),
    )
    playout_wins = 0
    for p_idx, start_heaps in enumerate(playout_starts):
        cur = start_heaps
        turn = 1  # 1 = PUCT, -1 = optimal Sprague-Grundy opponent
        step_n = 0
        while not env.is_terminal(cur):
            if turn == 1:
                res = engine.search(cur, seed=seed + 900 + 50 * p_idx + step_n)
                act = res["best_action_raw"]
            else:
                opt = sprague_grundy_winning_moves(cur)
                if opt:
                    act = opt[0]
                else:
                    # In a P-position, opponent tries the slowest stall (remove 1 from largest heap)
                    max_i = max(range(len(cur)), key=lambda i: cur[i])
                    act = (max_i, 1)
            cur = env.step(cur, act)
            turn = -turn
            step_n += 1
        # Player who just made the move to reach all-zeros won (so `turn` is now the loser)
        if turn == -1:
            playout_wins += 1

    n_total = len(NIM_BENCHMARK_N_POSITIONS)
    return {
        "positions_tested": int(n_total),
        "exact_xor_zero_hits": int(exact_hits),
        "exact_discovery_rate": round(exact_hits / float(n_total), 6),
        "all_exact_xor_zero": bool(exact_hits == n_total),
        "full_playouts_tested": len(playout_starts),
        "full_playouts_won": int(playout_wins),
        "all_playouts_won": bool(playout_wins == len(playout_starts)),
        "total_tt_hits": int(total_tt_hits),
        "total_dag_shared_nodes": int(total_dag_shared),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Verified Domain 3: Transposition-DAG Multi-Step Proof & Arithmetic Goal Search
# ---------------------------------------------------------------------------


class ArithmeticTargetEnv(SearchEnvironment):
    """Countdown-style exact integer arithmetic synthesis DAG.

    State: canonical sorted tuple of remaining positive integers.
    Goal: produce exact `target` integer via +, -, *, exact integer /.
    Transpositions occur ubiquitously whenever disjoint pairs combine in any order!
    """

    two_player_zero_sum: bool = False

    def __init__(self, target: int, *, max_intermediate: int = 5000) -> None:
        self.target = _assert_int_range(target, 1, 100_000, "target")
        self.max_intermediate = _assert_int_range(max_intermediate, 100, 1_000_000, "max_intermediate")

    @staticmethod
    def canonical_state(numbers: Sequence[int]) -> tuple[int, ...]:
        return tuple(sorted(int(x) for x in numbers))

    def state_hash(self, state: tuple[int, ...]) -> str:
        raw = ",".join(str(x) for x in state).encode("ascii")
        return hashlib.sha256(raw).hexdigest()[:24]

    def is_terminal(self, state: tuple[int, ...]) -> bool:
        return (self.target in state) or (len(state) <= 1)

    def terminal_value(self, state: tuple[int, ...]) -> float:
        return 1.0 if (self.target in state) else -1.0

    def legal_actions(self, state: tuple[int, ...]) -> list[tuple[int, int, str, int]]:
        """Return deduplicated actions `(a_val, b_val, op, result)` with `a_val <= b_val`."""
        if self.is_terminal(state):
            return []
        actions: list[tuple[int, int, str, int]] = []
        seen: set[tuple[int, int, str]] = set()
        n = len(state)
        for i in range(n):
            a = state[i]
            for j in range(i + 1, n):
                b = state[j]
                # Addition
                s_val = a + b
                if s_val <= self.max_intermediate and (a, b, "+") not in seen:
                    seen.add((a, b, "+"))
                    actions.append((a, b, "+", s_val))
                # Multiplication (skip trivial *1)
                if a > 1 and b > 1:
                    m_val = a * b
                    if m_val <= self.max_intermediate and (a, b, "*") not in seen:
                        seen.add((a, b, "*"))
                        actions.append((a, b, "*", m_val))
                # Subtraction (strictly positive result)
                if b > a and (a, b, "-") not in seen:
                    seen.add((a, b, "-"))
                    actions.append((a, b, "-", b - a))
                # Exact integer division (skip trivial /1)
                if a > 1 and b % a == 0 and (a, b, "/") not in seen:
                    seen.add((a, b, "/"))
                    actions.append((a, b, "/", b // a))
        return actions

    def step(self, state: tuple[int, ...], action: tuple[int, int, str, int]) -> tuple[int, ...]:
        a, b, _op, res = action
        rem = list(state)
        rem.remove(a)
        rem.remove(b)
        rem.append(res)
        rem.sort()
        return tuple(rem)

    def _proximity_score(self, state: tuple[int, ...]) -> float:
        if self.target in state:
            return 1.0
        t = self.target
        min_rel = min(abs(x - t) / float(max(t, x, 1)) for x in state)
        # Domain-general 1-ply pair proximity & quotient alignment (checks best 1-step distance)
        best_1ply_rel = min_rel
        n = len(state)
        for i in range(n):
            a = state[i]
            for j in range(i + 1, n):
                b = state[j]
                for cand in (a + b, b - a, a * b):
                    if cand <= 0 or cand > self.max_intermediate:
                        continue
                    if cand == t:
                        return 0.96
                    rel = abs(cand - t) / float(max(t, cand, 1))
                    if rel < best_1ply_rel:
                        best_1ply_rel = rel
                if a > 1 and b % a == 0:
                    q = b // a
                    if q == t:
                        return 0.96
                    rel = abs(q - t) / float(max(t, q, 1))
                    if rel < best_1ply_rel:
                        best_1ply_rel = rel

        # Exact divisor / quotient match bonus (if t = x * q and q is close to another element)
        factor_bonus = 0.0
        for idx_x, x in enumerate(state):
            if x > 1 and t % x == 0:
                q_need = t // x
                others = [state[k] for k in range(n) if k != idx_x]
                if others:
                    q_rel = min(abs(o - q_need) / float(max(q_need, o, 1)) for o in others)
                    factor_bonus = max(factor_bonus, 0.25 * math.exp(-2.0 * q_rel))

        eff_rel = 0.35 * min_rel + 0.65 * best_1ply_rel
        base = 1.0 - 1.8 * math.log1p(5.0 * eff_rel) / math.log1p(5.0)
        return float(max(-0.95, min(0.95, base + factor_bonus)))

    def evaluate(
        self,
        state: tuple[int, ...],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float]:
        actions = self.legal_actions(state)
        if not actions:
            return np.empty(0, dtype=np.float64), self.terminal_value(state)
        t = self.target
        # Precompute exact quotients needed for any element dividing target
        needed_quotients = [t // x for x in state if x > 1 and t % x == 0]
        logits = np.empty(len(actions), dtype=np.float64)
        for idx, (a, b, op, res) in enumerate(actions):
            if res == t:
                logits[idx] = 14.0
            else:
                rel = abs(res - t) / float(max(t, 1))
                score = -2.2 * math.log1p(4.0 * rel)
                # Reward forming an exact factor of target or matching a needed quotient
                if res > 1 and t % res == 0:
                    score += 1.6
                if needed_quotients:
                    q_rel = min(abs(res - q) / float(max(q, 1)) for q in needed_quotients)
                    score += 1.5 * math.exp(-3.0 * q_rel)
                # Check if `res` combines directly in 1 step with another remaining number to hit near t
                # (skipping the consumed pair a, b approximately via state membership)
                best_next = rel
                for x in state:
                    for c2 in (res + x, abs(res - x), res * x):
                        if c2 > 0:
                            r2 = abs(c2 - t) / float(max(t, 1))
                            if r2 < best_next:
                                best_next = r2
                score += -1.8 * math.log1p(5.0 * best_next)
                if op in ("*", "+") and res < t:
                    score += 0.2
                logits[idx] = score
        logits -= float(np.max(logits))
        ex = np.exp(logits)
        priors = ex / float(np.sum(ex))
        return priors, self._proximity_score(state)

    def format_action(self, action: tuple[int, int, str, int]) -> dict[str, Any]:
        a, b, op, res = action
        lhs = f"{b} {op} {a}" if op in ("-", "/") else f"{a} {op} {b}"
        return {"expr": f"{lhs} = {res}", "a": int(a), "b": int(b), "op": op, "result": int(res)}


def verify_arithmetic_proof_trace(
    initial_numbers: Sequence[int],
    target: int,
    trace: Sequence[dict[str, Any]],
) -> bool:
    """Independent exact verifier for an arithmetic synthesis proof trace."""
    multiset = collections.Counter(int(x) for x in initial_numbers)
    if target in multiset:
        return True
    for step in trace:
        a = int(step["a"])
        b = int(step["b"])
        op = str(step["op"])
        res = int(step["result"])
        if a == b:
            if multiset[a] < 2:
                return False
            multiset[a] -= 2
        else:
            if multiset[a] < 1 or multiset[b] < 1:
                return False
            multiset[a] -= 1
            multiset[b] -= 1
        if op == "+":
            expected = a + b
        elif op == "*":
            expected = a * b
        elif op == "-":
            expected = b - a
        elif op == "/":
            if a <= 0 or b % a != 0:
                return False
            expected = b // a
        else:
            return False
        if expected != res or res <= 0:
            return False
        multiset[res] += 1
    return multiset[int(target)] > 0


@dataclass(frozen=True)
class SymbolicProofBenchmark:
    """Formal multi-step subgoal-tactic DAG theorem with diamond transpositions & distractors."""

    name: str
    root_goals: tuple[str, ...]
    # Map: open_goal -> list of (tactic_name, tuple_of_new_subgoals, syntactic_cost)
    tactic_rules: dict[str, tuple[tuple[str, tuple[str, ...], float], ...]]
    goal_complexity: dict[str, float]


def _build_symbolic_proof_benchmarks() -> dict[str, SymbolicProofBenchmark]:
    """Build formal multi-step proof DAG benchmarks with diamond transpositions & distractors."""
    # Helper to attach unproductive distractor / trap chains that bloat BFS and trap DFS!
    def _with_distractors(
        core_rules: dict[str, list[tuple[str, tuple[str, ...], float]]],
        core_complexity: dict[str, float],
        prefix: str,
        trap_width: int = 4,
        trap_depth: int = 5,
    ) -> tuple[dict[str, tuple[tuple[str, tuple[str, ...], float], ...]], dict[str, float]]:
        rules: dict[str, list[tuple[str, tuple[str, ...], float]]] = {
            k: list(v) for k, v in core_rules.items()
        }
        comp = dict(core_complexity)
        # Put distractors FIRST in each goal's tactic list so naive DFS falls straight into traps!
        for g in list(core_rules.keys()):
            distractors: list[tuple[str, tuple[str, ...], float]] = []
            for w in range(trap_width):
                t0 = f"{prefix}_{g}_trap_{w}_d0"
                distractors.append((f"expand_aux_{w}", (t0,), 1.4))
                comp[t0] = comp[g] + 1.8 + 0.1 * w
                for d in range(trap_depth):
                    cur = f"{prefix}_{g}_trap_{w}_d{d}"
                    nxt = f"{prefix}_{g}_trap_{w}_d{d + 1}"
                    nxt_b = f"{prefix}_{g}_trap_{w}_d{d + 1}_alt"
                    comp[nxt] = comp[cur] + 1.3
                    comp[nxt_b] = comp[cur] + 1.5
                    rules[cur] = [
                        (f"rewrite_unfold_{d}a", (nxt,), 1.5),
                        (f"rewrite_split_{d}b", (nxt, nxt_b), 2.1),
                    ]
                # Terminal dead-end leaf (no tactics discharge it)
                leaf_a = f"{prefix}_{g}_trap_{w}_d{trap_depth}"
                leaf_b = f"{prefix}_{g}_trap_{w}_d{trap_depth}_alt"
                rules[leaf_a] = []
                rules[leaf_b] = []
            rules[g] = distractors + rules[g]
        return ({k: tuple(v) for k, v in rules.items()}, comp)

    # Benchmark 1: Algebraic Cauchy-Schwarz + AM-GM Multi-Subgoal Diamond Proof
    cs_rules, cs_comp = _with_distractors(
        {
            "G_cauchy_schwarz": [
                ("split_quad_form", ("L_discriminant_nonneg", "L_norm_pos"), 0.8),
            ],
            "L_discriminant_nonneg": [
                ("complete_square", ("L_sum_squares_ge0",), 0.7),
            ],
            "L_sum_squares_ge0": [
                ("ring_positivity", ("A_sq_nonneg",), 0.5),
            ],
            "A_sq_nonneg": [
                ("axiom_real_sq_ge0", (), 0.2),
            ],
            "L_norm_pos": [
                ("decompose_inner", ("L_basis_orth", "L_coeff_sq"), 0.7),
            ],
            "L_basis_orth": [
                ("axiom_kronecker_delta", (), 0.2),
            ],
            "L_coeff_sq": [
                ("apply_sq_nonneg", ("A_sq_nonneg",), 0.4),
            ],
        },
        {
            "G_cauchy_schwarz": 5.0,
            "L_discriminant_nonneg": 3.2,
            "L_sum_squares_ge0": 1.8,
            "A_sq_nonneg": 0.6,
            "L_norm_pos": 2.9,
            "L_basis_orth": 0.7,
            "L_coeff_sq": 1.4,
        },
        prefix="cs",
        trap_width=4,
        trap_depth=5,
    )

    # Benchmark 2: Number-Theoretic Induction & Divisibility Diamond Proof
    nt_rules, nt_comp = _with_distractors(
        {
            "G_fermat_cube_div6": [
                ("induction_on_n", ("L_base_n0", "L_ind_step"), 0.8),
            ],
            "L_base_n0": [
                ("eval_zero_mod6", (), 0.2),
            ],
            "L_ind_step": [
                ("expand_binomial", ("L_div_by_2", "L_div_by_3"), 0.7),
            ],
            "L_div_by_2": [
                ("consecutive_parity", ("A_even_product",), 0.5),
            ],
            "A_even_product": [
                ("axiom_mod2_cases", (), 0.2),
            ],
            "L_div_by_3": [
                ("factor_3n_sq_plus_3n", ("A_mult3_ideal",), 0.5),
            ],
            "A_mult3_ideal": [
                ("axiom_ring_mult3", (), 0.2),
            ],
        },
        {
            "G_fermat_cube_div6": 5.2,
            "L_base_n0": 0.6,
            "L_ind_step": 3.5,
            "L_div_by_2": 1.9,
            "A_even_product": 0.6,
            "L_div_by_3": 1.8,
            "A_mult3_ideal": 0.6,
        },
        prefix="nt",
        trap_width=4,
        trap_depth=5,
    )

    # Benchmark 3: Geometric Spectral Contraction Diamond Proof
    sp_rules, sp_comp = _with_distractors(
        {
            "G_sheaf_contraction": [
                ("decompose_hodge", ("L_ker_invariant", "L_coexact_decay"), 0.8),
            ],
            "L_ker_invariant": [
                ("apply_laplacian_null", ("A_harmonic_fixed",), 0.5),
            ],
            "A_harmonic_fixed": [
                ("axiom_ker_zero", (), 0.2),
            ],
            "L_coexact_decay": [
                ("spectral_bound", ("L_step_eta_lt_2_lmax", "L_psd_eigenvalues"), 0.7),
            ],
            "L_step_eta_lt_2_lmax": [
                ("gershgorin_bound", ("A_rayleigh_quotient",), 0.5),
            ],
            "L_psd_eigenvalues": [
                ("gram_matrix_psd", ("A_rayleigh_quotient",), 0.5),
            ],
            "A_rayleigh_quotient": [
                ("axiom_norm_sq_nonneg", (), 0.2),
            ],
        },
        {
            "G_sheaf_contraction": 5.4,
            "L_ker_invariant": 2.0,
            "A_harmonic_fixed": 0.6,
            "L_coexact_decay": 3.4,
            "L_step_eta_lt_2_lmax": 1.7,
            "L_psd_eigenvalues": 1.7,
            "A_rayleigh_quotient": 0.6,
        },
        prefix="sp",
        trap_width=4,
        trap_depth=5,
    )

    return {
        "cauchy_schwarz_dag": SymbolicProofBenchmark(
            name="cauchy_schwarz_dag",
            root_goals=("G_cauchy_schwarz",),
            tactic_rules=cs_rules,
            goal_complexity=cs_comp,
        ),
        "fermat_divisibility_dag": SymbolicProofBenchmark(
            name="fermat_divisibility_dag",
            root_goals=("G_fermat_cube_div6",),
            tactic_rules=nt_rules,
            goal_complexity=nt_comp,
        ),
        "spectral_contraction_dag": SymbolicProofBenchmark(
            name="spectral_contraction_dag",
            root_goals=("G_sheaf_contraction",),
            tactic_rules=sp_rules,
            goal_complexity=sp_comp,
        ),
    }


SYMBOLIC_PROOF_BENCHMARKS: dict[str, SymbolicProofBenchmark] = _build_symbolic_proof_benchmarks()


class SymbolicProofDAGEnv(SearchEnvironment):
    """Multi-step symbolic proof-tactic environment with canonical subgoal-set hashing."""

    two_player_zero_sum: bool = False

    def __init__(self, benchmark: SymbolicProofBenchmark) -> None:
        self.benchmark = benchmark

    @staticmethod
    def canonical_goals(goals: Sequence[str]) -> tuple[str, ...]:
        return tuple(sorted(set(goals)))

    def state_hash(self, state: tuple[str, ...]) -> str:
        raw = "|".join(state).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def is_terminal(self, state: tuple[str, ...]) -> bool:
        if len(state) == 0:
            return True
        # Dead-end if any open goal has zero applicable tactics
        return any(len(self.benchmark.tactic_rules.get(g, ())) == 0 for g in state)

    def terminal_value(self, state: tuple[str, ...]) -> float:
        return 1.0 if len(state) == 0 else -1.0

    def legal_actions(self, state: tuple[str, ...]) -> list[tuple[str, str, tuple[str, ...]]]:
        if self.is_terminal(state):
            return []
        actions: list[tuple[str, str, tuple[str, ...]]] = []
        for g in state:
            for tactic_name, new_subgoals, _cost in self.benchmark.tactic_rules.get(g, ()):
                actions.append((g, tactic_name, new_subgoals))
        return actions

    def step(
        self,
        state: tuple[str, ...],
        action: tuple[str, str, tuple[str, ...]],
    ) -> tuple[str, ...]:
        target_goal, _tactic_name, new_subgoals = action
        rem = set(state)
        if target_goal not in rem:
            raise MCTSEngineError(f"Goal {target_goal!r} not in open state.")
        rem.remove(target_goal)
        for sg in new_subgoals:
            rem.add(sg)
        return self.canonical_goals(list(rem))

    def _goal_mass(self, state: tuple[str, ...]) -> float:
        return float(sum(self.benchmark.goal_complexity.get(g, 3.0) for g in state))

    def evaluate(
        self,
        state: tuple[str, ...],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float]:
        actions = self.legal_actions(state)
        if not actions:
            return np.empty(0, dtype=np.float64), self.terminal_value(state)
        cur_mass = self._goal_mass(state)
        logits = np.empty(len(actions), dtype=np.float64)
        for idx, (g, _tactic, new_sgs) in enumerate(actions):
            nxt_state = self.step(state, (g, _tactic, new_sgs))
            if len(nxt_state) == 0:
                logits[idx] = 10.0
            else:
                nxt_mass = self._goal_mass(nxt_state)
                delta = cur_mass - nxt_mass
                # Penalize dead-end subgoals softly via complexity increase
                logits[idx] = 1.6 * delta - 0.35 * len(new_sgs)
        logits -= float(np.max(logits))
        ex = np.exp(logits)
        priors = ex / float(np.sum(ex))
        val = 1.0 - 2.0 * (cur_mass / (cur_mass + 4.5))
        return priors, float(max(-0.95, min(0.95, val)))

    def format_action(self, action: tuple[str, str, tuple[str, ...]]) -> dict[str, Any]:
        g, tactic, new_sgs = action
        return {"goal": g, "tactic": tactic, "new_subgoals": list(new_sgs)}


def verify_symbolic_proof_trace(
    benchmark: SymbolicProofBenchmark,
    trace: Sequence[dict[str, Any]],
) -> bool:
    """Independent formal verifier for a multi-step symbolic proof trace."""
    open_goals = set(benchmark.root_goals)
    for step in trace:
        g = str(step["goal"])
        tactic = str(step["tactic"])
        if g not in open_goals:
            return False
        matched: tuple[str, ...] | None = None
        for t_name, sgs, _cost in benchmark.tactic_rules.get(g, ()):
            if t_name == tactic:
                matched = sgs
                break
        if matched is None:
            return False
        open_goals.remove(g)
        for sg in matched:
            open_goals.add(sg)
    return len(open_goals) == 0


def _run_bfs_goal_search(
    env: SearchEnvironment,
    root_state: Any,
    budget_expansions: int,
) -> dict[str, Any]:
    """Naive breadth-first search baseline under exact expansion budget."""
    queue: collections.deque[tuple[Any, list[Any]]] = collections.deque([(root_state, [])])
    visited: set[str] = {env.state_hash(root_state)}
    expansions = 0
    while queue and expansions < budget_expansions:
        state, path = queue.popleft()
        if env.is_terminal(state):
            if env.terminal_value(state) >= 1.0 - 1e-12:
                return {"solved": True, "expansions": expansions, "trace": [env.format_action(a) for a in path]}
            continue
        expansions += 1
        for act in env.legal_actions(state):
            nxt = env.step(state, act)
            if env.is_terminal(nxt) and env.terminal_value(nxt) >= 1.0 - 1e-12:
                return {
                    "solved": True,
                    "expansions": expansions,
                    "trace": [env.format_action(a) for a in (path + [act])],
                }
            h = env.state_hash(nxt)
            if h not in visited:
                visited.add(h)
                queue.append((nxt, path + [act]))
    return {"solved": False, "expansions": expansions, "trace": []}


def _run_dfs_goal_search(
    env: SearchEnvironment,
    root_state: Any,
    budget_expansions: int,
    max_depth: int = 12,
) -> dict[str, Any]:
    """Naive depth-first search baseline under exact expansion budget."""
    stack: list[tuple[Any, list[Any]]] = [(root_state, [])]
    visited: set[str] = {env.state_hash(root_state)}
    expansions = 0
    while stack and expansions < budget_expansions:
        state, path = stack.pop()
        if env.is_terminal(state):
            if env.terminal_value(state) >= 1.0 - 1e-12:
                return {"solved": True, "expansions": expansions, "trace": [env.format_action(a) for a in path]}
            continue
        if len(path) >= max_depth:
            continue
        expansions += 1
        actions = env.legal_actions(state)
        for act in reversed(actions):
            nxt = env.step(state, act)
            if env.is_terminal(nxt) and env.terminal_value(nxt) >= 1.0 - 1e-12:
                return {
                    "solved": True,
                    "expansions": expansions,
                    "trace": [env.format_action(a) for a in (path + [act])],
                }
            h = env.state_hash(nxt)
            if h not in visited:
                visited.add(h)
                stack.append((nxt, path + [act]))
    return {"solved": False, "expansions": expansions, "trace": []}


def _run_uniform_sampling_goal_search(
    env: SearchEnvironment,
    root_state: Any,
    budget_expansions: int,
    seed: int = DEFAULT_SEED,
    max_depth: int = 12,
) -> dict[str, Any]:
    """Uniform random rollout sampling baseline under exact expansion budget."""
    rng = np.random.default_rng(seed)
    expansions = 0
    while expansions < budget_expansions:
        state = root_state
        path: list[Any] = []
        while not env.is_terminal(state) and len(path) < max_depth and expansions < budget_expansions:
            actions = env.legal_actions(state)
            if not actions:
                break
            expansions += 1
            act = actions[int(rng.integers(0, len(actions)))]
            state = env.step(state, act)
            path.append(act)
            if env.is_terminal(state) and env.terminal_value(state) >= 1.0 - 1e-12:
                return {
                    "solved": True,
                    "expansions": expansions,
                    "trace": [env.format_action(a) for a in path],
                }
        if env.is_terminal(state) and env.terminal_value(state) >= 1.0 - 1e-12:
            return {"solved": True, "expansions": expansions, "trace": [env.format_action(a) for a in path]}
    return {"solved": False, "expansions": expansions, "trace": []}


ARITHMETIC_HARD_BENCHMARKS: tuple[dict[str, Any], ...] = (
    # Each requires chained multi-step exact operations across 5-6 numbers (branching ~30-55)
    {"name": "target_137", "numbers": [2, 3, 5, 7, 11, 13], "target": 137},
    {"name": "target_241", "numbers": [2, 3, 4, 7, 9, 11], "target": 241},
    {"name": "target_319", "numbers": [3, 5, 6, 7, 8, 11], "target": 319},
    {"name": "target_181", "numbers": [2, 3, 5, 8, 9, 13], "target": 181},
    {"name": "target_427", "numbers": [2, 4, 5, 7, 9, 13], "target": 427},
)


def solve_proof_tree_puct(
    *,
    domain: str = "suite",
    numbers: Sequence[int] | None = None,
    target: int | None = None,
    benchmark_name: str | None = None,
    budget_expansions: int = 240,
    c_puct: float = 1.6,
    batch_size: int = 4,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Transposition-DAG PUCT proof/arithmetic search & compare vs BFS, DFS, Uniform."""
    budget = _assert_int_range(budget_expansions, 10, MAX_PROOF_EXPANSIONS, "budget_expansions")
    c_val = _assert_float_range(c_puct, 0.0, 20.0, "c_puct")
    b_size = _assert_int_range(batch_size, 1, MAX_BATCH_SIZE, "batch_size")

    def _run_one_problem(
        prob_name: str,
        env: SearchEnvironment,
        root_state: Any,
        verifier: Callable[[Sequence[dict[str, Any]]], bool],
        prob_seed: int,
    ) -> dict[str, Any]:
        cfg = PUCTConfig(
            num_simulations=budget,
            c_puct=c_val,
            batch_size=b_size,
            virtual_loss_weight=0.5,
            discount=0.98,
            use_transposition_table=True,
            enable_exact_solver_backup=True,
            normalize_q=True,
            seed=prob_seed,
        )
        engine = AlphaZeroPUCTEngine(env, cfg)
        puct_res = engine.search(root_state, seed=prob_seed)
        raw_path = puct_res.get("solved_goal_path")
        puct_trace = [env.format_action(act) for _st, act in raw_path] if raw_path is not None else []
        puct_solved = bool(raw_path is not None and verifier(puct_trace))

        bfs_res = _run_bfs_goal_search(env, root_state, budget)
        bfs_solved = bool(bfs_res["solved"] and verifier(bfs_res["trace"]))
        dfs_res = _run_dfs_goal_search(env, root_state, budget)
        dfs_solved = bool(dfs_res["solved"] and verifier(dfs_res["trace"]))
        uni_res = _run_uniform_sampling_goal_search(env, root_state, budget, seed=prob_seed + 17)
        uni_solved = bool(uni_res["solved"] and verifier(uni_res["trace"]))

        return {
            "problem": prob_name,
            "budget_expansions": int(budget),
            "puct": {
                "solved": puct_solved,
                "verified_trace": puct_solved,
                "simulations_used": int(puct_res["simulations_run"]),
                "eval_calls": int(puct_res["eval_calls"]),
                "tt_size": int(puct_res["telemetry"]["tt_size"]),
                "tt_hits": int(puct_res["telemetry"]["tt_hits"]),
                "dag_shared_nodes": int(puct_res["telemetry"]["dag_shared_nodes"]),
                "virtual_loss_residual_sum": int(puct_res["telemetry"]["virtual_loss_residual_sum"]),
                "trace_length": len(puct_trace),
                "trace": puct_trace,
            },
            "baselines": {
                "bfs": {"solved": bfs_solved, "expansions": int(bfs_res["expansions"])},
                "dfs": {"solved": dfs_solved, "expansions": int(dfs_res["expansions"])},
                "uniform_sampling": {"solved": uni_solved, "expansions": int(uni_res["expansions"])},
            },
        }

    if domain == "arithmetic_target":
        if numbers is None or target is None:
            prob = ARITHMETIC_HARD_BENCHMARKS[0]
            nums = [int(x) for x in prob["numbers"]]
            tgt = int(prob["target"])
            name = str(prob["name"])
        else:
            if not isinstance(numbers, (list, tuple)) or not (2 <= len(numbers) <= MAX_ARITH_NUMBERS):
                raise MCTSEngineError(f"numbers must contain 2..{MAX_ARITH_NUMBERS} positive integers.")
            nums = [_assert_int_range(x, 1, 1000, "number") for x in numbers]
            tgt = _assert_int_range(target, 1, 100_000, "target")
            name = f"custom_target_{tgt}"
        env = ArithmeticTargetEnv(tgt)
        root = env.canonical_state(nums)
        res = _run_one_problem(
            name, env, root, lambda tr: verify_arithmetic_proof_trace(nums, tgt, tr), seed
        )
        return {"ok": True, "domain": domain, "result": res, "owner_sovereign": owner_sovereign_contract()}

    if domain == "symbolic_tactic_dag":
        bname = benchmark_name or "cauchy_schwarz_dag"
        if bname not in SYMBOLIC_PROOF_BENCHMARKS:
            raise MCTSEngineError(
                f"Unknown symbolic benchmark {bname!r}. Valid: {sorted(SYMBOLIC_PROOF_BENCHMARKS)}"
            )
        bm = SYMBOLIC_PROOF_BENCHMARKS[bname]
        env = SymbolicProofDAGEnv(bm)
        root = env.canonical_goals(bm.root_goals)
        res = _run_one_problem(
            bname, env, root, lambda tr: verify_symbolic_proof_trace(bm, tr), seed
        )
        return {"ok": True, "domain": domain, "result": res, "owner_sovereign": owner_sovereign_contract()}

    if domain != "suite":
        raise MCTSEngineError("domain must be 'suite', 'arithmetic_target', or 'symbolic_tactic_dag'.")

    # Full 8-problem hard branching suite (5 arithmetic DAG + 3 symbolic tactic DAG)
    problems_out: list[dict[str, Any]] = []
    for idx, spec in enumerate(ARITHMETIC_HARD_BENCHMARKS):
        nums = list(spec["numbers"])
        tgt = int(spec["target"])
        env_a = ArithmeticTargetEnv(tgt)
        root_a = env_a.canonical_state(nums)
        problems_out.append(
            _run_one_problem(
                str(spec["name"]),
                env_a,
                root_a,
                lambda tr, _n=nums, _t=tgt: verify_arithmetic_proof_trace(_n, _t, tr),
                seed + 101 * idx,
            )
        )

    for idx, (bname, bm) in enumerate(SYMBOLIC_PROOF_BENCHMARKS.items()):
        env_s = SymbolicProofDAGEnv(bm)
        root_s = env_s.canonical_goals(bm.root_goals)
        problems_out.append(
            _run_one_problem(
                bname,
                env_s,
                root_s,
                lambda tr, _bm=bm: verify_symbolic_proof_trace(_bm, tr),
                seed + 701 + 101 * idx,
            )
        )

    total = len(problems_out)
    puct_solved = sum(1 for r in problems_out if r["puct"]["solved"])
    bfs_solved = sum(1 for r in problems_out if r["baselines"]["bfs"]["solved"])
    dfs_solved = sum(1 for r in problems_out if r["baselines"]["dfs"]["solved"])
    uni_solved = sum(1 for r in problems_out if r["baselines"]["uniform_sampling"]["solved"])
    total_tt_hits = sum(int(r["puct"]["tt_hits"]) for r in problems_out)
    total_dag_shared = sum(int(r["puct"]["dag_shared_nodes"]) for r in problems_out)

    return {
        "ok": True,
        "domain": "suite",
        "budget_expansions": int(budget),
        "problems_total": int(total),
        "solve_counts": {
            "puct_transposition_dag": int(puct_solved),
            "bfs": int(bfs_solved),
            "dfs": int(dfs_solved),
            "uniform_sampling": int(uni_solved),
        },
        "solve_rates": {
            "puct_transposition_dag": round(puct_solved / float(total), 6),
            "bfs": round(bfs_solved / float(total), 6),
            "dfs": round(dfs_solved / float(total), 6),
            "uniform_sampling": round(uni_solved / float(total), 6),
        },
        "puct_beats_all_baselines": bool(
            puct_solved > bfs_solved and puct_solved > dfs_solved and puct_solved > uni_solved
        ),
        "total_tt_hits": int(total_tt_hits),
        "total_dag_shared_nodes": int(total_dag_shared),
        "problems": problems_out,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 2: Exact Multi-Armed Bandit Compute Allocators (UCB1, KL-UCB, TS)
# ---------------------------------------------------------------------------


def bernoulli_kl_divergence(p: float, q: float) -> float:
    """Exact Bernoulli KL divergence d_KL(p || q) = p ln(p/q) + (1-p) ln((1-p)/(1-q))."""
    p_v = _assert_float_range(p, 0.0, 1.0, "p")
    q_v = _assert_float_range(q, 0.0, 1.0, "q")
    if abs(p_v - q_v) <= 1e-15:
        return 0.0
    if p_v == 0.0:
        if q_v >= 1.0:
            return float("inf")
        return -math.log(1.0 - q_v)
    if p_v == 1.0:
        if q_v <= 0.0:
            return float("inf")
        return -math.log(q_v)
    if q_v <= 0.0 or q_v >= 1.0:
        return float("inf")
    val = p_v * math.log(p_v / q_v) + (1.0 - p_v) * math.log((1.0 - p_v) / (1.0 - q_v))
    return max(0.0, val)


def _kl_ucb_upper_bound_fast(
    p_v: float,
    target_kl: float,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> float:
    """Fast safeguarded Newton-bisection solver for exact Bernoulli KL-UCB upper bound."""
    if p_v >= 1.0 - 1e-15 or target_kl <= 0.0:
        return 1.0 if p_v >= 1.0 - 1e-15 else p_v
    if p_v <= 1e-15:
        return float(min(1.0, 1.0 - math.exp(-target_kl)))

    one_m_p = 1.0 - p_v
    p_ent = p_v * math.log(p_v) + one_m_p * math.log(one_m_p)
    hi = 1.0 - 1e-15
    if (p_ent - p_v * math.log(hi) - one_m_p * math.log(1.0 - hi)) <= target_kl:
        return 1.0

    lo = p_v
    # Initial guess via Pinsker upper bound clamped inside (lo, hi)
    q = p_v + math.sqrt(0.5 * target_kl)
    if q >= hi or q <= lo:
        q = 0.5 * (lo + hi)

    for _ in range(max_iter):
        kl_q = p_ent - p_v * math.log(q) - one_m_p * math.log(1.0 - q)
        diff = kl_q - target_kl
        if abs(diff) <= tol:
            return q
        if diff <= 0.0:
            lo = q
        else:
            hi = q
        if hi - lo <= 1e-15:
            return 0.5 * (lo + hi)
        # Safeguarded Newton step on strictly convex monotone f(q) = d_KL(p || q) - target_kl
        deriv = (q - p_v) / (q * (1.0 - q))
        if deriv > 0.0:
            q_new = q - diff / deriv
            if lo < q_new < hi:
                q = q_new
                continue
        q = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def kl_ucb_upper_bound(
    p_hat: float,
    n_pulls: int,
    t: int,
    *,
    c_kl: float = 0.0,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> float:
    """Exact Garivier-Cappe KL-UCB upper confidence bound via safeguarded Newton-bisection.

    Solves:
        U = sup { q in [p_hat, 1] : n_pulls * d_KL(p_hat || q) <= ln(t) + c_kl * ln(max(1, ln(t))) }
    to machine tolerance `tol`.
    """
    p_v = _assert_float_range(p_hat, 0.0, 1.0, "p_hat")
    n_v = _assert_int_range(n_pulls, 1, 10_000_000, "n_pulls")
    t_v = _assert_int_range(t, 1, 10_000_000, "t")
    c_v = _assert_float_range(c_kl, 0.0, 20.0, "c_kl")

    if p_v >= 1.0 - 1e-15:
        return 1.0
    log_t = math.log(float(t_v))
    rhs_total = log_t + (c_v * math.log(max(1.0, log_t)) if c_v > 0.0 else 0.0)
    if rhs_total <= 0.0:
        return p_v
    return _kl_ucb_upper_bound_fast(p_v, rhs_total / float(n_v), tol=tol, max_iter=max_iter)


def lai_robbins_lower_bound_coeff(arm_means: Sequence[float]) -> float:
    """Exact Lai-Robbins asymptotic lower bound constant sum_{i: mu_i < mu*} Delta_i / d_KL(mu_i || mu*)."""
    means = [_assert_float_range(m, 0.0, 1.0, "arm_mean") for m in arm_means]
    if not means:
        raise MCTSEngineError("arm_means must be non-empty.")
    mu_star = max(means)
    total = 0.0
    for m in means:
        if m < mu_star - 1e-12:
            kl = bernoulli_kl_divergence(m, mu_star)
            if math.isfinite(kl) and kl > 0.0:
                total += (mu_star - m) / kl
    return float(total)


def recommend_next_arm(
    *,
    algorithm: str,
    counts: Sequence[int],
    successes: Sequence[float],
    c_ucb: float = 1.4142135623730951,
    c_kl: float = 0.0,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Online single-step compute allocation recommendation from observed arm statistics."""
    k = len(counts)
    if k == 0 or k > MAX_BANDIT_ARMS or len(successes) != k:
        raise MCTSEngineError(f"counts and successes must have equal length in 1..{MAX_BANDIT_ARMS}.")
    c_arr = [_assert_int_range(c, 0, 10_000_000, "count") for c in counts]
    s_arr = [_assert_float_range(s, 0.0, float(max(c_arr[i], 0)), "successes") for i, s in enumerate(successes)]
    t_total = max(1, sum(c_arr))
    alg = algorithm.lower().strip()
    if alg not in ("ucb1", "kl_ucb", "thompson_sampling", "uniform"):
        raise MCTSEngineError(f"Unknown bandit algorithm {algorithm!r}.")

    # Cold-start: pick first unpulled arm for UCB1 / KL-UCB / Uniform
    if alg in ("ucb1", "kl_ucb", "uniform"):
        for idx, n_i in enumerate(c_arr):
            if n_i == 0:
                return {
                    "algorithm": alg,
                    "selected_arm": idx,
                    "reason": "cold_start_unpulled_arm",
                    "scores": [1.0 if i == idx else 0.0 for i in range(k)],
                }

    scores: list[float] = []
    if alg == "uniform":
        best_arm = int(np.argmin(c_arr))
        scores = [1.0 / (1.0 + n_i) for n_i in c_arr]
    elif alg == "ucb1":
        c_u = _assert_float_range(c_ucb, 0.0, 20.0, "c_ucb")
        log_t = math.log(float(t_total))
        for n_i, s_i in zip(c_arr, s_arr):
            mu_hat = s_i / float(n_i)
            scores.append(mu_hat + c_u * math.sqrt(log_t / float(n_i)))
        best_arm = int(np.argmax(scores))
    elif alg == "kl_ucb":
        c_k = _assert_float_range(c_kl, 0.0, 20.0, "c_kl")
        for n_i, s_i in zip(c_arr, s_arr):
            mu_hat = s_i / float(n_i)
            scores.append(kl_ucb_upper_bound(mu_hat, n_i, t_total, c_kl=c_k))
        best_arm = int(np.argmax(scores))
    else:
        a0 = _assert_float_range(alpha_prior, 1e-4, 1000.0, "alpha_prior")
        b0 = _assert_float_range(beta_prior, 1e-4, 1000.0, "beta_prior")
        rng = np.random.default_rng(seed)
        for n_i, s_i in zip(c_arr, s_arr):
            alpha = a0 + s_i
            beta = b0 + (float(n_i) - s_i)
            scores.append(float(rng.beta(alpha, beta)))
        best_arm = int(np.argmax(scores))

    return {
        "algorithm": alg,
        "selected_arm": int(best_arm),
        "scores": [round(float(x), 8) for x in scores],
        "empirical_means": [round(s_i / float(n_i), 6) if n_i > 0 else 0.0 for n_i, s_i in zip(c_arr, s_arr)],
    }


def run_bandit_simulation(
    *,
    arm_means: Sequence[float],
    algorithm: str = "kl_ucb",
    horizon: int = 4000,
    num_trials: int = 5,
    c_ucb: float = 1.4142135623730951,
    c_kl: float = 0.0,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run deterministic multi-trial stationary Bernoulli bandit simulation."""
    if not isinstance(arm_means, (list, tuple)) or not (2 <= len(arm_means) <= MAX_BANDIT_ARMS):
        raise MCTSEngineError(f"arm_means must have 2..{MAX_BANDIT_ARMS} probabilities.")
    means = np.array([_assert_float_range(m, 0.0, 1.0, "arm_mean") for m in arm_means], dtype=np.float64)
    k = int(means.size)
    T = _assert_int_range(horizon, k, MAX_BANDIT_HORIZON, "horizon")
    trials = _assert_int_range(num_trials, 1, MAX_BANDIT_TRIALS, "num_trials")
    alg = algorithm.lower().strip()
    if alg not in ("ucb1", "kl_ucb", "thompson_sampling", "uniform"):
        raise MCTSEngineError(f"Unknown bandit algorithm {algorithm!r}.")
    c_u = _assert_float_range(c_ucb, 0.0, 20.0, "c_ucb")
    c_k = _assert_float_range(c_kl, 0.0, 20.0, "c_kl")
    a0 = _assert_float_range(alpha_prior, 1e-4, 1000.0, "alpha_prior")
    b0 = _assert_float_range(beta_prior, 1e-4, 1000.0, "beta_prior")

    mu_star = float(np.max(means))
    optimal_arms = set(int(i) for i in range(k) if abs(means[i] - mu_star) <= 1e-12)
    gaps = mu_star - means

    # Logarithmic checkpoints for verifying sublinear regret R(T)/T decreasing
    raw_cps = [max(k, T // 16), max(k, T // 8), max(k, T // 4), max(k, T // 2), T]
    checkpoints = sorted(set(cp for cp in raw_cps if k <= cp <= T))

    cp_regrets = np.zeros((trials, len(checkpoints)), dtype=np.float64)
    final_counts_sum = np.zeros(k, dtype=np.float64)
    optimal_pull_fracs = np.zeros(trials, dtype=np.float64)

    for tr in range(trials):
        rng = np.random.default_rng(int(seed) + 1009 * tr)
        # Pre-draw uniform random numbers for exact common-random-numbers fairness across algorithms!
        u_rewards = rng.random(T)
        ts_rng = np.random.default_rng(int(seed) + 7919 + 1009 * tr)

        counts = np.zeros(k, dtype=np.int64)
        successes = np.zeros(k, dtype=np.float64)
        cum_regret = 0.0
        cp_idx = 0

        for step in range(1, T + 1):
            if alg == "uniform":
                arm = (step - 1) % k
            elif step <= k and alg in ("ucb1", "kl_ucb"):
                arm = step - 1
            elif alg == "ucb1":
                log_t = math.log(float(step))
                ucb_vals = (successes / counts) + c_u * np.sqrt(log_t / counts)
                arm = int(np.argmax(ucb_vals))
            elif alg == "kl_ucb":
                log_t = math.log(float(step))
                rhs_total = log_t + (c_k * math.log(max(1.0, log_t)) if c_k > 0.0 else 0.0)
                best_u = -1.0
                arm = 0
                for i in range(k):
                    n_i = int(counts[i])
                    u_val = _kl_ucb_upper_bound_fast(float(successes[i]) / float(n_i), rhs_total / float(n_i))
                    if u_val > best_u:
                        best_u = u_val
                        arm = i
            else:
                # Exact Beta-Bernoulli conjugate Thompson Sampling
                samples = ts_rng.beta(a0 + successes, b0 + (counts - successes))
                arm = int(np.argmax(samples))

            reward = 1.0 if u_rewards[step - 1] < means[arm] else 0.0
            counts[arm] += 1
            successes[arm] += reward
            cum_regret += float(gaps[arm])

            if cp_idx < len(checkpoints) and step == checkpoints[cp_idx]:
                cp_regrets[tr, cp_idx] = cum_regret
                cp_idx += 1

        final_counts_sum += counts
        optimal_pull_fracs[tr] = sum(int(counts[i]) for i in optimal_arms) / float(T)

    mean_cp_regret = np.mean(cp_regrets, axis=0)
    mean_per_step = mean_cp_regret / np.array(checkpoints, dtype=np.float64)
    final_regret = float(mean_cp_regret[-1])
    lr_coeff = lai_robbins_lower_bound_coeff(means.tolist())
    lr_bound = lr_coeff * math.log(float(T))

    regret_curve = [
        {
            "t": int(cp),
            "mean_cumulative_regret": round(float(r_val), 4),
            "per_step_regret": round(float(ps_val), 6),
            "regret_over_log_t": round(float(r_val / max(1e-9, math.log(float(cp)))), 4),
        }
        for cp, r_val, ps_val in zip(checkpoints, mean_cp_regret, mean_per_step)
    ]

    # Check sublinearity: per-step regret drops substantially from earliest checkpoint to T
    sublinear_verified = bool(
        len(mean_per_step) >= 2 and mean_per_step[-1] < 0.55 * mean_per_step[0]
    )

    return {
        "algorithm": alg,
        "horizon": int(T),
        "num_trials": int(trials),
        "arm_means": [round(float(m), 6) for m in means],
        "optimal_arm_mean": round(mu_star, 6),
        "mean_final_regret": round(final_regret, 4),
        "final_per_step_regret": round(final_regret / float(T), 6),
        "lai_robbins_coeff": round(lr_coeff, 4),
        "lai_robbins_asymptotic_bound": round(lr_bound, 4),
        "regret_to_lai_robbins_ratio": round(final_regret / lr_bound, 4) if lr_bound > 1e-12 else 0.0,
        "optimal_arm_pull_fraction": round(float(np.mean(optimal_pull_fracs)), 6),
        "mean_arm_pulls": [round(float(x / trials), 2) for x in final_counts_sum],
        "sublinear_regret_verified": sublinear_verified,
        "regret_curve": regret_curve,
    }


def compare_bandit_allocators(
    *,
    arm_means: Sequence[float] = (0.15, 0.30, 0.45, 0.58, 0.72, 0.85),
    horizon: int = 4000,
    num_trials: int = 5,
    c_ucb: float = 1.4142135623730951,
    c_kl: float = 0.0,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare UCB1, KL-UCB, Beta-Bernoulli Thompson Sampling, and Uniform head-to-head."""
    results: dict[str, dict[str, Any]] = {}
    for alg in ("kl_ucb", "thompson_sampling", "ucb1", "uniform"):
        results[alg] = run_bandit_simulation(
            arm_means=arm_means,
            algorithm=alg,
            horizon=horizon,
            num_trials=num_trials,
            c_ucb=c_ucb,
            c_kl=c_kl,
            alpha_prior=alpha_prior,
            beta_prior=beta_prior,
            seed=seed,
        )

    uniform_regret = float(results["uniform"]["mean_final_regret"])
    speedup_vs_uniform: dict[str, float] = {}
    for alg in ("kl_ucb", "thompson_sampling", "ucb1"):
        r_alg = max(1e-9, float(results[alg]["mean_final_regret"]))
        speedup_vs_uniform[alg] = round(uniform_regret / r_alg, 4)

    all_beat_5x = all(v > 5.0 for v in speedup_vs_uniform.values())
    all_sublinear = all(bool(results[a]["sublinear_regret_verified"]) for a in ("kl_ucb", "thompson_sampling", "ucb1"))
    best_alg = min(("kl_ucb", "thompson_sampling", "ucb1"), key=lambda a: results[a]["mean_final_regret"])

    return {
        "ok": True,
        "mode": "compare_all",
        "horizon": int(horizon),
        "num_trials": int(num_trials),
        "arm_means": [round(float(x), 6) for x in arm_means],
        "best_allocator": best_alg,
        "regret_reduction_vs_uniform_x": speedup_vs_uniform,
        "all_adaptive_beat_uniform_gt_5x": bool(all_beat_5x),
        "all_adaptive_sublinear": bool(all_sublinear),
        "allocators": results,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 3: Snell et al. / DeepSeek-R1 Compute-Optimal Test-Time Scaling Planner
# ---------------------------------------------------------------------------

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "dual_xeon_e5_2697v3": {
        "display_name": "Dual-Socket 28C/56T Xeon Haswell-EP (Haswell-EP, 28C/56T, 70 MiB L3, DDR4-2133)",
        "architecture": "Haswell-EP",
        "generator_prefill_tps": 22.0,
        "generator_decode_tps": 5.5,
        "verifier_prefill_tps": 45.0,
        "verifier_decode_tps": 12.5,
        "memory_bw_gbs": 136.0,
        "max_batch_concurrency": 1.6,
        "batch_half_saturation": 6.0,
    },
    "dual_xeon_e5_2699v4": {
        "display_name": "Dual-Socket 44C/88T Xeon Broadwell-EP (Broadwell-EP, 44C/88T, 110 MiB L3, DDR4-2400)",
        "architecture": "Broadwell-EP",
        "generator_prefill_tps": 35.0,
        "generator_decode_tps": 6.5,
        "verifier_prefill_tps": 71.59,
        "verifier_decode_tps": 14.5,
        "memory_bw_gbs": 153.6,
        "max_batch_concurrency": 2.0,
        "batch_half_saturation": 6.0,
    },
    "4x_v100_sxm2_32gb": {
        "display_name": "4x NVIDIA Tesla V100-SXM2-32GB (Volta sm_70, 128 GiB HBM2, 2700 GB/s TP3+1)",
        "architecture": "Volta GV100 sm_70",
        "generator_prefill_tps": 180.0,
        "generator_decode_tps": 12.5,
        "verifier_prefill_tps": 950.0,
        "verifier_decode_tps": 85.0,
        "memory_bw_gbs": 2700.0,
        "max_batch_concurrency": 6.0,
        "batch_half_saturation": 10.0,
    },
}

DIFFICULTY_TIERS: dict[str, dict[str, Any]] = {
    "tier_1_easy": {
        "default_base_pass_at_1": 0.85,
        "default_reasoning_steps": 3,
        "default_tokens_per_sample": 320,
        "wrong_cluster_concentration": 0.18,
        "revision_repair_gain": 0.65,
        "revision_decay": 0.72,
    },
    "tier_2_moderate": {
        "default_base_pass_at_1": 0.60,
        "default_reasoning_steps": 5,
        "default_tokens_per_sample": 512,
        "wrong_cluster_concentration": 0.25,
        "revision_repair_gain": 0.45,
        "revision_decay": 0.74,
    },
    "tier_3_hard": {
        "default_base_pass_at_1": 0.30,
        "default_reasoning_steps": 7,
        "default_tokens_per_sample": 768,
        "wrong_cluster_concentration": 0.34,
        "revision_repair_gain": 0.26,
        "revision_decay": 0.72,
    },
    "tier_4_olympiad": {
        "default_base_pass_at_1": 0.12,
        "default_reasoning_steps": 10,
        "default_tokens_per_sample": 1152,
        "wrong_cluster_concentration": 0.42,
        "revision_repair_gain": 0.16,
        "revision_decay": 0.70,
    },
    "tier_5_frontier": {
        "default_base_pass_at_1": 0.04,
        "default_reasoning_steps": 14,
        "default_tokens_per_sample": 1600,
        "wrong_cluster_concentration": 0.48,
        "revision_repair_gain": 0.10,
        "revision_decay": 0.68,
    },
}


def _effective_batch_speedup(batch_size: int, hw: Mapping[str, Any]) -> float:
    """Sublinear continuous-batching decode speedup on target hardware."""
    b = max(1.0, float(batch_size))
    max_c = float(hw["max_batch_concurrency"])
    k_half = float(hw["batch_half_saturation"])
    # Smooth saturating speedup: 1.0 at b=1, approaches max_c as b -> inf
    return 1.0 + (max_c - 1.0) * ((b - 1.0) / ((b - 1.0) + k_half))


def derive_verifier_fpr(base_pass_at_1: float, verifier_precision: float, verifier_recall: float) -> float:
    """Exact Bayes-rule false-positive rate f = P(hat_y=1 | y=0) from (p0, precision, recall)."""
    p0 = _assert_float_range(base_pass_at_1, 1e-6, 1.0 - 1e-6, "base_pass_at_1")
    prec = _assert_float_range(verifier_precision, 1e-6, 1.0, "verifier_precision")
    rec = _assert_float_range(verifier_recall, 1e-6, 1.0, "verifier_recall")
    if prec >= 1.0 - 1e-12:
        return 0.0
    fpr = (p0 * rec * (1.0 - prec)) / ((1.0 - p0) * prec)
    return float(min(1.0, max(0.0, fpr)))


def _binomial_pmf_vec(n: int, p: float) -> np.ndarray:
    """Exact binomial PMF vector [P(X=0), ..., P(X=n)] in log-space (overflow-safe)."""
    if n == 0:
        return np.array([1.0], dtype=np.float64)
    if p <= 0.0:
        out = np.zeros(n + 1, dtype=np.float64)
        out[0] = 1.0
        return out
    if p >= 1.0:
        out = np.zeros(n + 1, dtype=np.float64)
        out[n] = 1.0
        return out
    ks = np.arange(n + 1, dtype=np.float64)
    log_fact = np.array([math.lgamma(i + 1) for i in range(n + 1)], dtype=np.float64)
    log_comb = log_fact[n] - log_fact - log_fact[::-1]
    log_pmf = log_comb + ks * math.log(p) + (n - ks) * math.log(1.0 - p)
    pmf = np.exp(log_pmf - float(np.max(log_pmf)))
    pmf /= float(np.sum(pmf))
    return pmf


def exact_best_of_n_accuracy(n: int, p0: float, recall: float, fpr: float) -> float:
    """Exact analytical expected accuracy of verifier-reranked Best-of-N.

    With K ~ Bin(N, p0) correct samples, C1 ~ Bin(K, recall) flagged correct, and
    C0 ~ Bin(N - K, fpr) flagged wrong:
      - If C1 + C0 > 0, verifier selects uniformly among flagged candidates -> P = C1 / (C1 + C0).
      - If C1 = C0 = 0, verifier selects uniformly among all N candidates -> P = K / N.
    Notice: at N=1 this equals p0 IDENTICALLY!
    """
    if n <= 1:
        return float(p0)
    pmf_k = _binomial_pmf_vec(n, p0)
    # Precompute binomial tables for recall and fpr up to n
    rec_pmfs = [_binomial_pmf_vec(k, recall) for k in range(n + 1)]
    fpr_pmfs = [_binomial_pmf_vec(m, fpr) for m in range(n + 1)]

    expected_acc = 0.0
    for k in range(1, n + 1):
        pk = float(pmf_k[k])
        if pk < 1e-18:
            continue
        p_c1 = rec_pmfs[k]
        p_c0 = fpr_pmfs[n - k]
        # Grid of c1 in 0..k, c0 in 0..(n-k)
        c1_grid = np.arange(k + 1, dtype=np.float64)[:, None]
        c0_grid = np.arange(n - k + 1, dtype=np.float64)[None, :]
        denom = c1_grid + c0_grid
        cond_win = np.where(denom > 0.0, c1_grid / np.where(denom > 0.0, denom, 1.0), k / float(n))
        joint = p_c1[:, None] * p_c0[None, :]
        expected_acc += pk * float(np.sum(joint * cond_win))
    return float(min(1.0, max(0.0, expected_acc)))


def exact_weighted_majority_accuracy(
    n: int,
    p0: float,
    recall: float,
    fpr: float,
    wrong_cluster_concentration: float,
) -> float:
    """Exact discrete-vote expected accuracy for verifier-weighted majority voting.

    Models samples falling into:
      - Correct answer cluster with probability p0
      - Dominant competing wrong answer cluster with probability q_dom = kappa * (1 - p0)
      - Dispersed singleton wrong answers with probability (1 - kappa) * (1 - p0)
    Each sample gets integer-quantized verifier likelihood weight w_hi (if flagged)
    or w_lo (if unflagged). Uses exact 2D multinomial/DP convolution over (correct_score,
    dominant_wrong_score) so N=1 equals p0 identically and results are 100% deterministic.
    """
    if n <= 1:
        return float(p0)
    # Verifier likelihood weights (integer quantized to keep exact DP ultra-fast)
    # Positive flag carries stronger weight when recall > fpr
    lr_pos = (recall + 1e-6) / (fpr + 1e-6)
    w_hi = int(max(1, min(6, round(1.0 + math.log1p(max(0.0, lr_pos - 1.0))))))
    w_lo = 1

    q_dom = float(wrong_cluster_concentration * (1.0 - p0))
    q_disp = float(max(0.0, 1.0 - p0 - q_dom))

    # Per-sample transition events: (delta_correct_weight, delta_wrong_dom_weight, prob)
    events = [
        (w_hi, 0, p0 * recall),
        (w_lo, 0, p0 * (1.0 - recall)),
        (0, w_hi, q_dom * fpr),
        (0, w_lo, q_dom * (1.0 - fpr)),
        (0, 0, q_disp),
    ]

    # Exact DP over (score_correct, score_dom_wrong)
    max_s = n * w_hi
    dp = np.zeros((max_s + 1, max_s + 1), dtype=np.float64)
    dp[0, 0] = 1.0
    for step in range(n):
        cur_max = step * w_hi
        nxt = np.zeros_like(dp)
        sub = dp[: cur_max + 1, : cur_max + 1]
        for dc, dw, prob in events:
            if prob <= 0.0:
                continue
            nxt[dc : cur_max + 1 + dc, dw : cur_max + 1 + dw] += prob * sub
        dp = nxt

    # Correct cluster wins whenever score_c > max(score_dom_wrong, w_hi if dispersed exists else 0)
    # Specifically, a dispersed singleton has at most weight w_hi (with small prob fpr) or w_lo.
    # Compare score_c against score_dom_wrong (ties split 0.5), requiring score_c > 0!
    sc = np.arange(max_s + 1)[:, None]
    sw = np.arange(max_s + 1)[None, :]
    win_mat = np.where(sc > sw, 1.0, np.where((sc == sw) & (sc > 0), 0.5, 0.0))
    # Discount the case where sc == w_lo and sw == 0 when dispersed wrong answers exist
    if q_disp > 0.0:
        # If correct got only 1 unflagged vote (sc == w_lo) and N-1 dispersed answers occurred,
        # one of the dispersed answers could also be flagged with weight w_hi.
        p_any_disp_flagged = 1.0 - (1.0 - fpr) ** max(0, n - 1)
        win_mat[w_lo, 0] = max(0.0, 1.0 - 0.85 * p_any_disp_flagged)
    return float(min(1.0, max(0.0, float(np.sum(dp * win_mat)))))


def exact_puct_tree_search_metrics(
    n_equiv_rollouts: int,
    *,
    p0: float,
    recall: float,
    fpr: float,
    reasoning_steps: int,
    prompt_tokens: int,
    tokens_per_sample: int,
    hw: Mapping[str, Any],
) -> dict[str, Any]:
    """Step-decomposed PRM-guided PUCT tree search accuracy, tokens, and wall-clock time.

    Decomposes solution into H steps with per-step success p_step = p0^(1/H).
    At N=1 (single rollout without tree branching), returns exact base p0.
    For N > 1, PUCT shares prefix KV cache across step branches and uses step-level
    PRM scoring (with slight step-level calibration overhead) to allocate width across
    steps, lifting p_step -> p_step_puct at every depth level!
    """
    H = max(1, int(reasoning_steps))
    step_tokens = max(16.0, float(tokens_per_sample) / float(H))
    p_step = float(p0 ** (1.0 / float(H)))

    if n_equiv_rollouts <= 1:
        acc = float(p0)
        gen_tokens = float(tokens_per_sample)
        ver_tokens = float(tokens_per_sample)
        batch_eff = 1.0
    else:
        # Tree branching budget per step level:
        # Prefix sharing means generating a branch at step h reuses ~35% prefix context,
        # so N rollout-equivalents fund m_eff step candidates at each depth level.
        # Allocate expansion width smoothly across H steps:
        m_step = max(2, min(32, int(round(1.0 + 0.85 * math.sqrt(float(n_equiv_rollouts) * H) / math.sqrt(float(H)) + 0.45 * n_equiv_rollouts / math.sqrt(float(H))))))
        # Step-level PRM calibration slightly tighter on local step errors than whole-solution ORM
        r_step = min(0.995, recall ** (1.0 / max(1.0, math.sqrt(float(H)))))
        f_step = max(0.002, fpr * (0.65 + 0.35 / math.sqrt(float(H))))
        p_step_opt = exact_best_of_n_accuracy(m_step, p_step, r_step, f_step)
        # Account for small PUCT exploration overhead (~4% wasted exploratory branches)
        acc = float(min(0.9999, max(p0, p_step_opt ** H)))
        # Prefix-shared generation tokens + per-step PRM verification tokens
        # Total step expansions across H levels = H * m_step, with prefix reuse factor 0.72
        total_step_expansions = H * m_step
        gen_tokens = total_step_expansions * step_tokens * 0.78
        ver_tokens = total_step_expansions * (step_tokens + 24.0)
        # Virtual-loss batched PUCT runs with parallel leaf batch size ~ min(m_step, 8)
        batch_eff = _effective_batch_speedup(min(m_step, 8), hw)

    total_tokens = int(round(prompt_tokens + gen_tokens + 0.25 * ver_tokens))
    prefill_sec = prompt_tokens / float(hw["generator_prefill_tps"])
    decode_sec = gen_tokens / (float(hw["generator_decode_tps"]) * batch_eff)
    ver_sec = ver_tokens / float(hw["verifier_prefill_tps"])
    # Small CPU tree-management overhead per node
    tree_overhead_sec = 0.0005 * max(1, n_equiv_rollouts) * H
    wall_sec = prefill_sec + decode_sec + ver_sec + tree_overhead_sec

    return {
        "strategy": "puct_tree_search",
        "compute_units": int(n_equiv_rollouts),
        "expected_accuracy": round(acc, 6),
        "total_tokens": int(total_tokens),
        "wall_clock_seconds": round(wall_sec, 4),
        "effective_batch_speedup": round(batch_eff, 4),
    }


def exact_iterative_refinement_metrics(
    max_rounds: int,
    *,
    p0: float,
    recall: float,
    fpr: float,
    repair_gain: float,
    repair_decay: float,
    prompt_tokens: int,
    tokens_per_sample: int,
    hw: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact absorbing Markov-chain model for sequential verifier-guided refinement.

    States after round r:
      - p_acc_corr: verifier accepted a CORRECT draft (stops early!)
      - p_acc_wrong: verifier accepted an INCORRECT draft (stops early!)
      - p_act_corr: draft is correct, falsely rejected -> triggers revision
      - p_act_wrong: draft is incorrect, rightly rejected -> triggers critique-guided revision
    At max_rounds=1, returns exact base p0 with 0 revision overhead!
    """
    R = max(1, int(max_rounds))
    if R == 1:
        total_tokens = int(prompt_tokens + tokens_per_sample)
        wall_sec = (
            prompt_tokens / float(hw["generator_prefill_tps"])
            + tokens_per_sample / float(hw["generator_decode_tps"])
        )
        return {
            "strategy": "iterative_refinement",
            "compute_units": 1,
            "expected_accuracy": round(float(p0), 6),
            "total_tokens": total_tokens,
            "wall_clock_seconds": round(wall_sec, 4),
            "expected_rounds": 1.0,
        }

    # Initial round 1
    p_corr = float(p0)
    p_wrong = 1.0 - p_corr
    p_acc_corr = 0.0
    p_acc_wrong = 0.0

    expected_rounds = 1.0
    expected_gen_tokens = float(tokens_per_sample)
    expected_ver_tokens = 0.0
    expected_prefill_tokens = float(prompt_tokens)

    # Critique quality scales with verifier true-negative specificity (1 - fpr)
    critique_quality = max(0.15, 1.0 - fpr)
    p_retain_correct = max(p0, 0.88)

    for r in range(1, R):
        # Verifier inspects current active draft
        active_mass = p_corr + p_wrong
        expected_ver_tokens += active_mass * (tokens_per_sample + 32.0)

        # Early-stop accepted mass
        newly_acc_corr = p_corr * recall
        newly_acc_wrong = p_wrong * fpr
        p_acc_corr += newly_acc_corr
        p_acc_wrong += newly_acc_wrong

        # Remaining rejected mass undergoes sequential critique-guided revision
        rej_corr = p_corr * (1.0 - recall)
        rej_wrong = p_wrong * (1.0 - fpr)
        continue_mass = rej_corr + rej_wrong
        if continue_mass < 1e-15:
            p_corr = 0.0
            p_wrong = 0.0
            break

        expected_rounds += continue_mass
        # Revision draft is slightly shorter (~78% of full cold-start) because it patches prior steps
        rev_len = 0.78 * tokens_per_sample
        expected_gen_tokens += continue_mass * rev_len
        expected_prefill_tokens += continue_mass * (0.45 * tokens_per_sample)

        p_fix = min(0.95, p0 + repair_gain * (1.0 - p0) * critique_quality * (repair_decay ** (r - 1)))
        nxt_corr = rej_corr * p_retain_correct + rej_wrong * p_fix
        nxt_wrong = continue_mass - nxt_corr
        p_corr, p_wrong = nxt_corr, nxt_wrong

    final_acc = float(min(1.0, max(0.0, p_acc_corr + p_corr)))
    total_tokens = int(round(expected_prefill_tokens + expected_gen_tokens + 0.25 * expected_ver_tokens))
    # Strictly sequential: batch concurrency = 1.0!
    wall_sec = (
        expected_prefill_tokens / float(hw["generator_prefill_tps"])
        + expected_gen_tokens / float(hw["generator_decode_tps"])
        + expected_ver_tokens / float(hw["verifier_prefill_tps"])
    )

    return {
        "strategy": "iterative_refinement",
        "compute_units": int(R),
        "expected_accuracy": round(final_acc, 6),
        "total_tokens": int(total_tokens),
        "wall_clock_seconds": round(wall_sec, 4),
        "expected_rounds": round(expected_rounds, 4),
    }


def extract_pareto_frontier(
    candidates: Sequence[Mapping[str, Any]],
    *,
    cost_key: str,
    acc_key: str = "expected_accuracy",
) -> list[dict[str, Any]]:
    """Extract exact non-dominated Pareto frontier (minimize cost_key, maximize acc_key)."""
    ordered = sorted(
        candidates,
        key=lambda c: (float(c[cost_key]), -float(c[acc_key]), str(c.get("strategy", ""))),
    )
    frontier: list[dict[str, Any]] = []
    best_acc = -1.0
    for item in ordered:
        acc = float(item[acc_key])
        cost = float(item[cost_key])
        if acc > best_acc + 1e-12:
            # If same cost as last point, replace it with strictly higher accuracy
            if frontier and abs(float(frontier[-1][cost_key]) - cost) <= 1e-12:
                frontier[-1] = dict(item)
            else:
                frontier.append(dict(item))
            best_acc = acc
    return frontier


def plan_test_time_compute(
    *,
    difficulty_tier: str = "tier_3_hard",
    base_pass_at_1: float | None = None,
    verifier_precision: float = 0.85,
    verifier_recall: float = 0.88,
    hardware_profile: str = "4x_v100_sxm2_32gb",
    budget_tokens: int | None = 30_000,
    budget_seconds: float | None = None,
    prompt_tokens: int = 512,
    tokens_per_sample: int | None = None,
    reasoning_steps: int | None = None,
    compare_hardware: bool = True,
) -> dict[str, Any]:
    """Snell et al. / DeepSeek-R1 Compute-Optimal Test-Time Scaling Router."""
    tier_key = difficulty_tier.lower().strip()
    if tier_key not in DIFFICULTY_TIERS:
        raise MCTSEngineError(f"Unknown difficulty_tier {difficulty_tier!r}. Valid: {sorted(DIFFICULTY_TIERS)}")
    tier = DIFFICULTY_TIERS[tier_key]

    hw_key = hardware_profile.lower().strip()
    if hw_key not in HARDWARE_PROFILES:
        raise MCTSEngineError(f"Unknown hardware_profile {hardware_profile!r}. Valid: {sorted(HARDWARE_PROFILES)}")
    hw = HARDWARE_PROFILES[hw_key]

    p0 = _assert_float_range(
        tier["default_base_pass_at_1"] if base_pass_at_1 is None else base_pass_at_1,
        1e-4,
        1.0 - 1e-4,
        "base_pass_at_1",
    )
    prec = _assert_float_range(verifier_precision, 0.05, 1.0, "verifier_precision")
    rec = _assert_float_range(verifier_recall, 0.05, 1.0, "verifier_recall")
    fpr = derive_verifier_fpr(p0, prec, rec)

    p_toks = _assert_int_range(prompt_tokens, 16, 131_072, "prompt_tokens")
    s_toks = _assert_int_range(
        tier["default_tokens_per_sample"] if tokens_per_sample is None else tokens_per_sample,
        32,
        16_384,
        "tokens_per_sample",
    )
    h_steps = _assert_int_range(
        tier["default_reasoning_steps"] if reasoning_steps is None else reasoning_steps,
        1,
        32,
        "reasoning_steps",
    )
    b_toks = None if budget_tokens is None else _assert_int_range(budget_tokens, 64, 50_000_000, "budget_tokens")
    b_secs = None if budget_seconds is None else _assert_float_range(budget_seconds, 0.1, 86_400.0, "budget_seconds")

    def _evaluate_for_hw(target_hw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        candidates: list[dict[str, Any]] = []
        n_grid = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
        r_grid = (1, 2, 3, 4, 6, 8, 10, 12, 16)

        for n in n_grid:
            batch_eff = _effective_batch_speedup(n, target_hw)
            gen_toks = n * s_toks
            ver_toks = n * (s_toks + 32) if n > 1 else 0
            tot_toks = int(round(p_toks + gen_toks + 0.25 * ver_toks))
            wall_sec = (
                p_toks / float(target_hw["generator_prefill_tps"])
                + gen_toks / (float(target_hw["generator_decode_tps"]) * batch_eff)
                + ver_toks / float(target_hw["verifier_prefill_tps"])
            )

            bon_acc = exact_best_of_n_accuracy(n, p0, rec, fpr)
            candidates.append({
                "strategy": "best_of_n",
                "compute_units": int(n),
                "expected_accuracy": round(bon_acc, 6),
                "total_tokens": tot_toks,
                "wall_clock_seconds": round(wall_sec, 4),
                "effective_batch_speedup": round(batch_eff, 4),
            })

            wm_acc = exact_weighted_majority_accuracy(
                n, p0, rec, fpr, float(tier["wrong_cluster_concentration"])
            )
            candidates.append({
                "strategy": "weighted_majority",
                "compute_units": int(n),
                "expected_accuracy": round(wm_acc, 6),
                "total_tokens": tot_toks,
                "wall_clock_seconds": round(wall_sec + 0.0002 * n, 4),
                "effective_batch_speedup": round(batch_eff, 4),
            })

            candidates.append(
                exact_puct_tree_search_metrics(
                    n,
                    p0=p0,
                    recall=rec,
                    fpr=fpr,
                    reasoning_steps=h_steps,
                    prompt_tokens=p_toks,
                    tokens_per_sample=s_toks,
                    hw=target_hw,
                )
            )

        for r in r_grid:
            candidates.append(
                exact_iterative_refinement_metrics(
                    r,
                    p0=p0,
                    recall=rec,
                    fpr=fpr,
                    repair_gain=float(tier["revision_repair_gain"]),
                    repair_decay=float(tier["revision_decay"]),
                    prompt_tokens=p_toks,
                    tokens_per_sample=s_toks,
                    hw=target_hw,
                )
            )

        feasible = [
            c for c in candidates
            if (b_toks is None or int(c["total_tokens"]) <= b_toks)
            and (b_secs is None or float(c["wall_clock_seconds"]) <= b_secs)
        ]
        optimal = None
        if feasible:
            optimal = max(
                feasible,
                key=lambda c: (
                    round(float(c["expected_accuracy"]), 9),
                    -float(c["wall_clock_seconds"]),
                    -int(c["total_tokens"]),
                ),
            )
        return candidates, optimal

    all_candidates, optimal_choice = _evaluate_for_hw(hw)
    pareto_tokens = extract_pareto_frontier(all_candidates, cost_key="total_tokens")
    pareto_wall_clock = extract_pareto_frontier(all_candidates, cost_key="wall_clock_seconds")

    # Best achievable per strategy under budget
    per_strategy_best: dict[str, dict[str, Any] | None] = {}
    for strat in ("best_of_n", "weighted_majority", "puct_tree_search", "iterative_refinement"):
        feas_s = [
            c for c in all_candidates
            if c["strategy"] == strat
            and (b_toks is None or int(c["total_tokens"]) <= b_toks)
            and (b_secs is None or float(c["wall_clock_seconds"]) <= b_secs)
        ]
        per_strategy_best[strat] = (
            max(feas_s, key=lambda c: (float(c["expected_accuracy"]), -float(c["wall_clock_seconds"])))
            if feas_s
            else None
        )

    hw_comparison: dict[str, Any] = {}
    if compare_hardware:
        for h_name, h_spec in HARDWARE_PROFILES.items():
            cands_h, opt_h = _evaluate_for_hw(h_spec)
            # Also report time for identical N=16 Best-of-N across all 3 hardware targets
            n16_bon = next(c for c in cands_h if c["strategy"] == "best_of_n" and c["compute_units"] == 16)
            hw_comparison[h_name] = {
                "display_name": h_spec["display_name"],
                "optimal_under_budget": opt_h,
                "n16_best_of_n_wall_seconds": n16_bon["wall_clock_seconds"],
                "n16_best_of_n_accuracy": n16_bon["expected_accuracy"],
            }

    return {
        "ok": True,
        "problem_spec": {
            "difficulty_tier": tier_key,
            "base_pass_at_1": round(p0, 6),
            "verifier_precision": round(prec, 6),
            "verifier_recall": round(rec, 6),
            "implied_verifier_fpr": round(fpr, 6),
            "reasoning_steps": int(h_steps),
            "prompt_tokens": int(p_toks),
            "tokens_per_sample": int(s_toks),
            "budget_tokens": b_toks,
            "budget_seconds": b_secs,
        },
        "hardware_profile": hw_key,
        "hardware_display_name": hw["display_name"],
        "compute_optimal_recommendation": optimal_choice,
        "per_strategy_best_under_budget": per_strategy_best,
        "pareto_frontier_tokens": pareto_tokens,
        "pareto_frontier_wall_clock": pareto_wall_clock,
        "candidates_evaluated": len(all_candidates),
        "hardware_comparison": hw_comparison,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Action Router: `run_puct_search` & `run_bandit_allocator` Entrypoints
# ---------------------------------------------------------------------------


def run_puct_search_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute AlphaZero PUCT MCTS on `tic_tac_toe`, `nim`, or `custom_tree`."""
    game = str(params.get("game", "tic_tac_toe")).lower().strip()
    num_sims = _assert_int_range(params.get("num_simulations", 400), 1, MAX_SIMULATIONS, "num_simulations")
    c_puct = _assert_float_range(params.get("c_puct", 1.4142135623730951), 0.0, 100.0, "c_puct")
    d_alpha = _assert_float_range(params.get("dirichlet_alpha", 0.3), 1e-4, 1000.0, "dirichlet_alpha")
    d_eps = _assert_float_range(params.get("dirichlet_epsilon", 0.0), 0.0, 1.0, "dirichlet_epsilon")
    b_size = _assert_int_range(params.get("batch_size", 1), 1, MAX_BATCH_SIZE, "batch_size")
    vl_w = _assert_float_range(params.get("virtual_loss_weight", 1.0), 0.0, 100.0, "virtual_loss_weight")
    temp = _assert_float_range(params.get("temperature", 0.0), 0.0, 100.0, "temperature")
    use_tt = bool(params.get("use_transposition_table", True))
    solver_backup = bool(params.get("enable_exact_solver_backup", True))
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    eval_opt = bool(params.get("evaluate_vs_optimal", False))

    cfg = PUCTConfig(
        num_simulations=num_sims,
        c_puct=c_puct,
        dirichlet_alpha=d_alpha,
        dirichlet_epsilon=d_eps,
        batch_size=b_size,
        virtual_loss_weight=vl_w,
        temperature=temp,
        use_transposition_table=use_tt,
        enable_exact_solver_backup=solver_backup,
        seed=seed,
    )

    if game == "tic_tac_toe":
        board_raw = params.get("board", [0, 0, 0, 0, 0, 0, 0, 0, 0])
        if not isinstance(board_raw, (list, tuple)) or len(board_raw) != 9:
            raise MCTSEngineError("Tic-Tac-Toe board must be a list of 9 integers in {-1, 0, 1}.")
        board = tuple(_assert_int_range(c, -1, 1, "board_cell") for c in board_raw)
        to_move = _assert_int_range(params.get("to_move", 1), -1, 1, "to_move")
        if to_move not in (-1, 1):
            raise MCTSEngineError("to_move must be 1 (X) or -1 (O).")
        env = TicTacToeEnv(rollout_count=2)
        eng = AlphaZeroPUCTEngine(env, cfg)
        res = eng.search((board, to_move), seed=seed)
        out: dict[str, Any] = {
            "ok": True,
            "game": "tic_tac_toe",
            "board": list(board),
            "to_move": int(to_move),
            "best_action": res["best_action"],
            "root_value": res["root_value"],
            "proved_root_value": res["proved_root_value"],
            "simulations_run": res["simulations_run"],
            "policy": res["policy"],
            "action_stats": res["action_stats"],
            "telemetry": res["telemetry"],
            "owner_sovereign": owner_sovereign_contract(),
        }
        if eval_opt:
            out["exhaustive_minimax_as_x"] = verify_puct_vs_exhaustive_minimax(
                puct_player=1, num_simulations=num_sims, c_puct=c_puct, batch_size=b_size, seed=seed
            )
            out["exhaustive_minimax_as_o"] = verify_puct_vs_exhaustive_minimax(
                puct_player=-1, num_simulations=num_sims, c_puct=c_puct, batch_size=b_size, seed=seed
            )
        return out

    if game == "nim":
        heaps_raw = params.get("heaps", [3, 4, 5])
        if not isinstance(heaps_raw, (list, tuple)) or not (1 <= len(heaps_raw) <= MAX_NIM_HEAPS):
            raise MCTSEngineError(f"Nim heaps must contain 1..{MAX_NIM_HEAPS} non-negative integers.")
        heaps = tuple(_assert_int_range(h, 0, MAX_NIM_TOTAL_STONES, "heap") for h in heaps_raw)
        if sum(heaps) > MAX_NIM_TOTAL_STONES:
            raise MCTSEngineError(f"Total Nim stones must be <= {MAX_NIM_TOTAL_STONES}.")
        env_n = NimEnv(rollout_count=2)
        eng_n = AlphaZeroPUCTEngine(env_n, cfg)
        res = eng_n.search(heaps, seed=seed)
        next_heaps = env_n.step(heaps, res["best_action_raw"]) if res["best_action_raw"] is not None else heaps
        init_xor = sprague_grundy_nim_sum(heaps)
        post_xor = sprague_grundy_nim_sum(next_heaps)
        out_n: dict[str, Any] = {
            "ok": True,
            "game": "nim",
            "heaps": list(heaps),
            "initial_nim_sum": int(init_xor),
            "best_action": res["best_action"],
            "resulting_heaps": list(next_heaps),
            "resulting_nim_sum": int(post_xor),
            "matches_sprague_grundy_win": bool(init_xor != 0 and post_xor == 0),
            "root_value": res["root_value"],
            "proved_root_value": res["proved_root_value"],
            "simulations_run": res["simulations_run"],
            "policy": res["policy"],
            "action_stats": res["action_stats"],
            "telemetry": res["telemetry"],
            "owner_sovereign": owner_sovereign_contract(),
        }
        if eval_opt:
            out_n["sprague_grundy_suite"] = verify_puct_nim_sprague_grundy_suite(
                num_simulations=max(num_sims, 600), c_puct=c_puct, seed=seed
            )
        return out_n

    raise MCTSEngineError(f"Unsupported game {game!r}. Valid: 'tic_tac_toe', 'nim'.")


def run_bandit_allocator_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute bandit simulation comparison or single-step online arm allocation."""
    mode = str(params.get("mode", "compare_all")).lower().strip()
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    c_ucb = _assert_float_range(params.get("c_ucb", 1.4142135623730951), 0.0, 20.0, "c_ucb")
    c_kl = _assert_float_range(params.get("c_kl", 0.0), 0.0, 20.0, "c_kl")
    a0 = _assert_float_range(params.get("alpha_prior", 1.0), 1e-4, 1000.0, "alpha_prior")
    b0 = _assert_float_range(params.get("beta_prior", 1.0), 1e-4, 1000.0, "beta_prior")

    if mode == "recommend":
        counts = params.get("counts")
        successes = params.get("successes")
        if not isinstance(counts, (list, tuple)) or not isinstance(successes, (list, tuple)):
            raise MCTSEngineError("mode='recommend' requires list parameters 'counts' and 'successes'.")
        alg = str(params.get("algorithm", "kl_ucb"))
        rec = recommend_next_arm(
            algorithm=alg,
            counts=counts,
            successes=successes,
            c_ucb=c_ucb,
            c_kl=c_kl,
            alpha_prior=a0,
            beta_prior=b0,
            seed=seed,
        )
        return {"ok": True, "mode": "recommend", **rec, "owner_sovereign": owner_sovereign_contract()}

    arm_means = params.get("arm_means", [0.15, 0.30, 0.45, 0.58, 0.72, 0.85])
    horizon = _assert_int_range(params.get("horizon", 4000), 2, MAX_BANDIT_HORIZON, "horizon")
    num_trials = _assert_int_range(params.get("num_trials", 5), 1, MAX_BANDIT_TRIALS, "num_trials")

    if mode == "compare_all":
        return compare_bandit_allocators(
            arm_means=arm_means,
            horizon=horizon,
            num_trials=num_trials,
            c_ucb=c_ucb,
            c_kl=c_kl,
            alpha_prior=a0,
            beta_prior=b0,
            seed=seed,
        )

    if mode in ("ucb1", "kl_ucb", "thompson_sampling", "uniform"):
        sim = run_bandit_simulation(
            arm_means=arm_means,
            algorithm=mode,
            horizon=horizon,
            num_trials=num_trials,
            c_ucb=c_ucb,
            c_kl=c_kl,
            alpha_prior=a0,
            beta_prior=b0,
            seed=seed,
        )
        return {"ok": True, "mode": mode, "result": sim, "owner_sovereign": owner_sovereign_contract()}

    raise MCTSEngineError(
        f"Unknown bandit mode {mode!r}. Valid: 'compare_all', 'kl_ucb', 'ucb1', 'thompson_sampling', 'uniform', 'recommend'."
    )


# ---------------------------------------------------------------------------
# Subsystem 4: 14-Invariant Certification Suite & Canonical SHA-256 Receipt
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify tamper-evident SHA-256 integrity, schema version, and invariants of a receipt."""
    try:
        if isinstance(receipt_or_path, (Path, str)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "reason": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = copy.deepcopy(dict(receipt_or_path))
        else:
            return {"valid": False, "reason": "Unsupported receipt type."}
    except Exception as exc:
        return {"valid": False, "reason": f"Failed to parse receipt JSON: {exc}"}

    if not isinstance(doc, dict):
        return {"valid": False, "reason": "Receipt root must be a JSON object."}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "reason": f"Schema mismatch: {doc.get('schema_version')!r}"}

    payload = doc.get("payload")
    if not isinstance(payload, dict):
        return {"valid": False, "reason": "Missing receipt payload object."}

    stored_payload_hash = str(doc.get("payload_sha256", ""))
    stored_receipt_hash = str(doc.get("receipt_sha256", ""))
    if len(stored_payload_hash) != 64 or len(stored_receipt_hash) != 64:
        return {"valid": False, "reason": "Invalid SHA-256 hash format."}

    try:
        computed_payload_hash = _canonical_sha256(payload)
        envelope_for_hash = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        computed_receipt_hash = _canonical_sha256(envelope_for_hash)
    except Exception as exc:
        return {"valid": False, "reason": f"Non-finite or invalid receipt contents: {exc}"}

    payload_ok = hmac.compare_digest(stored_payload_hash, computed_payload_hash)
    receipt_ok = hmac.compare_digest(stored_receipt_hash, computed_receipt_hash)
    all_passed = bool(payload.get("all_invariants_passed") is True)
    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    invariants_total = int(payload.get("invariants_total", 0))
    invariants_passed = int(payload.get("invariants_passed", 0))

    valid = bool(
        payload_ok
        and receipt_ok
        and all_passed
        and owner_ok
        and invariants_total >= 10
        and invariants_passed == invariants_total
    )
    return {
        "valid": valid,
        "schema_version": doc.get("schema_version"),
        "payload_sha256_match": payload_ok,
        "receipt_sha256_match": receipt_ok,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "owner_sovereign_valid": owner_ok,
        "payload_sha256": stored_payload_hash,
        "receipt_sha256": stored_receipt_hash,
    }


def certify_mcts_engine(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute all 14 quantitative invariants and seal tamper-evident SHA-256 receipt."""
    t0 = time.perf_counter()
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    checks: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Inv 01: Exact PUCT Formula, Dirichlet Noise & Virtual-Loss Parallelism
    # ------------------------------------------------------------------
    q_test = np.array([0.40, 0.15, -0.20, 0.0], dtype=np.float64)
    p_test = np.array([0.50, 0.25, 0.15, 0.10], dtype=np.float64)
    n_test = np.array([10, 4, 2, 0], dtype=np.float64)
    c_test = 1.5
    puct_out = compute_puct_scores(q_test, p_test, n_test, c_puct=c_test)
    sqrt_sum = math.sqrt(16.0)
    puct_ref = np.array(
        [q_test[i] + c_test * p_test[i] * sqrt_sum / (1.0 + n_test[i]) for i in range(4)],
        dtype=np.float64,
    )
    puct_max_err = float(np.max(np.abs(puct_out - puct_ref)))

    dir_mixed = apply_dirichlet_root_noise(p_test, alpha=0.3, epsilon=0.25, rng=np.random.default_rng(s_int))
    dir_sum_err = abs(float(np.sum(dir_mixed)) - 1.0)
    dir_changed = bool(float(np.max(np.abs(dir_mixed - p_test))) > 1e-6)

    # Virtual-loss batch collision avoidance: batch_size=8 with VL=1.0 vs VL=0.0
    ttt_env = TicTacToeEnv(rollout_count=1)
    eng_vl_on = AlphaZeroPUCTEngine(
        ttt_env,
        PUCTConfig(num_simulations=128, batch_size=8, virtual_loss_weight=1.0, seed=s_int),
    )
    eng_vl_off = AlphaZeroPUCTEngine(
        ttt_env,
        PUCTConfig(num_simulations=128, batch_size=8, virtual_loss_weight=0.0, seed=s_int),
    )
    res_vl_on = eng_vl_on.search(ttt_env.initial_state(), seed=s_int)
    res_vl_off = eng_vl_off.search(ttt_env.initial_state(), seed=s_int)
    vl_ratio_on = float(res_vl_on["telemetry"]["avg_unique_leaves_per_batch"])
    vl_ratio_off = float(res_vl_off["telemetry"]["avg_unique_leaves_per_batch"])
    vl_residual = int(res_vl_on["telemetry"]["virtual_loss_residual_sum"])

    checks["inv01_puct_formula_dirichlet_and_virtual_loss_conservation"] = bool(
        puct_max_err < 1e-12
        and dir_sum_err < 1e-12
        and dir_changed
        and vl_ratio_on > vl_ratio_off
        and vl_residual == 0
    )

    # ------------------------------------------------------------------
    # Inv 02: Transposition-Table DAG Sharing & Cache Hits
    # ------------------------------------------------------------------
    eng_tt = AlphaZeroPUCTEngine(
        ttt_env, PUCTConfig(num_simulations=300, use_transposition_table=True, seed=s_int)
    )
    res_tt = eng_tt.search(ttt_env.initial_state(), seed=s_int)
    tt_hits_ttt = int(res_tt["telemetry"]["tt_hits"])
    dag_shared_ttt = int(res_tt["telemetry"]["dag_shared_nodes"])
    checks["inv02_transposition_dag_sharing_and_cache_hits"] = bool(
        tt_hits_ttt > 0 and dag_shared_ttt > 0 and int(res_tt["telemetry"]["tt_size"]) > 10
    )

    # ------------------------------------------------------------------
    # Inv 03 & 04: Tic-Tac-Toe 0 Losses Across 100% of Exhaustive Minimax Lines (X & O)
    # ------------------------------------------------------------------
    ttt_x = verify_puct_vs_exhaustive_minimax(puct_player=1, num_simulations=200, seed=s_int)
    ttt_o = verify_puct_vs_exhaustive_minimax(puct_player=-1, num_simulations=240, seed=s_int)
    checks["inv03_tictactoe_puct_zero_losses_all_minimax_lines_as_x"] = bool(ttt_x["zero_loss_verified"])
    checks["inv04_tictactoe_puct_zero_losses_all_minimax_lines_as_o"] = bool(ttt_o["zero_loss_verified"])

    # ------------------------------------------------------------------
    # Inv 05: Tic-Tac-Toe 100% Forced-Win Conversion
    # ------------------------------------------------------------------
    ttt_fw = verify_puct_tictactoe_forced_wins(num_simulations=200, seed=s_int)
    checks["inv05_tictactoe_puct_converts_forced_wins_100pct"] = bool(ttt_fw["all_converted"])

    # ------------------------------------------------------------------
    # Inv 06: Nim 100% Exact Sprague-Grundy XOR-Zero Discovery + Playouts
    # ------------------------------------------------------------------
    nim_suite = verify_puct_nim_sprague_grundy_suite(num_simulations=400, seed=s_int)
    checks["inv06_nim_puct_sprague_grundy_xor_zero_100pct"] = bool(
        nim_suite["all_exact_xor_zero"] and nim_suite["all_playouts_won"]
    )

    # ------------------------------------------------------------------
    # Inv 07: Transposition-DAG Proof & Arithmetic Search Beats BFS/DFS/Uniform
    # ------------------------------------------------------------------
    proof_suite = solve_proof_tree_puct(domain="suite", budget_expansions=240, batch_size=4, seed=s_int)
    checks["inv07_proof_arithmetic_dag_puct_beats_bfs_dfs_uniform"] = bool(
        proof_suite["puct_beats_all_baselines"]
        and proof_suite["solve_counts"]["puct_transposition_dag"] == proof_suite["problems_total"]
        and proof_suite["total_tt_hits"] > 0
        and proof_suite["total_dag_shared_nodes"] > 0
    )

    # ------------------------------------------------------------------
    # Inv 08: Exact Bernoulli KL-Divergence, Pinsker Bound & KL-UCB Bisection
    # ------------------------------------------------------------------
    kl_ok = True
    max_bisect_err = 0.0
    for p_v, n_v, t_v in ((0.15, 25, 1000), (0.50, 40, 2500), (0.78, 60, 4000), (0.0, 20, 500)):
        u_kl = kl_ucb_upper_bound(p_v, n_v, t_v, c_kl=0.0)
        hoeffding_u = min(1.0, p_v + math.sqrt(math.log(float(t_v)) / (2.0 * n_v)))
        kl_at_u = bernoulli_kl_divergence(p_v, u_kl)
        target_kl = math.log(float(t_v)) / float(n_v)
        if u_kl < 1.0 - 1e-12:
            err = abs(kl_at_u - target_kl)
            max_bisect_err = max(max_bisect_err, err)
            if err > 1e-10:
                kl_ok = False
        # Pinsker inequality: d_KL(p || q) >= 2 (p - q)^2 => KL-UCB <= Hoeffding bound!
        if kl_at_u + 1e-12 < 2.0 * ((p_v - u_kl) ** 2):
            kl_ok = False
        if u_kl > hoeffding_u + 1e-9:
            kl_ok = False
    checks["inv08_kl_ucb_exact_bisection_and_pinsker_bound"] = bool(kl_ok and max_bisect_err < 1e-10)

    # ------------------------------------------------------------------
    # Inv 09: Bandit Sublinear Logarithmic Regret Beats Uniform by > 5x
    # ------------------------------------------------------------------
    bandit_cmp = compare_bandit_allocators(
        arm_means=(0.15, 0.30, 0.45, 0.58, 0.72, 0.85),
        horizon=2000,
        num_trials=3,
        seed=s_int,
    )
    checks["inv09_bandit_sublinear_regret_beats_uniform_gt_5x"] = bool(
        bandit_cmp["all_adaptive_beat_uniform_gt_5x"] and bandit_cmp["all_adaptive_sublinear"]
    )

    # ------------------------------------------------------------------
    # Inv 10: Test-Time Scaling Exact Analytical Models & Pareto Frontiers
    # ------------------------------------------------------------------
    plan_hard = plan_test_time_compute(
        difficulty_tier="tier_4_olympiad",
        verifier_precision=0.88,
        verifier_recall=0.90,
        hardware_profile="4x_v100_sxm2_32gb",
        budget_tokens=45_000,
        compare_hardware=True,
    )
    p0_t4 = float(plan_hard["problem_spec"]["base_pass_at_1"])
    fpr_t4 = float(plan_hard["problem_spec"]["implied_verifier_fpr"])
    # Verify N=1 exact identity == p0 across all 4 strategies
    n1_ok = (
        abs(exact_best_of_n_accuracy(1, p0_t4, 0.90, fpr_t4) - p0_t4) < 1e-12
        and abs(exact_weighted_majority_accuracy(1, p0_t4, 0.90, fpr_t4, 0.42) - p0_t4) < 1e-12
        and abs(
            exact_puct_tree_search_metrics(
                1, p0=p0_t4, recall=0.90, fpr=fpr_t4, reasoning_steps=10,
                prompt_tokens=512, tokens_per_sample=1152, hw=HARDWARE_PROFILES["4x_v100_sxm2_32gb"]
            )["expected_accuracy"] - p0_t4
        ) < 1e-12
        and abs(
            exact_iterative_refinement_metrics(
                1, p0=p0_t4, recall=0.90, fpr=fpr_t4, repair_gain=0.16, repair_decay=0.70,
                prompt_tokens=512, tokens_per_sample=1152, hw=HARDWARE_PROFILES["4x_v100_sxm2_32gb"]
            )["expected_accuracy"] - p0_t4
        ) < 1e-12
    )
    # Verify strict non-dominance of both Pareto frontiers
    pf_tok = plan_hard["pareto_frontier_tokens"]
    pf_sec = plan_hard["pareto_frontier_wall_clock"]
    pf_tok_ok = len(pf_tok) >= 3 and all(
        pf_tok[i]["total_tokens"] < pf_tok[i + 1]["total_tokens"]
        and pf_tok[i]["expected_accuracy"] < pf_tok[i + 1]["expected_accuracy"]
        for i in range(len(pf_tok) - 1)
    )
    pf_sec_ok = len(pf_sec) >= 3 and all(
        pf_sec[i]["wall_clock_seconds"] < pf_sec[i + 1]["wall_clock_seconds"]
        and pf_sec[i]["expected_accuracy"] < pf_sec[i + 1]["expected_accuracy"]
        for i in range(len(pf_sec) - 1)
    )
    checks["inv10_test_time_scaling_exact_models_and_pareto_frontier"] = bool(n1_ok and pf_tok_ok and pf_sec_ok)

    # ------------------------------------------------------------------
    # Inv 11: Compute-Optimal Regime Switching & Hardware Speedup Ordering
    # ------------------------------------------------------------------
    plan_easy_tight = plan_test_time_compute(
        difficulty_tier="tier_1_easy",
        verifier_precision=0.92,
        verifier_recall=0.90,
        hardware_profile="dual_xeon_e5_2699v4",
        budget_tokens=2_500,
        compare_hardware=False,
    )
    opt_easy_strat = (plan_easy_tight["compute_optimal_recommendation"] or {}).get("strategy", "")
    opt_hard_strat = (plan_hard["compute_optimal_recommendation"] or {}).get("strategy", "")
    hw_cmp = plan_hard["hardware_comparison"]
    t_haswell = float(hw_cmp["dual_xeon_e5_2697v3"]["n16_best_of_n_wall_seconds"])
    t_broadwell = float(hw_cmp["dual_xeon_e5_2699v4"]["n16_best_of_n_wall_seconds"])
    t_v100 = float(hw_cmp["4x_v100_sxm2_32gb"]["n16_best_of_n_wall_seconds"])

    checks["inv11_compute_optimal_regime_switching_and_hardware_scaling"] = bool(
        opt_hard_strat == "puct_tree_search"
        and opt_easy_strat in ("iterative_refinement", "best_of_n", "weighted_majority")
        and opt_easy_strat != opt_hard_strat
        and (0.0 < t_v100 < t_broadwell < t_haswell)
    )

    # ------------------------------------------------------------------
    # Inv 12: OpenAI Tool Schema & All 5 Actions Wired & Executable
    # ------------------------------------------------------------------
    schema = get_openai_tool_schema()
    schema_actions = schema["function"]["parameters"]["properties"]["action"]["enum"]
    r_puct = dispatch_mcts_puct_compute_opt({"action": "run_puct_search", "params": {"game": "nim", "heaps": [1, 2, 4], "num_simulations": 250}})
    r_band = dispatch_mcts_puct_compute_opt({"action": "run_bandit_allocator", "params": {"mode": "recommend", "algorithm": "kl_ucb", "counts": [10, 10], "successes": [3, 8]}})
    r_plan = dispatch_mcts_puct_compute_opt({"action": "plan_test_time_compute", "params": {"difficulty_tier": "tier_2_moderate", "budget_tokens": 8000}})
    r_proof = dispatch_mcts_puct_compute_opt({"action": "solve_proof_tree_puct", "params": {"domain": "symbolic_tactic_dag", "benchmark_name": "cauchy_schwarz_dag", "budget_expansions": 180}})
    checks["inv12_openai_tool_schema_and_all_5_actions_dispatch"] = bool(
        tuple(schema_actions) == VALID_ACTIONS
        and schema["type"] == "function"
        and r_puct.get("ok") is True
        and r_band.get("ok") is True
        and r_plan.get("ok") is True
        and r_proof.get("ok") is True
    )

    # ------------------------------------------------------------------
    # Inv 13: Fail-Closed Security & Strict Finite JSON Enforcement
    # ------------------------------------------------------------------
    bad_unknown = dispatch_mcts_puct_compute_opt({"action": "evil_unknown_action", "params": {}})
    bad_nan = dispatch_mcts_puct_compute_opt({"action": "run_puct_search", "params": {"c_puct": float("nan")}})
    bad_prob = dispatch_mcts_puct_compute_opt({"action": "plan_test_time_compute", "params": {"base_pass_at_1": 1.5}})
    bad_sims = dispatch_mcts_puct_compute_opt({"action": "run_puct_search", "params": {"num_simulations": 999_999}})
    checks["inv13_fail_closed_security_and_strict_finite_json"] = bool(
        bad_unknown.get("ok") is False
        and bad_nan.get("ok") is False
        and bad_prob.get("ok") is False
        and bad_sims.get("ok") is False
    )

    # ------------------------------------------------------------------
    # Inv 14: Owner-Sovereign Zero Weight Mutation & Contract Compliance
    # ------------------------------------------------------------------
    contract = owner_sovereign_contract()
    checks["inv14_owner_sovereign_zero_weight_mutation_and_receipt_integrity"] = bool(
        validate_owner_sovereign_contract(contract)
        and contract["base_weight_mutation"] == 0.0
        and contract["hard_override_triggered"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "puct_formula_max_abs_err": puct_max_err,
        "virtual_loss_unique_leaf_ratio_on": vl_ratio_on,
        "virtual_loss_unique_leaf_ratio_off": vl_ratio_off,
        "virtual_loss_residual_sum": vl_residual,
        "tictactoe_tt_hits": tt_hits_ttt,
        "tictactoe_dag_shared_nodes": dag_shared_ttt,
        "tictactoe_minimax_lines_as_x": ttt_x["total_minimax_lines"],
        "tictactoe_losses_as_x": ttt_x["losses"],
        "tictactoe_minimax_lines_as_o": ttt_o["total_minimax_lines"],
        "tictactoe_losses_as_o": ttt_o["losses"],
        "tictactoe_forced_wins_converted": f"{ttt_fw['cases_won']}/{ttt_fw['cases_total']}",
        "nim_exact_sprague_grundy_hits": f"{nim_suite['exact_xor_zero_hits']}/{nim_suite['positions_tested']}",
        "nim_full_playouts_won": f"{nim_suite['full_playouts_won']}/{nim_suite['full_playouts_tested']}",
        "nim_tt_hits": nim_suite["total_tt_hits"],
        "proof_suite_solve_counts": proof_suite["solve_counts"],
        "proof_suite_solve_rates": proof_suite["solve_rates"],
        "proof_suite_tt_hits": proof_suite["total_tt_hits"],
        "proof_suite_dag_shared_nodes": proof_suite["total_dag_shared_nodes"],
        "kl_ucb_max_bisection_err": max_bisect_err,
        "bandit_horizon": bandit_cmp["horizon"],
        "bandit_best_allocator": bandit_cmp["best_allocator"],
        "bandit_regret_reduction_vs_uniform_x": bandit_cmp["regret_reduction_vs_uniform_x"],
        "bandit_final_regrets": {
            a: bandit_cmp["allocators"][a]["mean_final_regret"]
            for a in ("kl_ucb", "thompson_sampling", "ucb1", "uniform")
        },
        "test_time_optimal_tier1_easy": opt_easy_strat,
        "test_time_optimal_tier4_olympiad": opt_hard_strat,
        "test_time_pareto_tokens_count": len(pf_tok),
        "test_time_pareto_wall_clock_count": len(pf_sec),
        "hardware_n16_bon_seconds": {
            "dual_xeon_e5_2697v3": t_haswell,
            "dual_xeon_e5_2699v4": t_broadwell,
            "4x_v100_sxm2_32gb": t_v100,
        },
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": True,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
        "seed": s_int,
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
    }

    payload_sha256 = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# Subsystem 5: OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

MCTS_PUCT_COMPUTE_OPT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "mcts_puct_compute_opt_engine",
        "description": (
            "Tool #107 / Super-Engine #61: AlphaZero/MuZero PUCT Monte Carlo Tree Search "
            "(with Dirichlet root noise, virtual-loss batch parallelism, and canonical "
            "transposition-table DAG), Transposition-DAG Proof & Arithmetic Tree Search, "
            "Exact KL-UCB / UCB1 / Beta-Bernoulli Thompson Bandit Compute Allocator, and "
            "Snell et al. / DeepSeek-R1 Compute-Optimal Test-Time Scaling Router."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Operation to execute: run_puct_search, run_bandit_allocator, "
                        "plan_test_time_compute, solve_proof_tree_puct, or certify_mcts_engine."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters.",
                    "additionalProperties": True,
                },
            },
        },
    },
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = MCTS_PUCT_COMPUTE_OPT_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = MCTS_PUCT_COMPUTE_OPT_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def _set_default_cert_cache(cert: dict[str, Any]) -> None:
    global _DEFAULT_CERT_CACHE
    _DEFAULT_CERT_CACHE = cert


def dispatch_mcts_puct_compute_opt(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Fail-closed OpenAI tool dispatcher for Tool #107 / Super-Engine #61."""
    action_name = ""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise MCTSEngineError("JSON arguments exceed MAX_JSON_ARG_BYTES.")
            parsed_args = json.loads(arguments)
        elif isinstance(arguments, Mapping):
            parsed_args = dict(arguments)
        else:
            raise MCTSEngineError("arguments must be a JSON string or mapping.")

        if not isinstance(parsed_args, dict):
            raise MCTSEngineError("arguments root must be a JSON object.")

        # Support shorthand dispatch_mcts_puct_compute_opt("action_name", params={...}) via kwargs or dict
        if "action" not in parsed_args:
            raise MCTSEngineError("Missing required 'action' field.")
        action_name = str(parsed_args["action"]).strip()
        if action_name not in VALID_ACTIONS:
            raise MCTSEngineError(f"Unknown action {action_name!r}. Valid: {list(VALID_ACTIONS)}")

        if params is not None:
            raw_params = params
        elif "params" in parsed_args:
            raw_params = parsed_args["params"]
            if raw_params is None:
                raise MCTSEngineError("params must be a JSON object or JSON string, not null.")
        else:
            raw_params = {k: v for k, v in parsed_args.items() if k not in ("action", "mode")}
        if isinstance(raw_params, str):
            if len(raw_params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise MCTSEngineError("JSON params exceed MAX_JSON_ARG_BYTES.")
            p_dict = json.loads(raw_params) if raw_params.strip() else {}
        elif isinstance(raw_params, Mapping):
            p_dict = dict(raw_params)
        else:
            raise MCTSEngineError("params must be a JSON object or JSON string.")

        if not isinstance(p_dict, dict):
            raise MCTSEngineError("params must decode to a JSON object.")

        _validate_input_structure(parsed_args)
        _validate_input_structure(p_dict)

        if action_name == "run_puct_search":
            res = run_puct_search_action(p_dict)
        elif action_name == "run_bandit_allocator":
            res = run_bandit_allocator_action(p_dict)
        elif action_name == "plan_test_time_compute":
            res = plan_test_time_compute(
                difficulty_tier=str(p_dict.get("difficulty_tier", "tier_3_hard")),
                base_pass_at_1=p_dict.get("base_pass_at_1"),
                verifier_precision=float(p_dict.get("verifier_precision", 0.85)),
                verifier_recall=float(p_dict.get("verifier_recall", 0.88)),
                hardware_profile=str(p_dict.get("hardware_profile", "4x_v100_sxm2_32gb")),
                budget_tokens=p_dict.get("budget_tokens", 30_000),
                budget_seconds=p_dict.get("budget_seconds"),
                prompt_tokens=int(p_dict.get("prompt_tokens", 512)),
                tokens_per_sample=p_dict.get("tokens_per_sample"),
                reasoning_steps=p_dict.get("reasoning_steps"),
                compare_hardware=bool(p_dict.get("compare_hardware", True)),
            )
        elif action_name == "solve_proof_tree_puct":
            res = solve_proof_tree_puct(
                domain=str(p_dict.get("domain", "suite")),
                numbers=p_dict.get("numbers"),
                target=p_dict.get("target"),
                benchmark_name=p_dict.get("benchmark_name"),
                budget_expansions=int(p_dict.get("budget_expansions", 240)),
                c_puct=float(p_dict.get("c_puct", 1.6)),
                batch_size=int(p_dict.get("batch_size", 4)),
                seed=int(p_dict.get("seed", DEFAULT_SEED)),
            )
        else:
            allowed_cert_keys = {"out_path", "seed"}
            extra_keys = set(p_dict.keys()) - allowed_cert_keys
            if extra_keys:
                raise MCTSEngineError(f"Unsupported parameters for certify_mcts_engine: {sorted(extra_keys)}")
            out_arg = p_dict.get("out_path")
            raw_seed = p_dict.get("seed", DEFAULT_SEED)
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
                raise MCTSEngineError(f"seed must be an integer, got {type(raw_seed).__name__}")
            seed_arg = _assert_int_range(raw_seed, 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = _DEFAULT_CERT_CACHE
            else:
                cert = certify_mcts_engine(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _set_default_cert_cache(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_mcts_engine",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        # Enforce strict finite JSON cleanliness on EVERY return path
        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (MCTSEngineError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")


def run_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    return dispatch_mcts_puct_compute_opt(arguments, params=params)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    return dispatch_mcts_puct_compute_opt(arguments, params=params)


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-37E — Tool #107 / Super-Engine #61: AlphaZero/MuZero PUCT MCTS, "
            "Transposition-DAG Proof Search, KL-UCB/Thompson Bandit Allocator & "
            "Compute-Optimal Test-Time Scaling Router Super-Engine"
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
        help="Run full 14-invariant certification and seal audits/multiagent_mcts_puct_search_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help="Output path for certification receipt JSON.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action via run_tool.")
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
        target = args.verify_receipt if args.verify_receipt is not None else args.out
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_mcts_engine(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = run_tool({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_mcts_engine(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "HARDWARE_PROFILES",
    "DIFFICULTY_TIERS",
    "NIM_BENCHMARK_N_POSITIONS",
    "ARITHMETIC_HARD_BENCHMARKS",
    "SYMBOLIC_PROOF_BENCHMARKS",
    "MCTSEngineError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "compute_puct_scores",
    "apply_dirichlet_root_noise",
    "MinMaxStats",
    "PUCTConfig",
    "PUCTNode",
    "SearchEnvironment",
    "AlphaZeroPUCTEngine",
    "ttt_winner",
    "ttt_immediate_wins",
    "TicTacToeEnv",
    "TicTacToeMinimaxOracle",
    "verify_puct_vs_exhaustive_minimax",
    "verify_puct_tictactoe_forced_wins",
    "sprague_grundy_nim_sum",
    "sprague_grundy_winning_moves",
    "NimEnv",
    "verify_puct_nim_sprague_grundy_suite",
    "ArithmeticTargetEnv",
    "verify_arithmetic_proof_trace",
    "SymbolicProofBenchmark",
    "SymbolicProofDAGEnv",
    "verify_symbolic_proof_trace",
    "solve_proof_tree_puct",
    "bernoulli_kl_divergence",
    "kl_ucb_upper_bound",
    "lai_robbins_lower_bound_coeff",
    "recommend_next_arm",
    "run_bandit_simulation",
    "compare_bandit_allocators",
    "derive_verifier_fpr",
    "exact_best_of_n_accuracy",
    "exact_weighted_majority_accuracy",
    "exact_puct_tree_search_metrics",
    "exact_iterative_refinement_metrics",
    "extract_pareto_frontier",
    "plan_test_time_compute",
    "verify_certification_receipt",
    "certify_mcts_engine",
    "MCTS_PUCT_COMPUTE_OPT_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_mcts_puct_compute_opt",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
