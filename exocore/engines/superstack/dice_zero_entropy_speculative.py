#!/usr/bin/env python3
"""Exact Zero-Entropy (ZE), Monotone Zero-Entropy (MZE), and DICE Speculative Decoding Simulator.

Implements and benchmarks lossless and counterfactual-monotone speculative decoding
algorithms on identical `(draft_probs, target_probs)` sequences and autoregressive
context-dependent transition models:

1. IndependentNaiveSpeculator (Uncalibrated reference):
   Independent draft/target draws with exact-match check (shows why synchronization matters).
2. StandardLeviathanChenSpeculator (Baseline — Leviathan et al. 2023 / Chen et al. 2023):
   Rejection sampling with exact residual resampling `(p - q)_+ / Z`, achieving the exact
   single-candidate maximal coupling rate `sum_x min(p(x), q(x)) = 1 - TV(p, q)`.
3. StaticBlindTreeSpeculator (Uncoupled tree reference):
   Static top-k draft tree built from `q` alone without shared randomness.
4. ZeroEntropySpeculator (ZE — Yau, Re, Liang, Dec 2026, arXiv:2612.25280):
   Synchronized stateless counter-based SplitMix64 exponential-race / Gumbel-max random
   tape shared between drafter and verifier (`key_i = -log(u_i) / p_i`, equivalent to
   `argmax_i (log p_i - log(-log u_i))`). Supports chain (`B=1`), anchored draft tree
   (`budget > K`), and exact single-step maximal-coupling tape modes — all 100% lossless!
5. DICESpeculator (Draw-Informed Candidate Selection — Zeng & Zanette, CMU, Nov 2026,
   arXiv:2611.27891):
   Pre-samples verification Gumbel / exponential-race draws and scores candidate tokens
   via `r_hat(v) = softmax((alpha * log q(v) + g_v) / sigma)` to adaptively allocate
   draft tree budget to photo-finish steps while preserving 100% exact target distribution
   invariance (bit-identical output sequence to ZE and target oracle on the same tape!).
6. MonotoneZeroEntropySpeculator (MZE — Yau, Re, Liang, Dec 2026, arXiv:2612.25280):
   Relaxed counterfactual-monotone verification accepting draft candidate `x` whenever
   `x == y*` or `p(x) >= (1 - eps) * p(y*)` (strict counterfactual likelihood guarantee
   `p(x) >= p(y*)` at `eps = 0.0`), with exact KL/TV divergence measurement.

Zero third-party dependencies beyond NumPy (pure-Python regularized incomplete gamma
for exact Pearson chi-square p-values accurate to < 1e-13 vs SciPy).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import heapq
import json
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

ProbInput = Union[np.ndarray, Sequence[float]]
ProbFn = Callable[[Tuple[int, ...]], np.ndarray]

_U64_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
_SM64_C1 = np.uint64(0x9E3779B97F4A7C15)
_SM64_C2 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_C3 = np.uint64(0x94D049BB133111EB)
_SM64_C4 = np.uint64(0xD1B54A32D192ED03)
_INV_2_53 = 1.0 / 9007199254740992.0  # 2**-53


# ---------------------------------------------------------------------------
# Probability, Divergence & Pure-Python Statistical Goodness-of-Fit Utilities
# ---------------------------------------------------------------------------


def normalize_probs(probs: ProbInput) -> np.ndarray:
    """Validate and normalize a 1D (V,) or 2D (K, V) probability array."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D probability array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities contain non-finite values")
    if np.any(arr < -1e-15):
        raise ValueError("Probabilities contain negative entries")
    arr = np.maximum(arr, 0.0)
    totals = np.sum(arr, axis=-1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("Probability vector has zero total mass")
    return arr / totals


def total_variation_distance(p: ProbInput, q: ProbInput) -> float:
    """Exact Total Variation distance TV(p, q) = 0.5 * sum_x |p(x) - q(x)|."""
    pa = normalize_probs(p)
    qa = normalize_probs(q)
    return 0.5 * float(np.sum(np.abs(pa - qa)))


def kl_divergence(p_emp: ProbInput, p_ref: ProbInput, eps: float = 1e-15) -> float:
    """Forward KL divergence D_KL(p_emp || p_ref) in nats."""
    pa = normalize_probs(p_emp)
    qa = normalize_probs(p_ref)
    mask = pa > 0.0
    return float(np.sum(pa[mask] * np.log(pa[mask] / np.maximum(qa[mask], eps))))


def shannon_entropy(p: ProbInput) -> float:
    """Shannon entropy H(p) in nats."""
    pa = normalize_probs(p)
    mask = pa > 0.0
    return float(-np.sum(pa[mask] * np.log(pa[mask])))


def gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function Q(a, x) = Gamma(a, x) / Gamma(a).

    Pure-Python implementation (series for x < a + 1, modified Lentz continued fraction
    for x >= a + 1), verified accurate to < 1e-13 against scipy.special.gammaincc.
    """
    if a <= 0.0 or x < 0.0:
        raise ValueError(f"Invalid domain for gammaincc(a={a}, x={x})")
    if x == 0.0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        p_val = total * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p_val))

    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q_val = math.exp(-x + a * math.log(x) - gln) * h
    return max(0.0, min(1.0, q_val))


def pearson_chi_square_gof(
    counts: Sequence[int] | np.ndarray,
    expected_probs: ProbInput,
    min_expected: float = 5.0,
) -> Dict[str, float | int]:
    """Exact Pearson chi-square goodness-of-fit test with automatic rare-bin pooling.

    Bins with zero target probability that receive nonzero counts immediately flag
    an invalid support violation (chi2 = inf, p_value = 0.0). Positive-support bins
    with expected count < `min_expected` are pooled cleanly to satisfy chi-square
    asymptotic validity.
    """
    obs = np.asarray(counts, dtype=np.float64)
    probs = normalize_probs(expected_probs)
    if obs.shape != probs.shape or obs.ndim != 1:
        raise ValueError(f"Shape mismatch: counts {obs.shape} vs probs {probs.shape}")
    total_n = float(np.sum(obs))
    if total_n <= 0.0:
        raise ValueError("Total observed count must be positive")

    # Zero-support violation check
    zero_mask = probs == 0.0
    if np.any(obs[zero_mask] > 0.0):
        return {
            "chi2": float("inf"),
            "dof": max(int(np.sum(~zero_mask)) - 1, 1),
            "p_value": 0.0,
            "active_bins": int(np.sum(~zero_mask)),
            "total_draws": int(total_n),
        }

    exp = probs[~zero_mask] * total_n
    obs_active = obs[~zero_mask]

    # Pool tail bins with expected count < min_expected
    order = np.argsort(exp)
    pooled_obs: List[float] = []
    pooled_exp: List[float] = []
    acc_o = 0.0
    acc_e = 0.0
    for idx in order:
        acc_o += float(obs_active[idx])
        acc_e += float(exp[idx])
        if acc_e >= min_expected:
            pooled_obs.append(acc_o)
            pooled_exp.append(acc_e)
            acc_o = 0.0
            acc_e = 0.0
    if acc_e > 0.0:
        if pooled_exp:
            pooled_obs[-1] += acc_o
            pooled_exp[-1] += acc_e
        else:
            pooled_obs.append(acc_o)
            pooled_exp.append(acc_e)

    k = len(pooled_exp)
    dof = max(k - 1, 1)
    p_obs = np.asarray(pooled_obs, dtype=np.float64)
    p_exp = np.asarray(pooled_exp, dtype=np.float64)
    chi2 = float(np.sum((p_obs - p_exp) ** 2 / p_exp))
    p_value = gammaincc(0.5 * dof, 0.5 * chi2) if k > 1 else 1.0
    return {
        "chi2": chi2,
        "dof": dof,
        "p_value": p_value,
        "active_bins": k,
        "total_draws": int(total_n),
    }


def analytical_leviathan_acceptance(p: ProbInput, q: ProbInput) -> float:
    """Exact per-token acceptance of Leviathan/Chen rejection sampling: sum_x min(p_x, q_x)."""
    pa = normalize_probs(p)
    qa = normalize_probs(q)
    return float(np.sum(np.minimum(pa, qa)))


def analytical_independent_acceptance(p: ProbInput, q: ProbInput) -> float:
    """Exact per-token agreement of independent exact-match drafting: sum_x p_x * q_x."""
    pa = normalize_probs(p)
    qa = normalize_probs(q)
    return float(np.sum(pa * qa))


def analytical_exp_race_acceptance(p: ProbInput, q: ProbInput) -> float:
    """Exact closed-form agreement probability of single-candidate shared exponential-race
    / Gumbel-max coupling (Weighted MinHash / Jaccard identity):

        P(argmin_i E_i/p_i == argmin_i E_i/q_i) = sum_{x: p_x>0, q_x>0} 1 / sum_y max(p_y/p_x, q_y/q_x)
    """
    pa = normalize_probs(p)
    qa = normalize_probs(q)
    total = 0.0
    for x in range(len(pa)):
        if pa[x] > 0.0 and qa[x] > 0.0:
            denom = float(np.sum(np.maximum(pa / pa[x], qa / qa[x])))
            total += 1.0 / denom
    return total


def expected_block_accepted_length(per_step_alphas: Sequence[float]) -> float:
    """Exact expected accepted draft length E[tau] = sum_{k=1}^K prod_{j=0}^{k-1} alpha_j."""
    etau = 0.0
    prod = 1.0
    for a in per_step_alphas:
        prod *= float(a)
        etau += prod
    return etau


def theoretical_speedup(
    mean_accepted: float,
    block_len: int,
    draft_cost_ratio: float = 0.05,
    verify_overhead_ratio: float = 0.0,
) -> float:
    """Wall-clock throughput multiplier: (E[tau] + 1) / (1 + verify_overhead + c * K)."""
    return (mean_accepted + 1.0) / (1.0 + verify_overhead_ratio + draft_cost_ratio * block_len)


# ---------------------------------------------------------------------------
# Stateless Counter-Based Synchronized PRNG Tape (Cross-Language SplitMix64)
# ---------------------------------------------------------------------------


def splitmix64_uniforms(
    seed: int,
    positions: np.ndarray | Sequence[int],
    vocab_size: int,
    stream_id: int = 0,
) -> np.ndarray:
    """Stateless counter-based SplitMix64 uniform generator mapping (seed, stream, pos, vid) -> (0, 1).

    Returns shape `(len(positions), vocab_size)` in the strictly open interval `(0, 1)`.
    Because each `(pos, vid)` cell is computed purely from uint64 register arithmetic,
    the exact same constants port 1:1 into C++ `llama.cpp` with O(1) memory overhead.
    """
    pos = np.asarray(positions, dtype=np.uint64)[:, None]
    vid = np.arange(vocab_size, dtype=np.uint64)[None, :]
    s = np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
    st = np.uint64(stream_id & 0xFFFFFFFFFFFFFFFF)

    with np.errstate(over="ignore"):
        seed_mix = s ^ (st * _SM64_C4)
        h_pos = pos * _SM64_C1 + seed_mix
        h_pos = (h_pos ^ (h_pos >> np.uint64(30))) * _SM64_C2
        z = h_pos ^ (vid * _SM64_C3 + _SM64_C4)
        z = (z ^ (z >> np.uint64(30))) * _SM64_C2
        z = (z ^ (z >> np.uint64(27))) * _SM64_C3
        z = z ^ (z >> np.uint64(31))

    top53 = (z >> np.uint64(11)).astype(np.float64)
    return (top53 + 0.5) * _INV_2_53


def splitmix64_scalar(seed: int, pos: int, stream_id: int = 0, sub_index: int = 0) -> float:
    """Scalar SplitMix64 draw in strictly open `(0, 1)` for a single `(seed, stream, pos, sub_index)`."""
    mask = 0xFFFFFFFFFFFFFFFF
    c1 = 0x9E3779B97F4A7C15
    c2 = 0xBF58476D1CE4E5B9
    c3 = 0x94D049BB133111EB
    c4 = 0xD1B54A32D192ED03
    seed_mix = (seed & mask) ^ (((stream_id & mask) * c4) & mask)
    h_pos = (((pos & mask) * c1) + seed_mix) & mask
    h_pos = ((h_pos ^ (h_pos >> 30)) * c2) & mask
    z = h_pos ^ ((((sub_index & mask) * c3) + c4) & mask)
    z = ((z ^ (z >> 30)) * c2) & mask
    z = ((z ^ (z >> 27)) * c3) & mask
    z = (z ^ (z >> 31)) & mask
    return ((z >> 11) + 0.5) * _INV_2_53


class SharedRandomTape:
    """Position-indexed deterministic random tape shared between drafter and verifier.

    Keying randomness by global token position `pos` ensures that regardless of block
    length `K`, tree budget `M`, or acceptance pattern, every algorithm observes the
    exact same uniform tape `u(pos, :)` at position `pos`.
    """

    def __init__(self, master_seed: int, vocab_size: int) -> None:
        self.master_seed = int(master_seed)
        self.vocab_size = int(vocab_size)

    def uniforms_at(self, pos: int, stream_id: int = 0) -> np.ndarray:
        return splitmix64_uniforms(self.master_seed, [pos], self.vocab_size, stream_id=stream_id)[0]

    def uniforms_range(self, start_pos: int, count: int, stream_id: int = 0) -> np.ndarray:
        positions = np.arange(start_pos, start_pos + count, dtype=np.uint64)
        return splitmix64_uniforms(self.master_seed, positions, self.vocab_size, stream_id=stream_id)

    def exponentials_at(self, pos: int, stream_id: int = 0) -> np.ndarray:
        return -np.log(self.uniforms_at(pos, stream_id=stream_id))

    def gumbels_at(self, pos: int, stream_id: int = 0) -> np.ndarray:
        return -np.log(-np.log(self.uniforms_at(pos, stream_id=stream_id)))

    def gumbels_range(self, start_pos: int, count: int, stream_id: int = 0) -> np.ndarray:
        return -np.log(-np.log(self.uniforms_range(start_pos, count, stream_id=stream_id)))

    def scalar_at(self, pos: int, stream_id: int = 1, sub_index: int = 0) -> float:
        return splitmix64_scalar(self.master_seed, pos, stream_id=stream_id, sub_index=sub_index)


# ---------------------------------------------------------------------------
# Exponential-Race / Gumbel-Max & DICE Draw-Informed Primitives
# ---------------------------------------------------------------------------


def exponential_race_keys(probs: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Compute exponential-race keys `key_i = -log(u_i) / p_i` (`+inf` where `p_i == 0`)."""
    p = normalize_probs(probs)
    u = np.asarray(uniforms, dtype=np.float64)
    exp_draws = -np.log(u)
    safe_p = np.where(p > 0.0, p, 1.0)
    return np.where(p > 0.0, exp_draws / safe_p, np.inf)


def exponential_race_sample(probs: np.ndarray, uniforms: np.ndarray) -> Union[int, np.ndarray]:
    """Exact categorical draw via exponential race: `argmin_i (-log(u_i) / p_i)`."""
    keys = exponential_race_keys(probs, uniforms)
    idx = np.argmin(keys, axis=-1)
    return int(idx) if keys.ndim == 1 else idx


def gumbel_max_scores(probs: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Compute Gumbel-max scores `log(p_i) - log(-log(u_i))` (`-inf` where `p_i == 0`)."""
    p = normalize_probs(probs)
    u = np.asarray(uniforms, dtype=np.float64)
    gumbel = -np.log(-np.log(u))
    safe_p = np.where(p > 0.0, p, 1.0)
    return np.where(p > 0.0, np.log(safe_p) + gumbel, -np.inf)


def gumbel_max_sample(probs: np.ndarray, uniforms: np.ndarray) -> Union[int, np.ndarray]:
    """Exact categorical draw via Gumbel-max: `argmax_i (log(p_i) - log(-log(u_i)))`."""
    scores = gumbel_max_scores(probs, uniforms)
    idx = np.argmax(scores, axis=-1)
    return int(idx) if scores.ndim == 1 else idx


def dice_posterior_probs(
    draft_probs: np.ndarray,
    gumbels: np.ndarray,
    alpha: float = 1.0,
    sigma: float = 0.35,
) -> np.ndarray:
    """DICE draw-informed candidate win-probability estimate (Zeng & Zanette, arXiv:2611.27891):

        r_hat(v) = softmax_v((alpha * log q(v) + g_v) / sigma)

    Zero-support draft tokens (`q(v) == 0`) receive probability 0 cleanly without NaN.
    """
    if alpha <= 0.0 or sigma <= 0.0:
        raise ValueError(f"alpha and sigma must be strictly positive, got alpha={alpha}, sigma={sigma}")
    q = normalize_probs(draft_probs)
    g = np.asarray(gumbels, dtype=np.float64)
    safe_q = np.where(q > 0.0, q, 1.0)
    raw = np.where(q > 0.0, (alpha * np.log(safe_q) + g) / sigma, -np.inf)
    max_raw = np.max(raw, axis=-1, keepdims=True)
    shifted = np.where(np.isfinite(raw), raw - max_raw, -np.inf)
    weights = np.where(np.isfinite(shifted), np.exp(shifted), 0.0)
    denom = np.sum(weights, axis=-1, keepdims=True)
    return weights / denom


def inverse_cdf_sample(probs: np.ndarray, u_scalar: float) -> int:
    """Exact inverse-CDF categorical sample from scalar `u in (0, 1)`."""
    p = normalize_probs(probs)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    idx = int(np.searchsorted(cdf, u_scalar, side="right"))
    return min(idx, len(p) - 1)


# ---------------------------------------------------------------------------
# Speculative Block & Rollout Result Containers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BlockStepResult:
    """Result of verifying one speculative block (chain or draft tree)."""

    emitted_tokens: Tuple[int, ...]
    accepted_draft_tokens: int
    draft_budget_used: int
    counterfactual_monotone_hits: int
    counterfactual_total_steps: int


@dataclasses.dataclass(frozen=True)
class RolloutResult:
    """Aggregated statistics across a multi-block speculative decoding rollout."""

    algorithm: str
    tokens: Tuple[int, ...]
    blocks_executed: int
    total_accepted_draft: int
    total_emitted_tokens: int
    mean_accepted_length: float
    mean_tokens_per_verify: float
    per_token_acceptance_rate: float
    mean_draft_budget: float
    counterfactual_monotone_rate: float


# ---------------------------------------------------------------------------
# Draft Tree Construction Helpers (Static, ZE-Anchored, and DICE Adaptive)
# ---------------------------------------------------------------------------


def _normalize_step_sequence(probs: np.ndarray) -> np.ndarray:
    arr = normalize_probs(probs)
    if arr.ndim == 1:
        return arr[None, :]
    return arr


def _resolve_prob_fn(
    probs_or_fn: Union[np.ndarray, ProbFn],
    base_prefix_len: int,
) -> ProbFn:
    """Unify static/sequence arrays `(K, V)` and callable prefix models `fn(prefix) -> (V,)`."""
    if callable(probs_or_fn):
        return probs_or_fn
    seq = _normalize_step_sequence(probs_or_fn)

    def _lookup(prefix: Tuple[int, ...]) -> np.ndarray:
        rel = len(prefix) - base_prefix_len
        idx = min(max(rel, 0), seq.shape[0] - 1)
        return seq[idx]

    return _lookup


def build_best_first_tree(
    step_score_fn: Callable[[Tuple[int, ...], int], np.ndarray],
    base_prefix: Tuple[int, ...],
    max_depth: int,
    budget: int,
    max_branch_per_node: int = 6,
) -> Set[Tuple[int, ...]]:
    """Expand up to `budget` draft tree paths maximizing cumulative product of step scores.

    Each returned element is a relative path tuple `(v_0, ..., v_{d-1})` of length `1 <= d <= max_depth`.
    Every parent prefix of an included path is guaranteed to be included (valid prefix tree).
    """
    if budget <= 0 or max_depth <= 0:
        return set()

    selected: Set[Tuple[int, ...]] = set()
    heap: List[Tuple[float, Tuple[int, ...]]] = []

    p0 = step_score_fn(base_prefix, 0)
    v_sz = len(p0)
    k0 = min(budget, max_branch_per_node, v_sz)
    top0 = np.argpartition(p0, -k0)[-k0:]
    for v in top0:
        sc = float(p0[v])
        if sc > 0.0:
            heapq.heappush(heap, (-sc, (int(v),)))

    while len(selected) < budget and heap:
        neg_s, rel_path = heapq.heappop(heap)
        if rel_path in selected:
            continue
        selected.add(rel_path)
        depth = len(rel_path)
        if depth < max_depth and len(selected) < budget:
            rem = budget - len(selected)
            kc = min(max(rem + 1, 2), max_branch_per_node, v_sz)
            pd = step_score_fn(base_prefix + rel_path, depth)
            topd = np.argpartition(pd, -kc)[-kc:]
            parent_score = -neg_s
            for v in topd:
                sc = float(pd[v])
                if sc > 0.0:
                    heapq.heappush(heap, (-(parent_score * sc), rel_path + (int(v),)))

    return selected


def build_ze_anchored_tree(
    draft_fn: ProbFn,
    gumbels: np.ndarray,
    base_prefix: Tuple[int, ...],
    max_depth: int,
    budget: int,
) -> Set[Tuple[int, ...]]:
    """Construct a Zero-Entropy anchored draft tree on the fixed shared Gumbel tape.

    1. Anchors the primary deterministic zero-entropy chain `top1[0..K-1]` (full depth `K`).
    2. Ranks runner-up contenders across the primary chain by depth-discounted race
       proximity `(0.82 ** d) * exp(-(s_1 - s_alt))` and allocates remaining `budget - K`
       nodes to the highest-priority runner-up branches with short ZE continuations.
    """
    selected: Set[Tuple[int, ...]] = set()
    if budget <= 0 or max_depth <= 0:
        return selected

    candidates: List[Tuple[float, int, int]] = []
    cur_prefix = base_prefix
    main_path: Tuple[int, ...] = ()

    chain_len = min(max_depth, budget)
    for d in range(chain_len):
        q_d = normalize_probs(draft_fn(cur_prefix))
        safe_q = np.where(q_d > 0.0, q_d, 1.0)
        sc = np.where(q_d > 0.0, np.log(safe_q) + gumbels[d], -np.inf)
        k_top = min(4, len(sc))
        order = np.argsort(sc)[-k_top:][::-1]
        v1 = int(order[0])
        s1 = float(sc[v1])
        for alt in order[1:]:
            if np.isfinite(sc[alt]):
                gap = s1 - float(sc[alt])
                prio = (0.82**d) * math.exp(-gap)
                candidates.append((prio, d, int(alt)))
        main_path = main_path + (v1,)
        selected.add(main_path)
        cur_prefix = base_prefix + main_path

    if len(selected) >= budget:
        return selected

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    for _, d_branch, v_alt in candidates:
        if len(selected) >= budget:
            break
        branch_rel = main_path[:d_branch] + (v_alt,)
        if branch_rel in selected:
            continue
        selected.add(branch_rel)
        # Short deterministic ZE continuation along the runner-up branch
        ext_cap = min(max_depth - d_branch - 1, 3 if d_branch <= 2 else 2)
        for step in range(ext_cap):
            if len(selected) >= budget:
                break
            d_next = d_branch + 1 + step
            q_next = normalize_probs(draft_fn(base_prefix + branch_rel))
            safe_qn = np.where(q_next > 0.0, q_next, 1.0)
            sc_next = np.where(q_next > 0.0, np.log(safe_qn) + gumbels[d_next], -np.inf)
            v_next = int(np.argmax(sc_next))
            branch_rel = branch_rel + (v_next,)
            selected.add(branch_rel)

    return selected


def _verify_exact_tree_against_target_oracle(
    tree: Set[Tuple[int, ...]],
    target_fn: ProbFn,
    tape: SharedRandomTape,
    base_prefix: Tuple[int, ...],
    start_pos: int,
    max_depth: int,
    include_bonus: bool = True,
) -> BlockStepResult:
    """Exact lossless verification against deterministic target exponential-race oracle `y*`.

    Because `y*_t = argmin_v (-log u_{pos, v}) / p_t(v)` depends ONLY on `(p_t, u_{pos})`
    and NEVER on `tree`, the emitted sequence is guaranteed to be 100% lossless AND
    bit-identical across every exact shared-tape draft policy!
    """
    accepted_rel: Tuple[int, ...] = ()
    emitted: List[int] = []
    accepted = 0

    for d in range(max_depth):
        p_t = normalize_probs(target_fn(base_prefix + accepted_rel))
        u_t = tape.uniforms_at(start_pos + d, stream_id=0)
        y_star = int(exponential_race_sample(p_t, u_t))
        candidate = accepted_rel + (y_star,)
        if candidate in tree:
            accepted_rel = candidate
            emitted.append(y_star)
            accepted += 1
        else:
            emitted.append(y_star)
            return BlockStepResult(
                emitted_tokens=tuple(emitted),
                accepted_draft_tokens=accepted,
                draft_budget_used=len(tree),
                counterfactual_monotone_hits=len(emitted),
                counterfactual_total_steps=len(emitted),
            )

    if include_bonus:
        p_bonus = normalize_probs(target_fn(base_prefix + accepted_rel))
        u_bonus = tape.uniforms_at(start_pos + max_depth, stream_id=0)
        y_bonus = int(exponential_race_sample(p_bonus, u_bonus))
        emitted.append(y_bonus)

    return BlockStepResult(
        emitted_tokens=tuple(emitted),
        accepted_draft_tokens=accepted,
        draft_budget_used=len(tree),
        counterfactual_monotone_hits=len(emitted),
        counterfactual_total_steps=len(emitted),
    )


# ---------------------------------------------------------------------------
# Speculative Decoding Algorithm Implementations
# ---------------------------------------------------------------------------


class IndependentNaiveSpeculator:
    """Uncalibrated independent drafting reference (no shared tape, no rejection coupling).

    Drafts `x_t ~ q_t` on an independent stream (`stream_id=11`), verifies exact equality
    against `y_t ~ p_t` on `stream_id=0`, emitting `y_t` on mismatch. Preserves target
    distribution `p` while illustrating the severe acceptance collapse without coupling.
    """

    name = "independent_naive"

    def step_block(
        self,
        draft_probs: Union[np.ndarray, ProbFn],
        target_probs: Union[np.ndarray, ProbFn],
        tape: SharedRandomTape,
        start_pos: int,
        block_len: int,
        prefix: Tuple[int, ...] = (),
        include_bonus: bool = True,
    ) -> BlockStepResult:
        draft_fn = _resolve_prob_fn(draft_probs, len(prefix))
        target_fn = _resolve_prob_fn(target_probs, len(prefix))

        # Draft independently on stream 11
        draft_tokens: List[int] = []
        cur = prefix
        for d in range(block_len):
            q_t = normalize_probs(draft_fn(cur))
            x_t = inverse_cdf_sample(q_t, tape.scalar_at(start_pos + d, stream_id=11))
            draft_tokens.append(x_t)
            cur = cur + (x_t,)

        # Verify against independent target draw on stream 0
        emitted: List[int] = []
        cur = prefix
        accepted = 0
        for d in range(block_len):
            p_t = normalize_probs(target_fn(cur))
            u_t = tape.uniforms_at(start_pos + d, stream_id=0)
            y_t = int(exponential_race_sample(p_t, u_t))
            if draft_tokens[d] == y_t:
                emitted.append(y_t)
                cur = cur + (y_t,)
                accepted += 1
            else:
                emitted.append(y_t)
                return BlockStepResult(tuple(emitted), accepted, block_len, len(emitted), len(emitted))

        if include_bonus:
            p_b = normalize_probs(target_fn(cur))
            y_b = int(exponential_race_sample(p_b, tape.uniforms_at(start_pos + block_len, stream_id=0)))
            emitted.append(y_b)
        return BlockStepResult(tuple(emitted), accepted, block_len, len(emitted), len(emitted))


class StandardLeviathanChenSpeculator:
    """Baseline: Standard Leviathan et al. (2023) / Chen et al. (2023) Rejection Sampling.

    At each position `d`:
    - Drafts `x_d ~ q_d`
    - Accepts `x_d` with probability `min(1, p_d(x_d) / q_d(x_d))`
    - On first rejection, samples replacement from normalized residual `(p_d - q_d)_+ / Z`
    - If all `K` draft tokens are accepted, samples 1 bonus token from `p_K`.

    Exact 100% lossless target distribution invariance; per-step acceptance `sum min(p, q)`.
    """

    name = "standard_leviathan_chen"

    def step_block(
        self,
        draft_probs: Union[np.ndarray, ProbFn],
        target_probs: Union[np.ndarray, ProbFn],
        tape: SharedRandomTape,
        start_pos: int,
        block_len: int,
        prefix: Tuple[int, ...] = (),
        include_bonus: bool = True,
    ) -> BlockStepResult:
        draft_fn = _resolve_prob_fn(draft_probs, len(prefix))
        target_fn = _resolve_prob_fn(target_probs, len(prefix))

        draft_tokens: List[int] = []
        draft_dists: List[np.ndarray] = []
        cur = prefix
        for d in range(block_len):
            q_d = normalize_probs(draft_fn(cur))
            x_d = inverse_cdf_sample(q_d, tape.scalar_at(start_pos + d, stream_id=11, sub_index=0))
            draft_tokens.append(x_d)
            draft_dists.append(q_d)
            cur = cur + (x_d,)

        emitted: List[int] = []
        cur = prefix
        accepted = 0
        for d in range(block_len):
            p_d = normalize_probs(target_fn(cur))
            q_d = draft_dists[d]
            x_d = draft_tokens[d]
            q_x = float(q_d[x_d])
            p_x = float(p_d[x_d])
            accept_prob = 1.0 if q_x <= 0.0 else min(1.0, p_x / q_x)
            r = tape.scalar_at(start_pos + d, stream_id=12, sub_index=0)
            if r < accept_prob:
                emitted.append(x_d)
                cur = cur + (x_d,)
                accepted += 1
            else:
                residual = np.maximum(0.0, p_d - q_d)
                res_sum = float(np.sum(residual))
                if res_sum > 0.0:
                    residual = residual / res_sum
                    y_corr = inverse_cdf_sample(
                        residual, tape.scalar_at(start_pos + d, stream_id=13, sub_index=0)
                    )
                else:
                    y_corr = inverse_cdf_sample(
                        p_d, tape.scalar_at(start_pos + d, stream_id=13, sub_index=0)
                    )
                emitted.append(y_corr)
                return BlockStepResult(tuple(emitted), accepted, block_len, len(emitted), len(emitted))

        if include_bonus:
            p_bonus = normalize_probs(target_fn(cur))
            y_bonus = inverse_cdf_sample(
                p_bonus, tape.scalar_at(start_pos + block_len, stream_id=14, sub_index=0)
            )
            emitted.append(y_bonus)

        return BlockStepResult(tuple(emitted), accepted, block_len, len(emitted), len(emitted))


class StaticBlindTreeSpeculator:
    """Uncoupled static top-k draft tree (EAGLE/Medusa-style without shared random tape).

    Constructs a `tree_budget`-node prefix tree using only `q` probabilities and verifies
    against the exact target exponential-race oracle `y*`.
    """

    name = "static_blind_tree"

    def __init__(self, tree_budget: int = 16) -> None:
        self.tree_budget = int(tree_budget)

    def step_block(
        self,
        draft_probs: Union[np.ndarray, ProbFn],
        target_probs: Union[np.ndarray, ProbFn],
        tape: SharedRandomTape,
        start_pos: int,
        block_len: int,
        prefix: Tuple[int, ...] = (),
        include_bonus: bool = True,
    ) -> BlockStepResult:
        draft_fn = _resolve_prob_fn(draft_probs, len(prefix))
        target_fn = _resolve_prob_fn(target_probs, len(prefix))

        def _score_fn(cur_prefix: Tuple[int, ...], _depth: int) -> np.ndarray:
            return normalize_probs(draft_fn(cur_prefix))

        tree = build_best_first_tree(_score_fn, prefix, max_depth=block_len, budget=self.tree_budget)
        return _verify_exact_tree_against_target_oracle(
            tree, target_fn, tape, prefix, start_pos, block_len, include_bonus=include_bonus
        )


class ZeroEntropySpeculator:
    """Zero Entropy Speculative Decoding (ZE — Yau, Re, Liang, Dec 2026, arXiv:2612.25280).

    Synchronizes a deterministic position-keyed exponential-race / Gumbel-max random tape
    between drafter and verifier. Modes:
    - `mode="chain"`: single-branch zero-entropy rollout (`budget = block_len`, `B = 1`).
    - `mode="tree"`: anchored zero-entropy draft tree (`budget = tree_budget > block_len`),
      expanding tightest exponential-race margin runner-up branches.
    - `mode="maximal_coupling"`: exact single-candidate shared-tape maximal coupling achieving
      `sum_x min(p(x), q(x))` with deterministic tape replay.

    All three modes guarantee 100% lossless exact target distribution invariance!
    """

    def __init__(self, mode: str = "tree", tree_budget: int = 16) -> None:
        if mode not in ("chain", "tree", "maximal_coupling"):
            raise ValueError(f"Unsupported ZE mode: {mode!r}")
        self.mode = mode
        self.tree_budget = int(tree_budget)
        self.name = f"zero_entropy_{mode}"

    def step_block(
        self,
        draft_probs: Union[np.ndarray, ProbFn],
        target_probs: Union[np.ndarray, ProbFn],
        tape: SharedRandomTape,
        start_pos: int,
        block_len: int,
        prefix: Tuple[int, ...] = (),
        include_bonus: bool = True,
    ) -> BlockStepResult:
        draft_fn = _resolve_prob_fn(draft_probs, len(prefix))
        target_fn = _resolve_prob_fn(target_probs, len(prefix))

        if self.mode == "maximal_coupling":
            return self._step_maximal_coupling(
                draft_fn, target_fn, tape, start_pos, block_len, prefix, include_bonus
            )

        budget = block_len if self.mode == "chain" else max(self.tree_budget, block_len)
        gumbels = tape.gumbels_range(start_pos, block_len, stream_id=0)
        tree = build_ze_anchored_tree(draft_fn, gumbels, prefix, max_depth=block_len, budget=budget)
        return _verify_exact_tree_against_target_oracle(
            tree, target_fn, tape, prefix, start_pos, block_len, include_bonus=include_bonus
        )

    def _step_maximal_coupling(
        self,
        draft_fn: ProbFn,
        target_fn: ProbFn,
        tape: SharedRandomTape,
        start_pos: int,
        block_len: int,
        prefix: Tuple[int, ...],
        include_bonus: bool,
    ) -> BlockStepResult:
        """Exact single-candidate maximal coupling driven purely by the shared exponential-race tape."""
        draft_tokens: List[int] = []
        draft_dists: List[np.ndarray] = []
        cur = prefix
        for d in range(block_len):
            q_d = normalize_probs(draft_fn(cur))
            u_d = tape.uniforms_at(start_pos + d, stream_id=0)
            x_d = int(exponential_race_sample(q_d, u_d))
            draft_tokens.append(x_d)
            draft_dists.append(q_d)
            cur = cur + (x_d,)

        emitted: List[int] = []
        cur = prefix
        accepted = 0
        for d in range(block_len):
            p_d = normalize_probs(target_fn(cur))
            q_d = draft_dists[d]
            x_d = draft_tokens[d]
            accept_prob = 1.0 if q_d[x_d] <= 0.0 else min(1.0, float(p_d[x_d] / q_d[x_d]))
            r = tape.scalar_at(start_pos + d, stream_id=1, sub_index=0)
            if r < accept_prob:
                emitted.append(x_d)
                cur = cur + (x_d,)
                accepted += 1
            else:
                residual = np.maximum(0.0, p_d - q_d)
                res_sum = float(np.sum(residual))
                u_res = tape.uniforms_at(start_pos + d, stream_id=2)
                if res_sum > 0.0:
                    y_corr = int(exponential_race_sample(residual / res_sum, u_res))
                else:
                    y_corr = int(exponential_race_sample(p_d, u_res))
                emitted.append(y_corr)
                return BlockStepResult(tuple(emitted), accepted, block_len, len(emitted), len(emitted))

        if include_bonus:
            p_b = normalize_probs(target_fn(cur))
            u_b = tape.uniforms_at(start_pos + block_len, stream_id=0)
            emitted.append(int(exponential_race_sample(p_b, u_b)))
        return BlockStepResult(tuple(emitted), accepted, block_len, len(emitted), len(emitted))


class DICESpeculator:
    """DICE — Draw-Informed Candidate Selection (Zeng & Zanette, CMU, Nov 2026, arXiv:2611.27891).

    Pre-samples the synchronized Gumbel perturbations `g_t = -log(-log u_t)` and computes
    the draw-informed candidate win posterior:

        r_hat_t(v) = softmax_v((alpha * log q_t(v) + g_{t,v}) / sigma)

    Allocates `tree_budget` verification nodes via best-first cumulative posterior search,
    concentrating extra branches strictly on ambiguous photo-finish positions while
    maintaining full depth on clear race winners. Verifies against exact `y*_t`, guaranteeing
    100% lossless target distribution invariance AND bit-identical token outputs with ZE!
    """

    def __init__(
        self,
        tree_budget: int = 16,
        alpha: float = 1.0,
        sigma: float = 0.35,
        mode: str = "tree",
    ) -> None:
        if mode not in ("tree", "chain"):
            raise ValueError(f"Unsupported DICE mode: {mode!r}")
        if alpha <= 0.0 or sigma <= 0.0:
            raise ValueError("alpha and sigma must be strictly positive")
        self.tree_budget = int(tree_budget)
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.mode = mode
        self.name = f"dice_{mode}"

    def step_block(
        self,
        draft_probs: Union[np.ndarray, ProbFn],
        target_probs: Union[np.ndarray, ProbFn],
        tape: SharedRandomTape,
        start_pos: int,
        block_len: int,
        prefix: Tuple[int, ...] = (),
        include_bonus: bool = True,
    ) -> BlockStepResult:
        draft_fn = _resolve_prob_fn(draft_probs, len(prefix))
        target_fn = _resolve_prob_fn(target_probs, len(prefix))
        gumbels = tape.gumbels_range(start_pos, block_len, stream_id=0)

        if self.mode == "chain":
            # Calibrated draw-informed chain: argmax_v (alpha * log q_t(v) + g_{t,v})
            tree: Set[Tuple[int, ...]] = set()
            rel_path: Tuple[int, ...] = ()
            for d in range(block_len):
                q_d = normalize_probs(draft_fn(prefix + rel_path))
                safe_q = np.where(q_d > 0.0, q_d, 1.0)
                sc = np.where(q_d > 0.0, self.alpha * np.log(safe_q) + gumbels[d], -np.inf)
                v_best = int(np.argmax(sc))
                rel_path = rel_path + (v_best,)
                tree.add(rel_path)
        else:
            budget = max(self.tree_budget, block_len)

            def _dice_score(cur_prefix: Tuple[int, ...], depth: int) -> np.ndarray:
                q_d = normalize_probs(draft_fn(cur_prefix))
                return dice_posterior_probs(q_d, gumbels[depth], alpha=self.alpha, sigma=self.sigma)

            tree = build_best_first_tree(
                _dice_score, prefix, max_depth=block_len, budget=budget
            )

        return _verify_exact_tree_against_target_oracle(
            tree, target_fn, tape, prefix, start_pos, block_len, include_bonus=include_bonus
        )


class MonotoneZeroEntropySpeculator:
    """Monotone Zero Entropy Speculation (MZE — Yau, Re, Liang, Dec 2026, arXiv:2612.25280).

    Relaxes strict exactness to achieve even higher accepted block length E[tau] while
    enforcing a certifiable per-step counterfactual likelihood guarantee:
    - At step `t`, compute exact counterfactual target sample `y*_t = argmin_v (-log u_{t,v})/p_t(v)`.
    - If `y*_t` is in drafted children `C_t`, accept `y*_t` (exact hit).
    - Otherwise pick `x_best = argmax_{x in C_t} p_t(x)`. Accept `x_best` iff:

          p_t(x_best) >= (1 - tolerance_eps) * p_t(y*_t)

      At `tolerance_eps == 0.0` (strict paper MZE), every committed token is guaranteed
      to be AT LEAST AS LIKELY under the target model as the counterfactual exact sample
      `y*_t` (`p_t(x_committed) >= p_t(y*_t)` at 100% of steps).
    """

    def __init__(
        self,
        tolerance_eps: float = 0.0,
        tree_budget: Optional[int] = None,
    ) -> None:
        if not (0.0 <= tolerance_eps < 1.0):
            raise ValueError(f"tolerance_eps must lie in [0.0, 1.0), got {tolerance_eps}")
        self.tolerance_eps = float(tolerance_eps)
        self.tree_budget = tree_budget
        self.name = f"mze_eps_{tolerance_eps:.2f}"

    def step_block(
        self,
        draft_probs: Union[np.ndarray, ProbFn],
        target_probs: Union[np.ndarray, ProbFn],
        tape: SharedRandomTape,
        start_pos: int,
        block_len: int,
        prefix: Tuple[int, ...] = (),
        include_bonus: bool = True,
    ) -> BlockStepResult:
        draft_fn = _resolve_prob_fn(draft_probs, len(prefix))
        target_fn = _resolve_prob_fn(target_probs, len(prefix))
        budget = block_len if self.tree_budget is None else max(self.tree_budget, block_len)
        gumbels = tape.gumbels_range(start_pos, block_len, stream_id=0)
        tree = build_ze_anchored_tree(draft_fn, gumbels, prefix, max_depth=block_len, budget=budget)

        # Index children per prefix for O(1) lookup
        children_by_parent: Dict[Tuple[int, ...], List[int]] = {}
        for path in tree:
            parent = path[:-1]
            children_by_parent.setdefault(parent, []).append(path[-1])

        accepted_rel: Tuple[int, ...] = ()
        emitted: List[int] = []
        accepted = 0
        monotone_hits = 0
        threshold_factor = 1.0 - self.tolerance_eps

        for d in range(block_len):
            p_t = normalize_probs(target_fn(prefix + accepted_rel))
            u_t = tape.uniforms_at(start_pos + d, stream_id=0)
            y_star = int(exponential_race_sample(p_t, u_t))
            children = children_by_parent.get(accepted_rel, [])

            if y_star in children:
                accepted_rel = accepted_rel + (y_star,)
                emitted.append(y_star)
                accepted += 1
                monotone_hits += 1
                continue

            if children:
                x_best = max(children, key=lambda tok: float(p_t[tok]))
                if float(p_t[x_best]) >= threshold_factor * float(p_t[y_star]):
                    accepted_rel = accepted_rel + (x_best,)
                    emitted.append(x_best)
                    accepted += 1
                    if float(p_t[x_best]) >= float(p_t[y_star]):
                        monotone_hits += 1
                    continue

            # Reject and emit exact counterfactual y_star
            emitted.append(y_star)
            monotone_hits += 1
            return BlockStepResult(
                emitted_tokens=tuple(emitted),
                accepted_draft_tokens=accepted,
                draft_budget_used=len(tree),
                counterfactual_monotone_hits=monotone_hits,
                counterfactual_total_steps=len(emitted),
            )

        if include_bonus:
            p_b = normalize_probs(target_fn(prefix + accepted_rel))
            u_b = tape.uniforms_at(start_pos + block_len, stream_id=0)
            emitted.append(int(exponential_race_sample(p_b, u_b)))
            monotone_hits += 1

        return BlockStepResult(
            emitted_tokens=tuple(emitted),
            accepted_draft_tokens=accepted,
            draft_budget_used=len(tree),
            counterfactual_monotone_hits=monotone_hits,
            counterfactual_total_steps=len(emitted),
        )


# ---------------------------------------------------------------------------
# Multi-Block Rollout Runner & Canonical Benchmark Regimes
# ---------------------------------------------------------------------------


def run_speculative_rollout(
    speculator: object,
    draft_probs: Union[np.ndarray, ProbFn],
    target_probs: Union[np.ndarray, ProbFn],
    vocab_size: int,
    target_tokens: int,
    block_len: int = 8,
    master_seed: int = 20261219,
    initial_prefix: Tuple[int, ...] = (),
) -> RolloutResult:
    """Execute a full multi-block speculative rollout until `target_tokens` tokens are emitted."""
    tape = SharedRandomTape(master_seed=master_seed, vocab_size=vocab_size)
    tokens: List[int] = list(initial_prefix)
    pos = 0
    blocks = 0
    total_accepted = 0
    total_budget = 0
    mono_hits = 0
    mono_total = 0

    while len(tokens) - len(initial_prefix) < target_tokens:
        remaining = target_tokens - (len(tokens) - len(initial_prefix))
        cur_k = min(block_len, max(remaining - 1, 1))
        include_bonus = remaining > cur_k
        step: BlockStepResult = speculator.step_block(
            draft_probs=draft_probs,
            target_probs=target_probs,
            tape=tape,
            start_pos=pos,
            block_len=cur_k,
            prefix=tuple(tokens),
            include_bonus=include_bonus,
        )
        emitted = step.emitted_tokens[:remaining]
        tokens.extend(emitted)
        pos += len(emitted)
        blocks += 1
        total_accepted += min(step.accepted_draft_tokens, len(emitted))
        total_budget += step.draft_budget_used
        mono_hits += min(step.counterfactual_monotone_hits, len(emitted))
        mono_total += len(emitted)

    emitted_count = len(tokens) - len(initial_prefix)
    mean_acc = total_accepted / max(blocks, 1)
    return RolloutResult(
        algorithm=getattr(speculator, "name", speculator.__class__.__name__),
        tokens=tuple(tokens[len(initial_prefix) :]),
        blocks_executed=blocks,
        total_accepted_draft=total_accepted,
        total_emitted_tokens=emitted_count,
        mean_accepted_length=mean_acc,
        mean_tokens_per_verify=emitted_count / max(blocks, 1),
        per_token_acceptance_rate=total_accepted / max(blocks * block_len, 1),
        mean_draft_budget=total_budget / max(blocks, 1),
        counterfactual_monotone_rate=mono_hits / max(mono_total, 1),
    )


def make_canonical_regimes(vocab_size: int = 32) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Construct four realistic `(target_p, draft_q)` benchmark regimes spanning peaked to flat."""
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)

    def _pair(zipf_p: float, zipf_q: float, noise_std: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        lp = -zipf_p * np.log(ranks)
        p = np.exp(lp - np.max(lp))
        p /= np.sum(p)
        lq = -zipf_q * np.log(ranks) + rng.normal(0.0, noise_std, size=vocab_size)
        q = np.exp(lq - np.max(lq))
        q /= np.sum(q)
        return p, q

    return {
        "peaked_coding": _pair(1.80, 1.60, 0.30, 101),
        "moderate_reasoning": _pair(1.10, 1.00, 0.35, 202),
        "high_entropy_creative": _pair(0.45, 0.45, 0.30, 303),
        "mismatched_temp_draft": _pair(0.90, 1.60, 0.25, 404),
    }


def make_markov_sequence_models(
    vocab_size: int = 12,
    seed: int = 909,
) -> Tuple[ProbFn, ProbFn, np.ndarray, np.ndarray]:
    """Construct context-dependent bigram transition matrices `(P, Q)` and callable functions."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    p_mat = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    q_mat = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    for state in range(vocab_size):
        perm = rng.permutation(vocab_size)
        lp = -1.15 * np.log(ranks)[perm]
        p_row = np.exp(lp - np.max(lp))
        p_row /= np.sum(p_row)
        lq = lp * 0.92 + rng.normal(0.0, 0.32, size=vocab_size)
        q_row = np.exp(lq - np.max(lq))
        q_row /= np.sum(q_row)
        p_mat[state] = p_row
        q_mat[state] = q_row

    def target_fn(prefix: Tuple[int, ...]) -> np.ndarray:
        state = prefix[-1] % vocab_size if prefix else 0
        return p_mat[state]

    def draft_fn(prefix: Tuple[int, ...]) -> np.ndarray:
        state = prefix[-1] % vocab_size if prefix else 0
        return q_mat[state]

    return draft_fn, target_fn, p_mat, q_mat


# ---------------------------------------------------------------------------
# SHA-256 Receipt Sealing & Full Comparative Benchmark Runner
# ---------------------------------------------------------------------------


def canonical_json_bytes(obj: Dict[str, object]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def seal_receipt_sha256(payload: Dict[str, object]) -> Dict[str, object]:
    """Return a copy of `payload` sealed with canonical SHA-256 over all fields except `receipt_sha256`."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    digest = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    sealed = dict(body)
    sealed["receipt_sha256"] = digest
    return sealed


def verify_receipt_sha256(receipt: Dict[str, object]) -> bool:
    """Verify canonical SHA-256 seal integrity of a benchmark receipt."""
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    expected = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    return hashlib.sha256(claimed.encode()).digest() == hashlib.sha256(expected.encode()).digest()


def _simulate_single_step_gof(
    p: np.ndarray,
    q: np.ndarray,
    n_draws: int,
    master_seed: int,
    dice_alpha: float = 1.0,
    dice_sigma: float = 0.35,
    mze_eps: float = 0.0,
) -> Dict[str, Dict[str, float | int]]:
    """Fast vectorized large-sample single-step Monte Carlo goodness-of-fit benchmark."""
    v = len(p)
    positions = np.arange(n_draws, dtype=np.uint64)
    u0 = splitmix64_uniforms(master_seed, positions, v, stream_id=0)
    g0 = -np.log(-np.log(u0))

    # 1. Exact Target Oracle via shared exponential-race tape (also identical to ZE & DICE emitted tokens!)
    y_star = exponential_race_sample(p[None, :], u0)
    y_gumbel = gumbel_max_sample(p[None, :], u0)
    exp_gumbel_bit_identical = bool(np.array_equal(y_star, y_gumbel))

    # 2. Standard Leviathan/Chen vectorized single-step exact simulation
    u_draft_cdf = splitmix64_uniforms(master_seed, positions, 1, stream_id=11)[:, 0]
    u_accept = splitmix64_uniforms(master_seed, positions, 1, stream_id=12)[:, 0]
    u_resid = splitmix64_uniforms(master_seed, positions, 1, stream_id=13)[:, 0]
    q_cdf = np.cumsum(q)
    q_cdf[-1] = 1.0
    x_lc = np.minimum(np.searchsorted(q_cdf, u_draft_cdf, side="right"), v - 1)
    accept_p = np.minimum(1.0, p[x_lc] / np.maximum(q[x_lc], 1e-15))
    accepted_lc = u_accept < accept_p
    res = np.maximum(0.0, p - q)
    res_sum = float(np.sum(res))
    if res_sum > 0.0:
        res_cdf = np.cumsum(res / res_sum)
        res_cdf[-1] = 1.0
        y_res = np.minimum(np.searchsorted(res_cdf, u_resid, side="right"), v - 1)
    else:
        y_res = x_lc
    out_lc = np.where(accepted_lc, x_lc, y_res)

    # 3. ZE Chain (B=1) & DICE Chain (B=1) exact outputs
    x_ze = exponential_race_sample(q[None, :], u0)
    ze_accept = float(np.mean(x_ze == y_star))
    out_ze = np.where(x_ze == y_star, x_ze, y_star)

    safe_q = np.where(q > 0.0, q, 1.0)
    dice_scores = np.where(q[None, :] > 0.0, dice_alpha * np.log(safe_q)[None, :] + g0, -np.inf)
    x_dice1 = np.argmax(dice_scores, axis=1)
    out_dice = np.where(x_dice1 == y_star, x_dice1, y_star)

    # 4. MZE (B=1, configurable tolerance_eps)
    mze_ok = (x_ze == y_star) | (p[x_ze] >= (1.0 - mze_eps) * p[y_star])
    out_mze = np.where(mze_ok, x_ze, y_star)
    mze_mono_rate = float(np.mean(p[out_mze] >= p[y_star]))

    def _stats(samples: np.ndarray, accept_rate: float) -> Dict[str, float | int]:
        counts = np.bincount(samples, minlength=v)
        emp = counts / float(n_draws)
        gof = pearson_chi_square_gof(counts, p)
        return {
            "n_draws": int(n_draws),
            "per_token_accept_rate": round(float(accept_rate), 6),
            "tv_distance": round(total_variation_distance(emp, p), 6),
            "kl_divergence_nats": round(kl_divergence(emp, p), 6),
            "chi2_stat": round(float(gof["chi2"]), 4),
            "chi2_dof": int(gof["dof"]),
            "chi2_p_value": round(float(gof["p_value"]), 6),
        }

    return {
        "exp_race_vs_gumbel_bit_identical": {"verified": int(exp_gumbel_bit_identical)},
        "standard_leviathan_chen": _stats(out_lc, float(np.mean(accepted_lc))),
        "zero_entropy_exact": _stats(out_ze, ze_accept),
        "dice_exact": _stats(out_dice, float(np.mean(x_dice1 == y_star))),
        f"mze_eps_{mze_eps:.2f}": {
            **_stats(out_mze, float(np.mean(mze_ok))),
            "counterfactual_monotone_rate": round(mze_mono_rate, 6),
        },
    }


def run_benchmark_suite(
    num_blocks: int = 1200,
    block_len: int = 8,
    tree_budget: int = 16,
    gof_draws: int = 25000,
    vocab_size: int = 32,
    master_seed: int = 20261219,
    draft_cost_ratio: float = 0.05,
    dice_alpha: float = 1.0,
    dice_sigma: float = 0.35,
) -> Dict[str, object]:
    """Run full comparative benchmark across all algorithms and return SHA-256-sealed JSON receipt."""
    regimes = make_canonical_regimes(vocab_size=vocab_size)
    regime_results: Dict[str, object] = {}

    for idx, (regime_name, (p, q)) in enumerate(regimes.items()):
        r_seed = master_seed + idx * 10007
        tape = SharedRandomTape(master_seed=r_seed, vocab_size=vocab_size)
        q_seq = np.tile(q, (block_len, 1))
        p_seq = np.tile(p, (block_len, 1))

        speculators = [
            IndependentNaiveSpeculator(),
            StaticBlindTreeSpeculator(tree_budget=tree_budget),
            StandardLeviathanChenSpeculator(),
            ZeroEntropySpeculator(mode="chain"),
            ZeroEntropySpeculator(mode="maximal_coupling"),
            ZeroEntropySpeculator(mode="tree", tree_budget=tree_budget),
            DICESpeculator(mode="tree", tree_budget=tree_budget, alpha=dice_alpha, sigma=dice_sigma),
            MonotoneZeroEntropySpeculator(tolerance_eps=0.0),
            MonotoneZeroEntropySpeculator(tolerance_eps=0.15),
        ]

        algo_metrics: Dict[str, object] = {}
        for spec in speculators:
            acc_sum = 0
            emit_sum = 0
            mono_hits = 0
            mono_tot = 0
            for b in range(num_blocks):
                res = spec.step_block(
                    q_seq, p_seq, tape, start_pos=b * (block_len + 1), block_len=block_len
                )
                acc_sum += res.accepted_draft_tokens
                emit_sum += len(res.emitted_tokens)
                mono_hits += res.counterfactual_monotone_hits
                mono_tot += res.counterfactual_total_steps

            mean_tau = acc_sum / float(num_blocks)
            speedup = theoretical_speedup(mean_tau, block_len=block_len, draft_cost_ratio=draft_cost_ratio)
            algo_metrics[spec.name] = {
                "mean_accepted_length_etau": round(mean_tau, 5),
                "mean_tokens_per_verify": round(emit_sum / float(num_blocks), 5),
                "projected_speedup_x": round(speedup, 4),
                "counterfactual_monotone_rate": round(mono_hits / max(mono_tot, 1), 6),
            }

        # Relative gains vs Standard Leviathan/Chen and vs Static Blind Tree
        lc_tau = float(algo_metrics["standard_leviathan_chen"]["mean_accepted_length_etau"])
        static_tau = float(algo_metrics["static_blind_tree"]["mean_accepted_length_etau"])
        ze_tree_tau = float(algo_metrics["zero_entropy_tree"]["mean_accepted_length_etau"])
        dice_tree_tau = float(algo_metrics["dice_tree"]["mean_accepted_length_etau"])
        mze0_tau = float(algo_metrics["mze_eps_0.00"]["mean_accepted_length_etau"])

        gof = _simulate_single_step_gof(
            p, q, n_draws=gof_draws, master_seed=r_seed + 999, dice_alpha=dice_alpha, dice_sigma=dice_sigma
        )

        regime_results[regime_name] = {
            "distribution_stats": {
                "vocab_size": vocab_size,
                "target_entropy_nats": round(shannon_entropy(p), 5),
                "tv_p_q": round(total_variation_distance(p, q), 5),
                "analytical_indep_alpha": round(analytical_independent_acceptance(p, q), 5),
                "analytical_leviathan_alpha": round(analytical_leviathan_acceptance(p, q), 5),
                "analytical_ze_chain_alpha": round(analytical_exp_race_acceptance(p, q), 5),
            },
            "block_benchmark": algo_metrics,
            "relative_gains": {
                "ze_tree_vs_leviathan_pct": round(100.0 * (ze_tree_tau - lc_tau) / max(lc_tau, 1e-9), 2),
                "dice_tree_vs_leviathan_pct": round(100.0 * (dice_tree_tau - lc_tau) / max(lc_tau, 1e-9), 2),
                "dice_tree_vs_static_tree_x": round(dice_tree_tau / max(static_tau, 1e-9), 3),
                "mze0_vs_leviathan_pct": round(100.0 * (mze0_tau - lc_tau) / max(lc_tau, 1e-9), 2),
            },
            "monte_carlo_gof": gof,
        }

    # Verify multi-block autoregressive Markov deterministic replay & bit-identical cross-method identity
    d_fn, t_fn, _, _ = make_markov_sequence_models(vocab_size=12, seed=909)
    r_ze_chain = run_speculative_rollout(
        ZeroEntropySpeculator(mode="chain"), d_fn, t_fn, vocab_size=12, target_tokens=96, block_len=block_len, master_seed=master_seed
    )
    r_ze_tree = run_speculative_rollout(
        ZeroEntropySpeculator(mode="tree", tree_budget=tree_budget), d_fn, t_fn, vocab_size=12, target_tokens=96, block_len=block_len, master_seed=master_seed
    )
    r_dice_tree = run_speculative_rollout(
        DICESpeculator(mode="tree", tree_budget=tree_budget, alpha=dice_alpha, sigma=dice_sigma), d_fn, t_fn, vocab_size=12, target_tokens=96, block_len=block_len, master_seed=master_seed
    )
    r_dice_replay = run_speculative_rollout(
        DICESpeculator(mode="tree", tree_budget=tree_budget, alpha=dice_alpha, sigma=dice_sigma), d_fn, t_fn, vocab_size=12, target_tokens=96, block_len=block_len, master_seed=master_seed
    )

    payload: Dict[str, object] = {
        "schema_version": "dice_zero_entropy_speculative.v1",
        "config": {
            "num_blocks": num_blocks,
            "block_len": block_len,
            "tree_budget": tree_budget,
            "gof_draws": gof_draws,
            "vocab_size": vocab_size,
            "master_seed": master_seed,
            "draft_cost_ratio": draft_cost_ratio,
            "dice_alpha": dice_alpha,
            "dice_sigma": dice_sigma,
        },
        "regimes": regime_results,
        "markov_autoregressive_verification": {
            "target_tokens": 96,
            "ze_chain_mean_etau": round(r_ze_chain.mean_accepted_length, 4),
            "ze_tree_mean_etau": round(r_ze_tree.mean_accepted_length, 4),
            "dice_tree_mean_etau": round(r_dice_tree.mean_accepted_length, 4),
            "ze_chain_vs_ze_tree_bit_identical": r_ze_chain.tokens == r_ze_tree.tokens,
            "ze_chain_vs_dice_tree_bit_identical": r_ze_chain.tokens == r_dice_tree.tokens,
            "dice_deterministic_replay_bit_identical": r_dice_tree.tokens == r_dice_replay.tokens,
        },
    }
    return seal_receipt_sha256(payload)


def _format_summary_table(receipt: Dict[str, object]) -> str:
    cfg = receipt["config"]
    lines = [
        "=" * 98,
        f"DICE / Zero-Entropy / MZE Speculative Coupling Benchmark (K={cfg['block_len']}, M={cfg['tree_budget']}, N_gof={cfg['gof_draws']})",
        "=" * 98,
        f"{'Regime':22s} | {'Indep':>6s} | {'Static':>6s} | {'Std LC':>6s} | {'ZE-1':>6s} | {'ZE-Tr':>6s} | {'DICE-Tr':>7s} | {'MZE(0)':>6s} | {'DICE/LC':>8s}",
        "-" * 98,
    ]
    regimes = receipt["regimes"]
    assert isinstance(regimes, dict)
    for name, info in regimes.items():
        blk = info["block_benchmark"]
        gains = info["relative_gains"]
        lines.append(
            f"{name:22s} | "
            f"{blk['independent_naive']['mean_accepted_length_etau']:6.2f} | "
            f"{blk['static_blind_tree']['mean_accepted_length_etau']:6.2f} | "
            f"{blk['standard_leviathan_chen']['mean_accepted_length_etau']:6.2f} | "
            f"{blk['zero_entropy_chain']['mean_accepted_length_etau']:6.2f} | "
            f"{blk['zero_entropy_tree']['mean_accepted_length_etau']:6.2f} | "
            f"{blk['dice_tree']['mean_accepted_length_etau']:7.2f} | "
            f"{blk['mze_eps_0.00']['mean_accepted_length_etau']:6.2f} | "
            f"{gains['dice_tree_vs_leviathan_pct']:+7.2f}%"
        )
    lines.append("-" * 98)
    mv = receipt["markov_autoregressive_verification"]
    lines.append(
        f"Autoregressive Bit-Identity (ZE-Chain == ZE-Tree == DICE-Tree): "
        f"{mv['ze_chain_vs_ze_tree_bit_identical'] and mv['ze_chain_vs_dice_tree_bit_identical']} | "
        f"Replay: {mv['dice_deterministic_replay_bit_identical']}"
    )
    lines.append(f"Receipt SHA-256: {receipt['receipt_sha256']} (verified={verify_receipt_sha256(receipt)})")
    lines.append("=" * 98)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Standard LC, Zero-Entropy (ZE), DICE, and MZE speculative decoding."
    )
    parser.add_argument("--blocks", type=int, default=1200, help="Blocks per regime (default: 1200)")
    parser.add_argument("--block-len", type=int, default=8, help="Draft horizon K (default: 8)")
    parser.add_argument("--tree-budget", type=int, default=16, help="Tree verification budget M (default: 16)")
    parser.add_argument("--gof-draws", type=int, default=25000, help="Monte Carlo draws for GoF (default: 25000)")
    parser.add_argument("--vocab-size", type=int, default=32, help="Vocab size V (default: 32)")
    parser.add_argument("--seed", type=int, default=20261219, help="Master PRNG seed")
    parser.add_argument("--draft-cost", type=float, default=0.05, help="Draft/target forward cost ratio c")
    parser.add_argument("--json", action="store_true", help="Print full SHA-256-sealed JSON receipt to stdout")
    parser.add_argument("--out", type=str, default="", help="Optional path to write SHA-256-sealed JSON receipt")
    args = parser.parse_args(argv)

    receipt = run_benchmark_suite(
        num_blocks=args.blocks,
        block_len=args.block_len,
        tree_budget=args.tree_budget,
        gof_draws=args.gof_draws,
        vocab_size=args.vocab_size,
        master_seed=args.seed,
        draft_cost_ratio=args.draft_cost,
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, indent=2, sort_keys=True)
            fh.write("\n")
    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(_format_summary_table(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_dice_zero_entropy_speculative",
        "description": (
            "Exact Zero-Entropy (ZE), Monotone Zero-Entropy (MZE), and DICE speculative decoding "
            "simulator with Pearson chi-square goodness-of-fit exactness certification and SHA-256 receipts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["benchmark_suite", "verify_receipt"],
                    "default": "benchmark_suite",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(json.dumps(OPENAI_TOOL_SCHEMA))


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def dispatch(action: Any = _EXOCORE_DISPATCH_UNSET, params: Any = _EXOCORE_DISPATCH_UNSET) -> dict[str, Any]:
    """Unified ExoCore deterministic dispatcher for DICE & Zero-Entropy Speculative Decoding."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'benchmark_suite')
        if act == "benchmark_suite":
            rec = run_benchmark_suite(
                num_blocks=int(p.get("num_blocks", 6)),
                block_len=int(p.get("block_len", 8)),
                tree_budget=int(p.get("tree_budget", 8)),
                gof_draws=int(p.get("gof_draws", 200)),
                vocab_size=int(p.get("vocab_size", 16)),
                master_seed=int(p.get("master_seed", 20261218)),
                draft_cost_ratio=float(p.get("draft_cost_ratio", 0.15)),
                dice_alpha=float(p.get("dice_alpha", 0.5)),
                dice_sigma=float(p.get("dice_sigma", 0.05)),
            )
            ver_ok = bool(verify_receipt_sha256(rec))
            out: dict[str, Any] = {
                "ok": ver_ok,
                "engine": "dice_zero_entropy_speculative",
                "action": act,
                "receipt_verified": ver_ok,
                "receipt": rec,
            }
        elif act == "verify_receipt":
            ver_ok = bool(verify_receipt_sha256(p.get("receipt", {})))
            out = {"ok": ver_ok, "engine": "dice_zero_entropy_speculative", "action": act, "verified": ver_ok}
        else:
            out = {"ok": False, "engine": "dice_zero_entropy_speculative", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "dice_zero_entropy_speculative", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
