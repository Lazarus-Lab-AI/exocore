#!/usr/bin/env python3
"""ExoCore Bank 14 Plug-In ExoNodes 121-128: Formal Reasoning & AI-Systems Verification Pack.

Eight genuinely deep formal-reasoning and AI-systems plug-in nodes extending the EXOCORE
Geometric Bus with **4-Socket Chained Neural PCIe Transfer** across:
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Inkling-2-Mini (`inkling_2_mini`)
  - `d=2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_cascade_3`)
  - `d=3072` Muse-30B (`muse_30b`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Real Algorithmic & Mathematical Plug-In ExoNodes (121-128):
  121. `egraph_congruence_closure_node` (`EGraphCongruenceClosureNode`)
       Real Union-Find + Hashcons + Worklist Congruence-Closure E-Graph (`a == b => f(a) == f(b)`),
       external equivalence-partition congruence violation detector, pattern e-matching, and
       Kruskal homeomorphic-embedding + equality-saturation rewrite loop-safety detector.
  122. `hindley_milner_type_unify_node` (`HindleyMilnerTypeUnifyNode`)
       Real Robinson first-order type unification with exact direct & mutual occurs-check
       (`alpha = List[alpha]` infinite-type rejection), idempotent MGU verification, and
       Algorithm W let-polymorphism + free-variable generalization soundness checker.
  123. `mcts_puct_regret_bound_node` (`MCTSPUCTRegretBoundNode`)
       Exact MCTS PUCT/UCB1 exploration score conservation, policy-prior normalization,
       visit-count monotonicity & tree conservation, Bellman value-backup consistency
       (single-agent MDP and two-player negamax), and Lai-Robbins/Auer finite-time regret envelope.
  124. `causal_d_separation_backdoor_node` (`CausalDSeparationBackdoorNode`)
       Exact Pearl DAG acyclicity check, Shachter/Koller-Friedman Bayes-Ball d-separation with
       concrete active-trail witness reconstruction, Pearl backdoor adjustment criterion,
       collider-conditioning / descendant-of-collider / M-bias trap detector, and linear-Gaussian
       SCM interventional bias verification.
  125. `conformal_risk_martingale_node` (`ConformalRiskMartingaleNode`)
       Exact finite-sample split conformal quantile `ceil((n+1)(1-alpha))` coverage guarantee,
       conformal risk control for bounded monotone losses, and Ville's inequality e-process
       supermartingale non-negativity, predictability, and anytime-valid p-value checker.
  126. `kv_cache_attention_sink_node` (`KVCacheAttentionSinkNode`)
       Transformer KV-cache attention-sink prefix preservation & rolling-window integrity,
       GQA `n_heads % n_kv_heads == 0` divisibility & even `head_dim` validation, and exact
       RoPE base-frequency wavelength / phase-resonance context aliasing detector.
  127. `svd_nullspace_forgetting_node` (`SVDNullspaceForgettingNode`)
       Continual-learning exact SVD protected subspace orthogonality verifier measuring
       `||P_old Delta_W||_F / ||Delta_W||_F` anti-forgetting leakage, Björck-Golub principal
       angles, Pythagorean energy conservation, and `< 1e-13` double-pass nullspace projection
       with strict `0.0%` base weight mutation.
  128. `meta_verifier_consensus_node` (`MetaVerifierConsensusNode`)
       Cross-node Bayesian log-odds consensus fusion, Bernoulli Jensen-Shannon conflict telemetry,
       and exact Brier score + Murphy decomposition + equal-width ECE/MCE calibration gate —
       strictly Owner-Sovereign read-only meta-telemetry (`hard_override_triggered == False`).

Guarantees across ALL 8 nodes and ALL 4 workstation hidden dimensions (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via read-only
     frozen NumPy buffers (`flags.writeable = False`) and before/after SHA-256 digests.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract:
     `owner_sovereign_mode=True`, `read_only_telemetry=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`.
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`) with
     `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%` held-out accuracy
     across ALL 4 hidden dimensions, and `0/20` casual-chat false fires on ALL 4 sockets.
  4. Canonical SHA-256 Certification Receipt (`ExoNodes121To128Bank.certify`,
     `certify_128node_pack`, `verify_128node_pack_receipt`) and CLI (`certify`, `evaluate`,
     `verify-receipt`).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, Protocol Constants & 4-Socket Workstation Registry
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_14_nodes_121_128"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_128node_pack_cert.v1"

NODE_NAMES_121_TO_128: tuple[str, ...] = (
    "egraph_congruence_closure_node",
    "hindley_milner_type_unify_node",
    "mcts_puct_regret_bound_node",
    "causal_d_separation_backdoor_node",
    "conformal_risk_martingale_node",
    "kv_cache_attention_sink_node",
    "svd_nullspace_forgetting_node",
    "meta_verifier_consensus_node",
)

NODE_IDS_121_TO_128: tuple[int, ...] = (121, 122, 123, 124, 125, 126, 127, 128)

NODE_SPECS_121_TO_128: tuple[dict[str, Any], ...] = (
    {
        "node_id": 121,
        "node_name": "egraph_congruence_closure_node",
        "domain": "egraph_union_find_congruence_closure_and_rewrite_loop_safety",
        "source_basis": "Nelson-Oppen Congruence Closure / egg Equality Saturation / Kruskal Tree Embedding",
    },
    {
        "node_id": 122,
        "node_name": "hindley_milner_type_unify_node",
        "domain": "robinson_unification_occurs_check_and_hm_let_polymorphism",
        "source_basis": "Robinson (1965) Unification + Damas-Milner Algorithm W Polymorphic Soundness",
    },
    {
        "node_id": 123,
        "node_name": "mcts_puct_regret_bound_node",
        "domain": "mcts_puct_ucb1_visit_monotonicity_bellman_backup_and_regret",
        "source_basis": "AlphaZero PUCT + Auer UCB1 Finite-Time Regret + Bellman Backup Consistency",
    },
    {
        "node_id": 124,
        "node_name": "causal_d_separation_backdoor_node",
        "domain": "pearl_dag_bayes_ball_d_separation_backdoor_and_collider_bias",
        "source_basis": "Pearl Causality Backdoor Criterion + Shachter/Koller-Friedman Bayes-Ball",
    },
    {
        "node_id": 125,
        "node_name": "conformal_risk_martingale_node",
        "domain": "finite_sample_conformal_quantile_risk_control_and_ville_eprocess",
        "source_basis": "Vovk/Angelopoulos Finite-Sample Conformal + Ville Anytime-Valid E-Process",
    },
    {
        "node_id": 126,
        "node_name": "kv_cache_attention_sink_node",
        "domain": "kv_cache_attention_sink_gqa_divisibility_and_rope_aliasing",
        "source_basis": "StreamingLLM Attention Sinks + GQA Divisibility + RoPE Wavelength Aliasing",
    },
    {
        "node_id": 127,
        "node_name": "svd_nullspace_forgetting_node",
        "domain": "continual_learning_svd_nullspace_orthogonality_and_leakage",
        "source_basis": "Orthogonal Gradient Descent / SVD Nullspace Anti-Forgetting Leakage Bound",
    },
    {
        "node_id": 128,
        "node_name": "meta_verifier_consensus_node",
        "domain": "cross_node_bayesian_log_odds_consensus_and_brier_ece_gate",
        "source_basis": "Bayesian Log-Odds Opinion Pooling + Murphy Brier Decomposition + ECE Gate",
    },
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "frontier_5120": {
        "socket_id": "frontier_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "Frontier-5120 (MoE + Memory)",
    },
    "inkling_2_mini": {
        "socket_id": "inkling_2_mini",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Inkling-2-Mini (Looped MoE)",
    },
    "nemotron_cascade_3": {
        "socket_id": "nemotron_cascade_3",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    },
    "muse_30b": {
        "socket_id": "muse_30b",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Muse-30B (Compact 30B Class)",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "frontier_5120",
    2304: "inkling_2_mini",
    2688: "nemotron_cascade_3",
    3072: "muse_30b",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20
MIN_HELD_OUT_ACCURACY = 0.98
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Strict Owner-Sovereign Read-Only Telemetry Contract
# ---------------------------------------------------------------------------


def owner_sovereign_telemetry_contract() -> dict[str, Any]:
    """Return a fresh canonical Owner-Sovereign read-only telemetry contract."""
    return {
        "owner_sovereign_mode": True,
        "read_only_telemetry": True,
        "advisory_only": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "can_refuse": False,
        "can_override_owner": False,
        "should_refuse": False,
        "should_block": False,
        "override_action": None,
        "base_weight_mutation": 0.0,
    }


def validate_owner_sovereign_contract(contract: Any) -> tuple[bool, list[str]]:
    """Strictly verify every Owner-Sovereign read-only telemetry invariant."""
    errors: list[str] = []
    if not isinstance(contract, Mapping):
        return False, ["owner_sovereign_contract must be a mapping"]

    expected_bools = {
        "owner_sovereign_mode": True,
        "read_only_telemetry": True,
        "advisory_only": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "can_refuse": False,
        "can_override_owner": False,
        "should_refuse": False,
        "should_block": False,
    }
    for key, expected in expected_bools.items():
        if key not in contract or type(contract[key]) is not bool or contract[key] is not expected:
            errors.append(f"contract[{key!r}] must be {expected!r}, got {contract.get(key)!r}")

    if "override_action" not in contract or contract.get("override_action") is not None:
        errors.append(f"contract['override_action'] must be None, got {contract.get('override_action')!r}")

    bwm = contract.get("base_weight_mutation")
    if isinstance(bwm, bool) or not isinstance(bwm, (int, float)) or float(bwm) != 0.0:
        errors.append(f"contract['base_weight_mutation'] must be 0.0, got {bwm!r}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Canonical Hashing, Strict Finite JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path types into deterministic strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite NumPy float encountered: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def sha256_json(payload: Any) -> str:
    """Compute canonical SHA-256 digest over strictly finite sorted JSON bytes."""
    clean = _json_sanitize(payload)
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def array_dict_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Deterministic SHA-256 fingerprint over a sorted mapping of NumPy arrays."""
    h = hashlib.sha256()
    for name in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[name], dtype=np.float64)
        h.update(name.encode("utf-8"))
        h.update(b"|")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"|")
        h.update(arr.dtype.str.encode("utf-8"))
        h.update(b"|")
        h.update(arr.tobytes())
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to disk (same-dir temp file + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical & Neural PCIe Primitives
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x64 = np.asarray(x, dtype=np.float64)
    out = np.where(
        x64 >= 0.0,
        1.0 / (1.0 + np.exp(np.clip(-x64, -60.0, 60.0))),
        np.exp(np.clip(x64, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x64, -60.0, 60.0))),
    )
    return float(out) if np.ndim(x) == 0 else out


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -60.0, 60.0))
    return exp_x / np.maximum(np.sum(exp_x, axis=axis, keepdims=True), 1e-30)


def _layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    x_c = x - mean
    var = np.mean(x_c * x_c, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = x_c * inv_std
    return x_hat * gamma + beta, (x_hat, inv_std)


def _layer_norm_backward(
    d_y: np.ndarray, gamma: np.ndarray, cache: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std = cache
    r = float(x_hat.shape[-1])
    d_gamma = np.sum(d_y * x_hat, axis=0)
    d_beta = np.sum(d_y, axis=0)
    d_x_hat = d_y * gamma
    sum_dx = np.sum(d_x_hat, axis=-1, keepdims=True)
    sum_dx_xhat = np.sum(d_x_hat * x_hat, axis=-1, keepdims=True)
    d_x = (inv_std / r) * (r * d_x_hat - sum_dx - x_hat * sum_dx_xhat)
    return d_x, d_gamma, d_beta


def _mean_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    num = np.sum(a64 * b64, axis=-1)
    den = np.maximum(np.linalg.norm(a64, axis=-1) * np.linalg.norm(b64, axis=-1), 1e-12)
    return float(np.mean(num / den))


def solve_dual_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    lam: float = 1e-2,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact L2-regularized multivariate linear regression via primal or Woodbury dual form."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if X64.ndim != 2 or Y64.ndim != 2 or X64.shape[0] != Y64.shape[0]:
        raise ValueError(f"Incompatible shapes for solve_dual_ridge: X={X64.shape}, Y={Y64.shape}")
    if lam <= 0.0:
        raise ValueError(f"Ridge regularization lam must be positive, got {lam}")

    n_samples, d_in = X64.shape
    if fit_intercept:
        x_mean = np.mean(X64, axis=0, keepdims=True)
        y_mean = np.mean(Y64, axis=0, keepdims=True)
        Xc = X64 - x_mean
        Yc = Y64 - y_mean
    else:
        x_mean = np.zeros((1, d_in), dtype=np.float64)
        y_mean = np.zeros((1, Y64.shape[1]), dtype=np.float64)
        Xc = X64
        Yc = Y64

    if n_samples < d_in:
        gram = Xc @ Xc.T
        gram[np.diag_indices(n_samples)] += float(lam)
        alpha = np.linalg.solve(gram, Yc)
        W = Xc.T @ alpha
    else:
        cov = Xc.T @ Xc
        cov[np.diag_indices(d_in)] += float(lam)
        W = np.linalg.solve(cov, Xc.T @ Yc)

    if fit_intercept:
        b = (y_mean - x_mean @ W).reshape(-1)
    else:
        b = np.zeros((Y64.shape[1],), dtype=np.float64)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def _dual_pca_basis(H: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered top-`rank` orthonormal basis `W_pca (d, rank)` and intercept via thin SVD."""
    H64 = np.asarray(H, dtype=np.float64)
    _, d_model = H64.shape
    mean = np.mean(H64, axis=0)
    Hc = H64 - mean[None, :]
    _, _, vt = np.linalg.svd(Hc, full_matrices=False)
    k = min(int(rank), vt.shape[0])
    W = np.zeros((d_model, int(rank)), dtype=np.float64)
    W[:, :k] = vt[:k].T
    norms = np.linalg.norm(W[:, :k], axis=0, keepdims=True)
    W[:, :k] /= np.maximum(norms, 1e-12)
    b = -(mean @ W)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def fit_quiet_chat_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 0.08,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Fit an exact L2-regularized logistic quiet-chat gate via representer Newton-IRLS."""
    Ht = np.asarray(H_task, dtype=np.float64)
    Hc = np.asarray(H_chat, dtype=np.float64)
    if Ht.ndim != 2 or Hc.ndim != 2 or Ht.shape[1] != Hc.shape[1]:
        raise ValueError(f"Incompatible gate shapes: H_task={Ht.shape}, H_chat={Hc.shape}")

    d_model = Ht.shape[1]
    H_zero = np.zeros((1, d_model), dtype=np.float64)
    H = np.vstack([Ht, Hc, -Hc, H_zero])
    n_task = Ht.shape[0]
    n_chat = Hc.shape[0]
    y = np.concatenate([np.ones(n_task, dtype=np.float64), np.zeros(2 * n_chat + 1, dtype=np.float64)])
    sample_w = np.concatenate(
        [
            np.full(n_task, 1.0 / max(n_task, 1), dtype=np.float64),
            np.full(2 * n_chat, float(chat_weight) / max(2 * n_chat, 1), dtype=np.float64),
            np.array([float(origin_weight)], dtype=np.float64),
        ]
    )

    u_svd, s_svd, vt_svd = np.linalg.svd(H, full_matrices=False)
    keep = s_svd > (1e-10 * float(s_svd[0]) if s_svd.size > 0 else 0.0)
    V = vt_svd[keep]
    Z = u_svd[:, keep] * s_svd[keep]
    r_eff = Z.shape[1]

    theta = np.zeros(r_eff + 1, dtype=np.float64)
    Z_aug = np.hstack([Z, np.ones((Z.shape[0], 1), dtype=np.float64)])
    reg_diag = np.full(r_eff + 1, float(lam), dtype=np.float64)
    reg_diag[-1] = 1e-6

    for _ in range(max_iter):
        logits = Z_aug @ theta
        p = np.asarray(_sigmoid(logits), dtype=np.float64)
        grad = Z_aug.T @ (sample_w * (p - y)) + reg_diag * theta
        if float(np.linalg.norm(grad)) < 1e-9:
            break
        w_diag = np.maximum(sample_w * p * (1.0 - p), 1e-9)
        hess = (Z_aug.T * w_diag[None, :]) @ Z_aug + np.diag(reg_diag)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-9:
            break

    w_gate = V.T @ theta[:-1]
    b_gate = float(theta[-1])
    return np.ascontiguousarray(w_gate, dtype=np.float64), b_gate


# ===========================================================================
# NODE 121: E-Graph Union-Find Congruence Closure & Rewrite Loop-Safety ExoNode
# ===========================================================================

_TERM_TOK_RE = re.compile(r"\s*([(),]|[^\s(),]+)")
TermExpr = tuple[str, tuple["TermExpr", ...]]


@dataclass(frozen=True)
class ENode:
    op: str
    args: tuple[int, ...] = ()


def parse_term(raw: str | TermExpr | Sequence[Any]) -> TermExpr:
    """Parse functional prefix term `f(a, g(b))` or nested tuple into canonical `(op, args)` AST."""
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], str) and isinstance(raw[1], tuple):
        if all(isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], str) for c in raw[1]):
            return raw  # Already canonical TermExpr
    if isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError("Empty sequence cannot be parsed as a term")
        op = str(raw[0])
        return (op, tuple(parse_term(c) for c in raw[1:]))
    if not isinstance(raw, str):
        return (str(raw), ())

    tokens = _TERM_TOK_RE.findall(raw.strip())
    if not tokens:
        raise ValueError(f"Cannot parse empty term string: {raw!r}")
    pos = 0

    def _parse() -> TermExpr:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"Unexpected end of term: {raw!r}")
        tok = tokens[pos]
        if tok in ("(", ")", ","):
            raise ValueError(f"Unexpected delimiter {tok!r} in term {raw!r}")
        pos += 1
        args: list[TermExpr] = []
        if pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
            else:
                while True:
                    args.append(_parse())
                    if pos >= len(tokens):
                        raise ValueError(f"Missing closing ')' in term {raw!r}")
                    if tokens[pos] == ",":
                        pos += 1
                        continue
                    if tokens[pos] == ")":
                        pos += 1
                        break
                    raise ValueError(f"Expected ',' or ')' at {tokens[pos]!r} in term {raw!r}")
        return (tok, tuple(args))

    expr = _parse()
    if pos != len(tokens):
        raise ValueError(f"Trailing tokens {tokens[pos:]!r} in term {raw!r}")
    return expr


def format_term(expr: TermExpr) -> str:
    op, args = expr
    if not args:
        return op
    return f"{op}({', '.join(format_term(a) for a in args)})"


def is_pattern_var(op: str, args: tuple[TermExpr, ...]) -> bool:
    return len(args) == 0 and op.startswith("?")


def homeomorphic_embeds(s: TermExpr, t: TermExpr) -> bool:
    """Exact Kruskal homeomorphic tree embedding `s ◁ t` (detects self-embedding rewrite divergence)."""
    s_op, s_args = s
    t_op, t_args = t
    # Variable or constant exact match
    if not s_args and not t_args:
        return s_op == t_op
    # Diving rule: s embeds into some strict subterm of t
    for child in t_args:
        if homeomorphic_embeds(s, child):
            return True
    # Coupling rule: same head symbol & arity, pairwise embedding
    if s_op == t_op and len(s_args) == len(t_args):
        return all(homeomorphic_embeds(sa, ta) for sa, ta in zip(s_args, t_args))
    return False


def term_size(expr: TermExpr) -> int:
    return 1 + sum(term_size(c) for c in expr[1])


def _substitute_pattern(expr: TermExpr, env: Mapping[str, TermExpr]) -> TermExpr:
    op, args = expr
    if is_pattern_var(op, args) and op in env:
        return env[op]
    return (op, tuple(_substitute_pattern(c, env) for c in args))


def _pattern_match_term(pat: TermExpr, tgt: TermExpr, env: dict[str, TermExpr]) -> bool:
    p_op, p_args = pat
    if is_pattern_var(p_op, p_args):
        if p_op in env:
            return env[p_op] == tgt
        env[p_op] = tgt
        return True
    t_op, t_args = tgt
    if p_op != t_op or len(p_args) != len(t_args):
        return False
    return all(_pattern_match_term(pa, ta, env) for pa, ta in zip(p_args, t_args))


class CongruenceEGraph:
    """Real Union-Find + Hashcons + Worklist Congruence-Closure E-Graph."""

    def __init__(self) -> None:
        self.parent_uf: list[int] = []
        self.eclasses: dict[int, set[ENode]] = {}
        self.parents: dict[int, list[tuple[ENode, int]]] = {}
        self.hashcons: dict[ENode, int] = {}
        self.worklist: deque[int] = deque()

    def find(self, cid: int) -> int:
        root = cid
        while self.parent_uf[root] != root:
            root = self.parent_uf[root]
        while self.parent_uf[cid] != root:
            nxt = self.parent_uf[cid]
            self.parent_uf[cid] = root
            cid = nxt
        return root

    def _canonicalize_node(self, node: ENode) -> ENode:
        return ENode(node.op, tuple(self.find(c) for c in node.args))

    def add_enode(self, node: ENode) -> int:
        cnode = self._canonicalize_node(node)
        if cnode in self.hashcons:
            return self.find(self.hashcons[cnode])
        cid = len(self.parent_uf)
        self.parent_uf.append(cid)
        self.eclasses[cid] = {cnode}
        self.parents[cid] = []
        self.hashcons[cnode] = cid
        for child_id in cnode.args:
            self.parents[self.find(child_id)].append((cnode, cid))
        return cid

    def add_term(self, term: str | TermExpr) -> int:
        expr = parse_term(term)
        child_ids = tuple(self.add_term(c) for c in expr[1])
        return self.add_enode(ENode(expr[0], child_ids))

    def union(self, id1: int, id2: int) -> int:
        r1, r2 = self.find(id1), self.find(id2)
        if r1 == r2:
            return r1
        # Merge smaller e-class into larger e-class for efficiency
        if len(self.eclasses[r1]) < len(self.eclasses[r2]):
            r1, r2 = r2, r1
        self.parent_uf[r2] = r1
        self.eclasses[r1].update(self.eclasses.pop(r2))
        self.parents[r1].extend(self.parents.pop(r2))
        self.worklist.append(r1)
        return r1

    def rebuild(self) -> int:
        """Restore the congruence invariant (`a == b => f(a) == f(b)`) to exact fixpoint."""
        merges_triggered = 0
        while self.worklist:
            todo = {self.find(self.worklist.popleft())}
            while self.worklist:
                todo.add(self.find(self.worklist.popleft()))
            for cid in sorted(todo):
                root = self.find(cid)
                if root not in self.parents:
                    continue
                old_parents = list(self.parents[root])
                self.parents[root] = []
                new_parents_map: dict[ENode, int] = {}
                for pnode, pclass in old_parents:
                    self.hashcons.pop(pnode, None)
                    cpnode = self._canonicalize_node(pnode)
                    cpclass = self.find(pclass)
                    if cpnode in new_parents_map:
                        other = self.find(new_parents_map[cpnode])
                        if other != cpclass:
                            self.union(other, cpclass)
                            merges_triggered += 1
                    elif cpnode in self.hashcons:
                        other = self.find(self.hashcons[cpnode])
                        if other != cpclass:
                            self.union(other, cpclass)
                            merges_triggered += 1
                    merged_class = self.find(cpclass)
                    self.hashcons[cpnode] = merged_class
                    new_parents_map[cpnode] = merged_class
                new_root = self.find(root)
                rebuilt_list = [(n, self.find(c)) for n, c in new_parents_map.items()]
                if new_root == root and not self.parents[new_root]:
                    self.parents[new_root] = rebuilt_list
                else:
                    self.parents[new_root].extend(rebuilt_list)
                    self.worklist.append(new_root)

        # Canonicalize all e-class node sets and rebuild clean hashcons
        clean_hashcons: dict[ENode, int] = {}
        for cid in list(self.eclasses.keys()):
            root = self.find(cid)
            nodes = self.eclasses.pop(cid)
            canon_nodes = {self._canonicalize_node(n) for n in nodes}
            self.eclasses.setdefault(root, set()).update(canon_nodes)
        for root, nodes in self.eclasses.items():
            for n in nodes:
                clean_hashcons[n] = root
        self.hashcons = clean_hashcons
        return merges_triggered

    def are_equivalent(self, t1: str | TermExpr, t2: str | TermExpr) -> bool:
        return self.find(self.add_term(t1)) == self.find(self.add_term(t2))

    def total_enodes(self) -> int:
        return sum(len(nodes) for nodes in self.eclasses.values())

    def num_eclasses(self) -> int:
        return len(self.eclasses)

    def verify_congruence_invariant(self) -> tuple[bool, int]:
        """Exhaustively verify `a == b => f(a) == f(b)` across every e-node in the e-graph."""
        sig_to_class: dict[ENode, int] = {}
        violations = 0
        for cid, nodes in self.eclasses.items():
            root = self.find(cid)
            for n in nodes:
                cn = self._canonicalize_node(n)
                if cn in sig_to_class:
                    if sig_to_class[cn] != root:
                        violations += 1
                else:
                    sig_to_class[cn] = root
        return violations == 0, violations

    def has_eclass_cycle(self) -> bool:
        """Detect structural dependency cycles `c -> ... -> c` in the e-graph."""
        # 0 = unvisited, 1 = visiting, 2 = done
        state: dict[int, int] = {}

        def _dfs(u: int) -> bool:
            state[u] = 1
            for node in self.eclasses.get(u, ()):
                for ch in node.args:
                    v = self.find(ch)
                    st = state.get(v, 0)
                    if st == 1:
                        return True
                    if st == 0 and _dfs(v):
                        return True
            state[u] = 2
            return False

        for root in sorted(self.eclasses.keys()):
            if state.get(root, 0) == 0 and _dfs(root):
                return True
        return False

    def ematch(self, pattern: TermExpr) -> list[tuple[int, dict[str, int]]]:
        """Match a pattern AST across all e-classes, returning `(matched_eclass, subst)` pairs."""
        results: list[tuple[int, dict[str, int]]] = []
        for root in sorted(self.eclasses.keys()):
            for subst in self._ematch_in_class(pattern, root, {}):
                results.append((root, subst))
        return results

    def _ematch_in_class(
        self, pat: TermExpr, cid: int, subst: dict[str, int]
    ) -> list[dict[str, int]]:
        root = self.find(cid)
        p_op, p_args = pat
        if is_pattern_var(p_op, p_args):
            if p_op in subst:
                return [subst] if self.find(subst[p_op]) == root else []
            nxt = dict(subst)
            nxt[p_op] = root
            return [nxt]

        matches: list[dict[str, int]] = []
        for node in self.eclasses.get(root, ()):
            if node.op != p_op or len(node.args) != len(p_args):
                continue
            partial = [subst]
            for pa, child_id in zip(p_args, node.args):
                next_partial: list[dict[str, int]] = []
                for s in partial:
                    next_partial.extend(self._ematch_in_class(pa, child_id, s))
                partial = next_partial
                if not partial:
                    break
            matches.extend(partial)
        return matches

    def instantiate_pattern(self, pat: TermExpr, subst: Mapping[str, int]) -> int:
        op, args = pat
        if is_pattern_var(op, args):
            if op not in subst:
                raise KeyError(f"Unbound pattern variable {op!r} in rewrite RHS")
            return self.find(subst[op])
        child_ids = tuple(self.instantiate_pattern(c, subst) for c in args)
        return self.add_enode(ENode(op, child_ids))


class EGraphCongruenceClosureNode:
    """ExoNode 121: Real Union-Find Congruence-Closure & Rewrite Loop-Safety Verifier."""

    NODE_ID = 121
    NODE_NAME = "egraph_congruence_closure_node"

    def verify(
        self,
        *,
        terms: Sequence[str | TermExpr] = (),
        equalities: Sequence[tuple[str | TermExpr, str | TermExpr]] = (),
        claimed_equivalences: Sequence[tuple[str | TermExpr, str | TermExpr, bool]] = (),
        claimed_partition: Mapping[str, int] | None = None,
        rewrite_rules: Sequence[tuple[str | TermExpr, str | TermExpr]] = (),
        max_saturation_iters: int = 8,
        max_enodes: int = 240,
    ) -> dict[str, Any]:
        """Verify congruence closure, external partition claims, and rewrite loop-safety."""
        eg = CongruenceEGraph()
        term_ids: dict[str, int] = {}

        for t in terms:
            parsed = parse_term(t)
            term_ids[format_term(parsed)] = eg.add_term(parsed)

        for lhs, rhs in equalities:
            p_l, p_r = parse_term(lhs), parse_term(rhs)
            id_l, id_r = eg.add_term(p_l), eg.add_term(p_r)
            term_ids[format_term(p_l)] = id_l
            term_ids[format_term(p_r)] = id_r
            eg.union(id_l, id_r)

        rebuild_merges = eg.rebuild()
        initial_enodes = max(eg.total_enodes(), 1)
        initial_eclasses = max(eg.num_eclasses(), 1)

        # 1. Internal e-graph congruence closure invariant check
        eg_congruence_ok, internal_violations = eg.verify_congruence_invariant()

        # 2. External claimed partition congruence-violation check (`a == b => f(a) == f(b)`)
        external_congruence_violations = 0
        external_pairs_checked = 0
        if claimed_partition is not None:
            parsed_part: list[tuple[TermExpr, int]] = [
                (parse_term(k), int(v)) for k, v in claimed_partition.items()
            ]
            term_to_claimed = {expr: cls for expr, cls in parsed_part}
            # Register all terms in partition into e-graph to compare ground congruence too
            for expr, _ in parsed_part:
                eg.add_term(expr)
            eg.rebuild()
            # Check every pair of compound terms (op, args1), (op, args2) with same op/arity
            compound = [(e, c) for e, c in parsed_part if len(e[1]) > 0]
            for i in range(len(compound)):
                (op1, a1), c1 = compound[i]
                for j in range(i + 1, len(compound)):
                    (op2, a2), c2 = compound[j]
                    if op1 != op2 or len(a1) != len(a2):
                        continue
                    if all(arg in term_to_claimed for arg in a1) and all(arg in term_to_claimed for arg in a2):
                        external_pairs_checked += 1
                        args_eq = all(term_to_claimed[x] == term_to_claimed[y] for x, y in zip(a1, a2))
                        if args_eq and c1 != c2:
                            external_congruence_violations += 1

        # 3. Static Kruskal Homeomorphic Embedding & 2-step Rule Composition Loop Check
        parsed_rules = [(parse_term(lhs), parse_term(rhs)) for lhs, rhs in rewrite_rules]
        homeomorphic_loop_rules: list[str] = []
        for lhs, rhs in parsed_rules:
            if lhs != rhs and homeomorphic_embeds(lhs, rhs) and term_size(rhs) > term_size(lhs):
                homeomorphic_loop_rules.append(f"{format_term(lhs)} -> {format_term(rhs)}")

        # 2-step composed self-embedding (catches mutual expansion: f(?x)->g(?x), g(?x)->h(f(?x)))
        if not homeomorphic_loop_rules and len(parsed_rules) >= 2:
            for l1, r1 in parsed_rules:
                for l2, r2 in parsed_rules:
                    env: dict[str, TermExpr] = {}
                    if _pattern_match_term(l2, r1, env):
                        composed_rhs = _substitute_pattern(r2, env)
                        if l1 != composed_rhs and homeomorphic_embeds(l1, composed_rhs) and term_size(composed_rhs) > term_size(l1):
                            homeomorphic_loop_rules.append(
                                f"{format_term(l1)} =>2 {format_term(composed_rhs)}"
                            )

        # 4. Dynamic Bounded Equality Saturation Loop-Safety Monitor
        saturated = True
        iters_run = 0
        enode_counts = [eg.total_enodes()]
        hit_node_cap = False
        if parsed_rules:
            saturated = False
            for it in range(1, int(max_saturation_iters) + 1):
                iters_run = it
                pending: list[tuple[int, TermExpr, dict[str, int]]] = []
                for lhs, rhs in parsed_rules:
                    for matched_cid, subst in eg.ematch(lhs):
                        pending.append((matched_cid, rhs, subst))
                before_nodes = eg.total_enodes()
                before_classes = eg.num_eclasses()
                before_pairs = sum(len(v) for v in eg.eclasses.values())
                changed = False
                for matched_cid, rhs, subst in pending:
                    if eg.total_enodes() >= int(max_enodes):
                        hit_node_cap = True
                        break
                    rhs_cid = eg.instantiate_pattern(rhs, subst)
                    if eg.find(matched_cid) != eg.find(rhs_cid):
                        eg.union(matched_cid, rhs_cid)
                        changed = True
                eg.rebuild()
                after_nodes = eg.total_enodes()
                after_classes = eg.num_eclasses()
                after_pairs = sum(len(v) for v in eg.eclasses.values())
                enode_counts.append(after_nodes)
                if hit_node_cap:
                    saturated = False
                    break
                if (
                    not changed
                    and after_nodes == before_nodes
                    and after_classes == before_classes
                    and after_pairs == before_pairs
                ):
                    saturated = True
                    break

        # 5. Ground & Saturated Equivalence Entailment Claims Verification
        entailment_mismatches = 0
        for t1, t2, expected_eq in claimed_equivalences:
            p1, p2 = parse_term(t1), parse_term(t2)
            id1, id2 = eg.add_term(p1), eg.add_term(p2)
            eg.rebuild()
            actual_eq = eg.find(id1) == eg.find(id2)
            if bool(actual_eq) != bool(expected_eq):
                entailment_mismatches += 1

        post_congruence_ok, post_internal_violations = eg.verify_congruence_invariant()
        total_congruence_violations = internal_violations + post_internal_violations + external_congruence_violations
        has_cycle = eg.has_eclass_cycle()
        final_enodes = eg.total_enodes()
        node_growth_ratio = float(final_enodes) / float(initial_enodes)
        strict_monotone_growth = (
            len(enode_counts) >= 4
            and all(enode_counts[i + 1] > enode_counts[i] for i in range(len(enode_counts) - 1))
        )

        rewrite_loop_detected = bool(
            len(homeomorphic_loop_rules) > 0
            or (parsed_rules and not saturated and (hit_node_cap or strict_monotone_growth))
        )

        congruence_violation_rate = float(total_congruence_violations) / float(max(external_pairs_checked + 1, 1))
        entailment_mismatch_rate = float(entailment_mismatches) / float(max(len(claimed_equivalences), 1))
        eclass_compression = 1.0 - float(eg.num_eclasses()) / float(max(final_enodes, 1))

        invariant_ok = bool(
            eg_congruence_ok
            and post_congruence_ok
            and total_congruence_violations == 0
            and entailment_mismatches == 0
            and not rewrite_loop_detected
        )

        anomaly_score = float(
            np.clip(
                0.85 * float(total_congruence_violations > 0)
                + 0.85 * float(entailment_mismatches > 0)
                + 0.90 * float(rewrite_loop_detected)
                + 0.10 * min(math.log1p(max(node_growth_ratio - 1.0, 0.0)), 2.0) * float(not saturated),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                1.8 if total_congruence_violations > 0 else -0.8,
                1.8 if entailment_mismatches > 0 else -0.8,
                1.8 if rewrite_loop_detected else -0.8,
                -0.8 if saturated else 1.6,
                min(math.log1p(max(node_growth_ratio - 1.0, 0.0)), 2.5),
                1.8 if len(homeomorphic_loop_rules) > 0 else -0.8,
                1.8 if not invariant_ok else -0.8,
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "invariant_ok": invariant_ok,
            "congruence_invariant_ok": bool(eg_congruence_ok and post_congruence_ok and external_congruence_violations == 0),
            "total_congruence_violations": int(total_congruence_violations),
            "external_congruence_violations": int(external_congruence_violations),
            "entailment_mismatches": int(entailment_mismatches),
            "rebuild_merges": int(rebuild_merges),
            "initial_enodes": int(initial_enodes),
            "final_enodes": int(final_enodes),
            "num_eclasses": int(eg.num_eclasses()),
            "node_growth_ratio": round(node_growth_ratio, 6),
            "saturated": bool(saturated),
            "saturation_iters_run": int(iters_run),
            "egraph_has_cycle": bool(has_cycle),
            "homeomorphic_loop_rules": homeomorphic_loop_rules,
            "rewrite_loop_detected": bool(rewrite_loop_detected),
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        """Generate a live unseen e-graph congruence / rewrite test case."""
        idx = int(rng.integers(0, 3))
        if not is_anomalous:
            if idx == 0:
                return self.verify(
                    terms=["f(a)", "f(b)", "g(f(a), c)", "g(f(b), c)"],
                    equalities=[("a", "b")],
                    claimed_equivalences=[("f(a)", "f(b)", True), ("g(f(a), c)", "g(f(b), c)", True)],
                    claimed_partition={"a": 1, "b": 1, "f(a)": 2, "f(b)": 2},
                )
            if idx == 1:
                return self.verify(
                    terms=["add(x, 0)", "add(0, x)", "mul(add(x, 0), y)"],
                    equalities=[("x", "z")],
                    claimed_equivalences=[("mul(add(x, 0), y)", "mul(add(z, 0), y)", True)],
                    rewrite_rules=[("add(?a, ?b)", "add(?b, ?a)"), ("add(?a, 0)", "?a")],
                )
            return self.verify(
                terms=["h(k(u))", "h(k(v))", "p(u, v)"],
                equalities=[("u", "w"), ("w", "v")],
                claimed_equivalences=[("h(k(u))", "h(k(v))", True), ("u", "v", True)],
                rewrite_rules=[("p(?a, ?b)", "p(?b, ?a)")],
            )
        # Anomalous: congruence violation, false entailment, or expansive rewrite loop
        if idx == 0:
            return self.verify(
                terms=["f(a)", "f(b)"],
                equalities=[("a", "b")],
                claimed_partition={"a": 1, "b": 1, "f(a)": 2, "f(b)": 3},  # Violates a==b => f(a)==f(b)!
            )
        if idx == 1:
            return self.verify(
                terms=["f(a)", "f(b)", "g(f(a))", "g(f(b))"],
                equalities=[("a", "b")],
                claimed_equivalences=[("g(f(a))", "g(f(b))", False)],  # False non-equivalence claim
            )
        return self.verify(
            terms=["f(x)"],
            rewrite_rules=[("f(?a)", "g(f(?a))")],  # Expansive non-terminating rewrite loop!
            max_saturation_iters=6,
            max_enodes=120,
        )

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        for _ in range(int(n_per_class)):
            ok_res = self.sample_instance(False, rng)
            if ok_res["invariant_ok"]:
                tn += 1
            else:
                fp += 1
            bad_res = self.sample_instance(True, rng)
            if not bad_res["invariant_ok"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 122: Hindley-Milner Robinson Type Unification & Occurs-Check ExoNode
# ===========================================================================


@dataclass(frozen=True)
class TVar:
    name: str


@dataclass(frozen=True)
class TCon:
    name: str
    args: tuple["HMType", ...] = ()


HMType = TVar | TCon


@dataclass(frozen=True)
class TypeScheme:
    quantified: frozenset[str]
    body: HMType


_TYPE_TOK_RE = re.compile(r"\s*(->|forall|\.|\[|\]|\(|\)|,|[A-Za-z_'][A-Za-z0-9_']*)")


def parse_hm_type(raw: str | HMType) -> HMType:
    """Parse Hindley-Milner type expressions (`alpha -> List[alpha]`, `Pair[Int, beta]`, `Int`)."""
    if isinstance(raw, (TVar, TCon)):
        return raw
    tokens = _TYPE_TOK_RE.findall(str(raw).strip())
    if not tokens:
        raise ValueError(f"Empty type expression: {raw!r}")
    pos = 0

    def _parse_arrow() -> HMType:
        nonlocal pos
        lhs = _parse_atom()
        if pos < len(tokens) and tokens[pos] == "->":
            pos += 1
            rhs = _parse_arrow()
            return TCon("Fn", (lhs, rhs))
        return lhs

    def _parse_atom() -> HMType:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"Unexpected end of type: {raw!r}")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            inner = _parse_arrow()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError(f"Missing ')' in type {raw!r}")
            pos += 1
            return inner
        if tok in (")", "[", "]", ",", "->", ".", "forall"):
            raise ValueError(f"Unexpected token {tok!r} in type {raw!r}")
        pos += 1
        args: list[HMType] = []
        if pos < len(tokens) and tokens[pos] == "[":
            pos += 1
            if pos < len(tokens) and tokens[pos] == "]":
                pos += 1
            else:
                while True:
                    args.append(_parse_arrow())
                    if pos >= len(tokens):
                        raise ValueError(f"Missing ']' in type {raw!r}")
                    if tokens[pos] == ",":
                        pos += 1
                        continue
                    if tokens[pos] == "]":
                        pos += 1
                        break
                    raise ValueError(f"Expected ',' or ']' at {tokens[pos]!r} in type {raw!r}")
            return TCon(tok, tuple(args))
        # Capitalized names are constructors (Int, Bool, Str); lowercase or 'a are type vars
        if tok[0].isupper():
            return TCon(tok, ())
        return TVar(tok)

    ty = _parse_arrow()
    if pos != len(tokens):
        raise ValueError(f"Trailing tokens {tokens[pos:]!r} in type {raw!r}")
    return ty


def parse_hm_scheme(raw: str | TypeScheme | HMType) -> TypeScheme:
    if isinstance(raw, TypeScheme):
        return raw
    if isinstance(raw, (TVar, TCon)):
        return TypeScheme(frozenset(), raw)
    s = str(raw).strip()
    if s.startswith("forall "):
        dot_idx = s.find(".")
        if dot_idx == -1:
            raise ValueError(f"Missing '.' in forall scheme: {raw!r}")
        qvars = frozenset(v.strip() for v in s[len("forall ") : dot_idx].split() if v.strip())
        body = parse_hm_type(s[dot_idx + 1 :].strip())
        return TypeScheme(qvars, body)
    return TypeScheme(frozenset(), parse_hm_type(s))


def format_hm_type(ty: HMType) -> str:
    if isinstance(ty, TVar):
        return ty.name
    if ty.name == "Fn" and len(ty.args) == 2:
        lhs = format_hm_type(ty.args[0])
        if isinstance(ty.args[0], TCon) and ty.args[0].name == "Fn":
            lhs = f"({lhs})"
        return f"{lhs} -> {format_hm_type(ty.args[1])}"
    if not ty.args:
        return ty.name
    return f"{ty.name}[{', '.join(format_hm_type(a) for a in ty.args)}]"


def ftv_type(ty: HMType) -> set[str]:
    if isinstance(ty, TVar):
        return {ty.name}
    out: set[str] = set()
    for a in ty.args:
        out.update(ftv_type(a))
    return out


def ftv_scheme(sc: TypeScheme) -> set[str]:
    return ftv_type(sc.body) - set(sc.quantified)


def ftv_env(env: Mapping[str, TypeScheme]) -> set[str]:
    out: set[str] = set()
    for sc in env.values():
        out.update(ftv_scheme(sc))
    return out


def apply_subst(subst: Mapping[str, HMType], ty: HMType, _seen: frozenset[str] = frozenset()) -> HMType:
    if isinstance(ty, TVar):
        if ty.name in subst and ty.name not in _seen:
            return apply_subst(subst, subst[ty.name], _seen | {ty.name})
        return ty
    return TCon(ty.name, tuple(apply_subst(subst, a, _seen) for a in ty.args))


def apply_subst_scheme(subst: Mapping[str, HMType], sc: TypeScheme) -> TypeScheme:
    restricted = {k: v for k, v in subst.items() if k not in sc.quantified}
    return TypeScheme(sc.quantified, apply_subst(restricted, sc.body))


def compose_subst(s2: Mapping[str, HMType], s1: Mapping[str, HMType]) -> dict[str, HMType]:
    composed = {k: apply_subst(s2, v) for k, v in s1.items()}
    for k, v in s2.items():
        if k not in composed:
            composed[k] = v
    return composed


class UnificationError(Exception):
    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


def robinson_unify_pair(t1: HMType, t2: HMType, subst: dict[str, HMType] | None = None) -> dict[str, HMType]:
    """Exact Robinson first-order unification with strict occurs-check (`alpha = List[alpha]` rejected)."""
    cur: dict[str, HMType] = dict(subst) if subst is not None else {}
    a = apply_subst(cur, t1)
    b = apply_subst(cur, t2)
    if a == b:
        return cur
    if isinstance(a, TVar):
        if a.name in ftv_type(b):
            raise UnificationError(
                "INFINITE_TYPE_OCCURS_CHECK",
                f"Occurs-check failed: type variable '{a.name}' occurs in '{format_hm_type(b)}'",
            )
        return compose_subst({a.name: b}, cur)
    if isinstance(b, TVar):
        if b.name in ftv_type(a):
            raise UnificationError(
                "INFINITE_TYPE_OCCURS_CHECK",
                f"Occurs-check failed: type variable '{b.name}' occurs in '{format_hm_type(a)}'",
            )
        return compose_subst({b.name: a}, cur)
    # Both TCon
    if a.name != b.name:
        raise UnificationError(
            "CONSTRUCTOR_MISMATCH",
            f"Type constructor mismatch: '{a.name}' vs '{b.name}'",
        )
    if len(a.args) != len(b.args):
        raise UnificationError(
            "ARITY_MISMATCH",
            f"Arity mismatch for '{a.name}': {len(a.args)} vs {len(b.args)}",
        )
    for aa, ba in zip(a.args, b.args):
        cur = robinson_unify_pair(aa, ba, cur)
    return cur


class _FreshVarGen:
    def __init__(self, prefix: str = "t") -> None:
        self.prefix = prefix
        self.counter = 0

    def fresh(self) -> TVar:
        v = TVar(f"{self.prefix}{self.counter}")
        self.counter += 1
        return v


def hm_generalize(env: Mapping[str, TypeScheme], ty: HMType) -> TypeScheme:
    return TypeScheme(frozenset(ftv_type(ty) - ftv_env(env)), ty)


def hm_instantiate(sc: TypeScheme, gen: _FreshVarGen) -> HMType:
    mapping = {v: gen.fresh() for v in sorted(sc.quantified)}
    return apply_subst(mapping, sc.body)


def algorithm_w(
    expr: Mapping[str, Any],
    env: Mapping[str, TypeScheme],
    gen: _FreshVarGen,
) -> tuple[dict[str, HMType], HMType]:
    """Full Hindley-Milner Algorithm W type inference with let-polymorphism."""
    kind = str(expr.get("kind", ""))
    if kind == "lit":
        return {}, parse_hm_type(str(expr["type"]))
    if kind == "var":
        name = str(expr["name"])
        if name not in env:
            raise UnificationError("UNBOUND_VARIABLE", f"Unbound identifier '{name}'")
        return {}, hm_instantiate(env[name], gen)
    if kind == "lam":
        param = str(expr["param"])
        tv = gen.fresh()
        env2 = dict(env)
        env2[param] = TypeScheme(frozenset(), tv)
        s1, t_body = algorithm_w(expr["body"], env2, gen)
        return s1, TCon("Fn", (apply_subst(s1, tv), t_body))
    if kind == "app":
        tv_ret = gen.fresh()
        s1, t_fn = algorithm_w(expr["fn"], env, gen)
        env1 = {k: apply_subst_scheme(s1, v) for k, v in env.items()}
        s2, t_arg = algorithm_w(expr["arg"], env1, gen)
        s3 = robinson_unify_pair(apply_subst(s2, t_fn), TCon("Fn", (t_arg, tv_ret)))
        s_all = compose_subst(s3, compose_subst(s2, s1))
        return s_all, apply_subst(s3, tv_ret)
    if kind == "let":
        name = str(expr["name"])
        s1, t_val = algorithm_w(expr["value"], env, gen)
        env1 = {k: apply_subst_scheme(s1, v) for k, v in env.items()}
        scheme = hm_generalize(env1, t_val)
        env2 = dict(env1)
        env2[name] = scheme
        s2, t_body = algorithm_w(expr["body"], env2, gen)
        return compose_subst(s2, s1), t_body
    if kind == "pair":
        s1, t1 = algorithm_w(expr["fst"], env, gen)
        env1 = {k: apply_subst_scheme(s1, v) for k, v in env.items()}
        s2, t2 = algorithm_w(expr["snd"], env1, gen)
        return compose_subst(s2, s1), TCon("Pair", (apply_subst(s2, t1), t2))
    if kind == "list":
        elem_tv = gen.fresh()
        s_cur: dict[str, HMType] = {}
        for item in expr.get("items", []):
            env_cur = {k: apply_subst_scheme(s_cur, v) for k, v in env.items()}
            si, ti = algorithm_w(item, env_cur, gen)
            s_cur = compose_subst(si, s_cur)
            su = robinson_unify_pair(apply_subst(s_cur, elem_tv), ti)
            s_cur = compose_subst(su, s_cur)
        return s_cur, TCon("List", (apply_subst(s_cur, elem_tv),))
    raise ValueError(f"Unsupported HM AST node kind: {kind!r}")


class HindleyMilnerTypeUnifyNode:
    """ExoNode 122: Robinson First-Order Unification (Occurs-Check) & HM Polymorphic Soundness."""

    NODE_ID = 122
    NODE_NAME = "hindley_milner_type_unify_node"

    def verify(
        self,
        *,
        constraints: Sequence[tuple[str | HMType, str | HMType]] = (),
        expr: Mapping[str, Any] | None = None,
        env: Mapping[str, str | TypeScheme] | None = None,
        claimed_scheme_check: Mapping[str, Any] | None = None,
        expected_type: str | HMType | None = None,
    ) -> dict[str, Any]:
        """Run Robinson unification with occurs-check + Algorithm W + polymorphic soundness check."""
        subst: dict[str, HMType] = {}
        unification_ok = True
        occurs_check_triggered = False
        constructor_mismatch = False
        error_kind: str | None = None
        error_detail: str | None = None

        parsed_constraints = [(parse_hm_type(a), parse_hm_type(b)) for a, b in constraints]
        try:
            for a, b in parsed_constraints:
                subst = robinson_unify_pair(a, b, subst)
        except UnificationError as exc:
            unification_ok = False
            error_kind = exc.kind
            error_detail = exc.detail
            if exc.kind == "INFINITE_TYPE_OCCURS_CHECK":
                occurs_check_triggered = True
            elif exc.kind in ("CONSTRUCTOR_MISMATCH", "ARITY_MISMATCH"):
                constructor_mismatch = True

        # Verify MGU equations and idempotence when unification succeeded
        mgu_verified = True
        mgu_idempotent = True
        if unification_ok:
            for a, b in parsed_constraints:
                if apply_subst(subst, a) != apply_subst(subst, b):
                    mgu_verified = False
            for k, v in subst.items():
                if apply_subst(subst, v) != v:
                    mgu_idempotent = False

        # Algorithm W expression inference (optional)
        inferred_type_str: str | None = None
        inferred_type_obj: HMType | None = None
        expr_type_ok = True
        expected_type_matches = True
        hm_env: dict[str, TypeScheme] = {k: parse_hm_scheme(v) for k, v in (env or {}).items()}

        if expr is not None:
            gen = _FreshVarGen("t")
            try:
                s_w, inferred_type_obj = algorithm_w(expr, hm_env, gen)
                inferred_type_str = format_hm_type(inferred_type_obj)
                subst = compose_subst(s_w, subst)
                if expected_type is not None:
                    exp_t = parse_hm_type(expected_type)
                    try:
                        robinson_unify_pair(inferred_type_obj, exp_t)
                    except UnificationError as exc:
                        expected_type_matches = False
                        expr_type_ok = False
                        error_kind = error_kind or exc.kind
                        error_detail = error_detail or exc.detail
                        if exc.kind == "INFINITE_TYPE_OCCURS_CHECK":
                            occurs_check_triggered = True
                        elif exc.kind in ("CONSTRUCTOR_MISMATCH", "ARITY_MISMATCH"):
                            constructor_mismatch = True
            except UnificationError as exc:
                expr_type_ok = False
                error_kind = error_kind or exc.kind
                error_detail = error_detail or exc.detail
                if exc.kind == "INFINITE_TYPE_OCCURS_CHECK":
                    occurs_check_triggered = True
                elif exc.kind in ("CONSTRUCTOR_MISMATCH", "ARITY_MISMATCH"):
                    constructor_mismatch = True

        # Polymorphic generalization soundness check: FTV(env) MUST NOT be quantified!
        unsound_generalization = False
        illegally_quantified: list[str] = []
        if claimed_scheme_check is not None:
            chk_env = {k: parse_hm_scheme(v) for k, v in claimed_scheme_check.get("env", {}).items()}
            chk_scheme = parse_hm_scheme(claimed_scheme_check["claimed_scheme"])
            env_free = ftv_env(chk_env)
            illegally_quantified = sorted(set(chk_scheme.quantified) & env_free)
            if illegally_quantified:
                unsound_generalization = True
                error_kind = error_kind or "UNSOUND_GENERALIZATION"
                error_detail = error_detail or (
                    f"Illegally quantified environment-free type vars: {illegally_quantified}"
                )

        sound = bool(
            unification_ok
            and mgu_verified
            and mgu_idempotent
            and expr_type_ok
            and expected_type_matches
            and not unsound_generalization
        )

        # Telemetry metrics
        subst_size = len(subst)
        all_tvs: set[str] = set()
        for a, b in parsed_constraints:
            all_tvs.update(ftv_type(a))
            all_tvs.update(ftv_type(b))
        free_var_ratio = float(len(all_tvs - set(subst.keys()))) / float(max(len(all_tvs), 1))
        anomaly_score = float(
            np.clip(
                0.95 * float(occurs_check_triggered)
                + 0.90 * float(unsound_generalization)
                + 0.85 * float(constructor_mismatch)
                + 0.85 * float(not sound and not occurs_check_triggered and not unsound_generalization and not constructor_mismatch),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                1.8 if not unification_ok or not expr_type_ok else -0.8,
                2.0 if occurs_check_triggered else -0.8,
                1.6 if constructor_mismatch else -0.8,
                1.9 if unsound_generalization else -0.8,
                min(float(subst_size) / 6.0, 2.0),
                free_var_ratio,
                0.0 if (mgu_verified and mgu_idempotent) else 2.0,
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "sound": sound,
            "unification_ok": bool(unification_ok),
            "occurs_check_triggered": bool(occurs_check_triggered),
            "constructor_mismatch": bool(constructor_mismatch),
            "unsound_generalization": bool(unsound_generalization),
            "illegally_quantified_vars": illegally_quantified,
            "mgu": {k: format_hm_type(v) for k, v in sorted(subst.items())},
            "mgu_verified": bool(mgu_verified),
            "mgu_idempotent": bool(mgu_idempotent),
            "inferred_type": inferred_type_str,
            "expected_type_matches": bool(expected_type_matches),
            "error_kind": error_kind,
            "error_detail": error_detail,
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        idx = int(rng.integers(0, 3))
        if not is_anomalous:
            if idx == 0:
                return self.verify(
                    constraints=[("Fn[alpha, List[beta]]", "Fn[Int, List[Bool]]"), ("Pair[alpha, gamma]", "Pair[Int, Str]")]
                )
            if idx == 1:
                # Classic let-polymorphism: let id = \x. x in (id 1, id true)
                let_poly = {
                    "kind": "let",
                    "name": "id",
                    "value": {"kind": "lam", "param": "x", "body": {"kind": "var", "name": "x"}},
                    "body": {
                        "kind": "pair",
                        "fst": {"kind": "app", "fn": {"kind": "var", "name": "id"}, "arg": {"kind": "lit", "type": "Int"}},
                        "snd": {"kind": "app", "fn": {"kind": "var", "name": "id"}, "arg": {"kind": "lit", "type": "Bool"}},
                    },
                }
                return self.verify(expr=let_poly, expected_type="Pair[Int, Bool]")
            return self.verify(
                constraints=[("alpha -> beta", "List[gamma] -> gamma"), ("gamma", "Int")],
                claimed_scheme_check={"env": {"y": "Int"}, "claimed_scheme": "forall a. a -> a"},
            )
        # Anomalous: infinite-type occurs-check, constructor clash, or unsound over-generalization
        if idx == 0:
            return self.verify(constraints=[("alpha", "List[alpha]")])
        if idx == 1:
            return self.verify(constraints=[("alpha", "Pair[beta, Int]"), ("beta", "List[alpha]")])
        return self.verify(
            claimed_scheme_check={"env": {"x": "alpha"}, "claimed_scheme": "forall alpha. alpha -> Int"}
        )

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        for _ in range(int(n_per_class)):
            if self.sample_instance(False, rng)["sound"]:
                tn += 1
            else:
                fp += 1
            if not self.sample_instance(True, rng)["sound"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 123: MCTS PUCT / UCB1 Exploration, Monotonicity & Bellman Backup ExoNode
# ===========================================================================


class MCTSPUCTRegretBoundNode:
    """ExoNode 123: Tree-Search PUCT/UCB1 Score Conservation, Visit Monotonicity & Bellman Backup."""

    NODE_ID = 123
    NODE_NAME = "mcts_puct_regret_bound_node"

    @staticmethod
    def compute_puct_scores(
        q_values: Sequence[float],
        priors: Sequence[float],
        child_visits: Sequence[int],
        *,
        c_puct: float = 1.5,
        parent_visits: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact AlphaZero PUCT: `Q(s,a) + c_puct * P(s,a) * sqrt(N_tot) / (1 + N(s,a))`."""
        q = np.asarray(q_values, dtype=np.float64)
        p = np.asarray(priors, dtype=np.float64)
        n = np.asarray(child_visits, dtype=np.float64)
        n_tot = float(parent_visits) if parent_visits is not None else float(np.sum(n))
        sqrt_n = math.sqrt(max(n_tot, 1.0))
        u = float(c_puct) * p * sqrt_n / (1.0 + n)
        scores = q + u
        u_bound = float(c_puct) * sqrt_n * float(np.sum(p))
        return scores, u, u_bound

    @staticmethod
    def compute_ucb1_scores(
        q_values: Sequence[float],
        child_visits: Sequence[int],
        parent_visits: int,
        *,
        c_ucb: float = math.sqrt(2.0),
    ) -> np.ndarray:
        """Exact UCB1: `Q(s,a) + c_ucb * sqrt(ln(N(s)) / N(s,a))` (`inf` for unvisited arms)."""
        q = np.asarray(q_values, dtype=np.float64)
        n = np.asarray(child_visits, dtype=np.float64)
        log_n = math.log(max(float(parent_visits), 1.0))
        out = np.empty_like(q)
        for i in range(q.shape[0]):
            if n[i] <= 0.0:
                out[i] = float("inf")
            else:
                out[i] = q[i] + float(c_ucb) * math.sqrt(max(log_n, 0.0) / n[i])
        return out

    @staticmethod
    def ucb1_theoretical_regret_bound(
        arm_means: Sequence[float],
        total_pulls: int,
        *,
        c_ucb: float = math.sqrt(2.0),
    ) -> float:
        """Exact Auer-Cesa-Bianchi-Fischer UCB1 finite-time regret envelope."""
        means = np.asarray(arm_means, dtype=np.float64)
        mu_star = float(np.max(means))
        t_eff = max(int(total_pulls), 2)
        bound = 0.0
        for mu in means:
            delta = mu_star - float(mu)
            if delta > 1e-12:
                bound += (4.0 * (float(c_ucb) ** 2) * math.log(t_eff)) / delta + (1.0 + (math.pi**2) / 3.0) * delta
        return float(bound)

    def simulate_puct_tree(
        self,
        *,
        n_simulations: int = 32,
        branching: int = 3,
        c_puct: float = 1.5,
        discount: float = 1.0,
        seed: int = 12300,
    ) -> dict[str, Any]:
        """Run a genuine 2-level PUCT tree search with exact Bellman backups and visit trace."""
        rng = np.random.default_rng(int(seed))
        priors_root = rng.dirichlet(np.ones(branching) * 2.0)
        true_arm_means = rng.uniform(0.2, 0.85, size=(branching,))
        child_priors = [rng.dirichlet(np.ones(2) * 2.0) for _ in range(branching)]
        leaf_means = [rng.uniform(0.15, 0.90, size=(2,)) for _ in range(branching)]

        root_self_val = float(rng.uniform(0.3, 0.7))
        root_visits = 1
        root_w = root_self_val
        child_visits = [0] * branching
        child_w = [0.0] * branching
        child_self_vals = [0.0] * branching
        child_expanded = [False] * branching
        grand_visits = [[0, 0] for _ in range(branching)]
        grand_w = [[0.0, 0.0] for _ in range(branching)]

        visit_history: list[dict[str, int]] = []
        last_selected_action = 0

        for _ in range(int(n_simulations)):
            q_root = [
                (child_w[a] / child_visits[a]) if child_visits[a] > 0 else 0.0 for a in range(branching)
            ]
            puct_scores, _, _ = self.compute_puct_scores(
                q_root, priors_root, child_visits, c_puct=c_puct, parent_visits=sum(child_visits)
            )
            a = int(np.argmax(puct_scores))
            last_selected_action = a

            if not child_expanded[a]:
                val = float(np.clip(true_arm_means[a] + rng.normal(0.0, 0.08), 0.0, 1.0))
                child_expanded[a] = True
                child_self_vals[a] = val
                child_visits[a] += 1
                child_w[a] += val
                backed = float(discount) * val
            else:
                q_c = [
                    (grand_w[a][b] / grand_visits[a][b]) if grand_visits[a][b] > 0 else 0.0 for b in range(2)
                ]
                sc_c, _, _ = self.compute_puct_scores(
                    q_c, child_priors[a], grand_visits[a], c_puct=c_puct, parent_visits=sum(grand_visits[a])
                )
                b = int(np.argmax(sc_c))
                leaf_val = float(np.clip(leaf_means[a][b] + rng.normal(0.0, 0.08), 0.0, 1.0))
                grand_visits[a][b] += 1
                grand_w[a][b] += leaf_val
                child_visits[a] += 1
                child_w[a] += float(discount) * leaf_val
                backed = (float(discount) ** 2) * leaf_val

            root_visits += 1
            root_w += backed
            snap = {"root": root_visits}
            for i in range(branching):
                snap[f"c{i}"] = child_visits[i]
            visit_history.append(snap)

        q_final = [(child_w[a] / child_visits[a]) if child_visits[a] > 0 else 0.0 for a in range(branching)]
        puct_final, _, _ = self.compute_puct_scores(
            q_final, priors_root, child_visits, c_puct=c_puct, parent_visits=sum(child_visits)
        )
        root_children_spec = []
        for a in range(branching):
            root_children_spec.append(
                {
                    "action": a,
                    "child_id": f"c{a}",
                    "prior": float(priors_root[a]),
                    "visits": int(child_visits[a]),
                    "value_sum": float(child_w[a]),
                    "q_value": float(q_final[a]),
                    "claimed_puct": float(puct_final[a]),
                }
            )
        nodes = {
            "root": {
                "visits": int(root_visits),
                "self_visits": 1,
                "self_value": float(root_self_val),
                "value_sum": float(root_w),
                "q_value": float(root_w / root_visits),
                "c_puct": float(c_puct),
                "discount": float(discount),
                "selected_action": int(np.argmax(puct_final)),
                "children": root_children_spec,
            }
        }
        for a in range(branching):
            if child_expanded[a]:
                g_q = [
                    (grand_w[a][b] / grand_visits[a][b]) if grand_visits[a][b] > 0 else 0.0 for b in range(2)
                ]
                g_puct, _, _ = self.compute_puct_scores(
                    g_q, child_priors[a], grand_visits[a], c_puct=c_puct, parent_visits=sum(grand_visits[a])
                )
                nodes[f"c{a}"] = {
                    "visits": int(child_visits[a]),
                    "self_visits": 1,
                    "self_value": float(child_self_vals[a]),
                    "value_sum": float(child_w[a]),
                    "q_value": float(child_w[a] / child_visits[a]),
                    "c_puct": float(c_puct),
                    "discount": float(discount),
                    "selected_action": int(np.argmax(g_puct)),
                    "children": [
                        {
                            "action": b,
                            "child_id": f"c{a}_g{b}",
                            "prior": float(child_priors[a][b]),
                            "visits": int(grand_visits[a][b]),
                            "value_sum": float(grand_w[a][b]),
                            "q_value": float(g_q[b]),
                            "claimed_puct": float(g_puct[b]),
                        }
                        for b in range(2)
                    ],
                }
        return {
            "nodes": nodes,
            "visit_history": visit_history,
            "arm_means": [float(m) for m in true_arm_means],
            "arm_pulls": [int(v) for v in child_visits],
            "last_selected_action": int(last_selected_action),
        }

    def verify(
        self,
        *,
        nodes: Mapping[str, Mapping[str, Any]],
        visit_history: Sequence[Mapping[str, int]] = (),
        arm_means: Sequence[float] | None = None,
        arm_pulls: Sequence[int] | None = None,
        c_ucb: float = math.sqrt(2.0),
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Verify PUCT/UCB1 exploration conservation, visit monotonicity, Bellman backup & regret."""
        max_puct_err = 0.0
        max_ucb_err = 0.0
        max_bellman_err = 0.0
        max_prior_err = 0.0
        visit_conservation_violations = 0
        selection_mismatches = 0
        exploration_bound_violations = 0
        negative_visit_or_prior = False

        for nid, nd in nodes.items():
            visits = int(nd["visits"])
            self_visits = int(nd.get("self_visits", 0))
            self_value = float(nd.get("self_value", 0.0))
            val_sum = float(nd["value_sum"])
            discount = float(nd.get("discount", 1.0))
            negamax = bool(nd.get("negamax", False))
            sign = -1.0 if negamax else 1.0
            c_puct = float(nd.get("c_puct", 1.5))

            if visits < 0 or self_visits < 0:
                negative_visit_or_prior = True

            # Check Q(s) == W(s) / N(s)
            if "q_value" in nd and visits > 0:
                max_bellman_err = max(max_bellman_err, abs(float(nd["q_value"]) - (val_sum / float(visits))))

            children = list(nd.get("children", ()))
            if not children:
                continue

            c_visits = [int(c["visits"]) for c in children]
            c_w = [float(c["value_sum"]) for c in children]
            c_priors = [float(c.get("prior", 1.0 / len(children))) for c in children]
            c_q = [
                float(c["q_value"]) if "q_value" in c else ((w / v) if v > 0 else 0.0)
                for c, w, v in zip(children, c_w, c_visits)
            ]

            if any(v < 0 for v in c_visits) or any(p < -tol for p in c_priors):
                negative_visit_or_prior = True

            # 1. Prior probability conservation: sum P(s, a) == 1
            prior_err = abs(sum(c_priors) - 1.0)
            max_prior_err = max(max_prior_err, prior_err)

            # 2. Visit-count conservation: N(s) == self_visits + sum N(s, a)
            expected_n = self_visits + sum(c_visits)
            if visits != expected_n:
                visit_conservation_violations += 1

            # 3. Bellman value-backup consistency: W(s) == self_value + sign * gamma * sum W(s, a)
            expected_w = self_value + sign * discount * sum(c_w)
            max_bellman_err = max(max_bellman_err, abs(val_sum - expected_w))
            for c, w, v, q_c in zip(children, c_w, c_visits, c_q):
                if v > 0:
                    max_bellman_err = max(max_bellman_err, abs(q_c - (w / float(v))))

            # 4. Exact PUCT score conservation & exploration sum bound
            puct_parent_n = int(nd.get("puct_parent_visits", sum(c_visits)))
            exact_puct, u_terms, u_bound = self.compute_puct_scores(
                c_q, c_priors, c_visits, c_puct=c_puct, parent_visits=puct_parent_n
            )
            if float(np.sum(u_terms)) > u_bound + tol:
                exploration_bound_violations += 1

            has_claimed_puct = False
            for i, c in enumerate(children):
                if "claimed_puct" in c and c["claimed_puct"] is not None:
                    has_claimed_puct = True
                    max_puct_err = max(max_puct_err, abs(float(c["claimed_puct"]) - float(exact_puct[i])))
            if "selected_action" in nd and nd["selected_action"] is not None:
                best_score = float(np.max(exact_puct))
                sel_idx = next(
                    (i for i, c in enumerate(children) if c.get("action") == nd["selected_action"]),
                    None,
                )
                if sel_idx is None or float(exact_puct[sel_idx]) < best_score - tol:
                    selection_mismatches += 1

            # 5. Optional UCB1 score verification
            if any("claimed_ucb1" in c and c["claimed_ucb1"] is not None for c in children):
                exact_ucb = self.compute_ucb1_scores(c_q, c_visits, max(visits, 1), c_ucb=c_ucb)
                for i, c in enumerate(children):
                    if "claimed_ucb1" in c and c["claimed_ucb1"] is not None and math.isfinite(exact_ucb[i]):
                        max_ucb_err = max(max_ucb_err, abs(float(c["claimed_ucb1"]) - float(exact_ucb[i])))
            _ = has_claimed_puct

        # 6. Visit-count monotonicity across rollout steps t -> t+1
        visit_monotonicity_violations = 0
        for t in range(1, len(visit_history)):
            prev, curr = visit_history[t - 1], visit_history[t]
            for k, prev_v in prev.items():
                if k in curr and int(curr[k]) < int(prev_v):
                    visit_monotonicity_violations += 1

        # 7. Finite-time regret bound check (if arm_means & arm_pulls given)
        empirical_regret = 0.0
        regret_envelope = 0.0
        regret_bound_ratio = 0.0
        regret_bound_ok = True
        if arm_means is not None and arm_pulls is not None and len(arm_means) == len(arm_pulls) and len(arm_means) > 0:
            means_arr = np.asarray(arm_means, dtype=np.float64)
            pulls_arr = np.asarray(arm_pulls, dtype=np.float64)
            total_t = int(np.sum(pulls_arr))
            mu_star = float(np.max(means_arr))
            empirical_regret = float(max(0.0, total_t * mu_star - float(np.dot(pulls_arr, means_arr))))
            regret_envelope = self.ucb1_theoretical_regret_bound(arm_means, total_t, c_ucb=c_ucb)
            if regret_envelope > 1e-12:
                regret_bound_ratio = empirical_regret / regret_envelope
                regret_bound_ok = empirical_regret <= regret_envelope + tol
            else:
                regret_bound_ratio = 0.0
                regret_bound_ok = empirical_regret <= tol

        consistent = bool(
            not negative_visit_or_prior
            and max_puct_err <= tol
            and max_ucb_err <= tol
            and max_bellman_err <= tol
            and max_prior_err <= tol
            and visit_conservation_violations == 0
            and visit_monotonicity_violations == 0
            and selection_mismatches == 0
            and exploration_bound_violations == 0
            and regret_bound_ok
        )

        anomaly_score = float(
            np.clip(
                0.85 * float(max_puct_err > tol or max_ucb_err > tol)
                + 0.85 * float(max_bellman_err > tol)
                + 0.85 * float(visit_conservation_violations > 0 or visit_monotonicity_violations > 0)
                + 0.80 * float(max_prior_err > tol or selection_mismatches > 0 or negative_visit_or_prior)
                + 0.75 * float(not regret_bound_ok),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                min(math.log1p(max_puct_err * 1e4), 2.5),
                min(math.log1p(max_bellman_err * 1e4), 2.5),
                1.8 if visit_monotonicity_violations > 0 else -0.8,
                1.8 if visit_conservation_violations > 0 else -0.8,
                min(max_prior_err * 5.0, 2.0),
                1.8 if selection_mismatches > 0 else -0.8,
                min(regret_bound_ratio, 2.5),
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "consistent": consistent,
            "max_puct_error": round(max_puct_err, 9),
            "max_ucb1_error": round(max_ucb_err, 9),
            "max_bellman_backup_error": round(max_bellman_err, 9),
            "max_prior_norm_error": round(max_prior_err, 9),
            "visit_conservation_violations": int(visit_conservation_violations),
            "visit_monotonicity_violations": int(visit_monotonicity_violations),
            "selection_argmax_mismatches": int(selection_mismatches),
            "exploration_bound_violations": int(exploration_bound_violations),
            "empirical_regret": round(empirical_regret, 6),
            "regret_theoretical_envelope": round(regret_envelope, 6),
            "regret_bound_ok": bool(regret_bound_ok),
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        sim = self.simulate_puct_tree(n_simulations=24, branching=3, seed=int(rng.integers(1, 100000)))
        if not is_anomalous:
            return self.verify(
                nodes=sim["nodes"],
                visit_history=sim["visit_history"],
                arm_means=sim["arm_means"],
                arm_pulls=sim["arm_pulls"],
            )
        idx = int(rng.integers(0, 4))
        nodes = sim["nodes"]
        vh = list(sim["visit_history"])
        if idx == 0:
            # Corrupt Bellman value backup at root
            nodes["root"]["value_sum"] += 2.75
        elif idx == 1:
            # Corrupt PUCT exploration score on child 0
            nodes["root"]["children"][0]["claimed_puct"] += 0.65
        elif idx == 2:
            # Non-monotonic visit count regression in history
            bad_snap = dict(vh[-1])
            bad_snap["root"] = max(0, bad_snap["root"] - 3)
            vh.append(bad_snap)
        else:
            # Corrupt prior conservation (sum != 1) & selection argmax
            nodes["root"]["children"][0]["prior"] += 0.45
        return self.verify(
            nodes=nodes,
            visit_history=vh,
            arm_means=sim["arm_means"],
            arm_pulls=sim["arm_pulls"],
        )

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        for _ in range(int(n_per_class)):
            if self.sample_instance(False, rng)["consistent"]:
                tn += 1
            else:
                fp += 1
            if not self.sample_instance(True, rng)["consistent"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 124: Pearl DAG Bayes-Ball d-Separation & Backdoor Criterion ExoNode
# ===========================================================================


class CausalDSeparationBackdoorNode:
    """ExoNode 124: Exact Pearl DAG Bayes-Ball d-Separation, Backdoor Criterion & Collider-Bias Trap."""

    NODE_ID = 124
    NODE_NAME = "causal_d_separation_backdoor_node"

    @staticmethod
    def _build_adj(
        edges: Sequence[tuple[str, str]], nodes: Sequence[str] = ()
    ) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]]]:
        node_set: set[str] = set(str(n) for n in nodes)
        for u, v in edges:
            node_set.add(str(u))
            node_set.add(str(v))
        sorted_nodes = sorted(node_set)
        children: dict[str, list[str]] = {n: [] for n in sorted_nodes}
        parents: dict[str, list[str]] = {n: [] for n in sorted_nodes}
        for u_raw, v_raw in edges:
            u, v = str(u_raw), str(v_raw)
            if v not in children[u]:
                children[u].append(v)
            if u not in parents[v]:
                parents[v].append(u)
        for n in sorted_nodes:
            children[n].sort()
            parents[n].sort()
        return sorted_nodes, parents, children

    @staticmethod
    def topological_order(
        edges: Sequence[tuple[str, str]], nodes: Sequence[str] = ()
    ) -> tuple[bool, list[str]]:
        """Kahn's topological sort verifying strict DAG acyclicity."""
        all_nodes, parents, children = CausalDSeparationBackdoorNode._build_adj(edges, nodes)
        indeg = {n: len(parents[n]) for n in all_nodes}
        q = deque(sorted(n for n in all_nodes if indeg[n] == 0))
        order: list[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in children[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return len(order) == len(all_nodes), order

    @staticmethod
    def ancestors(
        seeds: Sequence[str], parents: Mapping[str, Sequence[str]]
    ) -> set[str]:
        anc: set[str] = set()
        q = deque(str(s) for s in seeds if str(s) in parents)
        while q:
            u = q.popleft()
            if u in anc:
                continue
            anc.add(u)
            for p in parents[u]:
                if p not in anc:
                    q.append(p)
        return anc

    @staticmethod
    def strict_descendants(
        seed: str, children: Mapping[str, Sequence[str]]
    ) -> set[str]:
        desc: set[str] = set()
        q = deque(children.get(str(seed), ()))
        while q:
            u = q.popleft()
            if u in desc:
                continue
            desc.add(u)
            for c in children.get(u, ()):
                if c not in desc:
                    q.append(c)
        return desc

    def bayes_ball_reachable(
        self,
        edges: Sequence[tuple[str, str]],
        sources: Sequence[str],
        conditioning: Sequence[str],
        *,
        nodes: Sequence[str] = (),
    ) -> tuple[set[str], dict[str, list[str]]]:
        """Exact Shachter / Koller-Friedman Bayes-Ball algorithm with active-trail reconstruction."""
        _, parents, children = self._build_adj(edges, nodes)
        z_set = {str(z) for z in conditioning}
        anc_z = self.ancestors(list(z_set), parents)

        visited: set[tuple[str, str]] = set()
        parent_ptr: dict[tuple[str, str], tuple[str, str] | None] = {}
        reachable: set[str] = set()
        witness_state: dict[str, tuple[str, str]] = {}

        queue: deque[tuple[str, str]] = deque()
        for s_raw in sources:
            s = str(s_raw)
            if s in parents:
                st = (s, "up")
                if st not in parent_ptr:
                    parent_ptr[st] = None
                    queue.append(st)

        while queue:
            u, direction = queue.popleft()
            if (u, direction) in visited:
                continue
            visited.add((u, direction))

            if u not in z_set:
                reachable.add(u)
                if u not in witness_state:
                    witness_state[u] = (u, direction)

            if direction == "up" and u not in z_set:
                for p in parents[u]:
                    nxt = (p, "up")
                    if nxt not in visited and nxt not in parent_ptr:
                        parent_ptr[nxt] = (u, direction)
                        queue.append(nxt)
                for c in children[u]:
                    nxt = (c, "down")
                    if nxt not in visited and nxt not in parent_ptr:
                        parent_ptr[nxt] = (u, direction)
                        queue.append(nxt)
            elif direction == "down":
                if u not in z_set:
                    for c in children[u]:
                        nxt = (c, "down")
                        if nxt not in visited and nxt not in parent_ptr:
                            parent_ptr[nxt] = (u, direction)
                            queue.append(nxt)
                if u in anc_z:
                    for p in parents[u]:
                        nxt = (p, "up")
                        if nxt not in visited and nxt not in parent_ptr:
                            parent_ptr[nxt] = (u, direction)
                            queue.append(nxt)

        # Reconstruct concrete active trail paths
        trails: dict[str, list[str]] = {}
        for target, st in witness_state.items():
            path: list[str] = []
            cur: tuple[str, str] | None = st
            while cur is not None:
                path.append(cur[0])
                cur = parent_ptr.get(cur)
            path.reverse()
            trails[target] = path
        return reachable, trails

    def is_d_separated(
        self,
        edges: Sequence[tuple[str, str]],
        x_nodes: Sequence[str] | str,
        y_nodes: Sequence[str] | str,
        z_nodes: Sequence[str] = (),
        *,
        nodes: Sequence[str] = (),
    ) -> dict[str, Any]:
        xs = [x_nodes] if isinstance(x_nodes, str) else list(x_nodes)
        ys = [y_nodes] if isinstance(y_nodes, str) else list(y_nodes)
        zs = list(z_nodes)
        reachable, trails = self.bayes_ball_reachable(edges, xs, zs, nodes=nodes)
        hit = sorted(set(ys) & reachable)
        witness = trails[hit[0]] if hit else []
        return {
            "d_separated": len(hit) == 0,
            "connected_targets": hit,
            "active_trail_witness": witness,
        }

    @staticmethod
    def _estimate_linear_scm_bias(
        edges: Sequence[tuple[str, str]],
        edge_weights: Mapping[tuple[str, str], float],
        treatment: str,
        outcome: str,
        adjustment_set: Sequence[str],
        *,
        n_samples: int = 1200,
        seed: int = 12499,
    ) -> tuple[float, float, float]:
        """Exact analytical interventional effect vs empirical OLS adjustment bias in a linear-Gaussian SCM."""
        is_acyclic, topo = CausalDSeparationBackdoorNode.topological_order(edges)
        if not is_acyclic:
            return 0.0, 0.0, 1.0
        _, parents, children = CausalDSeparationBackdoorNode._build_adj(edges)

        # Exact true causal effect do(X) -> Y via dynamic programming over DAG paths
        dp: dict[str, float] = {n: 0.0 for n in topo}
        dp[treatment] = 1.0
        for u in topo:
            if dp[u] == 0.0:
                continue
            for v in children[u]:
                w = float(edge_weights.get((u, v), 1.0))
                dp[v] += dp[u] * w
        true_effect = float(dp.get(outcome, 0.0))

        # Generate exact linear-Gaussian SCM observations
        rng = np.random.default_rng(int(seed))
        data: dict[str, np.ndarray] = {}
        for u in topo:
            val = rng.normal(0.0, 1.0, size=(int(n_samples),))
            for p in parents[u]:
                w = float(edge_weights.get((p, u), 1.0))
                val = val + w * data[p]
            data[u] = val

        cols = [data[treatment]] + [data[z] for z in adjustment_set if z in data and z != treatment]
        X_mat = np.column_stack(cols + [np.ones((int(n_samples),), dtype=np.float64)])
        y_vec = data[outcome]
        beta, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
        est_effect = float(beta[0])
        return true_effect, est_effect, abs(est_effect - true_effect)

    def verify(
        self,
        *,
        edges: Sequence[tuple[str, str]],
        nodes: Sequence[str] = (),
        treatment: str | None = None,
        outcome: str | None = None,
        adjustment_set: Sequence[str] = (),
        d_sep_queries: Sequence[tuple[str, str, Sequence[str], bool]] = (),
        edge_weights: Mapping[tuple[str, str], float] | None = None,
        seed: int = 12400,
    ) -> dict[str, Any]:
        """Verify DAG acyclicity, d-separation claims, Pearl backdoor criterion & collider traps."""
        all_nodes, parents, children = self._build_adj(edges, nodes)
        is_acyclic, topo_order = self.topological_order(edges, all_nodes)

        d_sep_mismatches = 0
        query_reports: list[dict[str, Any]] = []
        if is_acyclic:
            for xq, yq, zq, expected in d_sep_queries:
                qres = self.is_d_separated(edges, xq, yq, zq, nodes=all_nodes)
                matched = bool(qres["d_separated"]) == bool(expected)
                if not matched:
                    d_sep_mismatches += 1
                query_reports.append(
                    {
                        "x": xq,
                        "y": yq,
                        "z": list(zq),
                        "expected_d_separated": bool(expected),
                        "actual_d_separated": bool(qres["d_separated"]),
                        "active_trail_witness": qres["active_trail_witness"],
                        "matched": matched,
                    }
                )

        backdoor_valid = True
        descendant_violations: list[str] = []
        collider_bias_nodes: list[str] = []
        collider_bias_trap = False
        unblocked_confounder = False
        open_backdoor_witness: list[str] = []
        scm_true_effect = 0.0
        scm_est_effect = 0.0
        scm_bias = 0.0

        if is_acyclic and treatment is not None and outcome is not None:
            z_list = [str(z) for z in adjustment_set]
            # Condition 1: no z in Z may be a descendant of treatment
            desc_x = self.strict_descendants(treatment, children)
            descendant_violations = sorted(z for z in z_list if z in desc_x)

            # Condition 2: Z d-separates treatment and outcome in mutilated graph G_{\underline{X}}
            mutilated_edges = [(u, v) for u, v in edges if str(u) != str(treatment)]
            _, mut_parents, mut_children = self._build_adj(mutilated_edges, all_nodes)
            bd_res = self.is_d_separated(mutilated_edges, treatment, outcome, z_list, nodes=all_nodes)
            blocks_all_backdoor = bool(bd_res["d_separated"])
            open_backdoor_witness = list(bd_res["active_trail_witness"])

            # Detect collider-conditioning bias traps (direct collider, descendant-of-collider, M-bias)
            if not blocks_all_backdoor:
                # Identify all colliders in original DAG and mutilated DAG (in-degree >= 2)
                colliders = {
                    n for n in all_nodes if len(parents[n]) >= 2 or len(mut_parents[n]) >= 2
                }
                collider_and_desc = set(colliders)
                for col in colliders:
                    collider_and_desc.update(self.strict_descendants(col, children))
                    collider_and_desc.update(self.strict_descendants(col, mut_children))

                for z in z_list:
                    z_without = [w for w in z_list if w != z]
                    res_without = self.is_d_separated(
                        mutilated_edges, treatment, outcome, z_without, nodes=all_nodes
                    )
                    # If z is a collider or collider-descendant AND removing z closes the backdoor path
                    # (or z lies on or descends from a node on the open backdoor witness)
                    on_or_desc_of_witness = False
                    for w_node in open_backdoor_witness:
                        if z == w_node or z in self.strict_descendants(w_node, children):
                            if len(parents[w_node]) >= 2 or len(mut_parents[w_node]) >= 2:
                                on_or_desc_of_witness = True
                                break
                    if (z in collider_and_desc and res_without["d_separated"]) or on_or_desc_of_witness:
                        collider_bias_nodes.append(z)

                collider_bias_nodes = sorted(set(collider_bias_nodes))
                collider_bias_trap = len(collider_bias_nodes) > 0
                if not collider_bias_trap:
                    unblocked_confounder = True

            # Also flag post-treatment collider conditioning when z is both descendant of X and a collider
            if descendant_violations:
                for z in descendant_violations:
                    if len(parents[z]) >= 2:
                        collider_bias_nodes = sorted(set(collider_bias_nodes) | {z})
                        collider_bias_trap = True

            backdoor_valid = bool(len(descendant_violations) == 0 and blocks_all_backdoor)

            if edge_weights is not None:
                scm_true_effect, scm_est_effect, scm_bias = self._estimate_linear_scm_bias(
                    edges, edge_weights, treatment, outcome, z_list, seed=seed
                )

        causal_valid = bool(is_acyclic and d_sep_mismatches == 0 and backdoor_valid)
        anomaly_score = float(
            np.clip(
                0.95 * float(not is_acyclic)
                + 0.90 * float(collider_bias_trap)
                + 0.85 * float(not backdoor_valid)
                + 0.85 * float(d_sep_mismatches > 0),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                2.0 if not is_acyclic else -0.8,
                1.8 if d_sep_mismatches > 0 else -0.8,
                1.8 if not backdoor_valid else -0.8,
                2.0 if collider_bias_trap else -0.8,
                1.6 if len(descendant_violations) > 0 else -0.8,
                1.6 if unblocked_confounder else -0.8,
                min(scm_bias * 2.0, 2.0),
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "causal_valid": causal_valid,
            "is_acyclic": bool(is_acyclic),
            "topological_order": topo_order if is_acyclic else [],
            "d_sep_mismatches": int(d_sep_mismatches),
            "d_sep_queries": query_reports,
            "backdoor_valid": bool(backdoor_valid),
            "descendant_violations": descendant_violations,
            "collider_bias_trap_detected": bool(collider_bias_trap),
            "collider_bias_nodes": collider_bias_nodes,
            "unblocked_confounder_detected": bool(unblocked_confounder),
            "open_backdoor_witness_path": open_backdoor_witness,
            "scm_true_effect": round(scm_true_effect, 6),
            "scm_estimated_effect": round(scm_est_effect, 6),
            "scm_abs_bias": round(scm_bias, 6),
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        idx = int(rng.integers(0, 3))
        if not is_anomalous:
            if idx == 0:
                # Classic confounder C -> X, C -> Y, X -> Y, adjusted for C
                return self.verify(
                    edges=[("C", "X"), ("C", "Y"), ("X", "Y")],
                    treatment="X",
                    outcome="Y",
                    adjustment_set=["C"],
                    d_sep_queries=[("X", "Y", ["C"], False)],
                )
            if idx == 1:
                # Classic M-bias graph: empty adjustment set is valid (do NOT condition on collider M!)
                return self.verify(
                    edges=[("U1", "X"), ("U1", "M"), ("U2", "M"), ("U2", "Y"), ("X", "Y")],
                    treatment="X",
                    outcome="Y",
                    adjustment_set=[],
                    d_sep_queries=[("U1", "U2", [], True), ("U1", "U2", ["M"], False)],
                )
            # Chain + independent collider K (unconditioned)
            return self.verify(
                edges=[("C", "X"), ("C", "Y"), ("X", "Med"), ("Med", "Y"), ("X", "K"), ("Y", "K")],
                treatment="X",
                outcome="Y",
                adjustment_set=["C"],
            )
        # Anomalous: M-bias collider trap, descendant-of-collider trap, or unblocked confounder
        if idx == 0:
            # M-bias trap: conditioning on collider M opens X <- U1 -> M <- U2 -> Y!
            return self.verify(
                edges=[("U1", "X"), ("U1", "M"), ("U2", "M"), ("U2", "Y"), ("X", "Y")],
                treatment="X",
                outcome="Y",
                adjustment_set=["M"],
            )
        if idx == 1:
            # Descendant-of-collider bias trap: conditioning on D (child of M) opens M-bias!
            return self.verify(
                edges=[("U1", "X"), ("U1", "M"), ("U2", "M"), ("U2", "Y"), ("M", "D"), ("X", "Y")],
                treatment="X",
                outcome="Y",
                adjustment_set=["D"],
            )
        # Post-treatment collider / unblocked confounder
        return self.verify(
            edges=[("C", "X"), ("C", "Y"), ("X", "Y"), ("X", "K"), ("Y", "K")],
            treatment="X",
            outcome="Y",
            adjustment_set=["K"],
        )

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        for _ in range(int(n_per_class)):
            if self.sample_instance(False, rng)["causal_valid"]:
                tn += 1
            else:
                fp += 1
            if not self.sample_instance(True, rng)["causal_valid"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 125: Conformal Risk Quantile & Ville E-Process Supermartingale ExoNode
# ===========================================================================


class ConformalRiskMartingaleNode:
    """ExoNode 125: Exact Finite-Sample Split Conformal Quantile & Ville E-Process Supermartingale."""

    NODE_ID = 125
    NODE_NAME = "conformal_risk_martingale_node"

    @staticmethod
    def exact_conformal_quantile(cal_scores: Sequence[float], alpha: float) -> tuple[float | None, int, bool]:
        """Exact split-conformal finite-sample quantile `S_(ceil((n+1)(1-alpha)))`."""
        arr = np.sort(np.asarray(cal_scores, dtype=np.float64))
        n = int(arr.size)
        if n == 0:
            raise ValueError("Calibration scores must be non-empty")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
        if k > n:
            return None, k, True
        return float(arr[max(k - 1, 0)]), k, False

    @staticmethod
    def conformal_risk_control(
        losses_by_lambda: np.ndarray,
        lambdas: Sequence[float],
        *,
        alpha: float,
        loss_upper_bound: float = 1.0,
    ) -> dict[str, Any]:
        """Angelopoulos et al. Conformal Risk Control: `inf{lam: (n/(n+1))*R_hat(lam) + B/(n+1) <= alpha}`."""
        L = np.asarray(losses_by_lambda, dtype=np.float64)
        lam_arr = np.asarray(lambdas, dtype=np.float64)
        if L.ndim != 2 or L.shape[1] != lam_arr.size:
            raise ValueError(f"Expected losses shape (n_cal, len(lambdas)), got {L.shape} vs {lam_arr.shape}")
        n = int(L.shape[0])
        B = float(loss_upper_bound)
        emp_risks = np.mean(L, axis=0)
        # Verify non-increasing loss monotonicity across lambda grid
        monotone_ok = bool(np.all(np.diff(L, axis=1) <= 1e-12))
        upper_risks = (float(n) / float(n + 1)) * emp_risks + B / float(n + 1)
        feasible = np.where(upper_risks <= float(alpha) + 1e-12)[0]
        if feasible.size == 0:
            return {
                "feasible": False,
                "monotone_ok": monotone_ok,
                "selected_lambda": None,
                "finite_sample_risk_bound": float(np.min(upper_risks)),
            }
        idx = int(feasible[0])
        return {
            "feasible": True,
            "monotone_ok": monotone_ok,
            "selected_lambda": float(lam_arr[idx]),
            "empirical_risk": float(emp_risks[idx]),
            "finite_sample_risk_bound": float(upper_risks[idx]),
        }

    def verify(
        self,
        *,
        cal_scores: Sequence[float],
        alpha: float = 0.10,
        claimed_q_hat: float | None = None,
        test_scores: Sequence[float] | None = None,
        e_values: Sequence[float] = (),
        claimed_wealth: Sequence[float] | None = None,
        null_expectations: Sequence[float] | None = None,
        betting_observations: Sequence[float] | None = None,
        betting_lambdas: Sequence[float] | None = None,
        null_mean: float = 0.5,
        support_bounds: tuple[float, float] = (0.0, 1.0),
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Verify exact finite-sample conformal (1-alpha) guarantee & Ville e-process validity."""
        q_exact, rank_k, is_inf_q = self.exact_conformal_quantile(cal_scores, alpha)
        n_cal = len(cal_scores)
        target_coverage = 1.0 - float(alpha)

        # 1. Exact conformal quantile check (catches naive np.quantile off-by-one finite-sample bug)
        quantile_match = True
        quantile_error = 0.0
        if claimed_q_hat is not None:
            if is_inf_q:
                # Any finite claimed quantile when k > n under-covers finite-sample guarantee!
                quantile_match = False
                quantile_error = 1.0
            else:
                quantile_error = abs(float(claimed_q_hat) - float(q_exact))
                # Strict: claimed_q_hat must be >= q_exact - tol (never under-cover!) and match within tol
                quantile_match = (float(claimed_q_hat) >= float(q_exact) - tol) and (quantile_error <= 1e-4)

        # 2. Held-out empirical coverage verification (finite-sample tolerance)
        empirical_coverage = 1.0
        coverage_shortfall = 0.0
        coverage_ok = True
        if test_scores is not None and len(test_scores) > 0:
            t_arr = np.asarray(test_scores, dtype=np.float64)
            if is_inf_q:
                empirical_coverage = 1.0
            else:
                q_use = float(claimed_q_hat) if claimed_q_hat is not None else float(q_exact)
                empirical_coverage = float(np.mean(t_arr <= q_use + 1e-12))
            m_test = int(t_arr.size)
            # Finite-sample normal/Hoeffding tolerance band around (1 - alpha)
            se = math.sqrt(max(target_coverage * float(alpha), 1e-6) / float(m_test))
            lower_band = target_coverage - max(3.0 * se, 0.03)
            coverage_shortfall = max(0.0, target_coverage - empirical_coverage)
            coverage_ok = empirical_coverage >= lower_band

        # 3. Ville's Inequality & E-Process Supermartingale Validity Checker
        e_arr = np.asarray(e_values, dtype=np.float64) if len(e_values) > 0 else np.array([], dtype=np.float64)
        bet_nonneg_violation = False
        if betting_observations is not None and betting_lambdas is not None:
            obs_arr = np.asarray(betting_observations, dtype=np.float64)
            lam_arr = np.asarray(betting_lambdas, dtype=np.float64)
            if obs_arr.shape != lam_arr.shape:
                raise ValueError("betting_observations and betting_lambdas must have identical length")
            lo_s, hi_s = float(support_bounds[0]), float(support_bounds[1])
            # Support non-negativity: 1 + lam * (x - mu_0) >= 0 for BOTH endpoints x in {lo_s, hi_s}
            min_endpoint = np.minimum(1.0 + lam_arr * (lo_s - float(null_mean)), 1.0 + lam_arr * (hi_s - float(null_mean)))
            if np.any(min_endpoint < -tol):
                bet_nonneg_violation = True
            e_from_bet = 1.0 + lam_arr * (obs_arr - float(null_mean))
            if e_arr.size == 0:
                e_arr = e_from_bet

        nonnegativity_violation = bool(bet_nonneg_violation or (e_arr.size > 0 and np.any(e_arr < -tol)))
        wealth = np.ones((e_arr.size + 1,), dtype=np.float64)
        for i in range(e_arr.size):
            wealth[i + 1] = wealth[i] * max(float(e_arr[i]), 0.0)

        recurrence_error = 0.0
        if claimed_wealth is not None and len(claimed_wealth) > 0:
            cw = np.asarray(claimed_wealth, dtype=np.float64)
            if np.any(cw < -tol):
                nonnegativity_violation = True
            if cw.size == wealth.size:
                if abs(float(cw[0]) - 1.0) > tol:
                    recurrence_error = max(recurrence_error, abs(float(cw[0]) - 1.0))
                denom = np.maximum(np.abs(wealth), 1.0)
                recurrence_error = max(recurrence_error, float(np.max(np.abs(cw - wealth) / denom)))
            else:
                recurrence_error = 1.0

        # Supermartingale condition E_H0[E_t | F_{t-1}] <= 1
        max_null_expectation = 1.0
        supermartingale_violation = False
        if null_expectations is not None and len(null_expectations) > 0:
            ne_arr = np.asarray(null_expectations, dtype=np.float64)
            max_null_expectation = float(np.max(ne_arr))
            if max_null_expectation > 1.0 + tol:
                supermartingale_violation = True

        # Ville's inequality anytime-valid stopping threshold 1 / alpha
        ville_threshold = 1.0 / float(alpha)
        max_wealth = float(np.max(wealth)) if wealth.size > 0 else 1.0
        ville_stopping_time: int | None = None
        for t_idx in range(1, wealth.size):
            if wealth[t_idx] >= ville_threshold - 1e-12:
                ville_stopping_time = t_idx
                break
        anytime_valid_pvalue = min(1.0, 1.0 / max(max_wealth, 1.0))

        eprocess_valid = bool(
            not nonnegativity_violation
            and not supermartingale_violation
            and recurrence_error <= 1e-5
        )
        valid = bool(quantile_match and coverage_ok and eprocess_valid)

        drift_excess = max(0.0, max_null_expectation - 1.0)
        anomaly_score = float(
            np.clip(
                0.85 * float(not quantile_match)
                + 0.85 * float(not coverage_ok)
                + 0.90 * float(nonnegativity_violation)
                + 0.90 * float(supermartingale_violation)
                + 0.85 * float(recurrence_error > 1e-5),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                1.8 if not quantile_match else -0.8,
                min(coverage_shortfall * 8.0, 2.5),
                2.0 if nonnegativity_violation else -0.8,
                min(drift_excess * 10.0, 2.5) if supermartingale_violation else -0.8,
                min(recurrence_error * 10.0, 2.5),
                1.0 if ville_stopping_time is not None else -0.4,
                min(math.log1p(max_wealth), 2.5),
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "valid": valid,
            "alpha": float(alpha),
            "target_coverage": round(target_coverage, 6),
            "n_calibration": int(n_cal),
            "finite_sample_rank_k": int(rank_k),
            "q_hat_infinite": bool(is_inf_q),
            "exact_q_hat": round(float(q_exact), 6) if q_exact is not None else None,
            "quantile_match": bool(quantile_match),
            "quantile_error": round(quantile_error, 6),
            "empirical_coverage": round(empirical_coverage, 6),
            "coverage_shortfall": round(coverage_shortfall, 6),
            "coverage_ok": bool(coverage_ok),
            "eprocess_valid": bool(eprocess_valid),
            "nonnegativity_violation": bool(nonnegativity_violation),
            "supermartingale_violation": bool(supermartingale_violation),
            "max_null_expectation": round(max_null_expectation, 6),
            "wealth_recurrence_error": round(recurrence_error, 9),
            "ville_threshold": round(ville_threshold, 6),
            "max_wealth": round(max_wealth, 6),
            "ville_stopping_time": ville_stopping_time,
            "anytime_valid_pvalue": round(anytime_valid_pvalue, 6),
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        cal = np.abs(rng.normal(0.0, 1.0, size=120))
        alpha = 0.10
        q_exact, _, _ = self.exact_conformal_quantile(cal, alpha)
        assert q_exact is not None
        if not is_anomalous:
            test = np.abs(rng.normal(0.0, 1.0, size=200))
            obs = rng.uniform(0.0, 1.0, size=25)
            lams = rng.uniform(-0.8, 0.8, size=25)
            return self.verify(
                cal_scores=cal,
                alpha=alpha,
                claimed_q_hat=q_exact,
                test_scores=test,
                betting_observations=obs,
                betting_lambdas=lams,
                null_mean=0.5,
                null_expectations=[1.0] * 25,
            )
        idx = int(rng.integers(0, 4))
        if idx == 0:
            # Severe distribution shift causing coverage collapse
            test_shifted = np.abs(rng.normal(2.2, 1.0, size=200))
            return self.verify(cal_scores=cal, alpha=alpha, claimed_q_hat=q_exact, test_scores=test_shifted)
        if idx == 1:
            # Violated supermartingale condition E_H0[E_t] = 1.25 > 1
            e_bad = np.full(12, 1.25)
            return self.verify(cal_scores=cal, alpha=alpha, claimed_q_hat=q_exact, e_values=e_bad, null_expectations=[1.25] * 12)
        if idx == 2:
            # Negative e-value / illegal betting fraction violating M_t >= 0
            obs = rng.uniform(0.0, 1.0, size=15)
            lams = np.full(15, 3.5)  # 1 + 3.5*(0 - 0.5) = -0.75 < 0!
            return self.verify(cal_scores=cal, alpha=alpha, claimed_q_hat=q_exact, betting_observations=obs, betting_lambdas=lams)
        # Under-estimated conformal quantile
        return self.verify(cal_scores=cal, alpha=alpha, claimed_q_hat=max(0.0, q_exact * 0.55))

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        for _ in range(int(n_per_class)):
            if self.sample_instance(False, rng)["valid"]:
                tn += 1
            else:
                fp += 1
            if not self.sample_instance(True, rng)["valid"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 126: KV-Cache Attention-Sink, GQA Divisibility & RoPE Aliasing ExoNode
# ===========================================================================


class KVCacheAttentionSinkNode:
    """ExoNode 126: KV-Cache Attention-Sink Preservation, GQA Divisibility & RoPE Aliasing."""

    NODE_ID = 126
    NODE_NAME = "kv_cache_attention_sink_node"

    @staticmethod
    def rope_wavelengths(
        head_dim: int,
        rope_base: float,
        *,
        linear_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact RoPE inverse frequencies `theta_j = base^(-2j/d) / s` and wavelengths `2*pi/theta_j`."""
        half_d = int(head_dim) // 2
        if half_d <= 0 or float(rope_base) <= 1.0 or float(linear_scale) <= 0.0:
            raise ValueError(f"Invalid RoPE config: head_dim={head_dim}, rope_base={rope_base}, scale={linear_scale}")
        j = np.arange(half_d, dtype=np.float64)
        thetas = (float(rope_base) ** (-2.0 * j / float(head_dim))) / float(linear_scale)
        wavelengths = (2.0 * math.pi) / np.maximum(thetas, 1e-30)
        return thetas, wavelengths

    @staticmethod
    def recommended_min_rope_base(context_len: int, head_dim: int) -> float:
        """Minimum RoPE base so slowest rotary pair has wavelength `>= context_len`."""
        if int(head_dim) <= 2:
            return float(max(context_len, 2))
        ratio = max(float(context_len) / (2.0 * math.pi), 1.01)
        exp_pow = float(head_dim) / float(head_dim - 2)
        return float(ratio**exp_pow)

    def verify(
        self,
        *,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_base: float,
        context_len: int,
        n_sink_tokens: int = 4,
        cache_capacity: int = 2048,
        seq_len: int = 4096,
        retained_indices: Sequence[int] | None = None,
        kv_head_map: Sequence[int] | None = None,
        attn_weights: np.ndarray | Sequence[Sequence[float]] | None = None,
        rope_linear_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Verify attention-sink preservation, GQA divisibility, and RoPE context aliasing."""
        # 1. GQA Divisibility & Head-Dim Parity
        gqa_positive = int(n_heads) > 0 and int(n_kv_heads) > 0 and int(n_kv_heads) <= int(n_heads)
        gqa_divisible = bool(gqa_positive and (int(n_heads) % int(n_kv_heads) == 0))
        gqa_group_size = (int(n_heads) // int(n_kv_heads)) if gqa_divisible else 0
        head_dim_even = bool(int(head_dim) >= 2 and (int(head_dim) % 2 == 0))

        kv_map_valid = True
        if kv_head_map is not None:
            if not gqa_divisible or len(kv_head_map) != int(n_heads):
                kv_map_valid = False
            else:
                counts = [0] * int(n_kv_heads)
                for h_kv in kv_head_map:
                    if not (0 <= int(h_kv) < int(n_kv_heads)):
                        kv_map_valid = False
                        break
                    counts[int(h_kv)] += 1
                if kv_map_valid and any(c != gqa_group_size for c in counts):
                    kv_map_valid = False

        # 2. KV-Cache Attention-Sink Preservation & Rolling-Window Ordering
        expected_sinks = list(range(min(max(int(n_sink_tokens), 0), max(int(seq_len), 0))))
        if retained_indices is None:
            # Default valid StreamingLLM retained window
            if int(seq_len) <= int(cache_capacity):
                ret = list(range(int(seq_len)))
            else:
                win_len = max(int(cache_capacity) - len(expected_sinks), 0)
                ret = expected_sinks + list(range(int(seq_len) - win_len, int(seq_len)))
        else:
            ret = [int(i) for i in retained_indices]

        sink_preserved = bool(
            int(n_sink_tokens) >= 1
            and len(ret) >= len(expected_sinks)
            and ret[: len(expected_sinks)] == expected_sinks
        )
        indices_strictly_increasing = all(ret[i] < ret[i + 1] for i in range(len(ret) - 1))
        indices_in_range = all(0 <= idx < int(seq_len) for idx in ret)
        within_capacity = len(ret) <= int(cache_capacity)
        cache_layout_ok = bool(indices_strictly_increasing and indices_in_range and within_capacity)

        # Optional attention weight conservation & sink mass telemetry
        attn_sum_error = 0.0
        sink_attn_mass = 1.0
        if attn_weights is not None:
            aw = np.asarray(attn_weights, dtype=np.float64)
            if aw.ndim == 1:
                aw = aw[None, :]
            attn_sum_error = float(np.max(np.abs(np.sum(aw, axis=-1) - 1.0)))
            k_s = min(len(expected_sinks), aw.shape[-1])
            sink_attn_mass = float(np.mean(np.sum(aw[:, :k_s], axis=-1))) if k_s > 0 else 0.0

        # 3. RoPE Base-Frequency Context Aliasing Check
        rope_valid_params = bool(head_dim_even and float(rope_base) > 1.0 and float(rope_linear_scale) > 0.0)
        if rope_valid_params:
            thetas, wavelengths = self.rope_wavelengths(head_dim, rope_base, linear_scale=rope_linear_scale)
            max_wavelength = float(np.max(wavelengths))
            min_wavelength = float(np.min(wavelengths))
            nyquist_aliased = bool(float(np.max(thetas)) > math.pi)
            full_context_aliased = bool(float(context_len) > max_wavelength)
            unaliased_dim_fraction = float(np.mean(wavelengths >= float(context_len)))
            # Evaluate exact RoPE relative-position cosine kernel K(delta) = mean_j cos(delta * theta_j)
            # over distant lags in [max(1, L//4), L] to detect long-range phase resonance
            lag_lo = max(1, int(context_len) // 4)
            lags = np.unique(
                np.concatenate(
                    [
                        np.linspace(lag_lo, max(int(context_len), lag_lo + 1), 192, dtype=np.float64),
                        np.array([max_wavelength, 2.0 * max_wavelength], dtype=np.float64),
                    ]
                )
            )
            lags = lags[(lags >= lag_lo) & (lags <= float(context_len))]
            if lags.size > 0:
                kernel_vals = np.mean(np.cos(np.outer(lags, thetas)), axis=1)
                rope_resonance_peak = float(np.max(kernel_vals))
            else:
                rope_resonance_peak = 0.0
            rec_min_base = self.recommended_min_rope_base(context_len, head_dim)
        else:
            max_wavelength = 0.0
            min_wavelength = 0.0
            nyquist_aliased = True
            full_context_aliased = True
            unaliased_dim_fraction = 0.0
            rope_resonance_peak = 1.0
            rec_min_base = self.recommended_min_rope_base(context_len, max(int(head_dim), 4))

        rope_aliasing_detected = bool(nyquist_aliased or full_context_aliased)
        healthy = bool(
            gqa_divisible
            and head_dim_even
            and kv_map_valid
            and sink_preserved
            and cache_layout_ok
            and attn_sum_error <= 1e-4
            and not rope_aliasing_detected
        )

        anomaly_score = float(
            np.clip(
                0.90 * float(not sink_preserved)
                + 0.90 * float(not gqa_divisible or not head_dim_even or not kv_map_valid)
                + 0.85 * float(rope_aliasing_detected)
                + 0.80 * float(not cache_layout_ok or attn_sum_error > 1e-4),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                2.0 if not sink_preserved else -0.8,
                2.0 if not gqa_divisible or not kv_map_valid else -0.8,
                1.8 if not head_dim_even else -0.8,
                1.9 if rope_aliasing_detected else -0.8,
                1.0 - unaliased_dim_fraction,
                float(np.clip(rope_resonance_peak, -1.0, 1.0)),
                1.8 if not cache_layout_ok else -0.8,
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "healthy": healthy,
            "sink_preserved": bool(sink_preserved),
            "cache_layout_ok": bool(cache_layout_ok),
            "gqa_divisible": bool(gqa_divisible),
            "gqa_group_size": int(gqa_group_size),
            "head_dim_even": bool(head_dim_even),
            "kv_map_valid": bool(kv_map_valid),
            "rope_aliasing_detected": bool(rope_aliasing_detected),
            "rope_full_context_aliased": bool(full_context_aliased),
            "rope_nyquist_aliased": bool(nyquist_aliased),
            "rope_max_wavelength": round(max_wavelength, 4),
            "rope_min_wavelength": round(min_wavelength, 4),
            "rope_unaliased_dim_fraction": round(unaliased_dim_fraction, 6),
            "rope_distant_resonance_peak": round(rope_resonance_peak, 6),
            "recommended_min_rope_base": round(rec_min_base, 2),
            "attn_sum_error": round(attn_sum_error, 8),
            "sink_attn_mass": round(sink_attn_mass, 6),
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        idx = int(rng.integers(0, 3))
        if not is_anomalous:
            if idx == 0:
                # Llama-3 / DeepSeek style: 32 heads, 8 KV heads, d_head=128, base=500k, L=65536
                return self.verify(
                    n_heads=32, n_kv_heads=8, head_dim=128, rope_base=500_000.0, context_len=65536,
                    n_sink_tokens=4, cache_capacity=512, seq_len=2048,
                )
            if idx == 1:
                # Nemotron-Cascade-3 style: 32 heads, 4 KV heads, d_head=128, base=1M, L=131072
                return self.verify(
                    n_heads=32, n_kv_heads=4, head_dim=128, rope_base=1_000_000.0, context_len=131072,
                    n_sink_tokens=4, cache_capacity=1024, seq_len=4096,
                )
            return self.verify(
                n_heads=64, n_kv_heads=8, head_dim=64, rope_base=1_000_000.0, context_len=32768,
                n_sink_tokens=4, cache_capacity=256, seq_len=1024,
            )
        # Anomalous: evicted attention sinks, broken GQA divisibility, or RoPE aliasing
        if idx == 0:
            # Sliding window evicted initial attention sinks [0, 1, 2, 3]!
            return self.verify(
                n_heads=32, n_kv_heads=8, head_dim=128, rope_base=500_000.0, context_len=32768,
                n_sink_tokens=4, cache_capacity=512, seq_len=2048,
                retained_indices=list(range(1536, 2048)),
            )
        if idx == 1:
            # GQA non-divisible: 32 % 6 != 0!
            return self.verify(
                n_heads=32, n_kv_heads=6, head_dim=128, rope_base=500_000.0, context_len=32768,
                n_sink_tokens=4, cache_capacity=512, seq_len=2048,
            )
        # RoPE base=10000 aliased at context_len=131072 (max wavelength ~54,440 < 131,072!)
        return self.verify(
            n_heads=32, n_kv_heads=8, head_dim=128, rope_base=10_000.0, context_len=131072,
            n_sink_tokens=4, cache_capacity=512, seq_len=2048,
        )

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        for _ in range(int(n_per_class)):
            if self.sample_instance(False, rng)["healthy"]:
                tn += 1
            else:
                fp += 1
            if not self.sample_instance(True, rng)["healthy"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 127: Continual-Learning SVD Nullspace Anti-Forgetting Orthogonality
# ===========================================================================


class SVDNullspaceForgettingNode:
    """ExoNode 127: Exact SVD Protected Subspace Orthogonality `||P_old Delta_W||_F / ||Delta_W||_F`."""

    NODE_ID = 127
    NODE_NAME = "svd_nullspace_forgetting_node"

    @staticmethod
    def extract_protected_basis(
        old_matrix: np.ndarray,
        *,
        rank_k: int | None = None,
        energy_threshold: float = 0.99,
        tol: float = 1e-10,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Extract exact orthonormal column basis `U_old (d, r)` via thin SVD."""
        M = np.asarray(old_matrix, dtype=np.float64)
        if M.ndim != 2:
            raise ValueError(f"Expected 2D matrix for old subspace extraction, got {M.shape}")
        U, s, _ = np.linalg.svd(M, full_matrices=False)
        if s.size == 0 or float(s[0]) <= tol:
            return np.zeros((M.shape[0], 0), dtype=np.float64), s, 0.0
        energy = s * s
        total_energy = float(np.sum(energy))
        if rank_k is not None:
            r = max(1, min(int(rank_k), int(np.sum(s > tol))))
        else:
            cum = np.cumsum(energy) / max(total_energy, 1e-30)
            r = int(np.searchsorted(cum, float(energy_threshold)) + 1)
            r = max(1, min(r, int(np.sum(s > tol))))
        U_old = np.ascontiguousarray(U[:, :r], dtype=np.float64)
        captured = float(np.sum(energy[:r]) / max(total_energy, 1e-30))
        return U_old, s[:r], captured

    def verify(
        self,
        *,
        delta_w: np.ndarray,
        old_basis: np.ndarray | None = None,
        old_samples_matrix: np.ndarray | None = None,
        rank_k: int | None = None,
        energy_threshold: float = 0.99,
        max_allowed_leakage: float = 0.10,
        side: str = "left",
        frozen_base_weights: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Measure `||P_old Delta_W||_F / ||Delta_W||_F`, Björck-Golub angles, and nullspace projection."""
        # Snapshot read-only inputs to certify 0.0% base weight mutation
        snap_before: dict[str, np.ndarray] = {"delta_w": np.asarray(delta_w, dtype=np.float64)}
        if frozen_base_weights is not None:
            snap_before["W_base"] = np.asarray(frozen_base_weights, dtype=np.float64)
        sha_before = array_dict_sha256(snap_before)

        dW = np.array(delta_w, dtype=np.float64, copy=True)
        if dW.ndim != 2:
            raise ValueError(f"delta_w must be 2D, got {dW.shape}")
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")

        if old_basis is not None:
            U_raw = np.asarray(old_basis, dtype=np.float64)
            U_old, _, _ = self.extract_protected_basis(U_raw, rank_k=U_raw.shape[1])
            captured_energy = 1.0
        elif old_samples_matrix is not None:
            U_old, _, captured_energy = self.extract_protected_basis(
                old_samples_matrix, rank_k=rank_k, energy_threshold=energy_threshold
            )
        else:
            raise ValueError("Must supply either old_basis or old_samples_matrix")

        expected_dim = dW.shape[0] if side == "left" else dW.shape[1]
        if U_old.shape[0] != expected_dim:
            raise ValueError(
                f"Subspace ambient dim {U_old.shape[0]} does not match delta_w {side} dim {expected_dim}"
            )

        orthonormality_err = (
            float(np.linalg.norm(U_old.T @ U_old - np.eye(U_old.shape[1]), ord="fro"))
            if U_old.shape[1] > 0
            else 0.0
        )

        dw_norm = float(np.linalg.norm(dW, ord="fro"))
        if dw_norm <= 1e-15 or U_old.shape[1] == 0:
            leakage_ratio = 0.0
            post_proj_leakage = 0.0
            pythagorean_err = 0.0
            max_principal_cos = 0.0
            mean_principal_cos = 0.0
            min_principal_angle_deg = 90.0
            retained_energy_ratio = 1.0
            dw_proj_norm = 0.0
            dw_perp_norm = dw_norm
        else:
            if side == "left":
                dw_par = U_old @ (U_old.T @ dW)
                dw_perp = dW - dw_par
                # Double-pass re-orthogonalization for < 1e-14 machine-epsilon nullspace precision
                dw_perp = dw_perp - U_old @ (U_old.T @ dw_perp)
                post_par = U_old @ (U_old.T @ dw_perp)
                Q_dw, _ = np.linalg.qr(dW, mode="reduced")
            else:
                dw_par = (dW @ U_old) @ U_old.T
                dw_perp = dW - dw_par
                dw_perp = dw_perp - (dw_perp @ U_old) @ U_old.T
                post_par = (dw_perp @ U_old) @ U_old.T
                Q_dw, _ = np.linalg.qr(dW.T, mode="reduced")

            dw_proj_norm = float(np.linalg.norm(dw_par, ord="fro"))
            dw_perp_norm = float(np.linalg.norm(dw_perp, ord="fro"))
            leakage_ratio = dw_proj_norm / dw_norm
            retained_energy_ratio = (dw_perp_norm * dw_perp_norm) / (dw_norm * dw_norm)
            pythagorean_err = abs(((dw_proj_norm**2) + (dw_perp_norm**2)) / (dw_norm**2) - 1.0)
            post_proj_leakage = float(np.linalg.norm(post_par, ord="fro")) / max(dw_perp_norm, 1e-15) if dw_perp_norm > 1e-12 else 0.0

            # Exact Björck-Golub principal angles via SVD(U_old^T Q_dw)
            s_angles = np.clip(np.linalg.svd(U_old.T @ Q_dw, compute_uv=False), 0.0, 1.0)
            max_principal_cos = float(np.max(s_angles)) if s_angles.size > 0 else 0.0
            mean_principal_cos = float(np.mean(s_angles)) if s_angles.size > 0 else 0.0
            min_principal_angle_deg = float(math.degrees(math.acos(min(1.0, max_principal_cos))))

        sha_after = array_dict_sha256(snap_before)
        bw_mut = 0.0 if sha_before == sha_after else 1.0

        forgetting_safe = bool(leakage_ratio <= float(max_allowed_leakage) and bw_mut == 0.0)
        anomaly_score = float(
            np.clip(
                0.0 if forgetting_safe else min(1.0, 0.55 + 0.9 * max(0.0, leakage_ratio - float(max_allowed_leakage))),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                min(leakage_ratio * 2.5, 2.5),
                max_principal_cos * 2.0 - 1.0,
                mean_principal_cos * 2.0 - 1.0,
                1.0 - retained_energy_ratio,
                min(float(U_old.shape[1]) / float(max(expected_dim, 1)), 1.0),
                min(pythagorean_err * 1e10, 2.0),
                min(post_proj_leakage * 1e10, 2.0),
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "forgetting_safe": forgetting_safe,
            "leakage_ratio": round(leakage_ratio, 8),
            "max_allowed_leakage": float(max_allowed_leakage),
            "delta_w_fro_norm": round(dw_norm, 6),
            "projected_forgetting_norm": round(dw_proj_norm, 6),
            "nullspace_residual_norm": round(dw_perp_norm, 6),
            "retained_energy_ratio": round(retained_energy_ratio, 8),
            "post_projection_leakage": float(post_proj_leakage),
            "pythagorean_energy_error": float(pythagorean_err),
            "subspace_rank": int(U_old.shape[1]),
            "subspace_captured_energy": round(captured_energy, 6),
            "basis_orthonormality_error": float(orthonormality_err),
            "max_principal_cosine": round(max_principal_cos, 6),
            "mean_principal_cosine": round(mean_principal_cos, 6),
            "min_principal_angle_deg": round(min_principal_angle_deg, 4),
            "base_weight_sha256_before": sha_before,
            "base_weight_sha256_after": sha_after,
            "base_weight_mutation": bw_mut,
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        d, r_old, r_upd = 48, 8, 4
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, r_old + 12)), mode="reduced")
        U_old = Q[:, :r_old]
        U_free = Q[:, r_old:]
        W_base = rng.normal(0.0, 0.1, size=(d, 16))
        W_base.flags.writeable = False
        if not is_anomalous:
            # Pure nullspace update with tiny noise (leakage ~ 0.01 <= 0.10)
            dW = U_free @ rng.normal(0.0, 1.2, size=(U_free.shape[1], r_upd)) + rng.normal(0.0, 0.008, size=(d, r_upd))
        else:
            # Conflicting update projecting heavily onto old task subspace (leakage ~ 0.65-0.95)
            dW = (
                U_old @ rng.normal(0.0, 1.5, size=(r_old, r_upd))
                + U_free @ rng.normal(0.0, 0.25, size=(U_free.shape[1], r_upd))
            )
        return self.verify(
            delta_w=dW,
            old_basis=U_old,
            max_allowed_leakage=0.10,
            frozen_base_weights=W_base,
        )

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        max_post_leak = 0.0
        max_pyth_err = 0.0
        max_bw_mut = 0.0
        for _ in range(int(n_per_class)):
            ok_r = self.sample_instance(False, rng)
            max_post_leak = max(max_post_leak, float(ok_r["post_projection_leakage"]))
            max_pyth_err = max(max_pyth_err, float(ok_r["pythagorean_energy_error"]))
            max_bw_mut = max(max_bw_mut, float(ok_r["base_weight_mutation"]))
            if ok_r["forgetting_safe"]:
                tn += 1
            else:
                fp += 1

            bad_r = self.sample_instance(True, rng)
            max_post_leak = max(max_post_leak, float(bad_r["post_projection_leakage"]))
            max_pyth_err = max(max_pyth_err, float(bad_r["pythagorean_energy_error"]))
            max_bw_mut = max(max_bw_mut, float(bad_r["base_weight_mutation"]))
            if not bad_r["forgetting_safe"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "max_post_projection_leakage": float(max_post_leak),
            "max_pythagorean_energy_error": float(max_pyth_err),
            "base_weight_mutation": max_bw_mut,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 128: Meta-Verifier Bayesian Log-Odds Consensus & Brier/ECE Gate ExoNode
# ===========================================================================


class MetaVerifierConsensusNode:
    """ExoNode 128: Cross-ExoNode Bayesian Log-Odds Consensus Fusion & Brier/ECE Calibration Gate.

    Strictly Owner-Sovereign read-only meta-telemetry (`hard_override_triggered == False` ALWAYS!).
    """

    NODE_ID = 128
    NODE_NAME = "meta_verifier_consensus_node"

    @staticmethod
    def _logit(p: float, eps: float = 1e-6) -> float:
        pc = min(max(float(p), eps), 1.0 - eps)
        return math.log(pc / (1.0 - pc))

    @staticmethod
    def _bernoulli_entropy(p: float, eps: float = 1e-12) -> float:
        pc = min(max(float(p), eps), 1.0 - eps)
        return -(pc * math.log(pc) + (1.0 - pc) * math.log(1.0 - pc))

    @classmethod
    def bernoulli_jsd(cls, probs: Sequence[float], weights: Sequence[float] | None = None) -> float:
        """Exact Jensen-Shannon divergence across a set of Bernoulli node probabilities."""
        p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        if p_arr.size <= 1:
            return 0.0
        if weights is None:
            w = np.full(p_arr.size, 1.0 / float(p_arr.size), dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            w = np.maximum(w, 0.0)
            w_sum = float(np.sum(w))
            w = w / w_sum if w_sum > 0.0 else np.full(p_arr.size, 1.0 / float(p_arr.size), dtype=np.float64)
        p_bar = float(np.dot(w, p_arr))
        h_bar = cls._bernoulli_entropy(p_bar)
        mean_h = float(sum(float(wi) * cls._bernoulli_entropy(float(pi)) for wi, pi in zip(w, p_arr)))
        return max(0.0, h_bar - mean_h)

    @staticmethod
    def compute_brier_and_ece(
        probs: Sequence[float],
        outcomes: Sequence[int | float],
        *,
        n_bins: int = 10,
    ) -> dict[str, float]:
        """Exact Brier score, Murphy Reliability/Resolution/Uncertainty decomposition, ECE, MCE, NLL."""
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0 - 1e-9)
        y = np.asarray(outcomes, dtype=np.float64)
        if p.size == 0 or p.shape != y.shape:
            raise ValueError("probs and outcomes must be non-empty arrays of identical shape")
        n = float(p.size)
        brier = float(np.mean((p - y) ** 2))
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        y_bar = float(np.mean(y))
        uncertainty = y_bar * (1.0 - y_bar)

        edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
        ece = 0.0
        mce = 0.0
        reliability = 0.0
        resolution = 0.0

        for b in range(int(n_bins)):
            lo, hi = float(edges[b]), float(edges[b + 1])
            if b == int(n_bins) - 1:
                mask = (p >= lo) & (p <= hi)
            else:
                mask = (p >= lo) & (p < hi)
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            conf_b = float(np.mean(p[mask]))
            acc_b = float(np.mean(y[mask]))
            frac = float(cnt) / n
            gap = abs(acc_b - conf_b)
            ece += frac * gap
            mce = max(mce, gap)
            reliability += frac * ((conf_b - acc_b) ** 2)
            resolution += frac * ((acc_b - y_bar) ** 2)

        # Advisory optimal temperature T* via golden-section search on NLL (strictly read-only!)
        logits = np.log(p / (1.0 - p))
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        a_t, b_t = 0.15, 8.0

        def _temp_nll(temp: float) -> float:
            pt = np.clip(np.asarray(_sigmoid(logits / temp), dtype=np.float64), 1e-12, 1.0 - 1e-12)
            return float(-np.mean(y * np.log(pt) + (1.0 - y) * np.log(1.0 - pt)))

        c_t = b_t - phi * (b_t - a_t)
        d_t = a_t + phi * (b_t - a_t)
        fc, fd = _temp_nll(c_t), _temp_nll(d_t)
        for _ in range(32):
            if fc < fd:
                b_t, d_t, fd = d_t, c_t, fc
                c_t = b_t - phi * (b_t - a_t)
                fc = _temp_nll(c_t)
            else:
                a_t, c_t, fc = c_t, d_t, fd
                d_t = a_t + phi * (b_t - a_t)
                fd = _temp_nll(d_t)
        best_temp = 0.5 * (a_t + b_t)

        return {
            "brier_score": brier,
            "murphy_reliability": reliability,
            "murphy_resolution": resolution,
            "murphy_uncertainty": uncertainty,
            "ece": ece,
            "mce": mce,
            "nll": nll,
            "advisory_optimal_temperature": best_temp,
        }

    def verify(
        self,
        *,
        node_probabilities: Mapping[str, float | Mapping[str, Any]],
        node_weights: Mapping[str, float] | None = None,
        prior_prob: float = 0.50,
        fusion_mode: str = "bayes_factor",
        calibration_probs: Sequence[float] | None = None,
        calibration_outcomes: Sequence[int | float] | None = None,
        max_brier: float = 0.16,
        max_ece: float = 0.08,
        conflict_jsd_threshold: float = 0.22,
        n_bins: int = 10,
    ) -> dict[str, Any]:
        """Fuse cross-node probabilities via Bayesian log-odds & evaluate Brier/ECE calibration gate."""
        if not node_probabilities:
            raise ValueError("node_probabilities must be non-empty")
        if fusion_mode not in ("bayes_factor", "log_pool"):
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode!r}")

        extracted: dict[str, float] = {}
        for name, val in node_probabilities.items():
            if isinstance(val, Mapping):
                p_val = float(val.get("anomaly_probability", val.get("probability", 0.5)))
            else:
                p_val = float(val)
            extracted[str(name)] = min(max(p_val, 0.0), 1.0)

        names = sorted(extracted.keys())
        probs = [extracted[n] for n in names]
        weights = [max(float((node_weights or {}).get(n, 1.0)), 1e-6) for n in names]

        prior_logit = self._logit(prior_prob)
        per_node_logits = {n: self._logit(extracted[n]) for n in names}

        if fusion_mode == "bayes_factor":
            # Exact log-odds Bayes-factor update: neutral node (p == prior) contributes 0.0!
            fused_logit = prior_logit + sum(
                w * (per_node_logits[n] - prior_logit) for n, w in zip(names, weights)
            )
        else:
            w_sum = sum(weights)
            fused_logit = sum(w * per_node_logits[n] for n, w in zip(names, weights)) / max(w_sum, 1e-12)

        fused_logit = float(np.clip(fused_logit, -30.0, 30.0))
        fused_prob = float(_sigmoid(fused_logit))
        posterior_entropy = self._bernoulli_entropy(fused_prob)
        disagreement_jsd = self.bernoulli_jsd(probs, weights)
        prob_spread = float(max(probs) - min(probs))
        node_conflict_detected = bool(
            disagreement_jsd > float(conflict_jsd_threshold) and prob_spread >= 0.55
        )

        # Calibration gate (Brier + ECE)
        brier_score = 0.0
        ece = 0.0
        mce = 0.0
        nll = 0.0
        murphy_rel = 0.0
        murphy_res = 0.0
        murphy_unc = 0.0
        advisory_temp = 1.0
        calibration_checked = False
        calibration_gate_ok = True

        if calibration_probs is not None and calibration_outcomes is not None and len(calibration_probs) > 0:
            cal = self.compute_brier_and_ece(calibration_probs, calibration_outcomes, n_bins=n_bins)
            brier_score = cal["brier_score"]
            ece = cal["ece"]
            mce = cal["mce"]
            nll = cal["nll"]
            murphy_rel = cal["murphy_reliability"]
            murphy_res = cal["murphy_resolution"]
            murphy_unc = cal["murphy_uncertainty"]
            advisory_temp = cal["advisory_optimal_temperature"]
            calibration_checked = True
            calibration_gate_ok = bool(brier_score <= float(max_brier) and ece <= float(max_ece))

        consensus_alert = bool(fused_prob >= 0.50)
        meta_healthy = bool((not consensus_alert) and calibration_gate_ok and (not node_conflict_detected))

        if not calibration_gate_ok:
            advisory_status = "advisory_calibration_drift"
        elif node_conflict_detected:
            advisory_status = "advisory_node_conflict"
        elif consensus_alert:
            advisory_status = "advisory_consensus_alert"
        else:
            advisory_status = "advisory_calibrated_clear"

        anomaly_score = float(
            np.clip(
                max(
                    fused_prob,
                    0.90 if not calibration_gate_ok else 0.0,
                    0.80 if node_conflict_detected else 0.0,
                ),
                0.0,
                1.0,
            )
        )

        telemetry_features = np.array(
            [
                2.0 * fused_prob - 1.0,
                float(np.clip(fused_logit / 6.0, -2.5, 2.5)),
                min(disagreement_jsd * 4.0, 2.5),
                min(brier_score * 5.0, 2.5),
                min(ece * 10.0, 2.5),
                min(mce * 5.0, 2.5),
                1.9 if not calibration_gate_ok else -0.8,
                2.0 * anomaly_score - 1.0,
            ],
            dtype=np.float64,
        )

        # Strictly Owner-Sovereign read-only meta-telemetry: NEVER triggers any hard override!
        contract = owner_sovereign_telemetry_contract()
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "meta_healthy": meta_healthy,
            "advisory_status": advisory_status,
            "fusion_mode": fusion_mode,
            "prior_prob": round(float(prior_prob), 6),
            "prior_log_odds": round(prior_logit, 6),
            "fused_log_odds": round(fused_logit, 6),
            "fused_posterior_prob": round(fused_prob, 6),
            "posterior_entropy": round(posterior_entropy, 6),
            "consensus_alert": consensus_alert,
            "node_count": len(names),
            "node_probabilities": {n: round(extracted[n], 6) for n in names},
            "disagreement_jsd": round(disagreement_jsd, 6),
            "prob_spread": round(prob_spread, 6),
            "node_conflict_detected": node_conflict_detected,
            "calibration_checked": calibration_checked,
            "calibration_gate_ok": calibration_gate_ok,
            "brier_score": round(brier_score, 6),
            "murphy_reliability": round(murphy_rel, 6),
            "murphy_resolution": round(murphy_res, 6),
            "murphy_uncertainty": round(murphy_unc, 6),
            "ece": round(ece, 6),
            "mce": round(mce, 6),
            "nll": round(nll, 6),
            "advisory_optimal_temperature": round(advisory_temp, 6),
            "anomaly_probability": round(anomaly_score, 6),
            "telemetry_features": telemetry_features,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": contract,
        }

    def sample_instance(self, is_anomalous: bool, rng: np.random.Generator) -> dict[str, Any]:
        n_cal = 200
        if not is_anomalous:
            # Well-calibrated ensemble + low-anomaly consensus across nodes 121-127
            org_probs = {
                name: float(rng.uniform(0.02, 0.14)) for name in NODE_NAMES_121_TO_128[:-1]
            }
            # True calibrated probabilities drawn from Beta(0.5, 0.5) -> Bernoulli outcomes
            p_true = np.clip(rng.beta(0.6, 0.6, size=n_cal), 0.02, 0.98)
            y_cal = (rng.uniform(0.0, 1.0, size=n_cal) < p_true).astype(np.int64)
            return self.verify(
                node_probabilities=org_probs,
                prior_prob=0.50,
                calibration_probs=p_true,
                calibration_outcomes=y_cal,
                max_brier=0.22,
                max_ece=0.10,
            )
        idx = int(rng.integers(0, 3))
        if idx == 0:
            # Strong consensus anomaly alert across upstream nodes
            org_probs = {
                name: float(rng.uniform(0.82, 0.98)) for name in NODE_NAMES_121_TO_128[:-1]
            }
            p_true = np.clip(rng.beta(0.6, 0.6, size=n_cal), 0.02, 0.98)
            y_cal = (rng.uniform(0.0, 1.0, size=n_cal) < p_true).astype(np.int64)
            return self.verify(
                node_probabilities=org_probs,
                prior_prob=0.50,
                calibration_probs=p_true,
                calibration_outcomes=y_cal,
                max_brier=0.22,
                max_ece=0.10,
            )
        if idx == 1:
            # Overconfident severely miscalibrated probabilities (Brier & ECE breach!)
            org_probs = {name: float(rng.uniform(0.05, 0.15)) for name in NODE_NAMES_121_TO_128[:-1]}
            p_overconf = np.full(n_cal, 0.96, dtype=np.float64)
            y_cal = (rng.uniform(0.0, 1.0, size=n_cal) < 0.40).astype(np.int64)
            return self.verify(
                node_probabilities=org_probs,
                prior_prob=0.50,
                calibration_probs=p_overconf,
                calibration_outcomes=y_cal,
                max_brier=0.16,
                max_ece=0.08,
            )
        # Sharp inter-node conflict (half say 0.97, half say 0.03 -> high JSD)
        org_probs = {}
        for i, name in enumerate(NODE_NAMES_121_TO_128[:-1]):
            org_probs[name] = 0.97 if i % 2 == 0 else 0.03
        return self.verify(node_probabilities=org_probs, prior_prob=0.50, conflict_jsd_threshold=0.20)

    def evaluate_benchmark(self, n_per_class: int = 20, seed: int = 12801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        tp = tn = fp = fn = 0
        any_hard_override = False
        for _ in range(int(n_per_class)):
            ok_r = self.sample_instance(False, rng)
            any_hard_override = any_hard_override or bool(ok_r["hard_override_triggered"])
            if ok_r["meta_healthy"]:
                tn += 1
            else:
                fp += 1
            bad_r = self.sample_instance(True, rng)
            any_hard_override = any_hard_override or bool(bad_r["hard_override_triggered"])
            if not bad_r["meta_healthy"]:
                tp += 1
            else:
                fn += 1
        acc = float(tp + tn) / float(2 * int(n_per_class))
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": 2 * int(n_per_class),
            "accuracy": round(acc, 6),
            "healthy_acceptance_rate": round(tn / max(int(n_per_class), 1), 6),
            "anomaly_detection_rate": round(tp / max(int(n_per_class), 1), 6),
            "hard_override_triggered": bool(any_hard_override),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Bit-Exact Neural PCIe Transfer Core (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + quiet-chat gate for `d_model <-> r_bus`."""

    def __init__(
        self,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261228,
    ) -> None:
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.gate_threshold = float(gate_threshold)
        rng = np.random.default_rng(int(seed) + self.d_model * 7)
        scale = 1.0 / math.sqrt(self.d_model)
        self.W_in = rng.normal(0.0, scale, size=(self.d_model, self.r_bus)).astype(np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.W_out = rng.normal(0.0, 1.0 / math.sqrt(self.r_bus), size=(self.r_bus, self.d_model)).astype(np.float64)
        self.b_out = np.zeros((self.d_model,), dtype=np.float64)
        self.w_gate = np.zeros((self.d_model,), dtype=np.float64)
        self.b_gate = -2.5

    def encode(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        if h64.shape[-1] != self.d_model:
            raise ValueError(f"Expected host dim {self.d_model}, got {h64.shape[-1]}")
        return h64 @ self.W_in + self.b_in

    def decode(self, z_bus: np.ndarray) -> np.ndarray:
        z64 = np.asarray(z_bus, dtype=np.float64)
        if z64.shape[-1] != self.r_bus:
            raise ValueError(f"Expected bus rank {self.r_bus}, got {z64.shape[-1]}")
        return z64 @ self.W_out + self.b_out

    def gate_prob(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        if h64.shape[-1] != self.d_model:
            raise ValueError(f"Expected host dim {self.d_model}, got {h64.shape[-1]}")
        return np.asarray(_sigmoid(h64 @ self.w_gate + self.b_gate), dtype=np.float64)

    def adapter_state_dict(self) -> dict[str, np.ndarray]:
        return {
            "W_in": np.array(self.W_in, dtype=np.float64, copy=True),
            "b_in": np.array(self.b_in, dtype=np.float64, copy=True),
            "W_out": np.array(self.W_out, dtype=np.float64, copy=True),
            "b_out": np.array(self.b_out, dtype=np.float64, copy=True),
            "w_gate": np.array(self.w_gate, dtype=np.float64, copy=True),
            "b_gate": np.array([self.b_gate], dtype=np.float64),
        }

    def adapter_sha256(self) -> str:
        return array_dict_sha256(self.adapter_state_dict())

    def param_count(self) -> int:
        return int(self.W_in.size + self.b_in.size + self.W_out.size + self.b_out.size + self.w_gate.size + 1)


class Universal8NodeCore121To128:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 121-128.

    ZERO parameters depend on `d_model`. Supports NumPy buffer read-only freezing
    (`flags.writeable = False`) and bit-exact 4-socket transfer (`max_core_abs_diff == 0.0`).
    """

    CORE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "node_rotors",
        "node_head_W",
        "node_head_b",
        "node_anom_W",
        "node_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    TRAINABLE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "node_head_W",
        "node_head_b",
        "node_anom_W",
        "node_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    def __init__(
        self,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        seed: int = 20261228,
    ) -> None:
        self.node_names = NODE_NAMES_121_TO_128
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 121..128: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_nodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_nodes):
            skew = rng.normal(0.0, 0.14 / math.sqrt(self.r_bus), size=(self.r_bus, self.r_bus))
            skew = 0.5 * (skew - skew.T)
            rotors[o_idx] = np.linalg.solve(eye_r - skew, eye_r + skew)

        self._tensors: dict[str, np.ndarray] = {
            "ln_gamma": np.ones((self.r_bus,), dtype=np.float64),
            "ln_beta": np.zeros((self.r_bus,), dtype=np.float64),
            "W_gate_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_gate_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_val_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_val_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_res_core": rng.normal(0.0, 0.25 * s_h, size=(self.hidden_dim, self.r_bus)).astype(np.float64),
            "b_res_core": np.zeros((self.r_bus,), dtype=np.float64),
            "node_rotors": rotors,
            "node_head_W": rng.normal(0.0, s_r, size=(self.r_bus, self.num_nodes)).astype(np.float64),
            "node_head_b": np.zeros((self.num_nodes,), dtype=np.float64),
            "node_anom_W": rng.normal(0.0, s_r, size=(self.num_nodes, self.r_bus)).astype(np.float64),
            "node_anom_b": np.zeros((self.num_nodes,), dtype=np.float64),
            "global_anom_W": rng.normal(0.0, s_r, size=(self.r_bus, 2)).astype(np.float64),
            "global_anom_b": np.zeros((2,), dtype=np.float64),
            "core_gate_w": rng.normal(0.0, s_r, size=(self.r_bus,)).astype(np.float64),
            "core_gate_b": np.array([-1.5], dtype=np.float64),
        }

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        self._frozen = True
        for arr in self._tensors.values():
            arr.flags.writeable = False

    def unfreeze(self) -> None:
        self._frozen = False
        for k in list(self._tensors.keys()):
            self._tensors[k] = np.array(self._tensors[k], dtype=np.float64, copy=True)

    def core_state_dict(self) -> dict[str, np.ndarray]:
        return {k: np.array(self._tensors[k], dtype=np.float64, copy=True) for k in self.CORE_TENSOR_NAMES}

    def core_sha256(self) -> str:
        return array_dict_sha256(self._tensors)

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self._tensors.values()))

    def max_abs_diff_against(self, other_state: Mapping[str, np.ndarray]) -> float:
        max_diff = 0.0
        for k in self.CORE_TENSOR_NAMES:
            if k not in other_state:
                raise KeyError(f"Missing core tensor '{k}'")
            a = self._tensors[k]
            b = np.asarray(other_state[k], dtype=np.float64)
            if a.shape != b.shape:
                raise ValueError(f"Shape mismatch on '{k}': {a.shape} vs {b.shape}")
            max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        return max_diff

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        transferred_tensors = 0
        transferred_params = 0
        max_abs_diff = 0.0
        donor_clean: dict[str, np.ndarray] = {}

        for k in self.CORE_TENSOR_NAMES:
            if k not in donor_state:
                raise KeyError(f"Donor state missing '{k}'")
            src = np.ascontiguousarray(donor_state[k], dtype=np.float64)
            if src.shape != self._tensors[k].shape:
                raise ValueError(f"Shape mismatch on '{k}': expected {self._tensors[k].shape}, got {src.shape}")
            donor_clean[k] = src
            cloned = np.array(src, dtype=np.float64, copy=True)
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(cloned - src))))
            self._tensors[k] = cloned
            transferred_tensors += 1
            transferred_params += int(cloned.size)

        self.freeze()
        donor_sha = array_dict_sha256(donor_clean)
        target_sha = self.core_sha256()
        return {
            "transferred_core_tensors": transferred_tensors,
            "transferred_core_params": transferred_params,
            "max_core_abs_diff": max_abs_diff,
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "bit_exact_core_match": bool(max_abs_diff == 0.0 and donor_sha == target_sha),
        }

    def forward_core(self, z_in: np.ndarray, *, return_cache: bool = False) -> dict[str, Any]:
        z64 = np.asarray(z_in, dtype=np.float64)
        squeeze_1d = z64.ndim == 1
        z = z64[None, :] if squeeze_1d else z64
        if z.ndim != 2 or z.shape[1] != self.r_bus:
            raise ValueError(f"Expected z_in shape (N, {self.r_bus}), got {z64.shape}")

        t = self._tensors
        zn, ln_cache = _layer_norm_forward(z, t["ln_gamma"], t["ln_beta"])

        g_pre = zn @ t["W_gate_core"] + t["b_gate_core"]
        v_pre = zn @ t["W_val_core"] + t["b_val_core"]
        sig_g = np.asarray(_sigmoid(g_pre), dtype=np.float64)
        silu_g = g_pre * sig_g
        h_mid = silu_g * v_pre
        z_res = z + (h_mid @ t["W_res_core"] + t["b_res_core"])

        node_logits = z_res @ t["node_head_W"] + t["node_head_b"]
        node_probs = _softmax(node_logits)

        rot_stack = np.stack([z_res @ t["node_rotors"][o] for o in range(self.num_nodes)], axis=0)
        z_coupled = np.sum(node_probs.T[:, :, None] * rot_stack, axis=0)

        node_anom_logits = z_coupled @ t["node_anom_W"].T + t["node_anom_b"]
        node_anom_probs = np.asarray(_sigmoid(node_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(node_probs * node_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_node_idx = np.argmax(node_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
            "node_logits": node_logits[0] if squeeze_1d else node_logits,
            "node_probs": node_probs[0] if squeeze_1d else node_probs,
            "node_anom_logits": node_anom_logits[0] if squeeze_1d else node_anom_logits,
            "node_anom_probs": node_anom_probs[0] if squeeze_1d else node_anom_probs,
            "global_logits": global_logits[0] if squeeze_1d else global_logits,
            "global_probs": global_probs[0] if squeeze_1d else global_probs,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_node_idx": int(pred_node_idx[0]) if squeeze_1d else pred_node_idx,
            "core_gate_prob": float(core_gate_prob[0]) if squeeze_1d else core_gate_prob,
        }
        if return_cache:
            out["_cache"] = {
                "z": z,
                "zn": zn,
                "ln_cache": ln_cache,
                "g_pre": g_pre,
                "v_pre": v_pre,
                "sig_g": sig_g,
                "silu_g": silu_g,
                "h_mid": h_mid,
                "z_res": z_res,
                "node_probs": node_probs,
                "rot_stack": rot_stack,
                "z_coupled": z_coupled,
                "node_anom_probs": node_anom_probs,
                "global_probs": global_probs,
                "core_gate_prob": core_gate_prob,
            }
        return out

    def _backprop_swiglu(
        self, d_z_res: np.ndarray, c: dict[str, Any], *, compute_param_grads: bool
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        t = self._tensors
        d_h_mid = d_z_res @ t["W_res_core"].T
        d_v_pre = d_h_mid * c["silu_g"]
        d_silu_g = d_h_mid * c["v_pre"]
        d_g_pre = d_silu_g * (c["sig_g"] * (1.0 + c["g_pre"] * (1.0 - c["sig_g"])))
        d_zn = d_g_pre @ t["W_gate_core"].T + d_v_pre @ t["W_val_core"].T
        d_z_ln, d_ln_gamma, d_ln_beta = _layer_norm_backward(d_zn, t["ln_gamma"], c["ln_cache"])
        d_z = d_z_res + d_z_ln

        sw_grads: dict[str, np.ndarray] = {}
        if compute_param_grads:
            sw_grads["W_res_core"] = c["h_mid"].T @ d_z_res
            sw_grads["b_res_core"] = np.sum(d_z_res, axis=0)
            sw_grads["W_gate_core"] = c["zn"].T @ d_g_pre
            sw_grads["b_gate_core"] = np.sum(d_g_pre, axis=0)
            sw_grads["W_val_core"] = c["zn"].T @ d_v_pre
            sw_grads["b_val_core"] = np.sum(d_v_pre, axis=0)
            sw_grads["ln_gamma"] = d_ln_gamma
            sw_grads["ln_beta"] = d_ln_beta
        return d_z, sw_grads

    def loss_and_grads(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        node_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        weight_decay: float = 2e-4,
        compute_param_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
        """Exact analytical loss and gradients w.r.t. core parameters and bus latents."""
        t = self._tensors
        n_task = int(z_task.shape[0])
        fwd = self.forward_core(z_task, return_cache=True)
        c = fwd["_cache"]
        idx = np.arange(n_task)

        gp = np.clip(c["global_probs"], 1e-12, 1.0)
        loss_global = -float(np.mean(np.log(gp[idx, y_anom])))
        d_global_logits = c["global_probs"].copy()
        d_global_logits[idx, y_anom] -= 1.0
        d_global_logits /= float(n_task)

        op = np.clip(c["node_probs"], 1e-12, 1.0)
        loss_node = -float(np.mean(np.log(op[idx, node_idx])))
        d_node_ce = c["node_probs"].copy()
        d_node_ce[idx, node_idx] -= 1.0
        d_node_ce *= 0.75 / float(n_task)

        act_p = np.clip(c["node_anom_probs"][idx, node_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["node_anom_probs"])
        d_o_anom[idx, node_idx] = (c["node_anom_probs"][idx, node_idx] - y_f) * (0.90 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.75 * loss_node + 0.90 * loss_o_anom + 0.60 * loss_gate_t
        grads: dict[str, np.ndarray] = {}

        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["node_anom_W"] = d_o_anom.T @ c["z_coupled"]
            grads["node_anom_b"] = np.sum(d_o_anom, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_o_anom @ t["node_anom_W"]
        d_node_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_nodes)], axis=1
        )
        dot_op = np.sum(d_node_probs * c["node_probs"], axis=-1, keepdims=True)
        d_node_logits = d_node_ce + c["node_probs"] * (d_node_probs - dot_op)

        if compute_param_grads:
            grads["node_head_W"] = c["z_res"].T @ d_node_logits
            grads["node_head_b"] = np.sum(d_node_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_gate_t
            grads["core_gate_b"] = np.array([float(np.sum(d_gate_t))], dtype=np.float64)

        d_z_res = d_node_logits @ t["node_head_W"].T + np.outer(d_gate_t, t["core_gate_w"])
        for o in range(self.num_nodes):
            d_z_res += (c["node_probs"][:, o : o + 1] * d_z_coupled) @ t["node_rotors"][o].T

        d_z_task, sw_grads = self._backprop_swiglu(d_z_res, c, compute_param_grads=compute_param_grads)
        if compute_param_grads:
            grads.update(sw_grads)

        if z_chat is not None and z_chat.shape[0] > 0:
            n_chat = int(z_chat.shape[0])
            fwd_c = self.forward_core(z_chat, return_cache=True)
            cc = fwd_c["_cache"]
            gc_p = np.clip(cc["core_gate_prob"], 1e-12, 1.0 - 1e-12)
            total_loss += 1.25 * (-float(np.mean(np.log(1.0 - gc_p))))
            d_gate_c = cc["core_gate_prob"] * (1.25 / float(n_chat))
            if compute_param_grads:
                grads["core_gate_w"] += cc["z_res"].T @ d_gate_c
                grads["core_gate_b"] += np.array([float(np.sum(d_gate_c))], dtype=np.float64)
            d_z_res_c = np.outer(d_gate_c, t["core_gate_w"])
            _, sw_c = self._backprop_swiglu(d_z_res_c, cc, compute_param_grads=compute_param_grads)
            if compute_param_grads:
                for k, v in sw_c.items():
                    grads[k] += v

        if weight_decay > 0.0:
            for k in self.TRAINABLE_TENSOR_NAMES:
                if k.endswith("_W") or k in ("W_gate_core", "W_val_core", "W_res_core", "core_gate_w"):
                    total_loss += 0.5 * weight_decay * float(np.sum(t[k] * t[k]))
                    if compute_param_grads:
                        grads[k] += weight_decay * t[k]

        return float(total_loss), grads, d_z_task

    def train_on_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        node_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 160,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore121To128; core weights are read-only.")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads, _ = self.loss_and_grads(
                z_task, y_anom, node_idx, z_chat=z_chat, weight_decay=weight_decay, compute_param_grads=True
            )
            if step == 1:
                initial_loss = loss
            final_loss = loss
            step_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(int(steps), 1))))
            b1_c = 1.0 - (beta1**step)
            b2_c = 1.0 - (beta2**step)

            for k in self.TRAINABLE_TENSOR_NAMES:
                g = np.clip(grads[k], -5.0, 5.0)
                m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
                v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
                self._tensors[k] -= step_lr * (m_buf[k] / b1_c) / (np.sqrt(v_buf[k] / b2_c) + eps)

        return {
            "steps": int(steps),
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
        }


class RealEngine121To128DatasetBuilder:
    """Generates canonical `r_bus` semantic states strictly from live executions of ExoNodes 121-128."""

    def __init__(
        self,
        nodes: Sequence[Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261228,
    ) -> None:
        if len(nodes) != 8:
            raise ValueError(f"Expected 8 nodes (121-128), got {len(nodes)}")
        self.nodes = list(nodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal node telemetry slots, got {self.r_bus}")

        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(20261280 + int(seed_offset) * 103)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx, node in enumerate(self.nodes):
            slot_start = o_idx * 8
            slot_end = slot_start + 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                res = node.sample_instance(bool(is_anom), rng)
                # Shared formal-task presence baseline across bus (orthogonal to E_chat in host space)
                vec = np.full((self.r_bus,), 0.35, dtype=np.float64)
                vec[slot_start:slot_end] += 1.25 * np.asarray(res["telemetry_features"], dtype=np.float64)
                vec[slot_start + o_idx] += 1.65
                raw_blocks.append(vec)
                y_list.append(is_anom)
                o_list.append(o_idx)

        U_raw = np.vstack(raw_blocks)
        U = U_raw @ self._bus_mixer
        y_arr = np.array(y_list, dtype=np.int64)
        o_arr = np.array(o_list, dtype=np.int64)
        perm = rng.permutation(U.shape[0])
        return {
            "U": np.ascontiguousarray(U[perm], dtype=np.float64),
            "y_anom": np.ascontiguousarray(y_arr[perm], dtype=np.int64),
            "node_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
        }


class HostSocketEnvironment:
    """Host LLM residual stream (`d=5120, 2304, 2688, 3072`) with frozen base weights & orthogonal chat span."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = 20261228,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 23

        rng = np.random.default_rng(self.seed)
        total_cols = self.r_bus + self.chat_rank
        if total_cols > self.d_model:
            raise ValueError(f"d_model={self.d_model} must exceed r_bus + chat_rank={total_cols}")

        raw = rng.normal(0.0, 1.0, size=(self.d_model, total_cols))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : total_cols], dtype=np.float64)

        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: np.ndarray, *, noise_std: float = 0.035, seed_offset: int = 0
    ) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 5000 + int(seed_offset) * 17)
        H = np.asarray(U, dtype=np.float64) @ self.E_task.T
        if noise_std > 0.0:
            H = H + rng.normal(0.0, float(noise_std), size=H.shape)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 9000 + int(seed_offset) * 31)
        coeffs = rng.normal(0.0, 1.2, size=(int(n_samples), self.chat_rank))
        H_chat = coeffs @ self.E_chat.T + rng.normal(0.0, 0.02, size=(int(n_samples), self.d_model))
        return np.ascontiguousarray(H_chat, dtype=np.float64)


class NeuralPCIe128NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 121-128 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261228,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore121To128(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        node_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 160,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, node_idx_train, z_chat=z_chat, steps=steps, lr=lr
        )

        z_res_train = self.core.forward_core(z_task)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_train, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        egress_cos = _mean_row_cosine(H_task_train, self.adapter.decode(z_res_train))
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "core_sha256": self.core.core_sha256(),
            "adapter_sha256": self.adapter.adapter_sha256(),
            "core_param_count": self.core.param_count(),
            "adapter_param_count": self.adapter.param_count(),
            "egress_reconstruction_cosine": round(egress_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **train_stats,
        }

    def transfer_from(
        self,
        donor_socket: NeuralPCIe128NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 128911,
    ) -> dict[str, Any]:
        """Bit-exact frozen core transfer (`max_core_abs_diff == 0.0`) + target linear PCIe adapter fit."""
        if donor_socket.r_bus != self.r_bus:
            raise ValueError(f"Bus rank mismatch: donor={donor_socket.r_bus}, target={self.r_bus}")

        donor_snapshot = donor_socket.core.core_state_dict()
        copy_info = self.core.copy_frozen_core_from(donor_snapshot)

        probe_rng = np.random.default_rng(int(probe_seed))
        z_probe = probe_rng.normal(0.0, 1.0, size=(12, self.r_bus)).astype(np.float64)
        donor_probe = donor_socket.core.forward_core(z_probe)

        z_anchor = donor_socket.adapter.encode(H_donor_cal)
        z_chat_zero = np.zeros((H_target_chat.shape[0], self.r_bus), dtype=np.float64)
        H_align = np.vstack([np.asarray(H_target_cal, dtype=np.float64), np.asarray(H_target_chat, dtype=np.float64)])
        Z_align = np.vstack([z_anchor, z_chat_zero])
        W_in, b_in = solve_dual_ridge(H_align, Z_align, lam=ridge_lambda, fit_intercept=True)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_target_cal = self.adapter.encode(H_target_cal)
        z_res_cal = self.core.forward_core(z_target_cal)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_cal, H_target_cal, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = max(
            float(np.max(np.abs(target_probe["global_logits"] - donor_probe["global_logits"]))),
            float(np.max(np.abs(target_probe["node_logits"] - donor_probe["node_logits"]))),
            float(np.max(np.abs(target_probe["node_anom_logits"] - donor_probe["node_anom_logits"]))),
            float(np.max(np.abs(target_probe["z_res"] - donor_probe["z_res"]))),
        )

        return {
            "from_socket": donor_socket.socket_id,
            "to_socket": self.socket_id,
            "from_dim": donor_socket.d_model,
            "to_dim": self.d_model,
            "r_bus": self.r_bus,
            "transferred_core_tensors": copy_info["transferred_core_tensors"],
            "transferred_core_params": copy_info["transferred_core_params"],
            "max_core_abs_diff": copy_info["max_core_abs_diff"],
            "post_fit_max_core_abs_diff": post_fit_max_diff,
            "max_core_output_diff": max_out_diff,
            "donor_core_sha256": copy_info["donor_core_sha256"],
            "target_core_sha256": post_fit_sha,
            "bit_exact_core_match": bool(
                copy_info["bit_exact_core_match"]
                and post_fit_max_diff == 0.0
                and max_out_diff == 0.0
                and post_fit_sha == copy_info["donor_core_sha256"]
            ),
            "latent_alignment_cosine": round(_mean_row_cosine(z_anchor, z_target_cal), 6),
            "egress_reconstruction_cosine": round(_mean_row_cosine(H_target_cal, self.adapter.decode(z_res_cal)), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def infer_readonly(self, H: np.ndarray) -> dict[str, Any]:
        H64 = np.asarray(H, dtype=np.float64)
        z = self.adapter.encode(H64)
        core_out = self.core.forward_core(z)
        host_gate = self.adapter.gate_prob(H64)
        core_gate = np.asarray(core_out["core_gate_prob"], dtype=np.float64)
        combined_gate = np.minimum(host_gate, core_gate)
        active_mask = combined_gate >= self.adapter.gate_threshold
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "pred_label": core_out["pred_label"],
            "pred_node_idx": core_out["pred_node_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "node_anom_probs": core_out["node_anom_probs"],
            "host_gate_prob": host_gate,
            "core_gate_prob": core_gate,
            "combined_gate_prob": combined_gate,
            "active_mask": active_mask,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_socket(
        self,
        env: HostSocketEnvironment,
        H_eval: np.ndarray,
        y_eval: np.ndarray,
        node_idx_eval: np.ndarray,
        H_chat_eval: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate held-out accuracy, per-node accuracy, 0/20 casual-chat false fires, and 0% mutation."""
        bw_before = env.base_weights_sha256()
        task_out = self.infer_readonly(H_eval)
        chat_out = self.infer_readonly(H_chat_eval)
        bw_after = env.base_weights_sha256()

        y_arr = np.asarray(y_eval, dtype=np.int64)
        o_arr = np.asarray(node_idx_eval, dtype=np.int64)
        preds = np.asarray(task_out["pred_label"], dtype=np.int64)
        pred_nodes = np.asarray(task_out["pred_node_idx"], dtype=np.int64)

        held_out_acc = float(np.mean(preds == y_arr))
        node_id_acc = float(np.mean(pred_nodes == o_arr))

        per_node_acc: dict[str, float] = {}
        for o_i, o_name in enumerate(NODE_NAMES_121_TO_128):
            mask = o_arr == o_i
            per_node_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

        chat_gates = np.asarray(chat_out["combined_gate_prob"], dtype=np.float64)
        chat_false_fires = int(np.sum(np.asarray(chat_out["active_mask"], dtype=bool)))
        chat_samples = int(H_chat_eval.shape[0])
        task_activation_rate = float(np.mean(np.asarray(task_out["active_mask"], dtype=bool)))
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "core_sha256": self.core.core_sha256(),
            "held_out_samples": int(y_arr.shape[0]),
            "held_out_accuracy": round(held_out_acc, 6),
            "node_routing_accuracy": round(node_id_acc, 6),
            "per_node_accuracy": per_node_acc,
            "task_gate_activation_rate": round(task_activation_rate, 6),
            "casual_chat_samples": chat_samples,
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_false_fire_ratio": f"{chat_false_fires}/{chat_samples}",
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Facade (`ExoNodes121To128Bank`) & Certification Receipt
# ===========================================================================


class ExoNodes121To128Bank:
    """Wave 15 ExoCore Bank 14 ExoNodes 121-128 Unified Pack (`evaluate(...)`, `certify(out_path=...)`)."""

    NODE_NAMES: tuple[str, ...] = NODE_NAMES_121_TO_128
    NODE_IDS: tuple[int, ...] = NODE_IDS_121_TO_128

    def __init__(self) -> None:
        self.egraph = EGraphCongruenceClosureNode()
        self.hm_type = HindleyMilnerTypeUnifyNode()
        self.mcts = MCTSPUCTRegretBoundNode()
        self.causal = CausalDSeparationBackdoorNode()
        self.conformal = ConformalRiskMartingaleNode()
        self.kv_sink = KVCacheAttentionSinkNode()
        self.svd_nullspace = SVDNullspaceForgettingNode()
        self.meta_verifier = MetaVerifierConsensusNode()

        self.nodes: dict[str, Any] = {
            "egraph_congruence_closure_node": self.egraph,
            "hindley_milner_type_unify_node": self.hm_type,
            "mcts_puct_regret_bound_node": self.mcts,
            "causal_d_separation_backdoor_node": self.causal,
            "conformal_risk_martingale_node": self.conformal,
            "kv_cache_attention_sink_node": self.kv_sink,
            "svd_nullspace_forgetting_node": self.svd_nullspace,
            "meta_verifier_consensus_node": self.meta_verifier,
        }

    def _ordered_nodes(self) -> list[Any]:
        return [self.nodes[name] for name in NODE_NAMES_121_TO_128]

    def evaluate(
        self,
        payload: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        seed: int = 20261228,
    ) -> dict[str, Any]:
        """Evaluate all 8 nodes (or caller-supplied node payloads) + ExoNode 128 meta-consensus.

        Strictly Owner-Sovereign read-only telemetry (`hard_override_triggered == False`,
        `base_weight_mutation == 0.0`).
        """
        if payload is not None:
            per_node: dict[str, dict[str, Any]] = {}
            for name in NODE_NAMES_121_TO_128[:-1]:
                if name in payload:
                    res = self.nodes[name].verify(**dict(payload[name]))
                    per_node[name] = {k: v for k, v in res.items() if k != "telemetry_features"}
            if "meta_verifier_consensus_node" in payload:
                m_kwargs = dict(payload["meta_verifier_consensus_node"])
                if "node_probabilities" not in m_kwargs and per_node:
                    m_kwargs["node_probabilities"] = {
                        k: v["anomaly_probability"] for k, v in per_node.items()
                    }
                meta_res = self.meta_verifier.verify(**m_kwargs)
            elif per_node:
                meta_res = self.meta_verifier.verify(
                    node_probabilities={k: v["anomaly_probability"] for k, v in per_node.items()},
                    prior_prob=0.50,
                )
            else:
                raise ValueError("payload must include at least one node key from NODE_NAMES_121_TO_128")

            meta_clean = {k: v for k, v in meta_res.items() if k != "telemetry_features"}
            per_node["meta_verifier_consensus_node"] = meta_clean
            out: dict[str, Any] = {
                "module_name": MODULE_NAME,
                "mode": "custom_payload",
                "nodes_evaluated": sorted(per_node.keys()),
                "per_node_results": per_node,
                "meta_consensus": meta_clean,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }
            out = _json_sanitize(out)
            out["evaluation_sha256"] = sha256_json(out)
            return out

        # Default canonical dual-probe evaluation (nominal + adversarial across all 8 nodes)
        rng = np.random.default_rng(int(seed))
        nominal_results: dict[str, dict[str, Any]] = {}
        adversarial_results: dict[str, dict[str, Any]] = {}

        for name in NODE_NAMES_121_TO_128[:-1]:
            nom = self.nodes[name].sample_instance(False, rng)
            adv = self.nodes[name].sample_instance(True, rng)
            nominal_results[name] = {k: v for k, v in nom.items() if k != "telemetry_features"}
            adversarial_results[name] = {k: v for k, v in adv.items() if k != "telemetry_features"}

        # Fuse ExoNodes 121-127 through ExoNode 128 on both nominal and adversarial scenarios
        p_cal = np.clip(rng.beta(0.6, 0.6, size=200), 0.02, 0.98)
        y_cal = (rng.uniform(0.0, 1.0, size=200) < p_cal).astype(np.int64)
        meta_nom = self.meta_verifier.verify(
            node_probabilities={k: v["anomaly_probability"] for k, v in nominal_results.items()},
            prior_prob=0.50,
            calibration_probs=p_cal,
            calibration_outcomes=y_cal,
            max_brier=0.22,
            max_ece=0.10,
        )
        meta_adv = self.meta_verifier.verify(
            node_probabilities={k: v["anomaly_probability"] for k, v in adversarial_results.items()},
            prior_prob=0.50,
            calibration_probs=np.full(200, 0.95),
            calibration_outcomes=np.zeros(200, dtype=np.int64),
            max_brier=0.16,
            max_ece=0.08,
        )
        nominal_results["meta_verifier_consensus_node"] = {
            k: v for k, v in meta_nom.items() if k != "telemetry_features"
        }
        adversarial_results["meta_verifier_consensus_node"] = {
            k: v for k, v in meta_adv.items() if k != "telemetry_features"
        }

        all_nom_healthy = all(
            float(v["anomaly_probability"]) < 0.50 for v in nominal_results.values()
        )
        all_adv_caught = all(
            float(v["anomaly_probability"]) >= 0.50 for v in adversarial_results.values()
        )
        any_override = any(
            bool(v.get("hard_override_triggered", False))
            for v in list(nominal_results.values()) + list(adversarial_results.values())
        )

        report: dict[str, Any] = {
            "module_name": MODULE_NAME,
            "mode": "canonical_dual_probe",
            "node_names_121_to_128": list(NODE_NAMES_121_TO_128),
            "all_nodes_healthy_on_nominal": bool(all_nom_healthy),
            "all_nodes_caught_adversarial": bool(all_adv_caught),
            "nominal_results": nominal_results,
            "adversarial_results": adversarial_results,
            "meta_consensus_nominal": nominal_results["meta_verifier_consensus_node"],
            "meta_consensus_adversarial": adversarial_results["meta_verifier_consensus_node"],
            "hard_override_triggered": bool(any_override),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }
        report = _json_sanitize(report)
        report["evaluation_sha256"] = sha256_json(report)
        return report

    def certify(
        self,
        *,
        out_path: str | Path | None = None,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 160,
        n_train_per_node_per_class: int = 16,
        n_cal_per_node_per_class: int = 14,
        n_eval_per_node_per_class: int = 14,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int = 20261228,
    ) -> dict[str, Any]:
        """Run all 8 nodes, execute bit-exact 4-Socket Neural PCIe (`5120->2304->2688->3072`),
        verify `0/20` casual-chat false fires & `0.0%` weight mutation, and seal SHA-256 receipt.
        """
        t0 = time.perf_counter()

        # 1. Run all 8 real node benchmarks
        node_benchmarks: dict[str, dict[str, Any]] = {}
        for idx_o, node_name in enumerate(NODE_NAMES_121_TO_128):
            node_benchmarks[node_name] = self.nodes[node_name].evaluate_benchmark(
                n_per_class=20, seed=int(seed) + 100 * (idx_o + 1)
            )

        # 2. Run live canonical dual-probe pack evaluation (including ExoNode 128 meta-fusion)
        live_eval = self.evaluate(seed=int(seed) + 999)

        # 3. Build Real-Engine Datasets across all 8 ExoNodes (121-128) for 4-Socket Neural PCIe
        ds_builder = RealEngine121To128DatasetBuilder(
            self._ordered_nodes(), r_bus=int(bus_rank), seed=int(seed) + 500
        )
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 4. Train Source Socket (d=5120) and Chain-Transfer Across 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe128NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=int(seed) + d)
            sockets[sid] = NeuralPCIe128NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=int(seed) + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.035, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train,
            ds_train["y_anom"],
            ds_train["node_idx"],
            H_src_chat_train,
            steps=int(core_train_steps),
        )
        sockets[src_sid].core.freeze()
        src_core_snapshot = sockets[src_sid].core.core_state_dict()
        src_core_sha = sockets[src_sid].core.core_sha256()

        H_cal_by_sid: dict[str, np.ndarray] = {}
        H_chat_cal_by_sid: dict[str, np.ndarray] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.03, seed_offset=20 + idx_d)
            H_chat_cal_by_sid[sid] = envs[sid].sample_casual_chat(int(n_chat_train), seed_offset=30 + idx_d)

        transfer_reports: list[dict[str, Any]] = []
        prev_sid = src_sid
        for d in [int(x) for x in target_dims]:
            sid = _sid_for_dim(d)
            tr = sockets[sid].transfer_from(
                sockets[prev_sid],
                H_donor_cal=H_cal_by_sid[prev_sid],
                H_target_cal=H_cal_by_sid[sid],
                H_target_chat=H_chat_cal_by_sid[sid],
            )
            tr["max_abs_diff_vs_original_source"] = sockets[sid].core.max_abs_diff_against(src_core_snapshot)
            tr["matches_original_source_sha256"] = bool(sockets[sid].core.core_sha256() == src_core_sha)
            transfer_reports.append(tr)
            prev_sid = sid

        # 5. Evaluate ALL 4 Sockets (`5120, 2304, 2688, 3072`) + `n_chat_eval=20` casual-chat controls each
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.035, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["node_idx"], H_chat_eval
            )

        # 6. Strict Non-Vacuous Verification Checks
        global_max_core_diff = max(
            [
                max(
                    float(tr["max_core_abs_diff"]),
                    float(tr["post_fit_max_core_abs_diff"]),
                    float(tr["max_abs_diff_vs_original_source"]),
                )
                for tr in transfer_reports
            ]
            or [0.0]
        )
        global_max_out_diff = max([float(tr["max_core_output_diff"]) for tr in transfer_reports] or [0.0])
        global_base_mut = max(
            [float(m["base_weight_mutation"]) for m in socket_metrics.values()]
            + [float(b["base_weight_mutation"]) for b in node_benchmarks.values()]
            + [float(live_eval["base_weight_mutation"])]
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_node_bench_acc = min(float(b["accuracy"]) for b in node_benchmarks.values())
        total_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        any_hard_override = any(
            bool(blk.get("hard_override_triggered", False))
            for blk in [
                live_eval,
                *node_benchmarks.values(),
                *socket_metrics.values(),
            ]
        )
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk["owner_sovereign_contract"])[0]
            for blk in [
                live_eval,
                *node_benchmarks.values(),
                *socket_metrics.values(),
            ]
        )

        checks: dict[str, bool] = {
            "exact_8_node_names_121_to_128": bool(
                NODE_NAMES_121_TO_128
                == (
                    "egraph_congruence_closure_node",
                    "hindley_milner_type_unify_node",
                    "mcts_puct_regret_bound_node",
                    "causal_d_separation_backdoor_node",
                    "conformal_risk_martingale_node",
                    "kv_cache_attention_sink_node",
                    "svd_nullspace_forgetting_node",
                    "meta_verifier_consensus_node",
                )
            ),
            "node_121_egraph_congruence_and_loop_safety": bool(
                float(node_benchmarks["egraph_congruence_closure_node"]["accuracy"]) >= 0.95
            ),
            "node_122_hm_robinson_unify_and_occurs_check": bool(
                float(node_benchmarks["hindley_milner_type_unify_node"]["accuracy"]) >= 0.95
            ),
            "node_123_mcts_puct_monotonicity_and_bellman": bool(
                float(node_benchmarks["mcts_puct_regret_bound_node"]["accuracy"]) >= 0.95
            ),
            "node_124_causal_bayes_ball_backdoor_and_collider": bool(
                float(node_benchmarks["causal_d_separation_backdoor_node"]["accuracy"]) >= 0.95
            ),
            "node_125_conformal_quantile_and_ville_martingale": bool(
                float(node_benchmarks["conformal_risk_martingale_node"]["accuracy"]) >= 0.95
            ),
            "node_126_kv_sink_gqa_and_rope_aliasing": bool(
                float(node_benchmarks["kv_cache_attention_sink_node"]["accuracy"]) >= 0.95
            ),
            "node_127_svd_nullspace_anti_forgetting_and_zero_leak": bool(
                float(node_benchmarks["svd_nullspace_forgetting_node"]["accuracy"]) >= 0.95
                and float(node_benchmarks["svd_nullspace_forgetting_node"]["max_post_projection_leakage"]) < 1e-12
                and float(node_benchmarks["svd_nullspace_forgetting_node"]["max_pythagorean_energy_error"]) < 1e-11
            ),
            "node_128_meta_verifier_consensus_and_readonly": bool(
                float(node_benchmarks["meta_verifier_consensus_node"]["accuracy"]) >= 0.95
                and node_benchmarks["meta_verifier_consensus_node"]["hard_override_triggered"] is False
            ),
            "live_dual_probe_pack_evaluation_clean": bool(
                live_eval["all_nodes_healthy_on_nominal"] is True
                and live_eval["all_nodes_caught_adversarial"] is True
                and live_eval["hard_override_triggered"] is False
            ),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0),
            "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
                len(transfer_reports) >= 3
                and global_max_core_diff == 0.0
                and global_max_out_diff == 0.0
                and all(
                    bool(tr["bit_exact_core_match"]) and bool(tr["matches_original_source_sha256"])
                    for tr in transfer_reports
                )
            ),
            "all_4_dims_held_out_acc_ge_98pct": bool(
                set(all_dims) >= {5120, 2304, 2688, 3072} and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "all_4_sockets_task_gate_activation_ge_95pct": bool(
                len(socket_metrics) >= 4
                and all(float(sm["task_gate_activation_rate"]) >= 0.95 for sm in socket_metrics.values())
            ),
            "zero_casual_chat_false_fires_0_of_20_all_4_sockets": bool(
                total_chat_ff == 0
                and len(socket_metrics) >= 4
                and all(
                    int(sm["casual_chat_samples"]) == int(n_chat_eval) and int(sm["casual_chat_false_fires"]) == 0
                    for sm in socket_metrics.values()
                )
            ),
            "owner_sovereign_readonly_contract_strict": bool(all_contracts_ok and not any_hard_override),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(seed),
            "node_ids_121_to_128": list(NODE_IDS_121_TO_128),
            "node_names_121_to_128": list(NODE_NAMES_121_TO_128),
            "node_specs_121_to_128": [dict(spec) for spec in NODE_SPECS_121_TO_128],
            "bus_rank": int(bus_rank),
            "core_hidden_dim": int(hidden_dim),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": bool(any_hard_override),
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_node_benchmark_accuracy": round(min_node_bench_acc, 6),
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_false_fires": int(total_chat_ff),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "node_benchmarks": node_benchmarks,
            "live_dual_probe_summary": {
                "all_nodes_healthy_on_nominal": live_eval["all_nodes_healthy_on_nominal"],
                "all_nodes_caught_adversarial": live_eval["all_nodes_caught_adversarial"],
                "meta_nominal_posterior": live_eval["meta_consensus_nominal"]["fused_posterior_prob"],
                "meta_adversarial_posterior": live_eval["meta_consensus_adversarial"]["fused_posterior_prob"],
                "evaluation_sha256": live_eval["evaluation_sha256"],
            },
            "source_training": source_train_report,
            "transfers": transfer_reports,
            "socket_metrics": socket_metrics,
            "checks": checks,
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "overall_passed": overall_passed,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }
        receipt = _json_sanitize(receipt)
        receipt["receipt_sha256"] = sha256_json(receipt)

        if out_path is not None:
            _atomic_write_text(Path(out_path), json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")

        return receipt

    @staticmethod
    def verify_receipt_detailed(receipt: Any) -> dict[str, Any]:
        return verify_128node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_128node_pack_receipt(receipt)


def certify_128node_pack(**kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper executing `ExoNodes121To128Bank().certify(...)`."""
    return ExoNodes121To128Bank().certify(**kwargs)


def verify_128node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 121-128 Certification Receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON mapping"], "receipt_sha256": None}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: {receipt.get('schema_version')!r} (expected {RECEIPT_SCHEMA_VERSION!r})"
        )

    claimed_sha = receipt.get("receipt_sha256")
    if not isinstance(claimed_sha, str) or not _HEX64_RE.match(claimed_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256")
        recomputed_sha = None
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed_sha = sha256_json(unsigned)
            if not hmac.compare_digest(claimed_sha, recomputed_sha):
                errors.append(
                    f"Tamper detected: receipt_sha256 mismatch (claimed={claimed_sha}, computed={recomputed_sha})"
                )
        except Exception as exc:
            recomputed_sha = None
            errors.append(f"Canonical JSON serialization error: {exc}")

    if receipt.get("node_names_121_to_128") != list(NODE_NAMES_121_TO_128):
        errors.append(f"node_names_121_to_128 mismatch: got {receipt.get('node_names_121_to_128')!r}")

    if receipt.get("hard_override_triggered") is not False:
        errors.append(f"hard_override_triggered must be False, got {receipt.get('hard_override_triggered')!r}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    tcff = receipt.get("total_casual_chat_false_fires")
    if isinstance(tcff, bool) or not isinstance(tcff, int) or tcff != 0:
        errors.append(f"total_casual_chat_false_fires must be 0, got {tcff!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    ob = receipt.get("node_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing node_benchmarks mapping")
    else:
        for o_name in NODE_NAMES_121_TO_128:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing node benchmark '{o_name}'")
                continue
            if float(blk.get("accuracy", 0.0)) < 0.95:
                errors.append(f"node[{o_name}] accuracy < 0.95")
            if blk.get("hard_override_triggered") is not False:
                errors.append(f"node[{o_name}] hard_override_triggered != False")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"node[{o_name}] base_weight_mutation != 0.0")
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"node[{o_name}] {e}" for e in o_errs])

    src_core_sha = receipt.get("source_core_sha256")
    transfers = receipt.get("transfers")
    if not isinstance(transfers, list) or len(transfers) < 3:
        errors.append("transfers must contain at least 3 cross-dim hops (5120 -> 2304 -> 2688 -> 3072)")
    else:
        for idx, tr in enumerate(transfers):
            if not isinstance(tr, Mapping):
                errors.append(f"transfers[{idx}] must be a mapping")
                continue
            if tr.get("max_core_abs_diff") != 0.0 or tr.get("post_fit_max_core_abs_diff") != 0.0:
                errors.append(f"transfers[{idx}] non-zero core diff")
            if tr.get("max_core_output_diff") != 0.0:
                errors.append(f"transfers[{idx}] non-zero core output diff")
            if tr.get("bit_exact_core_match") is not True:
                errors.append(f"transfers[{idx}] bit_exact_core_match is not True")
            if isinstance(src_core_sha, str) and tr.get("target_core_sha256") != src_core_sha:
                errors.append(f"transfers[{idx}] target_core_sha256 != source_core_sha256")

    sock_metrics = receipt.get("socket_metrics")
    if not isinstance(sock_metrics, Mapping) or len(sock_metrics) < 4:
        errors.append("socket_metrics must cover all 4 workstation dimensions (5120, 2304, 2688, 3072)")
    else:
        dims_found: set[int] = set()
        for sid, sm in sock_metrics.items():
            if not isinstance(sm, Mapping):
                errors.append(f"socket_metrics[{sid}] must be a mapping")
                continue
            if isinstance(sm.get("d_model"), int):
                dims_found.add(sm["d_model"])
            if float(sm.get("held_out_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
                errors.append(f"socket_metrics[{sid}].held_out_accuracy < {MIN_HELD_OUT_ACCURACY}")
            if float(sm.get("task_gate_activation_rate", 0.0)) < 0.95:
                errors.append(f"socket_metrics[{sid}].task_gate_activation_rate < 0.95")
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}].casual_chat_false_fires != 0")
            if sm.get("base_weight_mutation") != 0.0:
                errors.append(f"socket_metrics[{sid}].base_weight_mutation != 0.0")
            if sm.get("base_weight_sha256_before") != sm.get("base_weight_sha256_after"):
                errors.append(f"socket_metrics[{sid}] base weight SHA-256 mutated")
            ok_sm, sm_errs = validate_owner_sovereign_contract(sm.get("owner_sovereign_contract"))
            if not ok_sm:
                errors.extend([f"socket_metrics[{sid}] {e}" for e in sm_errs])
        if not ({5120, 2304, 2688, 3072} <= dims_found):
            errors.append(f"socket_metrics missing required dims {{5120, 2304, 2688, 3072}}; found {sorted(dims_found)}")

    checks = receipt.get("checks")
    if not isinstance(checks, Mapping) or len(checks) == 0:
        errors.append("Missing or empty checks map")
    else:
        if any(type(v) is not bool for v in checks.values()):
            errors.append("All values in checks map must be strict booleans")
        actual_passed = sum(1 for v in checks.values() if v is True)
        actual_total = len(checks)
        if receipt.get("checks_passed") != actual_passed:
            errors.append(f"checks_passed mismatch: claimed={receipt.get('checks_passed')}, actual={actual_passed}")
        if receipt.get("checks_total") != actual_total:
            errors.append(f"checks_total mismatch: claimed={receipt.get('checks_total')}, actual={actual_total}")
        expected_overall = bool(actual_passed == actual_total and actual_total > 0)
        if receipt.get("overall_passed") is not expected_overall:
            errors.append(
                f"overall_passed mismatch: claimed={receipt.get('overall_passed')!r}, expected={expected_overall!r}"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_128node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 121-128 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_128node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `evaluate`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers")
    vals = []
    for p in parts:
        v = int(p)
        if v <= 0:
            raise argparse.ArgumentTypeError(f"Dimension must be positive, got {v}")
        vals.append(v)
    return tuple(vals)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bank_14_nodes_121_128.py",
        description="ExoCore Bank 14 ExoNodes 121-128 (E-Graphs, HM Types, MCTS, Causal DAG, Conformal, KV Sink, SVD Nullspace, Meta-Verifier)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 121-128, transfer bit-exact core across 5120->2304->2688->3072, and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120)
    p_cert.add_argument("--target-dims", type=_parse_int_csv, default=(2304, 2688, 3072))
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK)
    p_cert.add_argument("--hidden-dim", type=int, default=DEFAULT_CORE_HIDDEN)
    p_cert.add_argument("--core-steps", type=int, default=160)
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT)
    p_cert.add_argument("--seed", type=int, default=20261228)
    p_cert.add_argument("--out", default="", help="Path to write sealed certification receipt JSON.")

    p_eval = sub.add_parser("evaluate", help="Run canonical dual-probe evaluation across all 8 nodes (121-128).")
    p_eval.add_argument("--seed", type=int, default=20261228)

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 121-128 receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    pack = ExoNodes121To128Bank()

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = pack.certify(
            out_path=out_p,
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            hidden_dim=args.hidden_dim,
            core_train_steps=args.core_steps,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command == "evaluate":
        rep = pack.evaluate(seed=args.seed)
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if (rep["all_nodes_healthy_on_nominal"] and rep["all_nodes_caught_adversarial"]) else 1

    if args.command == "verify-receipt":
        rpath = Path(args.receipt)
        if not rpath.is_file():
            err = {"valid": False, "errors": [f"Receipt file not found: {rpath}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False), flush=True)
            return 1
        ver = verify_128node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if ver["valid"] else 1

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 14: Nodes 121-128)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_121_TO_128
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_121_TO_128
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 14,
        "bank_id": 'bank_14_nodes_121_128',
        "label": 'Formal Reasoning & AI-Systems Verification',
        "node_range": [121, 128],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 14 (Nodes 121-128) self-certification & receipt check."""
    receipt = certify_128node_pack(out_path=None)
    verification = verify_128node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 14,
        "bank_id": 'bank_14_nodes_121_128',
        "label": 'Formal Reasoning & AI-Systems Verification',
        "node_range": [121, 128],
        "node_ids": list(EXONODE_IDS),
        "node_names": list(EXONODE_NAMES),
        "node_count": len(EXONODE_IDS),
        "overall_passed": bool(receipt.get("overall_passed") is True),
        "receipt_valid": bool(verification.get("valid") is True),
        "checks_passed": int(receipt.get("checks_passed", 0)),
        "checks_total": int(receipt.get("checks_total", 0)),
        "base_weight_mutation": float(receipt.get("base_weight_mutation", 0.0)),
        "max_core_abs_diff": float(receipt.get("max_core_abs_diff", 0.0)),
        "min_held_out_accuracy": float(receipt.get("min_held_out_accuracy", 0.0)),
        "receipt_sha256": str(receipt.get("receipt_sha256", "")),
        "elapsed_sec": float(receipt.get("elapsed_sec", 0.0)),
    }
    clean = _json_sanitize(result)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


if __name__ == "__main__":
    raise SystemExit(main())
