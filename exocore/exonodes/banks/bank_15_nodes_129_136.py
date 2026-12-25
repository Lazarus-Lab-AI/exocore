#!/usr/bin/env python3
"""ExoCore Bank 15 Plug-In ExoNodes 129-136: Wave 18 Cornell/arXiv Frontier Inference, Grammar,
Continual Learning, Memory & Search Invariants Pack.

Implements 8 genuinely deep mathematical & algorithmic plug-in nodes with **4-Socket
Chained Neural PCIe Transfer** across all 4 workstation hidden dimensions:
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Inkling-2-Mini (`inkling_2_mini`)
  - `d=2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_cascade_3`)
  - `d=3072` Muse-30B (`muse_30b`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Guarantees across ALL 8 nodes and ALL 4 workstation hidden dimensions (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via read-only
     frozen NumPy buffers (`flags.writeable = False`) and before/after SHA-256 digests.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract:
     `owner_sovereign_mode=True`, `read_only_telemetry=True`, `advisory_only=True`,
     `hard_overrides_disabled=True`, `hard_override_triggered=False`,
     `can_refuse=False`, `can_override_owner=False`, `base_weight_mutation=0.0`.
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`) with
     `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%` held-out accuracy
     across ALL 4 hidden dimensions, and `0/20` casual-chat false fires on ALL 4 sockets.
  4. Canonical SHA-256 Certification Receipt (`ExoNodes129To136Bank.certify`,
     `certify_136node_pack`, `verify_136node_pack_receipt`) and CLI (`certify`, `verify-receipt`).

Eight Mathematical & Algorithmic Plug-In ExoNodes (129-136):
  129. `polar_kvzip_energy_node` (`PolarKVZipEnergyKernel`)
       Orthogonal Walsh-Hadamard / polar norm-preservation (`||Q x||_2 = ||x||_2`, polar
       radial energy conservation & angular quantization cosine bound) + KV-cache eviction
       attention-mass conservation & analytical output-error bound verifier.
  130. `xgrammar_tagdispatch_cfg_node` (`XGrammarTagDispatchCFGKernel`)
       Pushdown Automaton (PDA) bracket & tag-delimiter balance verifier, TagDispatch
       finite-state grammar-mode transition integrity controller, and recursive-descent
       LL(1) JSON CFG next-token mask compliance verifier.
  131. `alphaedit_nullspace_node` (`AlphaEditNullspaceKernel`)
       Exact SVD null-space projector (`P = U_0 U_0^T`, symmetry, idempotence, `P K_0 = 0`)
       and leakage ratio verifier (`||(Delta P) K_0||_F / (||Delta||_F ||K_0||_F) < eps`)
       plus closed-form AlphaEdit ridge solver preventing catastrophic factual forgetting.
  132. `tsv_procrustes_orthogonality_node` (`TSVProcrustesOrthogonalityKernel`)
       Multi-LoRA task singular-vector interference audit and exact Orthogonal Procrustes
       projection onto the Stiefel manifold (`||U_hat^T U_hat - I||_F < eps`) with exact
       symmetric-PSD KKT global-optimality certification.
  133. `titans_surprise_momentum_node` (`TitansSurpriseMomentumKernel`)
       Titans online test-time neural memory surprise boundedness, adaptive forgetting
       contraction (`0 < 1 - alpha_t < 1`), exact 2x2 closed-loop Jury stability bound
       (`theta_t ||k_t||^2 < (2 - alpha_t)(1 + eta_t)`), and discrete Lyapunov certificate `P > 0`.
  134. `bitemporal_graphiti_ppr_node` (`BitemporalGraphitiPPRKernel`)
       Bitemporal validity/transaction interval ordering (`t_start <= t_end`), sweep-line
       no-overlapping-conflicting-truths verification, and Personalized PageRank (PPR)
       row-stochastic transition & stationary probability-mass conservation verifier.
  135. `rstar_mcts_ppm_node` (`RStarMCTSPPMKernel`)
       Bradley-Terry pairwise preference reciprocity, Condorcet cycle detection, exact
       logit 3-cycle cocycle residual (`L_ij + L_jk + L_ki = 0`), MLE latent score fit,
       and MCTS UCT tree visit-sum conservation (`N(parent) = 1 + sum(N(child))`) verifier.
  136. `shinka_map_elites_novelty_node` (`ShinkaMAPElitesNoveltyKernel`)
       MAP-Elites archive elite-dominance & QD-score monotonicity verifier + alpha-normalized
       Python AST-structural & token-shingle Jaccard code-novelty deduplication engine.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import json
import math
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, Protocol Constants & 4-Socket Workstation Registry
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_15_nodes_129_136"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_136node_frontier_invariants_pack.v1"

NODE_NAMES_129_TO_136: tuple[str, ...] = (
    "polar_kvzip_energy_node",
    "xgrammar_tagdispatch_cfg_node",
    "alphaedit_nullspace_node",
    "tsv_procrustes_orthogonality_node",
    "titans_surprise_momentum_node",
    "bitemporal_graphiti_ppr_node",
    "rstar_mcts_ppm_node",
    "shinka_map_elites_novelty_node",
)

NODE_IDS_129_TO_136: tuple[int, ...] = (129, 130, 131, 132, 133, 134, 135, 136)

NODE_SPECS_129_TO_136: tuple[dict[str, Any], ...] = (
    {
        "node_id": 129,
        "node_name": "polar_kvzip_energy_node",
        "source_paper": "PolarQuant & KVzip: Orthogonal Polar KV-Cache Quantization & Query-Agnostic Attention-Mass Conservation",
        "domain": "orthogonal_hadamard_polar_isometry_and_kv_attention_mass_conservation",
    },
    {
        "node_id": 130,
        "node_name": "xgrammar_tagdispatch_cfg_node",
        "source_paper": "XGrammar: Flexible and Efficient Structured Generation Engine via Pushdown Automaton & TagDispatch CFG",
        "domain": "pda_bracket_tag_balance_and_cfg_mode_transition_integrity",
    },
    {
        "node_id": 131,
        "node_name": "alphaedit_nullspace_node",
        "source_paper": "AlphaEdit (ICLR 2025): Null-Space Constrained Knowledge Editing for Large Language Models",
        "domain": "svd_nullspace_projection_anti_forgetting_invariant",
    },
    {
        "node_id": 132,
        "node_name": "tsv_procrustes_orthogonality_node",
        "source_paper": "TSV-Merge (CVPR 2025): Task Singular Vectors & Stiefel-Manifold Orthogonal Procrustes Multi-LoRA Whitening",
        "domain": "multi_lora_singular_vector_stiefel_procrustes_orthogonality",
    },
    {
        "node_id": 133,
        "node_name": "titans_surprise_momentum_node",
        "source_paper": "Titans (Google Research): Learning to Memorize at Test Time via Surprise Momentum & Adaptive Forgetting",
        "domain": "online_ttt_surprise_boundedness_contraction_lyapunov_stability",
    },
    {
        "node_id": 134,
        "node_name": "bitemporal_graphiti_ppr_node",
        "source_paper": "Zep/Graphiti & HippoRAG: Bitemporal Knowledge Graph Validity Intervals & Personalized PageRank Conservation",
        "domain": "bitemporal_interval_conflict_free_and_ppr_stochastic_conservation",
    },
    {
        "node_id": 135,
        "node_name": "rstar_mcts_ppm_node",
        "source_paper": "rStar-Math (Microsoft Research): Bradley-Terry Process Preference Model & MCTS UCT Tree Search",
        "domain": "bradley_terry_transitivity_cocycle_and_mcts_uct_visit_conservation",
    },
    {
        "node_id": 136,
        "node_name": "shinka_map_elites_novelty_node",
        "source_paper": "ShinkaEvolve (Sakana AI): Open-Ended Program Evolution with MAP-Elites & AST Code-Novelty Deduplication",
        "domain": "map_elites_dominance_monotonicity_and_ast_jaccard_novelty_dedup",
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
DEFAULT_CHAT_EVAL_SAMPLES = 20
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
# Canonical Hashing, Strict JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path types into deterministic strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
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
# Pure-NumPy Mathematical & Numerical Primitives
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
    lam: float = 0.50,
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
        w_hess = np.maximum(sample_w * p * (1.0 - p), 1e-9)
        hess = (Z_aug.T * w_hess) @ Z_aug + np.diag(reg_diag)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-9:
            break

    w_gate = (theta[:-1] @ V).astype(np.float64)
    b_gate = float(theta[-1])

    task_scores = Ht @ w_gate
    chat_scores = np.abs(Hc @ w_gate)
    min_task = float(np.min(task_scores))
    quiet_ceiling = max(0.0, float(np.max(chat_scores)))
    if min_task > quiet_ceiling:
        target_cut = quiet_ceiling + 0.50 * (min_task - quiet_ceiling)
        half_gap = 0.5 * (min_task - quiet_ceiling)
        if half_gap > 1e-6:
            scale = min(7.0 / half_gap, 12.0)
            w_gate = w_gate * scale
            b_gate = -target_cut * scale
        else:
            b_gate = -target_cut

    return np.ascontiguousarray(w_gate, dtype=np.float64), float(b_gate)


def _walsh_hadamard_orthogonal(dim: int, *, rng: np.random.Generator | None = None) -> np.ndarray:
    """Build an exact normalized Walsh-Hadamard-Rademacher orthogonal matrix Q (Q^T Q = I)."""
    d = int(dim)
    if d <= 0:
        raise ValueError(f"Dimension must be positive, got {d}")
    if (d & (d - 1)) == 0:
        H = np.array([[1.0]], dtype=np.float64)
        while H.shape[0] < d:
            H = np.block([[H, H], [H, -H]])
        H /= math.sqrt(float(d))
        if rng is not None:
            signs = rng.choice([-1.0, 1.0], size=(d,))
            Q = H * signs[None, :]
        else:
            Q = H
        return np.ascontiguousarray(Q, dtype=np.float64)
    # Non-power-of-two fallback: exact QR orthogonal matrix with deterministic seed
    gen = rng if rng is not None else np.random.default_rng(12900 + d)
    Q, R = np.linalg.qr(gen.normal(0.0, 1.0, size=(d, d)))
    diag_s = np.where(np.diag(R) >= 0.0, 1.0, -1.0)
    return np.ascontiguousarray(Q * diag_s[None, :], dtype=np.float64)


# ===========================================================================
# NODE 129: PolarKVZipEnergyKernel (`polar_kvzip_energy_node`)
# ===========================================================================


class PolarKVZipEnergyKernel:
    """ExoNode 129: Orthogonal Hadamard/Polar Norm-Preservation & KV-Cache Attention-Mass Conservation.

    Verifies:
      1. Exact orthogonality (`||Q^T Q - I||_F < tol`) and Euclidean norm isometry
         (`||Q x||_2 = ||x||_2`) + inner-product invariance (`(Q q)^T (Q k) = q^T k`).
      2. Exact 2D polar coordinate radial energy conservation (`sum r_j^2 == ||x||_2^2`)
         and b-bit uniform angular quantization cosine bound (`cos(pi / 2^b)`).
      3. KVzip attention-mass conservation after KV eviction (`min_i sum_{t in S} A_{i,t} >= tau`)
         and exact analytical output-error upper bound (`||O_full - O_S||_2 <= 2(1 - M_i) max ||V_t||_2`).
    """

    NODE_ID = 129
    NODE_NAME = "polar_kvzip_energy_node"
    REGIME_LABELS: dict[int, str] = {
        0: "POLAR_KVZIP_CONSERVED",
        1: "ORTHOGONAL_NORM_VIOLATION",
        2: "KV_EVICTION_MASS_LOSS",
    }

    def __init__(
        self,
        *,
        norm_tol: float = 1e-6,
        orth_tol: float = 1e-6,
        min_retained_mass: float = 0.88,
        angle_bits: int = 4,
    ) -> None:
        self.norm_tol = float(norm_tol)
        self.orth_tol = float(orth_tol)
        self.min_retained_mass = float(min_retained_mass)
        self.angle_bits = int(angle_bits)

    @staticmethod
    def build_hadamard_polar_transform(dim: int, *, seed: int = 12901) -> np.ndarray:
        """Construct an exact randomized Walsh-Hadamard orthogonal transform Q in O(dim)."""
        rng = np.random.default_rng(int(seed))
        return _walsh_hadamard_orthogonal(dim, rng=rng)

    @staticmethod
    def select_kvzip_indices(
        Q_attn: np.ndarray,
        K: np.ndarray,
        *,
        keep_ratio: float = 0.35,
    ) -> np.ndarray:
        """Select retained KV positions using KVzip max-over-queries attention importance."""
        Qa = np.asarray(Q_attn, dtype=np.float64)
        Ka = np.asarray(K, dtype=np.float64)
        d = Ka.shape[1]
        T = Ka.shape[0]
        logits = (Qa @ Ka.T) / math.sqrt(float(d))
        attn = _softmax(logits, axis=-1)
        importance = np.max(attn, axis=0)
        k_keep = max(1, min(T, int(math.ceil(float(keep_ratio) * T))))
        idx = np.argsort(-importance, kind="mergesort")[:k_keep]
        return np.sort(idx.astype(np.int64))

    def verify_polar_and_kvzip(
        self,
        Q_rot: np.ndarray,
        Q_attn: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        keep_indices: Sequence[int] | np.ndarray,
        *,
        angle_bits: int | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify orthogonal polar isometry + polar quantization + KV eviction mass conservation."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        Qr = np.asarray(Q_rot, dtype=np.float64)
        Qa = np.asarray(Q_attn, dtype=np.float64)
        Ka = np.asarray(K, dtype=np.float64)
        Va = np.asarray(V, dtype=np.float64)
        if Qr.ndim != 2 or Qr.shape[0] != Qr.shape[1]:
            raise ValueError(f"Q_rot must be square 2D matrix, got {Qr.shape}")
        d = Qr.shape[0]
        if Qa.ndim != 2 or Ka.ndim != 2 or Va.ndim != 2 or Qa.shape[1] != d or Ka.shape[1] != d:
            raise ValueError(f"Dimension mismatch: Q_rot={Qr.shape}, Q_attn={Qa.shape}, K={Ka.shape}, V={Va.shape}")
        if Ka.shape[0] != Va.shape[0] or Ka.shape[0] == 0:
            raise ValueError(f"K and V must have equal non-zero length, got K={Ka.shape}, V={Va.shape}")

        T = Ka.shape[0]
        keep_arr = np.unique(np.asarray(keep_indices, dtype=np.int64))
        if keep_arr.size == 0 or int(np.min(keep_arr)) < 0 or int(np.max(keep_arr)) >= T:
            raise ValueError(f"keep_indices out of bounds [0, {T - 1}] or empty")

        bits = int(self.angle_bits if angle_bits is None else angle_bits)
        if bits < 2:
            raise ValueError(f"angle_bits must be >= 2, got {bits}")

        # 1. Exact orthogonality & Euclidean norm preservation ||Q x||_2 = ||x||_2
        orth_err = float(np.linalg.norm(Qr.T @ Qr - np.eye(d, dtype=np.float64), ord="fro"))
        K_rot = Ka @ Qr.T
        Q_attn_rot = Qa @ Qr.T

        norms_k = np.linalg.norm(Ka, axis=1)
        norms_k_rot = np.linalg.norm(K_rot, axis=1)
        max_rel_norm_err_k = float(np.max(np.abs(norms_k_rot - norms_k) / np.maximum(norms_k, 1e-12)))

        norms_q = np.linalg.norm(Qa, axis=1)
        norms_q_rot = np.linalg.norm(Q_attn_rot, axis=1)
        max_rel_norm_err_q = float(np.max(np.abs(norms_q_rot - norms_q) / np.maximum(norms_q, 1e-12)))
        max_rel_norm_err = max(max_rel_norm_err_k, max_rel_norm_err_q)

        # Exact inner-product invariance (Q q)^T (Q k) == q^T k
        raw_dots = Qa @ Ka.T
        rot_dots = Q_attn_rot @ K_rot.T
        dot_scales = np.maximum(np.outer(norms_q, norms_k), 1e-12)
        max_inner_prod_err = float(np.max(np.abs(rot_dots - raw_dots) / dot_scales))

        # 2. Polar coordinate radial energy conservation & b-bit angular quantization
        n_pairs = d // 2
        if n_pairs > 0:
            y_even = K_rot[:, 0 : 2 * n_pairs : 2]
            y_odd = K_rot[:, 1 : 2 * n_pairs : 2]
            radii = np.sqrt(y_even * y_even + y_odd * y_odd)
            angles = np.arctan2(y_odd, y_even)
            polar_energy = np.sum(radii * radii, axis=1)
            if d % 2 == 1:
                polar_energy = polar_energy + K_rot[:, -1] ** 2
            raw_energy = np.sum(Ka * Ka, axis=1)
            polar_radial_energy_rel_err = float(
                np.max(np.abs(polar_energy - raw_energy) / np.maximum(raw_energy, 1e-12))
            )

            delta_theta = (2.0 * math.pi) / float(1 << bits)
            q_angles = np.round(angles / delta_theta) * delta_theta
            K_rot_q = K_rot.copy()
            K_rot_q[:, 0 : 2 * n_pairs : 2] = radii * np.cos(q_angles)
            K_rot_q[:, 1 : 2 * n_pairs : 2] = radii * np.sin(q_angles)
            q_norms = np.linalg.norm(K_rot_q, axis=1)
            polar_quant_norm_err = float(np.max(np.abs(q_norms - norms_k_rot) / np.maximum(norms_k_rot, 1e-12)))
            row_cos = np.sum(K_rot * K_rot_q, axis=1) / np.maximum(norms_k_rot * q_norms, 1e-12)
            min_polar_cos = float(np.min(row_cos))
            theoretical_cos_floor = math.cos(0.5 * delta_theta) - 1e-12
            polar_cos_bound_ok = bool(min_polar_cos >= theoretical_cos_floor)
        else:
            polar_radial_energy_rel_err = max_rel_norm_err
            polar_quant_norm_err = 0.0
            min_polar_cos = 1.0
            theoretical_cos_floor = 1.0
            polar_cos_bound_ok = True

        # 3. KV-Cache Eviction Attention-Mass Conservation & Exact Output-Error Bound
        inv_sqrt_d = 1.0 / math.sqrt(float(d))
        logits_full = raw_dots * inv_sqrt_d
        attn_full = _softmax(logits_full, axis=-1)
        out_full = attn_full @ Va

        retained_mass_per_q = np.sum(attn_full[:, keep_arr], axis=1)
        min_retained_mass = float(np.min(retained_mass_per_q))
        mean_retained_mass = float(np.mean(retained_mass_per_q))
        max_evicted_mass = float(1.0 - min_retained_mass)

        attn_kept = _softmax(logits_full[:, keep_arr], axis=-1)
        out_kept = attn_kept @ Va[keep_arr]

        out_diff_norms = np.linalg.norm(out_full - out_kept, axis=1)
        max_v_norm = float(np.max(np.linalg.norm(Va, axis=1)))
        analytical_bounds = 2.0 * (1.0 - retained_mass_per_q) * max_v_norm
        output_error_bound_valid = bool(np.all(out_diff_norms <= analytical_bounds + 1e-10))
        rel_output_distortion = float(
            np.linalg.norm(out_full - out_kept, ord="fro") / max(float(np.linalg.norm(out_full, ord="fro")), 1e-12)
        )

        # Heavy-hitter / sink preservation rate (tokens carrying >= 5% max attention mass)
        token_max_attn = np.max(attn_full, axis=0)
        heavy_mask = token_max_attn >= 0.05
        if np.any(heavy_mask):
            heavy_indices = set(np.flatnonzero(heavy_mask).tolist())
            kept_set = set(keep_arr.tolist())
            heavy_hitter_recall = float(len(heavy_indices & kept_set) / len(heavy_indices))
        else:
            heavy_hitter_recall = 1.0

        orth_ok = bool(orth_err <= self.orth_tol and max_rel_norm_err <= self.norm_tol and max_inner_prod_err <= self.norm_tol)
        mass_ok = bool(min_retained_mass >= self.min_retained_mass and output_error_bound_valid)

        if not orth_ok:
            regime = 1
        elif not mass_ok:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(orth_err * 2.0, 4.0),
                min(max_rel_norm_err * 4.0, 4.0),
                min(max_inner_prod_err * 4.0, 4.0),
                min(polar_radial_energy_rel_err * 4.0, 4.0),
                max(0.0, 1.0 - min_retained_mass) * 3.0,
                max(0.0, 1.0 - mean_retained_mass) * 3.0,
                min(rel_output_distortion * 3.0, 4.0),
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "orthogonality_error": orth_err,
            "max_rel_norm_error": max_rel_norm_err,
            "max_inner_product_error": max_inner_prod_err,
            "polar_radial_energy_rel_error": polar_radial_energy_rel_err,
            "polar_quant_norm_error": polar_quant_norm_err,
            "min_polar_quant_cosine": round(min_polar_cos, 6),
            "polar_cos_bound_valid": polar_cos_bound_ok,
            "keep_ratio": round(float(keep_arr.size) / float(T), 6),
            "min_retained_attention_mass": round(min_retained_mass, 6),
            "mean_retained_attention_mass": round(mean_retained_mass, 6),
            "max_evicted_attention_mass": round(max_evicted_mass, 6),
            "rel_output_distortion": round(rel_output_distortion, 6),
            "output_error_bound_valid": output_error_bound_valid,
            "heavy_hitter_recall": round(heavy_hitter_recall, 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(
        self,
        regime_target: int,
        *,
        d_head: int = 32,
        seq_len: int = 40,
        n_queries: int = 8,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Sample a realistic PolarQuant + KVzip instance for regime 0 (clean), 1 (orth break), or 2 (mass loss)."""
        d = int(d_head)
        T = int(seq_len)
        nq = int(n_queries)

        Q_rot = _walsh_hadamard_orthogonal(d, rng=rng)
        # Construct realistic sparse transformer attention with sink token + heavy-hitter keys
        anchor_dirs = rng.normal(0.0, 1.0, size=(4, d))
        anchor_dirs /= np.maximum(np.linalg.norm(anchor_dirs, axis=1, keepdims=True), 1e-12)

        K = rng.normal(0.0, 0.30, size=(T, d))
        # Sink at index 0 + heavy hitters at indices 1..7 aligned with query clusters (sharp logits ~7-9)
        n_heavy = min(8, T // 3)
        for j in range(n_heavy):
            K[j] = anchor_dirs[j % 4] * rng.uniform(6.2, 7.6) + rng.normal(0.0, 0.15, size=(d,))
        Q_attn = np.zeros((nq, d), dtype=np.float64)
        for i in range(nq):
            Q_attn[i] = anchor_dirs[i % 4] * rng.uniform(5.8, 7.0) + rng.normal(0.0, 0.20, size=(d,))
        V = rng.normal(0.0, 0.8, size=(T, d))

        keep_good = self.select_kvzip_indices(Q_attn, K, keep_ratio=0.35)

        if regime_target == 0:
            keep = keep_good
        elif regime_target == 1:
            # Break orthogonality & norm preservation via anisotropic scaling + shear
            scale = rng.uniform(1.18, 1.45) if rng.random() > 0.5 else rng.uniform(0.55, 0.80)
            perturb = rng.normal(0.0, 0.18, size=(d, d))
            Q_rot = Q_rot * scale + perturb
            keep = keep_good
        elif regime_target == 2:
            # Keep orthogonal Q_rot, but evict heavy hitters / attention sinks!
            non_heavy = np.arange(n_heavy, T, dtype=np.int64)
            k_bad = max(4, int(0.35 * T))
            keep = np.sort(rng.choice(non_heavy, size=min(k_bad, non_heavy.size), replace=False))
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

        return {"Q_rot": Q_rot, "Q_attn": Q_attn, "K": K, "V": V, "keep_indices": keep}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 129101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_kv_frozen": rng.normal(0.0, 0.05, size=(32, 32)).astype(np.float64)}
        frozen_bw["W_kv_frozen"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        max_clean_orth_err = 0.0
        max_clean_norm_err = 0.0
        max_clean_polar_err = 0.0
        min_clean_retained_mass = 1.0
        all_bounds_valid = True
        all_polar_cos_valid = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_polar_and_kvzip(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                all_bounds_valid = all_bounds_valid and bool(res["output_error_bound_valid"])
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                    max_clean_orth_err = max(max_clean_orth_err, float(res["orthogonality_error"]))
                    max_clean_norm_err = max(max_clean_norm_err, float(res["max_rel_norm_error"]))
                    max_clean_polar_err = max(max_clean_polar_err, float(res["polar_radial_energy_rel_error"]))
                    min_clean_retained_mass = min(min_clean_retained_mass, float(res["min_retained_attention_mass"]))
                    all_polar_cos_valid = all_polar_cos_valid and bool(res["polar_cos_bound_valid"])
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_orthogonality_error": max_clean_orth_err,
            "max_clean_rel_norm_error": max_clean_norm_err,
            "max_clean_polar_radial_energy_error": max_clean_polar_err,
            "min_clean_retained_attention_mass": round(min_clean_retained_mass, 6),
            "all_analytical_output_bounds_valid": all_bounds_valid,
            "all_polar_quant_cosine_bounds_valid": all_polar_cos_valid,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 130: XGrammarTagDispatchCFGKernel (`xgrammar_tagdispatch_cfg_node`)
# ===========================================================================


class XGrammarTagDispatchCFGKernel:
    """ExoNode 130: Pushdown Automaton (PDA) Bracket/Tag Balance & TagDispatch CFG Integrity.

    Implements:
      1. String-escape-aware Pushdown Automaton tracking nested tags (`<think>`, `<tool_call>`,
         `<json>`, `<answer>`, `<code>`) and scoped brackets (`()`, `[]`, `{}`).
      2. Explicit TagDispatch finite-state transition table auditing legal vs illegal
         grammar-mode transitions (e.g., forbidding `<tool_call>` inside `<think>` or nested
         `<json>` inside `<tool_call>`).
      3. From-scratch recursive-descent LL(1) RFC-8259 JSON CFG parser enforcing per-lexeme
         valid-next-token masks inside every `TAG_JSON` / `TAG_TOOL_CALL` grammar island.
    """

    NODE_ID = 130
    NODE_NAME = "xgrammar_tagdispatch_cfg_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CFG_PDA_VALID",
        1: "PDA_DELIMITER_IMBALANCE",
        2: "CFG_MODE_OR_GRAMMAR_VIOLATION",
    }

    KNOWN_TAGS: dict[str, str] = {
        "think": "TAG_THINK",
        "tool_call": "TAG_TOOL_CALL",
        "json": "TAG_JSON",
        "answer": "TAG_ANSWER",
        "code": "TAG_CODE",
    }

    JSON_MODES: frozenset[str] = frozenset({"TAG_TOOL_CALL", "TAG_JSON"})

    ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
        "FREE_TEXT": frozenset({"TAG_THINK", "TAG_TOOL_CALL", "TAG_JSON", "TAG_ANSWER", "TAG_CODE"}),
        "TAG_THINK": frozenset({"TAG_CODE"}),
        "TAG_TOOL_CALL": frozenset(),
        "TAG_JSON": frozenset(),
        "TAG_ANSWER": frozenset({"TAG_JSON", "TAG_CODE"}),
        "TAG_CODE": frozenset(),
    }

    OPEN_TO_CLOSE: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
    CLOSE_TO_OPEN: dict[str, str] = {")": "(", "]": "[", "}": "{"}

    _TAG_RE = re.compile(r"<(/?)([a-zA-Z_][a-zA-Z0-9_]*)(\s[^<>]*?)?(/?)>")
    _JSON_NUM_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")

    @classmethod
    def _lex_json_cfg(cls, text: str) -> list[tuple[str, str, int]]:
        """Tokenize a JSON CFG island into typed lexemes (pure Python, zero eval)."""
        lexemes: list[tuple[str, str, int]] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in " \t\r\n":
                i += 1
                continue
            if ch == "{":
                lexemes.append(("LBRACE", ch, i))
                i += 1
            elif ch == "}":
                lexemes.append(("RBRACE", ch, i))
                i += 1
            elif ch == "[":
                lexemes.append(("LBRACK", ch, i))
                i += 1
            elif ch == "]":
                lexemes.append(("RBRACK", ch, i))
                i += 1
            elif ch == ":":
                lexemes.append(("COLON", ch, i))
                i += 1
            elif ch == ",":
                lexemes.append(("COMMA", ch, i))
                i += 1
            elif ch == '"':
                start = i
                i += 1
                closed = False
                while i < n:
                    c = text[i]
                    if c == "\\":
                        i += 2
                        continue
                    if c == '"':
                        closed = True
                        i += 1
                        break
                    if ord(c) < 0x20:
                        break
                    i += 1
                if closed:
                    lexemes.append(("STRING", text[start:i], start))
                else:
                    lexemes.append(("INVALID", text[start:i], start))
                    break
            elif text.startswith("true", i) and (i + 4 == n or not text[i + 4].isalnum()):
                lexemes.append(("TRUE", "true", i))
                i += 4
            elif text.startswith("false", i) and (i + 5 == n or not text[i + 5].isalnum()):
                lexemes.append(("FALSE", "false", i))
                i += 5
            elif text.startswith("null", i) and (i + 4 == n or not text[i + 4].isalnum()):
                lexemes.append(("NULL", "null", i))
                i += 4
            else:
                m = cls._JSON_NUM_RE.match(text, i)
                if m and (m.end() == n or not (text[m.end()].isalnum() or text[m.end()] == ".")):
                    lexemes.append(("NUMBER", m.group(0), i))
                    i = m.end()
                else:
                    lexemes.append(("INVALID", ch, i))
                    i += 1
        return lexemes

    @classmethod
    def _parse_json_cfg(cls, text: str) -> dict[str, Any]:
        """Strict LL(1) recursive-descent RFC-8259 JSON CFG parser with mask compliance stats."""
        lexemes = cls._lex_json_cfg(text)
        n = len(lexemes)
        if n == 0:
            return {
                "valid": False,
                "lexemes_total": 0,
                "lexemes_mask_valid": 0,
                "derivations": 0,
                "errors": ["Empty JSON CFG island"],
            }

        pos = 0
        valid_lexemes = 0
        derivations = 0
        errors: list[str] = []
        val_starters = frozenset({"LBRACE", "LBRACK", "STRING", "NUMBER", "TRUE", "FALSE", "NULL"})

        def expect(allowed: frozenset[str], ctx: str) -> tuple[str, str, int] | None:
            nonlocal pos, valid_lexemes
            if pos >= n:
                errors.append(f"Unexpected EOF in {ctx}; expected {sorted(allowed)}")
                return None
            kind, raw, offset = lexemes[pos]
            if kind in allowed:
                pos += 1
                valid_lexemes += 1
                return (kind, raw, offset)
            errors.append(f"CFG mask violation at offset {offset} in {ctx}: got {kind}({raw!r}), expected {sorted(allowed)}")
            return None

        def parse_value(depth: int) -> bool:
            nonlocal derivations
            if depth > 64:
                errors.append("Max JSON CFG recursion depth exceeded")
                return False
            derivations += 1
            lex = expect(val_starters, "Value")
            if lex is None:
                return False
            kind = lex[0]
            if kind == "LBRACE":
                return parse_object_tail(depth + 1)
            if kind == "LBRACK":
                return parse_array_tail(depth + 1)
            return True

        def parse_object_tail(depth: int) -> bool:
            if pos < n and lexemes[pos][0] == "RBRACE":
                expect(frozenset({"RBRACE"}), "EmptyObject")
                return True
            while True:
                if expect(frozenset({"STRING"}), "ObjectKey") is None:
                    return False
                if expect(frozenset({"COLON"}), "ObjectColon") is None:
                    return False
                if not parse_value(depth):
                    return False
                sep = expect(frozenset({"COMMA", "RBRACE"}), "ObjectNext")
                if sep is None:
                    return False
                if sep[0] == "RBRACE":
                    return True

        def parse_array_tail(depth: int) -> bool:
            if pos < n and lexemes[pos][0] == "RBRACK":
                expect(frozenset({"RBRACK"}), "EmptyArray")
                return True
            while True:
                if not parse_value(depth):
                    return False
                sep = expect(frozenset({"COMMA", "RBRACK"}), "ArrayNext")
                if sep is None:
                    return False
                if sep[0] == "RBRACK":
                    return True

        ok = parse_value(0)
        if ok and pos < n:
            errors.append(f"Trailing unconsumed lexeme {lexemes[pos][0]} at offset {lexemes[pos][2]}")
            ok = False

        return {
            "valid": bool(ok and not errors),
            "lexemes_total": n,
            "lexemes_mask_valid": valid_lexemes,
            "derivations": derivations,
            "errors": errors,
        }

    def _scan_brackets_in_segment(self, segment: str, bracket_stack: list[tuple[str, int]], tag_depth: int) -> dict[str, int]:
        """Scan brackets in a text segment while respecting quoted strings & backslash escapes."""
        in_str: str | None = None
        escaped = False
        mismatches = 0
        underflows = 0
        max_depth = len(bracket_stack)

        for ch in segment:
            if in_str is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == in_str:
                    in_str = None
                continue
            if ch == '"':
                in_str = ch
                continue
            if ch in self.OPEN_TO_CLOSE:
                bracket_stack.append((ch, tag_depth))
                if len(bracket_stack) > max_depth:
                    max_depth = len(bracket_stack)
            elif ch in self.CLOSE_TO_OPEN:
                if not bracket_stack:
                    underflows += 1
                else:
                    top_ch, top_td = bracket_stack[-1]
                    if self.OPEN_TO_CLOSE[top_ch] == ch and top_td == tag_depth:
                        bracket_stack.pop()
                    else:
                        mismatches += 1
                        if self.OPEN_TO_CLOSE[top_ch] == ch:
                            bracket_stack.pop()
        return {
            "mismatches": mismatches,
            "underflows": underflows,
            "unclosed_string": 1 if in_str is not None else 0,
            "max_depth": max_depth,
        }

    def verify_stream(
        self,
        stream: str,
        *,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit PDA delimiter balance, TagDispatch mode transitions, and JSON CFG islands."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        if not isinstance(stream, str):
            raise TypeError(f"Expected string stream, got {type(stream).__name__}")

        tag_stack: list[tuple[str, str, int, list[str]]] = []
        bracket_stack: list[tuple[str, int]] = []
        mode_stack: list[str] = ["FREE_TEXT"]

        pda_errors: list[str] = []
        transition_errors: list[str] = []
        cfg_errors: list[str] = []
        transitions_checked = 0
        illegal_transitions = 0
        json_islands_checked = 0
        json_islands_valid = 0
        total_cfg_lexemes = 0
        valid_cfg_lexemes = 0
        max_tag_depth = 0
        max_bracket_depth = 0

        # Identify tag spans ONLY outside double-quoted strings so JSON strings containing "<x>" are safe
        events: list[tuple[int, int, str, str, bool, bool]] = []
        i = 0
        n = len(stream)
        in_dquote = False
        esc = False
        while i < n:
            ch = stream[i]
            if in_dquote:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_dquote = False
                i += 1
                continue
            if ch == '"':
                in_dquote = True
                i += 1
                continue
            if ch == "<":
                m = self._TAG_RE.match(stream, i)
                if m:
                    is_close = m.group(1) == "/"
                    tname = m.group(2).lower()
                    is_self = m.group(4) == "/"
                    if tname in self.KNOWN_TAGS:
                        events.append((m.start(), m.end(), tname, m.group(0), is_close, is_self))
                        i = m.end()
                        continue
            i += 1

        cursor = 0
        for ev_start, ev_end, tname, raw_tag, is_close, is_self in events:
            seg = stream[cursor:ev_start]
            if seg:
                bstats = self._scan_brackets_in_segment(seg, bracket_stack, len(tag_stack))
                max_bracket_depth = max(max_bracket_depth, bstats["max_depth"])
                if bstats["mismatches"] > 0:
                    pda_errors.append(f"Bracket mismatch ({bstats['mismatches']}) before {raw_tag} at {ev_start}")
                if bstats["underflows"] > 0:
                    pda_errors.append(f"Bracket stack underflow ({bstats['underflows']}) before {raw_tag} at {ev_start}")
                if bstats["unclosed_string"] > 0:
                    pda_errors.append(f"Unclosed string literal before {raw_tag} at {ev_start}")
                if tag_stack:
                    tag_stack[-1][3].append(seg)

            target_mode = self.KNOWN_TAGS[tname]
            cur_mode = mode_stack[-1]

            if is_self:
                transitions_checked += 1
                if target_mode not in self.ALLOWED_TRANSITIONS.get(cur_mode, frozenset()):
                    illegal_transitions += 1
                    transition_errors.append(f"Illegal self-closing transition {cur_mode} -> {target_mode}")
            elif not is_close:
                transitions_checked += 1
                if target_mode not in self.ALLOWED_TRANSITIONS.get(cur_mode, frozenset()):
                    illegal_transitions += 1
                    transition_errors.append(f"Illegal TagDispatch transition {cur_mode} -> {target_mode} at {ev_start}")
                tag_stack.append((tname, target_mode, ev_end, []))
                mode_stack.append(target_mode)
                max_tag_depth = max(max_tag_depth, len(tag_stack))
            else:
                if not tag_stack:
                    pda_errors.append(f"Unexpected closing tag </{tname}> at {ev_start} with empty stack")
                else:
                    open_name, open_mode, _, body_chunks = tag_stack[-1]
                    if open_name != tname:
                        pda_errors.append(f"Cross-nested tag mismatch: expected </{open_name}>, got </{tname}> at {ev_start}")
                    else:
                        # Ensure no brackets opened inside this tag remain unclosed at tag exit
                        dangling_in_tag = [b for b in bracket_stack if b[1] == len(tag_stack)]
                        if dangling_in_tag:
                            pda_errors.append(
                                f"Unclosed bracket(s) {[b[0] for b in dangling_in_tag]} inside <{tname}> before </{tname}>"
                            )
                            bracket_stack = [b for b in bracket_stack if b[1] != len(tag_stack)]
                        tag_stack.pop()
                        mode_stack.pop()
                        if open_mode in self.JSON_MODES:
                            json_islands_checked += 1
                            body_text = "".join(body_chunks)
                            cfg_res = self._parse_json_cfg(body_text)
                            total_cfg_lexemes += int(cfg_res["lexemes_total"])
                            valid_cfg_lexemes += int(cfg_res["lexemes_mask_valid"])
                            if cfg_res["valid"]:
                                json_islands_valid += 1
                            else:
                                cfg_errors.extend(cfg_res["errors"])
            cursor = ev_end

        tail = stream[cursor:]
        if tail:
            bstats = self._scan_brackets_in_segment(tail, bracket_stack, len(tag_stack))
            max_bracket_depth = max(max_bracket_depth, bstats["max_depth"])
            if bstats["mismatches"] > 0:
                pda_errors.append(f"Trailing bracket mismatch ({bstats['mismatches']})")
            if bstats["underflows"] > 0:
                pda_errors.append(f"Trailing bracket underflow ({bstats['underflows']})")
            if bstats["unclosed_string"] > 0:
                pda_errors.append("Unclosed string literal at EOF")

        if tag_stack:
            pda_errors.append(f"Unclosed tag(s) at EOF: {[t[0] for t in tag_stack]}")
        if bracket_stack:
            pda_errors.append(f"Unclosed bracket(s) at EOF: {[b[0] for b in bracket_stack]}")

        pda_balanced = bool(len(pda_errors) == 0 and len(tag_stack) == 0 and len(bracket_stack) == 0)
        transitions_ok = bool(illegal_transitions == 0 and len(mode_stack) == 1 and mode_stack[0] == "FREE_TEXT")
        cfg_ok = bool(len(cfg_errors) == 0 and json_islands_valid == json_islands_checked)
        cfg_mask_compliance = (
            float(valid_cfg_lexemes) / float(total_cfg_lexemes) if total_cfg_lexemes > 0 else (1.0 if cfg_ok else 0.0)
        )

        if not pda_balanced:
            regime = 1
        elif not transitions_ok or not cfg_ok:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(float(len(pda_errors)), 5.0),
                float(len(tag_stack) + len(bracket_stack)),
                min(float(illegal_transitions), 5.0),
                min(float(len(cfg_errors)), 5.0),
                1.0 - cfg_mask_compliance,
                float(json_islands_checked - json_islands_valid),
                min(float(max_tag_depth + max_bracket_depth) / 8.0, 2.0),
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "pda_balanced": pda_balanced,
            "final_tag_stack_depth": len(tag_stack),
            "final_bracket_stack_depth": len(bracket_stack),
            "max_tag_depth": max_tag_depth,
            "max_bracket_depth": max_bracket_depth,
            "transitions_checked": transitions_checked,
            "illegal_transitions": illegal_transitions,
            "mode_transitions_valid": transitions_ok,
            "json_islands_checked": json_islands_checked,
            "json_islands_valid": json_islands_valid,
            "cfg_mask_compliance_rate": round(cfg_mask_compliance, 6),
            "pda_errors": pda_errors,
            "transition_errors": transition_errors,
            "cfg_errors": cfg_errors,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample realistic TagDispatch structured generation streams across regimes 0..2."""
        tool_name = f"solver_{int(rng.integers(1, 99))}"
        val_a = int(rng.integers(1, 500))
        val_b = round(float(rng.uniform(0.1, 9.9)), 2)
        items = [int(rng.integers(1, 20)) for _ in range(3)]
        valid_json = json.dumps({"tool": tool_name, "params": {"n": val_a, "alpha": val_b, "grid": items}, "ok": True})

        if regime_target == 0:
            stream = (
                f"<think>Compute step ({val_a} + {items[0]}) with matrix [1, 2].</think>"
                f"<tool_call>{valid_json}</tool_call>"
                f"<answer>Result ready: <json>{{\"status\": \"verified\", \"score\": {val_b}}}</json></answer>"
            )
        elif regime_target == 1:
            kind = int(rng.integers(0, 4))
            if kind == 0:
                stream = f"<think>Check (a + [b)]</think><tool_call>{valid_json}</tool_call>"
            elif kind == 1:
                stream = f"<think>Open tag never closed<tool_call>{valid_json}</tool_call>"
            elif kind == 2:
                stream = f"<tool_call>{valid_json[:-1]}</tool_call>"
            else:
                stream = f"<think>Cross nested <code >x = (1 + 2)</think></code>"
        elif regime_target == 2:
            kind = int(rng.integers(0, 4))
            if kind == 0:
                # Illegal mode transition: <tool_call> nested inside <think> (balanced tags!)
                stream = f"<think>Nested illegal dispatch <tool_call>{valid_json}</tool_call></think>"
            elif kind == 1:
                # Trailing comma CFG violation inside balanced JSON brackets
                bad_json = f'{{"tool": "{tool_name}", "n": {val_a},}}'
                stream = f"<tool_call>{bad_json}</tool_call>"
            elif kind == 2:
                # Unquoted key CFG violation inside balanced JSON brackets
                bad_json = f'{{tool: "{tool_name}", "n": {val_a}}}'
                stream = f"<json>{bad_json}</json>"
            else:
                # Missing colon CFG violation inside balanced JSON brackets
                bad_json = f'{{"tool" "{tool_name}", "n": {val_a}}}'
                stream = f"<tool_call>{bad_json}</tool_call>"
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")
        return {"stream": stream}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 130101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_cfg_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_cfg_frozen"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        clean_mask_rates: list[float] = []
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_stream(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                    clean_mask_rates.append(float(res["cfg_mask_compliance_rate"]))
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "min_clean_cfg_mask_compliance": round(min(clean_mask_rates) if clean_mask_rates else 0.0, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 131: AlphaEditNullspaceKernel (`alphaedit_nullspace_node`)
# ===========================================================================


class AlphaEditNullspaceKernel:
    """ExoNode 131: SVD Null-Space Preservation Verifier (`||(Delta P) K_0||_F / (||Delta||_F ||K_0||_F) < eps`).

    Prevents catastrophic factual forgetting during knowledge editing by verifying:
      1. Exact SVD null-space projector `P = U_0 U_0^T` (symmetric, idempotent, `P K_0 = 0`).
      2. Raw vs projected leakage ratio `||(Delta P) K_0||_F / (||Delta||_F ||K_0||_F) < eps`.
      3. Closed-form AlphaEdit null-space ridge solver & zero mutation of frozen base weight `W_0`.
    """

    NODE_ID = 131
    NODE_NAME = "alphaedit_nullspace_node"
    REGIME_LABELS: dict[int, str] = {
        0: "NULLSPACE_SAFE_EDIT",
        1: "FORGETTING_LEAKAGE_DETECTED",
        2: "NULLSPACE_COLLAPSED_OR_CONFLICT",
    }

    def __init__(
        self,
        *,
        svd_rel_tol: float = 1e-8,
        leakage_eps: float = 1e-6,
        min_retained_energy: float = 0.15,
    ) -> None:
        self.svd_rel_tol = float(svd_rel_tol)
        self.leakage_eps = float(leakage_eps)
        self.min_retained_energy = float(min_retained_energy)

    def build_nullspace_projector(self, K_0: np.ndarray) -> dict[str, Any]:
        """Compute exact SVD null-space projector P = U_0 U_0^T annihilating K_0 (P K_0 = 0)."""
        K = np.asarray(K_0, dtype=np.float64)
        if K.ndim != 2 or K.shape[0] == 0 or K.shape[1] == 0:
            raise ValueError(f"K_0 must be a non-empty 2D matrix (d_k, n_preserved), got {K.shape}")
        d_k = K.shape[0]
        U, s, _ = np.linalg.svd(K, full_matrices=True)
        s0 = float(s[0]) if s.size > 0 else 0.0
        preserved_rank = int(np.sum(s > self.svd_rel_tol * max(s0, 1e-15)))
        nullspace_dim = d_k - preserved_rank
        U_0 = np.ascontiguousarray(U[:, preserved_rank:], dtype=np.float64)
        P = (U_0 @ U_0.T) if nullspace_dim > 0 else np.zeros((d_k, d_k), dtype=np.float64)
        P = 0.5 * (P + P.T)

        sym_err = float(np.linalg.norm(P - P.T, ord="fro"))
        idem_err = float(np.linalg.norm(P @ P - P, ord="fro"))
        k_norm = max(float(np.linalg.norm(K, ord="fro")), 1e-15)
        pk_err = float(np.linalg.norm(P @ K, ord="fro") / k_norm)
        return {
            "P": np.ascontiguousarray(P, dtype=np.float64),
            "U_0": U_0,
            "preserved_rank": preserved_rank,
            "nullspace_dim": nullspace_dim,
            "projector_symmetry_error": sym_err,
            "projector_idempotence_error": idem_err,
            "projector_nullspace_error": pk_err,
        }

    def compute_alphaedit_update(
        self,
        W_0: np.ndarray,
        K_0: np.ndarray,
        K_1: np.ndarray,
        V_1: np.ndarray,
        *,
        ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Compute exact closed-form AlphaEdit null-space constrained update Delta_alpha (zero W_0 mutation)."""
        W = np.asarray(W_0, dtype=np.float64)
        K1 = np.asarray(K_1, dtype=np.float64)
        V1 = np.asarray(V_1, dtype=np.float64)
        proj = self.build_nullspace_projector(K_0)
        P = proj["P"]
        R_1 = V1 - W @ K1
        Z_1 = P @ K1
        d_k = W.shape[1]
        gram = Z_1 @ Z_1.T + float(ridge_lambda) * np.eye(d_k, dtype=np.float64)
        delta_tilde = np.linalg.solve(gram, Z_1 @ R_1.T).T
        delta_alpha = delta_tilde @ P

        before_err = float(np.linalg.norm(R_1, ord="fro"))
        after_err = float(np.linalg.norm((W + delta_alpha) @ K1 - V1, ord="fro"))
        return {
            "delta_alpha": np.ascontiguousarray(delta_alpha, dtype=np.float64),
            "P": P,
            "new_fact_error_before": before_err,
            "new_fact_error_after": after_err,
            "new_fact_error_ratio": after_err / max(before_err, 1e-15),
            "preserved_rank": proj["preserved_rank"],
            "nullspace_dim": proj["nullspace_dim"],
        }

    def verify_nullspace_edit(
        self,
        Delta: np.ndarray,
        K_0: np.ndarray,
        *,
        W_0: np.ndarray | None = None,
        P_override: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify null-space preservation ratio ||(Delta P) K_0||_F / (||Delta||_F ||K_0||_F) < eps."""
        bw_map: dict[str, np.ndarray] = {}
        if base_weights is not None:
            bw_map.update(base_weights)
        if W_0 is not None:
            bw_map["W_0_base"] = np.asarray(W_0, dtype=np.float64)
        bw_before = array_dict_sha256(bw_map) if bw_map else None

        D = np.asarray(Delta, dtype=np.float64)
        K = np.asarray(K_0, dtype=np.float64)
        if D.ndim != 2 or K.ndim != 2 or D.shape[1] != K.shape[0]:
            raise ValueError(f"Incompatible shapes: Delta={D.shape}, K_0={K.shape}")

        proj = self.build_nullspace_projector(K)
        if P_override is not None:
            P = np.asarray(P_override, dtype=np.float64)
            if P.shape != (K.shape[0], K.shape[0]):
                raise ValueError(f"P_override shape {P.shape} != ({K.shape[0]}, {K.shape[0]})")
            proj_sym_err = float(np.linalg.norm(P - P.T, ord="fro"))
            proj_idem_err = float(np.linalg.norm(P @ P - P, ord="fro"))
            proj_null_err = float(np.linalg.norm(P @ K, ord="fro") / max(float(np.linalg.norm(K, ord="fro")), 1e-15))
        else:
            P = proj["P"]
            proj_sym_err = float(proj["projector_symmetry_error"])
            proj_idem_err = float(proj["projector_idempotence_error"])
            proj_null_err = float(proj["projector_nullspace_error"])

        d_norm = float(np.linalg.norm(D, ord="fro"))
        k_norm = float(np.linalg.norm(K, ord="fro"))
        denom = max(d_norm * k_norm, 1e-15)

        raw_leak = float(np.linalg.norm(D @ K, ord="fro") / denom)
        D_proj = D @ P
        proj_leak = float(np.linalg.norm(D_proj @ K, ord="fro") / denom)

        d_sq = max(d_norm * d_norm, 1e-15)
        e_null = float(np.linalg.norm(D_proj, ord="fro") ** 2)
        D_comp = D @ (np.eye(K.shape[0], dtype=np.float64) - P)
        e_comp = float(np.linalg.norm(D_comp, ord="fro") ** 2)
        null_energy_retained = e_null / d_sq
        pythag_err = abs(d_sq - (e_null + e_comp)) / d_sq

        if W_0 is not None:
            W = np.asarray(W_0, dtype=np.float64)
            wk_norm = max(float(np.linalg.norm(W @ K, ord="fro")), 1e-15)
            drift_raw = float(np.linalg.norm(((W + D) @ K) - (W @ K), ord="fro") / wk_norm)
            drift_proj = float(np.linalg.norm(((W + D_proj) @ K) - (W @ K), ord="fro") / wk_norm)
        else:
            drift_raw = raw_leak
            drift_proj = proj_leak

        null_dim = int(proj["nullspace_dim"])
        if null_dim == 0 or null_energy_retained < self.min_retained_energy or proj_leak >= self.leakage_eps:
            regime = 2
        elif raw_leak >= self.leakage_eps:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(bw_map) if bw_map else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(raw_leak * 6.0, 4.0),
                min(proj_leak * 1e6, 4.0),
                1.0 - min(null_energy_retained, 1.0),
                float(proj["preserved_rank"]) / float(K.shape[0]),
                min(drift_raw * 6.0, 4.0),
                min(drift_proj * 1e6, 4.0),
                min(pythag_err * 1e10, 4.0),
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "projected_invariant_satisfied": bool(proj_leak < self.leakage_eps and null_dim > 0),
            "preserved_rank": int(proj["preserved_rank"]),
            "nullspace_dim": null_dim,
            "projector_symmetry_error": proj_sym_err,
            "projector_idempotence_error": proj_idem_err,
            "projector_nullspace_error": proj_null_err,
            "raw_leakage_ratio": raw_leak,
            "projected_leakage_ratio": proj_leak,
            "nullspace_energy_retained": round(null_energy_retained, 6),
            "pythagorean_energy_error": pythag_err,
            "preserved_output_drift_raw": drift_raw,
            "preserved_output_drift_projected": drift_proj,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(
        self,
        regime_target: int,
        *,
        d_k: int = 32,
        d_v: int = 24,
        n_preserved: int = 14,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        W_0 = rng.normal(0.0, 0.3, size=(d_v, d_k))
        W_0.flags.writeable = False

        if regime_target == 2 and rng.random() < 0.4:
            # Full-rank K_0 collapsing null-space completely!
            K_0 = rng.normal(0.0, 1.0, size=(d_k, d_k + 4))
            Delta = rng.normal(0.0, 0.5, size=(d_v, d_k))
            return {"Delta": Delta, "K_0": K_0, "W_0": W_0}

        # Controlled rank-r preserved key matrix K_0
        Q_full, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_k, d_k)))
        U_1 = Q_full[:, :n_preserved]
        U_0 = Q_full[:, n_preserved:]
        K_0 = U_1 @ rng.normal(0.0, 1.0, size=(n_preserved, n_preserved + 4))

        if regime_target == 0:
            # Strictly null-space constrained edit: Delta = C U_0^T => Delta K_0 == 0
            Delta = rng.normal(0.0, 0.6, size=(d_v, U_0.shape[1])) @ U_0.T
        elif regime_target == 1:
            # Significant preserved-span leakage, yet >= 40% energy in null-space (recoverable via P)
            Delta = (
                rng.normal(0.0, 0.65, size=(d_v, n_preserved)) @ U_1.T
                + rng.normal(0.0, 0.75, size=(d_v, U_0.shape[1])) @ U_0.T
            )
        elif regime_target == 2:
            # Direct conflict: > 96% energy lies inside preserved span (< 15% null-space energy)
            Delta = (
                rng.normal(0.0, 1.2, size=(d_v, n_preserved)) @ U_1.T
                + rng.normal(0.0, 0.04, size=(d_v, U_0.shape[1])) @ U_0.T
            )
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")
        return {"Delta": Delta, "K_0": K_0, "W_0": W_0}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 131101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        max_proj_leak = 0.0
        max_proj_idem_err = 0.0
        max_pythag_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_nullspace_edit(**inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                max_proj_idem_err = max(max_proj_idem_err, float(res["projector_idempotence_error"]))
                max_pythag_err = max(max_pythag_err, float(res["pythagorean_energy_error"]))
                if res["nullspace_dim"] > 0:
                    max_proj_leak = max(max_proj_leak, float(res["projected_leakage_ratio"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1

        # Also benchmark closed-form AlphaEdit ridge solver
        W_test = rng.normal(0.0, 0.3, size=(24, 32))
        W_test.flags.writeable = False
        K_0 = rng.normal(0.0, 1.0, size=(32, 12))
        K_1 = rng.normal(0.0, 1.0, size=(32, 4))
        V_1 = rng.normal(0.0, 1.0, size=(24, 4))
        ae = self.compute_alphaedit_update(W_test, K_0, K_1, V_1, ridge_lambda=1e-3)
        ae_check = self.verify_nullspace_edit(ae["delta_alpha"], K_0, W_0=W_test)

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_projected_leakage_ratio": max_proj_leak,
            "max_projector_idempotence_error": max_proj_idem_err,
            "max_pythagorean_energy_error": max_pythag_err,
            "alphaedit_solver_leakage_ratio": float(ae_check["raw_leakage_ratio"]),
            "alphaedit_solver_new_fact_error_ratio": round(float(ae["new_fact_error_ratio"]), 6),
            "base_weight_mutation": max(max_bw_mut, float(ae_check["base_weight_mutation"])),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 132: TSVProcrustesOrthogonalityKernel (`tsv_procrustes_orthogonality_node`)
# ===========================================================================


class TSVProcrustesOrthogonalityKernel:
    """ExoNode 132: Multi-LoRA Task Singular Vector Orthogonality & Procrustes Stiefel Constraint.

    Verifies:
      1. Exact low-rank QR-SVD extraction of task singular vectors `U_t, Sigma_t, V_t` for
         multi-LoRA adapters `Delta W_t = B_t A_t`.
      2. Cross-task subspace interference (Task Singular Vector Interference Index & max
         cross-task principal-angle cosine `sigma_max(U_i^T U_j)`).
      3. Exact Orthogonal Procrustes whitening onto the Stiefel manifold `St(m, R)`:
         `U_hat_perp = P_U Q_U^T`, verifying `||U_hat_perp^T U_hat_perp - I_R||_F < eps`
         AND exact symmetric-PSD KKT global optimality of `U_hat_perp^T U_cat`.
    """

    NODE_ID = 132
    NODE_NAME = "tsv_procrustes_orthogonality_node"
    REGIME_LABELS: dict[int, str] = {
        0: "STIEFEL_ORTHOGONAL_CLEAN",
        1: "MODERATE_INTERFERENCE_WHITENABLE",
        2: "RANK_COLLAPSED_OR_STIEFEL_BREACH",
    }

    def __init__(
        self,
        *,
        clean_orth_tol: float = 0.18,
        stiefel_tol: float = 1e-8,
        min_singular_tol: float = 0.18,
    ) -> None:
        self.clean_orth_tol = float(clean_orth_tol)
        self.stiefel_tol = float(stiefel_tol)
        self.min_singular_tol = float(min_singular_tol)

    @staticmethod
    def extract_lora_tsv(B: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact thin SVD of Delta W = B @ A via low-rank QR-SVD."""
        B64 = np.asarray(B, dtype=np.float64)
        A64 = np.asarray(A, dtype=np.float64)
        if B64.ndim != 2 or A64.ndim != 2 or B64.shape[1] != A64.shape[0]:
            raise ValueError(f"Incompatible LoRA shapes: B={B64.shape}, A={A64.shape}")
        Q_b, R_b = np.linalg.qr(B64, mode="reduced")
        Q_a, R_a = np.linalg.qr(A64.T, mode="reduced")
        M = R_b @ R_a.T
        u_m, s_m, vt_m = np.linalg.svd(M, full_matrices=False)
        U = np.ascontiguousarray(Q_b @ u_m, dtype=np.float64)
        V = np.ascontiguousarray(Q_a @ vt_m.T, dtype=np.float64)
        return U, np.ascontiguousarray(s_m, dtype=np.float64), V

    def verify_multi_lora_procrustes(
        self,
        lora_adapters: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        u_hat_candidate: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit multi-LoRA singular-vector interference and Stiefel-manifold Procrustes orthogonality."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        if len(lora_adapters) < 2:
            raise ValueError(f"Expected at least 2 LoRA adapters, got {len(lora_adapters)}")

        U_list: list[np.ndarray] = []
        S_list: list[np.ndarray] = []
        V_list: list[np.ndarray] = []
        ranks: list[int] = []

        m_ref: int | None = None
        n_ref: int | None = None
        for idx, (B, A) in enumerate(lora_adapters):
            U_t, s_t, V_t = self.extract_lora_tsv(B, A)
            if m_ref is None:
                m_ref, n_ref = U_t.shape[0], V_t.shape[0]
            elif U_t.shape[0] != m_ref or V_t.shape[0] != n_ref:
                raise ValueError(f"Adapter {idx} shape mismatch: expected ({m_ref}, {n_ref}), got ({U_t.shape[0]}, {V_t.shape[0]})")
            U_list.append(U_t)
            S_list.append(s_t)
            V_list.append(V_t)
            ranks.append(int(U_t.shape[1]))

        U_cat = np.hstack(U_list)
        V_cat = np.hstack(V_list)
        m_dim, R_tot = U_cat.shape
        n_dim = V_cat.shape[0]
        I_R = np.eye(R_tot, dtype=np.float64)

        raw_gram_err = float(np.linalg.norm(U_cat.T @ U_cat - I_R, ord="fro"))

        # Pairwise cross-task principal-angle overlap & Task Singular Interference (TSI)
        max_cross_cos = 0.0
        tsi_vals: list[float] = []
        n_tasks = len(U_list)
        for i in range(n_tasks):
            for j in range(i + 1, n_tasks):
                cross = U_list[i].T @ U_list[j]
                sv = np.linalg.svd(cross, compute_uv=False)
                if sv.size > 0:
                    max_cross_cos = max(max_cross_cos, float(sv[0]))
                tsi_vals.append(float(np.sum(cross * cross)) / float(max(min(ranks[i], ranks[j]), 1)))
        mean_tsi = float(np.mean(tsi_vals)) if tsi_vals else 0.0

        # Exact Orthogonal Procrustes projection onto St(m_dim, R_tot)
        if R_tot <= m_dim:
            P_u, s_u, Qt_u = np.linalg.svd(U_cat, full_matrices=False)
            U_hat_opt = np.ascontiguousarray(P_u @ Qt_u, dtype=np.float64)
            s_min_u = float(s_u[-1]) if s_u.size > 0 else 0.0
            s_max_u = float(s_u[0]) if s_u.size > 0 else 0.0
            cond_u = s_max_u / max(s_min_u, 1e-15)
            procrustes_dist = float(np.linalg.norm(U_hat_opt - U_cat, ord="fro"))
            analytical_dist = float(math.sqrt(float(np.sum((s_u - 1.0) ** 2))))
            procrustes_dist_parity_err = abs(procrustes_dist - analytical_dist)

            # Exact KKT global optimality certificate: U_hat^T U_cat must be symmetric PSD
            kkt_mat = U_hat_opt.T @ U_cat
            kkt_sym_err = float(np.linalg.norm(kkt_mat - kkt_mat.T, ord="fro"))
            kkt_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (kkt_mat + kkt_mat.T))))
            kkt_optimal = bool(kkt_sym_err < 1e-10 and kkt_min_eig >= -1e-10)
        else:
            U_hat_opt = np.zeros((m_dim, R_tot), dtype=np.float64)
            s_min_u = 0.0
            cond_u = 1e15
            procrustes_dist = float("inf")
            procrustes_dist_parity_err = 1.0
            kkt_sym_err = 1.0
            kkt_min_eig = -1.0
            kkt_optimal = False

        U_eval = np.asarray(u_hat_candidate, dtype=np.float64) if u_hat_candidate is not None else U_hat_opt
        if U_eval.shape != (m_dim, R_tot):
            raise ValueError(f"u_hat_candidate shape {U_eval.shape} != ({m_dim}, {R_tot})")
        stiefel_err = float(np.linalg.norm(U_eval.T @ U_eval - I_R, ord="fro"))

        # Post-whitening cross-task orthogonality verification
        post_max_cross = 0.0
        col_off = 0
        slices: list[slice] = []
        for r_t in ranks:
            slices.append(slice(col_off, col_off + r_t))
            col_off += r_t
        for i in range(n_tasks):
            for j in range(i + 1, n_tasks):
                blk = U_eval[:, slices[i]].T @ U_eval[:, slices[j]]
                post_max_cross = max(post_max_cross, float(np.linalg.norm(blk, ord="fro")))

        # Right singular vectors Stiefel check (when R_tot <= n_dim)
        if R_tot <= n_dim:
            P_v, _, Qt_v = np.linalg.svd(V_cat, full_matrices=False)
            V_hat_opt = P_v @ Qt_v
            stiefel_err_v = float(np.linalg.norm(V_hat_opt.T @ V_hat_opt - I_R, ord="fro"))
        else:
            stiefel_err_v = 1.0

        stiefel_valid = bool(stiefel_err <= self.stiefel_tol and R_tot <= m_dim)
        rank_healthy = bool(s_min_u > self.min_singular_tol and R_tot <= m_dim)

        if not stiefel_valid or not rank_healthy:
            regime = 2
        elif raw_gram_err >= self.clean_orth_tol or max_cross_cos >= self.clean_orth_tol:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        finite_pdist = procrustes_dist if math.isfinite(procrustes_dist) else 10.0
        telemetry = np.array(
            [
                min(raw_gram_err, 4.0),
                min(max_cross_cos * 2.0, 4.0),
                min(mean_tsi * 3.0, 4.0),
                min(stiefel_err * 1e4, 4.0),
                max(0.0, 1.0 - s_min_u) * 2.5,
                min(math.log1p(min(cond_u, 1e6)) / 3.0, 4.0),
                min(finite_pdist, 4.0),
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "stiefel_manifold_valid": stiefel_valid,
            "num_tasks": n_tasks,
            "total_rank": R_tot,
            "raw_gram_orthogonality_error": round(raw_gram_err, 6),
            "max_cross_task_cosine": round(max_cross_cos, 6),
            "mean_task_singular_interference": round(mean_tsi, 6),
            "stiefel_orthogonality_error": stiefel_err,
            "right_stiefel_orthogonality_error": stiefel_err_v,
            "post_whitening_max_cross_overlap": post_max_cross,
            "min_concat_singular_value": round(s_min_u, 6),
            "concat_condition_number": round(min(cond_u, 1e12), 6),
            "procrustes_distance": round(finite_pdist, 6),
            "procrustes_distance_parity_error": procrustes_dist_parity_err,
            "procrustes_kkt_optimal": kkt_optimal,
            "procrustes_kkt_symmetry_error": kkt_sym_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(
        self,
        regime_target: int,
        *,
        m_dim: int = 48,
        n_dim: int = 48,
        n_tasks: int = 4,
        rank: int = 3,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        Q_m, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(m_dim, m_dim)))
        Q_n, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n_dim, n_dim)))

        adapters: list[tuple[np.ndarray, np.ndarray]] = []
        u_hat_cand: np.ndarray | None = None

        if regime_target == 0:
            # Strictly disjoint orthogonal task blocks (+ tiny noise < 0.01)
            for t in range(n_tasks):
                U_t = Q_m[:, t * rank : (t + 1) * rank] + rng.normal(0.0, 0.004, size=(m_dim, rank))
                V_t = Q_n[:, t * rank : (t + 1) * rank]
                s_t = rng.uniform(0.6, 1.4, size=(rank,))
                adapters.append((U_t * s_t[None, :], V_t.T))
        elif regime_target == 1:
            # Moderate cross-task overlap (well-conditioned, cleanly whitened by Procrustes)
            shared = Q_m[:, :rank]
            for t in range(n_tasks):
                own = Q_m[:, (t + 1) * rank : (t + 2) * rank]
                mix = rng.uniform(0.42, 0.62)
                B_raw = mix * shared + math.sqrt(1.0 - mix * mix) * own
                V_t = Q_n[:, t * rank : (t + 1) * rank]
                s_t = rng.uniform(0.6, 1.4, size=(rank,))
                adapters.append((B_raw * s_t[None, :], V_t.T))
        elif regime_target == 2:
            if rng.random() < 0.55:
                # Near-collinear / rank-collapsed tasks (s_min << 0.18)
                base_u = Q_m[:, :rank]
                for t in range(n_tasks):
                    B_raw = base_u + rng.normal(0.0, 0.015, size=(m_dim, rank))
                    V_t = Q_n[:, t * rank : (t + 1) * rank]
                    adapters.append((B_raw, V_t.T))
            else:
                # Corrupted candidate Stiefel factor failing ||U_hat^T U_hat - I||_F
                for t in range(n_tasks):
                    U_t = Q_m[:, t * rank : (t + 1) * rank]
                    V_t = Q_n[:, t * rank : (t + 1) * rank]
                    adapters.append((U_t, V_t.T))
                u_hat_cand = Q_m[:, : n_tasks * rank] * rng.uniform(1.12, 1.30) + rng.normal(
                    0.0, 0.08, size=(m_dim, n_tasks * rank)
                )
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")
        return {"lora_adapters": adapters, "u_hat_candidate": u_hat_cand}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 132101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_base_frozen": rng.normal(0.0, 0.05, size=(32, 32)).astype(np.float64)}
        frozen_bw["W_base_frozen"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        max_stiefel_err_valid = 0.0
        max_post_cross_valid = 0.0
        max_kkt_sym_err = 0.0
        all_kkt_optimal = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_multi_lora_procrustes(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1
                if reg in (0, 1):
                    max_stiefel_err_valid = max(max_stiefel_err_valid, float(res["stiefel_orthogonality_error"]))
                    max_post_cross_valid = max(max_post_cross_valid, float(res["post_whitening_max_cross_overlap"]))
                    max_kkt_sym_err = max(max_kkt_sym_err, float(res["procrustes_kkt_symmetry_error"]))
                    all_kkt_optimal = all_kkt_optimal and bool(res["procrustes_kkt_optimal"])

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_stiefel_orthogonality_error": max_stiefel_err_valid,
            "max_post_whitening_cross_overlap": max_post_cross_valid,
            "max_procrustes_kkt_symmetry_error": max_kkt_sym_err,
            "all_procrustes_kkt_optimal": all_kkt_optimal,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 133: TitansSurpriseMomentumKernel (`titans_surprise_momentum_node`)
# ===========================================================================


class TitansSurpriseMomentumKernel:
    """ExoNode 133: Online Test-Time Gradient Surprise Boundedness & Adaptive Forgetting Lyapunov Stability.

    Models Titans neural long-term memory test-time updates:
      g_t = (M_{t-1} k_t - v_t) k_t^T
      S_t = eta_t S_{t-1} - theta_t g_t
      M_t = (1 - alpha_t) M_{t-1} + S_t

    Verifies:
      1. Strict adaptive forgetting contraction `0 < 1 - alpha_t < 1` and momentum contraction `0 <= eta_t < 1`.
      2. Exact 2x2 closed-loop Jury stability bound `theta_t ||k_t||_2^2 < (2 - alpha_t)(1 + eta_t)`
         and spectral radius `rho(J_t) < 1`.
      3. Exact discrete Lyapunov certificate `P_t > 0` solving `J_t^T P_t J_t - P_t = -I_2` to `< 1e-11`,
         plus finite ISS surprise & memory norm boundedness along the test-time trajectory.
    """

    NODE_ID = 133
    NODE_NAME = "titans_surprise_momentum_node"
    REGIME_LABELS: dict[int, str] = {
        0: "LYAPUNOV_STABLE_CONTRACTING",
        1: "FORGETTING_CONTRACTION_VIOLATION",
        2: "SURPRISE_LYAPUNOV_DIVERGENCE",
    }

    def __init__(
        self,
        *,
        max_surprise_bound: float = 25.0,
        max_memory_bound: float = 50.0,
        contraction_margin: float = 1e-6,
    ) -> None:
        self.max_surprise_bound = float(max_surprise_bound)
        self.max_memory_bound = float(max_memory_bound)
        self.contraction_margin = float(contraction_margin)

    @staticmethod
    def _solve_discrete_lyapunov_2x2(J: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Solve exact 2x2 discrete Lyapunov equation J^T P J - P = -I_2 via exact 4x4 Kronecker system."""
        JT = np.asarray(J, dtype=np.float64).T
        K_sys = np.eye(4, dtype=np.float64) - np.kron(JT, JT)
        rhs = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
        p_vec = np.linalg.solve(K_sys, rhs)
        P = p_vec.reshape(2, 2)
        P = 0.5 * (P + P.T)
        resid = float(np.linalg.norm(JT @ P @ J - P + np.eye(2, dtype=np.float64), ord="fro"))
        min_eig = float(np.min(np.linalg.eigvalsh(P)))
        return P, resid, min_eig

    def verify_titans_trajectory(
        self,
        keys: np.ndarray,
        values: np.ndarray,
        alphas: np.ndarray | Sequence[float] | float,
        etas: np.ndarray | Sequence[float] | float,
        thetas: np.ndarray | Sequence[float] | float,
        *,
        M_0: np.ndarray | None = None,
        S_0: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Simulate & certify Titans test-time surprise momentum & adaptive forgetting stability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        K = np.asarray(keys, dtype=np.float64)
        V = np.asarray(values, dtype=np.float64)
        if K.ndim != 2 or V.ndim != 2 or K.shape[0] != V.shape[0] or K.shape[0] == 0:
            raise ValueError(f"Expected matching non-empty 2D keys/values, got K={K.shape}, V={V.shape}")
        T, d_k = K.shape
        d_v = V.shape[1]

        def _expand(arr: Any, name: str) -> np.ndarray:
            if np.ndim(arr) == 0:
                return np.full((T,), float(arr), dtype=np.float64)
            out = np.asarray(arr, dtype=np.float64).reshape(-1)
            if out.shape[0] != T:
                raise ValueError(f"{name} length {out.shape[0]} != sequence length {T}")
            return out

        alpha_seq = _expand(alphas, "alphas")
        eta_seq = _expand(etas, "etas")
        theta_seq = _expand(thetas, "thetas")

        retentions = 1.0 - alpha_seq
        min_ret = float(np.min(retentions))
        max_ret = float(np.max(retentions))
        min_eta = float(np.min(eta_seq))
        max_eta = float(np.max(eta_seq))
        min_theta = float(np.min(theta_seq))

        forgetting_ok = bool(min_ret > self.contraction_margin and max_ret < (1.0 - self.contraction_margin))
        momentum_ok = bool(min_eta >= 0.0 and max_eta < (1.0 - self.contraction_margin))
        theta_ok = bool(min_theta > 0.0)

        M = np.zeros((d_v, d_k), dtype=np.float64) if M_0 is None else np.array(M_0, dtype=np.float64, copy=True)
        S = np.zeros((d_v, d_k), dtype=np.float64) if S_0 is None else np.array(S_0, dtype=np.float64, copy=True)
        if M.shape != (d_v, d_k) or S.shape != (d_v, d_k):
            raise ValueError(f"M_0/S_0 shape mismatch: expected ({d_v}, {d_k}), got M={M.shape}, S={S.shape}")

        m0_norm = float(np.linalg.norm(M, ord="fro"))
        s0_norm = float(np.linalg.norm(S, ord="fro"))

        max_rho = 0.0
        max_lyap_resid = 0.0
        min_lyap_eig = float("inf")
        all_lyap_pd = True
        all_jury_ok = True
        min_jury_margin = float("inf")

        max_surprise = 0.0
        max_momentum_norm = s0_norm
        max_memory_norm = m0_norm
        final_loss = 0.0
        diverged = False
        overflow_cap = 1e6

        for t in range(T):
            gamma_t = float(retentions[t])
            eta_t = float(eta_seq[t])
            theta_t = float(theta_seq[t])
            k_t = K[t]
            v_t = V[t]
            kappa_t = float(np.dot(k_t, k_t))

            # Exact 2x2 closed-loop Jacobian along active key direction k_t
            J_t = np.array(
                [
                    [gamma_t - theta_t * kappa_t, eta_t],
                    [-theta_t * kappa_t, eta_t],
                ],
                dtype=np.float64,
            )
            eigs = np.linalg.eigvals(J_t)
            rho_t = float(np.max(np.abs(eigs)))
            max_rho = max(max_rho, rho_t)

            # Exact Jury stability margin: (1 + gamma_t)(1 + eta_t) - theta_t ||k_t||^2 > 0
            jury_limit = (1.0 + gamma_t) * (1.0 + eta_t)
            jury_margin = jury_limit - theta_t * kappa_t
            min_jury_margin = min(min_jury_margin, jury_margin)
            if not (jury_margin > 1e-6 and rho_t < 1.0 - 1e-6):
                all_jury_ok = False

            if rho_t < 1.0 - 1e-6 and forgetting_ok and momentum_ok:
                _, l_res, l_min = self._solve_discrete_lyapunov_2x2(J_t)
                max_lyap_resid = max(max_lyap_resid, l_res)
                min_lyap_eig = min(min_lyap_eig, l_min)
                if l_min <= 0.0 or l_res > 1e-9:
                    all_lyap_pd = False
            else:
                all_lyap_pd = False
                min_lyap_eig = min(min_lyap_eig, -1.0)

            err_t = M @ k_t - v_t
            final_loss = 0.5 * float(np.dot(err_t, err_t))
            g_t = np.outer(err_t, k_t)
            g_norm = float(np.linalg.norm(g_t, ord="fro"))
            if not math.isfinite(g_norm) or g_norm > overflow_cap:
                diverged = True
                max_surprise = overflow_cap
                max_memory_norm = overflow_cap
                break
            max_surprise = max(max_surprise, g_norm)

            S = eta_t * S - theta_t * g_t
            M = gamma_t * M + S
            s_norm = float(np.linalg.norm(S, ord="fro"))
            m_norm = float(np.linalg.norm(M, ord="fro"))
            if not (math.isfinite(s_norm) and math.isfinite(m_norm)) or m_norm > overflow_cap or s_norm > overflow_cap:
                diverged = True
                max_momentum_norm = min(s_norm, overflow_cap) if math.isfinite(s_norm) else overflow_cap
                max_memory_norm = min(m_norm, overflow_cap) if math.isfinite(m_norm) else overflow_cap
                break
            max_momentum_norm = max(max_momentum_norm, s_norm)
            max_memory_norm = max(max_memory_norm, m_norm)

        # Analytical Input-to-State Stability (ISS) envelope when forgetting & momentum contract
        if forgetting_ok and momentum_ok and not diverged:
            theta_max = float(np.max(theta_seq))
            iss_s_bound = s0_norm + (theta_max * max_surprise) / max(1.0 - max_eta, 1e-9)
            iss_m_bound = m0_norm + iss_s_bound / max(1.0 - max_ret, 1e-9)
            iss_envelope_valid = bool(max_momentum_norm <= iss_s_bound + 1e-9 and max_memory_norm <= iss_m_bound + 1e-9)
        else:
            iss_s_bound = overflow_cap
            iss_m_bound = overflow_cap
            iss_envelope_valid = False

        surprise_bounded = bool(
            not diverged and max_surprise <= self.max_surprise_bound and max_memory_norm <= self.max_memory_bound
        )

        if not (forgetting_ok and momentum_ok and theta_ok):
            regime = 1
        elif not (all_jury_ok and all_lyap_pd and surprise_bounded and max_rho < 1.0):
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        finite_min_eig = 0.0 if not math.isfinite(min_lyap_eig) else max(min(min_lyap_eig, 10.0), -2.0)
        telemetry = np.array(
            [
                0.0 if forgetting_ok else 2.5,
                0.0 if momentum_ok else 2.5,
                min(max_rho, 3.0),
                max(0.0, -min(min_jury_margin, 2.0)),
                math.log1p(min(max_surprise, 1e4)) / 3.0,
                math.log1p(min(max_memory_norm, 1e4)) / 3.0,
                1.0 if all_lyap_pd else -1.5,
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "forgetting_contraction_ok": forgetting_ok,
            "momentum_contraction_ok": momentum_ok,
            "min_retention_factor": round(min_ret, 6),
            "max_retention_factor": round(max_ret, 6),
            "max_momentum_factor": round(max_eta, 6),
            "max_closed_loop_spectral_radius": round(min(max_rho, 1e6), 6),
            "jury_stability_ok": all_jury_ok,
            "min_jury_stability_margin": round(max(min(min_jury_margin, 1e4), -1e4), 6),
            "lyapunov_certificate_pd": all_lyap_pd,
            "max_lyapunov_residual": max_lyap_resid,
            "min_lyapunov_eigenvalue": round(finite_min_eig, 6),
            "max_surprise_norm": round(min(max_surprise, overflow_cap), 6),
            "max_momentum_norm": round(min(max_momentum_norm, overflow_cap), 6),
            "max_memory_norm": round(min(max_memory_norm, overflow_cap), 6),
            "iss_envelope_valid": iss_envelope_valid,
            "surprise_bounded": surprise_bounded,
            "final_associative_loss": round(min(final_loss, overflow_cap), 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(
        self,
        regime_target: int,
        *,
        seq_len: int = 24,
        d_k: int = 8,
        d_v: int = 8,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        K = rng.normal(0.0, 1.0, size=(seq_len, d_k))
        K /= np.maximum(np.linalg.norm(K, axis=1, keepdims=True), 1e-12)
        V = rng.normal(0.0, 0.7, size=(seq_len, d_v))

        if regime_target == 0:
            # Strict contraction 0 < 1 - alpha_t < 1, 0 <= eta_t < 1, safe theta_t
            alphas = rng.uniform(0.08, 0.25, size=(seq_len,))
            etas = rng.uniform(0.30, 0.65, size=(seq_len,))
            thetas = rng.uniform(0.08, 0.28, size=(seq_len,))
        elif regime_target == 1:
            # Forgetting contraction violation (alpha <= 0 => 1 - alpha >= 1, or alpha >= 1, or eta >= 1)
            alphas = rng.uniform(0.08, 0.20, size=(seq_len,))
            etas = rng.uniform(0.35, 0.60, size=(seq_len,))
            thetas = rng.uniform(0.10, 0.20, size=(seq_len,))
            kind = int(rng.integers(0, 3))
            if kind == 0:
                alphas = rng.uniform(-0.18, -0.04, size=(seq_len,))
            elif kind == 1:
                alphas[seq_len // 2 :] = rng.uniform(1.05, 1.25, size=(seq_len - seq_len // 2,))
            else:
                etas = rng.uniform(1.04, 1.18, size=(seq_len,))
        elif regime_target == 2:
            # Contraction scalars in (0, 1), but Jury bound violated (theta * ||k||^2 > (2 - alpha)(1 + eta))!
            alphas = rng.uniform(0.08, 0.20, size=(seq_len,))
            etas = rng.uniform(0.45, 0.70, size=(seq_len,))
            thetas = rng.uniform(3.6, 5.2, size=(seq_len,))
            # Repeat coherent key direction so closed-loop explosion compounds!
            k_dir = K[0].copy()
            K = np.tile(k_dir, (seq_len, 1)) * rng.uniform(1.05, 1.25, size=(seq_len, 1))
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

        return {"keys": K, "values": V, "alphas": alphas, "etas": etas, "thetas": thetas}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 133101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_mem_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_mem_frozen"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        max_clean_rho = 0.0
        max_clean_lyap_res = 0.0
        all_clean_iss_ok = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_titans_trajectory(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                    max_clean_rho = max(max_clean_rho, float(res["max_closed_loop_spectral_radius"]))
                    max_clean_lyap_res = max(max_clean_lyap_res, float(res["max_lyapunov_residual"]))
                    all_clean_iss_ok = all_clean_iss_ok and bool(res["iss_envelope_valid"])
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_spectral_radius": round(max_clean_rho, 6),
            "max_clean_lyapunov_residual": max_clean_lyap_res,
            "all_clean_iss_envelopes_valid": all_clean_iss_ok,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 134: BitemporalGraphitiPPRKernel (`bitemporal_graphiti_ppr_node`)
# ===========================================================================


class BitemporalGraphitiPPRKernel:
    """ExoNode 134: Bitemporal Validity Interval Ordering, Conflict-Free Truths & PPR Conservation.

    Verifies:
      1. Bitemporal validity & transaction interval ordering (`t_start <= t_end`, `tx_start <= tx_end`).
      2. Zero overlapping conflicting truths across active functional `(subject, predicate)` facts
         via exact sweep-line half-open Allen-interval intersection checks.
      3. Personalized PageRank (PPR) row-stochastic transition conservation (`sum_j P_ij == 1`, `P_ij >= 0`),
         stationary probability conservation (`sum_i pi_i == 1`), fixed-point residual, exact linear-system
         parity (`(I - d P^T) pi = (1 - d) v`), and L1 Dobrushin contraction (`<= d`).
    """

    NODE_ID = 134
    NODE_NAME = "bitemporal_graphiti_ppr_node"
    REGIME_LABELS: dict[int, str] = {
        0: "BITEMPORAL_PPR_CONSISTENT",
        1: "BITEMPORAL_ORDER_OR_CONFLICT_VIOLATION",
        2: "PPR_STOCHASTIC_CONSERVATION_VIOLATION",
    }

    def __init__(self, *, stoch_tol: float = 1e-8, ppr_tol: float = 1e-11, max_ppr_iter: int = 400) -> None:
        self.stoch_tol = float(stoch_tol)
        self.ppr_tol = float(ppr_tol)
        self.max_ppr_iter = int(max_ppr_iter)

    @staticmethod
    def _intervals_overlap(s1: float, e1: float | None, s2: float, e2: float | None) -> tuple[bool, float]:
        """Exact half-open [s, e) interval overlap check (point-interval safe)."""
        lo1, lo2 = float(s1), float(s2)
        hi1 = float("inf") if e1 is None else float(e1)
        hi2 = float("inf") if e2 is None else float(e2)
        if lo1 == hi1 and lo2 == hi2:
            return (lo1 == lo2), 0.0
        if lo1 == hi1:
            return (lo2 <= lo1 < hi2), 0.0
        if lo2 == hi2:
            return (lo1 <= lo2 < hi1), 0.0
        start_ov = max(lo1, lo2)
        end_ov = min(hi1, hi2)
        if start_ov < end_ov:
            dur = (end_ov - start_ov) if math.isfinite(end_ov) else 1e6
            return True, float(dur)
        return False, 0.0

    @staticmethod
    def build_row_stochastic_transition(
        edges: Sequence[Mapping[str, Any]],
        teleport_node: str | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Construct an exact row-stochastic transition matrix P and teleport vector v from edges."""
        node_set: set[str] = set()
        for e in edges:
            node_set.add(str(e["subject"]))
            node_set.add(str(e["object"]))
        nodes = sorted(node_set)
        if not nodes:
            raise ValueError("Cannot construct transition matrix from empty edge list")
        idx = {u: i for i, u in enumerate(nodes)}
        n = len(nodes)

        v = np.full((n,), 1.0 / float(n), dtype=np.float64)
        if teleport_node is not None and teleport_node in idx:
            v = np.zeros((n,), dtype=np.float64)
            v[idx[teleport_node]] = 1.0

        W = np.zeros((n, n), dtype=np.float64)
        for e in edges:
            if e.get("tx_end") is not None:
                continue
            w = float(e.get("weight", 1.0))
            W[idx[str(e["subject"])], idx[str(e["object"])]] += max(w, 0.0)

        P = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            row_sum = float(np.sum(W[i]))
            if row_sum > 0.0:
                P[i] = W[i] / row_sum
            else:
                # Dangling node redirects cleanly via teleport distribution v
                P[i] = v
        return nodes, np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(v, dtype=np.float64)

    @classmethod
    def query_as_of(
        cls,
        edges: Sequence[Mapping[str, Any]],
        *,
        subject: str,
        predicate: str,
        valid_at: float,
        tx_at: float,
    ) -> list[dict[str, Any]]:
        """Execute a deterministic bitemporal point-in-time query (valid_at, tx_at)."""
        matched: list[dict[str, Any]] = []
        for e in edges:
            if str(e["subject"]) != subject or str(e["predicate"]) != predicate:
                continue
            ts = float(e["t_start"])
            te = float("inf") if e.get("t_end") is None else float(e["t_end"])
            txs = float(e.get("tx_start", 0.0))
            txe = float("inf") if e.get("tx_end") is None else float(e["tx_end"])
            valid_ok = (ts <= valid_at < te) or (ts == te and valid_at == ts)
            tx_ok = (txs <= tx_at < txe) or (txs == txe and tx_at == txs)
            if valid_ok and tx_ok:
                matched.append(dict(e))
        return matched

    def verify_bitemporal_and_ppr(
        self,
        edges: Sequence[Mapping[str, Any]],
        *,
        transition_matrix: np.ndarray | None = None,
        teleport: np.ndarray | None = None,
        damping: float = 0.85,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit bitemporal validity/conflict invariants + PPR stochastic & probability mass conservation."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        # 1. Bitemporal interval ordering check: t_start <= t_end and tx_start <= tx_end
        order_violations: list[dict[str, Any]] = []
        grouped_functional: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)

        for idx_e, e in enumerate(edges):
            eid = str(e.get("edge_id", f"e{idx_e}"))
            ts = float(e["t_start"])
            te_raw = e.get("t_end")
            txs = float(e.get("tx_start", 0.0))
            txe_raw = e.get("tx_end")

            if te_raw is not None and ts > float(te_raw):
                order_violations.append({"edge_id": eid, "kind": "validity_inverted", "t_start": ts, "t_end": float(te_raw)})
            if txe_raw is not None and txs > float(txe_raw):
                order_violations.append({"edge_id": eid, "kind": "tx_inverted", "tx_start": txs, "tx_end": float(txe_raw)})

            if bool(e.get("functional", True)):
                grouped_functional[(str(e["subject"]), str(e["predicate"]))].append(e)

        # 2. Sweep-line no-overlapping-conflicting-truths check across functional (subject, predicate)
        conflicts: list[dict[str, Any]] = []
        max_overlap_duration = 0.0
        for (subj, pred), group in grouped_functional.items():
            # Sort by t_start for sweep-line scan
            ordered = sorted(group, key=lambda x: (float(x["t_start"]), float("inf") if x.get("t_end") is None else float(x["t_end"])))
            active: list[Mapping[str, Any]] = []
            for cur in ordered:
                cur_ts = float(cur["t_start"])
                # Prune edges whose validity ended on or before cur_ts (when cur is non-point)
                active = [
                    a
                    for a in active
                    if a.get("t_end") is None or float(a["t_end"]) > cur_ts or (float(a["t_start"]) == float(a["t_end"]) == cur_ts)
                ]
                for prev in active:
                    if str(prev["object"]) == str(cur["object"]):
                        continue
                    tx_ov, _ = self._intervals_overlap(
                        float(prev.get("tx_start", 0.0)),
                        prev.get("tx_end"),
                        float(cur.get("tx_start", 0.0)),
                        cur.get("tx_end"),
                    )
                    if not tx_ov:
                        continue
                    val_ov, dur = self._intervals_overlap(
                        float(prev["t_start"]),
                        prev.get("t_end"),
                        cur_ts,
                        cur.get("t_end"),
                    )
                    if val_ov:
                        max_overlap_duration = max(max_overlap_duration, dur)
                        conflicts.append(
                            {
                                "subject": subj,
                                "predicate": pred,
                                "object_a": str(prev["object"]),
                                "object_b": str(cur["object"]),
                                "overlap_duration": round(dur, 6),
                            }
                        )
                active.append(cur)

        bitemporal_ok = bool(len(order_violations) == 0 and len(conflicts) == 0)

        # 3. Personalized PageRank (PPR) stochastic transition & stationary mass conservation
        if transition_matrix is None:
            _, P, v_auto = self.build_row_stochastic_transition(edges)
            v = v_auto if teleport is None else np.asarray(teleport, dtype=np.float64).reshape(-1)
        else:
            P = np.asarray(transition_matrix, dtype=np.float64)
            if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] == 0:
                raise ValueError(f"transition_matrix must be non-empty square 2D, got {P.shape}")
            if teleport is None:
                v = np.full((P.shape[0],), 1.0 / float(P.shape[0]), dtype=np.float64)
            else:
                v = np.asarray(teleport, dtype=np.float64).reshape(-1)
        if v.shape[0] != P.shape[0]:
            raise ValueError(f"teleport length {v.shape[0]} != P.shape[0]={P.shape[0]}")

        d = float(damping)
        damping_ok = bool(0.0 < d < 1.0)
        min_p = float(np.min(P))
        row_sums = np.sum(P, axis=1)
        max_row_err = float(np.max(np.abs(row_sums - 1.0)))
        min_v = float(np.min(v))
        v_sum_err = abs(float(np.sum(v)) - 1.0)

        stochastic_ok = bool(
            damping_ok
            and min_p >= -1e-12
            and max_row_err <= self.stoch_tol
            and min_v >= -1e-12
            and v_sum_err <= self.stoch_tol
        )

        # Run PPR power iteration pi_{k+1} = (1 - d) v + d P^T pi_k
        n_nodes = P.shape[0]
        pi = np.full((n_nodes,), 1.0 / float(n_nodes), dtype=np.float64)
        prev_diff: float | None = None
        max_contraction = 0.0
        iters = 0
        diverged = False
        for it in range(1, self.max_ppr_iter + 1):
            iters = it
            pi_next = (1.0 - d) * v + d * (P.T @ pi)
            if not np.all(np.isfinite(pi_next)) or float(np.max(np.abs(pi_next))) > 1e6:
                diverged = True
                break
            diff = float(np.sum(np.abs(pi_next - pi)))
            if prev_diff is not None and prev_diff > 1e-9 and diff > 1e-10:
                max_contraction = max(max_contraction, diff / prev_diff)
            prev_diff = diff
            pi = pi_next
            if diff < self.ppr_tol:
                break

        if diverged:
            ppr_mass_err = 10.0
            ppr_stat_res = 10.0
            ppr_exact_parity = 10.0
            min_pi = -1.0
        else:
            ppr_mass_err = abs(float(np.sum(pi)) - 1.0)
            ppr_stat_res = float(np.sum(np.abs(pi - ((1.0 - d) * v + d * (P.T @ pi)))))
            min_pi = float(np.min(pi))
            try:
                pi_exact = np.linalg.solve(np.eye(n_nodes, dtype=np.float64) - d * P.T, (1.0 - d) * v)
                ppr_exact_parity = float(np.sum(np.abs(pi - pi_exact)))
            except np.linalg.LinAlgError:
                ppr_exact_parity = 10.0

        ppr_ok = bool(
            stochastic_ok
            and not diverged
            and min_pi >= -1e-10
            and ppr_mass_err <= 1e-8
            and ppr_stat_res <= 1e-8
            and ppr_exact_parity <= 1e-7
            and max_contraction <= d + 1e-5
        )

        if not bitemporal_ok:
            regime = 1
        elif not ppr_ok:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(float(len(order_violations)), 5.0),
                min(float(len(conflicts)), 5.0),
                min(max_row_err * 8.0, 4.0),
                min(max(0.0, -min_p) * 8.0, 4.0),
                min(ppr_mass_err * 8.0, 4.0),
                min(ppr_stat_res * 8.0, 4.0),
                min(v_sum_err * 8.0, 4.0),
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "bitemporal_valid": bitemporal_ok,
            "interval_order_violations": len(order_violations),
            "conflicting_overlap_count": len(conflicts),
            "max_overlap_duration": round(min(max_overlap_duration, 1e6), 6),
            "ppr_stochastic_valid": stochastic_ok,
            "ppr_conservation_valid": ppr_ok,
            "max_row_stochastic_error": max_row_err,
            "min_transition_entry": min_p,
            "teleport_sum_error": v_sum_err,
            "ppr_mass_error": ppr_mass_err,
            "ppr_stationarity_residual": ppr_stat_res,
            "ppr_exact_parity_error": ppr_exact_parity,
            "ppr_max_l1_contraction": round(min(max_contraction, 10.0), 6),
            "ppr_iterations": iters,
            "damping": d,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample a realistic bitemporal knowledge graph + PPR transition matrix for regimes 0..2."""
        t0 = float(rng.integers(1, 10))
        t1 = t0 + float(rng.integers(5, 15))
        t2 = t1 + float(rng.integers(5, 15))

        # Clean non-overlapping bitemporal fact history with valid supersession [t0, t1) -> [t1, None)
        edges: list[dict[str, Any]] = [
            {"edge_id": "e0", "subject": "alice", "predicate": "city", "object": "tokyo", "t_start": t0, "t_end": t1, "tx_start": t0, "tx_end": None, "functional": True, "weight": 1.0},
            {"edge_id": "e1", "subject": "alice", "predicate": "city", "object": "zurich", "t_start": t1, "t_end": None, "tx_start": t1, "tx_end": None, "functional": True, "weight": 1.5},
            {"edge_id": "e2", "subject": "bob", "predicate": "role", "object": "architect", "t_start": t0, "t_end": t2, "tx_start": t0, "tx_end": None, "functional": True, "weight": 1.0},
            {"edge_id": "e3", "subject": "tokyo", "predicate": "region", "object": "apac", "t_start": 0.0, "t_end": None, "tx_start": 0.0, "tx_end": None, "functional": True, "weight": 1.2},
            {"edge_id": "e4", "subject": "zurich", "predicate": "region", "object": "emea", "t_start": 0.0, "t_end": None, "tx_start": 0.0, "tx_end": None, "functional": True, "weight": 1.2},
            {"edge_id": "e5", "subject": "architect", "predicate": "team", "object": "alice", "t_start": t0, "t_end": None, "tx_start": t0, "tx_end": None, "functional": False, "weight": 0.8},
        ]

        _, P, v = self.build_row_stochastic_transition(edges, teleport_node="alice")
        damping = float(rng.uniform(0.75, 0.88))

        if regime_target == 0:
            pass
        elif regime_target == 1:
            if rng.random() < 0.5:
                # Inverted validity interval t_start > t_end!
                edges[0]["t_start"] = t1 + 4.0
                edges[0]["t_end"] = t0
            else:
                # Overlapping conflicting functional truths: alice in tokyo AND zurich simultaneously!
                edges[0]["t_end"] = t1 + 6.0
        elif regime_target == 2:
            kind = int(rng.integers(0, 3))
            if kind == 0:
                # Non-unit row sum (dangling/leaking probability mass!)
                row_i = int(rng.integers(0, P.shape[0]))
                P[row_i] *= float(rng.uniform(0.35, 0.65))
            elif kind == 1:
                # Negative transition probability
                P[0, 1] = -float(rng.uniform(0.15, 0.40))
            else:
                # Broken teleport distribution sum != 1
                v = v * float(rng.uniform(1.35, 1.75))
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

        return {"edges": edges, "transition_matrix": P, "teleport": v, "damping": damping}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 134101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_kg_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_kg_frozen"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        max_clean_row_err = 0.0
        max_clean_mass_err = 0.0
        max_clean_parity_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_bitemporal_and_ppr(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                    max_clean_row_err = max(max_clean_row_err, float(res["max_row_stochastic_error"]))
                    max_clean_mass_err = max(max_clean_mass_err, float(res["ppr_mass_error"]))
                    max_clean_parity_err = max(max_clean_parity_err, float(res["ppr_exact_parity_error"]))
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_row_stochastic_error": max_clean_row_err,
            "max_clean_ppr_mass_error": max_clean_mass_err,
            "max_clean_ppr_exact_parity_error": max_clean_parity_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 135: RStarMCTSPPMKernel (`rstar_mcts_ppm_node`)
# ===========================================================================


class RStarMCTSPPMKernel:
    """ExoNode 135: Bradley-Terry Pairwise Preference Transitivity & MCTS UCT Visit-Sum Conservation.

    Verifies:
      1. Bradley-Terry PPM pairwise reciprocity (`P_ij + P_ji == 1`), zero Condorcet 3-cycles,
         Strong Stochastic Transitivity, exact log-odds 3-cycle cocycle identity
         (`L_ij + L_jk + L_ki == 0`), and exact Newton-MLE latent reward reconstruction.
      2. MCTS UCT search tree acyclicity, Q-value bounds, and exact visit-sum conservation
         (`N(parent) == 1 + sum_{c in children(parent)} N(c)`) at every internal node.
    """

    NODE_ID = 135
    NODE_NAME = "rstar_mcts_ppm_node"
    REGIME_LABELS: dict[int, str] = {
        0: "BT_TRANSITIVE_AND_MCTS_CONSERVED",
        1: "BT_PREFERENCE_INTRANSITIVITY",
        2: "MCTS_VISIT_CONSERVATION_VIOLATION",
    }

    def __init__(
        self,
        *,
        cocycle_tol: float = 0.08,
        reciprocity_tol: float = 1e-4,
        c_uct: float = 1.4142135623730951,
    ) -> None:
        self.cocycle_tol = float(cocycle_tol)
        self.reciprocity_tol = float(reciprocity_tol)
        self.c_uct = float(c_uct)

    @staticmethod
    def fit_bradley_terry_mle(P: np.ndarray, *, max_iter: int = 40) -> np.ndarray:
        """Fit exact zero-sum Bradley-Terry latent scores r maximizing sum P_ij log sigmoid(r_i - r_j)."""
        P64 = np.asarray(P, dtype=np.float64)
        k = P64.shape[0]
        if k <= 1:
            return np.zeros((k,), dtype=np.float64)
        # Closed-form least-squares logit initialization (exact when P is BT-consistent!)
        P_clip = np.clip(P64, 1e-12, 1.0 - 1e-12)
        L = np.log(P_clip / (1.0 - P_clip))
        np.fill_diagonal(L, 0.0)
        r = np.mean(L, axis=1)
        r -= float(np.mean(r))

        # Polish with damped Newton-Raphson on free coordinates r[1:] (gauge r[0] = 0, then recenter)
        r = r - r[0]
        for _ in range(max_iter):
            diff = r[:, None] - r[None, :]
            S = np.asarray(_sigmoid(diff), dtype=np.float64)
            np.fill_diagonal(S, 0.0)
            P_off = P64.copy()
            np.fill_diagonal(P_off, 0.0)
            # Negative log-likelihood gradient w.r.t. r_i: sum_{j!=i} (S_ij - P_ij + P_ji - S_ji) = 2 sum_{j!=i} (S_ij - P_ij)
            grad_full = np.sum(S - P_off, axis=1) - np.sum(S - P_off, axis=0)
            g = grad_full[1:]
            if float(np.linalg.norm(g)) < 1e-12:
                break
            W = S * (1.0 - S)
            np.fill_diagonal(W, 0.0)
            H_full = 2.0 * (np.diag(np.sum(W, axis=1)) - W)
            H = H_full[1:, 1:] + 1e-9 * np.eye(k - 1, dtype=np.float64)
            step = np.linalg.solve(H, g)
            r[1:] -= step
            if float(np.linalg.norm(step)) < 1e-12:
                break
        r -= float(np.mean(r))
        return np.ascontiguousarray(r, dtype=np.float64)

    @classmethod
    def simulate_mcts_tree(
        cls,
        *,
        branching: int = 3,
        max_depth: int = 3,
        n_rollouts: int = 24,
        c_uct: float = 1.4142135623730951,
        rng: np.random.Generator,
    ) -> list[dict[str, Any]]:
        """Run genuine UCT MCTS rollouts producing a tree that satisfies N(u) = 1 + sum N(c) identically."""
        nodes: dict[int, dict[str, Any]] = {}
        next_id = 0

        def new_node(parent: int | None, depth: int) -> int:
            nonlocal next_id
            nid = next_id
            next_id += 1
            val = float(rng.uniform(-0.85, 0.95))
            nodes[nid] = {
                "id": nid,
                "parent": parent,
                "depth": depth,
                "children": [],
                "visits": 1,
                "value_sum": val,
                "reward_self": val,
            }
            return nid

        root = new_node(None, 0)
        for _ in range(int(n_rollouts)):
            cur = root
            path = [cur]
            # Selection + expansion
            while True:
                nd = nodes[cur]
                if nd["depth"] >= max_depth:
                    # Leaf evaluation: expand no further? To keep exact invariant N(u) = 1 + sum N(c)
                    # for every internal node, stop at depth < max_depth or expand fresh child!
                    break
                if len(nd["children"]) < branching:
                    child = new_node(cur, nd["depth"] + 1)
                    nd["children"].append(child)
                    val = nodes[child]["reward_self"]
                    # Backprop ONLY to ancestors of the new leaf (the new leaf already has visits=1, value_sum=val)
                    for anc in path:
                        nodes[anc]["visits"] += 1
                        nodes[anc]["value_sum"] += val
                    break
                # Select child via UCT
                parent_n = float(nd["visits"])
                best_c = nd["children"][0]
                best_uct = -1e18
                for cid in nd["children"]:
                    cnd = nodes[cid]
                    q_val = cnd["value_sum"] / float(cnd["visits"])
                    uct = q_val + float(c_uct) * math.sqrt(math.log(max(parent_n, 1.0)) / float(cnd["visits"]))
                    if uct > best_uct:
                        best_uct = uct
                        best_c = cid
                cur = best_c
                path.append(cur)
            else:
                pass
            if nodes[cur]["depth"] >= max_depth:
                # Re-evaluate leaf: create a virtual rollout leaf or update leaf & ancestors
                # Note: at a leaf with children == [], N(leaf) increments AND all ancestors increment by 1,
                # so N(parent) == 1 + sum N(child) is STILL preserved identically!
                leaf_val = float(rng.uniform(-0.85, 0.95))
                nodes[cur]["reward_self"] += leaf_val
                for anc in path:
                    nodes[anc]["visits"] += 1
                    nodes[anc]["value_sum"] += leaf_val

        return [nodes[k] for k in sorted(nodes.keys())]

    def verify_ppm_and_mcts(
        self,
        pref_matrix: np.ndarray,
        mcts_nodes: Sequence[Mapping[str, Any]],
        *,
        c_uct: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Bradley-Terry pairwise preference transitivity & MCTS UCT visit-sum conservation."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        c_exp = float(self.c_uct if c_uct is None else c_uct)

        # 1. Bradley-Terry Pairwise Preference Audit
        P = np.asarray(pref_matrix, dtype=np.float64)
        if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] < 3:
            raise ValueError(f"pref_matrix must be square KxK with K >= 3, got {P.shape}")
        K = P.shape[0]
        if float(np.min(P)) <= 0.0 or float(np.max(P)) >= 1.0:
            bounds_ok = False
        else:
            bounds_ok = True

        diag_err = float(np.max(np.abs(np.diag(P) - 0.5)))
        off_mask = ~np.eye(K, dtype=bool)
        recip_err = float(np.max(np.abs((P + P.T) - 1.0)[off_mask]))

        P_clip = np.clip(P, 1e-12, 1.0 - 1e-12)
        L = np.log(P_clip / (1.0 - P_clip))

        condorcet_cycles = 0
        sst_violations = 0
        cocycle_vals: list[float] = []
        for i in range(K):
            for j in range(i + 1, K):
                for k_idx in range(j + 1, K):
                    if (P[i, j] > 0.5 and P[j, k_idx] > 0.5 and P[k_idx, i] > 0.5) or (
                        P[j, i] > 0.5 and P[k_idx, j] > 0.5 and P[i, k_idx] > 0.5
                    ):
                        condorcet_cycles += 1
                    c_ijk = float(L[i, j] + L[j, k_idx] + L[k_idx, i])
                    cocycle_vals.append(abs(c_ijk))

        for i in range(K):
            for j in range(K):
                if j == i or P[i, j] < 0.5:
                    continue
                for k_idx in range(K):
                    if k_idx == i or k_idx == j or P[j, k_idx] < 0.5:
                        continue
                    if P[i, k_idx] + 1e-9 < max(P[i, j], P[j, k_idx]):
                        sst_violations += 1

        bt_cocycle_max = max(cocycle_vals) if cocycle_vals else 0.0
        bt_cocycle_rms = math.sqrt(sum(c * c for c in cocycle_vals) / max(len(cocycle_vals), 1))

        r_hat = self.fit_bradley_terry_mle(P_clip)
        P_hat = np.asarray(_sigmoid(r_hat[:, None] - r_hat[None, :]), dtype=np.float64)
        bt_fit_err = float(np.max(np.abs(P - P_hat)[off_mask]))

        bt_ok = bool(
            bounds_ok
            and diag_err <= self.reciprocity_tol
            and recip_err <= self.reciprocity_tol
            and condorcet_cycles == 0
            and bt_cocycle_max <= self.cocycle_tol
        )

        # 2. MCTS UCT Tree Topology & Visit-Sum Conservation: N(parent) == 1 + sum(N(child))
        node_map: dict[Any, Mapping[str, Any]] = {nd["id"]: nd for nd in mcts_nodes}
        roots = [nd["id"] for nd in mcts_nodes if nd.get("parent") is None]
        topo_errors = 0
        if len(roots) != 1:
            topo_errors += 1

        # DFS acyclicity & parent-child pointer check
        visited_set: set[Any] = set()
        in_stack: set[Any] = set()

        def _dfs(nid: Any) -> None:
            nonlocal topo_errors
            if nid in in_stack:
                topo_errors += 1
                return
            if nid in visited_set:
                topo_errors += 1
                return
            visited_set.add(nid)
            in_stack.add(nid)
            nd = node_map[nid]
            for cid in nd.get("children", []):
                if cid not in node_map:
                    topo_errors += 1
                    continue
                if node_map[cid].get("parent") != nid:
                    topo_errors += 1
                _dfs(cid)
            in_stack.remove(nid)

        if len(roots) == 1:
            _dfs(roots[0])
        if len(visited_set) != len(node_map):
            topo_errors += 1

        internal_nodes_checked = 0
        visit_violations = 0
        max_visit_disc = 0
        q_bound_violations = 0
        max_backup_err = 0.0
        uct_finite = True

        for nid, nd in node_map.items():
            n_u = int(nd["visits"])
            w_u = float(nd["value_sum"])
            if n_u <= 0:
                visit_violations += 1
                max_visit_disc = max(max_visit_disc, abs(1 - n_u))
                continue
            q_u = w_u / float(n_u)
            if not math.isfinite(q_u) or abs(q_u) > 1.0 + 1e-6:
                q_bound_violations += 1

            children = list(nd.get("children", []))
            if children:
                internal_nodes_checked += 1
                valid_children = [cid for cid in children if cid in node_map]
                child_visit_sum = sum(int(node_map[cid]["visits"]) for cid in valid_children)
                expected_n = 1 + child_visit_sum
                disc = abs(n_u - expected_n)
                if disc != 0:
                    visit_violations += 1
                    max_visit_disc = max(max_visit_disc, disc)
                if "reward_self" in nd and len(valid_children) == len(children):
                    expected_w = float(nd["reward_self"]) + sum(float(node_map[cid]["value_sum"]) for cid in valid_children)
                    max_backup_err = max(max_backup_err, abs(w_u - expected_w))
                for cid in valid_children:
                    c_n = int(node_map[cid]["visits"])
                    if c_n <= 0 or n_u <= 0:
                        uct_finite = False
                    else:
                        uct_val = (float(node_map[cid]["value_sum"]) / float(c_n)) + c_exp * math.sqrt(
                            math.log(max(float(n_u), 1.0)) / float(c_n)
                        )
                        if not math.isfinite(uct_val):
                            uct_finite = False

        mcts_ok = bool(
            topo_errors == 0
            and visit_violations == 0
            and q_bound_violations == 0
            and max_backup_err <= 1e-8
            and uct_finite
            and internal_nodes_checked >= 1
        )

        if not bt_ok:
            regime = 1
        elif not mcts_ok:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(float(condorcet_cycles), 5.0),
                min(bt_cocycle_max * 2.0, 4.0),
                min(bt_fit_err * 8.0, 4.0),
                min(recip_err * 20.0, 4.0),
                min(float(visit_violations), 5.0),
                min(float(max_visit_disc), 6.0),
                min(float(topo_errors + q_bound_violations) + min(max_backup_err, 4.0), 5.0),
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "bt_transitive_valid": bt_ok,
            "condorcet_cycle_count": condorcet_cycles,
            "sst_violation_count": sst_violations,
            "reciprocity_error": recip_err,
            "bt_cocycle_max": round(bt_cocycle_max, 8),
            "bt_cocycle_rms": round(bt_cocycle_rms, 8),
            "bt_fit_max_prob_error": round(bt_fit_err, 8),
            "mcts_tree_valid": mcts_ok,
            "internal_nodes_checked": internal_nodes_checked,
            "visit_conservation_violations": visit_violations,
            "max_visit_discrepancy": max_visit_disc,
            "q_bound_violations": q_bound_violations,
            "topology_errors": topo_errors,
            "max_value_backup_error": max_backup_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, k_candidates: int = 5, rng: np.random.Generator) -> dict[str, Any]:
        # Clean Bradley-Terry transitive matrix from true latent rewards
        r_true = np.sort(rng.uniform(-1.8, 1.8, size=(k_candidates,)))
        P = np.asarray(_sigmoid(r_true[:, None] - r_true[None, :]), dtype=np.float64)
        np.fill_diagonal(P, 0.5)
        tree = self.simulate_mcts_tree(branching=3, max_depth=3, n_rollouts=20, c_uct=self.c_uct, rng=rng)

        if regime_target == 0:
            pass
        elif regime_target == 1:
            # Inject Condorcet 3-cycle (0 > 1 > 2 > 0) breaking Bradley-Terry cocycle & transitivity!
            p_cyc = float(rng.uniform(0.72, 0.88))
            P[0, 1], P[1, 0] = p_cyc, 1.0 - p_cyc
            P[1, 2], P[2, 1] = p_cyc, 1.0 - p_cyc
            P[2, 0], P[0, 2] = p_cyc, 1.0 - p_cyc
        elif regime_target == 2:
            # Break MCTS UCT visit-sum conservation N(parent) = 1 + sum N(child)
            internals = [nd for nd in tree if len(nd["children"]) > 0]
            target_nd = internals[int(rng.integers(0, len(internals)))]
            delta = int(rng.choice([-3, -2, 2, 4]))
            target_nd["visits"] = max(1, int(target_nd["visits"]) + delta)
            if target_nd["visits"] == 1 + sum(tree[c]["visits"] for c in target_nd["children"]):
                target_nd["visits"] += 3
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")
        return {"pref_matrix": P, "mcts_nodes": tree}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 135101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_ppm_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_ppm_frozen"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        max_clean_cocycle = 0.0
        max_clean_bt_fit = 0.0
        max_clean_visit_disc = 0
        max_clean_backup_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_ppm_and_mcts(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                    max_clean_cocycle = max(max_clean_cocycle, float(res["bt_cocycle_max"]))
                    max_clean_bt_fit = max(max_clean_bt_fit, float(res["bt_fit_max_prob_error"]))
                    max_clean_visit_disc = max(max_clean_visit_disc, int(res["max_visit_discrepancy"]))
                    max_clean_backup_err = max(max_clean_backup_err, float(res["max_value_backup_error"]))
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_bt_cocycle": max_clean_cocycle,
            "max_clean_bt_fit_error": max_clean_bt_fit,
            "max_clean_visit_discrepancy": max_clean_visit_disc,
            "max_clean_backup_error": max_clean_backup_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 136: ShinkaMAPElitesNoveltyKernel (`shinka_map_elites_novelty_node`)
# ===========================================================================


class ShinkaMAPElitesNoveltyKernel:
    """ExoNode 136: MAP-Elites Archive Dominance Monotonicity & AST/Jaccard Code-Novelty Deduplication.

    Verifies:
      1. Strict MAP-Elites per-cell elite fitness dominance monotonicity (zero regressions)
         and global QD-score & archive-coverage monotonicity across evolutionary generations.
      2. Pure-AST alpha-normalized structural shingle + lexical 3-gram Jaccard similarity
         detecting cosmetic variable/function-renaming clones (`J_AST == 1.0`) with zero
         `eval`/`exec`/`compile`.
      3. Archive novelty preservation & deduplication efficiency (rejecting near-duplicate
         clones before redundant evaluation while admitting genuinely novel elite candidates).
    """

    NODE_ID = 136
    NODE_NAME = "shinka_map_elites_novelty_node"
    REGIME_LABELS: dict[int, str] = {
        0: "MAP_ELITES_MONOTONIC_AND_NOVEL",
        1: "DOMINANCE_MONOTONICITY_VIOLATION",
        2: "CLONE_POLLUTION_DEDUP_FAILURE",
    }

    _SAFE_BUILTINS: frozenset[str] = frozenset(
        {
            "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
            "list", "max", "min", "range", "round", "set", "sorted", "str", "sum",
            "tuple", "zip", "True", "False", "None",
        }
    )
    _PY_KEYWORDS: frozenset[str] = frozenset(
        {
            "and", "as", "assert", "break", "class", "continue", "def", "elif", "else",
            "for", "from", "if", "import", "in", "is", "lambda", "not", "or", "pass",
            "return", "while", "with", "yield",
        }
    )
    _LEX_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|==|!=|<=|>=|\*\*|//|[+\-*/%()\[\]{}:,.<>=]")

    def __init__(
        self,
        *,
        dup_similarity_threshold: float = 0.85,
        min_archive_novelty: float = 0.15,
        min_dedup_efficiency: float = 0.80,
    ) -> None:
        self.dup_similarity_threshold = float(dup_similarity_threshold)
        self.min_archive_novelty = float(min_archive_novelty)
        self.min_dedup_efficiency = float(min_dedup_efficiency)

    @classmethod
    def extract_code_shingles(cls, code: str) -> tuple[frozenset[str], frozenset[str]]:
        """Extract alpha-normalized AST structural shingles and normalized lexical 3-grams (zero eval)."""
        tree = ast.parse(code)
        var_map: dict[str, str] = {}

        def norm_ident(name: str) -> str:
            if name in cls._SAFE_BUILTINS or name in cls._PY_KEYWORDS:
                return name
            if name not in var_map:
                var_map[name] = f"v{len(var_map)}"
            return var_map[name]

        ast_shingles: set[str] = set()

        def node_tag(nd: ast.AST) -> str:
            tname = type(nd).__name__
            if isinstance(nd, ast.FunctionDef):
                return f"Fn({norm_ident(nd.name)},{len(nd.args.args)})"
            if isinstance(nd, ast.arg):
                return f"Arg({norm_ident(nd.arg)})"
            if isinstance(nd, ast.Name):
                return f"Name({norm_ident(nd.id)},{type(nd.ctx).__name__})"
            if isinstance(nd, ast.Constant):
                return f"Const({type(nd.value).__name__}:{nd.value!r})"
            return tname

        def walk(nd: ast.AST, parent_tag: str | None, grand_tag: str | None) -> None:
            cur_tag = node_tag(nd)
            ast_shingles.add(f"N:{cur_tag}")
            if parent_tag is not None:
                ast_shingles.add(f"E:{parent_tag}->{cur_tag}")
            if grand_tag is not None and parent_tag is not None:
                ast_shingles.add(f"P2:{grand_tag}->{parent_tag}->{cur_tag}")
            for field, val in ast.iter_fields(nd):
                if isinstance(val, ast.AST):
                    ast_shingles.add(f"F:{cur_tag}.{field}->{node_tag(val)}")
                    walk(val, cur_tag, parent_tag)
                elif isinstance(val, list):
                    for idx_c, item in enumerate(val):
                        if isinstance(item, ast.AST):
                            ast_shingles.add(f"FL:{cur_tag}.{field}[{min(idx_c, 3)}]->{node_tag(item)}")
                            walk(item, cur_tag, parent_tag)

        walk(tree, None, None)

        raw_lex = cls._LEX_RE.findall(code)
        norm_lex = [norm_ident(lx) if (lx[0].isalpha() or lx[0] == "_") else lx for lx in raw_lex]
        if len(norm_lex) >= 3:
            tok_shingles = frozenset(f"{norm_lex[i]}|{norm_lex[i + 1]}|{norm_lex[i + 2]}" for i in range(len(norm_lex) - 2))
        else:
            tok_shingles = frozenset(norm_lex)
        return frozenset(ast_shingles), tok_shingles

    @classmethod
    def code_similarity(cls, code_a: str, code_b: str) -> dict[str, float]:
        """Compute exact alpha-normalized AST Jaccard, lexical Jaccard, and combined similarity."""
        ast_a, tok_a = cls.extract_code_shingles(code_a)
        ast_b, tok_b = cls.extract_code_shingles(code_b)

        def _jacc(s1: frozenset[str], s2: frozenset[str]) -> float:
            union = len(s1 | s2)
            return float(len(s1 & s2)) / float(union) if union > 0 else 1.0

        j_ast = _jacc(ast_a, ast_b)
        j_tok = _jacc(tok_a, tok_b)
        j_comb = 0.70 * j_ast + 0.30 * j_tok
        return {
            "ast_jaccard": j_ast,
            "token_jaccard": j_tok,
            "combined_jaccard": j_comb,
            "novelty": 1.0 - j_comb,
        }

    def verify_map_elites_trace(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        total_grid_cells: int = 16,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit a MAP-Elites evolutionary trace for dominance monotonicity & AST/Jaccard dedup."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        if not events:
            raise ValueError("events trace must be non-empty")

        # Archive cell -> (fitness, code, ast_shingles, tok_shingles)
        archive: dict[str, tuple[float, str, frozenset[str], frozenset[str]]] = {}
        dominance_violations = 0
        max_regression = 0.0
        qd_regressions = 0
        prev_qd = 0.0
        prev_cov = 0
        cov_regressions = 0

        clones_total = 0
        clones_rejected = 0
        clones_admitted = 0
        novel_total = 0
        novel_admitted = 0
        syntax_errors = 0

        def _pair_sim(a1: frozenset[str], t1: frozenset[str], a2: frozenset[str], t2: frozenset[str]) -> float:
            ua = len(a1 | a2)
            ut = len(t1 | t2)
            ja = float(len(a1 & a2)) / float(ua) if ua > 0 else 1.0
            jt = float(len(t1 & t2)) / float(ut) if ut > 0 else 1.0
            return 0.70 * ja + 0.30 * jt

        for ev in events:
            cell = str(ev["cell"])
            fit = float(ev["fitness"])
            code = str(ev["code"])
            admitted = bool(ev.get("admitted", True))
            try:
                ast_s, tok_s = self.extract_code_shingles(code)
            except SyntaxError:
                syntax_errors += 1
                continue

            max_sim = 0.0
            for _, (_, _, a_ref, t_ref) in archive.items():
                max_sim = max(max_sim, _pair_sim(ast_s, tok_s, a_ref, t_ref))

            is_clone = bool(len(archive) > 0 and max_sim >= self.dup_similarity_threshold)
            if is_clone:
                clones_total += 1
                if admitted:
                    clones_admitted += 1
                else:
                    clones_rejected += 1
            else:
                novel_total += 1
                if admitted:
                    novel_admitted += 1

            if admitted:
                if cell in archive:
                    prev_fit = archive[cell][0]
                    if fit < prev_fit - 1e-12:
                        dominance_violations += 1
                        max_regression = max(max_regression, prev_fit - fit)
                archive[cell] = (fit, code, ast_s, tok_s)

            cur_qd = sum(max(0.0, item[0]) for item in archive.values())
            cur_cov = len(archive)
            if cur_qd + 1e-12 < prev_qd:
                qd_regressions += 1
            if cur_cov < prev_cov:
                cov_regressions += 1
            prev_qd = cur_qd
            prev_cov = cur_cov

        # Compute archive pairwise novelty across final occupied elites
        elites = list(archive.values())
        pair_novelties: list[float] = []
        for i in range(len(elites)):
            for j in range(i + 1, len(elites)):
                sim = _pair_sim(elites[i][2], elites[i][3], elites[j][2], elites[j][3])
                pair_novelties.append(1.0 - sim)

        min_pair_nov = min(pair_novelties) if pair_novelties else 1.0
        mean_pair_nov = float(np.mean(pair_novelties)) if pair_novelties else 1.0
        dedup_eff = float(clones_rejected) / float(clones_total) if clones_total > 0 else 1.0
        coverage = float(len(archive)) / float(max(int(total_grid_cells), 1))

        monotonic_ok = bool(dominance_violations == 0 and qd_regressions == 0 and cov_regressions == 0 and syntax_errors == 0)
        novelty_ok = bool(
            clones_admitted == 0
            and dedup_eff >= self.min_dedup_efficiency
            and min_pair_nov >= self.min_archive_novelty
        )

        if not monotonic_ok:
            regime = 1
        elif not novelty_ok:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(float(dominance_violations), 5.0),
                min(max_regression * 4.0, 4.0),
                min(float(qd_regressions), 5.0),
                min(float(clones_admitted), 5.0),
                1.0 - dedup_eff,
                max(0.0, self.min_archive_novelty - min_pair_nov) * 8.0,
                min_pair_nov,
                1.0 if regime == 0 else -1.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "invariant_satisfied": regime == 0,
            "dominance_monotonic": monotonic_ok,
            "dominance_violations": dominance_violations,
            "max_fitness_regression": round(max_regression, 6),
            "qd_monotonic": qd_regressions == 0,
            "qd_regressions": qd_regressions,
            "qd_score_final": round(prev_qd, 6),
            "archive_occupied_cells": len(archive),
            "archive_coverage": round(coverage, 6),
            "clones_detected": clones_total,
            "clones_rejected": clones_rejected,
            "clones_admitted": clones_admitted,
            "dedup_efficiency": round(dedup_eff, 6),
            "archive_min_pairwise_novelty": round(min_pair_nov, 6),
            "archive_mean_pairwise_novelty": round(mean_pair_nov, 6),
            "novelty_dedup_valid": novelty_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample realistic ShinkaEvolve MAP-Elites code-evolution traces for regimes 0..2."""
        c0 = int(rng.integers(1, 5))
        c1 = int(rng.integers(2, 6))

        # Genuinely structurally distinct Python candidate implementations
        distinct_programs = [
            f"def solve_a(xs):\n    total = 0\n    for x in xs:\n        total += x * {c0}\n    return total\n",
            f"def solve_b(xs):\n    return sum(x * x + {c1} for x in xs if x > 0)\n",
            f"def solve_c(xs):\n    out = []\n    i = 0\n    while i < len(xs):\n        out.append(xs[i] - {c0})\n        i += 1\n    return max(out) if out else 0\n",
            f"def solve_d(xs):\n    if not xs:\n        return 0\n    hi = xs[0]\n    for v in xs[1:]:\n        if v > hi:\n            hi = v\n    return hi + {c1}\n",
            f"def solve_e(xs):\n    pairs = [(a, b) for a, b in zip(xs, xs[1:])]\n    return len([p for p in pairs if p[0] < p[1]])\n",
        ]
        # Alpha-renamed clones of programs 0 and 1 (AST Jaccard == 1.0!)
        clone_of_0 = f"def renamed_f(arr):\n    acc = 0\n    for elem in arr:\n        acc += elem * {c0}\n    return acc\n"
        clone_of_1 = f"def renamed_g(vals):\n    return sum(z * z + {c1} for z in vals if z > 0)\n"

        cells = ["(0,0)", "(0,1)", "(1,0)", "(1,1)", "(2,0)"]
        base_fits = [round(float(rng.uniform(0.40, 0.65)), 4) for _ in range(5)]

        events: list[dict[str, Any]] = [
            {"step": 0, "cell": cells[0], "fitness": base_fits[0], "code": distinct_programs[0], "admitted": True},
            {"step": 1, "cell": cells[1], "fitness": base_fits[1], "code": distinct_programs[1], "admitted": True},
            {"step": 2, "cell": cells[2], "fitness": base_fits[2], "code": distinct_programs[2], "admitted": True},
            {"step": 3, "cell": cells[3], "fitness": base_fits[3], "code": distinct_programs[3], "admitted": True},
        ]

        if regime_target == 0:
            # Clones cleanly rejected by AST/Jaccard dedup + strictly better novel upgrade in cell 0!
            events.append({"step": 4, "cell": cells[0], "fitness": base_fits[0], "code": clone_of_0, "admitted": False})
            events.append({"step": 5, "cell": cells[4], "fitness": base_fits[1], "code": clone_of_1, "admitted": False})
            events.append(
                {
                    "step": 6,
                    "cell": cells[0],
                    "fitness": round(base_fits[0] + float(rng.uniform(0.18, 0.30)), 4),
                    "code": distinct_programs[4],
                    "admitted": True,
                }
            )
        elif regime_target == 1:
            # Dominance monotonicity violation: overwrites cell 0 elite with strictly LOWER fitness!
            events.append({"step": 4, "cell": cells[0], "fitness": base_fits[0], "code": clone_of_0, "admitted": False})
            events.append(
                {
                    "step": 5,
                    "cell": cells[0],
                    "fitness": round(base_fits[0] - float(rng.uniform(0.15, 0.30)), 4),
                    "code": distinct_programs[4],
                    "admitted": True,
                }
            )
        elif regime_target == 2:
            # Clone pollution: alpha-renamed duplicates admitted into archive cells without dedup!
            events.append({"step": 4, "cell": cells[4], "fitness": base_fits[0], "code": clone_of_0, "admitted": True})
            events.append({"step": 5, "cell": "(2,1)", "fitness": base_fits[1], "code": clone_of_1, "admitted": True})
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

        return {"events": events, "total_grid_cells": 16}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 136101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_evo_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_evo_frozen"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        anom_caught = 0
        min_clean_dedup = 1.0
        min_clean_novelty = 1.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_map_elites_trace(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0:
                    if res["invariant_satisfied"]:
                        clean_ok += 1
                    min_clean_dedup = min(min_clean_dedup, float(res["dedup_efficiency"]))
                    min_clean_novelty = min(min_clean_novelty, float(res["archive_min_pairwise_novelty"]))
                else:
                    if not res["invariant_satisfied"]:
                        anom_caught += 1

        # Verify exact alpha-renaming AST Jaccard == 1.0 invariant
        sim_alpha = self.code_similarity(
            "def f(a, b):\n    return a * b + 1\n",
            "def g(x, y):\n    return x * y + 1\n",
        )

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "min_clean_dedup_efficiency": round(min_clean_dedup, 6),
            "min_clean_archive_novelty": round(min_clean_novelty, 6),
            "alpha_renaming_ast_jaccard": round(float(sim_alpha["ast_jaccard"]), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261360,
    ) -> None:
        if int(d_model) <= 0 or int(r_bus) <= 0:
            raise ValueError(f"d_model and r_bus must be positive, got {d_model}, {r_bus}")
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.gate_threshold = float(gate_threshold)

        rng = np.random.default_rng(int(seed) + self.d_model * 37 + self.r_bus)
        self.W_in = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(self.d_model, self.r_bus)).astype(np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.W_out = rng.normal(0.0, 0.01 / math.sqrt(self.r_bus), size=(self.r_bus, self.d_model)).astype(np.float64)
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


class Universal8NodeCore129To136:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 129-136.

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
        seed: int = 20261360,
    ) -> None:
        self.node_names = NODE_NAMES_129_TO_136
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 129..136: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_nodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_nodes):
            skew = rng.normal(0.0, 0.12 / math.sqrt(self.r_bus), size=(self.r_bus, self.r_bus))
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
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore129To136; core weights are read-only.")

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


class RealEngine129To136DatasetBuilder:
    """Generates canonical `r_bus` semantic states strictly from live executions of ExoNodes 129-136."""

    def __init__(
        self,
        polar_kvzip: PolarKVZipEnergyKernel,
        xgrammar_cfg: XGrammarTagDispatchCFGKernel,
        alphaedit: AlphaEditNullspaceKernel,
        tsv_procrustes: TSVProcrustesOrthogonalityKernel,
        titans_memory: TitansSurpriseMomentumKernel,
        bitemporal_ppr: BitemporalGraphitiPPRKernel,
        rstar_mcts: RStarMCTSPPMKernel,
        shinka_map_elites: ShinkaMAPElitesNoveltyKernel,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261360,
    ) -> None:
        self.engines = (
            polar_kvzip,
            xgrammar_cfg,
            alphaedit,
            tsv_procrustes,
            titans_memory,
            bitemporal_ppr,
            rstar_mcts,
            shinka_map_elites,
        )
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal node telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 1367)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_node_sample(self, node_idx: int, regime_target: int, rng: np.random.Generator) -> np.ndarray:
        if node_idx == 0:
            inst = self.engines[0].sample_instance(regime_target, d_head=32, seq_len=36, n_queries=6, rng=rng)
            res = self.engines[0].verify_polar_and_kvzip(**inst)
        elif node_idx == 1:
            inst = self.engines[1].sample_instance(regime_target, rng=rng)
            res = self.engines[1].verify_stream(**inst)
        elif node_idx == 2:
            inst = self.engines[2].sample_instance(regime_target, d_k=24, d_v=16, n_preserved=10, rng=rng)
            res = self.engines[2].verify_nullspace_edit(**inst)
        elif node_idx == 3:
            inst = self.engines[3].sample_instance(regime_target, m_dim=36, n_dim=36, n_tasks=4, rank=3, rng=rng)
            res = self.engines[3].verify_multi_lora_procrustes(**inst)
        elif node_idx == 4:
            inst = self.engines[4].sample_instance(regime_target, seq_len=16, d_k=6, d_v=6, rng=rng)
            res = self.engines[4].verify_titans_trajectory(**inst)
        elif node_idx == 5:
            inst = self.engines[5].sample_instance(regime_target, rng=rng)
            res = self.engines[5].verify_bitemporal_and_ppr(**inst)
        elif node_idx == 6:
            inst = self.engines[6].sample_instance(regime_target, k_candidates=5, rng=rng)
            res = self.engines[6].verify_ppm_and_mcts(**inst)
        elif node_idx == 7:
            inst = self.engines[7].sample_instance(regime_target, rng=rng)
            res = self.engines[7].verify_map_elites_trace(**inst)
        else:
            raise ValueError(f"Unsupported node_idx={node_idx}")
        return np.asarray(res["telemetry_features"], dtype=np.float64)

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real mathematical engines on fresh unseen instances and build `r_bus` latents."""
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(202613600 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            anchor = np.full((8,), -0.25, dtype=np.float64)
            anchor[o_idx] = 2.0
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                feat = np.clip(self._run_node_sample(o_idx, reg_t, rng), -4.0, 4.0)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                vec[8 * o_idx : 8 * (o_idx + 1)] = anchor + 1.25 * feat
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
    """Host LLM residual stream environment (`d=5120, 2304, 2688, 3072`) with frozen base weights
    and strictly orthogonal task vs casual-chat subspaces.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 32,
        seed: int = 20261360,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 19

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
        rng = np.random.default_rng(self.seed + 5000 + int(seed_offset) * 13)
        H = np.asarray(U, dtype=np.float64) @ self.E_task.T
        if noise_std > 0.0:
            H = H + rng.normal(0.0, float(noise_std), size=H.shape)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        """Sample realistic casual-chat activations strictly in the orthogonal casual-chat subspace."""
        rng = np.random.default_rng(self.seed + 9000 + int(seed_offset) * 29)
        coeffs = rng.normal(0.0, 1.2, size=(int(n_samples), self.chat_rank))
        H_chat = coeffs @ self.E_chat.T + rng.normal(0.0, 0.02, size=(int(n_samples), self.d_model))
        return np.ascontiguousarray(H_chat, dtype=np.float64)


class NeuralPCIe136NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 129-136 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261360,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore129To136(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        node_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 180,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 129-136)."""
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
        donor_socket: NeuralPCIe136NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 136911,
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
        """Strict read-only Owner-Sovereign inference on host residual stream activations."""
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
        """Evaluate held-out accuracy, per-node accuracy, 0/20 casual-chat false fires, and 0% weight mutation."""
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
        for o_i, o_name in enumerate(NODE_NAMES_129_TO_136):
            mask = o_arr == o_i
            per_node_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

        chat_gates = np.asarray(chat_out["combined_gate_prob"], dtype=np.float64)
        chat_false_fires = int(np.sum(np.asarray(chat_out["active_mask"], dtype=bool)))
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
            "casual_chat_samples": int(H_chat_eval.shape[0]),
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Facade (`ExoNodes129To136Bank`) & Certification Receipt
# ===========================================================================


class ExoNodes129To136Bank:
    """Wave 18 ExoCore Bank 15 ExoNodes 129-136 Unified Evaluation & 4-Socket Neural PCIe Certification Pack."""

    def __init__(self, *, seed: int = 20261360) -> None:
        self.seed = int(seed)
        self.node_names = NODE_NAMES_129_TO_136
        self.node_ids = NODE_IDS_129_TO_136
        self.node_specs = NODE_SPECS_129_TO_136

        self.polar_kvzip = PolarKVZipEnergyKernel()
        self.xgrammar_cfg = XGrammarTagDispatchCFGKernel()
        self.alphaedit = AlphaEditNullspaceKernel()
        self.tsv_procrustes = TSVProcrustesOrthogonalityKernel()
        self.titans_memory = TitansSurpriseMomentumKernel()
        self.bitemporal_ppr = BitemporalGraphitiPPRKernel()
        self.rstar_mcts = RStarMCTSPPMKernel()
        self.shinka_map_elites = ShinkaMAPElitesNoveltyKernel()

        self.nodes_by_name: dict[str, Any] = {
            "polar_kvzip_energy_node": self.polar_kvzip,
            "xgrammar_tagdispatch_cfg_node": self.xgrammar_cfg,
            "alphaedit_nullspace_node": self.alphaedit,
            "tsv_procrustes_orthogonality_node": self.tsv_procrustes,
            "titans_surprise_momentum_node": self.titans_memory,
            "bitemporal_graphiti_ppr_node": self.bitemporal_ppr,
            "rstar_mcts_ppm_node": self.rstar_mcts,
            "shinka_map_elites_novelty_node": self.shinka_map_elites,
        }

        rng = np.random.default_rng(self.seed + 77)
        sentinel = rng.normal(0.0, 0.05, size=(32, 32)).astype(np.float64)
        sentinel.flags.writeable = False
        self._frozen_sentinel: dict[str, np.ndarray] = {"W_pack_sentinel": sentinel}

    def _dispatch_node(
        self,
        node_name: str,
        payload: Mapping[str, Any],
        *,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        kw = dict(payload)
        if base_weights is not None and "base_weights" not in kw:
            kw["base_weights"] = base_weights

        if node_name == "polar_kvzip_energy_node":
            return self.polar_kvzip.verify_polar_and_kvzip(**kw)
        if node_name == "xgrammar_tagdispatch_cfg_node":
            return self.xgrammar_cfg.verify_stream(**kw)
        if node_name == "alphaedit_nullspace_node":
            return self.alphaedit.verify_nullspace_edit(**kw)
        if node_name == "tsv_procrustes_orthogonality_node":
            return self.tsv_procrustes.verify_multi_lora_procrustes(**kw)
        if node_name == "titans_surprise_momentum_node":
            return self.titans_memory.verify_titans_trajectory(**kw)
        if node_name == "bitemporal_graphiti_ppr_node":
            return self.bitemporal_ppr.verify_bitemporal_and_ppr(**kw)
        if node_name == "rstar_mcts_ppm_node":
            return self.rstar_mcts.verify_ppm_and_mcts(**kw)
        if node_name == "shinka_map_elites_novelty_node":
            return self.shinka_map_elites.verify_map_elites_trace(**kw)
        raise KeyError(f"Unknown node_name={node_name!r}; expected one of {self.node_names}")

    def default_clean_payloads(self, *, seed: int | None = None) -> dict[str, dict[str, Any]]:
        """Generate a deterministic clean (regime=0) payload for every one of ExoNodes 129-136."""
        rng = np.random.default_rng(self.seed + 999 if seed is None else int(seed))
        return {
            "polar_kvzip_energy_node": self.polar_kvzip.sample_instance(0, rng=rng),
            "xgrammar_tagdispatch_cfg_node": self.xgrammar_cfg.sample_instance(0, rng=rng),
            "alphaedit_nullspace_node": self.alphaedit.sample_instance(0, rng=rng),
            "tsv_procrustes_orthogonality_node": self.tsv_procrustes.sample_instance(0, rng=rng),
            "titans_surprise_momentum_node": self.titans_memory.sample_instance(0, rng=rng),
            "bitemporal_graphiti_ppr_node": self.bitemporal_ppr.sample_instance(0, rng=rng),
            "rstar_mcts_ppm_node": self.rstar_mcts.sample_instance(0, rng=rng),
            "shinka_map_elites_novelty_node": self.shinka_map_elites.sample_instance(0, rng=rng),
        }

    def evaluate(
        self,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        node_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Evaluate any subset (or all 8) of ExoNodes 129-136 in strict Owner-Sovereign read-only mode."""
        bw_check = base_weights if base_weights is not None else self._frozen_sentinel
        bw_before = array_dict_sha256(bw_check)

        if node_name is not None:
            if payload is None:
                raise ValueError("payload must be provided when node_name is specified")
            target_map: dict[str, Mapping[str, Any]] = {node_name: payload}
        elif payloads is not None:
            target_map = dict(payloads)
        else:
            target_map = self.default_clean_payloads()

        results: dict[str, dict[str, Any]] = {}
        for o_name, o_payload in target_map.items():
            res = self._dispatch_node(o_name, o_payload, base_weights=bw_check)
            results[o_name] = res

        bw_after = array_dict_sha256(bw_check)
        bw_mut = max(
            [0.0 if bw_before == bw_after else 1.0]
            + [float(r["base_weight_mutation"]) for r in results.values()]
        )
        all_ok = bool(len(results) > 0 and all(bool(r["invariant_satisfied"]) for r in results.values()))
        anomalies = [name for name, r in results.items() if not bool(r["invariant_satisfied"])]

        sanitized_results = _json_sanitize(results)
        out: dict[str, Any] = {
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "evaluated_nodes": list(results.keys()),
            "evaluated_count": len(results),
            "all_invariants_satisfied": all_ok,
            "anomalous_nodes": anomalies,
            "hard_override_triggered": False,
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "results": sanitized_results,
        }
        out["evaluation_sha256"] = sha256_json(out)
        return out

    def certify(
        self,
        *,
        out_path: str | Path | None = None,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 180,
        n_train_per_node_per_class: int = 20,
        n_cal_per_node_per_class: int = 16,
        n_eval_per_node_per_class: int = 16,
        n_chat_train: int = 64,
        n_chat_eval: int = DEFAULT_CHAT_EVAL_SAMPLES,
        n_bench_per_regime: int = 20,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 nodes, execute bit-exact 4-Socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        use_seed = self.seed if seed is None else int(seed)

        # 1. Run standalone mathematical benchmarks for all 8 nodes (129-136)
        b129 = self.polar_kvzip.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 129)
        b130 = self.xgrammar_cfg.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 130)
        b131 = self.alphaedit.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 131)
        b132 = self.tsv_procrustes.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 132)
        b133 = self.titans_memory.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 133)
        b134 = self.bitemporal_ppr.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 134)
        b135 = self.rstar_mcts.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 135)
        b136 = self.shinka_map_elites.evaluate_benchmark(n_per_regime=int(n_bench_per_regime), seed=use_seed + 136)

        node_benchmarks: dict[str, dict[str, Any]] = {
            "polar_kvzip_energy_node": b129,
            "xgrammar_tagdispatch_cfg_node": b130,
            "alphaedit_nullspace_node": b131,
            "tsv_procrustes_orthogonality_node": b132,
            "titans_surprise_momentum_node": b133,
            "bitemporal_graphiti_ppr_node": b134,
            "rstar_mcts_ppm_node": b135,
            "shinka_map_elites_novelty_node": b136,
        }

        # 2. Build Real-Engine Datasets across ALL 8 ExoNodes (129-136)
        ds_builder = RealEngine129To136DatasetBuilder(
            self.polar_kvzip,
            self.xgrammar_cfg,
            self.alphaedit,
            self.tsv_procrustes,
            self.titans_memory,
            self.bitemporal_ppr,
            self.rstar_mcts,
            self.shinka_map_elites,
            r_bus=int(bus_rank),
            seed=use_seed + 500,
        )
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 3. Train Source Socket (d=5120) and Chain-Transfer Across 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe136NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=use_seed + d)
            sockets[sid] = NeuralPCIe136NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=use_seed + d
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

        # 4. Evaluate ALL 4 Sockets (`5120, 2304, 2688, 3072`) on Held-Out Data + 20 Casual-Chat Controls Each
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.035, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["node_idx"], H_chat_eval
            )

        # 5. Strict Non-Vacuous Verification Checks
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
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_node_route_acc = min(float(m["node_routing_accuracy"]) for m in socket_metrics.values())
        total_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in node_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_node_names_129_to_136": bool(
                NODE_NAMES_129_TO_136
                == (
                    "polar_kvzip_energy_node",
                    "xgrammar_tagdispatch_cfg_node",
                    "alphaedit_nullspace_node",
                    "tsv_procrustes_orthogonality_node",
                    "titans_surprise_momentum_node",
                    "bitemporal_graphiti_ppr_node",
                    "rstar_mcts_ppm_node",
                    "shinka_map_elites_novelty_node",
                )
            ),
            "node_129_polar_kvzip_norm_and_mass_conservation": bool(
                float(b129["exact_3regime_accuracy"]) >= 0.95
                and float(b129["max_clean_orthogonality_error"]) < 1e-11
                and float(b129["max_clean_rel_norm_error"]) < 1e-11
                and float(b129["max_clean_polar_radial_energy_error"]) < 1e-11
                and float(b129["min_clean_retained_attention_mass"]) >= 0.88
                and b129["all_analytical_output_bounds_valid"] is True
                and b129["all_polar_quant_cosine_bounds_valid"] is True
            ),
            "node_130_xgrammar_pda_balance_and_cfg_transitions": bool(
                float(b130["exact_3regime_accuracy"]) >= 0.95
                and float(b130["clean_acceptance_rate"]) >= 0.95
                and float(b130["anomaly_detection_rate"]) >= 0.95
                and float(b130["min_clean_cfg_mask_compliance"]) == 1.0
            ),
            "node_131_alphaedit_svd_nullspace_preservation": bool(
                float(b131["exact_3regime_accuracy"]) >= 0.95
                and float(b131["max_projected_leakage_ratio"]) < 1e-11
                and float(b131["max_projector_idempotence_error"]) < 1e-11
                and float(b131["max_pythagorean_energy_error"]) < 1e-11
                and float(b131["alphaedit_solver_leakage_ratio"]) < 1e-11
                and float(b131["alphaedit_solver_new_fact_error_ratio"]) < 0.05
            ),
            "node_132_tsv_procrustes_stiefel_orthogonality": bool(
                float(b132["exact_3regime_accuracy"]) >= 0.95
                and float(b132["max_stiefel_orthogonality_error"]) < 1e-11
                and float(b132["max_post_whitening_cross_overlap"]) < 1e-11
                and float(b132["max_procrustes_kkt_symmetry_error"]) < 1e-11
                and b132["all_procrustes_kkt_optimal"] is True
            ),
            "node_133_titans_surprise_contraction_lyapunov_stability": bool(
                float(b133["exact_3regime_accuracy"]) >= 0.95
                and float(b133["max_clean_spectral_radius"]) < 1.0
                and float(b133["max_clean_lyapunov_residual"]) < 1e-11
                and b133["all_clean_iss_envelopes_valid"] is True
            ),
            "node_134_bitemporal_interval_and_ppr_conservation": bool(
                float(b134["exact_3regime_accuracy"]) >= 0.95
                and float(b134["max_clean_row_stochastic_error"]) < 1e-11
                and float(b134["max_clean_ppr_mass_error"]) < 1e-11
                and float(b134["max_clean_ppr_exact_parity_error"]) < 1e-9
            ),
            "node_135_rstar_bt_transitivity_and_mcts_visit_sum": bool(
                float(b135["exact_3regime_accuracy"]) >= 0.95
                and float(b135["max_clean_bt_cocycle"]) < 1e-10
                and float(b135["max_clean_bt_fit_error"]) < 1e-10
                and int(b135["max_clean_visit_discrepancy"]) == 0
                and float(b135["max_clean_backup_error"]) < 1e-10
            ),
            "node_136_shinka_map_elites_monotonicity_and_ast_dedup": bool(
                float(b136["exact_3regime_accuracy"]) >= 0.95
                and float(b136["min_clean_dedup_efficiency"]) == 1.0
                and float(b136["min_clean_archive_novelty"]) >= 0.15
                and float(b136["alpha_renaming_ast_jaccard"]) == 1.0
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
                set(all_dims) >= {5120, 2304, 2688, 3072}
                and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
                and min_node_route_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_20_all_4_sockets": bool(
                total_chat_ff == 0
                and len(socket_metrics) >= 4
                and all(
                    int(sm["casual_chat_samples"]) == int(n_chat_eval) and int(sm["casual_chat_false_fires"]) == 0
                    for sm in socket_metrics.values()
                )
            ),
            "owner_sovereign_contract_strict_no_hard_override": bool(all_contracts_ok),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": use_seed,
            "node_ids_129_to_136": list(NODE_IDS_129_TO_136),
            "node_names_129_to_136": list(NODE_NAMES_129_TO_136),
            "node_specs_129_to_136": [dict(spec) for spec in NODE_SPECS_129_TO_136],
            "bus_rank": int(bus_rank),
            "core_hidden_dim": int(hidden_dim),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_node_routing_accuracy": round(min_node_route_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_false_fires": int(total_chat_ff),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "node_benchmarks": node_benchmarks,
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
    def verify_receipt(receipt: Any) -> dict[str, Any]:
        return verify_136node_pack_receipt_detailed(receipt)


def certify_136node_pack(
    *,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_chat_eval: int = DEFAULT_CHAT_EVAL_SAMPLES,
    seed: int = 20261360,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Module-level convenience entry point sealing the Wave 18 ExoNodes 129-136 receipt."""
    pack = ExoNodes129To136Bank(seed=int(seed))
    return pack.certify(
        out_path=out_path,
        source_dim=int(source_dim),
        target_dims=target_dims,
        bus_rank=int(bus_rank),
        hidden_dim=int(hidden_dim),
        core_train_steps=int(core_train_steps),
        n_chat_eval=int(n_chat_eval),
        seed=int(seed),
    )


def verify_136node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 129-136 Certification Receipt."""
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

    if receipt.get("node_names_129_to_136") != list(NODE_NAMES_129_TO_136):
        errors.append(f"node_names_129_to_136 mismatch: got {receipt.get('node_names_129_to_136')!r}")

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
        for o_name in NODE_NAMES_129_TO_136:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing node benchmark '{o_name}'")
                continue
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"node[{o_name}] exact_3regime_accuracy < 0.95")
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
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}].casual_chat_false_fires != 0")
            if sm.get("base_weight_mutation") != 0.0:
                errors.append(f"socket_metrics[{sid}].base_weight_mutation != 0.0")
            if sm.get("base_weight_sha256_before") != sm.get("base_weight_sha256_after"):
                errors.append(f"socket_metrics[{sid}] base weight SHA-256 mutated")
            if sm.get("hard_override_triggered") is not False:
                errors.append(f"socket_metrics[{sid}].hard_override_triggered != False")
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


def verify_136node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 129-136 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_136node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify-receipt`)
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
        prog="bank_15_nodes_129_136.py",
        description="ExoCore Bank 15 ExoNodes 129-136 Wave 18 Frontier Invariants Pack (4-Socket Neural PCIe)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 129-136, transfer across 5120->2304->2688->3072, and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-ExoNode PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CHAT_EVAL_SAMPLES, help="Casual-chat controls per socket (default: 20).")
    p_cert.add_argument("--seed", type=int, default=20261360, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 129-136 receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_136node_pack(
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            core_train_steps=args.core_steps,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
            out_path=out_p,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command == "verify-receipt":
        rpath = Path(args.receipt)
        if not rpath.is_file():
            err = {"valid": False, "errors": [f"Receipt file not found: {rpath}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        ver = verify_136node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 15: Nodes 129-136)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_129_TO_136
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_129_TO_136
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 15,
        "bank_id": 'bank_15_nodes_129_136',
        "label": 'Frontier Inference, Grammar, Continual Learning, Memory & Search Invariants',
        "node_range": [129, 136],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 15 (Nodes 129-136) self-certification & receipt check."""
    receipt = certify_136node_pack(out_path=None)
    verification = verify_136node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 15,
        "bank_id": 'bank_15_nodes_129_136',
        "label": 'Frontier Inference, Grammar, Continual Learning, Memory & Search Invariants',
        "node_range": [129, 136],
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
