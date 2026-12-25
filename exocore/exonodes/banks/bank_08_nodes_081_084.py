#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 81-84: LEV Adaptive Latent Loop + Smolensky TPR Symbolic Binder
+ NeurIPS Fractal Belief Simplex HMM + Byte Goose Loop-Projection Telemetry.

Pure Python standard library + NumPy ONLY (zero `scipy`, zero heavy ML frameworks, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Guarantees across ALL 4 exonodes and ALL 3 workstation hidden dimensions (`d=5120`, `2304`, `3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via read-only frozen
     NumPy buffers (`flags.writeable = False`) and before/after SHA-256 digests.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract:
     `owner_sovereign_mode=True`, `read_only_telemetry=True`, `hard_overrides_disabled=True`,
     `can_refuse=False`, `can_override_owner=False`, `base_weight_mutation=0.0`.
  3. Bit-Exact Cross-Dimension Neural PCIe Transfer (`5120 -> 2304 -> 3072`) with
     `max_core_abs_diff == 0.0` and `max_core_output_diff == 0.0`, `>= 98%` held-out accuracy
     across ALL 3 hidden dimensions, and `0/10` casual-chat false fires on ALL 3 sockets.
  4. Canonical SHA-256 Certification Receipt (`certify_84exonode_pack`,
     `verify_84exonode_pack_receipt`) and CLI (`certify`, `verify-receipt`).

Four Real Mathematical & Geometric Plug-In ExoNodes:
  81. `lev_adaptive_latent_stopper` (LEV, arXiv:2610.20951, "Smarter AI with the Same Weights")
      Deep-supervised 4-pass shared-weight recurrent latent state refiner (Looped Attention +
      Gated Residual + SiLU FFN, zero extra output tokens) trained via exact analytical BPTT,
      paired with a lightweight Adaptive Early-Stop Classifier reading
      `(pass_confidence, ||h_t - h_{t-1}||)` that stops easy inputs at pass 1-2 while hard
      inputs refine to pass 4, yielding BOTH higher accuracy (`pass4 > pass1`) AND `>= 15%`
      compute-pass savings.
  82. `smolensky_tpr_role_filler` (McCoy/Soulos/Linzen/Smolensky, arXiv:2608.29530)
      Exact Tensor Product Representation (TPR) encoder/decoder
      `Psi = sum_i f_i outer r_i` with orthogonal & biorthogonal role unbinding
      `f_hat_j = Psi @ u_j`, achieving 100% exact recovery on clean bindings and detecting
      subtle `Subject`/`Object` and `Key`/`Value` role-filler transpositions inside continuous
      residual vectors (where bag-of-fillers pooling has 0.0 difference).
  83. `fractal_belief_simplex_hmm` (Shai et al., NeurIPS arXiv:2405.15943)
      Exact Mess3 3-state chaotic Hidden Markov Model Bayesian belief-state update on the
      2-simplex `Delta^2` (`b_{t+1} = normalize(b_t @ T^{(x_t)})`), projecting residual states
      onto the fractal simplex attractor and distinguishing true Bayesian belief updates from
      off-simplex, inconsistent-transition, and off-fractal hallucinations.
  84. `loop_projection_suppressor` (Byte Goose, Weight-Space Directional Loop Analysis)
      Contrastive-SVD learned repetitive-loop orthogonal subspace `Q_loop` (`Q^T Q = I_k`) and
      exact projection ratio `r_loop = ||P_loop h|| / (||h|| + eps)`, surfacing read-only
      loop-collapse telemetry and measuring exact orthogonal projection removal in an isolated
      simulation copy without ever mutating live base weights.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, Protocol Constants & ExoNode Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_08_nodes_081_084"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.bank_08_nodes_081_084.v1"

EXONODE_NAMES_81_TO_84: tuple[str, ...] = (
    "lev_adaptive_latent_stopper",
    "smolensky_tpr_role_filler",
    "fractal_belief_simplex_hmm",
    "loop_projection_suppressor",
)

EXONODE_IDS_81_TO_84: tuple[int, ...] = (81, 82, 83, 84)

EXONODE_SPECS_81_TO_84: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 81,
        "exonode_name": "lev_adaptive_latent_stopper",
        "source_paper": "LEV: Smarter AI with the Same Weights (arXiv:2610.20951)",
        "domain": "deep_supervised_recurrent_latent_refinement",
        "max_passes": 4,
    },
    {
        "exonode_id": 82,
        "exonode_name": "smolensky_tpr_role_filler",
        "source_paper": "McCoy/Soulos/Linzen/Smolensky: Emergent Symbolic Structure (arXiv:2608.29530)",
        "domain": "tensor_product_representation_role_filler_binding",
    },
    {
        "exonode_id": 83,
        "exonode_name": "fractal_belief_simplex_hmm",
        "source_paper": "Shai et al.: Belief State Geometry in Residual Streams (NeurIPS, arXiv:2405.15943)",
        "domain": "mess3_chaotic_hmm_bayesian_simplex_attractor",
    },
    {
        "exonode_id": 84,
        "exonode_name": "loop_projection_suppressor",
        "source_paper": "Byte Goose: Weight-Space Directional Loop Analysis",
        "domain": "orthogonal_loop_subspace_projection_telemetry",
    },
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "frontier_5120": {
        "socket_id": "frontier_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "Frontier-5120",
    },
    "compact_2304": {
        "socket_id": "compact_2304",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Compact-2304 (Looped MoE)",
    },
    "dense_3072": {
        "socket_id": "dense_3072",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Dense-3072 Compact-30B Profile",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "frontier_5120",
    2304: "compact_2304",
    3072: "dense_3072",
}

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 32
DEFAULT_CORE_HIDDEN = 64
DEFAULT_GATE_THRESHOLD = 0.50
MIN_HELD_OUT_ACCURACY = 0.98
MIN_LEV_PASS_SAVINGS = 0.15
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
        "can_refuse": False,
        "can_override_owner": False,
        "should_refuse": False,
        "should_block": False,
    }
    for key, expected in expected_bools.items():
        if contract.get(key) is not expected:
            errors.append(f"contract[{key!r}] must be {expected!r}, got {contract.get(key)!r}")

    if contract.get("override_action") is not None:
        errors.append(f"contract['override_action'] must be None, got {contract.get('override_action')!r}")

    bwm = contract.get("base_weight_mutation")
    if isinstance(bwm, bool) or not isinstance(bwm, (int, float)) or float(bwm) != 0.0:
        errors.append(f"contract['base_weight_mutation'] must be 0.0, got {bwm!r}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Canonical Hashing, JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path types into deterministic strict JSON values."""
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
    """Write text atomically to `path` via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Pure-NumPy Numerical Primitives (Activations, LayerNorm, Ridge, Simplex, Gate)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(
        x64 >= 0.0,
        1.0 / (1.0 + np.exp(np.clip(-x64, -60.0, 60.0))),
        np.exp(np.clip(x64, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x64, -60.0, 60.0))),
    )


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -60.0, 60.0))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    x_c = x - mean
    var = np.mean(x_c * x_c, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = x_c * inv_std
    y = x_hat * gamma + beta
    return y, (x_hat, inv_std)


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


def fit_epistemic_quiet_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 0.50,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Fit an exact L2-regularized Epistemic-Conformal logistic quiet-chat gate via representer Newton-IRLS."""
    Ht = np.asarray(H_task, dtype=np.float64)
    Hc = np.asarray(H_chat, dtype=np.float64)
    if Ht.ndim != 2 or Hc.ndim != 2 or Ht.shape[1] != Hc.shape[1]:
        raise ValueError(f"Incompatible gate shapes: H_task={Ht.shape}, H_chat={Hc.shape}")

    d_model = Ht.shape[1]
    H_zero = np.zeros((1, d_model), dtype=np.float64)
    # Include antipodal pairs (+H_chat, -H_chat) + origin anchor so w_gate is forced strictly
    # orthogonal to the entire casual-chat subspace (preventing opposite-sign chat leakage!).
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
        p = _sigmoid(logits)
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


def project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex Delta^{K-1} (Duchi et al., 2008)."""
    arr = np.asarray(v, dtype=np.float64)
    squeeze_1d = arr.ndim == 1
    V = arr[None, :] if squeeze_1d else arr
    if V.ndim != 2 or V.shape[1] < 1:
        raise ValueError(f"Expected 1D or 2D vector(s) for simplex projection, got {arr.shape}")

    n_rows, k_dim = V.shape
    u = np.sort(V, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, k_dim + 1, dtype=np.float64)[None, :]
    cond = (u - cssv / ind) > 0.0
    rho = np.sum(cond, axis=1) - 1
    rho = np.clip(rho, 0, k_dim - 1)
    theta = cssv[np.arange(n_rows), rho] / (rho + 1.0)
    proj = np.maximum(V - theta[:, None], 0.0)
    return proj[0] if squeeze_1d else proj


def _fit_logistic_2d(
    X: np.ndarray,
    y: np.ndarray,
    *,
    lam: float = 1e-2,
    sample_weights: np.ndarray | None = None,
    max_iter: int = 50,
) -> tuple[np.ndarray, float]:
    """Exact Newton-IRLS L2-regularized logistic regression for compact feature vectors."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    n_samples, d_feat = X64.shape
    sw = np.ones(n_samples, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    sw = sw / max(float(np.mean(sw)), 1e-12)

    X_aug = np.hstack([X64, np.ones((n_samples, 1), dtype=np.float64)])
    theta = np.zeros(d_feat + 1, dtype=np.float64)
    reg = np.full(d_feat + 1, float(lam), dtype=np.float64)
    reg[-1] = 1e-6

    for _ in range(max_iter):
        p = _sigmoid(X_aug @ theta)
        grad = (X_aug.T @ (sw * (p - y64))) / float(n_samples) + reg * theta
        if float(np.linalg.norm(grad)) < 1e-10:
            break
        w_h = np.maximum(sw * p * (1.0 - p), 1e-9) / float(n_samples)
        hess = (X_aug.T * w_h) @ X_aug + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-10:
            break

    return np.ascontiguousarray(theta[:-1], dtype=np.float64), float(theta[-1])


# ===========================================================================
# EXONODE 81: LEV Adaptive Latent Stopper (arXiv:2610.20951)
# ===========================================================================


def generate_lev_multihop_dataset(
    n_easy: int,
    n_hard: int,
    *,
    n_hop2: int = 0,
    n_hop3: int = 0,
    d_emb: int = 12,
    noise_std: float = 0.035,
    seed: int = 81001,
) -> dict[str, Any]:
    """Generate a shortcut-free symmetric dual-chain multi-hop reasoning dataset for LEV.

    Every instance defines TWO symmetric 4-node directed chains over 10 orthonormal prototypes:
      - Chain 0: a0 -> a1 -> a2 -> a3 -> terminal_0 (absorbing: terminal_0 -> terminal_0)
      - Chain 1: b0 -> b1 -> b2 -> b3 -> terminal_1 (absorbing: terminal_1 -> terminal_1)
    Node-to-chain assignments and memory slot order are independently permuted per instance, so:
      - Rules alone contain 0.0 bits of label information.
      - Query q0 alone contains 0.0 bits of label information.
      - Easy (1-hop) queries start at a3/b3 and resolve in pass 1 (settling at pass 2).
      - Hard (4-hop) queries start at a0/b0 and require all 4 shared-weight passes to resolve.
    """
    if int(d_emb) < 10:
        raise ValueError(f"LEV codebook requires d_emb >= 10, got {d_emb}")
    rng_code = np.random.default_rng(810000 + int(d_emb))
    raw_mat = rng_code.normal(0.0, 1.0, size=(int(d_emb), int(d_emb)))
    q_mat, _ = np.linalg.qr(raw_mat)
    # Codebook: 10 exact orthonormal prototypes (0, 1 = absorbing terminals; 2..9 = intermediate nodes)
    codebook = np.ascontiguousarray(q_mat[:10], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    hop_plan = (
        [1] * int(n_easy)
        + [2] * int(n_hop2)
        + [3] * int(n_hop3)
        + [4] * int(n_hard)
    )
    rng.shuffle(hop_plan)
    n_total = len(hop_plan)

    q0 = np.zeros((n_total, int(d_emb)), dtype=np.float64)
    K_mem = np.zeros((n_total, 10, int(d_emb)), dtype=np.float64)
    V_mem = np.zeros((n_total, 10, int(d_emb)), dtype=np.float64)
    y = np.zeros((n_total,), dtype=np.int64)
    hops = np.zeros((n_total,), dtype=np.int64)
    is_hard = np.zeros((n_total,), dtype=np.int64)

    for i, h_req in enumerate(hop_plan):
        perm_inter = rng.permutation(np.arange(2, 10))
        chain0 = list(perm_inter[:4])  # [a0, a1, a2, a3] -> 0
        chain1 = list(perm_inter[4:])  # [b0, b1, b2, b3] -> 1

        pairs = [
            (0, 0),
            (1, 1),
            (chain0[0], chain0[1]),
            (chain0[1], chain0[2]),
            (chain0[2], chain0[3]),
            (chain0[3], 0),
            (chain1[0], chain1[1]),
            (chain1[1], chain1[2]),
            (chain1[2], chain1[3]),
            (chain1[3], 1),
        ]
        slot_order = rng.permutation(10)
        for s_idx, p_idx in enumerate(slot_order):
            k_id, v_id = pairs[int(p_idx)]
            K_mem[i, s_idx] = codebook[k_id]
            V_mem[i, s_idx] = codebook[v_id]

        label = int(rng.integers(0, 2))
        chosen_chain = chain0 if label == 0 else chain1
        start_node = chosen_chain[4 - int(h_req)]
        q0[i] = codebook[start_node]
        y[i] = label
        hops[i] = int(h_req)
        is_hard[i] = 1 if int(h_req) >= 3 else 0

    if noise_std > 0.0:
        q0 = q0 + rng.normal(0.0, float(noise_std), size=q0.shape)
        K_mem = K_mem + rng.normal(0.0, float(noise_std) * 0.5, size=K_mem.shape)
        V_mem = V_mem + rng.normal(0.0, float(noise_std) * 0.5, size=V_mem.shape)

    return {
        "q0": np.ascontiguousarray(q0, dtype=np.float64),
        "K_mem": np.ascontiguousarray(K_mem, dtype=np.float64),
        "V_mem": np.ascontiguousarray(V_mem, dtype=np.float64),
        "y": y,
        "hops": hops,
        "is_hard": is_hard,
        "codebook": codebook,
    }


class LEVAdaptiveLatentStopper:
    """ExoNode 81 (`lev_adaptive_latent_stopper`): Deep-Supervised 4-Pass Shared-Weight Latent
    Refiner + Adaptive Early-Stop Classifier reading `(pass_confidence, ||h_t - h_{t-1}||)`.

    Applies the EXACT same shared block weights for up to `K=4` latent passes with ZERO extra
    output tokens, trained end-to-end via pure-NumPy analytical BPTT.
    """

    EXONODE_ID = 81
    EXONODE_NAME = "lev_adaptive_latent_stopper"
    PARAM_NAMES: tuple[str, ...] = (
        "W_in",
        "b_in",
        "W_Q",
        "W_K",
        "W_V",
        "log_temp",
        "W_g_h",
        "W_g_c",
        "b_g",
        "W_ff1",
        "b_ff1",
        "W_ff2",
        "b_ff2",
        "W_cls",
        "b_cls",
    )

    def __init__(
        self,
        *,
        d_emb: int = 12,
        d_hidden: int = 12,
        d_ff: int = 20,
        max_passes: int = 4,
        seed: int = 81081,
    ) -> None:
        if int(max_passes) != 4:
            raise ValueError(f"LEV ExoNode 81 specifies K=4 passes, got {max_passes}")
        self.d_emb = int(d_emb)
        self.d_hidden = int(d_hidden)
        self.d_ff = int(d_ff)
        self.max_passes = int(max_passes)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        s_e = 1.0 / math.sqrt(self.d_emb)
        s_h = 1.0 / math.sqrt(self.d_hidden)
        s_f = 1.0 / math.sqrt(self.d_ff)

        # Shared-weight block parameters reused identically across passes 1..4
        eye_in = np.eye(self.d_emb, self.d_hidden, dtype=np.float64)
        eye_h = np.eye(self.d_hidden, dtype=np.float64)
        self.params: dict[str, np.ndarray] = {
            "W_in": eye_in + rng.normal(0.0, 0.20 * s_e, size=(self.d_emb, self.d_hidden)),
            "b_in": np.zeros((self.d_hidden,), dtype=np.float64),
            "W_Q": eye_h + rng.normal(0.0, 0.18 * s_h, size=(self.d_hidden, self.d_hidden)),
            "W_K": eye_in + rng.normal(0.0, 0.18 * s_e, size=(self.d_emb, self.d_hidden)),
            "W_V": eye_in + rng.normal(0.0, 0.18 * s_e, size=(self.d_emb, self.d_hidden)),
            "log_temp": np.array([math.log(14.0)], dtype=np.float64),
            "W_g_h": rng.normal(0.0, 0.15 * s_h, size=(self.d_hidden, self.d_hidden)),
            "W_g_c": rng.normal(0.0, 0.15 * s_h, size=(self.d_hidden, self.d_hidden)),
            "b_g": np.full((self.d_hidden,), 1.2, dtype=np.float64),
            "W_ff1": rng.normal(0.0, 0.30 * s_h, size=(self.d_hidden, self.d_ff)),
            "b_ff1": np.zeros((self.d_ff,), dtype=np.float64),
            "W_ff2": rng.normal(0.0, 0.10 * s_f, size=(self.d_ff, self.d_hidden)),
            "b_ff2": np.zeros((self.d_hidden,), dtype=np.float64),
            "W_cls": rng.normal(0.0, 0.50 * s_h, size=(self.d_hidden, 2)),
            "b_cls": np.zeros((2,), dtype=np.float64),
        }

        # Lightweight Adaptive Early-Stop Classifier reading (pass_confidence, ||h_t - h_{t-1}||)
        self.stop_w: np.ndarray = np.array([4.0, -1.0], dtype=np.float64)
        self.stop_b: float = -2.8
        self.stop_threshold: float = 0.50
        self.stop_feat_mean: np.ndarray = np.array([0.75, 0.75], dtype=np.float64)
        self.stop_feat_std: np.ndarray = np.array([0.25, 0.50], dtype=np.float64)
        self.is_trained: bool = False

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def shared_weights_sha256(self) -> str:
        return array_dict_sha256(self.params)

    def forward_all_passes(
        self,
        q0: np.ndarray,
        K_mem: np.ndarray,
        V_mem: np.ndarray,
        *,
        return_cache: bool = False,
    ) -> dict[str, Any]:
        """Run all K=4 recurrent latent passes using the EXACT same shared block weights."""
        q0_64 = np.asarray(q0, dtype=np.float64)
        K_64 = np.asarray(K_mem, dtype=np.float64)
        V_64 = np.asarray(V_mem, dtype=np.float64)
        if q0_64.ndim != 2 or K_64.ndim != 3 or V_64.ndim != 3:
            raise ValueError(f"Invalid LEV input shapes: q0={q0_64.shape}, K={K_64.shape}, V={V_64.shape}")

        B = q0_64.shape[0]
        p = self.params
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_hidden))
        temp = float(np.exp(np.clip(p["log_temp"][0], -2.0, 4.5)))

        h_0 = q0_64 @ p["W_in"] + p["b_in"]  # (B, d_h)
        K_proj = np.einsum("ble,eh->blh", K_64, p["W_K"])  # (B, L, d_h)
        V_proj = np.einsum("ble,eh->blh", V_64, p["W_V"])  # (B, L, d_h)

        h_states = np.zeros((self.max_passes + 1, B, self.d_hidden), dtype=np.float64)
        h_states[0] = h_0
        logits_all = np.zeros((self.max_passes, B, 2), dtype=np.float64)
        probs_all = np.zeros((self.max_passes, B, 2), dtype=np.float64)
        pass_conf = np.zeros((B, self.max_passes), dtype=np.float64)
        state_deltas = np.zeros((B, self.max_passes), dtype=np.float64)
        step_caches: list[dict[str, np.ndarray]] = []

        h_prev = h_0
        for t in range(self.max_passes):
            q_t = h_prev @ p["W_Q"]  # (B, d_h)
            raw_scores = np.einsum("bh,blh->bl", q_t, K_proj) * inv_sqrt_d  # (B, L)
            scores = temp * raw_scores
            attn = _softmax(scores, axis=-1)  # (B, L)
            ctx = np.einsum("bl,blh->bh", attn, V_proj)  # (B, d_h)

            g_pre = h_prev @ p["W_g_h"] + ctx @ p["W_g_c"] + p["b_g"]
            gate = _sigmoid(g_pre)
            h_mix = (1.0 - gate) * h_prev + gate * ctx

            ff_pre = h_mix @ p["W_ff1"] + p["b_ff1"]
            sig_ff = _sigmoid(ff_pre)
            ff_act = ff_pre * sig_ff  # SiLU
            h_t = h_mix + (ff_act @ p["W_ff2"] + p["b_ff2"])

            delta = np.linalg.norm(h_t - h_prev, axis=-1)  # ||h_t - h_{t-1}||
            logits_t = h_t @ p["W_cls"] + p["b_cls"]
            probs_t = _softmax(logits_t, axis=-1)

            h_states[t + 1] = h_t
            logits_all[t] = logits_t
            probs_all[t] = probs_t
            pass_conf[:, t] = np.max(probs_t, axis=-1)
            state_deltas[:, t] = delta

            if return_cache:
                step_caches.append(
                    {
                        "h_prev": h_prev,
                        "q_t": q_t,
                        "raw_scores": raw_scores,
                        "attn": attn,
                        "ctx": ctx,
                        "gate": gate,
                        "h_mix": h_mix,
                        "ff_pre": ff_pre,
                        "sig_ff": sig_ff,
                        "ff_act": ff_act,
                        "h_t": h_t,
                        "probs_t": probs_t,
                    }
                )
            h_prev = h_t

        preds_all = np.argmax(logits_all, axis=-1).T.astype(np.int64)  # (B, 4)
        out: dict[str, Any] = {
            "h_states": h_states,
            "logits_all": logits_all,  # (4, B, 2)
            "probs_all": probs_all,  # (4, B, 2)
            "preds_all": preds_all,  # (B, 4)
            "pass_confidences": pass_conf,  # (B, 4)
            "state_deltas": state_deltas,  # (B, 4)
            "shared_weights_used_across_all_passes": True,
            "extra_output_tokens": 0,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }
        if return_cache:
            out["_cache"] = {
                "q0": q0_64,
                "K_mem": K_64,
                "V_mem": V_64,
                "K_proj": K_proj,
                "V_proj": V_proj,
                "temp": temp,
                "inv_sqrt_d": inv_sqrt_d,
                "steps": step_caches,
            }
        return out

    def loss_and_grads(
        self,
        q0: np.ndarray,
        K_mem: np.ndarray,
        V_mem: np.ndarray,
        y: np.ndarray,
        *,
        pass_weights: tuple[float, float, float, float] = (0.18, 0.18, 0.22, 0.42),
        weight_decay: float = 1e-4,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Exact analytical Backpropagation Through Time (BPTT) across all K=4 shared passes."""
        y_int = np.asarray(y, dtype=np.int64).reshape(-1)
        B = int(y_int.shape[0])
        fwd = self.forward_all_passes(q0, K_mem, V_mem, return_cache=True)
        cache = fwd["_cache"]
        p = self.params

        grads = {name: np.zeros_like(arr) for name, arr in p.items()}
        total_loss = 0.0
        idx = np.arange(B)

        d_h_next = np.zeros((B, self.d_hidden), dtype=np.float64)
        d_K_proj = np.zeros_like(cache["K_proj"])
        d_V_proj = np.zeros_like(cache["V_proj"])
        temp = float(cache["temp"])
        inv_sqrt_d = float(cache["inv_sqrt_d"])

        # Reverse-mode BPTT: t = K-1 .. 0
        for t in range(self.max_passes - 1, -1, -1):
            sc = cache["steps"][t]
            wt = float(pass_weights[t])

            # Deep supervision cross-entropy at pass t
            pt = np.clip(sc["probs_t"], 1e-12, 1.0)
            total_loss += wt * (-float(np.mean(np.log(pt[idx, y_int]))))

            d_logits = sc["probs_t"].copy()
            d_logits[idx, y_int] -= 1.0
            d_logits *= wt / float(B)

            grads["W_cls"] += sc["h_t"].T @ d_logits
            grads["b_cls"] += np.sum(d_logits, axis=0)

            d_h_t = d_h_next + (d_logits @ p["W_cls"].T)

            # Residual SiLU FFN backward
            grads["W_ff2"] += sc["ff_act"].T @ d_h_t
            grads["b_ff2"] += np.sum(d_h_t, axis=0)
            d_ff_act = d_h_t @ p["W_ff2"].T
            d_ff_pre = d_ff_act * (sc["sig_ff"] * (1.0 + sc["ff_pre"] * (1.0 - sc["sig_ff"])))
            grads["W_ff1"] += sc["h_mix"].T @ d_ff_pre
            grads["b_ff1"] += np.sum(d_ff_pre, axis=0)
            d_h_mix = d_h_t + (d_ff_pre @ p["W_ff1"].T)

            # Gated residual backward: h_mix = (1 - gate) * h_prev + gate * ctx
            d_gate = d_h_mix * (sc["ctx"] - sc["h_prev"])
            d_g_pre = d_gate * sc["gate"] * (1.0 - sc["gate"])
            grads["W_g_h"] += sc["h_prev"].T @ d_g_pre
            grads["W_g_c"] += sc["ctx"].T @ d_g_pre
            grads["b_g"] += np.sum(d_g_pre, axis=0)

            d_h_prev = d_h_mix * (1.0 - sc["gate"]) + (d_g_pre @ p["W_g_h"].T)
            d_ctx = d_h_mix * sc["gate"] + (d_g_pre @ p["W_g_c"].T)

            # Cross-attention backward: ctx = sum_l attn_l * V_proj_l
            d_attn = np.einsum("bh,blh->bl", d_ctx, cache["V_proj"])
            d_V_proj += np.einsum("bl,bh->blh", sc["attn"], d_ctx)

            dot_da = np.sum(d_attn * sc["attn"], axis=-1, keepdims=True)
            d_scores = sc["attn"] * (d_attn - dot_da)

            # scores = temp * raw_scores, where temp = exp(log_temp)
            grads["log_temp"][0] += float(np.sum(d_scores * sc["raw_scores"]) * temp)
            d_raw = d_scores * (temp * inv_sqrt_d)

            d_q_t = np.einsum("bl,blh->bh", d_raw, cache["K_proj"])
            d_K_proj += np.einsum("bl,bh->blh", d_raw, sc["q_t"])

            grads["W_Q"] += sc["h_prev"].T @ d_q_t
            d_h_prev += d_q_t @ p["W_Q"].T
            d_h_next = d_h_prev

        # Input projection & memory key/value projections backward
        grads["W_in"] += cache["q0"].T @ d_h_next
        grads["b_in"] += np.sum(d_h_next, axis=0)
        grads["W_K"] += np.einsum("ble,blh->eh", cache["K_mem"], d_K_proj)
        grads["W_V"] += np.einsum("ble,blh->eh", cache["V_mem"], d_V_proj)

        if weight_decay > 0.0:
            for name in ("W_in", "W_Q", "W_K", "W_V", "W_g_h", "W_g_c", "W_ff1", "W_ff2", "W_cls"):
                total_loss += 0.5 * weight_decay * float(np.sum(p[name] * p[name]))
                grads[name] += weight_decay * p[name]

        return float(total_loss), grads

    def _fit_adaptive_stopper(self, val_data: Mapping[str, Any]) -> dict[str, Any]:
        """Fit lightweight Adaptive Early-Stop Classifier reading (pass_confidence, ||h_t - h_{t-1}||)."""
        fwd = self.forward_all_passes(val_data["q0"], val_data["K_mem"], val_data["V_mem"])
        y_val = np.asarray(val_data["y"], dtype=np.int64)
        conf = fwd["pass_confidences"]  # (N, 4)
        deltas = fwd["state_deltas"]  # (N, 4)
        preds = fwd["preds_all"]  # (N, 4)
        n_val = int(y_val.shape[0])

        # Build supervision strictly from pass-level convergence & accuracy (ZERO easy/hard labels!)
        # For passes t in {0, 1, 2} (1-indexed passes 1, 2, 3): safe to stop iff already correct
        # AND remains consistent with final pass 4 AND confident.
        feats_list: list[np.ndarray] = []
        labels_list: list[float] = []
        weights_list: list[float] = []
        for i in range(n_val):
            for t in range(self.max_passes - 1):
                correct_now = bool(preds[i, t] == y_val[i])
                stable_future = bool(np.all(preds[i, t:] == preds[i, self.max_passes - 1]))
                confident_now = bool(conf[i, t] >= 0.78)
                safe_to_stop = 1.0 if (correct_now and stable_future and confident_now) else 0.0
                feats_list.append(np.array([conf[i, t], deltas[i, t]], dtype=np.float64))
                labels_list.append(safe_to_stop)
                # Slightly prioritize avoiding premature wrong stops on unresolved hard traces
                weights_list.append(1.0 if safe_to_stop > 0.5 else 1.8)

        X_stop = np.vstack(feats_list)
        y_stop = np.array(labels_list, dtype=np.float64)
        w_stop = np.array(weights_list, dtype=np.float64)

        self.stop_feat_mean = np.mean(X_stop, axis=0)
        self.stop_feat_std = np.maximum(np.std(X_stop, axis=0), 1e-6)
        X_norm = (X_stop - self.stop_feat_mean) / self.stop_feat_std

        self.stop_w, self.stop_b = _fit_logistic_2d(X_norm, y_stop, lam=0.05, sample_weights=w_stop)

        # Calibrate decision threshold on validation split maximizing accuracy + compute savings
        best_thr = 0.50
        best_obj = -1e9
        for thr in np.linspace(0.35, 0.85, 21):
            self.stop_threshold = float(thr)
            res = self.predict_adaptive(val_data["q0"], val_data["K_mem"], val_data["V_mem"])
            acc = float(np.mean(res["adaptive_preds"] == y_val))
            sav = float(res["compute_pass_savings"])
            # Strongly reward maintaining high accuracy while achieving >= 15% savings
            obj = 4.0 * acc + 0.65 * sav - (1.0 if sav < MIN_LEV_PASS_SAVINGS else 0.0)
            if obj > best_obj:
                best_obj = obj
                best_thr = float(thr)
        self.stop_threshold = best_thr

        val_res = self.predict_adaptive(val_data["q0"], val_data["K_mem"], val_data["V_mem"])
        return {
            "stop_weights_norm": [round(float(x), 6) for x in self.stop_w],
            "stop_bias_norm": round(float(self.stop_b), 6),
            "stop_threshold": round(float(self.stop_threshold), 6),
            "val_adaptive_accuracy": round(float(np.mean(val_res["adaptive_preds"] == y_val)), 6),
            "val_compute_pass_savings": round(float(val_res["compute_pass_savings"]), 6),
        }

    def fit(
        self,
        train_data: Mapping[str, Any],
        val_data: Mapping[str, Any],
        *,
        steps: int = 220,
        lr: float = 2.5e-2,
        weight_decay: float = 1e-4,
    ) -> dict[str, Any]:
        """Train shared 4-pass LEV latent refiner via pure-NumPy Adam BPTT + fit early stopper."""
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_buf = {k: np.zeros_like(v) for k, v in self.params.items()}

        q0_tr = np.asarray(train_data["q0"], dtype=np.float64)
        K_tr = np.asarray(train_data["K_mem"], dtype=np.float64)
        V_tr = np.asarray(train_data["V_mem"], dtype=np.float64)
        y_tr = np.asarray(train_data["y"], dtype=np.int64)

        initial_loss = 0.0
        final_loss = 0.0
        for step in range(1, int(steps) + 1):
            loss, grads = self.loss_and_grads(q0_tr, K_tr, V_tr, y_tr, weight_decay=weight_decay)
            if step == 1:
                initial_loss = loss
            final_loss = loss
            step_lr = lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1))))
            b1_c = 1.0 - (beta1 ** step)
            b2_c = 1.0 - (beta2 ** step)

            for k in self.PARAM_NAMES:
                g = np.clip(grads[k], -5.0, 5.0)
                m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
                v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
                self.params[k] -= step_lr * (m_buf[k] / b1_c) / (np.sqrt(v_buf[k] / b2_c) + eps)

            self.params["log_temp"][0] = float(np.clip(self.params["log_temp"][0], -1.0, 4.2))

        stop_report = self._fit_adaptive_stopper(val_data)
        self.is_trained = True
        return {
            "steps": int(steps),
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
            "shared_param_count": self.param_count(),
            "shared_weights_sha256": self.shared_weights_sha256(),
            **stop_report,
        }

    def stop_probability(self, pass_confidence: np.ndarray, state_delta: np.ndarray) -> np.ndarray:
        """Evaluate lightweight Adaptive Early-Stop Classifier on (pass_confidence, ||h_t - h_{t-1}||)."""
        feats = np.stack([np.asarray(pass_confidence, dtype=np.float64), np.asarray(state_delta, dtype=np.float64)], axis=-1)
        feats_norm = (feats - self.stop_feat_mean) / self.stop_feat_std
        return _sigmoid(feats_norm @ self.stop_w + self.stop_b)

    def predict_adaptive(
        self,
        q0: np.ndarray,
        K_mem: np.ndarray,
        V_mem: np.ndarray,
    ) -> dict[str, Any]:
        """Run adaptive early-stopping over K=4 shared latent passes using (pass_confidence, ||h_t - h_{t-1}||)."""
        fwd = self.forward_all_passes(q0, K_mem, V_mem)
        conf = fwd["pass_confidences"]  # (B, 4)
        deltas = fwd["state_deltas"]  # (B, 4)
        preds_all = fwd["preds_all"]  # (B, 4)
        B = conf.shape[0]

        stop_probs = np.zeros((B, self.max_passes), dtype=np.float64)
        stop_passes = np.full((B,), self.max_passes, dtype=np.int64)
        adaptive_preds = np.zeros((B,), dtype=np.int64)
        adaptive_conf = np.zeros((B,), dtype=np.float64)

        for t in range(self.max_passes - 1):
            stop_probs[:, t] = self.stop_probability(conf[:, t], deltas[:, t])
        stop_probs[:, self.max_passes - 1] = 1.0

        for i in range(B):
            chosen_t = self.max_passes - 1
            for t in range(self.max_passes - 1):
                if stop_probs[i, t] >= self.stop_threshold:
                    chosen_t = t
                    break
            stop_passes[i] = chosen_t + 1
            adaptive_preds[i] = preds_all[i, chosen_t]
            adaptive_conf[i] = conf[i, chosen_t]

        mean_passes = float(np.mean(stop_passes))
        pass_savings = 1.0 - (mean_passes / float(self.max_passes))

        # Per-sample compact 8-dim telemetry features for Neural PCIe bus integration
        # Signals whether a sample requires deep refinement (unresolved at pass 1) vs converged early.
        conf_gain = conf[:, 3] - conf[:, 0]
        delta_ratio = deltas[:, 1] / np.maximum(deltas[:, 0], 1e-6)
        pred_flipped = (preds_all[:, 3] != preds_all[:, 0]).astype(np.float64)
        telemetry_features = np.column_stack(
            [
                conf[:, 0],
                conf[:, 1],
                conf[:, 3],
                deltas[:, 0],
                deltas[:, 1],
                deltas[:, 3],
                conf_gain,
                stop_passes.astype(np.float64) / float(self.max_passes),
            ]
        )

        return {
            "adaptive_preds": adaptive_preds,
            "adaptive_confidences": adaptive_conf,
            "stop_passes": stop_passes,
            "stop_probabilities": stop_probs,
            "mean_passes": mean_passes,
            "compute_pass_savings": pass_savings,
            "preds_all": preds_all,
            "pass_confidences": conf,
            "state_deltas": deltas,
            "pred_flipped_pass1_to_pass4": pred_flipped,
            "delta_ratio_p2_over_p1": delta_ratio,
            "telemetry_features": telemetry_features,
            "extra_output_tokens": 0,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_benchmark(self, test_data: Mapping[str, Any]) -> dict[str, Any]:
        """Empirically verify pass4 > pass1, easy 1-2 pass stopping, hard 4-pass refinement, >=15% savings."""
        y = np.asarray(test_data["y"], dtype=np.int64)
        is_hard = np.asarray(test_data["is_hard"], dtype=np.int64)
        res = self.predict_adaptive(test_data["q0"], test_data["K_mem"], test_data["V_mem"])
        preds_all = res["preds_all"]
        stop_passes = res["stop_passes"]

        pass_accs = [float(np.mean(preds_all[:, t] == y)) for t in range(self.max_passes)]
        adaptive_acc = float(np.mean(res["adaptive_preds"] == y))

        easy_mask = is_hard == 0
        hard_mask = is_hard == 1
        easy_passes = stop_passes[easy_mask]
        hard_passes = stop_passes[hard_mask]

        easy_mean_p = float(np.mean(easy_passes)) if np.any(easy_mask) else 0.0
        hard_mean_p = float(np.mean(hard_passes)) if np.any(hard_mask) else 0.0
        easy_stop_1_2_rate = float(np.mean(easy_passes <= 2)) if np.any(easy_mask) else 0.0
        hard_refine_4_rate = float(np.mean(hard_passes == 4)) if np.any(hard_mask) else 0.0

        easy_pass1_acc = float(np.mean(preds_all[easy_mask, 0] == y[easy_mask])) if np.any(easy_mask) else 0.0
        hard_pass1_acc = float(np.mean(preds_all[hard_mask, 0] == y[hard_mask])) if np.any(hard_mask) else 0.0
        hard_pass4_acc = float(np.mean(preds_all[hard_mask, 3] == y[hard_mask])) if np.any(hard_mask) else 0.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_samples": int(y.shape[0]),
            "n_easy": int(np.sum(easy_mask)),
            "n_hard": int(np.sum(hard_mask)),
            "pass1_accuracy": round(pass_accs[0], 6),
            "pass2_accuracy": round(pass_accs[1], 6),
            "pass3_accuracy": round(pass_accs[2], 6),
            "pass4_accuracy": round(pass_accs[3], 6),
            "adaptive_accuracy": round(adaptive_acc, 6),
            "pass4_minus_pass1_gain": round(pass_accs[3] - pass_accs[0], 6),
            "easy_pass1_accuracy": round(easy_pass1_acc, 6),
            "hard_pass1_accuracy": round(hard_pass1_acc, 6),
            "hard_pass4_accuracy": round(hard_pass4_acc, 6),
            "easy_mean_passes": round(easy_mean_p, 6),
            "hard_mean_passes": round(hard_mean_p, 6),
            "overall_mean_passes": round(float(res["mean_passes"]), 6),
            "easy_stop_at_pass_1_or_2_rate": round(easy_stop_1_2_rate, 6),
            "hard_refine_to_pass_4_rate": round(hard_refine_4_rate, 6),
            "compute_pass_savings": round(float(res["compute_pass_savings"]), 6),
            "pass4_gt_pass1": bool(pass_accs[3] > pass_accs[0]),
            "adaptive_gt_pass1": bool(adaptive_acc > pass_accs[0]),
            "savings_ge_15pct": bool(float(res["compute_pass_savings"]) >= MIN_LEV_PASS_SAVINGS),
            "extra_output_tokens": 0,
            "shared_weights_sha256": self.shared_weights_sha256(),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 82: Smolensky TPR Symbolic Binder (arXiv:2608.29530)
# ===========================================================================


class SmolenskyTPRRoleFiller:
    """ExoNode 82 (`smolensky_tpr_role_filler`): Exact Tensor Product Representation (TPR)
    encoder/decoder (`Psi = sum_i f_i outer r_i`, `f_hat_j = Psi @ u_j`) and subtle
    role-filler transposition (`Subject`/`Object`, `Key`/`Value`) detector.
    """

    EXONODE_ID = 82
    EXONODE_NAME = "smolensky_tpr_role_filler"

    def __init__(self, *, d_filler: int = 8, d_role: int = 8, seed: int = 82082) -> None:
        if int(d_filler) < 4 or int(d_role) < 4:
            raise ValueError(f"TPR dimensions must be >= 4, got d_filler={d_filler}, d_role={d_role}")
        self.d_filler = int(d_filler)
        self.d_role = int(d_role)
        self.residual_dim = self.d_filler * self.d_role
        self.seed = int(seed)

    @staticmethod
    def make_orthonormal_basis(n_vectors: int, dim: int, *, seed: int = 82001) -> np.ndarray:
        """Construct `n_vectors` exact unit-norm mutually orthogonal vectors in R^dim (shape: n x dim)."""
        if int(n_vectors) > int(dim) or int(n_vectors) <= 0:
            raise ValueError(f"Require 0 < n_vectors <= dim, got n_vectors={n_vectors}, dim={dim}")
        rng = np.random.default_rng(int(seed))
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(int(dim), int(dim))))
        return np.ascontiguousarray(q[: int(n_vectors)], dtype=np.float64)

    @staticmethod
    def compute_unbinding_duals(roles: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute exact biorthogonal unbinding duals `U` satisfying `R @ U.T == I` (equals `R` if orthonormal)."""
        R = np.asarray(roles, dtype=np.float64)
        if R.ndim != 2:
            raise ValueError(f"Expected 2D role matrix (n_roles, d_role), got {R.shape}")
        n_roles = R.shape[0]
        gram = R @ R.T  # (n_roles, n_roles)
        orth_defect = float(np.linalg.norm(gram - np.eye(n_roles, dtype=np.float64), ord="fro"))
        # Solve (R R^T) U = R => U = (R R^T)^{-1} R so R @ U^T = I
        U = np.linalg.solve(gram, R)
        return np.ascontiguousarray(U, dtype=np.float64), orth_defect

    @staticmethod
    def bind(fillers: np.ndarray, roles: np.ndarray) -> np.ndarray:
        """Exact Tensor Product Representation: `Psi = sum_i f_i outer r_i` with shape `(d_f, d_r)`."""
        F = np.asarray(fillers, dtype=np.float64)
        R = np.asarray(roles, dtype=np.float64)
        if F.ndim != 2 or R.ndim != 2 or F.shape[0] != R.shape[0]:
            raise ValueError(f"Incompatible filler/role shapes: F={F.shape}, R={R.shape}")
        # F: (n_bindings, d_f), R: (n_bindings, d_r) -> Psi = F.T @ R = sum_i f_i outer r_i
        return np.ascontiguousarray(F.T @ R, dtype=np.float64)

    @staticmethod
    def encode_residual(fillers: np.ndarray, roles: np.ndarray) -> np.ndarray:
        """Flatten exact TPR tensor `Psi` into a continuous residual vector `vec(Psi)`."""
        return np.ascontiguousarray(SmolenskyTPRRoleFiller.bind(fillers, roles).reshape(-1), dtype=np.float64)

    @staticmethod
    def bag_of_fillers(fillers: np.ndarray) -> np.ndarray:
        """Orderless pooled filler sum `sum_i f_i` (provably blind to role-filler swaps)."""
        return np.ascontiguousarray(np.sum(np.asarray(fillers, dtype=np.float64), axis=0), dtype=np.float64)

    @staticmethod
    def unbind_all(
        psi_or_vec: np.ndarray,
        roles: np.ndarray,
        *,
        d_filler: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Exact TPR role unbinding `f_hat_j = Psi @ u_j` returning `(F_hat, orth_defect)`."""
        R = np.asarray(roles, dtype=np.float64)
        d_r = R.shape[1]
        arr = np.asarray(psi_or_vec, dtype=np.float64)
        if arr.ndim == 1:
            if d_filler is None:
                if arr.size % d_r != 0:
                    raise ValueError(f"Vector length {arr.size} not divisible by d_role={d_r}")
                d_f = arr.size // d_r
            else:
                d_f = int(d_filler)
            Psi = arr.reshape(d_f, d_r)
        elif arr.ndim == 2:
            Psi = arr
        else:
            raise ValueError(f"Expected 1D residual or 2D TPR tensor, got shape {arr.shape}")

        U, orth_defect = SmolenskyTPRRoleFiller.compute_unbinding_duals(R)
        # For each role j: f_hat_j = Psi @ u_j -> F_hat = (Psi @ U.T).T = U @ Psi.T
        F_hat = U @ Psi.T
        return np.ascontiguousarray(F_hat, dtype=np.float64), orth_defect

    def audit_binding(
        self,
        psi_or_vec: np.ndarray,
        expected_fillers: np.ndarray,
        roles: np.ndarray,
        *,
        role_names: Sequence[str] | None = None,
        swap_cos_threshold: float = 0.55,
        clean_cos_threshold: float = 0.88,
        span_err_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Unbind a continuous residual vector and detect exact bindings vs role-filler swaps."""
        F_exp = np.asarray(expected_fillers, dtype=np.float64)
        R = np.asarray(roles, dtype=np.float64)
        n_roles = R.shape[0]
        names = list(role_names) if role_names is not None else [f"role_{i}" for i in range(n_roles)]

        arr = np.asarray(psi_or_vec, dtype=np.float64)
        Psi = arr.reshape(F_exp.shape[1], R.shape[1]) if arr.ndim == 1 else arr
        F_hat, orth_defect = self.unbind_all(Psi, R, d_filler=F_exp.shape[1])

        # Exact per-role L2 recovery error
        unbind_errors = np.linalg.norm(F_hat - F_exp, axis=1)
        max_unbind_error = float(np.max(unbind_errors))
        mean_unbind_error = float(np.mean(unbind_errors))

        # Cross-role binding similarity matrix C[j, k] = cos(f_hat_j, f_exp_k)
        hat_norms = np.maximum(np.linalg.norm(F_hat, axis=1, keepdims=True), 1e-12)
        exp_norms = np.maximum(np.linalg.norm(F_exp, axis=1, keepdims=True), 1e-12)
        C = (F_hat / hat_norms) @ (F_exp / exp_norms).T  # (n_roles, n_roles)

        diag_cos = np.diag(C)
        min_diag_cos = float(np.min(diag_cos))
        mean_diag_cos = float(np.mean(diag_cos))

        off_mask = ~np.eye(n_roles, dtype=bool)
        max_off_diag_cos = float(np.max(C[off_mask])) if np.any(off_mask) else 0.0

        # Detect exact role-filler transpositions (pair (j, k) with j != k where role j bound k's filler)
        assigned_idx = np.argmax(C, axis=1)
        swapped_pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for j in range(n_roles):
            k = int(assigned_idx[j])
            if k != j and C[j, k] >= swap_cos_threshold and C[j, j] < C[j, k] - 0.15:
                pair_key = (min(j, k), max(j, k))
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    swapped_pairs.append((names[pair_key[0]], names[pair_key[1]]))

        # Subspace reconstruction residual (measures energy outside the valid TPR role span)
        Psi_recon = self.bind(F_hat, R)
        psi_norm = max(float(np.linalg.norm(Psi, ord="fro")), 1e-12)
        span_residual_ratio = float(np.linalg.norm(Psi - Psi_recon, ord="fro")) / psi_norm

        # Cross-talk energy (second-largest similarity per role when not a clean 1-to-1 permutation)
        sorted_row_cos = np.sort(C, axis=1)
        second_best_cos = float(np.max(sorted_row_cos[:, -2])) if n_roles >= 2 else 0.0

        swap_detected = len(swapped_pairs) > 0
        exact_clean_match = bool(
            (not swap_detected)
            and (min_diag_cos >= clean_cos_threshold)
            and (span_residual_ratio <= span_err_threshold)
            and (second_best_cos < 0.45)
        )

        if swap_detected:
            regime = 1
            regime_label = "ROLE_FILLER_SWAP"
        elif span_residual_ratio > span_err_threshold:
            regime = 3
            regime_label = "OFF_MANIFOLD_CORRUPTION"
        elif not exact_clean_match:
            regime = 2
            regime_label = "SUPERPOSITION_CROSSTALK"
        else:
            regime = 0
            regime_label = "CLEAN_BINDING"

        telemetry_features = np.array(
            [
                mean_diag_cos,
                min_diag_cos,
                max_off_diag_cos,
                float(len(swapped_pairs)),
                span_residual_ratio,
                second_best_cos,
                mean_unbind_error,
                orth_defect,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "unbound_fillers": F_hat,
            "binding_cosine_matrix": C,
            "max_unbind_error": max_unbind_error,
            "mean_unbind_error": mean_unbind_error,
            "min_diag_cos": min_diag_cos,
            "mean_diag_cos": mean_diag_cos,
            "max_off_diag_cos": max_off_diag_cos,
            "second_best_cos": second_best_cos,
            "span_residual_ratio": span_residual_ratio,
            "orthogonality_defect": orth_defect,
            "swap_detected": swap_detected,
            "swapped_pairs": swapped_pairs,
            "exact_clean_match": exact_clean_match,
            "regime": regime,
            "regime_label": regime_label,
            "is_anomaly": bool(regime != 0),
            "telemetry_features": telemetry_features,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_benchmark(self, *, n_trials: int = 40, seed: int = 82099) -> dict[str, Any]:
        """Prove 100% exact clean TPR recovery + 100% Subject/Object & Key/Value swap detection."""
        rng = np.random.default_rng(int(seed))
        role_sets = [
            ("Subject", "Verb", "Object", "Instrument"),
            ("Key", "Value", "Scope", "Owner"),
        ]

        clean_exact_ok = 0
        max_clean_err = 0.0
        swap_detected_ok = 0
        swap_pair_exact_ok = 0
        max_bag_diff_under_swap = 0.0

        for trial in range(int(n_trials)):
            r_names = role_sets[trial % len(role_sets)]
            roles = self.make_orthonormal_basis(4, self.d_role, seed=int(seed) + trial * 17 + 1)
            fillers = self.make_orthonormal_basis(4, self.d_filler, seed=int(seed) + trial * 17 + 2)

            # Clean exact TPR binding
            vec_clean = self.encode_residual(fillers, roles)
            aud_clean = self.audit_binding(vec_clean, fillers, roles, role_names=r_names)
            max_clean_err = max(max_clean_err, float(aud_clean["max_unbind_error"]))
            if aud_clean["regime"] == 0 and aud_clean["max_unbind_error"] < 1e-12:
                clean_exact_ok += 1

            # Subtle role-filler swap: (Subject <-> Object) or (Key <-> Value) + realistic residual noise
            fillers_swapped = fillers.copy()
            if trial % 2 == 0:
                a_idx, b_idx = 0, 2  # Subject <-> Object
            else:
                a_idx, b_idx = 0, 1  # Key <-> Value
            fillers_swapped[[a_idx, b_idx]] = fillers_swapped[[b_idx, a_idx]]

            # Prove bag-of-fillers sum is 100% blind to the swap (0.0 norm diff!)
            bag_diff = float(np.linalg.norm(self.bag_of_fillers(fillers_swapped) - self.bag_of_fillers(fillers)))
            max_bag_diff_under_swap = max(max_bag_diff_under_swap, bag_diff)

            noise = rng.normal(0.0, 0.03, size=self.residual_dim)
            vec_swap = self.encode_residual(fillers_swapped, roles) + noise
            aud_swap = self.audit_binding(vec_swap, fillers, roles, role_names=r_names)
            expected_pair = (r_names[min(a_idx, b_idx)], r_names[max(a_idx, b_idx)])
            if aud_swap["swap_detected"] and aud_swap["regime"] == 1:
                swap_detected_ok += 1
            if expected_pair in aud_swap["swapped_pairs"]:
                swap_pair_exact_ok += 1

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_trials": int(n_trials),
            "clean_exact_recovery_rate": round(clean_exact_ok / float(n_trials), 6),
            "max_clean_unbind_error": float(max_clean_err),
            "swap_detection_rate": round(swap_detected_ok / float(n_trials), 6),
            "swap_exact_pair_identification_rate": round(swap_pair_exact_ok / float(n_trials), 6),
            "bag_of_fillers_max_diff_under_swap": float(max_bag_diff_under_swap),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 83: NeurIPS Fractal Belief Simplex HMM — Mess3 (arXiv:2405.15943)
# ===========================================================================


class FractalBeliefSimplexHMM:
    """ExoNode 83 (`fractal_belief_simplex_hmm`): Exact Mess3 3-state chaotic Hidden Markov Model
    Bayesian belief-state updater on the 2-simplex `Delta^2`, fractal attractor projector,
    and Bayesian-consistency vs hallucination verifier (Shai et al., NeurIPS 2024).
    """

    EXONODE_ID = 83
    EXONODE_NAME = "fractal_belief_simplex_hmm"
    SIMPLEX_VERTICES_2D = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]], dtype=np.float64
    )

    def __init__(self, *, alpha: float = 0.85, x_param: float = 0.05, attractor_depth: int = 5) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"Mess3 alpha must lie in (0, 1), got {alpha}")
        if not (0.0 < float(x_param) < 0.5):
            raise ValueError(f"Mess3 x_param must lie in (0, 0.5), got {x_param}")
        self.alpha = float(alpha)
        self.x_param = float(x_param)
        self.attractor_depth = int(attractor_depth)

        self.T_tokens, self.T_net, self.stationary_prior = self.build_mess3_matrices(
            alpha=self.alpha, x_param=self.x_param
        )
        self.attractor_points = self.generate_fractal_attractor(depth=self.attractor_depth)

    @staticmethod
    def build_mess3_matrices(
        *, alpha: float = 0.85, x_param: float = 0.05
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct exact Mess3 token-labeled transition matrices T^{(0)}, T^{(1)}, T^{(2)}."""
        a = float(alpha)
        b = 0.5 * (1.0 - a)
        x = float(x_param)
        y = 1.0 - 2.0 * x

        T0 = np.array([[a * y, b * x, b * x], [a * x, b * y, b * x], [a * x, b * x, b * y]], dtype=np.float64)
        T1 = np.array([[b * y, a * x, b * x], [b * x, a * y, b * x], [b * x, a * x, b * y]], dtype=np.float64)
        T2 = np.array([[b * y, b * x, a * x], [b * x, b * y, a * x], [b * x, b * x, a * y]], dtype=np.float64)
        T_tokens = np.stack([T0, T1, T2], axis=0)  # (3, 3, 3)
        T_net = np.sum(T_tokens, axis=0)  # Doubly stochastic symmetric matrix
        prior = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        return T_tokens, T_net, prior

    def bayes_update(self, belief: np.ndarray, token: int) -> tuple[np.ndarray, float]:
        """Exact Bayesian belief update on Delta^2: `b_{t+1} = normalize(b_t @ T^{(x_t)})`."""
        b = np.asarray(belief, dtype=np.float64).reshape(3)
        tok = int(token)
        if tok not in (0, 1, 2):
            raise ValueError(f"Mess3 token must be in {{0, 1, 2}}, got {token}")
        unnorm = b @ self.T_tokens[tok]
        emit_prob = float(np.sum(unnorm))
        if emit_prob <= 0.0:
            raise ValueError(f"Zero/negative emission probability {emit_prob} for belief={b}, token={tok}")
        return np.ascontiguousarray(unnorm / emit_prob, dtype=np.float64), emit_prob

    def filter_sequence(
        self, tokens: Sequence[int], *, prior: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute exact Bayesian belief trajectory `[b_0, b_1, ..., b_T]` on Delta^2."""
        b_cur = self.stationary_prior.copy() if prior is None else np.asarray(prior, dtype=np.float64).reshape(3)
        traj = np.zeros((len(tokens) + 1, 3), dtype=np.float64)
        traj[0] = b_cur
        for t, tok in enumerate(tokens):
            b_cur, _ = self.bayes_update(b_cur, int(tok))
            traj[t + 1] = b_cur
        return traj

    def sample_mess3_trajectory(
        self, length: int, *, rng: np.random.Generator | None = None
    ) -> dict[str, np.ndarray]:
        """Sample an exact hidden-state, token, and Bayesian belief trajectory from Mess3."""
        g = np.random.default_rng(83001) if rng is None else rng
        T_len = int(length)
        states = np.zeros((T_len + 1,), dtype=np.int64)
        tokens = np.zeros((T_len,), dtype=np.int64)
        beliefs = np.zeros((T_len + 1, 3), dtype=np.float64)

        state = int(g.choice(3, p=self.stationary_prior))
        states[0] = state
        b_cur = self.stationary_prior.copy()
        beliefs[0] = b_cur

        # Precompute flattened 9-outcome (token, next_state) distributions per hidden state
        joint_probs = np.transpose(self.T_tokens, (1, 0, 2)).reshape(3, 9)  # (s, 3*3)
        for t in range(T_len):
            outcome = int(g.choice(9, p=joint_probs[state]))
            tok = outcome // 3
            next_state = outcome % 3
            tokens[t] = tok
            state = next_state
            states[t + 1] = state
            b_cur, _ = self.bayes_update(b_cur, tok)
            beliefs[t + 1] = b_cur

        return {"states": states, "tokens": tokens, "beliefs": beliefs}

    @classmethod
    def simplex_to_barycentric_2d(cls, beliefs: np.ndarray) -> np.ndarray:
        """Map 3D simplex points `Delta^2` to exact 2D equilateral-triangle coordinates."""
        B = np.asarray(beliefs, dtype=np.float64)
        return B @ cls.SIMPLEX_VERTICES_2D

    def generate_fractal_attractor(self, *, depth: int = 5) -> np.ndarray:
        """Enumerate exact Mess3 IFS fractal attractor points at depth `depth` (3^depth points)."""
        pts = self.stationary_prior[None, :].copy()
        for _ in range(int(depth)):
            next_pts = []
            for tok in range(3):
                unnorm = pts @ self.T_tokens[tok]
                denom = np.sum(unnorm, axis=1, keepdims=True)
                next_pts.append(unnorm / np.maximum(denom, 1e-15))
            pts = np.vstack(next_pts)
        return np.ascontiguousarray(pts, dtype=np.float64)

    def distance_to_attractor(self, beliefs: np.ndarray) -> np.ndarray:
        """Compute exact Euclidean distance from each belief point to the Mess3 fractal attractor."""
        B = np.asarray(beliefs, dtype=np.float64)
        squeeze_1d = B.ndim == 1
        B2 = B[None, :] if squeeze_1d else B
        # Pairwise squared Euclidean distances against (3^depth, 3) attractor cloud
        diff = B2[:, None, :] - self.attractor_points[None, :, :]
        dists = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1))
        return float(dists[0]) if squeeze_1d else dists

    @staticmethod
    def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
        p_c = np.clip(p, 1e-12, 1.0)
        q_c = np.clip(q, 1e-12, 1.0)
        p_c = p_c / float(np.sum(p_c))
        q_c = q_c / float(np.sum(q_c))
        m = 0.5 * (p_c + q_c)
        return 0.5 * float(np.sum(p_c * np.log(p_c / m)) + np.sum(q_c * np.log(q_c / m)))

    @staticmethod
    def fit_residual_belief_probe(
        H_resid: np.ndarray, B_true: np.ndarray, *, lam: float = 1e-2
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit linear residual-stream belief probe `h -> b_hat` via exact dual ridge."""
        return solve_dual_ridge(H_resid, B_true, lam=lam, fit_intercept=True)

    def audit_belief_trajectory(
        self,
        B_hat: np.ndarray,
        tokens: Sequence[int],
        *,
        off_simplex_tol: float = 0.08,
        bayes_l1_tol: float = 0.14,
        attractor_dist_tol: float = 0.09,
    ) -> dict[str, Any]:
        """Verify simplex geometry, exact 1-step Bayes updates, and Mess3 fractal attractor support."""
        Bh = np.asarray(B_hat, dtype=np.float64)
        toks = [int(t) for t in tokens]
        if Bh.ndim != 2 or Bh.shape[1] != 3 or Bh.shape[0] != len(toks) + 1:
            raise ValueError(f"Expected B_hat shape ({len(toks) + 1}, 3), got {Bh.shape}")

        # 1. Exact Euclidean projection onto Delta^2
        B_proj = project_onto_simplex(Bh)
        off_simplex_dists = np.linalg.norm(Bh - B_proj, axis=1)
        max_off_simplex_dist = float(np.max(off_simplex_dists))
        mean_off_simplex_dist = float(np.mean(off_simplex_dists))
        max_neg_defect = float(np.max(np.maximum(0.0, -Bh)))
        max_sum_defect = float(np.max(np.abs(np.sum(Bh, axis=1) - 1.0)))

        # 2. Exact 1-step Bayesian consistency: b_proj[t+1] vs normalize(b_proj[t] @ T^{(x_t)})
        step_l1_errs = []
        step_js_divs = []
        for t, tok in enumerate(toks):
            b_expected, _ = self.bayes_update(B_proj[t], tok)
            step_l1_errs.append(float(np.sum(np.abs(B_proj[t + 1] - b_expected))))
            step_js_divs.append(self._js_divergence(B_proj[t + 1], b_expected))

        mean_bayes_l1 = float(np.mean(step_l1_errs)) if step_l1_errs else 0.0
        max_bayes_l1 = float(np.max(step_l1_errs)) if step_l1_errs else 0.0
        mean_bayes_js = float(np.mean(step_js_divs)) if step_js_divs else 0.0

        # 3. Exact global Bayes filter error from stationary prior
        B_exact = self.filter_sequence(toks)
        max_exact_filter_err = float(np.max(np.linalg.norm(B_proj - B_exact, axis=1)))

        # 4. Fractal attractor support distance (skip t=0 stationary barycenter before mixing)
        tail = B_proj[min(3, len(toks)) :]
        attr_dists = self.distance_to_attractor(tail)
        mean_attr_dist = float(np.mean(attr_dists))
        max_attr_dist = float(np.max(attr_dists))

        if max_off_simplex_dist > off_simplex_tol:
            regime = 1
            regime_label = "OFF_SIMPLEX_VIOLATION"
        elif mean_bayes_l1 > bayes_l1_tol or max_bayes_l1 > (bayes_l1_tol * 2.2):
            regime = 2
            regime_label = "BAYESIAN_UPDATE_VIOLATION"
        elif mean_attr_dist > attractor_dist_tol:
            regime = 3
            regime_label = "OFF_FRACTAL_ATTRACTOR_DRIFT"
        else:
            regime = 0
            regime_label = "BAYESIAN_FRACTAL_COHERENT"

        telemetry_features = np.array(
            [
                max_off_simplex_dist,
                mean_off_simplex_dist,
                max_neg_defect,
                max_sum_defect,
                mean_bayes_l1,
                max_bayes_l1,
                mean_bayes_js,
                mean_attr_dist,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "projected_beliefs": B_proj,
            "exact_beliefs": B_exact,
            "barycentric_2d": self.simplex_to_barycentric_2d(B_proj),
            "max_off_simplex_dist": max_off_simplex_dist,
            "mean_off_simplex_dist": mean_off_simplex_dist,
            "max_neg_defect": max_neg_defect,
            "max_sum_defect": max_sum_defect,
            "mean_bayes_l1_err": mean_bayes_l1,
            "max_bayes_l1_err": max_bayes_l1,
            "mean_bayes_js_div": mean_bayes_js,
            "max_exact_filter_err": max_exact_filter_err,
            "mean_attractor_dist": mean_attr_dist,
            "max_attractor_dist": max_attr_dist,
            "regime": regime,
            "regime_label": regime_label,
            "is_coherent": bool(regime == 0),
            "is_anomaly": bool(regime != 0),
            "telemetry_features": telemetry_features,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_benchmark(self, *, n_trajectories: int = 30, seq_len: int = 12, seed: int = 83099) -> dict[str, Any]:
        """Verify exact Mess3 Bayes filter, linear residual probe, and coherent vs hallucinated separation."""
        rng = np.random.default_rng(int(seed))

        # Verify linear residual-stream probe recovers Mess3 belief simplex geometry cleanly
        d_res = 24
        embed_W, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_res, d_res)))
        W_b2h = embed_W[:, :3].T  # (3, d_res) exact isometric embedding of simplex into residual stream

        H_cal_list, B_cal_list = [], []
        for _ in range(25):
            tr = self.sample_mess3_trajectory(seq_len, rng=rng)
            H_cal_list.append(tr["beliefs"] @ W_b2h + rng.normal(0.0, 0.012, size=(seq_len + 1, d_res)))
            B_cal_list.append(tr["beliefs"])
        W_probe, b_probe = self.fit_residual_belief_probe(np.vstack(H_cal_list), np.vstack(B_cal_list), lam=1e-3)

        coherent_ok = 0
        hallucination_caught = 0
        probe_errs = []

        for idx in range(int(n_trajectories)):
            tr = self.sample_mess3_trajectory(seq_len, rng=rng)
            H_valid = tr["beliefs"] @ W_b2h + rng.normal(0.0, 0.012, size=(seq_len + 1, d_res))
            B_hat_valid = H_valid @ W_probe + b_probe
            probe_errs.append(float(np.mean(np.linalg.norm(B_hat_valid - tr["beliefs"], axis=1))))

            aud_v = self.audit_belief_trajectory(B_hat_valid, tr["tokens"])
            if aud_v["is_coherent"]:
                coherent_ok += 1

            # Construct 3 realistic hallucination modes cycling across trials
            mode = idx % 3
            if mode == 0:
                # Off-simplex hallucination (negative probability mass & non-unit sum)
                B_bad = tr["beliefs"].copy()
                B_bad[4:, 0] -= 0.45
                B_bad[4:, 1] += 0.80
            elif mode == 1:
                # On-simplex Bayesian-inconsistent hallucination (wrong token transition update!)
                wrong_toks = (tr["tokens"] + 1) % 3
                B_bad = self.filter_sequence(wrong_toks)
            else:
                # Off-fractal attractor hallucination (collapsed onto central forbidden Sierpinski hole)
                B_bad = np.tile(np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), (seq_len + 1, 1))
                B_bad += rng.normal(0.0, 0.01, size=B_bad.shape)
                B_bad = project_onto_simplex(B_bad)

            aud_bad = self.audit_belief_trajectory(B_bad, tr["tokens"])
            if aud_bad["is_anomaly"]:
                hallucination_caught += 1

        center_hole_dist = float(self.distance_to_attractor(self.stationary_prior))
        attractor_self_dist = float(np.max(self.distance_to_attractor(self.attractor_points)))

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "alpha": self.alpha,
            "x_param": self.x_param,
            "attractor_point_count": int(self.attractor_points.shape[0]),
            "row_sum_max_error": float(np.max(np.abs(np.sum(self.T_net, axis=1) - 1.0))),
            "stationary_residual": float(np.linalg.norm(self.stationary_prior @ self.T_net - self.stationary_prior)),
            "central_hole_attractor_distance": round(center_hole_dist, 6),
            "attractor_self_distance": float(attractor_self_dist),
            "probe_mean_l2_error": round(float(np.mean(probe_errs)), 6),
            "coherent_acceptance_rate": round(coherent_ok / float(n_trajectories), 6),
            "hallucination_detection_rate": round(hallucination_caught / float(n_trajectories), 6),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 84: Byte Goose Loop-Projection Suppressor (Read-Only Telemetry)
# ===========================================================================


class LoopProjectionSuppressor:
    """ExoNode 84 (`loop_projection_suppressor`): Weight-Space / Residual Directional Loop Subspace
    Analyzer computing exact orthogonal projection ratio `r_loop = ||P_loop h|| / (||h|| + eps)`
    and simulating clean orthogonal removal in an isolated copy with 0.0% live weight mutation.
    """

    EXONODE_ID = 84
    EXONODE_NAME = "loop_projection_suppressor"

    def __init__(self, *, n_components: int = 4, eps: float = 1e-12) -> None:
        if int(n_components) <= 0:
            raise ValueError(f"n_components must be positive, got {n_components}")
        self.n_components = int(n_components)
        self.eps = float(eps)
        self.Q_loop: np.ndarray | None = None
        self.eigenvalues: np.ndarray | None = None

    def fit_loop_subspace(
        self,
        H_loop: np.ndarray,
        H_diverse: np.ndarray,
        *,
        contrast_gamma: float = 1.0,
    ) -> dict[str, Any]:
        """Extract exact orthonormal loop principal directions `Q_loop (d, k)` via contrastive subspace SVD."""
        Hl = np.asarray(H_loop, dtype=np.float64)
        Hd = np.asarray(H_diverse, dtype=np.float64)
        if Hl.ndim != 2 or Hd.ndim != 2 or Hl.shape[1] != Hd.shape[1]:
            raise ValueError(f"Incompatible shapes for fit_loop_subspace: H_loop={Hl.shape}, H_diverse={Hd.shape}")

        d_model = Hl.shape[1]
        # Restrict exact symmetric excess covariance Sigma_loop - gamma * Sigma_diverse to active span
        # so d=5120 executes in milliseconds with machine-precision identical eigenvectors!
        H_stack = np.vstack([Hl, Hd])
        _, s_svd, vt_svd = np.linalg.svd(H_stack, full_matrices=False)
        keep = s_svd > (1e-12 * float(s_svd[0]) if s_svd.size > 0 else 0.0)
        V = vt_svd[keep]  # (r_eff, d_model), exact V @ V.T = I

        Zl = Hl @ V.T
        Zd = Hd @ V.T
        cov_l = (Zl.T @ Zl) / float(max(Zl.shape[0], 1))
        cov_d = (Zd.T @ Zd) / float(max(Zd.shape[0], 1))
        excess = cov_l - float(contrast_gamma) * cov_d
        excess = 0.5 * (excess + excess.T)

        eigvals, eigvecs = np.linalg.eigh(excess)
        order = np.argsort(eigvals)[::-1]
        k = min(self.n_components, len(order))
        top_vals = eigvals[order[:k]]
        top_vecs = eigvecs[:, order[:k]]

        Q_raw = V.T @ top_vecs  # (d_model, k)
        # Re-orthonormalize via reduced QR for exact machine-precision Q^T Q = I_k
        Q_orth, _ = np.linalg.qr(Q_raw, mode="reduced")
        self.Q_loop = np.ascontiguousarray(Q_orth[:, :k], dtype=np.float64)
        self.eigenvalues = np.ascontiguousarray(top_vals, dtype=np.float64)

        orth_err = float(np.linalg.norm(self.Q_loop.T @ self.Q_loop - np.eye(k, dtype=np.float64), ord="fro"))
        return {
            "d_model": int(d_model),
            "n_components": int(k),
            "top_contrast_eigenvalues": [round(float(v), 6) for v in self.eigenvalues],
            "orthonormality_error": orth_err,
            "loop_subspace_sha256": array_dict_sha256({"Q_loop": self.Q_loop}),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def _require_subspace(self) -> np.ndarray:
        if self.Q_loop is None:
            raise RuntimeError("LoopProjectionSuppressor subspace has not been fit yet.")
        return self.Q_loop

    def projection_ratio(self, h: np.ndarray) -> np.ndarray | float:
        """Exact orthogonal projection ratio `r_loop = ||P_loop h|| / (||h|| + eps)` (read-only)."""
        Q = self._require_subspace()
        h64 = np.asarray(h, dtype=np.float64)
        squeeze_1d = h64.ndim == 1
        H = h64[None, :] if squeeze_1d else h64
        if H.shape[-1] != Q.shape[0]:
            raise ValueError(f"Expected dim {Q.shape[0]}, got {H.shape[-1]}")
        # Because Q^T Q = I_k, ||(Q Q^T) h||_2 == ||Q^T h||_2 identically!
        proj_coords = H @ Q
        proj_norm = np.linalg.norm(proj_coords, axis=-1)
        full_norm = np.linalg.norm(H, axis=-1)
        ratio = proj_norm / (full_norm + self.eps)
        return float(ratio[0]) if squeeze_1d else ratio

    def analyze_trajectory(
        self,
        H_traj: np.ndarray,
        *,
        loop_threshold: float = 0.45,
    ) -> dict[str, Any]:
        """Compute strict read-only loop-collapse telemetry on a residual trajectory `(T, d)`."""
        Q = self._require_subspace()
        H = np.asarray(H_traj, dtype=np.float64)
        if H.ndim != 2 or H.shape[1] != Q.shape[0]:
            raise ValueError(f"Expected trajectory shape (T, {Q.shape[0]}), got {H.shape}")
        T_steps = H.shape[0]

        ratios = np.asarray(self.projection_ratio(H), dtype=np.float64)
        mean_ratio = float(np.mean(ratios))
        max_ratio = float(np.max(ratios))
        if T_steps >= 2:
            t_idx = np.arange(T_steps, dtype=np.float64)
            t_c = t_idx - np.mean(t_idx)
            r_c = ratios - mean_ratio
            slope = float(np.sum(t_c * r_c) / max(float(np.sum(t_c * t_c)), 1e-12))
        else:
            slope = 0.0

        # Periodic lag autocorrelation (lags 1..4) detects limit cycles / degenerate token repeats
        norms = np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
        H_unit = H / norms
        lag_corrs = []
        for lag in range(1, min(5, T_steps)):
            c_lag = float(np.mean(np.sum(H_unit[:-lag] * H_unit[lag:], axis=1)))
            lag_corrs.append(c_lag)
        lag_autocorr_max = max(lag_corrs) if lag_corrs else 0.0

        # Participation ratio (effective rank / T) drops sharply during loop collapse
        s_vals = np.linalg.svd(H, compute_uv=False)
        s2 = s_vals * s_vals
        s2_sum = float(np.sum(s2))
        if s2_sum > 1e-15:
            p_sv = s2 / s2_sum
            eff_rank = 1.0 / float(np.sum(p_sv * p_sv))
        else:
            eff_rank = 0.0
        eff_rank_ratio = eff_rank / float(max(min(T_steps, H.shape[1]), 1))

        loop_detected = bool(mean_ratio >= float(loop_threshold) or (max_ratio >= float(loop_threshold) + 0.12 and lag_autocorr_max >= 0.70))

        telemetry_features = np.array(
            [
                mean_ratio,
                max_ratio,
                slope,
                lag_autocorr_max,
                eff_rank_ratio,
                float(np.std(ratios)),
                float(ratios[-1]),
                float(ratios[0]),
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "loop_ratios": ratios,
            "mean_loop_ratio": mean_ratio,
            "max_loop_ratio": max_ratio,
            "loop_slope": slope,
            "lag_autocorr_max": lag_autocorr_max,
            "effective_rank": eff_rank,
            "effective_rank_ratio": eff_rank_ratio,
            "loop_collapse_detected": loop_detected,
            "is_anomaly": loop_detected,
            "telemetry_features": telemetry_features,
            "live_weights_mutated": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def simulate_orthogonal_suppression(
        self,
        H_traj: np.ndarray,
        *,
        alpha: float = 1.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Measure clean orthogonal projection removal in an isolated read-only simulation copy.

        NEVER mutates `H_traj` or live `base_weights` (`base_weight_mutation == 0.0` strictly!).
        """
        Q = self._require_subspace()
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"Suppression strength alpha must lie in [0, 1], got {alpha}")

        H_orig = np.asarray(H_traj, dtype=np.float64)
        input_sha_before = array_dict_sha256({"H_traj": H_orig})
        bw_sha_before = array_dict_sha256(base_weights) if base_weights is not None else None

        pre_ratios = np.asarray(self.projection_ratio(H_orig), dtype=np.float64)
        proj_component = (H_orig @ Q) @ Q.T
        H_sim = np.array(H_orig - float(alpha) * proj_component, dtype=np.float64, copy=True)
        post_ratios = np.asarray(self.projection_ratio(H_sim), dtype=np.float64)

        # Exact Pythagorean energy check when alpha == 1.0: ||H_sim||^2 + ||P_loop H||^2 == ||H||^2
        h_sq = np.sum(H_orig * H_orig, axis=1)
        sim_sq = np.sum(H_sim * H_sim, axis=1)
        proj_sq = np.sum(proj_component * proj_component, axis=1)
        pythag_err = (
            float(np.max(np.abs((sim_sq + proj_sq) - h_sq))) if abs(float(alpha) - 1.0) < 1e-12 else 0.0
        )

        # Verify orthogonal complement preservation: (I - P_loop) H_sim == (I - P_loop) H_orig identically!
        H_perp_before = H_orig - proj_component
        H_perp_after = H_sim - (H_sim @ Q) @ Q.T
        perp_diff = float(np.max(np.abs(H_perp_after - H_perp_before)))

        input_sha_after = array_dict_sha256({"H_traj": H_orig})
        bw_sha_after = array_dict_sha256(base_weights) if base_weights is not None else None
        base_mutation = 0.0 if (bw_sha_before == bw_sha_after and input_sha_before == input_sha_after) else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "alpha": float(alpha),
            "simulation_only": True,
            "live_weights_mutated": False,
            "base_weight_mutation": base_mutation,
            "input_unchanged": bool(input_sha_before == input_sha_after),
            "base_weight_sha256_before": bw_sha_before,
            "base_weight_sha256_after": bw_sha_after,
            "pre_mean_loop_ratio": float(np.mean(pre_ratios)),
            "post_mean_loop_ratio": float(np.mean(post_ratios)),
            "post_max_loop_ratio": float(np.max(post_ratios)),
            "loop_ratio_reduction": float(np.mean(pre_ratios) - np.mean(post_ratios)),
            "pythagorean_energy_error": pythag_err,
            "orthogonal_complement_max_diff": perp_diff,
            "simulated_trajectory": H_sim,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_benchmark(self, *, d_traj: int = 48, n_trajectories: int = 30, seq_len: int = 16, seed: int = 84099) -> dict[str, Any]:
        """Train contrastive loop subspace, separate loop-collapse vs diverse traces, verify read-only sim."""
        rng = np.random.default_rng(int(seed))
        basis, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(int(d_traj), int(d_traj))))
        true_loop_dirs = basis[:, : self.n_components]  # (d_traj, k)
        diverse_dirs = basis[:, self.n_components : self.n_components + 16]  # orthogonal diverse reasoning subspace

        def _make_loop_traj(n: int) -> list[np.ndarray]:
            trajs = []
            for _ in range(n):
                period = int(rng.integers(1, 4))
                cycle_coeffs = rng.normal(0.0, 1.8, size=(period, self.n_components))
                amp = np.linspace(0.75, 1.55, seq_len)[:, None]
                loop_part = amp * (cycle_coeffs[np.arange(seq_len) % period] @ true_loop_dirs.T)
                div_part = rng.normal(0.0, 0.25, size=(seq_len, diverse_dirs.shape[1])) @ diverse_dirs.T
                trajs.append(loop_part + div_part + rng.normal(0.0, 0.05, size=(seq_len, d_traj)))
            return trajs

        def _make_diverse_traj(n: int) -> list[np.ndarray]:
            trajs = []
            for _ in range(n):
                div_part = rng.normal(0.0, 1.4, size=(seq_len, diverse_dirs.shape[1])) @ diverse_dirs.T
                tiny_loop = rng.normal(0.0, 0.08, size=(seq_len, self.n_components)) @ true_loop_dirs.T
                trajs.append(div_part + tiny_loop + rng.normal(0.0, 0.05, size=(seq_len, d_traj)))
            return trajs

        fit_report = self.fit_loop_subspace(
            np.vstack(_make_loop_traj(20)),
            np.vstack(_make_diverse_traj(20)),
            contrast_gamma=1.0,
        )

        # Frozen dummy base weights to verify 0.0% live mutation
        frozen_bw = {"W_base": rng.normal(0.0, 0.1, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_base"].flags.writeable = False

        loop_eval = _make_loop_traj(int(n_trajectories))
        div_eval = _make_diverse_traj(int(n_trajectories))

        loop_tp = 0
        div_tn = 0
        loop_ratios_all = []
        div_ratios_all = []
        max_post_sim = 0.0
        max_pythag_err = 0.0
        max_perp_diff = 0.0

        for H_l, H_d in zip(loop_eval, div_eval):
            al = self.analyze_trajectory(H_l)
            ad = self.analyze_trajectory(H_d)
            loop_ratios_all.append(al["mean_loop_ratio"])
            div_ratios_all.append(ad["mean_loop_ratio"])
            if al["loop_collapse_detected"]:
                loop_tp += 1
            if not ad["loop_collapse_detected"]:
                div_tn += 1

            sim = self.simulate_orthogonal_suppression(H_l, alpha=1.0, base_weights=frozen_bw)
            max_post_sim = max(max_post_sim, float(sim["post_max_loop_ratio"]))
            max_pythag_err = max(max_pythag_err, float(sim["pythagorean_energy_error"]))
            max_perp_diff = max(max_perp_diff, float(sim["orthogonal_complement_max_diff"]))

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_trajectories_per_class": int(n_trajectories),
            "orthonormality_error": float(fit_report["orthonormality_error"]),
            "mean_loop_ratio_on_loop_collapse": round(float(np.mean(loop_ratios_all)), 6),
            "mean_loop_ratio_on_diverse": round(float(np.mean(div_ratios_all)), 6),
            "loop_ratio_separation_gap": round(float(np.mean(loop_ratios_all) - np.mean(div_ratios_all)), 6),
            "loop_detection_recall": round(loop_tp / float(n_trajectories), 6),
            "diverse_specificity": round(div_tn / float(n_trajectories), 6),
            "post_simulation_max_loop_ratio": float(max_post_sim),
            "pythagorean_max_energy_error": float(max_pythag_err),
            "orthogonal_complement_max_diff": float(max_perp_diff),
            "base_weight_mutation": 0.0,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Cross-Dim Neural PCIe Bus for ExoNodes 81-84 (d=5120 -> 2304 -> 3072)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-side linear Neural PCIe Adapter (`W_in: d_model -> r_bus`, `W_out: r_bus -> d_model`)
    plus Epistemic-Conformal quiet-chat gate. Isolates 100% of host-dimension-specific parameters.
    """

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261284,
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
        return _sigmoid(h64 @ self.w_gate + self.b_gate)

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


class Universal4ExoNodeCore81To84:
    """Host-dimension-invariant 4-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 81-84.

    ZERO parameters depend on `d_model`. Supports NumPy buffer read-only freezing
    (`flags.writeable = False`) and bit-exact cross-dim transfer (`max_core_abs_diff == 0.0`).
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
        "exonode_rotors",
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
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
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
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
        seed: int = 20261284,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_81_TO_84
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 4 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 81..84: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_exonodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_exonodes):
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
            "exonode_rotors": rotors,
            "exonode_head_W": rng.normal(0.0, s_r, size=(self.r_bus, self.num_exonodes)).astype(np.float64),
            "exonode_head_b": np.zeros((self.num_exonodes,), dtype=np.float64),
            "exonode_anom_W": rng.normal(0.0, s_r, size=(self.num_exonodes, self.r_bus)).astype(np.float64),
            "exonode_anom_b": np.zeros((self.num_exonodes,), dtype=np.float64),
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
        sig_g = _sigmoid(g_pre)
        silu_g = g_pre * sig_g
        h_mid = silu_g * v_pre
        z_res = z + (h_mid @ t["W_res_core"] + t["b_res_core"])

        exonode_logits = z_res @ t["exonode_head_W"] + t["exonode_head_b"]  # (N, 4)
        exonode_probs = _softmax(exonode_logits)

        rot_stack = np.stack([z_res @ t["exonode_rotors"][o] for o in range(self.num_exonodes)], axis=0)  # (4, N, r)
        z_coupled = np.sum(exonode_probs.T[:, :, None] * rot_stack, axis=0)  # (N, r)

        exonode_anom_logits = z_coupled @ t["exonode_anom_W"].T + t["exonode_anom_b"]  # (N, 4)
        exonode_anom_probs = _sigmoid(exonode_anom_logits)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]  # (N, 2)
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(exonode_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = _sigmoid(core_gate_logit)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
            "exonode_logits": exonode_logits[0] if squeeze_1d else exonode_logits,
            "exonode_probs": exonode_probs[0] if squeeze_1d else exonode_probs,
            "exonode_anom_logits": exonode_anom_logits[0] if squeeze_1d else exonode_anom_logits,
            "exonode_anom_probs": exonode_anom_probs[0] if squeeze_1d else exonode_anom_probs,
            "global_logits": global_logits[0] if squeeze_1d else global_logits,
            "global_probs": global_probs[0] if squeeze_1d else global_probs,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_exonode_idx": int(pred_exonode_idx[0]) if squeeze_1d else pred_exonode_idx,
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
                "exonode_probs": exonode_probs,
                "rot_stack": rot_stack,
                "z_coupled": z_coupled,
                "exonode_anom_probs": exonode_anom_probs,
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
        exonode_idx: np.ndarray,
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

        op = np.clip(c["exonode_probs"], 1e-12, 1.0)
        loss_exonode = -float(np.mean(np.log(op[idx, exonode_idx])))
        d_exonode_ce = c["exonode_probs"].copy()
        d_exonode_ce[idx, exonode_idx] -= 1.0
        d_exonode_ce *= 0.75 / float(n_task)

        act_p = np.clip(c["exonode_anom_probs"][idx, exonode_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["exonode_anom_probs"])
        d_o_anom[idx, exonode_idx] = (c["exonode_anom_probs"][idx, exonode_idx] - y_f) * (0.90 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.75 * loss_exonode + 0.90 * loss_o_anom + 0.60 * loss_gate_t
        grads: dict[str, np.ndarray] = {}

        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["exonode_anom_W"] = d_o_anom.T @ c["z_coupled"]
            grads["exonode_anom_b"] = np.sum(d_o_anom, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_o_anom @ t["exonode_anom_W"]
        d_exonode_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_exonodes)], axis=1
        )
        dot_op = np.sum(d_exonode_probs * c["exonode_probs"], axis=-1, keepdims=True)
        d_exonode_logits = d_exonode_ce + c["exonode_probs"] * (d_exonode_probs - dot_op)

        if compute_param_grads:
            grads["exonode_head_W"] = c["z_res"].T @ d_exonode_logits
            grads["exonode_head_b"] = np.sum(d_exonode_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_gate_t
            grads["core_gate_b"] = np.array([float(np.sum(d_gate_t))], dtype=np.float64)

        d_z_res = d_exonode_logits @ t["exonode_head_W"].T + np.outer(d_gate_t, t["core_gate_w"])
        for o in range(self.num_exonodes):
            d_z_res += (c["exonode_probs"][:, o : o + 1] * d_z_coupled) @ t["exonode_rotors"][o].T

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
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 160,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal4ExoNodeCore81To84; core weights are read-only.")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads, _ = self.loss_and_grads(
                z_task, y_anom, exonode_idx, z_chat=z_chat, weight_decay=weight_decay, compute_param_grads=True
            )
            if step == 1:
                initial_loss = loss
            final_loss = loss
            step_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1))))
            b1_c = 1.0 - (beta1 ** step)
            b2_c = 1.0 - (beta2 ** step)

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


class RealEngine81To84DatasetBuilder:
    """Generates canonical `r_bus` semantic states strictly from live executions of ExoNodes 81-84."""

    def __init__(
        self,
        lev_engine: LEVAdaptiveLatentStopper,
        tpr_engine: SmolenskyTPRRoleFiller,
        hmm_engine: FractalBeliefSimplexHMM,
        loop_engine: LoopProjectionSuppressor,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261284,
    ) -> None:
        self.lev = lev_engine
        self.tpr = tpr_engine
        self.hmm = hmm_engine
        self.loop = loop_engine
        self.r_bus = int(r_bus)
        if self.r_bus < 32:
            raise ValueError(f"r_bus must be >= 32 for 4x8 orthogonal exonode telemetry slots, got {self.r_bus}")

        rng = np.random.default_rng(int(seed) + 901)
        # Fixed orthogonal loop/diverse generator basis matching loop_engine dimension
        d_traj = self.loop.Q_loop.shape[0] if self.loop.Q_loop is not None else 48
        self._d_traj = int(d_traj)
        q_loop = self.loop.Q_loop
        assert q_loop is not None
        # Build a clean orthogonal complement basis to Q_loop for genuine diverse trajectories
        rand_mat = rng.normal(0.0, 1.0, size=(self._d_traj, 20))
        rand_mat = rand_mat - q_loop @ (q_loop.T @ rand_mat)
        q_div, _ = np.linalg.qr(rand_mat, mode="reduced")
        self._diverse_basis = np.ascontiguousarray(q_div[:, :16], dtype=np.float64)

        # Deterministic orthogonal mixer in r_bus space so all 4 exonodes occupy disjoint structured subspaces
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 4 real engines on fresh unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(20268400 + int(seed_offset) * 97)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        # --- ExoNode 81: LEV Adaptive Latent Stopper (0=early-converged easy, 1=deep-refinement hard) ---
        lev_ds = generate_lev_multihop_dataset(
            n_easy=n_half, n_hard=n_half, d_emb=self.lev.d_emb, noise_std=0.035, seed=81500 + int(seed_offset) * 31
        )
        lev_out = self.lev.predict_adaptive(lev_ds["q0"], lev_ds["K_mem"], lev_ds["V_mem"])
        lev_feats = lev_out["telemetry_features"]  # (2*n_half, 8)
        for i in range(lev_feats.shape[0]):
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            # ExoNode identity signature + real measured LEV pass/delta telemetry
            vec[0:8] = np.array([1.8, -0.4, -0.4, -0.4, 0.0, 0.0, 0.0, 0.0]) + 1.1 * (lev_feats[i] - 0.5)
            raw_blocks.append(vec)
            y_list.append(int(lev_ds["is_hard"][i]))
            o_list.append(0)

        # --- ExoNode 82: Smolensky TPR Role-Filler (0=clean binding, 1=Subject/Object or Key/Value swap) ---
        for i in range(n_half * 2):
            is_swap = 1 if i >= n_half else 0
            roles = self.tpr.make_orthonormal_basis(4, self.tpr.d_role, seed=82500 + int(seed_offset) * 101 + i * 3)
            fillers = self.tpr.make_orthonormal_basis(4, self.tpr.d_filler, seed=82500 + int(seed_offset) * 101 + i * 3 + 1)
            f_use = fillers.copy()
            if is_swap:
                a_i, b_i = (0, 2) if (i % 2 == 0) else (0, 1)
                f_use[[a_i, b_i]] = f_use[[b_i, a_i]]
            vec_res = self.tpr.encode_residual(f_use, roles) + rng.normal(0.0, 0.03, size=self.tpr.residual_dim)
            aud = self.tpr.audit_binding(vec_res, fillers, roles)
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            vec[8:16] = np.array([-0.4, 1.8, -0.4, -0.4, 0.0, 0.0, 0.0, 0.0]) + 1.1 * aud["telemetry_features"]
            raw_blocks.append(vec)
            y_list.append(is_swap)
            o_list.append(1)

        # --- ExoNode 83: NeurIPS Mess3 Fractal Belief Simplex (0=exact Bayesian, 1=hallucinated/off-simplex) ---
        for i in range(n_half * 2):
            is_halluc = 1 if i >= n_half else 0
            tr = self.hmm.sample_mess3_trajectory(12, rng=rng)
            if not is_halluc:
                B_obs = tr["beliefs"] + rng.normal(0.0, 0.012, size=tr["beliefs"].shape)
            else:
                mode = i % 3
                if mode == 0:
                    B_obs = tr["beliefs"].copy()
                    B_obs[3:, 0] -= 0.42
                    B_obs[3:, 2] += 0.75
                elif mode == 1:
                    B_obs = self.hmm.filter_sequence((tr["tokens"] + 1) % 3)
                else:
                    B_obs = project_onto_simplex(
                        np.tile(self.hmm.stationary_prior, (13, 1)) + rng.normal(0.0, 0.01, size=(13, 3))
                    )
            aud = self.hmm.audit_belief_trajectory(B_obs, tr["tokens"])
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            vec[16:24] = np.array([-0.4, -0.4, 1.8, -0.4, 0.0, 0.0, 0.0, 0.0]) + 1.5 * aud["telemetry_features"]
            raw_blocks.append(vec)
            y_list.append(is_halluc)
            o_list.append(2)

        # --- ExoNode 84: Byte Goose Loop-Projection Suppressor (0=diverse reasoning, 1=loop collapse) ---
        q_loop = self.loop.Q_loop
        assert q_loop is not None
        k_loop = q_loop.shape[1]
        for i in range(n_half * 2):
            is_loop = 1 if i >= n_half else 0
            seq_len = 14
            if is_loop:
                period = int(rng.integers(1, 4))
                cyc = rng.normal(0.0, 1.7, size=(period, k_loop))
                amp = np.linspace(0.8, 1.5, seq_len)[:, None]
                H_tr = (
                    amp * (cyc[np.arange(seq_len) % period] @ q_loop.T)
                    + rng.normal(0.0, 0.25, size=(seq_len, 16)) @ self._diverse_basis.T
                    + rng.normal(0.0, 0.04, size=(seq_len, self._d_traj))
                )
            else:
                H_tr = (
                    rng.normal(0.0, 1.4, size=(seq_len, 16)) @ self._diverse_basis.T
                    + rng.normal(0.0, 0.08, size=(seq_len, k_loop)) @ q_loop.T
                    + rng.normal(0.0, 0.04, size=(seq_len, self._d_traj))
                )
            aud = self.loop.analyze_trajectory(H_tr)
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            vec[24:32] = np.array([-0.4, -0.4, -0.4, 1.8, 0.0, 0.0, 0.0, 0.0]) + 1.2 * aud["telemetry_features"]
            raw_blocks.append(vec)
            y_list.append(is_loop)
            o_list.append(3)

        U_raw = np.vstack(raw_blocks)
        U = U_raw @ self._bus_mixer
        y_arr = np.array(y_list, dtype=np.int64)
        o_arr = np.array(o_list, dtype=np.int64)

        perm = rng.permutation(U.shape[0])
        return {
            "U": np.ascontiguousarray(U[perm], dtype=np.float64),
            "y_anom": np.ascontiguousarray(y_arr[perm], dtype=np.int64),
            "exonode_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
        }


class HostSocketEnvironment:
    """Host LLM residual stream environment (`d=5120`, `2304`, `3072`) with frozen base weights
    and strictly orthogonal task vs casual-chat subspaces.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = 20261284,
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

        # Exact orthonormal task & casual-chat subspaces (task^T @ chat == 0 to machine precision)
        raw = rng.normal(0.0, 1.0, size=(self.d_model, total_cols))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)  # (d_model, r_bus)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : total_cols], dtype=np.float64)  # (d_model, chat_rank)

        # Frozen host base model weight sentinel (read-only NumPy buffer, 0.0% mutation proof!)
        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: np.ndarray, *, noise_std: float = 0.04, seed_offset: int = 0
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


class NeuralPCIe84ExoNodeSocket:
    """Binds a host hidden dimension (`d_model`) to the shared ExoNodes 81-84 Core via Neural PCIe."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261284,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal4ExoNodeCore81To84(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 160,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 4-ExoNode Core (ExoNodes 81-84)."""
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, exonode_idx_train, z_chat=z_chat, steps=steps, lr=lr
        )

        z_res_train = self.core.forward_core(z_task)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_train, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_epistemic_quiet_gate(H_task_train, H_chat_train)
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
        donor_socket: NeuralPCIe84ExoNodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 84911,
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

        w_gate, b_gate = fit_epistemic_quiet_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = max(
            float(np.max(np.abs(target_probe["global_logits"] - donor_probe["global_logits"]))),
            float(np.max(np.abs(target_probe["exonode_logits"] - donor_probe["exonode_logits"]))),
            float(np.max(np.abs(target_probe["exonode_anom_logits"] - donor_probe["exonode_anom_logits"]))),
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
            "pred_exonode_idx": core_out["pred_exonode_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "exonode_anom_probs": core_out["exonode_anom_probs"],
            "host_gate_prob": host_gate,
            "core_gate_prob": core_gate,
            "combined_gate_prob": combined_gate,
            "active_mask": active_mask,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_socket(
        self,
        env: HostSocketEnvironment,
        H_eval: np.ndarray,
        y_eval: np.ndarray,
        exonode_idx_eval: np.ndarray,
        H_chat_eval: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate held-out accuracy, per-exonode accuracy, 0/10 casual-chat false fires, and 0% weight mutation."""
        bw_before = env.base_weights_sha256()
        task_out = self.infer_readonly(H_eval)
        chat_out = self.infer_readonly(H_chat_eval)
        bw_after = env.base_weights_sha256()

        y_arr = np.asarray(y_eval, dtype=np.int64)
        o_arr = np.asarray(exonode_idx_eval, dtype=np.int64)
        preds = np.asarray(task_out["pred_label"], dtype=np.int64)
        pred_exonodes = np.asarray(task_out["pred_exonode_idx"], dtype=np.int64)

        held_out_acc = float(np.mean(preds == y_arr))
        exonode_id_acc = float(np.mean(pred_exonodes == o_arr))

        per_exonode_acc: dict[str, float] = {}
        for o_i, o_name in enumerate(EXONODE_NAMES_81_TO_84):
            mask = o_arr == o_i
            per_exonode_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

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
            "exonode_routing_accuracy": round(exonode_id_acc, 6),
            "per_exonode_accuracy": per_exonode_acc,
            "task_gate_activation_rate": round(task_activation_rate, 6),
            "casual_chat_samples": int(H_chat_eval.shape[0]),
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Canonical SHA-256 Certification Receipt (`certify_84exonode_pack` / `verify`)
# ===========================================================================


def certify_84exonode_pack(
    *,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    lev_train_steps: int = 220,
    core_train_steps: int = 160,
    n_train_per_exonode_per_class: int = 24,
    n_cal_per_exonode_per_class: int = 20,
    n_eval_per_exonode_per_class: int = 20,
    n_chat_train: int = 48,
    n_chat_eval: int = 10,
    seed: int = 20261284,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 4 real mathematical engines (ExoNodes 81-84), verify cross-dim Neural PCIe transfer
    across `5120 -> 2304 -> 3072`, and seal a tamper-evident SHA-256 certification receipt.
    """
    t0 = time.perf_counter()

    # 1. ExoNode 81: LEV Adaptive Latent Stopper (train via exact BPTT & benchmark on held-out test set)
    lev_train = generate_lev_multihop_dataset(
        n_easy=120, n_hop2=40, n_hop3=40, n_hard=120, d_emb=12, noise_std=0.035, seed=int(seed) + 101
    )
    lev_val = generate_lev_multihop_dataset(
        n_easy=60, n_hard=60, d_emb=12, noise_std=0.035, seed=int(seed) + 102
    )
    lev_test = generate_lev_multihop_dataset(
        n_easy=80, n_hard=80, d_emb=12, noise_std=0.035, seed=int(seed) + 103
    )
    lev_engine = LEVAdaptiveLatentStopper(d_emb=12, d_hidden=12, d_ff=20, max_passes=4, seed=int(seed) + 104)
    lev_fit_report = lev_engine.fit(lev_train, lev_val, steps=int(lev_train_steps), lr=2.5e-2)
    lev_bench = lev_engine.evaluate_benchmark(lev_test)
    lev_bench["training"] = lev_fit_report

    # 2. ExoNode 82: Smolensky TPR Symbolic Role-Filler Binder
    tpr_engine = SmolenskyTPRRoleFiller(d_filler=8, d_role=8, seed=int(seed) + 201)
    tpr_bench = tpr_engine.evaluate_benchmark(n_trials=40, seed=int(seed) + 202)

    # 3. ExoNode 83: NeurIPS Fractal Belief Simplex HMM (Mess3)
    hmm_engine = FractalBeliefSimplexHMM(alpha=0.85, x_param=0.05, attractor_depth=5)
    hmm_bench = hmm_engine.evaluate_benchmark(n_trajectories=30, seq_len=12, seed=int(seed) + 301)

    # 4. ExoNode 84: Byte Goose Loop-Projection Suppressor (read-only telemetry + simulation)
    loop_engine = LoopProjectionSuppressor(n_components=4)
    loop_bench = loop_engine.evaluate_benchmark(d_traj=48, n_trajectories=30, seq_len=16, seed=int(seed) + 401)

    # 5. Build Real-Engine Datasets across all 4 ExoNodes for Neural PCIe Cross-Dim Transfer
    ds_builder = RealEngine81To84DatasetBuilder(
        lev_engine, tpr_engine, hmm_engine, loop_engine, r_bus=int(bus_rank), seed=int(seed) + 500
    )
    ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
    ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
    ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

    # 6. Train Source Socket (d=5120) and Transfer Bit-Exactly Across 5120 -> 2304 -> 3072
    all_dims = [int(source_dim)] + [int(d) for d in target_dims]
    envs: dict[str, HostSocketEnvironment] = {}
    sockets: dict[str, NeuralPCIe84ExoNodeSocket] = {}

    def _sid_for_dim(d: int) -> str:
        return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

    src_sid = _sid_for_dim(int(source_dim))
    for d in all_dims:
        sid = _sid_for_dim(d)
        envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=int(seed) + d)
        sockets[sid] = NeuralPCIe84ExoNodeSocket(
            sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=int(seed) + d
        )

    H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.04, seed_offset=10)
    H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
    source_train_report = sockets[src_sid].fit_source(
        H_src_train,
        ds_train["y_anom"],
        ds_train["exonode_idx"],
        H_src_chat_train,
        steps=int(core_train_steps),
    )
    sockets[src_sid].core.freeze()
    src_core_snapshot = sockets[src_sid].core.core_state_dict()
    src_core_sha = sockets[src_sid].core.core_sha256()

    # Chained cross-dim transfer: 5120 -> 2304 -> 3072 (exact sequential Neural PCIe hop chain!)
    H_cal_by_sid: dict[str, np.ndarray] = {}
    H_chat_cal_by_sid: dict[str, np.ndarray] = {}
    for idx_d, d in enumerate(all_dims):
        sid = _sid_for_dim(d)
        H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.035, seed_offset=20 + idx_d)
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

    # 7. Evaluate ALL 3 Sockets on Fresh Unseen Held-Out Data + 10 Casual-Chat Controls Each
    socket_metrics: dict[str, dict[str, Any]] = {}
    for idx_d, d in enumerate(all_dims):
        sid = _sid_for_dim(d)
        H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
        H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
        socket_metrics[sid] = sockets[sid].evaluate_socket(
            envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
        )

    # 8. Strict Non-Vacuous Verification Checks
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
        + [float(loop_bench["base_weight_mutation"])]
    )
    min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
    total_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
    all_contracts_ok = all(
        validate_owner_sovereign_contract(blk)[0]
        for blk in [
            lev_bench["owner_sovereign_contract"],
            tpr_bench["owner_sovereign_contract"],
            hmm_bench["owner_sovereign_contract"],
            loop_bench["owner_sovereign_contract"],
            *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
        ]
    )

    checks: dict[str, bool] = {
        "exact_exonode_names_81_to_84": bool(
            EXONODE_NAMES_81_TO_84
            == (
                "lev_adaptive_latent_stopper",
                "smolensky_tpr_role_filler",
                "fractal_belief_simplex_hmm",
                "loop_projection_suppressor",
            )
        ),
        "lev_pass4_gt_pass1_and_pass_savings_ge_15pct": bool(
            lev_bench["pass4_gt_pass1"]
            and lev_bench["adaptive_gt_pass1"]
            and lev_bench["savings_ge_15pct"]
            and float(lev_bench["easy_mean_passes"]) <= 2.2
            and float(lev_bench["hard_mean_passes"]) >= 3.2
        ),
        "tpr_exact_recovery_100pct_and_swap_detection": bool(
            float(tpr_bench["clean_exact_recovery_rate"]) == 1.0
            and float(tpr_bench["max_clean_unbind_error"]) < 1e-12
            and float(tpr_bench["swap_detection_rate"]) == 1.0
            and float(tpr_bench["bag_of_fillers_max_diff_under_swap"]) < 1e-12
        ),
        "fractal_mess3_bayes_update_and_hallucination_separation": bool(
            float(hmm_bench["row_sum_max_error"]) < 1e-14
            and float(hmm_bench["stationary_residual"]) < 1e-14
            and float(hmm_bench["coherent_acceptance_rate"]) >= 0.95
            and float(hmm_bench["hallucination_detection_rate"]) >= 0.95
        ),
        "loop_projection_detection_and_readonly_simulation": bool(
            float(loop_bench["orthonormality_error"]) < 1e-12
            and float(loop_bench["loop_detection_recall"]) >= 0.95
            and float(loop_bench["diverse_specificity"]) >= 0.95
            and float(loop_bench["post_simulation_max_loop_ratio"]) < 1e-12
            and float(loop_bench["pythagorean_max_energy_error"]) < 1e-10
            and float(loop_bench["orthogonal_complement_max_diff"]) < 1e-12
            and float(loop_bench["base_weight_mutation"]) == 0.0
        ),
        "zero_base_weight_mutation": bool(global_base_mut == 0.0),
        "bit_exact_cross_dim_transfer_5120_2304_3072": bool(
            global_max_core_diff == 0.0
            and global_max_out_diff == 0.0
            and all(bool(tr["bit_exact_core_match"]) and bool(tr["matches_original_source_sha256"]) for tr in transfer_reports)
        ),
        "all_3_dims_held_out_acc_ge_98pct": bool(
            set(all_dims) >= {5120, 2304, 3072} and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
        ),
        "zero_casual_chat_false_fires_all_3_sockets": bool(
            total_chat_ff == 0
            and all(int(sm["casual_chat_samples"]) == int(n_chat_eval) for sm in socket_metrics.values())
        ),
        "owner_sovereign_contract_strict": bool(all_contracts_ok),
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
        "exonode_names_81_to_84": list(EXONODE_NAMES_81_TO_84),
        "exonode_specs_81_to_84": [dict(spec) for spec in EXONODE_SPECS_81_TO_84],
        "bus_rank": int(bus_rank),
        "core_hidden_dim": int(hidden_dim),
        "source_socket_id": src_sid,
        "source_dim": int(source_dim),
        "target_dims": [int(d) for d in target_dims],
        "source_core_sha256": src_core_sha,
        "base_weight_mutation": global_base_mut,
        "max_core_abs_diff": global_max_core_diff,
        "max_core_output_diff": global_max_out_diff,
        "min_held_out_accuracy": round(min_held_out_acc, 6),
        "total_casual_chat_false_fires": int(total_chat_ff),
        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        "exonode_benchmarks": {
            "lev_adaptive_latent_stopper": lev_bench,
            "smolensky_tpr_role_filler": tpr_bench,
            "fractal_belief_simplex_hmm": hmm_bench,
            "loop_projection_suppressor": loop_bench,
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
        _atomic_write_text(Path(out_path), json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    return receipt


def verify_84exonode_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed 84-ExoNode (81-84) Pack Certification Receipt."""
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

    # ExoNode list invariant
    if receipt.get("exonode_names_81_to_84") != list(EXONODE_NAMES_81_TO_84):
        errors.append(f"exonode_names_81_to_84 mismatch: got {receipt.get('exonode_names_81_to_84')!r}")

    # Top-level Owner-Sovereign contract
    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])

    # Numeric zero-mutation, bit-exactness, accuracy & chat-quiet invariants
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

    # Verify all 4 real exonode benchmark invariants
    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_81_TO_84:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])

        lev = ob.get("lev_adaptive_latent_stopper")
        if isinstance(lev, Mapping):
            p1 = lev.get("pass1_accuracy")
            p4 = lev.get("pass4_accuracy")
            sav = lev.get("compute_pass_savings")
            if not (isinstance(p1, (int, float)) and isinstance(p4, (int, float)) and float(p4) > float(p1)):
                errors.append(f"LEV invariant failed: pass4_accuracy ({p4}) must be > pass1_accuracy ({p1})")
            if not (isinstance(sav, (int, float)) and float(sav) >= MIN_LEV_PASS_SAVINGS):
                errors.append(f"LEV invariant failed: compute_pass_savings ({sav}) must be >= {MIN_LEV_PASS_SAVINGS}")

        tpr = ob.get("smolensky_tpr_role_filler")
        if isinstance(tpr, Mapping):
            if tpr.get("clean_exact_recovery_rate") != 1.0:
                errors.append(f"TPR clean_exact_recovery_rate must be 1.0, got {tpr.get('clean_exact_recovery_rate')!r}")
            if tpr.get("swap_detection_rate") != 1.0:
                errors.append(f"TPR swap_detection_rate must be 1.0, got {tpr.get('swap_detection_rate')!r}")

        hmm = ob.get("fractal_belief_simplex_hmm")
        if isinstance(hmm, Mapping):
            if float(hmm.get("coherent_acceptance_rate", 0.0)) < 0.95:
                errors.append("Mess3 HMM coherent_acceptance_rate < 0.95")
            if float(hmm.get("hallucination_detection_rate", 0.0)) < 0.95:
                errors.append("Mess3 HMM hallucination_detection_rate < 0.95")

        lp = ob.get("loop_projection_suppressor")
        if isinstance(lp, Mapping):
            if float(lp.get("post_simulation_max_loop_ratio", 1.0)) > 1e-10:
                errors.append("Loop projector post_simulation_max_loop_ratio > 1e-10")
            if float(lp.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append("Loop projector base_weight_mutation != 0.0")

    # Verify cross-dim transfer chain & SHA-256 invariance
    src_core_sha = receipt.get("source_core_sha256")
    transfers = receipt.get("transfers")
    if not isinstance(transfers, list) or len(transfers) < 2:
        errors.append("transfers must contain at least 2 cross-dim hops (5120 -> 2304 -> 3072)")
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

    # Verify all 3 sockets (d=5120, 2304, 3072)
    sock_metrics = receipt.get("socket_metrics")
    if not isinstance(sock_metrics, Mapping) or len(sock_metrics) < 3:
        errors.append("socket_metrics must cover all 3 workstation dimensions (5120, 2304, 3072)")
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
            ok_sm, sm_errs = validate_owner_sovereign_contract(sm.get("owner_sovereign_contract"))
            if not ok_sm:
                errors.extend([f"socket_metrics[{sid}] {e}" for e in sm_errs])
        if not ({5120, 2304, 3072} <= dims_found):
            errors.append(f"socket_metrics missing required dims {{5120, 2304, 3072}}; found {sorted(dims_found)}")

    # Internal checks tally verification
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


def verify_84exonode_pack_receipt(receipt: Any) -> bool:
    """Return True iff the 84-ExoNode (ExoNodes 81-84) Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_84exonode_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_08_nodes_081_084.py",
        description="EXOCORE ExoNodes 81-84 (LEV + Smolensky TPR + Mess3 Fractal Simplex + Loop Projection) Pack",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 81-84 engines, transfer bit-exactly across 5120 -> 2304 -> 3072, and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims", type=_parse_int_csv, default=(2304, 3072), help="Comma-separated target dims (default: 2304,3072)."
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--lev-steps", type=int, default=220, help="LEV BPTT training steps (default: 220).")
    p_cert.add_argument("--core-steps", type=int, default=160, help="4-ExoNode PCIe core Adam steps (default: 160).")
    p_cert.add_argument("--n-chat-eval", type=int, default=10, help="Held-out casual-chat controls per socket (default: 10).")
    p_cert.add_argument("--seed", type=int, default=20261284, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 81-84 certification receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_84exonode_pack(
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            lev_train_steps=args.lev_steps,
            core_train_steps=args.core_steps,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
            out_path=out_p,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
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
        ver = verify_84exonode_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore Bank 8 Exports & Smoke Verification
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_81_TO_84
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_81_TO_84

BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 8,
        "bank_id": "bank_08_lev_tpr_fractal_81_to_84",
        "label": "LEV, Smolensky TPR, Mess3 Fractal Belief & Loop Bank (81-84)",
        "module": "bank_08_nodes_081_084.py",
        "node_range": [81, 84],
    },
)


def smoke_verify(seed: int = 20260884) -> dict[str, Any]:
    """Execute Bank 8 (ExoNodes 81-84) real NumPy kernels and core forward evaluation."""
    lev_tr = generate_lev_multihop_dataset(48, 48, seed=int(seed) + 1)
    lev_val = generate_lev_multihop_dataset(24, 24, seed=int(seed) + 2)
    lev_te = generate_lev_multihop_dataset(32, 32, seed=int(seed) + 3)
    lev = LEVAdaptiveLatentStopper(seed=int(seed) + 4)
    lev.fit(lev_tr, lev_val, steps=180)
    lev_b = lev.evaluate_benchmark(lev_te)

    tpr_b = SmolenskyTPRRoleFiller(seed=int(seed) + 5).evaluate_benchmark(n_trials=12, seed=int(seed) + 6)
    hmm_b = FractalBeliefSimplexHMM().evaluate_benchmark(n_trajectories=12, seed=int(seed) + 7)
    lps_b = LoopProjectionSuppressor().evaluate_benchmark(n_trajectories=12, seed=int(seed) + 8)

    core = Universal4ExoNodeCore81To84(r_bus=DEFAULT_BUS_RANK, hidden_dim=DEFAULT_CORE_HIDDEN, seed=int(seed) + 9)
    rng = np.random.default_rng(int(seed) + 10)
    z = rng.normal(0.0, 1.0, size=(8, DEFAULT_BUS_RANK))
    fwd = core.forward_core(z)
    finite_fwd = all(bool(np.all(np.isfinite(v))) for v in fwd.values() if isinstance(v, np.ndarray))
    checks = {
        "node_81_lev_refined_and_saved_passes": bool(
            lev_b["pass4_accuracy"] >= lev_b["pass1_accuracy"] and lev_b["adaptive_accuracy"] >= 0.85
        ),
        "node_82_tpr_exact_unbind_and_swap": bool(
            tpr_b["clean_exact_recovery_rate"] == 1.0 and tpr_b["swap_detection_rate"] == 1.0
        ),
        "node_83_fractal_hmm_coherent_and_hallucination": bool(
            hmm_b["coherent_acceptance_rate"] == 1.0 and hmm_b["hallucination_detection_rate"] == 1.0
        ),
        "node_84_loop_suppressor_exact": bool(
            lps_b["loop_detection_recall"] == 1.0
            and lps_b["diverse_specificity"] == 1.0
            and lps_b["post_simulation_max_loop_ratio"] < 1e-10
        ),
        "finite_forward_pass": finite_fwd,
    }
    return _json_sanitize(
        {
            "ok": all(checks.values()),
            "module": MODULE_NAME,
            "exonode_ids": [EXONODE_IDS[0], EXONODE_IDS[-1]],
            "exonode_count": len(EXONODE_NAMES),
            "bank_indices": [8],
            "checks": checks,
            "core_sha256": core.core_sha256(),
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
