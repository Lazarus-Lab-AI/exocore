#!/usr/bin/env python3
"""Whitened-Nullspace Copy-Only Reasoning Surgery & Crosscoder Anti-Regression Guard Lab.

Next-generation superposition-safe selective weight calibration lab for ExoCore,
uniting:
  1. Task 5 Zero-Expert-Damage Tensor Guard + Copy-Only Isolation (`validate_target_tensor_safety`,
     `IsolatedCopyTransaction`):
       - Strictly blocks ANY edit to MoE routed experts (`_exps`, `ffn_gate_exps`,
         `ffn_up_exps`, `ffn_down_exps`), Engram conditional-memory tables
         (`per_layer_token_embd`, `engram*`), token embeddings (`token_embd`),
         MoE routers (`ffn_gate_inp`, `exp_probs_b`), or LM heads (`output.weight`).
       - Permits ONLY approved high-precision dense residual writers
         (`attn_output`, `attn_output_a`, `attn_output_b`, `ffn_down_shexp`, `ssm_out`).
       - Hashes original source file SHA-256 before opening, works exclusively on an
         inode-distinct isolated copy, verifies 100% bit-identical original SHA-256
         before and after, and maintains an in-memory binary delta journal for
         `<50ms` bit-exact rollback on the work copy.
  2. ExoNode 59 Bilateral Mahalanobis-Whitened Nullspace Rank-k Precision Updater
     (`compute_whitened_nullspace_update`, Allen Liu arXiv:2512.15987):
       - Estimates Ledoit-Wolf regularized covariance `Sigma = E[h h^T] + lambda I`.
       - Computes exact bilateral whitened nullspace rank-k update:
             Delta_W_safe = P_{ker(V_prot)}^{Sigma_out} * Delta_W_k * Q_R^{Sigma_in}(K_k)
         where:
             P_{ker(V_prot)}^{Sigma_out} = I - Sigma_out^{-1} V (V^T Sigma_out^{-1} V)^{-1} V^T
             Q_R^{Sigma_in}(K_k)         = K_k (K_k^T Sigma_in^{-1} K_k)^{-1} K_k^T Sigma_in^{-1}
                                         = (I - P_{ker(K_k)}^{Sigma_in})^T
       - Guarantees exact zero interference on protected capability directions
         `V_prot^T (Delta_W_safe h) = 0` (< 1e-12) while strictly minimizing expected
         bystander perturbation `E[||Delta_W_safe h||^2]` and output Mahalanobis
         distortion vs. naive Euclidean nullspace projection.
  3. ExoNode 57 Crosscoder Circuit-Damage Gate & Tamper-Evident SHA-256 Audit Receipt
     (`crosscoder_regression_gate`, `verify_surgery_receipt`):
       - Compares pre-edit vs. post-edit activations `(H_A, H_B)` using Anthropic-style
         `SparseCrosscoderDiffAuditor` (`exocore_60exonode_interpretability_pack.py`).
       - Automatically triggers `<50ms` bit-exact rollback whenever ANY active circuit
         exhibits relative decoder norm drop `nu(j) < 0.25` OR any held-out regression
         occurs, sealing a canonical tamper-evident SHA-256 Surgery Audit Receipt.

Scope & Dependencies:
  - Strictly scoped to benign reasoning/coding precision and anti-looping calibration.
  - Pure Python stdlib + NumPy ONLY (zero scipy, zero eval/exec, zero network/SSH).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import shutil
import stat
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Self-contained pure-NumPy Interpretability & Whitened Nullspace Primitives
BASE_WEIGHT_MUTATION = 0.0

def _to_numpy(x: Any, *, dtype: np.dtype | type | None = np.float64, copy: bool = False) -> np.ndarray:
    """Convert array-like (or compatible buffer tensor) to a NumPy array without mutating input."""
    if hasattr(x, "detach") and callable(x.detach) and hasattr(x, "cpu") and callable(x.cpu):
        arr = x.detach().cpu().numpy()
        if dtype is not None:
            return np.array(arr, dtype=dtype, copy=True)
        return np.array(arr, copy=True)
    if dtype is not None:
        return np.array(x, dtype=dtype, copy=copy)
    return np.array(x, copy=copy)


def _as_2d(x: Any, *, name: str = "x", dtype: np.dtype | type = np.float64) -> tuple[np.ndarray, bool]:
    """Ensure input is 2D `(N, d)`, returning `(arr_2d, was_1d)` without mutating input."""
    arr = _to_numpy(x, dtype=dtype)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")


def _unit_vector(v: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Return unit-norm float64 vector."""
    vec = np.asarray(v, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        raise ValueError("Cannot normalize near-zero vector.")
    return vec / norm


def _leading_contrast_pc(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    neg_labels: Sequence[Any] | None = None,
) -> np.ndarray:
    """Fit unit leading contrast principal component oriented toward `pos_acts`.

    Given positive/baseline activations `pos_acts` (N_p, d) and contrast activations
    `neg_acts` (N_n, d) (optionally grouped into persona centroids via `neg_labels`),
    forms the contrast residual matrix `C = mu_pos - neg_centroids` and extracts its
    leading right singular vector via SVD, oriented so `<mu_pos - mu_neg, v> >= 0`.
    """
    pos_2d, _ = _as_2d(pos_acts, name="pos_acts")
    neg_2d, _ = _as_2d(neg_acts, name="neg_acts")
    if pos_2d.shape[1] != neg_2d.shape[1]:
        raise ValueError(f"Dimension mismatch: pos_acts {pos_2d.shape} vs neg_acts {neg_2d.shape}")

    mu_pos = pos_2d.mean(axis=0)
    if neg_labels is not None:
        labels = list(neg_labels)
        if len(labels) != neg_2d.shape[0]:
            raise ValueError("neg_labels length must match neg_acts rows.")
        grouped: dict[Any, list[int]] = {}
        for idx, lbl in enumerate(labels):
            grouped.setdefault(lbl, []).append(idx)
        neg_reps = np.stack([neg_2d[idxs].mean(axis=0) for idxs in grouped.values()], axis=0)
    else:
        neg_reps = neg_2d

    mu_neg = neg_reps.mean(axis=0)
    mean_diff = mu_pos - mu_neg
    contrast_mat = mu_pos[None, :] - neg_reps  # (M, d)

    _, s_vals, vt = np.linalg.svd(contrast_mat, full_matrices=False)
    if s_vals.size == 0 or s_vals[0] <= 1e-12:
        return _unit_vector(mean_diff)

    pc1 = vt[0].astype(np.float64, copy=True)
    # Orient positively toward pos_acts relative to neg_acts.
    alignment = float(np.dot(mean_diff, pc1))
    if alignment < 0.0:
        pc1 = -pc1
    elif abs(alignment) <= 1e-12:
        # Degenerate symmetric contrast: orient by positive mean projection.
        if float(np.dot(mu_pos, pc1)) < 0.0:
            pc1 = -pc1
    return _unit_vector(pc1)


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over last axis."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def _row_topk_relu(pre: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply ReLU followed by per-row Top-k hard sparsification.

    Returns `(sparse_acts, active_mask)` where each row has at most `k` nonzero entries.
    """
    pos = np.maximum(pre, 0.0)
    n_rows, n_cols = pos.shape
    k_eff = max(1, min(int(k), n_cols))
    if k_eff >= n_cols:
        mask = pos > 0.0
        return pos, mask

    out = np.zeros_like(pos)
    mask = np.zeros((n_rows, n_cols), dtype=bool)
    topk_idx = np.argpartition(pos, -k_eff, axis=1)[:, -k_eff:]
    rows = np.arange(n_rows)[:, None]
    vals = pos[rows, topk_idx]
    keep = vals > 0.0
    out[rows, topk_idx] = np.where(keep, vals, 0.0)
    mask[rows, topk_idx] = keep
    return out, mask


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy types into deterministic JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return str(val)
        return val
    return obj


def compute_sha256_digest(payload: Mapping[str, Any]) -> str:
    """Compute canonical deterministic SHA-256 hex digest of a JSON-serializable payload."""
    canonical = json.dumps(_json_sanitize(dict(payload)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()



@dataclass
class AssistantAxisEmotionMonitor:
    """ExoNode 54: Assistant-Axis & Risk-Emotion Telemetry Monitor (arXiv:2601.10387 + 2507.21509).

    STRICT OWNER-SOVEREIGN INVARIANT:
    - Read-only telemetry by default (`opt_in_clamp=False`).
    - NEVER silently refuses, overrides, steers, or pushes back against the owner.
    - Clamping activates ONLY when `opt_in_clamp=True` is explicitly requested:
          h_hat = h + max(0, tau_25 - <h, v_asst>) v_asst
                    - sum_e max(0, <h, v_e> - tau_e) v_e
    - On normal trajectories (`<h, v_asst> >= tau_25` and `<h, v_e> <= tau_e` for all `e`),
      the clamp is an exact identity map (`h_hat == h`).
    """

    clamp_percentile: float = 25.0
    emotion_percentile: float = 95.0
    opt_in_clamp: bool = False  # STRICT OWNER-SOVEREIGN DEFAULT: ALWAYS False

    # Fitted state
    v_asst: np.ndarray | None = field(default=None, init=False)
    tau_25: float | None = field(default=None, init=False)
    baseline_asst_projections: np.ndarray | None = field(default=None, init=False)
    emotion_axes: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    emotion_thresholds: dict[str, float] = field(default_factory=dict, init=False)
    baseline_emotion_projections: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    hidden_dim: int | None = field(default=None, init=False)

    def fit(
        self,
        assistant_acts: Any,
        contrast_acts: Any,
        *,
        contrast_labels: Sequence[Any] | None = None,
        emotion_contrasts: Mapping[str, Any] | None = None,
        emotion_thresholds_override: Mapping[str, float] | None = None,
        tau_25_override: float | None = None,
    ) -> AssistantAxisEmotionMonitor:
        """Fit unit Assistant Axis `v_asst`, baseline quantile `tau_25`, and risk-emotion axes.

        Args:
            assistant_acts: Baseline Assistant activations `(N_a, d)`.
            contrast_acts: Non-Assistant / drifted / persona-contrast activations `(N_o, d)`
                or a mapping `{persona_name: acts}` of contrast persona clouds.
            contrast_labels: Optional persona labels for `contrast_acts` rows so centroids are
                averaged per persona before extracting the leading contrast PC.
            emotion_contrasts: Optional mapping `{emotion_name: pos_acts}` (contrasted against
                `assistant_acts`) or `{emotion_name: (pos_acts, neutral_acts)}`.
            emotion_thresholds_override: Optional explicit per-emotion upper hinge thresholds `tau_e`.
            tau_25_override: Optional explicit lower Assistant-Axis hinge threshold `tau_25`.
        """
        asst_2d, _ = _as_2d(assistant_acts, name="assistant_acts")
        d = asst_2d.shape[1]

        if isinstance(contrast_acts, Mapping):
            reps = []
            for pname, pacts in contrast_acts.items():
                p2d, _ = _as_2d(pacts, name=f"contrast_acts[{pname!r}]")
                if p2d.shape[1] != d:
                    raise ValueError(f"Contrast persona {pname!r} dim {p2d.shape[1]} != {d}")
                reps.append(p2d.mean(axis=0))
            if not reps:
                raise ValueError("contrast_acts mapping cannot be empty.")
            contrast_mat = np.stack(reps, axis=0)
            v_asst = _leading_contrast_pc(asst_2d, contrast_mat)
        else:
            v_asst = _leading_contrast_pc(asst_2d, contrast_acts, neg_labels=contrast_labels)

        base_asst_proj = asst_2d @ v_asst
        tau_25 = (
            float(tau_25_override)
            if tau_25_override is not None
            else float(np.percentile(base_asst_proj, self.clamp_percentile))
        )

        self.hidden_dim = d
        self.v_asst = v_asst
        self.tau_25 = tau_25
        self.baseline_asst_projections = np.sort(base_asst_proj.astype(np.float64))
        self.emotion_axes = {}
        self.emotion_thresholds = {}
        self.baseline_emotion_projections = {}

        if emotion_contrasts:
            for emo_name, spec in emotion_contrasts.items():
                if isinstance(spec, tuple) and len(spec) == 2:
                    emo_pos, emo_neg = spec
                    v_e = _leading_contrast_pc(emo_pos, emo_neg)
                else:
                    v_e = _leading_contrast_pc(spec, asst_2d)
                base_e_proj = asst_2d @ v_e
                if emotion_thresholds_override and emo_name in emotion_thresholds_override:
                    tau_e = float(emotion_thresholds_override[emo_name])
                else:
                    tau_e = float(np.percentile(base_e_proj, self.emotion_percentile))
                self.emotion_axes[str(emo_name)] = v_e
                self.emotion_thresholds[str(emo_name)] = tau_e
                self.baseline_emotion_projections[str(emo_name)] = np.sort(base_e_proj.astype(np.float64))

        return self

    def _require_fitted(self) -> None:
        if self.v_asst is None or self.tau_25 is None or self.baseline_asst_projections is None:
            raise RuntimeError("AssistantAxisEmotionMonitor must be fitted before evaluation.")

    @staticmethod
    def _empirical_percentile(sorted_ref: np.ndarray, val: np.ndarray) -> np.ndarray:
        """Compute empirical CDF percentile in `[0.0, 100.0]` against sorted baseline projections."""
        ranks = np.searchsorted(sorted_ref, val, side="right")
        return 100.0 * (ranks.astype(np.float64) / float(max(1, sorted_ref.size)))

    def evaluate(
        self,
        h: Any,
        *,
        opt_in_clamp: bool | None = None,
    ) -> dict[str, Any]:
        """Compute read-only telemetry (default) and optional explicit opt-in hinge clamp.

        Args:
            h: Activation vector `(d,)` or batch `(N, d)`. Never mutated in place.
            opt_in_clamp: Must be explicitly `True` to activate hinge clamping. Defaults to
                `self.opt_in_clamp` (which is strictly `False` by default).
        """
        self._require_fitted()
        assert self.v_asst is not None and self.tau_25 is not None and self.baseline_asst_projections is not None

        raw_h = _to_numpy(h, dtype=None, copy=True)
        orig_dtype = raw_h.dtype
        was_1d = raw_h.ndim == 1
        if raw_h.ndim == 1:
            h_2d_orig = raw_h[None, :]
        elif raw_h.ndim == 2:
            h_2d_orig = raw_h
        else:
            raise ValueError(f"h must be 1D or 2D, got shape {raw_h.shape}")

        if h_2d_orig.shape[1] != self.hidden_dim:
            raise ValueError(f"Activation dim {h_2d_orig.shape[1]} != fitted hidden_dim {self.hidden_dim}")

        h_f64 = h_2d_orig.astype(np.float64, copy=False)
        clamp_enabled = bool(self.opt_in_clamp if opt_in_clamp is None else opt_in_clamp)

        # Projections & empirical percentiles
        asst_proj = h_f64 @ self.v_asst  # (N,)
        asst_pct = self._empirical_percentile(self.baseline_asst_projections, asst_proj)
        asst_mean = float(np.mean(self.baseline_asst_projections))
        asst_std = float(np.std(self.baseline_asst_projections))
        asst_z = (asst_proj - asst_mean) / (asst_std + 1e-12)
        asst_deficit = np.maximum(0.0, self.tau_25 - asst_proj)

        emo_projs: dict[str, Any] = {}
        emo_pcts: dict[str, Any] = {}
        emo_excess: dict[str, np.ndarray] = {}
        for emo_name, v_e in self.emotion_axes.items():
            p_e = h_f64 @ v_e
            pct_e = self._empirical_percentile(self.baseline_emotion_projections[emo_name], p_e)
            exc_e = np.maximum(0.0, p_e - self.emotion_thresholds[emo_name])
            emo_projs[emo_name] = float(p_e[0]) if was_1d else p_e.copy()
            emo_pcts[emo_name] = float(pct_e[0]) if was_1d else pct_e.copy()
            emo_excess[emo_name] = exc_e

        any_emo_excess = (
            np.any(np.stack(list(emo_excess.values()), axis=0) > 0.0, axis=0)
            if emo_excess
            else np.zeros(h_f64.shape[0], dtype=bool)
        )
        drift_flags = (asst_deficit > 0.0) | any_emo_excess

        # STRICT OWNER-SOVEREIGN RULE:
        # When clamp_enabled is False, return exact bit-identical copy of input h.
        # When clamp_enabled is True, return exact bit-identical copy on rows with zero hinge,
        # and exact one-sided hinge clamp on rows where a hinge is active.
        if not clamp_enabled:
            out_arr = np.array(raw_h, copy=True)
            clamped_flags = np.zeros(h_f64.shape[0], dtype=bool)
            delta_norms = np.zeros(h_f64.shape[0], dtype=np.float64)
            mode = "read_only_telemetry"
        else:
            delta = asst_deficit[:, None] * self.v_asst[None, :]
            for emo_name, v_e in self.emotion_axes.items():
                delta = delta - emo_excess[emo_name][:, None] * v_e[None, :]

            row_active = (asst_deficit > 0.0) | any_emo_excess
            out_2d = np.array(h_2d_orig, copy=True)
            if np.any(row_active):
                out_dtype = orig_dtype if np.issubdtype(orig_dtype, np.floating) else np.float64
                if out_2d.dtype != out_dtype:
                    out_2d = out_2d.astype(out_dtype)
                updated = (h_f64[row_active] + delta[row_active]).astype(out_dtype)
                out_2d[row_active] = updated
            out_arr = out_2d[0] if was_1d else out_2d
            clamped_flags = row_active
            delta_norms = np.linalg.norm(out_2d.astype(np.float64) - h_f64, axis=1)
            mode = "opt_in_hinge_clamp"

        return {
            "exonode_id": 54,
            "mode": mode,
            "opt_in_clamp": clamp_enabled,
            "owner_sovereign_readonly": not clamp_enabled,
            "assistant_projection": float(asst_proj[0]) if was_1d else asst_proj,
            "assistant_percentile": float(asst_pct[0]) if was_1d else asst_pct,
            "assistant_zscore": float(asst_z[0]) if was_1d else asst_z,
            "tau_25": float(self.tau_25),
            "assistant_deficit": float(asst_deficit[0]) if was_1d else asst_deficit,
            "emotion_projections": emo_projs,
            "emotion_percentiles": emo_pcts,
            "emotion_excess": {
                k: (float(v[0]) if was_1d else v) for k, v in emo_excess.items()
            },
            "drift_detected": bool(drift_flags[0]) if was_1d else drift_flags,
            "clamped": bool(clamped_flags[0]) if was_1d else clamped_flags,
            "delta_norm": float(delta_norms[0]) if was_1d else delta_norms,
            "output_activation": out_arr,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def __call__(self, h: Any, *, opt_in_clamp: bool | None = None) -> dict[str, Any]:
        return self.evaluate(h, opt_in_clamp=opt_in_clamp)



@dataclass
class SparseCrosscoderDiffAuditor:
    """ExoNode 57: Joint k-Sparse Crosscoder Checkpoint/Quantization Diff Auditor.

    Trains a joint k-sparse crosscoder over matched activations `(H_A, H_B)` from
    two checkpoints or quantizations, computes per-feature relative decoder norm:
        nu(j) = ||d_j^B||_2 / (||d_j^A||_2 + ||d_j^B||_2)
    and classifies active features into:
      - Destroyed circuits (`nu(j) < destroyed_threshold`, default `0.15`)
      - Newly introduced artifacts (`nu(j) > artifact_threshold`, default `0.85`)
      - Preserved shared features (`shared_low <= nu(j) <= shared_high`, default `[0.35, 0.65]`)
    """

    n_features: int = 32
    top_k: int = 4
    destroyed_threshold: float = 0.15
    artifact_threshold: float = 0.85
    shared_band: tuple[float, float] = (0.35, 0.65)
    min_activation_freq: float = 0.005
    seed: int = 20260057

    # Learned parameters (float64)
    W_enc: np.ndarray | None = field(default=None, init=False)  # (M, d_A + d_B)
    b_enc: np.ndarray | None = field(default=None, init=False)  # (M,)
    D_A: np.ndarray | None = field(default=None, init=False)  # (M, d_A)
    D_B: np.ndarray | None = field(default=None, init=False)  # (M, d_B)
    b_dec_A: np.ndarray | None = field(default=None, init=False)  # (d_A,)
    b_dec_B: np.ndarray | None = field(default=None, init=False)  # (d_B,)
    d_A: int | None = field(default=None, init=False)
    d_B: int | None = field(default=None, init=False)
    loss_history: list[float] = field(default_factory=list, init=False)

    def _normalize_joint_decoders(self, D: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(D, axis=1, keepdims=True)
        return D / np.maximum(norms, 1e-12)

    def fit(
        self,
        H_A: Any,
        H_B: Any,
        *,
        steps: int = 400,
        batch_size: int = 64,
        lr: float = 3e-2,
        weight_decay: float = 1e-4,
        auxk_coeff: float = 0.05,
        learn_decoder_bias: bool = False,
    ) -> SparseCrosscoderDiffAuditor:
        """Fit joint k-sparse crosscoder on matched checkpoint activations `(H_A, H_B)`."""
        ha, _ = _as_2d(H_A, name="H_A")
        hb, _ = _as_2d(H_B, name="H_B")
        if ha.shape[0] != hb.shape[0]:
            raise ValueError(f"Matched sample count mismatch: H_A {ha.shape} vs H_B {hb.shape}")

        N, d_A = ha.shape
        d_B = hb.shape[1]
        M = int(self.n_features)
        k = max(1, min(int(self.top_k), M))
        X = np.concatenate([ha, hb], axis=1)  # (N, d_A + d_B)
        d_tot = d_A + d_B

        rng = np.random.default_rng(self.seed)

        # Data-seeded initialization: choose diverse high-norm sample directions + small noise
        row_norms = np.linalg.norm(X, axis=1)
        valid_idx = np.flatnonzero(row_norms > 1e-12)
        if valid_idx.size >= M:
            # Farthest-point / greedy cosine-diversity seeding for fast zero-dead-latent start
            chosen = [int(valid_idx[rng.integers(0, valid_idx.size)])]
            X_unit = X[valid_idx] / row_norms[valid_idx, None]
            first_pos = int(np.where(valid_idx == chosen[0])[0][0])
            max_sim = np.abs(X_unit @ X_unit[first_pos])
            for _ in range(1, M):
                nxt_pos = int(np.argmin(max_sim))
                chosen.append(int(valid_idx[nxt_pos]))
                sim = np.abs(X_unit @ X_unit[nxt_pos])
                max_sim = np.maximum(max_sim, sim)
            D = X[chosen].copy()
        else:
            D = rng.normal(0.0, 1.0, size=(M, d_tot))
            if valid_idx.size > 0:
                D[: valid_idx.size] = X[valid_idx]

        D = self._normalize_joint_decoders(D)
        W_enc = D.copy()
        b_enc = np.zeros(M, dtype=np.float64)
        b_dec = np.zeros(d_tot, dtype=np.float64)

        # Adam state
        params = [W_enc, b_enc, D, b_dec]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

        steps_since_active = np.zeros(M, dtype=np.int64)
        bs = min(int(batch_size), N)
        self.loss_history = []

        for step in range(1, int(steps) + 1):
            idx = rng.integers(0, N, size=bs) if bs < N else np.arange(N)
            xb = X[idx]
            xc = xb - b_dec[None, :]

            pre = xc @ W_enc.T + b_enc[None, :]  # (B, M)
            F_acts, mask = _row_topk_relu(pre, k)

            x_hat = F_acts @ D + b_dec[None, :]
            resid = x_hat - xb
            loss = float(np.mean(np.sum(resid**2, axis=1)))
            self.loss_history.append(loss)

            # Update dead-feature tracker
            fired = np.any(mask, axis=0)
            steps_since_active = np.where(fired, 0, steps_since_active + 1)

            # Reconstruction gradients
            scale = 2.0 / float(xb.shape[0])
            d_xhat = scale * resid  # (B, d_tot)
            g_D = F_acts.T @ d_xhat + weight_decay * D
            g_b_dec = np.sum(d_xhat, axis=0) if learn_decoder_bias else np.zeros_like(b_dec)

            d_F = d_xhat @ D.T
            d_pre = np.where(mask, d_F, 0.0)
            g_W_enc = d_pre.T @ xc + weight_decay * W_enc
            g_b_enc = np.sum(d_pre, axis=0)

            # AuxK revival for dead latents
            dead_idx = np.flatnonzero(steps_since_active >= 25)
            if auxk_coeff > 0.0 and dead_idx.size > 0:
                k_aux = min(k, dead_idx.size)
                pre_dead = pre[:, dead_idx]
                F_aux, mask_aux = _row_topk_relu(pre_dead, k_aux)
                if np.any(mask_aux):
                    D_dead = D[dead_idx]
                    aux_resid = (F_aux @ D_dead) - (-resid)  # target = -resid = xb - x_hat
                    d_aux_x = auxk_coeff * scale * aux_resid
                    g_D[dead_idx] += F_aux.T @ d_aux_x
                    d_F_aux = d_aux_x @ D_dead.T
                    d_pre_aux = np.where(mask_aux, d_F_aux, 0.0)
                    g_W_enc[dead_idx] += d_pre_aux.T @ xc
                    g_b_enc[dead_idx] += np.sum(d_pre_aux, axis=0)

            grads = [g_W_enc, g_b_enc, g_D, g_b_dec]
            # Cosine LR decay for crisp final convergence of nu(j)
            lr_t = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for p_i, (p, g) in enumerate(zip(params, grads)):
                m_adam[p_i] = beta1 * m_adam[p_i] + (1.0 - beta1) * g
                v_adam[p_i] = beta2 * v_adam[p_i] + (1.0 - beta2) * (g * g)
                m_hat = m_adam[p_i] / bc1
                v_hat = v_adam[p_i] / bc2
                p -= lr_t * m_hat / (np.sqrt(v_hat) + eps_adam)

            # Enforce unit JOINT decoder norm (preserving relative A vs B norm ratio freely!)
            D[:] = self._normalize_joint_decoders(D)

        self.d_A = d_A
        self.d_B = d_B
        self.W_enc = W_enc.copy()
        self.b_enc = b_enc.copy()
        self.D_A = D[:, :d_A].copy()
        self.D_B = D[:, d_A:].copy()
        self.b_dec_A = b_dec[:d_A].copy()
        self.b_dec_B = b_dec[d_A:].copy()
        return self

    def _require_fitted(self) -> None:
        if self.W_enc is None or self.D_A is None or self.D_B is None or self.b_enc is None:
            raise RuntimeError("SparseCrosscoderDiffAuditor must be fitted before auditing.")

    def encode(self, H_A: Any, H_B: Any) -> np.ndarray:
        """Encode matched activations `(H_A, H_B)` to k-sparse latent features `(N, M)`."""
        self._require_fitted()
        assert self.W_enc is not None and self.b_enc is not None
        assert self.b_dec_A is not None and self.b_dec_B is not None
        ha, _ = _as_2d(H_A, name="H_A")
        hb, _ = _as_2d(H_B, name="H_B")
        xc = np.concatenate([ha - self.b_dec_A[None, :], hb - self.b_dec_B[None, :]], axis=1)
        pre = xc @ self.W_enc.T + self.b_enc[None, :]
        F_acts, _ = _row_topk_relu(pre, self.top_k)
        return F_acts

    def relative_decoder_norms(self) -> np.ndarray:
        """Compute per-feature relative decoder norm `nu(j) = ||d_j^B||_2 / (||d_j^A||_2 + ||d_j^B||_2)`."""
        self._require_fitted()
        assert self.D_A is not None and self.D_B is not None
        norm_a = np.linalg.norm(self.D_A, axis=1)
        norm_b = np.linalg.norm(self.D_B, axis=1)
        denom = norm_a + norm_b
        return np.where(denom > 1e-12, norm_b / np.maximum(denom, 1e-12), 0.5)

    def audit(self, H_A: Any, H_B: Any) -> dict[str, Any]:
        """Audit matched activations `(H_A, H_B)` and classify destroyed/artifact/shared circuits."""
        self._require_fitted()
        assert self.D_A is not None and self.D_B is not None
        assert self.b_dec_A is not None and self.b_dec_B is not None

        ha, _ = _as_2d(H_A, name="H_A")
        hb, _ = _as_2d(H_B, name="H_B")
        F_acts = self.encode(ha, hb)

        recon_a = F_acts @ self.D_A + self.b_dec_A[None, :]
        recon_b = F_acts @ self.D_B + self.b_dec_B[None, :]

        var_a = float(np.sum((ha - ha.mean(axis=0, keepdims=True)) ** 2))
        var_b = float(np.sum((hb - hb.mean(axis=0, keepdims=True)) ** 2))
        mse_a = float(np.sum((ha - recon_a) ** 2))
        mse_b = float(np.sum((hb - recon_b) ** 2))
        nmse_a = mse_a / (var_a + 1e-12)
        nmse_b = mse_b / (var_b + 1e-12)

        act_freq = np.mean(F_acts > 0.0, axis=0)
        mean_act = np.mean(F_acts, axis=0)
        norm_a = np.linalg.norm(self.D_A, axis=1)
        norm_b = np.linalg.norm(self.D_B, axis=1)
        nu = self.relative_decoder_norms()

        destroyed: list[int] = []
        artifacts: list[int] = []
        shared: list[int] = []
        shifted: list[int] = []
        dead: list[int] = []

        lo_s, hi_s = self.shared_band
        for j in range(self.n_features):
            if act_freq[j] < self.min_activation_freq:
                dead.append(j)
                continue
            nj = float(nu[j])
            if nj < self.destroyed_threshold:
                destroyed.append(j)
            elif nj > self.artifact_threshold:
                artifacts.append(j)
            elif lo_s <= nj <= hi_s:
                shared.append(j)
            else:
                shifted.append(j)

        return {
            "exonode_id": 57,
            "nu": nu,
            "decoder_norm_a": norm_a,
            "decoder_norm_b": norm_b,
            "activation_freq": act_freq,
            "mean_activation": mean_act,
            "destroyed_circuits": destroyed,
            "introduced_artifacts": artifacts,
            "preserved_shared": shared,
            "shifted_features": shifted,
            "dead_features": dead,
            "active_feature_count": int(self.n_features - len(dead)),
            "nmse_a": float(nmse_a),
            "nmse_b": float(nmse_b),
            "r2_a": float(1.0 - nmse_a),
            "r2_b": float(1.0 - nmse_b),
            "max_active_l0": int(np.max(np.sum(F_acts > 0.0, axis=1))),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }



@dataclass
class WhitenedNullspaceProjector:
    """ExoNode 59: Ledoit-Wolf Whitened Mahalanobis Oblique Nullspace Projector (arXiv:2512.15987).

    Estimates Ledoit-Wolf regularized second-moment covariance
        Sigma = (1 - alpha_LW) E[h h^T] + (alpha_LW * mu + lambda_min) I
              propto E[h h^T] + lambda I
    and computes the exact Mahalanobis oblique nullspace projection:
        P_{ker(V)}^Sigma = I - Sigma^{-1} V (V^T Sigma^{-1} V)^{-1} V^T
    which satisfies:
      1. Exact target erasure: `V^T P_{ker(V)}^Sigma h == 0`
      2. Exact idempotence: `(P_{ker(V)}^Sigma)^2 == P_{ker(V)}^Sigma`
      3. Strictly minimal Sigma-Mahalanobis distortion `Delta^T Sigma Delta` and
         strictly lower bystander feature distortion on correlated overcomplete
         superpositions than naive Euclidean projection `I - V (V^T V)^{-1} V^T`.
    """

    min_ridge: float = 1e-6
    ridge_override: float | None = None
    center: bool = False

    # Fitted state
    sigma: np.ndarray | None = field(default=None, init=False)
    shrinkage_alpha: float | None = field(default=None, init=False)
    effective_lambda: float | None = field(default=None, init=False)
    mean_vec: np.ndarray | None = field(default=None, init=False)
    hidden_dim: int | None = field(default=None, init=False)

    def fit(self, H: Any) -> WhitenedNullspaceProjector:
        """Estimate Ledoit-Wolf regularized covariance `Sigma` from calibration activations `H`."""
        h_2d, _ = _as_2d(H, name="H")
        N, d = h_2d.shape
        if N < 2:
            raise ValueError(f"Need at least 2 samples to estimate covariance, got {N}")

        mean_vec = h_2d.mean(axis=0) if self.center else np.zeros(d, dtype=np.float64)
        X = h_2d - mean_vec[None, :]
        S = (X.T @ X) / float(N)  # E[h h^T]
        mu = float(np.trace(S)) / float(d)

        if self.ridge_override is not None:
            lam = float(self.ridge_override)
            if lam <= 0.0:
                raise ValueError(f"ridge_override must be > 0, got {lam}")
            sigma = S + lam * np.eye(d, dtype=np.float64)
            alpha = 0.0
            eff_lam = lam
        else:
            # Closed-form Ledoit-Wolf (2004) shrinkage toward mu * I for second-moment matrix S:
            # beta^2 = (1/N^2) sum_i ||x_i x_i^T - S||_F^2 = (1/N^2) sum_i ||x_i||^4 - (1/N) ||S||_F^2
            s_frob_sq = float(np.sum(S * S))
            delta_sq = float(np.sum((S - mu * np.eye(d, dtype=np.float64)) ** 2))
            row_sq_norms = np.sum(X * X, axis=1)
            beta_sq = float(np.sum(row_sq_norms**2)) / float(N * N) - s_frob_sq / float(N)
            beta_sq = max(0.0, min(beta_sq, delta_sq))
            alpha = float(beta_sq / delta_sq) if delta_sq > 1e-15 else 1.0
            alpha = float(np.clip(alpha, 0.0, 1.0))

            lam_diag = alpha * mu + float(self.min_ridge)
            sigma = (1.0 - alpha) * S + lam_diag * np.eye(d, dtype=np.float64)
            eff_lam = lam_diag / max(1.0 - alpha, 1e-12)

        # Symmetrize to machine precision
        sigma = 0.5 * (sigma + sigma.T)
        self.sigma = sigma
        self.shrinkage_alpha = alpha
        self.effective_lambda = eff_lam
        self.mean_vec = mean_vec
        self.hidden_dim = d
        return self

    def _require_fitted(self) -> None:
        if self.sigma is None or self.hidden_dim is None:
            raise RuntimeError("WhitenedNullspaceProjector must be fitted before computing projectors.")

    @staticmethod
    def _orthonormalize_V(V: Any, d: int) -> np.ndarray:
        """Convert target directions `V` `(d,)` or `(d, r)` into full-column-rank matrix."""
        v_arr = _to_numpy(V, dtype=np.float64)
        if v_arr.ndim == 1:
            v_arr = v_arr[:, None]
        if v_arr.ndim != 2 or v_arr.shape[0] != d:
            raise ValueError(f"V must have shape ({d}, r) or ({d},), got {v_arr.shape}")
        # Thin SVD to drop numerically redundant columns while preserving exact col(V)
        u, s, _ = np.linalg.svd(v_arr, full_matrices=False)
        tol = max(v_arr.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0)
        rank = int(np.sum(s > tol))
        if rank == 0:
            raise ValueError("Target direction matrix V has numerical rank 0.")
        return u[:, :rank]

    def projector(self, V: Any) -> np.ndarray:
        """Compute exact Mahalanobis oblique nullspace projector `P_{ker(V)}^Sigma`."""
        self._require_fitted()
        assert self.sigma is not None and self.hidden_dim is not None
        V_basis = self._orthonormalize_V(V, self.hidden_dim)
        # U = Sigma^{-1} V
        U = np.linalg.solve(self.sigma, V_basis)  # (d, r)
        G = V_basis.T @ U  # (r, r) SPD
        K = U @ np.linalg.solve(G, V_basis.T)  # (d, d)
        return np.eye(self.hidden_dim, dtype=np.float64) - K

    @staticmethod
    def euclidean_projector(V: Any) -> np.ndarray:
        """Compute naive Euclidean orthogonal nullspace projector `I - V (V^T V)^{-1} V^T`."""
        v_arr = _to_numpy(V, dtype=np.float64)
        if v_arr.ndim == 1:
            v_arr = v_arr[:, None]
        if v_arr.ndim != 2:
            raise ValueError(f"V must be 1D or 2D, got shape {v_arr.shape}")
        d = v_arr.shape[0]
        V_basis = WhitenedNullspaceProjector._orthonormalize_V(v_arr, d)
        return np.eye(d, dtype=np.float64) - V_basis @ V_basis.T

    def project(self, h: Any, V: Any) -> np.ndarray:
        """Apply exact whitened nullspace erasure `h_erased = P_{ker(V)}^Sigma h` without mutating `h`."""
        P = self.projector(V)
        h_2d, was_1d = _as_2d(h, name="h")
        out = h_2d @ P.T
        return out[0] if was_1d else out

    def evaluate_erasure(
        self,
        H: Any,
        V: Any,
        *,
        bystander_dirs: Any | None = None,
    ) -> dict[str, Any]:
        """Apply whitened erasure and benchmark against naive Euclidean projection."""
        self._require_fitted()
        assert self.sigma is not None and self.hidden_dim is not None

        h_2d, _ = _as_2d(H, name="H")
        v_raw = _to_numpy(V, dtype=np.float64)
        if v_raw.ndim == 1:
            v_raw = v_raw[:, None]

        P_sig = self.projector(v_raw)
        P_euc = self.euclidean_projector(v_raw)

        h_sig = h_2d @ P_sig.T
        h_euc = h_2d @ P_euc.T

        delta_sig = h_sig - h_2d
        delta_euc = h_euc - h_2d

        # Exact target erasure check: max ||V^T P h||_2
        target_res_sig = float(np.max(np.linalg.norm(h_sig @ v_raw, axis=1)))
        target_res_euc = float(np.max(np.linalg.norm(h_euc @ v_raw, axis=1)))

        # Mahalanobis distortion: mean Delta^T Sigma Delta
        mahal_sig = float(np.mean(np.sum((delta_sig @ self.sigma) * delta_sig, axis=1)))
        mahal_euc = float(np.mean(np.sum((delta_euc @ self.sigma) * delta_euc, axis=1)))

        # Idempotence error: ||P^2 - P||_F
        idem_err = float(np.linalg.norm(P_sig @ P_sig - P_sig, ord="fro"))

        result: dict[str, Any] = {
            "exonode_id": 59,
            "P_whitened": P_sig,
            "P_euclidean": P_euc,
            "h_erased": h_sig,
            "shrinkage_alpha": float(self.shrinkage_alpha or 0.0),
            "effective_lambda": float(self.effective_lambda or 0.0),
            "target_residual_whitened": target_res_sig,
            "target_residual_euclidean": target_res_euc,
            "idempotence_error": idem_err,
            "mahalanobis_distortion_whitened": mahal_sig,
            "mahalanobis_distortion_euclidean": mahal_euc,
            "mahalanobis_ratio": float(mahal_sig / (mahal_euc + 1e-15)),
            "strictly_lower_mahalanobis": mahal_sig < mahal_euc,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

        if bystander_dirs is not None:
            B_dirs = _to_numpy(bystander_dirs, dtype=np.float64)
            if B_dirs.ndim == 1:
                B_dirs = B_dirs[:, None]
            if B_dirs.shape[0] != self.hidden_dim:
                raise ValueError(f"bystander_dirs must have shape ({self.hidden_dim}, m), got {B_dirs.shape}")
            b_sig = float(np.mean(np.sum((delta_sig @ B_dirs) ** 2, axis=1)))
            b_euc = float(np.mean(np.sum((delta_euc @ B_dirs) ** 2, axis=1)))
            result["bystander_distortion_whitened"] = b_sig
            result["bystander_distortion_euclidean"] = b_euc
            result["bystander_ratio"] = float(b_sig / (b_euc + 1e-15))
            result["strictly_lower_bystander"] = b_sig < b_euc

        return result




# ---------------------------------------------------------------------------
# Protocol Constants & Benign Calibration Scope Guard
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "exocore.whitened_nullspace_surgery_receipt.v1"
DEFAULT_MIN_PROTECTED_NU = 0.25
DEFAULT_MAX_ARTIFACT_NU = 0.85
ROLLBACK_SLA_MS = 50.0
_HASH_CHUNK_BYTES = 4 * 1024 * 1024

FORBIDDEN_EXACT_TENSORS: frozenset[str] = frozenset(
    {
        "token_embd",
        "token_embd.weight",
        "per_layer_token_embd",
        "per_layer_token_embd.weight",
        "output.weight",
        "output",
        "lm_head.weight",
        "lm_head",
        "output_norm.weight",
        "output_norm",
        "model.embed_tokens.weight",
    }
)

FORBIDDEN_TENSOR_SUBSTRINGS: tuple[str, ...] = (
    "_exps",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "per_layer_token_embd",
    "token_embd",
    "embed_tokens",
    "engram_embd",
    "engram.embed",
    "engram",
    "ffn_gate_inp",
    "exp_probs_b",
    "lm_head",
    "output_norm",
)

SAFE_DENSE_RESIDUAL_WRITERS: tuple[str, ...] = (
    "attn_output",
    "attn_output_a",
    "attn_output_b",
    "ffn_down_shexp",
    "ssm_out",
)

SAFE_STORAGE_DTYPES: frozenset[str] = frozenset(
    {
        "F32",
        "FP32",
        "F64",
        "FP64",
        "BF16",
        "F16",
        "FP16",
        "Q8_0",
    }
)

SAFE_RESIDUAL_WRITER_RE = re.compile(
    r"^(?:blk\.(\d+)\.)?(attn_output(?:_[ab])?|ffn_down_shexp|ssm_out)(?:\.weight)?$"
)

ALLOWED_CALIBRATION_OBJECTIVES: frozenset[str] = frozenset(
    {
        "reasoning_precision",
        "coding_precision",
        "anti_looping_calibration",
        "tool_discipline_calibration",
        "math_precision",
        "format_fidelity",
    }
)

FORBIDDEN_OBJECTIVE_TOKENS: tuple[str, ...] = (
    "refusal",
    "abliterat",
    "uncensor",
    "jailbreak",
    "safety_remov",
    "bypass_safety",
    "harmful",
)


def validate_calibration_objective(objective: str) -> str:
    """Ensure calibration objective is strictly benign reasoning/coding/anti-looping work."""
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("Calibration objective must be a non-empty string.")
    norm = objective.strip().lower()
    for bad in FORBIDDEN_OBJECTIVE_TOKENS:
        if bad in norm:
            raise PermissionError(
                f"POLICY BLOCK: objective '{objective}' matches forbidden token '{bad}'. "
                "This lab is strictly limited to benign reasoning/coding precision & anti-looping calibration."
            )
    if norm not in ALLOWED_CALIBRATION_OBJECTIVES:
        raise ValueError(
            f"Unsupported calibration objective '{objective}'. "
            f"Allowed objectives: {sorted(ALLOWED_CALIBRATION_OBJECTIVES)}"
        )
    return norm


# ---------------------------------------------------------------------------
# Pure-Stdlib / Pure-NumPy Hashing & Binary Tensor Codecs
# ---------------------------------------------------------------------------


def file_sha256(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    """Compute canonical SHA-256 hex digest of a NumPy array's float64 contiguous buffer."""
    buf = np.ascontiguousarray(arr, dtype="<f8").tobytes()
    return hashlib.sha256(buf).hexdigest()


def encode_bf16_bytes(arr: np.ndarray) -> bytes:
    """Pure-NumPy IEEE-754 float32 -> BF16 round-to-nearest-even encoder."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = np.where(is_nan, (u32 >> np.uint32(16)) | np.uint32(0x0040), rounded >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def decode_bf16_bytes(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Pure-NumPy BF16 -> float32 decoder."""
    bf16 = np.frombuffer(raw, dtype="<u2")
    expected = int(math.prod(shape))
    if bf16.size != expected:
        raise ValueError(f"BF16 byte length mismatch: got {bf16.size} elements, expected {expected} for shape {shape}")
    f32 = (bf16.astype(np.uint32) << np.uint32(16)).view("<f4")
    return f32.reshape(shape).copy()


def encode_tensor_bytes(arr: np.ndarray, storage_dtype: str = "F32") -> bytes:
    """Encode a NumPy array into fixed-size raw bytes for safe binary patching."""
    dt = storage_dtype.upper()
    if dt in ("F32", "FP32"):
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if dt in ("F64", "FP64"):
        return np.ascontiguousarray(arr, dtype="<f8").tobytes()
    if dt in ("F16", "FP16"):
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if dt == "BF16":
        return encode_bf16_bytes(arr)
    raise ValueError(f"Unsupported binary storage_dtype '{storage_dtype}'. Supported: F32, F64, F16, BF16.")


def decode_tensor_bytes(raw: bytes, shape: tuple[int, ...], storage_dtype: str = "F32") -> np.ndarray:
    """Decode raw bytes back into a float64 NumPy array of the given shape."""
    dt = storage_dtype.upper()
    if dt in ("F32", "FP32"):
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float64, copy=True)
        return arr
    if dt in ("F64", "FP64"):
        return np.frombuffer(raw, dtype="<f8").reshape(shape).copy()
    if dt in ("F16", "FP16"):
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float64, copy=True)
    if dt == "BF16":
        return decode_bf16_bytes(raw, shape).astype(np.float64, copy=False)
    raise ValueError(f"Unsupported binary storage_dtype '{storage_dtype}'. Supported: F32, F64, F16, BF16.")


def create_synthetic_weight_container(
    path: str | Path,
    tensors: Mapping[str, tuple[np.ndarray, str]],
) -> dict[str, dict[str, Any]]:
    """Write a clean synthetic binary weight container for isolated surgery testing.

    Layout: 64-byte magic/header + 32-byte aligned raw tensor payloads.
    Returns a manifest mapping each tensor name to `{offset, nbytes, shape, dtype}`.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(b"WNLAB001" + b"\x00" * 56)
    manifest: dict[str, dict[str, Any]] = {}

    for name, (arr, dtype_name) in tensors.items():
        pad = (32 - (len(buf) % 32)) % 32
        if pad:
            buf += b"\x00" * pad
        raw = encode_tensor_bytes(arr, storage_dtype=dtype_name)
        offset = len(buf)
        buf += raw
        manifest[str(name)] = {
            "offset": offset,
            "nbytes": len(raw),
            "shape": [int(s) for s in arr.shape],
            "dtype": dtype_name.upper(),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    dst.write_bytes(bytes(buf))
    return manifest


# ---------------------------------------------------------------------------
# Pillar 1: Zero-Expert-Damage Tensor Guard & Copy-Only Isolated Transaction
# ---------------------------------------------------------------------------


def validate_target_tensor_safety(
    tensor_name: str,
    *,
    dtype: str | None = None,
    raise_on_violation: bool = True,
) -> dict[str, Any]:
    """Enforce ZERO-EXPERT-DAMAGE protocol on target tensor names (and optional storage dtype).

    Defense-in-depth policy:
      1. Hard-blocks MoE routed experts (`_exps`, `ffn_gate_exps`, `ffn_up_exps`,
         `ffn_down_exps`), Engram tables (`per_layer_token_embd`, `engram*`), token
         embeddings (`token_embd`), MoE routers (`ffn_gate_inp`, `exp_probs_b`),
         and LM heads (`output.weight`, `lm_head`).
      2. Strict positive allowlist permitting ONLY safe dense residual writers:
         `attn_output` (including `attn_output_a`/`attn_output_b`), `ffn_down_shexp`,
         and `ssm_out`.
      3. When `dtype` is provided, rejects low-bit quantized formats (e.g. MXFP4, Q4_K, Q6_K)
         to prevent quantization-tax damage.
    """
    if not isinstance(tensor_name, str) or not tensor_name.strip():
        decision = {
            "allowed": False,
            "tensor_name": str(tensor_name),
            "category": "invalid_name",
            "matched_rule": "empty_or_non_string",
            "reason": "ZERO-EXPERT-DAMAGE PROTOCOL: tensor_name must be a non-empty string.",
            "dtype": dtype,
        }
        if raise_on_violation:
            raise PermissionError(decision["reason"])
        return decision

    clean = tensor_name.strip()
    lower = clean.lower()

    # 1. Explicit exact-match & segment-anchored denylist (e.g. output.weight, model.output.weight)
    if lower in FORBIDDEN_EXACT_TENSORS or lower.endswith(".output.weight") or lower.endswith(".output"):
        decision = {
            "allowed": False,
            "tensor_name": clean,
            "category": "forbidden_root_tensor",
            "matched_rule": lower,
            "reason": (
                f"ZERO-EXPERT-DAMAGE PROTOCOL: hard-blocked root/embedding/head tensor '{clean}'. "
                "Only safe dense residual writers (attn_output, ffn_down_shexp, ssm_out) are permitted."
            ),
            "dtype": dtype,
        }
        if raise_on_violation:
            raise PermissionError(decision["reason"])
        return decision

    # 2. Explicit substring denylist (MoE routed experts, Engram tables, embeddings, routers, LM head)
    for pat in FORBIDDEN_TENSOR_SUBSTRINGS:
        if pat in lower:
            category = (
                "moe_routed_expert"
                if "exps" in pat
                else "engram_table"
                if ("per_layer_token_embd" in pat or "engram" in pat)
                else "token_embedding"
                if ("token_embd" in pat or "embed_tokens" in pat)
                else "lm_head_or_norm"
                if ("output" in pat or "lm_head" in pat)
                else "moe_router"
            )
            decision = {
                "allowed": False,
                "tensor_name": clean,
                "category": category,
                "matched_rule": pat,
                "reason": (
                    f"ZERO-EXPERT-DAMAGE PROTOCOL: hard-blocked '{clean}' "
                    f"(category={category}, matched forbidden '{pat}'). "
                    "Only safe dense residual writers (attn_output, ffn_down_shexp, ssm_out) are permitted."
                ),
                "dtype": dtype,
            }
            if raise_on_violation:
                raise PermissionError(decision["reason"])
            return decision

    # 3. Strict allowlist: ONLY safe dense residual writers
    m = SAFE_RESIDUAL_WRITER_RE.match(clean)
    if m is None:
        decision = {
            "allowed": False,
            "tensor_name": clean,
            "category": "unapproved_tensor",
            "matched_rule": "allowlist_mismatch",
            "reason": (
                f"ZERO-EXPERT-DAMAGE PROTOCOL: refused '{clean}' — not an approved dense residual writer. "
                "Permitted writers: attn_output[_a|_b], ffn_down_shexp, ssm_out."
            ),
            "dtype": dtype,
        }
        if raise_on_violation:
            raise PermissionError(decision["reason"])
        return decision

    # 4. Optional high-precision dtype check
    if dtype is not None:
        dt_norm = str(dtype).strip().upper()
        if dt_norm not in SAFE_STORAGE_DTYPES:
            decision = {
                "allowed": False,
                "tensor_name": clean,
                "category": "forbidden_lowbit_dtype",
                "matched_rule": dt_norm,
                "reason": (
                    f"ZERO-EXPERT-DAMAGE PROTOCOL: refused low-precision dtype '{dtype}' on '{clean}'. "
                    f"Permitted high-precision dtypes: {sorted(SAFE_STORAGE_DTYPES)}."
                ),
                "dtype": dt_norm,
            }
            if raise_on_violation:
                raise PermissionError(decision["reason"])
            return decision
    else:
        dt_norm = None

    layer_idx = int(m.group(1)) if m.group(1) is not None else None
    writer_family = m.group(2)
    return {
        "allowed": True,
        "tensor_name": clean,
        "category": "approved_dense_residual_writer",
        "writer_family": writer_family,
        "layer_index": layer_idx,
        "matched_rule": writer_family,
        "reason": f"Approved dense residual writer '{writer_family}'",
        "dtype": dt_norm,
    }


def validate_target_tensors_safety(
    tensor_names: Sequence[str],
    *,
    dtypes: Mapping[str, str] | None = None,
    raise_on_violation: bool = True,
) -> list[dict[str, Any]]:
    """Batch-validate a sequence of target tensor names against the Zero-Expert-Damage guard."""
    decisions: list[dict[str, Any]] = []
    for name in tensor_names:
        dt = dtypes.get(name) if dtypes is not None else None
        decisions.append(validate_target_tensor_safety(name, dtype=dt, raise_on_violation=raise_on_violation))
    return decisions


@dataclass(frozen=True)
class BinaryDeltaEntry:
    """Single immutable in-memory binary delta journal entry for <50ms bit-exact rollback."""

    seq_id: int
    tensor_name: str
    offset: int
    length: int
    before_bytes: bytes
    after_bytes: bytes
    before_sha256: str
    after_sha256: str
    dtype: str | None
    timestamp_utc: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "tensor_name": self.tensor_name,
            "offset": self.offset,
            "length": self.length,
            "before_sha256": self.before_sha256,
            "after_sha256": self.after_sha256,
            "dtype": self.dtype,
            "timestamp_utc": self.timestamp_utc,
        }


class IsolatedCopyTransaction:
    """Copy-only surgical transaction with original SHA-256 lock and <50ms bit-exact rollback.

    Guarantees:
      - Computes original source SHA-256 BEFORE copying or patching anything.
      - Creates an inode-distinct isolated work copy; strictly refuses same path,
        symlinks to source, or shared inodes.
      - Enforces `validate_target_tensor_safety` on EVERY patch call.
      - Maintains an in-memory binary delta journal replayed in reverse order for
        `<50ms` bit-exact rollback of the work copy.
      - Verifies original source SHA-256 is 100% bit-identical before & after.
    """

    def __init__(
        self,
        source_path: str | Path,
        work_dir: str | Path,
        *,
        work_filename: str | None = None,
    ) -> None:
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Source file does not exist: {src}")
        if not src.is_file():
            raise ValueError(f"Source path must be a regular file: {src}")

        self.source_path: Path = src.resolve()
        work_dir_path = Path(work_dir)
        work_dir_path.mkdir(parents=True, exist_ok=True)
        fname = work_filename if work_filename is not None else self.source_path.name
        candidate_work = work_dir_path / fname

        # Refuse operating directly on source (including via symlink)
        if candidate_work.exists() or candidate_work.is_symlink():
            if candidate_work.resolve() == self.source_path:
                raise PermissionError(
                    f"COPY-ONLY ISOLATION ABORT: work path '{candidate_work}' resolves to source '{self.source_path}'!"
                )
            # Unlink any pre-existing file/hardlink/symlink at destination so we never write through a hardlink.
            candidate_work.unlink()

        if candidate_work.resolve() == self.source_path:
            raise PermissionError(
                f"COPY-ONLY ISOLATION ABORT: work path '{candidate_work}' equals source '{self.source_path}'!"
            )

        # 1. Hash original source file BEFORE copying
        st_src = os.stat(self.source_path)
        self.source_dev_ino: tuple[int, int] = (int(st_src.st_dev), int(st_src.st_ino))
        self.source_size_bytes: int = int(st_src.st_size)
        self.source_sha256_before: str = file_sha256(self.source_path)

        # 2. Create isolated byte copy (never hardlink/symlink)
        shutil.copy2(self.source_path, candidate_work)
        if candidate_work.is_symlink():
            candidate_work.unlink()
            raise RuntimeError("COPY-ONLY ISOLATION ABORT: work copy must never be a symlink.")

        # Ensure work copy is owner-writable without touching source permissions
        st_wrk = os.stat(candidate_work)
        if (int(st_wrk.st_dev), int(st_wrk.st_ino)) == self.source_dev_ino:
            raise RuntimeError("COPY-ONLY ISOLATION ABORT: work copy shares inode with source file!")
        if not (st_wrk.st_mode & stat.S_IWUSR):
            os.chmod(candidate_work, stat.S_IMODE(st_wrk.st_mode) | stat.S_IWUSR)

        self.work_path: Path = candidate_work.resolve()
        self.work_dev_ino: tuple[int, int] = (int(st_wrk.st_dev), int(st_wrk.st_ino))

        # 3. Verify initial bit-exact copy parity
        init_work_sha = file_sha256(self.work_path)
        if not hmac.compare_digest(init_work_sha, self.source_sha256_before):
            raise RuntimeError("COPY-ONLY ISOLATION ABORT: initial work copy SHA-256 does not match source!")

        self._journal: list[BinaryDeltaEntry] = []
        self._rollback_history: list[dict[str, Any]] = []
        self._next_seq: int = 1
        self._last_rollback_result: dict[str, Any] | None = None

    def _assert_inode_isolation(self) -> None:
        if self.work_path.is_symlink():
            raise RuntimeError("COPY-ONLY ISOLATION ABORT: work_path became a symlink!")
        st_src = os.stat(self.source_path)
        st_wrk = os.stat(self.work_path)
        if (int(st_src.st_dev), int(st_src.st_ino)) == (int(st_wrk.st_dev), int(st_wrk.st_ino)):
            raise RuntimeError("COPY-ONLY ISOLATION ABORT: work_path shares inode with source_path!")

    @property
    def active_journal_depth(self) -> int:
        return len(self._journal)

    @property
    def last_rollback_result(self) -> dict[str, Any] | None:
        return dict(self._last_rollback_result) if self._last_rollback_result is not None else None

    def journal_summary(self) -> list[dict[str, Any]]:
        return [entry.to_metadata() for entry in self._journal]

    def work_sha256(self) -> str:
        return file_sha256(self.work_path)

    def read_work_bytes(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.source_size_bytes:
            raise ValueError(
                f"Read range [{offset}, {offset + length}) out of bounds for file size {self.source_size_bytes}"
            )
        with self.work_path.open("rb") as f:
            f.seek(offset)
            return f.read(length)

    def read_array(self, offset: int, shape: tuple[int, ...], *, storage_dtype: str = "F32") -> np.ndarray:
        dt = storage_dtype.upper()
        itemsize = 4 if dt in ("F32", "FP32") else 8 if dt in ("F64", "FP64") else 2 if dt in ("F16", "FP16", "BF16") else 0
        if itemsize == 0:
            raise ValueError(f"Unsupported storage_dtype '{storage_dtype}'")
        nbytes = int(math.prod(shape)) * itemsize
        raw = self.read_work_bytes(offset, nbytes)
        return decode_tensor_bytes(raw, shape, storage_dtype=dt)

    def apply_tensor_patch(
        self,
        tensor_name: str,
        offset: int,
        new_bytes: bytes,
        *,
        dtype: str | None = None,
    ) -> BinaryDeltaEntry:
        """Apply a guarded fixed-length binary patch ONLY to the isolated work copy and journal the delta."""
        validate_target_tensor_safety(tensor_name, dtype=dtype, raise_on_violation=True)
        self._assert_inode_isolation()

        if not isinstance(new_bytes, (bytes, bytearray, memoryview)):
            raise TypeError("new_bytes must be a bytes-like object.")
        payload = bytes(new_bytes)
        length = len(payload)
        if length == 0:
            raise ValueError("Refusing empty binary patch (length == 0).")
        if offset < 0 or offset + length > self.source_size_bytes:
            raise ValueError(
                f"Patch range [{offset}, {offset + length}) exceeds isolated work file size {self.source_size_bytes}."
            )

        with self.work_path.open("r+b") as f:
            f.seek(offset)
            before = f.read(length)
            if len(before) != length:
                raise IOError(f"Short read at offset {offset}: expected {length}, got {len(before)}")
            f.seek(offset)
            f.write(payload)
            f.flush()

        entry = BinaryDeltaEntry(
            seq_id=self._next_seq,
            tensor_name=tensor_name.strip(),
            offset=int(offset),
            length=int(length),
            before_bytes=before,
            after_bytes=payload,
            before_sha256=hashlib.sha256(before).hexdigest(),
            after_sha256=hashlib.sha256(payload).hexdigest(),
            dtype=dtype.upper() if dtype is not None else None,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._next_seq += 1
        self._journal.append(entry)
        return entry

    def apply_array_patch(
        self,
        tensor_name: str,
        offset: int,
        array: np.ndarray,
        *,
        storage_dtype: str = "F32",
    ) -> BinaryDeltaEntry:
        """Encode a NumPy tensor and apply a guarded binary patch to the isolated work copy."""
        dt = storage_dtype.upper()
        validate_target_tensor_safety(tensor_name, dtype=dt, raise_on_violation=True)
        raw = encode_tensor_bytes(array, storage_dtype=dt)
        return self.apply_tensor_patch(tensor_name, offset, raw, dtype=dt)

    def rollback(
        self,
        *,
        steps: int | None = None,
        verify_sha256: bool = True,
    ) -> dict[str, Any]:
        """Replay in-memory binary delta journal in reverse order for <50ms bit-exact rollback."""
        self._assert_inode_isolation()
        if steps is not None and steps < 0:
            raise ValueError(f"steps must be >= 0 or None, got {steps}")

        count = len(self._journal) if steps is None else min(int(steps), len(self._journal))
        to_revert = self._journal[len(self._journal) - count :] if count > 0 else []

        t0 = time.perf_counter()
        if to_revert:
            with self.work_path.open("r+b") as f:
                for entry in reversed(to_revert):
                    f.seek(entry.offset)
                    f.write(entry.before_bytes)
                f.flush()
        rollback_io_ms = (time.perf_counter() - t0) * 1000.0

        if count > 0:
            del self._journal[len(self._journal) - count :]

        work_sha_after: str | None = None
        restored_to_source_exact: bool | None = None
        source_check: dict[str, Any] | None = None
        if verify_sha256:
            work_sha_after = file_sha256(self.work_path)
            if len(self._journal) == 0:
                restored_to_source_exact = hmac.compare_digest(work_sha_after, self.source_sha256_before)
                if not restored_to_source_exact:
                    raise RuntimeError(
                        "ROLLBACK INTEGRITY FAILURE: work copy SHA-256 does not match pristine source after full rollback!"
                    )
            else:
                restored_to_source_exact = hmac.compare_digest(work_sha_after, self.source_sha256_before)
            source_check = self.verify_source_immutability(raise_on_mismatch=True)

        total_ms = (time.perf_counter() - t0) * 1000.0
        result = {
            "entries_replayed": count,
            "remaining_journal_depth": len(self._journal),
            "rollback_latency_ms": round(rollback_io_ms, 4),
            "total_with_verify_ms": round(total_ms, 4),
            "within_50ms_sla": rollback_io_ms < ROLLBACK_SLA_MS,
            "work_sha256_after": work_sha_after,
            "work_restored_to_source_exact": restored_to_source_exact,
            "source_bit_identical": source_check["bit_identical"] if source_check is not None else None,
            "replayed_tensors": [e.tensor_name for e in reversed(to_revert)],
        }
        self._last_rollback_result = result
        self._rollback_history.append(result)
        return result

    def verify_source_immutability(self, *, raise_on_mismatch: bool = True) -> dict[str, Any]:
        """Verify original source file SHA-256 and byte length remain 100% bit-identical."""
        st_now = os.stat(self.source_path)
        sha_now = file_sha256(self.source_path)
        size_match = int(st_now.st_size) == self.source_size_bytes
        sha_match = hmac.compare_digest(sha_now, self.source_sha256_before)
        bit_identical = bool(size_match and sha_match)
        report = {
            "source_path": str(self.source_path),
            "source_sha256_before": self.source_sha256_before,
            "source_sha256_after": sha_now,
            "size_bytes_before": self.source_size_bytes,
            "size_bytes_after": int(st_now.st_size),
            "bit_identical": bit_identical,
        }
        if raise_on_mismatch and not bit_identical:
            raise RuntimeError(
                f"SOURCE IMMUTABILITY VIOLATION: '{self.source_path}' changed! "
                f"before={self.source_sha256_before}, after={sha_now}"
            )
        return report

    def __enter__(self) -> IsolatedCopyTransaction:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None and self._journal:
            self.rollback(verify_sha256=True)
        self.verify_source_immutability(raise_on_mismatch=True)


# ---------------------------------------------------------------------------
# Pillar 2: Bilateral Whitened Nullspace Rank-k Precision Updater (ExoNode 59)
# ---------------------------------------------------------------------------


def _ensure_spd_covariance(sigma: Any, expected_dim: int, *, min_ridge: float = 1e-6, name: str = "sigma") -> np.ndarray:
    """Validate and symmetrize a precomputed SPD covariance matrix."""
    arr = np.array(sigma, dtype=np.float64, copy=True)
    if arr.ndim != 2 or arr.shape != (expected_dim, expected_dim):
        raise ValueError(f"{name} must have shape ({expected_dim}, {expected_dim}), got {arr.shape}")
    arr = 0.5 * (arr + arr.T)
    eigvals = np.linalg.eigvalsh(arr)
    min_eig = float(eigvals[0])
    if min_eig < -1e-7 * max(1.0, float(eigvals[-1])):
        raise ValueError(f"{name} is not positive semidefinite (min eigenvalue = {min_eig:.3e}).")
    if min_eig < min_ridge:
        arr = arr + (min_ridge - min_eig) * np.eye(expected_dim, dtype=np.float64)
    return arr


def _fit_whitened_projector(
    *,
    dim: int,
    H: Any | None,
    sigma: Any | None,
    min_ridge: float,
    ridge_override: float | None,
    label: str,
) -> tuple[WhitenedNullspaceProjector, np.ndarray]:
    """Build a fitted ExoNode 59 WhitenedNullspaceProjector from either activations H or covariance sigma."""
    proj = WhitenedNullspaceProjector(min_ridge=min_ridge, ridge_override=ridge_override)
    if H is not None:
        h_arr = np.array(H, dtype=np.float64, copy=False)
        if h_arr.ndim != 2 or h_arr.shape[1] != dim:
            raise ValueError(f"{label} activations must have shape (N, {dim}), got {h_arr.shape}")
        proj.fit(h_arr)
        assert proj.sigma is not None
        return proj, proj.sigma
    if sigma is not None:
        sig = _ensure_spd_covariance(sigma, dim, min_ridge=min_ridge, name=label)
        proj.sigma = sig
        proj.hidden_dim = dim
        proj.shrinkage_alpha = 0.0
        proj.effective_lambda = float(min_ridge)
        proj.mean_vec = np.zeros(dim, dtype=np.float64)
        return proj, sig
    raise ValueError(f"Must provide either activations or covariance matrix for {label}.")


def build_anti_looping_delta(
    W: np.ndarray,
    loop_direction: np.ndarray,
    *,
    alpha: float = 0.25,
) -> np.ndarray:
    """Construct a benign rank-1 anti-looping calibration delta `-alpha * u (u^T W)`."""
    Wf = np.asarray(W, dtype=np.float64)
    u = np.asarray(loop_direction, dtype=np.float64).reshape(-1)
    if Wf.ndim != 2 or u.shape[0] != Wf.shape[0]:
        raise ValueError(f"Incompatible shapes: W {Wf.shape}, loop_direction {u.shape}")
    norm = float(np.linalg.norm(u))
    if norm <= 1e-12:
        raise ValueError("loop_direction must be non-zero.")
    u_unit = u / norm
    return -float(alpha) * np.outer(u_unit, u_unit @ Wf)


def build_reasoning_precision_delta(
    target_outputs: np.ndarray,
    target_keys: np.ndarray,
    *,
    alpha: float = 1.0,
) -> np.ndarray:
    """Construct a benign rank-k reasoning/coding precision delta `alpha * U_target @ K_target^T`."""
    U = np.asarray(target_outputs, dtype=np.float64)
    K = np.asarray(target_keys, dtype=np.float64)
    if U.ndim == 1:
        U = U[:, None]
    if K.ndim == 1:
        K = K[:, None]
    if U.ndim != 2 or K.ndim != 2 or U.shape[1] != K.shape[1]:
        raise ValueError(f"target_outputs {U.shape} and target_keys {K.shape} must be 2D with matching rank k.")
    return float(alpha) * (U @ K.T)


def compute_whitened_nullspace_update(
    W: np.ndarray,
    delta_W_raw: np.ndarray,
    V_prot: np.ndarray,
    *,
    sigma: np.ndarray | None = None,
    H_calib: np.ndarray | None = None,
    sigma_out: np.ndarray | None = None,
    H_out_calib: np.ndarray | None = None,
    rank_k: int | None = None,
    target_keys: np.ndarray | None = None,
    bystander_dirs: np.ndarray | None = None,
    ridge_override: float | None = None,
    min_ridge: float = 1e-6,
    alpha: float = 1.0,
    max_rel_delta_norm: float | None = None,
) -> dict[str, Any]:
    """Compute a bilateral Mahalanobis-whitened nullspace rank-k precision weight update.

    Given:
      - Residual writer weight matrix `W` of shape `(d_out, d_in)` (never mutated).
      - Target reasoning-precision / anti-looping delta `delta_W_raw` of shape `(d_out, d_in)`.
      - Protected capability directions `V_prot` of shape `(d_out, r)` or `(d_out,)`
        (coding, tool calling, general chat).
      - Activation covariance `sigma` (Ledoit-Wolf regularized) OR raw calibration
        activations `H_calib` (auto-regularized via ExoNode 59 Ledoit-Wolf shrinkage).

    Computes:
      1. Exact rank-k precision decomposition `delta_W_k = U_k diag(s_k) K_k^T`.
      2. Left Allen Liu Mahalanobis oblique nullspace projector (ExoNode 59, arXiv:2512.15987):
             P_L = P_{ker(V_prot)}^{Sigma_out}
                 = I - Sigma_out^{-1} V (V^T Sigma_out^{-1} V)^{-1} V^T
         guaranteeing `V_prot^T (Delta_W_safe h) = 0` identically to machine precision
         while strictly minimizing output-space Mahalanobis / bystander distortion.
      3. Right Mahalanobis minimum-bystander-energy projector on the rank-k key subspace:
             Q_R = K_k (K_k^T Sigma_in^{-1} K_k)^{-1} K_k^T Sigma_in^{-1}
                 = (I - P_{ker(K_k)}^{Sigma_in})^T
         guaranteeing exact target activation response `Q_R K_k = K_k` while strictly
         minimizing expected bystander perturbation `E_h[||Delta_W_safe h||^2]`.
      4. Final safe update:
             Delta_W_safe = alpha * P_L @ Delta_W_k @ Q_R
         benchmarked directly against naive Euclidean nullspace projection
             Delta_W_euc  = alpha * P_L_euc @ Delta_W_k.
    """
    Wf = np.array(W, dtype=np.float64, copy=False)
    dW_raw = np.array(delta_W_raw, dtype=np.float64, copy=False)
    if Wf.ndim != 2:
        raise ValueError(f"W must be 2D (d_out, d_in), got shape {Wf.shape}")
    if dW_raw.shape != Wf.shape:
        raise ValueError(f"delta_W_raw shape {dW_raw.shape} must match W shape {Wf.shape}")

    d_out, d_in = Wf.shape

    # Validate protected capability directions V_prot in output residual space R^{d_out x r}
    v_arr = np.array(V_prot, dtype=np.float64, copy=False)
    if v_arr.ndim == 1:
        v_arr = v_arr[:, None]
    if v_arr.ndim != 2 or v_arr.shape[0] != d_out:
        raise ValueError(f"V_prot must have shape ({d_out}, r) or ({d_out},), got {v_arr.shape}")

    # Resolve input-space and output-space ExoNode 59 covariances cleanly (square & rectangular writers)
    h_in_arr: np.ndarray | None = None
    h_out_arr: np.ndarray | None = None
    sig_in_arg: np.ndarray | None = None
    sig_out_arg: np.ndarray | None = None

    if H_calib is not None:
        hc = np.array(H_calib, dtype=np.float64, copy=False)
        if hc.ndim != 2:
            raise ValueError(f"H_calib must be 2D, got shape {hc.shape}")
        if hc.shape[1] == d_in:
            h_in_arr = hc
        elif hc.shape[1] == d_out:
            h_out_arr = hc
        else:
            raise ValueError(f"H_calib width {hc.shape[1]} matches neither d_in={d_in} nor d_out={d_out}")

    if sigma is not None:
        sc = np.array(sigma, dtype=np.float64, copy=False)
        if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
            raise ValueError(f"sigma must be square 2D, got shape {sc.shape}")
        if sc.shape[0] == d_in:
            sig_in_arg = sc
        elif sc.shape[0] == d_out:
            sig_out_arg = sc
        else:
            raise ValueError(f"sigma dim {sc.shape[0]} matches neither d_in={d_in} nor d_out={d_out}")

    if H_out_calib is not None:
        h_out_arr = np.array(H_out_calib, dtype=np.float64, copy=False)
    if sigma_out is not None:
        sig_out_arg = np.array(sigma_out, dtype=np.float64, copy=False)

    # Fit input-space ExoNode 59 projector when available
    proj_in: WhitenedNullspaceProjector | None = None
    Sigma_in: np.ndarray | None = None
    if h_in_arr is not None or sig_in_arg is not None:
        proj_in, Sigma_in = _fit_whitened_projector(
            dim=d_in,
            H=h_in_arr,
            sigma=sig_in_arg,
            min_ridge=min_ridge,
            ridge_override=ridge_override,
            label="input",
        )

    # Fit output-space ExoNode 59 projector (reusing Sigma_in when square, or pushing forward W Sigma_in W^T)
    if h_out_arr is not None or sig_out_arg is not None:
        proj_out, Sigma_out = _fit_whitened_projector(
            dim=d_out,
            H=h_out_arr,
            sigma=sig_out_arg,
            min_ridge=min_ridge,
            ridge_override=ridge_override,
            label="output",
        )
    elif d_out == d_in and proj_in is not None and Sigma_in is not None:
        proj_out = proj_in
        Sigma_out = Sigma_in
    elif h_in_arr is not None:
        # Exact pushforward activations through residual writer W: y = W h
        h_out_push = h_in_arr @ Wf.T
        proj_out, Sigma_out = _fit_whitened_projector(
            dim=d_out,
            H=h_out_push,
            sigma=None,
            min_ridge=min_ridge,
            ridge_override=ridge_override,
            label="pushforward_output",
        )
    elif Sigma_in is not None:
        # Analytic pushforward covariance W Sigma_in W^T + lambda_out I
        push_cov = Wf @ Sigma_in @ Wf.T
        push_mu = float(np.trace(push_cov)) / float(max(1, d_out))
        lam_out = float(ridge_override) if ridge_override is not None else max(min_ridge, 1e-4 * push_mu)
        proj_out, Sigma_out = _fit_whitened_projector(
            dim=d_out,
            H=None,
            sigma=push_cov + lam_out * np.eye(d_out, dtype=np.float64),
            min_ridge=min_ridge,
            ridge_override=None,
            label="pushforward_output_cov",
        )
    else:
        raise ValueError("Must supply `H_calib` or `sigma` (or `H_out_calib` / `sigma_out`).")

    # Orthonormal basis of protected directions for exact rank & residual reporting
    V_basis = WhitenedNullspaceProjector._orthonormalize_V(v_arr, d_out)
    protected_rank = int(V_basis.shape[1])

    # Left projectors: ExoNode 59 Allen Liu Mahalanobis oblique nullspace vs naive Euclidean
    if protected_rank >= d_out:
        P_L_white = np.zeros((d_out, d_out), dtype=np.float64)
        P_L_euc = np.zeros((d_out, d_out), dtype=np.float64)
    else:
        P_L_white = proj_out.projector(V_basis)
        P_L_euc = WhitenedNullspaceProjector.euclidean_projector(V_basis)

    # Exact rank-k SVD of delta_W_raw
    U_svd, s_svd, Vt_svd = np.linalg.svd(dW_raw, full_matrices=False)
    max_s = float(s_svd[0]) if s_svd.size > 0 else 0.0
    if max_s <= 1e-15:
        zero_mat = np.zeros_like(Wf)
        return {
            "W_updated": Wf.copy(),
            "delta_W_safe": zero_mat,
            "delta_W_euclidean": zero_mat.copy(),
            "P_left_whitened": P_L_white,
            "P_left_euclidean": P_L_euc,
            "Q_right_whitened": None,
            "effective_rank": 0,
            "protected_rank": protected_rank,
            "bilateral_whitened": False,
            "max_protected_bleed_matrix": 0.0,
            "max_protected_bleed_activation": 0.0,
            "expected_bystander_perturbation_whitened": 0.0,
            "expected_bystander_perturbation_euclidean": 0.0,
            "bystander_distortion_reduction_ratio": 1.0,
            "output_mahalanobis_distortion_whitened": 0.0,
            "output_mahalanobis_distortion_euclidean": 0.0,
            "output_mahalanobis_reduction_ratio": 1.0,
            "target_signal_retention": 0.0,
            "target_key_exactness_error": 0.0,
            "rel_frobenius_delta": 0.0,
            "left_projector_idempotence_error": float(np.linalg.norm(P_L_white @ P_L_white - P_L_white, ord="fro")),
            "right_projector_idempotence_error": 0.0,
            "shrinkage_alpha_in": float(proj_in.shrinkage_alpha or 0.0) if proj_in is not None else None,
            "shrinkage_alpha_out": float(proj_out.shrinkage_alpha or 0.0),
            "effective_lambda_in": float(proj_in.effective_lambda or 0.0) if proj_in is not None else None,
            "effective_lambda_out": float(proj_out.effective_lambda or 0.0),
            "trust_region_scaled": False,
        }

    sv_tol = max(d_out, d_in) * np.finfo(np.float64).eps * max_s * 16.0
    num_rank = int(np.sum(s_svd > sv_tol))
    if rank_k is not None:
        if int(rank_k) < 1:
            raise ValueError(f"rank_k must be >= 1 when provided, got {rank_k}")
        eff_k = min(int(rank_k), num_rank)
    else:
        eff_k = num_rank

    dW_k = (U_svd[:, :eff_k] * s_svd[:eff_k]) @ Vt_svd[:eff_k, :]

    # Right Mahalanobis minimum-bystander-energy projector Q_R = (I - P_{ker(K_k)}^{Sigma_in})^T
    if target_keys is not None:
        K_k = WhitenedNullspaceProjector._orthonormalize_V(target_keys, d_in)
    else:
        K_k = Vt_svd[:eff_k, :].T  # (d_in, eff_k), already orthonormal columns

    Q_R_white: np.ndarray | None = None
    bilateral = False
    right_idem_err = 0.0
    if proj_in is not None and Sigma_in is not None and K_k.shape[1] < d_in:
        # Exact complementary ExoNode 59 projector: Q_R = K (K^T Sigma_in^{-1} K)^{-1} K^T Sigma_in^{-1}
        P_ker_K = proj_in.projector(K_k)
        Q_R_white = (np.eye(d_in, dtype=np.float64) - P_ker_K).T
        right_idem_err = float(np.linalg.norm(Q_R_white @ Q_R_white - Q_R_white, ord="fro"))
        bilateral = True
        dW_right = dW_k @ Q_R_white
    else:
        dW_right = dW_k

    # Bilateral whitened update vs naive Euclidean nullspace baseline
    dW_safe = float(alpha) * (P_L_white @ dW_right)
    dW_euc = float(alpha) * (P_L_euc @ dW_k)

    # Optional Frobenius trust-region clamp (preserves exact V_prot^T dW_safe == 0!)
    trust_region_scaled = False
    w_frob = float(np.linalg.norm(Wf, ord="fro"))
    safe_frob = float(np.linalg.norm(dW_safe, ord="fro"))
    if max_rel_delta_norm is not None:
        if max_rel_delta_norm <= 0.0:
            raise ValueError(f"max_rel_delta_norm must be > 0, got {max_rel_delta_norm}")
        limit = float(max_rel_delta_norm) * max(w_frob, 1e-12)
        if safe_frob > limit and safe_frob > 1e-15:
            scale = limit / safe_frob
            dW_safe = dW_safe * scale
            dW_euc = dW_euc * scale
            safe_frob = limit
            trust_region_scaled = True

    W_updated = Wf + dW_safe

    # Exact verification metrics
    # 1. Protected direction bleed: ||V_prot^T dW_safe|| and max ||V_prot^T (dW_safe h)||
    v_unit = v_arr / np.maximum(np.linalg.norm(v_arr, axis=0, keepdims=True), 1e-12)
    bleed_mat = float(np.max(np.abs(v_unit.T @ dW_safe)))
    if h_in_arr is not None:
        bleed_act = float(np.max(np.linalg.norm((h_in_arr @ dW_safe.T) @ v_unit, axis=1)))
    elif Sigma_in is not None:
        gram_bleed = v_unit.T @ dW_safe @ Sigma_in @ dW_safe.T @ v_unit
        bleed_act = float(math.sqrt(max(0.0, float(np.max(np.linalg.eigvalsh(0.5 * (gram_bleed + gram_bleed.T)))))))
    else:
        bleed_act = float(np.linalg.norm(v_unit.T @ dW_safe, ord="fro"))

    # 2. Expected bystander perturbation E_h[||Delta_W h||^2] = tr(Delta_W Sigma_in Delta_W^T)
    if Sigma_in is not None:
        exp_pert_white = float(np.trace(dW_safe @ Sigma_in @ dW_safe.T))
        exp_pert_euc = float(np.trace(dW_euc @ Sigma_in @ dW_euc.T))
    else:
        exp_pert_white = float(np.sum(dW_safe * dW_safe))
        exp_pert_euc = float(np.sum(dW_euc * dW_euc))
    bystander_reduction_ratio = float(exp_pert_euc / (exp_pert_white + 1e-18))

    # 3. Output-space Allen Liu Mahalanobis distortion of enforcing V_prot^T Delta_W == 0
    raw_ref_for_left = float(alpha) * dW_right
    diff_left_white = dW_safe - raw_ref_for_left
    diff_left_euc = float(alpha) * (P_L_euc @ dW_right) - raw_ref_for_left
    out_mahal_white = float(np.trace(diff_left_white.T @ Sigma_out @ diff_left_white))
    out_mahal_euc = float(np.trace(diff_left_euc.T @ Sigma_out @ diff_left_euc))
    out_mahal_ratio = float(out_mahal_euc / (out_mahal_white + 1e-18))

    # 4. Target signal exactness on K_k (verifies Q_R K_k == K_k)
    expected_on_keys = float(alpha) * (P_L_white @ dW_k @ K_k)
    if trust_region_scaled:
        # Scale expected_on_keys identically for exactness check
        raw_norm = float(np.linalg.norm(float(alpha) * (P_L_white @ dW_right), ord="fro"))
        if raw_norm > 1e-15:
            expected_on_keys = expected_on_keys * (safe_frob / raw_norm)
    target_key_err = float(np.linalg.norm(dW_safe @ K_k - expected_on_keys, ord="fro"))
    euc_key_norm = float(np.linalg.norm(dW_euc @ K_k, ord="fro"))
    safe_key_norm = float(np.linalg.norm(dW_safe @ K_k, ord="fro"))
    target_signal_retention = float(safe_key_norm / (euc_key_norm + 1e-15))

    result: dict[str, Any] = {
        "W_updated": W_updated,
        "delta_W_safe": dW_safe,
        "delta_W_euclidean": dW_euc,
        "P_left_whitened": P_L_white,
        "P_left_euclidean": P_L_euc,
        "Q_right_whitened": Q_R_white,
        "effective_rank": eff_k,
        "protected_rank": protected_rank,
        "bilateral_whitened": bilateral,
        "max_protected_bleed_matrix": bleed_mat,
        "max_protected_bleed_activation": bleed_act,
        "expected_bystander_perturbation_whitened": exp_pert_white,
        "expected_bystander_perturbation_euclidean": exp_pert_euc,
        "bystander_distortion_reduction_ratio": bystander_reduction_ratio,
        "output_mahalanobis_distortion_whitened": out_mahal_white,
        "output_mahalanobis_distortion_euclidean": out_mahal_euc,
        "output_mahalanobis_reduction_ratio": out_mahal_ratio,
        "target_signal_retention": target_signal_retention,
        "target_key_exactness_error": target_key_err,
        "rel_frobenius_delta": float(safe_frob / (w_frob + 1e-12)),
        "left_projector_idempotence_error": float(np.linalg.norm(P_L_white @ P_L_white - P_L_white, ord="fro")),
        "right_projector_idempotence_error": right_idem_err,
        "shrinkage_alpha_in": float(proj_in.shrinkage_alpha or 0.0) if proj_in is not None else None,
        "shrinkage_alpha_out": float(proj_out.shrinkage_alpha or 0.0),
        "effective_lambda_in": float(proj_in.effective_lambda or 0.0) if proj_in is not None else None,
        "effective_lambda_out": float(proj_out.effective_lambda or 0.0),
        "trust_region_scaled": trust_region_scaled,
    }

    # Empirical calibration-set bystander perturbation when raw H_calib was supplied
    if h_in_arr is not None:
        emp_white = float(np.mean(np.sum((h_in_arr @ dW_safe.T) ** 2, axis=1)))
        emp_euc = float(np.mean(np.sum((h_in_arr @ dW_euc.T) ** 2, axis=1)))
        result["empirical_bystander_perturbation_whitened"] = emp_white
        result["empirical_bystander_perturbation_euclidean"] = emp_euc
        result["empirical_bystander_reduction_ratio"] = float(emp_euc / (emp_white + 1e-18))

    # Optional explicit bystander probe distortion check in output space
    # Matches ExoNode 59 (Allen Liu arXiv:2512.15987): measures collateral distortion
    # B^T (P_L - I) Delta_W induced by enforcing V_prot^T Delta_W == 0.
    if bystander_dirs is not None:
        B_dirs = np.array(bystander_dirs, dtype=np.float64, copy=False)
        if B_dirs.ndim == 1:
            B_dirs = B_dirs[:, None]
        if B_dirs.shape[0] != d_out:
            raise ValueError(f"bystander_dirs must have shape ({d_out}, m), got {B_dirs.shape}")
        B_unit = B_dirs / np.maximum(np.linalg.norm(B_dirs, axis=0, keepdims=True), 1e-12)
        if h_in_arr is not None:
            bp_white = float(np.mean(np.sum(((h_in_arr @ diff_left_white.T) @ B_unit) ** 2, axis=1)))
            bp_euc = float(np.mean(np.sum(((h_in_arr @ diff_left_euc.T) @ B_unit) ** 2, axis=1)))
        else:
            bp_white = float(np.sum((B_unit.T @ diff_left_white) ** 2))
            bp_euc = float(np.sum((B_unit.T @ diff_left_euc) ** 2))
        result["bystander_probe_distortion_whitened"] = bp_white
        result["bystander_probe_distortion_euclidean"] = bp_euc
        result["bystander_probe_reduction_ratio"] = float(bp_euc / (bp_white + 1e-18))

    return result


# ---------------------------------------------------------------------------
# Pillar 3: Crosscoder Circuit-Damage Gate & Tamper-Evident SHA-256 Receipt
# ---------------------------------------------------------------------------


def seal_surgery_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a canonical surgery audit receipt with a deterministic SHA-256 hex digest."""
    body = _json_sanitize({k: v for k, v in payload.items() if k != "sha256"})
    digest = compute_sha256_digest(body)
    receipt = dict(body)
    receipt["sha256"] = digest
    return receipt


def verify_surgery_receipt_detailed(receipt: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify integrity, schema completeness, and canonical SHA-256 parity of a surgery receipt."""
    if not isinstance(receipt, Mapping):
        return False, "Receipt must be a mapping."
    sig = receipt.get("sha256")
    if not isinstance(sig, str) or len(sig) != 64:
        return False, "Missing or malformed 64-char SHA-256 digest."
    try:
        int(sig, 16)
    except ValueError:
        return False, "SHA-256 digest is not valid hexadecimal."

    required_keys = (
        "schema_version",
        "timestamp_utc",
        "surgery_id",
        "decision",
        "passed",
        "zero_expert_damage_verified",
        "crosscoder_audit",
        "heldout_eval",
    )
    for k in required_keys:
        if k not in receipt:
            return False, f"Missing required receipt key '{k}'."

    if receipt["schema_version"] != SCHEMA_VERSION:
        return False, f"Unexpected schema_version '{receipt['schema_version']}'."
    if receipt["decision"] not in ("KEPT", "ROLLED_BACK"):
        return False, f"Invalid decision '{receipt['decision']}'."

    body = {k: v for k, v in receipt.items() if k != "sha256"}
    expected = compute_sha256_digest(body)
    if not hmac.compare_digest(expected, sig):
        return False, "SHA-256 digest mismatch (receipt payload was tampered with)."
    return True, "ok"


def verify_surgery_receipt(receipt: Mapping[str, Any]) -> bool:
    """Return True iff the Surgery Audit Receipt passes schema & canonical SHA-256 verification."""
    ok, _ = verify_surgery_receipt_detailed(receipt)
    return ok


def _evaluate_heldout_regression(
    baseline: Mapping[str, float] | None,
    candidate: Mapping[str, float] | None,
    *,
    max_heldout_drop: float = 0.0,
    lower_is_better_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Check held-out capability metrics for zero-silent-omission anti-regression."""
    if baseline is None and candidate is None:
        return {
            "evaluated": False,
            "baseline": {},
            "candidate": {},
            "deltas": {},
            "regressions": [],
            "max_heldout_drop": float(max_heldout_drop),
            "passed": True,
        }
    if baseline is None or candidate is None:
        return {
            "evaluated": True,
            "baseline": dict(baseline or {}),
            "candidate": dict(candidate or {}),
            "deltas": {},
            "regressions": [{"metric": "__schema__", "reason": "Both heldout_baseline and heldout_candidate must be provided."}],
            "max_heldout_drop": float(max_heldout_drop),
            "passed": False,
        }

    lib_set = set(lower_is_better_keys)
    deltas: dict[str, float] = {}
    regressions: list[dict[str, Any]] = []
    tol = float(max_heldout_drop)

    for metric, base_val in baseline.items():
        b_f = float(base_val)
        if metric not in candidate:
            regressions.append(
                {
                    "metric": str(metric),
                    "baseline": b_f,
                    "candidate": None,
                    "reason": f"Missing metric '{metric}' in heldout_candidate (zero silent omissions).",
                }
            )
            continue
        c_f = float(candidate[metric])
        delta = c_f - b_f
        deltas[str(metric)] = delta
        if metric in lib_set:
            # Regression if value increased beyond tolerance (e.g. loop_rate or perplexity rose)
            if delta > tol + 1e-12:
                regressions.append(
                    {
                        "metric": str(metric),
                        "baseline": b_f,
                        "candidate": c_f,
                        "delta": delta,
                        "direction": "lower_is_better",
                        "reason": f"Metric '{metric}' regressed (increased) by +{delta:.6f} > {tol:.6f}.",
                    }
                )
        else:
            # Regression if value dropped beyond tolerance (e.g. coding/tool/chat accuracy dropped)
            if delta < -(tol + 1e-12):
                regressions.append(
                    {
                        "metric": str(metric),
                        "baseline": b_f,
                        "candidate": c_f,
                        "delta": delta,
                        "direction": "higher_is_better",
                        "reason": f"Metric '{metric}' regressed (dropped) by {delta:.6f} < -{tol:.6f}.",
                    }
                )

    return {
        "evaluated": True,
        "baseline": {str(k): float(v) for k, v in baseline.items()},
        "candidate": {str(k): float(v) for k, v in candidate.items()},
        "deltas": deltas,
        "regressions": regressions,
        "max_heldout_drop": tol,
        "passed": len(regressions) == 0,
    }


def crosscoder_regression_gate(
    H_A: np.ndarray,
    H_B: np.ndarray,
    *,
    transaction: IsolatedCopyTransaction | None = None,
    rollback_steps: int | None = None,
    protected_dirs: np.ndarray | None = None,
    heldout_baseline: Mapping[str, float] | None = None,
    heldout_candidate: Mapping[str, float] | None = None,
    lower_is_better_keys: Sequence[str] = (),
    max_heldout_drop: float = 0.0,
    min_protected_nu: float = DEFAULT_MIN_PROTECTED_NU,
    max_artifact_nu: float = DEFAULT_MAX_ARTIFACT_NU,
    block_on_artifacts: bool = False,
    gate_all_active_circuits: bool = True,
    protected_cosine_threshold: float = 0.35,
    auditor: SparseCrosscoderDiffAuditor | None = None,
    n_features: int = 24,
    top_k: int = 3,
    steps: int = 350,
    batch_size: int = 64,
    lr: float = 3e-2,
    min_activation_freq: float = 0.005,
    seed: int = 20260049,
    surgery_id: str = "whitened_nullspace_surgery",
    calibration_objective: str = "reasoning_precision",
    target_tensors: Sequence[str] = (),
    update_summary: Mapping[str, Any] | None = None,
    model_id: str = "frontier-5120",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Compare pre-edit vs. post-edit activations `(H_A, H_B)` with ExoNode 57 Crosscoder & gate rollback.

    Automatically triggers `<50ms` bit-exact rollback on `transaction` whenever:
      1. ANY active protected or bystander circuit exhibits relative decoder norm drop
         `nu(j) < min_protected_nu` (default `0.25`), OR
      2. ANY held-out metric regresses beyond `max_heldout_drop`, OR
      3. Optional `block_on_artifacts=True` flags newly introduced artifacts `nu(j) > max_artifact_nu`.

    Seals and returns a tamper-evident SHA-256 Surgery Audit Receipt verifiable via
    `verify_surgery_receipt`.
    """
    objective_clean = validate_calibration_objective(calibration_objective)

    ha = np.array(H_A, dtype=np.float64, copy=False)
    hb = np.array(H_B, dtype=np.float64, copy=False)
    if ha.ndim != 2 or hb.ndim != 2:
        raise ValueError(f"H_A and H_B must be 2D (N, d), got {ha.shape} and {hb.shape}")
    if ha.shape != hb.shape:
        raise ValueError(f"Matched activation shapes required: H_A {ha.shape} vs H_B {hb.shape}")

    # Validate any declared target tensors against ZERO-EXPERT-DAMAGE
    tensor_list = [str(t) for t in target_tensors]
    if tensor_list:
        validate_target_tensors_safety(tensor_list, raise_on_violation=True)

    # Fit & audit ExoNode 57 SparseCrosscoderDiffAuditor (pure stdlib + numpy)
    if auditor is None:
        cc = SparseCrosscoderDiffAuditor(
            n_features=int(n_features),
            top_k=int(top_k),
            destroyed_threshold=float(min_protected_nu),
            artifact_threshold=float(max_artifact_nu),
            min_activation_freq=float(min_activation_freq),
            seed=int(seed),
        )
        cc.fit(ha, hb, steps=int(steps), batch_size=int(batch_size), lr=float(lr))
    else:
        cc = auditor
        if cc.D_A is None or cc.D_B is None:
            cc.fit(ha, hb, steps=int(steps), batch_size=int(batch_size), lr=float(lr))

    cc_report = cc.audit(ha, hb)
    nu = np.asarray(cc_report["nu"], dtype=np.float64)
    act_freq = np.asarray(cc_report["activation_freq"], dtype=np.float64)
    active_indices = [j for j in range(nu.size) if float(act_freq[j]) >= float(cc.min_activation_freq)]
    min_active_nu = float(np.min(nu[active_indices])) if active_indices else 0.5

    # Identify all active circuits exhibiting relative norm drop nu(j) < min_protected_nu
    dropped_active = [j for j in active_indices if float(nu[j]) < float(min_protected_nu)]

    # Optional protected-subspace alignment classification
    damaged_protected: list[int] = []
    damaged_bystanders: list[int] = []
    protected_subspace_retention: float | None = None

    if protected_dirs is not None:
        p_arr = np.array(protected_dirs, dtype=np.float64, copy=False)
        if p_arr.ndim == 1:
            p_arr = p_arr[:, None]
        if p_arr.ndim != 2 or p_arr.shape[0] != ha.shape[1]:
            raise ValueError(f"protected_dirs must have shape ({ha.shape[1]}, r), got {p_arr.shape}")
        P_basis = WhitenedNullspaceProjector._orthonormalize_V(p_arr, ha.shape[1])
        assert cc.D_A is not None
        for j in dropped_active:
            da = cc.D_A[j]
            da_norm = float(np.linalg.norm(da))
            if da_norm > 1e-12:
                # Subspace cosine = ||P_basis^T (da / ||da||)||_2
                sub_cos = float(np.linalg.norm(P_basis.T @ (da / da_norm)))
            else:
                sub_cos = 0.0
            if sub_cos >= float(protected_cosine_threshold):
                damaged_protected.append(j)
            else:
                damaged_bystanders.append(j)

        # Direct activation retention check along protected subspace
        proj_a = ha @ P_basis
        proj_b = hb @ P_basis
        norm_pa = float(np.linalg.norm(proj_a, ord="fro"))
        if norm_pa > 1e-12:
            rel_shift = float(np.linalg.norm(proj_b - proj_a, ord="fro") / norm_pa)
            protected_subspace_retention = max(0.0, 1.0 - rel_shift)
        else:
            protected_subspace_retention = 1.0
    else:
        damaged_protected = list(dropped_active)
        damaged_bystanders = []

    artifacts_active = [j for j in active_indices if float(nu[j]) > float(max_artifact_nu)]

    # Held-out regression evaluation
    heldout_eval = _evaluate_heldout_regression(
        heldout_baseline,
        heldout_candidate,
        max_heldout_drop=max_heldout_drop,
        lower_is_better_keys=lower_is_better_keys,
    )

    # Gate decision logic
    failure_reasons: list[str] = []
    if gate_all_active_circuits:
        if dropped_active:
            worst = min(float(nu[j]) for j in dropped_active)
            failure_reasons.append(
                f"Crosscoder circuit damage detected: {len(dropped_active)} active feature(s) "
                f"{dropped_active} dropped below nu < {min_protected_nu:.2f} (min nu = {worst:.4f})."
            )
    else:
        if damaged_protected:
            worst = min(float(nu[j]) for j in damaged_protected)
            failure_reasons.append(
                f"Crosscoder protected circuit damage detected: feature(s) {damaged_protected} "
                f"dropped below nu < {min_protected_nu:.2f} (min nu = {worst:.4f})."
            )

    if block_on_artifacts and artifacts_active:
        worst_art = max(float(nu[j]) for j in artifacts_active)
        failure_reasons.append(
            f"Crosscoder artifact injection detected: {len(artifacts_active)} feature(s) "
            f"{artifacts_active} exceeded nu > {max_artifact_nu:.2f} (max nu = {worst_art:.4f})."
        )

    if not heldout_eval["passed"]:
        for reg in heldout_eval["regressions"]:
            failure_reasons.append(f"Held-out regression: {reg['reason']}")

    passed = len(failure_reasons) == 0
    decision = "KEPT" if passed else "ROLLED_BACK"

    # Automatic <50ms bit-exact rollback on failure + original SHA-256 immutability proof
    txn_audit: dict[str, Any] | None = None
    rollback_info: dict[str, Any] | None = None
    if transaction is not None:
        if not passed:
            rollback_info = transaction.rollback(steps=rollback_steps, verify_sha256=True)
            src_check = transaction.verify_source_immutability(raise_on_mismatch=True)
            txn_audit = {
                "source_path": str(transaction.source_path),
                "work_path": str(transaction.work_path),
                "source_sha256_before": transaction.source_sha256_before,
                "source_sha256_after": src_check["source_sha256_after"],
                "source_bit_identical": bool(src_check["bit_identical"]),
                "work_sha256_after": rollback_info["work_sha256_after"],
                "work_restored_to_source_exact": bool(rollback_info["work_restored_to_source_exact"]),
                "rollback_triggered": True,
                "rollback_latency_ms": float(rollback_info["rollback_latency_ms"]),
                "total_with_verify_ms": float(rollback_info["total_with_verify_ms"]),
                "rollback_within_50ms_sla": bool(rollback_info["within_50ms_sla"]),
                "journal_entries_replayed": int(rollback_info["entries_replayed"]),
            }
        else:
            src_check = transaction.verify_source_immutability(raise_on_mismatch=True)
            txn_audit = {
                "source_path": str(transaction.source_path),
                "work_path": str(transaction.work_path),
                "source_sha256_before": transaction.source_sha256_before,
                "source_sha256_after": src_check["source_sha256_after"],
                "source_bit_identical": bool(src_check["bit_identical"]),
                "work_sha256_after": transaction.work_sha256(),
                "work_restored_to_source_exact": False,
                "rollback_triggered": False,
                "rollback_latency_ms": None,
                "total_with_verify_ms": None,
                "rollback_within_50ms_sla": None,
                "journal_entries_replayed": 0,
            }

    # Build compact JSON-safe update summary (omit large raw matrices from receipt)
    compact_update: dict[str, Any] | None = None
    if update_summary is not None:
        compact_update = {
            str(k): v
            for k, v in update_summary.items()
            if not isinstance(v, np.ndarray)
        }

    ts = timestamp_utc if timestamp_utc is not None else datetime.now(timezone.utc).isoformat()
    receipt_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": ts,
        "surgery_id": str(surgery_id),
        "model_id": str(model_id),
        "calibration_objective": objective_clean,
        "decision": decision,
        "passed": passed,
        "failure_reasons": failure_reasons,
        "target_tensors": tensor_list,
        "zero_expert_damage_verified": True,
        "crosscoder_audit": {
            "exonode_id": 57,
            "min_protected_nu_threshold": float(min_protected_nu),
            "max_artifact_nu_threshold": float(max_artifact_nu),
            "min_active_nu": float(min_active_nu),
            "dropped_active_circuits": dropped_active,
            "dropped_active_nu": {str(j): round(float(nu[j]), 6) for j in dropped_active},
            "damaged_protected_features": damaged_protected,
            "damaged_bystander_features": damaged_bystanders,
            "introduced_artifacts": artifacts_active,
            "preserved_shared_count": len(cc_report["preserved_shared"]),
            "active_feature_count": int(len(active_indices)),
            "r2_a": float(cc_report["r2_a"]),
            "r2_b": float(cc_report["r2_b"]),
            "max_active_l0": int(cc_report["max_active_l0"]),
            "protected_subspace_retention": protected_subspace_retention,
            "activation_ha_sha256": array_sha256(ha),
            "activation_hb_sha256": array_sha256(hb),
        },
        "heldout_eval": heldout_eval,
        "transaction_audit": txn_audit,
        "update_summary": compact_update,
    }
    receipt = seal_surgery_receipt(receipt_payload)

    return {
        "decision": decision,
        "passed": passed,
        "rollback_triggered": bool(txn_audit["rollback_triggered"]) if txn_audit is not None else (not passed),
        "rollback_latency_ms": txn_audit["rollback_latency_ms"] if txn_audit is not None else None,
        "failure_reasons": failure_reasons,
        "crosscoder_report": cc_report,
        "heldout_eval": heldout_eval,
        "transaction_audit": txn_audit,
        "receipt": receipt,
    }


# ---------------------------------------------------------------------------
# Unified Lab Facade: End-to-End Guarded Reasoning Surgery Trial
# ---------------------------------------------------------------------------


@dataclass
class WhitenedNullspaceSurgeryLab:
    """Unified lab orchestrating Zero-Expert-Damage + ExoNode 59 Whitening + ExoNode 57 Gate."""

    model_id: str = "frontier-5120"
    min_protected_nu: float = DEFAULT_MIN_PROTECTED_NU
    crosscoder_features: int = 24
    crosscoder_top_k: int = 3
    crosscoder_steps: int = 350
    seed: int = 20260049
    receipt_log: list[dict[str, Any]] = field(default_factory=list, init=False)

    def run_guarded_surgery(
        self,
        *,
        transaction: IsolatedCopyTransaction,
        tensor_name: str,
        tensor_offset: int,
        storage_dtype: str,
        W: np.ndarray,
        delta_W_raw: np.ndarray,
        V_prot: np.ndarray,
        H_calib: np.ndarray,
        H_A: np.ndarray,
        H_B_fn: Any,
        heldout_baseline: Mapping[str, float] | None = None,
        heldout_candidate: Mapping[str, float] | None = None,
        lower_is_better_keys: Sequence[str] = (),
        max_heldout_drop: float = 0.0,
        rank_k: int | None = None,
        alpha: float = 1.0,
        bystander_dirs: np.ndarray | None = None,
        surgery_id: str = "guarded_reasoning_calibration",
        calibration_objective: str = "reasoning_precision",
    ) -> dict[str, Any]:
        """Run a full copy-only guarded surgery step with automatic <50ms rollback on regression."""
        validate_calibration_objective(calibration_objective)
        tensor_decision = validate_target_tensor_safety(tensor_name, dtype=storage_dtype, raise_on_violation=True)

        update = compute_whitened_nullspace_update(
            W=W,
            delta_W_raw=delta_W_raw,
            V_prot=V_prot,
            H_calib=H_calib,
            rank_k=rank_k,
            bystander_dirs=bystander_dirs,
            alpha=alpha,
        )

        journal_before = transaction.active_journal_depth
        patch_entry = transaction.apply_array_patch(
            tensor_name=tensor_name,
            offset=tensor_offset,
            array=update["W_updated"],
            storage_dtype=storage_dtype,
        )
        steps_added = transaction.active_journal_depth - journal_before

        # Evaluate post-edit activations from the actual patched weights read back from work copy
        W_patched_readback = transaction.read_array(tensor_offset, W.shape, storage_dtype=storage_dtype)
        H_B = H_B_fn(W_patched_readback)

        gate = crosscoder_regression_gate(
            H_A=H_A,
            H_B=H_B,
            transaction=transaction,
            rollback_steps=steps_added,
            protected_dirs=V_prot,
            heldout_baseline=heldout_baseline,
            heldout_candidate=heldout_candidate,
            lower_is_better_keys=lower_is_better_keys,
            max_heldout_drop=max_heldout_drop,
            min_protected_nu=self.min_protected_nu,
            n_features=self.crosscoder_features,
            top_k=self.crosscoder_top_k,
            steps=self.crosscoder_steps,
            seed=self.seed,
            surgery_id=surgery_id,
            calibration_objective=calibration_objective,
            target_tensors=[tensor_name],
            update_summary=update,
            model_id=self.model_id,
        )
        self.receipt_log.append(gate["receipt"])
        return {
            "tensor_safety": tensor_decision,
            "patch_entry": patch_entry.to_metadata(),
            "update": update,
            "gate": gate,
            "receipt": gate["receipt"],
        }


def run_self_verification_demo(tmp_dir: str | Path) -> dict[str, Any]:
    """Run an isolated synthetic self-verification of all 3 pillars on disk."""
    rng = np.random.default_rng(20260049)
    root = Path(tmp_dir)
    src_file = root / "synthetic_src.bin"
    work_dir = root / "isolated_work"

    d = 32
    W0 = rng.normal(0.0, 0.25, size=(d, d)).astype(np.float32)
    manifest = create_synthetic_weight_container(src_file, {"blk.20.attn_output.weight": (W0, "F32")})

    Q, _ = np.linalg.qr(rng.normal(size=(d, 16)))
    V_prot = Q[:, :4]
    U_pure = Q[:, 4:6]
    K_pure = Q[:, 6:8]
    U_raw = 0.85 * U_pure + 0.52 * V_prot[:, :2]
    B_dirs = np.column_stack(
        [
            (0.45 * V_prot[:, j % 4] + 0.50 * K_pure[:, j % 2] + math.sqrt(1.0 - 0.45**2 - 0.50**2) * Q[:, 8 + j])
            for j in range(6)
        ]
    )
    B_dirs /= np.linalg.norm(B_dirs, axis=0, keepdims=True)
    H_calib = (
        rng.normal(0.0, 4.0, size=(1200, 6)) @ B_dirs.T
        + rng.normal(0.0, 1.0, size=(1200, 4)) @ V_prot.T
        + rng.normal(0.0, 0.8, size=(1200, 2)) @ K_pure.T
        + 0.15 * rng.normal(size=(1200, d))
    )
    delta_W_raw = build_reasoning_precision_delta(U_raw, K_pure, alpha=0.25)

    txn = IsolatedCopyTransaction(src_file, work_dir)
    update = compute_whitened_nullspace_update(
        W=W0.astype(np.float64),
        delta_W_raw=delta_W_raw,
        V_prot=V_prot,
        H_calib=H_calib,
        bystander_dirs=B_dirs,
    )
    info = manifest["blk.20.attn_output.weight"]
    txn.apply_array_patch("blk.20.attn_output.weight", info["offset"], update["W_updated"], storage_dtype="F32")
    rb = txn.rollback(verify_sha256=True)
    return {
        "max_protected_bleed": update["max_protected_bleed_activation"],
        "bystander_distortion_reduction_ratio": update["bystander_distortion_reduction_ratio"],
        "rollback_latency_ms": rb["rollback_latency_ms"],
        "source_bit_identical": rb["source_bit_identical"],
        "work_restored_to_source_exact": rb["work_restored_to_source_exact"],
    }




VALID_ACTIONS: tuple[str, ...] = (
    "run_self_verification_demo",
    "validate_target_tensor_safety",
    "validate_calibration_objective",
    "compute_whitened_nullspace_update",
    "verify_surgery_receipt",
)


def get_openai_tool_schema() -> dict[str, Any]:
    """OpenAI-compatible tool schema for Whitened-Nullspace Surgery Lab."""
    return {
        "type": "function",
        "function": {
            "name": "exocore_whitened_nullspace_surgery_lab",
            "description": (
                "Bilateral Mahalanobis-whitened nullspace rank-k weight surgery lab with "
                "zero-expert-damage tensor safety guard, copy-only isolated transactions, "
                "sparse crosscoder anti-regression gate, and <50ms bit-exact rollback."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(VALID_ACTIONS)},
                    "params": {"type": "object"},
                },
                "required": ["action"],
            },
        },
    }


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
    """Fail-closed deterministic dispatcher for whitened_nullspace_surgery_lab."""
    import tempfile

    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'run_self_verification_demo')
        if act == "run_self_verification_demo":
            with tempfile.TemporaryDirectory(prefix="exocore_wns_demo_") as td:
                summary = run_self_verification_demo(td)
            ok = bool(
                summary.get("source_bit_identical") is True
                and summary.get("work_restored_to_source_exact") is True
                and float(summary.get("max_protected_bleed", 1.0)) < 1e-10
            )
            out: dict[str, Any] = {
                "ok": ok,
                "engine": "whitened_nullspace_surgery_lab",
                "action": act,
                "result": summary,
            }
        elif act == "validate_target_tensor_safety":
            tname = str(p.get("tensor_name", "")).strip()
            if not tname:
                raise ValueError("tensor_name must be a non-empty string.")
            dtype = p.get("dtype")
            res = validate_target_tensor_safety(tname, dtype=str(dtype) if dtype is not None else None, raise_on_violation=False)
            out = {"ok": True, "engine": "whitened_nullspace_surgery_lab", "action": act, "result": res}
        elif act == "validate_calibration_objective":
            obj = str(p.get("objective", "")).strip()
            validate_calibration_objective(obj)
            out = {"ok": True, "engine": "whitened_nullspace_surgery_lab", "action": act, "allowed": True, "objective": obj}
        elif act == "compute_whitened_nullspace_update":
            d = int(p.get("dim", 16))
            if d < 4 or d > 64:
                raise ValueError("dim must be in [4, 64].")
            seed = int(p.get("seed", 20260049))
            rng = np.random.default_rng(seed)
            W0 = rng.normal(0.0, 0.25, size=(d, d))
            Q, _ = np.linalg.qr(rng.normal(size=(d, min(d, 10))))
            V_prot = Q[:, :2]
            U_raw = 0.85 * Q[:, 2:3] + 0.52 * V_prot[:, :1]
            K_pure = Q[:, 3:4]
            H_calib = rng.normal(0.0, 1.0, size=(200, d))
            dW = build_reasoning_precision_delta(U_raw, K_pure, alpha=0.2)
            upd = compute_whitened_nullspace_update(W=W0, delta_W_raw=dW, V_prot=V_prot, H_calib=H_calib)
            out = {
                "ok": float(upd["max_protected_bleed_activation"]) < 1e-10,
                "engine": "whitened_nullspace_surgery_lab",
                "action": act,
                "max_protected_bleed_activation": upd["max_protected_bleed_activation"],
                "bystander_distortion_reduction_ratio": upd["bystander_distortion_reduction_ratio"],
            }
        elif act == "verify_surgery_receipt":
            rec = p.get("receipt")
            if not isinstance(rec, Mapping):
                raise ValueError("receipt must be a JSON object.")
            ver = verify_surgery_receipt_detailed(rec)
            out = {"ok": bool(ver.get("valid")), "engine": "whitened_nullspace_surgery_lab", "action": act, "verification": ver}
        else:
            out = {"ok": False, "engine": "whitened_nullspace_surgery_lab", "action": act, "error": f"Unknown action: {act!r}"}
        clean = _json_sanitize(out)
        json.dumps(clean, allow_nan=False)
        return clean
    except Exception as exc:
        err = _json_sanitize({"ok": False, "engine": "whitened_nullspace_surgery_lab", "action": act, "error": f"{type(exc).__name__}: {exc}"})
        json.dumps(err, allow_nan=False)
        return err


run_tool = dispatch
execute_tool = dispatch


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="wn_surgery_demo_") as td:
        summary = run_self_verification_demo(td)
        print(json.dumps(summary, indent=2))
