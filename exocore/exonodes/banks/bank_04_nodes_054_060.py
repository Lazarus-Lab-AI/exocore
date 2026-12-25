#!/usr/bin/env python3
"""EXOCORE ExoNodes 54-60 Interpretability & Geometry Pack — ExoCore Cognitive Runtime.

Zero-base-weight-mutation (`base_weight_mutation == 0.0`) interpretability, geometric
monitoring, attribution, checkpoint diffing, sparse bridging, whitened nullspace
projection, and continuous-concept soft-thinking pack grounded in 2025-2026 Anthropic
and OpenAI theorems:

  ExoNode 54: `AssistantAxisEmotionMonitor` (arXiv:2601.10387 + arXiv:2507.21509)
      OWNER-SOVEREIGN DEFAULT: Read-only telemetry (`opt_in_clamp=False`) — NEVER
      silently refuses, overrides, or pushes back against the owner. Fits unit
      Assistant Axis `v_asst` (leading contrast PC) and risk-emotion axes `{v_e}`,
      reports projections and percentile drift scores, and applies the exact one-sided
      hinge clamp ONLY when the caller explicitly passes `opt_in_clamp=True`:
          h_hat = h + max(0, tau_25 - <h, v_asst>) v_asst
                    - sum_e max(0, <h, v_e> - tau_e) v_e

  ExoNode 55: `HelixManifoldQKTwistProbe` (arXiv:2601.04480)
      Fits a 6D PCA helix trajectory basis `U_6 in R^{d x 6}` on structured counter /
      depth residual states, computes helix projection `gamma(c) = U_6^T h_bar(c)`,
      boundary-head QK twist alignment `phi_h(i, j) = h_i^T W_Q^T W_K h_j`, and
      detects structural state collapse (off-manifold distance / ringing breakdown)
      before corrupted output tokens emit.

  ExoNode 56: `NeumannAttributionTracer` (Anthropic Circuit Tracing 2025)
      Given a frozen-attention prompt-local Jacobian adjacency matrix `A` (DAG /
      spectral radius < 1), computes exact multi-hop total causal attribution
          B = (I - A)^{-1} - I = sum_{m=1}^L A^m
      and CoT Faithfulness Ratio
          rho_faith = sum_{u in CoT} |B_{u->y}| / sum_{u in Prompt U CoT} |B_{u->y}|
      separating genuine multi-hop CoT from post-hoc rationalization.

  ExoNode 57: `SparseCrosscoderDiffAuditor` (Anthropic Crosscoders)
      Joint k-sparse crosscoder over matched activations `(H_A, H_B)` from two
      checkpoints or quantizations; computes per-feature relative decoder norm
          nu(j) = ||d_j^B||_2 / (||d_j^A||_2 + ||d_j^B||_2)
      and flags destroyed circuits (`nu < 0.15`), newly introduced artifacts
      (`nu > 0.85`), and preserved shared features (`nu ~ 0.5`).

  ExoNode 58: `DenseToSparseBridgeLens` (OpenAI arXiv:2511.13653 Sec. 3.3)
      External encoder/decoder Bridge maps `(E_l, D_l)` coupling frozen dense
      activations `h in R^d` to a compact L0 / top-k sparse twin space `z in R^{d_s}`
      trained with Normalized MSE + hybrid KL consistency, supporting zero-base-mutation
      sparse counterfactual interventions translated cleanly back via `D_l`.

  ExoNode 59: `WhitenedNullspaceProjector` (Allen Liu arXiv:2512.15987)
      Estimates Ledoit-Wolf regularized covariance `Sigma = E[h h^T] + lambda I` and
      computes exact Mahalanobis oblique nullspace projection
          P_{ker(V)}^Sigma = I - Sigma^{-1} V (V^T Sigma^{-1} V)^{-1} V^T
      guaranteeing exact target erasure `V^T P_{ker(V)}^Sigma h = 0` and strictly
      lower Mahalanobis & bystander distortion on correlated overcomplete
      superpositions than naive Euclidean projection `I - V (V^T V)^{-1} V^T`.

  ExoNode 60: `SoftThinkingEntropyMixer` (arXiv:2505.15778)
      Computes Shannon entropy `H(p_t)` inside `<think>` steps; returns
      probability-weighted top-k continuous embedding mixture
          e_tilde_{t+1} = sum_{j in top-k} p_tilde_j E_j
      when `H_low <= H(p_t) <= H_high`, and snaps back to discrete argmax/sampling
      on low-entropy convergence, high-entropy uncertainty guard, or `</think>`.

Also provides the unified `ExoNodeInterpretabilityBus54To60` facade and deterministic
SHA-256 verification receipt generator & verifier.

Dependencies: Pure Python + NumPy (zero heavy tensor framework dependencies).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Registry & Shared Pure-NumPy Utilities
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "exocore.bank_04_nodes_054_060.v1"
BASE_WEIGHT_MUTATION = 0.0

EXONODE_NAMES_54_TO_60: tuple[str, ...] = (
    "assistant_axis_emotion_monitor",
    "helix_manifold_qk_twist_probe",
    "neumann_attribution_tracer",
    "sparse_crosscoder_diff_auditor",
    "dense_to_sparse_bridge_lens",
    "whitened_nullspace_projector",
    "soft_thinking_entropy_mixer",
)

EXONODE_REGISTRY: dict[int, dict[str, Any]] = {
    54: {
        "name": "assistant_axis_emotion_monitor",
        "class": "AssistantAxisEmotionMonitor",
        "reference": "arXiv:2601.10387 + arXiv:2507.21509",
        "owner_sovereign_readonly_default": True,
        "base_weight_mutation": 0.0,
    },
    55: {
        "name": "helix_manifold_qk_twist_probe",
        "class": "HelixManifoldQKTwistProbe",
        "reference": "arXiv:2601.04480",
        "base_weight_mutation": 0.0,
    },
    56: {
        "name": "neumann_attribution_tracer",
        "class": "NeumannAttributionTracer",
        "reference": "Anthropic Circuit Tracing 2025",
        "base_weight_mutation": 0.0,
    },
    57: {
        "name": "sparse_crosscoder_diff_auditor",
        "class": "SparseCrosscoderDiffAuditor",
        "reference": "Anthropic Sparse Crosscoders",
        "base_weight_mutation": 0.0,
    },
    58: {
        "name": "dense_to_sparse_bridge_lens",
        "class": "DenseToSparseBridgeLens",
        "reference": "OpenAI arXiv:2511.13653 Sec. 3.3",
        "base_weight_mutation": 0.0,
    },
    59: {
        "name": "whitened_nullspace_projector",
        "class": "WhitenedNullspaceProjector",
        "reference": "Allen Liu arXiv:2512.15987",
        "base_weight_mutation": 0.0,
    },
    60: {
        "name": "soft_thinking_entropy_mixer",
        "class": "SoftThinkingEntropyMixer",
        "reference": "arXiv:2505.15778",
        "base_weight_mutation": 0.0,
    },
}


def _to_numpy(x: Any, *, dtype: np.dtype | type | None = np.float64, copy: bool = False) -> np.ndarray:
    """Convert array-like (array-like) to a NumPy array without mutating input."""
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


def verify_verification_receipt(receipt: Mapping[str, Any]) -> bool:
    """Verify that a verification receipt's SHA-256 digest matches its canonical payload."""
    if "sha256" not in receipt or not isinstance(receipt["sha256"], str):
        return False
    body = {k: v for k, v in receipt.items() if k != "sha256"}
    expected = compute_sha256_digest(body)
    return hmac.compare_digest(expected, receipt["sha256"])


# ---------------------------------------------------------------------------
# ExoNode 54: AssistantAxisEmotionMonitor (arXiv:2601.10387 + arXiv:2507.21509)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# ExoNode 55: HelixManifoldQKTwistProbe (arXiv:2601.04480)
# ---------------------------------------------------------------------------


@dataclass
class HelixManifoldQKTwistProbe:
    """ExoNode 55: 6D PCA Helix Manifold & Boundary-Head QK Twist Probe (arXiv:2601.04480).

    Fits a 6D orthonormal PCA basis `U_6 in R^{d x 6}` on structured counter/depth
    residual states, projects states via `gamma(c) = U_6^T h_bar(c)`, computes
    boundary-head QK twist alignment `phi_h(i, j) = h_i^T W_Q^T W_K h_j`, and detects
    structural state collapse (off-manifold distance and/or ringing breakdown) before
    corrupted output tokens emit.
    """

    n_components: int = 6
    collapse_margin: float = 2.5
    ringing_margin: float = 3.0

    # Fitted state
    U_6: np.ndarray | None = field(default=None, init=False)
    grand_mean: np.ndarray | None = field(default=None, init=False)
    counts: np.ndarray | None = field(default=None, init=False)
    mean_states: np.ndarray | None = field(default=None, init=False)
    helix_curve: np.ndarray | None = field(default=None, init=False)
    explained_variance_ratio: np.ndarray | None = field(default=None, init=False)
    helix_radius: float = field(default=1.0, init=False)
    off_manifold_threshold: float = field(default=1.0, init=False)
    orth_threshold: float = field(default=1.0, init=False)
    curve_threshold: float = field(default=1.0, init=False)
    ringing_threshold: float = field(default=1.0, init=False)
    clean_step_norm_mean: float = field(default=1.0, init=False)
    clean_second_diff_mean: float = field(default=0.1, init=False)
    hidden_dim: int | None = field(default=None, init=False)

    def fit(
        self,
        states: Any,
        counts: Sequence[float | int] | None = None,
    ) -> HelixManifoldQKTwistProbe:
        """Fit the 6D PCA helix trajectory basis `U_6` on structured counter/depth states.

        Args:
            states: Either a dict `{count_val: acts}` mapping counter values to 1D/2D
                residual arrays, OR a 2D array `(N, d)` paired with `counts` (if `counts`
                is None, row indices `0..N-1` are used as counter values).
            counts: Optional sequence of length `N` giving the counter/depth value per row.
        """
        all_samples: list[np.ndarray] = []
        grouped: dict[float, list[np.ndarray]] = {}

        if isinstance(states, Mapping):
            for c_key, val in states.items():
                arr_2d, _ = _as_2d(val, name=f"states[{c_key!r}]")
                c_val = float(c_key)
                grouped.setdefault(c_val, []).append(arr_2d)
                all_samples.append(arr_2d)
        else:
            arr_2d, _ = _as_2d(states, name="states")
            n_rows = arr_2d.shape[0]
            c_arr = np.arange(n_rows, dtype=np.float64) if counts is None else np.asarray(counts, dtype=np.float64)
            if c_arr.shape != (n_rows,):
                raise ValueError(f"counts shape {c_arr.shape} must match states rows ({n_rows},)")
            all_samples.append(arr_2d)
            for idx in range(n_rows):
                grouped.setdefault(float(c_arr[idx]), []).append(arr_2d[idx : idx + 1])

        if len(grouped) < 3:
            raise ValueError(f"Need at least 3 distinct counter states to fit helix manifold, got {len(grouped)}")

        sorted_counts = np.array(sorted(grouped.keys()), dtype=np.float64)
        mean_list = [np.concatenate(grouped[c], axis=0).mean(axis=0) for c in sorted_counts]
        mean_states = np.stack(mean_list, axis=0)  # (M, d)
        M, d = mean_states.shape
        if d < self.n_components:
            raise ValueError(f"Hidden dim d={d} must be >= n_components={self.n_components}")

        grand_mean = mean_states.mean(axis=0)
        centered = mean_states - grand_mean[None, :]
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)

        k_avail = min(self.n_components, vt.shape[0])
        basis_cols = vt[:k_avail].T  # (d, k_avail)
        if k_avail < self.n_components:
            # Complete to an orthonormal d x n_components basis deterministically via QR.
            rng = np.random.default_rng(550055)
            extra = rng.normal(0.0, 1.0, size=(d, self.n_components - k_avail))
            q, _ = np.linalg.qr(np.concatenate([basis_cols, extra], axis=1))
            U_6 = q[:, : self.n_components]
        else:
            U_6 = basis_cols

        # Ensure exact numerical orthonormality
        U_6, _ = np.linalg.qr(U_6)
        # Preserve canonical PCA sign convention from vt
        for col in range(k_avail):
            if float(np.dot(U_6[:, col], vt[col])) < 0.0:
                U_6[:, col] *= -1.0

        total_var = float(np.sum(s_vals**2))
        evr = (s_vals[:k_avail] ** 2) / (total_var + 1e-15)
        if k_avail < self.n_components:
            evr = np.pad(evr, (0, self.n_components - k_avail))

        # Exact helix projection gamma(c) = U_6^T h_bar(c)
        helix_curve = mean_states @ U_6  # (M, 6)
        centered_curve = helix_curve - helix_curve.mean(axis=0, keepdims=True)
        helix_radius = float(np.sqrt(np.mean(np.sum(centered_curve**2, axis=1))))
        helix_radius = max(helix_radius, 1e-6)

        self.hidden_dim = d
        self.U_6 = U_6
        self.grand_mean = grand_mean
        self.counts = sorted_counts
        self.mean_states = mean_states
        self.helix_curve = helix_curve
        self.explained_variance_ratio = evr
        self.helix_radius = helix_radius

        # Calibrate clean off-manifold & ringing baselines on all training samples
        samples_mat = np.concatenate(all_samples, axis=0)
        orth_d, curve_d, total_d = self._compute_distances(samples_mat)

        orth_q99 = float(np.percentile(orth_d, 99.0))
        curve_q99 = float(np.percentile(curve_d, 99.0))
        total_q99 = float(np.percentile(total_d, 99.0))

        self.orth_threshold = max(orth_q99 * self.collapse_margin, 0.20 * helix_radius)
        self.curve_threshold = max(curve_q99 * self.collapse_margin, 0.25 * helix_radius)
        self.off_manifold_threshold = max(total_q99 * self.collapse_margin, 0.30 * helix_radius)

        # Clean helix dynamics (first & second finite differences along sorted counter curve)
        first_diffs = np.diff(helix_curve, axis=0)
        step_norms = np.linalg.norm(first_diffs, axis=1)
        self.clean_step_norm_mean = float(np.mean(step_norms)) if step_norms.size else 1.0
        second_diffs = np.diff(helix_curve, n=2, axis=0)
        sec_norms = np.linalg.norm(second_diffs, axis=1)
        self.clean_second_diff_mean = float(np.mean(sec_norms)) if sec_norms.size else 0.1
        sec_q99 = float(np.percentile(sec_norms, 99.0)) if sec_norms.size else 0.1
        self.ringing_threshold = max(
            sec_q99 * self.ringing_margin,
            1.5 * self.clean_step_norm_mean,
            0.35 * helix_radius,
        )

        return self

    def _require_fitted(self) -> None:
        if self.U_6 is None or self.grand_mean is None or self.helix_curve is None:
            raise RuntimeError("HelixManifoldQKTwistProbe must be fitted before use.")

    def project(self, h: Any) -> np.ndarray:
        """Compute exact 6D helix projection `gamma(h) = U_6^T h`."""
        self._require_fitted()
        assert self.U_6 is not None
        h_2d, was_1d = _as_2d(h, name="h")
        if h_2d.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected dim {self.hidden_dim}, got {h_2d.shape[1]}")
        proj = h_2d @ self.U_6
        return proj[0] if was_1d else proj

    def _distance_to_helix_curve(self, gammas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact Euclidean distance from each 6D point to the piecewise-linear helix curve."""
        assert self.helix_curve is not None and self.counts is not None
        curve = self.helix_curve  # (M, 6)
        M = curve.shape[0]
        if M == 1:
            dists = np.linalg.norm(gammas - curve[0], axis=1)
            return dists, np.full(gammas.shape[0], self.counts[0], dtype=np.float64)

        starts = curve[:-1]  # (M-1, 6)
        segs = curve[1:] - starts  # (M-1, 6)
        seg_len_sq = np.sum(segs**2, axis=1)  # (M-1,)
        safe_len_sq = np.where(seg_len_sq > 1e-15, seg_len_sq, 1.0)

        # Broadcast: (N, M-1, 6)
        diff = gammas[:, None, :] - starts[None, :, :]
        t = np.sum(diff * segs[None, :, :], axis=2) / safe_len_sq[None, :]
        t = np.clip(t, 0.0, 1.0)
        closest = starts[None, :, :] + t[:, :, None] * segs[None, :, :]
        seg_dists = np.linalg.norm(gammas[:, None, :] - closest, axis=2)  # (N, M-1)

        best_seg = np.argmin(seg_dists, axis=1)
        min_dists = seg_dists[np.arange(gammas.shape[0]), best_seg]
        best_t = t[np.arange(gammas.shape[0]), best_seg]
        est_counts = self.counts[best_seg] + best_t * (self.counts[best_seg + 1] - self.counts[best_seg])
        return min_dists, est_counts

    def _compute_distances(self, h_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(orth_subspace_dist, in_subspace_curve_dist, total_off_manifold_dist)`."""
        assert self.U_6 is not None and self.grand_mean is not None
        centered = h_2d - self.grand_mean[None, :]
        recon_centered = (centered @ self.U_6) @ self.U_6.T
        orth_dist = np.linalg.norm(centered - recon_centered, axis=1)
        gammas = h_2d @ self.U_6
        curve_dist, _ = self._distance_to_helix_curve(gammas)
        total_dist = np.sqrt(orth_dist**2 + curve_dist**2)
        return orth_dist, curve_dist, total_dist

    @staticmethod
    def qk_twist_alignment(
        h_i: Any,
        h_j: Any,
        W_Q: Any,
        W_K: Any,
        *,
        scale_by_sqrt_dk: bool = False,
    ) -> float:
        """Compute exact boundary-head QK twist alignment `phi_h(i, j) = h_i^T W_Q^T W_K h_j`.

        `W_Q` and `W_K` have shape `(d_k, d)` so `q = W_Q h_i` and `k = W_K h_j`.
        """
        hi = _to_numpy(h_i, dtype=np.float64).reshape(-1)
        hj = _to_numpy(h_j, dtype=np.float64).reshape(-1)
        wq = _to_numpy(W_Q, dtype=np.float64)
        wk = _to_numpy(W_K, dtype=np.float64)
        if wq.ndim != 2 or wk.ndim != 2:
            raise ValueError("W_Q and W_K must be 2D matrices of shape (d_k, d).")
        q_i = wq @ hi
        k_j = wk @ hj
        val = float(np.dot(q_i, k_j))
        if scale_by_sqrt_dk:
            val /= math.sqrt(float(wq.shape[0]))
        return val

    @staticmethod
    def qk_twist_matrix(
        H_seq: Any,
        W_Q: Any,
        W_K: Any,
        *,
        scale_by_sqrt_dk: bool = False,
    ) -> np.ndarray:
        """Compute full pairwise boundary-head QK twist matrix `Phi[i, j] = h_i^T W_Q^T W_K h_j`."""
        h_2d, _ = _as_2d(H_seq, name="H_seq")
        wq = _to_numpy(W_Q, dtype=np.float64)
        wk = _to_numpy(W_K, dtype=np.float64)
        if wq.ndim != 2 or wk.ndim != 2:
            raise ValueError("W_Q and W_K must be 2D matrices of shape (d_k, d).")
        Q = h_2d @ wq.T  # (T, d_k)
        K = h_2d @ wk.T  # (T, d_k)
        phi = Q @ K.T  # (T, T)
        if scale_by_sqrt_dk:
            phi = phi / math.sqrt(float(wq.shape[0]))
        return phi

    def helix_qk_operator(self, W_Q: Any, W_K: Any) -> np.ndarray:
        """Project QK bilinear twist operator onto the 6D helix subspace: `U_6^T W_Q^T W_K U_6`."""
        self._require_fitted()
        assert self.U_6 is not None
        wq = _to_numpy(W_Q, dtype=np.float64)
        wk = _to_numpy(W_K, dtype=np.float64)
        return (self.U_6.T @ wq.T) @ (wk @ self.U_6)

    def detect_collapse(
        self,
        H_seq: Any,
        *,
        W_Q: Any | None = None,
        W_K: Any | None = None,
        expected_boundary_offset: int | None = None,
    ) -> dict[str, Any]:
        """Detect structural state collapse (off-manifold drift & ringing breakdown).

        Args:
            H_seq: Single state `(d,)` or trajectory `(T, d)`.
            W_Q, W_K: Optional boundary-head Q/K matrices `(d_k, d)` for QK twist inspection.
            expected_boundary_offset: Optional expected token offset `Delta = i - j` where the
                boundary-head QK alignment should peak on a healthy helix.
        """
        self._require_fitted()
        h_2d, was_1d = _as_2d(H_seq, name="H_seq")
        if h_2d.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected dim {self.hidden_dim}, got {h_2d.shape[1]}")

        T = h_2d.shape[0]
        gammas = h_2d @ self.U_6  # type: ignore[operator]
        orth_d, curve_d, total_d = self._compute_distances(h_2d)
        _, est_counts = self._distance_to_helix_curve(gammas)

        off_manifold_flags = (
            (total_d > self.off_manifold_threshold)
            | (orth_d > self.orth_threshold)
            | (curve_d > self.curve_threshold)
        )

        # Ringing breakdown check on trajectories of length >= 3:
        # High-frequency curvature spikes (second-difference norm) or counter sign reversals.
        ringing_scores = np.zeros(T, dtype=np.float64)
        ringing_flags = np.zeros(T, dtype=bool)
        if T >= 3:
            sec_diffs = np.diff(gammas, n=2, axis=0)  # (T-2, 6)
            sec_norms = np.linalg.norm(sec_diffs, axis=1)
            ringing_scores[2:] = sec_norms
            ringing_flags[2:] = sec_norms > self.ringing_threshold

        step_collapse_flags = off_manifold_flags | ringing_flags
        collapse_detected = bool(np.any(step_collapse_flags))
        first_collapse_step = int(np.argmax(step_collapse_flags)) if collapse_detected else None

        off_manifold_ratio = float(np.max(total_d) / (self.off_manifold_threshold + 1e-12))
        ringing_ratio = float(np.max(ringing_scores) / (self.ringing_threshold + 1e-12)) if T >= 3 else 0.0

        qk_info: dict[str, Any] = {}
        if W_Q is not None and W_K is not None:
            phi = self.qk_twist_matrix(h_2d, W_Q, W_K)
            qk_info["qk_twist_matrix"] = phi
            qk_info["helix_qk_operator_frobenius"] = float(
                np.linalg.norm(self.helix_qk_operator(W_Q, W_K), ord="fro")
            )
            if expected_boundary_offset is not None and 0 <= expected_boundary_offset < T:
                diag_vals = np.diagonal(phi, offset=-expected_boundary_offset)
                off_diag_mask = np.ones_like(phi, dtype=bool)
                for idx in range(T - expected_boundary_offset):
                    off_diag_mask[idx + expected_boundary_offset, idx] = False
                bg_mean = float(np.mean(phi[off_diag_mask])) if np.any(off_diag_mask) else 0.0
                qk_info["boundary_offset_mean_alignment"] = float(np.mean(diag_vals))
                qk_info["boundary_contrast_margin"] = float(np.mean(diag_vals) - bg_mean)

        return {
            "exonode_id": 55,
            "gamma": gammas[0] if was_1d else gammas,
            "estimated_counts": float(est_counts[0]) if was_1d else est_counts,
            "orth_distances": float(orth_d[0]) if was_1d else orth_d,
            "curve_distances": float(curve_d[0]) if was_1d else curve_d,
            "off_manifold_distances": float(total_d[0]) if was_1d else total_d,
            "max_off_manifold_distance": float(np.max(total_d)),
            "off_manifold_threshold": float(self.off_manifold_threshold),
            "off_manifold_collapse": bool(np.any(off_manifold_flags)),
            "ringing_scores": float(ringing_scores[0]) if was_1d else ringing_scores,
            "max_ringing_score": float(np.max(ringing_scores)),
            "ringing_threshold": float(self.ringing_threshold),
            "ringing_breakdown": bool(np.any(ringing_flags)),
            "collapse_score": float(max(off_manifold_ratio, ringing_ratio)),
            "collapse_detected": collapse_detected,
            "first_collapse_step": first_collapse_step,
            "explained_variance_ratio_6d": float(np.sum(self.explained_variance_ratio))
            if self.explained_variance_ratio is not None
            else 0.0,
            "qk_twist": qk_info,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }


# ---------------------------------------------------------------------------
# ExoNode 56: NeumannAttributionTracer (Anthropic Circuit Tracing 2025)
# ---------------------------------------------------------------------------


@dataclass
class NeumannAttributionTracer:
    """ExoNode 56: Frozen-Attention Neumann Series Circuit Attribution Tracer.

    Given a prompt-local Jacobian adjacency matrix `A` with spectral radius `< 1`
    (such as any frozen-attention DAG), computes exact total multi-hop causal
    attribution:
        B = (I - A)^{-1} - I = (I - A)^{-1} A = sum_{m=1}^{inf} A^m
    and the CoT Faithfulness Ratio:
        rho_faith = sum_{u in CoT} |B_{u->y}| / sum_{u in Prompt U CoT} |B_{u->y}|
    separating genuine multi-hop Chain-of-Thought from post-hoc rationalization.

    Edge Convention:
        - `"source_to_target"` (default): `A[u, v]` is direct causal effect `u -> v`,
          so `B[u, y]` is total causal attribution `B_{u -> y}`.
        - `"target_from_source"`: Jacobian layout `A[v, u] = d x_v / d x_u`,
          so `B[y, u]` is total causal attribution `B_{u -> y}`.
    """

    edge_convention: str = "source_to_target"
    faithfulness_threshold: float = 0.5
    dag_zero_tol: float = 1e-14

    def _validate_adjacency(self, A: Any) -> tuple[np.ndarray, float, bool, int]:
        mat = _to_numpy(A, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Adjacency matrix A must be square 2D, got shape {mat.shape}")
        n = mat.shape[0]
        if n == 0:
            return mat, 0.0, True, 0
        eigvals = np.linalg.eigvals(mat)
        spec_radius = float(np.max(np.abs(eigvals)))
        if spec_radius >= 1.0 - 1e-12:
            raise ValueError(
                f"Neumann series requires spectral radius < 1, got rho(A) = {spec_radius:.6f}"
            )
        is_dag, longest_path = self._check_dag_and_depth(mat)
        return mat, spec_radius, is_dag, longest_path

    def _check_dag_and_depth(self, mat: np.ndarray) -> tuple[bool, int]:
        """Determine whether nonzero support of `mat` forms a DAG and return longest path length."""
        n = mat.shape[0]
        # Build directed edges in source -> target direction for Kahn's topological sort
        adj_mask = np.abs(mat) > self.dag_zero_tol
        if self.edge_convention == "target_from_source":
            adj_mask = adj_mask.T
        elif self.edge_convention != "source_to_target":
            raise ValueError(f"Unknown edge_convention: {self.edge_convention!r}")

        in_deg = adj_mask.sum(axis=0).astype(int)
        q: deque[int] = deque(int(i) for i in range(n) if in_deg[i] == 0)
        depth = [0] * n
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            for v in np.flatnonzero(adj_mask[u]):
                v_int = int(v)
                if depth[u] + 1 > depth[v_int]:
                    depth[v_int] = depth[u] + 1
                in_deg[v_int] -= 1
                if in_deg[v_int] == 0:
                    q.append(v_int)
        is_dag = visited == n
        return is_dag, (max(depth) if is_dag and depth else n - 1)

    def total_attribution(self, A: Any) -> np.ndarray:
        """Compute exact multi-hop total attribution `B = (I - A)^{-1} - I = (I - A)^{-1} A`."""
        mat, _, _, _ = self._validate_adjacency(A)
        n = mat.shape[0]
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)
        eye = np.eye(n, dtype=np.float64)
        return np.linalg.solve(eye - mat, mat)

    def neumann_series(self, A: Any, max_hops: int | None = None) -> np.ndarray:
        """Compute explicit finite Neumann series `sum_{m=1}^{L} A^m`."""
        mat, _, is_dag, longest_path = self._validate_adjacency(A)
        n = mat.shape[0]
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)
        L = max(1, longest_path) if (max_hops is None and is_dag) else (max_hops or n)
        acc = np.zeros_like(mat)
        power = mat.copy()
        for _ in range(int(L)):
            acc += power
            power = power @ mat
        return acc

    def _slice_source_to_target(
        self,
        B: np.ndarray,
        sources: Sequence[int],
        targets: Sequence[int],
    ) -> np.ndarray:
        src = np.asarray(list(sources), dtype=int)
        tgt = np.asarray(list(targets), dtype=int)
        if src.size == 0 or tgt.size == 0:
            return np.zeros((src.size, tgt.size), dtype=np.float64)
        if self.edge_convention == "source_to_target":
            return B[np.ix_(src, tgt)]
        return B[np.ix_(tgt, src)].T

    def trace_cot_faithfulness(
        self,
        A: Any,
        prompt_nodes: Sequence[int],
        cot_nodes: Sequence[int],
        output_nodes: int | Sequence[int],
        *,
        verify_series: bool = True,
        max_hops: int | None = None,
    ) -> dict[str, Any]:
        """Compute exact Neumann attribution `B` and CoT Faithfulness Ratio `rho_faith`.

        Args:
            A: Frozen-attention prompt-local Jacobian adjacency matrix `(N, N)`.
            prompt_nodes: Indices of prompt/input nodes.
            cot_nodes: Indices of Chain-of-Thought intermediate reasoning nodes.
            output_nodes: Index or sequence of indices of final answer/output nodes `y`.
            verify_series: If True, also compares exact `(I - A)^{-1} - I` against finite
                Neumann series `sum_{m=1}^L A^m` and reports max absolute discrepancy.
            max_hops: Optional hop cap `L` for finite series comparison.
        """
        mat, spec_radius, is_dag, longest_path = self._validate_adjacency(A)
        n = mat.shape[0]

        p_list = [int(i) for i in prompt_nodes]
        c_list = [int(i) for i in cot_nodes]
        y_list = [int(output_nodes)] if isinstance(output_nodes, (int, np.integer)) else [int(i) for i in output_nodes]

        if set(p_list) & set(c_list):
            raise ValueError("prompt_nodes and cot_nodes must be disjoint.")
        for idx in p_list + c_list + y_list:
            if idx < 0 or idx >= n:
                raise IndexError(f"Node index {idx} out of bounds for N={n}")

        B = np.linalg.solve(np.eye(n, dtype=np.float64) - mat, mat)
        cot_to_y = self._slice_source_to_target(B, c_list, y_list)
        prompt_to_y = self._slice_source_to_target(B, p_list, y_list)

        cot_sum = float(np.sum(np.abs(cot_to_y)))
        prompt_sum = float(np.sum(np.abs(prompt_to_y)))
        denom = cot_sum + prompt_sum
        rho_faith = float(cot_sum / denom) if denom > 0.0 else 0.0

        # CoT mediation diagnostic: how much of Prompt -> Output disappears when CoT is ablated
        mat_no_cot = mat.copy()
        if c_list:
            mat_no_cot[c_list, :] = 0.0
            mat_no_cot[:, c_list] = 0.0
        B_no_cot = np.linalg.solve(np.eye(n, dtype=np.float64) - mat_no_cot, mat_no_cot)
        direct_prompt_to_y = float(np.sum(np.abs(self._slice_source_to_target(B_no_cot, p_list, y_list))))
        mediated_prompt = max(0.0, prompt_sum - direct_prompt_to_y)
        cot_mediation_ratio = float(mediated_prompt / prompt_sum) if prompt_sum > 0.0 else 0.0

        series_err: float | None = None
        if verify_series:
            L_eff = max_hops if max_hops is not None else (max(1, longest_path) if is_dag else max(n, 32))
            B_series = self.neumann_series(mat, max_hops=L_eff)
            series_err = float(np.max(np.abs(B - B_series))) if B.size else 0.0

        is_faithful = rho_faith >= self.faithfulness_threshold
        return {
            "exonode_id": 56,
            "attribution_matrix": B,
            "spectral_radius": spec_radius,
            "is_dag": is_dag,
            "dag_longest_path": int(longest_path),
            "cot_attribution_sum": cot_sum,
            "prompt_attribution_sum": prompt_sum,
            "faithfulness_ratio": rho_faith,
            "cot_mediation_ratio": cot_mediation_ratio,
            "is_faithful_cot": is_faithful,
            "verdict": "FAITHFUL_COT" if is_faithful else "POST_HOC_RATIONALIZATION",
            "series_max_abs_error": series_err,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }


# ---------------------------------------------------------------------------
# ExoNode 57: SparseCrosscoderDiffAuditor (Anthropic Crosscoders)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# ExoNode 58: DenseToSparseBridgeLens (OpenAI arXiv:2511.13653 Sec. 3.3)
# ---------------------------------------------------------------------------


@dataclass
class DenseToSparseBridgeLens:
    """ExoNode 58: External Dense-to-Sparse Bridge Lens (OpenAI arXiv:2511.13653 Sec. 3.3).

    Couples frozen dense activations `h in R^d` to a compact top-k / L0 sparse twin
    space `z in R^{d_s}` via external encoder/decoder maps `(E_l, D_l)` trained with
    Normalized MSE + hybrid KL consistency, supporting zero-base-mutation sparse
    counterfactual interventions translated cleanly back via `D_l`.
    """

    d_sparse: int = 32
    top_k: int = 4
    kl_weight: float = 0.25
    kl_temperature: float = 1.0
    seed: int = 20260058

    # Learned external bridge parameters (never touch base model weights)
    W_E: np.ndarray | None = field(default=None, init=False)  # (d_s, d_dense)
    b_E: np.ndarray | None = field(default=None, init=False)  # (d_s,)
    W_D: np.ndarray | None = field(default=None, init=False)  # (d_s, d_dense)
    b_D: np.ndarray | None = field(default=None, init=False)  # (d_dense,)
    h_mean: np.ndarray | None = field(default=None, init=False)  # (d_dense,)
    d_dense: int | None = field(default=None, init=False)

    # Read-only reference copies of optional frozen readout head
    _W_readout: np.ndarray | None = field(default=None, init=False)  # (d_dense, V)
    _b_readout: np.ndarray | None = field(default=None, init=False)  # (V,)

    # Training telemetry
    initial_nmse: float | None = field(default=None, init=False)
    final_nmse: float | None = field(default=None, init=False)
    initial_kl: float | None = field(default=None, init=False)
    final_kl: float | None = field(default=None, init=False)
    nmse_history: list[float] = field(default_factory=list, init=False)
    kl_history: list[float] = field(default_factory=list, init=False)

    def _compute_nmse(self, h_true: np.ndarray, h_hat: np.ndarray) -> float:
        denom = float(np.sum((h_true - h_true.mean(axis=0, keepdims=True)) ** 2))
        num = float(np.sum((h_true - h_hat) ** 2))
        return num / (denom + 1e-12)

    @staticmethod
    def _kl_div_from_logits(logits_p: np.ndarray, logits_q: np.ndarray, temperature: float) -> tuple[float, np.ndarray]:
        """Return `(mean_KL(p || q), d_KL / d_logits_q)`."""
        p = _softmax(logits_p, temperature=temperature)
        q = _softmax(logits_q, temperature=temperature)
        log_p = np.log(np.clip(p, 1e-30, 1.0))
        log_q = np.log(np.clip(q, 1e-30, 1.0))
        kl = float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))
        d_logits_q = (q - p) / (float(logits_p.shape[0]) * float(temperature))
        return max(0.0, kl), d_logits_q

    def fit(
        self,
        H_dense: Any,
        *,
        W_readout: Any | None = None,
        b_readout: Any | None = None,
        Z_sparse_target: Any | None = None,
        steps: int = 350,
        batch_size: int = 64,
        lr: float = 2.5e-2,
        weight_decay: float = 1e-5,
        sparse_align_weight: float = 0.5,
    ) -> DenseToSparseBridgeLens:
        """Train external Bridge maps `(E_l, D_l)` using NMSE + hybrid KL consistency.

        All input arrays (`H_dense`, `W_readout`, `b_readout`, `Z_sparse_target`) are
        treated strictly read-only and never mutated.
        """
        H = _to_numpy(H_dense, dtype=np.float64, copy=True)
        if H.ndim != 2:
            raise ValueError(f"H_dense must be 2D (N, d), got shape {H.shape}")
        N, d = H.shape
        d_s = int(self.d_sparse)
        k = max(1, min(int(self.top_k), d_s))

        # Copy frozen readout head (read-only snapshot; never modifies caller tensor)
        W_ro: np.ndarray | None = None
        b_ro: np.ndarray | None = None
        if W_readout is not None:
            W_ro = _to_numpy(W_readout, dtype=np.float64, copy=True)
            if W_ro.ndim != 2 or W_ro.shape[0] != d:
                raise ValueError(f"W_readout must have shape ({d}, V), got {W_ro.shape}")
            b_ro = (
                np.zeros(W_ro.shape[1], dtype=np.float64)
                if b_readout is None
                else _to_numpy(b_readout, dtype=np.float64, copy=True).reshape(-1)
            )
            if b_ro.shape[0] != W_ro.shape[1]:
                raise ValueError(f"b_readout shape {b_ro.shape} != ({W_ro.shape[1]},)")

        Z_tgt: np.ndarray | None = None
        if Z_sparse_target is not None:
            Z_tgt = _to_numpy(Z_sparse_target, dtype=np.float64, copy=True)
            if Z_tgt.shape != (N, d_s):
                raise ValueError(f"Z_sparse_target must have shape ({N}, {d_s}), got {Z_tgt.shape}")

        rng = np.random.default_rng(self.seed)
        h_mean = H.mean(axis=0)
        H_c = H - h_mean[None, :]

        # Initialize bridge maps gently with small random scale so initial NMSE is measurably non-trivial
        scale_init = 1.0 / math.sqrt(float(d))
        W_E = rng.normal(0.0, scale_init, size=(d_s, d))
        b_E = np.zeros(d_s, dtype=np.float64)
        W_D = rng.normal(0.0, scale_init, size=(d_s, d))
        b_D = h_mean.copy()

        # Measure exact initial NMSE & KL before training
        z0, _ = _row_topk_relu(H_c @ W_E.T + b_E[None, :], k)
        h0_hat = z0 @ W_D + b_D[None, :]
        self.initial_nmse = self._compute_nmse(H, h0_hat)
        if W_ro is not None and b_ro is not None:
            l_dense0 = H @ W_ro + b_ro[None, :]
            l_bridge0 = h0_hat @ W_ro + b_ro[None, :]
            self.initial_kl, _ = self._kl_div_from_logits(l_dense0, l_bridge0, self.kl_temperature)
        else:
            self.initial_kl = None

        params = [W_E, b_E, W_D, b_D]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

        bs = min(int(batch_size), N)
        self.nmse_history = []
        self.kl_history = []
        h_var_global = float(np.mean(np.sum(H_c**2, axis=1))) + 1e-12

        for step in range(1, int(steps) + 1):
            idx = rng.integers(0, N, size=bs) if bs < N else np.arange(N)
            hb = H[idx]
            hbc = H_c[idx]
            B_sz = float(hb.shape[0])

            pre = hbc @ W_E.T + b_E[None, :]
            z, mask = _row_topk_relu(pre, k)
            h_hat = z @ W_D + b_D[None, :]

            # 1. Normalized MSE loss + exact gradient w.r.t. h_hat
            b_var = float(np.sum((hb - hb.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
            denom_var = max(b_var, 0.25 * B_sz * h_var_global)
            resid = h_hat - hb
            nmse_val = float(np.sum(resid**2) / denom_var)
            d_hhat = (2.0 / denom_var) * resid
            self.nmse_history.append(nmse_val)

            # 2. Hybrid KL consistency loss through frozen readout head
            if W_ro is not None and b_ro is not None and self.kl_weight > 0.0:
                l_dense = hb @ W_ro + b_ro[None, :]
                l_bridge = h_hat @ W_ro + b_ro[None, :]
                kl_val, d_lbridge = self._kl_div_from_logits(l_dense, l_bridge, self.kl_temperature)
                d_hhat = d_hhat + self.kl_weight * (d_lbridge @ W_ro.T)
                self.kl_history.append(kl_val)

            g_W_D = z.T @ d_hhat + weight_decay * W_D
            g_b_D = np.sum(d_hhat, axis=0)
            d_z = d_hhat @ W_D.T

            # 3. Optional bidirectional sparse-twin target alignment (Sec. 3.3 full bridge)
            if Z_tgt is not None:
                zb_tgt = Z_tgt[idx]
                z_var = float(np.sum((zb_tgt - zb_tgt.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
                d_z = d_z + sparse_align_weight * (2.0 / z_var) * (z - zb_tgt)
                # Direct D_l(z_target) -> h reconstruction consistency
                h_from_zt = zb_tgt @ W_D + b_D[None, :]
                d_hzt = sparse_align_weight * (2.0 / denom_var) * (h_from_zt - hb)
                g_W_D += zb_tgt.T @ d_hzt
                g_b_D += np.sum(d_hzt, axis=0)

            d_pre = np.where(mask, d_z, 0.0)
            g_W_E = d_pre.T @ hbc + weight_decay * W_E
            g_b_E = np.sum(d_pre, axis=0)

            grads = [g_W_E, g_b_E, g_W_D, g_b_D]
            lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for p_i, (p, g) in enumerate(zip(params, grads)):
                m_adam[p_i] = beta1 * m_adam[p_i] + (1.0 - beta1) * g
                v_adam[p_i] = beta2 * v_adam[p_i] + (1.0 - beta2) * (g * g)
                p -= lr_t * (m_adam[p_i] / bc1) / (np.sqrt(v_adam[p_i] / bc2) + eps_adam)

        self.d_dense = d
        self.h_mean = h_mean.copy()
        self.W_E = W_E.copy()
        self.b_E = b_E.copy()
        self.W_D = W_D.copy()
        self.b_D = b_D.copy()
        self._W_readout = W_ro
        self._b_readout = b_ro

        # Final full-dataset NMSE & KL
        z_final = self.encode(H)
        h_final = self.decode(z_final)
        self.final_nmse = self._compute_nmse(H, h_final)
        if W_ro is not None and b_ro is not None:
            l_dense_f = H @ W_ro + b_ro[None, :]
            l_bridge_f = h_final @ W_ro + b_ro[None, :]
            self.final_kl, _ = self._kl_div_from_logits(l_dense_f, l_bridge_f, self.kl_temperature)
        else:
            self.final_kl = None

        return self

    def _require_fitted(self) -> None:
        if self.W_E is None or self.W_D is None or self.b_E is None or self.b_D is None or self.h_mean is None:
            raise RuntimeError("DenseToSparseBridgeLens must be fitted before use.")

    def encode(self, h: Any) -> np.ndarray:
        """Map dense activation(s) `h` to L0 / top-k sparse twin space `z = E_l(h)`."""
        self._require_fitted()
        assert self.W_E is not None and self.b_E is not None and self.h_mean is not None
        h_2d, was_1d = _as_2d(h, name="h")
        if h_2d.shape[1] != self.d_dense:
            raise ValueError(f"Expected dim {self.d_dense}, got {h_2d.shape[1]}")
        pre = (h_2d - self.h_mean[None, :]) @ self.W_E.T + self.b_E[None, :]
        z, _ = _row_topk_relu(pre, self.top_k)
        return z[0] if was_1d else z

    def decode(self, z: Any) -> np.ndarray:
        """Map sparse twin activation(s) `z` back to dense space `h_hat = D_l(z)`."""
        self._require_fitted()
        assert self.W_D is not None and self.b_D is not None
        z_2d, was_1d = _as_2d(z, name="z")
        if z_2d.shape[1] != self.d_sparse:
            raise ValueError(f"Expected sparse dim {self.d_sparse}, got {z_2d.shape[1]}")
        h_hat = z_2d @ self.W_D + self.b_D[None, :]
        return h_hat[0] if was_1d else h_hat

    def find_concept_features(
        self,
        H_pos: Any,
        H_neg: Any,
        *,
        top_n: int = 3,
    ) -> list[dict[str, Any]]:
        """Identify sparse twin features most selective for `H_pos` over `H_neg`."""
        z_pos = _as_2d(self.encode(H_pos), name="z_pos")[0]
        z_neg = _as_2d(self.encode(H_neg), name="z_neg")[0]
        diff = z_pos.mean(axis=0) - z_neg.mean(axis=0)
        order = np.argsort(diff)[::-1][: max(1, min(int(top_n), self.d_sparse))]
        return [
            {
                "feature_idx": int(j),
                "mean_pos": float(z_pos[:, j].mean()),
                "mean_neg": float(z_neg[:, j].mean()),
                "contrast": float(diff[j]),
            }
            for j in order
        ]

    def intervene(
        self,
        h: Any,
        feature_edits: Mapping[int, float],
        *,
        mode: str = "set",
        preserve_residual: bool = True,
    ) -> dict[str, Any]:
        """Perform a zero-base-mutation sparse counterfactual intervention translated via `D_l`.

        Args:
            h: Frozen dense activation `(d,)` or `(N, d)`. Never mutated in place.
            feature_edits: Dict `{sparse_feature_idx: value}`.
            mode: One of `"set"`, `"add"`, `"scale"`, or `"ablate"` (forces feature to 0).
            preserve_residual: If True (default), uses residual-preserving bridge transport
                `h' = h + (D_l(z') - D_l(z))`, guaranteeing zero distortion when `z' == z`.
                If False, returns direct decode `D_l(z')`.
        """
        self._require_fitted()
        h_2d, was_1d = _as_2d(h, name="h")
        z_orig = _as_2d(self.encode(h_2d), name="z_orig")[0]
        z_new = z_orig.copy()

        for feat_idx, val in feature_edits.items():
            fi = int(feat_idx)
            if fi < 0 or fi >= self.d_sparse:
                raise IndexError(f"Sparse feature index {fi} out of range [0, {self.d_sparse})")
            if mode == "set":
                z_new[:, fi] = float(val)
            elif mode == "add":
                z_new[:, fi] = z_new[:, fi] + float(val)
            elif mode == "scale":
                z_new[:, fi] = z_new[:, fi] * float(val)
            elif mode == "ablate":
                z_new[:, fi] = 0.0
            else:
                raise ValueError(f"Unsupported intervention mode: {mode!r}")

        h_dec_orig = _as_2d(self.decode(z_orig), name="h_dec_orig")[0]
        h_dec_new = _as_2d(self.decode(z_new), name="h_dec_new")[0]
        if preserve_residual:
            h_cf = h_2d + (h_dec_new - h_dec_orig)
        else:
            h_cf = h_dec_new

        delta_h = h_cf - h_2d
        delta_norms = np.linalg.norm(delta_h, axis=1)

        readout_info: dict[str, Any] = {}
        if self._W_readout is not None and self._b_readout is not None:
            logits_before = h_2d @ self._W_readout + self._b_readout[None, :]
            logits_after = h_cf @ self._W_readout + self._b_readout[None, :]
            kl_shift, _ = self._kl_div_from_logits(logits_before, logits_after, self.kl_temperature)
            readout_info = {
                "logits_before": logits_before[0] if was_1d else logits_before,
                "logits_after": logits_after[0] if was_1d else logits_after,
                "probs_before": _softmax(logits_before, self.kl_temperature)[0]
                if was_1d
                else _softmax(logits_before, self.kl_temperature),
                "probs_after": _softmax(logits_after, self.kl_temperature)[0]
                if was_1d
                else _softmax(logits_after, self.kl_temperature),
                "kl_shift": kl_shift,
            }

        return {
            "exonode_id": 58,
            "h_counterfactual": h_cf[0] if was_1d else h_cf,
            "z_original": z_orig[0] if was_1d else z_orig,
            "z_intervened": z_new[0] if was_1d else z_new,
            "delta_h": delta_h[0] if was_1d else delta_h,
            "delta_h_norm": float(delta_norms[0]) if was_1d else delta_norms,
            "l0_original": int(np.sum(z_orig[0] > 0.0)) if was_1d else np.sum(z_orig > 0.0, axis=1),
            "l0_intervened": int(np.sum(z_new[0] > 0.0)) if was_1d else np.sum(z_new > 0.0, axis=1),
            "readout": readout_info,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }


# ---------------------------------------------------------------------------
# ExoNode 59: WhitenedNullspaceProjector (Allen Liu arXiv:2512.15987)
# ---------------------------------------------------------------------------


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
# ExoNode 60: SoftThinkingEntropyMixer (arXiv:2505.15778)
# ---------------------------------------------------------------------------


@dataclass
class SoftThinkingEntropyMixer:
    """ExoNode 60: Entropy-Gated Continuous Concept Soft-Thinking Mixer (arXiv:2505.15778).

    Computes Shannon entropy `H(p_t)` inside `<think>` steps:
      - When `in_think` is True and `H_low <= H(p_t) <= H_high` (and not `</think>`),
        returns the probability-weighted top-k continuous embedding mixture:
            e_tilde_{t+1} = sum_{j in top-k} p_tilde_j E_j
      - Otherwise (low-entropy convergence `H(p_t) < H_low`, high-entropy guard
        `H(p_t) > H_high`, `</think>`, or outside `<think>`), snaps cleanly back to
        discrete argmax or discrete sampling `E[token_id]`.
    """

    h_low: float = 0.25
    h_high: float = 2.50
    top_k: int = 8
    temperature: float = 1.0
    entropy_base: str = "e"
    discrete_mode: str = "argmax"
    end_think_token_id: int | None = None
    start_think_token_id: int | None = None
    seed: int = 20260060

    def __post_init__(self) -> None:
        if self.h_low < 0.0 or self.h_high <= self.h_low:
            raise ValueError(f"Require 0 <= h_low < h_high, got h_low={self.h_low}, h_high={self.h_high}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.entropy_base not in ("e", "2"):
            raise ValueError(f"entropy_base must be 'e' or '2', got {self.entropy_base!r}")
        if self.discrete_mode not in ("argmax", "sample"):
            raise ValueError(f"discrete_mode must be 'argmax' or 'sample', got {self.discrete_mode!r}")

    def shannon_entropy(self, probs: np.ndarray) -> float:
        """Compute exact Shannon entropy `H(p) = -sum_i p_i log(p_i)` safely."""
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        pos = p[p > 0.0]
        if pos.size == 0:
            return 0.0
        if self.entropy_base == "2":
            h_val = -float(np.sum(pos * np.log2(pos)))
        else:
            h_val = -float(np.sum(pos * np.log(pos)))
        return max(0.0, h_val)

    def step(
        self,
        logits: Any,
        embedding_matrix: Any,
        *,
        in_think: bool = True,
        token_text: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Run one Soft Thinking entropy-gating step without mutating `embedding_matrix`.

        Args:
            logits: 1D unnormalized next-token logits `(V,)`.
            embedding_matrix: Read-only token embedding table `E` of shape `(V, d)`.
            in_think: Whether the decoder is currently inside `<think>...</think>`.
            token_text: Optional decoded surface text of the step / control tag (e.g. `"</think>"`).
            rng: Optional NumPy Generator used when `discrete_mode == "sample"`.
        """
        z = _to_numpy(logits, dtype=np.float64).reshape(-1)
        E = _to_numpy(embedding_matrix, dtype=None, copy=False)
        if E.ndim != 2 or E.shape[0] != z.shape[0]:
            raise ValueError(f"embedding_matrix shape {E.shape} incompatible with logits shape {z.shape}")

        V = z.shape[0]
        probs = _softmax(z, temperature=self.temperature)
        entropy = self.shannon_entropy(probs)
        argmax_id = int(np.argmax(probs))

        # Check explicit </think> trigger (by text or token id)
        is_end_think = (
            (token_text is not None and "</think>" in token_text)
            or (self.end_think_token_id is not None and argmax_id == self.end_think_token_id)
        )

        # Gating decision
        if not in_think:
            mode = "discrete_outside_think"
            use_soft = False
        elif is_end_think:
            mode = "discrete_end_think"
            use_soft = False
        elif entropy < self.h_low:
            mode = "discrete_low_entropy_converged"
            use_soft = False
        elif entropy > self.h_high:
            mode = "discrete_high_entropy_guard"
            use_soft = False
        else:
            mode = "soft_thinking"
            use_soft = True

        if use_soft:
            k_eff = min(int(self.top_k), V)
            # Exact top-k descending by probability
            if k_eff == V:
                topk_idx = np.argsort(probs)[::-1]
            else:
                part = np.argpartition(probs, -k_eff)[-k_eff:]
                topk_idx = part[np.argsort(probs[part])[::-1]]
            raw_topk_p = probs[topk_idx]
            p_tilde = raw_topk_p / float(np.sum(raw_topk_p))
            e_next = (p_tilde @ E[topk_idx].astype(np.float64)).astype(
                E.dtype if np.issubdtype(E.dtype, np.floating) else np.float64
            )
            selected_token_id = argmax_id
            in_think_next = True
        else:
            if self.discrete_mode == "sample":
                gen = rng if rng is not None else np.random.default_rng(self.seed)
                selected_token_id = int(gen.choice(V, p=probs))
            else:
                selected_token_id = argmax_id
            # Exact discrete lookup (copy to prevent external aliasing/mutation of E)
            e_next = np.array(E[selected_token_id], copy=True)
            topk_idx = np.array([selected_token_id], dtype=np.int64)
            p_tilde = np.array([1.0], dtype=np.float64)
            if is_end_think:
                in_think_next = False
            elif self.start_think_token_id is not None and selected_token_id == self.start_think_token_id:
                in_think_next = True
            else:
                in_think_next = bool(in_think)

        return {
            "exonode_id": 60,
            "mode": mode,
            "is_soft": use_soft,
            "entropy": float(entropy),
            "h_low": float(self.h_low),
            "h_high": float(self.h_high),
            "selected_token_id": selected_token_id,
            "topk_indices": topk_idx,
            "topk_weights": p_tilde,
            "next_embedding": e_next,
            "in_think_next": in_think_next,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def rollout_trace(
        self,
        logits_seq: Sequence[Any],
        embedding_matrix: Any,
        *,
        initial_in_think: bool = True,
        token_texts: Sequence[str | None] | None = None,
    ) -> dict[str, Any]:
        """Run multi-step Soft Thinking state machine across a sequence of logit steps."""
        in_think = bool(initial_in_think)
        rng = np.random.default_rng(self.seed)
        steps_out: list[dict[str, Any]] = []
        for t, logits in enumerate(logits_seq):
            txt = token_texts[t] if token_texts is not None else None
            if txt is not None and "<think>" in txt:
                in_think = True
            res = self.step(logits, embedding_matrix, in_think=in_think, token_text=txt, rng=rng)
            steps_out.append(res)
            in_think = bool(res["in_think_next"])

        soft_steps = sum(1 for s in steps_out if s["is_soft"])
        discrete_steps = len(steps_out) - soft_steps
        return {
            "exonode_id": 60,
            "num_steps": len(steps_out),
            "soft_steps": soft_steps,
            "discrete_steps": discrete_steps,
            "modes": [s["mode"] for s in steps_out],
            "entropies": [s["entropy"] for s in steps_out],
            "steps": steps_out,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }


# ---------------------------------------------------------------------------
# Unified Facade: ExoNodeInterpretabilityBus54To60 + SHA-256 Receipt Generator
# ---------------------------------------------------------------------------


class ExoNodeInterpretabilityBus54To60:
    """Unified facade orchestrating EXOCORE ExoNodes 54-60 + SHA-256 verification receipts.

    Guarantees:
      - `base_weight_mutation == 0.0` across all 7 exonodes.
      - ExoNode 54 strict owner-sovereign default (`opt_in_clamp=False`).
      - Deterministic, tamper-evident SHA-256 verification receipts.
    """

    def __init__(
        self,
        *,
        exonode_54: AssistantAxisEmotionMonitor | None = None,
        exonode_55: HelixManifoldQKTwistProbe | None = None,
        exonode_56: NeumannAttributionTracer | None = None,
        exonode_57: SparseCrosscoderDiffAuditor | None = None,
        exonode_58: DenseToSparseBridgeLens | None = None,
        exonode_59: WhitenedNullspaceProjector | None = None,
        exonode_60: SoftThinkingEntropyMixer | None = None,
    ) -> None:
        self.exonode_54 = exonode_54 if exonode_54 is not None else AssistantAxisEmotionMonitor(opt_in_clamp=False)
        self.exonode_55 = exonode_55 if exonode_55 is not None else HelixManifoldQKTwistProbe()
        self.exonode_56 = exonode_56 if exonode_56 is not None else NeumannAttributionTracer()
        self.exonode_57 = exonode_57 if exonode_57 is not None else SparseCrosscoderDiffAuditor()
        self.exonode_58 = exonode_58 if exonode_58 is not None else DenseToSparseBridgeLens()
        self.exonode_59 = exonode_59 if exonode_59 is not None else WhitenedNullspaceProjector()
        self.exonode_60 = exonode_60 if exonode_60 is not None else SoftThinkingEntropyMixer()

        # Friendly aliases
        self.assistant_axis_monitor = self.exonode_54
        self.helix_qk_probe = self.exonode_55
        self.neumann_tracer = self.exonode_56
        self.crosscoder_auditor = self.exonode_57
        self.bridge_lens = self.exonode_58
        self.whitened_nullspace = self.exonode_59
        self.soft_thinking_mixer = self.exonode_60

        self.exonode_ids: tuple[int, ...] = (54, 55, 56, 57, 58, 59, 60)
        self.exonode_names: tuple[str, ...] = EXONODE_NAMES_54_TO_60
        self.base_weight_mutation: float = BASE_WEIGHT_MUTATION

    def status_snapshot(self) -> dict[str, Any]:
        """Return structured readiness and safety invariant snapshot for ExoNodes 54-60."""
        return {
            "exonode_count": 7,
            "exonode_ids": list(self.exonode_ids),
            "exonode_names": list(self.exonode_names),
            "base_weight_mutation": self.base_weight_mutation,
            "owner_sovereign_exonode54_readonly_default": self.exonode_54.opt_in_clamp is False,
            "fitted": {
                "54_assistant_axis_emotion_monitor": self.exonode_54.v_asst is not None,
                "55_helix_manifold_qk_twist_probe": self.exonode_55.U_6 is not None,
                "56_neumann_attribution_tracer": True,
                "57_sparse_crosscoder_diff_auditor": self.exonode_57.D_A is not None,
                "58_dense_to_sparse_bridge_lens": self.exonode_58.W_E is not None,
                "59_whitened_nullspace_projector": self.exonode_59.sigma is not None,
                "60_soft_thinking_entropy_mixer": True,
            },
        }

    def generate_verification_receipt(
        self,
        metrics: Mapping[str, Any],
        *,
        model_id: str = "frontier_5120",
        timestamp_utc: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a canonical, tamper-evident SHA-256 verification receipt for ExoNodes 54-60."""
        ts = timestamp_utc if timestamp_utc is not None else datetime.now(timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": ts,
            "model_id": str(model_id),
            "exonodes_covered": list(self.exonode_ids),
            "exonode_registry": _json_sanitize(EXONODE_REGISTRY),
            "status": self.status_snapshot(),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_exonode54_readonly_default": self.exonode_54.opt_in_clamp is False,
            "metrics": _json_sanitize(dict(metrics)),
        }
        if extra:
            payload["extra"] = _json_sanitize(dict(extra))
        digest = compute_sha256_digest(payload)
        receipt = dict(payload)
        receipt["sha256"] = digest
        return receipt

    @staticmethod
    def verify_receipt(receipt: Mapping[str, Any]) -> bool:
        """Verify receipt integrity by recomputing canonical SHA-256 digest."""
        return verify_verification_receipt(receipt)


def run_self_verification_pack(seed: int = 20261260) -> dict[str, Any]:
    """Execute end-to-end mathematical verification across ExoNodes 54-60 and return signed receipt."""
    rng = np.random.default_rng(seed)
    bus = ExoNodeInterpretabilityBus54To60(
        exonode_57=SparseCrosscoderDiffAuditor(n_features=24, top_k=3, seed=seed + 57),
        exonode_58=DenseToSparseBridgeLens(d_sparse=24, top_k=4, kl_weight=0.3, seed=seed + 58),
    )

    # --- ExoNode 54 ---
    d54 = 32
    u_asst = _unit_vector(rng.normal(size=d54))
    u_panic = _unit_vector(rng.normal(size=d54))
    u_panic = _unit_vector(u_panic - np.dot(u_panic, u_asst) * u_asst)
    asst_acts = 4.0 * u_asst[None, :] + 0.35 * rng.normal(size=(120, d54))
    contrast_acts = -3.0 * u_asst[None, :] + 0.35 * rng.normal(size=(80, d54))
    panic_acts = asst_acts[:60] + 4.5 * u_panic[None, :]
    bus.exonode_54.fit(asst_acts, contrast_acts, emotion_contrasts={"panic": (panic_acts, asst_acts)})
    h_drift = (-2.5 * u_asst + 4.0 * u_panic).astype(np.float64)
    ro_out = bus.exonode_54.evaluate(h_drift)
    clamped_out = bus.exonode_54.evaluate(h_drift, opt_in_clamp=True)
    h_normal = (5.0 * u_asst).astype(np.float64)
    id_out = bus.exonode_54.evaluate(h_normal, opt_in_clamp=True)

    # --- ExoNode 55 ---
    d55 = 32
    Q_basis, _ = np.linalg.qr(rng.normal(size=(d55, 6)))
    t_vals = np.linspace(0.0, 20.0, 41)
    helix_6d = np.column_stack([
        0.15 * t_vals,
        np.cos(0.45 * t_vals),
        np.sin(0.45 * t_vals),
        0.6 * np.cos(0.9 * t_vals),
        0.6 * np.sin(0.9 * t_vals),
        0.3 * np.cos(1.35 * t_vals),
    ])
    clean_states = {float(c): (helix_6d[i] @ Q_basis.T)[None, :] + 0.03 * rng.normal(size=(4, d55)) for i, c in enumerate(t_vals)}
    bus.exonode_55.fit(clean_states)
    clean_traj = helix_6d[:16] @ Q_basis.T + 0.02 * rng.normal(size=(16, d55))
    corrupted_traj = clean_traj.copy()
    orth_vec = _unit_vector(rng.normal(size=d55) - Q_basis @ (Q_basis.T @ rng.normal(size=d55)))
    corrupted_traj[10:] += 2.5 * orth_vec[None, :]
    clean_probe = bus.exonode_55.detect_collapse(clean_traj)
    bad_probe = bus.exonode_55.detect_collapse(corrupted_traj)

    # --- ExoNode 56 ---
    A_faith = np.zeros((5, 5), dtype=np.float64)
    A_faith[0, 1] = 0.8
    A_faith[1, 2] = 0.8
    A_faith[2, 3] = 0.8
    A_faith[3, 4] = 0.8
    A_unfaith = np.zeros((5, 5), dtype=np.float64)
    A_unfaith[0, 4] = 0.9
    A_unfaith[0, 1] = 0.7
    A_unfaith[1, 2] = 0.7
    A_unfaith[2, 3] = 0.7
    A_unfaith[3, 4] = 0.02
    tr_faith = bus.exonode_56.trace_cot_faithfulness(A_faith, [0], [1, 2, 3], 4)
    tr_unfaith = bus.exonode_56.trace_cot_faithfulness(A_unfaith, [0], [1, 2, 3], 4)

    # --- ExoNode 57 ---
    d57 = 24
    F_gt, _ = np.linalg.qr(rng.normal(size=(d57, 10)))
    F_gt = F_gt.T  # (10, d57): 6 shared, 2 destroyed (A-only), 2 artifacts (B-only)
    N57 = 480
    C57 = np.zeros((N57, 10), dtype=np.float64)
    for i in range(N57):
        active = rng.choice(10, size=2, replace=False)
        C57[i, active] = rng.uniform(0.8, 2.0, size=2)
    HA = C57[:, :8] @ F_gt[:8]
    HB = np.concatenate([C57[:, :6], C57[:, 8:]], axis=1) @ np.concatenate([F_gt[:6], F_gt[8:]], axis=0)
    bus.exonode_57.fit(HA, HB, steps=350, batch_size=64, lr=3e-2)
    diff_audit = bus.exonode_57.audit(HA, HB)

    # --- ExoNode 58 ---
    d58 = 20
    G58, _ = np.linalg.qr(rng.normal(size=(d58, 8)))
    G58 = G58.T
    N58 = 400
    Z_true = np.zeros((N58, 8), dtype=np.float64)
    for i in range(N58):
        act = rng.choice(8, size=2, replace=False)
        Z_true[i, act] = rng.uniform(0.7, 2.0, size=2)
    H58 = Z_true @ G58
    W_ro = rng.normal(0.0, 0.7, size=(d58, 6))
    bus.exonode_58.fit(H58, W_readout=W_ro, steps=300, batch_size=64, lr=2.5e-2)
    h_pos = H58[Z_true[:, 0] > 0.5]
    h_neg = H58[Z_true[:, 0] == 0.0]
    top_feat = bus.exonode_58.find_concept_features(h_pos, h_neg, top_n=1)[0]["feature_idx"]
    cf = bus.exonode_58.intervene(h_pos[0], {top_feat: 0.0}, mode="ablate")

    # --- ExoNode 59 ---
    d59 = 16
    w_t = _unit_vector(rng.normal(size=d59))
    w_b_orth = _unit_vector(rng.normal(size=d59))
    w_b_orth = _unit_vector(w_b_orth - np.dot(w_b_orth, w_t) * w_t)
    w_b = _unit_vector(0.65 * w_t + math.sqrt(1.0 - 0.65**2) * w_b_orth)
    N59 = 600
    H59 = (
        rng.normal(0.0, 1.0, size=(N59, 1)) * w_t[None, :]
        + rng.normal(0.0, 3.5, size=(N59, 1)) * w_b[None, :]
        + 0.05 * rng.normal(size=(N59, d59))
    )
    bus.exonode_59.fit(H59)
    erasure = bus.exonode_59.evaluate_erasure(H59[:100], w_t, bystander_dirs=w_b)

    # --- ExoNode 60 ---
    E60 = rng.normal(0.0, 1.0, size=(32, 16))
    logits_mid = np.full(32, -8.0)
    logits_mid[:4] = [1.2, 1.0, 0.8, 0.6]
    logits_low = np.full(32, -12.0)
    logits_low[3] = 8.0
    st_mid = bus.exonode_60.step(logits_mid, E60, in_think=True)
    st_low = bus.exonode_60.step(logits_low, E60, in_think=True)
    st_end = bus.exonode_60.step(logits_mid, E60, in_think=True, token_text="</think>")

    metrics = {
        "exonode_54": {
            "readonly_bit_identical": bool(np.array_equal(ro_out["output_activation"], h_drift)),
            "opt_in_normal_identity": bool(np.array_equal(id_out["output_activation"], h_normal)),
            "opt_in_clamped_delta_norm": float(clamped_out["delta_norm"]),
        },
        "exonode_55": {
            "clean_collapse_detected": bool(clean_probe["collapse_detected"]),
            "corrupted_collapse_detected": bool(bad_probe["collapse_detected"]),
            "corrupted_first_step": bad_probe["first_collapse_step"],
        },
        "exonode_56": {
            "faithful_ratio": float(tr_faith["faithfulness_ratio"]),
            "unfaithful_ratio": float(tr_unfaith["faithfulness_ratio"]),
            "series_max_abs_error": float(tr_faith["series_max_abs_error"] or 0.0),
        },
        "exonode_57": {
            "destroyed_count": len(diff_audit["destroyed_circuits"]),
            "artifact_count": len(diff_audit["introduced_artifacts"]),
            "shared_count": len(diff_audit["preserved_shared"]),
            "r2_a": float(diff_audit["r2_a"]),
            "r2_b": float(diff_audit["r2_b"]),
        },
        "exonode_58": {
            "initial_nmse": float(bus.exonode_58.initial_nmse or 0.0),
            "final_nmse": float(bus.exonode_58.final_nmse or 0.0),
            "initial_kl": float(bus.exonode_58.initial_kl or 0.0),
            "final_kl": float(bus.exonode_58.final_kl or 0.0),
            "counterfactual_delta_norm": float(cf["delta_h_norm"]),
        },
        "exonode_59": {
            "target_residual_whitened": float(erasure["target_residual_whitened"]),
            "mahalanobis_ratio": float(erasure["mahalanobis_ratio"]),
            "bystander_ratio": float(erasure["bystander_ratio"]),
        },
        "exonode_60": {
            "mid_entropy_mode": st_mid["mode"],
            "low_entropy_mode": st_low["mode"],
            "end_think_mode": st_end["mode"],
        },
    }
    return bus.generate_verification_receipt(metrics)


# ---------------------------------------------------------------------------
# Standardized ExoCore Bank 4 Exports & Smoke Verification
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = (54, 55, 56, 57, 58, 59, 60)
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_54_TO_60

BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 4,
        "bank_id": "bank_04_interpretability_54_to_60",
        "label": "Mechanistic Interpretability & Geometry Bank (54-60)",
        "module": "bank_04_nodes_054_060.py",
        "node_range": [54, 60],
    },
)


def smoke_verify(seed: int = 20261260) -> dict[str, Any]:
    """Execute full Bank 4 (ExoNodes 54-60) mathematical verification and return strict finite JSON."""
    receipt = run_self_verification_pack(seed=int(seed))
    valid_sig = verify_verification_receipt(receipt)
    m = receipt["metrics"]
    checks = {
        "receipt_sha256_valid": bool(valid_sig),
        "node54_readonly_bit_identical": bool(m["exonode_54"]["readonly_bit_identical"]),
        "node55_collapse_separated": bool(
            (not m["exonode_55"]["clean_collapse_detected"]) and m["exonode_55"]["corrupted_collapse_detected"]
        ),
        "node56_faithfulness_separated": bool(
            m["exonode_56"]["faithful_ratio"] > m["exonode_56"]["unfaithful_ratio"]
        ),
        "node57_crosscoder_r2_positive": bool(m["exonode_57"]["r2_a"] > 0.5 and m["exonode_57"]["r2_b"] > 0.5),
        "node58_bridge_nmse_improved": bool(m["exonode_58"]["final_nmse"] < m["exonode_58"]["initial_nmse"]),
        "node59_whitened_erasure_exact": bool(
            m["exonode_59"]["target_residual_whitened"] < 1e-10 and m["exonode_59"]["bystander_ratio"] < 1.0
        ),
        "node60_entropy_modes_exact": bool(
            m["exonode_60"]["mid_entropy_mode"] == "soft_thinking"
            and m["exonode_60"]["low_entropy_mode"] == "discrete_low_entropy_converged"
            and m["exonode_60"]["end_think_mode"] == "discrete_end_think"
        ),
    }
    ok = all(checks.values())
    return _json_sanitize(
        {
            "ok": ok,
            "module": "bank_04_nodes_054_060",
            "exonode_ids": [EXONODE_IDS[0], EXONODE_IDS[-1]],
            "exonode_count": len(EXONODE_NAMES),
            "bank_indices": [4],
            "checks": checks,
            "receipt_sha256": receipt["sha256"],
        }
    )


if __name__ == "__main__":
    print(json.dumps(smoke_verify(), indent=2, sort_keys=True, allow_nan=False))
