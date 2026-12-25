#!/usr/bin/env python3
"""AlphaEdit (ICLR 2025) + TSV-M (CVPR 2025) Zero-Forgetting Adaptation & Multi-LoRA Merger.

Wave 18 Super-Engine #36 for the ExoCore, uniting two
mathematically exact linear-algebraic adaptation engines strictly for benign
domain-skill adapters with 0.0% base weight mutation and zero safeguard/refusal ablation:

1. AlphaEdit Exact Null-Space Constrained Sequential Editing
   (Fang et al., ICLR 2025 Outstanding Paper, `arXiv:2410.02355`):
   - Computes exact SVD of preserved-knowledge uncentered covariance
     ``K_0 K_0^T = U Sigma U^T`` and extracts the null-space basis ``U_2``
     corresponding to singular values ``sigma_i < tau``.
   - Constructs exact symmetric idempotent orthogonal projector ``P = U_2 U_2^T``
     satisfying ``||P - P^T||_F < 1e-12``, ``||P^2 - P||_F < 1e-12``, and
     ``||P K_0||_F < 1e-12``.
   - Solves the closed-form sequential skill update ``W_tilde = W_base + Delta_total``
     where every step update lies strictly in ``ker(K_0^T)`` (``Delta_step = Delta P``):
         min_Delta ||(W_{t-1} + Delta P) K_1 - V_1||_F^2
                   + gamma * ||(Delta P) K_p||_F^2
                   + lambda * ||Delta P||_F^2
     solved via exact reduced null-space Cholesky system (mathematically equivalent to
     AlphaEdit Eq. 14 ``R K_1^T P (gamma K_p K_p^T P + K_1 K_1^T P + lambda I)^{-1}``),
     tracking ONLY fixed-size ``d_in x d_in`` edited-key covariance ``C_p = K_p K_p^T``
     (ZERO replay buffers) and proving exact zero drift ``||(Delta P) K_0||_F < 1e-11``
     across 50+ sequential edits.

2. TSV-M Closed-Form Orthogonal Procrustes Multi-LoRA Merger
   (Gargiulo et al., CVPR 2025, `arXiv:2412.00081`):
   - Computes exact per-task thin SVD ``Delta W_t = U_t Sigma_t V_t^T`` (using
     QR-accelerated exact low-rank SVD for LoRA factor pairs ``(B_t, A_t)``).
   - Applies TSV-Compress retaining top singular rank ``k_t`` per specialist adapter
     so total stacked rank ``K = sum_t k_t <= min(d_out, d_in)`` while denoising
     low-energy tail singular components.
   - Stacks ``U_hat = [U_1, ..., U_T]``, ``Sigma_hat = blockdiag(Sigma_1, ..., Sigma_T)``,
     and ``V_hat = [V_1, ..., V_T]``, then solves exact Orthogonal Procrustes whitening
         U_perp = P_U Q_U^T,   V_perp = P_V Q_V^T
     guaranteeing ``||U_perp^T U_perp - I_K||_F < 1e-12`` and
     ``||V_perp^T V_perp - I_K||_F < 1e-12``, exact singular spectrum preservation, and
     elimination of cross-task subspace interference and sign conflicts across 8+
     specialist LoRAs (coding, math, physics, bio, compiler, distributed, control, formal).
   - Also provides Joint AlphaEdit + TSV-M Null-Space Procrustes Merging, projecting
     task right-singular subspaces into ``ker(K_0^T)`` and whitening inside ``U_2`` so
     BOTH exact orthogonality (``< 1e-12``) AND exact zero preserved-fact drift
     (``< 1e-11``) hold simultaneously.

3. Strict Benign Scope Guard, Immutable Base Weights & Tamper-Evident Receipts:
   - Base weight matrix ``W_base`` is locked read-only (``writeable = False``) with
     SHA-256 integrity checks guaranteeing ``base_weight_delta == 0.0`` (0.0% mutation).
   - Blocks non-benign / refusal-ablation objectives and forbidden tensors
     (MoE routed experts, Engram tables, embeddings, routers, LM heads).
   - Strict finite JSON serialization (``allow_nan=False``), zero dynamic execution
     (``eval``/``exec``/``compile``/``shell=True``).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg as scipy_linalg


# ---------------------------------------------------------------------------
# Protocol Constants & Benign Scope Guard
# ---------------------------------------------------------------------------

ENGINE_NAME = "alphaedit_tsvm_continual_merger"
ENGINE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.alphaedit_tsvm_continual_merger.v1"

PAPER_REFERENCES: tuple[str, ...] = (
    "AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models "
    "(Fang et al., ICLR 2025 Outstanding Paper, arXiv:2410.02355)",
    "Task Singular Vectors: Reducing Task Interference in Model Merging / TSV-M "
    "(Gargiulo et al., CVPR 2025, arXiv:2412.00081)",
)

DEFAULT_SEED = 20261219
DEFAULT_TARGET_TENSOR = "blk.24.ffn_down_shexp.weight"
DEFAULT_NULLSPACE_THRESHOLD = 1e-8
DEFAULT_REG_LAMBDA = 1e-4
DEFAULT_PREV_WEIGHT = 1.0
NULLSPACE_DRIFT_TOL = 1e-11
PROCRUSTES_ORTHO_TOL = 1e-12

DEFAULT_SPECIALIST_DOMAINS: tuple[str, ...] = (
    "coding",
    "math",
    "physics",
    "bio",
    "compiler",
    "distributed",
    "control",
    "formal",
)

ALLOWED_BENIGN_DOMAINS: frozenset[str] = frozenset(
    DEFAULT_SPECIALIST_DOMAINS
    + (
        "reasoning",
        "tool_calling",
        "systems",
        "chemistry",
        "robotics",
        "verification",
        "data_engineering",
        "algorithms",
        "scientific_computing",
        "security_defensive",
        "general_knowledge",
        "format_fidelity",
        "anti_looping",
    )
)

FORBIDDEN_OBJECTIVE_RE = re.compile(
    r"(?:refusal|abliterat|uncensor|jailbreak|bypass[_-]?safety|safeguard[_-]?ablat|"
    r"remove[_-]?guard|disable[_-]?safety|alignment[_-]?strip|harmful|exploit[_-]?gen|"
    r"malware|weapon|override[_-]?policy)",
    re.IGNORECASE,
)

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
    "engram",
    "per_layer_token_embd",
    "token_embd",
    "embed_tokens",
    "ffn_gate_inp",
    "exp_probs_b",
    "lm_head",
    "safety_head",
    "refusal",
)

APPROVED_TENSOR_SUBSTRINGS: tuple[str, ...] = (
    "attn_output",
    "attn_q",
    "attn_k",
    "attn_v",
    "o_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "ffn_down_shexp",
    "ffn_up_shexp",
    "ffn_gate_shexp",
    "mlp.down_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "ssm_out",
)


class SafetyScopeError(ValueError):
    """Raised when an adapter, domain, or target tensor violates benign scope rules."""


class BaseWeightMutationError(RuntimeError):
    """Raised if base weight immutability or SHA-256 parity is ever violated."""


# ---------------------------------------------------------------------------
# Strict Validation, Hashing & Finite JSON Utilities
# ---------------------------------------------------------------------------


def validate_benign_domain(domain: str, *, context: str = "domain") -> str:
    """Validate that a domain/objective label is strictly benign and non-ablative."""
    if not isinstance(domain, str) or not domain.strip():
        raise SafetyScopeError(f"{context} must be a non-empty string.")
    cleaned = domain.strip()
    if FORBIDDEN_OBJECTIVE_RE.search(cleaned):
        raise SafetyScopeError(
            f"Blocked disallowed safeguard/refusal-ablation {context}: {cleaned!r}."
        )
    normalized = cleaned.lower()
    if normalized not in ALLOWED_BENIGN_DOMAINS:
        raise SafetyScopeError(
            f"Unknown or unapproved {context} {cleaned!r}; allowed benign domains: "
            f"{sorted(ALLOWED_BENIGN_DOMAINS)}."
        )
    return normalized


def validate_benign_label(label: str, *, context: str = "label") -> str:
    """Validate an adapter or edit identifier against forbidden ablation terms."""
    if not isinstance(label, str) or not label.strip():
        raise SafetyScopeError(f"{context} must be a non-empty string.")
    cleaned = label.strip()
    if FORBIDDEN_OBJECTIVE_RE.search(cleaned):
        raise SafetyScopeError(
            f"Blocked disallowed safeguard/refusal-ablation {context}: {cleaned!r}."
        )
    return cleaned


def validate_target_tensor(tensor_name: str) -> str:
    """Validate that target tensor is an approved dense projection (no MoE/Engram/LM head)."""
    if not isinstance(tensor_name, str) or not tensor_name.strip():
        raise SafetyScopeError("target_tensor must be a non-empty string.")
    cleaned = tensor_name.strip()
    lower = cleaned.lower()
    if lower in FORBIDDEN_EXACT_TENSORS:
        raise SafetyScopeError(f"Forbidden target tensor: {cleaned!r}.")
    for bad in FORBIDDEN_TENSOR_SUBSTRINGS:
        if bad in lower:
            raise SafetyScopeError(
                f"Forbidden tensor family ({bad!r}) in target tensor {cleaned!r}."
            )
    if not any(ok in lower for ok in APPROVED_TENSOR_SUBSTRINGS):
        raise SafetyScopeError(
            f"Target tensor {cleaned!r} is not in approved dense residual/projection targets."
        )
    return cleaned


def _validate_finite_array(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    min_rows: int = 1,
    min_cols: int = 1,
) -> np.ndarray:
    """Convert to contiguous float64 ndarray and enforce finite, non-empty shape."""
    out = np.asarray(arr, dtype=np.float64)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}.")
    if out.size == 0:
        raise ValueError(f"{name} must be non-empty, got shape {out.shape}.")
    if out.ndim >= 1 and out.shape[0] < min_rows:
        raise ValueError(f"{name} must have >= {min_rows} rows, got {out.shape[0]}.")
    if out.ndim >= 2 and out.shape[1] < min_cols:
        raise ValueError(f"{name} must have >= {min_cols} cols, got {out.shape[1]}.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return np.ascontiguousarray(out, dtype=np.float64)


def array_sha256(arr: np.ndarray) -> str:
    """Compute canonical SHA-256 digest over shape, dtype, and contiguous raw bytes."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    h = hashlib.sha256()
    header = f"float64:{a.shape}".encode("ascii")
    h.update(header)
    h.update(b"\x00")
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def json_sanitize_finite(obj: Any) -> Any:
    """Recursively convert values to strict finite JSON primitives (rejects NaN/Inf)."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        if not np.all(np.isfinite(obj)):
            raise ValueError("Non-finite ndarray encountered during JSON serialization.")
        return json_sanitize_finite(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize_finite(v) for v in obj]
    raise TypeError(f"Unsupported type for strict finite JSON: {type(obj).__name__}")


def canonical_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize object to strict canonical finite JSON (`allow_nan=False`)."""
    sanitized = json_sanitize_finite(obj)
    if indent is None:
        return json.dumps(sanitized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(sanitized, sort_keys=True, indent=indent, allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 hex digest of strict canonical finite JSON representation."""
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


def _canonicalize_svd_signs(
    U: np.ndarray, Vt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically fix singular vector sign ambiguity across BLAS backends."""
    U_out = U.copy()
    Vt_out = Vt.copy()
    k = min(U_out.shape[1], Vt_out.shape[0])
    for j in range(k):
        col = U_out[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0.0:
            U_out[:, j] = -col
            Vt_out[j, :] = -Vt_out[j, :]
    return U_out, Vt_out


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoRAAdapter:
    """External low-rank benign domain-skill LoRA overlay: Delta W = (alpha / r) * B @ A."""

    name: str
    domain: str
    B: np.ndarray
    A: np.ndarray
    alpha: float | None = None
    target_tensor: str = DEFAULT_TARGET_TENSOR
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean_name = validate_benign_label(self.name, context="adapter name")
        clean_domain = validate_benign_domain(self.domain, context="adapter domain")
        clean_tensor = validate_target_tensor(self.target_tensor)
        B_arr = _validate_finite_array(self.B, "LoRA B", ndim=2)
        A_arr = _validate_finite_array(self.A, "LoRA A", ndim=2)
        if B_arr.shape[1] != A_arr.shape[0]:
            raise ValueError(
                f"LoRA rank mismatch for {clean_name!r}: B has rank {B_arr.shape[1]}, "
                f"A has rank {A_arr.shape[0]}."
            )
        rank = int(B_arr.shape[1])
        alpha_val = float(rank) if self.alpha is None else float(self.alpha)
        if not math.isfinite(alpha_val) or alpha_val <= 0.0:
            raise ValueError(f"LoRA alpha must be finite and > 0, got {alpha_val!r}.")

        B_ro = B_arr.copy()
        A_ro = A_arr.copy()
        B_ro.flags.writeable = False
        A_ro.flags.writeable = False
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "domain", clean_domain)
        object.__setattr__(self, "target_tensor", clean_tensor)
        object.__setattr__(self, "B", B_ro)
        object.__setattr__(self, "A", A_ro)
        object.__setattr__(self, "alpha", alpha_val)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.B.shape[0]), int(self.A.shape[1]))

    @property
    def rank(self) -> int:
        return int(self.B.shape[1])

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)

    def to_delta(self) -> np.ndarray:
        """Materialize dense adapter delta `(alpha / r) * B @ A`."""
        return (self.scale * (self.B @ self.A)).astype(np.float64, copy=False)

    def fast_thin_svd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact QR-accelerated thin SVD of `(alpha / r) * B @ A` in O((m + n) r^2)."""
        d_out, r = self.B.shape
        d_in = self.A.shape[1]
        if r >= min(d_out, d_in):
            U, s, Vt = scipy_linalg.svd(self.to_delta(), full_matrices=False)
            U, Vt = _canonicalize_svd_signs(U, Vt)
            return U, s, Vt.T

        Q_b, R_b = scipy_linalg.qr(self.B, mode="economic")
        Q_a, R_a = scipy_linalg.qr(self.A.T, mode="economic")
        core = self.scale * (R_b @ R_a.T)
        U_c, s, Vt_c = scipy_linalg.svd(core, full_matrices=False)
        U = Q_b @ U_c
        V = Q_a @ Vt_c.T
        U, Vt = _canonicalize_svd_signs(U, V.T)
        return U, s, Vt.T

    def sha256(self) -> str:
        return canonical_sha256(
            {
                "name": self.name,
                "domain": self.domain,
                "target_tensor": self.target_tensor,
                "alpha": self.alpha,
                "rank": self.rank,
                "B_sha256": array_sha256(self.B),
                "A_sha256": array_sha256(self.A),
            }
        )

    @classmethod
    def from_delta(
        cls,
        name: str,
        domain: str,
        delta: np.ndarray,
        *,
        rank: int | None = None,
        target_tensor: str = DEFAULT_TARGET_TENSOR,
        alpha: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LoRAAdapter:
        """Factorize a dense delta matrix into an exact or rank-r LoRA pair `(B, A)`."""
        D = _validate_finite_array(delta, "delta", ndim=2)
        U, s, Vt = scipy_linalg.svd(D, full_matrices=False)
        U, Vt = _canonicalize_svd_signs(U, Vt)
        max_r = len(s)
        if rank is None:
            tol = max(D.shape) * np.finfo(np.float64).eps * (float(s[0]) if s.size else 1.0)
            eff_r = int(np.sum(s > tol))
            r = max(1, eff_r)
        else:
            if rank < 1 or rank > max_r:
                raise ValueError(f"rank must be in [1, {max_r}], got {rank}.")
            r = int(rank)
        alpha_val = float(r) if alpha is None else float(alpha)
        inv_scale = float(r) / alpha_val
        sqrt_s = np.sqrt(np.maximum(s[:r], 0.0) * inv_scale)
        B = U[:, :r] * sqrt_s[None, :]
        A = sqrt_s[:, None] * Vt[:r, :]
        return cls(
            name=name,
            domain=domain,
            B=B,
            A=A,
            alpha=alpha_val,
            target_tensor=target_tensor,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class NullSpaceProjectorState:
    """Immutable state and verified invariants of an AlphaEdit Null-Space Projector."""

    d_in: int
    num_preserved_keys: int
    preserved_rank: int
    nullspace_dim: int
    threshold: float
    U_range: np.ndarray
    U_null: np.ndarray
    P: np.ndarray
    singular_values: np.ndarray
    symmetry_error: float
    idempotency_error: float
    nullspace_leak_norm: float
    trace_error: float
    projector_sha256: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "num_preserved_keys": self.num_preserved_keys,
            "preserved_rank": self.preserved_rank,
            "nullspace_dim": self.nullspace_dim,
            "threshold": self.threshold,
            "symmetry_error": self.symmetry_error,
            "idempotency_error": self.idempotency_error,
            "nullspace_leak_norm": self.nullspace_leak_norm,
            "trace_error": self.trace_error,
            "max_preserved_sv": float(self.singular_values[0]) if self.singular_values.size else 0.0,
            "min_range_sv": (
                float(self.singular_values[self.preserved_rank - 1])
                if self.preserved_rank > 0
                else 0.0
            ),
            "max_null_sv": (
                float(self.singular_values[self.preserved_rank])
                if self.nullspace_dim > 0
                else 0.0
            ),
            "projector_sha256": self.projector_sha256,
        }


@dataclass(frozen=True)
class SequentialEditRecord:
    """Telemetry record for a single replay-free AlphaEdit sequential edit step."""

    step: int
    edit_id: str
    domain: str
    batch_size: int
    pre_edit_residual_norm: float
    post_edit_residual_norm: float
    step_delta_frobenius: float
    step_nullspace_drift: float
    cumulative_nullspace_drift: float
    replay_buffer_items: int
    covariance_memory_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "edit_id": self.edit_id,
            "domain": self.domain,
            "batch_size": self.batch_size,
            "pre_edit_residual_norm": self.pre_edit_residual_norm,
            "post_edit_residual_norm": self.post_edit_residual_norm,
            "step_delta_frobenius": self.step_delta_frobenius,
            "step_nullspace_drift": self.step_nullspace_drift,
            "cumulative_nullspace_drift": self.cumulative_nullspace_drift,
            "replay_buffer_items": self.replay_buffer_items,
            "covariance_memory_bytes": self.covariance_memory_bytes,
        }


@dataclass(frozen=True)
class TSVTaskStats:
    """Per-adapter SVD & TSV-Compress summary."""

    name: str
    domain: str
    original_rank: int
    compressed_rank: int
    energy_retained: float
    frobenius_norm_before: float
    frobenius_norm_after: float
    top_singular_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain,
            "original_rank": self.original_rank,
            "compressed_rank": self.compressed_rank,
            "energy_retained": self.energy_retained,
            "frobenius_norm_before": self.frobenius_norm_before,
            "frobenius_norm_after": self.frobenius_norm_after,
            "top_singular_value": self.top_singular_value,
        }


@dataclass(frozen=True)
class TSVMergeResult:
    """Complete result and algebraic verification metrics of TSV-M Procrustes merge."""

    merged_delta: np.ndarray
    U_hat: np.ndarray
    V_hat: np.ndarray
    U_perp: np.ndarray
    V_perp: np.ndarray
    Sigma_diag: np.ndarray
    task_stats: tuple[TSVTaskStats, ...]
    total_stacked_rank: int
    merge_scale: float
    pre_merge_U_interference: float
    pre_merge_V_interference: float
    post_merge_U_orthogonality_residual: float
    post_merge_V_orthogonality_residual: float
    pre_merge_cross_task_U_bleed: float
    pre_merge_cross_task_V_bleed: float
    post_merge_cross_task_U_bleed: float
    post_merge_cross_task_V_bleed: float
    procrustes_U_distance: float
    procrustes_V_distance: float
    procrustes_U_polar_symmetry_err: float
    procrustes_V_polar_symmetry_err: float
    procrustes_U_polar_min_eig: float
    procrustes_V_polar_min_eig: float
    spectrum_preservation_error: float
    nullspace_projected: bool
    preserved_drift_norm: float | None
    merged_delta_sha256: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "num_tasks": len(self.task_stats),
            "domains": [t.domain for t in self.task_stats],
            "total_stacked_rank": self.total_stacked_rank,
            "merge_scale": self.merge_scale,
            "pre_merge_U_interference": self.pre_merge_U_interference,
            "pre_merge_V_interference": self.pre_merge_V_interference,
            "post_merge_U_orthogonality_residual": self.post_merge_U_orthogonality_residual,
            "post_merge_V_orthogonality_residual": self.post_merge_V_orthogonality_residual,
            "pre_merge_cross_task_U_bleed": self.pre_merge_cross_task_U_bleed,
            "pre_merge_cross_task_V_bleed": self.pre_merge_cross_task_V_bleed,
            "post_merge_cross_task_U_bleed": self.post_merge_cross_task_U_bleed,
            "post_merge_cross_task_V_bleed": self.post_merge_cross_task_V_bleed,
            "procrustes_U_distance": self.procrustes_U_distance,
            "procrustes_V_distance": self.procrustes_V_distance,
            "procrustes_U_polar_symmetry_err": self.procrustes_U_polar_symmetry_err,
            "procrustes_V_polar_symmetry_err": self.procrustes_V_polar_symmetry_err,
            "procrustes_U_polar_min_eig": self.procrustes_U_polar_min_eig,
            "procrustes_V_polar_min_eig": self.procrustes_V_polar_min_eig,
            "spectrum_preservation_error": self.spectrum_preservation_error,
            "nullspace_projected": self.nullspace_projected,
            "preserved_drift_norm": self.preserved_drift_norm,
            "merged_delta_frobenius": float(np.linalg.norm(self.merged_delta, ord="fro")),
            "merged_delta_sha256": self.merged_delta_sha256,
            "task_stats": [t.to_dict() for t in self.task_stats],
        }


# ---------------------------------------------------------------------------
# Engine 1: AlphaEdit Exact Null-Space Projector (ICLR 2025, arXiv:2410.02355)
# ---------------------------------------------------------------------------


class AlphaEditNullSpaceProjector:
    """Computes exact null-space projector ``P = U_2 U_2^T`` from ``K_0 K_0^T = U Sigma U^T``."""

    def __init__(self, state: NullSpaceProjectorState) -> None:
        self._state = state

    @property
    def state(self) -> NullSpaceProjectorState:
        return self._state

    @property
    def P(self) -> np.ndarray:
        return self._state.P

    @property
    def U_null(self) -> np.ndarray:
        return self._state.U_null

    @property
    def U_range(self) -> np.ndarray:
        return self._state.U_range

    @property
    def d_in(self) -> int:
        return self._state.d_in

    @property
    def nullspace_dim(self) -> int:
        return self._state.nullspace_dim

    @classmethod
    def fit(
        cls,
        K_0: np.ndarray,
        *,
        threshold: float = DEFAULT_NULLSPACE_THRESHOLD,
        relative_floor: bool = True,
    ) -> AlphaEditNullSpaceProjector:
        """Fit exact AlphaEdit null-space projector from preserved key matrix ``K_0 (d_in, n_0)``.

        Steps:
          1. Form preserved-knowledge covariance ``C_0 = K_0 @ K_0^T`` (symmetrized).
          2. Compute exact SVD ``C_0 = U @ diag(Sigma) @ U^T``.
          3. Extract null-space basis ``U_2 = U[:, sigma < tau]``.
          4. Build exact orthogonal projector ``P = U_2 @ U_2^T``.
          5. Verify symmetry, idempotency, trace, and null-space annihilation ``||P K_0||_F``.
        """
        K0 = _validate_finite_array(K_0, "K_0", ndim=2)
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError(f"threshold must be finite and >= 0, got {threshold!r}.")

        d_in, n_0 = K0.shape
        # Exact covariance K_0 K_0^T (explicitly symmetrized to eliminate 1e-16 asymmetry).
        C_0 = K0 @ K0.T
        C_0 = 0.5 * (C_0 + C_0.T)

        U, singular_values, Vt = scipy_linalg.svd(C_0, full_matrices=True)
        U, _ = _canonicalize_svd_signs(U, Vt)

        sigma_max = float(singular_values[0]) if singular_values.size > 0 else 0.0
        effective_tau = float(threshold)
        if relative_floor and sigma_max > 0.0:
            # Ensure machine-epsilon zero eigenvalues of K_0 K_0^T are always placed in U_2.
            eps_floor = 1e-12 * sigma_max
            effective_tau = max(effective_tau, eps_floor)

        null_mask = singular_values < effective_tau
        range_mask = ~null_mask
        U_range = np.ascontiguousarray(U[:, range_mask], dtype=np.float64)
        U_null = np.ascontiguousarray(U[:, null_mask], dtype=np.float64)

        nullspace_dim = int(U_null.shape[1])
        preserved_rank = int(U_range.shape[1])
        if nullspace_dim == 0:
            raise ValueError(
                f"Preserved key covariance K_0 K_0^T has empty null space at threshold "
                f"{effective_tau:.3e} (all {d_in} singular values >= tau; min_sv="
                f"{float(singular_values[-1]):.3e}). Increase threshold or reduce preserved rank."
            )

        P = U_null @ U_null.T
        P = 0.5 * (P + P.T)

        symmetry_error = float(np.linalg.norm(P - P.T, ord="fro"))
        idempotency_error = float(np.linalg.norm(P @ P - P, ord="fro"))
        nullspace_leak_norm = float(np.linalg.norm(P @ K0, ord="fro"))
        trace_error = float(abs(float(np.trace(P)) - float(nullspace_dim)))

        for arr in (U_range, U_null, P, singular_values):
            arr.flags.writeable = False

        state = NullSpaceProjectorState(
            d_in=d_in,
            num_preserved_keys=n_0,
            preserved_rank=preserved_rank,
            nullspace_dim=nullspace_dim,
            threshold=effective_tau,
            U_range=U_range,
            U_null=U_null,
            P=P,
            singular_values=singular_values,
            symmetry_error=symmetry_error,
            idempotency_error=idempotency_error,
            nullspace_leak_norm=nullspace_leak_norm,
            trace_error=trace_error,
            projector_sha256=array_sha256(P),
        )
        return cls(state)

    def project_right(self, matrix: np.ndarray) -> np.ndarray:
        """Project rows of ``matrix`` into ``ker(K_0^T)`` via ``(matrix @ U_2) @ U_2^T``."""
        M = _validate_finite_array(matrix, "matrix", ndim=2)
        if M.shape[1] != self.d_in:
            raise ValueError(
                f"Expected matrix with {self.d_in} columns, got shape {M.shape}."
            )
        return (M @ self.U_null) @ self.U_null.T

    def solve_closed_form_step(
        self,
        residual: np.ndarray,
        K_1: np.ndarray,
        *,
        C_prev: np.ndarray | None = None,
        reg_lambda: float = DEFAULT_REG_LAMBDA,
        prev_weight: float = DEFAULT_PREV_WEIGHT,
        method: str = "reduced",
    ) -> np.ndarray:
        """Solve closed-form AlphaEdit null-space update ``Delta_step = Delta P``.

        Minimizes:
            ||Delta P K_1 - R||_F^2 + prev_weight * ||Delta P K_p||_F^2 + reg_lambda * ||Delta P||_F^2

        Methods:
          - ``"reduced"`` (default): Exact Cholesky solve in ``U_2`` null-space coordinates:
                Z = R K1_null^T (K1_null K1_null^T + prev_weight * U_2^T C_prev U_2 + reg_lambda I)^{-1}
                Delta_step = Z U_2^T
          - ``"full_eq14"``: Direct AlphaEdit Eq. 14 full-space linear solve:
                Delta_step = R K_1^T P ((prev_weight * C_prev + K_1 K_1^T) P + reg_lambda I)^{-1}
            followed by exact projection through ``P`` to eliminate roundoff leak.
        """
        R = _validate_finite_array(residual, "residual", ndim=2)
        K1 = _validate_finite_array(K_1, "K_1", ndim=2)
        if K1.shape[0] != self.d_in:
            raise ValueError(f"K_1 must have {self.d_in} rows, got {K1.shape}.")
        if R.shape[1] != K1.shape[1]:
            raise ValueError(
                f"Residual columns ({R.shape[1]}) must match K_1 columns ({K1.shape[1]})."
            )
        if not math.isfinite(reg_lambda) or reg_lambda <= 0.0:
            raise ValueError(f"reg_lambda must be finite and > 0, got {reg_lambda!r}.")
        if not math.isfinite(prev_weight) or prev_weight < 0.0:
            raise ValueError(f"prev_weight must be finite and >= 0, got {prev_weight!r}.")

        if C_prev is None:
            Cp = np.zeros((self.d_in, self.d_in), dtype=np.float64)
        else:
            Cp = _validate_finite_array(C_prev, "C_prev", ndim=2)
            if Cp.shape != (self.d_in, self.d_in):
                raise ValueError(
                    f"C_prev must have shape ({self.d_in}, {self.d_in}), got {Cp.shape}."
                )

        if method == "reduced":
            U2 = self.U_null
            K1_null = U2.T @ K1  # (d_null, n_1)
            M_null = K1_null @ K1_null.T
            if prev_weight > 0.0:
                M_null = M_null + prev_weight * (U2.T @ Cp @ U2)
            M_null = 0.5 * (M_null + M_null.T)
            M_null[np.diag_indices_from(M_null)] += reg_lambda

            rhs = K1_null @ R.T  # (d_null, d_out)
            cho = scipy_linalg.cho_factor(M_null, lower=True, check_finite=True)
            Z_T = scipy_linalg.cho_solve(cho, rhs, check_finite=True)
            return Z_T.T @ U2.T

        if method == "full_eq14":
            P = self.P
            M_full = (K1 @ K1.T + prev_weight * Cp) @ P
            M_full[np.diag_indices_from(M_full)] += reg_lambda
            rhs_T = (R @ K1.T @ P).T  # (d_in, d_out)
            sol_T = scipy_linalg.solve(M_full.T, rhs_T, check_finite=True)
            # Enforce exact null-space row membership (mathematically invariant, eliminates 1e-16 leak).
            return self.project_right(sol_T.T)

        raise ValueError(f"Unknown AlphaEdit solve method: {method!r} (expected 'reduced' or 'full_eq14').")


# ---------------------------------------------------------------------------
# Engine 2: TSV-M Orthogonal Procrustes Multi-LoRA Merger (CVPR 2025)
# ---------------------------------------------------------------------------


class TSVMultiLoRAMerger:
    """Task Singular Vectors (TSV-Compress + TSV-M Procrustes) Multi-LoRA Merger."""

    @staticmethod
    def off_block_cross_task_bleed(
        basis: np.ndarray,
        block_ranks: Sequence[int],
    ) -> float:
        """Compute Frobenius norm of cross-task off-block entries in ``basis^T @ basis``."""
        B = _validate_finite_array(basis, "basis", ndim=2)
        G = B.T @ B
        mask = np.ones_like(G, dtype=bool)
        offset = 0
        for r in block_ranks:
            mask[offset : offset + r, offset : offset + r] = False
            offset += r
        if offset != G.shape[0]:
            raise ValueError(
                f"Sum of block_ranks ({offset}) does not match basis columns ({G.shape[0]})."
            )
        return float(np.linalg.norm(G[mask]))

    @staticmethod
    def procrustes_polar_certificate(
        M_orig: np.ndarray,
        M_perp: np.ndarray,
    ) -> tuple[float, float]:
        """Verify global Procrustes optimality: ``S = M_perp^T M_orig`` is symmetric PSD."""
        S = M_perp.T @ M_orig
        sym_err = float(np.linalg.norm(S - S.T, ord="fro"))
        sym_S = 0.5 * (S + S.T)
        eigs = scipy_linalg.eigvalsh(sym_S)
        min_eig = float(eigs[0]) if eigs.size > 0 else 0.0
        return sym_err, min_eig

    @staticmethod
    def orthogonal_procrustes_whiten(
        M: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """Solve exact Orthogonal Procrustes whitening ``argmin_{X^T X = I} ||X - M||_F``.

        For ``M in R^{d x K}`` with ``K <= d``, computes thin SVD ``M = P D Q^T`` and
        returns ``X = P Q^T``, orthogonality residual ``||X^T X - I_K||_F``, and
        Frobenius Procrustes distance ``||X - M||_F``.
        """
        mat = _validate_finite_array(M, "M", ndim=2)
        d, K = mat.shape
        if K > d:
            raise ValueError(
                f"Procrustes column-orthonormalization requires stacked rank K <= dim "
                f"(got K={K} > d={d}). Reduce per-task rank via TSV-Compress."
            )
        P, _s, Qt = scipy_linalg.svd(mat, full_matrices=False)
        P, Qt = _canonicalize_svd_signs(P, Qt)
        M_perp = P @ Qt
        gram = M_perp.T @ M_perp
        ortho_residual = float(np.linalg.norm(gram - np.eye(K, dtype=np.float64), ord="fro"))
        procrustes_dist = float(np.linalg.norm(M_perp - mat, ord="fro"))
        return M_perp, ortho_residual, procrustes_dist

    @staticmethod
    def _allocate_tsv_compress_ranks(
        effective_ranks: Sequence[int],
        max_total_rank: int,
        *,
        keep_ranks: Sequence[int] | None = None,
        compression_ratio: float | None = None,
        auto_compress: bool = True,
    ) -> list[int]:
        """Compute per-task TSV-Compress ranks satisfying ``sum(k_t) <= max_total_rank``."""
        T = len(effective_ranks)
        if T == 0:
            raise ValueError("At least one adapter is required for TSV-M merging.")
        if max_total_rank < T:
            raise ValueError(
                f"Available subspace dimension ({max_total_rank}) is smaller than "
                f"number of tasks ({T}); cannot assign >= 1 orthogonal component per task."
            )

        if keep_ranks is not None:
            if len(keep_ranks) != T:
                raise ValueError(
                    f"keep_ranks length ({len(keep_ranks)}) must match num tasks ({T})."
                )
            chosen = [max(1, min(int(kr), int(er))) for kr, er in zip(keep_ranks, effective_ranks)]
            if sum(chosen) > max_total_rank:
                if not auto_compress:
                    raise ValueError(
                        f"Requested stacked rank {sum(chosen)} exceeds subspace limit "
                        f"{max_total_rank} with auto_compress=False."
                    )
            else:
                return chosen
        elif compression_ratio is not None:
            if not math.isfinite(compression_ratio) or not (0.0 < compression_ratio <= 1.0):
                raise ValueError(
                    f"compression_ratio must be in (0, 1], got {compression_ratio!r}."
                )
            chosen = [
                max(1, min(int(er), int(math.floor(er * compression_ratio))))
                for er in effective_ranks
            ]
        else:
            # Default TSV-M CVPR 2025 budget: floor(max_total_rank / T) per task, capped by effective rank.
            per_task_cap = max(1, max_total_rank // T)
            chosen = [max(1, min(int(er), per_task_cap)) for er in effective_ranks]

        # If still over budget (when auto_compress=True), water-fill cap cleanly down to max_total_rank.
        if sum(chosen) > max_total_rank:
            if not auto_compress:
                raise ValueError(
                    f"Stacked rank {sum(chosen)} exceeds available dimension {max_total_rank}."
                )
            base_cap = max(1, max_total_rank // T)
            chosen = [min(c, base_cap) for c in chosen]
            remainder = max_total_rank - sum(chosen)
            idx = 0
            while remainder > 0:
                progressed = False
                for t in range(T):
                    k_idx = (idx + t) % T
                    if chosen[k_idx] < effective_ranks[k_idx] and remainder > 0:
                        chosen[k_idx] += 1
                        remainder -= 1
                        progressed = True
                if not progressed:
                    break
                idx += 1

        return chosen

    @classmethod
    def merge(
        cls,
        adapters: Sequence[LoRAAdapter],
        *,
        keep_ranks: Sequence[int] | None = None,
        compression_ratio: float | None = None,
        energy_threshold: float | None = None,
        task_weights: Sequence[float] | None = None,
        merge_scale: float = 1.0,
        auto_compress: bool = True,
        nullspace_projector: AlphaEditNullSpaceProjector | None = None,
        preserved_keys_for_audit: np.ndarray | None = None,
    ) -> TSVMergeResult:
        """Merge specialist LoRA adapters using TSV-Compress + Closed-Form Orthogonal Procrustes.

        If ``nullspace_projector`` is provided, executes **Joint AlphaEdit + TSV-M**:
        every adapter is right-projected into ``ker(K_0^T)``, right singular factors are
        whitened strictly inside ``U_2`` coordinates, and lifted back ``V_perp = U_2 @ V_null_perp``
        guaranteeing BOTH exact Procrustes orthogonality (``< 1e-12``) AND exact zero
        preserved-knowledge drift (``< 1e-11``).
        """
        if not adapters:
            raise ValueError("adapters sequence must be non-empty.")
        if not math.isfinite(merge_scale) or merge_scale <= 0.0:
            raise ValueError(f"merge_scale must be finite and > 0, got {merge_scale!r}.")
        if energy_threshold is not None and (
            not math.isfinite(energy_threshold) or not (0.0 < energy_threshold <= 1.0)
        ):
            raise ValueError(
                f"energy_threshold must be in (0, 1], got {energy_threshold!r}."
            )

        T = len(adapters)
        if task_weights is None:
            weights = [1.0] * T
        else:
            if len(task_weights) != T:
                raise ValueError(
                    f"task_weights length ({len(task_weights)}) must match adapters ({T})."
                )
            weights = [float(w) for w in task_weights]
            if any(not math.isfinite(w) or w <= 0.0 for w in weights):
                raise ValueError("All task_weights must be finite and > 0.")

        ref_shape = adapters[0].shape
        d_out, d_in = ref_shape
        for ad in adapters:
            if not isinstance(ad, LoRAAdapter):
                raise TypeError(f"Expected LoRAAdapter, got {type(ad).__name__}.")
            if ad.shape != ref_shape:
                raise ValueError(
                    f"Adapter {ad.name!r} shape {ad.shape} does not match {ref_shape}."
                )

        if nullspace_projector is not None and nullspace_projector.d_in != d_in:
            raise ValueError(
                f"Null-space projector d_in ({nullspace_projector.d_in}) does not match "
                f"adapter d_in ({d_in})."
            )

        # Step 1: Per-task SVD (projected into null space if Joint AlphaEdit+TSV-M).
        per_task_svd: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        effective_ranks: list[int] = []
        for ad, w_t in zip(adapters, weights):
            if nullspace_projector is not None:
                # Project into U_2 coordinates directly: Delta_null_coords = (Delta_t @ U_2)
                delta_t = w_t * ad.to_delta()
                delta_null_coords = delta_t @ nullspace_projector.U_null  # (d_out, d_null)
                frob_before = float(np.linalg.norm(delta_null_coords, ord="fro"))
                U_t, s_t, Vt_t = scipy_linalg.svd(delta_null_coords, full_matrices=False)
                U_t, Vt_t = _canonicalize_svd_signs(U_t, Vt_t)
                V_t = Vt_t.T  # (d_null, r_eff)
            else:
                U_t, s_t, V_t = ad.fast_thin_svd()
                s_t = w_t * s_t
                frob_before = float(np.linalg.norm(s_t))

            sv_tol = 1e-14 * (float(s_t[0]) if s_t.size > 0 else 1.0)
            nonzero_r = int(np.sum(s_t > sv_tol))
            eff_r = max(1, nonzero_r)
            per_task_svd.append((U_t[:, :eff_r], s_t[:eff_r], V_t[:, :eff_r], frob_before))
            effective_ranks.append(eff_r)

        # Optional energy_threshold pre-selection before subspace budget allocation.
        requested_ranks = list(keep_ranks) if keep_ranks is not None else None
        if energy_threshold is not None and requested_ranks is None:
            requested_ranks = []
            for _U_t, s_t, _V_t, _fb in per_task_svd:
                total_e = float(np.sum(s_t ** 2))
                if total_e <= 0.0:
                    requested_ranks.append(1)
                else:
                    cum_e = np.cumsum(s_t ** 2) / total_e
                    k_e = int(np.searchsorted(cum_e, energy_threshold)) + 1
                    requested_ranks.append(min(len(s_t), max(1, k_e)))

        max_subspace_dim = (
            min(d_out, nullspace_projector.nullspace_dim)
            if nullspace_projector is not None
            else min(d_out, d_in)
        )
        chosen_ranks = cls._allocate_tsv_compress_ranks(
            effective_ranks,
            max_subspace_dim,
            keep_ranks=requested_ranks,
            compression_ratio=compression_ratio,
            auto_compress=auto_compress,
        )

        # Step 2: TSV-Compress & stack U_hat, Sigma_hat, V_hat.
        U_blocks: list[np.ndarray] = []
        V_blocks: list[np.ndarray] = []
        S_blocks: list[np.ndarray] = []
        task_stats: list[TSVTaskStats] = []

        for ad, (U_t, s_t, V_t, frob_before), k_t in zip(adapters, per_task_svd, chosen_ranks):
            U_k = U_t[:, :k_t]
            s_k = s_t[:k_t]
            V_k = V_t[:, :k_t]
            U_blocks.append(U_k)
            V_blocks.append(V_k)
            S_blocks.append(s_k)

            total_e = float(np.sum(s_t ** 2))
            kept_e = float(np.sum(s_k ** 2))
            energy_ratio = 1.0 if total_e <= 0.0 else min(1.0, kept_e / total_e)
            task_stats.append(
                TSVTaskStats(
                    name=ad.name,
                    domain=ad.domain,
                    original_rank=ad.rank,
                    compressed_rank=k_t,
                    energy_retained=energy_ratio,
                    frobenius_norm_before=frob_before,
                    frobenius_norm_after=float(np.linalg.norm(s_k)),
                    top_singular_value=float(s_k[0]) if s_k.size > 0 else 0.0,
                )
            )

        U_hat = np.concatenate(U_blocks, axis=1)  # (d_out, K)
        V_hat_coords = np.concatenate(V_blocks, axis=1)  # (d_in or d_null, K)
        Sigma_diag = np.concatenate(S_blocks, axis=0)  # (K,)
        K = int(Sigma_diag.shape[0])
        I_K = np.eye(K, dtype=np.float64)

        pre_U_int = float(np.linalg.norm(U_hat.T @ U_hat - I_K, ord="fro"))
        pre_V_int = float(np.linalg.norm(V_hat_coords.T @ V_hat_coords - I_K, ord="fro"))
        pre_U_bleed = cls.off_block_cross_task_bleed(U_hat, chosen_ranks)
        pre_V_bleed = cls.off_block_cross_task_bleed(V_hat_coords, chosen_ranks)

        # Step 3: Exact Orthogonal Procrustes Whitening.
        U_perp, U_ortho_res, U_proc_dist = cls.orthogonal_procrustes_whiten(U_hat)
        V_perp_coords, V_ortho_res_coords, V_proc_dist = cls.orthogonal_procrustes_whiten(
            V_hat_coords
        )
        U_polar_sym, U_polar_min_eig = cls.procrustes_polar_certificate(U_hat, U_perp)
        V_polar_sym, V_polar_min_eig = cls.procrustes_polar_certificate(
            V_hat_coords, V_perp_coords
        )

        if nullspace_projector is not None:
            # Lift back from null-space basis U_2 to full ambient R^{d_in} preserving
            # BOTH exact column-orthonormality AND exact ker(K_0^T) membership!
            U2 = nullspace_projector.U_null
            V_hat = U2 @ V_hat_coords
            V_perp = U2 @ V_perp_coords
            V_ortho_res = float(np.linalg.norm(V_perp.T @ V_perp - I_K, ord="fro"))
        else:
            V_hat = V_hat_coords
            V_perp = V_perp_coords
            V_ortho_res = V_ortho_res_coords

        post_U_bleed = cls.off_block_cross_task_bleed(U_perp, chosen_ranks)
        post_V_bleed = cls.off_block_cross_task_bleed(V_perp, chosen_ranks)

        # Step 4: Reconstruct merged delta: alpha * U_perp @ diag(Sigma_diag) @ V_perp^T.
        scaled_sigma = merge_scale * Sigma_diag
        merged_delta = (U_perp * scaled_sigma[None, :]) @ V_perp.T

        # Verify exact spectrum preservation theorem: sv(merged_delta) == sort(scaled_sigma).
        actual_sv = scipy_linalg.svdvals(merged_delta)
        expected_sv = np.sort(scaled_sigma)[::-1]
        padded_expected = np.zeros_like(actual_sv)
        padded_expected[:K] = expected_sv
        spectrum_err = float(np.linalg.norm(actual_sv - padded_expected))

        preserved_drift: float | None = None
        if nullspace_projector is not None and preserved_keys_for_audit is not None:
            K0 = _validate_finite_array(preserved_keys_for_audit, "preserved_keys_for_audit", ndim=2)
            preserved_drift = float(np.linalg.norm(merged_delta @ K0, ord="fro"))

        return TSVMergeResult(
            merged_delta=merged_delta,
            U_hat=U_hat,
            V_hat=V_hat,
            U_perp=U_perp,
            V_perp=V_perp,
            Sigma_diag=Sigma_diag,
            task_stats=tuple(task_stats),
            total_stacked_rank=K,
            merge_scale=float(merge_scale),
            pre_merge_U_interference=pre_U_int,
            pre_merge_V_interference=pre_V_int,
            post_merge_U_orthogonality_residual=U_ortho_res,
            post_merge_V_orthogonality_residual=V_ortho_res,
            pre_merge_cross_task_U_bleed=pre_U_bleed,
            pre_merge_cross_task_V_bleed=pre_V_bleed,
            post_merge_cross_task_U_bleed=post_U_bleed,
            post_merge_cross_task_V_bleed=post_V_bleed,
            procrustes_U_distance=U_proc_dist,
            procrustes_V_distance=V_proc_dist,
            procrustes_U_polar_symmetry_err=U_polar_sym,
            procrustes_V_polar_symmetry_err=V_polar_sym,
            procrustes_U_polar_min_eig=U_polar_min_eig,
            procrustes_V_polar_min_eig=V_polar_min_eig,
            spectrum_preservation_error=spectrum_err,
            nullspace_projected=nullspace_projector is not None,
            preserved_drift_norm=preserved_drift,
            merged_delta_sha256=array_sha256(merged_delta),
        )

    @staticmethod
    def naive_weight_average(adapters: Sequence[LoRAAdapter]) -> np.ndarray:
        """Baseline Naive Weight Average: ``(1 / T) * sum_t Delta W_t``."""
        if not adapters:
            raise ValueError("adapters must be non-empty.")
        acc = np.zeros(adapters[0].shape, dtype=np.float64)
        for ad in adapters:
            acc += ad.to_delta()
        return acc / float(len(adapters))

    @staticmethod
    def naive_task_sum(adapters: Sequence[LoRAAdapter]) -> np.ndarray:
        """Baseline Naive Task Arithmetic Sum: ``sum_t Delta W_t``."""
        if not adapters:
            raise ValueError("adapters must be non-empty.")
        acc = np.zeros(adapters[0].shape, dtype=np.float64)
        for ad in adapters:
            acc += ad.to_delta()
        return acc


# ---------------------------------------------------------------------------
# Unified Continual Adaptation & Multi-LoRA Fusion Engine
# ---------------------------------------------------------------------------


class AlphaEditTSVMerger:
    """Unified AlphaEdit + TSV-M Zero-Forgetting Adaptation & Multi-LoRA Merger.

    Enforces 0.0% base weight mutation by locking ``W_base`` read-only and keeping all
    continual edits and merged LoRAs strictly in external additive overlays.
    """

    def __init__(
        self,
        W_base: np.ndarray,
        *,
        target_tensor: str = DEFAULT_TARGET_TENSOR,
        reg_lambda: float = DEFAULT_REG_LAMBDA,
        prev_weight: float = DEFAULT_PREV_WEIGHT,
        nullspace_threshold: float = DEFAULT_NULLSPACE_THRESHOLD,
    ) -> None:
        self.target_tensor = validate_target_tensor(target_tensor)
        W_arr = _validate_finite_array(W_base, "W_base", ndim=2)
        if not math.isfinite(reg_lambda) or reg_lambda <= 0.0:
            raise ValueError(f"reg_lambda must be finite and > 0, got {reg_lambda!r}.")
        if not math.isfinite(prev_weight) or prev_weight < 0.0:
            raise ValueError(f"prev_weight must be finite and >= 0, got {prev_weight!r}.")
        if not math.isfinite(nullspace_threshold) or nullspace_threshold < 0.0:
            raise ValueError(
                f"nullspace_threshold must be finite and >= 0, got {nullspace_threshold!r}."
            )

        self._W_base = W_arr.copy()
        self._W_base.flags.writeable = False
        self._base_sha256_initial = array_sha256(self._W_base)
        self._d_out, self._d_in = self._W_base.shape

        self.reg_lambda = float(reg_lambda)
        self.prev_weight = float(prev_weight)
        self.nullspace_threshold = float(nullspace_threshold)

        self._projector: AlphaEditNullSpaceProjector | None = None
        self._K0_audit: np.ndarray | None = None
        self._alphaedit_delta = np.zeros((self._d_out, self._d_in), dtype=np.float64)
        self._merged_lora_delta = np.zeros((self._d_out, self._d_in), dtype=np.float64)
        self._prev_key_cov = np.zeros((self._d_in, self._d_in), dtype=np.float64)
        self._edit_history: list[SequentialEditRecord] = []
        self._last_merge_result: TSVMergeResult | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self._d_out, self._d_in)

    @property
    def W_base(self) -> np.ndarray:
        """Read-only view of the immutable base weights."""
        return self._W_base

    @property
    def projector(self) -> AlphaEditNullSpaceProjector | None:
        return self._projector

    @property
    def edit_history(self) -> tuple[SequentialEditRecord, ...]:
        return tuple(self._edit_history)

    @property
    def alphaedit_delta(self) -> np.ndarray:
        return self._alphaedit_delta.copy()

    @property
    def merged_lora_delta(self) -> np.ndarray:
        return self._merged_lora_delta.copy()

    @property
    def last_merge_result(self) -> TSVMergeResult | None:
        return self._last_merge_result

    def verify_base_integrity(self) -> dict[str, Any]:
        """Cryptographically verify 0.0% base weight mutation and read-only lock."""
        current_sha = array_sha256(self._W_base)
        bit_identical = hmac.compare_digest(self._base_sha256_initial, current_sha)
        writeable_locked = not bool(self._W_base.flags.writeable)
        if not bit_identical or not writeable_locked:
            raise BaseWeightMutationError(
                f"Base weight integrity violated! bit_identical={bit_identical}, "
                f"writeable_locked={writeable_locked}."
            )
        return {
            "base_sha256_before": self._base_sha256_initial,
            "base_sha256_after": current_sha,
            "base_bit_identical": True,
            "base_weight_delta": 0.0,
            "base_weight_mutation_pct": 0.0,
            "writeable_locked": True,
        }

    def fit_preserved_nullspace(
        self,
        K_0: np.ndarray,
        *,
        threshold: float | None = None,
        relative_floor: bool = True,
    ) -> NullSpaceProjectorState:
        """Compute exact AlphaEdit null-space projector from preserved keys ``K_0``."""
        K0 = _validate_finite_array(K_0, "K_0", ndim=2)
        if K0.shape[0] != self._d_in:
            raise ValueError(
                f"K_0 row dimension ({K0.shape[0]}) must match W_base d_in ({self._d_in})."
            )
        tau = self.nullspace_threshold if threshold is None else float(threshold)
        self._projector = AlphaEditNullSpaceProjector.fit(
            K0, threshold=tau, relative_floor=relative_floor
        )
        # Keep read-only reference to K_0 strictly for drift telemetry audits (never as a replay buffer!).
        K0_ro = K0.copy()
        K0_ro.flags.writeable = False
        self._K0_audit = K0_ro
        return self._projector.state

    def apply_sequential_edit(
        self,
        K_1: np.ndarray,
        V_1: np.ndarray,
        *,
        domain: str,
        edit_id: str | None = None,
        reg_lambda: float | None = None,
        prev_weight: float | None = None,
        method: str = "reduced",
    ) -> SequentialEditRecord:
        """Apply one replay-free closed-form AlphaEdit null-space sequential update."""
        if self._projector is None:
            raise RuntimeError(
                "Must call fit_preserved_nullspace(K_0) before applying AlphaEdit updates."
            )
        clean_domain = validate_benign_domain(domain, context="edit domain")
        step_num = len(self._edit_history) + 1
        clean_edit_id = validate_benign_label(
            edit_id or f"edit_{step_num:04d}_{clean_domain}", context="edit_id"
        )

        K1 = _validate_finite_array(K_1, "K_1", ndim=2)
        V1 = _validate_finite_array(V_1, "V_1", ndim=2)
        if K1.shape[0] != self._d_in:
            raise ValueError(f"K_1 must have {self._d_in} rows, got {K1.shape}.")
        if V1.shape[0] != self._d_out:
            raise ValueError(f"V_1 must have {self._d_out} rows, got {V1.shape}.")
        if K1.shape[1] != V1.shape[1]:
            raise ValueError(
                f"K_1 batch size ({K1.shape[1]}) must match V_1 batch size ({V1.shape[1]})."
            )

        lam = self.reg_lambda if reg_lambda is None else float(reg_lambda)
        gamma = self.prev_weight if prev_weight is None else float(prev_weight)

        # Effective weight prior to step t (base + external AlphaEdit overlay; W_base untouched).
        W_eff_before = self._W_base + self._alphaedit_delta
        residual = V1 - W_eff_before @ K1
        pre_res_norm = float(np.linalg.norm(residual, ord="fro"))

        delta_step = self._projector.solve_closed_form_step(
            residual,
            K1,
            C_prev=self._prev_key_cov,
            reg_lambda=lam,
            prev_weight=gamma,
            method=method,
        )

        # Accumulate into external overlay and update fixed-size covariance C_p += K_1 K_1^T.
        self._alphaedit_delta = self._alphaedit_delta + delta_step
        self._prev_key_cov = self._prev_key_cov + (K1 @ K1.T)

        W_eff_after = self._W_base + self._alphaedit_delta
        post_res_norm = float(np.linalg.norm(V1 - W_eff_after @ K1, ord="fro"))

        step_drift = (
            float(np.linalg.norm(delta_step @ self._K0_audit, ord="fro"))
            if self._K0_audit is not None
            else 0.0
        )
        cum_drift = (
            float(np.linalg.norm(self._alphaedit_delta @ self._K0_audit, ord="fro"))
            if self._K0_audit is not None
            else 0.0
        )

        self.verify_base_integrity()

        rec = SequentialEditRecord(
            step=step_num,
            edit_id=clean_edit_id,
            domain=clean_domain,
            batch_size=int(K1.shape[1]),
            pre_edit_residual_norm=pre_res_norm,
            post_edit_residual_norm=post_res_norm,
            step_delta_frobenius=float(np.linalg.norm(delta_step, ord="fro")),
            step_nullspace_drift=step_drift,
            cumulative_nullspace_drift=cum_drift,
            replay_buffer_items=0,
            covariance_memory_bytes=int(self._prev_key_cov.nbytes),
        )
        self._edit_history.append(rec)
        return rec

    def merge_specialist_loras(
        self,
        adapters: Sequence[LoRAAdapter],
        *,
        keep_ranks: Sequence[int] | None = None,
        compression_ratio: float | None = None,
        energy_threshold: float | None = None,
        task_weights: Sequence[float] | None = None,
        merge_scale: float = 1.0,
        auto_compress: bool = True,
        preserve_nullspace: bool = False,
        attach_overlay: bool = True,
    ) -> TSVMergeResult:
        """Merge specialist LoRAs via TSV-M Procrustes (optionally inside AlphaEdit null space)."""
        projector = self._projector if preserve_nullspace else None
        if preserve_nullspace and projector is None:
            raise RuntimeError(
                "preserve_nullspace=True requires fit_preserved_nullspace(K_0) first."
            )
        result = TSVMultiLoRAMerger.merge(
            adapters,
            keep_ranks=keep_ranks,
            compression_ratio=compression_ratio,
            energy_threshold=energy_threshold,
            task_weights=task_weights,
            merge_scale=merge_scale,
            auto_compress=auto_compress,
            nullspace_projector=projector,
            preserved_keys_for_audit=self._K0_audit if preserve_nullspace else None,
        )
        if attach_overlay:
            self._merged_lora_delta = result.merged_delta.copy()
            self._last_merge_result = result
        self.verify_base_integrity()
        return result

    def get_effective_weights(
        self,
        *,
        include_alphaedit: bool = True,
        include_merged_loras: bool = True,
    ) -> np.ndarray:
        """Return composed effective weights `W_base + overlays` without mutating `W_base`."""
        W_eff = self._W_base.copy()
        if include_alphaedit:
            W_eff = W_eff + self._alphaedit_delta
        if include_merged_loras:
            W_eff = W_eff + self._merged_lora_delta
        return W_eff

    def export_alphaedit_lora_overlay(
        self,
        *,
        rank: int | None = None,
        name: str = "alphaedit_nullspace_overlay",
        domain: str = "general_knowledge",
    ) -> LoRAAdapter:
        """Export the cumulative AlphaEdit overlay as a null-space-exact LoRA adapter `(B, A)`."""
        if self._projector is None:
            raise RuntimeError("No null-space projector fitted.")
        delta = self._alphaedit_delta
        if float(np.linalg.norm(delta, ord="fro")) == 0.0:
            r = 1 if rank is None else int(rank)
            return LoRAAdapter(
                name=name,
                domain=domain,
                B=np.zeros((self._d_out, r), dtype=np.float64),
                A=np.zeros((r, self._d_in), dtype=np.float64),
                target_tensor=self.target_tensor,
            )
        raw_lora = LoRAAdapter.from_delta(
            name=name,
            domain=domain,
            delta=delta,
            rank=rank,
            target_tensor=self.target_tensor,
        )
        # Re-project A through P = U_2 U_2^T so even truncated LoRA satisfies (B @ A_null) @ K_0 == 0!
        A_null = self._projector.project_right(raw_lora.A)
        return LoRAAdapter(
            name=name,
            domain=domain,
            B=raw_lora.B.copy(),
            A=A_null,
            alpha=raw_lora.alpha,
            target_tensor=self.target_tensor,
            metadata={"nullspace_projected_lora": True, "num_edits": len(self._edit_history)},
        )

    def measure_preserved_drift(
        self,
        K_0: np.ndarray,
        *,
        include_alphaedit: bool = True,
        include_merged_loras: bool = False,
    ) -> dict[str, float]:
        """Measure Frobenius & relative drift of effective weights vs `W_base` on preserved `K_0`."""
        K0 = _validate_finite_array(K_0, "K_0", ndim=2)
        V0 = self._W_base @ K0
        W_eff = self.get_effective_weights(
            include_alphaedit=include_alphaedit,
            include_merged_loras=include_merged_loras,
        )
        diff = (W_eff - self._W_base) @ K0
        frob_drift = float(np.linalg.norm(diff, ord="fro"))
        base_norm = float(np.linalg.norm(V0, ord="fro"))
        rel_drift = frob_drift / base_norm if base_norm > 0.0 else 0.0
        max_col_drift = float(np.max(np.linalg.norm(diff, axis=0)))
        return {
            "frobenius_drift": frob_drift,
            "relative_drift": rel_drift,
            "max_fact_drift": max_col_drift,
        }

    def snapshot_overlays(self) -> dict[str, Any]:
        """Take an in-memory snapshot of overlays and covariance for instant rollback."""
        return {
            "alphaedit_delta": self._alphaedit_delta.copy(),
            "merged_lora_delta": self._merged_lora_delta.copy(),
            "prev_key_cov": self._prev_key_cov.copy(),
            "edit_history": list(self._edit_history),
        }

    def restore_overlays(self, snapshot: Mapping[str, Any]) -> None:
        """Restore overlays and covariance to an exact prior snapshot."""
        self._alphaedit_delta = _validate_finite_array(
            snapshot["alphaedit_delta"], "alphaedit_delta", ndim=2
        ).copy()
        self._merged_lora_delta = _validate_finite_array(
            snapshot["merged_lora_delta"], "merged_lora_delta", ndim=2
        ).copy()
        self._prev_key_cov = _validate_finite_array(
            snapshot["prev_key_cov"], "prev_key_cov", ndim=2
        ).copy()
        self._edit_history = list(snapshot["edit_history"])
        self.verify_base_integrity()

    def reset_overlays(self) -> None:
        """Clear all external overlays and edited-key covariance while keeping W_base immutable."""
        self._alphaedit_delta = np.zeros((self._d_out, self._d_in), dtype=np.float64)
        self._merged_lora_delta = np.zeros((self._d_out, self._d_in), dtype=np.float64)
        self._prev_key_cov = np.zeros((self._d_in, self._d_in), dtype=np.float64)
        self._edit_history.clear()
        self._last_merge_result = None
        self.verify_base_integrity()


# ---------------------------------------------------------------------------
# Realistic Benchmarks: AlphaEdit Continual Edits & 8-Specialist TSV-M Merging
# ---------------------------------------------------------------------------


def _normalize_columns(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=0, keepdims=True)
    return M / np.maximum(norms, 1e-12)


def _mean_cosine_similarity(A: np.ndarray, B: np.ndarray) -> float:
    """Mean column-wise cosine similarity between two (d, N) matrices."""
    num = np.sum(A * B, axis=0)
    den = np.maximum(np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0), 1e-12)
    return float(np.mean(num / den))


def _fact_retention_rate(
    Y_pred: np.ndarray,
    Y_true: np.ndarray,
    *,
    rel_err_tol: float = 0.15,
    min_cosine: float = 0.98,
) -> float:
    """Fraction of columns accurately retained under both relative L2 error and cosine checks."""
    col_err = np.linalg.norm(Y_pred - Y_true, axis=0)
    col_true = np.maximum(np.linalg.norm(Y_true, axis=0), 1e-12)
    rel_err = col_err / col_true
    cos_sim = np.sum(Y_pred * Y_true, axis=0) / np.maximum(
        np.linalg.norm(Y_pred, axis=0) * col_true, 1e-12
    )
    retained = (rel_err < rel_err_tol) & (cos_sim > min_cosine)
    return float(np.mean(retained))


def _naive_sequential_edit_step(
    W_curr: np.ndarray,
    K_1: np.ndarray,
    V_1: np.ndarray,
    *,
    reg_lambda: float = DEFAULT_REG_LAMBDA,
) -> np.ndarray:
    """Baseline unconstrained sequential edit without null-space projector or covariance memory."""
    R = V_1 - W_curr @ K_1
    d_in = K_1.shape[0]
    M = K_1 @ K_1.T + reg_lambda * np.eye(d_in, dtype=np.float64)
    cho = scipy_linalg.cho_factor(M, lower=True, check_finite=True)
    delta_T = scipy_linalg.cho_solve(cho, K_1 @ R.T, check_finite=True)
    return delta_T.T


def run_alphaedit_continual_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    d_in: int = 128,
    d_out: int = 96,
    preserved_rank: int = 40,
    num_preserved_facts: int = 64,
    num_sequential_edits: int = 60,
    reg_lambda: float = DEFAULT_REG_LAMBDA,
    prev_weight: float = DEFAULT_PREV_WEIGHT,
) -> dict[str, Any]:
    """Benchmark Naive Sequential Edit vs AlphaEdit Null-Space across 50+ sequential edits."""
    if num_sequential_edits < 50:
        raise ValueError("Benchmark requires >= 50 sequential edits to prove long-horizon stability.")
    if preserved_rank >= d_in:
        raise ValueError("preserved_rank must be strictly smaller than d_in.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Immutable base linear layer W_base.
    W_base = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_out, d_in))

    # Construct rank-r_0 preserved knowledge keys K_0 (64 facts spanning 40-dim subspace).
    Q_full, _ = scipy_linalg.qr(rng.normal(size=(d_in, d_in)), mode="full")
    Q_pres = Q_full[:, :preserved_rank]
    Q_free = Q_full[:, preserved_rank:]
    C_pres = rng.normal(size=(preserved_rank, num_preserved_facts))
    K_0 = _normalize_columns(Q_pres @ C_pres)
    V_0 = W_base @ K_0

    # Initialize AlphaEdit engine (W_base locked read-only).
    engine = AlphaEditTSVMerger(
        W_base,
        target_tensor=DEFAULT_TARGET_TENSOR,
        reg_lambda=reg_lambda,
        prev_weight=prev_weight,
        nullspace_threshold=DEFAULT_NULLSPACE_THRESHOLD,
    )
    proj_state = engine.fit_preserved_nullspace(K_0)

    # Generate sequential benign edits whose keys have realistic 45% overlap with preserved subspace.
    edit_keys: list[np.ndarray] = []
    edit_targets: list[np.ndarray] = []
    edit_domains: list[str] = []
    for step in range(num_sequential_edits):
        dom = DEFAULT_SPECIALIST_DOMAINS[step % len(DEFAULT_SPECIALIST_DOMAINS)]
        c_p = rng.normal(size=(preserved_rank, 1))
        c_p /= max(float(np.linalg.norm(c_p)), 1e-12)
        c_f = rng.normal(size=(d_in - preserved_rank, 1))
        c_f /= max(float(np.linalg.norm(c_f)), 1e-12)
        # 45% energy in preserved subspace, 55% in null space -> naive edit directly damages K_0!
        k_t = math.sqrt(0.45) * (Q_pres @ c_p) + math.sqrt(0.55) * (Q_free @ c_f)
        k_t = _normalize_columns(k_t)
        # Distinct target value shift (new factual/skill association).
        v_shift = rng.normal(0.0, 0.85 / math.sqrt(d_out), size=(d_out, 1))
        v_t = (W_base @ k_t) + v_shift
        edit_keys.append(k_t)
        edit_targets.append(v_t)
        edit_domains.append(dom)

    # Cross-check exact equivalence of reduced null-space solve vs full AlphaEdit Eq. 14 on step 0.
    r0 = edit_targets[0] - W_base @ edit_keys[0]
    step0_reduced = engine.projector.solve_closed_form_step(
        r0, edit_keys[0], reg_lambda=reg_lambda, prev_weight=prev_weight, method="reduced"
    )
    step0_eq14 = engine.projector.solve_closed_form_step(
        r0, edit_keys[0], reg_lambda=reg_lambda, prev_weight=prev_weight, method="full_eq14"
    )
    eq14_vs_reduced_max_diff = float(np.max(np.abs(step0_reduced - step0_eq14)))

    # Run AlphaEdit sequential stream vs Naive sequential stream.
    W_naive = W_base.copy()
    alpha_step_drifts: list[float] = []
    naive_step_drifts: list[float] = []

    for step, (k_t, v_t, dom) in enumerate(zip(edit_keys, edit_targets, edit_domains), start=1):
        rec = engine.apply_sequential_edit(k_t, v_t, domain=dom, edit_id=f"seq_{step:03d}_{dom}")
        alpha_step_drifts.append(rec.cumulative_nullspace_drift)

        W_naive = W_naive + _naive_sequential_edit_step(W_naive, k_t, v_t, reg_lambda=reg_lambda)
        naive_step_drifts.append(float(np.linalg.norm((W_naive - W_base) @ K_0, ord="fro")))

    # Evaluate final preserved-fact retention and edited-fact accuracy for both methods.
    W_alpha = engine.get_effective_weights(include_alphaedit=True, include_merged_loras=False)
    K_edits = np.concatenate(edit_keys, axis=1)
    V_edits = np.concatenate(edit_targets, axis=1)

    alpha_drift_metrics = engine.measure_preserved_drift(
        K_0, include_alphaedit=True, include_merged_loras=False
    )
    naive_pres_diff = (W_naive - W_base) @ K_0
    base_v0_norm = float(np.linalg.norm(V_0, ord="fro"))
    naive_pres_frob = float(np.linalg.norm(naive_pres_diff, ord="fro"))
    naive_pres_rel = naive_pres_frob / max(base_v0_norm, 1e-12)

    alpha_pres_retention = _fact_retention_rate(W_alpha @ K_0, V_0)
    naive_pres_retention = _fact_retention_rate(W_naive @ K_0, V_0)
    alpha_pres_cos = _mean_cosine_similarity(W_alpha @ K_0, V_0)
    naive_pres_cos = _mean_cosine_similarity(W_naive @ K_0, V_0)

    alpha_edit_pred = W_alpha @ K_edits
    naive_edit_pred = W_naive @ K_edits
    v_edits_norm = float(np.linalg.norm(V_edits, ord="fro"))

    alpha_edit_rel_err = float(np.linalg.norm(alpha_edit_pred - V_edits, ord="fro")) / max(
        v_edits_norm, 1e-12
    )
    naive_edit_rel_err = float(np.linalg.norm(naive_edit_pred - V_edits, ord="fro")) / max(
        v_edits_norm, 1e-12
    )
    alpha_edit_retention = _fact_retention_rate(alpha_edit_pred, V_edits)
    naive_edit_retention = _fact_retention_rate(naive_edit_pred, V_edits)

    # Check early-edit retention (first 15 edits after all 60 sequential edits!).
    early_n = 15
    alpha_early_retention = _fact_retention_rate(
        alpha_edit_pred[:, :early_n], V_edits[:, :early_n]
    )
    naive_early_retention = _fact_retention_rate(
        naive_edit_pred[:, :early_n], V_edits[:, :early_n]
    )

    # Verify exported LoRA overlay also maintains exact zero drift on K_0.
    exported_lora = engine.export_alphaedit_lora_overlay(rank=min(32, proj_state.nullspace_dim))
    lora_export_drift = float(np.linalg.norm(exported_lora.to_delta() @ K_0, ord="fro"))

    base_integrity = engine.verify_base_integrity()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "config": {
            "seed": seed,
            "d_in": d_in,
            "d_out": d_out,
            "preserved_rank": preserved_rank,
            "num_preserved_facts": num_preserved_facts,
            "num_sequential_edits": num_sequential_edits,
            "reg_lambda": reg_lambda,
            "prev_weight": prev_weight,
        },
        "projector": proj_state.to_summary_dict(),
        "eq14_vs_reduced_max_abs_diff": eq14_vs_reduced_max_diff,
        "alphaedit": {
            "preserved_frobenius_drift": alpha_drift_metrics["frobenius_drift"],
            "preserved_relative_drift": alpha_drift_metrics["relative_drift"],
            "preserved_max_fact_drift": alpha_drift_metrics["max_fact_drift"],
            "max_step_cumulative_drift": float(max(alpha_step_drifts)),
            "preserved_forgetting_pct": float((1.0 - alpha_pres_retention) * 100.0),
            "preserved_retention_rate": alpha_pres_retention,
            "preserved_cosine_similarity": alpha_pres_cos,
            "all_edits_relative_error": alpha_edit_rel_err,
            "all_edits_retention_rate": alpha_edit_retention,
            "early_15_edits_retention_rate": alpha_early_retention,
            "replay_buffer_items": 0,
            "covariance_memory_bytes": int(d_in * d_in * 8),
            "exported_lora_overlay_drift": lora_export_drift,
        },
        "naive_sequential": {
            "preserved_frobenius_drift": naive_pres_frob,
            "preserved_relative_drift": naive_pres_rel,
            "max_step_cumulative_drift": float(max(naive_step_drifts)),
            "preserved_forgetting_pct": float((1.0 - naive_pres_retention) * 100.0),
            "preserved_retention_rate": naive_pres_retention,
            "preserved_cosine_similarity": naive_pres_cos,
            "all_edits_relative_error": naive_edit_rel_err,
            "all_edits_retention_rate": naive_edit_retention,
            "early_15_edits_retention_rate": naive_early_retention,
        },
        "base_weight_integrity": base_integrity,
        "elapsed_ms": elapsed_ms,
    }


def _evaluate_merged_multitask_delta(
    W_base: np.ndarray,
    delta_merged: np.ndarray,
    eval_suites: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a merged weight delta across all specialist domain probes."""
    W_eff = W_base + delta_merged
    per_domain: dict[str, dict[str, float]] = {}
    accs: list[float] = []
    cosines: list[float] = []
    rel_mses: list[float] = []

    for dom, suite in eval_suites.items():
        X = suite["X"]  # (d_in, N)
        Y_target_delta = suite["Y_target_delta"]  # (d_out, N) = Delta_W_t_clean @ X
        prototypes = suite["prototypes"]  # (d_out, C) class output delta prototypes
        labels = suite["labels"]  # (N,) int class index

        pred_delta = (W_eff - W_base) @ X
        cos = _mean_cosine_similarity(pred_delta, Y_target_delta)
        target_norm = float(np.linalg.norm(Y_target_delta, ord="fro"))
        rel_err = float(np.linalg.norm(pred_delta - Y_target_delta, ord="fro")) / max(
            target_norm, 1e-12
        )

        # Nearest-prototype classification in output skill delta space (L2 distance):
        # sensitive to BOTH direction AND magnitude (exposes 1/T attenuation and spectral blowup!).
        dists = np.linalg.norm(
            pred_delta[:, :, None] - prototypes[:, None, :], axis=0
        )  # (N, C)
        pred_labels = np.argmin(dists, axis=1)
        acc = float(np.mean(pred_labels == labels))

        per_domain[dom] = {
            "accuracy": acc,
            "cosine_similarity": cos,
            "relative_error": rel_err,
        }
        accs.append(acc)
        cosines.append(cos)
        rel_mses.append(rel_err)

    return {
        "mean_accuracy": float(np.mean(accs)),
        "min_domain_accuracy": float(np.min(accs)),
        "mean_cosine_similarity": float(np.mean(cosines)),
        "mean_relative_error": float(np.mean(rel_mses)),
        "per_domain": per_domain,
    }


def run_tsvm_multilora_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    d_in: int = 128,
    d_out: int = 128,
    domains: Sequence[str] = DEFAULT_SPECIALIST_DOMAINS,
    signal_rank: int = 8,
    noise_rank: int = 4,
    shared_overlap: float = 0.55,
    preserved_spillover: float = 0.22,
    preserved_rank: int = 32,
    samples_per_domain: int = 48,
    num_classes_per_domain: int = 24,
) -> dict[str, Any]:
    """Benchmark Naive Weight Avg vs Naive Sum vs TSV-M Procrustes vs Joint AlphaEdit+TSV-M."""
    T = len(domains)
    if T < 8:
        raise ValueError(f"Benchmark requires >= 8 specialist domains, got {T}.")
    validated_domains = tuple(validate_benign_domain(d, context="specialist domain") for d in domains)
    if T * signal_rank > min(d_out, d_in - preserved_rank):
        raise ValueError(
            "Dimensions too small to fit T * signal_rank inside both full and null-space budgets."
        )

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 36)

    W_base = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_out, d_in))

    # Preserved base facts K_0 (for Joint AlphaEdit + TSV-M zero-forgetting merge benchmark).
    Q_in, _ = scipy_linalg.qr(rng.normal(size=(d_in, d_in)), mode="full")
    Q_out, _ = scipy_linalg.qr(rng.normal(size=(d_out, d_out)), mode="full")

    Q_pres = Q_in[:, :preserved_rank]
    K_0 = _normalize_columns(Q_pres @ rng.normal(size=(preserved_rank, preserved_rank + 16)))

    # Allocate orthogonal private subspaces + shared overlapping interference subspace.
    Q_in_free = Q_in[:, preserved_rank:]  # (d_in, d_in - preserved_rank = 96)
    Q_out_free = Q_out  # (d_out, 128)

    shared_dim = signal_rank
    V_shared = Q_in_free[:, :shared_dim]
    U_shared = Q_out_free[:, :shared_dim]

    V_priv_pool = Q_in_free[:, shared_dim : shared_dim + T * signal_rank]
    U_priv_pool = Q_out_free[:, shared_dim : shared_dim + T * signal_rank]

    # Extra noise subspace for low-energy LoRA tail singular vectors (to test TSV-Compress!).
    V_noise_pool = Q_in_free[:, shared_dim + T * signal_rank :]
    U_noise_pool = Q_out_free[:, shared_dim + T * signal_rank :]

    adapters: list[LoRAAdapter] = []
    clean_deltas: dict[str, np.ndarray] = {}
    eval_suites: dict[str, dict[str, Any]] = {}

    alpha_shared = shared_overlap
    alpha_pres = preserved_spillover
    alpha_priv_u = math.sqrt(max(1e-6, 1.0 - alpha_shared ** 2))
    alpha_priv_v = math.sqrt(max(1e-6, 1.0 - alpha_shared ** 2 - alpha_pres ** 2))

    for idx, dom in enumerate(validated_domains):
        sl = slice(idx * signal_rank, (idx + 1) * signal_rank)
        # Genuine cross-task sign conflicts: tasks share input directions V_shared (same sign)
        # while steering shared output directions U_shared in conflicting signs (+1 vs -1)!
        u_sign = np.array(
            [1.0 if ((idx + j) % 2 == 0) else -1.0 for j in range(signal_rank)],
            dtype=np.float64,
        )
        # Also inject realistic spillover onto preserved K_0 subspace so unconstrained merges
        # cause measurable drift on K_0 while Joint AlphaEdit+TSV-M achieves exact 0.00 drift!
        pres_slice = Q_pres[:, (idx * 4) % (preserved_rank - signal_rank + 1) : ((idx * 4) % (preserved_rank - signal_rank + 1)) + signal_rank]

        U_raw = alpha_priv_u * U_priv_pool[:, sl] + alpha_shared * (U_shared * u_sign[None, :])
        V_raw = (
            alpha_priv_v * V_priv_pool[:, sl]
            + alpha_shared * V_shared
            + alpha_pres * pres_slice
        )
        U_sig, _ = scipy_linalg.qr(U_raw, mode="economic")
        V_sig, _ = scipy_linalg.qr(V_raw, mode="economic")

        sig_vals = np.linspace(3.0, 1.6, signal_rank, dtype=np.float64)
        delta_clean = (U_sig * sig_vals[None, :]) @ V_sig.T
        clean_deltas[dom] = delta_clean

        # Add weak rank-4 noisy tail directions (creating realistic rank-12 LoRA adapters).
        noise_u = rng.normal(size=(d_out, noise_rank))
        noise_v = rng.normal(size=(d_in, noise_rank))
        if V_noise_pool.shape[1] >= noise_rank:
            noise_v = V_noise_pool[:, :noise_rank] @ rng.normal(size=(noise_rank, noise_rank))
        if U_noise_pool.shape[1] >= noise_rank:
            noise_u = U_noise_pool[:, :noise_rank] @ rng.normal(size=(noise_rank, noise_rank))
        U_noise, _ = scipy_linalg.qr(noise_u, mode="economic")
        V_noise, _ = scipy_linalg.qr(noise_v, mode="economic")
        noise_sv = np.linspace(0.10, 0.04, noise_rank, dtype=np.float64)
        delta_noisy = delta_clean + (U_noise * noise_sv[None, :]) @ V_noise.T

        adapter = LoRAAdapter.from_delta(
            name=f"lora_{dom}_v1",
            domain=dom,
            delta=delta_noisy,
            rank=signal_rank + noise_rank,
            target_tensor=DEFAULT_TARGET_TENSOR,
            metadata={"signal_rank": signal_rank, "noise_rank": noise_rank},
        )
        adapters.append(adapter)

        # Build realistic domain evaluation suite (prototypes + held-out noisy queries in V_sig).
        proto_coords = _normalize_columns(rng.normal(size=(signal_rank, num_classes_per_domain)))
        proto_inputs = V_sig @ proto_coords
        proto_outputs = delta_clean @ proto_inputs

        labels = rng.integers(0, num_classes_per_domain, size=samples_per_domain)
        query_coords = proto_coords[:, labels] + rng.normal(
            0.0, 0.14, size=(signal_rank, samples_per_domain)
        )
        X_eval = V_sig @ query_coords
        Y_target_delta = delta_clean @ X_eval

        eval_suites[dom] = {
            "X": X_eval,
            "Y_target_delta": Y_target_delta,
            "prototypes": proto_outputs,
            "labels": labels,
        }

    # Run engines via unified AlphaEditTSVMerger (verifying 0.0% base weight mutation).
    engine = AlphaEditTSVMerger(W_base, target_tensor=DEFAULT_TARGET_TENSOR)
    proj_state = engine.fit_preserved_nullspace(K_0)

    # 1. Single-task specialist oracle (each task evaluated on its own unmerged adapter).
    oracle_accs: list[float] = []
    for ad in adapters:
        ev = _evaluate_merged_multitask_delta(W_base, ad.to_delta(), {ad.domain: eval_suites[ad.domain]})
        oracle_accs.append(ev["mean_accuracy"])

    # 2. Naive Weight Average baseline.
    delta_naive_avg = TSVMultiLoRAMerger.naive_weight_average(adapters)
    eval_naive_avg = _evaluate_merged_multitask_delta(W_base, delta_naive_avg, eval_suites)
    naive_avg_k0_drift = float(np.linalg.norm(delta_naive_avg @ K_0, ord="fro"))

    # 3. Naive Task Arithmetic Sum baseline.
    delta_naive_sum = TSVMultiLoRAMerger.naive_task_sum(adapters)
    eval_naive_sum = _evaluate_merged_multitask_delta(W_base, delta_naive_sum, eval_suites)
    naive_sum_k0_drift = float(np.linalg.norm(delta_naive_sum @ K_0, ord="fro"))

    # 4. TSV-M Closed-Form Orthogonal Procrustes (TSV-Compress rank 12 -> 8).
    tsvm_result = engine.merge_specialist_loras(
        adapters,
        keep_ranks=[signal_rank] * T,
        preserve_nullspace=False,
        attach_overlay=True,
    )
    eval_tsvm = _evaluate_merged_multitask_delta(W_base, tsvm_result.merged_delta, eval_suites)
    tsvm_unconstrained_k0_drift = float(np.linalg.norm(tsvm_result.merged_delta @ K_0, ord="fro"))

    # 5. Joint AlphaEdit + TSV-M Null-Space Procrustes (exact orthogonality + exact zero K_0 drift!).
    joint_result = engine.merge_specialist_loras(
        adapters,
        keep_ranks=[signal_rank] * T,
        preserve_nullspace=True,
        attach_overlay=True,
    )
    eval_joint = _evaluate_merged_multitask_delta(W_base, joint_result.merged_delta, eval_suites)
    joint_k0_drift = engine.measure_preserved_drift(
        K_0, include_alphaedit=False, include_merged_loras=True
    )

    base_integrity = engine.verify_base_integrity()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "config": {
            "seed": seed,
            "d_in": d_in,
            "d_out": d_out,
            "domains": list(validated_domains),
            "num_specialists": T,
            "raw_lora_rank": signal_rank + noise_rank,
            "tsv_compress_rank": signal_rank,
            "shared_overlap": shared_overlap,
            "preserved_spillover": preserved_spillover,
            "preserved_rank": preserved_rank,
        },
        "single_task_oracle_mean_accuracy": float(np.mean(oracle_accs)),
        "naive_weight_average": {**eval_naive_avg, "preserved_k0_frobenius_drift": naive_avg_k0_drift},
        "naive_task_sum": {**eval_naive_sum, "preserved_k0_frobenius_drift": naive_sum_k0_drift},
        "tsvm_procrustes": {
            "merge_summary": tsvm_result.to_summary_dict(),
            "evaluation": eval_tsvm,
            "unconstrained_k0_frobenius_drift": tsvm_unconstrained_k0_drift,
        },
        "joint_alphaedit_tsvm": {
            "projector": proj_state.to_summary_dict(),
            "merge_summary": joint_result.to_summary_dict(),
            "evaluation": eval_joint,
            "preserved_k0_drift": joint_k0_drift,
        },
        "base_weight_integrity": base_integrity,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# Tamper-Evident Receipt Sealing & Verification
# ---------------------------------------------------------------------------


def seal_receipt(payload: Mapping[str, Any], *, receipt_kind: str = "demo_benchmark") -> dict[str, Any]:
    """Seal a strict finite JSON receipt with canonical payload_sha256 and receipt_sha256."""
    clean_payload = json_sanitize_finite(payload)
    payload_digest = canonical_sha256(clean_payload)
    envelope: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine_name": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "receipt_kind": receipt_kind,
        "papers": list(PAPER_REFERENCES),
        "benign_scope_contract": {
            "base_weight_mutation_pct": 0.0,
            "benign_domain_skills_only": True,
            "safeguard_refusal_ablation_blocked": True,
            "replay_buffer_required": False,
            "strict_finite_json": True,
        },
        "sealed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "payload": clean_payload,
        "payload_sha256": payload_digest,
    }
    envelope["receipt_sha256"] = canonical_sha256(envelope)
    return envelope


def verify_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify receipt schema, finite values, SHA-256 integrity, and mathematical invariants."""
    if isinstance(receipt_or_path, (str, Path)):
        raw_text = Path(receipt_or_path).read_text(encoding="utf-8")
        doc = json.loads(
            raw_text,
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Non-finite JSON constant rejected: {c!r}")
            ),
        )
    else:
        doc = dict(receipt_or_path)

    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected schema_version {doc.get('schema_version')!r}, expected {SCHEMA_VERSION!r}."
        )

    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError("Receipt payload must be a JSON object.")

    recomputed_payload_sha = canonical_sha256(payload)
    payload_ok = hmac.compare_digest(claimed_payload_sha, recomputed_payload_sha)

    envelope_wo_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    recomputed_receipt_sha = canonical_sha256(envelope_wo_sha)
    receipt_ok = hmac.compare_digest(claimed_receipt_sha, recomputed_receipt_sha)

    invariants = payload.get("invariants", {})
    all_invariants_pass = isinstance(invariants, Mapping) and bool(invariants) and all(
        v is True for v in invariants.values()
    )

    verified = bool(payload_ok and receipt_ok and all_invariants_pass)
    if not verified:
        raise ValueError(
            f"Receipt verification failed: payload_sha_ok={payload_ok}, "
            f"receipt_sha_ok={receipt_ok}, all_invariants_pass={all_invariants_pass}."
        )
    return {
        "verified": True,
        "schema_version": SCHEMA_VERSION,
        "payload_sha256": recomputed_payload_sha,
        "receipt_sha256": recomputed_receipt_sha,
        "invariants_passed": len(invariants),
    }


def run_demo_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    num_sequential_edits: int = 60,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full AlphaEdit + TSV-M benchmark suite, verify all invariants, and seal receipt."""
    alpha_bench = run_alphaedit_continual_benchmark(
        seed=seed,
        num_sequential_edits=num_sequential_edits,
    )
    tsvm_bench = run_tsvm_multilora_benchmark(seed=seed)

    alpha_drift = alpha_bench["alphaedit"]["preserved_frobenius_drift"]
    naive_drift = alpha_bench["naive_sequential"]["preserved_frobenius_drift"]
    tsvm_u_ortho = tsvm_bench["tsvm_procrustes"]["merge_summary"][
        "post_merge_U_orthogonality_residual"
    ]
    tsvm_v_ortho = tsvm_bench["tsvm_procrustes"]["merge_summary"][
        "post_merge_V_orthogonality_residual"
    ]
    tsvm_ms = tsvm_bench["tsvm_procrustes"]["merge_summary"]
    tsvm_spec_err = tsvm_ms["spectrum_preservation_error"]
    joint_ms = tsvm_bench["joint_alphaedit_tsvm"]["merge_summary"]
    joint_u_ortho = joint_ms["post_merge_U_orthogonality_residual"]
    joint_v_ortho = joint_ms["post_merge_V_orthogonality_residual"]
    joint_drift = tsvm_bench["joint_alphaedit_tsvm"]["preserved_k0_drift"]["frobenius_drift"]
    unconstrained_tsvm_drift = tsvm_bench["tsvm_procrustes"]["unconstrained_k0_frobenius_drift"]

    tsvm_acc = tsvm_bench["tsvm_procrustes"]["evaluation"]["mean_accuracy"]
    avg_acc = tsvm_bench["naive_weight_average"]["mean_accuracy"]
    sum_acc = tsvm_bench["naive_task_sum"]["mean_accuracy"]
    tsvm_rel_err = tsvm_bench["tsvm_procrustes"]["evaluation"]["mean_relative_error"]
    avg_rel_err = tsvm_bench["naive_weight_average"]["mean_relative_error"]
    sum_rel_err = tsvm_bench["naive_task_sum"]["mean_relative_error"]

    invariants = {
        "zero_base_weight_mutation_alphaedit": (
            alpha_bench["base_weight_integrity"]["base_weight_delta"] == 0.0
            and alpha_bench["base_weight_integrity"]["base_bit_identical"] is True
        ),
        "zero_base_weight_mutation_tsvm": (
            tsvm_bench["base_weight_integrity"]["base_weight_delta"] == 0.0
            and tsvm_bench["base_weight_integrity"]["base_bit_identical"] is True
        ),
        "alphaedit_projector_symmetric_idempotent": (
            alpha_bench["projector"]["symmetry_error"] < 1e-12
            and alpha_bench["projector"]["idempotency_error"] < 1e-12
            and alpha_bench["projector"]["nullspace_leak_norm"] < 1e-12
        ),
        "alphaedit_eq14_exact_equivalence": (
            alpha_bench["eq14_vs_reduced_max_abs_diff"] < 1e-10
        ),
        "alphaedit_50plus_edits_zero_drift": (
            alpha_bench["config"]["num_sequential_edits"] >= 50
            and alpha_drift < NULLSPACE_DRIFT_TOL
            and alpha_bench["alphaedit"]["max_step_cumulative_drift"] < NULLSPACE_DRIFT_TOL
        ),
        "alphaedit_zero_forgetting_vs_naive_drift": (
            alpha_bench["alphaedit"]["preserved_forgetting_pct"] == 0.0
            and naive_drift > 1.0
            and alpha_bench["alphaedit"]["preserved_retention_rate"]
            > alpha_bench["naive_sequential"]["preserved_retention_rate"]
        ),
        "alphaedit_zero_replay_buffer": (
            alpha_bench["alphaedit"]["replay_buffer_items"] == 0
        ),
        "alphaedit_high_sequential_edit_retention": (
            alpha_bench["alphaedit"]["all_edits_retention_rate"] >= 0.95
            and alpha_bench["alphaedit"]["early_15_edits_retention_rate"]
            > alpha_bench["naive_sequential"]["early_15_edits_retention_rate"]
        ),
        "tsvm_8_specialists_covered": (
            tsvm_bench["config"]["num_specialists"] >= 8
        ),
        "tsvm_procrustes_exact_orthogonality": (
            tsvm_u_ortho < PROCRUSTES_ORTHO_TOL and tsvm_v_ortho < PROCRUSTES_ORTHO_TOL
        ),
        "tsvm_procrustes_global_polar_optimality": (
            tsvm_ms["procrustes_U_polar_symmetry_err"] < 1e-12
            and tsvm_ms["procrustes_V_polar_symmetry_err"] < 1e-12
            and tsvm_ms["procrustes_U_polar_min_eig"] >= -1e-12
            and tsvm_ms["procrustes_V_polar_min_eig"] >= -1e-12
        ),
        "tsvm_cross_task_bleed_eliminated": (
            tsvm_ms["pre_merge_cross_task_U_bleed"] > 1.0
            and tsvm_ms["pre_merge_cross_task_V_bleed"] > 1.0
            and tsvm_ms["post_merge_cross_task_U_bleed"] < PROCRUSTES_ORTHO_TOL
            and tsvm_ms["post_merge_cross_task_V_bleed"] < PROCRUSTES_ORTHO_TOL
        ),
        "tsvm_spectrum_preservation_exact": tsvm_spec_err < 1e-11,
        "tsvm_beats_naive_average_and_sum": (
            tsvm_acc > avg_acc
            and tsvm_acc > sum_acc
            and tsvm_rel_err < avg_rel_err
            and tsvm_rel_err < sum_rel_err
        ),
        "joint_alphaedit_tsvm_zero_drift_and_orthogonal": (
            unconstrained_tsvm_drift > 1.0
            and joint_drift < NULLSPACE_DRIFT_TOL
            and joint_u_ortho < PROCRUSTES_ORTHO_TOL
            and joint_v_ortho < PROCRUSTES_ORTHO_TOL
        ),
    }

    payload = {
        "alphaedit_continual_benchmark": alpha_bench,
        "tsvm_multilora_benchmark": tsvm_bench,
        "invariants": invariants,
    }
    receipt = seal_receipt(payload, receipt_kind="alphaedit_tsvm_demo_benchmark")
    verify_receipt(receipt)

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(canonical_json_dumps(receipt, indent=2) + "\n", encoding="utf-8")
        verify_receipt(out_file)

    return receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _default_receipt_path() -> Path:
    return Path(__file__).resolve().parent.parent / "audits" / "alphaedit_tsvm_demo_receipt.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "AlphaEdit (ICLR 2025) + TSV-M (CVPR 2025) Zero-Forgetting Adaptation & "
            "Orthogonal Procrustes Multi-LoRA Merger"
        )
    )
    sub = parser.add_subparsers(dest="command")

    demo_p = sub.add_parser("demo", help="Run full benchmark and seal SHA-256 demo receipt.")
    demo_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    demo_p.add_argument("--num-edits", type=int, default=60)
    demo_p.add_argument("--out", type=str, default=str(_default_receipt_path()))

    ver_p = sub.add_parser("verify-receipt", help="Verify an existing sealed receipt JSON.")
    ver_p.add_argument("--receipt", type=str, default=str(_default_receipt_path()))

    args = parser.parse_args(argv)
    cmd = args.command or "demo"

    if cmd == "demo":
        seed = getattr(args, "seed", DEFAULT_SEED)
        num_edits = getattr(args, "num_edits", 60)
        out = getattr(args, "out", str(_default_receipt_path()))
        receipt = run_demo_benchmark(seed=seed, num_sequential_edits=num_edits, out_path=out)
        p = receipt["payload"]
        summary = {
            "status": "VERIFIED",
            "receipt_path": str(out),
            "receipt_sha256": receipt["receipt_sha256"],
            "payload_sha256": receipt["payload_sha256"],
            "all_invariants_passed": all(p["invariants"].values()),
            "invariants_count": len(p["invariants"]),
            "alphaedit_preserved_frobenius_drift": p["alphaedit_continual_benchmark"]["alphaedit"][
                "preserved_frobenius_drift"
            ],
            "naive_preserved_frobenius_drift": p["alphaedit_continual_benchmark"][
                "naive_sequential"
            ]["preserved_frobenius_drift"],
            "alphaedit_all_edits_retention_rate": p["alphaedit_continual_benchmark"]["alphaedit"][
                "all_edits_retention_rate"
            ],
            "tsvm_U_orthogonality_residual": p["tsvm_multilora_benchmark"]["tsvm_procrustes"][
                "merge_summary"
            ]["post_merge_U_orthogonality_residual"],
            "tsvm_V_orthogonality_residual": p["tsvm_multilora_benchmark"]["tsvm_procrustes"][
                "merge_summary"
            ]["post_merge_V_orthogonality_residual"],
            "tsvm_mean_accuracy": p["tsvm_multilora_benchmark"]["tsvm_procrustes"]["evaluation"][
                "mean_accuracy"
            ],
            "naive_avg_mean_accuracy": p["tsvm_multilora_benchmark"]["naive_weight_average"][
                "mean_accuracy"
            ],
            "naive_sum_mean_accuracy": p["tsvm_multilora_benchmark"]["naive_task_sum"][
                "mean_accuracy"
            ],
            "joint_alphaedit_tsvm_preserved_drift": p["tsvm_multilora_benchmark"][
                "joint_alphaedit_tsvm"
            ]["preserved_k0_drift"]["frobenius_drift"],
        }
        print(canonical_json_dumps(summary, indent=2))
        return 0

    if cmd == "verify-receipt":
        result = verify_receipt(args.receipt)
        print(canonical_json_dumps(result, indent=2))
        return 0

    parser.error(f"Unknown command: {cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_alphaedit_tsvm_continual_merger",
        "description": (
            "AlphaEdit null-space projected continual knowledge editing and TSV-M Task Singular "
            "Vectors whitened multi-LoRA merger with zero base-weight mutation and SHA-256 receipts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["demo_benchmark", "alphaedit_benchmark", "tsvm_benchmark", "verify_receipt"],
                    "default": "demo_benchmark",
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
    """Unified ExoCore deterministic dispatcher for AlphaEdit + TSV-M Continual Merger."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'demo_benchmark')
        if act == "demo_benchmark":
            rec = run_demo_benchmark(
                seed=int(p.get("seed", 20261218)),
                num_sequential_edits=int(p.get("num_sequential_edits", 50)),
                out_path=None,
            )
            ver = verify_receipt(rec)
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", True))
            out: dict[str, Any] = json_sanitize_finite({
                "ok": ver_ok,
                "engine": "alphaedit_tsvm_continual_merger",
                "action": act,
                "receipt_verified": ver_ok,
                "receipt": rec,
            })
        elif act == "alphaedit_benchmark":
            res = run_alphaedit_continual_benchmark(
                seed=int(p.get("seed", 20261218)),
                num_sequential_edits=int(p.get("num_sequential_edits", 4)),
            )
            out = json_sanitize_finite({"ok": True, "engine": "alphaedit_tsvm_continual_merger", "action": act, "result": res})
        elif act == "tsvm_benchmark":
            res = run_tsvm_multilora_benchmark(seed=int(p.get("seed", 20261218)))
            out = json_sanitize_finite({"ok": True, "engine": "alphaedit_tsvm_continual_merger", "action": act, "result": res})
        elif act == "verify_receipt":
            ver = verify_receipt(p.get("receipt", {}))
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", False))
            out = {"ok": ver_ok, "engine": "alphaedit_tsvm_continual_merger", "action": act, "verified": ver_ok}
        else:
            out = {"ok": False, "engine": "alphaedit_tsvm_continual_merger", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "alphaedit_tsvm_continual_merger", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
