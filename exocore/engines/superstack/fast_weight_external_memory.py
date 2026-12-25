#!/usr/bin/env python3
"""MIT Fast-Weight External Neural Memory Engine (Wave 17 Super-Engine #30).

Inspired by:
  - MIT Fast-Weight External Neural Memory (arXiv:2612.27029, Dec 19, 2026)
  - DUNE Derived-Fact Causal Invalidation Graph
  - R3GAN2-Style Magnitude-Preserving Spectral / Frobenius Stabilization

Replaces passive append-only vector-DB RAG with a dynamic, NumPy-backed,
multi-head associative fast-weight matrix bank W_h in R^{d_v x d_k}:

  1. Exact Delta-Rule Write & Overwrite:
       W_decayed = lambda * W
       W <- W_decayed + eta * (v - W_decayed @ k_hat) @ d^T
     where k_hat = k / ||k||_2 is the normalized key, and d is either:
       - k_hat (pure rank-1 Delta-Rule; exact for orthogonal keys:
         W_new @ k_hat = v and W_new @ k_j = W @ k_j for k_hat^T k_j = 0), OR
       - the exact Modified Gram-Schmidt / QR biorthogonal dual vector
         (d^T k_hat = 1 and d^T k_j = 0 for all other active keys in head h),
         achieving exact < 1e-12 associative retrieval & overwrite even on
         correlated non-orthogonal keys up to rank capacity d_k per head.
     When lambda = 1.0, W_decayed = W, matching W <- lambda W + eta (v - W k_hat) k_hat^T
     identically; when lambda < 1.0, decaying W before the residual preserves
     exact overwrite at eta = 1.0 with zero negative-eigenvalue oscillation.

  2. Multi-Head Sharded Fast-Weight Banks & R3GAN2 Magnitude Stabilization:
     - H independent fast-weight matrices W_0, ..., W_{H-1} with deterministic
       hash or least-loaded routing and per-head rank-capacity tracking.
     - R3GAN2-style magnitude normalization enforces strict upper bounds on both
       spectral norm ||W_h||_2 <= max_spectral_norm and Frobenius/RMS energy
       ||W_h||_F <= min(max_frobenius_norm, max_rms_magnitude * sqrt(d_v * d_k)),
       preventing weight explosion over arbitrary write horizons while leaving
       in-budget writes completely undistorted.

  3. DUNE Derived-Memory Invalidation Graph:
     - Explicit acyclic causal DAG: base_fact -> derived_hypothesis (arbitrary
       multi-hop depth, with strict cycle detection and hash-chained audit ledger).
     - Overwriting a base fact via Delta-Rule automatically collects all
       transitively dependent derived hypotheses and simultaneously erases them
       from their fast-weight matrices W_h via exact dual-key projection
       W_h <- W_h - (W_h K_del) K_tilde_del^T, driving ||W_h @ k_del||_2 -> 0
       while keeping all unrelated facts exact.

  4. Strict Owner-Sovereign Contract & Security Hygiene:
     - 0.0% base LLM weight mutation (external memory only).
     - Strict finite JSON serialization (`allow_nan=False`).
     - Zero eval/exec/compile/__import__/pickle/subprocess/shell=True/network.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Protocol Constants & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

MODULE_NAME = "fast_weight_external_memory"
MODULE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.superstack.fast_weight_external_memory_receipt.v1"
GENESIS_HASH = "0" * 64

FACT_STATUS_ACTIVE = "ACTIVE"
FACT_STATUS_INVALIDATED = "INVALIDATED"
FACT_STATUS_ERASED = "ERASED"
VALID_FACT_STATUSES: frozenset[str] = frozenset(
    {FACT_STATUS_ACTIVE, FACT_STATUS_INVALIDATED, FACT_STATUS_ERASED}
)

FACT_KIND_BASE = "BASE"
FACT_KIND_DERIVED = "DERIVED"

DECORRELATION_NONE = "none"
DECORRELATION_GRAM_SCHMIDT = "gram_schmidt"
DECORRELATION_QR = "qr"
VALID_DECORRELATION_MODES: frozenset[str] = frozenset(
    {DECORRELATION_NONE, DECORRELATION_GRAM_SCHMIDT, DECORRELATION_QR}
)

ROUTING_HASH = "hash"
ROUTING_LEAST_LOADED = "least_loaded"
VALID_ROUTING_MODES: frozenset[str] = frozenset({ROUTING_HASH, ROUTING_LEAST_LOADED})

PAPER_REFERENCES: tuple[str, ...] = (
    "arXiv:2612.27029 (MIT Fast-Weight External Neural Memory, Dec 19, 2026)",
    "DUNE Derived-Memory Causal Invalidation Graph (Transitive Truth Maintenance)",
    "R3GAN2-Style Magnitude-Preserving Spectral & Frobenius Energy Normalization",
)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "advisory_only": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "external_memory_only": True,
    "hard_overrides_disabled": True,
    "owner_sovereign_mode": True,
    "read_only_telemetry": True,
}

_TOKEN_RE = re.compile(r"[a-z0-9_.+-]+")


# ---------------------------------------------------------------------------
# Canonical Serialization, SHA-256 Sealing & Finite Validation
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return a UTC ISO-8601 timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(obj: Any) -> str:
    """Serialize *obj* to deterministic, strictly finite canonical JSON."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_canonical(obj: Any) -> str:
    """Compute hex SHA-256 over the canonical finite JSON encoding of *obj*."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 over UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_finite_float(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _ensure_finite_vector(
    vec: Sequence[float] | np.ndarray,
    name: str,
    expected_dim: int | None = None,
) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise ValueError(
            f"{name} dimension mismatch: expected {expected_dim}, got {arr.shape[0]}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf).")
    return arr.copy()


def _normalize_key(vec: Sequence[float] | np.ndarray, expected_dim: int) -> np.ndarray:
    arr = _ensure_finite_vector(vec, "key_vec", expected_dim=expected_dim)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("key_vec must have non-zero L2 norm (> 1e-12).")
    return arr / norm


def _validate_fact_id(fact_id: str) -> str:
    cleaned = str(fact_id).strip()
    if not cleaned:
        raise ValueError("fact_id must be a non-empty string.")
    return cleaned


def _stable_seed_from_text(namespace: str, text: str) -> int:
    digest = hashlib.sha256(f"{namespace}::{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def orthogonalize_keys_gram_schmidt(keys: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Orthonormalize a batch of key vectors (rows) using DGKS Modified Gram-Schmidt.

    Returns an array of shape ``(n, d)`` with orthonormal rows (``Q @ Q.T == I``).
    Raises ``ValueError`` if keys are linearly dependent or ``n > d``.
    """
    mat = np.asarray(keys, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("keys must be a non-empty 2D array of shape (n, d).")
    if not bool(np.all(np.isfinite(mat))):
        raise ValueError("keys contain non-finite values.")
    n, d = mat.shape
    if n > d:
        raise ValueError(f"Cannot orthonormalize {n} keys in dimension {d} (n > d).")
    out = np.zeros((n, d), dtype=np.float64)
    for i in range(n):
        v = mat[i].copy()
        if i > 0:
            prev = out[:i]
            v = v - prev.T @ (prev @ v)
            v = v - prev.T @ (prev @ v)  # DGKS reorthogonalization
        norm = float(np.linalg.norm(v))
        if norm <= 1e-12:
            raise ValueError(f"Key row {i} is linearly dependent on previous keys (residual={norm}).")
        out[i] = v / norm
    return out


def orthogonalize_keys_qr(keys: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Orthonormalize a batch of key vectors (rows) using reduced QR decomposition.

    Returns an array of shape ``(n, d)`` with orthonormal rows (``Q @ Q.T == I``).
    Raises ``ValueError`` if keys are rank-deficient or ``n > d``.
    """
    mat = np.asarray(keys, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("keys must be a non-empty 2D array of shape (n, d).")
    if not bool(np.all(np.isfinite(mat))):
        raise ValueError("keys contain non-finite values.")
    n, d = mat.shape
    if n > d:
        raise ValueError(f"Cannot orthonormalize {n} keys in dimension {d} (n > d).")
    q, r = np.linalg.qr(mat.T, mode="reduced")
    diag = np.diag(r)
    if bool(np.any(np.abs(diag) <= 1e-12)):
        raise ValueError("Input key matrix is rank-deficient and cannot be orthonormalized.")
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q = q * signs[np.newaxis, :]
    return q.T.copy()


# ---------------------------------------------------------------------------
# Deterministic Hash & Semantic Text Encoder (Zero External Models)
# ---------------------------------------------------------------------------


class DeterministicHashEncoder:
    """Deterministic SHA-256-seeded key/value/semantic vector encoder.

    Produces reproducible unit-norm float64 embeddings independent of Python's
    hash randomization (`PYTHONHASHSEED`).
    """

    def __init__(self, *, seed_namespace: str = "fwem.v1") -> None:
        self.seed_namespace = str(seed_namespace)
        self._key_cache: dict[tuple[str, int], np.ndarray] = {}
        self._val_cache: dict[tuple[str, int], np.ndarray] = {}
        self._sem_cache: dict[tuple[str, int], np.ndarray] = {}

    def encode_key(self, text: str, dim: int) -> np.ndarray:
        """Encode an entity/fact key string to a deterministic unit vector in R^dim."""
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        norm_text = text.strip().lower()
        if not norm_text:
            raise ValueError("key text must be non-empty.")
        cache_key = (norm_text, dim)
        cached = self._key_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        rng = np.random.default_rng(_stable_seed_from_text(f"{self.seed_namespace}.key", norm_text))
        vec = rng.standard_normal(dim).astype(np.float64)
        norm = float(np.linalg.norm(vec))
        unit = vec / (norm if norm > 1e-12 else 1.0)
        self._key_cache[cache_key] = unit
        return unit.copy()

    def encode_value(self, text: str, dim: int) -> np.ndarray:
        """Encode a value payload string to a deterministic unit vector in R^dim."""
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        norm_text = text.strip()
        if not norm_text:
            raise ValueError("value text must be non-empty.")
        cache_key = (norm_text, dim)
        cached = self._val_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        rng = np.random.default_rng(_stable_seed_from_text(f"{self.seed_namespace}.val", norm_text))
        vec = rng.standard_normal(dim).astype(np.float64)
        norm = float(np.linalg.norm(vec))
        unit = vec / (norm if norm > 1e-12 else 1.0)
        self._val_cache[cache_key] = unit
        return unit.copy()

    def encode_semantic_text(self, text: str, dim: int) -> np.ndarray:
        """Encode free text via deterministic token + bigram random projection.

        Preserves genuine lexical & compositional cosine similarity between
        related documents and queries (used for the fair NaiveStaticCosineRAG
        baseline and optional semantic retrieval).
        """
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        norm_text = text.strip().lower()
        if not norm_text:
            raise ValueError("semantic text must be non-empty.")
        cache_key = (norm_text, dim)
        cached = self._sem_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        tokens = _TOKEN_RE.findall(norm_text)
        if not tokens:
            tokens = [norm_text]

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.0))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i : i + 3]}", 0.35))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.25))

        accum = np.zeros(dim, dtype=np.float64)
        for feat, weight in features:
            h = hashlib.sha256(f"{self.seed_namespace}.sem::{feat}".encode("utf-8")).digest()
            # Use 4 hashed signed projections per feature (count-sketch / JL sparse projection)
            for slot in range(4):
                idx = int.from_bytes(h[slot * 4 : slot * 4 + 2], "big") % dim
                sign = 1.0 if (h[slot * 4 + 2] & 1) == 0 else -1.0
                accum[idx] += sign * weight

        norm = float(np.linalg.norm(accum))
        if norm <= 1e-12:
            unit = self.encode_key(norm_text, dim)
        else:
            unit = accum / norm
        self._sem_cache[cache_key] = unit
        return unit.copy()


# ---------------------------------------------------------------------------
# Dataclasses for Structured Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadWriteResult:
    head_id: int
    fact_id: str
    was_overwrite: bool
    decorrelation_used: str
    decorrelation_fallback: bool
    prediction_error_before: float
    prediction_error_after: float
    spectral_norm: float
    frobenius_norm: float
    rms_magnitude: float
    stabilized: bool
    utilization: float


@dataclass
class FactRecord:
    fact_id: str
    kind: str
    status: str
    head_id: int
    version: int
    depends_on: tuple[str, ...] = ()
    parent_versions: dict[str, int] = field(default_factory=dict)
    key_text: str | None = None
    value_label: str | None = None
    invalidated_by: str | None = None
    invalidated_at_version: int | None = None
    invalidation_reason: str | None = None
    created_step: int = 0
    updated_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "kind": self.kind,
            "status": self.status,
            "head_id": self.head_id,
            "version": self.version,
            "depends_on": list(self.depends_on),
            "parent_versions": dict(self.parent_versions),
            "key_text": self.key_text,
            "value_label": self.value_label,
            "invalidated_by": self.invalidated_by,
            "invalidated_at_version": self.invalidated_at_version,
            "invalidation_reason": self.invalidation_reason,
            "created_step": self.created_step,
            "updated_step": self.updated_step,
        }


@dataclass(frozen=True)
class WriteReceipt:
    fact_id: str
    head_id: int
    version: int
    was_overwrite: bool
    mutated: bool
    prediction_error_before: float
    prediction_error_after: float
    invalidated_hypotheses: tuple[str, ...]
    erased_residual_norms: dict[str, float]
    head_spectral_norm: float
    head_frobenius_norm: float
    stabilized: bool
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "head_id": self.head_id,
            "version": self.version,
            "was_overwrite": self.was_overwrite,
            "mutated": self.mutated,
            "prediction_error_before": round(self.prediction_error_before, 10),
            "prediction_error_after": round(self.prediction_error_after, 10),
            "invalidated_hypotheses": list(self.invalidated_hypotheses),
            "erased_residual_norms": {
                k: round(v, 12) for k, v in self.erased_residual_norms.items()
            },
            "head_spectral_norm": round(self.head_spectral_norm, 8),
            "head_frobenius_norm": round(self.head_frobenius_norm, 8),
            "stabilized": self.stabilized,
            "latency_ms": round(self.latency_ms, 6),
        }


@dataclass(frozen=True)
class ReadResult:
    fact_id: str | None
    head_id: int
    status: str
    is_active: bool
    vector: np.ndarray
    signal_norm: float
    decoded_value: str | None
    decoded_cosine: float
    invalidated_by: str | None
    version: int | None
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "head_id": self.head_id,
            "status": self.status,
            "is_active": self.is_active,
            "signal_norm": round(self.signal_norm, 10),
            "decoded_value": self.decoded_value,
            "decoded_cosine": round(self.decoded_cosine, 8),
            "invalidated_by": self.invalidated_by,
            "version": self.version,
            "latency_ms": round(self.latency_ms, 6),
        }


@dataclass(frozen=True)
class EraseReceipt:
    fact_id: str
    erased_fact_ids: tuple[str, ...]
    erased_residual_norms: dict[str, float]
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "erased_fact_ids": list(self.erased_fact_ids),
            "erased_residual_norms": {
                k: round(v, 12) for k, v in self.erased_residual_norms.items()
            },
            "latency_ms": round(self.latency_ms, 6),
        }


# ---------------------------------------------------------------------------
# Single Fast-Weight Associative Head with Delta-Rule + QR/GS + R3GAN2 Bound
# ---------------------------------------------------------------------------


class FastWeightHead:
    """One associative fast-weight matrix W in R^{d_v x d_k}.

    Supports:
      - Exact Delta-Rule associative write & overwrite:
          W_d = lambda * W
          W <- W_d + eta * (v - W_d @ k_hat) @ d^T
      - Optional Modified Gram-Schmidt / QR biorthogonal key decorrelation
        with DGKS reorthogonalization for machine-precision retrieval on
        correlated keys (up to d_k active keys per head).
      - Simultaneous exact multi-key erasure (for DUNE cascade invalidation).
      - R3GAN2-style spectral & Frobenius/RMS energy stabilization.
    """

    def __init__(
        self,
        head_id: int,
        key_dim: int = 64,
        value_dim: int = 64,
        *,
        decay_lambda: float = 1.0,
        learning_rate_eta: float = 1.0,
        key_decorrelation: str = DECORRELATION_QR,
        max_spectral_norm: float = 8.0,
        max_frobenius_norm: float = 32.0,
        max_rms_magnitude: float | None = None,
        min_residual_norm: float = 1e-4,
    ) -> None:
        if key_dim <= 0 or value_dim <= 0:
            raise ValueError("key_dim and value_dim must be positive integers.")
        lam = _validate_finite_float(decay_lambda, "decay_lambda")
        eta = _validate_finite_float(learning_rate_eta, "learning_rate_eta")
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"decay_lambda must be in (0, 1], got {lam}")
        if not (0.0 < eta <= 2.0):
            raise ValueError(f"learning_rate_eta must be in (0, 2], got {eta}")
        if key_decorrelation not in VALID_DECORRELATION_MODES:
            raise ValueError(
                f"key_decorrelation must be one of {sorted(VALID_DECORRELATION_MODES)}, got {key_decorrelation!r}"
            )
        spec_cap = _validate_finite_float(max_spectral_norm, "max_spectral_norm")
        frob_cap = _validate_finite_float(max_frobenius_norm, "max_frobenius_norm")
        rms_cap = (
            None
            if max_rms_magnitude is None
            else _validate_finite_float(max_rms_magnitude, "max_rms_magnitude")
        )
        min_res = _validate_finite_float(min_residual_norm, "min_residual_norm")
        if spec_cap <= 0.0 or frob_cap <= 0.0 or min_res <= 0.0:
            raise ValueError("Norm bounds and min_residual_norm must be strictly positive.")
        if rms_cap is not None and rms_cap <= 0.0:
            raise ValueError("max_rms_magnitude must be strictly positive when set.")

        self.head_id = int(head_id)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.decay_lambda = lam
        self.learning_rate_eta = eta
        self.key_decorrelation = key_decorrelation
        self.max_spectral_norm = spec_cap
        self.max_rms_magnitude = rms_cap
        self.effective_frobenius_cap = (
            frob_cap
            if rms_cap is None
            else min(frob_cap, rms_cap * math.sqrt(float(self.key_dim * self.value_dim)))
        )
        self.min_residual_norm = min_res

        # Core fast-weight matrix W in R^{d_v x d_k}
        self.W: np.ndarray = np.zeros((self.value_dim, self.key_dim), dtype=np.float64)

        # Active + nullspace-tombstone slot tracking & compact QR basis K = Q @ R
        # Keeping erased keys pinned as nullspace tombstones (while rank < d_k)
        # ensures subsequent correlated writes have dual vectors strictly orthogonal
        # to erased keys, preserving ||W @ k_erased||_2 ~ 0 permanently!
        self._slot_ids: list[str] = []
        self._slot_index: dict[str, int] = {}
        self._tombstone_ids: set[str] = set()
        self._K: np.ndarray = np.zeros((self.key_dim, 0), dtype=np.float64)
        self._Q: np.ndarray = np.zeros((self.key_dim, 0), dtype=np.float64)
        self._R: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._is_orthonormal: bool = True
        self._overflow_keys: dict[str, np.ndarray] = {}

        # Rigorous Weyl spectral-norm upper-bound tracker (0 approximation risk!)
        self._sigma_upper_bound: float = 0.0

        # Counters
        self.total_writes: int = 0
        self.total_overwrites: int = 0
        self.total_erasures: int = 0
        self.spectral_clips: int = 0
        self.frobenius_clips: int = 0
        self.decorrelation_fallbacks: int = 0

    @property
    def active_count(self) -> int:
        return (len(self._slot_ids) - len(self._tombstone_ids)) + len(self._overflow_keys)

    @property
    def tombstone_count(self) -> int:
        return len(self._tombstone_ids)

    @property
    def basis_rank(self) -> int:
        return len(self._slot_ids)

    @property
    def utilization(self) -> float:
        return float(self.active_count) / float(self.key_dim)

    def has_fact(self, fact_id: str) -> bool:
        return (
            fact_id in self._slot_index and fact_id not in self._tombstone_ids
        ) or fact_id in self._overflow_keys

    def get_key(self, fact_id: str) -> np.ndarray | None:
        idx = self._slot_index.get(fact_id)
        if idx is not None and fact_id not in self._tombstone_ids:
            return self._K[:, idx].copy()
        ov = self._overflow_keys.get(fact_id)
        if ov is not None:
            return ov.copy()
        return None

    def frobenius_norm(self) -> float:
        return float(np.linalg.norm(self.W, ord="fro"))

    def rms_magnitude(self) -> float:
        return self.frobenius_norm() / math.sqrt(float(self.key_dim * self.value_dim))

    def spectral_norm(self) -> float:
        """Return exact largest singular value ||W||_2."""
        frob = self.frobenius_norm()
        if frob <= 1e-15:
            return 0.0
        svals = np.linalg.svd(self.W, compute_uv=False)
        return float(svals[0])

    def _apply_r3gan2_stabilizer(self, delta_spectral_norm: float) -> tuple[bool, float, float]:
        """Enforce R3GAN2-style Frobenius/RMS and spectral norm stability bounds.

        Uses exact Weyl inequality tracking:
            ||W_new||_2 <= min(||W_new||_F, sigma_prev + ||Delta W||_2)
        to guarantee 0% chance of missing a spectral spike while avoiding SVD
        overhead on in-budget writes (leaving exact writes completely untouched).
        """
        if not bool(np.all(np.isfinite(self.W))):
            raise RuntimeError(f"Non-finite fast weights detected in head {self.head_id}.")

        stabilized = False
        frob = self.frobenius_norm()
        if frob > self.effective_frobenius_cap:
            scale = self.effective_frobenius_cap / frob
            self.W *= scale
            self._sigma_upper_bound = (self._sigma_upper_bound + delta_spectral_norm) * scale
            frob = self.effective_frobenius_cap
            self.frobenius_clips += 1
            stabilized = True
        else:
            self._sigma_upper_bound = self._sigma_upper_bound + delta_spectral_norm

        sigma_upper = min(frob, self._sigma_upper_bound)
        if sigma_upper <= self.max_spectral_norm:
            self._sigma_upper_bound = sigma_upper
            return stabilized, sigma_upper, frob

        # Upper bound crossed max_spectral_norm: verify exact spectral norm via SVD
        exact_sigma = self.spectral_norm()
        if exact_sigma > self.max_spectral_norm:
            scale = self.max_spectral_norm / exact_sigma
            self.W *= scale
            frob = self.frobenius_norm()
            exact_sigma = self.max_spectral_norm
            self.spectral_clips += 1
            stabilized = True
        self._sigma_upper_bound = exact_sigma
        return stabilized, exact_sigma, frob

    def _dual_for_existing_slot(self, idx: int) -> np.ndarray:
        if self._is_orthonormal:
            return self._K[:, idx]
        m = self._R.shape[0]
        e = np.zeros(m, dtype=np.float64)
        e[idx] = 1.0
        z = np.linalg.solve(self._R.T, e)
        return self._Q @ z

    def _rebuild_qr_from_K(self) -> None:
        m = self._K.shape[1]
        if m == 0:
            self._Q = np.zeros((self.key_dim, 0), dtype=np.float64)
            self._R = np.zeros((0, 0), dtype=np.float64)
            self._is_orthonormal = True
            return
        q, r = np.linalg.qr(self._K, mode="reduced")
        # Normalize signs so diagonal of R is strictly positive
        diag_signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
        q = q * diag_signs[np.newaxis, :]
        r = diag_signs[:, np.newaxis] * r
        self._Q = q
        self._R = r
        # Check if remaining keys are orthonormal
        off_diag = r - np.eye(m, dtype=np.float64)
        self._is_orthonormal = bool(np.max(np.abs(off_diag)) < 1e-10)

    def _prune_slots_physically(self, remove_ids: set[str]) -> None:
        if not remove_ids:
            return
        keep_idxs = [i for i, fid in enumerate(self._slot_ids) if fid not in remove_ids]
        self._slot_ids = [self._slot_ids[i] for i in keep_idxs]
        self._slot_index = {fid: idx for idx, fid in enumerate(self._slot_ids)}
        self._tombstone_ids.difference_update(remove_ids)
        self._K = (
            self._K[:, keep_idxs]
            if keep_idxs
            else np.zeros((self.key_dim, 0), dtype=np.float64)
        )
        if self.key_decorrelation != DECORRELATION_NONE:
            if self._is_orthonormal and keep_idxs:
                self._Q = self._Q[:, keep_idxs]
                self._R = np.eye(len(keep_idxs), dtype=np.float64)
            else:
                self._rebuild_qr_from_K()

    def _append_to_qr(self, fact_id: str, k_hat: np.ndarray) -> tuple[np.ndarray, bool]:
        """Insert a new key into the compact QR basis using DGKS Modified Gram-Schmidt.

        Returns `(dual_vector, used_fallback)`.
        """
        # If basis reached rank capacity but holds tombstones, reclaim oldest tombstone first
        if self._Q.shape[1] >= self.key_dim and self._tombstone_ids:
            oldest_tomb = next(fid for fid in self._slot_ids if fid in self._tombstone_ids)
            self._prune_slots_physically({oldest_tomb})

        m = self._Q.shape[1]
        if m >= self.key_dim:
            self._overflow_keys[fact_id] = k_hat.copy()
            self.decorrelation_fallbacks += 1
            return k_hat, True

        if m == 0:
            self._slot_index[fact_id] = 0
            self._slot_ids.append(fact_id)
            self._K = k_hat[:, np.newaxis].copy()
            self._Q = k_hat[:, np.newaxis].copy()
            self._R = np.ones((1, 1), dtype=np.float64)
            self._is_orthonormal = True
            return k_hat, False

        # Modified Gram-Schmidt with DGKS reorthogonalization (twice is enough)
        c1 = self._Q.T @ k_hat
        u = k_hat - self._Q @ c1
        c2 = self._Q.T @ u
        u = u - self._Q @ c2
        c = c1 + c2
        r_diag = float(np.linalg.norm(u))

        if r_diag < self.min_residual_norm:
            # Nearly linearly dependent on existing basis: avoid 1/r_diag blowup
            self._overflow_keys[fact_id] = k_hat.copy()
            self.decorrelation_fallbacks += 1
            return k_hat, True

        q_new = u / r_diag
        dual_vec = q_new / r_diag  # satisfies dual_vec^T k_hat = 1 and dual_vec^T k_j = 0

        if float(np.linalg.norm(c)) > 1e-10 or abs(r_diag - 1.0) > 1e-10:
            self._is_orthonormal = False

        new_idx = len(self._slot_ids)
        self._slot_index[fact_id] = new_idx
        self._slot_ids.append(fact_id)
        self._K = np.column_stack((self._K, k_hat))
        self._Q = np.column_stack((self._Q, q_new))

        r_new = np.zeros((m + 1, m + 1), dtype=np.float64)
        r_new[:m, :m] = self._R
        r_new[:m, m] = c
        r_new[m, m] = r_diag
        self._R = r_new
        return dual_vec, False

    def write(
        self,
        fact_id: str,
        key_vec: Sequence[float] | np.ndarray,
        value_vec: Sequence[float] | np.ndarray,
        *,
        decay_lambda: float | None = None,
        eta: float | None = None,
    ) -> HeadWriteResult:
        """Apply exact Delta-Rule associative write / overwrite to W."""
        fid = _validate_fact_id(fact_id)
        k_hat = _normalize_key(key_vec, self.key_dim)
        v = _ensure_finite_vector(value_vec, "value_vec", expected_dim=self.value_dim)

        lam = self.decay_lambda if decay_lambda is None else _validate_finite_float(decay_lambda, "decay_lambda")
        lr = self.learning_rate_eta if eta is None else _validate_finite_float(eta, "eta")
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"decay_lambda must be in (0, 1], got {lam}")
        if not (0.0 < lr <= 2.0):
            raise ValueError(f"eta must be in (0, 2], got {lr}")

        was_overwrite = self.has_fact(fid)
        decorrelation_fallback = False

        if self.key_decorrelation == DECORRELATION_NONE:
            if fid in self._slot_index:
                self._tombstone_ids.discard(fid)
                self._K[:, self._slot_index[fid]] = k_hat
            elif fid in self._overflow_keys:
                self._overflow_keys[fid] = k_hat.copy()
            elif len(self._slot_ids) < self.key_dim:
                self._slot_index[fid] = len(self._slot_ids)
                self._slot_ids.append(fid)
                self._K = (
                    k_hat[:, np.newaxis].copy()
                    if self._K.shape[1] == 0
                    else np.column_stack((self._K, k_hat))
                )
            else:
                self._overflow_keys[fid] = k_hat.copy()
            dual_vec = k_hat
        else:
            # QR / Gram-Schmidt key decorrelation mode
            existing_idx = self._slot_index.get(fid)
            if existing_idx is not None:
                prev_k = self._K[:, existing_idx]
                was_tomb = fid in self._tombstone_ids
                self._tombstone_ids.discard(fid)
                if float(np.linalg.norm(prev_k - k_hat)) > 1e-12:
                    # Key vector itself changed for same fact_id: erase old key if active, prune slot, re-insert
                    if not was_tomb:
                        self.erase_batch([fid])
                    self._prune_slots_physically({fid})
                    dual_vec, decorrelation_fallback = self._append_to_qr(fid, k_hat)
                else:
                    dual_vec = self._dual_for_existing_slot(existing_idx)
            elif fid in self._overflow_keys:
                self._overflow_keys[fid] = k_hat.copy()
                dual_vec = k_hat
                decorrelation_fallback = True
            else:
                dual_vec, decorrelation_fallback = self._append_to_qr(fid, k_hat)

        # Delta-Rule update: W <- lambda * W + eta * (v - (lambda * W) @ k_hat) @ dual_vec^T
        if lam < 1.0:
            self.W *= lam
            self._sigma_upper_bound *= lam

        pred_before = self.W @ k_hat
        err_vec = v - pred_before
        err_before = float(np.linalg.norm(err_vec))
        dual_norm = float(np.linalg.norm(dual_vec))
        delta_spectral = lr * err_before * dual_norm

        self.W += lr * np.outer(err_vec, dual_vec)

        stabilized, sigma_est, frob = self._apply_r3gan2_stabilizer(delta_spectral)

        pred_after = self.W @ k_hat
        err_after = float(np.linalg.norm(v - pred_after))

        self.total_writes += 1
        if was_overwrite:
            self.total_overwrites += 1

        return HeadWriteResult(
            head_id=self.head_id,
            fact_id=fid,
            was_overwrite=was_overwrite,
            decorrelation_used=self.key_decorrelation,
            decorrelation_fallback=decorrelation_fallback,
            prediction_error_before=err_before,
            prediction_error_after=err_after,
            spectral_norm=sigma_est,
            frobenius_norm=frob,
            rms_magnitude=frob / math.sqrt(float(self.key_dim * self.value_dim)),
            stabilized=stabilized,
            utilization=self.utilization,
        )

    def read(self, key_vec: Sequence[float] | np.ndarray) -> np.ndarray:
        """Associative neural readout v_hat = W @ k_hat."""
        k_hat = _normalize_key(key_vec, self.key_dim)
        return self.W @ k_hat

    def erase_batch(self, fact_ids: Sequence[str]) -> dict[str, float]:
        """Simultaneously erase a batch of keys from W without disturbing survivors.

        In QR/Gram-Schmidt mode:
          1. Computes all biorthogonal dual vectors against the joint basis BEFORE
             marking any slot erased, so mutually correlated erased keys ALL drop
             to ||W @ k||_2 ~ 0 simultaneously while every survivor stays exact.
          2. Pins erased keys as nullspace tombstones in the QR basis so future
             correlated writes in the same head maintain ||W @ k_erased||_2 ~ 0!
        """
        unique_ids: list[str] = []
        seen: set[str] = set()
        for raw_fid in fact_ids:
            fid = _validate_fact_id(raw_fid)
            if fid not in seen and self.has_fact(fid):
                seen.add(fid)
                unique_ids.append(fid)

        if not unique_ids:
            return {}

        basis_ids = [
            fid for fid in unique_ids
            if fid in self._slot_index and fid not in self._tombstone_ids
        ]
        overflow_ids = [fid for fid in unique_ids if fid in self._overflow_keys]
        residual_norms: dict[str, float] = {}

        if basis_ids:
            del_idxs = [self._slot_index[fid] for fid in basis_ids]
            k_del = self._K[:, del_idxs]  # (d_k, p)

            if self.key_decorrelation == DECORRELATION_NONE or self._is_orthonormal:
                k_tilde_del = k_del
            else:
                m = self._R.shape[0]
                e_mat = np.zeros((m, len(del_idxs)), dtype=np.float64)
                for col_i, slot_idx in enumerate(del_idxs):
                    e_mat[slot_idx, col_i] = 1.0
                z_mat = np.linalg.solve(self._R.T, e_mat)
                k_tilde_del = self._Q @ z_mat

            self.W -= (self.W @ k_del) @ k_tilde_del.T

            for col_i, fid in enumerate(basis_ids):
                residual_norms[fid] = float(np.linalg.norm(self.W @ k_del[:, col_i]))

            if self.key_decorrelation == DECORRELATION_NONE:
                self._prune_slots_physically(set(basis_ids))
            else:
                # Pin in QR nullspace so future correlated writes preserve W @ k_del == 0!
                self._tombstone_ids.update(basis_ids)

        for fid in overflow_ids:
            k_ov = self._overflow_keys.pop(fid)
            self.W -= np.outer(self.W @ k_ov, k_ov)
            residual_norms[fid] = float(np.linalg.norm(self.W @ k_ov))

        # Refresh conservative spectral upper bound after erasure
        self._sigma_upper_bound = self.frobenius_norm()
        self.total_erasures += len(unique_ids)
        return residual_norms

    def metrics(self) -> dict[str, Any]:
        exact_sigma = self.spectral_norm()
        frob = self.frobenius_norm()
        return {
            "head_id": self.head_id,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "active_count": self.active_count,
            "tombstone_count": self.tombstone_count,
            "basis_rank": self.basis_rank,
            "overflow_count": len(self._overflow_keys),
            "utilization": round(self.utilization, 6),
            "spectral_norm": round(exact_sigma, 8),
            "max_spectral_norm_bound": self.max_spectral_norm,
            "spectral_bound_satisfied": bool(exact_sigma <= self.max_spectral_norm + 1e-7),
            "frobenius_norm": round(frob, 8),
            "max_frobenius_norm_bound": round(self.effective_frobenius_cap, 8),
            "frobenius_bound_satisfied": bool(frob <= self.effective_frobenius_cap + 1e-7),
            "rms_magnitude": round(self.rms_magnitude(), 8),
            "is_orthonormal_basis": self._is_orthonormal,
            "total_writes": self.total_writes,
            "total_overwrites": self.total_overwrites,
            "total_erasures": self.total_erasures,
            "spectral_clips": self.spectral_clips,
            "frobenius_clips": self.frobenius_clips,
            "decorrelation_fallbacks": self.decorrelation_fallbacks,
        }


# ---------------------------------------------------------------------------
# DUNE Causal Dependency & Invalidation Graph
# ---------------------------------------------------------------------------


class DuneDependencyGraph:
    """Acyclic causal dependency DAG (`base_fact -> derived_hypotheses`)
    with topological transitive invalidation and SHA-256 hash-chained ledger.
    """

    def __init__(self) -> None:
        self.records: dict[str, FactRecord] = {}
        self.children: dict[str, set[str]] = defaultdict(set)
        self.parents: dict[str, set[str]] = defaultdict(set)
        self.invalidation_ledger: list[dict[str, Any]] = []
        self._ledger_head_hash: str = GENESIS_HASH
        self._step_counter: int = 0

    def next_step(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def _has_path(self, start: str, target: str) -> bool:
        if start == target:
            return True
        visited: set[str] = {start}
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            for nxt in self.children.get(cur, ()):
                if nxt == target:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def validate_dependencies(self, fact_id: str, depends_on: Sequence[str]) -> tuple[tuple[str, ...], dict[str, int]]:
        """Validate parent existence, active status, and acyclicity."""
        deduped: list[str] = []
        seen: set[str] = set()
        for raw_parent in depends_on:
            pid = _validate_fact_id(raw_parent)
            if pid == fact_id:
                raise ValueError(f"Self-dependency cycle rejected for fact '{fact_id}'.")
            if pid not in seen:
                seen.add(pid)
                deduped.append(pid)

        parent_versions: dict[str, int] = {}
        for pid in deduped:
            rec = self.records.get(pid)
            if rec is None:
                raise ValueError(
                    f"Cannot register derived hypothesis '{fact_id}': parent '{pid}' does not exist."
                )
            if rec.status != FACT_STATUS_ACTIVE:
                raise ValueError(
                    f"Cannot register derived hypothesis '{fact_id}': parent '{pid}' is {rec.status}, not ACTIVE."
                )
            if self._has_path(fact_id, pid):
                raise ValueError(
                    f"Causal cycle detected: adding '{pid} -> {fact_id}' would create a cycle."
                )
            parent_versions[pid] = rec.version

        return tuple(deduped), parent_versions

    def set_dependencies(self, fact_id: str, new_parents: Sequence[str]) -> None:
        # Remove old parent links
        for old_p in list(self.parents.get(fact_id, ())):
            self.children[old_p].discard(fact_id)
        self.parents[fact_id] = set()
        for pid in new_parents:
            self.parents[fact_id].add(pid)
            self.children[pid].add(fact_id)

    def collect_transitive_active_dependents(self, root_fact_id: str) -> list[str]:
        """Collect all ACTIVE direct and multi-hop derived dependents in deterministic BFS order."""
        result: list[str] = []
        visited: set[str] = {root_fact_id}
        queue: deque[str] = deque(sorted(self.children.get(root_fact_id, ())))
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            rec = self.records.get(cur)
            if rec is not None and rec.status == FACT_STATUS_ACTIVE:
                result.append(cur)
            for nxt in sorted(self.children.get(cur, ())):
                if nxt not in visited:
                    queue.append(nxt)
        return result

    def append_ledger_event(
        self,
        *,
        trigger_fact_id: str,
        trigger_version: int,
        reason: str,
        invalidated_ids: Sequence[str],
        residual_norms: Mapping[str, float],
    ) -> dict[str, Any]:
        body = {
            "seq": len(self.invalidation_ledger) + 1,
            "prev_hash": self._ledger_head_hash,
            "trigger_fact_id": trigger_fact_id,
            "trigger_version": int(trigger_version),
            "reason": str(reason),
            "invalidated_ids": list(invalidated_ids),
            "max_residual_norm": round(
                max(residual_norms.values(), default=0.0), 12
            ),
        }
        entry_hash = sha256_canonical(body)
        entry = dict(body)
        entry["entry_sha256"] = entry_hash
        self.invalidation_ledger.append(entry)
        self._ledger_head_hash = entry_hash
        return entry

    def verify_ledger_integrity(self) -> bool:
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(self.invalidation_ledger, start=1):
            if entry.get("seq") != idx:
                return False
            if entry.get("prev_hash") != expected_prev:
                return False
            claimed = entry.get("entry_sha256")
            if not isinstance(claimed, str):
                return False
            body = {k: v for k, v in entry.items() if k != "entry_sha256"}
            recomputed = sha256_canonical(body)
            if not hmac.compare_digest(claimed, recomputed):
                return False
            expected_prev = claimed
        return hmac.compare_digest(expected_prev, self._ledger_head_hash)

    def summary(self) -> dict[str, Any]:
        total = len(self.records)
        active = sum(1 for r in self.records.values() if r.status == FACT_STATUS_ACTIVE)
        invalidated = sum(1 for r in self.records.values() if r.status == FACT_STATUS_INVALIDATED)
        erased = sum(1 for r in self.records.values() if r.status == FACT_STATUS_ERASED)
        base_count = sum(1 for r in self.records.values() if r.kind == FACT_KIND_BASE)
        derived_count = sum(1 for r in self.records.values() if r.kind == FACT_KIND_DERIVED)
        edge_count = sum(len(ch) for ch in self.children.values())
        return {
            "total_records": total,
            "base_facts": base_count,
            "derived_hypotheses": derived_count,
            "active_count": active,
            "invalidated_count": invalidated,
            "erased_count": erased,
            "causal_edge_count": edge_count,
            "cascade_events": len(self.invalidation_ledger),
            "ledger_head_sha256": self._ledger_head_hash,
            "ledger_verified": self.verify_ledger_integrity(),
        }


# ---------------------------------------------------------------------------
# Multi-Head Fast-Weight External Neural Memory Engine
# ---------------------------------------------------------------------------


class FastWeightExternalMemory:
    """Multi-head sharded Fast-Weight External Neural Memory with DUNE invalidation.

    Maintains H independent associative matrices W_h in R^{d_v x d_k} external
    to any LLM (0.0% base weight mutation), supporting exact Delta-Rule
    associative writes/overwrites, QR/Gram-Schmidt key decorrelation, R3GAN2
    spectral/Frobenius stability bounds, and automatic DUNE cascading erasure
    of stale derived hypotheses when base facts mutate.
    """

    def __init__(
        self,
        *,
        num_heads: int = 8,
        key_dim: int = 64,
        value_dim: int = 64,
        decay_lambda: float = 1.0,
        learning_rate_eta: float = 1.0,
        key_decorrelation: str = DECORRELATION_QR,
        routing_mode: str = ROUTING_HASH,
        max_spectral_norm: float = 8.0,
        max_frobenius_norm: float = 32.0,
        max_rms_magnitude: float | None = None,
        min_residual_norm: float = 1e-4,
        erasure_norm_threshold: float = 1e-3,
        encoder: DeterministicHashEncoder | None = None,
    ) -> None:
        if num_heads <= 0:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if routing_mode not in VALID_ROUTING_MODES:
            raise ValueError(
                f"routing_mode must be one of {sorted(VALID_ROUTING_MODES)}, got {routing_mode!r}"
            )
        thresh = _validate_finite_float(erasure_norm_threshold, "erasure_norm_threshold")
        if thresh <= 0.0:
            raise ValueError("erasure_norm_threshold must be positive.")

        self.num_heads = int(num_heads)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.decay_lambda = float(decay_lambda)
        self.learning_rate_eta = float(learning_rate_eta)
        self.key_decorrelation = key_decorrelation
        self.routing_mode = routing_mode
        self.max_spectral_norm = float(max_spectral_norm)
        self.max_frobenius_norm = float(max_frobenius_norm)
        self.max_rms_magnitude = None if max_rms_magnitude is None else float(max_rms_magnitude)
        self.erasure_norm_threshold = thresh

        self.heads: list[FastWeightHead] = [
            FastWeightHead(
                head_id=h,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
                decay_lambda=self.decay_lambda,
                learning_rate_eta=self.learning_rate_eta,
                key_decorrelation=self.key_decorrelation,
                max_spectral_norm=self.max_spectral_norm,
                max_frobenius_norm=self.max_frobenius_norm,
                max_rms_magnitude=self.max_rms_magnitude,
                min_residual_norm=min_residual_norm,
            )
            for h in range(self.num_heads)
        ]

        self.dune = DuneDependencyGraph()
        self.encoder = encoder if encoder is not None else DeterministicHashEncoder()

        # Value prototype codebook: retains ALL seen value labels (including old/stale values)
        # so decoding v_hat = W_h @ k_hat genuinely proves W_h itself erased old values!
        self._value_codebook: dict[str, np.ndarray] = {}
        self._codebook_labels: list[str] = []
        self._codebook_matrix: np.ndarray = np.zeros((0, self.value_dim), dtype=np.float64)

        # Last known key vector per fact_id (even after invalidation, to verify W_h @ k ~ 0!)
        self._fact_keys: dict[str, np.ndarray] = {}
        self._fact_head: dict[str, int] = {}

    @property
    def total_orthogonal_capacity(self) -> int:
        return self.num_heads * self.key_dim

    def get_owner_sovereign_contract(self) -> dict[str, Any]:
        return dict(OWNER_SOVEREIGN_CONTRACT)

    def _register_value_prototype(self, label: str, vec: np.ndarray) -> None:
        if label in self._value_codebook:
            return
        norm = float(np.linalg.norm(vec))
        unit = vec / norm if norm > 1e-12 else vec.copy()
        self._value_codebook[label] = unit
        self._codebook_labels.append(label)
        if self._codebook_matrix.shape[0] == 0:
            self._codebook_matrix = unit[np.newaxis, :].copy()
        else:
            self._codebook_matrix = np.vstack((self._codebook_matrix, unit))

    def _decode_from_codebook(self, retrieved_vec: np.ndarray) -> tuple[str | None, float]:
        norm = float(np.linalg.norm(retrieved_vec))
        if norm < self.erasure_norm_threshold or self._codebook_matrix.shape[0] == 0:
            return None, 0.0
        unit = retrieved_vec / norm
        sims = self._codebook_matrix @ unit
        best_idx = int(np.argmax(sims))
        return self._codebook_labels[best_idx], float(sims[best_idx])

    def _select_head(self, fact_id: str, explicit_head: int | None = None) -> int:
        if explicit_head is not None:
            if not (0 <= explicit_head < self.num_heads):
                raise ValueError(
                    f"head_idx must be in [0, {self.num_heads - 1}], got {explicit_head}"
                )
            existing = self._fact_head.get(fact_id)
            if existing is not None and existing != explicit_head:
                raise ValueError(
                    f"fact_id '{fact_id}' is already routed to head {existing}; cannot move to head {explicit_head}."
                )
            return int(explicit_head)

        existing = self._fact_head.get(fact_id)
        if existing is not None:
            return existing

        if self.routing_mode == ROUTING_LEAST_LOADED:
            return min(range(self.num_heads), key=lambda h: (self.heads[h].active_count, h))

        # Deterministic SHA-256 hash routing with capacity-aware spill
        digest = hashlib.sha256(fact_id.encode("utf-8")).digest()
        primary = int.from_bytes(digest[:4], "big") % self.num_heads
        if self.heads[primary].active_count < self.key_dim:
            return primary
        # Spill to least-loaded head if primary reached exact orthogonal capacity
        return min(range(self.num_heads), key=lambda h: (self.heads[h].active_count, h))

    def _cascade_erase_dependents(
        self,
        trigger_fact_id: str,
        trigger_version: int,
        reason: str,
    ) -> tuple[tuple[str, ...], dict[str, float]]:
        dependents = self.dune.collect_transitive_active_dependents(trigger_fact_id)
        if not dependents:
            return (), {}

        by_head: dict[int, list[str]] = defaultdict(list)
        for dep_id in dependents:
            rec = self.dune.records[dep_id]
            by_head[rec.head_id].append(dep_id)

        all_residuals: dict[str, float] = {}
        step = self.dune.next_step()
        for hid, fids in sorted(by_head.items()):
            head_residuals = self.heads[hid].erase_batch(fids)
            all_residuals.update(head_residuals)

        for dep_id in dependents:
            rec = self.dune.records[dep_id]
            rec.status = FACT_STATUS_INVALIDATED
            rec.invalidated_by = trigger_fact_id
            rec.invalidated_at_version = trigger_version
            rec.invalidation_reason = reason
            rec.updated_step = step

        self.dune.append_ledger_event(
            trigger_fact_id=trigger_fact_id,
            trigger_version=trigger_version,
            reason=reason,
            invalidated_ids=dependents,
            residual_norms=all_residuals,
        )
        return tuple(dependents), all_residuals

    def write_fact(
        self,
        fact_id: str,
        key_vec: Sequence[float] | np.ndarray,
        value_vec: Sequence[float] | np.ndarray,
        *,
        depends_on: Sequence[str] | None = None,
        head_idx: int | None = None,
        decay_lambda: float | None = None,
        eta: float | None = None,
        key_text: str | None = None,
        value_label: str | None = None,
        force_invalidate: bool = False,
    ) -> WriteReceipt:
        """Write or overwrite a base or derived fact into the fast-weight bank.

        If overwriting an existing ACTIVE fact with a changed value (or
        `force_invalidate=True`), automatically runs DUNE cascading erasure of
        all transitively dependent derived hypotheses directly from W.
        """
        t0 = time.perf_counter()
        fid = _validate_fact_id(fact_id)
        k_hat = _normalize_key(key_vec, self.key_dim)
        v = _ensure_finite_vector(value_vec, "value_vec", expected_dim=self.value_dim)

        existing_rec = self.dune.records.get(fid)
        if depends_on is None and existing_rec is not None and existing_rec.depends_on:
            deps_list = list(existing_rec.depends_on)
        elif depends_on is not None:
            deps_list = list(depends_on)
        else:
            deps_list = []

        validated_deps: tuple[str, ...] = ()
        parent_versions: dict[str, int] = {}
        if deps_list:
            validated_deps, parent_versions = self.dune.validate_dependencies(fid, deps_list)

        hid = self._select_head(fid, explicit_head=head_idx)
        head = self.heads[hid]

        was_active_overwrite = existing_rec is not None and existing_rec.status == FACT_STATUS_ACTIVE
        prev_val = head.read(k_hat) if was_active_overwrite else None

        # Detect whether value actually mutated
        if was_active_overwrite and prev_val is not None:
            mutated = bool(force_invalidate) or not bool(
                np.allclose(prev_val, v, rtol=1e-7, atol=1e-9)
            )
            if value_label is not None and existing_rec is not None and existing_rec.value_label != value_label:
                mutated = True
        else:
            mutated = True

        # Execute exact Delta-Rule write / overwrite
        hw = head.write(
            fid,
            k_hat,
            v,
            decay_lambda=decay_lambda,
            eta=eta,
        )

        self._fact_keys[fid] = k_hat.copy()
        self._fact_head[fid] = hid
        if value_label is not None:
            self._register_value_prototype(value_label, v)

        step = self.dune.next_step()
        kind = FACT_KIND_DERIVED if validated_deps else FACT_KIND_BASE
        if existing_rec is None:
            new_version = 1
            rec = FactRecord(
                fact_id=fid,
                kind=kind,
                status=FACT_STATUS_ACTIVE,
                head_id=hid,
                version=new_version,
                depends_on=validated_deps,
                parent_versions=parent_versions,
                key_text=key_text,
                value_label=value_label,
                created_step=step,
                updated_step=step,
            )
            self.dune.records[fid] = rec
            if validated_deps:
                self.dune.set_dependencies(fid, validated_deps)
        else:
            new_version = existing_rec.version + (1 if mutated else 0)
            existing_rec.version = new_version
            existing_rec.status = FACT_STATUS_ACTIVE
            existing_rec.invalidated_by = None
            existing_rec.invalidated_at_version = None
            existing_rec.invalidation_reason = None
            existing_rec.updated_step = step
            if key_text is not None:
                existing_rec.key_text = key_text
            if value_label is not None:
                existing_rec.value_label = value_label
            if validated_deps:
                existing_rec.kind = FACT_KIND_DERIVED
                existing_rec.depends_on = validated_deps
                existing_rec.parent_versions = parent_versions
                self.dune.set_dependencies(fid, validated_deps)
            elif depends_on is not None:
                existing_rec.kind = FACT_KIND_BASE
                existing_rec.depends_on = ()
                existing_rec.parent_versions = {}
                self.dune.set_dependencies(fid, ())

        invalidated_ids: tuple[str, ...] = ()
        erased_norms: dict[str, float] = {}
        if was_active_overwrite and mutated:
            invalidated_ids, erased_norms = self._cascade_erase_dependents(
                trigger_fact_id=fid,
                trigger_version=new_version,
                reason="base_fact_mutated_via_delta_rule",
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return WriteReceipt(
            fact_id=fid,
            head_id=hid,
            version=new_version,
            was_overwrite=was_active_overwrite,
            mutated=mutated,
            prediction_error_before=hw.prediction_error_before,
            prediction_error_after=hw.prediction_error_after,
            invalidated_hypotheses=invalidated_ids,
            erased_residual_norms=erased_norms,
            head_spectral_norm=hw.spectral_norm,
            head_frobenius_norm=hw.frobenius_norm,
            stabilized=hw.stabilized,
            latency_ms=elapsed_ms,
        )

    def write_derived_hypothesis(
        self,
        fact_id: str,
        key_vec: Sequence[float] | np.ndarray,
        value_vec: Sequence[float] | np.ndarray,
        *,
        depends_on: Sequence[str],
        head_idx: int | None = None,
        decay_lambda: float | None = None,
        eta: float | None = None,
        key_text: str | None = None,
        value_label: str | None = None,
    ) -> WriteReceipt:
        """Register and store a derived hypothesis tied to causal parent facts."""
        if not depends_on:
            raise ValueError("write_derived_hypothesis requires non-empty depends_on.")
        return self.write_fact(
            fact_id,
            key_vec,
            value_vec,
            depends_on=depends_on,
            head_idx=head_idx,
            decay_lambda=decay_lambda,
            eta=eta,
            key_text=key_text,
            value_label=value_label,
        )

    def erase_fact(self, fact_id: str, *, cascade: bool = True) -> EraseReceipt:
        """Explicitly erase a fact (and optionally all derived dependents) from W."""
        t0 = time.perf_counter()
        fid = _validate_fact_id(fact_id)
        rec = self.dune.records.get(fid)
        if rec is None:
            raise KeyError(f"Unknown fact_id: {fid!r}")

        targets = [fid]
        dependents: list[str] = []
        if cascade:
            dependents = self.dune.collect_transitive_active_dependents(fid)
            targets.extend(dependents)

        by_head: dict[int, list[str]] = defaultdict(list)
        for tid in targets:
            trec = self.dune.records[tid]
            if trec.status == FACT_STATUS_ACTIVE:
                by_head[trec.head_id].append(tid)

        residuals: dict[str, float] = {}
        for hid, fids in sorted(by_head.items()):
            residuals.update(self.heads[hid].erase_batch(fids))

        step = self.dune.next_step()
        rec.status = FACT_STATUS_ERASED
        rec.updated_step = step

        for dep_id in dependents:
            drec = self.dune.records[dep_id]
            drec.status = FACT_STATUS_INVALIDATED
            drec.invalidated_by = fid
            drec.invalidated_at_version = rec.version
            drec.invalidation_reason = "parent_fact_erased"
            drec.updated_step = step

        if dependents:
            self.dune.append_ledger_event(
                trigger_fact_id=fid,
                trigger_version=rec.version,
                reason="parent_fact_erased",
                invalidated_ids=dependents,
                residual_norms={d: residuals.get(d, 0.0) for d in dependents},
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EraseReceipt(
            fact_id=fid,
            erased_fact_ids=tuple(targets),
            erased_residual_norms=residuals,
            latency_ms=elapsed_ms,
        )

    def read_vector(
        self,
        key_vec: Sequence[float] | np.ndarray,
        *,
        head_idx: int = 0,
    ) -> np.ndarray:
        """Direct neural readout W_h @ k_hat from a specific head."""
        if not (0 <= head_idx < self.num_heads):
            raise ValueError(f"head_idx must be in [0, {self.num_heads - 1}], got {head_idx}")
        return self.heads[head_idx].read(key_vec)

    def read_fact(
        self,
        fact_id: str,
        key_vec: Sequence[float] | np.ndarray | None = None,
    ) -> ReadResult:
        """Read a fact directly from its fast-weight matrix W_h and decode via codebook."""
        t0 = time.perf_counter()
        fid = _validate_fact_id(fact_id)
        rec = self.dune.records.get(fid)
        if rec is None:
            raise KeyError(f"Unknown fact_id: {fid!r}")

        k_query = (
            _normalize_key(key_vec, self.key_dim)
            if key_vec is not None
            else self._fact_keys[fid]
        )
        raw_vec = self.heads[rec.head_id].read(k_query)
        sig_norm = float(np.linalg.norm(raw_vec))

        if sig_norm < self.erasure_norm_threshold:
            decoded_val, decoded_cos = None, 0.0
        else:
            decoded_val, decoded_cos = self._decode_from_codebook(raw_vec)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ReadResult(
            fact_id=fid,
            head_id=rec.head_id,
            status=rec.status,
            is_active=(rec.status == FACT_STATUS_ACTIVE and sig_norm >= self.erasure_norm_threshold),
            vector=raw_vec,
            signal_norm=sig_norm,
            decoded_value=decoded_val,
            decoded_cosine=decoded_cos,
            invalidated_by=rec.invalidated_by,
            version=rec.version,
            latency_ms=elapsed_ms,
        )

    def write_text_fact(
        self,
        fact_id: str,
        key_text: str,
        value_text: str,
        *,
        depends_on: Sequence[str] | None = None,
        head_idx: int | None = None,
        decay_lambda: float | None = None,
        eta: float | None = None,
        force_invalidate: bool = False,
    ) -> WriteReceipt:
        """Encode key/value strings and write into fast-weight matrices W_h."""
        k_vec = self.encoder.encode_key(key_text, self.key_dim)
        v_vec = self.encoder.encode_value(value_text, self.value_dim)
        return self.write_fact(
            fact_id,
            k_vec,
            v_vec,
            depends_on=depends_on,
            head_idx=head_idx,
            decay_lambda=decay_lambda,
            eta=eta,
            key_text=key_text,
            value_label=value_text,
            force_invalidate=force_invalidate,
        )

    def read_text_fact(
        self,
        fact_id: str,
        key_text: str | None = None,
    ) -> ReadResult:
        """Read a text fact via pure neural readout W_h @ encode_key(key_text)."""
        k_vec = (
            self.encoder.encode_key(key_text, self.key_dim)
            if key_text is not None
            else None
        )
        return self.read_fact(fact_id, key_vec=k_vec)

    def head_metrics(self) -> list[dict[str, Any]]:
        return [h.metrics() for h in self.heads]

    def stability_summary(self) -> dict[str, Any]:
        h_metrics = self.head_metrics()
        max_spec = max((m["spectral_norm"] for m in h_metrics), default=0.0)
        max_frob = max((m["frobenius_norm"] for m in h_metrics), default=0.0)
        max_rms = max((m["rms_magnitude"] for m in h_metrics), default=0.0)
        total_spec_clips = sum(int(m["spectral_clips"]) for m in h_metrics)
        total_frob_clips = sum(int(m["frobenius_clips"]) for m in h_metrics)
        all_finite = all(bool(np.all(np.isfinite(h.W))) for h in self.heads)
        all_spec_ok = all(bool(m["spectral_bound_satisfied"]) for m in h_metrics)
        all_frob_ok = all(bool(m["frobenius_bound_satisfied"]) for m in h_metrics)
        return {
            "num_heads": self.num_heads,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "key_decorrelation": self.key_decorrelation,
            "max_spectral_norm": round(max_spec, 8),
            "max_spectral_norm_bound": self.max_spectral_norm,
            "spectral_bound_satisfied": all_spec_ok,
            "max_frobenius_norm": round(max_frob, 8),
            "max_frobenius_norm_bound": round(self.heads[0].effective_frobenius_cap, 8),
            "frobenius_bound_satisfied": all_frob_ok,
            "max_rms_magnitude": round(max_rms, 8),
            "total_spectral_clips": total_spec_clips,
            "total_frobenius_clips": total_frob_clips,
            "all_weights_finite": all_finite,
        }

    def capacity_summary(self) -> dict[str, Any]:
        active_total = sum(h.active_count for h in self.heads)
        cap = self.total_orthogonal_capacity
        return {
            "num_heads": self.num_heads,
            "key_dim_per_head": self.key_dim,
            "total_orthogonal_capacity": cap,
            "active_slots": active_total,
            "utilization": round(float(active_total) / float(cap), 6),
            "per_head_active": [h.active_count for h in self.heads],
        }


# ---------------------------------------------------------------------------
# Fair Baseline: Passive Append-Only Vector-DB Cosine RAG
# ---------------------------------------------------------------------------


class NaiveStaticCosineRAG:
    """Standard append-only vector-DB cosine similarity RAG baseline.

    Stores L2-normalized semantic embeddings in an append-only matrix. Has no
    Delta-Rule state overwrite and no DUNE causal dependency invalidation, so
    episodic fact mutations leave superseded records and stale derived
    hypotheses alive in the vector index.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 256,
        encoder: DeterministicHashEncoder | None = None,
    ) -> None:
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.encoder = encoder if encoder is not None else DeterministicHashEncoder()
        self._docs: list[dict[str, Any]] = []
        self._matrix: np.ndarray = np.zeros((0, self.embed_dim), dtype=np.float64)

    @property
    def document_count(self) -> int:
        return len(self._docs)

    def ingest(
        self,
        *,
        doc_id: str,
        fact_id: str,
        text: str,
        value_label: str,
        is_derived: bool = False,
        is_stale: bool = False,
    ) -> float:
        t0 = time.perf_counter()
        emb = self.encoder.encode_semantic_text(text, self.embed_dim)
        self._docs.append(
            {
                "doc_id": doc_id,
                "fact_id": fact_id,
                "text": text,
                "value_label": value_label,
                "is_derived": bool(is_derived),
                "is_stale": bool(is_stale),
            }
        )
        if self._matrix.shape[0] == 0:
            self._matrix = emb[np.newaxis, :].copy()
        else:
            self._matrix = np.vstack((self._matrix, emb))
        return (time.perf_counter() - t0) * 1000.0

    def query(self, query_text: str, *, top_k: int = 3) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        if self._matrix.shape[0] == 0:
            return [], (time.perf_counter() - t0) * 1000.0
        q_vec = self.encoder.encode_semantic_text(query_text, self.embed_dim)
        sims = self._matrix @ q_vec
        k = min(max(1, int(top_k)), len(self._docs))
        # Stable descending sort (ties keep earliest inserted doc, matching standard flat index scan)
        order = sorted(range(len(self._docs)), key=lambda i: (-round(float(sims[i]), 12), i))
        hits = []
        for idx in order[:k]:
            doc = dict(self._docs[idx])
            doc["cosine_similarity"] = round(float(sims[idx]), 8)
            hits.append(doc)
        return hits, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 40-Fact + 15-Mutation + 12-Derived-Hypothesis Episodic Benchmark Suite
# ---------------------------------------------------------------------------


def build_episodic_benchmark_suite() -> dict[str, Any]:
    """Build deterministic 40-base-fact + 15-mutation + 12-derived-hypothesis suite."""
    base_facts: list[dict[str, str]] = [
        # 1. Compute & GPU runtime (5)
        {"fact_id": "base_01", "entity": "workstation_node_a", "attr": "cuda_toolkit_version", "initial": "12.6", "query": "What is the current cuda_toolkit_version for workstation_node_a?"},
        {"fact_id": "base_02", "entity": "workstation_node_a", "attr": "nvidia_driver_branch", "initial": "550.90", "query": "What is the current nvidia_driver_branch for workstation_node_a?"},
        {"fact_id": "base_03", "entity": "workstation_node_a", "attr": "v100_vram_capacity", "initial": "32GB_HBM2", "query": "What is the current v100_vram_capacity for workstation_node_a?"},
        {"fact_id": "base_04", "entity": "workstation_node_a", "attr": "attention_kernel_backend", "initial": "sdpa_math", "query": "What is the current attention_kernel_backend for workstation_node_a?"},
        {"fact_id": "base_05", "entity": "workstation_node_a", "attr": "numa_binding_policy", "initial": "interleave_auto", "query": "What is the current numa_binding_policy for workstation_node_a?"},
        # 2. Model serving & quantization (5)
        {"fact_id": "base_06", "entity": "exocore_frontier_server", "attr": "listen_port", "initial": "18790", "query": "What is the current listen_port for exocore_frontier_server?"},
        {"fact_id": "base_07", "entity": "exocore_frontier_server", "attr": "quantization_format", "initial": "Q4_K_M", "query": "What is the current quantization_format for exocore_frontier_server?"},
        {"fact_id": "base_08", "entity": "exocore_frontier_server", "attr": "active_kv_window", "initial": "16384", "query": "What is the current active_kv_window for exocore_frontier_server?"},
        {"fact_id": "base_09", "entity": "qwen27b_local_server", "attr": "listen_port", "initial": "18792", "query": "What is the current listen_port for qwen27b_local_server?"},
        {"fact_id": "base_10", "entity": "inkling2_draft_server", "attr": "listen_port", "initial": "18793", "query": "What is the current listen_port for inkling2_draft_server?"},
        # 3. ExoCore signal bus (5)
        {"fact_id": "base_11", "entity": "exocore_signal_bus", "attr": "active_engine_count", "initial": "44_engines", "query": "What is the current active_engine_count for exocore_signal_bus?"},
        {"fact_id": "base_12", "entity": "exocore_signal_bus", "attr": "hidden_bus_dimension", "initial": "5120", "query": "What is the current hidden_bus_dimension for exocore_signal_bus?"},
        {"fact_id": "base_13", "entity": "exocore_signal_bus", "attr": "steering_alpha_scale", "initial": "0.15", "query": "What is the current steering_alpha_scale for exocore_signal_bus?"},
        {"fact_id": "base_14", "entity": "exocore_signal_bus", "attr": "triad_router_mode", "initial": "cascade_static", "query": "What is the current triad_router_mode for exocore_signal_bus?"},
        {"fact_id": "base_15", "entity": "exocore_signal_bus", "attr": "pcie_adapter_version", "initial": "pcie_v1", "query": "What is the current pcie_adapter_version for exocore_signal_bus?"},
        # 4. Self-write ES-LoRA & TTT (5)
        {"fact_id": "base_16", "entity": "selfwrite_es_lora", "attr": "adapter_rank", "initial": "rank_16", "query": "What is the current adapter_rank for selfwrite_es_lora?"},
        {"fact_id": "base_17", "entity": "selfwrite_es_lora", "attr": "perturbation_sigma", "initial": "0.002", "query": "What is the current perturbation_sigma for selfwrite_es_lora?"},
        {"fact_id": "base_18", "entity": "selfwrite_es_lora", "attr": "population_size", "initial": "32_members", "query": "What is the current population_size for selfwrite_es_lora?"},
        {"fact_id": "base_19", "entity": "ttt_discover_loop", "attr": "inner_step_budget", "initial": "8_steps", "query": "What is the current inner_step_budget for ttt_discover_loop?"},
        {"fact_id": "base_20", "entity": "ttt_discover_loop", "attr": "ephemeral_lr", "initial": "5e-4", "query": "What is the current ephemeral_lr for ttt_discover_loop?"},
        # 5. External memory & context graphs (5)
        {"fact_id": "base_21", "entity": "sgf_orbital_memory", "attr": "jl_projection_dim", "initial": "128", "query": "What is the current jl_projection_dim for sgf_orbital_memory?"},
        {"fact_id": "base_22", "entity": "sgf_orbital_memory", "attr": "max_active_chars", "initial": "24000", "query": "What is the current max_active_chars for sgf_orbital_memory?"},
        {"fact_id": "base_23", "entity": "fast_weight_bank", "attr": "head_shard_count", "initial": "4_heads", "query": "What is the current head_shard_count for fast_weight_bank?"},
        {"fact_id": "base_24", "entity": "fast_weight_bank", "attr": "decorrelation_solver", "initial": "none", "query": "What is the current decorrelation_solver for fast_weight_bank?"},
        {"fact_id": "base_25", "entity": "engram_context_graph", "attr": "traversal_max_hops", "initial": "2_hops", "query": "What is the current traversal_max_hops for engram_context_graph?"},
        # 6. Security & owner sovereignty (5)
        {"fact_id": "base_26", "entity": "deep_audit_scanner", "attr": "allowed_findings", "initial": "0_findings", "query": "What is the current allowed_findings for deep_audit_scanner?"},
        {"fact_id": "base_27", "entity": "receipt_sealer", "attr": "canonical_digest_algo", "initial": "sha256", "query": "What is the current canonical_digest_algo for receipt_sealer?"},
        {"fact_id": "base_28", "entity": "owner_sovereign_gate", "attr": "base_weight_mutation", "initial": "0.0_pct", "query": "What is the current base_weight_mutation for owner_sovereign_gate?"},
        {"fact_id": "base_29", "entity": "workspace_storage", "attr": "durable_volume_mount", "initial": "EXOCORE_DATA", "query": "What is the current durable_volume_mount for workspace_storage?"},
        {"fact_id": "base_30", "entity": "network_egress", "attr": "remote_telemetry_mode", "initial": "disabled_offline", "query": "What is the current remote_telemetry_mode for network_egress?"},
        # 7. Compiler & kernel tuning (5)
        {"fact_id": "base_31", "entity": "triton_gemm_kernel", "attr": "tile_block_m", "initial": "64", "query": "What is the current tile_block_m for triton_gemm_kernel?"},
        {"fact_id": "base_32", "entity": "triton_gemm_kernel", "attr": "warp_count", "initial": "4_warps", "query": "What is the current warp_count for triton_gemm_kernel?"},
        {"fact_id": "base_33", "entity": "cublas_backend", "attr": "tensor_math_mode", "initial": "fp16_pedantic", "query": "What is the current tensor_math_mode for cublas_backend?"},
        {"fact_id": "base_34", "entity": "cutlass_epilogue", "attr": "activation_fusion", "initial": "gelu_exact", "query": "What is the current activation_fusion for cutlass_epilogue?"},
        {"fact_id": "base_35", "entity": "nccl_transport", "attr": "collective_algorithm", "initial": "ring_default", "query": "What is the current collective_algorithm for nccl_transport?"},
        # 8. Verification & benchmark harness (5)
        {"fact_id": "base_36", "entity": "coding_terminal_bench", "attr": "task_suite_count", "initial": "24_tasks", "query": "What is the current task_suite_count for coding_terminal_bench?"},
        {"fact_id": "base_37", "entity": "benchmark_harness", "attr": "rng_determinism_seed", "initial": "20261219", "query": "What is the current rng_determinism_seed for benchmark_harness?"},
        {"fact_id": "base_38", "entity": "latency_slo_monitor", "attr": "read_write_budget_ms", "initial": "1.0ms", "query": "What is the current read_write_budget_ms for latency_slo_monitor?"},
        {"fact_id": "base_39", "entity": "mac_lab_runtime", "attr": "python_minor_version", "initial": "python_3.13", "query": "What is the current python_minor_version for mac_lab_runtime?"},
        {"fact_id": "base_40", "entity": "spec_verifier", "attr": "json_nan_policy", "initial": "allow_nan_false", "query": "What is the current json_nan_policy for spec_verifier?"},
    ]

    # 12 derived hypotheses:
    # - 8 depend (directly or 2-hop transitively) on base facts that WILL mutate
    # - 4 depend ONLY on unmutated base facts (must survive untouched!)
    derived_hypotheses: list[dict[str, Any]] = [
        # Mutating-parent 1-hop derived hypotheses (6)
        {
            "fact_id": "hyp_01",
            "entity": "wheel_compat_plan",
            "attr": "flash_wheel_tag",
            "depends_on": ["base_01"],
            "value": "cu126_wheel_required",
            "query": "What is the current flash_wheel_tag for wheel_compat_plan?",
            "should_invalidate": True,
        },
        {
            "fact_id": "hyp_02",
            "entity": "deepseek_client_route",
            "attr": "endpoint_url",
            "depends_on": ["base_06"],
            "value": "http_127_0_0_1_18790",
            "query": "What is the current endpoint_url for deepseek_client_route?",
            "should_invalidate": True,
        },
        {
            "fact_id": "hyp_03",
            "entity": "deepseek_memory_budget",
            "attr": "vram_footprint_est",
            "depends_on": ["base_07", "base_08"],
            "value": "q4_16k_budget_19gb",
            "query": "What is the current vram_footprint_est for deepseek_memory_budget?",
            "should_invalidate": True,
        },
        {
            "fact_id": "hyp_04",
            "entity": "exocore_checkpoint_loader",
            "attr": "expected_manifold_tensor",
            "depends_on": ["base_11", "base_12"],
            "value": "tensor_44x5120_v1",
            "query": "What is the current expected_manifold_tensor for exocore_checkpoint_loader?",
            "should_invalidate": True,
        },
        {
            "fact_id": "hyp_05",
            "entity": "lora_optimizer_schedule",
            "attr": "es_param_count",
            "depends_on": ["base_16", "base_18"],
            "value": "r16_pop32_schedule",
            "query": "What is the current es_param_count for lora_optimizer_schedule?",
            "should_invalidate": True,
        },
        {
            "fact_id": "hyp_06",
            "entity": "triton_autotune_cache",
            "attr": "gemm_kernel_signature",
            "depends_on": ["base_31", "base_32"],
            "value": "bm64_w4_kernel_sig",
            "query": "What is the current gemm_kernel_signature for triton_autotune_cache?",
            "should_invalidate": True,
        },
        # Mutating-parent 2-hop transitive derived hypotheses (2)
        {
            "fact_id": "hyp_07",
            "entity": "deploy_docker_image",
            "attr": "base_image_tag",
            "depends_on": ["hyp_01", "base_02"],
            "value": "cuda126_drv550_image",
            "query": "What is the current base_image_tag for deploy_docker_image?",
            "should_invalidate": True,
        },
        {
            "fact_id": "hyp_08",
            "entity": "orchestrator_health_spec",
            "attr": "exocore_probe_contract",
            "depends_on": ["hyp_02", "hyp_04"],
            "value": "port18790_44engine_probe",
            "query": "What is the current exocore_probe_contract for orchestrator_health_spec?",
            "should_invalidate": True,
        },
        # Unmutated-parent derived hypotheses (4) -> MUST remain ACTIVE & exact!
        {
            "fact_id": "hyp_09",
            "entity": "audit_compliance_proof",
            "attr": "security_gate_rule",
            "depends_on": ["base_26", "base_27"],
            "value": "zero_findings_sha256_gate",
            "query": "What is the current security_gate_rule for audit_compliance_proof?",
            "should_invalidate": False,
        },
        {
            "fact_id": "hyp_10",
            "entity": "sovereignty_attestation",
            "attr": "weight_freeze_policy",
            "depends_on": ["base_28", "base_30"],
            "value": "frozen_offline_owner_only",
            "query": "What is the current weight_freeze_policy for sovereignty_attestation?",
            "should_invalidate": False,
        },
        {
            "fact_id": "hyp_11",
            "entity": "orbital_projection_spec",
            "attr": "sgf_window_contract",
            "depends_on": ["base_21", "base_22"],
            "value": "jl128_active24k_contract",
            "query": "What is the current sgf_window_contract for orbital_projection_spec?",
            "should_invalidate": False,
        },
        {
            "fact_id": "hyp_12",
            "entity": "ci_reproducibility_spec",
            "attr": "runner_contract",
            "depends_on": ["base_37", "base_39", "base_40"],
            "value": "py313_seed20261219_finite",
            "query": "What is the current runner_contract for ci_reproducibility_spec?",
            "should_invalidate": False,
        },
    ]

    # Exactly 15 episodic mutations over the 40 base facts
    mutations: list[dict[str, str]] = [
        {"fact_id": "base_01", "new_value": "12.8"},
        {"fact_id": "base_04", "new_value": "flash_attn_v3"},
        {"fact_id": "base_06", "new_value": "18791"},
        {"fact_id": "base_07", "new_value": "BF16_MXFP4"},
        {"fact_id": "base_08", "new_value": "32768"},
        {"fact_id": "base_11", "new_value": "88_engines"},
        {"fact_id": "base_13", "new_value": "0.22"},
        {"fact_id": "base_14", "new_value": "exocore_adaptive"},
        {"fact_id": "base_15", "new_value": "pcie_v2_44lane"},
        {"fact_id": "base_16", "new_value": "rank_32"},
        {"fact_id": "base_19", "new_value": "16_steps"},
        {"fact_id": "base_23", "new_value": "8_heads"},
        {"fact_id": "base_24", "new_value": "qr_dgks_dual"},
        {"fact_id": "base_31", "new_value": "128"},
        {"fact_id": "base_35", "new_value": "tree_nvlink"},
    ]

    return {
        "base_facts": base_facts,
        "derived_hypotheses": derived_hypotheses,
        "mutations": mutations,
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return float(ordered[idx])


def seal_fast_weight_receipt(
    payload: Mapping[str, Any],
    *,
    receipt_kind: str = "head_to_head_demo",
    sealed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Seal a benchmark or audit payload into a tamper-evident canonical SHA-256 receipt."""
    payload_copy = json.loads(canonical_json(dict(payload)))
    payload_sha = sha256_canonical(payload_copy)
    envelope: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "receipt_kind": str(receipt_kind),
        "paper_references": list(PAPER_REFERENCES),
        "owner_sovereign_contract": dict(OWNER_SOVEREIGN_CONTRACT),
        "sealed_at_utc": sealed_at_utc or utc_now_iso(),
        "payload": payload_copy,
        "payload_sha256": payload_sha,
    }
    envelope["receipt_sha256"] = sha256_canonical(envelope)
    return envelope


def verify_fast_weight_receipt_detailed(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify canonical SHA-256 integrity, schema version, and finite JSON invariants."""
    errors: list[str] = []
    if isinstance(receipt_or_path, (str, Path)):
        path = Path(receipt_or_path)
        if not path.exists():
            return {"valid": False, "errors": [f"Receipt file not found: {path}"]}
        try:
            raw_text = path.read_text(encoding="utf-8")
            receipt = json.loads(
                raw_text,
                parse_constant=lambda bad: (_ for _ in ()).throw(
                    ValueError(f"Non-finite JSON constant rejected: {bad}")
                ),
            )
        except Exception as exc:
            return {"valid": False, "errors": [f"Failed to parse strict finite JSON: {exc}"]}
    else:
        receipt = dict(receipt_or_path)

    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt root must be a JSON object."]}

    # Ensure strictly finite serializable structure before hashing
    try:
        canonical_json(receipt)
    except (TypeError, ValueError) as exc:
        return {
            "valid": False,
            "errors": [f"Non-finite or unserializable value in receipt: {exc}"],
            "receipt_sha256": "",
            "payload_sha256": "",
        }

    if receipt.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version: {receipt.get('schema_version')!r} != {SCHEMA_VERSION!r}"
        )

    contract = receipt.get("owner_sovereign_contract")
    if not isinstance(contract, Mapping) or contract.get("base_weight_mutation") != 0.0:
        errors.append("Missing or violated owner_sovereign_contract (base_weight_mutation must be 0.0).")
    elif contract.get("owner_sovereign_mode") is not True:
        errors.append("owner_sovereign_mode must be True.")

    payload = receipt.get("payload")
    claimed_payload_sha = receipt.get("payload_sha256")
    claimed_receipt_sha = receipt.get("receipt_sha256")

    if not isinstance(payload, Mapping):
        errors.append("Receipt payload must be a JSON object.")
    elif not isinstance(claimed_payload_sha, str):
        errors.append("Missing payload_sha256.")
    else:
        computed_payload_sha = sha256_canonical(payload)
        if not hmac.compare_digest(claimed_payload_sha, computed_payload_sha):
            errors.append(
                f"payload_sha256 mismatch: claimed={claimed_payload_sha[:16]} computed={computed_payload_sha[:16]}"
            )

    if not isinstance(claimed_receipt_sha, str):
        errors.append("Missing receipt_sha256.")
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        computed_receipt_sha = sha256_canonical(unsigned)
        if not hmac.compare_digest(claimed_receipt_sha, computed_receipt_sha):
            errors.append(
                f"receipt_sha256 mismatch: claimed={claimed_receipt_sha[:16]} computed={computed_receipt_sha[:16]}"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_receipt_sha if isinstance(claimed_receipt_sha, str) else "",
        "payload_sha256": claimed_payload_sha if isinstance(claimed_payload_sha, str) else "",
    }


def verify_fast_weight_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> bool:
    """Boolean tamper-evident receipt verification helper."""
    return bool(verify_fast_weight_receipt_detailed(receipt_or_path)["valid"])


def run_demo_benchmark(
    *,
    out_path: str | Path | None = None,
    num_heads: int = 8,
    key_dim: int = 64,
    value_dim: int = 64,
    stability_stress_writes: int = 500,
) -> dict[str, Any]:
    """Run the 40-fact + 15-mutation + 12-derived-hypothesis head-to-head benchmark
    comparing FastWeightExternalMemory vs NaiveStaticCosineRAG, plus a 500-write
    spectral/Frobenius stability proof, and seal a canonical SHA-256 receipt.
    """
    suite = build_episodic_benchmark_suite()
    base_facts: list[dict[str, str]] = suite["base_facts"]
    derived_hypotheses: list[dict[str, Any]] = suite["derived_hypotheses"]
    mutations: list[dict[str, str]] = suite["mutations"]

    encoder = DeterministicHashEncoder(seed_namespace="fwem.bench.v1")
    fwem = FastWeightExternalMemory(
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        decay_lambda=1.0,
        learning_rate_eta=1.0,
        key_decorrelation=DECORRELATION_QR,
        routing_mode=ROUTING_HASH,
        max_spectral_norm=8.0,
        max_frobenius_norm=32.0,
        max_rms_magnitude=1.0,
        encoder=encoder,
    )
    rag = NaiveStaticCosineRAG(embed_dim=256, encoder=encoder)

    fw_write_latencies_ms: list[float] = []
    fw_read_latencies_ms: list[float] = []
    rag_write_latencies_ms: list[float] = []
    rag_read_latencies_ms: list[float] = []

    fact_lookup: dict[str, dict[str, str]] = {}
    ground_truth_base: dict[str, str] = {}

    # Phase 1: Ingest 40 initial base facts into both systems
    for fact in base_facts:
        fid = fact["fact_id"]
        fact_lookup[fid] = fact
        ground_truth_base[fid] = fact["initial"]
        key_text = f"{fact['entity']}.{fact['attr']}"

        wr = fwem.write_text_fact(fid, key_text, fact["initial"])
        fw_write_latencies_ms.append(wr.latency_ms)

        rag_doc_text = (
            f"Current record for {fact['entity']} {fact['attr']}: "
            f"the current {fact['attr']} for {fact['entity']} is {fact['initial']}."
        )
        rag_ms = rag.ingest(
            doc_id=f"{fid}_v1",
            fact_id=fid,
            text=rag_doc_text,
            value_label=fact["initial"],
            is_derived=False,
            is_stale=False,
        )
        rag_write_latencies_ms.append(rag_ms)

    # Phase 2: Register 12 derived hypotheses (including 2-hop transitive derivations)
    for hyp in derived_hypotheses:
        hid = hyp["fact_id"]
        key_text = f"{hyp['entity']}.{hyp['attr']}"
        wr = fwem.write_text_fact(
            hid,
            key_text,
            hyp["value"],
            depends_on=hyp["depends_on"],
        )
        fw_write_latencies_ms.append(wr.latency_ms)

        rag_doc_text = (
            f"Derived hypothesis for {hyp['entity']} {hyp['attr']}: "
            f"the current {hyp['attr']} for {hyp['entity']} is {hyp['value']}."
        )
        rag_ms = rag.ingest(
            doc_id=f"{hid}_v1",
            fact_id=hid,
            text=rag_doc_text,
            value_label=hyp["value"],
            is_derived=True,
            is_stale=False,
        )
        rag_write_latencies_ms.append(rag_ms)

    # Phase 3: Apply 15 episodic mutations
    mutated_ids: set[str] = set()
    dune_invalidated_union: set[str] = set()
    max_erased_residual_norm = 0.0
    max_overwrite_error = 0.0

    for m_idx, mut in enumerate(mutations, start=1):
        fid = mut["fact_id"]
        new_val = mut["new_value"]
        fact = fact_lookup[fid]
        key_text = f"{fact['entity']}.{fact['attr']}"
        mutated_ids.add(fid)
        ground_truth_base[fid] = new_val

        # Fast-Weight Delta-Rule exact overwrite + DUNE cascade erasure
        wr = fwem.write_text_fact(fid, key_text, new_val)
        fw_write_latencies_ms.append(wr.latency_ms)
        max_overwrite_error = max(max_overwrite_error, wr.prediction_error_after)
        dune_invalidated_union.update(wr.invalidated_hypotheses)
        for res_norm in wr.erased_residual_norms.values():
            max_erased_residual_norm = max(max_erased_residual_norm, res_norm)

        # Naive passive RAG: appends episodic mutation log without deleting old record
        rag_update_text = (
            f"Episodic delta log #{m_idx}: {fact['entity']} {fact['attr']} "
            f"revised to {new_val}."
        )
        rag_ms = rag.ingest(
            doc_id=f"{fid}_v2",
            fact_id=fid,
            text=rag_update_text,
            value_label=new_val,
            is_derived=False,
            is_stale=False,
        )
        rag_write_latencies_ms.append(rag_ms)

    # Phase 4: Evaluate ALL 40 base facts post-mutation
    fw_base_correct = 0
    fw_mutated_correct = 0
    fw_unmutated_correct = 0

    rag_base_correct = 0
    rag_mutated_correct = 0
    rag_unmutated_correct = 0
    rag_top3_stale_contaminated = 0

    for fact in base_facts:
        fid = fact["fact_id"]
        expected = ground_truth_base[fid]
        is_mutated = fid in mutated_ids
        key_text = f"{fact['entity']}.{fact['attr']}"

        rr = fwem.read_text_fact(fid, key_text=key_text)
        fw_read_latencies_ms.append(rr.latency_ms)
        fw_ok = bool(rr.is_active and rr.decoded_value == expected)
        if fw_ok:
            fw_base_correct += 1
            if is_mutated:
                fw_mutated_correct += 1
            else:
                fw_unmutated_correct += 1

        hits, rag_q_ms = rag.query(fact["query"], top_k=3)
        rag_read_latencies_ms.append(rag_q_ms)
        top1_ok = bool(hits and hits[0]["fact_id"] == fid and hits[0]["value_label"] == expected)
        if top1_ok:
            rag_base_correct += 1
            if is_mutated:
                rag_mutated_correct += 1
            else:
                rag_unmutated_correct += 1
        if is_mutated:
            stale_present = any(
                h["fact_id"] == fid and h["value_label"] == fact["initial"]
                for h in hits
            )
            if stale_present:
                rag_top3_stale_contaminated += 1

    # Phase 5: Evaluate ALL 12 derived hypotheses post-mutation
    expected_invalidated = [h for h in derived_hypotheses if h["should_invalidate"]]
    expected_valid = [h for h in derived_hypotheses if not h["should_invalidate"]]

    fw_stale_erased_cleanly = 0
    fw_stale_leaks = 0
    fw_valid_hyp_correct = 0
    rag_stale_leaks = 0
    rag_valid_hyp_correct = 0

    for hyp in derived_hypotheses:
        hid = hyp["fact_id"]
        key_text = f"{hyp['entity']}.{hyp['attr']}"
        rr = fwem.read_text_fact(hid, key_text=key_text)
        fw_read_latencies_ms.append(rr.latency_ms)

        hits, rag_q_ms = rag.query(hyp["query"], top_k=3)
        rag_read_latencies_ms.append(rag_q_ms)
        rag_returned_hyp = bool(
            hits and hits[0]["fact_id"] == hid and hits[0]["value_label"] == hyp["value"]
        )

        if hyp["should_invalidate"]:
            if (
                rr.status == FACT_STATUS_INVALIDATED
                and not rr.is_active
                and rr.decoded_value is None
                and rr.signal_norm < 1e-6
            ):
                fw_stale_erased_cleanly += 1
            else:
                fw_stale_leaks += 1
            if rag_returned_hyp:
                rag_stale_leaks += 1
        else:
            if rr.is_active and rr.decoded_value == hyp["value"]:
                fw_valid_hyp_correct += 1
            if rag_returned_hyp:
                rag_valid_hyp_correct += 1

    # Phase 6: 500-Write Spectral / Frobenius Stability Stress Proof (isolated bank)
    stress_bank = FastWeightExternalMemory(
        num_heads=4,
        key_dim=64,
        value_dim=64,
        decay_lambda=0.995,
        learning_rate_eta=1.0,
        key_decorrelation=DECORRELATION_QR,
        routing_mode=ROUTING_HASH,
        max_spectral_norm=8.0,
        max_frobenius_norm=32.0,
        max_rms_magnitude=1.0,
    )
    rng = np.random.default_rng(20261219)
    stress_peak_spectral = 0.0
    stress_peak_frobenius = 0.0
    for step in range(int(stability_stress_writes)):
        k = rng.standard_normal(64)
        v = rng.standard_normal(64) * 2.5  # high-energy adversarial payload
        wr = stress_bank.write_fact(f"stress_key_{step % 180}", k, v)
        stress_peak_spectral = max(stress_peak_spectral, wr.head_spectral_norm)
        stress_peak_frobenius = max(stress_peak_frobenius, wr.head_frobenius_norm)
    stress_stability = stress_bank.stability_summary()

    # Aggregate recall & latency metrics
    n_base = len(base_facts)
    n_mut = len(mutated_ids)
    n_unmut = n_base - n_mut
    n_exp_inv = len(expected_invalidated)
    n_exp_val = len(expected_valid)
    n_total_probes = n_base + len(derived_hypotheses)

    fw_base_recall = fw_base_correct / n_base
    fw_mut_recall = fw_mutated_correct / n_mut
    fw_unmut_recall = fw_unmutated_correct / n_unmut

    rag_base_recall = rag_base_correct / n_base
    rag_mut_recall = rag_mutated_correct / n_mut
    rag_unmut_recall = rag_unmutated_correct / n_unmut

    fw_combined_correct = fw_base_correct + fw_stale_erased_cleanly + fw_valid_hyp_correct
    rag_combined_correct = rag_base_correct + (n_exp_inv - rag_stale_leaks) + rag_valid_hyp_correct

    fw_combined_accuracy = fw_combined_correct / n_total_probes
    rag_combined_accuracy = rag_combined_correct / n_total_probes

    fw_mean_write_ms = float(sum(fw_write_latencies_ms) / max(1, len(fw_write_latencies_ms)))
    fw_p95_write_ms = _percentile(fw_write_latencies_ms, 95.0)
    fw_mean_read_ms = float(sum(fw_read_latencies_ms) / max(1, len(fw_read_latencies_ms)))
    fw_p95_read_ms = _percentile(fw_read_latencies_ms, 95.0)

    rag_mean_write_ms = float(sum(rag_write_latencies_ms) / max(1, len(rag_write_latencies_ms)))
    rag_mean_read_ms = float(sum(rag_read_latencies_ms) / max(1, len(rag_read_latencies_ms)))

    fw_stability = fwem.stability_summary()

    payload: dict[str, Any] = {
        "benchmark_name": "episodic_40fact_15mutation_12derived_head_to_head",
        "suite_counts": {
            "total_base_facts": n_base,
            "mutated_base_facts": n_mut,
            "unmutated_base_facts": n_unmut,
            "total_derived_hypotheses": len(derived_hypotheses),
            "expected_invalidated_hypotheses": n_exp_inv,
            "expected_valid_hypotheses": n_exp_val,
            "total_evaluation_probes": n_total_probes,
        },
        "fast_weight_external_memory": {
            "base_fact_recall": round(fw_base_recall, 6),
            "base_fact_correct": fw_base_correct,
            "mutated_fact_recall": round(fw_mut_recall, 6),
            "mutated_fact_correct": fw_mutated_correct,
            "unmutated_fact_recall": round(fw_unmut_recall, 6),
            "unmutated_fact_correct": fw_unmutated_correct,
            "stale_hypothesis_erasure_rate": round(fw_stale_erased_cleanly / max(1, n_exp_inv), 6),
            "stale_hypothesis_erased_count": fw_stale_erased_cleanly,
            "stale_hypothesis_leak_count": fw_stale_leaks,
            "valid_hypothesis_recall": round(fw_valid_hyp_correct / max(1, n_exp_val), 6),
            "valid_hypothesis_correct": fw_valid_hyp_correct,
            "combined_episodic_accuracy": round(fw_combined_accuracy, 6),
            "max_overwrite_l2_error": round(max_overwrite_error, 12),
            "max_erased_residual_norm": round(max_erased_residual_norm, 12),
            "mean_write_ms": round(fw_mean_write_ms, 6),
            "p95_write_ms": round(fw_p95_write_ms, 6),
            "mean_read_ms": round(fw_mean_read_ms, 6),
            "p95_read_ms": round(fw_p95_read_ms, 6),
            "sub_millisecond_write_verified": bool(fw_mean_write_ms < 1.0 and fw_p95_write_ms < 1.0),
            "sub_millisecond_read_verified": bool(fw_mean_read_ms < 1.0 and fw_p95_read_ms < 1.0),
            "capacity": fwem.capacity_summary(),
            "stability": fw_stability,
            "dune": fwem.dune.summary(),
        },
        "naive_static_cosine_rag": {
            "document_count": rag.document_count,
            "base_fact_recall": round(rag_base_recall, 6),
            "base_fact_correct": rag_base_correct,
            "mutated_fact_recall": round(rag_mut_recall, 6),
            "mutated_fact_correct": rag_mutated_correct,
            "unmutated_fact_recall": round(rag_unmut_recall, 6),
            "unmutated_fact_correct": rag_unmutated_correct,
            "top3_stale_contamination_rate": round(rag_top3_stale_contaminated / max(1, n_mut), 6),
            "top3_stale_contaminated_count": rag_top3_stale_contaminated,
            "stale_hypothesis_leak_rate": round(rag_stale_leaks / max(1, n_exp_inv), 6),
            "stale_hypothesis_leak_count": rag_stale_leaks,
            "valid_hypothesis_recall": round(rag_valid_hyp_correct / max(1, n_exp_val), 6),
            "combined_episodic_accuracy": round(rag_combined_accuracy, 6),
            "mean_write_ms": round(rag_mean_write_ms, 6),
            "mean_read_ms": round(rag_mean_read_ms, 6),
        },
        "comparison": {
            "base_recall_delta_pp": round((fw_base_recall - rag_base_recall) * 100.0, 4),
            "mutated_recall_delta_pp": round((fw_mut_recall - rag_mut_recall) * 100.0, 4),
            "combined_episodic_delta_pp": round(
                (fw_combined_accuracy - rag_combined_accuracy) * 100.0, 4
            ),
            "stale_hypothesis_leaks_eliminated": rag_stale_leaks - fw_stale_leaks,
            "fast_weight_strictly_superior": bool(
                fw_base_recall > rag_base_recall
                and fw_mut_recall > rag_mut_recall
                and fw_stale_leaks == 0
                and rag_stale_leaks > 0
            ),
        },
        "stability_stress_500_writes": {
            "write_count": int(stability_stress_writes),
            "peak_observed_spectral_norm": round(stress_peak_spectral, 8),
            "final_max_spectral_norm": stress_stability["max_spectral_norm"],
            "spectral_norm_bound": stress_stability["max_spectral_norm_bound"],
            "spectral_bound_satisfied": stress_stability["spectral_bound_satisfied"],
            "peak_observed_frobenius_norm": round(stress_peak_frobenius, 8),
            "final_max_frobenius_norm": stress_stability["max_frobenius_norm"],
            "frobenius_norm_bound": stress_stability["max_frobenius_norm_bound"],
            "frobenius_bound_satisfied": stress_stability["frobenius_bound_satisfied"],
            "total_spectral_clips": stress_stability["total_spectral_clips"],
            "total_frobenius_clips": stress_stability["total_frobenius_clips"],
            "all_weights_finite": stress_stability["all_weights_finite"],
        },
    }

    receipt = seal_fast_weight_receipt(payload, receipt_kind="head_to_head_demo")

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MIT Fast-Weight External Neural Memory Engine (Delta-Rule + DUNE + R3GAN2)."
    )
    sub = parser.add_subparsers(dest="command")

    p_demo = sub.add_parser(
        "demo",
        help="Run the 40-fact + 15-mutation head-to-head benchmark vs static cosine RAG and seal receipt.",
    )
    p_demo.add_argument(
        "--out",
        default="",
        help="Output JSON path for the sealed canonical SHA-256 receipt.",
    )
    p_demo.add_argument("--heads", type=int, default=8, help="Number of fast-weight heads (default: 8).")
    p_demo.add_argument("--key-dim", type=int, default=64, help="Per-head key dimension d_k (default: 64).")
    p_demo.add_argument("--value-dim", type=int, default=64, help="Per-head value dimension d_v (default: 64).")

    p_verify = sub.add_parser(
        "verify-receipt",
        help="Verify canonical SHA-256 signature and invariants of a sealed receipt.",
    )
    p_verify.add_argument("--receipt", required=True, help="Path to receipt JSON file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd = args.command or "demo"

    if cmd == "verify-receipt":
        result = verify_fast_weight_receipt_detailed(args.receipt)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0 if result["valid"] else 1

    out_path = getattr(args, "out", "")
    heads = getattr(args, "heads", 8)
    key_dim = getattr(args, "key_dim", 64)
    value_dim = getattr(args, "value_dim", 64)

    receipt = run_demo_benchmark(
        out_path=out_path if out_path else None,
        num_heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
    )
    p = receipt["payload"]
    summary = {
        "schema_version": receipt["schema_version"],
        "receipt_sha256": receipt["receipt_sha256"],
        "payload_sha256": receipt["payload_sha256"],
        "out_path": out_path or None,
        "fast_weight_base_recall": p["fast_weight_external_memory"]["base_fact_recall"],
        "naive_rag_base_recall": p["naive_static_cosine_rag"]["base_fact_recall"],
        "base_recall_delta_pp": p["comparison"]["base_recall_delta_pp"],
        "fast_weight_mutated_recall": p["fast_weight_external_memory"]["mutated_fact_recall"],
        "naive_rag_mutated_recall": p["naive_static_cosine_rag"]["mutated_fact_recall"],
        "mutated_recall_delta_pp": p["comparison"]["mutated_recall_delta_pp"],
        "combined_episodic_delta_pp": p["comparison"]["combined_episodic_delta_pp"],
        "fast_weight_mean_write_ms": p["fast_weight_external_memory"]["mean_write_ms"],
        "fast_weight_mean_read_ms": p["fast_weight_external_memory"]["mean_read_ms"],
        "fast_weight_max_spectral_norm": p["fast_weight_external_memory"]["stability"]["max_spectral_norm"],
        "stress_500_max_spectral_norm": p["stability_stress_500_writes"]["final_max_spectral_norm"],
        "owner_base_weight_mutation": receipt["owner_sovereign_contract"]["base_weight_mutation"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0

# ---------------------------------------------------------------------------
# Unified ExoCore Deterministic Dispatch Interface
# ---------------------------------------------------------------------------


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


def _exocore_json_sanitize(obj: Any) -> Any:
    import math as _math
    from pathlib import Path as _Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not _math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in dispatch result: {obj!r}")
        return obj
    if isinstance(obj, _Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _exocore_json_sanitize(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _exocore_json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _exocore_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_exocore_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_exocore_json_sanitize(v) for v in obj), key=str)
    return str(obj)

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_fast_weight_external_memory",
        "description": "Orthogonalized fast-weight external neural memory bank with Gram-Schmidt/QR decorrelation, O(1) write/erase, and DUNE derived-fact causal invalidation.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_demo_benchmark", "benchmark_suite"],
                    "default": "run_demo_benchmark",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for Fast-Weight External Neural Memory."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_demo_benchmark")
        if act == "run_demo_benchmark":
            res = run_demo_benchmark(
                out_path=None,
                num_heads=int(p.get("num_heads", 8)),
                key_dim=int(p.get("key_dim", 64)),
                value_dim=int(p.get("value_dim", 64)),
                stability_stress_writes=int(p.get("stability_stress_writes", 200)),
            )
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "fast_weight_external_memory",
                "action": act,
                "result": res,
            })
        if act == "benchmark_suite":
            suite = build_episodic_benchmark_suite()
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "fast_weight_external_memory",
                "action": act,
                "base_facts_count": len(suite["base_facts"]),
                "derived_hypotheses_count": len(suite["derived_hypotheses"]),
                "mutations_count": len(suite["mutations"]),
            })
        return {"ok": False, "engine": "fast_weight_external_memory", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "fast_weight_external_memory", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
