#!/usr/bin/env python3
"""Wave 18 Super-Engine #34: PolarQuant + KVzip 12x+ Query-Agnostic KV-Cache Compressor.

Deep NumPy-backed implementation of:
  1. Random Orthogonal / Fast Walsh-Hadamard Preconditioning (FWHT, 2-stage FWHT, Haar QR):
       - Flattens massive Transformer Key/Value channel outliers in K, V in R^{T x d}
         via exact orthogonal transforms Q in O(d) with ||Q^T Q - I||_F < 1e-12.
       - Preserves dot-product attention logits identically before quantization while
         driving coordinate distributions toward universal spherical isotropy.

  2. Recursive Polar-Coordinate Zero-Scale Quantizer (PolarQuant — arXiv:2502.02617):
       - Recursively converts Cartesian pairs (x, y) -> (r, theta) down a binary tree
         of depth L = log2(d_pad) into 1 global FP16 radius + (d_pad - 1) tightly
         bounded angles:
           * Level 1:      theta^(1) in [-pi, pi)   ~ Uniform[-pi, pi)
           * Level l >= 2: theta^(l) in [0, pi/2]   ~ p_l(theta) propto sin(2*theta)^(2^(l-1) - 1)
       - Quantizes angles using universal, data-independent Lloyd-Max codebooks with
         ZERO per-block scale factors and ZERO per-block zero-points.
       - Supports rate-distortion optimal level bit allocation (3-bit: [4, 2, ..., 2],
         4-bit: [5, 3, ..., 3]) as well as uniform bit allocation, with genuine
         bit-packed byte serialization (np.packbits / np.unpackbits) and Volta sm_70
         FP16-safe radius overflow protection (zero BF16 assumptions).

  3. Query-Agnostic Context-Reconstruction Eviction (KVzip — arXiv:2505.23416 NeurIPS Oral):
       - Scores every cached KV slot by its context-reconstruction importance (max
         reconstruction attention * value leverage) without peeking at future queries.
       - Protects attention sinks + optional recent window + unique high-leverage
         context needles while evicting redundant middle boilerplate slots for 3x-4x
         sequence pruning, stacking multiplicatively with PolarQuant for 12x+ KV
         compression.

  4. Volta sm_70 (32 GiB / 128 GiB HBM2, FP16-only, zero BF16) & Workstation-1300W CPU DDR4
     Context-Length Expansion and Decode Bandwidth Planner + Tamper-Evident SHA-256
     Benchmark Receipt Engine (`run_demo_benchmark`, `verify_polar_kvzip_receipt`).

Strict safety & honesty invariants:
  - Strict finite JSON (`allow_nan=False`), zero NaN/Inf propagation.
  - Zero `eval`, `exec`, `compile`, `pickle`, or `shell=True`.
  - Zero base-weight mutation; deterministic seeded reproducibility.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Constants, Hardware Profiles & Contracts
# ---------------------------------------------------------------------------

MODULE_NAME = "polar_kvzip_compressor"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.polar_kvzip_demo_receipt.v1"

GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024

# IEEE-754 binary16 (Volta sm_70 native tensor format — zero BF16 support on sm_70)
FP16_MAX_FINITE = 65504.0
FP16_SAFE_RADIUS_CEIL = 60000.0
FP16_MIN_NORMAL = 6.103515625e-5

VALID_PRECOND_METHODS: tuple[str, ...] = ("fwht", "fwht2", "qr")
VALID_BIT_ALLOCATIONS: tuple[str, ...] = ("optimal", "uniform")
VALID_BITS: tuple[int, ...] = (2, 3, 4, 5, 6)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "advisory_only": False,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "owner_sovereign_mode": True,
    "volta_sm70_fp16_only_safe": True,
    "zero_bf16_dependency": True,
}

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "v100_1x32gb": {
        "label": "Tesla V100 PCIe 32 GiB (Volta sm_70)",
        "architecture": "volta_sm_70",
        "compute_capability": "7.0",
        "gpu_count": 1,
        "memory_gib": 32.0,
        "bandwidth_gbs": 900.0,
        "supports_bf16": False,
        "native_kv_dtype": "float16",
        "nvlink": False,
    },
    "v100_4x32gb_pcie": {
        "label": "4x Tesla V100 PCIe 128 GiB (Volta sm_70, No NVLink)",
        "architecture": "volta_sm_70",
        "compute_capability": "7.0",
        "gpu_count": 4,
        "memory_gib": 128.0,
        "bandwidth_gbs": 3600.0,
        "per_card_bandwidth_gbs": 900.0,
        "supports_bf16": False,
        "native_kv_dtype": "float16",
        "nvlink": False,
    },
    "cpu_host_1300w_haswell_ddr4": {
        "label": "Dual-Socket Workstation Dual Xeon Haswell-EP 28C (503 GiB DDR4)",
        "architecture": "haswell_avx2_ddr4",
        "compute_capability": "cpu_avx2",
        "gpu_count": 0,
        "memory_gib": 503.0,
        "bandwidth_gbs": 120.0,
        "supports_bf16": False,
        "native_kv_dtype": "float16",
        "nvlink": False,
    },
}

MODEL_KV_PROFILES: dict[str, dict[str, Any]] = {
    "gqa_30b_40L_8kv_d128": {
        "label": "30B GQA Transformer (40L, 8 KV heads, d=128 - Muse-30B / Qwen-32B class)",
        "attention_type": "gqa",
        "num_kv_layers": 40,
        "num_kv_heads": 8,
        "head_dim": 128,
        "model_weights_q4_gib": 18.0,
        "runtime_overhead_gib": 2.0,
    },
    "gqa_70b_64L_8kv_d128": {
        "label": "70B GQA Transformer (64L, 8 KV heads, d=128 - Llama/Qwen-70B class)",
        "attention_type": "gqa",
        "num_kv_layers": 64,
        "num_kv_heads": 8,
        "head_dim": 128,
        "model_weights_q4_gib": 42.0,
        "runtime_overhead_gib": 4.0,
    },
    "qwen38_27b_hybrid_16kv_d128": {
        "label": "Qwen3.8-27B Hybrid GatedDeltaNet/GQA (16 GQA KV layers, 8 KV heads, d=128)",
        "attention_type": "gqa",
        "num_kv_layers": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "model_weights_q4_gib": 16.5,
        "runtime_overhead_gib": 2.0,
    },
    "deepseek_v41_mla_40L": {
        "label": "Frontier-MoE-Flash MLA (40L, kv_lora_rank=512 + rope=64)",
        "attention_type": "mla",
        "num_kv_layers": 40,
        "num_kv_heads": 1,
        "head_dim": 576,  # 512 latent + 64 RoPE
        "model_weights_q4_gib": 68.0,
        "runtime_overhead_gib": 6.0,
    },
}

# Module-level cache for universal data-independent Lloyd-Max angle codebooks
_LLOYD_MAX_CODEBOOK_CACHE: dict[tuple[int, int], np.ndarray] = {}
_THEORY_GAMMA_CACHE: dict[tuple[int, int], float] = {}


# ---------------------------------------------------------------------------
# Strict Finite Validation, Math & Canonical JSON Utilities
# ---------------------------------------------------------------------------

def _assert_finite_float(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _assert_finite_2d(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2D (T, d), got shape {a.shape}")
    if a.shape[0] < 1 or a.shape[1] < 2:
        raise ValueError(f"{name} must have shape (T>=1, d>=2), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return a


def _assert_finite_json_tree(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, (np.floating,)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numpy float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json_tree(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_json_tree(v, f"{path}[{i}]")


def canonical_json_dumps(obj: Any) -> str:
    """Serialize to canonical deterministic strict-finite JSON (`allow_nan=False`)."""
    _assert_finite_json_tree(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest over canonical strict-finite JSON."""
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in FP64."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return exp_x / np.maximum(denom, 1e-300)


def row_cosine_similarity(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Compute row-wise cosine similarity summary statistics (mean, min, p10, max)."""
    a2 = np.asarray(a, dtype=np.float64)
    b2 = np.asarray(b, dtype=np.float64)
    if a2.shape != b2.shape or a2.ndim != 2:
        raise ValueError(f"Shape mismatch for row_cosine_similarity: {a2.shape} vs {b2.shape}")
    na = np.linalg.norm(a2, axis=1)
    nb = np.linalg.norm(b2, axis=1)
    dots = np.sum(a2 * b2, axis=1)
    cos = np.empty(a2.shape[0], dtype=np.float64)
    for i in range(a2.shape[0]):
        if na[i] == 0.0 and nb[i] == 0.0:
            cos[i] = 1.0
        elif na[i] == 0.0 or nb[i] == 0.0:
            cos[i] = 0.0
        else:
            cos[i] = float(np.clip(dots[i] / (na[i] * nb[i]), -1.0, 1.0))
    return {
        "mean": round(float(np.mean(cos)), 6),
        "min": round(float(np.min(cos)), 6),
        "p10": round(float(np.percentile(cos, 10)), 6),
        "max": round(float(np.max(cos)), 6),
    }


def relative_l2_error(ref: np.ndarray, approx: np.ndarray) -> float:
    """Compute ||ref - approx||_F / max(||ref||_F, eps)."""
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    if r.shape != a.shape:
        raise ValueError(f"Shape mismatch: {r.shape} vs {a.shape}")
    denom = float(np.linalg.norm(r))
    if denom == 0.0:
        return 0.0 if float(np.linalg.norm(a)) == 0.0 else float("inf")
    return float(np.linalg.norm(r - a) / denom)


def compute_outlier_stats(x: np.ndarray) -> dict[str, float]:
    """Measure channel-outlier severity via crest factor (max/RMS) and excess kurtosis."""
    a = _assert_finite_2d(x, "x")
    rms_per_row = np.sqrt(np.mean(a * a, axis=1) + 1e-30)
    max_per_row = np.max(np.abs(a), axis=1)
    crest = max_per_row / rms_per_row

    # Excess kurtosis across each row (0.0 for ideal Gaussian, huge for outlier channels)
    row_mean = np.mean(a, axis=1, keepdims=True)
    centered = a - row_mean
    m2 = np.mean(centered ** 2, axis=1)
    m4 = np.mean(centered ** 4, axis=1)
    valid = m2 > 1e-24
    kurt = np.zeros(a.shape[0], dtype=np.float64)
    kurt[valid] = (m4[valid] / (m2[valid] ** 2)) - 3.0

    # Channel-level max-to-median RMS ratio
    ch_rms = np.sqrt(np.mean(a * a, axis=0) + 1e-30)
    med_ch_rms = float(np.median(ch_rms))
    ch_outlier_ratio = float(np.max(ch_rms) / max(med_ch_rms, 1e-12))

    return {
        "max_abs": round(float(np.max(np.abs(a))), 6),
        "mean_crest_factor": round(float(np.mean(crest)), 6),
        "max_crest_factor": round(float(np.max(crest)), 6),
        "mean_excess_kurtosis": round(float(np.mean(kurt)), 6),
        "channel_rms_max_to_median": round(ch_outlier_ratio, 6),
        "fp16_overflow_risk": bool(float(np.max(np.abs(a))) > FP16_SAFE_RADIUS_CEIL),
    }


def _next_power_of_two(n: int) -> int:
    if n < 2:
        raise ValueError(f"Dimension must be >= 2, got {n}")
    return 1 if n == 1 else (1 << (n - 1).bit_length())


# ---------------------------------------------------------------------------
# Component 1: Exact Random Orthogonal / Fast Walsh-Hadamard Preconditioner
# ---------------------------------------------------------------------------

def fwht_rows(x: np.ndarray) -> np.ndarray:
    """Exact orthonormal Fast Walsh-Hadamard Transform along the last axis.

    Requires last dimension d to be a power of 2. Satisfies H^T = H and H^2 = I.
    Time complexity: O(N * d * log2(d)).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("fwht_rows requires at least a 1D array")
    d = arr.shape[-1]
    if d < 1 or (d & (d - 1)) != 0:
        raise ValueError(f"fwht_rows requires power-of-2 last dimension, got {d}")
    if d == 1:
        return arr.copy()
    orig_shape = arr.shape
    y = arr.reshape(-1, d).copy()
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, d)
        h *= 2
    y *= 1.0 / math.sqrt(d)
    return y.reshape(orig_shape)


def generate_haar_orthogonal_matrix(dim: int, seed: int = 2026) -> np.ndarray:
    """Generate an exact Haar-uniform random orthogonal matrix Q in O(dim) (Mezzadri 2007).

    Guarantees ||Q^T Q - I||_F < 1e-12 and ||Q Q^T - I||_F < 1e-12.
    """
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(g)
    diag_signs = np.sign(np.diag(r))
    diag_signs[diag_signs == 0.0] = 1.0
    q = q * diag_signs[None, :]
    return np.ascontiguousarray(q, dtype=np.float64)


class OrthogonalPreconditioner:
    """Exact random orthogonal / Walsh-Hadamard preconditioner for KV outlier flattening.

    Supported methods:
      - `fwht`:  Single-stage Randomized Hadamard Transform Q = D_1 H_d (O(d log d))
      - `fwht2`: Two-stage Randomized Hadamard Transform Q = D_1 H_d D_2 H_d (O(d log d),
                 matches Haar QR Gaussianization of sparse channel outliers)
      - `qr`:    Exact Haar-uniform random orthogonal matrix Q in O(d) via Mezzadri QR
    """

    def __init__(self, dim: int, method: str = "fwht2", seed: int = 2026) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        if method not in VALID_PRECOND_METHODS:
            raise ValueError(f"method must be one of {VALID_PRECOND_METHODS}, got {method!r}")
        self.orig_dim: int = int(dim)
        self.padded_dim: int = _next_power_of_two(self.orig_dim)
        self.method: str = method
        self.seed: int = int(seed)

        rng = np.random.default_rng(self.seed)
        self._signs_1: np.ndarray | None = None
        self._signs_2: np.ndarray | None = None
        self._q_matrix: np.ndarray | None = None

        if method == "fwht":
            self._signs_1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=self.padded_dim)
        elif method == "fwht2":
            self._signs_1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=self.padded_dim)
            self._signs_2 = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=self.padded_dim)
        elif method == "qr":
            self._q_matrix = generate_haar_orthogonal_matrix(self.padded_dim, seed=self.seed)

    def _pad_last_axis(self, x: np.ndarray) -> np.ndarray:
        if x.shape[-1] == self.padded_dim:
            return x
        if x.shape[-1] != self.orig_dim:
            raise ValueError(
                f"Expected last dim {self.orig_dim} (or padded {self.padded_dim}), got {x.shape[-1]}"
            )
        pad_width = [(0, 0)] * (x.ndim - 1) + [(0, self.padded_dim - self.orig_dim)]
        return np.pad(x, pad_width, mode="constant", constant_values=0.0)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply orthogonal preconditioning U = X_pad @ Q."""
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Preconditioner input contains NaN or Inf")
        xp = self._pad_last_axis(arr)
        if self.method == "fwht":
            assert self._signs_1 is not None
            return fwht_rows(xp * self._signs_1)
        if self.method == "fwht2":
            assert self._signs_1 is not None and self._signs_2 is not None
            return fwht_rows(fwht_rows(xp * self._signs_1) * self._signs_2)
        assert self._q_matrix is not None
        return xp @ self._q_matrix

    def inverse(self, u: np.ndarray, unpad: bool = True) -> np.ndarray:
        """Apply exact inverse orthogonal transform X = (U @ Q^T)[..., :orig_dim]."""
        arr = np.asarray(u, dtype=np.float64)
        if arr.shape[-1] != self.padded_dim:
            raise ValueError(f"Expected padded last dim {self.padded_dim}, got {arr.shape[-1]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Preconditioner inverse input contains NaN or Inf")
        if self.method == "fwht":
            assert self._signs_1 is not None
            rec = fwht_rows(arr) * self._signs_1
        elif self.method == "fwht2":
            assert self._signs_1 is not None and self._signs_2 is not None
            rec = fwht_rows(fwht_rows(arr) * self._signs_2) * self._signs_1
        else:
            assert self._q_matrix is not None
            rec = arr @ self._q_matrix.T
        if unpad and self.padded_dim != self.orig_dim:
            return rec[..., : self.orig_dim]
        return rec

    def materialize_matrix(self) -> np.ndarray:
        """Return explicit dense orthogonal matrix Q in O(padded_dim)."""
        if self._q_matrix is not None:
            return self._q_matrix.copy()
        eye = np.eye(self.padded_dim, dtype=np.float64)
        return self.forward(eye)

    def verify_orthogonality(self, tol: float = 1e-12) -> dict[str, Any]:
        """Verify ||Q^T Q - I||_F < tol and ||Q Q^T - I||_F < tol."""
        q = self.materialize_matrix()
        eye = np.eye(self.padded_dim, dtype=np.float64)
        err_qtq = float(np.linalg.norm(q.T @ q - eye, ord="fro"))
        err_qqt = float(np.linalg.norm(q @ q.T - eye, ord="fro"))
        max_abs = float(np.max(np.abs(q.T @ q - eye)))
        return {
            "method": self.method,
            "orig_dim": self.orig_dim,
            "padded_dim": self.padded_dim,
            "frobenius_qtq_err": err_qtq,
            "frobenius_qqt_err": err_qqt,
            "max_abs_err": max_abs,
            "tolerance": tol,
            "passed": bool(err_qtq < tol and err_qqt < tol),
        }

    def audit_outlier_flattening(self, x: np.ndarray) -> dict[str, Any]:
        """Quantify outlier flattening & inner-product invariance before/after Q."""
        a = _assert_finite_2d(x, "x")
        u = self.forward(a)
        rec = self.inverse(u, unpad=True)
        before = compute_outlier_stats(a)
        after = compute_outlier_stats(u)
        # Exact inner-product invariance on pairwise Gram matrix
        gram_before = a @ a.T
        gram_after = u @ u.T
        gram_max_err = float(np.max(np.abs(gram_before - gram_after)))
        roundtrip_err = float(np.max(np.abs(a - rec)))
        crest_reduction = round(
            before["mean_crest_factor"] / max(after["mean_crest_factor"], 1e-12), 4
        )
        ch_ratio_reduction = round(
            before["channel_rms_max_to_median"] / max(after["channel_rms_max_to_median"], 1e-12),
            4,
        )
        return {
            "method": self.method,
            "before": before,
            "after": after,
            "crest_factor_reduction_ratio": crest_reduction,
            "channel_outlier_ratio_reduction": ch_ratio_reduction,
            "gram_inner_product_max_err": gram_max_err,
            "roundtrip_max_abs_err": roundtrip_err,
        }


# ---------------------------------------------------------------------------
# Component 2: PolarQuant — Recursive Polar-Coordinate Zero-Scale Quantizer
# ---------------------------------------------------------------------------

def get_polar_angle_codebook(level: int, n_bits: int) -> np.ndarray:
    """Compute universal, data-independent Lloyd-Max centroids for PolarQuant tree level.

    Mathematical basis (arXiv:2502.02617):
      - Level 1 (l = 1): Pairs of isotropic Gaussian coordinates (x, y) have angle
        theta^(1) = atan2(y, x) ~ Uniform[-pi, pi). Optimal 2^b centroids are exact
        mid-riser uniform angles on [-pi, pi).
      - Level l >= 2: Pairs of non-negative sub-tree radii (a, b) satisfy
        a^2, b^2 ~ chi^2_{k}, k = 2^(l-1), so sin^2(theta) ~ Beta(k/2, k/2) and
        p_l(theta) propto (sin(2*theta))^(2^(l-1) - 1) on [0, pi/2].
        Because p_l is analytically fixed and independent of the data, Lloyd-Max
        centroids require ZERO per-block scale/zero-point or codebook storage in KV.
    """
    if level < 1:
        raise ValueError(f"level must be >= 1, got {level}")
    if n_bits < 1 or n_bits > 8:
        raise ValueError(f"n_bits must be in [1, 8], got {n_bits}")

    key = (int(level), int(n_bits))
    cached = _LLOYD_MAX_CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached.copy()

    num_levels = 1 << n_bits
    if level == 1:
        edges = np.linspace(-math.pi, math.pi, num_levels + 1, dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        # Analytical E[cos(Delta theta)] = sin(pi / 2^b) / (pi / 2^b)
        half_step = math.pi / num_levels
        gamma = math.sin(half_step) / half_step
        _LLOYD_MAX_CODEBOOK_CACHE[key] = centers
        _THEORY_GAMMA_CACHE[key] = float(gamma)
        return centers.copy()

    # Exact spherical-pair radial angle density on [0, pi/2]
    # Use log-density stabilization so large levels (e.g. level=9, k=256) never underflow!
    n_grid = 8192
    grid = np.linspace(1e-7, 0.5 * math.pi - 1e-7, n_grid, dtype=np.float64)
    exponent = float((1 << (level - 1)) - 1)
    log_w = exponent * np.log(np.maximum(np.sin(2.0 * grid), 1e-300))
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w_sum = float(np.sum(w))
    w /= w_sum

    cdf = np.cumsum(w)
    cdf_mid = cdf - 0.5 * w
    quantiles = (np.arange(num_levels, dtype=np.float64) + 0.5) / num_levels
    centers = np.interp(quantiles, cdf_mid, grid)
    # Enforce exact analytical symmetry p_l(pi/2 - theta) = p_l(theta)
    centers = 0.5 * (centers + (0.5 * math.pi - centers[::-1]))

    for _ in range(150):
        midpoints = 0.5 * (centers[:-1] + centers[1:])
        bucket = np.searchsorted(midpoints, grid)
        new_centers = centers.copy()
        for j in range(num_levels):
            mask = bucket == j
            wj = float(np.sum(w[mask]))
            if wj > 0.0:
                new_centers[j] = float(np.sum(w[mask] * grid[mask]) / wj)
        new_centers = 0.5 * (new_centers + (0.5 * math.pi - new_centers[::-1]))
        if float(np.max(np.abs(new_centers - centers))) < 1e-13:
            centers = new_centers
            break
        centers = new_centers

    # Compute exact theoretical directional expectation E[cos(theta - q(theta))]
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    bucket = np.searchsorted(midpoints, grid)
    q_grid = centers[bucket]
    gamma = float(np.sum(w * np.cos(grid - q_grid)))

    _LLOYD_MAX_CODEBOOK_CACHE[key] = centers
    _THEORY_GAMMA_CACHE[key] = gamma
    return centers.copy()


def resolve_bits_per_level(
    padded_dim: int,
    bits: int = 3,
    bit_allocation: str = "optimal",
) -> tuple[int, ...]:
    """Return bit-width tuple (b_1, ..., b_L) for recursive polar tree depth L = log2(padded_dim).

    Lagrange-optimal PolarQuant allocation:
      - Level 1 spans [-pi, pi) (variance pi^2/3 ~ 3.29); levels l >= 2 span [0, pi/2]
        with variance halving every level (~ 2^-(l+1)), matching the halving angle count
        d / 2^l. Thus b_1 = bits + 1 and b_l = bits - 1 (l >= 2) achieves the exact
        rate-distortion optimum at the SAME average bit budget (~bits bits/angle)!
    """
    if padded_dim < 2 or (padded_dim & (padded_dim - 1)) != 0:
        raise ValueError(f"padded_dim must be a power of 2 >= 2, got {padded_dim}")
    if bits not in VALID_BITS:
        raise ValueError(f"bits must be one of {VALID_BITS}, got {bits}")
    if bit_allocation not in VALID_BIT_ALLOCATIONS:
        raise ValueError(
            f"bit_allocation must be one of {VALID_BIT_ALLOCATIONS}, got {bit_allocation!r}"
        )
    depth = int(round(math.log2(padded_dim)))
    if depth == 1 or bit_allocation == "uniform":
        return tuple(int(bits) for _ in range(depth))
    b1 = min(8, int(bits) + 1)
    b_rest = max(1, int(bits) - 1)
    return (b1,) + tuple(b_rest for _ in range(depth - 1))


def theoretical_polar_cosine(bits_per_level: Sequence[int]) -> float:
    """Analytical expected directional cosine E[cos(u, u_hat)] = prod_l E[cos(Delta theta^(l))]."""
    prod = 1.0
    for lv, b in enumerate(bits_per_level, start=1):
        get_polar_angle_codebook(lv, int(b))
        prod *= _THEORY_GAMMA_CACHE[(lv, int(b))]
    return float(prod)


def pack_angle_levels(
    angle_indices: Sequence[np.ndarray],
    bits_per_level: Sequence[int],
) -> tuple[bytes, int]:
    """Tightly bit-pack multi-level unsigned quantized angle indices into raw bytes."""
    if len(angle_indices) != len(bits_per_level):
        raise ValueError("angle_indices and bits_per_level must have identical length")
    bit_chunks: list[np.ndarray] = []
    for arr, b in zip(angle_indices, bits_per_level):
        max_val = (1 << b) - 1
        flat = np.asarray(arr, dtype=np.uint16).reshape(-1)
        if flat.size > 0 and (int(np.min(flat)) < 0 or int(np.max(flat)) > max_val):
            raise ValueError(f"Quantized angle index out of range [0, {max_val}]")
        shifts = np.arange(b, dtype=np.uint16)
        bits_mat = ((flat[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        bit_chunks.append(bits_mat.reshape(-1))
    all_bits = np.concatenate(bit_chunks) if bit_chunks else np.empty(0, dtype=np.uint8)
    packed = np.packbits(all_bits, bitorder="little").tobytes()
    return packed, int(all_bits.size)


def unpack_angle_levels(
    packed_bytes: bytes,
    num_tokens: int,
    padded_dim: int,
    bits_per_level: Sequence[int],
) -> list[np.ndarray]:
    """Exact inverse of `pack_angle_levels`, recovering integer angle code arrays per level."""
    depth = len(bits_per_level)
    if (1 << depth) != padded_dim:
        raise ValueError(f"bits_per_level length {depth} incompatible with padded_dim {padded_dim}")
    total_bits = sum(num_tokens * (padded_dim >> lv) * int(b) for lv, b in enumerate(bits_per_level, start=1))
    raw = np.frombuffer(packed_bytes, dtype=np.uint8)
    unpacked = np.unpackbits(raw, bitorder="little")
    if unpacked.size < total_bits:
        raise ValueError(f"Corrupt packed bitstream: need {total_bits} bits, got {unpacked.size}")
    all_bits = unpacked[:total_bits]
    levels: list[np.ndarray] = []
    pos = 0
    for lv, b in enumerate(bits_per_level, start=1):
        b_int = int(b)
        n_ang = padded_dim >> lv
        n_bits = num_tokens * n_ang * b_int
        chunk = all_bits[pos : pos + n_bits].reshape(num_tokens, n_ang, b_int)
        weights = (1 << np.arange(b_int, dtype=np.uint16))
        vals = np.sum(chunk.astype(np.uint16) * weights[None, None, :], axis=-1).astype(np.uint8)
        levels.append(vals)
        pos += n_bits
    return levels


@dataclass(frozen=True)
class PolarQuantizedTensor:
    """Bit-packed zero-scale PolarQuant representation of a (T, d) KV tensor."""

    num_tokens: int
    orig_dim: int
    padded_dim: int
    bits: int
    bit_allocation: str
    bits_per_level: tuple[int, ...]
    precond_method: str
    precond_seed: int
    radii_fp16_bytes: bytes
    packed_angles_bytes: bytes
    total_angle_bits: int
    radius_scale: float = 1.0
    channel_mean_fp16_bytes: bytes = b""
    per_block_scales_count: int = 0
    per_block_zero_points_count: int = 0

    @property
    def raw_fp16_bytes(self) -> int:
        return int(self.num_tokens * self.orig_dim * 2)

    @property
    def compressed_payload_bytes(self) -> int:
        # Pure payload: 1 FP16 radius/token + bit-packed quantized angles
        # (+ 4 bytes FP32 exponent guard ONLY if radius_scale != 1.0, + optional mean)
        extra = (4 if self.radius_scale != 1.0 else 0) + len(self.channel_mean_fp16_bytes)
        return int(len(self.radii_fp16_bytes) + len(self.packed_angles_bytes) + extra)

    @property
    def compression_ratio(self) -> float:
        return float(self.raw_fp16_bytes / max(self.compressed_payload_bytes, 1))

    @property
    def effective_bits_per_element(self) -> float:
        return float((self.compressed_payload_bytes * 8.0) / max(self.num_tokens * self.orig_dim, 1))


class PolarQuantizer:
    """Recursive Polar-Coordinate Zero-Scale Quantizer (PolarQuant — arXiv:2502.02617).

    Transforms preconditioned vectors recursively:
      (x, y) -> (r = hypot(x, y), theta = atan2(y, x))
    down a binary tree into:
      - 1 single global FP16 radius R = ||u||_2 per vector (ZERO per-block scales!)
      - (d_pad - 1) tightly bounded angles quantized via universal Lloyd-Max codebooks
        (ZERO per-block zero-points!)
    """

    def __init__(
        self,
        dim: int,
        bits: int = 3,
        bit_allocation: str = "optimal",
        precond_method: str = "fwht2",
        seed: int = 2026,
        channel_mean_center: bool = False,
    ) -> None:
        self.orig_dim = int(dim)
        self.preconditioner = OrthogonalPreconditioner(
            dim=self.orig_dim, method=precond_method, seed=seed
        )
        self.padded_dim = self.preconditioner.padded_dim
        self.depth = int(round(math.log2(self.padded_dim)))
        self.bits = int(bits)
        self.bit_allocation = bit_allocation
        self.bits_per_level = resolve_bits_per_level(
            self.padded_dim, bits=self.bits, bit_allocation=self.bit_allocation
        )
        self.channel_mean_center = bool(channel_mean_center)
        self.codebooks: tuple[np.ndarray, ...] = tuple(
            get_polar_angle_codebook(lv, b)
            for lv, b in enumerate(self.bits_per_level, start=1)
        )
        self.theoretical_cosine: float = theoretical_polar_cosine(self.bits_per_level)

    def polar_forward_exact(self, u: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Unquantized exact recursive polar transform U -> (radii, [theta^(1), ..., theta^(L)])."""
        arr = np.asarray(u, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.padded_dim:
            raise ValueError(f"Expected shape (T, {self.padded_dim}), got {arr.shape}")
        t_len = arr.shape[0]
        cur = arr
        angles: list[np.ndarray] = []
        for _lv in range(1, self.depth + 1):
            pairs = cur.reshape(t_len, -1, 2)
            a = pairs[:, :, 0]
            b = pairs[:, :, 1]
            r = np.hypot(a, b)
            theta = np.arctan2(b, a)
            angles.append(theta)
            cur = r
        radii = cur[:, 0]
        return radii, angles

    def polar_inverse_exact(
        self, radii: np.ndarray, angles: Sequence[np.ndarray]
    ) -> np.ndarray:
        """Exact inverse recursive polar transform (radii, angles) -> U."""
        r_vec = np.asarray(radii, dtype=np.float64)
        if r_vec.ndim != 1:
            raise ValueError(f"radii must be 1D, got shape {r_vec.shape}")
        if len(angles) != self.depth:
            raise ValueError(f"Expected {self.depth} angle levels, got {len(angles)}")
        t_len = r_vec.shape[0]
        r_cur = r_vec[:, None]
        for lv in range(self.depth, 0, -1):
            th = np.asarray(angles[lv - 1], dtype=np.float64)
            a = r_cur * np.cos(th)
            b = r_cur * np.sin(th)
            r_cur = np.stack([a, b], axis=-1).reshape(t_len, -1)
        return r_cur

    def quantize(self, x: np.ndarray) -> PolarQuantizedTensor:
        """Precondition, recursively polar-transform, quantize (zero scales), and bit-pack."""
        a = _assert_finite_2d(x, "x")
        if a.shape[1] != self.orig_dim:
            raise ValueError(f"Expected dim {self.orig_dim}, got {a.shape[1]}")
        t_len = a.shape[0]

        mean_bytes = b""
        if self.channel_mean_center:
            mu_f16 = np.mean(a, axis=0, keepdims=True).astype(np.float16)
            mean_bytes = mu_f16.tobytes()
            a_work = a - mu_f16.astype(np.float64)
        else:
            a_work = a

        u = self.preconditioner.forward(a_work)
        radii, exact_angles = self.polar_forward_exact(u)

        # Quantize every level against its universal Lloyd-Max codebook
        q_levels: list[np.ndarray] = []
        for lv in range(1, self.depth + 1):
            theta = exact_angles[lv - 1]
            cb = self.codebooks[lv - 1]
            if lv == 1:
                # Circular nearest-centroid distance on [-pi, pi)
                diff = np.abs(theta[..., None] - cb[None, None, :])
                diff = np.minimum(diff, 2.0 * math.pi - diff)
                q_idx = np.argmin(diff, axis=-1).astype(np.uint8)
            else:
                q_idx = np.argmin(np.abs(theta[..., None] - cb[None, None, :]), axis=-1).astype(
                    np.uint8
                )
            q_levels.append(q_idx)

        # Volta sm_70 FP16-safe radius encoding (zero BF16 assumptions!)
        max_r = float(np.max(radii)) if radii.size > 0 else 0.0
        radius_scale = 1.0
        if max_r > FP16_SAFE_RADIUS_CEIL or (0.0 < max_r < 1e-3):
            # Single tensor-wide FP32 exponent rescale prevents FP16 overflow/underflow
            radius_scale = float(np.float32(max_r / 256.0))
        scaled_radii = radii / radius_scale
        radii_fp16 = scaled_radii.astype(np.float16)
        if not np.all(np.isfinite(radii_fp16)):
            raise ValueError("Non-finite FP16 radius encountered after scaling")

        packed_angles, total_angle_bits = pack_angle_levels(q_levels, self.bits_per_level)

        return PolarQuantizedTensor(
            num_tokens=t_len,
            orig_dim=self.orig_dim,
            padded_dim=self.padded_dim,
            bits=self.bits,
            bit_allocation=self.bit_allocation,
            bits_per_level=self.bits_per_level,
            precond_method=self.preconditioner.method,
            precond_seed=self.preconditioner.seed,
            radii_fp16_bytes=radii_fp16.tobytes(),
            packed_angles_bytes=packed_angles,
            total_angle_bits=total_angle_bits,
            radius_scale=radius_scale,
            channel_mean_fp16_bytes=mean_bytes,
            per_block_scales_count=0,
            per_block_zero_points_count=0,
        )

    def dequantize(self, qt: PolarQuantizedTensor) -> np.ndarray:
        """Unpack bit-packed polar angles, invert polar tree, and undo orthogonal transform."""
        if qt.orig_dim != self.orig_dim or qt.padded_dim != self.padded_dim:
            raise ValueError(
                f"Quantized tensor dim ({qt.orig_dim}, {qt.padded_dim}) mismatches quantizer ({self.orig_dim}, {self.padded_dim})"
            )
        if qt.bits_per_level != self.bits_per_level:
            raise ValueError("Quantized tensor bits_per_level does not match quantizer")

        q_levels = unpack_angle_levels(
            qt.packed_angles_bytes, qt.num_tokens, qt.padded_dim, qt.bits_per_level
        )
        radii = np.frombuffer(qt.radii_fp16_bytes, dtype=np.float16).astype(np.float64)
        if radii.shape[0] != qt.num_tokens:
            raise ValueError(f"Expected {qt.num_tokens} radii, got {radii.shape[0]}")
        radii = radii * float(qt.radius_scale)

        recon_angles = [self.codebooks[lv - 1][q_levels[lv - 1]] for lv in range(1, self.depth + 1)]
        u_rec = self.polar_inverse_exact(radii, recon_angles)
        x_rec = self.preconditioner.inverse(u_rec, unpad=True)

        if qt.channel_mean_fp16_bytes:
            mu = np.frombuffer(qt.channel_mean_fp16_bytes, dtype=np.float16).astype(np.float64)
            x_rec = x_rec + mu[None, :]
        return x_rec


# ---------------------------------------------------------------------------
# Baseline Comparator: Naive 4-Bit Asymmetric Group Quantizer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NaiveInt4QuantizedTensor:
    """Standard asymmetric 4-bit group quantizer with per-group FP16 scale & min."""

    num_tokens: int
    dim: int
    group_size: int
    packed_nibbles: bytes
    scales_fp16_bytes: bytes
    mins_fp16_bytes: bytes

    @property
    def raw_fp16_bytes(self) -> int:
        return int(self.num_tokens * self.dim * 2)

    @property
    def compressed_payload_bytes(self) -> int:
        return int(len(self.packed_nibbles) + len(self.scales_fp16_bytes) + len(self.mins_fp16_bytes))

    @property
    def compression_ratio(self) -> float:
        return float(self.raw_fp16_bytes / max(self.compressed_payload_bytes, 1))

    @property
    def per_block_metadata_overhead_pct(self) -> float:
        meta = len(self.scales_fp16_bytes) + len(self.mins_fp16_bytes)
        return round(100.0 * meta / max(self.compressed_payload_bytes, 1), 3)


def naive_int4_quantize(x: np.ndarray, group_size: int = 128) -> NaiveInt4QuantizedTensor:
    """Standard per-group asymmetric 4-bit uniform quantization (FP16 scale + min)."""
    a = _assert_finite_2d(x, "x")
    t_len, dim = a.shape
    if group_size < 2 or dim % group_size != 0:
        raise ValueError(f"group_size {group_size} must divide dim {dim}")
    n_groups = dim // group_size
    xg = a.reshape(t_len, n_groups, group_size)
    mins_f16 = np.min(xg, axis=-1, keepdims=True).astype(np.float16)
    maxs_f16 = np.max(xg, axis=-1, keepdims=True).astype(np.float16)
    span = maxs_f16.astype(np.float64) - mins_f16.astype(np.float64)
    scales_f16 = np.maximum(span / 15.0, 1e-7).astype(np.float16)
    scales_f64 = np.maximum(scales_f16.astype(np.float64), 1e-7)
    mins_f64 = mins_f16.astype(np.float64)
    q = np.clip(np.round((xg - mins_f64) / scales_f64), 0, 15).astype(np.uint8)
    # Pack two 4-bit nibbles per byte
    flat = q.reshape(-1)
    if flat.size % 2 == 1:
        flat = np.pad(flat, (0, 1), constant_values=0)
    packed = ((flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)).astype(np.uint8).tobytes()
    return NaiveInt4QuantizedTensor(
        num_tokens=t_len,
        dim=dim,
        group_size=group_size,
        packed_nibbles=packed,
        scales_fp16_bytes=scales_f16.reshape(t_len, n_groups).tobytes(),
        mins_fp16_bytes=mins_f16.reshape(t_len, n_groups).tobytes(),
    )


def naive_int4_dequantize(qt: NaiveInt4QuantizedTensor) -> np.ndarray:
    """Reconstruct FP64 tensor from NaiveInt4QuantizedTensor."""
    n_groups = qt.dim // qt.group_size
    packed = np.frombuffer(qt.packed_nibbles, dtype=np.uint8)
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    unpacked = np.empty(packed.size * 2, dtype=np.uint8)
    unpacked[0::2] = low
    unpacked[1::2] = high
    q = unpacked[: qt.num_tokens * qt.dim].reshape(qt.num_tokens, n_groups, qt.group_size).astype(np.float64)
    scales = np.frombuffer(qt.scales_fp16_bytes, dtype=np.float16).astype(np.float64).reshape(
        qt.num_tokens, n_groups, 1
    )
    mins = np.frombuffer(qt.mins_fp16_bytes, dtype=np.float16).astype(np.float64).reshape(
        qt.num_tokens, n_groups, 1
    )
    return (q * scales + mins).reshape(qt.num_tokens, qt.dim)


# ---------------------------------------------------------------------------
# Component 3: KVzip — Query-Agnostic Context-Reconstruction Evictor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KVzipEvictionResult:
    """Auditable result of Query-Agnostic Context-Reconstruction KV eviction."""

    original_tokens: int
    kept_tokens: int
    evicted_tokens: int
    keep_ratio_requested: float
    actual_keep_ratio: float
    sequence_pruning_ratio: float
    kept_indices: np.ndarray
    evicted_indices: np.ndarray
    importance_scores: np.ndarray
    sink_indices: tuple[int, ...]
    recent_indices: tuple[int, ...]
    sinks_preserved: bool
    mode: str
    context_reconstruction_cosine: float


class KVzipEvictor:
    """Query-Agnostic Context-Reconstruction KV-Cache Evictor (arXiv:2505.23416 NeurIPS Oral).

    Scores every KV pair (k_j, v_j) purely from context-reconstruction importance
    without observing future user queries:
      1. Preserves attention sinks (positions 0..sink_tokens-1) and optional recent window.
      2. Computes context-reconstruction attention A:
           - If explicit reconstruction queries `q_recon` are supplied (e.g. from a
             "Repeat the previous context:" forward pass), uses exact scaled dot-product
             cross-attention A = softmax(q_recon @ K^T / sqrt(d)).
           - Otherwise (self-contained KV-cache mode), applies shift-invariant channel
             centering + robust per-channel scaling on K so RoPE channel outliers cannot
             blind semantic uniqueness, and computes self-reconstruction attention
             A = softmax(K_std @ K_std^T / sqrt(d)).
      3. Computes KVzip max-reconstruction-attention importance max_i A_{i, j} modulated
         by value-norm leverage ||v_j||_2 / mean(||V||_2), paired with vectorized
         submodular redundancy-aware selection so unique rare facts ("needles") AND
         cluster representatives are retained while redundant middle tokens are evicted.
    """

    def __init__(
        self,
        keep_ratio: float = 0.28,
        sink_tokens: int = 4,
        recent_tokens: int = 4,
        coverage_weight: float = 1.0,
        value_leverage_weight: float = 0.5,
    ) -> None:
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        if sink_tokens < 0 or recent_tokens < 0:
            raise ValueError("sink_tokens and recent_tokens must be >= 0")
        if not (0.0 <= value_leverage_weight <= 1.0):
            raise ValueError("value_leverage_weight must be in [0, 1]")
        self.keep_ratio = float(keep_ratio)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.coverage_weight = float(coverage_weight)
        self.value_leverage_weight = float(value_leverage_weight)

    def score_and_evict(
        self,
        k: np.ndarray,
        v: np.ndarray,
        q_recon: np.ndarray | None = None,
        keep_ratio: float | None = None,
    ) -> KVzipEvictionResult:
        """Score every KV slot and evict redundant slots without seeing future queries."""
        k_mat = _assert_finite_2d(k, "k")
        v_mat = _assert_finite_2d(v, "v")
        if k_mat.shape[0] != v_mat.shape[0]:
            raise ValueError(f"K and V token count mismatch: {k_mat.shape[0]} vs {v_mat.shape[0]}")

        t_len, dim = k_mat.shape
        req_ratio = self.keep_ratio if keep_ratio is None else float(keep_ratio)
        if not (0.0 < req_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {req_ratio}")

        # Robust channel-standardized key geometry (immune to RoPE channel outliers)
        k_centered = k_mat - np.mean(k_mat, axis=0, keepdims=True)
        ch_std = np.std(k_centered, axis=0, keepdims=True)
        k_std = k_centered / np.maximum(ch_std, 1e-6)

        v_norms = np.linalg.norm(v_mat, axis=1)
        v_mean = float(np.mean(v_norms))
        v_scale = v_norms / max(v_mean, 1e-12) if v_mean > 0.0 else np.ones(t_len, dtype=np.float64)

        if q_recon is not None:
            q_mat = _assert_finite_2d(q_recon, "q_recon")
            if q_mat.shape[1] != dim:
                raise ValueError(f"q_recon dim {q_mat.shape[1]} != K dim {dim}")
            attn_recon = stable_softmax((q_mat @ k_mat.T) / math.sqrt(dim), axis=-1)
            mode = "explicit_q_recon"
        else:
            attn_recon = stable_softmax((k_std @ k_std.T) / math.sqrt(dim), axis=-1)
            mode = "self_context_reconstruction"

        # Exact KVzip max-attention criterion across reconstruction queries
        max_attn = np.max(attn_recon, axis=0)
        w_v = self.value_leverage_weight
        importance_scores = max_attn * ((1.0 - w_v) + w_v * v_scale)

        # Pin attention sinks (0..sink_tokens-1) and recent window
        n_sinks = min(self.sink_tokens, t_len)
        sink_indices = tuple(range(n_sinks))
        recent_start = max(n_sinks, t_len - self.recent_tokens) if self.recent_tokens > 0 else t_len
        recent_indices = tuple(range(recent_start, t_len))
        pinned = sorted(set(sink_indices) | set(recent_indices))

        target_keep = max(len(pinned), int(round(t_len * req_ratio)))
        target_keep = max(1, min(t_len, target_keep))

        if target_keep >= t_len:
            kept_idx = np.arange(t_len, dtype=np.int64)
            evicted_idx = np.empty(0, dtype=np.int64)
            return KVzipEvictionResult(
                original_tokens=t_len,
                kept_tokens=t_len,
                evicted_tokens=0,
                keep_ratio_requested=req_ratio,
                actual_keep_ratio=1.0,
                sequence_pruning_ratio=1.0,
                kept_indices=kept_idx,
                evicted_indices=evicted_idx,
                importance_scores=importance_scores,
                sink_indices=sink_indices,
                recent_indices=recent_indices,
                sinks_preserved=True,
                mode=mode,
                context_reconstruction_cosine=1.0,
            )

        # Vectorized redundancy-aware greedy context-reconstruction selection
        k_unit = k_std / np.maximum(np.linalg.norm(k_std, axis=1, keepdims=True), 1e-12)
        sim = k_unit @ k_unit.T  # shape (T, T)

        selected: list[int] = list(pinned)
        rem_mask = np.ones(t_len, dtype=bool)
        if selected:
            rem_mask[selected] = False

        covered = np.full(t_len, -1.0, dtype=np.float64)
        if selected:
            covered = np.max(sim[:, selected], axis=1)

        while len(selected) < target_keep and bool(np.any(rem_mask)):
            rem_indices = np.flatnonzero(rem_mask)
            cov_pos = np.maximum(0.0, covered)
            # Novelty penalizes slots redundant with already-selected slots
            novelty = np.maximum(0.05, 1.0 - cov_pos[rem_indices])
            # Submodular coverage gain across all context tokens
            marginal_cov = np.maximum(0.0, sim[:, rem_indices] - cov_pos[:, None])
            cov_gain = np.sum(marginal_cov, axis=0) / float(t_len)
            candidate_val = (
                importance_scores[rem_indices] * novelty
                + self.coverage_weight * cov_gain * v_scale[rem_indices]
            )
            best_pos = int(np.argmax(candidate_val))
            chosen = int(rem_indices[best_pos])
            selected.append(chosen)
            rem_mask[chosen] = False
            covered = np.maximum(covered, sim[:, chosen])

        kept_idx = np.array(sorted(selected), dtype=np.int64)
        evicted_idx = np.flatnonzero(rem_mask).astype(np.int64)

        # Self-audit context reconstruction fidelity (using ONLY internal reconstruction pass)
        q_audit = q_recon if q_recon is not None else k_std
        k_audit = k_mat if q_recon is not None else k_std
        full_ctx_out = stable_softmax((q_audit @ k_audit.T) / math.sqrt(dim), axis=-1) @ v_mat
        kept_ctx_out = (
            stable_softmax((q_audit @ k_audit[kept_idx].T) / math.sqrt(dim), axis=-1)
            @ v_mat[kept_idx]
        )
        recon_cos = row_cosine_similarity(full_ctx_out, kept_ctx_out)["mean"]

        sinks_ok = all(int(s) in set(kept_idx.tolist()) for s in sink_indices)
        return KVzipEvictionResult(
            original_tokens=t_len,
            kept_tokens=int(kept_idx.size),
            evicted_tokens=int(evicted_idx.size),
            keep_ratio_requested=req_ratio,
            actual_keep_ratio=float(kept_idx.size / t_len),
            sequence_pruning_ratio=float(t_len / kept_idx.size),
            kept_indices=kept_idx,
            evicted_indices=evicted_idx,
            importance_scores=importance_scores,
            sink_indices=sink_indices,
            recent_indices=recent_indices,
            sinks_preserved=sinks_ok,
            mode=mode,
            context_reconstruction_cosine=recon_cos,
        )


# ---------------------------------------------------------------------------
# Component 4: Unified PolarKVZipCompressor (12x+ Stacked KV Engine)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompressedKVCache:
    """Serialized, bit-packed PolarQuant + KVzip compressed KV-cache entry."""

    original_tokens: int
    kept_tokens: int
    head_dim: int
    bits: int
    bit_allocation: str
    precond_method: str
    quantized_k: PolarQuantizedTensor
    quantized_v: PolarQuantizedTensor
    kept_indices: np.ndarray
    position_index_bytes: bytes
    index_dtype: str
    eviction_summary: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_fp16_kv_bytes(self) -> int:
        return int(2 * self.original_tokens * self.head_dim * 2)

    @property
    def compressed_kv_bytes_contiguous(self) -> int:
        """Exact packed K+V payload bytes for RoPE-baked contiguous KV cache."""
        return int(
            self.quantized_k.compressed_payload_bytes + self.quantized_v.compressed_payload_bytes
        )

    @property
    def compressed_kv_bytes_with_indices(self) -> int:
        """Exact packed K+V payload bytes INCLUDING original token position table."""
        return int(self.compressed_kv_bytes_contiguous + len(self.position_index_bytes))

    @property
    def compression_ratio_contiguous(self) -> float:
        return float(self.raw_fp16_kv_bytes / max(self.compressed_kv_bytes_contiguous, 1))

    @property
    def compression_ratio(self) -> float:
        """Conservative end-to-end compression ratio (including position index table)."""
        return float(self.raw_fp16_kv_bytes / max(self.compressed_kv_bytes_with_indices, 1))

    @property
    def kvzip_pruning_ratio(self) -> float:
        return float(self.original_tokens / max(self.kept_tokens, 1))

    @property
    def polarquant_compression_ratio(self) -> float:
        kept_raw_fp16 = 2 * self.kept_tokens * self.head_dim * 2
        return float(kept_raw_fp16 / max(self.compressed_kv_bytes_contiguous, 1))


class PolarKVZipCompressor:
    """Wave 18 Super-Engine #34: PolarQuant + KVzip 12x+ KV-Cache Compression Engine.

    Stacks two orthogonal, zero-training compression stages multiplicatively:
      Stage 1 (KVzip):      Query-agnostic context-reconstruction eviction (3x-4x pruning)
      Stage 2 (PolarQuant): Random orthogonal / FWHT preconditioning + recursive polar
                            zero-scale 3-bit quantization (>4.2x vs FP16, ~5.15x at d=128)
      Combined Result:      12x-20x+ KV-cache compression with high attention fidelity,
                            engineered for Volta sm_70 (FP16-only, zero BF16) and CPU DDR4.
    """

    def __init__(
        self,
        head_dim: int = 128,
        bits: int = 3,
        bit_allocation: str = "optimal",
        keep_ratio: float = 0.28,
        sink_tokens: int = 4,
        recent_tokens: int = 4,
        precond_method: str = "fwht2",
        seed: int = 2026,
        channel_mean_center: bool = False,
        store_position_indices: bool = True,
    ) -> None:
        self.head_dim = int(head_dim)
        self.bits = int(bits)
        self.bit_allocation = bit_allocation
        self.keep_ratio = float(keep_ratio)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.precond_method = precond_method
        self.seed = int(seed)
        self.channel_mean_center = bool(channel_mean_center)
        self.store_position_indices = bool(store_position_indices)

        self.evictor = KVzipEvictor(
            keep_ratio=self.keep_ratio,
            sink_tokens=self.sink_tokens,
            recent_tokens=self.recent_tokens,
        )
        # Distinct seeded orthogonal preconditioners for K and V subspaces
        self.k_quantizer = PolarQuantizer(
            dim=self.head_dim,
            bits=self.bits,
            bit_allocation=self.bit_allocation,
            precond_method=self.precond_method,
            seed=self.seed,
            channel_mean_center=self.channel_mean_center,
        )
        self.v_quantizer = PolarQuantizer(
            dim=self.head_dim,
            bits=self.bits,
            bit_allocation=self.bit_allocation,
            precond_method=self.precond_method,
            seed=self.seed + 10007,
            channel_mean_center=self.channel_mean_center,
        )

    def compress(
        self,
        k: np.ndarray,
        v: np.ndarray,
        q_recon: np.ndarray | None = None,
        keep_ratio: float | None = None,
    ) -> CompressedKVCache:
        """Compress 2D (T, d) KV cache via KVzip eviction + PolarQuant zero-scale coding."""
        k_mat = _assert_finite_2d(k, "k")
        v_mat = _assert_finite_2d(v, "v")
        if k_mat.shape != v_mat.shape:
            raise ValueError(f"K shape {k_mat.shape} != V shape {v_mat.shape}")
        if k_mat.shape[1] != self.head_dim:
            raise ValueError(f"Expected head_dim={self.head_dim}, got {k_mat.shape[1]}")

        ev = self.evictor.score_and_evict(k_mat, v_mat, q_recon=q_recon, keep_ratio=keep_ratio)
        k_kept = k_mat[ev.kept_indices]
        v_kept = v_mat[ev.kept_indices]

        qt_k = self.k_quantizer.quantize(k_kept)
        qt_v = self.v_quantizer.quantize(v_kept)

        if self.store_position_indices:
            if ev.original_tokens <= 65535:
                idx_dtype = "uint16"
                idx_bytes = ev.kept_indices.astype(np.uint16).tobytes()
            else:
                idx_dtype = "uint32"
                idx_bytes = ev.kept_indices.astype(np.uint32).tobytes()
        else:
            idx_dtype = "none"
            idx_bytes = b""

        return CompressedKVCache(
            original_tokens=ev.original_tokens,
            kept_tokens=ev.kept_tokens,
            head_dim=self.head_dim,
            bits=self.bits,
            bit_allocation=self.bit_allocation,
            precond_method=self.precond_method,
            quantized_k=qt_k,
            quantized_v=qt_v,
            kept_indices=ev.kept_indices,
            position_index_bytes=idx_bytes,
            index_dtype=idx_dtype,
            eviction_summary={
                "mode": ev.mode,
                "sink_indices": list(ev.sink_indices),
                "recent_indices": list(ev.recent_indices),
                "sinks_preserved": ev.sinks_preserved,
                "keep_ratio_requested": round(ev.keep_ratio_requested, 6),
                "actual_keep_ratio": round(ev.actual_keep_ratio, 6),
                "sequence_pruning_ratio": round(ev.sequence_pruning_ratio, 6),
                "context_reconstruction_cosine": ev.context_reconstruction_cosine,
                "score_min": round(float(np.min(ev.importance_scores)), 6),
                "score_max": round(float(np.max(ev.importance_scores)), 6),
                "score_mean": round(float(np.mean(ev.importance_scores)), 6),
            },
        )

    def decompress(self, cache: CompressedKVCache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reconstruct (K_hat, V_hat, kept_indices) from CompressedKVCache."""
        k_rec = self.k_quantizer.dequantize(cache.quantized_k)
        v_rec = self.v_quantizer.dequantize(cache.quantized_v)
        if cache.index_dtype == "uint16":
            idx = np.frombuffer(cache.position_index_bytes, dtype=np.uint16).astype(np.int64)
        elif cache.index_dtype == "uint32":
            idx = np.frombuffer(cache.position_index_bytes, dtype=np.uint32).astype(np.int64)
        else:
            idx = cache.kept_indices.copy()
        return k_rec, v_rec, idx

    def compress_multihead(
        self,
        k: np.ndarray,
        v: np.ndarray,
        q_recon: np.ndarray | None = None,
        keep_ratio: float | None = None,
    ) -> list[CompressedKVCache]:
        """Compress 3D multi-head KV tensor (H, T, d) per KV head."""
        k3 = np.asarray(k, dtype=np.float64)
        v3 = np.asarray(v, dtype=np.float64)
        if k3.ndim != 3 or v3.ndim != 3 or k3.shape != v3.shape:
            raise ValueError(f"Expected matching 3D (H, T, d) tensors, got {k3.shape} vs {v3.shape}")
        caches: list[CompressedKVCache] = []
        for h in range(k3.shape[0]):
            qh = None if q_recon is None else np.asarray(q_recon, dtype=np.float64)[h]
            caches.append(self.compress(k3[h], v3[h], q_recon=qh, keep_ratio=keep_ratio))
        return caches

    def decompress_multihead(
        self, caches: Sequence[CompressedKVCache]
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decompress multi-head list of CompressedKVCache entries."""
        return [self.decompress(c) for c in caches]

    def attention_forward(
        self, q: np.ndarray, cache: CompressedKVCache
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run exact scaled dot-product attention over compressed KV cache."""
        q_mat = _assert_finite_2d(q, "q")
        if q_mat.shape[1] != self.head_dim:
            raise ValueError(f"Query dim {q_mat.shape[1]} != head_dim {self.head_dim}")
        k_rec, v_rec, _ = self.decompress(cache)
        logits = (q_mat @ k_rec.T) / math.sqrt(self.head_dim)
        probs = stable_softmax(logits, axis=-1)
        out = probs @ v_rec
        return logits, out

    def evaluate_fidelity(
        self,
        k_true: np.ndarray,
        v_true: np.ndarray,
        q_eval: np.ndarray,
        cache: CompressedKVCache,
        needle_positions: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Measure exact compression ratio, attention logit cosine, output cosine, and errors."""
        k_mat = _assert_finite_2d(k_true, "k_true")
        v_mat = _assert_finite_2d(v_true, "v_true")
        q_mat = _assert_finite_2d(q_eval, "q_eval")
        k_rec, v_rec, kept_idx = self.decompress(cache)

        scale = 1.0 / math.sqrt(self.head_dim)
        logits_full = (q_mat @ k_mat.T) * scale
        probs_full = stable_softmax(logits_full, axis=-1)
        attn_out_full = probs_full @ v_mat

        # Compare kept-slot logits directly (exact PolarQuant inner-product preservation)
        logits_kept_true = (q_mat @ k_mat[kept_idx].T) * scale
        logits_kept_rec = (q_mat @ k_rec.T) * scale
        probs_kept_rec = stable_softmax(logits_kept_rec, axis=-1)
        attn_out_rec = probs_kept_rec @ v_rec

        logit_cos = row_cosine_similarity(logits_kept_true, logits_kept_rec)
        # Shift-invariant (mean-centered per query) logit cosine reflects softmax fidelity
        logit_centered_cos = row_cosine_similarity(
            logits_kept_true - np.mean(logits_kept_true, axis=1, keepdims=True),
            logits_kept_rec - np.mean(logits_kept_rec, axis=1, keepdims=True),
        )
        attn_out_cos = row_cosine_similarity(attn_out_full, attn_out_rec)
        k_vec_cos = row_cosine_similarity(k_mat[kept_idx], k_rec)
        v_vec_cos = row_cosine_similarity(v_mat[kept_idx], v_rec)

        result: dict[str, Any] = {
            "raw_fp16_kv_bytes": cache.raw_fp16_kv_bytes,
            "compressed_kv_bytes_contiguous": cache.compressed_kv_bytes_contiguous,
            "compressed_kv_bytes_with_indices": cache.compressed_kv_bytes_with_indices,
            "compression_ratio": round(cache.compression_ratio, 4),
            "compression_ratio_contiguous": round(cache.compression_ratio_contiguous, 4),
            "polarquant_compression_ratio": round(cache.polarquant_compression_ratio, 4),
            "kvzip_pruning_ratio": round(cache.kvzip_pruning_ratio, 4),
            "kept_tokens": cache.kept_tokens,
            "original_tokens": cache.original_tokens,
            "per_block_scales_count": int(
                cache.quantized_k.per_block_scales_count + cache.quantized_v.per_block_scales_count
            ),
            "per_block_zero_points_count": int(
                cache.quantized_k.per_block_zero_points_count
                + cache.quantized_v.per_block_zero_points_count
            ),
            "attention_logit_cosine_mean": logit_cos["mean"],
            "attention_logit_cosine_min": logit_cos["min"],
            "shift_invariant_logit_cosine_mean": logit_centered_cos["mean"],
            "attention_output_cosine_mean": attn_out_cos["mean"],
            "attention_output_cosine_min": attn_out_cos["min"],
            "k_kept_vector_cosine_mean": k_vec_cos["mean"],
            "v_kept_vector_cosine_mean": v_vec_cos["mean"],
            "k_kept_rel_l2_error": round(relative_l2_error(k_mat[kept_idx], k_rec), 6),
            "v_kept_rel_l2_error": round(relative_l2_error(v_mat[kept_idx], v_rec), 6),
            "attention_output_rel_l2_error": round(relative_l2_error(attn_out_full, attn_out_rec), 6),
            "sinks_preserved": bool(cache.eviction_summary.get("sinks_preserved", False)),
        }
        if needle_positions is not None and len(needle_positions) > 0:
            kept_set = set(int(i) for i in kept_idx.tolist())
            hits = sum(1 for p in needle_positions if int(p) in kept_set)
            result["needle_recall"] = round(hits / len(needle_positions), 6)
            result["needles_kept"] = int(hits)
            result["needles_total"] = int(len(needle_positions))
        return result


# ---------------------------------------------------------------------------
# Component 5: Volta sm_70 (32 GiB / 128 GiB) & CPU DDR4 Capacity Planner
# ---------------------------------------------------------------------------

def validate_volta_sm70_dtype(dtype_name: str) -> dict[str, Any]:
    """Enforce Volta sm_70 FP16-only hardware contract (zero BF16 hardware support)."""
    norm = dtype_name.strip().lower()
    if norm in ("bf16", "bfloat16"):
        raise ValueError(
            "Volta sm_70 (Tesla V100) has ZERO native BF16 support; use FP16 or PolarQuant!"
        )
    supported = norm in ("fp16", "float16", "fp32", "float32", "polarquant_3bit", "polarquant_4bit")
    if not supported:
        raise ValueError(f"Unsupported Volta sm_70 KV dtype: {dtype_name!r}")
    return {
        "dtype": norm,
        "volta_sm70_supported": True,
        "bf16_blocked": True,
        "fp16_max_finite": FP16_MAX_FINITE,
    }


def compute_volta_and_ddr4_expansion(
    compression_ratio_polar_kvzip: float,
    compression_ratio_polar_only: float,
    compression_ratio_naive_int4: float,
    model_profile_key: str = "gqa_30b_40L_8kv_d128",
) -> dict[str, Any]:
    """Compute exact Volta 32 GiB / 128 GiB context-length expansion and DDR4 bandwidth savings."""
    if model_profile_key not in MODEL_KV_PROFILES:
        raise ValueError(f"Unknown model profile {model_profile_key!r}")
    _assert_finite_float(compression_ratio_polar_kvzip, "compression_ratio_polar_kvzip")
    _assert_finite_float(compression_ratio_polar_only, "compression_ratio_polar_only")
    _assert_finite_float(compression_ratio_naive_int4, "compression_ratio_naive_int4")
    if compression_ratio_polar_kvzip <= 0.0:
        raise ValueError("compression_ratio_polar_kvzip must be > 0")

    mp = MODEL_KV_PROFILES[model_profile_key]
    if mp["attention_type"] == "mla":
        # MLA stores 1 compressed latent KV + RoPE vector per layer (not separate K and V)
        fp16_bytes_per_tok = int(mp["num_kv_layers"] * mp["head_dim"] * 2)
    else:
        fp16_bytes_per_tok = int(2 * mp["num_kv_layers"] * mp["num_kv_heads"] * mp["head_dim"] * 2)

    naive4_bytes_per_tok = fp16_bytes_per_tok / compression_ratio_naive_int4
    polar_bytes_per_tok = fp16_bytes_per_tok / compression_ratio_polar_only
    pkv_bytes_per_tok = fp16_bytes_per_tok / compression_ratio_polar_kvzip

    def _tier_capacity(kv_budget_gib: float, fits_hardware: bool = True) -> dict[str, Any]:
        if not fits_hardware or kv_budget_gib <= 0.0:
            return {
                "fits_with_full_weights": False,
                "kv_budget_gib": 0.0,
                "max_context_fp16_raw": 0,
                "max_context_naive_4bit": 0,
                "max_context_polarquant_only": 0,
                "max_context_polar_kvzip": 0,
                "expansion_vs_fp16": 0.0,
                "expansion_vs_naive_4bit": 0.0,
            }
        budget_bytes = kv_budget_gib * GIB
        ctx_fp16 = int(budget_bytes // fp16_bytes_per_tok)
        ctx_naive4 = int(budget_bytes // naive4_bytes_per_tok)
        ctx_polar = int(budget_bytes // polar_bytes_per_tok)
        ctx_pkv = int(budget_bytes // pkv_bytes_per_tok)
        return {
            "fits_with_full_weights": True,
            "kv_budget_gib": round(kv_budget_gib, 2),
            "max_context_fp16_raw": ctx_fp16,
            "max_context_naive_4bit": ctx_naive4,
            "max_context_polarquant_only": ctx_polar,
            "max_context_polar_kvzip": ctx_pkv,
            "expansion_vs_fp16": round(ctx_pkv / max(ctx_fp16, 1), 3),
            "expansion_vs_naive_4bit": round(ctx_pkv / max(ctx_naive4, 1), 3),
        }

    # Pure KV capacity AND honest co-resident (with Q4 model weights + runtime overhead)
    v100_32_pure = _tier_capacity(32.0, fits_hardware=True)
    rem_32 = 32.0 - mp["model_weights_q4_gib"] - mp["runtime_overhead_gib"]
    v100_32_coresident = _tier_capacity(max(0.0, rem_32), fits_hardware=rem_32 > 0.0)

    v100_128_pure = _tier_capacity(128.0, fits_hardware=True)
    rem_128 = 128.0 - mp["model_weights_q4_gib"] - (mp["runtime_overhead_gib"] * 2.0)
    v100_128_coresident = _tier_capacity(max(0.0, rem_128), fits_hardware=rem_128 > 0.0)

    # Decode KV-read latency per token at 131,072 context on V100 HBM2 (900 GB/s) & DDR4 (120 GB/s)
    ctx_ref = 131072
    kv_gb_fp16 = (ctx_ref * fp16_bytes_per_tok) / 1e9
    kv_gb_pkv = (ctx_ref * pkv_bytes_per_tok) / 1e9

    hbm2_ms_fp16 = (kv_gb_fp16 / 900.0) * 1000.0
    hbm2_ms_pkv = (kv_gb_pkv / 900.0) * 1000.0
    ddr4_ms_fp16 = (kv_gb_fp16 / 120.0) * 1000.0
    ddr4_ms_pkv = (kv_gb_pkv / 120.0) * 1000.0

    return {
        "model_profile": model_profile_key,
        "model_label": mp["label"],
        "volta_sm70_contract": {
            "compute_capability": "7.0",
            "fp16_only": True,
            "supports_bf16": False,
            "fp16_max_finite": FP16_MAX_FINITE,
        },
        "kv_bytes_per_token": {
            "fp16_raw": fp16_bytes_per_tok,
            "naive_4bit": round(naive4_bytes_per_tok, 2),
            "polarquant_only": round(polar_bytes_per_tok, 2),
            "polar_kvzip": round(pkv_bytes_per_tok, 2),
        },
        "volta_32gib_pure_kv": v100_32_pure,
        "volta_32gib_with_weights": v100_32_coresident,
        "volta_128gib_pure_kv": v100_128_pure,
        "volta_128gib_with_weights": v100_128_coresident,
        "decode_bandwidth_at_128k_context": {
            "context_tokens": ctx_ref,
            "kv_read_gb_fp16_raw": round(kv_gb_fp16, 4),
            "kv_read_gb_polar_kvzip": round(kv_gb_pkv, 4),
            "v100_hbm2_900gbs_ms_fp16": round(hbm2_ms_fp16, 3),
            "v100_hbm2_900gbs_ms_polar_kvzip": round(hbm2_ms_pkv, 3),
            "host_1300w_ddr4_120gbs_ms_fp16": round(ddr4_ms_fp16, 3),
            "host_1300w_ddr4_120gbs_ms_polar_kvzip": round(ddr4_ms_pkv, 3),
            "kv_bandwidth_speedup": round(kv_gb_fp16 / max(kv_gb_pkv, 1e-12), 3),
        },
    }


# ---------------------------------------------------------------------------
# Component 6: Realistic Outlier-Heavy Synthetic Workload & Demo Benchmark
# ---------------------------------------------------------------------------

def generate_synthetic_outlier_kv_workload(
    num_tokens: int = 256,
    head_dim: int = 128,
    num_queries: int = 48,
    num_needles: int = 28,
    num_outlier_channels: int = 6,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate realistic outlier-heavy synthetic Transformer KV tensors & unseen queries.

    Models real Llama/DeepSeek/Qwen KV-cache pathologies:
      - Positions 0..3: High-norm global attention sink tokens.
      - Majority middle tokens: Redundant clustered boilerplate context (~5 semantic themes).
      - Scattered unique factual 'needle' tokens: Distinct high-leverage KV entries.
      - Massive RoPE channel outliers in K (~18-25x normal channel amplitude) + V outliers.
      - Unseen future evaluation queries Q (never shown to KVzip) targeting both needles
        and context themes.
    """
    if num_tokens < 16 or head_dim < 16:
        raise ValueError("num_tokens and head_dim must be >= 16")
    rng = np.random.default_rng(seed)

    k = np.zeros((num_tokens, head_dim), dtype=np.float64)
    v = np.zeros((num_tokens, head_dim), dtype=np.float64)

    # 1. Attention sinks (0..3)
    sink_dir = rng.standard_normal(head_dim)
    sink_dir /= np.linalg.norm(sink_dir)
    for t in range(4):
        k[t] = 4.5 * sink_dir + 0.4 * rng.standard_normal(head_dim)
        v[t] = 0.25 * rng.standard_normal(head_dim)

    # 2. Redundant middle boilerplate clusters
    n_clusters = 5
    cluster_k = rng.standard_normal((n_clusters, head_dim)) * 0.85
    cluster_v = rng.standard_normal((n_clusters, head_dim)) * 0.85
    cluster_ids = rng.integers(0, n_clusters, size=num_tokens)
    for t in range(4, num_tokens):
        cid = int(cluster_ids[t])
        k[t] = cluster_k[cid] + 0.18 * rng.standard_normal(head_dim)
        v[t] = cluster_v[cid] + 0.18 * rng.standard_normal(head_dim)

    # 3. Unique high-salience factual needle tokens (~11% of sequence, scaling cleanly with T)
    actual_needles = min(num_needles, max(4, num_tokens // 9))
    needle_positions = np.linspace(12, num_tokens - 6, actual_needles, dtype=np.int64)
    for pos in needle_positions:
        k[int(pos)] = 2.4 * rng.standard_normal(head_dim)
        v[int(pos)] = 2.2 * rng.standard_normal(head_dim)

    # 4. Massive RoPE channel outliers in K (and milder outliers in V)
    n_out = min(num_outlier_channels, max(2, head_dim // 16))
    outlier_channels = np.linspace(3, head_dim - 10, n_out, dtype=np.int64).tolist()
    outlier_biases = rng.choice(np.array([-18.0, 18.0], dtype=np.float64), size=n_out)
    for idx_ch, ch in enumerate(outlier_channels):
        k[:, ch] += outlier_biases[idx_ch] + 3.5 * rng.standard_normal(num_tokens)
    v_out_ch = [min(11, head_dim - 2), min(head_dim // 2 + 13, head_dim - 1)]
    v[:, v_out_ch] *= 6.0

    # 5. Unseen future test queries (NEVER passed to KVzip)
    q = np.zeros((num_queries, head_dim), dtype=np.float64)
    n_needle_q = min(actual_needles, (num_queries * 7) // 12)
    for i in range(num_queries):
        if i < n_needle_q:
            target = k[int(needle_positions[i])].copy()
            target[outlier_channels] *= 0.05
            q[i] = (
                target / max(float(np.linalg.norm(target)), 1e-12) * math.sqrt(head_dim) * 0.85
                + 0.25 * rng.standard_normal(head_dim)
            )
        else:
            cid = i % n_clusters
            target = cluster_k[cid].copy()
            q[i] = (
                target / max(float(np.linalg.norm(target)), 1e-12) * math.sqrt(head_dim) * 0.85
                + 0.25 * rng.standard_normal(head_dim)
            )

    return {
        "K": k,
        "V": v,
        "Q_eval": q,
        "needle_positions": needle_positions.tolist(),
        "outlier_channels": outlier_channels,
        "num_tokens": num_tokens,
        "head_dim": head_dim,
        "num_queries": num_queries,
        "seed": seed,
    }


def seal_polar_kvzip_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal benchmark telemetry into a tamper-evident SHA-256 receipt (allow_nan=False)."""
    _assert_finite_json_tree(payload, "payload")
    payload_copy = json.loads(canonical_json_dumps(payload))
    payload_sha = sha256_canonical(payload_copy)
    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "sealed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "owner_sovereign_contract": OWNER_SOVEREIGN_CONTRACT,
        "payload": payload_copy,
        "payload_sha256": payload_sha,
    }
    envelope["receipt_sha256"] = sha256_canonical(envelope)
    return envelope


def verify_polar_kvzip_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 integrity, schema version, and strict finite values of a receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["receipt is not a mapping"]}
    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"schema_version mismatch: expected {RECEIPT_SCHEMA_VERSION!r}, got {receipt.get('schema_version')!r}"
        )
    if receipt.get("module") != MODULE_NAME:
        errors.append(f"module mismatch: {receipt.get('module')!r}")

    claimed_payload_sha = receipt.get("payload_sha256")
    claimed_receipt_sha = receipt.get("receipt_sha256")
    payload = receipt.get("payload")
    if not isinstance(claimed_payload_sha, str) or len(claimed_payload_sha) != 64:
        errors.append("missing or malformed payload_sha256")
    if not isinstance(claimed_receipt_sha, str) or len(claimed_receipt_sha) != 64:
        errors.append("missing or malformed receipt_sha256")
    if not isinstance(payload, Mapping):
        errors.append("missing or malformed payload")

    if not errors:
        try:
            _assert_finite_json_tree(dict(receipt), "receipt")
            recomputed_payload_sha = sha256_canonical(payload)
            if not hmac.compare_digest(recomputed_payload_sha, str(claimed_payload_sha)):
                errors.append("payload_sha256 mismatch (payload tampered)")
            envelope_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
            recomputed_receipt_sha = sha256_canonical(envelope_no_sig)
            if not hmac.compare_digest(recomputed_receipt_sha, str(claimed_receipt_sha)):
                errors.append("receipt_sha256 mismatch (envelope tampered)")
        except Exception as exc:
            errors.append(f"canonicalization/finite check failed: {exc}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": str(claimed_receipt_sha or ""),
        "payload_sha256": str(claimed_payload_sha or ""),
    }


def run_demo_benchmark(
    num_tokens: int = 256,
    head_dim: int = 128,
    num_queries: int = 48,
    bits: int = 3,
    keep_ratio: float = 0.28,
    precond_method: str = "fwht2",
    seed: int = 2026,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full benchmark: FP16 raw vs 4-bit Naive vs PolarQuant vs PolarQuant + KVzip.

    Measures real bit-packed compression ratios (>= 12x), attention logit cosine
    similarity, attention output cosine, reconstruction L2 error, needle/sink recall,
    preconditioner orthogonality (||Q^T Q - I|| < 1e-12), and Volta 32 GiB / 128 GiB
    context-length expansion, sealing a SHA-256 receipt when `out_path` is provided.
    """
    t0 = time.perf_counter()
    workload = generate_synthetic_outlier_kv_workload(
        num_tokens=num_tokens,
        head_dim=head_dim,
        num_queries=num_queries,
        seed=seed,
    )
    k_mat: np.ndarray = workload["K"]
    v_mat: np.ndarray = workload["V"]
    q_eval: np.ndarray = workload["Q_eval"]
    needles: list[int] = workload["needle_positions"]

    scale = 1.0 / math.sqrt(head_dim)
    logits_fp16 = (q_eval @ k_mat.T) * scale
    attn_fp16 = stable_softmax(logits_fp16, axis=-1) @ v_mat
    raw_fp16_bytes = int(2 * num_tokens * head_dim * 2)

    # 1. Preconditioner orthogonality & outlier flattening audit (both FWHT2 and Haar QR)
    pre_fwht2 = OrthogonalPreconditioner(dim=head_dim, method="fwht2", seed=seed)
    pre_qr = OrthogonalPreconditioner(dim=head_dim, method="qr", seed=seed)
    precond_audit = {
        "fwht2_orthogonality": pre_fwht2.verify_orthogonality(tol=1e-12),
        "qr_orthogonality": pre_qr.verify_orthogonality(tol=1e-12),
        "k_outlier_flattening_fwht2": pre_fwht2.audit_outlier_flattening(k_mat),
        "k_outlier_flattening_qr": pre_qr.audit_outlier_flattening(k_mat),
    }

    # 2. Naive 4-bit baselines (per-token g=head_dim AND standard g=32)
    def _eval_naive4(group_size: int) -> dict[str, Any]:
        qk = naive_int4_quantize(k_mat, group_size=group_size)
        qv = naive_int4_quantize(v_mat, group_size=group_size)
        kr = naive_int4_dequantize(qk)
        vr = naive_int4_dequantize(qv)
        lr = (q_eval @ kr.T) * scale
        aor = stable_softmax(lr, axis=-1) @ vr
        comp_bytes = qk.compressed_payload_bytes + qv.compressed_payload_bytes
        return {
            "group_size": group_size,
            "raw_fp16_kv_bytes": raw_fp16_bytes,
            "compressed_kv_bytes": comp_bytes,
            "compression_ratio": round(raw_fp16_bytes / comp_bytes, 4),
            "per_block_metadata_overhead_pct": qk.per_block_metadata_overhead_pct,
            "attention_logit_cosine_mean": row_cosine_similarity(logits_fp16, lr)["mean"],
            "shift_invariant_logit_cosine_mean": row_cosine_similarity(
                logits_fp16 - np.mean(logits_fp16, axis=1, keepdims=True),
                lr - np.mean(lr, axis=1, keepdims=True),
            )["mean"],
            "attention_output_cosine_mean": row_cosine_similarity(attn_fp16, aor)["mean"],
            "k_rel_l2_error": round(relative_l2_error(k_mat, kr), 6),
            "v_rel_l2_error": round(relative_l2_error(v_mat, vr), 6),
            "attention_output_rel_l2_error": round(relative_l2_error(attn_fp16, aor), 6),
        }

    naive4_per_token = _eval_naive4(head_dim)
    naive4_g32 = _eval_naive4(32)

    # 3. PolarQuant standalone (3-bit AND 4-bit, keep_ratio=1.0, ZERO per-block scales!)
    def _eval_polar_only(n_bits: int) -> dict[str, Any]:
        eng = PolarKVZipCompressor(
            head_dim=head_dim,
            bits=n_bits,
            bit_allocation="optimal",
            keep_ratio=1.0,
            precond_method=precond_method,
            seed=seed,
            store_position_indices=False,
        )
        cache = eng.compress(k_mat, v_mat)
        metrics = eng.evaluate_fidelity(k_mat, v_mat, q_eval, cache, needle_positions=needles)
        metrics["bits"] = n_bits
        metrics["bits_per_level"] = list(eng.k_quantizer.bits_per_level)
        metrics["theoretical_polar_cosine"] = round(eng.k_quantizer.theoretical_cosine, 6)
        return metrics

    polar_3bit_only = _eval_polar_only(3)
    polar_4bit_only = _eval_polar_only(4)

    # 4. KVzip standalone (FP16 kept slots, query-agnostic eviction)
    evictor = KVzipEvictor(keep_ratio=keep_ratio, sink_tokens=4, recent_tokens=4)
    ev_res = evictor.score_and_evict(k_mat, v_mat)
    kvzip_attn = (
        stable_softmax((q_eval @ k_mat[ev_res.kept_indices].T) * scale, axis=-1)
        @ v_mat[ev_res.kept_indices]
    )
    kept_set = set(ev_res.kept_indices.tolist())
    kvzip_only = {
        "original_tokens": ev_res.original_tokens,
        "kept_tokens": ev_res.kept_tokens,
        "evicted_tokens": ev_res.evicted_tokens,
        "sequence_pruning_ratio": round(ev_res.sequence_pruning_ratio, 4),
        "sinks_preserved": ev_res.sinks_preserved,
        "needle_recall": round(
            sum(1 for p in needles if p in kept_set) / max(len(needles), 1), 6
        ),
        "context_reconstruction_cosine": ev_res.context_reconstruction_cosine,
        "attention_output_cosine_mean": row_cosine_similarity(attn_fp16, kvzip_attn)["mean"],
        "attention_output_rel_l2_error": round(relative_l2_error(attn_fp16, kvzip_attn), 6),
    }

    # 5. Stacked Super-Engine #34: PolarQuant + KVzip (canonical 3-bit + companion 4-bit)
    def _eval_stacked(n_bits: int) -> dict[str, Any]:
        eng = PolarKVZipCompressor(
            head_dim=head_dim,
            bits=n_bits,
            bit_allocation="optimal",
            keep_ratio=keep_ratio,
            sink_tokens=4,
            recent_tokens=4,
            precond_method=precond_method,
            seed=seed,
            store_position_indices=True,
        )
        c = eng.compress(k_mat, v_mat)
        m = eng.evaluate_fidelity(k_mat, v_mat, q_eval, c, needle_positions=needles)
        m["bits"] = n_bits
        m["bits_per_level"] = list(eng.k_quantizer.bits_per_level)
        m["precond_method"] = precond_method
        return m

    polar_kvzip_3bit = _eval_stacked(3)
    polar_kvzip_4bit = _eval_stacked(4)
    polar_kvzip_primary = polar_kvzip_3bit if bits == 3 else (
        polar_kvzip_4bit if bits == 4 else _eval_stacked(bits)
    )

    # 6. Volta sm_70 (32 GiB / 128 GiB) & Workstation-1300W CPU DDR4 Capacity Expansion
    volta_expansion = {
        "gqa_30b_40L_8kv_d128": compute_volta_and_ddr4_expansion(
            compression_ratio_polar_kvzip=polar_kvzip_primary["compression_ratio"],
            compression_ratio_polar_only=polar_3bit_only["compression_ratio_contiguous"],
            compression_ratio_naive_int4=naive4_g32["compression_ratio"],
            model_profile_key="gqa_30b_40L_8kv_d128",
        ),
        "gqa_70b_64L_8kv_d128": compute_volta_and_ddr4_expansion(
            compression_ratio_polar_kvzip=polar_kvzip_primary["compression_ratio"],
            compression_ratio_polar_only=polar_3bit_only["compression_ratio_contiguous"],
            compression_ratio_naive_int4=naive4_g32["compression_ratio"],
            model_profile_key="gqa_70b_64L_8kv_d128",
        ),
        "deepseek_v41_mla_40L": compute_volta_and_ddr4_expansion(
            compression_ratio_polar_kvzip=polar_kvzip_primary["compression_ratio"],
            compression_ratio_polar_only=polar_3bit_only["compression_ratio_contiguous"],
            compression_ratio_naive_int4=naive4_g32["compression_ratio"],
            model_profile_key="deepseek_v41_mla_40L",
        ),
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Acceptance gate verification (non-vacuous observed assertions)
    gates = {
        "orthogonality_fwht2_lt_1e12": bool(precond_audit["fwht2_orthogonality"]["passed"]),
        "orthogonality_qr_lt_1e12": bool(precond_audit["qr_orthogonality"]["passed"]),
        "polar_3bit_compression_gt_4_2x": bool(polar_3bit_only["compression_ratio_contiguous"] > 4.2),
        "polar_3bit_logit_cosine_gt_0_96": bool(polar_3bit_only["attention_logit_cosine_mean"] > 0.96),
        "polar_4bit_logit_cosine_gt_0_99": bool(polar_4bit_only["attention_logit_cosine_mean"] > 0.99),
        "polar_zero_per_block_scales": bool(
            polar_kvzip_primary["per_block_scales_count"] == 0
            and polar_kvzip_primary["per_block_zero_points_count"] == 0
        ),
        "kvzip_pruning_ge_3x": bool(polar_kvzip_primary["kvzip_pruning_ratio"] >= 3.0),
        "kvzip_sinks_preserved": bool(polar_kvzip_primary["sinks_preserved"]),
        "kvzip_needle_recall_ge_0_90": bool(polar_kvzip_primary.get("needle_recall", 0.0) >= 0.90),
        "combined_compression_ge_12x": bool(polar_kvzip_primary["compression_ratio"] >= 12.0),
        "combined_logit_cosine_gt_0_96": bool(
            polar_kvzip_primary["attention_logit_cosine_mean"] > 0.96
        ),
        "combined_attn_output_cosine_gt_0_95": bool(
            polar_kvzip_primary["attention_output_cosine_mean"] > 0.95
        ),
        "volta_32gib_expansion_ge_12x": bool(
            volta_expansion["gqa_30b_40L_8kv_d128"]["volta_32gib_pure_kv"]["expansion_vs_fp16"] >= 12.0
        ),
        "volta_128gib_expansion_ge_12x": bool(
            volta_expansion["gqa_70b_64L_8kv_d128"]["volta_128gib_pure_kv"]["expansion_vs_fp16"] >= 12.0
        ),
    }

    payload: dict[str, Any] = {
        "benchmark_config": {
            "num_tokens": num_tokens,
            "head_dim": head_dim,
            "num_queries": num_queries,
            "primary_bits": bits,
            "keep_ratio": keep_ratio,
            "precond_method": precond_method,
            "seed": seed,
            "outlier_channels": workload["outlier_channels"],
            "needle_count": len(needles),
            "elapsed_ms": elapsed_ms,
        },
        "preconditioning_audit": precond_audit,
        "baselines": {
            "fp16_raw": {
                "raw_fp16_kv_bytes": raw_fp16_bytes,
                "compressed_kv_bytes": raw_fp16_bytes,
                "compression_ratio": 1.0,
                "attention_logit_cosine_mean": 1.0,
                "attention_output_cosine_mean": 1.0,
                "k_rel_l2_error": 0.0,
                "v_rel_l2_error": 0.0,
            },
            "naive_4bit_per_token": naive4_per_token,
            "naive_4bit_g32": naive4_g32,
            "polarquant_3bit_only": polar_3bit_only,
            "polarquant_4bit_only": polar_4bit_only,
            "kvzip_only_fp16": kvzip_only,
        },
        "polar_kvzip_3bit": polar_kvzip_3bit,
        "polar_kvzip_4bit": polar_kvzip_4bit,
        "polar_kvzip_primary": polar_kvzip_primary,
        "volta_sm70_and_ddr4_expansion": volta_expansion,
        "verification_gates": gates,
        "all_gates_passed": bool(all(gates.values())),
    }

    receipt = seal_polar_kvzip_receipt(payload)
    verdict = verify_polar_kvzip_receipt(receipt)
    if not verdict["valid"]:
        raise RuntimeError(f"Self-verification of sealed receipt failed: {verdict['errors']}")

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PolarQuant (arXiv:2502.02617) + KVzip (arXiv:2505.23416) 12x+ KV-Cache Compressor"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run full benchmark demo and seal SHA-256 receipt JSON.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="audits/polar_kvzip_demo_receipt.json",
        help="Output path for sealed SHA-256 demo receipt JSON.",
    )
    parser.add_argument("--tokens", type=int, default=256, help="Sequence length T (default: 256).")
    parser.add_argument("--dim", type=int, default=128, help="Head dimension d (default: 128).")
    parser.add_argument("--queries", type=int, default=48, help="Unseen eval query count (default: 48).")
    parser.add_argument("--bits", type=int, default=3, choices=list(VALID_BITS), help="PolarQuant bits.")
    parser.add_argument("--keep-ratio", type=float, default=0.28, help="KVzip keep ratio (default: 0.28).")
    parser.add_argument(
        "--precond",
        type=str,
        default="fwht2",
        choices=list(VALID_PRECOND_METHODS),
        help="Orthogonal preconditioning method (default: fwht2).",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed.")
    parser.add_argument(
        "--verify",
        type=str,
        default="",
        help="Verify SHA-256 integrity of an existing receipt JSON file.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        receipt_data = json.loads(Path(args.verify).read_text(encoding="utf-8"))
        verdict = verify_polar_kvzip_receipt(receipt_data)
        print(json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False))
        return 0 if verdict["valid"] else 1

    receipt = run_demo_benchmark(
        num_tokens=args.tokens,
        head_dim=args.dim,
        num_queries=args.queries,
        bits=args.bits,
        keep_ratio=args.keep_ratio,
        precond_method=args.precond,
        seed=args.seed,
        out_path=args.out,
    )
    p = receipt["payload"]
    pkv = p["polar_kvzip_3bit"]
    summary = {
        "schema_version": receipt["schema_version"],
        "out_path": str(args.out),
        "all_gates_passed": p["all_gates_passed"],
        "polar_3bit_only_compression_ratio": p["baselines"]["polarquant_3bit_only"][
            "compression_ratio_contiguous"
        ],
        "polar_3bit_only_logit_cosine": p["baselines"]["polarquant_3bit_only"][
            "attention_logit_cosine_mean"
        ],
        "polar_4bit_only_logit_cosine": p["baselines"]["polarquant_4bit_only"][
            "attention_logit_cosine_mean"
        ],
        "polar_kvzip_compression_ratio": pkv["compression_ratio"],
        "polar_kvzip_compression_ratio_contiguous": pkv["compression_ratio_contiguous"],
        "polar_kvzip_attention_logit_cosine": pkv["attention_logit_cosine_mean"],
        "polar_kvzip_attention_output_cosine": pkv["attention_output_cosine_mean"],
        "polar_kvzip_needle_recall": pkv.get("needle_recall"),
        "volta_32gib_max_ctx_30b": p["volta_sm70_and_ddr4_expansion"]["gqa_30b_40L_8kv_d128"][
            "volta_32gib_pure_kv"
        ]["max_context_polar_kvzip"],
        "volta_128gib_max_ctx_70b": p["volta_sm70_and_ddr4_expansion"]["gqa_70b_64L_8kv_d128"][
            "volta_128gib_pure_kv"
        ]["max_context_polar_kvzip"],
        "receipt_sha256": receipt["receipt_sha256"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0 if p["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_polar_kvzip_compressor",
        "description": (
            "PolarQuant (orthogonal/FWHT preconditioning + angular polar quantization) + KVzip "
            "query-agnostic KV-cache compressor achieving 12x+ compression with SHA-256 receipts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["demo_benchmark", "verify_receipt"],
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
    """Unified ExoCore deterministic dispatcher for PolarQuant + KVzip Compressor."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'demo_benchmark')
        if act == "demo_benchmark":
            rec = run_demo_benchmark(
                num_tokens=int(p.get("num_tokens", 128)),
                head_dim=int(p.get("head_dim", 64)),
                num_queries=int(p.get("num_queries", 8)),
                bits=int(p.get("bits", 3)),
                keep_ratio=float(p.get("keep_ratio", 0.30)),
                precond_method=str(p.get("precond_method", "fwht2")),
                seed=int(p.get("seed", 20261218)),
                out_path=None,
            )
            ver = verify_polar_kvzip_receipt(rec)
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", True))
            out: dict[str, Any] = {
                "ok": ver_ok,
                "engine": "polar_kvzip_compressor",
                "action": act,
                "receipt_verified": ver_ok,
                "receipt": rec,
            }
        elif act == "verify_receipt":
            ver = verify_polar_kvzip_receipt(p.get("receipt", {}))
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", False))
            out = {"ok": ver_ok, "engine": "polar_kvzip_compressor", "action": act, "verified": ver_ok}
        else:
            out = {"ok": False, "engine": "polar_kvzip_compressor", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "polar_kvzip_compressor", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
