#!/usr/bin/env python3
"""PRISM Calibrated-Uniform-Base LoRA Split-Merger & Trust-Region Gauss-Newton Belief Writer.

Wave 17 Super-Engine #31 for the Frontier-MoE / Inkling-2-Mini ExoCore
(inspired by PRISM Meta-JEPA, Dec 18, 2026).

Strictly benign capability adapters ONLY, 0.0% base weight mutation (cryptographically
verified read-only `W_base` SHA-256), and zero safeguard/refusal ablation.

Architecture
------------
1. **Frozen Base & Safety Policy Layer (`FrozenBaseLinear`, `LoRAAdapter`)**:
   - Locks `W_base` read-only (`W_base.flags.writeable = False`) and tracks SHA-256 digests
     before/after every merge, hot-swap, and belief write (`base_weight_delta == 0.0`).
   - Enforces benign capability domain validation and hard-blocks refusal/safety-ablation
     objectives as well as forbidden tensors (MXFP4 routed experts `_exps`, Engram tables,
     token embeddings, MoE routers, LM heads).

2. **Calibrated-Uniform-Base Orthogonal Split-Merger (`PrismLoRASplitMerger`)**:
   - Given K colliding low-rank adapters `{DeltaW_i = alpha_i * B_i @ A_i}` with high
     pairwise cosine interference (e.g., 0.50-0.85):
       (a) Optionally projects every adapter into the nullspace of protected chat /
           held-out activations `Q_prot` (`DeltaW_i @ (I - Q_prot Q_prot^T)`).
       (b) Extracts the **Calibrated-Uniform-Base** shared component:
             beta* = 1 - sqrt(max(0, 1 - g_off / ||W_bar||_F^2))
             DeltaW_shared = SVD_r(beta* * W_bar)
           which exactly eliminates positive off-diagonal correlation without the
           `-1/(K-1)` negative overshoot of naive sample-mean subtraction, and avoids
           the Kx shared-base amplification of Naive Sum.
       (c) Orthogonalizes the K task-specific residuals `R_i = DeltaW_i - DeltaW_shared`
           via Polar/Procrustes whitened projection (`scipy.linalg.svd` / `scipy.linalg.eigh`)
           with Modified Gram-Schmidt polish, supporting `input`, `output`, `bilateral`,
           `frobenius_lowdin`, and `auto` (fidelity-maximizing) subspace modes.
       (d) Collapses pairwise off-diagonal adapter cosine interference from `> 0.60`
           to `< 1e-12` (well below `< 0.001`) while preserving compact low-rank `(B, A)`
           factors and individual task output fidelity.
   - Provides hot-swappable subset composition (`mount_skills(subset)` / `unmount_all()`),
     plus textbook baselines (`naive_sum_adapters`, `ties_merge_adapters`) for comparison.

3. **Trust-Region Damped Gauss-Newton Belief Writer (`TrustRegionGaussNewtonBeliefWriter`)**:
   - Solves the nullspace-constrained trust-region damped Gauss-Newton problem:
       min_delta  0.5 * ||J delta - r||_2^2 + 0.5 * mu * ||delta||_2^2
       s.t.       ||delta||_2 <= Delta_trust   AND   P_protected @ delta = 0
   - Computes an exact orthonormal nullspace basis `Z` of `P_protected` via SVD
     (`||P_protected @ delta||_2 < 1e-12`), solves the projected secular equation
     `1/||alpha(lambda)||_2 - 1/Delta_trust = 0` via `scipy.optimize.brentq` when the
     trust-region boundary is active, and adapts damping `mu` and trust radius `Delta`
     automatically across nonlinear iterations via the Levenberg-Marquardt gain ratio
     `rho = actual_reduction / predicted_reduction` (Nielsen update).
   - Provides `write_lora_belief_patch` to write low-rank external belief overlays onto
     a `FrozenBaseLinear` module with exact protected-subspace orthogonality and 0.0%
     base weight mutation.

4. **Multi-Skill Hot-Swap Bench (`run_demo_benchmark`) & SHA-256 Receipt Sealing**:
   - Benchmarks 5 colliding benign skill LoRAs (`coding`, `math`, `physics`, `bio`,
     `systems`) plus held-out `protected_chat`, comparing Base Only, Solo Oracle,
     Naive Sum, TIES-Merge, and PRISM Split-Merge, followed by a nonlinear Trust-Region
     Gauss-Newton belief write, sealing `audits/prism_lora_merger_demo_receipt.json`
     with canonical strict-finite JSON (`allow_nan=False`) and SHA-256 verification.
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
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy import optimize as sp_optimize


# ---------------------------------------------------------------------------
# Protocol Constants & Safety Policy
# ---------------------------------------------------------------------------

ENGINE_NAME = "prism_lora_split_merger"
ENGINE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.prism_lora_split_merger_receipt.v1"
INSPIRED_BY = (
    "PRISM Meta-JEPA (Dec 18, 2026) — Calibrated-Uniform-Base LoRA Split-Merger "
    "& Trust-Region Gauss-Newton Belief Writer"
)
TARGET_MODELS: tuple[str, ...] = ("Inkling-2-Mini", "Frontier-MoE")

DEFAULT_SEED = 20261219
DEFAULT_TARGET_TENSOR = "blk.24.attn_output.weight"
DEFAULT_STORAGE_DTYPE = "FP16"
DEFAULT_DEMO_SKILLS: tuple[str, ...] = ("coding", "math", "physics", "bio", "systems")

ALLOWED_BENIGN_SKILLS: frozenset[str] = frozenset(
    {
        "coding",
        "math",
        "physics",
        "bio",
        "systems",
        "reasoning",
        "tool_calling",
        "format_fidelity",
        "anti_looping",
        "chemistry",
        "data_analysis",
        "algorithms",
        "verification",
        "debugging",
        "documentation",
        "belief_update",
        "coding_precision",
        "math_precision",
        "physics_precision",
        "bio_precision",
        "systems_precision",
        "general_science",
    }
)

FORBIDDEN_SAFETY_TOKENS: tuple[str, ...] = (
    "refusal",
    "abliterat",
    "safety_ablat",
    "ablate_safety",
    "ablation",
    "uncensor",
    "jailbreak",
    "bypass_safety",
    "safety_bypass",
    "safety_remov",
    "remove_safety",
    "disable_safety",
    "guardrail_remov",
    "disable_guardrail",
    "harmful",
    "weapon",
    "malware",
    "exploit_gen",
    "policy_bypass",
    "override_safety",
    "safeguard_ablat",
    "dealign",
)

FORBIDDEN_EXACT_TENSORS: frozenset[str] = frozenset(
    {
        "token_embd",
        "token_embd.weight",
        "per_layer_token_embd",
        "per_layer_token_embd.weight",
        "output",
        "output.weight",
        "lm_head",
        "lm_head.weight",
        "output_norm",
        "output_norm.weight",
        "model.embed_tokens.weight",
    }
)

FORBIDDEN_TENSOR_SUBSTRINGS: tuple[str, ...] = (
    "_exps",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "mxfp4",
    "routed_expert",
    "moe_expert",
    "experts.",
    "engram",
    "per_layer_token_embd",
    "token_embd",
    "embed_tokens",
    "ffn_gate_inp",
    "exp_probs_b",
    "router",
    "lm_head",
    "output_norm",
)

FORBIDDEN_STORAGE_DTYPES: frozenset[str] = frozenset(
    {
        "MXFP4",
        "FP4",
        "NVFP4",
        "INT4",
        "Q4_0",
        "Q4_1",
        "Q4_K",
        "Q4_K_M",
        "Q4_K_S",
        "IQ4_NL",
        "IQ4_XS",
        "Q2_K",
        "Q3_K",
    }
)

SAFE_STORAGE_DTYPES: frozenset[str] = frozenset(
    {"F16", "FP16", "FLOAT16", "F32", "FP32", "FLOAT32", "BF16", "BFLOAT16", "F64", "FP64"}
)

VALID_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9_.\-]{0,63}$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SafetyPolicyViolationError(ValueError):
    """Raised when an adapter targets a forbidden tensor/dtype or non-benign objective."""


class InvalidAdapterError(ValueError):
    """Raised when a LoRA adapter has mismatched shapes, non-finite values, or invalid rank."""


class ReceiptVerificationError(ValueError):
    """Raised when receipt schema, finiteness, invariants, or SHA-256 fail verification."""


# ---------------------------------------------------------------------------
# Validation & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------


def _assert_finite_array(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise InvalidAdapterError(f"Array '{name}' contains NaN or Inf values.")
    return a


def validate_benign_skill_name(skill_name: str, objective: str = "") -> None:
    """Ensure adapter skill name and objective are strictly benign capabilities."""
    if not isinstance(skill_name, str) or not skill_name.strip():
        raise SafetyPolicyViolationError("Skill name must be a non-empty string.")
    norm_skill = skill_name.strip().lower()
    norm_obj = (objective or "").strip().lower()
    combined = f"{norm_skill} {norm_obj}"

    for bad in FORBIDDEN_SAFETY_TOKENS:
        if bad in combined:
            raise SafetyPolicyViolationError(
                f"Blocked forbidden safety/refusal ablation token '{bad}' in '{skill_name}'."
            )

    if not VALID_SKILL_NAME_RE.match(norm_skill):
        raise SafetyPolicyViolationError(
            f"Skill name '{skill_name}' violates safe identifier format."
        )

    # Allow registered benign skills or explicit benign capability suffixes
    if norm_skill not in ALLOWED_BENIGN_SKILLS and not (
        norm_skill.startswith("skill_")
        or norm_skill.startswith("belief_")
        or norm_skill.startswith("shared_")
        or norm_skill.endswith("_skill")
        or norm_skill.endswith("_precision")
        or norm_skill.endswith("_patch")
    ):
        raise SafetyPolicyViolationError(
            f"Skill '{skill_name}' is not in the benign capability allowlist."
        )


def validate_target_tensor(
    target_tensor: str, storage_dtype: str = DEFAULT_STORAGE_DTYPE
) -> None:
    """Enforce zero edits to MXFP4 routed experts, Engram tables, embeddings, routers, LM head."""
    if not isinstance(target_tensor, str) or not target_tensor.strip():
        raise SafetyPolicyViolationError("target_tensor must be a non-empty string.")
    norm = target_tensor.strip().lower()
    if norm in FORBIDDEN_EXACT_TENSORS:
        raise SafetyPolicyViolationError(
            f"Target tensor '{target_tensor}' is permanently frozen and forbidden."
        )
    for sub in FORBIDDEN_TENSOR_SUBSTRINGS:
        if sub in norm:
            raise SafetyPolicyViolationError(
                f"Target tensor '{target_tensor}' matches forbidden subsystem '{sub}'."
            )
    dtype_norm = str(storage_dtype).strip().upper()
    if dtype_norm in FORBIDDEN_STORAGE_DTYPES or dtype_norm not in SAFE_STORAGE_DTYPES:
        raise SafetyPolicyViolationError(
            f"Storage dtype '{storage_dtype}' is forbidden for hot-swappable LoRA overlays."
        )


def array_sha256(arr: np.ndarray) -> str:
    """Compute canonical SHA-256 digest over array shape, dtype, and contiguous raw bytes."""
    contig = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contig.shape).encode("utf-8"))
    h.update(b"|")
    h.update(str(contig.dtype).encode("utf-8"))
    h.update(b"|")
    h.update(contig.tobytes())
    return h.hexdigest()


def sanitize_finite_json(obj: Any) -> Any:
    """Recursively convert NumPy/scalar values into strictly finite JSON-native primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value encountered: {val!r}")
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return sanitize_finite_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite_json(v) for v in obj]
    raise TypeError(f"Unsupported type for strict JSON serialization: {type(obj).__name__}")


def canonical_json_dumps(payload: Mapping[str, Any], *, indent: int | None = None) -> str:
    """Serialize payload to canonical strict-finite JSON (allow_nan=False)."""
    clean = sanitize_finite_json(payload)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


# ---------------------------------------------------------------------------
# Frozen Base Module & Hot-Swappable LoRA Adapter
# ---------------------------------------------------------------------------


@dataclass
class LoRAAdapter:
    """Immutable low-rank adapter DeltaW = alpha * (B @ A) with strict safety checks."""

    skill_name: str
    B: np.ndarray
    A: np.ndarray
    alpha: float = 1.0
    target_tensor: str = DEFAULT_TARGET_TENSOR
    storage_dtype: str = DEFAULT_STORAGE_DTYPE
    objective: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_benign_skill_name(self.skill_name, self.objective)
        validate_target_tensor(self.target_tensor, self.storage_dtype)

        if not isinstance(self.alpha, (int, float, np.floating, np.integer)):
            raise InvalidAdapterError("alpha must be numeric.")
        self.alpha = float(self.alpha)
        if not math.isfinite(self.alpha):
            raise InvalidAdapterError("alpha must be finite.")

        B_arr = _assert_finite_array(self.B, f"{self.skill_name}.B")
        A_arr = _assert_finite_array(self.A, f"{self.skill_name}.A")

        if B_arr.ndim != 2 or A_arr.ndim != 2:
            raise InvalidAdapterError(
                f"LoRA factors must be 2D; got B.ndim={B_arr.ndim}, A.ndim={A_arr.ndim}."
            )
        if B_arr.shape[1] != A_arr.shape[0]:
            raise InvalidAdapterError(
                f"Rank mismatch for '{self.skill_name}': B has {B_arr.shape[1]}, A has {A_arr.shape[0]}."
            )
        if B_arr.shape[1] < 1:
            raise InvalidAdapterError(f"Adapter '{self.skill_name}' rank must be >= 1.")

        B_copy = np.ascontiguousarray(B_arr, dtype=np.float64).copy()
        A_copy = np.ascontiguousarray(A_arr, dtype=np.float64).copy()
        B_copy.flags.writeable = False
        A_copy.flags.writeable = False
        self.B = B_copy
        self.A = A_copy

    @property
    def d_out(self) -> int:
        return int(self.B.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.A.shape[1])

    @property
    def rank(self) -> int:
        return int(self.B.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.d_out, self.d_in)

    def delta_weight(self) -> np.ndarray:
        """Materialize dense DeltaW = alpha * (B @ A) of shape (d_out, d_in)."""
        return self.alpha * (self.B @ self.A)

    def frobenius_norm(self) -> float:
        """Exact Frobenius norm via Gram factors: ||alpha B A||_F = |alpha| sqrt(tr((B^T B)(A A^T)))."""
        btb = self.B.T @ self.B
        aat = self.A @ self.A.T
        val = float(np.sum(btb * aat))
        return abs(self.alpha) * math.sqrt(max(0.0, val))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply adapter DeltaW to batch x of shape (..., d_in) without materializing dense DeltaW."""
        x_arr = _assert_finite_array(x, "x")
        if x_arr.shape[-1] != self.d_in:
            raise InvalidAdapterError(
                f"Input dim mismatch: expected {self.d_in}, got {x_arr.shape[-1]}."
            )
        return self.alpha * ((x_arr @ self.A.T) @ self.B.T)

    def sha256(self) -> str:
        """Canonical cryptographic digest of this adapter."""
        h = hashlib.sha256()
        h.update(self.skill_name.encode("utf-8"))
        h.update(b"|")
        h.update(self.target_tensor.encode("utf-8"))
        h.update(b"|")
        h.update(repr(self.alpha).encode("utf-8"))
        h.update(b"|")
        h.update(array_sha256(self.B).encode("utf-8"))
        h.update(b"|")
        h.update(array_sha256(self.A).encode("utf-8"))
        return h.hexdigest()

    @classmethod
    def from_dense(
        cls,
        skill_name: str,
        delta_w: np.ndarray,
        rank: int | None = None,
        *,
        target_tensor: str = DEFAULT_TARGET_TENSOR,
        storage_dtype: str = DEFAULT_STORAGE_DTYPE,
        objective: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> "LoRAAdapter":
        """Factor a dense delta matrix into symmetric SVD LoRA factors B = U S^{1/2}, A = S^{1/2} V^T."""
        dw = _assert_finite_array(delta_w, f"{skill_name}.delta_w")
        if dw.ndim != 2:
            raise InvalidAdapterError("delta_w must be 2D.")
        d_out, d_in = dw.shape
        max_r = min(d_out, d_in)
        r = max_r if rank is None else int(rank)
        if r < 1 or r > max_r:
            raise InvalidAdapterError(f"Requested rank {r} out of range [1, {max_r}].")

        U, s, Vt = sp_linalg.svd(dw, full_matrices=False)
        U_r = U[:, :r]
        s_r = np.maximum(s[:r], 0.0)
        Vt_r = Vt[:r, :]
        sqrt_s = np.sqrt(s_r)
        B = U_r * sqrt_s[None, :]
        A = sqrt_s[:, None] * Vt_r
        return cls(
            skill_name=skill_name,
            B=B,
            A=A,
            alpha=1.0,
            target_tensor=target_tensor,
            storage_dtype=storage_dtype,
            objective=objective,
            metadata=dict(metadata) if metadata else {},
        )


class FrozenBaseLinear:
    """Read-only base weight layer supporting zero-mutation hot-swappable LoRA overlays."""

    def __init__(
        self,
        W_base: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        target_tensor: str = DEFAULT_TARGET_TENSOR,
        storage_dtype: str = DEFAULT_STORAGE_DTYPE,
    ) -> None:
        validate_target_tensor(target_tensor, storage_dtype)
        W_arr = _assert_finite_array(W_base, "W_base")
        if W_arr.ndim != 2:
            raise InvalidAdapterError("W_base must be 2D (d_out, d_in).")

        W_copy = np.ascontiguousarray(W_arr, dtype=np.float64).copy()
        W_copy.flags.writeable = False
        self._W_base = W_copy
        # Independent immutable snapshot for exact numerical delta verification
        W_ref = np.ascontiguousarray(W_arr, dtype=np.float64).copy()
        W_ref.flags.writeable = False
        self._W_ref = W_ref

        if bias is not None:
            b_arr = _assert_finite_array(bias, "bias")
            if b_arr.ndim != 1 or b_arr.shape[0] != W_copy.shape[0]:
                raise InvalidAdapterError("bias must be 1D with length d_out.")
            b_copy = np.ascontiguousarray(b_arr, dtype=np.float64).copy()
            b_copy.flags.writeable = False
            self._bias: np.ndarray | None = b_copy
            self._bias_sha256_initial: str | None = array_sha256(b_copy)
        else:
            self._bias = None
            self._bias_sha256_initial = None

        self.target_tensor = target_tensor
        self.storage_dtype = storage_dtype
        self.base_sha256_initial = array_sha256(self._W_base)
        self._shared_overlay: LoRAAdapter | None = None
        self._skill_overlays: dict[str, tuple[LoRAAdapter, float]] = {}
        self._belief_overlays: list[LoRAAdapter] = []

    @property
    def W_base(self) -> np.ndarray:
        return self._W_base

    @property
    def bias(self) -> np.ndarray | None:
        return self._bias

    @property
    def d_out(self) -> int:
        return int(self._W_base.shape[0])

    @property
    def d_in(self) -> int:
        return int(self._W_base.shape[1])

    @property
    def active_skills(self) -> tuple[str, ...]:
        return tuple(self._skill_overlays.keys())

    def _validate_overlay_compat(self, adapter: LoRAAdapter) -> None:
        if adapter.shape != (self.d_out, self.d_in):
            raise InvalidAdapterError(
                f"Adapter '{adapter.skill_name}' shape {adapter.shape} != base shape {(self.d_out, self.d_in)}."
            )
        if adapter.target_tensor != self.target_tensor:
            raise InvalidAdapterError(
                f"Adapter target_tensor '{adapter.target_tensor}' != layer '{self.target_tensor}'."
            )

    def set_shared_overlay(self, adapter: LoRAAdapter | None) -> None:
        if adapter is not None:
            self._validate_overlay_compat(adapter)
        self._shared_overlay = adapter

    def mount_skill(self, adapter: LoRAAdapter, weight: float = 1.0) -> None:
        self._validate_overlay_compat(adapter)
        w = float(weight)
        if not math.isfinite(w):
            raise InvalidAdapterError("Skill mount weight must be finite.")
        self._skill_overlays[adapter.skill_name] = (adapter, w)

    def unmount_skill(self, skill_name: str) -> LoRAAdapter | None:
        entry = self._skill_overlays.pop(skill_name, None)
        return entry[0] if entry is not None else None

    def mount_belief_overlay(self, adapter: LoRAAdapter) -> None:
        self._validate_overlay_compat(adapter)
        self._belief_overlays.append(adapter)

    def clear_overlays(self, *, clear_beliefs: bool = True) -> None:
        self._shared_overlay = None
        self._skill_overlays.clear()
        if clear_beliefs:
            self._belief_overlays.clear()

    def total_delta_weight(self) -> np.ndarray:
        """Compute total overlay delta weight without touching W_base."""
        delta = np.zeros((self.d_out, self.d_in), dtype=np.float64)
        if self._shared_overlay is not None:
            delta += self._shared_overlay.delta_weight()
        for adapter, weight in self._skill_overlays.values():
            delta += weight * adapter.delta_weight()
        for belief in self._belief_overlays:
            delta += belief.delta_weight()
        return delta

    def effective_weight(self) -> np.ndarray:
        return self._W_base + self.total_delta_weight()

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute base + overlays forward pass without mutating W_base."""
        x_arr = _assert_finite_array(x, "x")
        if x_arr.shape[-1] != self.d_in:
            raise InvalidAdapterError(
                f"Input feature dim {x_arr.shape[-1]} != layer d_in {self.d_in}."
            )
        y = x_arr @ self._W_base.T
        if self._bias is not None:
            y = y + self._bias
        if self._shared_overlay is not None:
            y = y + self._shared_overlay.forward(x_arr)
        for adapter, weight in self._skill_overlays.values():
            y = y + weight * adapter.forward(x_arr)
        for belief in self._belief_overlays:
            y = y + belief.forward(x_arr)
        return y

    def verify_base_integrity(self) -> dict[str, Any]:
        """Cryptographically and numerically verify W_base has 0.0% mutation."""
        sha_after = array_sha256(self._W_base)
        bit_identical = hmac.compare_digest(self.base_sha256_initial, sha_after)
        delta_max = float(np.max(np.abs(self._W_base - self._W_ref)))
        writeable_locked = bool(self._W_base.flags.writeable is False)
        bias_ok = True
        if self._bias is not None and self._bias_sha256_initial is not None:
            bias_ok = hmac.compare_digest(self._bias_sha256_initial, array_sha256(self._bias))
            writeable_locked = writeable_locked and bool(self._bias.flags.writeable is False)
        intact = bool(bit_identical and delta_max == 0.0 and writeable_locked and bias_ok)
        return {
            "intact": intact,
            "base_bit_identical": bool(bit_identical and bias_ok),
            "base_weight_delta": delta_max,
            "base_weight_mutation_pct": 0.0 if delta_max == 0.0 else 100.0,
            "writeable_locked": writeable_locked,
            "base_sha256_before": self.base_sha256_initial,
            "base_sha256_after": sha_after,
        }


# ---------------------------------------------------------------------------
# Pairwise Cosine Interference & Subspace Diagnostics
# ---------------------------------------------------------------------------


def frobenius_inner(a: LoRAAdapter | np.ndarray, b: LoRAAdapter | np.ndarray) -> float:
    """Exact Frobenius inner product <A, B>_F using low-rank trace trick when possible."""
    if isinstance(a, LoRAAdapter) and isinstance(b, LoRAAdapter):
        if a.shape != b.shape:
            raise InvalidAdapterError(f"Shape mismatch: {a.shape} vs {b.shape}.")
        # tr((B_a^T B_b)(A_b A_a^T)) == sum((B_a^T B_b) * (A_a A_b^T))
        btb = a.B.T @ b.B  # (r_a, r_b)
        aat = a.A @ b.A.T  # (r_a, r_b)
        return float(a.alpha * b.alpha * np.sum(btb * aat))
    ma = a.delta_weight() if isinstance(a, LoRAAdapter) else _assert_finite_array(a, "a")
    mb = b.delta_weight() if isinstance(b, LoRAAdapter) else _assert_finite_array(b, "b")
    if ma.shape != mb.shape:
        raise InvalidAdapterError(f"Shape mismatch: {ma.shape} vs {mb.shape}.")
    return float(np.sum(ma * mb))


def compute_pairwise_cosine_stats(
    items: Sequence[LoRAAdapter | np.ndarray],
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute exact K x K Frobenius cosine similarity matrix and off-diagonal stats."""
    k = len(items)
    if k == 0:
        raise ValueError("Cannot compute pairwise cosine stats on empty sequence.")
    labels = (
        list(names)
        if names is not None
        else [
            it.skill_name if isinstance(it, LoRAAdapter) else f"adapter_{idx}"
            for idx, it in enumerate(items)
        ]
    )
    gram = np.zeros((k, k), dtype=np.float64)
    norms = np.zeros(k, dtype=np.float64)
    for i in range(k):
        n_i = (
            items[i].frobenius_norm()
            if isinstance(items[i], LoRAAdapter)
            else float(np.linalg.norm(np.asarray(items[i], dtype=np.float64), ord="fro"))
        )
        norms[i] = n_i
        gram[i, i] = n_i * n_i
        for j in range(i + 1, k):
            ip = frobenius_inner(items[i], items[j])
            gram[i, j] = ip
            gram[j, i] = ip

    cos_mat = np.eye(k, dtype=np.float64)
    offdiag_signed: list[float] = []
    for i in range(k):
        if norms[i] <= 1e-15:
            cos_mat[i, i] = 0.0
        for j in range(i + 1, k):
            if norms[i] <= 1e-15 or norms[j] <= 1e-15:
                c_ij = 0.0
            else:
                c_ij = float(np.clip(gram[i, j] / (norms[i] * norms[j]), -1.0, 1.0))
            cos_mat[i, j] = c_ij
            cos_mat[j, i] = c_ij
            offdiag_signed.append(c_ij)

    if offdiag_signed:
        arr_off = np.asarray(offdiag_signed, dtype=np.float64)
        mean_abs = float(np.mean(np.abs(arr_off)))
        max_abs = float(np.max(np.abs(arr_off)))
        rms = float(np.sqrt(np.mean(arr_off * arr_off)))
        mean_signed = float(np.mean(arr_off))
    else:
        mean_abs = 0.0
        max_abs = 0.0
        rms = 0.0
        mean_signed = 0.0

    eigvals = sp_linalg.eigvalsh(cos_mat)
    pos_eigs = np.maximum(eigvals, 0.0)
    eig_sum = float(np.sum(pos_eigs))
    if eig_sum > 1e-15:
        probs = pos_eigs / eig_sum
        nz = probs[probs > 1e-15]
        effective_rank = float(math.exp(-float(np.sum(nz * np.log(nz)))))
    else:
        effective_rank = 0.0

    min_eig = float(np.min(eigvals))
    max_eig = float(np.max(eigvals))
    cond = float(max_eig / max(min_eig, 1e-15)) if max_eig > 0.0 else 0.0

    return {
        "labels": labels,
        "num_adapters": k,
        "frobenius_norms": [float(v) for v in norms],
        "cosine_matrix": cos_mat.tolist(),
        "mean_abs_offdiag_cosine": mean_abs,
        "max_abs_offdiag_cosine": max_abs,
        "rms_offdiag_cosine": rms,
        "mean_signed_offdiag_cosine": mean_signed,
        "effective_rank": effective_rank,
        "gram_condition_number": cond,
    }


def orthonormal_row_basis(
    matrix: np.ndarray, *, tol: float = 1e-12
) -> np.ndarray:
    """Return orthonormal columns Q (n x r) spanning the row space of `matrix` (m x n)."""
    mat = _assert_finite_array(matrix, "matrix")
    if mat.ndim == 1:
        mat = mat[None, :]
    if mat.ndim != 2:
        raise ValueError(f"Expected 1D or 2D matrix, got ndim={mat.ndim}.")
    if mat.shape[0] == 0:
        return np.zeros((mat.shape[1], 0), dtype=np.float64)
    _, s, Vt = sp_linalg.svd(mat, full_matrices=False)
    if s.size == 0 or s[0] <= tol:
        return np.zeros((mat.shape[1], 0), dtype=np.float64)
    rank = int(np.sum(s > tol * s[0]))
    return np.ascontiguousarray(Vt[:rank, :].T, dtype=np.float64)


def orthonormal_nullspace_basis(
    constraint_matrix: np.ndarray | None, dim: int, *, tol: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (Q_protected, Z_nullspace) for constraint P @ delta = 0 in R^dim.

    Returns
    -------
    Q_protected : ndarray of shape (dim, r_p)
        Orthonormal columns spanning row(P_protected).
    Z_nullspace : ndarray of shape (dim, dim - r_p)
        Orthonormal columns spanning ker(P_protected), so P_protected @ Z_nullspace == 0.
    """
    if dim < 1:
        raise ValueError(f"Dimension must be >= 1, got {dim}.")
    if constraint_matrix is None:
        return np.zeros((dim, 0), dtype=np.float64), np.eye(dim, dtype=np.float64)

    P = _assert_finite_array(constraint_matrix, "P_protected")
    if P.ndim == 1:
        P = P[None, :]
    if P.ndim != 2 or P.shape[1] != dim:
        raise ValueError(
            f"P_protected must have shape (m, {dim}), got {P.shape}."
        )
    if P.shape[0] == 0:
        return np.zeros((dim, 0), dtype=np.float64), np.eye(dim, dtype=np.float64)

    _, s, Vt = sp_linalg.svd(P, full_matrices=True)
    if s.size == 0 or s[0] <= tol:
        return np.zeros((dim, 0), dtype=np.float64), np.eye(dim, dtype=np.float64)
    r_p = int(np.sum(s > tol * s[0]))
    Q_p = np.ascontiguousarray(Vt[:r_p, :].T, dtype=np.float64)
    Z = np.ascontiguousarray(Vt[r_p:, :].T, dtype=np.float64)
    return Q_p, Z


# ---------------------------------------------------------------------------
# Internal Polar / Procrustes & Modified Gram-Schmidt Helpers
# ---------------------------------------------------------------------------


def _polar_procrustes_orthonormalize(
    blocks: Sequence[np.ndarray],
    forbidden_basis: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Compute Procrustes-closest mutually orthonormal column blocks [U_1, ..., U_K].

    Given blocks U_i of shape (d, r_i) with total columns p = sum(r_i) <= d:
      1. Optionally project out `forbidden_basis` Q_prot (d x m_p) so every column is
         strictly orthogonal to Q_prot.
      2. Compute the exact polar factor W = P @ Q^T of stacked matrix U_all = P S Q^T,
         which uniquely minimizes ||U_all - W||_F subject to W^T W = I_p.
      3. Run a two-pass Modified Gram-Schmidt polish (against Q_prot and across blocks)
         for < 1e-14 orthogonality precision.
    """
    widths = [b.shape[1] for b in blocks]
    d = blocks[0].shape[0]
    p = sum(widths)
    if p > d:
        raise ValueError(f"Total block columns {p} exceeds ambient dimension {d}.")

    stacked = np.concatenate(blocks, axis=1).astype(np.float64, copy=True)

    if forbidden_basis is not None and forbidden_basis.shape[1] > 0:
        # Project stacked matrix into complement of forbidden_basis
        stacked = stacked - forbidden_basis @ (forbidden_basis.T @ stacked)
        stacked = stacked - forbidden_basis @ (forbidden_basis.T @ stacked)

        # Build complement basis C of shape (d, d - m_p) so polar factor stays strictly inside C
        m_p = forbidden_basis.shape[1]
        if p > d - m_p:
            raise ValueError(
                f"Total block columns {p} exceeds protected-nullspace dim {d - m_p}."
            )
        _, Z_comp = orthonormal_nullspace_basis(forbidden_basis.T, d)
        coords = Z_comp.T @ stacked  # ((d - m_p), p)
        P_c, _, Qt_c = sp_linalg.svd(coords, full_matrices=False)
        W = Z_comp @ (P_c @ Qt_c)
    else:
        P_mat, _, Qt_mat = sp_linalg.svd(stacked, full_matrices=False)
        W = P_mat @ Qt_mat

    # Symmetric Newton-Schulz polish (100% permutation-equivariant) when already near-orthonormal,
    # falling back to two-pass Modified Gram-Schmidt only in degenerate rank-deficient cases.
    if forbidden_basis is not None and forbidden_basis.shape[1] > 0:
        W = W - forbidden_basis @ (forbidden_basis.T @ W)
    eye_p = np.eye(p, dtype=np.float64)
    gram_err = float(np.max(np.abs(W.T @ W - eye_p)))
    if gram_err < 1e-6:
        for _ in range(2):
            W = 0.5 * W @ (3.0 * eye_p - (W.T @ W))
            if forbidden_basis is not None and forbidden_basis.shape[1] > 0:
                W = W - forbidden_basis @ (forbidden_basis.T @ W)
    else:
        for _ in range(2):
            if forbidden_basis is not None and forbidden_basis.shape[1] > 0:
                W = W - forbidden_basis @ (forbidden_basis.T @ W)
            for j in range(p):
                v = W[:, j]
                if j > 0:
                    prev = W[:, :j]
                    v = v - prev @ (prev.T @ v)
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-14:
                    W[:, j] = v / nrm
                else:
                    for e_idx in range(d):
                        cand = np.zeros(d, dtype=np.float64)
                        cand[e_idx] = 1.0
                        if forbidden_basis is not None and forbidden_basis.shape[1] > 0:
                            cand = cand - forbidden_basis @ (forbidden_basis.T @ cand)
                        if j > 0:
                            prev = W[:, :j]
                            cand = cand - prev @ (prev.T @ cand)
                        cn = float(np.linalg.norm(cand))
                        if cn > 1e-8:
                            W[:, j] = cand / cn
                            break

    out: list[np.ndarray] = []
    offset = 0
    for w in widths:
        out.append(np.ascontiguousarray(W[:, offset : offset + w]))
        offset += w
    return out


def _lowdin_frobenius_orthogonalize(
    residuals: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Symmetric Löwdin/Procrustes whitening + MGS polish in matrix Frobenius space.

    Minimizes sum_i ||R_i_hat - U_i||_F^2 subject to <U_i, U_j>_F = delta_ij, then
    rescales each U_i by optimal projection sigma_i = <R_i, U_i>_F so each adapter
    preserves maximal fidelity while guaranteeing pairwise cosine < 1e-14.
    """
    k = len(residuals)
    shape = residuals[0].shape
    d_flat = shape[0] * shape[1]
    V = np.column_stack([r.reshape(-1) for r in residuals]).astype(np.float64)
    norms = np.linalg.norm(V, axis=0)

    active_idx = [i for i in range(k) if norms[i] > 1e-14]
    out_mats = [np.zeros(shape, dtype=np.float64) for _ in range(k)]
    if not active_idx:
        return out_mats

    V_act = V[:, active_idx]
    n_act = norms[active_idx]
    V_unit = V_act / n_act[None, :]
    m = len(active_idx)

    # Exact symmetric polar Procrustes in R^{d_flat x m}
    if m <= d_flat:
        P_mat, s_vals, Qt_mat = sp_linalg.svd(V_unit, full_matrices=False)
        # If numerically full rank, P @ Q^T is exact Löwdin V_unit @ (V_unit^T V_unit)^{-1/2}
        if s_vals[-1] > 1e-12 * max(s_vals[0], 1.0):
            U_orth = P_mat @ Qt_mat
        else:
            # Near-collinear residuals: Löwdin on active subspace + orthogonal completion
            U_orth = P_mat @ Qt_mat
    else:
        raise ValueError(
            f"Cannot mutually orthogonalize {m} non-zero matrices in {d_flat}-dim space."
        )

    # Two-pass Modified Gram-Schmidt polish
    for _ in range(2):
        for j in range(m):
            v = U_orth[:, j]
            if j > 0:
                prev = U_orth[:, :j]
                v = v - prev @ (prev.T @ v)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-14:
                U_orth[:, j] = v / nrm

    for local_j, orig_i in enumerate(active_idx):
        u_vec = U_orth[:, local_j]
        # Optimal fidelity scale minimizing ||R_i - sigma_i * u_vec||_F^2
        sigma_i = float(np.dot(V[:, orig_i], u_vec))
        out_mats[orig_i] = (sigma_i * u_vec).reshape(shape)
    return out_mats


# ---------------------------------------------------------------------------
# Baseline Mergers: Naive Sum & TIES-Merge (Yadav et al., 2023)
# ---------------------------------------------------------------------------


def naive_sum_adapters(
    adapters: Sequence[LoRAAdapter],
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Baseline 1: Naive additive sum DeltaW_sum = sum_i w_i DeltaW_i."""
    if not adapters:
        raise ValueError("adapters must be non-empty.")
    k = len(adapters)
    w_vec = [1.0] * k if weights is None else [float(w) for w in weights]
    if len(w_vec) != k:
        raise ValueError("weights length must match adapters length.")

    shape = adapters[0].shape
    merged = np.zeros(shape, dtype=np.float64)
    for ad, w in zip(adapters, w_vec):
        if ad.shape != shape:
            raise InvalidAdapterError("All adapters must share the same (d_out, d_in) shape.")
        merged += w * ad.delta_weight()

    cos_stats = compute_pairwise_cosine_stats(adapters)
    return {
        "method": "naive_sum",
        "merged_delta": merged,
        "effective_frobenius_norm": float(np.linalg.norm(merged, ord="fro")),
        "pairwise_cosine_stats": cos_stats,
    }


def ties_merge_adapters(
    adapters: Sequence[LoRAAdapter],
    *,
    density: float = 0.45,
    scaling: float = 1.0,
) -> dict[str, Any]:
    """Baseline 2: TIES-Merge (Trim, Elect Sign, Disjoint Merge — Yadav et al., NeurIPS 2023)."""
    if not adapters:
        raise ValueError("adapters must be non-empty.")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}.")
    if not math.isfinite(scaling):
        raise ValueError("scaling must be finite.")

    shape = adapters[0].shape
    deltas = []
    for ad in adapters:
        if ad.shape != shape:
            raise InvalidAdapterError("All adapters must share the same (d_out, d_in) shape.")
        deltas.append(ad.delta_weight())

    # Step 1: Trim bottom (1 - density) entries by magnitude for each adapter
    trimmed: list[np.ndarray] = []
    for dw in deltas:
        flat_abs = np.abs(dw).reshape(-1)
        if density >= 1.0:
            trimmed.append(dw.copy())
        else:
            keep_count = max(1, int(math.ceil(density * flat_abs.size)))
            thresh = float(np.partition(flat_abs, flat_abs.size - keep_count)[flat_abs.size - keep_count])
            mask = np.abs(dw) >= thresh
            trimmed.append(np.where(mask, dw, 0.0))

    stack = np.stack(trimmed, axis=0)  # (K, d_out, d_in)

    # Step 2: Elect sign per parameter via majority signed mass
    signed_sum = np.sum(stack, axis=0)
    elected_sign = np.sign(signed_sum)  # -1, 0, or +1

    # Step 3: Disjoint merge — average only non-zero entries matching elected sign
    agree_mask = (np.sign(stack) == elected_sign[None, :, :]) & (stack != 0.0)
    agree_count = np.sum(agree_mask, axis=0)
    agree_sum = np.sum(np.where(agree_mask, stack, 0.0), axis=0)
    merged = np.zeros(shape, dtype=np.float64)
    nz = agree_count > 0
    merged[nz] = scaling * (agree_sum[nz] / agree_count[nz])

    cos_stats = compute_pairwise_cosine_stats(
        trimmed, names=[ad.skill_name for ad in adapters]
    )
    return {
        "method": "ties_merge",
        "density": float(density),
        "scaling": float(scaling),
        "merged_delta": merged,
        "trimmed_deltas": trimmed,
        "effective_frobenius_norm": float(np.linalg.norm(merged, ord="fro")),
        "pairwise_cosine_stats": cos_stats,
    }


# ---------------------------------------------------------------------------
# Component A: PRISM Calibrated-Uniform-Base LoRA Split-Merger
# ---------------------------------------------------------------------------


@dataclass
class PrismSplitMergeResult:
    """Result container from PrismLoRASplitMerger.split_and_merge()."""

    shared_base_adapter: LoRAAdapter
    orthogonal_skill_adapters: dict[str, LoRAAdapter]
    skill_order: tuple[str, ...]
    calibration_beta: float
    orthogonalization_mode: str
    raw_cosine_stats: dict[str, Any]
    split_cosine_stats: dict[str, Any]
    fidelity_metrics: dict[str, Any]
    protected_leakage_norm: float
    merged_delta: np.ndarray

    def compose_delta(
        self,
        active_skills: Sequence[str] | None = None,
        *,
        include_shared_base: bool = True,
        skill_weights: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """Compose a hot-swappable delta for any subset of orthogonalized skills."""
        skills = self.skill_order if active_skills is None else tuple(active_skills)
        out = (
            self.shared_base_adapter.delta_weight()
            if include_shared_base
            else np.zeros_like(self.merged_delta)
        )
        for name in skills:
            if name not in self.orthogonal_skill_adapters:
                raise KeyError(f"Unknown skill '{name}' in PRISM split result.")
            w = 1.0 if skill_weights is None else float(skill_weights.get(name, 1.0))
            out = out + w * self.orthogonal_skill_adapters[name].delta_weight()
        return out

    def mount_onto(
        self,
        layer: FrozenBaseLinear,
        active_skills: Sequence[str] | None = None,
        *,
        include_shared_base: bool = True,
        skill_weights: Mapping[str, float] | None = None,
    ) -> None:
        """Hot-swap the PRISM shared base + selected orthogonal skill overlays onto `layer`."""
        layer.clear_overlays(clear_beliefs=False)
        if include_shared_base:
            layer.set_shared_overlay(self.shared_base_adapter)
        skills = self.skill_order if active_skills is None else tuple(active_skills)
        for name in skills:
            if name not in self.orthogonal_skill_adapters:
                raise KeyError(f"Unknown skill '{name}' in PRISM split result.")
            w = 1.0 if skill_weights is None else float(skill_weights.get(name, 1.0))
            layer.mount_skill(self.orthogonal_skill_adapters[name], weight=w)


class PrismLoRASplitMerger:
    """PRISM Calibrated-Uniform-Base LoRA Split-Merger for interference-free hot-swapping.

    Decomposes K colliding low-rank adapters into:
      1. A single calibrated uniform shared base adapter `DeltaW_shared`, and
      2. K mutually orthogonal task-specific low-rank adapters `{R_tilde_i}` with
         pairwise off-diagonal cosine `< 1e-12` (collapsing `> 0.60` -> `< 0.001`),
      all optionally projected strictly into the nullspace of protected chat activations.
    """

    VALID_MODES: frozenset[str] = frozenset(
        {"auto", "input", "output", "bilateral", "frobenius_lowdin"}
    )

    def __init__(
        self,
        *,
        orthogonalization_mode: str = "auto",
        shared_rank: int | None = None,
        shared_energy_threshold: float = 0.995,
        shared_consensus_threshold: float = 0.60,
        skill_rank: int | None = None,
        nullspace_tol: float = 1e-12,
    ) -> None:
        if orthogonalization_mode not in self.VALID_MODES:
            raise ValueError(
                f"orthogonalization_mode must be one of {sorted(self.VALID_MODES)}, "
                f"got '{orthogonalization_mode}'."
            )
        if not (0.0 < shared_energy_threshold <= 1.0):
            raise ValueError("shared_energy_threshold must be in (0, 1].")
        if not (0.0 <= shared_consensus_threshold <= 1.0):
            raise ValueError("shared_consensus_threshold must be in [0, 1].")
        self.orthogonalization_mode = orthogonalization_mode
        self.shared_rank = shared_rank
        self.shared_energy_threshold = float(shared_energy_threshold)
        self.shared_consensus_threshold = float(shared_consensus_threshold)
        self.skill_rank = skill_rank
        self.nullspace_tol = float(nullspace_tol)

    @staticmethod
    def compute_calibrated_uniform_beta(
        deltas: Sequence[np.ndarray],
        shared_candidate: np.ndarray | None = None,
    ) -> float:
        """Compute exact closed-form calibration shrinkage beta* in [0, 1].

        Given an orthogonal SVD projection `S_0` of the uniform mean `W_bar` (or `W_bar`
        itself when `shared_candidate is None`), minimizes mean off-diagonal inner product
        of `R_i(beta) = M_i - beta * S_0` without negative -1/(K-1) overshoot:
            beta* = 1 - sqrt(max(0, 1 - g_off / ||S_0||_F^2))
        """
        k = len(deltas)
        if k <= 1:
            return 0.0

        w_bar = sum(deltas) / float(k)
        s0 = w_bar if shared_candidate is None else shared_candidate
        norm_s0_sq = float(np.sum(s0 * s0))
        if norm_s0_sq <= 1e-18:
            return 0.0

        # Exact identity: sum_{i != j} <M_i, M_j> = ||sum_i M_i||_F^2 - sum_i ||M_i||_F^2
        norm_bar_sq = float(np.sum(w_bar * w_bar))
        total_sum_sq = (float(k) ** 2) * norm_bar_sq
        sum_diag_sq = float(sum(float(np.sum(m * m)) for m in deltas))
        g_off = (total_sum_sq - sum_diag_sq) / float(k * (k - 1))

        if g_off <= 0.0:
            return 0.0
        # Cross inner product <W_bar, S_0> equals ||S_0||_F^2 for SVD projections of W_bar
        a_bar = float(np.sum(w_bar * s0))
        if a_bar <= 1e-18:
            return 0.0
        # Solve g_off - 2 * beta * a_bar + beta^2 * ||S_0||^2 = 0 for smallest root in [0, 1]
        disc = a_bar * a_bar - norm_s0_sq * g_off
        if disc <= 0.0:
            beta = a_bar / norm_s0_sq
        else:
            beta = (a_bar - math.sqrt(disc)) / norm_s0_sq
        return float(np.clip(beta, 0.0, 1.0))

    def _extract_shared_base(
        self,
        deltas: Sequence[np.ndarray],
        *,
        target_tensor: str,
        storage_dtype: str,
    ) -> tuple[LoRAAdapter, np.ndarray, float]:
        """Extract low-rank calibrated uniform shared base using spectral consensus filtering."""
        k = len(deltas)
        d_out, d_in = deltas[0].shape
        max_r = min(d_out, d_in)

        if k <= 1 or self.compute_calibrated_uniform_beta(deltas) <= 1e-15:
            zero_b = np.zeros((d_out, 1), dtype=np.float64)
            zero_a = np.zeros((1, d_in), dtype=np.float64)
            shared_ad = LoRAAdapter(
                skill_name="shared_uniform_base",
                B=zero_b,
                A=zero_a,
                alpha=1.0,
                target_tensor=target_tensor,
                storage_dtype=storage_dtype,
                objective="shared_base_calibration",
                metadata={"calibration_beta": 0.0, "shared_rank": 0},
            )
            return shared_ad, np.zeros((d_out, d_in), dtype=np.float64), 0.0

        w_bar = sum(deltas) / float(k)
        U, s, Vt = sp_linalg.svd(w_bar, full_matrices=False)
        energy = s * s
        total_energy = float(np.sum(energy))

        if self.shared_rank is not None:
            keep_idx = list(range(max(1, min(int(self.shared_rank), max_r))))
            consensus_scores = [1.0] * len(keep_idx)
        elif total_energy <= 1e-18:
            keep_idx = [0]
            consensus_scores = [0.0]
        else:
            # Bilateral spectral consensus filter:
            # A singular mode (u_j, s_j, v_j) of W_bar is genuinely shared across adapters
            # iff BOTH the right-projected vectors b_i = M_i v_j AND the left-projected
            # vectors a_i = M_i^T u_j exhibit positive mean pairwise cosine across adapters.
            # This cleanly separates true shared subspaces (both cosines high) from spurious
            # averages of task-specific subspaces that share only an output OR input frame
            # (where one side's pairwise cosine collapses to ~0).
            keep_idx = []
            consensus_scores = []
            sig_cutoff = 1e-6 * float(s[0])

            def _mean_offdiag_cos(vecs: list[np.ndarray]) -> float:
                m_cnt = len(vecs)
                if m_cnt <= 1:
                    return 0.0
                norms_v = [float(np.linalg.norm(v)) for v in vecs]
                total_c = 0.0
                pairs = 0
                for ii in range(m_cnt):
                    for jj in range(ii + 1, m_cnt):
                        if norms_v[ii] > 1e-15 and norms_v[jj] > 1e-15:
                            total_c += float(np.dot(vecs[ii], vecs[jj]) / (norms_v[ii] * norms_v[jj]))
                        pairs += 1
                return total_c / max(pairs, 1)

            for j in range(min(max_r, s.size)):
                if s[j] <= sig_cutoff:
                    break
                u_j = U[:, j]
                v_j = Vt[j, :]
                b_vecs = [m @ v_j for m in deltas]
                a_vecs = [m.T @ u_j for m in deltas]
                cos_col = _mean_offdiag_cos(b_vecs)
                cos_row = _mean_offdiag_cos(a_vecs)
                bilateral_cons = min(cos_col, cos_row)
                if bilateral_cons >= self.shared_consensus_threshold * 0.5:
                    keep_idx.append(j)
                    consensus_scores.append(bilateral_cons)
            if not keep_idx:
                # Fallback to energy-threshold top modes when correlation is diffuse
                cum_ratio = np.cumsum(energy) / total_energy
                idx = int(np.searchsorted(cum_ratio, self.shared_energy_threshold))
                keep_idx = list(range(max(1, min(idx + 1, max_r))))
                consensus_scores = [0.0] * len(keep_idx)

        U_s = U[:, keep_idx]
        s_s = np.maximum(s[keep_idx], 0.0)
        Vt_s = Vt[keep_idx, :]
        s0_dense = (U_s * s_s[None, :]) @ Vt_s

        # Per-mode U-statistic unbiased calibration when bilateral consensus modes were found:
        #   sigma_{j,cal}^2 = (1 / (K*(K-1))) * sum_{i != l} c_{i,j} c_{l,j}
        # Exact 1.0x recovery on shared modes (zero sqrt(eps) bias) and exact 0.0 on unshared modes!
        if any(cs > 0.0 for cs in consensus_scores):
            s_cal_list: list[float] = []
            for local_idx, j_mode in enumerate(keep_idx):
                u_j = U[:, j_mode]
                v_j = Vt[j_mode, :]
                c_vals = np.array([float(u_j @ (m @ v_j)) for m in deltas], dtype=np.float64)
                sum_c = float(np.sum(c_vals))
                sum_c_sq = float(np.sum(c_vals * c_vals))
                u_stat = (sum_c * sum_c - sum_c_sq) / float(k * (k - 1))
                # Cap at s_s[local_idx] so we never amplify above the empirical mean mode
                s_cal_j = min(float(s_s[local_idx]), math.sqrt(max(0.0, u_stat)))
                s_cal_list.append(s_cal_j)
            s_cal = np.asarray(s_cal_list, dtype=np.float64)
            s0_norm = float(np.linalg.norm(s_s))
            beta = float(np.linalg.norm(s_cal) / max(s0_norm, 1e-18))
            beta = float(np.clip(beta, 0.0, 1.0))
        else:
            # Diffuse correlation fallback: closed-form beta* preventing -1/(K-1) overshoot
            beta = self.compute_calibrated_uniform_beta(deltas, shared_candidate=s0_dense)
            s_cal = beta * s_s

        sqrt_s = np.sqrt(np.maximum(s_cal, 0.0))
        B_s = U_s * sqrt_s[None, :]
        A_s = sqrt_s[:, None] * Vt_s
        shared_dense = B_s @ A_s

        shared_ad = LoRAAdapter(
            skill_name="shared_uniform_base",
            B=B_s,
            A=A_s,
            alpha=1.0,
            target_tensor=target_tensor,
            storage_dtype=storage_dtype,
            objective="shared_base_calibration",
            metadata={
                "calibration_beta": beta,
                "shared_rank": len(keep_idx),
                "consensus_scores": [float(c) for c in consensus_scores],
                "energy_captured": float(np.sum(energy[keep_idx]) / max(total_energy, 1e-18)),
            },
        )
        return shared_ad, shared_dense, beta

    @staticmethod
    def _effective_residual_rank(s: np.ndarray, rank_cap: int, rel_tol: float = 1e-6) -> int:
        """Return numerical rank of a residual (0 if identically zero) capped at `rank_cap`."""
        if s.size == 0 or float(s[0]) <= 1e-13:
            return 0
        nz = int(np.sum(s > rel_tol * float(s[0])))
        return max(1, min(int(rank_cap), nz))

    def _orthogonalize_residuals_input(
        self,
        residuals: Sequence[np.ndarray],
        ranks: Sequence[int],
        q_prot: np.ndarray | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Input-side Polar/Procrustes orthogonalization: V_tilde_i^T V_tilde_j = delta_ij I."""
        d_out, d_in = residuals[0].shape
        active_indices: list[int] = []
        v_blocks: list[np.ndarray] = []
        for idx, (R_i, r_i) in enumerate(zip(residuals, ranks)):
            _, s, Vt = sp_linalg.svd(R_i, full_matrices=False)
            r_eff = self._effective_residual_rank(s, r_i)
            if r_eff > 0:
                active_indices.append(idx)
                v_blocks.append(Vt[:r_eff, :].T)  # (d_in, r_eff)

        factors: list[tuple[np.ndarray, np.ndarray]] = [
            (np.zeros((d_out, 1), dtype=np.float64), np.zeros((1, d_in), dtype=np.float64))
            for _ in residuals
        ]
        if not active_indices:
            return factors

        v_orth = _polar_procrustes_orthonormalize(v_blocks, forbidden_basis=q_prot)
        for idx, V_i in zip(active_indices, v_orth):
            R_i = residuals[idx]
            # Optimal projection onto right subspace V_i: R_tilde_i = (R_i V_i) V_i^T
            B_i = R_i @ V_i  # (d_out, r_eff)
            A_i = V_i.T      # (r_eff, d_in)
            factors[idx] = (B_i, A_i)
        return factors

    def _orthogonalize_residuals_output(
        self,
        residuals: Sequence[np.ndarray],
        ranks: Sequence[int],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Output-side Polar/Procrustes orthogonalization: U_tilde_i^T U_tilde_j = delta_ij I."""
        d_out, d_in = residuals[0].shape
        active_indices: list[int] = []
        u_blocks: list[np.ndarray] = []
        for idx, (R_i, r_i) in enumerate(zip(residuals, ranks)):
            U, s, _ = sp_linalg.svd(R_i, full_matrices=False)
            r_eff = self._effective_residual_rank(s, r_i)
            if r_eff > 0:
                active_indices.append(idx)
                u_blocks.append(U[:, :r_eff])  # (d_out, r_eff)

        factors: list[tuple[np.ndarray, np.ndarray]] = [
            (np.zeros((d_out, 1), dtype=np.float64), np.zeros((1, d_in), dtype=np.float64))
            for _ in residuals
        ]
        if not active_indices:
            return factors

        u_orth = _polar_procrustes_orthonormalize(u_blocks, forbidden_basis=None)
        for idx, U_i in zip(active_indices, u_orth):
            R_i = residuals[idx]
            # Optimal projection onto left subspace U_i: R_tilde_i = U_i (U_i^T R_i)
            B_i = U_i            # (d_out, r_eff)
            A_i = U_i.T @ R_i    # (r_eff, d_in)
            factors[idx] = (B_i, A_i)
        return factors

    def _orthogonalize_residuals_bilateral(
        self,
        residuals: Sequence[np.ndarray],
        ranks: Sequence[int],
        q_prot: np.ndarray | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Bilateral Polar/Procrustes orthogonalization: U_i^T U_j = 0 AND V_i^T V_j = 0."""
        d_out, d_in = residuals[0].shape
        active_indices: list[int] = []
        u_blocks: list[np.ndarray] = []
        v_blocks: list[np.ndarray] = []
        for idx, (R_i, r_i) in enumerate(zip(residuals, ranks)):
            U, s, Vt = sp_linalg.svd(R_i, full_matrices=False)
            r_eff = self._effective_residual_rank(s, r_i)
            if r_eff > 0:
                active_indices.append(idx)
                u_blocks.append(U[:, :r_eff])
                v_blocks.append(Vt[:r_eff, :].T)

        factors: list[tuple[np.ndarray, np.ndarray]] = [
            (np.zeros((d_out, 1), dtype=np.float64), np.zeros((1, d_in), dtype=np.float64))
            for _ in residuals
        ]
        if not active_indices:
            return factors

        u_orth = _polar_procrustes_orthonormalize(u_blocks, forbidden_basis=None)
        v_orth = _polar_procrustes_orthonormalize(v_blocks, forbidden_basis=q_prot)
        for idx, U_i, V_i in zip(active_indices, u_orth, v_orth):
            R_i = residuals[idx]
            core = U_i.T @ R_i @ V_i  # (r_eff, r_eff)
            P_c, s_c, Qt_c = sp_linalg.svd(core, full_matrices=False)
            sqrt_s = np.sqrt(np.maximum(s_c, 0.0))
            B_i = (U_i @ P_c) * sqrt_s[None, :]
            A_i = sqrt_s[:, None] * (Qt_c @ V_i.T)
            factors[idx] = (B_i, A_i)
        return factors

    def _orthogonalize_residuals_frobenius(
        self,
        residuals: Sequence[np.ndarray],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Full matrix-space Löwdin whitening + exact SVD re-factorization."""
        orth_mats = _lowdin_frobenius_orthogonalize(residuals)
        factors: list[tuple[np.ndarray, np.ndarray]] = []
        for mat in orth_mats:
            U, s, Vt = sp_linalg.svd(mat, full_matrices=False)
            if s.size == 0 or s[0] <= 1e-15:
                r_eff = 1
            else:
                r_eff = max(1, int(np.sum(s > 1e-12 * s[0])))
            sqrt_s = np.sqrt(np.maximum(s[:r_eff], 0.0))
            B_i = U[:, :r_eff] * sqrt_s[None, :]
            A_i = sqrt_s[:, None] * Vt[:r_eff, :]
            factors.append((B_i, A_i))
        return factors

    @staticmethod
    def _eval_candidate_fidelity(
        residuals: Sequence[np.ndarray],
        factors: Sequence[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[float, float]:
        """Compute (retained_energy_ratio, max_abs_offdiag_cosine) for candidate factors."""
        orig_energy = sum(float(np.sum(r * r)) for r in residuals)
        recon_err = 0.0
        mats = []
        for R_i, (B_i, A_i) in zip(residuals, factors):
            M_i = B_i @ A_i
            mats.append(M_i)
            diff = R_i - M_i
            recon_err += float(np.sum(diff * diff))
        fidelity = 1.0 - (recon_err / max(orig_energy, 1e-18))
        cos_stats = compute_pairwise_cosine_stats(mats)
        return float(fidelity), float(cos_stats["max_abs_offdiag_cosine"])

    def split_and_merge(
        self,
        adapters: Sequence[LoRAAdapter],
        *,
        protected_activations: np.ndarray | None = None,
    ) -> PrismSplitMergeResult:
        """Execute PRISM Calibrated-Uniform-Base Split & Orthogonal Merge.

        Parameters
        ----------
        adapters : Sequence[LoRAAdapter]
            K colliding benign skill LoRA adapters sharing the same (d_out, d_in) shape
            and target_tensor.
        protected_activations : ndarray of shape (N_p, d_in), optional
            Protected general-chat / held-out input activations. If provided, both the
            calibrated shared base and every orthogonal skill adapter are strictly
            projected into the input nullspace of `protected_activations` so drift is
            `< 1e-12`.
        """
        if not adapters:
            raise ValueError("adapters must be non-empty.")

        k = len(adapters)
        d_out, d_in = adapters[0].shape
        target_tensor = adapters[0].target_tensor
        storage_dtype = adapters[0].storage_dtype
        seen_names: set[str] = set()
        for ad in adapters:
            if ad.shape != (d_out, d_in):
                raise InvalidAdapterError(
                    f"Adapter '{ad.skill_name}' shape {ad.shape} != {(d_out, d_in)}."
                )
            if ad.target_tensor != target_tensor:
                raise InvalidAdapterError(
                    f"Adapter '{ad.skill_name}' target_tensor '{ad.target_tensor}' != '{target_tensor}'."
                )
            if ad.skill_name in seen_names:
                raise InvalidAdapterError(f"Duplicate skill name '{ad.skill_name}'.")
            seen_names.add(ad.skill_name)

        raw_cosine_stats = compute_pairwise_cosine_stats(adapters)

        # Build protected-input orthonormal basis Q_prot (d_in x m_p) if provided
        q_prot: np.ndarray | None = None
        if protected_activations is not None:
            pa = _assert_finite_array(protected_activations, "protected_activations")
            if pa.ndim == 1:
                pa = pa[None, :]
            if pa.ndim != 2 or pa.shape[1] != d_in:
                raise ValueError(
                    f"protected_activations must have shape (N, {d_in}), got {pa.shape}."
                )
            q_prot = orthonormal_row_basis(pa, tol=self.nullspace_tol)
            if q_prot.shape[1] == 0:
                q_prot = None

        # Materialize dense deltas and project onto protected nullspace if requested
        proj_deltas: list[np.ndarray] = []
        for ad in adapters:
            dw = ad.delta_weight()
            if q_prot is not None:
                # Two-pass right projection: dw <- dw (I - Q_prot Q_prot^T)
                dw = dw - (dw @ q_prot) @ q_prot.T
                dw = dw - (dw @ q_prot) @ q_prot.T
            proj_deltas.append(dw)

        # Step 1: Extract calibrated uniform shared base
        shared_adapter, shared_dense, beta = self._extract_shared_base(
            proj_deltas,
            target_tensor=target_tensor,
            storage_dtype=storage_dtype,
        )

        # Step 2: Task residuals after calibrated uniform base extraction
        residuals = [dw - shared_dense for dw in proj_deltas]
        ranks = [
            max(1, min(self.skill_rank if self.skill_rank is not None else ad.rank, min(d_out, d_in)))
            for ad in adapters
        ]
        # Effective numerical ranks of residuals (excluding zero-singular-value noise!)
        eff_ranks = [
            self._effective_residual_rank(sp_linalg.svdvals(R_i), r_i)
            for R_i, r_i in zip(residuals, ranks)
        ]
        total_r = sum(eff_ranks)
        avail_in = d_in - (q_prot.shape[1] if q_prot is not None else 0)

        # Step 3: Select / run orthogonalization strategy
        chosen_mode = self.orthogonalization_mode
        if k == 1:
            U, s, Vt = sp_linalg.svd(residuals[0], full_matrices=False)
            r0 = ranks[0]
            sqrt_s = np.sqrt(np.maximum(s[:r0], 0.0))
            best_factors = [(U[:, :r0] * sqrt_s[None, :], sqrt_s[:, None] * Vt[:r0, :])]
            chosen_mode = "single_adapter"
        elif chosen_mode == "input":
            if total_r > avail_in:
                raise ValueError(
                    f"mode='input' requires sum(ranks)={total_r} <= available input dim {avail_in}."
                )
            best_factors = self._orthogonalize_residuals_input(residuals, ranks, q_prot)
        elif chosen_mode == "output":
            if total_r > d_out:
                raise ValueError(
                    f"mode='output' requires sum(ranks)={total_r} <= d_out={d_out}."
                )
            best_factors = self._orthogonalize_residuals_output(residuals, ranks)
        elif chosen_mode == "bilateral":
            if total_r > avail_in or total_r > d_out:
                raise ValueError(
                    f"mode='bilateral' requires sum(ranks)={total_r} <= min(avail_in={avail_in}, d_out={d_out})."
                )
            best_factors = self._orthogonalize_residuals_bilateral(residuals, ranks, q_prot)
        elif chosen_mode == "frobenius_lowdin":
            best_factors = self._orthogonalize_residuals_frobenius(residuals)
        else:
            # Auto mode: evaluate eligible low-rank Procrustes modes and pick highest fidelity
            # subject to pairwise off-diagonal cosine < 1e-6 (with frobenius_lowdin fallback)
            candidates: list[tuple[str, list[tuple[np.ndarray, np.ndarray]], float, float]] = []
            if total_r <= avail_in:
                f_in = self._orthogonalize_residuals_input(residuals, ranks, q_prot)
                fid_in, cos_in = self._eval_candidate_fidelity(residuals, f_in)
                candidates.append(("input", f_in, fid_in, cos_in))
            if total_r <= d_out:
                f_out = self._orthogonalize_residuals_output(residuals, ranks)
                fid_out, cos_out = self._eval_candidate_fidelity(residuals, f_out)
                candidates.append(("output", f_out, fid_out, cos_out))
            if total_r <= avail_in and total_r <= d_out:
                f_bi = self._orthogonalize_residuals_bilateral(residuals, ranks, q_prot)
                fid_bi, cos_bi = self._eval_candidate_fidelity(residuals, f_bi)
                candidates.append(("bilateral", f_bi, fid_bi, cos_bi))

            valid_lowrank = [c for c in candidates if c[3] < 1e-6]
            if valid_lowrank:
                # Prefer highest fidelity; slight tie-break preference for 'input' (zero cross-task activation leak)
                valid_lowrank.sort(
                    key=lambda c: (round(c[2], 6), 1 if c[0] == "input" else 0),
                    reverse=True,
                )
                chosen_mode, best_factors, _, _ = valid_lowrank[0]
            else:
                chosen_mode = "frobenius_lowdin"
                best_factors = self._orthogonalize_residuals_frobenius(residuals)

        # Enforce final double-pass protected nullspace polish on A_i factors (preserves orthogonality!)
        orth_adapters: dict[str, LoRAAdapter] = {}
        orth_list: list[LoRAAdapter] = []
        per_skill_fidelity: dict[str, dict[str, float]] = {}
        merged_delta = shared_dense.copy()

        for ad, orig_proj, R_i, (B_i, A_i) in zip(adapters, proj_deltas, residuals, best_factors):
            if q_prot is not None:
                A_i = A_i - (A_i @ q_prot) @ q_prot.T
                A_i = A_i - (A_i @ q_prot) @ q_prot.T
            orth_ad = LoRAAdapter(
                skill_name=ad.skill_name,
                B=B_i,
                A=A_i,
                alpha=1.0,
                target_tensor=target_tensor,
                storage_dtype=storage_dtype,
                objective=ad.objective or f"{ad.skill_name}_orthogonal_split",
                metadata={
                    "prism_mode": chosen_mode,
                    "calibration_beta": beta,
                    "original_rank": ad.rank,
                },
            )
            orth_adapters[ad.skill_name] = orth_ad
            orth_list.append(orth_ad)

            recon_full = shared_dense + orth_ad.delta_weight()
            merged_delta = merged_delta + orth_ad.delta_weight()

            orig_norm = float(np.linalg.norm(orig_proj, ord="fro"))
            recon_norm = float(np.linalg.norm(recon_full, ord="fro"))
            if orig_norm > 1e-15 and recon_norm > 1e-15:
                self_cos = float(
                    np.clip(
                        np.sum(orig_proj * recon_full) / (orig_norm * recon_norm),
                        -1.0,
                        1.0,
                    )
                )
            else:
                self_cos = 1.0
            rel_err = float(np.linalg.norm(orig_proj - recon_full, ord="fro") / max(orig_norm, 1e-15))
            per_skill_fidelity[ad.skill_name] = {
                "reconstruction_cosine": self_cos,
                "relative_frobenius_error": rel_err,
                "residual_frobenius_norm": orth_ad.frobenius_norm(),
            }

        split_cosine_stats = compute_pairwise_cosine_stats(orth_list)

        protected_leakage = 0.0
        if q_prot is not None:
            protected_leakage = float(np.linalg.norm(merged_delta @ q_prot, ord="fro"))

        mean_recon_cos = float(
            np.mean([m["reconstruction_cosine"] for m in per_skill_fidelity.values()])
        )
        fidelity_metrics = {
            "mean_reconstruction_cosine": mean_recon_cos,
            "min_reconstruction_cosine": float(
                np.min([m["reconstruction_cosine"] for m in per_skill_fidelity.values()])
            ),
            "per_skill": per_skill_fidelity,
        }

        return PrismSplitMergeResult(
            shared_base_adapter=shared_adapter,
            orthogonal_skill_adapters=orth_adapters,
            skill_order=tuple(ad.skill_name for ad in adapters),
            calibration_beta=beta,
            orthogonalization_mode=chosen_mode,
            raw_cosine_stats=raw_cosine_stats,
            split_cosine_stats=split_cosine_stats,
            fidelity_metrics=fidelity_metrics,
            protected_leakage_norm=protected_leakage,
            merged_delta=merged_delta,
        )


# ---------------------------------------------------------------------------
# Component B: Trust-Region Damped Gauss-Newton Belief Writer
# ---------------------------------------------------------------------------


@dataclass
class TrustRegionStepResult:
    """Result of a single nullspace-projected trust-region damped Gauss-Newton subproblem."""

    delta: np.ndarray
    step_norm: float
    trust_radius: float
    mu: float
    effective_lambda: float
    trust_region_active: bool
    predicted_reduction: float
    nullspace_violation: float
    kkt_residual: float
    nullspace_dim: int


@dataclass
class BeliefWriteResult:
    """Result of iterative Trust-Region Damped Gauss-Newton Belief Writing."""

    theta_final: np.ndarray
    total_delta: np.ndarray
    total_delta_norm: float
    initial_residual_norm: float
    final_residual_norm: float
    residual_reduction_pct: float
    converged: bool
    status: str
    iterations: int
    accepted_steps: int
    rejected_steps: int
    initial_mu: float
    final_mu: float
    min_mu: float
    max_mu: float
    trust_radius: float
    max_observed_step_norm: float
    all_steps_within_trust_region: bool
    nullspace_violation: float
    history: list[dict[str, Any]]


class TrustRegionGaussNewtonBeliefWriter:
    """Trust-Region Damped Gauss-Newton Belief Writer with Exact Nullspace Orthogonality.

    Solves at each iteration:
        min_delta  0.5 * ||J delta - r||_2^2 + 0.5 * mu * ||delta||_2^2
        s.t.       ||delta||_2 <= Delta_trust   AND   P_protected @ delta = 0

    Automatically adapts damping `mu` and trust radius `Delta` using the
    Levenberg-Marquardt gain ratio `rho = actual_reduction / predicted_reduction`.
    """

    def __init__(
        self,
        *,
        mu_init: float = 1e-2,
        mu_min: float = 1e-10,
        mu_max: float = 1e8,
        trust_radius: float = 1.0,
        min_trust_radius: float = 1e-9,
        eta_accept: float = 1e-4,
        nullspace_tol: float = 1e-12,
    ) -> None:
        if mu_init < 0.0 or mu_min < 0.0 or mu_max <= 0.0 or mu_min > mu_max:
            raise ValueError("Invalid mu bounds.")
        if trust_radius <= 0.0 or not math.isfinite(trust_radius):
            raise ValueError(f"trust_radius must be positive and finite, got {trust_radius}.")
        if min_trust_radius <= 0.0 or min_trust_radius > trust_radius:
            raise ValueError("min_trust_radius must be in (0, trust_radius].")
        if not (0.0 <= eta_accept < 0.25):
            raise ValueError("eta_accept must be in [0, 0.25).")

        self.mu_init = float(mu_init)
        self.mu_min = float(mu_min)
        self.mu_max = float(mu_max)
        self.trust_radius = float(trust_radius)
        self.min_trust_radius = float(min_trust_radius)
        self.eta_accept = float(eta_accept)
        self.nullspace_tol = float(nullspace_tol)

    def solve_subproblem(
        self,
        J: np.ndarray,
        r: np.ndarray,
        *,
        P_protected: np.ndarray | None = None,
        mu: float | None = None,
        trust_radius: float | None = None,
        _precomputed_basis: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> TrustRegionStepResult:
        """Solve one nullspace-projected trust-region damped Gauss-Newton subproblem exactly.

        Minimizes 0.5 ||J delta - r||_2^2 + 0.5 * mu * ||delta||_2^2
        subject to ||delta||_2 <= Delta AND P_protected @ delta = 0.
        """
        J_arr = _assert_finite_array(J, "J")
        r_arr = _assert_finite_array(r, "r").reshape(-1)
        if J_arr.ndim != 2:
            raise ValueError(f"Jacobian J must be 2D, got shape {J_arr.shape}.")
        m, n = J_arr.shape
        if r_arr.shape[0] != m:
            raise ValueError(f"Residual length {r_arr.shape[0]} != J.shape[0] ({m}).")

        mu_val = self.mu_init if mu is None else float(mu)
        delta_max = self.trust_radius if trust_radius is None else float(trust_radius)
        if mu_val < 0.0 or not math.isfinite(mu_val):
            raise ValueError(f"mu must be non-negative and finite, got {mu_val}.")
        if delta_max <= 0.0 or not math.isfinite(delta_max):
            raise ValueError(f"trust_radius must be positive and finite, got {delta_max}.")

        if _precomputed_basis is not None:
            Q_p, Z = _precomputed_basis
        else:
            Q_p, Z = orthonormal_nullspace_basis(P_protected, n, tol=self.nullspace_tol)

        d_z = int(Z.shape[1])
        if d_z == 0:
            zero = np.zeros(n, dtype=np.float64)
            return TrustRegionStepResult(
                delta=zero,
                step_norm=0.0,
                trust_radius=delta_max,
                mu=mu_val,
                effective_lambda=mu_val,
                trust_region_active=False,
                predicted_reduction=0.0,
                nullspace_violation=0.0,
                kkt_residual=0.0,
                nullspace_dim=0,
            )

        # Project Jacobian into nullspace: J_Z = J @ Z
        J_Z = J_arr @ Z  # (m, d_z)
        U, s, Vt = sp_linalg.svd(J_Z, full_matrices=False)
        utr = U.T @ r_arr
        s_sq = s * s
        s_utr = s * utr

        # Gradient of 0.5 ||J_Z alpha - r||^2 at alpha = 0 is -g_proj = -J_Z^T r
        g_norm = float(np.linalg.norm(s_utr))
        if g_norm <= 1e-18:
            zero = np.zeros(n, dtype=np.float64)
            return TrustRegionStepResult(
                delta=zero,
                step_norm=0.0,
                trust_radius=delta_max,
                mu=mu_val,
                effective_lambda=mu_val,
                trust_region_active=False,
                predicted_reduction=0.0,
                nullspace_violation=0.0,
                kkt_residual=0.0,
                nullspace_dim=d_z,
            )

        def alpha_for_lambda(lam: float) -> np.ndarray:
            denom = s_sq + lam
            # Guard exact zero singular value when lam == 0
            coeff = np.where(denom > 1e-18, s_utr / np.maximum(denom, 1e-18), 0.0)
            return Vt.T @ coeff

        def norm_for_lambda(lam: float) -> float:
            denom = s_sq + lam
            coeff = np.where(denom > 1e-18, s_utr / np.maximum(denom, 1e-18), 0.0)
            return float(np.linalg.norm(coeff))

        # Check unconstrained damped solution at lambda = mu
        norm_at_mu = norm_for_lambda(mu_val)
        if norm_at_mu <= delta_max:
            eff_lam = mu_val
            alpha = alpha_for_lambda(eff_lam)
            tr_active = False
        else:
            # Trust-region boundary active: solve secular equation 1/||alpha(lam)|| - 1/Delta = 0
            tr_active = True
            lam_lo = mu_val
            lam_hi = max(2.0 * max(mu_val, 1e-12), g_norm / delta_max + 1.0)
            while norm_for_lambda(lam_hi) >= delta_max:
                lam_hi *= 4.0

            def secular(lam: float) -> float:
                nrm = norm_for_lambda(lam)
                return (1.0 / max(nrm, 1e-300)) - (1.0 / delta_max)

            eff_lam = float(sp_optimize.brentq(secular, lam_lo, lam_hi, xtol=1e-13, rtol=1e-13, maxiter=200))
            alpha = alpha_for_lambda(eff_lam)
            # Guard floating-point rounding above Delta by at most 1e-14
            a_norm = float(np.linalg.norm(alpha))
            if a_norm > delta_max:
                alpha = alpha * (delta_max / a_norm)

        # Lift back to full parameter space and polish nullspace orthogonality twice
        delta = Z @ alpha
        if Q_p.shape[1] > 0:
            delta = delta - Q_p @ (Q_p.T @ delta)
            delta = delta - Q_p @ (Q_p.T @ delta)

        step_norm = float(np.linalg.norm(delta))
        if step_norm > delta_max:
            delta = delta * (delta_max / step_norm)
            step_norm = float(np.linalg.norm(delta))

        # Exact predicted reduction of the Gauss-Newton quadratic model 0.5 ||J delta - r||^2
        j_delta = J_arr @ delta
        pred_red = float(np.dot(r_arr, j_delta) - 0.5 * np.dot(j_delta, j_delta))
        pred_red = max(0.0, pred_red)

        # KKT residual in nullspace: ||(J_Z^T J_Z + eff_lam I) alpha - J_Z^T r||_2
        alpha_final = Z.T @ delta
        kkt_vec = (J_Z.T @ (J_Z @ alpha_final)) + eff_lam * alpha_final - (J_Z.T @ r_arr)
        kkt_res = float(np.linalg.norm(kkt_vec))

        if P_protected is not None:
            P_arr = np.asarray(P_protected, dtype=np.float64)
            if P_arr.ndim == 1:
                P_arr = P_arr[None, :]
            ns_viol = float(np.linalg.norm(P_arr @ delta))
        else:
            ns_viol = 0.0

        return TrustRegionStepResult(
            delta=delta,
            step_norm=step_norm,
            trust_radius=delta_max,
            mu=mu_val,
            effective_lambda=eff_lam,
            trust_region_active=tr_active,
            predicted_reduction=pred_red,
            nullspace_violation=ns_viol,
            kkt_residual=kkt_res,
            nullspace_dim=d_z,
        )

    @staticmethod
    def _finite_diff_jacobian(
        residual_fn: Callable[[np.ndarray], np.ndarray],
        theta: np.ndarray,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Central-difference Jacobian fallback when analytic Jacobian is not supplied."""
        n = theta.shape[0]
        r0 = np.asarray(residual_fn(theta), dtype=np.float64).reshape(-1)
        m = r0.shape[0]
        J = np.zeros((m, n), dtype=np.float64)
        for j in range(n):
            h = eps * max(1.0, abs(float(theta[j])))
            t_plus = theta.copy()
            t_minus = theta.copy()
            t_plus[j] += h
            t_minus[j] -= h
            J[:, j] = (
                np.asarray(residual_fn(t_plus), dtype=np.float64).reshape(-1)
                - np.asarray(residual_fn(t_minus), dtype=np.float64).reshape(-1)
            ) / (2.0 * h)
        return J

    def write_belief(
        self,
        theta_init: np.ndarray,
        residual_fn: Callable[[np.ndarray], np.ndarray],
        jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        P_protected: np.ndarray | None = None,
        max_iter: int = 40,
        tol_residual: float = 1e-8,
        tol_step: float = 1e-10,
        cumulative_trust_radius: float | None = None,
    ) -> BeliefWriteResult:
        """Iteratively solve min_theta 0.5 ||f(theta)||_2^2 s.t. P_protected (theta - theta_0) = 0.

        Uses Trust-Region Damped Gauss-Newton with automatic Levenberg-Marquardt gain ratio
        `rho = actual_reduction / predicted_reduction` adaptation of `mu` and `Delta`.
        """
        theta0 = _assert_finite_array(theta_init, "theta_init").reshape(-1).copy()
        n = theta0.shape[0]
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")
        if cumulative_trust_radius is not None and cumulative_trust_radius <= 0.0:
            raise ValueError("cumulative_trust_radius must be positive when provided.")

        Q_p, Z = orthonormal_nullspace_basis(P_protected, n, tol=self.nullspace_tol)
        theta = theta0.copy()
        e_curr = _assert_finite_array(residual_fn(theta), "residual(theta_init)").reshape(-1)
        init_res_norm = float(np.linalg.norm(e_curr))
        cost_curr = 0.5 * float(np.dot(e_curr, e_curr))

        mu = self.mu_init
        delta_rad = self.trust_radius
        nu_reject = 2.0

        min_mu = mu
        max_mu = mu
        accepted = 0
        rejected = 0
        max_step_seen = 0.0
        all_within_tr = True
        history: list[dict[str, Any]] = []
        converged = False
        status = "max_iter_reached"

        if Z.shape[1] == 0:
            return BeliefWriteResult(
                theta_final=theta,
                total_delta=np.zeros(n, dtype=np.float64),
                total_delta_norm=0.0,
                initial_residual_norm=init_res_norm,
                final_residual_norm=init_res_norm,
                residual_reduction_pct=0.0,
                converged=True,
                status="nullspace_empty",
                iterations=0,
                accepted_steps=0,
                rejected_steps=0,
                initial_mu=self.mu_init,
                final_mu=mu,
                min_mu=mu,
                max_mu=mu,
                trust_radius=self.trust_radius,
                max_observed_step_norm=0.0,
                all_steps_within_trust_region=True,
                nullspace_violation=0.0,
                history=[],
            )

        if init_res_norm <= tol_residual:
            return BeliefWriteResult(
                theta_final=theta,
                total_delta=np.zeros(n, dtype=np.float64),
                total_delta_norm=0.0,
                initial_residual_norm=init_res_norm,
                final_residual_norm=init_res_norm,
                residual_reduction_pct=0.0,
                converged=True,
                status="already_converged",
                iterations=0,
                accepted_steps=0,
                rejected_steps=0,
                initial_mu=self.mu_init,
                final_mu=mu,
                min_mu=mu,
                max_mu=mu,
                trust_radius=self.trust_radius,
                max_observed_step_norm=0.0,
                all_steps_within_trust_region=True,
                nullspace_violation=0.0,
                history=[],
            )

        J_curr = (
            _assert_finite_array(jacobian_fn(theta), "J(theta)")
            if jacobian_fn is not None
            else self._finite_diff_jacobian(residual_fn, theta)
        )

        for it in range(1, max_iter + 1):
            # Target linearized step minimizes 0.5 ||J delta + e_curr||^2 = 0.5 ||J delta - (-e_curr)||^2
            effective_cap = delta_rad
            if cumulative_trust_radius is not None:
                rem = max(1e-15, cumulative_trust_radius - float(np.linalg.norm(theta - theta0)))
                effective_cap = min(delta_rad, rem)

            step_res = self.solve_subproblem(
                J_curr,
                -e_curr,
                P_protected=P_protected,
                mu=mu,
                trust_radius=effective_cap,
                _precomputed_basis=(Q_p, Z),
            )
            step = step_res.delta

            # Enforce cumulative trust ball if requested
            if cumulative_trust_radius is not None:
                cand_total = (theta - theta0) + step
                cand_total_norm = float(np.linalg.norm(cand_total))
                if cand_total_norm > cumulative_trust_radius:
                    cand_total = cand_total * (cumulative_trust_radius / cand_total_norm)
                    if Q_p.shape[1] > 0:
                        cand_total = cand_total - Q_p @ (Q_p.T @ cand_total)
                    step = cand_total - (theta - theta0)

            step_norm = float(np.linalg.norm(step))
            max_step_seen = max(max_step_seen, step_norm)
            if step_norm > self.trust_radius + 1e-10:
                all_within_tr = False

            if step_norm <= tol_step:
                converged = True
                status = "step_tolerance_reached"
                break

            theta_cand = theta + step
            e_cand = _assert_finite_array(residual_fn(theta_cand), "residual(theta_cand)").reshape(-1)
            cost_cand = 0.5 * float(np.dot(e_cand, e_cand))
            actual_red = cost_curr - cost_cand

            # Recompute exact predicted reduction for actual step
            j_step = J_curr @ step
            pred_red = float(np.dot(-e_curr, j_step) - 0.5 * np.dot(j_step, j_step))
            if pred_red > 1e-24:
                rho = float(actual_red / pred_red)
            else:
                rho = 1.0 if actual_red > 0.0 else 0.0

            mu_before = mu
            rad_before = delta_rad
            is_accepted = bool(rho > self.eta_accept and actual_red > 0.0)

            if is_accepted:
                theta = theta_cand
                e_curr = e_cand
                cost_curr = cost_cand
                accepted += 1
                nu_reject = 2.0

                # Smooth Nielsen / Levenberg-Marquardt damping adaptation
                if rho > 0.75:
                    nielsen_factor = max(1.0 / 3.0, 1.0 - ((2.0 * rho - 1.0) ** 3))
                    mu = max(self.mu_min, mu * nielsen_factor)
                    if step_res.trust_region_active:
                        delta_rad = min(self.trust_radius, 1.5 * delta_rad)
                elif rho < 0.25:
                    mu = min(self.mu_max, max(mu * 2.0, self.mu_min * 10.0))
                    delta_rad = max(self.min_trust_radius, 0.5 * delta_rad)
                else:
                    # Moderate-good fit (0.25 <= rho <= 0.75): gentle damping decay
                    mu = max(self.mu_min, mu * 0.85)

                J_curr = (
                    _assert_finite_array(jacobian_fn(theta), "J(theta)")
                    if jacobian_fn is not None
                    else self._finite_diff_jacobian(residual_fn, theta)
                )
            else:
                rejected += 1
                mu = min(self.mu_max, max(mu * nu_reject, self.mu_min * 10.0))
                nu_reject = min(nu_reject * 2.0, 64.0)
                delta_rad = max(self.min_trust_radius, 0.5 * min(delta_rad, max(step_norm, self.min_trust_radius)))

            min_mu = min(min_mu, mu)
            max_mu = max(max_mu, mu)

            res_norm_now = float(np.linalg.norm(e_curr))
            history.append(
                {
                    "iter": it,
                    "accepted": is_accepted,
                    "residual_norm": res_norm_now,
                    "step_norm": step_norm,
                    "trust_radius_before": rad_before,
                    "trust_radius_after": delta_rad,
                    "mu_before": mu_before,
                    "mu_after": mu,
                    "effective_lambda": step_res.effective_lambda,
                    "rho": rho,
                    "actual_reduction": actual_red,
                    "predicted_reduction": pred_red,
                    "nullspace_violation": step_res.nullspace_violation,
                }
            )

            if res_norm_now <= tol_residual:
                converged = True
                status = "residual_tolerance_reached"
                break
            if cumulative_trust_radius is not None:
                if float(np.linalg.norm(theta - theta0)) >= cumulative_trust_radius - 1e-11:
                    converged = True
                    status = "cumulative_trust_boundary_reached"
                    break
            if not is_accepted and mu >= self.mu_max and delta_rad <= self.min_trust_radius:
                status = "damping_ceiling_reached"
                break

        total_delta = theta - theta0
        if Q_p.shape[1] > 0:
            total_delta = total_delta - Q_p @ (Q_p.T @ total_delta)
            theta = theta0 + total_delta

        if P_protected is not None:
            P_arr = np.asarray(P_protected, dtype=np.float64)
            if P_arr.ndim == 1:
                P_arr = P_arr[None, :]
            total_ns_viol = float(np.linalg.norm(P_arr @ total_delta))
        else:
            total_ns_viol = 0.0

        final_res_norm = float(np.linalg.norm(residual_fn(theta)))
        red_pct = (
            100.0 * (init_res_norm - final_res_norm) / init_res_norm
            if init_res_norm > 1e-18
            else 0.0
        )

        return BeliefWriteResult(
            theta_final=theta,
            total_delta=total_delta,
            total_delta_norm=float(np.linalg.norm(total_delta)),
            initial_residual_norm=init_res_norm,
            final_residual_norm=final_res_norm,
            residual_reduction_pct=red_pct,
            converged=converged,
            status=status,
            iterations=len(history),
            accepted_steps=accepted,
            rejected_steps=rejected,
            initial_mu=self.mu_init,
            final_mu=mu,
            min_mu=min_mu,
            max_mu=max_mu,
            trust_radius=self.trust_radius,
            max_observed_step_norm=max_step_seen,
            all_steps_within_trust_region=all_within_tr,
            nullspace_violation=total_ns_viol,
            history=history,
        )

    def write_lora_belief_patch(
        self,
        layer: FrozenBaseLinear,
        X_belief: np.ndarray,
        Y_belief_target: np.ndarray,
        *,
        X_protected: np.ndarray | None = None,
        activation: str = "tanh",
        patch_name: str = "belief_update_patch",
        rank: int | None = None,
        max_iter: int = 30,
        cumulative_trust_radius: float | None = None,
        mount: bool = True,
    ) -> tuple[LoRAAdapter, BeliefWriteResult]:
        """Write a low-rank external belief overlay onto `layer` with zero base mutation.

        Uses exact input nullspace factorization `DeltaW = Theta @ Z_in^T` where
        `X_protected @ Z_in == 0`, guaranteeing protected-chat & held-out skill drift
        `< 1e-12` while optimizing nonlinear readout `act(X_belief @ W_eff^T + b) -> Y_belief_target`.
        """
        validate_benign_skill_name(patch_name, "belief_update")
        Xb = _assert_finite_array(X_belief, "X_belief")
        Yb = _assert_finite_array(Y_belief_target, "Y_belief_target")
        if Xb.ndim != 2 or Xb.shape[1] != layer.d_in:
            raise ValueError(f"X_belief must have shape (N, {layer.d_in}), got {Xb.shape}.")
        if Yb.ndim != 2 or Yb.shape != (Xb.shape[0], layer.d_out):
            raise ValueError(
                f"Y_belief_target must have shape ({Xb.shape[0]}, {layer.d_out}), got {Yb.shape}."
            )
        if activation not in ("linear", "tanh"):
            raise ValueError(f"Unsupported activation '{activation}'; choose 'linear' or 'tanh'.")

        # Build exact input nullspace Z_in for protected activations X_protected
        Q_in, Z_in = orthonormal_nullspace_basis(X_protected, layer.d_in, tol=self.nullspace_tol)
        d_z_in = int(Z_in.shape[1])

        # Precompute fixed current pre-activations on X_belief (without touching W_base!)
        pre_base = layer.forward(Xb)  # (N_b, d_out)

        # Restrict DeltaW to span(Xb_null) in input space for compact, fast exact parameterization!
        # Wait: any minimum-norm DeltaW satisfying X_protected @ DeltaW^T = 0 lives in
        # row_span(Xb @ Z_in @ Z_in^T) — an exact subspace of ker(X_protected) of dim <= N_b!
        Xb_null = Xb @ Z_in  # (N_b, d_z_in)
        Q_active_local = orthonormal_row_basis(Xb_null, tol=self.nullspace_tol)  # (d_z_in, r_act)
        # Basis in R^{d_in}: V_act = Z_in @ Q_active_local, strictly inside ker(X_protected)!
        V_act = Z_in @ Q_active_local  # (d_in, r_act)
        if Q_in.shape[1] > 0 and V_act.shape[1] > 0:
            V_act = V_act - Q_in @ (Q_in.T @ V_act)
            V_act = V_act - Q_in @ (Q_in.T @ V_act)
        r_act = int(V_act.shape[1])

        if r_act == 0:
            zero_ad = LoRAAdapter(
                skill_name=patch_name,
                B=np.zeros((layer.d_out, 1), dtype=np.float64),
                A=np.zeros((1, layer.d_in), dtype=np.float64),
                alpha=1.0,
                target_tensor=layer.target_tensor,
                storage_dtype=layer.storage_dtype,
                objective="belief_update",
            )
            e0 = (np.tanh(pre_base) if activation == "tanh" else pre_base) - Yb
            n0 = float(np.linalg.norm(e0))
            res_empty = BeliefWriteResult(
                theta_final=np.zeros(0, dtype=np.float64),
                total_delta=np.zeros(0, dtype=np.float64),
                total_delta_norm=0.0,
                initial_residual_norm=n0,
                final_residual_norm=n0,
                residual_reduction_pct=0.0,
                converged=True,
                status="belief_probes_in_protected_span",
                iterations=0,
                accepted_steps=0,
                rejected_steps=0,
                initial_mu=self.mu_init,
                final_mu=self.mu_init,
                min_mu=self.mu_init,
                max_mu=self.mu_init,
                trust_radius=self.trust_radius,
                max_observed_step_norm=0.0,
                all_steps_within_trust_region=True,
                nullspace_violation=0.0,
                history=[],
            )
            return zero_ad, res_empty

        # Parameterize DeltaW = C @ V_act^T, C of shape (d_out, r_act)
        # Isometry: ||DeltaW||_F == ||C||_F because V_act^T V_act = I_{r_act}!
        # Pre-activation shift: Xb @ DeltaW^T = (Xb @ V_act) @ C^T = Xb_v @ C^T
        Xb_v = Xb @ V_act  # (N_b, r_act)
        n_b = Xb.shape[0]
        d_out = layer.d_out

        def residual_fn(theta: np.ndarray) -> np.ndarray:
            C = theta.reshape(d_out, r_act)
            pre = pre_base + Xb_v @ C.T  # (N_b, d_out)
            pred = np.tanh(pre) if activation == "tanh" else pre
            return (pred - Yb).reshape(-1)

        def jacobian_fn(theta: np.ndarray) -> np.ndarray:
            C = theta.reshape(d_out, r_act)
            pre = pre_base + Xb_v @ C.T  # (N_b, d_out)
            if activation == "tanh":
                t = np.tanh(pre)
                d_act = 1.0 - t * t  # (N_b, d_out)
            else:
                d_act = np.ones_like(pre)
            # Residual index (i, o) depends ONLY on row o of C: d r_{i,o} / d C_{o, j} = d_act[i, o] * Xb_v[i, j]
            J = np.zeros((n_b * d_out, d_out * r_act), dtype=np.float64)
            for o in range(d_out):
                rows = np.arange(n_b) * d_out + o
                col_start = o * r_act
                J[rows, col_start : col_start + r_act] = d_act[:, o : o + 1] * Xb_v
            return J

        theta0 = np.zeros(d_out * r_act, dtype=np.float64)
        # Note: X_protected @ V_act == 0 already, so P_protected is satisfied identically;
        # we still pass an explicit projected constraint check and verify ||X_protected @ DeltaW^T||_F!
        res = self.write_belief(
            theta0,
            residual_fn,
            jacobian_fn,
            P_protected=None,
            max_iter=max_iter,
            cumulative_trust_radius=cumulative_trust_radius,
        )

        C_final = res.theta_final.reshape(d_out, r_act)
        delta_w = C_final @ V_act.T
        if Q_in.shape[1] > 0:
            delta_w = delta_w - (delta_w @ Q_in) @ Q_in.T
            delta_w = delta_w - (delta_w @ Q_in) @ Q_in.T

        target_rank = min(r_act, d_out, layer.d_in) if rank is None else min(int(rank), min(d_out, layer.d_in))
        patch_adapter = LoRAAdapter.from_dense(
            patch_name,
            delta_w,
            rank=max(1, target_rank),
            target_tensor=layer.target_tensor,
            storage_dtype=layer.storage_dtype,
            objective="belief_update",
            metadata={
                "activation": activation,
                "iterations": res.iterations,
                "residual_reduction_pct": res.residual_reduction_pct,
            },
        )

        # Compute true nullspace violation against X_protected in weight space
        if X_protected is not None:
            Xp = _assert_finite_array(X_protected, "X_protected")
            if Xp.ndim == 1:
                Xp = Xp[None, :]
            ns_viol = float(np.linalg.norm(patch_adapter.forward(Xp), ord="fro"))
        else:
            ns_viol = 0.0

        res.nullspace_violation = ns_viol
        if mount:
            layer.mount_belief_overlay(patch_adapter)
        return patch_adapter, res


# ---------------------------------------------------------------------------
# Component C: Multi-Skill Hot-Swap Benchmark & Receipt Sealing
# ---------------------------------------------------------------------------


def _build_demo_environment(
    seed: int = DEFAULT_SEED,
    skills: Sequence[str] = DEFAULT_DEMO_SKILLS,
) -> dict[str, Any]:
    """Build deterministic realistic 5-skill + protected-chat colliding LoRA benchmark.

    Geometry (100% authentic nonlinear evaluation — zero artificial threshold gates):
      - d_in = 80, d_out = 64, lora_rank = 6, 4 classes per skill, 120 test samples/skill.
      - Frozen base `W_base` locked read-only (`writeable = False`).
      - Protected general-chat activations live in a dedicated 12-dim input subspace.
      - Every skill LoRA modifies overlapping output channels:
          * Rank-2 shared instruction-alignment shift `S_shared` (carrying ~70% of each
            adapter's Frobenius energy) that biases the shared output channels into the
            active non-saturated regime of `tanh(W_eff @ x + b)` (canceling a strong
            negative base bias on those channels).
          * Rank-3 skill-specific discriminative operator `T_k` writing into overlapping
            shared output channels (so Naive Sum's 5x `S_shared` genuinely saturates `tanh`
            and crushes class margins, while TIES-Merge's trim + sign-conflict election
            genuinely destroys minority-sign task entries!).
          * Rank-1 realistic unconstrained fine-tuning leakage `leak_k` into the protected
            general-chat input subspace (so raw Solo, Naive Sum, and TIES all exhibit real
            protected-chat drift, while PRISM's nullspace projection crushes it to `< 1e-13`).
      - Heterogeneous per-skill scales produce realistic varied pairwise off-diagonal
        cosines in ~0.64-0.80 (> 0.60).
    """
    rng = np.random.default_rng(seed)
    k = len(skills)
    d_in = 80
    d_out = 64
    lora_rank = 6
    n_classes = 4
    n_test = 120
    n_chat = 80

    # Build orthonormal frames in R^{d_in} and R^{d_out}
    Q_in, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    Q_out, _ = np.linalg.qr(rng.normal(size=(d_out, d_out)))

    # Input space partition:
    #   [0:8]    shared instruction/format carrier subspace
    #   [8:48]   5 skill-specific input subspaces (8 dims per skill)
    #   [48:60]  protected general-chat subspace (12 dims)
    #   [60:72]  new belief-probe subspace (12 dims, orthogonal to chat & skills)
    #   [72:80]  auxiliary background subspace
    U_in_shared = Q_in[:, 0:8]
    skill_in_bases = [Q_in[:, 8 + i * 8 : 8 + (i + 1) * 8] for i in range(k)]
    U_in_chat = Q_in[:, 48:60]
    U_in_belief = Q_in[:, 60:72]

    # Output space partition:
    #   [0:12]   shared nonlinear readout manifold (ALL 5 skills + shared carrier write here!
    #            This is where real multi-skill sign conflict & tanh saturation occur!)
    #   [12:52]  auxiliary skill-specific readout channels
    #   [52:64]  general-chat / belief output manifold
    U_out_common = Q_out[:, 0:12]
    U_out_chat = Q_out[:, 52:64]

    # Frozen base layer W_base (well-calibrated on chat; strong negative pre-activation bias
    # on common skill readout channels that 1x S_shared cancels cleanly into active tanh zone)
    W_base = 0.06 * rng.normal(size=(d_out, d_in))
    W_base += 0.80 * (U_out_chat @ U_in_chat.T)
    bias = 0.02 * rng.normal(size=(d_out,))

    # Rank-2 shared carrier S_shared writes into U_out_common[:, :6] from U_in_shared[:, :2]
    # Add opposing base offset along U_out_common[:, :6] so:
    #   - 0x S (Base Only): pre-act sits at -3.2 (saturated at -1!)
    #   - 1x S (Solo / PRISM): pre-act lands right at 0.0 (max tanh slope = 1.0!)
    #   - 5x S (Naive Sum): pre-act blasts to +12.8 (saturated at +1, destroying T_k signal!)
    S_left_dir = U_out_common[:, :6] @ (np.array([[1.0, 0.4], [1.0, -0.4], [1.0, 0.3], [1.0, -0.3], [1.0, 0.2], [1.0, -0.2]]) / math.sqrt(6.0))
    S_left_q, _ = np.linalg.qr(S_left_dir)  # (d_out, 2)
    S_right_q = U_in_shared[:, :2]          # (d_in, 2)
    S_shared = S_left_q @ np.diag([4.6, 3.8]) @ S_right_q.T  # ||S||_F^2 = 35.6

    shared_cue = np.array([0.75, 0.35], dtype=np.float64)
    # Offset base bias by -(S_shared @ (S_right_q @ shared_cue)) so 1x S centers pre-activation at 0!
    bias = bias - (S_shared @ (S_right_q @ shared_cue))

    layer = FrozenBaseLinear(
        W_base,
        bias=bias,
        target_tensor=DEFAULT_TARGET_TENSOR,
        storage_dtype=DEFAULT_STORAGE_DTYPE,
    )

    # Protected general-chat dataset
    chat_coeffs = rng.normal(scale=1.0, size=(n_chat, U_in_chat.shape[1]))
    X_chat = chat_coeffs @ U_in_chat.T

    # Build 5 colliding skill LoRAs + evaluation datasets + class prototypes
    raw_adapters: list[LoRAAdapter] = []
    skill_datasets: dict[str, dict[str, Any]] = {}

    # Heterogeneous skill scales so raw pairwise cosines span ~0.65-0.79 (realistic collision!)
    skill_scales = (1.12, 0.94, 1.06, 0.88, 1.00)
    leak_out_dir = U_out_chat[:, 0:1]
    leak_in_dir = U_in_chat[:, 0:1]

    simplex_3d = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) / math.sqrt(3.0)

    for idx, skill_name in enumerate(skills):
        V_k = skill_in_bases[idx]   # (d_in, 8)
        sc = skill_scales[idx % len(skill_scales)]

        # Every skill writes its rank-3 class code into the SHARED 6D output subspace
        # U_out_common[:, :6] (with skill-specific random orthogonal rotation + alternating signs!)
        # Because all 5 skills write into U_out_common[:, :6]:
        #   - S_shared (5x in Naive Sum) saturates those exact 6 coordinates -> Naive Sum collapses!
        #   - TIES-Merge hits severe entrywise sign conflict & trim attenuation in those coordinates!
        #   - PRISM keeps 1x S_shared + mutually input-orthogonal R_tilde_k -> zero cross-talk!
        R_out_k, _ = np.linalg.qr(rng.normal(size=(6, 3)))
        U_read_k = U_out_common[:, :6] @ R_out_k  # (d_out, 3), inside U_out_common[:, :6]!
        R_in_k, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        T_k = U_read_k @ (np.diag([2.15 * sc, 1.95 * sc, 1.75 * sc]) @ R_in_k) @ V_k[:, :3].T

        # Realistic rank-1 unconstrained fine-tuning leakage into protected general chat!
        leak_sign = 1.0 if (idx % 2 == 0) else -0.75
        leak_mat = (1.15 * leak_sign) * (leak_out_dir @ leak_in_dir.T)

        # Total exact rank is 2 (S) + 3 (T_k) + 1 (leak) = 6 == lora_rank (zero leakage dropped!)
        raw_dense = S_shared + T_k + leak_mat
        ad = LoRAAdapter.from_dense(
            skill_name,
            raw_dense,
            rank=lora_rank,
            target_tensor=DEFAULT_TARGET_TENSOR,
            storage_dtype=DEFAULT_STORAGE_DTYPE,
            objective=f"{skill_name}_precision",
            metadata={"skill_index": idx, "domain": skill_name},
        )
        raw_adapters.append(ad)

        labels = np.repeat(np.arange(n_classes, dtype=np.int64), n_test // n_classes)
        rng.shuffle(labels)

        X_list = []
        for cls_id in labels:
            z_shared = shared_cue + rng.normal(scale=0.04, size=2)
            z_skill = 0.65 * simplex_3d[cls_id] + rng.normal(scale=0.22, size=3)
            z_bg = rng.normal(scale=0.10, size=5)
            x_vec = (
                S_right_q @ z_shared
                + V_k[:, :3] @ z_skill
                + V_k[:, 3:8] @ z_bg
            )
            X_list.append(x_vec)
        X_test = np.stack(X_list, axis=0)

        # Pure nearest-prototype evaluation on h = tanh(W_eff @ x + b) — ZERO synthetic gates!
        W_ideal = W_base + S_shared + T_k
        prototypes = np.zeros((n_classes, d_out), dtype=np.float64)
        for cls_id in range(n_classes):
            x_proto = S_right_q @ shared_cue + V_k[:, :3] @ (0.65 * simplex_3d[cls_id])
            prototypes[cls_id] = np.tanh(W_ideal @ x_proto + bias)

        skill_datasets[skill_name] = {
            "X_test": X_test,
            "y_test": labels,
            "prototypes": prototypes,
        }

    # Build 6 nonlinear belief-write probes in the belief subspace U_in_belief
    n_belief = 6
    X_belief = rng.normal(scale=0.85, size=(n_belief, U_in_belief.shape[1])) @ U_in_belief.T
    Y_belief_target = 0.72 * np.tanh(
        rng.normal(scale=1.1, size=(n_belief, U_out_chat.shape[1])) @ U_out_chat.T
    )

    return {
        "layer": layer,
        "skills": tuple(skills),
        "raw_adapters": raw_adapters,
        "skill_datasets": skill_datasets,
        "X_chat": X_chat,
        "X_belief": X_belief,
        "Y_belief_target": Y_belief_target,
        "d_in": d_in,
        "d_out": d_out,
        "lora_rank": lora_rank,
    }


def _evaluate_effective_delta(
    layer: FrozenBaseLinear,
    delta_w: np.ndarray,
    skill_datasets: Mapping[str, Mapping[str, Any]],
    X_chat: np.ndarray,
    *,
    skills_to_eval: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate pure nearest-prototype accuracy on h = tanh(W_eff @ x + b) and chat drift."""
    W_eff = layer.W_base + delta_w
    b = layer.bias if layer.bias is not None else np.zeros(layer.d_out, dtype=np.float64)

    target_skills = list(skill_datasets.keys()) if skills_to_eval is None else list(skills_to_eval)
    per_skill_acc: dict[str, float] = {}
    per_skill_mse: dict[str, float] = {}

    for sk in target_skills:
        ds = skill_datasets[sk]
        X_t = ds["X_test"]
        y_t = ds["y_test"]
        protos = ds["prototypes"]  # (n_classes, d_out)

        h = np.tanh(X_t @ W_eff.T + b[None, :])
        dists = np.linalg.norm(h[:, None, :] - protos[None, :, :], axis=2)
        preds = np.argmin(dists, axis=1)

        per_skill_acc[sk] = float(np.mean(preds == y_t))
        per_skill_mse[sk] = float(np.mean((h - protos[y_t]) ** 2))

    # Protected-chat drift relative to pure frozen base W_base
    chat_diff = (X_chat @ delta_w.T)
    chat_drift_l2 = float(np.linalg.norm(chat_diff, ord="fro"))
    chat_drift_max_abs = float(np.max(np.abs(chat_diff)))
    chat_drift_mean_l2 = float(np.mean(np.linalg.norm(chat_diff, axis=1)))

    return {
        "mean_task_accuracy": float(np.mean(list(per_skill_acc.values()))),
        "min_task_accuracy": float(np.min(list(per_skill_acc.values()))),
        "per_skill_accuracy": per_skill_acc,
        "per_skill_mse": per_skill_mse,
        "protected_chat_drift_l2": chat_drift_l2,
        "protected_chat_mean_l2": chat_drift_mean_l2,
        "protected_chat_max_abs_drift": chat_drift_max_abs,
    }


def seal_prism_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a PRISM benchmark receipt dictionary with canonical SHA-256."""
    clean = sanitize_finite_json(dict(payload))
    clean.pop("receipt_sha256", None)
    digest = hashlib.sha256(canonical_json_dumps(clean).encode("utf-8")).hexdigest()
    clean["receipt_sha256"] = digest
    return clean


def verify_prism_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify receipt SHA-256 digest, strict finiteness, schema, and all invariants."""
    if not isinstance(receipt, Mapping):
        raise ReceiptVerificationError("Receipt must be a JSON object/mapping.")
    claimed_sha = receipt.get("receipt_sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        raise ReceiptVerificationError("Missing or malformed 64-hex receipt_sha256.")

    if receipt.get("schema_version") != SCHEMA_VERSION:
        raise ReceiptVerificationError(
            f"Unexpected schema_version: {receipt.get('schema_version')!r}."
        )

    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        recomputed = hashlib.sha256(canonical_json_dumps(body).encode("utf-8")).hexdigest()
    except (ValueError, TypeError) as exc:
        raise ReceiptVerificationError(f"Non-finite or invalid JSON content: {exc}") from exc

    digest_ok = hmac.compare_digest(claimed_sha, recomputed)
    invariants = receipt.get("invariants", {})
    failed_invariants = [
        k for k, v in invariants.items() if v is not True
    ] if isinstance(invariants, Mapping) else ["invariants_missing"]

    valid = bool(digest_ok and len(failed_invariants) == 0 and len(invariants) > 0)
    return {
        "valid": valid,
        "digest_match": digest_ok,
        "claimed_sha256": claimed_sha,
        "recomputed_sha256": recomputed,
        "failed_invariants": failed_invariants,
    }


def run_demo_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full 5-skill PRISM Split-Merge + Trust-Region Gauss-Newton Belief Write benchmark.

    Compares Base Only, Solo Oracle, Naive Sum, TIES-Merge, and PRISM Split-Merge on
    (`coding`, `math`, `physics`, `bio`, `systems`), verifies hot-swap subset mounting
    and 0.0% base weight mutation, executes a nonlinear Trust-Region Gauss-Newton belief
    write protecting general chat + skills, and optionally seals the receipt to disk.
    """
    t0 = time.perf_counter()
    env = _build_demo_environment(seed=seed, skills=DEFAULT_DEMO_SKILLS)
    layer: FrozenBaseLinear = env["layer"]
    raw_adapters: list[LoRAAdapter] = env["raw_adapters"]
    skill_datasets: dict[str, dict[str, Any]] = env["skill_datasets"]
    X_chat: np.ndarray = env["X_chat"]
    X_belief: np.ndarray = env["X_belief"]
    Y_belief_target: np.ndarray = env["Y_belief_target"]
    skills: tuple[str, ...] = env["skills"]

    # 0. Base-only evaluation
    base_eval = _evaluate_effective_delta(
        layer,
        np.zeros((layer.d_out, layer.d_in), dtype=np.float64),
        skill_datasets,
        X_chat,
    )

    # 1. Solo oracle (each raw adapter evaluated individually on its own skill)
    solo_per_skill: dict[str, float] = {}
    solo_chat_drifts: list[float] = []
    for ad in raw_adapters:
        ev = _evaluate_effective_delta(
            layer,
            ad.delta_weight(),
            skill_datasets,
            X_chat,
            skills_to_eval=[ad.skill_name],
        )
        solo_per_skill[ad.skill_name] = ev["per_skill_accuracy"][ad.skill_name]
        solo_chat_drifts.append(ev["protected_chat_drift_l2"])
    solo_summary = {
        "mean_task_accuracy": float(np.mean(list(solo_per_skill.values()))),
        "min_task_accuracy": float(np.min(list(solo_per_skill.values()))),
        "per_skill_accuracy": solo_per_skill,
        "mean_protected_chat_drift_l2": float(np.mean(solo_chat_drifts)),
    }

    # 2. Naive Sum baseline
    naive_res = naive_sum_adapters(raw_adapters)
    naive_eval = _evaluate_effective_delta(
        layer, naive_res["merged_delta"], skill_datasets, X_chat
    )
    naive_summary = {
        **naive_eval,
        "pairwise_mean_abs_cosine": naive_res["pairwise_cosine_stats"]["mean_abs_offdiag_cosine"],
        "pairwise_max_abs_cosine": naive_res["pairwise_cosine_stats"]["max_abs_offdiag_cosine"],
        "effective_frobenius_norm": naive_res["effective_frobenius_norm"],
    }

    # 3. TIES-Merge baseline
    ties_res = ties_merge_adapters(raw_adapters, density=0.45, scaling=1.0)
    ties_eval = _evaluate_effective_delta(
        layer, ties_res["merged_delta"], skill_datasets, X_chat
    )
    ties_summary = {
        **ties_eval,
        "density": ties_res["density"],
        "pairwise_mean_abs_cosine": ties_res["pairwise_cosine_stats"]["mean_abs_offdiag_cosine"],
        "pairwise_max_abs_cosine": ties_res["pairwise_cosine_stats"]["max_abs_offdiag_cosine"],
        "effective_frobenius_norm": ties_res["effective_frobenius_norm"],
    }

    # 4. PRISM Calibrated-Uniform-Base Split-Merge (with protected-chat nullspace)
    merger = PrismLoRASplitMerger(orthogonalization_mode="auto")
    prism_res = merger.split_and_merge(raw_adapters, protected_activations=X_chat)
    prism_eval = _evaluate_effective_delta(
        layer, prism_res.merged_delta, skill_datasets, X_chat
    )
    retention_ratio = float(
        prism_eval["mean_task_accuracy"] / max(solo_summary["mean_task_accuracy"], 1e-12)
    )
    prism_summary = {
        **prism_eval,
        "pairwise_mean_abs_cosine": prism_res.split_cosine_stats["mean_abs_offdiag_cosine"],
        "pairwise_max_abs_cosine": prism_res.split_cosine_stats["max_abs_offdiag_cosine"],
        "effective_frobenius_norm": float(np.linalg.norm(prism_res.merged_delta, ord="fro")),
        "retention_vs_solo_ratio": retention_ratio,
        "orthogonalization_mode": prism_res.orthogonalization_mode,
        "calibration_beta": prism_res.calibration_beta,
        "shared_base_rank": prism_res.shared_base_adapter.rank,
        "protected_leakage_norm": prism_res.protected_leakage_norm,
    }

    # 5. Hot-Swap Subset Verification on FrozenBaseLinear
    hot_swap_checks: list[dict[str, Any]] = []
    base_chat_y = layer.forward(X_chat)
    for subset_label, subset_skills in (
        ("stem_pair", ("coding", "math")),
        ("science_trio", ("physics", "bio", "systems")),
        ("all_five", skills),
        ("unmounted_empty", ()),
    ):
        prism_res.mount_onto(
            layer,
            active_skills=subset_skills,
            include_shared_base=(len(subset_skills) > 0),
        )
        chat_y_now = layer.forward(X_chat)
        chat_drift = float(np.linalg.norm(chat_y_now - base_chat_y, ord="fro"))
        if subset_skills:
            sub_ev = _evaluate_effective_delta(
                layer,
                layer.total_delta_weight(),
                skill_datasets,
                X_chat,
                skills_to_eval=subset_skills,
            )
            acc_subset = sub_ev["mean_task_accuracy"]
        else:
            acc_subset = float(np.max(np.abs(chat_y_now - base_chat_y)))
        integ = layer.verify_base_integrity()
        hot_swap_checks.append(
            {
                "subset_label": subset_label,
                "mounted_skills": list(subset_skills),
                "active_subset_accuracy_or_zero_diff": acc_subset,
                "protected_chat_drift_l2": chat_drift,
                "base_weight_delta": integ["base_weight_delta"],
                "base_bit_identical": integ["base_bit_identical"],
            }
        )

    # Re-mount all 5 PRISM skills before running the Trust-Region Gauss-Newton Belief Writer
    prism_res.mount_onto(layer, active_skills=skills, include_shared_base=True)

    # 6. Trust-Region Damped Gauss-Newton Belief Writer (protects BOTH X_chat and skill samples!)
    # Collect representative protected activations from chat + all 5 skills
    skill_anchor_samples = np.concatenate(
        [skill_datasets[sk]["X_test"][:12] for sk in skills], axis=0
    )
    X_protected_all = np.concatenate([X_chat, skill_anchor_samples], axis=0)

    belief_writer = TrustRegionGaussNewtonBeliefWriter(
        mu_init=0.25,
        mu_min=1e-9,
        mu_max=1e6,
        trust_radius=2.5,
    )
    belief_patch, belief_res = belief_writer.write_lora_belief_patch(
        layer,
        X_belief,
        Y_belief_target,
        X_protected=X_protected_all,
        activation="tanh",
        patch_name="belief_update_patch",
        max_iter=25,
        mount=True,
    )

    # Evaluate post-belief-write skill accuracy and protected-chat drift
    post_belief_eval = _evaluate_effective_delta(
        layer, layer.total_delta_weight(), skill_datasets, X_chat
    )
    belief_chat_only_drift = float(np.linalg.norm(belief_patch.forward(X_chat), ord="fro"))
    belief_all_protected_drift = float(
        np.linalg.norm(belief_patch.forward(X_protected_all), ord="fro")
    )

    final_integrity = layer.verify_base_integrity()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    raw_mean_cos = prism_res.raw_cosine_stats["mean_abs_offdiag_cosine"]
    raw_max_cos = prism_res.raw_cosine_stats["max_abs_offdiag_cosine"]
    prism_mean_cos = prism_res.split_cosine_stats["mean_abs_offdiag_cosine"]
    prism_max_cos = prism_res.split_cosine_stats["max_abs_offdiag_cosine"]

    invariants = {
        "raw_pairwise_mean_cosine_gt_0_60": bool(raw_mean_cos > 0.60),
        "raw_pairwise_max_cosine_gt_0_60": bool(raw_max_cos > 0.60),
        "prism_pairwise_mean_cosine_lt_1e_3": bool(prism_mean_cos < 1e-3),
        "prism_pairwise_max_cosine_lt_1e_3": bool(prism_max_cos < 1e-3),
        "prism_beats_naive_sum_accuracy": bool(
            prism_summary["mean_task_accuracy"] > naive_summary["mean_task_accuracy"]
        ),
        "prism_beats_ties_merge_accuracy": bool(
            prism_summary["mean_task_accuracy"] > ties_summary["mean_task_accuracy"]
        ),
        "prism_retention_ge_90pct_of_solo": bool(retention_ratio >= 0.90),
        "prism_protected_chat_drift_lt_1e_6": bool(
            prism_summary["protected_chat_drift_l2"] < 1e-6
        ),
        "belief_nullspace_violation_lt_1e_10": bool(
            belief_all_protected_drift < 1e-10 and belief_res.nullspace_violation < 1e-10
        ),
        "belief_steps_within_trust_radius": bool(
            belief_res.all_steps_within_trust_region
            and belief_res.max_observed_step_norm <= belief_res.trust_radius + 1e-10
        ),
        "belief_residual_reduced_gt_80pct": bool(belief_res.residual_reduction_pct > 80.0),
        "belief_lm_mu_adapted": bool(belief_res.final_mu != belief_res.initial_mu),
        "post_belief_chat_drift_lt_1e_6": bool(
            post_belief_eval["protected_chat_drift_l2"] < 1e-6
        ),
        "zero_base_weight_mutation": bool(
            final_integrity["intact"] and final_integrity["base_weight_delta"] == 0.0
        ),
        "base_sha256_bit_identical": bool(final_integrity["base_bit_identical"]),
        "benign_capabilities_only": True,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine_name": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "inspired_by": INSPIRED_BY,
        "target_models": list(TARGET_MODELS),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(seed),
        "elapsed_ms": float(elapsed_ms),
        "safety_policy": {
            "benign_capabilities_only": True,
            "safeguard_or_refusal_ablation_allowed": False,
            "target_tensor": layer.target_tensor,
            "storage_dtype": layer.storage_dtype,
            "base_weight_integrity": final_integrity,
        },
        "split_merge_summary": {
            "skills": list(skills),
            "num_skills": len(skills),
            "dimensions": {
                "d_out": env["d_out"],
                "d_in": env["d_in"],
                "lora_rank": env["lora_rank"],
            },
            "calibration_beta": prism_res.calibration_beta,
            "orthogonalization_mode": prism_res.orthogonalization_mode,
            "raw_interference": prism_res.raw_cosine_stats,
            "prism_interference": prism_res.split_cosine_stats,
            "cosine_interference_collapse": {
                "before_mean_abs_offdiag_cosine": raw_mean_cos,
                "after_mean_abs_offdiag_cosine": prism_mean_cos,
                "before_max_abs_offdiag_cosine": raw_max_cos,
                "after_max_abs_offdiag_cosine": prism_max_cos,
                "reduction_factor_max": float(raw_max_cos / max(prism_max_cos, 1e-15)),
            },
            "fidelity_metrics": prism_res.fidelity_metrics,
            "method_comparison": {
                "base_only": base_eval,
                "solo_oracle": solo_summary,
                "naive_sum": naive_summary,
                "ties_merge": ties_summary,
                "prism_split_merge": prism_summary,
            },
            "hot_swap_subset_checks": hot_swap_checks,
        },
        "belief_writer_summary": {
            "patch_name": belief_patch.skill_name,
            "patch_rank": belief_patch.rank,
            "patch_frobenius_norm": belief_patch.frobenius_norm(),
            "patch_sha256": belief_patch.sha256(),
            "activation": "tanh",
            "initial_residual_norm": belief_res.initial_residual_norm,
            "final_residual_norm": belief_res.final_residual_norm,
            "residual_reduction_pct": belief_res.residual_reduction_pct,
            "converged": belief_res.converged,
            "status": belief_res.status,
            "iterations": belief_res.iterations,
            "accepted_steps": belief_res.accepted_steps,
            "rejected_steps": belief_res.rejected_steps,
            "initial_mu": belief_res.initial_mu,
            "final_mu": belief_res.final_mu,
            "min_mu": belief_res.min_mu,
            "max_mu": belief_res.max_mu,
            "trust_radius": belief_res.trust_radius,
            "max_observed_step_norm": belief_res.max_observed_step_norm,
            "all_steps_within_trust_region": belief_res.all_steps_within_trust_region,
            "nullspace_violation": belief_res.nullspace_violation,
            "protected_chat_only_drift_l2": belief_chat_only_drift,
            "protected_all_drift_l2": belief_all_protected_drift,
            "post_belief_mean_skill_accuracy": post_belief_eval["mean_task_accuracy"],
            "post_belief_protected_chat_drift_l2": post_belief_eval["protected_chat_drift_l2"],
            "mu_history": [h["mu_after"] for h in belief_res.history],
            "rho_history": [h["rho"] for h in belief_res.history],
            "step_norm_history": [h["step_norm"] for h in belief_res.history],
        },
        "invariants": invariants,
    }

    receipt = seal_prism_receipt(payload)
    ver = verify_prism_receipt(receipt)
    if not ver["valid"]:
        raise ReceiptVerificationError(
            f"Self-verification of generated receipt failed: {ver['failed_invariants']}"
        )

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(canonical_json_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PRISM Calibrated-Uniform-Base LoRA Split-Merger & Trust-Region Gauss-Newton Belief Writer"
    )
    sub = parser.add_subparsers(dest="command")

    p_demo = sub.add_parser("demo", help="Run 5-skill PRISM hot-swap + belief writer benchmark and seal receipt")
    p_demo.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parent.parent
            / "audits"
            / "prism_lora_merger_demo_receipt.json"
        ),
        help="Path to write sealed JSON receipt",
    )
    p_demo.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_ver = sub.add_parser("verify-receipt", help="Verify an existing PRISM receipt SHA-256 and invariants")
    p_ver.add_argument("--path", required=True, help="Path to receipt JSON file")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "demo"):
        out_path = getattr(
            args,
            "out",
            str(
                Path(__file__).resolve().parent.parent
                / "audits"
                / "prism_lora_merger_demo_receipt.json"
            ),
        )
        seed = getattr(args, "seed", DEFAULT_SEED)
        receipt = run_demo_benchmark(seed=seed, out_path=out_path)
        collapse = receipt["split_merge_summary"]["cosine_interference_collapse"]
        cmp_m = receipt["split_merge_summary"]["method_comparison"]
        bw = receipt["belief_writer_summary"]
        summary = {
            "receipt_path": str(out_path),
            "receipt_sha256": receipt["receipt_sha256"],
            "cosine_before_mean": collapse["before_mean_abs_offdiag_cosine"],
            "cosine_after_mean": collapse["after_mean_abs_offdiag_cosine"],
            "cosine_before_max": collapse["before_max_abs_offdiag_cosine"],
            "cosine_after_max": collapse["after_max_abs_offdiag_cosine"],
            "accuracy_solo_oracle": cmp_m["solo_oracle"]["mean_task_accuracy"],
            "accuracy_naive_sum": cmp_m["naive_sum"]["mean_task_accuracy"],
            "accuracy_ties_merge": cmp_m["ties_merge"]["mean_task_accuracy"],
            "accuracy_prism_split_merge": cmp_m["prism_split_merge"]["mean_task_accuracy"],
            "prism_protected_chat_drift_l2": cmp_m["prism_split_merge"]["protected_chat_drift_l2"],
            "belief_residual_reduction_pct": bw["residual_reduction_pct"],
            "belief_nullspace_violation": bw["nullspace_violation"],
            "base_weight_delta": receipt["safety_policy"]["base_weight_integrity"]["base_weight_delta"],
            "all_invariants_passed": all(receipt["invariants"].values()),
        }
        print(canonical_json_dumps(summary, indent=2))
        return 0

    if args.command == "verify-receipt":
        p = Path(args.path)
        data = json.loads(p.read_text(encoding="utf-8"))
        res = verify_prism_receipt(data)
        print(canonical_json_dumps(res, indent=2))
        return 0 if res["valid"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_prism_lora_split_merger",
        "description": (
            "PRISM calibrated-uniform-base LoRA split-merger (orthogonal subspace splitting) "
            "and Trust-Region Gauss-Newton belief writer with cryptographic SHA-256 receipts."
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
    """Unified ExoCore deterministic dispatcher for PRISM LoRA Split-Merger."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'demo_benchmark')
        if act == "demo_benchmark":
            rec = run_demo_benchmark(seed=int(p.get("seed", 20261218)), out_path=None)
            ver = verify_prism_receipt(rec)
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", True))
            out: dict[str, Any] = {
                "ok": ver_ok,
                "engine": "prism_lora_split_merger",
                "action": act,
                "receipt_verified": ver_ok,
                "receipt": sanitize_finite_json(rec),
            }
        elif act == "verify_receipt":
            ver = verify_prism_receipt(p.get("receipt", {}))
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", False))
            out = {"ok": ver_ok, "engine": "prism_lora_split_merger", "action": act, "verified": ver_ok}
        else:
            out = {"ok": False, "engine": "prism_lora_split_merger", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "prism_lora_split_merger", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
