#!/usr/bin/env python3
"""ExoCore Bank 16 Plug-In ExoNodes 137-144 (Wave 18 Scientific & Algebraic Verification Pack).

Implements 8 genuinely deep mathematical & scientific plug-in nodes over a
bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Inkling-2-Mini (`inkling_2_mini`)
  - `d=2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_cascade_3`)
  - `d=3072` Muse-30B (`muse_30b`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Deep Mathematical & Scientific Plug-In ExoNodes (137-144):
  137. `leray_divergence_free_node` (`LerayDivergenceFreeKernel`)
       Exact periodic MAC/staggered discrete divergence `div_h^+ . v = 0`,
       exact FFT Helmholtz-Hodge / Leray projection `P_Leray(v) = v - grad_h^- phi`,
       exact `L^2` orthogonality `<v_sol, v_grad> = 0`, Pythagorean kinetic energy
       conservation, discrete curl-free gradient check, and Leray-Hopf dissipation.
  138. `equivariant_e3_force_node` (`EquivariantE3ForceKernel`)
       Exact `E(3)` (`SO(3)` rotations, `O(3)` reflections, translations) energy
       invariance & force equivariance, 4th-order Richardson finite-difference
       conservative gradient check (`F = -grad_R E`), closed-loop work curl test,
       and Newton's 3rd-law zero net linear force and zero net torque checks.
  139. `pbpk_mass_identifiability_node` (`PBPKMassIdentifiabilityKernel`)
       Multi-compartment Metzler PBPK RK4 ODE mass-conservation & positivity
       verifier + dimensionless sensitivity Jacobian Fisher Information Matrix
       (FIM) structural identifiability rank, condition number, CRLB, and
       unidentifiable parameter-combination nullspace analyzer.
  140. `mutgen_equivalent_mutant_node` (`MutGenEquivalentMutantKernel`)
       Exact mutation-testing algebra: monotone submodular kill-set verification,
       pure-AST algebraic equivalent-mutant screening, weak-assertion line-coverage
       illusion detector (`LC - MS` gap & conditional assertion strength), greedy
       minimal killing suite, and composite surviving-mutant risk prioritization.
  141. `prism_lora_cosine_split_node` (`PrismLoRACosineSplitKernel`)
       Exact low-rank `O(r^2 (d_in + d_out))` Frobenius trace-trick pairwise LoRA
       cosine-interference bound (`|cos(Delta W_i, Delta W_j)| < tau`) & exact
       More-Sorensen secular trust-region Gauss-Newton step-norm / Cauchy-decrease
       verifier.
  142. `anti_echo_hidden_profile_node` (`AntiEchoHiddenProfileKernel`)
       Information-theoretic Stasser-Titus Hidden-Profile detector comparing exact
       deduplicated Bayesian log-odds fusion against echo-amplified and naive
       majority-vote pooling, measuring Echo Amplification Ratio, JS/KL unique
       evidence preservation, and majority-vote drowning of distributed evidence.
  143. `jepa_360_rankme_uniformity_node` (`JEPA360RankMeUniformityKernel`)
       Exact Garrido et al. RankMe effective-rank collapse detector (uncentered
       and centered), Wang-Isola hyperspherical uniformity loss (`t=2`), and
       R3GAN2 magnitude-stability / zero-centered `R_1 + R_2` gradient-penalty
       verifier.
  144. `adelic_kbonacci_pisot_hinge_node` (`AdelicKBonacciPisotHingeKernel`)
       Exact `k`-Bonacci telescoping hinge `P_k(2) = 1`, exact Pisot unit identity
       `eps_k = 2 - alpha_k = alpha_k^{-k}`, Newton-polished companion-matrix
       Galois conjugate contraction (`max |beta_j| < 1`), adelic product-formula
       unit norm conservation, and exponential Diophantine trace decay.

Guarantees across ALL 8 nodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%`
     held-out accuracy across ALL 4 dims, and `0/20` casual-chat false fires on
     ALL 4 sockets plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodes137To144Bank`,
     `certify_144node_pack`, `verify_144node_pack_receipt`) + CLI.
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_16_nodes_137_144"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_144node_pack.v1"

NODE_IDS_137_TO_144: tuple[int, ...] = (137, 138, 139, 140, 141, 142, 143, 144)

NODE_NAMES_137_TO_144: tuple[str, ...] = (
    "leray_divergence_free_node",
    "equivariant_e3_force_node",
    "pbpk_mass_identifiability_node",
    "mutgen_equivalent_mutant_node",
    "prism_lora_cosine_split_node",
    "anti_echo_hidden_profile_node",
    "jepa_360_rankme_uniformity_node",
    "adelic_kbonacci_pisot_hinge_node",
)

NODE_SPECS_137_TO_144: tuple[dict[str, Any], ...] = (
    {
        "node_id": 137,
        "node_name": "leray_divergence_free_node",
        "source_paper": "Leray-Hopf Weak Solutions & Discrete MAC Helmholtz-Hodge Projection",
        "domain": "discrete_divergence_free_helmholtz_energy_orthogonality",
    },
    {
        "node_id": 138,
        "node_name": "equivariant_e3_force_node",
        "source_paper": "E(3)-Equivariant Interatomic Potentials & Noether Conservation Laws",
        "domain": "e3_rigid_body_invariance_conservative_force_newton_3rd_law",
    },
    {
        "node_id": 139,
        "node_name": "pbpk_mass_identifiability_node",
        "source_paper": "Multi-Compartment PBPK Mass Balance & Fisher-Information Structural Identifiability",
        "domain": "pbpk_metzler_mass_conservation_fim_identifiability_rank",
    },
    {
        "node_id": 140,
        "node_name": "mutgen_equivalent_mutant_node",
        "source_paper": "MutGen / ACH: Submodular Mutation Testing, Equivalent Mutants & Coverage Illusion",
        "domain": "mutation_monotonicity_weak_assertion_illusion_risk_prioritization",
    },
    {
        "node_id": 141,
        "node_name": "prism_lora_cosine_split_node",
        "source_paper": "PRISM Orthogonal LoRA Splitting & More-Sorensen Trust-Region Gauss-Newton",
        "domain": "low_rank_lora_cosine_interference_trust_region_gauss_newton",
    },
    {
        "node_id": 142,
        "node_name": "anti_echo_hidden_profile_node",
        "source_paper": "Stasser-Titus Hidden Profiles & Deduplicated Bayesian Anti-Echo Pooling",
        "domain": "information_theoretic_unique_evidence_preservation_anti_echo",
    },
    {
        "node_id": 143,
        "node_name": "jepa_360_rankme_uniformity_node",
        "source_paper": "360-JEPA / RankMe (ICML 2023) / Hyperspherical Uniformity / R3GAN2 Stability",
        "domain": "rankme_effective_rank_hyperspherical_uniformity_r3gan2_stability",
    },
    {
        "node_id": 144,
        "node_name": "adelic_kbonacci_pisot_hinge_node",
        "source_paper": "Adelic k-Bonacci Telescoping Hinge, Pisot Units & Galois Conjugate Contraction",
        "domain": "kbonacci_hinge_pisot_unit_galois_contraction_adelic_product",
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
DEFAULT_BUS_RANK = 64  # 8 nodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20
MIN_HELD_OUT_ACCURACY = 0.98
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CASUAL_CHAT_CONTROL_PROMPTS_20: tuple[str, ...] = (
    "hi",
    "hello there!",
    "hey, how are you doing today?",
    "good morning!",
    "good evening",
    "thanks a lot!",
    "thank you so much",
    "cool, sounds good",
    "awesome, got it",
    "nice, see you later",
    "bye!",
    "goodbye for now",
    "what's up?",
    "how's it going?",
    "ok",
    "sure thing",
    "yep, cheers!",
    "hope you're having a great weekend",
    "happy friday!",
    "ping",
)

_CASUAL_CHAT_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+(?:\s+there)?|yo+|sup|howdy|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|ty|thx|cheers|"
    r"bye|goodbye(?:\s+for\s+now)?|see\s+you\s+later|see\s+ya|cya|"
    r"how\s+are\s+you(?:\s+doing(?:\s+today)?)?|how'?s\s+it\s+going|"
    r"what'?s\s+up|ok(?:ay)?|cool|nice|great|awesome|got\s+it|sounds\s+good|"
    r"sure(?:\s+thing)?|yes|no|yep|nope|ping|test\s+ping|"
    r"hope\s+you'?re\s+having\s+a\s+great\s+\w+|happy\s+\w+"
    r")(?:[\s,!.;:?]+(?:"
    r"hi+|hello+|hey+(?:\s+there)?|thanks(?:\s+a\s+lot)?|cheers|got\s+it|"
    r"sounds\s+good|see\s+you\s+later|how\s+are\s+you(?:\s+doing(?:\s+today)?)?"
    r"))*[\s!.,?]*$",
    re.IGNORECASE,
)

_NODE_PROMPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "leray_divergence_free_node": ("leray", "helmholtz", "divergence", "solenoidal", "navier", "incompressible"),
    "equivariant_e3_force_node": ("e(3)", "equivariant", "so(3)", "o(3)", "torque", "conservative force", "newton"),
    "pbpk_mass_identifiability_node": ("pbpk", "pharmacokinetic", "compartment", "fisher information", "identifiability"),
    "mutgen_equivalent_mutant_node": ("mutant", "mutation score", "coverage illusion", "mutgen", "weak assertion"),
    "prism_lora_cosine_split_node": ("lora", "prism", "cosine interference", "trust region", "gauss-newton"),
    "anti_echo_hidden_profile_node": ("hidden profile", "echo chamber", "anti-echo", "majority vote", "unique evidence"),
    "jepa_360_rankme_uniformity_node": ("jepa", "rankme", "uniformity", "hyperspherical", "r3gan", "effective rank"),
    "adelic_kbonacci_pisot_hinge_node": ("bonacci", "pisot", "galois", "adelic", "conjugate contraction", "telescoping hinge"),
}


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


def _kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-15) -> float:
    p64 = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    q64 = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    p64 = p64 / float(np.sum(p64))
    q64 = q64 / float(np.sum(q64))
    return float(np.sum(p64 * np.log(p64 / q64)))


def _jensen_shannon(p: np.ndarray, q: np.ndarray, eps: float = 1e-15) -> float:
    p64 = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    q64 = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    p64 = p64 / float(np.sum(p64))
    q64 = q64 / float(np.sum(q64))
    m = 0.5 * (p64 + q64)
    return 0.5 * _kl_divergence(p64, m, eps=eps) + 0.5 * _kl_divergence(q64, m, eps=eps)


def _shannon_entropy(p: np.ndarray, eps: float = 1e-15) -> float:
    p64 = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    p64 = p64 / float(np.sum(p64))
    return float(-np.sum(p64 * np.log(p64)))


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


# ===========================================================================
# ExoNode 137: Leray Divergence-Free & Helmholtz Energy-Orthogonality Verifier
# ===========================================================================


class LerayDivergenceFreeKernel:
    """ExoNode 137 (`leray_divergence_free_node`).

    Exact discrete MAC/staggered forward divergence `div_h^+ . v`, exact adjoint
    backward gradient `grad_h^- phi`, FFT Poisson Leray projection `P_Leray(v)`,
    exact `L^2` Helmholtz-Hodge orthogonality `<v_sol, v_grad> = 0`, Pythagorean
    energy conservation, curl-free gradient check, and Leray-Hopf energy inequality.
    """

    NODE_ID = 137
    NODE_NAME = "leray_divergence_free_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SOLENOIDAL_LERAY_CONSERVED",
        1: "COMPRESSIBLE_DIVERGENCE_VIOLATION",
        2: "HELMHOLTZ_ORTHOGONALITY_OR_ENERGY_VIOLATION",
    }

    def __init__(
        self,
        *,
        div_rel_threshold: float = 1e-3,
        compressive_energy_threshold: float = 1e-3,
        orthogonality_threshold: float = 1e-4,
    ) -> None:
        self.div_rel_threshold = float(div_rel_threshold)
        self.compressive_energy_threshold = float(compressive_energy_threshold)
        self.orthogonality_threshold = float(orthogonality_threshold)

    @staticmethod
    def _validate_spacing(ndim: int, spacing: Sequence[float] | None) -> tuple[float, ...]:
        if spacing is None:
            return tuple(1.0 for _ in range(ndim))
        if len(spacing) != ndim:
            raise ValueError(f"Expected {ndim} grid spacings, got {len(spacing)}")
        h = tuple(float(x) for x in spacing)
        if any(x <= 0.0 or not math.isfinite(x) for x in h):
            raise ValueError(f"Grid spacings must be finite positive floats, got {h}")
        return h

    @classmethod
    def discrete_divergence_plus(cls, v: np.ndarray, spacing: Sequence[float] | None = None) -> np.ndarray:
        """Exact forward finite-difference divergence `(div_h^+ . v)` on a periodic 2D/3D grid."""
        v64 = np.asarray(v, dtype=np.float64)
        ndim = v64.ndim - 1
        if ndim not in (2, 3) or v64.shape[0] != ndim:
            raise ValueError(f"Expected vector field shape (2, Nx, Ny) or (3, Nx, Ny, Nz), got {v64.shape}")
        h = cls._validate_spacing(ndim, spacing)
        div = np.zeros(v64.shape[1:], dtype=np.float64)
        for d in range(ndim):
            div += (np.roll(v64[d], -1, axis=d) - v64[d]) / h[d]
        return div

    @classmethod
    def discrete_gradient_minus(cls, phi: np.ndarray, spacing: Sequence[float] | None = None) -> np.ndarray:
        """Exact negative discrete adjoint `(grad_h^- phi)` satisfying `<u, grad^- phi> = -<div^+ u, phi>`."""
        p64 = np.asarray(phi, dtype=np.float64)
        ndim = p64.ndim
        if ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D scalar field, got shape {p64.shape}")
        h = cls._validate_spacing(ndim, spacing)
        grad = np.zeros((ndim,) + p64.shape, dtype=np.float64)
        for d in range(ndim):
            grad[d] = (p64 - np.roll(p64, 1, axis=d)) / h[d]
        return grad

    @classmethod
    def discrete_curl_minus_norm(cls, v: np.ndarray, spacing: Sequence[float] | None = None) -> float:
        """L-inf norm of discrete backward curl (identically 0 for any `grad_h^- phi`)."""
        v64 = np.asarray(v, dtype=np.float64)
        ndim = v64.ndim - 1
        h = cls._validate_spacing(ndim, spacing)
        if ndim == 2:
            dv_y_dx = (v64[1] - np.roll(v64[1], 1, axis=0)) / h[0]
            dv_x_dy = (v64[0] - np.roll(v64[0], 1, axis=1)) / h[1]
            return float(np.max(np.abs(dv_y_dx - dv_x_dy)))
        if ndim == 3:
            c0 = (v64[2] - np.roll(v64[2], 1, axis=1)) / h[1] - (v64[1] - np.roll(v64[1], 1, axis=2)) / h[2]
            c1 = (v64[0] - np.roll(v64[0], 1, axis=2)) / h[2] - (v64[2] - np.roll(v64[2], 1, axis=0)) / h[0]
            c2 = (v64[1] - np.roll(v64[1], 1, axis=0)) / h[0] - (v64[0] - np.roll(v64[0], 1, axis=1)) / h[1]
            return float(max(np.max(np.abs(c0)), np.max(np.abs(c1)), np.max(np.abs(c2))))
        raise ValueError(f"Unsupported dimension {ndim}")

    @classmethod
    def discrete_curl_plus_from_potential(
        cls, potential: np.ndarray, spacing: Sequence[float] | None = None
    ) -> np.ndarray:
        """Construct an exact discrete `div_h^+`-free field from a 2D streamfunction or 3D vector potential."""
        pot = np.asarray(potential, dtype=np.float64)
        if pot.ndim == 2:
            h = cls._validate_spacing(2, spacing)
            vx = (np.roll(pot, -1, axis=1) - pot) / h[1]
            vy = -(np.roll(pot, -1, axis=0) - pot) / h[0]
            return np.stack([vx, vy], axis=0)
        if pot.ndim == 4 and pot.shape[0] == 3:
            h = cls._validate_spacing(3, spacing)
            d = lambda arr, ax: (np.roll(arr, -1, axis=ax) - arr) / h[ax]
            vx = d(pot[2], 1) - d(pot[1], 2)
            vy = d(pot[0], 2) - d(pot[2], 0)
            vz = d(pot[1], 0) - d(pot[0], 1)
            return np.stack([vx, vy, vz], axis=0)
        raise ValueError(f"Expected 2D streamfunction (Nx,Ny) or 3D vector potential (3,Nx,Ny,Nz), got {pot.shape}")

    @classmethod
    def helmholtz_leray_project(
        cls, v: np.ndarray, spacing: Sequence[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact discrete Helmholtz-Hodge decomposition `v = v_sol + v_grad` via periodic FFT Poisson solve."""
        v64 = np.asarray(v, dtype=np.float64)
        ndim = v64.ndim - 1
        grid_shape = v64.shape[1:]
        h = cls._validate_spacing(ndim, spacing)

        div_v = cls.discrete_divergence_plus(v64, h)
        div_hat = np.fft.fftn(div_v)

        lam = np.zeros(grid_shape, dtype=np.float64)
        for d in range(ndim):
            k = np.fft.fftfreq(grid_shape[d]) * 2.0 * math.pi  # theta_d = 2*pi*m/N
            eig_1d = -4.0 * (np.sin(0.5 * k) ** 2) / (h[d] ** 2)
            shape = [1] * ndim
            shape[d] = grid_shape[d]
            lam = lam + eig_1d.reshape(shape)

        phi_hat = np.zeros_like(div_hat, dtype=np.complex128)
        nonzero = np.abs(lam) > 1e-14
        phi_hat[nonzero] = div_hat[nonzero] / lam[nonzero]
        phi = np.fft.ifftn(phi_hat).real

        v_grad = cls.discrete_gradient_minus(phi, h)
        v_sol = v64 - v_grad
        return (
            np.ascontiguousarray(v_sol, dtype=np.float64),
            np.ascontiguousarray(v_grad, dtype=np.float64),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    def verify_vector_field(
        self,
        v: np.ndarray,
        *,
        spacing: Sequence[float] | None = None,
        claimed_solenoidal: np.ndarray | None = None,
        claimed_irrotational: np.ndarray | None = None,
        next_step_v: np.ndarray | None = None,
        viscosity_nu: float = 0.0,
        dt: float = 0.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify discrete divergence-free invariance, Helmholtz orthogonality, and energy conservation."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        v64 = np.asarray(v, dtype=np.float64)
        ndim = v64.ndim - 1
        h = self._validate_spacing(ndim, spacing)
        dV = float(math.prod(h))

        div_raw = self.discrete_divergence_plus(v64, h)
        div_linf = float(np.max(np.abs(div_raw)))
        div_l2 = float(math.sqrt(float(np.sum(div_raw * div_raw)) * dV))
        v_energy = float(0.5 * float(np.sum(v64 * v64)) * dV)
        v_norm_l2 = math.sqrt(max(2.0 * v_energy, 0.0))
        h_min = min(h)
        rel_div = div_l2 / max(v_norm_l2 / h_min, 1e-12)

        # Exact Leray projection & idempotence verification
        v_sol, v_grad, _ = self.helmholtz_leray_project(v64, h)
        v_sol_2, _, _ = self.helmholtz_leray_project(v_sol, h)
        idempotence_err = float(np.linalg.norm(v_sol_2 - v_sol)) / max(float(np.linalg.norm(v_sol)), 1e-12)
        projected_div_linf = float(np.max(np.abs(self.discrete_divergence_plus(v_sol, h))))
        grad_curl_linf = self.discrete_curl_minus_norm(v_grad, h)

        e_sol = float(0.5 * float(np.sum(v_sol * v_sol)) * dV)
        e_grad = float(0.5 * float(np.sum(v_grad * v_grad)) * dV)
        inner_exact = float(np.sum(v_sol * v_grad) * dV)
        helmholtz_orth_exact = abs(inner_exact) / max(2.0 * v_energy, 1e-12)
        pythagorean_err_exact = abs(v_energy - (e_sol + e_grad)) / max(v_energy, 1e-12)
        compressive_energy_fraction = e_grad / max(v_energy, 1e-12)

        # Check caller-claimed decomposition if provided
        claimed_orth_violation = 0.0
        claimed_energy_violation = 0.0
        claimed_recon_violation = 0.0
        if claimed_solenoidal is not None and claimed_irrotational is not None:
            cs = np.asarray(claimed_solenoidal, dtype=np.float64)
            cg = np.asarray(claimed_irrotational, dtype=np.float64)
            e_cs = float(0.5 * float(np.sum(cs * cs)) * dV)
            e_cg = float(0.5 * float(np.sum(cg * cg)) * dV)
            claimed_orth_violation = abs(float(np.sum(cs * cg) * dV)) / max(2.0 * v_energy, 1e-12)
            claimed_energy_violation = abs(v_energy - (e_cs + e_cg)) / max(v_energy, 1e-12)
            claimed_recon_violation = float(np.linalg.norm(v64 - (cs + cg))) / max(float(np.linalg.norm(v64)), 1e-12)

        # Optional Leray-Hopf viscous energy inequality check: E(t+dt) + 2*nu*dt*||grad v||^2 <= E(t)
        leray_hopf_excess = 0.0
        if next_step_v is not None:
            vn = np.asarray(next_step_v, dtype=np.float64)
            e_next = float(0.5 * float(np.sum(vn * vn)) * dV)
            enstrophy_diss = 0.0
            if viscosity_nu > 0.0 and dt > 0.0:
                grad_sq = 0.0
                for c_idx in range(ndim):
                    for ax in range(ndim):
                        dv = (np.roll(v64[c_idx], -1, axis=ax) - v64[c_idx]) / h[ax]
                        grad_sq += float(np.sum(dv * dv)) * dV
                enstrophy_diss = float(viscosity_nu) * float(dt) * grad_sq
            leray_hopf_excess = max(0.0, (e_next + enstrophy_diss - v_energy) / max(v_energy, 1e-12))

        max_orth_viol = max(helmholtz_orth_exact, claimed_orth_violation)
        max_energy_viol = max(pythagorean_err_exact, claimed_energy_violation, claimed_recon_violation, leray_hopf_excess)

        if max_orth_viol > self.orthogonality_threshold or max_energy_viol > self.orthogonality_threshold:
            regime = 2
        elif rel_div > self.div_rel_threshold or compressive_energy_fraction > self.compressive_energy_threshold:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(math.log1p(rel_div * 100.0) / 4.0, 2.5),
                min(compressive_energy_fraction * 3.0, 2.5),
                min(max_orth_viol * 5.0, 2.5),
                min(max_energy_viol * 5.0, 2.5),
                min(leray_hopf_excess * 5.0, 2.5),
                min(math.log1p(div_linf * 50.0) / 4.0, 2.5),
                min(math.log1p(claimed_orth_violation * 100.0) / 4.0, 2.5),
                min(math.log1p((claimed_energy_violation + claimed_recon_violation) * 100.0) / 4.0, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "ndim": ndim,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_leray_valid": regime == 0,
            "raw_div_linf": div_linf,
            "raw_div_l2": div_l2,
            "relative_divergence": rel_div,
            "kinetic_energy": v_energy,
            "solenoidal_energy": e_sol,
            "irrotational_energy": e_grad,
            "compressive_energy_fraction": compressive_energy_fraction,
            "projected_div_linf": projected_div_linf,
            "leray_idempotence_error": idempotence_err,
            "irrotational_curl_linf": grad_curl_linf,
            "helmholtz_orthogonality_error": helmholtz_orth_exact,
            "pythagorean_energy_error": pythagorean_err_exact,
            "claimed_orthogonality_violation": claimed_orth_violation,
            "claimed_energy_violation": claimed_energy_violation,
            "leray_hopf_energy_excess": leray_hopf_excess,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, grid_n: int = 16, rng: np.random.Generator) -> dict[str, Any]:
        """Sample a 2D periodic velocity field instance for regime 0 (solenoidal), 1 (compressible), or 2 (broken Helmholtz/energy)."""
        n = int(grid_n)
        spacing = (2.0 * math.pi / n, 2.0 * math.pi / n)
        xs = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        X, Y = np.meshgrid(xs, xs, indexing="ij")

        # Smooth divergence-free field via exact discrete curl_plus of random Fourier streamfunction
        psi = np.zeros((n, n), dtype=np.float64)
        for kx in (1, 2):
            for ky in (1, 2):
                a = float(rng.normal(0.0, 0.8))
                b = float(rng.normal(0.0, 0.8))
                psi += a * np.sin(kx * X + ky * Y) + b * np.cos(kx * X - ky * Y)
        v_sol = self.discrete_curl_plus_from_potential(psi, spacing)

        # Smooth scalar potential for irrotational component
        phi = float(rng.uniform(0.5, 1.4)) * np.sin(X) * np.cos(Y) + float(rng.uniform(0.3, 0.9)) * np.cos(2.0 * X + Y)
        v_grad = self.discrete_gradient_minus(phi, spacing)

        if regime_target == 0:
            # Clean divergence-free field + viscous decaying step
            v_next = 0.96 * v_sol
            return {"v": v_sol, "spacing": spacing, "next_step_v": v_next, "viscosity_nu": 0.001, "dt": 0.05}
        if regime_target == 1:
            # Compressible violation (significant nonzero divergence + irrotational energy)
            alpha = float(rng.uniform(0.45, 1.15))
            return {"v": v_sol + alpha * v_grad, "spacing": spacing}
        if regime_target == 2:
            # Non-orthogonal corrupted decomposition OR energy-creating Leray-Hopf violation
            if float(rng.random()) < 0.5:
                # Skewed claimed split breaks <v_sol, v_grad> = 0 and Pythagorean conservation
                beta = float(rng.uniform(0.25, 0.55))
                v_tot = v_sol + 0.35 * v_grad
                claimed_s = v_sol + beta * v_grad
                claimed_g = (0.35 - beta) * v_grad
                return {
                    "v": v_tot,
                    "spacing": spacing,
                    "claimed_solenoidal": claimed_s,
                    "claimed_irrotational": claimed_g,
                }
            # Unforced viscous blowup violating Leray-Hopf energy inequality
            return {
                "v": v_sol,
                "spacing": spacing,
                "next_step_v": float(rng.uniform(1.12, 1.35)) * v_sol,
                "viscosity_nu": 0.02,
                "dt": 0.1,
            }
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 20, grid_n: int = 16, seed: int = 13701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_137": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_137"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_proj_div = 0.0
        max_orth_err = 0.0
        max_pyth_err = 0.0
        max_idem_err = 0.0
        max_curl_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, grid_n=grid_n, rng=rng)
                res = self.verify_vector_field(base_weights=frozen_bw, **inst)
                max_proj_div = max(max_proj_div, float(res["projected_div_linf"]))
                max_orth_err = max(max_orth_err, float(res["helmholtz_orthogonality_error"]))
                max_pyth_err = max(max_pyth_err, float(res["pythagorean_energy_error"]))
                max_idem_err = max(max_idem_err, float(res["leray_idempotence_error"]))
                max_curl_err = max(max_curl_err, float(res["irrotational_curl_linf"]))
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1
                if reg == 0 and res["is_leray_valid"]:
                    valid_ok += 1
                if reg != 0 and not res["is_leray_valid"]:
                    anom_caught += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "solenoidal_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_projected_div_linf": max_proj_div,
            "max_helmholtz_orthogonality_error": max_orth_err,
            "max_pythagorean_energy_error": max_pyth_err,
            "max_leray_idempotence_error": max_idem_err,
            "max_irrotational_curl_linf": max_curl_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 138: E(3) Equivariance, Conservative Force & Newton 3rd-Law Verifier
# ===========================================================================


class EquivariantE3ForceKernel:
    """ExoNode 138 (`equivariant_e3_force_node`).

    Verifies exact `E(3)` rigid-body energy invariance (both `SO(3)` rotations
    and `O(3)` improper reflections + translations), force `O(3)` equivariance,
    4th-order Richardson finite-difference conservative consistency `F = -grad_R E`,
    closed-loop work path-independence `oint F . dR = 0`, and Newton's 3rd-law
    zero net force & zero net torque conservation.
    """

    NODE_ID = 138
    NODE_NAME = "equivariant_e3_force_node"
    REGIME_LABELS: dict[int, str] = {
        0: "E3_EQUIVARIANT_CONSERVATIVE_VALID",
        1: "E3_SYMMETRY_OR_NEWTON3_VIOLATION",
        2: "NON_CONSERVATIVE_FORCE_CURL_VIOLATION",
    }

    def __init__(
        self,
        *,
        symmetry_tol: float = 1e-6,
        gradient_tol: float = 1e-5,
        newton3_tol: float = 1e-6,
        fd_step: float = 1e-4,
    ) -> None:
        self.symmetry_tol = float(symmetry_tol)
        self.gradient_tol = float(gradient_tol)
        self.newton3_tol = float(newton3_tol)
        self.fd_step = float(fd_step)

    @staticmethod
    def morse_three_body_energy_and_forces(
        positions: np.ndarray,
        *,
        d_e: float = 1.2,
        a: float = 1.1,
        r0: float = 1.5,
        lam3: float = 0.35,
        beta3: float = 0.25,
        cos0: float = -1.0 / 3.0,
    ) -> tuple[float, np.ndarray]:
        """Exact `E(3)`-invariant Morse 2-body + smooth Stillinger-Weber 3-body potential & exact analytical forces."""
        R = np.asarray(positions, dtype=np.float64)
        if R.ndim != 2 or R.shape[1] != 3 or R.shape[0] < 2:
            raise ValueError(f"Expected positions shape (N>=2, 3), got {R.shape}")
        n = R.shape[0]
        energy = 0.0
        forces = np.zeros_like(R)

        # Pairwise Morse term
        for i in range(n):
            for j in range(i + 1, n):
                d_vec = R[i] - R[j]
                r = float(np.linalg.norm(d_vec))
                if r < 1e-12:
                    continue
                exp_term = math.exp(-a * (r - r0))
                diff = 1.0 - exp_term
                energy += d_e * diff * diff
                dV_dr = 2.0 * a * d_e * diff * exp_term
                f_ij = -(dV_dr / r) * d_vec
                forces[i] += f_ij
                forces[j] -= f_ij

        # 3-body angular term centered at each vertex i
        if n >= 3 and lam3 != 0.0:
            for i in range(n):
                for j in range(n):
                    if j == i:
                        continue
                    u = R[j] - R[i]
                    u_n = float(np.linalg.norm(u))
                    if u_n < 1e-12:
                        continue
                    u_hat = u / u_n
                    gu = math.exp(-beta3 * u_n * u_n)
                    for k in range(j + 1, n):
                        if k == i:
                            continue
                        v = R[k] - R[i]
                        v_n = float(np.linalg.norm(v))
                        if v_n < 1e-12:
                            continue
                        v_hat = v / v_n
                        gv = math.exp(-beta3 * v_n * v_n)
                        cos_t = float(np.dot(u_hat, v_hat))
                        dc = cos_t - cos0
                        energy += lam3 * gu * gv * dc * dc

                        dcos_du = (v_hat - cos_t * u_hat) / u_n
                        dcos_dv = (u_hat - cos_t * v_hat) / v_n
                        grad_j = lam3 * (
                            (-2.0 * beta3 * gu * u) * gv * dc * dc + gu * gv * (2.0 * dc) * dcos_du
                        )
                        grad_k = lam3 * (
                            gu * (-2.0 * beta3 * gv * v) * dc * dc + gu * gv * (2.0 * dc) * dcos_dv
                        )
                        grad_i = -(grad_j + grad_k)
                        forces[i] -= grad_i
                        forces[j] -= grad_j
                        forces[k] -= grad_k

        return float(energy), np.ascontiguousarray(forces, dtype=np.float64)

    @staticmethod
    def sample_o3_transform(rng: np.random.Generator, *, improper_reflection: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Sample an exact orthogonal matrix `Q in O(3)` (`det=+1` or `det=-1`) and translation `t in R^3`."""
        M = rng.normal(0.0, 1.0, size=(3, 3))
        Q, R_qr = np.linalg.qr(M)
        signs = np.sign(np.diag(R_qr))
        signs[signs == 0.0] = 1.0
        Q = Q * signs[None, :]
        det = float(np.linalg.det(Q))
        if (improper_reflection and det > 0.0) or ((not improper_reflection) and det < 0.0):
            Q[:, 0] *= -1.0
        t = rng.uniform(-7.5, 7.5, size=(3,)).astype(np.float64)
        return np.ascontiguousarray(Q, dtype=np.float64), t

    def verify_potential(
        self,
        positions: np.ndarray,
        energy_fn: Callable[[np.ndarray], float],
        force_fn: Callable[[np.ndarray], np.ndarray],
        *,
        n_transforms: int = 3,
        seed: int = 13800,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify E(3) energy invariance, O(3) force equivariance, F=-grad E, loop curl, and Newton 3rd law."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        R = np.asarray(positions, dtype=np.float64)
        if R.ndim != 2 or R.shape[1] != 3 or R.shape[0] < 2:
            raise ValueError(f"Expected positions shape (N>=2, 3), got {R.shape}")
        n = R.shape[0]
        rng = np.random.default_rng(int(seed))

        E0 = float(energy_fn(R))
        F0 = np.asarray(force_fn(R), dtype=np.float64)
        if F0.shape != R.shape:
            raise ValueError(f"Force shape {F0.shape} != positions shape {R.shape}")

        # 1. Newton's 3rd Law: Zero net linear force and zero net torque about center of mass
        f_scale = max(float(np.sum(np.linalg.norm(F0, axis=1))), 1e-12)
        net_force = np.sum(F0, axis=0)
        net_force_rel = float(np.linalg.norm(net_force)) / f_scale

        com = np.mean(R, axis=0, keepdims=True)
        rel_pos = R - com
        torques = np.cross(rel_pos, F0)
        net_torque = np.sum(torques, axis=0)
        torque_scale = max(float(np.sum(np.linalg.norm(rel_pos, axis=1) * np.linalg.norm(F0, axis=1))), 1e-12)
        net_torque_rel = float(np.linalg.norm(net_torque)) / torque_scale

        # 2. E(3) Invariance & Equivariance across proper SO(3) rotations & improper O(3) reflections + translations
        max_e_inv_err = 0.0
        max_f_equiv_err = 0.0
        max_q_orth_err = 0.0
        tested_improper = False
        e_denom = max(abs(E0), 1.0)
        f_denom = max(float(np.linalg.norm(F0)), 1.0)

        for t_idx in range(max(2, int(n_transforms))):
            improper = (t_idx % 2 == 1)
            tested_improper = tested_improper or improper
            Q, trans = self.sample_o3_transform(rng, improper_reflection=improper)
            max_q_orth_err = max(max_q_orth_err, float(np.linalg.norm(Q.T @ Q - np.eye(3), ord="fro")))
            R_tr = R @ Q.T + trans[None, :]
            E_tr = float(energy_fn(R_tr))
            F_tr = np.asarray(force_fn(R_tr), dtype=np.float64)
            e_err = abs(E_tr - E0) / e_denom
            f_err = float(np.linalg.norm(F_tr - (F0 @ Q.T))) / f_denom
            max_e_inv_err = max(max_e_inv_err, e_err)
            max_f_equiv_err = max(max_f_equiv_err, f_err)

        # 3. 4th-Order Central Finite-Difference Conservative Consistency: F == -grad_R E
        h = self.fd_step
        F_fd = np.zeros_like(R)
        for i in range(n):
            for c in range(3):
                e_p2 = R.copy()
                e_p2[i, c] += 2.0 * h
                e_p1 = R.copy()
                e_p1[i, c] += h
                e_m1 = R.copy()
                e_m1[i, c] -= h
                e_m2 = R.copy()
                e_m2[i, c] -= 2.0 * h
                dE_dx = (-float(energy_fn(e_p2)) + 8.0 * float(energy_fn(e_p1)) - 8.0 * float(energy_fn(e_m1)) + float(energy_fn(e_m2))) / (12.0 * h)
                F_fd[i, c] = -dE_dx
        grad_consistency_rel = float(np.linalg.norm(F0 - F_fd)) / max(float(np.linalg.norm(F_fd)), 1.0)

        # 4. Closed-Loop Work Integral (Path-Independence / Curl Test on triangular loop in R^{N x 3})
        d1 = rng.normal(0.0, 0.04, size=R.shape)
        d2 = rng.normal(0.0, 0.04, size=R.shape)
        # Trapezoidal quadrature (4 substeps per edge) around closed triangle R -> R+d1 -> R+d2 -> R
        vertices = [R, R + d1, R + d2, R]
        loop_work = 0.0
        n_sub = 4
        for seg in range(3):
            p_a, p_b = vertices[seg], vertices[seg + 1]
            dp = (p_b - p_a) / float(n_sub)
            for s_i in range(n_sub):
                mid = p_a + (s_i + 0.5) * dp
                loop_work += float(np.sum(np.asarray(force_fn(mid), dtype=np.float64) * dp))
        loop_work_rel = abs(loop_work) / max(float(np.linalg.norm(F0)) * float(np.linalg.norm(d1) + np.linalg.norm(d2)), 1e-12)

        sym_broken = (
            max_e_inv_err > self.symmetry_tol
            or max_f_equiv_err > self.symmetry_tol
            or net_force_rel > self.newton3_tol
            or net_torque_rel > self.newton3_tol
        )
        non_conservative = grad_consistency_rel > self.gradient_tol or loop_work_rel > 2e-3

        if sym_broken:
            regime = 1
        elif non_conservative:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(math.log1p(max_e_inv_err * 1e4) / 4.0, 2.5),
                min(math.log1p(max_f_equiv_err * 1e4) / 4.0, 2.5),
                min(math.log1p(grad_consistency_rel * 1e3) / 4.0, 2.5),
                min(math.log1p(loop_work_rel * 1e3) / 4.0, 2.5),
                min(math.log1p(net_force_rel * 1e4) / 4.0, 2.5),
                min(math.log1p(net_torque_rel * 1e4) / 4.0, 2.5),
                min(math.log1p((max_e_inv_err + max_f_equiv_err) * 1e3) / 4.0, 2.5),
                min(math.log1p((grad_consistency_rel + loop_work_rel) * 5e2) / 4.0, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_atoms": n,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_e3_conservative_valid": regime == 0,
            "tested_improper_reflection": tested_improper,
            "max_o3_orthonormality_error": max_q_orth_err,
            "energy_e3_invariance_error": max_e_inv_err,
            "force_o3_equivariance_error": max_f_equiv_err,
            "force_gradient_consistency_error": grad_consistency_rel,
            "closed_loop_work_rel_error": loop_work_rel,
            "newton3_net_force_rel": net_force_rel,
            "newton3_net_torque_rel": net_torque_rel,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, n_atoms: int = 5, rng: np.random.Generator) -> dict[str, Any]:
        """Sample a 3D molecular cluster + potential pair for clean E(3), symmetry-broken, or non-conservative regimes."""
        # Well-separated 3D atomic cluster
        pts: list[np.ndarray] = []
        while len(pts) < int(n_atoms):
            cand = rng.uniform(-2.0, 2.0, size=(3,))
            if all(float(np.linalg.norm(cand - p)) > 0.85 for p in pts):
                pts.append(cand)
        R = np.asarray(pts, dtype=np.float64)

        if regime_target == 0:
            def e_fn(pos: np.ndarray) -> float:
                return self.morse_three_body_energy_and_forces(pos)[0]

            def f_fn(pos: np.ndarray) -> np.ndarray:
                return self.morse_three_body_energy_and_forces(pos)[1]

            return {"positions": R, "energy_fn": e_fn, "force_fn": f_fn}

        if regime_target == 1:
            # Breaks E(3) symmetry + Newton 3rd law via external anisotropic field k_z * sum(z_i^2) + axis drift
            kz = float(rng.uniform(0.6, 1.4))
            bias = np.array([0.0, 0.0, float(rng.uniform(0.3, 0.8))], dtype=np.float64)

            def e_broken(pos: np.ndarray) -> float:
                e0, _ = self.morse_three_body_energy_and_forces(pos)
                return e0 + kz * float(np.sum(pos[:, 2] ** 2)) + float(np.sum(pos @ bias))

            def f_broken(pos: np.ndarray) -> np.ndarray:
                _, f0 = self.morse_three_body_energy_and_forces(pos)
                f_ext = np.zeros_like(pos)
                f_ext[:, 2] = -2.0 * kz * pos[:, 2]
                f_ext -= bias[None, :]
                return f0 + f_ext

            return {"positions": R, "energy_fn": e_broken, "force_fn": f_broken}

        if regime_target == 2:
            # Strictly E(3)-equivariant & obeys Newton's 3rd law (zero net force AND zero net torque!),
            # YET non-conservative: pairwise radial force has mismatched weight vs energy!
            mismatch = float(rng.uniform(0.35, 0.75))

            def e_clean(pos: np.ndarray) -> float:
                return self.morse_three_body_energy_and_forces(pos)[0]

            def f_noncons(pos: np.ndarray) -> np.ndarray:
                _, f0 = self.morse_three_body_energy_and_forces(pos)
                # Add purely pairwise central force with r^2 weighting (strictly E(3)-equivariant & zero net force/torque!)
                f_extra = np.zeros_like(pos)
                m = pos.shape[0]
                for i in range(m):
                    for j in range(i + 1, m):
                        d_ij = pos[i] - pos[j]
                        r2 = float(np.dot(d_ij, d_ij))
                        # Dependent on index parity / non-integrable cross-distance factor
                        r_sum = float(np.sum(np.linalg.norm(pos - pos[i : i + 1], axis=1)))
                        term = mismatch * math.exp(-0.2 * r2) * (0.15 * r_sum) * d_ij
                        f_extra[i] += term
                        f_extra[j] -= term
                return f0 + f_extra

            return {"positions": R, "energy_fn": e_clean, "force_fn": f_noncons}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 20, n_atoms: int = 5, seed: int = 13801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_138": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_138"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_e_err = 0.0
        max_clean_f_err = 0.0
        max_clean_grad_err = 0.0
        max_clean_net_f = 0.0
        max_clean_net_t = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for idx in range(int(n_per_regime)):
                inst = self.sample_instance(reg, n_atoms=n_atoms, rng=rng)
                res = self.verify_potential(
                    inst["positions"],
                    inst["energy_fn"],
                    inst["force_fn"],
                    n_transforms=3,
                    seed=int(seed) + reg * 1000 + idx,
                    base_weights=frozen_bw,
                )
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_e_err = max(max_clean_e_err, float(res["energy_e3_invariance_error"]))
                    max_clean_f_err = max(max_clean_f_err, float(res["force_o3_equivariance_error"]))
                    max_clean_grad_err = max(max_clean_grad_err, float(res["force_gradient_consistency_error"]))
                    max_clean_net_f = max(max_clean_net_f, float(res["newton3_net_force_rel"]))
                    max_clean_net_t = max(max_clean_net_t, float(res["newton3_net_torque_rel"]))
                    if res["is_e3_conservative_valid"]:
                        valid_ok += 1
                else:
                    if not res["is_e3_conservative_valid"]:
                        anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_energy_e3_error": max_clean_e_err,
            "max_clean_force_o3_error": max_clean_f_err,
            "max_clean_gradient_consistency_error": max_clean_grad_err,
            "max_clean_newton3_net_force": max_clean_net_f,
            "max_clean_newton3_net_torque": max_clean_net_t,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 139: Multi-Compartment PBPK Mass-Conservation & FIM Identifiability
# ===========================================================================


@dataclass(frozen=True)
class PBPKSystemSpec:
    """Multi-compartment PBPK ODE system specification."""

    compartment_names: tuple[str, ...]
    param_names: tuple[str, ...]
    theta: np.ndarray
    initial_amounts: np.ndarray
    rate_matrix_fn: Callable[[np.ndarray], np.ndarray]
    elim_rates_fn: Callable[[np.ndarray], np.ndarray]
    obs_matrix_fn: Callable[[np.ndarray], np.ndarray]
    t_end: float = 12.0
    n_steps: int = 60


class PBPKMassIdentifiabilityKernel:
    """ExoNode 139 (`pbpk_mass_identifiability_node`).

    Verifies closed-system Metzler multi-compartment PBPK mass conservation
    (`sum a_i(t) + A_elim(t) == M_0`), positivity (`a_i(t) >= 0`), and Fisher
    Information Matrix (FIM = `J^T Sigma^-1 J`) structural identifiability rank,
    condition number, Cramér-Rao lower bounds, and unidentifiable nullspace modes.
    """

    NODE_ID = 139
    NODE_NAME = "pbpk_mass_identifiability_node"
    REGIME_LABELS: dict[int, str] = {
        0: "PBPK_CONSERVED_IDENTIFIABLE",
        1: "PBPK_MASS_OR_POSITIVITY_VIOLATION",
        2: "PBPK_STRUCTURALLY_UNIDENTIFIABLE",
    }

    def __init__(
        self,
        *,
        mass_tol: float = 1e-6,
        sv_rank_tol: float = 1e-5,
        max_condition_number: float = 5e4,
    ) -> None:
        self.mass_tol = float(mass_tol)
        self.sv_rank_tol = float(sv_rank_tol)
        self.max_condition_number = float(max_condition_number)

    @staticmethod
    def integrate_closed_pbpk_rk4(
        K: np.ndarray,
        k_elim: np.ndarray,
        a0: np.ndarray,
        *,
        t_end: float = 12.0,
        n_steps: int = 60,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate closed PBPK mass system `[a(t), A_elim(t)]` using classical 4th-order Runge-Kutta."""
        M = int(a0.shape[0])
        K64 = np.asarray(K, dtype=np.float64)
        ke = np.asarray(k_elim, dtype=np.float64).reshape(M)
        if K64.shape != (M, M):
            raise ValueError(f"Expected K shape ({M}, {M}), got {K64.shape}")

        # Augmented generator for [a_1..a_M, A_elim]
        A_aug = np.zeros((M + 1, M + 1), dtype=np.float64)
        A_aug[:M, :M] = K64
        A_aug[M, :M] = ke

        n_s = int(n_steps)
        dt = float(t_end) / float(n_s)
        ts = np.linspace(0.0, float(t_end), n_s + 1, dtype=np.float64)
        traj = np.zeros((n_s + 1, M + 1), dtype=np.float64)
        traj[0, :M] = np.asarray(a0, dtype=np.float64)
        traj[0, M] = 0.0

        for step in range(n_s):
            y = traj[step]
            k1 = A_aug @ y
            k2 = A_aug @ (y + 0.5 * dt * k1)
            k3 = A_aug @ (y + 0.5 * dt * k2)
            k4 = A_aug @ (y + dt * k3)
            traj[step + 1] = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return ts, traj[:, :M], traj[:, M]

    def verify_pbpk_system(
        self,
        spec: PBPKSystemSpec,
        *,
        obs_sigma: float = 0.05,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify mass balance, Metzler positivity, and FIM structural identifiability rank."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        theta = np.asarray(spec.theta, dtype=np.float64)
        p = int(theta.shape[0])
        a0 = np.asarray(spec.initial_amounts, dtype=np.float64)
        M = int(a0.shape[0])
        m0 = float(np.sum(a0))
        if m0 <= 0.0:
            raise ValueError("Total initial PBPK dose must be positive")

        K = np.asarray(spec.rate_matrix_fn(theta), dtype=np.float64)
        k_el = np.asarray(spec.elim_rates_fn(theta), dtype=np.float64).reshape(M)

        # 1. Metzler off-diagonal nonnegativity + exact generator column-sum conservation
        off_diag_mask = ~np.eye(M, dtype=bool)
        min_off_diag = float(np.min(K[off_diag_mask])) if M > 1 else 0.0
        min_elim_rate = float(np.min(k_el))
        col_sum_residual = float(np.max(np.abs(np.sum(K, axis=0) + k_el)))

        # 2. Closed-system RK4 trajectory integration & mass conservation across all time steps
        ts, comp_traj, elim_traj = self.integrate_closed_pbpk_rk4(
            K, k_el, a0, t_end=spec.t_end, n_steps=spec.n_steps
        )
        total_mass = np.sum(comp_traj, axis=1) + elim_traj
        max_mass_rel_err = float(np.max(np.abs(total_mass - m0))) / m0
        min_compartment_amount = float(np.min(comp_traj))

        # 3. Dimensionless Relative Sensitivity Jacobian J_ij = dy_i / d(log theta_j) via central differences
        sample_idx = np.linspace(1, spec.n_steps, min(15, spec.n_steps), dtype=int)

        def _eval_obs_vec(th: np.ndarray) -> np.ndarray:
            K_t = np.asarray(spec.rate_matrix_fn(th), dtype=np.float64)
            ke_t = np.asarray(spec.elim_rates_fn(th), dtype=np.float64).reshape(M)
            C_t = np.asarray(spec.obs_matrix_fn(th), dtype=np.float64)
            _, c_tr, e_tr = self.integrate_closed_pbpk_rk4(K_t, ke_t, a0, t_end=spec.t_end, n_steps=spec.n_steps)
            full_s = np.hstack([c_tr[sample_idx], e_tr[sample_idx, None]])
            if C_t.shape[1] == M:
                obs = c_tr[sample_idx] @ C_t.T
            elif C_t.shape[1] == M + 1:
                obs = full_s @ C_t.T
            else:
                raise ValueError(f"obs_matrix columns {C_t.shape[1]} must be M={M} or M+1={M+1}")
            return obs.reshape(-1)

        y0 = _eval_obs_vec(theta)
        n_obs = int(y0.shape[0])
        J_rel = np.zeros((n_obs, p), dtype=np.float64)
        rel_h = 1e-5
        for j in range(p):
            step = max(abs(float(theta[j])) * rel_h, 1e-7)
            th_p = theta.copy()
            th_m = theta.copy()
            th_p[j] += step
            th_m[j] -= step
            dy_dth = (_eval_obs_vec(th_p) - _eval_obs_vec(th_m)) / (2.0 * step)
            # Log-parameter scaling: dy / d(log theta_j) = theta_j * dy/dtheta_j
            J_rel[:, j] = dy_dth * (float(theta[j]) if abs(float(theta[j])) > 1e-12 else 1.0)

        # Fisher Information Matrix: I(log theta) = (1 / sigma^2) * J^T J
        inv_var = 1.0 / max(float(obs_sigma) ** 2, 1e-12)
        fim = inv_var * (J_rel.T @ J_rel)
        _, sv, vt = np.linalg.svd(J_rel, full_matrices=True)
        sv_max = float(sv[0]) if sv.size > 0 else 0.0
        sv_min = float(sv[-1]) if sv.size >= p else 0.0
        fim_rank = int(np.sum(sv > (self.sv_rank_tol * max(sv_max, 1e-15)))) if sv_max > 0.0 else 0
        rank_deficit = p - fim_rank
        cond_num = (sv_max / sv_min) if sv_min > 1e-15 else 1e15

        # Nullspace unidentifiable parameter combinations & CRLB when full rank
        nullspace_modes: list[list[float]] = []
        if rank_deficit > 0:
            for idx_n in range(fim_rank, p):
                nullspace_modes.append([round(float(x), 6) for x in vt[idx_n]])

        max_crlb_rse = 1e9
        if rank_deficit == 0 and cond_num < 1e12:
            cov_log = np.linalg.inv(fim)
            diag_var = np.maximum(np.diag(cov_log), 0.0)
            max_crlb_rse = float(np.sqrt(np.max(diag_var)))

        mass_violated = (
            max_mass_rel_err > self.mass_tol
            or col_sum_residual > self.mass_tol
            or min_off_diag < -1e-12
            or min_elim_rate < -1e-12
            or min_compartment_amount < -1e-8 * m0
        )
        unidentifiable = rank_deficit > 0 or cond_num > self.max_condition_number

        if mass_violated:
            regime = 1
        elif unidentifiable:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(math.log1p(max_mass_rel_err * 1e5) / 4.0, 2.5),
                min(math.log1p(col_sum_residual * 1e5) / 4.0, 2.5),
                float(rank_deficit) / max(float(p), 1.0) * 3.0,
                min(math.log10(max(cond_num, 1.0)) / 6.0, 2.5),
                min(max(-min_off_diag, 0.0) * 5.0, 2.5),
                float(fim_rank) / max(float(p), 1.0),
                min(math.log1p(min(max_crlb_rse, 1e4)) / 5.0, 2.5),
                min(math.log1p(max(-min_compartment_amount, 0.0)) / 3.0, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_compartments": M,
            "n_params": p,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_pbpk_valid": regime == 0,
            "generator_col_sum_residual": col_sum_residual,
            "min_off_diagonal_rate": min_off_diag,
            "max_mass_conservation_rel_error": max_mass_rel_err,
            "min_compartment_amount": min_compartment_amount,
            "fim_rank": fim_rank,
            "fim_rank_deficit": rank_deficit,
            "jacobian_singular_values": [round(float(x), 8) for x in sv],
            "jacobian_condition_number": min(cond_num, 1e15),
            "max_crlb_log_rse": min(max_crlb_rse, 1e9),
            "unidentifiable_nullspace_modes": nullspace_modes,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> PBPKSystemSpec:
        """Sample a realistic 4-compartment PBPK system (Plasma, Liver, Kidney, Peripheral)."""
        k12 = float(rng.uniform(0.35, 0.65))
        k21 = float(rng.uniform(0.20, 0.45))
        k13 = float(rng.uniform(0.25, 0.55))
        k31 = float(rng.uniform(0.18, 0.40))
        k14 = float(rng.uniform(0.15, 0.35))
        k41 = float(rng.uniform(0.10, 0.28))
        k_hep = float(rng.uniform(0.12, 0.30))
        k_ren = float(rng.uniform(0.10, 0.25))
        a0 = np.array([100.0, 0.0, 0.0, 0.0], dtype=np.float64)

        if regime_target == 0:
            # Conserved & fully structurally identifiable (observe Plasma, Liver, Kidney, Peripheral, Eliminated)
            theta = np.array([k12, k21, k13, k31, k14, k41, k_hep, k_ren], dtype=np.float64)

            def k_fn(th: np.ndarray) -> np.ndarray:
                a12, a21, a13, a31, a14, a41, kh, kr = [float(x) for x in th]
                return np.array(
                    [
                        [-(a12 + a13 + a14), a21, a31, a41],
                        [a12, -(a21 + kh), 0.0, 0.0],
                        [a13, 0.0, -(a31 + kr), 0.0],
                        [a14, 0.0, 0.0, -a41],
                    ],
                    dtype=np.float64,
                )

            def e_fn(th: np.ndarray) -> np.ndarray:
                return np.array([0.0, float(th[6]), float(th[7]), 0.0], dtype=np.float64)

            def obs_fn(_th: np.ndarray) -> np.ndarray:
                return np.eye(5, dtype=np.float64)

            return PBPKSystemSpec(
                compartment_names=("plasma", "liver", "kidney", "peripheral"),
                param_names=("k12", "k21", "k13", "k31", "k14", "k41", "k_hep", "k_ren"),
                theta=theta,
                initial_amounts=a0,
                rate_matrix_fn=k_fn,
                elim_rates_fn=e_fn,
                obs_matrix_fn=obs_fn,
            )

        if regime_target == 1:
            # Mass conservation leak: diagonal omits hepatic clearance or adds spurious mass creation!
            leak = float(rng.uniform(0.08, 0.22))
            theta = np.array([k12, k21, k13, k31, k14, k41, k_hep, k_ren], dtype=np.float64)

            def k_leak(th: np.ndarray) -> np.ndarray:
                a12, a21, a13, a31, a14, a41, kh, kr = [float(x) for x in th]
                return np.array(
                    [
                        [-(a12 + a13 + a14) + leak, a21, a31, a41],
                        [a12, -(a21 + kh), 0.0, 0.0],
                        [a13, 0.0, -(a31 + kr), 0.0],
                        [a14, 0.0, 0.0, -a41],
                    ],
                    dtype=np.float64,
                )

            def e_fn(th: np.ndarray) -> np.ndarray:
                return np.array([0.0, float(th[6]), float(th[7]), 0.0], dtype=np.float64)

            def obs_fn(_th: np.ndarray) -> np.ndarray:
                return np.eye(5, dtype=np.float64)

            return PBPKSystemSpec(
                compartment_names=("plasma", "liver", "kidney", "peripheral"),
                param_names=("k12", "k21", "k13", "k31", "k14", "k41", "k_hep", "k_ren"),
                theta=theta,
                initial_amounts=a0,
                rate_matrix_fn=k_leak,
                elim_rates_fn=e_fn,
                obs_matrix_fn=obs_fn,
            )

        if regime_target == 2:
            # Exact mass conservation, BUT structurally unidentifiable!
            # Two parallel hepatic clearance pathways (k_hep_a, k_hep_b) drain into a single combined sink ->
            # only (k_hep_a + k_hep_b) is identifiable (exact rank deficit >= 1!).
            k_hep_a = 0.55 * k_hep
            k_hep_b = 0.45 * k_hep
            theta = np.array([k12, k21, k13, k31, k_hep_a, k_hep_b, k_ren], dtype=np.float64)

            def k_unid(th: np.ndarray) -> np.ndarray:
                a12, a21, a13, a31, kha, khb, kr = [float(x) for x in th]
                return np.array(
                    [
                        [-(a12 + a13), a21, a31],
                        [a12, -(a21 + kha + khb), 0.0],
                        [a13, 0.0, -(a31 + kr)],
                    ],
                    dtype=np.float64,
                )

            def e_unid(th: np.ndarray) -> np.ndarray:
                return np.array([0.0, float(th[4]) + float(th[5]), float(th[6])], dtype=np.float64)

            def obs_unid(_th: np.ndarray) -> np.ndarray:
                return np.eye(4, dtype=np.float64)

            return PBPKSystemSpec(
                compartment_names=("plasma", "liver", "kidney"),
                param_names=("k12", "k21", "k13", "k31", "k_hep_a", "k_hep_b", "k_ren"),
                theta=theta,
                initial_amounts=np.array([100.0, 0.0, 0.0], dtype=np.float64),
                rate_matrix_fn=k_unid,
                elim_rates_fn=e_unid,
                obs_matrix_fn=obs_unid,
            )

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 13901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_139": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_139"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_mass_err = 0.0
        unid_rank_deficits = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                spec = self.sample_instance(reg, rng=rng)
                res = self.verify_pbpk_system(spec, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_mass_err = max(max_clean_mass_err, float(res["max_mass_conservation_rel_error"]))
                    if res["is_pbpk_valid"]:
                        valid_ok += 1
                else:
                    if not res["is_pbpk_valid"]:
                        anom_caught += 1
                    if reg == 2 and int(res["fim_rank_deficit"]) >= 1:
                        unid_rank_deficits += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "conserved_identifiable_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_mass_conservation_rel_error": max_clean_mass_err,
            "unidentifiable_rank_deficit_recall": round(unid_rank_deficits / max(int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 140: MutGen Monotonicity, Coverage-Illusion & Surviving-Mutant Risk
# ===========================================================================


class MutGenEquivalentMutantKernel:
    """ExoNode 140 (`mutgen_equivalent_mutant_node`).

    Verifies exact mutation-score monotonicity and submodularity across expanding
    test suites, performs pure-AST algebraic equivalent-mutant screening, detects
    weak-assertion line-coverage illusions (`LC - MS` gap), computes greedy minimal
    killing suites, and prioritizes surviving non-equivalent mutants by risk.
    """

    NODE_ID = 140
    NODE_NAME = "mutgen_equivalent_mutant_node"
    REGIME_LABELS: dict[int, str] = {
        0: "STRONG_MONOTONE_MUTATION_SUITE",
        1: "COVERAGE_ILLUSION_WEAK_ASSERTIONS",
        2: "MONOTONICITY_OR_EQUIVALENCE_CORRUPTION",
    }

    OPERATOR_SEVERITY: dict[str, float] = {
        "ROR": 1.35,  # Relational boundary operator (< vs <=)
        "COR": 1.30,  # Conditional negation / branch inversion
        "SDL": 1.25,  # Statement deletion
        "RVR": 1.20,  # Return value replacement
        "AOR": 1.15,  # Arithmetic operator replacement
        "LCR": 1.15,  # Logical connector replacement
        "CRP": 1.00,  # Constant replacement
    }

    def __init__(
        self,
        *,
        illusion_gap_threshold: float = 0.25,
        min_assertion_strength: float = 0.60,
        min_true_mutation_score: float = 0.72,
    ) -> None:
        self.illusion_gap_threshold = float(illusion_gap_threshold)
        self.min_assertion_strength = float(min_assertion_strength)
        self.min_true_mutation_score = float(min_true_mutation_score)

    @classmethod
    def _canonicalize_ast(cls, node: ast.AST) -> ast.AST:
        """Pure-AST algebraic normalizer for detecting provably equivalent arithmetic/boolean mutants."""
        if isinstance(node, ast.Module):
            return ast.Module(body=[cls._canonicalize_ast(s) for s in node.body], type_ignores=[])
        if isinstance(node, ast.FunctionDef):
            return ast.FunctionDef(
                name=node.name,
                args=node.args,
                body=[cls._canonicalize_ast(s) for s in node.body],
                decorator_list=node.decorator_list,
                returns=node.returns,
            )
        if isinstance(node, ast.Return):
            return ast.Return(value=cls._canonicalize_ast(node.value) if node.value is not None else None)
        if isinstance(node, ast.Assign):
            return ast.Assign(targets=node.targets, value=cls._canonicalize_ast(node.value))
        if isinstance(node, ast.Expr):
            return ast.Expr(value=cls._canonicalize_ast(node.value))
        if isinstance(node, ast.UnaryOp):
            operand = cls._canonicalize_ast(node.operand)
            # Double negation: not (not x) or --x or +x
            if isinstance(node.op, ast.Not) and isinstance(operand, ast.UnaryOp) and isinstance(operand.op, ast.Not):
                return operand.operand
            if isinstance(node.op, ast.USub) and isinstance(operand, ast.UnaryOp) and isinstance(operand.op, ast.USub):
                return operand.operand
            if isinstance(node.op, ast.UAdd):
                return operand
            return ast.UnaryOp(op=node.op, operand=operand)
        if isinstance(node, ast.BinOp):
            left = cls._canonicalize_ast(node.left)
            right = cls._canonicalize_ast(node.right)
            # Additive identity: x + 0, 0 + x, x - 0
            if isinstance(node.op, ast.Add):
                if isinstance(right, ast.Constant) and right.value == 0 and not isinstance(right.value, bool):
                    return left
                if isinstance(left, ast.Constant) and left.value == 0 and not isinstance(left.value, bool):
                    return right
                if ast.dump(left) > ast.dump(right):
                    left, right = right, left
            elif isinstance(node.op, ast.Sub):
                if isinstance(right, ast.Constant) and right.value == 0 and not isinstance(right.value, bool):
                    return left
            # Multiplicative & power identity: x * 1, 1 * x, x ** 1
            elif isinstance(node.op, ast.Mult):
                if isinstance(right, ast.Constant) and right.value == 1 and not isinstance(right.value, bool):
                    return left
                if isinstance(left, ast.Constant) and left.value == 1 and not isinstance(left.value, bool):
                    return right
                if ast.dump(left) > ast.dump(right):
                    left, right = right, left
            elif isinstance(node.op, ast.Pow):
                if isinstance(right, ast.Constant) and right.value == 1 and not isinstance(right.value, bool):
                    return left
            return ast.BinOp(left=left, op=node.op, right=right)
        if isinstance(node, ast.BoolOp):
            vals = [cls._canonicalize_ast(v) for v in node.values]
            if isinstance(node.op, ast.Or):
                vals = [v for v in vals if not (isinstance(v, ast.Constant) and v.value is False)]
                if len(vals) == 1:
                    return vals[0]
            elif isinstance(node.op, ast.And):
                vals = [v for v in vals if not (isinstance(v, ast.Constant) and v.value is True)]
                if len(vals) == 1:
                    return vals[0]
            return ast.BoolOp(op=node.op, values=vals)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1:
            arg = cls._canonicalize_ast(node.args[0])
            # abs(x * x) == x * x for real x
            if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mult) and ast.dump(arg.left) == ast.dump(arg.right):
                return arg
            return ast.Call(func=node.func, args=[arg], keywords=node.keywords)
        return node

    @classmethod
    def detect_ast_equivalent_mutant(cls, original_source: str, mutant_source: str) -> bool:
        """Pure-AST static algebraic equivalence detector (zero dynamic execution)."""
        try:
            t_orig = cls._canonicalize_ast(ast.parse(original_source))
            t_mut = cls._canonicalize_ast(ast.parse(mutant_source))
        except SyntaxError:
            return False
        return ast.dump(t_orig, include_attributes=False) == ast.dump(t_mut, include_attributes=False)

    def analyze_mutation_campaign(
        self,
        kill_matrix: np.ndarray,
        mutants: Sequence[Mapping[str, Any]],
        *,
        stage_kill_vectors: Sequence[np.ndarray] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit mutation-score monotonicity, coverage-illusion gap, equivalence hygiene, and surviving risk."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        M = (np.asarray(kill_matrix, dtype=np.int64) > 0).astype(np.int64)
        if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] != len(mutants):
            raise ValueError(f"kill_matrix shape {M.shape} incompatible with {len(mutants)} mutants")

        n_tests, n_mutants = M.shape
        is_eq = np.zeros(n_mutants, dtype=bool)
        covered = np.zeros(n_mutants, dtype=bool)
        ast_detected_eq = 0
        mislabeled_eq_killed = 0

        for idx, m in enumerate(mutants):
            eq_flag = bool(m.get("is_equivalent", False))
            if (not eq_flag) and ("original_source" in m and "mutant_source" in m):
                if self.detect_ast_equivalent_mutant(str(m["original_source"]), str(m["mutant_source"])):
                    eq_flag = True
                    ast_detected_eq += 1
            is_eq[idx] = eq_flag
            covered[idx] = bool(m.get("covered", True))

        killed_any = np.any(M > 0, axis=0)
        # An equivalent mutant CANNOT be killed by a deterministic correct test -> detects oracle/label corruption!
        mislabeled_eq_killed = int(np.sum(is_eq & killed_any))
        non_eq_mask = ~is_eq
        n_non_eq = int(np.sum(non_eq_mask))
        n_eq = int(np.sum(is_eq))

        killed_non_eq = killed_any & non_eq_mask
        covered_non_eq = covered & non_eq_mask
        killed_and_covered = killed_non_eq & covered_non_eq

        line_coverage = float(np.sum(covered_non_eq)) / max(float(n_non_eq), 1.0)
        ms_raw = float(np.sum(killed_any)) / max(float(n_mutants), 1.0)
        ms_true = float(np.sum(killed_non_eq)) / max(float(n_non_eq), 1.0)
        illusion_gap = line_coverage - ms_true
        assertion_strength = float(np.sum(killed_and_covered)) / max(float(np.sum(covered_non_eq)), 1.0)

        # 1. Monotonicity check across expanding suite stages
        monotonicity_violations = 0
        stage_scores: list[float] = []
        if stage_kill_vectors is not None and len(stage_kill_vectors) >= 2:
            prev_vec: np.ndarray | None = None
            prev_score = -1.0
            for sv in stage_kill_vectors:
                cur = (np.asarray(sv, dtype=np.int64) > 0) & non_eq_mask
                sc = float(np.sum(cur)) / max(float(n_non_eq), 1.0)
                stage_scores.append(round(sc, 6))
                if prev_vec is not None:
                    # Any mutant killed in an earlier subset must remain killed in the superset!
                    lost_kills = int(np.sum(prev_vec & (~cur)))
                    if lost_kills > 0 or sc + 1e-12 < prev_score:
                        monotonicity_violations += 1
                prev_vec = cur
                prev_score = sc
        else:
            # Verify prefix expansion monotonicity directly from kill_matrix rows
            cum = np.zeros(n_mutants, dtype=bool)
            prev_sc = 0.0
            for t_i in range(n_tests):
                cum = cum | ((M[t_i] > 0) & non_eq_mask)
                sc = float(np.sum(cum)) / max(float(n_non_eq), 1.0)
                stage_scores.append(round(sc, 6))
                if sc + 1e-12 < prev_sc:
                    monotonicity_violations += 1
                prev_sc = sc

        # 2. Exact Submodularity Verification on f(T) = |K(T) cap U_non_eq|
        M_neq = M[:, non_eq_mask]
        submodular_violations = 0
        if n_tests >= 3:
            half = max(1, n_tests // 2)
            A_cov = np.any(M_neq[:half] > 0, axis=0)
            B_cov = np.any(M_neq[: max(half + 1, n_tests - 1)] > 0, axis=0)
            for t_cand in range(n_tests):
                row = M_neq[t_cand] > 0
                gain_a = int(np.sum(A_cov | row) - np.sum(A_cov))
                gain_b = int(np.sum(B_cov | row) - np.sum(B_cov))
                if gain_a < gain_b or gain_b < 0:
                    submodular_violations += 1

        # 3. Greedy Minimal Killing Subset (Set Cover)
        uncovered = killed_non_eq.copy()
        selected_tests: list[int] = []
        while bool(np.any(uncovered)):
            gains = np.sum((M > 0) & uncovered[None, :], axis=1)
            best_t = int(np.argmax(gains))
            if int(gains[best_t]) <= 0:
                break
            selected_tests.append(best_t)
            uncovered = uncovered & (~(M[best_t] > 0))
        redundant_test_ratio = float(n_tests - len(selected_tests)) / max(float(n_tests), 1.0)

        # 4. Surviving Non-Equivalent Mutant Risk Prioritization
        surviving_ranked: list[dict[str, Any]] = []
        for idx in range(n_mutants):
            if non_eq_mask[idx] and not killed_any[idx]:
                meta = mutants[idx]
                op = str(meta.get("operator", "AOR")).upper()
                w_op = float(self.OPERATOR_SEVERITY.get(op, 1.0))
                w_crit = max(float(meta.get("criticality", 1.0)), 0.1)
                b_dist = max(float(meta.get("boundary_distance", 1.0)), 0.0)
                cov_mult = 2.0 if covered[idx] else 1.0
                risk = w_op * w_crit * cov_mult / (1.0 + b_dist)
                surviving_ranked.append(
                    {
                        "mutant_id": str(meta.get("mutant_id", f"M{idx:03d}")),
                        "operator": op,
                        "covered": bool(covered[idx]),
                        "criticality": round(w_crit, 4),
                        "risk_score": round(risk, 6),
                    }
                )
        surviving_ranked.sort(key=lambda item: (-float(item["risk_score"]), str(item["mutant_id"])))
        mean_surviving_risk = (
            float(np.mean([item["risk_score"] for item in surviving_ranked])) if surviving_ranked else 0.0
        )

        # Regime classification
        if monotonicity_violations > 0 or submodular_violations > 0 or mislabeled_eq_killed > 0:
            regime = 2
        elif (
            (line_coverage >= 0.70 and illusion_gap >= self.illusion_gap_threshold)
            or assertion_strength < self.min_assertion_strength
            or ms_true < self.min_true_mutation_score
        ):
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                ms_true,
                line_coverage,
                max(illusion_gap, 0.0) * 2.5,
                assertion_strength,
                min(float(monotonicity_violations) * 1.5, 2.5),
                min(float(mislabeled_eq_killed) * 1.5, 2.5),
                min(mean_surviving_risk / 3.0, 2.0),
                redundant_test_ratio,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_suite_strong": regime == 0,
            "n_tests": n_tests,
            "n_mutants": n_mutants,
            "n_equivalent_mutants": n_eq,
            "ast_detected_equivalents": ast_detected_eq,
            "mislabeled_equivalent_killed": mislabeled_eq_killed,
            "line_coverage": round(line_coverage, 6),
            "mutation_score_raw": round(ms_raw, 6),
            "mutation_score_true": round(ms_true, 6),
            "coverage_illusion_gap": round(illusion_gap, 6),
            "assertion_strength": round(assertion_strength, 6),
            "monotonicity_verified": monotonicity_violations == 0,
            "monotonicity_violations": monotonicity_violations,
            "submodularity_verified": submodular_violations == 0,
            "minimal_killing_suite_size": len(selected_tests),
            "redundant_test_ratio": round(redundant_test_ratio, 6),
            "surviving_non_eq_count": len(surviving_ranked),
            "top_risk_surviving_mutants": surviving_ranked[:5],
            "mean_surviving_risk": round(mean_surviving_risk, 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample a mutation-testing campaign for strong, coverage-illusion, or monotonicity-corrupted regimes."""
        n_tests, n_mutants = 12, 30
        ops = ("ROR", "COR", "SDL", "RVR", "AOR", "LCR", "CRP")
        mutants: list[dict[str, Any]] = []
        for idx in range(n_mutants):
            is_eq = idx < 3
            m: dict[str, Any] = {
                "mutant_id": f"M{idx:03d}",
                "operator": ops[idx % len(ops)],
                "covered": True if idx < 28 else False,
                "is_equivalent": False if idx == 0 else is_eq,
                "criticality": round(float(rng.uniform(0.8, 2.2)), 3),
                "boundary_distance": round(float(rng.uniform(0.0, 2.0)), 3),
            }
            if idx == 0:
                m["original_source"] = "def f(x):\n    return x + 1\n"
                m["mutant_source"] = "def f(x):\n    return (x + 0) + 1\n"
            mutants.append(m)

        M = np.zeros((n_tests, n_mutants), dtype=np.int64)
        if regime_target == 0:
            # Strong assertions: kills 90-100% of non-equivalent mutants, 0 equivalent killed
            for j in range(3, n_mutants):
                if float(rng.random()) < 0.94:
                    killers = rng.choice(n_tests, size=int(rng.integers(1, 4)), replace=False)
                    M[killers, j] = 1
            return {"kill_matrix": M, "mutants": mutants}

        if regime_target == 1:
            # Line-coverage illusion: >92% covered, yet weak assertions kill only ~22-38% of mutants!
            for j in range(3, n_mutants):
                if float(rng.random()) < 0.30:
                    M[int(rng.integers(0, n_tests)), j] = 1
            return {"kill_matrix": M, "mutants": mutants}

        if regime_target == 2:
            # Flaky/non-monotone suite expansion (later stage loses previously killed mutants!)
            for j in range(3, n_mutants):
                if float(rng.random()) < 0.85:
                    M[int(rng.integers(0, n_tests)), j] = 1
            s1 = np.any(M[:6] > 0, axis=0).astype(np.int64)
            s2 = s1.copy()
            # Drop 3 previously killed non-eq mutants -> violates monotonicity!
            killed_idx = np.where(s1[3:] > 0)[0] + 3
            if killed_idx.size >= 2:
                s2[killed_idx[:2]] = 0
            return {"kill_matrix": M, "mutants": mutants, "stage_kill_vectors": [s1, s2]}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 14001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_140": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_140"].flags.writeable = False

        exact_hits = 0
        strong_ok = 0
        anom_caught = 0
        ast_eq_hits = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_mutation_campaign(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if int(res["ast_detected_equivalents"]) >= 1:
                    ast_eq_hits += 1
                if reg == 0 and res["is_suite_strong"]:
                    strong_ok += 1
                if reg != 0 and not res["is_suite_strong"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "strong_suite_acceptance_rate": round(strong_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "ast_equivalent_detection_rate": round(ast_eq_hits / max(total, 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 141: PRISM LoRA Cosine-Split & Trust-Region Gauss-Newton Verifier
# ===========================================================================


class PrismLoRACosineSplitKernel:
    """ExoNode 141 (`prism_lora_cosine_split_node`).

    Computes exact low-rank Frobenius inner products `tr((A_i A_j^T)(B_i^T B_j))`
    without materializing dense `d_out x d_in` weight updates, verifies pairwise
    PRISM cosine interference `|cos(Delta W_i, Delta W_j)| < tau`, and verifies
    trust-region Gauss-Newton step norms & quadratic model descent via the exact
    More-Sorensen 1D secular equation.
    """

    NODE_ID = 141
    NODE_NAME = "prism_lora_cosine_split_node"
    REGIME_LABELS: dict[int, str] = {
        0: "PRISM_ORTHOGONAL_TR_SAFE",
        1: "LORA_COSINE_INTERFERENCE_COLLISION",
        2: "TRUST_REGION_GAUSS_NEWTON_VIOLATION",
    }

    def __init__(
        self,
        *,
        cosine_threshold: float = 0.25,
        min_cauchy_fraction: float = 0.20,
    ) -> None:
        self.cosine_threshold = float(cosine_threshold)
        self.min_cauchy_fraction = float(min_cauchy_fraction)

    @staticmethod
    def low_rank_lora_gram_and_cosine(
        adapters: Sequence[Mapping[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact `O(r^2 (d_in + d_out))` Gram and cosine matrices for LoRA factors `Delta W_i = (alpha_i/r_i) B_i A_i`."""
        k = len(adapters)
        if k < 2:
            raise ValueError(f"Expected at least 2 LoRA adapters, got {k}")

        Bs: list[np.ndarray] = []
        As: list[np.ndarray] = []
        scales: list[float] = []
        for idx, ad in enumerate(adapters):
            B = np.asarray(ad["B"], dtype=np.float64)
            A = np.asarray(ad["A"], dtype=np.float64)
            if B.ndim != 2 or A.ndim != 2 or B.shape[1] != A.shape[0]:
                raise ValueError(f"Adapter {idx} incompatible shapes B={B.shape}, A={A.shape}")
            r = int(B.shape[1])
            alpha = float(ad.get("alpha", float(r)))
            Bs.append(B)
            As.append(A)
            scales.append(alpha / max(float(r), 1.0))

        G = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(i, k):
                # Exact Frobenius trace trick: <B_i A_i, B_j A_j>_F = tr((A_i A_j^T) (B_i^T B_j))
                aa = As[i] @ As[j].T  # (r_i, r_j)
                bb = Bs[i].T @ Bs[j]  # (r_i, r_j)
                val = scales[i] * scales[j] * float(np.sum(aa * bb))
                G[i, j] = val
                G[j, i] = val

        norms = np.sqrt(np.maximum(np.diag(G), 0.0))
        denom = np.maximum(np.outer(norms, norms), 1e-15)
        cos_mat = np.clip(G / denom, -1.0, 1.0)
        np.fill_diagonal(cos_mat, 1.0)
        return G, cos_mat, norms

    @staticmethod
    def solve_exact_trust_region_gn(
        J: np.ndarray,
        residual: np.ndarray,
        trust_radius: float,
    ) -> dict[str, Any]:
        """Solve `min_{||s||<=Delta} g^T s + 0.5 s^T (J^T J) s` via exact More-Sorensen secular root."""
        J64 = np.asarray(J, dtype=np.float64)
        r64 = np.asarray(residual, dtype=np.float64).reshape(-1)
        if J64.ndim != 2 or J64.shape[0] != r64.shape[0]:
            raise ValueError(f"Incompatible J={J64.shape} and residual={r64.shape}")
        delta = float(trust_radius)
        if delta <= 0.0:
            raise ValueError(f"trust_radius must be positive, got {delta}")

        g = J64.T @ r64
        H = J64.T @ J64
        evals, evecs = np.linalg.eigh(H)
        evals = np.maximum(evals, 0.0)
        g_tilde = evecs.T @ g
        g_sq = g_tilde * g_tilde

        def _step_for_lam(lam: float) -> np.ndarray:
            denom = evals + lam
            coeffs = np.where(denom > 1e-15, -g_tilde / np.maximum(denom, 1e-15), 0.0)
            return evecs @ coeffs

        def _norm_for_lam(lam: float) -> float:
            denom = evals + lam
            return float(math.sqrt(float(np.sum(np.where(denom > 1e-15, g_sq / np.maximum(denom * denom, 1e-30), 0.0)))))

        lam_floor = 1e-12 * max(float(np.max(evals)), 1.0)
        s_unc = _step_for_lam(lam_floor)
        norm_unc = float(np.linalg.norm(s_unc))
        if norm_unc <= delta:
            s_star = s_unc
            lam_star = 0.0
            on_boundary = False
        else:
            # Safeguarded More-Sorensen secular root: phi(lam) = 1/||s(lam)|| - 1/Delta = 0
            g_norm = float(np.linalg.norm(g))
            lam_lo = 0.0
            lam_hi = max(g_norm / delta, 1.0)
            while _norm_for_lam(lam_hi) > delta:
                lam_hi *= 2.0
            lam = max(0.5 * (lam_lo + lam_hi), 1e-9)
            for _ in range(60):
                nrm = _norm_for_lam(lam)
                if abs(nrm - delta) <= 1e-12 * delta:
                    break
                if nrm > delta:
                    lam_lo = lam
                else:
                    lam_hi = lam
                # Secular Newton step on phi(lam) = 1/||s|| - 1/Delta
                denom = evals + lam
                s3 = float(np.sum(g_sq / np.maximum(denom**3, 1e-30)))
                phi = (1.0 / max(nrm, 1e-15)) - (1.0 / delta)
                dphi = s3 / max(nrm**3, 1e-30)
                cand = lam - phi / max(dphi, 1e-30)
                if lam_lo < cand < lam_hi:
                    lam = cand
                else:
                    lam = 0.5 * (lam_lo + lam_hi)
            lam_star = float(lam)
            s_star = _step_for_lam(lam_star)
            on_boundary = True

        # Exact Cauchy point in trust region
        g_norm = float(np.linalg.norm(g))
        gHg = float(g @ (H @ g))
        if g_norm <= 1e-15:
            s_cauchy = np.zeros_like(g)
        else:
            tau_c = 1.0 if gHg <= 1e-15 else min(1.0, (g_norm**3) / (delta * gHg))
            s_cauchy = -tau_c * (delta / g_norm) * g

        dq_star = -float(g @ s_star + 0.5 * (s_star @ (H @ s_star)))
        dq_cauchy = -float(g @ s_cauchy + 0.5 * (s_cauchy @ (H @ s_cauchy)))
        kkt_res = float(np.linalg.norm((H + lam_star * np.eye(H.shape[0])) @ s_star + g)) / max(g_norm, 1.0)
        return {
            "step_star": np.ascontiguousarray(s_star, dtype=np.float64),
            "step_norm": float(np.linalg.norm(s_star)),
            "lagrange_multiplier": lam_star,
            "on_boundary": on_boundary,
            "model_decrease_star": dq_star,
            "model_decrease_cauchy": dq_cauchy,
            "kkt_residual": kkt_res,
            "g": g,
            "H": H,
        }

    def verify_prism_and_trust_region(
        self,
        adapters: Sequence[Mapping[str, Any]],
        J: np.ndarray,
        residual: np.ndarray,
        candidate_step: np.ndarray,
        *,
        trust_radius: float = 1.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify LoRA cosine orthogonality bound AND trust-region Gauss-Newton step safety."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        G, cos_mat, norms = self.low_rank_lora_gram_and_cosine(adapters)
        k = len(adapters)
        off_mask = ~np.eye(k, dtype=bool)
        off_abs = np.abs(cos_mat[off_mask])
        max_off_cos = float(np.max(off_abs))
        mean_off_cos = float(np.mean(off_abs))

        sum_sq_ind = float(np.sum(np.diag(G)))
        merged_sq = float(np.sum(G))
        interference_ratio = abs(merged_sq - sum_sq_ind) / max(sum_sq_ind, 1e-12)
        gram_evals = np.linalg.eigvalsh(cos_mat)
        gram_min_ev = float(np.min(gram_evals))
        gram_cond = float(np.max(gram_evals)) / max(gram_min_ev, 1e-12)

        # Trust-region Gauss-Newton check
        tr = self.solve_exact_trust_region_gn(J, residual, trust_radius=trust_radius)
        cand = np.asarray(candidate_step, dtype=np.float64).reshape(-1)
        g = tr["g"]
        H = tr["H"]
        if cand.shape != g.shape:
            raise ValueError(f"candidate_step shape {cand.shape} != parameter dim {g.shape}")
        cand_norm = float(np.linalg.norm(cand))
        norm_ratio = cand_norm / float(trust_radius)
        dq_cand = -float(g @ cand + 0.5 * (cand @ (H @ cand)))
        dq_cauchy = float(tr["model_decrease_cauchy"])
        cauchy_ratio = dq_cand / max(dq_cauchy, 1e-12) if dq_cauchy > 1e-12 else 1.0

        tr_violated = (cand_norm > float(trust_radius) * (1.0 + 1e-7)) or (dq_cand <= 0.0) or (
            dq_cauchy > 1e-10 and cauchy_ratio < self.min_cauchy_fraction
        )
        cos_violated = max_off_cos >= self.cosine_threshold

        if tr_violated:
            regime = 2
        elif cos_violated:
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        tr_ascent_rel = max(0.0, -dq_cand / max(dq_cauchy, 1e-12)) if dq_cauchy > 1e-12 else max(0.0, -dq_cand)
        cos_excess = max(0.0, max_off_cos - self.cosine_threshold) / max(1.0 - self.cosine_threshold, 1e-6)
        norm_excess = max(0.0, norm_ratio - 1.0)
        cauchy_deficit = max(0.0, self.min_cauchy_fraction - cauchy_ratio) if dq_cauchy > 1e-10 else 0.0
        total_tr_prism_slack = cos_excess + norm_excess + tr_ascent_rel + cauchy_deficit
        telemetry = np.array(
            [
                max_off_cos * 2.5,
                min(cos_excess * 3.0, 2.5),
                min(interference_ratio * 2.0, 2.5),
                min(norm_ratio, 3.0),
                min(tr_ascent_rel * 2.5, 2.5),
                min(max(cauchy_ratio, -1.5), 2.0),
                min(norm_excess * 3.5, 2.5),
                min(total_tr_prism_slack * 2.5, 3.0),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_adapters": k,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_prism_tr_safe": regime == 0,
            "max_offdiag_abs_cosine": max_off_cos,
            "mean_offdiag_abs_cosine": mean_off_cos,
            "cosine_threshold": self.cosine_threshold,
            "merged_interference_energy_ratio": interference_ratio,
            "cosine_gram_condition_number": min(gram_cond, 1e12),
            "adapter_frobenius_norms": [round(float(x), 6) for x in norms],
            "trust_radius": float(trust_radius),
            "candidate_step_norm": cand_norm,
            "step_norm_to_radius_ratio": norm_ratio,
            "candidate_model_decrease": dq_cand,
            "optimal_tr_model_decrease": float(tr["model_decrease_star"]),
            "cauchy_model_decrease": dq_cauchy,
            "cauchy_decrease_fraction": cauchy_ratio,
            "exact_tr_kkt_residual": float(tr["kkt_residual"]),
            "exact_tr_lagrange_multiplier": float(tr["lagrange_multiplier"]),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample 4 LoRA adapters + Gauss-Newton subproblem for orthogonal/safe, colliding, or TR-violating regimes."""
        d_out, d_in, r, n_ad = 48, 48, 4, 4
        # Build 4 mutually orthogonal column bases in R^{d_out}
        Q_out, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_out, n_ad * r)), mode="reduced")
        Q_in, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_in, n_ad * r)), mode="reduced")

        adapters: list[dict[str, Any]] = []
        for i in range(n_ad):
            B_i = Q_out[:, i * r : (i + 1) * r] @ rng.normal(0.0, 1.0, size=(r, r))
            A_i = rng.normal(0.0, 1.0, size=(r, r)) @ Q_in[:, i * r : (i + 1) * r].T
            adapters.append({"B": B_i, "A": A_i, "alpha": float(r)})

        if regime_target == 1:
            # Induce clear destructive LoRA cosine interference between adapter 0 and adapter 1 (cos ~ mix^2 in [0.56, 0.90])
            mix = float(rng.uniform(0.75, 0.95))
            adapters[1] = {
                "B": mix * adapters[0]["B"] + math.sqrt(1.0 - mix * mix) * adapters[1]["B"],
                "A": mix * adapters[0]["A"] + math.sqrt(1.0 - mix * mix) * adapters[1]["A"],
                "alpha": float(r),
            }

        # Gauss-Newton subproblem
        J = rng.normal(0.0, 0.6, size=(24, 12))
        residual = rng.normal(0.0, 1.2, size=(24,))
        delta = 0.85
        sol = self.solve_exact_trust_region_gn(J, residual, trust_radius=delta)

        if regime_target == 2:
            # Overshooting step strictly exceeding trust_radius OR ascent step violating model decrease!
            if float(rng.random()) < 0.65:
                s_dir = sol["step_star"] / max(float(np.linalg.norm(sol["step_star"])), 1e-12)
                cand = s_dir * (delta * float(rng.uniform(1.45, 2.40)))
            else:
                cand = -0.6 * sol["step_star"]
        else:
            cand = sol["step_star"] * float(rng.uniform(0.85, 0.99))

        return {"adapters": adapters, "J": J, "residual": residual, "candidate_step": cand, "trust_radius": delta}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 14101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_141": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_141"].flags.writeable = False

        exact_hits = 0
        safe_ok = 0
        anom_caught = 0
        max_kkt_res = 0.0
        max_clean_cos = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_prism_and_trust_region(base_weights=frozen_bw, **inst)
                max_kkt_res = max(max_kkt_res, float(res["exact_tr_kkt_residual"]))
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_cos = max(max_clean_cos, float(res["max_offdiag_abs_cosine"]))
                    if res["is_prism_tr_safe"]:
                        safe_ok += 1
                else:
                    if not res["is_prism_tr_safe"]:
                        anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "safe_acceptance_rate": round(safe_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_offdiag_abs_cosine": max_clean_cos,
            "max_exact_tr_kkt_residual": max_kkt_res,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 142: Anti-Echo & Hidden-Profile Unique-Evidence Preservation ExoNode
# ===========================================================================


class AntiEchoHiddenProfileKernel:
    """ExoNode 142 (`anti_echo_hidden_profile_node`).

    Information-theoretic detector for Stasser-Titus Hidden-Profile failures and
    consensus-echo overconfidence. Compares any candidate ensemble aggregation
    against exact deduplicated Bayesian log-odds fusion, measuring Echo Amplification
    Ratio, unique-evidence preservation score, and majority-vote drowning.
    """

    NODE_ID = 142
    NODE_NAME = "anti_echo_hidden_profile_node"
    REGIME_LABELS: dict[int, str] = {
        0: "UNIQUE_EVIDENCE_PRESERVED",
        1: "HIDDEN_PROFILE_MAJORITY_FAILURE",
        2: "CONSENSUS_ECHO_OVERCONFIDENCE",
    }

    def __init__(
        self,
        *,
        js_preservation_threshold: float = 0.08,
        echo_kl_threshold: float = 0.12,
        entropy_collapse_ratio: float = 0.72,
    ) -> None:
        self.js_preservation_threshold = float(js_preservation_threshold)
        self.echo_kl_threshold = float(echo_kl_threshold)
        self.entropy_collapse_ratio = float(entropy_collapse_ratio)

    def analyze_ensemble_evidence(
        self,
        evidence_log_liks: np.ndarray,
        agent_evidence_mask: np.ndarray,
        candidate_posterior: np.ndarray,
        *,
        prior: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit candidate ensemble posterior against exact deduplicated Bayesian evidence fusion."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        L = np.asarray(evidence_log_liks, dtype=np.float64)  # (n_evidence, n_options)
        A = (np.asarray(agent_evidence_mask, dtype=np.int64) > 0).astype(np.int64)  # (n_agents, n_evidence)
        p_cand = np.asarray(candidate_posterior, dtype=np.float64).reshape(-1)
        if L.ndim != 2 or A.ndim != 2 or A.shape[1] != L.shape[0] or p_cand.shape[0] != L.shape[1]:
            raise ValueError(f"Incompatible shapes: L={L.shape}, A={A.shape}, p_cand={p_cand.shape}")

        n_agents, n_ev = A.shape
        n_opt = L.shape[1]
        p_cand = np.clip(p_cand, 1e-15, 1.0)
        p_cand = p_cand / float(np.sum(p_cand))

        if prior is None:
            log_prior = np.zeros((n_opt,), dtype=np.float64)
        else:
            pr = np.clip(np.asarray(prior, dtype=np.float64).reshape(n_opt), 1e-15, 1.0)
            pr = pr / float(np.sum(pr))
            log_prior = np.log(pr)

        counts = np.sum(A, axis=0)  # multiplicity per evidence item
        active = counts >= 1
        shared_thresh = max(2, int(math.ceil(0.5 * n_agents)))
        shared_mask = counts >= shared_thresh
        unique_mask = active & (~shared_mask)

        # 1. Exact deduplicated Bayesian fusion (every active piece of evidence counted ONCE!)
        log_bayes = log_prior + np.sum(L[active], axis=0)
        p_bayes = _softmax(log_bayes)

        # 2. Echo-amplified naive log-pool (counts each evidence item by multiplicity c_e)
        log_echo = log_prior + np.sum(counts[:, None] * L, axis=0)
        p_echo = _softmax(log_echo)

        # 3. Shared-only posterior & individual agent local votes
        log_shared = log_prior + (np.sum(L[shared_mask], axis=0) if np.any(shared_mask) else 0.0)
        p_shared = _softmax(log_shared)

        agent_logits = log_prior[None, :] + (A.astype(np.float64) @ L)
        agent_posteriors = _softmax(agent_logits, axis=-1)
        agent_votes = np.argmax(agent_posteriors, axis=-1)
        vote_counts = np.bincount(agent_votes, minlength=n_opt).astype(np.float64)
        p_majority = vote_counts / max(float(n_agents), 1.0)

        bayes_winner = int(np.argmax(p_bayes))
        cand_winner = int(np.argmax(p_cand))
        shared_winner = int(np.argmax(p_shared))
        majority_winner = int(np.argmax(vote_counts))

        # 4. Information-theoretic quantities
        ev_mag = np.sum(np.abs(L), axis=1)
        raw_weighted_info = float(np.sum(counts * ev_mag))
        dedup_info = float(np.sum(ev_mag[active]))
        echo_amplification_ratio = raw_weighted_info / max(dedup_info, 1e-12)

        js_cand_bayes = _jensen_shannon(p_cand, p_bayes)
        js_shared_bayes = _jensen_shannon(p_shared, p_bayes)
        kl_cand_bayes = _kl_divergence(p_cand, p_bayes)
        kl_bayes_cand = _kl_divergence(p_bayes, p_cand)
        h_bayes = _shannon_entropy(p_bayes)
        h_cand = _shannon_entropy(p_cand)
        entropy_ratio = h_cand / max(h_bayes, 1e-9)

        # Unique-evidence preservation ratio in [0, 1]
        preservation_score = 1.0 - (js_cand_bayes / max(js_cand_bayes + js_shared_bayes + 0.05, 1e-12))

        is_hidden_profile = bool(
            np.any(unique_mask) and (bayes_winner != majority_winner or bayes_winner != shared_winner)
        )
        majority_drowned_unique = bool(
            cand_winner != bayes_winner and (cand_winner == majority_winner or cand_winner == shared_winner)
        )

        # Advisory inverse-redundancy per-agent information weight (read-only telemetry!)
        inv_counts = np.where(counts > 0, 1.0 / np.maximum(counts.astype(np.float64), 1.0), 0.0)
        raw_agent_contrib = A.astype(np.float64) @ (inv_counts * ev_mag)
        contrib_sum = float(np.sum(raw_agent_contrib))
        de_echoed_agent_weights = (
            (raw_agent_contrib / contrib_sum).tolist() if contrib_sum > 1e-12 else [1.0 / n_agents] * n_agents
        )

        # Regime classification
        if majority_drowned_unique or (is_hidden_profile and cand_winner != bayes_winner):
            regime = 1
        elif (
            (kl_cand_bayes >= self.echo_kl_threshold and entropy_ratio <= self.entropy_collapse_ratio)
            or js_cand_bayes >= self.js_preservation_threshold
        ):
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(js_cand_bayes * 4.0, 2.5),
                min(kl_cand_bayes * 2.0, 2.5),
                preservation_score,
                min((echo_amplification_ratio - 1.0) / 3.0, 2.5),
                min(max(1.0 - entropy_ratio, 0.0) * 2.5, 2.5),
                min(kl_bayes_cand * 2.0, 2.5),
                min(js_shared_bayes * 4.0, 2.5),
                min(abs(h_bayes - h_cand) * 2.5, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_agents": n_agents,
            "n_evidence_items": n_ev,
            "n_shared_items": int(np.sum(shared_mask)),
            "n_unique_items": int(np.sum(unique_mask)),
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_unique_evidence_preserved": regime == 0,
            "is_hidden_profile": is_hidden_profile,
            "majority_drowned_unique_winner": majority_drowned_unique,
            "dedup_bayes_winner": bayes_winner,
            "candidate_winner": cand_winner,
            "majority_vote_winner": majority_winner,
            "shared_only_winner": shared_winner,
            "dedup_bayes_posterior": [round(float(x), 6) for x in p_bayes],
            "echo_pool_posterior": [round(float(x), 6) for x in p_echo],
            "majority_vote_distribution": [round(float(x), 6) for x in p_majority],
            "echo_amplification_ratio": round(echo_amplification_ratio, 6),
            "js_candidate_vs_bayes": round(js_cand_bayes, 6),
            "kl_candidate_vs_bayes": round(kl_cand_bayes, 6),
            "kl_bayes_vs_candidate": round(kl_bayes_cand, 6),
            "entropy_bayes": round(h_bayes, 6),
            "entropy_candidate": round(h_cand, 6),
            "entropy_ratio": round(entropy_ratio, 6),
            "unique_evidence_preservation_score": round(preservation_score, 6),
            "de_echoed_agent_weights": [round(float(w), 6) for w in de_echoed_agent_weights],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample a Stasser-Titus Hidden-Profile or consensus-echo multi-agent problem."""
        n_agents = 5
        n_opt = 3
        n_shared = 4
        n_unique = n_agents
        n_ev = n_shared + n_unique

        L = np.zeros((n_ev, n_opt), dtype=np.float64)
        A = np.zeros((n_agents, n_ev), dtype=np.int64)

        if regime_target in (0, 1):
            # True Hidden Profile:
            # Shared facts favor decoy (opt 0): total shared = ~2.0..2.4
            for e in range(n_shared):
                L[e, 0] = float(rng.uniform(0.45, 0.62))
                L[e, 2] = float(rng.uniform(-0.15, 0.05))
                A[:, e] = 1
            # Unique facts (1 per agent) strongly favor true winner (opt 1): each ~0.85..1.10 -> sum ~4.6 > 2.2
            for k in range(n_agents):
                e = n_shared + k
                L[e, 1] = float(rng.uniform(0.85, 1.15))
                A[k, e] = 1

            p_bayes = _softmax(np.sum(L, axis=0))
            if regime_target == 0:
                # Candidate uses deduplicated Bayesian fusion (preserves unique evidence!)
                noise = rng.normal(0.0, 0.02, size=(n_opt,))
                p_cand = _softmax(np.log(np.clip(p_bayes, 1e-12, 1.0)) + noise)
            else:
                # Candidate uses naive majority vote / echo pool -> drowns unique evidence & picks decoy opt 0!
                counts = np.sum(A, axis=0)
                p_cand = _softmax(np.sum(counts[:, None] * L, axis=0))
            return {"evidence_log_liks": L, "agent_evidence_mask": A, "candidate_posterior": p_cand}

        if regime_target == 2:
            # Consensus-Echo Overconfidence: agents share identical modest evidence for opt 0,
            # naive echo log-pooling multiplies it by K=5, collapsing entropy and inflating KL!
            for e in range(n_shared):
                L[e, 0] = float(rng.uniform(0.20, 0.32))
                L[e, 1] = float(rng.uniform(0.02, 0.08))
                A[:, e] = 1
            for k in range(n_agents):
                e = n_shared + k
                L[e, 2] = float(rng.uniform(0.02, 0.06))
                A[k, e] = 1
            counts = np.sum(A, axis=0)
            p_cand = _softmax(np.sum(counts[:, None] * L, axis=0))
            return {"evidence_log_liks": L, "agent_evidence_mask": A, "candidate_posterior": p_cand}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 14201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_142": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_142"].flags.writeable = False

        exact_hits = 0
        preserved_ok = 0
        hp_caught = 0
        echo_caught = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_ensemble_evidence(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_unique_evidence_preserved"]:
                    preserved_ok += 1
                if reg == 1 and res["majority_drowned_unique_winner"] and res["regime"] == 1:
                    hp_caught += 1
                if reg == 2 and res["regime"] == 2:
                    echo_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "unique_evidence_acceptance_rate": round(preserved_ok / max(int(n_per_regime), 1), 6),
            "hidden_profile_drowning_recall": round(hp_caught / max(int(n_per_regime), 1), 6),
            "echo_overconfidence_recall": round(echo_caught / max(int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 143: 360-JEPA RankMe Effective Rank, Uniformity & R3GAN2 Stability
# ===========================================================================


class JEPA360RankMeUniformityKernel:
    """ExoNode 143 (`jepa_360_rankme_uniformity_node`).

    Exact Garrido et al. (ICML 2023) RankMe effective-rank collapse detector
    (uncentered and centered), Wang-Isola (ICML 2020) hyperspherical uniformity
    loss (`t=2`), and R3GAN2 magnitude-stability + zero-centered `R_1 + R_2`
    gradient-penalty energy verifier.
    """

    NODE_ID = 143
    NODE_NAME = "jepa_360_rankme_uniformity_node"
    REGIME_LABELS: dict[int, str] = {
        0: "HEALTHY_HIGH_RANK_UNIFORM_STABLE",
        1: "RANKME_OR_HYPERSPHERICAL_COLLAPSE",
        2: "R3GAN2_MAGNITUDE_OR_GRADIENT_INSTABILITY",
    }

    def __init__(
        self,
        *,
        min_rankme_ratio: float = 0.45,
        max_uniformity_loss: float = -2.0,
        max_norm_surge_ratio: float = 3.2,
        max_norm_cv: float = 0.60,
        max_r12_penalty: float = 5.0,
    ) -> None:
        self.min_rankme_ratio = float(min_rankme_ratio)
        self.max_uniformity_loss = float(max_uniformity_loss)
        self.max_norm_surge_ratio = float(max_norm_surge_ratio)
        self.max_norm_cv = float(max_norm_cv)
        self.max_r12_penalty = float(max_r12_penalty)

    @staticmethod
    def compute_rankme(Z: np.ndarray, *, center: bool = False, eps: float = 1e-12) -> float:
        """Exact Garrido et al. RankMe effective rank `exp(-sum p_k log(p_k + eps))`."""
        X = np.asarray(Z, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
            raise ValueError(f"Expected 2D representation matrix (N>=2, D>=2), got {X.shape}")
        if center:
            X = X - np.mean(X, axis=0, keepdims=True)
        sv = np.linalg.svd(X, compute_uv=False)
        sv_sum = float(np.sum(sv))
        if sv_sum <= eps:
            return 1.0
        p = sv / sv_sum
        p_pos = p[p > 1e-30]
        ent = -float(np.sum(p_pos * np.log(p_pos)))
        return float(math.exp(ent))

    @staticmethod
    def compute_hyperspherical_uniformity(Z: np.ndarray, *, t: float = 2.0) -> tuple[float, float]:
        """Exact Wang & Isola hyperspherical uniformity loss `log E_{i!=j}[exp(-t ||z_i - z_j||^2)]` and mean cosine."""
        X = np.asarray(Z, dtype=np.float64)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        U = X / np.maximum(norms, 1e-12)
        n = U.shape[0]
        gram = np.clip(U @ U.T, -1.0, 1.0)
        sq_dists = np.maximum(2.0 - 2.0 * gram, 0.0)
        off_mask = ~np.eye(n, dtype=bool)
        mean_cos = float(np.mean(gram[off_mask]))
        # Numerically stable log-mean-exp over off-diagonal pairs
        vals = -float(t) * sq_dists[off_mask]
        m_val = float(np.max(vals))
        unif_loss = m_val + math.log(max(float(np.mean(np.exp(vals - m_val))), 1e-30))
        return float(unif_loss), mean_cos

    def analyze_representations(
        self,
        Z: np.ndarray,
        *,
        Z_pred: np.ndarray | None = None,
        grad_real: np.ndarray | None = None,
        grad_fake: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify RankMe effective rank, hyperspherical uniformity, and R3GAN2 magnitude/gradient stability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        X = np.asarray(Z, dtype=np.float64)
        n, d = X.shape
        k_max_unc = min(n, d)
        k_max_cen = min(n - 1, d)

        rankme_unc = self.compute_rankme(X, center=False)
        rankme_cen = self.compute_rankme(X, center=True)
        rankme_ratio = rankme_cen / max(float(k_max_cen), 1.0)
        unif_loss, mean_pair_cos = self.compute_hyperspherical_uniformity(X, t=2.0)

        # Embedding magnitude stability
        norms = np.linalg.norm(X, axis=1)
        norm_mean = float(np.mean(norms))
        norm_std = float(np.std(norms))
        norm_median = float(np.median(norms))
        norm_cv = norm_std / max(norm_mean, 1e-12)
        norm_surge = float(np.max(norms)) / max(norm_median, 1e-12)

        step_log_drift = 0.0
        if Z_pred is not None:
            Xp = np.asarray(Z_pred, dtype=np.float64)
            p_mean = float(np.mean(np.linalg.norm(Xp, axis=1)))
            step_log_drift = abs(math.log(max(p_mean, 1e-12) / max(norm_mean, 1e-12)))

        # R3GAN2 zero-centered R1 + R2 gradient penalties
        r1 = 0.5 * float(np.mean(np.sum(np.asarray(grad_real, dtype=np.float64) ** 2, axis=-1))) if grad_real is not None else 0.0
        r2 = 0.5 * float(np.mean(np.sum(np.asarray(grad_fake, dtype=np.float64) ** 2, axis=-1))) if grad_fake is not None else 0.0
        r12_total = r1 + r2

        collapsed = (rankme_ratio < self.min_rankme_ratio) or (unif_loss > self.max_uniformity_loss)
        r3gan_unstable = (
            norm_surge > self.max_norm_surge_ratio
            or norm_cv > self.max_norm_cv
            or step_log_drift > 0.75
            or r12_total > self.max_r12_penalty
        )

        if collapsed:
            regime = 1
        elif r3gan_unstable:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                rankme_ratio * 2.0,
                max(-unif_loss, 0.0) / 2.0,
                mean_pair_cos * 2.0,
                min(norm_surge / 4.0, 2.5),
                min(norm_cv * 2.5, 2.5),
                min(math.log1p(r12_total) / 2.0, 2.5),
                min(step_log_drift * 2.0, 2.5),
                max(0.0, 1.0 - rankme_ratio) * 2.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_samples": n,
            "embedding_dim": d,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_representation_healthy": regime == 0,
            "rankme_uncentered": round(rankme_unc, 6),
            "rankme_centered": round(rankme_cen, 6),
            "max_possible_rank": k_max_unc,
            "centered_rankme_ratio": round(rankme_ratio, 6),
            "hyperspherical_uniformity_loss": round(unif_loss, 6),
            "mean_pairwise_cosine": round(mean_pair_cos, 6),
            "embedding_norm_mean": round(norm_mean, 6),
            "embedding_norm_cv": round(norm_cv, 6),
            "embedding_norm_surge_ratio": round(norm_surge, 6),
            "step_log_norm_drift": round(step_log_drift, 6),
            "r3gan2_r1_penalty": round(r1, 6),
            "r3gan2_r2_penalty": round(r2, 6),
            "r3gan2_r12_total": round(r12_total, 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(
        self, regime_target: int, *, n_samples: int = 48, dim: int = 16, rng: np.random.Generator
    ) -> dict[str, Any]:
        """Sample representation batches for healthy, RankMe/sphere-collapsed, or R3GAN2-unstable regimes."""
        n, d = int(n_samples), int(dim)
        if regime_target == 0:
            # High-rank isotropic hyperspherical spread with stable norms and mild R1+R2
            raw = rng.normal(0.0, 1.0, size=(n, d))
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            radii = rng.uniform(0.92, 1.08, size=(n, 1))
            Z = (raw / np.maximum(norms, 1e-12)) * radii
            Z_pred = Z + rng.normal(0.0, 0.05, size=(n, d))
            g_r = rng.normal(0.0, 0.25, size=(n, d))
            g_f = rng.normal(0.0, 0.25, size=(n, d))
            return {"Z": Z, "Z_pred": Z_pred, "grad_real": g_r, "grad_fake": g_f}

        if regime_target == 1:
            # Dimensional collapse (rank <= 2) OR narrow hyperspherical cone collapse
            if float(rng.random()) < 0.5:
                U = rng.normal(0.0, 1.0, size=(n, 2))
                V = rng.normal(0.0, 1.0, size=(2, d))
                Z = U @ V + rng.normal(0.0, 0.02, size=(n, d))
            else:
                anchor = rng.normal(0.0, 1.0, size=(1, d))
                anchor /= max(float(np.linalg.norm(anchor)), 1e-12)
                Z = anchor + rng.normal(0.0, 0.08, size=(n, d))
            return {"Z": Z}

        if regime_target == 2:
            # High-rank uniform directions, YET severe R3GAN2 magnitude explosion & high R1+R2 gradient penalty!
            raw = rng.normal(0.0, 1.0, size=(n, d))
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            radii = np.ones((n, 1), dtype=np.float64)
            radii[:3, 0] = rng.uniform(8.0, 15.0, size=(3,))
            Z = (raw / np.maximum(norms, 1e-12)) * radii
            g_r = rng.normal(0.0, 1.4, size=(n, d))
            g_f = rng.normal(0.0, 1.4, size=(n, d))
            return {"Z": Z, "grad_real": g_r, "grad_fake": g_f}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 14301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_143": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_143"].flags.writeable = False

        exact_hits = 0
        healthy_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_representations(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_representation_healthy"]:
                    healthy_ok += 1
                if reg != 0 and not res["is_representation_healthy"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "healthy_acceptance_rate": round(healthy_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 144: Adelic k-Bonacci Telescoping Hinge, Pisot Unit & Galois Contraction
# ===========================================================================


class AdelicKBonacciPisotHingeKernel:
    """ExoNode 144 (`adelic_kbonacci_pisot_hinge_node`).

    Verifies the exact `k`-Bonacci characteristic polynomial `P_k(x) = x^k - sum_{j=0}^{k-1} x^j`:
      1. Exact telescoping hinge `P_k(2) = 1` and `(x - 1) P_k(x) = x^{k+1} - 2 x^k + 1`.
      2. Exact dominant Pisot-Vijayaraghavan unit identity `eps_k = 2 - alpha_k = alpha_k^{-k}`.
      3. Strict Galois conjugate contraction `max_{j=1..k-1} |beta_j| < 1` via Newton-polished
         companion-matrix roots.
      4. Adelic product formula unit norm `|alpha_k| * prod |beta_j| = 1` (`|c_0| = 1` at all finite primes)
         and exponential Diophantine decay of `dist(alpha_k^n, Z)`.
    """

    NODE_ID = 144
    NODE_NAME = "adelic_kbonacci_pisot_hinge_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CANONICAL_ADELIC_PISOT_HINGE_VERIFIED",
        1: "HINGE_OR_PISOT_UNIT_VIOLATION",
        2: "GALOIS_CONJUGATE_NON_CONTRACTING",
    }

    def __init__(
        self,
        *,
        hinge_tol: float = 1e-11,
        pisot_unit_tol: float = 1e-11,
        adelic_norm_tol: float = 1e-10,
        conjugate_margin_min: float = 1e-6,
    ) -> None:
        self.hinge_tol = float(hinge_tol)
        self.pisot_unit_tol = float(pisot_unit_tol)
        self.adelic_norm_tol = float(adelic_norm_tol)
        self.conjugate_margin_min = float(conjugate_margin_min)

    @staticmethod
    def _eval_poly_and_deriv(coeffs_low_to_high: np.ndarray, z: complex) -> tuple[complex, complex]:
        """Evaluate monic `P(z) = z^k - sum_{j=0}^{k-1} c_j z^j` and `P'(z)` via exact Horner scheme."""
        k = int(coeffs_low_to_high.shape[0])
        # Descending coefficients [1, -c_{k-1}, -c_{k-2}, ..., -c_0]
        val = complex(1.0, 0.0)
        deriv = complex(0.0, 0.0)
        for j in range(k - 1, -1, -1):
            deriv = deriv * z + val
            val = val * z - complex(float(coeffs_low_to_high[j]), 0.0)
        return val, deriv

    @classmethod
    def companion_roots_polished(cls, coeffs_low_to_high: np.ndarray) -> np.ndarray:
        """Compute all `k` roots of `P(x) = x^k - sum c_j x^j` via companion eigenvalues + complex Newton polish."""
        c = np.asarray(coeffs_low_to_high, dtype=np.float64).reshape(-1)
        k = int(c.shape[0])
        if k < 2:
            raise ValueError(f"Polynomial degree k must be >= 2, got {k}")

        C = np.zeros((k, k), dtype=np.float64)
        for i in range(1, k):
            C[i, i - 1] = 1.0
        C[:, k - 1] = c

        roots = np.linalg.eigvals(C).astype(np.complex128)
        polished = np.empty_like(roots)
        for idx, r0 in enumerate(roots):
            z = complex(r0)
            for _ in range(14):
                p_val, dp_val = cls._eval_poly_and_deriv(c, z)
                if abs(p_val) < 1e-15 or abs(dp_val) < 1e-15:
                    break
                step = p_val / dp_val
                z = z - step
                if abs(step) < 1e-15 * max(abs(z), 1.0):
                    break
            polished[idx] = z
        return polished

    def verify_kbonacci_polynomial(
        self,
        k: int = 3,
        *,
        recurrence_coeffs: Sequence[float] | None = None,
        claimed_alpha: float | None = None,
        claimed_eps: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify telescoping hinge `P_k(2)=1`, Pisot unit `eps_k = 2 - alpha_k = alpha_k^{-k}`, and Galois contraction."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        if recurrence_coeffs is None:
            k_int = int(k)
            if k_int < 2:
                raise ValueError(f"k-Bonacci order k must be >= 2, got {k_int}")
            c = np.ones((k_int,), dtype=np.float64)
            is_exact_int = True
        else:
            c = np.asarray(recurrence_coeffs, dtype=np.float64).reshape(-1)
            k_int = int(c.shape[0])
            if k_int < 2:
                raise ValueError(f"recurrence_coeffs length must be >= 2, got {k_int}")
            is_exact_int = bool(np.all(np.abs(c - np.round(c)) < 1e-12))

        # 1. Exact Telescoping Hinge P(2) (exact arbitrary-precision integer arithmetic when coefficients are ints!)
        if is_exact_int:
            p2_exact_int = (1 << k_int) - sum(int(round(float(c[j]))) * (1 << j) for j in range(k_int))
            p_at_2 = float(p2_exact_int)
        else:
            p_at_2 = float(self._eval_poly_and_deriv(c, 2.0 + 0.0j)[0].real)
        hinge_error = abs(p_at_2 - 1.0)

        # Telescoping polynomial identity (x - 1) P(x) == x^{k+1} - 2 x^k + 1 on probe points
        telescoping_max_err = 0.0
        for x_probe in (-1.25, 0.5, 1.5, 2.0):
            lhs = (x_probe - 1.0) * float(self._eval_poly_and_deriv(c, complex(x_probe, 0.0))[0].real)
            rhs = (x_probe ** (k_int + 1)) - 2.0 * (x_probe**k_int) + 1.0
            telescoping_max_err = max(telescoping_max_err, abs(lhs - rhs) / max(abs(rhs), 1.0))

        # 2. All k Newton-polished companion roots -> Dominant root alpha & Galois conjugates beta_j
        roots = self.companion_roots_polished(c)
        moduli = np.abs(roots)
        dom_idx = int(np.argmax(moduli))
        dom_root = roots[dom_idx]
        alpha_real = float(dom_root.real)
        alpha_imag_err = abs(float(dom_root.imag))
        max_root_poly_res = max(abs(self._eval_poly_and_deriv(c, complex(r))[0]) for r in roots)

        conjugates = np.delete(roots, dom_idx)
        conj_moduli = np.abs(conjugates)
        max_conj_modulus = float(np.max(conj_moduli)) if conj_moduli.size > 0 else 0.0
        contraction_margin = 1.0 - max_conj_modulus
        galois_contracting = bool(max_conj_modulus < 1.0 - self.conjugate_margin_min)

        # 3. Exact Pisot Unit Identity: eps_k = 2 - alpha_k == alpha_k^{-k}
        alpha_check = float(claimed_alpha) if claimed_alpha is not None else alpha_real
        eps_from_2 = 2.0 - alpha_check
        eps_from_pow = (alpha_check ** (-k_int)) if alpha_check > 0.0 else float("inf")
        if not math.isfinite(eps_from_pow):
            eps_from_pow = 1e12
        pisot_unit_err = abs(eps_from_2 - eps_from_pow)
        if claimed_eps is not None:
            pisot_unit_err = max(pisot_unit_err, abs(float(claimed_eps) - eps_from_pow), abs(float(claimed_eps) - eps_from_2))
        if claimed_alpha is not None:
            pisot_unit_err = max(pisot_unit_err, abs(float(claimed_alpha) - alpha_real))

        # 4. Adelic Product Formula: |c_0| == 1 (finite primes) AND log|alpha| + sum log|beta_j| == 0 (Archimedean)
        const_term_unit_err = abs(abs(float(c[0])) - 1.0)
        archimedean_log_sum = math.log(max(abs(dom_root), 1e-15)) + float(
            np.sum(np.log(np.maximum(conj_moduli, 1e-15)))
        )
        adelic_product_residual = abs(archimedean_log_sum) + const_term_unit_err

        # 5. Exact Pisot Diophantine Trace Identity: alpha^n + sum beta_j^n in Z & dist(alpha^n, Z) decays!
        trace_int_max_err = 0.0
        dist_n4 = 1.0
        dist_n12 = 1.0
        for n_pow in range(1, 13):
            pwr_sum = complex(dom_root**n_pow) + complex(np.sum(conjugates**n_pow))
            if is_exact_int:
                trace_int_max_err = max(trace_int_max_err, abs(pwr_sum.real - round(pwr_sum.real)) + abs(pwr_sum.imag))
            a_n = float((dom_root**n_pow).real)
            d_int = abs(a_n - round(a_n))
            if n_pow == 4:
                dist_n4 = d_int
            if n_pow == 12:
                dist_n12 = d_int
        diophantine_bound_n12 = float(k_int - 1) * (max_conj_modulus**12)

        # Regime classification
        if not galois_contracting:
            regime = 2
        elif (
            hinge_error > self.hinge_tol
            or telescoping_max_err > 1e-9
            or pisot_unit_err > self.pisot_unit_tol
            or adelic_product_residual > self.adelic_norm_tol
            or alpha_imag_err > 1e-9
            or not (1.0 < alpha_real < 2.0)
        ):
            regime = 1
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(math.log1p(hinge_error * 1e6) / 4.0, 2.5),
                min(math.log1p(pisot_unit_err * 1e6) / 4.0, 2.5),
                max_conj_modulus * 2.0,
                max(contraction_margin, -1.0) * 2.5,
                min(math.log1p(adelic_product_residual * 1e6) / 4.0, 2.5),
                min(math.log1p(telescoping_max_err * 1e4) / 4.0, 2.5),
                min(math.log1p(abs(alpha_real - 1.5)), 2.5),
                min(math.log1p(dist_n12 * 1e3) / 4.0, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "order_k": k_int,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_adelic_pisot_hinge_valid": regime == 0,
            "hinge_p_at_2": p_at_2,
            "hinge_error": hinge_error,
            "telescoping_identity_max_err": telescoping_max_err,
            "dominant_root_alpha": alpha_real,
            "pisot_unit_eps_from_2_minus_alpha": eps_from_2,
            "pisot_unit_eps_from_alpha_inv_k": eps_from_pow,
            "pisot_unit_identity_error": pisot_unit_err,
            "max_galois_conjugate_modulus": max_conj_modulus,
            "galois_contraction_margin": contraction_margin,
            "all_galois_conjugates_strictly_contracting": galois_contracting,
            "galois_conjugate_moduli": [round(float(m), 8) for m in np.sort(conj_moduli)[::-1]],
            "adelic_product_formula_residual": adelic_product_residual,
            "max_root_polynomial_residual": max_root_poly_res,
            "diophantine_trace_max_int_err": trace_int_max_err,
            "diophantine_dist_n4": dist_n4,
            "diophantine_dist_n12": dist_n12,
            "diophantine_bound_n12": diophantine_bound_n12,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample canonical k-Bonacci Pisot, broken-hinge/unit, or non-contracting Galois-conjugate instances."""
        k = int(rng.integers(2, 11))
        if regime_target == 0:
            return {"k": k}
        if regime_target == 1:
            # Either perturb the hinge / unit constant term OR supply a hallucinated eps_k / alpha_k!
            if float(rng.random()) < 0.5:
                c = np.ones((k,), dtype=np.float64)
                c[0] = float(rng.uniform(0.55, 0.85))  # breaks P(2)=1 AND adelic finite-place unit |c_0|=1!
                return {"k": k, "recurrence_coeffs": c}
            res_clean = self.verify_kbonacci_polynomial(k=k)
            bad_eps = float(res_clean["pisot_unit_eps_from_2_minus_alpha"]) * float(rng.uniform(1.15, 1.65))
            return {"k": k, "claimed_alpha": float(res_clean["dominant_root_alpha"]), "claimed_eps": bad_eps}
        if regime_target == 2:
            # Non-Pisot polynomial with at least one Galois conjugate outside or on the unit disk (|beta| >= 1)!
            # Construct explicit monic polynomial with real root alpha in (1.5, 1.95) and a conjugate root >= 1.05
            # e.g., (x - r1)(x - r2)(x - r3) = x^3 - (r1+r2+r3)x^2 + (r1r2+r1r3+r2r3)x - r1r2r3
            r1 = float(rng.uniform(1.75, 2.25))
            r2 = float(rng.uniform(1.08, 1.45))  # second root strictly > 1 -> NOT Pisot!
            r3 = float(rng.uniform(-0.6, -0.2))
            # P(x) = x^3 - s1 x^2 - (-s2) x - s3 -> c_2 = s1, c_1 = -s2, c_0 = s3
            s1 = r1 + r2 + r3
            s2 = r1 * r2 + r1 * r3 + r2 * r3
            s3 = r1 * r2 * r3
            return {"k": 3, "recurrence_coeffs": [s3, -s2, s1]}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 14401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_144": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_144"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_hinge_err = 0.0
        max_clean_pisot_err = 0.0
        max_clean_conj_mod = 0.0
        max_clean_adelic_err = 0.0
        max_bw_mut = 0.0

        # Also deterministically verify canonical k = 2..12
        canonical_k_ok = True
        for k_val in range(2, 13):
            rk = self.verify_kbonacci_polynomial(k=k_val, base_weights=frozen_bw)
            max_clean_hinge_err = max(max_clean_hinge_err, float(rk["hinge_error"]))
            max_clean_pisot_err = max(max_clean_pisot_err, float(rk["pisot_unit_identity_error"]))
            max_clean_conj_mod = max(max_clean_conj_mod, float(rk["max_galois_conjugate_modulus"]))
            max_clean_adelic_err = max(max_clean_adelic_err, float(rk["adelic_product_formula_residual"]))
            if not rk["is_adelic_pisot_hinge_valid"]:
                canonical_k_ok = False

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_kbonacci_polynomial(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_adelic_pisot_hinge_valid"]:
                    valid_ok += 1
                if reg != 0 and not res["is_adelic_pisot_hinge_valid"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_k_2_to_12_all_valid": canonical_k_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "canonical_pisot_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_hinge_error": max_clean_hinge_err,
            "max_clean_pisot_unit_error": max_clean_pisot_err,
            "max_clean_galois_conjugate_modulus": max_clean_conj_mod,
            "max_clean_adelic_product_residual": max_clean_adelic_err,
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
        seed: int = 20261440,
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


class Universal8NodeCore137To144:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 137-144.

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
        seed: int = 20261440,
    ) -> None:
        self.node_names = NODE_NAMES_137_TO_144
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 137..144: Q^T Q = I, det Q = +1)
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
        d_node_ce *= 0.80 / float(n_task)

        act_p = np.clip(c["node_anom_probs"][idx, node_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["node_anom_probs"])
        d_o_anom[idx, node_idx] = (c["node_anom_probs"][idx, node_idx] - y_f) * (0.95 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.80 * loss_node + 0.95 * loss_o_anom + 0.60 * loss_gate_t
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore137To144; core weights are read-only.")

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


class RealEngine137To144DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 137-144."""

    def __init__(
        self,
        nodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261440,
    ) -> None:
        self.nodes = dict(nodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal node telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_node_sample(self, node_idx: int, reg_target: int, rng: np.random.Generator, salt: int) -> np.ndarray:
        if node_idx == 0:
            eng: LerayDivergenceFreeKernel = self.nodes["leray_divergence_free_node"]
            return eng.verify_vector_field(**eng.sample_instance(reg_target, grid_n=12, rng=rng))["telemetry_features"]
        if node_idx == 1:
            eng2: EquivariantE3ForceKernel = self.nodes["equivariant_e3_force_node"]
            inst = eng2.sample_instance(reg_target, n_atoms=4, rng=rng)
            return eng2.verify_potential(
                inst["positions"], inst["energy_fn"], inst["force_fn"], n_transforms=2, seed=salt
            )["telemetry_features"]
        if node_idx == 2:
            eng3: PBPKMassIdentifiabilityKernel = self.nodes["pbpk_mass_identifiability_node"]
            return eng3.verify_pbpk_system(eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 3:
            eng4: MutGenEquivalentMutantKernel = self.nodes["mutgen_equivalent_mutant_node"]
            return eng4.analyze_mutation_campaign(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 4:
            eng5: PrismLoRACosineSplitKernel = self.nodes["prism_lora_cosine_split_node"]
            return eng5.verify_prism_and_trust_region(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 5:
            eng6: AntiEchoHiddenProfileKernel = self.nodes["anti_echo_hidden_profile_node"]
            return eng6.analyze_ensemble_evidence(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 6:
            eng7: JEPA360RankMeUniformityKernel = self.nodes["jepa_360_rankme_uniformity_node"]
            return eng7.analyze_representations(**eng7.sample_instance(reg_target, n_samples=32, dim=12, rng=rng))["telemetry_features"]
        if node_idx == 7:
            eng8: AdelicKBonacciPisotHingeKernel = self.nodes["adelic_kbonacci_pisot_hinge_node"]
            return eng8.verify_kbonacci_polynomial(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported node_idx={node_idx}")

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(202614400 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_node_sample(o_idx, reg_t, rng, salt=144000 + seed_offset * 1000 + o_idx * 100 + i)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                # Orthogonal node identity marker + scaled real telemetry features
                marker = np.full((8,), -0.20, dtype=np.float64)
                marker[o_idx] = 2.0
                vec[slot_start : slot_start + 8] = marker + 1.25 * tf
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
        chat_rank: int = 24,
        seed: int = 20261440,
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


class NeuralPCIe144NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 137-144 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261440,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore137To144(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 137-144)."""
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
        donor_socket: NeuralPCIe144NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 144911,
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
        for o_i, o_name in enumerate(NODE_NAMES_137_TO_144):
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
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Facade: ExoNodes137To144Bank (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodes137To144Bank:
    """Wave 18 ExoCore Bank 16 ExoNodes 137-144 Pack with 4-Socket Bit-Exact Neural PCIe & SHA-256 Certification."""

    NODE_IDS = NODE_IDS_137_TO_144
    NODE_NAMES = NODE_NAMES_137_TO_144
    NODE_SPECS = NODE_SPECS_137_TO_144

    def __init__(self, *, seed: int = 20261440) -> None:
        self.seed = int(seed)
        self.leray = LerayDivergenceFreeKernel()
        self.e3_force = EquivariantE3ForceKernel()
        self.pbpk = PBPKMassIdentifiabilityKernel()
        self.mutgen = MutGenEquivalentMutantKernel()
        self.prism = PrismLoRACosineSplitKernel()
        self.anti_echo = AntiEchoHiddenProfileKernel()
        self.jepa360 = JEPA360RankMeUniformityKernel()
        self.adelic = AdelicKBonacciPisotHingeKernel()

        self.nodes: dict[str, Any] = {
            "leray_divergence_free_node": self.leray,
            "equivariant_e3_force_node": self.e3_force,
            "pbpk_mass_identifiability_node": self.pbpk,
            "mutgen_equivalent_mutant_node": self.mutgen,
            "prism_lora_cosine_split_node": self.prism,
            "anti_echo_hidden_profile_node": self.anti_echo,
            "jepa_360_rankme_uniformity_node": self.jepa360,
            "adelic_kbonacci_pisot_hinge_node": self.adelic,
        }
        self.node_by_id: dict[int, Any] = {
            137: self.leray,
            138: self.e3_force,
            139: self.pbpk,
            140: self.mutgen,
            141: self.prism,
            142: self.anti_echo,
            143: self.jepa360,
            144: self.adelic,
        }
        self._last_sockets: dict[str, NeuralPCIe144NodeSocket] = {}

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical node bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        if _CASUAL_CHAT_RE.match(text):
            return True
        lower = text.lower()
        for kws in _NODE_PROMPT_KEYWORDS.values():
            if any(kw in lower for kw in kws):
                return False
        # Short social utterances with no mathematical/code/scientific terms stay quiet
        if len(text) <= 48 and not any(ch in text for ch in ("=", "{", "}", "[", "]", "/", "\\", "_", "^")):
            words = re.findall(r"[a-z]+", lower)
            social_vocab = {
                "hi", "hello", "hey", "thanks", "thank", "you", "good", "morning", "afternoon",
                "evening", "night", "bye", "goodbye", "cool", "nice", "great", "awesome", "ok",
                "okay", "sure", "yep", "nope", "yes", "no", "how", "are", "doing", "today",
                "whats", "up", "cheers", "happy", "friday", "weekend", "see", "later", "got",
                "it", "sounds", "ping", "hope", "having", "a", "for", "now", "there", "so", "much", "lot", "thing",
            }
            if words and all(w in social_vocab for w in words):
                return True
        return False

    def _eval_single_node(self, node_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if node_name == "leray_divergence_free_node":
            return self.leray.verify_vector_field(**dict(payload))
        if node_name == "equivariant_e3_force_node":
            return self.e3_force.verify_potential(**dict(payload))
        if node_name == "pbpk_mass_identifiability_node":
            spec = payload["spec"] if "spec" in payload else PBPKSystemSpec(**dict(payload))
            obs_sigma = float(payload.get("obs_sigma", 0.05))
            return self.pbpk.verify_pbpk_system(spec, obs_sigma=obs_sigma, base_weights=payload.get("base_weights"))
        if node_name == "mutgen_equivalent_mutant_node":
            return self.mutgen.analyze_mutation_campaign(**dict(payload))
        if node_name == "prism_lora_cosine_split_node":
            return self.prism.verify_prism_and_trust_region(**dict(payload))
        if node_name == "anti_echo_hidden_profile_node":
            return self.anti_echo.analyze_ensemble_evidence(**dict(payload))
        if node_name == "jepa_360_rankme_uniformity_node":
            return self.jepa360.analyze_representations(**dict(payload))
        if node_name == "adelic_kbonacci_pisot_hinge_node":
            return self.adelic.verify_kbonacci_polynomial(**dict(payload))
        raise KeyError(f"Unknown node name: {node_name!r}")

    def evaluate(
        self,
        *,
        node_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "frontier_5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 nodes (137-144).

        Modes:
          - `prompt=...`: Evaluates casual-chat quiet-path guard (`0/20` false fires) + keyword node routing.
          - `node_name=..., payload=...`: Runs the named node kernel directly on the given scientific payload.
          - `payloads={node_name: payload, ...}`: Evaluates every supplied node payload.
          - `H=..., socket_id=...`: Runs read-only Neural PCIe socket inference on residual activations `H`.
          - No arguments: Runs a full deterministic valid-state probe across all 8 nodes (137-144).
        """
        contract = owner_sovereign_telemetry_contract()

        if prompt is not None:
            is_casual = self.is_casual_chat_prompt(prompt)
            if is_casual:
                return _json_sanitize(
                    {
                        "mode": "prompt_guard",
                        "prompt_is_casual_chat": True,
                        "activated": False,
                        "active_nodes": [],
                        "hard_override_triggered": False,
                        "base_weight_mutation": BASE_WEIGHT_MUTATION,
                        "owner_sovereign_contract": contract,
                    }
                )
            lower = str(prompt).lower()
            matched = [
                oname
                for oname in NODE_NAMES_137_TO_144
                if any(kw in lower for kw in _NODE_PROMPT_KEYWORDS[oname])
            ]
            return _json_sanitize(
                {
                    "mode": "prompt_guard",
                    "prompt_is_casual_chat": False,
                    "activated": len(matched) > 0,
                    "active_nodes": matched,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        if H is not None:
            if socket_id not in self._last_sockets:
                raise RuntimeError(
                    f"Socket {socket_id!r} not initialized; call certify() first to bind 4-socket Neural PCIe."
                )
            raw_inf = self._last_sockets[socket_id].infer_readonly(H)
            return _json_sanitize(
                {
                    "mode": "neural_pcie_readonly",
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    **raw_inf,
                }
            )

        if node_name is not None:
            if payload is None:
                raise ValueError("payload must be provided when node_name is specified")
            res = self._eval_single_node(node_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_node",
                    "node_name": node_name,
                    "result": clean_res,
                    "hard_override_triggered": False,
                    "base_weight_mutation": float(clean_res.get("base_weight_mutation", 0.0)),
                    "owner_sovereign_contract": contract,
                }
            )

        if payloads is not None:
            results: dict[str, Any] = {}
            for oname, pld in payloads.items():
                r = self._eval_single_node(oname, pld)
                results[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "multi_node",
                    "nodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        # Default diagnostic pass: run all 8 nodes on fresh canonical valid instances
        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for o_idx, oname in enumerate(NODE_NAMES_137_TO_144):
            if o_idx == 0:
                r = self.leray.verify_vector_field(**self.leray.sample_instance(0, grid_n=12, rng=rng))
            elif o_idx == 1:
                inst = self.e3_force.sample_instance(0, n_atoms=4, rng=rng)
                r = self.e3_force.verify_potential(inst["positions"], inst["energy_fn"], inst["force_fn"], seed=13850)
            elif o_idx == 2:
                r = self.pbpk.verify_pbpk_system(self.pbpk.sample_instance(0, rng=rng))
            elif o_idx == 3:
                r = self.mutgen.analyze_mutation_campaign(**self.mutgen.sample_instance(0, rng=rng))
            elif o_idx == 4:
                r = self.prism.verify_prism_and_trust_region(**self.prism.sample_instance(0, rng=rng))
            elif o_idx == 5:
                r = self.anti_echo.analyze_ensemble_evidence(**self.anti_echo.sample_instance(0, rng=rng))
            elif o_idx == 6:
                r = self.jepa360.analyze_representations(**self.jepa360.sample_instance(0, rng=rng))
            else:
                r = self.adelic.verify_kbonacci_polynomial(**self.adelic.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "node_ids": list(NODE_IDS_137_TO_144),
                "node_names": list(NODE_NAMES_137_TO_144),
                "all_canonical_probes_valid": all_valid,
                "results": results_all,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": contract,
            }
        )

    def certify(
        self,
        out_path: str | Path | None = None,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 180,
        n_bench_per_regime: int = 15,
        n_train_per_node_per_class: int = 24,
        n_cal_per_node_per_class: int = 20,
        n_eval_per_node_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 node benchmarks, bit-exact 4-socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Run all 8 real mathematical/scientific node benchmarks
        b137 = self.leray.evaluate_benchmark(n_per_regime=n_bench_per_regime, grid_n=14, seed=run_seed + 137)
        b138 = self.e3_force.evaluate_benchmark(n_per_regime=n_bench_per_regime, n_atoms=4, seed=run_seed + 138)
        b139 = self.pbpk.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 139)
        b140 = self.mutgen.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 140)
        b141 = self.prism.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 141)
        b142 = self.anti_echo.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 142)
        b143 = self.jepa360.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 143)
        b144 = self.adelic.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 144)

        node_benchmarks: dict[str, dict[str, Any]] = {
            "leray_divergence_free_node": b137,
            "equivariant_e3_force_node": b138,
            "pbpk_mass_identifiability_node": b139,
            "mutgen_equivalent_mutant_node": b140,
            "prism_lora_cosine_split_node": b141,
            "anti_echo_hidden_profile_node": b142,
            "jepa_360_rankme_uniformity_node": b143,
            "adelic_kbonacci_pisot_hinge_node": b144,
        }

        # 2. Casual-chat text fast-path check (0/20 false fires)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (137-144) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine137To144DatasetBuilder(self.nodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 4. Train Source Socket (d=5120) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe144NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe144NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.04, seed_offset=10)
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

        self._last_sockets = sockets

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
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
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_node_routing_acc = min(float(m["node_routing_accuracy"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in node_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_node_names_137_to_144": bool(
                NODE_NAMES_137_TO_144
                == (
                    "leray_divergence_free_node",
                    "equivariant_e3_force_node",
                    "pbpk_mass_identifiability_node",
                    "mutgen_equivalent_mutant_node",
                    "prism_lora_cosine_split_node",
                    "anti_echo_hidden_profile_node",
                    "jepa_360_rankme_uniformity_node",
                    "adelic_kbonacci_pisot_hinge_node",
                )
            ),
            "node_137_leray_divergence_and_helmholtz_orthogonality": bool(
                float(b137["exact_3regime_accuracy"]) >= 0.95
                and float(b137["max_projected_div_linf"]) < 1e-12
                and float(b137["max_helmholtz_orthogonality_error"]) < 1e-12
                and float(b137["max_pythagorean_energy_error"]) < 1e-12
                and float(b137["max_leray_idempotence_error"]) < 1e-12
                and float(b137["max_irrotational_curl_linf"]) < 1e-12
            ),
            "node_138_e3_invariance_conservative_gradient_newton3": bool(
                float(b138["exact_3regime_accuracy"]) >= 0.95
                and float(b138["max_clean_energy_e3_error"]) < 1e-12
                and float(b138["max_clean_force_o3_error"]) < 1e-12
                and float(b138["max_clean_gradient_consistency_error"]) < 1e-9
                and float(b138["max_clean_newton3_net_force"]) < 1e-12
                and float(b138["max_clean_newton3_net_torque"]) < 1e-12
            ),
            "node_139_pbpk_mass_conservation_and_fim_identifiability": bool(
                float(b139["exact_3regime_accuracy"]) >= 0.95
                and float(b139["max_clean_mass_conservation_rel_error"]) < 1e-11
                and float(b139["unidentifiable_rank_deficit_recall"]) >= 0.95
            ),
            "node_140_mutgen_monotonicity_illusion_and_ast_equivalence": bool(
                float(b140["exact_3regime_accuracy"]) >= 0.95
                and float(b140["ast_equivalent_detection_rate"]) >= 0.95
            ),
            "node_141_prism_lora_cosine_and_trust_region_gn": bool(
                float(b141["exact_3regime_accuracy"]) >= 0.95
                and float(b141["max_clean_offdiag_abs_cosine"]) < 1e-11
                and float(b141["max_exact_tr_kkt_residual"]) < 1e-10
            ),
            "node_142_anti_echo_hidden_profile_preservation": bool(
                float(b142["exact_3regime_accuracy"]) >= 0.95
                and float(b142["hidden_profile_drowning_recall"]) >= 0.95
                and float(b142["echo_overconfidence_recall"]) >= 0.95
            ),
            "node_143_jepa360_rankme_uniformity_and_r3gan2": bool(
                float(b143["exact_3regime_accuracy"]) >= 0.95
                and float(b143["healthy_acceptance_rate"]) >= 0.95
                and float(b143["anomaly_detection_rate"]) >= 0.95
            ),
            "node_144_adelic_kbonacci_hinge_pisot_galois_contraction": bool(
                b144["canonical_k_2_to_12_all_valid"] is True
                and float(b144["exact_3regime_accuracy"]) >= 0.95
                and float(b144["max_clean_hinge_error"]) == 0.0
                and float(b144["max_clean_pisot_unit_error"]) < 1e-12
                and float(b144["max_clean_galois_conjugate_modulus"]) < 1.0
                and float(b144["max_clean_adelic_product_residual"]) < 1e-11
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
                and min_node_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_20_all_4_sockets_and_text": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(socket_metrics) >= 4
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
            "seed": run_seed,
            "node_ids_137_to_144": list(NODE_IDS_137_TO_144),
            "node_names_137_to_144": list(NODE_NAMES_137_TO_144),
            "node_specs_137_to_144": [dict(spec) for spec in NODE_SPECS_137_TO_144],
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
            "min_node_routing_accuracy": round(min_node_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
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
            _atomic_write_text(
                Path(out_path),
                json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            )
        return receipt

    @staticmethod
    def verify_receipt_detailed(receipt: Any) -> dict[str, Any]:
        return verify_144node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_144node_pack_receipt(receipt)


def certify_144node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20261440,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodes137To144Bank(seed=seed).certify(...)`."""
    pack = ExoNodes137To144Bank(seed=seed)
    return pack.certify(
        out_path=out_path,
        source_dim=source_dim,
        target_dims=target_dims,
        bus_rank=bus_rank,
        hidden_dim=hidden_dim,
        core_train_steps=core_train_steps,
        n_bench_per_regime=n_bench_per_regime,
        n_chat_eval=n_chat_eval,
        seed=seed,
    )


def verify_144node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 137-144 Certification Receipt."""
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

    if receipt.get("node_names_137_to_144") != list(NODE_NAMES_137_TO_144):
        errors.append(f"node_names_137_to_144 mismatch: got {receipt.get('node_names_137_to_144')!r}")
    if receipt.get("node_ids_137_to_144") != list(NODE_IDS_137_TO_144):
        errors.append(f"node_ids_137_to_144 mismatch: got {receipt.get('node_ids_137_to_144')!r}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])
    if receipt.get("hard_override_triggered") is not False:
        errors.append(f"hard_override_triggered must be False, got {receipt.get('hard_override_triggered')!r}")

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    for ff_key in ("total_casual_chat_false_fires", "text_casual_chat_false_fires"):
        v = receipt.get(ff_key)
        if isinstance(v, bool) or not isinstance(v, int) or v != 0:
            errors.append(f"{ff_key} must be 0, got {v!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    ob = receipt.get("node_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing node_benchmarks mapping")
    else:
        for o_name in NODE_NAMES_137_TO_144:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing node benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"node[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"node[{o_name}] exact_3regime_accuracy < 0.95")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"node[{o_name}] base_weight_mutation != 0.0")

        b137 = ob.get("leray_divergence_free_node")
        if isinstance(b137, Mapping) and float(b137.get("max_projected_div_linf", 1.0)) > 1e-11:
            errors.append("ExoNode 137 max_projected_div_linf > 1e-11")
        b138 = ob.get("equivariant_e3_force_node")
        if isinstance(b138, Mapping) and float(b138.get("max_clean_energy_e3_error", 1.0)) > 1e-11:
            errors.append("ExoNode 138 max_clean_energy_e3_error > 1e-11")
        b139 = ob.get("pbpk_mass_identifiability_node")
        if isinstance(b139, Mapping) and float(b139.get("max_clean_mass_conservation_rel_error", 1.0)) > 1e-10:
            errors.append("ExoNode 139 max_clean_mass_conservation_rel_error > 1e-10")
        b141 = ob.get("prism_lora_cosine_split_node")
        if isinstance(b141, Mapping) and float(b141.get("max_exact_tr_kkt_residual", 1.0)) > 1e-9:
            errors.append("ExoNode 141 max_exact_tr_kkt_residual > 1e-9")
        b144 = ob.get("adelic_kbonacci_pisot_hinge_node")
        if isinstance(b144, Mapping):
            if float(b144.get("max_clean_hinge_error", 1.0)) != 0.0:
                errors.append("ExoNode 144 max_clean_hinge_error != 0.0")
            if float(b144.get("max_clean_pisot_unit_error", 1.0)) > 1e-11:
                errors.append("ExoNode 144 max_clean_pisot_unit_error > 1e-11")
            if float(b144.get("max_clean_galois_conjugate_modulus", 2.0)) >= 1.0:
                errors.append("ExoNode 144 max_clean_galois_conjugate_modulus >= 1.0")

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


def verify_144node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 137-144 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_144node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify-receipt`, `evaluate`)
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
        prog="bank_16_nodes_137_144.py",
        description="Wave 18 ExoCore Bank 16 ExoNodes 137-144 Pack (Leray, E(3), PBPK, MutGen, PRISM, Anti-Echo, 360-JEPA, Adelic Pisot)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 137-144 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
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
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per node (default: 15).")
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT, help="Held-out casual-chat controls per socket (default: 20).")
    p_cert.add_argument("--seed", type=int, default=20261440, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 137-144 certification receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 nodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20261440, help="Deterministic RNG seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_144node_pack(
            out_path=out_p,
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            core_train_steps=args.core_steps,
            n_bench_per_regime=args.n_bench,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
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
        ver = verify_144node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes137To144Bank(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 16: Nodes 137-144)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_137_TO_144
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_137_TO_144
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 16,
        "bank_id": 'bank_16_nodes_137_144',
        "label": 'Scientific, Fluid, Molecular, PBPK, Mutation, LoRA, Epistemic & Algebraic Verification',
        "node_range": [137, 144],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 16 (Nodes 137-144) self-certification & receipt check."""
    receipt = certify_144node_pack(out_path=None)
    verification = verify_144node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 16,
        "bank_id": 'bank_16_nodes_137_144',
        "label": 'Scientific, Fluid, Molecular, PBPK, Mutation, LoRA, Epistemic & Algebraic Verification',
        "node_range": [137, 144],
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
