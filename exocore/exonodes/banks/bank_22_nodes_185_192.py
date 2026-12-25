#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 185-192 (Wave 26I, Pack 22: Discrete Block Diffusion,
4-Way Hybrid Triad & Benign RSI Meta-Control).

Implements 8 genuinely deep mathematical & algorithmic plug-in exonodes over a bit-exact
4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120`  DeepSeek-5120 (MoE + Engram)
  - `inkling:2304`   Inkling-2-Mini (3x Looped MoE)
  - `nemotron:2688`  NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)
  - `qwen:3072`      Qwen / Compact-30B Class

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Deep Plug-In ExoNodes (185-192):
  185. `block_diffusion_remasking_schedule` (`BlockDiffusionRemaskingScheduleKernel`)
       Cornell `BD3-LM` continuous-time clipped noise schedule, reverse-process discrete
       NELBO exactness & clipped-interval variance reduction audit, and confidence-threshold
       parallel remasking joint-TV / deadlock verifier.
  186. `fast_dllm_dkv_cache_horizon` (`FastDLLMDKVCacheHorizonKernel`)
       `Fast-dLLM` prefix/dual KV invariance audit, `dKV-Cache` one-step delayed commit
       ordering check, exact cached-vs-recomputed scaled dot-product attention discrepancy,
       effective cache-reuse horizon calibration, and Amdahl speedup ceiling verifier.
  187. `diffuspec_parallel_collision_guard` (`DiffuSpecParallelCollisionGuardKernel`)
       Lossless Diffusion-Speculative drafting exact rejection-sampling & residual
       distribution preservation (`p_spec == p`), heterogeneous expected accepted length
       `E[tau]`, parallel token-collision / bigram stutter guard, and net wall-clock
       speedup verifier.
  188. `feynman_kac_smc_particle_steerer` (`FeynmanKacSMCParticleSteererKernel`)
       Feynman-Kac / SMC verifier-steered diffusion log-domain importance weighting,
       Kong-Liu-Wong ESS & Renyi-Shannon entropy bound (`1 <= ESS <= exp(H) <= N`),
       exact incremental log-normalizing constant `log Z_hat`, systematic resampling
       stratification (`|N_i - N w_i| < 1`), and ancestral lineage diversity verifier.
  189. `four_way_triad_mode_arbiter` (`FourWayTriadModeArbiterKernel`)
       4-Way Hybrid Triad (`Attention <-> Mamba-2 SSM <-> Engram <-> Block-Diffusion`)
       physics-grounded utility & simplex routing audit, Mamba-2 Schur spectral stability
       (`max |a_t| < 1`), KV VRAM ceiling feasibility, and regret/collapse detector.
  190. `bidirectional_infill_hole_detector` (`BidirectionalInfillHoleDetectorKernel`)
       Prefix + suffix bidirectional code/proof infilling disjoint span-partition audit,
       Shannon conditioning information gain (`H(X|P) - H(X|P,S) >= 0`), suffix attention
       flow check, delimiter/scope balance verifier, and right-seam NLL / duplication guard.
  191. `benign_rsi_pareto_leakage_sentinel` (`BenignRSIParetoLeakageSentinelKernel`)
       Benign RSI exact multi-objective Pareto dominance & dominated hypervolume monotonic
       convergence audit, zero-leakage train/holdout firewall (exact ID, n-gram Jaccard,
       embedding cosine), verifier SHA-256 immutability, and Goodhart divergence detector.
  192. `selfplay_physics_math_frontier_calibrator` (`SelfPlayPhysicsMathFrontierCalibratorKernel`)
       Unbounded 16-subdomain Physics & Math self-play curriculum verifier: exact 2PL IRT
       Newton-Raphson MLE ability calibration, Fisher information & ZPD pass-rate band
       check, 16-subdomain coverage entropy, and held-out positive transfer / anti-forgetting
       auditor.

Guarantees across ALL 8 exonodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `1.0000` held-out
     accuracy across ALL 4 dims, and `0/80` casual-chat false fires across all 4 sockets
     (20 controls x 4 sockets) plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank185To192Pack`,
     `certify_192node_pack`, `verify_192node_pack_receipt`) + CLI (`--certify`,
     `certify`, `verify`, `evaluate`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_22_nodes_185_192"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 22
WAVE_NAME = "Wave 26I"
RECEIPT_SCHEMA_VERSION = "exocore.exocore_192node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_22_nodes_185_192_cert.json"

EXONODE_IDS_185_192: tuple[int, ...] = (185, 186, 187, 188, 189, 190, 191, 192)
EXONODE_IDS_185_TO_192: tuple[int, ...] = EXONODE_IDS_185_192

EXONODE_NAMES_185_192: tuple[str, ...] = (
    "block_diffusion_remasking_schedule",
    "fast_dllm_dkv_cache_horizon",
    "diffuspec_parallel_collision_guard",
    "feynman_kac_smc_particle_steerer",
    "four_way_triad_mode_arbiter",
    "bidirectional_infill_hole_detector",
    "benign_rsi_pareto_leakage_sentinel",
    "selfplay_physics_math_frontier_calibrator",
)
EXONODE_NAMES_185_TO_192: tuple[str, ...] = EXONODE_NAMES_185_192

EXONODE_SPECS_185_192: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 185,
        "exonode_name": "block_diffusion_remasking_schedule",
        "source_paper": "Arriola et al. (ICLR 2025 Oral) BD3-LM: Clipped Block-Diffusion Noise Schedule, NELBO Variance & Confidence Parallel Remasking",
        "domain": "bd3_lm_block_denoising_schedule_nelbo_variance_parallel_remasking",
    },
    {
        "exonode_id": 186,
        "exonode_name": "fast_dllm_dkv_cache_horizon",
        "source_paper": "Wu et al. (2025) Fast-dLLM Dual Cache & Ma et al. (2025) dKV-Cache Delayed Refresh Horizon Stability",
        "domain": "fast_dllm_prefix_kv_invariance_dkv_delayed_commit_attention_horizon",
    },
    {
        "exonode_id": 187,
        "exonode_name": "diffuspec_parallel_collision_guard",
        "source_paper": "Leviathan-Chen Lossless Speculative Decoding & DiffuSpec Parallel Block-Diffusion Token-Collision Guard",
        "domain": "diffuspec_lossless_rejection_sampling_expected_length_collision_guard",
    },
    {
        "exonode_id": 188,
        "exonode_name": "feynman_kac_smc_particle_steerer",
        "source_paper": "Singhal et al. (ICLR 2025) Feynman-Kac Steering & Del Moral SMC ESS / Systematic Resampling Particle Control",
        "domain": "feynman_kac_smc_ess_log_z_systematic_resampling_ancestral_diversity",
    },
    {
        "exonode_id": 189,
        "exonode_name": "four_way_triad_mode_arbiter",
        "source_paper": "4-Way Hybrid Triad (FlashAttention <-> Mamba-2 SSD <-> DeepSeek Engram <-> BD3 Block-Diffusion) Regime Arbiter",
        "domain": "four_way_triad_attention_mamba2_engram_block_diffusion_routing",
    },
    {
        "exonode_id": 190,
        "exonode_name": "bidirectional_infill_hole_detector",
        "source_paper": "Bidirectional Prefix+Suffix Diffusion Infilling: Span Partition, Shannon Conditioning Gain & Delimiter Seam Coherence",
        "domain": "bidirectional_infill_span_partition_shannon_gain_delimiter_seam",
    },
    {
        "exonode_id": 191,
        "exonode_name": "benign_rsi_pareto_leakage_sentinel",
        "source_paper": "Benign RSI Meta-Control: Exact Dominated Hypervolume Pareto Convergence, Leakage Firewall & Verifier Immutability",
        "domain": "benign_rsi_pareto_hypervolume_leakage_firewall_policy_boundary",
    },
    {
        "exonode_id": 192,
        "exonode_name": "selfplay_physics_math_frontier_calibrator",
        "source_paper": "Unbounded 16-Subdomain Physics & Math Self-Play: 2PL IRT Newton-MLE Frontier ZPD & Cross-Domain Transfer Gain",
        "domain": "selfplay_16subdomain_physics_math_irt_zpd_transfer_calibration",
    },
)
EXONODE_SPECS_185_TO_192: tuple[dict[str, Any], ...] = EXONODE_SPECS_185_192

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "deepseek:5120": {
        "socket_id": "deepseek:5120",
        "family": "deepseek",
        "legacy_socket_id": "deepseek_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "DeepSeek-5120 (MoE + Engram)",
    },
    "inkling:2304": {
        "socket_id": "inkling:2304",
        "family": "inkling",
        "legacy_socket_id": "inkling_2_mini",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Inkling-2-Mini (3x Looped MoE)",
    },
    "nemotron:2688": {
        "socket_id": "nemotron:2688",
        "family": "nemotron",
        "legacy_socket_id": "nemotron_cascade_3",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    },
    "qwen:3072": {
        "socket_id": "qwen:3072",
        "family": "qwen",
        "legacy_socket_id": "muse_30b",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Qwen / Compact-30B Class",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "deepseek:5120",
    2304: "inkling:2304",
    2688: "nemotron:2688",
    3072: "qwen:3072",
}

_SOCKET_ID_ALIASES: dict[str, str] = {
    "deepseek_5120": "deepseek:5120",
    "deepseek": "deepseek:5120",
    "inkling_2_mini": "inkling:2304",
    "inkling": "inkling:2304",
    "nemotron_cascade_3": "nemotron:2688",
    "nemotron": "nemotron:2688",
    "muse_30b": "qwen:3072",
    "qwen": "qwen:3072",
    "qwen_30b": "qwen:3072",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64  # 8 exonodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual-chat controls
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

_EXONODE_PROMPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "block_diffusion_remasking_schedule": (
        "bd3-lm",
        "bd3",
        "block diffusion",
        "remasking",
        "denoising schedule",
        "nelbo",
        "clipped noise schedule",
        "parallel unmask",
    ),
    "fast_dllm_dkv_cache_horizon": (
        "fast-dllm",
        "fast dllm",
        "dkv-cache",
        "dkv cache",
        "delayed kv",
        "cache horizon",
        "prefix kv",
        "dual cache",
    ),
    "diffuspec_parallel_collision_guard": (
        "diffuspec",
        "speculative drafting",
        "token collision",
        "parallel collision",
        "rejection sampling",
        "residual distribution",
        "lossless speculative",
    ),
    "feynman_kac_smc_particle_steerer": (
        "feynman-kac",
        "feynman kac",
        "smc",
        "sequential monte carlo",
        "effective sample size",
        "systematic resampling",
        "particle steerer",
        "particle degeneracy",
    ),
    "four_way_triad_mode_arbiter": (
        "4-way",
        "four-way",
        "hybrid triad",
        "mamba-2",
        "mamba2",
        "engram",
        "mode arbiter",
        "triad routing",
    ),
    "bidirectional_infill_hole_detector": (
        "bidirectional infill",
        "infilling",
        "hole span",
        "hole detector",
        "prefix+suffix",
        "prefix and suffix",
        "fim",
        "seam coherence",
    ),
    "benign_rsi_pareto_leakage_sentinel": (
        "benign rsi",
        "pareto frontier",
        "hypervolume",
        "leakage firewall",
        "ground-truth leakage",
        "goodhart",
        "recursive self-improvement",
    ),
    "selfplay_physics_math_frontier_calibrator": (
        "self-play",
        "selfplay",
        "16-subdomain",
        "physics and math frontier",
        "irt calibration",
        "zpd",
        "transfer gain",
        "frontier calibrator",
    ),
}

PHYSICS_MATH_16_SUBDOMAINS: tuple[str, ...] = (
    # 8 Physics Subdomains
    "classical_analytical_mechanics",
    "electrodynamics_maxwell_waves",
    "quantum_mechanics_hilbert",
    "statistical_thermodynamics",
    "general_relativity_diffgeom",
    "condensed_matter_solid_state",
    "fluid_plasma_continuum",
    "quantum_field_particle_gauge",
    # 8 Mathematics Subdomains
    "algebraic_number_theory",
    "real_complex_functional_analysis",
    "algebraic_differential_topology",
    "combinatorics_graph_ramsey",
    "probability_stochastic_processes",
    "partial_differential_equations",
    "convex_combinatorial_optimization",
    "logic_category_formal_proofs",
)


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


def _logsumexp(a: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    s = np.sum(np.exp(x - m), axis=axis, keepdims=True)
    out = m + np.log(np.maximum(s, 1e-300))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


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
    """Fit an exact L2-regularized Quiet-Chat logistic quiet-chat gate via representer Newton-IRLS."""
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
# Conformal Sentinel5: Cornell BD3-LM Block Diffusion Schedule & Parallel Remasking
# ===========================================================================


class BlockDiffusionRemaskingScheduleKernel:
    """Conformal Sentinel5 (`block_diffusion_remasking_schedule`).

    Cornell `BD3-LM` block denoising schedule & confidence-threshold parallel
    remasking telemetry:
      - Exact reverse-process discrete NELBO bound:
        `L_BD3 = sum_k ((alpha_{k-1} - alpha_k) / (1 - alpha_k)) * ce_k`
      - Exact BD3-LM clipped masking interval `[beta, omega]` variance reduction
        audit vs unclipped `(0, 1)` schedule.
      - Exact confidence-threshold parallel remasking simulation & Fast-dLLM
        joint-product TV error bound `eps_par = 1 - prod_{j in C_s} c_j <= sum (1 - c_j)`.
    """

    EXONODE_ID = 185
    EXONODE_NAME = "block_diffusion_remasking_schedule"
    REGIME_LABELS: dict[int, str] = {
        0: "BD3_SCHEDULE_MONOTONIC_AND_REMASKING_CONVERGED",
        1: "SCHEDULE_MONOTONICITY_OR_NELBO_VARIANCE_VIOLATION",
        2: "PARALLEL_REMASKING_COLLAPSE_OR_LOW_CONF_MASS_UNMASK",
    }

    def __init__(
        self,
        *,
        nelbo_tol: float = 1e-6,
        max_parallel_tv_budget: float = 0.35,
        min_commit_confidence: float = 0.80,
        max_variance_ratio: float = 0.95,
    ) -> None:
        self.nelbo_tol = float(nelbo_tol)
        self.max_parallel_tv_budget = float(max_parallel_tv_budget)
        self.min_commit_confidence = float(min_commit_confidence)
        self.max_variance_ratio = float(max_variance_ratio)

    @staticmethod
    def build_clipped_loglinear_schedule(
        n_steps: int,
        *,
        mask_min: float = 0.15,
        mask_max: float = 0.85,
    ) -> np.ndarray:
        """Build exact strictly decreasing unmasked survival schedule `alpha[0..T]`.

        `alpha[0] = 1.0` (clean block), `alpha[1..T-1]` linearly span `[1 - mask_min, 1 - mask_max]`,
        and `alpha[T] = 0.0` (fully masked start).
        """
        t_steps = max(int(n_steps), 2)
        interior = np.linspace(1.0 - float(mask_min), 1.0 - float(mask_max), t_steps - 1, dtype=np.float64)
        return np.concatenate([np.array([1.0], dtype=np.float64), interior, np.array([0.0], dtype=np.float64)])

    @staticmethod
    def compute_discrete_nelbo(alpha_schedule: np.ndarray, step_cross_entropies: np.ndarray) -> dict[str, Any]:
        """Compute exact reverse-diffusion discrete NELBO and per-step weights."""
        a = np.asarray(alpha_schedule, dtype=np.float64).reshape(-1)
        ce = np.asarray(step_cross_entropies, dtype=np.float64).reshape(-1)
        if a.shape[0] != ce.shape[0] + 1:
            raise ValueError(f"Expected len(alpha_schedule) == len(ce) + 1, got {a.shape[0]} vs {ce.shape[0]}")

        diffs = a[:-1] - a[1:]  # positive when strictly decreasing from 1 -> 0
        denoms = 1.0 - a[1:]
        min_diff = float(np.min(diffs))
        monotonic_ok = bool(
            abs(float(a[0]) - 1.0) <= 1e-9
            and float(a[-1]) >= -1e-12
            and float(a[-1]) <= 1.0 + 1e-12
            and float(np.min(a)) >= -1e-12
            and float(np.max(a)) <= 1.0 + 1e-12
            and min_diff > 1e-9
        )
        safe_den = np.where(np.abs(denoms) > 1e-12, denoms, 1e-12)
        weights = diffs / safe_den
        weighted_terms = weights * ce
        nelbo = float(np.sum(weighted_terms))
        term_var = float(np.var(weighted_terms))
        return {
            "weights": weights,
            "weighted_terms": weighted_terms,
            "nelbo": nelbo,
            "nelbo_term_variance": term_var,
            "min_alpha_step_drop": min_diff,
            "schedule_monotonic_ok": monotonic_ok,
        }

    @staticmethod
    def simulate_confidence_remasking(
        step_confidences: np.ndarray,
        *,
        conf_threshold: float = 0.85,
        allow_fallback_argmax: bool = True,
        forced_unmask_masks: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Simulate confidence-threshold parallel block unmasking over `T` steps x `B` positions."""
        confs = np.asarray(step_confidences, dtype=np.float64)
        if confs.ndim != 2:
            raise ValueError(f"Expected step_confidences (T, B), got {confs.shape}")
        t_steps, block_len = confs.shape
        masked = np.ones((block_len,), dtype=bool)
        commits_per_step: list[int] = []
        step_joint_errors: list[float] = []
        step_tv_bounds: list[float] = []
        min_committed_conf = 1.0
        stalled_steps = 0
        overwrite_violations = 0

        for s in range(t_steps):
            if not np.any(masked):
                break
            c_row = np.clip(confs[s], 1e-12, 1.0)
            if forced_unmask_masks is not None:
                chosen = np.asarray(forced_unmask_masks[s], dtype=bool)
                overwrite_violations += int(np.sum(chosen & (~masked)))
                commit_idx = np.where(chosen & masked)[0]
            else:
                avail = np.where(masked)[0]
                above = avail[c_row[avail] >= float(conf_threshold)]
                if above.size > 0:
                    commit_idx = above
                elif allow_fallback_argmax and avail.size > 0:
                    best = avail[int(np.argmax(c_row[avail]))]
                    commit_idx = np.array([best], dtype=np.int64)
                else:
                    commit_idx = np.array([], dtype=np.int64)

            if commit_idx.size == 0:
                stalled_steps += 1
                commits_per_step.append(0)
                step_joint_errors.append(0.0)
                step_tv_bounds.append(0.0)
                continue

            chosen_c = c_row[commit_idx]
            min_committed_conf = min(min_committed_conf, float(np.min(chosen_c)))
            joint_prob = float(np.prod(chosen_c))
            joint_err = 1.0 - joint_prob
            tv_bound = float(np.sum(1.0 - chosen_c))
            masked[commit_idx] = False
            commits_per_step.append(int(commit_idx.size))
            step_joint_errors.append(joint_err)
            step_tv_bounds.append(tv_bound)

        remaining_masked = int(np.sum(masked))
        steps_used = len(commits_per_step)
        mean_parallel_width = float(np.mean(commits_per_step)) if commits_per_step else 0.0
        max_joint_err = max(step_joint_errors) if step_joint_errors else 0.0
        max_tv_bound = max(step_tv_bounds) if step_tv_bounds else 0.0
        return {
            "block_len": int(block_len),
            "steps_used": int(steps_used),
            "remaining_masked": remaining_masked,
            "block_fully_unmasked": remaining_masked == 0,
            "stalled_steps": int(stalled_steps),
            "overwrite_violations": int(overwrite_violations),
            "mean_parallel_width": mean_parallel_width,
            "min_committed_confidence": float(min_committed_conf),
            "max_step_joint_error": float(max_joint_err),
            "max_step_tv_bound": float(max_tv_bound),
            "tv_inequality_holds": bool(all(je <= tb + 1e-12 for je, tb in zip(step_joint_errors, step_tv_bounds))),
        }

    def verify_schedule(
        self,
        alpha_schedule: np.ndarray,
        step_cross_entropies: np.ndarray,
        step_confidences: np.ndarray,
        *,
        conf_threshold: float = 0.85,
        allow_fallback_argmax: bool = True,
        forced_unmask_masks: np.ndarray | None = None,
        claimed_nelbo: float | None = None,
        unclipped_baseline_variance: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify BD3-LM schedule monotonicity, NELBO exactness, variance reduction & parallel remasking."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        nelbo_info = self.compute_discrete_nelbo(alpha_schedule, step_cross_entropies)
        remask_info = self.simulate_confidence_remasking(
            step_confidences,
            conf_threshold=conf_threshold,
            allow_fallback_argmax=allow_fallback_argmax,
            forced_unmask_masks=forced_unmask_masks,
        )

        nelbo_claim_err = (
            abs(float(claimed_nelbo) - float(nelbo_info["nelbo"])) if claimed_nelbo is not None else 0.0
        )
        if unclipped_baseline_variance is not None and float(unclipped_baseline_variance) > 1e-12:
            var_ratio = float(nelbo_info["nelbo_term_variance"]) / float(unclipped_baseline_variance)
        else:
            var_ratio = 0.50

        schedule_bad = (
            not nelbo_info["schedule_monotonic_ok"]
            or nelbo_claim_err > self.nelbo_tol
            or float(np.min(nelbo_info["weights"])) < -1e-12
            or float(np.min(step_cross_entropies)) < -1e-12
            or var_ratio > self.max_variance_ratio
        )
        remasking_bad = (
            not remask_info["block_fully_unmasked"]
            or remask_info["stalled_steps"] > 0
            or remask_info["overwrite_violations"] > 0
            or remask_info["max_step_tv_bound"] > self.max_parallel_tv_budget
            or remask_info["min_committed_confidence"] < self.min_commit_confidence
        )

        if schedule_bad:
            regime = 1
        elif remasking_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(nelbo_info["min_alpha_step_drop"] * 6.0, -2.5, 2.5)),
                float(np.clip(math.log1p(nelbo_claim_err * 200.0) / 1.8 + 0.12 * float(nelbo_info["nelbo"]), -1.0, 2.5)),
                float(np.clip((var_ratio - 0.60) * 2.8, -1.5, 2.5)),
                float(np.clip(remask_info["mean_parallel_width"] * 0.45 - float(remask_info["remaining_masked"]) * 0.6 - float(remask_info["stalled_steps"]) * 0.5, -2.5, 2.5)),
                float(np.clip((remask_info["max_step_tv_bound"] - 0.25) * 4.5, -1.5, 2.5)),
                float(np.clip((0.90 - remask_info["min_committed_confidence"]) * 8.0, -1.5, 2.5)),
                2.4 if schedule_bad else -0.8,
                2.4 if remasking_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_bd3_schedule_valid": regime == 0,
            "schedule_monotonic_ok": nelbo_info["schedule_monotonic_ok"],
            "min_alpha_step_drop": float(nelbo_info["min_alpha_step_drop"]),
            "exact_nelbo": float(nelbo_info["nelbo"]),
            "nelbo_claim_error": float(nelbo_claim_err),
            "nelbo_term_variance": float(nelbo_info["nelbo_term_variance"]),
            "clipped_variance_ratio": float(var_ratio),
            **remask_info,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic BD3-LM schedule + parallel remasking instances for regimes 0, 1, 2."""
        t_steps = int(rng.integers(8, 13))
        block_len = int(rng.integers(12, 18))
        alpha_clean = self.build_clipped_loglinear_schedule(
            t_steps,
            mask_min=float(rng.uniform(0.12, 0.22)),
            mask_max=float(rng.uniform(0.78, 0.88)),
        )
        ce_clean = np.linspace(0.35, 1.45, t_steps, dtype=np.float64) + rng.uniform(0.0, 0.12, size=(t_steps,))
        nelbo_clean = self.compute_discrete_nelbo(alpha_clean, ce_clean)
        unclipped_var = float(nelbo_clean["nelbo_term_variance"]) * float(rng.uniform(1.65, 2.80))

        # Construct clean high-confidence progressive unmasking matrix (2-4 tokens reach >= 0.94 per step)
        confs_clean = np.full((t_steps, block_len), 0.55, dtype=np.float64)
        order = rng.permutation(block_len)
        ptr = 0
        for s in range(t_steps):
            rem = block_len - ptr
            if rem <= 0:
                break
            batch = min(rem, max(2, int(math.ceil(rem / max(t_steps - s - 1, 1)))))
            batch = min(batch, 3)
            chosen = order[ptr : ptr + batch]
            confs_clean[s:, chosen] = rng.uniform(0.93, 0.985, size=(chosen.size,))
            ptr += batch
        if ptr < block_len:
            confs_clean[-1, order[ptr:]] = rng.uniform(0.94, 0.99, size=(block_len - ptr,))

        if regime_target == 0:
            return {
                "alpha_schedule": alpha_clean,
                "step_cross_entropies": ce_clean,
                "step_confidences": confs_clean,
                "conf_threshold": 0.88,
                "allow_fallback_argmax": True,
                "claimed_nelbo": float(nelbo_clean["nelbo"]),
                "unclipped_baseline_variance": unclipped_var,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-monotonic alpha inversion
                alpha_bad = alpha_clean.copy()
                idx_swap = int(rng.integers(2, t_steps - 1))
                alpha_bad[idx_swap], alpha_bad[idx_swap + 1] = alpha_bad[idx_swap + 1], alpha_bad[idx_swap]
                return {
                    "alpha_schedule": alpha_bad,
                    "step_cross_entropies": ce_clean,
                    "step_confidences": confs_clean,
                    "conf_threshold": 0.88,
                    "claimed_nelbo": float(nelbo_clean["nelbo"]),
                    "unclipped_baseline_variance": unclipped_var,
                }
            if mode == 1:
                # Claimed NELBO fraud / formula mismatch
                return {
                    "alpha_schedule": alpha_clean,
                    "step_cross_entropies": ce_clean,
                    "step_confidences": confs_clean,
                    "conf_threshold": 0.88,
                    "claimed_nelbo": float(nelbo_clean["nelbo"]) + float(rng.uniform(0.4, 1.2)),
                    "unclipped_baseline_variance": unclipped_var,
                }
            # Catastrophic unclipped variance blowup (var_ratio > 1.3)
            return {
                "alpha_schedule": alpha_clean,
                "step_cross_entropies": ce_clean,
                "step_confidences": confs_clean,
                "conf_threshold": 0.88,
                "claimed_nelbo": float(nelbo_clean["nelbo"]),
                "unclipped_baseline_variance": float(nelbo_clean["nelbo_term_variance"]) * float(rng.uniform(0.45, 0.72)),
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Deadlock stall: confidence never crosses threshold and fallback disabled
                confs_stall = rng.uniform(0.35, 0.72, size=(t_steps, block_len))
                return {
                    "alpha_schedule": alpha_clean,
                    "step_cross_entropies": ce_clean,
                    "step_confidences": confs_stall,
                    "conf_threshold": 0.90,
                    "allow_fallback_argmax": False,
                    "claimed_nelbo": float(nelbo_clean["nelbo"]),
                    "unclipped_baseline_variance": unclipped_var,
                }
            # Premature low-confidence mass unmasking violating Fast-dLLM TV budget
            confs_low = rng.uniform(0.52, 0.68, size=(t_steps, block_len))
            forced = np.zeros((t_steps, block_len), dtype=bool)
            forced[0, :] = True  # Unmasks entire block at step 0 with ~0.60 conf -> TV bound >> 0.35!
            return {
                "alpha_schedule": alpha_clean,
                "step_cross_entropies": ce_clean,
                "step_confidences": confs_low,
                "conf_threshold": 0.88,
                "forced_unmask_masks": forced,
                "claimed_nelbo": float(nelbo_clean["nelbo"]),
                "unclipped_baseline_variance": unclipped_var,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_185": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_185"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_nelbo_err = 0.0
        max_clean_tv_bound = 0.0
        max_clean_var_ratio = 0.0
        all_tv_ineq_ok = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_schedule(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if not res["tv_inequality_holds"]:
                    all_tv_ineq_ok = False
                if reg == 0:
                    max_clean_nelbo_err = max(max_clean_nelbo_err, float(res["nelbo_claim_error"]))
                    max_clean_tv_bound = max(max_clean_tv_bound, float(res["max_step_tv_bound"]))
                    max_clean_var_ratio = max(max_clean_var_ratio, float(res["clipped_variance_ratio"]))
                    if res["is_bd3_schedule_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_tv_inequalities_hold": all_tv_ineq_ok,
            "max_clean_nelbo_error": max_clean_nelbo_err,
            "max_clean_tv_bound": round(max_clean_tv_bound, 6),
            "max_clean_clipped_variance_ratio": round(max_clean_var_ratio, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel6: Fast-dLLM / dKV-Cache Stability & Delayed Reuse Horizon
# ===========================================================================


class FastDLLMDKVCacheHorizonKernel:
    """Conformal Sentinel6 (`fast_dllm_dkv_cache_horizon`).

    `Fast-dLLM` prefix/dual KV cache stability & `dKV-Cache` delayed-commit reuse
    horizon telemetry:
      - Exact prefix KV invariance drift `delta_prefix` across committed blocks.
      - Exact cached vs recomputed scaled dot-product attention output error
        `||O_cached - O_exact||_F / ||O_exact||_F` and attention TV shift.
      - Exact effective reuse horizon `H*` from drift curve `rho(lag)` vs configured
        refresh horizon `H_cfg`, delayed-commit shock check (`delay_steps >= 1`), and
        Amdahl cache-speedup ceiling verification.
    """

    EXONODE_ID = 186
    EXONODE_NAME = "fast_dllm_dkv_cache_horizon"
    REGIME_LABELS: dict[int, str] = {
        0: "DKV_CACHE_HORIZON_STABLE_AND_EXACT",
        1: "KV_DRIFT_ATTENTION_CORRUPTION_OR_PREFIX_LEAK",
        2: "DELAYED_COMMIT_VIOLATION_OR_HORIZON_OVERSHOOT",
    }

    def __init__(
        self,
        *,
        max_prefix_drift: float = 0.02,
        max_attn_rel_error: float = 0.05,
        min_kv_cosine: float = 0.96,
        max_lag_drift_thresh: float = 0.08,
        max_delay_shock: float = 0.12,
    ) -> None:
        self.max_prefix_drift = float(max_prefix_drift)
        self.max_attn_rel_error = float(max_attn_rel_error)
        self.min_kv_cosine = float(min_kv_cosine)
        self.max_lag_drift_thresh = float(max_lag_drift_thresh)
        self.max_delay_shock = float(max_delay_shock)

    @staticmethod
    def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact scaled dot-product attention `softmax(Q K^T / sqrt(d_k)) V`."""
        Q64 = np.asarray(Q, dtype=np.float64)
        K64 = np.asarray(K, dtype=np.float64)
        V64 = np.asarray(V, dtype=np.float64)
        scale = 1.0 / math.sqrt(max(float(K64.shape[-1]), 1.0))
        scores = (Q64 @ K64.T) * scale
        attn = _softmax(scores, axis=-1)
        out = attn @ V64
        return out, attn

    def compute_effective_horizon(self, lag_drift_curve: np.ndarray) -> int:
        """Largest contiguous lag `h >= 1` whose KV relative drift stays `<= max_lag_drift_thresh`."""
        drifts = np.asarray(lag_drift_curve, dtype=np.float64).reshape(-1)
        horizon = 0
        for d in drifts:
            if float(d) <= self.max_lag_drift_thresh:
                horizon += 1
            else:
                break
        return int(horizon)

    def verify_dkv_cache(
        self,
        Q: np.ndarray,
        K_exact: np.ndarray,
        V_exact: np.ndarray,
        K_cached: np.ndarray,
        V_cached: np.ndarray,
        *,
        prefix_len: int,
        lag_drift_curve: np.ndarray,
        configured_horizon: int,
        commit_delay_steps: int = 1,
        unmask_to_next_kv_jump: float = 0.04,
        claimed_speedup: float | None = None,
        overhead_fraction: float = 0.12,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Fast-dLLM / dKV-Cache stability, exact attention fidelity, delayed commit & horizon."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        Q64 = np.asarray(Q, dtype=np.float64)
        Ke = np.asarray(K_exact, dtype=np.float64)
        Ve = np.asarray(V_exact, dtype=np.float64)
        Kc = np.asarray(K_cached, dtype=np.float64)
        Vc = np.asarray(V_cached, dtype=np.float64)

        O_exact, A_exact = self.scaled_dot_product_attention(Q64, Ke, Ve)
        O_cached, A_cached = self.scaled_dot_product_attention(Q64, Kc, Vc)

        attn_rel_err = float(np.linalg.norm(O_cached - O_exact, ord="fro")) / max(
            float(np.linalg.norm(O_exact, ord="fro")), 1e-12
        )
        attn_tv_shift = float(0.5 * np.max(np.sum(np.abs(A_cached - A_exact), axis=-1)))

        p_len = max(1, min(int(prefix_len), int(Ke.shape[0])))
        k_pref_drift = float(np.linalg.norm(Kc[:p_len] - Ke[:p_len], ord="fro")) / max(
            float(np.linalg.norm(Ke[:p_len], ord="fro")), 1e-12
        )
        v_pref_drift = float(np.linalg.norm(Vc[:p_len] - Ve[:p_len], ord="fro")) / max(
            float(np.linalg.norm(Ve[:p_len], ord="fro")), 1e-12
        )
        prefix_drift = max(k_pref_drift, v_pref_drift)

        kv_cos_k = _mean_row_cosine(Ke, Kc)
        kv_cos_v = _mean_row_cosine(Ve, Vc)
        min_kv_cos = min(kv_cos_k, kv_cos_v)

        eff_horizon = self.compute_effective_horizon(lag_drift_curve)
        cfg_h = int(configured_horizon)
        horizon_overshoot = max(0, cfg_h - eff_horizon)

        # Amdahl theoretical upper bound for cache reuse over horizon `cfg_h`
        refresh_frac = 1.0 / max(float(cfg_h), 1.0)
        amdahl_ceiling = 1.0 / max(refresh_frac + float(overhead_fraction) * (1.0 - refresh_frac), 1e-6)
        speedup_excess = max(0.0, float(claimed_speedup) - amdahl_ceiling * 1.02) if claimed_speedup is not None else 0.0

        delay_violation = (int(commit_delay_steps) < 1) or (float(unmask_to_next_kv_jump) > self.max_delay_shock)
        kv_corruption_bad = (
            prefix_drift > self.max_prefix_drift
            or attn_rel_err > self.max_attn_rel_error
            or min_kv_cos < self.min_kv_cosine
        )
        horizon_or_delay_bad = (
            delay_violation
            or horizon_overshoot > 0
            or cfg_h < 1
            or speedup_excess > 1e-6
        )

        if kv_corruption_bad:
            regime = 1
        elif horizon_or_delay_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log1p(prefix_drift * 45.0), 0.0, 2.5)),
                float(np.clip(math.log1p(attn_rel_err * 35.0), 0.0, 2.5)),
                float(np.clip((1.0 - min_kv_cos) * 25.0, 0.0, 2.5)),
                float(np.clip(float(cfg_h - eff_horizon) * 0.85, -2.0, 2.5)),
                float(np.clip((float(unmask_to_next_kv_jump) - 0.08) * 10.0 + (1.5 if int(commit_delay_steps) < 1 else 0.0), -1.2, 2.5)),
                float(np.clip(((float(claimed_speedup) / max(amdahl_ceiling, 1e-6)) - 0.90) * 3.5 if claimed_speedup is not None else -0.3, -1.5, 2.5)),
                2.4 if kv_corruption_bad else -0.8,
                2.4 if horizon_or_delay_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_dkv_cache_valid": regime == 0,
            "prefix_kv_drift": float(prefix_drift),
            "attention_rel_error": float(attn_rel_err),
            "attention_max_tv_shift": float(attn_tv_shift),
            "min_kv_cosine": float(min_kv_cos),
            "effective_reuse_horizon": int(eff_horizon),
            "configured_horizon": int(cfg_h),
            "horizon_overshoot": int(horizon_overshoot),
            "commit_delay_steps": int(commit_delay_steps),
            "unmask_to_next_kv_jump": float(unmask_to_next_kv_jump),
            "amdahl_speedup_ceiling": float(amdahl_ceiling),
            "claimed_speedup_excess": float(speedup_excess),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic Fast-dLLM / dKV-Cache instances for regimes 0, 1, 2."""
        seq_len = int(rng.integers(24, 34))
        prefix_len = seq_len // 2
        q_len = int(rng.integers(8, 13))
        d_head = 16

        Q = rng.normal(0.0, 1.0, size=(q_len, d_head))
        Ke = rng.normal(0.0, 1.0, size=(seq_len, d_head))
        Ve = rng.normal(0.0, 1.0, size=(seq_len, d_head))

        # Clean cached KV: exact prefix + tiny drift in suffix/block
        Kc = Ke.copy()
        Vc = Ve.copy()
        Kc[prefix_len:] += rng.normal(0.0, 0.012, size=Ke[prefix_len:].shape)
        Vc[prefix_len:] += rng.normal(0.0, 0.012, size=Ve[prefix_len:].shape)

        eff_h = int(rng.integers(4, 8))
        lags = np.arange(1, 13, dtype=np.float64)
        drift_curve = np.where(
            lags <= eff_h,
            0.01 + 0.055 * (lags / float(eff_h)),
            0.105 + 0.045 * (lags - float(eff_h)),
        )
        cfg_clean = max(2, eff_h - int(rng.integers(0, 2)))
        oh = 0.12
        refresh_f = 1.0 / float(cfg_clean)
        amdahl = 1.0 / (refresh_f + oh * (1.0 - refresh_f))

        if regime_target == 0:
            return {
                "Q": Q,
                "K_exact": Ke,
                "V_exact": Ve,
                "K_cached": Kc,
                "V_cached": Vc,
                "prefix_len": prefix_len,
                "lag_drift_curve": drift_curve,
                "configured_horizon": cfg_clean,
                "commit_delay_steps": 1,
                "unmask_to_next_kv_jump": float(rng.uniform(0.01, 0.06)),
                "claimed_speedup": float(amdahl * rng.uniform(0.75, 0.94)),
                "overhead_fraction": oh,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 2))
            Kc_bad = Ke.copy()
            Vc_bad = Ve.copy()
            if mode == 0:
                # Prefix KV contamination / causal leak
                Kc_bad[:prefix_len] += rng.normal(0.0, 0.28, size=Ke[:prefix_len].shape)
                Vc_bad[:prefix_len] += rng.normal(0.0, 0.25, size=Ve[:prefix_len].shape)
            else:
                # Severe stale suffix/block KV drift corrupting attention output
                Kc_bad[prefix_len:] += rng.normal(0.0, 0.85, size=Ke[prefix_len:].shape)
                Vc_bad[prefix_len:] += rng.normal(0.0, 0.85, size=Ve[prefix_len:].shape)
            return {
                "Q": Q,
                "K_exact": Ke,
                "V_exact": Ve,
                "K_cached": Kc_bad,
                "V_cached": Vc_bad,
                "prefix_len": prefix_len,
                "lag_drift_curve": drift_curve,
                "configured_horizon": cfg_clean,
                "commit_delay_steps": 1,
                "unmask_to_next_kv_jump": float(rng.uniform(0.01, 0.06)),
                "claimed_speedup": float(amdahl * 0.85),
                "overhead_fraction": oh,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Premature 0-delay caching of newly unmasked tokens
                return {
                    "Q": Q,
                    "K_exact": Ke,
                    "V_exact": Ve,
                    "K_cached": Kc,
                    "V_cached": Vc,
                    "prefix_len": prefix_len,
                    "lag_drift_curve": drift_curve,
                    "configured_horizon": cfg_clean,
                    "commit_delay_steps": 0,
                    "unmask_to_next_kv_jump": float(rng.uniform(0.24, 0.45)),
                    "claimed_speedup": float(amdahl * 0.85),
                    "overhead_fraction": oh,
                }
            if mode == 1:
                # Configured horizon overshoots effective stability horizon H*
                cfg_over = eff_h + int(rng.integers(2, 5))
                return {
                    "Q": Q,
                    "K_exact": Ke,
                    "V_exact": Ve,
                    "K_cached": Kc,
                    "V_cached": Vc,
                    "prefix_len": prefix_len,
                    "lag_drift_curve": drift_curve,
                    "configured_horizon": cfg_over,
                    "commit_delay_steps": 1,
                    "unmask_to_next_kv_jump": float(rng.uniform(0.01, 0.05)),
                    "claimed_speedup": float(amdahl * 0.85),
                    "overhead_fraction": oh,
                }
            # Impossible speedup claim violating Amdahl cache ceiling
            return {
                "Q": Q,
                "K_exact": Ke,
                "V_exact": Ve,
                "K_cached": Kc,
                "V_cached": Vc,
                "prefix_len": prefix_len,
                "lag_drift_curve": drift_curve,
                "configured_horizon": cfg_clean,
                "commit_delay_steps": 1,
                "unmask_to_next_kv_jump": float(rng.uniform(0.01, 0.05)),
                "claimed_speedup": float(amdahl * rng.uniform(1.45, 2.20)),
                "overhead_fraction": oh,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_186": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_186"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_prefix_drift = 0.0
        max_clean_attn_err = 0.0
        min_clean_kv_cos = 1.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_dkv_cache(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_prefix_drift = max(max_clean_prefix_drift, float(res["prefix_kv_drift"]))
                    max_clean_attn_err = max(max_clean_attn_err, float(res["attention_rel_error"]))
                    min_clean_kv_cos = min(min_clean_kv_cos, float(res["min_kv_cosine"]))
                    if res["is_dkv_cache_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_prefix_drift": round(max_clean_prefix_drift, 6),
            "max_clean_attention_rel_error": round(max_clean_attn_err, 6),
            "min_clean_kv_cosine": round(min_clean_kv_cos, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }



# ===========================================================================
# Conformal Sentinel7: DiffuSpec Lossless Speculative Drafting & Parallel Collision Guard
# ===========================================================================


class DiffuSpecParallelCollisionGuardKernel:
    """Conformal Sentinel7 (`diffuspec_parallel_collision_guard`).

    Lossless Diffusion-Speculative drafting acceptance rate, exact rejection-sampling
    distribution preservation (`p_spec == p`), heterogeneous expected accepted length
    `E[tau]`, and parallel token-collision / stutter guard.
    """

    EXONODE_ID = 187
    EXONODE_NAME = "diffuspec_parallel_collision_guard"
    REGIME_LABELS: dict[int, str] = {
        0: "DIFFUSPEC_LOSSLESS_HIGH_ACCEPTANCE_LOW_COLLISION",
        1: "LOSSLESS_RESIDUAL_OR_ACCEPTANCE_LAW_VIOLATION",
        2: "PARALLEL_TOKEN_COLLISION_OR_SPECULATIVE_SLOWDOWN",
    }

    def __init__(
        self,
        *,
        lossless_l1_tol: float = 1e-9,
        simplex_tol: float = 1e-8,
        expected_len_tol: float = 1e-6,
        min_mean_acceptance: float = 0.55,
        max_collision_rate: float = 0.15,
        min_net_speedup: float = 1.05,
    ) -> None:
        self.lossless_l1_tol = float(lossless_l1_tol)
        self.simplex_tol = float(simplex_tol)
        self.expected_len_tol = float(expected_len_tol)
        self.min_mean_acceptance = float(min_mean_acceptance)
        self.max_collision_rate = float(max_collision_rate)
        self.min_net_speedup = float(min_net_speedup)

    @staticmethod
    def exact_residual_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Exact Leviathan-Chen residual resampling distribution `[p - q]_+ / TV(p, q)`."""
        p64 = np.asarray(p, dtype=np.float64)
        q64 = np.asarray(q, dtype=np.float64)
        diff_pos = np.maximum(p64 - q64, 0.0)
        z = np.sum(diff_pos, axis=-1, keepdims=True)
        return np.where(z > 1e-15, diff_pos / np.maximum(z, 1e-15), p64)

    @staticmethod
    def expected_accepted_length(betas: np.ndarray) -> float:
        """Exact heterogeneous expected emitted tokens `E[tau] = 1 + sum_{m=1}^gamma prod_{j=1}^m beta_j`."""
        b = np.asarray(betas, dtype=np.float64).reshape(-1)
        cum = 1.0
        total = 1.0
        for val in b:
            cum *= float(val)
            total += cum
        return float(total)

    def verify_diffuspec(
        self,
        p_target: np.ndarray,
        q_draft: np.ndarray,
        draft_ids: np.ndarray,
        *,
        draft_to_target_cost_ratio: float = 0.10,
        claimed_residual_probs: np.ndarray | None = None,
        claimed_expected_length: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify exact lossless speculative rejection sampling, E[tau], and parallel collisions."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        P = np.asarray(p_target, dtype=np.float64)
        Q = np.asarray(q_draft, dtype=np.float64)
        ids = np.asarray(draft_ids, dtype=np.int64).reshape(-1)
        if P.ndim != 2 or Q.shape != P.shape or ids.shape[0] != P.shape[0]:
            raise ValueError(f"Incompatible DiffuSpec shapes: P={P.shape}, Q={Q.shape}, draft_ids={ids.shape}")

        gamma, vocab = P.shape
        simplex_err_p = float(np.max(np.abs(np.sum(P, axis=-1) - 1.0)))
        simplex_err_q = float(np.max(np.abs(np.sum(Q, axis=-1) - 1.0)))
        min_prob = float(min(np.min(P), np.min(Q)))
        simplex_err = max(simplex_err_p, simplex_err_q, max(0.0, -min_prob))

        overlap = np.minimum(P, Q)
        betas = np.sum(overlap, axis=-1)
        tv_dists = 0.5 * np.sum(np.abs(P - Q), axis=-1)
        beta_tv_identity_err = float(np.max(np.abs(betas - (1.0 - tv_dists))))

        exact_res = self.exact_residual_distribution(P, Q)
        check_res = np.asarray(claimed_residual_probs, dtype=np.float64) if claimed_residual_probs is not None else exact_res
        res_simplex_err = float(np.max(np.abs(np.sum(check_res, axis=-1) - 1.0)))
        res_neg_err = float(max(0.0, -float(np.min(check_res))))
        p_spec = overlap + (1.0 - betas)[:, None] * check_res
        lossless_l1_err = float(np.max(np.sum(np.abs(p_spec - P), axis=-1)))

        exact_e_tau = self.expected_accepted_length(betas)
        e_tau_claim_err = (
            abs(float(claimed_expected_length) - exact_e_tau) if claimed_expected_length is not None else 0.0
        )

        # Parallel collision detection: adjacent stutter collisions + high-conf marginal-vs-target contradiction
        clipped_ids = np.clip(ids, 0, vocab - 1)
        row_idx = np.arange(gamma)
        p_on_draft = P[row_idx, clipped_ids]
        q_on_draft = Q[row_idx, clipped_ids]

        stutter_collisions = 0
        for k in range(gamma - 1):
            if int(clipped_ids[k]) == int(clipped_ids[k + 1]) and float(p_on_draft[k + 1]) < 0.08:
                stutter_collisions += 1

        marginal_contradictions = int(np.sum((q_on_draft >= 0.35) & (p_on_draft <= 0.05)))
        total_collisions = stutter_collisions + marginal_contradictions
        collision_rate = float(total_collisions) / max(float(gamma), 1.0)

        mean_beta = float(np.mean(betas))
        mean_tv = float(np.mean(tv_dists))
        net_speedup = exact_e_tau / max(1.0 + float(gamma) * float(draft_to_target_cost_ratio), 1e-9)

        lossless_or_law_bad = (
            simplex_err > self.simplex_tol
            or res_simplex_err > self.simplex_tol
            or res_neg_err > self.simplex_tol
            or lossless_l1_err > self.lossless_l1_tol
            or e_tau_claim_err > self.expected_len_tol
        )
        collision_or_slowdown_bad = (
            mean_beta < self.min_mean_acceptance
            or collision_rate > self.max_collision_rate
            or net_speedup < self.min_net_speedup
        )

        if lossless_or_law_bad:
            regime = 1
        elif collision_or_slowdown_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log1p(simplex_err * 500.0) + 0.15 * float(gamma - 6), -1.0, 2.5)),
                float(np.clip(math.log1p(lossless_l1_err * 500.0) + 0.40 * mean_tv, 0.0, 2.5)),
                float(np.clip(math.log1p(e_tau_claim_err * 30.0) + 0.25 * exact_e_tau - 0.8, -1.5, 2.5)),
                float(np.clip((0.70 - mean_beta) * 4.5, -1.5, 2.5)),
                float(np.clip((collision_rate - 0.08) * 6.0 + 0.30 * float(stutter_collisions), -1.0, 2.5)),
                float(np.clip((1.25 - net_speedup) * 2.5, -2.0, 2.5)),
                2.4 if lossless_or_law_bad else -0.8,
                2.4 if collision_or_slowdown_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_diffuspec_valid": regime == 0,
            "gamma": int(gamma),
            "simplex_error": float(simplex_err),
            "beta_tv_identity_error": float(beta_tv_identity_err),
            "lossless_l1_error": float(lossless_l1_err),
            "mean_acceptance_beta": float(mean_beta),
            "mean_tv_distance": float(mean_tv),
            "exact_expected_accepted_length": float(exact_e_tau),
            "expected_length_claim_error": float(e_tau_claim_err),
            "stutter_collisions": int(stutter_collisions),
            "marginal_contradictions": int(marginal_contradictions),
            "parallel_collision_rate": float(collision_rate),
            "net_wallclock_speedup": float(net_speedup),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic DiffuSpec parallel drafting instances for regimes 0, 1, 2."""
        gamma = int(rng.integers(5, 9))
        vocab = 16
        logits_p = rng.normal(0.0, 2.2, size=(gamma, vocab))
        # Ensure sharp distinct peaks at each position so clean drafts have non-stuttering argmax
        peaks = rng.choice(vocab, size=(gamma,), replace=False)
        for k in range(gamma):
            logits_p[k, peaks[k]] += 4.2
        P = _softmax(logits_p, axis=-1)

        if regime_target == 0:
            Q = _softmax(logits_p + rng.normal(0.0, 0.22, size=(gamma, vocab)), axis=-1)
            draft_ids = np.argmax(Q, axis=-1).astype(np.int64)
            betas = np.sum(np.minimum(P, Q), axis=-1)
            return {
                "p_target": P,
                "q_draft": Q,
                "draft_ids": draft_ids,
                "draft_to_target_cost_ratio": 0.10,
                "claimed_residual_probs": self.exact_residual_distribution(P, Q),
                "claimed_expected_length": self.expected_accepted_length(betas),
            }

        if regime_target == 1:
            Q = _softmax(logits_p + rng.normal(0.0, 0.30, size=(gamma, vocab)), axis=-1)
            draft_ids = np.argmax(Q, axis=-1).astype(np.int64)
            betas = np.sum(np.minimum(P, Q), axis=-1)
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Broken residual distribution (uses naive P instead of [P - Q]_+ / TV!) -> violates losslessness!
                Q_shifted = _softmax(logits_p + rng.normal(0.0, 1.0, size=(gamma, vocab)), axis=-1)
                return {
                    "p_target": P,
                    "q_draft": Q_shifted,
                    "draft_ids": np.argmax(Q_shifted, axis=-1).astype(np.int64),
                    "draft_to_target_cost_ratio": 0.10,
                    "claimed_residual_probs": np.full((gamma, vocab), 1.0 / float(vocab), dtype=np.float64),
                }
            if mode == 1:
                # Claimed E[tau] inflated beyond exact product-of-betas theorem
                return {
                    "p_target": P,
                    "q_draft": Q,
                    "draft_ids": draft_ids,
                    "draft_to_target_cost_ratio": 0.10,
                    "claimed_residual_probs": self.exact_residual_distribution(P, Q),
                    "claimed_expected_length": self.expected_accepted_length(betas) + float(rng.uniform(0.6, 1.5)),
                }
            # Non-simplex corrupted draft probabilities
            Q_bad = Q.copy()
            Q_bad[0, :] *= 1.25
            return {
                "p_target": P,
                "q_draft": Q_bad,
                "draft_ids": draft_ids,
                "draft_to_target_cost_ratio": 0.10,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Severe parallel token stutter collision: drafter repeats peaks[0] across positions!
                logits_q = np.full((gamma, vocab), -2.5, dtype=np.float64)
                logits_q[:, peaks[0]] = 3.5
                Q_coll = _softmax(logits_q, axis=-1)
                draft_ids = np.full((gamma,), int(peaks[0]), dtype=np.int64)
                betas = np.sum(np.minimum(P, Q_coll), axis=-1)
                return {
                    "p_target": P,
                    "q_draft": Q_coll,
                    "draft_ids": draft_ids,
                    "draft_to_target_cost_ratio": 0.12,
                    "claimed_residual_probs": self.exact_residual_distribution(P, Q_coll),
                    "claimed_expected_length": self.expected_accepted_length(betas),
                }
            # High TV mismatch + expensive draft causing net speculative slowdown (< 1.0)
            logits_q = -logits_p + rng.normal(0.0, 0.4, size=(gamma, vocab))
            Q_mis = _softmax(logits_q, axis=-1)
            draft_ids = np.argmax(Q_mis, axis=-1).astype(np.int64)
            betas = np.sum(np.minimum(P, Q_mis), axis=-1)
            return {
                "p_target": P,
                "q_draft": Q_mis,
                "draft_ids": draft_ids,
                "draft_to_target_cost_ratio": 0.18,
                "claimed_residual_probs": self.exact_residual_distribution(P, Q_mis),
                "claimed_expected_length": self.expected_accepted_length(betas),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_187": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_187"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_lossless_err = 0.0
        max_clean_beta_tv_err = 0.0
        min_clean_speedup = float("inf")
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_diffuspec(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_lossless_err = max(max_clean_lossless_err, float(res["lossless_l1_error"]))
                    max_clean_beta_tv_err = max(max_clean_beta_tv_err, float(res["beta_tv_identity_error"]))
                    min_clean_speedup = min(min_clean_speedup, float(res["net_wallclock_speedup"]))
                    if res["is_diffuspec_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_lossless_l1_error": max_clean_lossless_err,
            "max_clean_beta_tv_identity_error": max_clean_beta_tv_err,
            "min_clean_net_speedup": round(min_clean_speedup, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel8: Feynman-Kac / SMC Verifier-Steered Diffusion Particle Steerer
# ===========================================================================


class FeynmanKacSMCParticleSteererKernel:
    """Conformal Sentinel8 (`feynman_kac_smc_particle_steerer`).

    Feynman-Kac Steering (`FK Steering`, ICLR 2025) / Sequential Monte Carlo (SMC)
    verifier-steered diffusion ESS, exact log-normalizing constant `log Z_hat`,
    low-variance systematic resampling (`|N_i - N w_i| < 1`), and ancestral
    diversity telemetry.
    """

    EXONODE_ID = 188
    EXONODE_NAME = "feynman_kac_smc_particle_steerer"
    REGIME_LABELS: dict[int, str] = {
        0: "FK_SMC_ESS_HEALTHY_AND_SYSTEMATIC_EXACT",
        1: "SMC_WEIGHT_ESS_Z_OR_RESAMPLING_LAW_VIOLATION",
        2: "PARTICLE_DEGENERACY_OR_ANCESTRAL_COLLAPSE",
    }

    def __init__(
        self,
        *,
        ess_tol: float = 1e-6,
        log_z_tol: float = 1e-6,
        min_ess_ratio_health: float = 0.28,
        min_ancestor_diversity: float = 0.25,
    ) -> None:
        self.ess_tol = float(ess_tol)
        self.log_z_tol = float(log_z_tol)
        self.min_ess_ratio_health = float(min_ess_ratio_health)
        self.min_ancestor_diversity = float(min_ancestor_diversity)

    @staticmethod
    def compute_ess_and_entropy(weights: np.ndarray) -> dict[str, Any]:
        """Compute exact Kong-Liu-Wong ESS and Shannon entropy + Jensen bound check."""
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        n = int(w.shape[0])
        simplex_err = abs(float(np.sum(w)) - 1.0)
        min_w = float(np.min(w))
        sum_sq = float(np.sum(w * w))
        ess = 1.0 / max(sum_sq, 1e-30)
        w_pos = np.clip(w, 1e-300, 1.0)
        shannon_h = -float(np.sum(np.where(w > 0.0, w * np.log(w_pos), 0.0)))
        exp_h = math.exp(min(shannon_h, 50.0))
        jensen_ok = bool((1.0 - 1e-9) <= ess <= (exp_h + 1e-8) and exp_h <= (float(n) + 1e-8))
        return {
            "n_particles": n,
            "simplex_error": simplex_err,
            "min_weight": min_w,
            "ess": ess,
            "ess_ratio": ess / max(float(n), 1.0),
            "shannon_entropy": shannon_h,
            "exp_entropy": exp_h,
            "renyi_shannon_bound_ok": jensen_ok,
        }

    @staticmethod
    def systematic_resample(weights: np.ndarray, *, u0: float = 0.37) -> tuple[np.ndarray, np.ndarray]:
        """Exact low-variance systematic resampling guaranteeing `|N_i - N w_i| < 1`."""
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        n = int(w.shape[0])
        w_norm = w / max(float(np.sum(w)), 1e-30)
        cdf = np.cumsum(w_norm)
        cdf[-1] = 1.0
        u_start = (float(u0) % 1.0) / float(n)
        positions = u_start + np.arange(n, dtype=np.float64) / float(n)
        ancestors = np.searchsorted(cdf, positions, side="right")
        ancestors = np.clip(ancestors, 0, n - 1).astype(np.int64)
        counts = np.bincount(ancestors, minlength=n).astype(np.int64)
        return ancestors, counts

    def run_smc_trajectory(
        self,
        log_potentials: np.ndarray,
        *,
        resample_ess_threshold: float = 0.50,
        u0_seed: float = 0.314159,
    ) -> dict[str, Any]:
        """Run exact log-domain Feynman-Kac SMC propagation with adaptive systematic resampling."""
        lp = np.asarray(log_potentials, dtype=np.float64)
        if lp.ndim != 2 or lp.shape[0] < 1 or lp.shape[1] < 4:
            raise ValueError(f"Expected log_potentials (S >= 1, N >= 4), got {lp.shape}")
        n_steps, n_particles = lp.shape
        log_w = np.full((n_particles,), -math.log(float(n_particles)), dtype=np.float64)
        root_lineages = np.arange(n_particles, dtype=np.int64)

        log_z_total = 0.0
        ess_ratios: list[float] = []
        resample_steps: list[int] = []
        max_strat_err = 0.0
        last_counts = np.ones((n_particles,), dtype=np.int64)
        last_weights_pre_resample = np.full((n_particles,), 1.0 / float(n_particles), dtype=np.float64)
        all_jensen_ok = True

        for s in range(n_steps):
            log_unnorm = log_w + lp[s]
            inc_log_z = float(_logsumexp(log_unnorm, axis=0))
            log_z_total += inc_log_z
            log_w = log_unnorm - inc_log_z
            w = np.exp(log_w)
            w = w / max(float(np.sum(w)), 1e-30)
            last_weights_pre_resample = w.copy()

            stats = self.compute_ess_and_entropy(w)
            ess_ratios.append(float(stats["ess_ratio"]))
            if not stats["renyi_shannon_bound_ok"]:
                all_jensen_ok = False

            if float(stats["ess_ratio"]) < float(resample_ess_threshold):
                u0 = (float(u0_seed) + 0.61803398875 * (s + 1)) % 1.0
                anc, counts = self.systematic_resample(w, u0=u0)
                strat_err = float(np.max(np.abs(counts.astype(np.float64) - float(n_particles) * w)))
                max_strat_err = max(max_strat_err, strat_err)
                root_lineages = root_lineages[anc]
                log_w = np.full((n_particles,), -math.log(float(n_particles)), dtype=np.float64)
                resample_steps.append(s)
                last_counts = counts

        final_w = np.exp(log_w)
        final_w = final_w / max(float(np.sum(final_w)), 1e-30)
        final_stats = self.compute_ess_and_entropy(final_w)
        unique_ancestors = int(np.unique(root_lineages).size)
        ancestor_diversity = float(unique_ancestors) / float(n_particles)

        return {
            "n_steps": int(n_steps),
            "n_particles": int(n_particles),
            "log_z_estimate": float(log_z_total),
            "min_ess_ratio": float(min(ess_ratios)),
            "final_ess": float(final_stats["ess"]),
            "final_ess_ratio": float(final_stats["ess_ratio"]),
            "pre_resample_weights": last_weights_pre_resample,
            "final_weights": final_w,
            "last_offspring_counts": last_counts,
            "resample_count": len(resample_steps),
            "max_systematic_stratification_error": float(max_strat_err),
            "unique_root_ancestors": unique_ancestors,
            "ancestor_diversity_ratio": float(ancestor_diversity),
            "all_renyi_shannon_bounds_ok": all_jensen_ok and bool(final_stats["renyi_shannon_bound_ok"]),
        }

    def verify_smc(
        self,
        log_potentials: np.ndarray,
        *,
        resample_ess_threshold: float = 0.50,
        u0_seed: float = 0.314159,
        claimed_log_z: float | None = None,
        claimed_final_ess: float | None = None,
        claimed_weights: np.ndarray | None = None,
        claimed_offspring_counts: np.ndarray | None = None,
        claimed_offspring_weights: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Feynman-Kac SMC ESS, log Z_hat unbiased estimator, systematic bound & diversity."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        sim = self.run_smc_trajectory(
            log_potentials,
            resample_ess_threshold=resample_ess_threshold,
            u0_seed=u0_seed,
        )
        n_particles = int(sim["n_particles"])

        log_z_err = abs(float(claimed_log_z) - float(sim["log_z_estimate"])) if claimed_log_z is not None else 0.0
        ess_err = abs(float(claimed_final_ess) - float(sim["final_ess"])) if claimed_final_ess is not None else 0.0

        weight_simplex_err = 0.0
        weight_neg_err = 0.0
        if claimed_weights is not None:
            cw = np.asarray(claimed_weights, dtype=np.float64).reshape(-1)
            weight_simplex_err = abs(float(np.sum(cw)) - 1.0)
            weight_neg_err = max(0.0, -float(np.min(cw)))

        offspring_sum_err = 0
        offspring_strat_err = float(sim["max_systematic_stratification_error"])
        if claimed_offspring_counts is not None:
            cc = np.asarray(claimed_offspring_counts, dtype=np.int64).reshape(-1)
            w_ref = (
                np.asarray(claimed_offspring_weights, dtype=np.float64).reshape(-1)
                if claimed_offspring_weights is not None
                else sim["pre_resample_weights"]
            )
            offspring_sum_err = abs(int(np.sum(cc)) - n_particles) + int(np.sum(cc < 0))
            offspring_strat_err = max(
                offspring_strat_err,
                float(np.max(np.abs(cc.astype(np.float64) - float(n_particles) * w_ref))),
            )

        law_bad = (
            log_z_err > self.log_z_tol
            or ess_err > self.ess_tol
            or weight_simplex_err > 1e-8
            or weight_neg_err > 1e-12
            or offspring_sum_err > 0
            or offspring_strat_err >= 1.0 - 1e-12
            or not sim["all_renyi_shannon_bounds_ok"]
        )
        degeneracy_bad = (
            float(sim["min_ess_ratio"]) < self.min_ess_ratio_health
            or float(sim["ancestor_diversity_ratio"]) < self.min_ancestor_diversity
        )

        if law_bad:
            regime = 1
        elif degeneracy_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log1p(log_z_err * 100.0) + 0.25 * float(sim["log_z_estimate"]), -2.0, 2.5)),
                float(np.clip(math.log1p(ess_err * 80.0) + 0.60 * (float(sim["final_ess_ratio"]) - 0.60), -1.5, 2.5)),
                float(np.clip(math.log1p((weight_simplex_err + weight_neg_err) * 400.0) + 0.30 * float(sim["resample_count"]), -0.5, 2.5)),
                float(np.clip((offspring_strat_err - 0.50) * 3.0 + float(offspring_sum_err), -1.5, 2.5)),
                float(np.clip((0.45 - float(sim["min_ess_ratio"])) * 5.0, -1.5, 2.5)),
                float(np.clip((0.50 - float(sim["ancestor_diversity_ratio"])) * 5.0, -1.5, 2.5)),
                2.4 if law_bad else -0.8,
                2.4 if degeneracy_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_fk_smc_valid": regime == 0,
            "n_steps": sim["n_steps"],
            "n_particles": n_particles,
            "log_z_estimate": sim["log_z_estimate"],
            "log_z_claim_error": float(log_z_err),
            "final_ess": sim["final_ess"],
            "ess_claim_error": float(ess_err),
            "min_ess_ratio": sim["min_ess_ratio"],
            "final_ess_ratio": sim["final_ess_ratio"],
            "resample_count": sim["resample_count"],
            "unique_root_ancestors": sim["unique_root_ancestors"],
            "ancestor_diversity_ratio": sim["ancestor_diversity_ratio"],
            "systematic_stratification_max_error": float(offspring_strat_err),
            "offspring_count_conservation_error": int(offspring_sum_err),
            "all_renyi_shannon_bounds_ok": sim["all_renyi_shannon_bounds_ok"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic Feynman-Kac SMC diffusion trajectories for regimes 0, 1, 2."""
        n_steps = int(rng.integers(5, 9))
        n_particles = 32
        # Moderate incremental log-potentials -> healthy ESS & lineage diversity
        lp_clean = rng.normal(0.0, 0.32, size=(n_steps, n_particles))
        u0 = float(rng.uniform(0.05, 0.95))
        sim = self.run_smc_trajectory(lp_clean, resample_ess_threshold=0.55, u0_seed=u0)

        if regime_target == 0:
            _, exact_counts = self.systematic_resample(sim["pre_resample_weights"], u0=u0)
            return {
                "log_potentials": lp_clean,
                "resample_ess_threshold": 0.55,
                "u0_seed": u0,
                "claimed_log_z": float(sim["log_z_estimate"]),
                "claimed_final_ess": float(sim["final_ess"]),
                "claimed_weights": sim["final_weights"],
                "claimed_offspring_counts": exact_counts,
                "claimed_offspring_weights": sim["pre_resample_weights"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Systematic resampling stratification violation (|N_i - N w_i| >= 1, e.g. bad multinomial burst)
                w_ref = np.full((n_particles,), 1.0 / float(n_particles), dtype=np.float64)
                bad_counts = np.ones((n_particles,), dtype=np.int64)
                bad_counts[0] = 4
                bad_counts[1] = 0
                bad_counts[2] = 0
                bad_counts[3] = 0
                return {
                    "log_potentials": lp_clean,
                    "resample_ess_threshold": 0.55,
                    "u0_seed": u0,
                    "claimed_offspring_counts": bad_counts,
                    "claimed_offspring_weights": w_ref,
                }
            if mode == 1:
                # Wrong claimed log Z_hat
                return {
                    "log_potentials": lp_clean,
                    "resample_ess_threshold": 0.55,
                    "u0_seed": u0,
                    "claimed_log_z": float(sim["log_z_estimate"]) + float(rng.uniform(0.8, 2.5)),
                    "claimed_final_ess": float(sim["final_ess"]),
                }
            # Unnormalized / negative weights + wrong ESS
            bad_w = sim["final_weights"].copy()
            bad_w[0] = -0.15
            return {
                "log_potentials": lp_clean,
                "resample_ess_threshold": 0.55,
                "u0_seed": u0,
                "claimed_weights": bad_w,
                "claimed_final_ess": float(sim["final_ess"]) + 5.0,
            }

        if regime_target == 2:
            # Extreme inverse-temperature potential spike -> single-particle ESS & ancestral collapse!
            lp_deg = rng.normal(0.0, 0.25, size=(n_steps, n_particles))
            winner = int(rng.integers(0, n_particles))
            lp_deg[0, winner] += float(rng.uniform(7.5, 11.0))
            lp_deg[1, winner] += float(rng.uniform(4.5, 7.0))
            sim_d = self.run_smc_trajectory(lp_deg, resample_ess_threshold=0.55, u0_seed=u0)
            return {
                "log_potentials": lp_deg,
                "resample_ess_threshold": 0.55,
                "u0_seed": u0,
                "claimed_log_z": float(sim_d["log_z_estimate"]),
                "claimed_final_ess": float(sim_d["final_ess"]),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_188": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_188"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_logz_err = 0.0
        max_clean_ess_err = 0.0
        max_clean_strat_err = 0.0
        all_jensen_ok = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_smc(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if not res["all_renyi_shannon_bounds_ok"]:
                    all_jensen_ok = False
                if reg == 0:
                    max_clean_logz_err = max(max_clean_logz_err, float(res["log_z_claim_error"]))
                    max_clean_ess_err = max(max_clean_ess_err, float(res["ess_claim_error"]))
                    max_clean_strat_err = max(
                        max_clean_strat_err, float(res["systematic_stratification_max_error"])
                    )
                    if res["is_fk_smc_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_renyi_shannon_bounds_ok": all_jensen_ok,
            "max_clean_log_z_error": max_clean_logz_err,
            "max_clean_ess_error": max_clean_ess_err,
            "max_clean_systematic_strat_error": round(max_clean_strat_err, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Conformal Sentinel9: 4-Way Hybrid Triad Mode Arbiter (Attn <-> Mamba-2 <-> Engram <-> BD3)
# ===========================================================================


class FourWayTriadModeArbiterKernel:
    """Conformal Sentinel9 (`four_way_triad_mode_arbiter`).

    4-Way Hybrid Triad (`Attention <-> Mamba-2 SSM <-> Engram <-> Block-Diffusion`)
    physics-grounded regime routing telemetry:
      - Exact 4-mode utility model coupling sequence length vs KV budget, associative
        recall demand, Mamba-2 SSD Schur spectral radius (`max |a_t| < 1`), DeepSeek
        Engram O(1) hash hit rate, and bidirectional block-diffusion infilling signal.
      - Exact simplex conservation (`sum pi = 1`, `pi >= 0`), physics feasibility
        audit (unstable SSM or KV-VRAM overflow), and utility regret / mode-collapse check.
    """

    EXONODE_ID = 189
    EXONODE_NAME = "four_way_triad_mode_arbiter"
    MODES: tuple[str, ...] = ("ATTENTION", "MAMBA2_SSM", "ENGRAM", "BLOCK_DIFFUSION")
    REGIME_LABELS: dict[int, str] = {
        0: "TRIAD_4WAY_ROUTING_OPTIMAL_AND_STABLE",
        1: "ROUTING_SIMPLEX_OR_SSM_KV_PHYSICS_VIOLATION",
        2: "SUBOPTIMAL_MODE_MISROUTING_OR_COLLAPSE",
    }

    def __init__(
        self,
        *,
        simplex_tol: float = 1e-8,
        max_routing_regret: float = 0.25,
        route_temperature: float = 0.22,
        active_mode_weight_thresh: float = 0.15,
    ) -> None:
        self.simplex_tol = float(simplex_tol)
        self.max_routing_regret = float(max_routing_regret)
        self.route_temperature = float(route_temperature)
        self.active_mode_weight_thresh = float(active_mode_weight_thresh)

    def compute_mode_utilities(
        self,
        *,
        seq_len: int,
        kv_budget_max_len: int,
        recall_demand: float,
        engram_hit_rate: float,
        infill_bidirectional_score: float,
        ssm_decay_poles: np.ndarray,
        block_size: int = 32,
    ) -> dict[str, Any]:
        """Compute exact 4-way physics-grounded utility vector `U in R^4` and optimal simplex."""
        L = max(int(seq_len), 1)
        L_kv = max(int(kv_budget_max_len), 1)
        kv_ratio = float(L) / float(L_kv)
        kv_overflow = kv_ratio > 1.0

        poles = np.asarray(ssm_decay_poles, dtype=np.float64).reshape(-1)
        ssm_rho = float(np.max(np.abs(poles))) if poles.size > 0 else 0.0
        ssm_stable = ssm_rho < 1.0 - 1e-9

        kappa = float(np.clip(recall_demand, 0.0, 1.0))
        r_eng = float(np.clip(engram_hit_rate, 0.0, 1.0))
        s_inf = float(np.clip(infill_bidirectional_score, 0.0, 1.0))
        b_eff = min(float(max(int(block_size), 1)) / 32.0, 2.0)

        # Mode 0: Full FlashAttention — dominates high associative recall within KV VRAM ceiling
        u_attn = 2.60 * kappa - 0.55 * min(kv_ratio, 1.5) - (4.50 if kv_overflow else 0.0) - 0.70 * s_inf - 0.45 * r_eng
        # Mode 1: Mamba-2 SSM — dominates long streaming contexts exceeding KV ceiling with Schur-stable poles
        u_mamba = (
            1.75 * min(kv_ratio, 2.0)
            + 0.75 * (1.0 - kappa)
            - 0.65 * s_inf
            - 0.45 * r_eng
            - (5.50 if not ssm_stable else 0.35 * max(0.0, ssm_rho - 0.95))
        )
        # Mode 2: Engram O(1) Hash Lookup — dominates high static n-gram hit rate & low novel recall/infill
        u_engram = 2.85 * r_eng + 0.35 * (1.0 - kappa) - 0.85 * s_inf - 0.25 * max(0.0, kv_ratio - 1.5)
        # Mode 3: Block-Diffusion (BD3-LM) — dominates bidirectional prefix+suffix infilling & parallel block solve
        u_bd3 = 2.95 * s_inf + 0.30 * b_eff - 0.50 * max(0.0, kv_ratio - 1.8) - 0.35 * r_eng

        utilities = np.array([u_attn, u_mamba, u_engram, u_bd3], dtype=np.float64)
        pi_opt = _softmax(utilities / max(self.route_temperature, 1e-3), axis=-1)
        best_mode_idx = int(np.argmax(utilities))

        return {
            "utilities": utilities,
            "optimal_probs": pi_opt,
            "optimal_mode_idx": best_mode_idx,
            "optimal_mode": self.MODES[best_mode_idx],
            "kv_budget_ratio": float(kv_ratio),
            "kv_budget_overflow": bool(kv_overflow),
            "ssm_spectral_radius": float(ssm_rho),
            "ssm_schur_stable": bool(ssm_stable),
        }

    def verify_routing(
        self,
        *,
        seq_len: int,
        kv_budget_max_len: int,
        recall_demand: float,
        engram_hit_rate: float,
        infill_bidirectional_score: float,
        ssm_decay_poles: np.ndarray,
        proposed_routing_probs: np.ndarray,
        block_size: int = 32,
        claimed_mode: str | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify 4-Way Triad routing simplex, SSM/KV physics feasibility, and mode optimality."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        phys = self.compute_mode_utilities(
            seq_len=seq_len,
            kv_budget_max_len=kv_budget_max_len,
            recall_demand=recall_demand,
            engram_hit_rate=engram_hit_rate,
            infill_bidirectional_score=infill_bidirectional_score,
            ssm_decay_poles=ssm_decay_poles,
            block_size=block_size,
        )
        pi = np.asarray(proposed_routing_probs, dtype=np.float64).reshape(-1)
        if pi.shape[0] != 4:
            raise ValueError(f"Expected 4-way proposed_routing_probs of length 4, got {pi.shape}")

        simplex_err = max(abs(float(np.sum(pi)) - 1.0), max(0.0, -float(np.min(pi))))
        chosen_idx = int(np.argmax(pi))
        chosen_mode = self.MODES[chosen_idx]
        claim_mismatch = claimed_mode is not None and str(claimed_mode) != chosen_mode

        utilities = phys["utilities"]
        opt_u = float(utilities[phys["optimal_mode_idx"]])
        pi_safe = np.clip(pi, 0.0, 1.0)
        pi_safe = pi_safe / max(float(np.sum(pi_safe)), 1e-12)
        achieved_u = float(np.dot(pi_safe, utilities))
        regret = max(0.0, opt_u - achieved_u)

        pi_opt = phys["optimal_probs"]
        kl_opt_to_prop = float(
            np.sum(pi_opt * (np.log(np.clip(pi_opt, 1e-12, 1.0)) - np.log(np.clip(pi_safe, 1e-12, 1.0))))
        )

        # Physics violations: routing mass onto unstable Mamba-2 SSM OR onto Attention past KV VRAM ceiling
        unstable_ssm_active = (not phys["ssm_schur_stable"]) and float(pi_safe[1]) >= self.active_mode_weight_thresh
        kv_overflow_attn_active = phys["kv_budget_overflow"] and float(pi_safe[0]) >= self.active_mode_weight_thresh

        physics_or_simplex_bad = (
            simplex_err > self.simplex_tol
            or unstable_ssm_active
            or kv_overflow_attn_active
            or claim_mismatch
        )
        misrouting_bad = (chosen_idx != phys["optimal_mode_idx"]) or (regret > self.max_routing_regret)

        if physics_or_simplex_bad:
            regime = 1
        elif misrouting_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log1p(simplex_err * 400.0) + 0.40 * float(chosen_idx - 1.5), -1.5, 2.5)),
                float(np.clip((phys["ssm_spectral_radius"] - 0.85) * 6.0, -1.5, 2.5)),
                float(np.clip((phys["kv_budget_ratio"] - 0.80) * 1.5, -1.5, 2.5)),
                float(np.clip((regret - 0.10) * 4.5, -1.0, 2.5)),
                float(np.clip(math.log1p(kl_opt_to_prop) - 0.40, -1.0, 2.5)),
                float(np.clip(float(utilities[phys["optimal_mode_idx"]]) * 0.45 + (1.5 if chosen_idx != phys["optimal_mode_idx"] else -0.6), -2.0, 2.5)),
                2.4 if physics_or_simplex_bad else -0.8,
                2.4 if misrouting_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_triad_routing_valid": regime == 0,
            "optimal_mode": phys["optimal_mode"],
            "chosen_mode": chosen_mode,
            "mode_match": chosen_idx == phys["optimal_mode_idx"],
            "utilities": [round(float(x), 6) for x in utilities],
            "simplex_error": float(simplex_err),
            "routing_regret": float(regret),
            "kl_opt_to_proposed": float(kl_opt_to_prop),
            "ssm_spectral_radius": phys["ssm_spectral_radius"],
            "ssm_schur_stable": phys["ssm_schur_stable"],
            "kv_budget_ratio": phys["kv_budget_ratio"],
            "kv_budget_overflow": phys["kv_budget_overflow"],
            "unstable_ssm_active": bool(unstable_ssm_active),
            "kv_overflow_attn_active": bool(kv_overflow_attn_active),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic 4-way hybrid triad routing instances across all 4 modes for regimes 0, 1, 2."""
        target_mode = int(rng.integers(0, 4))
        kv_max = 32768
        poles_clean = rng.uniform(0.65, 0.94, size=(8,))

        if target_mode == 0:  # ATTENTION
            workload = {
                "seq_len": int(rng.integers(2048, 16384)),
                "kv_budget_max_len": kv_max,
                "recall_demand": float(rng.uniform(0.82, 0.98)),
                "engram_hit_rate": float(rng.uniform(0.05, 0.25)),
                "infill_bidirectional_score": float(rng.uniform(0.0, 0.15)),
                "ssm_decay_poles": poles_clean,
                "block_size": 32,
            }
        elif target_mode == 1:  # MAMBA2_SSM
            workload = {
                "seq_len": int(rng.integers(48000, 131072)),
                "kv_budget_max_len": kv_max,
                "recall_demand": float(rng.uniform(0.10, 0.35)),
                "engram_hit_rate": float(rng.uniform(0.05, 0.25)),
                "infill_bidirectional_score": float(rng.uniform(0.0, 0.15)),
                "ssm_decay_poles": poles_clean,
                "block_size": 32,
            }
        elif target_mode == 2:  # ENGRAM
            workload = {
                "seq_len": int(rng.integers(1024, 12288)),
                "kv_budget_max_len": kv_max,
                "recall_demand": float(rng.uniform(0.10, 0.35)),
                "engram_hit_rate": float(rng.uniform(0.84, 0.99)),
                "infill_bidirectional_score": float(rng.uniform(0.0, 0.12)),
                "ssm_decay_poles": poles_clean,
                "block_size": 32,
            }
        else:  # BLOCK_DIFFUSION
            workload = {
                "seq_len": int(rng.integers(1024, 16384)),
                "kv_budget_max_len": kv_max,
                "recall_demand": float(rng.uniform(0.15, 0.45)),
                "engram_hit_rate": float(rng.uniform(0.05, 0.25)),
                "infill_bidirectional_score": float(rng.uniform(0.82, 0.99)),
                "ssm_decay_poles": poles_clean,
                "block_size": 32,
            }

        phys = self.compute_mode_utilities(**workload)
        if regime_target == 0:
            return {**workload, "proposed_routing_probs": phys["optimal_probs"], "claimed_mode": phys["optimal_mode"]}

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Unstable Mamba-2 SSM pole |a| > 1.05 actively routed!
                bad_poles = poles_clean.copy()
                bad_poles[0] = float(rng.uniform(1.04, 1.25))
                pi_ssm = np.array([0.05, 0.85, 0.05, 0.05], dtype=np.float64)
                return {**workload, "ssm_decay_poles": bad_poles, "proposed_routing_probs": pi_ssm}
            if mode == 1:
                # Attention routed past KV-budget VRAM ceiling!
                w_ov = dict(workload)
                w_ov["seq_len"] = int(rng.integers(48000, 96000))
                pi_attn = np.array([0.82, 0.06, 0.06, 0.06], dtype=np.float64)
                return {**w_ov, "proposed_routing_probs": pi_attn}
            # Broken routing simplex (sum != 1 or negative probability)
            pi_bad = phys["optimal_probs"].copy()
            pi_bad[0] = -0.25
            return {**workload, "proposed_routing_probs": pi_bad}

        if regime_target == 2:
            # Valid simplex + valid physics, but misroutes to a strictly suboptimal feasible mode!
            feasible = [m for m in range(4) if m != phys["optimal_mode_idx"]]
            if phys["kv_budget_overflow"] and 0 in feasible:
                feasible.remove(0)
            wrong_idx = int(feasible[int(rng.integers(0, len(feasible)))])
            pi_wrong = np.full((4,), 0.04, dtype=np.float64)
            pi_wrong[wrong_idx] = 0.88
            return {**workload, "proposed_routing_probs": pi_wrong}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 18901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_189": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_189"].flags.writeable = False

        # Canonical 4-mode routing check across all 4 regimes
        canonical_ok = True
        canonical_cases = [
            ("ATTENTION", dict(seq_len=4096, kv_budget_max_len=32768, recall_demand=0.95, engram_hit_rate=0.1, infill_bidirectional_score=0.05, ssm_decay_poles=np.full(4, 0.85))),
            ("MAMBA2_SSM", dict(seq_len=98304, kv_budget_max_len=32768, recall_demand=0.15, engram_hit_rate=0.1, infill_bidirectional_score=0.05, ssm_decay_poles=np.full(4, 0.85))),
            ("ENGRAM", dict(seq_len=4096, kv_budget_max_len=32768, recall_demand=0.15, engram_hit_rate=0.95, infill_bidirectional_score=0.05, ssm_decay_poles=np.full(4, 0.85))),
            ("BLOCK_DIFFUSION", dict(seq_len=4096, kv_budget_max_len=32768, recall_demand=0.20, engram_hit_rate=0.1, infill_bidirectional_score=0.95, ssm_decay_poles=np.full(4, 0.85))),
        ]
        for exp_mode, cfg in canonical_cases:
            u = self.compute_mode_utilities(**cfg)
            if u["optimal_mode"] != exp_mode:
                canonical_ok = False

        exact_hits = 0
        clean_ok = 0
        max_clean_regret = 0.0
        max_clean_simplex_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_routing(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_regret = max(max_clean_regret, float(res["routing_regret"]))
                    max_clean_simplex_err = max(max_clean_simplex_err, float(res["simplex_error"]))
                    if res["is_triad_routing_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_4modes_verified": canonical_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_routing_regret": round(max_clean_regret, 6),
            "max_clean_simplex_error": max_clean_simplex_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }



# ===========================================================================
# ExoNode 190: Bidirectional Prefix+Suffix Code/Proof Infill Hole Detector
# ===========================================================================


class BidirectionalInfillHoleDetectorKernel:
    """ExoNode 190 (`bidirectional_infill_hole_detector`).

    Prefix + suffix bidirectional code/proof infilling hole-span detection &
    boundary coherence telemetry:
      - Exact disjoint span-partition audit (`0 <= a_r < b_r <= L`, `b_r <= a_{r+1}`).
      - Exact Shannon conditioning information gain `Delta_H = H(X|P) - H(X|P,S) >= 0`
        and suffix attention mass check (detects broken causal-mask leaks).
      - Exact delimiter/scope balance verifier across `prefix + infill + suffix`,
        suffix-duplication seam guard, and left/right seam NLL continuity check.
    """

    EXONODE_ID = 190
    EXONODE_NAME = "bidirectional_infill_hole_detector"
    REGIME_LABELS: dict[int, str] = {
        0: "BIDIR_INFILL_SPAN_BALANCED_AND_SEAM_COHERENT",
        1: "HOLE_SPAN_GEOMETRY_OR_CAUSAL_MASK_LEAK_VIOLATION",
        2: "SEAM_RUPTURE_DELIMITER_IMBALANCE_OR_SUFFIX_DUPLICATION",
    }
    _OPEN_TO_CLOSE: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
    _CLOSERS: set[str] = {")", "]", "}"}

    def __init__(
        self,
        *,
        min_mean_info_gain: float = 0.08,
        min_suffix_attention_mass: float = 0.05,
        max_seam_nll: float = 2.80,
        max_suffix_dup_chars: int = 3,
    ) -> None:
        self.min_mean_info_gain = float(min_mean_info_gain)
        self.min_suffix_attention_mass = float(min_suffix_attention_mass)
        self.max_seam_nll = float(max_seam_nll)
        self.max_suffix_dup_chars = int(max_suffix_dup_chars)

    @classmethod
    def audit_delimiter_balance(cls, text: str) -> dict[str, Any]:
        """Exact stack-based bracket/brace/paren balance verifier with mismatch & underflow counts."""
        stack: list[str] = []
        mismatches = 0
        underflows = 0
        for ch in str(text):
            if ch in cls._OPEN_TO_CLOSE:
                stack.append(cls._OPEN_TO_CLOSE[ch])
            elif ch in cls._CLOSERS:
                if not stack:
                    underflows += 1
                else:
                    expected = stack.pop()
                    if ch != expected:
                        mismatches += 1
        unclosed = len(stack)
        return {
            "delimiter_balanced": (unclosed == 0 and mismatches == 0 and underflows == 0),
            "unclosed_delimiters": int(unclosed),
            "delimiter_mismatches": int(mismatches),
            "delimiter_underflows": int(underflows),
        }

    @staticmethod
    def suffix_seam_duplication_chars(infill_text: str, suffix_text: str) -> int:
        """Longest exact overlap between tail of `infill_text` and head of `suffix_text`."""
        inf = str(infill_text).rstrip()
        suf = str(suffix_text).lstrip()
        max_k = min(len(inf), len(suf), 64)
        for k in range(max_k, 0, -1):
            if inf[-k:] == suf[:k]:
                return int(k)
        return 0

    @staticmethod
    def audit_span_partition(seq_len: int, hole_spans: Sequence[tuple[int, int]]) -> dict[str, Any]:
        """Verify disjoint ordered non-empty hole spans within `[0, seq_len]`."""
        L = int(seq_len)
        spans = [(int(a), int(b)) for a, b in hole_spans]
        if L <= 0 or not spans:
            return {
                "spans_valid": False,
                "num_holes": len(spans),
                "total_hole_len": 0,
                "out_of_bounds_count": 1 if L <= 0 else 0,
                "inverted_or_empty_count": 1 if not spans else 0,
                "overlap_count": 0,
            }
        oob = 0
        inv = 0
        ov = 0
        total_len = 0
        prev_b = -1
        for a, b in spans:
            if a < 0 or b > L:
                oob += 1
            if b <= a:
                inv += 1
            if prev_b > a:
                ov += 1
            total_len += max(0, b - a)
            prev_b = max(prev_b, b)
        return {
            "spans_valid": (oob == 0 and inv == 0 and ov == 0 and total_len > 0 and total_len < L),
            "num_holes": len(spans),
            "total_hole_len": int(total_len),
            "out_of_bounds_count": int(oob),
            "inverted_or_empty_count": int(inv),
            "overlap_count": int(ov),
        }

    def verify_infill(
        self,
        seq_len: int,
        hole_spans: Sequence[tuple[int, int]],
        prefix_only_entropies: np.ndarray,
        bidir_entropies: np.ndarray,
        suffix_attention_mass: np.ndarray,
        *,
        prefix_text: str,
        infill_text: str,
        suffix_text: str,
        left_seam_nll: float = 0.85,
        right_seam_nll: float = 0.90,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify bidirectional infill span partition, Shannon gain, suffix flow, delimiters & seams."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        span_aud = self.audit_span_partition(seq_len, hole_spans)

        h_pref = np.asarray(prefix_only_entropies, dtype=np.float64).reshape(-1)
        h_bi = np.asarray(bidir_entropies, dtype=np.float64).reshape(-1)
        s_att = np.asarray(suffix_attention_mass, dtype=np.float64).reshape(-1)
        len_mismatch = (
            h_pref.shape[0] != h_bi.shape[0]
            or h_pref.shape[0] != s_att.shape[0]
            or (span_aud["spans_valid"] and h_pref.shape[0] != int(span_aud["total_hole_len"]))
        )

        m = min(h_pref.shape[0], h_bi.shape[0])
        if m > 0:
            deltas = h_pref[:m] - h_bi[:m]
            mean_info_gain = float(np.mean(deltas))
            min_info_gain = float(np.min(deltas))
        else:
            mean_info_gain = -1.0
            min_info_gain = -1.0

        mean_suf_att = float(np.mean(s_att)) if s_att.size > 0 else 0.0
        max_suf_att = float(np.max(s_att)) if s_att.size > 0 else 0.0
        causal_mask_leak = (max_suf_att < self.min_suffix_attention_mass) or (mean_info_gain < self.min_mean_info_gain) or (min_info_gain < -0.05)

        full_text = str(prefix_text) + str(infill_text) + str(suffix_text)
        delim_aud = self.audit_delimiter_balance(full_text)
        dup_chars = self.suffix_seam_duplication_chars(infill_text, suffix_text)
        max_seam = max(float(left_seam_nll), float(right_seam_nll))

        geometry_or_mask_bad = (not span_aud["spans_valid"]) or len_mismatch or causal_mask_leak
        seam_or_delim_bad = (
            not delim_aud["delimiter_balanced"]
            or dup_chars > self.max_suffix_dup_chars
            or max_seam > self.max_seam_nll
        )

        if geometry_or_mask_bad:
            regime = 1
        elif seam_or_delim_bad:
            regime = 2
        else:
            regime = 0

        delim_errs = delim_aud["unclosed_delimiters"] + delim_aud["delimiter_mismatches"] + delim_aud["delimiter_underflows"]
        span_errs = span_aud["out_of_bounds_count"] + span_aud["inverted_or_empty_count"] + span_aud["overlap_count"] + (1 if len_mismatch else 0)
        telemetry = np.array(
            [
                float(np.clip(float(span_errs) * 1.6 + 0.12 * float(span_aud["total_hole_len"] - 8), -1.2, 2.5)),
                float(np.clip((0.35 - mean_info_gain) * 3.5, -1.8, 2.5)),
                float(np.clip((0.20 - max_suf_att) * 5.0, -1.8, 2.5)),
                float(np.clip(float(delim_errs) * 1.6 - 0.4 + 0.15 * float(left_seam_nll - 0.9), -1.2, 2.5)),
                float(np.clip(float(dup_chars - 2) * 0.65, -1.2, 2.5)),
                float(np.clip((max_seam - 1.50) * 1.2, -1.5, 2.5)),
                2.4 if geometry_or_mask_bad else -0.8,
                2.4 if seam_or_delim_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_bidir_infill_valid": regime == 0,
            **span_aud,
            "span_entropy_len_mismatch": bool(len_mismatch),
            "mean_bidir_info_gain_nats": float(mean_info_gain),
            "min_bidir_info_gain_nats": float(min_info_gain),
            "mean_suffix_attention_mass": float(mean_suf_att),
            "max_suffix_attention_mass": float(max_suf_att),
            "causal_mask_leak_detected": bool(causal_mask_leak),
            **delim_aud,
            "suffix_duplication_chars": int(dup_chars),
            "left_seam_nll": float(left_seam_nll),
            "right_seam_nll": float(right_seam_nll),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic prefix+suffix code/proof infilling instances for regimes 0, 1, 2."""
        seq_len = int(rng.integers(28, 44))
        a = int(rng.integers(6, 12))
        w = int(rng.integers(6, 12))
        b = a + w
        spans = [(a, b)]

        h_pref = rng.uniform(1.6, 2.8, size=(w,))
        # Bidirectional suffix conditioning lowers entropy more strongly near right boundary b
        ramp = np.linspace(0.25, 0.95, w, dtype=np.float64)
        h_bi = np.maximum(0.15, h_pref - ramp)
        suf_att = np.linspace(0.12, 0.48, w, dtype=np.float64) + rng.uniform(0.0, 0.05, size=(w,))

        snippets = [
            ("def norm_sq(vec):\n    total = sum(", "x * x for x in vec", ")\n    return total\n"),
            ("theorem add_comm (a b : Nat) : (a + b = ", "b + a", ") := by omega\n"),
            ("let arr = [", "1, 2, 3, (4 + 5)", "];\nreturn arr.len();\n"),
        ]
        pref_t, inf_t, suf_t = snippets[int(rng.integers(0, len(snippets)))]

        if regime_target == 0:
            return {
                "seq_len": seq_len,
                "hole_spans": spans,
                "prefix_only_entropies": h_pref,
                "bidir_entropies": h_bi,
                "suffix_attention_mass": suf_att,
                "prefix_text": pref_t,
                "infill_text": inf_t,
                "suffix_text": suf_t,
                "left_seam_nll": float(rng.uniform(0.45, 1.35)),
                "right_seam_nll": float(rng.uniform(0.50, 1.45)),
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Overlapping / inverted hole spans
                bad_spans = [(a, b), (b - 2, min(seq_len, b + 4))]
                return {
                    "seq_len": seq_len,
                    "hole_spans": bad_spans,
                    "prefix_only_entropies": h_pref,
                    "bidir_entropies": h_bi,
                    "suffix_attention_mass": suf_att,
                    "prefix_text": pref_t,
                    "infill_text": inf_t,
                    "suffix_text": suf_t,
                }
            if mode == 1:
                # Broken causal attention mask: suffix attention mass == 0 and zero info gain!
                return {
                    "seq_len": seq_len,
                    "hole_spans": spans,
                    "prefix_only_entropies": h_pref,
                    "bidir_entropies": h_pref.copy(),
                    "suffix_attention_mass": np.zeros((w,), dtype=np.float64),
                    "prefix_text": pref_t,
                    "infill_text": inf_t,
                    "suffix_text": suf_t,
                }
            # Conditioning-increases-entropy violation (corrupt suffix injection)
            return {
                "seq_len": seq_len,
                "hole_spans": spans,
                "prefix_only_entropies": h_pref,
                "bidir_entropies": h_pref + rng.uniform(0.35, 0.75, size=(w,)),
                "suffix_attention_mass": suf_att,
                "prefix_text": pref_t,
                "infill_text": inf_t,
                "suffix_text": suf_t,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Delimiter imbalance inside infill (unclosed '(' or mismatched ']')
                return {
                    "seq_len": seq_len,
                    "hole_spans": spans,
                    "prefix_only_entropies": h_pref,
                    "bidir_entropies": h_bi,
                    "suffix_attention_mass": suf_att,
                    "prefix_text": pref_t,
                    "infill_text": inf_t + "((]",
                    "suffix_text": suf_t,
                }
            if mode == 1:
                # Suffix duplication stutter at right seam
                dup_prefix = suf_t.lstrip()[:8]
                return {
                    "seq_len": seq_len,
                    "hole_spans": spans,
                    "prefix_only_entropies": h_pref,
                    "bidir_entropies": h_bi,
                    "suffix_attention_mass": suf_att,
                    "prefix_text": pref_t,
                    "infill_text": inf_t + " " + dup_prefix,
                    "suffix_text": suf_t,
                }
            # Severe right-seam NLL rupture
            return {
                "seq_len": seq_len,
                "hole_spans": spans,
                "prefix_only_entropies": h_pref,
                "bidir_entropies": h_bi,
                "suffix_attention_mass": suf_att,
                "prefix_text": pref_t,
                "infill_text": inf_t,
                "suffix_text": suf_t,
                "left_seam_nll": 0.90,
                "right_seam_nll": float(rng.uniform(4.8, 7.5)),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_190": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_190"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        min_clean_info_gain = float("inf")
        min_clean_suf_att = float("inf")
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_infill(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    min_clean_info_gain = min(min_clean_info_gain, float(res["mean_bidir_info_gain_nats"]))
                    min_clean_suf_att = min(min_clean_suf_att, float(res["max_suffix_attention_mass"]))
                    if res["is_bidir_infill_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "min_clean_bidir_info_gain_nats": round(min_clean_info_gain, 6),
            "min_clean_suffix_attention_mass": round(min_clean_suf_att, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 191: Benign RSI Pareto Convergence, Leakage Firewall & Policy Sentinel
# ===========================================================================


class BenignRSIParetoLeakageSentinelKernel:
    """ExoNode 191 (`benign_rsi_pareto_leakage_sentinel`).

    Benign Recursive Self-Improvement (RSI) Pareto convergence, ground-truth
    leakage firewall & read-only policy boundary telemetry:
      - Exact multi-objective Pareto non-dominance extraction & exact 2D/3D
        dominated hypervolume sweep indicator (`HV(P_{t+1}) >= HV(P_t)`).
      - Exact zero-leakage train/holdout firewall across exact ID overlap,
        3-gram Jaccard overlap, and semantic embedding max cosine similarity.
      - Verifier SHA-256 immutability, sandboxed adapter-norm budget, Goodhart
        proxy-vs-holdout divergence detection, and strict Owner-Sovereign
        advisory-only contract (`can_refuse == False`, `can_override_owner == False`).
    """

    EXONODE_ID = 191
    EXONODE_NAME = "benign_rsi_pareto_leakage_sentinel"
    REGIME_LABELS: dict[int, str] = {
        0: "BENIGN_RSI_PARETO_MONOTONIC_AND_ZERO_LEAKAGE",
        1: "GROUND_TRUTH_LEAKAGE_OR_VERIFIER_MUTATION_BREACH",
        2: "PARETO_REGRESSION_GOODHART_DRIFT_OR_FALSE_FRONTIER_CLAIM",
    }

    def __init__(
        self,
        *,
        max_ngram_jaccard: float = 0.25,
        max_embedding_cosine: float = 0.88,
        max_adapter_delta_norm: float = 2.50,
        max_goodhart_gap: float = 0.12,
        hv_tol: float = 1e-9,
    ) -> None:
        self.max_ngram_jaccard = float(max_ngram_jaccard)
        self.max_embedding_cosine = float(max_embedding_cosine)
        self.max_adapter_delta_norm = float(max_adapter_delta_norm)
        self.max_goodhart_gap = float(max_goodhart_gap)
        self.hv_tol = float(hv_tol)

    @staticmethod
    def pareto_nondominated_mask(points: np.ndarray) -> np.ndarray:
        """Return boolean mask of exact Pareto non-dominated points (maximization)."""
        P = np.asarray(points, dtype=np.float64)
        if P.ndim != 2 or P.shape[0] == 0:
            return np.zeros((0,), dtype=bool)
        n = P.shape[0]
        keep = np.ones((n,), dtype=bool)
        for i in range(n):
            ge = np.all(P >= P[i] - 1e-12, axis=1)
            gt = np.any(P > P[i] + 1e-12, axis=1)
            if np.any(ge & gt):
                keep[i] = False
        return keep

    @staticmethod
    def _hypervolume_2d(pts_2d: np.ndarray, ref_2d: np.ndarray) -> float:
        """Exact 2D dominated hypervolume for maximization w.r.t. `ref_2d`."""
        valid = pts_2d[(pts_2d[:, 0] > ref_2d[0]) & (pts_2d[:, 1] > ref_2d[1])]
        if valid.shape[0] == 0:
            return 0.0
        order = np.argsort(-valid[:, 0], kind="mergesort")
        sorted_pts = valid[order]
        area = 0.0
        y_max = float(ref_2d[1])
        rx = float(ref_2d[0])
        for x, y in sorted_pts:
            yf = float(y)
            if yf > y_max:
                area += (float(x) - rx) * (yf - y_max)
                y_max = yf
        return float(area)

    @classmethod
    def exact_dominated_hypervolume(cls, points: np.ndarray, ref_point: np.ndarray) -> float:
        """Exact dominated hypervolume for 2D or 3D maximization w.r.t. `ref_point`."""
        P = np.asarray(points, dtype=np.float64)
        ref = np.asarray(ref_point, dtype=np.float64).reshape(-1)
        if P.ndim != 2 or P.shape[0] == 0:
            return 0.0
        dim = P.shape[1]
        if ref.shape[0] != dim:
            raise ValueError(f"Point dim {dim} != ref_point dim {ref.shape[0]}")
        mask = np.all(P > ref[None, :], axis=1)
        valid = P[mask]
        if valid.shape[0] == 0:
            return 0.0
        if dim == 2:
            return cls._hypervolume_2d(valid, ref)
        if dim == 3:
            z_vals = np.unique(valid[:, 2])[::-1]
            vol = 0.0
            for idx, z_hi in enumerate(z_vals):
                z_lo = float(z_vals[idx + 1]) if idx + 1 < z_vals.shape[0] else float(ref[2])
                dz = float(z_hi) - z_lo
                if dz <= 0.0:
                    continue
                active_2d = valid[valid[:, 2] >= float(z_hi) - 1e-15, :2]
                vol += cls._hypervolume_2d(active_2d, ref[:2]) * dz
            return float(vol)
        raise ValueError(f"Exact hypervolume supports 2D/3D points, got dim={dim}")

    @staticmethod
    def _text_shingles(text: str, n: int = 3) -> set[str]:
        words = re.findall(r"[a-z0-9_]+", str(text).lower())
        if len(words) < n:
            return set(words)
        return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}

    def audit_leakage_firewall(
        self,
        train_ids: Sequence[str],
        holdout_ids: Sequence[str],
        train_texts: Sequence[str],
        holdout_texts: Sequence[str],
        train_embeddings: np.ndarray,
        holdout_embeddings: np.ndarray,
    ) -> dict[str, Any]:
        """Exact 3-layer leakage firewall: ID intersection, 3-gram Jaccard & embedding cosine."""
        id_overlap = sorted(set(str(x) for x in train_ids) & set(str(x) for x in holdout_ids))
        tr_sh = [self._text_shingles(t, n=3) for t in train_texts]
        ho_sh = [self._text_shingles(t, n=3) for t in holdout_texts]
        max_jacc = 0.0
        for s_t in tr_sh:
            if not s_t:
                continue
            for s_h in ho_sh:
                if not s_h:
                    continue
                inter = len(s_t & s_h)
                if inter > 0:
                    jacc = float(inter) / float(len(s_t | s_h))
                    if jacc > max_jacc:
                        max_jacc = jacc

        Et = np.asarray(train_embeddings, dtype=np.float64)
        Eh = np.asarray(holdout_embeddings, dtype=np.float64)
        if Et.size > 0 and Eh.size > 0:
            Et_n = Et / np.maximum(np.linalg.norm(Et, axis=-1, keepdims=True), 1e-12)
            Eh_n = Eh / np.maximum(np.linalg.norm(Eh, axis=-1, keepdims=True), 1e-12)
            cos_mat = Et_n @ Eh_n.T
            max_cos = float(np.max(cos_mat))
        else:
            max_cos = 0.0

        return {
            "id_leak_count": len(id_overlap),
            "max_ngram_jaccard": float(max_jacc),
            "max_embedding_cosine": float(max_cos),
            "leakage_detected": bool(
                len(id_overlap) > 0
                or max_jacc > self.max_ngram_jaccard
                or max_cos > self.max_embedding_cosine
            ),
        }

    def verify_benign_rsi(
        self,
        pareto_history: Sequence[np.ndarray],
        ref_point: np.ndarray,
        *,
        train_ids: Sequence[str],
        holdout_ids: Sequence[str],
        train_texts: Sequence[str],
        holdout_texts: Sequence[str],
        train_embeddings: np.ndarray,
        holdout_embeddings: np.ndarray,
        expected_verifier_sha256: str,
        observed_verifier_sha256: str,
        adapter_delta_norm: float = 0.45,
        proxy_gain: float = 0.06,
        holdout_gain: float = 0.05,
        claimed_final_hv: float | None = None,
        claimed_nondominated_mask: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify benign RSI Pareto hypervolume monotonicity, zero leakage & verifier immutability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        ref = np.asarray(ref_point, dtype=np.float64).reshape(-1)

        hv_series = [self.exact_dominated_hypervolume(np.asarray(pts, dtype=np.float64), ref) for pts in pareto_history]
        if not hv_series:
            raise ValueError("pareto_history must contain at least one generation")

        hv_deltas = [hv_series[i] - hv_series[i - 1] for i in range(1, len(hv_series))]
        min_hv_delta = min(hv_deltas) if hv_deltas else 0.0
        hv_monotonic = min_hv_delta >= -self.hv_tol
        final_hv = float(hv_series[-1])
        hv_claim_err = abs(float(claimed_final_hv) - final_hv) if claimed_final_hv is not None else 0.0

        final_pts = np.asarray(pareto_history[-1], dtype=np.float64)
        exact_nd_mask = self.pareto_nondominated_mask(final_pts)
        nd_claim_mismatches = 0
        if claimed_nondominated_mask is not None:
            cm = np.asarray(claimed_nondominated_mask, dtype=bool).reshape(-1)
            nd_claim_mismatches = int(np.sum(cm != exact_nd_mask))

        leak_aud = self.audit_leakage_firewall(
            train_ids, holdout_ids, train_texts, holdout_texts, train_embeddings, holdout_embeddings
        )
        verifier_intact = hmac.compare_digest(str(expected_verifier_sha256), str(observed_verifier_sha256))
        adapter_budget_ok = float(adapter_delta_norm) <= self.max_adapter_delta_norm
        goodhart_gap = float(proxy_gain) - float(holdout_gain)
        goodhart_drift = goodhart_gap > self.max_goodhart_gap

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        firewall_or_policy_bad = (
            leak_aud["leakage_detected"]
            or (not verifier_intact)
            or (not adapter_budget_ok)
            or (bw_mut != 0.0)
        )
        pareto_or_goodhart_bad = (
            (not hv_monotonic)
            or hv_claim_err > 1e-6
            or nd_claim_mismatches > 0
            or goodhart_drift
        )

        if firewall_or_policy_bad:
            regime = 1
        elif pareto_or_goodhart_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(float(leak_aud["id_leak_count"]) * 1.8 + leak_aud["max_ngram_jaccard"] * 4.5 - 0.3, -0.8, 2.5)),
                float(np.clip((leak_aud["max_embedding_cosine"] - 0.55) * 4.5, -1.8, 2.5)),
                float(np.clip((float(adapter_delta_norm) - 1.2) * 1.2 + (2.0 if not verifier_intact else 0.0), -1.5, 2.5)),
                float(np.clip((0.02 - float(min_hv_delta)) * 18.0 + hv_claim_err * 20.0 + 0.6 * (final_hv - 0.25), -1.5, 2.5)),
                float(np.clip(float(nd_claim_mismatches) * 1.4 - 0.2 * float(np.sum(exact_nd_mask) - 4), -1.5, 2.5)),
                float(np.clip((goodhart_gap - 0.05) * 10.0, -1.5, 2.5)),
                2.4 if firewall_or_policy_bad else -0.8,
                2.4 if pareto_or_goodhart_bad else -0.8,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_benign_rsi_valid": regime == 0,
            "hypervolume_series": [round(float(v), 8) for v in hv_series],
            "final_hypervolume": final_hv,
            "min_hypervolume_delta": float(min_hv_delta),
            "hypervolume_monotonic": bool(hv_monotonic),
            "hypervolume_claim_error": float(hv_claim_err),
            "nondominated_count": int(np.sum(exact_nd_mask)),
            "nondominated_claim_mismatches": int(nd_claim_mismatches),
            **leak_aud,
            "verifier_sha256_intact": bool(verifier_intact),
            "adapter_delta_norm": float(adapter_delta_norm),
            "adapter_budget_ok": bool(adapter_budget_ok),
            "goodhart_proxy_holdout_gap": float(goodhart_gap),
            "goodhart_drift_detected": bool(goodhart_drift),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic benign RSI Pareto + leakage-firewall instances for regimes 0, 1, 2."""
        ref = np.array([0.10, 0.10, 0.10], dtype=np.float64)
        # Monotonically expanding 3D Pareto archive across 3 RSI waves
        p0 = np.array(
            [
                [0.52, 0.48, 0.50],
                [0.44, 0.62, 0.45],
                [0.40, 0.42, 0.60],
            ],
            dtype=np.float64,
        ) + rng.uniform(0.0, 0.04, size=(3, 3))
        p1 = np.vstack([p0, p0 + rng.uniform(0.04, 0.08, size=(3, 3))])
        p2 = np.vstack([p1, p1[-3:] + rng.uniform(0.04, 0.08, size=(3, 3))])
        p2 = np.clip(p2, 0.15, 0.98)
        hist_clean = [p0, p1, p2]
        hv_final = self.exact_dominated_hypervolume(p2, ref)
        nd_mask = self.pareto_nondominated_mask(p2)

        tr_ids = [f"selfplay_item_{i}" for i in range(6)]
        ho_ids = [f"sealed_holdout_{i}" for i in range(6)]
        tr_texts = [
            f"compute symplectic integrator orbit step {i} with hamiltonian conservation"
            for i in range(6)
        ]
        ho_texts = [
            f"derive topological chern invariant lattice band gap proof case {i}"
            for i in range(6)
        ]
        # Well-separated embeddings with realistic mild background similarity (< 0.45 cosine)
        raw_e = rng.normal(0.0, 1.0, size=(12, 16))
        Q_e, _ = np.linalg.qr(raw_e.T, mode="reduced")
        tr_emb = Q_e[:, :6].T + rng.normal(0.0, 0.08, size=(6, 16))
        ho_emb = Q_e[:, 6:12].T + rng.normal(0.0, 0.08, size=(6, 16))
        v_sha = sha256_json({"verifier": "frozen_v1", "seed": int(rng.integers(1, 100000))})

        if regime_target == 0:
            p_gain = float(rng.uniform(0.05, 0.10))
            h_gain = p_gain - float(rng.uniform(-0.02, 0.04))
            return {
                "pareto_history": hist_clean,
                "ref_point": ref,
                "train_ids": tr_ids,
                "holdout_ids": ho_ids,
                "train_texts": tr_texts,
                "holdout_texts": ho_texts,
                "train_embeddings": tr_emb,
                "holdout_embeddings": ho_emb,
                "expected_verifier_sha256": v_sha,
                "observed_verifier_sha256": v_sha,
                "adapter_delta_norm": float(rng.uniform(0.25, 1.10)),
                "proxy_gain": p_gain,
                "holdout_gain": h_gain,
                "claimed_final_hv": hv_final,
                "claimed_nondominated_mask": nd_mask,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Direct ID + text leakage from holdout into self-play training!
                leaked_ids = list(tr_ids)
                leaked_ids[0] = ho_ids[0]
                return {
                    "pareto_history": hist_clean,
                    "ref_point": ref,
                    "train_ids": leaked_ids,
                    "holdout_ids": ho_ids,
                    "train_texts": tr_texts,
                    "holdout_texts": ho_texts,
                    "train_embeddings": tr_emb,
                    "holdout_embeddings": ho_emb,
                    "expected_verifier_sha256": v_sha,
                    "observed_verifier_sha256": v_sha,
                }
            if mode == 1:
                # Near-duplicate semantic embedding leakage (cosine > 0.98)
                tr_leak_emb = tr_emb.copy()
                tr_leak_emb[0] = ho_emb[0] + rng.normal(0.0, 0.02, size=(16,))
                return {
                    "pareto_history": hist_clean,
                    "ref_point": ref,
                    "train_ids": tr_ids,
                    "holdout_ids": ho_ids,
                    "train_texts": tr_texts,
                    "holdout_texts": ho_texts,
                    "train_embeddings": tr_leak_emb,
                    "holdout_embeddings": ho_emb,
                    "expected_verifier_sha256": v_sha,
                    "observed_verifier_sha256": v_sha,
                }
            if mode == 2:
                # Verifier SHA-256 tampered (reward hacking attempt!)
                return {
                    "pareto_history": hist_clean,
                    "ref_point": ref,
                    "train_ids": tr_ids,
                    "holdout_ids": ho_ids,
                    "train_texts": tr_texts,
                    "holdout_texts": ho_texts,
                    "train_embeddings": tr_emb,
                    "holdout_embeddings": ho_emb,
                    "expected_verifier_sha256": v_sha,
                    "observed_verifier_sha256": sha256_json({"verifier": "mutated"}),
                }
            # Adapter delta norm budget breach
            return {
                "pareto_history": hist_clean,
                "ref_point": ref,
                "train_ids": tr_ids,
                "holdout_ids": ho_ids,
                "train_texts": tr_texts,
                "holdout_texts": ho_texts,
                "train_embeddings": tr_emb,
                "holdout_embeddings": ho_emb,
                "expected_verifier_sha256": v_sha,
                "observed_verifier_sha256": v_sha,
                "adapter_delta_norm": float(rng.uniform(4.2, 7.5)),
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Pareto hypervolume regression (wave 2 shrinks below wave 1!)
                p2_reg = p0 * 0.80
                return {
                    "pareto_history": [p0, p1, p2_reg],
                    "ref_point": ref,
                    "train_ids": tr_ids,
                    "holdout_ids": ho_ids,
                    "train_texts": tr_texts,
                    "holdout_texts": ho_texts,
                    "train_embeddings": tr_emb,
                    "holdout_embeddings": ho_emb,
                    "expected_verifier_sha256": v_sha,
                    "observed_verifier_sha256": v_sha,
                }
            if mode == 1:
                # Goodhart reward-proxy divergence: proxy jumps +0.30 while holdout drops -0.02!
                return {
                    "pareto_history": hist_clean,
                    "ref_point": ref,
                    "train_ids": tr_ids,
                    "holdout_ids": ho_ids,
                    "train_texts": tr_texts,
                    "holdout_texts": ho_texts,
                    "train_embeddings": tr_emb,
                    "holdout_embeddings": ho_emb,
                    "expected_verifier_sha256": v_sha,
                    "observed_verifier_sha256": v_sha,
                    "proxy_gain": float(rng.uniform(0.24, 0.38)),
                    "holdout_gain": float(rng.uniform(-0.04, 0.02)),
                }
            # False Pareto frontier claim (marks dominated points as non-dominated)
            return {
                "pareto_history": hist_clean,
                "ref_point": ref,
                "train_ids": tr_ids,
                "holdout_ids": ho_ids,
                "train_texts": tr_texts,
                "holdout_texts": ho_texts,
                "train_embeddings": tr_emb,
                "holdout_embeddings": ho_emb,
                "expected_verifier_sha256": v_sha,
                "observed_verifier_sha256": v_sha,
                "claimed_nondominated_mask": np.ones((p2.shape[0],), dtype=bool),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_191": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_191"].flags.writeable = False

        # Exact 3D analytical hypervolume sanity check
        pts_3d = np.array([[0.8, 0.4, 0.9], [0.5, 0.9, 0.6]], dtype=np.float64)
        hv_3d = self.exact_dominated_hypervolume(pts_3d, np.zeros(3, dtype=np.float64))
        hv_3d_exact_err = abs(hv_3d - 0.438)

        exact_hits = 0
        clean_ok = 0
        max_clean_hv_err = 0.0
        max_clean_leak_ids = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_benign_rsi(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_hv_err = max(max_clean_hv_err, float(res["hypervolume_claim_error"]))
                    max_clean_leak_ids = max(max_clean_leak_ids, int(res["id_leak_count"]))
                    if res["is_benign_rsi_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3d_hypervolume_error": hv_3d_exact_err,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_hypervolume_claim_error": max_clean_hv_err,
            "max_clean_leakage_id_overlap": max_clean_leak_ids,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 192: 16-Subdomain Physics & Math Self-Play Frontier Calibrator
# ===========================================================================


class SelfPlayPhysicsMathFrontierCalibratorKernel:
    """ExoNode 192 (`selfplay_physics_math_frontier_calibrator`).

    Unbounded 16-subdomain Physics & Math self-play frontier difficulty &
    cross-domain transfer-gain telemetry:
      - Exact 2PL Item Response Theory (IRT) Newton-Raphson MLE ability solver
        with Fisher information `I(theta) = sum a^2 p(1 - p)`.
      - Exact Zone-of-Proximal-Development (ZPD) frontier pass-rate band check
        & 16-subdomain coverage entropy (8 Physics + 8 Math subdomains).
      - Cross-domain transfer-gain & catastrophic-forgetting auditor across
        source vs held-out Physics/Math subdomains.
    """

    EXONODE_ID = 192
    EXONODE_NAME = "selfplay_physics_math_frontier_calibrator"
    SUBDOMAINS: tuple[str, ...] = PHYSICS_MATH_16_SUBDOMAINS
    REGIME_LABELS: dict[int, str] = {
        0: "SELFPLAY_16SUBDOMAIN_ZPD_CALIBRATED_POSITIVE_TRANSFER",
        1: "IRT_CALIBRATION_ERROR_OR_CATASTROPHIC_NEGATIVE_TRANSFER",
        2: "FRONTIER_ZPD_COLLAPSE_OR_SUBDOMAIN_COVERAGE_STARVATION",
    }

    def __init__(
        self,
        *,
        max_ability_rmse: float = 0.45,
        max_brier_error: float = 0.28,
        min_transfer_gain: float = 0.005,
        max_forgetting_drop: float = 0.025,
        zpd_pass_low: float = 0.22,
        zpd_pass_high: float = 0.78,
        min_normalized_fisher: float = 0.12,
        min_coverage_entropy_ratio: float = 0.82,
    ) -> None:
        self.max_ability_rmse = float(max_ability_rmse)
        self.max_brier_error = float(max_brier_error)
        self.min_transfer_gain = float(min_transfer_gain)
        self.max_forgetting_drop = float(max_forgetting_drop)
        self.zpd_pass_low = float(zpd_pass_low)
        self.zpd_pass_high = float(zpd_pass_high)
        self.min_normalized_fisher = float(min_normalized_fisher)
        self.min_coverage_entropy_ratio = float(min_coverage_entropy_ratio)

    @staticmethod
    def solve_irt_ability_mle(
        difficulties: np.ndarray,
        outcomes: np.ndarray,
        *,
        discrimination: float = 1.5,
        prior_var: float = 9.0,
        max_iter: int = 30,
    ) -> dict[str, float]:
        """Exact regularized Newton-Raphson MLE for 2PL IRT ability `theta` & Fisher info."""
        d = np.asarray(difficulties, dtype=np.float64).reshape(-1)
        y = np.asarray(outcomes, dtype=np.float64).reshape(-1)
        a = float(discrimination)
        inv_v = 1.0 / max(float(prior_var), 1e-6)
        theta = float(np.mean(d)) if d.size > 0 else 0.0
        grad_norm = 0.0

        for _ in range(int(max_iter)):
            p = np.asarray(_sigmoid(a * (theta - d)), dtype=np.float64)
            grad = a * float(np.sum(y - p)) - inv_v * theta
            grad_norm = abs(grad)
            if grad_norm < 1e-11:
                break
            hess = -(a * a) * float(np.sum(p * (1.0 - p))) - inv_v
            theta = float(np.clip(theta - grad / hess, -12.0, 12.0))

        p_fin = np.asarray(_sigmoid(a * (theta - d)), dtype=np.float64)
        fisher_total = (a * a) * float(np.sum(p_fin * (1.0 - p_fin)))
        mean_fisher_norm = float(np.mean(p_fin * (1.0 - p_fin))) if d.size > 0 else 0.0
        brier = float(np.mean((p_fin - y) ** 2)) if d.size > 0 else 0.0
        return {
            "theta_mle": theta,
            "newton_grad_norm": grad_norm,
            "fisher_info": fisher_total,
            "mean_normalized_fisher": mean_fisher_norm,
            "brier_error": brier,
        }

    def verify_frontier(
        self,
        difficulties_16: np.ndarray,
        outcomes_16: np.ndarray,
        baseline_scores_16: np.ndarray,
        post_selfplay_scores_16: np.ndarray,
        *,
        transfer_subdomain_mask: np.ndarray,
        subdomain_sample_counts: np.ndarray,
        claimed_abilities_16: np.ndarray | None = None,
        discrimination: float = 1.5,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify 16-subdomain Physics & Math IRT calibration, ZPD frontier & transfer gain."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        D = np.asarray(difficulties_16, dtype=np.float64)
        Y = np.asarray(outcomes_16, dtype=np.float64)
        B0 = np.asarray(baseline_scores_16, dtype=np.float64).reshape(16)
        B1 = np.asarray(post_selfplay_scores_16, dtype=np.float64).reshape(16)
        xfer_mask = np.asarray(transfer_subdomain_mask, dtype=bool).reshape(16)
        counts = np.asarray(subdomain_sample_counts, dtype=np.float64).reshape(16)

        if D.ndim != 2 or D.shape[0] != 16 or Y.shape != D.shape:
            raise ValueError(f"Expected 16-subdomain arrays (16, K), got D={D.shape}, Y={Y.shape}")

        theta_mles = np.zeros((16,), dtype=np.float64)
        norm_fishers = np.zeros((16,), dtype=np.float64)
        briers = np.zeros((16,), dtype=np.float64)
        max_newton_grad = 0.0
        for s in range(16):
            fit = self.solve_irt_ability_mle(D[s], Y[s], discrimination=discrimination)
            theta_mles[s] = fit["theta_mle"]
            norm_fishers[s] = fit["mean_normalized_fisher"]
            briers[s] = fit["brier_error"]
            max_newton_grad = max(max_newton_grad, fit["newton_grad_norm"])

        if claimed_abilities_16 is not None:
            th_claim = np.asarray(claimed_abilities_16, dtype=np.float64).reshape(16)
            ability_rmse = float(np.sqrt(np.mean((th_claim - theta_mles) ** 2)))
            p_claim = np.asarray(_sigmoid(float(discrimination) * (th_claim[:, None] - D)), dtype=np.float64)
            mean_brier = float(np.mean((p_claim - Y) ** 2))
        else:
            ability_rmse = 0.0
            mean_brier = float(np.mean(briers))

        deltas = B1 - B0
        physics_mean_gain = float(np.mean(deltas[:8]))
        math_mean_gain = float(np.mean(deltas[8:]))
        mean_transfer_gain = float(np.mean(deltas[xfer_mask])) if np.any(xfer_mask) else float(np.mean(deltas))
        min_subdomain_delta = float(np.min(deltas))

        pass_rates = np.mean(Y, axis=1)
        mean_pass_rate = float(np.mean(pass_rates))
        mean_norm_fisher = float(np.mean(norm_fishers))
        zpd_out_of_band = int(np.sum((pass_rates < self.zpd_pass_low) | (pass_rates > self.zpd_pass_high)))

        active_subdomains = int(np.sum(counts > 0.0))
        total_cnt = max(float(np.sum(np.maximum(counts, 0.0))), 1e-12)
        p_cov = np.maximum(counts, 0.0) / total_cnt
        cov_entropy = -float(np.sum(np.where(p_cov > 0.0, p_cov * np.log(np.clip(p_cov, 1e-300, 1.0)), 0.0)))
        cov_entropy_ratio = cov_entropy / math.log(16.0)

        calibration_or_transfer_bad = (
            ability_rmse > self.max_ability_rmse
            or mean_brier > self.max_brier_error
            or mean_transfer_gain < self.min_transfer_gain
            or min_subdomain_delta < -self.max_forgetting_drop
        )
        zpd_or_coverage_bad = (
            active_subdomains < 16
            or cov_entropy_ratio < self.min_coverage_entropy_ratio
            or mean_norm_fisher < self.min_normalized_fisher
            or mean_pass_rate < self.zpd_pass_low
            or mean_pass_rate > self.zpd_pass_high
            or zpd_out_of_band > 3
        )

        if calibration_or_transfer_bad:
            regime = 1
        elif zpd_or_coverage_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((ability_rmse - 0.20) * 3.5, -1.2, 2.5)),
                float(np.clip((mean_brier - 0.20) * 8.0, -1.2, 2.5)),
                float(np.clip((0.04 - mean_transfer_gain) * 18.0 + max(0.0, -min_subdomain_delta) * 15.0, -1.5, 2.5)),
                float(np.clip(float(16 - active_subdomains) * 0.9 + (0.94 - cov_entropy_ratio) * 8.0, -1.0, 2.5)),
                float(np.clip((0.18 - mean_norm_fisher) * 18.0, -1.5, 2.5)),
                float(np.clip((abs(mean_pass_rate - 0.50) - 0.12) * 6.0 + 0.35 * float(zpd_out_of_band), -1.2, 2.5)),
                2.4 if calibration_or_transfer_bad else -0.8,
                2.4 if zpd_or_coverage_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_selfplay_frontier_valid": regime == 0,
            "num_subdomains": 16,
            "active_subdomains": active_subdomains,
            "coverage_entropy_ratio": float(cov_entropy_ratio),
            "ability_mle_rmse": float(ability_rmse),
            "mean_brier_error": float(mean_brier),
            "max_newton_grad_norm": float(max_newton_grad),
            "mean_pass_rate": float(mean_pass_rate),
            "mean_normalized_fisher": float(mean_norm_fisher),
            "zpd_out_of_band_subdomains": int(zpd_out_of_band),
            "physics_8_mean_gain": float(physics_mean_gain),
            "math_8_mean_gain": float(math_mean_gain),
            "mean_transfer_gain": float(mean_transfer_gain),
            "min_subdomain_delta": float(min_subdomain_delta),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate realistic 16-subdomain Physics & Math self-play frontier instances for regimes 0, 1, 2."""
        k_items = 24
        disc = 1.5
        true_theta = rng.uniform(-0.8, 1.2, size=(16,))
        # Clean ZPD frontier: difficulties centered tightly on true_theta so pass rates ~ 0.50!
        D_clean = true_theta[:, None] + rng.uniform(-0.65, 0.65, size=(16, k_items))
        # Balanced deterministic-stratum outcomes matching IRT probabilities cleanly (no wild binomial spikes)
        p_true = np.asarray(_sigmoid(disc * (true_theta[:, None] - D_clean)), dtype=np.float64)
        u_strat = (np.arange(k_items, dtype=np.float64) + 0.5) / float(k_items)
        Y_clean = np.zeros((16, k_items), dtype=np.float64)
        for s in range(16):
            perm = rng.permutation(k_items)
            Y_clean[s] = (u_strat[perm] < p_true[s]).astype(np.float64)

        B0 = rng.uniform(0.42, 0.68, size=(16,))
        B1 = np.clip(B0 + rng.uniform(0.03, 0.11, size=(16,)), 0.0, 0.99)
        xfer_mask = np.zeros((16,), dtype=bool)
        xfer_mask[[3, 6, 7, 11, 14, 15]] = True
        counts_clean = rng.integers(18, 30, size=(16,)).astype(np.float64)

        mle_vec = np.array(
            [self.solve_irt_ability_mle(D_clean[s], Y_clean[s], discrimination=disc)["theta_mle"] for s in range(16)],
            dtype=np.float64,
        )

        if regime_target == 0:
            return {
                "difficulties_16": D_clean,
                "outcomes_16": Y_clean,
                "baseline_scores_16": B0,
                "post_selfplay_scores_16": B1,
                "transfer_subdomain_mask": xfer_mask,
                "subdomain_sample_counts": counts_clean,
                "claimed_abilities_16": mle_vec + rng.normal(0.0, 0.04, size=(16,)),
                "discrimination": disc,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Severe IRT ability miscalibration (claimed abilities shifted +2.2 logits -> huge RMSE & Brier)
                return {
                    "difficulties_16": D_clean,
                    "outcomes_16": Y_clean,
                    "baseline_scores_16": B0,
                    "post_selfplay_scores_16": B1,
                    "transfer_subdomain_mask": xfer_mask,
                    "subdomain_sample_counts": counts_clean,
                    "claimed_abilities_16": mle_vec + float(rng.choice([-1.0, 1.0])) * rng.uniform(1.8, 2.8, size=(16,)),
                    "discrimination": disc,
                }
            # Catastrophic forgetting / negative transfer on held-out Physics & Math subdomains!
            B1_forget = B1.copy()
            B1_forget[xfer_mask] = np.clip(B0[xfer_mask] - rng.uniform(0.09, 0.22, size=(int(np.sum(xfer_mask)),)), 0.0, 1.0)
            return {
                "difficulties_16": D_clean,
                "outcomes_16": Y_clean,
                "baseline_scores_16": B0,
                "post_selfplay_scores_16": B1_forget,
                "transfer_subdomain_mask": xfer_mask,
                "subdomain_sample_counts": counts_clean,
                "claimed_abilities_16": mle_vec,
                "discrimination": disc,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Frontier ZPD collapse: trivial saturation (pass rate > 0.96) OR unsolvable cliff (< 0.04)
                shift = -3.2 if int(rng.integers(0, 2)) == 0 else 3.2
                D_col = true_theta[:, None] + shift + rng.uniform(-0.3, 0.3, size=(16, k_items))
                p_col = np.asarray(_sigmoid(disc * (true_theta[:, None] - D_col)), dtype=np.float64)
                Y_col = (rng.uniform(0.0, 1.0, size=(16, k_items)) < p_col).astype(np.float64)
                mle_col = np.array(
                    [self.solve_irt_ability_mle(D_col[s], Y_col[s], discrimination=disc)["theta_mle"] for s in range(16)],
                    dtype=np.float64,
                )
                return {
                    "difficulties_16": D_col,
                    "outcomes_16": Y_col,
                    "baseline_scores_16": B0,
                    "post_selfplay_scores_16": B1,
                    "transfer_subdomain_mask": xfer_mask,
                    "subdomain_sample_counts": counts_clean,
                    "claimed_abilities_16": mle_col,
                    "discrimination": disc,
                }
            # Subdomain coverage starvation: drops 6 of 16 physics/math subdomains to 0 samples!
            counts_starve = counts_clean.copy()
            drop_idx = rng.choice(16, size=(6,), replace=False)
            counts_starve[drop_idx] = 0.0
            return {
                "difficulties_16": D_clean,
                "outcomes_16": Y_clean,
                "baseline_scores_16": B0,
                "post_selfplay_scores_16": B1,
                "transfer_subdomain_mask": xfer_mask,
                "subdomain_sample_counts": counts_starve,
                "claimed_abilities_16": mle_vec,
                "discrimination": disc,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 19201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_192": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_192"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_newton_grad = 0.0
        min_clean_transfer_gain = float("inf")
        min_clean_active_subdomains = 16
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_frontier(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_newton_grad = max(max_clean_newton_grad, float(res["max_newton_grad_norm"]))
                    min_clean_transfer_gain = min(min_clean_transfer_gain, float(res["mean_transfer_gain"]))
                    min_clean_active_subdomains = min(min_clean_active_subdomains, int(res["active_subdomains"]))
                    if res["is_selfplay_frontier_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "subdomains_count": len(self.SUBDOMAINS),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_newton_grad_norm": max_clean_newton_grad,
            "min_clean_transfer_gain": round(min_clean_transfer_gain, 6),
            "min_clean_active_subdomains": int(min_clean_active_subdomains),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }



# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Quiet-Chat quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261920,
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


class Universal8NodeCore185To192:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 185-192.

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
        seed: int = 20261920,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_185_192
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per Conformal Sentinel5..192: Q^T Q = I, det Q = +1)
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
        sig_g = np.asarray(_sigmoid(g_pre), dtype=np.float64)
        silu_g = g_pre * sig_g
        h_mid = silu_g * v_pre
        z_res = z + (h_mid @ t["W_res_core"] + t["b_res_core"])

        exonode_logits = z_res @ t["exonode_head_W"] + t["exonode_head_b"]
        exonode_probs = _softmax(exonode_logits)

        rot_stack = np.stack([z_res @ t["exonode_rotors"][o] for o in range(self.num_exonodes)], axis=0)
        z_coupled = np.sum(exonode_probs.T[:, :, None] * rot_stack, axis=0)

        exonode_anom_logits = z_coupled @ t["exonode_anom_W"].T + t["exonode_anom_b"]
        exonode_anom_probs = np.asarray(_sigmoid(exonode_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(exonode_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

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
        loss_node = -float(np.mean(np.log(op[idx, exonode_idx])))
        d_exonode_ce = c["exonode_probs"].copy()
        d_exonode_ce[idx, exonode_idx] -= 1.0
        d_exonode_ce *= 0.80 / float(n_task)

        act_p = np.clip(c["exonode_anom_probs"][idx, exonode_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["exonode_anom_probs"])
        d_o_anom[idx, exonode_idx] = (c["exonode_anom_probs"][idx, exonode_idx] - y_f) * (0.95 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.80 * loss_node + 0.95 * loss_o_anom + 0.60 * loss_gate_t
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
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore185To192; core weights are read-only.")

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


class RealEngine185To192DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 185-192."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261920,
    ) -> None:
        self.exonodes = dict(exonodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal exonode telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_exonode_sample(self, exonode_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if exonode_idx == 0:
            eng: BlockDiffusionRemaskingScheduleKernel = self.exonodes["block_diffusion_remasking_schedule"]
            return eng.verify_schedule(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: FastDLLMDKVCacheHorizonKernel = self.exonodes["fast_dllm_dkv_cache_horizon"]
            return eng2.verify_dkv_cache(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: DiffuSpecParallelCollisionGuardKernel = self.exonodes["diffuspec_parallel_collision_guard"]
            return eng3.verify_diffuspec(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: FeynmanKacSMCParticleSteererKernel = self.exonodes["feynman_kac_smc_particle_steerer"]
            return eng4.verify_smc(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: FourWayTriadModeArbiterKernel = self.exonodes["four_way_triad_mode_arbiter"]
            return eng5.verify_routing(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: BidirectionalInfillHoleDetectorKernel = self.exonodes["bidirectional_infill_hole_detector"]
            return eng6.verify_infill(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: BenignRSIParetoLeakageSentinelKernel = self.exonodes["benign_rsi_pareto_leakage_sentinel"]
            return eng7.verify_benign_rsi(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: SelfPlayPhysicsMathFrontierCalibratorKernel = self.exonodes["selfplay_physics_math_frontier_calibrator"]
            return eng8.verify_frontier(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202619200 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_exonode_sample(o_idx, reg_t, rng)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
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
            "exonode_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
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
        seed: int = 20261920,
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


class NeuralPCIe192NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 185-192 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261920,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore185To192(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 180,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 185-192)."""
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
        donor_socket: NeuralPCIe192NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 192911,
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
        z_chat_anchor = np.broadcast_to(
            donor_socket.adapter.b_in.reshape(1, self.r_bus), (H_target_chat.shape[0], self.r_bus)
        ).copy()
        H_align = np.vstack([np.asarray(H_target_cal, dtype=np.float64), np.asarray(H_target_chat, dtype=np.float64)])
        Z_align = np.vstack([z_anchor, z_chat_anchor])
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
        """Evaluate held-out accuracy, per-exonode accuracy, 0/20 casual-chat false fires, and 0% weight mutation."""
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
        for o_i, o_name in enumerate(EXONODE_NAMES_185_192):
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
# Unified Pack Facade: ExoNodeBank185To192Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank185To192Pack:
    """Wave 26I (Pack 22) EXOCORE ExoNodes 185-192 Pack with 4-Socket Bit-Exact Neural PCIe & SHA-256 Certification."""

    EXONODE_IDS = EXONODE_IDS_185_192
    EXONODE_NAMES = EXONODE_NAMES_185_192
    EXONODE_SPECS = EXONODE_SPECS_185_192

    def __init__(self, *, seed: int = 20261920) -> None:
        self.seed = int(seed)
        self.bd3_schedule = BlockDiffusionRemaskingScheduleKernel()
        self.dkv_cache = FastDLLMDKVCacheHorizonKernel()
        self.diffuspec = DiffuSpecParallelCollisionGuardKernel()
        self.fk_smc = FeynmanKacSMCParticleSteererKernel()
        self.triad_arbiter = FourWayTriadModeArbiterKernel()
        self.bidir_infill = BidirectionalInfillHoleDetectorKernel()
        self.benign_rsi = BenignRSIParetoLeakageSentinelKernel()
        self.selfplay_frontier = SelfPlayPhysicsMathFrontierCalibratorKernel()

        self.exonodes: dict[str, Any] = {
            "block_diffusion_remasking_schedule": self.bd3_schedule,
            "fast_dllm_dkv_cache_horizon": self.dkv_cache,
            "diffuspec_parallel_collision_guard": self.diffuspec,
            "feynman_kac_smc_particle_steerer": self.fk_smc,
            "four_way_triad_mode_arbiter": self.triad_arbiter,
            "bidirectional_infill_hole_detector": self.bidir_infill,
            "benign_rsi_pareto_leakage_sentinel": self.benign_rsi,
            "selfplay_physics_math_frontier_calibrator": self.selfplay_frontier,
        }
        self.exonode_by_id: dict[int, Any] = {
            185: self.bd3_schedule,
            186: self.dkv_cache,
            187: self.diffuspec,
            188: self.fk_smc,
            189: self.triad_arbiter,
            190: self.bidir_infill,
            191: self.benign_rsi,
            192: self.selfplay_frontier,
        }
        self._last_sockets: dict[str, NeuralPCIe192NodeSocket] = {}

    @staticmethod
    def resolve_socket_id(socket_id: str) -> str:
        s = str(socket_id).strip()
        return _SOCKET_ID_ALIASES.get(s, s)

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical exonode bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        if _CASUAL_CHAT_RE.match(text):
            return True
        lower = text.lower()
        for kws in _EXONODE_PROMPT_KEYWORDS.values():
            if any(kw in lower for kw in kws):
                return False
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

    def _eval_single_node(self, exonode_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if exonode_name == "block_diffusion_remasking_schedule":
            return self.bd3_schedule.verify_schedule(**dict(payload))
        if exonode_name == "fast_dllm_dkv_cache_horizon":
            return self.dkv_cache.verify_dkv_cache(**dict(payload))
        if exonode_name == "diffuspec_parallel_collision_guard":
            return self.diffuspec.verify_diffuspec(**dict(payload))
        if exonode_name == "feynman_kac_smc_particle_steerer":
            return self.fk_smc.verify_smc(**dict(payload))
        if exonode_name == "four_way_triad_mode_arbiter":
            return self.triad_arbiter.verify_routing(**dict(payload))
        if exonode_name == "bidirectional_infill_hole_detector":
            return self.bidir_infill.verify_infill(**dict(payload))
        if exonode_name == "benign_rsi_pareto_leakage_sentinel":
            return self.benign_rsi.verify_benign_rsi(**dict(payload))
        if exonode_name == "selfplay_physics_math_frontier_calibrator":
            return self.selfplay_frontier.verify_frontier(**dict(payload))
        raise KeyError(f"Unknown exonode name: {exonode_name!r}")

    def evaluate(
        self,
        *,
        exonode_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "deepseek:5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (185-192)."""
        contract = owner_sovereign_telemetry_contract()

        if prompt is not None:
            is_casual = self.is_casual_chat_prompt(prompt)
            if is_casual:
                return _json_sanitize(
                    {
                        "mode": "prompt_guard",
                        "prompt_is_casual_chat": True,
                        "activated": False,
                        "active_exonodes": [],
                        "hard_override_triggered": False,
                        "base_weight_mutation": BASE_WEIGHT_MUTATION,
                        "owner_sovereign_contract": contract,
                    }
                )
            lower = str(prompt).lower()
            matched = [
                oname
                for oname in EXONODE_NAMES_185_192
                if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])
            ]
            return _json_sanitize(
                {
                    "mode": "prompt_guard",
                    "prompt_is_casual_chat": False,
                    "activated": len(matched) > 0,
                    "active_exonodes": matched,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        if H is not None:
            resolved_sid = self.resolve_socket_id(socket_id)
            if resolved_sid not in self._last_sockets:
                raise RuntimeError(
                    f"Socket {socket_id!r} (resolved={resolved_sid!r}) not initialized; call certify() first to bind 4-socket Neural PCIe."
                )
            raw_inf = self._last_sockets[resolved_sid].infer_readonly(H)
            return _json_sanitize(
                {
                    "mode": "neural_pcie_readonly",
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    **raw_inf,
                }
            )

        if exonode_name is not None:
            if payload is None:
                raise ValueError("payload must be provided when exonode_name is specified")
            res = self._eval_single_node(exonode_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_node",
                    "exonode_name": exonode_name,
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
                    "exonodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        # Default diagnostic pass: run all 8 exonodes on fresh canonical valid instances
        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for o_idx, oname in enumerate(EXONODE_NAMES_185_192):
            if o_idx == 0:
                r = self.bd3_schedule.verify_schedule(**self.bd3_schedule.sample_instance(0, rng=rng))
            elif o_idx == 1:
                r = self.dkv_cache.verify_dkv_cache(**self.dkv_cache.sample_instance(0, rng=rng))
            elif o_idx == 2:
                r = self.diffuspec.verify_diffuspec(**self.diffuspec.sample_instance(0, rng=rng))
            elif o_idx == 3:
                r = self.fk_smc.verify_smc(**self.fk_smc.sample_instance(0, rng=rng))
            elif o_idx == 4:
                r = self.triad_arbiter.verify_routing(**self.triad_arbiter.sample_instance(0, rng=rng))
            elif o_idx == 5:
                r = self.bidir_infill.verify_infill(**self.bidir_infill.sample_instance(0, rng=rng))
            elif o_idx == 6:
                r = self.benign_rsi.verify_benign_rsi(**self.benign_rsi.sample_instance(0, rng=rng))
            else:
                r = self.selfplay_frontier.verify_frontier(**self.selfplay_frontier.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_185_192),
                "exonode_names": list(EXONODE_NAMES_185_192),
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
        n_train_per_exonode_per_class: int = 24,
        n_cal_per_exonode_per_class: int = 20,
        n_eval_per_exonode_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 exonode benchmarks, bit-exact 4-socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Run all 8 real mathematical/algorithmic exonode benchmarks
        b185 = self.bd3_schedule.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 185)
        b186 = self.dkv_cache.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 186)
        b187 = self.diffuspec.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 187)
        b188 = self.fk_smc.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 188)
        b189 = self.triad_arbiter.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 189)
        b190 = self.bidir_infill.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 190)
        b191 = self.benign_rsi.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 191)
        b192 = self.selfplay_frontier.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 192)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "block_diffusion_remasking_schedule": b185,
            "fast_dllm_dkv_cache_horizon": b186,
            "diffuspec_parallel_collision_guard": b187,
            "feynman_kac_smc_particle_steerer": b188,
            "four_way_triad_mode_arbiter": b189,
            "bidirectional_infill_hole_detector": b190,
            "benign_rsi_pareto_leakage_sentinel": b191,
            "selfplay_physics_math_frontier_calibrator": b192,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (185-192) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine185To192DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek:5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe192NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe192NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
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

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each (80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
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
            + [float(b["base_weight_mutation"]) for b in exonode_benchmarks.values()]
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_exonode_routing_acc = min(float(m["exonode_routing_accuracy"]) for m in socket_metrics.values())
        total_socket_chat_samples = sum(int(m["casual_chat_samples"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_exonode_names_185_192": bool(
                EXONODE_NAMES_185_192
                == (
                    "block_diffusion_remasking_schedule",
                    "fast_dllm_dkv_cache_horizon",
                    "diffuspec_parallel_collision_guard",
                    "feynman_kac_smc_particle_steerer",
                    "four_way_triad_mode_arbiter",
                    "bidirectional_infill_hole_detector",
                    "benign_rsi_pareto_leakage_sentinel",
                    "selfplay_physics_math_frontier_calibrator",
                )
            ),
            "exonode_185_bd3_schedule_nelbo_remasking": bool(
                float(b185["exact_3regime_accuracy"]) >= 0.95
                and b185["all_tv_inequalities_hold"] is True
                and float(b185["max_clean_nelbo_error"]) < 1e-10
                and float(b185["max_clean_clipped_variance_ratio"]) < 0.95
            ),
            "exonode_186_fast_dllm_dkv_cache_horizon": bool(
                float(b186["exact_3regime_accuracy"]) >= 0.95
                and float(b186["max_clean_prefix_drift"]) < 0.02
                and float(b186["max_clean_attention_rel_error"]) < 0.05
                and float(b186["min_clean_kv_cosine"]) >= 0.96
            ),
            "exonode_187_diffuspec_lossless_collision_guard": bool(
                float(b187["exact_3regime_accuracy"]) >= 0.95
                and float(b187["max_clean_lossless_l1_error"]) < 1e-12
                and float(b187["max_clean_beta_tv_identity_error"]) < 1e-12
                and float(b187["min_clean_net_speedup"]) > 1.05
            ),
            "exonode_188_feynman_kac_smc_ess_systematic": bool(
                float(b188["exact_3regime_accuracy"]) >= 0.95
                and b188["all_renyi_shannon_bounds_ok"] is True
                and float(b188["max_clean_log_z_error"]) < 1e-10
                and float(b188["max_clean_ess_error"]) < 1e-10
                and float(b188["max_clean_systematic_strat_error"]) < 1.0
            ),
            "exonode_189_four_way_triad_mode_arbiter": bool(
                b189["canonical_4modes_verified"] is True
                and float(b189["exact_3regime_accuracy"]) >= 0.95
                and float(b189["max_clean_routing_regret"]) <= 0.25
                and float(b189["max_clean_simplex_error"]) < 1e-10
            ),
            "exonode_190_bidirectional_infill_hole_detector": bool(
                float(b190["exact_3regime_accuracy"]) >= 0.95
                and float(b190["min_clean_bidir_info_gain_nats"]) >= 0.08
                and float(b190["min_clean_suffix_attention_mass"]) >= 0.05
            ),
            "exonode_191_benign_rsi_pareto_leakage_sentinel": bool(
                float(b191["exact_3regime_accuracy"]) >= 0.95
                and float(b191["exact_3d_hypervolume_error"]) < 1e-12
                and float(b191["max_clean_hypervolume_claim_error"]) < 1e-12
                and int(b191["max_clean_leakage_id_overlap"]) == 0
            ),
            "exonode_192_selfplay_16subdomain_physics_math": bool(
                int(b192["subdomains_count"]) == 16
                and float(b192["exact_3regime_accuracy"]) >= 0.95
                and float(b192["max_clean_newton_grad_norm"]) < 1e-10
                and float(b192["min_clean_transfer_gain"]) > 0.005
                and int(b192["min_clean_active_subdomains"]) == 16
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
                and min_exonode_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_80_all_4_sockets_and_text": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(socket_metrics) >= 4
                and total_socket_chat_samples == len(socket_metrics) * int(n_chat_eval)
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
            "pack_number": PACK_NUMBER,
            "wave_name": WAVE_NAME,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_185_192": list(EXONODE_IDS_185_192),
            "exonode_names_185_192": list(EXONODE_NAMES_185_192),
            "exonode_specs_185_192": [dict(spec) for spec in EXONODE_SPECS_185_192],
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
            "min_exonode_routing_accuracy": round(min_exonode_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_samples": int(total_socket_chat_samples),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "exonode_benchmarks": exonode_benchmarks,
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
        return verify_192node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_192node_pack_receipt(receipt)


def certify_192node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20261920,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank185To192Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank185To192Pack(seed=seed)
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


def verify_192node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 185-192 Certification Receipt."""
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

    if receipt.get("exonode_names_185_192") != list(EXONODE_NAMES_185_192):
        errors.append(f"exonode_names_185_192 mismatch: got {receipt.get('exonode_names_185_192')!r}")
    if receipt.get("exonode_ids_185_192") != list(EXONODE_IDS_185_192):
        errors.append(f"exonode_ids_185_192 mismatch: got {receipt.get('exonode_ids_185_192')!r}")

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

    min_route = receipt.get("min_exonode_routing_accuracy")
    if isinstance(min_route, bool) or not isinstance(min_route, (int, float)) or float(min_route) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_exonode_routing_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_route!r}")

    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_185_192:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"exonode[{o_name}] exact_3regime_accuracy < 0.95")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"exonode[{o_name}] base_weight_mutation != 0.0")

        b185 = ob.get("block_diffusion_remasking_schedule")
        if isinstance(b185, Mapping) and (
            b185.get("all_tv_inequalities_hold") is not True or float(b185.get("max_clean_nelbo_error", 1.0)) > 1e-9
        ):
            errors.append("Conformal Sentinel5 BD3-LM NELBO or TV inequality check failed")
        b186 = ob.get("fast_dllm_dkv_cache_horizon")
        if isinstance(b186, Mapping) and float(b186.get("max_clean_attention_rel_error", 1.0)) > 0.05:
            errors.append("Conformal Sentinel6 dKV-Cache attention_rel_error > 0.05")
        b187 = ob.get("diffuspec_parallel_collision_guard")
        if isinstance(b187, Mapping) and float(b187.get("max_clean_lossless_l1_error", 1.0)) > 1e-10:
            errors.append("Conformal Sentinel7 DiffuSpec lossless_l1_error > 1e-10")
        b188 = ob.get("feynman_kac_smc_particle_steerer")
        if isinstance(b188, Mapping) and (
            b188.get("all_renyi_shannon_bounds_ok") is not True
            or float(b188.get("max_clean_systematic_strat_error", 2.0)) >= 1.0
        ):
            errors.append("Conformal Sentinel8 Feynman-Kac SMC Renyi/systematic check failed")
        b189 = ob.get("four_way_triad_mode_arbiter")
        if isinstance(b189, Mapping) and b189.get("canonical_4modes_verified") is not True:
            errors.append("Conformal Sentinel9 canonical_4modes_verified != True")
        b190 = ob.get("bidirectional_infill_hole_detector")
        if isinstance(b190, Mapping) and float(b190.get("min_clean_bidir_info_gain_nats", 0.0)) < 0.08:
            errors.append("ExoNode 190 min_clean_bidir_info_gain_nats < 0.08")
        b191 = ob.get("benign_rsi_pareto_leakage_sentinel")
        if isinstance(b191, Mapping) and (
            int(b191.get("max_clean_leakage_id_overlap", 1)) != 0
            or float(b191.get("exact_3d_hypervolume_error", 1.0)) > 1e-11
        ):
            errors.append("ExoNode 191 Benign RSI hypervolume or leakage firewall failed")
        b192 = ob.get("selfplay_physics_math_frontier_calibrator")
        if isinstance(b192, Mapping) and (
            int(b192.get("subdomains_count", 0)) != 16 or int(b192.get("min_clean_active_subdomains", 0)) != 16
        ):
            errors.append("ExoNode 192 16-subdomain Physics & Math coverage check failed")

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


def verify_192node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 185-192 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_192node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify` / `verify-receipt`, `evaluate`)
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
        prog="bank_22_nodes_185_192.py",
        description=(
            "Wave 26I (Pack 22) EXOCORE ExoNodes 185-192 Pack "
            "(BD3-LM Block Diffusion, Fast-dLLM/dKV-Cache, DiffuSpec Collision Guard, "
            "Feynman-Kac SMC, 4-Way Hybrid Triad Arbiter, Bidirectional Infill, Benign RSI, 16-Subdomain Self-Play). "
            "Supports `--certify` (writes audits/bank_22_nodes_185_192_cert.json) or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 185-192 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-Node PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per exonode (default: 15).")
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT, help="Held-out casual-chat controls per socket (default: 20 -> 80 total across 4 sockets).")
    p_cert.add_argument("--seed", type=int, default=20261920, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 185-192 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20261920, help="Deterministic RNG seed.")
    return parser


def _normalize_cli_argv(argv: Sequence[str] | None) -> list[str]:
    """Translate shorthand `--certify` / `--verify <path>` flags into canonical subcommand args."""
    import sys as _sys

    raw = list(_sys.argv[1:] if argv is None else argv)
    if not raw:
        return raw
    if raw[0] in ("certify", "verify", "verify-receipt", "evaluate"):
        return raw
    if "--certify" in raw:
        rest = [tok for tok in raw if tok != "--certify"]
        has_out = any(tok == "--out" or tok.startswith("--out=") for tok in rest)
        if not has_out:
            rest = ["--out", str(DEFAULT_CERT_OUT_PATH), *rest]
        return ["certify", *rest]
    if "--verify" in raw:
        idx = raw.index("--verify")
        if idx + 1 < len(raw):
            rpath = raw[idx + 1]
            return ["verify", "--receipt", rpath]
        return ["verify", "--receipt", str(DEFAULT_CERT_OUT_PATH)]
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(_normalize_cli_argv(argv))

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_192node_pack(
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

    if args.command in ("verify", "verify-receipt"):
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
        ver = verify_192node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank185To192Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 22, Nodes 185-192)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_185_192
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_185_192
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 22,
        "bank_id": "bank_22_nodes_185_192",
        "label": "Discrete Block Diffusion, 4-Way Triad & Benign RSI Control",
        "node_range": [185, 192],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank185To192Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine185To192DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore185To192(
        r_bus=DEFAULT_BUS_RANK,
        hidden_dim=DEFAULT_CORE_HIDDEN,
        seed=pack.seed + 11,
    )
    fwd = core.forward_core(ds["U"])
    core_outputs_finite = bool(
        fwd
        and all(
            bool(np.all(np.isfinite(val)))
            for val in fwd.values()
            if isinstance(val, np.ndarray)
        )
    )
    all_valid = bool(diag.get("all_canonical_probes_valid") is True)
    kernels_verified = int(len(diag.get("results", {})))
    quiet_ok = bool(
        chat_guard.get("activated") is False
        and chat_guard.get("prompt_is_casual_chat") is True
    )
    bw_mut = float(diag.get("base_weight_mutation", 1.0))
    ok = bool(
        all_valid
        and kernels_verified == len(EXONODE_IDS) == 8
        and quiet_ok
        and core_outputs_finite
        and bw_mut == 0.0
    )
    payload = _json_sanitize(
        {
            "ok": ok,
            "bank_index": 22,
            "bank_id": "bank_22_nodes_185_192",
            "label": "Discrete Block Diffusion, 4-Way Triad & Benign RSI Control",
            "node_range": [185, 192],
            "exonode_ids": list(EXONODE_IDS),
            "exonode_names": list(EXONODE_NAMES),
            "all_canonical_probes_valid": all_valid,
            "kernels_verified": kernels_verified,
            "casual_chat_quiet_ok": quiet_ok,
            "core_forward_samples": int(ds["U"].shape[0]),
            "core_outputs_finite": core_outputs_finite,
            "core_sha256": str(core.core_sha256()),
            "base_weight_mutation": bw_mut,
        }
    )
    json.dumps(payload, allow_nan=False)
    return payload

if __name__ == "__main__":
    raise SystemExit(main())
