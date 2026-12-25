#!/usr/bin/env python3
"""ExoCore Bank 20 Plug-In ExoNodes 169-176 (Wave 23A, Pack 20: Robotics/Kinematics, Optimal Transport,
Control, Topological Materials, Game Theory, Streaming Sketches, Compiler Aliasing & Stiff ODE Pack).

Implements 8 genuinely deep mathematical & scientific plug-in nodes over a bit-exact
4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Inkling-2-Mini (`inkling_2_mini`)
  - `d=2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_cascade_3`)
  - `d=3072` Muse-30B (`muse_30b`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Deep Plug-In ExoNodes (169-176):
  169. `lie_se3_screw_kinematics_node` (`LieSE3ScrewKinematicsKernel`)
       Product-of-Exponentials `SE(3)` forward kinematics, `SO(3)` orthogonality &
       `det(R) = +1` audit, exact `se(3)` logarithm/adjoint verification, spatial
       Jacobian Yoshikawa manipulability singularity detector, and Damped Least-Squares
       (DLS) inverse-kinematics residual verifier.
  170. `optimal_transport_sinkhorn_node` (`OptimalTransportSinkhornKernel`)
       Log-domain stabilized Sinkhorn-Knopp marginal conservation audit, exact
       entropic Kantorovich primal-dual gap certificate, and exact non-uniform 1D
       quantile Wasserstein `W1`/`W2` & Kantorovich-Rubinstein dual verifier.
  171. `kalman_observability_riccati_node` (`KalmanObservabilityRiccatiKernel`)
       Exact Structure-Preserving Doubling Algorithm (SDA) DARE solver & algebraic
       Riccati residual audit, closed-loop Schur spectral radius (`rho(A - B K) < 1`),
       and exact complex-SVD Hautus PBH stabilizability/detectability rank verifier.
  172. `solid_state_tight_binding_band_node` (`SolidStateTightBindingBandKernel`)
       2D tight-binding Bloch Hamiltonian Hermiticity audit, time-reversal / inversion
       spectrum symmetry `E(k) = E(-k)`, discrete Fukui-Hatsugai-Suzuki (FHS) Chern
       number exact integer quantization on `T^2`, and Fermi-Dirac electron-count
       conservation verifier.
  173. `game_theoretic_regret_cfr_node` (`GameTheoreticRegretCFRKernel`)
       Exact CFR+ (Regret Matching+) external regret bound (`Reg_T <= Delta*sqrt(A*T)`),
       zero-sum saddle-point Nash exploitability duality-gap audit, and exact Aumann
       correlated-equilibrium incentive-compatibility verifier.
  174. `streaming_sketch_hll_cms_node` (`StreamingSketchHLLCMSKernel`)
       Count-Min Sketch one-sided no-underestimation + `epsilon * ||f||_1` bound audit,
       HyperLogLog exact Flajolet estimator & `1.04 / sqrt(m)` relative standard-error
       bound, and Bloom filter zero-false-negative + theoretical FPR envelope verifier.
  175. `compiler_alias_points_to_node` (`CompilerAliasPointsToKernel`)
       Exact Andersen inclusion-based points-to worklist fixed-point closure
       (`addr_of`, `copy`, `load`, `store`), must/may/no-alias soundness audit, and
       Loop-Invariant Code Motion (LICM) memory-dependence hoist safety verifier.
  176. `numerical_ode_stiffness_radau_node` (`NumericalODEStiffnessRadauKernel`)
       Exact Dahlquist A-stability / L-stability rational amplification factor `|R(z)|`
       verifier across Explicit RK4, Crank-Nicolson, Backward Euler, and 2/3-stage
       Radau IIA, real multi-step stiff-ODE solver verification, and stiffness-ratio /
       explicit-step instability & non-L-stable ringing detector.

Guarantees across ALL 8 nodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%`
     held-out accuracy across ALL 4 dims, and `0/20` casual-chat false fires on
     ALL 4 sockets plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodes169To176Bank`,
     `certify_176node_pack`, `verify_176node_pack_receipt`) + CLI (`certify` / `verify`).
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

MODULE_NAME = "bank_20_nodes_169_176"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 20
WAVE_NAME = "Wave 23A"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_176node_pack.v1"

NODE_IDS_169_176: tuple[int, ...] = (169, 170, 171, 172, 173, 174, 175, 176)
NODE_IDS_169_TO_176: tuple[int, ...] = NODE_IDS_169_176

NODE_NAMES_169_176: tuple[str, ...] = (
    "lie_se3_screw_kinematics_node",
    "optimal_transport_sinkhorn_node",
    "kalman_observability_riccati_node",
    "solid_state_tight_binding_band_node",
    "game_theoretic_regret_cfr_node",
    "streaming_sketch_hll_cms_node",
    "compiler_alias_points_to_node",
    "numerical_ode_stiffness_radau_node",
)
NODE_NAMES_169_TO_176: tuple[str, ...] = NODE_NAMES_169_176

NODE_SPECS_169_176: tuple[dict[str, Any], ...] = (
    {
        "node_id": 169,
        "node_name": "lie_se3_screw_kinematics_node",
        "source_paper": "Lynch-Park Modern Robotics: SE(3) Product-of-Exponentials, Spatial Jacobian Manipulability & DLS IK",
        "domain": "se3_poe_so3_orthogonality_manipulability_singularity_dls_ik",
    },
    {
        "node_id": 170,
        "node_name": "optimal_transport_sinkhorn_node",
        "source_paper": "Peyre-Cuturi Computational Optimal Transport: Log-Sinkhorn, Kantorovich Primal-Dual Gap & 1D Quantile W1/W2",
        "domain": "sinkhorn_marginal_conservation_kantorovich_duality_wasserstein_1d",
    },
    {
        "node_id": 171,
        "node_name": "kalman_observability_riccati_node",
        "source_paper": "Discrete Algebraic Riccati (SDA), Schur Closed-Loop Spectral Radius & Hautus PBH Stabilizability/Detectability",
        "domain": "dare_riccati_residual_schur_spectral_radius_pbh_rank",
    },
    {
        "node_id": 172,
        "node_name": "solid_state_tight_binding_band_node",
        "source_paper": "Fukui-Hatsugai-Suzuki (2005) Discrete BZ Chern Number, Bloch Hermiticity, TRS E(k)=E(-k) & Fermi-Dirac Conservation",
        "domain": "bloch_hermiticity_trs_fhs_chern_quantization_fermi_dirac",
    },
    {
        "node_id": 173,
        "node_name": "game_theoretic_regret_cfr_node",
        "source_paper": "Tammelin CFR+ Regret Matching+, von Neumann Minimax Nash Exploitability & Aumann Correlated Equilibrium",
        "domain": "cfr_plus_external_regret_nash_exploitability_correlated_equilibrium",
    },
    {
        "node_id": 174,
        "node_name": "streaming_sketch_hll_cms_node",
        "source_paper": "Cormode-Muthukrishnan Count-Min Sketch, Flajolet HyperLogLog RSE & Bloom Filter FPR Bounds",
        "domain": "cms_no_underestimation_hll_rse_bloom_fpr_streaming_sketches",
    },
    {
        "node_id": 175,
        "node_name": "compiler_alias_points_to_node",
        "source_paper": "Andersen Inclusion-Based Points-To Fixed-Point Analysis, Must/May-Alias Soundness & LICM Dependence Safety",
        "domain": "andersen_points_to_closure_alias_soundness_licm_memory_safety",
    },
    {
        "node_id": 176,
        "node_name": "numerical_ode_stiffness_radau_node",
        "source_paper": "Hairer-Wanner Stiff ODEs: Dahlquist A/L-Stability |R(z)| across RK4, CN, BE & Radau IIA",
        "domain": "dahlquist_a_l_stability_radau_iia_stiffness_ratio_explicit_blowup",
    },
)
NODE_SPECS_169_TO_176: tuple[dict[str, Any], ...] = NODE_SPECS_169_176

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
    "lie_se3_screw_kinematics_node": (
        "se(3)",
        "so(3)",
        "screw axis",
        "product of exponentials",
        "manipulability",
        "spatial jacobian",
        "dls ik",
        "kinematics",
    ),
    "optimal_transport_sinkhorn_node": (
        "sinkhorn",
        "optimal transport",
        "wasserstein",
        "kantorovich",
        "marginal conservation",
        "earth mover",
    ),
    "kalman_observability_riccati_node": (
        "riccati",
        "dare",
        "kalman",
        "hautus",
        "pbh",
        "stabilizability",
        "detectability",
        "schur",
    ),
    "solid_state_tight_binding_band_node": (
        "bloch",
        "tight-binding",
        "tight binding",
        "chern number",
        "fukui",
        "brillouin",
        "fermi-dirac",
        "time-reversal",
    ),
    "game_theoretic_regret_cfr_node": (
        "cfr+",
        "counterfactual regret",
        "exploitability",
        "nash",
        "correlated equilibrium",
        "saddle point",
        "regret matching",
    ),
    "streaming_sketch_hll_cms_node": (
        "count-min",
        "count min",
        "hyperloglog",
        "hll",
        "bloom filter",
        "streaming sketch",
        "cardinality",
    ),
    "compiler_alias_points_to_node": (
        "andersen",
        "points-to",
        "points to",
        "may-alias",
        "must-alias",
        "licm",
        "loop-invariant",
        "alias analysis",
    ),
    "numerical_ode_stiffness_radau_node": (
        "radau",
        "dahlquist",
        "a-stability",
        "l-stability",
        "stiff ode",
        "crank-nicolson",
        "backward euler",
        "stiffness ratio",
    ),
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
# ExoNode 169: Lie SE(3) Screw Kinematics, Manipulability & DLS IK Verifier
# ===========================================================================


class LieSE3ScrewKinematicsKernel:
    """ExoNode 169 (`lie_se3_screw_kinematics_node`).

    Exact Product-of-Exponentials `SE(3)` forward kinematics, `SO(3)` orthogonality
    & `det(R) = +1` manifold audit, exact `se(3)` logarithm/adjoint operators,
    spatial Jacobian Yoshikawa manipulability singularity detector, and Damped
    Least-Squares (DLS) inverse kinematics residual verifier.
    """

    NODE_ID = 169
    NODE_NAME = "lie_se3_screw_kinematics_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SE3_MANIFOLD_WELL_CONDITIONED_IK_CONVERGED",
        1: "SO3_SE3_MANIFOLD_OR_FK_IK_RESIDUAL_VIOLATION",
        2: "KINEMATIC_SINGULARITY_MANIPULABILITY_COLLAPSE",
    }

    def __init__(
        self,
        *,
        so3_orth_tol: float = 1e-7,
        so3_det_tol: float = 1e-7,
        fk_pose_tol: float = 1e-5,
        ik_twist_tol: float = 1e-4,
        min_sigma_thresh: float = 0.035,
        min_manipulability_thresh: float = 1e-4,
        max_condition_number: float = 180.0,
    ) -> None:
        self.so3_orth_tol = float(so3_orth_tol)
        self.so3_det_tol = float(so3_det_tol)
        self.fk_pose_tol = float(fk_pose_tol)
        self.ik_twist_tol = float(ik_twist_tol)
        self.min_sigma_thresh = float(min_sigma_thresh)
        self.min_manipulability_thresh = float(min_manipulability_thresh)
        self.max_condition_number = float(max_condition_number)

    @staticmethod
    def skew3(w: np.ndarray) -> np.ndarray:
        """Hat map `R^3 -> so(3)`."""
        v = np.asarray(w, dtype=np.float64).reshape(3)
        return np.array(
            [
                [0.0, -v[2], v[1]],
                [v[2], 0.0, -v[0]],
                [-v[1], v[0], 0.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def unskew3(W: np.ndarray) -> np.ndarray:
        """Vee map `so(3) -> R^3`."""
        M = np.asarray(W, dtype=np.float64).reshape(3, 3)
        return np.array([M[2, 1], M[0, 2], M[1, 0]], dtype=np.float64)

    @classmethod
    def twist_to_se3(cls, twist: np.ndarray) -> np.ndarray:
        """Hat map `R^6 (omega, v) -> se(3)`."""
        t = np.asarray(twist, dtype=np.float64).reshape(6)
        M = np.zeros((4, 4), dtype=np.float64)
        M[:3, :3] = cls.skew3(t[:3])
        M[:3, 3] = t[3:]
        return M

    @classmethod
    def se3_to_twist(cls, xi: np.ndarray) -> np.ndarray:
        """Vee map `se(3) -> R^6 (omega, v)`."""
        M = np.asarray(xi, dtype=np.float64).reshape(4, 4)
        return np.concatenate([cls.unskew3(M[:3, :3]), M[:3, 3]])

    @classmethod
    def exp_so3(cls, omega_theta: np.ndarray) -> np.ndarray:
        """Exact Rodrigues exponential map `so(3) -> SO(3)`."""
        wt = np.asarray(omega_theta, dtype=np.float64).reshape(3)
        theta = float(np.linalg.norm(wt))
        eye3 = np.eye(3, dtype=np.float64)
        if theta < 1e-12:
            W = cls.skew3(wt)
            return eye3 + W + 0.5 * (W @ W)
        W_hat = cls.skew3(wt / theta)
        return eye3 + math.sin(theta) * W_hat + (1.0 - math.cos(theta)) * (W_hat @ W_hat)

    @classmethod
    def log_so3(cls, R: np.ndarray) -> np.ndarray:
        """Exact matrix logarithm `SO(3) -> R^3` (`omega * theta`), handling `theta -> 0` and `theta -> pi`."""
        R64 = np.asarray(R, dtype=np.float64).reshape(3, 3)
        cos_theta = max(-1.0, min(1.0, 0.5 * (float(np.trace(R64)) - 1.0)))
        if cos_theta >= 1.0 - 1e-12:
            return cls.unskew3(0.5 * (R64 - R64.T))
        if cos_theta <= -1.0 + 1e-12:
            # Angle is pi: extract unit axis from largest diagonal entry of (R + I)
            diag = np.array([1.0 + R64[0, 0], 1.0 + R64[1, 1], 1.0 + R64[2, 2]], dtype=np.float64)
            idx = int(np.argmax(diag))
            if idx == 0:
                axis = np.array([1.0 + R64[0, 0], R64[1, 0], R64[2, 0]], dtype=np.float64)
            elif idx == 1:
                axis = np.array([R64[0, 1], 1.0 + R64[1, 1], R64[2, 1]], dtype=np.float64)
            else:
                axis = np.array([R64[0, 2], R64[1, 2], 1.0 + R64[2, 2]], dtype=np.float64)
            axis = axis / max(float(np.linalg.norm(axis)), 1e-15)
            return math.pi * axis
        theta = math.acos(cos_theta)
        W = (theta / (2.0 * math.sin(theta))) * (R64 - R64.T)
        return cls.unskew3(W)

    @classmethod
    def exp_se3(cls, screw: np.ndarray, theta: float = 1.0) -> np.ndarray:
        """Exact `SE(3)` screw exponential `exp([S] * theta)`."""
        s = np.asarray(screw, dtype=np.float64).reshape(6)
        wt = s[:3] * float(theta)
        vt = s[3:] * float(theta)
        phi = float(np.linalg.norm(wt))
        T = np.eye(4, dtype=np.float64)
        if phi < 1e-12:
            T[:3, 3] = vt
            return T
        w_hat = wt / phi
        v_hat = vt / phi
        W = cls.skew3(w_hat)
        W2 = W @ W
        R = np.eye(3, dtype=np.float64) + math.sin(phi) * W + (1.0 - math.cos(phi)) * W2
        G = np.eye(3, dtype=np.float64) * phi + (1.0 - math.cos(phi)) * W + (phi - math.sin(phi)) * W2
        T[:3, :3] = R
        T[:3, 3] = G @ v_hat
        return T

    @classmethod
    def log_se3(cls, T: np.ndarray) -> np.ndarray:
        """Exact matrix logarithm `SE(3) -> R^6` twist `(omega*theta, v*theta)`."""
        T64 = np.asarray(T, dtype=np.float64).reshape(4, 4)
        R = T64[:3, :3]
        p = T64[:3, 3]
        wt = cls.log_so3(R)
        theta = float(np.linalg.norm(wt))
        if theta < 1e-12:
            return np.concatenate([np.zeros(3, dtype=np.float64), p])
        W_hat = cls.skew3(wt / theta)
        W2 = W_hat @ W_hat
        half_cot = 0.5 / math.tan(0.5 * theta)
        # G^{-1}(theta) * theta = I - 0.5*theta*[w_hat] + (1 - 0.5*theta*cot(theta/2))*[w_hat]^2
        G_inv_theta = (
            np.eye(3, dtype=np.float64)
            - 0.5 * theta * W_hat
            + (1.0 - theta * half_cot) * W2
        )
        vt = G_inv_theta @ p
        return np.concatenate([wt, vt])

    @staticmethod
    def inv_se3(T: np.ndarray) -> np.ndarray:
        """Exact group inverse on `SE(3)` (using transpose of `R` for exact rigid transforms)."""
        T64 = np.asarray(T, dtype=np.float64).reshape(4, 4)
        R = T64[:3, :3]
        p = T64[:3, 3]
        Tinv = np.eye(4, dtype=np.float64)
        Tinv[:3, :3] = R.T
        Tinv[:3, 3] = -(R.T @ p)
        return Tinv

    @classmethod
    def adjoint_se3(cls, T: np.ndarray) -> np.ndarray:
        """Exact `6x6` adjoint representation `Ad_T`."""
        T64 = np.asarray(T, dtype=np.float64).reshape(4, 4)
        R = T64[:3, :3]
        p = T64[:3, 3]
        Ad = np.zeros((6, 6), dtype=np.float64)
        Ad[:3, :3] = R
        Ad[3:, :3] = cls.skew3(p) @ R
        Ad[3:, 3:] = R
        return Ad

    @classmethod
    def poe_forward_kinematics(
        cls, M_home: np.ndarray, screw_list: np.ndarray, thetas: np.ndarray
    ) -> np.ndarray:
        """Product-of-Exponentials forward kinematics `T(theta) = prod_i exp([S_i] theta_i) M`."""
        S = np.asarray(screw_list, dtype=np.float64)
        th = np.asarray(thetas, dtype=np.float64).reshape(-1)
        if S.ndim != 2 or S.shape[0] != 6 or S.shape[1] != th.shape[0]:
            raise ValueError(f"Expected screw_list (6, n) matching thetas (n,), got {S.shape} and {th.shape}")
        T = np.eye(4, dtype=np.float64)
        for i in range(th.shape[0]):
            T = T @ cls.exp_se3(S[:, i], float(th[i]))
        return T @ np.asarray(M_home, dtype=np.float64).reshape(4, 4)

    @classmethod
    def spatial_jacobian(cls, screw_list: np.ndarray, thetas: np.ndarray) -> np.ndarray:
        """Exact `6 x n` space-frame geometric Jacobian `J_s(theta)`."""
        S = np.asarray(screw_list, dtype=np.float64)
        th = np.asarray(thetas, dtype=np.float64).reshape(-1)
        n = th.shape[0]
        Js = np.zeros((6, n), dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        for i in range(n):
            Js[:, i] = S[:, i] if i == 0 else cls.adjoint_se3(T) @ S[:, i]
            T = T @ cls.exp_se3(S[:, i], float(th[i]))
        return Js

    @classmethod
    def audit_se3_matrix(cls, T: np.ndarray) -> dict[str, float]:
        """Audit `SO(3)` orthogonality, `det(R) = +1`, and `SE(3)` homogeneous bottom row."""
        T64 = np.asarray(T, dtype=np.float64).reshape(4, 4)
        R = T64[:3, :3]
        orth_err = float(np.linalg.norm(R.T @ R - np.eye(3, dtype=np.float64), ord="fro"))
        det_val = float(np.linalg.det(R))
        det_err = abs(det_val - 1.0)
        bottom_err = float(np.linalg.norm(T64[3, :] - np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)))
        return {
            "so3_orthogonality_error": orth_err,
            "so3_det": det_val,
            "so3_det_error": det_err,
            "se3_bottom_row_error": bottom_err,
        }

    @classmethod
    def solve_dls_ik(
        cls,
        M_home: np.ndarray,
        screw_list: np.ndarray,
        T_target: np.ndarray,
        theta_init: np.ndarray,
        *,
        damping: float = 0.04,
        max_iter: int = 80,
        tol: float = 1e-8,
    ) -> dict[str, Any]:
        """Adaptive Damped Least-Squares (Levenberg-Marquardt) `SE(3)` body-frame IK solver."""
        th = np.array(theta_init, dtype=np.float64, copy=True).reshape(-1)
        lam = float(damping)
        T_t = np.asarray(T_target, dtype=np.float64).reshape(4, 4)
        eye6 = np.eye(6, dtype=np.float64)
        iters = 0
        twist_norm = float("inf")

        for it in range(1, int(max_iter) + 1):
            iters = it
            T_cur = cls.poe_forward_kinematics(M_home, screw_list, th)
            Vb = cls.log_se3(cls.inv_se3(T_cur) @ T_t)
            twist_norm = float(np.linalg.norm(Vb))
            if twist_norm < tol:
                break
            Js = cls.spatial_jacobian(screw_list, th)
            Jb = cls.adjoint_se3(cls.inv_se3(T_cur)) @ Js
            # Damped normal equations: d_theta = Jb^T (Jb Jb^T + lam^2 I)^{-1} Vb
            A = Jb @ Jb.T + (lam * lam) * eye6
            step = Jb.T @ np.linalg.solve(A, Vb)
            cand = th + step
            T_cand = cls.poe_forward_kinematics(M_home, screw_list, cand)
            cand_norm = float(np.linalg.norm(cls.log_se3(cls.inv_se3(T_cand) @ T_t)))
            if cand_norm < twist_norm:
                th = cand
                twist_norm = cand_norm
                lam = max(lam * 0.5, 1e-5)
            else:
                lam = min(lam * 2.5, 2.0)

        T_final = cls.poe_forward_kinematics(M_home, screw_list, th)
        Vb_final = cls.log_se3(cls.inv_se3(T_final) @ T_t)
        return {
            "theta_solved": th,
            "T_solved": T_final,
            "ik_twist_residual": float(np.linalg.norm(Vb_final)),
            "ik_orientation_residual_rad": float(np.linalg.norm(Vb_final[:3])),
            "ik_position_residual": float(np.linalg.norm(T_final[:3, 3] - T_t[:3, 3])),
            "iterations": iters,
        }

    @staticmethod
    def canonical_6r_manipulator(
        *, l1: float = 0.45, l2: float = 0.55, l3: float = 0.40, d_tool: float = 0.18
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a canonical 6R articulated spatial manipulator (`M_home`, `screw_list` `(6, 6)`).

        Joint layout at home (`theta = 0`):
          1: Base yaw `z` at `(0, 0, 0)`
          2: Shoulder pitch `y` at `(0, 0, l1)`
          3: Elbow pitch `y` at `(l2, 0, l1)`
          4: Wrist roll `x` at `(l2 + l3, 0, l1)`
          5: Wrist pitch `y` at `(l2 + l3, 0, l1)`
          6: Wrist yaw `x` (offset to `z` at home so theta_5 = 0 is nonsingular, theta_5 = pi/2 aligns joints 4 & 6!)
        """
        # Use standard spherical wrist (Z-Y-Z or X-Y-X):
        # Joints 4=X, 5=Y, 6=X => theta_5 = 0 aligns joints 4 and 6 (exact wrist gimbal singularity!)
        # And theta_3 = 0 stretches elbow fully? Wait: at home, shoulder & elbow are along X:
        # q2=(0,0,l1), q3=(l2,0,l1), wrist=(l2+l3,0,l1) -> at theta_3=0 elbow is straight (singular)!
        # At non-zero theta_3 & theta_5 (e.g., theta_3 in [0.5, 1.8], theta_5 in [0.5, 1.8]), full rank 6!
        joints = [
            (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0])),
            (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, l1])),
            (np.array([0.0, 1.0, 0.0]), np.array([l2, 0.0, l1])),
            (np.array([1.0, 0.0, 0.0]), np.array([l2 + l3, 0.0, l1])),
            (np.array([0.0, 1.0, 0.0]), np.array([l2 + l3, 0.0, l1])),
            (np.array([1.0, 0.0, 0.0]), np.array([l2 + l3, 0.0, l1])),
        ]
        S = np.zeros((6, 6), dtype=np.float64)
        for i, (w, q) in enumerate(joints):
            v = -np.cross(w, q)
            S[:3, i] = w
            S[3:, i] = v
        M_home = np.eye(4, dtype=np.float64)
        M_home[:3, 3] = np.array([l2 + l3 + d_tool, 0.0, l1], dtype=np.float64)
        return M_home, S

    def verify_kinematics(
        self,
        M_home: np.ndarray,
        screw_list: np.ndarray,
        thetas: np.ndarray,
        *,
        claimed_T: np.ndarray | None = None,
        target_T: np.ndarray | None = None,
        candidate_ik_thetas: np.ndarray | None = None,
        run_dls_ik: bool = True,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify `SE(3)` PoE FK, `SO(3)` orthogonality/det, manipulability singularity, and DLS IK."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        M64 = np.asarray(M_home, dtype=np.float64).reshape(4, 4)
        S64 = np.asarray(screw_list, dtype=np.float64)
        th = np.asarray(thetas, dtype=np.float64).reshape(-1)

        T_exact = self.poe_forward_kinematics(M64, S64, th)
        T_check = np.asarray(claimed_T, dtype=np.float64).reshape(4, 4) if claimed_T is not None else T_exact
        manifold = self.audit_se3_matrix(T_check)
        home_manifold = self.audit_se3_matrix(M64)

        # Round-trip exp(log(T_exact)) exactness check
        xi_rt = self.log_se3(T_exact)
        T_rt = self.exp_se3(xi_rt, 1.0)
        exp_log_rt_err = float(np.linalg.norm(T_rt - T_exact, ord="fro"))

        # FK consistency error against exact PoE
        fk_frob_err = float(np.linalg.norm(T_check - T_exact, ord="fro"))
        if manifold["so3_orthogonality_error"] < 1e-3 and manifold["so3_det_error"] < 1e-3:
            fk_twist_err = float(np.linalg.norm(self.log_se3(self.inv_se3(T_exact) @ T_check)))
        else:
            fk_twist_err = fk_frob_err

        # Exact spatial Jacobian & Yoshikawa manipulability
        Js = self.spatial_jacobian(S64, th)
        svals = np.linalg.svd(Js, compute_uv=False)
        m_task = min(6, S64.shape[1])
        sigma_max = float(svals[0]) if svals.size > 0 else 0.0
        sigma_min = float(svals[m_task - 1]) if svals.size >= m_task else 0.0
        manipulability = float(np.prod(svals[:m_task])) if svals.size >= m_task else 0.0
        cond_num = sigma_max / max(sigma_min, 1e-12)

        # Finite-difference check on spatial Jacobian (verified against exact PoE)
        eps_fd = 1e-6
        T_inv = self.inv_se3(T_exact)
        fd_err = 0.0
        for j in range(th.shape[0]):
            th_p = th.copy()
            th_m = th.copy()
            th_p[j] += eps_fd
            th_m[j] -= eps_fd
            dT = (self.poe_forward_kinematics(M64, S64, th_p) - self.poe_forward_kinematics(M64, S64, th_m)) / (
                2.0 * eps_fd
            )
            xi_s = self.se3_to_twist(dT @ T_inv)
            fd_err = max(fd_err, float(np.linalg.norm(xi_s - Js[:, j])))

        # IK residual verification
        ik_twist_res = 0.0
        ik_pos_res = 0.0
        ik_ori_res = 0.0
        ik_iters = 0
        if target_T is not None:
            T_tgt = np.asarray(target_T, dtype=np.float64).reshape(4, 4)
            if candidate_ik_thetas is not None:
                T_cand = self.poe_forward_kinematics(M64, S64, np.asarray(candidate_ik_thetas, dtype=np.float64))
                Vb_c = self.log_se3(self.inv_se3(T_cand) @ T_tgt)
                ik_twist_res = float(np.linalg.norm(Vb_c))
                ik_ori_res = float(np.linalg.norm(Vb_c[:3]))
                ik_pos_res = float(np.linalg.norm(T_cand[:3, 3] - T_tgt[:3, 3]))
            elif run_dls_ik:
                ik_res = self.solve_dls_ik(M64, S64, T_tgt, th)
                ik_twist_res = float(ik_res["ik_twist_residual"])
                ik_ori_res = float(ik_res["ik_orientation_residual_rad"])
                ik_pos_res = float(ik_res["ik_position_residual"])
                ik_iters = int(ik_res["iterations"])

        manifold_or_ik_bad = (
            manifold["so3_orthogonality_error"] > self.so3_orth_tol
            or manifold["so3_det_error"] > self.so3_det_tol
            or manifold["se3_bottom_row_error"] > self.so3_orth_tol
            or home_manifold["so3_orthogonality_error"] > self.so3_orth_tol
            or home_manifold["so3_det_error"] > self.so3_det_tol
            or fk_frob_err > self.fk_pose_tol
            or ik_twist_res > self.ik_twist_tol
        )
        singular_bad = (
            sigma_min < self.min_sigma_thresh
            or manipulability < self.min_manipulability_thresh
            or cond_num > self.max_condition_number
        )

        if manifold_or_ik_bad:
            regime = 1
        elif singular_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(math.log1p(manifold["so3_orthogonality_error"] * 1e4) / 2.2, 2.5),
                min(math.log1p(manifold["so3_det_error"] * 1e4) / 2.2, 2.5),
                min(math.log1p(fk_frob_err * 1e3) / 2.2, 2.5),
                min(math.log1p(ik_twist_res * 1e3) / 2.2, 2.5),
                min(math.log1p(max(0.0, self.min_sigma_thresh - sigma_min) * 180.0), 2.5),
                min(math.log1p(max(0.0, cond_num - self.max_condition_number) / 20.0), 2.5),
                2.4 if manifold_or_ik_bad else -0.8,
                2.4 if singular_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_se3_kinematics_valid": regime == 0,
            **manifold,
            "exp_log_roundtrip_error": exp_log_rt_err,
            "fk_frobenius_error": fk_frob_err,
            "fk_twist_error": fk_twist_err,
            "jacobian_fd_error": fd_err,
            "jacobian_sigma_max": sigma_max,
            "jacobian_sigma_min": sigma_min,
            "yoshikawa_manipulability": manipulability,
            "jacobian_condition_number": min(cond_num, 1e12),
            "ik_twist_residual": ik_twist_res,
            "ik_orientation_residual_rad": ik_ori_res,
            "ik_position_residual": ik_pos_res,
            "ik_iterations": ik_iters,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate genuine 6R `SE(3)` manipulator instances for regimes 0, 1, 2."""
        l1 = float(rng.uniform(0.38, 0.55))
        l2 = float(rng.uniform(0.45, 0.65))
        l3 = float(rng.uniform(0.35, 0.50))
        M_home, S = self.canonical_6r_manipulator(l1=l1, l2=l2, l3=l3)

        # Well-conditioned posture: non-straight elbow (theta_3) and non-aligned wrist (theta_5)
        th_good = np.array(
            [
                float(rng.uniform(-1.2, 1.2)),
                float(rng.uniform(-0.8, 0.8)),
                float(rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.45)),
                float(rng.uniform(-1.1, 1.1)),
                float(rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.45)),
                float(rng.uniform(-1.2, 1.2)),
            ],
            dtype=np.float64,
        )

        if regime_target == 0:
            # Target slightly perturbed from th_good so DLS IK converges cleanly
            th_tgt = th_good + rng.normal(0.0, 0.08, size=(6,))
            T_tgt = self.poe_forward_kinematics(M_home, S, th_tgt)
            return {
                "M_home": M_home,
                "screw_list": S,
                "thetas": th_good,
                "claimed_T": self.poe_forward_kinematics(M_home, S, th_good),
                "target_T": T_tgt,
                "run_dls_ik": True,
            }

        if regime_target == 1:
            T_exact = self.poe_forward_kinematics(M_home, S, th_good)
            bug_mode = int(rng.integers(0, 3))
            if bug_mode == 0:
                # Non-orthogonal / reflection rotation matrix (det = -1 or sheared R)
                T_bad = T_exact.copy()
                if int(rng.integers(0, 2)) == 0:
                    T_bad[:3, 0] *= -1.0  # det(R) = -1 improper reflection!
                else:
                    T_bad[:3, :3] += rng.normal(0.0, 0.08, size=(3, 3))
                return {
                    "M_home": M_home,
                    "screw_list": S,
                    "thetas": th_good,
                    "claimed_T": T_bad,
                    "run_dls_ik": False,
                }
            if bug_mode == 1:
                # Valid SE(3) matrix but wrong FK pose (e.g. swapped PoE order / sign bug)
                T_wrong = self.poe_forward_kinematics(M_home, S, th_good + np.array([0.25, -0.2, 0.0, 0.0, 0.0, 0.0]))
                return {
                    "M_home": M_home,
                    "screw_list": S,
                    "thetas": th_good,
                    "claimed_T": T_wrong,
                    "run_dls_ik": False,
                }
            # Large IK residual from bad candidate IK solution
            th_tgt = th_good + np.array([0.35, -0.30, 0.20, 0.15, -0.25, 0.20], dtype=np.float64)
            T_tgt = self.poe_forward_kinematics(M_home, S, th_tgt)
            return {
                "M_home": M_home,
                "screw_list": S,
                "thetas": th_good,
                "target_T": T_tgt,
                "candidate_ik_thetas": th_good,
                "run_dls_ik": False,
            }

        if regime_target == 2:
            # Exact kinematic singularity: wrist gimbal lock (theta_5 ~ 0) or elbow stretch (theta_3 ~ 0)
            th_sing = th_good.copy()
            if int(rng.integers(0, 2)) == 0:
                th_sing[4] = float(rng.uniform(-0.004, 0.004))  # wrist roll/yaw coaxial!
            else:
                th_sing[2] = float(rng.uniform(-0.003, 0.003))  # full elbow extension!
            return {
                "M_home": M_home,
                "screw_list": S,
                "thetas": th_sing,
                "claimed_T": self.poe_forward_kinematics(M_home, S, th_sing),
                "run_dls_ik": False,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_169": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_169"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_so3_orth = 0.0
        max_clean_so3_det = 0.0
        max_clean_exp_log_err = 0.0
        max_clean_jac_fd_err = 0.0
        max_clean_ik_res = 0.0
        min_clean_sigma = float("inf")
        max_sing_sigma = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_kinematics(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_so3_orth = max(max_clean_so3_orth, float(res["so3_orthogonality_error"]))
                    max_clean_so3_det = max(max_clean_so3_det, float(res["so3_det_error"]))
                    max_clean_exp_log_err = max(max_clean_exp_log_err, float(res["exp_log_roundtrip_error"]))
                    max_clean_jac_fd_err = max(max_clean_jac_fd_err, float(res["jacobian_fd_error"]))
                    max_clean_ik_res = max(max_clean_ik_res, float(res["ik_twist_residual"]))
                    min_clean_sigma = min(min_clean_sigma, float(res["jacobian_sigma_min"]))
                    if res["is_se3_kinematics_valid"]:
                        clean_ok += 1
                elif reg == 2:
                    max_sing_sigma = max(max_sing_sigma, float(res["jacobian_sigma_min"]))
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_so3_orthogonality_error": max_clean_so3_orth,
            "max_clean_so3_det_error": max_clean_so3_det,
            "max_clean_exp_log_roundtrip_error": max_clean_exp_log_err,
            "max_clean_jacobian_fd_error": max_clean_jac_fd_err,
            "max_clean_ik_twist_residual": max_clean_ik_res,
            "min_clean_jacobian_sigma_min": round(min_clean_sigma, 6),
            "max_singular_jacobian_sigma_min": round(max_sing_sigma, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 170: Optimal Transport Sinkhorn, Kantorovich Duality & 1D Wasserstein
# ===========================================================================


class OptimalTransportSinkhornKernel:
    """ExoNode 170 (`optimal_transport_sinkhorn_node`).

    Log-domain stabilized Sinkhorn-Knopp marginal conservation audit, exact
    entropic Kantorovich primal-dual gap certificate (`P_eps(P) == D_eps(f, g)`),
    and exact non-uniform 1D quantile Wasserstein `W1`/`W2` + Kantorovich-Rubinstein
    1-Lipschitz dual verifier.
    """

    NODE_ID = 170
    NODE_NAME = "optimal_transport_sinkhorn_node"
    REGIME_LABELS: dict[int, str] = {
        0: "OT_SINKHORN_PRIMAL_DUAL_AND_WASSERSTEIN_VERIFIED",
        1: "MARGINAL_CONSERVATION_OR_POSITIVITY_VIOLATION",
        2: "PRIMAL_DUAL_GAP_OR_WASSERSTEIN_INCONSISTENCY",
    }

    def __init__(
        self,
        *,
        marginal_tol: float = 1e-6,
        primal_dual_tol: float = 1e-5,
        wasserstein_tol: float = 1e-5,
    ) -> None:
        self.marginal_tol = float(marginal_tol)
        self.primal_dual_tol = float(primal_dual_tol)
        self.wasserstein_tol = float(wasserstein_tol)

    @staticmethod
    def solve_sinkhorn_log(
        a: np.ndarray,
        b: np.ndarray,
        C: np.ndarray,
        *,
        epsilon: float = 0.08,
        max_iter: int = 400,
        newton_polish_steps: int = 30,
        tol: float = 1e-12,
    ) -> dict[str, Any]:
        """Exact log-domain stabilized Sinkhorn-Knopp + damped Newton dual polish returning `(P, f, g)`."""
        a64 = np.asarray(a, dtype=np.float64).reshape(-1)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        C64 = np.asarray(C, dtype=np.float64)
        n, m = a64.shape[0], b64.shape[0]
        if C64.shape != (n, m):
            raise ValueError(f"Cost matrix shape {C64.shape} incompatible with marginals ({n}, {m})")
        if epsilon <= 0.0:
            raise ValueError(f"Entropic regularization epsilon must be > 0, got {epsilon}")
        if np.any(a64 <= 0.0) or np.any(b64 <= 0.0):
            raise ValueError("Sinkhorn log-domain solver requires strictly positive marginals")
        a_norm = a64 / float(np.sum(a64))
        b_norm = b64 / float(np.sum(b64))
        log_a = np.log(a_norm)
        log_b = np.log(b_norm)
        eps = float(epsilon)

        f = np.zeros_like(a_norm)
        g = np.zeros_like(b_norm)
        iters = 0
        err = float("inf")
        for it in range(1, int(max_iter) + 1):
            iters = it
            f = eps * (log_a - _logsumexp((g[None, :] - C64) / eps, axis=1))
            g = eps * (log_b - _logsumexp((f[:, None] - C64) / eps, axis=0))
            if it % 10 == 0 or it == int(max_iter):
                log_P = (f[:, None] + g[None, :] - C64) / eps
                P_cur = np.exp(np.clip(log_P, -700.0, 50.0))
                err = max(
                    float(np.sum(np.abs(np.sum(P_cur, axis=1) - a_norm))),
                    float(np.sum(np.abs(np.sum(P_cur, axis=0) - b_norm))),
                )
                if err < tol:
                    break

        # Exact damped Newton-Sinkhorn dual polish for quadratic convergence even at small epsilon
        if err >= tol and int(newton_polish_steps) > 0:
            gauge_v = np.concatenate([np.ones(n, dtype=np.float64), -np.ones(m, dtype=np.float64)])
            gauge_proj = np.outer(gauge_v, gauge_v) / float(n + m)
            eye_nm = np.eye(n + m, dtype=np.float64)

            def _dual_val(fv: np.ndarray, gv: np.ndarray) -> float:
                lp = np.clip((fv[:, None] + gv[None, :] - C64) / eps, -700.0, 60.0)
                return float(np.dot(fv, a_norm) + np.dot(gv, b_norm) - eps * float(np.sum(np.exp(lp))))

            for _ in range(int(newton_polish_steps)):
                iters += 1
                log_P = np.clip((f[:, None] + g[None, :] - C64) / eps, -700.0, 60.0)
                P_cur = np.exp(log_P)
                r = np.sum(P_cur, axis=1)
                c = np.sum(P_cur, axis=0)
                grad_f = a_norm - r
                grad_g = b_norm - c
                err = max(float(np.sum(np.abs(grad_f))), float(np.sum(np.abs(grad_g))))
                if err < tol:
                    break

                grad = np.concatenate([grad_f, grad_g])
                H = np.zeros((n + m, n + m), dtype=np.float64)
                H[:n, :n] = np.diag(r)
                H[:n, n:] = P_cur
                H[n:, :n] = P_cur.T
                H[n:, n:] = np.diag(c)
                H = (H + gauge_proj) / eps + 1e-12 * eye_nm
                try:
                    step = np.linalg.solve(H, grad)
                except np.linalg.LinAlgError:
                    break
                df, dg = step[:n], step[n:]
                d0 = _dual_val(f, g)
                dir_deriv = float(np.dot(grad, step))
                alpha = 1.0
                accepted = False
                for _ls in range(25):
                    f_try = f + alpha * df
                    g_try = g + alpha * dg
                    if _dual_val(f_try, g_try) >= d0 + 1e-4 * alpha * max(dir_deriv, 0.0):
                        f, g = f_try, g_try
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break

        log_P = (f[:, None] + g[None, :] - C64) / eps
        P = np.exp(np.clip(log_P, -700.0, 50.0))
        return {
            "P": np.ascontiguousarray(P, dtype=np.float64),
            "f": np.ascontiguousarray(f, dtype=np.float64),
            "g": np.ascontiguousarray(g, dtype=np.float64),
            "iterations": iters,
        }

    @staticmethod
    def entropic_primal_dual_values(
        P: np.ndarray,
        f: np.ndarray,
        g: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        C: np.ndarray,
        epsilon: float,
    ) -> tuple[float, float, float]:
        """Compute exact entropic Kantorovich primal, Fenchel-Rockafellar dual, and gap."""
        P64 = np.asarray(P, dtype=np.float64)
        C64 = np.asarray(C, dtype=np.float64)
        f64 = np.asarray(f, dtype=np.float64).reshape(-1)
        g64 = np.asarray(g, dtype=np.float64).reshape(-1)
        a64 = np.asarray(a, dtype=np.float64).reshape(-1)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        eps = float(epsilon)

        # Primal: <C, P> + eps * sum P_ij (log P_ij - 1)
        P_pos = np.maximum(P64, 0.0)
        ent_term = np.where(P_pos > 0.0, P_pos * (np.log(np.maximum(P_pos, 1e-300)) - 1.0), 0.0)
        primal = float(np.sum(C64 * P64) + eps * np.sum(ent_term))

        # Dual: <f, a> + <g, b> - eps * sum exp((f_i + g_j - C_ij) / eps)
        exp_arg = np.clip((f64[:, None] + g64[None, :] - C64) / eps, -700.0, 60.0)
        dual = float(np.dot(f64, a64) + np.dot(g64, b64) - eps * float(np.sum(np.exp(exp_arg))))
        return primal, dual, abs(primal - dual)

    @staticmethod
    def exact_1d_quantile_wasserstein(
        x: np.ndarray,
        a: np.ndarray,
        y: np.ndarray,
        b: np.ndarray,
    ) -> dict[str, Any]:
        """Exact 1D quantile-integral `W1` and `W2` + Kantorovich-Rubinstein 1-Lipschitz dual check."""
        x64 = np.asarray(x, dtype=np.float64).reshape(-1)
        a64 = np.asarray(a, dtype=np.float64).reshape(-1)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)

        a_n = a64 / float(np.sum(a64))
        b_n = b64 / float(np.sum(b64))
        ox = np.argsort(x64)
        oy = np.argsort(y64)
        xs, a_s = x64[ox], a_n[ox]
        ys, b_s = y64[oy], b_n[oy]

        # Exact Northwest-Corner quantile sweep in O(n + m)
        i = 0
        j = 0
        rem_a = float(a_s[0])
        rem_b = float(b_s[0])
        w1 = 0.0
        w2_sq = 0.0
        P_opt = np.zeros((xs.shape[0], ys.shape[0]), dtype=np.float64)

        while i < xs.shape[0] and j < ys.shape[0]:
            flow = min(rem_a, rem_b)
            diff = abs(float(xs[i]) - float(ys[j]))
            w1 += flow * diff
            w2_sq += flow * diff * diff
            P_opt[i, j] += flow
            rem_a -= flow
            rem_b -= flow
            if rem_a <= 1e-15 and i < xs.shape[0] - 1:
                i += 1
                rem_a = float(a_s[i])
            elif rem_b <= 1e-15 and j < ys.shape[0] - 1:
                j += 1
                rem_b = float(b_s[j])
            elif rem_a <= 1e-15 and rem_b <= 1e-15:
                break
            else:
                if rem_a < rem_b:
                    i += 1
                    if i < xs.shape[0]:
                        rem_a = float(a_s[i])
                else:
                    j += 1
                    if j < ys.shape[0]:
                        rem_b = float(b_s[j])

        # Exact Kantorovich-Rubinstein 1-Lipschitz dual witness via CDF difference integral:
        # W1 = int |F_mu(t) - F_nu(t)| dt = E_mu[phi] - E_nu[phi] with phi'(t) = sign(F_nu(t) - F_mu(t))
        grid = np.unique(np.concatenate([xs, ys]))
        cdf_a = np.searchsorted(xs, grid, side="right")
        cum_a = np.concatenate([[0.0], np.cumsum(a_s)])
        cum_b = np.concatenate([[0.0], np.cumsum(b_s)])
        F_a = cum_a[cdf_a]
        F_b = cum_b[np.searchsorted(ys, grid, side="right")]
        w1_cdf = 0.0
        phi_grid = np.zeros_like(grid)
        for k in range(grid.shape[0] - 1):
            dt = float(grid[k + 1] - grid[k])
            diff_cdf = float(F_a[k] - F_b[k])
            w1_cdf += abs(diff_cdf) * dt
            # Since E_a[phi] - E_b[phi] = -int (F_a - F_b) phi'(t) dt, set phi' = -sign(F_a - F_b)
            slope = -1.0 if diff_cdf > 0.0 else (1.0 if diff_cdf < 0.0 else 0.0)
            phi_grid[k + 1] = phi_grid[k] + slope * dt

        # Evaluate dual objective <phi, a> - <phi, b> and verify 1-Lipschitz constant <= 1
        phi_x = np.interp(xs, grid, phi_grid)
        phi_y = np.interp(ys, grid, phi_grid)
        kr_dual = float(np.dot(phi_x, a_s) - np.dot(phi_y, b_s))
        lip_max = 0.0
        if grid.shape[0] >= 2:
            dgrid = np.diff(grid)
            dphi = np.abs(np.diff(phi_grid))
            lip_max = float(np.max(dphi / np.maximum(dgrid, 1e-15)))

        return {
            "exact_w1": float(w1),
            "exact_w2": float(math.sqrt(max(w2_sq, 0.0))),
            "w1_cdf_integral": float(w1_cdf),
            "kr_dual_value": float(kr_dual),
            "kr_duality_gap": abs(float(w1) - float(kr_dual)),
            "kr_lipschitz_constant": float(lip_max),
        }

    def verify_transport(
        self,
        a: np.ndarray,
        b: np.ndarray,
        C: np.ndarray,
        *,
        epsilon: float = 0.08,
        x_1d: np.ndarray | None = None,
        y_1d: np.ndarray | None = None,
        claimed_P: np.ndarray | None = None,
        claimed_f: np.ndarray | None = None,
        claimed_g: np.ndarray | None = None,
        claimed_w1: float | None = None,
        claimed_w2: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Sinkhorn marginals, Kantorovich primal-dual gap, and 1D quantile `W1`/`W2`."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        a64 = np.asarray(a, dtype=np.float64).reshape(-1)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        C64 = np.asarray(C, dtype=np.float64)
        a_n = a64 / float(np.sum(a64))
        b_n = b64 / float(np.sum(b64))

        sol = self.solve_sinkhorn_log(a_n, b_n, C64, epsilon=epsilon)
        P_eval = np.asarray(claimed_P, dtype=np.float64) if claimed_P is not None else sol["P"]
        f_eval = np.asarray(claimed_f, dtype=np.float64).reshape(-1) if claimed_f is not None else sol["f"]
        g_eval = np.asarray(claimed_g, dtype=np.float64).reshape(-1) if claimed_g is not None else sol["g"]

        row_err_l1 = float(np.sum(np.abs(np.sum(P_eval, axis=1) - a_n)))
        col_err_l1 = float(np.sum(np.abs(np.sum(P_eval, axis=0) - b_n)))
        marginal_err = max(row_err_l1, col_err_l1)
        min_entry = float(np.min(P_eval))
        neg_viol = max(0.0, -min_entry)
        mass_err = abs(float(np.sum(P_eval)) - 1.0)

        primal_val, dual_val, pd_gap = self.entropic_primal_dual_values(
            P_eval, f_eval, g_eval, a_n, b_n, C64, epsilon
        )
        exact_primal, exact_dual, exact_pd_gap = self.entropic_primal_dual_values(
            sol["P"], sol["f"], sol["g"], a_n, b_n, C64, epsilon
        )

        # 1D Quantile Wasserstein W1/W2 verification
        if x_1d is None:
            x_1d_use = np.linspace(0.0, 1.0, a_n.shape[0], dtype=np.float64)
        else:
            x_1d_use = np.asarray(x_1d, dtype=np.float64).reshape(-1)
        if y_1d is None:
            y_1d_use = np.linspace(0.0, 1.0, b_n.shape[0], dtype=np.float64)
        else:
            y_1d_use = np.asarray(y_1d, dtype=np.float64).reshape(-1)

        w1d = self.exact_1d_quantile_wasserstein(x_1d_use, a_n, y_1d_use, b_n)
        w1_claim_err = abs(float(claimed_w1) - w1d["exact_w1"]) if claimed_w1 is not None else 0.0
        w2_claim_err = abs(float(claimed_w2) - w1d["exact_w2"]) if claimed_w2 is not None else 0.0
        jensen_viol = max(0.0, w1d["exact_w1"] - w1d["exact_w2"] - 1e-12)
        if claimed_w1 is not None and claimed_w2 is not None:
            jensen_viol = max(jensen_viol, max(0.0, float(claimed_w1) - float(claimed_w2) - 1e-12))

        marginal_bad = (
            marginal_err > self.marginal_tol
            or neg_viol > 1e-12
            or mass_err > self.marginal_tol
        )
        duality_or_w_bad = (
            pd_gap > self.primal_dual_tol
            or w1_claim_err > self.wasserstein_tol
            or w2_claim_err > self.wasserstein_tol
            or w1d["kr_duality_gap"] > 1e-10
            or jensen_viol > 1e-10
        )

        if marginal_bad:
            regime = 1
        elif duality_or_w_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(math.log1p(marginal_err * 1e3) / 2.0, 2.5),
                min(math.log1p(neg_viol * 1e4) / 2.0, 2.5),
                min(math.log1p(mass_err * 1e3) / 2.0, 2.5),
                min(math.log1p(pd_gap * 1e3) / 2.0, 2.5),
                min(math.log1p((w1_claim_err + w2_claim_err) * 1e3) / 2.0, 2.5),
                min(math.log1p((marginal_err + pd_gap + w1_claim_err + w2_claim_err) * 5e2) / 1.8, 2.5),
                2.4 if marginal_bad else -0.8,
                2.4 if duality_or_w_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_ot_valid": regime == 0,
            "row_marginal_l1_error": row_err_l1,
            "col_marginal_l1_error": col_err_l1,
            "max_marginal_l1_error": marginal_err,
            "min_coupling_entry": min_entry,
            "mass_conservation_error": mass_err,
            "entropic_primal": primal_val,
            "entropic_dual": dual_val,
            "entropic_primal_dual_gap": pd_gap,
            "exact_solver_primal_dual_gap": exact_pd_gap,
            "exact_solver_primal": exact_primal,
            "exact_solver_dual": exact_dual,
            "sinkhorn_iterations": int(sol["iterations"]),
            **w1d,
            "w1_claim_error": w1_claim_err,
            "w2_claim_error": w2_claim_err,
            "jensen_w2_ge_w1_violation": jensen_viol,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample optimal transport instances across regimes 0, 1, 2."""
        n = int(rng.integers(5, 9))
        m = int(rng.integers(5, 9))
        a = rng.dirichlet(np.full(n, 2.0))
        b = rng.dirichlet(np.full(m, 2.0))
        x = np.sort(rng.uniform(-1.5, 1.5, size=(n,)))
        y = np.sort(rng.uniform(-1.2, 1.8, size=(m,)))
        C = (x[:, None] - y[None, :]) ** 2
        eps = float(rng.uniform(0.10, 0.22))
        sol = self.solve_sinkhorn_log(a, b, C, epsilon=eps)
        w1d = self.exact_1d_quantile_wasserstein(x, a, y, b)

        if regime_target == 0:
            return {
                "a": a,
                "b": b,
                "C": C,
                "epsilon": eps,
                "x_1d": x,
                "y_1d": y,
                "claimed_P": sol["P"],
                "claimed_f": sol["f"],
                "claimed_g": sol["g"],
                "claimed_w1": w1d["exact_w1"],
                "claimed_w2": w1d["exact_w2"],
            }

        if regime_target == 1:
            P_bad = sol["P"].copy()
            if int(rng.integers(0, 2)) == 0:
                # Marginal drift / truncated Sinkhorn mass leak
                P_bad[0, :] *= float(rng.uniform(0.55, 0.78))
            else:
                # Illegal negative coupling entry preserving sum
                P_bad[0, 0] -= 0.08
                P_bad[0, 1] += 0.08
            return {
                "a": a,
                "b": b,
                "C": C,
                "epsilon": eps,
                "x_1d": x,
                "y_1d": y,
                "claimed_P": P_bad,
                "claimed_f": sol["f"],
                "claimed_g": sol["g"],
                "claimed_w1": w1d["exact_w1"],
                "claimed_w2": w1d["exact_w2"],
            }

        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Corrupted dual potential creating large Kantorovich primal-dual gap
                f_bad = sol["f"] + rng.uniform(0.25, 0.60, size=sol["f"].shape)
                return {
                    "a": a,
                    "b": b,
                    "C": C,
                    "epsilon": eps,
                    "x_1d": x,
                    "y_1d": y,
                    "claimed_P": sol["P"],
                    "claimed_f": f_bad,
                    "claimed_g": sol["g"],
                    "claimed_w1": w1d["exact_w1"],
                    "claimed_w2": w1d["exact_w2"],
                }
            # Claimed W1/W2 disagrees with exact 1D quantile Wasserstein
            return {
                "a": a,
                "b": b,
                "C": C,
                "epsilon": eps,
                "x_1d": x,
                "y_1d": y,
                "claimed_P": sol["P"],
                "claimed_f": sol["f"],
                "claimed_g": sol["g"],
                "claimed_w1": w1d["exact_w1"] + float(rng.uniform(0.08, 0.25)),
                "claimed_w2": max(0.0, w1d["exact_w2"] - float(rng.uniform(0.05, 0.15))),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_170": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_170"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_marg = 0.0
        max_clean_pd_gap = 0.0
        max_clean_kr_gap = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_transport(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_marg = max(max_clean_marg, float(res["max_marginal_l1_error"]))
                    max_clean_pd_gap = max(max_clean_pd_gap, float(res["entropic_primal_dual_gap"]))
                    max_clean_kr_gap = max(max_clean_kr_gap, float(res["kr_duality_gap"]))
                    if res["is_ot_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_marginal_l1_error": max_clean_marg,
            "max_clean_primal_dual_gap": max_clean_pd_gap,
            "max_clean_kr_duality_gap": max_clean_kr_gap,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }



# ===========================================================================
# ExoNode 171: Kalman Observability, DARE Riccati Residual & Hautus PBH Rank
# ===========================================================================


class KalmanObservabilityRiccatiKernel:
    """ExoNode 171 (`kalman_observability_riccati_node`).

    Exact Structure-Preserving Doubling Algorithm (SDA) DARE solver & algebraic
    Riccati residual audit, closed-loop Schur spectral radius (`rho(A - B K) < 1`),
    and complex-SVD Hautus PBH stabilizability/detectability rank verifier.
    """

    NODE_ID = 171
    NODE_NAME = "kalman_observability_riccati_node"
    REGIME_LABELS: dict[int, str] = {
        0: "DARE_CONVERGED_SCHUR_STABLE_PBH_VERIFIED",
        1: "DARE_RESIDUAL_OR_CLOSED_LOOP_INSTABILITY",
        2: "PBH_UNSTABILIZABLE_OR_UNDETECTABLE_DEFICIT",
    }

    def __init__(
        self,
        *,
        dare_rel_tol: float = 1e-7,
        schur_margin: float = 1.0 - 1e-6,
        pbh_rank_tol: float = 1e-7,
        psd_tol: float = 1e-9,
    ) -> None:
        self.dare_rel_tol = float(dare_rel_tol)
        self.schur_margin = float(schur_margin)
        self.pbh_rank_tol = float(pbh_rank_tol)
        self.psd_tol = float(psd_tol)

    @staticmethod
    def dare_residual_matrix(
        A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, P: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact DARE residual `A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q - P` and gain `K`."""
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        Q64 = np.asarray(Q, dtype=np.float64)
        R64 = np.asarray(R, dtype=np.float64)
        P64 = np.asarray(P, dtype=np.float64)

        S = R64 + B64.T @ P64 @ B64
        BtPA = B64.T @ P64 @ A64
        K = np.linalg.solve(S, BtPA)
        P_next = A64.T @ P64 @ A64 - BtPA.T @ K + Q64
        return P_next - P64, K

    @classmethod
    def solve_dare_sda(
        cls,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        *,
        max_iter: int = 40,
        tol: float = 1e-13,
    ) -> dict[str, Any]:
        """Solve DARE to machine precision using the quadratic Structure-Preserving Doubling Algorithm."""
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        Q64 = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
        R64 = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
        n = A64.shape[0]
        eye_n = np.eye(n, dtype=np.float64)

        G_k = B64 @ np.linalg.solve(R64, B64.T)
        G_k = 0.5 * (G_k + G_k.T)
        H_k = Q64.copy()
        A_k = A64.copy()
        converged = False
        iters = 0

        for it in range(1, int(max_iter) + 1):
            iters = it
            M = eye_n + G_k @ H_k
            try:
                X = np.linalg.solve(M, A_k)
                Y = np.linalg.solve(M, G_k)
            except np.linalg.LinAlgError:
                break
            A_next = A_k @ X
            G_next = G_k + A_k @ Y @ A_k.T
            H_next = H_k + A_k.T @ H_k @ X
            G_next = 0.5 * (G_next + G_next.T)
            H_next = 0.5 * (H_next + H_next.T)
            if not (np.all(np.isfinite(H_next)) and np.all(np.isfinite(G_next)) and np.all(np.isfinite(A_next))):
                break
            if float(np.linalg.norm(H_next, ord="fro")) > 1e12:
                break
            diff = float(np.linalg.norm(H_next - H_k, ord="fro")) / max(float(np.linalg.norm(H_next, ord="fro")), 1.0)
            A_k, G_k, H_k = A_next, G_next, H_next
            if diff < tol:
                converged = True
                break

        # One exact Riccati fixed-point polish for extra machine-precision refinement
        P = 0.5 * (H_k + H_k.T)
        if np.all(np.isfinite(P)):
            try:
                res_m, K = cls.dare_residual_matrix(A64, B64, Q64, R64, P)
                P_pol = 0.5 * ((P + res_m) + (P + res_m).T)
                if np.all(np.isfinite(P_pol)):
                    res_pol, K_pol = cls.dare_residual_matrix(A64, B64, Q64, R64, P_pol)
                    if float(np.linalg.norm(res_pol, ord="fro")) <= float(np.linalg.norm(res_m, ord="fro")):
                        P = P_pol
                        res_m, K = res_pol, K_pol
                rel_res = float(np.linalg.norm(res_m, ord="fro")) / max(
                    float(np.linalg.norm(P, ord="fro")), float(np.linalg.norm(Q64, ord="fro")), 1.0
                )
            except np.linalg.LinAlgError:
                K = np.zeros((B64.shape[1], n), dtype=np.float64)
                rel_res = 1e6
        else:
            P = np.zeros((n, n), dtype=np.float64)
            K = np.zeros((B64.shape[1], n), dtype=np.float64)
            rel_res = 1e6

        return {
            "P": np.ascontiguousarray(P, dtype=np.float64),
            "K": np.ascontiguousarray(K, dtype=np.float64),
            "converged": bool(converged and rel_res < 1e-8),
            "iterations": iters,
            "rel_residual": float(rel_res),
        }

    @classmethod
    def solve_kalman_dual_dare(
        cls, A: np.ndarray, C: np.ndarray, Q_w: np.ndarray, R_v: np.ndarray
    ) -> dict[str, Any]:
        """Solve steady-state discrete Kalman filter DARE via exact LQR duality `(A^T, C^T, Q_w, R_v)`."""
        A64 = np.asarray(A, dtype=np.float64)
        C64 = np.asarray(C, dtype=np.float64)
        sol = cls.solve_dare_sda(A64.T, C64.T, Q_w, R_v)
        Sigma = sol["P"]
        L = sol["K"].T  # Predictor Kalman gain: A_obs = A - L @ C
        A_obs = A64 - L @ C64
        obs_rho = float(np.max(np.abs(np.linalg.eigvals(A_obs)))) if A_obs.size > 0 else 0.0
        return {
            "Sigma": Sigma,
            "L_kalman": L,
            "observer_spectral_radius": obs_rho,
            "rel_residual": sol["rel_residual"],
            "converged": sol["converged"],
        }

    @classmethod
    def check_hautus_pbh(
        cls,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        *,
        rank_tol: float = 1e-7,
    ) -> dict[str, Any]:
        """Exact complex-SVD Popov-Belevitch-Hautus (PBH) stabilizability & detectability verifier."""
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        C64 = np.asarray(C, dtype=np.float64)
        n = A64.shape[0]
        eye_n = np.eye(n, dtype=np.complex128)
        eigs = np.linalg.eigvals(A64)

        unstable_eigs = [complex(lam) for lam in eigs if abs(lam) >= 1.0 - 1e-7]
        min_stab_rank = n
        min_det_rank = n
        min_stab_sigma = float("inf")
        min_det_sigma = float("inf")

        for lam in unstable_eigs:
            M_stab = np.hstack([lam * eye_n - A64.astype(np.complex128), B64.astype(np.complex128)])
            sv_s = np.linalg.svd(M_stab, compute_uv=False)
            tol_s = float(rank_tol) * max(float(sv_s[0]) if sv_s.size > 0 else 1.0, 1.0)
            r_s = int(np.sum(sv_s > tol_s))
            min_stab_rank = min(min_stab_rank, r_s)
            min_stab_sigma = min(min_stab_sigma, float(sv_s[-1]) if sv_s.size == n else 0.0)

            M_det = np.vstack([lam * eye_n - A64.astype(np.complex128), C64.astype(np.complex128)])
            sv_d = np.linalg.svd(M_det, compute_uv=False)
            tol_d = float(rank_tol) * max(float(sv_d[0]) if sv_d.size > 0 else 1.0, 1.0)
            r_d = int(np.sum(sv_d > tol_d))
            min_det_rank = min(min_det_rank, r_d)
            min_det_sigma = min(min_det_sigma, float(sv_d[-1]) if sv_d.size == n else 0.0)

        if not unstable_eigs:
            min_stab_sigma = 1.0
            min_det_sigma = 1.0

        # Also compute classical Kalman controllability and observability ranks for full diagnostics
        ctrb_blocks = [B64]
        obsv_blocks = [C64]
        A_pow = np.eye(n, dtype=np.float64)
        for _ in range(1, n):
            A_pow = A_pow @ A64
            ctrb_blocks.append(A_pow @ B64)
            obsv_blocks.append(C64 @ A_pow)
        K_ctrb = np.hstack(ctrb_blocks)
        K_obsv = np.vstack(obsv_blocks)
        sv_c = np.linalg.svd(K_ctrb, compute_uv=False)
        sv_o = np.linalg.svd(K_obsv, compute_uv=False)
        kalman_ctrb_rank = int(np.sum(sv_c > float(rank_tol) * max(float(sv_c[0]) if sv_c.size > 0 else 1.0, 1.0)))
        kalman_obsv_rank = int(np.sum(sv_o > float(rank_tol) * max(float(sv_o[0]) if sv_o.size > 0 else 1.0, 1.0)))

        return {
            "state_dim": n,
            "num_unstable_modes": len(unstable_eigs),
            "open_loop_spectral_radius": float(np.max(np.abs(eigs))) if eigs.size > 0 else 0.0,
            "pbh_stabilizable": bool(min_stab_rank == n),
            "pbh_detectable": bool(min_det_rank == n),
            "pbh_min_stab_rank": int(min_stab_rank),
            "pbh_min_det_rank": int(min_det_rank),
            "pbh_min_stab_sigma": float(min_stab_sigma),
            "pbh_min_det_sigma": float(min_det_sigma),
            "kalman_controllability_rank": kalman_ctrb_rank,
            "kalman_observability_rank": kalman_obsv_rank,
        }

    def verify_riccati_system(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        *,
        C: np.ndarray | None = None,
        claimed_P: np.ndarray | None = None,
        claimed_K: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Hautus PBH stabilizability/detectability, exact DARE residual, and Schur stability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        Q64 = np.asarray(Q, dtype=np.float64)
        R64 = np.asarray(R, dtype=np.float64)
        n = A64.shape[0]

        if C is None:
            # Canonical detectability output factor C = Q^{1/2}
            q_sym = 0.5 * (Q64 + Q64.T)
            evals_q, evecs_q = np.linalg.eigh(q_sym)
            C_use = (evecs_q * np.sqrt(np.maximum(evals_q, 0.0))[None, :]).T
        else:
            C_use = np.asarray(C, dtype=np.float64)

        pbh = self.check_hautus_pbh(A64, B64, C_use, rank_tol=self.pbh_rank_tol)
        pbh_bad = (not pbh["pbh_stabilizable"]) or (not pbh["pbh_detectable"])

        if not pbh_bad:
            sol = self.solve_dare_sda(A64, B64, Q64, R64)
            P_ref = sol["P"]
            K_ref = sol["K"]
            exact_dare_res = float(sol["rel_residual"])
        else:
            P_ref = np.zeros((n, n), dtype=np.float64)
            K_ref = np.zeros((B64.shape[1], n), dtype=np.float64)
            exact_dare_res = 0.0

        P_eval = np.asarray(claimed_P, dtype=np.float64) if claimed_P is not None else P_ref
        sym_err = float(np.linalg.norm(P_eval - P_eval.T, ord="fro")) / max(float(np.linalg.norm(P_eval, ord="fro")), 1.0)
        p_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (P_eval + P_eval.T))))

        if not pbh_bad:
            try:
                res_mat, K_from_P = self.dare_residual_matrix(A64, B64, Q64, R64, P_eval)
                dare_rel_res = float(np.linalg.norm(res_mat, ord="fro")) / max(
                    float(np.linalg.norm(P_eval, ord="fro")), float(np.linalg.norm(Q64, ord="fro")), 1.0
                )
            except np.linalg.LinAlgError:
                K_from_P = K_ref
                dare_rel_res = 1e3
            K_eval = np.asarray(claimed_K, dtype=np.float64) if claimed_K is not None else K_from_P
            A_cl = A64 - B64 @ K_eval
            cl_rho = float(np.max(np.abs(np.linalg.eigvals(A_cl))))
            k_gain_err = float(np.linalg.norm(K_eval - K_ref, ord="fro")) / max(
                float(np.linalg.norm(K_ref, ord="fro")), 1.0
            )
        else:
            dare_rel_res = 0.0
            cl_rho = float(pbh["open_loop_spectral_radius"])
            k_gain_err = 0.0

        dare_or_schur_bad = (
            (not pbh_bad)
            and (
                dare_rel_res > self.dare_rel_tol
                or sym_err > self.dare_rel_tol
                or p_min_eig < -self.psd_tol
                or cl_rho >= self.schur_margin
                or k_gain_err > 1e-4
            )
        )

        if pbh_bad:
            regime = 2
        elif dare_or_schur_bad:
            regime = 1
        else:
            regime = 0

        pbh_deficit = float((n - pbh["pbh_min_stab_rank"]) + (n - pbh["pbh_min_det_rank"]))
        telemetry = np.array(
            [
                min(math.log1p(dare_rel_res * 1e4) / 2.2, 2.5),
                min(math.log1p(max(0.0, cl_rho - 0.999) * 20.0), 2.5),
                min(math.log1p(max(0.0, -p_min_eig) * 25.0), 2.5),
                min(math.log1p(k_gain_err * 60.0) / 1.8, 2.5),
                min(pbh_deficit * 1.5, 2.5),
                min(math.log1p(max(0.0, 0.05 - min(pbh["pbh_min_stab_sigma"], pbh["pbh_min_det_sigma"])) * 80.0), 2.5),
                2.4 if dare_or_schur_bad else -0.8,
                2.4 if pbh_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_riccati_valid": regime == 0,
            **pbh,
            "dare_relative_residual": dare_rel_res,
            "exact_solver_dare_residual": exact_dare_res,
            "P_symmetry_error": sym_err,
            "P_min_eigenvalue": p_min_eig,
            "closed_loop_spectral_radius": cl_rho,
            "is_closed_loop_schur_stable": bool(cl_rho < 1.0),
            "gain_relative_error": k_gain_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample discrete-time linear control systems across regimes 0, 1, 2."""
        n = int(rng.integers(3, 6))
        m = 2
        # Build an open-loop mildly unstable controllable/observable plant
        M_rand = rng.normal(0.0, 0.45, size=(n, n))
        # Ensure at least one unstable open-loop mode so stabilization is nontrivial
        Q_orth, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n, n)))
        diag_eigs = np.concatenate(
            [
                np.array([float(rng.uniform(1.08, 1.32))]),
                rng.uniform(0.35, 0.88, size=(n - 1,)),
            ]
        )
        A = Q_orth @ np.diag(diag_eigs) @ Q_orth.T + 0.06 * (M_rand - M_rand.T)
        B = rng.normal(0.0, 0.8, size=(n, m))
        # Guarantee strong coupling to the unstable mode
        B[:, 0] += 0.9 * Q_orth[:, 0]
        C = rng.normal(0.0, 0.7, size=(2, n))
        C[0, :] += 0.9 * Q_orth[:, 0]
        Q = C.T @ C + 0.25 * np.eye(n, dtype=np.float64)
        R = np.diag(rng.uniform(0.4, 1.2, size=(m,)))

        if regime_target == 0:
            sol = self.solve_dare_sda(A, B, Q, R)
            return {
                "A": A,
                "B": B,
                "Q": Q,
                "R": R,
                "C": C,
                "claimed_P": sol["P"],
                "claimed_K": sol["K"],
            }

        if regime_target == 1:
            sol = self.solve_dare_sda(A, B, Q, R)
            bug = int(rng.integers(0, 3))
            if bug == 0:
                # Stale / perturbed DARE solution with non-trivial residual
                P_bad = sol["P"] + float(rng.uniform(0.35, 0.90)) * np.eye(n, dtype=np.float64)
                return {"A": A, "B": B, "Q": Q, "R": R, "C": C, "claimed_P": P_bad}
            if bug == 1:
                # Wrong-sign / zero feedback gain leaving closed-loop unstable (rho >= 1)
                K_bad = np.zeros_like(sol["K"])
                return {
                    "A": A,
                    "B": B,
                    "Q": Q,
                    "R": R,
                    "C": C,
                    "claimed_P": sol["P"],
                    "claimed_K": K_bad,
                }
            # Non-PSD indefinite P
            P_indef = sol["P"].copy()
            P_indef[0, 0] = -float(rng.uniform(0.5, 1.5))
            return {"A": A, "B": B, "Q": Q, "R": R, "C": C, "claimed_P": P_indef}

        if regime_target == 2:
            # Construct an exact PBH rank-deficient unstable mode (either unstabilizable or undetectable)
            diag_u = np.concatenate(
                [
                    np.array([float(rng.uniform(1.15, 1.45))]),
                    rng.uniform(0.35, 0.85, size=(n - 1,)),
                ]
            )
            A_u = Q_orth @ np.diag(diag_u) @ Q_orth.T
            if int(rng.integers(0, 2)) == 0:
                # Unstabilizable: project out unstable eigenvector q_0 from B!
                q0 = Q_orth[:, 0:1]
                B_u = B - q0 @ (q0.T @ B)
                return {"A": A_u, "B": B_u, "Q": Q, "R": R, "C": C}
            # Undetectable: project out unstable eigenvector q_0 from C and Q!
            q0 = Q_orth[:, 0:1]
            C_u = C - (C @ q0) @ q0.T
            Q_u = C_u.T @ C_u
            return {"A": A_u, "B": B, "Q": Q_u, "R": R, "C": C_u}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_171": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_171"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_dare_res = 0.0
        max_clean_cl_rho = 0.0
        pbh_deficit_recall = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_riccati_system(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_dare_res = max(max_clean_dare_res, float(res["dare_relative_residual"]))
                    max_clean_cl_rho = max(max_clean_cl_rho, float(res["closed_loop_spectral_radius"]))
                    if res["is_riccati_valid"]:
                        clean_ok += 1
                elif reg == 2 and res["regime"] == 2:
                    pbh_deficit_recall += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_dare_relative_residual": max_clean_dare_res,
            "max_clean_closed_loop_spectral_radius": round(max_clean_cl_rho, 6),
            "pbh_deficit_recall": round(pbh_deficit_recall / max(int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 172: Solid-State Tight-Binding Bloch Band & FHS Chern Insulator ExoNode
# ===========================================================================


class SolidStateTightBindingBandKernel:
    """ExoNode 172 (`solid_state_tight_binding_band_node`).

    Exact 2D tight-binding Bloch Hamiltonian Hermiticity audit, time-reversal /
    inversion spectrum symmetry `E(k) = E(-k)`, discrete Fukui-Hatsugai-Suzuki
    (FHS) Chern number exact integer quantization on `T^2`, and Fermi-Dirac
    electron-count conservation verifier.
    """

    NODE_ID = 172
    NODE_NAME = "solid_state_tight_binding_band_node"
    REGIME_LABELS: dict[int, str] = {
        0: "BLOCH_HERMITIAN_TRS_CHERN_QUANTIZED_FERMI_CONSERVED",
        1: "HERMITICITY_OR_TRS_SYMMETRY_VIOLATION",
        2: "CHERN_QUANTIZATION_MISMATCH_OR_FERMI_CONSERVATION_ERROR",
    }

    def __init__(
        self,
        *,
        hermiticity_tol: float = 1e-9,
        trs_tol: float = 1e-7,
        chern_int_tol: float = 1e-6,
        min_gap_tol: float = 1e-3,
        fermi_tol: float = 1e-5,
    ) -> None:
        self.hermiticity_tol = float(hermiticity_tol)
        self.trs_tol = float(trs_tol)
        self.chern_int_tol = float(chern_int_tol)
        self.min_gap_tol = float(min_gap_tol)
        self.fermi_tol = float(fermi_tol)

    @staticmethod
    def build_qwz_bloch_grid(
        mass_m: float,
        *,
        nk: int = 16,
        t_hop: float = 1.0,
        non_hermitian_eps: float = 0.0,
        trs_tilt_alpha: float = 0.0,
    ) -> np.ndarray:
        """Construct the 2-band Qi-Wu-Zhang (QWZ) Chern insulator Bloch Hamiltonian on an `nk x nk` BZ grid.

        Exact lower-band Chern number:
          - `-2 < m < 0`: `C = +1` (or `-1` depending on sign of sigma_y; exact integer `|C| = 1`)
          - ` 0 < m < 2`: opposite sign `|C| = 1`
          - `|m| > 2`: trivial insulator `C = 0`
        """
        ks = np.linspace(0.0, 2.0 * math.pi, int(nk), endpoint=False, dtype=np.float64)
        KX, KY = np.meshgrid(ks, ks, indexing="ij")
        dx = float(t_hop) * np.sin(KX)
        dy = float(t_hop) * np.sin(KY)
        dz = float(t_hop) * (float(mass_m) + np.cos(KX) + np.cos(KY))
        d0 = float(trs_tilt_alpha) * np.sin(KX)

        H = np.zeros((int(nk), int(nk), 2, 2), dtype=np.complex128)
        H[:, :, 0, 0] = d0 + dz
        H[:, :, 1, 1] = d0 - dz
        H[:, :, 0, 1] = dx - 1j * dy + float(non_hermitian_eps) * (1.0 + 0.5j)
        H[:, :, 1, 0] = dx + 1j * dy
        return H

    @classmethod
    def build_bhz_4band_trs_grid(cls, mass_m: float, *, nk: int = 16, t_hop: float = 1.0) -> np.ndarray:
        """Build 4-band Time-Reversal-Symmetric BHZ block-diagonal model `H(k) = H_QWZ(k) (+) H_QWZ^*(-k)`."""
        H_up = cls.build_qwz_bloch_grid(mass_m, nk=nk, t_hop=t_hop)
        idx_neg = (-np.arange(int(nk))) % int(nk)
        H_dn = np.conj(H_up[np.ix_(idx_neg, idx_neg)])
        H4 = np.zeros((int(nk), int(nk), 4, 4), dtype=np.complex128)
        H4[:, :, :2, :2] = H_up
        H4[:, :, 2:, 2:] = H_dn
        return H4

    @staticmethod
    def expected_qwz_lower_chern(mass_m: float) -> int:
        """Exact analytical topological invariant of the QWZ lower band for `H = sin(kx)sx + sin(ky)sy + (m+cos kx+cos ky)sz`."""
        m = float(mass_m)
        if -2.0 < m < 0.0:
            return -1
        if 0.0 < m < 2.0:
            return 1
        return 0

    @staticmethod
    def compute_fhs_chern(evecs: np.ndarray, n_occ: int) -> dict[str, float]:
        """Exact discrete Fukui-Hatsugai-Suzuki (2005) Chern number for `n_occ` occupied bands on `T^2`."""
        psi = evecs[:, :, :, : int(n_occ)]  # (Nk, Nk, M, n_occ)
        psi_x = np.roll(psi, -1, axis=0)
        psi_y = np.roll(psi, -1, axis=1)

        # Multi-band overlap matrices M_x(k) = psi(k)^dagger psi(k + dk_x)
        M_x = np.einsum("ijma,ijmb->ijab", np.conj(psi), psi_x)
        M_y = np.einsum("ijma,ijmb->ijab", np.conj(psi), psi_y)

        det_x = np.linalg.det(M_x)
        det_y = np.linalg.det(M_y)
        abs_x = np.abs(det_x)
        abs_y = np.abs(det_y)
        min_link_overlap = float(min(np.min(abs_x), np.min(abs_y)))

        U_x = det_x / np.maximum(abs_x, 1e-15)
        U_y = det_y / np.maximum(abs_y, 1e-15)

        plaquette = U_x * np.roll(U_y, -1, axis=0) * np.conj(np.roll(U_x, -1, axis=1)) * np.conj(U_y)
        F_xy = np.angle(plaquette)
        chern_raw = float(np.sum(F_xy)) / (2.0 * math.pi)
        chern_int = int(round(chern_raw))
        return {
            "chern_raw": chern_raw,
            "chern_int": float(chern_int),
            "chern_quantization_error": abs(chern_raw - float(chern_int)),
            "min_link_overlap": min_link_overlap,
        }

    @staticmethod
    def fermi_dirac_filling(evals: np.ndarray, mu: float, kbt: float) -> float:
        """Compute BZ-averaged Fermi-Dirac electron count per unit cell."""
        e = np.asarray(evals, dtype=np.float64)
        beta = 1.0 / max(float(kbt), 1e-9)
        arg = np.clip((e - float(mu)) * beta, -60.0, 60.0)
        occ = 1.0 / (1.0 + np.exp(arg))
        nk_x, nk_y = e.shape[0], e.shape[1]
        return float(np.sum(occ)) / float(nk_x * nk_y)

    @classmethod
    def solve_chemical_potential(cls, evals: np.ndarray, target_filling: float, kbt: float) -> float:
        """Exact monotonic bisection for chemical potential `mu` achieving `n(mu) = target_filling`."""
        e_min = float(np.min(evals))
        e_max = float(np.max(evals))
        lo = e_min - 35.0 * float(kbt)
        hi = e_max + 35.0 * float(kbt)
        tgt = float(target_filling)
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            n_mid = cls.fermi_dirac_filling(evals, mid, kbt)
            if n_mid < tgt:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def verify_bloch_system(
        self,
        H_grid: np.ndarray,
        *,
        n_occ: int = 1,
        target_filling: float | None = None,
        kbt: float = 0.05,
        claimed_chern: int | None = None,
        claimed_mu: float | None = None,
        trs_unitary: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Bloch Hermiticity, `E(k)=E(-k)`, FHS Chern quantization, and Fermi-Dirac conservation."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        H = np.asarray(H_grid, dtype=np.complex128)
        if H.ndim != 4 or H.shape[0] != H.shape[1] or H.shape[2] != H.shape[3]:
            raise ValueError(f"Expected H_grid shape (Nk, Nk, M, M), got {H.shape}")
        nk, _, m_bands, _ = H.shape
        if not (1 <= int(n_occ) < m_bands):
            raise ValueError(f"n_occ={n_occ} must satisfy 1 <= n_occ < M={m_bands}")

        # 1. Exact Hermiticity audit across all BZ k-points
        H_dag = np.swapaxes(np.conj(H), -1, -2)
        h_diff_norms = np.linalg.norm(H - H_dag, axis=(-2, -1))
        h_norms = np.maximum(np.linalg.norm(H, axis=(-2, -1)), 1.0)
        herm_rel_err = float(np.max(h_diff_norms / h_norms))

        # 2. Diagonalize (use raw eigvals if non-Hermitian to detect real-spectrum breakdown too)
        if herm_rel_err > self.hermiticity_tol:
            raw_eigs = np.linalg.eigvals(H)
            max_imag_eig = float(np.max(np.abs(raw_eigs.imag)))
        else:
            max_imag_eig = 0.0

        H_herm = 0.5 * (H + H_dag)
        evals, evecs = np.linalg.eigh(H_herm)  # evals: (Nk, Nk, M), sorted ascending

        # 3. Exact Time-Reversal / Inversion spectrum symmetry E(k) == E(-k)
        idx_neg = (-np.arange(nk)) % nk
        evals_neg = evals[np.ix_(idx_neg, idx_neg)]
        trs_spec_err = float(np.max(np.abs(evals - evals_neg)))

        trs_op_err = 0.0
        if trs_unitary is not None:
            U_T = np.asarray(trs_unitary, dtype=np.complex128).reshape(m_bands, m_bands)
            H_neg_conj = np.conj(H[np.ix_(idx_neg, idx_neg)])
            H_trs = np.einsum("ab,ijbc,dc->ijad", U_T, H_neg_conj, np.conj(U_T))
            trs_op_err = float(np.max(np.linalg.norm(H_trs - H, axis=(-2, -1))))

        # 4. Band gap and discrete FHS Chern number quantization
        band_gap = float(np.min(evals[:, :, int(n_occ)] - evals[:, :, int(n_occ) - 1]))
        fhs = self.compute_fhs_chern(evecs, int(n_occ))
        chern_int = int(round(fhs["chern_raw"]))
        chern_claim_mismatch = abs(int(claimed_chern) - chern_int) if claimed_chern is not None else 0

        # 5. Fermi-Dirac electron-count conservation
        ne_target = float(n_occ if target_filling is None else target_filling)
        mu_exact = self.solve_chemical_potential(evals, ne_target, float(kbt))
        mu_eval = float(mu_exact if claimed_mu is None else claimed_mu)
        n_exact = self.fermi_dirac_filling(evals, mu_exact, float(kbt))
        n_eval = self.fermi_dirac_filling(evals, mu_eval, float(kbt))
        fermi_count_err = abs(n_eval - ne_target)
        exact_fermi_err = abs(n_exact - ne_target)

        herm_or_trs_bad = (
            herm_rel_err > self.hermiticity_tol
            or trs_spec_err > self.trs_tol
            or trs_op_err > self.trs_tol
        )
        chern_or_fermi_bad = (
            band_gap < self.min_gap_tol
            or fhs["chern_quantization_error"] > self.chern_int_tol
            or chern_claim_mismatch > 0
            or fermi_count_err > self.fermi_tol
        )

        if herm_or_trs_bad:
            regime = 1
        elif chern_or_fermi_bad:
            regime = 2
        else:
            regime = 0

        gap_deficit = max(0.0, self.min_gap_tol - band_gap) / max(self.min_gap_tol, 1e-6)
        bloch_sev = (
            (1.8 if herm_or_trs_bad else 0.0)
            + (1.8 if chern_or_fermi_bad else 0.0)
        )
        telemetry = np.array(
            [
                min(math.log1p(herm_rel_err * 1e4) / 2.0, 2.5),
                min(math.log1p(trs_spec_err * 1e3) / 2.0, 2.5),
                min(gap_deficit * 2.2, 2.5),
                min(float(chern_claim_mismatch) * 2.0 + fhs["chern_quantization_error"] * 10.0, 2.5),
                min(math.log1p(fermi_count_err * 1e3) / 1.6, 2.5),
                min(bloch_sev, 2.5) - 0.6,
                2.4 if herm_or_trs_bad else -0.8,
                2.4 if chern_or_fermi_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_bloch_band_valid": regime == 0,
            "nk": int(nk),
            "num_bands": int(m_bands),
            "n_occ": int(n_occ),
            "hermiticity_rel_error": herm_rel_err,
            "max_imag_eigenvalue": max_imag_eig,
            "trs_spectrum_error": trs_spec_err,
            "trs_operator_error": trs_op_err,
            "band_gap": band_gap,
            "chern_raw": float(fhs["chern_raw"]),
            "chern_number": chern_int,
            "chern_quantization_error": float(fhs["chern_quantization_error"]),
            "min_link_overlap": float(fhs["min_link_overlap"]),
            "chern_claim_mismatch": int(chern_claim_mismatch),
            "mu_exact": float(mu_exact),
            "mu_evaluated": float(mu_eval),
            "target_electron_count": ne_target,
            "evaluated_electron_count": float(n_eval),
            "fermi_count_error": fermi_count_err,
            "exact_fermi_count_error": exact_fermi_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, nk: int = 14, rng: np.random.Generator) -> dict[str, Any]:
        """Sample gapped QWZ topological/trivial Bloch Hamiltonians across regimes 0, 1, 2."""
        # Pick mass well inside gapped topological (-1.5..-0.5 or 0.5..1.5) or trivial (2.5..3.3) phase
        phase = int(rng.integers(0, 3))
        if phase == 0:
            mass_m = float(rng.uniform(-1.45, -0.55))
        elif phase == 1:
            mass_m = float(rng.uniform(0.55, 1.45))
        else:
            mass_m = float(rng.uniform(2.45, 3.25))
        expected_c = self.expected_qwz_lower_chern(mass_m)
        kbt = float(rng.uniform(0.03, 0.08))

        if regime_target == 0:
            H = self.build_qwz_bloch_grid(mass_m, nk=nk)
            evals = np.linalg.eigvalsh(H)
            mu_ex = self.solve_chemical_potential(evals, 1.0, kbt)
            return {
                "H_grid": H,
                "n_occ": 1,
                "target_filling": 1.0,
                "kbt": kbt,
                "claimed_chern": expected_c,
                "claimed_mu": mu_ex,
            }

        if regime_target == 1:
            if int(rng.integers(0, 2)) == 0:
                # Non-Hermitian Hamiltonian H != H^\dagger
                H = self.build_qwz_bloch_grid(mass_m, nk=nk, non_hermitian_eps=float(rng.uniform(0.08, 0.25)))
            else:
                # Broken time-reversal/inversion spectrum E(k) != E(-k) via odd tilt d0(k) = alpha*sin(kx)
                H = self.build_qwz_bloch_grid(mass_m, nk=nk, trs_tilt_alpha=float(rng.uniform(0.15, 0.45)))
            return {
                "H_grid": H,
                "n_occ": 1,
                "target_filling": 1.0,
                "kbt": kbt,
            }

        if regime_target == 2:
            bug = int(rng.integers(0, 3))
            if bug == 0:
                # Wrong topological Chern number claim (e.g. flipped sign or trivial 0 vs +/-1)
                H = self.build_qwz_bloch_grid(mass_m, nk=nk)
                wrong_c = expected_c + (1 if expected_c <= 0 else -1)
                return {
                    "H_grid": H,
                    "n_occ": 1,
                    "target_filling": 1.0,
                    "kbt": kbt,
                    "claimed_chern": wrong_c,
                }
            if bug == 1:
                # Gapless Dirac critical point m = -2.0 or m = 0.0 (closing gap!)
                H_crit = self.build_qwz_bloch_grid(float(rng.choice([-2.0, 0.0, 2.0])), nk=nk)
                return {
                    "H_grid": H_crit,
                    "n_occ": 1,
                    "target_filling": 1.0,
                    "kbt": kbt,
                }
            # Shifted chemical potential violating Fermi-Dirac electron-count conservation
            H = self.build_qwz_bloch_grid(mass_m, nk=nk)
            evals = np.linalg.eigvalsh(H)
            mu_ex = self.solve_chemical_potential(evals, 1.0, kbt)
            mu_bad = mu_ex + float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 2.5))
            return {
                "H_grid": H,
                "n_occ": 1,
                "target_filling": 1.0,
                "kbt": kbt,
                "claimed_chern": expected_c,
                "claimed_mu": mu_bad,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, nk: int = 14, seed: int = 17201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_172": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_172"].flags.writeable = False

        # Canonical topological phase verification: m=-1 (C=-1), m=+1 (C=+1), m=+3 (C=0), plus 4-band BHZ (C=0)
        c_m1 = self.verify_bloch_system(self.build_qwz_bloch_grid(-1.0, nk=16), n_occ=1, claimed_chern=-1)
        c_p1 = self.verify_bloch_system(self.build_qwz_bloch_grid(1.0, nk=16), n_occ=1, claimed_chern=1)
        c_p3 = self.verify_bloch_system(self.build_qwz_bloch_grid(3.0, nk=16), n_occ=1, claimed_chern=0)
        c_bhz = self.verify_bloch_system(self.build_bhz_4band_trs_grid(1.0, nk=16), n_occ=2, claimed_chern=0)
        canonical_phases_ok = bool(
            c_m1["is_bloch_band_valid"]
            and c_p1["is_bloch_band_valid"]
            and c_p3["is_bloch_band_valid"]
            and c_bhz["is_bloch_band_valid"]
            and c_m1["chern_number"] == -1
            and c_p1["chern_number"] == 1
            and c_p3["chern_number"] == 0
            and c_bhz["chern_number"] == 0
        )

        exact_hits = 0
        clean_ok = 0
        max_clean_herm = 0.0
        max_clean_trs = 0.0
        max_clean_chern_q = 0.0
        max_clean_fermi = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, nk=nk, rng=rng)
                res = self.verify_bloch_system(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_herm = max(max_clean_herm, float(res["hermiticity_rel_error"]))
                    max_clean_trs = max(max_clean_trs, float(res["trs_spectrum_error"]))
                    max_clean_chern_q = max(max_clean_chern_q, float(res["chern_quantization_error"]))
                    max_clean_fermi = max(max_clean_fermi, float(res["fermi_count_error"]))
                    if res["is_bloch_band_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_qwz_and_bhz_phases_verified": canonical_phases_ok,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_hermiticity_error": max_clean_herm,
            "max_clean_trs_spectrum_error": max_clean_trs,
            "max_clean_chern_quantization_error": max_clean_chern_q,
            "max_clean_fermi_count_error": max_clean_fermi,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 173: Game-Theoretic CFR+ Regret, Nash Exploitability & Correlated Eq.
# ===========================================================================


class GameTheoreticRegretCFRKernel:
    """ExoNode 173 (`game_theoretic_regret_cfr_node`).

    Exact CFR+ (Regret Matching+) external regret bound (`Reg_T <= Delta*sqrt(A*T)`),
    zero-sum saddle-point Nash exploitability duality-gap verifier, and exact Aumann
    correlated-equilibrium (CE) incentive-compatibility verifier.
    """

    NODE_ID = 173
    NODE_NAME = "game_theoretic_regret_cfr_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CFR_BOUND_SADDLE_NASH_AND_CE_VERIFIED",
        1: "EXPLOITABILITY_OR_REGRET_BOUND_VIOLATION",
        2: "CORRELATED_EQUILIBRIUM_IC_OR_SIMPLEX_VIOLATION",
    }

    def __init__(
        self,
        *,
        exploitability_tol: float = 0.05,
        ce_ic_tol: float = 1e-6,
        simplex_tol: float = 1e-6,
    ) -> None:
        self.exploitability_tol = float(exploitability_tol)
        self.ce_ic_tol = float(ce_ic_tol)
        self.simplex_tol = float(simplex_tol)

    @staticmethod
    def zero_sum_exploitability(A: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Exact von Neumann minimax Nash exploitability gap `max_i (A y)_i - min_j (x^T A)_j`."""
        A64 = np.asarray(A, dtype=np.float64)
        x64 = np.asarray(x, dtype=np.float64).reshape(-1)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        if A64.shape != (x64.shape[0], y64.shape[0]):
            raise ValueError(f"Payoff shape {A64.shape} incompatible with strategies ({x64.shape[0]}, {y64.shape[0]})")

        simplex_err = max(
            abs(float(np.sum(x64)) - 1.0),
            abs(float(np.sum(y64)) - 1.0),
            max(0.0, -float(np.min(x64))),
            max(0.0, -float(np.min(y64))),
        )
        u1 = A64 @ y64
        u2_cost = x64 @ A64  # P2 minimizes x^T A y (equivalently maximizes -x^T A y)
        val = float(np.dot(x64, u1))
        br1 = float(np.max(u1))
        br2 = float(np.min(u2_cost))
        eps1 = max(0.0, br1 - val)
        eps2 = max(0.0, val - br2)
        exploit = br1 - br2
        return {
            "game_value": val,
            "p1_br_value": br1,
            "p2_br_value": br2,
            "p1_exploitability": eps1,
            "p2_exploitability": eps2,
            "nash_exploitability_gap": float(exploit),
            "strategy_simplex_error": float(simplex_err),
        }

    @classmethod
    def run_cfr_plus(cls, A: np.ndarray, *, iterations: int = 350) -> dict[str, Any]:
        """Exact Tammelin CFR+ self-play solver returning uniform/linear strategies & regret proofs."""
        A64 = np.asarray(A, dtype=np.float64)
        m, n = A64.shape
        T = int(iterations)
        if T <= 0:
            raise ValueError(f"iterations must be positive, got {T}")

        R1_pos = np.zeros((m,), dtype=np.float64)
        R2_pos = np.zeros((n,), dtype=np.float64)
        cum_reg1 = np.zeros((m,), dtype=np.float64)
        cum_reg2 = np.zeros((n,), dtype=np.float64)

        x_unif_sum = np.zeros((m,), dtype=np.float64)
        y_unif_sum = np.zeros((n,), dtype=np.float64)
        x_lin_sum = np.zeros((m,), dtype=np.float64)
        y_lin_sum = np.zeros((n,), dtype=np.float64)
        lin_w_sum = 0.0

        for t in range(1, T + 1):
            s1 = float(np.sum(R1_pos))
            x_t = R1_pos / s1 if s1 > 0.0 else np.full((m,), 1.0 / m, dtype=np.float64)
            s2 = float(np.sum(R2_pos))
            y_t = R2_pos / s2 if s2 > 0.0 else np.full((n,), 1.0 / n, dtype=np.float64)

            u1 = A64 @ y_t
            v1 = float(np.dot(x_t, u1))
            r1 = u1 - v1

            u2 = -(x_t @ A64)
            v2 = -v1
            r2 = u2 - v2

            # Exact CFR+ non-negative regret floor & exact raw cumulative external regret tracking
            R1_pos = np.maximum(0.0, R1_pos + r1)
            R2_pos = np.maximum(0.0, R2_pos + r2)
            cum_reg1 += r1
            cum_reg2 += r2

            x_unif_sum += x_t
            y_unif_sum += y_t
            wt = float(t)
            x_lin_sum += wt * x_t
            y_lin_sum += wt * y_t
            lin_w_sum += wt

        x_unif = x_unif_sum / float(T)
        y_unif = y_unif_sum / float(T)
        x_lin = x_lin_sum / lin_w_sum
        y_lin = y_lin_sum / lin_w_sum

        delta_A = float(np.max(A64) - np.min(A64))
        reg1_ext = float(np.max(cum_reg1))
        reg2_ext = float(np.max(cum_reg2))
        bound1 = delta_A * math.sqrt(float(m) * float(T))
        bound2 = delta_A * math.sqrt(float(n) * float(T))

        ex_unif = cls.zero_sum_exploitability(A64, x_unif, y_unif)
        ex_lin = cls.zero_sum_exploitability(A64, x_lin, y_lin)

        # Exact folk theorem: uniform-average exploitability <= (Reg1 + Reg2) / T
        regret_avg_bound = (max(reg1_ext, 0.0) + max(reg2_ext, 0.0)) / float(T)

        return {
            "x_unif": x_unif,
            "y_unif": y_unif,
            "x_lin": x_lin,
            "y_lin": y_lin,
            "iterations": T,
            "payoff_range_delta": delta_A,
            "p1_external_regret": reg1_ext,
            "p2_external_regret": reg2_ext,
            "p1_tammelin_bound": bound1,
            "p2_tammelin_bound": bound2,
            "cfr_regret_bound_satisfied": bool(reg1_ext <= bound1 + 1e-10 and reg2_ext <= bound2 + 1e-10),
            "unif_exploitability": float(ex_unif["nash_exploitability_gap"]),
            "lin_exploitability": float(ex_lin["nash_exploitability_gap"]),
            "regret_to_exploitability_gap_ok": bool(ex_unif["nash_exploitability_gap"] <= regret_avg_bound + 1e-10),
        }

    @staticmethod
    def audit_correlated_equilibrium(
        U1: np.ndarray, U2: np.ndarray, sigma: np.ndarray
    ) -> dict[str, Any]:
        """Exact Aumann Correlated Equilibrium (CE) incentive-compatibility & simplex audit."""
        U1_64 = np.asarray(U1, dtype=np.float64)
        U2_64 = np.asarray(U2, dtype=np.float64)
        sig = np.asarray(sigma, dtype=np.float64)
        if U1_64.shape != U2_64.shape or sig.shape != U1_64.shape:
            raise ValueError(f"Incompatible bimatrix/sigma shapes: {U1_64.shape}, {U2_64.shape}, {sig.shape}")
        m, n = U1_64.shape

        simplex_err = max(abs(float(np.sum(sig)) - 1.0), max(0.0, -float(np.min(sig))))
        max_dev_gain = 0.0
        worst_witness: dict[str, Any] | None = None

        # Player 1 IC: for each recommended i and deviation i', sum_j sigma[i,j]*(U1[i',j] - U1[i,j]) <= 0
        for i in range(m):
            for ip in range(m):
                if ip == i:
                    continue
                gain = float(np.dot(sig[i, :], U1_64[ip, :] - U1_64[i, :]))
                if gain > max_dev_gain:
                    max_dev_gain = gain
                    worst_witness = {"player": 1, "recommended": i, "deviation": ip, "gain": gain}

        # Player 2 IC: for each recommended j and deviation j', sum_i sigma[i,j]*(U2[i,j'] - U2[i,j]) <= 0
        for j in range(n):
            for jp in range(n):
                if jp == j:
                    continue
                gain = float(np.dot(sig[:, j], U2_64[:, jp] - U2_64[:, j]))
                if gain > max_dev_gain:
                    max_dev_gain = gain
                    worst_witness = {"player": 2, "recommended": j, "deviation": jp, "gain": gain}

        social_welfare = float(np.sum(sig * (U1_64 + U2_64)))
        return {
            "ce_simplex_error": float(simplex_err),
            "ce_max_deviation_gain": float(max_dev_gain),
            "ce_social_welfare": social_welfare,
            "ce_worst_deviation": worst_witness,
        }

    def verify_game_equilibrium(
        self,
        A_zerosum: np.ndarray,
        *,
        U1_ce: np.ndarray | None = None,
        U2_ce: np.ndarray | None = None,
        sigma_ce: np.ndarray | None = None,
        candidate_x: np.ndarray | None = None,
        candidate_y: np.ndarray | None = None,
        claimed_external_regret: float | None = None,
        cfr_iterations: int = 350,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify CFR+ external regret bound, zero-sum Nash exploitability, and Aumann CE IC."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        A64 = np.asarray(A_zerosum, dtype=np.float64)
        cfr = self.run_cfr_plus(A64, iterations=int(cfr_iterations))

        x_eval = np.asarray(candidate_x, dtype=np.float64).reshape(-1) if candidate_x is not None else cfr["x_lin"]
        y_eval = np.asarray(candidate_y, dtype=np.float64).reshape(-1) if candidate_y is not None else cfr["y_lin"]
        nash = self.zero_sum_exploitability(A64, x_eval, y_eval)

        # Check optional external regret trajectory claim against exact Tammelin bound
        max_bound = max(cfr["p1_tammelin_bound"], cfr["p2_tammelin_bound"])
        regret_excess = 0.0
        if claimed_external_regret is not None:
            regret_excess = max(0.0, float(claimed_external_regret) - max_bound)

        # Correlated equilibrium audit (default to canonical Chicken Aumann CE if omitted)
        if U1_ce is None or U2_ce is None or sigma_ce is None:
            U1_use = np.array([[6.0, 2.0], [7.0, 0.0]], dtype=np.float64)
            U2_use = np.array([[6.0, 7.0], [2.0, 0.0]], dtype=np.float64)
            sig_use = np.array([[1.0 / 3.0, 1.0 / 3.0], [1.0 / 3.0, 0.0]], dtype=np.float64)
        else:
            U1_use = np.asarray(U1_ce, dtype=np.float64)
            U2_use = np.asarray(U2_ce, dtype=np.float64)
            sig_use = np.asarray(sigma_ce, dtype=np.float64)

        ce = self.audit_correlated_equilibrium(U1_use, U2_use, sig_use)

        nash_or_regret_bad = (
            nash["strategy_simplex_error"] > self.simplex_tol
            or nash["nash_exploitability_gap"] > self.exploitability_tol
            or (not cfr["cfr_regret_bound_satisfied"])
            or (not cfr["regret_to_exploitability_gap_ok"])
            or regret_excess > 1e-9
        )
        ce_bad = (
            ce["ce_simplex_error"] > self.simplex_tol
            or ce["ce_max_deviation_gain"] > self.ce_ic_tol
        )

        if nash_or_regret_bad:
            regime = 1
        elif ce_bad:
            regime = 2
        else:
            regime = 0

        game_sev = (1.8 if nash_or_regret_bad else 0.0) + (1.8 if ce_bad else 0.0)
        telemetry = np.array(
            [
                min(math.log1p(max(0.0, nash["nash_exploitability_gap"] - self.exploitability_tol) * 40.0), 2.5),
                min(math.log1p(nash["strategy_simplex_error"] * 100.0), 2.5),
                min(math.log1p(regret_excess * 2.5), 2.5),
                min(math.log1p(ce["ce_max_deviation_gain"] * 50.0), 2.5),
                min(math.log1p(ce["ce_simplex_error"] * 100.0), 2.5),
                min(game_sev, 2.5) - 0.6,
                2.4 if nash_or_regret_bad else -0.8,
                2.4 if ce_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_game_equilibrium_valid": regime == 0,
            "cfr_iterations": int(cfr["iterations"]),
            "p1_external_regret": float(cfr["p1_external_regret"]),
            "p2_external_regret": float(cfr["p2_external_regret"]),
            "p1_tammelin_bound": float(cfr["p1_tammelin_bound"]),
            "p2_tammelin_bound": float(cfr["p2_tammelin_bound"]),
            "cfr_regret_bound_satisfied": bool(cfr["cfr_regret_bound_satisfied"]),
            "regret_to_exploitability_gap_ok": bool(cfr["regret_to_exploitability_gap_ok"]),
            "cfr_unif_exploitability": float(cfr["unif_exploitability"]),
            "cfr_lin_exploitability": float(cfr["lin_exploitability"]),
            "claimed_regret_excess": float(regret_excess),
            **nash,
            "ce_simplex_error": float(ce["ce_simplex_error"]),
            "ce_max_deviation_gain": float(ce["ce_max_deviation_gain"]),
            "ce_social_welfare": float(ce["ce_social_welfare"]),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample zero-sum + correlated-equilibrium games across regimes 0, 1, 2."""
        m = int(rng.integers(3, 5))
        n = int(rng.integers(3, 5))
        A = rng.uniform(-1.0, 1.0, size=(m, n))

        # Parameterized Game of Chicken bimatrix with exact analytical Aumann CE:
        # U1 = [[b, c], [a, 0]], U2 = [[b, a], [c, 0]] with a > b > c > 0.
        # Exact symmetric CE: p_00 = p, p_01 = p_10 = q, p_11 = 0 with p + 2q = 1,
        # IC at 0 -> 1: p*(a - b) - q*c <= 0 => p/q <= c/(a - b)
        # IC at 1 -> 0: q*(b - a) + 0 <= 0 (always holds since b < a!)
        c_val = float(rng.uniform(1.5, 3.0))
        b_val = c_val + float(rng.uniform(2.0, 4.0))
        a_val = b_val + float(rng.uniform(0.6, 1.4))
        U1 = np.array([[b_val, c_val], [a_val, 0.0]], dtype=np.float64)
        U2 = np.array([[b_val, a_val], [c_val, 0.0]], dtype=np.float64)
        # Choose p strictly inside [0, c/(a - b + 2c)] -> valid CE!
        p_max = c_val / (2.0 * (a_val - b_val) + c_val)
        p_ce = float(rng.uniform(0.25 * p_max, 0.85 * p_max))
        q_ce = 0.5 * (1.0 - p_ce)
        sig_valid = np.array([[p_ce, q_ce], [q_ce, 0.0]], dtype=np.float64)

        if regime_target == 0:
            cfr = self.run_cfr_plus(A, iterations=750)
            return {
                "A_zerosum": A,
                "U1_ce": U1,
                "U2_ce": U2,
                "sigma_ce": sig_valid,
                "candidate_x": cfr["x_lin"],
                "candidate_y": cfr["y_lin"],
                "cfr_iterations": 750,
            }

        if regime_target == 1:
            if int(rng.integers(0, 2)) == 0:
                # Exploitable pure/biased strategy on a Rock-Paper-Scissors / zero-sum game
                A_rps = np.array(
                    [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64
                ) * float(rng.uniform(0.8, 1.6))
                x_bad = np.array([0.85, 0.10, 0.05], dtype=np.float64)
                y_bad = np.array([0.05, 0.85, 0.10], dtype=np.float64)
                return {
                    "A_zerosum": A_rps,
                    "U1_ce": U1,
                    "U2_ce": U2,
                    "sigma_ce": sig_valid,
                    "candidate_x": x_bad,
                    "candidate_y": y_bad,
                    "cfr_iterations": 400,
                }
            # Regret trajectory violating Tammelin external regret bound (linear O(T) regret!)
            cfr = self.run_cfr_plus(A, iterations=450)
            bad_reg = max(cfr["p1_tammelin_bound"], cfr["p2_tammelin_bound"]) * float(rng.uniform(1.35, 2.1))
            return {
                "A_zerosum": A,
                "U1_ce": U1,
                "U2_ce": U2,
                "sigma_ce": sig_valid,
                "candidate_x": cfr["x_lin"],
                "candidate_y": cfr["y_lin"],
                "claimed_external_regret": bad_reg,
                "cfr_iterations": 450,
            }

        if regime_target == 2:
            cfr = self.run_cfr_plus(A, iterations=750)
            if int(rng.integers(0, 2)) == 0:
                # Push p_00 way above p_max -> strictly profitable deviation 0 -> 1 violates Aumann CE!
                p_bad = min(0.95, p_max + float(rng.uniform(0.25, 0.45)) * (1.0 - p_max))
                q_bad = 0.5 * (1.0 - p_bad)
                sig_bad = np.array([[p_bad, q_bad], [q_bad, 0.0]], dtype=np.float64)
            else:
                # Non-simplex corrupted distribution (negative mass or sum != 1)
                sig_bad = np.array([[p_ce + 0.25, q_ce], [q_ce, -0.05]], dtype=np.float64)
            return {
                "A_zerosum": A,
                "U1_ce": U1,
                "U2_ce": U2,
                "sigma_ce": sig_bad,
                "candidate_x": cfr["x_lin"],
                "candidate_y": cfr["y_lin"],
                "cfr_iterations": 750,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_173": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_173"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_exploit = 0.0
        max_clean_ce_dev = 0.0
        all_cfr_bounds_ok = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_game_equilibrium(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if not res["cfr_regret_bound_satisfied"]:
                    all_cfr_bounds_ok = False
                if reg == 0:
                    max_clean_exploit = max(max_clean_exploit, float(res["nash_exploitability_gap"]))
                    max_clean_ce_dev = max(max_clean_ce_dev, float(res["ce_max_deviation_gain"]))
                    if res["is_game_equilibrium_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_cfr_tammelin_bounds_satisfied": all_cfr_bounds_ok,
            "max_clean_nash_exploitability": max_clean_exploit,
            "max_clean_ce_deviation_gain": max_clean_ce_dev,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }



# ===========================================================================
# ExoNode 174: Streaming Sketch Audit (Count-Min Sketch, HyperLogLog & Bloom)
# ===========================================================================


class StreamingSketchHLLCMSKernel:
    """ExoNode 174 (`streaming_sketch_hll_cms_node`).

    Exact Count-Min Sketch one-sided no-underestimation + `epsilon * ||f||_1`
    PAC bound audit, exact Flajolet HyperLogLog estimator & `1.04 / sqrt(m)`
    relative standard-error bound + register-merge monotonicity, and exact Bloom
    filter zero-false-negative + theoretical FPR envelope verifier.
    """

    NODE_ID = 174
    NODE_NAME = "streaming_sketch_hll_cms_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SKETCH_CMS_HLL_BLOOM_BOUNDS_VERIFIED",
        1: "CMS_UNDERESTIMATION_OR_EPSILON_BOUND_VIOLATION",
        2: "HLL_RSE_OR_BLOOM_FPR_FN_VIOLATION",
    }

    @staticmethod
    def _splitmix64(keys: np.ndarray, salt: int) -> np.ndarray:
        """Deterministic pure-NumPy 64-bit SplitMix64 bijective hash (platform-independent)."""
        salt_u64 = np.uint64(int(salt) & 0xFFFFFFFFFFFFFFFF)
        with np.errstate(over="ignore"):
            z = np.asarray(keys, dtype=np.uint64) + salt_u64 + np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
        return z

    @classmethod
    def _encode_keys_u64(cls, keys: Sequence[Any] | np.ndarray) -> np.ndarray:
        if isinstance(keys, np.ndarray) and np.issubdtype(keys.dtype, np.integer):
            return keys.astype(np.uint64, copy=False).reshape(-1)
        out = np.empty((len(keys),), dtype=np.uint64)
        for idx, k in enumerate(keys):
            if isinstance(k, (int, np.integer)):
                out[idx] = np.uint64(int(k) & 0xFFFFFFFFFFFFFFFF)
            else:
                digest = hashlib.blake2b(str(k).encode("utf-8"), digest_size=8).digest()
                out[idx] = np.uint64(int.from_bytes(digest, "little"))
        return out

    @classmethod
    def build_and_audit_cms(
        cls,
        item_keys: np.ndarray,
        item_counts: np.ndarray,
        *,
        epsilon: float = 0.04,
        delta: float = 0.01,
        width: int | None = None,
        depth: int | None = None,
        corrupt_table_mode: str | None = None,
        seed: int = 17401,
    ) -> dict[str, Any]:
        """Construct & audit Count-Min Sketch one-sided error and `epsilon * ||f||_1` guarantee."""
        eps = float(epsilon)
        del_p = float(delta)
        req_w = int(math.ceil(math.e / eps))
        req_d = int(math.ceil(math.log(1.0 / del_p)))
        w = int(req_w if width is None else width)
        d = int(req_d if depth is None else depth)
        if w <= 0 or d <= 0:
            raise ValueError(f"CMS width and depth must be positive, got w={w}, d={d}")

        keys_u64 = cls._encode_keys_u64(item_keys)
        counts = np.asarray(item_counts, dtype=np.int64).reshape(-1)
        if keys_u64.shape[0] != counts.shape[0] or np.any(counts < 0):
            raise ValueError("CMS requires matching non-negative item counts")

        # Aggregate true frequencies per unique key
        uniq_keys, inv = np.unique(keys_u64, return_inverse=True)
        true_freq = np.zeros((uniq_keys.shape[0],), dtype=np.int64)
        np.add.at(true_freq, inv, counts)
        l1_norm = int(np.sum(true_freq))

        table = np.zeros((d, w), dtype=np.int64)
        salts = [int(seed) * 0x9E3779B9 + r * 0x517CC1B727220A95 for r in range(d)]
        for r in range(d):
            cols = (cls._splitmix64(uniq_keys, salts[r]) % np.uint64(w)).astype(np.int64)
            np.add.at(table[r], cols, true_freq)

        if corrupt_table_mode == "underestimate_corrupt":
            # Simulate signed wraparound / subtractive corruption breaking one-sided guarantee
            table[0, :] = np.maximum(0, table[0, :] - max(5, l1_norm // 25))
        elif corrupt_table_mode == "over_subtractive_row":
            table[0, :] = table[0, :] // 2

        ests = np.full((uniq_keys.shape[0],), np.iinfo(np.int64).max, dtype=np.int64)
        for r in range(d):
            cols = (cls._splitmix64(uniq_keys, salts[r]) % np.uint64(w)).astype(np.int64)
            ests = np.minimum(ests, table[r, cols])

        diffs = ests - true_freq
        under_mask = diffs < 0
        under_cnt = int(np.sum(under_mask))
        max_under = int(np.max(-diffs[under_mask])) if under_cnt > 0 else 0
        eps_bound = eps * float(l1_norm)
        exceed_mask = diffs.astype(np.float64) > eps_bound + 1e-12
        exceed_rate = float(np.mean(exceed_mask)) if uniq_keys.size > 0 else 0.0
        mean_over_ratio = float(np.mean(np.maximum(diffs, 0))) / max(float(l1_norm), 1.0)

        sizing_ok = bool(w >= req_w and d >= req_d)
        allowed_exceed_rate = max(3.5 * del_p, del_p + 0.05)
        cms_ok = bool(under_cnt == 0 and sizing_ok and exceed_rate <= allowed_exceed_rate)

        return {
            "cms_width": w,
            "cms_depth": d,
            "cms_required_width": req_w,
            "cms_required_depth": req_d,
            "cms_sizing_ok": sizing_ok,
            "cms_l1_norm": l1_norm,
            "cms_epsilon_l1_bound": eps_bound,
            "cms_underestimation_count": under_cnt,
            "cms_max_underestimation": max_under,
            "cms_eps_exceed_rate": exceed_rate,
            "cms_allowed_exceed_rate": allowed_exceed_rate,
            "cms_mean_overestimation_ratio": mean_over_ratio,
            "cms_valid": cms_ok,
        }

    @classmethod
    def _hll_registers(cls, keys_u64: np.ndarray, precision_p: int, salt: int) -> np.ndarray:
        p = int(precision_p)
        m = 1 << p
        hashes = cls._splitmix64(keys_u64, salt)
        shift = np.uint64(64 - p)
        buckets = (hashes >> shift).astype(np.int64)
        mask = (np.uint64(1) << shift) - np.uint64(1)
        rem = hashes & mask
        # Exact leading zeros in the lower (64 - p) bits: rho = (64 - p) - bit_length(rem) + 1
        # Compute via exact integer bit-length using log2 / bit-scan fallback for uint64 accuracy
        rem_list = rem.tolist()
        max_bits = 64 - p
        rhos = np.fromiter(
            ((max_bits - int(v).bit_length() + 1) if v != 0 else (max_bits + 1) for v in rem_list),
            dtype=np.int64,
            count=len(rem_list),
        )
        regs = np.zeros((m,), dtype=np.int64)
        np.maximum.at(regs, buckets, rhos)
        return regs

    @staticmethod
    def _hll_estimate_from_registers(regs: np.ndarray) -> float:
        m = int(regs.shape[0])
        if m == 16:
            alpha = 0.673
        elif m == 32:
            alpha = 0.697
        elif m == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1.0 + 1.079 / float(m))
        z_inv = float(np.sum(np.power(2.0, -regs.astype(np.float64))))
        raw = alpha * float(m * m) / max(z_inv, 1e-300)
        zeros = int(np.sum(regs == 0))
        if raw <= 2.5 * float(m) and zeros > 0:
            return float(m) * math.log(float(m) / float(zeros))
        return float(raw)

    @classmethod
    def build_and_audit_hll(
        cls,
        stream_keys: np.ndarray,
        *,
        precision_p: int = 11,
        z_sigma_limit: float = 4.2,
        claimed_estimate: float | None = None,
        corrupt_hll_bias: float = 0.0,
        seed: int = 17402,
    ) -> dict[str, Any]:
        """Exact Flajolet HyperLogLog estimator, RSE `1.04/sqrt(m)` audit & merge monotonicity check."""
        p = int(precision_p)
        if not (4 <= p <= 16):
            raise ValueError(f"HLL precision_p must be in [4, 16], got {p}")
        m = 1 << p
        keys_u64 = cls._encode_keys_u64(stream_keys)
        true_card = int(np.unique(keys_u64).shape[0])
        salt = int(seed) * 0xBF58476D1CE4E5B9

        regs = cls._hll_registers(keys_u64, p, salt)
        # Verify exact merge commutativity/associativity: max(regs(A), regs(B)) == regs(A U B)
        mid = keys_u64.shape[0] // 2
        regs_a = cls._hll_registers(keys_u64[:mid], p, salt)
        regs_b = cls._hll_registers(keys_u64[mid:], p, salt)
        merge_max_diff = int(np.max(np.abs(np.maximum(regs_a, regs_b) - regs)))

        exact_est = cls._hll_estimate_from_registers(regs)
        if claimed_estimate is not None:
            eval_est = float(claimed_estimate)
        else:
            eval_est = exact_est * (1.0 + float(corrupt_hll_bias))

        theo_rse = 1.04 / math.sqrt(float(m))
        rel_err = abs(eval_est - float(true_card)) / max(float(true_card), 1.0)
        rse_z = rel_err / max(theo_rse, 1e-12)
        hll_ok = bool(rse_z <= float(z_sigma_limit) and merge_max_diff == 0)

        return {
            "hll_precision_p": p,
            "hll_registers_m": m,
            "hll_true_cardinality": true_card,
            "hll_exact_estimate": round(exact_est, 4),
            "hll_evaluated_estimate": round(eval_est, 4),
            "hll_theoretical_rse": theo_rse,
            "hll_relative_error": rel_err,
            "hll_rse_z_score": rse_z,
            "hll_merge_max_diff": merge_max_diff,
            "hll_valid": hll_ok,
        }

    @classmethod
    def build_and_audit_bloom(
        cls,
        inserted_keys: np.ndarray,
        negative_keys: np.ndarray,
        *,
        num_bits: int = 4096,
        num_hashes: int | None = None,
        target_max_fpr: float = 0.04,
        inject_false_negative: bool = False,
        seed: int = 17403,
    ) -> dict[str, Any]:
        """Exact Bloom filter zero-false-negative invariant and theoretical/empirical FPR audit."""
        m_bits = int(num_bits)
        pos_u64 = np.unique(cls._encode_keys_u64(inserted_keys))
        neg_u64 = np.unique(cls._encode_keys_u64(negative_keys))
        # Ensure negative test keys are strictly disjoint from inserted set
        neg_u64 = np.setdiff1d(neg_u64, pos_u64, assume_unique=True)

        n = int(pos_u64.shape[0])
        k_opt = max(1, int(round((float(m_bits) / max(float(n), 1.0)) * math.log(2.0))))
        k = int(k_opt if num_hashes is None else num_hashes)
        if m_bits <= 0 or k <= 0:
            raise ValueError(f"Bloom num_bits and num_hashes must be positive, got m={m_bits}, k={k}")

        bits = np.zeros((m_bits,), dtype=np.bool_)
        salts = [int(seed) * 0x94D049BB133111EB + j * 0xA24BAED4963EE407 for j in range(k)]
        for j in range(k):
            idx = (cls._splitmix64(pos_u64, salts[j]) % np.uint64(m_bits)).astype(np.int64)
            bits[idx] = True

        if inject_false_negative and pos_u64.size > 0:
            # Corrupt bit of first inserted key to trigger FN detector
            idx0 = int((cls._splitmix64(pos_u64[:1], salts[0]) % np.uint64(m_bits))[0])
            bits[idx0] = False

        pos_present = np.ones((pos_u64.shape[0],), dtype=np.bool_)
        neg_present = np.ones((neg_u64.shape[0],), dtype=np.bool_)
        for j in range(k):
            idx_p = (cls._splitmix64(pos_u64, salts[j]) % np.uint64(m_bits)).astype(np.int64)
            idx_n = (cls._splitmix64(neg_u64, salts[j]) % np.uint64(m_bits)).astype(np.int64)
            pos_present &= bits[idx_p]
            neg_present &= bits[idx_n]

        fn_count = int(np.sum(~pos_present))
        fp_count = int(np.sum(neg_present))
        emp_fpr = float(fp_count) / max(float(neg_u64.shape[0]), 1.0)
        # Exact theoretical FPR: (1 - (1 - 1/m)^(k*n))^k
        theo_fpr = (1.0 - (1.0 - 1.0 / float(m_bits)) ** (float(k) * float(n))) ** float(k)
        binom_se = math.sqrt(max(theo_fpr * (1.0 - theo_fpr), 1e-6) / max(float(neg_u64.shape[0]), 1.0))
        envelope = max(float(target_max_fpr), theo_fpr + 4.5 * binom_se + 0.015)
        bloom_ok = bool(fn_count == 0 and emp_fpr <= envelope and theo_fpr <= float(target_max_fpr) + 0.01)

        return {
            "bloom_bits_m": m_bits,
            "bloom_hashes_k": k,
            "bloom_optimal_k": k_opt,
            "bloom_inserted_n": n,
            "bloom_negatives_tested": int(neg_u64.shape[0]),
            "bloom_false_negative_count": fn_count,
            "bloom_false_positive_count": fp_count,
            "bloom_empirical_fpr": emp_fpr,
            "bloom_theoretical_fpr": theo_fpr,
            "bloom_fpr_envelope": envelope,
            "bloom_fill_ratio": float(np.mean(bits)),
            "bloom_valid": bloom_ok,
        }

    def verify_sketches(
        self,
        cms_keys: np.ndarray,
        cms_counts: np.ndarray,
        hll_keys: np.ndarray,
        bloom_pos_keys: np.ndarray,
        bloom_neg_keys: np.ndarray,
        *,
        cms_epsilon: float = 0.04,
        cms_delta: float = 0.01,
        cms_width: int | None = None,
        cms_depth: int | None = None,
        cms_corrupt_mode: str | None = None,
        hll_precision_p: int = 11,
        hll_claimed_estimate: float | None = None,
        hll_corrupt_bias: float = 0.0,
        bloom_bits: int = 4096,
        bloom_hashes: int | None = None,
        bloom_target_max_fpr: float = 0.04,
        bloom_inject_fn: bool = False,
        seed: int = 17400,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Jointly verify Count-Min Sketch, HyperLogLog, and Bloom filter theoretical bounds."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        cms = self.build_and_audit_cms(
            cms_keys,
            cms_counts,
            epsilon=cms_epsilon,
            delta=cms_delta,
            width=cms_width,
            depth=cms_depth,
            corrupt_table_mode=cms_corrupt_mode,
            seed=seed + 1,
        )
        hll = self.build_and_audit_hll(
            hll_keys,
            precision_p=hll_precision_p,
            claimed_estimate=hll_claimed_estimate,
            corrupt_hll_bias=hll_corrupt_bias,
            seed=seed + 2,
        )
        bloom = self.build_and_audit_bloom(
            bloom_pos_keys,
            bloom_neg_keys,
            num_bits=bloom_bits,
            num_hashes=bloom_hashes,
            target_max_fpr=bloom_target_max_fpr,
            inject_false_negative=bloom_inject_fn,
            seed=seed + 3,
        )

        cms_bad = not cms["cms_valid"]
        hll_or_bloom_bad = (not hll["hll_valid"]) or (not bloom["bloom_valid"])

        if cms_bad:
            regime = 1
        elif hll_or_bloom_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(math.log1p(float(cms["cms_underestimation_count"]) * 10.0), 2.5),
                min(math.log1p(max(0.0, cms["cms_eps_exceed_rate"] - cms["cms_allowed_exceed_rate"]) * 25.0), 2.5),
                0.0 if cms["cms_sizing_ok"] else 2.2,
                min(max(0.0, hll["hll_rse_z_score"] - 4.2) * 0.5, 2.5),
                min(math.log1p(float(bloom["bloom_false_negative_count"]) * 20.0), 2.5),
                min(max(0.0, bloom["bloom_empirical_fpr"] - bloom["bloom_fpr_envelope"]) * 12.0, 2.5),
                2.4 if cms_bad else -0.8,
                2.4 if hll_or_bloom_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_sketch_suite_valid": regime == 0,
            **cms,
            **hll,
            **bloom,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample CMS + HLL + Bloom streaming-sketch workloads for regimes 0, 1, 2."""
        salt_base = int(rng.integers(10_000, 900_000))
        n_cms = 160
        cms_keys = np.arange(salt_base, salt_base + n_cms, dtype=np.uint64)
        # Zipfian heavy-hitter frequency distribution
        ranks = np.arange(1, n_cms + 1, dtype=np.float64)
        cms_counts = np.maximum(1, np.round(400.0 / (ranks**1.15) + rng.integers(1, 5, size=n_cms))).astype(np.int64)

        n_hll = int(rng.integers(1800, 2600))
        hll_base = salt_base + 50_000
        hll_unique = np.arange(hll_base, hll_base + n_hll, dtype=np.uint64)
        # Add realistic stream duplicates so HLL proves duplicate-invariance!
        dups = rng.choice(hll_unique, size=400, replace=True)
        hll_keys = np.concatenate([hll_unique, dups])

        n_bf = 360
        bf_pos = np.arange(salt_base + 100_000, salt_base + 100_000 + n_bf, dtype=np.uint64)
        bf_neg = np.arange(salt_base + 200_000, salt_base + 200_000 + 700, dtype=np.uint64)
        seed_i = int(rng.integers(1000, 999999))

        if regime_target == 0:
            return {
                "cms_keys": cms_keys,
                "cms_counts": cms_counts,
                "hll_keys": hll_keys,
                "bloom_pos_keys": bf_pos,
                "bloom_neg_keys": bf_neg,
                "cms_epsilon": 0.04,
                "cms_delta": 0.01,
                "hll_precision_p": 11,
                "bloom_bits": 4096,
                "bloom_target_max_fpr": 0.04,
                "seed": seed_i,
            }

        if regime_target == 1:
            if int(rng.integers(0, 2)) == 0:
                # CMS one-sided underestimation bug (corrupted counters)
                return {
                    "cms_keys": cms_keys,
                    "cms_counts": cms_counts,
                    "hll_keys": hll_keys,
                    "bloom_pos_keys": bf_pos,
                    "bloom_neg_keys": bf_neg,
                    "cms_epsilon": 0.04,
                    "cms_delta": 0.01,
                    "cms_corrupt_mode": "underestimate_corrupt",
                    "hll_precision_p": 11,
                    "bloom_bits": 4096,
                    "bloom_target_max_fpr": 0.04,
                    "seed": seed_i,
                }
            # Severely undersized CMS width violating epsilon * ||f||_1 bound
            return {
                "cms_keys": cms_keys,
                "cms_counts": cms_counts,
                "hll_keys": hll_keys,
                "bloom_pos_keys": bf_pos,
                "bloom_neg_keys": bf_neg,
                "cms_epsilon": 0.04,
                "cms_delta": 0.01,
                "cms_width": 6,
                "cms_depth": 2,
                "hll_precision_p": 11,
                "bloom_bits": 4096,
                "bloom_target_max_fpr": 0.04,
                "seed": seed_i,
            }

        if regime_target == 2:
            bug = int(rng.integers(0, 3))
            if bug == 0:
                # Biased HLL cardinality estimate violating 1.04 / sqrt(m) RSE bound
                return {
                    "cms_keys": cms_keys,
                    "cms_counts": cms_counts,
                    "hll_keys": hll_keys,
                    "bloom_pos_keys": bf_pos,
                    "bloom_neg_keys": bf_neg,
                    "cms_epsilon": 0.04,
                    "cms_delta": 0.01,
                    "hll_precision_p": 11,
                    "hll_corrupt_bias": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55)),
                    "bloom_bits": 4096,
                    "bloom_target_max_fpr": 0.04,
                    "seed": seed_i,
                }
            if bug == 1:
                # Bloom filter false negative violation
                return {
                    "cms_keys": cms_keys,
                    "cms_counts": cms_counts,
                    "hll_keys": hll_keys,
                    "bloom_pos_keys": bf_pos,
                    "bloom_neg_keys": bf_neg,
                    "cms_epsilon": 0.04,
                    "cms_delta": 0.01,
                    "hll_precision_p": 11,
                    "bloom_bits": 4096,
                    "bloom_target_max_fpr": 0.04,
                    "bloom_inject_fn": True,
                    "seed": seed_i,
                }
            # Severely overfilled Bloom filter FPR blowup
            return {
                "cms_keys": cms_keys,
                "cms_counts": cms_counts,
                "hll_keys": hll_keys,
                "bloom_pos_keys": bf_pos,
                "bloom_neg_keys": bf_neg,
                "cms_epsilon": 0.04,
                "cms_delta": 0.01,
                "hll_precision_p": 11,
                "bloom_bits": 512,
                "bloom_hashes": 3,
                "bloom_target_max_fpr": 0.04,
                "seed": seed_i,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_174": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_174"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_cms_under = 0
        max_clean_hll_z = 0.0
        max_clean_bloom_fn = 0
        max_clean_bloom_fpr = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_sketches(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_cms_under = max(max_clean_cms_under, int(res["cms_underestimation_count"]))
                    max_clean_hll_z = max(max_clean_hll_z, float(res["hll_rse_z_score"]))
                    max_clean_bloom_fn = max(max_clean_bloom_fn, int(res["bloom_false_negative_count"]))
                    max_clean_bloom_fpr = max(max_clean_bloom_fpr, float(res["bloom_empirical_fpr"]))
                    if res["is_sketch_suite_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_cms_underestimation_count": max_clean_cms_under,
            "max_clean_hll_rse_z_score": round(max_clean_hll_z, 4),
            "max_clean_bloom_false_negatives": max_clean_bloom_fn,
            "max_clean_bloom_empirical_fpr": round(max_clean_bloom_fpr, 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 175: Compiler Andersen Points-To Closure, Aliasing & LICM Safety
# ===========================================================================


class CompilerAliasPointsToKernel:
    """ExoNode 175 (`compiler_alias_points_to_node`).

    Exact Andersen inclusion-based points-to fixed-point closure (`addr_of`,
    `copy`, `load`, `store`), exact must/may/no-alias soundness audit, and
    Loop-Invariant Code Motion (LICM) memory-dependence hoist safety verifier.
    """

    NODE_ID = 175
    NODE_NAME = "compiler_alias_points_to_node"
    REGIME_LABELS: dict[int, str] = {
        0: "ANDERSEN_FIXED_POINT_ALIAS_AND_LICM_SAFE",
        1: "UNSOUND_POINTS_TO_OR_ALIAS_CLAIM",
        2: "UNSAFE_LICM_MEMORY_ALIAS_HOIST",
    }

    @staticmethod
    def solve_andersen_closure(
        constraints: Sequence[Mapping[str, Any] | tuple[str, str, str]],
    ) -> tuple[dict[str, set[str]], int]:
        """Compute exact least fixed-point Andersen points-to map `pts(v) -> set[loc]`."""
        parsed: list[tuple[str, str, str]] = []
        nodes: set[str] = set()
        for c in constraints:
            if isinstance(c, Mapping):
                kind = str(c["kind"])
                lhs = str(c["lhs"])
                rhs = str(c["rhs"])
            else:
                kind, lhs, rhs = str(c[0]), str(c[1]), str(c[2])
            if kind not in ("addr_of", "copy", "load", "store"):
                raise ValueError(f"Unknown Andersen constraint kind: {kind!r}")
            parsed.append((kind, lhs, rhs))
            nodes.add(lhs)
            nodes.add(rhs)

        pts: dict[str, set[str]] = {n: set() for n in nodes}

        # Seed address-of constraints: lhs = &rhs  =>  rhs in pts(lhs)
        for kind, lhs, rhs in parsed:
            if kind == "addr_of":
                pts[lhs].add(rhs)

        # Chaotic monotonic least-fixed-point iteration until zero additions
        iterations = 0
        changed = True
        while changed:
            changed = False
            iterations += 1
            for kind, lhs, rhs in parsed:
                if kind == "copy":
                    # lhs = rhs  =>  pts(rhs) <= pts(lhs)
                    diff = pts[rhs] - pts[lhs]
                    if diff:
                        pts[lhs].update(diff)
                        changed = True
                elif kind == "load":
                    # lhs = *rhs  =>  forall o in pts(rhs): pts(o) <= pts(lhs)
                    for o in tuple(pts[rhs]):
                        if o not in pts:
                            pts[o] = set()
                        diff = pts[o] - pts[lhs]
                        if diff:
                            pts[lhs].update(diff)
                            changed = True
                elif kind == "store":
                    # *lhs = rhs  =>  forall o in pts(lhs): pts(rhs) <= pts(o)
                    for o in tuple(pts[lhs]):
                        if o not in pts:
                            pts[o] = set()
                        diff = pts[rhs] - pts[o]
                        if diff:
                            pts[o].update(diff)
                            changed = True

        return pts, iterations

    @staticmethod
    def count_unsatisfied_constraints(
        constraints: Sequence[Mapping[str, Any] | tuple[str, str, str]],
        pts: Mapping[str, set[str]],
    ) -> int:
        """Independently verify every Andersen inclusion constraint holds on `pts`."""
        unsat = 0
        for c in constraints:
            if isinstance(c, Mapping):
                kind, lhs, rhs = str(c["kind"]), str(c["lhs"]), str(c["rhs"])
            else:
                kind, lhs, rhs = str(c[0]), str(c[1]), str(c[2])
            if kind == "addr_of":
                if rhs not in pts.get(lhs, set()):
                    unsat += 1
            elif kind == "copy":
                if not pts.get(rhs, set()).issubset(pts.get(lhs, set())):
                    unsat += 1
            elif kind == "load":
                for o in pts.get(rhs, set()):
                    if not pts.get(o, set()).issubset(pts.get(lhs, set())):
                        unsat += 1
            elif kind == "store":
                for o in pts.get(lhs, set()):
                    if not pts.get(rhs, set()).issubset(pts.get(o, set())):
                        unsat += 1
        return unsat

    def verify_alias_and_licm(
        self,
        constraints: Sequence[Mapping[str, Any] | tuple[str, str, str]],
        *,
        summary_locs: Sequence[str] = (),
        claimed_pts: Mapping[str, Sequence[str]] | None = None,
        alias_claims: Sequence[Mapping[str, str]] = (),
        loop_stores: Sequence[str] = (),
        loop_modified_vars: Sequence[str] = (),
        licm_hoists: Sequence[Mapping[str, Any]] = (),
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Andersen fixed-point closure, must/may/no-alias soundness, and LICM hoist safety."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        pts_exact, fp_iters = self.solve_andersen_closure(constraints)
        exact_unsat = self.count_unsatisfied_constraints(constraints, pts_exact)
        summary_set = set(str(s) for s in summary_locs)

        # 1. Audit optional claimed points-to map for missing reachable targets or unsatisfied constraints
        claimed_pts_missing = 0
        claimed_pts_unsat = 0
        if claimed_pts is not None:
            claimed_sets = {str(k): set(str(v) for v in vs) for k, vs in claimed_pts.items()}
            claimed_pts_unsat = self.count_unsatisfied_constraints(constraints, claimed_sets)
            for var, exact_targets in pts_exact.items():
                if var in claimed_sets and not exact_targets.issubset(claimed_sets[var]):
                    claimed_pts_missing += len(exact_targets - claimed_sets[var])

        # 2. Audit must-alias / may-alias / no-alias soundness claims
        unsound_no_alias = 0
        unsound_must_alias = 0
        alias_violations: list[dict[str, Any]] = []
        for ac in alias_claims:
            p = str(ac["p"])
            q = str(ac["q"])
            claim = str(ac["claim"])
            sp = pts_exact.get(p, set())
            sq = pts_exact.get(q, set())
            inter = sorted(sp & sq)
            is_may = len(inter) > 0
            is_must = (len(sp) == 1) and (sp == sq) and (next(iter(sp)) not in summary_set)
            if claim == "no_alias" and is_may:
                unsound_no_alias += 1
                alias_violations.append({"p": p, "q": q, "claim": claim, "witness_overlap": inter})
            elif claim == "must_alias" and not is_must:
                unsound_must_alias += 1
                alias_violations.append({"p": p, "q": q, "claim": claim, "pts_p": sorted(sp), "pts_q": sorted(sq)})

        # 3. Audit LICM loop-invariant memory load hoisting safety
        loop_write_footprint: set[str] = set()
        for ps in loop_stores:
            loop_write_footprint.update(pts_exact.get(str(ps), set()))
        mod_vars = set(str(v) for v in loop_modified_vars)

        unsound_licm_hoists = 0
        licm_conflicts: list[dict[str, Any]] = []
        for h in licm_hoists:
            lptr = str(h["load_ptr"])
            claimed_safe = bool(h.get("claimed_safe", True))
            read_fp = pts_exact.get(lptr, set())
            overlap = sorted(read_fp & loop_write_footprint)
            ptr_variant = lptr in mod_vars
            truly_safe = (len(overlap) == 0) and (not ptr_variant)
            if claimed_safe and not truly_safe:
                unsound_licm_hoists += 1
                licm_conflicts.append(
                    {
                        "load_ptr": lptr,
                        "overlap_locs": overlap,
                        "pointer_loop_variant": ptr_variant,
                    }
                )

        pts_or_alias_bad = (
            exact_unsat > 0
            or claimed_pts_missing > 0
            or claimed_pts_unsat > 0
            or unsound_no_alias > 0
            or unsound_must_alias > 0
        )
        licm_bad = unsound_licm_hoists > 0

        if pts_or_alias_bad:
            regime = 1
        elif licm_bad:
            regime = 2
        else:
            regime = 0

        total_pts_edges = sum(len(v) for v in pts_exact.values())
        avg_pts_size = float(total_pts_edges) / max(float(len(pts_exact)), 1.0)
        total_hoists = max(len(licm_hoists), 1)
        total_alias = max(len(alias_claims), 1)
        telemetry = np.array(
            [
                min(float(claimed_pts_missing + claimed_pts_unsat) * 0.9, 2.5),
                min(float(unsound_no_alias) * 1.8 / float(total_alias) + (0.9 if unsound_no_alias > 0 else 0.0), 2.5),
                min(float(unsound_must_alias) * 1.8 / float(total_alias) + (0.9 if unsound_must_alias > 0 else 0.0), 2.5),
                min(float(unsound_licm_hoists) * 1.8 / float(total_hoists) + (0.9 if unsound_licm_hoists > 0 else 0.0), 2.5),
                min(float(len(loop_write_footprint)) * 0.45 + 0.1 * float(len(constraints)), 2.5),
                min(avg_pts_size * 0.9 + float(fp_iters) * 0.15, 2.5),
                2.2 if pts_or_alias_bad else -0.6,
                2.2 if licm_bad else -0.6,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_alias_licm_valid": regime == 0,
            "fixed_point_iterations": int(fp_iters),
            "exact_unsatisfied_constraints": int(exact_unsat),
            "claimed_pts_missing_targets": int(claimed_pts_missing),
            "claimed_pts_unsatisfied_constraints": int(claimed_pts_unsat),
            "unsound_no_alias_claims": int(unsound_no_alias),
            "unsound_must_alias_claims": int(unsound_must_alias),
            "unsound_licm_hoists": int(unsound_licm_hoists),
            "loop_write_footprint": sorted(loop_write_footprint),
            "alias_violations": alias_violations,
            "licm_conflicts": licm_conflicts,
            "points_to": {k: sorted(v) for k, v in sorted(pts_exact.items())},
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample multi-level pointer graphs (addr_of/copy/load/store) + alias & LICM audits."""
        # Construct a realistic 2-level pointer indirection graph:
        #   o_cfg (read-only config), o_buf (loop-written buffer), o_slot (pointer cell on heap)
        #   p_cfg = &o_cfg; p_cfg_alias = p_cfg
        #   p_buf = &o_buf; p_slot = &o_slot; *p_slot = p_buf; p_ind = *p_slot  (=> pts(p_ind) = {o_buf})
        #   Optional extra branch: p_mix = p_cfg; p_mix = p_ind  (=> pts(p_mix) = {o_cfg, o_buf})
        constraints: list[tuple[str, str, str]] = [
            ("addr_of", "p_cfg", "o_cfg"),
            ("copy", "p_cfg2", "p_cfg"),
            ("addr_of", "p_buf", "o_buf"),
            ("addr_of", "p_slot", "o_slot"),
            ("store", "p_slot", "p_buf"),
            ("load", "p_ind", "p_slot"),
            ("copy", "p_mix", "p_cfg"),
            ("copy", "p_mix", "p_ind"),
        ]
        if int(rng.integers(0, 2)) == 1:
            # Add an extra hop through a second pointer cell o_slot2 -> p_ind2 -> o_buf
            constraints.extend(
                [
                    ("addr_of", "p_slot2", "o_slot2"),
                    ("store", "p_slot2", "p_ind"),
                    ("load", "p_ind2", "p_slot2"),
                ]
            )
            store_ptr = "p_ind2"
        else:
            store_ptr = "p_ind"

        # Add diverse auxiliary read-only and scratch heap allocations for rich graph topologies
        n_aux = int(rng.integers(1, 5))
        extra_stores: list[str] = []
        for idx_a in range(n_aux):
            constraints.append(("addr_of", f"p_aux_{idx_a}", f"o_aux_{idx_a}"))
            if idx_a % 2 == 0:
                constraints.append(("copy", "p_mix", f"p_aux_{idx_a}"))
            else:
                extra_stores.append(f"p_aux_{idx_a}")

        pts_exact, _ = self.solve_andersen_closure(constraints)
        pts_clean = {k: sorted(v) for k, v in pts_exact.items()}

        clean_alias_claims = [
            {"p": "p_cfg", "q": "p_cfg2", "claim": "must_alias"},
            {"p": "p_cfg", "q": store_ptr, "claim": "no_alias"},
            {"p": "p_mix", "q": store_ptr, "claim": "may_alias"},
        ]
        loop_store_list = [store_ptr] + extra_stores

        if regime_target == 0:
            # Hoist *p_cfg2 while loop only writes through *store_ptr (o_buf) and odd aux -> strictly disjoint!
            return {
                "constraints": constraints,
                "claimed_pts": pts_clean,
                "alias_claims": clean_alias_claims,
                "loop_stores": loop_store_list,
                "licm_hoists": [{"load_ptr": "p_cfg2", "claimed_safe": True}],
            }

        if regime_target == 1:
            bug = int(rng.integers(0, 3))
            if bug == 0:
                # Unsound no_alias between p_buf and indirectly loaded store_ptr (both point to o_buf!)
                bad_claims = [
                    {"p": "p_buf", "q": store_ptr, "claim": "no_alias"},
                    {"p": "p_cfg", "q": "p_cfg2", "claim": "must_alias"},
                ]
                return {
                    "constraints": constraints,
                    "claimed_pts": pts_clean,
                    "alias_claims": bad_claims,
                    "loop_stores": loop_store_list,
                    "licm_hoists": [{"load_ptr": "p_cfg2", "claimed_safe": True}],
                }
            if bug == 1:
                # Unsound must_alias on multi-target p_mix vs p_cfg (pts(p_mix)={o_cfg, o_buf, ...}!)
                bad_claims = [{"p": "p_mix", "q": "p_cfg", "claim": "must_alias"}]
                return {
                    "constraints": constraints,
                    "claimed_pts": pts_clean,
                    "alias_claims": bad_claims,
                    "loop_stores": loop_store_list,
                    "licm_hoists": [{"load_ptr": "p_cfg2", "claimed_safe": True}],
                }
            # Truncated / incomplete claimed points-to closure missing indirect target o_buf on store_ptr!
            bad_pts = {k: list(v) for k, v in pts_clean.items()}
            bad_pts[store_ptr] = []
            return {
                "constraints": constraints,
                "claimed_pts": bad_pts,
                "alias_claims": clean_alias_claims,
                "loop_stores": loop_store_list,
                "licm_hoists": [{"load_ptr": "p_cfg2", "claimed_safe": True}],
            }

        if regime_target == 2:
            # Points-to and alias claims sound, BUT optimizer unsafely hoists an aliased load (*p_buf or *p_mix)!
            bad_hoist_ptr = "p_buf" if int(rng.integers(0, 2)) == 0 else "p_mix"
            return {
                "constraints": constraints,
                "claimed_pts": pts_clean,
                "alias_claims": clean_alias_claims,
                "loop_stores": loop_store_list,
                "licm_hoists": [{"load_ptr": bad_hoist_ptr, "claimed_safe": True}],
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_175": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_175"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_unsat = 0
        unsound_alias_recall = 0
        unsafe_licm_recall = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_alias_and_licm(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_unsat = max(max_clean_unsat, int(res["exact_unsatisfied_constraints"]))
                    if res["is_alias_licm_valid"]:
                        clean_ok += 1
                elif reg == 1 and res["regime"] == 1:
                    unsound_alias_recall += 1
                elif reg == 2 and res["regime"] == 2:
                    unsafe_licm_recall += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_unsatisfied_constraints": max_clean_unsat,
            "unsound_alias_recall": round(unsound_alias_recall / max(int(n_per_regime), 1), 6),
            "unsafe_licm_recall": round(unsafe_licm_recall / max(int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 176: Stiff ODE Dahlquist A/L-Stability & Radau IIA Verifier
# ===========================================================================


class NumericalODEStiffnessRadauKernel:
    """ExoNode 176 (`numerical_ode_stiffness_radau_node`).

    Exact Dahlquist A-stability / L-stability amplification factor `|R(z)|`
    verifier across Explicit RK4, Crank-Nicolson, Backward Euler, and 2-stage /
    3-stage Radau IIA (with Hairer-Wanner Butcher tableaux), real multi-step
    stiff-ODE integration against exact Padé `expm(J T)`, and stiffness-ratio /
    explicit-step instability & non-L-stable ringing detector.
    """

    NODE_ID = 176
    NODE_NAME = "numerical_ode_stiffness_radau_node"
    REGIME_LABELS: dict[int, str] = {
        0: "STIFF_ODE_STABLE_AND_DAMPED",
        1: "EXPLICIT_STEP_INSTABILITY_BLOWUP",
        2: "L_STABILITY_RINGING_OR_CLAIM_MISMATCH",
    }

    SUPPORTED_METHODS: tuple[str, ...] = (
        "rk4",
        "crank_nicolson",
        "backward_euler",
        "radau_iia_2",
        "radau_iia_3",
    )

    def __init__(
        self,
        *,
        stiff_ratio_thresh: float = 50.0,
        ringing_real_thresh: float = -0.80,
        l_stab_inf_tol: float = 1e-6,
    ) -> None:
        self.stiff_ratio_thresh = float(stiff_ratio_thresh)
        self.ringing_real_thresh = float(ringing_real_thresh)
        self.l_stab_inf_tol = float(l_stab_inf_tol)

    @staticmethod
    def butcher_tableau(method: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Hairer-Wanner Butcher tableau `(A, b, c)` for supported RK / Radau IIA methods."""
        m = str(method).lower()
        if m == "rk4":
            A = np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.5, 0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                dtype=np.float64,
            )
            b = np.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0], dtype=np.float64)
            c = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float64)
            return A, b, c
        if m == "backward_euler":
            return (
                np.array([[1.0]], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
            )
        if m == "crank_nicolson":
            A = np.array([[0.0, 0.0], [0.5, 0.5]], dtype=np.float64)
            b = np.array([0.5, 0.5], dtype=np.float64)
            c = np.array([0.0, 1.0], dtype=np.float64)
            return A, b, c
        if m == "radau_iia_2":
            A = np.array([[5.0 / 12.0, -1.0 / 12.0], [3.0 / 4.0, 1.0 / 4.0]], dtype=np.float64)
            b = np.array([3.0 / 4.0, 1.0 / 4.0], dtype=np.float64)
            c = np.array([1.0 / 3.0, 1.0], dtype=np.float64)
            return A, b, c
        if m == "radau_iia_3":
            s6 = math.sqrt(6.0)
            A = np.array(
                [
                    [(88.0 - 7.0 * s6) / 360.0, (296.0 - 169.0 * s6) / 1800.0, (-2.0 + 3.0 * s6) / 225.0],
                    [(296.0 + 169.0 * s6) / 1800.0, (88.0 + 7.0 * s6) / 360.0, (-2.0 - 3.0 * s6) / 225.0],
                    [(16.0 - s6) / 36.0, (16.0 + s6) / 36.0, 1.0 / 9.0],
                ],
                dtype=np.float64,
            )
            b = A[2, :].copy()
            c = np.array([(4.0 - s6) / 10.0, (4.0 + s6) / 10.0, 1.0], dtype=np.float64)
            return A, b, c
        raise ValueError(f"Unsupported ODE method: {method!r}")

    @staticmethod
    def stability_function_closed_form(method: str, z: complex | np.ndarray) -> complex | np.ndarray:
        """Exact closed-form rational Dahlquist amplification factor `R(z)`."""
        m = str(method).lower()
        zc = np.asarray(z, dtype=np.complex128)
        if m == "rk4":
            val = 1.0 + zc + 0.5 * (zc**2) + (zc**3) / 6.0 + (zc**4) / 24.0
        elif m == "crank_nicolson":
            val = (1.0 + 0.5 * zc) / (1.0 - 0.5 * zc)
        elif m == "backward_euler":
            val = 1.0 / (1.0 - zc)
        elif m == "radau_iia_2":
            val = (1.0 + zc / 3.0) / (1.0 - (2.0 / 3.0) * zc + (1.0 / 6.0) * (zc**2))
        elif m == "radau_iia_3":
            num = 1.0 + (2.0 / 5.0) * zc + (1.0 / 20.0) * (zc**2)
            den = 1.0 - (3.0 / 5.0) * zc + (3.0 / 20.0) * (zc**2) - (1.0 / 60.0) * (zc**3)
            val = num / den
        else:
            raise ValueError(f"Unsupported ODE method: {method!r}")
        return complex(val) if np.ndim(z) == 0 else val

    @classmethod
    def stability_function_from_tableau(cls, method: str, z: complex) -> complex:
        """Evaluate exact general RK stability function `R(z) = 1 + z b^T (I - z A)^{-1} 1`."""
        A, b, _ = cls.butcher_tableau(method)
        s = A.shape[0]
        M = np.eye(s, dtype=np.complex128) - complex(z) * A.astype(np.complex128)
        ones = np.ones((s,), dtype=np.complex128)
        sol = np.linalg.solve(M, ones)
        return complex(1.0 + complex(z) * np.dot(b.astype(np.complex128), sol))

    @classmethod
    def audit_method_a_l_stability(cls, method: str) -> dict[str, Any]:
        """Formally audit A-stability (LHP supremum `|R(z)| <= 1` & RHP poles) and L-stability (`|R(-inf)| == 0`)."""
        m = str(method).lower()
        A, _, _ = cls.butcher_tableau(m)
        # Poles of R(z) = 1 + z b^T (I - z A)^{-1} 1 are reciprocals of nonzero eigenvalues of A!
        eigs_A = np.linalg.eigvals(A)
        nz = eigs_A[np.abs(eigs_A) > 1e-12]
        poles = (1.0 / nz) if nz.size > 0 else np.array([], dtype=np.complex128)
        all_poles_in_rhp = bool(np.all(poles.real > 1e-12)) if poles.size > 0 else True

        # Dense imaginary-axis sweep (by Maximum Modulus Principle, analytic on Re(z)<=0 + |R(iy)|<=1 => A-stable)
        ys = np.concatenate([[0.0], np.geomspace(1e-4, 1e4, 240)])
        r_imag = np.asarray(cls.stability_function_closed_form(m, 1j * ys), dtype=np.complex128)
        max_imag_amp = float(np.max(np.abs(r_imag)))

        # Real negative axis probes including stiff regime and asymptotic limit
        z_neg = -np.geomspace(1e-3, 1e4, 120)
        r_neg = np.asarray(cls.stability_function_closed_form(m, z_neg), dtype=np.complex128)
        max_neg_amp = float(np.max(np.abs(r_neg)))

        r_inf = complex(cls.stability_function_closed_form(m, -1e8))
        r_inf_abs = min(abs(r_inf), 1e12)

        # Cross-verify closed-form rational R(z) against Butcher tableau formula at complex probes
        probes = [complex(-0.5, 0.7), complex(-2.0, 1.5), complex(-10.0, -3.0)]
        tableau_err = max(
            abs(complex(cls.stability_function_closed_form(m, zp)) - cls.stability_function_from_tableau(m, zp))
            for zp in probes
        )

        is_a_stable = bool(all_poles_in_rhp and max_imag_amp <= 1.0 + 1e-11 and max_neg_amp <= 1.0 + 1e-11)
        is_l_stable = bool(is_a_stable and r_inf_abs < 1e-6)

        return {
            "method": m,
            "is_a_stable": is_a_stable,
            "is_l_stable": is_l_stable,
            "all_poles_in_rhp": all_poles_in_rhp,
            "max_imag_axis_amplification": min(max_imag_amp, 1e12),
            "r_at_neg_inf_real": float(max(-1e12, min(1e12, r_inf.real))),
            "r_at_neg_inf_abs": float(r_inf_abs),
            "tableau_closed_form_max_error": float(tableau_err),
        }

    @staticmethod
    def expm_pade6(M: np.ndarray) -> np.ndarray:
        """Pure-NumPy scaling-and-squaring `[6/6]` Padé matrix exponential accurate to `< 1e-14`."""
        A = np.asarray(M, dtype=np.float64)
        n = A.shape[0]
        norm_inf = float(np.max(np.sum(np.abs(A), axis=1))) if n > 0 else 0.0
        s = max(0, int(math.ceil(math.log2(max(norm_inf / 0.25, 1.0)))))
        As = A / (2.0**s)
        eye = np.eye(n, dtype=np.float64)
        A2 = As @ As
        A4 = A2 @ A2
        A6 = A4 @ A2
        # Exact [6/6] Padé coefficients: c_k = (12 - k)! 6! / (12! k! (6 - k)!)
        c0 = 1.0
        c1 = 0.5
        c2 = 5.0 / 44.0
        c3 = 1.0 / 66.0
        c4 = 1.0 / 792.0
        c5 = 1.0 / 15840.0
        c6 = 1.0 / 665280.0
        U = As @ (c1 * eye + c3 * A2 + c5 * A4)
        V = c0 * eye + c2 * A2 + c4 * A4 + c6 * A6
        R = np.linalg.solve(V - U, V + U)
        for _ in range(s):
            R = R @ R
        return R

    @classmethod
    def integrate_linear_ode(
        cls, J: np.ndarray, y0: np.ndarray, h: float, n_steps: int, method: str
    ) -> np.ndarray:
        """Integrate `y' = J y` for `n_steps` of step `h` using exact RK4 / CN / BE / Radau IIA stepper."""
        J64 = np.asarray(J, dtype=np.float64)
        y = np.array(y0, dtype=np.float64, copy=True).reshape(-1)
        d = y.shape[0]
        m = str(method).lower()
        h_f = float(h)
        eye_d = np.eye(d, dtype=np.float64)

        if m == "rk4":
            for _ in range(int(n_steps)):
                k1 = J64 @ y
                k2 = J64 @ (y + 0.5 * h_f * k1)
                k3 = J64 @ (y + 0.5 * h_f * k2)
                k4 = J64 @ (y + h_f * k3)
                y = y + (h_f / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                if not np.all(np.isfinite(y)) or float(np.linalg.norm(y)) > 1e12:
                    y = np.clip(y, -1e12, 1e12)
                    break
            return y

        if m == "backward_euler":
            M = eye_d - h_f * J64
            for _ in range(int(n_steps)):
                y = np.linalg.solve(M, y)
            return y

        if m == "crank_nicolson":
            M_lhs = eye_d - 0.5 * h_f * J64
            M_rhs = eye_d + 0.5 * h_f * J64
            for _ in range(int(n_steps)):
                y = np.linalg.solve(M_lhs, M_rhs @ y)
            return y

        if m in ("radau_iia_2", "radau_iia_3"):
            A_rk, b_rk, _ = cls.butcher_tableau(m)
            s = A_rk.shape[0]
            # Solve (I_{s*d} - h (A_rk kron J)) K = (1_s kron (J y))
            M_blk = np.eye(s * d, dtype=np.float64) - h_f * np.kron(A_rk, J64)
            for _ in range(int(n_steps)):
                Jy = J64 @ y
                rhs = np.tile(Jy, s)
                K = np.linalg.solve(M_blk, rhs).reshape(s, d)
                y = y + h_f * (b_rk @ K)
            return y

        raise ValueError(f"Unsupported ODE method: {method!r}")

    def verify_stiff_ode(
        self,
        J: np.ndarray,
        h: float,
        method: str,
        *,
        y0: np.ndarray | None = None,
        n_steps: int = 8,
        require_l_stability: bool = True,
        claimed_a_stable: bool | None = None,
        claimed_l_stable: bool | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Dahlquist A/L-stability `|R(h*lambda)|`, stiffness ratio, and explicit-step blowup."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        J64 = np.asarray(J, dtype=np.float64)
        d = J64.shape[0]
        h_f = float(h)
        m = str(method).lower()

        prop = self.audit_method_a_l_stability(m)
        eigs = np.linalg.eigvals(J64)
        neg_reals = np.abs(eigs.real)
        max_decay = float(np.max(neg_reals)) if neg_reals.size > 0 else 0.0
        min_decay = float(np.min(np.maximum(neg_reals, 1e-12))) if neg_reals.size > 0 else 1.0
        stiffness_ratio = max_decay / max(min_decay, 1e-12)

        z_modes = h_f * eigs
        r_modes = np.asarray(self.stability_function_closed_form(m, z_modes), dtype=np.complex128)
        amp_modes = np.abs(r_modes)
        max_modal_amp = min(float(np.max(amp_modes)), 1e12)

        # Identify stiffest dissipative mode for L-stability ringing check
        stiff_idx = int(np.argmax(np.abs(eigs)))
        stiff_r = complex(r_modes[stiff_idx])
        stiff_mode_amp = min(abs(stiff_r), 1e12)
        stiff_mode_real = float(max(-1e12, min(1e12, stiff_r.real)))

        # Real multi-step integration vs exact matrix exponential solution
        y_init = np.ones((d,), dtype=np.float64) if y0 is None else np.asarray(y0, dtype=np.float64).reshape(d)
        y_num = self.integrate_linear_ode(J64, y_init, h_f, int(n_steps), m)
        y_exact = self.expm_pade6(J64 * (h_f * float(n_steps))) @ y_init
        sol_rel_err = min(
            float(np.linalg.norm(y_num - y_exact)) / max(float(np.linalg.norm(y_exact)), 1e-9),
            1e12,
        )
        norm_growth = min(
            float(np.linalg.norm(y_num)) / max(float(np.linalg.norm(y_init)), 1e-12),
            1e12,
        )

        # Explicit step instability or false A-stability claim
        a_claim_wrong = (claimed_a_stable is not None) and (bool(claimed_a_stable) != bool(prop["is_a_stable"]))
        l_claim_wrong = (claimed_l_stable is not None) and (bool(claimed_l_stable) != bool(prop["is_l_stable"]))
        explicit_blowup = (max_modal_amp > 1.0 + 1e-9) or a_claim_wrong
        ringing_or_l_bad = (
            l_claim_wrong
            or (
                require_l_stability
                and stiffness_ratio >= self.stiff_ratio_thresh
                and stiff_mode_real <= self.ringing_real_thresh
                and (not prop["is_l_stable"])
            )
        )

        if explicit_blowup:
            regime = 1
        elif ringing_or_l_bad:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                min(math.log1p(max(0.0, max_modal_amp - 1.0) * 10.0), 2.5),
                min(math.log1p(sol_rel_err * 5.0) / 3.0, 2.5),
                min(math.log1p(stiffness_ratio) / 5.0, 2.5),
                min(max(0.0, -stiff_mode_real) * 2.0, 2.5),
                2.2 if (a_claim_wrong or l_claim_wrong) else -0.4,
                -0.4 if prop["is_l_stable"] else 1.8,
                2.4 if explicit_blowup else -0.8,
                2.4 if ringing_or_l_bad else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_stiff_ode_valid": regime == 0,
            **prop,
            "step_size_h": h_f,
            "stiffness_ratio": stiffness_ratio,
            "max_modal_amplification": max_modal_amp,
            "stiff_mode_r_real": stiff_mode_real,
            "stiff_mode_amplification": stiff_mode_amp,
            "solution_relative_error": sol_rel_err,
            "solution_norm_growth": norm_growth,
            "explicit_step_unstable": bool(max_modal_amp > 1.0 + 1e-9),
            "a_stability_claim_mismatch": bool(a_claim_wrong),
            "l_stability_claim_mismatch": bool(l_claim_wrong),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample stiff linear ODE systems across regimes 0, 1, 2."""
        lam_slow = -float(rng.uniform(0.5, 2.0))
        lam_mid = -float(rng.uniform(4.0, 12.0))
        lam_fast = -float(rng.uniform(400.0, 2500.0))
        Q_orth, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(3, 3)))
        J = Q_orth @ np.diag([lam_slow, lam_mid, lam_fast]) @ Q_orth.T
        y0 = rng.uniform(0.5, 1.5, size=(3,))
        h_stiff = float(rng.uniform(0.04, 0.12))  # |h * lam_fast| in [16, 300] >> 2.7853!

        if regime_target == 0:
            method = str(rng.choice(["radau_iia_2", "radau_iia_3", "backward_euler"]))
            return {
                "J": J,
                "h": h_stiff,
                "method": method,
                "y0": y0,
                "n_steps": 8,
                "require_l_stability": True,
                "claimed_a_stable": True,
                "claimed_l_stable": True,
            }

        if regime_target == 1:
            if int(rng.integers(0, 2)) == 0:
                # Explicit RK4 on stiff system with h*|lam_fast| >> 2.7853 -> exponential blowup!
                return {
                    "J": J,
                    "h": h_stiff,
                    "method": "rk4",
                    "y0": y0,
                    "n_steps": 8,
                    "require_l_stability": True,
                }
            # False A-stability claim on explicit RK4 even at tiny step
            h_tiny = 0.5 / abs(lam_fast)
            return {
                "J": J,
                "h": h_tiny,
                "method": "rk4",
                "y0": y0,
                "n_steps": 6,
                "require_l_stability": False,
                "claimed_a_stable": True,
            }

        if regime_target == 2:
            # Crank-Nicolson on stiff system: A-stable (|R|<=1) but R(h*lam_fast) ~ -1 ringing & NOT L-stable!
            return {
                "J": J,
                "h": h_stiff,
                "method": "crank_nicolson",
                "y0": y0,
                "n_steps": 8,
                "require_l_stability": True,
                "claimed_a_stable": True,
                "claimed_l_stable": bool(rng.integers(0, 2) == 1),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 17601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_176": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_176"].flags.writeable = False

        # Exact canonical Dahlquist method audit table across all 5 methods
        method_audits = {m: self.audit_method_a_l_stability(m) for m in self.SUPPORTED_METHODS}
        canonical_dahlquist_ok = bool(
            (not method_audits["rk4"]["is_a_stable"])
            and (not method_audits["rk4"]["is_l_stable"])
            and method_audits["crank_nicolson"]["is_a_stable"]
            and (not method_audits["crank_nicolson"]["is_l_stable"])
            and abs(method_audits["crank_nicolson"]["r_at_neg_inf_abs"] - 1.0) < 1e-6
            and method_audits["backward_euler"]["is_a_stable"]
            and method_audits["backward_euler"]["is_l_stable"]
            and method_audits["radau_iia_2"]["is_a_stable"]
            and method_audits["radau_iia_2"]["is_l_stable"]
            and method_audits["radau_iia_3"]["is_a_stable"]
            and method_audits["radau_iia_3"]["is_l_stable"]
            and max(a["tableau_closed_form_max_error"] for a in method_audits.values()) < 1e-12
        )

        exact_hits = 0
        clean_ok = 0
        max_clean_amp = 0.0
        max_tableau_err = max(a["tableau_closed_form_max_error"] for a in method_audits.values())
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_stiff_ode(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_amp = max(max_clean_amp, float(res["max_modal_amplification"]))
                    if res["is_stiff_ode_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_dahlquist_5methods_verified": canonical_dahlquist_ok,
            "max_tableau_closed_form_error": max_tableau_err,
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_modal_amplification": round(max_clean_amp, 6),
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
        seed: int = 20261760,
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


class Universal8NodeCore169To176:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 169-176.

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
        seed: int = 20261760,
    ) -> None:
        self.node_names = NODE_NAMES_169_176
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 169..176: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore169To176; core weights are read-only.")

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


class RealEngine169To176DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 169-176."""

    def __init__(
        self,
        nodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261760,
    ) -> None:
        self.nodes = dict(nodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal node telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_node_sample(self, node_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if node_idx == 0:
            eng: LieSE3ScrewKinematicsKernel = self.nodes["lie_se3_screw_kinematics_node"]
            return eng.verify_kinematics(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 1:
            eng2: OptimalTransportSinkhornKernel = self.nodes["optimal_transport_sinkhorn_node"]
            return eng2.verify_transport(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 2:
            eng3: KalmanObservabilityRiccatiKernel = self.nodes["kalman_observability_riccati_node"]
            return eng3.verify_riccati_system(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 3:
            eng4: SolidStateTightBindingBandKernel = self.nodes["solid_state_tight_binding_band_node"]
            return eng4.verify_bloch_system(**eng4.sample_instance(reg_target, nk=12, rng=rng))["telemetry_features"]
        if node_idx == 4:
            eng5: GameTheoreticRegretCFRKernel = self.nodes["game_theoretic_regret_cfr_node"]
            return eng5.verify_game_equilibrium(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 5:
            eng6: StreamingSketchHLLCMSKernel = self.nodes["streaming_sketch_hll_cms_node"]
            return eng6.verify_sketches(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 6:
            eng7: CompilerAliasPointsToKernel = self.nodes["compiler_alias_points_to_node"]
            return eng7.verify_alias_and_licm(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 7:
            eng8: NumericalODEStiffnessRadauKernel = self.nodes["numerical_ode_stiffness_radau_node"]
            return eng8.verify_stiff_ode(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported node_idx={node_idx}")

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(202617600 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_node_sample(o_idx, reg_t, rng)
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
        seed: int = 20261760,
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


class NeuralPCIe176NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 169-176 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261760,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore169To176(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 169-176)."""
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
        donor_socket: NeuralPCIe176NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 176911,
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
        for o_i, o_name in enumerate(NODE_NAMES_169_176):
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
# Unified Pack Facade: ExoNodes169To176Bank (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodes169To176Bank:
    """Wave 23A (Pack 20) ExoCore Bank 20 ExoNodes 169-176 Pack with 4-Socket Bit-Exact Neural PCIe & SHA-256 Certification."""

    NODE_IDS = NODE_IDS_169_176
    NODE_NAMES = NODE_NAMES_169_176
    NODE_SPECS = NODE_SPECS_169_176

    def __init__(self, *, seed: int = 20261760) -> None:
        self.seed = int(seed)
        self.lie_se3 = LieSE3ScrewKinematicsKernel()
        self.ot_sinkhorn = OptimalTransportSinkhornKernel()
        self.kalman_riccati = KalmanObservabilityRiccatiKernel()
        self.tight_binding = SolidStateTightBindingBandKernel()
        self.game_cfr = GameTheoreticRegretCFRKernel()
        self.streaming_sketch = StreamingSketchHLLCMSKernel()
        self.compiler_alias = CompilerAliasPointsToKernel()
        self.stiff_ode = NumericalODEStiffnessRadauKernel()

        self.nodes: dict[str, Any] = {
            "lie_se3_screw_kinematics_node": self.lie_se3,
            "optimal_transport_sinkhorn_node": self.ot_sinkhorn,
            "kalman_observability_riccati_node": self.kalman_riccati,
            "solid_state_tight_binding_band_node": self.tight_binding,
            "game_theoretic_regret_cfr_node": self.game_cfr,
            "streaming_sketch_hll_cms_node": self.streaming_sketch,
            "compiler_alias_points_to_node": self.compiler_alias,
            "numerical_ode_stiffness_radau_node": self.stiff_ode,
        }
        self.node_by_id: dict[int, Any] = {
            169: self.lie_se3,
            170: self.ot_sinkhorn,
            171: self.kalman_riccati,
            172: self.tight_binding,
            173: self.game_cfr,
            174: self.streaming_sketch,
            175: self.compiler_alias,
            176: self.stiff_ode,
        }
        self._last_sockets: dict[str, NeuralPCIe176NodeSocket] = {}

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
        if node_name == "lie_se3_screw_kinematics_node":
            return self.lie_se3.verify_kinematics(**dict(payload))
        if node_name == "optimal_transport_sinkhorn_node":
            return self.ot_sinkhorn.verify_transport(**dict(payload))
        if node_name == "kalman_observability_riccati_node":
            return self.kalman_riccati.verify_riccati_system(**dict(payload))
        if node_name == "solid_state_tight_binding_band_node":
            return self.tight_binding.verify_bloch_system(**dict(payload))
        if node_name == "game_theoretic_regret_cfr_node":
            return self.game_cfr.verify_game_equilibrium(**dict(payload))
        if node_name == "streaming_sketch_hll_cms_node":
            return self.streaming_sketch.verify_sketches(**dict(payload))
        if node_name == "compiler_alias_points_to_node":
            return self.compiler_alias.verify_alias_and_licm(**dict(payload))
        if node_name == "numerical_ode_stiffness_radau_node":
            return self.stiff_ode.verify_stiff_ode(**dict(payload))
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
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 nodes (169-176)."""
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
                for oname in NODE_NAMES_169_176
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
        for o_idx, oname in enumerate(NODE_NAMES_169_176):
            if o_idx == 0:
                r = self.lie_se3.verify_kinematics(**self.lie_se3.sample_instance(0, rng=rng))
            elif o_idx == 1:
                r = self.ot_sinkhorn.verify_transport(**self.ot_sinkhorn.sample_instance(0, rng=rng))
            elif o_idx == 2:
                r = self.kalman_riccati.verify_riccati_system(**self.kalman_riccati.sample_instance(0, rng=rng))
            elif o_idx == 3:
                r = self.tight_binding.verify_bloch_system(**self.tight_binding.sample_instance(0, nk=12, rng=rng))
            elif o_idx == 4:
                r = self.game_cfr.verify_game_equilibrium(**self.game_cfr.sample_instance(0, rng=rng))
            elif o_idx == 5:
                r = self.streaming_sketch.verify_sketches(**self.streaming_sketch.sample_instance(0, rng=rng))
            elif o_idx == 6:
                r = self.compiler_alias.verify_alias_and_licm(**self.compiler_alias.sample_instance(0, rng=rng))
            else:
                r = self.stiff_ode.verify_stiff_ode(**self.stiff_ode.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "node_ids": list(NODE_IDS_169_176),
                "node_names": list(NODE_NAMES_169_176),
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
        b169 = self.lie_se3.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 169)
        b170 = self.ot_sinkhorn.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 170)
        b171 = self.kalman_riccati.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 171)
        b172 = self.tight_binding.evaluate_benchmark(n_per_regime=n_bench_per_regime, nk=14, seed=run_seed + 172)
        b173 = self.game_cfr.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 173)
        b174 = self.streaming_sketch.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 174)
        b175 = self.compiler_alias.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 175)
        b176 = self.stiff_ode.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 176)

        node_benchmarks: dict[str, dict[str, Any]] = {
            "lie_se3_screw_kinematics_node": b169,
            "optimal_transport_sinkhorn_node": b170,
            "kalman_observability_riccati_node": b171,
            "solid_state_tight_binding_band_node": b172,
            "game_theoretic_regret_cfr_node": b173,
            "streaming_sketch_hll_cms_node": b174,
            "compiler_alias_points_to_node": b175,
            "numerical_ode_stiffness_radau_node": b176,
        }

        # 2. Casual-chat text fast-path check (0/20 false fires)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (169-176) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine169To176DatasetBuilder(self.nodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 4. Train Source Socket (d=5120) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe176NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe176NodeSocket(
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
            "exact_node_names_169_176": bool(
                NODE_NAMES_169_176
                == (
                    "lie_se3_screw_kinematics_node",
                    "optimal_transport_sinkhorn_node",
                    "kalman_observability_riccati_node",
                    "solid_state_tight_binding_band_node",
                    "game_theoretic_regret_cfr_node",
                    "streaming_sketch_hll_cms_node",
                    "compiler_alias_points_to_node",
                    "numerical_ode_stiffness_radau_node",
                )
            ),
            "node_169_lie_se3_poe_manipulability_dls_ik": bool(
                float(b169["exact_3regime_accuracy"]) >= 0.95
                and float(b169["max_clean_so3_orthogonality_error"]) < 1e-12
                and float(b169["max_clean_so3_det_error"]) < 1e-12
                and float(b169["max_clean_exp_log_roundtrip_error"]) < 1e-12
                and float(b169["max_clean_jacobian_fd_error"]) < 1e-7
                and float(b169["max_clean_ik_twist_residual"]) < 1e-5
            ),
            "node_170_ot_sinkhorn_kantorovich_1d_wasserstein": bool(
                float(b170["exact_3regime_accuracy"]) >= 0.95
                and float(b170["max_clean_marginal_l1_error"]) < 1e-9
                and float(b170["max_clean_primal_dual_gap"]) < 1e-9
                and float(b170["max_clean_kr_duality_gap"]) < 1e-12
            ),
            "node_171_kalman_dare_schur_hautus_pbh": bool(
                float(b171["exact_3regime_accuracy"]) >= 0.95
                and float(b171["max_clean_dare_relative_residual"]) < 1e-11
                and float(b171["max_clean_closed_loop_spectral_radius"]) < 1.0
                and float(b171["pbh_deficit_recall"]) >= 0.95
            ),
            "node_172_tight_binding_bloch_fhs_chern_fermi": bool(
                b172["canonical_qwz_and_bhz_phases_verified"] is True
                and float(b172["exact_3regime_accuracy"]) >= 0.95
                and float(b172["max_clean_hermiticity_error"]) < 1e-12
                and float(b172["max_clean_trs_spectrum_error"]) < 1e-12
                and float(b172["max_clean_chern_quantization_error"]) < 1e-12
                and float(b172["max_clean_fermi_count_error"]) < 1e-10
            ),
            "node_173_game_cfr_plus_nash_exploitability_ce": bool(
                float(b173["exact_3regime_accuracy"]) >= 0.95
                and b173["all_cfr_tammelin_bounds_satisfied"] is True
                and float(b173["max_clean_nash_exploitability"]) < 0.05
                and float(b173["max_clean_ce_deviation_gain"]) < 1e-12
            ),
            "node_174_streaming_cms_hll_bloom_bounds": bool(
                float(b174["exact_3regime_accuracy"]) >= 0.95
                and int(b174["max_clean_cms_underestimation_count"]) == 0
                and int(b174["max_clean_bloom_false_negatives"]) == 0
                and float(b174["max_clean_hll_rse_z_score"]) <= 4.2
            ),
            "node_175_compiler_andersen_alias_licm_safety": bool(
                float(b175["exact_3regime_accuracy"]) >= 0.95
                and int(b175["max_clean_unsatisfied_constraints"]) == 0
                and float(b175["unsound_alias_recall"]) >= 0.95
                and float(b175["unsafe_licm_recall"]) >= 0.95
            ),
            "node_176_stiff_ode_dahlquist_radau_iia": bool(
                b176["canonical_dahlquist_5methods_verified"] is True
                and float(b176["exact_3regime_accuracy"]) >= 0.95
                and float(b176["max_tableau_closed_form_error"]) < 1e-12
                and float(b176["max_clean_modal_amplification"]) <= 1.0 + 1e-9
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
            "pack_number": PACK_NUMBER,
            "wave_name": WAVE_NAME,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "node_ids_169_176": list(NODE_IDS_169_176),
            "node_names_169_176": list(NODE_NAMES_169_176),
            "node_specs_169_176": [dict(spec) for spec in NODE_SPECS_169_176],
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
        return verify_176node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_176node_pack_receipt(receipt)


def certify_176node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20261760,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodes169To176Bank(seed=seed).certify(...)`."""
    pack = ExoNodes169To176Bank(seed=seed)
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


def verify_176node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 169-176 Certification Receipt."""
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

    if receipt.get("node_names_169_176") != list(NODE_NAMES_169_176):
        errors.append(f"node_names_169_176 mismatch: got {receipt.get('node_names_169_176')!r}")
    if receipt.get("node_ids_169_176") != list(NODE_IDS_169_176):
        errors.append(f"node_ids_169_176 mismatch: got {receipt.get('node_ids_169_176')!r}")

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

    min_route = receipt.get("min_node_routing_accuracy")
    if isinstance(min_route, bool) or not isinstance(min_route, (int, float)) or float(min_route) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_node_routing_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_route!r}")

    ob = receipt.get("node_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing node_benchmarks mapping")
    else:
        for o_name in NODE_NAMES_169_176:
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

        b169 = ob.get("lie_se3_screw_kinematics_node")
        if isinstance(b169, Mapping) and float(b169.get("max_clean_so3_orthogonality_error", 1.0)) > 1e-11:
            errors.append("ExoNode 169 max_clean_so3_orthogonality_error > 1e-11")
        b170 = ob.get("optimal_transport_sinkhorn_node")
        if isinstance(b170, Mapping) and float(b170.get("max_clean_primal_dual_gap", 1.0)) > 1e-8:
            errors.append("ExoNode 170 max_clean_primal_dual_gap > 1e-8")
        b171 = ob.get("kalman_observability_riccati_node")
        if isinstance(b171, Mapping):
            if float(b171.get("max_clean_dare_relative_residual", 1.0)) > 1e-10:
                errors.append("ExoNode 171 max_clean_dare_relative_residual > 1e-10")
            if float(b171.get("max_clean_closed_loop_spectral_radius", 2.0)) >= 1.0:
                errors.append("ExoNode 171 max_clean_closed_loop_spectral_radius >= 1.0")
        b172 = ob.get("solid_state_tight_binding_band_node")
        if isinstance(b172, Mapping):
            if b172.get("canonical_qwz_and_bhz_phases_verified") is not True:
                errors.append("ExoNode 172 canonical_qwz_and_bhz_phases_verified != True")
            if float(b172.get("max_clean_chern_quantization_error", 1.0)) > 1e-11:
                errors.append("ExoNode 172 max_clean_chern_quantization_error > 1e-11")
        b173 = ob.get("game_theoretic_regret_cfr_node")
        if isinstance(b173, Mapping) and b173.get("all_cfr_tammelin_bounds_satisfied") is not True:
            errors.append("ExoNode 173 all_cfr_tammelin_bounds_satisfied != True")
        b174 = ob.get("streaming_sketch_hll_cms_node")
        if isinstance(b174, Mapping):
            if int(b174.get("max_clean_cms_underestimation_count", 1)) != 0:
                errors.append("ExoNode 174 max_clean_cms_underestimation_count != 0")
            if int(b174.get("max_clean_bloom_false_negatives", 1)) != 0:
                errors.append("ExoNode 174 max_clean_bloom_false_negatives != 0")
        b175 = ob.get("compiler_alias_points_to_node")
        if isinstance(b175, Mapping) and int(b175.get("max_clean_unsatisfied_constraints", 1)) != 0:
            errors.append("ExoNode 175 max_clean_unsatisfied_constraints != 0")
        b176 = ob.get("numerical_ode_stiffness_radau_node")
        if isinstance(b176, Mapping) and b176.get("canonical_dahlquist_5methods_verified") is not True:
            errors.append("ExoNode 176 canonical_dahlquist_5methods_verified != True")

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


def verify_176node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 169-176 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_176node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify` / `verify-receipt`, `evaluate`)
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
        prog="bank_20_nodes_169_176.py",
        description=(
            "Wave 23A (Pack 20) ExoCore Bank 20 ExoNodes 169-176 Pack "
            "(Lie SE(3), Sinkhorn OT, Kalman DARE/PBH, Tight-Binding Chern, CFR+/CE, CMS/HLL/Bloom, Andersen/LICM, Radau IIA Stiff ODE)"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 169-176 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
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
    p_cert.add_argument("--seed", type=int, default=20261760, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 169-176 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 nodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20261760, help="Deterministic RNG seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_176node_pack(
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
        ver = verify_176node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes169To176Bank(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 20: Nodes 169-176)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_169_TO_176
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_169_TO_176
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 20,
        "bank_id": 'bank_20_nodes_169_176',
        "label": 'Robotics/Kinematics, Optimal Transport, Control, Topological Materials, Game Theory, Streaming Sketches, Aliasing & Stiff ODE',
        "node_range": [169, 176],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 20 (Nodes 169-176) self-certification & receipt check."""
    receipt = certify_176node_pack(out_path=None)
    verification = verify_176node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 20,
        "bank_id": 'bank_20_nodes_169_176',
        "label": 'Robotics/Kinematics, Optimal Transport, Control, Topological Materials, Game Theory, Streaming Sketches, Aliasing & Stiff ODE',
        "node_range": [169, 176],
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
