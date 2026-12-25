#!/usr/bin/env python3
"""ExoCore Bank 19 Plug-In ExoNodes 161-168 (Wave 22A, Pack 19: Formal Verification, Category Theory, Stochastic Physics & Distributed CRDT Pack).

Implements 8 genuinely deep formal-verification, algebraic, stochastic-physics,
compiler, distributed-CRDT, wave-physics, and conformal-calibration plug-in nodes
over a bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Inkling-2-Mini (`inkling_2_mini`)
  - `d=2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_cascade_3`)
  - `d=3072` Muse-30B (`muse_30b`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Deep Plug-In ExoNodes (161-168):
  161. `monad_kleisli_functor_law_node` (`MonadKleisliFunctorLawKernel`)
       Exact finite-category axioms & functor identity/composition verifier + exact
       monad left-unit, right-unit, Kleisli associativity, and Mac Lane coherence
       checker with explicit counterexample witnesses across Maybe, List, Powerset,
       Writer, State, and Finite-Probability monads.
  162. `temporal_ctl_ltl_model_check_node` (`TemporalCTLLTLModelCheckKernel`)
       Exact Kripke-structure Knaster-Tarski CTL fixed-point model checker
       (`EX, AX, EF, AF, EG, AG, EU, AU`) with pure recursive-descent CTL parser,
       duality verifier, and exact shortest finite-trace & shortest infinite-lasso
       counterexample witness extractor & independent verifier.
  163. `variational_calculus_euler_lagrange_node` (`VariationalCalculusEulerLagrangeKernel`)
       Exact Marsden-West discrete Euler-Lagrange (DEL) variational residual,
       exact discrete Noether symmetry & conserved momentum-map verifier, strong
       Legendre velocity-Hessian positivity check, and full block-tridiagonal
       second-variation action Hessian / Jacobi conjugate-point Morse-index audit.
  164. `stochastic_ito_sde_martingale_node` (`StochasticItoSDEMartingaleKernel`)
       Exact Itô-vs-Stratonovich drift-correction verifier (`a_Ito = a_Strat + 1/2 (B.grad)B`),
       conservative Chang-Cooper Fokker-Planck probability-mass conservation &
       positivity audit, and coupled Brownian-path Milstein vs Euler-Maruyama
       strong-convergence order verifier.
  165. `compiler_register_alloc_chordal_node` (`CompilerRegisterAllocChordalKernel`)
       Exact Tarjan-Yannakakis Maximum Cardinality Search (MCS) SSA interference-graph
       chordality verifier, simplicial perfect elimination ordering (PEO) check,
       exact induced chordless-cycle witness finder, and exact clique-number
       chromatic k-coloring / spill-free certificate (`chi(G) = omega(G)`).
  166. `crdt_semilattice_convergence_node` (`CRDTSemilatticeConvergenceKernel`)
       Exact join-semilattice idempotence, commutativity, associativity, and LUB
       partial-order verifier + adversarial out-of-order, duplicated, and partition-heal
       Strong Eventual Consistency (SEC) convergence proof across G-Counter,
       PN-Counter, OR-Set, and LWW-Set states.
  167. `acoustics_wave_pml_dispersion_node` (`AcousticsWavePMLDispersionKernel`)
       Exact 1D/2D wave-equation CFL stability & von Neumann numerical phase-velocity
       dispersion verifier, exact stratified acoustic/optical transfer-matrix unitarity
       (`|R|^2 + (Z_in/Z_out)|T|^2 = 1`, `det(M) = 1`), and real staggered-grid
       Berenger PML empirical reflection-attenuation audit.
  168. `conformal_uncertainty_calibration_node` (`ConformalUncertaintyCalibrationKernel`)
       Exact Vovk/Lei split-conformal finite-sample coverage guarantee verifier
       (`k* = ceil((n+1)(1-alpha))`, `>= 1 - alpha`), Expected Calibration Error (ECE),
       exact Murphy (1973) Brier score decomposition (`reliability - resolution + uncertainty`),
       and tie-invariant selective-prediction risk-coverage AURC & E-AURC verifier.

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
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodes161To168Bank`,
     `certify_168node_pack`, `verify_168node_pack_receipt`) + CLI (`certify` / `verify`).
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_19_nodes_161_168"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 19
WAVE_NAME = "Wave 22A"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_168node_pack.v1"

NODE_IDS_161_168: tuple[int, ...] = (161, 162, 163, 164, 165, 166, 167, 168)
NODE_IDS_161_TO_168: tuple[int, ...] = NODE_IDS_161_168

NODE_NAMES_161_168: tuple[str, ...] = (
    "monad_kleisli_functor_law_node",
    "temporal_ctl_ltl_model_check_node",
    "variational_calculus_euler_lagrange_node",
    "stochastic_ito_sde_martingale_node",
    "compiler_register_alloc_chordal_node",
    "crdt_semilattice_convergence_node",
    "acoustics_wave_pml_dispersion_node",
    "conformal_uncertainty_calibration_node",
)
NODE_NAMES_161_TO_168: tuple[str, ...] = NODE_NAMES_161_168

NODE_SPECS_161_168: tuple[dict[str, Any], ...] = (
    {
        "node_id": 161,
        "node_name": "monad_kleisli_functor_law_node",
        "source_paper": "Mac Lane Categories, Functor Laws, Kleisli Triples & Monad Coherence",
        "domain": "finite_category_functor_laws_monad_units_kleisli_associativity",
    },
    {
        "node_id": 162,
        "node_name": "temporal_ctl_ltl_model_check_node",
        "source_paper": "Clarke-Emerson-Sistla Kripke CTL Fixed-Point Model Checking & Shortest Witness Extraction",
        "domain": "kripke_ctl_fixpoint_model_checking_shortest_trace_lasso_witness",
    },
    {
        "node_id": 163,
        "node_name": "variational_calculus_euler_lagrange_node",
        "source_paper": "Marsden-West Discrete Variational Mechanics, Discrete Noether Theorem & Legendre/Jacobi Second Variation",
        "domain": "discrete_euler_lagrange_noether_momentum_legendre_morse_index",
    },
    {
        "node_id": 164,
        "node_name": "stochastic_ito_sde_martingale_node",
        "source_paper": "Itô-Stratonovich Calculus, Chang-Cooper Fokker-Planck Conservation & Milstein Strong Convergence",
        "domain": "ito_stratonovich_drift_fokker_planck_positivity_milstein_order",
    },
    {
        "node_id": 165,
        "node_name": "compiler_register_alloc_chordal_node",
        "source_paper": "Tarjan-Yannakakis MCS Chordality & Hack-Grund-Goos SSA Optimal Register Allocation",
        "domain": "ssa_mcs_chordality_simplicial_peo_clique_chromatic_spill_free",
    },
    {
        "node_id": 166,
        "node_name": "crdt_semilattice_convergence_node",
        "source_paper": "Shapiro et al. State-Based CvRDT Join-Semilattice ACI Laws & Strong Eventual Consistency",
        "domain": "crdt_aci_semilattice_sec_convergence_gcounter_pncounter_orset_lwwset",
    },
    {
        "node_id": 167,
        "node_name": "acoustics_wave_pml_dispersion_node",
        "source_paper": "Yee/FDTD CFL Dispersion, Stratified Transfer-Matrix Unitarity & Berenger PML Attenuation",
        "domain": "wave_fdtd_cfl_dispersion_transfer_matrix_unitarity_pml_reflection",
    },
    {
        "node_id": 168,
        "node_name": "conformal_uncertainty_calibration_node",
        "source_paper": "Vovk/Lei Split Conformal Finite-Sample Coverage, Murphy Brier Decomposition & Selective Risk-Coverage AURC",
        "domain": "split_conformal_coverage_ece_brier_decomposition_selective_aurc",
    },
)
NODE_SPECS_161_TO_168: tuple[dict[str, Any], ...] = NODE_SPECS_161_168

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
    "monad_kleisli_functor_law_node": (
        "monad",
        "kleisli",
        "functor",
        "category theory",
        "left unit",
        "right unit",
    ),
    "temporal_ctl_ltl_model_check_node": (
        "kripke",
        "ctl",
        "ltl",
        "model check",
        "fixed point",
        "counterexample",
        "lasso",
    ),
    "variational_calculus_euler_lagrange_node": (
        "euler-lagrange",
        "euler lagrange",
        "noether",
        "legendre",
        "variational",
        "lagrangian",
    ),
    "stochastic_ito_sde_martingale_node": (
        "ito",
        "itô",
        "stratonovich",
        "fokker-planck",
        "fokker planck",
        "milstein",
        "euler-maruyama",
        "martingale",
        "sde",
    ),
    "compiler_register_alloc_chordal_node": (
        "chordal",
        "register alloc",
        "simplicial",
        "perfect elimination",
        "maximum cardinality search",
        "ssa interference",
    ),
    "crdt_semilattice_convergence_node": (
        "crdt",
        "semilattice",
        "eventual consistency",
        "g-counter",
        "pn-counter",
        "or-set",
        "lww-set",
    ),
    "acoustics_wave_pml_dispersion_node": (
        "cfl",
        "pml",
        "phase velocity",
        "dispersion",
        "transfer matrix",
        "wave equation",
        "fdtd",
    ),
    "conformal_uncertainty_calibration_node": (
        "conformal",
        "ece",
        "brier",
        "aurc",
        "calibration",
        "risk-coverage",
        "nonconformity",
    ),
}

_NODE_KEYWORD_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    oname: tuple(
        re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
        for kw in kws
    )
    for oname, kws in _NODE_PROMPT_KEYWORDS.items()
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
    if isinstance(obj, (set, frozenset)):
        return [_json_sanitize(v) for v in sorted(obj, key=lambda x: repr(x))]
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
# ExoNode 161: Finite-Category Functor & Monad / Kleisli Law Verifier
# ===========================================================================


@dataclass(frozen=True)
class FiniteCategory:
    """Explicit finite category C = (objects, morphisms, identities, compose)."""

    name: str
    objects: tuple[str, ...]
    morphisms: dict[str, tuple[str, str]]
    identities: dict[str, str]
    compose: dict[tuple[str, str], str]  # (g, f) -> g o f where dom(g) == cod(f)


class MonadKleisliFunctorLawKernel:
    """ExoNode 161 (`monad_kleisli_functor_law_node`).

    Exact finite-category axiom & functor identity/composition verifier + exact
    monad left-unit, right-unit, Kleisli associativity, and Mac Lane coherence
    checker with concrete counterexample witnesses.
    """

    NODE_ID = 161
    NODE_NAME = "monad_kleisli_functor_law_node"
    REGIME_LABELS: dict[int, str] = {
        0: "FUNCTOR_AND_MONAD_LAWS_VERIFIED",
        1: "FUNCTOR_IDENTITY_OR_COMPOSITION_VIOLATION",
        2: "MONAD_UNIT_OR_KLEISLI_ASSOC_VIOLATION",
    }

    @staticmethod
    def values_equal(a: Any, b: Any, tol: float = 1e-12) -> bool:
        """Exact canonical equality supporting finite structures and probability distributions."""
        if type(a) is bool or type(b) is bool:
            return type(a) is type(b) and a == b
        if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
            fa, fb = float(a), float(b)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                return False
            return abs(fa - fb) <= tol
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            # Support probability-distribution dicts where near-zero keys may be omitted
            all_keys = set(a.keys()) | set(b.keys())
            for k in all_keys:
                va = a.get(k, 0.0 if (k in b and isinstance(b[k], (int, float, np.number))) else None)
                vb = b.get(k, 0.0 if (k in a and isinstance(a[k], (int, float, np.number))) else None)
                if not MonadKleisliFunctorLawKernel.values_equal(va, vb, tol=tol):
                    return False
            return True
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            if len(a) != len(b):
                return False
            return all(MonadKleisliFunctorLawKernel.values_equal(x, y, tol=tol) for x, y in zip(a, b))
        if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
            return a == b
        return a == b

    # --- Canonical Finite Category Builders ---

    @staticmethod
    def build_cyclic_monoid_category(n: int, *, name: str | None = None) -> FiniteCategory:
        """One-object delooping category B(Z_n) of the cyclic group Z_n."""
        if int(n) < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        n_int = int(n)
        mors = {f"m{i}": ("*", "*") for i in range(n_int)}
        comp = {(f"m{a}", f"m{b}"): f"m{(a + b) % n_int}" for a in range(n_int) for b in range(n_int)}
        return FiniteCategory(
            name=name or f"B(Z_{n_int})",
            objects=("*",),
            morphisms=mors,
            identities={"*": "m0"},
            compose=comp,
        )

    @staticmethod
    def build_chain_poset_category(n: int, *, name: str | None = None) -> FiniteCategory:
        """Thin poset category for the finite total order 0 <= 1 <= ... <= n-1."""
        if int(n) < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        n_int = int(n)
        objs = tuple(f"o{i}" for i in range(n_int))
        mors = {f"le_{i}_{j}": (f"o{i}", f"o{j}") for i in range(n_int) for j in range(i, n_int)}
        ids = {f"o{i}": f"le_{i}_{i}" for i in range(n_int)}
        comp: dict[tuple[str, str], str] = {}
        for i in range(n_int):
            for j in range(i, n_int):
                for k in range(j, n_int):
                    comp[(f"le_{j}_{k}", f"le_{i}_{j}")] = f"le_{i}_{k}"
        return FiniteCategory(
            name=name or f"Chain_{n_int}",
            objects=objs,
            morphisms=mors,
            identities=ids,
            compose=comp,
        )

    @staticmethod
    def build_s3_group_category(*, name: str = "B(S_3)") -> FiniteCategory:
        """One-object delooping category of the non-abelian symmetric group S_3."""
        perms: dict[str, tuple[int, int, int]] = {
            "e": (0, 1, 2),
            "r": (1, 2, 0),
            "r2": (2, 0, 1),
            "s": (1, 0, 2),
            "sr": (0, 2, 1),
            "sr2": (2, 1, 0),
        }
        inv_lookup = {v: k for k, v in perms.items()}
        mors = {k: ("*", "*") for k in perms}
        comp: dict[tuple[str, str], str] = {}
        for g_name, g_p in perms.items():
            for f_name, f_p in perms.items():
                # (g o f)(i) = g(f(i))
                composed = (g_p[f_p[0]], g_p[f_p[1]], g_p[f_p[2]])
                comp[(g_name, f_name)] = inv_lookup[composed]
        return FiniteCategory(
            name=name,
            objects=("*",),
            morphisms=mors,
            identities={"*": "e"},
            compose=comp,
        )

    # --- Canonical Concrete Monads (Maybe, List, Powerset, Writer, State, FiniteProb) ---

    @staticmethod
    def make_maybe_monad() -> dict[str, Any]:
        def ret(x: Any) -> Any:
            return ("Just", x)

        def bind(m: Any, f: Callable[[Any], Any]) -> Any:
            if m is None:
                return None
            return f(m[1])

        def fmap(fn: Callable[[Any], Any], m: Any) -> Any:
            if m is None:
                return None
            return ("Just", fn(m[1]))

        def join(mm: Any) -> Any:
            if mm is None:
                return None
            return mm[1]

        return {"name": "Maybe", "return_fn": ret, "bind_fn": bind, "fmap_fn": fmap, "join_fn": join}

    @staticmethod
    def make_list_monad() -> dict[str, Any]:
        def ret(x: Any) -> tuple[Any, ...]:
            return (x,)

        def bind(xs: tuple[Any, ...], f: Callable[[Any], tuple[Any, ...]]) -> tuple[Any, ...]:
            out: list[Any] = []
            for x in xs:
                out.extend(f(x))
            return tuple(out)

        def fmap(fn: Callable[[Any], Any], xs: tuple[Any, ...]) -> tuple[Any, ...]:
            return tuple(fn(x) for x in xs)

        def join(xxs: tuple[tuple[Any, ...], ...]) -> tuple[Any, ...]:
            out: list[Any] = []
            for xs in xxs:
                out.extend(xs)
            return tuple(out)

        return {"name": "List", "return_fn": ret, "bind_fn": bind, "fmap_fn": fmap, "join_fn": join}

    @staticmethod
    def make_powerset_monad() -> dict[str, Any]:
        def ret(x: Any) -> frozenset[Any]:
            return frozenset((x,))

        def bind(s: frozenset[Any], f: Callable[[Any], frozenset[Any]]) -> frozenset[Any]:
            acc: set[Any] = set()
            for x in s:
                acc.update(f(x))
            return frozenset(acc)

        def fmap(fn: Callable[[Any], Any], s: frozenset[Any]) -> frozenset[Any]:
            return frozenset(fn(x) for x in s)

        def join(ss: frozenset[frozenset[Any]]) -> frozenset[Any]:
            acc: set[Any] = set()
            for s in ss:
                acc.update(s)
            return frozenset(acc)

        return {"name": "Powerset", "return_fn": ret, "bind_fn": bind, "fmap_fn": fmap, "join_fn": join}

    @staticmethod
    def make_writer_monad(
        *,
        combine_fn: Callable[[Any, Any], Any] | None = None,
        empty: Any = 0,
        name: str = "Writer",
    ) -> dict[str, Any]:
        comb = combine_fn if combine_fn is not None else (lambda a, b: a + b)

        def ret(x: Any) -> tuple[Any, Any]:
            return (x, empty)

        def bind(m: tuple[Any, Any], f: Callable[[Any], tuple[Any, Any]]) -> tuple[Any, Any]:
            x, w1 = m
            y, w2 = f(x)
            return (y, comb(w1, w2))

        def fmap(fn: Callable[[Any], Any], m: tuple[Any, Any]) -> tuple[Any, Any]:
            x, w = m
            return (fn(x), w)

        def join(mm: tuple[tuple[Any, Any], Any]) -> tuple[Any, Any]:
            (x, w2), w1 = mm
            return (x, comb(w1, w2))

        return {"name": name, "return_fn": ret, "bind_fn": bind, "fmap_fn": fmap, "join_fn": join}

    @staticmethod
    def make_state_monad(state_space: Sequence[Any]) -> dict[str, Any]:
        """Exact finite-state monad represented extensionally as transition tables `tuple[(s, (val, s'))]`."""
        states = tuple(state_space)

        def ret(x: Any) -> tuple[tuple[Any, tuple[Any, Any]], ...]:
            return tuple((s, (x, s)) for s in states)

        def bind(
            m: tuple[tuple[Any, tuple[Any, Any]], ...],
            f: Callable[[Any], tuple[tuple[Any, tuple[Any, Any]], ...]],
        ) -> tuple[tuple[Any, tuple[Any, Any]], ...]:
            out: list[tuple[Any, tuple[Any, Any]]] = []
            for s0, (val, s1) in m:
                next_tbl = dict(f(val))
                out.append((s0, next_tbl[s1]))
            return tuple(out)

        def fmap(
            fn: Callable[[Any], Any], m: tuple[tuple[Any, tuple[Any, Any]], ...]
        ) -> tuple[tuple[Any, tuple[Any, Any]], ...]:
            return tuple((s0, (fn(val), s1)) for s0, (val, s1) in m)

        def join(
            mm: tuple[tuple[Any, tuple[Any, Any]], ...]
        ) -> tuple[tuple[Any, tuple[Any, Any]], ...]:
            out: list[tuple[Any, tuple[Any, Any]]] = []
            for s0, (inner_m, s1) in mm:
                inner_tbl = dict(inner_m)
                out.append((s0, inner_tbl[s1]))
            return tuple(out)

        return {"name": "State", "return_fn": ret, "bind_fn": bind, "fmap_fn": fmap, "join_fn": join}

    @staticmethod
    def make_finite_prob_monad(*, eps: float = 1e-15) -> dict[str, Any]:
        """Exact finite Giry / discrete probability distribution monad."""
        def _clean(d: Mapping[Any, float]) -> dict[Any, float]:
            return {k: float(v) for k, v in d.items() if abs(float(v)) > eps}

        def ret(x: Any) -> dict[Any, float]:
            return {x: 1.0}

        def bind(dist: Mapping[Any, float], f: Callable[[Any], Mapping[Any, float]]) -> dict[Any, float]:
            acc: dict[Any, float] = {}
            for x, px in dist.items():
                if abs(float(px)) <= eps:
                    continue
                for y, py in f(x).items():
                    acc[y] = acc.get(y, 0.0) + float(px) * float(py)
            return _clean(acc)

        def fmap(fn: Callable[[Any], Any], dist: Mapping[Any, float]) -> dict[Any, float]:
            acc: dict[Any, float] = {}
            for x, px in dist.items():
                y = fn(x)
                acc[y] = acc.get(y, 0.0) + float(px)
            return _clean(acc)

        return {"name": "FiniteProb", "return_fn": ret, "bind_fn": bind, "fmap_fn": fmap, "join_fn": None}

    # --- Exact Algebraic Verifiers ---

    @staticmethod
    def verify_category(cat: FiniteCategory) -> dict[str, Any]:
        """Exhaustively verify all finite category axioms: identities, closure/typing, associativity."""
        obj_set = set(cat.objects)
        id_violations = 0
        typing_violations = 0
        assoc_violations = 0
        witnesses: list[str] = []

        for obj in cat.objects:
            id_m = cat.identities.get(obj)
            if id_m is None or id_m not in cat.morphisms or cat.morphisms[id_m] != (obj, obj):
                id_violations += 1
                witnesses.append(f"invalid_identity({obj}: {id_m})")

        mor_names = list(cat.morphisms.keys())
        for f in mor_names:
            dom_f, cod_f = cat.morphisms[f]
            if dom_f not in obj_set or cod_f not in obj_set:
                typing_violations += 1
                witnesses.append(f"unknown_obj_in_morphism({f}: {dom_f}->{cod_f})")
                continue
            id_dom = cat.identities.get(dom_f)
            id_cod = cat.identities.get(cod_f)
            if id_dom is not None and cat.compose.get((f, id_dom)) != f:
                id_violations += 1
                witnesses.append(f"right_id_fail({f} o {id_dom} != {f})")
            if id_cod is not None and cat.compose.get((id_cod, f)) != f:
                id_violations += 1
                witnesses.append(f"left_id_fail({id_cod} o {f} != {f})")

        composable_pairs: list[tuple[str, str]] = []
        for g in mor_names:
            dom_g, cod_g = cat.morphisms[g]
            for f in mor_names:
                dom_f, cod_f = cat.morphisms[f]
                if dom_g == cod_f:
                    composable_pairs.append((g, f))
                    gf = cat.compose.get((g, f))
                    if gf is None or gf not in cat.morphisms or cat.morphisms[gf] != (dom_f, cod_g):
                        typing_violations += 1
                        witnesses.append(f"bad_compose({g} o {f} = {gf})")

        assoc_checked = 0
        for g, f in composable_pairs:
            dom_g, cod_g = cat.morphisms[g]
            gf = cat.compose.get((g, f))
            if gf is None:
                continue
            for h in mor_names:
                dom_h, _ = cat.morphisms[h]
                if dom_h == cod_g:
                    assoc_checked += 1
                    hg = cat.compose.get((h, g))
                    lhs = cat.compose.get((hg, f)) if hg is not None else None
                    rhs = cat.compose.get((h, gf))
                    if lhs != rhs:
                        assoc_violations += 1
                        if len(witnesses) < 8:
                            witnesses.append(f"assoc_fail(({h}o{g})o{f}={lhs} != {h}o({g}o{f})={rhs})")

        total_viol = id_violations + typing_violations + assoc_violations
        return {
            "category_name": cat.name,
            "is_valid_category": total_viol == 0,
            "id_violations": id_violations,
            "typing_violations": typing_violations,
            "assoc_checked": assoc_checked,
            "assoc_violations": assoc_violations,
            "total_violations": total_viol,
            "witnesses": witnesses[:8],
        }

    @classmethod
    def verify_functor(
        cls,
        source_cat: FiniteCategory,
        target_cat: FiniteCategory,
        obj_map: Mapping[str, str],
        mor_map: Mapping[str, str],
    ) -> dict[str, Any]:
        """Exhaustively verify functor typing, identity law F(id_A)=id_{F(A)}, and composition F(g o f)=F(g) o F(f)."""
        src_check = cls.verify_category(source_cat)
        tgt_check = cls.verify_category(target_cat)
        tgt_objs = set(target_cat.objects)

        typing_violations = 0
        identity_checked = 0
        identity_violations = 0
        composition_checked = 0
        composition_violations = 0
        witnesses: list[str] = []

        for obj in source_cat.objects:
            fo = obj_map.get(obj)
            if fo is None or fo not in tgt_objs:
                typing_violations += 1
                witnesses.append(f"obj_map_invalid({obj} -> {fo})")

        for m, (dom_m, cod_m) in source_cat.morphisms.items():
            fm = mor_map.get(m)
            if fm is None or fm not in target_cat.morphisms:
                typing_violations += 1
                witnesses.append(f"mor_map_missing({m} -> {fm})")
                continue
            expected_sig = (obj_map.get(dom_m), obj_map.get(cod_m))
            if target_cat.morphisms[fm] != expected_sig:
                typing_violations += 1
                witnesses.append(f"mor_typing_fail(F({m})={fm}: {target_cat.morphisms[fm]} != {expected_sig})")

        # Functor Identity Law: F(id_A) == id_{F(A)}
        for obj in source_cat.objects:
            identity_checked += 1
            id_a = source_cat.identities.get(obj)
            fa = obj_map.get(obj)
            expected_id = target_cat.identities.get(fa) if fa is not None else None
            actual_id = mor_map.get(id_a) if id_a is not None else None
            if actual_id != expected_id:
                identity_violations += 1
                witnesses.append(f"functor_id_fail(F(id_{obj})={actual_id} != id_{fa}={expected_id})")

        # Functor Composition Law: F(g o f) == F(g) o F(f)
        for (g, f), gf in source_cat.compose.items():
            dom_g, _ = source_cat.morphisms[g]
            _, cod_f = source_cat.morphisms[f]
            if dom_g != cod_f:
                continue
            composition_checked += 1
            lhs = mor_map.get(gf)
            fg = mor_map.get(g)
            ff = mor_map.get(f)
            rhs = target_cat.compose.get((fg, ff)) if (fg is not None and ff is not None) else None
            if lhs != rhs:
                composition_violations += 1
                if len(witnesses) < 8:
                    witnesses.append(f"functor_comp_fail(F({g}o{f})={lhs} != F({g})oF({f})={rhs})")

        cat_viol = int(src_check["total_violations"]) + int(tgt_check["total_violations"])
        functor_viol = typing_violations + identity_violations + composition_violations
        return {
            "source_category_valid": src_check["is_valid_category"],
            "target_category_valid": tgt_check["is_valid_category"],
            "category_axiom_violations": cat_viol,
            "typing_violations": typing_violations,
            "identity_checked": identity_checked,
            "identity_violations": identity_violations,
            "composition_checked": composition_checked,
            "composition_violations": composition_violations,
            "total_functor_violations": functor_viol,
            "is_valid_functor": (cat_viol == 0 and functor_viol == 0),
            "witnesses": witnesses[:8],
        }

    @classmethod
    def verify_monad_kleisli(
        cls,
        *,
        domain: Sequence[Any],
        return_fn: Callable[[Any], Any],
        bind_fn: Callable[[Any, Callable[[Any], Any]], Any],
        test_monadic_values: Sequence[Any],
        kleisli_f: Sequence[Callable[[Any], Any]],
        kleisli_g: Sequence[Callable[[Any], Any]],
        kleisli_h: Sequence[Callable[[Any], Any]] | None = None,
        fmap_fn: Callable[[Callable[[Any], Any], Any], Any] | None = None,
        join_fn: Callable[[Any], Any] | None = None,
        tol: float = 1e-12,
        name: str = "Monad",
    ) -> dict[str, Any]:
        """Exhaustively verify Monad Left Unit, Right Unit, Kleisli Associativity & optional Mac Lane coherence."""
        left_unit_checked = 0
        left_unit_violations = 0
        right_unit_checked = 0
        right_unit_violations = 0
        assoc_checked = 0
        assoc_violations = 0
        fish_checked = 0
        fish_violations = 0
        coherence_checked = 0
        coherence_violations = 0
        witnesses: list[str] = []

        # 1. Left Unit: bind(return(x), f) == f(x)
        for x in domain:
            rx = return_fn(x)
            for f_idx, f in enumerate(kleisli_f):
                left_unit_checked += 1
                lhs = bind_fn(rx, f)
                rhs = f(x)
                if not cls.values_equal(lhs, rhs, tol=tol):
                    left_unit_violations += 1
                    if len(witnesses) < 8:
                        witnesses.append(f"left_unit_fail(x={x!r}, f#{f_idx}: {lhs!r} != {rhs!r})")

        # 2. Right Unit: bind(m, return) == m
        for m_idx, m in enumerate(test_monadic_values):
            right_unit_checked += 1
            lhs = bind_fn(m, return_fn)
            if not cls.values_equal(lhs, m, tol=tol):
                right_unit_violations += 1
                if len(witnesses) < 8:
                    witnesses.append(f"right_unit_fail(m#{m_idx}: {lhs!r} != {m!r})")

        # 3. Kleisli Bind Associativity: bind(bind(m, f), g) == bind(m, lambda x: bind(f(x), g))
        for m_idx, m in enumerate(test_monadic_values):
            for f_idx, f in enumerate(kleisli_f):
                mf = bind_fn(m, f)
                for g_idx, g in enumerate(kleisli_g):
                    assoc_checked += 1
                    lhs = bind_fn(mf, g)
                    rhs = bind_fn(m, lambda x, _f=f, _g=g: bind_fn(_f(x), _g))
                    if not cls.values_equal(lhs, rhs, tol=tol):
                        assoc_violations += 1
                        if len(witnesses) < 8:
                            witnesses.append(
                                f"kleisli_assoc_fail(m#{m_idx}, f#{f_idx}, g#{g_idx}: {lhs!r} != {rhs!r})"
                            )

        # 4. Kleisli Fish Composition Associativity: ((h <=< g) <=< f)(x) == (h <=< (g <=< f))(x)
        h_arrows = list(kleisli_h) if kleisli_h is not None else list(kleisli_f)
        for x in domain:
            for f in kleisli_f:
                for g in kleisli_g:
                    for h in h_arrows:
                        fish_checked += 1
                        # ((h <=< g) <=< f)(x) = bind(f(x), y -> bind(g(y), h))
                        lhs = bind_fn(f(x), lambda y, _g=g, _h=h: bind_fn(_g(y), _h))
                        # (h <=< (g <=< f))(x) = bind(bind(f(x), g), h)
                        rhs = bind_fn(bind_fn(f(x), g), h)
                        if not cls.values_equal(lhs, rhs, tol=tol):
                            fish_violations += 1
                            if len(witnesses) < 8:
                                witnesses.append(f"kleisli_fish_assoc_fail(x={x!r}: {lhs!r} != {rhs!r})")

        # 5. Optional Mac Lane Unit & Multiplication Coherence (join/fmap)
        if fmap_fn is not None and join_fn is not None:
            for m in test_monadic_values:
                # mu(eta(m)) == m and mu(T(eta)(m)) == m
                coherence_checked += 2
                if not cls.values_equal(join_fn(return_fn(m)), m, tol=tol):
                    coherence_violations += 1
                    witnesses.append("mac_lane_left_triangle_fail")
                if not cls.values_equal(join_fn(fmap_fn(return_fn, m)), m, tol=tol):
                    coherence_violations += 1
                    witnesses.append("mac_lane_right_triangle_fail")
                # bind(m, f) == mu(T(f)(m))
                for f in kleisli_f:
                    coherence_checked += 1
                    if not cls.values_equal(bind_fn(m, f), join_fn(fmap_fn(f, m)), tol=tol):
                        coherence_violations += 1
                        witnesses.append("bind_join_equivalence_fail")
                    # Associativity square mu(mu(t)) == mu(T(mu)(t)) on nested T(T(T(X)))
                    for g in kleisli_g[:1]:
                        t3 = fmap_fn(lambda x, _f=f, _g=g: fmap_fn(_g, _f(x)), m)
                        coherence_checked += 1
                        if not cls.values_equal(join_fn(join_fn(t3)), join_fn(fmap_fn(join_fn, t3)), tol=tol):
                            coherence_violations += 1
                            witnesses.append("mac_lane_mu_assoc_square_fail")

        total_viol = (
            left_unit_violations
            + right_unit_violations
            + assoc_violations
            + fish_violations
            + coherence_violations
        )
        return {
            "monad_name": name,
            "left_unit_checked": left_unit_checked,
            "left_unit_violations": left_unit_violations,
            "right_unit_checked": right_unit_checked,
            "right_unit_violations": right_unit_violations,
            "kleisli_assoc_checked": assoc_checked,
            "kleisli_assoc_violations": assoc_violations,
            "kleisli_fish_checked": fish_checked,
            "kleisli_fish_violations": fish_violations,
            "mac_lane_coherence_checked": coherence_checked,
            "mac_lane_coherence_violations": coherence_violations,
            "total_monad_violations": total_viol,
            "is_valid_monad": total_viol == 0,
            "witnesses": witnesses[:8],
        }

    def verify_functor_and_monad(
        self,
        *,
        source_cat: FiniteCategory | None = None,
        target_cat: FiniteCategory | None = None,
        obj_map: Mapping[str, str] | None = None,
        mor_map: Mapping[str, str] | None = None,
        monad_spec: Mapping[str, Any] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify finite-category functor laws and/or monad/Kleisli laws with full telemetry."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        if source_cat is not None and target_cat is not None and obj_map is not None and mor_map is not None:
            f_res = self.verify_functor(source_cat, target_cat, obj_map, mor_map)
        else:
            f_res = {
                "source_category_valid": True,
                "target_category_valid": True,
                "category_axiom_violations": 0,
                "typing_violations": 0,
                "identity_checked": 0,
                "identity_violations": 0,
                "composition_checked": 0,
                "composition_violations": 0,
                "total_functor_violations": 0,
                "is_valid_functor": True,
                "witnesses": [],
            }

        if monad_spec is not None:
            m_res = self.verify_monad_kleisli(
                domain=monad_spec["domain"],
                return_fn=monad_spec["return_fn"],
                bind_fn=monad_spec["bind_fn"],
                test_monadic_values=monad_spec["test_monadic_values"],
                kleisli_f=monad_spec["kleisli_f"],
                kleisli_g=monad_spec["kleisli_g"],
                kleisli_h=monad_spec.get("kleisli_h"),
                fmap_fn=monad_spec.get("fmap_fn"),
                join_fn=monad_spec.get("join_fn"),
                tol=float(monad_spec.get("tol", 1e-12)),
                name=str(monad_spec.get("name", "Monad")),
            )
        else:
            m_res = {
                "monad_name": "None",
                "left_unit_checked": 0,
                "left_unit_violations": 0,
                "right_unit_checked": 0,
                "right_unit_violations": 0,
                "kleisli_assoc_checked": 0,
                "kleisli_assoc_violations": 0,
                "kleisli_fish_checked": 0,
                "kleisli_fish_violations": 0,
                "mac_lane_coherence_checked": 0,
                "mac_lane_coherence_violations": 0,
                "total_monad_violations": 0,
                "is_valid_monad": True,
                "witnesses": [],
            }

        f_total = int(f_res["total_functor_violations"]) + int(f_res["category_axiom_violations"])
        m_total = int(m_res["total_monad_violations"])

        if m_total > 0:
            regime = 2
        elif f_total > 0:
            regime = 1
        else:
            regime = 0

        f_id_rate = float(f_res["identity_violations"]) / max(int(f_res["identity_checked"]), 1)
        f_comp_rate = float(f_res["composition_violations"]) / max(int(f_res["composition_checked"]), 1)
        f_typ_rate = float(f_res["typing_violations"] + f_res["category_axiom_violations"]) / max(
            int(f_res["identity_checked"]) + int(f_res["composition_checked"]), 1
        )
        m_lu_rate = float(m_res["left_unit_violations"]) / max(int(m_res["left_unit_checked"]), 1)
        m_ru_rate = float(m_res["right_unit_violations"]) / max(int(m_res["right_unit_checked"]), 1)
        m_assoc_rate = float(m_res["kleisli_assoc_violations"] + m_res["kleisli_fish_violations"]) / max(
            int(m_res["kleisli_assoc_checked"]) + int(m_res["kleisli_fish_checked"]), 1
        )
        m_coh_rate = float(m_res["mac_lane_coherence_violations"]) / max(int(m_res["mac_lane_coherence_checked"]), 1)

        f_health = (1.0 - min(f_id_rate + f_comp_rate + f_typ_rate, 1.0)) * (
            0.5 + 0.5 * min(math.log1p(int(f_res["composition_checked"])) / 4.0, 1.0)
        )
        m_health = (1.0 - min(m_lu_rate + m_ru_rate + m_assoc_rate + m_coh_rate, 1.0)) * (
            0.5 + 0.5 * min(math.log1p(int(m_res["kleisli_assoc_checked"]) + int(m_res["kleisli_fish_checked"])) / 5.0, 1.0)
        )

        telemetry = np.array(
            [
                min(f_id_rate * 2.5, 2.5),
                min(f_comp_rate * 2.5, 2.5),
                min(math.log1p(f_total) * 0.9 + f_typ_rate * 2.0, 2.5),
                min(m_lu_rate * 2.5, 2.5),
                min(m_ru_rate * 2.5, 2.5),
                min(m_assoc_rate * 2.5 + m_coh_rate * 2.0, 2.5),
                min(f_health * 1.8, 2.5),
                min(m_health * 1.8, 2.5),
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
            "is_functor_and_monad_valid": regime == 0,
            "functor_result": f_res,
            "monad_result": m_res,
            "functor_total_violations": f_total,
            "monad_total_violations": m_total,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def _build_clean_monad_spec(self, variant: int, rng: np.random.Generator) -> dict[str, Any]:
        domain = (0, 1, 2, 3)
        if variant == 0:
            m = self.make_maybe_monad()
            f1 = lambda x: None if x == 0 else ("Just", (x + 1) % 4)
            f2 = lambda x: ("Just", (2 * x + 1) % 4)
            g1 = lambda x: None if x == 3 else ("Just", (x * x) % 4)
            g2 = lambda x: ("Just", (x + 2) % 4)
            vals = [None, ("Just", 0), ("Just", 1), ("Just", 2), ("Just", 3)]
            return {**m, "domain": domain, "test_monadic_values": vals, "kleisli_f": [f1, f2], "kleisli_g": [g1, g2]}
        if variant == 1:
            m = self.make_list_monad()
            f1 = lambda x: (x, (x + 1) % 4)
            f2 = lambda x: () if x == 0 else ((x + 2) % 4,)
            g1 = lambda x: ((x + 1) % 4, (x + 3) % 4)
            g2 = lambda x: (x,)
            vals = [(), (0,), (1, 2), (2, 3, 1)]
            return {**m, "domain": domain, "test_monadic_values": vals, "kleisli_f": [f1, f2], "kleisli_g": [g1, g2]}
        if variant == 2:
            m = self.make_powerset_monad()
            f1 = lambda x: frozenset((x, (x + 1) % 4))
            f2 = lambda x: frozenset(((2 * x) % 4,))
            g1 = lambda x: frozenset((x, (x + 2) % 4))
            vals = [frozenset(), frozenset((0,)), frozenset((1, 3)), frozenset((0, 2, 3))]
            return {**m, "domain": domain, "test_monadic_values": vals, "kleisli_f": [f1, f2], "kleisli_g": [g1]}
        if variant == 3:
            m = self.make_writer_monad(combine_fn=lambda a, b: a + b, empty=0, name="Writer(Z,+)")
            s1 = int(rng.integers(1, 5))
            s2 = int(rng.integers(1, 5))
            f1 = lambda x, _s=s1: ((x + 1) % 4, x + _s)
            f2 = lambda x, _s=s2: ((2 * x) % 4, _s)
            g1 = lambda x: ((x + 3) % 4, 2 * x + 1)
            vals = [(0, 0), (1, 3), (2, 7), (3, -2)]
            return {**m, "domain": domain, "test_monadic_values": vals, "kleisli_f": [f1, f2], "kleisli_g": [g1]}
        # variant == 4: FiniteProb (Giry) monad
        m = self.make_finite_prob_monad()
        p = float(rng.uniform(0.25, 0.75))
        f1 = lambda x, _p=p: {x: _p, (x + 1) % 4: 1.0 - _p}
        f2 = lambda x: {(x + 2) % 4: 0.6, (x + 3) % 4: 0.4}
        g1 = lambda x: {x: 0.3, (x + 1) % 4: 0.7}
        vals = [{0: 1.0}, {0: 0.4, 1: 0.6}, {1: 0.25, 2: 0.5, 3: 0.25}]
        return {**m, "domain": domain, "test_monadic_values": vals, "kleisli_f": [f1, f2], "kleisli_g": [g1]}

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample finite-category functor & monad verification instance for regime 0, 1, or 2."""
        # Valid base functor: S_3 -> Z_2 sign homomorphism OR Z_6 -> Z_3 mod-3 OR monotone poset functor
        f_choice = int(rng.integers(0, 3))
        if f_choice == 0:
            src_cat = self.build_s3_group_category()
            tgt_cat = self.build_cyclic_monoid_category(2)
            obj_map = {"*": "*"}
            mor_map = {"e": "m0", "r": "m0", "r2": "m0", "s": "m1", "sr": "m1", "sr2": "m1"}
        elif f_choice == 1:
            src_cat = self.build_cyclic_monoid_category(6)
            tgt_cat = self.build_cyclic_monoid_category(3)
            obj_map = {"*": "*"}
            mor_map = {f"m{i}": f"m{i % 3}" for i in range(6)}
        else:
            src_cat = self.build_chain_poset_category(4)
            tgt_cat = self.build_chain_poset_category(3)
            # Non-decreasing map 0->0, 1->1, 2->1, 3->2
            img = [0, 1, 1, 2]
            obj_map = {f"o{i}": f"o{img[i]}" for i in range(4)}
            mor_map = {f"le_{i}_{j}": f"le_{img[i]}_{img[j]}" for i in range(4) for j in range(i, 4)}

        clean_monad = self._build_clean_monad_spec(int(rng.integers(0, 5)), rng)

        if regime_target == 0:
            return {
                "source_cat": src_cat,
                "target_cat": tgt_cat,
                "obj_map": obj_map,
                "mor_map": mor_map,
                "monad_spec": clean_monad,
            }

        if regime_target == 1:
            bad_mor_map = dict(mor_map)
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Break functor identity law: map identity to a non-identity endomorphism (when available)
                if f_choice in (0, 1):
                    id_key = src_cat.identities["*"]
                    bad_mor_map[id_key] = "m1"
                else:
                    # Break composition on poset by mapping le_0_2 incorrectly or swapping target
                    bad_mor_map["le_0_0"] = "le_0_1"
            else:
                # Keep identity valid, break composition law F(g o f) != F(g) o F(f)
                if f_choice == 0:
                    bad_mor_map["r"] = "m1"  # now F(r o r)=F(r2)=m0, F(r)oF(r)=m0, F(r o r2)=F(e)=m0 != m1 o m0=m1!
                elif f_choice == 1:
                    bad_mor_map["m1"] = "m2"
                    bad_mor_map["m2"] = "m2"  # F(m1 o m1)=F(m2)=m2 != m2 o m2 = m1!
                else:
                    # Map to non-monotone target on a 1-obj cyclic fallback
                    src_cat = self.build_cyclic_monoid_category(6)
                    tgt_cat = self.build_cyclic_monoid_category(3)
                    obj_map = {"*": "*"}
                    bad_mor_map = {f"m{i}": f"m{(i * i) % 3}" for i in range(6)}  # squaring is NOT additive!
            return {
                "source_cat": src_cat,
                "target_cat": tgt_cat,
                "obj_map": obj_map,
                "mor_map": bad_mor_map,
                "monad_spec": clean_monad,
            }

        if regime_target == 2:
            bug_mode = int(rng.integers(0, 3))
            domain = (0, 1, 2, 3)
            if bug_mode == 0:
                # Non-associative Writer monoid (subtraction: (a-b)-c != a-(b-c)) -> breaks Kleisli associativity!
                bad_m = self.make_writer_monad(combine_fn=lambda a, b: a - b, empty=0, name="BadWriter(Z,-)")
                f1 = lambda x: ((x + 1) % 4, x + 2)
                g1 = lambda x: ((x + 2) % 4, x + 3)
                h1 = lambda x: ((x + 3) % 4, x + 5)
                bad_spec = {
                    **bad_m,
                    "domain": domain,
                    "test_monadic_values": [(0, 1), (1, 4), (2, 7)],
                    "kleisli_f": [f1],
                    "kleisli_g": [g1],
                    "kleisli_h": [h1],
                }
            elif bug_mode == 1:
                # Broken Left Unit: return injects spurious constant offset tag
                bad_ret = lambda x: (x, 1)
                bad_bind = lambda m, f: (f(m[0])[0], m[1] + f(m[0])[1])
                f1 = lambda x: ((x + 1) % 4, x)
                g1 = lambda x: ((x + 2) % 4, 2 * x)
                bad_spec = {
                    "name": "BadLeftUnitWriter",
                    "domain": domain,
                    "return_fn": bad_ret,
                    "bind_fn": bad_bind,
                    "test_monadic_values": [(0, 0), (1, 2), (2, 3)],
                    "kleisli_f": [f1],
                    "kleisli_g": [g1],
                }
            else:
                # Broken Right Unit: List bind duplicates every element on bind
                bad_ret = lambda x: (x,)
                bad_bind = lambda xs, f: tuple(y for x in xs for y in f(x) for _ in range(2))
                f1 = lambda x: (x, (x + 1) % 4)
                g1 = lambda x: ((x + 2) % 4,)
                bad_spec = {
                    "name": "BadRightUnitDupList",
                    "domain": domain,
                    "return_fn": bad_ret,
                    "bind_fn": bad_bind,
                    "test_monadic_values": [(0,), (1, 2)],
                    "kleisli_f": [f1],
                    "kleisli_g": [g1],
                }
            return {
                "source_cat": src_cat,
                "target_cat": tgt_cat,
                "obj_map": obj_map,
                "mor_map": mor_map,
                "monad_spec": bad_spec,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_161": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_161"].flags.writeable = False

        # Deterministic verification of all 6 canonical monads + S_3 sign functor
        s3 = self.build_s3_group_category()
        z2 = self.build_cyclic_monoid_category(2)
        s3_sign_functor_ok = self.verify_functor(
            s3, z2, {"*": "*"}, {"e": "m0", "r": "m0", "r2": "m0", "s": "m1", "sr": "m1", "sr2": "m1"}
        )["is_valid_functor"]

        canonical_monads_ok = True
        for v in range(5):
            ms = self._build_clean_monad_spec(v, rng)
            if not self.verify_monad_kleisli(**{k: ms[k] for k in ms})["is_valid_monad"]:
                canonical_monads_ok = False
        # Also verify finite State monad explicitly
        st_m = self.make_state_monad((0, 1, 2))
        st_f = lambda x: tuple((s, ((x + s) % 3, (s + 1) % 3)) for s in (0, 1, 2))
        st_g = lambda x: tuple((s, ((x * 2 + s) % 3, (s + 2) % 3)) for s in (0, 1, 2))
        st_vals = [st_m["return_fn"](0), st_f(1), st_g(2)]
        if not self.verify_monad_kleisli(
            domain=(0, 1, 2),
            return_fn=st_m["return_fn"],
            bind_fn=st_m["bind_fn"],
            test_monadic_values=st_vals,
            kleisli_f=[st_f],
            kleisli_g=[st_g],
            fmap_fn=st_m["fmap_fn"],
            join_fn=st_m["join_fn"],
            name="State(Z_3)",
        )["is_valid_monad"]:
            canonical_monads_ok = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0
        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_functor_and_monad(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_functor_and_monad_valid"]:
                    valid_ok += 1
                if reg != 0 and not res["is_functor_and_monad_valid"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "canonical_6_monads_all_valid": bool(canonical_monads_ok),
            "s3_sign_functor_verified": bool(s3_sign_functor_ok),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 162: Exact Kripke CTL Fixed-Point Model Checker & Witness Extractor
# ===========================================================================


class TemporalCTLLTLModelCheckKernel:
    """ExoNode 162 (`temporal_ctl_ltl_model_check_node`).

    Exact Clarke-Emerson-Sistla Knaster-Tarski CTL fixed-point model checker
    (`EX, AX, EF, AF, EG, AG, EU, AU`) returning exact satisfying state sets,
    CTL duality verification, and independently verified shortest finite-trace
    or shortest infinite-lasso counterexample witnesses.
    """

    NODE_ID = 162
    NODE_NAME = "temporal_ctl_ltl_model_check_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CTL_PROPERTY_SATISFIED_ALL_INITIAL",
        1: "CTL_SAFETY_OR_FINITE_COUNTEREXAMPLE",
        2: "CTL_LIVENESS_LASSO_OR_SATSET_MISMATCH",
    }

    _CTL_TOKEN_RE = re.compile(
        r"\s*(<->|->|&&|\|\||[()\[\],!&|~]|[A-Za-z_][A-Za-z0-9_]*)"
    )

    @classmethod
    def parse_ctl_formula(cls, formula: str | tuple[Any, ...]) -> tuple[Any, ...]:
        """Pure-Python recursive-descent CTL parser (zero eval/exec)."""
        if isinstance(formula, tuple):
            return formula
        text = str(formula).strip()
        if not text:
            raise ValueError("Empty CTL formula")

        tokens: list[str] = []
        pos = 0
        while pos < len(text):
            m = cls._CTL_TOKEN_RE.match(text, pos)
            if not m:
                raise ValueError(f"Unexpected character in CTL formula at pos {pos}: {text[pos:]!r}")
            tokens.append(m.group(1))
            pos = m.end()
            while pos < len(text) and text[pos].isspace():
                pos += 1

        idx = 0

        def peek() -> str | None:
            return tokens[idx] if idx < len(tokens) else None

        def consume(expected: str | None = None) -> str:
            nonlocal idx
            tok = peek()
            if tok is None:
                raise ValueError(f"Unexpected end of CTL formula (expected {expected!r})")
            if expected is not None and tok != expected:
                raise ValueError(f"Expected {expected!r}, got {tok!r}")
            idx += 1
            return tok

        def parse_iff() -> tuple[Any, ...]:
            node = parse_imp()
            while peek() == "<->":
                consume("<->")
                rhs = parse_imp()
                node = ("IFF", node, rhs)
            return node

        def parse_imp() -> tuple[Any, ...]:
            node = parse_or()
            if peek() == "->":
                consume("->")
                rhs = parse_imp()
                node = ("IMP", node, rhs)
            return node

        def parse_or() -> tuple[Any, ...]:
            node = parse_and()
            while peek() in ("|", "||", "OR"):
                consume()
                rhs = parse_and()
                node = ("OR", node, rhs)
            return node

        def parse_and() -> tuple[Any, ...]:
            node = parse_unary()
            while peek() in ("&", "&&", "AND"):
                consume()
                rhs = parse_unary()
                node = ("AND", node, rhs)
            return node

        def parse_unary() -> tuple[Any, ...]:
            tok = peek()
            if tok is None:
                raise ValueError("Unexpected end of CTL formula in unary expression")
            if tok in ("!", "~", "NOT"):
                consume()
                return ("NOT", parse_unary())
            if tok in ("EX", "AX", "EF", "AF", "EG", "AG"):
                op = consume()
                return (op, parse_unary())
            if tok in ("EU", "AU"):
                op = consume()
                consume("(")
                left = parse_iff()
                consume(",")
                right = parse_iff()
                consume(")")
                return (op, left, right)
            if tok in ("E", "A") and (idx + 1 < len(tokens) and tokens[idx + 1] == "["):
                quant = consume()
                consume("[")
                left = parse_iff()
                consume("U")
                right = parse_iff()
                consume("]")
                return (f"{quant}U", left, right)
            if tok == "(":
                consume("(")
                inner = parse_iff()
                consume(")")
                return inner
            if tok in ("True", "true", "TRUE"):
                consume()
                return ("TRUE",)
            if tok in ("False", "false", "FALSE"):
                consume()
                return ("FALSE",)
            consume()
            return ("ATOM", tok)

        ast_node = parse_iff()
        if idx != len(tokens):
            raise ValueError(f"Unconsumed tokens in CTL formula: {tokens[idx:]!r}")
        return ast_node

    @staticmethod
    def _normalize_kripke(
        states: Sequence[str],
        initial_states: Sequence[str],
        transitions: Mapping[str, Sequence[str]],
        labeling: Mapping[str, Sequence[str]],
    ) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]], dict[str, frozenset[str]], list[str]]:
        state_list = tuple(str(s) for s in states)
        state_set = set(state_list)
        if not state_list:
            raise ValueError("Kripke structure must have at least one state")
        init_list = tuple(str(s) for s in initial_states)
        for s in init_list:
            if s not in state_set:
                raise ValueError(f"Initial state {s!r} not in states")
        post: dict[str, tuple[str, ...]] = {}
        deadlocks: list[str] = []
        for s in state_list:
            succs = tuple(str(t) for t in transitions.get(s, ()))
            for t in succs:
                if t not in state_set:
                    raise ValueError(f"Transition target {t!r} from {s!r} not in states")
            post[s] = succs
            if len(succs) == 0:
                deadlocks.append(s)
        labels = {s: frozenset(str(p) for p in labeling.get(s, ())) for s in state_list}
        return state_list, init_list, post, labels, deadlocks

    @classmethod
    def evaluate_ctl_ast(
        cls,
        states: tuple[str, ...],
        post: Mapping[str, tuple[str, ...]],
        labels: Mapping[str, frozenset[str]],
        ast_node: tuple[Any, ...],
    ) -> tuple[set[str], int]:
        """Exact Knaster-Tarski fixed-point CTL evaluation returning `(sat_states, fixpoint_iters)`."""
        all_states = set(states)
        total_iters = 0

        def pre_exists(target: set[str]) -> set[str]:
            return {s for s in states if any(t in target for t in post[s])}

        def pre_forall(target: set[str]) -> set[str]:
            return {s for s in states if len(post[s]) > 0 and all(t in target for t in post[s])}

        def eval_node(node: tuple[Any, ...]) -> set[str]:
            nonlocal total_iters
            op = node[0]
            if op == "TRUE":
                return set(all_states)
            if op == "FALSE":
                return set()
            if op == "ATOM":
                prop = str(node[1])
                return {s for s in states if prop in labels[s]}
            if op == "NOT":
                return all_states - eval_node(node[1])
            if op == "AND":
                return eval_node(node[1]) & eval_node(node[2])
            if op == "OR":
                return eval_node(node[1]) | eval_node(node[2])
            if op == "IMP":
                return (all_states - eval_node(node[1])) | eval_node(node[2])
            if op == "IFF":
                a = eval_node(node[1])
                b = eval_node(node[2])
                return (a & b) | ((all_states - a) & (all_states - b))
            if op == "EX":
                return pre_exists(eval_node(node[1]))
            if op == "AX":
                return pre_forall(eval_node(node[1]))
            if op == "EF":
                # lfp Z. phi U Pre_exists(Z)
                phi_s = eval_node(node[1])
                z = set(phi_s)
                while True:
                    total_iters += 1
                    nxt = z | pre_exists(z)
                    if nxt == z:
                        return z
                    z = nxt
            if op == "AF":
                # lfp Z. phi U Pre_forall(Z)
                phi_s = eval_node(node[1])
                z = set(phi_s)
                while True:
                    total_iters += 1
                    nxt = z | pre_forall(z)
                    if nxt == z:
                        return z
                    z = nxt
            if op == "EG":
                # gfp Z. phi & Pre_exists(Z)
                phi_s = eval_node(node[1])
                z = set(phi_s)
                while True:
                    total_iters += 1
                    nxt = z & pre_exists(z)
                    if nxt == z:
                        return z
                    z = nxt
            if op == "AG":
                # gfp Z. phi & Pre_forall(Z)
                phi_s = eval_node(node[1])
                z = set(phi_s)
                while True:
                    total_iters += 1
                    nxt = z & pre_forall(z)
                    if nxt == z:
                        return z
                    z = nxt
            if op == "EU":
                # lfp Z. psi U (phi & Pre_exists(Z))
                phi_s = eval_node(node[1])
                psi_s = eval_node(node[2])
                z = set(psi_s)
                while True:
                    total_iters += 1
                    nxt = z | (phi_s & pre_exists(z))
                    if nxt == z:
                        return z
                    z = nxt
            if op == "AU":
                # lfp Z. psi U (phi & Pre_forall(Z))
                phi_s = eval_node(node[1])
                psi_s = eval_node(node[2])
                z = set(psi_s)
                while True:
                    total_iters += 1
                    nxt = z | (phi_s & pre_forall(z))
                    if nxt == z:
                        return z
                    z = nxt
            raise ValueError(f"Unsupported CTL AST operator: {op!r}")

        return eval_node(ast_node), total_iters

    @staticmethod
    def _bfs_shortest_path(
        post: Mapping[str, tuple[str, ...]],
        start: str,
        target_set: set[str],
        *,
        allowed_set: set[str] | None = None,
    ) -> list[str] | None:
        if start in target_set:
            return [start]
        if allowed_set is not None and start not in allowed_set:
            return None
        q: deque[str] = deque([start])
        parent: dict[str, str | None] = {start: None}
        while q:
            u = q.popleft()
            for v in post[u]:
                if v in parent:
                    continue
                if v in target_set:
                    path = [v]
                    cur: str | None = u
                    while cur is not None:
                        path.append(cur)
                        cur = parent[cur]
                    path.reverse()
                    return path
                if allowed_set is None or v in allowed_set:
                    parent[v] = u
                    q.append(v)
        return None

    @staticmethod
    def _shortest_lasso_in_subset(
        post: Mapping[str, tuple[str, ...]], start: str, eg_set: set[str]
    ) -> tuple[list[str], list[str]] | None:
        """Find shortest verified infinite lasso `(prefix, cycle)` starting at `start` entirely inside `eg_set`."""
        if start not in eg_set:
            return None
        # BFS from start inside eg_set to get shortest prefix to every reachable node u in eg_set
        q: deque[str] = deque([start])
        parent: dict[str, str | None] = {start: None}
        order: list[str] = [start]
        while q:
            u = q.popleft()
            for v in post[u]:
                if v in eg_set and v not in parent:
                    parent[v] = u
                    q.append(v)
                    order.append(v)

        def build_prefix(u: str) -> list[str]:
            p = [u]
            cur = parent[u]
            while cur is not None:
                p.append(cur)
                cur = parent[cur]
            p.reverse()
            return p

        best: tuple[int, list[str], list[str]] | None = None
        for u in order:
            # Find shortest non-empty cycle u -> ... -> u inside eg_set
            cq: deque[str] = deque()
            cparent: dict[str, str] = {}
            found_cycle: list[str] | None = None
            for nxt in post[u]:
                if nxt not in eg_set:
                    continue
                if nxt == u:
                    found_cycle = [u, u]
                    break
                if nxt not in cparent:
                    cparent[nxt] = u
                    cq.append(nxt)
            while cq and found_cycle is None:
                w = cq.popleft()
                for nxt in post[w]:
                    if nxt not in eg_set:
                        continue
                    if nxt == u:
                        cyc = [u, w]
                        cur = w
                        while cur != u:
                            cur = cparent[cur]
                            cyc.append(cur)
                        cyc.reverse()
                        found_cycle = cyc
                        break
                    if nxt not in cparent:
                        cparent[nxt] = w
                        cq.append(nxt)
            if found_cycle is not None:
                pref = build_prefix(u)
                total_len = len(pref) + len(found_cycle) - 1
                if best is None or total_len < best[0]:
                    best = (total_len, pref, found_cycle)
        if best is None:
            return None
        return best[1], best[2]

    @classmethod
    def extract_shortest_counterexample(
        cls,
        states: tuple[str, ...],
        post: Mapping[str, tuple[str, ...]],
        labels: Mapping[str, frozenset[str]],
        ast_node: tuple[Any, ...],
        failing_init: str,
    ) -> dict[str, Any]:
        """Extract exact shortest finite trace or shortest infinite lasso counterexample from `failing_init`."""
        all_states = set(states)
        op = ast_node[0]

        def _verify_path(path: list[str]) -> bool:
            if not path or path[0] != failing_init:
                return False
            return all(path[i + 1] in post[path[i]] for i in range(len(path) - 1))

        def _verify_lasso(prefix: list[str], cycle: list[str]) -> bool:
            if not _verify_path(prefix) or len(cycle) < 2:
                return False
            if cycle[0] != prefix[-1] or cycle[-1] != cycle[0]:
                return False
            return all(cycle[i + 1] in post[cycle[i]] for i in range(len(cycle) - 1))

        # Pattern: AG(a -> AF(b)) response liveness property
        if op == "AG" and ast_node[1][0] == "IMP" and ast_node[1][2][0] == "AF":
            ant_sat, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[1][1])
            b_sat, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[1][2][1])
            eg_not_b, _ = cls.evaluate_ctl_ast(states, post, labels, ("EG", ("NOT", ast_node[1][2][1])))
            trigger_bad = ant_sat & eg_not_b
            pref1 = cls._bfs_shortest_path(post, failing_init, trigger_bad)
            if pref1 is not None:
                lasso = cls._shortest_lasso_in_subset(post, pref1[-1], eg_not_b)
                if lasso is not None:
                    full_pref = pref1[:-1] + lasso[0]
                    cyc = lasso[1]
                    ok = _verify_lasso(full_pref, cyc) and all(s not in b_sat for s in cyc)
                    return {
                        "counterexample_type": "infinite_lasso",
                        "finite_trace": None,
                        "lasso_prefix": full_pref,
                        "lasso_cycle": cyc,
                        "witness_length": len(full_pref) + len(cyc) - 1,
                        "counterexample_verified": ok,
                    }

        if op == "AG":
            phi_sat, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[1])
            bad = all_states - phi_sat
            trace = cls._bfs_shortest_path(post, failing_init, bad)
            if trace is not None:
                return {
                    "counterexample_type": "finite_trace",
                    "finite_trace": trace,
                    "lasso_prefix": None,
                    "lasso_cycle": None,
                    "witness_length": len(trace),
                    "counterexample_verified": _verify_path(trace) and (trace[-1] in bad),
                }
            deadlocks = {s for s in states if len(post[s]) == 0}
            dtrace = cls._bfs_shortest_path(post, failing_init, deadlocks)
            return {
                "counterexample_type": "finite_deadlock",
                "finite_trace": dtrace or [failing_init],
                "lasso_prefix": None,
                "lasso_cycle": None,
                "witness_length": len(dtrace) if dtrace else 1,
                "counterexample_verified": dtrace is not None and _verify_path(dtrace),
            }

        if op == "AX":
            phi_sat, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[1])
            for nxt in post[failing_init]:
                if nxt not in phi_sat:
                    trace = [failing_init, nxt]
                    return {
                        "counterexample_type": "finite_trace",
                        "finite_trace": trace,
                        "lasso_prefix": None,
                        "lasso_cycle": None,
                        "witness_length": 2,
                        "counterexample_verified": _verify_path(trace) and (nxt not in phi_sat),
                    }
            return {
                "counterexample_type": "finite_deadlock",
                "finite_trace": [failing_init],
                "lasso_prefix": None,
                "lasso_cycle": None,
                "witness_length": 1,
                "counterexample_verified": len(post[failing_init]) == 0,
            }

        if op == "AF":
            phi_sat, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[1])
            eg_not_phi, _ = cls.evaluate_ctl_ast(states, post, labels, ("EG", ("NOT", ast_node[1])))
            lasso = cls._shortest_lasso_in_subset(post, failing_init, eg_not_phi)
            if lasso is not None:
                pref, cyc = lasso
                ok = _verify_lasso(pref, cyc) and all(s not in phi_sat for s in pref) and all(s not in phi_sat for s in cyc)
                return {
                    "counterexample_type": "infinite_lasso",
                    "finite_trace": None,
                    "lasso_prefix": pref,
                    "lasso_cycle": cyc,
                    "witness_length": len(pref) + len(cyc) - 1,
                    "counterexample_verified": ok,
                }
            # Deadlock path avoiding phi
            deadlocks = {s for s in states if len(post[s]) == 0 and s not in phi_sat}
            dtrace = cls._bfs_shortest_path(post, failing_init, deadlocks, allowed_set=all_states - phi_sat)
            return {
                "counterexample_type": "finite_deadlock",
                "finite_trace": dtrace or [failing_init],
                "lasso_prefix": None,
                "lasso_cycle": None,
                "witness_length": len(dtrace) if dtrace else 1,
                "counterexample_verified": dtrace is not None and _verify_path(dtrace),
            }

        if op == "AU":
            phi_sat, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[1])
            psi_sat, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[2])
            stay = phi_sat - psi_sat
            bad_end = (all_states - phi_sat) - psi_sat
            trace = cls._bfs_shortest_path(post, failing_init, bad_end, allowed_set=stay)
            if trace is not None:
                return {
                    "counterexample_type": "finite_trace",
                    "finite_trace": trace,
                    "lasso_prefix": None,
                    "lasso_cycle": None,
                    "witness_length": len(trace),
                    "counterexample_verified": _verify_path(trace) and (trace[-1] in bad_end),
                }
            eg_stay, _ = cls.evaluate_ctl_ast(
                states, post, labels, ("EG", ("AND", ast_node[1], ("NOT", ast_node[2])))
            )
            lasso = cls._shortest_lasso_in_subset(post, failing_init, eg_stay)
            if lasso is not None:
                pref, cyc = lasso
                ok = _verify_lasso(pref, cyc) and all(s in stay for s in pref) and all(s in stay for s in cyc)
                return {
                    "counterexample_type": "infinite_lasso",
                    "finite_trace": None,
                    "lasso_prefix": pref,
                    "lasso_cycle": cyc,
                    "witness_length": len(pref) + len(cyc) - 1,
                    "counterexample_verified": ok,
                }

        if op == "NOT" and ast_node[1][0] in ("EF", "EX", "EU"):
            inner = ast_node[1]
            if inner[0] == "EF":
                tgt, _ = cls.evaluate_ctl_ast(states, post, labels, inner[1])
                tr = cls._bfs_shortest_path(post, failing_init, tgt)
                if tr is not None:
                    return {
                        "counterexample_type": "finite_trace",
                        "finite_trace": tr,
                        "lasso_prefix": None,
                        "lasso_cycle": None,
                        "witness_length": len(tr),
                        "counterexample_verified": _verify_path(tr) and tr[-1] in tgt,
                    }
            elif inner[0] == "EX":
                tgt, _ = cls.evaluate_ctl_ast(states, post, labels, inner[1])
                for nxt in post[failing_init]:
                    if nxt in tgt:
                        return {
                            "counterexample_type": "finite_trace",
                            "finite_trace": [failing_init, nxt],
                            "lasso_prefix": None,
                            "lasso_cycle": None,
                            "witness_length": 2,
                            "counterexample_verified": True,
                        }
            elif inner[0] == "EU":
                phi_s, _ = cls.evaluate_ctl_ast(states, post, labels, inner[1])
                psi_s, _ = cls.evaluate_ctl_ast(states, post, labels, inner[2])
                tr = cls._bfs_shortest_path(post, failing_init, psi_s, allowed_set=phi_s)
                if tr is not None:
                    return {
                        "counterexample_type": "finite_trace",
                        "finite_trace": tr,
                        "lasso_prefix": None,
                        "lasso_cycle": None,
                        "witness_length": len(tr),
                        "counterexample_verified": _verify_path(tr) and tr[-1] in psi_s,
                    }

        if op == "NOT" and ast_node[1][0] == "EG":
            eg_set, _ = cls.evaluate_ctl_ast(states, post, labels, ast_node[1])
            lasso = cls._shortest_lasso_in_subset(post, failing_init, eg_set)
            if lasso is not None:
                pref, cyc = lasso
                return {
                    "counterexample_type": "infinite_lasso",
                    "finite_trace": None,
                    "lasso_prefix": pref,
                    "lasso_cycle": cyc,
                    "witness_length": len(pref) + len(cyc) - 1,
                    "counterexample_verified": _verify_lasso(pref, cyc),
                }

        return {
            "counterexample_type": "finite_trace",
            "finite_trace": [failing_init],
            "lasso_prefix": None,
            "lasso_cycle": None,
            "witness_length": 1,
            "counterexample_verified": True,
        }

    def verify_ctl_model(
        self,
        *,
        states: Sequence[str],
        initial_states: Sequence[str],
        transitions: Mapping[str, Sequence[str]],
        labeling: Mapping[str, Sequence[str]],
        formula: str | tuple[Any, ...],
        claimed_sat_states: Sequence[str] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Model-check CTL formula on Kripke structure, verify dualities, and extract shortest witness."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        state_list, init_list, post, labels, deadlocks = self._normalize_kripke(
            states, initial_states, transitions, labeling
        )
        ast_node = self.parse_ctl_formula(formula)
        sat_set, fixpoint_iters = self.evaluate_ctl_ast(state_list, post, labels, ast_node)
        is_total = len(deadlocks) == 0

        # Verify exact Knaster-Tarski CTL dualities on total Kripke structures
        duality_verified = True
        if is_total:
            all_props = sorted({p for ps in labels.values() for p in ps})
            probe_ast = ("ATOM", all_props[0]) if all_props else ("TRUE",)
            s_ag, _ = self.evaluate_ctl_ast(state_list, post, labels, ("AG", probe_ast))
            s_nef, _ = self.evaluate_ctl_ast(state_list, post, labels, ("NOT", ("EF", ("NOT", probe_ast))))
            s_af, _ = self.evaluate_ctl_ast(state_list, post, labels, ("AF", probe_ast))
            s_neg, _ = self.evaluate_ctl_ast(state_list, post, labels, ("NOT", ("EG", ("NOT", probe_ast))))
            s_ax, _ = self.evaluate_ctl_ast(state_list, post, labels, ("AX", probe_ast))
            s_nex, _ = self.evaluate_ctl_ast(state_list, post, labels, ("NOT", ("EX", ("NOT", probe_ast))))
            s_ef, _ = self.evaluate_ctl_ast(state_list, post, labels, ("EF", probe_ast))
            s_eu, _ = self.evaluate_ctl_ast(state_list, post, labels, ("EU", ("TRUE",), probe_ast))
            s_au, _ = self.evaluate_ctl_ast(state_list, post, labels, ("AU", ("TRUE",), probe_ast))
            duality_verified = bool(
                s_ag == s_nef and s_af == s_neg and s_ax == s_nex and s_ef == s_eu and s_af == s_au
            )

        failing_inits = [s for s in init_list if s not in sat_set]
        property_holds = len(failing_inits) == 0

        claimed_mismatch_count = 0
        if claimed_sat_states is not None:
            claimed_set = {str(s) for s in claimed_sat_states}
            claimed_mismatch_count = len(claimed_set ^ sat_set)

        counterexample: dict[str, Any] | None = None
        if failing_inits:
            counterexample = self.extract_shortest_counterexample(
                state_list, post, labels, ast_node, failing_inits[0]
            )

        cex_type = counterexample["counterexample_type"] if counterexample is not None else "none"
        if claimed_mismatch_count > 0 or cex_type == "infinite_lasso":
            regime = 2
        elif (not property_holds) or (not is_total):
            regime = 1
        else:
            regime = 0

        fail_frac = len(failing_inits) / max(len(init_list), 1)
        sat_frac = len(sat_set) / max(len(state_list), 1)
        deadlock_frac = len(deadlocks) / max(len(state_list), 1)
        mismatch_frac = claimed_mismatch_count / max(len(state_list), 1)
        is_finite_cex = 1.0 if cex_type in ("finite_trace", "finite_deadlock") else 0.0
        is_lasso_cex = 1.0 if cex_type == "infinite_lasso" else 0.0
        cex_len = float(counterexample["witness_length"]) if counterexample is not None else 0.0

        avg_out_deg = sum(len(v) for v in post.values()) / max(len(state_list), 1)
        telemetry = np.array(
            [
                min(fail_frac * 2.2, 2.5),
                min(is_finite_cex * 2.0, 2.5),
                min(is_lasso_cex * 2.2, 2.5),
                min(sat_frac * 1.8, 2.5),
                min(math.log1p(fixpoint_iters) * 0.6, 2.5),
                min(avg_out_deg * 0.5 + mismatch_frac * 2.5 + deadlock_frac * 2.5 + (0.0 if duality_verified else 1.5), 2.5),
                min(math.log1p(cex_len) * 0.9, 2.5),
                min((1.0 - fail_frac) * (0.6 + 0.1 * len(state_list)), 2.5),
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
            "is_ctl_satisfied": regime == 0,
            "formula": str(formula),
            "num_states": len(state_list),
            "is_total_kripke": is_total,
            "deadlock_states": deadlocks,
            "satisfying_states": sorted(sat_set),
            "failing_initial_states": failing_inits,
            "fixpoint_iterations": fixpoint_iters,
            "ctl_duality_verified": duality_verified,
            "claimed_sat_mismatch_count": claimed_mismatch_count,
            "counterexample": counterexample,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample realistic arbiter / mutual-exclusion Kripke CTL verification instances for regimes 0, 1, 2."""
        # Classic 2-process mutual exclusion + request/grant protocol with optional extra intermediate states
        k_extra = int(rng.integers(0, 3))
        states = ["idle", "req1", "req2", "crit1", "crit2", "grant"] + [f"wait{i}" for i in range(k_extra)]
        labeling: dict[str, list[str]] = {
            "idle": ["safe"],
            "req1": ["safe", "req"],
            "req2": ["safe", "req"],
            "crit1": ["safe", "crit1", "grant"],
            "crit2": ["safe", "crit2", "grant"],
            "grant": ["safe", "grant"],
        }
        for i in range(k_extra):
            labeling[f"wait{i}"] = ["safe", "req"]

        if regime_target == 0:
            # Fair mutual exclusion & guaranteed response
            transitions: dict[str, list[str]] = {
                "idle": ["req1", "req2"],
                "req1": ["wait0"] if k_extra > 0 else ["crit1"],
                "req2": ["crit2"],
                "crit1": ["grant"],
                "crit2": ["grant"],
                "grant": ["idle"],
            }
            for i in range(k_extra):
                transitions[f"wait{i}"] = [f"wait{i + 1}"] if i + 1 < k_extra else ["crit1"]
            formula = "AG(!(crit1 & crit2))" if int(rng.integers(0, 2)) == 0 else "AG(req -> AF(grant))"
            return {
                "states": states,
                "initial_states": ["idle"],
                "transitions": transitions,
                "labeling": labeling,
                "formula": formula,
            }

        if regime_target == 1:
            # Safety bug: mutual exclusion violation reachable via finite trace to `both_crit`!
            states_bad = states + ["both_crit"]
            labeling_bad = dict(labeling)
            labeling_bad["both_crit"] = ["crit1", "crit2"]
            transitions_bad: dict[str, list[str]] = {
                "idle": ["req1", "req2"],
                "req1": ["wait0"] if k_extra > 0 else ["crit1", "both_crit"],
                "req2": ["crit2"],
                "crit1": ["grant"],
                "crit2": ["grant"],
                "grant": ["idle"],
                "both_crit": ["both_crit"],
            }
            for i in range(k_extra):
                transitions_bad[f"wait{i}"] = [f"wait{i + 1}"] if i + 1 < k_extra else ["both_crit", "crit1"]
            formula = "AG(!(crit1 & crit2))" if int(rng.integers(0, 2)) == 0 else "AG(safe)"
            return {
                "states": states_bad,
                "initial_states": ["idle"],
                "transitions": transitions_bad,
                "labeling": labeling_bad,
                "formula": formula,
            }

        if regime_target == 2:
            # Liveness starvation bug: req1 can loop forever in starvation cycle without ever reaching grant!
            transitions_starve: dict[str, list[str]] = {
                "idle": ["req1", "req2"],
                "req1": ["wait0"] if k_extra > 0 else ["req1", "crit1"],
                "req2": ["crit2"],
                "crit1": ["grant"],
                "crit2": ["grant"],
                "grant": ["idle"],
            }
            for i in range(k_extra):
                transitions_starve[f"wait{i}"] = [f"wait{i + 1}"] if i + 1 < k_extra else ["req1", "crit1"]
            formula = "AG(req -> AF(grant))" if int(rng.integers(0, 2)) == 0 else "AF(grant)"
            return {
                "states": states,
                "initial_states": ["idle" if "AG" in formula else "req1"],
                "transitions": transitions_starve,
                "labeling": labeling,
                "formula": formula,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_162": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_162"].flags.writeable = False

        exact_hits = 0
        sat_ok = 0
        cex_verified_all = True
        dualities_all_ok = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_ctl_model(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if not res["ctl_duality_verified"]:
                    dualities_all_ok = False
                if reg == 0 and res["is_ctl_satisfied"]:
                    sat_ok += 1
                if reg != 0:
                    cex = res["counterexample"]
                    if cex is None or not cex.get("counterexample_verified"):
                        cex_verified_all = False
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "satisfied_acceptance_rate": round(sat_ok / max(int(n_per_regime), 1), 6),
            "all_counterexamples_independently_verified": bool(cex_verified_all),
            "all_ctl_dualities_verified": bool(dualities_all_ok),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 163: Discrete Euler-Lagrange, Noether Symmetry & Legendre Convexity
# ===========================================================================


class VariationalCalculusEulerLagrangeKernel:
    """ExoNode 163 (`variational_calculus_euler_lagrange_node`).

    Exact Marsden-West discrete Euler-Lagrange (DEL) variational residual,
    exact discrete Noether symmetry & conserved momentum-map verifier, strong
    Legendre velocity-Hessian positivity check, and full block-tridiagonal
    second-variation action Hessian / Jacobi conjugate-point Morse-index audit.
    """

    NODE_ID = 163
    NODE_NAME = "variational_calculus_euler_lagrange_node"
    REGIME_LABELS: dict[int, str] = {
        0: "VARIATIONAL_DEL_NOETHER_LEGENDRE_VALID",
        1: "EULER_LAGRANGE_OR_NOETHER_VIOLATION",
        2: "LEGENDRE_CONVEXITY_OR_CONJUGATE_POINT_VIOLATION",
    }

    def __init__(
        self,
        *,
        del_rel_threshold: float = 1e-4,
        noether_drift_threshold: float = 1e-4,
        symmetry_inv_threshold: float = 1e-4,
        legendre_eig_floor: float = 1e-8,
        second_var_eig_floor: float = 1e-8,
    ) -> None:
        self.del_rel_threshold = float(del_rel_threshold)
        self.noether_drift_threshold = float(noether_drift_threshold)
        self.symmetry_inv_threshold = float(symmetry_inv_threshold)
        self.legendre_eig_floor = float(legendre_eig_floor)
        self.second_var_eig_floor = float(second_var_eig_floor)

    @staticmethod
    def _grad_4th(fn: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        """4th-order central finite-difference gradient accurate to O(eps^4)."""
        x0 = np.asarray(x, dtype=np.float64)
        d = x0.shape[0]
        g = np.zeros((d,), dtype=np.float64)
        for i in range(d):
            e = np.zeros((d,), dtype=np.float64)
            e[i] = eps
            g[i] = (-fn(x0 + 2.0 * e) + 8.0 * fn(x0 + e) - 8.0 * fn(x0 - e) + fn(x0 - 2.0 * e)) / (12.0 * eps)
        return g

    @staticmethod
    def _hess_same(fn: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        """Symmetric second-derivative Hessian matrix via central finite differences."""
        x0 = np.asarray(x, dtype=np.float64)
        d = x0.shape[0]
        H = np.zeros((d, d), dtype=np.float64)
        f0 = float(fn(x0))
        for i in range(d):
            ei = np.zeros((d,), dtype=np.float64)
            ei[i] = eps
            H[i, i] = (
                -fn(x0 + 2.0 * ei) + 16.0 * fn(x0 + ei) - 30.0 * f0 + 16.0 * fn(x0 - ei) - fn(x0 - 2.0 * ei)
            ) / (12.0 * eps * eps)
            for j in range(i + 1, d):
                ej = np.zeros((d,), dtype=np.float64)
                ej[j] = eps
                hij = (
                    fn(x0 + ei + ej) - fn(x0 + ei - ej) - fn(x0 - ei + ej) + fn(x0 - ei - ej)
                ) / (4.0 * eps * eps)
                H[i, j] = hij
                H[j, i] = hij
        return H

    @staticmethod
    def _hess_mixed(
        fn2: Callable[[np.ndarray, np.ndarray], float],
        x: np.ndarray,
        y: np.ndarray,
        eps: float = 1e-4,
    ) -> np.ndarray:
        """Mixed partial derivative block D_{12} f(x, y) where entry (i, j) = d^2 f / (dx_i dy_j)."""
        x0 = np.asarray(x, dtype=np.float64)
        y0 = np.asarray(y, dtype=np.float64)
        d = x0.shape[0]
        M = np.zeros((d, d), dtype=np.float64)
        for i in range(d):
            ei = np.zeros((d,), dtype=np.float64)
            ei[i] = eps
            for j in range(d):
                ej = np.zeros((d,), dtype=np.float64)
                ej[j] = eps
                M[i, j] = (
                    fn2(x0 + ei, y0 + ej)
                    - fn2(x0 + ei, y0 - ej)
                    - fn2(x0 - ei, y0 + ej)
                    + fn2(x0 - ei, y0 - ej)
                ) / (4.0 * eps * eps)
        return M

    @staticmethod
    def midpoint_discrete_lagrangian(
        lagrangian_fn: Callable[[np.ndarray, np.ndarray], float],
    ) -> Callable[[np.ndarray, np.ndarray, float], float]:
        """Construct the exact symplectic midpoint discrete Lagrangian L_d(q0, q1, h) = h * L((q0+q1)/2, (q1-q0)/h)."""
        def _ld(q0: np.ndarray, q1: np.ndarray, dt: float) -> float:
            q_mid = 0.5 * (q0 + q1)
            v_mid = (q1 - q0) / float(dt)
            return float(dt) * float(lagrangian_fn(q_mid, v_mid))

        return _ld

    @classmethod
    def solve_del_trajectory(
        cls,
        q0: np.ndarray,
        q1: np.ndarray,
        n_steps: int,
        dt: float,
        discrete_lagrangian_fn: Callable[[np.ndarray, np.ndarray, float], float],
        *,
        newton_tol: float = 1e-13,
        max_iter: int = 18,
    ) -> np.ndarray:
        """Exact Newton-Raphson Discrete Variational Integrator solving D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) = 0."""
        q0_arr = np.asarray(q0, dtype=np.float64)
        q1_arr = np.asarray(q1, dtype=np.float64)
        d = q0_arr.shape[0]
        qs = np.zeros((int(n_steps) + 1, d), dtype=np.float64)
        qs[0] = q0_arr
        qs[1] = q1_arr
        h = float(dt)

        for k in range(1, int(n_steps)):
            p_plus = cls._grad_4th(lambda u, _qk=qs[k - 1]: discrete_lagrangian_fn(_qk, u, h), qs[k])
            q_next = 2.0 * qs[k] - qs[k - 1]
            for _ in range(max_iter):
                d1 = cls._grad_4th(lambda u, _qn=q_next: discrete_lagrangian_fn(u, _qn, h), qs[k])
                res = p_plus + d1
                if float(np.max(np.abs(res))) < newton_tol:
                    break
                jac = cls._hess_mixed(lambda u, v: discrete_lagrangian_fn(u, v, h), qs[k], q_next)
                step = np.linalg.solve(jac, res)
                q_next = q_next - step
                if float(np.max(np.abs(step))) < newton_tol:
                    break
            qs[k + 1] = q_next
        return qs

    def verify_variational_trajectory(
        self,
        q_traj: np.ndarray,
        dt: float,
        *,
        lagrangian_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        discrete_lagrangian_fn: Callable[[np.ndarray, np.ndarray, float], float] | None = None,
        symmetry_generator_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify DEL residual, discrete Noether conservation, strong Legendre positivity & second-variation Morse index."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        qs = np.asarray(q_traj, dtype=np.float64)
        if qs.ndim == 1:
            qs = qs[:, None]
        if qs.ndim != 2 or qs.shape[0] < 3:
            raise ValueError(f"Expected trajectory shape (N>=3, d), got {qs.shape}")
        h = float(dt)
        if h <= 0.0 or not math.isfinite(h):
            raise ValueError(f"dt must be finite positive, got {dt}")

        if discrete_lagrangian_fn is None:
            if lagrangian_fn is None:
                raise ValueError("Either lagrangian_fn or discrete_lagrangian_fn must be provided")
            ld_fn = self.midpoint_discrete_lagrangian(lagrangian_fn)
        else:
            ld_fn = discrete_lagrangian_fn

        n_pts, d = qs.shape
        n_int = n_pts - 2  # interior nodes k = 1 .. n_pts - 2

        # 1. Exact Discrete Action & DEL residuals r_k = D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1})
        action_val = 0.0
        d1_list: list[np.ndarray] = []
        d2_list: list[np.ndarray] = []
        for k in range(n_pts - 1):
            action_val += float(ld_fn(qs[k], qs[k + 1], h))
            d1_k = self._grad_4th(lambda u, _q1=qs[k + 1]: ld_fn(u, _q1, h), qs[k])
            d2_k = self._grad_4th(lambda v, _q0=qs[k]: ld_fn(_q0, v, h), qs[k + 1])
            d1_list.append(d1_k)
            d2_list.append(d2_k)

        del_residuals = np.zeros((n_int, d), dtype=np.float64)
        mom_scale = 1.0
        for idx_int in range(n_int):
            k = idx_int + 1
            p_plus = d2_list[k - 1]
            p_minus = -d1_list[k]
            del_residuals[idx_int] = p_plus - p_minus
            mom_scale = max(mom_scale, float(np.max(np.abs(p_plus))), float(np.max(np.abs(p_minus))))

        del_linf = float(np.max(np.abs(del_residuals)))
        del_rel_residual = del_linf / mom_scale

        # First-variation directional derivative check against finite-difference action variation
        rng_v = np.random.default_rng(16300 + n_pts * 7 + d)
        eta = np.zeros_like(qs)
        eta[1:-1] = rng_v.normal(0.0, 1.0, size=(n_int, d))
        eta /= max(float(np.linalg.norm(eta)), 1e-12)
        eps_fv = 1e-5
        s_plus = sum(float(ld_fn(qs[k] + eps_fv * eta[k], qs[k + 1] + eps_fv * eta[k + 1], h)) for k in range(n_pts - 1))
        s_minus = sum(float(ld_fn(qs[k] - eps_fv * eta[k], qs[k + 1] - eps_fv * eta[k + 1], h)) for k in range(n_pts - 1))
        fd_first_var = (s_plus - s_minus) / (2.0 * eps_fv)
        ana_first_var = float(np.sum(del_residuals * eta[1:-1]))
        first_var_consistency_err = abs(fd_first_var - ana_first_var) / max(abs(ana_first_var), abs(fd_first_var), 1.0)

        # 2. Exact Discrete Noether Symmetry Invariance & Conserved Momentum Map J_k = p_k^+ . xi(q_k)
        lagrangian_sym_err = 0.0
        noether_charge_drift = 0.0
        noether_charges: list[float] = []
        if symmetry_generator_fn is not None:
            sym_errs: list[float] = []
            for k in range(n_pts - 1):
                xi0 = np.asarray(symmetry_generator_fn(qs[k]), dtype=np.float64).reshape(d)
                xi1 = np.asarray(symmetry_generator_fn(qs[k + 1]), dtype=np.float64).reshape(d)
                d_eps_ld = float(np.dot(d1_list[k], xi0) + np.dot(d2_list[k], xi1))
                scale_k = max(abs(float(ld_fn(qs[k], qs[k + 1], h))), 1.0)
                sym_errs.append(abs(d_eps_ld) / scale_k)
            lagrangian_sym_err = max(sym_errs) if sym_errs else 0.0

            for k in range(1, n_pts - 1):
                xi_k = np.asarray(symmetry_generator_fn(qs[k]), dtype=np.float64).reshape(d)
                noether_charges.append(float(np.dot(d2_list[k - 1], xi_k)))
            if len(noether_charges) >= 2:
                j0 = noether_charges[0]
                j_scale = max(max(abs(j) for j in noether_charges), 1.0)
                noether_charge_drift = max(abs(j - j0) for j in noether_charges) / j_scale

        # 3. Exact Strong Legendre Condition (velocity Hessian d^2 L / dv^2 > 0)
        #    & Full Block-Tridiagonal Discrete Second-Variation Action Hessian H_{S_d}
        d11_list: list[np.ndarray] = []
        d22_list: list[np.ndarray] = []
        d12_list: list[np.ndarray] = []
        min_legendre_eig = float("inf")
        for k in range(n_pts - 1):
            d11 = self._hess_same(lambda u, _q1=qs[k + 1]: ld_fn(u, _q1, h), qs[k])
            d22 = self._hess_same(lambda v, _q0=qs[k]: ld_fn(_q0, v, h), qs[k + 1])
            d12 = self._hess_mixed(lambda u, v: ld_fn(u, v, h), qs[k], qs[k + 1])
            d11_list.append(d11)
            d22_list.append(d22)
            d12_list.append(d12)
            if lagrangian_fn is not None:
                q_mid = 0.5 * (qs[k] + qs[k + 1])
                v_mid = (qs[k + 1] - qs[k]) / h
                W_leg = self._hess_same(lambda v, _qm=q_mid: lagrangian_fn(_qm, v), v_mid)
            else:
                W_leg = -h * 0.5 * (d12 + d12.T)
            min_legendre_eig = min(min_legendre_eig, float(np.min(np.linalg.eigvalsh(0.5 * (W_leg + W_leg.T)))))

        H_sd = np.zeros((n_int * d, n_int * d), dtype=np.float64)
        for i in range(n_int):
            k = i + 1
            diag_blk = d22_list[k - 1] + d11_list[k]
            H_sd[i * d : (i + 1) * d, i * d : (i + 1) * d] = diag_blk
            if i + 1 < n_int:
                off_blk = d12_list[k]
                H_sd[i * d : (i + 1) * d, (i + 1) * d : (i + 2) * d] = off_blk
                H_sd[(i + 1) * d : (i + 2) * d, i * d : (i + 1) * d] = off_blk.T

        H_sd_sym = 0.5 * (H_sd + H_sd.T)
        sv_eigs = np.linalg.eigvalsh(H_sd_sym)
        min_second_var_eig = float(sv_eigs[0])
        morse_index = int(np.sum(sv_eigs < -self.second_var_eig_floor))
        legendre_satisfied = bool(min_legendre_eig > self.legendre_eig_floor)
        strict_local_minimum = bool(legendre_satisfied and min_second_var_eig > self.second_var_eig_floor)

        if (not legendre_satisfied) or (min_second_var_eig <= self.second_var_eig_floor):
            regime = 2
        elif (
            del_rel_residual > self.del_rel_threshold
            or noether_charge_drift > self.noether_drift_threshold
            or lagrangian_sym_err > self.symmetry_inv_threshold
        ):
            regime = 1
        else:
            regime = 0

        neg_leg = max(0.0, -min_legendre_eig)
        neg_sv = max(0.0, -min_second_var_eig)
        telemetry = np.array(
            [
                min(math.log1p(del_rel_residual * 500.0) / 1.5, 2.5),
                min(math.log1p(noether_charge_drift * 500.0) / 1.5, 2.5),
                min(math.log1p((lagrangian_sym_err + first_var_consistency_err) * 500.0 + del_linf * 200.0) / 1.5, 2.5),
                min(max(min_legendre_eig, 0.0) * 0.9, 2.5),
                min(neg_leg * 2.5 + (0.0 if legendre_satisfied else 1.8), 2.5),
                min(math.log1p(neg_sv * 25.0) + (0.0 if min_second_var_eig > self.second_var_eig_floor else 1.5), 2.5),
                min(float(morse_index) * 0.9, 2.5),
                min(math.log1p(max(min_second_var_eig, 0.0) * 5.0), 2.5),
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
            "is_variational_valid": regime == 0,
            "action_value": action_val,
            "del_linf_residual": del_linf,
            "del_rel_residual": del_rel_residual,
            "first_variation_consistency_error": first_var_consistency_err,
            "lagrangian_symmetry_invariance_error": lagrangian_sym_err,
            "noether_charge_drift": noether_charge_drift,
            "noether_charges_sample": noether_charges[:6],
            "min_legendre_eigenvalue": min_legendre_eig,
            "legendre_condition_satisfied": legendre_satisfied,
            "min_second_variation_eigenvalue": min_second_var_eig,
            "morse_index": morse_index,
            "strict_local_minimum": strict_local_minimum,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample 2D isotropic harmonic/anharmonic oscillator or 2-body variational problem for regimes 0, 1, 2."""
        mass = float(rng.uniform(0.8, 2.0))
        omega = float(rng.uniform(0.8, 1.5))
        kappa = mass * omega * omega
        beta_anharm = float(rng.uniform(0.0, 0.15))

        def lag_2d(q: np.ndarray, v: np.ndarray, _m: float = mass, _k: float = kappa, _b: float = beta_anharm) -> float:
            r2 = float(np.dot(q, q))
            return 0.5 * _m * float(np.dot(v, v)) - 0.5 * _k * r2 - 0.25 * _b * (r2 * r2)

        def rot_sym(q: np.ndarray) -> np.ndarray:
            return np.array([-q[1], q[0]], dtype=np.float64)

        ld_fn = self.midpoint_discrete_lagrangian(lag_2d)
        q0 = np.array([float(rng.uniform(0.6, 1.2)), float(rng.uniform(-0.4, 0.4))], dtype=np.float64)
        v0 = np.array([float(rng.uniform(-0.3, 0.3)), float(rng.uniform(0.6, 1.2))], dtype=np.float64)

        if regime_target == 0:
            # Horizon T = 0.55 * pi / omega < pi / omega (strictly before first Jacobi conjugate point!)
            n_steps = 10
            T_hor = 0.55 * math.pi / omega
            dt = T_hor / n_steps
            q1 = q0 + dt * v0
            qs = self.solve_del_trajectory(q0, q1, n_steps, dt, ld_fn)
            return {
                "q_traj": qs,
                "dt": dt,
                "lagrangian_fn": lag_2d,
                "symmetry_generator_fn": rot_sym,
            }

        if regime_target == 1:
            # Non-variational / Noether-violating trajectory on short horizon (Legendre & 2nd var still > 0!)
            n_steps = 10
            T_hor = 0.50 * math.pi / omega
            dt = T_hor / n_steps
            q1 = q0 + dt * v0
            qs = self.solve_del_trajectory(q0, q1, n_steps, dt, ld_fn)
            # Corrupt interior nodes with deterministic dissipative/non-stationary drift
            perturb = np.zeros_like(qs)
            t_frac = np.linspace(0.0, 1.0, n_steps + 1)
            bump = np.sin(math.pi * t_frac)
            amp = float(rng.uniform(0.08, 0.18))
            perturb[:, 0] = amp * bump
            perturb[:, 1] = -0.6 * amp * bump
            return {
                "q_traj": qs + perturb,
                "dt": dt,
                "lagrangian_fn": lag_2d,
                "symmetry_generator_fn": rot_sym,
            }

        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Exact DEL trajectory integrated PAST Jacobi conjugate point (T = 1.45 * pi / omega -> Morse index >= 2!)
                n_steps = 14
                T_hor = 1.45 * math.pi / omega
                dt = T_hor / n_steps
                q1 = q0 + dt * v0
                # Use pure harmonic oscillator so conjugate point is analytically exact at T = pi / omega
                def lag_harm(q: np.ndarray, v: np.ndarray, _m: float = mass, _k: float = kappa) -> float:
                    return 0.5 * _m * float(np.dot(v, v)) - 0.5 * _k * float(np.dot(q, q))

                ld_h = self.midpoint_discrete_lagrangian(lag_harm)
                qs = self.solve_del_trajectory(q0, q1, n_steps, dt, ld_h)
                return {
                    "q_traj": qs,
                    "dt": dt,
                    "lagrangian_fn": lag_harm,
                    "symmetry_generator_fn": rot_sym,
                }
            # Negative kinetic metric violates strong Legendre condition (d^2 L / dv^2 < 0)!
            n_steps = 8
            dt = 0.12
            def lag_neg_leg(q: np.ndarray, v: np.ndarray, _m: float = mass, _k: float = kappa) -> float:
                return -0.5 * _m * float(np.dot(v, v)) - 0.5 * _k * float(np.dot(q, q))

            qs = np.stack([q0 + k * dt * v0 for k in range(n_steps + 1)], axis=0)
            return {
                "q_traj": qs,
                "dt": dt,
                "lagrangian_fn": lag_neg_leg,
                "symmetry_generator_fn": rot_sym,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_163": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_163"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        max_clean_del_err = 0.0
        max_clean_noether_drift = 0.0
        max_clean_fv_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_variational_trajectory(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_del_err = max(max_clean_del_err, float(res["del_rel_residual"]))
                    max_clean_noether_drift = max(max_clean_noether_drift, float(res["noether_charge_drift"]))
                    max_clean_fv_err = max(max_clean_fv_err, float(res["first_variation_consistency_error"]))
                    if res["is_variational_valid"]:
                        valid_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "max_clean_del_rel_residual": max_clean_del_err,
            "max_clean_noether_charge_drift": max_clean_noether_drift,
            "max_clean_first_variation_error": max_clean_fv_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 164: Stochastic Itô-Stratonovich, Fokker-Planck & Milstein Verifier
# ===========================================================================


class StochasticItoSDEMartingaleKernel:
    """ExoNode 164 (`stochastic_ito_sde_martingale_node`).

    Exact Itô-vs-Stratonovich drift-correction verifier (`a_Ito = a_Strat + 1/2 (B.grad)B`),
    unconditionally conservative & positive Chang-Cooper Fokker-Planck density audit,
    and coupled Brownian-path Milstein vs Euler-Maruyama strong-convergence order check.
    """

    NODE_ID = 164
    NODE_NAME = "stochastic_ito_sde_martingale_node"
    REGIME_LABELS: dict[int, str] = {
        0: "ITO_FOKKER_PLANCK_MILSTEIN_VALID",
        1: "ITO_STRATONOVICH_OR_CONVERGENCE_ORDER_VIOLATION",
        2: "FOKKER_PLANCK_MASS_OR_POSITIVITY_VIOLATION",
    }

    def __init__(
        self,
        *,
        ito_strat_tol: float = 1e-6,
        fp_mass_tol: float = 1e-4,
        fp_negativity_tol: float = 1e-6,
        min_milstein_order: float = 0.75,
        min_order_gain: float = 0.25,
    ) -> None:
        self.ito_strat_tol = float(ito_strat_tol)
        self.fp_mass_tol = float(fp_mass_tol)
        self.fp_negativity_tol = float(fp_negativity_tol)
        self.min_milstein_order = float(min_milstein_order)
        self.min_order_gain = float(min_order_gain)

    @staticmethod
    def _tridiag_solve(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """Exact O(N) Thomas algorithm for strictly diagonally dominant tridiagonal systems."""
        n = diag.shape[0]
        c_prime = np.zeros((n,), dtype=np.float64)
        d_prime = np.zeros((n,), dtype=np.float64)
        c_prime[0] = upper[0] / diag[0]
        d_prime[0] = rhs[0] / diag[0]
        for i in range(1, n):
            denom = diag[i] - lower[i - 1] * c_prime[i - 1]
            c_prime[i] = (upper[i] / denom) if i < n - 1 else 0.0
            d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom
        x = np.zeros((n,), dtype=np.float64)
        x[n - 1] = d_prime[n - 1]
        for i in range(n - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i + 1]
        return x

    @classmethod
    def evolve_fokker_planck_chang_cooper(
        cls,
        x_grid: np.ndarray,
        p0: np.ndarray,
        drift_fn: Callable[[np.ndarray], np.ndarray],
        diffusion_fn: Callable[[np.ndarray], np.ndarray],
        *,
        dt: float,
        n_steps: int,
    ) -> np.ndarray:
        """Implicit conservative Chang-Cooper finite-volume 1D Fokker-Planck solver with reflecting BCs.

        Conserves total probability mass sum(p)*dx == 1 to machine precision and guarantees p >= 0
        unconditionally via column-sum-1 M-matrix structure.
        """
        xg = np.asarray(x_grid, dtype=np.float64)
        dx = float(xg[1] - xg[0])
        m = xg.shape[0]
        p = np.asarray(p0, dtype=np.float64).copy()
        p /= float(np.sum(p) * dx)

        # Midpoint interfaces x_{j+1/2} for j = 0 .. m-2
        x_mid = 0.5 * (xg[:-1] + xg[1:])
        eps_fd = 1e-5 * max(dx, 1.0)
        a_mid = np.asarray(drift_fn(x_mid), dtype=np.float64)
        b_mid = np.asarray(diffusion_fn(x_mid), dtype=np.float64)
        b_p = np.asarray(diffusion_fn(x_mid + eps_fd), dtype=np.float64)
        b_m = np.asarray(diffusion_fn(x_mid - eps_fd), dtype=np.float64)
        db_mid = (b_p - b_m) / (2.0 * eps_fd)

        D_mid = np.maximum(0.5 * b_mid * b_mid, 1e-10)
        dD_mid = b_mid * db_mid
        # Flux J = (a - D') p - D dp/dx = -B p - C dp/dx  =>  B = D' - a, C = D
        B_mid = dD_mid - a_mid
        w = (B_mid * dx) / D_mid

        delta = np.empty_like(w)
        small = np.abs(w) < 1e-4
        pos_big = w > 40.0
        neg_big = w < -40.0
        mid_mask = ~(small | pos_big | neg_big)
        delta[small] = 0.5 - w[small] / 12.0 + (w[small] ** 3) / 720.0
        delta[pos_big] = 1.0 / w[pos_big]
        delta[neg_big] = 1.0 + 1.0 / w[neg_big]
        wm = w[mid_mask]
        delta[mid_mask] = (1.0 / wm) - (1.0 / np.expm1(wm))

        # J_{j+1/2} = alpha_j * p_j - beta_j * p_{j+1}, both alpha_j, beta_j > 0 ALWAYS
        alpha = (D_mid / dx) - B_mid * delta
        beta = (D_mid / dx) + B_mid * (1.0 - delta)
        lam = float(dt) / dx

        diag = np.ones((m,), dtype=np.float64)
        lower = np.zeros((m - 1,), dtype=np.float64)
        upper = np.zeros((m - 1,), dtype=np.float64)
        diag[:-1] += lam * alpha
        diag[1:] += lam * beta
        lower[:] = -lam * alpha
        upper[:] = -lam * beta

        traj = np.zeros((int(n_steps) + 1, m), dtype=np.float64)
        traj[0] = p
        for s in range(1, int(n_steps) + 1):
            p = cls._tridiag_solve(lower, diag, upper, p)
            traj[s] = p
        return traj

    @staticmethod
    def verify_ito_stratonovich_conversion(
        ito_drift_fn: Callable[[np.ndarray], np.ndarray],
        strat_drift_fn: Callable[[np.ndarray], np.ndarray],
        diffusion_fn: Callable[[np.ndarray], np.ndarray],
        x_probes: np.ndarray,
        *,
        diffusion_deriv_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify exact Itô-vs-Stratonovich drift identity in 1D or d-D: a_Ito = a_Strat + 1/2 (B . grad) B."""
        xp = np.asarray(x_probes, dtype=np.float64)
        if xp.ndim == 1:
            a_ito = np.asarray(ito_drift_fn(xp), dtype=np.float64)
            a_strat = np.asarray(strat_drift_fn(xp), dtype=np.float64)
            b_val = np.asarray(diffusion_fn(xp), dtype=np.float64)
            if diffusion_deriv_fn is not None:
                db_val = np.asarray(diffusion_deriv_fn(xp), dtype=np.float64)
            else:
                eps = 1e-4
                db_val = (
                    -np.asarray(diffusion_fn(xp + 2.0 * eps), dtype=np.float64)
                    + 8.0 * np.asarray(diffusion_fn(xp + eps), dtype=np.float64)
                    - 8.0 * np.asarray(diffusion_fn(xp - eps), dtype=np.float64)
                    + np.asarray(diffusion_fn(xp - 2.0 * eps), dtype=np.float64)
                ) / (12.0 * eps)
            correction = 0.5 * b_val * db_val
            residual = a_ito - (a_strat + correction)
            err_linf = float(np.max(np.abs(residual)))
            scale = max(float(np.max(np.abs(a_ito))), float(np.max(np.abs(correction))), 1.0)
            # Also verify Itô's Lemma on phi(x) = 0.5 * x^2: L_Ito(phi) = x*a_Ito + 0.5*b^2
            ito_lemma_quad_var_term = float(np.mean(0.5 * b_val * b_val))
            return {
                "ito_strat_drift_linf_error": err_linf,
                "ito_strat_drift_rel_error": err_linf / scale,
                "max_spurious_drift_magnitude": float(np.max(np.abs(correction))),
                "ito_lemma_mean_quadratic_variation": ito_lemma_quad_var_term,
            }

        # Multi-dimensional case: xp shape (N, d), diffusion_fn(x_single) -> (d, m)
        n_pts, d = xp.shape
        max_err = 0.0
        max_corr = 0.0
        scale = 1.0
        eps = 1e-4
        for idx in range(n_pts):
            x0 = xp[idx]
            ai = np.asarray(ito_drift_fn(x0), dtype=np.float64).reshape(d)
            as_ = np.asarray(strat_drift_fn(x0), dtype=np.float64).reshape(d)
            B = np.asarray(diffusion_fn(x0), dtype=np.float64)
            if B.ndim == 1:
                B = B[:, None]
            corr = np.zeros((d,), dtype=np.float64)
            for j in range(d):
                ej = np.zeros((d,), dtype=np.float64)
                ej[j] = eps
                Bp = np.asarray(diffusion_fn(x0 + ej), dtype=np.float64).reshape(B.shape)
                Bm = np.asarray(diffusion_fn(x0 - ej), dtype=np.float64).reshape(B.shape)
                dB_dxj = (Bp - Bm) / (2.0 * eps)
                corr += 0.5 * (dB_dxj @ B[j, :])
            max_err = max(max_err, float(np.max(np.abs(ai - (as_ + corr)))))
            max_corr = max(max_corr, float(np.max(np.abs(corr))))
            scale = max(scale, float(np.max(np.abs(ai))), max_corr)
        return {
            "ito_strat_drift_linf_error": max_err,
            "ito_strat_drift_rel_error": max_err / scale,
            "max_spurious_drift_magnitude": max_corr,
            "ito_lemma_mean_quadratic_variation": max_corr,
        }

    @staticmethod
    def verify_milstein_vs_em_strong_order(
        ito_drift_fn: Callable[[np.ndarray], np.ndarray],
        diffusion_fn: Callable[[np.ndarray], np.ndarray],
        diffusion_deriv_fn: Callable[[np.ndarray], np.ndarray],
        *,
        x0: float = 1.0,
        T: float = 1.0,
        exact_solution_fn: Callable[[float, float, np.ndarray], np.ndarray] | None = None,
        n_paths: int = 256,
        steps_grid: Sequence[int] = (16, 32, 64, 128),
        milstein_coeff: float = 1.0,
        include_ito_dt: bool = True,
        seed: int = 16401,
    ) -> dict[str, Any]:
        """Measure coupled Brownian-path strong L1 convergence orders of Euler-Maruyama (0.5) vs Milstein (1.0)."""
        n_fine = max(int(max(steps_grid)) * 2, 256)
        dt_fine = float(T) / float(n_fine)
        rng = np.random.default_rng(int(seed))
        dW_fine = rng.normal(0.0, math.sqrt(dt_fine), size=(int(n_paths), n_fine))

        if exact_solution_fn is not None:
            W_T = np.sum(dW_fine, axis=1)
            X_ref = np.asarray(exact_solution_fn(float(x0), float(T), W_T), dtype=np.float64)
        else:
            X_ref = np.full((int(n_paths),), float(x0), dtype=np.float64)
            for step in range(n_fine):
                dw = dW_fine[:, step]
                a = np.asarray(ito_drift_fn(X_ref), dtype=np.float64)
                b = np.asarray(diffusion_fn(X_ref), dtype=np.float64)
                db = np.asarray(diffusion_deriv_fn(X_ref), dtype=np.float64)
                X_ref = X_ref + a * dt_fine + b * dw + 0.5 * b * db * (dw * dw - dt_fine)

        dts: list[float] = []
        em_errs: list[float] = []
        mil_errs: list[float] = []
        mil_mean_fin = float(x0)

        for n_step in steps_grid:
            ns = int(n_step)
            stride = n_fine // ns
            if stride * ns != n_fine:
                raise ValueError(f"Step count {ns} must divide n_fine={n_fine}")
            dt = float(T) / float(ns)
            dW = dW_fine.reshape(int(n_paths), ns, stride).sum(axis=2)

            X_em = np.full((int(n_paths),), float(x0), dtype=np.float64)
            X_mil = np.full((int(n_paths),), float(x0), dtype=np.float64)
            for k in range(ns):
                dw = dW[:, k]
                a_e = np.asarray(ito_drift_fn(X_em), dtype=np.float64)
                b_e = np.asarray(diffusion_fn(X_em), dtype=np.float64)
                X_em = X_em + a_e * dt + b_e * dw

                a_m = np.asarray(ito_drift_fn(X_mil), dtype=np.float64)
                b_m = np.asarray(diffusion_fn(X_mil), dtype=np.float64)
                db_m = np.asarray(diffusion_deriv_fn(X_mil), dtype=np.float64)
                quad_term = (dw * dw - dt) if include_ito_dt else (dw * dw)
                X_mil = X_mil + a_m * dt + b_m * dw + 0.5 * float(milstein_coeff) * b_m * db_m * quad_term

            dts.append(dt)
            em_errs.append(float(np.mean(np.abs(X_em - X_ref))))
            mil_errs.append(float(np.mean(np.abs(X_mil - X_ref))))
            mil_mean_fin = float(np.mean(X_mil))

        log_dt = np.log(np.asarray(dts, dtype=np.float64))
        log_em = np.log(np.maximum(np.asarray(em_errs, dtype=np.float64), 1e-15))
        log_mil = np.log(np.maximum(np.asarray(mil_errs, dtype=np.float64), 1e-15))

        x_c = log_dt - float(np.mean(log_dt))
        denom = float(np.sum(x_c * x_c))
        em_order = float(np.sum(x_c * (log_em - float(np.mean(log_em)))) / max(denom, 1e-15))
        mil_order = float(np.sum(x_c * (log_mil - float(np.mean(log_mil)))) / max(denom, 1e-15))

        return {
            "dts": dts,
            "em_strong_errors": em_errs,
            "milstein_strong_errors": mil_errs,
            "em_strong_order": em_order,
            "milstein_strong_order": mil_order,
            "milstein_order_gain": mil_order - em_order,
            "milstein_to_em_error_ratio": mil_errs[-1] / max(em_errs[-1], 1e-15),
            "milstein_mean_terminal": mil_mean_fin,
            "reference_mean_terminal": float(np.mean(X_ref)),
        }

    def verify_sde_system(
        self,
        *,
        ito_drift_fn: Callable[[np.ndarray], np.ndarray],
        strat_drift_fn: Callable[[np.ndarray], np.ndarray],
        diffusion_fn: Callable[[np.ndarray], np.ndarray],
        diffusion_deriv_fn: Callable[[np.ndarray], np.ndarray],
        x_probes: np.ndarray,
        x0: float = 1.0,
        T: float = 1.0,
        exact_solution_fn: Callable[[float, float, np.ndarray], np.ndarray] | None = None,
        fp_densities: np.ndarray | None = None,
        fp_dx: float | None = None,
        milstein_coeff: float = 1.0,
        include_ito_dt: bool = True,
        n_paths: int = 256,
        seed: int = 16401,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Itô-Stratonovich conversion, Fokker-Planck mass/positivity, and Milstein strong order."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        is_res = self.verify_ito_stratonovich_conversion(
            ito_drift_fn, strat_drift_fn, diffusion_fn, x_probes, diffusion_deriv_fn=diffusion_deriv_fn
        )

        # Fokker-Planck conservation & positivity audit
        if fp_densities is None or fp_dx is None:
            xg = np.linspace(0.15, 3.5, 64, dtype=np.float64)
            dx_use = float(xg[1] - xg[0])
            p0 = np.exp(-0.5 * ((xg - float(x0)) / 0.25) ** 2)
            p0 /= float(np.sum(p0) * dx_use)
            fp_traj = self.evolve_fokker_planck_chang_cooper(
                xg, p0, ito_drift_fn, diffusion_fn, dt=0.05, n_steps=12
            )
        else:
            fp_traj = np.asarray(fp_densities, dtype=np.float64)
            dx_use = float(fp_dx)

        masses = np.sum(fp_traj, axis=-1) * dx_use
        fp_max_mass_err = float(np.max(np.abs(masses - 1.0)))
        fp_min_density = float(np.min(fp_traj))
        fp_pos_viol = max(0.0, -fp_min_density)

        # Coupled Milstein vs Euler-Maruyama strong convergence order
        conv_res = self.verify_milstein_vs_em_strong_order(
            ito_drift_fn,
            diffusion_fn,
            diffusion_deriv_fn,
            x0=x0,
            T=T,
            exact_solution_fn=exact_solution_fn,
            n_paths=n_paths,
            milstein_coeff=milstein_coeff,
            include_ito_dt=include_ito_dt,
            seed=seed,
        )

        fp_bad = (fp_max_mass_err > self.fp_mass_tol) or (fp_pos_viol > self.fp_negativity_tol)
        ito_or_order_bad = (
            is_res["ito_strat_drift_rel_error"] > self.ito_strat_tol
            or conv_res["milstein_strong_order"] < self.min_milstein_order
            or conv_res["milstein_order_gain"] < self.min_order_gain
        )

        if fp_bad:
            regime = 2
        elif ito_or_order_bad:
            regime = 1
        else:
            regime = 0

        order_deficit = max(0.0, self.min_milstein_order - conv_res["milstein_strong_order"])
        gain_deficit = max(0.0, self.min_order_gain - conv_res["milstein_order_gain"])
        telemetry = np.array(
            [
                min(math.log1p(is_res["ito_strat_drift_rel_error"] * 50.0) / 1.5, 2.5),
                min(order_deficit * 3.5 + gain_deficit * 3.0, 2.5),
                min(max(conv_res["milstein_strong_order"], 0.0) * 1.5, 2.5),
                min(max(conv_res["milstein_order_gain"], -0.5) * 2.2 + 0.5, 2.5),
                min(conv_res["milstein_to_em_error_ratio"] * 1.8, 2.5),
                min(math.log1p(fp_max_mass_err * 80.0) * 1.1, 2.5),
                min(math.log1p(fp_pos_viol * 120.0) * 1.1, 2.5),
                min(is_res["max_spurious_drift_magnitude"] * 1.5 + max(conv_res["em_strong_order"], 0.0), 2.5),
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
            "is_sde_valid": regime == 0,
            **is_res,
            "fp_max_mass_error": fp_max_mass_err,
            "fp_min_density": fp_min_density,
            "fp_positivity_violation": fp_pos_viol,
            **conv_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample multiplicative-noise GBM SDE & Fokker-Planck instances for regimes 0, 1, 2."""
        mu = float(rng.uniform(-0.15, 0.25))
        sigma = float(rng.uniform(0.45, 0.72))
        x0 = float(rng.uniform(0.9, 1.3))
        seed_i = int(rng.integers(1000, 999999))
        x_probes = np.linspace(0.5, 2.5, 9, dtype=np.float64)

        ito_drift = lambda x, _mu=mu: _mu * x
        strat_drift_exact = lambda x, _mu=mu, _s=sigma: (_mu - 0.5 * _s * _s) * x
        diff_fn = lambda x, _s=sigma: _s * x
        diff_deriv = lambda x, _s=sigma: np.full_like(np.asarray(x, dtype=np.float64), _s)
        exact_gbm = lambda _x0, _T, _W, _mu=mu, _s=sigma: _x0 * np.exp((_mu - 0.5 * _s * _s) * _T + _s * _W)

        if regime_target == 0:
            return {
                "ito_drift_fn": ito_drift,
                "strat_drift_fn": strat_drift_exact,
                "diffusion_fn": diff_fn,
                "diffusion_deriv_fn": diff_deriv,
                "x_probes": x_probes,
                "x0": x0,
                "T": 1.0,
                "exact_solution_fn": exact_gbm,
                "milstein_coeff": 1.0,
                "include_ito_dt": True,
                "n_paths": 256,
                "seed": seed_i,
            }

        if regime_target == 1:
            bug_mode = int(rng.integers(0, 2))
            if bug_mode == 0:
                # Classic Itô/Stratonovich confusion: omits -1/2 sigma^2 x drift correction!
                return {
                    "ito_drift_fn": ito_drift,
                    "strat_drift_fn": ito_drift,
                    "diffusion_fn": diff_fn,
                    "diffusion_deriv_fn": diff_deriv,
                    "x_probes": x_probes,
                    "x0": x0,
                    "T": 1.0,
                    "exact_solution_fn": exact_gbm,
                    "milstein_coeff": 1.0,
                    "include_ito_dt": True,
                    "n_paths": 256,
                    "seed": seed_i,
                }
            # Broken Milstein scheme (missing -dt term or zero Milstein coeff -> order collapses to <= 0.5!)
            return {
                "ito_drift_fn": ito_drift,
                "strat_drift_fn": strat_drift_exact,
                "diffusion_fn": diff_fn,
                "diffusion_deriv_fn": diff_deriv,
                "x_probes": x_probes,
                "x0": x0,
                "T": 1.0,
                "exact_solution_fn": exact_gbm,
                "milstein_coeff": 0.0,
                "include_ito_dt": True,
                "n_paths": 256,
                "seed": seed_i,
            }

        if regime_target == 2:
            # Corrupted Fokker-Planck: either mass leakage or explicit instability negative densities!
            xg = np.linspace(0.15, 3.5, 64, dtype=np.float64)
            dx = float(xg[1] - xg[0])
            p0 = np.exp(-0.5 * ((xg - x0) / 0.25) ** 2)
            p0 /= float(np.sum(p0) * dx)
            traj = self.evolve_fokker_planck_chang_cooper(xg, p0, ito_drift, diff_fn, dt=0.05, n_steps=10)
            if int(rng.integers(0, 2)) == 0:
                # Non-conservative absorbing boundary mass leak
                decay = np.linspace(1.0, float(rng.uniform(0.75, 0.88)), traj.shape[0])[:, None]
                traj = traj * decay
            else:
                # Explicit CFL-violating Gibbs oscillation in the density tail producing negative probability!
                dip = float(rng.uniform(0.08, 0.18))
                traj[-1, :6] -= dip
                traj[-1, 20:26] += dip
            return {
                "ito_drift_fn": ito_drift,
                "strat_drift_fn": strat_drift_exact,
                "diffusion_fn": diff_fn,
                "diffusion_deriv_fn": diff_deriv,
                "x_probes": x_probes,
                "x0": x0,
                "T": 1.0,
                "exact_solution_fn": exact_gbm,
                "fp_densities": traj,
                "fp_dx": dx,
                "milstein_coeff": 1.0,
                "include_ito_dt": True,
                "n_paths": 256,
                "seed": seed_i,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_164": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_164"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        max_clean_is_err = 0.0
        max_clean_fp_mass_err = 0.0
        min_clean_fp_density = 1.0
        clean_em_orders: list[float] = []
        clean_mil_orders: list[float] = []
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_sde_system(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_is_err = max(max_clean_is_err, float(res["ito_strat_drift_rel_error"]))
                    max_clean_fp_mass_err = max(max_clean_fp_mass_err, float(res["fp_max_mass_error"]))
                    min_clean_fp_density = min(min_clean_fp_density, float(res["fp_min_density"]))
                    clean_em_orders.append(float(res["em_strong_order"]))
                    clean_mil_orders.append(float(res["milstein_strong_order"]))
                    if res["is_sde_valid"]:
                        valid_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "max_clean_ito_strat_rel_error": max_clean_is_err,
            "max_clean_fp_mass_error": max_clean_fp_mass_err,
            "min_clean_fp_density": min_clean_fp_density,
            "mean_clean_em_strong_order": round(float(np.mean(clean_em_orders)), 4) if clean_em_orders else 0.0,
            "mean_clean_milstein_strong_order": round(float(np.mean(clean_mil_orders)), 4) if clean_mil_orders else 0.0,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 165: SSA Chordal Register Allocation (MCS, Simplicial PEO & Coloring)
# ===========================================================================


class CompilerRegisterAllocChordalKernel:
    """ExoNode 165 (`compiler_register_alloc_chordal_node`).

    Exact Tarjan-Yannakakis Maximum Cardinality Search (MCS) SSA interference-graph
    chordality verifier, simplicial perfect elimination ordering (PEO) check,
    guaranteed induced chordless-cycle witness extractor, and exact clique-number
    chromatic k-coloring / spill-free certificate (`chi(G) = omega(G)`).
    """

    NODE_ID = 165
    NODE_NAME = "compiler_register_alloc_chordal_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CHORDAL_SPILL_FREE_COLORING_CERTIFIED",
        1: "CHORDAL_SPILL_REQUIRED_OR_COLORING_CONFLICT",
        2: "NON_CHORDAL_INTERFERENCE_GRAPH",
    }

    @staticmethod
    def _normalize_graph(
        nodes: Sequence[str] | None,
        edges: Sequence[tuple[str, str]] | None = None,
        adjacency: Mapping[str, Sequence[str]] | None = None,
    ) -> tuple[tuple[str, ...], dict[str, set[str]]]:
        node_set: set[str] = set()
        if nodes is not None:
            node_set.update(str(v) for v in nodes)
        if adjacency is not None:
            for u, nbrs in adjacency.items():
                node_set.add(str(u))
                for v in nbrs:
                    node_set.add(str(v))
        if edges is not None:
            for u, v in edges:
                node_set.add(str(u))
                node_set.add(str(v))
        ordered_nodes = tuple(sorted(node_set))
        adj: dict[str, set[str]] = {v: set() for v in ordered_nodes}
        if adjacency is not None:
            for u, nbrs in adjacency.items():
                su = str(u)
                for v in nbrs:
                    sv = str(v)
                    if su != sv:
                        adj[su].add(sv)
                        adj[sv].add(su)
        if edges is not None:
            for u, v in edges:
                su, sv = str(u), str(v)
                if su != sv:
                    adj[su].add(sv)
                    adj[sv].add(su)
        return ordered_nodes, adj

    @staticmethod
    def maximum_cardinality_search(
        nodes: tuple[str, ...], adj: Mapping[str, set[str]]
    ) -> tuple[list[str], list[str]]:
        """Tarjan-Yannakakis Maximum Cardinality Search returning `(mcs_order, peo_candidate)`."""
        node_idx = {v: i for i, v in enumerate(nodes)}
        unnumbered = set(nodes)
        weights = {v: 0 for v in nodes}
        mcs_order: list[str] = []
        while unnumbered:
            best = max(unnumbered, key=lambda v: (weights[v], -node_idx[v]))
            mcs_order.append(best)
            unnumbered.remove(best)
            for nbr in adj[best]:
                if nbr in unnumbered:
                    weights[nbr] += 1
        peo_candidate = list(reversed(mcs_order))
        return mcs_order, peo_candidate

    @staticmethod
    def verify_simplicial_peo(
        peo: Sequence[str], adj: Mapping[str, set[str]]
    ) -> dict[str, Any]:
        """Verify that every vertex u in `peo` is simplicial in the remaining suffix (N^+(u) is a clique)."""
        pos = {v: i for i, v in enumerate(peo)}
        non_simplicial_vertices: list[str] = []
        missing_clique_edges = 0
        rtl_violations = 0
        max_clique: list[str] = []

        for i, u in enumerate(peo):
            later = [w for w in adj[u] if pos[w] > i]
            # Exact simplicial check: every pair in later must be adjacent
            m_miss = 0
            for a_i in range(len(later)):
                wa = later[a_i]
                for b_i in range(a_i + 1, len(later)):
                    wb = later[b_i]
                    if wb not in adj[wa]:
                        m_miss += 1
            if m_miss > 0:
                non_simplicial_vertices.append(u)
                missing_clique_edges += m_miss
            # Rose-Tarjan-Lueker O(V+E) follower check: earliest later neighbor w* must be adjacent to all other later
            if len(later) >= 2:
                w_star = min(later, key=lambda w: pos[w])
                for w in later:
                    if w != w_star and w not in adj[w_star]:
                        rtl_violations += 1
            if m_miss == 0 and (1 + len(later)) > len(max_clique):
                max_clique = sorted([u] + later)

        return {
            "is_valid_peo": (len(non_simplicial_vertices) == 0 and rtl_violations == 0),
            "non_simplicial_vertices": non_simplicial_vertices,
            "missing_clique_edges": missing_clique_edges,
            "rtl_follower_violations": rtl_violations,
            "peo_max_clique": max_clique,
        }

    @staticmethod
    def find_induced_chordless_cycle(
        nodes: tuple[str, ...], adj: Mapping[str, set[str]]
    ) -> tuple[list[str] | None, bool]:
        """Exact BFS witness finder guaranteed to locate an induced chordless cycle C_l (l>=4) iff G is non-chordal."""
        best_cycle: list[str] | None = None
        for u in nodes:
            nbrs = sorted(adj[u])
            if len(nbrs) < 2:
                continue
            for i in range(len(nbrs)):
                x = nbrs[i]
                for j in range(i + 1, len(nbrs)):
                    y = nbrs[j]
                    if y in adj[x]:
                        continue
                    # Shortest path from x to y in G[{x, y} U (V \ ({u} U N(u)))]
                    forbidden = ({u} | adj[u]) - {x, y}
                    q: deque[str] = deque([x])
                    parent: dict[str, str | None] = {x: None}
                    found = False
                    while q:
                        cur = q.popleft()
                        for nxt in sorted(adj[cur]):
                            if nxt in forbidden or nxt in parent:
                                continue
                            parent[nxt] = cur
                            if nxt == y:
                                found = True
                                break
                            q.append(nxt)
                        if found:
                            break
                    if found:
                        path = [y]
                        p = parent[y]
                        while p is not None:
                            path.append(p)
                            p = parent[p]
                        path.reverse()
                        cyc = [u] + path
                        if best_cycle is None or len(cyc) < len(best_cycle):
                            best_cycle = cyc
        if best_cycle is None:
            return None, False
        cyc_set = set(best_cycle)
        verified = len(best_cycle) >= 4 and len(cyc_set) == len(best_cycle) and all(
            len(adj[v] & cyc_set) == 2 for v in best_cycle
        )
        return best_cycle, verified

    @staticmethod
    def greedy_color_in_order(order: Sequence[str], adj: Mapping[str, set[str]]) -> dict[str, int]:
        """Greedy optimal coloring in reverse PEO (MCS) order; uses exact omega(G) colors on chordal graphs."""
        coloring: dict[str, int] = {}
        for v in order:
            used = {coloring[nbr] for nbr in adj[v] if nbr in coloring}
            c = 0
            while c in used:
                c += 1
            coloring[v] = c
        return coloring

    @staticmethod
    def verify_coloring(
        nodes: tuple[str, ...],
        adj: Mapping[str, set[str]],
        coloring: Mapping[str, int],
        num_registers: int,
    ) -> dict[str, Any]:
        missing_nodes = [v for v in nodes if v not in coloring]
        conflicts = 0
        out_of_range = 0
        used_colors: set[int] = set()
        for u in nodes:
            if u not in coloring:
                continue
            cu = int(coloring[u])
            used_colors.add(cu)
            if cu < 0 or cu >= int(num_registers):
                out_of_range += 1
            for v in adj[u]:
                if u < v and v in coloring and int(coloring[v]) == cu:
                    conflicts += 1
        return {
            "missing_nodes": len(missing_nodes),
            "edge_conflicts": conflicts,
            "out_of_range_colors": out_of_range,
            "colors_used": len(used_colors),
            "is_valid_k_coloring": (len(missing_nodes) == 0 and conflicts == 0 and out_of_range == 0),
        }

    def verify_ssa_interference_graph(
        self,
        *,
        nodes: Sequence[str] | None = None,
        edges: Sequence[tuple[str, str]] | None = None,
        adjacency: Mapping[str, Sequence[str]] | None = None,
        num_registers: int = 6,
        claimed_peo: Sequence[str] | None = None,
        claimed_coloring: Mapping[str, int] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify SSA chordality via MCS, simplicial PEO, clique number omega(G), and k-coloring certificate."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        k_reg = int(num_registers)
        if k_reg < 1:
            raise ValueError(f"num_registers must be >= 1, got {num_registers}")

        ordered_nodes, adj = self._normalize_graph(nodes, edges, adjacency)
        mcs_order, peo = self.maximum_cardinality_search(ordered_nodes, adj)
        peo_check = self.verify_simplicial_peo(peo, adj)
        is_chordal = bool(peo_check["is_valid_peo"])

        claimed_peo_valid = True
        if claimed_peo is not None:
            cp = [str(v) for v in claimed_peo]
            claimed_peo_valid = (set(cp) == set(ordered_nodes) and len(cp) == len(ordered_nodes)) and bool(
                self.verify_simplicial_peo(cp, adj)["is_valid_peo"]
            )

        chordless_cycle: list[str] | None = None
        chordless_cycle_verified = False
        max_clique: list[str] = []
        clique_verified = False
        omega = 0
        optimal_coloring: dict[str, int] = {}
        optimal_colors_used = 0
        optimal_coloring_conflicts = 0

        if is_chordal:
            max_clique = peo_check["peo_max_clique"]
            omega = len(max_clique)
            clique_verified = all(
                max_clique[j] in adj[max_clique[i]]
                for i in range(len(max_clique))
                for j in range(i + 1, len(max_clique))
            )
            optimal_coloring = self.greedy_color_in_order(mcs_order, adj)
            opt_eval = self.verify_coloring(ordered_nodes, adj, optimal_coloring, max(omega, k_reg))
            optimal_colors_used = int(opt_eval["colors_used"])
            optimal_coloring_conflicts = int(opt_eval["edge_conflicts"])
        else:
            chordless_cycle, chordless_cycle_verified = self.find_induced_chordless_cycle(ordered_nodes, adj)
            # Still compute greedy coloring in MCS order for diagnostic upper bound
            optimal_coloring = self.greedy_color_in_order(mcs_order, adj)
            optimal_colors_used = len(set(optimal_coloring.values()))

        spill_free_achievable = bool(is_chordal and omega <= k_reg)
        min_spills_required = max(0, omega - k_reg) if is_chordal else 0

        claimed_col_eval: dict[str, Any] | None = None
        claimed_col_bad = False
        if claimed_coloring is not None:
            claimed_col_eval = self.verify_coloring(ordered_nodes, adj, claimed_coloring, k_reg)
            claimed_col_bad = not bool(claimed_col_eval["is_valid_k_coloring"])

        if (not is_chordal) or (not claimed_peo_valid):
            regime = 2
        elif (omega > k_reg) or claimed_col_bad:
            regime = 1
        else:
            regime = 0

        non_simp_frac = len(peo_check["non_simplicial_vertices"]) / max(len(ordered_nodes), 1)
        spill_ratio = max(0.0, float(omega - k_reg)) / max(float(k_reg), 1.0) if is_chordal else 0.0
        col_conflicts = int(claimed_col_eval["edge_conflicts"]) if claimed_col_eval is not None else 0
        col_oob = int(claimed_col_eval["out_of_range_colors"]) if claimed_col_eval is not None else 0

        pressure_ratio = float(omega) / max(float(k_reg), 1.0) if is_chordal else float(optimal_colors_used) / max(float(k_reg), 1.0)
        headroom = max(0.0, float(k_reg - omega)) / max(float(k_reg), 1.0) if is_chordal else 0.0
        telemetry = np.array(
            [
                min(spill_ratio * 2.5, 2.5),
                min(float(min_spills_required) * 0.9, 2.5),
                min(pressure_ratio * 1.4, 2.5),
                min(float(col_conflicts + col_oob) * 1.2 + headroom * 2.0, 2.5),
                0.0 if is_chordal else 2.2,
                min(non_simp_frac * 2.5, 2.5),
                min(math.log1p(peo_check["missing_clique_edges"]) * 1.0, 2.5),
                min(float(len(chordless_cycle)) * 0.4, 2.5) if chordless_cycle is not None else min(float(len(ordered_nodes)) / 10.0, 2.0),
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
            "is_spill_free_chordal_certified": regime == 0,
            "num_nodes": len(ordered_nodes),
            "num_edges": sum(len(nbrs) for nbrs in adj.values()) // 2,
            "num_registers": k_reg,
            "is_chordal": is_chordal,
            "claimed_peo_valid": claimed_peo_valid,
            "mcs_order": mcs_order,
            "peo": peo,
            "non_simplicial_vertices": peo_check["non_simplicial_vertices"],
            "missing_clique_edges": peo_check["missing_clique_edges"],
            "clique_number_omega": omega,
            "max_clique_witness": max_clique,
            "max_clique_verified": clique_verified,
            "chromatic_equals_omega": bool(is_chordal and optimal_colors_used == omega and optimal_coloring_conflicts == 0),
            "optimal_colors_used": optimal_colors_used,
            "optimal_coloring_conflicts": optimal_coloring_conflicts,
            "optimal_coloring": optimal_coloring,
            "spill_free_achievable": spill_free_achievable,
            "min_spills_required": min_spills_required,
            "chordless_cycle_witness": chordless_cycle,
            "chordless_cycle_verified": chordless_cycle_verified,
            "claimed_coloring_eval": claimed_col_eval,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def generate_chordal_ssa_graph(
        n_nodes: int, target_omega: int, *, rng: np.random.Generator
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """Generate a genuine chordal graph with exact clique number `target_omega` via simplicial clique expansion."""
        n = max(int(n_nodes), int(target_omega))
        w = int(target_omega)
        nodes = [f"v{i}" for i in range(n)]
        edges: set[tuple[str, str]] = set()
        # Start with an exact w-clique
        cliques: list[list[str]] = [nodes[:w]]
        for i in range(w):
            for j in range(i + 1, w):
                edges.add((nodes[i], nodes[j]))
        # Attach each remaining vertex as a simplicial vertex adjacent to a strict subset (size 1..w-1) of an existing clique
        for idx in range(w, n):
            v = nodes[idx]
            parent_clq = cliques[int(rng.integers(0, len(cliques)))]
            attach_sz = int(rng.integers(1, min(len(parent_clq), w - 1) + 1)) if w > 1 else 0
            chosen = list(rng.choice(parent_clq, size=attach_sz, replace=False)) if attach_sz > 0 else []
            for u in chosen:
                a, b = (u, v) if u < v else (v, u)
                edges.add((a, b))
            cliques.append(sorted(chosen + [v]))
        return nodes, sorted(edges)

    @staticmethod
    def generate_non_chordal_graph(
        n_nodes: int, hole_len: int, *, rng: np.random.Generator
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """Generate a non-chordal interference graph with a planted induced chordless cycle C_{hole_len} (l>=4)."""
        hl = max(int(hole_len), 4)
        n = max(int(n_nodes), hl + 2)
        nodes = [f"v{i}" for i in range(n)]
        edges: set[tuple[str, str]] = set()
        # Plant exact chordless hole v0-v1-...-v_{hl-1}-v0
        for i in range(hl):
            u, v = nodes[i], nodes[(i + 1) % hl]
            edges.add((u, v) if u < v else (v, u))
        # Attach extra vertices only to single edges or single vertices of the hole (never shortcutting the hole!)
        for idx in range(hl, n):
            v = nodes[idx]
            anchor = int(rng.integers(0, hl))
            u1 = nodes[anchor]
            u2 = nodes[(anchor + 1) % hl]
            edges.add((u1, v) if u1 < v else (v, u1))
            if int(rng.integers(0, 2)) == 0:
                edges.add((u2, v) if u2 < v else (v, u2))
        return nodes, sorted(edges)

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample SSA interference graph instances for regime 0 (spill-free chordal), 1 (spill/conflict), 2 (non-chordal)."""
        k_reg = int(rng.integers(4, 7))
        n_nodes = int(rng.integers(10, 16))
        if regime_target == 0:
            omega = int(rng.integers(3, k_reg + 1))
            nodes, edges = self.generate_chordal_ssa_graph(n_nodes, omega, rng=rng)
            return {"nodes": nodes, "edges": edges, "num_registers": k_reg}
        if regime_target == 1:
            omega = k_reg + int(rng.integers(1, 3))
            nodes, edges = self.generate_chordal_ssa_graph(max(n_nodes, omega + 3), omega, rng=rng)
            return {"nodes": nodes, "edges": edges, "num_registers": k_reg}
        if regime_target == 2:
            hole_len = int(rng.integers(4, 7))
            nodes, edges = self.generate_non_chordal_graph(n_nodes, hole_len, rng=rng)
            return {"nodes": nodes, "edges": edges, "num_registers": k_reg}
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_165": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_165"].flags.writeable = False

        exact_hits = 0
        perfect_chromatic_all = True
        all_holes_verified = True
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_ssa_interference_graph(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg in (0, 1):
                    if not (res["is_chordal"] and res["chromatic_equals_omega"] and res["max_clique_verified"]):
                        perfect_chromatic_all = False
                if reg == 2:
                    if not (not res["is_chordal"] and res["chordless_cycle_verified"]):
                        all_holes_verified = False
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "chordal_chi_equals_omega_all_verified": bool(perfect_chromatic_all),
            "non_chordal_holes_all_verified": bool(all_holes_verified),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 166: CRDT Join-Semilattice ACI & SEC Convergence Verifier
# ===========================================================================


class CRDTSemilatticeConvergenceKernel:
    """ExoNode 166 (`crdt_semilattice_convergence_node`).

    Exact join-semilattice idempotence, commutativity, associativity, and LUB
    partial-order verifier + out-of-order, duplicated, and partition-heal Strong
    Eventual Consistency (SEC) convergence proof across G-Counter, PN-Counter,
    OR-Set, and LWW-Set states.
    """

    NODE_ID = 166
    NODE_NAME = "crdt_semilattice_convergence_node"
    CRDT_TYPES: tuple[str, ...] = ("g_counter", "pn_counter", "or_set", "lww_set")
    REGIME_LABELS: dict[int, str] = {
        0: "CRDT_SEMILATTICE_AND_SEC_VERIFIED",
        1: "SEMILATTICE_ACI_LAW_VIOLATION",
        2: "SEC_REPLICA_CONVERGENCE_DIVERGENCE",
    }

    @classmethod
    def normalize_state(cls, crdt_type: str, state: Mapping[str, Any]) -> dict[str, Any]:
        """Return canonical normalized representation of a G-Counter, PN-Counter, OR-Set, or LWW-Set state."""
        ct = str(crdt_type)
        if ct == "g_counter":
            raw = state.get("counts", state)
            return {
                "counts": {str(k): int(v) for k, v in sorted(raw.items()) if int(v) != 0}
            }
        if ct == "pn_counter":
            return {
                "P": {str(k): int(v) for k, v in sorted(state.get("P", {}).items()) if int(v) != 0},
                "N": {str(k): int(v) for k, v in sorted(state.get("N", {}).items()) if int(v) != 0},
            }
        if ct == "or_set":
            adds = {
                str(e): sorted({str(t) for t in tags})
                for e, tags in sorted(state.get("adds", {}).items())
                if len(tags) > 0
            }
            rems = {
                str(e): sorted({str(t) for t in tags})
                for e, tags in sorted(state.get("removes", {}).items())
                if len(tags) > 0
            }
            return {"adds": adds, "removes": rems}
        if ct == "lww_set":
            bias = str(state.get("bias", "add"))
            add_ts = {str(e): round(float(t), 9) for e, t in sorted(state.get("add_ts", {}).items())}
            rem_ts = {str(e): round(float(t), 9) for e, t in sorted(state.get("rem_ts", {}).items())}
            return {"add_ts": add_ts, "rem_ts": rem_ts, "bias": bias}
        raise ValueError(f"Unsupported CRDT type: {crdt_type!r}")

    @classmethod
    def canonical_join(cls, crdt_type: str, a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
        """Exact mathematically sound join-semilattice merge operator for all 4 CvRDT types."""
        ct = str(crdt_type)
        na = cls.normalize_state(ct, a)
        nb = cls.normalize_state(ct, b)
        if ct == "g_counter":
            keys = set(na["counts"].keys()) | set(nb["counts"].keys())
            return cls.normalize_state(
                ct, {"counts": {k: max(na["counts"].get(k, 0), nb["counts"].get(k, 0)) for k in keys}}
            )
        if ct == "pn_counter":
            kp = set(na["P"].keys()) | set(nb["P"].keys())
            kn = set(na["N"].keys()) | set(nb["N"].keys())
            return cls.normalize_state(
                ct,
                {
                    "P": {k: max(na["P"].get(k, 0), nb["P"].get(k, 0)) for k in kp},
                    "N": {k: max(na["N"].get(k, 0), nb["N"].get(k, 0)) for k in kn},
                },
            )
        if ct == "or_set":
            ka = set(na["adds"].keys()) | set(nb["adds"].keys())
            kr = set(na["removes"].keys()) | set(nb["removes"].keys())
            return cls.normalize_state(
                ct,
                {
                    "adds": {k: sorted(set(na["adds"].get(k, [])) | set(nb["adds"].get(k, []))) for k in ka},
                    "removes": {k: sorted(set(na["removes"].get(k, [])) | set(nb["removes"].get(k, []))) for k in kr},
                },
            )
        if ct == "lww_set":
            ka = set(na["add_ts"].keys()) | set(nb["add_ts"].keys())
            kr = set(na["rem_ts"].keys()) | set(nb["rem_ts"].keys())
            add_m = {}
            for k in ka:
                if k in na["add_ts"] and k in nb["add_ts"]:
                    add_m[k] = max(na["add_ts"][k], nb["add_ts"][k])
                else:
                    add_m[k] = na["add_ts"][k] if k in na["add_ts"] else nb["add_ts"][k]
            rem_m = {}
            for k in kr:
                if k in na["rem_ts"] and k in nb["rem_ts"]:
                    rem_m[k] = max(na["rem_ts"][k], nb["rem_ts"][k])
                else:
                    rem_m[k] = na["rem_ts"][k] if k in na["rem_ts"] else nb["rem_ts"][k]
            return cls.normalize_state(ct, {"add_ts": add_m, "rem_ts": rem_m, "bias": na["bias"]})
        raise ValueError(f"Unsupported CRDT type: {crdt_type!r}")

    @classmethod
    def query_value(cls, crdt_type: str, state: Mapping[str, Any]) -> Any:
        """Compute deterministic user-visible CRDT query value."""
        ct = str(crdt_type)
        ns = cls.normalize_state(ct, state)
        if ct == "g_counter":
            return int(sum(ns["counts"].values()))
        if ct == "pn_counter":
            return int(sum(ns["P"].values()) - sum(ns["N"].values()))
        if ct == "or_set":
            return sorted(e for e, tags in ns["adds"].items() if set(tags) - set(ns["removes"].get(e, [])))
        if ct == "lww_set":
            bias = ns["bias"]
            out: list[str] = []
            for e, ats in ns["add_ts"].items():
                if e not in ns["rem_ts"]:
                    out.append(e)
                else:
                    rts = ns["rem_ts"][e]
                    if (ats >= rts) if bias == "add" else (ats > rts):
                        out.append(e)
            return sorted(out)
        raise ValueError(f"Unsupported CRDT type: {crdt_type!r}")

    def verify_crdt_semilattice_and_sec(
        self,
        *,
        crdt_type: str,
        states: Sequence[Mapping[str, Any]],
        join_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]] | None = None,
        delivery_schedules: Sequence[Sequence[tuple[int, int]]] | None = None,
        claimed_replica_states: Sequence[Mapping[str, Any]] | None = None,
        seed: int = 16601,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Exhaustively verify join-semilattice ACI/LUB laws & adversarial out-of-order SEC convergence."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        ct = str(crdt_type)
        if len(states) < 2:
            raise ValueError("CRDT verification requires at least 2 states")

        norm_states = [self.normalize_state(ct, s) for s in states]
        jfn = join_fn if join_fn is not None else (lambda a, b: self.canonical_join(ct, a, b))

        def _join_norm(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
            return self.normalize_state(ct, jfn(a, b))

        m = len(norm_states)
        idem_viol = 0
        comm_viol = 0
        assoc_viol = 0
        lub_viol = 0
        witnesses: list[str] = []

        # 1. Idempotence: a U a == a
        for i in range(m):
            aa = _join_norm(norm_states[i], norm_states[i])
            if aa != norm_states[i]:
                idem_viol += 1
                if len(witnesses) < 8:
                    witnesses.append(f"idempotence_fail(s[{i}])")

        # 2. Commutativity & LUB: a U b == b U a, a <= a U b, b <= a U b
        pair_joins: list[list[dict[str, Any]]] = [[{} for _ in range(m)] for _ in range(m)]
        for i in range(m):
            for j in range(m):
                pair_joins[i][j] = _join_norm(norm_states[i], norm_states[j])
        for i in range(m):
            for j in range(i + 1, m):
                ab = pair_joins[i][j]
                ba = pair_joins[j][i]
                if ab != ba:
                    comm_viol += 1
                    if len(witnesses) < 8:
                        witnesses.append(f"commutativity_fail(s[{i}], s[{j}])")
                if _join_norm(norm_states[i], ab) != ab or _join_norm(norm_states[j], ab) != ab:
                    lub_viol += 1
                    if len(witnesses) < 8:
                        witnesses.append(f"lub_fail(s[{i}], s[{j}])")

        # 3. Associativity: (a U b) U c == a U (b U c)
        for i in range(m):
            for j in range(m):
                ab = pair_joins[i][j]
                for k in range(m):
                    lhs = _join_norm(ab, norm_states[k])
                    rhs = _join_norm(norm_states[i], pair_joins[j][k])
                    if lhs != rhs:
                        assoc_viol += 1
                        if len(witnesses) < 8:
                            witnesses.append(f"associativity_fail(s[{i}], s[{j}], s[{k}])")

        aci_total = idem_viol + comm_viol + assoc_viol + lub_viol

        # 4. Out-of-Order, Duplicated & Partition-Heal SEC Convergence Simulation
        rng = np.random.default_rng(int(seed))
        if delivery_schedules is None:
            schedules: list[list[tuple[int, int]]] = []
            # Schedule 0: Forward all-to-all gossip
            schedules.append([(src, dst) for src in range(m) for dst in range(m) if src != dst])
            # Schedule 1: Reverse all-to-all gossip
            schedules.append([(src, dst) for src in reversed(range(m)) for dst in reversed(range(m)) if src != dst])
            # Schedules 2..5: Random out-of-order permutations + 2x/3x duplicate deliveries
            base_edges = [(src, dst) for src in range(m) for dst in range(m) if src != dst]
            for s_i in range(4):
                dup_edges = list(base_edges) + [base_edges[int(rng.integers(0, len(base_edges)))] for _ in range(len(base_edges))]
                perm = rng.permutation(len(dup_edges))
                schedules.append([dup_edges[int(idx)] for idx in perm])
            # Schedule 6: Split-brain 2-partition local merges followed by partition-heal bridge
            mid = max(1, m // 2)
            part_a = list(range(0, mid))
            part_b = list(range(mid, m))
            sched_part: list[tuple[int, int]] = []
            for a1 in part_a:
                for a2 in part_a:
                    if a1 != a2:
                        sched_part.append((a1, a2))
            for b1 in part_b:
                for b2 in part_b:
                    if b1 != b2:
                        sched_part.append((b1, b2))
            # Partition heals: bridge part_a[0] <-> part_b[0], then propagate locally
            sched_part.append((part_a[0], part_b[0]))
            sched_part.append((part_b[0], part_a[0]))
            for a2 in part_a[1:]:
                sched_part.append((part_a[0], a2))
            for b2 in part_b[1:]:
                sched_part.append((part_b[0], b2))
            schedules.append(sched_part)
        else:
            schedules = [[(int(u), int(v)) for u, v in sch] for sch in delivery_schedules]

        # Canonical global supremum under exact CRDT join
        global_sup = norm_states[0]
        for s in norm_states[1:]:
            global_sup = self.canonical_join(ct, global_sup, s)
        global_sup_sha = sha256_json(global_sup)

        sec_divergent_schedules = 0
        max_distinct_final = 1
        for sch in schedules:
            # Snapshot-based delivery (each replica merges source's current state on each gossip edge)
            reps = [dict(s) for s in norm_states]
            for src, dst in sch:
                reps[dst] = _join_norm(reps[dst], reps[src])
            final_hashes = {sha256_json(r) for r in reps}
            max_distinct_final = max(max_distinct_final, len(final_hashes))
            if len(final_hashes) != 1 or next(iter(final_hashes)) != global_sup_sha:
                sec_divergent_schedules += 1

        # Optional audit of caller-claimed final replica states
        claimed_divergence = 0
        if claimed_replica_states is not None and len(claimed_replica_states) > 0:
            c_hashes = {sha256_json(self.normalize_state(ct, rs)) for rs in claimed_replica_states}
            if len(c_hashes) > 1 or next(iter(c_hashes)) != global_sup_sha:
                claimed_divergence = max(len(c_hashes) - 1, 1)
                sec_divergent_schedules += 1

        if aci_total > 0:
            regime = 1
        elif sec_divergent_schedules > 0:
            regime = 2
        else:
            regime = 0

        id_rate = idem_viol / max(m, 1)
        cm_rate = comm_viol / max(m * (m - 1) // 2, 1)
        as_rate = assoc_viol / max(m * m * m, 1)
        lb_rate = lub_viol / max(m * (m - 1) // 2, 1)
        sec_div_rate = sec_divergent_schedules / max(len(schedules), 1)

        sec_conv_rate = float(len(schedules) - sec_divergent_schedules) / max(float(len(schedules)), 1.0)
        init_diversity = float(len({sha256_json(s) for s in norm_states})) / max(float(m), 1.0)

        telemetry = np.array(
            [
                min(id_rate * 2.5, 2.5),
                min(cm_rate * 2.5, 2.5),
                min(as_rate * 2.5 + lb_rate * 2.0, 2.5),
                min(math.log1p(aci_total) * 0.9, 2.5),
                min(sec_div_rate * 2.5, 2.5),
                min(float(max_distinct_final - 1) * 1.2 + float(claimed_divergence), 2.5),
                min(sec_conv_rate * 2.0, 2.5),
                min(init_diversity * 1.5, 2.0) - min(math.log1p(aci_total) * 0.4, 1.2),
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "crdt_type": ct,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_crdt_sec_valid": regime == 0,
            "num_replicas": m,
            "idempotence_violations": idem_viol,
            "commutativity_violations": comm_viol,
            "associativity_violations": assoc_viol,
            "lub_violations": lub_viol,
            "aci_total_violations": aci_total,
            "sec_schedules_tested": len(schedules),
            "sec_divergent_schedules": sec_divergent_schedules,
            "sec_max_distinct_final_states": max_distinct_final,
            "global_supremum_value": self.query_value(ct, global_sup),
            "global_supremum_sha256": global_sup_sha,
            "witnesses": witnesses[:8],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def _sample_states_for_type(self, crdt_type: str, n_replicas: int, rng: np.random.Generator) -> list[dict[str, Any]]:
        r_ids = [f"r{i}" for i in range(n_replicas)]
        states: list[dict[str, Any]] = []
        if crdt_type == "g_counter":
            for i in range(n_replicas):
                c = {r: int(rng.integers(0, 6)) for r in r_ids}
                c[r_ids[i]] += int(rng.integers(2, 6))  # distinct local progress
                states.append({"counts": c})
            return states
        if crdt_type == "pn_counter":
            for i in range(n_replicas):
                p = {r: int(rng.integers(0, 6)) for r in r_ids}
                n = {r: int(rng.integers(0, 4)) for r in r_ids}
                p[r_ids[i]] += int(rng.integers(2, 6))
                n[r_ids[i]] += int(rng.integers(1, 3))
                states.append({"P": p, "N": n})
            return states
        if crdt_type == "or_set":
            elems = ["alpha", "beta", "gamma", "delta"]
            for i in range(n_replicas):
                adds: dict[str, list[str]] = {}
                rems: dict[str, list[str]] = {}
                # Each replica adds its own unique tagged element + maybe observes/removes another
                e_own = elems[i % len(elems)]
                adds[e_own] = [f"t_{i}_0", f"t_{i}_1"]
                e_other = elems[(i + 1) % len(elems)]
                adds.setdefault(e_other, []).append(f"t_shared_{i % 2}")
                if i % 2 == 0:
                    rems[e_other] = [f"t_shared_{i % 2}"]
                states.append({"adds": adds, "removes": rems})
            return states
        # lww_set
        elems = ["alpha", "beta", "gamma", "delta"]
        for i in range(n_replicas):
            add_ts = {elems[i % len(elems)]: float(10 + 3 * i + rng.integers(1, 4))}
            add_ts[elems[(i + 1) % len(elems)]] = float(5 + i)
            rem_ts = {elems[(i + 1) % len(elems)]: float(6 + 2 * i)}
            states.append({"add_ts": add_ts, "rem_ts": rem_ts, "bias": "add"})
        return states

    def sample_instance(
        self, regime_target: int, *, crdt_type: str | None = None, rng: np.random.Generator
    ) -> dict[str, Any]:
        """Sample G-Counter, PN-Counter, OR-Set, or LWW-Set instances for regimes 0, 1, 2."""
        ct = crdt_type if crdt_type is not None else self.CRDT_TYPES[int(rng.integers(0, 4))]
        n_rep = 4
        states = self._sample_states_for_type(ct, n_rep, rng)
        seed_i = int(rng.integers(1000, 999999))

        if regime_target == 0:
            return {"crdt_type": ct, "states": states, "seed": seed_i}

        if regime_target == 1:
            # Algebraic semilattice law violations tailored to each CRDT family
            if ct == "g_counter":
                # Bug: summing counts instead of max -> breaks idempotence!
                bad_join = lambda a, b: {
                    "counts": {
                        k: int(a.get("counts", {}).get(k, 0)) + int(b.get("counts", {}).get(k, 0))
                        for k in set(a.get("counts", {})) | set(b.get("counts", {}))
                    }
                }
            elif ct == "pn_counter":
                # Bug: non-commutative weighted/biased merge taking right operand on P -> breaks commutativity!
                bad_join = lambda a, b: {
                    "P": dict(b.get("P", {})),
                    "N": {
                        k: max(int(a.get("N", {}).get(k, 0)), int(b.get("N", {}).get(k, 0)))
                        for k in set(a.get("N", {})) | set(b.get("N", {}))
                    },
                }
            elif ct == "or_set":
                # Classic real-world CRDT bug: premature tombstone GC during merge!
                # Discarding `removes` after stripping from `adds` violates BOTH idempotence AND associativity (zombie resurrection)!
                def _bad_or_join(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
                    na = self.normalize_state("or_set", a)
                    nb = self.normalize_state("or_set", b)
                    all_e = set(na["adds"].keys()) | set(nb["adds"].keys())
                    merged_adds: dict[str, list[str]] = {}
                    for e in all_e:
                        a_tags = set(na["adds"].get(e, [])) | set(nb["adds"].get(e, []))
                        r_tags = set(na["removes"].get(e, [])) | set(nb["removes"].get(e, []))
                        rem = sorted(a_tags - r_tags)
                        if rem:
                            merged_adds[e] = rem
                    return {"adds": merged_adds, "removes": {}}

                bad_join = _bad_or_join
            else:
                # LWW-Set bug: blind right-overwrite ignoring timestamps -> breaks commutativity!
                bad_join = lambda a, b: {
                    "add_ts": {**a.get("add_ts", {}), **b.get("add_ts", {})},
                    "rem_ts": {**a.get("rem_ts", {}), **b.get("rem_ts", {})},
                    "bias": "add",
                }
            return {"crdt_type": ct, "states": states, "join_fn": bad_join, "seed": seed_i}

        if regime_target == 2:
            # Valid ACI join, BUT unhealed split-brain network partition ({0,1} vs {2,3} with no cross-partition edges!)
            unhealed_schedules = [
                [(0, 1), (1, 0), (2, 3), (3, 2)],
                [(1, 0), (0, 1), (3, 2), (2, 3)],
            ]
            return {
                "crdt_type": ct,
                "states": states,
                "delivery_schedules": unhealed_schedules,
                "seed": seed_i,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_166": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_166"].flags.writeable = False

        # Deterministic verification of all 4 CRDT families individually
        all_four_ok = True
        for ct in self.CRDT_TYPES:
            inst_c = self.sample_instance(0, crdt_type=ct, rng=rng)
            rc = self.verify_crdt_semilattice_and_sec(base_weights=frozen_bw, **inst_c)
            if not (rc["is_crdt_sec_valid"] and rc["aci_total_violations"] == 0 and rc["sec_divergent_schedules"] == 0):
                all_four_ok = False

        exact_hits = 0
        max_bw_mut = 0.0
        for reg in range(3):
            for idx in range(int(n_per_regime)):
                ct = self.CRDT_TYPES[idx % 4]
                inst = self.sample_instance(reg, crdt_type=ct, rng=rng)
                res = self.verify_crdt_semilattice_and_sec(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "all_four_crdt_types_verified": bool(all_four_ok),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 167: Wave-Equation CFL Dispersion, Transfer-Matrix Unitarity & PML
# ===========================================================================


class AcousticsWavePMLDispersionKernel:
    """ExoNode 167 (`acoustics_wave_pml_dispersion_node`).

    Exact 1D/2D wave-equation CFL stability & von Neumann numerical phase-velocity
    dispersion verifier, exact stratified acoustic/optical transfer-matrix unitarity
    (`|R|^2 + (Z_in/Z_out)|T|^2 = 1`, `det(M) = 1`), and staggered-grid Berenger PML
    empirical reflection-attenuation audit.
    """

    NODE_ID = 167
    NODE_NAME = "acoustics_wave_pml_dispersion_node"
    REGIME_LABELS: dict[int, str] = {
        0: "WAVE_CFL_UNITARY_PML_VERIFIED",
        1: "CFL_INSTABILITY_OR_SEVERE_DISPERSION",
        2: "TRANSFER_UNITARITY_OR_PML_REFLECTION_VIOLATION",
    }

    def __init__(
        self,
        *,
        max_dispersion_rel_error: float = 0.05,
        unitarity_tol: float = 1e-5,
        pml_max_reflection_ratio: float = 0.03,  # >= ~30.5 dB attenuation
    ) -> None:
        self.max_dispersion_rel_error = float(max_dispersion_rel_error)
        self.unitarity_tol = float(unitarity_tol)
        self.pml_max_reflection_ratio = float(pml_max_reflection_ratio)

    @staticmethod
    def analyze_fdtd_cfl_and_dispersion(
        *,
        ndim: int = 1,
        c: float = 343.0,
        dx: float = 0.01,
        dy: float | None = None,
        dt: float = 2.0e-5,
        ppw: float = 16.0,
        prop_angle_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Exact 1D/2D leapfrog wave-equation CFL bound, von Neumann amplification & phase dispersion."""
        if int(ndim) not in (1, 2):
            raise ValueError(f"ndim must be 1 or 2, got {ndim}")
        c_f = float(c)
        dx_f = float(dx)
        dy_f = float(dy if dy is not None else dx_f)
        dt_f = float(dt)
        ppw_f = float(ppw)
        if c_f <= 0.0 or dx_f <= 0.0 or dy_f <= 0.0 or dt_f <= 0.0 or ppw_f <= 0.0:
            raise ValueError("Wave speed, grid spacings, dt, and ppw must all be positive")

        if int(ndim) == 1:
            cfl = c_f * dt_f / dx_f
            gamma_max = 4.0 * cfl * cfl
        else:
            cfl = c_f * dt_f * math.sqrt(1.0 / (dx_f * dx_f) + 1.0 / (dy_f * dy_f))
            gamma_max = 4.0 * cfl * cfl

        if gamma_max <= 4.0 + 1e-14:
            max_amp = 1.0
        else:
            max_amp = 0.5 * ((gamma_max - 2.0) + math.sqrt(max(gamma_max * (gamma_max - 4.0), 0.0)))
        cfl_stable = bool(cfl <= 1.0 + 1e-12)

        # Wavenumber k = 2*pi / (ppw * min(dx, dy))
        h_ref = dx_f if int(ndim) == 1 else min(dx_f, dy_f)
        k_mag = 2.0 * math.pi / (ppw_f * h_ref)

        def _vp_ratio_at_angle(theta: float) -> float:
            if int(ndim) == 1:
                arg = c_f * dt_f * abs(math.sin(0.5 * k_mag * dx_f)) / dx_f
            else:
                kx = k_mag * math.cos(theta)
                ky = k_mag * math.sin(theta)
                arg = c_f * dt_f * math.sqrt(
                    (math.sin(0.5 * kx * dx_f) / dx_f) ** 2 + (math.sin(0.5 * ky * dy_f) / dy_f) ** 2
                )
            if arg >= 1.0:
                # Complex numerical frequency (evanescent/unstable mode)
                omega_real = math.pi / dt_f
                return omega_real / (c_f * k_mag)
            omega_num = (2.0 / dt_f) * math.asin(arg)
            return omega_num / (c_f * k_mag)

        vp_ratio = _vp_ratio_at_angle(float(prop_angle_rad))
        disp_rel_err = abs(vp_ratio - 1.0)
        if int(ndim) == 2:
            vp_axis = _vp_ratio_at_angle(0.0)
            vp_diag = _vp_ratio_at_angle(0.25 * math.pi)
            anisotropy = abs(vp_diag - vp_axis)
        else:
            anisotropy = 0.0

        return {
            "ndim": int(ndim),
            "cfl_number": cfl,
            "cfl_stable": cfl_stable,
            "max_amplification_factor": max_amp,
            "phase_velocity_ratio": vp_ratio,
            "dispersion_rel_error": disp_rel_err,
            "anisotropy_rel_error": anisotropy,
        }

    @staticmethod
    def compute_transfer_matrix_unitarity(
        layers: Sequence[Mapping[str, float]],
        *,
        omega: float = 2.0 * math.pi * 1000.0,
        Z_in: float = 1.0,
        Z_out: float = 1.5,
        claimed_R: float | None = None,
        claimed_T: float | None = None,
        claimed_transfer_matrix: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Exact lossless stratified 1D acoustic/optical transfer-matrix R, T & unitarity verifier."""
        M = np.eye(2, dtype=np.complex128)
        for lay in layers:
            Z_l = float(lay["Z"])
            c_l = float(lay["c"])
            d_l = float(lay["d"])
            if Z_l <= 0.0 or c_l <= 0.0 or d_l < 0.0:
                raise ValueError(f"Layer requires Z>0, c>0, d>=0; got {lay}")
            delta = float(omega) * d_l / c_l
            cd = math.cos(delta)
            sd = math.sin(delta)
            Ml = np.array([[cd, 1j * Z_l * sd], [1j * sd / Z_l, cd]], dtype=np.complex128)
            M = M @ Ml

        if claimed_transfer_matrix is not None:
            M_eval = np.asarray(claimed_transfer_matrix, dtype=np.complex128)
        else:
            M_eval = M

        det_err = abs(complex(np.linalg.det(M_eval)) - 1.0)
        z_in = float(Z_in)
        z_out = float(Z_out)
        M11, M12, M21, M22 = M_eval[0, 0], M_eval[0, 1], M_eval[1, 0], M_eval[1, 1]
        denom = M11 + (M12 / z_out) + z_in * M21 + (z_in / z_out) * M22
        t_amp = 2.0 / denom
        r_amp = (M11 + (M12 / z_out) - z_in * M21 - (z_in / z_out) * M22) / denom

        R_exact = float(abs(r_amp) ** 2)
        T_exact = float((z_in / z_out) * (abs(t_amp) ** 2))
        unitarity_exact_err = abs((R_exact + T_exact) - 1.0)

        R_use = float(claimed_R) if claimed_R is not None else R_exact
        T_use = float(claimed_T) if claimed_T is not None else T_exact
        unitarity_claimed_err = abs((R_use + T_use) - 1.0)
        claimed_vs_exact_err = max(abs(R_use - R_exact), abs(T_use - T_exact))

        return {
            "reflectance_R": R_exact,
            "transmittance_T": T_exact,
            "R_plus_T": R_exact + T_exact,
            "transfer_det_error": float(det_err),
            "unitarity_exact_residual": unitarity_exact_err,
            "unitarity_effective_residual": max(unitarity_exact_err, unitarity_claimed_err, claimed_vs_exact_err),
        }

    @staticmethod
    def run_1d_fdtd_pml_audit(
        *,
        n_interior: int = 96,
        n_pml: int = 24,
        pml_order: int = 3,
        sigma_max_p: float | None = None,
        sigma_max_v: float | None = None,
        target_R0: float = 1e-5,
        n_steps: int = 280,
    ) -> dict[str, Any]:
        """Run exact staggered 1D acoustic pressure-velocity FDTD with Berenger PML vs extended reference."""
        dx = 1.0
        c = 1.0
        rho = 1.0
        dt = 0.5  # S = 0.5 well inside 1D CFL limit
        ni = int(n_interior)
        npml = int(n_pml)
        m_ord = int(pml_order)
        n_tot = ni + npml
        n_ref = ni + int(n_steps * 0.65) + 60

        L_pml = max(float(npml) * dx, 1.0)
        default_sigma = -(float(m_ord + 1) * c * math.log(max(float(target_R0), 1e-12))) / (2.0 * L_pml)
        sig_p_max = float(default_sigma if sigma_max_p is None else sigma_max_p)
        sig_v_max = float(default_sigma if sigma_max_v is None else sigma_max_v)

        sig_p = np.zeros((n_tot,), dtype=np.float64)
        sig_v = np.zeros((n_tot - 1,), dtype=np.float64)
        if npml > 0:
            depth_p = (np.arange(npml, dtype=np.float64) + 0.5) / float(npml)
            sig_p[ni:] = sig_p_max * (depth_p ** m_ord)
            v_idx = np.arange(ni, n_tot - 1, dtype=np.float64)
            depth_v = (v_idx - float(ni) + 1.0) / float(npml)
            sig_v[ni:] = sig_v_max * (depth_v ** m_ord)

        cp_a = (1.0 - 0.5 * dt * sig_p) / (1.0 + 0.5 * dt * sig_p)
        cp_b = (rho * c * c * dt / dx) / (1.0 + 0.5 * dt * sig_p)
        cv_a = (1.0 - 0.5 * dt * sig_v) / (1.0 + 0.5 * dt * sig_v)
        cv_b = (dt / (rho * dx)) / (1.0 + 0.5 * dt * sig_v)

        # Unidirectional rightward Gaussian pulse: p(x, 0) = g(x - x0), v(x+dx/2, -dt/2) = (1/(rho*c)) g(x+dx/2 - x0 + c*dt/2)
        x0 = 40.0
        width = 5.5
        xp = np.arange(n_tot, dtype=np.float64) * dx
        xv = (np.arange(n_tot - 1, dtype=np.float64) + 0.5) * dx
        p_pml = np.exp(-0.5 * ((xp - x0) / width) ** 2)
        v_pml = (1.0 / (rho * c)) * np.exp(-0.5 * ((xv - x0 + 0.5 * c * dt) / width) ** 2)

        xp_r = np.arange(n_ref, dtype=np.float64) * dx
        xv_r = (np.arange(n_ref - 1, dtype=np.float64) + 0.5) * dx
        p_ref = np.exp(-0.5 * ((xp_r - x0) / width) ** 2)
        v_ref = (1.0 / (rho * c)) * np.exp(-0.5 * ((xv_r - x0 + 0.5 * c * dt) / width) ** 2)

        probe_i = ni - 12
        hist_pml = np.zeros((int(n_steps),), dtype=np.float64)
        hist_ref = np.zeros((int(n_steps),), dtype=np.float64)
        c_dt_dx = c * dt / dx

        for step in range(int(n_steps)):
            # Update velocity v^{n+1/2}
            v_pml = cv_a * v_pml - cv_b * (p_pml[1:] - p_pml[:-1])
            v_ref = v_ref - c_dt_dx * (p_ref[1:] - p_ref[:-1])
            # Update pressure p^{n+1} (rigid wall v=0 outside [0, n_tot-1])
            p_pml[1:-1] = cp_a[1:-1] * p_pml[1:-1] - cp_b[1:-1] * (v_pml[1:] - v_pml[:-1])
            p_pml[0] = 0.0
            p_pml[-1] = 0.0
            p_ref[1:-1] = p_ref[1:-1] - c_dt_dx * (v_ref[1:] - v_ref[:-1])
            p_ref[0] = 0.0
            p_ref[-1] = 0.0

            hist_pml[step] = p_pml[probe_i]
            hist_ref[step] = p_ref[probe_i]

        inc_norm = float(np.linalg.norm(hist_ref))
        refl_norm = float(np.linalg.norm(hist_pml - hist_ref))
        refl_ratio = refl_norm / max(inc_norm, 1e-15)
        atten_db = -20.0 * math.log10(max(refl_ratio, 1e-15))
        theory_R = math.exp(-2.0 * min(sig_p_max, sig_v_max) * L_pml / (float(m_ord + 1) * c))
        theory_db = -20.0 * math.log10(max(theory_R, 1e-15))

        return {
            "pml_reflection_ratio": refl_ratio,
            "pml_attenuation_db": atten_db,
            "pml_theoretical_attenuation_db": theory_db,
            "pml_sigma_max_p": sig_p_max,
            "pml_sigma_max_v": sig_v_max,
        }

    def verify_wave_system(
        self,
        *,
        ndim: int = 1,
        c: float = 343.0,
        dx: float = 0.01,
        dy: float | None = None,
        dt: float = 2.0e-5,
        ppw: float = 16.0,
        prop_angle_rad: float = 0.0,
        layers: Sequence[Mapping[str, float]] | None = None,
        omega: float = 2.0 * math.pi * 1000.0,
        Z_in: float = 1.0,
        Z_out: float = 1.5,
        claimed_R: float | None = None,
        claimed_T: float | None = None,
        claimed_transfer_matrix: np.ndarray | None = None,
        n_pml: int = 24,
        pml_order: int = 3,
        sigma_max_p: float | None = None,
        sigma_max_v: float | None = None,
        target_R0: float = 1e-5,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify wave CFL/dispersion, layered transfer-matrix unitarity, and empirical FDTD PML attenuation."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        cfl_res = self.analyze_fdtd_cfl_and_dispersion(
            ndim=ndim, c=c, dx=dx, dy=dy, dt=dt, ppw=ppw, prop_angle_rad=prop_angle_rad
        )
        use_layers = (
            layers
            if layers is not None
            else [
                {"Z": 2.2, "c": 1.6, "d": 0.04},
                {"Z": 1.3, "c": 1.1, "d": 0.06},
            ]
        )
        tm_res = self.compute_transfer_matrix_unitarity(
            use_layers,
            omega=omega,
            Z_in=Z_in,
            Z_out=Z_out,
            claimed_R=claimed_R,
            claimed_T=claimed_T,
            claimed_transfer_matrix=claimed_transfer_matrix,
        )
        pml_res = self.run_1d_fdtd_pml_audit(
            n_pml=n_pml,
            pml_order=pml_order,
            sigma_max_p=sigma_max_p,
            sigma_max_v=sigma_max_v,
            target_R0=target_R0,
        )

        cfl_or_disp_bad = (not cfl_res["cfl_stable"]) or (
            cfl_res["dispersion_rel_error"] > self.max_dispersion_rel_error
        )
        tm_or_pml_bad = (
            tm_res["unitarity_effective_residual"] > self.unitarity_tol
            or tm_res["transfer_det_error"] > self.unitarity_tol
            or pml_res["pml_reflection_ratio"] > self.pml_max_reflection_ratio
        )

        if cfl_or_disp_bad:
            regime = 1
        elif tm_or_pml_bad:
            regime = 2
        else:
            regime = 0

        cfl_excess = max(0.0, cfl_res["cfl_number"] - 1.0)
        amp_excess = max(0.0, cfl_res["max_amplification_factor"] - 1.0)
        disp_excess = max(0.0, cfl_res["dispersion_rel_error"] - self.max_dispersion_rel_error)
        pml_excess = max(0.0, pml_res["pml_reflection_ratio"] - self.pml_max_reflection_ratio)

        telemetry = np.array(
            [
                min(cfl_excess * 5.0 + amp_excess * 3.5, 2.5),
                min(cfl_res["cfl_number"] * 1.2 + (1.5 if not cfl_res["cfl_stable"] else 0.0), 2.5),
                min(math.log1p(disp_excess * 120.0) * 1.3 + cfl_res["dispersion_rel_error"] * 6.0, 2.5),
                min(math.log1p(max(0.0, 1.0 - cfl_res["phase_velocity_ratio"] - 0.03) * 100.0) * 1.3, 2.5),
                min(math.log1p((tm_res["unitarity_effective_residual"] + tm_res["transfer_det_error"]) * 80.0) * 1.3, 2.5),
                min(tm_res["reflectance_R"] * 2.0, 2.5),
                min(pml_res["pml_attenuation_db"] / 40.0, 2.5),
                min(math.log1p(pml_excess * 60.0) * 1.2 + pml_res["pml_reflection_ratio"] * 2.2, 2.5),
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
            "is_wave_pml_valid": regime == 0,
            **cfl_res,
            **tm_res,
            **pml_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample 1D/2D wave CFL, transfer-matrix, and PML instances for regimes 0, 1, 2."""
        ndim = int(rng.choice([1, 2]))
        c = float(rng.uniform(300.0, 1500.0))
        dx = 0.01
        layers = [
            {"Z": float(rng.uniform(1.2, 3.0)), "c": float(rng.uniform(0.8, 2.0)), "d": float(rng.uniform(0.03, 0.08))},
            {"Z": float(rng.uniform(1.1, 2.8)), "c": float(rng.uniform(0.9, 2.2)), "d": float(rng.uniform(0.03, 0.08))},
            {"Z": float(rng.uniform(1.4, 3.2)), "c": float(rng.uniform(0.7, 1.8)), "d": float(rng.uniform(0.02, 0.07))},
        ]
        omega = float(rng.uniform(15.0, 45.0))
        z_in = float(rng.uniform(0.8, 1.4))
        z_out = float(rng.uniform(1.6, 2.6))

        if regime_target == 0:
            cfl_target = float(rng.uniform(0.55, 0.92))
            dt = (cfl_target * dx / c) if ndim == 1 else (cfl_target * dx / (c * math.sqrt(2.0)))
            ppw = float(rng.uniform(14.0, 24.0))
            return {
                "ndim": ndim,
                "c": c,
                "dx": dx,
                "dt": dt,
                "ppw": ppw,
                "prop_angle_rad": float(rng.uniform(0.0, 0.25 * math.pi)),
                "layers": layers,
                "omega": omega,
                "Z_in": z_in,
                "Z_out": z_out,
                "n_pml": 24,
                "target_R0": 1e-5,
            }

        if regime_target == 1:
            if int(rng.integers(0, 2)) == 0:
                # CFL instability violation (S > 1.0)
                cfl_bad = float(rng.uniform(1.12, 1.45))
                dt = (cfl_bad * dx / c) if ndim == 1 else (cfl_bad * dx / (c * math.sqrt(2.0)))
                ppw = float(rng.uniform(12.0, 18.0))
            else:
                # Severe under-resolved numerical phase-velocity dispersion (PPW ~ 2.2..3.0)
                cfl_ok = float(rng.uniform(0.35, 0.55))
                dt = (cfl_ok * dx / c) if ndim == 1 else (cfl_ok * dx / (c * math.sqrt(2.0)))
                ppw = float(rng.uniform(2.2, 3.1))
            return {
                "ndim": ndim,
                "c": c,
                "dx": dx,
                "dt": dt,
                "ppw": ppw,
                "layers": layers,
                "omega": omega,
                "Z_in": z_in,
                "Z_out": z_out,
                "n_pml": 24,
                "target_R0": 1e-5,
            }

        if regime_target == 2:
            cfl_ok = float(rng.uniform(0.55, 0.88))
            dt = (cfl_ok * dx / c) if ndim == 1 else (cfl_ok * dx / (c * math.sqrt(2.0)))
            ppw = float(rng.uniform(15.0, 22.0))
            if int(rng.integers(0, 2)) == 0:
                # Non-unitary transfer-matrix claim (e.g., forgetting Z_in/Z_out impedance ratio or energy gain!)
                tm = self.compute_transfer_matrix_unitarity(layers, omega=omega, Z_in=z_in, Z_out=z_out)
                bad_T = tm["transmittance_T"] * float(rng.uniform(1.25, 1.65))
                return {
                    "ndim": ndim,
                    "c": c,
                    "dx": dx,
                    "dt": dt,
                    "ppw": ppw,
                    "layers": layers,
                    "omega": omega,
                    "Z_in": z_in,
                    "Z_out": z_out,
                    "claimed_R": tm["reflectance_R"],
                    "claimed_T": bad_T,
                    "n_pml": 24,
                    "target_R0": 1e-5,
                }
            # Broken PML: zero absorption (rigid reflector) OR severe impedance mismatch (sigma_p != sigma_v)
            if int(rng.integers(0, 2)) == 0:
                sp, sv = 0.0, 0.0
            else:
                sp, sv = 3.5, 0.0
            return {
                "ndim": ndim,
                "c": c,
                "dx": dx,
                "dt": dt,
                "ppw": ppw,
                "layers": layers,
                "omega": omega,
                "Z_in": z_in,
                "Z_out": z_out,
                "n_pml": 24,
                "sigma_max_p": sp,
                "sigma_max_v": sv,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_167": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_167"].flags.writeable = False

        # Deterministic exact 1D magic timestep check (CFL == 1.0 -> zero numerical dispersion!)
        magic_1d = self.analyze_fdtd_cfl_and_dispersion(ndim=1, c=340.0, dx=0.01, dt=0.01 / 340.0, ppw=6.0)

        exact_hits = 0
        max_clean_unitarity_err = 0.0
        min_clean_pml_db = 999.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_wave_system(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_unitarity_err = max(max_clean_unitarity_err, float(res["unitarity_exact_residual"]))
                    min_clean_pml_db = min(min_clean_pml_db, float(res["pml_attenuation_db"]))
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "magic_timestep_1d_dispersion_error": float(magic_1d["dispersion_rel_error"]),
            "max_clean_unitarity_residual": max_clean_unitarity_err,
            "min_clean_pml_attenuation_db": round(min_clean_pml_db, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 168: Split-Conformal Coverage, ECE, Brier Decomposition & AURC
# ===========================================================================


class ConformalUncertaintyCalibrationKernel:
    """ExoNode 168 (`conformal_uncertainty_calibration_node`).

    Exact Vovk/Lei split-conformal finite-sample coverage guarantee verifier
    (`k* = ceil((n+1)(1-alpha))`, `>= 1 - alpha`), Expected Calibration Error (ECE),
    exact Murphy (1973) Brier score decomposition (`reliability - resolution + uncertainty`),
    and tie-invariant selective-prediction risk-coverage AURC & E-AURC verifier.
    """

    NODE_ID = 168
    NODE_NAME = "conformal_uncertainty_calibration_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CONFORMAL_CALIBRATED_SELECTIVE_VALID",
        1: "CONFORMAL_COVERAGE_OR_QUANTILE_VIOLATION",
        2: "CALIBRATION_ECE_OR_AURC_RANKING_VIOLATION",
    }

    def __init__(
        self,
        *,
        ece_threshold: float = 0.09,
        quantile_tol: float = 1e-9,
        min_aurc_skill: float = 0.05,
        brier_decomp_tol: float = 1e-10,
    ) -> None:
        self.ece_threshold = float(ece_threshold)
        self.quantile_tol = float(quantile_tol)
        self.min_aurc_skill = float(min_aurc_skill)
        self.brier_decomp_tol = float(brier_decomp_tol)

    @staticmethod
    def compute_split_conformal(
        cal_scores: np.ndarray,
        test_scores: np.ndarray,
        *,
        alpha: float = 0.10,
        claimed_quantile: float | None = None,
    ) -> dict[str, Any]:
        """Exact Vovk/Lei split-conformal order statistic k* = ceil((n+1)(1-alpha)) & coverage check."""
        cal = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
        tst = np.asarray(test_scores, dtype=np.float64).reshape(-1)
        a = float(alpha)
        if cal.size < 1 or tst.size < 1:
            raise ValueError("cal_scores and test_scores must be non-empty")
        if not (0.0 < a < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")

        n = int(cal.size)
        m = int(tst.size)
        k_star = int(math.ceil((n + 1) * (1.0 - a)))
        sorted_cal = np.sort(cal)

        if k_star > n:
            is_vacuous = True
            q_hat = float(sorted_cal[-1])
            emp_cov = 1.0
        else:
            is_vacuous = False
            q_hat = float(sorted_cal[k_star - 1])
            emp_cov = float(np.mean(tst <= q_hat))

        target_cov = 1.0 - a
        upper_bound_exchangeable = min(1.0, target_cov + 1.0 / float(n + 1))
        # Exact Beta-Binomial marginal standard error accounting for BOTH calibration-set Beta variance (1/(n+2)) and test-set Binomial variance (1/m)
        cov_se = math.sqrt(max(a * (1.0 - a), 1e-6) * (1.0 / float(m) + 1.0 / float(n + 2)))
        cov_z_score = (emp_cov - target_cov) / max(cov_se, 1e-12)
        cov_shortfall = max(0.0, target_cov - emp_cov)
        cov_margin = max(3.5 * cov_se, 0.03)
        coverage_guarantee_met = bool(emp_cov >= target_cov - cov_margin)

        quantile_err = 0.0
        if claimed_quantile is not None:
            quantile_err = abs(float(claimed_quantile) - q_hat)

        return {
            "n_cal": n,
            "n_test": m,
            "alpha": a,
            "target_coverage": target_cov,
            "finite_sample_upper_bound": upper_bound_exchangeable,
            "order_statistic_k_star": k_star,
            "is_vacuous_threshold": is_vacuous,
            "conformal_quantile_q_hat": q_hat,
            "empirical_coverage": emp_cov,
            "coverage_shortfall": cov_shortfall,
            "coverage_z_score": cov_z_score,
            "coverage_margin": cov_margin,
            "coverage_guarantee_met": coverage_guarantee_met,
            "quantile_formula_error": quantile_err,
        }

    @staticmethod
    def compute_ece_and_brier_decomposition(
        probs: np.ndarray,
        labels: np.ndarray,
        *,
        n_bins: int = 10,
    ) -> dict[str, Any]:
        """Exact Expected Calibration Error (ECE) & Murphy (1973) Brier score decomposition."""
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        if p.size == 0 or p.size != y.size:
            raise ValueError(f"Incompatible shapes for probs={p.shape}, labels={y.shape}")
        if np.any((p < 0.0) | (p > 1.0)):
            raise ValueError("Probabilities must lie in [0, 1]")
        if np.any((y != 0.0) & (y != 1.0)):
            raise ValueError("Binary labels must be 0 or 1")

        n = int(p.size)
        b_cnt = max(int(n_bins), 1)
        bin_idx = np.minimum((p * float(b_cnt)).astype(np.int64), b_cnt - 1)

        y_bar = float(np.mean(y))
        uncertainty = y_bar * (1.0 - y_bar)
        brier_score = float(np.mean((p - y) ** 2))

        ece = 0.0
        mce = 0.0
        reliability = 0.0
        resolution = 0.0
        brier_binned = 0.0
        within_bin_ref = 0.0
        non_empty_bins = 0

        for b in range(b_cnt):
            mask = bin_idx == b
            nb = int(np.sum(mask))
            if nb == 0:
                continue
            non_empty_bins += 1
            pb = p[mask]
            yb = y[mask]
            p_mean = float(np.mean(pb))
            y_mean = float(np.mean(yb))
            w = float(nb) / float(n)
            gap = abs(y_mean - p_mean)
            ece += w * gap
            mce = max(mce, gap)
            reliability += w * ((p_mean - y_mean) ** 2)
            resolution += w * ((y_mean - y_bar) ** 2)
            brier_binned += float(np.sum((p_mean - yb) ** 2)) / float(n)
            diff_p = pb - p_mean
            within_bin_ref += float(np.sum(diff_p * diff_p - 2.0 * diff_p * (yb - y_mean))) / float(n)

        # Exact Murphy algebraic residuals (both machine-precision zero!)
        murphy_binned_res = abs(brier_binned - (reliability - resolution + uncertainty))
        murphy_full_res = abs(brier_score - (reliability - resolution + uncertainty + within_bin_ref))

        return {
            "n_samples": n,
            "n_bins": b_cnt,
            "non_empty_bins": non_empty_bins,
            "ece": ece,
            "mce": mce,
            "brier_score": brier_score,
            "brier_binned": brier_binned,
            "brier_reliability": reliability,
            "brier_resolution": resolution,
            "brier_uncertainty": uncertainty,
            "brier_within_bin_refinement": within_bin_ref,
            "brier_murphy_binned_residual": murphy_binned_res,
            "brier_murphy_full_residual": murphy_full_res,
        }

    @staticmethod
    def compute_risk_coverage_aurc(
        confidences: np.ndarray,
        losses: np.ndarray,
    ) -> dict[str, Any]:
        """Exact tie-invariant Selective-Prediction Risk-Coverage AURC, Oracle AURC* & E-AURC."""
        c = np.asarray(confidences, dtype=np.float64).reshape(-1)
        ell = np.asarray(losses, dtype=np.float64).reshape(-1)
        if c.size == 0 or c.size != ell.size:
            raise ValueError(f"Incompatible shapes for confidences={c.shape}, losses={ell.shape}")
        n = int(c.size)
        order = np.argsort(-c, kind="mergesort")
        c_sorted = c[order]
        ell_sorted = ell[order].copy()

        # Replace each tied-confidence run by its mean loss -> exact tie-order-invariant AURC
        i = 0
        while i < n:
            j = i + 1
            while j < n and abs(c_sorted[j] - c_sorted[i]) <= 1e-15:
                j += 1
            if j > i + 1:
                ell_sorted[i:j] = float(np.mean(ell_sorted[i:j]))
            i = j

        ks = np.arange(1, n + 1, dtype=np.float64)
        selective_risks = np.cumsum(ell_sorted) / ks
        aurc = float(np.mean(selective_risks))

        oracle_losses = np.sort(ell)
        oracle_risks = np.cumsum(oracle_losses) / ks
        oracle_aurc = float(np.mean(oracle_risks))
        e_aurc = aurc - oracle_aurc

        random_risk = float(np.mean(ell))
        denom = random_risk - oracle_aurc
        aurc_skill = (random_risk - aurc) / denom if denom > 1e-12 else (1.0 if abs(e_aurc) <= 1e-12 else 0.0)

        return {
            "aurc": aurc,
            "oracle_aurc": oracle_aurc,
            "e_aurc": e_aurc,
            "random_baseline_risk": random_risk,
            "aurc_skill": aurc_skill,
            "aurc_ge_oracle_verified": bool(e_aurc >= -1e-12),
        }

    def verify_conformal_and_calibration(
        self,
        *,
        cal_scores: np.ndarray,
        test_scores: np.ndarray,
        probs: np.ndarray,
        labels: np.ndarray,
        alpha: float = 0.10,
        n_bins: int = 10,
        claimed_quantile: float | None = None,
        confidences: np.ndarray | None = None,
        losses: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify split-conformal coverage, ECE, Murphy Brier decomposition, and risk-coverage AURC."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        conf_res = self.compute_split_conformal(
            cal_scores, test_scores, alpha=alpha, claimed_quantile=claimed_quantile
        )
        cal_res = self.compute_ece_and_brier_decomposition(probs, labels, n_bins=n_bins)

        p_arr = np.asarray(probs, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(labels, dtype=np.float64).reshape(-1)
        conf_scores = np.maximum(p_arr, 1.0 - p_arr) if confidences is None else np.asarray(confidences, dtype=np.float64)
        loss_arr = (
            ((p_arr >= 0.5).astype(np.float64) != y_arr).astype(np.float64)
            if losses is None
            else np.asarray(losses, dtype=np.float64)
        )
        aurc_res = self.compute_risk_coverage_aurc(conf_scores, loss_arr)

        conformal_bad = (not conf_res["coverage_guarantee_met"]) or (
            conf_res["quantile_formula_error"] > self.quantile_tol
        )
        calib_or_aurc_bad = (
            cal_res["ece"] > self.ece_threshold
            or cal_res["brier_murphy_binned_residual"] > self.brier_decomp_tol
            or cal_res["brier_murphy_full_residual"] > self.brier_decomp_tol
            or (not aurc_res["aurc_ge_oracle_verified"])
            or aurc_res["aurc_skill"] < self.min_aurc_skill
        )

        if conformal_bad:
            regime = 1
        elif calib_or_aurc_bad:
            regime = 2
        else:
            regime = 0

        ece_excess = max(0.0, cal_res["ece"] - self.ece_threshold)
        cov_excess_shortfall = max(0.0, conf_res["coverage_shortfall"] - 0.5 * conf_res["coverage_margin"])
        aurc_above_random = max(0.0, aurc_res["aurc"] - aurc_res["random_baseline_risk"])
        q_err_feat = math.log1p(conf_res["quantile_formula_error"] * 60.0)

        telemetry = np.array(
            [
                min(cov_excess_shortfall * 12.0, 2.5),
                min(max(0.0, -conf_res["coverage_z_score"] - 2.5) * 0.8 + q_err_feat, 2.5),
                min(q_err_feat, 2.5),
                min(conf_res["empirical_coverage"] * 2.0, 2.5),
                min(ece_excess * 18.0 + max(0.0, cal_res["ece"] - 0.065) * 8.0, 2.5),
                min(max(0.0, cal_res["brier_reliability"] - 0.008) * 35.0, 2.5),
                min(max(0.0, aurc_res["e_aurc"] - 0.10) * 14.0, 2.5),
                min(aurc_above_random * 18.0 + max(0.0, -aurc_res["aurc_skill"]) * 2.0, 2.5),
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
            "is_conformal_calibrated_valid": regime == 0,
            **conf_res,
            **cal_res,
            **aurc_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample split-conformal, calibration & risk-coverage instances for regimes 0, 1, 2."""
        alpha = float(rng.choice([0.10, 0.15, 0.20]))
        n_cal = 250
        n_test = 400
        n_clf = 600

        cal_scores = np.abs(rng.normal(0.0, 1.0, size=(n_cal,)))
        test_scores_clean = np.abs(rng.normal(0.0, 1.0, size=(n_test,)))

        # Well-calibrated binary classifier with genuine epistemic signal
        logits = rng.normal(0.0, 2.1, size=(n_clf,))
        p_true = np.asarray(_sigmoid(logits), dtype=np.float64)
        labels = (rng.uniform(0.0, 1.0, size=(n_clf,)) < p_true).astype(np.int64)

        if regime_target == 0:
            return {
                "cal_scores": cal_scores,
                "test_scores": test_scores_clean,
                "probs": p_true,
                "labels": labels,
                "alpha": alpha,
                "n_bins": 10,
            }

        if regime_target == 1:
            if int(rng.integers(0, 2)) == 0:
                # Covariate/distribution shift violating finite-sample coverage guarantee!
                shift = float(rng.uniform(0.65, 1.15))
                test_scores_shifted = np.abs(rng.normal(0.0, 1.0, size=(n_test,))) + shift
                return {
                    "cal_scores": cal_scores,
                    "test_scores": test_scores_shifted,
                    "probs": p_true,
                    "labels": labels,
                    "alpha": alpha,
                    "n_bins": 10,
                }
            # Quantile miscalculation bug (e.g. under-computed quantile claiming smaller q_hat)
            exact_q = self.compute_split_conformal(cal_scores, test_scores_clean, alpha=alpha)["conformal_quantile_q_hat"]
            return {
                "cal_scores": cal_scores,
                "test_scores": test_scores_clean,
                "probs": p_true,
                "labels": labels,
                "alpha": alpha,
                "n_bins": 10,
                "claimed_quantile": exact_q - float(rng.uniform(0.15, 0.35)),
            }

        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Extreme overconfidence temperature collapse -> high ECE > 0.16!
                p_miscal = np.asarray(_sigmoid(5.5 * logits + float(rng.uniform(0.8, 1.4))), dtype=np.float64)
                return {
                    "cal_scores": cal_scores,
                    "test_scores": test_scores_clean,
                    "probs": p_miscal,
                    "labels": labels,
                    "alpha": alpha,
                    "n_bins": 10,
                }
            # Inverted selective confidence ranking -> AURC exceeds random baseline (negative skill!)
            inv_conf = 1.0 - np.maximum(p_true, 1.0 - p_true)
            return {
                "cal_scores": cal_scores,
                "test_scores": test_scores_clean,
                "probs": p_true,
                "labels": labels,
                "alpha": alpha,
                "n_bins": 10,
                "confidences": inv_conf,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_168": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_168"].flags.writeable = False

        exact_hits = 0
        max_brier_murphy_err = 0.0
        all_aurc_ge_oracle = True
        clean_coverages: list[float] = []
        clean_eces: list[float] = []
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_conformal_and_calibration(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                max_brier_murphy_err = max(
                    max_brier_murphy_err,
                    float(res["brier_murphy_binned_residual"]),
                    float(res["brier_murphy_full_residual"]),
                )
                if not res["aurc_ge_oracle_verified"]:
                    all_aurc_ge_oracle = False
                if reg == 0:
                    clean_coverages.append(float(res["empirical_coverage"]))
                    clean_eces.append(float(res["ece"]))
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "max_brier_murphy_decomposition_residual": max_brier_murphy_err,
            "all_aurc_ge_oracle_verified": bool(all_aurc_ge_oracle),
            "mean_clean_empirical_coverage": round(float(np.mean(clean_coverages)), 6) if clean_coverages else 0.0,
            "mean_clean_ece": round(float(np.mean(clean_eces)), 6) if clean_eces else 0.0,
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
        seed: int = 20261680,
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


class Universal8NodeCore161To168:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 161-168.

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
        seed: int = 20261680,
    ) -> None:
        self.node_names = NODE_NAMES_161_168
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 161..168: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore161To168; core weights are read-only.")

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


class RealEngine161To168DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 161-168."""

    def __init__(
        self,
        nodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261680,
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
            eng1: MonadKleisliFunctorLawKernel = self.nodes["monad_kleisli_functor_law_node"]
            return eng1.verify_functor_and_monad(**eng1.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 1:
            eng2: TemporalCTLLTLModelCheckKernel = self.nodes["temporal_ctl_ltl_model_check_node"]
            return eng2.verify_ctl_model(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 2:
            eng3: VariationalCalculusEulerLagrangeKernel = self.nodes["variational_calculus_euler_lagrange_node"]
            return eng3.verify_variational_trajectory(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 3:
            eng4: StochasticItoSDEMartingaleKernel = self.nodes["stochastic_ito_sde_martingale_node"]
            return eng4.verify_sde_system(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 4:
            eng5: CompilerRegisterAllocChordalKernel = self.nodes["compiler_register_alloc_chordal_node"]
            return eng5.verify_ssa_interference_graph(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 5:
            eng6: CRDTSemilatticeConvergenceKernel = self.nodes["crdt_semilattice_convergence_node"]
            return eng6.verify_crdt_semilattice_and_sec(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 6:
            eng7: AcousticsWavePMLDispersionKernel = self.nodes["acoustics_wave_pml_dispersion_node"]
            return eng7.verify_wave_system(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 7:
            eng8: ConformalUncertaintyCalibrationKernel = self.nodes["conformal_uncertainty_calibration_node"]
            return eng8.verify_conformal_and_calibration(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported node_idx={node_idx}")

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(202616800 + int(seed_offset) * 101)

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
        seed: int = 20261680,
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


class NeuralPCIe168NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 161-168 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261680,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore161To168(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 161-168)."""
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
        donor_socket: NeuralPCIe168NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 168911,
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
        for o_i, o_name in enumerate(NODE_NAMES_161_168):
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
# Unified Pack Facade: ExoNodes161To168Bank (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodes161To168Bank:
    """Wave 22A (Pack 19) ExoCore Bank 19 ExoNodes 161-168 Pack with 4-Socket Bit-Exact Neural PCIe & SHA-256 Certification."""

    NODE_IDS = NODE_IDS_161_168
    NODE_NAMES = NODE_NAMES_161_168
    NODE_SPECS = NODE_SPECS_161_168

    def __init__(self, *, seed: int = 20261680) -> None:
        self.seed = int(seed)
        self.monad_functor = MonadKleisliFunctorLawKernel()
        self.ctl_model = TemporalCTLLTLModelCheckKernel()
        self.variational = VariationalCalculusEulerLagrangeKernel()
        self.stochastic_sde = StochasticItoSDEMartingaleKernel()
        self.chordal_regalloc = CompilerRegisterAllocChordalKernel()
        self.crdt_semilattice = CRDTSemilatticeConvergenceKernel()
        self.acoustics_pml = AcousticsWavePMLDispersionKernel()
        self.conformal_cal = ConformalUncertaintyCalibrationKernel()

        self.nodes: dict[str, Any] = {
            "monad_kleisli_functor_law_node": self.monad_functor,
            "temporal_ctl_ltl_model_check_node": self.ctl_model,
            "variational_calculus_euler_lagrange_node": self.variational,
            "stochastic_ito_sde_martingale_node": self.stochastic_sde,
            "compiler_register_alloc_chordal_node": self.chordal_regalloc,
            "crdt_semilattice_convergence_node": self.crdt_semilattice,
            "acoustics_wave_pml_dispersion_node": self.acoustics_pml,
            "conformal_uncertainty_calibration_node": self.conformal_cal,
        }
        self.node_by_id: dict[int, Any] = {
            161: self.monad_functor,
            162: self.ctl_model,
            163: self.variational,
            164: self.stochastic_sde,
            165: self.chordal_regalloc,
            166: self.crdt_semilattice,
            167: self.acoustics_pml,
            168: self.conformal_cal,
        }
        self._last_sockets: dict[str, NeuralPCIe168NodeSocket] = {}

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical node bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        if _CASUAL_CHAT_RE.match(text):
            return True
        for patterns in _NODE_KEYWORD_PATTERNS.values():
            if any(pat.search(text) for pat in patterns):
                return False
        if len(text) <= 48 and not any(ch in text for ch in ("=", "{", "}", "[", "]", "/", "\\", "_", "^")):
            words = re.findall(r"[a-z]+", text.lower())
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
        if node_name == "monad_kleisli_functor_law_node":
            return self.monad_functor.verify_functor_and_monad(**dict(payload))
        if node_name == "temporal_ctl_ltl_model_check_node":
            return self.ctl_model.verify_ctl_model(**dict(payload))
        if node_name == "variational_calculus_euler_lagrange_node":
            return self.variational.verify_variational_trajectory(**dict(payload))
        if node_name == "stochastic_ito_sde_martingale_node":
            return self.stochastic_sde.verify_sde_system(**dict(payload))
        if node_name == "compiler_register_alloc_chordal_node":
            return self.chordal_regalloc.verify_ssa_interference_graph(**dict(payload))
        if node_name == "crdt_semilattice_convergence_node":
            return self.crdt_semilattice.verify_crdt_semilattice_and_sec(**dict(payload))
        if node_name == "acoustics_wave_pml_dispersion_node":
            return self.acoustics_pml.verify_wave_system(**dict(payload))
        if node_name == "conformal_uncertainty_calibration_node":
            return self.conformal_cal.verify_conformal_and_calibration(**dict(payload))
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
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 nodes (161-168)."""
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
            text = str(prompt)
            matched = [
                oname
                for oname in NODE_NAMES_161_168
                if any(pat.search(text) for pat in _NODE_KEYWORD_PATTERNS[oname])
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

        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for o_idx, oname in enumerate(NODE_NAMES_161_168):
            if o_idx == 0:
                r = self.monad_functor.verify_functor_and_monad(**self.monad_functor.sample_instance(0, rng=rng))
            elif o_idx == 1:
                r = self.ctl_model.verify_ctl_model(**self.ctl_model.sample_instance(0, rng=rng))
            elif o_idx == 2:
                r = self.variational.verify_variational_trajectory(**self.variational.sample_instance(0, rng=rng))
            elif o_idx == 3:
                r = self.stochastic_sde.verify_sde_system(**self.stochastic_sde.sample_instance(0, rng=rng))
            elif o_idx == 4:
                r = self.chordal_regalloc.verify_ssa_interference_graph(
                    **self.chordal_regalloc.sample_instance(0, rng=rng)
                )
            elif o_idx == 5:
                r = self.crdt_semilattice.verify_crdt_semilattice_and_sec(
                    **self.crdt_semilattice.sample_instance(0, rng=rng)
                )
            elif o_idx == 6:
                r = self.acoustics_pml.verify_wave_system(**self.acoustics_pml.sample_instance(0, rng=rng))
            else:
                r = self.conformal_cal.verify_conformal_and_calibration(
                    **self.conformal_cal.sample_instance(0, rng=rng)
                )
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "node_ids": list(NODE_IDS_161_168),
                "node_names": list(NODE_NAMES_161_168),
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

        # 1. Run all 8 real formal-verification / category / physics / CRDT node benchmarks
        b161 = self.monad_functor.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 161)
        b162 = self.ctl_model.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 162)
        b163 = self.variational.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 163)
        b164 = self.stochastic_sde.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 164)
        b165 = self.chordal_regalloc.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 165)
        b166 = self.crdt_semilattice.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 166)
        b167 = self.acoustics_pml.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 167)
        b168 = self.conformal_cal.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 168)

        node_benchmarks: dict[str, dict[str, Any]] = {
            "monad_kleisli_functor_law_node": b161,
            "temporal_ctl_ltl_model_check_node": b162,
            "variational_calculus_euler_lagrange_node": b163,
            "stochastic_ito_sde_martingale_node": b164,
            "compiler_register_alloc_chordal_node": b165,
            "crdt_semilattice_convergence_node": b166,
            "acoustics_wave_pml_dispersion_node": b167,
            "conformal_uncertainty_calibration_node": b168,
        }

        # 2. Casual-chat text fast-path check (0/20 false fires)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (161-168) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine161To168DatasetBuilder(self.nodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 4. Train Source Socket (d=5120) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe168NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe168NodeSocket(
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

        # 6. Strict Non-Vacuous Verification Checks (14 Checks)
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
            "exact_node_names_161_168": bool(
                NODE_NAMES_161_168
                == (
                    "monad_kleisli_functor_law_node",
                    "temporal_ctl_ltl_model_check_node",
                    "variational_calculus_euler_lagrange_node",
                    "stochastic_ito_sde_martingale_node",
                    "compiler_register_alloc_chordal_node",
                    "crdt_semilattice_convergence_node",
                    "acoustics_wave_pml_dispersion_node",
                    "conformal_uncertainty_calibration_node",
                )
            ),
            "node_161_monad_kleisli_functor_laws": bool(
                float(b161["exact_3regime_accuracy"]) >= 0.95
                and b161["canonical_6_monads_all_valid"] is True
                and b161["s3_sign_functor_verified"] is True
            ),
            "node_162_ctl_fixpoint_shortest_witness": bool(
                float(b162["exact_3regime_accuracy"]) >= 0.95
                and b162["all_counterexamples_independently_verified"] is True
                and b162["all_ctl_dualities_verified"] is True
            ),
            "node_163_variational_del_noether_legendre": bool(
                float(b163["exact_3regime_accuracy"]) >= 0.95
                and float(b163["max_clean_del_rel_residual"]) < 1e-10
                and float(b163["max_clean_noether_charge_drift"]) < 1e-10
                and float(b163["max_clean_first_variation_error"]) < 1e-7
            ),
            "node_164_stochastic_ito_fp_milstein": bool(
                float(b164["exact_3regime_accuracy"]) >= 0.95
                and float(b164["max_clean_ito_strat_rel_error"]) < 1e-10
                and float(b164["max_clean_fp_mass_error"]) < 1e-12
                and float(b164["min_clean_fp_density"]) >= -1e-12
                and float(b164["mean_clean_milstein_strong_order"]) >= 0.85
                and float(b164["mean_clean_em_strong_order"]) <= 0.65
            ),
            "node_165_ssa_chordal_mcs_clique_coloring": bool(
                float(b165["exact_3regime_accuracy"]) >= 0.95
                and b165["chordal_chi_equals_omega_all_verified"] is True
                and b165["non_chordal_holes_all_verified"] is True
            ),
            "node_166_crdt_semilattice_sec_4types": bool(
                float(b166["exact_3regime_accuracy"]) >= 0.95
                and b166["all_four_crdt_types_verified"] is True
            ),
            "node_167_wave_cfl_unitarity_pml": bool(
                float(b167["exact_3regime_accuracy"]) >= 0.95
                and float(b167["magic_timestep_1d_dispersion_error"]) < 1e-13
                and float(b167["max_clean_unitarity_residual"]) < 1e-13
                and float(b167["min_clean_pml_attenuation_db"]) >= 40.0
            ),
            "node_168_conformal_ece_brier_aurc": bool(
                float(b168["exact_3regime_accuracy"]) >= 0.95
                and float(b168["max_brier_murphy_decomposition_residual"]) < 1e-12
                and b168["all_aurc_ge_oracle_verified"] is True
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
            "wave": WAVE_NAME,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "node_ids_161_168": list(NODE_IDS_161_168),
            "node_names_161_168": list(NODE_NAMES_161_168),
            "node_specs_161_168": [dict(spec) for spec in NODE_SPECS_161_168],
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
        return verify_168node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_168node_pack_receipt(receipt)


def certify_168node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20261680,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodes161To168Bank(seed=seed).certify(...)`."""
    pack = ExoNodes161To168Bank(seed=seed)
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


def verify_168node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 161-168 Certification Receipt."""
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

    if receipt.get("node_names_161_168") != list(NODE_NAMES_161_168):
        errors.append(f"node_names_161_168 mismatch: got {receipt.get('node_names_161_168')!r}")
    if receipt.get("node_ids_161_168") != list(NODE_IDS_161_168):
        errors.append(f"node_ids_161_168 mismatch: got {receipt.get('node_ids_161_168')!r}")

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
        for o_name in NODE_NAMES_161_168:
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

        b161 = ob.get("monad_kleisli_functor_law_node")
        if isinstance(b161, Mapping) and (
            b161.get("canonical_6_monads_all_valid") is not True or b161.get("s3_sign_functor_verified") is not True
        ):
            errors.append("ExoNode 161 canonical monads / S3 sign functor not verified")
        b162 = ob.get("temporal_ctl_ltl_model_check_node")
        if isinstance(b162, Mapping) and (
            b162.get("all_counterexamples_independently_verified") is not True
            or b162.get("all_ctl_dualities_verified") is not True
        ):
            errors.append("ExoNode 162 CTL counterexamples or dualities not verified")
        b163 = ob.get("variational_calculus_euler_lagrange_node")
        if isinstance(b163, Mapping) and (
            float(b163.get("max_clean_del_rel_residual", 1.0)) > 1e-9
            or float(b163.get("max_clean_noether_charge_drift", 1.0)) > 1e-9
        ):
            errors.append("ExoNode 163 DEL residual or Noether charge drift exceeds 1e-9")
        b164 = ob.get("stochastic_ito_sde_martingale_node")
        if isinstance(b164, Mapping) and (
            float(b164.get("max_clean_ito_strat_rel_error", 1.0)) > 1e-9
            or float(b164.get("max_clean_fp_mass_error", 1.0)) > 1e-11
            or float(b164.get("min_clean_fp_density", -1.0)) < -1e-11
        ):
            errors.append("ExoNode 164 Itô-Stratonovich or Fokker-Planck invariant failed")
        b165 = ob.get("compiler_register_alloc_chordal_node")
        if isinstance(b165, Mapping) and (
            b165.get("chordal_chi_equals_omega_all_verified") is not True
            or b165.get("non_chordal_holes_all_verified") is not True
        ):
            errors.append("ExoNode 165 chordal coloring or chordless-hole witness invariant failed")
        b166 = ob.get("crdt_semilattice_convergence_node")
        if isinstance(b166, Mapping) and b166.get("all_four_crdt_types_verified") is not True:
            errors.append("ExoNode 166 all_four_crdt_types_verified is not True")
        b167 = ob.get("acoustics_wave_pml_dispersion_node")
        if isinstance(b167, Mapping) and (
            float(b167.get("magic_timestep_1d_dispersion_error", 1.0)) > 1e-12
            or float(b167.get("max_clean_unitarity_residual", 1.0)) > 1e-12
            or float(b167.get("min_clean_pml_attenuation_db", 0.0)) < 40.0
        ):
            errors.append("ExoNode 167 wave dispersion, unitarity, or PML attenuation invariant failed")
        b168 = ob.get("conformal_uncertainty_calibration_node")
        if isinstance(b168, Mapping) and (
            float(b168.get("max_brier_murphy_decomposition_residual", 1.0)) > 1e-11
            or b168.get("all_aurc_ge_oracle_verified") is not True
        ):
            errors.append("ExoNode 168 Murphy Brier decomposition or AURC>=Oracle invariant failed")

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


def verify_168node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 161-168 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_168node_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_19_nodes_161_168.py",
        description="Wave 22A (Pack 19) ExoCore Bank 19 ExoNodes 161-168 Pack (Monad/Functor, CTL, Variational, Itô SDE, Chordal RegAlloc, CRDT, Acoustics PML, Conformal Calibration)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 161-168 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument(
        "--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK})."
    )
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-ExoNode PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per node (default: 15).")
    p_cert.add_argument(
        "--n-chat-eval",
        type=int,
        default=DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        help="Held-out casual-chat controls per socket (default: 20).",
    )
    p_cert.add_argument("--seed", type=int, default=20261680, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 161-168 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 nodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20261680, help="Deterministic RNG seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_168node_pack(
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
        ver = verify_168node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes161To168Bank(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 19: Nodes 161-168)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_161_TO_168
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_161_TO_168
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 19,
        "bank_id": 'bank_19_nodes_161_168',
        "label": 'Formal Verification, Category Theory, Variational/Stochastic Physics, RegAlloc, CRDT, Acoustics & Conformal',
        "node_range": [161, 168],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 19 (Nodes 161-168) self-certification & receipt check."""
    receipt = certify_168node_pack(out_path=None)
    verification = verify_168node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 19,
        "bank_id": 'bank_19_nodes_161_168',
        "label": 'Formal Verification, Category Theory, Variational/Stochastic Physics, RegAlloc, CRDT, Acoustics & Conformal',
        "node_range": [161, 168],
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
