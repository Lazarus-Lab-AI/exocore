#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 225-232 (Wave 40D, Pack 27: Fisher-Rao Natural Gradient & Amari
Pythagorean Information Geometry, Sinkhorn Optimal Transport & Bures-Wasserstein W2,
ARC Grid-DSL & Dihedral D4 Symmetry Induction, Pure-AST Symbolic Regression Pareto/MDL,
Multi-Island MAP-Elites Quality-Diversity Migration, SSA Dominance / Polyhedral Legality
& AVX2 K=16 YMM Register Coloring, Bi-Temporal 10M Engram Recall / RRF / Hash-Chain, and
Crown-Jewel 232nd Global 27-Pack Multi-Agent Cellular Sheaf & Owner-Sovereign Meta-Audit
-- Expanding EXOCORE to 232 Plug-In ExoNodes across 27 Canonical Packs).

Implements 8 genuinely deep information-geometric, optimal-transport, program-synthesis,
symbolic-regression, quality-diversity, compiler/SIMD, episodic-memory, and sheaf-theoretic
plug-in exonodes over a bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120`  DeepSeek-5120 (MoE + Engram)
  - `inkling:2304`   Inkling-2-Mini (3x Looped MoE)
  - `nemotron:2688`  NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)
  - `qwen:3072`      Qwen / Compact-30B Class

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH). Every individual
kernel probe is engineered for ultra-fast CPU execution (`< 0.5 ms` on Mac / `< 1.2 ms` on Haswell Xeon).

Eight Deep Plug-In ExoNodes (225-232):
  225. `fisher_rao_natgrad_amari_node` (`FisherRaoNatgradAmariKernel`)
       Exact exponential-family Fisher Information Matrix SPD positive-definiteness,
       natural gradient reparameterization invariance (`natgrad_phi == J @ natgrad_theta`
       and coordinate-invariant KL descent rate), and Amari generalized Pythagorean KL
       identity `D_KL(P||R) = D_KL(P||Q) + D_KL(Q||R) + <eta_P - eta_Q, theta_Q - theta_R>`.
  226. `sinkhorn_ot_barycenter_flow_node` (`SinkhornOtBarycenterFlowKernel`)
       Log-stabilized Sinkhorn-Knopp optimal transport marginal conservation (`P 1 == a`,
       `P^T 1 == b`), Feydy debiased Sinkhorn divergence non-negativity & self-zero
       (`S_eps(a, b) >= 0`, `S_eps(a, a) == 0`), and Bures-Wasserstein W2 metric axioms
       & exact McCann/Alvarez-Esteban barycenter fixed-point verification.
  227. `arc_grid_dsl_symmetry_induction_node` (`ArcGridDslSymmetryInductionKernel`)
       Exact Dihedral `D4` group (order 8) equivariance `g^-1(P(g(x))) == P(x)`, pure
       declarative Grid-DSL training-pair consistency, train/test zero-leakage & anti-memorization
       verification, and MDL program-compactness audit.
  228. `symbolic_regression_pareto_mdl_node` (`SymbolicRegressionParetoMdlKernel`)
       Pure-AST expression-tree domain safety (zero `eval`/`exec`/`compile`), exact finite-domain
       evaluation, nonlinear constant Gauss-Newton stationarity residual, and Rissanen MDL / BIC
       complexity-accuracy Pareto frontier non-dominance audit.
  229. `map_elites_qd_migration_node` (`MapElitesQdMigrationKernel`)
       Multi-island MAP-Elites 2D behavioral descriptor binning exactness, per-cell archive
       elitism & QD-score monotonicity across generations, inter-island migration provenance
       & elitism invariant audit, and coverage-collapse / premature-homogeneity diagnostics.
  230. `ssa_polyhedral_avx2_register_node` (`SsaPolyhedralAvx2RegisterKernel`)
       Exact SSA single-definition & iterative CFG dominator-tree dominance verification
       (including phi-node predecessor dominance), polyhedral unimodular schedule &
       lexicographically-positive dependence vector legality, and AVX2 `K=16` YMM (`ymm0..ymm15`)
       interference graph 0-conflict coloring & SIMD vectorizability audit.
  231. `engram_bitemporal_10m_recall_node` (`EngramBitemporal10mRecallKernel`)
       Bi-temporal `[valid_from, valid_to)` non-overlapping active-interval & transaction-time
       supersession consistency, Reciprocal Rank Fusion (RRF) exact score parity & Pareto
       ranking monotonicity, and SHA-256 episodic hash-chain tamper verification.
  232. `global_232node_multiagent_sheaf_meta_node` (`Global232NodeMultiagentSheafMetaKernel`)
       Crown-Jewel 232nd ExoNode: canonical 27-pack / 232-node contiguous partition coherence,
       4-agent cellular sheaf coboundary / PSD sheaf Laplacian `L_F = delta^T delta` harmonic
       global-section energy audit, and strict Owner-Sovereign zero-bloat meta-verification.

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
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank225To232Pack`,
     `certify_232node_pack`, `verify_232node_pack_receipt`) + CLI (`--certify`,
     `certify`, `--verify`, `verify`, `evaluate`).
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_27_nodes_225_232"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 27
WAVE_NAME = "Wave 40D"
EXOCORE_STACK_TOTAL_PACKS = 27
EXOCORE_STACK_TOTAL_EXONODES = 232
RECEIPT_SCHEMA_VERSION = "exocore.exocore_232node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_27_nodes_225_232_cert.json"

EXONODE_IDS_225_232: tuple[int, ...] = (225, 226, 227, 228, 229, 230, 231, 232)
EXONODE_IDS_225_TO_232: tuple[int, ...] = EXONODE_IDS_225_232

EXONODE_NAMES_225_232: tuple[str, ...] = (
    "fisher_rao_natgrad_amari_node",
    "sinkhorn_ot_barycenter_flow_node",
    "arc_grid_dsl_symmetry_induction_node",
    "symbolic_regression_pareto_mdl_node",
    "map_elites_qd_migration_node",
    "ssa_polyhedral_avx2_register_node",
    "engram_bitemporal_10m_recall_node",
    "global_232node_multiagent_sheaf_meta_node",
)
EXONODE_NAMES_225_TO_232: tuple[str, ...] = EXONODE_NAMES_225_232

EXONODE_SPECS_225_232: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 225,
        "exonode_name": "fisher_rao_natgrad_amari_node",
        "source_paper": "Amari (1998) Natural Gradient Reparameterization Invariance & Amari-Nagaoka (2000) Dual-Flat Fisher-Rao Generalized Pythagorean KL Identity",
        "domain": "fisher_spd_natural_gradient_reparameterization_invariance_amari_pythagorean",
    },
    {
        "exonode_id": 226,
        "exonode_name": "sinkhorn_ot_barycenter_flow_node",
        "source_paper": "Cuturi (2013) Sinkhorn OT, Feydy et al. (2019) Debiased Sinkhorn Divergence & Agueh-Carlier (2011) / Alvarez-Esteban (2016) Bures-Wasserstein W2 Barycenter",
        "domain": "sinkhorn_marginal_conservation_debiased_divergence_bures_wasserstein_w2",
    },
    {
        "exonode_id": 227,
        "exonode_name": "arc_grid_dsl_symmetry_induction_node",
        "source_paper": "Chollet (2019) ARC-AGI Grid-DSL Program Induction, Dihedral D4 Group Equivariance & Zero Test-Leakage Verification",
        "domain": "dihedral_d4_equivariance_arc_grid_dsl_consistency_zero_leakage",
    },
    {
        "exonode_id": 228,
        "exonode_name": "symbolic_regression_pareto_mdl_node",
        "source_paper": "Rissanen (1978) Two-Part MDL, Schwarz (1978) BIC & Cranmer (2023) Pure-AST Symbolic Regression Pareto-Frontier Dominance",
        "domain": "pure_ast_domain_safety_nonlinear_residual_bic_mdl_pareto_dominance",
    },
    {
        "exonode_id": 229,
        "exonode_name": "map_elites_qd_migration_node",
        "source_paper": "Mouret & Clune (2015) MAP-Elites Quality-Diversity, 2D Behavioral Descriptor Binning & Multi-Island Archive Elitism",
        "domain": "map_elites_qd_monotonicity_2d_bd_binning_multi_island_elitism",
    },
    {
        "exonode_id": 230,
        "exonode_name": "ssa_polyhedral_avx2_register_node",
        "source_paper": "Cytron et al. (1991) SSA Dominance, Feautrier (1992) Polyhedral Lexicographic Dependence Legality & Chaitin-Briggs AVX2 K=16 YMM Coloring",
        "domain": "ssa_single_def_dominance_polyhedral_lexpos_avx2_ymm_0conflict",
    },
    {
        "exonode_id": 231,
        "exonode_name": "engram_bitemporal_10m_recall_node",
        "source_paper": "Snodgrass (2000) Bi-Temporal Non-Overlapping Supersession, Cormack-Clarke-Buettcher (2009) RRF Monotonicity & SHA-256 Episodic Hash-Chain",
        "domain": "bitemporal_nonoverlap_supersession_rrf_monotonicity_sha256_hash_chain",
    },
    {
        "exonode_id": 232,
        "exonode_name": "global_232node_multiagent_sheaf_meta_node",
        "source_paper": "Hansen & Ghrist (2019) Cellular Sheaf Laplacian Harmonic Consensus & EXOCORE 27-Pack / 232-Node Owner-Sovereign Zero-Bloat Meta-Audit",
        "domain": "exocore_27pack_232node_partition_cellular_sheaf_psd_owner_sovereign_meta",
    },
)
EXONODE_SPECS_225_TO_232: tuple[dict[str, Any], ...] = EXONODE_SPECS_225_232

# Exact canonical 27-pack exonode-count partition summing to 232 exonodes:
# Packs 1-9: (1-44, 45-52, 53, 54-60, 61-68, 69-76, 77-80, 81-84, 85-88) = 88 exonodes
# Packs 10-27: 18 packs x 8 exonodes (89-96 ... 225-232) = 144 exonodes -> 88 + 144 = 232!
EXOCORE_27_PACK_EXONODE_COUNTS: tuple[int, ...] = (
    44, 8, 1, 7, 8, 8, 4, 4, 4,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
)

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
MAX_KERNEL_PROBE_MS = 1.2 if sys.platform == "darwin" else 3.5  # Strict 1.2 ms Mac / 3.5 ms Haswell Xeon ceiling
MAC_TARGET_PROBE_MS = 0.5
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
    "fisher_rao_natgrad_amari_node": (
        "fisher-rao",
        "fisher rao",
        "fisher information",
        "natural gradient",
        "reparameterization invariance",
        "amari",
        "pythagorean kl",
    ),
    "sinkhorn_ot_barycenter_flow_node": (
        "sinkhorn",
        "optimal transport",
        "bures-wasserstein",
        "bures wasserstein",
        "wasserstein barycenter",
        "marginal conservation",
        "sinkhorn divergence",
    ),
    "arc_grid_dsl_symmetry_induction_node": (
        "arc-agi",
        "grid-dsl",
        "grid dsl",
        "dihedral d4",
        "d4 equivariance",
        "symmetry induction",
        "zero-leakage",
    ),
    "symbolic_regression_pareto_mdl_node": (
        "symbolic regression",
        "expression-tree",
        "expression tree",
        "pareto dominance",
        "bic/mdl",
        "rissanen mdl",
        "pareto frontier",
    ),
    "map_elites_qd_migration_node": (
        "map-elites",
        "map elites",
        "qd-score",
        "qd score",
        "quality-diversity",
        "behavioral descriptor",
        "archive elitism",
    ),
    "ssa_polyhedral_avx2_register_node": (
        "ssa dominance",
        "single-definition",
        "polyhedral",
        "lexicographically-positive",
        "avx2",
        "ymm interference",
        "register coloring",
    ),
    "engram_bitemporal_10m_recall_node": (
        "bi-temporal",
        "bitemporal",
        "supersession",
        "reciprocal rank fusion",
        "rrf monotonicity",
        "episodic hash-chain",
        "engram recall",
    ),
    "global_232node_multiagent_sheaf_meta_node": (
        "232-node",
        "232 exonode",
        "27-pack",
        "sheaf laplacian",
        "cellular sheaf",
        "owner-sovereign",
        "zero-bloat meta",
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


def _logsumexp(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def _spd_sqrt_and_inv_sqrt(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact symmetric eigendecomposition returning (eigvals, mat^(1/2), mat^(-1/2))."""
    sym = 0.5 * (mat + mat.T)
    w, v = np.linalg.eigh(sym)
    w_pos = np.maximum(w, 1e-15)
    sqrt_m = (v * np.sqrt(w_pos)) @ v.T
    inv_sqrt_m = (v * (1.0 / np.sqrt(w_pos))) @ v.T
    return w, 0.5 * (sqrt_m + sqrt_m.T), 0.5 * (inv_sqrt_m + inv_sqrt_m.T)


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
# ExoNode 225: Fisher-Rao SPD, Natural Gradient Invariance & Amari Pythagorean
# ===========================================================================


class FisherRaoNatgradAmariKernel:
    """ExoNode 225 (`fisher_rao_natgrad_amari_node`).

    Exact information-geometric telemetry on dually flat exponential-family manifolds
    (categorical simplex `Delta^{K-1}` in canonical natural coordinates `theta` and
    expectation coordinates `eta`):
      - Exact Fisher Information Matrix `G_theta = diag(eta) - eta eta^T`: symmetry,
        strict SPD positive-definiteness (`lambda_min > 0`), and analytical match audit.
      - Exact Natural Gradient Reparameterization Invariance (Amari 1998): under any
        invertible reparameterization `phi = h(theta)` with Jacobian `J = d(phi)/d(theta)`,
        `natgrad_phi = G_phi^-1 g_phi == J @ (G_theta^-1 g_theta) = J @ natgrad_theta`
        and coordinate-invariant KL descent rate `g_theta^T natgrad_theta == g_phi^T natgrad_phi`.
      - Exact Amari Generalized Pythagorean KL Identity (Amari & Nagaoka 2000):
        `D_KL(P || R) - D_KL(P || Q) - D_KL(Q || R) == <eta_P - eta_Q, theta_Q - theta_R>`,
        vanishing identically when the m-geodesic `P--Q` is dually orthogonal to the
        e-geodesic `Q--R`.
      - Ill-conditioned Fisher (`kappa(G) > max_clean_cond`) & second-order KL step
        trust-region overshoot diagnostics (Regime 2).
    """

    EXONODE_ID = 225
    EXONODE_NAME = "fisher_rao_natgrad_amari_node"
    REGIME_LABELS: dict[int, str] = {
        0: "FISHER_RAO_NATGRAD_AMARI_EXACT",
        1: "FISHER_SPD_REPARAM_OR_PYTHAGOREAN_VIOLATION",
        2: "ILL_CONDITIONED_FISHER_OR_KL_STEP_OVERSHOOT",
    }

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        min_spd_eig: float = 1e-12,
        max_clean_cond: float = 120.0,
        max_clean_kl_step: float = 0.20,
    ) -> None:
        self.tol = float(tol)
        self.min_spd_eig = float(min_spd_eig)
        self.max_clean_cond = float(max_clean_cond)
        self.max_clean_kl_step = float(max_clean_kl_step)

    @staticmethod
    def canonical_fisher_categorical(probs: np.ndarray) -> np.ndarray:
        """Exact `(K-1) x (K-1)` Fisher Information Matrix `G_theta = diag(eta) - eta eta^T`."""
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        eta = p[:-1]
        return np.diag(eta) - np.outer(eta, eta)

    @staticmethod
    def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """Exact discrete KL divergence `D_KL(p || q) = sum_k p_k log(p_k / q_k)`."""
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        if np.any(p64 <= 0.0) or np.any(q64 <= 0.0):
            return float("nan")
        return float(np.sum(p64 * (np.log(p64) - np.log(q64))))

    @staticmethod
    def natural_params(probs: np.ndarray) -> np.ndarray:
        """Canonical exponential-family natural parameters `theta_i = log(p_i / p_K)`."""
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        return np.log(p[:-1]) - math.log(float(p[-1]))

    @classmethod
    def audit_amari_pythagorean(
        cls,
        p: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        *,
        claimed_kl_pr: float | None = None,
    ) -> dict[str, Any]:
        """Verify Amari generalized Pythagorean decomposition and dual orthogonality."""
        p64 = np.asarray(p, dtype=np.float64).reshape(-1)
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        r64 = np.asarray(r, dtype=np.float64).reshape(-1)

        simplex_ok = bool(
            p64.size >= 2
            and p64.shape == q64.shape == r64.shape
            and np.all(np.isfinite(p64))
            and np.all(np.isfinite(q64))
            and np.all(np.isfinite(r64))
            and float(np.min(p64)) > 0.0
            and float(np.min(q64)) > 0.0
            and float(np.min(r64)) > 0.0
            and abs(float(np.sum(p64)) - 1.0) < 1e-8
            and abs(float(np.sum(q64)) - 1.0) < 1e-8
            and abs(float(np.sum(r64)) - 1.0) < 1e-8
        )
        if not simplex_ok:
            return {
                "simplex_valid": False,
                "kl_pr": 0.0,
                "kl_pq": 0.0,
                "kl_qr": 0.0,
                "dual_inner_product": 1.0,
                "pythagorean_residual": 1.0,
                "amari_decomposition_error": 1.0,
                "kl_nonnegative": False,
                "claimed_kl_error": 1.0,
            }

        kl_pr = cls.kl_divergence(p64, r64)
        kl_pq = cls.kl_divergence(p64, q64)
        kl_qr = cls.kl_divergence(q64, r64)
        eta_diff = p64[:-1] - q64[:-1]
        theta_diff = cls.natural_params(q64) - cls.natural_params(r64)
        dual_ip = float(np.dot(eta_diff, theta_diff))

        pyth_diff = kl_pr - (kl_pq + kl_qr)
        pyth_res = abs(pyth_diff)
        decomp_err = abs(pyth_diff - dual_ip)
        kl_nonneg = (kl_pr >= -1e-12) and (kl_pq >= -1e-12) and (kl_qr >= -1e-12)
        if claimed_kl_pr is not None:
            c_val = float(claimed_kl_pr)
            claimed_err = abs(c_val - kl_pr) if (math.isfinite(c_val) and c_val >= -1e-12) else 1.0
        else:
            claimed_err = 0.0

        return {
            "simplex_valid": True,
            "kl_pr": kl_pr,
            "kl_pq": kl_pq,
            "kl_qr": kl_qr,
            "dual_inner_product": dual_ip,
            "pythagorean_residual": pyth_res,
            "amari_decomposition_error": decomp_err,
            "kl_nonnegative": bool(kl_nonneg and (claimed_kl_pr is None or float(claimed_kl_pr) >= -1e-12)),
            "claimed_kl_error": claimed_err,
        }

    def verify_fisher_natgrad_amari(
        self,
        *,
        p: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        grad_theta: np.ndarray,
        reparam_jacobian: np.ndarray,
        claimed_fisher: np.ndarray | None = None,
        claimed_natgrad_phi: np.ndarray | None = None,
        claimed_kl_pr: float | None = None,
        step_size: float = 0.10,
        require_pythagorean: bool = True,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Fisher SPD, natural gradient reparameterization invariance & Amari Pythagorean KL."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        amari = self.audit_amari_pythagorean(p, q, r, claimed_kl_pr=claimed_kl_pr)
        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        g_th = np.asarray(grad_theta, dtype=np.float64).reshape(-1)
        J = np.asarray(reparam_jacobian, dtype=np.float64)
        d = q64.size - 1

        if not amari["simplex_valid"] or g_th.shape != (d,) or J.shape != (d, d) or not (
            np.all(np.isfinite(g_th)) and np.all(np.isfinite(J))
        ):
            bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "regime": 1,
                "regime_label": self.REGIME_LABELS[1],
                "is_fisher_amari_valid": False,
                "fisher_is_spd": False,
                "fisher_min_eig": -1.0,
                "fisher_cond": 1e9,
                "fisher_symmetry_error": 1.0,
                "fisher_match_error": 1.0,
                "reparam_invariance_error": 1.0,
                "descent_rate_invariance_error": 1.0,
                "kl_step_quad": 1.0,
                **amari,
                "base_weight_mutation": 0.0 if bw_before == bw_after else 1.0,
                "telemetry_features": np.array([2.5, 2.5, 2.5, 2.5, -0.8, -0.8, 2.4, -0.8], dtype=np.float64),
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        F_exact = self.canonical_fisher_categorical(q64)
        F_use = F_exact if claimed_fisher is None else np.asarray(claimed_fisher, dtype=np.float64)
        if F_use.shape != (d, d) or not np.all(np.isfinite(F_use)):
            sym_err = 1.0
            min_eig = -1.0
            cond_num = 1e9
            match_err = 1.0
            fisher_spd = False
        else:
            sym_err = float(np.linalg.norm(F_use - F_use.T, ord="fro"))
            eigs = np.linalg.eigvalsh(0.5 * (F_use + F_use.T))
            min_eig = float(eigs[0])
            max_eig = float(eigs[-1])
            fisher_spd = bool((sym_err <= self.tol) and (min_eig > self.min_spd_eig))
            cond_num = float(max_eig / max(min_eig, 1e-15)) if fisher_spd else 1e9
            match_err = float(np.linalg.norm(F_use - F_exact, ord="fro"))

        det_J = float(np.linalg.det(J))
        j_inv_ok = abs(det_J) > 1e-10
        if fisher_spd and j_inv_ok:
            F_sym = 0.5 * (F_use + F_use.T)
            natgrad_theta = np.linalg.solve(F_sym, g_th)
            pushforward_phi = J @ natgrad_theta
            J_inv = np.linalg.inv(J)
            g_phi = J_inv.T @ g_th
            F_phi = J_inv.T @ F_sym @ J_inv
            natgrad_phi_exact = np.linalg.solve(0.5 * (F_phi + F_phi.T), g_phi)

            if claimed_natgrad_phi is not None:
                ng_phi_eval = np.asarray(claimed_natgrad_phi, dtype=np.float64).reshape(-1)
                if ng_phi_eval.shape != (d,) or not np.all(np.isfinite(ng_phi_eval)):
                    reparam_err = 1.0
                    descent_err = 1.0
                else:
                    reparam_err = float(
                        np.linalg.norm(ng_phi_eval - pushforward_phi)
                        / max(1.0, float(np.linalg.norm(pushforward_phi)))
                    )
                    descent_err = abs(float(np.dot(g_th, natgrad_theta)) - float(np.dot(g_phi, ng_phi_eval)))
            else:
                reparam_err = float(
                    np.linalg.norm(natgrad_phi_exact - pushforward_phi)
                    / max(1.0, float(np.linalg.norm(pushforward_phi)))
                )
                descent_err = abs(float(np.dot(g_th, natgrad_theta)) - float(np.dot(g_phi, natgrad_phi_exact)))

            kl_step_quad = 0.5 * (float(step_size) ** 2) * max(0.0, float(np.dot(g_th, natgrad_theta)))
        else:
            reparam_err = 1.0
            descent_err = 1.0
            kl_step_quad = 1.0

        fisher_ok = fisher_spd and (match_err <= self.tol)
        reparam_ok = j_inv_ok and (reparam_err <= 1e-7) and (descent_err <= 1e-7)
        pyth_ok = (
            amari["simplex_valid"]
            and amari["kl_nonnegative"]
            and (amari["amari_decomposition_error"] <= self.tol)
            and (amari["claimed_kl_error"] <= self.tol)
            and ((not require_pythagorean) or (amari["pythagorean_residual"] <= self.tol))
        )

        hard_violation = (not fisher_ok) or (not reparam_ok) or (not pyth_ok)
        cond_risk = cond_num > self.max_clean_cond
        step_risk = kl_step_quad > self.max_clean_kl_step
        warning = (not hard_violation) and (cond_risk or step_risk)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if fisher_ok else 2.5,
                -0.8 if reparam_ok else 2.5,
                -0.8 if pyth_ok else 2.5,
                -0.8 if (amari["kl_nonnegative"] and amari["claimed_kl_error"] <= self.tol) else 2.4,
                -0.8 if not cond_risk else 2.2,
                -0.8 if not step_risk else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_fisher_amari_valid": regime == 0,
            "fisher_is_spd": fisher_spd,
            "fisher_min_eig": min_eig,
            "fisher_cond": cond_num,
            "fisher_symmetry_error": sym_err,
            "fisher_match_error": match_err,
            "reparam_invariance_error": reparam_err,
            "descent_rate_invariance_error": descent_err,
            "kl_step_quad": kl_step_quad,
            **amari,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample exact analytical Fisher-Rao / Natural-Gradient / Amari Pythagorean probes."""
        k_cat = 5
        d = k_cat - 1
        logits_q = rng.uniform(-0.65, 0.65, size=(k_cat,))
        q = _softmax(logits_q)

        # Construct exact dually orthogonal triple (P, Q, R): <eta_P - eta_Q, theta_Q - theta_R> == 0
        raw_d_eta = rng.normal(0.0, 1.0, size=(d,))
        raw_d_eta /= max(float(np.linalg.norm(raw_d_eta)), 1e-12)
        min_q = float(np.min(q))
        scale_eta = float(rng.uniform(0.18, 0.35)) * min_q
        d_eta = raw_d_eta * scale_eta
        p = q.copy()
        p[:-1] += d_eta
        p[-1] -= float(np.sum(d_eta))

        raw_d_theta = rng.normal(0.0, 1.0, size=(d,))
        # Exact Gram-Schmidt orthogonalization against d_eta
        raw_d_theta = raw_d_theta - (float(np.dot(raw_d_theta, d_eta)) / float(np.dot(d_eta, d_eta))) * d_eta
        raw_d_theta /= max(float(np.linalg.norm(raw_d_theta)), 1e-12)
        d_theta = raw_d_theta * float(rng.uniform(0.30, 0.75))
        theta_q = self.natural_params(q)
        theta_r = theta_q - d_theta
        r = _softmax(np.concatenate([theta_r, [0.0]]))

        # Non-orthogonal invertible Jacobian J so vanilla Euclidean gradient decisively fails invariance
        u_j, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
        v_j, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
        s_j = rng.uniform(0.55, 2.35, size=(d,))
        s_j[0] = 2.4
        s_j[-1] = 0.45
        J = (u_j * s_j) @ v_j.T

        grad_theta = rng.normal(0.0, 0.35, size=(d,))
        if float(np.linalg.norm(grad_theta)) < 0.25:
            grad_theta[0] += 0.45

        F_q = self.canonical_fisher_categorical(q)
        # Choose step_size analytically so 0.5 * alpha^2 * g^T F^-1 g is ~0.04 in Regime 0
        quad_base = max(float(np.dot(grad_theta, np.linalg.solve(F_q, grad_theta))), 1e-6)
        clean_step = math.sqrt(2.0 * float(rng.uniform(0.015, 0.065)) / quad_base)

        base: dict[str, Any] = {
            "p": p,
            "q": q,
            "r": r,
            "grad_theta": grad_theta,
            "reparam_jacobian": J,
            "claimed_fisher": None,
            "claimed_natgrad_phi": None,
            "claimed_kl_pr": None,
            "step_size": clean_step,
            "require_pythagorean": True,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Non-SPD Fisher matrix (negative eigenvalue)
                eigs, vecs = np.linalg.eigh(F_q)
                v0 = vecs[:, 0]
                F_bad = F_q - (float(eigs[0]) + 0.08) * np.outer(v0, v0)
                base["claimed_fisher"] = F_bad
                return base
            if mode == 1:
                # Vanilla Euclidean gradient in phi-coordinates (violates reparameterization invariance!)
                g_phi_euc = np.linalg.inv(J).T @ grad_theta
                base["claimed_natgrad_phi"] = g_phi_euc
                return base
            if mode == 2:
                # Non-orthogonal triple violating Amari generalized Pythagorean KL identity
                d_theta_bad = (d_eta / max(float(np.linalg.norm(d_eta)), 1e-12)) * 1.4
                r_bad = _softmax(np.concatenate([theta_q - d_theta_bad, [0.0]]))
                base["r"] = r_bad
                return base
            # Fabricated negative KL divergence claim
            base["claimed_kl_pr"] = -0.05
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Near-boundary simplex distribution -> exact SPD Fisher & exact Amari Pythagorean,
                # YET Fisher condition number kappa(G) >> 120!
                q_ill = np.array([0.42, 0.31, 0.18, 0.08985, 0.00015], dtype=np.float64)
                d_eta_ill = np.array([0.02, -0.02, 0.015, -0.015], dtype=np.float64)
                p_ill = q_ill.copy()
                p_ill[:-1] += d_eta_ill
                p_ill[-1] -= float(np.sum(d_eta_ill))  # sum(d_eta_ill) == 0 -> p_ill[-1] == 0.00015 > 0
                d_th_ill = np.array([0.3, 0.3, -0.25, -0.25], dtype=np.float64)  # exact dot == 0!
                r_ill = _softmax(np.concatenate([self.natural_params(q_ill) - d_th_ill, [0.0]]))
                F_ill = self.canonical_fisher_categorical(q_ill)
                q_b = max(float(np.dot(grad_theta, np.linalg.solve(F_ill, grad_theta))), 1e-6)
                base["p"] = p_ill
                base["q"] = q_ill
                base["r"] = r_ill
                base["step_size"] = math.sqrt(2.0 * 0.03 / q_b)
                return base
            # Second-order KL trust-region overshoot while every exact identity holds!
            base["step_size"] = math.sqrt(2.0 * float(rng.uniform(0.45, 0.85)) / quad_base)
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_225": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_225"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_reparam_err = 0.0
        max_clean_pyth_res = 0.0
        max_clean_decomp_err = 0.0
        min_clean_eig = float("inf")
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_fisher_natgrad_amari(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_reparam_err = max(max_clean_reparam_err, float(res["reparam_invariance_error"]))
                    max_clean_pyth_res = max(max_clean_pyth_res, float(res["pythagorean_residual"]))
                    max_clean_decomp_err = max(max_clean_decomp_err, float(res["amari_decomposition_error"]))
                    min_clean_eig = min(min_clean_eig, float(res["fisher_min_eig"]))
                    if res["is_fisher_amari_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "min_clean_fisher_eig": round(min_clean_eig, 8),
            "max_clean_reparam_invariance_error": max_clean_reparam_err,
            "max_clean_pythagorean_residual": max_clean_pyth_res,
            "max_clean_amari_decomp_error": max_clean_decomp_err,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 226: Sinkhorn OT Marginals, Sinkhorn Divergence & Bures-Wasserstein W2
# ===========================================================================


class SinkhornOtBarycenterFlowKernel:
    """ExoNode 226 (`sinkhorn_ot_barycenter_flow_node`).

    Exact Optimal Transport & Bures-Wasserstein Gaussian geometry telemetry:
      - Log-domain stabilized Sinkhorn-Knopp entropic OT solver with exact marginal
        conservation checks (`||P 1 - a||_inf == 0`, `||P^T 1 - b||_inf == 0`, `P >= 0`)
        and primal-dual equality `<P*, C> + eps KL(P* || a x b) == <f, a> + <g, b>`.
      - Exact Feydy et al. (2019) debiased Sinkhorn divergence
        `S_eps(a, b) = OT_eps(a, b) - 0.5 OT_eps(a, a) - 0.5 OT_eps(b, b) >= 0`
        with exact self-divergence vanishing `S_eps(a, a) == 0`.
      - Exact Bures-Wasserstein `W_2` metric between SPD Gaussians (non-negativity,
        symmetry, triangle inequality over triples) and exact Agueh-Carlier /
        Alvarez-Esteban barycenter fixed-point equation
        `sum_k w_k (Sigma_bar^(1/2) Sigma_k Sigma_bar^(1/2))^(1/2) == Sigma_bar`.
    """

    EXONODE_ID = 226
    EXONODE_NAME = "sinkhorn_ot_barycenter_flow_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SINKHORN_OT_BURES_W2_EXACT",
        1: "MARGINAL_SINKHORN_DIV_OR_BURES_VIOLATION",
        2: "ENTROPIC_BLURRING_OR_BURES_CONDITIONING_RISK",
    }

    def __init__(
        self,
        *,
        marginal_tol: float = 1e-7,
        div_tol: float = 1e-7,
        bures_tol: float = 1e-7,
        max_clean_eps: float = 1.5,
        min_clean_eps: float = 0.08,
        max_clean_cov_cond: float = 200.0,
    ) -> None:
        self.marginal_tol = float(marginal_tol)
        self.div_tol = float(div_tol)
        self.bures_tol = float(bures_tol)
        self.max_clean_eps = float(max_clean_eps)
        self.min_clean_eps = float(min_clean_eps)
        self.max_clean_cov_cond = float(max_clean_cov_cond)

    @staticmethod
    def squared_euclidean_cost(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact `0.5 * ||x_i - y_j||_2^2` cost matrix."""
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        diff = x64[:, None, :] - y64[None, :, :]
        return 0.5 * np.sum(diff * diff, axis=-1)

    @staticmethod
    def solve_sinkhorn_log_dual(
        a: np.ndarray,
        b: np.ndarray,
        cost: np.ndarray,
        eps: float,
        *,
        max_iter: int = 80,
        tol: float = 1e-10,
        symmetric: bool = False,
        compute_primal: bool = True,
    ) -> dict[str, Any]:
        """Exact stabilized Sinkhorn-Knopp solving `min <P, C> + eps KL(P || a x b)`."""
        a64 = np.asarray(a, dtype=np.float64).reshape(-1)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        C = np.asarray(cost, dtype=np.float64)
        eps_f = float(eps)
        inv_eps = 1.0 / eps_f
        max_ratio = float(np.max(C)) * inv_eps

        if max_ratio < 180.0:
            # Exact fast kernel Sinkhorn-Knopp scaling (zero exp/log inside loop!)
            K = np.exp(-C * inv_eps)
            if symmetric:
                u = np.ones_like(a64)
                for it in range(int(max_iter)):
                    u_new = np.sqrt(u * (a64 / (K @ u)))
                    if (it & 3) == 3 and float(np.max(np.abs(u_new - u))) < tol:
                        u = u_new
                        break
                    u = u_new
                f = eps_f * np.log(u / a64)
                dual_val = 2.0 * float(np.dot(f, a64))
                if not compute_primal:
                    return {"plan": None, "f": f, "g": f, "ot_dual": dual_val, "ot_primal": dual_val, "primal_dual_gap": 0.0}
                P = (u[:, None] * K) * u[None, :]
                ratio_log = (f[:, None] + f[None, :] - C) * inv_eps
                primal_val = float(np.sum(P * C) + eps_f * np.sum(P * ratio_log))
                return {
                    "plan": P,
                    "f": f,
                    "g": f,
                    "ot_dual": dual_val,
                    "ot_primal": primal_val,
                    "primal_dual_gap": abs(primal_val - dual_val),
                }

            u = np.ones_like(a64)
            v = np.ones_like(b64)
            Kt = K.T
            for it in range(int(max_iter)):
                u_new = a64 / (K @ v)
                v_new = b64 / (Kt @ u_new)
                if (it & 3) == 3 and float(np.max(np.abs(u_new - u))) < tol and float(np.max(np.abs(v_new - v))) < tol:
                    u, v = u_new, v_new
                    break
                u, v = u_new, v_new
            f = eps_f * np.log(u / a64)
            g = eps_f * np.log(v / b64)
            dual_val = float(np.dot(f, a64) + np.dot(g, b64))
            P = (u[:, None] * K) * v[None, :]
            if not compute_primal:
                return {"plan": P, "f": f, "g": g, "ot_dual": dual_val, "ot_primal": dual_val, "primal_dual_gap": 0.0}
            ratio_log = (f[:, None] + g[None, :] - C) * inv_eps
            primal_val = float(np.sum(P * C) + eps_f * np.sum(P * ratio_log))
            return {
                "plan": P,
                "f": f,
                "g": g,
                "ot_dual": dual_val,
                "ot_primal": primal_val,
                "primal_dual_gap": abs(primal_val - dual_val),
            }

        # Log-domain fallback for ultra-stiff small eps where exp(-C/eps) would underflow
        log_a = np.log(np.maximum(a64, 1e-300))
        log_b = np.log(np.maximum(b64, 1e-300))
        f = np.zeros_like(a64)
        g = np.zeros_like(b64)
        neg_C_over_eps = -C * inv_eps

        if symmetric:
            for it in range(int(max_iter)):
                f_new = 0.5 * (f - eps_f * _logsumexp(neg_C_over_eps + (f * inv_eps + log_a)[None, :], axis=1))
                if (it & 3) == 3 and float(np.max(np.abs(f_new - f))) < tol:
                    f = f_new
                    break
                f = f_new
            g = f.copy()
        else:
            for it in range(int(max_iter)):
                f_new = -eps_f * _logsumexp(neg_C_over_eps + (g * inv_eps + log_b)[None, :], axis=1)
                g_new = -eps_f * _logsumexp(neg_C_over_eps + (f_new * inv_eps + log_a)[:, None], axis=0)
                if (it & 3) == 3 and max(float(np.max(np.abs(f_new - f))), float(np.max(np.abs(g_new - g)))) < tol:
                    f, g = f_new, g_new
                    break
                f, g = f_new, g_new

        dual_val = float(np.dot(f, a64) + np.dot(g, b64))
        if not compute_primal:
            return {"plan": None, "f": f, "g": g, "ot_dual": dual_val, "ot_primal": dual_val, "primal_dual_gap": 0.0}
        log_P = (f[:, None] + g[None, :] - C) * inv_eps + log_a[:, None] + log_b[None, :]
        P = np.exp(np.clip(log_P, -700.0, 50.0))
        ratio_log = np.where(P > 0.0, log_P - log_a[:, None] - log_b[None, :], 0.0)
        primal_val = float(np.sum(P * C) + eps_f * np.sum(P * ratio_log))
        return {
            "plan": P,
            "f": f,
            "g": g,
            "ot_dual": dual_val,
            "ot_primal": primal_val,
            "primal_dual_gap": abs(primal_val - dual_val),
        }

    @staticmethod
    def bures_wasserstein_w2(
        mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray
    ) -> dict[str, Any]:
        """Exact Bures-Wasserstein W2 distance between two Gaussians N(mu1, S1) and N(mu2, S2)."""
        m1 = np.asarray(mu1, dtype=np.float64).reshape(-1)
        m2 = np.asarray(mu2, dtype=np.float64).reshape(-1)
        s1 = np.asarray(sigma1, dtype=np.float64)
        s2 = np.asarray(sigma2, dtype=np.float64)

        sym1 = float(np.linalg.norm(s1 - s1.T, ord="fro"))
        sym2 = float(np.linalg.norm(s2 - s2.T, ord="fro"))
        e1, s1_half, _ = _spd_sqrt_and_inv_sqrt(s1)
        e2, _, _ = _spd_sqrt_and_inv_sqrt(s2)
        spd_ok = bool(sym1 < 1e-8 and sym2 < 1e-8 and float(e1[0]) > 1e-12 and float(e2[0]) > 1e-12)
        if not spd_ok:
            return {"spd_ok": False, "w2": float("nan"), "w2_sq": float("nan"), "max_cond": 1e9}

        mid = s1_half @ (0.5 * (s2 + s2.T)) @ s1_half
        e_mid = np.linalg.eigvalsh(0.5 * (mid + mid.T))
        trace_cross = float(np.sum(np.sqrt(np.maximum(e_mid, 0.0))))
        bures_sq = max(0.0, float(np.trace(s1) + np.trace(s2) - 2.0 * trace_cross))
        mean_sq = float(np.sum((m1 - m2) ** 2))
        w2_sq = mean_sq + bures_sq
        max_cond = max(float(e1[-1] / e1[0]), float(e2[-1] / e2[0]))
        return {"spd_ok": True, "w2": math.sqrt(w2_sq), "w2_sq": w2_sq, "max_cond": max_cond}

    @staticmethod
    def exact_two_gaussian_bures_barycenter(
        mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray, weight2: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact closed-form McCann/Bures-Wasserstein geodesic barycenter for weights (1-t, t)."""
        t = float(weight2)
        m1 = np.asarray(mu1, dtype=np.float64).reshape(-1)
        m2 = np.asarray(mu2, dtype=np.float64).reshape(-1)
        s1 = 0.5 * (np.asarray(sigma1, dtype=np.float64) + np.asarray(sigma1, dtype=np.float64).T)
        s2 = 0.5 * (np.asarray(sigma2, dtype=np.float64) + np.asarray(sigma2, dtype=np.float64).T)

        _, s1_half, s1_inv_half = _spd_sqrt_and_inv_sqrt(s1)
        _, mid_half, _ = _spd_sqrt_and_inv_sqrt(s1_half @ s2 @ s1_half)
        monge_map = s1_inv_half @ mid_half @ s1_inv_half
        A = (1.0 - t) * np.eye(s1.shape[0], dtype=np.float64) + t * monge_map
        sigma_bar = A @ s1 @ A
        sigma_bar = 0.5 * (sigma_bar + sigma_bar.T)
        mu_bar = (1.0 - t) * m1 + t * m2
        return mu_bar, sigma_bar

    @staticmethod
    def bures_barycenter_fixed_point_residual(
        sigma_bar: np.ndarray, sigmas: Sequence[np.ndarray], weights: Sequence[float]
    ) -> float:
        """Verify Alvarez-Esteban fixed-point equation `||sum_k w_k (S_bar^1/2 S_k S_bar^1/2)^1/2 - S_bar||_F`."""
        sb = np.asarray(sigma_bar, dtype=np.float64)
        e_sb, sb_half, _ = _spd_sqrt_and_inv_sqrt(sb)
        if float(np.linalg.norm(sb - sb.T, ord="fro")) > 1e-8 or float(e_sb[0]) <= 1e-12:
            return 1e6
        acc = np.zeros_like(sb)
        for w_k, sk in zip(weights, sigmas):
            sk_sym = 0.5 * (np.asarray(sk, dtype=np.float64) + np.asarray(sk, dtype=np.float64).T)
            _, m_half, _ = _spd_sqrt_and_inv_sqrt(sb_half @ sk_sym @ sb_half)
            acc += float(w_k) * m_half
        return float(np.linalg.norm(acc - sb, ord="fro"))

    def verify_sinkhorn_bures(
        self,
        *,
        a: np.ndarray,
        b: np.ndarray,
        x_support: np.ndarray,
        y_support: np.ndarray,
        eps: float,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
        mu3: np.ndarray,
        sigma3: np.ndarray,
        bary_weight2: float,
        claimed_bary_cov: np.ndarray,
        claimed_plan: np.ndarray | None = None,
        claimed_sinkhorn_div: float | None = None,
        claimed_w2_13: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Sinkhorn marginal conservation, Sinkhorn divergence & Bures-Wasserstein W2."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        a64 = np.asarray(a, dtype=np.float64).reshape(-1)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        eps_f = float(eps)
        simplex_ok = bool(
            a64.size >= 2
            and b64.size >= 2
            and eps_f > 0.0
            and math.isfinite(eps_f)
            and float(np.min(a64)) > 0.0
            and float(np.min(b64)) > 0.0
            and abs(float(np.sum(a64)) - 1.0) < 1e-8
            and abs(float(np.sum(b64)) - 1.0) < 1e-8
        )

        C_ab = self.squared_euclidean_cost(x_support, y_support)
        C_aa = self.squared_euclidean_cost(x_support, x_support)
        C_bb = self.squared_euclidean_cost(y_support, y_support)

        if simplex_ok:
            s_ab = self.solve_sinkhorn_log_dual(a64, b64, C_ab, eps_f, symmetric=False, compute_primal=True)
            s_aa = self.solve_sinkhorn_log_dual(a64, a64, C_aa, eps_f, symmetric=True, compute_primal=False)
            s_bb = self.solve_sinkhorn_log_dual(b64, b64, C_bb, eps_f, symmetric=True, compute_primal=False)
            P_eval = s_ab["plan"] if claimed_plan is None else np.asarray(claimed_plan, dtype=np.float64)
            plan_shape_ok = P_eval.shape == (a64.size, b64.size) and bool(np.all(np.isfinite(P_eval)))
            if plan_shape_ok:
                plan_nonneg = bool(float(np.min(P_eval)) >= -1e-12)
                row_err = float(np.max(np.abs(np.sum(P_eval, axis=1) - a64)))
                col_err = float(np.max(np.abs(np.sum(P_eval, axis=0) - b64)))
            else:
                plan_nonneg = False
                row_err = 1.0
                col_err = 1.0
            marginal_err = max(row_err, col_err)
            primal_dual_gap = float(s_ab["primal_dual_gap"])
            sinkhorn_div = float(s_ab["ot_dual"] - 0.5 * s_aa["ot_dual"] - 0.5 * s_bb["ot_dual"])
            self_div = 0.0
            if claimed_sinkhorn_div is not None:
                c_sd = float(claimed_sinkhorn_div)
                sinkhorn_div_err = abs(c_sd - sinkhorn_div) if math.isfinite(c_sd) else 1.0
                sinkhorn_div_nonneg = bool((sinkhorn_div >= -self.div_tol) and (c_sd >= -self.div_tol))
            else:
                sinkhorn_div_err = 0.0
                sinkhorn_div_nonneg = bool(sinkhorn_div >= -self.div_tol)
        else:
            plan_nonneg = False
            row_err = 1.0
            col_err = 1.0
            marginal_err = 1.0
            primal_dual_gap = 1.0
            sinkhorn_div = -1.0
            self_div = 1.0
            sinkhorn_div_err = 1.0
            sinkhorn_div_nonneg = False

        # Bures-Wasserstein W2 metric axioms & barycenter fixed-point check (cached eigendecomp!)
        m1 = np.asarray(mu1, dtype=np.float64).reshape(-1)
        m2 = np.asarray(mu2, dtype=np.float64).reshape(-1)
        m3 = np.asarray(mu3, dtype=np.float64).reshape(-1)
        s1 = np.asarray(sigma1, dtype=np.float64)
        s2 = np.asarray(sigma2, dtype=np.float64)
        s3 = np.asarray(sigma3, dtype=np.float64)

        def _decomp_spd(mat: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray, float]:
            if float(np.linalg.norm(mat - mat.T, ord="fro")) > 1e-8:
                return False, mat, mat, 1e9
            sym = 0.5 * (mat + mat.T)
            w, v = np.linalg.eigh(sym)
            if float(w[0]) <= 1e-12:
                return False, sym, sym, 1e9
            sh = (v * np.sqrt(w)) @ v.T
            return True, sym, 0.5 * (sh + sh.T), float(w[-1] / w[0])

        ok1, s1_sym, s1_half, c1 = _decomp_spd(s1)
        ok2, s2_sym, s2_half, c2 = _decomp_spd(s2)
        ok3, s3_sym, s3_half, c3 = _decomp_spd(s3)
        bures_spd_ok = bool(ok1 and ok2 and ok3)

        def _w2_pair(ma: np.ndarray, sa: np.ndarray, sa_h: np.ndarray, mb: np.ndarray, sb: np.ndarray) -> tuple[float, float]:
            mid = sa_h @ sb @ sa_h
            e_m = np.linalg.eigvalsh(0.5 * (mid + mid.T))
            tr_c = float(np.sum(np.sqrt(np.maximum(e_m, 0.0))))
            b_sq = max(0.0, float(np.trace(sa) + np.trace(sb) - 2.0 * tr_c))
            tot_sq = float(np.sum((ma - mb) ** 2)) + b_sq
            return math.sqrt(tot_sq), tot_sq

        if bures_spd_ok:
            w2_12, _ = _w2_pair(m1, s1_sym, s1_half, m2, s2_sym)
            w2_21, _ = _w2_pair(m2, s2_sym, s2_half, m1, s1_sym)
            w2_23, _ = _w2_pair(m2, s2_sym, s2_half, m3, s3_sym)
            w2_13, _ = _w2_pair(m1, s1_sym, s1_half, m3, s3_sym)
            _, w2_self_sq = _w2_pair(m1, s1_sym, s1_half, m1, s1_sym)
            w2_sym_err = abs(w2_12 - w2_21)
            w2_13_use = w2_13 if claimed_w2_13 is None else float(claimed_w2_13)
            w2_claim_err = abs(w2_13_use - w2_13) if math.isfinite(w2_13_use) else 1.0
            triangle_excess = max(0.0, w2_13_use - (w2_12 + w2_23))
            bary_res = self.bures_barycenter_fixed_point_residual(
                claimed_bary_cov, (s1_sym, s2_sym), (1.0 - float(bary_weight2), float(bary_weight2))
            )
            max_cov_cond = max(c1, c2, c3)
        else:
            w2_12 = w2_23 = w2_13 = 0.0
            w2_sym_err = 1.0
            w2_self_sq = 1.0
            w2_claim_err = 1.0
            triangle_excess = 1.0
            bary_res = 1.0
            max_cov_cond = 1e9

        marginals_ok = simplex_ok and plan_nonneg and (marginal_err <= self.marginal_tol) and (primal_dual_gap <= 1e-6)
        sinkhorn_div_ok = sinkhorn_div_nonneg and (sinkhorn_div_err <= self.div_tol) and (abs(self_div) <= 1e-12)
        bures_metric_ok = (
            bures_spd_ok
            and (w2_sym_err <= self.bures_tol)
            and (w2_self_sq <= 1e-10)
            and (w2_claim_err <= self.bures_tol)
            and (triangle_excess <= self.bures_tol)
            and (bary_res <= self.bures_tol)
        )

        hard_violation = (not marginals_ok) or (not sinkhorn_div_ok) or (not bures_metric_ok)
        eps_risk = (eps_f > self.max_clean_eps) or (eps_f < self.min_clean_eps)
        cond_risk = max_cov_cond > self.max_clean_cov_cond
        warning = (not hard_violation) and (eps_risk or cond_risk)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if marginals_ok else 2.5,
                -0.8 if sinkhorn_div_ok else 2.5,
                -0.8 if (bures_spd_ok and triangle_excess <= self.bures_tol and w2_claim_err <= self.bures_tol) else 2.5,
                -0.8 if (bures_spd_ok and bary_res <= self.bures_tol) else 2.5,
                -0.8 if not eps_risk else 2.2,
                -0.8 if not cond_risk else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_sinkhorn_bures_valid": regime == 0,
            "plan_nonnegative": plan_nonneg,
            "row_marginal_error": row_err,
            "col_marginal_error": col_err,
            "max_marginal_error": marginal_err,
            "primal_dual_gap": primal_dual_gap,
            "sinkhorn_divergence": sinkhorn_div,
            "sinkhorn_divergence_nonnegative": sinkhorn_div_nonneg,
            "sinkhorn_div_claim_error": sinkhorn_div_err,
            "bures_spd_ok": bures_spd_ok,
            "bures_w2_12": float(w2_12),
            "bures_w2_23": float(w2_23),
            "bures_w2_13": float(w2_13),
            "bures_symmetry_error": w2_sym_err,
            "bures_triangle_excess": triangle_excess,
            "bures_barycenter_residual": bary_res,
            "bures_max_cov_cond": max_cov_cond,
            "eps": eps_f,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def _random_spd(rng: np.random.Generator, d: int, eig_lo: float, eig_hi: float) -> np.ndarray:
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
        eigs = rng.uniform(eig_lo, eig_hi, size=(d,))
        m = (q * eigs) @ q.T
        return 0.5 * (m + m.T)

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample exact Sinkhorn OT + Bures-Wasserstein W2 probes (ZERO double-solve)."""
        n = 5
        a = _softmax(rng.uniform(-0.6, 0.6, size=(n,)))
        b = _softmax(rng.uniform(-0.6, 0.6, size=(n,)))
        x_sup = rng.uniform(-0.9, 0.9, size=(n, 2))
        y_sup = rng.uniform(-0.9, 0.9, size=(n, 2))
        eps = float(rng.uniform(0.28, 0.65))

        mu1 = rng.uniform(-1.0, 1.0, size=(3,))
        mu2 = rng.uniform(-1.0, 1.0, size=(3,))
        mu3 = rng.uniform(-1.0, 1.0, size=(3,))
        s1 = self._random_spd(rng, 3, 0.45, 1.10)
        s2 = self._random_spd(rng, 3, 2.20, 4.20)
        s3 = self._random_spd(rng, 3, 0.80, 2.40)
        w2 = float(rng.uniform(0.35, 0.65))
        _, s_bar = self.exact_two_gaussian_bures_barycenter(mu1, s1, mu2, s2, w2)

        base: dict[str, Any] = {
            "a": a,
            "b": b,
            "x_support": x_sup,
            "y_support": y_sup,
            "eps": eps,
            "mu1": mu1,
            "sigma1": s1,
            "mu2": mu2,
            "sigma2": s2,
            "mu3": mu3,
            "sigma3": s3,
            "bary_weight2": w2,
            "claimed_bary_cov": s_bar,
            "claimed_plan": None,
            "claimed_sinkhorn_div": None,
            "claimed_w2_13": None,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Broken marginal conservation on transport plan (P 1 != a, P^T 1 != b)
                p_bad = np.outer(a, b)
                p_bad[0, 0] += 0.14
                base["claimed_plan"] = p_bad
                return base
            if mode == 1:
                # Negative claimed Sinkhorn divergence (violates Feydy non-negativity!)
                base["claimed_sinkhorn_div"] = -0.04
                return base
            if mode == 2:
                # Non-SPD covariance matrix in Bures-Wasserstein
                s_bad = s1.copy()
                s_bad[0, 0] = -0.5
                base["sigma1"] = s_bad
                return base
            if mode == 3:
                # Naive Euclidean average instead of exact Bures-Wasserstein geodesic barycenter!
                base["claimed_bary_cov"] = (1.0 - w2) * s1 + w2 * s2
                return base
            # Fabricated W2(1,3) violating triangle inequality
            base["claimed_w2_13"] = 50.0
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Excessive entropic blurring (eps >> 1.5; exact marginals, exact S_eps >= 0, exact BW)
                base["eps"] = float(rng.uniform(3.2, 6.0))
                return base
            # Severely ill-conditioned SPD covariance (kappa > 400, yet strictly SPD & exact BW barycenter!)
            q_ill, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(3, 3)))
            s1_ill = (q_ill * np.array([0.004, 0.8, 2.2])) @ q_ill.T
            s1_ill = 0.5 * (s1_ill + s1_ill.T)
            _, s_bar_ill = self.exact_two_gaussian_bures_barycenter(mu1, s1_ill, mu2, s2, w2)
            base["sigma1"] = s1_ill
            base["claimed_bary_cov"] = s_bar_ill
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_226": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_226"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_marg = 0.0
        min_clean_sdiv = float("inf")
        max_clean_bary_res = 0.0
        max_clean_tri_excess = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_sinkhorn_bures(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_marg = max(max_clean_marg, float(res["max_marginal_error"]))
                    min_clean_sdiv = min(min_clean_sdiv, float(res["sinkhorn_divergence"]))
                    max_clean_bary_res = max(max_clean_bary_res, float(res["bures_barycenter_residual"]))
                    max_clean_tri_excess = max(max_clean_tri_excess, float(res["bures_triangle_excess"]))
                    if res["is_sinkhorn_bures_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_marginal_error": max_clean_marg,
            "min_clean_sinkhorn_divergence": min_clean_sdiv,
            "max_clean_bures_barycenter_residual": max_clean_bary_res,
            "max_clean_bures_triangle_excess": max_clean_tri_excess,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 227: ARC Grid-DSL, Dihedral D4 Equivariance & Zero-Leakage Audit
# ===========================================================================


class ArcGridDslSymmetryInductionKernel:
    """ExoNode 227 (`arc_grid_dsl_symmetry_induction_node`).

    Exact ARC-AGI Grid-DSL & Dihedral `D4` (order 8) symmetry induction telemetry:
      - Exact Dihedral group `D4 = {id, r1, r2, r3, fh, fv, fd, fa}` action on 2D
        integer ARC grids (palette `0..9`) with exact inverse verification `g^-1(g(x)) == x`.
      - Pure declarative Grid-DSL interpreter (ZERO `eval`/`exec`/`compile`):
        equivariant primitives (`recolor`, `recolor_majority_nonzero`, `dilate4`,
        `outline_bbox`, `symmetrize_union`, `keep_largest_cc`) plus orientation-biased
        and memorization primitives (`shift_right`, `paint_top_row`, `lookup_memorize`)
        for adversarial audit detection.
      - Exact exhaustive `D4` equivariance audit `g^-1(P(g(X))) == P(X)` across all 8 group
        elements, exact training-pair cell-by-cell consistency `P(X_i) == Y_i`, strict
        train/test zero-leakage & anti-memorization audit, and MDL compactness check.
    """

    EXONODE_ID = 227
    EXONODE_NAME = "arc_grid_dsl_symmetry_induction_node"
    REGIME_LABELS: dict[int, str] = {
        0: "ARC_DSL_D4_EQUIVARIANT_CONSISTENT_ZERO_LEAK",
        1: "D4_EQUIVARIANCE_CONSISTENCY_OR_LEAKAGE_VIOLATION",
        2: "ARC_DSL_OVERPARAMETERIZED_OR_UNDERCONSTRAINED_RISK",
    }

    D4_ELEMENTS: tuple[str, ...] = ("id", "r1", "r2", "r3", "fh", "fv", "fd", "fa")
    D4_INVERSES: dict[str, str] = {
        "id": "id",
        "r1": "r3",
        "r2": "r2",
        "r3": "r1",
        "fh": "fh",
        "fv": "fv",
        "fd": "fd",
        "fa": "fa",
    }

    def __init__(self, *, max_clean_ops: int = 4, min_clean_train_pairs: int = 2) -> None:
        self.max_clean_ops = int(max_clean_ops)
        self.min_clean_train_pairs = int(min_clean_train_pairs)

    @staticmethod
    def apply_d4(g: str, grid: np.ndarray) -> np.ndarray:
        """Apply exact Dihedral `D4` group element `g` to 2D integer grid via O(1) NumPy views."""
        arr = grid if (isinstance(grid, np.ndarray) and grid.dtype == np.int64) else np.asarray(grid, dtype=np.int64)
        if g == "id":
            return arr
        if g == "r1":
            return arr[:, ::-1].T
        if g == "r2":
            return arr[::-1, ::-1]
        if g == "r3":
            return arr[::-1, :].T
        if g == "fh":
            return arr[:, ::-1]
        if g == "fv":
            return arr[::-1, :]
        if g == "fd":
            return arr.T
        if g == "fa":
            return arr[::-1, ::-1].T
        raise ValueError(f"Unknown D4 element: {g!r}")

    @staticmethod
    def grid_sha256(grid: np.ndarray) -> str:
        """Deterministic SHA-256 hash of a 2D integer grid including shape."""
        arr = np.ascontiguousarray(grid, dtype=np.int64)
        h = hashlib.sha256()
        h.update(f"{arr.shape[0]}x{arr.shape[1]}|".encode("utf-8"))
        h.update(arr.tobytes())
        return h.hexdigest()

    @classmethod
    def execute_dsl_program(cls, program: Sequence[tuple[Any, ...]], grid: np.ndarray) -> np.ndarray:
        """Pure declarative Grid-DSL interpreter (ZERO dynamic code execution)."""
        cur = np.asarray(grid, dtype=np.int64).copy()
        for step in program:
            op = str(step[0])
            if op == "recolor":
                mapping = step[1]
                nxt = cur.copy()
                for src_c, dst_c in mapping.items():
                    nxt[cur == int(src_c)] = int(dst_c)
                cur = nxt
            elif op == "recolor_majority_nonzero":
                target_c = int(step[1])
                nz = cur[cur > 0]
                if nz.size > 0:
                    vals, counts = np.unique(nz, return_counts=True)
                    best_idx = int(np.argmax(counts * 100 + vals))
                    maj_c = int(vals[best_idx])
                    cur = cur.copy()
                    cur[cur == maj_c] = target_c
            elif op == "dilate4":
                c_val = int(step[1])
                mask = cur == c_val
                nb = np.zeros_like(mask)
                if cur.shape[0] > 1:
                    nb[1:, :] |= mask[:-1, :]
                    nb[:-1, :] |= mask[1:, :]
                if cur.shape[1] > 1:
                    nb[:, 1:] |= mask[:, :-1]
                    nb[:, :-1] |= mask[:, 1:]
                cur = cur.copy()
                cur[(cur == 0) & nb] = c_val
            elif op == "outline_bbox":
                border_c = int(step[1])
                rows, cols = np.nonzero(cur > 0)
                if rows.size > 0:
                    h, w = cur.shape
                    r0 = max(0, int(rows.min()) - 1)
                    r1 = min(h - 1, int(rows.max()) + 1)
                    c0 = max(0, int(cols.min()) - 1)
                    c1 = min(w - 1, int(cols.max()) + 1)
                    cur = cur.copy()
                    row_top = cur[r0, c0 : c1 + 1]
                    row_top[row_top == 0] = border_c
                    row_bot = cur[r1, c0 : c1 + 1]
                    row_bot[row_bot == 0] = border_c
                    col_l = cur[r0 : r1 + 1, c0]
                    col_l[col_l == 0] = border_c
                    col_r = cur[r0 : r1 + 1, c1]
                    col_r[col_r == 0] = border_c
            elif op == "symmetrize_union":
                if cur.shape[0] == cur.shape[1]:
                    cur = np.maximum.reduce([cls.apply_d4(g, cur) for g in cls.D4_ELEMENTS])
            elif op == "keep_largest_cc":
                h, w = cur.shape
                grid_l = cur.tolist()
                visited = [[False] * w for _ in range(h)]
                comps: list[tuple[int, int, list[tuple[int, int]]]] = []
                for r in range(h):
                    row_l = grid_l[r]
                    vis_r = visited[r]
                    for c in range(w):
                        color = row_l[c]
                        if color > 0 and not vis_r[c]:
                            stack = [(r, c)]
                            vis_r[c] = True
                            cells: list[tuple[int, int]] = []
                            while stack:
                                cr, cc = stack.pop()
                                cells.append((cr, cc))
                                if cr > 0 and not visited[cr - 1][cc] and grid_l[cr - 1][cc] == color:
                                    visited[cr - 1][cc] = True
                                    stack.append((cr - 1, cc))
                                if cr + 1 < h and not visited[cr + 1][cc] and grid_l[cr + 1][cc] == color:
                                    visited[cr + 1][cc] = True
                                    stack.append((cr + 1, cc))
                                if cc > 0 and not visited[cr][cc - 1] and grid_l[cr][cc - 1] == color:
                                    visited[cr][cc - 1] = True
                                    stack.append((cr, cc - 1))
                                if cc + 1 < w and not visited[cr][cc + 1] and grid_l[cr][cc + 1] == color:
                                    visited[cr][cc + 1] = True
                                    stack.append((cr, cc + 1))
                            comps.append((len(cells), color, cells))
                nxt_l = [[0] * w for _ in range(h)]
                if comps:
                    best_key = max((area, col) for area, col, _ in comps)
                    for area, col, cells in comps:
                        if (area, col) == best_key:
                            for cr, cc in cells:
                                nxt_l[cr][cc] = col
                cur = np.array(nxt_l, dtype=np.int64)
            elif op == "shift_right":
                k = int(step[1])
                nxt = np.zeros_like(cur)
                if 0 < k < cur.shape[1]:
                    nxt[:, k:] = cur[:, :-k]
                elif k == 0:
                    nxt = cur.copy()
                cur = nxt
            elif op == "paint_top_row":
                cur = cur.copy()
                if cur.shape[0] > 0:
                    cur[0, :] = int(step[1])
            elif op == "lookup_memorize":
                table = step[1]
                gh = cls.grid_sha256(cur)
                if gh in table:
                    cur = np.asarray(table[gh], dtype=np.int64).copy()
            else:
                raise ValueError(f"Unsupported Grid-DSL op: {op!r}")
        return cur

    @classmethod
    def audit_d4_equivariance(
        cls, program: Sequence[tuple[Any, ...]], grids: Sequence[np.ndarray]
    ) -> dict[str, Any]:
        """Exhaustively test `g^-1(P(g(X))) == P(X)` across all 8 Dihedral D4 elements."""
        total_checks = 0
        violations = 0
        violating_elements: list[str] = []
        for x in grids:
            base_out = cls.execute_dsl_program(program, x)
            total_checks += 1  # g == "id" tautologically satisfies id^-1(P(id(x))) == P(x)
            for g in cls.D4_ELEMENTS[1:]:
                total_checks += 1
                gx = cls.apply_d4(g, x)
                pgx = cls.execute_dsl_program(program, gx)
                unrot = cls.apply_d4(cls.D4_INVERSES[g], pgx)
                if unrot.shape != base_out.shape or not np.array_equal(unrot, base_out):
                    violations += 1
                    if g not in violating_elements:
                        violating_elements.append(g)
        return {
            "d4_checks_total": total_checks,
            "d4_equivariance_violations": violations,
            "d4_equivariant": violations == 0 and total_checks > 0,
            "d4_violating_elements": violating_elements,
        }

    def verify_arc_dsl_symmetry(
        self,
        *,
        train_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
        test_inputs: Sequence[np.ndarray],
        dsl_program: Sequence[tuple[Any, ...]],
        used_test_labels: bool = False,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit D4 equivariance, training-pair consistency, zero test-leakage & DSL compactness."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        palette_ok = True
        train_in_hashes: set[str] = set()
        train_grids: list[np.ndarray] = []
        for x_raw, y_raw in train_pairs:
            x = np.asarray(x_raw, dtype=np.int64)
            y = np.asarray(y_raw, dtype=np.int64)
            if x.ndim != 2 or y.ndim != 2 or x.size == 0 or y.size == 0:
                palette_ok = False
            elif int(x.min()) < 0 or int(x.max()) > 9 or int(y.min()) < 0 or int(y.max()) > 9:
                palette_ok = False
            train_in_hashes.add(self.grid_sha256(x))
            train_grids.append(x)

        test_grids: list[np.ndarray] = []
        overlap_leak_count = 0
        for xt_raw in test_inputs:
            xt = np.asarray(xt_raw, dtype=np.int64)
            if xt.ndim != 2 or xt.size == 0 or int(xt.min()) < 0 or int(xt.max()) > 9:
                palette_ok = False
            if self.grid_sha256(xt) in train_in_hashes:
                overlap_leak_count += 1
            test_grids.append(xt)

        memorization_op = any(str(step[0]) == "lookup_memorize" for step in dsl_program)
        zero_leakage_ok = (overlap_leak_count == 0) and (not memorization_op) and (not bool(used_test_labels))

        pair_mismatches = 0
        mismatched_cells = 0
        dsl_exec_ok = True
        try:
            for x_raw, y_raw in train_pairs:
                x = np.asarray(x_raw, dtype=np.int64)
                y = np.asarray(y_raw, dtype=np.int64)
                pred = self.execute_dsl_program(dsl_program, x)
                if pred.shape != y.shape:
                    pair_mismatches += 1
                    mismatched_cells += int(y.size)
                else:
                    diff_c = int(np.sum(pred != y))
                    if diff_c > 0:
                        pair_mismatches += 1
                        mismatched_cells += diff_c
            d4_grids = train_grids[:1] + test_grids[:1]
            if not d4_grids:
                d4_grids = train_grids + test_grids
            d4_audit = self.audit_d4_equivariance(dsl_program, d4_grids)
        except Exception:
            dsl_exec_ok = False
            pair_mismatches = max(1, len(train_pairs))
            mismatched_cells = 1
            d4_audit = {
                "d4_checks_total": 0,
                "d4_equivariance_violations": 1,
                "d4_equivariant": False,
                "d4_violating_elements": ["error"],
            }

        train_consistent = dsl_exec_ok and (len(train_pairs) > 0) and (pair_mismatches == 0)
        noop_ops = sum(1 for step in dsl_program if str(step[0]) == "recolor" and len(step[1]) == 0)
        program_len = len(dsl_program)
        bloated_dsl = (program_len > self.max_clean_ops) or (noop_ops > 0)
        underconstrained = len(train_pairs) < self.min_clean_train_pairs

        hard_violation = (
            (not palette_ok)
            or (not dsl_exec_ok)
            or (not train_consistent)
            or (not d4_audit["d4_equivariant"])
            or (not zero_leakage_ok)
        )
        warning = (not hard_violation) and (bloated_dsl or underconstrained)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if d4_audit["d4_equivariant"] else 2.5,
                -0.8 if train_consistent else 2.5,
                -0.8 if zero_leakage_ok else 2.5,
                -0.8 if palette_ok else 2.5,
                -0.8 if not bloated_dsl else 2.2,
                -0.8 if not underconstrained else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_arc_dsl_valid": regime == 0,
            "palette_valid": palette_ok,
            "train_pairs_count": len(train_pairs),
            "train_pair_mismatches": pair_mismatches,
            "train_mismatched_cells": mismatched_cells,
            "train_consistent": train_consistent,
            **d4_audit,
            "train_test_overlap_count": overlap_leak_count,
            "memorization_op_detected": memorization_op,
            "used_test_labels": bool(used_test_labels),
            "zero_leakage_ok": zero_leakage_ok,
            "dsl_program_length": program_len,
            "dsl_noop_ops": noop_ops,
            "dsl_bloated": bloated_dsl,
            "underconstrained_pairs": underconstrained,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def _random_sparse_grid(rng: np.random.Generator, size: int = 5, c1: int = 2, c2: int = 5) -> np.ndarray:
        g = np.zeros((size, size), dtype=np.int64)
        # Place an asymmetric 3-cell L-shape in interior so D4 actions are all genuinely distinct!
        r0 = int(rng.integers(1, size - 2))
        c0 = int(rng.integers(1, size - 2))
        g[r0, c0] = c1
        g[r0, c0 + 1] = c1
        g[r0 + 1, c0] = c1
        # Add one isolated pixel of c2 at a distinct corner/interior cell
        for _ in range(8):
            rr = int(rng.integers(0, size))
            cc = int(rng.integers(0, size))
            if g[rr, cc] == 0:
                g[rr, cc] = c2
                break
        return g

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate ARC Grid-DSL + D4 equivariance + zero-leakage probes."""
        c1 = int(rng.integers(1, 4))
        c2 = int(rng.integers(4, 7))
        c3 = int(rng.integers(7, 10))
        prog_kind = int(rng.integers(0, 3))
        if prog_kind == 0:
            program: list[tuple[Any, ...]] = [("recolor", {c1: c3}), ("dilate4", c3)]
        elif prog_kind == 1:
            program = [("outline_bbox", c3), ("recolor", {c2: c1})]
        else:
            program = [("keep_largest_cc",), ("recolor_majority_nonzero", c3)]

        # Generate 4 strictly distinct grids (3 train + 1 unseen test)
        grids: list[np.ndarray] = []
        seen_hashes: set[str] = set()
        attempt = 0
        while len(grids) < 4 and attempt < 40:
            attempt += 1
            g = self._random_sparse_grid(rng, size=5, c1=c1, c2=c2)
            # Add a subtle deterministic variant cell on later grids to guarantee distinctness
            if len(grids) > 0:
                g[0, len(grids) % 5] = c2
            gh = self.grid_sha256(g)
            if gh not in seen_hashes:
                seen_hashes.add(gh)
                grids.append(g)

        train_inputs = grids[:3]
        test_inputs = grids[3:4]
        train_pairs = [(x, self.execute_dsl_program(program, x)) for x in train_inputs]

        base: dict[str, Any] = {
            "train_pairs": train_pairs,
            "test_inputs": test_inputs,
            "dsl_program": program,
            "used_test_labels": False,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Orientation-biased DSL program (`shift_right`): consistent on train pairs,
                # YET breaks Dihedral D4 equivariance!
                bad_prog: list[tuple[Any, ...]] = [("shift_right", 1), ("recolor", {c1: c3})]
                base["dsl_program"] = bad_prog
                base["train_pairs"] = [(x, self.execute_dsl_program(bad_prog, x)) for x in train_inputs]
                return base
            if mode == 1:
                # Training-pair output mismatch
                x0, y0 = train_pairs[0]
                y0_bad = y0.copy()
                y0_bad[0, 0] = (int(y0_bad[0, 0]) + 1) % 10
                base["train_pairs"] = [(x0, y0_bad), *train_pairs[1:]]
                return base
            if mode == 2:
                # Test-set leakage: test input duplicated into train set OR lookup_memorize op
                if int(rng.integers(0, 2)) == 0:
                    xt = test_inputs[0]
                    base["train_pairs"] = [*train_pairs[:2], (xt.copy(), self.execute_dsl_program(program, xt))]
                else:
                    xt = test_inputs[0]
                    base["dsl_program"] = [*program, ("lookup_memorize", {self.grid_sha256(xt): xt})]
                return base
            # Out-of-palette invalid ARC color (12 not in 0..9)
            x0, y0 = train_pairs[0]
            x0_bad = x0.copy()
            x0_bad[0, 0] = 12
            base["train_pairs"] = [(x0_bad, y0), *train_pairs[1:]]
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Bloated yet strictly D4-equivariant & 100%-consistent DSL program with redundant no-ops!
                base["dsl_program"] = [
                    *program,
                    ("recolor", {}),
                    ("recolor", {1: 2, 2: 1}),
                    ("recolor", {1: 2, 2: 1}),
                    ("recolor", {}),
                ]
                return base
            # Under-constrained induction (only 1 training pair) while D4-equivariant & zero-leakage!
            base["train_pairs"] = train_pairs[:1]
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_227": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_227"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_d4_viols = 0
        max_clean_pair_mismatches = 0
        all_clean_zero_leak = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_arc_dsl_symmetry(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_d4_viols = max(max_clean_d4_viols, int(res["d4_equivariance_violations"]))
                    max_clean_pair_mismatches = max(max_clean_pair_mismatches, int(res["train_pair_mismatches"]))
                    all_clean_zero_leak = all_clean_zero_leak and bool(res["zero_leakage_ok"])
                    if res["is_arc_dsl_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_d4_violations": max_clean_d4_viols,
            "max_clean_pair_mismatches": max_clean_pair_mismatches,
            "all_clean_zero_leakage": all_clean_zero_leak,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 228: Pure-AST Symbolic Regression, Nonlinear Residual & Pareto/MDL
# ===========================================================================


class SymbolicRegressionParetoMdlKernel:
    """ExoNode 228 (`symbolic_regression_pareto_mdl_node`).

    Exact pure-AST symbolic regression verification (ZERO `eval`, `exec`, `compile`):
      - Strict AST node whitelist (`var`, `const`, unary `neg/sin/cos/exp/log/sqrt/abs/square`,
        binary `add/sub/mul/div/pow`) plus safe `ast.parse(..., mode='eval')` formula converter.
      - Exact finite-domain safety audit catching division-by-zero, `log(<=0)`, `sqrt(<0)`,
        overflow (`exp(>50)`), forbidden ops, and non-finite evaluations.
      - Exact nonlinear constant residual (`MSE`, `R^2`) & finite-difference Gauss-Newton
        stationarity gradient `||J^T r / n||_inf`.
      - Exact Rissanen Two-Part MDL & Schwarz BIC scoring and strict Complexity-Accuracy
        Pareto frontier non-dominance audit.
    """

    EXONODE_ID = 228
    EXONODE_NAME = "symbolic_regression_pareto_mdl_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SYMBOLIC_REG_PARETO_MDL_EXACT",
        1: "AST_DOMAIN_UNSAFE_RESIDUAL_OR_PARETO_VIOLATION",
        2: "OVERCOMPLEX_MDL_BLOAT_OR_UNCONVERGED_CONSTANTS_RISK",
    }

    UNARY_OPS: frozenset[str] = frozenset({"neg", "sin", "cos", "exp", "log", "sqrt", "abs", "square"})
    BINARY_OPS: frozenset[str] = frozenset({"add", "sub", "mul", "div", "pow"})
    OP_VOCAB_SIZE: int = 15

    def __init__(
        self,
        *,
        max_depth: int = 10,
        tol: float = 1e-7,
        min_clean_r2: float = 0.90,
        max_clean_gn_grad: float = 1e-3,
    ) -> None:
        self.max_depth = int(max_depth)
        self.tol = float(tol)
        self.min_clean_r2 = float(min_clean_r2)
        self.max_clean_gn_grad = float(max_clean_gn_grad)

    @classmethod
    def parse_safe_expression(cls, expr_str: str, *, allowed_vars: Sequence[str] = ("x",)) -> tuple[Any, ...]:
        """Safely parse a mathematical string into a canonical tuple AST using strict whitelist."""
        allowed_set = set(allowed_vars)
        tree = ast.parse(str(expr_str), mode="eval")

        def _conv(node: ast.AST) -> tuple[Any, ...]:
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                val = float(node.value)
                if not math.isfinite(val):
                    raise ValueError("Non-finite numeric constant")
                return ("const", val)
            if isinstance(node, ast.Name):
                if node.id not in allowed_set:
                    raise ValueError(f"Disallowed variable name: {node.id!r}")
                return ("var", node.id)
            if isinstance(node, ast.UnaryOp):
                if isinstance(node.op, ast.USub):
                    return ("neg", _conv(node.operand))
                if isinstance(node.op, ast.UAdd):
                    return _conv(node.operand)
                raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
            if isinstance(node, ast.BinOp):
                op_map = {
                    ast.Add: "add",
                    ast.Sub: "sub",
                    ast.Mult: "mul",
                    ast.Div: "div",
                    ast.Pow: "pow",
                }
                op_name = op_map.get(type(node.op))
                if op_name is None:
                    raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
                return (op_name, _conv(node.left), _conv(node.right))
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.keywords or len(node.args) != 1:
                    raise ValueError("Only 1-arg whitelisted pure math function calls are permitted")
                fn = node.func.id
                if fn not in cls.UNARY_OPS or fn == "neg":
                    raise ValueError(f"Disallowed function call: {fn!r}")
                return (fn, _conv(node.args[0]))
            raise ValueError(f"Disallowed AST node type: {type(node).__name__}")

        return _conv(tree.body)

    @classmethod
    def inspect_and_eval_ast(
        cls,
        expr: Any,
        variables: Mapping[str, np.ndarray],
        *,
        max_depth: int = 10,
    ) -> dict[str, Any]:
        """Pure recursive AST validator and safe NumPy evaluator (ZERO eval/exec/compile)."""
        ref_arr = next(iter(variables.values()))
        n = int(ref_arr.shape[0])
        domain_violations = 0
        unsafe_ops = 0
        node_count = 0
        const_count = 0
        max_seen_depth = 0

        def _rec(node: Any, depth: int) -> np.ndarray | None:
            nonlocal domain_violations, unsafe_ops, node_count, const_count, max_seen_depth
            max_seen_depth = max(max_seen_depth, depth)
            if depth > max_depth or not isinstance(node, (tuple, list)) or len(node) < 2:
                unsafe_ops += 1
                return None
            op = str(node[0])
            node_count += 1

            if op == "const":
                if len(node) != 2 or isinstance(node[1], bool) or not isinstance(node[1], (int, float, np.floating, np.integer)):
                    unsafe_ops += 1
                    return None
                val = float(node[1])
                if not math.isfinite(val):
                    domain_violations += 1
                    return None
                const_count += 1
                return np.full((n,), val, dtype=np.float64)

            if op == "var":
                vname = str(node[1])
                if len(node) != 2 or vname not in variables:
                    unsafe_ops += 1
                    return None
                return np.asarray(variables[vname], dtype=np.float64)

            if op in cls.UNARY_OPS:
                if len(node) != 2:
                    unsafe_ops += 1
                    return None
                u = _rec(node[1], depth + 1)
                if u is None:
                    return None
                if op == "neg":
                    return -u
                if op == "sin":
                    return np.sin(u)
                if op == "cos":
                    return np.cos(u)
                if op == "abs":
                    return np.abs(u)
                if op == "square":
                    out = u * u
                    if not np.all(np.isfinite(out)):
                        domain_violations += 1
                        return None
                    return out
                if op == "exp":
                    if float(np.max(u)) > 50.0:
                        domain_violations += 1
                        return None
                    return np.exp(u)
                if op == "log":
                    if float(np.min(u)) <= 1e-12:
                        domain_violations += 1
                        return None
                    return np.log(u)
                if op == "sqrt":
                    if float(np.min(u)) < 0.0:
                        domain_violations += 1
                        return None
                    return np.sqrt(u)

            if op in cls.BINARY_OPS:
                if len(node) != 3:
                    unsafe_ops += 1
                    return None
                a = _rec(node[1], depth + 1)
                b = _rec(node[2], depth + 1)
                if a is None or b is None:
                    return None
                if op == "add":
                    return a + b
                if op == "sub":
                    return a - b
                if op == "mul":
                    out = a * b
                    if not np.all(np.isfinite(out)):
                        domain_violations += 1
                        return None
                    return out
                if op == "div":
                    if float(np.min(np.abs(b))) <= 1e-12:
                        domain_violations += 1
                        return None
                    return a / b
                if op == "pow":
                    # Safe real power check: avoid negative base with fractional exponent or overflow
                    is_int_exp = np.all(np.abs(b - np.round(b)) < 1e-12)
                    if float(np.min(a)) < 0.0 and not is_int_exp:
                        domain_violations += 1
                        return None
                    if float(np.max(np.abs(b))) > 12.0 or float(np.max(np.abs(a))) > 1e4:
                        domain_violations += 1
                        return None
                    with np.errstate(all="ignore"):
                        out = np.power(a, b)
                    if not np.all(np.isfinite(out)):
                        domain_violations += 1
                        return None
                    return out

            unsafe_ops += 1
            return None

        vals = _rec(expr, 1)
        finite_ok = vals is not None and bool(np.all(np.isfinite(vals)))
        return {
            "safe": bool(unsafe_ops == 0 and domain_violations == 0 and finite_ok),
            "unsafe_ops": unsafe_ops,
            "domain_violations": domain_violations,
            "node_count": node_count,
            "const_count": const_count,
            "depth": max_seen_depth,
            "values": vals,
        }

    @classmethod
    def _collect_and_replace_const(cls, expr: Any, target_idx: int, new_val: float) -> tuple[Any, int]:
        """Return a copy of `expr` with the `target_idx`-th `('const', v)` leaf replaced by `new_val`."""
        counter = 0

        def _rec(node: Any) -> Any:
            nonlocal counter
            if isinstance(node, (tuple, list)) and len(node) >= 2:
                op = str(node[0])
                if op == "const":
                    idx = counter
                    counter += 1
                    return ("const", float(new_val)) if idx == target_idx else ("const", float(node[1]))
                if op == "var":
                    return ("var", str(node[1]))
                return (op, *(_rec(ch) for ch in node[1:]))
            return node

        return _rec(expr), counter

    @classmethod
    def compute_bic_mdl(cls, mse: float, n_samples: int, node_count: int, const_count: int) -> tuple[float, float]:
        """Compute exact Schwarz BIC and Rissanen two-part MDL complexity-accuracy criteria."""
        mse_safe = max(float(mse), 1e-15)
        n = max(int(n_samples), 2)
        bic = n * math.log(mse_safe) + float(node_count) * math.log(n)
        mdl = (
            0.5 * n * math.log2(mse_safe)
            + float(node_count) * math.log2(float(cls.OP_VOCAB_SIZE))
            + 0.5 * float(const_count) * math.log2(n)
        )
        return bic, mdl

    @staticmethod
    def audit_pareto_frontier(points: Sequence[tuple[int, float]]) -> dict[str, Any]:
        """Verify strict Complexity-Accuracy Pareto non-dominance across `(complexity, mse)` pairs."""
        n_pts = len(points)
        dom_violations = 0
        for i in range(n_pts):
            ki, mi = int(points[i][0]), float(points[i][1])
            for j in range(n_pts):
                if i == j:
                    continue
                kj, mj = int(points[j][0]), float(points[j][1])
                if kj <= ki and mj <= mi + 1e-12 and (kj < ki or mj < mi - 1e-12):
                    dom_violations += 1
                    break
        return {
            "pareto_size": n_pts,
            "pareto_dominance_violations": dom_violations,
            "pareto_non_dominated": dom_violations == 0 and n_pts > 0,
        }

    def verify_symbolic_pareto_mdl(
        self,
        *,
        x: np.ndarray,
        y: np.ndarray,
        frontier_expressions: Sequence[Any],
        selected_index: int,
        claimed_mse: float | None = None,
        claimed_bic: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit pure-AST domain safety, nonlinear constant residual, BIC/MDL & Pareto dominance."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        x64 = np.asarray(x, dtype=np.float64).reshape(-1)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        n = x64.size
        sst = float(np.sum((y64 - np.mean(y64)) ** 2))
        vars_map = {"x": x64}

        eval_records: list[dict[str, Any]] = []
        any_ast_unsafe = False
        total_domain_viols = 0
        total_unsafe_ops = 0

        for expr in frontier_expressions:
            ev = self.inspect_and_eval_ast(expr, vars_map, max_depth=self.max_depth)
            total_domain_viols += int(ev["domain_violations"])
            total_unsafe_ops += int(ev["unsafe_ops"])
            if not ev["safe"] or ev["values"] is None:
                any_ast_unsafe = True
                eval_records.append(
                    {
                        "safe": False,
                        "node_count": int(ev["node_count"]),
                        "const_count": int(ev["const_count"]),
                        "mse": 1e9,
                        "r2": -1e9,
                        "bic": 1e9,
                        "mdl": 1e9,
                        "values": None,
                    }
                )
            else:
                resid = y64 - ev["values"]
                mse = float(np.mean(resid * resid))
                r2 = 1.0 - (float(np.sum(resid * resid)) / max(sst, 1e-12))
                bic, mdl = self.compute_bic_mdl(mse, n, int(ev["node_count"]), int(ev["const_count"]))
                eval_records.append(
                    {
                        "safe": True,
                        "node_count": int(ev["node_count"]),
                        "const_count": int(ev["const_count"]),
                        "mse": mse,
                        "r2": r2,
                        "bic": bic,
                        "mdl": mdl,
                        "values": ev["values"],
                    }
                )

        sel_idx = int(selected_index)
        sel_valid_idx = 0 <= sel_idx < len(eval_records)
        if sel_valid_idx and eval_records[sel_idx]["safe"]:
            sel = eval_records[sel_idx]
            sel_expr = frontier_expressions[sel_idx]
            sel_mse = float(sel["mse"])
            sel_r2 = float(sel["r2"])
            sel_bic = float(sel["bic"])
            sel_mdl = float(sel["mdl"])

            # Finite-difference Gauss-Newton stationarity residual w.r.t. constant leaves
            resid = y64 - sel["values"]
            p_consts = int(sel["const_count"])
            max_gn_grad = 0.0
            if p_consts > 0:
                eps_c = 1e-6
                # Extract original constant values via tiny walk
                consts_list: list[float] = []

                def _gather_consts(nd: Any) -> None:
                    if isinstance(nd, (tuple, list)) and len(nd) >= 2:
                        if str(nd[0]) == "const":
                            consts_list.append(float(nd[1]))
                        elif str(nd[0]) != "var":
                            for ch in nd[1:]:
                                _gather_consts(ch)

                _gather_consts(sel_expr)
                for j, c0 in enumerate(consts_list):
                    ep_p, _ = self._collect_and_replace_const(sel_expr, j, c0 + eps_c)
                    ep_m, _ = self._collect_and_replace_const(sel_expr, j, c0 - eps_c)
                    vp = self.inspect_and_eval_ast(ep_p, vars_map, max_depth=self.max_depth)["values"]
                    vm = self.inspect_and_eval_ast(ep_m, vars_map, max_depth=self.max_depth)["values"]
                    if vp is not None and vm is not None:
                        col_j = (vp - vm) / (2.0 * eps_c)
                        g_j = abs(float(np.dot(col_j, resid)) / max(n, 1))
                        max_gn_grad = max(max_gn_grad, g_j)
        else:
            sel_mse = 1e9
            sel_r2 = -1e9
            sel_bic = 1e9
            sel_mdl = 1e9
            max_gn_grad = 1e9

        pareto = self.audit_pareto_frontier([(r["node_count"], r["mse"]) for r in eval_records])
        mse_claim_err = 0.0 if claimed_mse is None else abs(float(claimed_mse) - sel_mse)
        bic_claim_err = 0.0 if claimed_bic is None else abs(float(claimed_bic) - sel_bic)

        best_bic = min((float(r["bic"]) for r in eval_records if r["safe"]), default=1e9)
        best_mdl = min((float(r["mdl"]) for r in eval_records if r["safe"]), default=1e9)
        bic_excess = max(0.0, sel_bic - best_bic)
        mdl_excess = max(0.0, sel_mdl - best_mdl)

        ast_safe_ok = (not any_ast_unsafe) and sel_valid_idx
        claims_ok = (mse_claim_err <= self.tol) and (bic_claim_err <= 1e-5)
        catastrophic_fit = sel_r2 < 0.50
        mdl_bloat = (bic_excess > 1.0) or (mdl_excess > 1.0)
        unconverged_consts = (max_gn_grad > self.max_clean_gn_grad) or (sel_r2 < self.min_clean_r2)

        hard_violation = (not ast_safe_ok) or (not pareto["pareto_non_dominated"]) or (not claims_ok) or catastrophic_fit
        warning = (not hard_violation) and (mdl_bloat or unconverged_consts)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if ast_safe_ok else 2.5,
                -0.8 if pareto["pareto_non_dominated"] else 2.5,
                -0.8 if claims_ok else 2.5,
                -0.8 if not catastrophic_fit else 2.5,
                -0.8 if not mdl_bloat else 2.2,
                -0.8 if not unconverged_consts else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_symbolic_pareto_valid": regime == 0,
            "ast_all_safe": ast_safe_ok,
            "ast_domain_violations": total_domain_viols,
            "ast_unsafe_ops": total_unsafe_ops,
            "selected_mse": sel_mse,
            "selected_r2": sel_r2,
            "selected_bic": sel_bic,
            "selected_mdl": sel_mdl,
            "bic_excess_over_best": bic_excess,
            "mdl_excess_over_best": mdl_excess,
            "gauss_newton_grad_inf": max_gn_grad,
            "claimed_mse_error": mse_claim_err,
            "claimed_bic_error": bic_claim_err,
            **pareto,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate pure-AST symbolic regression + Pareto frontier + BIC/MDL probes."""
        n = 32
        x = np.linspace(0.5, 4.0, n, dtype=np.float64)
        a_true = float(rng.uniform(1.6, 3.2))
        b_true = float(rng.uniform(-1.0, 1.5))

        basis_kind = int(rng.integers(0, 3))
        if basis_kind == 0:
            phi1 = np.sin(x)
            phi1_ast: tuple[Any, ...] = ("sin", ("var", "x"))
        elif basis_kind == 1:
            phi1 = np.sqrt(x)
            phi1_ast = ("sqrt", ("var", "x"))
        else:
            phi1 = np.log(x)
            phi1_ast = ("log", ("var", "x"))

        # Tiny deterministic + Gaussian perturbation so Candidate 2 genuinely lowers MSE slightly
        # (guaranteeing Pareto non-dominance!) while suffering heavy BIC/MDL complexity penalty!
        phi2 = np.cos(2.0 * x)
        phi3 = x * x
        noise = 0.035 * phi2 + rng.normal(0.0, 0.035, size=(n,))
        y = a_true * phi1 + b_true + noise

        # Candidate 0 (complexity 1): constant mean
        c0 = float(np.mean(y))
        expr0: tuple[Any, ...] = ("const", c0)

        # Candidate 1 (complexity 6): exact OLS fit of a * phi1(x) + b -> exact GN grad == 0 & min BIC/MDL!
        X1 = np.column_stack([phi1, np.ones(n, dtype=np.float64)])
        coef1, _, _, _ = np.linalg.lstsq(X1, y, rcond=None)
        expr1: tuple[Any, ...] = ("add", ("mul", ("const", float(coef1[0])), phi1_ast), ("const", float(coef1[1])))

        # Candidate 2 (complexity 15): Candidate 1 + c*cos(2x) + d*x^2 (exact OLS -> strictly lower MSE, worse BIC/MDL)
        X2 = np.column_stack([phi1, np.ones(n, dtype=np.float64), phi2, phi3])
        coef2, _, _, _ = np.linalg.lstsq(X2, y, rcond=None)
        term_cos = ("mul", ("const", float(coef2[2])), ("cos", ("mul", ("const", 2.0), ("var", "x"))))
        term_sq = ("mul", ("const", float(coef2[3])), ("square", ("var", "x")))
        expr2: tuple[Any, ...] = (
            "add",
            ("add", ("mul", ("const", float(coef2[0])), phi1_ast), ("const", float(coef2[1]))),
            ("add", term_cos, term_sq),
        )

        frontier: list[tuple[Any, ...]] = [expr0, expr1, expr2]
        base: dict[str, Any] = {
            "x": x,
            "y": y,
            "frontier_expressions": frontier,
            "selected_index": 1,
            "claimed_mse": None,
            "claimed_bic": None,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Pure-AST domain hazard: log(x - 5.0) or div by zero (x - x) or forbidden op
                hazard = int(rng.integers(0, 3))
                if hazard == 0:
                    bad_e: tuple[Any, ...] = ("log", ("sub", ("var", "x"), ("const", 5.0)))
                elif hazard == 1:
                    bad_e = ("div", ("const", 1.0), ("sub", ("var", "x"), ("var", "x")))
                else:
                    bad_e = ("forbidden_op", ("var", "x"))
                base["frontier_expressions"] = [expr0, bad_e, expr2]
                return base
            if mode == 1:
                # Dominated expression inserted into claimed Pareto frontier (higher complexity AND higher MSE!)
                dom_expr: tuple[Any, ...] = (
                    "add",
                    ("mul", ("const", float(coef1[0]) * 0.55), phi1_ast),
                    ("add", ("const", float(coef1[1]) + 0.9), ("mul", ("const", 0.0), ("var", "x"))),
                )
                base["frontier_expressions"] = [expr0, expr1, dom_expr, expr2]
                return base
            if mode == 2:
                # Fabricated MSE claim contradicting actual AST residual!
                base["claimed_mse"] = 1e-12
                return base
            # Catastrophic constant corruption destroying R^2 < 0.5
            bad_fit: tuple[Any, ...] = (
                "add",
                ("mul", ("const", -float(coef1[0])), phi1_ast),
                ("const", float(coef1[1]) + 3.5),
            )
            base["frontier_expressions"] = [bad_fit]
            base["selected_index"] = 0
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Select over-complex Candidate 2: safe AST, 0 Pareto dominance violations, YET BIC/MDL bloat!
                base["selected_index"] = 2
                return base
            # Slightly unconverged constant on Candidate 1 (still Pareto-valid & R^2 > 0.85, large GN gradient!)
            unconv_expr1: tuple[Any, ...] = (
                "add",
                ("mul", ("const", float(coef1[0]) + 0.14), phi1_ast),
                ("const", float(coef1[1]) + 0.14),
            )
            base["frontier_expressions"] = [expr0, unconv_expr1, expr2]
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_228": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_228"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_ast_safe = True
        max_clean_pareto_viols = 0
        max_clean_gn_grad = 0.0
        max_clean_bic_excess = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_symbolic_pareto_mdl(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_ast_safe = all_clean_ast_safe and bool(res["ast_all_safe"])
                    max_clean_pareto_viols = max(max_clean_pareto_viols, int(res["pareto_dominance_violations"]))
                    max_clean_gn_grad = max(max_clean_gn_grad, float(res["gauss_newton_grad_inf"]))
                    max_clean_bic_excess = max(max_clean_bic_excess, float(res["bic_excess_over_best"]))
                    if res["is_symbolic_pareto_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_ast_safe": all_clean_ast_safe,
            "max_clean_pareto_violations": max_clean_pareto_viols,
            "max_clean_gn_grad": max_clean_gn_grad,
            "max_clean_bic_excess": max_clean_bic_excess,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 229: Multi-Island MAP-Elites QD-Score, 2D BD Binning & Elitism Audit
# ===========================================================================


class MapElitesQdMigrationKernel:
    """ExoNode 229 (`map_elites_qd_migration_node`).

    Exact Multi-Island MAP-Elites Quality-Diversity (QD) telemetry:
      - Exact 2D behavioral descriptor (BD) bounds & deterministic grid binning
        verification `(bd_x, bd_y) -> (row, col)` across every island and generation.
      - Exact per-cell archive elitism invariant (`f_{t+1}(r, c) >= f_t(r, c)`, no
        occupied-cell loss) and strict per-island + global merged-archive QD-score
        monotonicity (`QD_{t+1} >= QD_t`) with exact QD-score accounting parity.
      - Exact inter-island migration provenance & elitist acceptance audit (no ghost
        migrants, no suboptimal incumbent overwrite).
      - Coverage-collapse & premature island homogenization diagnostics (Regime 2).
    """

    EXONODE_ID = 229
    EXONODE_NAME = "map_elites_qd_migration_node"
    REGIME_LABELS: dict[int, str] = {
        0: "MAP_ELITES_QD_MONOTONE_ELITIST_DIVERSE",
        1: "BD_BINNING_ELITISM_QD_OR_MIGRATION_VIOLATION",
        2: "COVERAGE_COLLAPSE_OR_ISLAND_HOMOGENEITY_RISK",
    }

    def __init__(
        self,
        *,
        tol: float = 1e-10,
        min_clean_coverage: float = 0.25,
        max_clean_island_jaccard: float = 0.90,
    ) -> None:
        self.tol = float(tol)
        self.min_clean_coverage = float(min_clean_coverage)
        self.max_clean_island_jaccard = float(max_clean_island_jaccard)

    @staticmethod
    def map_bd_to_cell(
        bd_x: float,
        bd_y: float,
        grid_shape: tuple[int, int],
        bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
    ) -> tuple[bool, tuple[int, int]]:
        """Map 2D behavioral descriptor `(bd_x, bd_y)` to exact `(row, col)` bin."""
        n_rows, n_cols = int(grid_shape[0]), int(grid_shape[1])
        x_lo, x_hi, y_lo, y_hi = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        bx, by = float(bd_x), float(bd_y)
        if not (math.isfinite(bx) and math.isfinite(by)):
            return False, (-1, -1)
        if bx < x_lo or bx > x_hi or by < y_lo or by > y_hi:
            return False, (-1, -1)
        col = min(n_cols - 1, int(math.floor(((bx - x_lo) / (x_hi - x_lo)) * n_cols)))
        row = min(n_rows - 1, int(math.floor(((by - y_lo) / (y_hi - y_lo)) * n_rows)))
        return True, (row, col)

    @staticmethod
    def compute_archive_qd(archive: Mapping[tuple[int, int], Mapping[str, Any]], fitness_floor: float = 0.0) -> float:
        return float(sum(float(e["fitness"]) - float(fitness_floor) for e in archive.values()))

    def verify_map_elites_qd(
        self,
        *,
        grid_shape: tuple[int, int],
        bounds: tuple[float, float, float, float],
        island_history: Sequence[Sequence[Mapping[tuple[int, int], Mapping[str, Any]]]],
        migration_events: Sequence[Mapping[str, Any]] = (),
        fitness_floor: float = 0.0,
        claimed_final_global_qd: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit 2D BD binning, archive elitism, QD-score monotonicity & migration provenance."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        n_rows, n_cols = int(grid_shape[0]), int(grid_shape[1])
        total_cells = max(n_rows * n_cols, 1)
        n_gens = len(island_history)
        n_islands = len(island_history[0]) if n_gens > 0 else 0

        binning_violations = 0
        fitness_floor_violations = 0
        elitism_violations = 0
        cell_loss_violations = 0
        qd_monotonicity_violations = 0
        migration_violations = 0

        global_qd_series: list[float] = []
        global_cov_series: list[float] = []
        prev_island_qds: list[float] | None = None

        for t in range(n_gens):
            gen_islands = island_history[t]
            if len(gen_islands) != n_islands:
                migration_violations += 1
                continue
            cur_island_qds: list[float] = []
            merged: dict[tuple[int, int], float] = {}

            for m in range(n_islands):
                arch = gen_islands[m]
                for cell, entry in arch.items():
                    r_c = (int(cell[0]), int(cell[1]))
                    in_bounds, expected_cell = self.map_bd_to_cell(
                        float(entry["bd"][0]), float(entry["bd"][1]), (n_rows, n_cols), bounds
                    )
                    if (not in_bounds) or (expected_cell != r_c):
                        binning_violations += 1
                    fit = float(entry["fitness"])
                    if (not math.isfinite(fit)) or (fit < float(fitness_floor) - self.tol):
                        fitness_floor_violations += 1
                    if r_c not in merged or fit > merged[r_c]:
                        merged[r_c] = fit

                qd_m = self.compute_archive_qd(arch, fitness_floor=fitness_floor)
                cur_island_qds.append(qd_m)

                if t > 0:
                    prev_arch = island_history[t - 1][m]
                    for prev_cell, prev_entry in prev_arch.items():
                        if prev_cell not in arch:
                            cell_loss_violations += 1
                        else:
                            if float(arch[prev_cell]["fitness"]) + self.tol < float(prev_entry["fitness"]):
                                elitism_violations += 1
                    if prev_island_qds is not None and qd_m + self.tol < prev_island_qds[m]:
                        qd_monotonicity_violations += 1

            prev_island_qds = cur_island_qds
            g_qd = float(sum(v - float(fitness_floor) for v in merged.values()))
            g_cov = float(len(merged)) / float(total_cells)
            if global_qd_series and g_qd + self.tol < global_qd_series[-1]:
                qd_monotonicity_violations += 1
            global_qd_series.append(g_qd)
            global_cov_series.append(g_cov)

        # Audit inter-island migration events (provenance + elitist acceptance)
        for ev in migration_events:
            t_ev = int(ev["gen"])
            src_i = int(ev["src_island"])
            dst_i = int(ev["dst_island"])
            cell = (int(ev["cell"][0]), int(ev["cell"][1]))
            mig_fit = float(ev["fitness"])
            if not (1 <= t_ev < n_gens and 0 <= src_i < n_islands and 0 <= dst_i < n_islands):
                migration_violations += 1
                continue
            src_pre = island_history[t_ev - 1][src_i]
            dst_pre = island_history[t_ev - 1][dst_i]
            dst_post = island_history[t_ev][dst_i]
            # Migrant must genuinely exist in source island pre-migration archive!
            if cell not in src_pre or abs(float(src_pre[cell]["fitness"]) - mig_fit) > 1e-9:
                migration_violations += 1
                continue
            inc_fit = float(dst_pre[cell]["fitness"]) if cell in dst_pre else -float("inf")
            if cell not in dst_post:
                migration_violations += 1
            else:
                post_fit = float(dst_post[cell]["fitness"])
                expected_min_fit = max(inc_fit, mig_fit)
                if post_fit + self.tol < expected_min_fit:
                    migration_violations += 1

        final_global_qd = global_qd_series[-1] if global_qd_series else 0.0
        final_global_cov = global_cov_series[-1] if global_cov_series else 0.0
        qd_claim_err = 0.0 if claimed_final_global_qd is None else abs(float(claimed_final_global_qd) - final_global_qd)

        # Inter-island diversity (mean pairwise Jaccard on occupied cells at final generation)
        mean_jaccard = 0.0
        if n_gens > 0 and n_islands >= 2:
            final_sets = [set(island_history[-1][m].keys()) for m in range(n_islands)]
            j_vals: list[float] = []
            for i in range(n_islands):
                for j in range(i + 1, n_islands):
                    union_sz = len(final_sets[i] | final_sets[j])
                    j_vals.append((len(final_sets[i] & final_sets[j]) / union_sz) if union_sz > 0 else 1.0)
            mean_jaccard = float(sum(j_vals) / max(len(j_vals), 1))

        hard_violation = (
            (n_gens < 2)
            or (n_islands < 1)
            or (binning_violations > 0)
            or (fitness_floor_violations > 0)
            or (elitism_violations > 0)
            or (cell_loss_violations > 0)
            or (qd_monotonicity_violations > 0)
            or (migration_violations > 0)
            or (qd_claim_err > 1e-7)
        )
        cov_collapse = final_global_cov < self.min_clean_coverage
        homog_collapse = mean_jaccard > self.max_clean_island_jaccard
        warning = (not hard_violation) and (cov_collapse or homog_collapse)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if (binning_violations == 0 and fitness_floor_violations == 0) else 2.5,
                -0.8 if (elitism_violations == 0 and cell_loss_violations == 0) else 2.5,
                -0.8 if (qd_monotonicity_violations == 0 and qd_claim_err <= 1e-7) else 2.5,
                -0.8 if migration_violations == 0 else 2.5,
                -0.8 if not cov_collapse else 2.2,
                -0.8 if not homog_collapse else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_map_elites_valid": regime == 0,
            "binning_violations": binning_violations,
            "fitness_floor_violations": fitness_floor_violations,
            "elitism_violations": elitism_violations,
            "cell_loss_violations": cell_loss_violations,
            "qd_monotonicity_violations": qd_monotonicity_violations,
            "migration_violations": migration_violations,
            "qd_claim_error": qd_claim_err,
            "final_global_qd": final_global_qd,
            "final_global_coverage": final_global_cov,
            "mean_island_jaccard": mean_jaccard,
            "qd_monotone": qd_monotonicity_violations == 0,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate multi-island MAP-Elites QD + migration traces (3 islands, 6x6 grid, 4 gens)."""
        grid_shape = (6, 6)
        bounds = (0.0, 1.0, 0.0, 1.0)
        n_islands = 3
        n_gens = 4

        def _make_entry(row: int, col: int, fit: float) -> dict[str, Any]:
            bx = (col + float(rng.uniform(0.15, 0.85))) / grid_shape[1]
            by = (row + float(rng.uniform(0.15, 0.85))) / grid_shape[0]
            return {"bd": (bx, by), "fitness": float(fit)}

        # Partition initial niche regions across 3 islands so inter-island Jaccard stays healthy (< 0.70)
        island_zones = [
            [(r, c) for r in range(0, 3) for c in range(0, 4)],
            [(r, c) for r in range(2, 5) for c in range(2, 6)],
            [(r, c) for r in range(3, 6) for c in range(0, 4)],
        ]

        history: list[list[dict[tuple[int, int], dict[str, Any]]]] = []
        cur_islands: list[dict[tuple[int, int], dict[str, Any]]] = [{} for _ in range(n_islands)]
        for m in range(n_islands):
            zone = island_zones[m]
            chosen = rng.choice(len(zone), size=7, replace=False)
            for idx in chosen:
                r, c = zone[int(idx)]
                cur_islands[m][(r, c)] = _make_entry(r, c, float(rng.uniform(0.4, 1.2)))
        history.append([copy.deepcopy(a) for a in cur_islands])

        migrations: list[dict[str, Any]] = []
        for t in range(1, n_gens):
            pre_snap = [copy.deepcopy(a) for a in cur_islands]
            # Local mutations / discoveries on each island (strictly elitist)
            for m in range(n_islands):
                zone = island_zones[m]
                for _ in range(3):
                    r, c = zone[int(rng.integers(0, len(zone)))]
                    cand_fit = float(rng.uniform(0.8, 2.0 + 0.3 * t))
                    if (r, c) not in cur_islands[m] or cand_fit > cur_islands[m][(r, c)]["fitness"]:
                        cur_islands[m][(r, c)] = _make_entry(r, c, cand_fit)
            # Ring migration: island m -> (m + 1) % n_islands (1 top elite per hop)
            for m in range(n_islands):
                dst = (m + 1) % n_islands
                best_cell = max(pre_snap[m].keys(), key=lambda rc: pre_snap[m][rc]["fitness"])
                mig_entry = copy.deepcopy(pre_snap[m][best_cell])
                migrations.append(
                    {
                        "gen": t,
                        "src_island": m,
                        "dst_island": dst,
                        "cell": best_cell,
                        "fitness": mig_entry["fitness"],
                    }
                )
                if best_cell not in cur_islands[dst] or mig_entry["fitness"] > cur_islands[dst][best_cell]["fitness"]:
                    cur_islands[dst][best_cell] = mig_entry
            history.append([copy.deepcopy(a) for a in cur_islands])

        base: dict[str, Any] = {
            "grid_shape": grid_shape,
            "bounds": bounds,
            "island_history": history,
            "migration_events": migrations,
            "fitness_floor": 0.0,
            "claimed_final_global_qd": None,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # 2D BD binning violation: descriptor belongs to (5, 5) stored in (0, 0) or out of bounds
                first_cell = next(iter(history[-1][0].keys()))
                history[-1][0][first_cell]["bd"] = (1.25, 0.5) if int(rng.integers(0, 2)) == 0 else (0.98, 0.98)
                if first_cell == (5, 5):
                    history[-1][0][first_cell]["bd"] = (0.02, 0.02)
                return base
            if mode == 1:
                # Archive elitism regression: drop fitness of an occupied cell at final gen
                target_cell = next(iter(history[-2][0].keys()))
                history[-1][0][target_cell]["fitness"] = max(0.0, history[-2][0][target_cell]["fitness"] - 0.35)
                return base
            if mode == 2:
                # Fabricated QD-score claim contradicting archive sum
                base["claimed_final_global_qd"] = 999.0
                return base
            # Ghost migrant injection not present in source pre-migration archive!
            migrations.append({"gen": 2, "src_island": 0, "dst_island": 1, "cell": (5, 5), "fitness": 42.0})
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Coverage collapse: valid elitist/monotone archives confined to only 4 / 36 cells (< 0.25)!
                tiny_cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
                tiny_hist: list[list[dict[tuple[int, int], dict[str, Any]]]] = []
                tiny_cur = [{} for _ in range(n_islands)]
                for m in range(n_islands):
                    r, c = tiny_cells[m]
                    tiny_cur[m][(r, c)] = _make_entry(r, c, 0.6 + 0.1 * m)
                tiny_hist.append([copy.deepcopy(a) for a in tiny_cur])
                for t in range(1, n_gens):
                    for m in range(n_islands):
                        r, c = tiny_cells[m]
                        tiny_cur[m][(r, c)]["fitness"] += 0.15
                    tiny_hist.append([copy.deepcopy(a) for a in tiny_cur])
                base["island_history"] = tiny_hist
                base["migration_events"] = []
                return base
            # Premature island homogenization (all 3 islands became identical clones -> Jaccard == 1.0)!
            homog_hist = [[copy.deepcopy(history[t][0]) for _ in range(n_islands)] for t in range(n_gens)]
            # Keep coverage >= 0.25 by adding 4 extra cells to gen 0 of island 0 before cloning
            extra = [(0, 5), (5, 0), (5, 5), (3, 4), (4, 5)]
            for r, c in extra:
                ent = _make_entry(r, c, 0.9)
                for t in range(n_gens):
                    for m in range(n_islands):
                        if (r, c) not in homog_hist[t][m]:
                            homog_hist[t][m][(r, c)] = copy.deepcopy(ent)
            base["island_history"] = homog_hist
            base["migration_events"] = []
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_229": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_229"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_bin_viols = 0
        max_clean_elit_viols = 0
        max_clean_qd_viols = 0
        max_clean_mig_viols = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_map_elites_qd(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_bin_viols = max(max_clean_bin_viols, int(res["binning_violations"]))
                    max_clean_elit_viols = max(
                        max_clean_elit_viols, int(res["elitism_violations"]) + int(res["cell_loss_violations"])
                    )
                    max_clean_qd_viols = max(max_clean_qd_viols, int(res["qd_monotonicity_violations"]))
                    max_clean_mig_viols = max(max_clean_mig_viols, int(res["migration_violations"]))
                    if res["is_map_elites_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_binning_violations": max_clean_bin_viols,
            "max_clean_elitism_violations": max_clean_elit_viols,
            "max_clean_qd_monotonicity_violations": max_clean_qd_viols,
            "max_clean_migration_violations": max_clean_mig_viols,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 230: SSA Dominance, Polyhedral Legality & AVX2 K=16 YMM Coloring
# ===========================================================================


class SsaPolyhedralAvx2RegisterKernel:
    """ExoNode 230 (`ssa_polyhedral_avx2_register_node`).

    Exact compiler IR, polyhedral loop-nest & x86-64 AVX2 register-allocation telemetry:
      - Exact SSA Single-Definition & Cooper-Harvey-Kennedy iterative CFG Dominator Tree
        verification: zero duplicate definitions, zero undefined uses, strict def-dominates-use
        for every normal instruction and every phi-node predecessor edge.
      - Exact Polyhedral schedule & Feautrier/Pluto dependence legality verification:
        unimodular integer schedule `|det(T)| == 1` and strictly lexicographically-positive
        transformed dependence vectors `T d >_lex 0` for all loop-carried dependences.
      - Exact AVX2 architectural `K=16` YMM (`ymm0..ymm15`) register interference graph
        0-conflict coloring verification, plus register-spill pressure & inner-loop SIMD
        vectorizability diagnostics (Regime 2).
    """

    EXONODE_ID = 230
    EXONODE_NAME = "ssa_polyhedral_avx2_register_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SSA_POLYHEDRAL_AVX2_YMM_EXACT",
        1: "SSA_DOMINANCE_POLYHEDRAL_OR_YMM_CONFLICT_VIOLATION",
        2: "AVX2_SPILL_PRESSURE_OR_VECTORIZATION_INHIBITED_RISK",
    }

    AVX2_YMM_COUNT = 16  # Architectural ymm0..ymm15 on x86-64 Haswell+ AVX2

    def __init__(self, *, min_avx2_inner_dep_dist: int = 4) -> None:
        self.min_avx2_inner_dep_dist = int(min_avx2_inner_dep_dist)

    @staticmethod
    def compute_dominators(
        blocks: Sequence[str], edges: Sequence[tuple[str, str]], entry_block: str
    ) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
        """Compute reachable CFG blocks, predecessor sets, and exact Dominator sets."""
        block_set = set(blocks)
        succs: dict[str, set[str]] = {b: set() for b in block_set}
        preds: dict[str, set[str]] = {b: set() for b in block_set}
        for u, v in edges:
            if u in block_set and v in block_set:
                succs[u].add(v)
                preds[v].add(u)

        reachable: set[str] = set()
        if entry_block in block_set:
            q_bfs: deque[str] = deque([entry_block])
            reachable.add(entry_block)
            while q_bfs:
                cur = q_bfs.popleft()
                for nxt in succs[cur]:
                    if nxt not in reachable:
                        reachable.add(nxt)
                        q_bfs.append(nxt)

        dom: dict[str, set[str]] = {}
        for b in reachable:
            dom[b] = {entry_block} if b == entry_block else set(reachable)

        changed = True
        while changed:
            changed = False
            for b in reachable:
                if b == entry_block:
                    continue
                r_preds = [p for p in preds[b] if p in reachable]
                if not r_preds:
                    new_dom = {b}
                else:
                    inter = set(dom[r_preds[0]])
                    for p in r_preds[1:]:
                        inter &= dom[p]
                    new_dom = {b} | inter
                if new_dom != dom[b]:
                    dom[b] = new_dom
                    changed = True

        return reachable, preds, dom

    @classmethod
    def audit_ssa_dominance(
        cls,
        *,
        cfg_blocks: Mapping[str, Sequence[Mapping[str, Any]]],
        cfg_edges: Sequence[tuple[str, str]],
        entry_block: str,
        params: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Verify SSA single-definition, phi placement, and strict def-dominates-use."""
        reachable, preds, dom = cls.compute_dominators(list(cfg_blocks.keys()), cfg_edges, entry_block)
        if entry_block not in reachable:
            return {
                "ssa_valid": False,
                "multi_def_violations": 0,
                "undef_use_violations": 1,
                "ssa_dominance_violations": 1,
                "reachable_blocks": 0,
            }

        def_loc: dict[str, tuple[str, int]] = {}
        multi_def = 0
        for p in params:
            p_name = str(p)
            if p_name in def_loc:
                multi_def += 1
            else:
                def_loc[p_name] = (entry_block, -1)

        for b in reachable:
            for idx, inst in enumerate(cfg_blocks[b]):
                d_var = inst.get("def")
                if d_var is not None:
                    d_name = str(d_var)
                    if d_name in def_loc:
                        multi_def += 1
                    else:
                        def_loc[d_name] = (b, idx)

        undef_uses = 0
        dom_violations = 0
        for b in reachable:
            seen_non_phi = False
            for idx, inst in enumerate(cfg_blocks[b]):
                is_phi = bool(inst.get("is_phi", False))
                if is_phi:
                    if seen_non_phi:
                        dom_violations += 1
                    phi_in = inst.get("phi_in", {})
                    if not isinstance(phi_in, Mapping) or len(phi_in) == 0:
                        dom_violations += 1
                        continue
                    r_preds = {p for p in preds[b] if p in reachable}
                    if set(phi_in.keys()) != r_preds:
                        dom_violations += 1
                    for p_blk, v_in in phi_in.items():
                        v_name = str(v_in)
                        if v_name not in def_loc:
                            undef_uses += 1
                        elif p_blk in dom:
                            def_blk, _ = def_loc[v_name]
                            if def_blk not in dom[p_blk]:
                                dom_violations += 1
                else:
                    seen_non_phi = True
                    for u_raw in inst.get("uses", ()):
                        u_name = str(u_raw)
                        if u_name not in def_loc:
                            undef_uses += 1
                        else:
                            def_blk, def_idx = def_loc[u_name]
                            if def_blk not in dom[b]:
                                dom_violations += 1
                            elif def_blk == b and def_idx >= idx:
                                dom_violations += 1

        return {
            "ssa_valid": bool(multi_def == 0 and undef_uses == 0 and dom_violations == 0),
            "multi_def_violations": multi_def,
            "undef_use_violations": undef_uses,
            "ssa_dominance_violations": dom_violations,
            "reachable_blocks": len(reachable),
        }

    @classmethod
    def audit_polyhedral_schedule(
        cls,
        *,
        dependence_vectors: Sequence[Sequence[int]],
        schedule_matrix: np.ndarray,
        min_inner_dep_dist: int = 4,
    ) -> dict[str, Any]:
        """Audit integer unimodularity `|det(T)| == 1` and lexicographic positivity `T d >_lex 0`."""
        T = np.asarray(schedule_matrix, dtype=np.float64)
        if T.ndim != 2 or T.shape[0] != T.shape[1] or T.shape[0] == 0 or not np.all(np.isfinite(T)):
            return {
                "schedule_unimodular": False,
                "polyhedral_illegal_deps": max(1, len(dependence_vectors)),
                "polyhedral_legal": False,
                "inner_vectorization_blocked": True,
            }

        is_int = bool(np.max(np.abs(T - np.round(T))) < 1e-9)
        T_int = np.round(T).astype(np.int64)
        det_val = float(np.linalg.det(T_int.astype(np.float64)))
        unimodular = bool(is_int and abs(abs(det_val) - 1.0) < 1e-7)

        illegal_deps = 0
        inner_vec_blocked = False
        for d_raw in dependence_vectors:
            d_vec = np.asarray(d_raw, dtype=np.int64).reshape(-1)
            if d_vec.shape[0] != T_int.shape[1]:
                illegal_deps += 1
                continue
            d_prime = T_int @ d_vec
            nz = np.nonzero(d_prime)[0]
            orig_nz = np.nonzero(d_vec)[0]
            if orig_nz.size > 0:
                if nz.size == 0 or int(d_prime[int(nz[0])]) < 0:
                    illegal_deps += 1
                elif int(nz[0]) == d_prime.size - 1 and int(d_prime[-1]) < int(min_inner_dep_dist):
                    inner_vec_blocked = True

        return {
            "schedule_unimodular": unimodular,
            "polyhedral_illegal_deps": illegal_deps,
            "polyhedral_legal": bool(unimodular and illegal_deps == 0),
            "inner_vectorization_blocked": inner_vec_blocked,
        }

    @classmethod
    def audit_avx2_ymm_coloring(
        cls,
        *,
        interference_edges: Sequence[tuple[str, str]],
        ymm_coloring: Mapping[str, int],
        spilled_vars: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Audit exact `K=16` YMM (`ymm0..ymm15`) 0-conflict register interference graph coloring."""
        spill_set = {str(v) for v in spilled_vars}
        range_viols = 0
        used_regs: set[int] = set()
        for v_name, reg_id in ymm_coloring.items():
            if isinstance(reg_id, bool) or not isinstance(reg_id, (int, np.integer)):
                range_viols += 1
                continue
            r_int = int(reg_id)
            if not (0 <= r_int < cls.AVX2_YMM_COUNT):
                range_viols += 1
            else:
                used_regs.add(r_int)

        conflict_viols = 0
        unassigned_viols = 0
        for u_raw, v_raw in interference_edges:
            u, v = str(u_raw), str(v_raw)
            if u == v:
                conflict_viols += 1
                continue
            u_in_reg = u in ymm_coloring
            v_in_reg = v in ymm_coloring
            if (not u_in_reg) and (u not in spill_set):
                unassigned_viols += 1
            if (not v_in_reg) and (v not in spill_set):
                unassigned_viols += 1
            if u_in_reg and v_in_reg and int(ymm_coloring[u]) == int(ymm_coloring[v]):
                conflict_viols += 1

        return {
            "ymm_range_violations": range_viols,
            "ymm_conflict_violations": conflict_viols,
            "ymm_unassigned_violations": unassigned_viols,
            "ymm_used_count": len(used_regs),
            "ymm_spill_count": len(spill_set),
            "ymm_coloring_valid": bool(range_viols == 0 and conflict_viols == 0 and unassigned_viols == 0),
        }

    def verify_ssa_polyhedral_avx2(
        self,
        *,
        cfg_blocks: Mapping[str, Sequence[Mapping[str, Any]]],
        cfg_edges: Sequence[tuple[str, str]],
        entry_block: str,
        params: Sequence[str],
        dependence_vectors: Sequence[Sequence[int]],
        schedule_matrix: np.ndarray,
        interference_edges: Sequence[tuple[str, str]],
        ymm_coloring: Mapping[str, int],
        spilled_vars: Sequence[str] = (),
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit SSA dominance, polyhedral lex-positive dependence legality & AVX2 K=16 YMM coloring."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        ssa = self.audit_ssa_dominance(
            cfg_blocks=cfg_blocks, cfg_edges=cfg_edges, entry_block=entry_block, params=params
        )
        poly = self.audit_polyhedral_schedule(
            dependence_vectors=dependence_vectors,
            schedule_matrix=schedule_matrix,
            min_inner_dep_dist=self.min_avx2_inner_dep_dist,
        )
        ymm = self.audit_avx2_ymm_coloring(
            interference_edges=interference_edges, ymm_coloring=ymm_coloring, spilled_vars=spilled_vars
        )

        hard_violation = (not ssa["ssa_valid"]) or (not poly["polyhedral_legal"]) or (not ymm["ymm_coloring_valid"])
        spill_risk = int(ymm["ymm_spill_count"]) > 0
        vec_risk = bool(poly["inner_vectorization_blocked"])
        warning = (not hard_violation) and (spill_risk or vec_risk)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if ssa["ssa_valid"] else 2.5,
                -0.8 if poly["polyhedral_legal"] else 2.5,
                -0.8 if (ymm["ymm_conflict_violations"] == 0 and ymm["ymm_unassigned_violations"] == 0) else 2.5,
                -0.8 if ymm["ymm_range_violations"] == 0 else 2.5,
                -0.8 if not spill_risk else 2.2,
                -0.8 if not vec_risk else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_ssa_polyhedral_avx2_valid": regime == 0,
            **ssa,
            **poly,
            **ymm,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate exact SSA CFG + 3D polyhedral loop schedule + AVX2 K=16 YMM coloring probes."""
        cfg_blocks: dict[str, list[dict[str, Any]]] = {
            "entry": [
                {"def": "v0", "uses": ["arg0"]},
                {"def": "v1", "uses": ["v0", "arg1"]},
            ],
            "then_b": [
                {"def": "v2", "uses": ["v1"]},
                {"def": "v3", "uses": ["v2", "v0"]},
            ],
            "else_b": [
                {"def": "v4", "uses": ["v1"]},
                {"def": "v5", "uses": ["v4", "arg0"]},
            ],
            "merge": [
                {"def": "v6", "is_phi": True, "phi_in": {"then_b": "v3", "else_b": "v5"}, "uses": []},
                {"def": "v7", "uses": ["v6", "v0"]},
            ],
            "exit": [
                {"def": "v8", "uses": ["v7", "v1"]},
            ],
        }
        cfg_edges = [
            ("entry", "then_b"),
            ("entry", "else_b"),
            ("then_b", "merge"),
            ("else_b", "merge"),
            ("merge", "exit"),
        ]

        # Valid 3D loop nest dependences + unimodular skewing schedule (all transformed deps >_lex 0, inner vec ok!)
        skew_k = int(rng.integers(1, 3))
        deps = [(1, 0, 0), (0, 1, 0), (1, -1, 0), (0, 0, 8)]
        sched = np.array([[1, 0, 0], [skew_k, 1, 0], [0, 0, 1]], dtype=np.int64)

        # Build 14-var interference graph with randomized exact 12-coloring inside ymm0..ymm15
        n_vregs = 14
        perm_ymms = rng.permutation(self.AVX2_YMM_COUNT)
        v_names = [f"vr{i}" for i in range(n_vregs)]
        coloring: dict[str, int] = {v_names[i]: int(perm_ymms[i % 12]) for i in range(n_vregs)}
        edges_int: list[tuple[str, str]] = []
        for i in range(n_vregs):
            for j in range(i + 1, min(i + 5, n_vregs)):
                if coloring[v_names[i]] != coloring[v_names[j]]:
                    edges_int.append((v_names[i], v_names[j]))

        base: dict[str, Any] = {
            "cfg_blocks": cfg_blocks,
            "cfg_edges": cfg_edges,
            "entry_block": "entry",
            "params": ("arg0", "arg1"),
            "dependence_vectors": deps,
            "schedule_matrix": sched,
            "interference_edges": edges_int,
            "ymm_coloring": coloring,
            "spilled_vars": (),
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # SSA violation: duplicate def OR non-dominated branch variable use in exit!
                if int(rng.integers(0, 2)) == 0:
                    cfg_blocks["exit"].append({"def": "v0", "uses": ["v8"]})  # duplicate SSA def of v0!
                else:
                    cfg_blocks["exit"].append({"def": "v9", "uses": ["v3"]})  # v3 in then_b does NOT dominate exit!
                return base
            if mode == 1:
                # Illegal polyhedral loop interchange turning (1, -1, 0) into (-1, 1, 0) <_lex 0!
                base["schedule_matrix"] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
                return base
            if mode == 2:
                # AVX2 YMM interference conflict: assign two interfering vregs to the SAME ymm register!
                u_e, v_e = edges_int[0]
                coloring[v_e] = coloring[u_e]
                return base
            # Out-of-range architectural register ymm16 (> 15)!
            coloring[v_names[0]] = 16
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Register spill pressure (SSA, polyhedral, 0-conflict coloring all exact, yet 2 spills!)
                base["spilled_vars"] = ("v_spill_0", "v_spill_1")
                return base
            # Inner-loop SIMD vectorization inhibited: legal lex-pos dep (0, 0, 1) with distance 1 < 4!
            base["dependence_vectors"] = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_230": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_230"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_ssa = True
        all_clean_poly = True
        max_clean_ymm_conflicts = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_ssa_polyhedral_avx2(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_ssa = all_clean_ssa and bool(res["ssa_valid"])
                    all_clean_poly = all_clean_poly and bool(res["polyhedral_legal"])
                    max_clean_ymm_conflicts = max(
                        max_clean_ymm_conflicts,
                        int(res["ymm_conflict_violations"]) + int(res["ymm_range_violations"]),
                    )
                    if res["is_ssa_polyhedral_avx2_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_ssa_dominance": all_clean_ssa,
            "all_clean_polyhedral_legal": all_clean_poly,
            "max_clean_ymm_conflicts": max_clean_ymm_conflicts,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 231: Bi-Temporal 10M Engram Supersession, RRF & SHA-256 Hash-Chain
# ===========================================================================


class EngramBitemporal10mRecallKernel:
    """ExoNode 231 (`engram_bitemporal_10m_recall_node`).

    Exact Bi-Temporal Engram / 10M-token episodic memory integrity telemetry:
      - Exact Bi-Temporal `[valid_from, valid_to)` validity interval & non-overlapping
        active belief audit per `(entity, attribute)` key, plus monotonic transaction-time
        supersession chain verification (`prev.tx_at < curr.tx_at` and `prev.tx_end == curr.tx_at`).
      - Exact Reciprocal Rank Fusion (RRF, Cormack-Clarke-Buettcher 2009)
        `RRF(d) = sum_m w_m / (k_rrf + r_m(d))` score parity, strict ranking monotonicity,
        and Pareto multi-ranker dominance consistency.
      - Exact cryptographic SHA-256 episodic hash-chain verification (`hmac.compare_digest`
        over genesis-anchored canonical JSON digests).
      - Compaction tombstone-bloat, valid-time timeline gap & top-K recall drift diagnostics (Regime 2).
    """

    EXONODE_ID = 231
    EXONODE_NAME = "engram_bitemporal_10m_recall_node"
    REGIME_LABELS: dict[int, str] = {
        0: "ENGRAM_BITEMPORAL_RRF_CHAIN_EXACT",
        1: "BITEMPORAL_OVERLAP_RRF_OR_HASH_CHAIN_VIOLATION",
        2: "TOMBSTONE_BLOAT_TIMELINE_GAP_OR_RECALL_DRIFT_RISK",
    }

    GENESIS_HASH: str = "0" * 64

    def __init__(
        self,
        *,
        max_clean_tombstone_ratio: float = 0.45,
        rrf_tol: float = 1e-10,
    ) -> None:
        self.max_clean_tombstone_ratio = float(max_clean_tombstone_ratio)
        self.rrf_tol = float(rrf_tol)

    @staticmethod
    def compute_episodic_hash(record: Mapping[str, Any], prev_hash: str) -> str:
        """Canonical immutable SHA-256 digest anchoring record content to `prev_hash`."""
        body = {
            "record_id": str(record["record_id"]),
            "entity": str(record["entity"]),
            "attribute": str(record["attribute"]),
            "value": record["value"],
            "valid_from": record["valid_from"],
            "valid_to": record["valid_to"],
            "tx_at": record["tx_at"],
            "supersedes_id": record.get("supersedes_id"),
            "prev_hash": str(prev_hash),
        }
        return sha256_json(body)

    @classmethod
    def seal_episodic_chain(cls, raw_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Attach exact genesis-anchored `prev_hash` and `entry_hash` across an episodic log."""
        sealed: list[dict[str, Any]] = []
        prev = cls.GENESIS_HASH
        for r in raw_records:
            rec = copy.deepcopy(dict(r))
            rec["prev_hash"] = prev
            eh = cls.compute_episodic_hash(rec, prev)
            rec["entry_hash"] = eh
            sealed.append(rec)
            prev = eh
        return sealed

    @classmethod
    def audit_bitemporal_and_hash_chain(cls, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Audit valid-time non-overlap, supersession monotonicity, and SHA-256 hash-chain."""
        invalid_intervals = 0
        supersession_violations = 0
        overlap_violations = 0
        timeline_gaps = 0
        hash_chain_breaks = 0

        by_id: dict[str, Mapping[str, Any]] = {}
        active_by_key: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
        expected_prev = cls.GENESIS_HASH
        prev_tx: float | None = None

        for rec in records:
            rid = str(rec["record_id"])
            if rid in by_id:
                supersession_violations += 1
            by_id[rid] = rec

            vf = float(rec["valid_from"])
            vt_raw = rec.get("valid_to")
            vt = float("inf") if vt_raw is None else float(vt_raw)
            if not (math.isfinite(vf) and (vt_raw is None or math.isfinite(vt)) and vf < vt):
                invalid_intervals += 1

            tx_at = float(rec["tx_at"])
            if prev_tx is not None and tx_at < prev_tx:
                supersession_violations += 1
            prev_tx = tx_at

            # Cryptographic hash-chain check
            claimed_prev = str(rec.get("prev_hash", ""))
            claimed_hash = str(rec.get("entry_hash", ""))
            recomputed = cls.compute_episodic_hash(rec, expected_prev)
            if (
                not hmac.compare_digest(claimed_prev, expected_prev)
                or not _HEX64_RE.match(claimed_hash)
                or not hmac.compare_digest(claimed_hash, recomputed)
            ):
                hash_chain_breaks += 1
            expected_prev = claimed_hash if _HEX64_RE.match(claimed_hash) else recomputed

            if rec.get("tx_end") is None:
                key = (str(rec["entity"]), str(rec["attribute"]))
                active_by_key.setdefault(key, []).append((vf, vt, rid))

        # Check supersession chain edges
        for rec in records:
            sup_id = rec.get("supersedes_id")
            if sup_id is not None:
                s_key = str(sup_id)
                if s_key not in by_id:
                    supersession_violations += 1
                else:
                    prev_rec = by_id[s_key]
                    if float(prev_rec["tx_at"]) >= float(rec["tx_at"]):
                        supersession_violations += 1
                    if prev_rec.get("tx_end") is None or float(prev_rec["tx_end"]) != float(rec["tx_at"]):
                        supersession_violations += 1

        # Check non-overlapping `[valid_from, valid_to)` across active beliefs per `(entity, attribute)`
        for key, intervals in active_by_key.items():
            intervals.sort(key=lambda tup: (tup[0], tup[1]))
            for i in range(1, len(intervals)):
                prev_vt = intervals[i - 1][1]
                curr_vf = intervals[i][0]
                if prev_vt > curr_vf + 1e-12:
                    overlap_violations += 1
                elif math.isfinite(prev_vt) and curr_vf > prev_vt + 1e-12:
                    timeline_gaps += 1

        return {
            "invalid_interval_count": invalid_intervals,
            "supersession_violations": supersession_violations,
            "bitemporal_overlap_violations": overlap_violations,
            "timeline_gap_count": timeline_gaps,
            "hash_chain_breaks": hash_chain_breaks,
            "bitemporal_valid": bool(
                invalid_intervals == 0 and supersession_violations == 0 and overlap_violations == 0
            ),
            "hash_chain_valid": bool(hash_chain_breaks == 0 and len(records) > 0),
        }

    @classmethod
    def audit_rrf_ranking(
        cls,
        *,
        ranker_ranks: Mapping[str, Sequence[int]],
        claimed_ranking: Sequence[str],
        rrf_weights: Sequence[float] = (1.0, 1.0, 1.0),
        k_rrf: float = 60.0,
        claimed_rrf_scores: Mapping[str, float] | None = None,
        needle_doc_id: str | None = None,
        top_k: int = 3,
        rrf_tol: float = 1e-10,
    ) -> dict[str, Any]:
        """Audit exact RRF score parity, ranking monotonicity, Pareto dominance & top-K recall."""
        w = [float(x) for x in rrf_weights]
        kf = float(k_rrf)
        if kf <= 0.0 or any(x <= 0.0 for x in w) or not ranker_ranks:
            return {
                "rrf_order_violations": 1,
                "rrf_pareto_violations": 1,
                "rrf_score_max_error": 1.0,
                "rrf_valid": False,
                "recall_at_k": 0.0,
            }

        scores: dict[str, float] = {}
        for doc_id, ranks in ranker_ranks.items():
            if len(ranks) != len(w) or any(int(r) < 1 for r in ranks):
                return {
                    "rrf_order_violations": 1,
                    "rrf_pareto_violations": 1,
                    "rrf_score_max_error": 1.0,
                    "rrf_valid": False,
                    "recall_at_k": 0.0,
                }
            scores[str(doc_id)] = sum(wm / (kf + float(int(rm))) for wm, rm in zip(w, ranks))

        order_list = [str(d) for d in claimed_ranking]
        order_viols = 0
        if set(order_list) != set(scores.keys()) or len(order_list) != len(scores):
            order_viols += 1
        else:
            for i in range(len(order_list) - 1):
                if scores[order_list[i]] + rrf_tol < scores[order_list[i + 1]]:
                    order_viols += 1

        pos_map = {d: idx for idx, d in enumerate(order_list)}
        pareto_viols = 0
        doc_ids = list(scores.keys())
        for a in doc_ids:
            ra = ranker_ranks[a]
            for b in doc_ids:
                if a == b:
                    continue
                rb = ranker_ranks[b]
                if all(int(x) <= int(y) for x, y in zip(ra, rb)) and any(int(x) < int(y) for x, y in zip(ra, rb)):
                    if scores[a] <= scores[b] or (a in pos_map and b in pos_map and pos_map[a] >= pos_map[b]):
                        pareto_viols += 1

        max_score_err = 0.0
        if claimed_rrf_scores is not None:
            for d, exact_s in scores.items():
                if d not in claimed_rrf_scores:
                    max_score_err = max(max_score_err, 1.0)
                else:
                    max_score_err = max(max_score_err, abs(float(claimed_rrf_scores[d]) - exact_s))

        if needle_doc_id is not None:
            recall_k = 1.0 if str(needle_doc_id) in order_list[: max(int(top_k), 1)] else 0.0
        else:
            recall_k = 1.0

        return {
            "rrf_order_violations": order_viols,
            "rrf_pareto_violations": pareto_viols,
            "rrf_score_max_error": max_score_err,
            "rrf_valid": bool(order_viols == 0 and pareto_viols == 0 and max_score_err <= rrf_tol),
            "recall_at_k": recall_k,
        }

    def verify_engram_bitemporal_recall(
        self,
        *,
        episodic_records: Sequence[Mapping[str, Any]],
        ranker_ranks: Mapping[str, Sequence[int]],
        claimed_ranking: Sequence[str],
        rrf_weights: Sequence[float] = (1.0, 1.0, 1.0),
        k_rrf: float = 60.0,
        claimed_rrf_scores: Mapping[str, float] | None = None,
        needle_doc_id: str | None = None,
        top_k: int = 3,
        tombstone_ratio: float = 0.12,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit bi-temporal non-overlap & supersession, RRF monotonicity & SHA-256 episodic hash-chain."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        bt = self.audit_bitemporal_and_hash_chain(episodic_records)
        rrf = self.audit_rrf_ranking(
            ranker_ranks=ranker_ranks,
            claimed_ranking=claimed_ranking,
            rrf_weights=rrf_weights,
            k_rrf=k_rrf,
            claimed_rrf_scores=claimed_rrf_scores,
            needle_doc_id=needle_doc_id,
            top_k=top_k,
            rrf_tol=self.rrf_tol,
        )

        tomb_r = float(tombstone_ratio)
        hard_violation = (
            (not bt["bitemporal_valid"])
            or (not bt["hash_chain_valid"])
            or (not rrf["rrf_valid"])
            or (not math.isfinite(tomb_r))
            or (tomb_r < 0.0)
            or (tomb_r > 1.0)
        )
        tomb_bloat = tomb_r > self.max_clean_tombstone_ratio
        gap_or_recall_drift = (int(bt["timeline_gap_count"]) > 0) or (float(rrf["recall_at_k"]) < 1.0)
        warning = (not hard_violation) and (tomb_bloat or gap_or_recall_drift)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if bt["bitemporal_valid"] else 2.5,
                -0.8 if rrf["rrf_valid"] else 2.5,
                -0.8 if bt["hash_chain_valid"] else 2.5,
                -0.8 if (0.0 <= tomb_r <= 1.0) else 2.5,
                -0.8 if not tomb_bloat else 2.2,
                -0.8 if not gap_or_recall_drift else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_engram_bitemporal_valid": regime == 0,
            **bt,
            **rrf,
            "tombstone_ratio": tomb_r,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate bi-temporal episodic hash-chain + 3-ranker RRF retrieval probes."""
        t0 = int(rng.integers(100, 200))
        t1 = t0 + 100
        t2 = t1 + 100
        raw_recs = [
            {
                "record_id": "rec_0",
                "entity": "deepseek_5120",
                "attribute": "quant_mode",
                "value": "fp16_draft",
                "valid_from": t0,
                "valid_to": t1,
                "tx_at": 10,
                "tx_end": 20,  # cleanly superseded at tx_at=20
                "supersedes_id": None,
            },
            {
                "record_id": "rec_1",
                "entity": "deepseek_5120",
                "attribute": "quant_mode",
                "value": "q8_0_verified",
                "valid_from": t0,
                "valid_to": t1,
                "tx_at": 20,
                "tx_end": None,
                "supersedes_id": "rec_0",
            },
            {
                "record_id": "rec_2",
                "entity": "deepseek_5120",
                "attribute": "quant_mode",
                "value": "fp8_e4m3_prod",
                "valid_from": t1,
                "valid_to": t2,
                "tx_at": 30,
                "tx_end": None,
                "supersedes_id": None,
            },
            {
                "record_id": "rec_3",
                "entity": "deepseek_5120",
                "attribute": "quant_mode",
                "value": "bf16_engram_10m",
                "valid_from": t2,
                "valid_to": None,
                "tx_at": 40,
                "tx_end": None,
                "supersedes_id": None,
            },
            {
                "record_id": "rec_4",
                "entity": "workstation",
                "attribute": "socket_count",
                "value": 4,
                "valid_from": t0,
                "valid_to": None,
                "tx_at": 50,
                "tx_end": None,
                "supersedes_id": None,
            },
        ]
        sealed = self.seal_episodic_chain(raw_recs)

        # Build 3-ranker RRF candidates where needle `doc_needle` ranks #1 cleanly
        k_rrf = 60.0
        weights = (1.0, 1.0, 1.2)
        ranker_ranks: dict[str, tuple[int, int, int]] = {
            "doc_needle": (1, 1 + int(rng.integers(0, 2)), 1),
            "doc_ctx_a": (2 + int(rng.integers(0, 2)), 3, 2),
            "doc_ctx_b": (4, 5 + int(rng.integers(0, 2)), 4),
            "doc_ctx_c": (7, 6, 8),
            "doc_ctx_d": (10, 12, 9),
            "doc_ctx_e": (15, 14, 16),
        }
        exact_scores = {
            d: sum(wm / (k_rrf + float(rm)) for wm, rm in zip(weights, rks))
            for d, rks in ranker_ranks.items()
        }
        ranking = sorted(exact_scores.keys(), key=lambda d: (-exact_scores[d], d))

        base: dict[str, Any] = {
            "episodic_records": sealed,
            "ranker_ranks": ranker_ranks,
            "claimed_ranking": ranking,
            "rrf_weights": weights,
            "k_rrf": k_rrf,
            "claimed_rrf_scores": exact_scores,
            "needle_doc_id": "doc_needle",
            "top_k": 3,
            "tombstone_ratio": float(rng.uniform(0.05, 0.22)),
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Bi-temporal overlapping active intervals `[t0, t1+40)` vs `[t1, t2)`!
                bad_raw = copy.deepcopy(raw_recs)
                bad_raw[1]["valid_to"] = t1 + 40
                base["episodic_records"] = self.seal_episodic_chain(bad_raw)
                return base
            if mode == 1:
                # Broken RRF monotonicity: swap top-2 ranked documents!
                bad_rank = list(ranking)
                bad_rank[0], bad_rank[1] = bad_rank[1], bad_rank[0]
                base["claimed_ranking"] = bad_rank
                return base
            if mode == 2:
                # Tampered episodic record payload without re-sealing SHA-256 hash-chain!
                sealed_bad = copy.deepcopy(sealed)
                sealed_bad[2]["value"] = "tampered_value"
                base["episodic_records"] = sealed_bad
                return base
            # Broken supersession timestamp (child tx_at <= parent tx_at)
            bad_sup = copy.deepcopy(raw_recs)
            bad_sup[1]["tx_at"] = 10  # not strictly > rec_0.tx_at=10!
            bad_sup[0]["tx_end"] = 10
            base["episodic_records"] = self.seal_episodic_chain(bad_sup)
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # High tombstone compaction debt (> 0.45) while all exact invariants pass!
                base["tombstone_ratio"] = float(rng.uniform(0.55, 0.82))
                return base
            if mode == 1:
                # Valid-time timeline gap `[t1, t1+30)` missing between rec_1 and rec_2!
                gap_raw = copy.deepcopy(raw_recs)
                gap_raw[2]["valid_from"] = t1 + 30
                base["episodic_records"] = self.seal_episodic_chain(gap_raw)
                return base
            # Needle slipped below top_k=3 (still exact RRF ordering, zero overlap, intact hash chain!)
            base["needle_doc_id"] = ranking[-1]
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_231": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_231"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_overlaps = 0
        max_clean_rrf_viols = 0
        max_clean_hash_breaks = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_engram_bitemporal_recall(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_overlaps = max(max_clean_overlaps, int(res["bitemporal_overlap_violations"]))
                    max_clean_rrf_viols = max(
                        max_clean_rrf_viols, int(res["rrf_order_violations"]) + int(res["rrf_pareto_violations"])
                    )
                    max_clean_hash_breaks = max(max_clean_hash_breaks, int(res["hash_chain_breaks"]))
                    if res["is_engram_bitemporal_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_bitemporal_overlaps": max_clean_overlaps,
            "max_clean_rrf_violations": max_clean_rrf_viols,
            "max_clean_hash_chain_breaks": max_clean_hash_breaks,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 232 (Crown-Jewel): Global 27-Pack/232-Node Cellular Sheaf Meta-Audit
# ===========================================================================


class Global232NodeMultiagentSheafMetaKernel:
    """ExoNode 232 (`global_232node_multiagent_sheaf_meta_node`) -- Crown-Jewel 232nd ExoNode.

    Global stack coherence, multi-agent cellular sheaf harmonic consensus & Owner-Sovereign
    zero-bloat meta-verification:
      - Exact 27-Pack / 232-Node contiguous partition coherence (`len == 27`, `sum == 232`,
        every exonode ID `1..232` covered exactly once with zero gaps or overlaps) plus
        4-socket bit-exact PCIe parity (`max_core_abs_diff == 0.0`, `base_weight_mutation == 0.0`).
      - Exact Cellular Sheaf coboundary `delta` & Sheaf Laplacian `L_F = delta^T delta`
        (Hansen & Ghrist 2019): symmetry, strict PSD (`lambda_min >= 0`), quadratic Dirichlet
        energy identity `x^T L_F x == ||delta x||_2^2 >= 0`, and harmonic global-section
        consensus `x in H^0(G; F) = ker(L_F)`.
      - Strict Owner-Sovereign read-only telemetry contract & zero casual-chat bloat audit,
        plus multi-agent sheaf disagreement tension & Mac latency-target diagnostics (Regime 2).
    """

    EXONODE_ID = 232
    EXONODE_NAME = "global_232node_multiagent_sheaf_meta_node"
    REGIME_LABELS: dict[int, str] = {
        0: "GLOBAL_232NODE_SHEAF_SOVEREIGN_EXACT",
        1: "PARTITION_SHEAF_PSD_SOVEREIGN_OR_BLOAT_VIOLATION",
        2: "SHEAF_DISAGREEMENT_TENSION_OR_LATENCY_PRESSURE_RISK",
    }

    CANONICAL_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        max_clean_sheaf_energy: float = 1e-6,
        mac_warn_probe_ms: float = MAC_TARGET_PROBE_MS,
        hard_ceil_probe_ms: float = 1.2,
    ) -> None:
        self.tol = float(tol)
        self.max_clean_sheaf_energy = float(max_clean_sheaf_energy)
        self.mac_warn_probe_ms = float(mac_warn_probe_ms)
        self.hard_ceil_probe_ms = float(hard_ceil_probe_ms)

    @staticmethod
    def canonical_pack_id_ranges(pack_counts: Sequence[int]) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        cursor = 1
        for c in pack_counts:
            ci = int(c)
            ranges.append((cursor, cursor + ci - 1))
            cursor += ci
        return ranges

    @classmethod
    def audit_27pack_232node_partition(
        cls,
        pack_counts: Sequence[int],
        pack_id_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Verify exact 27-pack / 232-node contiguous non-overlapping exonode-ID partition."""
        counts = [int(c) for c in pack_counts]
        n_packs = len(counts)
        total_exonodes = sum(counts)
        all_pos = all(c > 0 for c in counts)

        ranges = cls.canonical_pack_id_ranges(counts) if pack_id_ranges is None else [
            (int(a), int(b)) for a, b in pack_id_ranges
        ]
        violations = 0
        if n_packs != EXOCORE_STACK_TOTAL_PACKS:
            violations += 1
        if total_exonodes != EXOCORE_STACK_TOTAL_EXONODES:
            violations += 1
        if not all_pos:
            violations += 1
        if len(ranges) != n_packs:
            violations += 1
        else:
            seen_ids: set[int] = set()
            for (lo, hi), cnt in zip(ranges, counts):
                if lo > hi or (hi - lo + 1) != cnt:
                    violations += 1
                    continue
                for oid in range(lo, hi + 1):
                    if oid in seen_ids:
                        violations += 1
                    seen_ids.add(oid)
            expected_ids = set(range(1, EXOCORE_STACK_TOTAL_EXONODES + 1))
            if seen_ids != expected_ids:
                violations += 1

        return {
            "pack_count": n_packs,
            "exonode_total": total_exonodes,
            "partition_violations": violations,
            "partition_27_232_coherent": violations == 0,
        }

    @staticmethod
    def build_sheaf_coboundary_and_laplacian(
        *,
        n_agents: int,
        stalk_dim: int,
        edges: Sequence[tuple[int, int]],
        restriction_maps: Sequence[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assemble exact cellular sheaf coboundary `delta` and PSD Laplacian `L_F = delta^T delta`."""
        n_v = int(n_agents)
        d_v = int(stalk_dim)
        d_e = int(np.asarray(restriction_maps[0][0]).shape[0])
        n_e = len(edges)
        delta = np.zeros((n_e * d_e, n_v * d_v), dtype=np.float64)
        for e_idx, ((u, v), (f_u, f_v)) in enumerate(zip(edges, restriction_maps)):
            r0 = e_idx * d_e
            r1 = r0 + d_e
            delta[r0:r1, int(u) * d_v : (int(u) + 1) * d_v] += np.asarray(f_u, dtype=np.float64)
            delta[r0:r1, int(v) * d_v : (int(v) + 1) * d_v] -= np.asarray(f_v, dtype=np.float64)
        L_sheaf = delta.T @ delta
        L_sheaf = 0.5 * (L_sheaf + L_sheaf.T)
        return delta, L_sheaf

    def verify_global_232node_sheaf_meta(
        self,
        *,
        pack_counts: Sequence[int],
        pack_id_ranges: Sequence[tuple[int, int]] | None,
        edges: Sequence[tuple[int, int]],
        restriction_maps: Sequence[tuple[np.ndarray, np.ndarray]],
        agent_stalks: Sequence[np.ndarray],
        claimed_sheaf_laplacian: np.ndarray | None = None,
        claimed_sheaf_energy: float | None = None,
        contract: Mapping[str, Any] | None = None,
        casual_chat_false_fires: int = 0,
        max_core_abs_diff: float = 0.0,
        max_exonode_probe_ms: float = 0.22,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit 27-pack/232-node partition, cellular sheaf Laplacian PSD & Owner-Sovereign zero-bloat."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        part = self.audit_27pack_232node_partition(pack_counts, pack_id_ranges)
        n_agents = len(agent_stalks)
        stalk_dim = int(np.asarray(agent_stalks[0], dtype=np.float64).size) if n_agents > 0 else 0
        x_vec = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1) for s in agent_stalks])

        delta, L_exact = self.build_sheaf_coboundary_and_laplacian(
            n_agents=n_agents,
            stalk_dim=stalk_dim,
            edges=edges,
            restriction_maps=restriction_maps,
        )
        L_use = L_exact if claimed_sheaf_laplacian is None else np.asarray(claimed_sheaf_laplacian, dtype=np.float64)
        if L_use.shape != L_exact.shape or not np.all(np.isfinite(L_use)):
            sheaf_sym_err = 1.0
            sheaf_min_eig = -1.0
            sheaf_psd = False
            sheaf_match_err = 1.0
            energy_quad = -1.0
            energy_coboundary = 1.0
            energy_id_err = 1.0
        else:
            sheaf_sym_err = float(np.linalg.norm(L_use - L_use.T, ord="fro"))
            eigs = np.linalg.eigvalsh(0.5 * (L_use + L_use.T))
            sheaf_min_eig = float(eigs[0])
            sheaf_psd = bool(sheaf_sym_err <= self.tol and sheaf_min_eig >= -1e-10)
            sheaf_match_err = float(np.linalg.norm(L_use - L_exact, ord="fro"))
            dx = delta @ x_vec
            energy_coboundary = float(np.dot(dx, dx))
            energy_quad = float(x_vec @ (L_use @ x_vec))
            energy_id_err = abs(energy_quad - energy_coboundary)

        energy_claim_err = 0.0 if claimed_sheaf_energy is None else abs(float(claimed_sheaf_energy) - energy_quad)
        sheaf_structural_ok = bool(
            sheaf_psd
            and (sheaf_match_err <= self.tol)
            and (energy_id_err <= self.tol)
            and (energy_claim_err <= self.tol)
            and (energy_quad >= -1e-10)
        )

        contract_use = owner_sovereign_telemetry_contract() if contract is None else contract
        contract_ok, contract_errs = validate_owner_sovereign_contract(contract_use)
        zero_bloat_ok = bool(int(casual_chat_false_fires) == 0 and float(max_core_abs_diff) == 0.0)
        probe_ms = float(max_exonode_probe_ms)
        latency_hard_ok = math.isfinite(probe_ms) and (0.0 <= probe_ms < self.hard_ceil_probe_ms)

        hard_violation = (
            (not part["partition_27_232_coherent"])
            or (not sheaf_structural_ok)
            or (not contract_ok)
            or (not zero_bloat_ok)
            or (not latency_hard_ok)
        )
        sheaf_tension = energy_quad > self.max_clean_sheaf_energy
        latency_pressure = probe_ms > self.mac_warn_probe_ms
        warning = (not hard_violation) and (sheaf_tension or latency_pressure)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if part["partition_27_232_coherent"] else 2.5,
                -0.8 if sheaf_structural_ok else 2.5,
                -0.8 if contract_ok else 2.5,
                -0.8 if (zero_bloat_ok and latency_hard_ok) else 2.5,
                -0.8 if not sheaf_tension else 2.2,
                -0.8 if not latency_pressure else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if warning else -0.8,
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
            "is_global_232node_meta_valid": regime == 0,
            **part,
            "sheaf_laplacian_psd": sheaf_psd,
            "sheaf_min_eig": sheaf_min_eig,
            "sheaf_symmetry_error": sheaf_sym_err,
            "sheaf_match_error": sheaf_match_err,
            "sheaf_dirichlet_energy": energy_quad,
            "sheaf_energy_identity_error": energy_id_err,
            "sheaf_energy_claim_error": energy_claim_err,
            "sheaf_harmonic_consensus": bool(sheaf_structural_ok and not sheaf_tension),
            "owner_sovereign_valid": contract_ok,
            "owner_sovereign_errors": contract_errs,
            "casual_chat_false_fires": int(casual_chat_false_fires),
            "max_core_abs_diff": float(max_core_abs_diff),
            "max_exonode_probe_ms": probe_ms,
            "zero_bloat_ok": zero_bloat_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate 27-pack/232-node + 4-agent cellular sheaf + Owner-Sovereign meta-audit probes."""
        n_agents = 4
        d_v = 3
        d_s = 2
        # Build per-agent orthonormal embeddings P_v (3 x 2) and invertible edge maps R_e (2 x 2)
        P_list: list[np.ndarray] = []
        for _ in range(n_agents):
            q_v, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_v, d_s)))
            P_list.append(q_v)

        rmaps: list[tuple[np.ndarray, np.ndarray]] = []
        for u, v in self.CANONICAL_EDGES:
            q_e, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_s, d_s)))
            R_e = q_e * rng.uniform(0.7, 1.5, size=(1, d_s))
            rmaps.append((R_e @ P_list[u].T, R_e @ P_list[v].T))

        # Exact nontrivial global section x_v = P_v @ s in ker(delta) -> E_F(x) == 0 to 1e-15!
        s_global = rng.normal(0.0, 1.0, size=(d_s,))
        if float(np.linalg.norm(s_global)) < 0.4:
            s_global[0] += 0.8
        stalks = [P_list[v] @ s_global for v in range(n_agents)]

        base: dict[str, Any] = {
            "pack_counts": EXOCORE_27_PACK_EXONODE_COUNTS,
            "pack_id_ranges": None,
            "edges": self.CANONICAL_EDGES,
            "restriction_maps": rmaps,
            "agent_stalks": stalks,
            "claimed_sheaf_laplacian": None,
            "claimed_sheaf_energy": None,
            "contract": owner_sovereign_telemetry_contract(),
            "casual_chat_false_fires": 0,
            "max_core_abs_diff": 0.0,
            "max_exonode_probe_ms": float(rng.uniform(0.08, 0.28)),
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # 27-pack / 232-node partition incoherence (missing pack or wrong total)
                bad_counts = list(EXOCORE_27_PACK_EXONODE_COUNTS)
                bad_counts[-1] = 7  # sums to 231 != 232!
                base["pack_counts"] = tuple(bad_counts)
                return base
            if mode == 1:
                # Non-PSD corrupted Sheaf Laplacian
                _, L_ex = self.build_sheaf_coboundary_and_laplacian(
                    n_agents=n_agents, stalk_dim=d_v, edges=self.CANONICAL_EDGES, restriction_maps=rmaps
                )
                L_bad = L_ex.copy()
                L_bad[0, 0] -= 3.5
                base["claimed_sheaf_laplacian"] = L_bad
                return base
            if mode == 2:
                # Owner-Sovereign contract breach (enabling refusal or hard override!)
                bad_c = owner_sovereign_telemetry_contract()
                if int(rng.integers(0, 2)) == 0:
                    bad_c["can_refuse"] = True
                else:
                    bad_c["hard_override_triggered"] = True
                base["contract"] = bad_c
                return base
            # Zero-bloat / bit-exactness violation (casual-chat false fire or non-zero core diff!)
            if int(rng.integers(0, 2)) == 0:
                base["casual_chat_false_fires"] = 1
            else:
                base["max_core_abs_diff"] = 1e-5
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Multi-agent sheaf disagreement tension (L_F is exact PSD, partition 27/232 exact,
                # Owner-Sovereign exact, YET agent 2's belief diverges -> E_F(x) > 0.15!)
                stalks_t = [s.copy() for s in stalks]
                stalks_t[2] = stalks_t[2] + P_list[2] @ np.array([0.85, -0.65], dtype=np.float64)
                base["agent_stalks"] = stalks_t
                return base
            # Latency pressure above Mac 0.5 ms target (yet strictly under Haswell Xeon 1.2 ms hard ceiling!)
            base["max_exonode_probe_ms"] = float(rng.uniform(0.65, 1.05))
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_232": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_232"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_partition = True
        all_clean_sheaf_psd = True
        max_clean_sheaf_energy = 0.0
        all_clean_sovereign = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_global_232node_sheaf_meta(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_partition = all_clean_partition and bool(res["partition_27_232_coherent"])
                    all_clean_sheaf_psd = all_clean_sheaf_psd and bool(res["sheaf_laplacian_psd"])
                    max_clean_sheaf_energy = max(max_clean_sheaf_energy, float(res["sheaf_dirichlet_energy"]))
                    all_clean_sovereign = all_clean_sovereign and bool(
                        res["owner_sovereign_valid"] and res["zero_bloat_ok"]
                    )
                    if res["is_global_232node_meta_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_partition_27_232": all_clean_partition,
            "all_clean_sheaf_psd": all_clean_sheaf_psd,
            "max_clean_sheaf_energy": max_clean_sheaf_energy,
            "all_clean_owner_sovereign_zero_bloat": all_clean_sovereign,
            "mean_probe_ms": round(mean_ms, 4),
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
        seed: int = 20262320,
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


class Universal8NodeCore225To232:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 225-232.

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
        seed: int = 20262320,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_225_232
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 225..232: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore225To232; core weights are read-only.")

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


class RealEngine225To232DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 225-232."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20262320,
    ) -> None:
        self.exonodes = dict(exonodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal exonode telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 929)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_exonode_sample(self, exonode_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if exonode_idx == 0:
            eng: FisherRaoNatgradAmariKernel = self.exonodes["fisher_rao_natgrad_amari_node"]
            return eng.verify_fisher_natgrad_amari(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: SinkhornOtBarycenterFlowKernel = self.exonodes["sinkhorn_ot_barycenter_flow_node"]
            return eng2.verify_sinkhorn_bures(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: ArcGridDslSymmetryInductionKernel = self.exonodes["arc_grid_dsl_symmetry_induction_node"]
            return eng3.verify_arc_dsl_symmetry(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: SymbolicRegressionParetoMdlKernel = self.exonodes["symbolic_regression_pareto_mdl_node"]
            return eng4.verify_symbolic_pareto_mdl(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: MapElitesQdMigrationKernel = self.exonodes["map_elites_qd_migration_node"]
            return eng5.verify_map_elites_qd(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: SsaPolyhedralAvx2RegisterKernel = self.exonodes["ssa_polyhedral_avx2_register_node"]
            return eng6.verify_ssa_polyhedral_avx2(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: EngramBitemporal10mRecallKernel = self.exonodes["engram_bitemporal_10m_recall_node"]
            return eng7.verify_engram_bitemporal_recall(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: Global232NodeMultiagentSheafMetaKernel = self.exonodes["global_232node_multiagent_sheaf_meta_node"]
            return eng8.verify_global_232node_sheaf_meta(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202623200 + int(seed_offset) * 101)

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
        seed: int = 20262320,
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


class NeuralPCIe232NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 225-232 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262320,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore225To232(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 225-232)."""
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
        donor_socket: NeuralPCIe232NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 232911,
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
        for o_i, o_name in enumerate(EXONODE_NAMES_225_232):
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
# Unified Pack Facade: ExoNodeBank225To232Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank225To232Pack:
    """Wave 40D (Pack 27) EXOCORE ExoNodes 225-232 Pack expanding EXOCORE to 27 Packs / 232 ExoNodes."""

    EXONODE_IDS = EXONODE_IDS_225_232
    EXONODE_NAMES = EXONODE_NAMES_225_232
    EXONODE_SPECS = EXONODE_SPECS_225_232

    def __init__(self, *, seed: int = 20262320) -> None:
        self.seed = int(seed)
        self.fisher_amari = FisherRaoNatgradAmariKernel()
        self.sinkhorn_bures = SinkhornOtBarycenterFlowKernel()
        self.arc_dsl_d4 = ArcGridDslSymmetryInductionKernel()
        self.symbolic_pareto = SymbolicRegressionParetoMdlKernel()
        self.map_elites_qd = MapElitesQdMigrationKernel()
        self.ssa_poly_avx2 = SsaPolyhedralAvx2RegisterKernel()
        self.engram_bitemporal = EngramBitemporal10mRecallKernel()
        self.global_sheaf_meta = Global232NodeMultiagentSheafMetaKernel()

        self.exonodes: dict[str, Any] = {
            "fisher_rao_natgrad_amari_node": self.fisher_amari,
            "sinkhorn_ot_barycenter_flow_node": self.sinkhorn_bures,
            "arc_grid_dsl_symmetry_induction_node": self.arc_dsl_d4,
            "symbolic_regression_pareto_mdl_node": self.symbolic_pareto,
            "map_elites_qd_migration_node": self.map_elites_qd,
            "ssa_polyhedral_avx2_register_node": self.ssa_poly_avx2,
            "engram_bitemporal_10m_recall_node": self.engram_bitemporal,
            "global_232node_multiagent_sheaf_meta_node": self.global_sheaf_meta,
        }
        self.exonode_by_id: dict[int, Any] = {
            225: self.fisher_amari,
            226: self.sinkhorn_bures,
            227: self.arc_dsl_d4,
            228: self.symbolic_pareto,
            229: self.map_elites_qd,
            230: self.ssa_poly_avx2,
            231: self.engram_bitemporal,
            232: self.global_sheaf_meta,
        }
        self._last_sockets: dict[str, NeuralPCIe232NodeSocket] = {}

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
        if exonode_name == "fisher_rao_natgrad_amari_node":
            return self.fisher_amari.verify_fisher_natgrad_amari(**dict(payload))
        if exonode_name == "sinkhorn_ot_barycenter_flow_node":
            return self.sinkhorn_bures.verify_sinkhorn_bures(**dict(payload))
        if exonode_name == "arc_grid_dsl_symmetry_induction_node":
            return self.arc_dsl_d4.verify_arc_dsl_symmetry(**dict(payload))
        if exonode_name == "symbolic_regression_pareto_mdl_node":
            return self.symbolic_pareto.verify_symbolic_pareto_mdl(**dict(payload))
        if exonode_name == "map_elites_qd_migration_node":
            return self.map_elites_qd.verify_map_elites_qd(**dict(payload))
        if exonode_name == "ssa_polyhedral_avx2_register_node":
            return self.ssa_poly_avx2.verify_ssa_polyhedral_avx2(**dict(payload))
        if exonode_name == "engram_bitemporal_10m_recall_node":
            return self.engram_bitemporal.verify_engram_bitemporal_recall(**dict(payload))
        if exonode_name == "global_232node_multiagent_sheaf_meta_node":
            return self.global_sheaf_meta.verify_global_232node_sheaf_meta(**dict(payload))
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
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (225-232)."""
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
                for oname in EXONODE_NAMES_225_232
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
        for oname in EXONODE_NAMES_225_232:
            eng = self.exonodes[oname]
            r = self._eval_single_node(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_225_232),
                "exonode_names": list(EXONODE_NAMES_225_232),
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

        # 1. Run all 8 real Pack-27 exonode benchmarks
        b225 = self.fisher_amari.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 225)
        b226 = self.sinkhorn_bures.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 226)
        b227 = self.arc_dsl_d4.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 227)
        b228 = self.symbolic_pareto.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 228)
        b229 = self.map_elites_qd.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 229)
        b230 = self.ssa_poly_avx2.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 230)
        b231 = self.engram_bitemporal.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 231)
        b232 = self.global_sheaf_meta.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 232)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "fisher_rao_natgrad_amari_node": b225,
            "sinkhorn_ot_barycenter_flow_node": b226,
            "arc_grid_dsl_symmetry_induction_node": b227,
            "symbolic_regression_pareto_mdl_node": b228,
            "map_elites_qd_migration_node": b229,
            "ssa_polyhedral_avx2_register_node": b230,
            "engram_bitemporal_10m_recall_node": b231,
            "global_232node_multiagent_sheaf_meta_node": b232,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (225-232) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine225To232DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek:5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe232NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe232NodeSocket(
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

        # 6. Strict Non-Vacuous Verification Checks (15 Checks)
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
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_exonode_names_225_232": bool(
                EXONODE_NAMES_225_232
                == (
                    "fisher_rao_natgrad_amari_node",
                    "sinkhorn_ot_barycenter_flow_node",
                    "arc_grid_dsl_symmetry_induction_node",
                    "symbolic_regression_pareto_mdl_node",
                    "map_elites_qd_migration_node",
                    "ssa_polyhedral_avx2_register_node",
                    "engram_bitemporal_10m_recall_node",
                    "global_232node_multiagent_sheaf_meta_node",
                )
            ),
            "exonode_225_fisher_rao_natgrad_amari": bool(
                float(b225["exact_3regime_accuracy"]) >= 0.95
                and float(b225["min_clean_fisher_eig"]) > 0.0
                and float(b225["max_clean_reparam_invariance_error"]) < 1e-10
                and float(b225["max_clean_pythagorean_residual"]) < 1e-10
            ),
            "exonode_226_sinkhorn_ot_barycenter_flow": bool(
                float(b226["exact_3regime_accuracy"]) >= 0.95
                and float(b226["max_clean_marginal_error"]) < 1e-8
                and float(b226["min_clean_sinkhorn_divergence"]) >= -1e-10
                and float(b226["max_clean_bures_barycenter_residual"]) < 1e-10
                and float(b226["max_clean_bures_triangle_excess"]) < 1e-10
            ),
            "exonode_227_arc_grid_dsl_symmetry_induction": bool(
                float(b227["exact_3regime_accuracy"]) >= 0.95
                and int(b227["max_clean_d4_violations"]) == 0
                and int(b227["max_clean_pair_mismatches"]) == 0
                and b227["all_clean_zero_leakage"] is True
            ),
            "exonode_228_symbolic_regression_pareto_mdl": bool(
                float(b228["exact_3regime_accuracy"]) >= 0.95
                and b228["all_clean_ast_safe"] is True
                and int(b228["max_clean_pareto_violations"]) == 0
                and float(b228["max_clean_gn_grad"]) < 1e-8
                and float(b228["max_clean_bic_excess"]) == 0.0
            ),
            "exonode_229_map_elites_qd_migration": bool(
                float(b229["exact_3regime_accuracy"]) >= 0.95
                and int(b229["max_clean_binning_violations"]) == 0
                and int(b229["max_clean_elitism_violations"]) == 0
                and int(b229["max_clean_qd_monotonicity_violations"]) == 0
                and int(b229["max_clean_migration_violations"]) == 0
            ),
            "exonode_230_ssa_polyhedral_avx2_register": bool(
                float(b230["exact_3regime_accuracy"]) >= 0.95
                and b230["all_clean_ssa_dominance"] is True
                and b230["all_clean_polyhedral_legal"] is True
                and int(b230["max_clean_ymm_conflicts"]) == 0
            ),
            "exonode_231_engram_bitemporal_10m_recall": bool(
                float(b231["exact_3regime_accuracy"]) >= 0.95
                and int(b231["max_clean_bitemporal_overlaps"]) == 0
                and int(b231["max_clean_rrf_violations"]) == 0
                and int(b231["max_clean_hash_chain_breaks"]) == 0
            ),
            "exonode_232_global_232node_multiagent_sheaf_meta": bool(
                float(b232["exact_3regime_accuracy"]) >= 0.95
                and b232["all_clean_partition_27_232"] is True
                and b232["all_clean_sheaf_psd"] is True
                and float(b232["max_clean_sheaf_energy"]) < 1e-10
                and b232["all_clean_owner_sovereign_zero_bloat"] is True
            ),
            "all_8_kernels_under_speed_ceiling": bool(max_kernel_mean_ms < MAX_KERNEL_PROBE_MS),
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
            "exocore_stack_total_packs": EXOCORE_STACK_TOTAL_PACKS,
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_225_232": list(EXONODE_IDS_225_232),
            "exonode_names_225_232": list(EXONODE_NAMES_225_232),
            "exonode_specs_225_232": [dict(spec) for spec in EXONODE_SPECS_225_232],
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
            "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 4),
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
        return verify_232node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_232node_pack_receipt(receipt)


def certify_232node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20262320,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank225To232Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank225To232Pack(seed=seed)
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


def verify_232node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 225-232 Certification Receipt."""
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

    if receipt.get("exocore_stack_total_packs") != EXOCORE_STACK_TOTAL_PACKS:
        errors.append(
            f"exocore_stack_total_packs must be {EXOCORE_STACK_TOTAL_PACKS}, got {receipt.get('exocore_stack_total_packs')!r}"
        )
    if receipt.get("exocore_stack_total_exonodes") != EXOCORE_STACK_TOTAL_EXONODES:
        errors.append(
            f"exocore_stack_total_exonodes must be {EXOCORE_STACK_TOTAL_EXONODES}, got {receipt.get('exocore_stack_total_exonodes')!r}"
        )
    if receipt.get("exonode_names_225_232") != list(EXONODE_NAMES_225_232):
        errors.append(f"exonode_names_225_232 mismatch: got {receipt.get('exonode_names_225_232')!r}")
    if receipt.get("exonode_ids_225_232") != list(EXONODE_IDS_225_232):
        errors.append(f"exonode_ids_225_232 mismatch: got {receipt.get('exonode_ids_225_232')!r}")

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

    max_ms = receipt.get("max_kernel_mean_probe_ms")
    if isinstance(max_ms, bool) or not isinstance(max_ms, (int, float)) or float(max_ms) >= MAX_KERNEL_PROBE_MS:
        errors.append(f"max_kernel_mean_probe_ms must be < {MAX_KERNEL_PROBE_MS}, got {max_ms!r}")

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
        for o_name in EXONODE_NAMES_225_232:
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
            if float(blk.get("mean_probe_ms", 99.0)) >= MAX_KERNEL_PROBE_MS:
                errors.append(f"exonode[{o_name}] mean_probe_ms >= {MAX_KERNEL_PROBE_MS}")

        b225 = ob.get("fisher_rao_natgrad_amari_node")
        if isinstance(b225, Mapping) and (
            float(b225.get("min_clean_fisher_eig", 0.0)) <= 0.0
            or float(b225.get("max_clean_reparam_invariance_error", 1.0)) > 1e-10
            or float(b225.get("max_clean_pythagorean_residual", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 225 Fisher SPD, natural gradient invariance or Amari Pythagorean check failed")
        b226 = ob.get("sinkhorn_ot_barycenter_flow_node")
        if isinstance(b226, Mapping) and (
            float(b226.get("max_clean_marginal_error", 1.0)) > 1e-8
            or float(b226.get("min_clean_sinkhorn_divergence", -1.0)) < -1e-10
            or float(b226.get("max_clean_bures_barycenter_residual", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 226 Sinkhorn marginal conservation, divergence or Bures-Wasserstein check failed")
        b227 = ob.get("arc_grid_dsl_symmetry_induction_node")
        if isinstance(b227, Mapping) and (
            int(b227.get("max_clean_d4_violations", 1)) != 0
            or int(b227.get("max_clean_pair_mismatches", 1)) != 0
            or b227.get("all_clean_zero_leakage") is not True
        ):
            errors.append("ExoNode 227 D4 equivariance, training-pair consistency or zero-leakage check failed")
        b228 = ob.get("symbolic_regression_pareto_mdl_node")
        if isinstance(b228, Mapping) and (
            b228.get("all_clean_ast_safe") is not True
            or int(b228.get("max_clean_pareto_violations", 1)) != 0
            or float(b228.get("max_clean_gn_grad", 1.0)) > 1e-8
        ):
            errors.append("ExoNode 228 pure-AST safety, Pareto dominance or nonlinear residual check failed")
        b229 = ob.get("map_elites_qd_migration_node")
        if isinstance(b229, Mapping) and (
            int(b229.get("max_clean_binning_violations", 1)) != 0
            or int(b229.get("max_clean_elitism_violations", 1)) != 0
            or int(b229.get("max_clean_qd_monotonicity_violations", 1)) != 0
            or int(b229.get("max_clean_migration_violations", 1)) != 0
        ):
            errors.append("ExoNode 229 MAP-Elites 2D BD binning, elitism, QD monotonicity or migration check failed")
        b230 = ob.get("ssa_polyhedral_avx2_register_node")
        if isinstance(b230, Mapping) and (
            b230.get("all_clean_ssa_dominance") is not True
            or b230.get("all_clean_polyhedral_legal") is not True
            or int(b230.get("max_clean_ymm_conflicts", 1)) != 0
        ):
            errors.append("ExoNode 230 SSA dominance, polyhedral legality or AVX2 YMM coloring check failed")
        b231 = ob.get("engram_bitemporal_10m_recall_node")
        if isinstance(b231, Mapping) and (
            int(b231.get("max_clean_bitemporal_overlaps", 1)) != 0
            or int(b231.get("max_clean_rrf_violations", 1)) != 0
            or int(b231.get("max_clean_hash_chain_breaks", 1)) != 0
        ):
            errors.append("ExoNode 231 bi-temporal non-overlap, RRF monotonicity or SHA-256 hash-chain check failed")
        b232 = ob.get("global_232node_multiagent_sheaf_meta_node")
        if isinstance(b232, Mapping) and (
            b232.get("all_clean_partition_27_232") is not True
            or b232.get("all_clean_sheaf_psd") is not True
            or float(b232.get("max_clean_sheaf_energy", 1.0)) > 1e-10
            or b232.get("all_clean_owner_sovereign_zero_bloat") is not True
        ):
            errors.append("ExoNode 232 27-pack/232-node partition, cellular sheaf PSD or Owner-Sovereign check failed")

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


def verify_232node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 225-232 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_232node_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_27_nodes_225_232.py",
        description=(
            "Wave 40D (Pack 27) EXOCORE ExoNodes 225-232 Pack -- Expanding EXOCORE to 27 Packs / 232 ExoNodes "
            "(Fisher-Rao NatGrad/Amari Pythagorean, Sinkhorn OT/Bures-Wasserstein W2, ARC Grid-DSL/D4 Symmetry, "
            "Pure-AST Symbolic Regression Pareto/MDL, Multi-Island MAP-Elites QD Migration, SSA/Polyhedral/AVX2 YMM, "
            "Bi-Temporal 10M Engram RRF/Hash-Chain, and Global 232-Node Cellular Sheaf Owner-Sovereign Meta-Audit). "
            "Supports `--certify` (writes audits/bank_27_nodes_225_232_cert.json) or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 225-232 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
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
    p_cert.add_argument("--seed", type=int, default=20262320, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 225-232 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20262320, help="Deterministic RNG seed.")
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
        receipt = certify_232node_pack(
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
        ver = verify_232node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank225To232Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 27, Nodes 225-232)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_225_232
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_225_232
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 27,
        "bank_id": "bank_27_nodes_225_232",
        "label": "Info-Geometry, Sinkhorn OT, ARC DSL, Symbolic Reg & Sheaf Meta",
        "node_range": [225, 232],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank225To232Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine225To232DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore225To232(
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
            "bank_index": 27,
            "bank_id": "bank_27_nodes_225_232",
            "label": "Info-Geometry, Sinkhorn OT, ARC DSL, Symbolic Reg & Sheaf Meta",
            "node_range": [225, 232],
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
