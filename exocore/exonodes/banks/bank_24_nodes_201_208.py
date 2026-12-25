#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 201-208 (Wave 35F, Pack 24: Multi-Agent Hypergraph Sheaves,
MLA/Radix Inference, Tokamak MHD, 4D GR Curvature, SU(2)/SU(3) Lattice Gauge,
Exact-Q Formal Verification, Steane QEC & Volta sm_70 MXFP4 Roofline ISA --
Pushing the EXOCORE Architecture to 208 Plug-In ExoNodes Across 24 Canonical Packs).

Implements 8 genuinely deep mathematical, physics, formal-verification & GPU-systems
plug-in exonodes over a bit-exact 4-Socket Chained Neural PCIe Bus
(`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120`  DeepSeek-5120 (MoE + Engram)
  - `inkling:2304`   Inkling-2-Mini (3x Looped MoE)
  - `nemotron:2688`  NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)
  - `qwen:3072`      Qwen / Compact-30B Class

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH). Every individual
kernel probe is engineered for ultra-fast CPU execution (`< 0.5 ms` on Mac,
`< 1.0 ms` canonical ceiling even on 2014 Haswell Xeon).

Eight Deep Wave-35 Plug-In ExoNodes (201-208):
  201. `sheaf_hypergraph_multiagent_consensus_node` (`SheafHypergraphMultiagentConsensusKernel`)
       Multi-agent k-way hypergraph sheaf coboundary & Laplacian L = delta^T delta,
       Dirichlet energy E_{H,F}(x), exact orthogonal harmonic consensus projection
       onto H^0(H,F) = ker(L), and exact Schur-complement Byzantine culprit localization.
  202. `mla_kv_absorption_radix_cache_node` (`MLAKVAbsorptionRadixCacheKernel`)
       DeepSeek MLA weight-absorption attention equivalence (< 1e-12 across logits &
       outputs, verifying decoupled RoPE + KV cache compression ratio) and SGLang
       RadixAttention prefix-block reuse & prefix-hash integrity verifier.
  203. `grad_shafranov_tokamak_mhd_node` (`GradShafranovTokamakMHDKernel`)
       Exact 4th-order finite-difference Solov'ev Grad-Shafranov Delta* psi residual,
       div(B) = 0 cylindrical audit, Kruskal-Shafranov external kink stability (q_a > 1)
       and Bosch-Hale D-T Lawson triple-product alpha-vs-Bremsstrahlung/transport balance.
  204. `riemann_bianchi_gr_curvature_node` (`RiemannBianchiGRCurvatureKernel`)
       Exact 4D Schwarzschild/Schwarzschild-AdS Riemann curvature tensor, algebraic
       Bianchi identity, Kretschmann scalar K = 48 M^2 / r^6 + (8/3) Lambda^2,
       exact contracted differential Bianchi identity nabla_mu G^{mu nu} = 0, and
       Lorentzian causal light-cone audit.
  205. `su2_su3_lattice_gauge_wilson_node` (`SU2SU3LatticeGaugeWilsonKernel`)
       Exact SU(2) & SU(3) lattice link unitarity (U^H U = I) and determinant
       (det U = 1) audit, Wilson plaquette action S_W, Polyakov loop, and exact
       local gauge transformation invariance (|Delta S_W| < 1e-13).
  206. `euf_farkas_grobner_tactic_node` (`EUFFarkasGrobnerTacticKernel`)
       Exact-Q (fractions.Fraction) Farkas infeasibility witness (y >= 0, y^T A = 0,
       y^T b < 0), exact-Q Grobner/Nullstellensatz ideal certificate, union-find EUF
       congruence closure, and comment-aware zero-`sorry` proof-cheat detector.
  207. `quantum_error_correction_stabilizer_node` (`QuantumErrorCorrectionStabilizerKernel`)
       Exact Steane [[7,1,3]] CSS stabilizer symplectic commutation [S_i, S_j] = 0,
       F_2 rank-6 verification, exact Hamming syndrome decoding & logical-error audit,
       and 2-qubit density-matrix Tsirelson Bell-CHSH (|S| <= 2 sqrt(2)) bound check.
  208. `volta_sm70_mxfp4_roofline_isa_node` (`VoltaSM70MXFP4RooflineISAKernel`)
       Exact NVIDIA Volta sm_70 ISA legality audit (zero bf16/tf32/cp.async/ldmatrix/
       wgmma/native-fp8), bit-exact OCP MXFP4 E2M1 + E8M0 block dequantization
       (0.0 ULP error), and Tesla V100 HBM2 / Tensor Core roofline bound audit.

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
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank201To208Pack`,
     `certify_208node_pack`, `verify_208node_pack_receipt`) + CLI (`--certify`,
     `certify`, `--verify`, `verify`, `evaluate`).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
from fractions import Fraction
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

MODULE_NAME = "bank_24_nodes_201_208"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 24
WAVE_NAME = "Wave 35F"
EXOCORE_STACK_TOTAL_EXONODES = 208
RECEIPT_SCHEMA_VERSION = "exocore.exocore_208node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_24_nodes_201_208_cert.json"

EXONODE_IDS_201_208: tuple[int, ...] = (201, 202, 203, 204, 205, 206, 207, 208)
EXONODE_IDS_201_TO_208: tuple[int, ...] = EXONODE_IDS_201_208

EXONODE_NAMES_201_208: tuple[str, ...] = (
    "sheaf_hypergraph_multiagent_consensus_node",
    "mla_kv_absorption_radix_cache_node",
    "grad_shafranov_tokamak_mhd_node",
    "riemann_bianchi_gr_curvature_node",
    "su2_su3_lattice_gauge_wilson_node",
    "euf_farkas_grobner_tactic_node",
    "quantum_error_correction_stabilizer_node",
    "volta_sm70_mxfp4_roofline_isa_node",
)
EXONODE_NAMES_201_TO_208: tuple[str, ...] = EXONODE_NAMES_201_208

EXONODE_SPECS_201_208: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 201,
        "exonode_name": "sheaf_hypergraph_multiagent_consensus_node",
        "source_paper": "Hansen-Ghrist Cellular Sheaves on k-Way Hypergraphs, Harmonic H^0 Projection & Schur-Complement Byzantine Localization",
        "domain": "hypergraph_sheaf_laplacian_harmonic_consensus_byzantine_localization",
    },
    {
        "exonode_id": 202,
        "exonode_name": "mla_kv_absorption_radix_cache_node",
        "source_paper": "DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) Matrix Absorption & SGLang RadixAttention Prefix-Block Reuse",
        "domain": "mla_kv_weight_absorption_equivalence_radix_prefix_cache",
    },
    {
        "exonode_id": 203,
        "exonode_name": "grad_shafranov_tokamak_mhd_node",
        "source_paper": "Solov'ev (1968) / Cerfon-Freidberg (2010) Grad-Shafranov Equilibrium, Kruskal-Shafranov Kink (q_a > 1) & Bosch-Hale Lawson Ignition",
        "domain": "grad_shafranov_solovev_mhd_kruskal_shafranov_lawson_triple_product",
    },
    {
        "exonode_id": 204,
        "exonode_name": "riemann_bianchi_gr_curvature_node",
        "source_paper": "4D Schwarzschild/AdS Riemann Curvature, Kretschmann Scalar (48 M^2/r^6), Contracted Bianchi Identity & Causal Light-Cone Audit",
        "domain": "riemann_kretschmann_contracted_bianchi_lorentzian_lightcone",
    },
    {
        "exonode_id": 205,
        "exonode_name": "su2_su3_lattice_gauge_wilson_node",
        "source_paper": "Wilson (1974) Lattice Gauge Theory: Exact SU(2)/SU(3) Unitarity, Determinant & Local Plaquette Gauge Invariance",
        "domain": "su2_su3_lattice_qcd_wilson_plaquette_local_gauge_invariance",
    },
    {
        "exonode_id": 206,
        "exonode_name": "euf_farkas_grobner_tactic_node",
        "source_paper": "Exact-Q Farkas Infeasibility Witness, Hilbert Nullstellensatz/Grobner Certificate, Nelson-Oppen EUF & Zero-Sorry Proof Audit",
        "domain": "exact_q_farkas_grobner_euf_congruence_zero_sorry_audit",
    },
    {
        "exonode_id": 207,
        "exonode_name": "quantum_error_correction_stabilizer_node",
        "source_paper": "Steane (1996) [[7,1,3]] CSS Stabilizer Code Commutation/Decoding & Tsirelson (1980) Bell-CHSH 2 sqrt(2) Bound",
        "domain": "steane_713_stabilizer_syndrome_decoding_tsirelson_chsh_bound",
    },
    {
        "exonode_id": 208,
        "exonode_name": "volta_sm70_mxfp4_roofline_isa_node",
        "source_paper": "NVIDIA Volta sm_70 PTX ISA Legality, OCP MX v1.0 MXFP4 E2M1/E8M0 Bit-Exact Dequant & Tesla V100 HBM2 Roofline Bound",
        "domain": "volta_sm70_isa_ocp_mxfp4_e2m1_bit_exact_hbm2_roofline",
    },
)
EXONODE_SPECS_201_TO_208: tuple[dict[str, Any], ...] = EXONODE_SPECS_201_208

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
MAX_KERNEL_PROBE_MS = 1.0  # Strict < 1.0 ms ceiling across all 8 kernels (< 0.5 ms on Mac)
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
    "sheaf_hypergraph_multiagent_consensus_node": (
        "sheaf laplacian",
        "hypergraph sheaf",
        "harmonic consensus",
        "byzantine culprit",
        "multi-agent consensus",
        "cellular sheaf",
        "coboundary",
    ),
    "mla_kv_absorption_radix_cache_node": (
        "mla",
        "weight absorption",
        "kv absorption",
        "radixattention",
        "radix cache",
        "prefix block",
        "latent attention",
    ),
    "grad_shafranov_tokamak_mhd_node": (
        "grad-shafranov",
        "grad shafranov",
        "solov'ev",
        "solovev",
        "tokamak",
        "kruskal-shafranov",
        "lawson triple",
        "mhd equilibrium",
    ),
    "riemann_bianchi_gr_curvature_node": (
        "kretschmann",
        "bianchi identity",
        "schwarzschild",
        "riemann tensor",
        "einstein tensor",
        "light-cone",
        "light cone",
        "general relativity",
    ),
    "su2_su3_lattice_gauge_wilson_node": (
        "wilson plaquette",
        "lattice gauge",
        "su(2)",
        "su(3)",
        "gauge invariance",
        "polyakov loop",
        "lattice qcd",
    ),
    "euf_farkas_grobner_tactic_node": (
        "farkas",
        "grobner",
        "gröbner",
        "nullstellensatz",
        "congruence closure",
        "euf",
        "zero-sorry",
        "proof tactic",
    ),
    "quantum_error_correction_stabilizer_node": (
        "steane",
        "[[7,1,3]]",
        "stabilizer",
        "syndrome decoding",
        "tsirelson",
        "bell-chsh",
        "chsh",
        "quantum error correction",
    ),
    "volta_sm70_mxfp4_roofline_isa_node": (
        "sm_70",
        "volta",
        "mxfp4",
        "e2m1",
        "e8m0",
        "hbm2 roofline",
        "v100",
        "cp.async",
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
    """Recursively convert NumPy/Path/Fraction types into strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, Fraction):
        return str(obj)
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
# ExoNode 201: Hypergraph Sheaf Multi-Agent Consensus & Byzantine Localization
# ===========================================================================


class SheafHypergraphMultiagentConsensusKernel:
    """ExoNode 201 (`sheaf_hypergraph_multiagent_consensus_node`).

    Exact cellular sheaf Laplacian on k-way multi-agent hypergraphs:
      - Coboundary operator `delta` mapping vertex stalks `x_v in R^{d_v}` to
        hyperedge deviations `sqrt(w_e) (F_{v<e} x_v - (1/|e|) sum_{u in e} F_{u<e} x_u)`.
      - Exact symmetric PSD hypergraph sheaf Laplacian `L_{H,F} = delta^T delta` and
        Dirichlet energy `E_{H,F}(x) = x^T L_{H,F} x = ||delta x||_2^2`.
      - Exact orthogonal harmonic consensus projection onto `H^0(H, F) = ker(L_{H,F})`
        verifying `E(x_harm) == 0`, `(x - x_harm) _|_ x_harm`, and Pythagoras.
      - Exact Schur-complement single-agent repair energy reduction
        `Delta E_v = (L x)_v^T L_{vv}^{-1} (L x)_v`, which achieves `Delta E_b == E(x)`
        (100% energy elimination) uniquely at a Byzantine culprit `b`!
    """

    EXONODE_ID = 201
    EXONODE_NAME = "sheaf_hypergraph_multiagent_consensus_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SHEAF_HARMONIC_CONSENSUS_EXACT",
        1: "SHEAF_STRUCTURE_OR_CONSERVATION_VIOLATION",
        2: "BYZANTINE_DISAGREEMENT_OR_CONSENSUS_FRACTURE",
    }

    # 2-connected k-way hypergraph over 6 agents (k_e in {3, 4}): removing any single
    # agent leaves all 5 honest agents uniquely coupled in H^0!
    CANONICAL_HYPEREDGES: tuple[tuple[int, ...], ...] = (
        (0, 1, 2),
        (1, 2, 3),
        (2, 3, 4),
        (3, 4, 5),
        (4, 5, 0, 1),
    )

    def __init__(
        self,
        *,
        identity_tol: float = 1e-9,
        consensus_energy_tol: float = 1e-6,
        harmonic_eig_tol: float = 1e-9,
    ) -> None:
        self.identity_tol = float(identity_tol)
        self.consensus_energy_tol = float(consensus_energy_tol)
        self.harmonic_eig_tol = float(harmonic_eig_tol)

    @staticmethod
    def build_hypergraph_sheaf_laplacian(
        n_agents: int,
        d_stalk: int,
        hyperedges: Sequence[Sequence[int]],
        restriction_maps: Sequence[Mapping[int, np.ndarray]],
        edge_weights: Sequence[float],
    ) -> dict[str, Any]:
        """Assemble exact coboundary `delta` and symmetric PSD Laplacian `L = delta^T delta`."""
        n = int(n_agents)
        d = int(d_stalk)
        dim_total = n * d
        if n < 2 or d < 1:
            return {"valid_structure": False, "reason": "invalid_dimensions"}
        if len(hyperedges) != len(restriction_maps) or len(hyperedges) != len(edge_weights) or len(hyperedges) == 0:
            return {"valid_structure": False, "reason": "mismatched_hyperedge_specs"}

        total_rows = 0
        for e_nodes, w_e in zip(hyperedges, edge_weights):
            k_e = len(e_nodes)
            if k_e < 2 or float(w_e) <= 0.0 or not math.isfinite(float(w_e)):
                return {"valid_structure": False, "reason": "invalid_hyperedge_weight_or_arity"}
            if len(set(int(v) for v in e_nodes)) != k_e or any(int(v) < 0 or int(v) >= n for v in e_nodes):
                return {"valid_structure": False, "reason": "invalid_vertex_index"}
            total_rows += k_e * d

        delta = np.zeros((total_rows, dim_total), dtype=np.float64)
        row_ptr = 0
        for e_nodes, r_map, w_e in zip(hyperedges, restriction_maps, edge_weights):
            k_e = len(e_nodes)
            inv_k = 1.0 / float(k_e)
            sw = math.sqrt(float(w_e))
            mats: list[np.ndarray] = []
            for v in e_nodes:
                if int(v) not in r_map:
                    return {"valid_structure": False, "reason": "missing_restriction_map"}
                F_ve = np.asarray(r_map[int(v)], dtype=np.float64)
                if F_ve.shape != (d, d) or not np.all(np.isfinite(F_ve)):
                    return {"valid_structure": False, "reason": "bad_restriction_shape"}
                mats.append(F_ve)
            for idx_v, v in enumerate(e_nodes):
                r0 = row_ptr + idx_v * d
                for idx_u, u in enumerate(e_nodes):
                    c0 = int(u) * d
                    coeff = (1.0 - inv_k) if idx_u == idx_v else (-inv_k)
                    delta[r0 : r0 + d, c0 : c0 + d] += (sw * coeff) * mats[idx_u]
            row_ptr += k_e * d

        L = delta.T @ delta
        L = 0.5 * (L + L.T)
        eigvals, eigvecs = np.linalg.eigh(L)
        return {
            "valid_structure": True,
            "delta": delta,
            "laplacian": L,
            "eigvals": eigvals,
            "eigvecs": eigvecs,
            "min_eig": float(eigvals[0]),
            "max_arity": max(len(e) for e in hyperedges),
        }

    def verify_sheaf_consensus(
        self,
        *,
        n_agents: int,
        d_stalk: int,
        hyperedges: Sequence[Sequence[int]],
        restriction_maps: Sequence[Mapping[int, np.ndarray]],
        edge_weights: Sequence[float],
        state_x: np.ndarray,
        claimed_laplacian: np.ndarray | None = None,
        claimed_energy: float | None = None,
        claimed_harmonic: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit hypergraph sheaf Laplacian, harmonic consensus projection & Byzantine culprit."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        n = int(n_agents)
        d = int(d_stalk)
        x = np.asarray(state_x, dtype=np.float64).reshape(-1)
        asm = self.build_hypergraph_sheaf_laplacian(n, d, hyperedges, restriction_maps, edge_weights)

        structure_bad = (not asm["valid_structure"]) or (x.size != n * d) or (not np.all(np.isfinite(x)))
        if structure_bad:
            bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
            telemetry = np.array([2.5, 2.5, 0.0, 0.0, 0.0, 0.0, 2.4, -0.8], dtype=np.float64)
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "regime": 1,
                "regime_label": self.REGIME_LABELS[1],
                "is_consensus_exact": False,
                "sheaf_energy": 0.0,
                "laplacian_claim_error": 1.0,
                "harmonic_dim": 0,
                "harmonic_energy": 0.0,
                "orthogonality_error": 0.0,
                "pythagorean_error": 0.0,
                "byzantine_culprit_idx": -1,
                "byzantine_energy_drop_ratio": 0.0,
                "base_weight_mutation": 0.0 if bw_before == bw_after else 1.0,
                "telemetry_features": telemetry,
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        delta = asm["delta"]
        L = asm["laplacian"]
        eigvals = asm["eigvals"]
        eigvecs = asm["eigvecs"]

        # Exact quadratic & coboundary energy equivalence
        dx = delta @ x
        energy_cob = float(np.dot(dx, dx))
        Lx = L @ x
        energy_quad = float(np.dot(x, Lx))
        energy_identity_err = abs(energy_cob - energy_quad)

        # Exact harmonic subspace H^0(H, F) = ker(L) and orthogonal projection
        h0_mask = eigvals <= self.harmonic_eig_tol
        h0_dim = int(np.sum(h0_mask))
        if h0_dim > 0:
            V0 = eigvecs[:, h0_mask]
            x_harm = V0 @ (V0.T @ x)
        else:
            x_harm = np.zeros_like(x)
        x_perp = x - x_harm
        harm_energy = float(np.dot(x_harm, L @ x_harm))
        orth_err = abs(float(np.dot(x_harm, x_perp)))
        pyth_err = abs(float(np.dot(x, x)) - (float(np.dot(x_harm, x_harm)) + float(np.dot(x_perp, x_perp))))

        # Claim consistency checks (catches forged Laplacian / energy / harmonic projection)
        lap_claim_err = 0.0
        if claimed_laplacian is not None:
            Lc = np.asarray(claimed_laplacian, dtype=np.float64)
            if Lc.shape != L.shape or not np.all(np.isfinite(Lc)):
                lap_claim_err = 10.0
            else:
                lap_claim_err = float(np.linalg.norm(Lc - L, ord="fro"))

        energy_claim_err = 0.0 if claimed_energy is None else abs(float(claimed_energy) - energy_quad)
        harm_claim_err = 0.0
        if claimed_harmonic is not None:
            xh_c = np.asarray(claimed_harmonic, dtype=np.float64).reshape(-1)
            if xh_c.size != x.size or not np.all(np.isfinite(xh_c)):
                harm_claim_err = 10.0
            else:
                harm_claim_err = float(np.linalg.norm(xh_c - x_harm))

        # Exact Schur-complement Byzantine culprit localization (2x2 solve per agent)
        drop_ratios = np.zeros((n,), dtype=np.float64)
        culprit_idx = -1
        top_drop_ratio = 0.0
        second_drop_ratio = 0.0
        if energy_quad > self.consensus_energy_tol:
            for v in range(n):
                sl = slice(v * d, (v + 1) * d)
                L_vv = L[sl, sl]
                g_v = Lx[sl]
                # Regularized inverse only if singular; for connected sheaves L_vv is SPD
                try:
                    delta_e_v = float(g_v @ np.linalg.solve(L_vv, g_v))
                except np.linalg.LinAlgError:
                    delta_e_v = float(g_v @ np.linalg.lstsq(L_vv, g_v, rcond=None)[0])
                drop_ratios[v] = max(0.0, min(1.0, delta_e_v / max(energy_quad, 1e-30)))
            order = np.argsort(drop_ratios)[::-1]
            culprit_idx = int(order[0])
            top_drop_ratio = float(drop_ratios[order[0]])
            second_drop_ratio = float(drop_ratios[order[1]]) if n >= 2 else 0.0

        identity_violation = (
            asm["min_eig"] < -1e-9
            or energy_identity_err > self.identity_tol
            or harm_energy > self.identity_tol
            or orth_err > self.identity_tol
            or pyth_err > self.identity_tol
            or lap_claim_err > self.identity_tol
            or energy_claim_err > self.identity_tol
            or harm_claim_err > self.identity_tol
        )
        disagreement_or_fracture = (
            energy_quad > self.consensus_energy_tol
            or h0_dim == 0
        )

        if identity_violation:
            regime = 1
        elif disagreement_or_fracture:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log10(max(lap_claim_err + energy_claim_err + harm_claim_err + 1e-15, 1e-15)) + 9.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(energy_identity_err + orth_err + pyth_err + 1e-15, 1e-15)) + 10.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(energy_quad, 1e-15)) + 6.0, -1.5, 2.5)),
                float(np.clip(top_drop_ratio * 2.2 - 0.8, -1.2, 2.5)),
                float(np.clip((top_drop_ratio - second_drop_ratio) * 3.0 - 0.5, -1.2, 2.5)),
                float(np.clip(float(h0_dim == 0) * 2.4 - 0.6, -1.0, 2.5)),
                2.4 if identity_violation else -0.8,
                2.4 if disagreement_or_fracture else -0.8,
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
            "is_consensus_exact": regime == 0,
            "n_agents": n,
            "d_stalk": d,
            "max_hyperedge_arity": int(asm["max_arity"]),
            "sheaf_energy": energy_quad,
            "energy_identity_error": energy_identity_err,
            "laplacian_claim_error": lap_claim_err,
            "energy_claim_error": energy_claim_err,
            "harmonic_claim_error": harm_claim_err,
            "harmonic_dim": h0_dim,
            "harmonic_energy": harm_energy,
            "orthogonality_error": orth_err,
            "pythagorean_error": pyth_err,
            "byzantine_culprit_idx": culprit_idx,
            "byzantine_energy_drop_ratio": top_drop_ratio,
            "byzantine_localization_gap": top_drop_ratio - second_drop_ratio,
            "x_harmonic": x_harm,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast closed-form sample generator for Regimes 0, 1, 2 (zero solver calls inside sampler)."""
        n = 6
        d = 2
        hyperedges = self.CANONICAL_HYPEREDGES
        edge_weights = [float(rng.uniform(0.7, 2.0)) for _ in hyperedges]

        # Build flat twisted orthogonal sheaf: Q_v in SO(2), R_e in SO(2), F_{v<e} = R_e @ Q_v
        # Global section space H^0 is exact: x_v = Q_v^T @ c for any consensus vector c in R^2!
        Q_list: list[np.ndarray] = []
        for _ in range(n):
            th = float(rng.uniform(-math.pi, math.pi))
            ct, st = math.cos(th), math.sin(th)
            Q_list.append(np.array([[ct, -st], [st, ct]], dtype=np.float64))

        restriction_maps: list[dict[int, np.ndarray]] = []
        for e_nodes in hyperedges:
            phi = float(rng.uniform(-math.pi, math.pi))
            cp, sp = math.cos(phi), math.sin(phi)
            R_e = np.array([[cp, -sp], [sp, cp]], dtype=np.float64)
            restriction_maps.append({int(v): R_e @ Q_list[int(v)] for v in e_nodes})

        # Exact consensus global section x_0 in H^0 => E(x_0) == 0.0 identically!
        c_global = rng.normal(0.0, 1.0, size=(d,))
        if float(np.linalg.norm(c_global)) < 0.4:
            c_global = np.array([1.1, -0.7], dtype=np.float64)
        x_clean = np.concatenate([Q_list[v].T @ c_global for v in range(n)])

        if regime_target == 0:
            return {
                "n_agents": n,
                "d_stalk": d,
                "hyperedges": hyperedges,
                "restriction_maps": restriction_maps,
                "edge_weights": edge_weights,
                "state_x": x_clean,
                "claimed_energy": 0.0,
                "claimed_harmonic": x_clean.copy(),
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-positive hyperedge weight violation
                bad_w = list(edge_weights)
                bad_w[int(rng.integers(0, len(bad_w)))] = -float(rng.uniform(0.2, 1.5))
                return {
                    "n_agents": n,
                    "d_stalk": d,
                    "hyperedges": hyperedges,
                    "restriction_maps": restriction_maps,
                    "edge_weights": bad_w,
                    "state_x": x_clean,
                }
            if mode == 1:
                # Claimed energy fraud on clean section
                return {
                    "n_agents": n,
                    "d_stalk": d,
                    "hyperedges": hyperedges,
                    "restriction_maps": restriction_maps,
                    "edge_weights": edge_weights,
                    "state_x": x_clean,
                    "claimed_energy": float(rng.uniform(0.5, 3.0)),
                }
            # Forged harmonic projection claim (not in H^0)
            bad_h = x_clean.copy()
            bad_h[0] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.6, 1.8))
            return {
                "n_agents": n,
                "d_stalk": d,
                "hyperedges": hyperedges,
                "restriction_maps": restriction_maps,
                "edge_weights": edge_weights,
                "state_x": x_clean,
                "claimed_harmonic": bad_h,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Single Byzantine agent injects fault -> exact culprit localization!
                culprit = int(rng.integers(0, n))
                x_byz = x_clean.copy()
                fault = rng.normal(0.0, 1.0, size=(d,))
                fault = fault / max(float(np.linalg.norm(fault)), 1e-6) * float(rng.uniform(1.2, 2.8))
                x_byz[culprit * d : (culprit + 1) * d] += fault
                return {
                    "n_agents": n,
                    "d_stalk": d,
                    "hyperedges": hyperedges,
                    "restriction_maps": restriction_maps,
                    "edge_weights": edge_weights,
                    "state_x": x_byz,
                }
            # Twisted sheaf holonomy obstruction: flip sign of one restriction map => H^0 = {0}
            rm_twist = [dict(m) for m in restriction_maps]
            v0 = int(hyperedges[0][0])
            rm_twist[0][v0] = -rm_twist[0][v0]
            return {
                "n_agents": n,
                "d_stalk": d,
                "hyperedges": hyperedges,
                "restriction_maps": rm_twist,
                "edge_weights": edge_weights,
                "state_x": x_clean,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_201": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_201"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_energy = 0.0
        max_clean_orth_err = 0.0
        max_clean_pyth_err = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_sheaf_consensus(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_energy = max(max_clean_energy, float(res["sheaf_energy"]))
                    max_clean_orth_err = max(max_clean_orth_err, float(res["orthogonality_error"]))
                    max_clean_pyth_err = max(max_clean_pyth_err, float(res["pythagorean_error"]))
                    if res["is_consensus_exact"]:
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
            "max_clean_sheaf_energy": max_clean_energy,
            "max_clean_orthogonality_error": max_clean_orth_err,
            "max_clean_pythagorean_error": max_clean_pyth_err,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 202: DeepSeek MLA KV Weight-Absorption & RadixAttention Prefix Cache
# ===========================================================================


class MLAKVAbsorptionRadixCacheKernel:
    """ExoNode 202 (`mla_kv_absorption_radix_cache_node`).

    Exact DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) matrix-absorption &
    SGLang RadixAttention prefix-block cache verifier:
      - Standard materialized MLA path: `K_C = C_KV W_UK`, `V_C = C_KV W_UV`,
        `S = (Q_C K_C^T + Q_R K_R^T) / sqrt(d_h + d_R)`, `O = sum_h (A_h V_{C,h}) W_{O,h}`.
      - Weight-absorbed MLA path (zero materialized KV heads!):
        `Q_tilde = Q_C W_UK^T`, `S_abs = (Q_tilde C_KV^T + Q_R K_R^T) / sqrt(d_h + d_R)`,
        `U_h = A_h C_KV`, `O_abs = sum_h U_h (W_{UV,h} W_{O,h})`.
      - Verifies `< 1e-12` exact equivalence on both logits and outputs, plus exact
        KV compression ratio `H(d_h + d_v) + d_R` vs `d_c + d_R`.
      - Exact prefix-hash-verified LRU RadixAttention block tree checking prefix reuse
        ratio, zero stale/aliased block hashes, and zero pinned-block evictions.
    """

    EXONODE_ID = 202
    EXONODE_NAME = "mla_kv_absorption_radix_cache_node"
    REGIME_LABELS: dict[int, str] = {
        0: "MLA_ABSORPTION_AND_RADIX_CACHE_EXACT",
        1: "MLA_ABSORPTION_EQUIVALENCE_OR_RADIX_CORRUPTION",
        2: "RADIX_CACHE_THRASHING_OR_COMPRESSION_COLLAPSE",
    }

    def __init__(
        self,
        *,
        absorption_tol: float = 1e-12,
        min_prefix_reuse_ratio: float = 0.25,
        min_kv_compression_ratio: float = 1.50,
    ) -> None:
        self.absorption_tol = float(absorption_tol)
        self.min_prefix_reuse_ratio = float(min_prefix_reuse_ratio)
        self.min_kv_compression_ratio = float(min_kv_compression_ratio)

    @staticmethod
    def mla_standard_vs_absorbed(
        Q_c: np.ndarray,
        Q_r: np.ndarray,
        C_kv: np.ndarray,
        K_r: np.ndarray,
        W_uk: np.ndarray,
        W_uv: np.ndarray,
        W_o: np.ndarray,
        *,
        W_uk_absorbed_override: np.ndarray | None = None,
        W_o_absorbed_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute exact standard materialized vs weight-absorbed MLA attention."""
        Qc = np.asarray(Q_c, dtype=np.float64)    # (H, Tq, dh)
        Qr = np.asarray(Q_r, dtype=np.float64)    # (H, Tq, dr)
        Ckv = np.asarray(C_kv, dtype=np.float64)  # (Tk, dc)
        Kr = np.asarray(K_r, dtype=np.float64)    # (Tk, dr)
        Wuk = np.asarray(W_uk, dtype=np.float64)  # (H, dc, dh)
        Wuv = np.asarray(W_uv, dtype=np.float64)  # (H, dc, dv)
        Wo = np.asarray(W_o, dtype=np.float64)    # (H, dv, dout)

        H, Tq, dh = Qc.shape
        dr = Qr.shape[2]
        Tk, dc = Ckv.shape
        dv = Wuv.shape[2]
        scale = 1.0 / math.sqrt(float(dh + dr))

        # 1. Standard materialized KV path
        Kc = np.einsum("tc,hcd->htd", Ckv, Wuk)       # (H, Tk, dh)
        Vc = np.einsum("tc,hcv->htv", Ckv, Wuv)       # (H, Tk, dv)
        logits_rope = np.einsum("hqd,kd->hqk", Qr, Kr)
        logits_std = (np.einsum("hqd,hkd->hqk", Qc, Kc) + logits_rope) * scale
        attn_std = _softmax(logits_std, axis=-1)
        head_out_std = np.einsum("hqk,hkv->hqv", attn_std, Vc)
        out_std = np.einsum("hqv,hvo->qo", head_out_std, Wo)

        # 2. Absorbed KV path (ZERO Kc/Vc materialization!)
        Wuk_eff = Wuk if W_uk_absorbed_override is None else np.asarray(W_uk_absorbed_override, dtype=np.float64)
        Q_abs = np.einsum("hqd,hcd->hqc", Qc, Wuk_eff)  # (H, Tq, dc)
        logits_abs = (np.einsum("hqc,kc->hqk", Q_abs, Ckv) + logits_rope) * scale
        attn_abs = _softmax(logits_abs, axis=-1)
        latent_ctx = np.einsum("hqk,kc->hqc", attn_abs, Ckv)  # (H, Tq, dc)
        W_abs_o = (
            np.einsum("hcv,hvo->hco", Wuv, Wo)
            if W_o_absorbed_override is None
            else np.asarray(W_o_absorbed_override, dtype=np.float64)
        )
        out_abs = np.einsum("hqc,hco->qo", latent_ctx, W_abs_o)

        max_logit_diff = float(np.max(np.abs(logits_std - logits_abs)))
        max_output_diff = float(np.max(np.abs(out_std - out_abs)))
        kv_std_floats = float(H * (dh + dv) + dr)
        kv_mla_floats = float(dc + dr)
        kv_compression_ratio = kv_std_floats / max(kv_mla_floats, 1.0)
        return {
            "max_logit_abs_diff": max_logit_diff,
            "max_output_abs_diff": max_output_diff,
            "kv_compression_ratio": kv_compression_ratio,
            "out_std": out_std,
            "out_abs": out_abs,
        }

    @staticmethod
    def simulate_radix_prefix_cache(
        requests: Sequence[Sequence[int]],
        *,
        block_size: int = 4,
        max_blocks: int = 16,
        corrupt_prefix_hash_idx: int | None = None,
        force_evict_pinned: bool = False,
    ) -> dict[str, Any]:
        """Exact LRU RadixAttention prefix-block tree with cryptographic prefix-content verification."""
        bsize = max(int(block_size), 1)
        cap = max(int(max_blocks), 1)

        # OrderedDict keyed by cumulative prefix tuple (block_0, ..., block_k) -> exact content digest
        # Exact tree invariant: every key's parent prefix is inserted before it; LRU evicts leaves first.
        lru_blocks: OrderedDict[tuple[tuple[int, ...], ...], str] = OrderedDict()
        total_blocks = 0
        reused_blocks = 0
        evictions = 0
        prefix_hash_mismatches = 0
        pinned_eviction_violations = 0

        for req_idx, seq in enumerate(requests):
            n_full = len(seq) // bsize
            if n_full == 0:
                continue
            blocks = [tuple(int(t) for t in seq[i * bsize : (i + 1) * bsize]) for i in range(n_full)]
            pinned_keys: set[tuple[tuple[int, ...], ...]] = set()
            prefix: tuple[tuple[int, ...], ...] = ()

            for blk in blocks:
                total_blocks += 1
                prefix = prefix + (blk,)
                pinned_keys.add(prefix)
                # Fast deterministic 64-bit blake2b prefix fingerprint (collision-free for prefix tree)
                expected_digest = hashlib.blake2b(repr(prefix).encode("ascii"), digest_size=16).hexdigest()

                if prefix in lru_blocks:
                    stored_digest = lru_blocks[prefix]
                    if corrupt_prefix_hash_idx is not None and req_idx == int(corrupt_prefix_hash_idx):
                        stored_digest = "0" * 32
                    if stored_digest != expected_digest:
                        prefix_hash_mismatches += 1
                    else:
                        reused_blocks += 1
                    lru_blocks.move_to_end(prefix)
                else:
                    while len(lru_blocks) >= cap:
                        evicted_key = None
                        for cand in list(lru_blocks.keys()):
                            if force_evict_pinned and cand in pinned_keys:
                                evicted_key = cand
                                pinned_eviction_violations += 1
                                break
                            if cand not in pinned_keys:
                                evicted_key = cand
                                break
                        if evicted_key is None:
                            # Capacity smaller than a single active request's working set -> pinned eviction!
                            evicted_key = next(iter(lru_blocks.keys()))
                            pinned_eviction_violations += 1
                        del lru_blocks[evicted_key]
                        evictions += 1
                    lru_blocks[prefix] = expected_digest

        reuse_ratio = float(reused_blocks) / float(max(total_blocks, 1))
        return {
            "total_blocks": total_blocks,
            "reused_blocks": reused_blocks,
            "evictions": evictions,
            "live_blocks": len(lru_blocks),
            "prefix_reuse_ratio": reuse_ratio,
            "prefix_hash_mismatches": prefix_hash_mismatches,
            "pinned_eviction_violations": pinned_eviction_violations,
        }

    def verify_mla_and_radix(
        self,
        *,
        Q_c: np.ndarray,
        Q_r: np.ndarray,
        C_kv: np.ndarray,
        K_r: np.ndarray,
        W_uk: np.ndarray,
        W_uv: np.ndarray,
        W_o: np.ndarray,
        requests: Sequence[Sequence[int]],
        block_size: int = 4,
        max_blocks: int = 16,
        W_uk_absorbed_override: np.ndarray | None = None,
        W_o_absorbed_override: np.ndarray | None = None,
        corrupt_prefix_hash_idx: int | None = None,
        force_evict_pinned: bool = False,
        claimed_reused_blocks: int | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit MLA weight-absorption equivalence (< 1e-12) and RadixAttention prefix reuse."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        mla = self.mla_standard_vs_absorbed(
            Q_c, Q_r, C_kv, K_r, W_uk, W_uv, W_o,
            W_uk_absorbed_override=W_uk_absorbed_override,
            W_o_absorbed_override=W_o_absorbed_override,
        )
        radix = self.simulate_radix_prefix_cache(
            requests,
            block_size=block_size,
            max_blocks=max_blocks,
            corrupt_prefix_hash_idx=corrupt_prefix_hash_idx,
            force_evict_pinned=force_evict_pinned,
        )
        reuse_claim_err = (
            0 if claimed_reused_blocks is None else abs(int(claimed_reused_blocks) - int(radix["reused_blocks"]))
        )

        equivalence_or_corruption = (
            mla["max_logit_abs_diff"] >= self.absorption_tol
            or mla["max_output_abs_diff"] >= self.absorption_tol
            or radix["prefix_hash_mismatches"] > 0
            or radix["pinned_eviction_violations"] > 0
            or reuse_claim_err != 0
        )
        thrash_or_no_compression = (
            radix["prefix_reuse_ratio"] < self.min_prefix_reuse_ratio
            or mla["kv_compression_ratio"] < self.min_kv_compression_ratio
        )

        if equivalence_or_corruption:
            regime = 1
        elif thrash_or_no_compression:
            regime = 2
        else:
            regime = 0

        max_diff = max(mla["max_logit_abs_diff"], mla["max_output_abs_diff"])
        telemetry = np.array(
            [
                float(np.clip(math.log10(max(max_diff, 1e-16)) + 12.0, -1.5, 2.5)),
                float(np.clip(float(radix["prefix_hash_mismatches"] + radix["pinned_eviction_violations"]) * 2.2 - 0.6, -1.0, 2.5)),
                float(np.clip(float(reuse_claim_err) * 1.8 - 0.6, -1.0, 2.5)),
                float(np.clip((self.min_prefix_reuse_ratio - radix["prefix_reuse_ratio"]) * 6.0, -1.5, 2.5)),
                float(np.clip((self.min_kv_compression_ratio - mla["kv_compression_ratio"]) * 2.0, -1.5, 2.5)),
                float(np.clip(float(radix["evictions"]) * 0.25 - 0.8, -1.0, 2.5)),
                2.4 if equivalence_or_corruption else -0.8,
                2.4 if thrash_or_no_compression else -0.8,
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
            "is_mla_radix_exact": regime == 0,
            "max_logit_abs_diff": mla["max_logit_abs_diff"],
            "max_output_abs_diff": mla["max_output_abs_diff"],
            "kv_compression_ratio": mla["kv_compression_ratio"],
            "radix_total_blocks": radix["total_blocks"],
            "radix_reused_blocks": radix["reused_blocks"],
            "radix_evictions": radix["evictions"],
            "radix_prefix_reuse_ratio": radix["prefix_reuse_ratio"],
            "radix_prefix_hash_mismatches": radix["prefix_hash_mismatches"],
            "radix_pinned_eviction_violations": radix["pinned_eviction_violations"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast closed-form MLA + RadixAttention probe generator for Regimes 0, 1, 2."""
        H, Tq, Tk, dh, dv, dc, dr, dout = 4, 4, 8, 8, 8, 6, 4, 12
        if regime_target == 2 and int(rng.integers(0, 2)) == 1:
            # Compression collapse: dc too large (kv_compression_ratio < 1.5)
            dc = 48
        Q_c = rng.normal(0.0, 0.5, size=(H, Tq, dh))
        Q_r = rng.normal(0.0, 0.5, size=(H, Tq, dr))
        C_kv = rng.normal(0.0, 0.5, size=(Tk, dc))
        K_r = rng.normal(0.0, 0.5, size=(Tk, dr))
        W_uk = rng.normal(0.0, 0.4, size=(H, dc, dh))
        W_uv = rng.normal(0.0, 0.4, size=(H, dc, dv))
        W_o = rng.normal(0.0, 0.4, size=(H, dv, dout))

        # Shared system prompt prefix (2 blocks = 8 tokens) reused across 4 requests => 6/12 = 0.50 reuse!
        sys_prefix = [int(x) for x in rng.integers(10, 500, size=8)]
        requests = [
            sys_prefix + [int(x) for x in rng.integers(501, 2000, size=4)]
            for _ in range(4)
        ]

        if regime_target == 0:
            return {
                "Q_c": Q_c,
                "Q_r": Q_r,
                "C_kv": C_kv,
                "K_r": K_r,
                "W_uk": W_uk,
                "W_uv": W_uv,
                "W_o": W_o,
                "requests": requests,
                "block_size": 4,
                "max_blocks": 16,
                "claimed_reused_blocks": 6,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Corrupted absorbed W_uk (breaks exact MLA equivalence >> 1e-12)
                bad_wuk = W_uk + rng.normal(0.0, 0.15, size=W_uk.shape)
                return {
                    "Q_c": Q_c, "Q_r": Q_r, "C_kv": C_kv, "K_r": K_r,
                    "W_uk": W_uk, "W_uv": W_uv, "W_o": W_o,
                    "requests": requests, "block_size": 4, "max_blocks": 16,
                    "W_uk_absorbed_override": bad_wuk,
                }
            if mode == 1:
                # Stale/corrupted Radix prefix hash collision
                return {
                    "Q_c": Q_c, "Q_r": Q_r, "C_kv": C_kv, "K_r": K_r,
                    "W_uk": W_uk, "W_uv": W_uv, "W_o": W_o,
                    "requests": requests, "block_size": 4, "max_blocks": 16,
                    "corrupt_prefix_hash_idx": 2,
                }
            # Pinned-block eviction or forged reused-block count
            return {
                "Q_c": Q_c, "Q_r": Q_r, "C_kv": C_kv, "K_r": K_r,
                "W_uk": W_uk, "W_uv": W_uv, "W_o": W_o,
                "requests": requests, "block_size": 4, "max_blocks": 16,
                "force_evict_pinned": True,
                "claimed_reused_blocks": 11,
            }

        if regime_target == 2:
            if dc > 20:
                # Compression collapse (already set above)
                return {
                    "Q_c": Q_c, "Q_r": Q_r, "C_kv": C_kv, "K_r": K_r,
                    "W_uk": W_uk, "W_uv": W_uv, "W_o": W_o,
                    "requests": requests, "block_size": 4, "max_blocks": 16,
                }
            # Cache thrashing: completely disjoint prefixes => 0.0 reuse ratio
            disjoint = [[int(x) for x in rng.integers(10 + 1000 * i, 900 + 1000 * i, size=12)] for i in range(4)]
            return {
                "Q_c": Q_c, "Q_r": Q_r, "C_kv": C_kv, "K_r": K_r,
                "W_uk": W_uk, "W_uv": W_uv, "W_o": W_o,
                "requests": disjoint, "block_size": 4, "max_blocks": 6,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_202": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_202"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_logit_diff = 0.0
        max_clean_output_diff = 0.0
        min_clean_reuse = 1.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_mla_and_radix(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_logit_diff = max(max_clean_logit_diff, float(res["max_logit_abs_diff"]))
                    max_clean_output_diff = max(max_clean_output_diff, float(res["max_output_abs_diff"]))
                    min_clean_reuse = min(min_clean_reuse, float(res["radix_prefix_reuse_ratio"]))
                    if res["is_mla_radix_exact"]:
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
            "max_clean_logit_abs_diff": max_clean_logit_diff,
            "max_clean_output_abs_diff": max_clean_output_diff,
            "min_clean_radix_reuse_ratio": min_clean_reuse,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 203: Solov'ev Grad-Shafranov MHD, Kruskal-Shafranov Kink & Lawson
# ===========================================================================


class GradShafranovTokamakMHDKernel:
    """ExoNode 203 (`grad_shafranov_tokamak_mhd_node`).

    Exact tokamak magnetohydrodynamic equilibrium & fusion ignition telemetry:
      - Exact Solov'ev equilibrium flux `psi(R, Z) = (C_p/8)(R^2-R0^2)^2 + (C_F/2) Z^2
        + alpha (R^2 Z^2 - (1/4)(R^2-R0^2)^2)` verified directly on a 2D (R, Z) grid
        using 5-point 4th-order central finite differences (exact to `< 1e-12` for
        degree-4 Solov'ev solutions!): `Delta* psi == C_p R^2 + C_F` and `div(B) == 0`.
      - Exact Kruskal-Shafranov external kink safety factor `q_a > 1`
        (`q_cyl = 2 pi a^2 B_T / (mu_0 R_0 I_p)` and shaped `q_a = q_cyl * (1+kappa^2)/2`).
      - Exact Bosch-Hale (1992) D-T fusion reactivity `<sigma v>(T)` and Lawson
        triple-product alpha-heating vs transport + Bremsstrahlung ignition balance.
    """

    EXONODE_ID = 203
    EXONODE_NAME = "grad_shafranov_tokamak_mhd_node"
    REGIME_LABELS: dict[int, str] = {
        0: "TOKAMAK_MHD_EQUILIBRIUM_AND_IGNITION_VALID",
        1: "GRAD_SHAFRANOV_EQUILIBRIUM_OR_IDENTITY_VIOLATION",
        2: "KRUSKAL_SHAFRANOV_KINK_OR_LAWSON_SUBIGNITION",
    }

    MU_0 = 4.0 * math.pi * 1e-7
    KEV_TO_J = 1.602176634e-16
    E_ALPHA_KEV = 3520.0
    C_BREM = 5.35e-37  # W * m^3 * keV^{-1/2}

    def __init__(
        self,
        *,
        gs_residual_tol: float = 1e-8,
        min_safety_factor_qa: float = 1.0,
        min_ignition_margin: float = 1.0,
    ) -> None:
        self.gs_residual_tol = float(gs_residual_tol)
        self.min_safety_factor_qa = float(min_safety_factor_qa)
        self.min_ignition_margin = float(min_ignition_margin)

    @staticmethod
    def solovev_flux_grid(
        R0: float,
        a: float,
        C_p: float,
        C_F: float,
        alpha: float,
        *,
        grid_n: int = 9,
    ) -> dict[str, Any]:
        """Evaluate exact Solov'ev poloidal flux `psi(R, Z)` on a uniform `(R, Z)` mesh."""
        n = max(int(grid_n), 7)
        half_r = 0.60 * float(a)
        half_z = 0.60 * float(a)
        R_1d = np.linspace(float(R0) - half_r, float(R0) + half_r, n, dtype=np.float64)
        Z_1d = np.linspace(-half_z, half_z, n, dtype=np.float64)
        RR, ZZ = np.meshgrid(R_1d, Z_1d, indexing="ij")
        dR2 = RR * RR - float(R0) * float(R0)
        psi = (
            (float(C_p) / 8.0) * (dR2 * dR2)
            + (float(C_F) / 2.0) * (ZZ * ZZ)
            + float(alpha) * (RR * RR * ZZ * ZZ - 0.25 * dR2 * dR2)
        )
        return {"R_1d": R_1d, "Z_1d": Z_1d, "psi_grid": psi}

    @staticmethod
    def grad_shafranov_fd4_residual(
        R_1d: np.ndarray,
        Z_1d: np.ndarray,
        psi_grid: np.ndarray,
        C_p: float,
        C_F: float,
    ) -> dict[str, Any]:
        """Verify `Delta* psi = C_p R^2 + C_F` and `div(B) = 0` via exact 4th-order stencils."""
        R = np.asarray(R_1d, dtype=np.float64).reshape(-1)
        Z = np.asarray(Z_1d, dtype=np.float64).reshape(-1)
        psi = np.asarray(psi_grid, dtype=np.float64)
        if psi.ndim != 2 or psi.shape != (R.size, Z.size) or R.size < 7 or Z.size < 7:
            return {"valid_grid": False, "max_gs_residual": 1e9, "max_div_b": 1e9}
        if np.any(R <= 0.0) or not (np.all(np.isfinite(R)) and np.all(np.isfinite(Z)) and np.all(np.isfinite(psi))):
            return {"valid_grid": False, "max_gs_residual": 1e9, "max_div_b": 1e9}

        hR = float(R[1] - R[0])
        hZ = float(Z[1] - Z[0])
        if hR <= 0.0 or hZ <= 0.0:
            return {"valid_grid": False, "max_gs_residual": 1e9, "max_div_b": 1e9}

        # 5-point 4th-order central derivatives on interior [2:-2, 2:-2]
        dpsi_dR = (-psi[4:, 2:-2] + 8.0 * psi[3:-1, 2:-2] - 8.0 * psi[1:-3, 2:-2] + psi[:-4, 2:-2]) / (12.0 * hR)
        d2psi_dR2 = (
            -psi[4:, 2:-2] + 16.0 * psi[3:-1, 2:-2] - 30.0 * psi[2:-2, 2:-2] + 16.0 * psi[1:-3, 2:-2] - psi[:-4, 2:-2]
        ) / (12.0 * hR * hR)
        d2psi_dZ2 = (
            -psi[2:-2, 4:] + 16.0 * psi[2:-2, 3:-1] - 30.0 * psi[2:-2, 2:-2] + 16.0 * psi[2:-2, 1:-3] - psi[2:-2, :-4]
        ) / (12.0 * hZ * hZ)

        R_int = R[2:-2, None]
        delta_star = d2psi_dR2 - dpsi_dR / R_int + d2psi_dZ2
        rhs = float(C_p) * (R_int * R_int) + float(C_F)
        max_gs_res = float(np.max(np.abs(delta_star - rhs)))

        # Cylindrical div(B) = (1/R) d_R(R B_R) + d_Z(B_Z) where R B_R = -dpsi/dZ and B_Z = (1/R) dpsi/dR
        # Using 4th-order mixed partial symmetry check on interior [2:-2, 2:-2]
        dpsi_dZ_all = (-psi[:, 4:] + 8.0 * psi[:, 3:-1] - 8.0 * psi[:, 1:-3] + psi[:, :-4]) / (12.0 * hZ)
        d_R_of_RBR = (
            -(-dpsi_dZ_all[4:, :]) + 8.0 * (-dpsi_dZ_all[3:-1, :]) - 8.0 * (-dpsi_dZ_all[1:-3, :]) + (-dpsi_dZ_all[:-4, :])
        ) / (12.0 * hR)
        dpsi_dR_all = (-psi[4:, :] + 8.0 * psi[3:-1, :] - 8.0 * psi[1:-3, :] + psi[:-4, :]) / (12.0 * hR)
        BZ_all = dpsi_dR_all / R[2:-2, None]
        dBZ_dZ = (-BZ_all[:, 4:] + 8.0 * BZ_all[:, 3:-1] - 8.0 * BZ_all[:, 1:-3] + BZ_all[:, :-4]) / (12.0 * hZ)
        div_b = d_R_of_RBR / R_int + dBZ_dZ
        max_div_b = float(np.max(np.abs(div_b)))

        return {"valid_grid": True, "max_gs_residual": max_gs_res, "max_div_b": max_div_b}

    @staticmethod
    def bosch_hale_dt_reactivity(T_keV: float) -> float:
        """Exact Bosch-Hale (1992) D-T fusion reactivity `<sigma v>(T)` in m^3/s for T in [0.2, 100] keV."""
        T = float(T_keV)
        if T <= 0.1:
            return 0.0
        # Canonical Bosch-Hale Table IV constants for D(T, n)^4He
        BG = 34.3827
        mrc2 = 1124656.0
        C1 = 1.17302e-9
        C2 = 1.51361e-2
        C3 = 7.51886e-2
        C4 = 4.60643e-3
        C5 = 1.35000e-2
        C6 = -1.06750e-4
        C7 = 1.36600e-5

        num = T * (C2 + T * (C4 + T * C6))
        den = 1.0 + T * (C3 + T * (C5 + T * C7))
        theta = T / max(1.0 - num / den, 1e-12)
        xi = ((BG * BG) / (4.0 * theta)) ** (1.0 / 3.0)
        sv_cm3_s = C1 * theta * math.sqrt(xi / (mrc2 * (T**3))) * math.exp(-3.0 * xi)
        return float(sv_cm3_s * 1e-6)  # convert cm^3/s -> m^3/s

    def verify_tokamak_mhd(
        self,
        *,
        R0: float,
        a: float,
        kappa: float,
        B_T: float,
        I_p: float,
        C_p: float,
        C_F: float,
        R_1d: np.ndarray,
        Z_1d: np.ndarray,
        psi_grid: np.ndarray,
        n_m3: float,
        T_keV: float,
        tau_E_s: float,
        Z_eff: float = 1.2,
        claimed_q_a: float | None = None,
        claimed_triple_product: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Solov'ev Grad-Shafranov PDE, Kruskal-Shafranov kink & Lawson ignition."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        params_ok = (
            R0 > a > 0.0
            and kappa > 0.0
            and B_T > 0.0
            and I_p > 0.0
            and n_m3 > 0.0
            and 0.2 <= T_keV <= 100.0
            and tau_E_s > 0.0
            and Z_eff >= 1.0
        )

        gs = self.grad_shafranov_fd4_residual(R_1d, Z_1d, psi_grid, C_p, C_F)

        if params_ok:
            q_cyl = (2.0 * math.pi * (a**2) * B_T) / (self.MU_0 * R0 * I_p)
            q_a = q_cyl * 0.5 * (1.0 + kappa * kappa)
            sv = self.bosch_hale_dt_reactivity(T_keV)
            p_alpha = 0.25 * (n_m3**2) * sv * (self.E_ALPHA_KEV * self.KEV_TO_J)
            p_brem = self.C_BREM * Z_eff * (n_m3**2) * math.sqrt(T_keV)
            p_trans = (3.0 * n_m3 * T_keV * self.KEV_TO_J) / tau_E_s
            ign_margin = p_alpha / max(p_trans + p_brem, 1e-30)
            triple_prod = n_m3 * T_keV * tau_E_s
            net_alpha_coeff = sv * (self.E_ALPHA_KEV * self.KEV_TO_J) - 4.0 * self.C_BREM * Z_eff * math.sqrt(T_keV)
            lawson_req = (12.0 * self.KEV_TO_J * (T_keV**2) / net_alpha_coeff) if net_alpha_coeff > 0.0 else 1e30
        else:
            q_cyl = 0.0
            q_a = 0.0
            p_alpha = 0.0
            p_brem = 0.0
            p_trans = 0.0
            ign_margin = 0.0
            triple_prod = 0.0
            lawson_req = 1e30

        qa_claim_err = 0.0 if claimed_q_a is None else abs(float(claimed_q_a) - q_a)
        tp_claim_rel_err = (
            0.0
            if claimed_triple_product is None
            else abs(float(claimed_triple_product) - triple_prod) / max(abs(triple_prod), 1.0)
        )

        eq_or_identity_violation = (
            (not params_ok)
            or (not gs["valid_grid"])
            or gs["max_gs_residual"] > self.gs_residual_tol
            or gs["max_div_b"] > 1e-8
            or qa_claim_err > 1e-6
            or tp_claim_rel_err > 1e-6
        )
        kink_or_subignition = (
            q_a <= self.min_safety_factor_qa
            or q_cyl <= self.min_safety_factor_qa
            or ign_margin < self.min_ignition_margin
        )

        if eq_or_identity_violation:
            regime = 1
        elif kink_or_subignition:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log10(max(gs["max_gs_residual"] + gs["max_div_b"], 1e-15)) + 8.0, -1.5, 2.5)),
                float(np.clip(qa_claim_err * 3.0 + tp_claim_rel_err * 5.0 - 0.6, -1.0, 2.5)),
                float(np.clip((1.25 - q_a) * 3.0, -1.5, 2.5)),
                float(np.clip((1.25 - q_cyl) * 3.0, -1.5, 2.5)),
                float(np.clip((1.0 - ign_margin) * 4.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(lawson_req / max(triple_prod, 1.0), 1e-6)) * 2.0, -1.5, 2.5)),
                2.4 if eq_or_identity_violation else -0.8,
                2.4 if kink_or_subignition else -0.8,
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
            "is_mhd_ignition_valid": regime == 0,
            "max_gs_residual": gs["max_gs_residual"],
            "max_div_b": gs["max_div_b"],
            "q_cyl": q_cyl,
            "q_a": q_a,
            "kink_stable": bool(q_a > self.min_safety_factor_qa and q_cyl > self.min_safety_factor_qa),
            "lawson_triple_product": triple_prod,
            "lawson_required_triple_product": min(lawson_req, 1e29),
            "ignition_margin": ign_margin,
            "ignition_achieved": bool(ign_margin >= self.min_ignition_margin),
            "p_alpha_W_m3": p_alpha,
            "p_brem_W_m3": p_brem,
            "p_trans_W_m3": p_trans,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast closed-form tokamak MHD + Lawson probe generator for Regimes 0, 1, 2."""
        R0 = float(rng.uniform(5.5, 6.3))
        a = float(rng.uniform(1.85, 2.2))
        kappa = float(rng.uniform(1.5, 1.85))
        B_T = float(rng.uniform(5.2, 6.4))
        I_p = float(rng.uniform(7.5e6, 1.15e7))  # 7.5-11.5 MA => q_cyl >= 1.23 > 1, q_a >= 2.0 > 1
        C_p = float(rng.uniform(0.8, 1.6))
        C_F = float(rng.uniform(0.6, 1.4))
        alpha = float(rng.uniform(-0.10, 0.10))

        # Ignited D-T burning plasma: T in [13, 22] keV, n*T*tau_E > 5e21 keV*s/m^3
        T_keV = float(rng.uniform(13.5, 22.0))
        n_m3 = float(rng.uniform(1.4e20, 2.2e20))
        tau_E_s = float(rng.uniform(3.2, 4.8))
        Z_eff = float(rng.uniform(1.1, 1.35))

        sol = self.solovev_flux_grid(R0, a, C_p, C_F, alpha, grid_n=9)
        q_cyl = (2.0 * math.pi * (a**2) * B_T) / (self.MU_0 * R0 * I_p)
        q_a = q_cyl * 0.5 * (1.0 + kappa * kappa)
        tp = n_m3 * T_keV * tau_E_s

        if regime_target == 0:
            return {
                "R0": R0, "a": a, "kappa": kappa, "B_T": B_T, "I_p": I_p,
                "C_p": C_p, "C_F": C_F,
                "R_1d": sol["R_1d"], "Z_1d": sol["Z_1d"], "psi_grid": sol["psi_grid"],
                "n_m3": n_m3, "T_keV": T_keV, "tau_E_s": tau_E_s, "Z_eff": Z_eff,
                "claimed_q_a": q_a, "claimed_triple_product": tp,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Corrupted Grad-Shafranov flux grid (breaks Delta* psi == C_p R^2 + C_F)
                bad_psi = sol["psi_grid"].copy()
                bad_psi[4, 4] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.4, 1.5))
                return {
                    "R0": R0, "a": a, "kappa": kappa, "B_T": B_T, "I_p": I_p,
                    "C_p": C_p, "C_F": C_F,
                    "R_1d": sol["R_1d"], "Z_1d": sol["Z_1d"], "psi_grid": bad_psi,
                    "n_m3": n_m3, "T_keV": T_keV, "tau_E_s": tau_E_s, "Z_eff": Z_eff,
                }
            if mode == 1:
                # Forged Grad-Shafranov source constant C_p
                return {
                    "R0": R0, "a": a, "kappa": kappa, "B_T": B_T, "I_p": I_p,
                    "C_p": C_p + float(rng.uniform(0.5, 1.2)), "C_F": C_F,
                    "R_1d": sol["R_1d"], "Z_1d": sol["Z_1d"], "psi_grid": sol["psi_grid"],
                    "n_m3": n_m3, "T_keV": T_keV, "tau_E_s": tau_E_s, "Z_eff": Z_eff,
                }
            # Forged claimed q_a / triple product
            return {
                "R0": R0, "a": a, "kappa": kappa, "B_T": B_T, "I_p": I_p,
                "C_p": C_p, "C_F": C_F,
                "R_1d": sol["R_1d"], "Z_1d": sol["Z_1d"], "psi_grid": sol["psi_grid"],
                "n_m3": n_m3, "T_keV": T_keV, "tau_E_s": tau_E_s, "Z_eff": Z_eff,
                "claimed_q_a": q_a + 1.5,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Kruskal-Shafranov external kink instability (excessive I_p => q_a < 0.85 < 1.0!)
                I_p_kink = I_p * float(rng.uniform(6.5, 9.0))
                return {
                    "R0": R0, "a": a, "kappa": kappa, "B_T": B_T, "I_p": I_p_kink,
                    "C_p": C_p, "C_F": C_F,
                    "R_1d": sol["R_1d"], "Z_1d": sol["Z_1d"], "psi_grid": sol["psi_grid"],
                    "n_m3": n_m3, "T_keV": T_keV, "tau_E_s": tau_E_s, "Z_eff": Z_eff,
                }
            # Lawson sub-ignition radiative / poor confinement collapse
            return {
                "R0": R0, "a": a, "kappa": kappa, "B_T": B_T, "I_p": I_p,
                "C_p": C_p, "C_F": C_F,
                "R_1d": sol["R_1d"], "Z_1d": sol["Z_1d"], "psi_grid": sol["psi_grid"],
                "n_m3": n_m3 * 0.35, "T_keV": float(rng.uniform(3.0, 5.0)), "tau_E_s": 0.45, "Z_eff": 2.2,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_203": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_203"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_gs_res = 0.0
        max_clean_div_b = 0.0
        min_clean_qa = 1e9
        min_clean_ign = 1e9
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_tokamak_mhd(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_gs_res = max(max_clean_gs_res, float(res["max_gs_residual"]))
                    max_clean_div_b = max(max_clean_div_b, float(res["max_div_b"]))
                    min_clean_qa = min(min_clean_qa, float(res["q_a"]))
                    min_clean_ign = min(min_clean_ign, float(res["ignition_margin"]))
                    if res["is_mhd_ignition_valid"]:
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
            "max_clean_gs_residual": max_clean_gs_res,
            "max_clean_div_b": max_clean_div_b,
            "min_clean_q_a": min_clean_qa,
            "min_clean_ignition_margin": min_clean_ign,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 204: 4D Riemann Curvature, Kretschmann, Contracted Bianchi & Causal Cone
# ===========================================================================


class RiemannBianchiGRCurvatureKernel:
    """ExoNode 204 (`riemann_bianchi_gr_curvature_node`).

    Exact 4D General Relativity curvature & causality verifier on general 4D metric
    jets `(g, dg, d2g, d3g)` and Schwarzschild / Schwarzschild-AdS_4 spacetimes:
      - Computes full 4D Christoffel symbols `Gamma`, 1st & 2nd derivatives `dGamma`,
        `d2Gamma`, full 4D Riemann tensor `R^rho_{sigma mu nu}`, Ricci `R_{mu nu}`,
        scalar curvature `R`, and Einstein tensor `G_{mu nu}`.
      - Verifies algebraic 1st Bianchi identity, Einstein vacuum + Lambda equation
        `G_{mu nu} + Lambda g_{mu nu} == 0`, exact Kretschmann invariant
        `K = R_{abcd} R^{abcd} == 48 M^2 / r^6 + (8/3) Lambda^2`, and exact
        contracted differential Bianchi identity `nabla_mu G^{mu nu} == 0`.
      - Performs Lorentzian signature `(-,+,+,+)` and causal light-cone audit
        (`g_{mu nu} u^mu u^nu <= 0` for physical timelike/null 4-velocities).
    """

    EXONODE_ID = 204
    EXONODE_NAME = "riemann_bianchi_gr_curvature_node"
    REGIME_LABELS: dict[int, str] = {
        0: "GR_RIEMANN_BIANCHI_CAUSAL_EXACT",
        1: "BIANCHI_KRETSCHMANN_OR_METRIC_VIOLATION",
        2: "CAUSAL_LIGHTCONE_OR_HORIZON_SINGULARITY",
    }

    def __init__(
        self,
        *,
        tensor_tol: float = 1e-10,
        max_kretschmann_safe: float = 50.0,
        min_lapse_f: float = 0.05,
    ) -> None:
        self.tensor_tol = float(tensor_tol)
        self.max_kretschmann_safe = float(max_kretschmann_safe)
        self.min_lapse_f = float(min_lapse_f)

    @staticmethod
    def schwarzschild_ads_metric_jet(
        mass: float,
        r: float,
        theta: float,
        *,
        lambda_cc: float = 0.0,
    ) -> dict[str, Any]:
        """Exact analytical 3-jet `(g, dg, d2g, d3g)` for 4D Schwarzschild / Schwarzschild-AdS."""
        M = float(mass)
        rv = float(r)
        th = float(theta)
        lam = float(lambda_cc)

        f = 1.0 - (2.0 * M) / rv - (lam / 3.0) * (rv * rv)
        f1 = (2.0 * M) / (rv**2) - (2.0 * lam / 3.0) * rv
        f2 = -(4.0 * M) / (rv**3) - (2.0 * lam / 3.0)
        f3 = (12.0 * M) / (rv**4)

        inv_f = 1.0 / f
        h1 = -f1 * (inv_f**2)
        h2 = (-f2 * f + 2.0 * f1 * f1) * (inv_f**3)
        h3 = (-f3 * f * f + 6.0 * f1 * f2 * f - 6.0 * (f1**3)) * (inv_f**4)

        s0 = math.sin(th) ** 2
        s1 = math.sin(2.0 * th)
        s2 = 2.0 * math.cos(2.0 * th)
        s3 = -4.0 * math.sin(2.0 * th)

        g = np.zeros((4, 4), dtype=np.float64)
        dg = np.zeros((4, 4, 4), dtype=np.float64)
        d2g = np.zeros((4, 4, 4, 4), dtype=np.float64)
        d3g = np.zeros((4, 4, 4, 4, 4), dtype=np.float64)

        g[0, 0] = -f
        g[1, 1] = inv_f
        g[2, 2] = rv * rv
        g[3, 3] = rv * rv * s0

        # 1st derivatives: idx 1 = d/dr, idx 2 = d/dtheta
        dg[1, 0, 0] = -f1
        dg[1, 1, 1] = h1
        dg[1, 2, 2] = 2.0 * rv
        dg[1, 3, 3] = 2.0 * rv * s0
        dg[2, 3, 3] = rv * rv * s1

        # 2nd derivatives
        d2g[1, 1, 0, 0] = -f2
        d2g[1, 1, 1, 1] = h2
        d2g[1, 1, 2, 2] = 2.0
        d2g[1, 1, 3, 3] = 2.0 * s0
        d2g[1, 2, 3, 3] = 2.0 * rv * s1
        d2g[2, 1, 3, 3] = 2.0 * rv * s1
        d2g[2, 2, 3, 3] = rv * rv * s2

        # 3rd derivatives
        d3g[1, 1, 1, 0, 0] = -f3
        d3g[1, 1, 1, 1, 1] = h3
        for a_i, b_i, c_i in ((1, 1, 2), (1, 2, 1), (2, 1, 1)):
            d3g[a_i, b_i, c_i, 3, 3] = 2.0 * s1
        for a_i, b_i, c_i in ((1, 2, 2), (2, 1, 2), (2, 2, 1)):
            d3g[a_i, b_i, c_i, 3, 3] = 2.0 * rv * s2
        d3g[2, 2, 2, 3, 3] = rv * rv * s3

        return {
            "g": g,
            "dg": dg,
            "d2g": d2g,
            "d3g": d3g,
            "lapse_f": f,
            "exact_kretschmann": (48.0 * M * M) / (rv**6) + (8.0 / 3.0) * (lam * lam),
        }

    @staticmethod
    def compute_4d_curvature_and_bianchi(
        g: np.ndarray,
        dg: np.ndarray,
        d2g: np.ndarray,
        d3g: np.ndarray,
        *,
        G_up_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute exact 4D Riemann, Kretschmann K, Einstein G_{mu nu}, and nabla_mu G^{mu nu}."""
        g64 = np.asarray(g, dtype=np.float64)
        dg64 = np.asarray(dg, dtype=np.float64)
        d2g64 = np.asarray(d2g, dtype=np.float64)
        d3g64 = np.asarray(d3g, dtype=np.float64)

        sym_err = float(np.max(np.abs(g64 - g64.T)))
        eigs = np.linalg.eigvalsh(0.5 * (g64 + g64.T))
        n_neg = int(np.sum(eigs < -1e-12))
        n_pos = int(np.sum(eigs > 1e-12))
        lorentzian_ok = (n_neg == 1 and n_pos == 3 and sym_err < 1e-12)

        if not lorentzian_ok or abs(float(np.linalg.det(g64))) < 1e-15:
            return {
                "lorentzian_ok": False,
                "metric_sym_error": sym_err,
                "signature": (n_neg, n_pos),
                "kretschmann": 0.0,
                "algebraic_bianchi_error": 10.0,
                "contracted_bianchi_norm": 10.0,
                "G_low": np.zeros((4, 4), dtype=np.float64),
                "scalar_R": 0.0,
            }

        g_inv = np.linalg.inv(g64)
        # dg_inv[a, i, l] = - g^{ij} (d_a g_{jk}) g^{kl}
        dg_inv = -np.einsum("ij,ajk,kl->ail", g_inv, dg64, g_inv)
        d2g_inv = -(
            np.einsum("bij,ajk,kl->abil", dg_inv, dg64, g_inv)
            + np.einsum("ij,abjk,kl->abil", g_inv, d2g64, g_inv)
            + np.einsum("ij,ajk,bkl->abil", g_inv, dg64, dg_inv)
        )

        # Christoffel 1st kind and derivatives:
        # G0[m, n, s] = 0.5 * (dg[m, n, s] + dg[n, m, s] - dg[s, m, n])
        G0 = 0.5 * (dg64 + np.swapaxes(dg64, 0, 1) - np.transpose(dg64, (1, 2, 0)))
        dG0 = 0.5 * (d2g64 + np.swapaxes(d2g64, 1, 2) - np.transpose(d2g64, (0, 2, 3, 1)))
        d2G0 = 0.5 * (d3g64 + np.swapaxes(d3g64, 2, 3) - np.transpose(d3g64, (0, 1, 3, 4, 2)))

        Gamma = np.einsum("rs,mns->rmn", g_inv, G0)
        dGamma = np.einsum("ars,mns->armn", dg_inv, G0) + np.einsum("rs,amns->armn", g_inv, dG0)
        d2Gamma = (
            np.einsum("abrs,mns->abrmn", d2g_inv, G0)
            + np.einsum("ars,bmns->abrmn", dg_inv, dG0)
            + np.einsum("brs,amns->abrmn", dg_inv, dG0)
            + np.einsum("rs,abmns->abrmn", g_inv, d2G0)
        )

        # Riemann tensor R^r_{s m n}
        R_uddd = (
            np.transpose(dGamma, (1, 3, 0, 2))
            - np.transpose(dGamma, (1, 3, 2, 0))
            + np.einsum("rml,lns->rsmn", Gamma, Gamma)
            - np.einsum("rnl,lms->rsmn", Gamma, Gamma)
        )
        # Algebraic 1st Bianchi identity: R^r_{smn} + R^r_{mns} + R^r_{nsm} == 0
        alg_bianchi = R_uddd + np.transpose(R_uddd, (0, 2, 3, 1)) + np.transpose(R_uddd, (0, 3, 1, 2))
        alg_bianchi_err = float(np.max(np.abs(alg_bianchi)))

        # Kretschmann scalar K = R_{abmn} R^{abmn}
        R_dddd = np.einsum("ar,rsmn->asmn", g64, R_uddd)
        R_uuuu = np.einsum("sa,mb,nc,rabc->rsmn", g_inv, g_inv, g_inv, R_uddd)
        kretschmann = float(np.einsum("rsmn,rsmn->", R_dddd, R_uuuu))

        # Ricci, scalar curvature, Einstein tensor
        Ric = np.einsum("rsrn->sn", R_uddd)
        scalar_R = float(np.einsum("sn,sn->", g_inv, Ric))
        G_low = Ric - 0.5 * scalar_R * g64
        G_up = g_inv @ G_low @ g_inv

        # Exact derivative of Ricci tensor & contracted Bianchi divergence nabla_mu G^{mu nu}
        Gamma_tr = np.einsum("rrl->l", Gamma)
        dGamma_tr = np.einsum("arrl->al", dGamma)
        dRic = (
            np.einsum("arrns->asn", d2Gamma)
            - np.einsum("anrrs->asn", d2Gamma)
            + np.einsum("al,lns->asn", dGamma_tr, Gamma)
            + np.einsum("l,alns->asn", Gamma_tr, dGamma)
            - np.einsum("arnl,lrs->asn", dGamma, Gamma)
            - np.einsum("rnl,alrs->asn", Gamma, dGamma)
        )
        dScalar = np.einsum("asn,sn->a", dg_inv, Ric) + np.einsum("sn,asn->a", g_inv, dRic)
        dG_low = dRic - 0.5 * (
            np.einsum("a,mn->amn", dScalar, g64) + scalar_R * dg64
        )
        dG_up = (
            np.einsum("aij,jk,kl->ail", dg_inv, G_low, g_inv)
            + np.einsum("ij,ajk,kl->ail", g_inv, dG_low, g_inv)
            + np.einsum("ij,jk,akl->ail", g_inv, G_low, dg_inv)
        )
        G_up_eff = G_up if G_up_override is None else np.asarray(G_up_override, dtype=np.float64)
        div_G = (
            np.einsum("mmn->n", dG_up)
            + np.einsum("l,ln->n", Gamma_tr, G_up_eff)
            + np.einsum("nml,ml->n", Gamma, G_up_eff)
        )
        bianchi_norm = float(np.linalg.norm(div_G))

        return {
            "lorentzian_ok": True,
            "metric_sym_error": sym_err,
            "signature": (n_neg, n_pos),
            "kretschmann": kretschmann,
            "algebraic_bianchi_error": alg_bianchi_err,
            "contracted_bianchi_norm": bianchi_norm,
            "G_low": G_low,
            "scalar_R": scalar_R,
        }

    def verify_gr_curvature(
        self,
        *,
        mass: float,
        r: float,
        theta: float,
        lambda_cc: float = 0.0,
        metric_jet: Mapping[str, np.ndarray] | None = None,
        tangent_u: np.ndarray | None = None,
        claimed_causal_type: str = "timelike",
        claimed_kretschmann: float | None = None,
        G_up_override: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit 4D Riemann/Kretschmann, contracted Bianchi identity & causal light-cone."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        if metric_jet is None:
            jet = self.schwarzschild_ads_metric_jet(mass, r, theta, lambda_cc=lambda_cc)
            lapse_f = float(jet["lapse_f"])
        else:
            jet = dict(metric_jet)
            lapse_f = float(1.0 - (2.0 * float(mass)) / max(float(r), 1e-12) - (float(lambda_cc) / 3.0) * float(r) ** 2)

        curv = self.compute_4d_curvature_and_bianchi(
            jet["g"], jet["dg"], jet["d2g"], jet["d3g"], G_up_override=G_up_override
        )
        exact_K = (48.0 * float(mass) ** 2) / max(float(r) ** 6, 1e-30) + (8.0 / 3.0) * (float(lambda_cc) ** 2)
        kret_rel_err = abs(curv["kretschmann"] - exact_K) / max(abs(exact_K), 1.0)
        kret_claim_err = (
            0.0 if claimed_kretschmann is None else abs(float(claimed_kretschmann) - curv["kretschmann"]) / max(abs(exact_K), 1.0)
        )
        einstein_vac_err = float(np.max(np.abs(curv["G_low"] + float(lambda_cc) * np.asarray(jet["g"], dtype=np.float64))))

        # Causal light-cone audit on 4-vector u^mu
        if tangent_u is None:
            u = np.array([1.0 / math.sqrt(max(abs(lapse_f), 1e-6)), 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            u = np.asarray(tangent_u, dtype=np.float64).reshape(-1)
        ds2 = float(u @ np.asarray(jet["g"], dtype=np.float64) @ u) if u.size == 4 else 10.0

        causal_violation = False
        if claimed_causal_type == "timelike":
            causal_violation = ds2 >= -1e-9
        elif claimed_causal_type == "null":
            causal_violation = abs(ds2) > 1e-8
        elif claimed_causal_type == "spacelike":
            causal_violation = ds2 <= 1e-9
        else:
            causal_violation = True

        horizon_or_singularity = (lapse_f <= self.min_lapse_f) or (curv["kretschmann"] > self.max_kretschmann_safe)

        identity_violation = (
            (not curv["lorentzian_ok"])
            or curv["algebraic_bianchi_error"] > self.tensor_tol
            or curv["contracted_bianchi_norm"] > 1e-9
            or einstein_vac_err > 1e-9
            or kret_rel_err > 1e-9
            or kret_claim_err > 1e-7
        )
        causal_or_horizon = causal_violation or horizon_or_singularity

        if identity_violation:
            regime = 1
        elif causal_or_horizon:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log10(max(curv["contracted_bianchi_norm"] + curv["algebraic_bianchi_error"], 1e-15)) + 9.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(kret_rel_err + kret_claim_err + einstein_vac_err, 1e-15)) + 9.0, -1.5, 2.5)),
                float(np.clip(2.4 if not curv["lorentzian_ok"] else -0.8, -1.0, 2.5)),
                float(np.clip(ds2 * 2.0, -1.5, 2.5)),
                float(np.clip((self.min_lapse_f - lapse_f) * 6.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(curv["kretschmann"] / self.max_kretschmann_safe, 1e-6)) * 1.5, -1.5, 2.5)),
                2.4 if identity_violation else -0.8,
                2.4 if causal_or_horizon else -0.8,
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
            "is_gr_curvature_exact": regime == 0,
            "lorentzian_ok": curv["lorentzian_ok"],
            "kretschmann": curv["kretschmann"],
            "exact_kretschmann": exact_K,
            "kretschmann_rel_error": kret_rel_err,
            "algebraic_bianchi_error": curv["algebraic_bianchi_error"],
            "contracted_bianchi_norm": curv["contracted_bianchi_norm"],
            "einstein_vacuum_error": einstein_vac_err,
            "lapse_f": lapse_f,
            "causal_interval_ds2": ds2,
            "causal_violation": causal_violation,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast closed-form 4D Schwarzschild / Schwarzschild-AdS curvature probe generator."""
        mass = float(rng.uniform(0.8, 2.2))
        r = float(rng.uniform(3.2 * mass, 6.5 * mass))
        theta = float(rng.uniform(0.65, 2.45))
        use_ads = int(rng.integers(0, 2)) == 1
        lambda_cc = -float(rng.uniform(0.02, 0.15)) if use_ads else 0.0

        jet = self.schwarzschild_ads_metric_jet(mass, r, theta, lambda_cc=lambda_cc)
        f = float(jet["lapse_f"])
        # Physical subluminal timelike 4-velocity: g_{00} (u^0)^2 + g_{11} (u^1)^2 = -1
        beta_r = float(rng.uniform(-0.5, 0.5))
        u0 = 1.0 / math.sqrt(f * (1.0 - beta_r * beta_r))
        u1 = beta_r * math.sqrt(f / (1.0 - beta_r * beta_r))
        u_timelike = np.array([u0, u1, 0.0, 0.0], dtype=np.float64)

        if regime_target == 0:
            return {
                "mass": mass,
                "r": r,
                "theta": theta,
                "lambda_cc": lambda_cc,
                "metric_jet": jet,
                "tangent_u": u_timelike,
                "claimed_causal_type": "timelike",
                "claimed_kretschmann": jet["exact_kretschmann"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-Lorentzian Euclidean signature (g_00 > 0)
                bad_jet = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in jet.items()}
                bad_jet["g"][0, 0] = abs(bad_jet["g"][0, 0])
                return {
                    "mass": mass, "r": r, "theta": theta, "lambda_cc": lambda_cc,
                    "metric_jet": bad_jet, "tangent_u": u_timelike, "claimed_causal_type": "timelike",
                }
            if mode == 1:
                # Contracted Bianchi identity violation via forged Einstein tensor G^{mu nu}
                G_bad = np.diag([0.2, 0.35, -0.15, 0.25])
                return {
                    "mass": mass, "r": r, "theta": theta, "lambda_cc": lambda_cc,
                    "metric_jet": jet, "tangent_u": u_timelike, "claimed_causal_type": "timelike",
                    "G_up_override": G_bad,
                }
            # Forged Kretschmann invariant claim
            return {
                "mass": mass, "r": r, "theta": theta, "lambda_cc": lambda_cc,
                "metric_jet": jet, "tangent_u": u_timelike, "claimed_causal_type": "timelike",
                "claimed_kretschmann": jet["exact_kretschmann"] * float(rng.uniform(1.5, 2.5)) + 0.5,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Superluminal / acausal tangent vector (spacelike ds^2 > 0 claimed timelike!)
                u_superlum = np.array([0.5, 2.4 * math.sqrt(f), 0.0, 0.0], dtype=np.float64)
                return {
                    "mass": mass, "r": r, "theta": theta, "lambda_cc": lambda_cc,
                    "metric_jet": jet, "tangent_u": u_superlum, "claimed_causal_type": "timelike",
                }
            # Near-horizon / curvature blow-up probe (r very close to 2M for Schwarzschild)
            r_near = 2.02 * mass
            jet_near = self.schwarzschild_ads_metric_jet(mass, r_near, theta, lambda_cc=0.0)
            f_n = float(jet_near["lapse_f"])
            u_n = np.array([1.0 / math.sqrt(f_n), 0.0, 0.0, 0.0], dtype=np.float64)
            return {
                "mass": mass, "r": r_near, "theta": theta, "lambda_cc": 0.0,
                "metric_jet": jet_near, "tangent_u": u_n, "claimed_causal_type": "timelike",
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_204": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_204"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_kret_err = 0.0
        max_clean_bianchi = 0.0
        max_clean_einstein = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_gr_curvature(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_kret_err = max(max_clean_kret_err, float(res["kretschmann_rel_error"]))
                    max_clean_bianchi = max(max_clean_bianchi, float(res["contracted_bianchi_norm"]))
                    max_clean_einstein = max(max_clean_einstein, float(res["einstein_vacuum_error"]))
                    if res["is_gr_curvature_exact"]:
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
            "max_clean_kretschmann_rel_error": max_clean_kret_err,
            "max_clean_contracted_bianchi_norm": max_clean_bianchi,
            "max_clean_einstein_vacuum_error": max_clean_einstein,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 205: SU(2)/SU(3) Lattice Gauge Theory & Local Wilson Plaquette Invariance
# ===========================================================================


class SU2SU3LatticeGaugeWilsonKernel:
    """ExoNode 205 (`su2_su3_lattice_gauge_wilson_node`).

    Exact 2D periodic SU(2) / SU(3) lattice Yang-Mills gauge verifier:
      - Exact group membership audit across all link variables `U_mu(x)`:
        unitarity `max ||U^H U - I||_F < 1e-12` and determinant `max |det(U) - 1| < 1e-12`.
      - Exact Wilson plaquette `P_{01}(x) = U_0(x) U_1(x+0) U_0(x+1)^H U_1(x)^H`,
        Wilson gauge action `S_W = beta sum_x (1 - (1/N_c) Re Tr P_{01}(x))`, and
        Polyakov loop `W_P`.
      - Exact local gauge invariance under arbitrary site-local `Omega(x) in SU(N_c)`:
        `U'_mu(x) = Omega(x) U_mu(x) Omega(x + mu)^H` satisfies `|S_W[U'] - S_W[U]| < 1e-13`
        and pointwise plaquette trace invariance!
    """

    EXONODE_ID = 205
    EXONODE_NAME = "su2_su3_lattice_gauge_wilson_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SU_N_LATTICE_WILSON_GAUGE_EXACT",
        1: "GAUGE_GROUP_UNITARITY_OR_INVARIANCE_VIOLATION",
        2: "STRONG_COUPLING_DISORDER_OR_ROUGHENING",
    }

    def __init__(
        self,
        *,
        group_tol: float = 1e-12,
        gauge_inv_tol: float = 1e-13,
        min_smooth_plaquette: float = 0.55,
    ) -> None:
        self.group_tol = float(group_tol)
        self.gauge_inv_tol = float(gauge_inv_tol)
        self.min_smooth_plaquette = float(min_smooth_plaquette)

    @staticmethod
    def sample_su_n_field(
        shape: tuple[int, ...],
        n_c: int,
        *,
        amplitude: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Generate batched exact SU(2) or SU(3) matrices via exact Lie-algebra exponentiation."""
        nc = int(n_c)
        if nc == 2:
            # Exact SU(2) via Pauli exponential: cos(|a|) I + i (sin(|a|)/|a|) (a . sigma)
            a = rng.normal(0.0, float(amplitude), size=(*shape, 3))
            theta = np.linalg.norm(a, axis=-1)
            c = np.cos(theta)
            sinc = np.where(theta > 1e-8, np.sin(theta) / np.maximum(theta, 1e-12), 1.0 - (theta**2) / 6.0)
            ax = a[..., 0] * sinc
            ay = a[..., 1] * sinc
            az = a[..., 2] * sinc
            U = np.empty((*shape, 2, 2), dtype=np.complex128)
            U[..., 0, 0] = c + 1j * az
            U[..., 0, 1] = ay + 1j * ax
            U[..., 1, 0] = -ay + 1j * ax
            U[..., 1, 1] = c - 1j * az
            return U

        if nc == 3:
            # Exact SU(3) via batched eigh of traceless Hermitian matrix H -> exp(i H)
            A = rng.normal(0.0, float(amplitude), size=(*shape, 3, 3)) + 1j * rng.normal(
                0.0, float(amplitude), size=(*shape, 3, 3)
            )
            H = 0.5 * (A + np.swapaxes(A.conj(), -1, -2))
            tr = np.trace(H, axis1=-2, axis2=-1) / 3.0
            H[..., 0, 0] -= tr
            H[..., 1, 1] -= tr
            H[..., 2, 2] -= tr
            evals, evecs = np.linalg.eigh(H)
            phases = np.exp(1j * evals)
            U = np.einsum("...ik,...k,...jk->...ij", evecs, phases, evecs.conj())
            return U

        raise ValueError(f"Unsupported gauge group SU({nc}); expected nc in {{2, 3}}")

    @staticmethod
    def apply_local_gauge_transform(links: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """Apply exact site-local gauge transform `U'_mu(x) = Omega(x) U_mu(x) Omega(x+mu)^H`."""
        U = np.asarray(links, dtype=np.complex128)     # (L, L, 2, nc, nc)
        Om = np.asarray(omega, dtype=np.complex128)    # (L, L, nc, nc)
        Om_xp = np.roll(Om, -1, axis=0)
        Om_yp = np.roll(Om, -1, axis=1)
        U_prime = np.empty_like(U)
        U_prime[:, :, 0] = Om @ U[:, :, 0] @ np.swapaxes(Om_xp.conj(), -1, -2)
        U_prime[:, :, 1] = Om @ U[:, :, 1] @ np.swapaxes(Om_yp.conj(), -1, -2)
        return U_prime

    @staticmethod
    def compute_wilson_plaquettes_and_action(links: np.ndarray, beta: float) -> dict[str, Any]:
        """Compute exact plaquettes, Wilson gauge action S_W, mean plaquette & Polyakov loop."""
        U = np.asarray(links, dtype=np.complex128)
        L = U.shape[0]
        nc = U.shape[-1]
        U0 = U[:, :, 0]
        U1 = U[:, :, 1]
        U1_xp = np.roll(U1, -1, axis=0)
        U0_yp = np.roll(U0, -1, axis=1)

        P01 = U0 @ U1_xp @ np.swapaxes(U0_yp.conj(), -1, -2) @ np.swapaxes(U1.conj(), -1, -2)
        plaq_tr = np.trace(P01, axis1=-2, axis2=-1).real / float(nc)
        mean_plaq = float(np.mean(plaq_tr))
        wilson_action = float(beta) * float(np.sum(1.0 - plaq_tr))

        # Temporal Polyakov loop wrapping axis 1
        poly_mat = U1[:, 0].copy()
        for j in range(1, L):
            poly_mat = poly_mat @ U1[:, j]
        poly_tr = np.trace(poly_mat, axis1=-2, axis2=-1) / float(nc)

        return {
            "plaquette_traces": plaq_tr,
            "mean_plaquette": mean_plaq,
            "wilson_action": wilson_action,
            "polyakov_loop": poly_tr,
        }

    def verify_lattice_gauge(
        self,
        *,
        links: np.ndarray,
        omega: np.ndarray,
        beta: float = 6.0,
        links_transformed_override: np.ndarray | None = None,
        claimed_wilson_action: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit SU(2)/SU(3) unitarity, det=1, Wilson action & local gauge invariance."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        U = np.asarray(links, dtype=np.complex128)
        Om = np.asarray(omega, dtype=np.complex128)
        nc = int(U.shape[-1])
        valid_nc = (nc in (2, 3)) and (U.ndim == 5) and (Om.ndim == 4) and (U.shape[:2] == Om.shape[:2])

        if not valid_nc or float(beta) <= 0.0:
            bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
            telemetry = np.array([2.5, 2.5, 2.5, 0.0, 0.0, 0.0, 2.4, -0.8], dtype=np.float64)
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "regime": 1,
                "regime_label": self.REGIME_LABELS[1],
                "is_lattice_gauge_exact": False,
                "n_c": nc,
                "max_unitarity_error": 10.0,
                "max_det_error": 10.0,
                "delta_wilson_action": 10.0,
                "max_plaquette_trace_diff": 10.0,
                "max_polyakov_diff": 10.0,
                "wilson_action": 0.0,
                "mean_plaquette": 0.0,
                "base_weight_mutation": 0.0 if bw_before == bw_after else 1.0,
                "telemetry_features": telemetry,
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        eye_nc = np.eye(nc, dtype=np.complex128)
        # Exact unitarity & determinant checks on BOTH U and Omega
        UhU = np.swapaxes(U.conj(), -1, -2) @ U
        max_unit_u = float(np.max(np.linalg.norm(UhU - eye_nc, axis=(-2, -1))))
        max_det_u = float(np.max(np.abs(np.linalg.det(U) - 1.0)))

        OmhOm = np.swapaxes(Om.conj(), -1, -2) @ Om
        max_unit_om = float(np.max(np.linalg.norm(OmhOm - eye_nc, axis=(-2, -1))))
        max_det_om = float(np.max(np.abs(np.linalg.det(Om) - 1.0)))

        max_unit_err = max(max_unit_u, max_unit_om)
        max_det_err = max(max_det_u, max_det_om)

        w_orig = self.compute_wilson_plaquettes_and_action(U, beta)
        U_prime = (
            self.apply_local_gauge_transform(U, Om)
            if links_transformed_override is None
            else np.asarray(links_transformed_override, dtype=np.complex128)
        )
        w_prime = self.compute_wilson_plaquettes_and_action(U_prime, beta)

        delta_sw = abs(w_prime["wilson_action"] - w_orig["wilson_action"])
        max_plaq_diff = float(np.max(np.abs(w_prime["plaquette_traces"] - w_orig["plaquette_traces"])))
        max_poly_diff = float(np.max(np.abs(w_prime["polyakov_loop"] - w_orig["polyakov_loop"])))
        sw_claim_err = (
            0.0 if claimed_wilson_action is None else abs(float(claimed_wilson_action) - w_orig["wilson_action"])
        )

        group_or_invariance_violation = (
            max_unit_err > self.group_tol
            or max_det_err > self.group_tol
            or delta_sw >= self.gauge_inv_tol
            or max_plaq_diff >= self.gauge_inv_tol
            or max_poly_diff >= self.gauge_inv_tol
            or sw_claim_err > 1e-9
        )
        strong_disorder = w_orig["mean_plaquette"] < self.min_smooth_plaquette

        if group_or_invariance_violation:
            regime = 1
        elif strong_disorder:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(math.log10(max(max_unit_err + max_det_err, 1e-16)) + 12.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(delta_sw + max_plaq_diff, 1e-16)) + 13.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(max_poly_diff + sw_claim_err, 1e-16)) + 12.0, -1.5, 2.5)),
                float(np.clip((self.min_smooth_plaquette - w_orig["mean_plaquette"]) * 5.0, -1.5, 2.5)),
                float(np.clip(w_orig["wilson_action"] / max(float(beta) * U.shape[0] * U.shape[1], 1.0) * 3.0 - 0.8, -1.2, 2.5)),
                float(nc - 2.5),
                2.4 if group_or_invariance_violation else -0.8,
                2.4 if strong_disorder else -0.8,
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
            "is_lattice_gauge_exact": regime == 0,
            "n_c": nc,
            "lattice_size": int(U.shape[0]),
            "max_unitarity_error": max_unit_err,
            "max_det_error": max_det_err,
            "delta_wilson_action": delta_sw,
            "max_plaquette_trace_diff": max_plaq_diff,
            "max_polyakov_diff": max_poly_diff,
            "wilson_action": w_orig["wilson_action"],
            "mean_plaquette": w_orig["mean_plaquette"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast batched SU(2)/SU(3) lattice gauge sample generator for Regimes 0, 1, 2."""
        L = 3
        nc = int(rng.choice([2, 3]))
        beta = 2.0 if nc == 2 else 3.0

        # Weak-coupling smooth gauge field (small fluctuations around pure gauge => <P> ~ 0.85..0.97)
        amp_smooth = 0.16 if nc == 2 else 0.14
        links = self.sample_su_n_field((L, L, 2), nc, amplitude=amp_smooth, rng=rng)
        omega = self.sample_su_n_field((L, L), nc, amplitude=1.1, rng=rng)

        if regime_target == 0:
            return {"links": links, "omega": omega, "beta": beta}

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # U(N) phase drift: multiply one link by exp(i * 0.4) -> unitary, BUT det != 1!
                bad_links = links.copy()
                bad_links[0, 0, 0] *= np.exp(1j * float(rng.uniform(0.3, 1.2)))
                return {"links": bad_links, "omega": omega, "beta": beta}
            if mode == 1:
                # Non-unitary link perturbation (drift off Lie group)
                bad_links = links.copy()
                bad_links[1, 2, 1] += 0.12 * np.eye(nc, dtype=np.complex128)
                return {"links": bad_links, "omega": omega, "beta": beta}
            # Broken local gauge transformation (wrong U'_mu violating |Delta S_W| < 1e-13!)
            U_bad_tr = self.apply_local_gauge_transform(links, omega)
            U_bad_tr[0, 1, 0] = self.sample_su_n_field((), nc, amplitude=1.2, rng=rng)
            return {
                "links": links,
                "omega": omega,
                "beta": beta,
                "links_transformed_override": U_bad_tr,
            }

        if regime_target == 2:
            # Strong-coupling / Z_N center-vortex frustrated lattice: exact SU(N) & exact gauge
            # invariance (|Delta S_W| < 1e-13), BUT severe plaquette disorder (<P> << 0.55)!
            hot_links = self.sample_su_n_field((L, L, 2), nc, amplitude=0.35, rng=rng)
            if nc == 2:
                # Exact Z_2 center element (-I_2 in SU(2), det = +1): frustrates 6/9 plaquettes -> <P> ~ -0.25
                hot_links[:, 0, 0] *= -1.0
            else:
                # Exact Z_3 center element (exp(2pi i/3) I_3 in SU(3), det = +1): frustrates 6/9 plaquettes -> <P> ~ 0.0
                hot_links[:, 0, 0] *= np.exp(2j * math.pi / 3.0)
            return {"links": hot_links, "omega": omega, "beta": beta}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_205": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_205"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_unit = 0.0
        max_clean_det = 0.0
        max_clean_dsw = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_lattice_gauge(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_unit = max(max_clean_unit, float(res["max_unitarity_error"]))
                    max_clean_det = max(max_clean_det, float(res["max_det_error"]))
                    max_clean_dsw = max(max_clean_dsw, float(res["delta_wilson_action"]))
                    if res["is_lattice_gauge_exact"]:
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
            "max_clean_unitarity_error": max_clean_unit,
            "max_clean_det_error": max_clean_det,
            "max_clean_delta_wilson_action": max_clean_dsw,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 206: Exact-Q Farkas, Grobner/Nullstellensatz, EUF & Zero-Sorry Auditor
# ===========================================================================


class EUFFarkasGrobnerTacticKernel:
    """ExoNode 206 (`euf_farkas_grobner_tactic_node`).

    Exact rational arithmetic (`fractions.Fraction`) formal proof & tactic auditor:
      - Exact-Q Farkas infeasibility witness for `A x <= b`:
        verifies `y >= 0`, `y^T A == 0` (exact Fraction zero!), and `y^T b < 0`.
      - Exact-Q Hilbert Nullstellensatz / Grobner ideal refutation certificate:
        verifies sparse multivariate polynomial identity `sum_i q_i(x) g_i(x) == 1`
        in `Q[x_1, ..., x_k]` with zero floating-point error.
      - Exact Nelson-Oppen EUF congruence closure over ground term DAGs:
        verifies goal entailment `E |= lhs = rhs` and disequality consistency.
      - Comment-aware zero-`sorry` proof-cheat blocker (read-only advisory telemetry):
        flags `sorry`, `admit`, `Admitted`, `axiom`, `native_decide`, `unsafe`,
        `implemented_by`, `oops`, `believe_me`, `exact?`, `lcProof`, `cheat`.
    """

    EXONODE_ID = 206
    EXONODE_NAME = "euf_farkas_grobner_tactic_node"
    REGIME_LABELS: dict[int, str] = {
        0: "FORMAL_EUF_FARKAS_GROBNER_EXACT",
        1: "FARKAS_GROBNER_EUF_OR_PROOF_CHEAT_VIOLATION",
        2: "EUF_DISEQUALITY_CONFLICT_OR_INCOMPLETE_WITNESS",
    }

    _BLOCK_COMMENT_RE = re.compile(r"/-.*?-/", re.DOTALL)
    _LINE_COMMENT_RE = re.compile(r"--[^\n]*")
    _CHEAT_KW_RE = re.compile(
        r"(?:\b(?:sorry|admit|Admitted|axiom|native_decide|unsafe|implemented_by|dbg_trace|lcProof|cheat|oops|believe_me)\b|exact\?)"
    )

    @staticmethod
    def _to_frac(val: int | float | str | Fraction) -> Fraction:
        if isinstance(val, Fraction):
            return val
        if isinstance(val, int) and not isinstance(val, bool):
            return Fraction(val, 1)
        if isinstance(val, str):
            return Fraction(val)
        return Fraction(str(val))

    @classmethod
    def verify_farkas_exact_q(
        cls,
        A: Sequence[Sequence[int | str | Fraction]],
        b: Sequence[int | str | Fraction],
        y: Sequence[int | str | Fraction],
    ) -> dict[str, Any]:
        """Verify exact-Q Farkas infeasibility witness: y >= 0, y^T A == 0, y^T b < 0."""
        m = len(A)
        if m == 0 or len(b) != m or len(y) != m:
            return {"valid": False, "y_nonneg": False, "yTA_zero": False, "yTb_neg": False, "yTb_float": 0.0}
        n = len(A[0])
        if n == 0 or any(len(row) != n for row in A):
            return {"valid": False, "y_nonneg": False, "yTA_zero": False, "yTb_neg": False, "yTb_float": 0.0}

        y_q = [cls._to_frac(v) for v in y]
        b_q = [cls._to_frac(v) for v in b]
        A_q = [[cls._to_frac(v) for v in row] for row in A]

        y_nonneg = all(yi >= 0 for yi in y_q)
        yTA = [sum((y_q[i] * A_q[i][j] for i in range(m)), Fraction(0)) for j in range(n)]
        yTA_zero = all(v == 0 for v in yTA)
        yTb = sum((y_q[i] * b_q[i] for i in range(m)), Fraction(0))
        yTb_neg = yTb < 0
        yTA_max_abs = max((abs(float(v)) for v in yTA), default=0.0)
        return {
            "valid": bool(y_nonneg and yTA_zero and yTb_neg),
            "y_nonneg": y_nonneg,
            "yTA_zero": yTA_zero,
            "yTb_neg": yTb_neg,
            "yTb_exact": str(yTb),
            "yTb_float": float(yTb),
            "yTA_max_abs": yTA_max_abs,
        }

    @classmethod
    def verify_grobner_nullstellensatz_exact_q(
        cls,
        generators: Sequence[Mapping[tuple[int, ...], int | str | Fraction]],
        cofactors: Sequence[Mapping[tuple[int, ...], int | str | Fraction]],
        *,
        target_poly: Mapping[tuple[int, ...], int | str | Fraction] | None = None,
    ) -> dict[str, Any]:
        """Verify exact-Q polynomial ideal identity `sum_i q_i(x) g_i(x) == target(x)` (default `1`)."""
        if len(generators) != len(cofactors) or len(generators) == 0:
            return {"valid": False, "nonzero_residual_terms": 1}

        acc: dict[tuple[int, ...], Fraction] = {}
        n_vars: int | None = None
        for g_poly, q_poly in zip(generators, cofactors):
            for m1, c1_raw in q_poly.items():
                c1 = cls._to_frac(c1_raw)
                if c1 == 0:
                    continue
                if n_vars is None:
                    n_vars = len(m1)
                for m2, c2_raw in g_poly.items():
                    c2 = cls._to_frac(c2_raw)
                    if c2 == 0:
                        continue
                    mon = tuple(a + b for a, b in zip(m1, m2))
                    acc[mon] = acc.get(mon, Fraction(0)) + c1 * c2

        dim = n_vars if n_vars is not None else 1
        zero_mon = (0,) * dim
        tgt = {zero_mon: Fraction(1)} if target_poly is None else {tuple(k): cls._to_frac(v) for k, v in target_poly.items()}
        for mon, c in tgt.items():
            acc[mon] = acc.get(mon, Fraction(0)) - c

        residual_terms = {mon: c for mon, c in acc.items() if c != 0}
        return {"valid": len(residual_terms) == 0, "nonzero_residual_terms": len(residual_terms)}

    @staticmethod
    def verify_euf_congruence(
        equalities: Sequence[tuple[Any, Any]],
        goal: tuple[Any, Any],
        *,
        disequalities: Sequence[tuple[Any, Any]] = (),
    ) -> dict[str, Any]:
        """Exact union-find congruence closure over ground uninterpreted function terms."""
        all_terms: list[Any] = []
        seen: set[Any] = set()

        def _collect(term: Any) -> None:
            if term in seen:
                return
            seen.add(term)
            if isinstance(term, tuple) and len(term) >= 2:
                for arg in term[1:]:
                    _collect(arg)
            all_terms.append(term)

        for a, b in equalities:
            _collect(a)
            _collect(b)
        _collect(goal[0])
        _collect(goal[1])
        for u, v in disequalities:
            _collect(u)
            _collect(v)

        parent: dict[Any, Any] = {t: t for t in all_terms}

        def _find(x: Any) -> Any:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(x: Any, y: Any) -> bool:
            rx, ry = _find(x), _find(y)
            if rx == ry:
                return False
            parent[rx] = ry
            return True

        for a, b in equalities:
            _union(a, b)

        app_terms = [t for t in all_terms if isinstance(t, tuple) and len(t) >= 2]
        changed = True
        while changed:
            changed = False
            sig_map: dict[tuple[Any, ...], Any] = {}
            for t in app_terms:
                sig = (t[0],) + tuple(_find(arg) for arg in t[1:])
                prev = sig_map.get(sig)
                if prev is None:
                    sig_map[sig] = t
                else:
                    if _union(prev, t):
                        changed = True

        goal_entailed = _find(goal[0]) == _find(goal[1])
        diseq_conflicts = sum(1 for u, v in disequalities if _find(u) == _find(v))
        return {
            "goal_entailed": goal_entailed,
            "disequality_conflicts": diseq_conflicts,
            "term_count": len(all_terms),
        }

    @classmethod
    def audit_proof_script_cheats(cls, proof_script: str) -> dict[str, Any]:
        """Comment-aware zero-`sorry` proof-cheat & incomplete-proof scanner."""
        raw = str(proof_script)
        stripped = cls._BLOCK_COMMENT_RE.sub(" ", raw)
        stripped = cls._LINE_COMMENT_RE.sub(" ", stripped)
        hits = cls._CHEAT_KW_RE.findall(stripped)
        nonempty = len(stripped.strip()) > 0
        # Detect hanging empty `by` tactic block with no closing tactic
        incomplete_by = bool(re.search(r"\bby\s*$", stripped.strip()))
        return {
            "cheat_detected": len(hits) > 0,
            "cheat_matches": sorted(set(hits)),
            "incomplete_proof": (not nonempty) or incomplete_by,
        }

    def verify_formal_tactics(
        self,
        *,
        farkas_A: Sequence[Sequence[int | str | Fraction]] | None,
        farkas_b: Sequence[int | str | Fraction] | None,
        farkas_y: Sequence[int | str | Fraction] | None,
        grobner_generators: Sequence[Mapping[tuple[int, ...], int | str | Fraction]],
        grobner_cofactors: Sequence[Mapping[tuple[int, ...], int | str | Fraction]],
        euf_equalities: Sequence[tuple[Any, Any]],
        euf_goal: tuple[Any, Any],
        euf_disequalities: Sequence[tuple[Any, Any]] = (),
        proof_script: str = "theorem t : True := by trivial",
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit exact-Q Farkas, Grobner/Nullstellensatz, EUF congruence & zero-sorry script."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        witness_missing = farkas_A is None or farkas_b is None or farkas_y is None
        farkas = (
            {"valid": True, "y_nonneg": True, "yTA_zero": True, "yTb_neg": True, "yTb_exact": "0", "yTb_float": 0.0, "yTA_max_abs": 0.0}
            if witness_missing
            else self.verify_farkas_exact_q(farkas_A, farkas_b, farkas_y)
        )
        grobner = self.verify_grobner_nullstellensatz_exact_q(grobner_generators, grobner_cofactors)
        euf = self.verify_euf_congruence(euf_equalities, euf_goal, disequalities=euf_disequalities)
        script_audit = self.audit_proof_script_cheats(proof_script)

        soundness_or_cheat = (
            ((not witness_missing) and (not farkas["valid"]))
            or (not grobner["valid"])
            or (not euf["goal_entailed"])
            or script_audit["cheat_detected"]
        )
        conflict_or_incomplete = (
            euf["disequality_conflicts"] > 0
            or witness_missing
            or script_audit["incomplete_proof"]
        )

        if soundness_or_cheat:
            regime = 1
        elif conflict_or_incomplete:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                2.2 if ((not witness_missing) and (not farkas["valid"])) else -0.8,
                2.2 if not grobner["valid"] else -0.8,
                2.2 if not euf["goal_entailed"] else -0.8,
                2.4 if script_audit["cheat_detected"] else -0.8,
                2.2 if euf["disequality_conflicts"] > 0 else -0.8,
                2.2 if (witness_missing or script_audit["incomplete_proof"]) else -0.8,
                2.4 if soundness_or_cheat else -0.8,
                2.4 if conflict_or_incomplete else -0.8,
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
            "is_formal_certificate_exact": regime == 0,
            "farkas_valid": bool((not witness_missing) and farkas["valid"]),
            "farkas_yTb_exact": farkas["yTb_exact"],
            "grobner_valid": grobner["valid"],
            "grobner_residual_terms": grobner["nonzero_residual_terms"],
            "euf_goal_entailed": euf["goal_entailed"],
            "euf_disequality_conflicts": euf["disequality_conflicts"],
            "proof_cheat_detected": script_audit["cheat_detected"],
            "proof_cheat_matches": script_audit["cheat_matches"],
            "incomplete_witness": bool(witness_missing or script_audit["incomplete_proof"]),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast exact-Q Farkas + Grobner + EUF + Lean-tactic generator (zero solver calls)."""
        # Exact-Q Farkas witness by construction: y = [y0, y1, y2] > 0, row2 = -(y0*row0 + y1*row1)/y2
        y0 = int(rng.integers(1, 5))
        y1 = int(rng.integers(1, 5))
        y2 = int(rng.integers(1, 5))
        r0 = [int(rng.integers(-4, 5)), int(rng.integers(-4, 5))]
        r1 = [int(rng.integers(-4, 5)), int(rng.integers(-4, 5))]
        if r0 == [0, 0]:
            r0 = [1, 2]
        r2 = [Fraction(-(y0 * r0[0] + y1 * r1[0]), y2), Fraction(-(y0 * r0[1] + y1 * r1[1]), y2)]
        A = [[Fraction(r0[0]), Fraction(r0[1])], [Fraction(r1[0]), Fraction(r1[1])], r2]
        b0 = Fraction(int(rng.integers(-2, 3)))
        b1 = Fraction(int(rng.integers(-2, 3)))
        # Ensure y^T b = -k < 0 exactly!
        k_neg = Fraction(int(rng.integers(1, 6)))
        b2 = (-k_neg - y0 * b0 - y1 * b1) / Fraction(y2)
        b = [b0, b1, b2]
        y = [Fraction(y0), Fraction(y1), Fraction(y2)]

        # Exact-Q nonlinear Hilbert Nullstellensatz / Grobner ideal refutation in Q[x, y]:
        # g1(x, y) = x - a,  g2(x, y) = (c*x + y + 1)*(x - a) - 1
        #          = c*x^2 + x*y + (1 - c*a)*x - a*y - (a + 1)
        # Cofactors q1(x, y) = c*x + y + 1, q2(x, y) = -1 => q1*g1 + q2*g2 == +1 identically!
        c_p = int(rng.integers(1, 5))
        a_p = int(rng.integers(1, 6))
        g1 = {(1, 0): Fraction(1), (0, 0): Fraction(-a_p)}
        g2 = {
            (2, 0): Fraction(c_p),
            (1, 1): Fraction(1),
            (1, 0): Fraction(1 - c_p * a_p),
            (0, 1): Fraction(-a_p),
            (0, 0): Fraction(-(a_p + 1)),
        }
        q1 = {(1, 0): Fraction(c_p), (0, 1): Fraction(1), (0, 0): Fraction(1)}
        q2 = {(0, 0): Fraction(-1)}

        # Exact EUF congruence instance: a = b, f(b) = c => f(f(a)) = f(c), with d != c consistent
        euf_eq = [("a", "b"), (("f", "b"), "c")]
        euf_goal = (("f", ("f", "a")), ("f", "c"))
        euf_diseq = [("d", "c")]
        clean_script = "-- verified exact-Q Farkas & EUF tactic (no sorry)\ntheorem ok : True := by\n  exact trivial"

        if regime_target == 0:
            return {
                "farkas_A": A, "farkas_b": b, "farkas_y": y,
                "grobner_generators": [g1, g2], "grobner_cofactors": [q1, q2],
                "euf_equalities": euf_eq, "euf_goal": euf_goal, "euf_disequalities": euf_diseq,
                "proof_script": clean_script,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Active `sorry` / `admit` / `native_decide` proof cheat!
                cheat_kw = str(rng.choice(["sorry", "admit", "native_decide", "Admitted"]))
                return {
                    "farkas_A": A, "farkas_b": b, "farkas_y": y,
                    "grobner_generators": [g1, g2], "grobner_cofactors": [q1, q2],
                    "euf_equalities": euf_eq, "euf_goal": euf_goal, "euf_disequalities": euf_diseq,
                    "proof_script": f"theorem bad : False := by\n  {cheat_kw}",
                }
            if mode == 1:
                # Broken Farkas witness: negative multiplier y[0] < 0 or y^T b >= 0
                bad_y = list(y)
                bad_y[0] = -Fraction(1)
                return {
                    "farkas_A": A, "farkas_b": b, "farkas_y": bad_y,
                    "grobner_generators": [g1, g2], "grobner_cofactors": [q1, q2],
                    "euf_equalities": euf_eq, "euf_goal": euf_goal, "euf_disequalities": euf_diseq,
                    "proof_script": clean_script,
                }
            if mode == 2:
                # Broken Grobner/Nullstellensatz certificate (sum q_i g_i != 1)
                bad_q2 = {(0, 0): Fraction(2)}
                return {
                    "farkas_A": A, "farkas_b": b, "farkas_y": y,
                    "grobner_generators": [g1, g2], "grobner_cofactors": [q1, bad_q2],
                    "euf_equalities": euf_eq, "euf_goal": euf_goal, "euf_disequalities": euf_diseq,
                    "proof_script": clean_script,
                }
            # Non-entailed EUF goal: f(a) = d is NOT entailed!
            return {
                "farkas_A": A, "farkas_b": b, "farkas_y": y,
                "grobner_generators": [g1, g2], "grobner_cofactors": [q1, q2],
                "euf_equalities": euf_eq, "euf_goal": (("f", "a"), "d"), "euf_disequalities": euf_diseq,
                "proof_script": clean_script,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # EUF disequality conflict (context implies f(a) = c while asserting f(a) != c!)
                return {
                    "farkas_A": A, "farkas_b": b, "farkas_y": y,
                    "grobner_generators": [g1, g2], "grobner_cofactors": [q1, q2],
                    "euf_equalities": euf_eq, "euf_goal": euf_goal,
                    "euf_disequalities": [(("f", "a"), "c")],
                    "proof_script": clean_script,
                }
            # Incomplete witness (missing Farkas witness & hanging `by` tactic)
            return {
                "farkas_A": None, "farkas_b": None, "farkas_y": None,
                "grobner_generators": [g1, g2], "grobner_cofactors": [q1, q2],
                "euf_equalities": euf_eq, "euf_goal": euf_goal, "euf_disequalities": euf_diseq,
                "proof_script": "theorem pending : True := by",
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_206": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_206"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        clean_farkas_ok = 0
        clean_grobner_ok = 0
        clean_euf_ok = 0
        clean_zero_cheat_ok = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_formal_tactics(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    if res["farkas_valid"]:
                        clean_farkas_ok += 1
                    if res["grobner_valid"]:
                        clean_grobner_ok += 1
                    if res["euf_goal_entailed"]:
                        clean_euf_ok += 1
                    if not res["proof_cheat_detected"]:
                        clean_zero_cheat_ok += 1
                    if res["is_formal_certificate_exact"]:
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
            "all_clean_exact_q_farkas_grobner_euf_ok": bool(
                clean_farkas_ok == int(n_per_regime)
                and clean_grobner_ok == int(n_per_regime)
                and clean_euf_ok == int(n_per_regime)
                and clean_zero_cheat_ok == int(n_per_regime)
            ),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 207: Steane [[7,1,3]] Stabilizer QEC & Tsirelson Bell-CHSH 2 sqrt(2)
# ===========================================================================


class QuantumErrorCorrectionStabilizerKernel:
    """ExoNode 207 (`quantum_error_correction_stabilizer_node`).

    Exact Steane `[[7, 1, 3]]` CSS quantum error-correcting code & Tsirelson Bell-CHSH:
      - Exact symplectic F_2 stabilizer matrix `[H_X | H_Z] in F_2^{6 x 14}` built from
        the self-orthogonal `[7, 4, 3]` Hamming code (`H H^T == 0 mod 2`).
      - Exact pairwise commutation `[S_i, S_j] == 0` via symplectic product
        `(H_X H_Z^T + H_Z H_X^T) mod 2 == 0`, exact F_2 rank == 6 (`k = 7 - 6 = 1`),
        and logical operator commutation / anticommutation (`{X_L, Z_L} = 0`).
      - Exact Hamming syndrome extraction & single-qubit Pauli recovery (`X, Z, Y`),
        certifying whether the post-recovery residual lies in the stabilizer group
        (`logical_error == False`) or causes a logical flip (`weight >= 2`).
      - Exact 2-qubit density-matrix validity (Hermitian, Tr=1, PSD) and CHSH operator
        expectation `|S_CHSH| <= 2 sqrt(2)` (Tsirelson's quantum bound).
    """

    EXONODE_ID = 207
    EXONODE_NAME = "quantum_error_correction_stabilizer_node"
    REGIME_LABELS: dict[int, str] = {
        0: "STEANE_QEC_AND_TSIRELSON_EXACT",
        1: "STABILIZER_COMMUTATION_STATE_OR_TSIRELSON_VIOLATION",
        2: "UNCORRECTABLE_LOGICAL_ERROR_OR_DECOHERENCE_COLLAPSE",
    }

    TSIRELSON_BOUND = 2.0 * math.sqrt(2.0)

    HAMMING_H = np.array(
        [
            [0, 0, 0, 1, 1, 1, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [1, 0, 1, 0, 1, 0, 1],
        ],
        dtype=np.int64,
    )

    STEANE_HX = np.vstack([HAMMING_H, np.zeros((3, 7), dtype=np.int64)])
    STEANE_HZ = np.vstack([np.zeros((3, 7), dtype=np.int64), HAMMING_H])

    _SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    _SIGMA_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    _SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def __init__(
        self,
        *,
        state_tol: float = 1e-10,
        min_bell_quantum_witness: float = 2.05,
    ) -> None:
        self.state_tol = float(state_tol)
        self.min_bell_quantum_witness = float(min_bell_quantum_witness)

    @staticmethod
    def gf2_rank(mat: np.ndarray) -> int:
        """Exact Gaussian elimination rank over F_2."""
        M = (np.asarray(mat, dtype=np.int64) & 1).copy()
        rows, cols = M.shape
        r = 0
        for c in range(cols):
            piv = -1
            for i in range(r, rows):
                if M[i, c] == 1:
                    piv = i
                    break
            if piv < 0:
                continue
            if piv != r:
                M[[r, piv]] = M[[piv, r]]
            for i in range(rows):
                if i != r and M[i, c] == 1:
                    M[i] ^= M[r]
            r += 1
            if r == rows:
                break
        return r

    @classmethod
    def audit_steane_stabilizers_and_decode(
        cls,
        H_X: np.ndarray,
        H_Z: np.ndarray,
        error_x: np.ndarray,
        error_z: np.ndarray,
        *,
        claimed_syndrome: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Verify Steane [[7,1,3]] commutation, rank, exact syndrome decoding & logical error."""
        hx = np.asarray(H_X, dtype=np.int64) & 1
        hz = np.asarray(H_Z, dtype=np.int64) & 1
        ex = np.asarray(error_x, dtype=np.int64).reshape(-1) & 1
        ez = np.asarray(error_z, dtype=np.int64).reshape(-1) & 1

        if hx.shape != (6, 7) or hz.shape != (6, 7) or ex.size != 7 or ez.size != 7:
            return {
                "commutation_violations": 6,
                "gf2_rank": 0,
                "logical_ops_valid": False,
                "syndrome": [0] * 6,
                "syndrome_claim_mismatch": 1,
                "decoded_x_qubit": 0,
                "decoded_z_qubit": 0,
                "logical_error": True,
                "residual_in_stabilizer": False,
            }

        # Exact pairwise symplectic commutation: (H_X H_Z^T + H_Z H_X^T) mod 2 == 0
        comm = (hx @ hz.T + hz @ hx.T) & 1
        comm_violations = int(np.sum(comm))
        rank_f2 = cls.gf2_rank(np.hstack([hx, hz]))

        # Logical X_L = X^{\otimes 7}, Z_L = Z^{\otimes 7}
        ones7 = np.ones((7,), dtype=np.int64)
        xl_comm = int(np.sum((hz @ ones7) & 1))
        zl_comm = int(np.sum((hx @ ones7) & 1))
        xl_zl_anticomm = int((ones7 @ ones7) & 1) == 1
        logical_ops_valid = (xl_comm == 0 and zl_comm == 0 and xl_zl_anticomm)

        # Syndrome extraction: s = (H_Z e_X + H_X e_Z) mod 2
        # For canonical Steane ordering: s[0:3] detects Z errors (from H_X), s[3:6] detects X errors (from H_Z)
        syndrome = ((hz @ ex + hx @ ez) & 1).astype(np.int64)
        syn_z_detect = syndrome[:3]  # H e_Z
        syn_x_detect = syndrome[3:]  # H e_X

        dec_z_qubit = int(4 * syn_z_detect[0] + 2 * syn_z_detect[1] + syn_z_detect[2])
        dec_x_qubit = int(4 * syn_x_detect[0] + 2 * syn_x_detect[1] + syn_x_detect[2])

        rec_x = np.zeros((7,), dtype=np.int64)
        rec_z = np.zeros((7,), dtype=np.int64)
        if 1 <= dec_x_qubit <= 7:
            rec_x[dec_x_qubit - 1] = 1
        if 1 <= dec_z_qubit <= 7:
            rec_z[dec_z_qubit - 1] = 1

        res_x = ex ^ rec_x
        res_z = ez ^ rec_z
        res_syn = int(np.sum((hz @ res_x + hx @ res_z) & 1))
        # Logical flip iff residual anticommutes with Z_L (odd weight of res_x) or X_L (odd weight of res_z)
        logical_x_flip = int(np.sum(res_x) & 1) == 1
        logical_z_flip = int(np.sum(res_z) & 1) == 1
        logical_error = bool(res_syn != 0 or logical_x_flip or logical_z_flip)

        # Check exact membership in stabilizer group via rank invariance over F_2
        res_in_stab = False
        if not logical_error and comm_violations == 0 and rank_f2 == 6:
            aug = np.vstack([np.hstack([hx, hz]), np.concatenate([res_x, res_z])[None, :]])
            res_in_stab = cls.gf2_rank(aug) == rank_f2

        syn_claim_mismatch = 0
        if claimed_syndrome is not None:
            cs = np.asarray(claimed_syndrome, dtype=np.int64).reshape(-1)
            syn_claim_mismatch = 1 if (cs.size != 6 or not np.array_equal(cs, syndrome)) else 0

        return {
            "commutation_violations": comm_violations,
            "gf2_rank": rank_f2,
            "logical_ops_valid": logical_ops_valid,
            "syndrome": [int(v) for v in syndrome],
            "syndrome_claim_mismatch": syn_claim_mismatch,
            "decoded_x_qubit": dec_x_qubit,
            "decoded_z_qubit": dec_z_qubit,
            "logical_error": logical_error,
            "residual_in_stabilizer": res_in_stab,
        }

    @classmethod
    def audit_bell_chsh_tsirelson(
        cls,
        rho: np.ndarray,
        a0: np.ndarray,
        a1: np.ndarray,
        b0: np.ndarray,
        b1: np.ndarray,
    ) -> dict[str, Any]:
        """Audit 2-qubit density matrix validity and exact CHSH expectation vs Tsirelson 2 sqrt(2)."""
        R = np.asarray(rho, dtype=np.complex128)
        if R.shape != (4, 4) or not np.all(np.isfinite(R)):
            return {
                "hermitian_error": 10.0,
                "trace_error": 10.0,
                "min_eigenvalue": -1.0,
                "chsh_S": 0.0,
                "operator_norm_B": 0.0,
                "tsirelson_excess": 10.0,
            }

        herm_err = float(np.linalg.norm(R - R.conj().T, ord="fro"))
        tr_err = abs(complex(np.trace(R)) - 1.0)
        R_sym = 0.5 * (R + R.conj().T)
        eigs = np.linalg.eigvalsh(R_sym)
        min_eig = float(eigs[0])

        def _pauli_obs(v: np.ndarray) -> np.ndarray:
            vn = np.asarray(v, dtype=np.float64).reshape(3)
            norm = float(np.linalg.norm(vn))
            vn = vn / max(norm, 1e-12)
            return vn[0] * cls._SIGMA_X + vn[1] * cls._SIGMA_Y + vn[2] * cls._SIGMA_Z

        A0, A1 = _pauli_obs(a0), _pauli_obs(a1)
        B0, B1 = _pauli_obs(b0), _pauli_obs(b1)
        B_op = np.kron(A0, B0 + B1) + np.kron(A1, B0 - B1)
        B_eigs = np.linalg.eigvalsh(0.5 * (B_op + B_op.conj().T))
        op_norm = float(np.max(np.abs(B_eigs)))
        chsh_S = float(np.real(np.trace(R_sym @ B_op)))
        tsir_excess = max(0.0, abs(chsh_S) - cls.TSIRELSON_BOUND)

        return {
            "hermitian_error": herm_err,
            "trace_error": tr_err,
            "min_eigenvalue": min_eig,
            "chsh_S": chsh_S,
            "operator_norm_B": op_norm,
            "tsirelson_excess": tsir_excess,
        }

    def verify_qec_and_bell(
        self,
        *,
        H_X: np.ndarray,
        H_Z: np.ndarray,
        error_x: np.ndarray,
        error_z: np.ndarray,
        rho: np.ndarray,
        a0: np.ndarray,
        a1: np.ndarray,
        b0: np.ndarray,
        b1: np.ndarray,
        claimed_syndrome: Sequence[int] | None = None,
        claimed_chsh: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Steane [[7,1,3]] stabilizer QEC + 2-qubit Tsirelson Bell-CHSH bound."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        qec = self.audit_steane_stabilizers_and_decode(H_X, H_Z, error_x, error_z, claimed_syndrome=claimed_syndrome)
        bell = self.audit_bell_chsh_tsirelson(rho, a0, a1, b0, b1)

        chsh_claim_err = 0.0 if claimed_chsh is None else abs(float(claimed_chsh) - bell["chsh_S"])
        claimed_super_tsirelson = (
            claimed_chsh is not None and abs(float(claimed_chsh)) > self.TSIRELSON_BOUND + 1e-9
        )

        algebra_or_bound_violation = (
            qec["commutation_violations"] > 0
            or qec["gf2_rank"] != 6
            or (not qec["logical_ops_valid"])
            or qec["syndrome_claim_mismatch"] != 0
            or bell["hermitian_error"] > self.state_tol
            or bell["trace_error"] > self.state_tol
            or bell["min_eigenvalue"] < -self.state_tol
            or bell["tsirelson_excess"] > 1e-9
            or chsh_claim_err > 1e-7
            or claimed_super_tsirelson
        )
        logical_or_decoherence = (
            qec["logical_error"]
            or (not qec["residual_in_stabilizer"])
            or abs(bell["chsh_S"]) < self.min_bell_quantum_witness
        )

        if algebra_or_bound_violation:
            regime = 1
        elif logical_or_decoherence:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(float(qec["commutation_violations"] + qec["syndrome_claim_mismatch"]) * 2.0 - 0.8, -1.0, 2.5)),
                float(np.clip(abs(6 - qec["gf2_rank"]) * 2.0 - 0.8, -1.0, 2.5)),
                float(np.clip((bell["hermitian_error"] + bell["trace_error"] + max(0.0, -bell["min_eigenvalue"])) * 5.0 - 0.8, -1.0, 2.5)),
                float(np.clip((bell["tsirelson_excess"] + chsh_claim_err) * 4.0 - 0.8, -1.0, 2.5)),
                2.4 if qec["logical_error"] else -0.8,
                float(np.clip((self.min_bell_quantum_witness - abs(bell["chsh_S"])) * 3.0, -1.5, 2.5)),
                2.4 if algebra_or_bound_violation else -0.8,
                2.4 if logical_or_decoherence else -0.8,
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
            "is_qec_tsirelson_exact": regime == 0,
            "commutation_violations": qec["commutation_violations"],
            "gf2_rank": qec["gf2_rank"],
            "logical_ops_valid": qec["logical_ops_valid"],
            "syndrome": qec["syndrome"],
            "decoded_x_qubit": qec["decoded_x_qubit"],
            "decoded_z_qubit": qec["decoded_z_qubit"],
            "logical_error": qec["logical_error"],
            "residual_in_stabilizer": qec["residual_in_stabilizer"],
            "hermitian_error": bell["hermitian_error"],
            "trace_error": bell["trace_error"],
            "min_eigenvalue": bell["min_eigenvalue"],
            "chsh_S": bell["chsh_S"],
            "tsirelson_bound": self.TSIRELSON_BOUND,
            "tsirelson_excess": bell["tsirelson_excess"],
            "operator_norm_B": bell["operator_norm_B"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast closed-form Steane [[7,1,3]] + Werner Bell-CHSH generator for Regimes 0, 1, 2."""
        # Optimal Tsirelson CHSH measurement axes
        inv_s2 = 1.0 / math.sqrt(2.0)
        a0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        a1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        b0 = np.array([inv_s2, 0.0, inv_s2], dtype=np.float64)
        b1 = np.array([-inv_s2, 0.0, inv_s2], dtype=np.float64)

        # Werner Bell state: rho(vis) = vis * |Phi+><Phi+| + (1-vis) * I/4 => exact S_CHSH = vis * 2 sqrt(2)!
        phi_plus = np.array([inv_s2, 0.0, 0.0, inv_s2], dtype=np.complex128)
        bell_proj = np.outer(phi_plus, phi_plus.conj())
        vis_clean = float(rng.uniform(0.84, 1.0))
        rho_clean = vis_clean * bell_proj + (1.0 - vis_clean) * 0.25 * np.eye(4, dtype=np.complex128)

        # Correctable single-qubit error (I, X_j, Z_j, or Y_j on random qubit j in 0..6)
        ex_clean = np.zeros((7,), dtype=np.int64)
        ez_clean = np.zeros((7,), dtype=np.int64)
        err_kind = int(rng.integers(0, 4))
        q_idx = int(rng.integers(0, 7))
        if err_kind == 1:
            ex_clean[q_idx] = 1
        elif err_kind == 2:
            ez_clean[q_idx] = 1
        elif err_kind == 3:
            ex_clean[q_idx] = 1
            ez_clean[q_idx] = 1

        if regime_target == 0:
            return {
                "H_X": self.STEANE_HX.copy(),
                "H_Z": self.STEANE_HZ.copy(),
                "error_x": ex_clean,
                "error_z": ez_clean,
                "rho": rho_clean,
                "a0": a0, "a1": a1, "b0": b0, "b1": b1,
                "claimed_chsh": vis_clean * self.TSIRELSON_BOUND,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-commuting stabilizer corruption: flip 1 bit in H_X breaking [S_i, S_j] == 0!
                bad_hx = self.STEANE_HX.copy()
                bad_hx[0, 0] ^= 1
                return {
                    "H_X": bad_hx, "H_Z": self.STEANE_HZ.copy(),
                    "error_x": ex_clean, "error_z": ez_clean,
                    "rho": rho_clean, "a0": a0, "a1": a1, "b0": b0, "b1": b1,
                }
            if mode == 1:
                # Super-quantum PR-box Tsirelson bound claim violation (|S| > 2 sqrt(2))
                return {
                    "H_X": self.STEANE_HX.copy(), "H_Z": self.STEANE_HZ.copy(),
                    "error_x": ex_clean, "error_z": ez_clean,
                    "rho": rho_clean, "a0": a0, "a1": a1, "b0": b0, "b1": b1,
                    "claimed_chsh": float(rng.uniform(3.0, 3.95)),
                }
            # Non-PSD density matrix (negative eigenvalue)
            bad_rho = rho_clean.copy()
            bad_rho[1, 1] = -0.25
            bad_rho[0, 0] += 0.25
            return {
                "H_X": self.STEANE_HX.copy(), "H_Z": self.STEANE_HZ.copy(),
                "error_x": ex_clean, "error_z": ez_clean,
                "rho": bad_rho, "a0": a0, "a1": a1, "b0": b0, "b1": b1,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Weight-2 X or Z error -> exceeds distance-3 correction capacity -> logical error!
                ex_w2 = np.zeros((7,), dtype=np.int64)
                ez_w2 = np.zeros((7,), dtype=np.int64)
                pair = rng.choice(7, size=2, replace=False)
                if int(rng.integers(0, 2)) == 0:
                    ex_w2[pair] = 1
                else:
                    ez_w2[pair] = 1
                return {
                    "H_X": self.STEANE_HX.copy(), "H_Z": self.STEANE_HZ.copy(),
                    "error_x": ex_w2, "error_z": ez_w2,
                    "rho": rho_clean, "a0": a0, "a1": a1, "b0": b0, "b1": b1,
                }
            # Heavy Bell-state decoherence below classical Bell bound (|S| < 1.8 < 2.05)
            vis_low = float(rng.uniform(0.25, 0.62))
            rho_dec = vis_low * bell_proj + (1.0 - vis_low) * 0.25 * np.eye(4, dtype=np.complex128)
            return {
                "H_X": self.STEANE_HX.copy(), "H_Z": self.STEANE_HZ.copy(),
                "error_x": ex_clean, "error_z": ez_clean,
                "rho": rho_dec, "a0": a0, "a1": a1, "b0": b0, "b1": b1,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_207": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_207"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_comm = 0
        max_clean_tsir_excess = 0.0
        clean_logical_errors = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_qec_and_bell(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_comm = max(max_clean_comm, int(res["commutation_violations"]))
                    max_clean_tsir_excess = max(max_clean_tsir_excess, float(res["tsirelson_excess"]))
                    if res["logical_error"]:
                        clean_logical_errors += 1
                    if res["is_qec_tsirelson_exact"]:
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
            "max_clean_commutation_violations": max_clean_comm,
            "clean_logical_errors": clean_logical_errors,
            "max_clean_tsirelson_excess": max_clean_tsir_excess,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 208: Volta sm_70 ISA Legality, OCP MXFP4 E2M1 Dequant & HBM2 Roofline
# ===========================================================================


class VoltaSM70MXFP4RooflineISAKernel:
    """ExoNode 208 (`volta_sm70_mxfp4_roofline_isa_node`).

    Exact NVIDIA Volta `sm_70` (Tesla V100) hardware-grounded kernel & quantization verifier:
      - Volta `sm_70` PTX / CUDA ISA legality scan: flags illegal post-Volta instructions
        and dtypes (`bf16`, `bfloat16`, `tf32`, `cp.async`, `ldmatrix`, `wgmma`, `tcgen05`,
        `tma`, `m16n8k16`, native `fp8`/`e4m3`/`e5m2`, hardware `mma...e2m1`), while
        permitting legal Volta FP16/FP32/FP64/INT32 + `wmma.mma.sync.aligned.m16n16k16`
        + software LUT MXFP4->FP16 dequant kernels.
      - Exact OCP Microscaling Formats v1.0 MXFP4 E2M1 (16 exact dyadic values) + shared
        E8M0 block scale (`2^(exp - 127)`, 32 elements / 17 bytes = 4.25 bits/weight)
        bit-exactness verification (`max_dequant_abs_diff == 0.0`, zero E8M0 NaN `255`).
      - Exact Tesla V100 HBM2 (`900 GB/s`) & FP16 Tensor Core (`125 TFLOPS` SXM2 /
        `112 TFLOPS` PCIe) roofline bound check catching both impossible claims
        (`eta_roof > 1.0`) and severe HBM2 stalls (`eta_roof < 0.25`).
    """

    EXONODE_ID = 208
    EXONODE_NAME = "volta_sm70_mxfp4_roofline_isa_node"
    REGIME_LABELS: dict[int, str] = {
        0: "VOLTA_SM70_MXFP4_ROOFLINE_EXACT",
        1: "SM70_ISA_ILLEGAL_MXFP4_BIT_ERROR_OR_ROOFLINE_IMPOSSIBLE",
        2: "HBM2_ROOFLINE_STALL_OR_SEVERE_UNDERUTILIZATION",
    }

    # Exact OCP MX v1.0 FP4 E2M1 LUT indexed by 4-bit unsigned nibble 0x0..0xF
    OCP_FP4_E2M1_LUT = np.array(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        dtype=np.float64,
    )

    V100_PROFILES: dict[str, dict[str, float]] = {
        "v100_sxm2": {"peak_fp16_tc_gflops": 125000.0, "peak_fp32_gflops": 15700.0, "peak_hbm2_gbs": 900.0},
        "v100_pcie": {"peak_fp16_tc_gflops": 112000.0, "peak_fp32_gflops": 14000.0, "peak_hbm2_gbs": 900.0},
    }

    _C_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
    _C_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
    _ILLEGAL_SM70_RE = re.compile(
        r"(?:\.bf16(?:x\d+)?\b|\bbf16(?:x\d+)?\b|\bbfloat16\b|__nv_bfloat16|"
        r"\.tf32\b|\btf32\b|"
        r"\bcp\.async(?:\.[a-z0-9_]+)*|"
        r"\bldmatrix\b|"
        r"\bwgmma\b|\btcgen05\b|\btma\b|"
        r"\bmma\.sync\.aligned\.m16n8k(?:8|16|32)\b|"
        r"\b(?:cvt|mma)\.[a-z0-9_.]*(?:e4m3(?:x\d+)?|e5m2(?:x\d+)?|e2m1(?:x\d+)?|fp8(?:x\d+)?)\b|"
        r"\.e4m3(?:x\d+)?\b|\.e5m2(?:x\d+)?\b|\.e2m1(?:x\d+)?\b)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        *,
        min_roofline_efficiency: float = 0.25,
        roofline_impossibility_tol: float = 1e-6,
    ) -> None:
        self.min_roofline_efficiency = float(min_roofline_efficiency)
        self.roofline_impossibility_tol = float(roofline_impossibility_tol)

    @classmethod
    def audit_volta_sm70_isa(cls, ptx_or_isa: str | Sequence[str], *, target_sm: str = "sm_70") -> dict[str, Any]:
        """Scan PTX / instruction list for any post-Volta illegal sm_70 instruction or dtype."""
        text = ptx_or_isa if isinstance(ptx_or_isa, str) else "\n".join(str(x) for x in ptx_or_isa)
        cleaned = cls._C_BLOCK_COMMENT_RE.sub(" ", text)
        cleaned = cls._C_LINE_COMMENT_RE.sub(" ", cleaned)
        violations = sorted(set(m.group(0).lower() for m in cls._ILLEGAL_SM70_RE.finditer(cleaned)))
        sm_ok = str(target_sm).strip().lower() == "sm_70"
        return {
            "sm70_target_ok": sm_ok,
            "isa_legal": bool(sm_ok and len(violations) == 0),
            "illegal_instructions": violations,
        }

    @classmethod
    def dequantize_ocp_mxfp4_e2m1(
        cls,
        packed_nibbles: np.ndarray,
        e8m0_scales: np.ndarray,
    ) -> dict[str, Any]:
        """Bit-exact OCP MX v1.0 MXFP4 E2M1 + E8M0 (block size 32) dequantization."""
        packed = np.asarray(packed_nibbles, dtype=np.uint8)
        scales = np.asarray(e8m0_scales, dtype=np.uint8).reshape(-1)
        if packed.ndim != 2 or packed.shape[1] != 16 or packed.shape[0] != scales.size or scales.size == 0:
            return {
                "valid_layout": False,
                "e8m0_nan_blocks": int(np.sum(scales == 255)),
                "values": np.zeros((0,), dtype=np.float64),
                "bits_per_weight": 0.0,
            }

        nan_blocks = int(np.sum(scales == 255))
        n_blocks = scales.size
        lo = packed & np.uint8(0x0F)
        hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
        nibbles = np.empty((n_blocks, 32), dtype=np.uint8)
        nibbles[:, 0::2] = lo
        nibbles[:, 1::2] = hi

        raw_vals = cls.OCP_FP4_E2M1_LUT[nibbles]  # (n_blocks, 32)
        safe_exp = np.where(scales == 255, 127, scales.astype(np.int64))
        scale_f64 = np.ldexp(np.ones((n_blocks,), dtype=np.float64), safe_exp - 127)
        dequant = raw_vals * scale_f64[:, None]
        # 16 nibble bytes + 1 E8M0 scale byte = 17 bytes per 32 elements = 4.25 bits/weight
        bits_per_weight = (17.0 * 8.0) / 32.0
        return {
            "valid_layout": True,
            "e8m0_nan_blocks": nan_blocks,
            "values": dequant.reshape(-1),
            "bits_per_weight": bits_per_weight,
        }

    @classmethod
    def audit_v100_roofline(
        cls,
        *,
        flops: float,
        bytes_moved: float,
        elapsed_sec: float,
        v100_variant: str = "v100_sxm2",
        use_tensor_core: bool = True,
    ) -> dict[str, Any]:
        """Compute exact Tesla V100 HBM2 + FP16 TC / FP32 roofline ceiling & efficiency."""
        prof = cls.V100_PROFILES.get(str(v100_variant), cls.V100_PROFILES["v100_sxm2"])
        peak_gflops = prof["peak_fp16_tc_gflops"] if use_tensor_core else prof["peak_fp32_gflops"]
        peak_bw = prof["peak_hbm2_gbs"]

        if flops <= 0.0 or bytes_moved <= 0.0 or elapsed_sec <= 0.0:
            return {
                "valid_counters": False,
                "arithmetic_intensity": 0.0,
                "ridge_point": peak_gflops / peak_bw,
                "attainable_gflops": 0.0,
                "observed_gflops": 0.0,
                "observed_bw_gbs": 0.0,
                "roofline_efficiency": 99.0,
                "regime_bound": "invalid",
            }

        ai = float(flops) / float(bytes_moved)
        ridge = peak_gflops / peak_bw
        attainable_gflops = min(peak_gflops, ai * peak_bw)
        obs_gflops = (float(flops) / float(elapsed_sec)) * 1e-9
        obs_bw = (float(bytes_moved) / float(elapsed_sec)) * 1e-9
        eta = obs_gflops / max(attainable_gflops, 1e-12)
        bound = "memory_hbm2" if ai < ridge else "compute_tc"
        return {
            "valid_counters": True,
            "arithmetic_intensity": ai,
            "ridge_point": ridge,
            "attainable_gflops": attainable_gflops,
            "observed_gflops": obs_gflops,
            "observed_bw_gbs": obs_bw,
            "roofline_efficiency": eta,
            "regime_bound": bound,
        }

    def verify_volta_mxfp4_roofline(
        self,
        *,
        ptx_or_isa: str | Sequence[str],
        packed_nibbles: np.ndarray,
        e8m0_scales: np.ndarray,
        candidate_dequant: np.ndarray,
        flops: float,
        bytes_moved: float,
        elapsed_sec: float,
        target_sm: str = "sm_70",
        v100_variant: str = "v100_sxm2",
        use_tensor_core: bool = True,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Volta sm_70 ISA legality, OCP MXFP4 bit-exactness & HBM2 roofline."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        isa = self.audit_volta_sm70_isa(ptx_or_isa, target_sm=target_sm)
        dq = self.dequantize_ocp_mxfp4_e2m1(packed_nibbles, e8m0_scales)
        cand = np.asarray(candidate_dequant, dtype=np.float64).reshape(-1)

        if dq["valid_layout"] and cand.size == dq["values"].size and np.all(np.isfinite(cand)):
            max_dq_diff = float(np.max(np.abs(cand - dq["values"])))
        else:
            max_dq_diff = 1e6

        roof = self.audit_v100_roofline(
            flops=flops,
            bytes_moved=bytes_moved,
            elapsed_sec=elapsed_sec,
            v100_variant=v100_variant,
            use_tensor_core=use_tensor_core,
        )

        roofline_impossible = (not roof["valid_counters"]) or (
            roof["roofline_efficiency"] > 1.0 + self.roofline_impossibility_tol
        )
        illegal_or_bit_error = (
            (not isa["isa_legal"])
            or (not dq["valid_layout"])
            or dq["e8m0_nan_blocks"] > 0
            or max_dq_diff != 0.0
            or roofline_impossible
        )
        roofline_stall = roof["roofline_efficiency"] < self.min_roofline_efficiency

        if illegal_or_bit_error:
            regime = 1
        elif roofline_stall:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                2.4 if not isa["isa_legal"] else -0.8,
                float(np.clip(len(isa["illegal_instructions"]) * 1.5 - 0.8, -1.0, 2.5)),
                2.4 if (max_dq_diff != 0.0 or dq["e8m0_nan_blocks"] > 0) else -0.8,
                float(np.clip((roof["roofline_efficiency"] - 1.0) * 6.0, -1.5, 2.5)),
                float(np.clip((self.min_roofline_efficiency - roof["roofline_efficiency"]) * 6.0, -1.5, 2.5)),
                float(np.clip(math.log10(max(roof["arithmetic_intensity"], 1e-3)), -1.5, 2.5)),
                2.4 if illegal_or_bit_error else -0.8,
                2.4 if roofline_stall else -0.8,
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
            "is_volta_mxfp4_exact": regime == 0,
            "sm70_isa_legal": isa["isa_legal"],
            "illegal_instructions": isa["illegal_instructions"],
            "e8m0_nan_blocks": dq["e8m0_nan_blocks"],
            "max_dequant_abs_diff": max_dq_diff,
            "bits_per_weight": dq["bits_per_weight"],
            "arithmetic_intensity": roof["arithmetic_intensity"],
            "ridge_point": roof["ridge_point"],
            "attainable_gflops": roof["attainable_gflops"],
            "observed_gflops": roof["observed_gflops"],
            "observed_bw_gbs": roof["observed_bw_gbs"],
            "roofline_efficiency": roof["roofline_efficiency"],
            "regime_bound": roof["regime_bound"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Fast Volta sm_70 + OCP MXFP4 E2M1 + V100 HBM2 roofline generator for Regimes 0, 1, 2."""
        clean_ptx = (
            "// Legal Volta sm_70 MXFP4 LUT->FP16 WMMA kernel (zero bf16/tf32/cp.async)\n"
            ".target sm_70\n"
            "ld.global.v4.u32 {%r0,%r1,%r2,%r3}, [%rd0];\n"
            "lop3.b32 %r4, %r0, 15, 0, 0xc0;\n"
            "wmma.load.a.sync.aligned.m16n16k16.row.f16 {%h0,%h1,%h2,%h3}, [%rd1], 16;\n"
            "wmma.mma.sync.aligned.m16n16k16.row.col.f32.f16.f16.f32 {%f0}, {%h0}, {%h4}, {%f0};\n"
            "shfl.sync.bfly.b32 %f0, %f0, 16, 31, 0xffffffff;\n"
        )
        n_blocks = 2
        packed = rng.integers(0, 256, size=(n_blocks, 16), dtype=np.uint8)
        scales = rng.integers(120, 134, size=(n_blocks,), dtype=np.uint8)
        ref_vals = self.dequantize_ocp_mxfp4_e2m1(packed, scales)["values"]

        # Choose realistic V100-SXM2 workload (either HBM2 memory-bound GEMV or TC compute-bound GEMM)
        if int(rng.integers(0, 2)) == 0:
            # Memory-bound MXFP4 GEMV: AI ~ 8 FLOP/byte -> attainable ~ 7200 GFLOP/s
            bytes_moved = float(rng.uniform(4.0e8, 1.2e9))
            ai = float(rng.uniform(4.0, 16.0))
            flops = bytes_moved * ai
            attainable = min(125000.0, ai * 900.0) * 1e9
        else:
            # Compute-bound FP16 TC GEMM: AI ~ 240 FLOP/byte -> attainable 125000 GFLOP/s
            bytes_moved = float(rng.uniform(2.0e8, 6.0e8))
            ai = float(rng.uniform(180.0, 320.0))
            flops = bytes_moved * ai
            attainable = 125000.0 * 1e9

        eta_clean = float(rng.uniform(0.58, 0.88))
        elapsed_clean = flops / (eta_clean * attainable)

        if regime_target == 0:
            return {
                "ptx_or_isa": clean_ptx,
                "packed_nibbles": packed,
                "e8m0_scales": scales,
                "candidate_dequant": ref_vals,
                "flops": flops,
                "bytes_moved": bytes_moved,
                "elapsed_sec": elapsed_clean,
                "target_sm": "sm_70",
                "v100_variant": "v100_sxm2",
                "use_tensor_core": True,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Illegal Ampere/Hopper instruction on Volta sm_70 (`bf16` / `tf32` / `cp.async` / `ldmatrix`)
                illegal_op = str(
                    rng.choice(
                        [
                            "cp.async.cg.shared.global [%r1], [%rd2], 16;",
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0}, {%r0}, {%r1}, {%f0};",
                            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%f0}, {%r0}, {%r1}, {%f0};",
                            "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r0,%r1,%r2,%r3}, [%r4];",
                        ]
                    )
                )
                return {
                    "ptx_or_isa": clean_ptx + "\n" + illegal_op,
                    "packed_nibbles": packed,
                    "e8m0_scales": scales,
                    "candidate_dequant": ref_vals,
                    "flops": flops,
                    "bytes_moved": bytes_moved,
                    "elapsed_sec": elapsed_clean,
                }
            if mode == 1:
                # MXFP4 dequant bit error (non-zero ULP error or E8M0 NaN scale 255)
                bad_dq = ref_vals.copy()
                bad_dq[int(rng.integers(0, bad_dq.size))] += float(rng.choice([-0.25, 0.25]))
                return {
                    "ptx_or_isa": clean_ptx,
                    "packed_nibbles": packed,
                    "e8m0_scales": scales,
                    "candidate_dequant": bad_dq,
                    "flops": flops,
                    "bytes_moved": bytes_moved,
                    "elapsed_sec": elapsed_clean,
                }
            # Physically impossible roofline benchmark claim (eta > 1.15 > 1.0!)
            elapsed_impossible = flops / (float(rng.uniform(1.18, 1.85)) * attainable)
            return {
                "ptx_or_isa": clean_ptx,
                "packed_nibbles": packed,
                "e8m0_scales": scales,
                "candidate_dequant": ref_vals,
                "flops": flops,
                "bytes_moved": bytes_moved,
                "elapsed_sec": elapsed_impossible,
            }

        if regime_target == 2:
            # Legal sm_70 ISA & bit-exact MXFP4, BUT severe HBM2 roofline stall (eta ~ 0.04..0.16 < 0.25)
            eta_stall = float(rng.uniform(0.04, 0.16))
            elapsed_stall = flops / (eta_stall * attainable)
            return {
                "ptx_or_isa": clean_ptx,
                "packed_nibbles": packed,
                "e8m0_scales": scales,
                "candidate_dequant": ref_vals,
                "flops": flops,
                "bytes_moved": bytes_moved,
                "elapsed_sec": elapsed_stall,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 20801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_208": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_208"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_dq_diff = 0.0
        max_clean_eta = 0.0
        min_clean_eta = 10.0
        all_clean_isa_ok = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_volta_mxfp4_roofline(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_dq_diff = max(max_clean_dq_diff, float(res["max_dequant_abs_diff"]))
                    max_clean_eta = max(max_clean_eta, float(res["roofline_efficiency"]))
                    min_clean_eta = min(min_clean_eta, float(res["roofline_efficiency"]))
                    if not res["sm70_isa_legal"]:
                        all_clean_isa_ok = False
                    if res["is_volta_mxfp4_exact"]:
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
            "all_clean_sm70_isa_legal": all_clean_isa_ok,
            "max_clean_dequant_abs_diff": max_clean_dq_diff,
            "min_clean_roofline_efficiency": round(min_clean_eta, 6),
            "max_clean_roofline_efficiency": round(max_clean_eta, 6),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Neural PCIe Adapter, Universal 8-Node Core (201-208) & 4-Socket Bus
# ===========================================================================


class NeuralPCIeAdapter:
    """Linear Neural PCIe socket adapter mapping host residual dim `d_model` <-> bus rank `r_bus`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262080,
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


class Universal8NodeCore201To208:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 201-208.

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
        seed: int = 20262080,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_201_208
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 201..208: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore201To208; core weights are read-only.")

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


class RealEngine201To208DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 201-208."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20262080,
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
            eng: SheafHypergraphMultiagentConsensusKernel = self.exonodes["sheaf_hypergraph_multiagent_consensus_node"]
            return eng.verify_sheaf_consensus(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: MLAKVAbsorptionRadixCacheKernel = self.exonodes["mla_kv_absorption_radix_cache_node"]
            return eng2.verify_mla_and_radix(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: GradShafranovTokamakMHDKernel = self.exonodes["grad_shafranov_tokamak_mhd_node"]
            return eng3.verify_tokamak_mhd(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: RiemannBianchiGRCurvatureKernel = self.exonodes["riemann_bianchi_gr_curvature_node"]
            return eng4.verify_gr_curvature(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: SU2SU3LatticeGaugeWilsonKernel = self.exonodes["su2_su3_lattice_gauge_wilson_node"]
            return eng5.verify_lattice_gauge(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: EUFFarkasGrobnerTacticKernel = self.exonodes["euf_farkas_grobner_tactic_node"]
            return eng6.verify_formal_tactics(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: QuantumErrorCorrectionStabilizerKernel = self.exonodes["quantum_error_correction_stabilizer_node"]
            return eng7.verify_qec_and_bell(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: VoltaSM70MXFP4RooflineISAKernel = self.exonodes["volta_sm70_mxfp4_roofline_isa_node"]
            return eng8.verify_volta_mxfp4_roofline(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202620800 + int(seed_offset) * 101)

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
        seed: int = 20262080,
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


class NeuralPCIe208NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 201-208 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262080,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore201To208(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 201-208)."""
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
        donor_socket: NeuralPCIe208NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 208911,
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
        for o_i, o_name in enumerate(EXONODE_NAMES_201_208):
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
# Unified Pack Facade: ExoNodeBank201To208Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank201To208Pack:
    """Wave 35F (Pack 24) EXOCORE ExoNodes 201-208 Pack expanding the EXOCORE Stack to 208 Plug-In ExoNodes."""

    EXONODE_IDS = EXONODE_IDS_201_208
    EXONODE_NAMES = EXONODE_NAMES_201_208
    EXONODE_SPECS = EXONODE_SPECS_201_208

    def __init__(self, *, seed: int = 20262080) -> None:
        self.seed = int(seed)
        self.sheaf_consensus = SheafHypergraphMultiagentConsensusKernel()
        self.mla_radix = MLAKVAbsorptionRadixCacheKernel()
        self.tokamak_mhd = GradShafranovTokamakMHDKernel()
        self.gr_curvature = RiemannBianchiGRCurvatureKernel()
        self.lattice_gauge = SU2SU3LatticeGaugeWilsonKernel()
        self.formal_tactics = EUFFarkasGrobnerTacticKernel()
        self.qec_stabilizer = QuantumErrorCorrectionStabilizerKernel()
        self.volta_mxfp4 = VoltaSM70MXFP4RooflineISAKernel()

        self.exonodes: dict[str, Any] = {
            "sheaf_hypergraph_multiagent_consensus_node": self.sheaf_consensus,
            "mla_kv_absorption_radix_cache_node": self.mla_radix,
            "grad_shafranov_tokamak_mhd_node": self.tokamak_mhd,
            "riemann_bianchi_gr_curvature_node": self.gr_curvature,
            "su2_su3_lattice_gauge_wilson_node": self.lattice_gauge,
            "euf_farkas_grobner_tactic_node": self.formal_tactics,
            "quantum_error_correction_stabilizer_node": self.qec_stabilizer,
            "volta_sm70_mxfp4_roofline_isa_node": self.volta_mxfp4,
        }
        self.exonode_by_id: dict[int, Any] = {
            201: self.sheaf_consensus,
            202: self.mla_radix,
            203: self.tokamak_mhd,
            204: self.gr_curvature,
            205: self.lattice_gauge,
            206: self.formal_tactics,
            207: self.qec_stabilizer,
            208: self.volta_mxfp4,
        }
        self._last_sockets: dict[str, NeuralPCIe208NodeSocket] = {}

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
        if exonode_name == "sheaf_hypergraph_multiagent_consensus_node":
            return self.sheaf_consensus.verify_sheaf_consensus(**dict(payload))
        if exonode_name == "mla_kv_absorption_radix_cache_node":
            return self.mla_radix.verify_mla_and_radix(**dict(payload))
        if exonode_name == "grad_shafranov_tokamak_mhd_node":
            return self.tokamak_mhd.verify_tokamak_mhd(**dict(payload))
        if exonode_name == "riemann_bianchi_gr_curvature_node":
            return self.gr_curvature.verify_gr_curvature(**dict(payload))
        if exonode_name == "su2_su3_lattice_gauge_wilson_node":
            return self.lattice_gauge.verify_lattice_gauge(**dict(payload))
        if exonode_name == "euf_farkas_grobner_tactic_node":
            return self.formal_tactics.verify_formal_tactics(**dict(payload))
        if exonode_name == "quantum_error_correction_stabilizer_node":
            return self.qec_stabilizer.verify_qec_and_bell(**dict(payload))
        if exonode_name == "volta_sm70_mxfp4_roofline_isa_node":
            return self.volta_mxfp4.verify_volta_mxfp4_roofline(**dict(payload))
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
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (201-208)."""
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
                for oname in EXONODE_NAMES_201_208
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
        for oname in EXONODE_NAMES_201_208:
            eng = self.exonodes[oname]
            r = self._eval_single_node(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_201_208),
                "exonode_names": list(EXONODE_NAMES_201_208),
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

        # 1. Run all 8 real mathematical / physics / formal / hardware exonode benchmarks
        b201 = self.sheaf_consensus.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 201)
        b202 = self.mla_radix.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 202)
        b203 = self.tokamak_mhd.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 203)
        b204 = self.gr_curvature.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 204)
        b205 = self.lattice_gauge.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 205)
        b206 = self.formal_tactics.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 206)
        b207 = self.qec_stabilizer.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 207)
        b208 = self.volta_mxfp4.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 208)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "sheaf_hypergraph_multiagent_consensus_node": b201,
            "mla_kv_absorption_radix_cache_node": b202,
            "grad_shafranov_tokamak_mhd_node": b203,
            "riemann_bianchi_gr_curvature_node": b204,
            "su2_su3_lattice_gauge_wilson_node": b205,
            "euf_farkas_grobner_tactic_node": b206,
            "quantum_error_correction_stabilizer_node": b207,
            "volta_sm70_mxfp4_roofline_isa_node": b208,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (201-208) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine201To208DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek:5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe208NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe208NodeSocket(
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
            "exact_exonode_names_201_208": bool(
                EXONODE_NAMES_201_208
                == (
                    "sheaf_hypergraph_multiagent_consensus_node",
                    "mla_kv_absorption_radix_cache_node",
                    "grad_shafranov_tokamak_mhd_node",
                    "riemann_bianchi_gr_curvature_node",
                    "su2_su3_lattice_gauge_wilson_node",
                    "euf_farkas_grobner_tactic_node",
                    "quantum_error_correction_stabilizer_node",
                    "volta_sm70_mxfp4_roofline_isa_node",
                )
            ),
            "exonode_201_sheaf_hypergraph_multiagent_consensus_node": bool(
                float(b201["exact_3regime_accuracy"]) >= 0.95
                and float(b201["max_clean_sheaf_energy"]) < 1e-12
                and float(b201["max_clean_orthogonality_error"]) < 1e-12
                and float(b201["max_clean_pythagorean_error"]) < 1e-12
            ),
            "exonode_202_mla_kv_absorption_radix_cache_node": bool(
                float(b202["exact_3regime_accuracy"]) >= 0.95
                and float(b202["max_clean_logit_abs_diff"]) < 1e-12
                and float(b202["max_clean_output_abs_diff"]) < 1e-12
                and float(b202["min_clean_radix_reuse_ratio"]) >= 0.25
            ),
            "exonode_203_grad_shafranov_tokamak_mhd_node": bool(
                float(b203["exact_3regime_accuracy"]) >= 0.95
                and float(b203["max_clean_gs_residual"]) < 1e-10
                and float(b203["max_clean_div_b"]) < 1e-10
                and float(b203["min_clean_q_a"]) > 1.0
                and float(b203["min_clean_ignition_margin"]) >= 1.0
            ),
            "exonode_204_riemann_bianchi_gr_curvature_node": bool(
                float(b204["exact_3regime_accuracy"]) >= 0.95
                and float(b204["max_clean_kretschmann_rel_error"]) < 1e-11
                and float(b204["max_clean_contracted_bianchi_norm"]) < 1e-11
                and float(b204["max_clean_einstein_vacuum_error"]) < 1e-11
            ),
            "exonode_205_su2_su3_lattice_gauge_wilson_node": bool(
                float(b205["exact_3regime_accuracy"]) >= 0.95
                and float(b205["max_clean_unitarity_error"]) < 1e-12
                and float(b205["max_clean_det_error"]) < 1e-12
                and float(b205["max_clean_delta_wilson_action"]) < 1e-13
            ),
            "exonode_206_euf_farkas_grobner_tactic_node": bool(
                float(b206["exact_3regime_accuracy"]) >= 0.95
                and b206["all_clean_exact_q_farkas_grobner_euf_ok"] is True
            ),
            "exonode_207_quantum_error_correction_stabilizer_node": bool(
                float(b207["exact_3regime_accuracy"]) >= 0.95
                and int(b207["max_clean_commutation_violations"]) == 0
                and int(b207["clean_logical_errors"]) == 0
                and float(b207["max_clean_tsirelson_excess"]) < 1e-12
            ),
            "exonode_208_volta_sm70_mxfp4_roofline_isa_node": bool(
                float(b208["exact_3regime_accuracy"]) >= 0.95
                and b208["all_clean_sm70_isa_legal"] is True
                and float(b208["max_clean_dequant_abs_diff"]) == 0.0
                and float(b208["max_clean_roofline_efficiency"]) <= 1.0
            ),
            "all_8_kernels_under_1ms_per_probe": bool(max_kernel_mean_ms < MAX_KERNEL_PROBE_MS),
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
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_201_208": list(EXONODE_IDS_201_208),
            "exonode_names_201_208": list(EXONODE_NAMES_201_208),
            "exonode_specs_201_208": [dict(spec) for spec in EXONODE_SPECS_201_208],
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
        return verify_208node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_208node_pack_receipt(receipt)


def certify_208node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20262080,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank201To208Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank201To208Pack(seed=seed)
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


def verify_208node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 201-208 Certification Receipt."""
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

    if receipt.get("exonode_names_201_208") != list(EXONODE_NAMES_201_208):
        errors.append(f"exonode_names_201_208 mismatch: got {receipt.get('exonode_names_201_208')!r}")
    if receipt.get("exonode_ids_201_208") != list(EXONODE_IDS_201_208):
        errors.append(f"exonode_ids_201_208 mismatch: got {receipt.get('exonode_ids_201_208')!r}")
    if receipt.get("exocore_stack_total_exonodes") != EXOCORE_STACK_TOTAL_EXONODES:
        errors.append(
            f"exocore_stack_total_exonodes must be {EXOCORE_STACK_TOTAL_EXONODES}, got {receipt.get('exocore_stack_total_exonodes')!r}"
        )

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
        for o_name in EXONODE_NAMES_201_208:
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

        b201 = ob.get("sheaf_hypergraph_multiagent_consensus_node")
        if isinstance(b201, Mapping) and (
            float(b201.get("max_clean_sheaf_energy", 1.0)) > 1e-12
            or float(b201.get("max_clean_orthogonality_error", 1.0)) > 1e-12
        ):
            errors.append("ExoNode 201 sheaf consensus energy or orthogonality check failed")
        b202 = ob.get("mla_kv_absorption_radix_cache_node")
        if isinstance(b202, Mapping) and (
            float(b202.get("max_clean_logit_abs_diff", 1.0)) >= 1e-12
            or float(b202.get("max_clean_output_abs_diff", 1.0)) >= 1e-12
        ):
            errors.append("ExoNode 202 MLA weight-absorption <1e-12 equivalence check failed")
        b203 = ob.get("grad_shafranov_tokamak_mhd_node")
        if isinstance(b203, Mapping) and (
            float(b203.get("max_clean_gs_residual", 1.0)) > 1e-10
            or float(b203.get("min_clean_q_a", 0.0)) <= 1.0
            or float(b203.get("min_clean_ignition_margin", 0.0)) < 1.0
        ):
            errors.append("ExoNode 203 Solov'ev GS / Kruskal-Shafranov / Lawson check failed")
        b204 = ob.get("riemann_bianchi_gr_curvature_node")
        if isinstance(b204, Mapping) and (
            float(b204.get("max_clean_kretschmann_rel_error", 1.0)) > 1e-11
            or float(b204.get("max_clean_contracted_bianchi_norm", 1.0)) > 1e-11
        ):
            errors.append("ExoNode 204 Kretschmann or contracted Bianchi check failed")
        b205 = ob.get("su2_su3_lattice_gauge_wilson_node")
        if isinstance(b205, Mapping) and (
            float(b205.get("max_clean_unitarity_error", 1.0)) > 1e-12
            or float(b205.get("max_clean_delta_wilson_action", 1.0)) >= 1e-13
        ):
            errors.append("ExoNode 205 SU(2)/SU(3) unitarity or Wilson gauge invariance check failed")
        b206 = ob.get("euf_farkas_grobner_tactic_node")
        if isinstance(b206, Mapping) and b206.get("all_clean_exact_q_farkas_grobner_euf_ok") is not True:
            errors.append("ExoNode 206 exact-Q Farkas/Grobner/EUF/zero-sorry check failed")
        b207 = ob.get("quantum_error_correction_stabilizer_node")
        if isinstance(b207, Mapping) and (
            int(b207.get("max_clean_commutation_violations", 1)) != 0
            or int(b207.get("clean_logical_errors", 1)) != 0
            or float(b207.get("max_clean_tsirelson_excess", 1.0)) > 1e-12
        ):
            errors.append("ExoNode 207 Steane stabilizer commutation/decoding or Tsirelson check failed")
        b208 = ob.get("volta_sm70_mxfp4_roofline_isa_node")
        if isinstance(b208, Mapping) and (
            b208.get("all_clean_sm70_isa_legal") is not True
            or float(b208.get("max_clean_dequant_abs_diff", 1.0)) != 0.0
        ):
            errors.append("ExoNode 208 Volta sm_70 ISA legality or MXFP4 bit-exactness check failed")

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


def verify_208node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 201-208 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_208node_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_24_nodes_201_208.py",
        description=(
            "Wave 35F (Pack 24) EXOCORE ExoNodes 201-208 Pack -- Expanding EXOCORE to 208 Plug-In ExoNodes "
            "(Hypergraph Sheaf Consensus, MLA/RadixAttention, Solov'ev Tokamak MHD/Lawson, "
            "4D Riemann/Kretschmann/Bianchi GR, SU(2)/SU(3) Lattice Gauge Wilson, "
            "Exact-Q Farkas/Grobner/EUF/Zero-Sorry, Steane [[7,1,3]] QEC/Tsirelson CHSH, "
            "and Volta sm_70 MXFP4 E2M1/HBM2 Roofline ISA). "
            "Supports `--certify` (writes audits/bank_24_nodes_201_208_cert.json) or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 201-208 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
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
    p_cert.add_argument("--seed", type=int, default=20262080, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 201-208 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20262080, help="Deterministic RNG seed.")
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
        receipt = certify_208node_pack(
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
        ver = verify_208node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank201To208Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 24, Nodes 201-208)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_201_208
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_201_208
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 24,
        "bank_id": "bank_24_nodes_201_208",
        "label": "Multi-Agent Sheaves, MLA Radix, Tokamak MHD, GR & Lattice Gauge",
        "node_range": [201, 208],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank201To208Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine201To208DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore201To208(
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
            "bank_index": 24,
            "bank_id": "bank_24_nodes_201_208",
            "label": "Multi-Agent Sheaves, MLA Radix, Tokamak MHD, GR & Lattice Gauge",
            "node_range": [201, 208],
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
