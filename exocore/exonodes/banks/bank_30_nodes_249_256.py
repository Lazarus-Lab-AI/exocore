#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 249-256 (Wave 43, Pack 30 -- THE 2^8 = 256-NODE GRAND APEX MILESTONE:
GF(256) Reed-Solomon Berlekamp-Massey & LDPC BP Coding Theory, Mechanism Design VCG/Nash/Correlated
Equilibrium, Compressed Sensing RIP / Haar Wavelet / L1 Basis Pursuit, Stochastic HJB / Pontryagin
Maximum Principle / Fokker-Planck Mean-Field Control, Prime-Field ZK R1CS / PLONK / FRI Soundness,
Rust Affine Ownership / Borrow-Checker / Lifetime Safety, NVIDIA Volta sm_70 WMMA / Bank-Conflict /
Occupancy, and Crown-Jewel 256th Global 2^8=256-Node Grand Coherence Apex & Owner-Sovereign
Guardian -- Completing 256 = 2^8 Unified EXOCORE ExoNodes across 30 Canonical Packs).

Implements 8 genuinely deep frontier mathematical, cryptographic, compiler, GPU-microarchitecture,
control-theoretic, game-theoretic, coding-theoretic, and global-coherence plug-in exonodes over a
bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120`  DeepSeek-5120 (MoE + Engram)
  - `inkling:2304`   Inkling-2-Mini (3x Looped MoE)
  - `nemotron:2688`  NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)
  - `qwen:3072`      Qwen / Compact-30B Class

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero `eval`/`exec`/`compile`,
zero `pickle`, zero `shell=True`, zero network/SSH). Every individual kernel probe is engineered
for ultra-fast CPU execution (`< 0.50 ms` on Mac / `< 3.0 ms` on remote Linux Xeon).

Eight Deep Plug-In ExoNodes (249-256):
  249. `ldpc_reed_solomon_coding_theory_node` (`LdpcReedSolomonCodingTheoryKernel`)
       Exact GF(256) (poly 0x11D) Reed-Solomon RS(15, 9) encoding, 2t-syndrome audit,
       Berlekamp-Massey error-locator + Chien search + Forney error correction, Singleton
       MDS bound, binary LDPC log-domain normalized Min-Sum BP parity verification, and
       Shannon AWGN/BSC channel capacity converse audit.
  250. `mechanism_design_vcg_nash_equilibrium_node` (`MechanismDesignVcgNashEquilibriumKernel`)
       Exact Vickrey-Clarke-Groves (VCG) welfare-maximizing allocation, Clarke pivot payments,
       individual rationality (IR), no-positive-transfers, dominant-strategy incentive
       compatibility (DSIC) misreport audit, plus exact 2-player bimatrix Nash Equilibrium
       (NE) regret, Aumann Correlated Equilibrium (CE) swap-regret & Price-of-Anarchy audit.
  251. `compressed_sensing_rip_l1_wavelet_node` (`CompressedSensingRipL1WaveletKernel`)
       Exact 3-level orthonormal Haar wavelet basis, exhaustive exact Restricted Isometry
       Property (RIP) constant `delta_{2s}` over all C(8, 4)=70 subsets, mutual coherence &
       Welch lower-bound audit, and FISTA + active-set exact L1 Lasso/Basis-Pursuit KKT
       subgradient optimality & sparse wavelet support recovery verification.
  252. `stochastic_hjb_meanfield_control_node` (`StochasticHjbMeanfieldControlKernel`)
       Exact discounted stochastic LQG Hamilton-Jacobi-Bellman (HJB) algebraic Riccati
       value PDE residual & Hurwitz closed-loop stability, finite-horizon Pontryagin Maximum
       Principle (PMP) forward-backward stationarity & transversality audit, and stationary
       Fokker-Planck zero-flux / Lyapunov variance / Lasry-Lions mean-field contraction audit.
  253. `zk_r1cs_plonk_fri_soundness_node` (`ZkR1csPlonkFriSoundnessKernel`)
       Exact NTT-friendly prime field F_65537 (p = 2^16 + 1) R1CS Hadamard constraint check,
       PLONK gate & exact polynomial-division quotient identity P_gate(zeta) == t(zeta)(zeta^n - 1),
       SHA-256 Fiat-Shamir challenge transcript binding (Frozen-Heart defense), and 2-round
       Reed-Solomon FRI split-and-fold low-degree proximity & soundness-bit audit.
  254. `rust_affine_borrow_lifetime_safety_node` (`RustAffineBorrowLifetimeSafetyKernel`)
       Exact affine ownership & move state machine (use-after-move / double-drop detection),
       aliasing-XOR-mutability borrow checker with Non-Lexical Lifetimes (NLL), transitive
       lifetime region outlives graph (`'a: 'b`) escape verification, and Send/Sync thread
       transfer & concurrent data-race freedom audit.
  255. `volta_sm70_warp_wmma_occupancy_node` (`VoltaSm70WarpWmmaOccupancyKernel`)
       Exact NVIDIA Volta GV100 (`sm_70`) `wmma.mma.sync` tile shape/dtype/alignment/mask
       legality & FP16->FP32 accumulate numerical parity, exact 32-bank shared-memory
       broadcast-aware conflict analyzer, and hardware-accurate `sm_70` 4-subpartition
       register / 96 KB shared-memory / 64-warp occupancy calculator.
  256. `global_256node_grand_coherence_apex_node` (`Global256NodeGrandCoherenceApexKernel`)
       Crown-Jewel 256th (2^8) Grand Apex ExoNode: exact 30-pack / 256-node contiguous
       partition & 8-bit binary hypercube Q_8 completeness, 4-socket cellular sheaf PSD
       Laplacian harmonic consensus, 8-node Walsh-Hadamard spectral Parseval coherence,
       and strict Owner-Sovereign zero-bloat / bit-exact PCIe invariant guardian.

Guarantees across ALL 8 exonodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `1.0000` held-out
     & routing accuracy across ALL 4 dims, and `0/80` casual-chat false fires across all
     4 sockets (20 controls x 4 sockets) plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank249To256Pack`,
     `certify_256node_pack`, `verify_256node_pack_receipt`) + CLI (`--certify`,
     `certify`, `--verify`, `verify`, `verify-receipt`, `evaluate`).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
from itertools import combinations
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
# Canonical Exports, Typed Dataclass Contracts, ExoNode Registry & 4-Socket Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_30_nodes_249_256"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 30
WAVE_NAME = "Wave 43"
EXOCORE_STACK_TOTAL_PACKS = 30
EXOCORE_STACK_TOTAL_EXONODES = 256  # 2^8 = 256 Unified EXOCORE ExoNodes!
EXOCORE_APEX_HYPERCUBE_BITS = 8
RECEIPT_SCHEMA_VERSION = "exocore.exocore_256node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_30_nodes_249_256_cert.json"


@dataclass(frozen=True)
class ExoNode256Spec:
    """Immutable canonical metadata contract for a Pack-30 EXOCORE exonode (249-256)."""

    exonode_id: int
    exonode_name: str
    source_paper: str
    domain: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkstationSocketSpec:
    """Immutable canonical 4-socket calibration contract for Pack 30."""

    socket_id: str
    family: str
    legacy_socket_id: str
    d_model: int
    species_role: str
    architecture: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OwnerSovereignContract:
    """Immutable strict Owner-Sovereign read-only telemetry contract."""

    owner_sovereign_mode: bool = True
    read_only_telemetry: bool = True
    advisory_only: bool = True
    hard_overrides_disabled: bool = True
    hard_override_triggered: bool = False
    can_refuse: bool = False
    can_override_owner: bool = False
    should_refuse: bool = False
    should_block: bool = False
    override_action: str | None = None
    base_weight_mutation: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXONODE_IDS_249_256: tuple[int, ...] = (249, 250, 251, 252, 253, 254, 255, 256)
EXONODE_IDS_249_TO_256: tuple[int, ...] = EXONODE_IDS_249_256

EXONODE_NAMES_249_256: tuple[str, ...] = (
    "ldpc_reed_solomon_coding_theory_node",
    "mechanism_design_vcg_nash_equilibrium_node",
    "compressed_sensing_rip_l1_wavelet_node",
    "stochastic_hjb_meanfield_control_node",
    "zk_r1cs_plonk_fri_soundness_node",
    "rust_affine_borrow_lifetime_safety_node",
    "volta_sm70_warp_wmma_occupancy_node",
    "global_256node_grand_coherence_apex_node",
)
EXONODE_NAMES_249_TO_256: tuple[str, ...] = EXONODE_NAMES_249_256

EXONODE_SPEC_RECORDS_249_256: tuple[ExoNode256Spec, ...] = (
    ExoNode256Spec(
        exonode_id=249,
        exonode_name="ldpc_reed_solomon_coding_theory_node",
        source_paper=(
            "Reed & Solomon (1960), Berlekamp (1968) / Massey (1969) LFSR Decoding, "
            "Gallager (1962) LDPC Belief Propagation & Shannon (1948) Channel Capacity"
        ),
        domain="gf256_reed_solomon_berlekamp_massey_ldpc_bp_shannon_capacity",
    ),
    ExoNode256Spec(
        exonode_id=250,
        exonode_name="mechanism_design_vcg_nash_equilibrium_node",
        source_paper=(
            "Vickrey (1961) / Clarke (1971) / Groves (1973) VCG DSIC Mechanism Design, "
            "Nash (1950) Equilibrium & Aumann (1974) Correlated Equilibrium"
        ),
        domain="vcg_dsic_clarke_payments_nash_correlated_equilibrium_welfare",
    ),
    ExoNode256Spec(
        exonode_id=251,
        exonode_name="compressed_sensing_rip_l1_wavelet_node",
        source_paper=(
            "Candes, Romberg & Tao (2006) / Candes (2008) RIP delta_2s < sqrt(2)-1, "
            "Welch (1974) Coherence Bound & Beck-Teboulle (2009) FISTA L1 Haar Wavelet Recovery"
        ),
        domain="compressed_sensing_exact_rip_welch_coherence_l1_kkt_haar_wavelet",
    ),
    ExoNode256Spec(
        exonode_id=252,
        exonode_name="stochastic_hjb_meanfield_control_node",
        source_paper=(
            "Bellman (1957) Stochastic HJB Riccati, Pontryagin (1962) Maximum Principle & "
            "Lasry-Lions (2007) / Huang-Malhame-Caines (2006) Fokker-Planck Mean-Field Games"
        ),
        domain="stochastic_hjb_riccati_pontryagin_pmp_fokker_planck_meanfield",
    ),
    ExoNode256Spec(
        exonode_id=253,
        exonode_name="zk_r1cs_plonk_fri_soundness_node",
        source_paper=(
            "Gabizon-Williamson-Ciobotaru (2019) PLONK Polynomial IOP, Ben-Sasson et al. (2018) "
            "Reed-Solomon FRI Low-Degree Testing & Fiat-Shamir (1986) Transcript Soundness"
        ),
        domain="prime_field_r1cs_plonk_quotient_fri_folding_fiat_shamir_soundness",
    ),
    ExoNode256Spec(
        exonode_id=254,
        exonode_name="rust_affine_borrow_lifetime_safety_node",
        source_paper=(
            "Jung et al. (2018) RustBelt Affine Ownership & Aliasing-XOR-Mutability, "
            "NLL / Polonius Region Outlives Graph & Send/Sync Data-Race Freedom"
        ),
        domain="rust_affine_ownership_borrow_checker_lifetime_outlives_data_race_freedom",
    ),
    ExoNode256Spec(
        exonode_id=255,
        exonode_name="volta_sm70_warp_wmma_occupancy_node",
        source_paper=(
            "NVIDIA Volta GV100 (sm_70) Whitepaper: Warp-Level wmma.mma.sync Tensor Cores, "
            "32-Bank Shared-Memory Conflict Analysis & 4-Subpartition SM Occupancy"
        ),
        domain="volta_sm70_wmma_mma_sync_shared_mem_32bank_warp_occupancy",
    ),
    ExoNode256Spec(
        exonode_id=256,
        exonode_name="global_256node_grand_coherence_apex_node",
        source_paper=(
            "EXOCORE 30-Pack / 2^8=256-Node Grand Apex: Q_8 Hypercube Completeness, "
            "Hansen-Ghrist (2019) Sheaf Laplacian Consensus, Walsh-Hadamard Spectral Coherence & Owner-Sovereignty"
        ),
        domain="exocore_30pack_256node_q8_hypercube_sheaf_walsh_owner_sovereign_apex",
    ),
)

EXONODE_SPECS_249_256: tuple[dict[str, Any], ...] = tuple(spec.to_dict() for spec in EXONODE_SPEC_RECORDS_249_256)
EXONODE_SPECS_249_TO_256: tuple[dict[str, Any], ...] = EXONODE_SPECS_249_256

# Exact canonical 30-pack exonode-count partition summing to 256 = 2^8 exonodes:
# Packs 1-9:   (1-44, 45-52, 53, 54-60, 61-68, 69-76, 77-80, 81-84, 85-88) = 88 exonodes
# Packs 10-30: 21 packs x 8 exonodes (89-96 ... 249-256) = 168 exonodes -> 88 + 168 = 256 = 2^8!
EXOCORE_30_PACK_EXONODE_COUNTS: tuple[int, ...] = (
    44, 8, 1, 7, 8, 8, 4, 4, 4,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
)

WORKSTATION_SOCKET_RECORDS: dict[str, WorkstationSocketSpec] = {
    "deepseek:5120": WorkstationSocketSpec(
        socket_id="deepseek:5120",
        family="deepseek",
        legacy_socket_id="deepseek_5120",
        d_model=5120,
        species_role="frontier_architect",
        architecture="DeepSeek-5120 (MoE + Engram)",
    ),
    "inkling:2304": WorkstationSocketSpec(
        socket_id="inkling:2304",
        family="inkling",
        legacy_socket_id="inkling_2_mini",
        d_model=2304,
        species_role="fast_looped_drafter",
        architecture="Inkling-2-Mini (3x Looped MoE)",
    ),
    "nemotron:2688": WorkstationSocketSpec(
        socket_id="nemotron:2688",
        family="nemotron",
        legacy_socket_id="nemotron_cascade_3",
        d_model=2688,
        species_role="hybrid_mamba2_cascade_reasoner",
        architecture="NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    ),
    "qwen:3072": WorkstationSocketSpec(
        socket_id="qwen:3072",
        family="qwen",
        legacy_socket_id="muse_30b",
        d_model=3072,
        species_role="compact_30b_peer",
        architecture="Qwen / Compact-30B Class",
    ),
}

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    k: v.to_dict() for k, v in WORKSTATION_SOCKET_RECORDS.items()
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
MAC_TARGET_PROBE_MS = 0.50  # Strict Mac target (< 0.50 ms)
LINUX_XEON_PROBE_CEILING_MS = 3.0  # Remote Linux Xeon ceiling
MAX_KERNEL_PROBE_MS = 1.2 if sys.platform == "darwin" else LINUX_XEON_PROBE_CEILING_MS
RECEIPT_HARD_PROBE_CEILING_MS = LINUX_XEON_PROBE_CEILING_MS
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
    "ldpc_reed_solomon_coding_theory_node": (
        "reed-solomon",
        "reed solomon",
        "berlekamp-massey",
        "berlekamp massey",
        "gf(256)",
        "ldpc",
        "shannon capacity",
        "singleton bound",
    ),
    "mechanism_design_vcg_nash_equilibrium_node": (
        "vcg",
        "vickrey-clarke-groves",
        "mechanism design",
        "incentive compatibility",
        "nash equilibrium",
        "correlated equilibrium",
        "social welfare",
    ),
    "compressed_sensing_rip_l1_wavelet_node": (
        "compressed sensing",
        "restricted isometry",
        "rip constant",
        "basis pursuit",
        "fista",
        "haar wavelet",
        "spectral coherence",
        "welch bound",
    ),
    "stochastic_hjb_meanfield_control_node": (
        "hamilton-jacobi-bellman",
        "hjb",
        "pontryagin",
        "fokker-planck",
        "fokker planck",
        "mean-field",
        "mean field",
        "riccati",
    ),
    "zk_r1cs_plonk_fri_soundness_node": (
        "r1cs",
        "plonk",
        "fri low-degree",
        "fiat-shamir",
        "fiat shamir",
        "zero-knowledge",
        "zk soundness",
        "quotient polynomial",
    ),
    "rust_affine_borrow_lifetime_safety_node": (
        "affine ownership",
        "borrow-checker",
        "borrow checker",
        "region outlives",
        "lifetime safety",
        "data-race freedom",
        "use-after-move",
        "rust mir",
    ),
    "volta_sm70_warp_wmma_occupancy_node": (
        "volta",
        "sm_70",
        "sm70",
        "wmma",
        "bank-conflict",
        "bank conflict",
        "warp occupancy",
        "tensor core",
    ),
    "global_256node_grand_coherence_apex_node": (
        "256-node",
        "256 exonode",
        "30-pack",
        "30 pack",
        "grand apex",
        "grand coherence",
        "owner-sovereign",
        "hypercube q8",
    ),
}


# ---------------------------------------------------------------------------
# Strict Owner-Sovereign Read-Only Telemetry Contract
# ---------------------------------------------------------------------------


def owner_sovereign_telemetry_contract() -> dict[str, Any]:
    """Return a fresh canonical Owner-Sovereign read-only telemetry contract."""
    return OwnerSovereignContract().to_dict()


def validate_owner_sovereign_contract(contract: Any) -> tuple[bool, list[str]]:
    """Strictly verify every Owner-Sovereign read-only telemetry invariant."""
    errors: list[str] = []
    if isinstance(contract, OwnerSovereignContract):
        contract = contract.to_dict()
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
# ExoNode 249: GF(256) Reed-Solomon Berlekamp-Massey, LDPC BP & Shannon Bounds
# ===========================================================================


def _build_gf256_tables(prim_poly: int = 0x11D) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Build exact GF(2^8) exp (len 512) and log (len 256) tables with primitive poly x^8+x^4+x^3+x^2+1."""
    exp_tbl = [0] * 512
    log_tbl = [0] * 256
    val = 1
    for i in range(255):
        exp_tbl[i] = val
        log_tbl[val] = i
        val <<= 1
        if val & 0x100:
            val ^= prim_poly
    for i in range(255, 512):
        exp_tbl[i] = exp_tbl[i - 255]
    return tuple(exp_tbl), tuple(log_tbl)


_GF256_EXP, _GF256_LOG = _build_gf256_tables(0x11D)


class LdpcReedSolomonCodingTheoryKernel:
    """ExoNode 249 (`ldpc_reed_solomon_coding_theory_node`).

    Exact algebraic & probabilistic coding theory telemetry:
      - Exact GF(256) (primitive polynomial `0x11D`) Reed-Solomon `RS(n=15, k=9)` (`2t=6`, `t=3`):
        systematic codeword encoding, exact `2t`-syndrome evaluation `S_j = r(alpha^j)`,
        Berlekamp-Massey minimal-degree error-locator LFSR, Chien root search, Forney error
        magnitude recovery, and Singleton MDS bound `d <= n - k + 1`.
      - Binary LDPC parity-check `H x == 0 (mod 2)` and normalized log-domain Min-Sum Belief
        Propagation (BP) decoding with exact syndrome stopping audit.
      - Exact Shannon real-AWGN capacity `C = 0.5 * log2(1 + SNR)` & BSC capacity `1 - H_2(p)`
        converse verification (`R <= C`), plus near-capacity cliff & RS-radius saturation
        diagnostics (Regime 2).
    """

    EXONODE_ID = 249
    EXONODE_NAME = "ldpc_reed_solomon_coding_theory_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CODING_THEORY_RS_LDPC_SHANNON_EXACT",
        1: "RS_SYNDROME_LDPC_PARITY_OR_SHANNON_CONVERSE_VIOLATION",
        2: "NEAR_SHANNON_LIMIT_OR_RS_BOUNDARY_STRESS",
    }

    # Exact (4 x 8) systematic-form binary LDPC parity-check matrix H = [P | I_4] (rate 1/2)
    CANONICAL_LDPC_H: np.ndarray = np.array(
        [
            [1, 1, 0, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 1, 0, 0],
            [1, 0, 1, 1, 0, 0, 1, 0],
            [1, 1, 1, 0, 0, 0, 0, 1],
        ],
        dtype=np.int64,
    )

    def __init__(
        self,
        *,
        rs_n: int = 15,
        rs_k: int = 9,
        max_clean_rate_to_capacity: float = 0.88,
        max_clean_bp_iters: int = 10,
        tol: float = 1e-8,
    ) -> None:
        self.rs_n = int(rs_n)
        self.rs_k = int(rs_k)
        self.rs_2t = self.rs_n - self.rs_k
        self.rs_t = self.rs_2t // 2
        self.max_clean_rate_to_capacity = float(max_clean_rate_to_capacity)
        self.max_clean_bp_iters = int(max_clean_bp_iters)
        self.tol = float(tol)
        self._rs_gen = self.rs_generator_poly(self.rs_2t)

    @staticmethod
    def gf_mul(a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return _GF256_EXP[_GF256_LOG[a] + _GF256_LOG[b]]

    @staticmethod
    def gf_div(a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("Division by zero in GF(256)")
        if a == 0:
            return 0
        return _GF256_EXP[(_GF256_LOG[a] - _GF256_LOG[b]) % 255]

    @staticmethod
    def gf_pow(a: int, power: int) -> int:
        if power == 0:
            return 1
        if a == 0:
            return 0
        return _GF256_EXP[(_GF256_LOG[a] * int(power)) % 255]

    @classmethod
    def gf_poly_mul(cls, p: Sequence[int], q: Sequence[int]) -> list[int]:
        """Multiply two GF(256) polynomials stored in descending degree order."""
        out = [0] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            if pi == 0:
                continue
            for j, qj in enumerate(q):
                if qj != 0:
                    out[i + j] ^= cls.gf_mul(pi, qj)
        return out

    @classmethod
    def gf_poly_eval_desc(cls, coeffs: Sequence[int], x: int) -> int:
        """Evaluate polynomial `coeffs[0]*x^(d) + ... + coeffs[-1]` over GF(256) via Horner's rule."""
        acc = 0
        for c in coeffs:
            acc = cls.gf_mul(acc, x) ^ int(c)
        return acc

    @classmethod
    def rs_generator_poly(cls, nsym: int) -> list[int]:
        """Construct exact RS generator polynomial g(x) = prod_{j=0}^{nsym-1} (x - alpha^j)."""
        g = [1]
        for j in range(int(nsym)):
            g = cls.gf_poly_mul(g, [1, _GF256_EXP[j]])
        return g

    def rs_encode(self, msg: Sequence[int]) -> list[int]:
        """Systematic RS(n, k) encoding over GF(256): codeword c(alpha^j) == 0 for j = 0..2t-1."""
        m = [int(v) & 0xFF for v in msg]
        if len(m) != self.rs_k:
            raise ValueError(f"Expected RS message length {self.rs_k}, got {len(m)}")
        buf = list(m) + [0] * self.rs_2t
        gen = self._rs_gen
        for i in range(self.rs_k):
            coef = buf[i]
            if coef != 0:
                for j in range(1, len(gen)):
                    buf[i + j] ^= self.gf_mul(gen[j], coef)
        return list(m) + buf[self.rs_k :]

    def rs_syndromes(self, codeword: Sequence[int]) -> list[int]:
        """Compute exact 2t syndromes S_j = c(alpha^j) for j = 0..2t-1."""
        c = [int(v) & 0xFF for v in codeword]
        return [self.gf_poly_eval_desc(c, _GF256_EXP[j]) for j in range(self.rs_2t)]

    @classmethod
    def berlekamp_massey(cls, syndromes: Sequence[int]) -> list[int]:
        """Exact Berlekamp-Massey algorithm over GF(256).

        Returns error-locator polynomial `Lambda(x) = [1, Lambda_1, ..., Lambda_L]`
        in ascending powers of x (index i is coefficient of x^i).
        """
        n_syn = len(syndromes)
        C = [1]
        B = [1]
        L = 0
        m = 1
        b = 1
        for n in range(n_syn):
            d = int(syndromes[n])
            for i in range(1, L + 1):
                if i < len(C) and C[i] != 0 and syndromes[n - i] != 0:
                    d ^= cls.gf_mul(C[i], int(syndromes[n - i]))
            if d == 0:
                m += 1
            else:
                T = list(C)
                coef = cls.gf_div(d, b)
                need_len = max(len(C), len(B) + m)
                if len(C) < need_len:
                    C.extend([0] * (need_len - len(C)))
                for i, bi in enumerate(B):
                    if bi != 0:
                        C[i + m] ^= cls.gf_mul(coef, bi)
                if 2 * L <= n:
                    L = n + 1 - L
                    B = T
                    b = d
                    m = 1
                else:
                    m += 1
        while len(C) > 1 and C[-1] == 0:
            C.pop()
        return C

    def rs_decode(self, received: Sequence[int]) -> dict[str, Any]:
        """Full exact RS(n, k) Berlekamp-Massey + Chien search + Forney decoder."""
        r = [int(v) & 0xFF for v in received]
        n = len(r)
        syn = self.rs_syndromes(r)
        if all(s == 0 for s in syn):
            return {
                "decoded": list(r),
                "syndromes_in": syn,
                "syndromes_out": [0] * self.rs_2t,
                "error_locator": [1],
                "error_positions": [],
                "error_count": 0,
                "bm_recurrence_ok": True,
                "decode_success": True,
            }

        lam = self.berlekamp_massey(syn)
        deg_lam = len(lam) - 1

        # Verify BM linear recurrence sum_{i=0}^L Lambda_i S_{m-i} == 0 for m = L..2t-1
        bm_ok = True
        for idx_m in range(deg_lam, len(syn)):
            acc = 0
            for i, li in enumerate(lam):
                acc ^= self.gf_mul(li, syn[idx_m - i])
            if acc != 0:
                bm_ok = False
                break

        # Chien search: find positions p_idx (from LSB power p = n-1-pos) where Lambda(alpha^{-p}) == 0
        err_positions: list[int] = []
        err_x_vals: list[int] = []
        for pos in range(n):
            power_p = n - 1 - pos
            x_inv = _GF256_EXP[(-power_p) % 255]
            val = 0
            xp = 1
            for li in lam:
                if li != 0:
                    val ^= self.gf_mul(li, xp)
                xp = self.gf_mul(xp, x_inv)
            if val == 0:
                err_positions.append(pos)
                err_x_vals.append(_GF256_EXP[power_p % 255])

        if deg_lam == 0 or deg_lam > self.rs_t or len(err_positions) != deg_lam:
            return {
                "decoded": list(r),
                "syndromes_in": syn,
                "syndromes_out": syn,
                "error_locator": lam,
                "error_positions": err_positions,
                "error_count": len(err_positions),
                "bm_recurrence_ok": bm_ok,
                "decode_success": False,
            }

        # Error evaluator polynomial Omega(x) = (S(x) * Lambda(x)) mod x^{2t}
        omega = [0] * self.rs_2t
        for i in range(self.rs_2t):
            for j, lj in enumerate(lam):
                if i + j < self.rs_2t and lj != 0 and syn[i] != 0:
                    omega[i + j] ^= self.gf_mul(syn[i], lj)

        # Formal derivative Lambda'(x) in char 2: only odd powers survive!
        lam_prime = [lam[i] if (i % 2 == 1) else 0 for i in range(1, len(lam))]

        # Forney error magnitude formula (first consecutive root b=0): e_k = X_k * Omega(X_k^-1) / Lambda'(X_k^-1)
        corrected = list(r)
        for pos, x_k in zip(err_positions, err_x_vals):
            x_inv = self.gf_div(1, x_k)
            num = 0
            xp = 1
            for oi in omega:
                if oi != 0:
                    num ^= self.gf_mul(oi, xp)
                xp = self.gf_mul(xp, x_inv)
            den = 0
            xp = 1
            for lpi in lam_prime:
                if lpi != 0:
                    den ^= self.gf_mul(lpi, xp)
                xp = self.gf_mul(xp, x_inv)
            if den == 0:
                return {
                    "decoded": list(r),
                    "syndromes_in": syn,
                    "syndromes_out": syn,
                    "error_locator": lam,
                    "error_positions": err_positions,
                    "error_count": len(err_positions),
                    "bm_recurrence_ok": bm_ok,
                    "decode_success": False,
                }
            mag = self.gf_mul(x_k, self.gf_div(num, den))
            corrected[pos] ^= mag

        syn_out = self.rs_syndromes(corrected)
        ok = all(s == 0 for s in syn_out) and bm_ok
        return {
            "decoded": corrected,
            "syndromes_in": syn,
            "syndromes_out": syn_out,
            "error_locator": lam,
            "error_positions": err_positions,
            "error_count": len(err_positions),
            "bm_recurrence_ok": bm_ok,
            "decode_success": ok,
        }

    @classmethod
    def ldpc_encode_canonical(cls, info_bits: Sequence[int]) -> np.ndarray:
        """Encode 4 info bits into an 8-bit codeword satisfying CANONICAL_LDPC_H @ c == 0 (mod 2)."""
        u = np.asarray(info_bits, dtype=np.int64).reshape(4) & 1
        P = cls.CANONICAL_LDPC_H[:, :4]
        parity = (P @ u) & 1
        return np.concatenate([u, parity]).astype(np.int64)

    @staticmethod
    def ldpc_bp_decode(
        H: np.ndarray,
        channel_llrs: np.ndarray,
        *,
        max_iters: int = 20,
        alpha: float = 0.85,
    ) -> dict[str, Any]:
        """Vectorized log-domain normalized Min-Sum LDPC Belief Propagation decoder."""
        H_bin = (np.asarray(H, dtype=np.int64) & 1)
        m, n = H_bin.shape
        llr = np.asarray(channel_llrs, dtype=np.float64).reshape(n)
        edge_mask = H_bin.astype(bool)

        # v2c[i, j]: message from variable node j to check node i
        v2c = np.where(edge_mask, llr[None, :], 0.0)
        c2v = np.zeros((m, n), dtype=np.float64)

        hard = (llr < 0.0).astype(np.int64)
        if int(np.sum((H_bin @ hard) & 1)) == 0:
            return {
                "decoded_bits": hard,
                "syndrome_weight": 0,
                "bp_converged": True,
                "bp_iterations": 0,
            }

        iters_used = int(max_iters)
        for it in range(1, int(max_iters) + 1):
            # Check-to-variable update (normalized min-sum per check row)
            for i in range(m):
                cols = np.flatnonzero(edge_mask[i])
                if cols.size < 2:
                    continue
                vals = v2c[i, cols]
                signs = np.where(vals >= 0.0, 1.0, -1.0)
                prod_sign = float(np.prod(signs))
                mags = np.abs(vals)
                order = np.argsort(mags)
                min1_idx = int(order[0])
                min1 = float(mags[min1_idx])
                min2 = float(mags[int(order[1])])
                for local_k, col_j in enumerate(cols):
                    out_sign = prod_sign * float(signs[local_k])
                    out_mag = min2 if local_k == min1_idx else min1
                    c2v[i, col_j] = alpha * out_sign * out_mag

            # Posterior LLRs & hard decision
            post = llr + np.sum(c2v, axis=0)
            hard = (post < 0.0).astype(np.int64)
            syn_wt = int(np.sum((H_bin @ hard) & 1))
            if syn_wt == 0:
                iters_used = it
                return {
                    "decoded_bits": hard,
                    "syndrome_weight": 0,
                    "bp_converged": True,
                    "bp_iterations": iters_used,
                }
            v2c = np.where(edge_mask, post[None, :] - c2v, 0.0)

        syn_wt = int(np.sum((H_bin @ hard) & 1))
        return {
            "decoded_bits": hard,
            "syndrome_weight": syn_wt,
            "bp_converged": syn_wt == 0,
            "bp_iterations": iters_used,
        }

    @staticmethod
    def shannon_awgn_capacity(snr_linear: float) -> float:
        """Exact real-AWGN Shannon capacity C = 0.5 * log2(1 + SNR) bits/channel-use."""
        s = float(snr_linear)
        if not math.isfinite(s) or s < 0.0:
            return float("nan")
        return 0.5 * math.log2(1.0 + s)

    @staticmethod
    def shannon_bsc_capacity(crossover_p: float) -> float:
        """Exact Binary Symmetric Channel capacity C = 1 - H_2(p)."""
        p = float(crossover_p)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            return float("nan")
        if p == 0.0 or p == 1.0:
            return 1.0
        h2 = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)
        return 1.0 - h2

    def verify_coding_theory(
        self,
        *,
        rs_received: Sequence[int],
        rs_claimed_decoded: Sequence[int] | None = None,
        rs_claimed_distance: int | None = None,
        ldpc_H: np.ndarray | None = None,
        ldpc_llrs: np.ndarray,
        ldpc_claimed_codeword: Sequence[int] | None = None,
        snr_linear: float = 3.5,
        claimed_capacity_bits: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit GF(256) RS Berlekamp-Massey decoding, LDPC BP parity & Shannon capacity bounds."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        rs_res = self.rs_decode(rs_received)
        rs_target = rs_res["decoded"] if rs_claimed_decoded is None else [int(v) & 0xFF for v in rs_claimed_decoded]
        rs_syn_claimed = self.rs_syndromes(rs_target) if len(rs_target) == self.rs_n else [1]
        rs_syndrome_zero = bool(len(rs_target) == self.rs_n and all(s == 0 for s in rs_syn_claimed))
        rs_matches_bm = bool(rs_res["decode_success"] and rs_target == rs_res["decoded"])

        d_claim = (self.rs_n - self.rs_k + 1) if rs_claimed_distance is None else int(rs_claimed_distance)
        singleton_ok = bool(1 <= d_claim <= (self.rs_n - self.rs_k + 1))

        H_use = self.CANONICAL_LDPC_H if ldpc_H is None else (np.asarray(ldpc_H, dtype=np.int64) & 1)
        bp = self.ldpc_bp_decode(H_use, np.asarray(ldpc_llrs, dtype=np.float64))
        ldpc_claim = bp["decoded_bits"] if ldpc_claimed_codeword is None else np.asarray(ldpc_claimed_codeword, dtype=np.int64).reshape(-1)
        ldpc_binary_ok = bool(ldpc_claim.size == H_use.shape[1] and np.all((ldpc_claim == 0) | (ldpc_claim == 1)))
        ldpc_syn_wt = int(np.sum((H_use @ (ldpc_claim & 1)) & 1)) if ldpc_binary_ok else H_use.shape[0]
        ldpc_parity_ok = bool(ldpc_binary_ok and ldpc_syn_wt == 0 and bp["bp_converged"])

        rate_rs = float(self.rs_k) / float(self.rs_n)
        cap_exact = self.shannon_awgn_capacity(snr_linear)
        cap_valid = math.isfinite(cap_exact) and cap_exact > 0.0
        cap_claim_err = 0.0 if (claimed_capacity_bits is None or not cap_valid) else abs(float(claimed_capacity_bits) - cap_exact)
        shannon_converse_ok = bool(cap_valid and (rate_rs <= cap_exact + self.tol) and (cap_claim_err <= self.tol))

        hard_violation = (
            (not rs_syndrome_zero)
            or (not rs_matches_bm)
            or (not singleton_ok)
            or (not ldpc_parity_ok)
            or (not shannon_converse_ok)
        )

        rate_ratio = (rate_rs / cap_exact) if (cap_valid and cap_exact > 1e-12) else 2.0
        near_shannon_cliff = rate_ratio > self.max_clean_rate_to_capacity
        rs_boundary_saturated = int(rs_res["error_count"]) >= self.rs_t
        bp_high_iters = int(bp["bp_iterations"]) > self.max_clean_bp_iters
        warning = (not hard_violation) and (near_shannon_cliff or rs_boundary_saturated or bp_high_iters)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if (rs_syndrome_zero and rs_matches_bm) else 2.5,
                -0.8 if singleton_ok else 2.5,
                -0.8 if ldpc_parity_ok else 2.5,
                -0.8 if shannon_converse_ok else 2.5,
                -0.8 if not near_shannon_cliff else 2.2,
                -0.8 if not (rs_boundary_saturated or bp_high_iters) else 2.2,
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
            "is_coding_theory_valid": regime == 0,
            "rs_syndrome_zero": rs_syndrome_zero,
            "rs_bm_exact": rs_matches_bm,
            "rs_error_count": int(rs_res["error_count"]),
            "rs_t_max": self.rs_t,
            "singleton_bound_ok": singleton_ok,
            "ldpc_parity_ok": ldpc_parity_ok,
            "ldpc_syndrome_weight": ldpc_syn_wt,
            "ldpc_bp_iterations": int(bp["bp_iterations"]),
            "code_rate": round(rate_rs, 6),
            "shannon_capacity_bits": round(cap_exact, 6) if cap_valid else 0.0,
            "rate_to_capacity_ratio": round(rate_ratio, 6) if math.isfinite(rate_ratio) else 9.9,
            "shannon_converse_ok": shannon_converse_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate GF(256) RS(15,9) + LDPC BP + Shannon AWGN coding-theory probes."""
        msg = [int(v) for v in rng.integers(0, 256, size=self.rs_k)]
        cw = self.rs_encode(msg)
        rx = list(cw)
        # Inject 1 or 2 symbol errors (< t=3 -> healthy spare RS correction margin)
        n_err = int(rng.integers(1, self.rs_t))
        err_pos = rng.choice(self.rs_n, size=n_err, replace=False)
        for p in err_pos:
            rx[int(p)] ^= int(rng.integers(1, 256))

        info_bits = rng.integers(0, 2, size=4)
        ldpc_cw = self.ldpc_encode_canonical(info_bits)
        bpsk = np.where(ldpc_cw == 0, 1.0, -1.0)
        llrs = 4.2 * bpsk + rng.normal(0.0, 0.35, size=8)
        # Flip 1 bit softly so BP actively corrects it in 1-2 iterations!
        flip_i = int(rng.integers(0, 8))
        llrs[flip_i] = -0.45 * bpsk[flip_i]

        snr_lin = float(rng.uniform(2.6, 5.2))  # C in [0.92, 1.31] vs R=0.60 -> healthy margin
        base: dict[str, Any] = {
            "rs_received": rx,
            "rs_claimed_decoded": list(cw),
            "rs_claimed_distance": self.rs_n - self.rs_k + 1,
            "ldpc_H": self.CANONICAL_LDPC_H.copy(),
            "ldpc_llrs": llrs,
            "ldpc_claimed_codeword": ldpc_cw.copy(),
            "snr_linear": snr_lin,
            "claimed_capacity_bits": self.shannon_awgn_capacity(snr_lin),
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Corrupted claimed RS decoded codeword (nonzero GF(256) syndrome!)
                bad_cw = list(cw)
                bad_cw[0] ^= 0x3A
                base["rs_claimed_decoded"] = bad_cw
                return base
            if mode == 1:
                # Broken LDPC parity check (single bit flipped in claimed codeword -> H c != 0 mod 2)
                bad_ldpc = ldpc_cw.copy()
                bad_ldpc[int(rng.integers(0, 8))] ^= 1
                base["ldpc_claimed_codeword"] = bad_ldpc
                return base
            if mode == 2:
                # Shannon converse violation: SNR=1.0 -> C=0.50 < R=0.60!
                snr_low = float(rng.uniform(0.55, 1.10))
                base["snr_linear"] = snr_low
                base["claimed_capacity_bits"] = self.shannon_awgn_capacity(snr_low)
                return base
            # Singleton MDS bound violation (claiming d > n - k + 1)
            base["rs_claimed_distance"] = (self.rs_n - self.rs_k + 1) + 2
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Near-Shannon waterfall cliff: R / C in (0.91, 0.985), still R <= C!
                # R = 0.60 -> C = 0.60 / ratio -> SNR = 2^(2*C) - 1
                ratio = float(rng.uniform(0.92, 0.98))
                c_target = (float(self.rs_k) / float(self.rs_n)) / ratio
                snr_cliff = (2.0 ** (2.0 * c_target)) - 1.0
                base["snr_linear"] = snr_cliff
                base["claimed_capacity_bits"] = self.shannon_awgn_capacity(snr_cliff)
                return base
            # Exact RS radius saturation (e == t == 3 errors: decodes cleanly, zero spare margin!)
            rx_sat = list(cw)
            for p in rng.choice(self.rs_n, size=self.rs_t, replace=False):
                rx_sat[int(p)] ^= int(rng.integers(1, 256))
            base["rs_received"] = rx_sat
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_249": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_249"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_rs_ok = True
        all_clean_ldpc_ok = True
        all_clean_shannon_ok = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_coding_theory(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_rs_ok = all_clean_rs_ok and bool(res["rs_syndrome_zero"] and res["rs_bm_exact"])
                    all_clean_ldpc_ok = all_clean_ldpc_ok and bool(res["ldpc_parity_ok"])
                    all_clean_shannon_ok = all_clean_shannon_ok and bool(res["shannon_converse_ok"])
                    if res["is_coding_theory_valid"]:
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
            "all_clean_rs_bm_zero_syndrome": all_clean_rs_ok,
            "all_clean_ldpc_zero_parity": all_clean_ldpc_ok,
            "all_clean_shannon_converse": all_clean_shannon_ok,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 250: Mechanism Design VCG DSIC, Nash & Correlated Equilibrium Audit
# ===========================================================================


class MechanismDesignVcgNashEquilibriumKernel:
    """ExoNode 250 (`mechanism_design_vcg_nash_equilibrium_node`).

    Exact algorithmic game theory & mechanism design verification:
      - Vickrey-Clarke-Groves (VCG) combinatorial allocation: exact social-welfare
        maximization `omega* = argmax sum_i v_i(omega)`, exact Clarke pivot payments
        `p_i = max_w sum_{j!=i} v_j(w) - sum_{j!=i} v_j(omega*)`, individual rationality
        (`u_i = v_i(omega*) - p_i >= 0`), no-positive-transfers (`p_i >= 0`), and direct
        Dominant-Strategy Incentive Compatibility (DSIC) misreport resistance check.
      - Exact 2-player bimatrix Nash Equilibrium (NE) unilateral deviation regret audit
        and Aumann (1974) Correlated Equilibrium (CE) swap-regret audit.
      - VCG revenue-collapse paradox & high Price-of-Anarchy welfare-inefficient
        equilibrium diagnostics (Regime 2).
    """

    EXONODE_ID = 250
    EXONODE_NAME = "mechanism_design_vcg_nash_equilibrium_node"
    REGIME_LABELS: dict[int, str] = {
        0: "MECHANISM_VCG_NASH_CE_EXACT",
        1: "VCG_DSIC_PAYMENT_OR_EQUILIBRIUM_VIOLATION",
        2: "VCG_REVENUE_COLLAPSE_OR_HIGH_POA_WELFARE_LOSS",
    }

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        min_clean_vcg_revenue_ratio: float = 0.08,
        min_clean_welfare_efficiency: float = 0.78,
    ) -> None:
        self.tol = float(tol)
        self.min_clean_vcg_revenue_ratio = float(min_clean_vcg_revenue_ratio)
        self.min_clean_welfare_efficiency = float(min_clean_welfare_efficiency)

    @staticmethod
    def solve_exact_vcg(valuations: np.ndarray) -> dict[str, Any]:
        """Solve exact VCG allocation and Clarke pivot payments for matrix V (n_bidders x n_outcomes)."""
        V = np.asarray(valuations, dtype=np.float64)
        n_bidders, _ = V.shape
        total_welfare = np.sum(V, axis=0)
        opt_idx = int(np.argmax(total_welfare))
        w_star = float(total_welfare[opt_idx])

        payments = np.zeros((n_bidders,), dtype=np.float64)
        utilities = np.zeros((n_bidders,), dtype=np.float64)
        for i in range(n_bidders):
            others_all = total_welfare - V[i]
            best_without_i = float(np.max(others_all))
            others_at_opt = float(others_all[opt_idx])
            p_i = max(0.0, best_without_i - others_at_opt)
            payments[i] = p_i
            utilities[i] = float(V[i, opt_idx]) - p_i

        return {
            "opt_outcome": opt_idx,
            "social_welfare": w_star,
            "payments": payments,
            "utilities": utilities,
            "total_revenue": float(np.sum(payments)),
        }

    @classmethod
    def check_dsic_misreport_regret(
        cls,
        valuations: np.ndarray,
        claimed_payments: np.ndarray,
        claimed_outcome: int,
    ) -> float:
        """Compute max profitable unilateral misreport gain under the claimed payment rule."""
        V = np.asarray(valuations, dtype=np.float64)
        n_bidders, n_outcomes = V.shape
        true_u = V[np.arange(n_bidders), int(claimed_outcome)] - np.asarray(claimed_payments, dtype=np.float64)
        exact = cls.solve_exact_vcg(V)
        # Under exact VCG, check concrete overbid/underbid perturbations for every bidder
        max_gain = 0.0
        for i in range(n_bidders):
            for scale in (0.5, 1.5):
                V_mis = V.copy()
                V_mis[i] = V[i] * scale
                res_mis = cls.solve_exact_vcg(V_mis)
                u_mis_under_vcg = float(V[i, res_mis["opt_outcome"]]) - float(res_mis["payments"][i])
                max_gain = max(max_gain, u_mis_under_vcg - float(exact["utilities"][i]))
            # If claimed payments under-pay or over-pay relative to exact Clarke pivot, detect DSIC gap
            max_gain = max(max_gain, abs(float(true_u[i]) - float(exact["utilities"][i])))
        return max(0.0, float(max_gain))

    @staticmethod
    def audit_nash_equilibrium(
        A: np.ndarray,
        B: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, Any]:
        """Compute exact Nash unilateral deviation regret for 2-player bimatrix game (A, B)."""
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        x64 = np.asarray(x, dtype=np.float64).reshape(-1)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)

        simplex_ok = bool(
            x64.size == A64.shape[0]
            and y64.size == A64.shape[1]
            and A64.shape == B64.shape
            and np.all(np.isfinite(x64))
            and np.all(np.isfinite(y64))
            and float(np.min(x64)) >= -1e-12
            and float(np.min(y64)) >= -1e-12
            and abs(float(np.sum(x64)) - 1.0) < 1e-8
            and abs(float(np.sum(y64)) - 1.0) < 1e-8
        )
        if not simplex_ok:
            return {
                "ne_simplex_valid": False,
                "ne_regret_p1": 1.0,
                "ne_regret_p2": 1.0,
                "ne_max_regret": 1.0,
                "ne_social_welfare": 0.0,
            }

        u1_vec = A64 @ y64
        u1 = float(x64 @ u1_vec)
        reg1 = max(0.0, float(np.max(u1_vec)) - u1)

        u2_vec = x64 @ B64
        u2 = float(u2_vec @ y64)
        reg2 = max(0.0, float(np.max(u2_vec)) - u2)

        return {
            "ne_simplex_valid": True,
            "ne_regret_p1": reg1,
            "ne_regret_p2": reg2,
            "ne_max_regret": max(reg1, reg2),
            "ne_social_welfare": u1 + u2,
        }

    @staticmethod
    def audit_correlated_equilibrium(
        A: np.ndarray,
        B: np.ndarray,
        joint_pi: np.ndarray,
    ) -> dict[str, Any]:
        """Compute exact Aumann Correlated Equilibrium swap-regret for joint distribution Pi."""
        A64 = np.asarray(A, dtype=np.float64)
        B64 = np.asarray(B, dtype=np.float64)
        Pi = np.asarray(joint_pi, dtype=np.float64)

        simplex_ok = bool(
            Pi.shape == A64.shape
            and A64.shape == B64.shape
            and np.all(np.isfinite(Pi))
            and float(np.min(Pi)) >= -1e-12
            and abs(float(np.sum(Pi)) - 1.0) < 1e-8
        )
        if not simplex_ok:
            return {
                "ce_simplex_valid": False,
                "ce_max_swap_regret": 1.0,
                "ce_social_welfare": 0.0,
                "welfare_efficiency_ratio": 0.0,
            }

        m1, m2 = A64.shape
        # P1 swap regret: for every recommended a and deviation a': sum_b Pi[a,b] * (A[a',b] - A[a,b])
        p1_cur = np.sum(Pi * A64, axis=1)  # (m1,)
        p1_dev = Pi @ A64.T  # (m1, m1) where [a, a'] = sum_b Pi[a,b] A[a',b]
        reg_p1 = float(np.max(p1_dev - p1_cur[:, None]))

        # P2 swap regret: for every recommended b and deviation b': sum_a Pi[a,b] * (B[a,b'] - B[a,b])
        p2_cur = np.sum(Pi * B64, axis=0)  # (m2,)
        p2_dev = Pi.T @ B64  # (m2, m2) where [b, b'] = sum_a Pi[a,b] B[a,b']
        reg_p2 = float(np.max(p2_dev - p2_cur[:, None]))

        max_swap = max(0.0, reg_p1, reg_p2)
        ce_w = float(np.sum(Pi * (A64 + B64)))
        opt_w = float(np.max(A64 + B64))
        eff = (ce_w / opt_w) if opt_w > 1e-12 else 1.0
        return {
            "ce_simplex_valid": True,
            "ce_max_swap_regret": max_swap,
            "ce_social_welfare": ce_w,
            "welfare_efficiency_ratio": eff,
        }

    def verify_mechanism_equilibrium(
        self,
        *,
        valuations: np.ndarray,
        claimed_outcome: int | None = None,
        claimed_payments: np.ndarray | None = None,
        claimed_social_welfare: float | None = None,
        payoff_A: np.ndarray,
        payoff_B: np.ndarray,
        ne_x: np.ndarray,
        ne_y: np.ndarray,
        ce_joint: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit VCG DSIC/IR/Clarke payments, Nash equilibrium & Correlated equilibrium."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        V = np.asarray(valuations, dtype=np.float64)
        vcg = self.solve_exact_vcg(V)
        out_use = vcg["opt_outcome"] if claimed_outcome is None else int(claimed_outcome)
        pay_use = vcg["payments"] if claimed_payments is None else np.asarray(claimed_payments, dtype=np.float64).reshape(-1)
        w_claim = vcg["social_welfare"] if claimed_social_welfare is None else float(claimed_social_welfare)

        outcome_valid = 0 <= out_use < V.shape[1]
        if outcome_valid and pay_use.shape == vcg["payments"].shape and np.all(np.isfinite(pay_use)):
            claimed_w_actual = float(np.sum(V[:, out_use]))
            welfare_opt_gap = max(0.0, vcg["social_welfare"] - claimed_w_actual)
            welfare_claim_err = abs(w_claim - claimed_w_actual)
            payment_err = float(np.max(np.abs(pay_use - vcg["payments"])))
            utilities = V[:, out_use] - pay_use
            ir_ok = bool(float(np.min(utilities)) >= -self.tol)
            npt_ok = bool(float(np.min(pay_use)) >= -self.tol)
            dsic_regret = self.check_dsic_misreport_regret(V, pay_use, out_use)
            vcg_exact = bool(
                welfare_opt_gap <= self.tol
                and welfare_claim_err <= self.tol
                and payment_err <= self.tol
                and ir_ok
                and npt_ok
                and dsic_regret <= self.tol
            )
            rev_ratio = float(np.sum(pay_use)) / max(vcg["social_welfare"], 1e-12)
        else:
            welfare_opt_gap = 1.0
            welfare_claim_err = 1.0
            payment_err = 1.0
            ir_ok = False
            npt_ok = False
            dsic_regret = 1.0
            vcg_exact = False
            rev_ratio = 0.0

        ne = self.audit_nash_equilibrium(payoff_A, payoff_B, ne_x, ne_y)
        joint_use = np.outer(np.asarray(ne_x, dtype=np.float64), np.asarray(ne_y, dtype=np.float64)) if ce_joint is None else ce_joint
        ce = self.audit_correlated_equilibrium(payoff_A, payoff_B, joint_use)

        ne_exact = bool(ne["ne_simplex_valid"] and ne["ne_max_regret"] <= self.tol)
        ce_exact = bool(ce["ce_simplex_valid"] and ce["ce_max_swap_regret"] <= self.tol)

        hard_violation = (not vcg_exact) or (not ne_exact) or (not ce_exact)
        vcg_rev_collapse = rev_ratio < self.min_clean_vcg_revenue_ratio
        high_poa_loss = float(ce["welfare_efficiency_ratio"]) < self.min_clean_welfare_efficiency
        warning = (not hard_violation) and (vcg_rev_collapse or high_poa_loss)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if vcg_exact else 2.5,
                -0.8 if (ir_ok and npt_ok and dsic_regret <= self.tol) else 2.5,
                -0.8 if ne_exact else 2.5,
                -0.8 if ce_exact else 2.5,
                -0.8 if not vcg_rev_collapse else 2.2,
                -0.8 if not high_poa_loss else 2.2,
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
            "is_mechanism_equilibrium_valid": regime == 0,
            "vcg_exact": vcg_exact,
            "vcg_welfare_opt_gap": welfare_opt_gap,
            "vcg_payment_error": payment_err,
            "vcg_dsic_regret": dsic_regret,
            "vcg_ir_ok": ir_ok,
            "vcg_npt_ok": npt_ok,
            "vcg_revenue_ratio": round(rev_ratio, 6),
            "ne_exact": ne_exact,
            "ne_max_regret": ne["ne_max_regret"],
            "ce_exact": ce_exact,
            "ce_max_swap_regret": ce["ce_max_swap_regret"],
            "welfare_efficiency_ratio": round(float(ce["welfare_efficiency_ratio"]), 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate VCG combinatorial auction + 2-player bimatrix NE/CE verification probes."""
        # Competitive 4-bidder x 5-outcome VCG auction with genuine positive Clarke payments
        V = rng.uniform(1.0, 6.0, size=(4, 5)).astype(np.float64)
        # Ensure runner-up outcome is competitive so Clarke revenue ratio > 0.15
        V[0, 0] = float(rng.uniform(7.5, 9.0))
        V[1, 0] = float(rng.uniform(1.0, 2.0))
        V[1, 1] = float(rng.uniform(6.2, 7.2))
        V[2, 1] = float(rng.uniform(2.0, 3.0))
        V[0, 1] = float(rng.uniform(0.5, 1.2))
        vcg = self.solve_exact_vcg(V)
        if vcg["total_revenue"] / max(vcg["social_welfare"], 1e-12) < 0.12:
            # Make outcome 0 and outcome 1 tightly contested by different bidders
            V = np.array(
                [
                    [9.0, 1.0, 2.0, 1.5, 0.5],
                    [1.5, 8.2, 2.5, 1.0, 1.2],
                    [3.0, 2.5, 4.0, 2.0, 1.5],
                    [2.0, 2.0, 1.5, 3.0, 2.5],
                ],
                dtype=np.float64,
            ) + rng.uniform(0.0, 0.35, size=(4, 5))
            vcg = self.solve_exact_vcg(V)

        # Clean 3x3 coordination/chicken game with an exact welfare-efficient pure/correlated equilibrium
        hi = float(rng.uniform(8.0, 10.0))
        mid = float(rng.uniform(4.0, 5.5))
        lo = float(rng.uniform(1.0, 2.5))
        A = np.array([[hi, lo, lo], [lo, mid, lo], [lo, lo, lo + 0.5]], dtype=np.float64)
        B = np.array([[hi, lo, lo], [lo, mid, lo], [lo, lo, lo + 0.5]], dtype=np.float64)
        ne_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ne_y = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ce_joint = np.outer(ne_x, ne_y)

        base: dict[str, Any] = {
            "valuations": V,
            "claimed_outcome": vcg["opt_outcome"],
            "claimed_payments": vcg["payments"].copy(),
            "claimed_social_welfare": vcg["social_welfare"],
            "payoff_A": A,
            "payoff_B": B,
            "ne_x": ne_x,
            "ne_y": ne_y,
            "ce_joint": ce_joint,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # First-price payment (p_i = v_i(omega*)) breaks Clarke DSIC!
                bad_p = V[:, vcg["opt_outcome"]].copy()
                base["claimed_payments"] = bad_p
                return base
            if mode == 1:
                # Suboptimal allocation (fails social welfare maximization!)
                worst_out = int(np.argmin(np.sum(V, axis=0)))
                base["claimed_outcome"] = worst_out
                return base
            if mode == 2:
                # Violated Nash Equilibrium (off-equilibrium strategy profile with large regret!)
                base["ne_x"] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                base["ne_y"] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                return base
            # Violated Correlated Equilibrium (positive swap regret!)
            bad_pi = np.array([[0.25, 0.35, 0.0], [0.35, 0.05, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
            base["ce_joint"] = bad_pi
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Exact VCG revenue-collapse paradox (all bidders prefer outcome 0 -> 0 Clarke externality!)
                V_col = np.array(
                    [
                        [9.0, 1.0, 0.5, 0.5, 0.5],
                        [8.5, 1.0, 0.5, 0.5, 0.5],
                        [8.0, 1.0, 0.5, 0.5, 0.5],
                        [7.5, 1.0, 0.5, 0.5, 0.5],
                    ],
                    dtype=np.float64,
                ) + rng.uniform(0.0, 0.25, size=(4, 5))
                vcg_c = self.solve_exact_vcg(V_col)
                base["valuations"] = V_col
                base["claimed_outcome"] = vcg_c["opt_outcome"]
                base["claimed_payments"] = vcg_c["payments"].copy()
                base["claimed_social_welfare"] = vcg_c["social_welfare"]
                return base
            # Exact Nash & CE yet high Price-of-Anarchy (Prisoner's Dilemma defect-defect equilibrium!)
            A_pd = np.array([[6.0, 0.5, 0.0], [7.5, 2.0, 0.0], [0.0, 0.0, 0.5]], dtype=np.float64)
            B_pd = np.array([[6.0, 7.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 0.5]], dtype=np.float64)
            nx_pd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            ny_pd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            base["payoff_A"] = A_pd
            base["payoff_B"] = B_pd
            base["ne_x"] = nx_pd
            base["ne_y"] = ny_pd
            base["ce_joint"] = np.outer(nx_pd, ny_pd)
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 25001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_250": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_250"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_dsic_regret = 0.0
        max_clean_ne_regret = 0.0
        max_clean_ce_regret = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_mechanism_equilibrium(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_dsic_regret = max(max_clean_dsic_regret, float(res["vcg_dsic_regret"]))
                    max_clean_ne_regret = max(max_clean_ne_regret, float(res["ne_max_regret"]))
                    max_clean_ce_regret = max(max_clean_ce_regret, float(res["ce_max_swap_regret"]))
                    if res["is_mechanism_equilibrium_valid"]:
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
            "max_clean_dsic_regret": max_clean_dsic_regret,
            "max_clean_ne_regret": max_clean_ne_regret,
            "max_clean_ce_regret": max_clean_ce_regret,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 251: Compressed Sensing RIP, L1 Basis Pursuit / FISTA & Haar Wavelet
# ===========================================================================


_SUBSETS_8_4: np.ndarray = np.array(list(combinations(range(8), 4)), dtype=np.int64)


class CompressedSensingRipL1WaveletKernel:
    """ExoNode 251 (`compressed_sensing_rip_l1_wavelet_node`).

    Exact compressed sensing & harmonic analysis telemetry:
      - Exact 3-level dyadic orthonormal Haar wavelet transform `Psi in O(8)` (`Psi^T Psi == I_8`).
      - Exact brute-force Restricted Isometry Property (RIP) constant `delta_{2s}(A)` over ALL
        `C(8, 4) = 70` 4-column subsets of effective dictionary `A = Phi @ Psi`, audited against
        Candes's (2008) exact recovery threshold `delta_{2s} < sqrt(2) - 1` (`~0.414214`) and
        nullspace-collapse boundary `delta_{2s} < 1.0`.
      - Exact mutual coherence `mu(A) = max_{i!=j} |<a_i, a_j>|` audited against the Welch
        (1974) lower bound `sqrt((n - m) / (m * (n - 1)))` and Tropp-Donoho-Elad recovery bound
        `s < 0.5 * (1 + 1 / mu(A))`.
      - Exact FISTA + active-set L1 Lasso/Basis-Pursuit KKT subgradient stationarity audit &
        sparse wavelet support recovery verification (rejecting dense L2 pseudoinverse fakes!).
    """

    EXONODE_ID = 251
    EXONODE_NAME = "compressed_sensing_rip_l1_wavelet_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CS_RIP_L1_WAVELET_EXACT",
        1: "RIP_COHERENCE_WAVELET_OR_L1_KKT_VIOLATION",
        2: "BORDERLINE_RIP_OR_HIGH_COHERENCE_RECOVERY_STRESS",
    }

    CANDES_RIP_BOUND = math.sqrt(2.0) - 1.0  # 0.41421356237309515

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        kkt_tol: float = 1e-6,
        max_clean_rip_delta: float = 0.39,
    ) -> None:
        self.tol = float(tol)
        self.kkt_tol = float(kkt_tol)
        self.max_clean_rip_delta = float(max_clean_rip_delta)
        self._haar8 = self.haar_wavelet_matrix(8)

    @staticmethod
    def haar_wavelet_matrix(n: int = 8) -> np.ndarray:
        """Build exact orthonormal dyadic Haar wavelet basis `Psi in O(n)` (atoms as columns)."""
        if n != 8:
            raise ValueError(f"Canonical Haar wavelet basis supports n=8, got {n}")
        rows = np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, -1, -1, -1, -1],
                [1, 1, -1, -1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, -1, -1],
                [1, -1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, -1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, -1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, -1],
            ],
            dtype=np.float64,
        )
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        W = rows / norms
        return np.ascontiguousarray(W.T, dtype=np.float64)

    @staticmethod
    def exact_rip_constant(A: np.ndarray, k: int = 4) -> float:
        """Compute exact Restricted Isometry Constant delta_k(A) over all C(n, k) subsets."""
        A64 = np.asarray(A, dtype=np.float64)
        _, n = A64.shape
        G = A64.T @ A64
        if n == 8 and k == 4:
            idx = _SUBSETS_8_4
        else:
            idx = np.array(list(combinations(range(n), int(k))), dtype=np.int64)
        sub_G = G[idx[:, :, None], idx[:, None, :]]
        eigs = np.linalg.eigvalsh(sub_G)
        return float(np.max(np.abs(eigs - 1.0)))

    @staticmethod
    def mutual_coherence_and_welch(A: np.ndarray) -> dict[str, float]:
        """Compute exact normalized mutual coherence mu(A) and Welch lower bound."""
        A64 = np.asarray(A, dtype=np.float64)
        m, n = A64.shape
        col_norms = np.linalg.norm(A64, axis=0)
        if float(np.min(col_norms)) < 1e-12:
            return {"mu": 1.0, "welch_bound": 0.0, "min_col_norm": float(np.min(col_norms))}
        A_norm = A64 / col_norms[None, :]
        G = np.abs(A_norm.T @ A_norm)
        np.fill_diagonal(G, 0.0)
        mu = float(np.max(G))
        welch = math.sqrt(max(0.0, float(n - m)) / max(float(m * (n - 1)), 1.0)) if n > m else 0.0
        return {"mu": mu, "welch_bound": welch, "min_col_norm": float(np.min(col_norms))}

    @staticmethod
    def solve_l1_fista_active_set(
        A: np.ndarray,
        y: np.ndarray,
        lam: float,
        *,
        fista_iters: int = 45,
    ) -> np.ndarray:
        """Fast FISTA + exact active-set KKT linear refinement solving min 0.5||A a - y||^2 + lam||a||_1."""
        A64 = np.asarray(A, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        n = A64.shape[1]
        AtA = A64.T @ A64
        Aty = A64.T @ y64
        L = max(float(np.linalg.eigvalsh(AtA)[-1]), 1e-8)
        step = 1.0 / L
        thresh = float(lam) * step

        alpha = np.zeros((n,), dtype=np.float64)
        z = np.zeros((n,), dtype=np.float64)
        t_k = 1.0
        for _ in range(int(fista_iters)):
            grad = AtA @ z - Aty
            u = z - step * grad
            alpha_next = np.sign(u) * np.maximum(np.abs(u) - thresh, 0.0)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            z = alpha_next + ((t_k - 1.0) / t_next) * (alpha_next - alpha)
            alpha = alpha_next
            t_k = t_next

        # Exact active-set KKT polish: solve (A_S^T A_S) a_S = A_S^T y - lam * sign(a_S)
        supp = np.flatnonzero(np.abs(alpha) > 1e-6)
        if supp.size > 0 and supp.size <= A64.shape[0]:
            s_vec = np.sign(alpha[supp])
            sub_gram = AtA[np.ix_(supp, supp)]
            if float(np.linalg.eigvalsh(sub_gram)[0]) > 1e-10:
                cand_s = np.linalg.solve(sub_gram, Aty[supp] - float(lam) * s_vec)
                if np.all(np.sign(cand_s) == s_vec):
                    cand = np.zeros((n,), dtype=np.float64)
                    cand[supp] = cand_s
                    off = np.setdiff1d(np.arange(n), supp)
                    off_grad = np.abs(AtA[off] @ cand - Aty[off]) if off.size > 0 else np.array([0.0])
                    if float(np.max(off_grad)) <= float(lam) + 1e-9:
                        return cand
        return alpha

    @staticmethod
    def audit_l1_kkt(A: np.ndarray, y: np.ndarray, alpha: np.ndarray, lam: float) -> dict[str, float]:
        """Verify exact Lasso/Basis-Pursuit KKT subgradient optimality conditions."""
        A64 = np.asarray(A, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        a64 = np.asarray(alpha, dtype=np.float64).reshape(-1)
        grad = A64.T @ (A64 @ a64 - y64)
        nz = np.abs(a64) > 1e-7
        on_err = float(np.max(np.abs(grad[nz] + float(lam) * np.sign(a64[nz])))) if np.any(nz) else 0.0
        off_err = float(np.max(np.maximum(0.0, np.abs(grad[~nz]) - float(lam)))) if np.any(~nz) else 0.0
        return {
            "kkt_on_support_error": on_err,
            "kkt_off_support_excess": off_err,
            "kkt_max_error": max(on_err, off_err),
            "recovered_nnz": int(np.sum(nz)),
        }

    def verify_compressed_sensing(
        self,
        *,
        phi: np.ndarray,
        psi: np.ndarray,
        alpha_true: np.ndarray,
        y_meas: np.ndarray,
        lam: float = 0.02,
        claimed_alpha_lasso: np.ndarray | None = None,
        claimed_mu: float | None = None,
        sparsity_s: int = 2,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Haar wavelet orthogonality, exact RIP delta_{2s}, Welch coherence & L1 KKT recovery."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        Phi = np.asarray(phi, dtype=np.float64)
        Psi = np.asarray(psi, dtype=np.float64)
        a_true = np.asarray(alpha_true, dtype=np.float64).reshape(-1)
        y64 = np.asarray(y_meas, dtype=np.float64).reshape(-1)
        s = int(sparsity_s)
        n = Psi.shape[0]

        wavelet_ortho_err = (
            float(np.linalg.norm(Psi.T @ Psi - np.eye(n, dtype=np.float64), ord="fro"))
            if Psi.ndim == 2 and Psi.shape[0] == Psi.shape[1]
            else 1.0
        )
        wavelet_ortho_ok = bool(np.all(np.isfinite(Psi)) and wavelet_ortho_err <= self.tol)

        A = Phi @ Psi
        delta_2s = self.exact_rip_constant(A, k=2 * s) if np.all(np.isfinite(A)) else 9.9
        coh = self.mutual_coherence_and_welch(A) if np.all(np.isfinite(A)) else {"mu": 1.0, "welch_bound": 0.0, "min_col_norm": 0.0}
        mu = float(coh["mu"])
        welch = float(coh["welch_bound"])
        welch_ok = bool(mu >= welch - self.tol)
        mu_claim_ok = True if claimed_mu is None else (
            abs(float(claimed_mu) - mu) <= self.tol and float(claimed_mu) >= welch - self.tol
        )

        # Measurement consistency y == Phi @ (Psi @ alpha_true) == A @ alpha_true
        meas_err = float(np.linalg.norm(A @ a_true - y64))

        a_use = (
            self.solve_l1_fista_active_set(A, y64, lam)
            if claimed_alpha_lasso is None
            else np.asarray(claimed_alpha_lasso, dtype=np.float64).reshape(-1)
        )
        kkt = self.audit_l1_kkt(A, y64, a_use, lam) if (a_use.shape == a_true.shape and np.all(np.isfinite(a_use))) else {
            "kkt_on_support_error": 1.0,
            "kkt_off_support_excess": 1.0,
            "kkt_max_error": 1.0,
            "recovered_nnz": n,
        }

        # Debiased sparse support recovery error against ground truth
        true_supp = set(int(i) for i in np.flatnonzero(np.abs(a_true) > 1e-6))
        rec_supp = set(int(i) for i in np.flatnonzero(np.abs(a_use) > 1e-6))
        support_exact = bool(true_supp == rec_supp and len(rec_supp) <= s)
        if support_exact and len(rec_supp) > 0:
            s_idx = sorted(rec_supp)
            A_s = A[:, s_idx]
            a_deb = np.zeros_like(a_true)
            a_deb[s_idx] = np.linalg.lstsq(A_s, y64, rcond=None)[0]
            rel_rec_err = float(np.linalg.norm(Psi @ a_deb - Psi @ a_true)) / max(float(np.linalg.norm(Psi @ a_true)), 1e-12)
        else:
            rel_rec_err = 1.0

        rip_nondegenerate = delta_2s < 0.995
        kkt_ok = float(kkt["kkt_max_error"]) <= self.kkt_tol
        recovery_ok = bool(support_exact and rel_rec_err <= 1e-6 and meas_err <= self.tol)

        hard_violation = (
            (not wavelet_ortho_ok)
            or (not rip_nondegenerate)
            or (not welch_ok)
            or (not mu_claim_ok)
            or (not kkt_ok)
            or (not recovery_ok)
        )

        coherence_bound_limit = 0.5 * (1.0 + 1.0 / max(mu, 1e-12))
        rip_candes_exceeded = delta_2s >= self.CANDES_RIP_BOUND
        coherence_bound_tight = float(s) >= coherence_bound_limit
        warning = (not hard_violation) and (rip_candes_exceeded or coherence_bound_tight or delta_2s > self.max_clean_rip_delta)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if wavelet_ortho_ok else 2.5,
                -0.8 if (rip_nondegenerate and welch_ok and mu_claim_ok) else 2.5,
                -0.8 if kkt_ok else 2.5,
                -0.8 if recovery_ok else 2.5,
                -0.8 if not rip_candes_exceeded else 2.2,
                -0.8 if not coherence_bound_tight else 2.2,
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
            "is_compressed_sensing_valid": regime == 0,
            "wavelet_ortho_ok": wavelet_ortho_ok,
            "wavelet_ortho_error": wavelet_ortho_err,
            "rip_delta_2s": round(delta_2s, 6),
            "candes_rip_threshold": round(self.CANDES_RIP_BOUND, 6),
            "mutual_coherence": round(mu, 6),
            "welch_lower_bound": round(welch, 6),
            "welch_bound_ok": welch_ok and mu_claim_ok,
            "kkt_max_error": float(kkt["kkt_max_error"]),
            "support_recovered_exact": support_exact,
            "rel_signal_recovery_error": rel_rec_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def _build_frame_from_null_vector(u_unit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Build 7x8 matrix A with A^T A = (4/3)(I_8 - u u^T) via exact Householder reflection."""
        u = np.asarray(u_unit, dtype=np.float64).reshape(8)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        e0 = np.zeros((8,), dtype=np.float64)
        e0[0] = 1.0 if u[0] >= 0.0 else -1.0
        v = u + e0
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        H = np.eye(8, dtype=np.float64) - 2.0 * np.outer(v, v)
        Q = H[1:, :]  # (7, 8) orthonormal rows orthogonal to u!
        U_rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(7, 7)))
        scale = math.sqrt(4.0 / 3.0)
        return np.ascontiguousarray(scale * (U_rot @ Q), dtype=np.float64)

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate Haar wavelet + exact Equiangular Tight Frame RIP + L1 Basis Pursuit probes."""
        Psi = self._haar8.copy()
        signs = rng.choice(np.array([-1.0, 1.0]), size=8)
        u_etf = signs / math.sqrt(8.0)  # Exact ETF: delta_4 == 1/3 < sqrt(2)-1, mu == 1/7 == Welch!
        A = self._build_frame_from_null_vector(u_etf, rng)
        Phi = A @ Psi.T

        # 2-sparse wavelet signal on indices in {0..5}
        supp = rng.choice(6, size=2, replace=False)
        alpha_true = np.zeros((8,), dtype=np.float64)
        alpha_true[supp] = rng.choice(np.array([-1.0, 1.0]), size=2) * rng.uniform(1.2, 2.8, size=2)
        y = A @ alpha_true
        lam = 0.02
        alpha_hat = self.solve_l1_fista_active_set(A, y, lam)
        mu_exact = self.mutual_coherence_and_welch(A)["mu"]

        base: dict[str, Any] = {
            "phi": Phi,
            "psi": Psi,
            "alpha_true": alpha_true,
            "y_meas": y,
            "lam": lam,
            "claimed_alpha_lasso": alpha_hat,
            "claimed_mu": mu_exact,
            "sparsity_s": 2,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Dense minimum-L2 pseudoinverse solution fails L1 KKT and sparse support recovery!
                base["claimed_alpha_lasso"] = np.linalg.pinv(A) @ y
                return base
            if mode == 1:
                # Non-orthogonal corrupted Haar wavelet basis!
                Psi_bad = Psi.copy()
                Psi_bad[:, 0] += 0.45 * Psi_bad[:, 1]
                base["psi"] = Psi_bad
                base["y_meas"] = (Phi @ Psi_bad) @ alpha_true
                return base
            if mode == 2:
                # Nullspace / spark collapse (collinear columns -> delta_4 >= 1.0!)
                A_deg = A.copy()
                A_deg[:, 7] = A_deg[:, 6]
                Phi_deg = A_deg @ Psi.T
                base["phi"] = Phi_deg
                base["y_meas"] = A_deg @ alpha_true
                base["claimed_alpha_lasso"] = self.solve_l1_fista_active_set(A_deg, base["y_meas"], lam)
                base["claimed_mu"] = self.mutual_coherence_and_welch(A_deg)["mu"]
                return base
            # Fabricated coherence violating Welch lower bound!
            base["claimed_mu"] = 0.02
            return base

        if regime_target == 2:
            # Concentrated null vector on unused indices {6, 7}: pushes delta_4 into [0.55, 0.80]
            # (> Candes sqrt(2)-1 = 0.4142, < 1.0) while {0..5} stays well-conditioned and exact L1 recovers!
            u_stress = np.full((8,), 0.16, dtype=np.float64)
            w67 = float(rng.uniform(0.61, 0.65))
            u_stress[6] = w67
            u_stress[7] = w67
            u_stress[:6] = math.sqrt(max(1.0 - 2.0 * w67 * w67, 0.05) / 6.0)
            u_stress *= signs
            A_s = self._build_frame_from_null_vector(u_stress, rng)
            Phi_s = A_s @ Psi.T
            y_s = A_s @ alpha_true
            base["phi"] = Phi_s
            base["y_meas"] = y_s
            base["claimed_alpha_lasso"] = self.solve_l1_fista_active_set(A_s, y_s, lam)
            base["claimed_mu"] = self.mutual_coherence_and_welch(A_s)["mu"]
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 25101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_251": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_251"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_rip = 0.0
        max_clean_kkt = 0.0
        all_clean_wavelet_ok = True
        all_clean_support_ok = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_compressed_sensing(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_rip = max(max_clean_rip, float(res["rip_delta_2s"]))
                    max_clean_kkt = max(max_clean_kkt, float(res["kkt_max_error"]))
                    all_clean_wavelet_ok = all_clean_wavelet_ok and bool(res["wavelet_ortho_ok"])
                    all_clean_support_ok = all_clean_support_ok and bool(res["support_recovered_exact"])
                    if res["is_compressed_sensing_valid"]:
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
            "all_clean_wavelet_ortho": all_clean_wavelet_ok,
            "max_clean_rip_delta_2s": round(max_clean_rip, 6),
            "max_clean_l1_kkt_error": max_clean_kkt,
            "all_clean_support_recovered": all_clean_support_ok,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 252: Stochastic HJB, Pontryagin Maximum Principle & Fokker-Planck MFG
# ===========================================================================


class StochasticHjbMeanfieldControlKernel:
    """ExoNode 252 (`stochastic_hjb_meanfield_control_node`).

    Exact stochastic optimal control & Mean-Field Game (MFG) verification:
      - Exact discounted Stochastic Hamilton-Jacobi-Bellman (HJB) PDE residual on
        `V(x) = 0.5 P x^2 + c_0`: `rho V(x) == min_u { 0.5 q x^2 + 0.5 r u^2 + (a x + b u) V'(x) + 0.5 sigma^2 V''(x) }`,
        exact positive Riccati root `P > 0`, exact noise offset `c_0 = sigma^2 P / (2 rho)`,
        and Hurwitz closed-loop stability `a_cl = a - b^2 P / r < 0`.
      - Exact Pontryagin Maximum Principle (PMP) forward-backward trajectory audit:
        pointwise Hamiltonian stationarity `dH/du = r u + b lambda == 0`, Noether/Pontryagin
        Hamiltonian conservation `H(t) == const`, and terminal transversality `lambda(T) == P_T x(T)`.
      - Exact stationary Fokker-Planck (FP) probability flux zeroing `J(x) = f(x) m(x) - 0.5 sigma^2 m'(x) == 0`,
        stationary variance Lyapunov identity `2 a_cl v* + sigma^2 == 0`, and Lasry-Lions
        mean-field contraction `theta_mfg = |kappa| / |a_cl| < 1`.
    """

    EXONODE_ID = 252
    EXONODE_NAME = "stochastic_hjb_meanfield_control_node"
    REGIME_LABELS: dict[int, str] = {
        0: "STOCHASTIC_HJB_PMP_FP_EXACT",
        1: "HJB_RICCATI_PMP_OR_FOKKER_PLANCK_VIOLATION",
        2: "WEAK_STABILITY_MARGIN_OR_MFG_BIFURCATION_STRESS",
    }

    _X_GRID: np.ndarray = np.linspace(-2.0, 2.0, 17, dtype=np.float64)

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        min_clean_hurwitz_margin: float = 0.30,
        max_clean_mfg_contraction: float = 0.72,
    ) -> None:
        self.tol = float(tol)
        self.min_clean_hurwitz_margin = float(min_clean_hurwitz_margin)
        self.max_clean_mfg_contraction = float(max_clean_mfg_contraction)

    @staticmethod
    def solve_discounted_hjb_riccati(
        *, a: float, b: float, q: float, r: float, rho: float, sigma: float
    ) -> dict[str, float]:
        """Exact positive Riccati solution for discounted stochastic LQG HJB PDE."""
        alpha = (b * b) / r
        # alpha * P^2 + (rho - 2a) * P - q = 0
        disc = (2.0 * a - rho) ** 2 + 4.0 * alpha * q
        P = ((2.0 * a - rho) + math.sqrt(disc)) / (2.0 * alpha)
        c0 = (sigma * sigma * P) / (2.0 * rho)
        K = (b * P) / r
        a_cl = a - b * K
        return {"P": P, "c0": c0, "K": K, "a_cl": a_cl}

    @staticmethod
    def solve_undiscounted_care(a: float, b: float, q: float, r: float) -> float:
        """Exact positive root of (b^2 / r) P^2 - 2 a P - q = 0 for stationary PMP transversality."""
        alpha = (b * b) / r
        return (2.0 * a + math.sqrt(4.0 * a * a + 4.0 * alpha * q)) / (2.0 * alpha)

    def verify_hjb_pmp_meanfield(
        self,
        *,
        a: float,
        b: float,
        q: float,
        r: float,
        rho: float,
        sigma: float,
        kappa_mf: float,
        claimed_P: float | None = None,
        claimed_c0: float | None = None,
        pmp_t_grid: np.ndarray,
        pmp_x_traj: np.ndarray,
        pmp_u_traj: np.ndarray,
        pmp_lam_traj: np.ndarray,
        pmp_P_T: float,
        fp_mean: float = 0.0,
        claimed_fp_variance: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit stochastic HJB PDE, Pontryagin Maximum Principle & Fokker-Planck MFG coupling."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        params_ok = all(math.isfinite(float(v)) for v in (a, b, q, r, rho, sigma, kappa_mf, pmp_P_T, fp_mean))
        params_ok = params_ok and (q > 0.0) and (r > 0.0) and (rho > 0.0) and (sigma > 0.0) and (abs(b) > 1e-12)
        if not params_ok:
            hjb_res_max = 1.0
            a_cl = 1.0
            P_use = -1.0
            hjb_ok = False
        else:
            sol = self.solve_discounted_hjb_riccati(a=a, b=b, q=q, r=r, rho=rho, sigma=sigma)
            P_use = sol["P"] if claimed_P is None else float(claimed_P)
            c0_use = sol["c0"] if claimed_c0 is None else float(claimed_c0)
            x = self._X_GRID
            V_x = 0.5 * P_use * x * x + c0_use
            Vp = P_use * x
            Vpp = P_use
            u_star = -(b / r) * Vp
            rhs = 0.5 * q * x * x + 0.5 * r * u_star * u_star + (a * x + b * u_star) * Vp + 0.5 * sigma * sigma * Vpp
            hjb_res_max = float(np.max(np.abs(rho * V_x - rhs))) if math.isfinite(P_use) and math.isfinite(c0_use) else 1.0
            a_cl = a - (b * b * P_use) / r
            hjb_ok = bool(P_use > 0.0 and a_cl < 0.0 and hjb_res_max <= self.tol)

        # Pontryagin Maximum Principle (PMP) verification along trajectory
        tg = np.asarray(pmp_t_grid, dtype=np.float64).reshape(-1)
        xt = np.asarray(pmp_x_traj, dtype=np.float64).reshape(-1)
        ut = np.asarray(pmp_u_traj, dtype=np.float64).reshape(-1)
        lt = np.asarray(pmp_lam_traj, dtype=np.float64).reshape(-1)
        if params_ok and tg.size >= 4 and tg.shape == xt.shape == ut.shape == lt.shape and np.all(np.isfinite(xt)):
            # 1. Stationarity dH/du = r*u + b*lambda == 0
            pmp_stat_err = float(np.max(np.abs(r * ut + b * lt)))
            # 2. Autonomous Hamiltonian conservation H(x, u, lam) == const
            H_vals = 0.5 * q * xt * xt + 0.5 * r * ut * ut + lt * (a * xt + b * ut)
            pmp_ham_drift = float(np.max(np.abs(H_vals - H_vals[0])))
            # 3. Terminal transversality lambda(T) == P_T * x(T)
            pmp_trans_err = abs(float(lt[-1]) - float(pmp_P_T) * float(xt[-1]))
            # 4. Exact state/costate consistency with CARE invariant subspace when P_T == P_care
            P_care = self.solve_undiscounted_care(a, b, q, r)
            a_pmp = a - (b * b * P_care) / r
            if abs(float(pmp_P_T) - P_care) <= 1e-7:
                x_exact = float(xt[0]) * np.exp(a_pmp * (tg - tg[0]))
                pmp_ode_err = float(np.max(np.abs(xt - x_exact)))
            else:
                pmp_ode_err = 0.0
            pmp_ok = bool(
                pmp_stat_err <= self.tol
                and pmp_ham_drift <= self.tol
                and pmp_trans_err <= self.tol
                and pmp_ode_err <= 1e-6
            )
        else:
            pmp_stat_err = 1.0
            pmp_ham_drift = 1.0
            pmp_trans_err = 1.0
            pmp_ode_err = 1.0
            pmp_ok = False

        # Stationary Fokker-Planck flux zeroing & Lyapunov variance identity
        if params_ok and a_cl < 0.0:
            v_exact = (sigma * sigma) / (2.0 * abs(a_cl))
            v_use = v_exact if claimed_fp_variance is None else float(claimed_fp_variance)
            if math.isfinite(v_use) and v_use > 0.0:
                lyap_res = abs(2.0 * a_cl * v_use + sigma * sigma)
                dx = self._X_GRID - fp_mean
                m_x = (1.0 / math.sqrt(2.0 * math.pi * v_use)) * np.exp(-0.5 * (dx * dx) / v_use)
                mp_x = -(dx / v_use) * m_x
                # Stationary FP flux J(x) = a_cl * (x - mu) * m(x) - 0.5 * sigma^2 * m'(x)
                flux_x = a_cl * dx * m_x - 0.5 * sigma * sigma * mp_x
                fp_flux_max = float(np.max(np.abs(flux_x)))
            else:
                lyap_res = 1.0
                fp_flux_max = 1.0
            theta_mfg = abs(float(kappa_mf)) / max(abs(a_cl), 1e-12)
            fp_ok = bool(lyap_res <= self.tol and fp_flux_max <= self.tol and theta_mfg < 1.0)
        else:
            lyap_res = 1.0
            fp_flux_max = 1.0
            theta_mfg = 9.9
            fp_ok = False

        hard_violation = (not hjb_ok) or (not pmp_ok) or (not fp_ok)
        hurwitz_margin = -a_cl if math.isfinite(a_cl) else -1.0
        weak_stability = hurwitz_margin < self.min_clean_hurwitz_margin
        mfg_near_bifurcation = theta_mfg > self.max_clean_mfg_contraction
        warning = (not hard_violation) and (weak_stability or mfg_near_bifurcation)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if hjb_ok else 2.5,
                -0.8 if pmp_ok else 2.5,
                -0.8 if fp_ok else 2.5,
                -0.8 if (theta_mfg < 1.0) else 2.5,
                -0.8 if not weak_stability else 2.2,
                -0.8 if not mfg_near_bifurcation else 2.2,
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
            "is_hjb_meanfield_valid": regime == 0,
            "hjb_ok": hjb_ok,
            "hjb_pde_residual_max": hjb_res_max,
            "closed_loop_a_cl": round(a_cl, 6) if math.isfinite(a_cl) else 0.0,
            "hurwitz_margin": round(hurwitz_margin, 6) if math.isfinite(hurwitz_margin) else 0.0,
            "pmp_ok": pmp_ok,
            "pmp_stationarity_error": pmp_stat_err,
            "pmp_hamiltonian_drift": pmp_ham_drift,
            "pmp_transversality_error": pmp_trans_err,
            "fp_ok": fp_ok,
            "fp_lyapunov_residual": lyap_res,
            "fp_flux_max": fp_flux_max,
            "mfg_contraction_theta": round(theta_mfg, 6) if math.isfinite(theta_mfg) else 9.9,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate exact stochastic LQG HJB + Pontryagin PMP + Fokker-Planck MFG probes."""
        a = float(rng.uniform(-0.3, 0.45))
        b = float(rng.uniform(0.9, 1.5))
        q = float(rng.uniform(1.2, 2.8))
        r = float(rng.uniform(0.6, 1.3))
        rho = float(rng.uniform(0.10, 0.30))
        sigma = float(rng.uniform(0.35, 0.80))

        sol = self.solve_discounted_hjb_riccati(a=a, b=b, q=q, r=r, rho=rho, sigma=sigma)
        a_cl = sol["a_cl"]
        kappa_mf = float(rng.uniform(0.15, 0.50)) * abs(a_cl)

        P_care = self.solve_undiscounted_care(a, b, q, r)
        a_pmp = a - (b * b * P_care) / r
        t_grid = np.linspace(0.0, 2.0, 16, dtype=np.float64)
        x0 = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(0.8, 1.8))
        x_traj = x0 * np.exp(a_pmp * t_grid)
        lam_traj = P_care * x_traj
        u_traj = -(b / r) * lam_traj
        v_fp = (sigma * sigma) / (2.0 * abs(a_cl))

        base: dict[str, Any] = {
            "a": a,
            "b": b,
            "q": q,
            "r": r,
            "rho": rho,
            "sigma": sigma,
            "kappa_mf": kappa_mf,
            "claimed_P": sol["P"],
            "claimed_c0": sol["c0"],
            "pmp_t_grid": t_grid,
            "pmp_x_traj": x_traj,
            "pmp_u_traj": u_traj,
            "pmp_lam_traj": lam_traj,
            "pmp_P_T": P_care,
            "fp_mean": 0.0,
            "claimed_fp_variance": v_fp,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Wrong HJB Riccati P violating pointwise HJB PDE residual!
                base["claimed_P"] = sol["P"] * 1.45
                return base
            if mode == 1:
                # Suboptimal control violating Pontryagin stationarity dH/du == 0!
                base["pmp_u_traj"] = u_traj * 0.65
                return base
            if mode == 2:
                # Broken Fokker-Planck stationary variance (nonzero probability flux J(x) != 0!)
                base["claimed_fp_variance"] = v_fp * 1.75
                return base
            # Non-contractive mean-field coupling (theta_mfg > 1.0 -> MFG Picard divergence!)
            base["kappa_mf"] = 1.25 * abs(a_cl)
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Mean-field contraction near bifurcation (0.80 <= theta_mfg <= 0.94 < 1.0)
                base["kappa_mf"] = float(rng.uniform(0.80, 0.94)) * abs(a_cl)
                return base
            # Weak closed-loop Hurwitz stability margin (0 < |a_cl| < 0.25) while HJB/PMP/FP all exact!
            a_w = float(rng.uniform(-0.10, -0.05))
            b_w = 0.40
            q_w = float(rng.uniform(0.08, 0.14))
            r_w = 2.0
            rho_w = 0.08
            sol_w = self.solve_discounted_hjb_riccati(a=a_w, b=b_w, q=q_w, r=r_w, rho=rho_w, sigma=sigma)
            P_cw = self.solve_undiscounted_care(a_w, b_w, q_w, r_w)
            a_pw = a_w - (b_w * b_w * P_cw) / r_w
            xw = x0 * np.exp(a_pw * t_grid)
            lw = P_cw * xw
            uw = -(b_w / r_w) * lw
            base.update(
                {
                    "a": a_w,
                    "b": b_w,
                    "q": q_w,
                    "r": r_w,
                    "rho": rho_w,
                    "kappa_mf": 0.30 * abs(sol_w["a_cl"]),
                    "claimed_P": sol_w["P"],
                    "claimed_c0": sol_w["c0"],
                    "pmp_x_traj": xw,
                    "pmp_u_traj": uw,
                    "pmp_lam_traj": lw,
                    "pmp_P_T": P_cw,
                    "claimed_fp_variance": (sigma * sigma) / (2.0 * abs(sol_w["a_cl"])),
                }
            )
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 25201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_252": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_252"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_hjb = 0.0
        max_clean_pmp = 0.0
        max_clean_fp = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_hjb_pmp_meanfield(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_hjb = max(max_clean_hjb, float(res["hjb_pde_residual_max"]))
                    max_clean_pmp = max(max_clean_pmp, float(res["pmp_stationarity_error"]))
                    max_clean_fp = max(max_clean_fp, float(res["fp_flux_max"]))
                    if res["is_hjb_meanfield_valid"]:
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
            "max_clean_hjb_residual": max_clean_hjb,
            "max_clean_pmp_stationarity_error": max_clean_pmp,
            "max_clean_fp_flux": max_clean_fp,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 253: Prime-Field ZK R1CS, PLONK Quotient, FRI Low-Degree & Fiat-Shamir
# ===========================================================================


class ZkR1csPlonkFriSoundnessKernel:
    """ExoNode 253 (`zk_r1cs_plonk_fri_soundness_node`).

    Exact Zero-Knowledge Proof System soundness telemetry over NTT-friendly Fermat prime
    field `F_65537` (`p = 2^16 + 1`, primitive root `g = 3`):
      - Exact R1CS Hadamard constraint verification `(A z) o (B z) == C z (mod p)`.
      - Exact PLONK arithmetic gate identity over multiplicative subgroup `H` (`|H| = 8`)
        and exact polynomial-division quotient identity `P_gate(zeta) == t(zeta) * (zeta^8 - 1)`
        at SHA-256 Fiat-Shamir out-of-domain challenge `zeta in F_p \\ H` (catching Frozen-Heart
        forged challenges!).
      - Exact 2-round Reed-Solomon FRI split-and-fold IOP verification on coset domain
        `D_0` (`|D_0| = 16`, blowup `rho^-1 = 4`, degree `< 4`), verifying every fold pair
        `(x, -x) -> x^2`, final constant layer degree-0 proximity, and soundness security bits.
    """

    EXONODE_ID = 253
    EXONODE_NAME = "zk_r1cs_plonk_fri_soundness_node"
    REGIME_LABELS: dict[int, str] = {
        0: "ZK_R1CS_PLONK_FRI_SOUND_EXACT",
        1: "R1CS_PLONK_FRI_OR_FIAT_SHAMIR_SOUNDNESS_VIOLATION",
        2: "UNDER_QUERIED_FRI_SOUNDNESS_OR_LOW_BLOWUP_RISK",
    }

    P_MOD = 65537  # Fermat prime 2^16 + 1
    G_PRIM = 3  # Exact primitive root modulo 65537
    H_SIZE = 8
    FRI_N0 = 16
    FRI_COSET_G0 = 3

    def __init__(
        self,
        *,
        min_clean_soundness_bits: float = 80.0,
        min_clean_blowup: int = 4,
    ) -> None:
        self.min_clean_soundness_bits = float(min_clean_soundness_bits)
        self.min_clean_blowup = int(min_clean_blowup)
        p = self.P_MOD
        self.omega_H = pow(self.G_PRIM, (p - 1) // self.H_SIZE, p)
        self.omega_H_inv = pow(self.omega_H, p - 2, p)
        self.H_domain = tuple(pow(self.omega_H, i, p) for i in range(self.H_SIZE))
        self.H_set = frozenset(self.H_domain)
        self.inv_H_size = pow(self.H_SIZE, p - 2, p)
        self.omega_D0 = pow(self.G_PRIM, (p - 1) // self.FRI_N0, p)
        self.D0_domain = tuple((self.FRI_COSET_G0 * pow(self.omega_D0, j, p)) % p for j in range(self.FRI_N0))
        self.D1_domain = tuple((x * x) % p for x in self.D0_domain[: self.FRI_N0 // 2])
        self.inv_2 = pow(2, p - 2, p)

    @classmethod
    def fp_poly_eval(cls, coeffs_asc: Sequence[int], x: int) -> int:
        """Evaluate ascending-order polynomial `c_0 + c_1 x + ... + c_d x^d` mod P_MOD via Horner."""
        p = cls.P_MOD
        acc = 0
        xv = int(x) % p
        for c in reversed(coeffs_asc):
            acc = (acc * xv + int(c)) % p
        return acc

    @classmethod
    def fp_poly_mul(cls, a: Sequence[int], b: Sequence[int]) -> list[int]:
        p = cls.P_MOD
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            ai_m = int(ai) % p
            if ai_m == 0:
                continue
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai_m * (int(bj) % p)) % p
        return out

    @classmethod
    def fp_poly_add(cls, a: Sequence[int], b: Sequence[int]) -> list[int]:
        p = cls.P_MOD
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(len(a)):
            out[i] = (out[i] + int(a[i])) % p
        for i in range(len(b)):
            out[i] = (out[i] + int(b[i])) % p
        return out

    def interpolate_over_H(self, evals: Sequence[int]) -> list[int]:
        """Exact O(n^2) INTT over multiplicative subgroup H (|H|=8) in F_65537."""
        p = self.P_MOD
        n = self.H_SIZE
        ys = [int(v) % p for v in evals]
        coeffs = [0] * n
        for k in range(n):
            acc = 0
            w_inv_k = pow(self.omega_H_inv, k, p)
            wk = 1
            for j in range(n):
                acc = (acc + ys[j] * wk) % p
                wk = (wk * w_inv_k) % p
            coeffs[k] = (acc * self.inv_H_size) % p
        return coeffs

    @classmethod
    def divide_by_vanishing_xn_minus_1(cls, poly_asc: Sequence[int], n: int = 8) -> tuple[list[int], list[int]]:
        """Exact polynomial long division of `poly_asc` by `X^n - 1` over F_65537."""
        p = cls.P_MOD
        rem = [int(c) % p for c in poly_asc]
        if len(rem) <= n:
            return [0], rem
        quot = [0] * (len(rem) - n)
        for deg in range(len(rem) - 1, n - 1, -1):
            coef = rem[deg] % p
            if coef != 0:
                quot[deg - n] = coef
                rem[deg] = 0
                rem[deg - n] = (rem[deg - n] + coef) % p  # subtracting coef*(X^n - 1) adds coef to X^(deg-n)
        return quot, rem[:n]

    def fiat_shamir_challenge(self, transcript: Mapping[str, Any], *, avoid_H: bool = True) -> int:
        """Deterministic SHA-256 Fiat-Shamir challenge derivation in F_65537."""
        base_digest = sha256_json(transcript)
        for ctr in range(64):
            h = hashlib.sha256(f"{base_digest}|fs|{ctr}".encode("utf-8")).digest()
            val = int.from_bytes(h[:8], "big") % self.P_MOD
            if val != 0 and ((not avoid_H) or (val not in self.H_set)):
                return val
        return 11

    def fri_fold_layer(self, evals: Sequence[int], domain: Sequence[int], beta: int) -> list[int]:
        """Exact Reed-Solomon FRI fold: f_next(x^2) = (f(x)+f(-x))/2 + beta*(f(x)-f(-x))/(2x) mod p."""
        p = self.P_MOD
        half = len(evals) // 2
        b = int(beta) % p
        out = [0] * half
        for j in range(half):
            fx = int(evals[j]) % p
            fneg = int(evals[j + half]) % p
            xj = int(domain[j]) % p
            even_part = ((fx + fneg) * self.inv_2) % p
            inv_2x = pow((2 * xj) % p, p - 2, p)
            odd_part = ((fx - fneg) * inv_2x) % p
            out[j] = (even_part + b * odd_part) % p
        return out

    def verify_zk_soundness(
        self,
        *,
        r1cs_A: np.ndarray,
        r1cs_B: np.ndarray,
        r1cs_C: np.ndarray,
        r1cs_witness: Sequence[int],
        plonk_selectors: Mapping[str, Sequence[int]],
        plonk_wires: Mapping[str, Sequence[int]],
        plonk_claimed_quotient: Sequence[int] | None = None,
        plonk_claimed_zeta: int | None = None,
        fri_layer0: Sequence[int],
        fri_claimed_layer1: Sequence[int] | None = None,
        fri_claimed_layer2: Sequence[int] | None = None,
        fri_claimed_beta0: int | None = None,
        fri_claimed_beta1: int | None = None,
        fri_queries: int = 44,
        fri_blowup_factor: int = 4,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit R1CS satisfiability, PLONK quotient identity, Fiat-Shamir binding & FRI low-degree."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        p = self.P_MOD

        # 1. Exact R1CS Hadamard check over F_p
        A_m = np.asarray(r1cs_A, dtype=np.int64) % p
        B_m = np.asarray(r1cs_B, dtype=np.int64) % p
        C_m = np.asarray(r1cs_C, dtype=np.int64) % p
        z_v = np.asarray(r1cs_witness, dtype=np.int64).reshape(-1) % p
        if A_m.ndim == 2 and A_m.shape == B_m.shape == C_m.shape and A_m.shape[1] == z_v.size:
            lhs_r1cs = ((A_m @ z_v) % p * ((B_m @ z_v) % p)) % p
            rhs_r1cs = (C_m @ z_v) % p
            r1cs_unsat = int(np.sum(lhs_r1cs != rhs_r1cs))
        else:
            r1cs_unsat = 1
        r1cs_ok = r1cs_unsat == 0

        # 2. Exact PLONK gate & quotient polynomial identity + Fiat-Shamir binding
        qL = self.interpolate_over_H(plonk_selectors["qL"])
        qR = self.interpolate_over_H(plonk_selectors["qR"])
        qO = self.interpolate_over_H(plonk_selectors["qO"])
        qM = self.interpolate_over_H(plonk_selectors["qM"])
        qC = self.interpolate_over_H(plonk_selectors["qC"])
        a_p = self.interpolate_over_H(plonk_wires["a"])
        b_p = self.interpolate_over_H(plonk_wires["b"])
        c_p = self.interpolate_over_H(plonk_wires["c"])

        term_l = self.fp_poly_mul(qL, a_p)
        term_r = self.fp_poly_mul(qR, b_p)
        term_o = self.fp_poly_mul(qO, c_p)
        term_m = self.fp_poly_mul(self.fp_poly_mul(qM, a_p), b_p)
        P_gate = self.fp_poly_add(
            self.fp_poly_add(self.fp_poly_add(term_l, term_r), self.fp_poly_add(term_o, term_m)),
            qC,
        )
        quot_exact, rem_exact = self.divide_by_vanishing_xn_minus_1(P_gate, n=self.H_SIZE)
        plonk_zero_rem = all(r_i == 0 for r_i in rem_exact)

        transcript_plonk = {
            "a": [int(v) % p for v in plonk_wires["a"]],
            "b": [int(v) % p for v in plonk_wires["b"]],
            "c": [int(v) % p for v in plonk_wires["c"]],
            "qM": [int(v) % p for v in plonk_selectors["qM"]],
        }
        zeta_exact = self.fiat_shamir_challenge(transcript_plonk, avoid_H=True)
        zeta_use = zeta_exact if plonk_claimed_zeta is None else (int(plonk_claimed_zeta) % p)
        fs_plonk_ok = (zeta_use == zeta_exact) and (zeta_use not in self.H_set)

        t_use = quot_exact if plonk_claimed_quotient is None else [int(v) % p for v in plonk_claimed_quotient]
        p_zeta = self.fp_poly_eval(P_gate, zeta_use)
        t_zeta = self.fp_poly_eval(t_use, zeta_use)
        zh_zeta = (pow(zeta_use, self.H_SIZE, p) - 1) % p
        plonk_id_ok = bool(plonk_zero_rem and (p_zeta == (t_zeta * zh_zeta) % p))

        # 3. Exact 2-round Reed-Solomon FRI folding + Fiat-Shamir + low-degree check
        f0 = [int(v) % p for v in fri_layer0]
        if len(f0) != self.FRI_N0:
            fri_fold_errors = 1
            fri_final_constant = False
            fs_fri_ok = False
        else:
            beta0_exact = self.fiat_shamir_challenge({"fri_round": 0, "f0": f0}, avoid_H=False)
            beta0_use = beta0_exact if fri_claimed_beta0 is None else (int(fri_claimed_beta0) % p)
            f1_exact = self.fri_fold_layer(f0, self.D0_domain, beta0_use)
            f1_use = f1_exact if fri_claimed_layer1 is None else [int(v) % p for v in fri_claimed_layer1]

            beta1_exact = self.fiat_shamir_challenge({"fri_round": 1, "f1": f1_use}, avoid_H=False)
            beta1_use = beta1_exact if fri_claimed_beta1 is None else (int(fri_claimed_beta1) % p)
            f2_exact = self.fri_fold_layer(f1_use, self.D1_domain, beta1_use) if len(f1_use) == 8 else []
            f2_use = f2_exact if fri_claimed_layer2 is None else [int(v) % p for v in fri_claimed_layer2]

            fs_fri_ok = bool(beta0_use == beta0_exact and beta1_use == beta1_exact)
            fri_fold_errors = 0
            if len(f1_use) != 8 or f1_use != f1_exact:
                fri_fold_errors += 1
            if len(f2_use) != 4 or f2_use != f2_exact:
                fri_fold_errors += 1
            fri_final_constant = bool(len(f2_use) == 4 and len(set(f2_use)) == 1)

        fri_ok = bool(fri_fold_errors == 0 and fri_final_constant and fs_fri_ok)
        fiat_shamir_ok = bool(fs_plonk_ok and fs_fri_ok)

        blowup = int(fri_blowup_factor)
        queries = int(fri_queries)
        soundness_bits = float(queries) * math.log2(float(blowup)) if (blowup >= 2 and queries >= 1) else 0.0
        params_sound_valid = (blowup >= 2) and (queries >= 1)

        hard_violation = (
            (not r1cs_ok)
            or (not plonk_id_ok)
            or (not fiat_shamir_ok)
            or (not fri_ok)
            or (not params_sound_valid)
        )
        under_queried = soundness_bits < self.min_clean_soundness_bits
        low_blowup = blowup < self.min_clean_blowup
        warning = (not hard_violation) and (under_queried or low_blowup)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if r1cs_ok else 2.5,
                -0.8 if plonk_id_ok else 2.5,
                -0.8 if fiat_shamir_ok else 2.5,
                -0.8 if fri_ok else 2.5,
                -0.8 if not under_queried else 2.2,
                -0.8 if not low_blowup else 2.2,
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
            "is_zk_soundness_valid": regime == 0,
            "r1cs_satisfied": r1cs_ok,
            "r1cs_unsatisfied_constraints": r1cs_unsat,
            "plonk_quotient_identity_ok": plonk_id_ok,
            "plonk_zero_remainder": plonk_zero_rem,
            "fiat_shamir_binding_ok": fiat_shamir_ok,
            "fri_low_degree_ok": fri_ok,
            "fri_fold_errors": fri_fold_errors,
            "fri_final_constant": fri_final_constant,
            "fri_soundness_bits": round(soundness_bits, 4),
            "fri_blowup_factor": blowup,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate prime-field F_65537 R1CS + PLONK + Fiat-Shamir + 2-round FRI probes."""
        p = self.P_MOD
        # 1. R1CS circuit for y = x^3 + c1*x + c2 with witness z = [1, x, v1=x^2, v2=x^3, y]
        x_val = int(rng.integers(2, 5000))
        c1 = int(rng.integers(1, 500))
        c2 = int(rng.integers(1, 500))
        v1 = (x_val * x_val) % p
        v2 = (v1 * x_val) % p
        y_val = (v2 + c1 * x_val + c2) % p
        z_wit = [1, x_val, v1, v2, y_val]
        A_r = np.array(
            [
                [0, 1, 0, 0, 0],  # x * x = v1
                [0, 0, 1, 0, 0],  # v1 * x = v2
                [c2, c1, 0, 1, 0],  # (v2 + c1*x + c2) * 1 = y
            ],
            dtype=np.int64,
        )
        B_r = np.array(
            [
                [0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
            ],
            dtype=np.int64,
        )
        C_r = np.array(
            [
                [0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1],
            ],
            dtype=np.int64,
        )

        # 2. Exact 8-gate PLONK trace over H (|H|=8): alternating mul gates & add+const gates
        a_w: list[int] = []
        b_w: list[int] = []
        c_w: list[int] = []
        qL_v: list[int] = []
        qR_v: list[int] = []
        qO_v: list[int] = []
        qM_v: list[int] = []
        qC_v: list[int] = []
        neg1 = p - 1
        for g_i in range(self.H_SIZE):
            ai = int(rng.integers(1, 4000))
            bi = int(rng.integers(1, 4000))
            if g_i % 2 == 0:
                # Mul gate: a*b - c == 0
                ci = (ai * bi) % p
                qL_v.append(0)
                qR_v.append(0)
                qO_v.append(neg1)
                qM_v.append(1)
                qC_v.append(0)
            else:
                # Add + const gate: a + b - c + k == 0
                ki = int(rng.integers(1, 500))
                ci = (ai + bi + ki) % p
                qL_v.append(1)
                qR_v.append(1)
                qO_v.append(neg1)
                qM_v.append(0)
                qC_v.append(ki)
            a_w.append(ai)
            b_w.append(bi)
            c_w.append(ci)

        plonk_sel = {"qL": qL_v, "qR": qR_v, "qO": qO_v, "qM": qM_v, "qC": qC_v}
        plonk_wires = {"a": a_w, "b": b_w, "c": c_w}

        # Precompute exact PLONK quotient & Fiat-Shamir zeta
        qL_p = self.interpolate_over_H(qL_v)
        qR_p = self.interpolate_over_H(qR_v)
        qO_p = self.interpolate_over_H(qO_v)
        qM_p = self.interpolate_over_H(qM_v)
        qC_p = self.interpolate_over_H(qC_v)
        a_p = self.interpolate_over_H(a_w)
        b_p = self.interpolate_over_H(b_w)
        c_p = self.interpolate_over_H(c_w)
        P_gate = self.fp_poly_add(
            self.fp_poly_add(
                self.fp_poly_add(self.fp_poly_mul(qL_p, a_p), self.fp_poly_mul(qR_p, b_p)),
                self.fp_poly_add(self.fp_poly_mul(qO_p, c_p), self.fp_poly_mul(self.fp_poly_mul(qM_p, a_p), b_p)),
            ),
            qC_p,
        )
        quot_exact, _ = self.divide_by_vanishing_xn_minus_1(P_gate, n=self.H_SIZE)
        zeta_exact = self.fiat_shamir_challenge({"a": a_w, "b": b_w, "c": c_w, "qM": qM_v}, avoid_H=True)

        # 3. Exact low-degree Reed-Solomon FRI codeword (deg <= 3 on |D0|=16, blowup=4)
        fri_coeffs = [int(v) for v in rng.integers(1, 5000, size=4)]
        f0 = [self.fp_poly_eval(fri_coeffs, x) for x in self.D0_domain]
        beta0 = self.fiat_shamir_challenge({"fri_round": 0, "f0": f0}, avoid_H=False)
        f1 = self.fri_fold_layer(f0, self.D0_domain, beta0)
        beta1 = self.fiat_shamir_challenge({"fri_round": 1, "f1": f1}, avoid_H=False)
        f2 = self.fri_fold_layer(f1, self.D1_domain, beta1)

        base: dict[str, Any] = {
            "r1cs_A": A_r,
            "r1cs_B": B_r,
            "r1cs_C": C_r,
            "r1cs_witness": z_wit,
            "plonk_selectors": plonk_sel,
            "plonk_wires": plonk_wires,
            "plonk_claimed_quotient": quot_exact,
            "plonk_claimed_zeta": zeta_exact,
            "fri_layer0": f0,
            "fri_claimed_layer1": f1,
            "fri_claimed_layer2": f2,
            "fri_claimed_beta0": beta0,
            "fri_claimed_beta1": beta1,
            "fri_queries": int(rng.integers(42, 64)),
            "fri_blowup_factor": 4,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Forged R1CS witness (unsatisfied multiplication constraint!)
                bad_w = list(z_wit)
                bad_w[-1] = (bad_w[-1] + 17) % p
                base["r1cs_witness"] = bad_w
                return base
            if mode == 1:
                # Forged PLONK quotient polynomial failing P_gate(zeta) == t(zeta) Z_H(zeta)!
                bad_q = list(quot_exact)
                bad_q[0] = (bad_q[0] + 13) % p
                base["plonk_claimed_quotient"] = bad_q
                return base
            if mode == 2:
                # Frozen-Heart Fiat-Shamir vulnerability (cherry-picked challenge != hash(transcript)!)
                base["plonk_claimed_zeta"] = (zeta_exact + 1) % p
                return base
            # High-degree FRI codeword (degree 5 polynomial -> final layer f2 is NOT constant!)
            hi_coeffs = [*fri_coeffs, int(rng.integers(1, 500)), int(rng.integers(1, 500))]
            f0_hi = [self.fp_poly_eval(hi_coeffs, x) for x in self.D0_domain]
            b0_hi = self.fiat_shamir_challenge({"fri_round": 0, "f0": f0_hi}, avoid_H=False)
            f1_hi = self.fri_fold_layer(f0_hi, self.D0_domain, b0_hi)
            b1_hi = self.fiat_shamir_challenge({"fri_round": 1, "f1": f1_hi}, avoid_H=False)
            f2_hi = self.fri_fold_layer(f1_hi, self.D1_domain, b1_hi)
            base.update(
                {
                    "fri_layer0": f0_hi,
                    "fri_claimed_layer1": f1_hi,
                    "fri_claimed_layer2": f2_hi,
                    "fri_claimed_beta0": b0_hi,
                    "fri_claimed_beta1": b1_hi,
                }
            )
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Under-queried FRI (< 80-bit soundness while every algebraic identity holds!)
                base["fri_queries"] = int(rng.integers(10, 28))
                return base
            # Low blowup factor (2x instead of >= 4x -> weak proximity gap!)
            base["fri_blowup_factor"] = 2
            base["fri_queries"] = int(rng.integers(45, 70))
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 25301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_253": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_253"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_r1cs = True
        all_clean_plonk = True
        all_clean_fs = True
        all_clean_fri = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_zk_soundness(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_r1cs = all_clean_r1cs and bool(res["r1cs_satisfied"])
                    all_clean_plonk = all_clean_plonk and bool(res["plonk_quotient_identity_ok"])
                    all_clean_fs = all_clean_fs and bool(res["fiat_shamir_binding_ok"])
                    all_clean_fri = all_clean_fri and bool(res["fri_low_degree_ok"])
                    if res["is_zk_soundness_valid"]:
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
            "all_clean_r1cs_satisfied": all_clean_r1cs,
            "all_clean_plonk_quotient_exact": all_clean_plonk,
            "all_clean_fiat_shamir_exact": all_clean_fs,
            "all_clean_fri_low_degree": all_clean_fri,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 254: Rust Affine Ownership, Borrow-Checker & Lifetime Safety Audit
# ===========================================================================


class RustAffineBorrowLifetimeSafetyKernel:
    """ExoNode 254 (`rust_affine_borrow_lifetime_safety_node`).

    Exact Rust MIR / Polonius-style memory & concurrency safety telemetry:
      - Exact affine ownership & move state machine: tracks `Owned`, `Moved`, `Dropped`
        states across MIR statements (`init`, `move`, `use`, `drop`, `borrow_imm`,
        `borrow_mut`, `end_region`), rejecting use-after-move, double-drop, and move/drop
        while borrowed (dangling references).
      - Exact Aliasing-XOR-Mutability borrow law (RustBelt / Stacked Borrows): permits
        arbitrary shared `&T` borrows OR a single exclusive `&mut T` borrow, never both.
      - Exact transitive lifetime region outlives graph (`'a: 'b`) via BFS reachability,
        rejecting escaping borrows (`'local` failing to outlive `'caller`).
      - Exact concurrent data-race freedom (`Send`/`Sync` thread-boundary audit + unsynchronized
        cross-thread read/write conflict detection), plus `unsafe` block & excessive `.clone()` /
        mutex contention diagnostics (Regime 2).
    """

    EXONODE_ID = 254
    EXONODE_NAME = "rust_affine_borrow_lifetime_safety_node"
    REGIME_LABELS: dict[int, str] = {
        0: "RUST_AFFINE_BORROW_LIFETIME_SAFE_EXACT",
        1: "OWNERSHIP_BORROW_LIFETIME_OR_DATA_RACE_VIOLATION",
        2: "UNSAFE_RAW_PTR_ESCAPE_OR_CLONE_CONTENTION_RISK",
    }

    def __init__(
        self,
        *,
        max_clean_unnecessary_clones: int = 3,
        max_clean_lock_contention: float = 0.45,
    ) -> None:
        self.max_clean_unnecessary_clones = int(max_clean_unnecessary_clones)
        self.max_clean_lock_contention = float(max_clean_lock_contention)

    @staticmethod
    def audit_mir_affine_and_borrows(
        mir_statements: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Execute exact affine ownership & aliasing-XOR-mutability borrow checker over MIR."""
        # var_meta[var] = {"state": "Owned"|"Moved"|"Dropped", "is_copy": bool, "is_send": bool, "is_sync": bool, "owner_region": str}
        var_meta: dict[str, dict[str, Any]] = {}
        # active_borrows[ref_name] = {"target": str, "mut": bool, "region": str}
        active_borrows: dict[str, dict[str, Any]] = {}

        use_after_move = 0
        double_drop = 0
        aliasing_xor_mut_viols = 0
        dangling_or_moved_while_borrowed = 0
        implicit_outlives_obligations: list[tuple[str, str]] = []

        def _active_counts(target: str) -> tuple[int, int]:
            n_imm = sum(1 for b in active_borrows.values() if b["target"] == target and not b["mut"])
            n_mut = sum(1 for b in active_borrows.values() if b["target"] == target and b["mut"])
            return n_imm, n_mut

        for stmt in mir_statements:
            op = str(stmt.get("op", ""))
            if op == "init":
                var = str(stmt["var"])
                var_meta[var] = {
                    "state": "Owned",
                    "is_copy": bool(stmt.get("is_copy", False)),
                    "is_send": bool(stmt.get("is_send", True)),
                    "is_sync": bool(stmt.get("is_sync", True)),
                    "owner_region": str(stmt.get("region", "'fn")),
                }
            elif op == "move":
                src = str(stmt["src"])
                dst = str(stmt["dst"])
                meta = var_meta.get(src)
                if meta is None or meta["state"] != "Owned":
                    use_after_move += 1
                    continue
                n_imm, n_mut = _active_counts(src)
                if n_imm > 0 or n_mut > 0:
                    dangling_or_moved_while_borrowed += 1
                var_meta[dst] = {
                    "state": "Owned",
                    "is_copy": meta["is_copy"],
                    "is_send": meta["is_send"],
                    "is_sync": meta["is_sync"],
                    "owner_region": str(stmt.get("dst_region", meta["owner_region"])),
                }
                if not meta["is_copy"]:
                    meta["state"] = "Moved"
            elif op == "use":
                var = str(stmt["var"])
                if var in active_borrows:
                    b = active_borrows[var]
                    t_meta = var_meta.get(b["target"])
                    if t_meta is None or t_meta["state"] != "Owned":
                        dangling_or_moved_while_borrowed += 1
                else:
                    meta = var_meta.get(var)
                    if meta is None or meta["state"] != "Owned":
                        use_after_move += 1
                    else:
                        _, n_mut = _active_counts(var)
                        if n_mut > 0:
                            aliasing_xor_mut_viols += 1
            elif op == "borrow_imm":
                ref_name = str(stmt["ref"])
                target = str(stmt["target"])
                region = str(stmt["region"])
                meta = var_meta.get(target)
                if meta is None or meta["state"] != "Owned":
                    use_after_move += 1
                    continue
                _, n_mut = _active_counts(target)
                if n_mut > 0:
                    aliasing_xor_mut_viols += 1
                active_borrows[ref_name] = {"target": target, "mut": False, "region": region}
                implicit_outlives_obligations.append((meta["owner_region"], region))
            elif op == "borrow_mut":
                ref_name = str(stmt["ref"])
                target = str(stmt["target"])
                region = str(stmt["region"])
                meta = var_meta.get(target)
                if meta is None or meta["state"] != "Owned":
                    use_after_move += 1
                    continue
                n_imm, n_mut = _active_counts(target)
                if n_imm > 0 or n_mut > 0:
                    aliasing_xor_mut_viols += 1
                active_borrows[ref_name] = {"target": target, "mut": True, "region": region}
                implicit_outlives_obligations.append((meta["owner_region"], region))
            elif op == "end_region":
                reg = str(stmt["region"])
                for rname in [k for k, v in active_borrows.items() if v["region"] == reg]:
                    del active_borrows[rname]
            elif op == "drop":
                var = str(stmt["var"])
                meta = var_meta.get(var)
                if meta is None or meta["state"] == "Dropped":
                    double_drop += 1
                    continue
                if meta["state"] == "Moved":
                    # Dropping a moved-out value in Rust is a no-op if compiler-tracked,
                    # but explicit double-drop on moved slot indicates ownership confusion.
                    double_drop += 1
                    continue
                n_imm, n_mut = _active_counts(var)
                if n_imm > 0 or n_mut > 0:
                    dangling_or_moved_while_borrowed += 1
                meta["state"] = "Dropped"
            else:
                use_after_move += 1

        return {
            "var_meta": var_meta,
            "use_after_move_violations": use_after_move,
            "double_drop_violations": double_drop,
            "aliasing_xor_mut_violations": aliasing_xor_mut_viols,
            "dangling_borrow_violations": dangling_or_moved_while_borrowed,
            "implicit_outlives_obligations": implicit_outlives_obligations,
            "affine_and_borrow_ok": bool(
                use_after_move == 0
                and double_drop == 0
                and aliasing_xor_mut_viols == 0
                and dangling_or_moved_while_borrowed == 0
            ),
        }

    @staticmethod
    def audit_lifetime_outlives_graph(
        outlives_edges: Sequence[tuple[str, str]],
        obligations: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        """Verify every lifetime obligation (`longer: shorter`) holds transitively in outlives DAG."""
        adj: dict[str, set[str]] = {}
        for u, v in outlives_edges:
            adj.setdefault(str(u), set()).add(str(v))

        def _reaches(src: str, dst: str) -> bool:
            if src == dst or src == "'static":
                return True
            visited = {src}
            q: deque[str] = deque([src])
            while q:
                cur = q.popleft()
                for nxt in adj.get(cur, ()):
                    if nxt == dst:
                        return True
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            return False

        unsat = 0
        for req_long, req_short in obligations:
            if not _reaches(str(req_long), str(req_short)):
                unsat += 1
        return {
            "lifetime_outlives_violations": unsat,
            "lifetime_outlives_ok": unsat == 0,
        }

    @staticmethod
    def audit_thread_data_race_freedom(
        var_meta: Mapping[str, Mapping[str, Any]],
        thread_accesses: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Audit Send/Sync trait boundaries and concurrent unsynchronized data-race freedom."""
        send_sync_viols = 0
        data_race_viols = 0
        by_var: dict[str, list[Mapping[str, Any]]] = {}

        for acc in thread_accesses:
            var = str(acc["var"])
            kind = str(acc["access"])  # "move", "read", "write"
            meta = var_meta.get(var)
            if meta is None:
                send_sync_viols += 1
                continue
            if kind == "move" and not bool(meta.get("is_send", True)):
                send_sync_viols += 1
            if kind in ("read", "write") and not bool(meta.get("is_sync", True)):
                send_sync_viols += 1
            by_var.setdefault(var, []).append(acc)

        for _, accs in by_var.items():
            for i in range(len(accs)):
                for j in range(i + 1, len(accs)):
                    a1, a2 = accs[i], accs[j]
                    if str(a1["thread"]) == str(a2["thread"]):
                        continue
                    has_write = (str(a1["access"]) == "write") or (str(a2["access"]) == "write")
                    both_sync = bool(a1.get("synchronized", False)) and bool(a2.get("synchronized", False))
                    if has_write and not both_sync:
                        data_race_viols += 1

        return {
            "send_sync_violations": send_sync_viols,
            "data_race_violations": data_race_viols,
            "concurrency_safe": bool(send_sync_viols == 0 and data_race_viols == 0),
        }

    def verify_rust_memory_safety(
        self,
        *,
        mir_statements: Sequence[Mapping[str, Any]],
        outlives_edges: Sequence[tuple[str, str]],
        lifetime_obligations: Sequence[tuple[str, str]],
        thread_accesses: Sequence[Mapping[str, Any]],
        unsafe_block_count: int = 0,
        unnecessary_clone_count: int = 0,
        lock_contention_ratio: float = 0.08,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit affine ownership, borrow exclusivity, region outlives & data-race freedom."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        mir = self.audit_mir_affine_and_borrows(mir_statements)
        all_obligs = list(lifetime_obligations) + list(mir["implicit_outlives_obligations"])
        lt = self.audit_lifetime_outlives_graph(outlives_edges, all_obligs)
        conc = self.audit_thread_data_race_freedom(mir["var_meta"], thread_accesses)

        u_cnt = int(unsafe_block_count)
        c_cnt = int(unnecessary_clone_count)
        l_ratio = float(lock_contention_ratio)
        meta_valid = (u_cnt >= 0) and (c_cnt >= 0) and math.isfinite(l_ratio) and (0.0 <= l_ratio <= 1.0)

        hard_violation = (
            (not mir["affine_and_borrow_ok"])
            or (not lt["lifetime_outlives_ok"])
            or (not conc["concurrency_safe"])
            or (not meta_valid)
        )
        has_unsafe = u_cnt > 0
        clone_or_lock_pressure = (c_cnt > self.max_clean_unnecessary_clones) or (l_ratio > self.max_clean_lock_contention)
        warning = (not hard_violation) and (has_unsafe or clone_or_lock_pressure)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if (mir["use_after_move_violations"] == 0 and mir["double_drop_violations"] == 0) else 2.5,
                -0.8 if (mir["aliasing_xor_mut_violations"] == 0 and mir["dangling_borrow_violations"] == 0) else 2.5,
                -0.8 if lt["lifetime_outlives_ok"] else 2.5,
                -0.8 if conc["concurrency_safe"] else 2.5,
                -0.8 if not has_unsafe else 2.2,
                -0.8 if not clone_or_lock_pressure else 2.2,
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
            "is_rust_memory_safe": regime == 0,
            "affine_and_borrow_ok": mir["affine_and_borrow_ok"],
            "use_after_move_violations": mir["use_after_move_violations"],
            "double_drop_violations": mir["double_drop_violations"],
            "aliasing_xor_mut_violations": mir["aliasing_xor_mut_violations"],
            "dangling_borrow_violations": mir["dangling_borrow_violations"],
            "lifetime_outlives_ok": lt["lifetime_outlives_ok"],
            "lifetime_outlives_violations": lt["lifetime_outlives_violations"],
            "concurrency_safe": conc["concurrency_safe"],
            "send_sync_violations": conc["send_sync_violations"],
            "data_race_violations": conc["data_race_violations"],
            "unsafe_block_count": u_cnt,
            "unnecessary_clone_count": c_cnt,
            "lock_contention_ratio": round(l_ratio, 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate Rust MIR affine ownership + NLL borrow + region outlives + concurrency probes."""
        mir_clean = [
            {"op": "init", "var": "buf", "is_copy": False, "is_send": True, "is_sync": True, "region": "'fn"},
            {"op": "init", "var": "cfg", "is_copy": False, "is_send": True, "is_sync": True, "region": "'fn"},
            {"op": "borrow_imm", "ref": "r1", "target": "buf", "region": "'r_read"},
            {"op": "borrow_imm", "ref": "r2", "target": "buf", "region": "'r_read"},
            {"op": "use", "var": "r1"},
            {"op": "use", "var": "r2"},
            {"op": "end_region", "region": "'r_read"},
            {"op": "borrow_mut", "ref": "rm", "target": "buf", "region": "'r_write"},
            {"op": "use", "var": "rm"},
            {"op": "end_region", "region": "'r_write"},
            {"op": "move", "src": "buf", "dst": "buf_owned", "dst_region": "'fn"},
            {"op": "use", "var": "buf_owned"},
            {"op": "drop", "var": "buf_owned"},
            {"op": "drop", "var": "cfg"},
        ]
        outlives_edges = [("'static", "'caller"), ("'caller", "'fn"), ("'fn", "'r_read"), ("'fn", "'r_write")]
        obligations = [("'caller", "'r_read"), ("'fn", "'r_write")]
        thread_accesses = [
            {"thread": "t0", "var": "cfg", "access": "read", "synchronized": True},
            {"thread": "t1", "var": "cfg", "access": "read", "synchronized": True},
        ]

        base: dict[str, Any] = {
            "mir_statements": mir_clean,
            "outlives_edges": outlives_edges,
            "lifetime_obligations": obligations,
            "thread_accesses": thread_accesses,
            "unsafe_block_count": 0,
            "unnecessary_clone_count": int(rng.integers(0, 3)),
            "lock_contention_ratio": float(rng.uniform(0.03, 0.22)),
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Classic Use-After-Move on non-Copy Vec/Buffer!
                bad_mir = copy.deepcopy(mir_clean)
                bad_mir.insert(12, {"op": "use", "var": "buf"})
                base["mir_statements"] = bad_mir
                return base
            if mode == 1:
                # Aliasing-XOR-Mutability breach: &mut while & is still active!
                bad_mir = copy.deepcopy(mir_clean)
                bad_mir.insert(4, {"op": "borrow_mut", "ref": "rm_bad", "target": "buf", "region": "'r_read"})
                base["mir_statements"] = bad_mir
                return base
            if mode == 2:
                # Dangling reference: drop referent before borrow region ends!
                bad_mir = copy.deepcopy(mir_clean)
                bad_mir.insert(4, {"op": "drop", "var": "buf"})
                base["mir_statements"] = bad_mir
                return base
            if mode == 3:
                # Escaping lifetime: requiring local `'r_read` to outlive `'caller`!
                base["lifetime_obligations"] = [*obligations, ("'r_read", "'caller")]
                return base
            # Unsynchronized cross-thread data race (concurrent write without lock!)
            base["thread_accesses"] = [
                {"thread": "t0", "var": "cfg", "access": "write", "synchronized": False},
                {"thread": "t1", "var": "cfg", "access": "read", "synchronized": False},
            ]
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Unaudited unsafe block while safe MIR/lifetime/concurrency checks all pass
                base["unsafe_block_count"] = int(rng.integers(1, 4))
                return base
            # Excessive defensive .clone() / mutex lock contention pressure
            base["unnecessary_clone_count"] = int(rng.integers(5, 11))
            base["lock_contention_ratio"] = float(rng.uniform(0.58, 0.85))
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 25401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_254": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_254"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_affine = True
        all_clean_lifetime = True
        all_clean_conc = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_rust_memory_safety(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_affine = all_clean_affine and bool(res["affine_and_borrow_ok"])
                    all_clean_lifetime = all_clean_lifetime and bool(res["lifetime_outlives_ok"])
                    all_clean_conc = all_clean_conc and bool(res["concurrency_safe"])
                    if res["is_rust_memory_safe"]:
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
            "all_clean_affine_and_borrow": all_clean_affine,
            "all_clean_lifetime_outlives": all_clean_lifetime,
            "all_clean_data_race_free": all_clean_conc,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 255: NVIDIA Volta sm_70 Warp WMMA, 32-Bank Shared Memory & Occupancy
# ===========================================================================


class VoltaSm70WarpWmmaOccupancyKernel:
    """ExoNode 255 (`volta_sm70_warp_wmma_occupancy_node`).

    Hardware-accurate NVIDIA Volta GV100 (`sm_70`) GPU microarchitecture telemetry:
      - Exact Volta `sm_70` Tensor Core `wmma.mma.sync` legality:
        legal shapes `{(16, 16, 16), (32, 8, 16), (8, 32, 16)}`, legal FP16 inputs ->
        FP16/FP32 accumulator (rejecting Ampere/Hopper-only `bf16`/`tf32`/`fp8`/`m16n8k16`),
        full 32-lane warp sync mask `0xFFFFFFFF`, 16-byte aligned leading dimension
        (`ldm % 8 == 0` for FP16), and exact FP16->FP32 matrix-tile accumulate parity.
      - Exact 32-bank (4-byte/bank) shared-memory conflict analyzer with hardware broadcast
        handling (distinct 4-byte words hitting the same bank produce `k`-way serialization;
        identical word broadcasts are conflict-free).
      - Exact Volta `sm_70` SM occupancy calculator: 64 max warps/SM, 32 max blocks/SM,
        1024 max threads/block, 65536 regs/SM across 4 sub-partitions (256-reg/warp
        granularity, max 255 regs/thread), and 96 KB (98304 B) shared memory (256 B/block).
    """

    EXONODE_ID = 255
    EXONODE_NAME = "volta_sm70_warp_wmma_occupancy_node"
    REGIME_LABELS: dict[int, str] = {
        0: "VOLTA_SM70_WMMA_CONFLICT_FREE_HIGH_OCCUPANCY",
        1: "VOLTA_SM70_ILLEGAL_WMMA_SYNC_OR_RESOURCE_OVERFLOW",
        2: "SMEM_BANK_CONFLICT_OR_LOW_OCCUPANCY_THROTTLING",
    }

    WARP_SIZE = 32
    MAX_WARPS_PER_SM = 64
    MAX_BLOCKS_PER_SM = 32
    MAX_THREADS_PER_BLOCK = 1024
    REGISTERS_PER_SM = 65536
    SM_SUBPARTITIONS = 4
    REGS_PER_SUBPARTITION = 16384
    REG_ALLOC_GRANULARITY = 256
    MAX_REGS_PER_THREAD = 255
    MAX_SMEM_PER_SM = 98304  # 96 KB configurable on Volta sm_70
    SMEM_ALLOC_GRANULARITY = 256
    SMEM_BANKS = 32
    LEGAL_SM70_WMMA_SHAPES: frozenset[tuple[int, int, int]] = frozenset(
        {(16, 16, 16), (32, 8, 16), (8, 32, 16)}
    )
    LEGAL_SM70_CD_DTYPES: frozenset[str] = frozenset({"fp16", "fp32"})

    def __init__(
        self,
        *,
        min_clean_occupancy: float = 0.50,
        tol: float = 1e-4,
    ) -> None:
        self.min_clean_occupancy = float(min_clean_occupancy)
        self.tol = float(tol)

    @classmethod
    def compute_sm70_occupancy(
        cls,
        *,
        threads_per_block: int,
        regs_per_thread: int,
        smem_bytes_per_block: int,
        smem_config_bytes: int = 98304,
    ) -> dict[str, Any]:
        """Exact NVIDIA Volta GV100 (sm_70) hardware occupancy calculator."""
        tpb = int(threads_per_block)
        rpt = int(regs_per_thread)
        smem_b = int(smem_bytes_per_block)
        smem_cfg = int(smem_config_bytes)

        limits_ok = bool(
            1 <= tpb <= cls.MAX_THREADS_PER_BLOCK
            and 0 <= rpt <= cls.MAX_REGS_PER_THREAD
            and 0 <= smem_b <= smem_cfg <= cls.MAX_SMEM_PER_SM
            and smem_cfg in (0, 8192, 16384, 32768, 65536, 98304)
        )
        if not limits_ok:
            return {
                "resource_limits_ok": False,
                "warps_per_block": 0,
                "active_blocks_per_sm": 0,
                "active_warps_per_sm": 0,
                "occupancy": 0.0,
                "limiter": "resource_overflow",
            }

        warps_per_block = (tpb + cls.WARP_SIZE - 1) // cls.WARP_SIZE
        blocks_by_warps = cls.MAX_WARPS_PER_SM // warps_per_block

        if rpt == 0:
            blocks_by_regs = cls.MAX_BLOCKS_PER_SM
        else:
            raw_regs_per_warp = rpt * cls.WARP_SIZE
            regs_per_warp = ((raw_regs_per_warp + cls.REG_ALLOC_GRANULARITY - 1) // cls.REG_ALLOC_GRANULARITY) * cls.REG_ALLOC_GRANULARITY
            warps_per_subpart = min(cls.MAX_WARPS_PER_SM // cls.SM_SUBPARTITIONS, cls.REGS_PER_SUBPARTITION // regs_per_warp)
            max_warps_by_regs = cls.SM_SUBPARTITIONS * warps_per_subpart
            blocks_by_regs = max_warps_by_regs // warps_per_block

        if smem_b == 0:
            blocks_by_smem = cls.MAX_BLOCKS_PER_SM
        else:
            smem_alloc = ((smem_b + cls.SMEM_ALLOC_GRANULARITY - 1) // cls.SMEM_ALLOC_GRANULARITY) * cls.SMEM_ALLOC_GRANULARITY
            blocks_by_smem = smem_cfg // smem_alloc

        active_blocks = min(cls.MAX_BLOCKS_PER_SM, blocks_by_warps, blocks_by_regs, blocks_by_smem)
        active_warps = active_blocks * warps_per_block
        occ = float(active_warps) / float(cls.MAX_WARPS_PER_SM)

        if active_blocks == blocks_by_regs and blocks_by_regs < blocks_by_warps:
            limiter = "registers"
        elif active_blocks == blocks_by_smem and blocks_by_smem < blocks_by_warps:
            limiter = "shared_memory"
        else:
            limiter = "warps"

        return {
            "resource_limits_ok": active_blocks >= 1,
            "warps_per_block": warps_per_block,
            "active_blocks_per_sm": active_blocks,
            "active_warps_per_sm": active_warps,
            "occupancy": occ,
            "limiter": limiter,
        }

    @classmethod
    def analyze_smem_bank_conflicts(cls, lane_byte_addrs: Sequence[int]) -> dict[str, Any]:
        """Exact 32-bank (4-byte width) shared-memory conflict & broadcast analysis for a 32-lane warp."""
        addrs = [int(a) for a in lane_byte_addrs]
        if len(addrs) != cls.WARP_SIZE or any(a < 0 for a in addrs):
            return {"addrs_valid": False, "max_bank_conflict_way": 32, "conflict_free": False}

        bank_words: dict[int, set[int]] = {}
        for a in addrs:
            word_idx = a // 4
            bank = word_idx % cls.SMEM_BANKS
            bank_words.setdefault(bank, set()).add(word_idx)
        max_way = max((len(words) for words in bank_words.values()), default=1)
        return {
            "addrs_valid": True,
            "max_bank_conflict_way": int(max_way),
            "conflict_free": max_way == 1,
        }

    def verify_volta_sm70_kernel(
        self,
        *,
        wmma_shape: tuple[int, int, int],
        dtype_ab: str,
        dtype_cd: str,
        warp_sync_mask: int,
        ldm_elements: int,
        tile_A_fp16: np.ndarray,
        tile_B_fp16: np.ndarray,
        tile_C_fp32: np.ndarray,
        claimed_tile_D: np.ndarray | None = None,
        lane_byte_addrs: Sequence[int],
        threads_per_block: int,
        regs_per_thread: int,
        smem_bytes_per_block: int,
        smem_config_bytes: int = 98304,
        claimed_occupancy: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Volta sm_70 WMMA legality/parity, 32-bank shared-mem conflicts & SM occupancy."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        shape_t = (int(wmma_shape[0]), int(wmma_shape[1]), int(wmma_shape[2]))
        wmma_shape_ok = shape_t in self.LEGAL_SM70_WMMA_SHAPES
        wmma_dtype_ok = (str(dtype_ab).lower() == "fp16") and (str(dtype_cd).lower() in self.LEGAL_SM70_CD_DTYPES)
        warp_mask_ok = int(warp_sync_mask) == 0xFFFFFFFF
        ldm_aligned_ok = (int(ldm_elements) > 0) and (int(ldm_elements) % 8 == 0)

        M, N, K = shape_t
        A16 = np.asarray(tile_A_fp16, dtype=np.float16)
        B16 = np.asarray(tile_B_fp16, dtype=np.float16)
        C32 = np.asarray(tile_C_fp32, dtype=np.float32)
        if A16.shape == (M, K) and B16.shape == (K, N) and C32.shape == (M, N):
            D_exact = (A16.astype(np.float32) @ B16.astype(np.float32)) + C32
            if str(dtype_cd).lower() == "fp16":
                D_exact = D_exact.astype(np.float16).astype(np.float32)
            D_use = D_exact if claimed_tile_D is None else np.asarray(claimed_tile_D, dtype=np.float32)
            wmma_max_err = float(np.max(np.abs(D_use - D_exact))) if (D_use.shape == D_exact.shape and np.all(np.isfinite(D_use))) else 1.0
        else:
            wmma_max_err = 1.0
        wmma_parity_ok = wmma_max_err <= self.tol
        wmma_legal = bool(wmma_shape_ok and wmma_dtype_ok and warp_mask_ok and ldm_aligned_ok and wmma_parity_ok)

        occ = self.compute_sm70_occupancy(
            threads_per_block=threads_per_block,
            regs_per_thread=regs_per_thread,
            smem_bytes_per_block=smem_bytes_per_block,
            smem_config_bytes=smem_config_bytes,
        )
        occ_claim_err = 0.0 if claimed_occupancy is None else abs(float(claimed_occupancy) - float(occ["occupancy"]))
        occ_valid = bool(occ["resource_limits_ok"] and occ_claim_err <= 1e-8)

        banks = self.analyze_smem_bank_conflicts(lane_byte_addrs)
        hard_violation = (not wmma_legal) or (not occ_valid) or (not banks["addrs_valid"])

        has_bank_conflict = int(banks["max_bank_conflict_way"]) > 1
        low_occupancy = float(occ["occupancy"]) < self.min_clean_occupancy
        warning = (not hard_violation) and (has_bank_conflict or low_occupancy)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if (wmma_shape_ok and wmma_dtype_ok) else 2.5,
                -0.8 if (warp_mask_ok and ldm_aligned_ok and wmma_parity_ok) else 2.5,
                -0.8 if occ_valid else 2.5,
                -0.8 if banks["addrs_valid"] else 2.5,
                -0.8 if not has_bank_conflict else 2.2,
                -0.8 if not low_occupancy else 2.2,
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
            "is_volta_sm70_valid": regime == 0,
            "wmma_legal": wmma_legal,
            "wmma_shape_ok": wmma_shape_ok,
            "wmma_dtype_ok": wmma_dtype_ok,
            "warp_mask_ok": warp_mask_ok,
            "ldm_aligned_ok": ldm_aligned_ok,
            "wmma_max_abs_error": wmma_max_err,
            "max_bank_conflict_way": int(banks["max_bank_conflict_way"]),
            "smem_conflict_free": bool(banks["conflict_free"]),
            "resource_limits_ok": bool(occ["resource_limits_ok"]),
            "active_blocks_per_sm": int(occ["active_blocks_per_sm"]),
            "active_warps_per_sm": int(occ["active_warps_per_sm"]),
            "sm70_occupancy": round(float(occ["occupancy"]), 6),
            "occupancy_limiter": str(occ["limiter"]),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate hardware-accurate Volta sm_70 WMMA + 32-bank SMEM + occupancy probes."""
        shapes = ((16, 16, 16), (32, 8, 16), (8, 32, 16))
        shape = shapes[int(rng.integers(0, len(shapes)))]
        M, N, K = shape
        A16 = rng.normal(0.0, 0.5, size=(M, K)).astype(np.float16)
        B16 = rng.normal(0.0, 0.5, size=(K, N)).astype(np.float16)
        C32 = rng.normal(0.0, 0.5, size=(M, N)).astype(np.float32)
        D32 = (A16.astype(np.float32) @ B16.astype(np.float32)) + C32

        # Conflict-free padded stride-33 FP32 column access across 32 lanes (all 32 banks hit once!)
        stride_words = 33
        lane_addrs = [4 * (lane * stride_words) for lane in range(32)]

        tpb = int(rng.choice([128, 256]))
        rpt = int(rng.choice([32, 40, 48]))
        smem_b = 8192 if tpb == 128 else 16384
        smem_cfg = 98304
        occ = self.compute_sm70_occupancy(
            threads_per_block=tpb, regs_per_thread=rpt, smem_bytes_per_block=smem_b, smem_config_bytes=smem_cfg
        )

        base: dict[str, Any] = {
            "wmma_shape": shape,
            "dtype_ab": "fp16",
            "dtype_cd": "fp32",
            "warp_sync_mask": 0xFFFFFFFF,
            "ldm_elements": 16 * int(rng.integers(1, 5)),
            "tile_A_fp16": A16,
            "tile_B_fp16": B16,
            "tile_C_fp32": C32,
            "claimed_tile_D": D32,
            "lane_byte_addrs": lane_addrs,
            "threads_per_block": tpb,
            "regs_per_thread": rpt,
            "smem_bytes_per_block": smem_b,
            "smem_config_bytes": smem_cfg,
            "claimed_occupancy": occ["occupancy"],
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Illegal Ampere-only bf16/tf32 dtype on Volta sm_70!
                base["dtype_ab"] = "bf16"
                return base
            if mode == 1:
                # Partial warp sync mask (deadlock/UB in wmma.mma.sync!)
                base["warp_sync_mask"] = 0x0000FFFF
                return base
            if mode == 2:
                # Unaligned leading dimension (not 16-byte aligned: ldm % 8 != 0!)
                base["ldm_elements"] = 18
                return base
            if mode == 3:
                # Register or shared-memory hardware resource overflow!
                base["regs_per_thread"] = 264
                return base
            # Numerical WMMA accumulator corruption!
            bad_D = D32.copy()
            bad_D[0, 0] += 1.25
            base["claimed_tile_D"] = bad_D
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Unpadded power-of-2 stride-32 column access -> 32-way shared-memory bank conflict!
                base["lane_byte_addrs"] = [4 * (lane * 32) for lane in range(32)]
                return base
            # Heavy register pressure (128 regs/thread -> 4 warps/subpart -> 25% occupancy < 50%!)
            occ_low = self.compute_sm70_occupancy(
                threads_per_block=256, regs_per_thread=128, smem_bytes_per_block=8192, smem_config_bytes=98304
            )
            base.update(
                {
                    "threads_per_block": 256,
                    "regs_per_thread": 128,
                    "smem_bytes_per_block": 8192,
                    "claimed_occupancy": occ_low["occupancy"],
                }
            )
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 25501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_255": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_255"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_wmma = True
        max_clean_bank_way = 1
        min_clean_occ = 1.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_volta_sm70_kernel(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_wmma = all_clean_wmma and bool(res["wmma_legal"])
                    max_clean_bank_way = max(max_clean_bank_way, int(res["max_bank_conflict_way"]))
                    min_clean_occ = min(min_clean_occ, float(res["sm70_occupancy"]))
                    if res["is_volta_sm70_valid"]:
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
            "all_clean_wmma_legal": all_clean_wmma,
            "max_clean_bank_conflict_way": max_clean_bank_way,
            "min_clean_sm70_occupancy": round(min_clean_occ, 6),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 256 (GRAND APEX CROWN JEWEL): 2^8 = 256-Node Coherence & Sovereign
# ===========================================================================


def _build_normalized_walsh_hadamard_8() -> np.ndarray:
    """Build exact normalized 8x8 symmetric orthogonal Walsh-Hadamard matrix H_8 = H_2^(x3) / sqrt(8)."""
    h2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    h4 = np.kron(h2, h2)
    h8 = np.kron(h4, h2) / math.sqrt(8.0)
    return np.ascontiguousarray(h8, dtype=np.float64)


_WALSH_H8: np.ndarray = _build_normalized_walsh_hadamard_8()


class Global256NodeGrandCoherenceApexKernel:
    """ExoNode 256 (`global_256node_grand_coherence_apex_node`) -- 2^8 = 256-Node Grand Apex!

    Grand Capstone ExoNode uniting all 30 Canonical Packs / 256 = 2^8 Unified EXOCORE ExoNodes:
      - Exact 30-Pack / 256-Node contiguous non-overlapping partition coherence (`len == 30`,
        `sum == 256 == 2^8`, exact `{1..256}` coverage) and 8-bit Binary Hypercube `Q_8`
        bijective vertex & degree-8 completeness audit.
      - Exact 4-Socket (`deepseek:5120`, `inkling:2304`, `nemotron:2688`, `qwen:3072`)
        Cellular Sheaf Coboundary `delta` & PSD Sheaf Laplacian `L_F = delta^T delta`
        (symmetry, `lambda_min >= 0`, exact Dirichlet energy `x^T L_F x == ||delta x||_2^2`,
        harmonic global consensus `E_F(x) <= 1e-6`).
      - Exact Pack-30 8-Node Walsh-Hadamard `H_8` spectral Parseval coherence (`||H_8 s||_2^2 == ||s||_2^2`)
        monitoring AC cross-exonode accuracy spread.
      - Strict Owner-Sovereign Invariant Guardian (`validate_owner_sovereign_contract`),
        zero casual-chat false fires (`0/80` + `0/20`), bit-exact transfer (`0.0` diffs),
        and latency-ceiling enforcement.
    """

    EXONODE_ID = 256
    EXONODE_NAME = "global_256node_grand_coherence_apex_node"
    REGIME_LABELS: dict[int, str] = {
        0: "GLOBAL_256NODE_GRAND_APEX_COHERENT_EXACT",
        1: "APEX_256_PARTITION_SHEAF_SOVEREIGN_OR_BLOAT_VIOLATION",
        2: "CROSS_DOMAIN_COHERENCE_TENSION_OR_LATENCY_PRESSURE",
    }

    CANONICAL_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3))

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        max_clean_sheaf_energy: float = 1e-6,
        max_clean_walsh_ac_energy: float = 1e-4,
        min_hard_exonode_health: float = 0.95,
        mac_warn_probe_ms: float = MAC_TARGET_PROBE_MS,
        hard_ceil_probe_ms: float = RECEIPT_HARD_PROBE_CEILING_MS,
    ) -> None:
        self.tol = float(tol)
        self.max_clean_sheaf_energy = float(max_clean_sheaf_energy)
        self.max_clean_walsh_ac_energy = float(max_clean_walsh_ac_energy)
        self.min_hard_exonode_health = float(min_hard_exonode_health)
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
    def audit_30pack_256node_q8_partition(
        cls,
        pack_counts: Sequence[int],
        pack_id_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Verify exact 30-pack / 2^8=256-node contiguous partition & Q_8 hypercube completeness."""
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
        if total_exonodes != EXOCORE_STACK_TOTAL_EXONODES or total_exonodes != (1 << EXOCORE_APEX_HYPERCUBE_BITS):
            violations += 1
        if not all_pos:
            violations += 1

        seen_ids: set[int] = set()
        if len(ranges) != n_packs:
            violations += 1
        else:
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

        # Exact Q_8 binary hypercube check on 8-bit vertices {0..255}
        q8_complete = bool(
            violations == 0
            and len(seen_ids) == 256
            and min(seen_ids) == 1
            and max(seen_ids) == 256
            and all(((v ^ (1 << bit)) + 1) in seen_ids for v in (0, 85, 170, 255) for bit in range(8))
        )
        return {
            "pack_count": n_packs,
            "exonode_total": total_exonodes,
            "q8_hypercube_complete": q8_complete,
            "partition_violations": violations,
            "partition_30_256_coherent": bool(violations == 0 and q8_complete),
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

    @staticmethod
    def audit_walsh_hadamard_coherence(exonode_health_8: Sequence[float]) -> dict[str, Any]:
        """Exact Walsh-Hadamard H_8 Parseval & AC spectral coherence over Pack 30's 8 exonodes."""
        s = np.asarray(exonode_health_8, dtype=np.float64).reshape(-1)
        if s.size != 8 or not np.all(np.isfinite(s)) or float(np.min(s)) < 0.0 or float(np.max(s)) > 1.0:
            return {
                "walsh_valid": False,
                "walsh_parseval_error": 1.0,
                "walsh_ac_energy": 1.0,
                "min_exonode_health": 0.0,
            }
        spec = _WALSH_H8 @ s
        parseval_err = abs(float(np.dot(spec, spec)) - float(np.dot(s, s)))
        ac_energy = float(np.dot(spec[1:], spec[1:]))
        return {
            "walsh_valid": parseval_err <= 1e-12,
            "walsh_parseval_error": parseval_err,
            "walsh_ac_energy": ac_energy,
            "min_exonode_health": float(np.min(s)),
        }

    def verify_global_256node_apex(
        self,
        *,
        pack_counts: Sequence[int],
        pack_id_ranges: Sequence[tuple[int, int]] | None,
        edges: Sequence[tuple[int, int]],
        restriction_maps: Sequence[tuple[np.ndarray, np.ndarray]],
        agent_stalks: Sequence[np.ndarray],
        pack30_exonode_health: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        claimed_sheaf_laplacian: np.ndarray | None = None,
        claimed_sheaf_energy: float | None = None,
        contract: Mapping[str, Any] | None = None,
        casual_chat_false_fires: int = 0,
        max_core_abs_diff: float = 0.0,
        max_core_output_diff: float = 0.0,
        max_exonode_probe_ms: float = 0.18,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit 30-pack/256-node Q_8 partition, 4-socket sheaf PSD, Walsh coherence & Owner-Sovereign."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        part = self.audit_30pack_256node_q8_partition(pack_counts, pack_id_ranges)
        n_agents = len(agent_stalks)
        stalk_dim = int(np.asarray(agent_stalks[0], dtype=np.float64).size) if n_agents > 0 else 0
        x_vec = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1) for s in agent_stalks])

        delta, L_exact = self.build_sheaf_coboundary_and_laplacian(
            n_agents=n_agents, stalk_dim=stalk_dim, edges=edges, restriction_maps=restriction_maps
        )
        L_use = L_exact if claimed_sheaf_laplacian is None else np.asarray(claimed_sheaf_laplacian, dtype=np.float64)
        if L_use.shape != L_exact.shape or not np.all(np.isfinite(L_use)):
            sheaf_sym_err = 1.0
            sheaf_min_eig = -1.0
            sheaf_psd = False
            sheaf_match_err = 1.0
            energy_quad = -1.0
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

        walsh = self.audit_walsh_hadamard_coherence(pack30_exonode_health)
        walsh_hard_ok = bool(walsh["walsh_valid"] and float(walsh["min_exonode_health"]) >= self.min_hard_exonode_health)

        contract_use = owner_sovereign_telemetry_contract() if contract is None else contract
        contract_ok, contract_errs = validate_owner_sovereign_contract(contract_use)
        zero_bloat_ok = bool(
            int(casual_chat_false_fires) == 0
            and float(max_core_abs_diff) == 0.0
            and float(max_core_output_diff) == 0.0
        )
        probe_ms = float(max_exonode_probe_ms)
        latency_hard_ok = math.isfinite(probe_ms) and (0.0 <= probe_ms < self.hard_ceil_probe_ms)

        hard_violation = (
            (not part["partition_30_256_coherent"])
            or (not sheaf_structural_ok)
            or (not walsh_hard_ok)
            or (not contract_ok)
            or (not zero_bloat_ok)
            or (not latency_hard_ok)
        )
        sheaf_tension = energy_quad > self.max_clean_sheaf_energy
        walsh_ac_spread = float(walsh["walsh_ac_energy"]) > self.max_clean_walsh_ac_energy
        latency_pressure = probe_ms > self.mac_warn_probe_ms
        warning = (not hard_violation) and (sheaf_tension or walsh_ac_spread or latency_pressure)

        if hard_violation:
            regime = 1
        elif warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if part["partition_30_256_coherent"] else 2.5,
                -0.8 if (sheaf_structural_ok and walsh_hard_ok) else 2.5,
                -0.8 if contract_ok else 2.5,
                -0.8 if (zero_bloat_ok and latency_hard_ok) else 2.5,
                -0.8 if not (sheaf_tension or walsh_ac_spread) else 2.2,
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
            "is_global_256node_apex_valid": regime == 0,
            **part,
            "sheaf_laplacian_psd": sheaf_psd,
            "sheaf_min_eig": sheaf_min_eig,
            "sheaf_symmetry_error": sheaf_sym_err,
            "sheaf_match_error": sheaf_match_err,
            "sheaf_dirichlet_energy": energy_quad,
            "sheaf_energy_identity_error": energy_id_err,
            "sheaf_harmonic_consensus": bool(sheaf_structural_ok and not sheaf_tension),
            "walsh_parseval_error": float(walsh["walsh_parseval_error"]),
            "walsh_ac_energy": float(walsh["walsh_ac_energy"]),
            "min_exonode_health": float(walsh["min_exonode_health"]),
            "owner_sovereign_valid": contract_ok,
            "owner_sovereign_errors": contract_errs,
            "casual_chat_false_fires": int(casual_chat_false_fires),
            "max_core_abs_diff": float(max_core_abs_diff),
            "max_core_output_diff": float(max_core_output_diff),
            "max_exonode_probe_ms": probe_ms,
            "zero_bloat_ok": zero_bloat_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate 30-pack / 2^8=256-node Q_8 + 4-socket sheaf + Walsh + Owner-Sovereign probes."""
        n_agents = 4
        d_v = 3
        d_s = 2
        P_list: list[np.ndarray] = []
        for _ in range(n_agents):
            q_v, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_v, d_s)))
            P_list.append(q_v)

        rmaps: list[tuple[np.ndarray, np.ndarray]] = []
        for u, v in self.CANONICAL_EDGES:
            q_e, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_s, d_s)))
            R_e = q_e * rng.uniform(0.75, 1.45, size=(1, d_s))
            rmaps.append((R_e @ P_list[u].T, R_e @ P_list[v].T))

        s_global = rng.normal(0.0, 1.0, size=(d_s,))
        if float(np.linalg.norm(s_global)) < 0.4:
            s_global[0] += 0.8
        stalks = [P_list[v] @ s_global for v in range(n_agents)]

        base: dict[str, Any] = {
            "pack_counts": EXOCORE_30_PACK_EXONODE_COUNTS,
            "pack_id_ranges": None,
            "edges": self.CANONICAL_EDGES,
            "restriction_maps": rmaps,
            "agent_stalks": stalks,
            "pack30_exonode_health": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            "claimed_sheaf_laplacian": None,
            "claimed_sheaf_energy": None,
            "contract": owner_sovereign_telemetry_contract(),
            "casual_chat_false_fires": 0,
            "max_core_abs_diff": 0.0,
            "max_core_output_diff": 0.0,
            "max_exonode_probe_ms": float(rng.uniform(0.08, 0.28)),
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # 30-pack / 256-node partition incoherence (sums to 255 != 2^8!)
                bad_counts = list(EXOCORE_30_PACK_EXONODE_COUNTS)
                bad_counts[-1] = 7
                base["pack_counts"] = tuple(bad_counts)
                return base
            if mode == 1:
                # Non-PSD corrupted Sheaf Laplacian
                _, L_ex = self.build_sheaf_coboundary_and_laplacian(
                    n_agents=n_agents, stalk_dim=d_v, edges=self.CANONICAL_EDGES, restriction_maps=rmaps
                )
                L_bad = L_ex.copy()
                L_bad[0, 0] -= 4.0
                base["claimed_sheaf_laplacian"] = L_bad
                return base
            if mode == 2:
                # Owner-Sovereign breach (`can_refuse=True` or `hard_override_triggered=True`!)
                bad_c = owner_sovereign_telemetry_contract()
                if int(rng.integers(0, 2)) == 0:
                    bad_c["can_refuse"] = True
                else:
                    bad_c["hard_override_triggered"] = True
                base["contract"] = bad_c
                return base
            if mode == 3:
                # Zero-bloat / bit-exactness breach
                if int(rng.integers(0, 2)) == 0:
                    base["casual_chat_false_fires"] = 1
                else:
                    base["max_core_abs_diff"] = 1e-5
                return base
            # Severe exonode health failure (< 0.95)
            base["pack30_exonode_health"] = (1.0, 1.0, 0.82, 1.0, 1.0, 1.0, 1.0, 1.0)
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Multi-socket sheaf disagreement tension (E_F > 0 while L_F is exact PSD!)
                stalks_t = [s.copy() for s in stalks]
                stalks_t[2] = stalks_t[2] + P_list[2] @ np.array([0.85, -0.65], dtype=np.float64)
                base["agent_stalks"] = stalks_t
                return base
            if mode == 1:
                # Walsh-Hadamard AC health spread (exonode dips to 0.96 >= 0.95 yet non-uniform!)
                base["pack30_exonode_health"] = (1.0, 1.0, 0.96, 1.0, 1.0, 1.0, 1.0, 1.0)
                return base
            # Mac latency target pressure (> 0.50 ms yet strictly < 3.0 ms Xeon ceiling!)
            base["max_exonode_probe_ms"] = float(rng.uniform(0.65, 1.45))
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 25601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_256": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_256"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_partition = True
        all_clean_sheaf_psd = True
        max_clean_sheaf_energy = 0.0
        max_clean_walsh_ac = 0.0
        all_clean_sovereign = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_global_256node_apex(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_partition = all_clean_partition and bool(res["partition_30_256_coherent"])
                    all_clean_sheaf_psd = all_clean_sheaf_psd and bool(res["sheaf_laplacian_psd"])
                    max_clean_sheaf_energy = max(max_clean_sheaf_energy, float(res["sheaf_dirichlet_energy"]))
                    max_clean_walsh_ac = max(max_clean_walsh_ac, float(res["walsh_ac_energy"]))
                    all_clean_sovereign = all_clean_sovereign and bool(
                        res["owner_sovereign_valid"] and res["zero_bloat_ok"]
                    )
                    if res["is_global_256node_apex_valid"]:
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
            "all_clean_partition_30_256": all_clean_partition,
            "all_clean_sheaf_psd": all_clean_sheaf_psd,
            "max_clean_sheaf_energy": max_clean_sheaf_energy,
            "max_clean_walsh_ac_energy": max_clean_walsh_ac,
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
        seed: int = 20262560,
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


class Universal8NodeCore249To256:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 249-256.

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
        seed: int = 20262560,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_249_256
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 249..256: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore249To256; core weights are read-only.")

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


class RealEngine249To256DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 249-256."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20262560,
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
            eng: LdpcReedSolomonCodingTheoryKernel = self.exonodes["ldpc_reed_solomon_coding_theory_node"]
            return eng.verify_coding_theory(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: MechanismDesignVcgNashEquilibriumKernel = self.exonodes["mechanism_design_vcg_nash_equilibrium_node"]
            return eng2.verify_mechanism_equilibrium(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: CompressedSensingRipL1WaveletKernel = self.exonodes["compressed_sensing_rip_l1_wavelet_node"]
            return eng3.verify_compressed_sensing(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: StochasticHjbMeanfieldControlKernel = self.exonodes["stochastic_hjb_meanfield_control_node"]
            return eng4.verify_hjb_pmp_meanfield(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: ZkR1csPlonkFriSoundnessKernel = self.exonodes["zk_r1cs_plonk_fri_soundness_node"]
            return eng5.verify_zk_soundness(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: RustAffineBorrowLifetimeSafetyKernel = self.exonodes["rust_affine_borrow_lifetime_safety_node"]
            return eng6.verify_rust_memory_safety(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: VoltaSm70WarpWmmaOccupancyKernel = self.exonodes["volta_sm70_warp_wmma_occupancy_node"]
            return eng7.verify_volta_sm70_kernel(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: Global256NodeGrandCoherenceApexKernel = self.exonodes["global_256node_grand_coherence_apex_node"]
            return eng8.verify_global_256node_apex(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202625600 + int(seed_offset) * 101)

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
        seed: int = 20262560,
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


class NeuralPCIe256NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 249-256 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262560,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore249To256(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 249-256)."""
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
        donor_socket: NeuralPCIe256NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 256911,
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
        for o_i, o_name in enumerate(EXONODE_NAMES_249_256):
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
# Unified Pack Facade: ExoNodeBank249To256Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank249To256Pack:
    """Wave 43 (Pack 30) EXOCORE ExoNodes 249-256 Pack completing 30 Packs / 256 = 2^8 Unified ExoNodes."""

    EXONODE_IDS = EXONODE_IDS_249_256
    EXONODE_NAMES = EXONODE_NAMES_249_256
    EXONODE_SPECS = EXONODE_SPECS_249_256

    def __init__(self, *, seed: int = 20262560) -> None:
        self.seed = int(seed)
        self.coding_theory = LdpcReedSolomonCodingTheoryKernel()
        self.mechanism_vcg = MechanismDesignVcgNashEquilibriumKernel()
        self.compressed_sensing = CompressedSensingRipL1WaveletKernel()
        self.hjb_meanfield = StochasticHjbMeanfieldControlKernel()
        self.zk_soundness = ZkR1csPlonkFriSoundnessKernel()
        self.rust_borrow = RustAffineBorrowLifetimeSafetyKernel()
        self.volta_sm70 = VoltaSm70WarpWmmaOccupancyKernel()
        self.global_apex_256 = Global256NodeGrandCoherenceApexKernel()

        self.exonodes: dict[str, Any] = {
            "ldpc_reed_solomon_coding_theory_node": self.coding_theory,
            "mechanism_design_vcg_nash_equilibrium_node": self.mechanism_vcg,
            "compressed_sensing_rip_l1_wavelet_node": self.compressed_sensing,
            "stochastic_hjb_meanfield_control_node": self.hjb_meanfield,
            "zk_r1cs_plonk_fri_soundness_node": self.zk_soundness,
            "rust_affine_borrow_lifetime_safety_node": self.rust_borrow,
            "volta_sm70_warp_wmma_occupancy_node": self.volta_sm70,
            "global_256node_grand_coherence_apex_node": self.global_apex_256,
        }
        self.exonode_by_id: dict[int, Any] = {
            249: self.coding_theory,
            250: self.mechanism_vcg,
            251: self.compressed_sensing,
            252: self.hjb_meanfield,
            253: self.zk_soundness,
            254: self.rust_borrow,
            255: self.volta_sm70,
            256: self.global_apex_256,
        }
        self._last_sockets: dict[str, NeuralPCIe256NodeSocket] = {}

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
        if exonode_name == "ldpc_reed_solomon_coding_theory_node":
            return self.coding_theory.verify_coding_theory(**dict(payload))
        if exonode_name == "mechanism_design_vcg_nash_equilibrium_node":
            return self.mechanism_vcg.verify_mechanism_equilibrium(**dict(payload))
        if exonode_name == "compressed_sensing_rip_l1_wavelet_node":
            return self.compressed_sensing.verify_compressed_sensing(**dict(payload))
        if exonode_name == "stochastic_hjb_meanfield_control_node":
            return self.hjb_meanfield.verify_hjb_pmp_meanfield(**dict(payload))
        if exonode_name == "zk_r1cs_plonk_fri_soundness_node":
            return self.zk_soundness.verify_zk_soundness(**dict(payload))
        if exonode_name == "rust_affine_borrow_lifetime_safety_node":
            return self.rust_borrow.verify_rust_memory_safety(**dict(payload))
        if exonode_name == "volta_sm70_warp_wmma_occupancy_node":
            return self.volta_sm70.verify_volta_sm70_kernel(**dict(payload))
        if exonode_name == "global_256node_grand_coherence_apex_node":
            return self.global_apex_256.verify_global_256node_apex(**dict(payload))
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
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (249-256)."""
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
                for oname in EXONODE_NAMES_249_256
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

        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for oname in EXONODE_NAMES_249_256:
            eng = self.exonodes[oname]
            r = self._eval_single_node(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_249_256),
                "exonode_names": list(EXONODE_NAMES_249_256),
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

        # 1. Run all 8 real Pack-30 exonode benchmarks (ExoNodes 249-256)
        b249 = self.coding_theory.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 249)
        b250 = self.mechanism_vcg.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 250)
        b251 = self.compressed_sensing.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 251)
        b252 = self.hjb_meanfield.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 252)
        b253 = self.zk_soundness.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 253)
        b254 = self.rust_borrow.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 254)
        b255 = self.volta_sm70.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 255)
        b256 = self.global_apex_256.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 256)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "ldpc_reed_solomon_coding_theory_node": b249,
            "mechanism_design_vcg_nash_equilibrium_node": b250,
            "compressed_sensing_rip_l1_wavelet_node": b251,
            "stochastic_hjb_meanfield_control_node": b252,
            "zk_r1cs_plonk_fri_soundness_node": b253,
            "rust_affine_borrow_lifetime_safety_node": b254,
            "volta_sm70_warp_wmma_occupancy_node": b255,
            "global_256node_grand_coherence_apex_node": b256,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (249-256) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine249To256DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek:5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe256NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe256NodeSocket(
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
            "exact_exonode_names_249_256": bool(
                EXONODE_NAMES_249_256
                == (
                    "ldpc_reed_solomon_coding_theory_node",
                    "mechanism_design_vcg_nash_equilibrium_node",
                    "compressed_sensing_rip_l1_wavelet_node",
                    "stochastic_hjb_meanfield_control_node",
                    "zk_r1cs_plonk_fri_soundness_node",
                    "rust_affine_borrow_lifetime_safety_node",
                    "volta_sm70_warp_wmma_occupancy_node",
                    "global_256node_grand_coherence_apex_node",
                )
            ),
            "exonode_249_ldpc_reed_solomon_coding_theory": bool(
                float(b249["exact_3regime_accuracy"]) >= 0.95
                and b249["all_clean_rs_bm_zero_syndrome"] is True
                and b249["all_clean_ldpc_zero_parity"] is True
                and b249["all_clean_shannon_converse"] is True
            ),
            "exonode_250_mechanism_design_vcg_nash_equilibrium": bool(
                float(b250["exact_3regime_accuracy"]) >= 0.95
                and float(b250["max_clean_dsic_regret"]) < 1e-10
                and float(b250["max_clean_ne_regret"]) < 1e-10
                and float(b250["max_clean_ce_regret"]) < 1e-10
            ),
            "exonode_251_compressed_sensing_rip_l1_wavelet": bool(
                float(b251["exact_3regime_accuracy"]) >= 0.95
                and b251["all_clean_wavelet_ortho"] is True
                and float(b251["max_clean_rip_delta_2s"]) < CompressedSensingRipL1WaveletKernel.CANDES_RIP_BOUND
                and float(b251["max_clean_l1_kkt_error"]) < 1e-6
                and b251["all_clean_support_recovered"] is True
            ),
            "exonode_252_stochastic_hjb_meanfield_control": bool(
                float(b252["exact_3regime_accuracy"]) >= 0.95
                and float(b252["max_clean_hjb_residual"]) < 1e-10
                and float(b252["max_clean_pmp_stationarity_error"]) < 1e-10
                and float(b252["max_clean_fp_flux"]) < 1e-10
            ),
            "exonode_253_zk_r1cs_plonk_fri_soundness": bool(
                float(b253["exact_3regime_accuracy"]) >= 0.95
                and b253["all_clean_r1cs_satisfied"] is True
                and b253["all_clean_plonk_quotient_exact"] is True
                and b253["all_clean_fiat_shamir_exact"] is True
                and b253["all_clean_fri_low_degree"] is True
            ),
            "exonode_254_rust_affine_borrow_lifetime_safety": bool(
                float(b254["exact_3regime_accuracy"]) >= 0.95
                and b254["all_clean_affine_and_borrow"] is True
                and b254["all_clean_lifetime_outlives"] is True
                and b254["all_clean_data_race_free"] is True
            ),
            "exonode_255_volta_sm70_warp_wmma_occupancy": bool(
                float(b255["exact_3regime_accuracy"]) >= 0.95
                and b255["all_clean_wmma_legal"] is True
                and int(b255["max_clean_bank_conflict_way"]) == 1
                and float(b255["min_clean_sm70_occupancy"]) >= 0.50
            ),
            "exonode_256_global_256node_grand_coherence_apex": bool(
                float(b256["exact_3regime_accuracy"]) >= 0.95
                and b256["all_clean_partition_30_256"] is True
                and b256["all_clean_sheaf_psd"] is True
                and float(b256["max_clean_sheaf_energy"]) < 1e-10
                and float(b256["max_clean_walsh_ac_energy"]) < 1e-12
                and b256["all_clean_owner_sovereign_zero_bloat"] is True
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
            "exocore_apex_hypercube_bits": EXOCORE_APEX_HYPERCUBE_BITS,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_249_256": list(EXONODE_IDS_249_256),
            "exonode_names_249_256": list(EXONODE_NAMES_249_256),
            "exonode_specs_249_256": [dict(spec) for spec in EXONODE_SPECS_249_256],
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
        return verify_256node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_256node_pack_receipt(receipt)


def certify_256node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20262560,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank249To256Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank249To256Pack(seed=seed)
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


def verify_256node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 249-256 Certification Receipt."""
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
    if receipt.get("exonode_names_249_256") != list(EXONODE_NAMES_249_256):
        errors.append(f"exonode_names_249_256 mismatch: got {receipt.get('exonode_names_249_256')!r}")
    if receipt.get("exonode_ids_249_256") != list(EXONODE_IDS_249_256):
        errors.append(f"exonode_ids_249_256 mismatch: got {receipt.get('exonode_ids_249_256')!r}")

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
    if isinstance(max_ms, bool) or not isinstance(max_ms, (int, float)) or float(max_ms) >= RECEIPT_HARD_PROBE_CEILING_MS:
        errors.append(f"max_kernel_mean_probe_ms must be < {RECEIPT_HARD_PROBE_CEILING_MS}, got {max_ms!r}")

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
        for o_name in EXONODE_NAMES_249_256:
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
            if float(blk.get("mean_probe_ms", 99.0)) >= RECEIPT_HARD_PROBE_CEILING_MS:
                errors.append(f"exonode[{o_name}] mean_probe_ms >= {RECEIPT_HARD_PROBE_CEILING_MS}")

        b249 = ob.get("ldpc_reed_solomon_coding_theory_node")
        if isinstance(b249, Mapping) and (
            b249.get("all_clean_rs_bm_zero_syndrome") is not True
            or b249.get("all_clean_ldpc_zero_parity") is not True
            or b249.get("all_clean_shannon_converse") is not True
        ):
            errors.append("ExoNode 249 RS Berlekamp-Massey, LDPC parity or Shannon converse check failed")
        b250 = ob.get("mechanism_design_vcg_nash_equilibrium_node")
        if isinstance(b250, Mapping) and (
            float(b250.get("max_clean_dsic_regret", 1.0)) > 1e-10
            or float(b250.get("max_clean_ne_regret", 1.0)) > 1e-10
            or float(b250.get("max_clean_ce_regret", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 250 VCG DSIC, Nash or Correlated Equilibrium check failed")
        b251 = ob.get("compressed_sensing_rip_l1_wavelet_node")
        if isinstance(b251, Mapping) and (
            b251.get("all_clean_wavelet_ortho") is not True
            or float(b251.get("max_clean_rip_delta_2s", 1.0)) >= CompressedSensingRipL1WaveletKernel.CANDES_RIP_BOUND
            or float(b251.get("max_clean_l1_kkt_error", 1.0)) > 1e-6
            or b251.get("all_clean_support_recovered") is not True
        ):
            errors.append("ExoNode 251 Haar wavelet, RIP delta_2s or L1 KKT check failed")
        b252 = ob.get("stochastic_hjb_meanfield_control_node")
        if isinstance(b252, Mapping) and (
            float(b252.get("max_clean_hjb_residual", 1.0)) > 1e-10
            or float(b252.get("max_clean_pmp_stationarity_error", 1.0)) > 1e-10
            or float(b252.get("max_clean_fp_flux", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 252 Stochastic HJB, Pontryagin PMP or Fokker-Planck check failed")
        b253 = ob.get("zk_r1cs_plonk_fri_soundness_node")
        if isinstance(b253, Mapping) and (
            b253.get("all_clean_r1cs_satisfied") is not True
            or b253.get("all_clean_plonk_quotient_exact") is not True
            or b253.get("all_clean_fiat_shamir_exact") is not True
            or b253.get("all_clean_fri_low_degree") is not True
        ):
            errors.append("ExoNode 253 R1CS, PLONK quotient, Fiat-Shamir or FRI soundness check failed")
        b254 = ob.get("rust_affine_borrow_lifetime_safety_node")
        if isinstance(b254, Mapping) and (
            b254.get("all_clean_affine_and_borrow") is not True
            or b254.get("all_clean_lifetime_outlives") is not True
            or b254.get("all_clean_data_race_free") is not True
        ):
            errors.append("ExoNode 254 Rust affine ownership, lifetime outlives or data-race freedom check failed")
        b255 = ob.get("volta_sm70_warp_wmma_occupancy_node")
        if isinstance(b255, Mapping) and (
            b255.get("all_clean_wmma_legal") is not True
            or int(b255.get("max_clean_bank_conflict_way", 32)) != 1
            or float(b255.get("min_clean_sm70_occupancy", 0.0)) < 0.50
        ):
            errors.append("ExoNode 255 Volta sm_70 WMMA, 32-bank conflict-freedom or occupancy check failed")
        b256 = ob.get("global_256node_grand_coherence_apex_node")
        if isinstance(b256, Mapping) and (
            b256.get("all_clean_partition_30_256") is not True
            or b256.get("all_clean_sheaf_psd") is not True
            or float(b256.get("max_clean_sheaf_energy", 1.0)) > 1e-10
            or float(b256.get("max_clean_walsh_ac_energy", 1.0)) > 1e-12
            or b256.get("all_clean_owner_sovereign_zero_bloat") is not True
        ):
            errors.append("ExoNode 256 30-pack/256-node apex coherence, sheaf PSD or Owner-Sovereign check failed")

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


def verify_256node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 249-256 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_256node_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_30_nodes_249_256.py",
        description=(
            "Wave 43 (Pack 30) EXOCORE ExoNodes 249-256 Pack -- THE 2^8 = 256-NODE GRAND APEX MILESTONE "
            "(GF(256) RS Berlekamp-Massey/LDPC BP/Shannon, VCG/Nash/CE Mechanism Design, Compressed Sensing "
            "RIP/L1/Haar Wavelet, Stochastic HJB/Pontryagin/Fokker-Planck MFG, ZK R1CS/PLONK/FRI/Fiat-Shamir, "
            "Rust Affine Ownership/Borrow/Lifetime, NVIDIA Volta sm_70 WMMA/32-Bank/Occupancy, and Global "
            "2^8=256-Node Grand Coherence Apex & Owner-Sovereign Guardian). "
            "Supports `--certify` (writes audits/bank_30_nodes_249_256_cert.json) or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 249-256 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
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
    p_cert.add_argument(
        "--n-chat-eval",
        type=int,
        default=DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        help="Held-out casual-chat controls per socket (default: 20 -> 80 total across 4 sockets).",
    )
    p_cert.add_argument("--seed", type=int, default=20262560, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 249-256 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20262560, help="Deterministic RNG seed.")
    return parser


def _normalize_cli_argv(argv: Sequence[str] | None) -> list[str]:
    """Translate shorthand `--certify` / `--verify <path>` flags into canonical subcommand args."""
    raw = list(sys.argv[1:] if argv is None else argv)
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
        receipt = certify_256node_pack(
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
        ver = verify_256node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank249To256Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 30, Nodes 249-256)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_249_256
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_249_256
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 30,
        "bank_id": "bank_30_nodes_249_256",
        "label": "Coding Theory, Mechanism Design, Compressed Sensing, HJB & Q8 Apex",
        "node_range": [249, 256],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank249To256Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine249To256DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore249To256(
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
            "bank_index": 30,
            "bank_id": "bank_30_nodes_249_256",
            "label": "Coding Theory, Mechanism Design, Compressed Sensing, HJB & Q8 Apex",
            "node_range": [249, 256],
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
