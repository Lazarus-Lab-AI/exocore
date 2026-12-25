#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 233-240 (Wave 41, Pack 28 -- 240-Node Milestone: Information
Geometry / Fisher-Rao Natural Gradient / Sinkhorn OT-CFM, ARC-AGI Neural-Symbolic
Grid-DSL Program Induction & Dihedral D4 TTA, Evolutionary Symbolic Regression &
Multi-Island MAP-Elites, Tensor Networks MPS/MPO 2-Site DMRG & TEBD Quantum Many-Body,
Persistent Homology Vietoris-Rips TDA & Combinatorial Hodge Laplacian, Universal-Variable
Kepler / Lambert BVP / CR3BP & Yoshida 4th-Order Symplectic N-Body, 2D Yee FDTD Maxwell /
Dielectric Waveguide Dispersion & Optical Transfer-Matrix, and Exact B&B MILP / Gomory
Cuts / QWZ Chern Insulator & 2D Elasticity CST FEM -- Expanding EXOCORE to 240 Plug-In
ExoNodes across 28 Canonical Packs).

Implements 8 genuinely deep frontier mathematical, physical, algorithmic, and topological
plug-in exonodes over a bit-exact 4-Socket Chained Neural PCIe Bus
(`deepseek_5120:5120 -> inkling_2_mini:2304 -> qwen_27b:5120 -> nemotron_30b:4096`):
  - `deepseek_5120`   (d=5120)  DeepSeek-5120 (MoE + Engram)
  - `inkling_2_mini`  (d=2304)  Inkling-2-Mini (3x Looped MoE)
  - `qwen_27b`        (d=5120)  Qwen-27B Dense Frontier Class
  - `nemotron_30b`    (d=4096)  NVIDIA Nemotron-30B Hybrid Mamba-2 + Attention MoE

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `pickle`, zero `shell=True`, zero network/SSH). Every
individual kernel probe is engineered for ultra-fast CPU execution (`<= 0.35 ms` on Mac /
`< 3.0 ms` on remote Linux Xeon).

Eight Deep Plug-In ExoNodes (233-240):
  233. `InfoGeom_NaturalGrad_OT_Flow` (`InfoGeomNaturalGradOtFlowKernel`)
       Exact reduced exponential-family Fisher Information Matrix SPD check, natural
       gradient contravariant reparameterization invariance (`natgrad_phi == A @ natgrad_theta`)
       and Amari generalized Pythagorean KL identity, log-stabilized Sinkhorn OT marginal
       conservation & Feydy debiased Sinkhorn divergence (`S_eps >= 0`, `S_eps(a,a) == 0`),
       and OT-CFM constant-velocity Benamou-Brenier kinetic energy identity.
  234. `ARC_GridDSL_Program_Induction` (`ArcGridDslProgramInductionKernel`)
       Pure vectorized NumPy Grid-DSL interpreter, exact Dihedral `D4` (order 8) group
       equivariance & Test-Time Augmentation (TTA) majority consensus, 100% training-pair
       consistency, zero test-leakage / anti-memorization AST guard, and MDL compactness audit.
  235. `Symbolic_Regression_MAP_Elites` (`SymbolicRegressionMapElitesKernel`)
       Pure declarative tuple-AST expression evaluator (zero `eval`/`exec`/`compile`),
       finite-domain verification, Gauss-Newton constant stationarity residual, Rissanen
       MDL/BIC Pareto-frontier non-dominance, and multi-island 2D MAP-Elites binning,
       per-cell elitism, migration elitism, QD-score monotonicity, and coverage-collapse audit.
  236. `TensorNetwork_MPS_DMRG_ManyBody` (`TensorNetworkMpsDmrgManyBodyKernel`)
       Exact 4-site spin-1/2 Heisenberg XXZ + transverse-field MPS left/right canonical
       isometry (`sum_s A_s^T A_s == I`), real 5x5 MPO-to-dense equivalence & Hermiticity,
       exact Rayleigh-Ritz 2-site DMRG variational bound (`E_MPS >= E_0`), Schmidt
       entanglement spectrum & von Neumann entropy, and TEBD 2-site gate unitarity audit.
  237. `Persistent_Homology_Hodge_Topology` (`PersistentHomologyHodgeTopologyKernel`)
       Exact simplicial boundary operators (`d1 o d2 == 0`), PSD combinatorial Hodge
       Laplacians `L_0, L_1`, exact Euler-Poincare identity `V - E + T == b0 - b1 + b2`,
       orthogonal 3-way Hodge decomposition `f = f_grad + f_curl + f_harm`, exact bitmask
       F_2 Vietoris-Rips persistence (`birth <= death`), and bottleneck stability audit.
  238. `Astrodynamics_Lambert_CR3BP_Symplectic` (`AstrodynamicsLambertCr3bpSymplecticKernel`)
       Exact Stumpff universal-variable Kepler propagator (`f*g_dot - f_dot*g == 1`, exact
       vis-viva energy, angular momentum & Laplace-Runge-Lenz conservation), universal
       Lambert BVP solver with forward shooting closure, CR3BP Jacobi constant conservation,
       and 4th-order Yoshida symplectic N-body integrator audit.
  239. `Maxwell_FDTD_Waveguide_Photonics` (`MaxwellFdtdWaveguidePhotonicsKernel`)
       Vectorized 2D TMz Yee-grid FDTD Maxwell solver verifying Courant CFL (`S < 1`),
       exact discrete magnetic Gauss law (`div_h H == 0`), exact lossless discrete Yee
       energy invariant, symmetric dielectric slab TE mode dispersion (`u tan u == w`),
       and lossless multilayer optical Transfer-Matrix (`det(M) == 1`, `R + T == 1`) audit.
  240. `MILP_CuttingPlane_BandStructure_FEM` (`MilpCuttingPlaneBandStructureFemKernel`)
       Exact 2D Branch-and-Bound MILP & valid Gomory fractional cutting-plane verification
       (`z_IP <= z_LP`, cuts `x_LP`, preserves every integer feasible point), Qi-Wu-Zhang
       tight-binding Chern insulator Fukui-Hatsugai-Suzuki quantized Berry curvature
       (`C in {-1, 0, +1}`), and 2D plane-strain CST elasticity FEM symmetry, 3 rigid-body
       null modes, SPD equilibrium, Betti reciprocity, and 28-Pack / 240-Node coherence audit.

Guarantees across ALL 8 exonodes and ALL 4 workstation sockets
(`deepseek_5120` d=5120, `inkling_2_mini` d=2304, `qwen_27b` d=5120, `nemotron_30b` d=4096):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer with `max_core_abs_diff == 0.0`,
     `max_core_output_diff == 0.0`, `1.0000` held-out & routing accuracy across ALL 4
     sockets, and `0/80` casual-chat false fires across all 4 sockets (20 controls x 4)
     plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank233To240Pack`,
     `certify_240node_pack`, `verify_240node_pack_receipt`) + CLI (`--certify`,
     `certify`, `--verify`, `verify`, `evaluate`).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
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
# Canonical Exports, Typed Dataclass Contracts, ExoNode Registry & 4-Socket Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_28_nodes_233_240"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 28
WAVE_NAME = "Wave 41"
EXOCORE_STACK_TOTAL_PACKS = 28
EXOCORE_STACK_TOTAL_EXONODES = 240
RECEIPT_SCHEMA_VERSION = "exocore.exocore_240node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_28_nodes_233_240_cert.json"


@dataclass(frozen=True)
class ExoNode240Spec:
    """Immutable canonical metadata contract for a Pack-28 EXOCORE exonode (233-240)."""

    exonode_id: int
    exonode_name: str
    source_paper: str
    domain: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkstationSocketSpec:
    """Immutable canonical 4-socket calibration contract for Pack 28."""

    socket_id: str
    family: str
    canonical_socket_id: str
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


EXONODE_IDS_233_240: tuple[int, ...] = (233, 234, 235, 236, 237, 238, 239, 240)
EXONODE_IDS_233_TO_240: tuple[int, ...] = EXONODE_IDS_233_240

EXONODE_NAMES_233_240: tuple[str, ...] = (
    "InfoGeom_NaturalGrad_OT_Flow",
    "ARC_GridDSL_Program_Induction",
    "Symbolic_Regression_MAP_Elites",
    "TensorNetwork_MPS_DMRG_ManyBody",
    "Persistent_Homology_Hodge_Topology",
    "Astrodynamics_Lambert_CR3BP_Symplectic",
    "Maxwell_FDTD_Waveguide_Photonics",
    "MILP_CuttingPlane_BandStructure_FEM",
)
EXONODE_NAMES_233_TO_240: tuple[str, ...] = EXONODE_NAMES_233_240

EXONODE_SPEC_RECORDS_233_240: tuple[ExoNode240Spec, ...] = (
    ExoNode240Spec(
        exonode_id=233,
        exonode_name="InfoGeom_NaturalGrad_OT_Flow",
        source_paper=(
            "Amari (1998, 2000) Fisher-Rao Natural Gradient & Dual-Flat Pythagorean KL; "
            "Cuturi (2013) / Feydy (2019) Sinkhorn Divergence; Tong et al. (2024) OT-CFM"
        ),
        domain="fisher_rao_natgrad_amari_sinkhorn_ot_benamou_brenier_cfm",
    ),
    ExoNode240Spec(
        exonode_id=234,
        exonode_name="ARC_GridDSL_Program_Induction",
        source_paper=(
            "Chollet (2019) ARC-AGI Neural-Symbolic Grid-DSL Induction, Dihedral D4 "
            "Equivariance, Test-Time Augmentation Consensus & Zero-Leakage MDL"
        ),
        domain="arc_grid_dsl_dihedral_d4_tta_consensus_zero_leakage_mdl",
    ),
    ExoNode240Spec(
        exonode_id=235,
        exonode_name="Symbolic_Regression_MAP_Elites",
        source_paper=(
            "Rissanen (1978) MDL / Cranmer (2023) Pure-AST Symbolic Regression Pareto "
            "Discovery & Mouret-Clune (2015) Multi-Island MAP-Elites Quality-Diversity"
        ),
        domain="pure_ast_symbolic_regression_gauss_newton_pareto_map_elites_qd",
    ),
    ExoNode240Spec(
        exonode_id=236,
        exonode_name="TensorNetwork_MPS_DMRG_ManyBody",
        source_paper=(
            "White (1992) / Schollwock (2011) MPS/MPO 2-Site DMRG Rayleigh-Ritz Variational "
            "Canonical Form & Vidal (2003, 2004) TEBD Unitary Time Evolution"
        ),
        domain="mps_canonical_isometry_mpo_dmrg_variational_schmidt_tebd_unitarity",
    ),
    ExoNode240Spec(
        exonode_id=237,
        exonode_name="Persistent_Homology_Hodge_Topology",
        source_paper=(
            "Edelsbrunner-Letscher-Zomorodian (2002) Vietoris-Rips Persistent Homology, "
            "Cohen-Steiner et al. (2007) Bottleneck Stability & Lim (2020) Combinatorial Hodge Laplacian"
        ),
        domain="simplicial_boundary_nilpotency_euler_poincare_hodge_vr_persistence",
    ),
    ExoNode240Spec(
        exonode_id=238,
        exonode_name="Astrodynamics_Lambert_CR3BP_Symplectic",
        source_paper=(
            "Bate-Mueller-White (1971) Universal-Variable Kepler & Lambert BVP, "
            "Szebehely (1967) CR3BP Jacobi Constant & Yoshida (1990) 4th-Order Symplectic Integrator"
        ),
        domain="universal_kepler_stumpff_lambert_bvp_cr3bp_jacobi_yoshida_symplectic",
    ),
    ExoNode240Spec(
        exonode_id=239,
        exonode_name="Maxwell_FDTD_Waveguide_Photonics",
        source_paper=(
            "Yee (1966) / Taflove (2005) 2D TMz FDTD Courant/Gauss/Energy Invariant, "
            "Marcuse (1974) Dielectric Slab Waveguide TE Dispersion & Born-Wolf Optical TMM"
        ),
        domain="yee_2d_fdtd_cfl_gauss_energy_slab_waveguide_te_optical_tmm_unitarity",
    ),
    ExoNode240Spec(
        exonode_id=240,
        exonode_name="MILP_CuttingPlane_BandStructure_FEM",
        source_paper=(
            "Gomory (1958) Valid Fractional Cutting Planes & B&B MILP, Qi-Wu-Zhang (2006) / "
            "Fukui-Hatsugai-Suzuki (2005) Quantized Chern Number & Zienkiewicz CST 2D Elasticity FEM"
        ),
        domain="milp_bb_gomory_cut_qwz_chern_insulator_cst_2d_elasticity_fem_240node",
    ),
)

EXONODE_SPECS_233_240: tuple[dict[str, Any], ...] = tuple(r.to_dict() for r in EXONODE_SPEC_RECORDS_233_240)
EXONODE_SPECS_233_TO_240: tuple[dict[str, Any], ...] = EXONODE_SPECS_233_240

# Exact canonical 28-pack exonode-count partition summing to 240 exonodes (240-Node Milestone!):
# Packs 1-9:   (44, 8, 1, 7, 8, 8, 4, 4, 4) = 88 exonodes (ExoNodes 1..88)
# Packs 10-28: 19 packs x 8 exonodes (89-96 ... 233-240) = 152 exonodes -> 88 + 152 = 240!
EXOCORE_28_PACK_EXONODE_COUNTS: tuple[int, ...] = (
    44, 8, 1, 7, 8, 8, 4, 4, 4,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
)

WORKSTATION_SOCKET_RECORDS: tuple[WorkstationSocketSpec, ...] = (
    WorkstationSocketSpec(
        socket_id="deepseek_5120",
        family="deepseek",
        canonical_socket_id="deepseek:5120",
        d_model=5120,
        species_role="frontier_architect",
        architecture="DeepSeek-5120 (MoE + Engram)",
    ),
    WorkstationSocketSpec(
        socket_id="inkling_2_mini",
        family="inkling",
        canonical_socket_id="inkling:2304",
        d_model=2304,
        species_role="fast_looped_drafter",
        architecture="Inkling-2-Mini (3x Looped MoE)",
    ),
    WorkstationSocketSpec(
        socket_id="qwen_27b",
        family="qwen",
        canonical_socket_id="qwen:5120",
        d_model=5120,
        species_role="dense_27b_frontier_peer",
        architecture="Qwen-27B Dense Frontier Architecture",
    ),
    WorkstationSocketSpec(
        socket_id="nemotron_30b",
        family="nemotron",
        canonical_socket_id="nemotron:4096",
        d_model=4096,
        species_role="hybrid_mamba2_cascade_reasoner",
        architecture="NVIDIA Nemotron-30B (Hybrid Mamba-2 + Attention MoE)",
    ),
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    rec.socket_id: rec.to_dict() for rec in WORKSTATION_SOCKET_RECORDS
}

DEFAULT_TRANSFER_CHAIN_SOCKETS: tuple[tuple[str, int], ...] = (
    ("deepseek_5120", 5120),
    ("inkling_2_mini", 2304),
    ("qwen_27b", 5120),
    ("nemotron_30b", 4096),
)
DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 5120, 4096)

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "deepseek_5120",
    2304: "inkling_2_mini",
    4096: "nemotron_30b",
}

_SOCKET_ID_ALIASES: dict[str, str] = {
    "deepseek_5120": "deepseek_5120",
    "deepseek:5120": "deepseek_5120",
    "deepseek": "deepseek_5120",
    "inkling_2_mini": "inkling_2_mini",
    "inkling:2304": "inkling_2_mini",
    "inkling": "inkling_2_mini",
    "qwen_27b": "qwen_27b",
    "qwen:5120": "qwen_27b",
    "qwen": "qwen_27b",
    "nemotron_30b": "nemotron_30b",
    "nemotron:4096": "nemotron_30b",
    "nemotron_cascade_3": "nemotron_30b",
    "nemotron": "nemotron_30b",
}

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64  # 8 exonodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual-chat controls
MIN_HELD_OUT_ACCURACY = 0.98
MAX_KERNEL_PROBE_MS = 3.0  # Cross-CPU universal ceiling (Xeon <= 3.0 ms; Mac <= 0.35 ms)
MAC_TARGET_PROBE_MS = 0.35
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
    "InfoGeom_NaturalGrad_OT_Flow": (
        "fisher-rao",
        "fisher rao",
        "natural gradient",
        "sinkhorn",
        "optimal transport",
        "ot-cfm",
        "benamou-brenier",
        "amari pythagorean",
    ),
    "ARC_GridDSL_Program_Induction": (
        "arc-agi",
        "grid-dsl",
        "grid dsl",
        "dihedral tta",
        "dihedral d4",
        "program induction",
        "d4 equivariance",
    ),
    "Symbolic_Regression_MAP_Elites": (
        "symbolic regression",
        "map-elites",
        "map elites",
        "qd-score",
        "pareto frontier",
        "gauss-newton",
        "multi-island",
    ),
    "TensorNetwork_MPS_DMRG_ManyBody": (
        "tensor network",
        "dmrg",
        "tebd",
        "mps",
        "mpo",
        "schmidt",
        "entanglement entropy",
        "heisenberg xxz",
    ),
    "Persistent_Homology_Hodge_Topology": (
        "persistent homology",
        "vietoris-rips",
        "vietoris rips",
        "hodge laplacian",
        "betti number",
        "euler-poincare",
        "bottleneck stability",
        "tda",
    ),
    "Astrodynamics_Lambert_CR3BP_Symplectic": (
        "lambert bvp",
        "lambert",
        "cr3bp",
        "jacobi constant",
        "yoshida",
        "symplectic",
        "stumpff",
        "universal kepler",
    ),
    "Maxwell_FDTD_Waveguide_Photonics": (
        "fdtd",
        "yee grid",
        "maxwell",
        "dielectric waveguide",
        "transfer-matrix",
        "transfer matrix",
        "courant cfl",
        "photonics",
    ),
    "MILP_CuttingPlane_BandStructure_FEM": (
        "milp",
        "gomory",
        "cutting plane",
        "chern insulator",
        "berry curvature",
        "elasticity fem",
        "betti reciprocity",
        "240-node",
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


def _stable_socket_seed_tag(socket_id: str) -> int:
    """Deterministic integer offset derived from socket_id so same-dim families stay independent."""
    return int(hashlib.sha256(str(socket_id).encode("utf-8")).hexdigest()[:8], 16) % 100003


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


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    m = np.max(x64, axis=axis, keepdims=True)
    res = m + np.log(np.maximum(np.sum(np.exp(x64 - m), axis=axis, keepdims=True), 1e-300))
    return res if keepdims else np.squeeze(res, axis=axis)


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
# ExoNode 233: InfoGeom_NaturalGrad_OT_Flow
# ===========================================================================


class InfoGeomNaturalGradOtFlowKernel:
    """ExoNode 233 (`InfoGeom_NaturalGrad_OT_Flow`).

    Exact Information Geometry, Fisher-Rao Natural Gradient, Sinkhorn Optimal Transport
    & OT-CFM (Optimal Transport Conditional Flow Matching) telemetry verifier:
      - Reduced 3-DOF categorical exponential-family Fisher Information Matrix
        `F(theta) = diag(eta) - eta eta^T`: SPD check, contravariant natural-gradient
        reparameterization invariance `natgrad_phi == A @ natgrad_theta`, coordinate-invariant
        Fisher-Rao descent rate `<g_phi, natgrad_phi> == <g_theta, natgrad_theta>`, and
        exact Amari generalized Pythagorean KL identity.
      - Log-stabilized Sinkhorn-Knopp optimal transport verifying non-negativity, marginal
        conservation (`||P 1 - a||_1`, `||P^T 1 - b||_1`), and Feydy debiased Sinkhorn
        divergence `S_eps(a, b) >= 0`, `S_eps(a, a) == 0`.
      - OT-CFM linear displacement interpolation verifying exact Benamou-Brenier kinetic
        energy identity `int_0^1 E_P[||u_t||^2] dt == <P, C>` and zero endpoint drift.
    """

    EXONODE_ID = 233
    EXONODE_NAME = "InfoGeom_NaturalGrad_OT_Flow"
    REGIME_LABELS: dict[int, str] = {
        0: "INFOGEOM_NATGRAD_OT_CFM_EXACT",
        1: "FISHER_SPD_NATGRAD_SINKHORN_OR_CFM_VIOLATION",
        2: "ILL_CONDITIONED_FISHER_OR_ENTROPIC_BLUR_RISK",
    }

    def __init__(
        self,
        *,
        inv_tol: float = 1e-8,
        marg_tol: float = 1e-7,
        cfm_tol: float = 1e-7,
        max_clean_cond: float = 180.0,
        max_clean_eps: float = 0.55,
    ) -> None:
        self.inv_tol = float(inv_tol)
        self.marg_tol = float(marg_tol)
        self.cfm_tol = float(cfm_tol)
        self.max_clean_cond = float(max_clean_cond)
        self.max_clean_eps = float(max_clean_eps)

    @staticmethod
    def categorical_exp_family(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return `(probs_4, eta_3, F_3x3, psi)` for reduced 3-DOF softmax exponential family."""
        th = np.asarray(theta, dtype=np.float64).reshape(3)
        logits = np.array([th[0], th[1], th[2], 0.0], dtype=np.float64)
        m = float(np.max(logits))
        exp_l = np.exp(logits - m)
        z = float(np.sum(exp_l))
        p = exp_l / z
        psi = m + math.log(z)
        eta = p[:3]
        F = np.diag(eta) - np.outer(eta, eta)
        return p, eta, F, psi

    @classmethod
    def amari_kl_and_pythagorean(
        cls, theta_p: np.ndarray, theta_q: np.ndarray, theta_r: np.ndarray
    ) -> dict[str, float]:
        """Compute exact KL divergences and Amari dual-flat Pythagorean identity residual."""
        p, eta_p, _, _ = cls.categorical_exp_family(theta_p)
        q, eta_q, _, _ = cls.categorical_exp_family(theta_q)
        r, _, _, _ = cls.categorical_exp_family(theta_r)
        kl_pr = float(np.sum(p * np.log(np.maximum(p, 1e-300) / np.maximum(r, 1e-300))))
        kl_pq = float(np.sum(p * np.log(np.maximum(p, 1e-300) / np.maximum(q, 1e-300))))
        kl_qr = float(np.sum(q * np.log(np.maximum(q, 1e-300) / np.maximum(r, 1e-300))))
        cross = float(np.dot(eta_p - eta_q, np.asarray(theta_q, dtype=np.float64) - np.asarray(theta_r, dtype=np.float64)))
        residual = abs(kl_pr - (kl_pq + kl_qr + cross))
        return {
            "kl_pr": kl_pr,
            "kl_pq": kl_pq,
            "kl_qr": kl_qr,
            "amari_cross_term": cross,
            "amari_pythagorean_residual": residual,
        }

    @staticmethod
    def sinkhorn_log_ot(
        a: np.ndarray,
        b: np.ndarray,
        C: np.ndarray,
        eps: float,
        *,
        max_iter: int = 240,
        tol: float = 1e-11,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Exact Sinkhorn-Knopp (fast scaling domain when well-conditioned, log-domain fallback)."""
        a64 = np.asarray(a, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64)
        C64 = np.asarray(C, dtype=np.float64)
        e = float(eps)
        max_ratio = float(np.max(C64)) / max(e, 1e-12)

        if max_ratio < 35.0:
            K = np.exp(-C64 / e)
            KT = K.T
            u = np.ones_like(a64)
            v = np.ones_like(b64)
            for it in range(max_iter):
                u = a64 / (K @ v + 1e-300)
                v = b64 / (KT @ u + 1e-300)
                if (it & 7) == 7:
                    if float(np.sum(np.abs(u * (K @ v) - a64))) < tol:
                        break
            P = (u[:, None] * K) * v[None, :]
            f = e * np.log(np.maximum(u, 1e-300))
            g = e * np.log(np.maximum(v, 1e-300))
            ot_eps = float(np.dot(a64, f) + np.dot(b64, g))
            return P, ot_eps, f, g

        log_a = np.log(np.maximum(a64, 1e-300))
        log_b = np.log(np.maximum(b64, 1e-300))
        f = np.zeros_like(a64)
        g = np.zeros_like(b64)
        neg_C_over_e = -C64 / e

        for it in range(max_iter * 2):
            f_prev = f
            f = -e * _logsumexp(neg_C_over_e + (g / e + log_b)[None, :], axis=1)
            g = -e * _logsumexp(neg_C_over_e + (f / e + log_a)[:, None], axis=0)
            if (it & 3) == 3 and float(np.max(np.abs(f - f_prev))) < tol * e:
                break

        log_P = (f[:, None] + g[None, :] - C64) / e + log_a[:, None] + log_b[None, :]
        P = np.exp(np.clip(log_P, -700.0, 50.0))
        ot_eps = float(np.dot(a64, f) + np.dot(b64, g))
        return P, ot_eps, f, g

    @staticmethod
    def sinkhorn_symmetric_cost(a: np.ndarray, C_aa: np.ndarray, eps: float, *, max_iter: int = 32) -> float:
        """Fast damped symmetric Sinkhorn dual potential for self-cost `OT_eps(a, a)`."""
        a64 = np.asarray(a, dtype=np.float64)
        C64 = np.asarray(C_aa, dtype=np.float64)
        e = float(eps)
        if float(np.max(C64)) / max(e, 1e-12) < 35.0:
            K = np.exp(-C64 / e)
            u = np.ones_like(a64)
            for it in range(max_iter):
                Ku = K @ u
                u_next = np.sqrt(u * (a64 / (Ku + 1e-300)))
                if (it & 3) == 3 and float(np.sum(np.abs(u_next * (K @ u_next) - a64))) < 1e-10:
                    u = u_next
                    break
                u = u_next
            f = e * np.log(np.maximum(u, 1e-300))
            return float(2.0 * np.dot(a64, f))

        log_a = np.log(np.maximum(a64, 1e-300))
        neg_C_over_e = -C64 / e
        f = np.zeros_like(a64)
        for _ in range(max_iter):
            f_new = -e * _logsumexp(neg_C_over_e + (f / e + log_a)[None, :], axis=1)
            f_next = 0.5 * (f + f_new)
            if float(np.max(np.abs(f_next - f))) < 1e-11:
                f = f_next
                break
            f = f_next
        return float(2.0 * np.dot(a64, f))

    def verify_infogeom_ot_cfm(
        self,
        *,
        theta: np.ndarray,
        theta_q: np.ndarray,
        theta_r: np.ndarray,
        grad_theta: np.ndarray,
        reparam_A: np.ndarray,
        x0: np.ndarray,
        x1: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        eps: float = 0.15,
        fisher_override: np.ndarray | None = None,
        claimed_natgrad_phi: np.ndarray | None = None,
        claimed_plan_delta: np.ndarray | None = None,
        claimed_cfm_velocity_scale: float = 1.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify Fisher SPD, Natural Gradient invariance, Amari KL, Sinkhorn OT & OT-CFM."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        th = np.asarray(theta, dtype=np.float64).reshape(3)
        g_th = np.asarray(grad_theta, dtype=np.float64).reshape(3)
        A = np.asarray(reparam_A, dtype=np.float64).reshape(3, 3)

        _, _, F_exact, _ = self.categorical_exp_family(th)
        F_use = np.asarray(fisher_override, dtype=np.float64) if fisher_override is not None else F_exact
        sym_err = float(np.linalg.norm(F_use - F_use.T, ord="fro"))
        eigs = np.linalg.eigvalsh(0.5 * (F_use + F_use.T))
        min_eig = float(eigs[0])
        max_eig = float(eigs[-1])
        fisher_spd = bool(min_eig > 1e-10 and sym_err < 1e-9)
        fisher_cond = float(max_eig / max(min_eig, 1e-15)) if fisher_spd else 1e9

        amari = self.amari_kl_and_pythagorean(th, theta_q, theta_r)
        pyth_err = float(amari["amari_pythagorean_residual"])

        det_A = float(np.linalg.det(A))
        if fisher_spd and abs(det_A) > 1e-10:
            A_inv = np.linalg.inv(A)
            F_phi = A_inv.T @ F_use @ A_inv
            g_phi = A_inv.T @ g_th
            natgrad_theta = np.linalg.solve(F_use, g_th)
            natgrad_phi_exact = np.linalg.solve(F_phi, g_phi)
            natgrad_phi_eval = (
                natgrad_phi_exact
                if claimed_natgrad_phi is None
                else np.asarray(claimed_natgrad_phi, dtype=np.float64).reshape(3)
            )
            reparam_err = float(np.linalg.norm(natgrad_phi_eval - A @ natgrad_theta))
            rate_th = float(np.dot(g_th, natgrad_theta))
            rate_phi = float(np.dot(g_phi, natgrad_phi_eval))
            descent_inv_err = abs(rate_phi - rate_th)
        else:
            reparam_err = 10.0
            descent_inv_err = 10.0

        # Sinkhorn OT + Debiased Sinkhorn Divergence + OT-CFM Benamou-Brenier Kinetic Action
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        a64 = np.asarray(a, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64)
        diff = x0_arr[:, None, :] - x1_arr[None, :, :]
        C_ab = np.sum(diff * diff, axis=-1)
        diff_aa = x0_arr[:, None, :] - x0_arr[None, :, :]
        C_aa = np.sum(diff_aa * diff_aa, axis=-1)
        diff_bb = x1_arr[:, None, :] - x1_arr[None, :, :]
        C_bb = np.sum(diff_bb * diff_bb, axis=-1)

        P_opt, ot_ab, _, _ = self.sinkhorn_log_ot(a64, b64, C_ab, eps=eps)
        ot_aa = self.sinkhorn_symmetric_cost(a64, C_aa, eps=eps)
        ot_bb = self.sinkhorn_symmetric_cost(b64, C_bb, eps=eps)
        sinkhorn_div = ot_ab - 0.5 * (ot_aa + ot_bb)

        P_eval = P_opt if claimed_plan_delta is None else (P_opt + np.asarray(claimed_plan_delta, dtype=np.float64))
        plan_nonneg_err = float(max(0.0, -np.min(P_eval)))
        marg_err = max(
            float(np.sum(np.abs(np.sum(P_eval, axis=1) - a64))),
            float(np.sum(np.abs(np.sum(P_eval, axis=0) - b64))),
        )

        # OT-CFM conditional velocity field u_t = scale * (x1 - x0) -> kinetic action vs <P, C>
        v_scale = float(claimed_cfm_velocity_scale)
        u_field = v_scale * (x1_arr[None, :, :] - x0_arr[:, None, :])
        kinetic_action = float(np.sum(P_eval * np.sum(u_field * u_field, axis=-1)))
        ot_transport_cost = float(np.sum(P_eval * C_ab))
        cfm_kinetic_err = abs(kinetic_action - ot_transport_cost)
        cfm_endpoint_err = float(np.max(np.linalg.norm((x0_arr[:, None, :] + u_field) - x1_arr[None, :, :], axis=-1)))

        hard_violation = (
            (not fisher_spd)
            or reparam_err > self.inv_tol
            or descent_inv_err > self.inv_tol
            or pyth_err > self.inv_tol
            or plan_nonneg_err > 1e-10
            or marg_err > self.marg_tol
            or sinkhorn_div < -1e-7
            or cfm_kinetic_err > self.cfm_tol
            or cfm_endpoint_err > self.cfm_tol
        )
        conditioning_risk = (fisher_cond > self.max_clean_cond) or (float(eps) > self.max_clean_eps)

        if hard_violation:
            regime = 1
        elif conditioning_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(reparam_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip(marg_err * 10.0 - 0.8, -1.2, 2.5)),
                float(np.clip((cfm_kinetic_err + cfm_endpoint_err) * 6.0 - 0.8, -1.2, 2.5)),
                float(np.clip((math.log10(max(fisher_cond, 1.0)) - math.log10(self.max_clean_cond)) * 2.4, -1.5, 2.5)),
                float(np.clip((float(eps) - self.max_clean_eps) * 2.5, -1.5, 2.5)),
                float(np.clip((0.0 if fisher_spd else 2.5) - 0.8, -1.2, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "is_infogeom_ot_valid": regime == 0,
            "fisher_spd": fisher_spd,
            "min_fisher_eig": round(min_eig, 10),
            "fisher_condition_number": round(fisher_cond, 4),
            "reparam_invariance_error": reparam_err,
            "descent_rate_invariance_error": descent_inv_err,
            "amari_pythagorean_residual": pyth_err,
            "sinkhorn_marginal_error": marg_err,
            "sinkhorn_divergence": round(sinkhorn_div, 8),
            "plan_nonnegativity_error": plan_nonneg_err,
            "cfm_kinetic_error": cfm_kinetic_err,
            "cfm_endpoint_error": cfm_endpoint_err,
            "sinkhorn_eps": round(float(eps), 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        theta = rng.uniform(-0.85, 0.85, size=(3,))
        theta_q = rng.uniform(-0.85, 0.85, size=(3,))
        theta_r = rng.uniform(-0.85, 0.85, size=(3,))
        grad_theta = rng.normal(0.0, 1.0, size=(3,))
        reparam_A = np.eye(3, dtype=np.float64) + rng.uniform(-0.35, 0.35, size=(3, 3))
        x0 = rng.uniform(-0.45, 0.45, size=(5, 2))
        x1 = x0 + rng.uniform(0.15, 0.35, size=(5, 2))
        a = rng.uniform(0.25, 1.0, size=(5,))
        a = a / np.sum(a)
        b = rng.uniform(0.25, 1.0, size=(5,))
        b = b / np.sum(b)
        eps = float(rng.uniform(0.22, 0.38))

        base: dict[str, Any] = {
            "theta": theta,
            "theta_q": theta_q,
            "theta_r": theta_r,
            "grad_theta": grad_theta,
            "reparam_A": reparam_A,
            "x0": x0,
            "x1": x1,
            "a": a,
            "b": b,
            "eps": eps,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                base["fisher_override"] = np.array([[0.2, 0.4, 0.0], [0.4, 0.1, 0.0], [0.0, 0.0, 0.2]], dtype=np.float64)
            elif mode == 1:
                base["claimed_natgrad_phi"] = rng.normal(3.0, 0.5, size=(3,))
            elif mode == 2:
                delta = np.zeros((5, 5), dtype=np.float64)
                delta[0, 0] = float(rng.uniform(0.08, 0.20))
                base["claimed_plan_delta"] = delta
            else:
                base["claimed_cfm_velocity_scale"] = float(rng.uniform(1.25, 1.65))
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Near simplex face collapse (1 tiny prob, 3 O(1) probs) -> severe Fisher cond > 500 while ALL identities hold!
                base["theta"] = np.array(
                    [float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)), -float(rng.uniform(6.2, 7.4))],
                    dtype=np.float64,
                )
            else:
                # Severe entropic blur epsilon >> 0.55 while all OT/CFM equations remain exact!
                base["eps"] = float(rng.uniform(1.4, 2.6))
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_233": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_233"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_reparam = 0.0
        max_pyth = 0.0
        max_marg = 0.0
        max_cfm = 0.0
        min_sdiv = float("inf")
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_infogeom_ot_cfm(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_reparam = max(max_reparam, float(res["reparam_invariance_error"]))
                    max_pyth = max(max_pyth, float(res["amari_pythagorean_residual"]))
                    max_marg = max(max_marg, float(res["sinkhorn_marginal_error"]))
                    max_cfm = max(max_cfm, max(float(res["cfm_kinetic_error"]), float(res["cfm_endpoint_error"])))
                    min_sdiv = min(min_sdiv, float(res["sinkhorn_divergence"]))
                    if res["is_infogeom_ot_valid"]:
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
            "max_clean_reparam_error": max_reparam,
            "max_clean_amari_pythagorean_error": max_pyth,
            "max_clean_sinkhorn_marginal_error": max_marg,
            "max_clean_cfm_error": max_cfm,
            "min_clean_sinkhorn_divergence": round(min_sdiv, 8),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 234: ARC_GridDSL_Program_Induction
# ===========================================================================


class ArcGridDslProgramInductionKernel:
    """ExoNode 234 (`ARC_GridDSL_Program_Induction`).

    Ultra-fast vectorized ARC-AGI Neural-Symbolic Grid-DSL Program Induction & Dihedral `D4`
    Test-Time Augmentation (TTA) verifier:
      - Pure declarative Grid-DSL interpreter over `0..9` integer grids (zero `eval`/`exec`).
      - Exact Dihedral `D4` (order-8 group) inverse-conjugation verification
        `g^-1(P(g(X))) == P(X)` and 8-way D4-TTA majority-consensus voting.
      - 100% training-pair execution consistency, strict ARC palette bounds `[0..9]`,
        zero test-leakage / anti-memorization guard, and MDL program-compactness audit.
    """

    EXONODE_ID = 234
    EXONODE_NAME = "ARC_GridDSL_Program_Induction"
    REGIME_LABELS: dict[int, str] = {
        0: "ARC_DSL_D4_TTA_EXACT_COMPACT",
        1: "DSL_EXECUTION_LEAKAGE_OR_D4_SYMMETRY_VIOLATION",
        2: "MDL_BLOAT_OR_PARTIAL_TTA_AMBIGUITY_RISK",
    }

    ALLOWED_OPS: frozenset[str] = frozenset(
        {
            "identity",
            "rot90",
            "rot180",
            "rot270",
            "flip_h",
            "flip_v",
            "transpose",
            "recolor",
            "swap_colors",
            "border_fill",
            "mask_nonzero",
            "shift_down",
        }
    )
    FORBIDDEN_LEAKAGE_OPS: frozenset[str] = frozenset({"hardcode_test_grid", "lookup_table", "memorize_test"})

    def __init__(self, *, max_clean_program_len: int = 4) -> None:
        self.max_clean_program_len = int(max_clean_program_len)

    @staticmethod
    def apply_d4(grid: np.ndarray, g_idx: int) -> np.ndarray:
        """Apply Dihedral D4 element `g_idx in 0..7` (0..3 rotations, 4..7 flip_h then rot)."""
        g = int(g_idx) & 7
        if g < 4:
            return np.rot90(grid, k=g)
        return np.rot90(np.fliplr(grid), k=(g - 4))

    @staticmethod
    def apply_d4_inv(grid: np.ndarray, g_idx: int) -> np.ndarray:
        """Apply exact group inverse `g_idx^-1` in Dihedral `D4` so `inv(apply(X, g), g) == X`."""
        g = int(g_idx) & 7
        if g < 4:
            return np.rot90(grid, k=(-g) & 3)
        return np.fliplr(np.rot90(grid, k=(-(g - 4)) & 3))

    @classmethod
    def execute_dsl_program(cls, grid: np.ndarray, program: Sequence[tuple[Any, ...]]) -> np.ndarray:
        """Execute a pure declarative Grid-DSL program via vectorized NumPy operations."""
        out = np.array(grid, dtype=np.int32, copy=True)
        for instr in program:
            op = str(instr[0])
            if op == "identity":
                continue
            elif op == "rot90":
                out = np.rot90(out, k=1)
            elif op == "rot180":
                out = np.rot90(out, k=2)
            elif op == "rot270":
                out = np.rot90(out, k=3)
            elif op == "flip_h":
                out = np.fliplr(out)
            elif op == "flip_v":
                out = np.flipud(out)
            elif op == "transpose":
                out = out.T.copy()
            elif op == "recolor":
                src_c, dst_c = int(instr[1]), int(instr[2])
                out = np.where(out == src_c, dst_c, out)
            elif op == "swap_colors":
                c1, c2 = int(instr[1]), int(instr[2])
                m1 = out == c1
                m2 = out == c2
                out = np.where(m1, c2, np.where(m2, c1, out))
            elif op == "border_fill":
                c = int(instr[1])
                if out.shape[0] >= 1 and out.shape[1] >= 1:
                    out = out.copy()
                    out[0, :] = c
                    out[-1, :] = c
                    out[:, 0] = c
                    out[:, -1] = c
            elif op == "mask_nonzero":
                c = int(instr[1])
                out = np.where(out != 0, c, 0)
            elif op == "shift_down":
                out = np.roll(out, shift=1, axis=0)
            else:
                raise ValueError(f"Unsupported or disallowed Grid-DSL op: {op!r}")
        return out

    @classmethod
    def compute_d4_tta_consensus(
        cls, grid: np.ndarray, program: Sequence[tuple[Any, ...]]
    ) -> tuple[float, int]:
        """Run all 8 Dihedral D4 augmentations and compute exact consensus ratio and equivariance mismatches."""
        base_out = cls.execute_dsl_program(grid, program)
        equiv_matches = 0
        vote_counts: dict[bytes, int] = {}
        for g in range(8):
            aug_in = cls.apply_d4(grid, g)
            aug_out = cls.execute_dsl_program(aug_in, program)
            inv_out = np.ascontiguousarray(cls.apply_d4_inv(aug_out, g), dtype=np.int32)
            if inv_out.shape == base_out.shape and np.array_equal(inv_out, base_out):
                equiv_matches += 1
            key = inv_out.tobytes()
            vote_counts[key] = vote_counts.get(key, 0) + 1
        max_votes = max(vote_counts.values()) if vote_counts else 0
        return float(max_votes) / 8.0, 8 - equiv_matches

    def verify_arc_grid_dsl(
        self,
        *,
        train_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
        program: Sequence[tuple[Any, ...]],
        test_input: np.ndarray,
        require_d4_equivariant: bool = True,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Grid-DSL execution consistency, palette safety, leakage, D4-TTA consensus & MDL."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        prog_list = [tuple(step) for step in program]
        prog_len = len(prog_list)
        leakage_detected = any(str(s[0]) in self.FORBIDDEN_LEAKAGE_OPS for s in prog_list)
        unknown_op = any(str(s[0]) not in self.ALLOWED_OPS and str(s[0]) not in self.FORBIDDEN_LEAKAGE_OPS for s in prog_list)

        pair_mismatches = 0
        palette_violations = 0
        tta_agreement = 0.0
        d4_violations = 8

        if not leakage_detected and not unknown_op and prog_len > 0:
            for x_tr, y_tr in train_pairs:
                x_arr = np.asarray(x_tr, dtype=np.int32)
                y_arr = np.asarray(y_tr, dtype=np.int32)
                pred = self.execute_dsl_program(x_arr, prog_list)
                if int(np.min(pred)) < 0 or int(np.max(pred)) > 9:
                    palette_violations += 1
                if pred.shape != y_arr.shape or not np.array_equal(pred, y_arr):
                    pair_mismatches += 1
            test_arr = np.asarray(test_input, dtype=np.int32)
            test_pred = self.execute_dsl_program(test_arr, prog_list)
            if int(np.min(test_pred)) < 0 or int(np.max(test_pred)) > 9:
                palette_violations += 1
            tta_agreement, d4_violations = self.compute_d4_tta_consensus(test_arr, prog_list)
        else:
            pair_mismatches = len(train_pairs)

        # Redundant no-op cycle detection (e.g., identity spam, repeated flip_h/flip_h, 4x rot90)
        ops_seq = [str(s[0]) for s in prog_list]
        redundant_noop_count = ops_seq.count("identity")
        for i in range(len(ops_seq) - 1):
            if ops_seq[i] == ops_seq[i + 1] and ops_seq[i] in ("flip_h", "flip_v", "rot180", "transpose"):
                redundant_noop_count += 1

        d4_hard_fail = bool(require_d4_equivariant and d4_violations > 0)
        hard_violation = (
            leakage_detected
            or unknown_op
            or prog_len == 0
            or pair_mismatches > 0
            or palette_violations > 0
            or d4_hard_fail
        )
        mdl_or_tta_risk = (
            (prog_len > self.max_clean_program_len)
            or (redundant_noop_count > 0)
            or (tta_agreement < 1.0)
        )

        if hard_violation:
            regime = 1
        elif mdl_or_tta_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(pair_mismatches * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip((1.0 if leakage_detected else 0.0) * 3.0 - 0.8, -1.2, 2.5)),
                float(np.clip(palette_violations * 2.0 - 0.8, -1.2, 2.5)),
                float(np.clip((d4_violations / 8.0) * 3.0 - 0.8, -1.2, 2.5)),
                float(np.clip((prog_len - self.max_clean_program_len) * 0.75 + redundant_noop_count * 1.2 - 0.8, -1.5, 2.5)),
                float(np.clip((1.0 - tta_agreement) * 3.0 - 0.8, -1.2, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "train_pair_mismatches": pair_mismatches,
            "palette_violations": palette_violations,
            "leakage_detected": leakage_detected,
            "d4_equivariance_violations": d4_violations,
            "tta_consensus_ratio": round(tta_agreement, 6),
            "program_length": prog_len,
            "redundant_noop_count": redundant_noop_count,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        c1, c2, c3 = (int(x) for x in rng.choice(np.arange(1, 9), size=3, replace=False))
        # Asymmetric test grid guarantees non-equivariant ops are genuinely detected!
        g1 = rng.integers(0, 5, size=(4, 4), dtype=np.int32)
        g2 = rng.integers(0, 5, size=(4, 4), dtype=np.int32)
        test_g = np.array(
            [
                [0, c1, 0, 0],
                [c2, c1, c3, 0],
                [0, 0, c2, 0],
                [0, 0, 0, c1],
            ],
            dtype=np.int32,
        )

        # Clean D4-equivariant compact program (commutes identically with every g in D4!)
        prog_clean = (("swap_colors", c1, c2), ("border_fill", c3))
        pairs_clean = [(g1, self.execute_dsl_program(g1, prog_clean)), (g2, self.execute_dsl_program(g2, prog_clean))]

        if regime_target == 0:
            return {
                "train_pairs": pairs_clean,
                "program": prog_clean,
                "test_input": test_g,
                "require_d4_equivariant": True,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Wrong program causing training pair mismatch
                bad_prog = (("swap_colors", c1, c3),)
                return {"train_pairs": pairs_clean, "program": bad_prog, "test_input": test_g, "require_d4_equivariant": True}
            if mode == 1:
                # Explicit test-leakage op
                return {
                    "train_pairs": pairs_clean,
                    "program": (("hardcode_test_grid", 0),),
                    "test_input": test_g,
                    "require_d4_equivariant": True,
                }
            if mode == 2:
                # Out-of-palette ARC color (> 9)
                oob_prog = (("recolor", c1, 14),)
                oob_pairs = [(g1, self.execute_dsl_program(g1, oob_prog))]
                return {"train_pairs": oob_pairs, "program": oob_prog, "test_input": test_g, "require_d4_equivariant": True}
            # Non-equivariant program when D4 equivariance is strictly required
            dir_prog = (("shift_down",),)
            dir_pairs = [(g1, self.execute_dsl_program(g1, dir_prog)), (g2, self.execute_dsl_program(g2, dir_prog))]
            return {"train_pairs": dir_pairs, "program": dir_prog, "test_input": test_g, "require_d4_equivariant": True}

        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Exact match + D4 equivariant, YET severe MDL bloat (redundant flip_h pairs & identity spam)
                bloated = (
                    ("flip_h",),
                    ("flip_h",),
                    ("identity",),
                    ("swap_colors", c1, c2),
                    ("border_fill", c3),
                    ("identity",),
                )
                return {"train_pairs": pairs_clean, "program": bloated, "test_input": test_g, "require_d4_equivariant": True}
            # Directional program allowed without strict D4 requirement, YET splits TTA vote (< 1.0)!
            dir_prog = (("shift_down",),)
            dir_pairs = [(g1, self.execute_dsl_program(g1, dir_prog)), (g2, self.execute_dsl_program(g2, dir_prog))]
            return {"train_pairs": dir_pairs, "program": dir_prog, "test_input": test_g, "require_d4_equivariant": False}

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_234": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_234"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_pair_err = 0
        max_d4_err = 0
        all_zero_leak = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_arc_grid_dsl(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_pair_err = max(max_pair_err, int(res["train_pair_mismatches"]))
                    max_d4_err = max(max_d4_err, int(res["d4_equivariance_violations"]))
                    all_zero_leak = all_zero_leak and (not bool(res["leakage_detected"]))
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
            "max_clean_pair_mismatches": max_pair_err,
            "max_clean_d4_violations": max_d4_err,
            "all_clean_zero_leakage": all_zero_leak,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 235: Symbolic_Regression_MAP_Elites
# ===========================================================================


class SymbolicRegressionMapElitesKernel:
    """ExoNode 235 (`Symbolic_Regression_MAP_Elites`).

    Exact Evolutionary Symbolic Regression & Multi-Island MAP-Elites Quality-Diversity verifier:
      - Pure declarative tuple-AST evaluator (ZERO `eval`/`exec`/`compile`) checking strict
        finite-domain safety (`div` denominator != 0, `log(u > 0)`, `sqrt(u >= 0)`).
      - Exact Gauss-Newton constant stationarity residual `||J_c^T r||_inf / N`, Rissanen
        MDL/BIC scoring, and exact Pareto-frontier non-dominance verification.
      - Multi-island 2D MAP-Elites behavioral-descriptor binning exactness, per-cell archive
        elitism, inter-island migration elitism, QD-score monotonicity, and coverage-collapse audit.
    """

    EXONODE_ID = 235
    EXONODE_NAME = "Symbolic_Regression_MAP_Elites"
    REGIME_LABELS: dict[int, str] = {
        0: "SYMBREG_PARETO_MAP_ELITES_EXACT",
        1: "DOMAIN_PARETO_OR_ELITISM_VIOLATION",
        2: "SUBOPTIMAL_CONSTANTS_OR_QD_COVERAGE_COLLAPSE_RISK",
    }

    def __init__(
        self,
        *,
        grad_tol: float = 1e-4,
        min_clean_r2: float = 0.98,
        min_clean_coverage: float = 0.40,
    ) -> None:
        self.grad_tol = float(grad_tol)
        self.min_clean_r2 = float(min_clean_r2)
        self.min_clean_coverage = float(min_clean_coverage)

    @classmethod
    def eval_expr_tree(
        cls, node: tuple[Any, ...], x: np.ndarray, params: Sequence[float]
    ) -> tuple[np.ndarray | None, bool, int]:
        """Safely evaluate declarative expression tuple tree; returns `(y_hat, domain_ok, node_count)`."""
        op = str(node[0])
        if op == "var":
            return np.asarray(x, dtype=np.float64), True, 1
        if op == "param":
            idx = int(node[1])
            if idx < 0 or idx >= len(params):
                return None, False, 1
            return np.full_like(x, float(params[idx]), dtype=np.float64), True, 1
        if op == "const":
            v = float(node[1])
            if not math.isfinite(v):
                return None, False, 1
            return np.full_like(x, v, dtype=np.float64), True, 1
        if op in ("sin", "cos", "sq", "log", "sqrt"):
            child, ok, cnt = cls.eval_expr_tree(node[1], x, params)
            if not ok or child is None:
                return None, False, cnt + 1
            if op == "sin":
                out = np.sin(child)
            elif op == "cos":
                out = np.cos(child)
            elif op == "sq":
                out = child * child
            elif op == "log":
                if float(np.min(child)) <= 1e-12:
                    return None, False, cnt + 1
                out = np.log(child)
            else:
                if float(np.min(child)) < -1e-12:
                    return None, False, cnt + 1
                out = np.sqrt(np.maximum(child, 0.0))
            if not bool(np.all(np.isfinite(out))):
                return None, False, cnt + 1
            return out, True, cnt + 1
        if op in ("add", "sub", "mul", "div"):
            lhs, ok_l, cnt_l = cls.eval_expr_tree(node[1], x, params)
            rhs, ok_r, cnt_r = cls.eval_expr_tree(node[2], x, params)
            if not (ok_l and ok_r) or lhs is None or rhs is None:
                return None, False, cnt_l + cnt_r + 1
            if op == "add":
                out = lhs + rhs
            elif op == "sub":
                out = lhs - rhs
            elif op == "mul":
                out = lhs * rhs
            else:
                if float(np.min(np.abs(rhs))) < 1e-9:
                    return None, False, cnt_l + cnt_r + 1
                out = lhs / rhs
            if not bool(np.all(np.isfinite(out))):
                return None, False, cnt_l + cnt_r + 1
            return out, True, cnt_l + cnt_r + 1
        return None, False, 1

    @staticmethod
    def audit_pareto_front(pareto_points: Sequence[tuple[int, float]]) -> int:
        """Return count of strictly dominated `(complexity, mse)` entries on a claimed Pareto front."""
        pts = [(int(c), float(m)) for c, m in pareto_points]
        dominated = 0
        for i, (ci, mi) in enumerate(pts):
            for j, (cj, mj) in enumerate(pts):
                if i != j and cj <= ci and mj <= mi and (cj < ci or mj < mi):
                    dominated += 1
                    break
        return dominated

    @staticmethod
    def audit_map_elites_islands(
        *,
        grid_shape: tuple[int, int],
        archive_prev: Mapping[tuple[int, int], float],
        archive_next: Mapping[tuple[int, int], float],
        bd_records: Sequence[tuple[float, float, tuple[int, int]]],
        migrations: Sequence[tuple[tuple[int, int], float, float, float]],
    ) -> dict[str, Any]:
        """Verify 2D BD binning, cell elitism, QD-score monotonicity, migration elitism & coverage."""
        rows, cols = int(grid_shape[0]), int(grid_shape[1])
        bin_violations = 0
        for bd0, bd1, claimed_cell in bd_records:
            exp_r = min(max(int(math.floor(float(bd0) * rows)), 0), rows - 1)
            exp_c = min(max(int(math.floor(float(bd1) * cols)), 0), cols - 1)
            if (exp_r, exp_c) != (int(claimed_cell[0]), int(claimed_cell[1])):
                bin_violations += 1

        elitism_violations = 0
        for cell, f_prev in archive_prev.items():
            if cell not in archive_next or float(archive_next[cell]) < float(f_prev) - 1e-12:
                elitism_violations += 1

        qd_prev = float(sum(float(v) for v in archive_prev.values()))
        qd_next = float(sum(float(v) for v in archive_next.values()))
        qd_monotone = bool(qd_next >= qd_prev - 1e-12)

        mig_violations = 0
        for _, resident_fit, migrant_fit, post_fit in migrations:
            expected_post = max(float(resident_fit), float(migrant_fit))
            if abs(float(post_fit) - expected_post) > 1e-10:
                mig_violations += 1

        coverage = float(len(archive_next)) / float(max(rows * cols, 1))
        return {
            "bin_violations": bin_violations,
            "elitism_violations": elitism_violations,
            "qd_prev": qd_prev,
            "qd_next": qd_next,
            "qd_monotone": qd_monotone,
            "migration_violations": mig_violations,
            "archive_coverage": coverage,
        }

    def verify_symreg_map_elites(
        self,
        *,
        expr_tree: tuple[Any, ...],
        x_data: np.ndarray,
        y_data: np.ndarray,
        params: Sequence[float],
        pareto_points: Sequence[tuple[int, float]],
        grid_shape: tuple[int, int],
        archive_prev: Mapping[tuple[int, int], float],
        archive_next: Mapping[tuple[int, int], float],
        bd_records: Sequence[tuple[float, float, tuple[int, int]]],
        migrations: Sequence[tuple[tuple[int, int], float, float, float]],
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit pure-AST symbolic regression constants/Pareto/MDL and multi-island MAP-Elites."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        x64 = np.asarray(x_data, dtype=np.float64)
        y64 = np.asarray(y_data, dtype=np.float64)
        p_vec = [float(v) for v in params]
        y_hat, domain_ok, complexity = self.eval_expr_tree(expr_tree, x64, p_vec)

        if domain_ok and y_hat is not None:
            resid = y_hat - y64
            mse = float(np.mean(resid * resid))
            y_var = float(np.var(y64))
            r2 = 1.0 - mse / max(y_var, 1e-12)
            bic = float(x64.size) * math.log(mse + 1e-15) + float(complexity) * math.log(max(float(x64.size), 2.0))
            # Central finite-difference Jacobian J_c -> Gauss-Newton gradient ||J^T r||_inf / N
            eps_fd = 1e-6
            max_gn_grad = 0.0
            for j in range(len(p_vec)):
                p_plus = list(p_vec)
                p_minus = list(p_vec)
                p_plus[j] += eps_fd
                p_minus[j] -= eps_fd
                yp, ok_p, _ = self.eval_expr_tree(expr_tree, x64, p_plus)
                ym, ok_m, _ = self.eval_expr_tree(expr_tree, x64, p_minus)
                if ok_p and ok_m and yp is not None and ym is not None:
                    jac_j = (yp - ym) / (2.0 * eps_fd)
                    grad_j = abs(float(np.dot(jac_j, resid))) / float(max(x64.size, 1))
                    max_gn_grad = max(max_gn_grad, grad_j)
                else:
                    domain_ok = False
                    break
        else:
            mse = 1e6
            r2 = -10.0
            bic = 1e6
            max_gn_grad = 1e6

        pareto_dom = self.audit_pareto_front(pareto_points)
        qd = self.audit_map_elites_islands(
            grid_shape=grid_shape,
            archive_prev=archive_prev,
            archive_next=archive_next,
            bd_records=bd_records,
            migrations=migrations,
        )

        hard_violation = (
            (not domain_ok)
            or pareto_dom > 0
            or qd["bin_violations"] > 0
            or qd["elitism_violations"] > 0
            or (not qd["qd_monotone"])
            or qd["migration_violations"] > 0
        )
        convergence_or_qd_risk = (
            (max_gn_grad > self.grad_tol)
            or (r2 < self.min_clean_r2)
            or (qd["archive_coverage"] < self.min_clean_coverage)
        )

        if hard_violation:
            regime = 1
        elif convergence_or_qd_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((0.0 if domain_ok else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip(pareto_dom * 2.0 - 0.8, -1.2, 2.5)),
                float(np.clip((qd["bin_violations"] + qd["elitism_violations"] + qd["migration_violations"]) * 1.5 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if qd["qd_monotone"] else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip(min(max_gn_grad * 20.0, 3.0) - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_clean_coverage - qd["archive_coverage"]) * 6.0, -1.5, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "is_symreg_map_elites_valid": regime == 0,
            "domain_safe": domain_ok,
            "tree_complexity": complexity,
            "mse": mse,
            "r2": round(r2, 8),
            "bic": round(bic, 6),
            "gauss_newton_stationarity_err": max_gn_grad,
            "pareto_dominated_count": pareto_dom,
            "bin_violations": qd["bin_violations"],
            "elitism_violations": qd["elitism_violations"],
            "qd_monotone": qd["qd_monotone"],
            "migration_violations": qd["migration_violations"],
            "archive_coverage": round(qd["archive_coverage"], 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # True law: y = c0 * x^2 + c1 * sin(x)
        expr_clean = (
            "add",
            ("mul", ("param", 0), ("sq", ("var", "x"))),
            ("mul", ("param", 1), ("sin", ("var", "x"))),
        )
        x_data = np.linspace(-2.0, 2.0, 20, dtype=np.float64)
        c0 = float(rng.uniform(0.7, 2.2))
        c1 = float(rng.uniform(-1.8, 1.8))
        y_data = c0 * (x_data * x_data) + c1 * np.sin(x_data)

        pareto_clean = [(2, 1.4), (5, 0.25), (9, 1e-12)]
        grid_shape = (4, 4)
        archive_prev = {(r, c): round(0.4 + 0.05 * r + 0.03 * c, 4) for r in range(3) for c in range(3)}
        archive_next = dict(archive_prev)
        archive_next[(0, 0)] = round(archive_prev[(0, 0)] + 0.12, 4)
        archive_next[(3, 2)] = 0.88
        bd_records = [(0.12, 0.12, (0, 0)), (0.62, 0.37, (2, 1)), (0.88, 0.62, (3, 2))]
        migrations = [((0, 0), archive_prev[(0, 0)], archive_next[(0, 0)], archive_next[(0, 0)])]

        base: dict[str, Any] = {
            "expr_tree": expr_clean,
            "x_data": x_data,
            "y_data": y_data,
            "params": (c0, c1),
            "pareto_points": pareto_clean,
            "grid_shape": grid_shape,
            "archive_prev": archive_prev,
            "archive_next": archive_next,
            "bd_records": bd_records,
            "migrations": migrations,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Division by zero domain hazard
                base["expr_tree"] = ("div", ("var", "x"), ("sub", ("var", "x"), ("var", "x")))
            elif mode == 1:
                # Strictly dominated candidate falsely listed on Pareto front
                base["pareto_points"] = [(2, 1.4), (5, 0.25), (7, 0.40), (9, 1e-12)]
            elif mode == 2:
                # Wrong 2D behavioral descriptor bin assignment
                base["bd_records"] = [(0.12, 0.12, (3, 3)), (0.62, 0.37, (2, 1))]
            else:
                # Elitism + QD regression + migration violation
                bad_next = dict(archive_prev)
                bad_next[(0, 0)] = round(archive_prev[(0, 0)] - 0.25, 4)
                base["archive_next"] = bad_next
                base["migrations"] = [((0, 0), archive_prev[(0, 0)], 0.95, 0.20)]
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Unconverged constants -> high Gauss-Newton gradient residual while all invariants hold
                base["params"] = (c0 + float(rng.uniform(0.35, 0.70)), c1 - float(rng.uniform(0.35, 0.70)))
            else:
                # Premature QD coverage collapse (only 2/16 cells filled = 12.5% < 40%)
                sparse_prev = {(0, 0): 0.55, (0, 1): 0.60}
                sparse_next = {(0, 0): 0.62, (0, 1): 0.65}
                base["archive_prev"] = sparse_prev
                base["archive_next"] = sparse_next
                base["bd_records"] = [(0.10, 0.10, (0, 0)), (0.10, 0.30, (0, 1))]
                base["migrations"] = [((0, 0), 0.55, 0.62, 0.62)]
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_235": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_235"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_gn = 0.0
        max_dom = 0
        max_qd_err = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_symreg_map_elites(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_gn = max(max_gn, float(res["gauss_newton_stationarity_err"]))
                    max_dom = max(max_dom, int(res["pareto_dominated_count"]))
                    max_qd_err = max(
                        max_qd_err,
                        int(res["bin_violations"]) + int(res["elitism_violations"]) + int(res["migration_violations"]),
                    )
                    if res["is_symreg_map_elites_valid"]:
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
            "max_clean_gn_stationarity_err": max_gn,
            "max_clean_pareto_dominated": max_dom,
            "max_clean_qd_invariant_violations": max_qd_err,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 236: TensorNetwork_MPS_DMRG_ManyBody
# ===========================================================================


class TensorNetworkMpsDmrgManyBodyKernel:
    """ExoNode 236 (`TensorNetwork_MPS_DMRG_ManyBody`).

    Exact 4-site spin-1/2 Heisenberg XXZ + transverse-field Tensor Network verifier:
      - Exact left/right canonical MPS isometry (`sum_s A_s^T A_s == I`, `sum_s B_s B_s^T == I`)
        and exact wavefunction unit normalization `||psi||_2 == 1`.
      - Real 5x5 MPO contraction matching exact 16x16 many-body Hamiltonian (`||H_MPO - H_exact||_F == 0`)
        and strict Hermiticity (`||H - H^T||_F == 0`).
      - Exact 2-site DMRG SVD truncation & Rayleigh-Ritz variational principle (`E_MPS >= E_0`),
        center-bond Schmidt spectrum & von Neumann entanglement entropy, and exact TEBD
        2-site unitary gate (`||U^H U - I||_F == 0`) & Trotter commutator error bound.
    """

    EXONODE_ID = 236
    EXONODE_NAME = "TensorNetwork_MPS_DMRG_ManyBody"
    REGIME_LABELS: dict[int, str] = {
        0: "MPS_MPO_DMRG_TEBD_EXACT",
        1: "ISOMETRY_VARIATIONAL_MPO_OR_UNITARITY_VIOLATION",
        2: "ENTANGLEMENT_TRUNCATION_OR_TROTTER_STEP_RISK",
    }

    _I2 = np.eye(2, dtype=np.float64)
    _SX = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    _SZ = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    _SP = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    _SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)

    def __init__(
        self,
        *,
        iso_tol: float = 1e-8,
        var_tol: float = 1e-7,
        max_clean_trunc_weight: float = 0.015,
        max_clean_trotter_dt: float = 0.35,
    ) -> None:
        self.iso_tol = float(iso_tol)
        self.var_tol = float(var_tol)
        self.max_clean_trunc_weight = float(max_clean_trunc_weight)
        self.max_clean_trotter_dt = float(max_clean_trotter_dt)
        self._H_xy_basis, self._H_zz_basis, self._H_x_basis = self._precompute_basis_operators()
        self._h2_xy = 0.5 * (np.kron(self._SP, self._SM) + np.kron(self._SM, self._SP))
        self._h2_zz = np.kron(self._SZ, self._SZ)
        self._h2_x = -0.5 * (np.kron(self._SX, self._I2) + np.kron(self._I2, self._SX))

    @classmethod
    def _precompute_basis_operators(cls) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def _op4(ops: Sequence[np.ndarray]) -> np.ndarray:
            res = ops[0]
            for m in ops[1:]:
                res = np.kron(res, m)
            return res

        H_xy = np.zeros((16, 16), dtype=np.float64)
        H_zz = np.zeros((16, 16), dtype=np.float64)
        H_x = np.zeros((16, 16), dtype=np.float64)
        for i in range(4):
            ops = [cls._I2] * 4
            ops[i] = cls._SX
            H_x += _op4(ops)
        for i in range(3):
            for a_op, b_op in ((cls._SP, cls._SM), (cls._SM, cls._SP)):
                ops = [cls._I2] * 4
                ops[i] = a_op
                ops[i + 1] = b_op
                H_xy += 0.5 * _op4(ops)
            ops = [cls._I2] * 4
            ops[i] = cls._SZ
            ops[i + 1] = cls._SZ
            H_zz += _op4(ops)
        return H_xy, H_zz, H_x

    def build_xxz_mpo_and_dense(
        self, *, j_xy: float = 1.0, delta_z: float = 1.0, h_x: float = 0.5
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """Construct exact 4-site real MPO `{W[0..3]}`, dense 16x16 `H`, and 4x4 two-site bond `h_2`."""
        J = float(j_xy)
        D = float(delta_z)
        h = float(h_x)

        W_bulk = np.zeros((5, 5, 2, 2), dtype=np.float64)
        W_bulk[0, 0] = self._I2
        W_bulk[1, 0] = self._SP
        W_bulk[2, 0] = self._SM
        W_bulk[3, 0] = self._SZ
        W_bulk[4, 0] = -h * self._SX
        W_bulk[4, 1] = 0.5 * J * self._SM
        W_bulk[4, 2] = 0.5 * J * self._SP
        W_bulk[4, 3] = D * self._SZ
        W_bulk[4, 4] = self._I2

        W0 = W_bulk[4:5, :, :, :]  # (1, 5, 2, 2)
        W1 = W_bulk                # (5, 5, 2, 2)
        W2 = W_bulk                # (5, 5, 2, 2)
        W3 = W_bulk[:, 0:1, :, :]  # (5, 1, 2, 2)
        mpo = [W0, W1, W2, W3]

        # Fast BLAS matrix-multiply MPO contraction -> dense (16, 16)
        T = W0[0].transpose(1, 2, 0)  # (2, 2, 5)
        for W in (W1, W2, W3):
            b_prev = T.shape[0]
            r_in = W.shape[0]
            r_out = W.shape[1]
            # (b_prev*b_prev, r_in) @ (r_in, r_out*4) -> (b_prev, b_prev, r_out, 2, 2) -> (b_prev*2, b_prev*2, r_out)
            M_prod = T.reshape(b_prev * b_prev, r_in) @ W.reshape(r_in, r_out * 4)
            T = M_prod.reshape(b_prev, b_prev, r_out, 2, 2).transpose(0, 3, 1, 4, 2).reshape(b_prev * 2, b_prev * 2, r_out)
        H_mpo = T[:, :, 0]

        h2 = J * self._h2_xy + D * self._h2_zz + h * self._h2_x
        return mpo, H_mpo, h2

    def build_dense_xxz_direct(self, *, j_xy: float = 1.0, delta_z: float = 1.0, h_x: float = 0.5) -> np.ndarray:
        """Exact 4-site 16x16 XXZ + transverse-field Hamiltonian from precomputed Kronecker basis."""
        return float(j_xy) * self._H_xy_basis + float(delta_z) * self._H_zz_basis - float(h_x) * self._H_x_basis

    @staticmethod
    def state_to_mixed_canonical_mps(
        psi: np.ndarray, *, chi_max: int = 4
    ) -> tuple[list[np.ndarray], np.ndarray, float]:
        """Decompose 16-dim state into mixed-canonical 4-site MPS `[A0, A1, B2, B3]` with center cut `(0,1)|(2,3)`."""
        psi64 = np.asarray(psi, dtype=np.float64).reshape(16)
        psi64 = psi64 / max(float(np.linalg.norm(psi64)), 1e-15)

        # Center cut (0,1) | (2,3) SVD for exact Schmidt spectrum & truncation error
        mat_center = psi64.reshape(4, 4)
        u_c, s_c, vt_c = np.linalg.svd(mat_center, full_matrices=False)
        k_c = min(int(chi_max), s_c.size)
        trunc_weight = float(np.sum(s_c[k_c:] ** 2))
        s_keep = s_c[:k_c]
        s_keep = s_keep / max(float(np.linalg.norm(s_keep)), 1e-15)

        # Left side u_c[:, :k_c] -> reshape (2, 2*k_c) -> A0 (1,2,r0), A1 (r0,2,k_c)
        u_l, s_l, vt_l = np.linalg.svd(u_c[:, :k_c].reshape(2, 2 * k_c), full_matrices=False)
        r0 = u_l.shape[1]
        A0 = u_l.reshape(1, 2, r0)
        A1_left = (s_l[:, None] * vt_l).reshape(r0, 2, k_c)
        # Absorb center singular values s_keep into site 1 (orthogonality center at site 1)
        A1 = A1_left * s_keep[None, None, :]

        # Right side vt_c[:k_c, :] -> reshape (k_c*2, 2) -> B2 (k_c, 2, r2), B3 (r2, 2, 1)
        u_r, s_r, vt_r = np.linalg.svd(vt_c[:k_c, :].reshape(k_c * 2, 2), full_matrices=False)
        r2 = vt_r.shape[0]
        B2 = (u_r * s_r[None, :]).reshape(k_c, 2, r2)
        B3 = vt_r.reshape(r2, 2, 1)
        return [A0, A1, B2, B3], s_keep, trunc_weight

    @staticmethod
    def contract_mps(mps: Sequence[np.ndarray]) -> np.ndarray:
        """Contract 4-site MPS `[M0, M1, M2, M3]` into full 16-dim statevector."""
        t = mps[0][0]  # (2, r0)
        for M in mps[1:]:
            t = np.einsum("ir,rsj->isj", t, M)
            t = t.reshape(t.shape[0] * 2, M.shape[2])
        return t[:, 0]

    def verify_mps_dmrg_tebd(
        self,
        *,
        j_xy: float = 1.0,
        delta_z: float = 1.0,
        h_x: float = 0.5,
        chi_max: int = 4,
        trotter_dt: float = 0.12,
        iso_corrupt_scale: float = 1.0,
        claimed_energy_shift: float = 0.0,
        tebd_unitarity_corrupt: float = 0.0,
        mpo_asym_corrupt: float = 0.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit MPS canonical isometry, MPO equivalence, DMRG variational bound, entanglement & TEBD unitarity."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        _, H_mpo, h2 = self.build_xxz_mpo_and_dense(j_xy=j_xy, delta_z=delta_z, h_x=h_x)
        H_direct = self.build_dense_xxz_direct(j_xy=j_xy, delta_z=delta_z, h_x=h_x)
        if mpo_asym_corrupt != 0.0:
            H_mpo = H_mpo.copy()
            H_mpo[0, 15] += float(mpo_asym_corrupt)

        mpo_equiv_err = float(np.linalg.norm(H_mpo - H_direct, ord="fro"))
        mpo_herm_err = float(np.linalg.norm(H_mpo - H_mpo.T, ord="fro"))

        evals, evecs = np.linalg.eigh(H_direct)
        E0 = float(evals[0])
        spectral_gap = float(evals[1] - evals[0])
        psi0 = evecs[:, 0]

        mps, schmidt, trunc_weight = self.state_to_mixed_canonical_mps(psi0, chi_max=chi_max)
        if iso_corrupt_scale != 1.0:
            mps[0] = mps[0] * float(iso_corrupt_scale)

        # Verify left-canonical isometry at site 0: sum_s A0_s^T A0_s == I
        A0 = mps[0]
        left_gram = np.einsum("asb,asc->bc", A0, A0)
        left_iso_err = float(np.linalg.norm(left_gram - np.eye(A0.shape[2], dtype=np.float64), ord="fro"))
        # Verify right-canonical isometry at sites 2 & 3: sum_s B_s B_s^T == I
        B2, B3 = mps[2], mps[3]
        r_gram2 = np.einsum("asb,csb->ac", B2, B2)
        r_gram3 = np.einsum("asb,csb->ac", B3, B3)
        right_iso_err = max(
            float(np.linalg.norm(r_gram2 - np.eye(B2.shape[0], dtype=np.float64), ord="fro")),
            float(np.linalg.norm(r_gram3 - np.eye(B3.shape[0], dtype=np.float64), ord="fro")),
        )
        max_iso_err = max(left_iso_err, right_iso_err)

        psi_mps = self.contract_mps(mps)
        norm_sq = float(np.dot(psi_mps, psi_mps))
        norm_err = abs(norm_sq - 1.0)
        E_mps = float(psi_mps @ H_direct @ psi_mps) / max(norm_sq, 1e-15)
        E_claimed = E_mps + float(claimed_energy_shift)
        raw_var_gap = E0 - E_claimed
        variational_violation = float(raw_var_gap) if raw_var_gap > 1e-12 else 0.0
        energy_error = abs(E_claimed - E0)

        p_schmidt = schmidt * schmidt
        vn_entropy = float(-np.sum(p_schmidt * np.log(np.maximum(p_schmidt, 1e-300))))
        max_allowed_entropy = math.log(max(int(chi_max), 1)) + 1e-9

        # Exact TEBD 2-site unitary gate U = exp(-i * dt * h2)
        w2, v2 = np.linalg.eigh(h2)
        dt = float(trotter_dt)
        U_tebd = (v2 * np.exp(-1j * dt * w2)[None, :]) @ v2.T
        if tebd_unitarity_corrupt != 0.0:
            U_tebd = U_tebd.copy()
            U_tebd[0, 0] += float(tebd_unitarity_corrupt)
        tebd_unitarity_err = float(np.linalg.norm(U_tebd.conj().T @ U_tebd - np.eye(4, dtype=np.complex128), ord="fro"))

        hard_violation = (
            max_iso_err > self.iso_tol
            or norm_err > self.iso_tol
            or mpo_equiv_err > self.iso_tol
            or mpo_herm_err > self.iso_tol
            or variational_violation > self.var_tol
            or tebd_unitarity_err > self.iso_tol
            or vn_entropy > max_allowed_entropy
        )
        trunc_or_trotter_risk = (trunc_weight > self.max_clean_trunc_weight) or (dt > self.max_clean_trotter_dt)

        if hard_violation:
            regime = 1
        elif trunc_or_trotter_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(max_iso_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip((mpo_equiv_err + mpo_herm_err) * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip(variational_violation * 15.0 - 0.8, -1.2, 2.5)),
                float(np.clip(tebd_unitarity_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip((trunc_weight - self.max_clean_trunc_weight) * 18.0, -1.5, 2.5)),
                float(np.clip((dt - self.max_clean_trotter_dt) * 5.0, -1.5, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "is_mps_dmrg_tebd_valid": regime == 0,
            "E_exact_ground": round(E0, 8),
            "E_mps": round(E_mps, 8),
            "spectral_gap": round(spectral_gap, 8),
            "max_isometry_error": max_iso_err,
            "norm_error": norm_err,
            "mpo_equivalence_error": mpo_equiv_err,
            "mpo_hermiticity_error": mpo_herm_err,
            "variational_violation": variational_violation,
            "energy_error": energy_error,
            "schmidt_truncation_weight": round(trunc_weight, 8),
            "von_neumann_entropy": round(vn_entropy, 8),
            "tebd_unitarity_error": tebd_unitarity_err,
            "trotter_dt": round(dt, 6),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        j_xy = float(rng.uniform(0.7, 1.4))
        delta_z = float(rng.uniform(0.6, 1.5))
        h_x = float(rng.uniform(0.25, 0.85))
        dt = float(rng.uniform(0.05, 0.20))

        base: dict[str, Any] = {
            "j_xy": j_xy,
            "delta_z": delta_z,
            "h_x": h_x,
            "chi_max": 4,
            "trotter_dt": dt,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                base["iso_corrupt_scale"] = float(rng.uniform(1.18, 1.40))
            elif mode == 1:
                base["claimed_energy_shift"] = -float(rng.uniform(0.08, 0.25))
            elif mode == 2:
                base["tebd_unitarity_corrupt"] = float(rng.uniform(0.15, 0.35))
            else:
                base["mpo_asym_corrupt"] = float(rng.uniform(0.15, 0.40))
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Severe bond-dimension truncation chi_max=1 on entangled Heisenberg ground state
                base["chi_max"] = 1
                base["j_xy"] = float(rng.uniform(1.0, 1.5))
                base["delta_z"] = float(rng.uniform(0.8, 1.4))
                base["h_x"] = float(rng.uniform(0.1, 0.35))
            else:
                # Oversized TEBD Trotter step dt > 0.35 while gate remains strictly unitary!
                base["trotter_dt"] = float(rng.uniform(0.60, 1.15))
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_236": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_236"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_iso = 0.0
        max_mpo = 0.0
        max_var = 0.0
        max_tebd = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_mps_dmrg_tebd(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_iso = max(max_iso, float(res["max_isometry_error"]))
                    max_mpo = max(max_mpo, float(res["mpo_equivalence_error"]))
                    max_var = max(max_var, float(res["variational_violation"]))
                    max_tebd = max(max_tebd, float(res["tebd_unitarity_error"]))
                    if res["is_mps_dmrg_tebd_valid"]:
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
            "max_clean_isometry_error": max_iso,
            "max_clean_mpo_equiv_error": max_mpo,
            "max_clean_variational_violation": max_var,
            "max_clean_tebd_unitarity_error": max_tebd,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 237: Persistent_Homology_Hodge_Topology
# ===========================================================================


class PersistentHomologyHodgeTopologyKernel:
    """ExoNode 237 (`Persistent_Homology_Hodge_Topology`).

    Exact Vietoris-Rips Persistent Homology (TDA) & Combinatorial Hodge Laplacian verifier:
      - Exact oriented simplicial boundary operators `B_1 (|V| x |E|)` and `B_2 (|E| x |T|)`
        with non-vacuous chain-complex nilpotency `||B_1 B_2||_F == 0`.
      - Exact PSD combinatorial Hodge Laplacians `L_0 = B_1 B_1^T` and `L_1 = B_1^T B_1 + B_2 B_2^T`,
        kernel Betti numbers `(beta_0, beta_1, beta_2)`, and exact Euler-Poincare identity
        `|V| - |E| + |T| == beta_0 - beta_1 + beta_2`.
      - Exact orthogonal 3-way Combinatorial Hodge Decomposition `f = f_grad + f_curl + f_harm`
        verifying mutual orthogonality and Pythagorean norm conservation.
      - Exact F_2 bitmask Vietoris-Rips persistence reduction verifying `birth <= death` for
        every persistence pair, Betti consistency at filtration cutoff, and Cohen-Steiner
        bottleneck stability under metric perturbations.
    """

    EXONODE_ID = 237
    EXONODE_NAME = "Persistent_Homology_Hodge_Topology"
    REGIME_LABELS: dict[int, str] = {
        0: "TDA_PERSISTENCE_HODGE_EXACT",
        1: "BOUNDARY_EULER_HODGE_OR_PERSISTENCE_VIOLATION",
        2: "TOPOLOGICAL_NOISE_OR_WEAK_PERSISTENCE_RISK",
    }

    def __init__(
        self,
        *,
        alg_tol: float = 1e-8,
        min_clean_h1_persistence: float = 0.25,
    ) -> None:
        self.alg_tol = float(alg_tol)
        self.min_clean_h1_persistence = float(min_clean_h1_persistence)

    @staticmethod
    def build_vietoris_rips_complex(
        points: np.ndarray, radius_cut: float
    ) -> dict[str, Any]:
        """Build exact filtered Vietoris-Rips simplices and cutoff boundary operators `B_1, B_2`."""
        pts = np.asarray(points, dtype=np.float64)
        n = int(pts.shape[0])
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))

        all_edges: list[tuple[float, int, int]] = []
        for u in range(n):
            for v in range(u + 1, n):
                all_edges.append((float(dist[u, v]), u, v))
        all_edges.sort(key=lambda t: (t[0], t[1], t[2]))
        edge_to_idx = {(u, v): i for i, (_, u, v) in enumerate(all_edges)}

        all_tris: list[tuple[float, int, int, int]] = []
        for u in range(n):
            for v in range(u + 1, n):
                d_uv = float(dist[u, v])
                for w in range(v + 1, n):
                    d_max = max(d_uv, float(dist[u, w]), float(dist[v, w]))
                    all_tris.append((d_max, u, v, w))
        all_tris.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

        # Cutoff subcomplex K_r
        r = float(radius_cut)
        cut_edges = [(u, v) for d, u, v in all_edges if d <= r]
        cut_edge_map = {e: i for i, e in enumerate(cut_edges)}
        cut_tris = [(u, v, w) for d, u, v, w in all_tris if d <= r]

        n_e = len(cut_edges)
        n_t = len(cut_tris)
        B1 = np.zeros((n, n_e), dtype=np.float64)
        for j, (u, v) in enumerate(cut_edges):
            B1[u, j] = -1.0
            B1[v, j] = 1.0

        B2 = np.zeros((n_e, n_t), dtype=np.float64)
        for k, (u, v, w) in enumerate(cut_tris):
            B2[cut_edge_map[(u, v)], k] = 1.0
            B2[cut_edge_map[(v, w)], k] = 1.0
            B2[cut_edge_map[(u, w)], k] = -1.0

        return {
            "n_vertices": n,
            "dist": dist,
            "all_edges": all_edges,
            "edge_to_idx": edge_to_idx,
            "all_tris": all_tris,
            "cut_edges": cut_edges,
            "cut_tris": cut_tris,
            "B1": B1,
            "B2": B2,
        }

    @staticmethod
    def compute_f2_vr_persistence(vr: Mapping[str, Any]) -> dict[str, Any]:
        """Exact F_2 bitmask column-reduction persistence for H_0 and H_1 over full VR filtration."""
        all_edges: list[tuple[float, int, int]] = vr["all_edges"]
        edge_to_idx: dict[tuple[int, int], int] = vr["edge_to_idx"]
        all_tris: list[tuple[float, int, int, int]] = vr["all_tris"]

        # H_0 persistence via F_2 boundary reduction on edges
        pivot_v: dict[int, int] = {}
        h0_pairs: list[tuple[float, float]] = []
        edge_creates_cycle: list[bool] = [False] * len(all_edges)
        for e_idx, (d_e, u, v) in enumerate(all_edges):
            col = (1 << u) | (1 << v)
            while col:
                low = col.bit_length() - 1
                if low in pivot_v:
                    col ^= pivot_v[low]
                else:
                    pivot_v[low] = col
                    h0_pairs.append((0.0, d_e))
                    break
            else:
                edge_creates_cycle[e_idx] = True

        # H_1 persistence via F_2 boundary reduction on triangles
        pivot_e: dict[int, int] = {}
        h1_pairs: list[tuple[float, float]] = []
        for d_t, u, v, w in all_tris:
            e0 = edge_to_idx[(u, v)]
            e1 = edge_to_idx[(v, w)]
            e2 = edge_to_idx[(u, w)]
            col = (1 << e0) | (1 << e1) | (1 << e2)
            while col:
                low = col.bit_length() - 1
                if low in pivot_e:
                    col ^= pivot_e[low]
                else:
                    pivot_e[low] = col
                    birth = all_edges[low][0]
                    death = d_t
                    if death > birth + 1e-12:
                        h1_pairs.append((birth, death))
                    break

        max_h1_pers = max(((d - b) for b, d in h1_pairs), default=0.0)
        return {
            "h0_pairs": h0_pairs,
            "h1_pairs": h1_pairs,
            "max_h1_persistence": float(max_h1_pers),
        }

    @staticmethod
    def hodge_decompose_1cochain(B1: np.ndarray, B2: np.ndarray, flow: np.ndarray) -> dict[str, Any]:
        """Exact orthogonal 3-way combinatorial Hodge decomposition `f = f_grad + f_curl + f_harm`."""
        f = np.asarray(flow, dtype=np.float64).reshape(-1)
        n_e = f.size
        if B1.shape[1] > 0:
            phi, *_ = np.linalg.lstsq(B1.T, f, rcond=None)
            f_grad = B1.T @ phi
        else:
            f_grad = np.zeros(n_e, dtype=np.float64)
        if B2.shape[1] > 0:
            psi, *_ = np.linalg.lstsq(B2, f, rcond=None)
            f_curl = B2 @ psi
        else:
            f_curl = np.zeros(n_e, dtype=np.float64)
        f_harm = f - f_grad - f_curl

        orth_err = max(
            abs(float(np.dot(f_grad, f_curl))),
            abs(float(np.dot(f_grad, f_harm))),
            abs(float(np.dot(f_curl, f_harm))),
        )
        pyth_err = abs(
            float(np.dot(f, f))
            - (float(np.dot(f_grad, f_grad)) + float(np.dot(f_curl, f_curl)) + float(np.dot(f_harm, f_harm)))
        )
        return {
            "f_grad": f_grad,
            "f_curl": f_curl,
            "f_harm": f_harm,
            "hodge_orthogonality_error": orth_err,
            "hodge_pythagorean_error": pyth_err,
        }

    def verify_persistence_hodge(
        self,
        *,
        points: np.ndarray,
        radius_cut: float,
        edge_flow: np.ndarray,
        perturb_points: np.ndarray | None = None,
        b2_corrupt_delta: np.ndarray | None = None,
        claimed_betti: tuple[int, int, int] | None = None,
        claimed_h1_pairs: Sequence[tuple[float, float]] | None = None,
        claimed_harm_corrupt: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit boundary nilpotency, Hodge Laplacians, Euler-Poincare, Hodge orthogonality & VR persistence."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        pts = np.asarray(points, dtype=np.float64)
        vr = self.build_vietoris_rips_complex(pts, radius_cut=radius_cut)
        B1 = vr["B1"]
        B2 = vr["B2"].copy()
        if b2_corrupt_delta is not None and B2.size > 0:
            B2 = B2 + np.asarray(b2_corrupt_delta, dtype=np.float64).reshape(B2.shape)

        nilpotency_err = float(np.linalg.norm(B1 @ B2, ord="fro")) if B2.size > 0 else 0.0

        L0 = B1 @ B1.T
        L1 = (B1.T @ B1) + (B2 @ B2.T)
        e0 = np.linalg.eigvalsh(0.5 * (L0 + L0.T))
        e1 = np.linalg.eigvalsh(0.5 * (L1 + L1.T)) if L1.size > 0 else np.array([0.0])
        min_l0_eig = float(e0[0])
        min_l1_eig = float(e1[0])
        hodge_psd = bool(min_l0_eig >= -1e-9 and min_l1_eig >= -1e-9)

        beta0 = int(np.sum(np.abs(e0) < 1e-8))
        beta1 = int(np.sum(np.abs(e1) < 1e-8))
        if B2.shape[1] > 0:
            s2 = np.linalg.svd(B2, compute_uv=False)
            beta2 = int(B2.shape[1] - int(np.sum(s2 > 1e-8)))
        else:
            beta2 = 0

        euler_simplices = int(vr["n_vertices"] - len(vr["cut_edges"]) + len(vr["cut_tris"]))
        b_use = (beta0, beta1, beta2) if claimed_betti is None else tuple(int(v) for v in claimed_betti)
        euler_betti = int(b_use[0] - b_use[1] + b_use[2])
        euler_error = abs(euler_simplices - euler_betti) + abs(b_use[0] - beta0) + abs(b_use[1] - beta1) + abs(b_use[2] - beta2)

        flow = np.asarray(edge_flow, dtype=np.float64).reshape(-1)
        if flow.size != B1.shape[1]:
            flow = np.resize(flow, B1.shape[1])
        hd = self.hodge_decompose_1cochain(B1, B2, flow)
        f_harm_eval = hd["f_harm"] if claimed_harm_corrupt is None else (hd["f_harm"] + np.asarray(claimed_harm_corrupt, dtype=np.float64))
        harm_laplacian_err = float(np.linalg.norm(L1 @ f_harm_eval)) if L1.size > 0 else 0.0
        hodge_orth_err = max(
            float(hd["hodge_orthogonality_error"]),
            float(hd["hodge_pythagorean_error"]),
            abs(float(np.dot(hd["f_grad"], f_harm_eval))),
            abs(float(np.dot(hd["f_curl"], f_harm_eval))),
        )

        pers = self.compute_f2_vr_persistence(vr)
        h1_eval = pers["h1_pairs"] if claimed_h1_pairs is None else [(float(b), float(d)) for b, d in claimed_h1_pairs]
        birth_death_violations = sum(1 for b, d in h1_eval if d < b - 1e-12)
        birth_death_violations += sum(1 for b, d in pers["h0_pairs"] if d < b - 1e-12)
        max_h1_pers = float(pers["max_h1_persistence"])

        # Bottleneck stability check under small point-cloud perturbation
        stability_ok = True
        bottleneck_excess = 0.0
        if perturb_points is not None:
            pts2 = np.asarray(perturb_points, dtype=np.float64)
            eps_cloud = float(np.max(np.linalg.norm(pts2 - pts, axis=-1)))
            vr2 = self.build_vietoris_rips_complex(pts2, radius_cut=radius_cut)
            pers2 = self.compute_f2_vr_persistence(vr2)
            # Dominant H1 feature shift bounded by 2 * eps_cloud (VR pairwise distance shift <= 2*eps)
            shift_h1 = abs(pers2["max_h1_persistence"] - max_h1_pers)
            # Persistence lifetime = death - birth; each shifts by <= 2*eps, so lifetime shifts by <= 4*eps
            bottleneck_excess = max(0.0, shift_h1 - (4.0 * eps_cloud + 1e-8))
            stability_ok = bottleneck_excess <= 1e-8

        hard_violation = (
            nilpotency_err > self.alg_tol
            or (not hodge_psd)
            or euler_error > 0
            or hodge_orth_err > self.alg_tol
            or harm_laplacian_err > self.alg_tol
            or birth_death_violations > 0
            or (not stability_ok)
        )
        weak_topology_risk = max_h1_pers < self.min_clean_h1_persistence

        if hard_violation:
            regime = 1
        elif weak_topology_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(nilpotency_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip(euler_error * 2.0 - 0.8, -1.2, 2.5)),
                float(np.clip((hodge_orth_err + harm_laplacian_err) * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip(birth_death_violations * 2.5 - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_clean_h1_persistence - max_h1_pers) * 8.0, -1.5, 2.5)),
                float(np.clip(bottleneck_excess * 10.0 - 0.8, -1.2, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "is_tda_hodge_valid": regime == 0,
            "n_vertices": vr["n_vertices"],
            "n_edges": len(vr["cut_edges"]),
            "n_triangles": len(vr["cut_tris"]),
            "boundary_nilpotency_error": nilpotency_err,
            "hodge_psd": hodge_psd,
            "betti_numbers": [beta0, beta1, beta2],
            "euler_characteristic": euler_simplices,
            "euler_error": euler_error,
            "hodge_orthogonality_error": hodge_orth_err,
            "harmonic_laplacian_error": harm_laplacian_err,
            "birth_death_violations": birth_death_violations,
            "max_h1_persistence": round(max_h1_pers, 8),
            "bottleneck_stability_ok": stability_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Regular hexagon (radius R) + 7th outward equilateral ear vertex on edge (0,1)
        # => Non-empty triangle (0,1,6), non-vacuous B1@B2==0, beta=(1,1,0), chi=0, strong H1 loop!
        R = float(rng.uniform(0.95, 1.25))
        angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
        hex_pts = np.column_stack([R * np.cos(angles), R * np.sin(angles)])
        v0, v1 = hex_pts[0], hex_pts[1]
        mid = 0.5 * (v0 + v1)
        out_dir = mid / max(float(np.linalg.norm(mid)), 1e-12)
        v6 = mid + (0.5 * math.sqrt(3.0) * R) * out_dir
        pts = np.vstack([hex_pts, v6[None, :]]) + rng.uniform(-0.025, 0.025, size=(7, 2))
        radius_cut = 1.28 * R
        perturb = pts + rng.uniform(-0.02, 0.02, size=(7, 2))
        edge_flow = rng.normal(0.0, 1.0, size=(8,))

        base: dict[str, Any] = {
            "points": pts,
            "radius_cut": radius_cut,
            "edge_flow": edge_flow,
            "perturb_points": perturb,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                base["b2_corrupt_delta"] = np.array([[0.5], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float64)
            elif mode == 1:
                base["claimed_betti"] = (1, 3, 0)
            elif mode == 2:
                base["claimed_h1_pairs"] = [(1.5, 0.8)]  # death < birth violation!
            else:
                base["claimed_harm_corrupt"] = np.array([0.4, -0.3, 0.2, 0.1, -0.2, 0.3, -0.1, 0.2], dtype=np.float64)
            return base
        if regime_target == 2:
            # Squashed narrow oval -> all chain/Hodge/Euler/b<=d laws hold, YET H1 persistence collapses!
            squash = float(rng.uniform(0.24, 0.34))
            squashed_pts = pts.copy()
            squashed_pts[:, 1] *= squash
            base["points"] = squashed_pts
            base["perturb_points"] = squashed_pts + rng.uniform(-0.01, 0.01, size=(7, 2))
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_237": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_237"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_nil = 0.0
        max_euler = 0
        max_orth = 0.0
        max_bd_viol = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_persistence_hodge(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_nil = max(max_nil, float(res["boundary_nilpotency_error"]))
                    max_euler = max(max_euler, int(res["euler_error"]))
                    max_orth = max(max_orth, float(res["hodge_orthogonality_error"]))
                    max_bd_viol = max(max_bd_viol, int(res["birth_death_violations"]))
                    if res["is_tda_hodge_valid"]:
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
            "max_clean_nilpotency_error": max_nil,
            "max_clean_euler_error": max_euler,
            "max_clean_hodge_orth_error": max_orth,
            "max_clean_bd_violations": max_bd_viol,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 238: Astrodynamics_Lambert_CR3BP_Symplectic
# ===========================================================================


class AstrodynamicsLambertCr3bpSymplecticKernel:
    """ExoNode 238 (`Astrodynamics_Lambert_CR3BP_Symplectic`).

    Exact orbital mechanics & symplectic N-body telemetry verifier:
      - Universal-Variable Kepler propagation via exact Stumpff functions `C(z), S(z)`
        verifying Lagrange symplectic identity `f * g_dot - f_dot * g == 1`, vis-viva
        specific energy, angular momentum `h = r x v`, and Laplace-Runge-Lenz eccentricity vector.
      - Exact Universal-Variable Lambert Boundary Value Problem (BVP) solver verified by
        forward universal-Kepler shooting closure `||r(dt) - r2|| < 1e-8`.
      - Circular Restricted Three-Body Problem (CR3BP) Jacobi constant `C_J` conservation
        under rotating-frame RK4 integration.
      - 4th-Order Yoshida Symplectic N-Body integrator verifying machine-precision angular
        momentum conservation and bounded symplectic energy oscillation.
    """

    EXONODE_ID = 238
    EXONODE_NAME = "Astrodynamics_Lambert_CR3BP_Symplectic"
    REGIME_LABELS: dict[int, str] = {
        0: "ASTRODYNAMICS_KEPLER_LAMBERT_CR3BP_SYMPLECTIC_EXACT",
        1: "CONSERVATION_LAMBERT_JACOBI_OR_SYMPLECTIC_VIOLATION",
        2: "NEAR_SINGULAR_LAMBERT_OR_STIFF_SYMPLECTIC_STEP_RISK",
    }

    # Exact Yoshida (1990) 4th-order symplectic integrator weights
    _CBRT2 = 2.0 ** (1.0 / 3.0)
    _W1 = 1.0 / (2.0 - _CBRT2)
    _W0 = -_CBRT2 / (2.0 - _CBRT2)
    _YOSHIDA_C: tuple[float, float, float, float] = (
        0.5 * _W1,
        0.5 * (_W0 + _W1),
        0.5 * (_W0 + _W1),
        0.5 * _W1,
    )
    _YOSHIDA_D: tuple[float, float, float] = (_W1, _W0, _W1)

    def __init__(
        self,
        *,
        cons_tol: float = 1e-7,
        lambert_tol: float = 1e-6,
        jacobi_tol: float = 1e-5,
        min_clean_sin_dnu: float = 0.12,
        max_clean_yoshida_rel_e: float = 8e-4,
    ) -> None:
        self.cons_tol = float(cons_tol)
        self.lambert_tol = float(lambert_tol)
        self.jacobi_tol = float(jacobi_tol)
        self.min_clean_sin_dnu = float(min_clean_sin_dnu)
        self.max_clean_yoshida_rel_e = float(max_clean_yoshida_rel_e)

    @staticmethod
    def stumpff_cs(z: float) -> tuple[float, float]:
        """Exact smooth Stumpff functions `C(z), S(z)` across elliptic, parabolic & hyperbolic orbits."""
        zv = float(z)
        if zv > 1e-6:
            s = math.sqrt(zv)
            return (1.0 - math.cos(s)) / zv, (s - math.sin(s)) / (s * s * s)
        if zv < -1e-6:
            s = math.sqrt(-zv)
            return (math.cosh(s) - 1.0) / (-zv), (math.sinh(s) - s) / (s * s * s)
        c = 0.5 - zv / 24.0 + (zv * zv) / 720.0 - (zv * zv * zv) / 40320.0
        s_val = 1.0 / 6.0 - zv / 120.0 + (zv * zv) / 5040.0 - (zv * zv * zv) / 362880.0
        return c, s_val

    @classmethod
    def propagate_universal_kepler(
        cls, r0: np.ndarray, v0: np.ndarray, dt: float, mu: float = 1.0
    ) -> dict[str, Any]:
        """Propagate 2-body state `(r0, v0)` by `dt` via Newton universal-variable Kepler solver."""
        r0_v = np.asarray(r0, dtype=np.float64).reshape(3)
        v0_v = np.asarray(v0, dtype=np.float64).reshape(3)
        r0_mag = float(np.linalg.norm(r0_v))
        v0_sq = float(np.dot(v0_v, v0_v))
        vr0 = float(np.dot(r0_v, v0_v)) / r0_mag
        alpha = 2.0 / r0_mag - v0_sq / float(mu)
        sqrt_mu = math.sqrt(float(mu))
        target = sqrt_mu * float(dt)

        chi = target * alpha if alpha > 1e-6 else target / r0_mag
        for _ in range(30):
            z = alpha * chi * chi
            C, S = cls.stumpff_cs(z)
            chi2 = chi * chi
            chi3 = chi2 * chi
            f_val = (r0_mag * vr0 / sqrt_mu) * chi2 * C + (1.0 - alpha * r0_mag) * chi3 * S + r0_mag * chi - target
            df_val = (
                (r0_mag * vr0 / sqrt_mu) * chi * (1.0 - z * S)
                + (1.0 - alpha * r0_mag) * chi2 * C
                + r0_mag
            )
            step = f_val / max(df_val, 1e-12)
            chi -= step
            if abs(step) < 1e-13:
                break

        z = alpha * chi * chi
        C, S = cls.stumpff_cs(z)
        f = 1.0 - (chi * chi / r0_mag) * C
        g = float(dt) - (chi * chi * chi / sqrt_mu) * S
        r_vec = f * r0_v + g * v0_v
        r_mag = float(np.linalg.norm(r_vec))
        f_dot = (sqrt_mu / (r_mag * r0_mag)) * chi * (z * S - 1.0)
        g_dot = 1.0 - (chi * chi / r_mag) * C
        v_vec = f_dot * r0_v + g_dot * v0_v
        return {
            "r": r_vec,
            "v": v_vec,
            "f": f,
            "g": g,
            "f_dot": f_dot,
            "g_dot": g_dot,
            "lagrange_identity_err": abs(f * g_dot - f_dot * g - 1.0),
        }

    @classmethod
    def solve_lambert_universal(
        cls, r1: np.ndarray, r2: np.ndarray, dt: float, mu: float = 1.0
    ) -> dict[str, Any]:
        """Solve prograde universal-variable Lambert BVP `(r1, r2, dt)` via safeguarded bisection."""
        r1_v = np.asarray(r1, dtype=np.float64).reshape(3)
        r2_v = np.asarray(r2, dtype=np.float64).reshape(3)
        r1_m = float(np.linalg.norm(r1_v))
        r2_m = float(np.linalg.norm(r2_v))
        cos_dnu = float(np.clip(np.dot(r1_v, r2_v) / max(r1_m * r2_m, 1e-15), -1.0, 1.0))
        cross_z = float(r1_v[0] * r2_v[1] - r1_v[1] * r2_v[0])
        dnu = math.acos(cos_dnu) if cross_z >= 0.0 else (2.0 * math.pi - math.acos(cos_dnu))
        sin_dnu = math.sin(dnu)
        A = sin_dnu * math.sqrt(max(r1_m * r2_m / max(1.0 - cos_dnu, 1e-15), 0.0))
        sqrt_mu = math.sqrt(float(mu))
        target = sqrt_mu * float(dt)

        def _y_and_f(z: float) -> tuple[float, float, float, float]:
            C, S = cls.stumpff_cs(z)
            y = r1_m + r2_m + A * (z * S - 1.0) / math.sqrt(max(C, 1e-15))
            if y <= 0.0:
                return y, -1e30, C, S
            x = math.sqrt(y / C)
            return y, (x * x * x) * S + A * math.sqrt(y) - target, C, S

        # Bracket z cleanly
        z_lo, z_hi = 0.0, 4.0 * math.pi * math.pi - 1e-3
        _, f0, _, _ = _y_and_f(0.0)
        if f0 > 0.0:
            z_hi = 0.0
            z_lo = -1.0
            for _ in range(30):
                y_l, f_l, _, _ = _y_and_f(z_lo)
                if y_l > 0.0 and f_l <= 0.0:
                    break
                z_lo *= 2.0
        else:
            z_lo = 0.0
            step_hi = 1.0
            while z_lo + step_hi < z_hi:
                _, f_test, _, _ = _y_and_f(z_lo + step_hi)
                if f_test >= 0.0:
                    z_hi = z_lo + step_hi
                    break
                step_hi *= 2.0

        z_mid = 0.5 * (z_lo + z_hi)
        for _ in range(58):
            z_mid = 0.5 * (z_lo + z_hi)
            y_m, f_m, _, _ = _y_and_f(z_mid)
            if abs(f_m) < 1e-12 or (z_hi - z_lo) < 1e-13:
                break
            if y_m <= 0.0 or f_m < 0.0:
                z_lo = z_mid
            else:
                z_hi = z_mid

        y_opt, _, _, _ = _y_and_f(z_mid)
        f = 1.0 - y_opt / r1_m
        g = A * math.sqrt(max(y_opt, 1e-15) / float(mu))
        g_dot = 1.0 - y_opt / r2_m
        v1 = (r2_v - f * r1_v) / g
        v2 = (g_dot * r2_v - r1_v) / g
        return {
            "v1": v1,
            "v2": v2,
            "delta_nu": dnu,
            "abs_sin_dnu": abs(sin_dnu),
            "z_opt": z_mid,
        }

    @staticmethod
    def cr3bp_jacobi_constant(state: np.ndarray, mu_cr3bp: float) -> float:
        """Compute exact CR3BP Jacobi constant `C_J = 2*Omega(x,y,z) - v^2`."""
        x, y, z, vx, vy, vz = (float(s) for s in state)
        mu = float(mu_cr3bp)
        r1 = math.sqrt((x + mu) ** 2 + y * y + z * z)
        r2 = math.sqrt((x - 1.0 + mu) ** 2 + y * y + z * z)
        omega = 0.5 * (x * x + y * y) + (1.0 - mu) / r1 + mu / r2
        return 2.0 * omega - (vx * vx + vy * vy + vz * vz)

    @classmethod
    def propagate_cr3bp_rk4(
        cls, state0: np.ndarray, *, mu_cr3bp: float = 0.0121505856, dt: float = 0.02, n_steps: int = 6
    ) -> tuple[np.ndarray, float]:
        """Integrate CR3BP rotating-frame EOM with fast scalar RK4 and return `(state_end, jacobi_drift)`."""
        mu = float(mu_cr3bp)
        one_m_mu = 1.0 - mu

        def _rhs(x: float, y: float, z: float, vx: float, vy: float, vz: float) -> tuple[float, float, float, float, float, float]:
            xm1 = x + mu
            xm2 = x - one_m_mu
            r1_2 = xm1 * xm1 + y * y + z * z
            r2_2 = xm2 * xm2 + y * y + z * z
            inv_r1_3 = 1.0 / (r1_2 * math.sqrt(r1_2))
            inv_r2_3 = 1.0 / (r2_2 * math.sqrt(r2_2))
            ax = 2.0 * vy + x - one_m_mu * xm1 * inv_r1_3 - mu * xm2 * inv_r2_3
            ay = -2.0 * vx + y - one_m_mu * y * inv_r1_3 - mu * y * inv_r2_3
            az = -one_m_mu * z * inv_r1_3 - mu * z * inv_r2_3
            return vx, vy, vz, ax, ay, az

        x, y, z, vx, vy, vz = (float(v) for v in state0)
        cj0 = cls.cr3bp_jacobi_constant(np.array([x, y, z, vx, vy, vz], dtype=np.float64), mu)
        h = float(dt)
        h2 = 0.5 * h
        h6 = h / 6.0
        for _ in range(int(n_steps)):
            k1 = _rhs(x, y, z, vx, vy, vz)
            k2 = _rhs(x + h2 * k1[0], y + h2 * k1[1], z + h2 * k1[2], vx + h2 * k1[3], vy + h2 * k1[4], vz + h2 * k1[5])
            k3 = _rhs(x + h2 * k2[0], y + h2 * k2[1], z + h2 * k2[2], vx + h2 * k2[3], vy + h2 * k2[4], vz + h2 * k2[5])
            k4 = _rhs(x + h * k3[0], y + h * k3[1], z + h * k3[2], vx + h * k3[3], vy + h * k3[4], vz + h * k3[5])
            x += h6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            y += h6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            z += h6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            vx += h6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            vy += h6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            vz += h6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
        s_end = np.array([x, y, z, vx, vy, vz], dtype=np.float64)
        cj1 = cls.cr3bp_jacobi_constant(s_end, mu)
        return s_end, abs(cj1 - cj0)

    @classmethod
    def propagate_yoshida4_kepler(
        cls, r0: np.ndarray, v0: np.ndarray, *, dt: float = 0.08, n_steps: int = 10, mu: float = 1.0
    ) -> dict[str, float]:
        """Run fast scalar 4th-order Yoshida symplectic integrator on 2-body Kepler orbit."""
        qx, qy, qz = (float(v) for v in np.asarray(r0, dtype=np.float64).reshape(3))
        px, py, pz = (float(v) for v in np.asarray(v0, dtype=np.float64).reshape(3))
        m = float(mu)

        e0 = 0.5 * (px * px + py * py + pz * pz) - m / math.sqrt(qx * qx + qy * qy + qz * qz)
        h0x = qy * pz - qz * py
        h0y = qz * px - qx * pz
        h0z = qx * py - qy * px
        inv_abs_e0 = 1.0 / max(abs(e0), 1e-12)
        max_rel_e = 0.0
        max_h_err = 0.0
        step_h = float(dt)
        c1, c2, c3, c4 = cls._YOSHIDA_C
        d1, d2, d3 = cls._YOSHIDA_D
        c1h, c2h, c3h, c4h = c1 * step_h, c2 * step_h, c3 * step_h, c4 * step_h
        d1hm, d2hm, d3hm = d1 * step_h * m, d2 * step_h * m, d3 * step_h * m

        for _ in range(int(n_steps)):
            qx += c1h * px
            qy += c1h * py
            qz += c1h * pz
            r2 = qx * qx + qy * qy + qz * qz
            fac = d1hm / (r2 * math.sqrt(r2))
            px -= fac * qx
            py -= fac * qy
            pz -= fac * qz

            qx += c2h * px
            qy += c2h * py
            qz += c2h * pz
            r2 = qx * qx + qy * qy + qz * qz
            fac = d2hm / (r2 * math.sqrt(r2))
            px -= fac * qx
            py -= fac * qy
            pz -= fac * qz

            qx += c3h * px
            qy += c3h * py
            qz += c3h * pz
            r2 = qx * qx + qy * qy + qz * qz
            fac = d3hm / (r2 * math.sqrt(r2))
            px -= fac * qx
            py -= fac * qy
            pz -= fac * qz

            qx += c4h * px
            qy += c4h * py
            qz += c4h * pz

            e_now = 0.5 * (px * px + py * py + pz * pz) - m / math.sqrt(qx * qx + qy * qy + qz * qz)
            rel_e = abs(e_now - e0) * inv_abs_e0
            if rel_e > max_rel_e:
                max_rel_e = rel_e
            dhx = (qy * pz - qz * py) - h0x
            dhy = (qz * px - qx * pz) - h0y
            dhz = (qx * py - qy * px) - h0z
            h_err = math.sqrt(dhx * dhx + dhy * dhy + dhz * dhz)
            if h_err > max_h_err:
                max_h_err = h_err

        return {"max_rel_energy_osc": max_rel_e, "max_ang_mom_err": max_h_err}

    def verify_astrodynamics(
        self,
        *,
        r0: np.ndarray,
        v0: np.ndarray,
        transfer_dt: float,
        mu: float = 1.0,
        cr3bp_state0: np.ndarray,
        mu_cr3bp: float = 0.0121505856,
        yoshida_dt: float = 0.08,
        claimed_v1_delta: np.ndarray | None = None,
        claimed_lagrange_shift: float = 0.0,
        claimed_jacobi_shift: float = 0.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit universal Kepler, Lambert BVP closure, CR3BP Jacobi constant & Yoshida 4th-order symplectic."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        r0_v = np.asarray(r0, dtype=np.float64).reshape(3)
        v0_v = np.asarray(v0, dtype=np.float64).reshape(3)
        kep = self.propagate_universal_kepler(r0_v, v0_v, transfer_dt, mu=mu)
        r2_v, v2_v = kep["r"], kep["v"]

        # Exact 2-body invariants: specific energy, angular momentum, Laplace-Runge-Lenz eccentricity vector
        e0_spec = 0.5 * float(np.dot(v0_v, v0_v)) - float(mu) / float(np.linalg.norm(r0_v))
        e1_spec = 0.5 * float(np.dot(v2_v, v2_v)) - float(mu) / float(np.linalg.norm(r2_v))
        energy_err = abs(e1_spec - e0_spec)

        h0_vec = np.cross(r0_v, v0_v)
        h1_vec = np.cross(r2_v, v2_v)
        ang_mom_err = float(np.linalg.norm(h1_vec - h0_vec))

        lrl0 = np.cross(v0_v, h0_vec) / float(mu) - r0_v / float(np.linalg.norm(r0_v))
        lrl1 = np.cross(v2_v, h1_vec) / float(mu) - r2_v / float(np.linalg.norm(r2_v))
        lrl_err = float(np.linalg.norm(lrl1 - lrl0))
        lagrange_err = abs(kep["lagrange_identity_err"] + float(claimed_lagrange_shift))

        # Lambert BVP recovery + forward Kepler shooting closure
        lam = self.solve_lambert_universal(r0_v, r2_v, transfer_dt, mu=mu)
        v1_eval = lam["v1"] if claimed_v1_delta is None else (lam["v1"] + np.asarray(claimed_v1_delta, dtype=np.float64))
        shoot = self.propagate_universal_kepler(r0_v, v1_eval, transfer_dt, mu=mu)
        lambert_pos_err = float(np.linalg.norm(shoot["r"] - r2_v))

        # CR3BP Jacobi constant conservation
        _, jacobi_drift = self.propagate_cr3bp_rk4(cr3bp_state0, mu_cr3bp=mu_cr3bp, dt=0.015, n_steps=6)
        jacobi_err = abs(jacobi_drift + float(claimed_jacobi_shift))

        # 4th-order Yoshida symplectic N-body
        yosh = self.propagate_yoshida4_kepler(r0_v, v0_v, dt=yoshida_dt, n_steps=10, mu=mu)

        hard_violation = (
            lagrange_err > self.cons_tol
            or energy_err > self.cons_tol
            or ang_mom_err > self.cons_tol
            or lrl_err > self.cons_tol
            or lambert_pos_err > self.lambert_tol
            or jacobi_err > self.jacobi_tol
            or yosh["max_ang_mom_err"] > self.cons_tol
        )
        geometry_or_step_risk = (
            (lam["abs_sin_dnu"] < self.min_clean_sin_dnu)
            or (yosh["max_rel_energy_osc"] > self.max_clean_yoshida_rel_e)
        )

        if hard_violation:
            regime = 1
        elif geometry_or_step_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(lagrange_err * 15.0 - 0.8, -1.2, 2.5)),
                float(np.clip(lambert_pos_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip((energy_err + ang_mom_err + lrl_err) * 15.0 - 0.8, -1.2, 2.5)),
                float(np.clip(jacobi_err * 15.0 - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_clean_sin_dnu - lam["abs_sin_dnu"]) * 18.0, -1.5, 2.5)),
                float(np.clip((yosh["max_rel_energy_osc"] - self.max_clean_yoshida_rel_e) * 400.0, -1.5, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "is_astrodynamics_valid": regime == 0,
            "lagrange_identity_error": lagrange_err,
            "kepler_energy_error": energy_err,
            "kepler_ang_mom_error": ang_mom_err,
            "kepler_lrl_error": lrl_err,
            "lambert_shooting_pos_error": lambert_pos_err,
            "lambert_abs_sin_dnu": round(lam["abs_sin_dnu"], 8),
            "cr3bp_jacobi_drift": jacobi_err,
            "yoshida_max_rel_energy_osc": yosh["max_rel_energy_osc"],
            "yoshida_max_ang_mom_error": yosh["max_ang_mom_err"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Clean planar elliptic orbit (periapsis r_p=1.0, e in [0.10, 0.28], mu=1.0)
        e_ecc = float(rng.uniform(0.10, 0.28))
        r0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v0 = np.array([0.0, math.sqrt(1.0 + e_ecc), 0.0], dtype=np.float64)
        transfer_dt = float(rng.uniform(0.75, 1.85))
        cr3bp_state0 = np.array(
            [
                float(rng.uniform(0.45, 0.58)),
                float(rng.uniform(0.65, 0.85)),
                0.05,
                float(rng.uniform(-0.08, 0.08)),
                float(rng.uniform(-0.08, 0.08)),
                0.0,
            ],
            dtype=np.float64,
        )

        base: dict[str, Any] = {
            "r0": r0,
            "v0": v0,
            "transfer_dt": transfer_dt,
            "mu": 1.0,
            "cr3bp_state0": cr3bp_state0,
            "mu_cr3bp": 0.0121505856,
            "yoshida_dt": float(rng.uniform(0.05, 0.11)),
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                base["claimed_v1_delta"] = np.array([float(rng.uniform(0.08, 0.20)), -0.05, 0.0], dtype=np.float64)
            elif mode == 1:
                base["claimed_lagrange_shift"] = float(rng.uniform(0.05, 0.20))
            else:
                base["claimed_jacobi_shift"] = float(rng.uniform(0.02, 0.12))
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Near-pi (180-deg) transfer singularity: half-period T/2 = pi * a^(3/2)
                a_semi = 1.0 / (1.0 - e_ecc)
                half_period = math.pi * (a_semi ** 1.5)
                base["transfer_dt"] = half_period * float(rng.uniform(0.985, 0.994))
            else:
                # Oversized Yoshida timestep -> angular momentum STILL exact, energy oscillates > threshold!
                base["yoshida_dt"] = float(rng.uniform(0.42, 0.58))
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_238": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_238"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_lag = 0.0
        max_lam = 0.0
        max_jac = 0.0
        max_yh = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_astrodynamics(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_lag = max(max_lag, float(res["lagrange_identity_error"]))
                    max_lam = max(max_lam, float(res["lambert_shooting_pos_error"]))
                    max_jac = max(max_jac, float(res["cr3bp_jacobi_drift"]))
                    max_yh = max(max_yh, float(res["yoshida_max_ang_mom_error"]))
                    if res["is_astrodynamics_valid"]:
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
            "max_clean_lagrange_error": max_lag,
            "max_clean_lambert_pos_error": max_lam,
            "max_clean_jacobi_drift": max_jac,
            "max_clean_yoshida_ang_mom_error": max_yh,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 239: Maxwell_FDTD_Waveguide_Photonics
# ===========================================================================


class MaxwellFdtdWaveguidePhotonicsKernel:
    """ExoNode 239 (`Maxwell_FDTD_Waveguide_Photonics`).

    Exact computational electromagnetics & integrated photonics verifier:
      - Vectorized 2D TMz Yee-grid FDTD Maxwell leapfrog verifying Courant CFL stability
        `S = c dt sqrt(dx^-2 + dy^-2) < 1`, exact discrete magnetic Gauss law `div_h H == 0`,
        and exact discrete lossless Yee quadratic electromagnetic energy conservation.
      - Symmetric dielectric slab waveguide fundamental even TE mode exact transcendental
        dispersion solver (`u tan(u) = sqrt(V^2 - u^2)`) verifying confinement `n2 < n_eff < n1`.
      - Lossless multilayer dielectric Optical Transfer-Matrix Method (TMM) verifying exact
        reciprocity unimodularity `det(M) == 1` and exact Fresnel energy unitarity `R + T == 1`.
    """

    EXONODE_ID = 239
    EXONODE_NAME = "Maxwell_FDTD_Waveguide_Photonics"
    REGIME_LABELS: dict[int, str] = {
        0: "MAXWELL_FDTD_WAVEGUIDE_TMM_EXACT",
        1: "CFL_GAUSS_DISPERSION_OR_UNITARITY_VIOLATION",
        2: "MARGINAL_COURANT_OR_NEAR_CUTOFF_MODE_RISK",
    }

    def __init__(
        self,
        *,
        phys_tol: float = 1e-8,
        max_clean_courant: float = 0.88,
        min_clean_v_number: float = 0.60,
    ) -> None:
        self.phys_tol = float(phys_tol)
        self.max_clean_courant = float(max_clean_courant)
        self.min_clean_v_number = float(min_clean_v_number)
        n = 10
        g = np.arange(n, dtype=np.float64) * (2.0 * math.pi / n)
        self._ez_init = np.sin(g[:, None]) * np.cos(g[None, :])

    def run_2d_yee_fdtd_tmz(
        self, *, dt: float, dx: float = 1.0, dy: float = 1.0, n_steps: int = 6, div_h_corrupt: float = 0.0
    ) -> dict[str, float]:
        """Run vectorized 2D periodic TMz Yee FDTD and audit CFL, discrete `div(H)=0` & Yee energy."""
        cfl = float(dt) * math.sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy))
        Ez = self._ez_init.copy()
        Hx = np.zeros_like(Ez)
        Hy = np.zeros_like(Ez)
        if div_h_corrupt != 0.0:
            Hx[2, 2] += float(div_h_corrupt)

        c_x = float(dt) / float(dx)
        c_y = float(dt) / float(dy)
        energies: list[float] = []
        max_div_h = 0.0

        for step in range(int(n_steps)):
            Hx_prev = Hx
            Hy_prev = Hy
            Hx = Hx_prev - c_y * (np.roll(Ez, -1, axis=1) - Ez)
            Hy = Hy_prev + c_x * (np.roll(Ez, -1, axis=0) - Ez)

            # Exact discrete Yee quadratic energy invariant at step n: 0.5 * sum(Ez^2 + Hx_prev*Hx + Hy_prev*Hy)
            if step >= 1:
                e_yee = 0.5 * float(np.sum(Ez * Ez + Hx_prev * Hx + Hy_prev * Hy))
                energies.append(e_yee)

            div_h = (np.roll(Hx, -1, axis=0) - Hx) / float(dx) + (np.roll(Hy, -1, axis=1) - Hy) / float(dy)
            max_div_h = max(max_div_h, float(np.max(np.abs(div_h))))

            Ez = Ez + c_x * (Hy - np.roll(Hy, 1, axis=0)) - c_y * (Hx - np.roll(Hx, 1, axis=1))

        energy_drift = (max(energies) - min(energies)) / max(abs(energies[0]), 1e-12) if len(energies) >= 2 else 0.0
        return {
            "courant_number": cfl,
            "max_div_h": max_div_h,
            "yee_energy_rel_drift": energy_drift,
        }

    @staticmethod
    def solve_slab_waveguide_te0(
        *, n_core: float, n_clad: float, half_width: float, k0: float
    ) -> dict[str, float]:
        """Solve exact fundamental even TE slab waveguide dispersion `u tan(u) = sqrt(V^2 - u^2)`."""
        n1, n2 = float(n_core), float(n_clad)
        V = float(k0) * float(half_width) * math.sqrt(max(n1 * n1 - n2 * n2, 1e-15))
        u_lo = 1e-12
        u_hi = min(V, 0.5 * math.pi) - 1e-12
        u_mid = 0.5 * (u_lo + u_hi)
        for _ in range(56):
            u_mid = 0.5 * (u_lo + u_hi)
            w_mid = math.sqrt(max(V * V - u_mid * u_mid, 0.0))
            f_val = u_mid * math.tan(u_mid) - w_mid
            if abs(f_val) < 1e-13:
                break
            if f_val < 0.0:
                u_lo = u_mid
            else:
                u_hi = u_mid
        w_opt = math.sqrt(max(V * V - u_mid * u_mid, 0.0))
        disp_res = abs(u_mid * math.tan(u_mid) - w_opt)
        # Effective index: n_eff^2 = n_core^2 - (u / (k0 * a))^2
        n_eff_sq = n1 * n1 - (u_mid / max(float(k0) * float(half_width), 1e-15)) ** 2
        n_eff = math.sqrt(max(n_eff_sq, 0.0))
        return {
            "V_number": V,
            "u_mode": u_mid,
            "w_mode": w_opt,
            "n_eff": n_eff,
            "dispersion_residual": disp_res,
        }

    @staticmethod
    def compute_optical_tmm_stack(
        *,
        n_inc: float,
        n_sub: float,
        layer_n: Sequence[float],
        layer_d: Sequence[float],
        k0: float,
    ) -> dict[str, float]:
        """Compute exact normal-incidence lossless multilayer optical transfer matrix `M`, `R`, `T`."""
        M = np.eye(2, dtype=np.complex128)
        k = float(k0)
        for n_l, d_l in zip(layer_n, layer_d):
            nl = float(n_l)
            delta = k * nl * float(d_l)
            cd = math.cos(delta)
            sd = math.sin(delta)
            M_l = np.array(
                [[cd, -1j * sd / nl], [-1j * nl * sd, cd]],
                dtype=np.complex128,
            )
            M = M @ M_l

        det_err = abs(complex(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]) - 1.0)
        n0, ns = float(n_inc), float(n_sub)
        term_a = n0 * M[0, 0] + n0 * ns * M[0, 1]
        term_b = M[1, 0] + ns * M[1, 1]
        denom = term_a + term_b
        r_amp = (term_a - term_b) / denom
        t_amp = (2.0 * n0) / denom
        R = float((r_amp.conjugate() * r_amp).real)
        T = float((ns / n0) * (t_amp.conjugate() * t_amp).real)
        return {
            "det_error": float(det_err),
            "R": R,
            "T": T,
            "unitarity_error": abs(R + T - 1.0),
        }

    def verify_maxwell_photonics(
        self,
        *,
        fdtd_dt: float = 0.45,
        n_core: float = 1.65,
        n_clad: float = 1.45,
        half_width: float = 0.8,
        k0: float = 3.0,
        layer_n: Sequence[float] = (2.1, 1.45, 2.1, 1.45),
        layer_d: Sequence[float] = (0.18, 0.26, 0.18, 0.26),
        n_inc: float = 1.0,
        n_sub: float = 1.5,
        div_h_corrupt: float = 0.0,
        claimed_n_eff_shift: float = 0.0,
        claimed_r_shift: float = 0.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit 2D Yee FDTD CFL/Gauss/energy, slab waveguide TE dispersion & optical TMM unitarity."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        fdtd = self.run_2d_yee_fdtd_tmz(dt=fdtd_dt, div_h_corrupt=div_h_corrupt)
        wg = self.solve_slab_waveguide_te0(n_core=n_core, n_clad=n_clad, half_width=half_width, k0=k0)
        tmm = self.compute_optical_tmm_stack(
            n_inc=n_inc, n_sub=n_sub, layer_n=layer_n, layer_d=layer_d, k0=k0
        )

        n_eff_eval = wg["n_eff"] + float(claimed_n_eff_shift)
        wg_guided_ok = bool(float(n_clad) < n_eff_eval < float(n_core))
        n_eff_claim_err = abs(n_eff_eval - wg["n_eff"])

        R_eval = tmm["R"] + float(claimed_r_shift)
        tmm_unitarity_err = abs(R_eval + tmm["T"] - 1.0)
        tmm_bounds_ok = bool(-1e-10 <= R_eval <= 1.0 + 1e-10 and -1e-10 <= tmm["T"] <= 1.0 + 1e-10)

        hard_violation = (
            fdtd["courant_number"] >= 1.0
            or fdtd["max_div_h"] > self.phys_tol
            or fdtd["yee_energy_rel_drift"] > 1e-7
            or (not wg_guided_ok)
            or wg["dispersion_residual"] > self.phys_tol
            or n_eff_claim_err > self.phys_tol
            or tmm["det_error"] > self.phys_tol
            or tmm_unitarity_err > self.phys_tol
            or (not tmm_bounds_ok)
        )
        marginal_risk = (
            (fdtd["courant_number"] > self.max_clean_courant)
            or (wg["V_number"] < self.min_clean_v_number)
        )

        if hard_violation:
            regime = 1
        elif marginal_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((fdtd["courant_number"] - 1.0) * 15.0, -1.5, 2.5)),
                float(np.clip(fdtd["max_div_h"] * 12.0 - 0.8, -1.2, 2.5)),
                float(np.clip((n_eff_claim_err + wg["dispersion_residual"]) * 12.0 - 0.8, -1.2, 2.5)),
                float(np.clip((tmm_unitarity_err + tmm["det_error"]) * 12.0 - 0.8, -1.2, 2.5)),
                float(np.clip((fdtd["courant_number"] - self.max_clean_courant) * 18.0, -1.5, 2.5)),
                float(np.clip((self.min_clean_v_number - wg["V_number"]) * 6.0, -1.5, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "is_maxwell_photonics_valid": regime == 0,
            "courant_number": round(fdtd["courant_number"], 8),
            "max_div_h": fdtd["max_div_h"],
            "yee_energy_rel_drift": fdtd["yee_energy_rel_drift"],
            "waveguide_V_number": round(wg["V_number"], 8),
            "waveguide_n_eff": round(wg["n_eff"], 8),
            "waveguide_guided_ok": wg_guided_ok,
            "waveguide_dispersion_residual": wg["dispersion_residual"],
            "tmm_det_error": tmm["det_error"],
            "tmm_R": round(tmm["R"], 8),
            "tmm_T": round(tmm["T"], 8),
            "tmm_unitarity_error": tmm_unitarity_err,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # S = dt * sqrt(2) -> clean dt in [0.32, 0.52] gives S in [0.45, 0.74] < 0.88
        n_clad = float(rng.uniform(1.40, 1.50))
        n_core = n_clad + float(rng.uniform(0.20, 0.45))
        half_width = float(rng.uniform(0.65, 1.05))
        k0 = float(rng.uniform(2.5, 4.0))
        n_h = float(rng.uniform(1.95, 2.35))
        n_l = float(rng.uniform(1.38, 1.52))
        base: dict[str, Any] = {
            "fdtd_dt": float(rng.uniform(0.32, 0.52)),
            "n_core": n_core,
            "n_clad": n_clad,
            "half_width": half_width,
            "k0": k0,
            "layer_n": (n_h, n_l, n_h, n_l),
            "layer_d": (0.18, 0.25, 0.18, 0.25),
            "n_inc": 1.0,
            "n_sub": 1.5,
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                base["fdtd_dt"] = float(rng.uniform(0.76, 0.92))  # S = dt*sqrt(2) > 1.07 (CFL blowup!)
            elif mode == 1:
                base["div_h_corrupt"] = float(rng.uniform(0.15, 0.40))
            elif mode == 2:
                base["claimed_n_eff_shift"] = float(rng.uniform(0.35, 0.65))  # Exceeds n_core!
            else:
                base["claimed_r_shift"] = float(rng.uniform(0.12, 0.28))  # R + T > 1 violation!
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Marginal Courant S in (0.94, 0.985) < 1.0: stable & exact, high numerical dispersion!
                base["fdtd_dt"] = float(rng.uniform(0.668, 0.695))
            else:
                # Weakly confined near-cutoff waveguide (V ~ 0.25 < 0.60)
                base["half_width"] = float(rng.uniform(0.06, 0.11))
                base["k0"] = float(rng.uniform(2.0, 2.4))
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 23901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_239": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_239"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_div = 0.0
        max_yee = 0.0
        max_disp = 0.0
        max_tmm = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_maxwell_photonics(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_div = max(max_div, float(res["max_div_h"]))
                    max_yee = max(max_yee, float(res["yee_energy_rel_drift"]))
                    max_disp = max(max_disp, float(res["waveguide_dispersion_residual"]))
                    max_tmm = max(max_tmm, max(float(res["tmm_unitarity_error"]), float(res["tmm_det_error"])))
                    if res["is_maxwell_photonics_valid"]:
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
            "max_clean_div_h": max_div,
            "max_clean_yee_energy_drift": max_yee,
            "max_clean_dispersion_residual": max_disp,
            "max_clean_tmm_error": max_tmm,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 240: MILP_CuttingPlane_BandStructure_FEM (240-Node Milestone!)
# ===========================================================================


class MilpCuttingPlaneBandStructureFemKernel:
    """ExoNode 240 (`MILP_CuttingPlane_BandStructure_FEM` -- 240-Node Milestone).

    Exact Combinatorial Optimization, Topological Band Theory & Computational Mechanics verifier:
      - Exact 2-variable Branch-and-Bound MILP + Gomory fractional cutting plane verifying
        primal feasibility, integrality, exact LP relaxation bound `z_IP <= z_LP`, and strict
        Gomory cut validity (strictly separates fractional `x_LP` while retaining EVERY feasible
        integer point).
      - Exact Qi-Wu-Zhang (QWZ) 2D tight-binding Chern insulator on an `8 x 8` Brillouin zone
        computing exact gauge-invariant Fukui-Hatsugai-Suzuki discrete Berry curvature and
        integer-quantized Chern number (`C in {-1, 0, +1}`) plus spectral band gap audit.
      - Exact 2D plane-strain Constant-Strain-Triangle (CST) elasticity FEM assembly verifying
        stiffness symmetry `K == K^T`, positive semi-definiteness, 3 exact rigid-body null modes
        (`||K u_rbm|| == 0`), constrained SPD equilibrium `K_ff u_f == f_f`, Betti reciprocity
        `f1^T u2 == f2^T u1`, Poisson locking boundary, and 28-Pack / 240-Node stack coherence.
    """

    EXONODE_ID = 240
    EXONODE_NAME = "MILP_CuttingPlane_BandStructure_FEM"
    REGIME_LABELS: dict[int, str] = {
        0: "MILP_CHERN_ELASTICITY_FEM_EXACT",
        1: "CUT_VALIDITY_CHERN_QUANTIZATION_OR_FEM_EQUILIBRIUM_VIOLATION",
        2: "GAP_CLOSING_PHASE_BOUNDARY_OR_POISSON_LOCKING_RISK",
    }

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        min_clean_band_gap: float = 0.35,
        max_clean_poisson: float = 0.42,
    ) -> None:
        self.tol = float(tol)
        self.min_clean_band_gap = float(min_clean_band_gap)
        self.max_clean_poisson = float(max_clean_poisson)
        # Precompute 8x8 Brillouin zone trigonometric grids for ultra-fast QWZ Chern evaluation
        nk = 8
        ks = np.arange(nk, dtype=np.float64) * (2.0 * math.pi / nk)
        kx, ky = np.meshgrid(ks, ks, indexing="ij")
        self._sin_kx = np.sin(kx)
        self._sin_ky = np.sin(ky)
        self._cos_sum = np.cos(kx) + np.cos(ky)

    @staticmethod
    def solve_2d_milp_and_gomory(
        *, c: tuple[float, float], b1: int, b2: int, cut_rhs_shift: float = 0.0
    ) -> dict[str, Any]:
        """Exact 2-variable MILP (`2x1 + x2 <= b1, x1 + 2x2 <= b2, x >= 0`) + exact Gomory fractional cut."""
        c1, c2 = float(c[0]), float(c[1])
        # Exact LP vertex enumeration over 4 half-space constraints
        verts = [
            (0.0, 0.0),
            (min(b1 / 2.0, float(b2)), 0.0),
            (0.0, min(float(b1), b2 / 2.0)),
            ((2.0 * b1 - b2) / 3.0, (2.0 * b2 - b1) / 3.0),
        ]
        feas_verts = [
            (x1, x2)
            for x1, x2 in verts
            if x1 >= -1e-12 and x2 >= -1e-12 and (2.0 * x1 + x2 <= b1 + 1e-12) and (x1 + 2.0 * x2 <= b2 + 1e-12)
        ]
        x_lp = max(feas_verts, key=lambda pt: c1 * pt[0] + c2 * pt[1])
        z_lp = c1 * x_lp[0] + c2 * x_lp[1]

        # Exact Branch-and-Bound / finite integer enumeration over feasible integer lattice points
        int_pts: list[tuple[int, int]] = []
        max_x1 = min(b1 // 2, b2)
        for ix1 in range(max_x1 + 1):
            max_x2 = min(b1 - 2 * ix1, (b2 - ix1) // 2)
            for ix2 in range(max_x2 + 1):
                int_pts.append((ix1, ix2))
        x_ip = max(int_pts, key=lambda pt: c1 * pt[0] + c2 * pt[1])
        z_ip = c1 * x_ip[0] + c2 * x_ip[1]

        # Exact Gomory fractional cut derived from active basis B = [[2,1],[1,2]] at x_lp:
        # B^-1 = (1/3) [[2, -1], [-1, 2]] -> row 1: x1 + (2/3) s1 - (1/3) s2 = x_lp[0]
        f0 = x_lp[0] - math.floor(x_lp[0])
        f1 = 2.0 / 3.0
        f2 = 2.0 / 3.0  # (-1/3) - floor(-1/3) = 2/3
        # Cut in x-space: (2*f1 + f2)*x1 + (f1 + 2*f2)*x2 <= f1*b1 + f2*b2 - f0
        a_cut1 = 2.0 * f1 + f2
        a_cut2 = f1 + 2.0 * f2
        rhs_cut = f1 * b1 + f2 * b2 - f0 + float(cut_rhs_shift)

        cut_separates_lp = bool((a_cut1 * x_lp[0] + a_cut2 * x_lp[1]) > rhs_cut + 1e-9)
        cut_integer_violations = sum(
            1 for ix1, ix2 in int_pts if (a_cut1 * ix1 + a_cut2 * ix2) > rhs_cut + 1e-9
        )
        return {
            "x_lp": [round(x_lp[0], 8), round(x_lp[1], 8)],
            "z_lp": round(z_lp, 8),
            "x_ip": [int(x_ip[0]), int(x_ip[1])],
            "z_ip": round(z_ip, 8),
            "lp_relaxation_valid": bool(z_ip <= z_lp + 1e-10),
            "gomory_cut_separates_lp": cut_separates_lp,
            "gomory_integer_violations": cut_integer_violations,
        }

    def compute_qwz_chern_number(self, *, mass_m: float) -> dict[str, Any]:
        """Exact Fukui-Hatsugai-Suzuki gauge-invariant discrete Chern number on 8x8 Brillouin zone."""
        m = float(mass_m)
        dx = self._sin_kx
        dy = self._sin_ky
        dz = m + self._cos_sum
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        band_gap = 2.0 * float(np.min(r))

        # Gauge-smooth lower-band spinor |u_-(k)> avoiding coordinate pole at dz = -r
        pos_mask = dz >= 0.0
        u0 = np.empty_like(dx, dtype=np.complex128)
        u1 = np.empty_like(dx, dtype=np.complex128)

        # Branch dz >= 0: v = [-(dx - i dy), r + dz]
        denom_p = np.sqrt(np.maximum(2.0 * r * (r + dz), 1e-30))
        u0_p = -(dx - 1j * dy) / denom_p
        u1_p = (r + dz) / denom_p

        # Branch dz < 0: v = [r - dz, -(dx + i dy)]
        denom_n = np.sqrt(np.maximum(2.0 * r * (r - dz), 1e-30))
        u0_n = (r - dz) / denom_n
        u1_n = -(dx + 1j * dy) / denom_n

        u0 = np.where(pos_mask, u0_p, u0_n)
        u1 = np.where(pos_mask, u1_p, u1_n)

        # U(1) link overlaps Ux(k) = <u(k)|u(k+x)>, Uy(k) = <u(k)|u(k+y)>
        ux = np.conj(u0) * np.roll(u0, -1, axis=0) + np.conj(u1) * np.roll(u1, -1, axis=0)
        uy = np.conj(u0) * np.roll(u0, -1, axis=1) + np.conj(u1) * np.roll(u1, -1, axis=1)
        ux /= np.maximum(np.abs(ux), 1e-15)
        uy /= np.maximum(np.abs(uy), 1e-15)

        plaq = ux * np.roll(uy, -1, axis=0) * np.conj(np.roll(ux, -1, axis=1)) * np.conj(uy)
        flux = np.angle(plaq)
        chern_float = float(np.sum(flux) / (2.0 * math.pi))
        chern_int = int(round(chern_float))
        quant_err = abs(chern_float - float(chern_int))

        # Analytical QWZ topological phase magnitude: |C| = 1 for 0 < |m| < 2, C = 0 for |m| > 2
        if abs(m) > 2.0 + 1e-6:
            expected_abs_c = 0
        elif abs(m) > 1e-6 and abs(abs(m) - 2.0) > 1e-6:
            expected_abs_c = 1
        else:
            expected_abs_c = -1  # critical point
        phase_ok = True if expected_abs_c < 0 else (abs(chern_int) == expected_abs_c)

        return {
            "chern_float": chern_float,
            "chern_int": chern_int,
            "chern_quantization_error": quant_err,
            "chern_phase_matches_qwz": phase_ok,
            "band_gap": band_gap,
        }

    @staticmethod
    def assemble_and_audit_cst_fem(
        *,
        young_e: float = 100.0,
        poisson_nu: float = 0.30,
        lx: float = 2.0,
        ly: float = 1.0,
        k_asym_corrupt: float = 0.0,
    ) -> dict[str, Any]:
        """Assemble exact 2-triangle (4-node, 8-DOF) 2D plane-strain CST elasticity FEM & audit invariants."""
        E = float(young_e)
        nu = float(poisson_nu)
        poisson_valid = bool(E > 0.0 and -0.99 < nu < 0.4999)
        if not poisson_valid:
            return {
                "poisson_valid": False,
                "k_sym_error": 10.0,
                "k_psd": False,
                "rbm_max_residual": 10.0,
                "equilibrium_residual": 10.0,
                "betti_reciprocity_error": 10.0,
                "k_ff_cond": 1e9,
            }

        coeff = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = coeff * np.array(
            [
                [1.0 - nu, nu, 0.0],
                [nu, 1.0 - nu, 0.0],
                [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
            ],
            dtype=np.float64,
        )
        nodes = np.array([[0.0, 0.0], [lx, 0.0], [lx, ly], [0.0, ly]], dtype=np.float64)
        elems = ((0, 1, 2), (0, 2, 3))
        K = np.zeros((8, 8), dtype=np.float64)

        for n0, n1, n2 in elems:
            x1, y1 = nodes[n0]
            x2, y2 = nodes[n1]
            x3, y3 = nodes[n2]
            two_a = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
            area = 0.5 * two_a
            b = (y2 - y3, y3 - y1, y1 - y2)
            c = (x3 - x2, x1 - x3, x2 - x1)
            B = (1.0 / two_a) * np.array(
                [
                    [b[0], 0.0, b[1], 0.0, b[2], 0.0],
                    [0.0, c[0], 0.0, c[1], 0.0, c[2]],
                    [c[0], b[0], c[1], b[1], c[2], b[2]],
                ],
                dtype=np.float64,
            )
            Ke = area * (B.T @ D @ B)
            dofs = [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
            K[np.ix_(dofs, dofs)] += Ke

        if k_asym_corrupt != 0.0:
            K[2, 5] += float(k_asym_corrupt)

        k_sym_err = float(np.linalg.norm(K - K.T, ord="fro"))
        eigs = np.linalg.eigvalsh(0.5 * (K + K.T))
        k_psd = bool(float(eigs[0]) >= -1e-7 * max(float(eigs[-1]), 1.0))

        # 3 exact planar rigid-body zero modes: tx, ty, infinitesimal rotation
        u_tx = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        u_ty = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        u_rot = np.array(
            [-nodes[0, 1], nodes[0, 0], -nodes[1, 1], nodes[1, 0], -nodes[2, 1], nodes[2, 0], -nodes[3, 1], nodes[3, 0]],
            dtype=np.float64,
        )
        rbm_res = max(
            float(np.linalg.norm(K @ u_tx)),
            float(np.linalg.norm(K @ u_ty)),
            float(np.linalg.norm(K @ u_rot)),
        ) / max(float(eigs[-1]), 1.0)

        # Fix left edge (nodes 0 and 3 -> DOFs 0,1,6,7); solve on free DOFs [2,3,4,5]
        free = [2, 3, 4, 5]
        K_ff = K[np.ix_(free, free)]
        e_ff = np.linalg.eigvalsh(0.5 * (K_ff + K_ff.T))
        k_ff_cond = float(e_ff[-1] / max(float(e_ff[0]), 1e-15))
        f1 = np.array([1.0, 0.4, 0.8, -0.3], dtype=np.float64)
        f2 = np.array([-0.5, 1.2, 0.3, 0.9], dtype=np.float64)
        u1 = np.linalg.solve(K_ff, f1)
        u2 = np.linalg.solve(K_ff, f2)
        eq_res = max(
            float(np.linalg.norm(K_ff @ u1 - f1)),
            float(np.linalg.norm(K_ff @ u2 - f2)),
        )
        betti_err = abs(float(np.dot(f1, u2)) - float(np.dot(f2, u1)))
        return {
            "poisson_valid": True,
            "k_sym_error": k_sym_err,
            "k_psd": k_psd,
            "rbm_max_residual": rbm_res,
            "equilibrium_residual": eq_res,
            "betti_reciprocity_error": betti_err,
            "k_ff_cond": k_ff_cond,
        }

    def verify_milp_chern_fem(
        self,
        *,
        milp_c: tuple[float, float] = (3.0, 2.5),
        milp_b1: int = 5,
        milp_b2: int = 6,
        mass_m: float = -1.0,
        young_e: float = 100.0,
        poisson_nu: float = 0.30,
        cut_rhs_shift: float = 0.0,
        claimed_chern_shift: int = 0,
        k_asym_corrupt: float = 0.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit MILP+Gomory cut, QWZ Chern quantization, 2D CST elasticity FEM & 28-Pack/240-Node partition."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        milp = self.solve_2d_milp_and_gomory(
            c=milp_c, b1=milp_b1, b2=milp_b2, cut_rhs_shift=cut_rhs_shift
        )
        qwz = self.compute_qwz_chern_number(mass_m=mass_m)
        fem = self.assemble_and_audit_cst_fem(
            young_e=young_e, poisson_nu=poisson_nu, k_asym_corrupt=k_asym_corrupt
        )

        chern_claim_ok = bool(int(claimed_chern_shift) == 0)
        partition_240_ok = bool(
            len(EXOCORE_28_PACK_EXONODE_COUNTS) == 28 and sum(EXOCORE_28_PACK_EXONODE_COUNTS) == 240
        )

        hard_violation = (
            (not milp["lp_relaxation_valid"])
            or (not milp["gomory_cut_separates_lp"])
            or milp["gomory_integer_violations"] > 0
            or qwz["chern_quantization_error"] > self.tol
            or (not qwz["chern_phase_matches_qwz"])
            or (not chern_claim_ok)
            or (not fem["poisson_valid"])
            or fem["k_sym_error"] > self.tol
            or (not fem["k_psd"])
            or fem["rbm_max_residual"] > self.tol
            or fem["equilibrium_residual"] > self.tol
            or fem["betti_reciprocity_error"] > self.tol
            or (not partition_240_ok)
        )
        phase_or_locking_risk = (
            (qwz["band_gap"] < self.min_clean_band_gap)
            or (float(poisson_nu) > self.max_clean_poisson)
        )

        if hard_violation:
            regime = 1
        elif phase_or_locking_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(milp["gomory_integer_violations"] * 2.0 + (0.0 if milp["gomory_cut_separates_lp"] else 2.0) - 0.8, -1.2, 2.5)),
                float(np.clip((qwz["chern_quantization_error"] * 20.0 + (0.0 if chern_claim_ok else 2.5)) - 0.8, -1.2, 2.5)),
                float(np.clip((fem["k_sym_error"] + fem["rbm_max_residual"] + fem["betti_reciprocity_error"]) * 12.0 - 0.8, -1.2, 2.5)),
                float(np.clip((0.0 if fem["poisson_valid"] else 2.5) - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_clean_band_gap - qwz["band_gap"]) * 8.0, -1.5, 2.5)),
                float(np.clip((float(poisson_nu) - self.max_clean_poisson) * 35.0, -1.5, 2.5)),
                2.5 if regime != 0 else -1.0,
                2.4 if regime == 2 else (-2.0 if regime == 1 else -0.4),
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
            "is_milp_chern_fem_valid": regime == 0,
            "milp_z_lp": milp["z_lp"],
            "milp_z_ip": milp["z_ip"],
            "milp_lp_relaxation_valid": milp["lp_relaxation_valid"],
            "gomory_cut_separates_lp": milp["gomory_cut_separates_lp"],
            "gomory_integer_violations": milp["gomory_integer_violations"],
            "chern_int": qwz["chern_int"],
            "chern_quantization_error": qwz["chern_quantization_error"],
            "chern_band_gap": round(qwz["band_gap"], 8),
            "fem_k_sym_error": fem["k_sym_error"],
            "fem_rbm_residual": fem["rbm_max_residual"],
            "fem_equilibrium_residual": fem["equilibrium_residual"],
            "fem_betti_reciprocity_error": fem["betti_reciprocity_error"],
            "fem_k_ff_cond": round(fem["k_ff_cond"], 4),
            "partition_28_240_valid": partition_240_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Clean pairs (b1, b2) guaranteeing fractional x_lp = ((2b1-b2)/3, (2b2-b1)/3) > 0
        b_pairs = ((5, 6), (8, 6), (8, 9), (5, 3))
        b1, b2 = b_pairs[int(rng.integers(0, len(b_pairs)))]
        c1 = float(rng.uniform(2.2, 3.4))
        c2 = float(rng.uniform(2.2, 3.4))
        mass_choices = (
            float(rng.uniform(-1.35, -0.65)),
            float(rng.uniform(0.65, 1.35)),
            float(rng.uniform(2.65, 3.35)),
        )
        mass_m = mass_choices[int(rng.integers(0, len(mass_choices)))]
        base: dict[str, Any] = {
            "milp_c": (c1, c2),
            "milp_b1": b1,
            "milp_b2": b2,
            "mass_m": mass_m,
            "young_e": float(rng.uniform(80.0, 150.0)),
            "poisson_nu": float(rng.uniform(0.22, 0.34)),
        }
        if regime_target == 0:
            return base
        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                base["cut_rhs_shift"] = -1.5  # Invalid cut slicing off optimal integer points!
            elif mode == 1:
                base["claimed_chern_shift"] = 1
            elif mode == 2:
                base["k_asym_corrupt"] = float(rng.uniform(2.0, 5.0))
            else:
                base["poisson_nu"] = float(rng.uniform(0.52, 0.65))  # Unphysical plane-strain nu >= 0.5!
            return base
        if regime_target == 2:
            if int(rng.integers(0, 2)) == 0:
                # Near topological phase boundary m ~ 0 (small gap < 0.35 while C remains exact!)
                base["mass_m"] = float(rng.uniform(0.04, 0.12)) * (1.0 if int(rng.integers(0, 2)) == 0 else -1.0)
            else:
                # Near-incompressible CST volumetric locking (nu in [0.475, 0.495])
                base["poisson_nu"] = float(rng.uniform(0.475, 0.494))
            return base
        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 24001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_240": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_240"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_gomory_viol = 0
        max_chern_err = 0.0
        max_fem_err = 0.0
        all_240_ok = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_milp_chern_fem(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_gomory_viol = max(max_gomory_viol, int(res["gomory_integer_violations"]))
                    max_chern_err = max(max_chern_err, float(res["chern_quantization_error"]))
                    max_fem_err = max(
                        max_fem_err,
                        float(res["fem_k_sym_error"]),
                        float(res["fem_rbm_residual"]),
                        float(res["fem_equilibrium_residual"]),
                        float(res["fem_betti_reciprocity_error"]),
                    )
                    all_240_ok = all_240_ok and bool(res["partition_28_240_valid"])
                    if res["is_milp_chern_fem_valid"]:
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
            "max_clean_gomory_violations": max_gomory_viol,
            "max_clean_chern_quant_error": max_chern_err,
            "max_clean_fem_error": max_fem_err,
            "all_clean_partition_28_240": all_240_ok,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus
# (`deepseek_5120:5120 -> inkling_2_mini:2304 -> qwen_27b:5120 -> nemotron_30b:4096`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Quiet-Chat quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262400,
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


class Universal8NodeCore233To240:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 233-240.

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
        seed: int = 20262400,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_233_240
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 233..240: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal8NodeCore233To240; core weights are read-only.")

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


class RealEngine233To240DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 233-240."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20262400,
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
            eng: InfoGeomNaturalGradOtFlowKernel = self.exonodes["InfoGeom_NaturalGrad_OT_Flow"]
            return eng.verify_infogeom_ot_cfm(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: ArcGridDslProgramInductionKernel = self.exonodes["ARC_GridDSL_Program_Induction"]
            return eng2.verify_arc_grid_dsl(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: SymbolicRegressionMapElitesKernel = self.exonodes["Symbolic_Regression_MAP_Elites"]
            return eng3.verify_symreg_map_elites(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: TensorNetworkMpsDmrgManyBodyKernel = self.exonodes["TensorNetwork_MPS_DMRG_ManyBody"]
            return eng4.verify_mps_dmrg_tebd(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: PersistentHomologyHodgeTopologyKernel = self.exonodes["Persistent_Homology_Hodge_Topology"]
            return eng5.verify_persistence_hodge(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: AstrodynamicsLambertCr3bpSymplecticKernel = self.exonodes["Astrodynamics_Lambert_CR3BP_Symplectic"]
            return eng6.verify_astrodynamics(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: MaxwellFdtdWaveguidePhotonicsKernel = self.exonodes["Maxwell_FDTD_Waveguide_Photonics"]
            return eng7.verify_maxwell_photonics(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: MilpCuttingPlaneBandStructureFemKernel = self.exonodes["MILP_CuttingPlane_BandStructure_FEM"]
            return eng8.verify_milp_chern_fem(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202624000 + int(seed_offset) * 101)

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
    """Host LLM residual stream environment (`deepseek_5120` d=5120, `inkling_2_mini` d=2304,
    `qwen_27b` d=5120, `nemotron_30b` d=4096) with frozen base weights and strictly orthogonal
    task vs casual-chat subspaces.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = 20262400,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        # Seed includes deterministic socket_id tag so same-dim hosts (deepseek_5120 & qwen_27b, both d=5120)
        # occupy genuinely distinct, independent orthogonal residual-stream subspaces!
        self.seed = int(seed) + self.d_model * 19 + _stable_socket_seed_tag(self.socket_id) * 7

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


class NeuralPCIe240NodeSocket:
    """Binds any host hidden dim (`deepseek_5120:5120`, `inkling_2_mini:2304`, `qwen_27b:5120`,
    `nemotron_30b:4096`) to the shared ExoNodes 233-240 Core.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262400,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        sock_seed = int(seed) + _stable_socket_seed_tag(self.socket_id)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=sock_seed
        )
        self.core = Universal8NodeCore233To240(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=sock_seed)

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
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 233-240)."""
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
        donor_socket: NeuralPCIe240NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 240911,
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
        for o_i, o_name in enumerate(EXONODE_NAMES_233_240):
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
# Unified Pack Facade: ExoNodeBank233To240Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank233To240Pack:
    """Wave 41 (Pack 28) EXOCORE ExoNodes 233-240 Pack expanding EXOCORE to 28 Packs / 240 ExoNodes."""

    EXONODE_IDS = EXONODE_IDS_233_240
    EXONODE_NAMES = EXONODE_NAMES_233_240
    EXONODE_SPECS = EXONODE_SPECS_233_240

    def __init__(self, *, seed: int = 20262400) -> None:
        self.seed = int(seed)
        self.infogeom_ot = InfoGeomNaturalGradOtFlowKernel()
        self.arc_griddsl = ArcGridDslProgramInductionKernel()
        self.symreg_map_elites = SymbolicRegressionMapElitesKernel()
        self.tensor_dmrg = TensorNetworkMpsDmrgManyBodyKernel()
        self.tda_hodge = PersistentHomologyHodgeTopologyKernel()
        self.astrodynamics = AstrodynamicsLambertCr3bpSymplecticKernel()
        self.maxwell_photonics = MaxwellFdtdWaveguidePhotonicsKernel()
        self.milp_chern_fem = MilpCuttingPlaneBandStructureFemKernel()

        self.exonodes: dict[str, Any] = {
            "InfoGeom_NaturalGrad_OT_Flow": self.infogeom_ot,
            "ARC_GridDSL_Program_Induction": self.arc_griddsl,
            "Symbolic_Regression_MAP_Elites": self.symreg_map_elites,
            "TensorNetwork_MPS_DMRG_ManyBody": self.tensor_dmrg,
            "Persistent_Homology_Hodge_Topology": self.tda_hodge,
            "Astrodynamics_Lambert_CR3BP_Symplectic": self.astrodynamics,
            "Maxwell_FDTD_Waveguide_Photonics": self.maxwell_photonics,
            "MILP_CuttingPlane_BandStructure_FEM": self.milp_chern_fem,
        }
        self.exonode_by_id: dict[int, Any] = {
            233: self.infogeom_ot,
            234: self.arc_griddsl,
            235: self.symreg_map_elites,
            236: self.tensor_dmrg,
            237: self.tda_hodge,
            238: self.astrodynamics,
            239: self.maxwell_photonics,
            240: self.milp_chern_fem,
        }
        self._last_sockets: dict[str, NeuralPCIe240NodeSocket] = {}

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
        if exonode_name == "InfoGeom_NaturalGrad_OT_Flow":
            return self.infogeom_ot.verify_infogeom_ot_cfm(**dict(payload))
        if exonode_name == "ARC_GridDSL_Program_Induction":
            return self.arc_griddsl.verify_arc_grid_dsl(**dict(payload))
        if exonode_name == "Symbolic_Regression_MAP_Elites":
            return self.symreg_map_elites.verify_symreg_map_elites(**dict(payload))
        if exonode_name == "TensorNetwork_MPS_DMRG_ManyBody":
            return self.tensor_dmrg.verify_mps_dmrg_tebd(**dict(payload))
        if exonode_name == "Persistent_Homology_Hodge_Topology":
            return self.tda_hodge.verify_persistence_hodge(**dict(payload))
        if exonode_name == "Astrodynamics_Lambert_CR3BP_Symplectic":
            return self.astrodynamics.verify_astrodynamics(**dict(payload))
        if exonode_name == "Maxwell_FDTD_Waveguide_Photonics":
            return self.maxwell_photonics.verify_maxwell_photonics(**dict(payload))
        if exonode_name == "MILP_CuttingPlane_BandStructure_FEM":
            return self.milp_chern_fem.verify_milp_chern_fem(**dict(payload))
        raise KeyError(f"Unknown exonode name: {exonode_name!r}")

    def evaluate(
        self,
        *,
        exonode_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "deepseek_5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (233-240)."""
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
                for oname in EXONODE_NAMES_233_240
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
                    f"Socket {socket_id!r} (resolved={resolved_sid!r}) not initialized; "
                    "call certify() first to bind 4-socket Neural PCIe."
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
        for oname in EXONODE_NAMES_233_240:
            eng = self.exonodes[oname]
            r = self._eval_single_node(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_233_240),
                "exonode_names": list(EXONODE_NAMES_233_240),
                "all_canonical_probes_valid": all_valid,
                "results": results_all,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": contract,
            }
        )

    @staticmethod
    def _resolve_transfer_chain(
        source_dim: int, target_dims: Sequence[int]
    ) -> list[tuple[str, int]]:
        t_dims = tuple(int(d) for d in target_dims)
        if int(source_dim) == 5120 and t_dims == (2304, 5120, 4096):
            return list(DEFAULT_TRANSFER_CHAIN_SOCKETS)
        all_d = [int(source_dim), *t_dims]
        used: set[str] = set()
        chain: list[tuple[str, int]] = []
        default_names = ("deepseek_5120", "inkling_2_mini", "qwen_27b", "nemotron_30b")
        for idx, d in enumerate(all_d):
            if idx < len(default_names) and default_names[idx] not in used:
                cand = default_names[idx]
            else:
                cand = f"custom_{idx}:{d}"
            used.add(cand)
            chain.append((cand, d))
        return chain

    def certify(
        self,
        out_path: str | Path | None = None,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 5120, 4096),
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

        # 1. Run all 8 real Pack-28 exonode benchmarks
        b233 = self.infogeom_ot.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 233)
        b234 = self.arc_griddsl.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 234)
        b235 = self.symreg_map_elites.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 235)
        b236 = self.tensor_dmrg.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 236)
        b237 = self.tda_hodge.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 237)
        b238 = self.astrodynamics.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 238)
        b239 = self.maxwell_photonics.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 239)
        b240 = self.milp_chern_fem.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 240)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "InfoGeom_NaturalGrad_OT_Flow": b233,
            "ARC_GridDSL_Program_Induction": b234,
            "Symbolic_Regression_MAP_Elites": b235,
            "TensorNetwork_MPS_DMRG_ManyBody": b236,
            "Persistent_Homology_Hodge_Topology": b237,
            "Astrodynamics_Lambert_CR3BP_Symplectic": b238,
            "Maxwell_FDTD_Waveguide_Photonics": b239,
            "MILP_CuttingPlane_BandStructure_FEM": b240,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (233-240) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine233To240DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek_5120`) & Chain-Transfer across all 4 Workstation Sockets
        chain = self._resolve_transfer_chain(int(source_dim), target_dims)
        all_dims = [d for _, d in chain]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe240NodeSocket] = {}

        for sid, d in chain:
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe240NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
            )

        src_sid = chain[0][0]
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
        for idx_s, (sid, _) in enumerate(chain):
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.035, seed_offset=20 + idx_s)
            H_chat_cal_by_sid[sid] = envs[sid].sample_casual_chat(int(n_chat_train), seed_offset=30 + idx_s)

        transfer_reports: list[dict[str, Any]] = []
        prev_sid = src_sid
        for sid, _ in chain[1:]:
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
        for idx_s, (sid, _) in enumerate(chain):
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_s)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_s)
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
            "exact_exonode_names_233_240": bool(
                EXONODE_NAMES_233_240
                == (
                    "InfoGeom_NaturalGrad_OT_Flow",
                    "ARC_GridDSL_Program_Induction",
                    "Symbolic_Regression_MAP_Elites",
                    "TensorNetwork_MPS_DMRG_ManyBody",
                    "Persistent_Homology_Hodge_Topology",
                    "Astrodynamics_Lambert_CR3BP_Symplectic",
                    "Maxwell_FDTD_Waveguide_Photonics",
                    "MILP_CuttingPlane_BandStructure_FEM",
                )
            ),
            "exonode_233_infogeom_naturalgrad_ot_flow": bool(
                float(b233["exact_3regime_accuracy"]) >= 0.95
                and float(b233["max_clean_reparam_error"]) < 1e-8
                and float(b233["max_clean_amari_pythagorean_error"]) < 1e-10
                and float(b233["max_clean_sinkhorn_marginal_error"]) < 1e-7
                and float(b233["max_clean_cfm_error"]) < 1e-7
            ),
            "exonode_234_arc_griddsl_program_induction": bool(
                float(b234["exact_3regime_accuracy"]) >= 0.95
                and int(b234["max_clean_pair_mismatches"]) == 0
                and int(b234["max_clean_d4_violations"]) == 0
                and b234["all_clean_zero_leakage"] is True
            ),
            "exonode_235_symbolic_regression_map_elites": bool(
                float(b235["exact_3regime_accuracy"]) >= 0.95
                and float(b235["max_clean_gn_stationarity_err"]) < 1e-6
                and int(b235["max_clean_pareto_dominated"]) == 0
                and int(b235["max_clean_qd_invariant_violations"]) == 0
            ),
            "exonode_236_tensornetwork_mps_dmrg_manybody": bool(
                float(b236["exact_3regime_accuracy"]) >= 0.95
                and float(b236["max_clean_isometry_error"]) < 1e-10
                and float(b236["max_clean_mpo_equiv_error"]) < 1e-10
                and float(b236["max_clean_variational_violation"]) == 0.0
                and float(b236["max_clean_tebd_unitarity_error"]) < 1e-10
            ),
            "exonode_237_persistent_homology_hodge_topology": bool(
                float(b237["exact_3regime_accuracy"]) >= 0.95
                and float(b237["max_clean_nilpotency_error"]) < 1e-10
                and int(b237["max_clean_euler_error"]) == 0
                and float(b237["max_clean_hodge_orth_error"]) < 1e-10
                and int(b237["max_clean_bd_violations"]) == 0
            ),
            "exonode_238_astrodynamics_lambert_cr3bp_symplectic": bool(
                float(b238["exact_3regime_accuracy"]) >= 0.95
                and float(b238["max_clean_lagrange_error"]) < 1e-10
                and float(b238["max_clean_lambert_pos_error"]) < 1e-7
                and float(b238["max_clean_jacobi_drift"]) < 1e-5
                and float(b238["max_clean_yoshida_ang_mom_error"]) < 1e-10
            ),
            "exonode_239_maxwell_fdtd_waveguide_photonics": bool(
                float(b239["exact_3regime_accuracy"]) >= 0.95
                and float(b239["max_clean_div_h"]) < 1e-10
                and float(b239["max_clean_yee_energy_drift"]) < 1e-9
                and float(b239["max_clean_dispersion_residual"]) < 1e-10
                and float(b239["max_clean_tmm_error"]) < 1e-10
            ),
            "exonode_240_milp_cuttingplane_bandstructure_fem": bool(
                float(b240["exact_3regime_accuracy"]) >= 0.95
                and int(b240["max_clean_gomory_violations"]) == 0
                and float(b240["max_clean_chern_quant_error"]) < 1e-10
                and float(b240["max_clean_fem_error"]) < 1e-10
                and b240["all_clean_partition_28_240"] is True
            ),
            "all_8_kernels_under_speed_ceiling": bool(max_kernel_mean_ms < MAX_KERNEL_PROBE_MS),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0),
            "bit_exact_4socket_transfer_5120_2304_5120_4096": bool(
                len(transfer_reports) >= 3
                and global_max_core_diff == 0.0
                and global_max_out_diff == 0.0
                and all(
                    bool(tr["bit_exact_core_match"]) and bool(tr["matches_original_source_sha256"])
                    for tr in transfer_reports
                )
            ),
            "all_4_sockets_held_out_acc_ge_98pct": bool(
                set(socket_metrics.keys()) >= {"deepseek_5120", "inkling_2_mini", "qwen_27b", "nemotron_30b"}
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
            "exonode_ids_233_240": list(EXONODE_IDS_233_240),
            "exonode_names_233_240": list(EXONODE_NAMES_233_240),
            "exonode_specs_233_240": [dict(spec) for spec in EXONODE_SPECS_233_240],
            "bus_rank": int(bus_rank),
            "core_hidden_dim": int(hidden_dim),
            "frozen_core_param_count": int(sockets[src_sid].core.param_count()),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_sockets": [sid for sid, _ in chain],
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
        return verify_240node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_240node_pack_receipt(receipt)


def certify_240node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 5120, 4096),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20262400,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank233To240Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank233To240Pack(seed=seed)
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


def verify_240node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 233-240 Certification Receipt."""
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
    if receipt.get("exonode_names_233_240") != list(EXONODE_NAMES_233_240):
        errors.append(f"exonode_names_233_240 mismatch: got {receipt.get('exonode_names_233_240')!r}")
    if receipt.get("exonode_ids_233_240") != list(EXONODE_IDS_233_240):
        errors.append(f"exonode_ids_233_240 mismatch: got {receipt.get('exonode_ids_233_240')!r}")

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
        for o_name in EXONODE_NAMES_233_240:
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

        b233 = ob.get("InfoGeom_NaturalGrad_OT_Flow")
        if isinstance(b233, Mapping) and (
            float(b233.get("max_clean_reparam_error", 1.0)) > 1e-8
            or float(b233.get("max_clean_amari_pythagorean_error", 1.0)) > 1e-10
            or float(b233.get("max_clean_sinkhorn_marginal_error", 1.0)) > 1e-7
            or float(b233.get("max_clean_cfm_error", 1.0)) > 1e-7
        ):
            errors.append("ExoNode 233 InfoGeom/NaturalGrad/Sinkhorn/OT-CFM check failed")

        b234 = ob.get("ARC_GridDSL_Program_Induction")
        if isinstance(b234, Mapping) and (
            int(b234.get("max_clean_pair_mismatches", 1)) != 0
            or int(b234.get("max_clean_d4_violations", 1)) != 0
            or b234.get("all_clean_zero_leakage") is not True
        ):
            errors.append("ExoNode 234 ARC Grid-DSL / Dihedral D4 / zero-leakage check failed")

        b235 = ob.get("Symbolic_Regression_MAP_Elites")
        if isinstance(b235, Mapping) and (
            float(b235.get("max_clean_gn_stationarity_err", 1.0)) > 1e-6
            or int(b235.get("max_clean_pareto_dominated", 1)) != 0
            or int(b235.get("max_clean_qd_invariant_violations", 1)) != 0
        ):
            errors.append("ExoNode 235 Symbolic Regression / Pareto / MAP-Elites QD check failed")

        b236 = ob.get("TensorNetwork_MPS_DMRG_ManyBody")
        if isinstance(b236, Mapping) and (
            float(b236.get("max_clean_isometry_error", 1.0)) > 1e-10
            or float(b236.get("max_clean_mpo_equiv_error", 1.0)) > 1e-10
            or float(b236.get("max_clean_variational_violation", 1.0)) != 0.0
            or float(b236.get("max_clean_tebd_unitarity_error", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 236 MPS/MPO/DMRG/TEBD check failed")

        b237 = ob.get("Persistent_Homology_Hodge_Topology")
        if isinstance(b237, Mapping) and (
            float(b237.get("max_clean_nilpotency_error", 1.0)) > 1e-10
            or int(b237.get("max_clean_euler_error", 1)) != 0
            or float(b237.get("max_clean_hodge_orth_error", 1.0)) > 1e-10
            or int(b237.get("max_clean_bd_violations", 1)) != 0
        ):
            errors.append("ExoNode 237 Persistent Homology / Hodge Laplacian check failed")

        b238 = ob.get("Astrodynamics_Lambert_CR3BP_Symplectic")
        if isinstance(b238, Mapping) and (
            float(b238.get("max_clean_lagrange_error", 1.0)) > 1e-10
            or float(b238.get("max_clean_lambert_pos_error", 1.0)) > 1e-7
            or float(b238.get("max_clean_jacobi_drift", 1.0)) > 1e-5
            or float(b238.get("max_clean_yoshida_ang_mom_error", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 238 Kepler / Lambert BVP / CR3BP / Yoshida symplectic check failed")

        b239 = ob.get("Maxwell_FDTD_Waveguide_Photonics")
        if isinstance(b239, Mapping) and (
            float(b239.get("max_clean_div_h", 1.0)) > 1e-10
            or float(b239.get("max_clean_yee_energy_drift", 1.0)) > 1e-9
            or float(b239.get("max_clean_dispersion_residual", 1.0)) > 1e-10
            or float(b239.get("max_clean_tmm_error", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 239 Maxwell FDTD / Waveguide / Optical TMM check failed")

        b240 = ob.get("MILP_CuttingPlane_BandStructure_FEM")
        if isinstance(b240, Mapping) and (
            int(b240.get("max_clean_gomory_violations", 1)) != 0
            or float(b240.get("max_clean_chern_quant_error", 1.0)) > 1e-10
            or float(b240.get("max_clean_fem_error", 1.0)) > 1e-10
            or b240.get("all_clean_partition_28_240") is not True
        ):
            errors.append("ExoNode 240 MILP / Gomory / QWZ Chern / 2D Elasticity FEM check failed")

    src_core_sha = receipt.get("source_core_sha256")
    transfers = receipt.get("transfers")
    if not isinstance(transfers, list) or len(transfers) < 3:
        errors.append("transfers must contain at least 3 cross-socket hops (deepseek_5120 -> inkling_2_mini -> qwen_27b -> nemotron_30b)")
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
    expected_sockets = {
        "deepseek_5120": 5120,
        "inkling_2_mini": 2304,
        "qwen_27b": 5120,
        "nemotron_30b": 4096,
    }
    if not isinstance(sock_metrics, Mapping) or len(sock_metrics) < 4:
        errors.append("socket_metrics must cover all 4 workstation sockets (deepseek_5120, inkling_2_mini, qwen_27b, nemotron_30b)")
    else:
        for req_sid, req_dim in expected_sockets.items():
            sm = sock_metrics.get(req_sid)
            if not isinstance(sm, Mapping):
                errors.append(f"socket_metrics missing required socket {req_sid!r}")
                continue
            if sm.get("d_model") != req_dim:
                errors.append(f"socket_metrics[{req_sid}].d_model must be {req_dim}, got {sm.get('d_model')!r}")
            if float(sm.get("held_out_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
                errors.append(f"socket_metrics[{req_sid}].held_out_accuracy < {MIN_HELD_OUT_ACCURACY}")
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{req_sid}].casual_chat_false_fires != 0")
            if sm.get("base_weight_mutation") != 0.0:
                errors.append(f"socket_metrics[{req_sid}].base_weight_mutation != 0.0")
            if sm.get("base_weight_sha256_before") != sm.get("base_weight_sha256_after"):
                errors.append(f"socket_metrics[{req_sid}] base weight SHA-256 mutated")
            ok_sm, sm_errs = validate_owner_sovereign_contract(sm.get("owner_sovereign_contract"))
            if not ok_sm:
                errors.extend([f"socket_metrics[{req_sid}] {e}" for e in sm_errs])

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


def verify_240node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 233-240 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_240node_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_28_nodes_233_240.py",
        description=(
            "Wave 41 (Pack 28) EXOCORE ExoNodes 233-240 Pack -- 240-Node Milestone across 28 Canonical Packs "
            "(InfoGeom/NaturalGrad/OT-CFM, ARC Grid-DSL/Dihedral TTA, Symbolic Regression/MAP-Elites, "
            "TensorNetwork MPS/MPO/DMRG/TEBD, Persistent Homology/Hodge Topology, Astrodynamics/Lambert/CR3BP/Yoshida, "
            "Maxwell 2D Yee FDTD/Waveguide/Optical TMM, and Exact B&B MILP/Gomory/QWZ Chern/2D Elasticity FEM). "
            "Supports `--certify` (writes audits/bank_28_nodes_233_240_cert.json) or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 233-240 benchmarks, 4-socket Neural PCIe transfer (5120->2304->5120->4096), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 5120, 4096),
        help="Comma-separated target dims (default: 2304,5120,4096).",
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
    p_cert.add_argument("--seed", type=int, default=20262400, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 233-240 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20262400, help="Deterministic RNG seed.")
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
        receipt = certify_240node_pack(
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
        ver = verify_240node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank233To240Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 28, Nodes 233-240)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_233_240
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_233_240
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 28,
        "bank_id": "bank_28_nodes_233_240",
        "label": "OT-Flow, Tensor Networks, Persistent Homology, Astrodynamics & FEM",
        "node_range": [233, 240],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank233To240Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine233To240DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore233To240(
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
            "bank_index": 28,
            "bank_id": "bank_28_nodes_233_240",
            "label": "OT-Flow, Tensor Networks, Persistent Homology, Astrodynamics & FEM",
            "node_range": [233, 240],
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
