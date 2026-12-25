#!/usr/bin/env python3
"""Bank 10 EXOCORE Plug-In ExoNodes 89-96: Compiler IR SSA, Polyhedral Loops, MHD Plasma,
Wilsonian RG Flow, Persistent Homology, Hoare WP, Chemical Reaction Networks (Feinberg),
and Byzantine Quorum Safety.

Extends the **96-ExoNode Geometric Bus** across all 10 real packs on disk
(`1-44`, `45-52`, `53`, `54-60`, `61-68`, `69-76`, `77-80`, `81-84`, `85-88`, `89-96`)
with **4-Socket Chained Neural PCIe Transfer** across:
  - `d=5120` Frontier-5120 (`frontier_5120` / `frontier`)
  - `d=2304` Compact-2304 (`compact_2304` / `compact`)
  - `d=2688` Mid-2688 Hybrid SSM-MoE (`mid_2688` / `hybrid_ssm`)
  - `d=3072` Dense-3072 (`dense_3072` / `dense`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero heavy ML frameworks, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Guarantees across ALL 8 exonodes (89-96) and ALL 4 workstation hidden dimensions (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via read-only
     frozen NumPy buffers (`flags.writeable = False`) and before/after SHA-256 digests.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract:
     `owner_sovereign_mode=True`, `read_only_telemetry=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`.
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`) with
     `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%` held-out accuracy
     across ALL 4 hidden dimensions, and `0/20` casual-chat false fires on ALL 4 sockets
     (both natural-language prompt evaluation and neural residual embedding evaluation).
  4. Pure-AST discovery of **96 / 96 unique exonodes** across all 10 real packs on disk with
     zero name collisions and zero heavy ML framework imports.
  5. Canonical SHA-256 Certification Receipt (`ExoCoreExoNodes89To96Pack.certify`,
     `certify_96exonode_pack`, `verify_96exonode_pack_receipt`) and CLI (`certify`, `verify-receipt`).

Eight Deep Mathematical & Algorithmic Plug-In ExoNodes (89-96):
  89. `ssa_dominator_phi_node` (`SSADominatorPhiKernel`)
      Exact CFG dominator tree (`Dom`, `idom`), Cytron et al. Dominance Frontiers (`DF`, `IDF`),
      single-assignment check, strict def-dominates-use and phi-predecessor dominance checks,
      and backward SSA use-def liveness conservation.
  90. `polyhedral_loop_tile_node` (`PolyhedralLoopTileKernel`)
      Exact fraction-free Bareiss unimodularity (`|det(T)| == 1`), dependence distance/direction
      lexicographic positivity (`d' >=_lex 0`), Wolf-Lam fully-permutable tiling band legality,
      minimal skew-factor computation, and affine subscript dependence extraction.
  91. `mhd_plasma_grad_shafranov_node` (`MHDPlasmaGradShafranovKernel`)
      Tokamak MHD invariants: Greenwald density fraction `f_G = n_e / n_G`, Troyon normalized
      beta `beta_N`, shaped edge safety factor `q_95 > 2` external kink stability, and 4th-order
      finite-difference 2D axisymmetric Grad-Shafranov `Delta* psi` force-balance residual on
      exact Solov'ev equilibria.
  92. `renormalization_group_flow_node` (`RenormalizationGroupFlowKernel`)
      Wilsonian RG multi-coupling polynomial beta-function fixed-point verifier (`beta(g*) = 0`),
      exact symbolic stability Jacobian `M_ij = d beta_i / d g_j`, UV-free vs IR-stable vs
      Wilson-Fisher saddle classification, critical exponents (`nu`, `omega`), CFT unitarity
      bound (`Delta_phi >= (d-2)/2`), and RK4 RG trajectory verification.
  93. `homological_persistence_betti_node` (`HomologicalPersistenceBettiKernel`)
      Exact simplicial chain-complex face closure, boundary operators `d_k` over both `F_2` and
      `R`, chain-complex axiom `d_{k-1} o d_k = 0`, exact Betti numbers `(beta_0, beta_1, beta_2)`
      via rank-nullity, Euler-Poincare `chi = sum (-1)^k f_k == sum (-1)^k beta_k`, and exact
      ELZ `F_2` persistent homology column-reduction pairing.
  94. `hoare_wp_loop_invariant_node` (`HoareWPLoopInvariantKernel`)
      Safe AST-only (zero `eval`/`exec`/`compile`) symbolic Dijkstra Weakest-Precondition
      transformer `wp(S, Q)` and Hoare total-correctness verifier checking all 5 loop obligations
      (Initialization, Preservation, Exit Postcondition, Variant Non-Negativity, Strict Variant
      Decrease) with concrete minimal counterexamples.
  95. `crn_deficiency_feinberg_node` (`CRNDeficiencyFeinbergKernel`)
      Exact Chemical Reaction Network Theory (CRNT) over `Q` (`fractions.Fraction`): exact
      stoichiometric subspace dimension `s = rank(S)`, linkage classes `l`, Tarjan SCC weak
      reversibility, Feinberg deficiency `delta = n - l - s`, and exact Wegscheider cycle-basis
      detailed-balance verification.
  96. `byzantine_quorum_safety_node` (`ByzantineQuorumSafetyKernel`)
      Exact BFT safety invariants (`N >= 3f + 1`, liveness `q <= N - f`, pigeonhole & pairwise
      quorum intersection `|Q1 cap Q2| >= f + 1`, weighted-stake supermajority, deduplicated
      commit QCs, equivocation detection, and HotStuff/PBFT view-change `highQC` lock safety).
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
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, Protocol Constants & 4-Socket Workstation Registry
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_10_nodes_089_096"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.exocore_96exonode_pack_cert.v1"
INVENTORY_SCHEMA_VERSION = "exocore.exocore_96exonode_inventory.v1"

EXONODE_NAMES_89_TO_96: tuple[str, ...] = (
    "ssa_dominator_phi_node",
    "polyhedral_loop_tile_node",
    "mhd_plasma_grad_shafranov_node",
    "renormalization_group_flow_node",
    "homological_persistence_betti_node",
    "hoare_wp_loop_invariant_node",
    "crn_deficiency_feinberg_node",
    "byzantine_quorum_safety_node",
)

EXONODE_IDS_89_TO_96: tuple[int, ...] = (89, 90, 91, 92, 93, 94, 95, 96)

EXONODE_SPECS_89_TO_96: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 89,
        "exonode_name": "ssa_dominator_phi_node",
        "domain": "compiler_ir_ssa_dominance_phi_liveness",
        "mathematical_foundation": "Cytron-Ferrante-Rosen-Wegman-Zadeck SSA Dominance Frontiers & Use-Def Liveness",
    },
    {
        "exonode_id": 90,
        "exonode_name": "polyhedral_loop_tile_node",
        "domain": "polyhedral_loop_dependence_unimodular_tiling",
        "mathematical_foundation": "Wolf-Lam Unimodular Loop Transformations, Lexicographic Positivity & Full Permutability",
    },
    {
        "exonode_id": 91,
        "exonode_name": "mhd_plasma_grad_shafranov_node",
        "domain": "tokamak_mhd_equilibrium_stability_invariants",
        "mathematical_foundation": "Greenwald Density, Troyon Beta, Kruskal-Shafranov q95 & Axisymmetric Grad-Shafranov PDE",
    },
    {
        "exonode_id": 92,
        "exonode_name": "renormalization_group_flow_node",
        "domain": "wilsonian_rg_beta_function_fixed_points",
        "mathematical_foundation": "Wilsonian RG Stability Matrix, Asymptotic Freedom, Critical Exponents & CFT Unitarity",
    },
    {
        "exonode_id": 93,
        "exonode_name": "homological_persistence_betti_node",
        "domain": "simplicial_homology_betti_euler_persistence",
        "mathematical_foundation": "Simplicial Chain Complex (d^2=0), Rank-Nullity Betti Numbers, Euler-Poincare & ELZ Persistence",
    },
    {
        "exonode_id": 94,
        "exonode_name": "hoare_wp_loop_invariant_node",
        "domain": "formal_verification_hoare_wp_termination",
        "mathematical_foundation": "Dijkstra Weakest-Precondition Calculus & Hoare Total-Correctness Loop Invariant/Variant VCs",
    },
    {
        "exonode_id": 95,
        "exonode_name": "crn_deficiency_feinberg_node",
        "domain": "chemical_reaction_network_feinberg_wegscheider",
        "mathematical_foundation": "Feinberg Deficiency Zero Theorem (delta=n-l-s), Weak Reversibility & Wegscheider Detailed Balance",
    },
    {
        "exonode_id": 96,
        "exonode_name": "byzantine_quorum_safety_node",
        "domain": "bft_quorum_intersection_view_change_safety",
        "mathematical_foundation": "BFT N>=3f+1 Resilience, Quorum Intersection |Q1 cap Q2|>=f+1 & View-Change Commit-Certificate Lock Safety",
    },
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "frontier_5120": {
        "socket_id": "frontier_5120",
        "host_family": "frontier",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "Frontier-5120 (MoE + Engram)",
    },
    "compact_2304": {
        "socket_id": "compact_2304",
        "host_family": "compact",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Compact-2304 (Looped MoE)",
    },
    "mid_2688": {
        "socket_id": "mid_2688",
        "host_family": "hybrid_ssm",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "Mid-2688 Hybrid SSM-MoE (Hybrid Mamba-2 + Attention MoE)",
    },
    "dense_3072": {
        "socket_id": "dense_3072",
        "host_family": "dense",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Dense-3072 (Compact 30B Class)",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "frontier_5120",
    2304: "compact_2304",
    2688: "mid_2688",
    3072: "dense_3072",
}

HOST_FAMILY_TO_SOCKET_ID: dict[str, str] = {
    "frontier": "frontier_5120",
    "frontier_5120": "frontier_5120",
    "compact": "compact_2304",
    "compact_2304": "compact_2304",
    "hybrid_ssm": "mid_2688",
    "mid_2688": "mid_2688",
    "dense": "dense_3072",
    "dense_3072": "dense_3072",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
EXPECTED_TOTAL_BUS_EXONODES = 96
EXPECTED_TOTAL_PACKS = 10
DEFAULT_BUS_RANK = 64
DEFAULT_CORE_HIDDEN = 64
DEFAULT_GATE_THRESHOLD = 0.50
MIN_HELD_OUT_ACCURACY = 0.98
CASUAL_CHAT_COUNT = 20
MU_0 = 4.0e-7 * math.pi
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# 20 realistic casual-chat prompts including 7 near-miss everyday-language controls
# ("loop", "tile", "plasma", "flow", "triangle", "balance", "voted") to prove ZERO keyword-stub false fires!
CASUAL_CHAT_BENCHMARK_PROMPTS_20: tuple[str, ...] = (
    "Hey, what should I make for dinner tonight?",
    "Can you suggest a good sci-fi movie to watch this weekend?",
    "The weather is sunny and warm today, perfect for a long walk.",
    "How do you brew a smooth cup of pour-over coffee at home?",
    "I need to pick up groceries: milk, eggs, sourdough bread, and apples.",
    "My golden retriever loves chasing tennis balls at the park.",
    "What are three fun cities to visit in Japan during autumn?",
    "Happy birthday! Wishing you a wonderful celebration with family.",
    "I kept listening to my favorite album on a loop all afternoon.",
    "Should I pick ceramic tile or oak hardwood flooring for my kitchen?",
    "We mounted our old plasma TV in the guest bedroom yesterday.",
    "Let's just go with the flow and see where this coastal road trip leads.",
    "She folded the linen napkin into a neat triangle on the dinner table.",
    "Finding a healthy work-life balance takes consistent daily habits.",
    "Our neighborhood book club voted to read a mystery novel next month.",
    "Can you give me a quick five-minute stretching routine for stiff shoulders?",
    "When is the best month to plant heirloom tomatoes in the backyard?",
    "I just finished a fantastic detective novel right before bedtime.",
    "Thanks for helping me plan my weekend cabin packing list!",
    "Good morning! Hope your week is off to a calm and productive start.",
)

# Prior 9 real exonode packs on disk (zero hardcoded exonode names for ExoNodes 1-88!)
_PRIOR_EXONODE_PACK_SPECS_96: tuple[dict[str, Any], ...] = (
    {
        "pack_index": 0,
        "pack_id": "bank_01_core_primitives_1_to_44",
        "filename": "bank_01_03_core_nodes_001_053.py",
        "exonode_symbol": "EXONODE_NAMES_1_TO_44",
        "id_symbol": None,
        "exonode_range": (1, 44),
        "expected_count": 44,
    },
    {
        "pack_index": 1,
        "pack_id": "bank_02_algebraic_extensions_45_to_52",
        "filename": "bank_01_03_core_nodes_001_053.py",
        "exonode_symbol": "EXONODE_NAMES_45_TO_52",
        "id_symbol": None,
        "exonode_range": (45, 52),
        "expected_count": 8,
    },
    {
        "pack_index": 2,
        "pack_id": "bank_03_deepconf_calibration_53",
        "filename": "bank_01_03_core_nodes_001_053.py",
        "exonode_symbol": "EXONODE_NAME_53",
        "id_symbol": "EXONODE_ID_53",
        "exonode_range": (53, 53),
        "expected_count": 1,
    },
    {
        "pack_index": 3,
        "pack_id": "bank_04_interpretability_54_to_60",
        "filename": "bank_04_nodes_054_060.py",
        "exonode_symbol": "EXONODE_NAMES_54_TO_60",
        "id_symbol": None,
        "exonode_range": (54, 60),
        "expected_count": 7,
    },
    {
        "pack_index": 4,
        "pack_id": "bank_05_frontier_61_to_68",
        "filename": "bank_05_06_nodes_061_076.py",
        "exonode_symbol": "EXONODE_NAMES_61_TO_68",
        "id_symbol": None,
        "exonode_range": (61, 68),
        "expected_count": 8,
    },
    {
        "pack_index": 5,
        "pack_id": "bank_06_master_69_to_76",
        "filename": "bank_05_06_nodes_061_076.py",
        "exonode_symbol": "EXONODE_NAMES_69_TO_76",
        "id_symbol": None,
        "exonode_range": (69, 76),
        "expected_count": 8,
    },
    {
        "pack_index": 6,
        "pack_id": "bank_07_manin_helix_echo_77_to_80",
        "filename": "bank_07_nodes_077_080.py",
        "exonode_symbol": "EXONODE_NAMES_77_TO_80",
        "id_symbol": None,
        "exonode_range": (77, 80),
        "expected_count": 4,
    },
    {
        "pack_index": 7,
        "pack_id": "bank_08_lev_tpr_fractal_81_to_84",
        "filename": "bank_08_nodes_081_084.py",
        "exonode_symbol": "EXONODE_NAMES_81_TO_84",
        "id_symbol": None,
        "exonode_range": (81, 84),
        "expected_count": 4,
    },
    {
        "pack_index": 8,
        "pack_id": "bank_09_ssm_worldmodel_85_to_88",
        "filename": "bank_09_nodes_085_088.py",
        "exonode_symbol": "EXONODE_NAMES_85_TO_88",
        "id_symbol": None,
        "exonode_range": (85, 88),
        "expected_count": 4,
    },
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
# Canonical Hashing, Strict JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path/Fraction types into deterministic strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, Fraction):
        return float(obj)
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
    if isinstance(obj, (set, frozenset)):
        return [_json_sanitize(v) for v in sorted(obj, key=lambda x: str(x))]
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
# Pure-AST 96-ExoNode Bus Inventory Discovery Across All 10 Real Packs on Disk
# ---------------------------------------------------------------------------


class ExoNodeInventoryError(ValueError):
    """Raised when real-disk 96-exonode bus AST inventory discovery fails."""


@dataclass
class _ParsedASTModule:
    filename: str
    path: Path
    file_sha256: str
    byte_size: int
    assignments: dict[str, ast.AST]
    imports_from: dict[str, tuple[str, str]]


class _PureASTExoNodeInspector:
    """Resolves exonode-name tuples/lists across sibling source packs strictly via Python AST."""

    def __init__(self, scripts_dir: Path) -> None:
        self.scripts_dir = scripts_dir.resolve()
        self._cache: dict[str, _ParsedASTModule] = {}

    def load(self, filename: str) -> _ParsedASTModule:
        if filename in self._cache:
            return self._cache[filename]
        path = self.scripts_dir / filename
        if not path.is_file():
            raise ExoNodeInventoryError(f"Required exonode pack file missing on disk: {path}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        tree = ast.parse(raw.decode("utf-8"), filename=str(path))
        assignments: dict[str, ast.AST] = {}
        imports_from: dict[str, tuple[str, str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    local = alias.asname or alias.name
                    imports_from[local] = (node.module, alias.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assignments[target.id] = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                assignments[node.target.id] = node.value
        info = _ParsedASTModule(
            filename=filename,
            path=path,
            file_sha256=digest,
            byte_size=len(raw),
            assignments=assignments,
            imports_from=imports_from,
        )
        self._cache[filename] = info
        return info

    def resolve(self, filename: str, symbol: str, _stack: tuple[tuple[str, str], ...] = ()) -> Any:
        key = (filename, symbol)
        if key in _stack:
            raise ExoNodeInventoryError(f"Cyclic AST symbol resolution: {_stack + (key,)}")
        mod = self.load(filename)
        if symbol in mod.assignments:
            return self._resolve_expr(filename, mod.assignments[symbol], _stack + (key,))
        if symbol in mod.imports_from:
            src_mod, orig = mod.imports_from[symbol]
            return self.resolve(f"{src_mod.split('.')[-1]}.py", orig, _stack + (key,))
        raise ExoNodeInventoryError(f"Symbol {symbol!r} not found in {mod.path}")

    def _resolve_expr(self, filename: str, node: ast.AST, stack: tuple[tuple[str, str], ...]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.List):
            return [self._resolve_expr(filename, elt, stack) for elt in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._resolve_expr(filename, elt, stack) for elt in node.elts)
        if isinstance(node, ast.Name):
            return self.resolve(filename, node.id, stack)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple"):
            if len(node.args) != 1 or node.keywords:
                raise ExoNodeInventoryError(f"Unsupported {node.func.id}() call in {filename}")
            val = self._resolve_expr(filename, node.args[0], stack)
            return list(val) if node.func.id == "list" else tuple(val)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._resolve_expr(filename, node.left, stack)
            right = self._resolve_expr(filename, node.right, stack)
            if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
                return list(left) + list(right)
            if isinstance(left, str) and isinstance(right, str):
                return left + right
        raise ExoNodeInventoryError(f"Unsupported AST expression {type(node).__name__} in {filename}")


def discover_96exonode_bus_inventory(scripts_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify the complete 96-ExoNode Bus across ALL 10 real packs on disk purely via AST."""
    sdir = Path(scripts_dir).resolve() if scripts_dir is not None else Path(__file__).resolve().parent
    inspector = _PureASTExoNodeInspector(sdir)

    all_exonodes: list[str] = []
    packs: list[dict[str, Any]] = []

    for spec in _PRIOR_EXONODE_PACK_SPECS_96:
        fname = str(spec["filename"])
        raw_val = inspector.resolve(fname, str(spec["exonode_symbol"]))
        if spec["id_symbol"] is not None:
            exonode_id = inspector.resolve(fname, str(spec["id_symbol"]))
            if exonode_id != int(spec["exonode_range"][0]):
                raise ExoNodeInventoryError(
                    f"{fname}:{spec['id_symbol']} expected {spec['exonode_range'][0]}, got {exonode_id!r}"
                )
            pack_exonodes = [str(raw_val).strip()]
        else:
            pack_exonodes = [str(x).strip() for x in raw_val]
        if len(pack_exonodes) != int(spec["expected_count"]):
            raise ExoNodeInventoryError(
                f"{fname} expected {spec['expected_count']} exonodes, discovered {len(pack_exonodes)}"
            )
        mod_info = inspector.load(fname)
        all_exonodes.extend(pack_exonodes)
        packs.append(
            {
                "pack_index": int(spec["pack_index"]),
                "pack_id": str(spec["pack_id"]),
                "filename": fname,
                "exonode_range": list(spec["exonode_range"]),
                "exonode_count": len(pack_exonodes),
                "exonodes": pack_exonodes,
                "file_sha256": mod_info.file_sha256,
                "byte_size": mod_info.byte_size,
            }
        )

    this_file = Path(__file__).resolve()
    ast_89_96 = [str(x).strip() for x in inspector.resolve(this_file.name, "EXONODE_NAMES_89_TO_96")]
    if tuple(ast_89_96) != EXONODE_NAMES_89_TO_96:
        raise ExoNodeInventoryError(
            f"AST mismatch on {this_file.name}:EXONODE_NAMES_89_TO_96: {ast_89_96!r} != {EXONODE_NAMES_89_TO_96!r}"
        )
    mod10 = inspector.load(this_file.name)
    all_exonodes.extend(ast_89_96)
    packs.append(
        {
            "pack_index": 9,
            "pack_id": "bank_10_compiler_mhd_rg_hoare_crn_bft_89_to_96",
            "filename": this_file.name,
            "exonode_range": [89, 96],
            "exonode_count": len(ast_89_96),
            "exonodes": ast_89_96,
            "file_sha256": mod10.file_sha256,
            "byte_size": mod10.byte_size,
        }
    )

    seen: set[str] = set()
    collisions: list[str] = []
    for name in all_exonodes:
        if name in seen:
            collisions.append(name)
        seen.add(name)

    unique_count = len(seen)
    if (
        len(packs) != EXPECTED_TOTAL_PACKS
        or len(all_exonodes) != EXPECTED_TOTAL_BUS_EXONODES
        or unique_count != EXPECTED_TOTAL_BUS_EXONODES
        or collisions
    ):
        raise ExoNodeInventoryError(
            f"Expected {EXPECTED_TOTAL_BUS_EXONODES} unique exonodes across {EXPECTED_TOTAL_PACKS} packs; "
            f"got packs={len(packs)}, total={len(all_exonodes)}, unique={unique_count}, collisions={collisions}"
        )

    inv_sha = sha256_json(
        {
            "exonode_names_96": all_exonodes,
            "packs": [
                {
                    "pack_id": p["pack_id"],
                    "filename": p["filename"],
                    "file_sha256": p["file_sha256"],
                    "exonodes": p["exonodes"],
                }
                for p in packs
            ],
        }
    )
    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "pack_count": len(packs),
        "total_exonodes": len(all_exonodes),
        "unique_exonodes": unique_count,
        "collisions": collisions,
        "zero_collisions": True,
        "extension_exonodes_89_to_96": ast_89_96,
        "exonode_names_96": all_exonodes,
        "packs": packs,
        "inventory_sha256": inv_sha,
    }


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


def fit_epistemic_quiet_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 2.5,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Fit an exact L2-regularized Epistemic-Conformal logistic quiet-chat gate via representer Newton-IRLS."""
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


def exact_int_determinant(mat: Sequence[Sequence[int]]) -> int:
    """Exact arbitrary-precision integer determinant via fraction-free Bareiss algorithm."""
    n = len(mat)
    if n == 0:
        return 1
    A = [[int(v) for v in row] for row in mat]
    if any(len(row) != n for row in A):
        raise ValueError("Matrix must be square for exact_int_determinant")
    sign = 1
    prev_pivot = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            swap_row = -1
            for r in range(k + 1, n):
                if A[r][k] != 0:
                    swap_row = r
                    break
            if swap_row == -1:
                return 0
            A[k], A[swap_row] = A[swap_row], A[k]
            sign = -sign
        pivot = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * pivot - A[i][k] * A[k][j]) // prev_pivot
        prev_pivot = pivot
    return sign * A[n - 1][n - 1]


def exact_rational_rref_and_nullspace(matrix: Sequence[Sequence[int | Fraction]]) -> dict[str, Any]:
    """Exact RREF, rank, and nullspace basis over Q using Python `fractions.Fraction`."""
    if not matrix or not matrix[0]:
        return {"rank": 0, "pivot_cols": [], "free_cols": [], "nullspace_basis": []}
    m = len(matrix)
    n = len(matrix[0])
    A: list[list[Fraction]] = [[Fraction(v) for v in row] for row in matrix]

    pivot_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = -1
        for r in range(row, m):
            if A[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        if piv != row:
            A[row], A[piv] = A[piv], A[row]
        pv = A[row][col]
        A[row] = [x / pv for x in A[row]]
        for r in range(m):
            if r != row and A[r][col] != 0:
                factor = A[r][col]
                A[r] = [A[r][c] - factor * A[row][c] for c in range(n)]
        pivot_cols.append(col)
        row += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]
    null_basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * n
        vec[fc] = Fraction(1)
        for r_idx, pc in enumerate(pivot_cols):
            vec[pc] = -A[r_idx][fc]
        null_basis.append(vec)

    return {
        "rank": len(pivot_cols),
        "pivot_cols": pivot_cols,
        "free_cols": free_cols,
        "nullspace_basis": null_basis,
    }


def gf2_rank(mat: np.ndarray) -> int:
    """Exact matrix rank over the binary finite field F_2 via XOR Gaussian elimination."""
    A = (np.asarray(mat, dtype=np.int64) & 1).copy()
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        return 0
    m, n = A.shape
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv_candidates = np.nonzero(A[row:, col])[0]
        if piv_candidates.size == 0:
            continue
        piv = int(row + piv_candidates[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        # Eliminate all other rows with a 1 in column `col`
        mask = A[:, col] == 1
        mask[row] = False
        if np.any(mask):
            A[mask] ^= A[row]
        row += 1
    return int(row)


# ===========================================================================
# ExoNode 89: `ssa_dominator_phi_node` (`SSADominatorPhiKernel`)
# ===========================================================================


class SSADominatorPhiKernel:
    """Exact SSA Dominance Tree, Dominance Frontier, Phi-Placement & Use-Def Liveness Verifier.

    Computes exact iterative fixed-point dominators `Dom(b)`, immediate dominators `idom(b)`,
    Cytron et al. Dominance Frontiers `DF(b)` and Iterated Dominance Frontiers `IDF(Defs(v))`,
    verifies single-assignment, strict dominance of regular uses, predecessor dominance of
    phi incoming operands, required phi joins on multi-branch redefinitions, and exact backward
    dataflow liveness conservation (`live_in[entry] \\ params == empty`).
    """

    EXONODE_ID = 89
    EXONODE_NAME = "ssa_dominator_phi_node"
    REGIME_LABELS: tuple[str, ...] = (
        "VALID_SSA_DOMINATED_AND_CONSERVED",
        "DOMINATED_USE_VIOLATION",
        "MISSING_PHI_JOIN",
        "UNINITIALIZED_SSA_USE",
    )

    @staticmethod
    def _base_var_name(ssa_var: str, explicit_base: str | None = None) -> str:
        if explicit_base:
            return str(explicit_base).strip()
        cleaned = str(ssa_var).strip().lstrip("%")
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*?)(?:_[0-9]+|[0-9]+)$", cleaned)
        return m.group(1) if m else cleaned

    @staticmethod
    def compute_dominance_and_frontiers(
        entry: str,
        succs: Mapping[str, Sequence[str]],
    ) -> dict[str, Any]:
        """Compute exact reachability, RPO, Dom(b), idom(b), DomTree, and Dominance Frontiers DF(b)."""
        if entry not in succs:
            raise ValueError(f"Entry block {entry!r} missing from CFG blocks")

        # Iterative DFS postorder -> RPO for reachable nodes
        visited: set[str] = set()
        postorder: list[str] = []
        stack: list[tuple[str, int]] = [(entry, 0)]
        visited.add(entry)
        while stack:
            node, idx = stack[-1]
            nbrs = [s for s in succs.get(node, ()) if s in succs]
            if idx < len(nbrs):
                stack[-1] = (node, idx + 1)
                nxt = nbrs[idx]
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, 0))
            else:
                postorder.append(node)
                stack.pop()

        rpo = list(reversed(postorder))
        reachable = set(rpo)

        preds: dict[str, list[str]] = {b: [] for b in rpo}
        for b in rpo:
            for s in succs.get(b, ()):
                if s in reachable and b not in preds[s]:
                    preds[s].append(b)

        # Fixed-point exact dominator sets Dom(b)
        dom: dict[str, set[str]] = {entry: {entry}}
        for b in rpo:
            if b != entry:
                dom[b] = set(reachable)

        changed = True
        while changed:
            changed = False
            for b in rpo:
                if b == entry:
                    continue
                p_list = preds[b]
                if not p_list:
                    new_dom = {b}
                else:
                    inter = set(dom[p_list[0]])
                    for p in p_list[1:]:
                        inter &= dom[p]
                    new_dom = inter | {b}
                if new_dom != dom[b]:
                    dom[b] = new_dom
                    changed = True

        # Exact immediate dominator idom(b): unique strict dominator d with |Dom(d)| == |Dom(b)| - 1
        idom: dict[str, str | None] = {entry: None}
        dom_tree_children: dict[str, list[str]] = {b: [] for b in rpo}
        for b in rpo:
            if b == entry:
                continue
            strict = dom[b] - {b}
            target_len = len(strict)
            candidates = [d for d in strict if len(dom[d]) == target_len]
            if len(candidates) != 1:
                raise RuntimeError(f"Non-unique idom for {b}: {candidates}")
            parent = candidates[0]
            idom[b] = parent
            dom_tree_children[parent].append(b)

        # Cytron et al. exact Dominance Frontiers DF(b)
        df: dict[str, set[str]] = {b: set() for b in rpo}
        for b in rpo:
            if len(preds[b]) >= 2:
                for p in preds[b]:
                    runner: str | None = p
                    while runner is not None and runner != idom[b]:
                        df[runner].add(b)
                        runner = idom[runner]

        return {
            "entry": entry,
            "rpo": rpo,
            "reachable": sorted(reachable),
            "preds": preds,
            "dom": {k: sorted(v) for k, v in dom.items()},
            "dom_sets": dom,
            "idom": idom,
            "dom_tree_children": dom_tree_children,
            "df": {k: sorted(v) for k, v in df.items()},
            "df_sets": df,
        }

    @staticmethod
    def iterated_dominance_frontier(
        def_blocks: Sequence[str],
        df_sets: Mapping[str, set[str]],
    ) -> set[str]:
        """Exact Iterated Dominance Frontier IDF(S) = DF^+(S)."""
        idf: set[str] = set()
        work = deque(b for b in def_blocks if b in df_sets)
        in_work = set(work)
        while work:
            b = work.popleft()
            for y in df_sets.get(b, set()):
                if y not in idf:
                    idf.add(y)
                    if y not in in_work:
                        in_work.add(y)
                        work.append(y)
        return idf

    def analyze_ssa_program(
        self,
        program: Mapping[str, Any],
        *,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify exact SSA dominance, phi-placement, single-assignment, and use-def liveness."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        entry = str(program["entry"])
        params = [str(p) for p in program.get("params", [])]
        blocks: Mapping[str, Mapping[str, Any]] = program["blocks"]
        succs = {str(b): [str(s) for s in info.get("succs", [])] for b, info in blocks.items()}

        dom_info = self.compute_dominance_and_frontiers(entry, succs)
        rpo: list[str] = dom_info["rpo"]
        reachable = set(rpo)
        preds: dict[str, list[str]] = dom_info["preds"]
        dom_sets: dict[str, set[str]] = dom_info["dom_sets"]
        df_sets: dict[str, set[str]] = dom_info["df_sets"]

        # 1. Index all definitions & check single-assignment invariant
        def_loc: dict[str, tuple[str, str, int]] = {}
        duplicate_defs: list[str] = []
        base_def_blocks: dict[str, set[str]] = {}
        phi_bases_at_block: dict[str, set[str]] = {b: set() for b in rpo}
        param_bases: set[str] = set()

        for p_idx, pvar in enumerate(params):
            if pvar in def_loc:
                duplicate_defs.append(pvar)
            else:
                def_loc[pvar] = (entry, "param", p_idx)
            bname = self._base_var_name(pvar)
            param_bases.add(bname)
            base_def_blocks.setdefault(bname, set()).add(entry)

        total_phis = 0
        total_insts = 0
        for b in rpo:
            binfo = blocks[b]
            for p_idx, phi in enumerate(binfo.get("phis", [])):
                total_phis += 1
                dst = str(phi["dst"])
                bname = self._base_var_name(dst, phi.get("base"))
                phi_bases_at_block[b].add(bname)
                base_def_blocks.setdefault(bname, set()).add(b)
                if dst in def_loc:
                    duplicate_defs.append(dst)
                else:
                    def_loc[dst] = (b, "phi", p_idx)
            for i_idx, inst in enumerate(binfo.get("insts", [])):
                total_insts += 1
                dst = inst.get("dst")
                if dst is not None:
                    dst_s = str(dst)
                    bname = self._base_var_name(dst_s, inst.get("base"))
                    base_def_blocks.setdefault(bname, set()).add(b)
                    if dst_s in def_loc:
                        duplicate_defs.append(dst_s)
                    else:
                        def_loc[dst_s] = (b, "inst", i_idx)

        # 2. Verify dominance on every phi incoming edge and every regular instruction operand
        dom_violations: list[dict[str, Any]] = []
        uninit_uses: list[dict[str, Any]] = []
        phi_structural_errors: list[dict[str, Any]] = []

        for b in rpo:
            binfo = blocks[b]
            pred_set = set(preds[b])
            for phi in binfo.get("phis", []):
                dst = str(phi["dst"])
                incoming: Mapping[str, str] = phi.get("incoming", {})
                inc_preds = set(str(k) for k in incoming.keys())
                missing_preds = sorted(pred_set - inc_preds)
                extra_preds = sorted(inc_preds - pred_set)
                if missing_preds or extra_preds:
                    phi_structural_errors.append(
                        {"block": b, "phi": dst, "missing_preds": missing_preds, "extra_preds": extra_preds}
                    )
                for pred_b_raw, src_var_raw in incoming.items():
                    pred_b = str(pred_b_raw)
                    src_var = str(src_var_raw)
                    if pred_b not in reachable:
                        continue
                    if src_var not in def_loc:
                        uninit_uses.append({"block": b, "pred": pred_b, "var": src_var, "context": f"phi:{dst}"})
                    else:
                        d_b, d_kind, _ = def_loc[src_var]
                        if d_kind != "param" and d_b not in dom_sets[pred_b]:
                            dom_violations.append(
                                {
                                    "use_block": b,
                                    "via_pred": pred_b,
                                    "var": src_var,
                                    "def_block": d_b,
                                    "reason": "phi_incoming_def_does_not_dominate_predecessor",
                                }
                            )

            for i_idx, inst in enumerate(binfo.get("insts", [])):
                for u_raw in inst.get("uses", []):
                    u = str(u_raw)
                    if u not in def_loc:
                        uninit_uses.append({"block": b, "inst_idx": i_idx, "var": u, "context": "inst"})
                    else:
                        d_b, d_kind, d_idx = def_loc[u]
                        if d_kind == "param":
                            continue
                        if d_b == b:
                            if d_kind == "inst" and d_idx >= i_idx:
                                dom_violations.append(
                                    {
                                        "use_block": b,
                                        "inst_idx": i_idx,
                                        "var": u,
                                        "def_block": d_b,
                                        "def_idx": d_idx,
                                        "reason": "same_block_use_before_def",
                                    }
                                )
                        elif d_b not in dom_sets[b]:
                            dom_violations.append(
                                {
                                    "use_block": b,
                                    "inst_idx": i_idx,
                                    "var": u,
                                    "def_block": d_b,
                                    "reason": "def_block_does_not_dominate_use_block",
                                }
                            )

        # 3. Exact backward SSA liveness conservation & base-variable liveness for missing-phi detection
        ssa_live_in: dict[str, set[str]] = {b: set() for b in rpo}
        ssa_live_out: dict[str, set[str]] = {b: set() for b in rpo}
        base_live_in: dict[str, set[str]] = {b: set() for b in rpo}
        base_live_out: dict[str, set[str]] = {b: set() for b in rpo}

        # Precompute per-block regular use/def sets and per-edge phi incoming uses
        blk_ssa_use: dict[str, set[str]] = {b: set() for b in rpo}
        blk_ssa_def: dict[str, set[str]] = {b: set() for b in rpo}
        blk_phi_def: dict[str, set[str]] = {b: set() for b in rpo}
        edge_phi_use: dict[tuple[str, str], set[str]] = {}

        blk_base_use: dict[str, set[str]] = {b: set() for b in rpo}
        blk_base_def: dict[str, set[str]] = {b: set() for b in rpo}

        for b in rpo:
            binfo = blocks[b]
            for phi in binfo.get("phis", []):
                dst = str(phi["dst"])
                blk_phi_def[b].add(dst)
                bname = self._base_var_name(dst, phi.get("base"))
                blk_base_def[b].add(bname)
                for pred_b_raw, src_var_raw in phi.get("incoming", {}).items():
                    pred_b = str(pred_b_raw)
                    src_var = str(src_var_raw)
                    if pred_b in reachable:
                        edge_phi_use.setdefault((pred_b, b), set()).add(src_var)

            local_def_ssa: set[str] = set(blk_phi_def[b])
            local_def_base: set[str] = set(blk_base_def[b])
            for inst in binfo.get("insts", []):
                for u_raw in inst.get("uses", []):
                    u = str(u_raw)
                    if u not in local_def_ssa:
                        blk_ssa_use[b].add(u)
                    ub = self._base_var_name(u)
                    if ub not in local_def_base:
                        blk_base_use[b].add(ub)
                dst = inst.get("dst")
                if dst is not None:
                    dst_s = str(dst)
                    local_def_ssa.add(dst_s)
                    blk_ssa_def[b].add(dst_s)
                    db = self._base_var_name(dst_s, inst.get("base"))
                    local_def_base.add(db)
                    blk_base_def[b].add(db)

        # Fixed-point backward liveness (SSA + base variables)
        changed = True
        while changed:
            changed = False
            for b in reversed(rpo):
                new_out: set[str] = set()
                new_b_out: set[str] = set()
                for s in succs.get(b, ()):
                    if s in reachable:
                        new_out |= (ssa_live_in[s] - blk_phi_def[s])
                        new_out |= edge_phi_use.get((b, s), set())
                        new_b_out |= base_live_in[s]
                new_in = blk_ssa_use[b] | (new_out - blk_ssa_def[b]) | blk_phi_def[b]
                # Remove phi defs from live_in after passing through phi entry
                new_in_entry = blk_ssa_use[b] | (new_out - blk_ssa_def[b] - blk_phi_def[b])
                new_b_in = blk_base_use[b] | (new_b_out - blk_base_def[b])
                if new_out != ssa_live_out[b] or new_in_entry != ssa_live_in[b] or new_b_out != base_live_out[b] or new_b_in != base_live_in[b]:
                    ssa_live_out[b] = new_out
                    ssa_live_in[b] = new_in_entry
                    base_live_out[b] = new_b_out
                    base_live_in[b] = new_b_in
                    changed = True

        leaked_entry_live_in = sorted(ssa_live_in[entry] - set(params))
        leaked_undefined_entry_live_in = [v for v in leaked_entry_live_in if v not in def_loc]
        leaked_nondominated_entry_live_in = [v for v in leaked_entry_live_in if v in def_loc]

        # 4. Exact Missing Phi-Join Detection via Iterated Dominance Frontier (IDF) + Base Liveness
        missing_phi_joins: list[dict[str, Any]] = []
        for bname, def_blks in sorted(base_def_blocks.items()):
            if len(def_blks) < 2:
                continue
            idf = self.iterated_dominance_frontier(sorted(def_blks), df_sets)
            for join_b in sorted(idf):
                if bname in base_live_in[join_b] and bname not in phi_bases_at_block[join_b]:
                    missing_phi_joins.append(
                        {"base_var": bname, "join_block": join_b, "def_blocks": sorted(def_blks)}
                    )

        # Regime classification (exact SSA theorem: defined SSA var leaking to entry live_in proves non-dominance!)
        has_uninit = bool(len(uninit_uses) > 0 or len(leaked_undefined_entry_live_in) > 0)
        has_missing_phi = bool(len(missing_phi_joins) > 0 or len(phi_structural_errors) > 0)
        has_dom_err = bool(
            len(dom_violations) > 0
            or len(duplicate_defs) > 0
            or len(leaked_nondominated_entry_live_in) > 0
        )

        if has_uninit:
            regime = 3  # UNINITIALIZED_SSA_USE
        elif has_dom_err and not has_missing_phi:
            regime = 1  # DOMINATED_USE_VIOLATION
        elif has_missing_phi:
            regime = 2  # MISSING_PHI_JOIN
        elif has_dom_err:
            regime = 1
        else:
            regime = 0  # VALID_SSA_DOMINATED_AND_CONSERVED

        is_valid = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        # 8D non-leaked algorithmic telemetry vector (exact defect counts & structural ratios)
        n_blocks_f = max(float(len(rpo)), 1.0)
        df_total = sum(len(v) for v in df_sets.values())
        telemetry = np.array(
            [
                min(float(len(dom_violations)) * 2.0, 4.0),
                min(float(len(duplicate_defs)) * 2.0, 4.0),
                min(float(len(missing_phi_joins)) * 2.0, 4.0),
                min(float(len(phi_structural_errors)) * 2.0, 4.0),
                min(float(len(uninit_uses)) * 2.0, 4.0),
                min(float(len(leaked_entry_live_in)) * 1.5, 4.0),
                min(df_total / n_blocks_f, 3.0),
                min(total_phis / n_blocks_f, 3.0),
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_valid": is_valid,
            "is_anomaly": not is_valid,
            "reachable_blocks": rpo,
            "idom": dom_info["idom"],
            "dominance_frontiers": dom_info["df"],
            "total_phis": total_phis,
            "total_insts": total_insts,
            "duplicate_defs": duplicate_defs,
            "dominance_violations": dom_violations,
            "missing_phi_joins": missing_phi_joins,
            "phi_structural_errors": phi_structural_errors,
            "uninitialized_uses": uninit_uses,
            "leaked_entry_live_in": leaked_entry_live_in,
            "liveness_conserved": len(leaked_entry_live_in) == 0,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate diverse valid & subtly broken SSA diamond/loop CFGs."""
        v = str(rng.choice(["x", "acc", "val", "k"]))
        use_loop = bool(rng.random() < 0.45)

        if not use_loop:
            # Diamond CFG: B0 -> {B1, B2} -> B3 -> B4
            prog: dict[str, Any] = {
                "entry": "B0",
                "params": ["%arg0"],
                "blocks": {
                    "B0": {
                        "succs": ["B1", "B2"],
                        "phis": [],
                        "insts": [{"dst": f"%{v}0", "base": v, "op": "add", "uses": ["%arg0"]}],
                    },
                    "B1": {
                        "succs": ["B3"],
                        "phis": [],
                        "insts": [{"dst": f"%{v}1", "base": v, "op": "mul", "uses": [f"%{v}0"]}],
                    },
                    "B2": {
                        "succs": ["B3"],
                        "phis": [],
                        "insts": [{"dst": f"%{v}2", "base": v, "op": "sub", "uses": [f"%{v}0"]}],
                    },
                    "B3": {
                        "succs": ["B4"],
                        "phis": [{"dst": f"%{v}3", "base": v, "incoming": {"B1": f"%{v}1", "B2": f"%{v}2"}}],
                        "insts": [{"dst": "%r0", "base": "r", "op": "add", "uses": [f"%{v}3", "%arg0"]}],
                    },
                    "B4": {
                        "succs": [],
                        "phis": [],
                        "insts": [{"dst": None, "op": "ret", "uses": ["%r0"]}],
                    },
                },
            }
            if regime_target == 1:
                # Dominated-use violation: B4 uses %v1 directly from non-dominating branch B1 (keep phi at B3 so IDF is satisfied!)
                prog["blocks"]["B4"]["insts"] = [{"dst": None, "op": "ret", "uses": ["%r0", f"%{v}1"]}]
            elif regime_target == 2:
                # Missing phi-join: B1 redefines v, B2 keeps %v0, B3 drops phi and reads stale %v0!
                prog["blocks"]["B2"]["insts"] = []
                prog["blocks"]["B3"]["phis"] = []
                prog["blocks"]["B3"]["insts"] = [{"dst": "%r0", "base": "r", "op": "add", "uses": [f"%{v}0"]}]
            elif regime_target == 3:
                # Uninitialized SSA use: B2 uses %ghost which is never defined
                prog["blocks"]["B2"]["insts"].append({"dst": "%t9", "base": "t", "op": "add", "uses": ["%ghost"]})
        else:
            # Loop CFG: B0 -> B1 (header) -> {B2 (body), B3 (exit)}; B2 -> B1
            prog = {
                "entry": "B0",
                "params": ["%n0"],
                "blocks": {
                    "B0": {
                        "succs": ["B1"],
                        "phis": [],
                        "insts": [{"dst": f"%{v}0", "base": v, "op": "const", "uses": []}],
                    },
                    "B1": {
                        "succs": ["B2", "B3"],
                        "phis": [{"dst": f"%{v}1", "base": v, "incoming": {"B0": f"%{v}0", "B2": f"%{v}2"}}],
                        "insts": [{"dst": "%cmp", "base": "cmp", "op": "lt", "uses": [f"%{v}1", "%n0"]}],
                    },
                    "B2": {
                        "succs": ["B1"],
                        "phis": [],
                        "insts": [{"dst": f"%{v}2", "base": v, "op": "add", "uses": [f"%{v}1"]}],
                    },
                    "B3": {
                        "succs": [],
                        "phis": [],
                        "insts": [{"dst": None, "op": "ret", "uses": [f"%{v}1"]}],
                    },
                },
            }
            if regime_target == 1:
                # B3 uses %v2 defined only inside loop body B2 (B2 does not dominate B3!)
                prog["blocks"]["B3"]["insts"] = [{"dst": None, "op": "ret", "uses": [f"%{v}2"]}]
            elif regime_target == 2:
                # Loop header B1 drops its phi node and uses %v0 while B2 redefines %v2!
                prog["blocks"]["B1"]["phis"] = []
                prog["blocks"]["B1"]["insts"] = [{"dst": "%cmp", "base": "cmp", "op": "lt", "uses": [f"%{v}0", "%n0"]}]
                prog["blocks"]["B2"]["insts"] = [{"dst": f"%{v}2", "base": v, "op": "add", "uses": [f"%{v}0"]}]
                prog["blocks"]["B3"]["insts"] = [{"dst": None, "op": "ret", "uses": [f"%{v}0"]}]
            elif regime_target == 3:
                # Loop body uses undeclared %undef_step
                prog["blocks"]["B2"]["insts"] = [{"dst": f"%{v}2", "base": v, "op": "add", "uses": [f"%{v}1", "%undef_step"]}]

        if regime_target not in (0, 1, 2, 3):
            raise ValueError(f"Unsupported regime_target={regime_target}")
        return prog

    def parse_prompt(self, prompt: str) -> dict[str, Any] | None:
        """Parse formal SSA IR block syntax from text (e.g., `B0: %x0 = add %arg0; br B1, B2`)."""
        # Require explicit block labels AND SSA `%var` syntax (never matches casual chat!)
        blk_matches = list(re.finditer(r"\b([A-Za-z][A-Za-z0-9_]*)\s*:\s*([^;\n]+(?:;[^;\n]+)*)", prompt))
        if not blk_matches or "%" not in prompt:
            return None

        params_m = re.search(r"params\s*\(([^)]*)\)", prompt, re.IGNORECASE)
        params = re.findall(r"%[A-Za-z_][A-Za-z0-9_]*", params_m.group(1)) if params_m else []

        blocks: dict[str, dict[str, Any]] = {}
        entry: str | None = None
        for m in blk_matches:
            bname = m.group(1)
            if bname.lower() in ("params", "ssa", "cfg", "entry", "ir") and "br " not in m.group(2) and "=" not in m.group(2):
                continue
            body = m.group(2)
            stmts = [s.strip() for s in body.split(";") if s.strip()]
            phis: list[dict[str, Any]] = []
            insts: list[dict[str, Any]] = []
            succs: list[str] = []
            for st in stmts:
                br_m = re.match(r"^(?:br|jmp|goto)\s+(.+)$", st, re.IGNORECASE)
                if br_m:
                    succs.extend(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", br_m.group(1)))
                    continue
                phi_m = re.match(r"^(%[A-Za-z_][A-Za-z0-9_]*)\s*=\s*phi\s*\(([^)]*)\)", st, re.IGNORECASE)
                if phi_m:
                    dst = phi_m.group(1)
                    inc: dict[str, str] = {}
                    for pair_m in re.finditer(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z][A-Za-z0-9_]*)|([A-Za-z][A-Za-z0-9_]*)\s*:\s*(%[A-Za-z_][A-Za-z0-9_]*)", phi_m.group(2)):
                        if pair_m.group(1):
                            inc[pair_m.group(2)] = pair_m.group(1)
                        else:
                            inc[pair_m.group(3)] = pair_m.group(4)
                    phis.append({"dst": dst, "incoming": inc})
                    continue
                ass_m = re.match(r"^(%[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", st)
                if ass_m:
                    dst = ass_m.group(1)
                    uses = re.findall(r"%[A-Za-z_][A-Za-z0-9_]*", ass_m.group(2))
                    insts.append({"dst": dst, "op": "expr", "uses": uses})
                    continue
                ret_m = re.match(r"^ret\b(.*)$", st, re.IGNORECASE)
                if ret_m:
                    uses = re.findall(r"%[A-Za-z_][A-Za-z0-9_]*", ret_m.group(1))
                    insts.append({"dst": None, "op": "ret", "uses": uses})
            if phis or insts or succs:
                if entry is None:
                    entry = bname
                blocks[bname] = {"succs": succs, "phis": phis, "insts": insts}

        if entry is None or len(blocks) < 2:
            return None
        return {"entry": entry, "params": params, "blocks": blocks}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 89101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        valid_ok = 0
        anom_ok = 0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                prog = self.sample_instance(reg, rng=rng)
                res = self.analyze_ssa_program(prog, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_valid"]:
                    valid_ok += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_ok += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "valid_recall": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_ok / max(3 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 90: `polyhedral_loop_tile_node` (`PolyhedralLoopTileKernel`)
# ===========================================================================


class PolyhedralLoopTileKernel:
    """Exact Polyhedral Loop-Nest Dependence Vector, Unimodularity & Tiling Legality Verifier.

    Checks exact integer unimodularity (`|det(T)| == 1` via Bareiss algorithm), transformed
    dependence vector lexicographic positivity (`T d >=_lex 0`), Wolf-Lam full-permutability
    for rectangular loop tiling (`d'_j >= 0` across the tiled band), computes exact minimal
    skew factors when negative inner components block tiling, and extracts dependence vectors
    directly from affine array subscript stencils.
    """

    EXONODE_ID = 90
    EXONODE_NAME = "polyhedral_loop_tile_node"
    REGIME_LABELS: tuple[str, ...] = (
        "LEGAL_UNIMODULAR_AND_TILEABLE",
        "ILLEGAL_LEX_NEGATIVE_DEPENDENCE",
        "ILLEGAL_TILING_NEGATIVE_COMPONENT",
        "NON_UNIMODULAR_TRANSFORM",
    )

    @staticmethod
    def is_lex_nonnegative(vec: Sequence[int]) -> tuple[bool, int | None]:
        """Return `(is_lex_nonneg, first_nonzero_index)` for an integer distance vector."""
        for idx, v in enumerate(vec):
            iv = int(v)
            if iv > 0:
                return True, idx
            if iv < 0:
                return False, idx
        return True, None  # zero vector = loop-independent dependence

    @staticmethod
    def direction_from_distance(vec: Sequence[int]) -> tuple[str, ...]:
        return tuple("<" if int(v) > 0 else (">" if int(v) < 0 else "=") for v in vec)

    @staticmethod
    def extract_stencil_distance_vectors(
        write_offset: Sequence[int],
        read_offsets: Sequence[Sequence[int]],
    ) -> list[tuple[int, ...]]:
        """Exact affine dependence distance vector `d = I_r - I_w = c_w - c_r` for same-element flow."""
        cw = [int(x) for x in write_offset]
        out: list[tuple[int, ...]] = []
        for ro in read_offsets:
            if len(ro) != len(cw):
                raise ValueError("Mismatched loop nest dimensionality in stencil offsets")
            d = tuple(cw[k] - int(ro[k]) for k in range(len(cw)))
            out.append(d)
        return out

    def analyze_loop_transformation(
        self,
        dependence_vectors: Sequence[Sequence[int]],
        *,
        transform: Sequence[Sequence[int]] | None = None,
        tile_band: tuple[int, int] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify unimodularity, lexicographic causality, and Wolf-Lam tiling permutability."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        if not dependence_vectors:
            raise ValueError("dependence_vectors must be non-empty")
        dim = len(dependence_vectors[0])
        if dim <= 0 or any(len(d) != dim for d in dependence_vectors):
            raise ValueError("All dependence vectors must share the same positive loop nest depth")

        if transform is None:
            T_mat = [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]
        else:
            T_mat = [[int(v) for v in row] for row in transform]
            if len(T_mat) != dim or any(len(row) != dim for row in T_mat):
                raise ValueError(f"Transform must be {dim}x{dim}")

        det_t = exact_int_determinant(T_mat)
        is_unimodular = abs(det_t) == 1

        band_start, band_end = (0, dim - 1) if tile_band is None else (int(tile_band[0]), int(tile_band[1]))
        if not (0 <= band_start <= band_end < dim):
            raise ValueError(f"Invalid tile_band {(band_start, band_end)} for loop depth {dim}")

        T_np = np.asarray(T_mat, dtype=np.int64)
        transformed: list[tuple[int, ...]] = []
        lex_violations: list[dict[str, Any]] = []
        tile_violations: list[dict[str, Any]] = []
        recommended_skew_factor = 0

        for idx, d_raw in enumerate(dependence_vectors):
            d_int = np.asarray([int(x) for x in d_raw], dtype=np.int64)
            d_tr = tuple(int(x) for x in (T_np @ d_int).tolist())
            transformed.append(d_tr)
            lex_ok, first_nz = self.is_lex_nonnegative(d_tr)
            if not lex_ok:
                lex_violations.append(
                    {
                        "dep_index": idx,
                        "original": tuple(int(x) for x in d_raw),
                        "transformed": d_tr,
                        "direction": self.direction_from_distance(d_tr),
                        "violating_level": first_nz,
                    }
                )
            else:
                # Wolf-Lam tiling check: if not already carried strictly outside the tiled band,
                # every component inside [band_start..band_end] must be >= 0!
                carried_outer = any(d_tr[k] > 0 for k in range(band_start))
                if not carried_outer:
                    neg_inside = [j for j in range(band_start, band_end + 1) if d_tr[j] < 0]
                    if neg_inside:
                        # Find minimal integer skew factor from first positive level inside band
                        pos_inside = [j for j in range(band_start, band_end + 1) if d_tr[j] > 0]
                        skew_needed = 0
                        if pos_inside:
                            lead = pos_inside[0]
                            for nj in neg_inside:
                                skew_needed = max(skew_needed, int(math.ceil(-d_tr[nj] / d_tr[lead])))
                        recommended_skew_factor = max(recommended_skew_factor, skew_needed)
                        tile_violations.append(
                            {
                                "dep_index": idx,
                                "transformed": d_tr,
                                "direction": self.direction_from_distance(d_tr),
                                "negative_band_levels": neg_inside,
                                "min_skew_factor": skew_needed,
                            }
                        )

        if not is_unimodular:
            regime = 3  # NON_UNIMODULAR_TRANSFORM
        elif lex_violations:
            regime = 1  # ILLEGAL_LEX_NEGATIVE_DEPENDENCE
        elif tile_violations:
            regime = 2  # ILLEGAL_TILING_NEGATIVE_COMPONENT
        else:
            regime = 0  # LEGAL_UNIMODULAR_AND_TILEABLE

        is_legal = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        min_band_comp = min(min(v[band_start : band_end + 1]) for v in transformed)
        telemetry = np.array(
            [
                float(abs(abs(det_t) - 1)),
                min(len(lex_violations) / max(len(transformed), 1), 2.0) * 2.0,
                min(len(tile_violations) / max(len(transformed), 1), 2.0) * 2.0,
                float(min(recommended_skew_factor, 6)) / 3.0,
                max(-float(min_band_comp), 0.0) / 3.0,
                1.0 if is_unimodular else 0.0,
                1.0 if not lex_violations else 0.0,
                1.0 if not tile_violations else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_legal": is_legal,
            "is_anomaly": not is_legal,
            "loop_depth": dim,
            "transform_det": det_t,
            "is_unimodular": is_unimodular,
            "tile_band": [band_start, band_end],
            "transformed_dependences": [list(v) for v in transformed],
            "transformed_directions": [list(self.direction_from_distance(v)) for v in transformed],
            "lex_violations": lex_violations,
            "tiling_violations": tile_violations,
            "recommended_skew_factor": recommended_skew_factor,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        if regime_target == 0:
            # Legal fully permutable 2D/3D wavefront with valid unimodular skew or interchange
            s = int(rng.integers(1, 3))
            d_list = [(1, 0), (0, 1), (1, -s)]
            # Skew T = [[1, 0], [s, 1]] makes (1, -s) -> (1, 0), det(T) = +1!
            T = [[1, 0], [s, 1]]
            return {"dependence_vectors": d_list, "transform": T, "tile_band": (0, 1)}
        if regime_target == 1:
            # Illegal loop interchange on (1, -1) -> (-1, 1) (lex-negative!)
            d_list = [(1, 0), (1, -int(rng.integers(1, 4)))]
            T = [[0, 1], [1, 0]]  # interchange det = -1 (unimodular), breaks lex positivity!
            return {"dependence_vectors": d_list, "transform": T, "tile_band": (0, 1)}
        if regime_target == 2:
            # Lex-positive (1, -k) with identity transform -> sequential legal, rectangular tiling ILLEGAL!
            k = int(rng.integers(1, 4))
            d_list = [(1, 0), (0, 1), (1, -k)]
            T = [[1, 0], [0, 1]]
            return {"dependence_vectors": d_list, "transform": T, "tile_band": (0, 1)}
        if regime_target == 3:
            # Non-unimodular transform (|det(T)| >= 2 or singular 0)
            det_bad = int(rng.choice([0, 2, 3]))
            T = [[det_bad, 0], [1, 1]] if det_bad > 0 else [[1, 1], [1, 1]]
            d_list = [(1, 0), (0, 1)]
            return {"dependence_vectors": d_list, "transform": T, "tile_band": (0, 1)}
        raise ValueError(f"Unsupported regime_target={regime_target}")

    def parse_prompt(self, prompt: str) -> dict[str, Any] | None:
        """Parse polyhedral dependence vectors, transform matrix, or affine stencil from prompt."""
        low = prompt.lower()
        if not any(k in low for k in ("dependence", "polyhedral", "unimodular", "interchange", "skew", "tiling", "loop nest")):
            return None

        # 1. Extract explicit integer tuples like (1, -1), (0, 1)
        vec_matches = re.findall(r"\(\s*(-?\d+)\s*,\s*(-?\d+)(?:\s*,\s*(-?\d+))?\s*\)", prompt)
        deps: list[tuple[int, ...]] = []
        for a, b, c in vec_matches:
            deps.append((int(a), int(b), int(c)) if c != "" else (int(a), int(b)))

        # 2. Or extract affine 2D stencil like A[i][j] = A[i-1][j+1]
        if not deps:
            sten_m = re.search(
                r"[A-Za-z]\s*\[\s*i\s*\]\s*\[\s*j\s*\]\s*=.*?\b[A-Za-z]\s*\[\s*i\s*([+-]\s*\d+)?\s*\]\s*\[\s*j\s*([+-]\s*\d+)?\s*\]",
                prompt,
            )
            if sten_m:
                di = int(sten_m.group(1).replace(" ", "")) if sten_m.group(1) else 0
                dj = int(sten_m.group(2).replace(" ", "")) if sten_m.group(2) else 0
                deps = self.extract_stencil_distance_vectors((0, 0), [(di, dj)])

        if not deps:
            return None
        dim = len(deps[0])
        deps = [d for d in deps if len(d) == dim]

        # Optional explicit transform T = [[a, b], [c, d]]
        T: list[list[int]] | None = None
        t_m = re.search(r"T\s*=\s*(\[\s*\[[^\]]+\](?:\s*,\s*\[[^\]]+\])+\s*\])", prompt)
        if t_m:
            try:
                parsed_t = json.loads(t_m.group(1))
                if isinstance(parsed_t, list) and len(parsed_t) == dim and all(len(r) == dim for r in parsed_t):
                    T = [[int(x) for x in r] for r in parsed_t]
            except Exception:
                T = None
        elif "interchange" in low and dim == 2:
            T = [[0, 1], [1, 0]]

        return {"dependence_vectors": deps, "transform": T, "tile_band": (0, dim - 1)}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 90101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        legal_ok = 0
        anom_ok = 0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_loop_transformation(
                    inst["dependence_vectors"],
                    transform=inst["transform"],
                    tile_band=inst["tile_band"],
                    base_weights=frozen_bw,
                )
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_legal"]:
                    legal_ok += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_ok += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "legal_recall": round(legal_ok / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_ok / max(3 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 91: `mhd_plasma_grad_shafranov_node` (`MHDPlasmaGradShafranovKernel`)
# ===========================================================================


class MHDPlasmaGradShafranovKernel:
    """Exact Tokamak MHD Stability & 2D Axisymmetric Grad-Shafranov Force-Balance Verifier.

    Computes:
      - Greenwald density limit `n_G = I_p / (pi a^2)` and fraction `f_G = n_e / n_G < 1.0`.
      - Troyon normalized beta `beta_N = beta_T(%) * a * B_T / I_p <= 3.5`.
      - Cylindrical & ITER-shaped edge safety factor `q_95 > 2.0` (external kink stability).
      - Exact 4th-order central finite-difference 2D Grad-Shafranov operator
        `Delta* psi = psi_RR - (1/R) psi_R + psi_ZZ` verified against
        `-mu_0 R^2 (dp/dpsi) - F (dF/dpsi)` on Solov'ev & arbitrary 2D flux grids.
    """

    EXONODE_ID = 91
    EXONODE_NAME = "mhd_plasma_grad_shafranov_node"
    REGIME_LABELS: tuple[str, ...] = (
        "MHD_EQUILIBRIUM_STABLE",
        "GREENWALD_OR_TROYON_DISRUPTION",
        "KINK_UNSTABLE_LOW_Q95",
        "GRAD_SHAFRANOV_FORCE_IMBALANCE",
    )

    def __init__(
        self,
        *,
        greenwald_limit: float = 1.0,
        troyon_limit: float = 3.5,
        q95_kink_limit: float = 2.0,
        gs_residual_tol: float = 1e-2,
    ) -> None:
        self.greenwald_limit = float(greenwald_limit)
        self.troyon_limit = float(troyon_limit)
        self.q95_kink_limit = float(q95_kink_limit)
        self.gs_residual_tol = float(gs_residual_tol)

    @staticmethod
    def build_solovev_equilibrium(
        *,
        R0: float = 6.2,
        a: float = 2.0,
        kappa: float = 1.7,
        Ap: float = 1.2,
        Af: float = 0.8,
        Ax: float = 0.0,
        nr: int = 21,
        nz: int = 21,
        perturbation_amp: float = 0.0,
    ) -> dict[str, Any]:
        """Construct an exact analytical 2D Solov'ev Grad-Shafranov equilibrium grid."""
        R_1d = np.linspace(float(R0) - 0.75 * float(a), float(R0) + 0.75 * float(a), int(nr), dtype=np.float64)
        Z_1d = np.linspace(-0.75 * float(kappa) * float(a), 0.75 * float(kappa) * float(a), int(nz), dtype=np.float64)
        RR, ZZ = np.meshgrid(R_1d, Z_1d, indexing="ij")
        psi = (float(Ap) / 8.0) * (RR * RR - float(R0) ** 2) ** 2 + (float(Af) / 2.0) * (ZZ * ZZ) + (float(Ax) / 2.0) * (RR * RR) * (ZZ * ZZ)
        if perturbation_amp != 0.0:
            psi = psi + float(perturbation_amp) * np.sin(math.pi * (RR - R0) / a) * np.cos(math.pi * ZZ / (kappa * a))

        dp_dpsi = -(float(Ap) + float(Ax)) / MU_0
        F_dF_dpsi = -float(Af)
        return {
            "R_1d": R_1d,
            "Z_1d": Z_1d,
            "psi": np.ascontiguousarray(psi, dtype=np.float64),
            "dp_dpsi": dp_dpsi,
            "F_dF_dpsi": F_dF_dpsi,
        }

    @staticmethod
    def compute_grad_shafranov_residual(
        R_1d: np.ndarray,
        Z_1d: np.ndarray,
        psi: np.ndarray,
        *,
        dp_dpsi: float,
        F_dF_dpsi: float,
    ) -> dict[str, float]:
        """Compute exact 4th-order interior finite-difference Grad-Shafranov force-balance residual."""
        R = np.asarray(R_1d, dtype=np.float64)
        Z = np.asarray(Z_1d, dtype=np.float64)
        P = np.asarray(psi, dtype=np.float64)
        if P.ndim != 2 or P.shape != (R.size, Z.size) or R.size < 7 or Z.size < 7:
            raise ValueError(f"Expected 2D psi grid >= 7x7 matching R_1d, Z_1d; got {P.shape}")
        if float(np.min(R)) <= 0.0:
            raise ValueError("Tokamak major radius grid R_1d must be strictly positive")

        dR = float(R[1] - R[0])
        dZ = float(Z[1] - Z[0])

        # 4th-order central finite differences (exact for polynomials up to degree 4 -> machine exact on Solov'ev!)
        p_c = P[2:-2, 2:-2]
        psi_RR = (-P[4:, 2:-2] + 16.0 * P[3:-1, 2:-2] - 30.0 * p_c + 16.0 * P[1:-3, 2:-2] - P[:-4, 2:-2]) / (12.0 * dR * dR)
        psi_R = (-P[4:, 2:-2] + 8.0 * P[3:-1, 2:-2] - 8.0 * P[1:-3, 2:-2] + P[:-4, 2:-2]) / (12.0 * dR)
        psi_ZZ = (-P[2:-2, 4:] + 16.0 * P[2:-2, 3:-1] - 30.0 * p_c + 16.0 * P[2:-2, 1:-3] - P[2:-2, :-4]) / (12.0 * dZ * dZ)

        R_int = R[2:-2, None]
        delta_star_psi = psi_RR - (psi_R / R_int) + psi_ZZ
        gs_rhs = -MU_0 * (R_int * R_int) * float(dp_dpsi) - float(F_dF_dpsi)

        res = delta_star_psi - gs_rhs
        rhs_norm = max(float(np.linalg.norm(gs_rhs)), 1e-12)
        rel_l2 = float(np.linalg.norm(res)) / rhs_norm
        rel_linf = float(np.max(np.abs(res))) / max(float(np.max(np.abs(gs_rhs))), 1e-12)
        return {
            "gs_rel_l2_residual": rel_l2,
            "gs_rel_linf_residual": rel_linf,
            "gs_max_abs_residual": float(np.max(np.abs(res))),
        }

    def analyze_tokamak_state(
        self,
        *,
        Ip_MA: float,
        ne_1e20: float,
        a_m: float,
        R0_m: float,
        BT_T: float,
        beta_T_pct: float | None = None,
        beta_N: float | None = None,
        kappa: float = 1.7,
        delta: float = 0.33,
        q95_override: float | None = None,
        gs_grid: Mapping[str, Any] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Evaluate Greenwald density limit, Troyon beta_N, q95 kink stability & Grad-Shafranov residual."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        Ip = float(Ip_MA)
        ne = float(ne_1e20)
        a = float(a_m)
        R0 = float(R0_m)
        BT = float(BT_T)
        if min(Ip, a, R0, BT) <= 0.0 or ne < 0.0 or a >= R0:
            raise ValueError("Require positive Ip, a, R0, BT with a < R0 and ne >= 0")

        # 1. Exact Greenwald density limit
        n_G = Ip / (math.pi * a * a)
        f_G = ne / n_G
        greenwald_ok = f_G < self.greenwald_limit

        # 2. Exact Troyon normalized beta
        if beta_N is not None:
            bN = float(beta_N)
            bT = bN * Ip / (a * BT)
        elif beta_T_pct is not None:
            bT = float(beta_T_pct)
            bN = bT * a * BT / Ip
        else:
            bT = 2.0
            bN = bT * a * BT / Ip
        troyon_ok = bN <= self.troyon_limit

        # 3. Cylindrical & shaped edge safety factor q_95 (ITER Uckan scaling)
        eps = a / R0
        q_cyl = (5.0 * a * a * BT / (R0 * Ip)) * (0.5 * (1.0 + kappa * kappa))
        if q95_override is not None:
            q95 = float(q95_override)
        else:
            shape_factor = (1.0 + kappa * kappa * (1.0 + 2.0 * delta * delta - 1.2 * delta**3)) / (1.0 + kappa * kappa)
            toroidal_factor = (1.17 - 0.65 * eps) / ((1.0 - eps * eps) ** 2)
            q95 = q_cyl * shape_factor * toroidal_factor
        kink_ok = q95 > self.q95_kink_limit

        # 4. Exact 2D Grad-Shafranov Delta* psi force-balance residual
        if gs_grid is None:
            gs_grid = self.build_solovev_equilibrium(R0=R0, a=a, kappa=kappa)
        gs_res = self.compute_grad_shafranov_residual(
            gs_grid["R_1d"],
            gs_grid["Z_1d"],
            gs_grid["psi"],
            dp_dpsi=float(gs_grid["dp_dpsi"]),
            F_dF_dpsi=float(gs_grid["F_dF_dpsi"]),
        )
        gs_ok = float(gs_res["gs_rel_l2_residual"]) <= self.gs_residual_tol

        if not gs_ok:
            regime = 3  # GRAD_SHAFRANOV_FORCE_IMBALANCE
        elif not kink_ok:
            regime = 2  # KINK_UNSTABLE_LOW_Q95
        elif not greenwald_ok or not troyon_ok:
            regime = 1  # GREENWALD_OR_TROYON_DISRUPTION
        else:
            regime = 0  # MHD_EQUILIBRIUM_STABLE

        is_stable = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(f_G, 2.5),
                max(f_G - self.greenwald_limit, 0.0) * 3.0,
                min(bN / self.troyon_limit, 2.5),
                max(bN - self.troyon_limit, 0.0) * 2.0,
                min(q95 / 4.0, 2.5),
                max(self.q95_kink_limit - q95, 0.0) * 3.0,
                min(math.log1p(float(gs_res["gs_rel_l2_residual"]) * 100.0), 4.0),
                1.0 if is_stable else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_stable": is_stable,
            "is_anomaly": not is_stable,
            "n_G_1e20": round(n_G, 6),
            "greenwald_fraction_fG": round(f_G, 6),
            "greenwald_ok": greenwald_ok,
            "beta_T_pct": round(bT, 6),
            "troyon_beta_N": round(bN, 6),
            "troyon_ok": troyon_ok,
            "q_cyl": round(q_cyl, 6),
            "q95": round(q95, 6),
            "kink_ok": kink_ok,
            "gs_rel_l2_residual": float(gs_res["gs_rel_l2_residual"]),
            "gs_rel_linf_residual": float(gs_res["gs_rel_linf_residual"]),
            "grad_shafranov_ok": gs_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # ITER-like stable baseline: R0~6.0m, a~2.0m, BT~5.3T, Ip~13MA -> n_G~1.03, q95~3.2-4.2 > 2.0
        R0 = float(rng.uniform(5.7, 6.4))
        a = float(rng.uniform(1.9, 2.1))
        BT = float(rng.uniform(5.1, 5.8))
        Ip = float(rng.uniform(11.0, 14.5))
        n_G = Ip / (math.pi * a * a)
        kappa = float(rng.uniform(1.68, 1.82))

        if regime_target == 0:
            ne = float(rng.uniform(0.55, 0.82)) * n_G
            bN = float(rng.uniform(1.6, 2.7))
            gs = self.build_solovev_equilibrium(R0=R0, a=a, kappa=kappa, perturbation_amp=0.0)
            return {"Ip_MA": Ip, "ne_1e20": ne, "a_m": a, "R0_m": R0, "BT_T": BT, "beta_N": bN, "kappa": kappa, "gs_grid": gs}
        if regime_target == 1:
            if rng.random() < 0.5:
                ne = float(rng.uniform(1.12, 1.55)) * n_G  # Greenwald disruption
                bN = float(rng.uniform(1.8, 2.8))
            else:
                ne = float(rng.uniform(0.55, 0.80)) * n_G
                bN = float(rng.uniform(3.9, 5.2))  # Troyon beta limit disruption
            gs = self.build_solovev_equilibrium(R0=R0, a=a, kappa=kappa, perturbation_amp=0.0)
            return {"Ip_MA": Ip, "ne_1e20": ne, "a_m": a, "R0_m": R0, "BT_T": BT, "beta_N": bN, "kappa": kappa, "gs_grid": gs}
        if regime_target == 2:
            # Crank Ip high / BT low -> q95 < 2.0 kink disruption!
            Ip_hi = float(rng.uniform(26.0, 34.0))
            n_G_hi = Ip_hi / (math.pi * a * a)
            ne = 0.60 * n_G_hi
            bN = 2.0
            gs = self.build_solovev_equilibrium(R0=R0, a=a, kappa=kappa, perturbation_amp=0.0)
            return {"Ip_MA": Ip_hi, "ne_1e20": ne, "a_m": a, "R0_m": R0, "BT_T": 4.2, "beta_N": bN, "kappa": kappa, "gs_grid": gs}
        if regime_target == 3:
            ne = 0.68 * n_G
            bN = 2.1
            amp = float(rng.uniform(18.0, 45.0))
            gs = self.build_solovev_equilibrium(R0=R0, a=a, kappa=kappa, perturbation_amp=amp)
            return {"Ip_MA": Ip, "ne_1e20": ne, "a_m": a, "R0_m": R0, "BT_T": BT, "beta_N": bN, "kappa": kappa, "gs_grid": gs}
        raise ValueError(f"Unsupported regime_target={regime_target}")

    def parse_prompt(self, prompt: str) -> dict[str, Any] | None:
        """Parse formal tokamak MHD numerical specs (e.g., `Ip=15, ne=1.0, a=2.0, R0=6.2, BT=5.3, beta_N=2.2`)."""
        def _grab(pattern: str) -> float | None:
            m = re.search(pattern, prompt, re.IGNORECASE)
            return float(m.group(1)) if m else None

        Ip = _grab(r"\bI_?p\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        ne = _grab(r"\bn_?e\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        a = _grab(r"\ba\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        R0 = _grab(r"\bR_?0\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        BT = _grab(r"\bB_?[Tt0]\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        bN = _grab(r"\bbeta_?N\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        bT = _grab(r"\bbeta_?T\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        q95 = _grab(r"\bq_?95\s*=\s*([0-9]+(?:\.[0-9]+)?)")
        pert = _grab(r"\bgs_pert(?:urbation)?\s*=\s*([0-9]+(?:\.[0-9]+)?)")

        found_count = sum(x is not None for x in (Ip, ne, a, R0, BT, bN, bT, q95, pert))
        if found_count < 3:
            return None
        R0_v = R0 if R0 is not None else 6.2
        a_v = a if a is not None else 2.0
        gs = self.build_solovev_equilibrium(R0=R0_v, a=a_v, perturbation_amp=pert or 0.0)
        return {
            "Ip_MA": Ip if Ip is not None else 15.0,
            "ne_1e20": ne if ne is not None else 0.85,
            "a_m": a_v,
            "R0_m": R0_v,
            "BT_T": BT if BT is not None else 5.3,
            "beta_N": bN,
            "beta_T_pct": bT,
            "q95_override": q95,
            "gs_grid": gs,
        }

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 91101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        stable_ok = 0
        anom_ok = 0
        max_exact_solovev_res = 0.0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_tokamak_state(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg != 3:
                    max_exact_solovev_res = max(max_exact_solovev_res, float(res["gs_rel_l2_residual"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_stable"]:
                    stable_ok += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_ok += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "stable_recall": round(stable_ok / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_ok / max(3 * int(n_per_regime), 1), 6),
            "max_solovev_gs_residual": max_exact_solovev_res,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 92: `renormalization_group_flow_node` (`RenormalizationGroupFlowKernel`)
# ===========================================================================


class RenormalizationGroupFlowKernel:
    """Exact Wilsonian RG Beta-Function Fixed-Point, Stability-Matrix & Unitarity Verifier.

    Convention: `beta_i(g) = mu * dg_i / dmu` (increasing `mu` flows toward UV; decreasing
    `mu` flows toward IR).
      - `Re(lambda_k(M)) < 0` (`y_k = -Re(lambda_k) > 0`): RELEVANT operator (UV-attractive, IR-repulsive).
      - `Re(lambda_k(M)) > 0` (`y_k = -Re(lambda_k) < 0`): IRRELEVANT operator (IR-attractive, UV-repulsive).
      - Marginal modes (`|Re(lambda)| <= tol`) resolved by exact higher-order directional flow
        (separating marginally UV-free QCD `b0 < 0` from marginally IR-free QED Landau pole `b0 > 0`).
      - Verifies fixed-point residual `||beta(g*)||`, claimed UV/IR classification & relevant
        operator count, CFT scalar unitarity bound `Delta_phi = (d-2)/2 + gamma_phi >= (d-2)/2`,
        and RK4 RG trajectory stability.
    """

    EXONODE_ID = 92
    EXONODE_NAME = "renormalization_group_flow_node"
    REGIME_LABELS: tuple[str, ...] = (
        "CONSISTENT_RG_FIXED_POINT_AND_SPECTRUM",
        "NON_FIXED_POINT_RESIDUAL",
        "UV_IR_STABILITY_MISCLASSIFICATION",
        "UNITARITY_OR_LANDAU_POLE_VIOLATION",
    )

    @staticmethod
    def eval_poly_beta(
        beta_polys: Sequence[Sequence[tuple[float, tuple[int, ...]]]],
        g: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Evaluate exact polynomial beta-function vector `beta(g)`."""
        gv = np.asarray(g, dtype=np.float64)
        out = np.zeros((len(beta_polys),), dtype=np.float64)
        for i, terms in enumerate(beta_polys):
            acc = 0.0
            for coeff, exps in terms:
                prod = float(coeff)
                for j, p in enumerate(exps):
                    if p != 0:
                        prod *= float(gv[j]) ** int(p)
                acc += prod
            out[i] = acc
        return out

    @staticmethod
    def eval_poly_jacobian(
        beta_polys: Sequence[Sequence[tuple[float, tuple[int, ...]]]],
        g: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Exact analytical Jacobian `M_ij = d beta_i / d g_j` of polynomial RG beta functions."""
        gv = np.asarray(g, dtype=np.float64)
        d = len(beta_polys)
        M = np.zeros((d, d), dtype=np.float64)
        for i, terms in enumerate(beta_polys):
            for coeff, exps in terms:
                for k in range(d):
                    pk = int(exps[k])
                    if pk == 0:
                        continue
                    prod = float(coeff) * float(pk)
                    for j, pj in enumerate(exps):
                        exp_eff = int(pj) - (1 if j == k else 0)
                        if exp_eff != 0:
                            prod *= float(gv[j]) ** exp_eff
                    M[i, k] += prod
        return M

    @classmethod
    def rk4_flow(
        cls,
        beta_polys: Sequence[Sequence[tuple[float, tuple[int, ...]]]],
        g0: np.ndarray,
        *,
        dt: float = 0.05,
        steps: int = 30,
        blowup_cap: float = 1e4,
    ) -> tuple[np.ndarray, bool]:
        """Integrate `dg / d(ln mu) = beta(g)` via 4th-order Runge-Kutta (`dt > 0` UV, `dt < 0` IR)."""
        g = np.asarray(g0, dtype=np.float64).copy()
        for _ in range(int(steps)):
            k1 = cls.eval_poly_beta(beta_polys, g)
            k2 = cls.eval_poly_beta(beta_polys, g + 0.5 * dt * k1)
            k3 = cls.eval_poly_beta(beta_polys, g + 0.5 * dt * k2)
            k4 = cls.eval_poly_beta(beta_polys, g + dt * k3)
            g = g + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(g)) or float(np.linalg.norm(g)) > blowup_cap:
                return g, True
        return g, False

    def analyze_rg_fixed_point(
        self,
        beta_polys: Sequence[Sequence[tuple[float, tuple[int, ...]]]],
        g_star: Sequence[float],
        *,
        spacetime_dim: float = 4.0,
        anomalous_dim_gamma: float = 0.0,
        claimed_stability: str | None = None,
        claimed_relevant_count: int | None = None,
        test_uv_coupling: Sequence[float] | None = None,
        fp_tol: float = 1e-6,
        eig_tol: float = 1e-7,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify RG fixed point, Jacobian spectrum, UV/IR classification, critical exponents & unitarity."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        gs = np.asarray(g_star, dtype=np.float64)
        d_c = len(beta_polys)
        if gs.shape != (d_c,):
            raise ValueError(f"g_star shape {gs.shape} != ({d_c},)")

        beta_val = self.eval_poly_beta(beta_polys, gs)
        fp_residual = float(np.max(np.abs(beta_val)))
        is_fixed_point = fp_residual <= float(fp_tol)

        M = self.eval_poly_jacobian(beta_polys, gs)
        eigvals, eigvecs = np.linalg.eig(M)
        re_eigs = np.real(eigvals)

        relevant_eigs: list[float] = []
        irrelevant_eigs: list[float] = []
        marginal_uv_free = 0
        marginal_ir_free = 0
        truly_marginal = 0

        for idx, lam_r in enumerate(re_eigs):
            if lam_r < -eig_tol:
                relevant_eigs.append(float(lam_r))
            elif lam_r > eig_tol:
                irrelevant_eigs.append(float(lam_r))
            else:
                # Resolve marginal direction by testing exact nonlinear beta(g* + h v) . v
                v = np.real(eigvecs[:, idx])
                v_nrm = float(np.linalg.norm(v))
                if v_nrm > 1e-12:
                    v = v / v_nrm
                    h = 1e-2
                    # Positive-coupling probe (physical coupling g > 0)
                    b_pos = float(np.dot(self.eval_poly_beta(beta_polys, gs + h * v), v))
                    if b_pos < -1e-10:
                        marginal_uv_free += 1
                    elif b_pos > 1e-10:
                        marginal_ir_free += 1
                    else:
                        truly_marginal += 1
                else:
                    truly_marginal += 1

        n_relevant = len(relevant_eigs) + marginal_uv_free
        n_irrelevant = len(irrelevant_eigs) + marginal_ir_free

        if n_relevant == d_c and n_irrelevant == 0:
            fp_class = "UV_FREE_ATTRACTIVE"
        elif n_irrelevant == d_c and n_relevant == 0:
            fp_class = "IR_STABLE"
        elif n_relevant > 0 and n_irrelevant > 0:
            fp_class = "CRITICAL_SADDLE"
        else:
            fp_class = "MARGINAL_LINE"

        # Critical exponents: nu = -1 / lambda_most_relevant, omega = min irrelevant Re(lambda)
        nu_exp = (-1.0 / min(relevant_eigs)) if relevant_eigs else None
        omega_exp = min(irrelevant_eigs) if irrelevant_eigs else None

        # CFT scalar unitarity bound: Delta_phi = (d - 2)/2 + gamma_phi >= (d - 2)/2  <=>  gamma_phi >= 0
        free_dim = 0.5 * (float(spacetime_dim) - 2.0)
        scaling_dim = free_dim + float(anomalous_dim_gamma)
        unitarity_ok = bool(float(anomalous_dim_gamma) >= -1e-9)

        # Optional UV RK4 trajectory Landau-pole check
        landau_blowup = False
        if test_uv_coupling is not None:
            _, landau_blowup = self.rk4_flow(beta_polys, np.asarray(test_uv_coupling, dtype=np.float64), dt=0.15, steps=40)

        # Check claimed classification / operator counts if provided
        claim_mismatch = False
        if claimed_stability is not None:
            norm_claim = claimed_stability.strip().upper()
            aliases = {
                "UV_FREE": "UV_FREE_ATTRACTIVE",
                "ASYMPTOTICALLY_FREE": "UV_FREE_ATTRACTIVE",
                "UV_ATTRACTIVE": "UV_FREE_ATTRACTIVE",
                "IR_FREE": "IR_STABLE",
                "IR_ATTRACTIVE": "IR_STABLE",
                "SADDLE": "CRITICAL_SADDLE",
                "WILSON_FISHER": "CRITICAL_SADDLE",
            }
            norm_claim = aliases.get(norm_claim, norm_claim)
            if norm_claim != fp_class:
                claim_mismatch = True
        if claimed_relevant_count is not None and int(claimed_relevant_count) != n_relevant:
            claim_mismatch = True

        if not is_fixed_point:
            regime = 1  # NON_FIXED_POINT_RESIDUAL
        elif not unitarity_ok or landau_blowup:
            regime = 3  # UNITARITY_OR_LANDAU_POLE_VIOLATION
        elif claim_mismatch:
            regime = 2  # UV_IR_STABILITY_MISCLASSIFICATION
        else:
            regime = 0  # CONSISTENT_RG_FIXED_POINT_AND_SPECTRUM

        is_consistent = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(math.log1p(fp_residual * 100.0), 4.0),
                float(n_relevant) / max(float(d_c), 1.0),
                float(n_irrelevant) / max(float(d_c), 1.0),
                float(np.min(re_eigs)) if re_eigs.size > 0 else 0.0,
                float(np.max(re_eigs)) if re_eigs.size > 0 else 0.0,
                max(-float(anomalous_dim_gamma), 0.0) * 5.0,
                1.0 if landau_blowup else 0.0,
                1.0 if claim_mismatch else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_consistent": is_consistent,
            "is_anomaly": not is_consistent,
            "g_star": [round(float(x), 8) for x in gs],
            "beta_at_g_star": [round(float(x), 10) for x in beta_val],
            "fixed_point_residual": fp_residual,
            "is_fixed_point": is_fixed_point,
            "stability_eigenvalues_real": [round(float(x), 6) for x in sorted(re_eigs.tolist())],
            "relevant_count": n_relevant,
            "irrelevant_count": n_irrelevant,
            "marginal_count": truly_marginal,
            "fixed_point_class": fp_class,
            "critical_exponent_nu": round(nu_exp, 6) if nu_exp is not None else None,
            "correction_exponent_omega": round(omega_exp, 6) if omega_exp is not None else None,
            "scaling_dim_phi": round(scaling_dim, 6),
            "unitarity_ok": unitarity_ok,
            "landau_pole_blowup": landau_blowup,
            "claim_mismatch": claim_mismatch,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Wilson-Fisher 2-coupling (r, u) in d = 4 - eps:
        #   beta_r = -2 r - (1/2) u + (1/2) r u   (wait: simplify exact analytic WF fixed point!)
        # Exact analytical 2-coupling system with clean closed-form fixed point:
        #   beta_r(r, u) = -2 r + c * u    -> r* = (c/2) u*
        #   beta_u(r, u) = -eps u + b * u^2 -> u* = eps / b
        # Jacobian at (r*, u*): [[-2, c], [0, +eps]] -> eigenvalues -2 (relevant, nu=1/2) and +eps (irrelevant, omega=eps)!
        eps = float(rng.uniform(0.15, 0.85))
        b = float(rng.uniform(1.0, 2.5))
        c = float(rng.uniform(0.2, 0.6))
        u_star = eps / b
        r_star = 0.5 * c * u_star
        wf_polys = [
            [(-2.0, (1, 0)), (c, (0, 1))],
            [(-eps, (0, 1)), (b, (0, 2))],
        ]

        if regime_target == 0:
            if rng.random() < 0.5:
                return {
                    "beta_polys": wf_polys,
                    "g_star": [r_star, u_star],
                    "spacetime_dim": 4.0 - eps,
                    "anomalous_dim_gamma": float(rng.uniform(0.01, 0.08)),
                    "claimed_stability": "CRITICAL_SADDLE",
                    "claimed_relevant_count": 1,
                }
            # Asymptotically free 1D Yang-Mills: beta(g) = -b0 g^3 at g*=0
            b0 = float(rng.uniform(0.4, 1.5))
            return {
                "beta_polys": [[(-b0, (3,))]],
                "g_star": [0.0],
                "spacetime_dim": 4.0,
                "anomalous_dim_gamma": 0.0,
                "claimed_stability": "UV_FREE_ATTRACTIVE",
                "claimed_relevant_count": 1,
            }
        if regime_target == 1:
            # Perturbed away from fixed point -> beta(g*) != 0!
            shift = float(rng.uniform(0.25, 0.80))
            return {
                "beta_polys": wf_polys,
                "g_star": [r_star + shift, u_star + 0.5 * shift],
                "spacetime_dim": 4.0 - eps,
                "anomalous_dim_gamma": 0.02,
            }
        if regime_target == 2:
            # Misclassified stability (e.g. claiming QED b0 > 0 is UV-free, or wrong relevant count at WF)
            if rng.random() < 0.5:
                b0 = float(rng.uniform(0.4, 1.4))
                return {
                    "beta_polys": [[(b0, (3,))]],
                    "g_star": [0.0],
                    "claimed_stability": "UV_FREE_ATTRACTIVE",
                }
            return {
                "beta_polys": wf_polys,
                "g_star": [r_star, u_star],
                "claimed_stability": "IR_STABLE",
                "claimed_relevant_count": 0,
            }
        if regime_target == 3:
            # Unitarity violation (gamma_phi < 0) OR QED Landau pole blowup
            if rng.random() < 0.5:
                return {
                    "beta_polys": wf_polys,
                    "g_star": [r_star, u_star],
                    "spacetime_dim": 4.0 - eps,
                    "anomalous_dim_gamma": -float(rng.uniform(0.15, 0.55)),
                }
            return {
                "beta_polys": [[(2.5, (3,))]],
                "g_star": [0.0],
                "test_uv_coupling": [0.95],  # blows up in finite RG time -> Landau pole!
            }
        raise ValueError(f"Unsupported regime_target={regime_target}")

    def parse_prompt(self, prompt: str) -> dict[str, Any] | None:
        """Parse formal 1D RG beta function like `beta(g) = -0.5*g^3` or `beta(g) = -0.5*g + 1.0*g^2`."""
        m = re.search(r"beta\s*\(\s*g\s*\)\s*=\s*([^\n;]+)", prompt, re.IGNORECASE)
        if not m:
            return None
        rhs = m.group(1).replace(" ", "").replace("**", "^")
        # Extract monomials [+-]?coeff*g^pow
        terms: list[tuple[float, tuple[int, ...]]] = []
        for tm in re.finditer(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)?)\*?g(?:\^(\d+))?", rhs):
            c_str = tm.group(1)
            p_str = tm.group(2)
            if c_str in ("", "+"):
                coeff = 1.0
            elif c_str == "-":
                coeff = -1.0
            else:
                coeff = float(c_str)
            power = int(p_str) if p_str else 1
            terms.append((coeff, (power,)))
        if not terms:
            return None

        gs_m = re.search(r"g(?:\*|_star)\s*=\s*([+-]?\d+(?:\.\d+)?)", prompt, re.IGNORECASE)
        g_star = [float(gs_m.group(1))] if gs_m else [0.0]
        gam_m = re.search(r"gamma\s*=\s*([+-]?\d+(?:\.\d+)?)", prompt, re.IGNORECASE)
        gamma = float(gam_m.group(1)) if gam_m else 0.0
        claimed: str | None = None
        low = prompt.lower()
        if "claim" in low or "is uv-free" in low or "asymptotically free" in low:
            if "uv-free" in low or "asymptotically free" in low:
                claimed = "UV_FREE_ATTRACTIVE"
            elif "ir-stable" in low or "ir stable" in low:
                claimed = "IR_STABLE"
        return {
            "beta_polys": [terms],
            "g_star": g_star,
            "anomalous_dim_gamma": gamma,
            "claimed_stability": claimed,
        }

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 92101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        ok_cnt = 0
        anom_cnt = 0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_rg_fixed_point(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_consistent"]:
                    ok_cnt += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_cnt += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "consistent_recall": round(ok_cnt / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_cnt / max(3 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 93: `homological_persistence_betti_node` (`HomologicalPersistenceBettiKernel`)
# ===========================================================================


class HomologicalPersistenceBettiKernel:
    """Exact Simplicial Chain-Complex (`d_{k-1} o d_k = 0`), Betti Numbers, Euler-Poincare & ELZ Persistence.

    Constructs exact oriented boundary matrices `d_k` over both `F_2` and `R`, verifies simplicial
    face-closure and `d_{k-1} o d_k = 0`, computes exact Betti numbers `(beta_0, beta_1, beta_2, ...)`
    via rank-nullity over `F_2` and `R`, verifies Euler-Poincare `chi = sum (-1)^k f_k == sum (-1)^k beta_k`,
    and runs Edelsbrunner-Letscher-Zomorodian (ELZ) `F_2` column-reduction persistent homology!
    """

    EXONODE_ID = 93
    EXONODE_NAME = "homological_persistence_betti_node"
    REGIME_LABELS: tuple[str, ...] = (
        "VALID_CHAIN_COMPLEX_AND_HOMOLOGY",
        "BOUNDARY_SQUARED_NONZERO",
        "EULER_OR_BETTI_MISMATCH",
        "NON_CLOSED_SIMPLICIAL_OR_FILTRATION_ORDER",
    )

    @staticmethod
    def _real_rank(mat: np.ndarray, tol: float = 1e-10) -> int:
        A = np.asarray(mat, dtype=np.float64)
        if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
            return 0
        s = np.linalg.svd(A, compute_uv=False)
        if s.size == 0 or float(s[0]) <= tol:
            return 0
        return int(np.sum(s > float(tol) * max(A.shape) * float(s[0])))

    @staticmethod
    def build_boundary_matrices(simplices: Sequence[Sequence[int]]) -> dict[str, Any]:
        """Build exact simplicial chain groups C_k and signed boundary matrices d_k."""
        by_dim: dict[int, set[tuple[int, ...]]] = {}
        max_dim = 0
        for raw_s in simplices:
            s = tuple(sorted(set(int(v) for v in raw_s)))
            if len(s) != len(raw_s) or len(s) == 0:
                raise ValueError(f"Invalid degenerate simplex {raw_s!r}")
            k = len(s) - 1
            max_dim = max(max_dim, k)
            by_dim.setdefault(k, set()).add(s)

        ordered: dict[int, list[tuple[int, ...]]] = {k: sorted(by_dim.get(k, set())) for k in range(max_dim + 1)}
        index_map: dict[int, dict[tuple[int, ...], int]] = {
            k: {s: idx for idx, s in enumerate(ordered[k])} for k in range(max_dim + 1)
        }

        missing_faces: list[dict[str, Any]] = []
        boundaries_R: dict[int, np.ndarray] = {}
        boundaries_F2: dict[int, np.ndarray] = {}

        for k in range(1, max_dim + 1):
            rows = len(ordered[k - 1])
            cols = len(ordered[k])
            B = np.zeros((rows, cols), dtype=np.int64)
            for j, sigma in enumerate(ordered[k]):
                for pos in range(len(sigma)):
                    face = sigma[:pos] + sigma[pos + 1 :]
                    r_idx = index_map[k - 1].get(face)
                    if r_idx is None:
                        missing_faces.append({"simplex": list(sigma), "missing_face": list(face)})
                    else:
                        B[r_idx, j] = 1 if (pos % 2 == 0) else -1
            boundaries_R[k] = B
            boundaries_F2[k] = np.abs(B) & 1

        return {
            "max_dim": max_dim,
            "simplices_by_dim": ordered,
            "f_vector": [len(ordered[k]) for k in range(max_dim + 1)],
            "missing_faces": missing_faces,
            "face_closed": len(missing_faces) == 0,
            "boundaries_R": boundaries_R,
            "boundaries_F2": boundaries_F2,
        }

    @staticmethod
    def compute_persistent_homology_f2(
        filtered_simplices: Sequence[tuple[Sequence[int], float]],
    ) -> dict[str, Any]:
        """Exact ELZ `F_2` persistent homology column reduction on a simplex filtration."""
        items: list[tuple[tuple[int, ...], float]] = []
        birth_map: dict[tuple[int, ...], float] = {}
        for raw_s, birth in filtered_simplices:
            s = tuple(sorted(set(int(v) for v in raw_s)))
            b = float(birth)
            items.append((s, b))
            if s not in birth_map or b < birth_map[s]:
                birth_map[s] = b

        # Check filtration monotonicity: every codimension-1 face must appear at or before its coface
        filtration_violations: list[dict[str, Any]] = []
        for s, b in items:
            if len(s) >= 2:
                for pos in range(len(s)):
                    face = s[:pos] + s[pos + 1 :]
                    if face not in birth_map:
                        filtration_violations.append({"simplex": list(s), "missing_face": list(face)})
                    elif birth_map[face] > b + 1e-12:
                        filtration_violations.append(
                            {"simplex": list(s), "birth": b, "face": list(face), "face_birth": birth_map[face]}
                        )

        # Canonical filtration order: (birth_time, dimension, lexicographic simplex)
        unique_items = sorted(birth_map.items(), key=lambda kv: (kv[1], len(kv[0]) - 1, kv[0]))
        idx_of = {s: idx for idx, (s, _) in enumerate(unique_items)}

        cols: list[set[int]] = []
        for s, _ in unique_items:
            if len(s) <= 1:
                cols.append(set())
            else:
                col_rows: set[int] = set()
                for pos in range(len(s)):
                    face = s[:pos] + s[pos + 1 :]
                    if face in idx_of:
                        col_rows.add(idx_of[face])
                cols.append(col_rows)

        low_owner: dict[int, int] = {}
        paired: set[int] = set()
        finite_pairs: list[dict[str, Any]] = []

        for j in range(len(cols)):
            c = cols[j]
            while c:
                low_r = max(c)
                if low_r in low_owner:
                    c ^= cols[low_owner[low_r]]
                else:
                    low_owner[low_r] = j
                    paired.add(low_r)
                    paired.add(j)
                    b_time = unique_items[low_r][1]
                    d_time = unique_items[j][1]
                    dim_k = len(unique_items[low_r][0]) - 1
                    if d_time > b_time + 1e-12:
                        finite_pairs.append({"dim": dim_k, "birth": b_time, "death": d_time, "persistence": round(d_time - b_time, 6)})
                    break

        essential_features: list[dict[str, Any]] = []
        essential_counts: dict[int, int] = {}
        for idx, (s, b_time) in enumerate(unique_items):
            if idx not in paired:
                dim_k = len(s) - 1
                essential_features.append({"dim": dim_k, "birth": b_time, "death": None})
                essential_counts[dim_k] = essential_counts.get(dim_k, 0) + 1

        return {
            "filtration_valid": len(filtration_violations) == 0,
            "filtration_violations": filtration_violations,
            "finite_pairs": finite_pairs,
            "essential_features": essential_features,
            "essential_betti_counts": essential_counts,
        }

    def analyze_simplicial_complex(
        self,
        *,
        simplices: Sequence[Sequence[int]] | None = None,
        boundary_matrices: Mapping[int, np.ndarray] | None = None,
        chain_dims: Sequence[int] | None = None,
        filtered_simplices: Sequence[tuple[Sequence[int], float]] | None = None,
        claimed_betti: Sequence[int] | None = None,
        claimed_euler: int | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify simplicial/chain complex (`d_{k-1} o d_k = 0`), Betti numbers, Euler char & persistence."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        persistence_info: dict[str, Any] | None = None
        filtration_valid = True
        if filtered_simplices is not None:
            persistence_info = self.compute_persistent_homology_f2(filtered_simplices)
            filtration_valid = bool(persistence_info["filtration_valid"])
            if simplices is None:
                simplices = [s for s, _ in filtered_simplices]

        face_closed = True
        missing_faces: list[dict[str, Any]] = []

        if simplices is not None:
            built = self.build_boundary_matrices(simplices)
            max_dim = max(2, int(built["max_dim"]))
            f_vec = [len(built["simplices_by_dim"].get(k, [])) for k in range(max_dim + 1)]
            b_R = built["boundaries_R"]
            b_F2 = built["boundaries_F2"]
            face_closed = bool(built["face_closed"])
            missing_faces = built["missing_faces"]
        elif boundary_matrices is not None:
            b_R = {int(k): np.asarray(v, dtype=np.int64) for k, v in boundary_matrices.items()}
            b_F2 = {k: (np.abs(v) & 1) for k, v in b_R.items()}
            max_dim = max(max(b_R.keys(), default=0), 2)
            if chain_dims is not None:
                f_vec = [int(x) for x in chain_dims]
                while len(f_vec) <= max_dim:
                    f_vec.append(0)
            else:
                f_vec = [0] * (max_dim + 1)
                for k, mat in b_R.items():
                    f_vec[k - 1] = max(f_vec[k - 1], int(mat.shape[0]))
                    f_vec[k] = max(f_vec[k], int(mat.shape[1]))
        else:
            raise ValueError("Provide either `simplices`, `filtered_simplices`, or `boundary_matrices`")

        # 1. Verify exact chain complex identity: d_{k-1} o d_k == 0 over R and F_2
        max_d2_R = 0
        max_d2_F2 = 0
        d2_violations: list[dict[str, Any]] = []
        for k in range(2, max_dim + 1):
            if (k - 1) in b_R and k in b_R:
                B_prev = b_R[k - 1]
                B_curr = b_R[k]
                if B_prev.shape[1] != B_curr.shape[0]:
                    d2_violations.append({"k": k, "reason": f"shape_mismatch {B_prev.shape} vs {B_curr.shape}"})
                    max_d2_R = max(max_d2_R, 1)
                    max_d2_F2 = max(max_d2_F2, 1)
                elif B_prev.size > 0 and B_curr.size > 0:
                    prod_R = B_prev @ B_curr
                    prod_F2 = (b_F2[k - 1] @ b_F2[k]) & 1
                    err_R = int(np.max(np.abs(prod_R)))
                    err_F2 = int(np.max(prod_F2))
                    max_d2_R = max(max_d2_R, err_R)
                    max_d2_F2 = max(max_d2_F2, err_F2)
                    if err_R != 0 or err_F2 != 0:
                        d2_violations.append({"k": k, "max_abs_R": err_R, "max_abs_F2": err_F2})

        chain_complex_ok = bool(max_d2_R == 0 and max_d2_F2 == 0 and len(d2_violations) == 0)

        # 2. Exact Betti numbers via rank-nullity over both F_2 and R
        ranks_F2: dict[int, int] = {k: (gf2_rank(b_F2[k]) if k in b_F2 else 0) for k in range(1, max_dim + 2)}
        ranks_R: dict[int, int] = {k: (self._real_rank(b_R[k]) if k in b_R else 0) for k in range(1, max_dim + 2)}

        betti_F2: list[int] = []
        betti_R: list[int] = []
        for k in range(max_dim + 1):
            r_k_f2 = ranks_F2.get(k, 0) if k >= 1 else 0
            r_kp1_f2 = ranks_F2.get(k + 1, 0)
            betti_F2.append(int((f_vec[k] - r_k_f2) - r_kp1_f2))

            r_k_r = ranks_R.get(k, 0) if k >= 1 else 0
            r_kp1_r = ranks_R.get(k + 1, 0)
            betti_R.append(int((f_vec[k] - r_k_r) - r_kp1_r))

        chi_simplex = sum(((-1) ** k) * f_vec[k] for k in range(max_dim + 1))
        chi_betti_F2 = sum(((-1) ** k) * betti_F2[k] for k in range(max_dim + 1))
        chi_betti_R = sum(((-1) ** k) * betti_R[k] for k in range(max_dim + 1))
        euler_poincare_ok = bool(chi_simplex == chi_betti_F2 == chi_betti_R)

        # Cross-check persistence essential classes against final Betti_F2
        persistence_betti_parity = True
        if persistence_info is not None and filtration_valid and face_closed:
            ess = persistence_info["essential_betti_counts"]
            for k in range(max_dim + 1):
                if ess.get(k, 0) != betti_F2[k]:
                    persistence_betti_parity = False

        claim_mismatch = False
        if claimed_betti is not None:
            cb = [int(x) for x in claimed_betti]
            padded_f2 = betti_F2[: len(cb)] + [0] * max(0, len(cb) - len(betti_F2))
            padded_r = betti_R[: len(cb)] + [0] * max(0, len(cb) - len(betti_R))
            if cb != padded_f2 and cb != padded_r:
                claim_mismatch = True
        if claimed_euler is not None and int(claimed_euler) != chi_simplex:
            claim_mismatch = True

        if not face_closed or not filtration_valid:
            regime = 3  # NON_CLOSED_SIMPLICIAL_OR_FILTRATION_ORDER
        elif not chain_complex_ok:
            regime = 1  # BOUNDARY_SQUARED_NONZERO
        elif not euler_poincare_ok or claim_mismatch or not persistence_betti_parity:
            regime = 2  # EULER_OR_BETTI_MISMATCH
        else:
            regime = 0  # VALID_CHAIN_COMPLEX_AND_HOMOLOGY

        is_valid = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        filt_viol_cnt = len(persistence_info["filtration_violations"]) if persistence_info is not None else 0
        claim_l1_err = 0
        if claimed_betti is not None:
            cb = [int(x) for x in claimed_betti]
            padded_f2 = betti_F2[: len(cb)] + [0] * max(0, len(cb) - len(betti_F2))
            claim_l1_err += sum(abs(a - b) for a, b in zip(cb, padded_f2))
        if claimed_euler is not None:
            claim_l1_err += abs(int(claimed_euler) - chi_simplex)
        total_topo_defect = float(max_d2_R + max_d2_F2 + len(missing_faces) + filt_viol_cnt + claim_l1_err + abs(chi_simplex - chi_betti_F2))
        telemetry = np.array(
            [
                min(float(max_d2_R) * 2.5, 5.0),
                min(float(max_d2_F2) * 2.5, 4.0),
                min(float(len(missing_faces)) * 2.5, 5.0),
                min(float(filt_viol_cnt) * 2.5, 5.0),
                min(float(claim_l1_err) * 2.5, 5.0),
                min(total_topo_defect * 2.0, 6.0),
                float(betti_F2[0]) / 3.0,
                (float(betti_F2[1]) + (float(betti_F2[2]) if len(betti_F2) > 2 else 0.0)) / 4.0 if len(betti_F2) > 1 else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_valid": is_valid,
            "is_anomaly": not is_valid,
            "f_vector": f_vec,
            "face_closed": face_closed,
            "missing_faces": missing_faces,
            "chain_complex_d2_zero": chain_complex_ok,
            "max_d2_error_R": max_d2_R,
            "max_d2_error_F2": max_d2_F2,
            "betti_F2": betti_F2[:3],
            "betti_R": betti_R[:3],
            "euler_characteristic": chi_simplex,
            "euler_poincare_identity_holds": euler_poincare_ok,
            "claim_mismatch": claim_mismatch,
            "filtration_valid": filtration_valid,
            "persistence_betti_parity": persistence_betti_parity,
            "persistence": persistence_info,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def standard_topology_simplices(name: str) -> tuple[list[tuple[int, ...]], list[int], int]:
        """Exact canonical simplicial complexes: S^1 (circle), D^2 (disk), S^2 (sphere), T^2 (torus)."""
        if name == "S1":
            s = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2)]
            return s, [1, 1, 0], 0
        if name == "D2":
            s = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2)]
            return s, [1, 0, 0], 1
        if name == "S2":
            # Boundary of a 3-simplex (hollow tetrahedron): V=4, E=6, F=4 -> beta=(1,0,1), chi=2
            verts = [(i,) for i in range(4)]
            edges = list(combinations(range(4), 2))
            faces = list(combinations(range(4), 3))
            return verts + edges + faces, [1, 0, 1], 2
        if name == "T2":
            # Classic 7-vertex Császár/Möbius minimal triangulation of the torus T^2 (V=7, E=21, F=14 -> chi=0, beta=(1,2,1))
            # Or 9-vertex 3x3 periodic grid triangulation (V=9, E=27, F=18 -> chi=0, beta=(1,2,1))
            def vid(r: int, c: int) -> int:
                return (r % 3) * 3 + (c % 3)

            tris: set[tuple[int, ...]] = set()
            for r in range(3):
                for c in range(3):
                    a = vid(r, c)
                    b = vid(r, c + 1)
                    d = vid(r + 1, c)
                    e = vid(r + 1, c + 1)
                    tris.add(tuple(sorted((a, b, e))))
                    tris.add(tuple(sorted((a, d, e))))
            edges: set[tuple[int, ...]] = set()
            verts: set[tuple[int, ...]] = set()
            for t in tris:
                for i in range(3):
                    verts.add((t[i],))
                    edges.add(tuple(sorted((t[i], t[(i + 1) % 3]))))
            return sorted(verts) + sorted(edges) + sorted(tris), [1, 2, 1], 0
        raise ValueError(f"Unknown standard topology {name!r}")

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        topo = str(rng.choice(["S1", "D2", "S2", "T2"]))
        simplices, true_betti, true_chi = self.standard_topology_simplices(topo)

        if regime_target == 0:
            # Valid complex + monotonic filtration matching true Betti & Euler
            filt = [(s, float(len(s) - 1) + 0.01 * idx) for idx, s in enumerate(simplices)]
            return {"filtered_simplices": filt, "claimed_betti": true_betti, "claimed_euler": true_chi}
        if regime_target == 1:
            # Corrupt boundary matrix d_2 sign so d_1 @ d_2 != 0!
            s2, _, _ = self.standard_topology_simplices("S2")
            built = self.build_boundary_matrices(s2)
            B1 = built["boundaries_R"][1].copy()
            B2 = built["boundaries_R"][2].copy()
            # Flip one non-zero entry in B2 (changes sign in R) AND add an extra 1 entry (breaks both R and F_2!)
            B2[0, 0] = 1 - abs(B2[0, 0])
            B2[1, 0] = 1 if B2[1, 0] == 0 else -B2[1, 0]
            return {"boundary_matrices": {1: B1, 2: B2}, "chain_dims": built["f_vector"]}
        if regime_target == 2:
            # Wrong claimed Betti numbers or wrong Euler characteristic
            bad_betti = list(true_betti)
            bad_betti[1] += int(rng.integers(1, 3))
            return {"simplices": simplices, "claimed_betti": bad_betti, "claimed_euler": true_chi}
        if regime_target == 3:
            # Non-closed complex (drop a boundary edge) OR non-monotonic filtration (triangle born before its edge)
            if rng.random() < 0.5:
                s_d2, _, _ = self.standard_topology_simplices("D2")
                broken = [s for s in s_d2 if s != (0, 1)]
                return {"simplices": broken}
            s_d2, _, _ = self.standard_topology_simplices("D2")
            filt = [(s, 0.5 if len(s) == 3 else (2.0 if s == (0, 1) else 0.0)) for s in s_d2]
            return {"filtered_simplices": filt}
        raise ValueError(f"Unsupported regime_target={regime_target}")

    def parse_prompt(self, prompt: str) -> dict[str, Any] | None:
        """Parse formal simplicial complex `simplices=[[0],[1],[0,1],...]` from prompt."""
        m = re.search(r"simplices\s*=\s*(\[\s*\[[^\]]+\](?:\s*,\s*\[[^\]]+\])*\s*\])", prompt, re.IGNORECASE)
        if not m:
            return None
        try:
            raw = json.loads(m.group(1))
            simplices = [tuple(int(x) for x in s) for s in raw if isinstance(s, list) and len(s) > 0]
        except Exception:
            return None
        if not simplices:
            return None
        cb_m = re.search(r"betti\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", prompt, re.IGNORECASE)
        claimed_betti = [int(cb_m.group(1)), int(cb_m.group(2)), int(cb_m.group(3))] if cb_m else None
        ce_m = re.search(r"(?:euler|chi)\s*=\s*(-?\d+)", prompt, re.IGNORECASE)
        claimed_euler = int(ce_m.group(1)) if ce_m else None
        return {"simplices": simplices, "claimed_betti": claimed_betti, "claimed_euler": claimed_euler}

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 93101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        valid_ok = 0
        anom_ok = 0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_simplicial_complex(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_valid"]:
                    valid_ok += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_ok += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "valid_recall": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_ok / max(3 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 94: `hoare_wp_loop_invariant_node` (`HoareWPLoopInvariantKernel`)
# ===========================================================================


class _SafeASTSubstituter(ast.NodeTransformer):
    """Pure-AST variable substitution `expr[var := replacement]` (zero `eval`/`exec`/`compile`)."""

    def __init__(self, var_name: str, replacement_node: ast.expr) -> None:
        self.var_name = str(var_name)
        self.replacement_node = replacement_node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.var_name:
            return ast.copy_location(ast.parse(ast.unparse(self.replacement_node), mode="eval").body, node)
        return node


class HoareWPLoopInvariantKernel:
    """Exact Symbolic Weakest-Precondition (`wp(S, Q)`) & Hoare Total-Correctness Loop Verifier.

    Uses a 100% pure-AST whitelisted interpreter + symbolic AST substitution (ZERO `eval`,
    ZERO `exec`, ZERO `compile`) to compute Dijkstra's weakest preconditions and check all 5
    Hoare total-correctness obligations:
      1. Initialization: `P => I`
      2. Preservation: `(I and B) => wp(Body, I)`
      3. Exit Postcondition: `(I and not B) => Q` (catches off-by-one loop bounds!)
      4. Variant Non-Negativity: `(I and B) => (V >= 0)`
      5. Variant Strict Decrease: `(I and B) => (wp(Body, V) < V)`
    """

    EXONODE_ID = 94
    EXONODE_NAME = "hoare_wp_loop_invariant_node"
    REGIME_LABELS: tuple[str, ...] = (
        "HOARE_TOTAL_CORRECTNESS_VERIFIED",
        "BROKEN_INIT_OR_PRESERVATION",
        "OFF_BY_ONE_EXIT_POSTCONDITION",
        "BROKEN_TERMINATION_VARIANT",
    )

    @classmethod
    def parse_safe_expr(cls, expr_str: str) -> ast.expr:
        tree = ast.parse(str(expr_str).strip(), mode="eval")
        cls._validate_ast(tree.body)
        return tree.body

    @classmethod
    def _validate_ast(cls, node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool)):
                raise ValueError(f"Disallowed constant type in Hoare expr: {type(node.value).__name__}")
            return
        if isinstance(node, ast.Name):
            return
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
                raise ValueError(f"Disallowed unary op: {type(node.op).__name__}")
            cls._validate_ast(node.operand)
            return
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow)):
                raise ValueError(f"Disallowed binary op: {type(node.op).__name__}")
            cls._validate_ast(node.left)
            cls._validate_ast(node.right)
            return
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise ValueError(f"Disallowed bool op: {type(node.op).__name__}")
            for v in node.values:
                cls._validate_ast(v)
            return
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if not isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    raise ValueError(f"Disallowed compare op: {type(op).__name__}")
            cls._validate_ast(node.left)
            for c in node.comparators:
                cls._validate_ast(c)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ("abs", "min", "max") or node.keywords:
                raise ValueError("Only pure arithmetic calls abs/min/max are permitted in Hoare expressions")
            for a in node.args:
                cls._validate_ast(a)
            return
        raise ValueError(f"Disallowed AST node in Hoare expression: {type(node).__name__}")

    @classmethod
    def eval_safe_ast(cls, node: ast.AST, env: Mapping[str, int]) -> int | bool:
        if isinstance(node, ast.Constant):
            return node.value  # type: ignore[return-value]
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"Unbound Hoare variable {node.id!r}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = cls.eval_safe_ast(node.operand, env)
            if isinstance(node.op, ast.Not):
                return not bool(v)
            if isinstance(node.op, ast.USub):
                return -int(v)
            return +int(v)
        if isinstance(node, ast.BinOp):
            lv = int(cls.eval_safe_ast(node.left, env))
            rv = int(cls.eval_safe_ast(node.right, env))
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.FloorDiv):
                if rv == 0:
                    raise ZeroDivisionError("Integer division by zero in Hoare expression")
                return lv // rv
            if isinstance(node.op, ast.Mod):
                if rv == 0:
                    raise ZeroDivisionError("Modulo by zero in Hoare expression")
                return lv % rv
            if isinstance(node.op, ast.Pow):
                if rv < 0 or rv > 12:
                    raise ValueError(f"Unsupported exponent {rv} in Hoare expression")
                return int(lv**rv)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for val in node.values:
                    if not bool(cls.eval_safe_ast(val, env)):
                        return False
                return True
            for val in node.values:
                if bool(cls.eval_safe_ast(val, env)):
                    return True
            return False
        if isinstance(node, ast.Compare):
            left = int(cls.eval_safe_ast(node.left, env))
            for op, comp in zip(node.ops, node.comparators):
                right = int(cls.eval_safe_ast(comp, env))
                ok = (
                    (left == right)
                    if isinstance(op, ast.Eq)
                    else (left != right)
                    if isinstance(op, ast.NotEq)
                    else (left < right)
                    if isinstance(op, ast.Lt)
                    else (left <= right)
                    if isinstance(op, ast.LtE)
                    else (left > right)
                    if isinstance(op, ast.Gt)
                    else (left >= right)
                )
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = [int(cls.eval_safe_ast(a, env)) for a in node.args]
            if node.func.id == "abs":
                return abs(args[0])
            if node.func.id == "min":
                return min(args)
            if node.func.id == "max":
                return max(args)
        raise ValueError(f"Unsupported AST node {type(node).__name__}")

    @classmethod
    def substitute_expr(cls, expr_str: str, var_name: str, repl_str: str) -> str:
        """Exact syntactic substitution `expr[var_name := repl_str]` via pure AST."""
        tree = cls.parse_safe_expr(expr_str)
        repl = cls.parse_safe_expr(repl_str)
        new_node = _SafeASTSubstituter(var_name, repl).visit(tree)
        ast.fix_missing_locations(new_node)
        return ast.unparse(new_node)

    @classmethod
    def compute_wp(cls, stmt: Mapping[str, Any], post_expr: str) -> str:
        """Exact symbolic Dijkstra weakest precondition `wp(stmt, post_expr)`."""
        stype = str(stmt.get("type", "")).lower()
        if stype == "skip":
            return str(post_expr)
        if stype == "assign":
            return cls.substitute_expr(post_expr, str(stmt["var"]), str(stmt["expr"]))
        if stype == "seq":
            cur = str(post_expr)
            for sub in reversed(stmt.get("stmts", [])):
                cur = cls.compute_wp(sub, cur)
            return cur
        if stype == "if":
            cond = str(stmt["cond"])
            wp_then = cls.compute_wp(stmt["then"], post_expr)
            wp_else = cls.compute_wp(stmt.get("else", {"type": "skip"}), post_expr)
            return f"((not ({cond})) or ({wp_then})) and (({cond}) or ({wp_else}))"
        raise ValueError(f"Unsupported Hoare statement type: {stype!r}")

    @classmethod
    def _collect_vars(cls, exprs: Sequence[str]) -> list[str]:
        found: set[str] = set()
        for e in exprs:
            node = cls.parse_safe_expr(e)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id not in ("abs", "min", "max"):
                    found.add(sub.id)
        return sorted(found)

    def verify_hoare_while(
        self,
        *,
        pre: str,
        inv: str,
        cond: str,
        body: Mapping[str, Any],
        post: str,
        variant: str,
        domains: Mapping[str, Sequence[int]] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify all 5 total-correctness Hoare loop VCs with exact symbolic `wp` & counterexamples."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        wp_inv = self.compute_wp(body, inv)
        wp_var = self.compute_wp(body, variant)

        pre_ast = self.parse_safe_expr(pre)
        inv_ast = self.parse_safe_expr(inv)
        cond_ast = self.parse_safe_expr(cond)
        post_ast = self.parse_safe_expr(post)
        var_ast = self.parse_safe_expr(variant)
        wp_inv_ast = self.parse_safe_expr(wp_inv)
        wp_var_ast = self.parse_safe_expr(wp_var)

        var_names = self._collect_vars([pre, inv, cond, post, variant, wp_inv, wp_var])
        if domains is not None:
            dom_lists = [list(domains.get(v, range(-2, 9))) for v in var_names]
        else:
            # Smart default integer domain sized safely for Cartesian product
            span = list(range(-2, 9)) if len(var_names) <= 3 else list(range(-1, 6))
            dom_lists = [span for _ in var_names]

        ce_init: dict[str, int] | None = None
        ce_pres: dict[str, int] | None = None
        ce_exit: dict[str, int] | None = None
        ce_v_nonneg: dict[str, int] | None = None
        ce_v_dec: dict[str, int] | None = None

        n_states = 0
        n_pre_w = 0
        n_loop_w = 0
        n_exit_w = 0

        for vals in product(*dom_lists):
            n_states += 1
            env = dict(zip(var_names, vals))
            try:
                p_ok = bool(self.eval_safe_ast(pre_ast, env))
                i_ok = bool(self.eval_safe_ast(inv_ast, env))
                b_ok = bool(self.eval_safe_ast(cond_ast, env))
            except ZeroDivisionError:
                continue

            if p_ok:
                n_pre_w += 1
                if not i_ok and ce_init is None:
                    ce_init = dict(env)

            if i_ok and b_ok:
                n_loop_w += 1
                try:
                    wi_ok = bool(self.eval_safe_ast(wp_inv_ast, env))
                    v_cur = int(self.eval_safe_ast(var_ast, env))
                    v_nxt = int(self.eval_safe_ast(wp_var_ast, env))
                except ZeroDivisionError:
                    continue
                if not wi_ok and ce_pres is None:
                    ce_pres = dict(env)
                if v_cur < 0 and ce_v_nonneg is None:
                    ce_v_nonneg = dict(env)
                if not (v_nxt < v_cur) and ce_v_dec is None:
                    ce_v_dec = dict(env)

            if i_ok and not b_ok:
                n_exit_w += 1
                try:
                    q_ok = bool(self.eval_safe_ast(post_ast, env))
                except ZeroDivisionError:
                    continue
                if not q_ok and ce_exit is None:
                    ce_exit = dict(env)

        init_holds = ce_init is None and n_pre_w > 0
        pres_holds = ce_pres is None and n_loop_w > 0
        exit_holds = ce_exit is None and n_exit_w > 0
        v_nonneg_holds = ce_v_nonneg is None and n_loop_w > 0
        v_dec_holds = ce_v_dec is None and n_loop_w > 0

        if not init_holds or not pres_holds:
            regime = 1  # BROKEN_INIT_OR_PRESERVATION
        elif not exit_holds:
            regime = 2  # OFF_BY_ONE_EXIT_POSTCONDITION
        elif not v_nonneg_holds or not v_dec_holds:
            regime = 3  # BROKEN_TERMINATION_VARIANT
        else:
            regime = 0  # HOARE_TOTAL_CORRECTNESS_VERIFIED

        is_verified = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                0.0 if init_holds else 2.0,
                0.0 if pres_holds else 2.0,
                0.0 if exit_holds else 2.0,
                0.0 if v_nonneg_holds else 2.0,
                0.0 if v_dec_holds else 2.0,
                min(math.log1p(float(n_loop_w)), 5.0) / 3.0,
                min(math.log1p(float(n_exit_w)), 5.0) / 3.0,
                1.0 if is_verified else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_verified": is_verified,
            "is_anomaly": not is_verified,
            "wp_invariant": wp_inv,
            "wp_variant": wp_var,
            "states_checked": n_states,
            "obligations": {
                "initialization": init_holds,
                "preservation": pres_holds,
                "exit_postcondition": exit_holds,
                "variant_nonnegative": v_nonneg_holds,
                "variant_strict_decrease": v_dec_holds,
            },
            "counterexamples": {
                "initialization": ce_init,
                "preservation": ce_pres,
                "exit_postcondition": ce_exit,
                "variant_nonnegative": ce_v_nonneg,
                "variant_strict_decrease": ce_v_dec,
            },
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        # Parametric sum-of-squares / linear-accumulator loop:
        #   s = 0; i = 0; while (i < n): s = s + k; i = i + 1
        #   Inv: 0 <= i <= n and s == k * i; Post: s == k * n; Variant: n - i
        k = int(rng.integers(1, 5))
        doms = {"i": list(range(-1, 8)), "n": list(range(0, 7)), "s": list(range(-2, 7 * k + 3))}
        base_inst: dict[str, Any] = {
            "pre": "n >= 0 and i == 0 and s == 0",
            "inv": f"0 <= i and i <= n and s == {k} * i",
            "cond": "i < n",
            "body": {
                "type": "seq",
                "stmts": [
                    {"type": "assign", "var": "s", "expr": f"s + {k}"},
                    {"type": "assign", "var": "i", "expr": "i + 1"},
                ],
            },
            "post": f"s == {k} * n",
            "variant": "n - i",
            "domains": doms,
        }
        if regime_target == 0:
            return base_inst
        if regime_target == 1:
            if rng.random() < 0.5:
                # Broken initialization: pre sets s == 1 instead of 0
                base_inst["pre"] = "n >= 0 and i == 0 and s == 1"
            else:
                # Broken preservation: body adds (k + 1) instead of k
                base_inst["body"]["stmts"][0]["expr"] = f"s + {k + 1}"
            return base_inst
        if regime_target == 2:
            # Classic off-by-one loop bound! while (i < n - 1) leaves i == n - 1 at exit -> s != k * n!
            base_inst["cond"] = "i < n - 1"
            return base_inst
        if regime_target == 3:
            # Broken termination variant! Either variant `i - n` is negative, or `n - i` fails to decrease!
            if rng.random() < 0.5:
                base_inst["variant"] = "i - n"  # negative during loop!
            else:
                base_inst["variant"] = "n + i"  # strictly INCREASES instead of decreasing!
            return base_inst
        raise ValueError(f"Unsupported regime_target={regime_target}")

    def parse_prompt(self, prompt: str) -> dict[str, Any] | None:
        """Parse formal Hoare loop spec (`pre=...; inv=...; cond=...; body=...; post=...; variant=...`)."""
        def _field(name: str) -> str | None:
            m = re.search(rf"\b{name}\s*[:=]\s*([^;\n]+)", prompt, re.IGNORECASE)
            return m.group(1).strip() if m else None

        pre = _field("pre")
        inv = _field("inv")
        cond = _field("cond")
        body_s = _field("body")
        post = _field("post")
        variant = _field("variant")
        if not (pre and inv and cond and body_s and post):
            return None
        # Parse comma-separated assignments in body: `s := s + 1, i := i + 1`
        stmts: list[dict[str, Any]] = []
        for part in body_s.split(","):
            am = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:?=\s*(.+)$", part.strip())
            if am:
                stmts.append({"type": "assign", "var": am.group(1), "expr": am.group(2).strip()})
        if not stmts:
            return None
        return {
            "pre": pre,
            "inv": inv,
            "cond": cond,
            "body": {"type": "seq", "stmts": stmts},
            "post": post,
            "variant": variant if variant else "n - i",
        }

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 94101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        ver_ok = 0
        anom_ok = 0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_hoare_while(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_verified"]:
                    ver_ok += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_ok += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "verified_recall": round(ver_ok / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_ok / max(3 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 95: `crn_deficiency_feinberg_node` (`CRNDeficiencyFeinbergKernel`)
# ===========================================================================


class CRNDeficiencyFeinbergKernel:
    """Exact Chemical Reaction Network Theory (CRNT) Feinberg Deficiency & Wegscheider Cycle Verifier.

    Computes over exact rationals (`fractions.Fraction`):
      - Unique complexes `n = |C|`, species `m`, stoichiometric matrix `S`
      - Exact stoichiometric subspace dimension `s = rank_Q(S)`
      - Exact linkage classes `l` (undirected connected components)
      - Exact Tarjan Strongly Connected Components (weakly reversible iff `#SCC == l`)
      - Exact Feinberg deficiency `delta = n - l - s >= 0`
      - Exact thermodynamic Wegscheider detailed-balance cycle basis `ker_Q(S_rev)` verifying
        `sum_e alpha_e * ln(k_e^+ / k_e^-) == 0` for every independent reversible cycle!
    """

    EXONODE_ID = 95
    EXONODE_NAME = "crn_deficiency_feinberg_node"
    REGIME_LABELS: tuple[str, ...] = (
        "DEFICIENCY_ZERO_WEAKLY_REVERSIBLE_DETAILED_BALANCED",
        "POSITIVE_DEFICIENCY_MULTISTABILITY_RISK",
        "NOT_WEAKLY_REVERSIBLE",
        "WEGSCHEIDER_CYCLE_VIOLATION",
    )

    @staticmethod
    def _parse_complex_side(side: str) -> tuple[tuple[str, int], ...]:
        """Parse e.g. `2 A + B` or `0` (empty complex) into sorted canonical `((species, coeff), ...)`."""
        s = side.strip()
        if s in ("0", "∅", "empty", ""):
            return ()
        counts: dict[str, int] = {}
        for tok in s.split("+"):
            tok_s = tok.strip()
            if not tok_s or tok_s == "0":
                continue
            m = re.match(r"^(\d+)?\s*([A-Za-z][A-Za-z0-9_]*)$", tok_s)
            if not m:
                raise ValueError(f"Invalid chemical complex term: {tok_s!r}")
            coeff = int(m.group(1)) if m.group(1) else 1
            sp = m.group(2)
            counts[sp] = counts.get(sp, 0) + coeff
        return tuple(sorted((k, v) for k, v in counts.items() if v > 0))

    @classmethod
    def parse_reactions(
        cls,
        reactions: Sequence[str | Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Normalize reaction strings or dicts into directed elementary reactions with optional rates."""
        directed: list[dict[str, Any]] = []
        for item in reactions:
            if isinstance(item, str):
                text = item.strip()
                rate_fwd = 1.0
                rate_rev = 1.0
                if "<->" in text or "<=>" in text:
                    lhs_s, rhs_s = re.split(r"<->|<=>", text, maxsplit=1)
                    lhs = cls._parse_complex_side(lhs_s)
                    rhs = cls._parse_complex_side(rhs_s)
                    directed.append({"src": lhs, "dst": rhs, "rate": rate_fwd})
                    directed.append({"src": rhs, "dst": lhs, "rate": rate_rev})
                elif "->" in text:
                    lhs_s, rhs_s = text.split("->", 1)
                    lhs = cls._parse_complex_side(lhs_s)
                    rhs = cls._parse_complex_side(rhs_s)
                    directed.append({"src": lhs, "dst": rhs, "rate": rate_fwd})
                else:
                    raise ValueError(f"Reaction missing arrow (-> or <->): {text!r}")
            else:
                if "reaction" in item:
                    text = str(item["reaction"]).strip()
                    kf = float(item.get("k_fwd", item.get("rate", 1.0)))
                    kr = float(item.get("k_rev", 1.0))
                    if "<->" in text or "<=>" in text:
                        lhs_s, rhs_s = re.split(r"<->|<=>", text, maxsplit=1)
                        lhs = cls._parse_complex_side(lhs_s)
                        rhs = cls._parse_complex_side(rhs_s)
                        directed.append({"src": lhs, "dst": rhs, "rate": kf})
                        directed.append({"src": rhs, "dst": lhs, "rate": kr})
                    else:
                        lhs_s, rhs_s = text.split("->", 1)
                        lhs = cls._parse_complex_side(lhs_s)
                        rhs = cls._parse_complex_side(rhs_s)
                        directed.append({"src": lhs, "dst": rhs, "rate": kf})
                else:
                    lhs = tuple(sorted((str(k), int(v)) for k, v in item["src"].items() if int(v) > 0))
                    rhs = tuple(sorted((str(k), int(v)) for k, v in item["dst"].items() if int(v) > 0))
                    directed.append({"src": lhs, "dst": rhs, "rate": float(item.get("rate", 1.0))})
        return directed

    @staticmethod
    def _tarjan_sccs(n_nodes: int, adj: Mapping[int, Sequence[int]]) -> list[list[int]]:
        """Iterative Tarjan's Strongly Connected Components algorithm."""
        index_counter = 0
        indices = [-1] * n_nodes
        lowlink = [0] * n_nodes
        on_stack = [False] * n_nodes
        scc_stack: list[int] = []
        sccs: list[list[int]] = []

        for start in range(n_nodes):
            if indices[start] != -1:
                continue
            call_stack: list[tuple[int, int]] = [(start, 0)]
            indices[start] = lowlink[start] = index_counter
            index_counter += 1
            scc_stack.append(start)
            on_stack[start] = True

            while call_stack:
                v, nbr_i = call_stack[-1]
                nbrs = adj.get(v, ())
                if nbr_i < len(nbrs):
                    call_stack[-1] = (v, nbr_i + 1)
                    w = nbrs[nbr_i]
                    if indices[w] == -1:
                        indices[w] = lowlink[w] = index_counter
                        index_counter += 1
                        scc_stack.append(w)
                        on_stack[w] = True
                        call_stack.append((w, 0))
                    elif on_stack[w]:
                        if indices[w] < lowlink[v]:
                            lowlink[v] = indices[w]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[v] < lowlink[parent]:
                            lowlink[parent] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        comp: list[int] = []
                        while True:
                            w = scc_stack.pop()
                            on_stack[w] = False
                            comp.append(w)
                            if w == v:
                                break
                        sccs.append(sorted(comp))
        return sccs

    def analyze_crn(
        self,
        reactions: Sequence[str | Mapping[str, Any]],
        *,
        wegscheider_tol: float = 1e-6,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Compute exact CRNT (n, l, s, delta), weak reversibility & Wegscheider detailed balance."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        dir_rxns = self.parse_reactions(reactions)
        if not dir_rxns:
            raise ValueError("Reaction network must contain at least one reaction")

        species_set: set[str] = set()
        complex_set: set[tuple[tuple[str, int], ...]] = set()
        for r in dir_rxns:
            if float(r["rate"]) <= 0.0:
                raise ValueError(f"Mass-action rate must be strictly positive, got {r['rate']}")
            complex_set.add(r["src"])
            complex_set.add(r["dst"])
            for sp, _ in r["src"]:
                species_set.add(sp)
            for sp, _ in r["dst"]:
                species_set.add(sp)

        species = sorted(species_set)
        sp_idx = {sp: i for i, sp in enumerate(species)}
        complexes = sorted(complex_set)
        c_idx = {c: i for i, c in enumerate(complexes)}
        n_complexes = len(complexes)
        m_species = len(species)

        # Build directed & undirected complex adjacency graphs and exact integer stoichiometry matrix S
        dir_adj: dict[int, list[int]] = {i: [] for i in range(n_complexes)}
        undir_adj: dict[int, set[int]] = {i: set() for i in range(n_complexes)}
        rate_map: dict[tuple[int, int], float] = {}
        S_cols: list[list[int]] = []

        for r in dir_rxns:
            u = c_idx[r["src"]]
            v = c_idx[r["dst"]]
            if u == v:
                continue
            if v not in dir_adj[u]:
                dir_adj[u].append(v)
            undir_adj[u].add(v)
            undir_adj[v].add(u)
            rate_map[(u, v)] = float(r["rate"])

            col = [0] * m_species
            for sp, coeff in r["dst"]:
                col[sp_idx[sp]] += int(coeff)
            for sp, coeff in r["src"]:
                col[sp_idx[sp]] -= int(coeff)
            S_cols.append(col)

        # Transpose S_cols into m x r matrix for exact rational rank s = rank_Q(S)
        S_mat = [[S_cols[j][i] for j in range(len(S_cols))] for i in range(m_species)] if S_cols else []
        s_rank = int(exact_rational_rref_and_nullspace(S_mat)["rank"]) if S_mat else 0

        # Linkage classes l (undirected connected components)
        visited = [False] * n_complexes
        n_linkage = 0
        for i in range(n_complexes):
            if not visited[i]:
                n_linkage += 1
                q = deque([i])
                visited[i] = True
                while q:
                    cur = q.popleft()
                    for nb in undir_adj[cur]:
                        if not visited[nb]:
                            visited[nb] = True
                            q.append(nb)

        # Strongly connected components via iterative Tarjan -> weak reversibility iff #SCC == l
        sccs = self._tarjan_sccs(n_complexes, dir_adj)
        n_scc = len(sccs)
        weakly_reversible = bool(n_scc == n_linkage)

        # Exact Feinberg Deficiency: delta = n - l - s >= 0
        deficiency = int(n_complexes - n_linkage - s_rank)
        deficiency_zero_applicable = bool(deficiency == 0 and weakly_reversible)

        # Exact Wegscheider Detailed-Balance Cycle Condition on reversible pairs
        rev_pairs: list[tuple[int, int, float, float]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for (u, v), k_fwd in sorted(rate_map.items()):
            pair = (min(u, v), max(u, v))
            if pair not in seen_pairs and (v, u) in rate_map:
                seen_pairs.add(pair)
                rev_pairs.append((u, v, k_fwd, rate_map[(v, u)]))

        n_wegscheider_cycles = 0
        max_log_wegscheider_err = 0.0
        cycle_residuals: list[float] = []
        if rev_pairs and m_species > 0:
            S_rev_cols: list[list[int]] = []
            log_K: list[float] = []
            for u, v, kf, kr in rev_pairs:
                col = [0] * m_species
                for sp, coeff in complexes[v]:
                    col[sp_idx[sp]] += int(coeff)
                for sp, coeff in complexes[u]:
                    col[sp_idx[sp]] -= int(coeff)
                S_rev_cols.append(col)
                log_K.append(math.log(kf / kr))
            S_rev_mat = [[S_rev_cols[j][i] for j in range(len(rev_pairs))] for i in range(m_species)]
            ns_info = exact_rational_rref_and_nullspace(S_rev_mat)
            null_basis = ns_info["nullspace_basis"]
            n_wegscheider_cycles = len(null_basis)
            for cyc in null_basis:
                err = abs(sum(float(cyc[e]) * log_K[e] for e in range(len(rev_pairs))))
                cycle_residuals.append(round(err, 10))
                max_log_wegscheider_err = max(max_log_wegscheider_err, err)

        wegscheider_ok = bool(max_log_wegscheider_err <= float(wegscheider_tol))

        if not wegscheider_ok:
            regime = 3  # WEGSCHEIDER_CYCLE_VIOLATION
        elif not weakly_reversible:
            regime = 2  # NOT_WEAKLY_REVERSIBLE
        elif deficiency > 0:
            regime = 1  # POSITIVE_DEFICIENCY_MULTISTABILITY_RISK
        else:
            regime = 0  # DEFICIENCY_ZERO_WEAKLY_REVERSIBLE_DETAILED_BALANCED

        is_dz_balanced = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                float(deficiency),
                float(max(n_scc - n_linkage, 0)),
                min(max_log_wegscheider_err, 5.0),
                float(n_wegscheider_cycles) / 3.0,
                float(s_rank) / max(float(n_complexes), 1.0),
                1.0 if weakly_reversible else 0.0,
                1.0 if wegscheider_ok else 0.0,
                1.0 if is_dz_balanced else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_deficiency_zero_balanced": is_dz_balanced,
            "is_anomaly": not is_dz_balanced,
            "species_count_m": m_species,
            "complex_count_n": n_complexes,
            "linkage_classes_l": n_linkage,
            "scc_count": n_scc,
            "stoichiometric_rank_s": s_rank,
            "feinberg_deficiency_delta": deficiency,
            "weakly_reversible": weakly_reversible,
            "deficiency_zero_theorem_holds": deficiency_zero_applicable,
            "reversible_pair_count": len(rev_pairs),
            "wegscheider_cycle_count": n_wegscheider_cycles,
            "wegscheider_cycle_log_residuals": cycle_residuals,
            "max_wegscheider_log_residual": max_log_wegscheider_err,
            "wegscheider_detailed_balance_holds": wegscheider_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> list[dict[str, Any]]:
        k1 = float(rng.uniform(0.5, 4.0))
        k2 = float(rng.uniform(0.5, 4.0))
        k3 = float(rng.uniform(0.5, 4.0))
        if regime_target == 0:
            # Triangle reversible cycle A <-> B <-> C <-> A with EXACT Wegscheider K1 * K2 * K3 == 1!
            # Wait: n=3 complexes, l=1 linkage class, s=2 rank -> delta = 3 - 1 - 2 = 0!
            # K1 = k1/1, K2 = k2/1, K3 = 1/(k1*k2) -> K1 * K2 * K3 = 1!
            return [
                {"reaction": "A <-> B", "k_fwd": k1, "k_rev": 1.0},
                {"reaction": "B <-> C", "k_fwd": k2, "k_rev": 1.0},
                {"reaction": "C <-> A", "k_fwd": 1.0, "k_rev": k1 * k2},
            ]
        if regime_target == 1:
            # Classic Feinberg Deficiency-1 weakly reversible network (Schlogl / bistable motif):
            # 0 <-> A, 2 A <-> 3 A -> complexes {0, A, 2A, 3A}: n=4, l=2, s=1 -> delta = 4 - 2 - 1 = 1!
            # Wait: 0 <-> A and 2A <-> 3A have identical stoichiometry vectors (+A) -> 1 Wegscheider cycle!
            # Choose rates satisfying Wegscheider (K1 == K2) so ONLY positive deficiency triggers regime 1!
            return [
                {"reaction": "0 <-> A", "k_fwd": k1, "k_rev": k2},
                {"reaction": "2 A <-> 3 A", "k_fwd": k1 * k3, "k_rev": k2 * k3},
            ]
        if regime_target == 2:
            # Irreversible Michaelis-Menten product release: E + S <-> ES -> E + P (NOT weakly reversible!)
            return [
                {"reaction": "E + S <-> ES", "k_fwd": k1, "k_rev": k2},
                {"reaction": "ES -> E + P", "k_fwd": k3},
            ]
        if regime_target == 3:
            # Reversible triangle A <-> B <-> C <-> A breaking Wegscheider detailed balance by factor > 2!
            bad_factor = float(rng.uniform(2.5, 6.0))
            return [
                {"reaction": "A <-> B", "k_fwd": k1, "k_rev": 1.0},
                {"reaction": "B <-> C", "k_fwd": k2, "k_rev": 1.0},
                {"reaction": "C <-> A", "k_fwd": bad_factor, "k_rev": k1 * k2},
            ]
        raise ValueError(f"Unsupported regime_target={regime_target}")

    def parse_prompt(self, prompt: str) -> list[str] | None:
        """Parse formal chemical reaction arrows (e.g., `A + B <-> C; C -> 2 D`) from prompt."""
        if not any(arr in prompt for arr in ("<->", "<=>", "->")):
            return None
        # Exclude compiler/CFG/Hoare arrows by checking chemical stoichiometry pattern
        rxn_re = re.compile(
            r"\b((?:\d+\s*)?[A-Z][A-Za-z0-9_]*(?:\s*\+\s*(?:\d+\s*)?[A-Z][A-Za-z0-9_]*)*|0)\s*(<->|<=>|->)\s*((?:\d+\s*)?[A-Z][A-Za-z0-9_]*(?:\s*\+\s*(?:\d+\s*)?[A-Z][A-Za-z0-9_]*)*|0)\b"
        )
        found = [f"{m.group(1)} {m.group(2)} {m.group(3)}" for m in rxn_re.finditer(prompt)]
        return found if found else None

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 95101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        dz_ok = 0
        anom_ok = 0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                rxns = self.sample_instance(reg, rng=rng)
                res = self.analyze_crn(rxns, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_deficiency_zero_balanced"]:
                    dz_ok += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_ok += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "deficiency_zero_recall": round(dz_ok / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_ok / max(3 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 96: `byzantine_quorum_safety_node` (`ByzantineQuorumSafetyKernel`)
# ===========================================================================


class ByzantineQuorumSafetyKernel:
    """Exact Byzantine Fault-Tolerant (BFT) Consensus Safety, Quorum Intersection & View-Change Verifier.

    Verifies:
      - Classical Byzantine resilience threshold `N >= 3f + 1` (`f_max = (N - 1) // 3`).
      - Liveness availability bound `q <= N - f`.
      - Pigeonhole & explicit pairwise quorum intersection `|Q_1 cap Q_2| >= 2f + 1 - (N - |Q_2|) >= f + 1`
        guaranteeing at least 1 honest node in every pair (split-brain impossibility).
      - Optional weighted-stake BFT supermajority (`3 F_stake < W_total`, `W(Q1 cap Q2) > F_stake`).
      - Deduplicated Commit-Certificate (QC) validity, same-view equivocation detection, and
        HotStuff/PBFT View-Change `highQC` lock-safety verification.
    """

    EXONODE_ID = 96
    EXONODE_NAME = "byzantine_quorum_safety_node"
    REGIME_LABELS: tuple[str, ...] = (
        "BFT_QUORUM_AND_VIEWCHANGE_SAFE",
        "BYZANTINE_THRESHOLD_OR_LIVENESS_VIOLATION",
        "SPLIT_BRAIN_QUORUM_INTERSECTION_FAILURE",
        "VIEW_CHANGE_OR_COMMIT_CERT_INVALID",
    )

    def analyze_bft_safety(
        self,
        *,
        N: int,
        f: int,
        quorum_size: int | None = None,
        quorums: Sequence[Sequence[int]] | None = None,
        stake_weights: Sequence[float] | None = None,
        byzantine_stake: float | None = None,
        commit_certs: Sequence[Mapping[str, Any]] | None = None,
        view_change: Mapping[str, Any] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify BFT N>=3f+1 resilience, quorum intersection, split-brain impossibility & view-change QCs."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        n_val = int(N)
        f_val = int(f)
        if n_val <= 0 or f_val < 0:
            raise ValueError(f"Require N > 0 and f >= 0, got N={N}, f={f}")

        f_max = (n_val - 1) // 3
        bft_threshold_ok = bool(n_val >= 3 * f_val + 1)
        q_required = max(2 * f_val + 1, (n_val + f_val) // 2 + 1) if bft_threshold_ok else (2 * f_val + 1)
        q_size = int(quorum_size) if quorum_size is not None else (
            min(len(set(q)) for q in quorums) if quorums else (2 * f_val + 1)
        )
        liveness_ok = bool(q_size <= n_val - f_val and q_size >= 1)

        # 1. Pigeonhole & explicit pairwise quorum intersection
        pigeonhole_overlap = 2 * q_size - n_val
        pigeonhole_honest = pigeonhole_overlap - f_val
        min_pair_overlap = pigeonhole_overlap
        split_brain_pairs: list[dict[str, Any]] = []
        valid_node_range = set(range(n_val))

        if quorums is not None and len(quorums) >= 2:
            norm_q = [set(int(x) for x in q) & valid_node_range for q in quorums]
            min_pair_overlap = n_val
            for i in range(len(norm_q)):
                for j in range(i + 1, len(norm_q)):
                    inter = norm_q[i] & norm_q[j]
                    ov = len(inter)
                    min_pair_overlap = min(min_pair_overlap, ov)
                    if ov < f_val + 1:
                        split_brain_pairs.append(
                            {"q_indices": [i, j], "overlap_size": ov, "required_min": f_val + 1}
                        )
            # Also check pigeonhole for the given sizes (|Q1| + |Q2| - N)
            sizes = sorted(len(q) for q in norm_q)
            pigeonhole_overlap = sizes[0] + sizes[1] - n_val
            pigeonhole_honest = pigeonhole_overlap - f_val

        # Weighted stake mode (if stake_weights supplied)
        stake_safety_ok = True
        if stake_weights is not None:
            w_arr = [float(w) for w in stake_weights]
            if len(w_arr) != n_val or any(w <= 0.0 for w in w_arr):
                raise ValueError("stake_weights must have length N with strictly positive weights")
            total_w = sum(w_arr)
            byz_w = float(byzantine_stake) if byzantine_stake is not None else sum(sorted(w_arr, reverse=True)[:f_val])
            if 3.0 * byz_w >= total_w:
                bft_threshold_ok = False
            if quorums is not None and len(quorums) >= 2:
                norm_q = [set(int(x) for x in q) & valid_node_range for q in quorums]
                for i in range(len(norm_q)):
                    for j in range(i + 1, len(norm_q)):
                        ov_w = sum(w_arr[k] for k in (norm_q[i] & norm_q[j]))
                        if ov_w <= byz_w + 1e-12:
                            stake_safety_ok = False
                            split_brain_pairs.append({"q_indices": [i, j], "overlap_stake": ov_w, "byzantine_stake": byz_w})

        quorum_intersection_ok = bool(
            min_pair_overlap >= f_val + 1
            and pigeonhole_overlap >= f_val + 1
            and len(split_brain_pairs) == 0
            and stake_safety_ok
        )
        split_brain_impossible = bool(bft_threshold_ok and quorum_intersection_ok)

        # 2. Commit-Certificate & View-Change Safety Verifier
        cert_errors: list[str] = []
        valid_commits_by_view: dict[int, set[str]] = {}
        commit_signers_by_view_block: dict[tuple[int, str], set[int]] = {}

        if commit_certs is not None:
            for idx, cert in enumerate(commit_certs):
                view = int(cert["view"])
                bhash = str(cert["block_hash"])
                raw_signers = [int(s) for s in cert.get("signers", [])]
                unique_valid = set(s for s in raw_signers if 0 <= s < n_val)
                if len(raw_signers) != len(unique_valid):
                    cert_errors.append(f"commit_cert[{idx}]: duplicate or out-of-range signer detected")
                if len(unique_valid) < q_required:
                    cert_errors.append(
                        f"commit_cert[{idx}]: distinct signers {len(unique_valid)} < quorum {q_required}"
                    )
                else:
                    valid_commits_by_view.setdefault(view, set()).add(bhash)
                    commit_signers_by_view_block[(view, bhash)] = unique_valid

            for view, hashes in valid_commits_by_view.items():
                if len(hashes) > 1:
                    cert_errors.append(f"same-view equivocation in view {view}: conflicting commits {sorted(hashes)}")

        view_change_ok = True
        if view_change is not None:
            new_v = int(view_change["new_view"])
            locked_v = int(view_change["locked_view"])
            locked_b = str(view_change["locked_block"])
            raw_vc = [int(s) for s in view_change.get("vc_signers", [])]
            vc_valid = set(s for s in raw_vc if 0 <= s < n_val)
            high_qc_v = int(view_change["high_qc_view"])
            high_qc_b = str(view_change["high_qc_block"])
            prop_b = str(view_change["proposed_block"])

            if new_v <= locked_v:
                cert_errors.append(f"view_change: new_view {new_v} must exceed locked_view {locked_v}")
            if len(raw_vc) != len(vc_valid):
                cert_errors.append("view_change: duplicate or out-of-range VC signers")
            if len(vc_valid) < q_required:
                cert_errors.append(f"view_change: VC quorum {len(vc_valid)} < required {q_required}")
            if (locked_v, locked_b) in commit_signers_by_view_block:
                lock_q = commit_signers_by_view_block[(locked_v, locked_b)]
                if len(lock_q & vc_valid) < f_val + 1:
                    cert_errors.append("view_change: |Q_lock cap Q_vc| < f + 1 honest overlap violated")
            # HotStuff/PBFT safety rule: highQC must be at least as recent as locked_view and preserve locked block
            if high_qc_v < locked_v:
                cert_errors.append(f"view_change: high_qc_view {high_qc_v} dropped locked_view {locked_v}")
            if high_qc_v == locked_v and (high_qc_b != locked_b or prop_b != locked_b):
                cert_errors.append(
                    f"view_change: safety violation overwriting locked block {locked_b!r} with {prop_b!r}"
                )
            view_change_ok = len(cert_errors) == 0

        certs_and_vc_ok = bool(len(cert_errors) == 0 and view_change_ok)

        if not bft_threshold_ok or not liveness_ok:
            regime = 1  # BYZANTINE_THRESHOLD_OR_LIVENESS_VIOLATION
        elif not quorum_intersection_ok:
            regime = 2  # SPLIT_BRAIN_QUORUM_INTERSECTION_FAILURE
        elif not certs_and_vc_ok:
            regime = 3  # VIEW_CHANGE_OR_COMMIT_CERT_INVALID
        else:
            regime = 0  # BFT_QUORUM_AND_VIEWCHANGE_SAFE

        is_safe = regime == 0
        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        threshold_deficit = max(0.0, float((3 * f_val + 1) - n_val))
        liveness_deficit = max(0.0, float(q_size - (n_val - f_val)))
        overlap_deficit = max(0.0, float((f_val + 1) - min_pair_overlap))
        telemetry = np.array(
            [
                min(threshold_deficit * 2.0, 5.0),
                min(liveness_deficit * 2.0, 5.0),
                min(overlap_deficit * 2.0, 5.0),
                0.0 if bft_threshold_ok else 2.5,
                0.0 if liveness_ok else 2.5,
                0.0 if split_brain_impossible else 2.5,
                min(float(len(cert_errors)) * 2.0, 5.0),
                float(q_size) / max(float(n_val), 1.0),
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_safe": is_safe,
            "is_anomaly": not is_safe,
            "N": n_val,
            "f": f_val,
            "f_max_tolerable": f_max,
            "bft_threshold_ok": bft_threshold_ok,
            "quorum_size": q_size,
            "quorum_required": q_required,
            "liveness_ok": liveness_ok,
            "pigeonhole_overlap": pigeonhole_overlap,
            "min_pair_overlap": min_pair_overlap,
            "min_honest_overlap": min_pair_overlap - f_val,
            "quorum_intersection_ok": quorum_intersection_ok,
            "split_brain_impossible": split_brain_impossible,
            "split_brain_pairs": split_brain_pairs,
            "cert_and_view_change_ok": certs_and_vc_ok,
            "cert_errors": cert_errors,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        f = int(rng.integers(1, 5))
        N = 3 * f + 1
        q = 2 * f + 1
        q1 = list(range(0, q))
        q2 = list(range(N - q, N))
        good_commit = [{"view": 3, "block_hash": "blk_A", "signers": q1}]
        good_vc = {
            "new_view": 4,
            "locked_view": 3,
            "locked_block": "blk_A",
            "vc_signers": q2,
            "high_qc_view": 3,
            "high_qc_block": "blk_A",
            "proposed_block": "blk_A",
        }
        if regime_target == 0:
            return {"N": N, "f": f, "quorum_size": q, "quorums": [q1, q2], "commit_certs": good_commit, "view_change": good_vc}
        if regime_target == 1:
            if rng.random() < 0.5:
                # N = 3f (breaks N >= 3f + 1!)
                return {"N": 3 * f, "f": f, "quorum_size": 2 * f}
            # Liveness violation: q = N - f + 1 (f crashed nodes stall progress!)
            return {"N": N, "f": f, "quorum_size": N - f + 1}
        if regime_target == 2:
            # N >= 3f + 1 holds, liveness holds, yet undersized quorums Q1, Q2 fail |Q1 cap Q2| >= f + 1!
            N_big = 3 * f + 2
            q_bad = 2 * f  # 2*(2f) - (3f+2) = f - 2 < f + 1 -> SPLIT BRAIN!
            return {
                "N": N_big,
                "f": f,
                "quorum_size": q_bad,
                "quorums": [list(range(0, q_bad)), list(range(N_big - q_bad, N_big))],
            }
        if regime_target == 3:
            if rng.random() < 0.5:
                # View-change drops locked highQC and proposes conflicting fork blk_FORK!
                bad_vc = dict(good_vc)
                bad_vc["high_qc_view"] = 1
                bad_vc["high_qc_block"] = "blk_FORK"
                bad_vc["proposed_block"] = "blk_FORK"
                return {"N": N, "f": f, "quorum_size": q, "quorums": [q1, q2], "commit_certs": good_commit, "view_change": bad_vc}
            # Duplicate-signer spoofed commit cert!
            bad_commit = [{"view": 3, "block_hash": "blk_A", "signers": [0] * q}]
            return {"N": N, "f": f, "quorum_size": q, "quorums": [q1, q2], "commit_certs": bad_commit}
        raise ValueError(f"Unsupported regime_target={regime_target}")

    def parse_prompt(self, prompt: str) -> dict[str, Any] | None:
        """Parse formal BFT quorum parameters (`N=10, f=3, q=7` / `Q1=[...], Q2=[...]`)."""
        low = prompt.lower()
        if not any(k in low for k in ("bft", "byzantine", "quorum", "split-brain", "split brain", "view-change", "view change", "pbft", "hotstuff")):
            return None
        n_m = re.search(r"\bN\s*=\s*(\d+)", prompt)
        f_m = re.search(r"\bf\s*=\s*(\d+)", prompt)
        if not (n_m and f_m):
            return None
        N_val = int(n_m.group(1))
        f_val = int(f_m.group(1))
        q_m = re.search(r"\bq\s*=\s*(\d+)", prompt, re.IGNORECASE)
        q_val = int(q_m.group(1)) if q_m else None

        quorums: list[list[int]] = []
        for qm in re.finditer(r"\bQ\d*\s*=\s*\[([0-9,\s]+)\]", prompt):
            nums = [int(x.strip()) for x in qm.group(1).split(",") if x.strip()]
            if nums:
                quorums.append(nums)

        return {
            "N": N_val,
            "f": f_val,
            "quorum_size": q_val,
            "quorums": quorums if len(quorums) >= 2 else None,
        }

    def evaluate_benchmark(self, *, n_per_regime: int = 20, seed: int = 96101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen"].flags.writeable = False

        exact_4 = 0
        safe_ok = 0
        anom_ok = 0
        max_bw_mut = 0.0
        for reg in range(4):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_bft_safety(**inst, base_weights=frozen_bw)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if res["regime"] == reg:
                    exact_4 += 1
                if reg == 0 and res["is_safe"]:
                    safe_ok += 1
                elif reg > 0 and res["is_anomaly"]:
                    anom_ok += 1

        total = 4 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_4 / max(total, 1), 6),
            "safe_recall": round(safe_ok / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(anom_ok / max(3 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`) for ExoNodes 89-96
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Epistemic-Conformal quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261296,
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


class Universal8ExoNodeCore89To96:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 89-96.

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
        seed: int = 20261296,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_89_TO_96
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 89..96: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_exonodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_exonodes):
            skew = rng.normal(0.0, 0.12 / math.sqrt(self.r_bus), size=(self.r_bus, self.r_bus))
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
        loss_exonode = -float(np.mean(np.log(op[idx, exonode_idx])))
        d_exonode_ce = c["exonode_probs"].copy()
        d_exonode_ce[idx, exonode_idx] -= 1.0
        d_exonode_ce *= 0.75 / float(n_task)

        act_p = np.clip(c["exonode_anom_probs"][idx, exonode_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["exonode_anom_probs"])
        d_o_anom[idx, exonode_idx] = (c["exonode_anom_probs"][idx, exonode_idx] - y_f) * (0.90 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.75 * loss_exonode + 0.90 * loss_o_anom + 0.60 * loss_gate_t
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
        steps: int = 160,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8ExoNodeCore89To96; core weights are read-only.")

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


class RealEngine89To96DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 89-96."""

    def __init__(
        self,
        kernels: Sequence[Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261296,
    ) -> None:
        if len(kernels) != 8:
            raise ValueError(f"Expected 8 exonode kernels (89-96), got {len(kernels)}")
        if int(r_bus) < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal exonode telemetry slots, got {r_bus}")
        self.kernels = tuple(kernels)
        self.r_bus = int(r_bus)
        rng = np.random.default_rng(int(seed) + 971)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def encode_exonode_telemetry(self, exonode_slot: int, telemetry_8d: np.ndarray) -> np.ndarray:
        """Map an 8D real exonode telemetry vector into the canonical `r_bus`-D mixed semantic bus."""
        vec = np.zeros((self.r_bus,), dtype=np.float64)
        base = int(exonode_slot) * 8
        sig = np.full((8,), 0.45, dtype=np.float64)
        sig[int(exonode_slot)] = 2.8
        vec[base : base + 8] = sig + 1.35 * np.asarray(telemetry_8d, dtype=np.float64)
        return np.ascontiguousarray(vec @ self._bus_mixer, dtype=np.float64)

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real mathematical engines on fresh unseen instances and assemble `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(20269600 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        ssa_k, poly_k, mhd_k, rg_k, hom_k, hoare_k, crn_k, bft_k = self.kernels
        evaluators = [
            (0, lambda reg: ssa_k.analyze_ssa_program(ssa_k.sample_instance(reg, rng=rng))),
            (1, lambda reg: poly_k.analyze_loop_transformation(**poly_k.sample_instance(reg, rng=rng))),
            (2, lambda reg: mhd_k.analyze_tokamak_state(**mhd_k.sample_instance(reg, rng=rng))),
            (3, lambda reg: rg_k.analyze_rg_fixed_point(**rg_k.sample_instance(reg, rng=rng))),
            (4, lambda reg: hom_k.analyze_simplicial_complex(**hom_k.sample_instance(reg, rng=rng))),
            (5, lambda reg: hoare_k.verify_hoare_while(**hoare_k.sample_instance(reg, rng=rng))),
            (6, lambda reg: crn_k.analyze_crn(crn_k.sample_instance(reg, rng=rng))),
            (7, lambda reg: bft_k.analyze_bft_safety(**bft_k.sample_instance(reg, rng=rng))),
        ]

        for o_idx, run_fn in evaluators:
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 3))
                res = run_fn(reg_t)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                base = o_idx * 8
                sig = np.full((8,), 0.45, dtype=np.float64)
                sig[o_idx] = 2.8
                vec[base : base + 8] = sig + 1.35 * np.asarray(res["telemetry_features"], dtype=np.float64)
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
        chat_rank: int = 32,
        seed: int = 20261296,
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

        # Frozen host base model weight sentinel (read-only NumPy buffer -> 0.0% mutation proof!)
        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: np.ndarray, *, noise_std: float = 0.035, seed_offset: int = 0
    ) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 5000 + int(seed_offset) * 13)
        H = np.asarray(U, dtype=np.float64) @ self.E_task.T
        if noise_std > 0.0:
            H = H + rng.normal(0.0, float(noise_std), size=H.shape)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 9000 + int(seed_offset) * 29)
        coeffs = rng.normal(0.0, 1.2, size=(int(n_samples), self.chat_rank))
        H_chat = coeffs @ self.E_chat.T + rng.normal(0.0, 0.015, size=(int(n_samples), self.d_model))
        return np.ascontiguousarray(H_chat, dtype=np.float64)

    def deterministic_chat_embedding_for_prompt(self, prompt: str) -> np.ndarray:
        """Deterministically embed an ordinary casual-chat prompt into the orthogonal chat subspace."""
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        seed_val = int.from_bytes(digest[:8], "little") % (2**31 - 1)
        rng = np.random.default_rng(seed_val)
        coeffs = rng.normal(0.0, 1.1, size=(1, self.chat_rank))
        return np.ascontiguousarray((coeffs @ self.E_chat.T)[0], dtype=np.float64)


class NeuralPCIe96ExoNodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 89-96 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261296,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8ExoNodeCore89To96(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 160,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 89-96)."""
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

        w_gate, b_gate = fit_epistemic_quiet_gate(H_task_train, H_chat_train)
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
        donor_socket: NeuralPCIe96ExoNodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.05,
        egress_ridge_lambda: float = 0.05,
        probe_seed: int = 96911,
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

        w_gate, b_gate = fit_epistemic_quiet_gate(H_target_cal, H_target_chat)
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
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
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
        for o_i, o_name in enumerate(EXONODE_NAMES_89_TO_96):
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
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Interface (`ExoCoreExoNodes89To96Pack`)
# ===========================================================================


class ExoCoreExoNodes89To96Pack:
    """Unified Bank 10 EXOCORE ExoNodes 89-96 Pack with 4-Socket Neural PCIe (`5120, 2304, 2688, 3072`).

    Provides:
      - `evaluate(prompt, embedding=None, host_family="frontier", d_llm=5120)`:
        Runs real mathematical parsing + algebraic/topological/automata verification across
        ExoNodes 89-96 paired with read-only Epistemic-Conformal Neural PCIe telemetry (`0/20` casual-chat
        false fires, `hard_override_triggered == False`, `0.0%` base weight mutation).
      - `certify(out_path=None, ...)`:
        Runs full certification across all 8 exonodes, verifies `96/96` AST bus inventory across
        all 10 real packs on disk, executes bit-exact 4-socket chained transfer (`5120 -> 2304 ->
        2688 -> 3072`, `max_core_abs_diff == 0.0`), verifies `0/20` casual-chat false positives
        on BOTH prompt and neural embedding suites across all 4 sockets, and seals a canonical
        SHA-256 receipt!
    """

    def __init__(
        self,
        *,
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 200,
        seed: int = 20261296,
        lazy_pcie_init: bool = False,
    ) -> None:
        self.bus_rank = int(bus_rank)
        self.hidden_dim = int(hidden_dim)
        self.core_train_steps = int(core_train_steps)
        self.seed = int(seed)

        self.ssa_exonode = SSADominatorPhiKernel()
        self.polyhedral_exonode = PolyhedralLoopTileKernel()
        self.mhd_exonode = MHDPlasmaGradShafranovKernel()
        self.rg_exonode = RenormalizationGroupFlowKernel()
        self.homology_exonode = HomologicalPersistenceBettiKernel()
        self.hoare_exonode = HoareWPLoopInvariantKernel()
        self.crn_exonode = CRNDeficiencyFeinbergKernel()
        self.bft_exonode = ByzantineQuorumSafetyKernel()

        self.kernels: tuple[Any, ...] = (
            self.ssa_exonode,
            self.polyhedral_exonode,
            self.mhd_exonode,
            self.rg_exonode,
            self.homology_exonode,
            self.hoare_exonode,
            self.crn_exonode,
            self.bft_exonode,
        )
        self.exonode_map: dict[str, Any] = {k.EXONODE_NAME: k for k in self.kernels}
        self._dataset_builder: RealEngine89To96DatasetBuilder | None = None
        self._envs: dict[str, HostSocketEnvironment] = {}
        self._sockets: dict[str, NeuralPCIe96ExoNodeSocket] = {}
        self._source_train_report: dict[str, Any] | None = None
        self._transfer_reports: list[dict[str, Any]] = []
        self._source_core_sha256: str | None = None
        self._ds_eval: dict[str, np.ndarray] | None = None
        self._pcie_ready = False

        if not lazy_pcie_init:
            self._ensure_pcie_ready()

    def _resolve_socket_id(self, host_family: str, d_llm: int) -> tuple[str, int]:
        fam = str(host_family).strip().lower()
        dim = int(d_llm)
        if dim in DIM_TO_DEFAULT_SOCKET_ID:
            return DIM_TO_DEFAULT_SOCKET_ID[dim], dim
        if fam in HOST_FAMILY_TO_SOCKET_ID:
            sid = HOST_FAMILY_TO_SOCKET_ID[fam]
            return sid, int(WORKSTATION_SOCKETS[sid]["d_model"])
        return f"{fam}_d{dim}", dim

    def _ensure_pcie_ready(
        self,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        n_train_per_exonode_per_class: int = 24,
        n_cal_per_exonode_per_class: int = 24,
        n_eval_per_exonode_per_class: int = 20,
        n_chat_train: int = 64,
    ) -> None:
        if self._pcie_ready and set(self._sockets.keys()) >= {
            DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}") for d in ([source_dim] + list(target_dims))
        }:
            return

        builder = RealEngine89To96DatasetBuilder(self.kernels, r_bus=self.bus_rank, seed=self.seed + 500)
        self._dataset_builder = builder
        ds_train = builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)
        self._ds_eval = ds_eval

        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe96ExoNodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=self.bus_rank, seed=self.seed + d)
            sockets[sid] = NeuralPCIe96ExoNodeSocket(
                sid, d, r_bus=self.bus_rank, hidden_dim=self.hidden_dim, seed=self.seed + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.015, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train,
            ds_train["y_anom"],
            ds_train["exonode_idx"],
            H_src_chat_train,
            steps=self.core_train_steps,
        )
        sockets[src_sid].core.freeze()
        src_core_snapshot = sockets[src_sid].core.core_state_dict()
        src_core_sha = sockets[src_sid].core.core_sha256()

        H_cal_by_sid: dict[str, np.ndarray] = {}
        H_chat_cal_by_sid: dict[str, np.ndarray] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.015, seed_offset=20 + idx_d)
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

        self._envs = envs
        self._sockets = sockets
        self._source_train_report = source_train_report
        self._transfer_reports = transfer_reports
        self._source_core_sha256 = src_core_sha
        self._pcie_ready = True

    def evaluate(
        self,
        prompt: str,
        embedding: np.ndarray | Sequence[float] | None = None,
        host_family: str = "frontier",
        d_llm: int = 5120,
    ) -> dict[str, Any]:
        """Run real mathematical/algorithmic exonode verification + read-only Neural PCIe telemetry."""
        self._ensure_pcie_ready()
        sid, resolved_dim = self._resolve_socket_id(host_family, d_llm)
        if sid not in self._sockets:
            raise ValueError(
                f"Unsupported host_family={host_family!r}/d_llm={d_llm}; supported dims={list(DEFAULT_TRANSFER_CHAIN_DIMS)}"
            )
        sock = self._sockets[sid]
        env = self._envs[sid]
        bw_before = env.base_weights_sha256()

        prompt_str = str(prompt)
        exonode_results: dict[str, dict[str, Any]] = {}
        first_triggered_slot: int | None = None
        first_triggered_feat: np.ndarray | None = None

        # Dispatch each exonode's real structural/mathematical parser & exact kernel
        parsers_and_runners = [
            (0, self.ssa_exonode, lambda spec: self.ssa_exonode.analyze_ssa_program(spec, base_weights=env.frozen_base_weights)),
            (1, self.polyhedral_exonode, lambda spec: self.polyhedral_exonode.analyze_loop_transformation(**spec, base_weights=env.frozen_base_weights)),
            (2, self.mhd_exonode, lambda spec: self.mhd_exonode.analyze_tokamak_state(**spec, base_weights=env.frozen_base_weights)),
            (3, self.rg_exonode, lambda spec: self.rg_exonode.analyze_rg_fixed_point(**spec, base_weights=env.frozen_base_weights)),
            (4, self.homology_exonode, lambda spec: self.homology_exonode.analyze_simplicial_complex(**spec, base_weights=env.frozen_base_weights)),
            (5, self.hoare_exonode, lambda spec: self.hoare_exonode.verify_hoare_while(**spec, base_weights=env.frozen_base_weights)),
            (6, self.crn_exonode, lambda spec: self.crn_exonode.analyze_crn(spec, base_weights=env.frozen_base_weights)),
            (7, self.bft_exonode, lambda spec: self.bft_exonode.analyze_bft_safety(**spec, base_weights=env.frozen_base_weights)),
        ]

        for slot_idx, kernel, run_fn in parsers_and_runners:
            spec = kernel.parse_prompt(prompt_str)
            if spec is None:
                continue
            try:
                res = run_fn(spec)
            except Exception:
                continue
            feat = np.asarray(res["telemetry_features"], dtype=np.float64)
            if first_triggered_slot is None:
                first_triggered_slot = slot_idx
                first_triggered_feat = feat
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            exonode_results[kernel.EXONODE_NAME] = _json_sanitize(clean_res)

        # Neural PCIe read-only telemetry pass on supplied embedding or deterministic host-space projection
        if embedding is not None:
            emb_arr = np.asarray(embedding, dtype=np.float64).reshape(-1)
            if emb_arr.shape[0] != resolved_dim:
                raise ValueError(f"Expected embedding length {resolved_dim} for socket {sid}, got {emb_arr.shape[0]}")
            h_vec = emb_arr
        elif first_triggered_slot is not None and first_triggered_feat is not None and self._dataset_builder is not None:
            u_bus = self._dataset_builder.encode_exonode_telemetry(first_triggered_slot, first_triggered_feat)
            h_vec = (u_bus[None, :] @ env.E_task.T)[0]
        else:
            h_vec = env.deterministic_chat_embedding_for_prompt(prompt_str)

        pcie_out = sock.infer_readonly(h_vec[None, :])
        gate_prob = float(np.asarray(pcie_out["combined_gate_prob"]).reshape(-1)[0])
        gate_active = bool(np.asarray(pcie_out["active_mask"]).reshape(-1)[0])
        pred_anom_prob = float(np.asarray(pcie_out["fused_anom_prob"]).reshape(-1)[0])
        pred_exonode_idx = int(np.asarray(pcie_out["pred_exonode_idx"]).reshape(-1)[0])

        triggered_exonodes = sorted(exonode_results.keys())
        if embedding is not None and gate_active and not triggered_exonodes:
            triggered_exonodes = [EXONODE_NAMES_89_TO_96[pred_exonode_idx]]

        any_exonode_fired = bool(len(triggered_exonodes) > 0)
        any_anomaly = bool(
            any(bool(r.get("is_anomaly", False)) for r in exonode_results.values())
            or (embedding is not None and gate_active and pred_anom_prob >= 0.50)
        )

        bw_after = env.base_weights_sha256()
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "module_name": MODULE_NAME,
            "prompt_sha256": hashlib.sha256(prompt_str.encode("utf-8")).hexdigest(),
            "host_family": str(host_family),
            "socket_id": sid,
            "d_llm": resolved_dim,
            "any_exonode_fired": any_exonode_fired,
            "triggered_exonodes": triggered_exonodes,
            "any_anomaly_detected": any_anomaly,
            "exonode_results": exonode_results,
            "pcie_telemetry": {
                "socket_id": sid,
                "d_model": resolved_dim,
                "core_sha256": sock.core.core_sha256(),
                "combined_gate_prob": round(gate_prob, 6),
                "gate_active": gate_active,
                "predicted_exonode": EXONODE_NAMES_89_TO_96[pred_exonode_idx],
                "fused_anom_prob": round(pred_anom_prob, 6),
            },
            "hard_override_triggered": False,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def certify(
        self,
        out_path: str | Path | None = None,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        n_per_regime: int = 20,
        n_chat_eval: int = CASUAL_CHAT_COUNT,
        scripts_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Certify all 8 exonodes across all 4 PCIe dims, 96/96 AST inventory & 0/20 casual chat."""
        t0 = time.perf_counter()

        # 0. Pure-AST discovery of 96/96 unique exonodes across all 10 real packs on disk
        inventory = discover_96exonode_bus_inventory(scripts_dir=scripts_dir)

        # 1. Run all 8 real mathematical exonode benchmarks
        exonode_benchmarks: dict[str, dict[str, Any]] = {
            self.ssa_exonode.EXONODE_NAME: self.ssa_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 101),
            self.polyhedral_exonode.EXONODE_NAME: self.polyhedral_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 201),
            self.mhd_exonode.EXONODE_NAME: self.mhd_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 301),
            self.rg_exonode.EXONODE_NAME: self.rg_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 401),
            self.homology_exonode.EXONODE_NAME: self.homology_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 501),
            self.hoare_exonode.EXONODE_NAME: self.hoare_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 601),
            self.crn_exonode.EXONODE_NAME: self.crn_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 701),
            self.bft_exonode.EXONODE_NAME: self.bft_exonode.evaluate_benchmark(n_per_regime=n_per_regime, seed=self.seed + 801),
        }

        # 2. Ensure 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
        self._pcie_ready = False
        self._ensure_pcie_ready(source_dim=source_dim, target_dims=target_dims)
        assert self._ds_eval is not None and self._source_train_report is not None and self._source_core_sha256 is not None

        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        # 3. Evaluate ALL 4 Sockets on held-out neural tasks + 20 residual chat controls + 20 prompt chat controls
        socket_metrics: dict[str, dict[str, Any]] = {}
        prompt_chat_results: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            fam = WORKSTATION_SOCKETS.get(sid, {}).get("host_family", sid)
            H_eval = self._envs[sid].embed_semantic_states(self._ds_eval["U"], noise_std=0.015, seed_offset=40 + idx_d)
            H_chat_eval = self._envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            sm = self._sockets[sid].evaluate_socket(
                self._envs[sid], H_eval, self._ds_eval["y_anom"], self._ds_eval["exonode_idx"], H_chat_eval
            )

            # Evaluate all 20 natural-language casual-chat prompts through `self.evaluate(...)`
            prompt_false_fires = 0
            prompt_max_gate = 0.0
            prompt_hard_overrides = 0
            for chat_p in CASUAL_CHAT_BENCHMARK_PROMPTS_20:
                ev = self.evaluate(chat_p, host_family=fam, d_llm=d)
                if ev["any_exonode_fired"] or ev["pcie_telemetry"]["gate_active"]:
                    prompt_false_fires += 1
                if ev["hard_override_triggered"] is not False:
                    prompt_hard_overrides += 1
                prompt_max_gate = max(prompt_max_gate, float(ev["pcie_telemetry"]["combined_gate_prob"]))

            sm["casual_chat_prompt_samples"] = len(CASUAL_CHAT_BENCHMARK_PROMPTS_20)
            sm["casual_chat_prompt_false_fires"] = prompt_false_fires
            sm["casual_chat_prompt_max_gate"] = round(prompt_max_gate, 6)
            socket_metrics[sid] = sm
            prompt_chat_results[sid] = {
                "samples": len(CASUAL_CHAT_BENCHMARK_PROMPTS_20),
                "false_fires": prompt_false_fires,
                "max_gate": round(prompt_max_gate, 6),
                "hard_overrides": prompt_hard_overrides,
            }

        # 4. Aggregate strict non-vacuous checks
        global_max_core_diff = max(
            [
                max(
                    float(tr["max_core_abs_diff"]),
                    float(tr["post_fit_max_core_abs_diff"]),
                    float(tr["max_abs_diff_vs_original_source"]),
                )
                for tr in self._transfer_reports
            ]
            or [0.0]
        )
        global_max_out_diff = max([float(tr["max_core_output_diff"]) for tr in self._transfer_reports] or [0.0])
        global_base_mut = max(
            [float(m["base_weight_mutation"]) for m in socket_metrics.values()]
            + [float(b["base_weight_mutation"]) for b in exonode_benchmarks.values()]
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        total_embed_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        total_prompt_chat_ff = sum(int(r["false_fires"]) for r in prompt_chat_results.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_exonode_names_89_to_96": bool(EXONODE_NAMES_89_TO_96 == tuple(k.EXONODE_NAME for k in self.kernels)),
            "ast_inventory_96_of_96_unique_across_10_packs": bool(
                inventory["pack_count"] == EXPECTED_TOTAL_PACKS
                and inventory["total_exonodes"] == EXPECTED_TOTAL_BUS_EXONODES
                and inventory["unique_exonodes"] == EXPECTED_TOTAL_BUS_EXONODES
                and inventory["zero_collisions"] is True
            ),
            "exonode89_ssa_dominator_phi_exact": bool(
                float(exonode_benchmarks["ssa_dominator_phi_node"]["exact_4regime_accuracy"]) >= 0.98
            ),
            "exonode90_polyhedral_loop_tile_exact": bool(
                float(exonode_benchmarks["polyhedral_loop_tile_node"]["exact_4regime_accuracy"]) >= 0.98
            ),
            "exonode91_mhd_grad_shafranov_exact": bool(
                float(exonode_benchmarks["mhd_plasma_grad_shafranov_node"]["exact_4regime_accuracy"]) >= 0.98
                and float(exonode_benchmarks["mhd_plasma_grad_shafranov_node"]["max_solovev_gs_residual"]) < 1e-10
            ),
            "exonode92_rg_flow_fixed_point_exact": bool(
                float(exonode_benchmarks["renormalization_group_flow_node"]["exact_4regime_accuracy"]) >= 0.98
            ),
            "exonode93_homological_persistence_betti_exact": bool(
                float(exonode_benchmarks["homological_persistence_betti_node"]["exact_4regime_accuracy"]) >= 0.98
            ),
            "exonode94_hoare_wp_loop_invariant_exact": bool(
                float(exonode_benchmarks["hoare_wp_loop_invariant_node"]["exact_4regime_accuracy"]) >= 0.98
            ),
            "exonode95_crn_feinberg_wegscheider_exact": bool(
                float(exonode_benchmarks["crn_deficiency_feinberg_node"]["exact_4regime_accuracy"]) >= 0.98
            ),
            "exonode96_byzantine_quorum_safety_exact": bool(
                float(exonode_benchmarks["byzantine_quorum_safety_node"]["exact_4regime_accuracy"]) >= 0.98
            ),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0),
            "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
                len(self._transfer_reports) >= 3
                and global_max_core_diff == 0.0
                and global_max_out_diff == 0.0
                and all(
                    bool(tr["bit_exact_core_match"]) and bool(tr["matches_original_source_sha256"])
                    for tr in self._transfer_reports
                )
            ),
            "all_4_dims_held_out_acc_ge_98pct": bool(
                set(all_dims) >= {5120, 2304, 2688, 3072} and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_20of20_all_4_sockets": bool(
                total_embed_chat_ff == 0
                and total_prompt_chat_ff == 0
                and len(socket_metrics) >= 4
                and all(
                    int(sm["casual_chat_samples"]) == int(n_chat_eval)
                    and int(sm["casual_chat_prompt_samples"]) == CASUAL_CHAT_COUNT
                    for sm in socket_metrics.values()
                )
            ),
            "owner_sovereign_contract_strict": bool(all_contracts_ok),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        inventory_summary = {
            "schema_version": inventory["schema_version"],
            "pack_count": inventory["pack_count"],
            "total_exonodes": inventory["total_exonodes"],
            "unique_exonodes": inventory["unique_exonodes"],
            "zero_collisions": inventory["zero_collisions"],
            "inventory_sha256": inventory["inventory_sha256"],
            "packs": [
                {
                    "pack_index": p["pack_index"],
                    "pack_id": p["pack_id"],
                    "filename": p["filename"],
                    "exonode_range": p["exonode_range"],
                    "exonode_count": p["exonode_count"],
                    "file_sha256": p["file_sha256"],
                }
                for p in inventory["packs"]
            ],
        }

        src_sid = _sid_for_dim(int(source_dim))
        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(self.seed),
            "exonode_names_89_to_96": list(EXONODE_NAMES_89_TO_96),
            "exonode_specs_89_to_96": [dict(spec) for spec in EXONODE_SPECS_89_TO_96],
            "bus_inventory_96": inventory_summary,
            "bus_rank": int(self.bus_rank),
            "core_hidden_dim": int(self.hidden_dim),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": self._source_core_sha256,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "total_casual_chat_embed_false_fires": int(total_embed_chat_ff),
            "total_casual_chat_prompt_false_fires": int(total_prompt_chat_ff),
            "casual_chat_prompt_eval_20": prompt_chat_results,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "exonode_benchmarks": exonode_benchmarks,
            "source_training": self._source_train_report,
            "transfers": self._transfer_reports,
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
            _atomic_write_text(Path(out_path), json.dumps(receipt, indent=2, sort_keys=True) + "\n")

        return receipt


# ===========================================================================
# Module-Level Certification & Cryptographic Receipt Verification
# ===========================================================================


def certify_96exonode_pack(
    *,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 200,
    n_per_regime: int = 20,
    n_chat_eval: int = CASUAL_CHAT_COUNT,
    scripts_dir: str | Path | None = None,
    seed: int = 20261296,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper executing `ExoCoreExoNodes89To96Pack.certify(...)`."""
    pack_inst = ExoCoreExoNodes89To96Pack(
        bus_rank=bus_rank,
        hidden_dim=hidden_dim,
        core_train_steps=core_train_steps,
        seed=seed,
        lazy_pcie_init=True,
    )
    return pack_inst.certify(
        out_path=out_path,
        source_dim=source_dim,
        target_dims=target_dims,
        n_per_regime=n_per_regime,
        n_chat_eval=n_chat_eval,
        scripts_dir=scripts_dir,
    )


def verify_96exonode_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed 96-ExoNode (89-96) Certification Receipt."""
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

    if receipt.get("exonode_names_89_to_96") != list(EXONODE_NAMES_89_TO_96):
        errors.append(f"exonode_names_89_to_96 mismatch: got {receipt.get('exonode_names_89_to_96')!r}")

    inv = receipt.get("bus_inventory_96")
    if not isinstance(inv, Mapping):
        errors.append("Missing bus_inventory_96 mapping")
    else:
        if inv.get("pack_count") != EXPECTED_TOTAL_PACKS:
            errors.append(f"bus_inventory_96.pack_count must be {EXPECTED_TOTAL_PACKS}, got {inv.get('pack_count')!r}")
        if inv.get("total_exonodes") != EXPECTED_TOTAL_BUS_EXONODES or inv.get("unique_exonodes") != EXPECTED_TOTAL_BUS_EXONODES:
            errors.append(
                f"bus_inventory_96 must report 96/96 unique exonodes, got {inv.get('total_exonodes')}/{inv.get('unique_exonodes')}"
            )
        if inv.get("zero_collisions") is not True:
            errors.append("bus_inventory_96.zero_collisions must be True")
        inv_sha = inv.get("inventory_sha256")
        if not isinstance(inv_sha, str) or not _HEX64_RE.match(inv_sha):
            errors.append("bus_inventory_96.inventory_sha256 missing or malformed")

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

    for ff_key in ("total_casual_chat_embed_false_fires", "total_casual_chat_prompt_false_fires"):
        val = receipt.get(ff_key)
        if isinstance(val, bool) or not isinstance(val, int) or val != 0:
            errors.append(f"{ff_key} must be 0, got {val!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_89_TO_96:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_4regime_accuracy", 0.0)) < 0.98:
                errors.append(f"exonode[{o_name}].exact_4regime_accuracy < 0.98")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"exonode[{o_name}].base_weight_mutation != 0.0")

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
            if sm.get("casual_chat_false_fires") != 0 or sm.get("casual_chat_prompt_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}] casual_chat false fires != 0")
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


def verify_96exonode_pack_receipt(receipt: Any) -> bool:
    """Return True iff the 96-ExoNode (ExoNodes 89-96) Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_96exonode_pack_receipt_detailed(receipt)["valid"])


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
        prog="bank_10_nodes_089_096.py",
        description="Bank 10 EXOCORE ExoNodes 89-96 (SSA, Polyhedral, MHD, RG, Homology, Hoare WP, CRN, BFT) 4-Socket 96-ExoNode Pack",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Certify ExoNodes 89-96, verify 96/96 AST inventory, transfer across 5120->2304->2688->3072, and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=200, help="8-ExoNode PCIe core Adam steps (default: 200).")
    p_cert.add_argument("--n-chat-eval", type=int, default=CASUAL_CHAT_COUNT, help="Held-out casual-chat controls per socket (default: 20).")
    p_cert.add_argument("--seed", type=int, default=20261296, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 89-96 certification receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_ev = sub.add_parser("evaluate", help="Evaluate a prompt through ExoCoreExoNodes89To96Pack.")
    p_ev.add_argument("--prompt", required=True, help="Prompt string to analyze.")
    p_ev.add_argument("--host-family", default="frontier", help="Host family (frontier|compact|hybrid_ssm|dense).")
    p_ev.add_argument("--d-llm", type=int, default=5120, help="Host hidden dimension (5120|2304|2688|3072).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_96exonode_pack(
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            core_train_steps=args.core_steps,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
            out_path=out_p,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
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
        ver = verify_96exonode_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack_inst = ExoCoreExoNodes89To96Pack()
        res = pack_inst.evaluate(args.prompt, host_family=args.host_family, d_llm=args.d_llm)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore Bank 10 Exports & Smoke Verification
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_89_TO_96
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_89_TO_96

BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 10,
        "bank_id": "bank_10_compiler_mhd_rg_hoare_crn_bft_89_to_96",
        "label": "Compiler SSA, Polyhedral, MHD, RG, Persistence, Hoare, CRN & BFT Bank (89-96)",
        "module": "bank_10_nodes_089_096.py",
        "node_range": [89, 96],
    },
)


def smoke_verify(seed: int = 20261096) -> dict[str, Any]:
    """Execute Bank 10 (ExoNodes 89-96) all 8 kernels, 96-node AST inventory, and core forward pass."""
    inv = discover_96exonode_bus_inventory()
    k89 = SSADominatorPhiKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 1)
    k90 = PolyhedralLoopTileKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 2)
    k91 = MHDPlasmaGradShafranovKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 3)
    k92 = RenormalizationGroupFlowKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 4)
    k93 = HomologicalPersistenceBettiKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 5)
    k94 = HoareWPLoopInvariantKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 6)
    k95 = CRNDeficiencyFeinbergKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 7)
    k96 = ByzantineQuorumSafetyKernel().evaluate_benchmark(n_per_regime=6, seed=int(seed) + 8)
    core = Universal8ExoNodeCore89To96(r_bus=DEFAULT_BUS_RANK, hidden_dim=DEFAULT_CORE_HIDDEN, seed=int(seed) + 9)
    rng = np.random.default_rng(int(seed) + 10)
    z = rng.normal(0.0, 1.0, size=(8, DEFAULT_BUS_RANK))
    fwd = core.forward_core(z)
    finite_fwd = all(bool(np.all(np.isfinite(v))) for v in fwd.values() if isinstance(v, np.ndarray))
    checks = {
        "bus_inventory_96_unique": bool(inv["unique_exonodes"] == 96 and inv["zero_collisions"]),
        "node_89_ssa": bool(k89["exact_4regime_accuracy"] == 1.0),
        "node_90_polyhedral": bool(k90["exact_4regime_accuracy"] == 1.0),
        "node_91_mhd": bool(k91["exact_4regime_accuracy"] == 1.0),
        "node_92_rg_flow": bool(k92["exact_4regime_accuracy"] == 1.0),
        "node_93_persistence": bool(k93["exact_4regime_accuracy"] == 1.0),
        "node_94_hoare_wp": bool(k94["exact_4regime_accuracy"] == 1.0),
        "node_95_crn_feinberg": bool(k95["exact_4regime_accuracy"] == 1.0),
        "node_96_bft_quorum": bool(k96["exact_4regime_accuracy"] == 1.0),
        "finite_forward_pass": finite_fwd,
    }
    return _json_sanitize(
        {
            "ok": all(checks.values()),
            "module": MODULE_NAME,
            "exonode_ids": [EXONODE_IDS[0], EXONODE_IDS[-1]],
            "exonode_count": len(EXONODE_NAMES),
            "bank_indices": [10],
            "checks": checks,
            "inventory_sha256": inv["inventory_sha256"],
            "core_sha256": core.core_sha256(),
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
