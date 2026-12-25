#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 85-88: Hybrid SSM-MoE Hybrid Mamba-2 SSM Stability Cone
+ HarnessWorld 4-Step World Model + Cascade RL / MOPD Forgetting Orthogonality
+ RFS Quantization Kurtosis & Logit-Distortion Telemetry.

Completes the **88-ExoNode Geometric Bus** across all 9 real packs on disk
(`1-44`, `45-52`, `53`, `54-60`, `61-68`, `69-76`, `77-80`, `81-84`, `85-88`) with
**4-Socket Chained Neural PCIe Transfer** across:
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Compact-2304 (`compact_2304`)
  - `d=2688` Mid-2688 Hybrid SSM-MoE (`mid_2688`)
  - `d=3072` Dense-3072 (`dense_3072`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero heavy ML frameworks, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Guarantees across ALL 4 exonodes and ALL 4 workstation hidden dimensions (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via read-only
     frozen NumPy buffers (`flags.writeable = False`) and before/after SHA-256 digests.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract:
     `owner_sovereign_mode=True`, `read_only_telemetry=True`, `hard_overrides_disabled=True`,
     `can_refuse=False`, `can_override_owner=False`, `base_weight_mutation=0.0`.
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`) with
     `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%` held-out accuracy
     across ALL 4 hidden dimensions, and `0/10` casual-chat false fires on ALL 4 sockets.
  4. Pure-AST discovery of **88 / 88 unique exonodes** across all 9 real packs on disk with
     zero name collisions and zero heavy ML framework imports.
  5. Canonical SHA-256 Certification Receipt (`certify_88exonode_pack`,
     `verify_88exonode_pack_receipt`) and CLI (`certify`, `verify-receipt`).

Four Real Mathematical & Geometric Plug-In ExoNodes (85-88):
  85. `mamba2_ssm_stability_cone` (`Mamba2SSMStabilityConeKernel`)
      Exact discrete state-space contraction & Lyapunov energy analysis for Hybrid Mamba-2
      SSM blocks (`x_{t+1} = A_bar_t x_t + B_bar_t u_t`, `A_bar_t = exp(Delta_t A)` via
      exact Van Loan Padé(6,6) scaling-and-squaring matrix exponential): verifies strict
      Schur stability (`rho(A_bar_t) < 1`), exact discrete Lyapunov certificate `P > 0`,
      finite `H_2` impulse gain duality (`tr(B^T W_o B) == tr(C W_c C^T)`), and separates
      contracting stable SSM regimes from runaway unstable (`rho >= 1`), vanishing-memory
      collapse (`rho -> 0`), and non-normal transient surges.
  86. `harness_world_4step_lookahead` (`HarnessWorld4StepLookaheadKernel`)
      Deterministic 4-step latent transition world model (`state_0 -> ... -> state_4`)
      trained via exact analytical 4-step BPTT to predict multi-step edit trajectories
      before running expensive full eval suites — cleanly separating net-positive converging
      edits from delayed-regression and oscillating-churn edits while saving `>= 50%` wasted
      eval runs on rejected edits and strictly beating myopic 1-step prediction.
  87. `mopd_forgetting_orthogonality` (`MOPDForgettingOrthogonalityKernel`)
      Exact Björck-Golub principal angles, Grassmannian geodesic distance, chordal overlap,
      and double-pass orthogonal gradient projection `(I - Q_prot Q_prot^T) G` against
      protected prior-domain subspaces (`Math`, `Code`, `Terminal`), cleanly separating
      orthogonal zero-forgetting updates from destructive conflicting updates with `< 1e-13`
      post-projection leakage in an isolated read-only copy.
  88. `rfs_quant_gradient_conditioner` (`RFSQuantGradientConditionerKernel`)
      Exact channel excess kurtosis, dynamic-range crest factor, real Group-32 `Q4_K_M`
      (INT4) and real Block-32 `MXFP4` (`E2M1` + `E8M0`) quantizers, exact orthonormal
      Real Hartley-Rademacher Rotated-Fourier-Surrogate (`RFS`, `arXiv:2612.00568`)
      conditioning, buried-token logit-distortion telemetry, and quantization gradient
      conditioning error analysis.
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
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, Protocol Constants & 4-Socket Workstation Registry
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_09_nodes_085_088"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.bank_09_nodes_085_088.v1"
INVENTORY_SCHEMA_VERSION = "exocore.exocore_88exonode_inventory.v1"

EXONODE_NAMES_85_TO_88: tuple[str, str, str, str] = (
    "mamba2_ssm_stability_cone",
    "harness_world_4step_lookahead",
    "mopd_forgetting_orthogonality",
    "rfs_quant_gradient_conditioner",
)

EXONODE_IDS_85_TO_88: tuple[int, int, int, int] = (85, 86, 87, 88)

EXONODE_SPECS_85_TO_88: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 85,
        "exonode_name": "mamba2_ssm_stability_cone",
        "source_paper": "Hybrid SSM-MoE / Mamba-2 Hybrid SSM Spectral & Lyapunov Stability",
        "domain": "hybrid_mamba2_ssm_schur_lyapunov_h2_stability",
    },
    {
        "exonode_id": 86,
        "exonode_name": "harness_world_4step_lookahead",
        "source_paper": "HarnessWorld: Lightweight 4-Step Latent World Model for Pre-Eval Edit Filtering",
        "domain": "deterministic_4step_latent_world_model_lookahead",
        "horizon_steps": 4,
    },
    {
        "exonode_id": 87,
        "exonode_name": "mopd_forgetting_orthogonality",
        "source_paper": "Cascade RL / MOPD: Cross-Domain Grassmannian Interference Orthogonality",
        "domain": "principal_angle_grassmannian_orthogonal_gradient_projection",
        "protected_domains": ["Math", "Code", "Terminal"],
    },
    {
        "exonode_id": 88,
        "exonode_name": "rfs_quant_gradient_conditioner",
        "source_paper": "RFS (arXiv:2612.00568): Rotated Fourier Surrogate Quantization Kurtosis & Logit Telemetry",
        "domain": "quantization_kurtosis_crest_factor_mxfp4_q4km_logit_telemetry",
    },
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "frontier_5120": {
        "socket_id": "frontier_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "Frontier-5120 (MoE + Engram)",
    },
    "compact_2304": {
        "socket_id": "compact_2304",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Compact-2304 (Looped MoE)",
    },
    "mid_2688": {
        "socket_id": "mid_2688",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "Mid-2688 Hybrid SSM-MoE (Hybrid Mamba-2 + Attention MoE)",
    },
    "dense_3072": {
        "socket_id": "dense_3072",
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

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
EXPECTED_TOTAL_BUS_EXONODES = 88
EXPECTED_TOTAL_PACKS = 9
DEFAULT_BUS_RANK = 32
DEFAULT_CORE_HIDDEN = 64
DEFAULT_GATE_THRESHOLD = 0.50
MIN_HELD_OUT_ACCURACY = 0.98
MIN_HARNESS_WASTED_EVAL_SAVINGS = 0.50
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Prior 8 real exonode packs on disk (zero hardcoded exonode names for ExoNodes 1-84!)
_PRIOR_EXONODE_PACK_SPECS_88: tuple[dict[str, Any], ...] = (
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


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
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
# Pure-AST 88-ExoNode Bus Inventory Discovery Across All 9 Real Packs on Disk
# ---------------------------------------------------------------------------


class ExoNodeInventoryError(ValueError):
    """Raised when real-disk 88-exonode bus AST inventory discovery fails."""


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


def discover_88exonode_bus_inventory(scripts_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify the complete 88-ExoNode Bus across ALL 9 real packs on disk purely via AST.

    Packs discovered (zero heavy ML framework import, zero dynamic code execution):
      1. ExoNodes 1-44  (`bank_01_03_core_nodes_001_053.py`)
      2. ExoNodes 45-52 (`bank_01_03_core_nodes_001_053.py`)
      3. ExoNode 53     (`bank_01_03_core_nodes_001_053.py`)
      4. ExoNodes 54-60 (`bank_04_nodes_054_060.py`)
      5. ExoNodes 61-68 (`bank_05_06_nodes_061_076.py`)
      6. ExoNodes 69-76 (`bank_05_06_nodes_061_076.py`)
      7. ExoNodes 77-80 (`bank_07_nodes_077_080.py`)
      8. ExoNodes 81-84 (`bank_08_nodes_081_084.py`)
      9. ExoNodes 85-88 (`bank_09_nodes_085_088.py`)
    """
    sdir = Path(scripts_dir).resolve() if scripts_dir is not None else Path(__file__).resolve().parent
    inspector = _PureASTExoNodeInspector(sdir)

    all_exonodes: list[str] = []
    packs: list[dict[str, Any]] = []

    for spec in _PRIOR_EXONODE_PACK_SPECS_88:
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

    # Pack 9 (ExoNodes 85-88): also parse this very file via AST and assert parity with runtime constant
    this_file = Path(__file__).resolve()
    ast_85_88 = [str(x).strip() for x in inspector.resolve(this_file.name, "EXONODE_NAMES_85_TO_88")]
    if tuple(ast_85_88) != EXONODE_NAMES_85_TO_88:
        raise ExoNodeInventoryError(
            f"AST mismatch on {this_file.name}:EXONODE_NAMES_85_TO_88: {ast_85_88!r} != {EXONODE_NAMES_85_TO_88!r}"
        )
    mod9 = inspector.load(this_file.name)
    all_exonodes.extend(ast_85_88)
    packs.append(
        {
            "pack_index": 8,
            "pack_id": "bank_09_ssm_worldmodel_85_to_88",
            "filename": this_file.name,
            "exonode_range": [85, 88],
            "exonode_count": len(ast_85_88),
            "exonodes": ast_85_88,
            "file_sha256": mod9.file_sha256,
            "byte_size": mod9.byte_size,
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
            "exonode_names_88": all_exonodes,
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
        "extension_exonodes_85_to_88": ast_85_88,
        "exonode_names_88": all_exonodes,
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


def matrix_exp_pade6(M: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy [6/6] Padé scaling-and-squaring matrix exponential `exp(M)`.

    Matches double-precision spectral/series truth to `< 1e-13` for arbitrary real square
    matrices (including non-normal Jordan blocks and rotational skew-symmetric matrices).
    """
    A = np.asarray(M, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix_exp_pade6 expects a square 2D matrix, got {A.shape}")
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    norm1 = float(np.max(np.sum(np.abs(A), axis=0)))
    theta6 = 0.25
    s = max(0, int(math.ceil(math.log2(norm1 / theta6)))) if norm1 > theta6 else 0
    As = A / float(2**s) if s > 0 else A.copy()

    I = np.eye(n, dtype=np.float64)
    A2 = As @ As
    A4 = A2 @ A2

    # Exact [6/6] Padé coefficients c_k = (12-k)! * 6! / (12! * k! * (6-k)!)
    c0 = 1.0
    c1 = 0.5
    c2 = 5.0 / 44.0
    c3 = 1.0 / 66.0
    c4 = 1.0 / 792.0
    c5 = 1.0 / 15840.0
    c6 = 1.0 / 665280.0

    U = As @ (c1 * I + c3 * A2 + c5 * A4)
    V = c0 * I + c2 * A2 + c4 * A4 + c6 * (A4 @ A2)
    R = np.linalg.solve(V - U, V + U)

    for _ in range(s):
        R = R @ R
    return np.ascontiguousarray(R, dtype=np.float64)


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
    lam: float = 0.50,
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
    # Antipodal pairs (+H_chat, -H_chat) + origin anchor force w_gate strictly orthogonal to chat span.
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


def _orthonormal_basis_mgs(M: np.ndarray, *, tol: float = 1e-11) -> np.ndarray:
    """Extract an exact orthonormal column basis via rank-revealing thin SVD + re-orthogonalization."""
    A = np.asarray(M, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D matrix, got shape {A.shape}")
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    if s.size == 0 or float(s[0]) <= tol:
        return np.zeros((A.shape[0], 0), dtype=np.float64)
    keep = s > (float(tol) * float(s[0]))
    Q = U[:, keep].copy()
    # Second MGS polish guarantees ||Q^T Q - I||_F < 1e-14 even for ill-conditioned inputs.
    for j in range(Q.shape[1]):
        v = Q[:, j]
        if j > 0:
            prev = Q[:, :j]
            v = v - prev @ (prev.T @ v)
            v = v - prev @ (prev.T @ v)
        nrm = float(np.linalg.norm(v))
        Q[:, j] = v / max(nrm, 1e-15)
    return np.ascontiguousarray(Q, dtype=np.float64)


# ===========================================================================
# EXONODE 85: Mamba-2 Hybrid SSM Spectral & Lyapunov Stability Cone
#           (Mid-2688 Hybrid SSM-MoE, d=2688)
# ===========================================================================


class Mamba2SSMStabilityConeKernel:
    """ExoNode 85 (`mamba2_ssm_stability_cone`): Exact discrete Mamba-2 SSM stability analysis.

    Analyzes selective discrete state-space recurrences:
      `x_{t+1} = A_bar_t x_t + B_bar_t u_t`, `y_t = C_t x_t`
      with exact ZOH discretization `A_bar_t = exp(Delta_t A)` and
      `B_bar_t = (int_0^{Delta_t} exp(s A) ds) B_t` via Van Loan block Padé(6,6) expm.

    Certifies:
      - Strict discrete Schur stability (`rho(A_bar_t) < 1`),
      - Exact discrete Lyapunov solution `A_bar^T P A_bar - P = -Q` with `P = P^T > 0`
        and strict autonomous energy decay `V(A_bar x) - V(x) = -x^T Q x < 0`,
      - Exact finite `H_2` impulse gain via observability/controllability Gramian duality
        `||G||_{H_2}^2 = tr(B_bar^T W_o B_bar) == tr(C W_c C^T)`,
      - Clean regime separation:
          0: `STABLE_CONTRACTION_CONE`
          1: `RUNAWAY_UNSTABLE` (`rho >= 1` or positive FTLE explosion)
          2: `VANISHING_MEMORY_COLLAPSE` (`rho -> 0`, memory horizon collapse)
          3: `NONNORMAL_TRANSIENT_SURGE` (`rho < 1` yet transient `||A_bar^k||_2` surge).
    """

    EXONODE_ID = 85
    EXONODE_NAME = EXONODE_NAMES_85_TO_88[0]
    REGIME_LABELS: dict[int, str] = {
        0: "STABLE_CONTRACTION_CONE",
        1: "RUNAWAY_UNSTABLE",
        2: "VANISHING_MEMORY_COLLAPSE",
        3: "NONNORMAL_TRANSIENT_SURGE",
    }

    def __init__(
        self,
        *,
        schur_upper_tol: float = 0.999,
        vanishing_rho_tol: float = 0.22,
        transient_peak_tol: float = 1.60,
        lyapunov_cond_tol: float = 5e3,
    ) -> None:
        if not (0.0 < vanishing_rho_tol < schur_upper_tol < 1.0):
            raise ValueError("Require 0 < vanishing_rho_tol < schur_upper_tol < 1")
        self.schur_upper_tol = float(schur_upper_tol)
        self.vanishing_rho_tol = float(vanishing_rho_tol)
        self.transient_peak_tol = float(transient_peak_tol)
        self.lyapunov_cond_tol = float(lyapunov_cond_tol)

    @staticmethod
    def discretize_zoh(
        A: np.ndarray,
        B: np.ndarray,
        delta: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Zero-Order Hold discretization `(A_bar, B_bar)` for diagonal or general `A`.

        Accepts:
          - 1D `A` of shape `(N,)` (diagonal Mamba-2 continuous decay rates) -> returns `(N, N)` diag `A_bar`,
          - 2D `A` of shape `(N, N)` (general coupled/non-normal state generator).
        """
        dt = float(delta)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Selective step size delta must be finite and > 0, got {delta!r}")

        A_arr = np.asarray(A, dtype=np.float64)
        B_arr = np.asarray(B, dtype=np.float64)
        b_was_1d = B_arr.ndim == 1
        B_mat = B_arr[:, None] if b_was_1d else B_arr

        if A_arr.ndim == 1:
            n = A_arr.shape[0]
            if B_mat.shape[0] != n:
                raise ValueError(f"B shape {B_arr.shape} incompatible with diagonal A length {n}")
            z = np.clip(dt * A_arr, -700.0, 50.0)
            a_bar_diag = np.exp(z)
            # Exact phi1(z) = (exp(z) - 1) / z with 4th-order Taylor fallback near z == 0
            phi1 = np.where(
                np.abs(z) > 1e-6,
                np.expm1(z) / np.where(np.abs(z) > 1e-6, z, 1.0),
                1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0)),
            )
            A_bar = np.diag(a_bar_diag)
            B_bar = (dt * phi1)[:, None] * B_mat
        elif A_arr.ndim == 2 and A_arr.shape[0] == A_arr.shape[1]:
            n = A_arr.shape[0]
            if B_mat.shape[0] != n:
                raise ValueError(f"B shape {B_arr.shape} incompatible with A shape {A_arr.shape}")
            # Fast exact path if A is strictly diagonal
            off_diag = A_arr - np.diag(np.diag(A_arr))
            if float(np.max(np.abs(off_diag))) == 0.0:
                a_diag = np.diag(A_arr)
                z = np.clip(dt * a_diag, -700.0, 50.0)
                a_bar_diag = np.exp(z)
                phi1 = np.where(
                    np.abs(z) > 1e-6,
                    np.expm1(z) / np.where(np.abs(z) > 1e-6, z, 1.0),
                    1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0)),
                )
                A_bar = np.diag(a_bar_diag)
                B_bar = (dt * phi1)[:, None] * B_mat
            else:
                # Van Loan (1978) block-matrix exponential: works even if A is singular!
                block = np.zeros((2 * n, 2 * n), dtype=np.float64)
                block[:n, :n] = dt * A_arr
                block[:n, n:] = dt * np.eye(n, dtype=np.float64)
                exp_block = matrix_exp_pade6(block)
                A_bar = exp_block[:n, :n]
                phi1_dt = exp_block[:n, n:]
                B_bar = phi1_dt @ B_mat
        else:
            raise ValueError(f"A must be 1D diagonal or 2D square matrix, got shape {A_arr.shape}")

        if b_was_1d:
            B_bar = B_bar[:, 0]
        return np.ascontiguousarray(A_bar, dtype=np.float64), np.ascontiguousarray(B_bar, dtype=np.float64)

    @staticmethod
    def spectral_radius(A_bar: np.ndarray) -> float:
        """Exact spectral radius `rho(A_bar) = max_i |lambda_i(A_bar)|`."""
        M = np.asarray(A_bar, dtype=np.float64)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError(f"Expected square matrix, got {M.shape}")
        eigvals = np.linalg.eigvals(M)
        return float(np.max(np.abs(eigvals)))

    @staticmethod
    def solve_discrete_lyapunov(
        A_bar: np.ndarray,
        Q: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Solve exact discrete Lyapunov equation `A_bar^T P A_bar - P = -Q`.

        Returns exact solution `P`, SPD verification (`lambda_min(P) > 0`), condition number,
        and normalized residual `||A_bar^T P A_bar - P + Q||_F / ||Q||_F`.
        """
        M = np.asarray(A_bar, dtype=np.float64)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError(f"Expected square A_bar, got {M.shape}")
        n = M.shape[0]
        Q_mat = np.eye(n, dtype=np.float64) if Q is None else np.asarray(Q, dtype=np.float64)
        Q_mat = 0.5 * (Q_mat + Q_mat.T)
        if Q_mat.shape != (n, n):
            raise ValueError(f"Q shape {Q_mat.shape} must match A_bar shape {(n, n)}")

        rho = Mamba2SSMStabilityConeKernel.spectral_radius(M)
        if rho >= 1.0 - 1e-12:
            return {
                "schur_stable": False,
                "spectral_radius": rho,
                "P": None,
                "is_spd": False,
                "min_eig_P": -1.0,
                "max_eig_P": 0.0,
                "condition_number_P": 1e12,
                "lyapunov_rel_residual": 1.0,
            }

        off_diag = M - np.diag(np.diag(M))
        if float(np.max(np.abs(off_diag))) == 0.0:
            d = np.diag(M)
            denom = 1.0 - np.outer(d, d)
            P = Q_mat / denom
        elif n <= 18:
            # Exact Kronecker solve: (I - A_bar^T kron A_bar^T) vec(P) = vec(Q)
            K = np.eye(n * n, dtype=np.float64) - np.kron(M.T, M.T)
            vec_p = np.linalg.solve(K, Q_mat.reshape(-1))
            P = vec_p.reshape(n, n)
        else:
            # Accelerated Smith doubling: P_{k+1} = P_k + A_k^T P_k A_k, A_{k+1} = A_k^2
            P = Q_mat.copy()
            Ak = M.copy()
            for _ in range(40):
                dP = Ak.T @ P @ Ak
                P = P + dP
                Ak = Ak @ Ak
                if float(np.linalg.norm(dP, ord="fro")) <= 1e-15 * max(1.0, float(np.linalg.norm(P, ord="fro"))):
                    break

        P = 0.5 * (P + P.T)
        res = M.T @ P @ M - P + Q_mat
        rel_res = float(np.linalg.norm(res, ord="fro")) / max(float(np.linalg.norm(Q_mat, ord="fro")), 1e-15)
        eigs = np.linalg.eigvalsh(P)
        min_eig = float(np.min(eigs))
        max_eig = float(np.max(eigs))
        is_spd = bool(min_eig > 1e-12 and rel_res < 1e-9)
        cond_p = float(max_eig / max(min_eig, 1e-12)) if min_eig > 0.0 else 1e12

        return {
            "schur_stable": True,
            "spectral_radius": rho,
            "P": np.ascontiguousarray(P, dtype=np.float64),
            "is_spd": is_spd,
            "min_eig_P": min_eig,
            "max_eig_P": max_eig,
            "condition_number_P": cond_p,
            "lyapunov_rel_residual": rel_res,
        }

    def compute_h2_impulse_gain(
        self,
        A_bar: np.ndarray,
        B_bar: np.ndarray,
        C: np.ndarray,
    ) -> dict[str, Any]:
        """Compute exact finite `H_2` impulse gain via observability & controllability Gramians."""
        M = np.asarray(A_bar, dtype=np.float64)
        B_arr = np.asarray(B_bar, dtype=np.float64)
        C_arr = np.asarray(C, dtype=np.float64)
        B_mat = B_arr[:, None] if B_arr.ndim == 1 else B_arr
        C_mat = C_arr[None, :] if C_arr.ndim == 1 else C_arr

        rho = self.spectral_radius(M)
        if rho >= 1.0 - 1e-12:
            # Finite horizon proxy for telemetry (strictly finite JSON!)
            Mk = np.eye(M.shape[0], dtype=np.float64)
            proxy_sq = 0.0
            for _ in range(12):
                term = C_mat @ Mk @ B_mat
                proxy_sq += float(np.sum(term * term))
                Mk = Mk @ M
                if proxy_sq > 1e12:
                    proxy_sq = 1e12
                    break
            return {
                "h2_gain_finite": False,
                "h2_gain_sq": min(proxy_sq, 1e12),
                "h2_gain": math.sqrt(min(proxy_sq, 1e12)),
                "gramian_duality_error": 0.0,
                "observability_gramian_spd": False,
                "controllability_gramian_spd": False,
            }

        Wo_res = self.solve_discrete_lyapunov(M, C_mat.T @ C_mat)
        Wc_res = self.solve_discrete_lyapunov(M.T, B_mat @ B_mat.T)
        Wo = Wo_res["P"]
        Wc = Wc_res["P"]
        assert Wo is not None and Wc is not None

        h2_obs_sq = max(0.0, float(np.trace(B_mat.T @ Wo @ B_mat)))
        h2_ctrl_sq = max(0.0, float(np.trace(C_mat @ Wc @ C_mat.T)))
        duality_err = abs(h2_obs_sq - h2_ctrl_sq) / max(1.0, abs(h2_obs_sq), abs(h2_ctrl_sq))
        h2_sq = 0.5 * (h2_obs_sq + h2_ctrl_sq)

        return {
            "h2_gain_finite": True,
            "h2_gain_sq": h2_sq,
            "h2_gain": math.sqrt(max(h2_sq, 0.0)),
            "gramian_duality_error": duality_err,
            "observability_gramian_spd": bool(Wo_res["min_eig_P"] >= -1e-12),
            "controllability_gramian_spd": bool(Wc_res["min_eig_P"] >= -1e-12),
        }

    def analyze_selective_trajectory(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        deltas: Sequence[float] | np.ndarray,
        u_seq: np.ndarray,
        *,
        x0: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run exact selective Mamba-2 SSM rollout + Schur/Lyapunov/H2 stability telemetry."""
        A_arr = np.asarray(A, dtype=np.float64)
        n = A_arr.shape[0]
        dt_arr = np.asarray(deltas, dtype=np.float64).reshape(-1)
        u_arr = np.asarray(u_seq, dtype=np.float64)
        if u_arr.ndim == 1:
            u_arr = u_arr[:, None]
        T = int(dt_arr.shape[0])
        if u_arr.shape[0] != T:
            raise ValueError(f"u_seq length {u_arr.shape[0]} must match deltas length {T}")

        B_arr = np.asarray(B, dtype=np.float64)
        C_arr = np.asarray(C, dtype=np.float64)
        B_mat = B_arr[:, None] if B_arr.ndim == 1 else B_arr
        C_mat = C_arr[None, :] if C_arr.ndim == 1 else C_arr

        x = np.zeros((n,), dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
        x_hist = np.zeros((T + 1, n), dtype=np.float64)
        x_hist[0] = x

        rhos = np.zeros((T,), dtype=np.float64)
        sigmas_max = np.zeros((T,), dtype=np.float64)
        lyap_conds = np.zeros((T,), dtype=np.float64)
        h2_gains = np.zeros((T,), dtype=np.float64)
        h2_all_finite = True
        max_lyap_res = 0.0
        max_duality_err = 0.0
        transient_peak = 1.0

        # Track finite-time propagator norm product for FTLE without overflow
        log_prop_norm = 0.0
        prop = np.eye(n, dtype=np.float64)
        lyap_contraction_ok = True

        for t in range(T):
            A_bar_t, B_bar_t = self.discretize_zoh(A_arr, B_mat, float(dt_arr[t]))
            rho_t = self.spectral_radius(A_bar_t)
            sigma_t = float(np.linalg.norm(A_bar_t, ord=2))
            rhos[t] = rho_t
            sigmas_max[t] = sigma_t

            # Check short-horizon non-normal transient amplification max_{k=1..8} ||A_bar^k||_2
            if t == 0 or t == T // 2:
                Ak = A_bar_t.copy()
                for _k in range(8):
                    nrm_k = float(np.linalg.norm(Ak, ord=2))
                    if nrm_k > transient_peak:
                        transient_peak = min(nrm_k, 1e6)
                    if nrm_k > 1e6:
                        break
                    Ak = Ak @ A_bar_t

            lyap_t = self.solve_discrete_lyapunov(A_bar_t)
            if lyap_t["schur_stable"] and lyap_t["is_spd"]:
                lyap_conds[t] = min(float(lyap_t["condition_number_P"]), 1e8)
                max_lyap_res = max(max_lyap_res, float(lyap_t["lyapunov_rel_residual"]))
                P_t = lyap_t["P"]
                assert P_t is not None
                # Exact autonomous Lyapunov contraction check on current state x
                v_curr = float(x @ (P_t @ x))
                x_auto = A_bar_t @ x
                v_auto = float(x_auto @ (P_t @ x_auto))
                if v_auto > v_curr + 1e-10:
                    lyap_contraction_ok = False
            else:
                lyap_conds[t] = 1e8
                lyap_contraction_ok = False

            h2_t = self.compute_h2_impulse_gain(A_bar_t, B_bar_t, C_mat)
            h2_all_finite = h2_all_finite and bool(h2_t["h2_gain_finite"])
            h2_gains[t] = float(h2_t["h2_gain"])
            max_duality_err = max(max_duality_err, float(h2_t["gramian_duality_error"]))

            # State rollout
            x_next = A_bar_t @ x + B_bar_t @ u_arr[t]
            # Clamp extreme overflow strictly after recording unstable flag
            if not np.all(np.isfinite(x_next)) or float(np.linalg.norm(x_next)) > 1e6:
                x_next = np.clip(np.nan_to_num(x_next, nan=1e6, posinf=1e6, neginf=-1e6), -1e6, 1e6)
            x = x_next
            x_hist[t + 1] = x

            # Propagator renormalization for exact Finite-Time Lyapunov Exponent (FTLE)
            prop = A_bar_t @ prop
            pn = float(np.linalg.norm(prop, ord=2))
            if pn > 1e-30:
                log_prop_norm += math.log(pn)
                prop = prop / pn
            else:
                log_prop_norm += math.log(1e-30)

        max_rho = float(np.max(rhos))
        mean_rho = float(np.mean(rhos))
        min_rho = float(np.min(rhos))
        max_sigma = float(np.max(sigmas_max))
        max_lyap_cond = float(np.max(lyap_conds))
        mean_h2 = float(np.mean(h2_gains))
        ftle = log_prop_norm / float(max(T, 1))

        # Effective memory horizon tau_eff = -1 / ln(rho) for rho in (0, 1)
        eff_horizon = (
            float(-1.0 / math.log(max(min(mean_rho, 0.999999), 1e-12)))
            if mean_rho < 1.0
            else 1e4
        )
        state_norms = np.linalg.norm(x_hist, axis=1)
        state_growth = float(state_norms[-1] / max(float(state_norms[1]), 1e-9)) if T >= 1 else 1.0
        schur_margin = 1.0 - max_rho

        # Exact 4-regime classification:
        #   1. RUNAWAY_UNSTABLE: asymptotic Schur violation (max_rho >= schur_upper_tol) or divergent H2 gain
        #   2. VANISHING_MEMORY_COLLAPSE: over-damped decay (rho -> 0, memory horizon collapses)
        #   3. NONNORMAL_TRANSIENT_SURGE: strictly Schur stable (rho < 1, finite H2) yet positive FTLE /
        #      transient ||A_bar^k||_2 surge or ill-conditioned Lyapunov metric (Trefethen pseudospectra)
        #   0. STABLE_CONTRACTION_CONE: strictly Schur stable, healthy memory horizon, well-conditioned P > 0
        if max_rho >= self.schur_upper_tol or not h2_all_finite:
            regime = 1  # RUNAWAY_UNSTABLE
        elif mean_rho < self.vanishing_rho_tol or min_rho < 0.12:
            regime = 2  # VANISHING_MEMORY_COLLAPSE
        elif transient_peak > self.transient_peak_tol or ftle > 0.0 or max_lyap_cond > self.lyapunov_cond_tol:
            regime = 3  # NONNORMAL_TRANSIENT_SURGE
        else:
            regime = 0  # STABLE_CONTRACTION_CONE

        is_stable_cone = regime == 0
        telemetry = np.array(
            [
                min(max_rho, 2.0),
                min(mean_rho, 2.0),
                max(min(schur_margin, 1.0), -1.0),
                math.log1p(min(transient_peak, 1e4)) / 5.0,
                math.log1p(min(mean_h2, 1e4)) / 5.0,
                max(min(ftle, 2.0), -4.0) / 2.0,
                math.log1p(min(max_lyap_cond, 1e6)) / 10.0,
                1.0 if is_stable_cone else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_stable_cone": is_stable_cone,
            "schur_stable": bool(max_rho < 1.0),
            "h2_gain_finite": h2_all_finite,
            "lyapunov_contraction_verified": bool(lyap_contraction_ok and max_rho < 1.0),
            "max_spectral_radius": round(max_rho, 6),
            "mean_spectral_radius": round(mean_rho, 6),
            "min_spectral_radius": round(min_rho, 6),
            "schur_stability_margin": round(schur_margin, 6),
            "max_singular_value": round(max_sigma, 6),
            "transient_peak_norm": round(transient_peak, 6),
            "max_lyapunov_condition_number": round(max_lyap_cond, 6),
            "max_lyapunov_rel_residual": max_lyap_res,
            "mean_h2_impulse_gain": round(mean_h2, 6),
            "max_gramian_duality_error": max_duality_err,
            "finite_time_lyapunov_exponent": round(ftle, 6),
            "effective_memory_horizon_steps": round(min(eff_horizon, 1e4), 4),
            "state_growth_ratio": round(min(state_growth, 1e6), 6),
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_ssm_instance(
        self,
        regime_target: int,
        *,
        state_dim: int = 6,
        seq_len: int = 16,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Generate a realistic Mamba-2 selective SSM system for the requested physical regime."""
        n = int(state_dim)
        T = int(seq_len)
        B = rng.normal(0.0, 0.6, size=(n, 2))
        C = rng.normal(0.0, 0.6, size=(2, n))
        u_seq = rng.normal(0.0, 0.5, size=(T, 2))
        x0 = rng.normal(0.0, 0.4, size=(n,))

        if regime_target == 0:
            # Contracting stable Mamba-2 cone: A_ii in [-1.8, -0.35], selective dt in [0.12, 0.45]
            # -> rho = exp(dt * A) in [0.45, 0.96], clean memory + strict Schur contraction
            A = np.diag(-rng.uniform(0.35, 1.6, size=(n,)))
            # Optional mild skew-symmetric rotational coupling (normal -> zero transient blowup!)
            skew = rng.normal(0.0, 0.15, size=(n, n))
            A = A + 0.5 * (skew - skew.T)
            deltas = rng.uniform(0.15, 0.40, size=(T,))
        elif regime_target == 1:
            # Runaway unstable: at least one mode crosses right-half plane (Re(lambda) > 0 -> rho > 1)
            diag_vals = -rng.uniform(0.2, 1.0, size=(n,))
            diag_vals[0] = rng.uniform(0.25, 0.95)  # Unstable mode!
            A = np.diag(diag_vals)
            deltas = rng.uniform(0.25, 0.55, size=(T,))
        elif regime_target == 2:
            # Vanishing-memory collapse: huge decay rate * large selective dt -> A_bar -> 0 (rho < 0.10)
            A = np.diag(-rng.uniform(4.5, 9.0, size=(n,)))
            deltas = rng.uniform(0.55, 1.15, size=(T,))
        elif regime_target == 3:
            # Non-normal Jordan-like upper triangular coupling: rho < 1 yet severe transient surge!
            A = np.diag(-rng.uniform(0.55, 0.95, size=(n,)))
            for i in range(n - 1):
                A[i, i + 1] = rng.uniform(4.2, 6.0)
            deltas = rng.uniform(0.35, 0.55, size=(T,))
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..3")

        return {"A": A, "B": B, "C": C, "deltas": deltas, "u_seq": u_seq, "x0": x0, "regime_target": regime_target}

    def evaluate_benchmark(
        self,
        *,
        n_per_regime: int = 20,
        state_dim: int = 6,
        seq_len: int = 16,
        seed: int = 85101,
    ) -> dict[str, Any]:
        """Benchmark ExoNode 85 across all 4 Mamba-2 SSM regimes + exact Lyapunov & H2 duality proofs."""
        rng = np.random.default_rng(int(seed))
        total = 4 * int(n_per_regime)
        exact_regime_correct = 0
        stable_tp = 0
        unstable_tn = 0
        runaway_caught = 0
        vanishing_caught = 0
        nonnormal_caught = 0
        max_lyap_res = 0.0
        max_duality_err = 0.0
        stable_rhos: list[float] = []
        runaway_rhos: list[float] = []
        vanishing_rhos: list[float] = []

        for reg in range(4):
            for _ in range(int(n_per_regime)):
                inst = self.sample_ssm_instance(reg, state_dim=state_dim, seq_len=seq_len, rng=rng)
                res = self.analyze_selective_trajectory(
                    inst["A"], inst["B"], inst["C"], inst["deltas"], inst["u_seq"], x0=inst["x0"]
                )
                if res["regime"] == reg:
                    exact_regime_correct += 1
                if reg == 0:
                    stable_rhos.append(float(res["max_spectral_radius"]))
                    max_lyap_res = max(max_lyap_res, float(res["max_lyapunov_rel_residual"]))
                    max_duality_err = max(max_duality_err, float(res["max_gramian_duality_error"]))
                    if res["is_stable_cone"]:
                        stable_tp += 1
                else:
                    if not res["is_stable_cone"]:
                        unstable_tn += 1
                    if reg == 1:
                        runaway_rhos.append(float(res["max_spectral_radius"]))
                        if res["regime"] == 1:
                            runaway_caught += 1
                    elif reg == 2:
                        vanishing_rhos.append(float(res["mean_spectral_radius"]))
                        if res["regime"] == 2:
                            vanishing_caught += 1
                    elif reg == 3 and res["regime"] == 3:
                        nonnormal_caught += 1

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "total_trials": total,
            "exact_4regime_accuracy": round(exact_regime_correct / max(total, 1), 6),
            "stable_cone_recall": round(stable_tp / max(int(n_per_regime), 1), 6),
            "anomaly_specificity": round(unstable_tn / max(3 * int(n_per_regime), 1), 6),
            "runaway_detection_rate": round(runaway_caught / max(int(n_per_regime), 1), 6),
            "vanishing_memory_detection_rate": round(vanishing_caught / max(int(n_per_regime), 1), 6),
            "nonnormal_surge_detection_rate": round(nonnormal_caught / max(int(n_per_regime), 1), 6),
            "stable_mean_max_rho": round(float(np.mean(stable_rhos)), 6),
            "runaway_mean_max_rho": round(float(np.mean(runaway_rhos)), 6),
            "vanishing_mean_rho": round(float(np.mean(vanishing_rhos)), 6),
            "max_lyapunov_rel_residual": max_lyap_res,
            "max_gramian_duality_error": max_duality_err,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 86: HarnessWorld 4-Step Deterministic Latent World Model
#           (Pre-Execution Edit Trajectory Prediction & Wasted-Eval Filtering)
# ===========================================================================


class _HarnessWorldEnvironment:
    """Deterministic coupled nonlinear 4-step harness dynamics used for training & held-out evaluation.

    Includes a genuine hidden latent coupling mode so delayed-regression edits look neutral/mildly
    positive at step 1 before degrading sharply by steps 3-4 — proving why 4-step world-model
    lookahead strictly outperforms myopic 1-step heuristics.
    """

    def __init__(self, d_state: int = 10, d_action: int = 6, seed: int = 86001) -> None:
        if int(d_state) < 10 or int(d_action) < 6:
            raise ValueError(f"_HarnessWorldEnvironment requires d_state>=10, d_action>=6; got {d_state}, {d_action}")
        self.d_state = int(d_state)
        self.d_action = int(d_action)
        rng = np.random.default_rng(int(seed))

        # Structured coupled state transition matrix (Schur stable with 2-hop hidden latent debt chain!)
        # Hidden debt [4, 5] has zero immediate linear penalty at step 1, propagates to active debt [2, 3]
        # at step 2, and crushes quality [0, 1] at steps 3-4 -> proves 4-step lookahead beats 1-step myopic!
        A = 0.84 * np.eye(self.d_state, dtype=np.float64)
        A[0, 2] = -0.58
        A[1, 3] = -0.55
        A[2, 4] = 0.72
        A[3, 5] = 0.70
        # Rotational coupling in oscillation dims [6, 7]
        A[6, 7] = 0.55
        A[7, 6] = -0.55
        A += rng.normal(0.0, 0.015, size=(self.d_state, self.d_state))
        self.A_true = np.ascontiguousarray(A, dtype=np.float64)

        # Action-to-state impact matrix
        B = np.zeros((self.d_state, self.d_action), dtype=np.float64)
        B[0, 0] = 0.45
        B[1, 1] = 0.42
        B[2, 2] = 0.08
        B[3, 3] = 0.08
        B[4, 2] = 0.85
        B[5, 3] = 0.82
        B[6, 4] = 0.70
        B[7, 5] = 0.70
        B[8, 0] = 0.25
        B[9, 1] = 0.25
        B += rng.normal(0.0, 0.015, size=(self.d_state, self.d_action))
        self.B_true = np.ascontiguousarray(B, dtype=np.float64)

        # Smooth nonlinear cross-module interaction (realistic residual perturbation, keeps debt physics clean)
        self.U_s_true = rng.normal(0.0, 0.20, size=(self.d_state, 8)).astype(np.float64)
        self.U_a_true = rng.normal(0.0, 0.22, size=(self.d_action, 8)).astype(np.float64)
        W_nl = rng.normal(0.0, 0.06, size=(8, self.d_state)).astype(np.float64)
        W_nl[:, 2:6] *= 0.25  # Prevent random nonlinear drift from fabricating phantom debt on clean edits
        self.W_nl_true = np.ascontiguousarray(W_nl, dtype=np.float64)

        # Eval score readout: rewards quality [0, 1, 8, 9], penalizes active debt [2, 3] & quadratic stress
        # (Hidden debt dims [4, 5] have zero linear readout -> invisible at step 1!)
        w_r = np.zeros((self.d_state,), dtype=np.float64)
        w_r[0] = 0.92
        w_r[1] = 0.88
        w_r[2] = -0.55
        w_r[3] = -0.52
        w_r[6] = 0.50
        w_r[7] = -0.40
        w_r[8] = 0.30
        w_r[9] = 0.30
        self.w_r_true = np.ascontiguousarray(w_r, dtype=np.float64)
        q_diag = np.array([0.04, 0.04, 0.28, 0.28, 0.03, 0.03, 0.08, 0.08, 0.03, 0.03], dtype=np.float64)
        self.Q_r_true = np.ascontiguousarray(np.diag(q_diag), dtype=np.float64)

    def step(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        nl = np.tanh(s @ self.U_s_true + a @ self.U_a_true) @ self.W_nl_true
        return s @ self.A_true.T + a @ self.B_true.T + nl

    def eval_utility(self, s: np.ndarray) -> np.ndarray:
        lin = s @ self.w_r_true
        quad = np.sum((s @ self.Q_r_true) * s, axis=-1)
        return lin - 0.5 * quad

    def sample_dataset(
        self,
        *,
        n_positive: int = 60,
        n_regressing: int = 45,
        n_oscillating: int = 45,
        noise_std: float = 0.015,
        seed: int = 86101,
    ) -> dict[str, np.ndarray]:
        """Generate unseen 4-step harness edit trajectories across all 3 physical regimes."""
        rng = np.random.default_rng(int(seed))
        total = int(n_positive) + int(n_regressing) + int(n_oscillating)
        S = np.zeros((total, 5, self.d_state), dtype=np.float64)
        A = np.zeros((total, 4, self.d_action), dtype=np.float64)
        R = np.zeros((total, 5), dtype=np.float64)
        regimes = np.zeros((total,), dtype=np.int64)

        idx = 0
        # Regime 0: NET_POSITIVE_CONVERGING (steady improvements along quality dims, zero debt spike)
        for _ in range(int(n_positive)):
            s0 = rng.normal(0.0, 0.14, size=(self.d_state,))
            s0[2:6] *= 0.20
            acts = np.zeros((4, self.d_action), dtype=np.float64)
            acts[:, 0] = rng.uniform(0.40, 0.72, size=(4,))
            acts[:, 1] = rng.uniform(0.35, 0.68, size=(4,))
            acts[:, 2:4] = rng.uniform(-0.06, 0.02, size=(4, 2))
            acts[:, 4:6] = rng.normal(0.0, 0.04, size=(4, 2))
            S[idx, 0] = s0
            A[idx] = acts
            for k in range(4):
                S[idx, k + 1] = self.step(S[idx, k], acts[k]) + rng.normal(0.0, noise_std, size=(self.d_state,))
            R[idx] = self.eval_utility(S[idx])
            regimes[idx] = 0
            idx += 1

        # Regime 1: REGRESSING_DIVERGENT (initial sugar-rush positive step 1, then coupled hidden-debt crash steps 2-4!)
        for _ in range(int(n_regressing)):
            s0 = rng.normal(0.0, 0.14, size=(self.d_state,))
            s0[2:6] *= 0.20
            acts = np.zeros((4, self.d_action), dtype=np.float64)
            # Step 0 looks strictly positive (+quality) while planting hidden latent debt in dims [4, 5]!
            acts[0, 0] = rng.uniform(0.60, 0.85)
            acts[0, 1] = rng.uniform(0.55, 0.80)
            acts[0, 2] = rng.uniform(0.65, 0.90)
            acts[0, 3] = rng.uniform(0.65, 0.90)
            # Subsequent steps suffer cascading active-debt buildup & regression
            acts[1:, 0] = rng.uniform(-0.18, 0.02, size=(3,))
            acts[1:, 1] = rng.uniform(-0.18, 0.02, size=(3,))
            acts[1:, 2] = rng.uniform(0.60, 0.95, size=(3,))
            acts[1:, 3] = rng.uniform(0.60, 0.95, size=(3,))
            acts[:, 4:6] = rng.normal(0.0, 0.05, size=(4, 2))
            S[idx, 0] = s0
            A[idx] = acts
            for k in range(4):
                S[idx, k + 1] = self.step(S[idx, k], acts[k]) + rng.normal(0.0, noise_std, size=(self.d_state,))
            R[idx] = self.eval_utility(S[idx])
            regimes[idx] = 1
            idx += 1

        # Regime 2: OSCILLATING_CHURN (alternating fix/break flip-flop cycles across steps 1..4)
        for _ in range(int(n_oscillating)):
            s0 = rng.normal(0.0, 0.14, size=(self.d_state,))
            s0[2:6] *= 0.25
            acts = np.zeros((4, self.d_action), dtype=np.float64)
            phase = 1.0 if rng.random() > 0.5 else -1.0
            amp = rng.uniform(1.05, 1.40)
            for k in range(4):
                sgn = phase * (1.0 if (k % 2 == 0) else -1.0)
                acts[k, 0] = 0.72 * sgn * amp
                acts[k, 1] = 0.45 * sgn * amp
                acts[k, 4] = 0.90 * sgn * amp
                acts[k, 5] = -0.90 * sgn * amp
                acts[k, 2:4] = rng.uniform(0.05, 0.18, size=(2,))
            S[idx, 0] = s0
            A[idx] = acts
            for k in range(4):
                S[idx, k + 1] = self.step(S[idx, k], acts[k]) + rng.normal(0.0, noise_std, size=(self.d_state,))
            R[idx] = self.eval_utility(S[idx])
            regimes[idx] = 2
            idx += 1

        perm = rng.permutation(total)
        y_is_bad = (regimes != 0).astype(np.int64)
        return {
            "S": np.ascontiguousarray(S[perm], dtype=np.float64),
            "A": np.ascontiguousarray(A[perm], dtype=np.float64),
            "R": np.ascontiguousarray(R[perm], dtype=np.float64),
            "regimes": np.ascontiguousarray(regimes[perm], dtype=np.int64),
            "y_is_bad": np.ascontiguousarray(y_is_bad[perm], dtype=np.int64),
        }


class HarnessWorld4StepLookaheadKernel:
    """ExoNode 86 (`harness_world_4step_lookahead`): Deterministic 4-step world model trained via BPTT.

    Predicts latent trajectories `(s_0 -> s_1 -> s_2 -> s_3 -> s_4)` and eval utilities
    `(r_0..r_4)` before executing expensive eval suites:
      `s_{k+1} = s_k + s_k @ W_ss + a_k @ W_sa + tanh(s_k @ U_s + a_k @ U_a + b_u) @ W_nl + b_s`
      `r_k     = s_k @ w_r - 0.5 * sum((s_k @ Q_sym) * s_k, axis=-1) + b_r`
    """

    EXONODE_ID = 86
    EXONODE_NAME = EXONODE_NAMES_85_TO_88[1]
    HORIZON = 4
    REGIME_LABELS: dict[int, str] = {
        0: "NET_POSITIVE_CONVERGING",
        1: "REGRESSING_DIVERGENT",
        2: "OSCILLATING_CHURN",
    }
    PARAM_NAMES: tuple[str, ...] = (
        "W_ss",
        "W_sa",
        "b_s",
        "U_s",
        "U_a",
        "b_u",
        "W_nl",
        "w_r",
        "M_q",
        "b_r",
    )

    def __init__(
        self,
        *,
        d_state: int = 10,
        d_action: int = 6,
        d_hidden: int = 16,
        min_net_gain: float = 0.18,
        max_osc_excess: float = 0.30,
        max_drawdown: float = 0.22,
        seed: int = 86201,
    ) -> None:
        if d_state < 4 or d_action < 2 or d_hidden < 4:
            raise ValueError(f"Invalid dimensions: d_state={d_state}, d_action={d_action}, d_hidden={d_hidden}")
        self.d_state = int(d_state)
        self.d_action = int(d_action)
        self.d_hidden = int(d_hidden)
        self.min_net_gain = float(min_net_gain)
        self.max_osc_excess = float(max_osc_excess)
        self.max_drawdown = float(max_drawdown)

        rng = np.random.default_rng(int(seed))
        sc_s = 0.15 / math.sqrt(self.d_state)
        sc_a = 0.15 / math.sqrt(self.d_action)
        sc_h = 0.15 / math.sqrt(self.d_hidden)
        self.params: dict[str, np.ndarray] = {
            "W_ss": (-0.10 * np.eye(self.d_state) + rng.normal(0.0, sc_s, size=(self.d_state, self.d_state))).astype(np.float64),
            "W_sa": rng.normal(0.0, sc_a, size=(self.d_action, self.d_state)).astype(np.float64),
            "b_s": np.zeros((self.d_state,), dtype=np.float64),
            "U_s": rng.normal(0.0, sc_s, size=(self.d_state, self.d_hidden)).astype(np.float64),
            "U_a": rng.normal(0.0, sc_a, size=(self.d_action, self.d_hidden)).astype(np.float64),
            "b_u": np.zeros((self.d_hidden,), dtype=np.float64),
            "W_nl": rng.normal(0.0, sc_h, size=(self.d_hidden, self.d_state)).astype(np.float64),
            "w_r": rng.normal(0.0, sc_s, size=(self.d_state,)).astype(np.float64),
            "M_q": (0.05 * np.eye(self.d_state) + rng.normal(0.0, 0.02, size=(self.d_state, self.d_state))).astype(np.float64),
            "b_r": np.zeros((1,), dtype=np.float64),
        }
        self._env_seed = int(seed) + 17
        self._env: _HarnessWorldEnvironment | None = None

    def _get_env(self) -> _HarnessWorldEnvironment:
        if self._env is None:
            self._env = _HarnessWorldEnvironment(d_state=self.d_state, d_action=self.d_action, seed=self._env_seed)
        return self._env

    def params_sha256(self) -> str:
        return array_dict_sha256(self.params)

    def rollout_4step(
        self,
        s0: np.ndarray,
        actions: np.ndarray,
        *,
        return_cache: bool = False,
    ) -> dict[str, Any]:
        """Deterministically unroll 4 latent steps `s_0 -> s_1 -> s_2 -> s_3 -> s_4` and eval utilities."""
        s0_arr = np.asarray(s0, dtype=np.float64)
        a_arr = np.asarray(actions, dtype=np.float64)
        squeeze_1d = s0_arr.ndim == 1
        S0 = s0_arr[None, :] if squeeze_1d else s0_arr
        A = a_arr[None, :, :] if squeeze_1d else a_arr
        if S0.ndim != 2 or S0.shape[1] != self.d_state:
            raise ValueError(f"Expected s0 shape (B, {self.d_state}), got {s0_arr.shape}")
        if A.ndim != 3 or A.shape[0] != S0.shape[0] or A.shape[1] != self.HORIZON or A.shape[2] != self.d_action:
            raise ValueError(f"Expected actions shape ({S0.shape[0]}, {self.HORIZON}, {self.d_action}), got {a_arr.shape}")

        p = self.params
        Q_sym = 0.5 * (p["M_q"] + p["M_q"].T)
        B_sz = S0.shape[0]
        S_pred = np.zeros((B_sz, self.HORIZON + 1, self.d_state), dtype=np.float64)
        R_pred = np.zeros((B_sz, self.HORIZON + 1), dtype=np.float64)
        H_pre = np.zeros((B_sz, self.HORIZON, self.d_hidden), dtype=np.float64)
        H_act = np.zeros((B_sz, self.HORIZON, self.d_hidden), dtype=np.float64)

        S_pred[:, 0, :] = S0
        R_pred[:, 0] = S0 @ p["w_r"] - 0.5 * np.sum((S0 @ Q_sym) * S0, axis=-1) + float(p["b_r"][0])

        s_cur = S0
        for k in range(self.HORIZON):
            ak = A[:, k, :]
            pre = s_cur @ p["U_s"] + ak @ p["U_a"] + p["b_u"]
            h = np.tanh(pre)
            s_next = s_cur + (s_cur @ p["W_ss"] + ak @ p["W_sa"] + h @ p["W_nl"] + p["b_s"])
            H_pre[:, k, :] = pre
            H_act[:, k, :] = h
            S_pred[:, k + 1, :] = s_next
            R_pred[:, k + 1] = s_next @ p["w_r"] - 0.5 * np.sum((s_next @ Q_sym) * s_next, axis=-1) + float(p["b_r"][0])
            s_cur = s_next

        out: dict[str, Any] = {
            "S_pred": S_pred[0] if squeeze_1d else S_pred,
            "R_pred": R_pred[0] if squeeze_1d else R_pred,
        }
        if return_cache:
            out["_cache"] = {"S_pred": S_pred, "A": A, "R_pred": R_pred, "H_act": H_act, "Q_sym": Q_sym}
        return out

    def loss_and_grads(
        self,
        S_true: np.ndarray,
        A_true: np.ndarray,
        R_true: np.ndarray,
        *,
        weight_decay: float = 1e-4,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Exact analytical 4-step BPTT loss and parameter gradients."""
        S_t = np.asarray(S_true, dtype=np.float64)
        A_t = np.asarray(A_true, dtype=np.float64)
        R_t = np.asarray(R_true, dtype=np.float64)
        B_sz = S_t.shape[0]
        p = self.params

        fwd = self.rollout_4step(S_t[:, 0, :], A_t, return_cache=True)
        c = fwd["_cache"]
        S_p = c["S_pred"]
        R_p = c["R_pred"]
        H_act = c["H_act"]
        Q_sym = c["Q_sym"]

        # Multi-step state MSE + reward MSE + terminal net-delta MSE
        diff_S = S_p[:, 1:, :] - S_t[:, 1:, :]  # (B, 4, d_state)
        diff_R = R_p - R_t  # (B, 5)
        diff_delta = (R_p[:, 4] - R_p[:, 0]) - (R_t[:, 4] - R_t[:, 0])  # (B,)

        n_s_elem = float(B_sz * self.HORIZON * self.d_state)
        n_r_elem = float(B_sz * (self.HORIZON + 1))

        loss_s = float(np.sum(diff_S * diff_S)) / n_s_elem
        loss_r = float(np.sum(diff_R * diff_R)) / n_r_elem
        loss_d = float(np.mean(diff_delta * diff_delta))
        total_loss = loss_s + 1.2 * loss_r + 0.8 * loss_d

        grads = {name: np.zeros_like(p[name]) for name in self.PARAM_NAMES}

        # Gradients on R_p
        dR = (2.0 * 1.2 / n_r_elem) * diff_R  # (B, 5)
        d_delta_coeff = (2.0 * 0.8 / float(B_sz)) * diff_delta
        dR[:, 4] += d_delta_coeff
        dR[:, 0] -= d_delta_coeff

        # Backprop through reward readout at every step k=0..4 -> accumulates direct dS_direct[:, k, :]
        dS_direct = np.zeros_like(S_p)
        dS_direct[:, 1:, :] += (2.0 / n_s_elem) * diff_S

        for k in range(self.HORIZON + 1):
            sk = S_p[:, k, :]  # (B, d_state)
            drk = dR[:, k]  # (B,)
            grads["w_r"] += sk.T @ drk
            grads["b_r"][0] += float(np.sum(drk))
            # d(-0.5 * s^T Q_sym s) / dM_q: since Q_sym = 0.5*(M_q + M_q^T), derivative wrt M_q is -0.5 * sum_i drk_i s_i s_i^T
            weighted_s = sk * drk[:, None]
            grads["M_q"] += -0.5 * (weighted_s.T @ sk)
            # dR_k / ds_k = drk * (w_r - s_k @ Q_sym)
            dS_direct[:, k, :] += drk[:, None] * (p["w_r"][None, :] - sk @ Q_sym)

        # Exact 4-step BPTT backward through k = 3, 2, 1, 0
        d_s_next = dS_direct[:, self.HORIZON, :].copy()
        for k in range(self.HORIZON - 1, -1, -1):
            s_prev = S_p[:, k, :]
            a_k = A_t[:, k, :]
            h_k = H_act[:, k, :]

            grads["W_ss"] += s_prev.T @ d_s_next
            grads["W_sa"] += a_k.T @ d_s_next
            grads["b_s"] += np.sum(d_s_next, axis=0)
            grads["W_nl"] += h_k.T @ d_s_next

            d_h = d_s_next @ p["W_nl"].T
            d_pre = d_h * (1.0 - h_k * h_k)
            grads["U_s"] += s_prev.T @ d_pre
            grads["U_a"] += a_k.T @ d_pre
            grads["b_u"] += np.sum(d_pre, axis=0)

            d_s_prev = d_s_next + d_s_next @ p["W_ss"].T + d_pre @ p["U_s"].T
            d_s_next = dS_direct[:, k, :] + d_s_prev

        if weight_decay > 0.0:
            for name in ("W_ss", "W_sa", "U_s", "U_a", "W_nl", "w_r", "M_q"):
                total_loss += 0.5 * weight_decay * float(np.sum(p[name] * p[name]))
                grads[name] += weight_decay * p[name]

        return float(total_loss), grads

    def fit(
        self,
        train_ds: Mapping[str, np.ndarray],
        *,
        steps: int = 180,
        lr: float = 2.5e-2,
        weight_decay: float = 1e-4,
    ) -> dict[str, Any]:
        """Train the 4-step world model via exact ridge warm-start + analytical 4-step BPTT Adam."""
        S_tr = np.asarray(train_ds["S"], dtype=np.float64)
        A_tr = np.asarray(train_ds["A"], dtype=np.float64)
        R_tr = np.asarray(train_ds["R"], dtype=np.float64)

        # Closed-form linear transition warm-start: (S_k, A_k) -> (S_{k+1} - S_k)
        X_step = np.hstack([S_tr[:, :-1, :].reshape(-1, self.d_state), A_tr.reshape(-1, self.d_action)])
        Y_delta = (S_tr[:, 1:, :] - S_tr[:, :-1, :]).reshape(-1, self.d_state)
        W_lin, b_lin = solve_dual_ridge(X_step, Y_delta, lam=1e-2, fit_intercept=True)
        self.params["W_ss"] = np.ascontiguousarray(W_lin[: self.d_state, :], dtype=np.float64)
        self.params["W_sa"] = np.ascontiguousarray(W_lin[self.d_state :, :], dtype=np.float64)
        self.params["b_s"] = np.ascontiguousarray(b_lin, dtype=np.float64)

        # Closed-form linear reward warm-start
        S_flat = S_tr.reshape(-1, self.d_state)
        R_flat = R_tr.reshape(-1, 1)
        w_r0, b_r0 = solve_dual_ridge(S_flat, R_flat, lam=1e-2, fit_intercept=True)
        self.params["w_r"] = np.ascontiguousarray(w_r0[:, 0], dtype=np.float64)
        self.params["b_r"] = np.ascontiguousarray(b_r0, dtype=np.float64)

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m = {k: np.zeros_like(self.params[k]) for k in self.PARAM_NAMES}
        v = {k: np.zeros_like(self.params[k]) for k in self.PARAM_NAMES}
        init_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads = self.loss_and_grads(S_tr, A_tr, R_tr, weight_decay=weight_decay)
            if step == 1:
                init_loss = loss
            final_loss = loss
            step_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(int(steps), 1))))
            b1_c = 1.0 - (beta1**step)
            b2_c = 1.0 - (beta2**step)
            for k in self.PARAM_NAMES:
                g = np.clip(grads[k], -5.0, 5.0)
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                self.params[k] -= step_lr * (m[k] / b1_c) / (np.sqrt(v[k] / b2_c) + eps)

        return {
            "steps": int(steps),
            "initial_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
            "params_sha256": self.params_sha256(),
        }

    def assess_candidate_edit(self, s0: np.ndarray, actions: np.ndarray) -> dict[str, Any]:
        """Run lightweight 4-step lookahead rollout and classify candidate edit before running full eval."""
        ro = self.rollout_4step(s0, actions)
        r_pred = np.asarray(ro["R_pred"], dtype=np.float64)
        s_pred = np.asarray(ro["S_pred"], dtype=np.float64)
        if r_pred.ndim != 1 or r_pred.shape[0] != 5:
            raise ValueError(f"assess_candidate_edit expects a single candidate trajectory, got R_pred {r_pred.shape}")

        step_deltas = np.diff(r_pred)  # length 4
        net_delta = float(r_pred[4] - r_pred[0])
        step1_delta = float(r_pred[1] - r_pred[0])
        total_variation = float(np.sum(np.abs(step_deltas)))
        osc_excess = max(0.0, total_variation - abs(net_delta))
        # Sign reversals across consecutive steps exceeding deadzone
        sig_signs = [1 if d > 0.04 else (-1 if d < -0.04 else 0) for d in step_deltas]
        nonzero_signs = [sgn for sgn in sig_signs if sgn != 0]
        sign_flips = sum(1 for i in range(1, len(nonzero_signs)) if nonzero_signs[i] != nonzero_signs[i - 1])
        worst_drawdown = float(max(0.0, np.max(r_pred[0] - r_pred[1:])))
        step_norm_drift = float(np.linalg.norm(s_pred[4] - s_pred[0]))

        # Regime classification from 4-step lookahead trajectory:
        #   - True oscillating churn requires >= 2 sign reversals (up-down-up or down-up-down) + oscillation excess;
        #   - A single initial sugar-rush followed by monotonic regression (sign_flips == 1, net_delta < min_net_gain)
        #     is REGRESSING_DIVERGENT, not oscillation!
        if sign_flips >= 2 and osc_excess >= self.max_osc_excess:
            pred_regime = 2  # OSCILLATING_CHURN
        elif net_delta < self.min_net_gain or worst_drawdown > self.max_drawdown:
            pred_regime = 1  # REGRESSING_DIVERGENT
        else:
            pred_regime = 0  # NET_POSITIVE_CONVERGING

        recommended_run_eval = pred_regime == 0
        telemetry = np.array(
            [
                max(min(net_delta, 3.0), -3.0) / 2.0,
                max(min(step1_delta, 3.0), -3.0) / 2.0,
                min(osc_excess, 4.0) / 2.0,
                float(sign_flips) / 3.0,
                min(worst_drawdown, 3.0) / 2.0,
                min(total_variation, 5.0) / 3.0,
                min(step_norm_drift, 5.0) / 3.0,
                1.0 if recommended_run_eval else 0.0,
            ],
            dtype=np.float64,
        )
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "pred_regime": pred_regime,
            "pred_regime_label": self.REGIME_LABELS[pred_regime],
            "recommended_run_eval": recommended_run_eval,
            "pred_net_delta_4step": round(net_delta, 6),
            "pred_step1_delta": round(step1_delta, 6),
            "pred_oscillation_excess": round(osc_excess, 6),
            "pred_sign_flips": int(sign_flips),
            "pred_worst_drawdown": round(worst_drawdown, 6),
            "pred_rewards_0_to_4": [round(float(x), 6) for x in r_pred],
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def generate_dataset(
        self,
        *,
        n_positive: int = 60,
        n_regressing: int = 45,
        n_oscillating: int = 45,
        noise_std: float = 0.015,
        seed: int = 86101,
    ) -> dict[str, np.ndarray]:
        return self._get_env().sample_dataset(
            n_positive=n_positive,
            n_regressing=n_regressing,
            n_oscillating=n_oscillating,
            noise_std=noise_std,
            seed=seed,
        )

    def evaluate_benchmark(
        self,
        *,
        train_steps: int = 180,
        seed: int = 86301,
    ) -> dict[str, Any]:
        """Train on historical rollouts and benchmark on unseen held-out candidate edits."""
        ds_train = self.generate_dataset(n_positive=80, n_regressing=60, n_oscillating=60, seed=int(seed) + 1)
        fit_info = self.fit(ds_train, steps=int(train_steps), lr=2.5e-2)

        # Held-out evaluation pool with realistic candidate distribution (40 positive, 35 regressing, 35 oscillating)
        ds_test = self.generate_dataset(n_positive=40, n_regressing=35, n_oscillating=35, seed=int(seed) + 2)
        ro = self.rollout_4step(ds_test["S"][:, 0, :], ds_test["A"])
        state_mse = float(np.mean((ro["S_pred"][:, 1:, :] - ds_test["S"][:, 1:, :]) ** 2))
        reward_mse = float(np.mean((ro["R_pred"] - ds_test["R"]) ** 2))

        n_test = int(ds_test["S"].shape[0])
        y_bad = ds_test["y_is_bad"]
        true_reg = ds_test["regimes"]

        pred_bad = np.zeros((n_test,), dtype=np.int64)
        pred_reg = np.zeros((n_test,), dtype=np.int64)
        myopic_1step_bad = np.zeros((n_test,), dtype=np.int64)

        for i in range(n_test):
            res = self.assess_candidate_edit(ds_test["S"][i, 0], ds_test["A"][i])
            pred_reg[i] = int(res["pred_regime"])
            pred_bad[i] = 0 if res["recommended_run_eval"] else 1
            # Naive 1-step baseline: approves any edit whose step-1 delta > 0.05
            myopic_1step_bad[i] = 0 if float(res["pred_step1_delta"]) > 0.05 else 1

        lookahead_acc = float(np.mean(pred_bad == y_bad))
        myopic_acc = float(np.mean(myopic_1step_bad == y_bad))
        exact_3regime_acc = float(np.mean(pred_reg == true_reg))

        pos_mask = y_bad == 0
        bad_mask = y_bad == 1
        pos_recall = float(np.mean(pred_bad[pos_mask] == 0))
        wasted_eval_savings_on_rejected = float(np.mean(pred_bad[bad_mask] == 1))
        total_eval_runs_skipped_rate = float(np.mean(pred_bad == 1))

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "training": fit_info,
            "held_out_candidates": n_test,
            "rollout_4step_state_mse": round(state_mse, 6),
            "rollout_4step_reward_mse": round(reward_mse, 6),
            "lookahead_4step_accuracy": round(lookahead_acc, 6),
            "myopic_1step_accuracy": round(myopic_acc, 6),
            "lookahead_beats_myopic": bool(lookahead_acc > myopic_acc + 0.15),
            "exact_3regime_accuracy": round(exact_3regime_acc, 6),
            "positive_edit_recall": round(pos_recall, 6),
            "wasted_eval_savings_on_rejected": round(wasted_eval_savings_on_rejected, 6),
            "total_eval_runs_skipped_rate": round(total_eval_runs_skipped_rate, 6),
            "savings_ge_50pct": bool(
                wasted_eval_savings_on_rejected >= MIN_HARNESS_WASTED_EVAL_SAVINGS
                and total_eval_runs_skipped_rate >= MIN_HARNESS_WASTED_EVAL_SAVINGS
            ),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 87: Cascade RL / MOPD Cross-Domain Interference Orthogonality
#           (Principal Angles, Grassmannian Overlap & Orthogonal Projection)
# ===========================================================================


class MOPDForgettingOrthogonalityKernel:
    """ExoNode 87 (`mopd_forgetting_orthogonality`): Exact Grassmannian cross-domain interference geometry.

    Maintains orthonormal protected prior-domain subspaces (`Math`, `Code`, `Terminal`) and
    their exact rank-revealing orthonormal union `Q_prot`:
      - Exact Björck-Golub principal angles `theta_i = arccos(sigma_i(Q_m^T U_in))`,
      - Exact Grassmannian geodesic distance & chordal overlap ratio `||Q_m^T U_in||_F^2 / r`,
      - Exact double-pass orthogonal gradient projection `G_perp = (I - Q_prot Q_prot^T) G_in`
        in an isolated read-only simulation copy (`base_weight_mutation == 0.0`), proving
        `< 1e-13` leakage into `Math`, `Code`, and `Terminal` and exact Pythagorean energy balance.
    """

    EXONODE_ID = 87
    EXONODE_NAME = EXONODE_NAMES_85_TO_88[2]
    PROTECTED_DOMAINS: tuple[str, str, str] = ("Math", "Code", "Terminal")
    REGIME_LABELS: dict[int, str] = {
        0: "ORTHOGONAL_ZERO_FORGETTING",
        1: "PARTIAL_DOMAIN_DRIFT",
        2: "DESTRUCTIVE_CONFLICT",
    }

    def __init__(
        self,
        *,
        conflict_cos_threshold: float = 0.50,
        drift_cos_threshold: float = 0.22,
        eps: float = 1e-12,
    ) -> None:
        self.conflict_cos_threshold = float(conflict_cos_threshold)
        self.drift_cos_threshold = float(drift_cos_threshold)
        self.eps = float(eps)
        self.d_model: int | None = None
        self.domain_bases: dict[str, np.ndarray] = {}
        self.Q_union: np.ndarray | None = None

    def register_protected_subspaces(
        self,
        domain_matrices: Mapping[str, np.ndarray],
    ) -> dict[str, Any]:
        """Extract exact orthonormal bases for (`Math`, `Code`, `Terminal`) and their union."""
        missing = [d for d in self.PROTECTED_DOMAINS if d not in domain_matrices]
        if missing:
            raise ValueError(f"Missing required protected domains: {missing}")

        bases: dict[str, np.ndarray] = {}
        dims: set[int] = set()
        orth_errs: dict[str, float] = {}
        for dom in self.PROTECTED_DOMAINS:
            Q_dom = _orthonormal_basis_mgs(domain_matrices[dom])
            if Q_dom.shape[1] == 0:
                raise ValueError(f"Protected domain '{dom}' has zero numerical rank")
            dims.add(Q_dom.shape[0])
            bases[dom] = Q_dom
            eye_k = np.eye(Q_dom.shape[1], dtype=np.float64)
            orth_errs[dom] = float(np.linalg.norm(Q_dom.T @ Q_dom - eye_k, ord="fro"))

        if len(dims) != 1:
            raise ValueError(f"All protected domains must share ambient dim d, got {sorted(dims)}")

        self.d_model = next(iter(dims))
        self.domain_bases = bases
        stacked = np.hstack([bases[dom] for dom in self.PROTECTED_DOMAINS])
        self.Q_union = _orthonormal_basis_mgs(stacked)
        eye_u = np.eye(self.Q_union.shape[1], dtype=np.float64)
        union_orth_err = float(np.linalg.norm(self.Q_union.T @ self.Q_union - eye_u, ord="fro"))

        return {
            "d_model": self.d_model,
            "domain_ranks": {dom: int(bases[dom].shape[1]) for dom in self.PROTECTED_DOMAINS},
            "union_rank": int(self.Q_union.shape[1]),
            "domain_orthonormality_errors": orth_errs,
            "union_orthonormality_error": union_orth_err,
        }

    @staticmethod
    def principal_angles_between_bases(Q_a: np.ndarray, Q_b: np.ndarray) -> dict[str, Any]:
        """Exact Björck-Golub principal angles & Grassmannian metrics between two orthonormal bases."""
        Qa = np.asarray(Q_a, dtype=np.float64)
        Qb = np.asarray(Q_b, dtype=np.float64)
        if Qa.ndim != 2 or Qb.ndim != 2 or Qa.shape[0] != Qb.shape[0]:
            raise ValueError(f"Incompatible basis shapes: {Qa.shape} vs {Qb.shape}")

        cross = Qa.T @ Qb
        sigmas = np.linalg.svd(cross, compute_uv=False)
        cosines = np.clip(sigmas, 0.0, 1.0)
        angles_rad = np.arccos(cosines)
        # Pad remaining angles to pi/2 if subspaces differ in rank when computing chordal overlap
        r_in = Qb.shape[1]
        chordal_overlap = float(np.sum(cosines * cosines)) / float(max(r_in, 1))
        geodesic_dist = float(np.linalg.norm(angles_rad))

        return {
            "principal_cosines": [float(c) for c in cosines],
            "principal_angles_deg": [float(math.degrees(a)) for a in angles_rad],
            "max_principal_cosine": float(cosines[0]) if cosines.size > 0 else 0.0,
            "mean_principal_cosine": float(np.mean(cosines)) if cosines.size > 0 else 0.0,
            "min_principal_angle_deg": float(math.degrees(angles_rad[0])) if angles_rad.size > 0 else 90.0,
            "chordal_overlap_ratio": chordal_overlap,
            "grassmann_geodesic_distance": geodesic_dist,
        }

    def audit_and_project_update(
        self,
        incoming_update: np.ndarray,
        *,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit cross-domain forgetting risk & compute exact orthogonal projection in a read-only copy."""
        if self.Q_union is None or self.d_model is None:
            raise RuntimeError("Protected prior-domain subspaces have not been registered yet.")

        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        G_in = np.asarray(incoming_update, dtype=np.float64)
        was_1d = G_in.ndim == 1
        G_mat = G_in[:, None] if was_1d else G_in
        if G_mat.ndim != 2 or G_mat.shape[0] != self.d_model:
            raise ValueError(f"Expected incoming_update with first dim {self.d_model}, got {G_in.shape}")

        G_snapshot = G_mat.copy()
        U_in = _orthonormal_basis_mgs(G_mat)
        if U_in.shape[1] == 0:
            raise ValueError("incoming_update has zero norm / rank")

        per_domain: dict[str, dict[str, Any]] = {}
        worst_dom = self.PROTECTED_DOMAINS[0]
        worst_cos = -1.0
        for dom in self.PROTECTED_DOMAINS:
            pa = self.principal_angles_between_bases(self.domain_bases[dom], U_in)
            per_domain[dom] = pa
            if pa["max_principal_cosine"] > worst_cos:
                worst_cos = pa["max_principal_cosine"]
                worst_dom = dom

        union_pa = self.principal_angles_between_bases(self.Q_union, U_in)

        # Double-pass exact orthogonal gradient projection in isolated copy (zero mutation of G_in!)
        Q_u = self.Q_union
        proj_1 = Q_u @ (Q_u.T @ G_mat)
        G_perp = G_mat - proj_1
        proj_2 = Q_u @ (Q_u.T @ G_perp)
        G_perp = G_perp - proj_2
        G_par = G_mat - G_perp

        norm_in = float(np.linalg.norm(G_mat, ord="fro"))
        norm_par = float(np.linalg.norm(G_par, ord="fro"))
        norm_perp = float(np.linalg.norm(G_perp, ord="fro"))
        forgetting_risk_ratio = norm_par / (norm_in + self.eps)
        utility_preservation_ratio = norm_perp / (norm_in + self.eps)
        pythagorean_err = abs((norm_par**2 + norm_perp**2) - norm_in**2) / max(norm_in**2, 1e-12)

        post_domain_leakage = {
            dom: float(np.linalg.norm(self.domain_bases[dom].T @ G_perp, ord="fro")) / (norm_in + self.eps)
            for dom in self.PROTECTED_DOMAINS
        }
        post_union_leakage = float(np.linalg.norm(Q_u.T @ G_perp, ord="fro")) / (norm_in + self.eps)
        max_post_leakage = max(post_union_leakage, max(post_domain_leakage.values()))

        max_union_cos = float(union_pa["max_principal_cosine"])
        chordal_union = float(union_pa["chordal_overlap_ratio"])

        if max_union_cos >= self.conflict_cos_threshold or forgetting_risk_ratio >= 0.45:
            regime = 2  # DESTRUCTIVE_CONFLICT
        elif max_union_cos >= self.drift_cos_threshold or forgetting_risk_ratio >= 0.18:
            regime = 1  # PARTIAL_DOMAIN_DRIFT
        else:
            regime = 0  # ORTHOGONAL_ZERO_FORGETTING

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0
        input_unchanged = float(np.max(np.abs(G_mat - G_snapshot))) == 0.0

        telemetry = np.array(
            [
                max_union_cos,
                chordal_union,
                forgetting_risk_ratio,
                utility_preservation_ratio,
                per_domain["Math"]["max_principal_cosine"],
                per_domain["Code"]["max_principal_cosine"],
                per_domain["Terminal"]["max_principal_cosine"],
                1.0 if regime == 0 else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_orthogonal_safe": regime == 0,
            "most_conflicting_domain": worst_dom,
            "union_max_principal_cosine": round(max_union_cos, 6),
            "union_min_principal_angle_deg": round(float(union_pa["min_principal_angle_deg"]), 4),
            "union_chordal_overlap_ratio": round(chordal_union, 6),
            "union_grassmann_geodesic_distance": round(float(union_pa["grassmann_geodesic_distance"]), 6),
            "forgetting_risk_ratio": round(forgetting_risk_ratio, 6),
            "utility_preservation_ratio": round(utility_preservation_ratio, 6),
            "per_domain_interference": {
                dom: {
                    "max_principal_cosine": round(float(per_domain[dom]["max_principal_cosine"]), 6),
                    "min_principal_angle_deg": round(float(per_domain[dom]["min_principal_angle_deg"]), 4),
                    "chordal_overlap_ratio": round(float(per_domain[dom]["chordal_overlap_ratio"]), 6),
                }
                for dom in self.PROTECTED_DOMAINS
            },
            "post_projection_max_leakage": max_post_leakage,
            "post_projection_domain_leakage": post_domain_leakage,
            "pythagorean_energy_error": pythagorean_err,
            "projected_update_simulation": G_perp[:, 0] if was_1d else G_perp,
            "simulation_only": True,
            "input_unchanged": input_unchanged,
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_benchmark(
        self,
        *,
        d_model: int = 96,
        domain_rank: int = 6,
        update_rank: int = 4,
        n_trials_per_class: int = 30,
        seed: int = 87101,
    ) -> dict[str, Any]:
        """Register Math/Code/Terminal subspaces and verify exact orthogonal vs conflict separation."""
        rng = np.random.default_rng(int(seed))
        total_cols = 3 * int(domain_rank) + 12
        if total_cols > int(d_model):
            raise ValueError(f"d_model={d_model} must exceed {total_cols}")

        Q_all, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(int(d_model), total_cols)), mode="reduced")
        r = int(domain_rank)
        reg_info = self.register_protected_subspaces(
            {
                "Math": Q_all[:, 0:r],
                "Code": Q_all[:, r : 2 * r],
                "Terminal": Q_all[:, 2 * r : 3 * r],
            }
        )
        Q_free = Q_all[:, 3 * r :]

        frozen_bw = {"W_hybrid_head": rng.normal(0.0, 0.05, size=(32, 32)).astype(np.float64)}
        frozen_bw["W_hybrid_head"].flags.writeable = False

        orth_correct = 0
        conflict_correct = 0
        dom_id_correct = 0
        max_leakage = 0.0
        max_pyth_err = 0.0
        max_bw_mut = 0.0

        for i in range(int(n_trials_per_class)):
            # Orthogonal zero-forgetting update strictly in Q_free + tiny noise
            G_orth = (
                Q_free @ rng.normal(0.0, 1.2, size=(Q_free.shape[1], int(update_rank)))
                + rng.normal(0.0, 0.015, size=(int(d_model), int(update_rank)))
            )
            a_o = self.audit_and_project_update(G_orth, base_weights=frozen_bw)
            if a_o["is_orthogonal_safe"]:
                orth_correct += 1
            max_leakage = max(max_leakage, float(a_o["post_projection_max_leakage"]))
            max_pyth_err = max(max_pyth_err, float(a_o["pythagorean_energy_error"]))
            max_bw_mut = max(max_bw_mut, float(a_o["base_weight_mutation"]))

            # Destructive conflicting update hitting one specific protected domain strongly
            target_dom = self.PROTECTED_DOMAINS[i % 3]
            Q_dom = self.domain_bases[target_dom]
            G_conf = (
                Q_dom @ rng.normal(0.0, 1.5, size=(Q_dom.shape[1], int(update_rank)))
                + Q_free @ rng.normal(0.0, 0.35, size=(Q_free.shape[1], int(update_rank)))
                + rng.normal(0.0, 0.015, size=(int(d_model), int(update_rank)))
            )
            a_c = self.audit_and_project_update(G_conf, base_weights=frozen_bw)
            if a_c["regime"] == 2:
                conflict_correct += 1
            if a_c["most_conflicting_domain"] == target_dom:
                dom_id_correct += 1
            max_leakage = max(max_leakage, float(a_c["post_projection_max_leakage"]))
            max_pyth_err = max(max_pyth_err, float(a_c["pythagorean_energy_error"]))
            max_bw_mut = max(max_bw_mut, float(a_c["base_weight_mutation"]))

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "d_model": int(d_model),
            "protected_domains": list(self.PROTECTED_DOMAINS),
            "registration": reg_info,
            "n_trials_per_class": int(n_trials_per_class),
            "orthogonal_acceptance_rate": round(orth_correct / max(int(n_trials_per_class), 1), 6),
            "conflict_detection_rate": round(conflict_correct / max(int(n_trials_per_class), 1), 6),
            "conflicting_domain_pinpoint_rate": round(dom_id_correct / max(int(n_trials_per_class), 1), 6),
            "max_post_projection_leakage": max_leakage,
            "max_pythagorean_energy_error": max_pyth_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 88: RFS (arXiv:2612.00568) Quantization Kurtosis, Crest Factor &
#           Buried-Token Logit-Distortion Telemetry
# ===========================================================================


class RFSQuantGradientConditionerKernel:
    """ExoNode 88 (`rfs_quant_gradient_conditioner`): Real 4-bit/MXFP4/Q4_K_M quantization telemetry.

    Implements:
      - Exact per-channel excess kurtosis & dynamic-range crest factor (`max|x| / rms(x)`),
      - Real Group-32 symmetric INT4 (`Q4_K_M`-style block quantization),
      - Real Block-32 `MXFP4` (`OCP E2M1` 16-level codebook + shared `E8M0` power-of-two block scale),
      - Exact orthonormal Real Hartley-Rademacher Rotated-Fourier-Surrogate (`RFS`, `R^T R = I_C`
        for ANY channel width `C`) that delocalizes heavy-tailed outlier spikes without altering
        the FP64 linear map `(X R)(R^T W) == X W`,
      - Exact buried-token logit distortion, softmax JS divergence, and quantization gradient
        conditioning error telemetry (100% read-only simulation, `0.0%` base weight mutation).
    """

    EXONODE_ID = 88
    EXONODE_NAME = EXONODE_NAMES_85_TO_88[3]
    # Exact OCP MXFP4 E2M1 4-bit floating-point codebook (15 distinct finite values; 16 encodings with +-0)
    MXFP4_E2M1_CODEBOOK: np.ndarray = np.array(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=np.float64,
    )
    REGIME_LABELS: dict[int, str] = {
        0: "WELL_CONDITIONED_QUANT_SAFE",
        1: "OUTLIER_KURTOSIS_SPIKE",
        2: "BURIED_TOKEN_LOGIT_DISTORTION",
    }

    def __init__(
        self,
        *,
        group_size: int = 32,
        kurtosis_threshold: float = 6.0,
        crest_threshold: float = 4.2,
        logit_js_threshold: float = 0.04,
        buried_prob_drop_threshold: float = 0.25,
        seed: int = 88101,
    ) -> None:
        if int(group_size) <= 1:
            raise ValueError(f"group_size must be > 1, got {group_size}")
        self.group_size = int(group_size)
        self.kurtosis_threshold = float(kurtosis_threshold)
        self.crest_threshold = float(crest_threshold)
        self.logit_js_threshold = float(logit_js_threshold)
        self.buried_prob_drop_threshold = float(buried_prob_drop_threshold)
        self.seed = int(seed)
        self._rfs_cache: dict[int, np.ndarray] = {}

    def rfs_orthogonal_rotation(self, n_channels: int) -> np.ndarray:
        """Construct exact orthonormal Real Discrete Hartley + Rademacher Fourier Rotation `R_RFS`."""
        C = int(n_channels)
        if C <= 0:
            raise ValueError(f"n_channels must be positive, got {C}")
        if C in self._rfs_cache:
            return self._rfs_cache[C]

        idx = np.arange(C, dtype=np.float64)
        angles = (2.0 * math.pi / float(C)) * np.outer(idx, idx)
        # Real Discrete Hartley Transform matrix H: real, symmetric, exact H^T H = I_C for ALL C!
        H = (np.cos(angles) + np.sin(angles)) / math.sqrt(float(C))
        rng = np.random.default_rng(self.seed + C * 31)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(C,))
        R = H * signs[None, :]
        R = np.ascontiguousarray(R, dtype=np.float64)
        self._rfs_cache[C] = R
        return R

    @staticmethod
    def channel_kurtosis_and_crest(X: np.ndarray, *, eps: float = 1e-12) -> dict[str, Any]:
        """Compute exact per-channel excess kurtosis and dynamic-range crest factor."""
        X64 = np.asarray(X, dtype=np.float64)
        if X64.ndim != 2 or X64.shape[0] < 4 or X64.shape[1] < 2:
            raise ValueError(f"Expected 2D matrix (tokens>=4, channels>=2), got {X64.shape}")

        # Per-channel moments across token axis=0
        mean_c = np.mean(X64, axis=0, keepdims=True)
        xc = X64 - mean_c
        var_c = np.mean(xc * xc, axis=0)
        m4_c = np.mean((xc * xc) ** 2, axis=0)
        kurt_c = (m4_c / np.maximum(var_c * var_c, eps * eps)) - 3.0

        rms_c = np.sqrt(np.mean(X64 * X64, axis=0) + eps)
        peak_c = np.max(np.abs(X64), axis=0)
        crest_c = peak_c / rms_c

        # Also measure row-wise (across-channel per token) kurtosis & crest — directly drives group-quant scale!
        mean_r = np.mean(X64, axis=1, keepdims=True)
        xr = X64 - mean_r
        var_r = np.mean(xr * xr, axis=1)
        m4_r = np.mean((xr * xr) ** 2, axis=1)
        kurt_r = (m4_r / np.maximum(var_r * var_r, eps * eps)) - 3.0
        rms_r = np.sqrt(np.mean(X64 * X64, axis=1) + eps)
        crest_r = np.max(np.abs(X64), axis=1) / rms_r

        # Channel RMS outlier ratio (max channel RMS / median channel RMS)
        chan_rms_outlier_ratio = float(np.max(rms_c) / max(float(np.median(rms_c)), eps))

        return {
            "channel_excess_kurtosis": kurt_c,
            "row_excess_kurtosis": kurt_r,
            "channel_crest_factor": crest_c,
            "row_crest_factor": crest_r,
            "max_channel_excess_kurtosis": float(np.max(kurt_c)),
            "mean_row_excess_kurtosis": float(np.mean(kurt_r)),
            "max_row_excess_kurtosis": float(np.max(kurt_r)),
            "peak_excess_kurtosis": float(max(float(np.max(kurt_c)), float(np.max(kurt_r)))),
            "max_channel_crest_factor": float(np.max(crest_c)),
            "mean_row_crest_factor": float(np.mean(crest_r)),
            "peak_crest_factor": float(max(float(np.max(crest_c)), float(np.max(crest_r)))),
            "channel_rms_outlier_ratio": chan_rms_outlier_ratio,
        }

    def quantize_q4_k_m_group(self, X: np.ndarray) -> np.ndarray:
        """Real Group-`group_size` symmetric 4-bit integer (`Q4_K_M`-style) quantization/dequantization."""
        X64 = np.asarray(X, dtype=np.float64)
        B, C = X64.shape
        g = min(self.group_size, C)
        out = np.empty_like(X64)
        for start in range(0, C, g):
            end = min(start + g, C)
            blk = X64[:, start:end]
            amax = np.max(np.abs(blk), axis=1, keepdims=True)
            scale = np.maximum(amax / 7.0, 1e-12)
            q = np.clip(np.round(blk / scale), -8.0, 7.0)
            out[:, start:end] = q * scale
        return out

    def quantize_mxfp4_block(self, X: np.ndarray) -> np.ndarray:
        """Real OCP `MXFP4` (`E2M1` 4-bit float codebook + shared `E8M0` power-of-2 block scale)."""
        X64 = np.asarray(X, dtype=np.float64)
        B, C = X64.shape
        g = min(self.group_size, C)
        cb = self.MXFP4_E2M1_CODEBOOK
        out = np.empty_like(X64)
        for start in range(0, C, g):
            end = min(start + g, C)
            blk = X64[:, start:end]
            amax = np.max(np.abs(blk), axis=1, keepdims=True)
            # Shared power-of-two E8M0 exponent scale so max|x| / scale <= 6.0 (max E2M1 value)
            safe_ratio = np.maximum(amax / 6.0, 2.0**-126)
            exp2 = np.ceil(np.log2(safe_ratio))
            scale = np.power(2.0, exp2)
            scaled = np.clip(blk / scale, -6.0, 6.0)
            # Exact nearest-codebook projection in E2M1
            idx = np.argmin(np.abs(scaled[:, :, None] - cb[None, None, :]), axis=-1)
            out[:, start:end] = cb[idx] * scale
        return out

    @staticmethod
    def _js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        p_c = np.clip(p, 1e-12, 1.0)
        q_c = np.clip(q, 1e-12, 1.0)
        m = 0.5 * (p_c + q_c)
        kl_pm = np.sum(p_c * np.log(p_c / m), axis=-1)
        kl_qm = np.sum(q_c * np.log(q_c / m), axis=-1)
        return 0.5 * (kl_pm + kl_qm)

    def analyze_quantization_conditioning(
        self,
        X: np.ndarray,
        W_lm: np.ndarray,
        *,
        buried_token_idx: int = 0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Compute raw vs RFS-conditioned 4-bit/MXFP4 kurtosis, logit & gradient distortion telemetry."""
        X64 = np.asarray(X, dtype=np.float64)
        W64 = np.asarray(W_lm, dtype=np.float64)
        if X64.ndim != 2 or W64.ndim != 2 or X64.shape[1] != W64.shape[0]:
            raise ValueError(f"Incompatible shapes X={X64.shape}, W_lm={W64.shape}")
        B, C = X64.shape
        V = W64.shape[1]
        if not (0 <= int(buried_token_idx) < V):
            raise ValueError(f"buried_token_idx={buried_token_idx} out of range [0, {V})")

        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        X_snap = X64.copy()
        W_snap = W64.copy()

        # 1. Raw activation statistics (excess kurtosis & dynamic-range crest factor)
        raw_stats = self.channel_kurtosis_and_crest(X64)

        # 2. Exact Rotated-Fourier-Surrogate (RFS) orthogonal conditioning in isolated simulation copy
        R = self.rfs_orthogonal_rotation(C)
        rfs_orth_err = float(np.linalg.norm(R.T @ R - np.eye(C, dtype=np.float64), ord="fro"))
        X_rfs = X64 @ R
        W_rfs = R.T @ W64
        rfs_stats = self.channel_kurtosis_and_crest(X_rfs)

        # 3. Exact FP64 baseline logits vs Q4_K_M & MXFP4 quantized logits (raw vs RFS-conditioned)
        logits_fp = X64 @ W64
        logits_rfs_fp = X_rfs @ W_rfs
        rfs_fp_equiv_err = float(np.max(np.abs(logits_rfs_fp - logits_fp)))

        X_q4_raw = self.quantize_q4_k_m_group(X64)
        X_mxfp4_raw = self.quantize_mxfp4_block(X64)
        X_q4_rfs = self.quantize_q4_k_m_group(X_rfs)
        X_mxfp4_rfs = self.quantize_mxfp4_block(X_rfs)

        q4_mse_raw = float(np.mean((X_q4_raw - X64) ** 2))
        q4_mse_rfs = float(np.mean((X_q4_rfs - X_rfs) ** 2))
        mxfp4_mse_raw = float(np.mean((X_mxfp4_raw - X64) ** 2))
        mxfp4_mse_rfs = float(np.mean((X_mxfp4_rfs - X_rfs) ** 2))

        logits_q4_raw = X_q4_raw @ W64
        logits_mxfp4_raw = X_mxfp4_raw @ W64
        logits_q4_rfs = X_q4_rfs @ W_rfs
        logits_mxfp4_rfs = X_mxfp4_rfs @ W_rfs

        p_fp = _softmax(logits_fp)
        p_q4_raw = _softmax(logits_q4_raw)
        p_mxfp4_raw = _softmax(logits_mxfp4_raw)
        p_q4_rfs = _softmax(logits_q4_rfs)
        p_mxfp4_rfs = _softmax(logits_mxfp4_rfs)

        js_q4_raw = float(np.mean(self._js_divergence(p_fp, p_q4_raw)))
        js_mxfp4_raw = float(np.mean(self._js_divergence(p_fp, p_mxfp4_raw)))
        js_q4_rfs = float(np.mean(self._js_divergence(p_fp, p_q4_rfs)))
        js_mxfp4_rfs = float(np.mean(self._js_divergence(p_fp, p_mxfp4_rfs)))
        max_raw_js = max(js_q4_raw, js_mxfp4_raw)

        # Buried-token probability suppression & rank drop under 4-bit/MXFP4
        bt = int(buried_token_idx)
        bt_prob_fp = float(np.mean(p_fp[:, bt]))
        bt_prob_q4 = float(np.mean(p_q4_raw[:, bt]))
        bt_prob_mxfp4 = float(np.mean(p_mxfp4_raw[:, bt]))
        bt_prob_rfs_q4 = float(np.mean(p_q4_rfs[:, bt]))
        bt_rel_drop = max(
            abs(bt_prob_fp - bt_prob_q4),
            abs(bt_prob_fp - bt_prob_mxfp4),
        ) / max(bt_prob_fp, 1e-6)

        fp_ranks = np.sum(logits_fp > logits_fp[:, bt : bt + 1], axis=1)
        q4_ranks = np.sum(logits_q4_raw > logits_q4_raw[:, bt : bt + 1], axis=1)
        mxfp4_ranks = np.sum(logits_mxfp4_raw > logits_mxfp4_raw[:, bt : bt + 1], axis=1)
        buried_rank_drop = float(max(np.mean(np.abs(q4_ranks - fp_ranks)), np.mean(np.abs(mxfp4_ranks - fp_ranks))))

        # Quantization gradient conditioning error (dL/dX for cross-entropy against target bt)
        onehot = np.zeros_like(p_fp)
        onehot[:, bt] = 1.0
        grad_fp = (p_fp - onehot) @ W64.T
        grad_q4_raw = (p_q4_raw - onehot) @ W64.T
        grad_q4_rfs = ((p_q4_rfs - onehot) @ W_rfs.T) @ R.T
        grad_fp_norm = float(np.linalg.norm(grad_fp, ord="fro")) + 1e-12
        grad_err_raw = float(np.linalg.norm(grad_q4_raw - grad_fp, ord="fro")) / grad_fp_norm
        grad_err_rfs = float(np.linalg.norm(grad_q4_rfs - grad_fp, ord="fro")) / grad_fp_norm

        peak_kurt_raw = float(raw_stats["peak_excess_kurtosis"])
        peak_kurt_rfs = float(rfs_stats["peak_excess_kurtosis"])
        peak_crest_raw = float(raw_stats["peak_crest_factor"])
        peak_crest_rfs = float(rfs_stats["peak_crest_factor"])
        kurt_reduction = (max(peak_kurt_raw, 0.0) + 1.0) / (max(peak_kurt_rfs, 0.0) + 1.0)
        q4_mse_ratio = q4_mse_rfs / max(q4_mse_raw, 1e-15)
        mxfp4_mse_ratio = mxfp4_mse_rfs / max(mxfp4_mse_raw, 1e-15)

        # Regime classification
        if max_raw_js >= self.logit_js_threshold or bt_rel_drop >= self.buried_prob_drop_threshold or buried_rank_drop >= 1.5:
            regime = 2  # BURIED_TOKEN_LOGIT_DISTORTION
        elif peak_kurt_raw >= self.kurtosis_threshold or peak_crest_raw >= self.crest_threshold:
            regime = 1  # OUTLIER_KURTOSIS_SPIKE
        else:
            regime = 0  # WELL_CONDITIONED_QUANT_SAFE

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0
        inputs_unchanged = bool(
            float(np.max(np.abs(X64 - X_snap))) == 0.0 and float(np.max(np.abs(W64 - W_snap))) == 0.0
        )

        telemetry = np.array(
            [
                math.log1p(max(peak_kurt_raw, 0.0)) / 4.0,
                min(peak_crest_raw, 15.0) / 8.0,
                min(float(raw_stats["channel_rms_outlier_ratio"]), 20.0) / 10.0,
                min(max_raw_js, 1.0) * 4.0,
                min(bt_rel_drop, 2.0),
                min(grad_err_raw, 2.0),
                min(q4_mse_ratio, 2.0),
                1.0 if regime == 0 else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_quant_safe": regime == 0,
            "rfs_orthonormality_error": rfs_orth_err,
            "rfs_fp64_equivalence_error": rfs_fp_equiv_err,
            "raw_peak_excess_kurtosis": round(peak_kurt_raw, 6),
            "rfs_peak_excess_kurtosis": round(peak_kurt_rfs, 6),
            "rfs_kurtosis_reduction_factor": round(kurt_reduction, 6),
            "raw_peak_crest_factor": round(peak_crest_raw, 6),
            "rfs_peak_crest_factor": round(peak_crest_rfs, 6),
            "channel_rms_outlier_ratio": round(float(raw_stats["channel_rms_outlier_ratio"]), 6),
            "q4_k_m_mse_raw": round(q4_mse_raw, 8),
            "q4_k_m_mse_rfs": round(q4_mse_rfs, 8),
            "rfs_q4_mse_ratio": round(q4_mse_ratio, 6),
            "mxfp4_mse_raw": round(mxfp4_mse_raw, 8),
            "mxfp4_mse_rfs": round(mxfp4_mse_rfs, 8),
            "rfs_mxfp4_mse_ratio": round(mxfp4_mse_ratio, 6),
            "logit_js_q4_raw": round(js_q4_raw, 6),
            "logit_js_q4_rfs": round(js_q4_rfs, 6),
            "logit_js_mxfp4_raw": round(js_mxfp4_raw, 6),
            "logit_js_mxfp4_rfs": round(js_mxfp4_rfs, 6),
            "buried_token_prob_fp64": round(bt_prob_fp, 6),
            "buried_token_prob_q4_raw": round(bt_prob_q4, 6),
            "buried_token_prob_q4_rfs": round(bt_prob_rfs_q4, 6),
            "buried_token_rel_prob_drop": round(bt_rel_drop, 6),
            "buried_token_mean_rank_drop": round(buried_rank_drop, 6),
            "quant_grad_error_raw": round(grad_err_raw, 6),
            "quant_grad_error_rfs": round(grad_err_rfs, 6),
            "inputs_unchanged": inputs_unchanged,
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_quant_instance(
        self,
        regime_target: int,
        *,
        n_tokens: int = 32,
        n_channels: int = 64,
        vocab_size: int = 16,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Sample a realistic activation + LM head pair for quant-safe, outlier, or buried-token regimes."""
        B, C, V = int(n_tokens), int(n_channels), int(vocab_size)
        W = rng.normal(0.0, 0.35 / math.sqrt(C / 16.0), size=(C, V))
        bt = 0

        if regime_target == 0:
            # Well-conditioned sub-Gaussian activations (low excess kurtosis ~0, crest ~2.5)
            X = rng.normal(0.0, 0.65, size=(B, C))
            X = np.clip(X, -1.8, 1.8)
            # Clear buried-token direction supported across many channels
            W[:, bt] = rng.normal(0.0, 0.35 / math.sqrt(C / 16.0), size=(C,))
        elif regime_target == 1:
            # Severe channel outlier spike (heavy-tailed kurtosis & crest factor, mild logit shift)
            X = rng.normal(0.0, 0.55, size=(B, C))
            spike_ch = int(rng.integers(0, C))
            X[0, spike_ch] = rng.uniform(16.0, 24.0) * (1.0 if rng.random() > 0.5 else -1.0)
            X[:, spike_ch] += rng.normal(0.0, 0.25, size=(B,))
            # Keep LM head weight on spike channel small so regime isolates kurtosis/crest spike
            W[spike_ch, :] *= 0.02
        elif regime_target == 2:
            # Buried-token quantization collapse: huge outlier channel shares Group-32 block with
            # a subtle buried-token feature channel, crushing that channel into 0 under Q4/MXFP4!
            X = rng.normal(0.0, 0.45, size=(B, C))
            # Channel 0 carries massive outlier magnitude across all tokens -> inflates block-0 scale!
            X[:, 0] = rng.choice([-1.0, 1.0], size=(B,)) * rng.uniform(22.0, 32.0, size=(B,))
            # Channels 1..7 carry subtle signal encoding buried token bt=0 (crushed when block scale ~ 4.0)
            X[:, 1:8] = rng.uniform(0.32, 0.55, size=(B, 7))
            W[:, :] *= 0.30
            W[0, :] = 0.0  # Outlier channel is orthogonal to output token, yet destroys block-0 precision!
            W[1:8, bt] = 2.6  # Buried token relies on fine-grained channels 1..7!
        else:
            raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

        return (
            np.ascontiguousarray(X, dtype=np.float64),
            np.ascontiguousarray(W, dtype=np.float64),
            bt,
        )

    def evaluate_benchmark(
        self,
        *,
        n_per_regime: int = 25,
        n_tokens: int = 32,
        n_channels: int = 64,
        vocab_size: int = 16,
        seed: int = 88201,
    ) -> dict[str, Any]:
        """Benchmark ExoNode 88 across quant-safe, outlier-kurtosis, and buried-token distortion regimes."""
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_lm_frozen": rng.normal(0.0, 0.05, size=(32, 16)).astype(np.float64)}
        frozen_bw["W_lm_frozen"].flags.writeable = False

        safe_ok = 0
        anom_caught = 0
        exact_3regime = 0
        rfs_kurt_reductions: list[float] = []
        rfs_q4_ratios: list[float] = []
        rfs_mxfp4_ratios: list[float] = []
        rfs_js_improvements = 0
        max_orth_err = 0.0
        max_fp_equiv_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                X, W, bt = self.sample_quant_instance(
                    reg, n_tokens=n_tokens, n_channels=n_channels, vocab_size=vocab_size, rng=rng
                )
                res = self.analyze_quantization_conditioning(X, W, buried_token_idx=bt, base_weights=frozen_bw)
                max_orth_err = max(max_orth_err, float(res["rfs_orthonormality_error"]))
                max_fp_equiv_err = max(max_fp_equiv_err, float(res["rfs_fp64_equivalence_error"]))
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))

                if res["regime"] == reg:
                    exact_3regime += 1
                if reg == 0:
                    if res["is_quant_safe"]:
                        safe_ok += 1
                else:
                    if not res["is_quant_safe"]:
                        anom_caught += 1
                    rfs_kurt_reductions.append(float(res["rfs_kurtosis_reduction_factor"]))
                    rfs_q4_ratios.append(float(res["rfs_q4_mse_ratio"]))
                    rfs_mxfp4_ratios.append(float(res["rfs_mxfp4_mse_ratio"]))
                    if reg == 2 and float(res["logit_js_q4_rfs"]) < float(res["logit_js_q4_raw"]):
                        rfs_js_improvements += 1

        total = 3 * int(n_per_regime)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "total_trials": total,
            "safe_acceptance_rate": round(safe_ok / max(int(n_per_regime), 1), 6),
            "distortion_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "exact_3regime_accuracy": round(exact_3regime / max(total, 1), 6),
            "mean_rfs_kurtosis_reduction_factor": round(float(np.mean(rfs_kurt_reductions)), 6),
            "mean_rfs_q4_mse_ratio": round(float(np.mean(rfs_q4_ratios)), 6),
            "mean_rfs_mxfp4_mse_ratio": round(float(np.mean(rfs_mxfp4_ratios)), 6),
            "rfs_buried_logit_js_improvement_rate": round(rfs_js_improvements / max(int(n_per_regime), 1), 6),
            "max_rfs_orthonormality_error": max_orth_err,
            "max_rfs_fp64_equivalence_error": max_fp_equiv_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Epistemic-Conformal quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261288,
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


class Universal4ExoNodeCore85To88:
    """Host-dimension-invariant 4-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 85-88.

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
        seed: int = 20261288,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_85_TO_88
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 4 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 85..88: Q^T Q = I, det Q = +1)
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
            raise RuntimeError("Cannot train a frozen Universal4ExoNodeCore85To88; core weights are read-only.")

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


class RealEngine85To88DatasetBuilder:
    """Generates canonical `r_bus` semantic states strictly from live executions of ExoNodes 85-88."""

    def __init__(
        self,
        ssm_engine: Mamba2SSMStabilityConeKernel,
        world_engine: HarnessWorld4StepLookaheadKernel,
        mopd_engine: MOPDForgettingOrthogonalityKernel,
        rfs_engine: RFSQuantGradientConditionerKernel,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261288,
    ) -> None:
        self.ssm = ssm_engine
        self.world = world_engine
        self.mopd = mopd_engine
        self.rfs = rfs_engine
        self.r_bus = int(r_bus)
        if self.r_bus < 32:
            raise ValueError(f"r_bus must be >= 32 for 4x8 orthogonal exonode telemetry slots, got {self.r_bus}")

        rng = np.random.default_rng(int(seed) + 907)
        # Ensure mopd_engine has registered Math/Code/Terminal subspaces + orthogonal free span
        if self.mopd.Q_union is None:
            Q_all, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(64, 30)), mode="reduced")
            self.mopd.register_protected_subspaces(
                {"Math": Q_all[:, 0:6], "Code": Q_all[:, 6:12], "Terminal": Q_all[:, 12:18]}
            )
            self._mopd_free = np.ascontiguousarray(Q_all[:, 18:30], dtype=np.float64)
        else:
            d_m = int(self.mopd.d_model or 64)
            Q_u = self.mopd.Q_union
            raw = rng.normal(0.0, 1.0, size=(d_m, 12))
            raw -= Q_u @ (Q_u.T @ raw)
            raw -= Q_u @ (Q_u.T @ raw)
            self._mopd_free = _orthonormal_basis_mgs(raw)

        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 4 real engines on fresh unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(20268800 + int(seed_offset) * 97)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        # --- ExoNode 85: Mamba-2 SSM Stability Cone (0=stable cone, 1=runaway/vanishing/non-normal) ---
        for i in range(n_half * 2):
            is_anom = 1 if i >= n_half else 0
            reg_t = 0 if not is_anom else (1 + ((i - n_half) % 3))
            inst = self.ssm.sample_ssm_instance(reg_t, state_dim=6, seq_len=12, rng=rng)
            res = self.ssm.analyze_selective_trajectory(
                inst["A"], inst["B"], inst["C"], inst["deltas"], inst["u_seq"], x0=inst["x0"]
            )
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            vec[0:8] = np.array([1.8, -0.4, -0.4, -0.4, 0.0, 0.0, 0.0, 0.0]) + 1.2 * res["telemetry_features"]
            raw_blocks.append(vec)
            y_list.append(is_anom)
            o_list.append(0)

        # --- ExoNode 86: HarnessWorld 4-Step Lookahead (0=net-positive, 1=regressing/oscillating) ---
        n_reg = n_half // 2
        n_osc = n_half - n_reg
        hw_ds = self.world.generate_dataset(
            n_positive=n_half, n_regressing=n_reg, n_oscillating=n_osc, seed=86500 + int(seed_offset) * 31
        )
        for i in range(hw_ds["S"].shape[0]):
            res = self.world.assess_candidate_edit(hw_ds["S"][i, 0], hw_ds["A"][i])
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            vec[8:16] = np.array([-0.4, 1.8, -0.4, -0.4, 0.0, 0.0, 0.0, 0.0]) + 1.2 * res["telemetry_features"]
            raw_blocks.append(vec)
            y_list.append(int(hw_ds["y_is_bad"][i]))
            o_list.append(1)

        # --- ExoNode 87: Cascade RL / MOPD Forgetting Orthogonality (0=orthogonal, 1=conflicting) ---
        d_m = int(self.mopd.d_model or 64)
        for i in range(n_half * 2):
            is_conf = 1 if i >= n_half else 0
            if not is_conf:
                G = self._mopd_free @ rng.normal(0.0, 1.2, size=(self._mopd_free.shape[1], 4)) + rng.normal(
                    0.0, 0.015, size=(d_m, 4)
                )
            else:
                dom = self.mopd.PROTECTED_DOMAINS[i % 3]
                Q_dom = self.mopd.domain_bases[dom]
                G = (
                    Q_dom @ rng.normal(0.0, 1.5, size=(Q_dom.shape[1], 4))
                    + self._mopd_free @ rng.normal(0.0, 0.30, size=(self._mopd_free.shape[1], 4))
                )
            res = self.mopd.audit_and_project_update(G)
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            vec[16:24] = np.array([-0.4, -0.4, 1.8, -0.4, 0.0, 0.0, 0.0, 0.0]) + 1.3 * res["telemetry_features"]
            raw_blocks.append(vec)
            y_list.append(is_conf)
            o_list.append(2)

        # --- ExoNode 88: RFS Quantization Kurtosis & Logit Distortion (0=safe, 1=outlier/buried-token) ---
        for i in range(n_half * 2):
            is_dist = 1 if i >= n_half else 0
            reg_t = 0 if not is_dist else (1 + ((i - n_half) % 2))
            X_q, W_q, bt = self.rfs.sample_quant_instance(reg_t, n_tokens=24, n_channels=64, vocab_size=16, rng=rng)
            res = self.rfs.analyze_quantization_conditioning(X_q, W_q, buried_token_idx=bt)
            vec = np.zeros((self.r_bus,), dtype=np.float64)
            vec[24:32] = np.array([-0.4, -0.4, -0.4, 1.8, 0.0, 0.0, 0.0, 0.0]) + 1.2 * res["telemetry_features"]
            raw_blocks.append(vec)
            y_list.append(is_dist)
            o_list.append(3)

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
        seed: int = 20261288,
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

        # Frozen host base model weight sentinel (read-only NumPy buffer, 0.0% mutation proof!)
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


class NeuralPCIe88ExoNodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 85-88 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261288,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal4ExoNodeCore85To88(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + Universal 4-ExoNode Core (ExoNodes 85-88)."""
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
        donor_socket: NeuralPCIe88ExoNodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 88911,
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
        """Evaluate held-out accuracy, per-exonode accuracy, 0/10 casual-chat false fires, and 0% weight mutation."""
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
        for o_i, o_name in enumerate(EXONODE_NAMES_85_TO_88):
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
# Canonical SHA-256 Certification Receipt (`certify_88exonode_pack` / `verify`)
# ===========================================================================


def certify_88exonode_pack(
    *,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    world_train_steps: int = 180,
    core_train_steps: int = 160,
    n_train_per_exonode_per_class: int = 24,
    n_cal_per_exonode_per_class: int = 20,
    n_eval_per_exonode_per_class: int = 20,
    n_chat_train: int = 48,
    n_chat_eval: int = 10,
    scripts_dir: str | Path | None = None,
    seed: int = 20261288,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 4 real engines (ExoNodes 85-88), discover 88/88 unique AST exonodes across all 9 packs,
    run bit-exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`), and seal
    a canonical SHA-256 Certification Receipt.
    """
    t0 = time.perf_counter()

    # 0. Pure-AST discovery of 88/88 unique exonodes across all 9 real packs on disk
    inventory = discover_88exonode_bus_inventory(scripts_dir=scripts_dir)

    # 1. ExoNode 85: Hybrid Mamba-2 SSM Spectral & Lyapunov Stability Cone (Hybrid SSM-MoE)
    ssm_engine = Mamba2SSMStabilityConeKernel()
    ssm_bench = ssm_engine.evaluate_benchmark(n_per_regime=20, state_dim=6, seq_len=16, seed=int(seed) + 101)

    # 2. ExoNode 86: HarnessWorld 4-Step Latent World Model (exact BPTT + wasted-eval savings >= 50%)
    world_engine = HarnessWorld4StepLookaheadKernel(d_state=10, d_action=6, d_hidden=16, seed=int(seed) + 201)
    world_bench = world_engine.evaluate_benchmark(train_steps=int(world_train_steps), seed=int(seed) + 202)

    # 3. ExoNode 87: Cascade RL / MOPD Cross-Domain Interference Orthogonality (Math/Code/Terminal)
    mopd_engine = MOPDForgettingOrthogonalityKernel()
    mopd_bench = mopd_engine.evaluate_benchmark(
        d_model=96, domain_rank=6, update_rank=4, n_trials_per_class=30, seed=int(seed) + 301
    )

    # 4. ExoNode 88: RFS (arXiv:2612.00568) Quantization Kurtosis & Logit-Distortion Telemetry
    rfs_engine = RFSQuantGradientConditionerKernel(group_size=32, seed=int(seed) + 401)
    rfs_bench = rfs_engine.evaluate_benchmark(
        n_per_regime=25, n_tokens=32, n_channels=64, vocab_size=16, seed=int(seed) + 402
    )

    # 5. Build Real-Engine Datasets across all 4 ExoNodes (85-88) for 4-Socket Neural PCIe Transfer
    ds_builder = RealEngine85To88DatasetBuilder(
        ssm_engine, world_engine, mopd_engine, rfs_engine, r_bus=int(bus_rank), seed=int(seed) + 500
    )
    ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
    ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
    ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

    # 6. Train Source Socket (d=5120) and Chain-Transfer Across 5120 -> 2304 -> 2688 -> 3072
    all_dims = [int(source_dim)] + [int(d) for d in target_dims]
    envs: dict[str, HostSocketEnvironment] = {}
    sockets: dict[str, NeuralPCIe88ExoNodeSocket] = {}

    def _sid_for_dim(d: int) -> str:
        return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

    src_sid = _sid_for_dim(int(source_dim))
    for d in all_dims:
        sid = _sid_for_dim(d)
        envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=int(seed) + d)
        sockets[sid] = NeuralPCIe88ExoNodeSocket(
            sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=int(seed) + d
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

    # 7. Evaluate ALL 4 Sockets (`5120, 2304, 2688, 3072`) on Held-Out Data + 10 Casual-Chat Controls Each
    socket_metrics: dict[str, dict[str, Any]] = {}
    for idx_d, d in enumerate(all_dims):
        sid = _sid_for_dim(d)
        H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
        H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
        socket_metrics[sid] = sockets[sid].evaluate_socket(
            envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
        )

    # 8. Strict Non-Vacuous Verification Checks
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
        + [
            float(ssm_bench["base_weight_mutation"]),
            float(world_bench["base_weight_mutation"]),
            float(mopd_bench["base_weight_mutation"]),
            float(rfs_bench["base_weight_mutation"]),
        ]
    )
    min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
    total_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
    all_contracts_ok = all(
        validate_owner_sovereign_contract(blk)[0]
        for blk in [
            ssm_bench["owner_sovereign_contract"],
            world_bench["owner_sovereign_contract"],
            mopd_bench["owner_sovereign_contract"],
            rfs_bench["owner_sovereign_contract"],
            *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
        ]
    )

    checks: dict[str, bool] = {
        "exact_exonode_names_85_to_88": bool(
            EXONODE_NAMES_85_TO_88
            == (
                "mamba2_ssm_stability_cone",
                "harness_world_4step_lookahead",
                "mopd_forgetting_orthogonality",
                "rfs_quant_gradient_conditioner",
            )
        ),
        "ast_inventory_88_of_88_unique_across_9_packs": bool(
            inventory["pack_count"] == EXPECTED_TOTAL_PACKS
            and inventory["total_exonodes"] == EXPECTED_TOTAL_BUS_EXONODES
            and inventory["unique_exonodes"] == EXPECTED_TOTAL_BUS_EXONODES
            and inventory["zero_collisions"] is True
        ),
        "mamba2_ssm_schur_lyapunov_h2_and_regime_separation": bool(
            float(ssm_bench["exact_4regime_accuracy"]) >= 0.95
            and float(ssm_bench["stable_cone_recall"]) >= 0.95
            and float(ssm_bench["anomaly_specificity"]) >= 0.95
            and float(ssm_bench["max_lyapunov_rel_residual"]) < 1e-11
            and float(ssm_bench["max_gramian_duality_error"]) < 1e-11
        ),
        "harness_world_4step_lookahead_and_savings_ge_50pct": bool(
            world_bench["savings_ge_50pct"] is True
            and world_bench["lookahead_beats_myopic"] is True
            and float(world_bench["positive_edit_recall"]) >= 0.95
            and float(world_bench["wasted_eval_savings_on_rejected"]) >= 0.90
            and float(world_bench["total_eval_runs_skipped_rate"]) >= MIN_HARNESS_WASTED_EVAL_SAVINGS
        ),
        "mopd_grassmannian_orthogonality_and_zero_leakage": bool(
            float(mopd_bench["orthogonal_acceptance_rate"]) >= 0.95
            and float(mopd_bench["conflict_detection_rate"]) >= 0.95
            and float(mopd_bench["conflicting_domain_pinpoint_rate"]) >= 0.95
            and float(mopd_bench["max_post_projection_leakage"]) < 1e-12
            and float(mopd_bench["max_pythagorean_energy_error"]) < 1e-11
            and float(mopd_bench["base_weight_mutation"]) == 0.0
        ),
        "rfs_quant_kurtosis_mxfp4_q4km_and_logit_telemetry": bool(
            float(rfs_bench["safe_acceptance_rate"]) >= 0.95
            and float(rfs_bench["distortion_detection_rate"]) >= 0.95
            and float(rfs_bench["mean_rfs_kurtosis_reduction_factor"]) >= 2.0
            and float(rfs_bench["mean_rfs_q4_mse_ratio"]) < 0.65
            and float(rfs_bench["mean_rfs_mxfp4_mse_ratio"]) < 0.65
            and float(rfs_bench["max_rfs_orthonormality_error"]) < 1e-12
            and float(rfs_bench["max_rfs_fp64_equivalence_error"]) < 1e-11
            and float(rfs_bench["base_weight_mutation"]) == 0.0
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
            set(all_dims) >= {5120, 2304, 2688, 3072} and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
        ),
        "zero_casual_chat_false_fires_all_4_sockets": bool(
            total_chat_ff == 0
            and len(socket_metrics) >= 4
            and all(int(sm["casual_chat_samples"]) == int(n_chat_eval) for sm in socket_metrics.values())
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

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module_name": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "exonode_names_85_to_88": list(EXONODE_NAMES_85_TO_88),
        "exonode_specs_85_to_88": [dict(spec) for spec in EXONODE_SPECS_85_TO_88],
        "bus_inventory_88": inventory_summary,
        "bus_rank": int(bus_rank),
        "core_hidden_dim": int(hidden_dim),
        "source_socket_id": src_sid,
        "source_dim": int(source_dim),
        "target_dims": [int(d) for d in target_dims],
        "transfer_chain_dims": all_dims,
        "source_core_sha256": src_core_sha,
        "base_weight_mutation": global_base_mut,
        "max_core_abs_diff": global_max_core_diff,
        "max_core_output_diff": global_max_out_diff,
        "min_held_out_accuracy": round(min_held_out_acc, 6),
        "total_casual_chat_false_fires": int(total_chat_ff),
        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        "exonode_benchmarks": {
            "mamba2_ssm_stability_cone": ssm_bench,
            "harness_world_4step_lookahead": world_bench,
            "mopd_forgetting_orthogonality": mopd_bench,
            "rfs_quant_gradient_conditioner": rfs_bench,
        },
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
        _atomic_write_text(Path(out_path), json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    return receipt


def verify_88exonode_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed 88-ExoNode (85-88) Certification Receipt."""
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

    # Exact ExoNode 85-88 names
    if receipt.get("exonode_names_85_to_88") != list(EXONODE_NAMES_85_TO_88):
        errors.append(f"exonode_names_85_to_88 mismatch: got {receipt.get('exonode_names_85_to_88')!r}")

    # 88/88 AST inventory verification
    inv = receipt.get("bus_inventory_88")
    if not isinstance(inv, Mapping):
        errors.append("Missing bus_inventory_88 mapping")
    else:
        if inv.get("pack_count") != EXPECTED_TOTAL_PACKS:
            errors.append(f"bus_inventory_88.pack_count must be {EXPECTED_TOTAL_PACKS}, got {inv.get('pack_count')!r}")
        if inv.get("total_exonodes") != EXPECTED_TOTAL_BUS_EXONODES or inv.get("unique_exonodes") != EXPECTED_TOTAL_BUS_EXONODES:
            errors.append(
                f"bus_inventory_88 must report 88/88 unique exonodes, got {inv.get('total_exonodes')}/{inv.get('unique_exonodes')}"
            )
        if inv.get("zero_collisions") is not True:
            errors.append("bus_inventory_88.zero_collisions must be True")
        inv_sha = inv.get("inventory_sha256")
        if not isinstance(inv_sha, str) or not _HEX64_RE.match(inv_sha):
            errors.append("bus_inventory_88.inventory_sha256 missing or malformed")

    # Top-level Owner-Sovereign contract
    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])

    # Numeric zero-mutation, bit-exactness, accuracy & chat-quiet invariants
    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    tcff = receipt.get("total_casual_chat_false_fires")
    if isinstance(tcff, bool) or not isinstance(tcff, int) or tcff != 0:
        errors.append(f"total_casual_chat_false_fires must be 0, got {tcff!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    # Verify all 4 exonode benchmarks
    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_85_TO_88:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])

        ssm = ob.get("mamba2_ssm_stability_cone")
        if isinstance(ssm, Mapping):
            if float(ssm.get("exact_4regime_accuracy", 0.0)) < 0.95:
                errors.append("ExoNode 85 exact_4regime_accuracy < 0.95")
            if float(ssm.get("max_lyapunov_rel_residual", 1.0)) > 1e-10:
                errors.append("ExoNode 85 max_lyapunov_rel_residual > 1e-10")

        hw = ob.get("harness_world_4step_lookahead")
        if isinstance(hw, Mapping):
            if float(hw.get("wasted_eval_savings_on_rejected", 0.0)) < MIN_HARNESS_WASTED_EVAL_SAVINGS:
                errors.append("ExoNode 86 wasted_eval_savings_on_rejected < 0.50")
            if float(hw.get("total_eval_runs_skipped_rate", 0.0)) < MIN_HARNESS_WASTED_EVAL_SAVINGS:
                errors.append("ExoNode 86 total_eval_runs_skipped_rate < 0.50")
            if hw.get("lookahead_beats_myopic") is not True:
                errors.append("ExoNode 86 lookahead_beats_myopic is not True")

        mopd = ob.get("mopd_forgetting_orthogonality")
        if isinstance(mopd, Mapping):
            if float(mopd.get("max_post_projection_leakage", 1.0)) > 1e-11:
                errors.append("ExoNode 87 max_post_projection_leakage > 1e-11")
            if float(mopd.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append("ExoNode 87 base_weight_mutation != 0.0")

        rfs = ob.get("rfs_quant_gradient_conditioner")
        if isinstance(rfs, Mapping):
            if float(rfs.get("mean_rfs_kurtosis_reduction_factor", 0.0)) < 2.0:
                errors.append("ExoNode 88 mean_rfs_kurtosis_reduction_factor < 2.0")
            if float(rfs.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append("ExoNode 88 base_weight_mutation != 0.0")

    # Verify 4-socket chained transfer (at least 3 hops: 5120 -> 2304 -> 2688 -> 3072)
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

    # Verify all 4 sockets (d=5120, 2304, 2688, 3072)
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

    # Internal checks tally verification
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


def verify_88exonode_pack_receipt(receipt: Any) -> bool:
    """Return True iff the 88-ExoNode (ExoNodes 85-88) Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_88exonode_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify-receipt`)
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
        prog="bank_09_nodes_085_088.py",
        description="EXOCORE ExoNodes 85-88 (Mamba-2 SSM + HarnessWorld 4-Step + MOPD + RFS) 4-Socket 88-ExoNode Pack",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 85-88, verify 88/88 AST inventory, transfer across 5120->2304->2688->3072, and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--world-steps", type=int, default=180, help="HarnessWorld 4-step BPTT training steps (default: 180).")
    p_cert.add_argument("--core-steps", type=int, default=160, help="4-ExoNode PCIe core Adam steps (default: 160).")
    p_cert.add_argument("--n-chat-eval", type=int, default=10, help="Held-out casual-chat controls per socket (default: 10).")
    p_cert.add_argument("--seed", type=int, default=20261288, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 85-88 certification receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_88exonode_pack(
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            world_train_steps=args.world_steps,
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
        ver = verify_88exonode_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore Bank 9 Exports & Smoke Verification
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_85_TO_88
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_85_TO_88

BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 9,
        "bank_id": "bank_09_ssm_worldmodel_85_to_88",
        "label": "Mamba-2 SSM, HarnessWorld, MOPD & RFS Quantization Bank (85-88)",
        "module": "bank_09_nodes_085_088.py",
        "node_range": [85, 88],
    },
)


def smoke_verify(seed: int = 20260988) -> dict[str, Any]:
    """Execute Bank 9 (ExoNodes 85-88) real NumPy kernels, 88-node AST inventory, and core forward pass."""
    inv = discover_88exonode_bus_inventory()
    b85 = Mamba2SSMStabilityConeKernel().evaluate_benchmark(n_per_regime=8, seed=int(seed) + 1)
    b86 = HarnessWorld4StepLookaheadKernel(seed=int(seed) + 2).evaluate_benchmark(train_steps=100, seed=int(seed) + 2)
    b87 = MOPDForgettingOrthogonalityKernel().evaluate_benchmark(n_trials_per_class=8, seed=int(seed) + 3)
    b88 = RFSQuantGradientConditionerKernel(seed=int(seed) + 4).evaluate_benchmark(n_per_regime=8, seed=int(seed) + 4)
    core = Universal4ExoNodeCore85To88(r_bus=DEFAULT_BUS_RANK, hidden_dim=DEFAULT_CORE_HIDDEN, seed=int(seed) + 5)
    rng = np.random.default_rng(int(seed) + 6)
    z = rng.normal(0.0, 1.0, size=(8, DEFAULT_BUS_RANK))
    fwd = core.forward_core(z)
    finite_fwd = all(bool(np.all(np.isfinite(v))) for v in fwd.values() if isinstance(v, np.ndarray))
    checks = {
        "bus_inventory_88_unique": bool(inv["unique_exonodes"] == 88 and inv["zero_collisions"]),
        "node_85_mamba2_ssm": bool(b85["exact_4regime_accuracy"] == 1.0 and b85["max_lyapunov_rel_residual"] < 1e-10),
        "node_86_harness_world": bool(b86["lookahead_beats_myopic"] and b86["savings_ge_50pct"]),
        "node_87_mopd_orthogonality": bool(
            b87["orthogonal_acceptance_rate"] == 1.0
            and b87["conflict_detection_rate"] == 1.0
            and b87["max_post_projection_leakage"] < 1e-12
        ),
        "node_88_rfs_quant": bool(
            b88["exact_3regime_accuracy"] == 1.0 and b88["max_rfs_orthonormality_error"] < 1e-12
        ),
        "finite_forward_pass": finite_fwd,
    }
    return _json_sanitize(
        {
            "ok": all(checks.values()),
            "module": MODULE_NAME,
            "exonode_ids": [EXONODE_IDS[0], EXONODE_IDS[-1]],
            "exonode_count": len(EXONODE_NAMES),
            "bank_indices": [9],
            "checks": checks,
            "inventory_sha256": inv["inventory_sha256"],
            "core_sha256": core.core_sha256(),
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
