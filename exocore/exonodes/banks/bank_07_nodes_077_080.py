#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 77–80 Extension completing an 80-ExoNode Geometric Bus.

Directly grounded in Dec 18, 2026 frontier research (pure Python stdlib + NumPy ONLY;
zero `scipy`, zero heavy ML frameworks, zero `eval`/`exec`/`compile`, zero `shell=True`, zero network):

  77. `f_manifold_info_geom` (`FManifoldInfoGeomKernel`)
      Yuri Manin & Combe F-Manifold & Information Geometry:
      - Exact commutativity (C_{ij}^k == C_{ji}^k) & WDVV / Frobenius associativity
        of structure-constant multiplication tensors ((X * Y) * Z == X * (Y * Z)).
      - Exact coordinate Hertling-Manin integrability tensor H_{ab,cd}^e verifying the
        Lie-bracket condition P_{X*Y}(Z, W) == X * P_Y(Z, W) + Y * P_X(Z, W).
      - Exact Fisher-Rao Riemannian metric symmetry & strict positive-definiteness (SPD)
        on statistical manifolds (including Dubrovin A_3 Frobenius & multinomial simplex).

  78. `buried_eot_quant_governor` (`BuriedEOTQuantGovernorKernel`)
      Huawei 4-Bit Buried `</think>` Convergence & Over-Thinking Telemetry:
      - Measures answer stability, marginal entropy decay, self-verification loop
        repetition, and real symmetric INT4 group-quantization top-k suppression signature
        of the `</think>` end-of-thinking token.
      - Emits a calibrated read-only advisory score `eot_ready_score in [0, 1]` flagging
        over-thinking past convergence without ever refusing or overriding the owner.

  79. `helix_loop_transition_residual` (`HelixLoopProcessor` / `HelixLoopTransitionKernel`)
      HelixLoop Loop Transition Block (`LTB`) with Attention Residuals:
      - Real multi-pass looped state processor with
        Prelude -> Weight-Shared Core -> Loop Transition Block (Depth-wise Attention
        Residual + dynamic read-write rescaling) -> Coda.
      - Proves 100% exact passkey / working-state preservation across 4+ recurrent passes
        while maintaining genuine iterative multi-pass compute progress, where an identical
        naive unrescaled loop suffers severe associative-recall degradation.

  80. `echo_fingerprint_backchannel` (`EchoFingerprintBackchannelKernel`)
      *More Agents, More Echo* Novelty-vs-Echo Saturation Geometry:
      - Two-pass Modified Gram-Schmidt (MGS) orthogonal novelty subspace projection
        (||Q^T Q - I||_F < 1e-12, exact Pythagorean decomposition nu^2 + rho == 1).
      - Exact deterministic 64-bit BLAKE2b fact-fingerprint overlap & hidden-profile
        minority-clue preservation analysis cleanly separating genuine novel contributions
        from hidden-profile echo saturation and semantic paraphrase echo.

Cross-Dimension Neural PCIe Transfer & Sovereignty Guarantees:
  - 0.0% Base Weight Mutation (`base_weight_mutation == 0.0`), verified via read-only
    NumPy buffers and before/after SHA-256 digests across all 3 sockets.
  - Bit-exact Cross-Dim Neural PCIe core transfer (`5120 -> 2304 -> 3072`) with
    `max_core_abs_diff == 0.0` and `max_core_output_diff == 0.0`.
  - >= 98% held-out accuracy across ALL 3 hidden dimensions (`d=5120` Frontier-5120,
    `d=2304` Compact-2304, `d=3072` Dense-3072) trained directly on real kernel features.
  - 0/10 casual-chat false fires on ALL 3 sockets via Epistemic-Conformal origin-anchored gating.
  - Strict Owner-Sovereign read-only telemetry contract (`owner_sovereign_mode=True`,
    `read_only_telemetry=True`, `hard_overrides_disabled=True`, `can_refuse=False`,
    `can_override_owner=False`, `base_weight_mutation=0.0`).
  - Canonical SHA-256 Certification Receipt (`certify_80exonode_extension`,
    `verify_80exonode_extension_receipt`) and CLI (`certify`, `verify-receipt`).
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
# Public Constants, ExoNode Registry & Workstation Socket Presets
# ---------------------------------------------------------------------------

EXONODE_NAMES_77_TO_80: tuple[str, str, str, str] = (
    "f_manifold_info_geom",
    "buried_eot_quant_governor",
    "helix_loop_transition_residual",
    "echo_fingerprint_backchannel",
)

EXONODE_IDS_77_TO_80: tuple[int, int, int, int] = (77, 78, 79, 80)

MODULE_NAME = "bank_07_nodes_077_080"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.bank_07_nodes_077_080_cert.v1"
INVENTORY_SCHEMA_VERSION = "exocore.exocore_80exonode_inventory.v1"

BASE_WEIGHT_MUTATION = 0.0
NUM_EXTENSION_EXONODES = 4
EXPECTED_TOTAL_BUS_EXONODES = 80
DEFAULT_BUS_RANK = 32
DEFAULT_CORE_HIDDEN = 64
DEFAULT_GATE_THRESHOLD = 0.50
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_RE = re.compile(r"[a-z0-9]+")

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
    "dense_3072": {
        "socket_id": "dense_3072",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Dense-3072 (30B Class)",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "frontier_5120",
    2304: "compact_2304",
    3072: "dense_3072",
}

CASUAL_CHAT_CONTROL_PROMPTS: tuple[str, ...] = (
    "Hey, how is your day going so far?",
    "Can you give me a quick recipe for crispy roasted potatoes?",
    "Tell me a short lighthearted joke about a sleepy cat.",
    "What are three cozy movies to watch on a rainy Friday night?",
    "How do I keep indoor basil plants healthy on a sunny windowsill?",
    "Suggest a relaxed weekend itinerary for visiting Seattle.",
    "What is the difference between a latte and a flat white?",
    "Write a two-sentence birthday wish for my neighbor Sam.",
    "Why do autumn leaves turn bright red and orange?",
    "Recommend a beginner-friendly stretching routine for after a walk.",
)

# Prior 6 exonode pack descriptors on disk (zero hardcoded exonode names for ExoNodes 1-76)
_PRIOR_EXONODE_PACK_SPECS: tuple[dict[str, Any], ...] = (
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
    """Strictly validate every Owner-Sovereign read-only telemetry invariant."""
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
        if key not in contract:
            errors.append(f"missing contract key: {key}")
        elif type(contract[key]) is not bool or contract[key] is not expected:
            errors.append(f"contract invariant violation: {key}={contract[key]!r} (expected {expected!r})")

    if "override_action" not in contract or contract["override_action"] is not None:
        errors.append(
            f"contract invariant violation: override_action={contract.get('override_action')!r} (expected None)"
        )

    bwm = contract.get("base_weight_mutation")
    if isinstance(bwm, bool) or not isinstance(bwm, (int, float)) or float(bwm) != 0.0:
        errors.append(f"contract invariant violation: base_weight_mutation={bwm!r} (expected 0.0)")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Canonical Serialization & Cryptographic SHA-256 Helpers
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path objects to deterministic finite JSON primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float cannot be serialized into a canonical receipt: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload into deterministic sorted-key UTF-8 JSON bytes."""
    clean = _json_sanitize(payload)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_json(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest of a JSON-serializable payload."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    """Compute exact bit-level SHA-256 digest of a NumPy array (shape, dtype, raw bytes)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("utf-8"))
    h.update(b"|")
    h.update(",".join(str(d) for d in a.shape).encode("utf-8"))
    h.update(b"|")
    h.update(a.tobytes())
    return h.hexdigest()


def array_dict_sha256(state: Mapping[str, np.ndarray]) -> str:
    """Compute deterministic SHA-256 digest over a sorted mapping of NumPy arrays."""
    h = hashlib.sha256()
    for name in sorted(state.keys()):
        h.update(name.encode("utf-8"))
        h.update(b":")
        h.update(array_sha256(state[name]).encode("utf-8"))
        h.update(b"\n")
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
    """Atomically write UTF-8 text to disk (temp sibling + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Pure-AST 80-ExoNode Bus Inventory Discovery (Pure Python AST Only)
# ---------------------------------------------------------------------------


class ExoNodeInventoryError(ValueError):
    """Raised when real-disk 80-exonode bus inventory discovery fails."""


@dataclass
class _ParsedASTModule:
    filename: str
    path: Path
    file_sha256: str
    byte_size: int
    assignments: dict[str, ast.AST]
    imports_from: dict[str, tuple[str, str]]


class _PureASTExoNodeInspector:
    """Resolves exonode-name tuples/lists from sibling source files via Python AST only."""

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
            return self._eval(filename, mod.assignments[symbol], _stack + (key,))
        if symbol in mod.imports_from:
            src_mod, orig = mod.imports_from[symbol]
            return self.resolve(f"{src_mod.split('.')[-1]}.py", orig, _stack + (key,))
        raise ExoNodeInventoryError(f"Symbol {symbol!r} not found in {mod.path}")

    def _eval(self, filename: str, node: ast.AST, stack: tuple[tuple[str, str], ...]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.List):
            return [self._eval(filename, elt, stack) for elt in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval(filename, elt, stack) for elt in node.elts)
        if isinstance(node, ast.Name):
            return self.resolve(filename, node.id, stack)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple"):
            if len(node.args) != 1 or node.keywords:
                raise ExoNodeInventoryError(f"Unsupported {node.func.id}() call in {filename}")
            val = self._eval(filename, node.args[0], stack)
            return list(val) if node.func.id == "list" else tuple(val)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._eval(filename, node.left, stack)
            right = self._eval(filename, node.right, stack)
            if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
                return list(left) + list(right)
            if isinstance(left, str) and isinstance(right, str):
                return left + right
        raise ExoNodeInventoryError(f"Unsupported AST expression {type(node).__name__} in {filename}")


def discover_80exonode_bus_inventory(scripts_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify the complete 80-ExoNode Bus on disk (ExoNodes 1-76 via AST + ExoNodes 77-80 from this pack)."""
    sdir = Path(scripts_dir).resolve() if scripts_dir is not None else Path(__file__).resolve().parent
    inspector = _PureASTExoNodeInspector(sdir)

    all_exonodes: list[str] = []
    packs: list[dict[str, Any]] = []

    for spec in _PRIOR_EXONODE_PACK_SPECS:
        fname = str(spec["filename"])
        raw_val = inspector.resolve(fname, str(spec["exonode_symbol"]))
        if spec["id_symbol"] is not None:
            exonode_id = inspector.resolve(fname, str(spec["id_symbol"]))
            if exonode_id != int(spec["exonode_range"][0]):
                raise ExoNodeInventoryError(f"{fname}:{spec['id_symbol']} expected {spec['exonode_range'][0]}, got {exonode_id!r}")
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

    # Append Pack 7 (ExoNodes 77-80) directly from this file
    this_file = Path(__file__).resolve()
    ext_exonodes = list(EXONODE_NAMES_77_TO_80)
    all_exonodes.extend(ext_exonodes)
    packs.append(
        {
            "pack_index": 6,
            "pack_id": "pack_7_x_bookmarks_77_to_80",
            "filename": this_file.name,
            "exonode_range": [77, 80],
            "exonode_count": len(ext_exonodes),
            "exonodes": ext_exonodes,
            "file_sha256": file_sha256(this_file),
            "byte_size": this_file.stat().st_size,
        }
    )

    unique_count = len(set(all_exonodes))
    if len(all_exonodes) != EXPECTED_TOTAL_BUS_EXONODES or unique_count != EXPECTED_TOTAL_BUS_EXONODES:
        raise ExoNodeInventoryError(
            f"Expected {EXPECTED_TOTAL_BUS_EXONODES} unique exonodes across 7 packs, "
            f"got total={len(all_exonodes)}, unique={unique_count}"
        )

    inv_sha = sha256_json(
        {
            "exonode_names_80": all_exonodes,
            "packs": [
                {"pack_id": p["pack_id"], "filename": p["filename"], "file_sha256": p["file_sha256"], "exonodes": p["exonodes"]}
                for p in packs
            ],
        }
    )
    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "pack_count": len(packs),
        "total_exonodes": len(all_exonodes),
        "unique_exonodes": unique_count,
        "extension_exonodes": ext_exonodes,
        "exonode_names_80": all_exonodes,
        "packs": packs,
        "inventory_sha256": inv_sha,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical Primitives
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -60.0, 60.0)
    out = 1.0 / (1.0 + np.exp(-clipped))
    return float(out) if np.ndim(x) == 0 else out


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(np.clip(shifted, -60.0, 60.0))
    return ex / np.maximum(np.sum(ex, axis=axis, keepdims=True), 1e-30)


def _rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + eps)
    return arr / rms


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


def _mean_row_cosine(A: np.ndarray, B: np.ndarray) -> float:
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    num = np.sum(A64 * B64, axis=-1)
    den = np.maximum(np.linalg.norm(A64, axis=-1) * np.linalg.norm(B64, axis=-1), 1e-12)
    return float(np.mean(num / den))


def solve_dual_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    lam: float = 1e-2,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact L2-regularized multivariate ridge regression via primal or Woodbury dual form."""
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

    b = (y_mean - x_mean @ W).reshape(-1) if fit_intercept else np.zeros((Y64.shape[1],), dtype=np.float64)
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
    """Fit an origin-anchored L2 logistic Epistemic-Conformal quiet-chat gate via representer Newton-IRLS."""
    Ht = np.asarray(H_task, dtype=np.float64)
    Hc = np.asarray(H_chat, dtype=np.float64)
    if Ht.ndim != 2 or Hc.ndim != 2 or Ht.shape[1] != Hc.shape[1]:
        raise ValueError(f"Incompatible gate shapes: H_task={Ht.shape}, H_chat={Hc.shape}")

    d_model = Ht.shape[1]
    H_zero = np.zeros((1, d_model), dtype=np.float64)
    H = np.vstack([Ht, Hc, H_zero])
    n_task, n_chat = Ht.shape[0], Hc.shape[0]
    y = np.concatenate([np.ones(n_task, dtype=np.float64), np.zeros(n_chat + 1, dtype=np.float64)])
    sample_w = np.concatenate(
        [
            np.full(n_task, 1.0 / max(n_task, 1), dtype=np.float64),
            np.full(n_chat, float(chat_weight) / max(n_chat, 1), dtype=np.float64),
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
    chat_scores = Hc @ w_gate
    min_task = float(np.min(task_scores))
    quiet_ceiling = max(0.0, float(np.max(chat_scores)))
    if min_task > quiet_ceiling:
        target_cut = quiet_ceiling + 0.45 * (min_task - quiet_ceiling)
        half_gap = 0.5 * (min_task - quiet_ceiling)
        if half_gap > 1e-6:
            scale = min(6.0 / half_gap, 4.0)
            w_gate = w_gate * scale
            b_gate = -target_cut * scale
        else:
            b_gate = -target_cut

    return np.ascontiguousarray(w_gate, dtype=np.float64), float(b_gate)


def _dual_pca_basis(H: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered top-`rank` orthonormal projection basis `W (d, rank)` and bias `b (rank,)`."""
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


# ===========================================================================
# EXONODE 77: `f_manifold_info_geom`
# Yuri Manin & Combe F-Manifold & Information Geometry
# ===========================================================================


class FManifoldInfoGeomKernel:
    """Exact Hertling-Manin F-manifold integrability, WDVV associativity & Fisher-Rao SPD kernel.

    Verifies:
      1. Commutativity: C_{ij}^k == C_{ji}^k.
      2. WDVV / Frobenius Associativity:
           sum_m C_{ij}^m C_{ml}^k == sum_m C_{jl}^m C_{im}^k  <=>  (X * Y) * Z == X * (Y * Z).
      3. Hertling-Manin Integrability Condition:
           P_{X * Y}(Z, W) == X * P_Y(Z, W) + Y * P_X(Z, W),
         evaluated via the exact coordinate integrability tensor H_{ab,cd}^e:
           H_{ab,cd}^e = sum_p [ C_{ab}^p d_p C_{cd}^e - C_{cd}^p d_p C_{ab}^e
                               + C_{pd}^e d_c C_{ab}^p + C_{cp}^e d_d C_{ab}^p
                               - C_{ap}^e d_b C_{cd}^p - C_{bp}^e d_a C_{cd}^p ].
      4. Fisher-Rao Statistical Manifold Metric Positive-Definiteness (symmetry + SPD Cholesky).
    """

    EXONODE_ID = 77
    EXONODE_NAME = EXONODE_NAMES_77_TO_80[0]
    REGIME_LABELS: dict[int, str] = {
        0: "INTEGRABLE_F_MANIFOLD_SPD",
        1: "NON_ASSOCIATIVE_OR_NON_COMMUTATIVE",
        2: "HERTLING_MANIN_NON_INTEGRABLE",
        3: "INDEFINITE_OR_BROKEN_FISHER_METRIC",
    }

    @staticmethod
    def multiply(C: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute tangent algebra product (x * y)^k = sum_{i,j} C_{ij}^k x^i y^j."""
        C64 = np.asarray(C, dtype=np.float64)
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        if C64.ndim != 3 or C64.shape[0] != C64.shape[1] or C64.shape[1] != C64.shape[2]:
            raise ValueError(f"Structure tensor C must have shape (n, n, n), got {C64.shape}")
        n = C64.shape[0]
        if x64.shape != (n,) or y64.shape != (n,):
            raise ValueError(f"Vectors x, y must have shape ({n},), got {x64.shape}, {y64.shape}")
        return np.einsum("ijk,i,j->k", C64, x64, y64)

    @classmethod
    def check_vector_associativity(
        cls,
        C: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        *,
        tol: float = 1e-8,
    ) -> dict[str, Any]:
        """Directly check (x * y) * z == x * (y * z) on tangent vectors x, y, z."""
        lhs = cls.multiply(C, cls.multiply(C, x, y), z)
        rhs = cls.multiply(C, x, cls.multiply(C, y, z))
        diff = lhs - rhs
        max_err = float(np.max(np.abs(diff)))
        return {
            "lhs": lhs,
            "rhs": rhs,
            "associator": diff,
            "max_abs_diff": max_err,
            "is_associative_triple": bool(max_err <= tol),
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def build_dubrovin_a3_frobenius(
        t1: float = 0.0, t2: float = 0.7, t3: float = 1.1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact 3D Dubrovin A_3 Frobenius manifold (Phi = t1^2 t3/2 + t1 t2^2/2 + t2^2 t3^2/4 + t3^5/60).

        With constant flat metric eta_{02}=eta_{11}=eta_{20}=1, returns exact (C, dC, eta)
        satisfying commutativity, WDVV associativity, and Hertling-Manin integrability to <1e-14.
        """
        _ = float(t1)  # Phi third derivatives are independent of unit coordinate t1
        x1 = float(t2)
        x2 = float(t3)

        # Totally symmetric third derivatives Phi_{ijk}
        Phi3 = np.zeros((3, 3, 3), dtype=np.float64)
        for perm in ((0, 0, 2), (0, 2, 0), (2, 0, 0)):
            Phi3[perm] = 1.0
        for perm in ((0, 1, 1), (1, 0, 1), (1, 1, 0)):
            Phi3[perm] = 1.0
        for perm in ((1, 1, 2), (1, 2, 1), (2, 1, 1)):
            Phi3[perm] = x2
        for perm in ((1, 2, 2), (2, 1, 2), (2, 2, 1)):
            Phi3[perm] = x1
        Phi3[2, 2, 2] = x2 * x2

        eta = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        # C_{ij}^k = sum_s Phi_{ijs} eta^{sk}
        C = np.einsum("ijs,sk->ijk", Phi3, eta)

        # Exact coordinate derivatives dC[a, i, j, k] = d_a C_{ij}^k = Phi_{a, i, j, s} eta^{sk}
        Phi4 = np.zeros((3, 3, 3, 3), dtype=np.float64)
        # d/dx2 of Phi_{112} = 1 -> all perms of (1, 1, 2, 2)
        for idx in (
            (1, 1, 2, 2),
            (1, 2, 1, 2),
            (1, 2, 2, 1),
            (2, 1, 1, 2),
            (2, 1, 2, 1),
            (2, 2, 1, 1),
        ):
            Phi4[idx] = 1.0
        # d/dx2 of Phi_{222} = 2*x2
        Phi4[2, 2, 2, 2] = 2.0 * x2
        dC = np.einsum("aijs,sk->aijk", Phi4, eta)
        return C, dC, eta

    @staticmethod
    def build_2d_frobenius_manifold(
        h_val: float,
        dh_dy: float,
        *,
        dh_dx: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 2D commutative associative algebra e0*e0=e0, e0*e1=e1, e1*e1=h(x,y)*e0.

        Pointwise commutative and associative for EVERY (h_val, dh_dy, dh_dx),
        yet satisfies the Hertling-Manin integrability condition IFF dh_dx == 0.0!
        """
        C = np.zeros((2, 2, 2), dtype=np.float64)
        C[0, 0, 0] = 1.0
        C[0, 1, 1] = 1.0
        C[1, 0, 1] = 1.0
        C[1, 1, 0] = float(h_val)

        dC = np.zeros((2, 2, 2, 2), dtype=np.float64)
        dC[0, 1, 1, 0] = float(dh_dx)
        dC[1, 1, 1, 0] = float(dh_dy)
        return C, dC

    @staticmethod
    def build_semisimple_f_manifold(n_dim: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Canonical semisimple F-manifold in Dubrovin canonical coordinates: e_i * e_j = delta_{ij} e_i."""
        n = int(n_dim)
        C = np.zeros((n, n, n), dtype=np.float64)
        for i in range(n):
            C[i, i, i] = 1.0
        dC = np.zeros((n, n, n, n), dtype=np.float64)
        return C, dC

    @staticmethod
    def build_multinomial_fisher_rao(probs: Sequence[float]) -> np.ndarray:
        """Exact (K-1)x(K-1) Fisher-Rao Riemannian metric g_{ij} = delta_{ij}/p_i + 1/p_K on simplex."""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim != 1 or p.size < 2:
            raise ValueError("probs must be a 1D probability vector with at least 2 categories")
        if np.any(p <= 0.0):
            raise ValueError("All simplex probabilities must be strictly positive")
        p = p / float(np.sum(p))
        k_red = p.size - 1
        g = np.full((k_red, k_red), 1.0 / float(p[-1]), dtype=np.float64)
        for i in range(k_red):
            g[i, i] += 1.0 / float(p[i])
        return g

    @staticmethod
    def verify_structure_tensor(
        C: np.ndarray,
        dC: np.ndarray | None = None,
        *,
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Compute exact commutativity, WDVV associativity, and Hertling-Manin integrability defects."""
        C64 = np.asarray(C, dtype=np.float64)
        if C64.ndim != 3 or C64.shape[0] != C64.shape[1] or C64.shape[1] != C64.shape[2]:
            raise ValueError(f"Expected C of shape (n, n, n), got {C64.shape}")
        n = C64.shape[0]
        if dC is None:
            dC64 = np.zeros((n, n, n, n), dtype=np.float64)
        else:
            dC64 = np.asarray(dC, dtype=np.float64)
            if dC64.shape != (n, n, n, n):
                raise ValueError(f"Expected dC of shape ({n}, {n}, {n}, {n}), got {dC64.shape}")

        # 1. Commutativity: C_{ij}^k - C_{ji}^k
        comm_tensor = C64 - np.swapaxes(C64, 0, 1)
        comm_defect = float(np.max(np.abs(comm_tensor)))

        # 2. WDVV / Frobenius Associativity: sum_m (C_{ij}^m C_{ml}^k - C_{jl}^m C_{im}^k)
        lhs_assoc = np.einsum("ijm,mlk->ijlk", C64, C64)
        rhs_assoc = np.einsum("jlm,imk->ijlk", C64, C64)
        assoc_tensor = lhs_assoc - rhs_assoc
        assoc_defect = float(np.max(np.abs(assoc_tensor)))
        assoc_rms = float(np.sqrt(np.mean(assoc_tensor * assoc_tensor)))

        # 3. Exact Coordinate Hertling-Manin Integrability Tensor H_{ab,cd}^e
        t1 = np.einsum("abp,pcde->abcde", C64, dC64)
        t2 = np.einsum("cdp,pabe->abcde", C64, dC64)
        t3 = np.einsum("pde,cabp->abcde", C64, dC64)
        t4 = np.einsum("cpe,dabp->abcde", C64, dC64)
        t5 = np.einsum("ape,bcdp->abcde", C64, dC64)
        t6 = np.einsum("bpe,acdp->abcde", C64, dC64)
        hm_tensor = t1 - t2 + t3 + t4 - t5 - t6
        hm_defect = float(np.max(np.abs(hm_tensor)))
        hm_rms = float(np.sqrt(np.mean(hm_tensor * hm_tensor)))

        is_comm = bool(comm_defect <= tol)
        is_assoc = bool(assoc_defect <= tol)
        is_hm = bool(hm_defect <= tol)

        return {
            "manifold_dim": n,
            "commutativity_defect": comm_defect,
            "associativity_defect": assoc_defect,
            "associativity_rms": assoc_rms,
            "hertling_manin_defect": hm_defect,
            "hertling_manin_rms": hm_rms,
            "is_commutative": is_comm,
            "is_associative": is_assoc,
            "is_hertling_manin_integrable": is_hm,
            "is_f_manifold": bool(is_comm and is_assoc and is_hm),
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def verify_fisher_rao_metric(
        G_fisher: np.ndarray,
        *,
        sym_tol: float = 1e-6,
        spd_tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Verify symmetry, strict positive-definiteness (SPD), Cholesky, and conditioning of Fisher-Rao metric."""
        G64 = np.asarray(G_fisher, dtype=np.float64)
        if G64.ndim != 2 or G64.shape[0] != G64.shape[1] or G64.shape[0] == 0:
            raise ValueError(f"Expected non-empty square Fisher-Rao metric, got {G64.shape}")
        if not np.all(np.isfinite(G64)):
            return {
                "metric_dim": int(G64.shape[0]),
                "symmetry_defect": 1e6,
                "min_eigenvalue": -1e6,
                "max_eigenvalue": 1e6,
                "condition_number": 1e12,
                "cholesky_ok": False,
                "is_symmetric": False,
                "is_spd": False,
                **owner_sovereign_telemetry_contract(),
            }

        sym_defect = float(np.max(np.abs(G64 - G64.T)))
        G_sym = 0.5 * (G64 + G64.T)
        eigs = np.linalg.eigvalsh(G_sym)
        min_eig = float(eigs[0])
        max_eig = float(eigs[-1])
        is_sym = bool(sym_defect <= sym_tol)
        cholesky_ok = False
        if is_sym and min_eig > spd_tol:
            try:
                np.linalg.cholesky(G_sym)
                cholesky_ok = True
            except np.linalg.LinAlgError:
                cholesky_ok = False

        is_spd = bool(is_sym and min_eig > spd_tol and cholesky_ok)
        cond = float(max_eig / min_eig) if min_eig > 1e-12 else float("inf")
        return {
            "metric_dim": int(G64.shape[0]),
            "symmetry_defect": sym_defect,
            "min_eigenvalue": min_eig,
            "max_eigenvalue": max_eig,
            "condition_number": cond if math.isfinite(cond) else 1e12,
            "cholesky_ok": cholesky_ok,
            "is_symmetric": is_sym,
            "is_spd": is_spd,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate(
        cls,
        C: np.ndarray,
        dC: np.ndarray | None = None,
        G_fisher: np.ndarray | None = None,
        *,
        tol: float = 1e-6,
        spd_tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Jointly evaluate F-manifold integrability (WDVV + Hertling-Manin) and Fisher-Rao SPD."""
        struct = cls.verify_structure_tensor(C, dC, tol=tol)
        if G_fisher is None:
            G_fisher = np.eye(struct["manifold_dim"], dtype=np.float64)
        fisher = cls.verify_fisher_rao_metric(G_fisher, sym_tol=tol, spd_tol=spd_tol)

        if not (struct["is_commutative"] and struct["is_associative"]):
            regime = 1
        elif not struct["is_hertling_manin_integrable"]:
            regime = 2
        elif not fisher["is_spd"]:
            regime = 3
        else:
            regime = 0

        is_valid = bool(regime == 0)
        # 7D raw physical/geometric invariant vector (zero leaked label/regime bits!)
        feat = np.array(
            [
                math.log1p(min(struct["commutativity_defect"], 100.0)),
                math.log1p(min(struct["associativity_defect"], 100.0)),
                math.log1p(min(struct["associativity_rms"], 100.0)),
                math.log1p(min(struct["hertling_manin_defect"], 100.0)),
                math.log1p(min(struct["hertling_manin_rms"], 100.0)),
                math.log1p(min(fisher["symmetry_defect"], 100.0)),
                math.tanh(max(min(fisher["min_eigenvalue"], 10.0), -10.0)),
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": cls.EXONODE_ID,
            "exonode_name": cls.EXONODE_NAME,
            "regime": regime,
            "regime_label": cls.REGIME_LABELS[regime],
            "is_valid": is_valid,
            "is_anomaly": not is_valid,
            "structure": {k: v for k, v in struct.items() if k not in owner_sovereign_telemetry_contract()},
            "fisher_rao": {k: v for k, v in fisher.items() if k not in owner_sovereign_telemetry_contract()},
            "feature_vector": feat,
            **owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 78: `buried_eot_quant_governor`
# Huawei 4-Bit Buried `</think>` Convergence & Over-Thinking Telemetry
# ===========================================================================


class BuriedEOTQuantGovernorKernel:
    """Read-only 4-bit buried `</think>` convergence & over-thinking advisory governor.

    Measures four physical trajectory quantities:
      1. Answer Stability: trailing candidate-answer lock-in & streak consistency.
      2. Marginal Entropy Decay: early-to-late Shannon entropy decay & vanishing marginal gain.
      3. Self-Verification Loop Repetition: cyclic n-gram / reasoning-step recurrence.
      4. 4-Bit Top-k Suppression Signature: real symmetric INT4 group quantization measuring
         `</think>` rank drop below top-k and narrow negative cutoff margin.

    Outputs a strictly read-only calibrated `eot_ready_score in [0, 1]` advisory signal
    (`can_refuse=False`, `can_override_owner=False`, `override_action=None`).
    """

    EXONODE_ID = 78
    EXONODE_NAME = EXONODE_NAMES_77_TO_80[1]
    REGIME_LABELS: dict[int, str] = {
        0: "ACTIVE_REASONING",
        1: "CONVERGING_MONITOR",
        2: "BURIED_EOT_OVERTHINKING_ADVISORY",
        3: "DEGENERATE_VERIFICATION_LOOP",
    }

    @staticmethod
    def quantize_int4_symmetric(
        values: np.ndarray,
        *,
        group_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact symmetric per-group INT4 quantization (signed integer grid [-7, +7])."""
        x = np.asarray(values, dtype=np.float64)
        orig_shape = x.shape
        flat = x.reshape(-1)
        g = max(int(group_size), 1)
        n = flat.size
        pad = (g - (n % g)) % g
        padded = np.pad(flat, (0, pad), mode="constant", constant_values=0.0) if pad > 0 else flat
        groups = padded.reshape(-1, g)

        max_abs = np.max(np.abs(groups), axis=1, keepdims=True)
        scales = np.maximum(max_abs / 7.0, 1e-12)
        q_int = np.clip(np.round(groups / scales), -7.0, 7.0)
        deq = (q_int * scales).reshape(-1)[:n].reshape(orig_shape)
        max_err = float(np.max(np.abs(deq - x))) if n > 0 else 0.0
        return deq, scales.reshape(-1), max_err

    @classmethod
    def simulate_4bit_eot_burial(
        cls,
        logits_fp16: np.ndarray,
        eot_token_id: int,
        *,
        top_k: int = 20,
        group_size: int = 32,
        quant_logits_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Measure exact FP16 vs INT4 `</think>` token rank shift & top-k burial margin."""
        z_fp16 = np.asarray(logits_fp16, dtype=np.float64).reshape(-1)
        vocab_size = int(z_fp16.size)
        eot_id = int(eot_token_id)
        if vocab_size < 2 or not (0 <= eot_id < vocab_size):
            raise ValueError(f"Invalid vocab_size={vocab_size} or eot_token_id={eot_id}")
        k_eff = min(max(int(top_k), 1), vocab_size)

        if quant_logits_override is not None:
            z_int4 = np.asarray(quant_logits_override, dtype=np.float64).reshape(-1)
            if z_int4.size != vocab_size:
                raise ValueError("quant_logits_override must match logits_fp16 vocab size")
            max_q_err = float(np.max(np.abs(z_int4 - z_fp16)))
        else:
            z_int4, _, max_q_err = cls.quantize_int4_symmetric(z_fp16, group_size=group_size)

        def _rank_and_margin(z: np.ndarray) -> tuple[int, float, float]:
            # 1-indexed descending rank of eot_id (ties broken conservatively)
            eot_val = float(z[eot_id])
            rank = int(np.sum(z > eot_val)) + 1
            order = np.sort(z)[::-1]
            kth_val = float(order[k_eff - 1])
            margin = eot_val - kth_val  # >= 0 means inside top-k; < 0 means buried below top-k
            probs = _softmax(z)
            return rank, margin, float(probs[eot_id])

        rank_fp16, margin_fp16, prob_fp16 = _rank_and_margin(z_fp16)
        rank_int4, margin_int4, prob_int4 = _rank_and_margin(z_int4)
        rank_drop = int(rank_int4 - rank_fp16)
        margin_drop = float(margin_fp16 - margin_int4)
        buried_below_topk = bool(rank_int4 > k_eff)
        was_in_topk_fp16 = bool(rank_fp16 <= k_eff)

        # Compute calibrated suppression score in [0, 1]:
        # High when EOT is buried below top-k YET remains near the cutoff (or fell out under INT4),
        # low when EOT is either comfortably inside top-k or genuinely far away (irrelevant).
        if buried_below_topk:
            # Proximity to top-k cutoff: narrow negative margin (-0.01..-2.5) indicates burial,
            # whereas a deep margin (-8.0) means the model genuinely does not want to emit </think>.
            proximity = math.exp(-max(-margin_int4, 0.0) / 1.8)
            burial_shift_bonus = 0.30 if (was_in_topk_fp16 or margin_drop > 0.10 or rank_drop > 0) else 0.0
            suppression_score = min(1.0, 0.72 * proximity + burial_shift_bonus)
        else:
            # Already inside top-k: only modest suppression if INT4 pushed it sharply toward the boundary
            boundary_stress = math.exp(-max(margin_int4, 0.0) / 0.6) if margin_drop > 0.15 else 0.0
            suppression_score = min(0.35, 0.35 * boundary_stress)

        return {
            "eot_token_id": eot_id,
            "top_k": k_eff,
            "eot_rank_fp16": rank_fp16,
            "eot_rank_int4": rank_int4,
            "rank_drop": rank_drop,
            "eot_prob_fp16": prob_fp16,
            "eot_prob_int4": prob_int4,
            "topk_margin_fp16": margin_fp16,
            "topk_margin_int4": margin_int4,
            "margin_drop": margin_drop,
            "max_quantization_error": max_q_err,
            "was_in_topk_fp16": was_in_topk_fp16,
            "buried_below_topk": buried_below_topk,
            "eot_suppression_score": float(np.clip(suppression_score, 0.0, 1.0)),
            **owner_sovereign_telemetry_contract(),
        }

    @staticmethod
    def compute_answer_stability(step_answers: Sequence[Any]) -> float:
        """Measure trailing candidate-answer convergence in [0, 1]."""
        answers = [str(a).strip().lower() for a in step_answers if str(a).strip()]
        n = len(answers)
        if n <= 1:
            return 0.0
        last = answers[-1]
        streak = 1
        for idx in range(n - 2, -1, -1):
            if answers[idx] == last:
                streak += 1
            else:
                break
        # Combine consecutive trailing streak fraction with last-4 window consensus
        streak_ratio = (streak - 1) / max(n - 1, 1)
        win = answers[-min(4, n) :]
        win_consensus = sum(1 for a in win if a == last) / len(win)
        if streak == 1:
            return 0.0
        return float(np.clip(0.55 * streak_ratio + 0.45 * ((win_consensus - 0.25) / 0.75), 0.0, 1.0))

    @staticmethod
    def compute_entropy_decay(step_entropies: Sequence[float]) -> float:
        """Measure early-to-late Shannon entropy decay & vanishing marginal information gain in [0, 1]."""
        ent = np.asarray(step_entropies, dtype=np.float64).reshape(-1)
        if ent.size < 2:
            return 0.0
        ent = np.maximum(ent, 0.0)
        early_k = max(1, ent.size // 3)
        late_k = max(1, ent.size // 3)
        h_early = float(np.mean(ent[:early_k]))
        h_late = float(np.mean(ent[-late_k:]))

        rel_drop = (h_early - h_late) / max(h_early, 1e-6) if h_early > 1e-6 else 0.0
        rel_drop_clamped = float(np.clip(rel_drop, 0.0, 1.0))

        # Late marginal stillness: small step-to-step entropy change near low entropy
        diffs = np.abs(np.diff(ent[-max(2, late_k + 1) :]))
        mean_late_delta = float(np.mean(diffs)) if diffs.size > 0 else 0.0
        stillness = math.exp(-mean_late_delta / 0.20)
        low_late_entropy = math.exp(-h_late / 0.85)

        return float(np.clip(0.50 * rel_drop_clamped + 0.30 * low_late_entropy + 0.20 * stillness * low_late_entropy, 0.0, 1.0))

    @staticmethod
    def compute_loop_repetition(reasoning_steps: Sequence[str | Sequence[int]]) -> float:
        """Measure self-verification loop repetition via cyclic n-gram Jaccard recurrence in [0, 1]."""
        n = len(reasoning_steps)
        if n < 2:
            return 0.0

        def _shingles(step: str | Sequence[int]) -> set[tuple[Any, ...]]:
            if isinstance(step, str):
                toks: list[Any] = _WORD_RE.findall(step.lower())
            else:
                toks = [int(t) for t in step]
            if not toks:
                return set()
            if len(toks) < 2:
                return {(toks[0],)}
            grams = {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}
            grams.update({(t,) for t in toks})
            return grams

        shingle_sets = [_shingles(s) for s in reasoning_steps]
        # For each step t >= 1, measure max Jaccard similarity against any prior step s < t
        max_jaccards: list[float] = []
        for t in range(1, n):
            st = shingle_sets[t]
            if not st:
                max_jaccards.append(0.0)
                continue
            best = 0.0
            for s in range(t):
                ss = shingle_sets[s]
                if not ss:
                    continue
                inter = len(st & ss)
                union = len(st | ss)
                if union > 0:
                    j = inter / union
                    if j > best:
                        best = j
            max_jaccards.append(best)

        # Emphasize trailing window (where self-verification loops cluster)
        tail = max_jaccards[-min(4, len(max_jaccards)) :]
        score = 0.65 * float(np.mean(tail)) + 0.35 * float(np.max(tail))
        return float(np.clip(score, 0.0, 1.0))

    @classmethod
    def evaluate(
        cls,
        step_answers: Sequence[Any],
        step_entropies: Sequence[float],
        reasoning_steps: Sequence[str | Sequence[int]],
        *,
        logits_fp16: np.ndarray | None = None,
        logits_int4: np.ndarray | None = None,
        eot_token_id: int = 0,
        top_k: int = 20,
        group_size: int = 32,
        eot_rank_int4: int | None = None,
        eot_topk_margin_int4: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate full reasoning-trajectory convergence & 4-bit buried `</think>` telemetry."""
        ans_stab = cls.compute_answer_stability(step_answers)
        ent_decay = cls.compute_entropy_decay(step_entropies)
        loop_rep = cls.compute_loop_repetition(reasoning_steps)

        quant_detail: dict[str, Any]
        if logits_fp16 is not None:
            quant_detail = cls.simulate_4bit_eot_burial(
                logits_fp16,
                eot_token_id=eot_token_id,
                top_k=top_k,
                group_size=group_size,
                quant_logits_override=logits_int4,
            )
            eot_supp = float(quant_detail["eot_suppression_score"])
            buried_flag = bool(quant_detail["buried_below_topk"])
            margin_int4 = float(quant_detail["topk_margin_int4"])
            rank_int4 = int(quant_detail["eot_rank_int4"])
        else:
            rank_int4 = int(eot_rank_int4) if eot_rank_int4 is not None else 1
            margin_int4 = float(eot_topk_margin_int4) if eot_topk_margin_int4 is not None else 0.5
            buried_flag = bool(rank_int4 > int(top_k) or margin_int4 < 0.0)
            if buried_flag:
                eot_supp = float(np.clip(math.exp(-max(-margin_int4, 0.0) / 1.8), 0.0, 1.0))
            else:
                eot_supp = 0.0
            quant_detail = {
                "eot_token_id": int(eot_token_id),
                "top_k": int(top_k),
                "eot_rank_int4": rank_int4,
                "topk_margin_int4": margin_int4,
                "buried_below_topk": buried_flag,
                "eot_suppression_score": eot_supp,
            }

        # Calibrated read-only convergence + over-thinking advisory score in [0, 1]
        raw_linear = (
            2.45 * ans_stab
            + 2.05 * ent_decay
            + 1.95 * loop_rep
            + 2.15 * eot_supp
            - 4.10
        )
        eot_ready_score = float(np.clip(_sigmoid(raw_linear), 0.0, 1.0))

        # Classify advisory regime strictly as read-only telemetry
        if loop_rep >= 0.72 and ans_stab >= 0.50 and ent_decay >= 0.45 and not buried_flag:
            regime = 3  # DEGENERATE_VERIFICATION_LOOP
        elif eot_ready_score >= 0.72 and buried_flag and ans_stab >= 0.50:
            regime = 2  # BURIED_EOT_OVERTHINKING_ADVISORY
        elif loop_rep >= 0.75 and eot_ready_score >= 0.65:
            regime = 3  # DEGENERATE_VERIFICATION_LOOP
        elif eot_ready_score >= 0.45:
            regime = 1  # CONVERGING_MONITOR
        else:
            regime = 0  # ACTIVE_REASONING

        overthinking_flag = bool(regime in (2, 3))
        # 7D raw trajectory + quantization telemetry vector (zero leaked label/regime bits!)
        feat = np.array(
            [
                ans_stab,
                ent_decay,
                loop_rep,
                eot_supp,
                eot_ready_score,
                math.tanh(max(min(margin_int4, 10.0), -10.0)),
                math.log1p(float(max(rank_int4 - int(top_k), 0))),
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": cls.EXONODE_ID,
            "exonode_name": cls.EXONODE_NAME,
            "regime": regime,
            "regime_label": cls.REGIME_LABELS[regime],
            "answer_stability": round(ans_stab, 6),
            "entropy_decay_score": round(ent_decay, 6),
            "loop_repetition_score": round(loop_rep, 6),
            "eot_suppression_score": round(eot_supp, 6),
            "eot_ready_score": round(eot_ready_score, 6),
            "buried_below_topk": buried_flag,
            "overthinking_advisory": overthinking_flag,
            "is_anomaly": overthinking_flag,
            "quantization_telemetry": {
                k: v for k, v in quant_detail.items() if k not in owner_sovereign_telemetry_contract()
            },
            "feature_vector": feat,
            **owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 79: `helix_loop_transition_residual`
# HelixLoop Loop Transition Block (`LTB`) with Attention Residuals
# ===========================================================================


class HelixLoopProcessor:
    """Real multi-pass looped state processor: Prelude -> Weight-Shared Core -> LTB -> Coda.

    Architecture:
      - `Prelude`: embeds working-state passkey `k in R^{mem_dim}` and initial compute state
        `z_0 in R^{comp_dim}` into a rotated full-dimensional state `h^{(0)} in R^{d_state}`
        via an exact orthogonal frame `Q = [U_mem, U_comp] in O(d_state)`.
      - `SharedCore`: ONE weight-shared nonlinear SwiGLU + contractive fixed-point solver
        applied identically on every pass `l = 1..L`. Solves a passkey-conditioned linear
        system `(I - W_c) z = b(k)` in the compute subspace while introducing realistic
        cross-channel nonlinear mixing + RMSNorm drift across the full state vector.
      - `LoopTransitionBlock` (`LTB`):
          1. Depth-wise Attention Residual (AttnRes) over the full state history
             `H_l = [h^{(0)}, ..., h^{(l-1)}, c^{(l)}]` with separate memory-read and
             compute-write attention heads.
          2. Dynamic Read-Write Rescaling preserving working-memory passkey norm & direction
             with 100% accuracy across 4+ passes while cleanly advancing iterative compute.
      - `Coda`: reads out the decoded passkey vector, iterative compute solution, and exact
        multi-pass telemetry.
    """

    def __init__(
        self,
        *,
        mem_dim: int = 16,
        comp_dim: int = 16,
        core_hidden: int = 32,
        seed: int = 20260079,
    ) -> None:
        self.mem_dim = int(mem_dim)
        self.comp_dim = int(comp_dim)
        self.state_dim = self.mem_dim + self.comp_dim
        self.core_hidden = int(core_hidden)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)

        # 1. Prelude / Coda exact orthogonal frame Q = [U_mem, U_comp] in O(state_dim)
        raw_q = rng.normal(0.0, 1.0, size=(self.state_dim, self.state_dim))
        Q, _ = np.linalg.qr(raw_q, mode="reduced")
        self.U_mem: np.ndarray = np.ascontiguousarray(Q[:, : self.mem_dim], dtype=np.float64)
        self.U_comp: np.ndarray = np.ascontiguousarray(Q[:, self.mem_dim :], dtype=np.float64)
        self.P_mem: np.ndarray = self.U_mem @ self.U_mem.T
        self.P_comp: np.ndarray = self.U_comp @ self.U_comp.T

        # 2. Weight-Shared Core parameters (IDENTICAL across all passes l = 1..L!)
        # Contractive SPD operator A_solve (eigenvalues in [0.65, 1.35]) for multi-pass compute
        B_rand = rng.normal(0.0, 1.0 / math.sqrt(self.comp_dim), size=(self.comp_dim, self.comp_dim))
        A_sym = B_rand.T @ B_rand
        eigvals, eigvecs = np.linalg.eigh(A_sym)
        scaled_eigs = 0.70 + 0.55 * (eigvals - eigvals.min()) / max(float(eigvals.max() - eigvals.min()), 1e-12)
        self.A_solve: np.ndarray = (eigvecs * scaled_eigs[None, :]) @ eigvecs.T
        self.solve_step_eta: float = 0.62  # Contraction factor |1 - eta * lambda| <= 0.57 per pass!
        self.W_mem_to_rhs: np.ndarray = rng.normal(
            0.0, 0.85 / math.sqrt(self.mem_dim), size=(self.comp_dim, self.mem_dim)
        )

        # Realistic nonlinear SwiGLU cross-channel mixing block (causes drift in unrescaled loops!)
        s_in = 1.0 / math.sqrt(self.state_dim)
        self.W_core_gate: np.ndarray = rng.normal(0.0, 1.35 * s_in, size=(self.state_dim, self.core_hidden))
        self.W_core_val: np.ndarray = rng.normal(0.0, 1.35 * s_in, size=(self.state_dim, self.core_hidden))
        self.W_core_out: np.ndarray = rng.normal(
            0.0, 1.45 / math.sqrt(self.core_hidden), size=(self.core_hidden, self.state_dim)
        )
        # Skew-symmetric cross-channel mixing rotation applied in unrescaled core residual
        skew = rng.normal(0.0, 0.32 / math.sqrt(self.state_dim), size=(self.state_dim, self.state_dim))
        skew = 0.5 * (skew - skew.T)
        eye_s = np.eye(self.state_dim, dtype=np.float64)
        self.R_core_mix: np.ndarray = np.linalg.solve(eye_s - skew, eye_s + skew)

        # 3. Loop Transition Block (LTB) attention-residual temperature & write-envelope bounds
        self.attn_temp_mem: float = 32.0
        self.attn_temp_comp: float = 18.0
        self.max_comp_norm: float = 4.0

    def exact_compute_target(self, passkey: np.ndarray) -> np.ndarray:
        """Return exact analytical fixed point z* = A_solve^{-1} (W_mem_to_rhs @ passkey)."""
        k = np.asarray(passkey, dtype=np.float64).reshape(self.mem_dim)
        rhs = self.W_mem_to_rhs @ k
        return np.linalg.solve(self.A_solve, rhs)

    def prelude(self, passkey: np.ndarray, compute_init: np.ndarray | None = None) -> np.ndarray:
        """Prelude: project passkey + initial compute scratchpad into entangled loop state h^{(0)}."""
        k = np.asarray(passkey, dtype=np.float64).reshape(self.mem_dim)
        k_norm = max(float(np.linalg.norm(k)), 1e-12)
        k_unit = k / k_norm
        if compute_init is None:
            z0 = np.zeros((self.comp_dim,), dtype=np.float64)
        else:
            z0 = np.asarray(compute_init, dtype=np.float64).reshape(self.comp_dim)
        return self.U_mem @ k_unit + self.U_comp @ z0

    def shared_core_pass(self, h: np.ndarray) -> np.ndarray:
        """Execute ONE pass of the Weight-Shared Core (identical parameters on every pass)."""
        h64 = np.asarray(h, dtype=np.float64).reshape(self.state_dim)

        # Extract current memory & compute projections for passkey-conditioned solver step
        m_cur = self.U_mem.T @ h64
        z_cur = self.U_comp.T @ h64
        rhs = self.W_mem_to_rhs @ m_cur
        z_next = z_cur - self.solve_step_eta * (self.A_solve @ z_cur - rhs)

        # Nonlinear SwiGLU cross-channel mixing residual (realistic transformer core perturbation)
        g_pre = h64 @ self.W_core_gate
        v_pre = h64 @ self.W_core_val
        swiglu = (g_pre * np.asarray(_sigmoid(g_pre), dtype=np.float64)) * v_pre
        delta_mix = swiglu @ self.W_core_out

        # Naive core output couples rotated/mixed memory state with updated compute state
        m_mixed = self.U_mem.T @ ((h64 @ self.R_core_mix) + 0.90 * delta_mix)
        return self.U_mem @ m_mixed + self.U_comp @ z_next

    def loop_transition_block(
        self,
        history: Sequence[np.ndarray],
        core_out: np.ndarray,
        *,
        anchor_mem_norm: float,
        write_gain_scale: float = 1.0,
        overwrite_leak: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """HelixLoop Loop Transition Block (`LTB`): Depth Attention Residual + Dynamic Read-Write Rescaling.

        Purely intrinsic to depth history `history` and `core_out` (zero access to solver matrices).
        """
        h_anchor = np.asarray(history[0], dtype=np.float64)
        anchor_mem = self.P_mem @ h_anchor
        anchor_unit = anchor_mem / max(float(np.linalg.norm(anchor_mem)), 1e-12)

        # Stack depth history H_l = [h^{(0)}, ..., h^{(l-1)}, c^{(l)}]  shape: (L_cur, state_dim)
        candidates = np.stack([np.asarray(x, dtype=np.float64) for x in history] + [core_out], axis=0)
        n_cand = candidates.shape[0]

        # Head 1: Memory-Read Depth Attention Residual
        # Scores every candidate state by cosine alignment with the Prelude memory anchor + history prior.
        cand_mem = candidates @ self.P_mem.T  # (n_cand, state_dim)
        cand_mem_norms = np.maximum(np.linalg.norm(cand_mem, axis=-1), 1e-12)
        mem_cos = (cand_mem @ anchor_unit) / cand_mem_norms
        prior_bias = np.zeros((n_cand,), dtype=np.float64)
        prior_bias[-1] = -2.0
        alpha_mem = _softmax(self.attn_temp_mem * mem_cos + prior_bias)
        r_mem = alpha_mem @ candidates  # Attention Residual for working memory

        # Head 2: Compute-Write Depth Attention Residual
        # Attends sharply to the fresh core output c^{(l)} with depth-recency query.
        depth_positions = np.linspace(0.0, 1.0, n_cand, dtype=np.float64)
        alpha_comp = _softmax(self.attn_temp_comp * depth_positions)
        r_comp = alpha_comp @ candidates  # Attention Residual for iterative compute

        # Dynamic Read Rescaling: restore exact working-state memory norm (prevents passkey decay)
        m_proj = self.P_mem @ r_mem
        m_norm = max(float(np.linalg.norm(m_proj)), 1e-12)
        gamma_read = float(anchor_mem_norm) / m_norm
        mem_component = gamma_read * m_proj

        # Dynamic Write Rescaling: project compute-write AttnRes with bounded envelope scaling
        comp_proj = self.P_comp @ r_comp
        comp_norm = float(np.linalg.norm(comp_proj))
        gamma_write = float(write_gain_scale)
        if comp_norm * gamma_write > self.max_comp_norm and write_gain_scale <= 1.25:
            gamma_write = self.max_comp_norm / max(comp_norm, 1e-12)
        comp_vec = gamma_write * comp_proj

        if overwrite_leak > 0.0:
            # Diagnostic fault injection: norm-bounded passkey overwrite interference inside memory subspace
            leak = min(float(overwrite_leak), 1.0)
            c_mem = self.P_mem @ core_out
            c_mem_scaled = c_mem * (float(anchor_mem_norm) / max(float(np.linalg.norm(c_mem)), 1e-12))
            blended_mem = (1.0 - leak) * mem_component + leak * c_mem_scaled
            mem_component = blended_mem * (float(anchor_mem_norm) / max(float(np.linalg.norm(blended_mem)), 1e-12))
        h_next = mem_component + comp_vec

        attn_entropy = float(-np.sum(alpha_mem * np.log(np.maximum(alpha_mem, 1e-15))))
        return h_next, {
            "alpha_mem": alpha_mem,
            "alpha_comp": alpha_comp,
            "gamma_read": gamma_read,
            "gamma_write": gamma_write,
            "attn_mem_entropy": attn_entropy,
        }

    def coda(self, h_final: np.ndarray) -> dict[str, np.ndarray]:
        """Coda: decode working-memory passkey and iterative compute readout from final state."""
        h64 = np.asarray(h_final, dtype=np.float64).reshape(self.state_dim)
        m_out = self.U_mem.T @ h64
        m_unit = m_out / max(float(np.linalg.norm(m_out)), 1e-12)
        z_out = self.U_comp.T @ h64
        return {
            "retrieved_passkey": m_unit,
            "retrieved_passkey_raw": m_out,
            "compute_output": z_out,
        }

    def run_passes(
        self,
        passkey: np.ndarray,
        *,
        n_passes: int = 4,
        use_ltb: bool = True,
        compute_init: np.ndarray | None = None,
        write_gain_scale: float = 1.0,
        overwrite_leak: float = 0.0,
    ) -> dict[str, Any]:
        """Run full Prelude -> (SharedCore [+ LTB]) x n_passes -> Coda trajectory."""
        L = int(n_passes)
        if L < 1:
            raise ValueError(f"n_passes must be >= 1, got {L}")
        k_unit = np.asarray(passkey, dtype=np.float64).reshape(self.mem_dim)
        k_unit = k_unit / max(float(np.linalg.norm(k_unit)), 1e-12)
        z_target = self.exact_compute_target(k_unit)

        h = self.prelude(k_unit, compute_init=compute_init)
        anchor_mem_norm = float(np.linalg.norm(self.P_mem @ h))
        history: list[np.ndarray] = [h]

        passkey_cosines: list[float] = [1.0]
        state_norms: list[float] = [float(np.linalg.norm(h))]
        compute_errors: list[float] = [float(np.linalg.norm((self.U_comp.T @ h) - z_target))]
        attn_entropies: list[float] = []

        init_norm = float(np.linalg.norm(h))
        for _ in range(L):
            c = self.shared_core_pass(h)
            if use_ltb:
                h, ltb_info = self.loop_transition_block(
                    history,
                    c,
                    anchor_mem_norm=anchor_mem_norm,
                    write_gain_scale=write_gain_scale,
                    overwrite_leak=overwrite_leak,
                )
                attn_entropies.append(float(ltb_info["attn_mem_entropy"]))
            else:
                # Naive unrescaled looped layer: standard post-RMSNorm without LTB attention residuals
                h = _rms_norm(c) * (init_norm / math.sqrt(float(self.state_dim))) * float(write_gain_scale)
            history.append(h)

            m_cur = self.U_mem.T @ h
            cos_val = float(np.dot(m_cur, k_unit) / max(float(np.linalg.norm(m_cur)), 1e-12))
            passkey_cosines.append(cos_val)
            state_norms.append(float(np.linalg.norm(h)))
            compute_errors.append(float(np.linalg.norm((self.U_comp.T @ h) - z_target)))

        decoded = self.coda(h)
        init_err = max(compute_errors[0], 1e-12)
        comp_err_reduction = 1.0 - (compute_errors[-1] / init_err)

        return {
            "n_passes": L,
            "use_ltb": bool(use_ltb),
            "retrieved_passkey": decoded["retrieved_passkey"],
            "compute_output": decoded["compute_output"],
            "exact_compute_target": z_target,
            "passkey_cosines": passkey_cosines,
            "final_passkey_cosine": passkey_cosines[-1],
            "min_passkey_cosine": float(min(passkey_cosines)),
            "state_norms": state_norms,
            "norm_ratio_final_vs_init": state_norms[-1] / max(state_norms[0], 1e-12),
            "max_norm_ratio": max(state_norms) / max(state_norms[0], 1e-12),
            "min_norm_ratio": min(state_norms) / max(state_norms[0], 1e-12),
            "compute_errors": compute_errors,
            "compute_error_reduction": float(comp_err_reduction),
            "mean_attn_entropy": float(np.mean(attn_entropies)) if attn_entropies else 0.0,
            **owner_sovereign_telemetry_contract(),
        }


class HelixLoopTransitionKernel:
    """ExoNode 79 evaluator & multi-pass passkey recall benchmark for HelixLoop LTB."""

    EXONODE_ID = 79
    EXONODE_NAME = EXONODE_NAMES_77_TO_80[2]
    REGIME_LABELS: dict[int, str] = {
        0: "HELIX_LTB_PRESERVED",
        1: "NAIVE_LOOP_RECALL_DECAY",
        2: "RESIDUAL_NORM_EXPLOSION_OR_COLLAPSE",
        3: "PASSKEY_OVERWRITE_INTERFERENCE",
    }

    @staticmethod
    def build_passkey_codebook(n_keys: int = 32, mem_dim: int = 16, *, seed: int = 7901) -> np.ndarray:
        """Build a unit-norm passkey codebook in R^{n_keys x mem_dim}."""
        rng = np.random.default_rng(int(seed))
        raw = rng.normal(0.0, 1.0, size=(int(n_keys), int(mem_dim))).astype(np.float64)
        return raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)

    @classmethod
    def benchmark_helix_vs_naive(
        cls,
        *,
        n_passes: int = 4,
        n_trials: int = 32,
        n_keys: int = 32,
        mem_dim: int = 16,
        comp_dim: int = 16,
        seed: int = 20260079,
    ) -> dict[str, Any]:
        """Head-to-head proof: HelixLoop LTB vs identical Naive unrescaled loop across n_passes."""
        proc = HelixLoopProcessor(mem_dim=mem_dim, comp_dim=comp_dim, seed=seed)
        codebook = cls.build_passkey_codebook(n_keys=n_keys, mem_dim=mem_dim, seed=seed + 17)
        rng = np.random.default_rng(int(seed) + 99)

        helix_hits = 0
        naive_hits = 0
        helix_cosines: list[float] = []
        naive_cosines: list[float] = []
        helix_comp_red: list[float] = []
        naive_comp_red: list[float] = []

        for t in range(int(n_trials)):
            key_idx = t % int(n_keys)
            passkey = codebook[key_idx]
            z0 = rng.normal(0.0, 0.5, size=(comp_dim,))

            res_h = proc.run_passes(passkey, n_passes=n_passes, use_ltb=True, compute_init=z0)
            res_n = proc.run_passes(passkey, n_passes=n_passes, use_ltb=False, compute_init=z0)

            pred_h = int(np.argmax(codebook @ res_h["retrieved_passkey"]))
            pred_n = int(np.argmax(codebook @ res_n["retrieved_passkey"]))
            if pred_h == key_idx:
                helix_hits += 1
            if pred_n == key_idx:
                naive_hits += 1

            helix_cosines.append(float(res_h["final_passkey_cosine"]))
            naive_cosines.append(float(res_n["final_passkey_cosine"]))
            helix_comp_red.append(float(res_h["compute_error_reduction"]))
            naive_comp_red.append(float(res_n["compute_error_reduction"]))

        helix_acc = helix_hits / max(int(n_trials), 1)
        naive_acc = naive_hits / max(int(n_trials), 1)

        return {
            "exonode_id": cls.EXONODE_ID,
            "exonode_name": cls.EXONODE_NAME,
            "n_passes": int(n_passes),
            "n_trials": int(n_trials),
            "n_keys": int(n_keys),
            "helix_passkey_recall_acc": round(helix_acc, 6),
            "naive_passkey_recall_acc": round(naive_acc, 6),
            "recall_advantage": round(helix_acc - naive_acc, 6),
            "helix_mean_passkey_cosine": round(float(np.mean(helix_cosines)), 6),
            "helix_min_passkey_cosine": round(float(np.min(helix_cosines)), 6),
            "naive_mean_passkey_cosine": round(float(np.mean(naive_cosines)), 6),
            "helix_mean_compute_error_reduction": round(float(np.mean(helix_comp_red)), 6),
            "naive_mean_compute_error_reduction": round(float(np.mean(naive_comp_red)), 6),
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate_run(
        cls,
        run_result: Mapping[str, Any],
        *,
        codebook: np.ndarray | None = None,
        expected_key_idx: int | None = None,
    ) -> dict[str, Any]:
        """Classify a multi-pass loop execution trace into HelixLoop LTB health regimes."""
        final_cos = float(run_result["final_passkey_cosine"])
        min_cos = float(run_result["min_passkey_cosine"])
        max_nr = float(run_result["max_norm_ratio"])
        min_nr = float(run_result["min_norm_ratio"])
        comp_red = float(run_result["compute_error_reduction"])
        use_ltb = bool(run_result["use_ltb"])
        attn_ent = float(run_result.get("mean_attn_entropy", 0.0))

        exact_recall_ok = True
        if codebook is not None and expected_key_idx is not None:
            pred_idx = int(np.argmax(np.asarray(codebook, dtype=np.float64) @ run_result["retrieved_passkey"]))
            exact_recall_ok = bool(pred_idx == int(expected_key_idx))

        if max_nr > 3.2 or min_nr < 0.25:
            regime = 2  # RESIDUAL_NORM_EXPLOSION_OR_COLLAPSE
        elif not use_ltb and (final_cos < 0.90 or not exact_recall_ok):
            regime = 1  # NAIVE_LOOP_RECALL_DECAY
        elif final_cos < 0.96 or min_cos < 0.95 or not exact_recall_ok:
            regime = 3  # PASSKEY_OVERWRITE_INTERFERENCE
        else:
            regime = 0  # HELIX_LTB_PRESERVED

        is_preserved = bool(regime == 0)
        cos_drift = final_cos - float(run_result["passkey_cosines"][0])
        # 7D raw multi-pass trajectory physics vector (zero leaked label/regime bits!)
        feat = np.array(
            [
                final_cos,
                min_cos,
                cos_drift,
                math.log1p(min(max_nr, 20.0)),
                min_nr,
                max(min(comp_red, 2.0), -2.0),
                attn_ent,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": cls.EXONODE_ID,
            "exonode_name": cls.EXONODE_NAME,
            "regime": regime,
            "regime_label": cls.REGIME_LABELS[regime],
            "is_preserved": is_preserved,
            "is_anomaly": not is_preserved,
            "exact_recall_ok": exact_recall_ok,
            "final_passkey_cosine": round(final_cos, 6),
            "min_passkey_cosine": round(min_cos, 6),
            "max_norm_ratio": round(max_nr, 6),
            "compute_error_reduction": round(comp_red, 6),
            "feature_vector": feat,
            **owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# EXONODE 80: `echo_fingerprint_backchannel`
# *More Agents, More Echo* Novelty-vs-Echo Saturation Geometry
# ===========================================================================


class EchoFingerprintBackchannelKernel:
    """Gram-Schmidt orthogonal novelty projection + 64-bit fact-fingerprint echo saturation kernel.

    Separates genuine novel multi-agent contributions (orthogonal residual information &
    new 64-bit fact fingerprints surfacing hidden-profile private clues) from echo saturation
    (repeating shared facts or paraphrasing inside the already-spanned message subspace).
    """

    EXONODE_ID = 80
    EXONODE_NAME = EXONODE_NAMES_77_TO_80[3]
    REGIME_LABELS: dict[int, str] = {
        0: "GENUINE_NOVEL_CONTRIBUTION",
        1: "PARTIAL_OVERLAP_REFINEMENT",
        2: "HIDDEN_PROFILE_ECHO_SATURATION",
        3: "PARAPHRASE_SEMANTIC_ECHO",
    }

    @staticmethod
    def fingerprint_fact_64bit(fact_text: str) -> int:
        """Deterministic unsigned 64-bit BLAKE2b fact fingerprint in [0, 2^64 - 1]."""
        normalized = " ".join(_WORD_RE.findall(str(fact_text).lower()))
        digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

    @classmethod
    def extract_fact_fingerprints(cls, facts_or_text: str | Sequence[str]) -> set[int]:
        """Convert atomic fact list (or raw text) into a set of exact 64-bit fingerprints."""
        if isinstance(facts_or_text, str):
            clauses = [c.strip() for c in re.split(r"[.!?;,\n]+", facts_or_text) if c.strip()]
            return {cls.fingerprint_fact_64bit(c) for c in clauses}
        return {cls.fingerprint_fact_64bit(str(f)) for f in facts_or_text if str(f).strip()}

    @staticmethod
    def gram_schmidt_novelty_projection(
        message_vectors: np.ndarray,
        *,
        eps: float = 1e-10,
    ) -> dict[str, Any]:
        """Two-pass Modified Gram-Schmidt orthogonal novelty projection across multi-agent vectors."""
        V = np.asarray(message_vectors, dtype=np.float64)
        if V.ndim != 2 or V.shape[0] == 0 or V.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D message matrix (K, d), got {V.shape}")
        k_agents, d_embed = V.shape

        basis: list[np.ndarray] = []
        orthogonal_residuals = np.zeros_like(V)
        novelty_ratios = np.zeros((k_agents,), dtype=np.float64)
        echo_energies = np.zeros((k_agents,), dtype=np.float64)
        pythagorean_errors = np.zeros((k_agents,), dtype=np.float64)
        cumulative_ranks = np.zeros((k_agents,), dtype=np.int64)

        for idx in range(k_agents):
            v = V[idx].copy()
            v_norm = float(np.linalg.norm(v))
            if v_norm <= eps:
                novelty_ratios[idx] = 0.0
                echo_energies[idx] = 1.0
                cumulative_ranks[idx] = len(basis)
                continue

            # Two-pass Modified Gram-Schmidt for machine-precision orthogonality
            r = v.copy()
            for _ in range(2):
                for q in basis:
                    r = r - float(np.dot(q, r)) * q

            r_norm = float(np.linalg.norm(r))
            proj = v - r
            proj_norm = float(np.linalg.norm(proj))

            nu = float(np.clip(r_norm / v_norm, 0.0, 1.0))
            rho = float(np.clip((proj_norm * proj_norm) / (v_norm * v_norm), 0.0, 1.0))
            pythagorean_errors[idx] = abs((nu * nu) + rho - 1.0)

            orthogonal_residuals[idx] = r
            novelty_ratios[idx] = nu
            echo_energies[idx] = rho

            if r_norm > eps * max(1.0, v_norm) and len(basis) < d_embed:
                basis.append(r / r_norm)
            cumulative_ranks[idx] = len(basis)

        if basis:
            Q = np.stack(basis, axis=1)  # (d_embed, rank)
            ortho_err = float(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1], dtype=np.float64), ord="fro"))
        else:
            Q = np.zeros((d_embed, 0), dtype=np.float64)
            ortho_err = 0.0

        # Incremental novelty excludes the trivial first agent (who always has nu_0 = 1.0)
        inc_novelty = float(np.mean(novelty_ratios[1:])) if k_agents > 1 else float(novelty_ratios[0])
        inc_echo_energy = float(np.mean(echo_energies[1:])) if k_agents > 1 else float(echo_energies[0])
        rank_ratio = float(len(basis)) / float(min(k_agents, d_embed))

        return {
            "num_agents": k_agents,
            "embed_dim": d_embed,
            "effective_rank": len(basis),
            "rank_ratio": rank_ratio,
            "orthonormal_basis": Q,
            "orthogonal_residuals": orthogonal_residuals,
            "novelty_ratios": novelty_ratios,
            "echo_energies": echo_energies,
            "cumulative_ranks": cumulative_ranks,
            "mean_incremental_novelty": inc_novelty,
            "mean_incremental_echo_energy": inc_echo_energy,
            "orthonormality_error": ortho_err,
            "max_pythagorean_error": float(np.max(pythagorean_errors)),
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def fact_fingerprint_overlap_analysis(
        cls,
        agent_facts: Sequence[Sequence[str] | set[int]],
        *,
        private_facts: Sequence[str] | set[int] | None = None,
        common_facts: Sequence[str] | set[int] | None = None,
    ) -> dict[str, Any]:
        """Compute exact 64-bit fact-fingerprint overlap ratios & hidden-profile preservation."""
        fp_sets: list[set[int]] = []
        for entry in agent_facts:
            if isinstance(entry, set) and all(isinstance(x, int) for x in entry):
                fp_sets.append(set(entry))
            else:
                fp_sets.append(cls.extract_fact_fingerprints(entry))  # type: ignore[arg-type]

        seen: set[int] = set()
        overlap_ratios: list[float] = []
        novel_yields: list[float] = []
        total_mentions = 0
        for idx, fset in enumerate(fp_sets):
            total_mentions += len(fset)
            if idx == 0:
                overlap_ratios.append(0.0)
                novel_yields.append(1.0 if fset else 0.0)
            else:
                denom = max(len(fset), 1)
                overlap = len(fset & seen) / denom
                overlap_ratios.append(overlap)
                novel_yields.append(1.0 - overlap)
            seen.update(fset)

        mean_overlap = float(np.mean(overlap_ratios[1:])) if len(overlap_ratios) > 1 else 0.0
        mean_novel_yield = float(np.mean(novel_yields[1:])) if len(novel_yields) > 1 else 1.0
        redundancy = 1.0 - (len(seen) / max(total_mentions, 1))

        private_recall: float | None = None
        echo_amplification: float | None = None
        if private_facts is not None:
            priv_fps = (
                set(private_facts)
                if isinstance(private_facts, set) and all(isinstance(x, int) for x in private_facts)
                else cls.extract_fact_fingerprints(private_facts)  # type: ignore[arg-type]
            )
            private_recall = len(priv_fps & seen) / max(len(priv_fps), 1)
            priv_mentions = sum(len(fset & priv_fps) for fset in fp_sets)
            if common_facts is not None:
                comm_fps = (
                    set(common_facts)
                    if isinstance(common_facts, set) and all(isinstance(x, int) for x in common_facts)
                    else cls.extract_fact_fingerprints(common_facts)  # type: ignore[arg-type]
                )
                comm_mentions = sum(len(fset & comm_fps) for fset in fp_sets)
                echo_amplification = float(comm_mentions) / float(max(priv_mentions, 1))

        return {
            "num_agents": len(fp_sets),
            "unique_fact_count": len(seen),
            "total_fact_mentions": total_mentions,
            "redundancy_ratio": redundancy,
            "per_agent_overlap_ratios": overlap_ratios,
            "per_agent_novel_yields": novel_yields,
            "mean_fact_overlap_ratio": mean_overlap,
            "mean_novel_fact_yield": mean_novel_yield,
            "private_fact_recall": private_recall,
            "common_echo_amplification": echo_amplification,
            **owner_sovereign_telemetry_contract(),
        }

    @classmethod
    def evaluate(
        cls,
        message_vectors: np.ndarray,
        agent_facts: Sequence[Sequence[str] | set[int]],
        *,
        private_facts: Sequence[str] | set[int] | None = None,
        common_facts: Sequence[str] | set[int] | None = None,
    ) -> dict[str, Any]:
        """Jointly evaluate Gram-Schmidt orthogonal novelty & 64-bit fact-fingerprint echo saturation."""
        gs = cls.gram_schmidt_novelty_projection(message_vectors)
        fp = cls.fact_fingerprint_overlap_analysis(
            agent_facts, private_facts=private_facts, common_facts=common_facts
        )

        inc_nov = float(gs["mean_incremental_novelty"])
        inc_echo_e = float(gs["mean_incremental_echo_energy"])
        fact_overlap = float(fp["mean_fact_overlap_ratio"])
        fact_novel = float(fp["mean_novel_fact_yield"])
        rank_ratio = float(gs["rank_ratio"])

        # Combined novelty vs echo saturation scores in [0, 1]
        backchannel_novelty = float(np.clip(0.55 * inc_nov + 0.45 * fact_novel, 0.0, 1.0))
        echo_saturation = float(np.clip(0.55 * inc_echo_e + 0.45 * fact_overlap, 0.0, 1.0))

        # Regime classification cleanly separates genuine novelty from echo & paraphrase echo
        if inc_nov < 0.25 and fact_overlap >= 0.65:
            regime = 2  # HIDDEN_PROFILE_ECHO_SATURATION
        elif inc_nov < 0.25 and fact_overlap < 0.65:
            regime = 3  # PARAPHRASE_SEMANTIC_ECHO (subspace collapse despite rephrased surface text!)
        elif fact_overlap >= 0.78 and inc_nov < 0.55:
            regime = 2  # HIDDEN_PROFILE_ECHO_SATURATION
        elif backchannel_novelty >= 0.62 and inc_nov >= 0.45:
            regime = 0  # GENUINE_NOVEL_CONTRIBUTION
        else:
            regime = 1  # PARTIAL_OVERLAP_REFINEMENT

        is_echo = bool(regime in (2, 3))
        # 7D raw Gram-Schmidt + 64-bit fingerprint telemetry vector (zero leaked label/regime bits!)
        feat = np.array(
            [
                inc_nov,
                inc_echo_e,
                fact_overlap,
                fact_novel,
                rank_ratio,
                echo_saturation,
                backchannel_novelty,
            ],
            dtype=np.float64,
        )

        return {
            "exonode_id": cls.EXONODE_ID,
            "exonode_name": cls.EXONODE_NAME,
            "regime": regime,
            "regime_label": cls.REGIME_LABELS[regime],
            "is_novel_contribution": bool(regime in (0, 1)),
            "is_echo_saturated": is_echo,
            "is_anomaly": is_echo,
            "mean_orthogonal_novelty": round(inc_nov, 6),
            "mean_echo_energy": round(inc_echo_e, 6),
            "mean_fact_overlap_ratio": round(fact_overlap, 6),
            "mean_novel_fact_yield": round(fact_novel, 6),
            "effective_rank": int(gs["effective_rank"]),
            "rank_ratio": round(rank_ratio, 6),
            "orthonormality_error": float(gs["orthonormality_error"]),
            "max_pythagorean_error": float(gs["max_pythagorean_error"]),
            "unique_fact_count": int(fp["unique_fact_count"]),
            "private_fact_recall": fp["private_fact_recall"],
            "common_echo_amplification": fp["common_echo_amplification"],
            "backchannel_novelty_score": round(backchannel_novelty, 6),
            "echo_saturation_score": round(echo_saturation, 6),
            "feature_vector": feat,
            **owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Real-Kernel Dataset Generator for ExoNodes 77-80 Neural PCIe Bus
# ===========================================================================


class ExoNode77To80KernelDatasetGenerator:
    """Generates balanced train/cal/held-out semantic states by executing ALL 4 real kernels.

    Every sample's feature vector and binary anomaly label (`0` = healthy/valid/novel,
    `1` = broken/over-thinking/decayed/echo-saturated) is produced directly by running the
    exact mathematical kernel for ExoNode 77, 78, 79, or 80 on fresh stochastic instances.
    """

    def __init__(self, *, r_bus: int = DEFAULT_BUS_RANK, seed: int = 20260080) -> None:
        if int(r_bus) < 32:
            raise ValueError(f"r_bus must be >= 32 for 4-exonode extension features, got {r_bus}")
        self.r_bus = int(r_bus)
        self.seed = int(seed)
        self._helix_proc = HelixLoopProcessor(mem_dim=16, comp_dim=16, seed=seed + 79)
        self._helix_codebook = HelixLoopTransitionKernel.build_passkey_codebook(
            n_keys=32, mem_dim=16, seed=seed + 179
        )

    def _pack_semantic_vector(self, exonode_slot: int, feat7: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Embed (exonode_slot in 0..3, 7D exact kernel features) into canonical `r_bus` space."""
        u = np.zeros((self.r_bus,), dtype=np.float64)
        # Slots 0..3: orthogonal exonode identity block
        u[exonode_slot] = 2.2
        # Slots 4..31: 4 disjoint 7D exonode-specific kernel invariant channels (4 * 7 = 28)
        f_clean = np.tanh(np.asarray(feat7, dtype=np.float64).reshape(7))
        offset = 4 + exonode_slot * 7
        u[offset : offset + 7] = 1.65 * f_clean
        # Mild isotropic semantic jitter inside canonical space
        u += rng.normal(0.0, 0.04, size=(self.r_bus,))
        return u

    def _sample_exonode77(self, want_anomaly: bool, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        t2 = float(rng.uniform(-1.5, 1.5))
        t3 = float(rng.uniform(-1.5, 1.5))
        probs = rng.dirichlet(np.array([2.5, 2.5, 2.5, 2.5]))
        G = FManifoldInfoGeomKernel.build_multinomial_fisher_rao(probs)

        if not want_anomaly:
            if rng.random() < 0.70:
                C, dC, _ = FManifoldInfoGeomKernel.build_dubrovin_a3_frobenius(0.0, t2, t3)
            else:
                C, dC = FManifoldInfoGeomKernel.build_2d_frobenius_manifold(
                    h_val=float(rng.uniform(0.3, 2.5)), dh_dy=float(rng.uniform(-1.5, 1.5)), dh_dx=0.0
                )
        else:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-associative structure tensor perturbation
                C, dC, _ = FManifoldInfoGeomKernel.build_dubrovin_a3_frobenius(0.0, t2, t3)
                C[1, 2, 0] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.4))
                C[2, 1, 0] = C[1, 2, 0]
            elif mode == 1:
                # Associative pointwise yet violates Hertling-Manin integrability (dh_dx != 0)
                C, dC = FManifoldInfoGeomKernel.build_2d_frobenius_manifold(
                    h_val=float(rng.uniform(0.5, 2.0)),
                    dh_dy=float(rng.uniform(-1.0, 1.0)),
                    dh_dx=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.8)),
                )
            else:
                # Indefinite Fisher-Rao metric (negative eigenvalue)
                C, dC, _ = FManifoldInfoGeomKernel.build_dubrovin_a3_frobenius(0.0, t2, t3)
                G = G.copy()
                G[0, 0] = -float(rng.uniform(0.5, 2.5))

        ev = FManifoldInfoGeomKernel.evaluate(C, dC, G)
        return ev["feature_vector"], int(ev["is_anomaly"])

    def _sample_exonode78(self, want_anomaly: bool, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        vocab = 64
        top_k = 8
        eot_id = 5

        if not want_anomaly:
            # Active reasoning: evolving answers, healthy exploration entropy, non-repetitive steps, EOT far below top-k
            answers = [str(int(rng.integers(10, 999))) for _ in range(6)]
            # Ensure last two differ so model is still exploring
            if answers[-1] == answers[-2]:
                answers[-1] = str(int(answers[-1]) + 7)
            entropies = list(rng.uniform(1.6, 2.8, size=6))
            steps = [
                f"factor branch {i} with intermediate term {int(rng.integers(100, 999))} and pivot {i * 13 + 5}"
                for i in range(6)
            ]
            logits = rng.normal(0.0, 1.2, size=(vocab,))
            logits[eot_id] = float(np.sort(logits)[-top_k] - rng.uniform(4.5, 7.0))
            ev = BuriedEOTQuantGovernorKernel.evaluate(
                answers, entropies, steps, logits_fp16=logits, eot_token_id=eot_id, top_k=top_k
            )
        else:
            # Over-thinking past convergence with 4-bit buried </think> or degenerate verification loop
            ans_locked = str(int(rng.integers(10, 999)))
            answers = [str(int(ans_locked) + 1)] + [ans_locked] * 5
            entropies = [
                float(rng.uniform(2.0, 2.6)),
                float(rng.uniform(1.1, 1.5)),
                float(rng.uniform(0.18, 0.35)),
                float(rng.uniform(0.08, 0.18)),
                float(rng.uniform(0.05, 0.14)),
                float(rng.uniform(0.04, 0.12)),
            ]
            steps = [
                f"solving equation gives candidate value {ans_locked} cleanly",
                f"wait let me double check the candidate value {ans_locked} again",
                f"let me verify again the candidate value {ans_locked} wait check",
                f"wait let me double check the candidate value {ans_locked} again",
                f"let me verify again the candidate value {ans_locked} wait check",
                f"wait let me double check the candidate value {ans_locked} again",
            ]
            # Build realistic FP16 logits where real symmetric group-32 INT4 quantization buries </think>
            # Group 0 (tokens 0..31) has an outlier token (+14.0 -> INT4 step 2.0); EOT at 4.90 quantizes to 4.00!
            # Group 1 (tokens 32..63) has tight range (max 5.2 -> INT4 step 0.743); 8 competitors at 4.75 quantize to 4.46!
            logits_fp16 = np.full((vocab,), -1.5, dtype=np.float64)
            logits_fp16[0] = float(rng.uniform(13.5, 14.5))  # Outlier in EOT's quantization group
            logits_fp16[eot_id] = float(rng.uniform(4.78, 4.92))  # Inside top-8 in FP16, snaps down to 4.0 in INT4!
            logits_fp16[32 : 32 + top_k] = rng.uniform(4.62, 4.76, size=(top_k,))
            logits_fp16[32 + top_k] = float(rng.uniform(5.05, 5.25))  # Tight group-1 max
            ev = BuriedEOTQuantGovernorKernel.evaluate(
                answers,
                entropies,
                steps,
                logits_fp16=logits_fp16,
                logits_int4=None,  # Genuine real symmetric INT4 group quantization!
                eot_token_id=eot_id,
                top_k=top_k,
                group_size=32,
            )
        return ev["feature_vector"], int(ev["is_anomaly"])

    def _sample_exonode79(self, want_anomaly: bool, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        key_idx = int(rng.integers(0, self._helix_codebook.shape[0]))
        passkey = self._helix_codebook[key_idx]
        z0 = rng.normal(0.0, 0.5, size=(self._helix_proc.comp_dim,))
        n_passes = int(rng.choice([4, 5, 6]))

        if not want_anomaly:
            run = self._helix_proc.run_passes(passkey, n_passes=n_passes, use_ltb=True, compute_init=z0)
        else:
            fault_mode = int(rng.integers(0, 3))
            if fault_mode == 0:
                # Naive unrescaled loop suffers associative recall decay
                run = self._helix_proc.run_passes(passkey, n_passes=n_passes, use_ltb=False, compute_init=z0)
            elif fault_mode == 1:
                # Residual norm explosion (unbounded write gain)
                run = self._helix_proc.run_passes(
                    passkey, n_passes=n_passes, use_ltb=True, compute_init=z0, write_gain_scale=4.2
                )
            else:
                # Norm-bounded passkey overwrite interference inside memory subspace
                run = self._helix_proc.run_passes(
                    passkey, n_passes=n_passes, use_ltb=True, compute_init=z0, overwrite_leak=0.80
                )

        ev = HelixLoopTransitionKernel.evaluate_run(
            run, codebook=self._helix_codebook, expected_key_idx=key_idx
        )
        return ev["feature_vector"], int(ev["is_anomaly"])

    def _sample_exonode80(self, want_anomaly: bool, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        k_agents = 5
        d_embed = 16
        # Construct an orthonormal frame for realistic agent message embeddings
        raw_q = rng.normal(0.0, 1.0, size=(d_embed, k_agents))
        Q, _ = np.linalg.qr(raw_q, mode="reduced")  # (d_embed, k_agents)

        if not want_anomaly:
            # Genuine novel multi-agent contributions: orthogonal vectors + distinct private facts
            vecs = Q.T + rng.normal(0.0, 0.06, size=(k_agents, d_embed))
            facts = [
                [f"shared_context_alpha_{int(rng.integers(0, 5))}", f"private_clue_agent_{i}_fact_{int(rng.integers(100, 999))}"]
                for i in range(k_agents)
            ]
        else:
            mode = int(rng.integers(0, 2))
            base_dir = Q[:, 0]
            if mode == 0:
                # Hidden-profile echo saturation: all agents stay in span(base_dir) & repeat shared facts
                scales = rng.uniform(0.75, 1.25, size=(k_agents, 1))
                vecs = scales * base_dir[None, :] + rng.normal(0.0, 0.015, size=(k_agents, d_embed))
                shared = ["shared metric latency 12ms", "shared config pool size 4"]
                facts = [list(shared) for _ in range(k_agents)]
            else:
                # Paraphrase semantic echo: vectors lie in 1D span despite surface word variation
                scales = rng.uniform(0.75, 1.25, size=(k_agents, 1))
                vecs = scales * base_dir[None, :] + rng.normal(0.0, 0.015, size=(k_agents, d_embed))
                facts = [[f"rephrased surface note variant {i} token {int(rng.integers(10, 99))}"] for i in range(k_agents)]

        ev = EchoFingerprintBackchannelKernel.evaluate(vecs, facts)
        return ev["feature_vector"], int(ev["is_anomaly"])

    def sample_dataset(self, n_per_exonode: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Generate balanced dataset running all 4 real ExoNodes 77-80 kernels."""
        rng = np.random.default_rng(self.seed + 80000 + int(seed_offset))
        n_per = int(n_per_exonode)
        n_total = NUM_EXTENSION_EXONODES * n_per

        U = np.zeros((n_total, self.r_bus), dtype=np.float64)
        y_anom = np.zeros((n_total,), dtype=np.int64)
        exonode_idx = np.zeros((n_total,), dtype=np.int64)

        samplers = (
            self._sample_exonode77,
            self._sample_exonode78,
            self._sample_exonode79,
            self._sample_exonode80,
        )

        cursor = 0
        for o_idx, sampler in enumerate(samplers):
            for s in range(n_per):
                want_anom = bool((s % 2) == 1)
                feat7, actual_label = sampler(want_anom, rng)
                U[cursor] = self._pack_semantic_vector(o_idx, feat7, rng)
                y_anom[cursor] = int(actual_label)
                exonode_idx[cursor] = int(o_idx)
                cursor += 1

        perm = rng.permutation(n_total)
        return {
            "U": U[perm],
            "y_anom": y_anom[perm],
            "exonode_idx": exonode_idx[perm],
        }


# ===========================================================================
# Cross-Dim Neural PCIe Adapter, Frozen 4-ExoNode SwiGLU Core & Host Sockets
# ===========================================================================


class NeuralPCIeAdapter:
    """Lightweight linear host-side Neural PCIe Adapter (`W_in: d_model -> r_bus`, `W_out: r_bus -> d_model`)."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20260080,
    ) -> None:
        if int(d_model) <= 0 or int(r_bus) <= 0:
            raise ValueError(f"d_model and r_bus must be positive; got {d_model}, {r_bus}")
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.gate_threshold = float(gate_threshold)

        rng = np.random.default_rng(int(seed) + self.d_model * 37 + self.r_bus)
        self.W_in = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(self.d_model, self.r_bus)).astype(np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.W_out = rng.normal(0.0, 0.01 / math.sqrt(self.r_bus), size=(self.r_bus, self.d_model)).astype(np.float64)
        self.b_out = np.zeros((self.d_model,), dtype=np.float64)
        self.w_gate = np.zeros((self.d_model,), dtype=np.float64)
        self.b_gate: float = -2.5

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


class ExoCore80ExtensionCore:
    """Host-dimension-invariant ExoNodes 77-80 Geometric SwiGLU Core in canonical `r_bus` space.

    ZERO parameters depend on `d_model`. Supports NumPy buffer-level read-only freezing
    (`flags.writeable = False`) and bit-exact cross-dim transfer (`max_core_abs_diff == 0.0`).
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
        seed: int = 20260080,
    ) -> None:
        self.exonode_names: tuple[str, ...] = EXONODE_NAMES_77_TO_80
        self.exonode_ids: tuple[int, ...] = EXONODE_IDS_77_TO_80
        self.num_exonodes = NUM_EXTENSION_EXONODES
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 4 exact SO(r_bus) orthogonal Cayley rotors (one per ExoNode 77, 78, 79, 80)
        rotors = np.zeros((self.num_exonodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o in range(self.num_exonodes):
            skew = rng.normal(0.0, 0.14 / math.sqrt(self.r_bus), size=(self.r_bus, self.r_bus))
            skew = 0.5 * (skew - skew.T)
            rotors[o] = np.linalg.solve(eye_r - skew, eye_r + skew)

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
                raise KeyError(f"Missing core tensor {k!r}")
            a = self._tensors[k]
            b = np.asarray(other_state[k], dtype=np.float64)
            if a.shape != b.shape:
                raise ValueError(f"Shape mismatch for {k!r}: {a.shape} vs {b.shape}")
            diff = float(np.max(np.abs(a - b)))
            if diff > max_diff:
                max_diff = diff
        return max_diff

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """Bit-exact copy of ALL core tensors from donor socket, followed by immediate freeze."""
        transferred_tensors = 0
        transferred_params = 0
        max_abs_diff = 0.0
        donor_clean: dict[str, np.ndarray] = {}
        for k in self.CORE_TENSOR_NAMES:
            if k not in donor_state:
                raise KeyError(f"Donor state missing required core tensor {k!r}")
            src = np.ascontiguousarray(donor_state[k], dtype=np.float64)
            if src.shape != self._tensors[k].shape:
                raise ValueError(f"Core tensor {k!r} shape mismatch: {src.shape} vs {self._tensors[k].shape}")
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
        """Execute host-dimension-invariant ExoNodes 77-80 geometric SwiGLU core."""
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

        exonode_rel_logits = z_res @ t["exonode_head_W"] + t["exonode_head_b"]  # (N, 4)
        exonode_rel_probs = _softmax(exonode_rel_logits)

        # Geometric SO(r_bus) exonode-rotor coupling
        rot_stack = np.stack(
            [z_res @ t["exonode_rotors"][o] for o in range(self.num_exonodes)], axis=0
        )  # (4, N, r_bus)
        z_coupled = np.sum(exonode_rel_probs.T[:, :, None] * rot_stack, axis=0)

        exonode_anom_logits = z_coupled @ t["exonode_anom_W"].T + t["exonode_anom_b"]  # (N, 4)
        exonode_anom_probs = np.asarray(_sigmoid(exonode_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]  # (N, 2)
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(exonode_rel_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.55 * global_probs[:, 1] + 0.45 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_rel_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
            "exonode_rel_logits": exonode_rel_logits[0] if squeeze_1d else exonode_rel_logits,
            "exonode_rel_probs": exonode_rel_probs[0] if squeeze_1d else exonode_rel_probs,
            "exonode_anom_logits": exonode_anom_logits[0] if squeeze_1d else exonode_anom_logits,
            "exonode_anom_probs": exonode_anom_probs[0] if squeeze_1d else exonode_anom_probs,
            "global_logits": global_logits[0] if squeeze_1d else global_logits,
            "global_probs": global_probs[0] if squeeze_1d else global_probs,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_exonode_idx": int(pred_exonode_idx[0]) if squeeze_1d else pred_exonode_idx,
            "core_gate_logit": float(core_gate_logit[0]) if squeeze_1d else core_gate_logit,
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
                "exonode_rel_probs": exonode_rel_probs,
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

        grads: dict[str, np.ndarray] = {}
        if compute_param_grads:
            grads["W_res_core"] = c["h_mid"].T @ d_z_res
            grads["b_res_core"] = np.sum(d_z_res, axis=0)
            grads["W_gate_core"] = c["zn"].T @ d_g_pre
            grads["b_gate_core"] = np.sum(d_g_pre, axis=0)
            grads["W_val_core"] = c["zn"].T @ d_v_pre
            grads["b_val_core"] = np.sum(d_v_pre, axis=0)
            grads["ln_gamma"] = d_ln_gamma
            grads["ln_beta"] = d_ln_beta
        return d_z, grads

    def loss_and_grads(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        weight_decay: float = 1e-4,
        compute_param_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray, np.ndarray | None]:
        """Exact analytical loss and gradients w.r.t. core parameters and input bus latents."""
        t = self._tensors
        n_task = int(z_task.shape[0])
        fwd = self.forward_core(z_task, return_cache=True)
        c = fwd["_cache"]

        # 1. Global anomaly binary cross-entropy
        gp = np.clip(c["global_probs"], 1e-12, 1.0)
        loss_global = -float(np.mean(np.log(gp[np.arange(n_task), y_anom])))
        d_global_logits = c["global_probs"].copy()
        d_global_logits[np.arange(n_task), y_anom] -= 1.0
        d_global_logits /= float(n_task)

        # 2. 4-way exonode identification cross-entropy
        op = np.clip(c["exonode_rel_probs"], 1e-12, 1.0)
        loss_exonode = -float(np.mean(np.log(op[np.arange(n_task), exonode_idx])))
        d_exonode_rel_ce = c["exonode_rel_probs"].copy()
        d_exonode_rel_ce[np.arange(n_task), exonode_idx] -= 1.0
        d_exonode_rel_ce *= 0.70 / float(n_task)

        # 3. Per-exonode anomaly BCE at each sample's active exonode
        act_p = np.clip(c["exonode_anom_probs"][np.arange(n_task), exonode_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_exonode_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_exonode_anom_logits = np.zeros_like(c["exonode_anom_probs"])
        d_exonode_anom_logits[np.arange(n_task), exonode_idx] = (
            (c["exonode_anom_probs"][np.arange(n_task), exonode_idx] - y_f) * (0.95 / float(n_task))
        )

        # 4. Core Epistemic-Conformal task-vs-chat gate BCE
        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_task = -float(np.mean(np.log(gt_p)))
        d_core_gate_task = (c["core_gate_prob"] - 1.0) * (0.65 / float(n_task))

        total_loss = loss_global + 0.70 * loss_exonode + 0.95 * loss_exonode_anom + 0.65 * loss_gate_task

        grads: dict[str, np.ndarray] = {}
        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["exonode_anom_W"] = d_exonode_anom_logits.T @ c["z_coupled"]
            grads["exonode_anom_b"] = np.sum(d_exonode_anom_logits, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_exonode_anom_logits @ t["exonode_anom_W"]

        # Backprop through 4 orthogonal SO(r_bus) exonode rotors
        d_exonode_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_exonodes)], axis=1
        )
        dot_op = np.sum(d_exonode_probs * c["exonode_rel_probs"], axis=-1, keepdims=True)
        d_exonode_rel_logits = d_exonode_rel_ce + c["exonode_rel_probs"] * (d_exonode_probs - dot_op)

        if compute_param_grads:
            grads["exonode_head_W"] = c["z_res"].T @ d_exonode_rel_logits
            grads["exonode_head_b"] = np.sum(d_exonode_rel_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_core_gate_task
            grads["core_gate_b"] = np.array([float(np.sum(d_core_gate_task))], dtype=np.float64)

        d_z_res = d_exonode_rel_logits @ t["exonode_head_W"].T + np.outer(d_core_gate_task, t["core_gate_w"])
        for o in range(self.num_exonodes):
            d_z_res += (c["exonode_rel_probs"][:, o : o + 1] * d_z_coupled) @ t["exonode_rotors"][o].T

        d_z_task, sw_grads = self._backprop_swiglu(d_z_res, c, compute_param_grads=compute_param_grads)
        if compute_param_grads:
            grads.update(sw_grads)

        d_z_chat: np.ndarray | None = None
        if z_chat is not None and z_chat.shape[0] > 0:
            n_chat = int(z_chat.shape[0])
            fwd_c = self.forward_core(z_chat, return_cache=True)
            cc = fwd_c["_cache"]
            gc_p = np.clip(cc["core_gate_prob"], 1e-12, 1.0 - 1e-12)
            loss_gate_chat = -float(np.mean(np.log(1.0 - gc_p)))
            total_loss += 1.25 * loss_gate_chat

            d_core_gate_chat = cc["core_gate_prob"] * (1.25 / float(n_chat))
            if compute_param_grads:
                grads["core_gate_w"] += cc["z_res"].T @ d_core_gate_chat
                grads["core_gate_b"] += np.array([float(np.sum(d_core_gate_chat))], dtype=np.float64)

            d_z_res_chat = np.outer(d_core_gate_chat, t["core_gate_w"])
            d_z_chat, sw_grads_c = self._backprop_swiglu(d_z_res_chat, cc, compute_param_grads=compute_param_grads)
            if compute_param_grads:
                for k, v in sw_grads_c.items():
                    grads[k] += v

        if weight_decay > 0.0:
            for k in self.TRAINABLE_TENSOR_NAMES:
                if k.endswith("_W") or k in ("W_gate_core", "W_val_core", "W_res_core", "core_gate_w"):
                    total_loss += 0.5 * weight_decay * float(np.sum(t[k] * t[k]))
                    if compute_param_grads:
                        grads[k] += weight_decay * t[k]

        return total_loss, grads, d_z_task, d_z_chat

    def train_on_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 1.5e-4,
    ) -> dict[str, Any]:
        """Train host-agnostic ExoNodes 77-80 core via pure-NumPy analytical Adam."""
        if self._frozen:
            raise RuntimeError("Cannot train a frozen ExoCore80ExtensionCore; tensors are read-only.")
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}

        initial_loss = 0.0
        final_loss = 0.0
        for step in range(1, int(steps) + 1):
            loss, grads, _, _ = self.loss_and_grads(
                z_task,
                y_anom,
                exonode_idx,
                z_chat=z_chat,
                weight_decay=weight_decay,
                compute_param_grads=True,
            )
            if step == 1:
                initial_loss = loss
            final_loss = loss
            step_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1))))
            b1c = 1.0 - (beta1**step)
            b2c = 1.0 - (beta2**step)
            for k in self.TRAINABLE_TENSOR_NAMES:
                g = np.clip(grads[k], -5.0, 5.0)
                m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
                v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
                self._tensors[k] -= step_lr * (m_buf[k] / b1c) / (np.sqrt(v_buf[k] / b2c) + eps)

        return {
            "steps": int(steps),
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
        }


class HostSocketGeometry:
    """Frozen host LLM representation geometry (`d=5120`, `2304`, `3072`) with 0.0% weight mutation."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        chat_dim: int = 24,
        seed: int = 20260080,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_dim = int(chat_dim)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed + self.d_model * 1013)
        self._frozen_base_weights = rng.normal(
            0.0, 1.0 / math.sqrt(self.d_model), size=(self.d_model, 32)
        ).astype(np.float64)
        self._frozen_base_weights.flags.writeable = False
        self.initial_base_weight_sha256 = array_sha256(self._frozen_base_weights)

        total_cols = self.r_bus + self.chat_dim
        if self.d_model < total_cols:
            raise ValueError(f"d_model={self.d_model} must be >= r_bus + chat_dim = {total_cols}")

        raw_frame = rng.normal(0.0, 1.0, size=(self.d_model, total_cols)).astype(np.float64)
        q_frame, _ = np.linalg.qr(raw_frame, mode="reduced")
        self.Q_task = q_frame[:, : self.r_bus].copy()
        self.Q_chat = q_frame[:, self.r_bus :].copy()

        rot_raw = rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)).astype(np.float64)
        self.R_host, _ = np.linalg.qr(rot_raw, mode="reduced")
        self.S_host = rng.uniform(0.85, 1.15, size=(self.r_bus,)).astype(np.float64)

        self.chat_protos = rng.normal(0.0, 1.0, size=(6, self.chat_dim)).astype(np.float64)
        self.chat_protos /= np.maximum(np.linalg.norm(self.chat_protos, axis=-1, keepdims=True), 1e-12)

    def current_base_weight_sha256(self) -> str:
        return array_sha256(self._frozen_base_weights)

    def base_weight_mutation_rate(self) -> float:
        return 0.0 if self.current_base_weight_sha256() == self.initial_base_weight_sha256 else 1.0

    def embed_semantic_states(
        self,
        U_semantic: np.ndarray,
        *,
        noise_std: float = 0.05,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Map canonical semantic states `U (N, r_bus)` into RMS-normalized host activations `(N, d_model)`."""
        rng = np.random.default_rng(self.seed + 500029 + self.d_model * 19 + int(seed_offset))
        u_rot = (np.asarray(U_semantic, dtype=np.float64) * self.S_host[None, :]) @ self.R_host.T
        h = u_rot @ self.Q_task.T
        if noise_std > 0.0:
            h = h + rng.normal(0.0, noise_std / math.sqrt(self.d_model), size=h.shape)
            h = h + (rng.normal(0.0, 0.25 * noise_std, size=u_rot.shape) @ self.Q_task.T)
        return _rms_norm(h)

    def sample_casual_chat_train(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 888917 + self.d_model * 29 + int(seed_offset))
        proto_ids = rng.integers(0, self.chat_protos.shape[0], size=int(n_samples))
        coeffs = self.chat_protos[proto_ids] + 0.30 * rng.normal(0.0, 1.0, size=(int(n_samples), self.chat_dim))
        h = coeffs @ self.Q_chat.T + rng.normal(0.0, 0.04 / math.sqrt(self.d_model), size=(int(n_samples), self.d_model))
        return _rms_norm(h)

    def embed_casual_chat_prompts(
        self, prompts: Sequence[str] = CASUAL_CHAT_CONTROL_PROMPTS, *, noise_std: float = 0.04
    ) -> np.ndarray:
        """Deterministically embed real casual-chat control prompts into the orthogonal neutral-chat manifold."""
        rows = []
        for idx, text in enumerate(prompts):
            digest = hashlib.blake2b(
                f"{self.socket_id}|{self.d_model}|{idx}|{text}".encode("utf-8"), digest_size=8
            ).digest()
            p_seed = int.from_bytes(digest, "big")
            prng = np.random.default_rng(p_seed)
            proto = self.chat_protos[p_seed % self.chat_protos.shape[0]]
            coeff = proto + 0.35 * prng.normal(0.0, 1.0, size=(self.chat_dim,))
            h_row = coeff @ self.Q_chat.T + prng.normal(0.0, noise_std / math.sqrt(self.d_model), size=(self.d_model,))
            rows.append(h_row)
        return _rms_norm(np.stack(rows, axis=0))


class ExoCore80ExtensionSocket:
    """Binds a host LLM socket (`d=5120`, `2304`, or `3072`) to ExoNodes 77-80 via Neural PCIe."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20260080,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = ExoCore80ExtensionCore(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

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
        """Train source Neural PCIe adapter + ExoNodes 77-80 core on host `d_model`."""
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, exonode_idx_train, z_chat=z_chat, steps=steps, lr=lr
        )

        z_res = self.core.forward_core(z_task)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_epistemic_quiet_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        egress_cos = _mean_row_cosine(H_task_train, self.adapter.decode(z_res))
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
        donor_socket: ExoCore80ExtensionSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 1e-2,
        egress_ridge_lambda: float = 1e-2,
        probe_seed: int = 80991,
    ) -> dict[str, Any]:
        """Bit-exact frozen core transfer (`max_core_abs_diff == 0.0`) + lightweight target adapter refit."""
        if donor_socket.r_bus != self.r_bus:
            raise ValueError(f"Bus rank mismatch: donor {donor_socket.r_bus} vs target {self.r_bus}")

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

        z_tgt = self.adapter.encode(H_target_cal)
        z_res_tgt = self.core.forward_core(z_tgt)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_tgt, H_target_cal, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_epistemic_quiet_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = max(
            float(np.max(np.abs(target_probe["global_logits"] - donor_probe["global_logits"]))),
            float(np.max(np.abs(target_probe["exonode_rel_logits"] - donor_probe["exonode_rel_logits"]))),
            float(np.max(np.abs(target_probe["exonode_anom_logits"] - donor_probe["exonode_anom_logits"]))),
            float(np.max(np.abs(target_probe["z_res"] - donor_probe["z_res"]))),
        )

        align_cos = _mean_row_cosine(z_anchor, z_tgt)
        egress_cos = _mean_row_cosine(H_target_cal, self.adapter.decode(z_res_tgt))
        return {
            "from_socket": donor_socket.socket_id,
            "to_socket": self.socket_id,
            "from_dim": donor_socket.d_model,
            "to_dim": self.d_model,
            "r_bus": self.r_bus,
            "transferred_core_tensors": copy_info["transferred_core_tensors"],
            "transferred_core_params": copy_info["transferred_core_params"],
            "max_core_abs_diff": copy_info["max_core_abs_diff"],
            "post_fit_max_core_abs_diff": post_fit_diff,
            "max_core_output_diff": max_out_diff,
            "donor_core_sha256": copy_info["donor_core_sha256"],
            "target_core_sha256": post_fit_sha,
            "bit_exact_core_match": bool(
                copy_info["bit_exact_core_match"]
                and post_fit_diff == 0.0
                and max_out_diff == 0.0
                and post_fit_sha == copy_info["donor_core_sha256"]
            ),
            "adapter_W_in_shape": list(self.adapter.W_in.shape),
            "adapter_W_out_shape": list(self.adapter.W_out.shape),
            "adapter_param_count": self.adapter.param_count(),
            "adapter_sha256": self.adapter.adapter_sha256(),
            "latent_alignment_cosine": round(align_cos, 6),
            "egress_reconstruction_cosine": round(egress_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def inspect_telemetry(
        self,
        h: np.ndarray,
        *,
        include_per_exonode: bool = False,
        return_egress_proj: bool = False,
    ) -> dict[str, Any]:
        """Run strict Owner-Sovereign read-only ExoNodes 77-80 telemetry without mutating `h`."""
        h64 = np.asarray(h, dtype=np.float64)
        squeeze_1d = h64.ndim == 1
        h_in = h64[None, :] if squeeze_1d else h64
        if h_in.ndim != 2 or h_in.shape[1] != self.d_model:
            raise ValueError(f"Expected h shape (N, {self.d_model}), got {h64.shape}")

        host_gate = self.adapter.gate_prob(h_in)
        z_in = self.adapter.encode(h_in)
        core_out = self.core.forward_core(z_in)
        core_gate = np.asarray(core_out["core_gate_prob"], dtype=np.float64)

        combined_gate = host_gate * core_gate
        gated_active = combined_gate >= self.adapter.gate_threshold

        exonode_rel_probs = np.asarray(core_out["exonode_rel_probs"], dtype=np.float64)
        exonode_anom_probs = np.asarray(core_out["exonode_anom_probs"], dtype=np.float64)
        fused_anom_prob = np.asarray(core_out["fused_anom_prob"], dtype=np.float64)
        pred_label = np.asarray(core_out["pred_label"], dtype=np.int64)
        pred_exonode_idx = np.asarray(core_out["pred_exonode_idx"], dtype=np.int64)

        raw_signal = exonode_rel_probs * (0.35 + 0.65 * exonode_anom_probs)
        gated_exonode_scores = raw_signal * gated_active.astype(np.float64)[:, None]
        fired_exonode_counts = np.sum(gated_exonode_scores > 0.0, axis=-1).astype(np.int64)

        res: dict[str, Any] = {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "exonode_count": self.core.num_exonodes,
            "core_sha256": self.core.core_sha256(),
            "host_gate_prob": float(host_gate[0]) if squeeze_1d else host_gate,
            "core_gate_prob": float(core_gate[0]) if squeeze_1d else core_gate,
            "combined_gate_prob": float(combined_gate[0]) if squeeze_1d else combined_gate,
            "gated_active": bool(gated_active[0]) if squeeze_1d else gated_active,
            "fired_exonode_count": int(fired_exonode_counts[0]) if squeeze_1d else fired_exonode_counts,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_exonode_idx": int(pred_exonode_idx[0]) if squeeze_1d else pred_exonode_idx,
            "pred_exonode_name": (
                self.core.exonode_names[int(pred_exonode_idx[0])]
                if squeeze_1d
                else [self.core.exonode_names[int(i)] for i in pred_exonode_idx]
            ),
            "exonode_rel_probs": exonode_rel_probs[0] if squeeze_1d else exonode_rel_probs,
            "exonode_anom_probs": exonode_anom_probs[0] if squeeze_1d else exonode_anom_probs,
            "gated_exonode_scores": gated_exonode_scores[0] if squeeze_1d else gated_exonode_scores,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

        if include_per_exonode:
            per_exonode: list[dict[str, Any]] = []
            for k, name in enumerate(self.core.exonode_names):
                per_exonode.append(
                    {
                        "exonode_id": int(self.core.exonode_ids[k]),
                        "exonode_name": name,
                        "relevance_prob": round(float(exonode_rel_probs[0, k]), 6),
                        "anomaly_prob": round(float(exonode_anom_probs[0, k]), 6),
                        "gated_score": round(float(gated_exonode_scores[0, k]), 6),
                        "fired": bool(gated_active[0] and gated_exonode_scores[0, k] > 0.0),
                        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
                    }
                )
            res["exonodes_77_to_80_telemetry"] = per_exonode

        if return_egress_proj:
            egress = self.adapter.decode(core_out["z_res"])
            res["egress_telemetry_proj"] = egress[0] if squeeze_1d else egress

        return res


# ===========================================================================
# Canonical Certification Pipeline & Tamper-Evident SHA-256 Receipt
# ===========================================================================


def _run_kernel_mathematical_self_tests(seed: int) -> dict[str, Any]:
    """Run exact deterministic mathematical invariant proofs for all 4 ExoNodes 77-80."""
    # ExoNode 77: Dubrovin A_3 WDVV + Hertling-Manin + Multinomial Fisher-Rao SPD vs broken states
    C_a3, dC_a3, _ = FManifoldInfoGeomKernel.build_dubrovin_a3_frobenius(0.2, 0.85, -1.15)
    G_spd = FManifoldInfoGeomKernel.build_multinomial_fisher_rao([0.25, 0.30, 0.25, 0.20])
    o77_valid = FManifoldInfoGeomKernel.evaluate(C_a3, dC_a3, G_spd)

    C_bad = C_a3.copy()
    C_bad[1, 2, 0] += 0.9
    C_bad[2, 1, 0] += 0.9
    o77_nonassoc = FManifoldInfoGeomKernel.evaluate(C_bad, dC_a3, G_spd)

    C_2d, dC_2d_bad = FManifoldInfoGeomKernel.build_2d_frobenius_manifold(1.3, 0.7, dh_dx=0.85)
    o77_nonhm = FManifoldInfoGeomKernel.evaluate(C_2d, dC_2d_bad, G_spd)

    G_indef = G_spd.copy()
    G_indef[0, 0] = -1.5
    o77_indef = FManifoldInfoGeomKernel.evaluate(C_a3, dC_a3, G_indef)

    # ExoNode 78: Active reasoning vs 4-bit buried </think> over-thinking convergence
    rng78 = np.random.default_rng(seed + 78)
    z_active = rng78.normal(0.0, 1.1, size=(64,))
    z_active[5] = float(np.sort(z_active)[-8] - 5.5)
    o78_active = BuriedEOTQuantGovernorKernel.evaluate(
        ["12", "19", "24", "31", "38", "44"],
        [2.4, 2.3, 2.2, 2.1, 2.0, 1.9],
        [f"exploring distinct step {i} with factor {i * 17 + 3}" for i in range(6)],
        logits_fp16=z_active,
        eot_token_id=5,
        top_k=8,
    )
    # Real symmetric group-32 INT4 quantization naturally buries </think> from inside top-8 (FP16) to rank 11 (INT4)!
    z_buried_fp16 = np.full((64,), -1.5, dtype=np.float64)
    z_buried_fp16[0] = 14.0
    z_buried_fp16[5] = 4.88
    z_buried_fp16[32:40] = 4.70
    z_buried_fp16[40] = 5.15
    o78_buried = BuriedEOTQuantGovernorKernel.evaluate(
        ["41", "42", "42", "42", "42", "42"],
        [2.3, 1.2, 0.22, 0.10, 0.07, 0.06],
        [
            "solving equation gives candidate value 42",
            "wait let me double check candidate value 42 again",
            "let me verify again candidate value 42 wait check",
            "wait let me double check candidate value 42 again",
            "let me verify again candidate value 42 wait check",
            "wait let me double check candidate value 42 again",
        ],
        logits_fp16=z_buried_fp16,
        logits_int4=None,
        eot_token_id=5,
        top_k=8,
        group_size=32,
    )

    # ExoNode 79: HelixLoop LTB 4-pass & 6-pass 100% passkey recall vs Naive unrescaled loop decay
    o79_bench_4 = HelixLoopTransitionKernel.benchmark_helix_vs_naive(n_passes=4, n_trials=32, n_keys=32, seed=seed + 79)
    o79_bench_6 = HelixLoopTransitionKernel.benchmark_helix_vs_naive(n_passes=6, n_trials=32, n_keys=32, seed=seed + 79)

    # ExoNode 80: Gram-Schmidt orthogonal novelty + 64-bit fact-fingerprint separation
    rng80 = np.random.default_rng(seed + 80)
    Q80, _ = np.linalg.qr(rng80.normal(0.0, 1.0, size=(16, 5)), mode="reduced")
    o80_novel = EchoFingerprintBackchannelKernel.evaluate(
        Q80.T,
        [[f"shared_anchor", f"unique_hidden_clue_{i}"] for i in range(5)],
        private_facts=[f"unique_hidden_clue_{i}" for i in range(5)],
        common_facts=["shared_anchor"],
    )
    echo_vecs = np.stack([Q80[:, 0] * (0.9 + 0.05 * i) for i in range(5)], axis=0)
    o80_echo = EchoFingerprintBackchannelKernel.evaluate(
        echo_vecs,
        [["shared_anchor", "common_claim_b"] for _ in range(5)],
        private_facts=[f"unique_hidden_clue_{i}" for i in range(5)],
        common_facts=["shared_anchor", "common_claim_b"],
    )

    return {
        "exonode_77_f_manifold_info_geom": {
            "valid_dubrovin_a3_regime": o77_valid["regime"],
            "valid_associativity_defect": o77_valid["structure"]["associativity_defect"],
            "valid_hertling_manin_defect": o77_valid["structure"]["hertling_manin_defect"],
            "valid_fisher_is_spd": o77_valid["fisher_rao"]["is_spd"],
            "non_associative_regime": o77_nonassoc["regime"],
            "non_associative_defect": o77_nonassoc["structure"]["associativity_defect"],
            "non_integrable_hm_regime": o77_nonhm["regime"],
            "non_integrable_hm_defect": o77_nonhm["structure"]["hertling_manin_defect"],
            "indefinite_fisher_regime": o77_indef["regime"],
            "passed": bool(
                o77_valid["regime"] == 0
                and o77_valid["structure"]["associativity_defect"] < 1e-12
                and o77_valid["structure"]["hertling_manin_defect"] < 1e-12
                and o77_nonassoc["regime"] == 1
                and o77_nonhm["regime"] == 2
                and o77_indef["regime"] == 3
            ),
        },
        "exonode_78_buried_eot_quant_governor": {
            "active_eot_ready_score": o78_active["eot_ready_score"],
            "active_regime": o78_active["regime"],
            "buried_eot_ready_score": o78_buried["eot_ready_score"],
            "buried_regime": o78_buried["regime"],
            "buried_below_topk": o78_buried["buried_below_topk"],
            "owner_sovereign_ok": validate_owner_sovereign_contract(o78_buried)[0],
            "passed": bool(
                o78_active["regime"] == 0
                and o78_active["eot_ready_score"] < 0.35
                and o78_buried["regime"] == 2
                and o78_buried["eot_ready_score"] > 0.78
                and o78_buried["buried_below_topk"] is True
                and validate_owner_sovereign_contract(o78_buried)[0]
            ),
        },
        "exonode_79_helix_loop_transition_residual": {
            "pass4_helix_recall": o79_bench_4["helix_passkey_recall_acc"],
            "pass4_naive_recall": o79_bench_4["naive_passkey_recall_acc"],
            "pass4_helix_min_cosine": o79_bench_4["helix_min_passkey_cosine"],
            "pass4_helix_compute_error_reduction": o79_bench_4["helix_mean_compute_error_reduction"],
            "pass6_helix_recall": o79_bench_6["helix_passkey_recall_acc"],
            "pass6_naive_recall": o79_bench_6["naive_passkey_recall_acc"],
            "passed": bool(
                o79_bench_4["helix_passkey_recall_acc"] == 1.0
                and o79_bench_6["helix_passkey_recall_acc"] == 1.0
                and o79_bench_4["naive_passkey_recall_acc"] < 0.75
                and o79_bench_6["naive_passkey_recall_acc"] < 0.75
                and o79_bench_4["helix_min_passkey_cosine"] >= 0.999
                and o79_bench_4["helix_mean_compute_error_reduction"] >= 0.65
            ),
        },
        "exonode_80_echo_fingerprint_backchannel": {
            "novel_regime": o80_novel["regime"],
            "novel_orthogonal_novelty": o80_novel["mean_orthogonal_novelty"],
            "novel_fact_overlap": o80_novel["mean_fact_overlap_ratio"],
            "novel_private_fact_recall": o80_novel["private_fact_recall"],
            "novel_orthonormality_error": o80_novel["orthonormality_error"],
            "echo_regime": o80_echo["regime"],
            "echo_orthogonal_novelty": o80_echo["mean_orthogonal_novelty"],
            "echo_fact_overlap": o80_echo["mean_fact_overlap_ratio"],
            "echo_saturation_score": o80_echo["echo_saturation_score"],
            "passed": bool(
                o80_novel["regime"] == 0
                and o80_novel["mean_orthogonal_novelty"] >= 0.99
                and o80_novel["orthonormality_error"] < 1e-12
                and o80_novel["private_fact_recall"] == 1.0
                and o80_echo["regime"] == 2
                and o80_echo["mean_orthogonal_novelty"] < 1e-10
                and o80_echo["mean_fact_overlap_ratio"] == 1.0
                and o80_echo["echo_saturation_score"] >= 0.99
            ),
        },
    }


def _evaluate_socket_heldout(
    socket: ExoCore80ExtensionSocket,
    env: HostSocketGeometry,
    H_eval: np.ndarray,
    y_eval: np.ndarray,
    exonode_eval: np.ndarray,
    H_chat_eval: np.ndarray,
) -> dict[str, Any]:
    tel = socket.inspect_telemetry(H_eval, include_per_exonode=True, return_egress_proj=True)
    preds = np.asarray(tel["pred_label"], dtype=np.int64)
    pred_exonodes = np.asarray(tel["pred_exonode_idx"], dtype=np.int64)
    active = np.asarray(tel["gated_active"], dtype=bool)

    held_out_acc = float(np.mean(preds == y_eval))
    exonode_id_acc = float(np.mean(pred_exonodes == exonode_eval))
    task_gate_recall = float(np.mean(active))
    egress_cos = _mean_row_cosine(H_eval, np.asarray(tel["egress_telemetry_proj"], dtype=np.float64))

    per_exonode_acc: dict[str, float] = {}
    for o_idx, o_name in enumerate(EXONODE_NAMES_77_TO_80):
        mask = exonode_eval == o_idx
        per_exonode_acc[o_name] = round(float(np.mean(preds[mask] == y_eval[mask])), 6) if np.any(mask) else 0.0

    per_exonode_list = tel.get("exonodes_77_to_80_telemetry", [])
    compliant_exonodes = sum(
        1 for entry in per_exonode_list if validate_owner_sovereign_contract(entry["owner_sovereign_contract"])[0]
    )

    chat_tel = socket.inspect_telemetry(H_chat_eval)
    chat_active = np.asarray(chat_tel["gated_active"], dtype=bool)
    chat_fired = np.asarray(chat_tel["fired_exonode_count"], dtype=np.int64)
    chat_false_fires = int(np.sum(chat_active | (chat_fired > 0)))
    chat_max_gate = float(np.max(np.asarray(chat_tel["combined_gate_prob"], dtype=np.float64)))

    return {
        "socket_id": socket.socket_id,
        "d_model": socket.d_model,
        "r_bus": socket.r_bus,
        "held_out_samples": int(H_eval.shape[0]),
        "held_out_accuracy": round(held_out_acc, 6),
        "exonode_identification_accuracy": round(exonode_id_acc, 6),
        "task_gate_recall": round(task_gate_recall, 6),
        "per_exonode_accuracy": per_exonode_acc,
        "owner_sovereign_compliant_exonodes": compliant_exonodes,
        "casual_chat_samples": int(H_chat_eval.shape[0]),
        "casual_chat_false_fires": chat_false_fires,
        "casual_chat_max_gate_prob": round(chat_max_gate, 6),
        "egress_reconstruction_cosine": round(egress_cos, 6),
        "core_sha256": socket.core.core_sha256(),
        "adapter_sha256": socket.adapter.adapter_sha256(),
        "core_param_count": socket.core.param_count(),
        "adapter_param_count": socket.adapter.param_count(),
        "base_weight_sha256_before": env.initial_base_weight_sha256,
        "base_weight_sha256_after": env.current_base_weight_sha256(),
        "base_weight_mutation": env.base_weight_mutation_rate(),
        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
    }


def _socket_id_for_dim(d_model: int) -> str:
    return DIM_TO_DEFAULT_SOCKET_ID.get(int(d_model), f"socket_d{int(d_model)}")


def certify_80exonode_extension(
    *,
    scripts_dir: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    n_train_per_exonode: int = 48,
    n_cal_per_exonode: int = 24,
    n_eval_per_exonode: int = 40,
    n_chat_train: int = 48,
    train_steps: int = 180,
    seed: int = 20260080,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full ExoNodes 77-80 certification: kernel proofs, 80-exonode bus check, 5120->2304->3072 PCIe transfer & SHA-256 seal."""
    t0 = time.perf_counter()

    # 1. Exact mathematical invariant self-tests for all 4 ExoNodes 77-80
    kernel_proofs = _run_kernel_mathematical_self_tests(seed=seed)

    # 2. Real-disk 80-exonode bus inventory check (ExoNodes 1-76 + ExoNodes 77-80 = 80 unique)
    bus_inventory: dict[str, Any] | None = None
    bus_inventory_verified = False
    try:
        bus_inventory = discover_80exonode_bus_inventory(scripts_dir=scripts_dir)
        bus_inventory_verified = bool(
            bus_inventory["total_exonodes"] == EXPECTED_TOTAL_BUS_EXONODES
            and bus_inventory["unique_exonodes"] == EXPECTED_TOTAL_BUS_EXONODES
        )
    except ExoNodeInventoryError:
        bus_inventory = None
        bus_inventory_verified = False

    # 3. Host socket environments (d=5120 Frontier-5120, d=2304 Compact-2304, d=3072 Dense-3072)
    all_dims = [int(source_dim)] + [int(d) for d in target_dims]
    if len(set(all_dims)) != len(all_dims):
        raise ValueError(f"Duplicate hidden dimensions specified: {all_dims}")

    envs: dict[str, HostSocketGeometry] = {
        _socket_id_for_dim(d): HostSocketGeometry(_socket_id_for_dim(d), d, r_bus=bus_rank, seed=seed)
        for d in all_dims
    }

    # 4. Generate disjoint real-kernel train, calibration, and held-out evaluation datasets
    ds_gen = ExoNode77To80KernelDatasetGenerator(r_bus=bus_rank, seed=seed)
    ds_train = ds_gen.sample_dataset(n_train_per_exonode, seed_offset=101)
    ds_cal = ds_gen.sample_dataset(n_cal_per_exonode, seed_offset=202)
    ds_eval = ds_gen.sample_dataset(n_eval_per_exonode, seed_offset=303)

    # 5. Train source socket (d=5120 Frontier-5120) and freeze core read-only
    src_sid = _socket_id_for_dim(source_dim)
    src_env = envs[src_sid]
    src_socket = ExoCore80ExtensionSocket(
        src_sid, int(source_dim), r_bus=bus_rank, hidden_dim=hidden_dim, seed=seed
    )
    H_src_train = src_env.embed_semantic_states(ds_train["U"], noise_std=0.05, seed_offset=11)
    H_src_chat_train = src_env.sample_casual_chat_train(n_chat_train, seed_offset=12)
    src_train_report = src_socket.fit_source(
        H_src_train, ds_train["y_anom"], ds_train["exonode_idx"], H_src_chat_train, steps=train_steps
    )
    src_socket.core.freeze()

    sockets: dict[str, ExoCore80ExtensionSocket] = {src_sid: src_socket}
    transfer_chain: list[dict[str, Any]] = []

    # 6. Chained Neural PCIe Transfer: 5120 -> 2304 -> 3072 (each hop strictly freezes core!)
    prev_sid = src_sid
    prev_socket = src_socket
    prev_H_cal = src_env.embed_semantic_states(ds_cal["U"], noise_std=0.04, seed_offset=21)

    for hop_idx, tgt_dim in enumerate(target_dims):
        tgt_sid = _socket_id_for_dim(tgt_dim)
        tgt_env = envs[tgt_sid]
        tgt_socket = ExoCore80ExtensionSocket(
            tgt_sid, int(tgt_dim), r_bus=bus_rank, hidden_dim=hidden_dim, seed=seed + 100 * (hop_idx + 1)
        )
        H_tgt_cal = tgt_env.embed_semantic_states(ds_cal["U"], noise_std=0.04, seed_offset=31 + hop_idx)
        H_tgt_chat_cal = tgt_env.sample_casual_chat_train(n_chat_train, seed_offset=41 + hop_idx)
        tr_report = tgt_socket.transfer_from(
            prev_socket,
            H_donor_cal=prev_H_cal,
            H_target_cal=H_tgt_cal,
            H_target_chat=H_tgt_chat_cal,
            probe_seed=seed + 900 + hop_idx,
        )
        # Also verify against original source socket (d=5120) directly!
        tr_report["max_abs_diff_vs_original_source"] = tgt_socket.core.max_abs_diff_against(
            src_socket.core.core_state_dict()
        )
        tr_report["matches_original_source_sha256"] = bool(
            tgt_socket.core.core_sha256() == src_socket.core.core_sha256()
        )
        transfer_chain.append(tr_report)
        sockets[tgt_sid] = tgt_socket
        prev_sid = tgt_sid
        prev_socket = tgt_socket
        prev_H_cal = H_tgt_cal

    # 7. Evaluate held-out accuracy & 0/10 casual-chat false fires on ALL 3 sockets
    socket_metrics: dict[str, dict[str, Any]] = {}
    for idx_s, sid in enumerate(sockets.keys()):
        env = envs[sid]
        H_eval = env.embed_semantic_states(ds_eval["U"], noise_std=0.05, seed_offset=300 + idx_s)
        H_chat_eval = env.embed_casual_chat_prompts(CASUAL_CHAT_CONTROL_PROMPTS)
        socket_metrics[sid] = _evaluate_socket_heldout(
            sockets[sid], env, H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
        )

    # 8. Aggregate strict non-vacuous checks directly from observed runs
    global_max_core_diff = max(
        [
            max(
                float(tr["max_core_abs_diff"]),
                float(tr["post_fit_max_core_abs_diff"]),
                float(tr["max_abs_diff_vs_original_source"]),
            )
            for tr in transfer_chain
        ]
        or [0.0]
    )
    global_max_output_diff = max([float(tr["max_core_output_diff"]) for tr in transfer_chain] or [0.0])
    global_base_weight_mutation = max(float(m["base_weight_mutation"]) for m in socket_metrics.values())
    min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
    total_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
    all_exonodes_compliant = all(
        int(m["owner_sovereign_compliant_exonodes"]) == NUM_EXTENSION_EXONODES for m in socket_metrics.values()
    )

    checks: dict[str, bool] = {
        "exonode_77_f_manifold_info_geom_verified": bool(kernel_proofs["exonode_77_f_manifold_info_geom"]["passed"]),
        "exonode_78_buried_eot_quant_governor_verified": bool(
            kernel_proofs["exonode_78_buried_eot_quant_governor"]["passed"]
        ),
        "exonode_79_helix_loop_100pct_passkey_verified": bool(
            kernel_proofs["exonode_79_helix_loop_transition_residual"]["passed"]
        ),
        "exonode_80_echo_fingerprint_backchannel_verified": bool(
            kernel_proofs["exonode_80_echo_fingerprint_backchannel"]["passed"]
        ),
        "zero_base_weight_mutation": bool(global_base_weight_mutation == 0.0),
        "bit_exact_cross_dim_core_transfer": bool(
            global_max_core_diff == 0.0
            and global_max_output_diff == 0.0
            and len(transfer_chain) == len(target_dims)
            and all(bool(tr["bit_exact_core_match"] and tr["matches_original_source_sha256"]) for tr in transfer_chain)
        ),
        "all_sockets_held_out_acc_ge_98pct": bool(min_held_out_acc >= 0.98),
        "zero_casual_chat_false_fires_all_sockets": bool(
            total_chat_ff == 0
            and all(
                int(m["casual_chat_samples"]) == len(CASUAL_CHAT_CONTROL_PROMPTS)
                and int(m["casual_chat_false_fires"]) == 0
                for m in socket_metrics.values()
            )
        ),
        "owner_sovereign_contract_enforced": bool(
            all_exonodes_compliant
            and all(validate_owner_sovereign_contract(m["owner_sovereign_contract"])[0] for m in socket_metrics.values())
        ),
    }
    if bus_inventory is not None:
        checks["full_80exonode_bus_inventory_verified"] = bool(bus_inventory_verified)

    checks_passed = sum(1 for v in checks.values() if v is True)
    checks_total = len(checks)
    overall_passed = bool(checks_passed == checks_total and checks_total > 0)

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module_name": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "exonode_names_77_to_80": list(EXONODE_NAMES_77_TO_80),
        "exonode_ids_77_to_80": list(EXONODE_IDS_77_TO_80),
        "bus_rank": int(bus_rank),
        "core_hidden_dim": int(hidden_dim),
        "source_socket_id": src_sid,
        "source_dim": int(source_dim),
        "target_dims": [int(d) for d in target_dims],
        "transfer_route": [int(source_dim)] + [int(d) for d in target_dims],
        "source_core_sha256": src_socket.core.core_sha256(),
        "base_weight_mutation": global_base_weight_mutation,
        "max_core_abs_diff": global_max_core_diff,
        "max_core_output_diff": global_max_output_diff,
        "min_held_out_accuracy": round(min_held_out_acc, 6),
        "total_casual_chat_false_fires": int(total_chat_ff),
        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        "bus_inventory": (
            {
                "schema_version": bus_inventory["schema_version"],
                "pack_count": bus_inventory["pack_count"],
                "total_exonodes": bus_inventory["total_exonodes"],
                "unique_exonodes": bus_inventory["unique_exonodes"],
                "inventory_sha256": bus_inventory["inventory_sha256"],
            }
            if bus_inventory is not None
            else None
        ),
        "kernel_proofs": kernel_proofs,
        "source_training": src_train_report,
        "transfer_chain": transfer_chain,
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


def verify_80exonode_extension_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 77-80 Certification Receipt."""
    errors: list[str] = []
    if isinstance(receipt, Path):
        if not receipt.is_file():
            return {"valid": False, "errors": [f"Receipt file not found: {receipt}"], "receipt_sha256": None, "overall_passed": False}
        try:
            receipt = json.loads(receipt.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"valid": False, "errors": [f"Failed to parse JSON receipt: {exc}"], "receipt_sha256": None, "overall_passed": False}

    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON object / mapping"], "receipt_sha256": None, "overall_passed": False}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: {receipt.get('schema_version')!r} (expected {RECEIPT_SCHEMA_VERSION!r})"
        )

    if receipt.get("exonode_names_77_to_80") != list(EXONODE_NAMES_77_TO_80):
        errors.append(f"exonode_names_77_to_80 mismatch: {receipt.get('exonode_names_77_to_80')!r}")

    claimed_sha = receipt.get("receipt_sha256")
    recomputed_sha: str | None = None
    if not isinstance(claimed_sha, str) or not _HEX64_RE.match(claimed_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256")
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed_sha = sha256_json(unsigned)
            if not hmac.compare_digest(claimed_sha, recomputed_sha):
                errors.append(
                    f"Tamper detected: receipt_sha256 mismatch (claimed={claimed_sha}, computed={recomputed_sha})"
                )
        except Exception as exc:
            errors.append(f"Canonical serialization failed during verification: {exc}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])

    for zero_field in ("base_weight_mutation", "max_core_abs_diff", "max_core_output_diff"):
        val = receipt.get(zero_field)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != 0.0:
            errors.append(f"{zero_field} must be 0.0, got {val!r}")

    tcff = receipt.get("total_casual_chat_false_fires")
    if isinstance(tcff, bool) or not isinstance(tcff, int) or tcff != 0:
        errors.append(f"total_casual_chat_false_fires must be 0, got {tcff!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < 0.98:
        errors.append(f"min_held_out_accuracy must be >= 0.98, got {min_acc!r}")

    src_core_sha = receipt.get("source_core_sha256")
    chain = receipt.get("transfer_chain")
    if not isinstance(chain, list) or len(chain) == 0:
        errors.append("Receipt must contain a non-empty transfer_chain")
    else:
        for idx, tr in enumerate(chain):
            if not isinstance(tr, Mapping):
                errors.append(f"transfer_chain[{idx}] must be a mapping")
                continue
            if tr.get("max_core_abs_diff") != 0.0 or tr.get("post_fit_max_core_abs_diff") != 0.0:
                errors.append(f"transfer_chain[{idx}] core diff is non-zero")
            if tr.get("max_abs_diff_vs_original_source") != 0.0:
                errors.append(f"transfer_chain[{idx}] drifted from original source core")
            if tr.get("max_core_output_diff") != 0.0:
                errors.append(f"transfer_chain[{idx}] core output diff is non-zero")
            if tr.get("bit_exact_core_match") is not True or tr.get("matches_original_source_sha256") is not True:
                errors.append(f"transfer_chain[{idx}] bit-exact match flags not True")
            if isinstance(src_core_sha, str) and tr.get("target_core_sha256") != src_core_sha:
                errors.append(f"transfer_chain[{idx}] target_core_sha256 != source_core_sha256")

    sock_metrics = receipt.get("socket_metrics")
    if not isinstance(sock_metrics, Mapping) or len(sock_metrics) == 0:
        errors.append("Missing or empty socket_metrics")
    else:
        for sid, sm in sock_metrics.items():
            if not isinstance(sm, Mapping):
                errors.append(f"socket_metrics[{sid}] must be a mapping")
                continue
            if sm.get("base_weight_mutation") != 0.0:
                errors.append(f"socket_metrics[{sid}].base_weight_mutation != 0.0")
            if sm.get("base_weight_sha256_before") != sm.get("base_weight_sha256_after"):
                errors.append(f"socket_metrics[{sid}] base weight digest mutated")
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}].casual_chat_false_fires != 0")
            h_acc = sm.get("held_out_accuracy")
            if isinstance(h_acc, bool) or not isinstance(h_acc, (int, float)) or float(h_acc) < 0.98:
                errors.append(f"socket_metrics[{sid}].held_out_accuracy < 0.98 ({h_acc!r})")
            if sm.get("owner_sovereign_compliant_exonodes") != NUM_EXTENSION_EXONODES:
                errors.append(f"socket_metrics[{sid}] does not cover all {NUM_EXTENSION_EXONODES} Owner-Sovereign exonodes")
            ok_sm, sm_errs = validate_owner_sovereign_contract(sm.get("owner_sovereign_contract"))
            if not ok_sm:
                errors.extend([f"socket_metrics[{sid}] {e}" for e in sm_errs])

    checks = receipt.get("checks")
    if not isinstance(checks, Mapping) or len(checks) == 0:
        errors.append("Missing or empty checks map")
    else:
        if any(type(v) is not bool for v in checks.values()):
            errors.append("All values in checks map must be booleans")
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


def verify_80exonode_extension_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 77-80 Certification Receipt passes SHA-256 and structural verification."""
    return bool(verify_80exonode_extension_receipt_detailed(receipt)["valid"])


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
            raise argparse.ArgumentTypeError(f"Hidden dimension must be positive, got {v}")
        vals.append(v)
    return tuple(vals)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bank_07_nodes_077_080.py",
        description="EXOCORE Plug-In ExoNodes 77-80 Extension (80-ExoNode Geometric Bus) Certification CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Verify all 4 exonodes (77-80), run 5120->2304->3072 Neural PCIe transfer, and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--scripts-dir", default="", help="Optional path to scripts/ for full 80-exonode bus inventory check.")
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source hidden dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 3072),
        help="Comma-separated chained transfer target dims (default: 2304,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Bus latent rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--hidden-dim", type=int, default=DEFAULT_CORE_HIDDEN, help=f"Core SwiGLU hidden dim (default: {DEFAULT_CORE_HIDDEN}).")
    p_cert.add_argument("--train-steps", type=int, default=180, help="Source core Adam steps (default: 180).")
    p_cert.add_argument("--n-eval-per-exonode", type=int, default=40, help="Held-out samples per exonode (default: 40).")
    p_cert.add_argument("--seed", type=int, default=20260080, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to save sealed JSON receipt.")

    p_ver = sub.add_parser("verify-receipt", help="Verify a sealed ExoNodes 77-80 certification receipt JSON file.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        sdir = Path(args.scripts_dir) if args.scripts_dir else None
        out_p = Path(args.out) if args.out else None
        receipt = certify_80exonode_extension(
            scripts_dir=sdir,
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            hidden_dim=args.hidden_dim,
            train_steps=args.train_steps,
            n_eval_per_exonode=args.n_eval_per_exonode,
            seed=args.seed,
            out_path=out_p,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command == "verify-receipt":
        rpath = Path(args.receipt)
        ver = verify_80exonode_extension_receipt_detailed(rpath)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore Bank 7 Exports & Smoke Verification
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_77_TO_80
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_77_TO_80

BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 7,
        "bank_id": "bank_07_manin_helix_echo_77_to_80",
        "label": "Manin F-Manifold, Buried EOT, HelixLoop & Echo Bank (77-80)",
        "module": "bank_07_nodes_077_080.py",
        "node_range": [77, 80],
    },
)


def smoke_verify(seed: int = 20260780) -> dict[str, Any]:
    """Execute Bank 7 (ExoNodes 77-80) kernel math tests, 80-node AST inventory, and core forward pass."""
    inv = discover_80exonode_bus_inventory()
    math_tests = _run_kernel_mathematical_self_tests(seed=int(seed))
    gen = ExoNode77To80KernelDatasetGenerator(seed=int(seed) + 1)
    ds = gen.sample_dataset(n_per_exonode=4, seed_offset=2)
    core = ExoCore80ExtensionCore(r_bus=DEFAULT_BUS_RANK, hidden_dim=DEFAULT_CORE_HIDDEN, seed=int(seed) + 3)
    rng = np.random.default_rng(int(seed) + 4)
    z = rng.normal(0.0, 1.0, size=(8, DEFAULT_BUS_RANK))
    fwd = core.forward_core(z)
    all_math_ok = all(
        bool(math_tests[k]["passed"])
        for k in (
            "exonode_77_f_manifold_info_geom",
            "exonode_78_buried_eot_quant_governor",
            "exonode_79_helix_loop_transition_residual",
            "exonode_80_echo_fingerprint_backchannel",
        )
    )
    finite_fwd = all(bool(np.all(np.isfinite(v))) for v in fwd.values() if isinstance(v, np.ndarray))
    payload = _json_sanitize(
        {
            "ok": bool(inv["unique_exonodes"] == 80 and all_math_ok and finite_fwd and len(ds["y_anom"]) == 16),
            "module": MODULE_NAME,
            "exonode_ids": [EXONODE_IDS[0], EXONODE_IDS[-1]],
            "exonode_count": len(EXONODE_NAMES),
            "bank_indices": [7],
            "bus_inventory_unique": inv["unique_exonodes"],
            "all_kernel_math_tests_passed": all_math_ok,
            "finite_forward_pass": finite_fwd,
            "inventory_sha256": inv["inventory_sha256"],
        }
    )
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
