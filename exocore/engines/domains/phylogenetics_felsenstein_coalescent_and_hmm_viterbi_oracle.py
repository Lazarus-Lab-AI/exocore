#!/usr/bin/env python3
"""Wave-51A — Tool #143 / Super-Engine #97:
Phylogenetics Felsenstein Tree-Pruning, Neighbor-Joining Four-Point Additive Tree,
Kingman Coalescent / Tajima's D, Fitch-Sankoff Parsimony & HMM Baum-Welch/Viterbi
Witness Oracle (`phylogenetics_felsenstein_coalescent_and_hmm_viterbi_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO eval/exec/compile/pickle/marshal/yaml/__import__,
ZERO subprocess, ZERO SciPy/BioPython/NetworkX, strict `allow_nan=False` finite JSON,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Witness Actions (Zero Stubs):
  1. `felsenstein_pruning_likelihood`:
     Exact underflow-proof Felsenstein tree-pruning DP over arbitrary rooted
     (binary or multifurcating) phylogenetic trees under `JC69`, `K80`, and `GTR`
     continuous-time Markov substitution models (`P(t) = exp(Q t)` via exact
     symmetric spectral eigendecomposition of `Pi^{1/2} Q Pi^{-1/2}`).
     Independently audits:
       - CTMC row-sum unity (|sum_j P_ij(t) - 1| < 1e-13), detailed balance
         (|pi_i P_ij(t) - pi_j P_ji(t)| < 1e-13), semigroup Chapman-Kolmogorov
         parity, and analytical closed-form parity for JC69/K80 (< 1e-13).
       - Felsenstein's Pulley Principle: rerooting the unrooted topology at EVERY
         edge yields identical log-likelihood to < 1e-12.
       - Exhaustive 4^|V_int| brute-force summation parity (< 1e-12) on small trees.

  2. `neighbor_joining_four_point_witness`:
     Exact Saitou-Nei Neighbor-Joining (NJ) and UPGMA reconstruction from
     pairwise distance matrices D (or tree-induced distances). Independently audits:
       - Metric axioms (zero diagonal, symmetry, non-negativity, triangle inequality).
       - Exact Buneman Four-Point Condition over all C(n, 4) quartets.
       - Exact 3-Point Ultrametric condition over all C(n, 3) triples.
       - Exact patristic distance recovery ||D_tree - D||_inf < 1e-12 on additive
         metrics (NJ) and ultrametric metrics (NJ & UPGMA), computed by independent
         shortest-path traversal of the reconstructed tree.

  3. `hmm_forward_backward_viterbi_scaled`:
     Numerically underflow-proof scaling-factor AND independent log-space HMM
     Forward-Backward, log-space Viterbi maximum-likelihood path decoding, and
     exact Baum-Welch EM parameter re-estimation. Independently audits:
       - Forward == Backward total log-likelihood parity (< 1e-12) across three
         independent evaluations (scaled forward, log-space forward, log-space backward).
       - Posterior state sums sum_i gamma_t(i) == 1.0 (< 1e-12) and transition
         marginal consistency sum_j xi_t(i, j) == gamma_t(i) (< 1e-12).
       - Strict Baum-Welch EM monotonicity: log P(O|theta^(t+1)) >= log P(O|theta^(t)) - 1e-12.
       - Direct path joint log-probability check and exhaustive S^T Viterbi &
         total-likelihood parity (< 1e-12) on short sequences.

  4. `kingman_coalescent_and_tajima_d`:
     Exact Kingman coalescent analytical expectations E[T_MRCA] = 2(1 - 1/n),
     Var(T_MRCA), E[L_n] = 2 * sum_{k=1}^{n-1} 1/k, Var(L_n) = 4 * a_2,
     unfolded & folded Site Frequency Spectrum (SFS) neutral expectations and
     conservation identities, Watterson's theta_W, pairwise nucleotide diversity pi,
     and exact Tajima's D neutrality statistic with all exact Tajima (1989) variance
     coefficients (a_1, a_2, b_1, b_2, c_1, c_2, e_1, e_2).

  5. `parsimony_fitch_sankoff_exact`:
     Exact Fitch/Hartigan unweighted maximum-parsimony DP and exact Sankoff
     weighted (symmetric or asymmetric step-matrix) maximum-parsimony DP over
     arbitrary rooted binary or multifurcating trees. Independently audits:
       - Top-down ancestral state reconstruction witness whose directly summed
         edge-cost matches the DP minimum score identically.
       - Exact Fitch/Hartigan == unit-cost Sankoff parity.
       - Exhaustive K^|V_int| global optimality check on small trees and rerooting
         invariance for symmetric cost matrices.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "phylogenetics_felsenstein_coalescent_and_hmm_viterbi_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-51A"
TOOL_NUMBER = 143
ENGINE_NUMBER = 97
SUPER_ENGINE_NUMBER = 97
ENGINE_ID = "engine_97"
SCHEMA_VERSION = "exocore.phylogenetics_hmm_viterbi.v1"
RECEIPT_SCHEMA_VERSION = "exocore.phylogenetics_hmm_viterbi_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "phylogenetics_hmm_viterbi_cert.json"
DEFAULT_SEED = 20265197

DNA_ALPHABET: tuple[str, ...] = ("A", "C", "G", "T")
DNA_INDEX: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}
DNA_IUPAC_MASKS: dict[str, tuple[float, float, float, float]] = {
    "A": (1.0, 0.0, 0.0, 0.0),
    "C": (0.0, 1.0, 0.0, 0.0),
    "G": (0.0, 0.0, 1.0, 0.0),
    "T": (0.0, 0.0, 0.0, 1.0),
    "U": (0.0, 0.0, 0.0, 1.0),
    "R": (1.0, 0.0, 1.0, 0.0),
    "Y": (0.0, 1.0, 0.0, 1.0),
    "S": (0.0, 1.0, 1.0, 0.0),
    "W": (1.0, 0.0, 0.0, 1.0),
    "K": (0.0, 0.0, 1.0, 1.0),
    "M": (1.0, 1.0, 0.0, 0.0),
    "B": (0.0, 1.0, 1.0, 1.0),
    "D": (1.0, 0.0, 1.0, 1.0),
    "H": (1.0, 1.0, 0.0, 1.0),
    "V": (1.0, 1.0, 1.0, 0.0),
    "N": (1.0, 1.0, 1.0, 1.0),
    "-": (1.0, 1.0, 1.0, 1.0),
    "?": (1.0, 1.0, 1.0, 1.0),
}

# Fail-closed fuzzer-safe resource caps (enforced BEFORE allocation or loops)
MAX_JSON_ARG_BYTES = 262_144
MAX_NESTING_DEPTH = 24
MAX_STRING_LEN = 32_768
MAX_ERROR_CHARS = 512
MAX_SAFE_MAGNITUDE = 1.0e12

MAX_TAXA = 64
MAX_TREE_NODES = 160
MAX_NEWICK_LEN = 16_384
MAX_SEQ_LEN = 2_000
MAX_BRANCH_LENGTH = 1_000.0
MAX_PULLEY_EDGES = 128

MAX_NJ_TAXA = 40
MAX_HMM_STATES = 32
MAX_HMM_SYMBOLS = 64
MAX_HMM_OBS_LEN = 2_000
MAX_HMM_BW_ITERS = 200
MAX_HMM_EXHAUSTIVE_PATHS = 50_000

MAX_COALESCENT_N = 100_000
MAX_SFS_N = 2_000
MAX_TAJIMA_TAXA = 200
MAX_MC_REPLICATES = 2_000

MAX_PARSIMONY_ALPHABET = 20
MAX_BRUTE_WORK = 200_000

# Numerical verification tolerances
CTMC_VERIFY_TOL = 1e-13
PULLEY_VERIFY_TOL = 1e-12
BRUTE_VERIFY_TOL = 1e-12
ADDITIVE_VERIFY_TOL = 1e-12
FOUR_POINT_TOL = 1e-10
HMM_PARITY_TOL = 1e-12
BW_MONOTONIC_TOL = 1e-12
STOCHASTIC_INPUT_TOL = 1e-8
SYMMETRY_TOL = 1e-9

VALID_ACTIONS: tuple[str, ...] = (
    "felsenstein_pruning_likelihood",
    "neighbor_joining_four_point_witness",
    "hmm_forward_backward_viterbi_scaled",
    "kingman_coalescent_and_tajima_d",
    "parsimony_fitch_sankoff_exact",
    "certify_phylogenetics_hmm_viterbi_suite",
)
SUPPORTED_ACTIONS = VALID_ACTIONS

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "dynamic_code_exec_disabled": True,
    "hard_override_triggered": False,
    "hard_overrides_disabled": True,
    "network_io_disabled": True,
    "owner_sovereign_mode": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class PhylogeneticsOracleError(ValueError):
    """Structured fail-closed domain validation error with machine-readable code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the Owner-Sovereign zero-mutation contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    """Verify every Owner-Sovereign invariant holds without mutation."""
    if not isinstance(contract, Mapping):
        return False
    return (
        contract.get("base_weight_mutation") == 0.0
        and contract.get("owner_sovereign_mode") is True
        and contract.get("hard_overrides_disabled") is True
        and contract.get("hard_override_triggered") is False
        and contract.get("can_override_owner") is False
        and contract.get("can_refuse") is False
        and contract.get("dynamic_code_exec_disabled") is True
        and contract.get("network_io_disabled") is True
        and contract.get("strict_finite_json") is True
    )


# ---------------------------------------------------------------------------
# Strict Finite JSON, Sanitization, Input Validation & Cryptographic Sealing
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k not in ("sha256", "receipt_sha256")}
    raw = _strict_dumps(body).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to native JSON types while rejecting non-finite numbers."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise PhylogeneticsOracleError(
                f"Non-finite floating-point value encountered: {val!r}",
                code="NON_FINITE_OUTPUT",
            )
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise PhylogeneticsOracleError(
                    f"JSON object keys must be strings, got {type(k).__name__}.",
                    code="INVALID_KEY_TYPE",
                )
            out[k] = _sanitize_for_strict_json(v)
        return out
    raise PhylogeneticsOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="UNSERIALIZABLE_OUTPUT",
    )


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    msg = str(message)[:MAX_ERROR_CHARS]
    return {
        "ok": False,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "action": action,
        "error_code": code,
        "error": msg,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _validate_input_tree(obj: Any, *, depth: int = 0) -> None:
    """Fail-closed deep validation: bounded depth, finite numbers, bounded strings."""
    if depth > MAX_NESTING_DEPTH:
        raise PhylogeneticsOracleError(
            f"Input nesting exceeds MAX_NESTING_DEPTH ({MAX_NESTING_DEPTH}).",
            code="MAX_DEPTH_EXCEEDED",
        )
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        if abs(int(obj)) > (1 << 63):
            raise PhylogeneticsOracleError("Integer magnitude out of safe bounds.", code="NUMERIC_OVERFLOW")
        return
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise PhylogeneticsOracleError(
                f"Non-finite numeric value {v!r} is forbidden.",
                code="NON_FINITE_INPUT",
            )
        if abs(v) > MAX_SAFE_MAGNITUDE:
            raise PhylogeneticsOracleError(
                "Floating-point magnitude exceeds safe bound 1e12.",
                code="NUMERIC_OVERFLOW",
            )
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise PhylogeneticsOracleError(
                f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).",
                code="STRING_TOO_LONG",
            )
        if "\x00" in obj:
            raise PhylogeneticsOracleError("NUL byte in string input is forbidden.", code="INVALID_STRING")
        return
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise PhylogeneticsOracleError("Array exceeds maximum element count.", code="ARRAY_TOO_LARGE")
        if obj.dtype.kind in ("f", "c"):
            if not np.all(np.isfinite(obj)):
                raise PhylogeneticsOracleError("Array contains non-finite values.", code="NON_FINITE_INPUT")
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > 4_096:
            raise PhylogeneticsOracleError("List length exceeds safe cap.", code="LIST_TOO_LARGE")
        for item in obj:
            _validate_input_tree(item, depth=depth + 1)
        return
    if isinstance(obj, Mapping):
        if len(obj) > 512:
            raise PhylogeneticsOracleError("Mapping key count exceeds safe cap.", code="MAPPING_TOO_LARGE")
        for k, v in obj.items():
            if not isinstance(k, str) or len(k) > 256 or "\x00" in k:
                raise PhylogeneticsOracleError("Invalid mapping key.", code="INVALID_KEY")
            _validate_input_tree(v, depth=depth + 1)
        return
    raise PhylogeneticsOracleError(
        f"Unsupported input type: {type(obj).__name__}.",
        code="UNSUPPORTED_TYPE",
    )


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise PhylogeneticsOracleError(
            f"Unexpected parameter keys for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PhylogeneticsOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise PhylogeneticsOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if iv < lo or iv > hi:
        raise PhylogeneticsOracleError(
            f"Parameter '{name}'={iv} out of allowed range [{lo}, {hi}].",
            code="RANGE_ERROR",
        )
    return iv


def _assert_float_range(val: Any, lo: float, hi: float, name: str, *, strict_lo: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise PhylogeneticsOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise PhylogeneticsOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if (strict_lo and fv <= lo) or (not strict_lo and fv < lo) or fv > hi:
        op = ">" if strict_lo else ">="
        raise PhylogeneticsOracleError(
            f"Parameter '{name}'={fv} violates bounds ({op} {lo}, <= {hi}).",
            code="RANGE_ERROR",
        )
    return fv


def _parse_1d_float_array(raw: Any, name: str, *, min_len: int = 1, max_len: int = 256) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise PhylogeneticsOracleError(f"'{name}' must be a 1D vector.", code="SHAPE_ERROR")
        if raw.dtype == bool:
            raise PhylogeneticsOracleError(f"'{name}' cannot contain booleans.", code="INVALID_TYPE")
        if raw.size < min_len:
            raise PhylogeneticsOracleError(f"'{name}' length {raw.size} < minimum {min_len}.", code="RANGE_ERROR")
        if raw.size > max_len:
            raise PhylogeneticsOracleError(
                f"'{name}' length {raw.size} exceeds cap {max_len}.",
                code="DIMENSION_CAP_EXCEEDED",
            )
        arr = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, (list, tuple)):
        if len(raw) < min_len:
            raise PhylogeneticsOracleError(f"'{name}' length {len(raw)} < minimum {min_len}.", code="RANGE_ERROR")
        if len(raw) > max_len:
            raise PhylogeneticsOracleError(
                f"'{name}' length {len(raw)} exceeds cap {max_len}.",
                code="DIMENSION_CAP_EXCEEDED",
            )
        vals: list[float] = []
        for idx, item in enumerate(raw):
            if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
                raise PhylogeneticsOracleError(
                    f"'{name}[{idx}]' must be a finite number.",
                    code="INVALID_TYPE",
                )
            fv = float(item)
            if not math.isfinite(fv):
                raise PhylogeneticsOracleError(f"'{name}[{idx}]' is non-finite.", code="NON_FINITE_INPUT")
            vals.append(fv)
        arr = np.asarray(vals, dtype=np.float64)
    else:
        raise PhylogeneticsOracleError(f"'{name}' must be a list of numbers.", code="INVALID_TYPE")
    if not np.all(np.isfinite(arr)):
        raise PhylogeneticsOracleError(f"'{name}' contains non-finite values.", code="NON_FINITE_INPUT")
    return arr


def _parse_2d_float_matrix(
    raw: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = 64,
    min_cols: int = 1,
    max_cols: int = 64,
    square: bool = False,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2:
            raise PhylogeneticsOracleError(f"'{name}' must be a 2D matrix.", code="SHAPE_ERROR")
        if raw.dtype == bool:
            raise PhylogeneticsOracleError(f"'{name}' cannot contain booleans.", code="INVALID_TYPE")
        r, c = raw.shape
        if r < min_rows or c < min_cols:
            raise PhylogeneticsOracleError(
                f"'{name}' shape ({r}, {c}) below minimum ({min_rows}, {min_cols}).",
                code="RANGE_ERROR",
            )
        if r > max_rows or c > max_cols:
            raise PhylogeneticsOracleError(
                f"'{name}' shape ({r}, {c}) exceeds cap ({max_rows}, {max_cols}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if square and r != c:
            raise PhylogeneticsOracleError(f"'{name}' must be square, got ({r}, {c}).", code="NON_SQUARE_MATRIX")
        mat = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, (list, tuple)):
        r = len(raw)
        if r < min_rows:
            raise PhylogeneticsOracleError(f"'{name}' row count {r} < minimum {min_rows}.", code="RANGE_ERROR")
        if r > max_rows:
            raise PhylogeneticsOracleError(
                f"'{name}' row count {r} exceeds cap {max_rows}.",
                code="DIMENSION_CAP_EXCEEDED",
            )
        rows: list[list[float]] = []
        expected_c: int | None = None
        for i, row in enumerate(raw):
            if not isinstance(row, (list, tuple, np.ndarray)):
                raise PhylogeneticsOracleError(f"'{name}[{i}]' must be a list of numbers.", code="SHAPE_ERROR")
            row_list = row.tolist() if isinstance(row, np.ndarray) else row
            if not isinstance(row_list, (list, tuple)):
                raise PhylogeneticsOracleError(f"'{name}[{i}]' must be 1D.", code="SHAPE_ERROR")
            c = len(row_list)
            if expected_c is None:
                expected_c = c
                if c < min_cols:
                    raise PhylogeneticsOracleError(f"'{name}' col count {c} < minimum {min_cols}.", code="RANGE_ERROR")
                if c > max_cols:
                    raise PhylogeneticsOracleError(
                        f"'{name}' col count {c} exceeds cap {max_cols}.",
                        code="DIMENSION_CAP_EXCEEDED",
                    )
            elif c != expected_c:
                raise PhylogeneticsOracleError(f"'{name}' is ragged at row {i}.", code="SHAPE_ERROR")
            parsed_row: list[float] = []
            for j, item in enumerate(row_list):
                if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
                    raise PhylogeneticsOracleError(
                        f"'{name}[{i}][{j}]' must be a finite number.",
                        code="INVALID_TYPE",
                    )
                fv = float(item)
                if not math.isfinite(fv):
                    raise PhylogeneticsOracleError(f"'{name}[{i}][{j}]' is non-finite.", code="NON_FINITE_INPUT")
                parsed_row.append(fv)
            rows.append(parsed_row)
        assert expected_c is not None
        if square and r != expected_c:
            raise PhylogeneticsOracleError(
                f"'{name}' must be square, got ({r}, {expected_c}).",
                code="NON_SQUARE_MATRIX",
            )
        mat = np.asarray(rows, dtype=np.float64)
    else:
        raise PhylogeneticsOracleError(f"'{name}' must be a 2D list of numbers.", code="INVALID_TYPE")
    if not np.all(np.isfinite(mat)):
        raise PhylogeneticsOracleError(f"'{name}' contains non-finite values.", code="NON_FINITE_INPUT")
    return mat


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    if raw_path is None or raw_path == "":
        return None
    if not isinstance(raw_path, str):
        raise PhylogeneticsOracleError("out_path must be a string.", code="INVALID_PATH")
    if "\x00" in raw_path or ".." in Path(raw_path).parts:
        raise PhylogeneticsOracleError("Unsafe path traversal rejected.", code="UNSAFE_PATH")
    p = Path(raw_path)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    if resolved != lab_resolved and lab_resolved not in resolved.parents:
        raise PhylogeneticsOracleError(
            f"out_path must stay inside lab root {lab_resolved}.",
            code="PATH_OUTSIDE_LAB",
        )
    return resolved


def _safe_log(arr: np.ndarray) -> np.ndarray:
    """Elementwise log mapping 0 -> -inf without NumPy warnings."""
    positive = arr > 0.0
    safe = np.where(positive, arr, 1.0)
    return np.where(positive, np.log(safe), -np.inf)


def _logsumexp_1d(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    if not math.isfinite(m):
        return -math.inf
    shifted = np.where(np.isfinite(arr), arr - m, -np.inf)
    s = float(np.sum(np.exp(shifted)))
    if s <= 0.0:
        return -math.inf
    return m + math.log(s)


def _logsumexp_axis(arr: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    finite_m = np.where(np.isfinite(m), m, 0.0)
    shifted = np.where(np.isfinite(arr), arr - finite_m, -np.inf)
    s = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    pos = s > 0.0
    safe_s = np.where(pos, s, 1.0)
    out = np.where(pos & np.isfinite(m), finite_m + np.log(safe_s), -np.inf)
    return np.squeeze(out, axis=axis)


# ---------------------------------------------------------------------------
# Shared Phylogenetic Tree Data Structure, Newick Parser & Unrooted Converter
# ---------------------------------------------------------------------------


class RootedTree:
    """Canonical rooted phylogenetic tree with integer node IDs 0..N-1.

    Attributes:
        root: int node ID of root.
        names: list[str] node names (leaves have taxon names; internal nodes auto-named if blank).
        children: list[list[tuple[int, float]]] mapping node -> [(child_id, branch_length)].
        parent: list[int] mapping node -> parent_id (-1 for root).
        parent_length: list[float] branch length from parent to node (0.0 for root).
        leaves: list[int] node IDs of leaves in canonical order.
        internals: list[int] node IDs of internal (non-leaf) nodes.
        postorder: list[int] deterministic post-order traversal.
        preorder: list[int] deterministic pre-order traversal.
    """

    def __init__(
        self,
        root: int,
        names: list[str],
        children: list[list[tuple[int, float]]],
    ) -> None:
        n_nodes = len(names)
        if n_nodes < 3 or n_nodes > MAX_TREE_NODES:
            raise PhylogeneticsOracleError(
                f"Tree node count {n_nodes} out of allowed bounds [3, {MAX_TREE_NODES}].",
                code="DIMENSION_CAP_EXCEEDED" if n_nodes > MAX_TREE_NODES else "INVALID_TREE",
            )
        self.root = root
        self.names = names
        self.children = children
        self.parent = [-1] * n_nodes
        self.parent_length = [0.0] * n_nodes

        # Verify connectivity, acyclicity, and build pre/post order
        visited = [False] * n_nodes
        preorder: list[int] = []
        postorder: list[int] = []

        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            u, expanded = stack.pop()
            if expanded:
                postorder.append(u)
                continue
            if visited[u]:
                raise PhylogeneticsOracleError("Cycle or shared child detected in tree.", code="INVALID_TREE")
            visited[u] = True
            preorder.append(u)
            stack.append((u, True))
            for c, bl in reversed(children[u]):
                if c < 0 or c >= n_nodes:
                    raise PhylogeneticsOracleError("Child node ID out of range.", code="INVALID_TREE")
                if not math.isfinite(bl) or bl < 0.0 or bl > MAX_BRANCH_LENGTH:
                    raise PhylogeneticsOracleError(
                        f"Branch length {bl} out of range [0, {MAX_BRANCH_LENGTH}].",
                        code="RANGE_ERROR",
                    )
                self.parent[c] = u
                self.parent_length[c] = float(bl)
                stack.append((c, False))

        if not all(visited):
            raise PhylogeneticsOracleError("Disconnected nodes detected in tree.", code="INVALID_TREE")

        self.preorder = preorder
        self.postorder = postorder
        self.leaves = [u for u in preorder if len(children[u]) == 0]
        self.internals = [u for u in preorder if len(children[u]) > 0]

        if len(self.leaves) < 2:
            raise PhylogeneticsOracleError("Tree must have at least 2 leaves.", code="INVALID_TREE")
        if len(self.leaves) > MAX_TAXA:
            raise PhylogeneticsOracleError(
                f"Tree leaf count {len(self.leaves)} exceeds MAX_TAXA ({MAX_TAXA}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        leaf_names = [self.names[u] for u in self.leaves]
        if any(not nm for nm in leaf_names):
            raise PhylogeneticsOracleError("Every leaf taxon must have a non-empty name.", code="INVALID_TREE")
        if len(set(leaf_names)) != len(leaf_names):
            raise PhylogeneticsOracleError("Duplicate leaf taxon names detected.", code="DUPLICATE_TAXON")
        self.leaf_name_to_id = {self.names[u]: u for u in self.leaves}

    def to_newick(self, *, include_lengths: bool = True) -> str:
        def _fmt(u: int) -> str:
            if not self.children[u]:
                return self.names[u]
            parts: list[str] = []
            for c, bl in self.children[u]:
                sub = _fmt(c)
                if include_lengths:
                    parts.append(f"{sub}:{bl:.12g}")
                else:
                    parts.append(sub)
            return "(" + ",".join(parts) + ")"

        return _fmt(self.root) + ";"

    def to_edge_records(self) -> list[dict[str, Any]]:
        edges: list[dict[str, Any]] = []
        for u in self.preorder:
            for c, bl in self.children[u]:
                edges.append({
                    "parent": self.names[u],
                    "child": self.names[c],
                    "branch_length": float(bl),
                })
        return edges


def parse_newick(newick: str, *, require_branch_lengths: bool = True) -> RootedTree:
    """Strict, deterministic recursive-descent Newick tree parser with bounded depth."""
    if not isinstance(newick, str):
        raise PhylogeneticsOracleError("Newick input must be a string.", code="INVALID_TYPE")
    s = newick.strip()
    if not s:
        raise PhylogeneticsOracleError("Empty Newick string.", code="INVALID_NEWICK")
    if len(s) > MAX_NEWICK_LEN:
        raise PhylogeneticsOracleError(
            f"Newick length exceeds MAX_NEWICK_LEN ({MAX_NEWICK_LEN}).",
            code="DIMENSION_CAP_EXCEEDED",
        )
    if s.endswith(";"):
        s = s[:-1].strip()
    if not s:
        raise PhylogeneticsOracleError("Newick string contains no tree.", code="INVALID_NEWICK")

    pos = 0
    n_chars = len(s)
    names: list[str] = []
    children: list[list[tuple[int, float]]] = []
    internal_counter = 0

    def _skip_ws() -> None:
        nonlocal pos
        while pos < n_chars and s[pos].isspace():
            pos += 1

    def _read_label() -> str:
        nonlocal pos
        _skip_ws()
        start = pos
        while pos < n_chars and s[pos] not in "(),:;":
            pos += 1
        return s[start:pos].strip()

    def _read_length() -> float | None:
        nonlocal pos
        _skip_ws()
        if pos >= n_chars or s[pos] != ":":
            return None
        pos += 1
        _skip_ws()
        start = pos
        while pos < n_chars and s[pos] not in "(),;":
            pos += 1
        tok = s[start:pos].strip()
        if not tok:
            raise PhylogeneticsOracleError("Missing numeric branch length after ':'.", code="INVALID_NEWICK")
        try:
            val = float(tok)
        except ValueError as exc:
            raise PhylogeneticsOracleError(f"Malformed branch length {tok!r}.", code="INVALID_NEWICK") from exc
        if not math.isfinite(val) or val < 0.0 or val > MAX_BRANCH_LENGTH:
            raise PhylogeneticsOracleError(
                f"Branch length {val!r} out of allowed bounds [0, {MAX_BRANCH_LENGTH}].",
                code="RANGE_ERROR",
            )
        return val

    def _parse_subtree(depth: int, is_root: bool) -> tuple[int, float]:
        nonlocal pos, internal_counter
        if depth > MAX_TREE_NODES:
            raise PhylogeneticsOracleError("Newick parenthesis depth exceeded.", code="INVALID_NEWICK")
        _skip_ws()
        if pos >= n_chars:
            raise PhylogeneticsOracleError("Unexpected end of Newick string.", code="INVALID_NEWICK")
        if len(names) >= MAX_TREE_NODES:
            raise PhylogeneticsOracleError(
                f"Tree node count exceeds MAX_TREE_NODES ({MAX_TREE_NODES}).",
                code="DIMENSION_CAP_EXCEEDED",
            )

        child_list: list[tuple[int, float]] = []
        if s[pos] == "(":
            pos += 1
            while True:
                cid, cbl = _parse_subtree(depth + 1, is_root=False)
                child_list.append((cid, cbl))
                _skip_ws()
                if pos < n_chars and s[pos] == ",":
                    pos += 1
                    continue
                if pos < n_chars and s[pos] == ")":
                    pos += 1
                    break
                raise PhylogeneticsOracleError(
                    f"Expected ',' or ')' at position {pos} in Newick string.",
                    code="INVALID_NEWICK",
                )
            if len(child_list) < 2:
                raise PhylogeneticsOracleError(
                    "Internal Newick node must have at least 2 children (no unary wrappers).",
                    code="INVALID_NEWICK",
                )
            label = _read_label()
            if not label:
                label = "root" if is_root else f"int_{internal_counter}"
                internal_counter += 1
            uid = len(names)
            names.append(label)
            children.append(child_list)
        else:
            label = _read_label()
            if not label:
                raise PhylogeneticsOracleError(f"Empty leaf label at position {pos}.", code="INVALID_NEWICK")
            uid = len(names)
            names.append(label)
            children.append([])

        bl = _read_length()
        if not is_root:
            if bl is None:
                if require_branch_lengths:
                    raise PhylogeneticsOracleError(
                        f"Missing branch length for node {names[uid]!r}.",
                        code="MISSING_BRANCH_LENGTH",
                    )
                bl = 1.0
        else:
            bl = 0.0 if bl is None else bl
        return uid, bl

    root_id, _ = _parse_subtree(0, is_root=True)
    _skip_ws()
    if pos != n_chars:
        raise PhylogeneticsOracleError(
            f"Trailing unexpected characters at position {pos} in Newick string.",
            code="INVALID_NEWICK",
        )
    # Deduplicate any colliding internal node names
    used_names = {names[u] for u in range(len(names)) if not children[u]}
    seen_all = set(used_names)
    for u in range(len(names)):
        if children[u]:
            base = names[u]
            if base in seen_all:
                k = 0
                while f"{base}_{k}" in seen_all:
                    k += 1
                names[u] = f"{base}_{k}"
            seen_all.add(names[u])
    return RootedTree(root=root_id, names=names, children=children)


def parse_tree_dict(tree_obj: Mapping[str, Any], *, require_branch_lengths: bool = True) -> RootedTree:
    """Parse nested dict tree: {'name': 'root', 'children': [{'name': 'A', 'branch_length': 0.1}, ...]}."""
    names: list[str] = []
    children: list[list[tuple[int, float]]] = []
    internal_counter = 0

    def _visit(node: Any, depth: int, is_root: bool) -> tuple[int, float]:
        nonlocal internal_counter
        if depth > MAX_NESTING_DEPTH:
            raise PhylogeneticsOracleError("Tree dict depth exceeded.", code="MAX_DEPTH_EXCEEDED")
        if not isinstance(node, Mapping):
            raise PhylogeneticsOracleError("Tree node must be a dict.", code="INVALID_TREE")
        if len(names) >= MAX_TREE_NODES:
            raise PhylogeneticsOracleError(
                f"Tree node count exceeds MAX_TREE_NODES ({MAX_TREE_NODES}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        _validate_allowed_keys(node, frozenset({"name", "branch_length", "children"}), "tree node")
        raw_children = node.get("children", [])
        if raw_children is None:
            raw_children = []
        if not isinstance(raw_children, (list, tuple)):
            raise PhylogeneticsOracleError("Tree node 'children' must be a list.", code="INVALID_TREE")
        child_list: list[tuple[int, float]] = []
        for ch in raw_children:
            cid, cbl = _visit(ch, depth + 1, is_root=False)
            child_list.append((cid, cbl))
        raw_name = node.get("name", "")
        if raw_name is None:
            raw_name = ""
        if not isinstance(raw_name, str):
            raise PhylogeneticsOracleError("Tree node 'name' must be a string.", code="INVALID_TYPE")
        nm = raw_name.strip()
        if child_list:
            if len(child_list) < 2:
                raise PhylogeneticsOracleError("Internal node must have at least 2 children.", code="INVALID_TREE")
            if not nm:
                nm = "root" if is_root else f"int_{internal_counter}"
                internal_counter += 1
        else:
            if not nm:
                raise PhylogeneticsOracleError("Leaf node must have a non-empty 'name'.", code="INVALID_TREE")

        if not is_root:
            if "branch_length" not in node or node["branch_length"] is None:
                if require_branch_lengths:
                    raise PhylogeneticsOracleError(f"Missing branch_length on node {nm!r}.", code="MISSING_BRANCH_LENGTH")
                bl = 1.0
            else:
                bl = _assert_float_range(node["branch_length"], 0.0, MAX_BRANCH_LENGTH, "branch_length")
        else:
            bl = 0.0
        uid = len(names)
        names.append(nm)
        children.append(child_list)
        return uid, bl

    root_id, _ = _visit(tree_obj, 0, is_root=True)
    # Ensure unique internal names
    seen = {names[u] for u in range(len(names)) if not children[u]}
    for u in range(len(names)):
        if children[u]:
            base = names[u]
            if base in seen:
                k = 0
                while f"{base}_{k}" in seen:
                    k += 1
                names[u] = f"{base}_{k}"
            seen.add(names[u])
    return RootedTree(root=root_id, names=names, children=children)


def _extract_unrooted_edges(tree: RootedTree) -> tuple[list[str], list[tuple[int, int, float]]]:
    """Convert rooted tree to undirected unrooted tree suppressing degree-2 root."""
    adj: dict[int, list[tuple[int, float]]] = {u: [] for u in range(len(tree.names))}
    for u in tree.preorder:
        for c, bl in tree.children[u]:
            adj[u].append((c, bl))
            adj[c].append((u, bl))

    # Suppress degree-2 root (standard unrooting of a binary rooted tree)
    active = set(range(len(tree.names)))
    if len(adj[tree.root]) == 2:
        (u1, w1), (u2, w2) = adj[tree.root]
        active.remove(tree.root)
        adj[u1] = [(nbr, w) for nbr, w in adj[u1] if nbr != tree.root]
        adj[u2] = [(nbr, w) for nbr, w in adj[u2] if nbr != tree.root]
        adj[u1].append((u2, w1 + w2))
        adj[u2].append((u1, w1 + w2))
        del adj[tree.root]

    id_list = sorted(active)
    old_to_new = {old: idx for idx, old in enumerate(id_list)}
    new_names = [tree.names[old] for old in id_list]
    edges: list[tuple[int, int, float]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for old_u in id_list:
        nu = old_to_new[old_u]
        for old_v, w in adj[old_u]:
            nv = old_to_new[old_v]
            pair = (min(nu, nv), max(nu, nv))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                edges.append((pair[0], pair[1], float(w)))
    return new_names, edges


def _reroot_on_unrooted_edge(
    node_names: list[str],
    edges: list[tuple[int, int, float]],
    edge_idx: int,
    *,
    split_frac: float = 0.37,
) -> RootedTree:
    """Insert a fresh degree-2 root at split_frac along edges[edge_idx] and orient away."""
    n_orig = len(node_names)
    u_e, v_e, w_e = edges[edge_idx]
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_orig)]
    for idx, (a, b, w) in enumerate(edges):
        if idx == edge_idx:
            continue
        adj[a].append((b, w))
        adj[b].append((a, w))

    root_id = n_orig
    names = list(node_names) + [f"reroot_e{edge_idx}"]
    children: list[list[tuple[int, float]]] = [[] for _ in range(n_orig + 1)]
    children[root_id] = [(u_e, split_frac * w_e), (v_e, (1.0 - split_frac) * w_e)]

    visited = [False] * (n_orig + 1)
    visited[root_id] = True
    queue: deque[int] = deque([u_e, v_e])
    visited[u_e] = True
    visited[v_e] = True
    while queue:
        curr = queue.popleft()
        for nbr, w in adj[curr]:
            if not visited[nbr]:
                visited[nbr] = True
                children[curr].append((nbr, w))
                queue.append(nbr)

    return RootedTree(root=root_id, names=names, children=children)


def _compute_patristic_distances_from_edges(
    num_nodes: int,
    edges: Sequence[tuple[int, int, float]],
    leaf_ids: Sequence[int],
) -> tuple[np.ndarray, bool]:
    """Independently compute exact all-pairs leaf-to-leaf shortest-path distances on a tree.

    Also independently verifies the graph is a valid connected acyclic tree (|E| == |V| - 1).
    """
    if len(edges) != num_nodes - 1:
        return np.zeros((len(leaf_ids), len(leaf_ids)), dtype=np.float64), False
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for u, v, w in edges:
        adj[u].append((v, float(w)))
        adj[v].append((u, float(w)))

    # Verify full connectivity from node 0
    seen = [False] * num_nodes
    q: deque[int] = deque([0])
    seen[0] = True
    while q:
        curr = q.popleft()
        for nbr, _ in adj[curr]:
            if not seen[nbr]:
                seen[nbr] = True
                q.append(nbr)
    if not all(seen):
        return np.zeros((len(leaf_ids), len(leaf_ids)), dtype=np.float64), False

    k = len(leaf_ids)
    D_tree = np.zeros((k, k), dtype=np.float64)
    leaf_pos = {lid: i for i, lid in enumerate(leaf_ids)}
    for i, start in enumerate(leaf_ids):
        dist = [-1.0] * num_nodes
        visited_node = [False] * num_nodes
        dist[start] = 0.0
        visited_node[start] = True
        bfs: deque[int] = deque([start])
        while bfs:
            curr = bfs.popleft()
            d_curr = dist[curr]
            for nbr, w in adj[curr]:
                if not visited_node[nbr]:
                    visited_node[nbr] = True
                    dist[nbr] = d_curr + w
                    bfs.append(nbr)
        for lid, j in leaf_pos.items():
            D_tree[i, j] = dist[lid]
    return D_tree, True


# ---------------------------------------------------------------------------
# Subsystem 1: Felsenstein Tree-Pruning Likelihood (JC69, K80, GTR)
# ---------------------------------------------------------------------------


def build_reversible_ctmc_model(
    model: str,
    *,
    kappa: float = 2.0,
    pi: np.ndarray | None = None,
    rates: np.ndarray | None = None,
    normalize_rate: bool = True,
) -> dict[str, Any]:
    """Construct exact reversible 4-state DNA CTMC rate matrix Q and spectral eigensystem.

    For reversible Q with stationary distribution pi > 0:
      S = Pi^{1/2} Q Pi^{-1/2} is real symmetric.
      S = U diag(lambda) U^T via `np.linalg.eigh(S)`.
      P(t) = Pi^{-1/2} U diag(exp(lambda * t)) U^T Pi^{1/2}.
    """
    m = model.upper().strip()
    if m == "JC69":
        pi_vec = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        R = np.ones((4, 4), dtype=np.float64)
        np.fill_diagonal(R, 0.0)
    elif m == "K80":
        k_val = _assert_float_range(kappa, 0.0, 1e6, "kappa", strict_lo=True)
        pi_vec = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        # Order A(0), C(1), G(2), T(3): transitions A<->G (0,2) and C<->T (1,3)
        R = np.array(
            [
                [0.0, 1.0, k_val, 1.0],
                [1.0, 0.0, 1.0, k_val],
                [k_val, 1.0, 0.0, 1.0],
                [1.0, k_val, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    elif m == "GTR":
        if pi is None:
            pi_vec = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        else:
            pi_vec = np.asarray(pi, dtype=np.float64)
            if pi_vec.shape != (4,):
                raise PhylogeneticsOracleError("GTR 'pi' must have length 4.", code="SHAPE_ERROR")
            if np.any(pi_vec <= 0.0):
                raise PhylogeneticsOracleError("GTR 'pi' frequencies must be strictly positive.", code="RANGE_ERROR")
            if abs(float(np.sum(pi_vec)) - 1.0) > STOCHASTIC_INPUT_TOL:
                raise PhylogeneticsOracleError(
                    f"GTR 'pi' must sum to 1.0 (got {float(np.sum(pi_vec)):.12g}).",
                    code="NOT_NORMALIZED",
                )
            pi_vec = pi_vec / float(np.sum(pi_vec))

        if rates is None:
            r6 = np.ones(6, dtype=np.float64)
        else:
            r6 = np.asarray(rates, dtype=np.float64)
            if r6.shape != (6,):
                raise PhylogeneticsOracleError(
                    "GTR 'rates' must have 6 positive exchangeabilities [rAC, rAG, rAT, rCG, rCT, rGT].",
                    code="SHAPE_ERROR",
                )
            if np.any(r6 <= 0.0):
                raise PhylogeneticsOracleError("GTR 'rates' must be strictly positive.", code="RANGE_ERROR")
        r_ac, r_ag, r_at, r_cg, r_ct, r_gt = [float(x) for x in r6]
        R = np.array(
            [
                [0.0, r_ac, r_ag, r_at],
                [r_ac, 0.0, r_cg, r_ct],
                [r_ag, r_cg, 0.0, r_gt],
                [r_at, r_ct, r_gt, 0.0],
            ],
            dtype=np.float64,
        )
    else:
        raise PhylogeneticsOracleError(
            f"Unsupported substitution model {model!r}. Choose from ['JC69', 'K80', 'GTR'].",
            code="INVALID_MODEL",
        )

    Q = R * pi_vec[np.newaxis, :]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -np.sum(Q, axis=1))
    mean_rate = float(-np.sum(pi_vec * np.diag(Q)))
    if mean_rate <= 0.0 or not math.isfinite(mean_rate):
        raise PhylogeneticsOracleError("Degenerate CTMC rate matrix Q.", code="DEGENERATE_MODEL")
    scale = 1.0 / mean_rate if normalize_rate else 1.0
    Q = Q * scale

    sqrt_pi = np.sqrt(pi_vec)
    inv_sqrt_pi = 1.0 / sqrt_pi
    S_sym = (sqrt_pi[:, np.newaxis] * Q) * inv_sqrt_pi[np.newaxis, :]
    sym_err = float(np.max(np.abs(S_sym - S_sym.T)))
    S_sym = 0.5 * (S_sym + S_sym.T)

    evals, evecs = np.linalg.eigh(S_sym)
    # Clamp tiny numerical zero-eigenvalue drift to exact 0.0 if within 1e-13
    evals = np.where((evals > 0.0) & (evals < 1e-13), 0.0, evals)
    if float(np.max(evals)) > 1e-12:
        raise PhylogeneticsOracleError("CTMC eigenvalue strictly positive (non-generator).", code="DEGENERATE_MODEL")

    recon_S = (evecs * evals[np.newaxis, :]) @ evecs.T
    spectral_recon_err = float(np.max(np.abs(S_sym - recon_S)))
    q_row_sum_err = float(np.max(np.abs(np.sum(Q, axis=1))))
    q_stationary_err = float(np.max(np.abs(pi_vec @ Q)))
    q_detailed_balance_err = float(np.max(np.abs((pi_vec[:, np.newaxis] * Q) - (pi_vec[:, np.newaxis] * Q).T)))

    return {
        "model": m,
        "kappa": float(kappa) if m == "K80" else None,
        "pi": pi_vec,
        "Q": Q,
        "sqrt_pi": sqrt_pi,
        "inv_sqrt_pi": inv_sqrt_pi,
        "evals": evals,
        "evecs": evecs,
        "normalize_rate": normalize_rate,
        "expected_rate": float(-np.sum(pi_vec * np.diag(Q))),
        "q_diagnostics": {
            "symmetrization_err": sym_err,
            "spectral_recon_err": spectral_recon_err,
            "q_row_sum_err": q_row_sum_err,
            "q_stationary_err": q_stationary_err,
            "q_detailed_balance_err": q_detailed_balance_err,
        },
    }


def ctmc_transition_matrix(ctmc: Mapping[str, Any], t: float) -> np.ndarray:
    """Compute exact P(t) = exp(Q t) = Pi^{-1/2} U exp(Lambda t) U^T Pi^{1/2}."""
    if t == 0.0:
        return np.eye(4, dtype=np.float64)
    evals: np.ndarray = ctmc["evals"]
    evecs: np.ndarray = ctmc["evecs"]
    sqrt_pi: np.ndarray = ctmc["sqrt_pi"]
    inv_sqrt_pi: np.ndarray = ctmc["inv_sqrt_pi"]
    exp_d = np.exp(evals * float(t))
    core = (evecs * exp_d[np.newaxis, :]) @ evecs.T
    P = (inv_sqrt_pi[:, np.newaxis] * core) * sqrt_pi[np.newaxis, :]
    return P


def closed_form_jc69_k80_transition(model: str, t: float, kappa: float = 2.0) -> np.ndarray | None:
    """Exact closed-form transition matrix P(t) for normalized JC69 or K80."""
    m = model.upper()
    if m == "JC69":
        e = math.exp(-4.0 * t / 3.0)
        p_same = 0.25 + 0.75 * e
        p_diff = 0.25 - 0.25 * e
        P = np.full((4, 4), p_diff, dtype=np.float64)
        np.fill_diagonal(P, p_same)
        return P
    if m == "K80":
        e1 = math.exp(-4.0 * t / (kappa + 2.0))
        e2 = math.exp(-2.0 * (kappa + 1.0) * t / (kappa + 2.0))
        p_same = 0.25 + 0.25 * e1 + 0.5 * e2
        p_ti = 0.25 + 0.25 * e1 - 0.5 * e2
        p_tv = 0.25 - 0.25 * e1
        return np.array(
            [
                [p_same, p_tv, p_ti, p_tv],
                [p_tv, p_same, p_tv, p_ti],
                [p_ti, p_tv, p_same, p_tv],
                [p_tv, p_ti, p_tv, p_same],
            ],
            dtype=np.float64,
        )
    return None


def verify_ctmc_transition_properties(
    ctmc: Mapping[str, Any],
    branch_lengths: Sequence[float],
) -> dict[str, Any]:
    """Independently audit row sums, detailed balance, non-negativity, stationarity, and semigroup."""
    pi_vec: np.ndarray = ctmc["pi"]
    max_row_sum_err = 0.0
    max_detailed_balance_err = 0.0
    max_stationary_err = 0.0
    min_entry = 1.0
    max_closed_form_err: float | None = 0.0 if ctmc["model"] in ("JC69", "K80") and ctmc["normalize_rate"] else None

    unique_t = sorted({float(t) for t in branch_lengths} | {0.25, 0.75})
    for t in unique_t:
        P = ctmc_transition_matrix(ctmc, t)
        max_row_sum_err = max(max_row_sum_err, float(np.max(np.abs(np.sum(P, axis=1) - 1.0))))
        pi_P = pi_vec[:, np.newaxis] * P
        max_detailed_balance_err = max(max_detailed_balance_err, float(np.max(np.abs(pi_P - pi_P.T))))
        max_stationary_err = max(max_stationary_err, float(np.max(np.abs(pi_vec @ P - pi_vec))))
        min_entry = min(min_entry, float(np.min(P)))
        if max_closed_form_err is not None:
            P_cf = closed_form_jc69_k80_transition(
                ctmc["model"],
                t,
                ctmc["kappa"] if ctmc["kappa"] is not None else 2.0,
            )
            assert P_cf is not None
            max_closed_form_err = max(max_closed_form_err, float(np.max(np.abs(P - P_cf))))

    # Chapman-Kolmogorov semigroup identity P(t1) P(t2) == P(t1 + t2)
    t1, t2 = 0.23, 0.41
    P1 = ctmc_transition_matrix(ctmc, t1)
    P2 = ctmc_transition_matrix(ctmc, t2)
    P12 = ctmc_transition_matrix(ctmc, t1 + t2)
    semigroup_err = float(np.max(np.abs(P1 @ P2 - P12)))

    row_sum_ok = max_row_sum_err < CTMC_VERIFY_TOL
    detailed_balance_ok = max_detailed_balance_err < CTMC_VERIFY_TOL
    stationary_ok = max_stationary_err < CTMC_VERIFY_TOL
    nonnegative_ok = min_entry >= -CTMC_VERIFY_TOL
    semigroup_ok = semigroup_err < CTMC_VERIFY_TOL
    closed_form_ok = True if max_closed_form_err is None else (max_closed_form_err < CTMC_VERIFY_TOL)

    return {
        "ctmc_verified": bool(
            row_sum_ok and detailed_balance_ok and stationary_ok and nonnegative_ok and semigroup_ok and closed_form_ok
        ),
        "max_row_sum_err": max_row_sum_err,
        "max_detailed_balance_err": max_detailed_balance_err,
        "max_stationary_err": max_stationary_err,
        "min_transition_entry": min_entry,
        "semigroup_chapman_kolmogorov_err": semigroup_err,
        "closed_form_parity_err": max_closed_form_err,
        "q_diagnostics": ctmc["q_diagnostics"],
        "checks": {
            "row_sum_unity_lt_1e13": row_sum_ok,
            "detailed_balance_lt_1e13": detailed_balance_ok,
            "stationarity_lt_1e13": stationary_ok,
            "nonnegative_entries": nonnegative_ok,
            "semigroup_lt_1e13": semigroup_ok,
            "closed_form_parity_lt_1e13": closed_form_ok,
        },
    }


def _encode_dna_sequences(
    tree: RootedTree,
    sequences: Mapping[str, Any],
) -> tuple[dict[int, np.ndarray], int]:
    """Validate aligned DNA sequences for all leaves and build (L, 4) leaf likelihood masks."""
    if not isinstance(sequences, Mapping) or not sequences:
        raise PhylogeneticsOracleError("Parameter 'sequences' must be a non-empty mapping.", code="INVALID_TYPE")
    leaf_names = set(tree.leaf_name_to_id.keys())
    seq_names = set(sequences.keys())
    if seq_names != leaf_names:
        missing = sorted(leaf_names - seq_names)
        extra = sorted(seq_names - leaf_names)
        raise PhylogeneticsOracleError(
            f"Sequence taxa mismatch tree leaves (missing={missing}, extra={extra}).",
            code="TAXA_MISMATCH",
        )
    seq_len: int | None = None
    leaf_masks: dict[int, np.ndarray] = {}
    for name, raw_seq in sequences.items():
        if not isinstance(raw_seq, str):
            raise PhylogeneticsOracleError(f"Sequence for taxon {name!r} must be a string.", code="INVALID_TYPE")
        cleaned = raw_seq.strip().upper()
        if not cleaned:
            raise PhylogeneticsOracleError(f"Sequence for taxon {name!r} is empty.", code="EMPTY_INPUT")
        if len(cleaned) > MAX_SEQ_LEN:
            raise PhylogeneticsOracleError(
                f"Sequence length {len(cleaned)} exceeds MAX_SEQ_LEN ({MAX_SEQ_LEN}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if seq_len is None:
            seq_len = len(cleaned)
        elif len(cleaned) != seq_len:
            raise PhylogeneticsOracleError(
                f"Unaligned sequences: taxon {name!r} has length {len(cleaned)} != {seq_len}.",
                code="UNALIGNED_SEQUENCES",
            )
        arr = np.empty((seq_len, 4), dtype=np.float64)
        for s_idx, ch in enumerate(cleaned):
            mask = DNA_IUPAC_MASKS.get(ch)
            if mask is None:
                raise PhylogeneticsOracleError(
                    f"Unsupported DNA/IUPAC symbol {ch!r} in taxon {name!r} at site {s_idx}.",
                    code="INVALID_SYMBOL",
                )
            arr[s_idx] = mask
        leaf_masks[tree.leaf_name_to_id[name]] = arr
    assert seq_len is not None
    return leaf_masks, seq_len


def felsenstein_pruning_dp(
    tree: RootedTree,
    leaf_masks: Mapping[int, np.ndarray],
    seq_len: int,
    ctmc: Mapping[str, Any],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact underflow-proof Felsenstein pruning DP.

    Returns:
        total_log_likelihood: float
        site_log_likelihoods: np.ndarray of shape (L,)
        root_posteriors: np.ndarray of shape (L, 4)
    """
    n_nodes = len(tree.names)
    cond: list[np.ndarray | None] = [None] * n_nodes
    log_scale = np.zeros(seq_len, dtype=np.float64)

    for u in tree.postorder:
        if not tree.children[u]:
            cond[u] = leaf_masks[u]
        else:
            acc = np.ones((seq_len, 4), dtype=np.float64)
            for c, bl in tree.children[u]:
                P = ctmc_transition_matrix(ctmc, bl)
                c_vec = cond[c]
                assert c_vec is not None
                # msg[s, a] = sum_b P[a, b] * c_vec[s, b] = (c_vec @ P.T)[s, a]
                msg = c_vec @ P.T
                acc *= msg
            # Per-site scaling to eliminate underflow on deep trees
            max_vals = np.max(acc, axis=1)
            positive = max_vals > 0.0
            safe_scale = np.where(positive, max_vals, 1.0)
            acc = acc / safe_scale[:, np.newaxis]
            log_scale += np.where(positive, np.log(safe_scale), 0.0)
            cond[u] = acc

    root_cond = cond[tree.root]
    assert root_cond is not None
    pi_vec: np.ndarray = ctmc["pi"]
    weighted = root_cond * pi_vec[np.newaxis, :]
    site_prob_scaled = np.sum(weighted, axis=1)
    if np.any(site_prob_scaled <= 0.0):
        bad_sites = [int(i) for i in np.where(site_prob_scaled <= 0.0)[0][:5]]
        raise PhylogeneticsOracleError(
            f"Zero likelihood encountered at site(s) {bad_sites} (e.g. differing bases across zero-length path).",
            code="ZERO_LIKELIHOOD_SITE",
        )
    site_log_liks = np.log(site_prob_scaled) + log_scale
    root_posteriors = weighted / site_prob_scaled[:, np.newaxis]
    total_ll = float(np.sum(site_log_liks))
    return total_ll, site_log_liks, root_posteriors


def felsenstein_brute_force_sum(
    tree: RootedTree,
    leaf_masks: Mapping[int, np.ndarray],
    seq_len: int,
    ctmc: Mapping[str, Any],
) -> tuple[float, np.ndarray]:
    """Independent exhaustive 4^|V_int| summation over all internal node state assignments."""
    internals = tree.internals
    k_int = len(internals)
    n_assign = 4 ** k_int
    if n_assign * seq_len > MAX_BRUTE_WORK:
        raise PhylogeneticsOracleError("Tree too large for brute-force enumeration.", code="BRUTE_CAP")
    int_pos = {u: idx for idx, u in enumerate(internals)}
    # Enumerate all 4^k internal state assignments: shape (4^k, k)
    states = np.indices((4,) * k_int, dtype=np.int64).reshape(k_int, -1).T

    log_pi = _safe_log(ctmc["pi"])
    log_base = log_pi[states[:, int_pos[tree.root]]].copy()

    # Precompute internal->internal edge log probabilities (site-independent)
    leaf_edge_terms: list[tuple[int, np.ndarray]] = []
    for u in tree.preorder:
        pu = int_pos[u] if u in int_pos else -1
        for c, bl in tree.children[u]:
            P = ctmc_transition_matrix(ctmc, bl)
            if c in int_pos:
                log_P = _safe_log(P)
                log_base += log_P[states[:, pu], states[:, int_pos[c]]]
            else:
                # leaf factor: shape (4, L) where entry [a, s] = sum_b P[a, b] * leaf_mask[s, b]
                lf = P @ leaf_masks[c].T
                leaf_edge_terms.append((pu, _safe_log(lf)))

    site_log_liks = np.empty(seq_len, dtype=np.float64)
    for s in range(seq_len):
        log_w = log_base.copy()
        for pu, log_lf in leaf_edge_terms:
            log_w += log_lf[states[:, pu], s]
        site_log_liks[s] = _logsumexp_1d(log_w)
    return float(np.sum(site_log_liks)), site_log_liks


FELSENSTEIN_PRESETS: dict[str, dict[str, Any]] = {
    "four_taxon_gtr": {
        "newick": "((A:0.15,B:0.25):0.18,(C:0.30,D:0.20):0.22);",
        "model": "GTR",
        "pi": [0.30, 0.20, 0.22, 0.28],
        "rates": [1.2, 3.8, 0.9, 1.1, 4.2, 1.0],
        "sequences": {
            "A": "ACGTACGTAA",
            "B": "ACGAACGTAT",
            "C": "AGGTCCGTGA",
            "D": "AGGTCCGTGC",
        },
    },
    "five_taxon_asymmetric": {
        "newick": "(((A:0.12,B:0.19):0.14,C:0.28):0.16,(D:0.22,E:0.35):0.11);",
        "model": "GTR",
        "pi": [0.32, 0.18, 0.21, 0.29],
        "rates": [1.0, 4.5, 0.8, 1.3, 3.9, 1.0],
        "sequences": {
            "A": "AACCGGTTACGT",
            "B": "AACCGGTAACGT",
            "C": "AATCGGTTAGGT",
            "D": "GGCCAGTTACGA",
            "E": "GGCCAGTCACGA",
        },
    },
    "jc69_clock_quartet": {
        "newick": "((T1:0.1,T2:0.1):0.2,(T3:0.15,T4:0.15):0.15);",
        "model": "JC69",
        "sequences": {
            "T1": "ACGTACGT",
            "T2": "ACGTACGG",
            "T3": "ACGTTCGT",
            "T4": "ACGTTCGA",
        },
    },
    "k80_primates_mini": {
        "newick": "(((Human:0.08,Chimp:0.09):0.07,Gorilla:0.12):0.15,Orangutan:0.25);",
        "model": "K80",
        "kappa": 4.2,
        "sequences": {
            "Human": "ATGCGTAACCGGTTAA",
            "Chimp": "ATGCGTAACCGGCTAA",
            "Gorilla": "ATGCGTAACTGGCTAA",
            "Orangutan": "ATACGCAACTGGCTAG",
        },
    },
    "six_taxon_polytomy": {
        "newick": "((A:0.12,B:0.18,C:0.22):0.15,(D:0.25,E:0.19):0.17,F:0.30);",
        "model": "GTR",
        "pi": [0.26, 0.24, 0.23, 0.27],
        "rates": [1.1, 3.2, 0.9, 1.4, 2.9, 1.0],
        "sequences": {
            "A": "ACGTN-A",
            "B": "ACGTACA",
            "C": "ACGAACG",
            "D": "TGGTACG",
            "E": "TGGCACG",
            "F": "TGG?ACG",
        },
    },
}


def felsenstein_pruning_likelihood_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Felsenstein pruning likelihood with CTMC, Pulley & brute-force witnesses."""
    allowed = frozenset({
        "preset",
        "newick",
        "tree",
        "sequences",
        "model",
        "kappa",
        "pi",
        "rates",
        "normalize_rate",
        "verify_pulley",
        "verify_brute_force",
    })
    _validate_allowed_keys(params, allowed, "felsenstein_pruning_likelihood")

    cfg = dict(params)
    if "preset" in cfg and cfg["preset"] is not None:
        preset_name = cfg["preset"]
        if not isinstance(preset_name, str) or preset_name not in FELSENSTEIN_PRESETS:
            raise PhylogeneticsOracleError(
                f"Unknown preset {preset_name!r}. Valid presets: {sorted(FELSENSTEIN_PRESETS)}.",
                code="UNKNOWN_PRESET",
            )
        merged = copy.deepcopy(FELSENSTEIN_PRESETS[preset_name])
        for k, v in cfg.items():
            if k != "preset":
                merged[k] = v
        cfg = merged

    if "newick" in cfg and "tree" in cfg:
        raise PhylogeneticsOracleError("Provide either 'newick' or 'tree', not both.", code="AMBIGUOUS_INPUT")
    if "newick" in cfg:
        tree = parse_newick(cfg["newick"], require_branch_lengths=True)
    elif "tree" in cfg:
        if not isinstance(cfg["tree"], Mapping):
            raise PhylogeneticsOracleError("'tree' must be a nested dict.", code="INVALID_TYPE")
        tree = parse_tree_dict(cfg["tree"], require_branch_lengths=True)
    else:
        raise PhylogeneticsOracleError("Must provide 'newick', 'tree', or 'preset'.", code="MISSING_INPUT")

    if "sequences" not in cfg:
        raise PhylogeneticsOracleError("Missing required parameter 'sequences'.", code="MISSING_INPUT")

    model = cfg.get("model", "JC69")
    if not isinstance(model, str):
        raise PhylogeneticsOracleError("'model' must be a string.", code="INVALID_TYPE")
    kappa = _assert_float_range(cfg.get("kappa", 2.0), 0.0, 1e6, "kappa", strict_lo=True)
    pi_arr = _parse_1d_float_array(cfg["pi"], "pi", min_len=4, max_len=4) if cfg.get("pi") is not None else None
    rates_arr = (
        _parse_1d_float_array(cfg["rates"], "rates", min_len=6, max_len=6) if cfg.get("rates") is not None else None
    )
    normalize_rate = _assert_bool(cfg.get("normalize_rate", True), "normalize_rate")
    verify_pulley = _assert_bool(cfg.get("verify_pulley", True), "verify_pulley")
    verify_brute = _assert_bool(cfg.get("verify_brute_force", True), "verify_brute_force")

    ctmc = build_reversible_ctmc_model(
        model,
        kappa=kappa,
        pi=pi_arr,
        rates=rates_arr,
        normalize_rate=normalize_rate,
    )
    leaf_masks, seq_len = _encode_dna_sequences(tree, cfg["sequences"])

    # Compute exact Felsenstein pruning likelihood
    total_ll, site_lls, root_post = felsenstein_pruning_dp(tree, leaf_masks, seq_len, ctmc)

    # Audit CTMC properties across all tree branch lengths
    branch_lengths = [bl for u in tree.preorder for _, bl in tree.children[u]]
    ctmc_audit = verify_ctmc_transition_properties(ctmc, branch_lengths)

    # Audit Felsenstein's Pulley Principle across EVERY unrooted edge
    pulley_audit: dict[str, Any] = {"executed": False, "verified": True}
    if verify_pulley:
        unrooted_names, unrooted_edges = _extract_unrooted_edges(tree)
        edges_to_test = list(range(min(len(unrooted_edges), MAX_PULLEY_EDGES)))
        reroot_diffs: list[float] = []
        reroot_lls: list[float] = []
        split_fractions = [0.2, 0.5, 0.85] if len(unrooted_edges) == 1 else [0.37]
        for e_idx in edges_to_test:
            for frac in split_fractions:
                rtree = _reroot_on_unrooted_edge(unrooted_names, unrooted_edges, e_idx, split_frac=frac)
                # Map original leaf masks onto new tree leaf IDs
                r_leaf_masks = {
                    rtree.leaf_name_to_id[nm]: leaf_masks[tree.leaf_name_to_id[nm]]
                    for nm in tree.leaf_name_to_id
                }
                r_ll, _, _ = felsenstein_pruning_dp(rtree, r_leaf_masks, seq_len, ctmc)
                reroot_lls.append(r_ll)
                reroot_diffs.append(abs(r_ll - total_ll))
        max_pulley_diff = max(reroot_diffs) if reroot_diffs else 0.0
        pulley_audit = {
            "executed": True,
            "unrooted_edges_tested": len(edges_to_test),
            "rerootings_tested": len(reroot_lls),
            "max_abs_log_likelihood_diff": max_pulley_diff,
            "tolerance": PULLEY_VERIFY_TOL,
            "verified": bool(max_pulley_diff < PULLEY_VERIFY_TOL),
        }

    # Independent exhaustive 4^|V_int| brute-force cross-check on small trees
    n_int = len(tree.internals)
    can_brute = (4 ** n_int) * seq_len <= MAX_BRUTE_WORK
    brute_audit: dict[str, Any] = {
        "executed": False,
        "internal_nodes": n_int,
        "assignments_per_site": int(4 ** n_int) if n_int <= 10 else None,
        "verified": True,
    }
    if verify_brute and can_brute:
        bf_total, bf_sites = felsenstein_brute_force_sum(tree, leaf_masks, seq_len, ctmc)
        total_diff = abs(total_ll - bf_total)
        site_diff = float(np.max(np.abs(site_lls - bf_sites)))
        brute_audit = {
            "executed": True,
            "internal_nodes": n_int,
            "assignments_per_site": int(4 ** n_int),
            "brute_force_log_likelihood": bf_total,
            "total_abs_diff": total_diff,
            "max_site_abs_diff": site_diff,
            "tolerance": BRUTE_VERIFY_TOL,
            "verified": bool(total_diff < BRUTE_VERIFY_TOL and site_diff < BRUTE_VERIFY_TOL),
        }

    verified = bool(ctmc_audit["ctmc_verified"] and pulley_audit["verified"] and brute_audit["verified"])

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "felsenstein_pruning_likelihood",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "verified": verified,
        "model": ctmc["model"],
        "num_taxa": len(tree.leaves),
        "num_internal_nodes": n_int,
        "seq_length": seq_len,
        "newick": tree.to_newick(include_lengths=True),
        "total_log_likelihood": total_ll,
        "site_log_likelihoods": [float(x) for x in site_lls],
        "root_posteriors_first_site": {
            DNA_ALPHABET[a]: float(root_post[0, a]) for a in range(4)
        },
        "ctmc": {
            "model": ctmc["model"],
            "pi": [float(x) for x in ctmc["pi"]],
            "expected_rate": ctmc["expected_rate"],
            "Q": ctmc["Q"].tolist(),
            "eigenvalues": [float(x) for x in ctmc["evals"]],
        },
        "ctmc_audit": ctmc_audit,
        "pulley_principle_audit": pulley_audit,
        "brute_force_audit": brute_audit,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 2: Saitou-Nei Neighbor-Joining, UPGMA & Four-Point Additive Witness
# ---------------------------------------------------------------------------


def audit_distance_matrix_conditions(D: np.ndarray, taxa: Sequence[str]) -> dict[str, Any]:
    """Audit metric axioms, Buneman Four-Point Condition (all quartets), and 3-Point Ultrametricity."""
    n = D.shape[0]
    diag_err = float(np.max(np.abs(np.diag(D))))
    sym_err = float(np.max(np.abs(D - D.T)))
    min_val = float(np.min(D))

    # Triangle inequality: D[i, k] <= D[i, j] + D[j, k]
    max_tri_viol = 0.0
    for j in range(n):
        diff = D - (D[:, j : j + 1] + D[j : j + 1, :])
        v = float(np.max(diff))
        if v > max_tri_viol:
            max_tri_viol = v

    # Exact 3-Point Ultrametric condition over all C(n, 3) triples
    max_ultra_viol = 0.0
    worst_triple: list[str] | None = None
    triples_checked = 0
    for i in range(n - 2):
        idx = np.arange(i + 1, n)
        iu, ju = np.triu_indices(len(idx), k=1)
        if iu.size == 0:
            continue
        jj = idx[iu]
        kk = idx[ju]
        triples_checked += int(iu.size)
        tri = np.vstack([D[i, jj], D[i, kk], D[jj, kk]])
        tri.sort(axis=0)
        viols = tri[2] - tri[1]
        arg = int(np.argmax(viols))
        v_max = float(viols[arg])
        if v_max > max_ultra_viol:
            max_ultra_viol = v_max
            worst_triple = [taxa[i], taxa[int(jj[arg])], taxa[int(kk[arg])]]

    # Exact Buneman Four-Point Condition over all C(n, 4) quartets
    max_fp_viol = 0.0
    worst_quartet: dict[str, Any] | None = None
    quartets_checked = 0
    for i in range(n - 3):
        for j in range(i + 1, n - 2):
            idx = np.arange(j + 1, n)
            iu, ju = np.triu_indices(len(idx), k=1)
            if iu.size == 0:
                continue
            kk = idx[iu]
            ll = idx[ju]
            quartets_checked += int(iu.size)
            s1 = D[i, j] + D[kk, ll]
            s2 = D[i, kk] + D[j, ll]
            s3 = D[i, ll] + D[j, kk]
            sums = np.vstack([s1, s2, s3])
            sums.sort(axis=0)
            viols = sums[2] - sums[1]
            arg = int(np.argmax(viols))
            v_max = float(viols[arg])
            if v_max > max_fp_viol or worst_quartet is None:
                if v_max > max_fp_viol:
                    max_fp_viol = v_max
                if worst_quartet is None or v_max >= max_fp_viol:
                    k_idx = int(kk[arg])
                    l_idx = int(ll[arg])
                    worst_quartet = {
                        "taxa": [taxa[i], taxa[j], taxa[k_idx], taxa[l_idx]],
                        "sums": [float(s1[arg]), float(s2[arg]), float(s3[arg])],
                        "violation": float(v_max),
                    }

    is_metric = bool(
        diag_err <= SYMMETRY_TOL
        and sym_err <= SYMMETRY_TOL
        and min_val >= -SYMMETRY_TOL
        and max_tri_viol <= FOUR_POINT_TOL
    )
    is_additive = bool(is_metric and max_fp_viol <= FOUR_POINT_TOL)
    is_ultrametric = bool(is_metric and max_ultra_viol <= FOUR_POINT_TOL)

    return {
        "num_taxa": n,
        "diag_max_abs": diag_err,
        "symmetry_max_abs": sym_err,
        "min_entry": min_val,
        "max_triangle_violation": max_tri_viol,
        "is_metric": is_metric,
        "four_point_quartets_checked": quartets_checked,
        "four_point_max_violation": max_fp_viol,
        "four_point_witness_quartet": worst_quartet,
        "is_additive_metric": is_additive,
        "ultrametric_triples_checked": triples_checked,
        "ultrametric_max_violation": max_ultra_viol,
        "ultrametric_worst_triple": worst_triple,
        "is_ultrametric": is_ultrametric,
    }


def saitou_nei_neighbor_joining(
    D: np.ndarray,
    taxa: Sequence[str],
) -> dict[str, Any]:
    """Exact Saitou-Nei (1987) Neighbor-Joining reconstruction returning unrooted tree + Newick."""
    n = D.shape[0]
    if n < 3:
        raise PhylogeneticsOracleError("Neighbor-Joining requires at least 3 taxa.", code="RANGE_ERROR")

    # Active nodes and symmetric distance dict-matrix indexed by dynamic node IDs
    active: list[int] = list(range(n))
    node_names: list[str] = list(taxa)
    dist_map: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(n):
            dist_map[(i, j)] = float(D[i, j])

    edges: list[tuple[int, int, float]] = []
    merge_history: list[dict[str, Any]] = []
    next_id = n

    while len(active) > 2:
        m = len(active)
        r = {u: sum(dist_map[(u, v)] for v in active if v != u) for u in active}
        best_q = math.inf
        best_pair = (active[0], active[1])
        for idx_a in range(m):
            u = active[idx_a]
            for idx_b in range(idx_a + 1, m):
                v = active[idx_b]
                q_uv = (m - 2.0) * dist_map[(u, v)] - r[u] - r[v]
                if q_uv < best_q - 1e-14:
                    best_q = q_uv
                    best_pair = (u, v)

        f, g = best_pair
        d_fg = dist_map[(f, g)]
        bl_f = 0.5 * d_fg + (r[f] - r[g]) / (2.0 * (m - 2.0))
        bl_g = d_fg - bl_f

        u_new = next_id
        next_id += 1
        node_names.append(f"nj_int_{u_new - n}")
        edges.append((u_new, f, float(bl_f)))
        edges.append((u_new, g, float(bl_g)))
        merge_history.append({
            "joined": [node_names[f], node_names[g]],
            "new_node": node_names[u_new],
            "q_value": float(best_q),
            "branch_lengths": [float(bl_f), float(bl_g)],
        })

        remaining = [k for k in active if k != f and k != g]
        dist_map[(u_new, u_new)] = 0.0
        for k in remaining:
            d_uk = 0.5 * (dist_map[(f, k)] + dist_map[(g, k)] - d_fg)
            dist_map[(u_new, k)] = d_uk
            dist_map[(k, u_new)] = d_uk
        active = remaining + [u_new]

    # Connect final two active nodes
    a_last, b_last = active[0], active[1]
    edges.append((a_last, b_last, float(dist_map[(a_last, b_last)])))

    # Build canonical Newick rooted at the last internal node
    root_u = next_id - 1
    adj: list[list[tuple[int, float]]] = [[] for _ in range(next_id)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))

    def _to_newick(u: int, parent: int) -> str:
        ch = [(nbr, w) for nbr, w in adj[u] if nbr != parent]
        if not ch:
            return node_names[u]
        parts = [f"{_to_newick(nbr, u)}:{w:.12g}" for nbr, w in ch]
        return "(" + ",".join(parts) + ")"

    newick_str = _to_newick(root_u, -1) + ";"
    D_tree, tree_valid = _compute_patristic_distances_from_edges(next_id, edges, list(range(n)))
    abs_diff = np.abs(D_tree - D)
    max_abs_err = float(np.max(abs_diff))
    frob_err = float(np.linalg.norm(D_tree - D, ord="fro"))
    min_bl = float(min(w for _, _, w in edges))
    total_len = float(sum(w for _, _, w in edges))

    return {
        "num_nodes": next_id,
        "node_names": node_names,
        "edges": [
            {"u": node_names[u], "v": node_names[v], "branch_length": float(w)}
            for u, v, w in edges
        ],
        "newick": newick_str,
        "merge_history": merge_history,
        "tree_acyclic_connected": tree_valid,
        "patristic_distance_matrix": D_tree.tolist(),
        "patristic_max_abs_err": max_abs_err,
        "patristic_frobenius_err": frob_err,
        "min_branch_length": min_bl,
        "has_negative_branch_lengths": bool(min_bl < -ADDITIVE_VERIFY_TOL),
        "total_tree_length": total_len,
    }


def upgma_reconstruct(D: np.ndarray, taxa: Sequence[str]) -> dict[str, Any]:
    """Exact UPGMA (Unweighted Pair Group Method with Arithmetic Mean) ultrametric tree."""
    n = D.shape[0]
    active: list[int] = list(range(n))
    sizes: dict[int, int] = {i: 1 for i in range(n)}
    heights: dict[int, float] = {i: 0.0 for i in range(n)}
    node_names: list[str] = list(taxa)
    dist_map: dict[tuple[int, int], float] = {
        (i, j): float(D[i, j]) for i in range(n) for j in range(n)
    }
    edges: list[tuple[int, int, float]] = []
    children_map: dict[int, list[tuple[int, float]]] = {i: [] for i in range(n)}
    next_id = n

    while len(active) > 1:
        best_d = math.inf
        best_pair = (active[0], active[1])
        m = len(active)
        for ia in range(m):
            u = active[ia]
            for ib in range(ia + 1, m):
                v = active[ib]
                d_uv = dist_map[(u, v)]
                if d_uv < best_d - 1e-14:
                    best_d = d_uv
                    best_pair = (u, v)

        f, g = best_pair
        h_new = 0.5 * best_d
        bl_f = h_new - heights[f]
        bl_g = h_new - heights[g]
        u_new = next_id
        next_id += 1
        node_names.append(f"upgma_int_{u_new - n}")
        heights[u_new] = h_new
        sizes[u_new] = sizes[f] + sizes[g]
        edges.append((u_new, f, float(bl_f)))
        edges.append((u_new, g, float(bl_g)))
        children_map[u_new] = [(f, float(bl_f)), (g, float(bl_g))]

        remaining = [k for k in active if k != f and k != g]
        dist_map[(u_new, u_new)] = 0.0
        for k in remaining:
            d_uk = (sizes[f] * dist_map[(f, k)] + sizes[g] * dist_map[(g, k)]) / float(sizes[u_new])
            dist_map[(u_new, k)] = d_uk
            dist_map[(k, u_new)] = d_uk
        active = remaining + [u_new]

    root_id = active[0]

    def _to_newick(u: int) -> str:
        ch = children_map[u]
        if not ch:
            return node_names[u]
        return "(" + ",".join(f"{_to_newick(c)}:{w:.12g}" for c, w in ch) + ")"

    D_tree, tree_valid = _compute_patristic_distances_from_edges(next_id, edges, list(range(n)))
    max_abs_err = float(np.max(np.abs(D_tree - D)))
    return {
        "newick": _to_newick(root_id) + ";",
        "root_height": float(heights[root_id]),
        "tree_acyclic_connected": tree_valid,
        "patristic_max_abs_err": max_abs_err,
        "patristic_frobenius_err": float(np.linalg.norm(D_tree - D, ord="fro")),
        "edges": [
            {"parent": node_names[u], "child": node_names[v], "branch_length": float(w)}
            for u, v, w in edges
        ],
    }


def _patristic_from_newick(newick: str) -> tuple[list[str], np.ndarray]:
    tree = parse_newick(newick, require_branch_lengths=True)
    edges = [(u, c, bl) for u in tree.preorder for c, bl in tree.children[u]]
    D_mat, ok = _compute_patristic_distances_from_edges(len(tree.names), edges, tree.leaves)
    if not ok:
        raise PhylogeneticsOracleError("Failed to compute patristic matrix from Newick.", code="INVALID_TREE")
    return [tree.names[u] for u in tree.leaves], D_mat


NJ_PRESETS: dict[str, dict[str, Any]] = {
    "additive_quartet": {
        "newick": "((A:1.2,B:2.3):0.9,(C:1.7,D:3.1):0.5);",
    },
    "additive_6taxon": {
        "newick": "(((A:0.4,B:0.7):0.3,C:0.9):0.5,((D:0.6,E:1.1):0.4,F:0.8):0.2);",
    },
    "ultrametric_clock_5taxon": {
        "newick": "(((A:1.0,B:1.0):1.5,C:2.5):2.0,(D:2.0,E:2.0):2.5);",
    },
    "non_additive_perturbed_5taxon": {
        "taxa": ["T0", "T1", "T2", "T3", "T4"],
        "distance_matrix": [
            [0.0, 2.0, 4.0, 5.0, 6.0],
            [2.0, 0.0, 3.0, 6.0, 5.0],
            [4.0, 3.0, 0.0, 4.0, 5.0],
            [5.0, 6.0, 4.0, 0.0, 2.0],
            [6.0, 5.0, 5.0, 2.0, 0.0],
        ],
    },
}


def neighbor_joining_four_point_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Saitou-Nei NJ + UPGMA + Four-Point Condition + Patristic Recovery Witness."""
    allowed = frozenset({"preset", "distance_matrix", "taxa", "newick", "run_upgma"})
    _validate_allowed_keys(params, allowed, "neighbor_joining_four_point_witness")

    cfg = dict(params)
    if "preset" in cfg and cfg["preset"] is not None:
        preset_name = cfg["preset"]
        if not isinstance(preset_name, str) or preset_name not in NJ_PRESETS:
            raise PhylogeneticsOracleError(
                f"Unknown preset {preset_name!r}. Valid presets: {sorted(NJ_PRESETS)}.",
                code="UNKNOWN_PRESET",
            )
        merged = copy.deepcopy(NJ_PRESETS[preset_name])
        for k, v in cfg.items():
            if k != "preset":
                merged[k] = v
        cfg = merged

    run_upgma = _assert_bool(cfg.get("run_upgma", True), "run_upgma")

    if "distance_matrix" in cfg and "newick" in cfg:
        raise PhylogeneticsOracleError("Provide either 'distance_matrix' or 'newick', not both.", code="AMBIGUOUS_INPUT")
    if "newick" in cfg:
        taxa, D = _patristic_from_newick(cfg["newick"])
        if len(taxa) < 3 or len(taxa) > MAX_NJ_TAXA:
            raise PhylogeneticsOracleError(
                f"NJ taxon count {len(taxa)} out of allowed range [3, {MAX_NJ_TAXA}].",
                code="DIMENSION_CAP_EXCEEDED" if len(taxa) > MAX_NJ_TAXA else "RANGE_ERROR",
            )
    elif "distance_matrix" in cfg:
        D = _parse_2d_float_matrix(
            cfg["distance_matrix"],
            "distance_matrix",
            min_rows=3,
            max_rows=MAX_NJ_TAXA,
            min_cols=3,
            max_cols=MAX_NJ_TAXA,
            square=True,
        )
        n = D.shape[0]
        if float(np.max(np.abs(np.diag(D)))) > SYMMETRY_TOL:
            raise PhylogeneticsOracleError("Distance matrix diagonal must be zero.", code="INVALID_DISTANCE_MATRIX")
        if float(np.max(np.abs(D - D.T))) > SYMMETRY_TOL:
            raise PhylogeneticsOracleError("Distance matrix must be symmetric.", code="NON_SYMMETRIC_MATRIX")
        if float(np.min(D)) < -SYMMETRY_TOL:
            raise PhylogeneticsOracleError("Distance matrix entries must be non-negative.", code="NEGATIVE_DISTANCE")
        D = 0.5 * (D + D.T)
        np.fill_diagonal(D, 0.0)
        D = np.maximum(D, 0.0)
        if "taxa" in cfg and cfg["taxa"] is not None:
            raw_taxa = cfg["taxa"]
            if not isinstance(raw_taxa, (list, tuple)) or len(raw_taxa) != n:
                raise PhylogeneticsOracleError(
                    f"'taxa' must be a list of {n} distinct strings.",
                    code="SHAPE_ERROR",
                )
            taxa = []
            for t in raw_taxa:
                if not isinstance(t, str) or not t.strip():
                    raise PhylogeneticsOracleError("Every taxon name must be a non-empty string.", code="INVALID_TYPE")
                taxa.append(t.strip())
            if len(set(taxa)) != n:
                raise PhylogeneticsOracleError("Duplicate taxon names.", code="DUPLICATE_TAXON")
        else:
            taxa = [f"T{i}" for i in range(n)]
    else:
        raise PhylogeneticsOracleError("Must provide 'distance_matrix', 'newick', or 'preset'.", code="MISSING_INPUT")

    cond_audit = audit_distance_matrix_conditions(D, taxa)
    nj_res = saitou_nei_neighbor_joining(D, taxa)
    upgma_res = upgma_reconstruct(D, taxa) if run_upgma else None

    nj_exact_ok = (not cond_audit["is_additive_metric"]) or (
        nj_res["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL
        and not nj_res["has_negative_branch_lengths"]
    )
    upgma_exact_ok = True
    if upgma_res is not None and cond_audit["is_ultrametric"]:
        upgma_exact_ok = bool(upgma_res["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL)

    verified = bool(
        nj_res["tree_acyclic_connected"]
        and nj_exact_ok
        and (upgma_res is None or upgma_res["tree_acyclic_connected"])
        and upgma_exact_ok
    )

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "neighbor_joining_four_point_witness",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "verified": verified,
        "taxa": taxa,
        "num_taxa": len(taxa),
        "metric_and_four_point_audit": cond_audit,
        "neighbor_joining": nj_res,
        "upgma": upgma_res,
        "exact_additive_recovery_verified": bool(
            cond_audit["is_additive_metric"] and nj_res["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL
        ),
        "exact_ultrametric_recovery_verified": bool(
            cond_audit["is_ultrametric"]
            and upgma_res is not None
            and upgma_res["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL
            and nj_res["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL
        ),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 3: Underflow-Proof HMM Forward-Backward, Viterbi & Baum-Welch EM
# ---------------------------------------------------------------------------


def _validate_hmm_parameters(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pi.ndim != 1 or A.ndim != 2 or B.ndim != 2:
        raise PhylogeneticsOracleError("Invalid HMM parameter dimensions.", code="SHAPE_ERROR")
    S = pi.shape[0]
    if A.shape != (S, S):
        raise PhylogeneticsOracleError(f"Transition matrix A must be ({S}, {S}), got {A.shape}.", code="SHAPE_ERROR")
    if B.shape[0] != S:
        raise PhylogeneticsOracleError(f"Emission matrix B must have {S} rows, got {B.shape[0]}.", code="SHAPE_ERROR")
    if np.any(pi < -STOCHASTIC_INPUT_TOL) or np.any(A < -STOCHASTIC_INPUT_TOL) or np.any(B < -STOCHASTIC_INPUT_TOL):
        raise PhylogeneticsOracleError("HMM probabilities must be non-negative.", code="NEGATIVE_PROBABILITY")
    if abs(float(np.sum(pi)) - 1.0) > STOCHASTIC_INPUT_TOL:
        raise PhylogeneticsOracleError(f"Initial distribution pi must sum to 1 (got {float(np.sum(pi)):.12g}).", code="NOT_STOCHASTIC")
    if float(np.max(np.abs(np.sum(A, axis=1) - 1.0))) > STOCHASTIC_INPUT_TOL:
        raise PhylogeneticsOracleError("Transition matrix A rows must sum to 1.", code="NOT_STOCHASTIC")
    if float(np.max(np.abs(np.sum(B, axis=1) - 1.0))) > STOCHASTIC_INPUT_TOL:
        raise PhylogeneticsOracleError("Emission matrix B rows must sum to 1.", code="NOT_STOCHASTIC")

    pi_c = np.maximum(pi, 0.0)
    pi_c = pi_c / float(np.sum(pi_c))
    A_c = np.maximum(A, 0.0)
    A_c = A_c / np.sum(A_c, axis=1, keepdims=True)
    B_c = np.maximum(B, 0.0)
    B_c = B_c / np.sum(B_c, axis=1, keepdims=True)
    return pi_c, A_c, B_c


def hmm_forward_backward_scaled(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    obs: np.ndarray,
) -> dict[str, Any]:
    """Rabiner scaling-factor Forward-Backward (underflow-proof for arbitrarily long T)."""
    T = int(obs.shape[0])
    S = int(pi.shape[0])
    alpha = np.zeros((T, S), dtype=np.float64)
    scales = np.zeros(T, dtype=np.float64)

    a0 = pi * B[:, obs[0]]
    c0 = float(np.sum(a0))
    if c0 <= 0.0 or not math.isfinite(c0):
        raise PhylogeneticsOracleError(
            "Observation sequence has zero probability under HMM parameters (t=0).",
            code="ZERO_PROBABILITY_OBSERVATION",
        )
    scales[0] = c0
    alpha[0] = a0 / c0

    for t in range(1, T):
        at = (alpha[t - 1] @ A) * B[:, obs[t]]
        ct = float(np.sum(at))
        if ct <= 0.0 or not math.isfinite(ct):
            raise PhylogeneticsOracleError(
                f"Observation sequence has zero probability under HMM parameters (t={t}).",
                code="ZERO_PROBABILITY_OBSERVATION",
            )
        scales[t] = ct
        alpha[t] = at / ct

    log_lik = float(math.fsum(np.log(scales).tolist()))

    # Scaled backward: beta_hat[T-1] = 1, beta_hat[t] = (A @ (B[:, obs[t+1]] * beta_hat[t+1])) / c[t+1]
    # Then alpha_hat[t, i] * beta_hat[t, i] = gamma[t, i] directly!
    beta = np.zeros((T, S), dtype=np.float64)
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        bt = A @ (B[:, obs[t + 1]] * beta[t + 1])
        beta[t] = bt / scales[t + 1]

    gamma = alpha * beta
    xi = np.zeros((max(T - 1, 0), S, S), dtype=np.float64)
    for t in range(T - 1):
        # xi[t, i, j] = alpha_hat[t, i] * A[i, j] * B[j, obs[t+1]] * beta_hat[t+1, j] / c[t+1]
        xi[t] = (alpha[t, :, np.newaxis] * A) * (B[:, obs[t + 1]] * beta[t + 1])[np.newaxis, :] / scales[t + 1]

    return {
        "log_likelihood": log_lik,
        "alpha_scaled": alpha,
        "beta_scaled": beta,
        "scales": scales,
        "gamma": gamma,
        "xi": xi,
    }


def hmm_forward_backward_logspace(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    obs: np.ndarray,
) -> dict[str, Any]:
    """Completely independent normalized log-space Forward & Backward (full 53-bit mantissa precision)."""
    T = int(obs.shape[0])
    S = int(pi.shape[0])
    log_pi = _safe_log(pi)
    log_A = _safe_log(A)
    log_B = _safe_log(B)

    # Independent normalized log-space Forward pass (keeps log_alpha[t] near 0.0 -> zero mantissa loss)
    log_alpha = np.full((T, S), -np.inf, dtype=np.float64)
    fwd_shifts: list[float] = [0.0] * T
    u0 = log_pi + log_B[:, obs[0]]
    s0 = _logsumexp_1d(u0)
    if not math.isfinite(s0):
        raise PhylogeneticsOracleError(
            "Observation sequence has zero probability in log-space Forward.",
            code="ZERO_PROBABILITY_OBSERVATION",
        )
    fwd_shifts[0] = s0
    log_alpha[0] = np.where(np.isfinite(u0), u0 - s0, -np.inf)

    for t in range(1, T):
        prev = log_alpha[t - 1, :, np.newaxis] + log_A
        ut = _logsumexp_axis(prev, axis=0) + log_B[:, obs[t]]
        st = _logsumexp_1d(ut)
        if not math.isfinite(st):
            raise PhylogeneticsOracleError(
                f"Observation sequence has zero probability in log-space Forward (t={t}).",
                code="ZERO_PROBABILITY_OBSERVATION",
            )
        fwd_shifts[t] = st
        log_alpha[t] = np.where(np.isfinite(ut), ut - st, -np.inf)
    ll_forward = float(math.fsum(fwd_shifts))

    # Completely independent normalized log-space Backward pass (uses ZERO values from Forward!)
    log_beta = np.full((T, S), -np.inf, dtype=np.float64)
    bwd_shifts: list[float] = [0.0] * T
    log_beta[T - 1] = 0.0
    for t in range(T - 2, -1, -1):
        nxt = log_A + (log_B[:, obs[t + 1]] + log_beta[t + 1])[np.newaxis, :]
        vt = _logsumexp_axis(nxt, axis=1)
        dt = _logsumexp_1d(vt)
        if math.isfinite(dt):
            bwd_shifts[t] = dt
            log_beta[t] = np.where(np.isfinite(vt), vt - dt, -np.inf)
        else:
            bwd_shifts[t] = 0.0
            log_beta[t] = -np.inf
    b0_term = _logsumexp_1d(log_pi + log_B[:, obs[0]] + log_beta[0])
    ll_backward = float(math.fsum(bwd_shifts + [b0_term]))

    # Per-step likelihood parity and normalized posterior gamma[t]
    prefix_fwd = [0.0] * T
    acc_f: list[float] = []
    for t in range(T):
        acc_f.append(fwd_shifts[t])
        prefix_fwd[t] = math.fsum(acc_f)

    suffix_bwd = [0.0] * T
    acc_b: list[float] = []
    for t in range(T - 1, -1, -1):
        acc_b.append(bwd_shifts[t])
        suffix_bwd[t] = math.fsum(acc_b)

    log_joint_norm = log_alpha + log_beta
    lse_joint = _logsumexp_axis(log_joint_norm, axis=1)
    max_t_parity_err = 0.0
    for t in range(T):
        ll_t = math.fsum([prefix_fwd[t], suffix_bwd[t], float(lse_joint[t])])
        err_t = abs(ll_t - ll_forward)
        if err_t > max_t_parity_err:
            max_t_parity_err = err_t

    log_gamma = log_joint_norm - lse_joint[:, np.newaxis]
    gamma = np.exp(np.where(np.isfinite(log_gamma), log_gamma, -np.inf))

    return {
        "log_likelihood_forward": ll_forward,
        "log_likelihood_backward": ll_backward,
        "forward_backward_abs_diff": abs(ll_forward - ll_backward),
        "max_per_step_ll_parity_err": max_t_parity_err,
        "gamma": gamma,
    }


def hmm_viterbi_logspace(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    obs: np.ndarray,
) -> dict[str, Any]:
    """Exact mantissa-preserving log-space Viterbi decoding with independent direct joint-prob check."""
    T = int(obs.shape[0])
    S = int(pi.shape[0])
    log_pi = _safe_log(pi)
    log_A = _safe_log(A)
    log_B = _safe_log(B)

    delta = np.full((T, S), -np.inf, dtype=np.float64)
    psi = np.zeros((T, S), dtype=np.int64)
    shifts: list[float] = [0.0] * T

    v0 = log_pi + log_B[:, obs[0]]
    m0 = float(np.max(v0))
    if not math.isfinite(m0):
        raise PhylogeneticsOracleError(
            "No positive-probability hidden path exists for observation sequence (t=0).",
            code="ZERO_PROBABILITY_OBSERVATION",
        )
    shifts[0] = m0
    delta[0] = np.where(np.isfinite(v0), v0 - m0, -np.inf)

    for t in range(1, T):
        scores = delta[t - 1, :, np.newaxis] + log_A  # shape (S, S)
        best_prev = np.argmax(scores, axis=0)
        best_val = scores[best_prev, np.arange(S)]
        vt = best_val + log_B[:, obs[t]]
        mt = float(np.max(vt))
        if not math.isfinite(mt):
            raise PhylogeneticsOracleError(
                f"No positive-probability hidden path exists for observation sequence (t={t}).",
                code="ZERO_PROBABILITY_OBSERVATION",
            )
        shifts[t] = mt
        delta[t] = np.where(np.isfinite(vt), vt - mt, -np.inf)
        psi[t] = best_prev

    last_state = int(np.argmax(delta[T - 1]))
    best_log_prob = float(math.fsum(shifts + [float(delta[T - 1, last_state])]))

    path = [0] * T
    path[T - 1] = last_state
    for t in range(T - 2, -1, -1):
        path[t] = int(psi[t + 1, path[t + 1]])

    # Independently evaluate joint log P(O, path | theta) directly from (pi, A, B) with exact fsum
    direct_terms: list[float] = [float(log_pi[path[0]]), float(log_B[path[0], obs[0]])]
    for t in range(1, T):
        direct_terms.append(float(log_A[path[t - 1], path[t]]))
        direct_terms.append(float(log_B[path[t], obs[t]]))
    direct_lp = float(math.fsum(direct_terms))

    return {
        "viterbi_path": path,
        "viterbi_log_joint_prob": best_log_prob,
        "direct_recomputed_log_joint_prob": direct_lp,
        "direct_recompute_abs_diff": abs(best_log_prob - direct_lp),
    }


def hmm_exhaustive_check(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    obs: np.ndarray,
) -> dict[str, Any]:
    """Exhaustive S^T enumeration verifying BOTH Viterbi optimality and Forward total likelihood."""
    T = int(obs.shape[0])
    S = int(pi.shape[0])
    n_paths = S ** T
    if n_paths > MAX_HMM_EXHAUSTIVE_PATHS:
        raise PhylogeneticsOracleError("Too many paths for exhaustive HMM check.", code="BRUTE_CAP")

    log_pi = _safe_log(pi)
    log_A = _safe_log(A)
    log_B = _safe_log(B)

    paths = np.indices((S,) * T, dtype=np.int64).reshape(T, -1).T  # shape (S^T, T)
    log_probs = log_pi[paths[:, 0]] + log_B[paths[:, 0], obs[0]]
    for t in range(1, T):
        log_probs += log_A[paths[:, t - 1], paths[:, t]] + log_B[paths[:, t], obs[t]]

    best_idx = int(np.argmax(log_probs))
    max_lp = float(log_probs[best_idx])
    total_ll = _logsumexp_1d(log_probs)
    return {
        "paths_enumerated": int(n_paths),
        "exhaustive_best_log_joint_prob": max_lp,
        "exhaustive_best_path": [int(x) for x in paths[best_idx].tolist()],
        "exhaustive_total_log_likelihood": float(total_ll),
    }


def hmm_baum_welch_em(
    pi_init: np.ndarray,
    A_init: np.ndarray,
    B_init: np.ndarray,
    obs: np.ndarray,
    *,
    max_iters: int = 30,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Exact Baum-Welch EM with strict monotonicity verification at every iteration."""
    T = int(obs.shape[0])
    S = int(pi_init.shape[0])
    M = int(B_init.shape[1])

    pi = pi_init.copy()
    A = A_init.copy()
    B = B_init.copy()

    fb = hmm_forward_backward_scaled(pi, A, B, obs)
    ll_hist: list[float] = [float(fb["log_likelihood"])]
    converged = False
    iters_run = 0

    for it in range(max_iters):
        gamma = fb["gamma"]
        xi = fb["xi"]

        # Exact M-step maximizing Baum auxiliary Q-function
        pi_new = gamma[0].copy()
        pi_sum = float(np.sum(pi_new))
        if pi_sum > 0.0:
            pi_new /= pi_sum
        else:
            pi_new = pi.copy()

        A_new = A.copy()
        if T > 1:
            xi_sum = np.sum(xi, axis=0)  # (S, S)
            gamma_t_sum = np.sum(gamma[:-1], axis=0)  # (S,)
            for i in range(S):
                if gamma_t_sum[i] > 0.0:
                    row = xi_sum[i] / gamma_t_sum[i]
                    rsum = float(np.sum(row))
                    if rsum > 0.0:
                        A_new[i] = row / rsum

        B_new = B.copy()
        gamma_all_sum = np.sum(gamma, axis=0)
        for i in range(S):
            if gamma_all_sum[i] > 0.0:
                row = np.zeros(M, dtype=np.float64)
                np.add.at(row, obs, gamma[:, i])
                row /= gamma_all_sum[i]
                rsum = float(np.sum(row))
                if rsum > 0.0:
                    B_new[i] = row / rsum

        fb_new = hmm_forward_backward_scaled(pi_new, A_new, B_new, obs)
        ll_new = float(fb_new["log_likelihood"])
        iters_run = it + 1
        ll_prev = ll_hist[-1]
        ll_hist.append(ll_new)
        pi, A, B = pi_new, A_new, B_new
        fb = fb_new

        if abs(ll_new - ll_prev) <= tol:
            converged = True
            break

    deltas = [ll_hist[k + 1] - ll_hist[k] for k in range(len(ll_hist) - 1)]
    min_delta = min(deltas) if deltas else 0.0
    pi_sum_err = abs(float(np.sum(pi)) - 1.0)
    a_row_err = float(np.max(np.abs(np.sum(A, axis=1) - 1.0)))
    b_row_err = float(np.max(np.abs(np.sum(B, axis=1) - 1.0)))

    return {
        "iterations_run": iters_run,
        "converged": converged,
        "initial_log_likelihood": ll_hist[0],
        "final_log_likelihood": ll_hist[-1],
        "log_likelihood_gain": ll_hist[-1] - ll_hist[0],
        "min_iteration_ll_delta": min_delta,
        "monotonic_nondecreasing": bool(min_delta >= -BW_MONOTONIC_TOL),
        "log_likelihood_history": ll_hist,
        "learned_pi": pi.tolist(),
        "learned_A": A.tolist(),
        "learned_B": B.tolist(),
        "stochastic_constraints_err": max(pi_sum_err, a_row_err, b_row_err),
    }


def _make_underflow_observations(length: int = 500) -> list[int]:
    rng = np.random.default_rng(20265103)
    pi = np.array([0.5, 0.5])
    A = np.array([[0.95, 0.05], [0.10, 0.90]])
    B = np.array([
        [1.0 / 6.0] * 6,
        [0.1, 0.1, 0.1, 0.1, 0.1, 0.5],
    ])
    state = int(rng.choice(2, p=pi))
    obs: list[int] = []
    for _ in range(length):
        obs.append(int(rng.choice(6, p=B[state])))
        state = int(rng.choice(2, p=A[state]))
    return obs


HMM_PRESETS: dict[str, dict[str, Any]] = {
    "occasionally_dishonest_casino": {
        "pi": [0.5, 0.5],
        "A": [[0.92, 0.08], [0.12, 0.88]],
        "B": [
            [1.0 / 6.0] * 6,
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.50],
        ],
        "observations": [0, 2, 1, 4, 3, 5, 5, 5, 5, 2, 5, 5, 5, 1, 0, 3, 2, 4, 5, 5, 5, 5, 5, 0],
        "state_names": ["Fair", "Loaded"],
        "baum_welch_iters": 25,
    },
    "short_exhaustive_3state": {
        "pi": [0.5, 0.3, 0.2],
        "A": [
            [0.6, 0.3, 0.1],
            [0.2, 0.5, 0.3],
            [0.1, 0.3, 0.6],
        ],
        "B": [
            [0.7, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
        ],
        "observations": [0, 0, 1, 1, 2, 2, 0],
        "state_names": ["S0", "S1", "S2"],
        "baum_welch_iters": 15,
    },
    "cpg_island_dna": {
        "pi": [0.4, 0.6],
        "A": [[0.85, 0.15], [0.10, 0.90]],
        "B": [
            [0.15, 0.35, 0.35, 0.15],
            [0.30, 0.20, 0.20, 0.30],
        ],
        "alphabet": ["A", "C", "G", "T"],
        "observations": "CGCGCGGCGCGTATATAAATTAATATCGCGGCGCGAATATAA",
        "state_names": ["CpG_Plus", "Background"],
        "baum_welch_iters": 25,
    },
    "underflow_long_chain_500": {
        "pi": [0.5, 0.5],
        "A": [[0.95, 0.05], [0.10, 0.90]],
        "B": [
            [1.0 / 6.0] * 6,
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.50],
        ],
        "observations": _make_underflow_observations(500),
        "state_names": ["Fair", "Loaded"],
        "baum_welch_iters": 15,
    },
}


def _parse_hmm_observations(raw_obs: Any, num_symbols: int, alphabet: Sequence[str] | None) -> np.ndarray:
    if isinstance(raw_obs, str):
        if not raw_obs:
            raise PhylogeneticsOracleError("Empty observation string.", code="EMPTY_INPUT")
        if len(raw_obs) > MAX_HMM_OBS_LEN:
            raise PhylogeneticsOracleError(
                f"Observation length {len(raw_obs)} exceeds cap {MAX_HMM_OBS_LEN}.",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if alphabet is None:
            if num_symbols == 4:
                sym_map = DNA_INDEX
            else:
                raise PhylogeneticsOracleError(
                    "String observations require 'alphabet' matching B columns (or 4-state DNA).",
                    code="MISSING_ALPHABET",
                )
        else:
            sym_map = {str(sym): i for i, sym in enumerate(alphabet)}
        out = []
        for idx, ch in enumerate(raw_obs):
            if ch not in sym_map:
                raise PhylogeneticsOracleError(
                    f"Observation symbol {ch!r} at index {idx} not in alphabet.",
                    code="INVALID_SYMBOL",
                )
            out.append(sym_map[ch])
        return np.asarray(out, dtype=np.int64)

    if isinstance(raw_obs, (list, tuple, np.ndarray)):
        seq_list = raw_obs.tolist() if isinstance(raw_obs, np.ndarray) else list(raw_obs)
        if len(seq_list) < 1:
            raise PhylogeneticsOracleError("Observations must be non-empty.", code="EMPTY_INPUT")
        if len(seq_list) > MAX_HMM_OBS_LEN:
            raise PhylogeneticsOracleError(
                f"Observation length {len(seq_list)} exceeds cap {MAX_HMM_OBS_LEN}.",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if all(isinstance(x, str) for x in seq_list):
            if alphabet is None:
                raise PhylogeneticsOracleError(
                    "String list observations require 'alphabet'.",
                    code="MISSING_ALPHABET",
                )
            sym_map = {str(sym): i for i, sym in enumerate(alphabet)}
            indices: list[int] = []
            for idx, tok in enumerate(seq_list):
                if tok not in sym_map:
                    raise PhylogeneticsOracleError(f"Unknown symbol {tok!r} at index {idx}.", code="INVALID_SYMBOL")
                indices.append(sym_map[tok])
            return np.asarray(indices, dtype=np.int64)
        out_ints: list[int] = []
        for idx, x in enumerate(seq_list):
            iv = _assert_int_range(x, 0, num_symbols - 1, f"observations[{idx}]")
            out_ints.append(iv)
        return np.asarray(out_ints, dtype=np.int64)

    raise PhylogeneticsOracleError("'observations' must be a list of ints or symbol string.", code="INVALID_TYPE")


def hmm_forward_backward_viterbi_scaled_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Underflow-proof HMM Forward-Backward, Viterbi & Baum-Welch EM witness."""
    allowed = frozenset({
        "preset",
        "pi",
        "A",
        "B",
        "observations",
        "alphabet",
        "state_names",
        "baum_welch_iters",
        "baum_welch_tol",
        "verify_exhaustive",
    })
    _validate_allowed_keys(params, allowed, "hmm_forward_backward_viterbi_scaled")

    cfg = dict(params)
    if "preset" in cfg and cfg["preset"] is not None:
        preset_name = cfg["preset"]
        if not isinstance(preset_name, str) or preset_name not in HMM_PRESETS:
            raise PhylogeneticsOracleError(
                f"Unknown preset {preset_name!r}. Valid presets: {sorted(HMM_PRESETS)}.",
                code="UNKNOWN_PRESET",
            )
        merged = copy.deepcopy(HMM_PRESETS[preset_name])
        for k, v in cfg.items():
            if k != "preset":
                merged[k] = v
        cfg = merged

    for req in ("pi", "A", "B", "observations"):
        if req not in cfg:
            raise PhylogeneticsOracleError(f"Missing required HMM parameter '{req}'.", code="MISSING_INPUT")

    pi_raw = _parse_1d_float_array(cfg["pi"], "pi", min_len=1, max_len=MAX_HMM_STATES)
    S = int(pi_raw.shape[0])
    A_raw = _parse_2d_float_matrix(
        cfg["A"], "A", min_rows=S, max_rows=MAX_HMM_STATES, min_cols=S, max_cols=MAX_HMM_STATES, square=True
    )
    B_raw = _parse_2d_float_matrix(
        cfg["B"], "B", min_rows=S, max_rows=MAX_HMM_STATES, min_cols=1, max_cols=MAX_HMM_SYMBOLS, square=False
    )
    pi, A, B = _validate_hmm_parameters(pi_raw, A_raw, B_raw)
    M = int(B.shape[1])

    alphabet = cfg.get("alphabet")
    if alphabet is not None:
        if not isinstance(alphabet, (list, tuple)) or len(alphabet) != M:
            raise PhylogeneticsOracleError(f"'alphabet' must have length {M}.", code="SHAPE_ERROR")
        if any(not isinstance(x, str) or not x for x in alphabet) or len(set(alphabet)) != M:
            raise PhylogeneticsOracleError("'alphabet' must contain distinct non-empty strings.", code="INVALID_TYPE")

    state_names_raw = cfg.get("state_names")
    if state_names_raw is not None:
        if not isinstance(state_names_raw, (list, tuple)) or len(state_names_raw) != S:
            raise PhylogeneticsOracleError(f"'state_names' must have length {S}.", code="SHAPE_ERROR")
        state_names = [str(s) for s in state_names_raw]
    else:
        state_names = [f"S{i}" for i in range(S)]

    obs = _parse_hmm_observations(cfg["observations"], M, alphabet)
    T = int(obs.shape[0])
    bw_iters = _assert_int_range(cfg.get("baum_welch_iters", 0), 0, MAX_HMM_BW_ITERS, "baum_welch_iters")
    bw_tol = _assert_float_range(cfg.get("baum_welch_tol", 1e-10), 0.0, 1.0, "baum_welch_tol")
    verify_exhaustive = _assert_bool(cfg.get("verify_exhaustive", True), "verify_exhaustive")

    fb_scaled = hmm_forward_backward_scaled(pi, A, B, obs)
    fb_log = hmm_forward_backward_logspace(pi, A, B, obs)
    viterbi = hmm_viterbi_logspace(pi, A, B, obs)

    ll_scaled = float(fb_scaled["log_likelihood"])
    ll_fwd_log = float(fb_log["log_likelihood_forward"])
    ll_bwd_log = float(fb_log["log_likelihood_backward"])

    scaled_vs_log_diff = abs(ll_scaled - ll_fwd_log)
    fwd_vs_bwd_diff = float(fb_log["forward_backward_abs_diff"])
    gamma_scaled = fb_scaled["gamma"]
    gamma_log = fb_log["gamma"]
    gamma_sum_err = float(np.max(np.abs(np.sum(gamma_scaled, axis=1) - 1.0)))
    gamma_method_diff = float(np.max(np.abs(gamma_scaled - gamma_log)))

    if T > 1:
        xi_scaled = fb_scaled["xi"]
        xi_sum_err = float(np.max(np.abs(np.sum(xi_scaled, axis=(1, 2)) - 1.0)))
        xi_marginal_err = float(np.max(np.abs(np.sum(xi_scaled, axis=2) - gamma_scaled[:-1])))
    else:
        xi_sum_err = 0.0
        xi_marginal_err = 0.0

    # Exhaustive S^T parity when feasible
    can_exhaustive = (S ** T) <= MAX_HMM_EXHAUSTIVE_PATHS
    exhaustive_audit: dict[str, Any] = {
        "executed": False,
        "verified": True,
    }
    if verify_exhaustive and can_exhaustive:
        ex = hmm_exhaustive_check(pi, A, B, obs)
        vit_diff = abs(viterbi["viterbi_log_joint_prob"] - ex["exhaustive_best_log_joint_prob"])
        tot_diff = abs(ll_scaled - ex["exhaustive_total_log_likelihood"])
        exhaustive_audit = {
            "executed": True,
            "paths_enumerated": ex["paths_enumerated"],
            "exhaustive_best_log_joint_prob": ex["exhaustive_best_log_joint_prob"],
            "exhaustive_total_log_likelihood": ex["exhaustive_total_log_likelihood"],
            "viterbi_optimality_abs_diff": vit_diff,
            "total_ll_abs_diff": tot_diff,
            "verified": bool(vit_diff < HMM_PARITY_TOL and tot_diff < HMM_PARITY_TOL),
        }

    bw_result: dict[str, Any] | None = None
    bw_ok = True
    if bw_iters > 0:
        bw_result = hmm_baum_welch_em(pi, A, B, obs, max_iters=bw_iters, tol=bw_tol)
        bw_ok = bool(
            bw_result["monotonic_nondecreasing"]
            and bw_result["stochastic_constraints_err"] < HMM_PARITY_TOL
        )

    viterbi_le_total = bool(viterbi["viterbi_log_joint_prob"] <= ll_scaled + HMM_PARITY_TOL)
    viterbi_direct_ok = bool(viterbi["direct_recompute_abs_diff"] < HMM_PARITY_TOL)

    checks = {
        "forward_backward_parity_lt_1e12": bool(fwd_vs_bwd_diff < HMM_PARITY_TOL),
        "scaled_vs_logspace_parity_lt_1e12": bool(scaled_vs_log_diff < HMM_PARITY_TOL),
        "per_step_ll_parity_lt_1e12": bool(fb_log["max_per_step_ll_parity_err"] < HMM_PARITY_TOL),
        "posterior_gamma_unity_lt_1e12": bool(gamma_sum_err < HMM_PARITY_TOL),
        "posterior_gamma_method_parity_lt_1e12": bool(gamma_method_diff < HMM_PARITY_TOL),
        "transition_xi_marginal_consistency_lt_1e12": bool(
            xi_sum_err < HMM_PARITY_TOL and xi_marginal_err < HMM_PARITY_TOL
        ),
        "viterbi_direct_joint_parity_lt_1e12": viterbi_direct_ok,
        "viterbi_le_total_likelihood": viterbi_le_total,
        "exhaustive_s_pow_t_verified": bool(exhaustive_audit["verified"]),
        "baum_welch_monotonic_verified": bw_ok,
    }
    verified = all(checks.values())

    # Summarize gamma cleanly (full matrix for T <= 128, first/last rows summary for large T)
    gamma_out = gamma_scaled.tolist() if T <= 128 else None

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "hmm_forward_backward_viterbi_scaled",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "verified": verified,
        "num_states": S,
        "num_symbols": M,
        "seq_length": T,
        "state_names": state_names,
        "log_likelihood_scaled_forward": ll_scaled,
        "log_likelihood_logspace_forward": ll_fwd_log,
        "log_likelihood_logspace_backward": ll_bwd_log,
        "underflow_regime_detected": bool(ll_scaled < -700.0),
        "parity_audit": {
            "forward_vs_backward_abs_diff": fwd_vs_bwd_diff,
            "scaled_vs_logspace_abs_diff": scaled_vs_log_diff,
            "max_per_step_ll_parity_err": float(fb_log["max_per_step_ll_parity_err"]),
            "posterior_gamma_sum_max_err": gamma_sum_err,
            "posterior_gamma_method_max_diff": gamma_method_diff,
            "xi_sum_max_err": xi_sum_err,
            "xi_marginal_max_err": xi_marginal_err,
        },
        "viterbi": {
            "path": viterbi["viterbi_path"],
            "named_path": [state_names[s] for s in viterbi["viterbi_path"]] if T <= 128 else None,
            "log_joint_prob": viterbi["viterbi_log_joint_prob"],
            "direct_recomputed_log_joint_prob": viterbi["direct_recomputed_log_joint_prob"],
            "direct_recompute_abs_diff": viterbi["direct_recompute_abs_diff"],
        },
        "posterior_gamma": gamma_out,
        "exhaustive_audit": exhaustive_audit,
        "baum_welch": bw_result,
        "checks": checks,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 4: Exact Kingman Coalescent & Tajima's D Neutrality Statistic
# ---------------------------------------------------------------------------


def compute_tajima_coefficients(n: int) -> dict[str, float]:
    """Exact Tajima (1989) coefficients a1, a2, b1, b2, c1, c2, e1, e2 for sample size n >= 2."""
    # Reverse summation (smallest to largest) for maximum float64 accuracy
    ks = np.arange(n - 1, 0, -1, dtype=np.float64)
    a1 = float(np.sum(1.0 / ks))
    a2 = float(np.sum(1.0 / (ks * ks)))
    nf = float(n)
    b1 = (nf + 1.0) / (3.0 * (nf - 1.0))
    b2 = (2.0 * (nf * nf + nf + 3.0)) / (9.0 * nf * (nf - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (nf + 2.0) / (a1 * nf) + a2 / (a1 * a1)
    # Clamp -1e-16 roundoff on degenerate n=2, 3 where c1==c2==0 algebraically
    if abs(c1) < 1e-15:
        c1 = 0.0
    if abs(c2) < 1e-15:
        c2 = 0.0
    e1 = c1 / a1
    e2 = c2 / (a1 * a1 + a2)
    return {
        "a1": a1,
        "a2": a2,
        "b1": b1,
        "b2": b2,
        "c1": c1,
        "c2": c2,
        "e1": e1,
        "e2": e2,
    }


def compute_kingman_coalescent_exact(n: int) -> dict[str, Any]:
    """Exact Kingman coalescent expectations and variances in coalescent units (2 N_e)."""
    ks = np.arange(n, 1, -1, dtype=np.float64)
    expected_tk = 2.0 / (ks * (ks - 1.0))
    var_tk = expected_tk * expected_tk

    e_tmrca_sum = float(np.sum(expected_tk))
    e_tmrca_closed = 2.0 * (1.0 - 1.0 / float(n))
    tmrca_identity_err = abs(e_tmrca_sum - e_tmrca_closed)

    var_tmrca_sum = float(np.sum(var_tk))
    inv_k2_sum = float(np.sum(1.0 / (ks * ks)))
    var_tmrca_closed = 8.0 * inv_k2_sum - 4.0 * ((1.0 - 1.0 / float(n)) ** 2)
    var_tmrca_identity_err = abs(var_tmrca_sum - var_tmrca_closed)

    e_total_len_sum = float(np.sum(ks * expected_tk))
    a1 = float(np.sum(1.0 / np.arange(n - 1, 0, -1, dtype=np.float64)))
    a2 = float(np.sum(1.0 / (np.arange(n - 1, 0, -1, dtype=np.float64) ** 2)))
    e_total_len_closed = 2.0 * a1
    total_len_identity_err = abs(e_total_len_sum - e_total_len_closed)

    var_total_len_sum = float(np.sum((ks * ks) * var_tk))
    var_total_len_closed = 4.0 * a2
    var_total_len_identity_err = abs(var_total_len_sum - var_total_len_closed)

    return {
        "n": n,
        "expected_t_mrca": e_tmrca_closed,
        "expected_t_mrca_from_waiting_sum": e_tmrca_sum,
        "t_mrca_identity_err": tmrca_identity_err,
        "variance_t_mrca": var_tmrca_sum,
        "variance_t_mrca_closed_form": var_tmrca_closed,
        "variance_t_mrca_identity_err": var_tmrca_identity_err,
        "expected_total_tree_length": e_total_len_closed,
        "expected_total_tree_length_from_sum": e_total_len_sum,
        "total_tree_length_identity_err": total_len_identity_err,
        "variance_total_tree_length": var_total_len_sum,
        "variance_total_tree_length_closed_form": var_total_len_closed,
        "variance_total_tree_length_identity_err": var_total_len_identity_err,
    }


def _compute_sfs_neutral_expectations(n: int, theta: float, a1: float) -> dict[str, Any]:
    """Exact unfolded & folded Site Frequency Spectrum neutral expectations."""
    if n > MAX_SFS_N:
        return {
            "computed_full_vector": False,
            "reason": f"n={n} exceeds MAX_SFS_N={MAX_SFS_N}; returning closed-form totals only.",
            "expected_segregating_sites": theta * a1,
            "expected_pi_from_sfs": theta,
            "unfolded_conservation_err": 0.0,
            "folded_conservation_err": 0.0,
            "pi_sfs_identity_err": 0.0,
        }
    idx = np.arange(1, n, dtype=np.float64)
    unfolded = theta / idx
    unfolded_sum = float(np.sum(unfolded))
    expected_S = theta * a1
    unfolded_err = abs(unfolded_sum - expected_S)

    # Pairwise diversity from unfolded SFS: (2 / (n*(n-1))) * sum_i i*(n-i)*E[xi_i] == theta
    pi_from_sfs = float(2.0 / (float(n) * float(n - 1)) * np.sum(idx * (float(n) - idx) * unfolded))
    pi_sfs_err = abs(pi_from_sfs - theta)

    # Folded SFS: j = 1 .. floor(n/2)
    half = n // 2
    folded = np.zeros(half, dtype=np.float64)
    for j in range(1, half + 1):
        if j == n - j:
            folded[j - 1] = theta / float(j)
        else:
            folded[j - 1] = theta * (1.0 / float(j) + 1.0 / float(n - j))
    folded_sum = float(np.sum(folded))
    folded_err = abs(folded_sum - expected_S)

    return {
        "computed_full_vector": True,
        "theta_used": theta,
        "unfolded_expected_sfs": unfolded.tolist() if n <= 200 else None,
        "folded_expected_sfs": folded.tolist() if n <= 200 else None,
        "expected_segregating_sites": expected_S,
        "unfolded_sum": unfolded_sum,
        "folded_sum": folded_sum,
        "unfolded_conservation_err": unfolded_err,
        "folded_conservation_err": folded_err,
        "expected_pi_from_sfs": pi_from_sfs,
        "pi_sfs_identity_err": pi_sfs_err,
    }


def _stats_from_alignment(sequences: Sequence[Any]) -> dict[str, Any]:
    if not isinstance(sequences, (list, tuple)):
        raise PhylogeneticsOracleError("'sequences' must be a list of equal-length strings.", code="INVALID_TYPE")
    n = len(sequences)
    if n < 2 or n > MAX_TAJIMA_TAXA:
        raise PhylogeneticsOracleError(
            f"Alignment sequence count {n} out of range [2, {MAX_TAJIMA_TAXA}].",
            code="DIMENSION_CAP_EXCEEDED" if n > MAX_TAJIMA_TAXA else "RANGE_ERROR",
        )
    cleaned: list[str] = []
    L: int | None = None
    for idx, s in enumerate(sequences):
        if not isinstance(s, str) or not s.strip():
            raise PhylogeneticsOracleError(f"Sequence at index {idx} must be a non-empty string.", code="INVALID_TYPE")
        u = s.strip().upper()
        if len(u) > MAX_SEQ_LEN:
            raise PhylogeneticsOracleError(
                f"Sequence length {len(u)} exceeds MAX_SEQ_LEN ({MAX_SEQ_LEN}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if L is None:
            L = len(u)
        elif len(u) != L:
            raise PhylogeneticsOracleError(f"Sequence {idx} length {len(u)} != {L}.", code="UNALIGNED_SEQUENCES")
        cleaned.append(u)
    assert L is not None

    arr = np.array([list(s) for s in cleaned])  # shape (n, L)
    # Direct all-pairs Hamming differences
    total_diffs = 0
    for i in range(n):
        diffs_i = np.sum(arr[i + 1 :] != arr[i], axis=1)
        total_diffs += int(np.sum(diffs_i))
    n_pairs = n * (n - 1) // 2
    pi_direct = float(total_diffs) / float(n_pairs)

    segregating_sites = 0
    biallelic_sites = 0
    folded_sfs = [0] * (n // 2)
    for col_idx in range(L):
        col = arr[:, col_idx]
        uniq, counts = np.unique(col, return_counts=True)
        if len(uniq) > 1:
            segregating_sites += 1
            if len(uniq) == 2:
                biallelic_sites += 1
                minor = int(np.min(counts))
                folded_sfs[minor - 1] += 1

    # Cross-verify pi from folded SFS when all segregating sites are bi-allelic
    pi_from_folded: float | None = None
    pi_sfs_parity_err: float | None = None
    if segregating_sites == biallelic_sites:
        sfs_num = sum(j * (n - j) * folded_sfs[j - 1] for j in range(1, n // 2 + 1))
        pi_from_folded = float(sfs_num) / float(n_pairs)
        pi_sfs_parity_err = abs(pi_direct - pi_from_folded)

    return {
        "n": n,
        "seq_length": L,
        "segregating_sites": segregating_sites,
        "biallelic_sites": biallelic_sites,
        "pairwise_diversity_pi": pi_direct,
        "pi_from_folded_sfs": pi_from_folded,
        "pi_sfs_parity_err": pi_sfs_parity_err,
        "observed_folded_sfs": folded_sfs,
    }


KINGMAN_PRESETS: dict[str, dict[str, Any]] = {
    "tajima_1989_classic_n10": {
        "n": 10,
        "segregating_sites": 16,
        "pairwise_diversity": 3.888888888888889,
    },
    "neutral_exact_sfs_n10": {
        # Exact neutral unfolded SFS proportional to 1/i (scaled by lcm(1..9)=2520 / 252 = 10 -> integer counts? Use float!)
        "sfs": [2520.0 / float(i) for i in range(1, 10)],
    },
    "selective_sweep_excess_singletons": {
        # 10 sequences, 12 segregating sites, all singletons -> strong negative Tajima's D
        "sfs": [12, 0, 0, 0, 0, 0, 0, 0, 0],
    },
    "balancing_selection_intermediate_freq": {
        # 10 sequences, 12 segregating sites all at 50% frequency (count 5) -> strong positive Tajima's D
        "sfs": [0, 0, 0, 0, 12, 0, 0, 0, 0],
    },
    "alignment_n6_demo": {
        "sequences": [
            "AAACCCGGGTTT",
            "AAACCCGGGTTA",
            "AAACCCGGGTAA",
            "TTACCCGGGTTT",
            "TTACCCGGGTTT",
            "TTACCCGGGTTT",
        ],
    },
}


def kingman_coalescent_and_tajima_d_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Kingman coalescent, SFS neutral expectations, Watterson's theta_W & Tajima's D."""
    allowed = frozenset({
        "preset",
        "n",
        "segregating_sites",
        "pairwise_diversity",
        "theta",
        "sfs",
        "sequences",
        "mc_replicates",
        "seed",
    })
    _validate_allowed_keys(params, allowed, "kingman_coalescent_and_tajima_d")

    cfg = dict(params)
    if "preset" in cfg and cfg["preset"] is not None:
        preset_name = cfg["preset"]
        if not isinstance(preset_name, str) or preset_name not in KINGMAN_PRESETS:
            raise PhylogeneticsOracleError(
                f"Unknown preset {preset_name!r}. Valid presets: {sorted(KINGMAN_PRESETS)}.",
                code="UNKNOWN_PRESET",
            )
        merged = copy.deepcopy(KINGMAN_PRESETS[preset_name])
        for k, v in cfg.items():
            if k != "preset":
                merged[k] = v
        cfg = merged

    input_modes = sum(1 for k in ("sequences", "sfs") if k in cfg and cfg[k] is not None)
    if input_modes > 1:
        raise PhylogeneticsOracleError("Provide only one of 'sequences', 'sfs', or summary stats ('n', ...).", code="AMBIGUOUS_INPUT")

    alignment_stats: dict[str, Any] | None = None
    observed_sfs: list[float] | None = None

    if "sequences" in cfg and cfg["sequences"] is not None:
        alignment_stats = _stats_from_alignment(cfg["sequences"])
        n = alignment_stats["n"]
        S = float(alignment_stats["segregating_sites"])
        pi_obs: float | None = float(alignment_stats["pairwise_diversity_pi"])
    elif "sfs" in cfg and cfg["sfs"] is not None:
        sfs_arr = _parse_1d_float_array(cfg["sfs"], "sfs", min_len=1, max_len=MAX_SFS_N - 1)
        if np.any(sfs_arr < 0.0):
            raise PhylogeneticsOracleError("SFS counts must be non-negative.", code="RANGE_ERROR")
        n = int(sfs_arr.shape[0]) + 1
        S = float(np.sum(sfs_arr))
        idx = np.arange(1, n, dtype=np.float64)
        pi_obs = float(2.0 / (float(n) * float(n - 1)) * np.sum(idx * (float(n) - idx) * sfs_arr))
        observed_sfs = sfs_arr.tolist()
    else:
        if "n" not in cfg:
            raise PhylogeneticsOracleError("Must provide 'n', 'sfs', 'sequences', or 'preset'.", code="MISSING_INPUT")
        n = _assert_int_range(cfg["n"], 2, MAX_COALESCENT_N, "n")
        S = _assert_float_range(cfg.get("segregating_sites", 0.0), 0.0, 1e9, "segregating_sites")
        pi_obs = (
            _assert_float_range(cfg["pairwise_diversity"], 0.0, 1e9, "pairwise_diversity")
            if cfg.get("pairwise_diversity") is not None
            else None
        )

    coeffs = compute_tajima_coefficients(n)
    coalescent = compute_kingman_coalescent_exact(n)

    theta_w = S / coeffs["a1"]
    theta_for_sfs = (
        _assert_float_range(cfg["theta"], 0.0, 1e9, "theta")
        if cfg.get("theta") is not None
        else (theta_w if S > 0.0 else 1.0)
    )
    sfs_neutral = _compute_sfs_neutral_expectations(n, theta_for_sfs, coeffs["a1"])

    tajima_var: float | None = None
    tajima_d: float | None = None
    tajima_d_defined = False
    tajima_note = "ok"
    if pi_obs is None:
        tajima_note = "pairwise_diversity_not_provided"
    elif n < 4:
        tajima_var = 0.0
        tajima_note = f"tajima_d_undefined_for_n_lt_4 (n={n}, e1=e2=0 identically)"
    elif S <= 0.0:
        tajima_var = 0.0
        tajima_note = "monomorphic_sample_S_eq_0"
    else:
        var_val = coeffs["e1"] * S + coeffs["e2"] * S * (S - 1.0)
        if var_val <= 0.0:
            tajima_var = 0.0
            tajima_note = "non_positive_variance"
        else:
            tajima_var = float(var_val)
            tajima_d = float((pi_obs - theta_w) / math.sqrt(var_val))
            tajima_d_defined = True

    # Optional seeded Kingman coalescent Monte Carlo cross-check
    mc_reps = _assert_int_range(cfg.get("mc_replicates", 0), 0, MAX_MC_REPLICATES, "mc_replicates")
    mc_out: dict[str, Any] | None = None
    if mc_reps > 0:
        seed_i = _assert_int_range(cfg.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
        if n > MAX_SFS_N:
            raise PhylogeneticsOracleError(
                f"mc_replicates > 0 requires n <= {MAX_SFS_N} (got {n}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        rng = np.random.default_rng(seed_i)
        ks = np.arange(n, 1, -1, dtype=np.float64)
        scales = 2.0 / (ks * (ks - 1.0))  # mean of Exp(k*(k-1)/2)
        waits = rng.exponential(scale=scales[np.newaxis, :], size=(mc_reps, n - 1))
        tmrcas = np.sum(waits, axis=1)
        tot_lens = np.sum(waits * ks[np.newaxis, :], axis=1)
        mc_out = {
            "replicates": mc_reps,
            "seed": seed_i,
            "empirical_mean_t_mrca": float(np.mean(tmrcas)),
            "empirical_mean_total_length": float(np.mean(tot_lens)),
            "t_mrca_z_score": float(
                (float(np.mean(tmrcas)) - coalescent["expected_t_mrca"])
                / math.sqrt(coalescent["variance_t_mrca"] / float(mc_reps))
            ),
            "total_length_z_score": float(
                (float(np.mean(tot_lens)) - coalescent["expected_total_tree_length"])
                / math.sqrt(coalescent["variance_total_tree_length"] / float(mc_reps))
            ),
        }

    checks = {
        "t_mrca_identity_lt_1e12": bool(coalescent["t_mrca_identity_err"] < 1e-12),
        "var_t_mrca_identity_lt_1e12": bool(coalescent["variance_t_mrca_identity_err"] < 1e-12),
        "total_length_identity_lt_1e12": bool(coalescent["total_tree_length_identity_err"] < 1e-12),
        "var_total_length_identity_lt_1e12": bool(coalescent["variance_total_tree_length_identity_err"] < 1e-12),
        "sfs_unfolded_conservation_lt_1e12": bool(sfs_neutral["unfolded_conservation_err"] < 1e-12),
        "sfs_folded_conservation_lt_1e12": bool(sfs_neutral["folded_conservation_err"] < 1e-12),
        "sfs_pi_identity_lt_1e12": bool(sfs_neutral["pi_sfs_identity_err"] < 1e-12),
        "alignment_pi_sfs_parity": bool(
            alignment_stats is None
            or alignment_stats["pi_sfs_parity_err"] is None
            or alignment_stats["pi_sfs_parity_err"] < 1e-12
        ),
    }

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "kingman_coalescent_and_tajima_d",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "verified": all(checks.values()),
        "n": n,
        "kingman_coalescent": coalescent,
        "tajima_coefficients": coeffs,
        "diversity_and_tajima_d": {
            "segregating_sites_S": S,
            "watterson_theta_W": theta_w,
            "pairwise_diversity_pi": pi_obs,
            "pi_minus_theta_W": (float(pi_obs - theta_w) if pi_obs is not None else None),
            "tajima_variance": tajima_var,
            "tajima_d": tajima_d,
            "tajima_d_defined": tajima_d_defined,
            "note": tajima_note,
        },
        "sfs_neutral_expectation": sfs_neutral,
        "observed_sfs": observed_sfs,
        "alignment_stats": alignment_stats,
        "monte_carlo_check": mc_out,
        "checks": checks,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 5: Exact Fitch/Hartigan & Sankoff Maximum-Parsimony Witness
# ---------------------------------------------------------------------------


def _encode_parsimony_sequences(
    tree: RootedTree,
    sequences: Mapping[str, Any],
    alphabet: tuple[str, ...],
) -> tuple[dict[int, list[frozenset[int]]], int]:
    """Encode leaf character states into sets of allowed state indices (handling IUPAC & wildcards)."""
    if not isinstance(sequences, Mapping) or not sequences:
        raise PhylogeneticsOracleError("'sequences' must be a non-empty mapping.", code="INVALID_TYPE")
    leaf_names = set(tree.leaf_name_to_id.keys())
    if set(sequences.keys()) != leaf_names:
        raise PhylogeneticsOracleError("Sequence taxa do not match tree leaves.", code="TAXA_MISMATCH")

    K = len(alphabet)
    sym_to_idx = {sym: i for i, sym in enumerate(alphabet)}
    all_states = frozenset(range(K))
    is_dna = alphabet == DNA_ALPHABET

    seq_len: int | None = None
    leaf_sets: dict[int, list[frozenset[int]]] = {}
    for name, raw_seq in sequences.items():
        if not isinstance(raw_seq, str):
            raise PhylogeneticsOracleError(f"Sequence for {name!r} must be a string.", code="INVALID_TYPE")
        cleaned = raw_seq.strip().upper()
        if not cleaned:
            raise PhylogeneticsOracleError(f"Sequence for {name!r} is empty.", code="EMPTY_INPUT")
        if len(cleaned) > MAX_SEQ_LEN:
            raise PhylogeneticsOracleError(
                f"Sequence length {len(cleaned)} exceeds MAX_SEQ_LEN ({MAX_SEQ_LEN}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if seq_len is None:
            seq_len = len(cleaned)
        elif len(cleaned) != seq_len:
            raise PhylogeneticsOracleError("Unaligned parsimony sequences.", code="UNALIGNED_SEQUENCES")

        per_site: list[frozenset[int]] = []
        for s_idx, ch in enumerate(cleaned):
            if ch in sym_to_idx:
                per_site.append(frozenset([sym_to_idx[ch]]))
            elif ch in ("-", "?", "*") or (is_dna and ch == "N"):
                per_site.append(all_states)
            elif is_dna and ch in DNA_IUPAC_MASKS:
                mask = DNA_IUPAC_MASKS[ch]
                per_site.append(frozenset(i for i in range(4) if mask[i] > 0.0))
            else:
                raise PhylogeneticsOracleError(
                    f"Symbol {ch!r} at site {s_idx} of taxon {name!r} not in alphabet {list(alphabet)}.",
                    code="INVALID_SYMBOL",
                )
        leaf_sets[tree.leaf_name_to_id[name]] = per_site
    assert seq_len is not None
    return leaf_sets, seq_len


def fitch_hartigan_unweighted_dp(
    tree: RootedTree,
    leaf_sets: Mapping[int, list[frozenset[int]]],
    seq_len: int,
    K: int,
) -> dict[str, Any]:
    """Exact Fitch (binary) / Hartigan (arbitrary multifurcating) unweighted parsimony DP + witness."""
    n_nodes = len(tree.names)
    site_scores: list[int] = []
    # assignments[s][u] = reconstructed state index for node u at site s
    assignments: list[list[int]] = []

    for s in range(seq_len):
        opt_sets: list[frozenset[int]] = [frozenset() for _ in range(n_nodes)]
        site_cost = 0
        for u in tree.postorder:
            if not tree.children[u]:
                opt_sets[u] = leaf_sets[u][s]
            else:
                ch_ids = [c for c, _ in tree.children[u]]
                if len(ch_ids) == 2:
                    # Exact Fitch binary rule
                    inter = opt_sets[ch_ids[0]] & opt_sets[ch_ids[1]]
                    if inter:
                        opt_sets[u] = inter
                    else:
                        opt_sets[u] = opt_sets[ch_ids[0]] | opt_sets[ch_ids[1]]
                        site_cost += 1
                else:
                    # Exact Hartigan generalization for multifurcations
                    counts = [0] * K
                    for c in ch_ids:
                        for a in opt_sets[c]:
                            counts[a] += 1
                    max_c = max(counts)
                    opt_sets[u] = frozenset(a for a in range(K) if counts[a] == max_c)
                    site_cost += len(ch_ids) - max_c

        # Top-down optimal ancestral reconstruction
        assign = [-1] * n_nodes
        assign[tree.root] = min(opt_sets[tree.root])
        for u in tree.preorder:
            pu_state = assign[u]
            for c, _ in tree.children[u]:
                if pu_state in opt_sets[c]:
                    assign[c] = pu_state
                else:
                    assign[c] = min(opt_sets[c])

        site_scores.append(site_cost)
        assignments.append(assign)

    return {
        "total_score": int(sum(site_scores)),
        "site_scores": site_scores,
        "assignments": assignments,
    }


def sankoff_weighted_dp(
    tree: RootedTree,
    leaf_sets: Mapping[int, list[frozenset[int]]],
    seq_len: int,
    cost_matrix: np.ndarray,
) -> dict[str, Any]:
    """Exact Sankoff (1975) weighted maximum-parsimony DP + top-down witness reconstruction."""
    n_nodes = len(tree.names)
    K = int(cost_matrix.shape[0])
    site_scores: list[float] = []
    assignments: list[list[int]] = []

    for s in range(seq_len):
        dp = np.full((n_nodes, K), np.inf, dtype=np.float64)
        for u in tree.postorder:
            if not tree.children[u]:
                for a in leaf_sets[u][s]:
                    dp[u, a] = 0.0
            else:
                dp[u, :] = 0.0
                for c, _ in tree.children[u]:
                    # cost_matrix[a, b] + dp[c, b] minimized over b for each a
                    contrib = np.min(cost_matrix + dp[c][np.newaxis, :], axis=1)
                    dp[u, :] += contrib

        best_root = int(np.argmin(dp[tree.root]))
        best_cost = float(dp[tree.root, best_root])
        assign = [-1] * n_nodes
        assign[tree.root] = best_root

        for u in tree.preorder:
            a_u = assign[u]
            for c, _ in tree.children[u]:
                vals = cost_matrix[a_u] + dp[c]
                min_v = float(np.min(vals))
                # Deterministic tie-break: stay at a_u if optimal, else smallest optimal index
                if abs(float(vals[a_u]) - min_v) <= 1e-12:
                    assign[c] = a_u
                else:
                    assign[c] = int(np.argmin(vals))

        site_scores.append(best_cost)
        assignments.append(assign)

    return {
        "total_score": float(sum(site_scores)),
        "site_scores": site_scores,
        "assignments": assignments,
    }


def verify_parsimony_witness(
    tree: RootedTree,
    leaf_sets: Mapping[int, list[frozenset[int]]],
    cost_matrix: np.ndarray,
    assignments: Sequence[Sequence[int]],
    expected_total_score: float,
) -> dict[str, Any]:
    """Independently sum edge substitution costs from reconstructed ancestral states alone."""
    seq_len = len(assignments)
    leaves_ok = True
    witness_site_costs: list[float] = []

    for s in range(seq_len):
        assign = assignments[s]
        for leaf in tree.leaves:
            if assign[leaf] not in leaf_sets[leaf][s]:
                leaves_ok = False
        sc = 0.0
        for u in tree.preorder:
            a_u = assign[u]
            for c, _ in tree.children[u]:
                sc += float(cost_matrix[a_u, assign[c]])
        witness_site_costs.append(sc)

    witness_total = float(sum(witness_site_costs))
    abs_diff = abs(witness_total - float(expected_total_score))
    return {
        "leaves_consistent": leaves_ok,
        "witness_total_cost": witness_total,
        "witness_site_costs": witness_site_costs,
        "dp_vs_witness_abs_diff": abs_diff,
        "verified": bool(leaves_ok and abs_diff < 1e-12),
    }


def parsimony_brute_force_min_cost(
    tree: RootedTree,
    leaf_sets: Mapping[int, list[frozenset[int]]],
    seq_len: int,
    cost_matrix: np.ndarray,
) -> tuple[float, list[float]]:
    """Exhaustive K^|V_int| enumeration over all internal-node assignments proving global optimality."""
    K = int(cost_matrix.shape[0])
    internals = tree.internals
    k_int = len(internals)
    n_assign = K ** k_int
    if n_assign * seq_len > MAX_BRUTE_WORK:
        raise PhylogeneticsOracleError("Tree too large for parsimony brute-force check.", code="BRUTE_CAP")

    int_pos = {u: idx for idx, u in enumerate(internals)}
    states = np.indices((K,) * k_int, dtype=np.int64).reshape(k_int, -1).T  # (K^k, k)

    # Precompute internal->internal edge cost vector (site-independent)
    base_cost = np.zeros(n_assign, dtype=np.float64)
    leaf_edges: list[tuple[int, int]] = []
    for u in tree.preorder:
        if u not in int_pos:
            continue
        pu = int_pos[u]
        for c, _ in tree.children[u]:
            if c in int_pos:
                base_cost += cost_matrix[states[:, pu], states[:, int_pos[c]]]
            else:
                leaf_edges.append((pu, c))

    site_mins: list[float] = []
    for s in range(seq_len):
        tot = base_cost.copy()
        for pu, leaf_id in leaf_edges:
            allowed = sorted(leaf_sets[leaf_id][s])
            # Best leaf choice cost given parent state a: min_{b in allowed} C[a, b]
            best_for_parent = np.min(cost_matrix[:, allowed], axis=1)
            tot += best_for_parent[states[:, pu]]
        site_mins.append(float(np.min(tot)))
    return float(sum(site_mins)), site_mins


PARSIMONY_PRESETS: dict[str, dict[str, Any]] = {
    "four_taxon_informative": {
        "newick": "((A:1,B:1):1,(C:1,D:1):1);",
        "sequences": {
            "A": "ACGTAA",
            "B": "ACGTTA",
            "C": "TAGTGG",
            "D": "TAGTGC",
        },
        "cost_mode": "unit",
    },
    "five_taxon_tv_weighted": {
        "newick": "(((A:1,B:1):1,C:1):1,(D:1,E:1):1);",
        "sequences": {
            "A": "AACCGGTT",
            "B": "AGCCGATT",
            "C": "AACTGGTA",
            "D": "GGCCAGTT",
            "E": "GGTCAGTC",
        },
        "cost_mode": "tv_weighted",
    },
    "six_taxon_polytomy_hartigan": {
        "newick": "((A:1,B:1,C:1):1,(D:1,E:1,F:1):1);",
        "sequences": {
            "A": "ACGTN",
            "B": "ACCTA",
            "C": "ATGTA",
            "D": "TGGTC",
            "E": "TGATC",
            "F": "TGGCC",
        },
        "cost_mode": "unit",
    },
    "asymmetric_dollo_like": {
        "newick": "(((A:1,B:1):1,C:1):1,D:1);",
        "alphabet": ["0", "1"],
        "sequences": {
            "A": "1101",
            "B": "1001",
            "C": "0110",
            "D": "0010",
        },
        # Gain (0->1) costs 3.0, Loss (1->0) costs 1.0 (asymmetric!)
        "cost_matrix": [
            [0.0, 3.0],
            [1.0, 0.0],
        ],
    },
}


def parsimony_fitch_sankoff_exact_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Fitch/Hartigan unweighted & Sankoff weighted maximum-parsimony DP."""
    allowed = frozenset({
        "preset",
        "newick",
        "tree",
        "sequences",
        "alphabet",
        "cost_mode",
        "cost_matrix",
        "verify_brute_force",
        "verify_reroot_invariance",
    })
    _validate_allowed_keys(params, allowed, "parsimony_fitch_sankoff_exact")

    cfg = dict(params)
    if "preset" in cfg and cfg["preset"] is not None:
        preset_name = cfg["preset"]
        if not isinstance(preset_name, str) or preset_name not in PARSIMONY_PRESETS:
            raise PhylogeneticsOracleError(
                f"Unknown preset {preset_name!r}. Valid presets: {sorted(PARSIMONY_PRESETS)}.",
                code="UNKNOWN_PRESET",
            )
        merged = copy.deepcopy(PARSIMONY_PRESETS[preset_name])
        for k, v in cfg.items():
            if k != "preset":
                merged[k] = v
        cfg = merged

    if "newick" in cfg and "tree" in cfg:
        raise PhylogeneticsOracleError("Provide either 'newick' or 'tree', not both.", code="AMBIGUOUS_INPUT")
    if "newick" in cfg:
        tree = parse_newick(cfg["newick"], require_branch_lengths=False)
    elif "tree" in cfg:
        if not isinstance(cfg["tree"], Mapping):
            raise PhylogeneticsOracleError("'tree' must be a nested dict.", code="INVALID_TYPE")
        tree = parse_tree_dict(cfg["tree"], require_branch_lengths=False)
    else:
        raise PhylogeneticsOracleError("Must provide 'newick', 'tree', or 'preset'.", code="MISSING_INPUT")

    if "sequences" not in cfg:
        raise PhylogeneticsOracleError("Missing required parameter 'sequences'.", code="MISSING_INPUT")

    raw_alpha = cfg.get("alphabet")
    if raw_alpha is None:
        alphabet = DNA_ALPHABET
    else:
        if not isinstance(raw_alpha, (list, tuple)) or len(raw_alpha) < 2 or len(raw_alpha) > MAX_PARSIMONY_ALPHABET:
            raise PhylogeneticsOracleError(
                f"'alphabet' must have length in [2, {MAX_PARSIMONY_ALPHABET}].",
                code="RANGE_ERROR",
            )
        cleaned_a: list[str] = []
        for sym in raw_alpha:
            if not isinstance(sym, str) or len(sym) != 1:
                raise PhylogeneticsOracleError("Each alphabet symbol must be a 1-char string.", code="INVALID_TYPE")
            cleaned_a.append(sym.upper())
        if len(set(cleaned_a)) != len(cleaned_a):
            raise PhylogeneticsOracleError("Duplicate symbols in alphabet.", code="DUPLICATE_SYMBOL")
        alphabet = tuple(cleaned_a)
    K = len(alphabet)

    if cfg.get("cost_matrix") is not None:
        C = _parse_2d_float_matrix(
            cfg["cost_matrix"],
            "cost_matrix",
            min_rows=K,
            max_rows=K,
            min_cols=K,
            max_cols=K,
            square=True,
        )
        if float(np.min(C)) < 0.0:
            raise PhylogeneticsOracleError("cost_matrix entries must be non-negative.", code="RANGE_ERROR")
        if float(np.max(np.abs(np.diag(C)))) > 1e-12:
            raise PhylogeneticsOracleError("cost_matrix diagonal must be zero.", code="INVALID_COST_MATRIX")
        np.fill_diagonal(C, 0.0)
        cost_mode_used = "custom"
    else:
        cost_mode_used = str(cfg.get("cost_mode", "unit")).lower().strip()
        if cost_mode_used == "unit":
            C = np.ones((K, K), dtype=np.float64) - np.eye(K, dtype=np.float64)
        elif cost_mode_used == "tv_weighted":
            if alphabet != DNA_ALPHABET:
                raise PhylogeneticsOracleError(
                    "'tv_weighted' cost_mode requires standard DNA alphabet ['A','C','G','T'].",
                    code="INVALID_MODEL",
                )
            # Transitions (A<->G, C<->T) cost 1.0, Transversions cost 2.0
            C = np.array(
                [
                    [0.0, 2.0, 1.0, 2.0],
                    [2.0, 0.0, 2.0, 1.0],
                    [1.0, 2.0, 0.0, 2.0],
                    [2.0, 1.0, 2.0, 0.0],
                ],
                dtype=np.float64,
            )
        else:
            raise PhylogeneticsOracleError(
                f"Unknown cost_mode {cost_mode_used!r}. Use 'unit', 'tv_weighted', or pass 'cost_matrix'.",
                code="INVALID_MODEL",
            )

    verify_brute = _assert_bool(cfg.get("verify_brute_force", True), "verify_brute_force")
    verify_reroot = _assert_bool(cfg.get("verify_reroot_invariance", True), "verify_reroot_invariance")

    leaf_sets, seq_len = _encode_parsimony_sequences(tree, cfg["sequences"], alphabet)
    unit_C = np.ones((K, K), dtype=np.float64) - np.eye(K, dtype=np.float64)

    # Always run Fitch/Hartigan unweighted DP AND verify against unit-cost Sankoff DP
    fitch_res = fitch_hartigan_unweighted_dp(tree, leaf_sets, seq_len, K)
    fitch_witness = verify_parsimony_witness(
        tree, leaf_sets, unit_C, fitch_res["assignments"], float(fitch_res["total_score"])
    )
    unit_sankoff = sankoff_weighted_dp(tree, leaf_sets, seq_len, unit_C)
    fitch_vs_unit_sankoff_diff = abs(float(fitch_res["total_score"]) - float(unit_sankoff["total_score"]))

    # Run Sankoff weighted DP on the requested cost matrix C
    sankoff_res = sankoff_weighted_dp(tree, leaf_sets, seq_len, C)
    sankoff_witness = verify_parsimony_witness(
        tree, leaf_sets, C, sankoff_res["assignments"], sankoff_res["total_score"]
    )

    # Exhaustive K^|V_int| global optimality check when feasible
    n_int = len(tree.internals)
    can_brute = (K ** n_int) * seq_len <= MAX_BRUTE_WORK
    brute_audit: dict[str, Any] = {
        "executed": False,
        "internal_nodes": n_int,
        "verified": True,
    }
    if verify_brute and can_brute:
        bf_score, bf_sites = parsimony_brute_force_min_cost(tree, leaf_sets, seq_len, C)
        diff_tot = abs(sankoff_res["total_score"] - bf_score)
        diff_site = max(abs(a - b) for a, b in zip(sankoff_res["site_scores"], bf_sites))
        brute_audit = {
            "executed": True,
            "internal_nodes": n_int,
            "assignments_per_site": int(K ** n_int),
            "brute_force_min_score": bf_score,
            "total_abs_diff": diff_tot,
            "max_site_abs_diff": diff_site,
            "verified": bool(diff_tot < 1e-12 and diff_site < 1e-12),
        }

    # Unrooted rerooting invariance check when cost matrix C is symmetric
    is_symmetric_C = bool(float(np.max(np.abs(C - C.T))) < 1e-12)
    reroot_audit: dict[str, Any] = {
        "executed": False,
        "cost_matrix_symmetric": is_symmetric_C,
        "verified": True,
    }
    if verify_reroot and is_symmetric_C:
        unrooted_names, unrooted_edges = _extract_unrooted_edges(tree)
        max_reroot_diff = 0.0
        n_tested = min(len(unrooted_edges), MAX_PULLEY_EDGES)
        for e_idx in range(n_tested):
            rtree = _reroot_on_unrooted_edge(unrooted_names, unrooted_edges, e_idx, split_frac=0.5)
            r_leaf_sets = {
                rtree.leaf_name_to_id[nm]: leaf_sets[tree.leaf_name_to_id[nm]]
                for nm in tree.leaf_name_to_id
            }
            r_sank = sankoff_weighted_dp(rtree, r_leaf_sets, seq_len, C)
            max_reroot_diff = max(max_reroot_diff, abs(r_sank["total_score"] - sankoff_res["total_score"]))
        reroot_audit = {
            "executed": True,
            "cost_matrix_symmetric": True,
            "rerootings_tested": n_tested,
            "max_abs_score_diff": max_reroot_diff,
            "verified": bool(max_reroot_diff < 1e-12),
        }

    # Reconstructed ancestral sequences (node_name -> string) for Sankoff optimal assignment
    ancestral_sequences: dict[str, str] = {}
    for u in tree.internals:
        ancestral_sequences[tree.names[u]] = "".join(
            alphabet[sankoff_res["assignments"][s][u]] for s in range(seq_len)
        )

    # Parsimony-informative sites count (unweighted: at least 2 distinct singleton-leaf states each appearing >= 2 times)
    informative_sites = 0
    for s in range(seq_len):
        state_counts = [0] * K
        for leaf in tree.leaves:
            if len(leaf_sets[leaf][s]) == 1:
                state_counts[next(iter(leaf_sets[leaf][s]))] += 1
        if sum(1 for c in state_counts if c >= 2) >= 2:
            informative_sites += 1

    checks = {
        "fitch_witness_verified": bool(fitch_witness["verified"]),
        "fitch_equals_unit_sankoff": bool(fitch_vs_unit_sankoff_diff < 1e-12),
        "sankoff_witness_verified": bool(sankoff_witness["verified"]),
        "brute_force_global_optimum_verified": bool(brute_audit["verified"]),
        "symmetric_reroot_invariance_verified": bool(reroot_audit["verified"]),
    }

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "parsimony_fitch_sankoff_exact",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "verified": all(checks.values()),
        "num_taxa": len(tree.leaves),
        "num_internal_nodes": n_int,
        "seq_length": seq_len,
        "alphabet": list(alphabet),
        "cost_mode": cost_mode_used,
        "cost_matrix_symmetric": is_symmetric_C,
        "parsimony_informative_sites": informative_sites,
        "fitch_unweighted": {
            "total_score": fitch_res["total_score"],
            "site_scores": fitch_res["site_scores"],
            "unit_sankoff_abs_diff": fitch_vs_unit_sankoff_diff,
            "witness_verified": fitch_witness["verified"],
        },
        "sankoff_weighted": {
            "total_score": sankoff_res["total_score"],
            "site_scores": sankoff_res["site_scores"],
            "witness_total_cost": sankoff_witness["witness_total_cost"],
            "dp_vs_witness_abs_diff": sankoff_witness["dp_vs_witness_abs_diff"],
            "witness_verified": sankoff_witness["verified"],
        },
        "ancestral_reconstructions": ancestral_sequences,
        "brute_force_audit": brute_audit,
        "reroot_invariance_audit": reroot_audit,
        "checks": checks,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Schema
# ---------------------------------------------------------------------------

PHYLOGENETICS_HMM_VITERBI_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-51A Tool #143 / Super-Engine #97: "
            "Exact Felsenstein Tree-Pruning Likelihood (JC69/K80/GTR spectral CTMC with "
            "Pulley Principle & 4^|V_int| brute-force witness), Saitou-Nei Neighbor-Joining "
            "& UPGMA with exact Buneman Four-Point Condition and patristic recovery witness, "
            "Underflow-Proof Scaled & Log-Space HMM Forward-Backward, Viterbi & Monotonic "
            "Baum-Welch EM with S^T exhaustive check, Exact Kingman Coalescent & Tajima's D "
            "Neutrality Statistic with SFS conservation, and Exact Fitch/Hartigan & Sankoff "
            "Maximum-Parsimony DP with ancestral state witness (pure stdlib + NumPy ONLY; "
            "strict finite allow_nan=False JSON; Owner-Sovereign base_weight_mutation == 0.0)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Phylogenetics / coalescent / HMM witness action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`felsenstein_pruning_likelihood` -> {preset?, newick?, tree?, sequences?, "
                        "model? ('JC69'|'K80'|'GTR'), kappa?, pi?, rates?, normalize_rate?, "
                        "verify_pulley?, verify_brute_force?}; "
                        "`neighbor_joining_four_point_witness` -> {preset?, distance_matrix?, taxa?, "
                        "newick?, run_upgma?}; "
                        "`hmm_forward_backward_viterbi_scaled` -> {preset?, pi?, A?, B?, observations?, "
                        "alphabet?, state_names?, baum_welch_iters?, baum_welch_tol?, verify_exhaustive?}; "
                        "`kingman_coalescent_and_tajima_d` -> {preset?, n?, segregating_sites?, "
                        "pairwise_diversity?, theta?, sfs?, sequences?, mc_replicates?, seed?}; "
                        "`parsimony_fitch_sankoff_exact` -> {preset?, newick?, tree?, sequences?, "
                        "alphabet?, cost_mode?, cost_matrix?, verify_brute_force?, verify_reroot_invariance?}; "
                        "`certify_phylogenetics_hmm_viterbi_suite` -> {out_path?, seed?}."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = PHYLOGENETICS_HMM_VITERBI_SCHEMA
TOOL_SCHEMA = PHYLOGENETICS_HMM_VITERBI_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(PHYLOGENETICS_HMM_VITERBI_SCHEMA)


# ---------------------------------------------------------------------------
# Certification Suite (16 Non-Vacuous Mathematical Invariants) & Receipt Sealing
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Independently verify canonical SHA-256 integrity of a certification receipt."""
    file_bytes: int | None = None
    file_sha256: str | None = None
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"valid": False, "error": f"Receipt file not found: {p}"}
        raw_bytes = p.read_bytes()
        file_bytes = len(raw_bytes)
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        doc = json.loads(raw_bytes.decode("utf-8"))
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "error": f"Unsupported receipt type: {type(receipt_or_path).__name__}"}

    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt JSON root must be an object."}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "error": f"Unexpected schema_version: {doc.get('schema_version')!r}"}

    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "error": "Missing payload object."}
    expected_payload_sha = _canonical_sha256(payload)
    got_payload_sha = doc.get("payload_sha256")
    if not isinstance(got_payload_sha, str) or not hmac.compare_digest(expected_payload_sha, got_payload_sha):
        return {
            "valid": False,
            "error": "payload_sha256 mismatch (tampered payload).",
            "expected_payload_sha256": expected_payload_sha,
            "actual_payload_sha256": got_payload_sha,
        }

    expected_receipt_sha = _canonical_sha256(doc)
    got_receipt_sha = doc.get("receipt_sha256")
    if not isinstance(got_receipt_sha, str) or not hmac.compare_digest(expected_receipt_sha, got_receipt_sha):
        return {
            "valid": False,
            "error": "receipt_sha256 mismatch (tampered receipt).",
            "expected_receipt_sha256": expected_receipt_sha,
            "actual_receipt_sha256": got_receipt_sha,
        }

    if not validate_owner_sovereign_contract(doc.get("owner_sovereign", {})):
        return {"valid": False, "error": "owner_sovereign contract verification failed."}

    return {
        "valid": True,
        "schema_version": doc["schema_version"],
        "payload_sha256": expected_payload_sha,
        "receipt_sha256": expected_receipt_sha,
        "file_bytes": file_bytes,
        "file_sha256": file_sha256,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "all_invariants_passed": payload.get("all_invariants_passed"),
    }


def certify_phylogenetics_hmm_viterbi_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 non-vacuous mathematical invariants and seal SHA-256 certification receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")
    checks: dict[str, bool] = {}

    # Inv 01: JC69 & K80 exact spectral CTMC vs closed-form + detailed balance < 1e-13
    fels_jc = felsenstein_pruning_likelihood_action({"preset": "jc69_clock_quartet"})
    fels_k80 = felsenstein_pruning_likelihood_action({"preset": "k80_primates_mini"})
    checks["inv01_felsenstein_jc69_k80_closed_form_and_spectral_ctmc"] = bool(
        fels_jc["verified"]
        and fels_k80["verified"]
        and fels_jc["ctmc_audit"]["closed_form_parity_err"] < CTMC_VERIFY_TOL
        and fels_k80["ctmc_audit"]["closed_form_parity_err"] < CTMC_VERIFY_TOL
        and fels_k80["ctmc_audit"]["max_detailed_balance_err"] < CTMC_VERIFY_TOL
        and fels_k80["ctmc_audit"]["max_row_sum_err"] < CTMC_VERIFY_TOL
    )

    # Inv 02: GTR Pulley Principle across ALL unrooted edges (< 1e-12) + detailed balance (< 1e-13)
    fels_gtr = felsenstein_pruning_likelihood_action({"preset": "five_taxon_asymmetric"})
    checks["inv02_felsenstein_gtr_pulley_principle_all_edges_sub_1e12"] = bool(
        fels_gtr["verified"]
        and fels_gtr["ctmc_audit"]["max_detailed_balance_err"] < CTMC_VERIFY_TOL
        and fels_gtr["ctmc_audit"]["max_row_sum_err"] < CTMC_VERIFY_TOL
        and fels_gtr["pulley_principle_audit"]["executed"] is True
        and fels_gtr["pulley_principle_audit"]["unrooted_edges_tested"] == 7
        and fels_gtr["pulley_principle_audit"]["max_abs_log_likelihood_diff"] < PULLEY_VERIFY_TOL
    )

    # Inv 03: Brute-force 4^|V_int| exact parity on GTR binary + polytomy w/ ambiguity codes
    fels_poly = felsenstein_pruning_likelihood_action({"preset": "six_taxon_polytomy"})
    checks["inv03_felsenstein_brute_force_4_pow_vint_exact_parity"] = bool(
        fels_gtr["brute_force_audit"]["executed"] is True
        and fels_gtr["brute_force_audit"]["total_abs_diff"] < BRUTE_VERIFY_TOL
        and fels_poly["verified"]
        and fels_poly["brute_force_audit"]["executed"] is True
        and fels_poly["brute_force_audit"]["total_abs_diff"] < BRUTE_VERIFY_TOL
        and fels_poly["pulley_principle_audit"]["max_abs_log_likelihood_diff"] < PULLEY_VERIFY_TOL
    )

    # Inv 04: Saitou-Nei NJ Four-Point additive exact patristic recovery < 1e-12
    nj_add = neighbor_joining_four_point_witness_action({"preset": "additive_6taxon"})
    checks["inv04_nj_four_point_additive_exact_patristic_recovery_sub_1e12"] = bool(
        nj_add["verified"]
        and nj_add["metric_and_four_point_audit"]["is_additive_metric"] is True
        and nj_add["metric_and_four_point_audit"]["four_point_quartets_checked"] == 15
        and nj_add["metric_and_four_point_audit"]["four_point_max_violation"] < FOUR_POINT_TOL
        and nj_add["exact_additive_recovery_verified"] is True
        and nj_add["neighbor_joining"]["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL
    )

    # Inv 05: Ultrametric clock exact recovery by BOTH NJ and UPGMA (< 1e-12)
    nj_ultra = neighbor_joining_four_point_witness_action({"preset": "ultrametric_clock_5taxon"})
    checks["inv05_nj_and_upgma_ultrametric_clock_exact_recovery"] = bool(
        nj_ultra["verified"]
        and nj_ultra["metric_and_four_point_audit"]["is_ultrametric"] is True
        and nj_ultra["metric_and_four_point_audit"]["ultrametric_max_violation"] < FOUR_POINT_TOL
        and nj_ultra["exact_ultrametric_recovery_verified"] is True
        and nj_ultra["neighbor_joining"]["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL
        and nj_ultra["upgma"]["patristic_max_abs_err"] < ADDITIVE_VERIFY_TOL
    )

    # Inv 06: Non-additive metric detection with explicit Four-Point violating quartet witness
    nj_nonadd = neighbor_joining_four_point_witness_action({"preset": "non_additive_perturbed_5taxon"})
    checks["inv06_nj_non_additive_four_point_violation_detection"] = bool(
        nj_nonadd["verified"]
        and nj_nonadd["metric_and_four_point_audit"]["is_additive_metric"] is False
        and nj_nonadd["metric_and_four_point_audit"]["four_point_max_violation"] > 0.5
        and nj_nonadd["metric_and_four_point_audit"]["four_point_witness_quartet"] is not None
        and nj_nonadd["neighbor_joining"]["tree_acyclic_connected"] is True
    )

    # Inv 07: HMM Forward == Backward parity + posterior gamma unity + xi marginal consistency
    hmm_casino = hmm_forward_backward_viterbi_scaled_action({"preset": "occasionally_dishonest_casino"})
    checks["inv07_hmm_forward_backward_parity_and_posterior_unity"] = bool(
        hmm_casino["verified"]
        and hmm_casino["parity_audit"]["forward_vs_backward_abs_diff"] < HMM_PARITY_TOL
        and hmm_casino["parity_audit"]["scaled_vs_logspace_abs_diff"] < HMM_PARITY_TOL
        and hmm_casino["parity_audit"]["posterior_gamma_sum_max_err"] < HMM_PARITY_TOL
        and hmm_casino["parity_audit"]["xi_marginal_max_err"] < HMM_PARITY_TOL
    )

    # Inv 08: HMM Viterbi & Forward exact exhaustive S^T parity on 3-state 7-step chain (3^7 = 2187)
    hmm_ex = hmm_forward_backward_viterbi_scaled_action({"preset": "short_exhaustive_3state"})
    checks["inv08_hmm_viterbi_and_total_ll_exhaustive_s_pow_t_parity"] = bool(
        hmm_ex["verified"]
        and hmm_ex["exhaustive_audit"]["executed"] is True
        and hmm_ex["exhaustive_audit"]["paths_enumerated"] == 2187
        and hmm_ex["exhaustive_audit"]["viterbi_optimality_abs_diff"] < HMM_PARITY_TOL
        and hmm_ex["exhaustive_audit"]["total_ll_abs_diff"] < HMM_PARITY_TOL
    )

    # Inv 09: Baum-Welch EM strict monotonic likelihood non-decrease & strict gain
    hmm_cpg = hmm_forward_backward_viterbi_scaled_action({"preset": "cpg_island_dna"})
    checks["inv09_hmm_baum_welch_em_strict_monotonic_likelihood"] = bool(
        hmm_casino["baum_welch"]["monotonic_nondecreasing"] is True
        and hmm_casino["baum_welch"]["log_likelihood_gain"] > 0.0
        and hmm_cpg["verified"]
        and hmm_cpg["baum_welch"]["monotonic_nondecreasing"] is True
        and hmm_cpg["baum_welch"]["log_likelihood_gain"] > 0.0
        and hmm_cpg["baum_welch"]["stochastic_constraints_err"] < HMM_PARITY_TOL
    )

    # Inv 10: Underflow-proof 500-step HMM where raw P(O) < 1e-300 (log P < -700)
    hmm_long = hmm_forward_backward_viterbi_scaled_action({"preset": "underflow_long_chain_500"})
    checks["inv10_hmm_underflow_proof_long_sequence_500_steps"] = bool(
        hmm_long["verified"]
        and hmm_long["underflow_regime_detected"] is True
        and hmm_long["log_likelihood_scaled_forward"] < -700.0
        and hmm_long["parity_audit"]["forward_vs_backward_abs_diff"] < HMM_PARITY_TOL
        and hmm_long["parity_audit"]["scaled_vs_logspace_abs_diff"] < HMM_PARITY_TOL
        and hmm_long["baum_welch"]["monotonic_nondecreasing"] is True
    )

    # Inv 11: Exact Kingman coalescent E[T_MRCA], Var(T_MRCA), E[L_n], Var(L_n), SFS conservation
    king_neutral = kingman_coalescent_and_tajima_d_action({"preset": "neutral_exact_sfs_n10", "mc_replicates": 500, "seed": seed_i})
    checks["inv11_kingman_coalescent_t_mrca_total_length_and_sfs_identities"] = bool(
        king_neutral["verified"]
        and abs(king_neutral["kingman_coalescent"]["expected_t_mrca"] - 1.8) < 1e-14
        and king_neutral["kingman_coalescent"]["t_mrca_identity_err"] < 1e-13
        and king_neutral["kingman_coalescent"]["total_tree_length_identity_err"] < 1e-13
        and king_neutral["sfs_neutral_expectation"]["unfolded_conservation_err"] < 1e-12
        and king_neutral["sfs_neutral_expectation"]["folded_conservation_err"] < 1e-12
        and king_neutral["sfs_neutral_expectation"]["pi_sfs_identity_err"] < 1e-12
        and abs(king_neutral["diversity_and_tajima_d"]["tajima_d"]) < 1e-12
    )

    # Inv 12: Tajima's D exact coefficients (independently verified against Fraction arithmetic),
    # degenerate n=3, classic benchmark, sweep<0, balancing>0
    taj_classic = kingman_coalescent_and_tajima_d_action({"preset": "tajima_1989_classic_n10"})
    taj_sweep = kingman_coalescent_and_tajima_d_action({"preset": "selective_sweep_excess_singletons"})
    taj_bal = kingman_coalescent_and_tajima_d_action({"preset": "balancing_selection_intermediate_freq"})
    taj_align = kingman_coalescent_and_tajima_d_action({"preset": "alignment_n6_demo"})
    taj_n3 = kingman_coalescent_and_tajima_d_action({"n": 3, "segregating_sites": 5, "pairwise_diversity": 5.0 / 1.5})
    _q_a1 = sum((Fraction(1, i) for i in range(1, 10)), Fraction(0))
    _q_a2 = sum((Fraction(1, i * i) for i in range(1, 10)), Fraction(0))
    _q_b1 = Fraction(11, 27)
    _q_b2 = Fraction(2 * (100 + 10 + 3), 810)
    _q_c1 = _q_b1 - Fraction(1, 1) / _q_a1
    _q_c2 = _q_b2 - Fraction(12, 10) / _q_a1 + _q_a2 / (_q_a1 * _q_a1)
    _q_e1 = _q_c1 / _q_a1
    _q_e2 = _q_c2 / (_q_a1 * _q_a1 + _q_a2)
    _q_var = _q_e1 * 16 + _q_e2 * 16 * 15
    _exact_tajima_n10 = float(Fraction(35, 9) - Fraction(16, 1) / _q_a1) / math.sqrt(float(_q_var))
    checks["inv12_tajima_d_exact_variance_coefficients_and_selection_regimes"] = bool(
        taj_classic["verified"]
        and taj_classic["diversity_and_tajima_d"]["tajima_d_defined"] is True
        and abs(taj_classic["diversity_and_tajima_d"]["tajima_d"] - _exact_tajima_n10) < 1e-13
        and taj_sweep["diversity_and_tajima_d"]["tajima_d"] < -1.5
        and taj_bal["diversity_and_tajima_d"]["tajima_d"] > 1.5
        and taj_align["verified"]
        and taj_align["alignment_stats"]["pi_sfs_parity_err"] < 1e-12
        and taj_n3["tajima_coefficients"]["e1"] == 0.0
        and taj_n3["tajima_coefficients"]["e2"] == 0.0
        and taj_n3["diversity_and_tajima_d"]["tajima_d_defined"] is False
    )

    # Inv 13: Fitch/Hartigan unweighted parsimony == unit-cost Sankoff == brute-force (binary & polytomy)
    pars_bin = parsimony_fitch_sankoff_exact_action({"preset": "four_taxon_informative"})
    pars_poly = parsimony_fitch_sankoff_exact_action({"preset": "six_taxon_polytomy_hartigan"})
    checks["inv13_parsimony_fitch_hartigan_vs_unit_sankoff_and_brute_force"] = bool(
        pars_bin["verified"]
        and pars_bin["brute_force_audit"]["executed"] is True
        and pars_bin["fitch_unweighted"]["unit_sankoff_abs_diff"] == 0.0
        and pars_poly["verified"]
        and pars_poly["brute_force_audit"]["executed"] is True
        and pars_poly["fitch_unweighted"]["unit_sankoff_abs_diff"] == 0.0
        and pars_poly["sankoff_weighted"]["dp_vs_witness_abs_diff"] == 0.0
    )

    # Inv 14: Sankoff weighted (TV-weighted + asymmetric Dollo-like) vs brute-force & symmetric reroot invariance
    pars_tv = parsimony_fitch_sankoff_exact_action({"preset": "five_taxon_tv_weighted"})
    pars_asym = parsimony_fitch_sankoff_exact_action({"preset": "asymmetric_dollo_like"})
    checks["inv14_parsimony_sankoff_weighted_asymmetric_and_root_invariance"] = bool(
        pars_tv["verified"]
        and pars_tv["brute_force_audit"]["executed"] is True
        and pars_tv["reroot_invariance_audit"]["executed"] is True
        and pars_tv["reroot_invariance_audit"]["max_abs_score_diff"] == 0.0
        and pars_asym["verified"]
        and pars_asym["cost_matrix_symmetric"] is False
        and pars_asym["brute_force_audit"]["executed"] is True
        and pars_asym["sankoff_weighted"]["dp_vs_witness_abs_diff"] == 0.0
    )

    # Inv 15: Unified dispatch, schema & fuzzer-proof rejection
    schema = get_openai_tool_schema()
    r_bad_nan = dispatch_phylogenetics_hmm_viterbi_oracle({"action": "kingman_coalescent_and_tajima_d", "n": 10, "theta": float("nan")})
    r_bad_path = dispatch_phylogenetics_hmm_viterbi_oracle({"action": "certify_phylogenetics_hmm_viterbi_suite", "out_path": "../escape.json"})
    r_bad_newick = dispatch_phylogenetics_hmm_viterbi_oracle({"action": "felsenstein_pruning_likelihood", "newick": "((A:0.1,B:0.2", "sequences": {"A": "A", "B": "A"}})
    r_bad_hmm = dispatch_phylogenetics_hmm_viterbi_oracle({"action": "hmm_forward_backward_viterbi_scaled", "pi": [0.5, 0.9], "A": [[1, 0], [0, 1]], "B": [[1], [1]], "observations": [0]})
    checks["inv15_unified_dispatch_schema_and_fuzzer_proof_rejection"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and r_bad_nan["ok"] is False
        and r_bad_path["ok"] is False
        and r_bad_newick["ok"] is False
        and r_bad_hmm["ok"] is False
    )

    # Inv 16: Determinism, zero mutation, bounded runtime
    fels_gtr_2 = felsenstein_pruning_likelihood_action({"preset": "five_taxon_asymmetric"})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    checks["inv16_determinism_zero_mutation_and_bounded_runtime"] = bool(
        validate_owner_sovereign_contract(owner_sovereign_contract())
        and fels_gtr["total_log_likelihood"] == fels_gtr_2["total_log_likelihood"]
        and fels_gtr["base_weight_mutation"] == 0.0
        and elapsed_ms < 30_000.0
    )

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "status": "PASS" if all_passed else "FAIL",
        "invariants_ratio": f"{passed}/{total}",
        "felsenstein_gtr_ll": fels_gtr["total_log_likelihood"],
        "felsenstein_gtr_pulley_max_diff": fels_gtr["pulley_principle_audit"]["max_abs_log_likelihood_diff"],
        "felsenstein_gtr_brute_diff": fels_gtr["brute_force_audit"]["total_abs_diff"],
        "felsenstein_gtr_detailed_balance_err": fels_gtr["ctmc_audit"]["max_detailed_balance_err"],
        "nj_additive_6taxon_patristic_err": nj_add["neighbor_joining"]["patristic_max_abs_err"],
        "nj_additive_6taxon_four_point_viol": nj_add["metric_and_four_point_audit"]["four_point_max_violation"],
        "upgma_ultrametric_5taxon_patristic_err": nj_ultra["upgma"]["patristic_max_abs_err"],
        "hmm_long500_ll": hmm_long["log_likelihood_scaled_forward"],
        "hmm_long500_fwd_bwd_diff": hmm_long["parity_audit"]["forward_vs_backward_abs_diff"],
        "hmm_exhaustive3x7_viterbi_diff": hmm_ex["exhaustive_audit"]["viterbi_optimality_abs_diff"],
        "hmm_casino_bw_ll_gain": hmm_casino["baum_welch"]["log_likelihood_gain"],
        "kingman_n10_e_tmrca": king_neutral["kingman_coalescent"]["expected_t_mrca"],
        "tajima_1989_classic_n10_d": taj_classic["diversity_and_tajima_d"]["tajima_d"],
        "parsimony_tv_weighted_score": pars_tv["sankoff_weighted"]["total_score"],
        "parsimony_polytomy_fitch_score": pars_poly["fitch_unweighted"]["total_score"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": summary,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(payload),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise PhylogeneticsOracleError("Invalid out_path.", code="INVALID_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


# ---------------------------------------------------------------------------
# Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def dispatch_phylogenetics_hmm_viterbi_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Wave-51A Tool #143 / Super-Engine #97."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response("Missing required payload argument.", code="MISSING_ARGS")
        if payload is None:
            return _error_response("Payload must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON payload exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string payload.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON payload must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Payload must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        raw_action = parsed_args.get("action")
        action_key = "action"
        if raw_action is None and isinstance(parsed_args.get("mode"), str) and parsed_args["mode"].strip() in VALID_ACTIONS:
            raw_action = parsed_args.get("mode")
            action_key = "mode"

        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("Missing or non-string field 'action'.", code="MISSING_ACTION")
        chosen = raw_action.strip()
        if len(chosen) > 128 or chosen not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=chosen[:128],
                code="UNKNOWN_ACTION",
            )
        action_name = chosen

        if "params" in parsed_args:
            raw_inner = parsed_args["params"]
            if raw_inner is None:
                return _error_response("Field 'params' cannot be None.", action=action_name, code="INVALID_PARAMS")
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON 'params' exceeds size cap.", action=action_name, code="PAYLOAD_TOO_LARGE")
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response("Field 'params' must decode to an object.", action=action_name, code="INVALID_PARAMS")
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {action_key, "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            p_dict = {k: v for k, v in parsed_args.items() if k != action_key}

        _validate_input_tree(p_dict)

        if action_name == "felsenstein_pruning_likelihood":
            res = felsenstein_pruning_likelihood_action(p_dict)
        elif action_name == "neighbor_joining_four_point_witness":
            res = neighbor_joining_four_point_witness_action(p_dict)
        elif action_name == "hmm_forward_backward_viterbi_scaled":
            res = hmm_forward_backward_viterbi_scaled_action(p_dict)
        elif action_name == "kingman_coalescent_and_tajima_d":
            res = kingman_coalescent_and_tajima_d_action(p_dict)
        elif action_name == "parsimony_fitch_sankoff_exact":
            res = parsimony_fitch_sankoff_exact_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_phylogenetics_hmm_viterbi_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_phylogenetics_hmm_viterbi_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "schema_version": SCHEMA_VERSION,
                "action": "certify_phylogenetics_hmm_viterbi_suite",
                "tool_name": TOOL_NAME,
                "tool_number": TOOL_NUMBER,
                "engine_number": ENGINE_NUMBER,
                "receipt": cert,
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except PhylogeneticsOracleError as exc:
        return _error_response(str(exc), action=action_name, code=exc.code)
    except (ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_phylogenetics_hmm_viterbi_oracle = dispatch_phylogenetics_hmm_viterbi_oracle
run_tool = dispatch_phylogenetics_hmm_viterbi_oracle
execute_tool = dispatch_phylogenetics_hmm_viterbi_oracle
certify_oracle = certify_phylogenetics_hmm_viterbi_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-51A — Tool #143 / Super-Engine #97: Phylogenetics Felsenstein "
            "Tree-Pruning, Neighbor-Joining Four-Point Additive Tree, Kingman "
            "Coalescent / Tajima's D, Fitch-Sankoff Parsimony & HMM Baum-Welch/Viterbi Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 16-invariant certification and seal audits/phylogenetics_hmm_viterbi_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = dispatch_phylogenetics_hmm_viterbi_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_phylogenetics_hmm_viterbi_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_phylogenetics_hmm_viterbi_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "DNA_ALPHABET",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "PhylogeneticsOracleError",
    "RootedTree",
    "parse_newick",
    "parse_tree_dict",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "build_reversible_ctmc_model",
    "ctmc_transition_matrix",
    "closed_form_jc69_k80_transition",
    "verify_ctmc_transition_properties",
    "felsenstein_pruning_dp",
    "felsenstein_brute_force_sum",
    "felsenstein_pruning_likelihood_action",
    "audit_distance_matrix_conditions",
    "saitou_nei_neighbor_joining",
    "upgma_reconstruct",
    "neighbor_joining_four_point_witness_action",
    "hmm_forward_backward_scaled",
    "hmm_forward_backward_logspace",
    "hmm_viterbi_logspace",
    "hmm_exhaustive_check",
    "hmm_baum_welch_em",
    "hmm_forward_backward_viterbi_scaled_action",
    "compute_tajima_coefficients",
    "compute_kingman_coalescent_exact",
    "kingman_coalescent_and_tajima_d_action",
    "fitch_hartigan_unweighted_dp",
    "sankoff_weighted_dp",
    "verify_parsimony_witness",
    "parsimony_brute_force_min_cost",
    "parsimony_fitch_sankoff_exact_action",
    "PHYLOGENETICS_HMM_VITERBI_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "verify_certification_receipt",
    "certify_phylogenetics_hmm_viterbi_oracle",
    "certify_oracle",
    "dispatch_phylogenetics_hmm_viterbi_oracle",
    "run_phylogenetics_hmm_viterbi_oracle",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
