#!/usr/bin/env python3
"""Wave-42A — Tool #123 / Super-Engine #77: Exact Information & Coding Theory
(GF(256) Reed-Solomon Berlekamp-Massey/Chien/Forney, Sparse LDPC Sum-Product LLR
Belief Propagation, Shannon Capacity / Blahut-Arimoto / Classical Coding Bounds)
& Compressed Sensing (ADMM Basis Pursuit, FISTA LASSO, Mutual Coherence & RIP) Oracle.

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess shell, ZERO network I/O, strict finite RFC-8259
JSON `allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems (Zero Shallow Stubs):
  1. `reed_solomon_gf256_codec`:
     - Exact Galois Field GF(2^8) arithmetic modulo primitive polynomial
       p(x) = x^8 + x^4 + x^3 + x^2 + 1 (0x11d), primitive element alpha = 2
       of multiplicative order 255, cross-checked exhaustively (all 65,536
       products) against direct carryless polynomial multiplication mod 0x11d.
     - Systematic RS(n, k) encoder over GF(256) with 2t = n - k parity symbols
       and configurable first consecutive root b (`fcr`), verifying all 2t
       codeword syndromes vanish identically.
     - Full algebraic bounded-distance decoder: syndrome evaluation, exact
       Berlekamp-Massey LFSR synthesis of error-locator polynomial Lambda(x),
       Chien search over all codeword positions, exact Forney algorithm for
       error magnitudes e_l = X_l^(1 - b) * Omega(X_l^-1) / Lambda'(X_l^-1),
       and post-correction 2t-syndrome verification cleanly detecting > t
       uncorrectable corruptions.

  2. `ldpc_belief_propagation_and_shannon`:
     - Exact GF(2) Gauss-Jordan RREF construction of systematic generator matrix
       G from any sparse binary parity-check matrix H in F_2^{m x n}, certifying
       H G^T = 0 (mod 2) identically, plus girth >= 6 (zero 4-cycle) quasi-cyclic
       regular (3, 6) LDPC ensembles and classical Hamming codes.
     - Vectorized exact Sum-Product Log-Likelihood Ratio (LLR) Belief Propagation
       over AWGN (BPSK) and BSC channels with division-free prefix/suffix tanh
       check-node updates, early stopping on exact H x_hat = 0 (mod 2), and
       Monte Carlo BER reduction benchmarking vs uncoded hard decisions.
     - Exact Shannon channel capacities (BSC, BEC, real/complex AWGN, asymmetric
       Z-channel), exact Blahut-Arimoto DMC capacity solver with provable
       Csiszar-Tusnady upper/lower duality gap certificate (< 1e-10), and exact
       Singleton, Hamming (sphere-packing), and Gilbert-Varshamov coding bounds.

  3. `compressed_sensing_l1_recovery`:
     - Exact ADMM Basis Pursuit solver for min ||x||_1 s.t. Phi x = y using
       thin QR prefactorization of Phi^T (machine-precision affine projection
       with zero normal-equation squaring), over-relaxation, adaptive rho
       balancing, and explicit KKT dual optimality certificate verification.
     - Exact FISTA LASSO solver for min 0.5 ||Phi x - y||_2^2 + lambda ||x||_1
       with exact spectral Lipschitz constant L = ||Phi||_2^2, O'Donoghue-Candes
       adaptive gradient restart, exact subdifferential KKT residual, support
       recovery metrics (precision/recall/F1), and noise stability verification.
     - Exact mutual coherence mu(Phi), Welch lower bound verification, worst-case
       coherence recovery sparsity, and empirical Restricted Isometry Property
       (RIP) constants delta_k, delta_2k, and true-support conditioning.

  4. Unified Fuzzer-Proof Entry Points (`run_coding_theory_compressed_sensing_oracle`,
     `run_tool`, `execute_tool`), OpenAI Tool Schema, Tamper-Evident SHA-256
     Certification (`certify_coding_theory_cs_oracle`), Receipt Verification,
     and CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`,
     `--params`, `--demo`).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import fft as sp_fft
from scipy import linalg as sp_linalg


# ---------------------------------------------------------------------------
# Module Metadata, Sentinel, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "coding_theory_ldpc_reed_solomon_and_compressed_sensing_oracle"
ORACLE_NAME = MODULE_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-42A"
TOOL_NUMBER = 123
ENGINE_NUMBER = 77
SUPER_ENGINE_NUMBER = 77
ENGINE_ID = "super_engine_77"
SCHEMA_VERSION = "exocore.coding_theory_ldpc_reed_solomon_and_compressed_sensing_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.coding_theory_compressed_sensing_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "coding_theory_compressed_sensing_cert.json"
DEFAULT_SEED = 20264277

_PARAMS_UNSET: Any = object()

VALID_ACTIONS: tuple[str, ...] = (
    "reed_solomon_gf256_codec",
    "ldpc_belief_propagation_and_shannon",
    "compressed_sensing_l1_recovery",
    "certify_coding_theory_cs_oracle",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict resource caps so every call finishes < 0.5s and resists fuzzing/OOM
MAX_JSON_ARG_BYTES = 262_144
MAX_NESTING_DEPTH = 14
MAX_CONTAINER_ITEMS = 65_536
MAX_STRING_BYTES = 16_384

# Engine-specific caps
RS_MAX_N = 255
RS_MAX_T = 64
RS_MAX_TRIALS_PER_WEIGHT = 20

LDPC_MAX_M = 128
LDPC_MAX_N = 256
LDPC_MAX_ITER = 200
LDPC_MAX_FRAMES = 400
DMC_MAX_DIM = 32
BA_MAX_ITER = 5_000
BOUNDS_MAX_N = 256
BOUNDS_MAX_Q = 256

CS_MAX_N = 256
CS_MAX_M = 255
CS_MAX_ITER = 8_000
CS_MAX_RIP_SAMPLES = 500

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "base_weight_mutation": 0.0,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}

_SENSITIVE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/var/root",
    "/private/etc",
    "/.ssh/",
)

_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


class CodingTheoryOracleError(ValueError):
    """Fail-closed validation or numerical guard error."""


# ---------------------------------------------------------------------------
# Owner-Sovereign, Strict Finite JSON & Fail-Closed Validation Helpers
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def _sanitize_for_strict_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise CodingTheoryOracleError("Output structure exceeded maximum JSON nesting depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise CodingTheoryOracleError(f"Non-finite floating value encountered in output: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist(), _depth + 1)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x, _depth + 1) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_for_strict_json(v, _depth + 1)
        return out
    raise CodingTheoryOracleError(f"Unsupported type in JSON output: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, separators=(",", ":"))
    return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, indent=indent)


def _error_response(message: str, *, action: str | None = None, code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message)
    if len(msg) > 512:
        msg = msg[:509] + "..."
    resp: dict[str, Any] = {
        "ok": False,
        "error": msg,
        "error_code": code,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


def _validate_input_structure(obj: Any, _depth: int = 0) -> int:
    """Validate bounded nesting depth, string sizes, container counts, and finite numerics."""
    if _depth > MAX_NESTING_DEPTH:
        raise CodingTheoryOracleError(f"Input exceeds max nesting depth ({MAX_NESTING_DEPTH}).")
    if obj is None or isinstance(obj, bool):
        return 1
    if isinstance(obj, (int, np.integer)):
        if abs(int(obj)) > 10**18:
            raise CodingTheoryOracleError("Integer input exceeds safe magnitude bound.")
        return 1
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise CodingTheoryOracleError("Non-finite float (NaN/Inf) is forbidden in inputs.")
        return 1
    if isinstance(obj, str):
        if len(obj.encode("utf-8", errors="replace")) > MAX_STRING_BYTES:
            raise CodingTheoryOracleError(f"String input exceeds MAX_STRING_BYTES ({MAX_STRING_BYTES}).")
        return 1
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise CodingTheoryOracleError(f"List/tuple exceeds MAX_CONTAINER_ITEMS ({MAX_CONTAINER_ITEMS}).")
        total = 1
        for item in obj:
            total += _validate_input_structure(item, _depth + 1)
            if total > MAX_CONTAINER_ITEMS * 2:
                raise CodingTheoryOracleError("Input payload exceeds total element budget.")
        return total
    if isinstance(obj, Mapping):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise CodingTheoryOracleError(f"Mapping exceeds MAX_CONTAINER_ITEMS ({MAX_CONTAINER_ITEMS}).")
        total = 1
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CodingTheoryOracleError("All object keys must be strings.")
            if len(k.encode("utf-8", errors="replace")) > 256:
                raise CodingTheoryOracleError("Object key exceeds maximum key length.")
            total += _validate_input_structure(v, _depth + 1)
            if total > MAX_CONTAINER_ITEMS * 2:
                raise CodingTheoryOracleError("Input payload exceeds total element budget.")
        return total
    raise CodingTheoryOracleError(f"Unsupported input type: {type(obj).__name__}")


def _assert_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(params.keys()) - allowed)
    if unknown:
        raise CodingTheoryOracleError(f"Unknown parameter(s) for {context}: {unknown}")


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise CodingTheoryOracleError(f"Parameter '{name}' must be an integer in [{lo}, {hi}], got {type(val).__name__}.")
    iv = int(val)
    if iv < lo or iv > hi:
        raise CodingTheoryOracleError(f"Parameter '{name}'={iv} out of allowed range [{lo}, {hi}].")
    return iv


def _assert_float_range(val: Any, lo: float, hi: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise CodingTheoryOracleError(
            f"Parameter '{name}' must be a finite number in [{lo}, {hi}], got {type(val).__name__}."
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise CodingTheoryOracleError(f"Parameter '{name}' must be finite (no NaN/Inf).")
    if fv < lo or fv > hi:
        raise CodingTheoryOracleError(f"Parameter '{name}'={fv} out of allowed range [{lo}, {hi}].")
    return fv


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise CodingTheoryOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_str_choice(val: Any, choices: tuple[str, ...], name: str) -> str:
    if not isinstance(val, str):
        raise CodingTheoryOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    s = val.strip().lower()
    if s not in choices:
        raise CodingTheoryOracleError(f"Parameter '{name}'={val!r} not in allowed choices {list(choices)}.")
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, (str, Path)):
        raise CodingTheoryOracleError("out_path must be a string path or None.")
    s = str(raw).strip()
    if not s:
        return None
    if "\x00" in s or len(s) > 512:
        raise CodingTheoryOracleError("Invalid out_path.")
    low = s.lower()
    if ".." in Path(s).parts or any(frag in low for frag in _SENSITIVE_PATH_FRAGMENTS):
        raise CodingTheoryOracleError("out_path blocked by path traversal / sensitive path policy.")
    p = Path(s)
    if not p.is_absolute():
        p = (LAB_ROOT / p).resolve()
    else:
        p = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        p.relative_to(lab_resolved)
    except ValueError as exc:
        raise CodingTheoryOracleError(f"out_path must reside inside workspace root {lab_resolved}.") from exc
    if p.suffix.lower() != ".json":
        raise CodingTheoryOracleError("out_path must end with '.json'.")
    return p


def _parse_int_vector(raw: Any, name: str, lo: int, hi: int, max_len: int) -> list[int]:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise CodingTheoryOracleError(f"'{name}' must be a non-empty list of integers in [{lo}, {hi}].")
    if len(raw) > max_len:
        raise CodingTheoryOracleError(f"'{name}' length {len(raw)} exceeds maximum allowed {max_len}.")
    out: list[int] = []
    for idx, x in enumerate(raw):
        out.append(_assert_int_range(x, lo, hi, f"{name}[{idx}]"))
    return out


def _parse_float_vector(
    raw: Any,
    name: str,
    max_len: int,
    *,
    lo: float = -1e9,
    hi: float = 1e9,
) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise CodingTheoryOracleError(f"'{name}' must be a non-empty list of finite numbers.")
    if len(raw) > max_len:
        raise CodingTheoryOracleError(f"'{name}' length {len(raw)} exceeds maximum allowed {max_len}.")
    vals: list[float] = []
    for idx, x in enumerate(raw):
        vals.append(_assert_float_range(x, lo, hi, f"{name}[{idx}]"))
    return np.asarray(vals, dtype=np.float64)


def _parse_float_matrix(
    raw: Any,
    name: str,
    max_rows: int,
    max_cols: int,
    *,
    lo: float = -1e9,
    hi: float = 1e9,
) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise CodingTheoryOracleError(f"'{name}' must be a non-empty 2D list of finite numbers.")
    if len(raw) > max_rows:
        raise CodingTheoryOracleError(f"'{name}' row count {len(raw)} exceeds max allowed {max_rows}.")
    rows: list[list[float]] = []
    ncols: int | None = None
    for r_idx, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise CodingTheoryOracleError(f"'{name}[{r_idx}]' must be a non-empty row list.")
        if len(row) > max_cols:
            raise CodingTheoryOracleError(f"'{name}' column count {len(row)} exceeds max allowed {max_cols}.")
        if ncols is None:
            ncols = len(row)
        elif len(row) != ncols:
            raise CodingTheoryOracleError(f"'{name}' must be rectangular (row {r_idx} has len {len(row)} != {ncols}).")
        rows.append([_assert_float_range(x, lo, hi, f"{name}[{r_idx}][{c_idx}]") for c_idx, x in enumerate(row)])
    return np.asarray(rows, dtype=np.float64)


def _parse_binary_matrix(raw: Any, name: str, max_rows: int, max_cols: int) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise CodingTheoryOracleError(f"'{name}' must be a non-empty 2D list of 0/1 entries.")
    if len(raw) > max_rows:
        raise CodingTheoryOracleError(f"'{name}' row count {len(raw)} exceeds max allowed {max_rows}.")
    rows: list[list[int]] = []
    ncols: int | None = None
    for r_idx, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise CodingTheoryOracleError(f"'{name}[{r_idx}]' must be a non-empty row list.")
        if len(row) > max_cols:
            raise CodingTheoryOracleError(f"'{name}' column count {len(row)} exceeds max allowed {max_cols}.")
        if ncols is None:
            ncols = len(row)
        elif len(row) != ncols:
            raise CodingTheoryOracleError(f"'{name}' must be rectangular (row {r_idx} has len {len(row)} != {ncols}).")
        rows.append([_assert_int_range(x, 0, 1, f"{name}[{r_idx}][{c_idx}]") for c_idx, x in enumerate(row)])
    return np.asarray(rows, dtype=np.uint8)


# ===========================================================================
# SUBSYSTEM 1: EXACT GF(256) ARITHMETIC & REED-SOLOMON (n, k) CODEC
# ===========================================================================

GF256_PRIM_POLY = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1 = 285
GF256_ALPHA = 2


def gf256_mul_direct(a: int, b: int) -> int:
    """Exact Russian-peasant carryless multiplication in GF(2^8) mod 0x11d."""
    res = 0
    x = a & 0xFF
    y = b & 0xFF
    while y:
        if y & 1:
            res ^= x
        x <<= 1
        if x & 0x100:
            x ^= GF256_PRIM_POLY
        y >>= 1
    return res & 0xFF


def _build_gf256_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    exp_tbl = [0] * 512
    log_tbl = [-1] * 256
    val = 1
    for i in range(255):
        exp_tbl[i] = val
        log_tbl[val] = i
        val = gf256_mul_direct(val, GF256_ALPHA)
    if val != 1:
        raise RuntimeError("GF(256) primitive element alpha=2 failed order-255 check.")
    for i in range(255, 512):
        exp_tbl[i] = exp_tbl[i - 255]
    return tuple(exp_tbl), tuple(log_tbl)


GF_EXP, GF_LOG = _build_gf256_tables()


def gf_add(a: int, b: int) -> int:
    return (a ^ b) & 0xFF


def gf_sub(a: int, b: int) -> int:
    return (a ^ b) & 0xFF


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GF_EXP[GF_LOG[a] + GF_LOG[b]]


def gf_inv(a: int) -> int:
    if a == 0:
        raise CodingTheoryOracleError("Division by zero in GF(256).")
    return GF_EXP[255 - GF_LOG[a]]


def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise CodingTheoryOracleError("Division by zero in GF(256).")
    if a == 0:
        return 0
    return GF_EXP[(GF_LOG[a] - GF_LOG[b]) % 255]


def gf_pow(a: int, power: int) -> int:
    if power == 0:
        return 1
    if a == 0:
        if power < 0:
            raise CodingTheoryOracleError("Negative power of zero in GF(256).")
        return 0
    return GF_EXP[(GF_LOG[a] * power) % 255]


def verify_gf256_field_axioms(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Exhaustively verify GF(256) multiplication table, order 255, inverses & ring axioms."""
    # 1. Multiplicative order of alpha = 2 equals 255 and visits all 255 nonzero elements
    seen = set()
    cur = 1
    for _ in range(255):
        seen.add(cur)
        cur = gf256_mul_direct(cur, GF256_ALPHA)
    order_255_ok = (len(seen) == 255) and (0 not in seen) and (cur == 1)

    # 2. Exhaustive 256 x 256 table parity vs vectorized direct carryless multiplication mod 0x11d
    a_grid = np.arange(256, dtype=np.uint16)[:, None]
    b_grid = np.arange(256, dtype=np.uint16)[None, :]
    direct = np.zeros((256, 256), dtype=np.uint16)
    x_cur = np.broadcast_to(a_grid, (256, 256)).copy()
    y_cur = np.broadcast_to(b_grid, (256, 256)).copy()
    for _ in range(8):
        direct ^= np.where((y_cur & 1) != 0, x_cur, 0)
        x_cur <<= 1
        x_cur = np.where((x_cur & 0x100) != 0, x_cur ^ GF256_PRIM_POLY, x_cur)
        y_cur >>= 1
    log_arr = np.asarray(GF_LOG, dtype=np.int32)
    exp_arr = np.asarray(GF_EXP, dtype=np.uint16)
    la = log_arr[:, None]
    lb = log_arr[None, :]
    tbl_mul = np.where((a_grid == 0) | (b_grid == 0), 0, exp_arr[np.maximum(la + lb, 0)])
    exhaustive_mul_mismatches = int(np.count_nonzero(direct != tbl_mul))

    # 3. Exact inverses for all 255 nonzero elements + characteristic 2
    inv_ok = all(gf_mul(x, gf_inv(x)) == 1 and gf_div(x, x) == 1 for x in range(1, 256))
    char2_ok = all(gf_add(x, x) == 0 for x in range(256))
    comm_ok = bool(np.array_equal(tbl_mul, tbl_mul.T))

    # 4. Deterministic sampled associativity & distributivity checks (4,096 triples)
    rng = np.random.default_rng(seed)
    triples = rng.integers(0, 256, size=(4096, 3), dtype=np.int64)
    assoc_ok = True
    distrib_ok = True
    for a_i, b_i, c_i in triples:
        aa, bb, cc = int(a_i), int(b_i), int(c_i)
        if gf_mul(gf_mul(aa, bb), cc) != gf_mul(aa, gf_mul(bb, cc)):
            assoc_ok = False
            break
        if gf_mul(aa, gf_add(bb, cc)) != gf_add(gf_mul(aa, bb), gf_mul(aa, cc)):
            distrib_ok = False
            break

    all_passed = bool(
        order_255_ok
        and exhaustive_mul_mismatches == 0
        and inv_ok
        and char2_ok
        and comm_ok
        and assoc_ok
        and distrib_ok
    )
    return {
        "primitive_poly_hex": hex(GF256_PRIM_POLY),
        "primitive_order_255": order_255_ok,
        "exhaustive_65536_mul_mismatches": exhaustive_mul_mismatches,
        "all_255_inverses_exact": inv_ok,
        "characteristic_2_exact": char2_ok,
        "multiplication_commutative": comm_ok,
        "associativity_4096_triples_ok": assoc_ok,
        "distributivity_4096_triples_ok": distrib_ok,
        "all_axioms_passed": all_passed,
    }


def gf_poly_trim_asc(poly: list[int]) -> list[int]:
    """Trim trailing high-degree zeros from an ascending-degree polynomial [c0, c1, ...]."""
    end = len(poly)
    while end > 1 and poly[end - 1] == 0:
        end -= 1
    return poly[:end]


def gf_poly_add_asc(p: Sequence[int], q: Sequence[int]) -> list[int]:
    n = max(len(p), len(q))
    out = [0] * n
    for i in range(len(p)):
        out[i] ^= p[i]
    for i in range(len(q)):
        out[i] ^= q[i]
    return gf_poly_trim_asc(out)


def gf_poly_mul_asc(p: Sequence[int], q: Sequence[int]) -> list[int]:
    if not p or not q:
        return [0]
    out = [0] * (len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        if pi == 0:
            continue
        for j, qj in enumerate(q):
            if qj != 0:
                out[i + j] ^= gf_mul(pi, qj)
    return gf_poly_trim_asc(out)


def gf_poly_eval_asc(p: Sequence[int], x: int) -> int:
    """Evaluate ascending-degree polynomial sum_i p[i] x^i via Horner's rule."""
    acc = 0
    for coef in reversed(p):
        acc = gf_add(gf_mul(acc, x), coef)
    return acc


def gf_poly_eval_desc(p: Sequence[int], x: int) -> int:
    """Evaluate descending-degree polynomial p[0]*x^(n-1) + ... + p[n-1] via Horner's rule."""
    acc = 0
    for coef in p:
        acc = gf_add(gf_mul(acc, x), coef)
    return acc


def rs_generator_poly_desc(nsym: int, fcr: int = 0) -> list[int]:
    """Compute monic generator polynomial G(x) = prod_{j=0}^{nsym-1} (x - alpha^(fcr+j)) in descending order."""
    # Build in ascending order then reverse to descending order [1, g_{nsym-1}, ..., g_0]
    g_asc = [1]
    for j in range(nsym):
        root = GF_EXP[(fcr + j) % 255]
        # Multiply by (x + root) = [root, 1] in ascending order
        g_asc = gf_poly_mul_asc(g_asc, [root, 1])
    return list(reversed(g_asc))


def rs_encode_systematic(message: Sequence[int], nsym: int, fcr: int = 0) -> tuple[list[int], list[int]]:
    """Systematic RS(n, k) encoder returning (codeword_desc, generator_poly_desc).

    Codeword convention (standard descending-degree order):
        C(x) = cw[0]*x^(n-1) + cw[1]*x^(n-2) + ... + cw[n-1]*x^0
        cw = [m_0, ..., m_{k-1}, r_{nsym-1}, ..., r_0]
    where R(x) = (M(x) * x^nsym) mod G(x) so C(alpha^(fcr + j)) = 0 for j = 0..nsym-1.
    """
    gen_desc = rs_generator_poly_desc(nsym, fcr=fcr)
    k = len(message)
    buf = list(message) + [0] * nsym
    for i in range(k):
        coef = buf[i]
        if coef != 0:
            for j in range(1, nsym + 1):
                buf[i + j] ^= gf_mul(gen_desc[j], coef)
    parity = buf[k:]
    codeword = list(message) + parity
    return codeword, gen_desc


def rs_compute_syndromes(received_desc: Sequence[int], nsym: int, fcr: int = 0) -> list[int]:
    """Evaluate S_j = R(alpha^(fcr + j)) for j = 0..nsym-1."""
    return [gf_poly_eval_desc(received_desc, GF_EXP[(fcr + j) % 255]) for j in range(nsym)]


def rs_berlekamp_massey(syndromes: Sequence[int]) -> tuple[list[int], int]:
    """Exact Berlekamp-Massey algorithm over GF(256).

    Returns (Lambda_asc, L) where Lambda(x) = 1 + Lambda_1 x + ... + Lambda_nu x^nu
    is in ascending-degree order and L is the synthesized LFSR length.
    """
    nsym = len(syndromes)
    C: list[int] = [1]
    B: list[int] = [1]
    L = 0
    m = 1
    b_prev = 1

    for r in range(nsym):
        d = syndromes[r]
        for i in range(1, L + 1):
            if i < len(C) and C[i] != 0 and syndromes[r - i] != 0:
                d ^= gf_mul(C[i], syndromes[r - i])
        if d == 0:
            m += 1
        else:
            T = list(C)
            factor = gf_div(d, b_prev)
            # C(x) <- C(x) + factor * x^m * B(x)
            needed = len(B) + m
            if len(C) < needed:
                C.extend([0] * (needed - len(C)))
            for i, bi in enumerate(B):
                if bi != 0:
                    C[i + m] ^= gf_mul(factor, bi)
            if 2 * L <= r:
                L = r + 1 - L
                B = T
                b_prev = d
                m = 1
            else:
                m += 1

    return gf_poly_trim_asc(C), L


def rs_chien_search(lambda_asc: Sequence[int], n: int) -> list[int]:
    """Exact Chien search finding all codeword array indices i in [0, n-1] where Lambda(alpha^(-(n-1-i))) = 0.

    Returns sorted codeword indices (descending degree order: index i corresponds to degree p = n - 1 - i).
    """
    positions: list[int] = []
    for deg_p in range(n):
        # X = alpha^(deg_p), X^-1 = alpha^((255 - deg_p) % 255)
        x_inv = GF_EXP[(255 - deg_p) % 255]
        if gf_poly_eval_asc(lambda_asc, x_inv) == 0:
            idx = n - 1 - deg_p
            positions.append(idx)
    positions.sort()
    return positions


def rs_forney_magnitudes(
    syndromes: Sequence[int],
    lambda_asc: Sequence[int],
    error_indices: Sequence[int],
    n: int,
    fcr: int = 0,
) -> tuple[list[int], list[int]]:
    """Exact Forney algorithm for error magnitudes over GF(256).

    Computes Omega(x) = (S(x) * Lambda(x)) mod x^(2t) and formal derivative Lambda'(x),
    then e_l = X_l^(1 - fcr) * Omega(X_l^-1) / Lambda'(X_l^-1).
    Returns (magnitudes_matching_error_indices, omega_asc).
    """
    nsym = len(syndromes)
    # Omega(x) = (S(x) * Lambda(x)) mod x^nsym
    prod = gf_poly_mul_asc(list(syndromes), list(lambda_asc))
    omega_asc = gf_poly_trim_asc(prod[:nsym])

    # Formal derivative in characteristic 2: d/dx (sum_i c_i x^i) = sum_{i odd} c_i x^(i-1)
    deriv_len = max(1, len(lambda_asc) - 1)
    lambda_prime_asc = [0] * deriv_len
    for i in range(1, len(lambda_asc), 2):
        lambda_prime_asc[i - 1] = lambda_asc[i]
    lambda_prime_asc = gf_poly_trim_asc(lambda_prime_asc)

    magnitudes: list[int] = []
    for idx in error_indices:
        deg_p = n - 1 - idx
        x_l = GF_EXP[deg_p % 255]
        x_inv = GF_EXP[(255 - deg_p) % 255]
        num = gf_poly_eval_asc(omega_asc, x_inv)
        den = gf_poly_eval_asc(lambda_prime_asc, x_inv)
        if den == 0:
            return [], omega_asc
        # e_l = X_l^(1 - fcr) * num / den
        scale = gf_pow(x_l, (1 - fcr) % 255)
        mag = gf_mul(scale, gf_div(num, den))
        if mag == 0:
            return [], omega_asc
        magnitudes.append(mag)
    return magnitudes, omega_asc


def rs_decode(received_desc: Sequence[int], nsym: int, fcr: int = 0) -> dict[str, Any]:
    """Full Reed-Solomon bounded-distance decoder (Syndromes -> BM -> Chien -> Forney -> Verify)."""
    n = len(received_desc)
    k = n - nsym
    t = nsym // 2
    syndromes = rs_compute_syndromes(received_desc, nsym, fcr=fcr)

    if all(s == 0 for s in syndromes):
        cw = list(received_desc)
        return {
            "syndromes": syndromes,
            "syndromes_all_zero": True,
            "berlekamp_massey_lfsr_length": 0,
            "error_locator_poly": [1],
            "error_evaluator_poly": [0],
            "chien_error_positions": [],
            "forney_error_magnitudes": [],
            "corrected_codeword": cw,
            "decoded_message": cw[:k],
            "post_correction_syndromes_zero": True,
            "decoding_succeeded": True,
            "uncorrectable_detected": False,
            "failure_reason": None,
        }

    lambda_asc, lfsr_len = rs_berlekamp_massey(syndromes)
    deg_lambda = len(lambda_asc) - 1

    if deg_lambda == 0 or deg_lambda > t or lfsr_len > t or deg_lambda != lfsr_len:
        return {
            "syndromes": syndromes,
            "syndromes_all_zero": False,
            "berlekamp_massey_lfsr_length": lfsr_len,
            "error_locator_poly": lambda_asc,
            "error_evaluator_poly": [],
            "chien_error_positions": [],
            "forney_error_magnitudes": [],
            "corrected_codeword": None,
            "decoded_message": None,
            "post_correction_syndromes_zero": False,
            "decoding_succeeded": False,
            "uncorrectable_detected": True,
            "failure_reason": (
                f"Berlekamp-Massey error degree/LFSR ({deg_lambda}/{lfsr_len}) exceeds capacity t={t}."
            ),
        }

    positions = rs_chien_search(lambda_asc, n)
    if len(positions) != deg_lambda:
        return {
            "syndromes": syndromes,
            "syndromes_all_zero": False,
            "berlekamp_massey_lfsr_length": lfsr_len,
            "error_locator_poly": lambda_asc,
            "error_evaluator_poly": [],
            "chien_error_positions": positions,
            "forney_error_magnitudes": [],
            "corrected_codeword": None,
            "decoded_message": None,
            "post_correction_syndromes_zero": False,
            "decoding_succeeded": False,
            "uncorrectable_detected": True,
            "failure_reason": (
                f"Chien search found {len(positions)} roots in codeword range [0,{n - 1}] != deg(Lambda)={deg_lambda}."
            ),
        }

    magnitudes, omega_asc = rs_forney_magnitudes(syndromes, lambda_asc, positions, n, fcr=fcr)
    if len(magnitudes) != len(positions):
        return {
            "syndromes": syndromes,
            "syndromes_all_zero": False,
            "berlekamp_massey_lfsr_length": lfsr_len,
            "error_locator_poly": lambda_asc,
            "error_evaluator_poly": omega_asc,
            "chien_error_positions": positions,
            "forney_error_magnitudes": [],
            "corrected_codeword": None,
            "decoded_message": None,
            "post_correction_syndromes_zero": False,
            "decoding_succeeded": False,
            "uncorrectable_detected": True,
            "failure_reason": "Forney denominator vanished or produced zero error magnitude (> t errors).",
        }

    corrected = list(received_desc)
    for pos, mag in zip(positions, magnitudes):
        corrected[pos] ^= mag

    post_syndromes = rs_compute_syndromes(corrected, nsym, fcr=fcr)
    post_ok = all(s == 0 for s in post_syndromes)
    if not post_ok:
        return {
            "syndromes": syndromes,
            "syndromes_all_zero": False,
            "berlekamp_massey_lfsr_length": lfsr_len,
            "error_locator_poly": lambda_asc,
            "error_evaluator_poly": omega_asc,
            "chien_error_positions": positions,
            "forney_error_magnitudes": magnitudes,
            "corrected_codeword": None,
            "decoded_message": None,
            "post_correction_syndromes_zero": False,
            "decoding_succeeded": False,
            "uncorrectable_detected": True,
            "failure_reason": "Post-correction syndrome check failed (non-zero residual syndromes; > t errors).",
        }

    return {
        "syndromes": syndromes,
        "syndromes_all_zero": False,
        "berlekamp_massey_lfsr_length": lfsr_len,
        "error_locator_poly": lambda_asc,
        "error_evaluator_poly": omega_asc,
        "chien_error_positions": positions,
        "forney_error_magnitudes": magnitudes,
        "corrected_codeword": corrected,
        "decoded_message": corrected[:k],
        "post_correction_syndromes_zero": True,
        "decoding_succeeded": True,
        "uncorrectable_detected": False,
        "failure_reason": None,
    }


def _count_bit_symbol_errors(a: Sequence[int], b: Sequence[int]) -> tuple[int, int]:
    bit_err = 0
    sym_err = 0
    for x, y in zip(a, b):
        diff = (x ^ y) & 0xFF
        if diff:
            sym_err += 1
            bit_err += diff.bit_count()
    return bit_err, sym_err


_RS_ALLOWED_KEYS = frozenset({
    "n",
    "k",
    "fcr",
    "message",
    "received",
    "error_positions",
    "error_magnitudes",
    "num_errors",
    "sweep_errors",
    "trials_per_weight",
    "verify_field_axioms",
    "seed",
})


def reed_solomon_gf256_codec_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute exact GF(256) Reed-Solomon encode/corrupt/decode/sweep action."""
    _assert_allowed_keys(params, _RS_ALLOWED_KEYS, "reed_solomon_gf256_codec")

    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    fcr = _assert_int_range(params.get("fcr", 0), 0, 254, "fcr")
    sweep_errors = _assert_bool(params.get("sweep_errors", False), "sweep_errors")
    trials_per_weight = _assert_int_range(
        params.get("trials_per_weight", 3), 1, RS_MAX_TRIALS_PER_WEIGHT, "trials_per_weight"
    )
    verify_axioms = _assert_bool(params.get("verify_field_axioms", False), "verify_field_axioms")

    # Parse n, k, and optional message / received
    raw_msg = params.get("message")
    raw_recv = params.get("received")

    msg_bytes: list[int] | None = None
    if raw_msg is not None:
        if isinstance(raw_msg, str):
            encoded_b = raw_msg.encode("utf-8")
            if len(encoded_b) == 0 or len(encoded_b) > RS_MAX_N - 2:
                raise CodingTheoryOracleError(f"UTF-8 encoded 'message' length must be in [1, {RS_MAX_N - 2}].")
            msg_bytes = list(encoded_b)
        else:
            msg_bytes = _parse_int_vector(raw_msg, "message", 0, 255, RS_MAX_N - 2)

    recv_bytes: list[int] | None = None
    if raw_recv is not None:
        recv_bytes = _parse_int_vector(raw_recv, "received", 0, 255, RS_MAX_N)

    if "n" in params:
        n = _assert_int_range(params["n"], 3, RS_MAX_N, "n")
    elif recv_bytes is not None:
        n = len(recv_bytes)
    elif msg_bytes is not None:
        n = min(RS_MAX_N, len(msg_bytes) + 8)
    else:
        n = 31

    if "k" in params:
        k = _assert_int_range(params["k"], 1, n - 2, "k")
    elif msg_bytes is not None:
        k = len(msg_bytes)
        if k > n - 2:
            raise CodingTheoryOracleError(f"Message length {k} requires n >= {k + 2}, got n={n}.")
    else:
        k = max(1, n - 8) if n >= 10 else n - 2

    nsym = n - k
    if nsym < 2 or (nsym % 2) != 0:
        raise CodingTheoryOracleError(
            f"RS(n={n}, k={k}) requires even parity count 2t = n - k >= 2; got n - k = {nsym}."
        )
    t = nsym // 2
    if t > RS_MAX_T:
        raise CodingTheoryOracleError(f"Error-correcting capacity t={t} exceeds RS_MAX_T={RS_MAX_T}.")

    if msg_bytes is not None and len(msg_bytes) != k:
        raise CodingTheoryOracleError(f"'message' length {len(msg_bytes)} does not match k={k}.")
    if recv_bytes is not None and len(recv_bytes) != n:
        raise CodingTheoryOracleError(f"'received' length {len(recv_bytes)} does not match n={n}.")

    rng = np.random.default_rng(seed)

    if recv_bytes is not None and raw_msg is None:
        # Direct decode-only mode on externally provided received codeword
        if "error_positions" in params or "error_magnitudes" in params or "num_errors" in params:
            raise CodingTheoryOracleError(
                "Cannot combine direct 'received' vector with 'error_positions'/'error_magnitudes'/'num_errors'."
            )
        gen_desc = rs_generator_poly_desc(nsym, fcr=fcr)
        dec = rs_decode(recv_bytes, nsym, fcr=fcr)
        out: dict[str, Any] = {
            "ok": True,
            "action": "reed_solomon_gf256_codec",
            "mode": "decode_received",
            "field": {
                "name": "GF(256)",
                "primitive_poly_hex": hex(GF256_PRIM_POLY),
                "primitive_poly_int": GF256_PRIM_POLY,
                "primitive_element": GF256_ALPHA,
                "multiplicative_order": 255,
            },
            "code_params": {
                "n": n,
                "k": k,
                "parity_symbols": nsym,
                "t_correctable": t,
                "d_min": nsym + 1,
                "code_rate": float(k) / float(n),
                "fcr": fcr,
                "is_mds": True,
            },
            "generator_poly_desc": gen_desc,
            "received": recv_bytes,
            "decoding": dec,
            "owner_sovereign": owner_sovereign_contract(),
        }
        if verify_axioms:
            out["field_axioms_report"] = verify_gf256_field_axioms(seed=seed)
        return out

    # Full encode -> corrupt -> decode roundtrip mode
    if msg_bytes is None:
        msg_bytes = [int(x) for x in rng.integers(0, 256, size=k)]

    codeword, gen_desc = rs_encode_systematic(msg_bytes, nsym, fcr=fcr)
    clean_syndromes = rs_compute_syndromes(codeword, nsym, fcr=fcr)
    systematic_ok = codeword[:k] == msg_bytes
    clean_syn_zero = all(s == 0 for s in clean_syndromes)

    # Determine error injection pattern
    raw_pos = params.get("error_positions")
    raw_mag = params.get("error_magnitudes")
    raw_num = params.get("num_errors")

    if raw_pos is not None:
        if isinstance(raw_pos, (list, tuple)) and len(raw_pos) == 0:
            err_pos = []
        else:
            err_pos = _parse_int_vector(raw_pos, "error_positions", 0, n - 1, n)
        if len(set(err_pos)) != len(err_pos):
            raise CodingTheoryOracleError("'error_positions' must contain distinct codeword indices.")
        if raw_num is not None:
            ne = _assert_int_range(raw_num, 0, n, "num_errors")
            if ne != len(err_pos):
                raise CodingTheoryOracleError(f"'num_errors'={ne} conflicts with len(error_positions)={len(err_pos)}.")
        if raw_mag is not None:
            if isinstance(raw_mag, (list, tuple)) and len(raw_mag) == 0:
                err_mag = []
            else:
                err_mag = _parse_int_vector(raw_mag, "error_magnitudes", 1, 255, n)
            if len(err_mag) != len(err_pos):
                raise CodingTheoryOracleError(
                    f"len(error_magnitudes)={len(err_mag)} must match len(error_positions)={len(err_pos)}."
                )
        else:
            err_mag = [int(x) for x in rng.integers(1, 256, size=len(err_pos))] if err_pos else []
    else:
        if raw_mag is not None:
            raise CodingTheoryOracleError("'error_magnitudes' requires 'error_positions'.")
        num_errors = _assert_int_range(raw_num if raw_num is not None else t, 0, n, "num_errors")
        if num_errors == 0:
            err_pos = []
            err_mag = []
        else:
            chosen = rng.choice(n, size=num_errors, replace=False)
            err_pos = sorted(int(p) for p in chosen)
            err_mag = [int(x) for x in rng.integers(1, 256, size=num_errors)]

    # Sort pairs by position for canonical reporting
    pairs = sorted(zip(err_pos, err_mag), key=lambda pr: pr[0])
    err_pos = [p for p, _ in pairs]
    err_mag = [m for _, m in pairs]

    corrupted = list(codeword)
    for pos, mag in pairs:
        corrupted[pos] ^= mag

    dec = rs_decode(corrupted, nsym, fcr=fcr)
    bits_before, syms_before = _count_bit_symbol_errors(codeword, corrupted)
    if dec["decoding_succeeded"] and dec["corrected_codeword"] is not None:
        bits_after, syms_after = _count_bit_symbol_errors(codeword, dec["corrected_codeword"])
        exact_cw = dec["corrected_codeword"] == codeword
        exact_msg = dec["decoded_message"] == msg_bytes
    else:
        bits_after, syms_after = bits_before, syms_before
        exact_cw = False
        exact_msg = False

    dec["exact_codeword_recovered"] = exact_cw
    dec["exact_message_recovered"] = exact_msg
    dec["bit_errors_before"] = bits_before
    dec["bit_errors_after"] = bits_after
    dec["symbol_errors_before"] = syms_before
    dec["symbol_errors_after"] = syms_after

    result: dict[str, Any] = {
        "ok": True,
        "action": "reed_solomon_gf256_codec",
        "mode": "encode_corrupt_decode",
        "field": {
            "name": "GF(256)",
            "primitive_poly_hex": hex(GF256_PRIM_POLY),
            "primitive_poly_int": GF256_PRIM_POLY,
            "primitive_element": GF256_ALPHA,
            "multiplicative_order": 255,
        },
        "code_params": {
            "n": n,
            "k": k,
            "parity_symbols": nsym,
            "t_correctable": t,
            "d_min": nsym + 1,
            "code_rate": float(k) / float(n),
            "fcr": fcr,
            "is_mds": True,
        },
        "generator_poly_desc": gen_desc,
        "message": msg_bytes,
        "codeword": codeword,
        "systematic_verified": systematic_ok,
        "codeword_syndromes_zero": clean_syn_zero,
        "received": corrupted,
        "injected_errors": {
            "num_errors": len(err_pos),
            "positions": err_pos,
            "magnitudes": err_mag,
        },
        "decoding": dec,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if sweep_errors:
        sweep_rng = np.random.default_rng(seed + 10_007)
        within_cap_total = 0
        within_cap_exact = 0
        within_cap_bit_errors = 0
        per_weight: list[dict[str, Any]] = []

        for w in range(0, t + 1):
            w_exact = 0
            w_bit_err = 0
            for _ in range(trials_per_weight):
                m_try = [int(x) for x in sweep_rng.integers(0, 256, size=k)]
                cw_try, _ = rs_encode_systematic(m_try, nsym, fcr=fcr)
                rx_try = list(cw_try)
                if w > 0:
                    pos_try = sweep_rng.choice(n, size=w, replace=False)
                    mag_try = sweep_rng.integers(1, 256, size=w)
                    for pp, mm in zip(pos_try, mag_try):
                        rx_try[int(pp)] ^= int(mm)
                d_try = rs_decode(rx_try, nsym, fcr=fcr)
                within_cap_total += 1
                if d_try["decoding_succeeded"] and d_try["corrected_codeword"] == cw_try:
                    w_exact += 1
                    within_cap_exact += 1
                else:
                    b_err, _ = _count_bit_symbol_errors(
                        cw_try, d_try["corrected_codeword"] if d_try["corrected_codeword"] is not None else rx_try
                    )
                    w_bit_err += b_err
                    within_cap_bit_errors += b_err
            per_weight.append({
                "error_weight": w,
                "trials": trials_per_weight,
                "exact_recoveries": w_exact,
                "residual_bit_errors": w_bit_err,
            })

        over_cap_weights = [w for w in (t + 1, t + 2) if w <= n]
        over_cap_total = 0
        over_cap_detected = 0
        over_cap_details: list[dict[str, Any]] = []
        for w in over_cap_weights:
            det_cnt = 0
            for _ in range(trials_per_weight):
                m_try = [int(x) for x in sweep_rng.integers(0, 256, size=k)]
                cw_try, _ = rs_encode_systematic(m_try, nsym, fcr=fcr)
                rx_try = list(cw_try)
                pos_try = sweep_rng.choice(n, size=w, replace=False)
                mag_try = sweep_rng.integers(1, 256, size=w)
                for pp, mm in zip(pos_try, mag_try):
                    rx_try[int(pp)] ^= int(mm)
                d_try = rs_decode(rx_try, nsym, fcr=fcr)
                over_cap_total += 1
                if d_try["uncorrectable_detected"] and not d_try["decoding_succeeded"]:
                    det_cnt += 1
                    over_cap_detected += 1
            over_cap_details.append({
                "error_weight": w,
                "trials": trials_per_weight,
                "uncorrectable_detected": det_cnt,
            })

        result["sweep_report"] = {
            "within_capacity_trials": within_cap_total,
            "within_capacity_exact_recoveries": within_cap_exact,
            "within_capacity_recovery_rate": float(within_cap_exact) / float(max(1, within_cap_total)),
            "within_capacity_total_bit_errors_after": within_cap_bit_errors,
            "per_weight": per_weight,
            "over_capacity_trials": over_cap_total,
            "over_capacity_detected": over_cap_detected,
            "over_capacity_detection_rate": float(over_cap_detected) / float(max(1, over_cap_total)),
            "over_capacity_details": over_cap_details,
        }

    if verify_axioms:
        result["field_axioms_report"] = verify_gf256_field_axioms(seed=seed)

    return result


# ===========================================================================
# SUBSYSTEM 2: LDPC SUM-PRODUCT LLR BP, SHANNON CAPACITY & CODING BOUNDS
# ===========================================================================


def build_hamming_parity_check(r: int) -> np.ndarray:
    """Build exact binary Hamming (2^r - 1, 2^r - 1 - r) parity-check matrix H of shape (r, 2^r - 1)."""
    n = (1 << r) - 1
    H = np.zeros((r, n), dtype=np.uint8)
    for col in range(1, n + 1):
        for bit in range(r):
            H[bit, col - 1] = (col >> bit) & 1
    return H


def build_qc_ldpc_3_6(circulant_size: int, shifts_row1: Sequence[int], shifts_row2: Sequence[int]) -> np.ndarray:
    """Build regular (d_v=3, d_c=6) quasi-cyclic LDPC parity-check matrix H of shape (3p, 6p)."""
    p = circulant_size
    m = 3 * p
    n = 6 * p
    H = np.zeros((m, n), dtype=np.uint8)
    shift_table = [
        [0, 0, 0, 0, 0, 0],
        list(shifts_row1),
        list(shifts_row2),
    ]
    eye_p = np.eye(p, dtype=np.uint8)
    for br in range(3):
        for bc in range(6):
            s = shift_table[br][bc] % p
            block = np.roll(eye_p, shift=s, axis=1)
            H[br * p : (br + 1) * p, bc * p : (bc + 1) * p] = block
    return H


def get_ldpc_preset_matrix(preset: str) -> tuple[np.ndarray, int]:
    """Return (H, reference_d_min) for built-in Hamming / QC-LDPC codes."""
    if preset == "hamming_7_4":
        return build_hamming_parity_check(3), 3
    if preset == "hamming_15_11":
        return build_hamming_parity_check(4), 3
    if preset == "ldpc_regular_3_6_n42":
        # p=7 prime: s_{r,c} = r*c mod 7 -> girth >= 6, exact rank 19, k=23
        return build_qc_ldpc_3_6(7, [0, 1, 2, 3, 4, 5], [0, 2, 4, 6, 1, 3]), 6
    if preset == "ldpc_qc_66_35":
        # p=11 prime: s_{r,c} = r*c mod 11 -> girth >= 6, exact rank 31, k=35
        return build_qc_ldpc_3_6(11, [0, 1, 2, 3, 4, 5], [0, 2, 4, 6, 8, 10]), 6
    if preset == "ldpc_qc_96_50":
        # p=16: s1=[0,1,2,3,4,5], s2=[0,2,5,9,14,1] -> diffs [0,1,3,6,10,12] all distinct mod 16 -> girth >= 6!
        return build_qc_ldpc_3_6(16, [0, 1, 2, 3, 4, 5], [0, 2, 5, 9, 14, 1]), 6
    raise CodingTheoryOracleError(f"Unknown LDPC code preset: {preset!r}")


def gf2_nullspace_generator(H: np.ndarray) -> tuple[np.ndarray, int, list[int], list[int]]:
    """Exact GF(2) Gauss-Jordan RREF computing generator matrix G in F_2^{k x n} with H G^T = 0 (mod 2).

    Returns (G, rank, pivot_cols, free_cols).
    """
    m, n = H.shape
    A = (H.astype(np.uint8) & 1).copy()
    pivot_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = -1
        for r in range(row, m):
            if A[r, col]:
                piv = r
                break
        if piv == -1:
            continue
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        # Eliminate all other 1s in column `col`
        for r in range(m):
            if r != row and A[r, col]:
                A[r] ^= A[row]
        pivot_cols.append(col)
        row += 1

    rank = len(pivot_cols)
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]
    k = len(free_cols)
    G = np.zeros((k, n), dtype=np.uint8)
    for i, fcol in enumerate(free_cols):
        G[i, fcol] = 1
        for r_idx, pcol in enumerate(pivot_cols):
            if A[r_idx, fcol]:
                G[i, pcol] = 1
    return G, rank, pivot_cols, free_cols


def analyze_tanner_graph(H: np.ndarray) -> dict[str, Any]:
    """Compute exact Tanner graph degree statistics and 4-cycle count."""
    H_bin = (H.astype(np.uint8) & 1)
    m, n = H_bin.shape
    dv = np.sum(H_bin, axis=0)
    dc = np.sum(H_bin, axis=1)
    # Two distinct checks sharing c >= 2 variable nodes form C(c, 2) four-cycles!
    overlap = H_bin.astype(np.int64) @ H_bin.astype(np.int64).T
    iu = np.triu_indices(m, k=1)
    off_vals = overlap[iu]
    four_cycles = int(np.sum(off_vals * np.maximum(off_vals - 1, 0) // 2))
    return {
        "m": int(m),
        "n": int(n),
        "num_edges": int(np.sum(H_bin)),
        "min_dv": int(np.min(dv)),
        "max_dv": int(np.max(dv)),
        "avg_dv": float(np.mean(dv)),
        "min_dc": int(np.min(dc)),
        "max_dc": int(np.max(dc)),
        "avg_dc": float(np.mean(dc)),
        "four_cycle_count": four_cycles,
        "girth_at_least_6": four_cycles == 0,
    }


def ldpc_sum_product_bp_decode_batch(
    H: np.ndarray,
    channel_llrs: np.ndarray,
    max_iter: int = 40,
) -> dict[str, Any]:
    """Vectorized exact Sum-Product LLR Belief Propagation over batch of frames.

    Args:
        H: Binary parity-check matrix of shape (m, n).
        channel_llrs: Channel LLRs of shape (B, n) where L_v = ln(P(x_v=0|y_v) / P(x_v=1|y_v)).
        max_iter: Maximum BP message-passing iterations.

    Returns dict with decoded bits (B, n), posterior LLRs (B, n), converged mask (B,),
    syndrome weights (B,), and iteration counts (B,).
    """
    H_bin = (H.astype(np.uint8) & 1)
    m, n = H_bin.shape
    L_ch = np.asarray(channel_llrs, dtype=np.float64)
    if L_ch.ndim == 1:
        L_ch = L_ch[None, :]
    B = L_ch.shape[0]
    L_ch_clipped = np.clip(L_ch, -40.0, 40.0)

    # Edge indexing
    check_nodes, var_nodes = np.nonzero(H_bin)
    num_edges = len(check_nodes)
    if num_edges == 0:
        x_hat = (L_ch_clipped < 0.0).astype(np.uint8)
        return {
            "x_hat": x_hat,
            "posterior_llrs": L_ch_clipped.copy(),
            "converged": np.ones(B, dtype=bool),
            "syndrome_weights": np.zeros(B, dtype=np.int64),
            "iterations": np.zeros(B, dtype=np.int64),
        }

    # Build padded check-to-edge and var-to-edge tables with dummy slot = num_edges
    check_adj: list[list[int]] = [[] for _ in range(m)]
    var_adj: list[list[int]] = [[] for _ in range(n)]
    for e_idx in range(num_edges):
        check_adj[int(check_nodes[e_idx])].append(e_idx)
        var_adj[int(var_nodes[e_idx])].append(e_idx)

    max_dc = max((len(lst) for lst in check_adj), default=1)
    max_dv = max((len(lst) for lst in var_adj), default=1)

    check_edge_idx = np.full((m, max_dc), num_edges, dtype=np.int64)
    for c_i, lst in enumerate(check_adj):
        if lst:
            check_edge_idx[c_i, : len(lst)] = lst
    check_valid_mask = check_edge_idx < num_edges
    check_valid_edges = check_edge_idx[check_valid_mask]

    var_edge_idx = np.full((n, max_dv), num_edges, dtype=np.int64)
    for v_i, lst in enumerate(var_adj):
        if lst:
            var_edge_idx[v_i, : len(lst)] = lst

    # Initial hard decision & syndrome check (iter 0)
    x_best = (L_ch_clipped < 0.0).astype(np.uint8)
    post_best = L_ch_clipped.copy()
    H_int = H_bin.astype(np.int64)
    syn0 = (x_best.astype(np.int64) @ H_int.T) & 1
    syn_w = np.sum(syn0, axis=1)
    converged = syn_w == 0
    iters_used = np.zeros(B, dtype=np.int64)

    if np.all(converged):
        return {
            "x_hat": x_best,
            "posterior_llrs": post_best,
            "converged": converged,
            "syndrome_weights": syn_w,
            "iterations": iters_used,
        }

    # Variable-to-check messages q_edge: shape (B, num_edges)
    q_edge = L_ch_clipped[:, var_nodes].copy()
    t_pad = np.ones((B, num_edges + 1), dtype=np.float64)
    r_pad = np.zeros((B, num_edges + 1), dtype=np.float64)
    tanh_clip = 1.0 - 1e-15

    active = ~converged
    for it in range(1, max_iter + 1):
        act_idx = np.nonzero(active)[0]
        if act_idx.size == 0:
            break

        # 1. Check-to-variable (Horizontal) exact Sum-Product tanh step via prefix/suffix products
        t_act = t_pad[act_idx]  # (Ba, E+1), last col is 1.0
        t_act[:, :num_edges] = np.tanh(0.5 * q_edge[act_idx])
        M = t_act[:, check_edge_idx]  # (Ba, m, max_dc)

        pref = np.ones_like(M)
        for j in range(1, max_dc):
            pref[:, :, j] = pref[:, :, j - 1] * M[:, :, j - 1]
        suff = np.ones_like(M)
        for j in range(max_dc - 2, -1, -1):
            suff[:, :, j] = suff[:, :, j + 1] * M[:, :, j + 1]

        prod_excl = np.clip(pref * suff, -tanh_clip, tanh_clip)
        r_vals = 2.0 * np.arctanh(prod_excl[:, check_valid_mask])  # (Ba, E)

        r_act = r_pad[act_idx]
        r_act[:, check_valid_edges] = r_vals
        r_act[:, num_edges] = 0.0

        # 2. Variable-to-check (Vertical) step & a-posteriori LLR
        incoming_sum = np.sum(r_act[:, var_edge_idx], axis=2)  # (Ba, n)
        L_post = L_ch_clipped[act_idx] + incoming_sum
        q_new = np.clip(L_post[:, var_nodes] - r_act[:, :num_edges], -40.0, 40.0)
        q_edge[act_idx] = q_new

        # 3. Hard decision & exact GF(2) syndrome check
        x_cur = (L_post < 0.0).astype(np.uint8)
        syn = (x_cur.astype(np.int64) @ H_int.T) & 1
        sw_cur = np.sum(syn, axis=1)

        # Update active frames
        x_best[act_idx] = x_cur
        post_best[act_idx] = L_post
        syn_w[act_idx] = sw_cur
        iters_used[act_idx] = it

        newly_conv = sw_cur == 0
        if np.any(newly_conv):
            conv_global = act_idx[newly_conv]
            converged[conv_global] = True
            active[conv_global] = False

    return {
        "x_hat": x_best,
        "posterior_llrs": post_best,
        "converged": converged,
        "syndrome_weights": syn_w,
        "iterations": iters_used,
    }


def binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def q_ary_entropy(delta: float, q: int) -> float:
    """q-ary entropy function H_q(delta) = delta*log_q(q-1) - delta*log_q(delta) - (1-delta)*log_q(1-delta)."""
    if delta <= 0.0:
        return 0.0
    if delta >= 1.0:
        return float(math.log(q - 1) / math.log(q)) if q > 1 else 0.0
    log_q = math.log(q)
    term1 = delta * math.log(q - 1) / log_q if q > 2 else 0.0
    term2 = -delta * math.log(delta) / log_q
    term3 = -(1.0 - delta) * math.log(1.0 - delta) / log_q
    return float(term1 + term2 + term3)


def shannon_capacity_bsc(p: float) -> float:
    return float(1.0 - binary_entropy_bits(p))


def shannon_capacity_bec(eps: float) -> float:
    return float(1.0 - eps)


def shannon_capacity_awgn_real(snr_linear: float) -> float:
    return float(0.5 * math.log2(1.0 + snr_linear))


def shannon_capacity_z_channel(alpha: float) -> tuple[float, float]:
    """Exact closed-form capacity (bits) and optimal P(X=1) for binary Z-channel with 1->0 error prob alpha."""
    if alpha <= 0.0:
        return 1.0, 0.5
    if alpha >= 1.0:
        return 0.0, 0.0
    a_exp = alpha ** (alpha / (1.0 - alpha))
    z = (1.0 - alpha) * a_exp
    cap = math.log2(1.0 + z)
    p1_opt = a_exp / (1.0 + z)
    return float(cap), float(p1_opt)


def blahut_arimoto_capacity(
    W: np.ndarray,
    *,
    max_iter: int = 1000,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Exact Blahut-Arimoto algorithm computing Discrete Memoryless Channel capacity C(W) in bits.

    Args:
        W: Transition matrix W[x, y] = P(Y=y | X=x) of shape (|X|, |Y|), rows sum to 1.
        max_iter: Maximum Blahut-Arimoto iterations.
        tol: Stopping tolerance on exact duality gap U(p) - I(p; W) in bits.

    Provable sandwich guarantee at every iteration:
        I(p; W) <= C(W) <= max_x D(W(.|x) || q)
    """
    W_mat = np.asarray(W, dtype=np.float64)
    if W_mat.ndim != 2 or W_mat.shape[0] < 1 or W_mat.shape[1] < 1:
        raise CodingTheoryOracleError("DMC transition matrix W must be non-empty 2D.")
    if np.any(W_mat < -1e-12):
        raise CodingTheoryOracleError("DMC transition matrix W cannot contain negative probabilities.")
    W_mat = np.maximum(W_mat, 0.0)
    row_sums = np.sum(W_mat, axis=1)
    if np.any(np.abs(row_sums - 1.0) > 1e-5):
        raise CodingTheoryOracleError("Each row of DMC transition matrix W must sum to 1.")
    W_mat = W_mat / row_sums[:, None]

    nx, _ = W_mat.shape
    p = np.full(nx, 1.0 / nx, dtype=np.float64)
    pos_mask = W_mat > 0.0

    # Precompute W * log2(W) with 0 log 0 = 0
    W_log_W = np.zeros_like(W_mat)
    W_log_W[pos_mask] = W_mat[pos_mask] * np.log2(W_mat[pos_mask])
    row_neg_H = np.sum(W_log_W, axis=1)  # sum_y W_{x,y} log2(W_{x,y})

    lower_bits = 0.0
    upper_bits = 0.0
    gap = float("inf")
    converged = False
    iters = 0
    ln2 = math.log(2.0)

    for it in range(1, max_iter + 1):
        iters = it
        q = p @ W_mat  # (ny,)
        # Safe log2(q) on support of W
        q_safe = np.where(q > 1e-300, q, 1e-300)
        log2_q = np.log2(q_safe)
        # D_x = sum_{y: W_{x,y}>0} W_{x,y} log2(W_{x,y} / q_y)
        D_x = row_neg_H - (W_mat @ log2_q)
        D_x = np.maximum(D_x, 0.0)

        lower_bits = float(np.dot(p, D_x))
        upper_bits = float(np.max(D_x))
        gap = max(0.0, upper_bits - lower_bits)
        if gap <= tol:
            converged = True
            break

        # Stabilized multiplicative update: p_new[x] proportional to p[x] * 2^{D_x}
        # Only update on currently positive support; log-sum-exp prevents overflow
        p_pos = p > 0.0
        log_p_new = np.full(nx, -np.inf, dtype=np.float64)
        log_p_new[p_pos] = np.log(p[p_pos]) + D_x[p_pos] * ln2
        max_lp = float(np.max(log_p_new))
        unnorm = np.exp(log_p_new - max_lp)
        p = unnorm / float(np.sum(unnorm))

    cap_bits = 0.5 * (lower_bits + upper_bits)
    return {
        "capacity_bits": float(cap_bits),
        "lower_bound_bits": float(lower_bits),
        "upper_bound_bits": float(upper_bits),
        "duality_gap_bits": float(gap),
        "optimal_input_distribution": [float(x) for x in p],
        "iterations": int(iters),
        "converged": bool(converged),
    }


def _log_q_hamming_ball_volume(n: int, radius: int, q: int) -> float:
    """Exact log_q(V_q(n, radius)) computed via Python arbitrary-precision integers."""
    if radius < 0:
        return 0.0
    r_eff = min(radius, n)
    vol = 0
    q_minus_1 = q - 1
    for i in range(r_eff + 1):
        vol += math.comb(n, i) * (q_minus_1**i)
    return float(math.log(vol) / math.log(q))


def compute_classical_coding_bounds(
    n: int,
    d: int,
    q: int = 2,
    k_ref: int | None = None,
) -> dict[str, Any]:
    """Compute exact Singleton, Hamming (sphere-packing), and Gilbert-Varshamov coding bounds."""
    t = (d - 1) // 2

    # 1. Singleton bound: k <= n - d + 1
    singleton_max_k = n - d + 1
    singleton_max_rate = float(singleton_max_k) / float(n)

    # 2. Hamming (sphere-packing) bound: M <= q^n / V_q(n, t)
    log_q_v_t = _log_q_hamming_ball_volume(n, t, q)
    hamming_max_k_real = max(0.0, float(n) - log_q_v_t)
    hamming_max_k_floor = int(math.floor(hamming_max_k_real + 1e-12))
    hamming_max_rate = hamming_max_k_real / float(n)

    # 3. Gilbert-Varshamov lower bound: exists code with M >= q^n / V_q(n, d - 1)
    log_q_v_dm1 = _log_q_hamming_ball_volume(n, d - 1, q)
    gv_k_real = max(0.0, float(n) - log_q_v_dm1)
    gv_k_ceil = int(math.ceil(max(0.0, gv_k_real - 1e-12)))
    gv_rate = gv_k_real / float(n)
    delta = float(d) / float(n)
    if delta < 1.0 - 1.0 / float(q):
        asymp_gv_rate = max(0.0, 1.0 - q_ary_entropy(delta, q))
    else:
        asymp_gv_rate = 0.0

    upper_envelope_k = min(float(singleton_max_k), hamming_max_k_real)
    ordering_ok = gv_k_real <= upper_envelope_k + 1e-12

    out: dict[str, Any] = {
        "n": int(n),
        "d": int(d),
        "q": int(q),
        "t_correctable": int(t),
        "singleton": {
            "max_k": int(singleton_max_k),
            "max_rate": float(singleton_max_rate),
        },
        "hamming_sphere_packing": {
            "ball_volume_log_q": float(log_q_v_t),
            "max_k_real": float(hamming_max_k_real),
            "max_k_floor": int(hamming_max_k_floor),
            "max_rate": float(hamming_max_rate),
        },
        "gilbert_varshamov": {
            "ball_volume_d_minus_1_log_q": float(log_q_v_dm1),
            "min_guaranteed_k_real": float(gv_k_real),
            "min_guaranteed_k_ceil": int(gv_k_ceil),
            "guaranteed_rate": float(gv_rate),
            "asymptotic_gv_rate": float(asymp_gv_rate),
        },
        "bound_ordering_verified": bool(ordering_ok),
    }

    if k_ref is not None:
        out["reference_code_check"] = {
            "k": int(k_ref),
            "rate": float(k_ref) / float(n),
            "satisfies_singleton": bool(k_ref <= singleton_max_k),
            "satisfies_hamming": bool(float(k_ref) <= hamming_max_k_real + 1e-12),
            "is_mds_singleton_tight": bool(k_ref == singleton_max_k),
            "is_perfect_hamming_tight": bool(abs(float(k_ref) - hamming_max_k_real) < 1e-12),
        }

    return out


_LDPC_ALLOWED_KEYS = frozenset({
    "code_preset",
    "H",
    "channel",
    "snr_db",
    "bsc_p",
    "max_iter",
    "n_frames",
    "received_llrs",
    "received_bits",
    "dmc_matrix",
    "bec_epsilon",
    "z_channel_alpha",
    "ba_max_iter",
    "ba_tol",
    "bounds_n",
    "bounds_d",
    "bounds_q",
    "bounds_k",
    "seed",
})

_LDPC_PRESETS = (
    "hamming_7_4",
    "hamming_15_11",
    "ldpc_regular_3_6_n42",
    "ldpc_qc_66_35",
    "ldpc_qc_96_50",
    "custom",
)


def ldpc_belief_propagation_and_shannon_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute LDPC Sum-Product LLR BP decoding, Shannon/Blahut-Arimoto capacities & coding bounds."""
    _assert_allowed_keys(params, _LDPC_ALLOWED_KEYS, "ldpc_belief_propagation_and_shannon")

    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    channel = _assert_str_choice(params.get("channel", "awgn"), ("awgn", "bsc"), "channel")
    snr_db = _assert_float_range(params.get("snr_db", 4.0), -10.0, 30.0, "snr_db")
    bsc_p = _assert_float_range(params.get("bsc_p", 0.04), 1e-6, 0.499999, "bsc_p")
    max_iter = _assert_int_range(params.get("max_iter", 40), 1, LDPC_MAX_ITER, "max_iter")
    n_frames = _assert_int_range(params.get("n_frames", 60), 1, LDPC_MAX_FRAMES, "n_frames")
    bec_eps = _assert_float_range(params.get("bec_epsilon", 0.25), 0.0, 1.0, "bec_epsilon")
    z_alpha = _assert_float_range(params.get("z_channel_alpha", 0.3), 0.0, 1.0, "z_channel_alpha")
    ba_max_iter = _assert_int_range(params.get("ba_max_iter", 1000), 10, BA_MAX_ITER, "ba_max_iter")
    ba_tol = _assert_float_range(params.get("ba_tol", 1e-11), 1e-14, 1e-4, "ba_tol")

    raw_H = params.get("H")
    if "code_preset" in params:
        preset = _assert_str_choice(params["code_preset"], _LDPC_PRESETS, "code_preset")
    elif raw_H is not None:
        preset = "custom"
    else:
        preset = "ldpc_qc_96_50"

    if preset == "custom":
        if raw_H is None:
            raise CodingTheoryOracleError("code_preset='custom' requires binary parity-check matrix 'H'.")
        H = _parse_binary_matrix(raw_H, "H", LDPC_MAX_M, LDPC_MAX_N)
        if H.shape[1] < 2:
            raise CodingTheoryOracleError("'H' must have at least 2 columns.")
        default_d = 3
    else:
        if raw_H is not None:
            raise CodingTheoryOracleError("Do not provide custom 'H' when using a named 'code_preset'.")
        H, default_d = get_ldpc_preset_matrix(preset)

    m, n = H.shape
    G, rank, _, _ = gf2_nullspace_generator(H)
    k = n - rank
    if k < 1:
        raise CodingTheoryOracleError(f"Parity-check matrix H has full column rank {rank} == n={n}; trivial code (k=0).")
    orth_ok = bool(np.all(((H.astype(np.int64) @ G.astype(np.int64).T) & 1) == 0))
    tanner = analyze_tanner_graph(H)
    code_rate = float(k) / float(n)

    # Single-shot direct decode if received_llrs or received_bits provided
    single_shot_out: dict[str, Any] | None = None
    raw_llrs = params.get("received_llrs")
    raw_bits = params.get("received_bits")
    if raw_llrs is not None and raw_bits is not None:
        raise CodingTheoryOracleError("Provide at most one of 'received_llrs' or 'received_bits'.")
    if raw_llrs is not None:
        llrs_1d = _parse_float_vector(raw_llrs, "received_llrs", LDPC_MAX_N, lo=-1e4, hi=1e4)
        if llrs_1d.shape[0] != n:
            raise CodingTheoryOracleError(f"'received_llrs' length {llrs_1d.shape[0]} != n={n}.")
        ss_res = ldpc_sum_product_bp_decode_batch(H, llrs_1d[None, :], max_iter=max_iter)
        single_shot_out = {
            "mode": "received_llrs",
            "decoded_bits": [int(b) for b in ss_res["x_hat"][0]],
            "posterior_llrs": [float(v) for v in ss_res["posterior_llrs"][0]],
            "syndrome_weight": int(ss_res["syndrome_weights"][0]),
            "syndrome_zero": bool(ss_res["syndrome_weights"][0] == 0),
            "converged": bool(ss_res["converged"][0]),
            "iterations": int(ss_res["iterations"][0]),
        }
    elif raw_bits is not None:
        bits_1d = np.asarray(_parse_int_vector(raw_bits, "received_bits", 0, 1, LDPC_MAX_N), dtype=np.float64)
        if bits_1d.shape[0] != n:
            raise CodingTheoryOracleError(f"'received_bits' length {bits_1d.shape[0]} != n={n}.")
        llr_mag = math.log((1.0 - bsc_p) / bsc_p)
        llrs_1d = (1.0 - 2.0 * bits_1d) * llr_mag
        ss_res = ldpc_sum_product_bp_decode_batch(H, llrs_1d[None, :], max_iter=max_iter)
        single_shot_out = {
            "mode": "received_bits_bsc",
            "bsc_p": bsc_p,
            "decoded_bits": [int(b) for b in ss_res["x_hat"][0]],
            "posterior_llrs": [float(v) for v in ss_res["posterior_llrs"][0]],
            "syndrome_weight": int(ss_res["syndrome_weights"][0]),
            "syndrome_zero": bool(ss_res["syndrome_weights"][0] == 0),
            "converged": bool(ss_res["converged"][0]),
            "iterations": int(ss_res["iterations"][0]),
        }

    # Monte Carlo BER evaluation on genuine random codewords x = u G mod 2
    rng = np.random.default_rng(seed)
    u_bits = rng.integers(0, 2, size=(n_frames, k), dtype=np.uint8)
    codewords = ((u_bits.astype(np.int64) @ G.astype(np.int64)) & 1).astype(np.uint8)
    snr_linear = 10.0 ** (snr_db / 10.0)

    if channel == "awgn":
        sigma = 1.0 / math.sqrt(snr_linear)
        bpsk = 1.0 - 2.0 * codewords.astype(np.float64)  # 0 -> +1, 1 -> -1
        y_awgn = bpsk + rng.normal(0.0, sigma, size=(n_frames, n))
        ch_llrs = 2.0 * y_awgn / (sigma * sigma)
        uncoded_hard = (y_awgn < 0.0).astype(np.uint8)
    else:
        flips = (rng.random(size=(n_frames, n)) < bsc_p).astype(np.uint8)
        y_bsc = codewords ^ flips
        llr_mag = math.log((1.0 - bsc_p) / bsc_p)
        ch_llrs = (1.0 - 2.0 * y_bsc.astype(np.float64)) * llr_mag
        uncoded_hard = y_bsc

    bp_res = ldpc_sum_product_bp_decode_batch(H, ch_llrs, max_iter=max_iter)
    x_hat = bp_res["x_hat"]
    conv_mask = bp_res["converged"]
    syn_w = bp_res["syndrome_weights"]
    iters_arr = bp_res["iterations"]

    total_bits = n_frames * n
    uncoded_bit_errors = int(np.count_nonzero(uncoded_hard != codewords))
    decoded_bit_errors = int(np.count_nonzero(x_hat != codewords))
    uncoded_ber = float(uncoded_bit_errors) / float(total_bits)
    decoded_ber = float(decoded_bit_errors) / float(total_bits)
    frame_exact = np.all(x_hat == codewords, axis=1)
    frames_exact_cnt = int(np.sum(frame_exact))
    frames_syn_zero_cnt = int(np.sum(syn_w == 0))
    fer = 1.0 - float(frames_exact_cnt) / float(n_frames)
    syn_zero_rate = float(frames_syn_zero_cnt) / float(n_frames)

    if decoded_ber > 0.0:
        ber_reduction = uncoded_ber / decoded_ber
    elif uncoded_ber > 0.0:
        ber_reduction = float(uncoded_bit_errors)  # finite exact ratio floor (0 decoded errors -> >= uncoded_bit_errors x)
    else:
        ber_reduction = 1.0

    conv_syn_max = int(np.max(syn_w[conv_mask])) if np.any(conv_mask) else 0

    # Shannon Capacity & Blahut-Arimoto verification across BSC, BEC, Z-channel, AWGN, + optional custom DMC
    W_bsc = np.array([[1.0 - bsc_p, bsc_p], [bsc_p, 1.0 - bsc_p]], dtype=np.float64)
    ba_bsc = blahut_arimoto_capacity(W_bsc, max_iter=ba_max_iter, tol=ba_tol)
    c_bsc_exact = shannon_capacity_bsc(bsc_p)

    W_bec = np.array([[1.0 - bec_eps, bec_eps, 0.0], [0.0, bec_eps, 1.0 - bec_eps]], dtype=np.float64)
    ba_bec = blahut_arimoto_capacity(W_bec, max_iter=ba_max_iter, tol=ba_tol)
    c_bec_exact = shannon_capacity_bec(bec_eps)

    W_z = np.array([[1.0, 0.0], [z_alpha, 1.0 - z_alpha]], dtype=np.float64)
    ba_z = blahut_arimoto_capacity(W_z, max_iter=ba_max_iter, tol=ba_tol)
    c_z_exact, z_p1_exact = shannon_capacity_z_channel(z_alpha)

    c_awgn_real = shannon_capacity_awgn_real(snr_linear)
    c_awgn_complex = float(math.log2(1.0 + snr_linear))

    shannon_section: dict[str, Any] = {
        "bsc": {
            "p": float(bsc_p),
            "analytic_capacity_bits": c_bsc_exact,
            "blahut_arimoto_capacity_bits": ba_bsc["capacity_bits"],
            "abs_error": abs(ba_bsc["capacity_bits"] - c_bsc_exact),
            "duality_gap_bits": ba_bsc["duality_gap_bits"],
            "optimal_input_distribution": ba_bsc["optimal_input_distribution"],
            "converged": ba_bsc["converged"],
            "iterations": ba_bsc["iterations"],
        },
        "bec": {
            "epsilon": float(bec_eps),
            "analytic_capacity_bits": c_bec_exact,
            "blahut_arimoto_capacity_bits": ba_bec["capacity_bits"],
            "abs_error": abs(ba_bec["capacity_bits"] - c_bec_exact),
            "duality_gap_bits": ba_bec["duality_gap_bits"],
            "optimal_input_distribution": ba_bec["optimal_input_distribution"],
            "converged": ba_bec["converged"],
            "iterations": ba_bec["iterations"],
        },
        "z_channel": {
            "alpha": float(z_alpha),
            "analytic_capacity_bits": c_z_exact,
            "analytic_optimal_p1": z_p1_exact,
            "blahut_arimoto_capacity_bits": ba_z["capacity_bits"],
            "abs_error": abs(ba_z["capacity_bits"] - c_z_exact),
            "optimal_p1_abs_error": abs(ba_z["optimal_input_distribution"][1] - z_p1_exact),
            "duality_gap_bits": ba_z["duality_gap_bits"],
            "optimal_input_distribution": ba_z["optimal_input_distribution"],
            "converged": ba_z["converged"],
            "iterations": ba_z["iterations"],
        },
        "awgn": {
            "snr_db": float(snr_db),
            "snr_linear": float(snr_linear),
            "capacity_real_bits_per_use": c_awgn_real,
            "capacity_complex_bits_per_use": c_awgn_complex,
            "code_rate_below_real_capacity": bool(code_rate < c_awgn_real),
        },
    }

    if "dmc_matrix" in params and params["dmc_matrix"] is not None:
        W_custom = _parse_float_matrix(params["dmc_matrix"], "dmc_matrix", DMC_MAX_DIM, DMC_MAX_DIM, lo=0.0, hi=1.0)
        if W_custom.shape[0] < 2 or W_custom.shape[1] < 2:
            raise CodingTheoryOracleError("'dmc_matrix' must be at least 2x2.")
        ba_custom = blahut_arimoto_capacity(W_custom, max_iter=ba_max_iter, tol=ba_tol)
        shannon_section["custom_dmc"] = ba_custom

    # Classical Coding Bounds (Singleton, Hamming, Gilbert-Varshamov)
    b_n = _assert_int_range(params.get("bounds_n", n), 2, BOUNDS_MAX_N, "bounds_n")
    b_d = _assert_int_range(params.get("bounds_d", min(default_d, b_n)), 1, b_n, "bounds_d")
    b_q = _assert_int_range(params.get("bounds_q", 2), 2, BOUNDS_MAX_Q, "bounds_q")
    b_k_raw = params.get("bounds_k")
    if b_k_raw is not None:
        b_k: int | None = _assert_int_range(b_k_raw, 1, b_n, "bounds_k")
    elif b_n == n and b_q == 2:
        b_k = k
    else:
        b_k = None
    coding_bounds = compute_classical_coding_bounds(b_n, b_d, q=b_q, k_ref=b_k)

    bp_section: dict[str, Any] = {
        "channel": channel,
        "snr_db": float(snr_db) if channel == "awgn" else None,
        "bsc_p": float(bsc_p) if channel == "bsc" else None,
        "max_iter": max_iter,
        "n_frames": n_frames,
        "uncoded_bit_errors": uncoded_bit_errors,
        "decoded_bit_errors": decoded_bit_errors,
        "uncoded_hard_ber": uncoded_ber,
        "decoded_ber": decoded_ber,
        "ber_reduction_factor": float(ber_reduction),
        "strict_ber_reduction": bool(decoded_ber < uncoded_ber),
        "frames_exact_recovered": frames_exact_cnt,
        "frame_error_rate": float(fer),
        "frames_syndrome_zero": frames_syn_zero_cnt,
        "syndrome_zero_rate": float(syn_zero_rate),
        "mean_iterations": float(np.mean(iters_arr)),
        "max_residual_syndrome_weight_converged": conv_syn_max,
    }
    if single_shot_out is not None:
        bp_section["single_shot"] = single_shot_out

    return {
        "ok": True,
        "action": "ldpc_belief_propagation_and_shannon",
        "code": {
            "preset": preset,
            "m": int(m),
            "n": int(n),
            "rank_gf2": int(rank),
            "k": int(k),
            "rate": code_rate,
            "parity_check_orthogonality_zero": orth_ok,
            **tanner,
        },
        "belief_propagation": bp_section,
        "shannon_capacity": shannon_section,
        "coding_bounds": coding_bounds,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ===========================================================================
# SUBSYSTEM 3: COMPRESSED SENSING (ADMM BASIS PURSUIT, FISTA LASSO, COHERENCE & RIP)
# ===========================================================================


def build_sensing_matrix(ensemble: str, m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Construct sensing matrix Phi in R^{m x n} with expected unit-norm columns."""
    if ensemble == "gaussian":
        return rng.normal(0.0, 1.0 / math.sqrt(float(m)), size=(m, n))
    if ensemble == "bernoulli":
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(m, n))
        return signs / math.sqrt(float(m))
    if ensemble == "partial_dct":
        # Orthonormal DCT-II matrix of size n x n, pick m distinct rows, rescale by sqrt(n / m)
        dct_mat = sp_fft.dct(np.eye(n, dtype=np.float64), type=2, norm="ortho", axis=0)
        row_idx = np.sort(rng.choice(n, size=m, replace=False))
        return dct_mat[row_idx, :] * math.sqrt(float(n) / float(m))
    raise CodingTheoryOracleError(f"Unknown sensing ensemble: {ensemble!r}")


def _soft_threshold(v: np.ndarray, tau: float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)


def compute_mutual_coherence_and_rip(
    Phi: np.ndarray,
    k: int,
    *,
    true_support: Sequence[int] | None = None,
    rip_samples: int = 120,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute exact mutual coherence mu(Phi), Welch lower bound & empirical RIP constants delta_k, delta_2k."""
    m, n = Phi.shape
    col_norms = np.linalg.norm(Phi, axis=0)
    if np.any(col_norms < 1e-14):
        raise CodingTheoryOracleError("Sensing matrix Phi contains a near-zero column.")
    Phi_unit = Phi / col_norms[None, :]
    gram = np.abs(Phi_unit.T @ Phi_unit)
    np.fill_diagonal(gram, 0.0)
    mu = float(np.max(gram))

    if n > m:
        welch = math.sqrt(float(n - m) / float(m * (n - 1)))
    else:
        welch = 0.0
    welch_ok = mu >= welch - 1e-12
    coherence_k = max(0, int(math.ceil(0.5 * (1.0 + 1.0 / max(mu, 1e-12)))) - 1)

    svals = sp_linalg.svdvals(Phi)
    spectral_norm = float(svals[0]) if svals.size > 0 else 0.0
    rank = int(np.sum(svals > max(m, n) * 1e-12 * max(spectral_norm, 1.0)))

    rng = np.random.default_rng(seed + 7919)

    def _subset_rip_delta(cols: Sequence[int]) -> tuple[float, float]:
        sub = Phi[:, cols]
        sv = sp_linalg.svdvals(sub)
        s_max = float(sv[0])
        s_min = float(sv[-1])
        d_val = max(abs(s_max * s_max - 1.0), abs(s_min * s_min - 1.0))
        cond = (s_max / s_min) if s_min > 1e-14 else 1e14
        return d_val, cond

    emp_delta_k = 0.0
    if 1 <= k <= m:
        for _ in range(rip_samples):
            cols = rng.choice(n, size=k, replace=False)
            d_val, _ = _subset_rip_delta(cols)
            if d_val > emp_delta_k:
                emp_delta_k = d_val

    true_supp_delta: float | None = None
    true_supp_cond: float | None = None
    if true_support is not None and 1 <= len(true_support) <= m:
        true_supp_delta, true_supp_cond = _subset_rip_delta(true_support)
        if len(true_support) == k and true_supp_delta > emp_delta_k:
            emp_delta_k = true_supp_delta

    emp_delta_2k: float | None = None
    if 2 * k <= m:
        d2k = 0.0
        n_2k = max(20, rip_samples // 2)
        for _ in range(n_2k):
            cols = rng.choice(n, size=2 * k, replace=False)
            d_val, _ = _subset_rip_delta(cols)
            if d_val > d2k:
                d2k = d_val
        emp_delta_2k = float(d2k)

    return {
        "mutual_coherence": mu,
        "welch_lower_bound": float(welch),
        "welch_bound_satisfied": bool(welch_ok),
        "coherence_guaranteed_k": int(coherence_k),
        "matrix_rank": rank,
        "matrix_spectral_norm": spectral_norm,
        "empirical_rip_delta_k": float(emp_delta_k),
        "empirical_rip_delta_2k": emp_delta_2k,
        "true_support_rip_delta": true_supp_delta,
        "true_support_condition_number": true_supp_cond,
        "rip_samples_evaluated": int(rip_samples),
    }


def solve_admm_basis_pursuit(
    Phi: np.ndarray,
    y: np.ndarray,
    *,
    rho: float = 1.0,
    alpha: float = 1.6,
    max_iter: int = 2500,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Exact ADMM solver for Basis Pursuit: min ||x||_1 subject to Phi x = y.

    Uses thin QR prefactorization Phi^T = Q R so every affine projection x^{k+1}
    satisfies Phi x^{k+1} = y to machine precision without squaring condition numbers,
    and supports rho-independent adaptive penalty balancing + explicit KKT certification.
    """
    m, n = Phi.shape
    # Thin QR of Phi^T (shape n x m): Phi^T = Q R -> Phi = R^T Q^T
    Q, R = sp_linalg.qr(Phi.T, mode="economic")
    # Check full row rank
    diag_r = np.abs(np.diag(R))
    if diag_r.size < m or float(np.min(diag_r)) < 1e-12 * max(float(np.max(diag_r)), 1.0):
        raise CodingTheoryOracleError("Sensing matrix Phi is rank-deficient; Basis Pursuit projection ill-conditioned.")

    # Minimum-norm feasible point x_pinv = Q (R^T)^(-1) y
    w_pinv = sp_linalg.solve_triangular(R.T, y, lower=True)
    x_pinv = Q @ w_pinv

    x = x_pinv.copy()
    z = x_pinv.copy()
    u = np.zeros(n, dtype=np.float64)
    rho_cur = float(rho)

    converged = False
    r_norm = float("inf")
    s_norm = float("inf")
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        # 1. Exact Euclidean projection onto {Phi x = y}: x = x_pinv + (I - Q Q^T)(z - u)
        v = z - u
        x = x_pinv + v - Q @ (Q.T @ v)

        # 2. Over-relaxed soft-thresholding z-update
        x_hat_relax = alpha * x + (1.0 - alpha) * z
        z_old = z
        z = _soft_threshold(x_hat_relax + u, 1.0 / rho_cur)

        # 3. Scaled dual update
        u = u + x_hat_relax - z

        r_norm = float(np.linalg.norm(x - z))
        s_norm = float(rho_cur * np.linalg.norm(z - z_old))
        eps_pri = tol * (math.sqrt(n) + max(float(np.linalg.norm(x)), float(np.linalg.norm(z))))
        eps_dual = tol * (math.sqrt(n) + rho_cur * float(np.linalg.norm(u)))

        if r_norm <= eps_pri and s_norm <= eps_dual:
            meas_res = float(np.linalg.norm(Phi @ z - y))
            if meas_res <= max(1e-8, 10.0 * eps_pri):
                converged = True
                break

        # Adaptive rho balancing (Boyd et al., 2011) — zero re-factorization cost!
        if it % 25 == 0:
            if r_norm > 10.0 * s_norm and rho_cur < 1e5:
                rho_cur *= 2.0
                u *= 0.5
            elif s_norm > 10.0 * r_norm and rho_cur > 1e-5:
                rho_cur *= 0.5
                u *= 2.0

    # Explicit Basis Pursuit KKT dual optimality certificate:
    # Stationarity implies g = rho * u in range(Phi^T) = range(Q) and g in partial ||z||_1
    g_dual = rho_cur * u
    g_proj = Q @ (Q.T @ g_dual)
    g_norm = float(np.linalg.norm(g_dual))
    dual_in_range_res = float(np.linalg.norm(g_dual - g_proj) / max(g_norm, 1.0))
    dual_inf_norm = float(np.max(np.abs(g_dual))) if g_dual.size > 0 else 0.0
    l1_z = float(np.sum(np.abs(z)))
    comp_slack = abs(float(np.dot(g_dual, z)) - l1_z) / max(l1_z, 1.0)
    meas_res_final = float(np.linalg.norm(Phi @ z - y))
    kkt_verified = bool(
        converged
        and meas_res_final < 1e-6
        and dual_in_range_res < 1e-5
        and dual_inf_norm <= 1.0 + 1e-4
        and comp_slack < 1e-5
    )

    return {
        "x_hat": z,
        "converged": bool(converged),
        "iterations": int(iters),
        "final_rho": float(rho_cur),
        "primal_residual": float(r_norm),
        "dual_residual": float(s_norm),
        "measurement_residual_l2": meas_res_final,
        "l1_norm_recovered": l1_z,
        "kkt_certificate": {
            "dual_in_range_residual": dual_in_range_res,
            "dual_inf_norm": dual_inf_norm,
            "complementary_slackness": comp_slack,
            "kkt_verified": kkt_verified,
        },
    }


def solve_ista_lasso(
    Phi: np.ndarray,
    y: np.ndarray,
    lam: float,
    *,
    max_iter: int = 2500,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Exact proximal-gradient ISTA solver for LASSO: min 0.5 ||Phi x - y||_2^2 + lam ||x||_1."""
    _, n = Phi.shape
    s_max = float(sp_linalg.svdvals(Phi)[0])
    L = max(s_max * s_max, 1e-12)
    step = 1.0 / L
    thresh = lam * step

    x = np.zeros(n, dtype=np.float64)
    converged = False
    iters = 0
    Phi_T = Phi.T

    for it in range(1, max_iter + 1):
        iters = it
        grad = Phi_T @ (Phi @ x - y)
        x_next = _soft_threshold(x - step * grad, thresh)
        dx = x_next - x
        x = x_next
        if float(np.linalg.norm(dx)) <= tol * (1.0 + float(np.linalg.norm(x))):
            r_kkt = Phi_T @ (y - Phi @ x)
            nz = np.abs(x) > 1e-12
            v_nz = float(np.max(np.abs(r_kkt[nz] - lam * np.sign(x[nz])))) if np.any(nz) else 0.0
            v_z = float(np.max(np.maximum(np.abs(r_kkt[~nz]) - lam, 0.0))) if np.any(~nz) else 0.0
            if max(v_nz, v_z) <= max(1e-6 * max(lam, 1.0), 1e-9):
                converged = True
                break

    res_vec = Phi @ x - y
    grad_neg = -(Phi_T @ res_vec)
    nz_mask = np.abs(x) > 1e-12
    viol_nz = float(np.max(np.abs(grad_neg[nz_mask] - lam * np.sign(x[nz_mask])))) if np.any(nz_mask) else 0.0
    viol_z = float(np.max(np.maximum(np.abs(grad_neg[~nz_mask]) - lam, 0.0))) if np.any(~nz_mask) else 0.0
    kkt_res = max(viol_nz, viol_z) / max(lam, 1e-12)
    obj_val = 0.5 * float(np.dot(res_vec, res_vec)) + lam * float(np.sum(np.abs(x)))

    return {
        "x_hat": x,
        "converged": bool(converged or kkt_res < 1e-5),
        "iterations": int(iters),
        "lipschitz_L": float(L),
        "lasso_lambda": float(lam),
        "objective_value": float(obj_val),
        "measurement_residual_l2": float(np.linalg.norm(res_vec)),
        "kkt_subdifferential_residual": float(kkt_res),
        "kkt_verified": bool(kkt_res < 1e-4),
    }


def solve_fista_lasso(
    Phi: np.ndarray,
    y: np.ndarray,
    lam: float,
    *,
    max_iter: int = 2500,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Exact FISTA solver for LASSO: min 0.5 ||Phi x - y||_2^2 + lam ||x||_1.

    Uses exact spectral Lipschitz constant L = ||Phi||_2^2 and O'Donoghue-Candes
    adaptive gradient restart, certifying exact subdifferential KKT optimality.
    """
    _, n = Phi.shape
    s_max = float(sp_linalg.svdvals(Phi)[0])
    L = max(s_max * s_max, 1e-12)
    step = 1.0 / L
    thresh = lam * step

    x = np.zeros(n, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)
    t_mom = 1.0
    restarts = 0
    converged = False
    iters = 0
    Phi_T = Phi.T

    for it in range(1, max_iter + 1):
        iters = it
        grad = Phi_T @ (Phi @ w - y)
        x_next = _soft_threshold(w - step * grad, thresh)

        dx = x_next - x
        # Check convergence via step norm + periodic exact KKT check
        if float(np.linalg.norm(dx)) <= tol * (1.0 + float(np.linalg.norm(x_next))):
            x = x_next
            r_kkt = Phi_T @ (y - Phi @ x)
            nz = np.abs(x) > 1e-12
            v_nz = float(np.max(np.abs(r_kkt[nz] - lam * np.sign(x[nz])))) if np.any(nz) else 0.0
            v_z = float(np.max(np.maximum(np.abs(r_kkt[~nz]) - lam, 0.0))) if np.any(~nz) else 0.0
            if max(v_nz, v_z) <= max(1e-6 * max(lam, 1.0), 1e-9):
                converged = True
                break

        # O'Donoghue-Candes adaptive gradient restart
        if float(np.dot(w - x_next, dx)) > 0.0:
            t_next = 1.0
            w = x_next.copy()
            restarts += 1
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_mom * t_mom))
            w = x_next + ((t_mom - 1.0) / t_next) * dx
        x = x_next
        t_mom = t_next

    # Exact LASSO KKT subdifferential optimality residual
    res_vec = Phi @ x - y
    grad_neg = -(Phi_T @ res_vec)  # Phi^T (y - Phi x)
    nz_mask = np.abs(x) > 1e-12
    viol_nz = float(np.max(np.abs(grad_neg[nz_mask] - lam * np.sign(x[nz_mask])))) if np.any(nz_mask) else 0.0
    viol_z = float(np.max(np.maximum(np.abs(grad_neg[~nz_mask]) - lam, 0.0))) if np.any(~nz_mask) else 0.0
    kkt_res = max(viol_nz, viol_z) / max(lam, 1e-12)
    obj_val = 0.5 * float(np.dot(res_vec, res_vec)) + lam * float(np.sum(np.abs(x)))

    return {
        "x_hat": x,
        "converged": bool(converged or kkt_res < 1e-5),
        "iterations": int(iters),
        "restarts": int(restarts),
        "lipschitz_L": float(L),
        "lasso_lambda": float(lam),
        "objective_value": float(obj_val),
        "measurement_residual_l2": float(np.linalg.norm(res_vec)),
        "kkt_subdifferential_residual": float(kkt_res),
        "kkt_verified": bool(kkt_res < 1e-4),
    }


def _evaluate_recovery_metrics(
    x_hat: np.ndarray,
    x_true: np.ndarray,
    support_threshold: float,
) -> dict[str, Any]:
    diff = x_hat - x_true
    linf = float(np.max(np.abs(diff)))
    l2 = float(np.linalg.norm(diff))
    true_l2 = float(np.linalg.norm(x_true))
    rel_l2 = l2 / max(true_l2, 1e-15)

    true_supp = sorted(int(i) for i in np.nonzero(np.abs(x_true) > 1e-9)[0])
    rec_supp = sorted(int(i) for i in np.nonzero(np.abs(x_hat) > support_threshold)[0])

    s_true = set(true_supp)
    s_rec = set(rec_supp)
    tp = len(s_true & s_rec)
    precision = float(tp) / float(len(s_rec)) if s_rec else (1.0 if not s_true else 0.0)
    recall = float(tp) / float(len(s_true)) if s_true else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    return {
        "linf_error": linf,
        "l2_error": l2,
        "relative_l2_error": rel_l2,
        "exact_recovery_under_1e6": bool(linf < 1e-6),
        "support_threshold": float(support_threshold),
        "support_precision": float(precision),
        "support_recall": float(recall),
        "support_f1": float(f1),
        "exact_support_recovered": bool(s_true == s_rec),
        "true_support": true_supp,
        "recovered_support": rec_supp,
    }


_CS_ALLOWED_KEYS = frozenset({
    "n",
    "m",
    "k",
    "ensemble",
    "solver",
    "noise_std",
    "lasso_lambda",
    "admm_rho",
    "admm_alpha",
    "admm_max_iter",
    "admm_tol",
    "fista_max_iter",
    "fista_tol",
    "rip_samples",
    "Phi",
    "y",
    "x_true",
    "support_threshold",
    "seed",
})


def compressed_sensing_l1_recovery_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Compressed Sensing ADMM Basis Pursuit, FISTA LASSO & Coherence/RIP diagnostics."""
    _assert_allowed_keys(params, _CS_ALLOWED_KEYS, "compressed_sensing_l1_recovery")

    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    solver = _assert_str_choice(
        params.get("solver", "both"), ("admm_bp", "fista_lasso", "ista_lasso", "both", "all"), "solver"
    )
    noise_std = _assert_float_range(params.get("noise_std", 0.0), 0.0, 2.0, "noise_std")
    admm_rho = _assert_float_range(params.get("admm_rho", 1.0), 1e-4, 1e4, "admm_rho")
    admm_alpha = _assert_float_range(params.get("admm_alpha", 1.6), 1.0, 1.9, "admm_alpha")
    admm_max_iter = _assert_int_range(params.get("admm_max_iter", 2500), 50, CS_MAX_ITER, "admm_max_iter")
    admm_tol = _assert_float_range(params.get("admm_tol", 1e-10), 1e-13, 1e-3, "admm_tol")
    fista_max_iter = _assert_int_range(params.get("fista_max_iter", 2500), 50, CS_MAX_ITER, "fista_max_iter")
    fista_tol = _assert_float_range(params.get("fista_tol", 1e-9), 1e-13, 1e-3, "fista_tol")
    rip_samples = _assert_int_range(params.get("rip_samples", 120), 10, CS_MAX_RIP_SAMPLES, "rip_samples")

    raw_Phi = params.get("Phi")
    raw_y = params.get("y")
    raw_x = params.get("x_true")

    if "ensemble" in params:
        ensemble = _assert_str_choice(
            params["ensemble"], ("gaussian", "bernoulli", "partial_dct", "custom"), "ensemble"
        )
    elif raw_Phi is not None:
        ensemble = "custom"
    else:
        ensemble = "gaussian"

    rng = np.random.default_rng(seed)

    if ensemble == "custom":
        if raw_Phi is None:
            raise CodingTheoryOracleError("ensemble='custom' requires sensing matrix 'Phi'.")
        Phi = _parse_float_matrix(raw_Phi, "Phi", CS_MAX_M, CS_MAX_N, lo=-1e6, hi=1e6)
        m, n = Phi.shape
        if m < 2 or n < 4 or m > n:
            raise CodingTheoryOracleError(f"Custom 'Phi' shape ({m}, {n}) must satisfy 2 <= m <= n and n >= 4.")
        if "m" in params and _assert_int_range(params["m"], 2, CS_MAX_M, "m") != m:
            raise CodingTheoryOracleError("Parameter 'm' conflicts with Phi row count.")
        if "n" in params and _assert_int_range(params["n"], 4, CS_MAX_N, "n") != n:
            raise CodingTheoryOracleError("Parameter 'n' conflicts with Phi column count.")
    else:
        if raw_Phi is not None:
            raise CodingTheoryOracleError("Do not provide custom 'Phi' when using a named 'ensemble'.")
        n = _assert_int_range(params.get("n", 128), 8, CS_MAX_N, "n")
        default_m = min(max(4, int(round(0.41 * n))), n - 1)
        m = _assert_int_range(params.get("m", default_m), 4, n - 1, "m")
        Phi = build_sensing_matrix(ensemble, m, n, rng)

    x_true: np.ndarray | None = None
    if raw_x is not None:
        x_true = _parse_float_vector(raw_x, "x_true", CS_MAX_N, lo=-1e6, hi=1e6)
        if x_true.shape[0] != n:
            raise CodingTheoryOracleError(f"'x_true' length {x_true.shape[0]} != n={n}.")
        k_inferred = int(np.count_nonzero(np.abs(x_true) > 1e-9))
        if k_inferred < 1:
            raise CodingTheoryOracleError("'x_true' must contain at least one nonzero entry.")
        k = _assert_int_range(params.get("k", k_inferred), 1, m, "k")
    elif raw_y is not None:
        # Unknown x_true: recover directly from provided (Phi, y)
        k = _assert_int_range(params.get("k", max(1, m // 6)), 1, m, "k")
    else:
        default_k = min(8, max(1, m // 6))
        k = _assert_int_range(params.get("k", default_k), 1, max(1, m // 2), "k")
        x_true = np.zeros(n, dtype=np.float64)
        supp = np.sort(rng.choice(n, size=k, replace=False))
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=k)
        mags = rng.uniform(0.6, 2.0, size=k)
        x_true[supp] = signs * mags

    if raw_y is not None:
        y = _parse_float_vector(raw_y, "y", CS_MAX_M, lo=-1e6, hi=1e6)
        if y.shape[0] != m:
            raise CodingTheoryOracleError(f"'y' length {y.shape[0]} != m={m}.")
        noise_l2 = float(np.linalg.norm(y - Phi @ x_true)) if x_true is not None else 0.0
    else:
        assert x_true is not None
        y_clean = Phi @ x_true
        if noise_std > 0.0:
            eta = rng.normal(0.0, noise_std, size=m)
            y = y_clean + eta
            noise_l2 = float(np.linalg.norm(eta))
        else:
            y = y_clean
            noise_l2 = 0.0

    true_support_list = sorted(int(i) for i in np.nonzero(np.abs(x_true) > 1e-9)[0]) if x_true is not None else None
    diag = compute_mutual_coherence_and_rip(
        Phi, k, true_support=true_support_list, rip_samples=rip_samples, seed=seed
    )

    # Support threshold
    raw_st = params.get("support_threshold")
    bp_supp_thresh = _assert_float_range(raw_st, 1e-10, 1.0, "support_threshold") if raw_st is not None else 1e-4

    # LASSO regularization parameter lambda
    if "lasso_lambda" in params and params["lasso_lambda"] is not None:
        lam = _assert_float_range(params["lasso_lambda"], 1e-8, 1e3, "lasso_lambda")
    else:
        col_norm_mean = float(np.mean(np.linalg.norm(Phi, axis=0)))
        if noise_std > 0.0:
            # Universal Candes-Plan / Donoho-Johnstone threshold calibrated to column norm
            lam = max(1e-6, 1.15 * noise_std * col_norm_mean * math.sqrt(2.0 * math.log(float(n))))
        else:
            lam_max = float(np.max(np.abs(Phi.T @ y)))
            lam = max(1e-6, 1e-4 * lam_max)

    # Baseline minimum-l2-norm least-squares solution Phi^+ y for comparison
    x_ls_baseline = sp_linalg.lstsq(Phi, y)[0]
    ls_l2_err = float(np.linalg.norm(x_ls_baseline - x_true)) if x_true is not None else None

    meas_snr_db: float | None = None
    if x_true is not None and noise_l2 > 1e-15:
        sig_l2 = float(np.linalg.norm(Phi @ x_true))
        if sig_l2 > 1e-15:
            meas_snr_db = float(20.0 * math.log10(sig_l2 / noise_l2))

    k_log_term = float(k) * math.log(max(float(n) / float(max(k, 1)), 1.0001))
    oversamp_ratio = float(m) / max(k_log_term, 1e-12)

    out: dict[str, Any] = {
        "ok": True,
        "action": "compressed_sensing_l1_recovery",
        "problem": {
            "m": int(m),
            "n": int(n),
            "k": int(k),
            "compression_ratio": float(m) / float(n),
            "undersampling_factor": float(n) / float(m),
            "oversampling_ratio_k_log_n_over_k": float(oversamp_ratio),
            "ensemble": ensemble,
            "noise_std": float(noise_std),
            "noise_l2_norm": float(noise_l2),
            "measurement_snr_db": meas_snr_db,
        },
        "sensing_diagnostics": diag,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if solver in ("admm_bp", "both", "all"):
        bp_res = solve_admm_basis_pursuit(
            Phi, y, rho=admm_rho, alpha=admm_alpha, max_iter=admm_max_iter, tol=admm_tol
        )
        x_bp = bp_res["x_hat"]
        bp_dict: dict[str, Any] = {
            "converged": bp_res["converged"],
            "iterations": bp_res["iterations"],
            "final_rho": bp_res["final_rho"],
            "primal_residual": bp_res["primal_residual"],
            "dual_residual": bp_res["dual_residual"],
            "measurement_residual_l2": bp_res["measurement_residual_l2"],
            "l1_norm_recovered": bp_res["l1_norm_recovered"],
            "l1_norm_true": float(np.sum(np.abs(x_true))) if x_true is not None else None,
            "kkt_certificate": bp_res["kkt_certificate"],
            "x_hat": [float(v) for v in x_bp],
        }
        if x_true is not None:
            bp_dict["recovery_metrics"] = _evaluate_recovery_metrics(x_bp, x_true, bp_supp_thresh)
        out["admm_basis_pursuit"] = bp_dict

    if solver in ("fista_lasso", "both", "all"):
        fl_res = solve_fista_lasso(Phi, y, lam, max_iter=fista_max_iter, tol=fista_tol)
        x_fl = fl_res["x_hat"]
        fl_supp_thresh = (
            bp_supp_thresh
            if raw_st is not None
            else (max(1e-3, 0.1 * float(np.max(np.abs(x_fl)))) if noise_std > 0.0 else 1e-3)
        )
        fl_dict: dict[str, Any] = {
            "converged": fl_res["converged"],
            "iterations": fl_res["iterations"],
            "restarts": fl_res["restarts"],
            "lipschitz_L": fl_res["lipschitz_L"],
            "lasso_lambda": fl_res["lasso_lambda"],
            "objective_value": fl_res["objective_value"],
            "measurement_residual_l2": fl_res["measurement_residual_l2"],
            "kkt_subdifferential_residual": fl_res["kkt_subdifferential_residual"],
            "kkt_verified": fl_res["kkt_verified"],
            "x_hat": [float(v) for v in x_fl],
        }
        if x_true is not None:
            rec_m = _evaluate_recovery_metrics(x_fl, x_true, fl_supp_thresh)
            # Optional debiased refit on recovered support (reported separately from raw LASSO)
            s_rec = rec_m["recovered_support"]
            x_deb = np.zeros(n, dtype=np.float64)
            if 0 < len(s_rec) <= m:
                x_deb[s_rec] = sp_linalg.lstsq(Phi[:, s_rec], y)[0]
            rec_m["debiased_l2_error"] = float(np.linalg.norm(x_deb - x_true))
            rec_m["debiased_linf_error"] = float(np.max(np.abs(x_deb - x_true)))
            rec_m["ls_baseline_l2_error"] = float(ls_l2_err) if ls_l2_err is not None else None
            if ls_l2_err is not None and rec_m["l2_error"] > 1e-15:
                rec_m["denoising_gain_vs_ls"] = float(ls_l2_err / rec_m["l2_error"])
            else:
                rec_m["denoising_gain_vs_ls"] = None
            if noise_l2 > 1e-15:
                rec_m["stability_ratio_l2_over_noise"] = float(rec_m["l2_error"] / noise_l2)
                rec_m["debiased_stability_ratio_l2_over_noise"] = float(rec_m["debiased_l2_error"] / noise_l2)
            else:
                rec_m["stability_ratio_l2_over_noise"] = None
                rec_m["debiased_stability_ratio_l2_over_noise"] = None
            fl_dict["recovery_metrics"] = rec_m
        out["fista_lasso"] = fl_dict

    if solver in ("ista_lasso", "all"):
        is_res = solve_ista_lasso(Phi, y, lam, max_iter=fista_max_iter, tol=fista_tol)
        x_is = is_res["x_hat"]
        is_supp_thresh = (
            bp_supp_thresh
            if raw_st is not None
            else (max(1e-3, 0.1 * float(np.max(np.abs(x_is)))) if noise_std > 0.0 else 1e-3)
        )
        is_dict: dict[str, Any] = {
            "converged": is_res["converged"],
            "iterations": is_res["iterations"],
            "lipschitz_L": is_res["lipschitz_L"],
            "lasso_lambda": is_res["lasso_lambda"],
            "objective_value": is_res["objective_value"],
            "measurement_residual_l2": is_res["measurement_residual_l2"],
            "kkt_subdifferential_residual": is_res["kkt_subdifferential_residual"],
            "kkt_verified": is_res["kkt_verified"],
            "x_hat": [float(v) for v in x_is],
        }
        if x_true is not None:
            is_dict["recovery_metrics"] = _evaluate_recovery_metrics(x_is, x_true, is_supp_thresh)
        out["ista_lasso"] = is_dict

    return out


# ===========================================================================
# OPENAI FUNCTION-CALLING TOOL SCHEMA & UNIFIED FAIL-CLOSED DISPATCHER
# ===========================================================================


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": MODULE_NAME,
            "description": (
                "Wave-42A Tool #123 / Super-Engine #77: Exact Information & Coding Theory "
                "(GF(256) Reed-Solomon Berlekamp-Massey/Chien/Forney, Sparse LDPC Sum-Product "
                "LLR Belief Propagation, Shannon Capacity / Blahut-Arimoto / Coding Bounds) "
                "& Compressed Sensing (ADMM Basis Pursuit, FISTA LASSO, Mutual Coherence & RIP) Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Coding theory, information theory, or compressed sensing action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter object (flat top-level keys also accepted).",
                    },
                    "n": {"type": "integer", "minimum": 3, "maximum": 256},
                    "k": {"type": "integer", "minimum": 1, "maximum": 253},
                    "m": {"type": "integer", "minimum": 4, "maximum": 255},
                    "code_preset": {
                        "type": "string",
                        "enum": list(_LDPC_PRESETS),
                    },
                    "channel": {"type": "string", "enum": ["awgn", "bsc"]},
                    "snr_db": {"type": "number", "minimum": -10.0, "maximum": 30.0},
                    "bsc_p": {"type": "number", "minimum": 1e-6, "maximum": 0.499999},
                    "ensemble": {
                        "type": "string",
                        "enum": ["gaussian", "bernoulli", "partial_dct", "custom"],
                    },
                    "solver": {
                        "type": "string",
                        "enum": ["admm_bp", "fista_lasso", "ista_lasso", "both", "all"],
                    },
                    "noise_std": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


CODING_THEORY_CS_TOOL_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = CODING_THEORY_CS_TOOL_SCHEMA
TOOL_SCHEMA = CODING_THEORY_CS_TOOL_SCHEMA


def _extract_action_and_subparams(raw_input: Any) -> tuple[str, dict[str, Any]]:
    """Strictly parse and validate incoming payload using `_PARAMS_UNSET` sentinel contract."""
    if raw_input is _PARAMS_UNSET:
        raise CodingTheoryOracleError("Missing params payload; expected a dict or JSON object with 'action'.")
    if raw_input is None:
        raise CodingTheoryOracleError("params must be a dict or JSON object string, not None.")

    if isinstance(raw_input, str):
        if len(raw_input.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
            raise CodingTheoryOracleError(f"JSON payload exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).")
        if not raw_input.strip():
            raise CodingTheoryOracleError("Empty JSON string payload; expected JSON object with 'action'.")
        parsed = json.loads(raw_input)
        if not isinstance(parsed, dict):
            raise CodingTheoryOracleError("JSON payload must decode to a JSON object.")
        root = parsed
    elif isinstance(raw_input, Mapping):
        root = dict(raw_input)
    else:
        raise CodingTheoryOracleError(
            f"params must be a dict or JSON object string, got {type(raw_input).__name__}."
        )

    _validate_input_structure(root)

    action_raw = root.get("action") if "action" in root else root.get("mode")
    if not isinstance(action_raw, str) or not action_raw.strip():
        raise CodingTheoryOracleError(f"Missing or invalid 'action'. Valid actions: {list(VALID_ACTIONS)}")
    action = action_raw.strip()
    if action not in VALID_ACTIONS:
        raise CodingTheoryOracleError(f"Unknown action {action!r}. Valid actions: {list(VALID_ACTIONS)}")

    if "params" in root:
        sub_raw = root["params"]
        if sub_raw is None:
            raise CodingTheoryOracleError("Nested 'params' must be a dict or JSON object string, not None.")
        if isinstance(sub_raw, str):
            if len(sub_raw.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
                raise CodingTheoryOracleError("Nested JSON params exceed MAX_JSON_ARG_BYTES.")
            sub_parsed = json.loads(sub_raw) if sub_raw.strip() else {}
            if not isinstance(sub_parsed, dict):
                raise CodingTheoryOracleError("Nested JSON params must decode to a JSON object.")
            sub_dict = sub_parsed
        elif isinstance(sub_raw, Mapping):
            sub_dict = dict(sub_raw)
        else:
            raise CodingTheoryOracleError(
                f"Nested 'params' must be a dict or JSON object string, got {type(sub_raw).__name__}."
            )
        extra_top = {k for k in root if k not in ("action", "mode", "params")}
        if extra_top:
            raise CodingTheoryOracleError(
                f"Unexpected top-level keys {sorted(extra_top)} alongside nested 'params'."
            )
    else:
        sub_dict = {k: v for k, v in root.items() if k not in ("action", "mode")}

    _validate_input_structure(sub_dict)
    return action, sub_dict


def run_coding_theory_compressed_sensing_oracle(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed entry point for Tool #123 / Super-Engine #77."""
    global _DEFAULT_CERT_CACHE
    action: str | None = None
    try:
        action, p_dict = _extract_action_and_subparams(params)
        if action == "reed_solomon_gf256_codec":
            res = reed_solomon_gf256_codec_action(p_dict)
        elif action == "ldpc_belief_propagation_and_shannon":
            res = ldpc_belief_propagation_and_shannon_action(p_dict)
        elif action == "compressed_sensing_l1_recovery":
            res = compressed_sensing_l1_recovery_action(p_dict)
        else:
            _assert_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_coding_theory_cs_oracle")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_coding_theory_cs_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_coding_theory_cs_oracle",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }
        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (
        CodingTheoryOracleError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        ZeroDivisionError,
        json.JSONDecodeError,
        np.linalg.LinAlgError,
        sp_linalg.LinAlgError,
    ) as exc:
        return _error_response(str(exc), action=action, code="VALIDATION_ERROR")


def run_tool(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Standard lab tool alias delegating to `run_coding_theory_compressed_sensing_oracle`."""
    return run_coding_theory_compressed_sensing_oracle(params)


def execute_tool(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Secondary standard lab alias."""
    return run_coding_theory_compressed_sensing_oracle(params)


# ===========================================================================
# 12-INVARIANT TAMPER-EVIDENT SHA-256 CERTIFICATION SUITE
# ===========================================================================


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_for_strict_json(payload)
    payload_canonical = json.dumps(clean_payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    payload_sha256 = hashlib.sha256(payload_canonical.encode("utf-8")).hexdigest()

    envelope_core: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    env_canonical = json.dumps(envelope_core, allow_nan=False, sort_keys=True, separators=(",", ":"))
    envelope_core["receipt_sha256"] = hashlib.sha256(env_canonical.encode("utf-8")).hexdigest()
    return envelope_core


def verify_coding_theory_cs_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time SHA-256 integrity verification of a certification receipt."""
    try:
        file_sha256: str | None = None
        file_bytes: int | None = None
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        stored_p_sha = str(doc.get("payload_sha256", ""))
        stored_r_sha = str(doc.get("receipt_sha256", ""))
        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Receipt missing payload object."}

        p_canon = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
        calc_p_sha = hashlib.sha256(p_canon.encode("utf-8")).hexdigest()
        env_no_rsha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        r_canon = json.dumps(env_no_rsha, allow_nan=False, sort_keys=True, separators=(",", ":"))
        calc_r_sha = hashlib.sha256(r_canon.encode("utf-8")).hexdigest()

        p_ok = hmac.compare_digest(stored_p_sha, calc_p_sha)
        r_ok = hmac.compare_digest(stored_r_sha, calc_r_sha)
        os_ok = (
            isinstance(doc.get("owner_sovereign"), Mapping)
            and doc["owner_sovereign"].get("base_weight_mutation") == 0.0
        )
        valid = bool(p_ok and r_ok and os_ok)
        out: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": p_ok,
            "receipt_sha256_match": r_ok,
            "owner_sovereign_ok": os_ok,
            "payload_sha256": stored_p_sha,
            "receipt_sha256": stored_r_sha,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return {"valid": False, "error": str(exc)}


def certify_coding_theory_cs_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full 12-invariant certification suite (< 4.0s) and optionally seal JSON receipt."""
    t_start = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: Exhaustive GF(256) field axioms & 65,536-pair multiplication table parity
    ax = verify_gf256_field_axioms(seed=seed)
    checks["inv01_gf256_field_axioms_and_exhaustive_mul_table"] = bool(ax["all_axioms_passed"])
    summary["gf256_exhaustive_65536_mismatches"] = ax["exhaustive_65536_mul_mismatches"]

    # INV 02: RS(31, 23) (t=4) full 0..t adversarial sweep (100% zero-bit-error) & >t detection
    r_rs31 = reed_solomon_gf256_codec_action({
        "n": 31, "k": 23, "num_errors": 4, "sweep_errors": True, "trials_per_weight": 5, "seed": seed,
    })
    sw31 = r_rs31["sweep_report"]
    checks["inv02_rs_31_23_exact_recovery_0_to_t_and_gt_t_detection"] = bool(
        r_rs31["systematic_verified"]
        and r_rs31["codeword_syndromes_zero"]
        and r_rs31["decoding"]["exact_codeword_recovered"]
        and r_rs31["decoding"]["bit_errors_after"] == 0
        and sw31["within_capacity_recovery_rate"] == 1.0
        and sw31["within_capacity_total_bit_errors_after"] == 0
        and sw31["over_capacity_detection_rate"] == 1.0
    )
    summary["rs31_within_cap_recovery_rate"] = sw31["within_capacity_recovery_rate"]
    summary["rs31_over_cap_detection_rate"] = sw31["over_capacity_detection_rate"]

    # INV 03: NASA CCSDS RS(255, 223) (t=16) exact 16-byte recovery (fcr=0 & fcr=1) & 17-byte detection
    r_rs255_ok = reed_solomon_gf256_codec_action({
        "n": 255, "k": 223, "fcr": 0, "num_errors": 16, "seed": seed,
    })
    r_rs255_fcr1 = reed_solomon_gf256_codec_action({
        "n": 255, "k": 223, "fcr": 1, "num_errors": 16, "seed": seed + 1,
    })
    r_rs255_over = reed_solomon_gf256_codec_action({
        "n": 255, "k": 223, "fcr": 0, "num_errors": 17, "seed": seed + 2,
    })
    checks["inv03_rs_255_223_ccsds_t16_exact_and_t17_detection"] = bool(
        r_rs255_ok["decoding"]["exact_codeword_recovered"]
        and r_rs255_ok["decoding"]["bit_errors_after"] == 0
        and r_rs255_fcr1["decoding"]["exact_codeword_recovered"]
        and r_rs255_fcr1["decoding"]["bit_errors_after"] == 0
        and r_rs255_over["decoding"]["uncorrectable_detected"]
        and not r_rs255_over["decoding"]["decoding_succeeded"]
    )
    summary["rs255_t16_bit_errors_before"] = r_rs255_ok["decoding"]["bit_errors_before"]
    summary["rs255_t16_bit_errors_after"] = r_rs255_ok["decoding"]["bit_errors_after"]
    summary["rs255_t17_uncorrectable_detected"] = r_rs255_over["decoding"]["uncorrectable_detected"]

    # INV 04: LDPC & Hamming GF(2) orthogonality H G^T = 0 and girth >= 6 (zero 4-cycles)
    r_ham = ldpc_belief_propagation_and_shannon_action({
        "code_preset": "hamming_7_4", "channel": "awgn", "snr_db": 4.0, "n_frames": 80, "max_iter": 25, "seed": seed,
    })
    r_ldpc96 = ldpc_belief_propagation_and_shannon_action({
        "code_preset": "ldpc_qc_96_50", "channel": "awgn", "snr_db": 4.0, "n_frames": 80, "max_iter": 40, "seed": seed,
    })
    r_ldpc66 = ldpc_belief_propagation_and_shannon_action({
        "code_preset": "ldpc_qc_66_35", "channel": "awgn", "snr_db": 4.0, "n_frames": 40, "max_iter": 40, "seed": seed,
    })
    checks["inv04_ldpc_gf2_orthogonality_and_girth6_structure"] = bool(
        r_ham["code"]["parity_check_orthogonality_zero"]
        and r_ham["code"]["k"] == 4
        and r_ldpc96["code"]["parity_check_orthogonality_zero"]
        and r_ldpc96["code"]["girth_at_least_6"]
        and r_ldpc96["code"]["four_cycle_count"] == 0
        and r_ldpc96["code"]["min_dv"] == 3
        and r_ldpc96["code"]["max_dc"] == 6
        and r_ldpc66["code"]["parity_check_orthogonality_zero"]
        and r_ldpc66["code"]["girth_at_least_6"]
    )
    summary["ldpc96_k"] = r_ldpc96["code"]["k"]
    summary["ldpc96_four_cycles"] = r_ldpc96["code"]["four_cycle_count"]

    # INV 05: Sum-Product LLR BP over AWGN: exact syndrome H x_hat = 0 & strict BER reduction
    bp_ham = r_ham["belief_propagation"]
    bp_96 = r_ldpc96["belief_propagation"]
    checks["inv05_ldpc_sum_product_bp_awgn_syndrome_and_ber_drop"] = bool(
        bp_ham["strict_ber_reduction"]
        and bp_ham["max_residual_syndrome_weight_converged"] == 0
        and bp_96["strict_ber_reduction"]
        and bp_96["ber_reduction_factor"] >= 5.0
        and bp_96["syndrome_zero_rate"] >= 0.85
        and bp_96["max_residual_syndrome_weight_converged"] == 0
    )
    summary["ldpc96_awgn_uncoded_ber"] = bp_96["uncoded_hard_ber"]
    summary["ldpc96_awgn_decoded_ber"] = bp_96["decoded_ber"]
    summary["ldpc96_awgn_ber_reduction"] = bp_96["ber_reduction_factor"]
    summary["ldpc96_awgn_syndrome_zero_rate"] = bp_96["syndrome_zero_rate"]

    # INV 06: Sum-Product LLR BP over BSC(p=0.04): exact syndrome & strict BER reduction
    r_ldpc_bsc = ldpc_belief_propagation_and_shannon_action({
        "code_preset": "ldpc_qc_96_50", "channel": "bsc", "bsc_p": 0.04, "n_frames": 80, "max_iter": 40, "seed": seed,
    })
    bp_bsc = r_ldpc_bsc["belief_propagation"]
    checks["inv06_ldpc_sum_product_bp_bsc_syndrome_and_ber_drop"] = bool(
        bp_bsc["strict_ber_reduction"]
        and bp_bsc["ber_reduction_factor"] >= 3.0
        and bp_bsc["syndrome_zero_rate"] >= 0.80
        and bp_bsc["max_residual_syndrome_weight_converged"] == 0
    )
    summary["ldpc96_bsc_uncoded_ber"] = bp_bsc["uncoded_hard_ber"]
    summary["ldpc96_bsc_decoded_ber"] = bp_bsc["decoded_ber"]
    summary["ldpc96_bsc_ber_reduction"] = bp_bsc["ber_reduction_factor"]

    # INV 07: Exact Shannon Capacities & Blahut-Arimoto parity (BSC, BEC, Z-channel, AWGN)
    sh = r_ldpc_bsc["shannon_capacity"]
    awgn_expected = 0.5 * math.log2(1.0 + 10.0 ** (4.0 / 10.0))
    awgn_err = abs(sh["awgn"]["capacity_real_bits_per_use"] - awgn_expected)
    checks["inv07_shannon_capacity_and_blahut_arimoto_bsc_bec_z_awgn"] = bool(
        sh["bsc"]["converged"]
        and sh["bsc"]["abs_error"] < 1e-10
        and sh["bsc"]["duality_gap_bits"] < 1e-10
        and sh["bec"]["converged"]
        and sh["bec"]["abs_error"] < 1e-10
        and sh["bec"]["duality_gap_bits"] < 1e-10
        and sh["z_channel"]["converged"]
        and sh["z_channel"]["abs_error"] < 1e-10
        and sh["z_channel"]["optimal_p1_abs_error"] < 1e-5
        and sh["z_channel"]["duality_gap_bits"] < 1e-10
        and awgn_err < 1e-14
    )
    summary["ba_bsc_abs_err"] = sh["bsc"]["abs_error"]
    summary["ba_bec_abs_err"] = sh["bec"]["abs_error"]
    summary["ba_z_channel_abs_err"] = sh["z_channel"]["abs_error"]
    summary["ba_z_channel_capacity_bits"] = sh["z_channel"]["blahut_arimoto_capacity_bits"]

    # INV 08: Exact Singleton, Hamming (sphere-packing) & Gilbert-Varshamov coding bounds
    b_ham7 = compute_classical_coding_bounds(7, 3, q=2, k_ref=4)
    b_golay23 = compute_classical_coding_bounds(23, 7, q=2, k_ref=12)
    b_rs255 = compute_classical_coding_bounds(255, 33, q=256, k_ref=223)
    checks["inv08_coding_bounds_singleton_hamming_gilbert_varshamov"] = bool(
        b_ham7["bound_ordering_verified"]
        and b_ham7["reference_code_check"]["is_perfect_hamming_tight"]
        and b_golay23["bound_ordering_verified"]
        and b_golay23["reference_code_check"]["is_perfect_hamming_tight"]
        and b_rs255["bound_ordering_verified"]
        and b_rs255["reference_code_check"]["is_mds_singleton_tight"]
        and b_rs255["singleton"]["max_k"] == 223
    )
    summary["golay23_hamming_k_real"] = b_golay23["hamming_sphere_packing"]["max_k_real"]
    summary["rs255_singleton_max_k"] = b_rs255["singleton"]["max_k"]

    # INV 09: Compressed Sensing ADMM Basis Pursuit exact noiseless recovery (< 1e-6), 100% F1, KKT, Welch & RIP
    r_cs_gauss = compressed_sensing_l1_recovery_action({
        "n": 128, "m": 52, "k": 8, "ensemble": "gaussian", "solver": "admm_bp", "noise_std": 0.0, "seed": seed,
    })
    r_cs_dct = compressed_sensing_l1_recovery_action({
        "n": 128, "m": 52, "k": 8, "ensemble": "partial_dct", "solver": "admm_bp", "noise_std": 0.0, "seed": seed + 1,
    })
    bp_g = r_cs_gauss["admm_basis_pursuit"]
    bp_d = r_cs_dct["admm_basis_pursuit"]
    checks["inv09_cs_admm_bp_noiseless_exact_recovery_and_kkt"] = bool(
        bp_g["converged"]
        and bp_g["kkt_certificate"]["kkt_verified"]
        and bp_g["recovery_metrics"]["linf_error"] < 1e-6
        and bp_g["recovery_metrics"]["support_f1"] == 1.0
        and bp_g["recovery_metrics"]["exact_support_recovered"]
        and r_cs_gauss["sensing_diagnostics"]["welch_bound_satisfied"]
        and bp_d["converged"]
        and bp_d["kkt_certificate"]["kkt_verified"]
        and bp_d["recovery_metrics"]["linf_error"] < 1e-6
        and bp_d["recovery_metrics"]["support_f1"] == 1.0
        and r_cs_dct["sensing_diagnostics"]["welch_bound_satisfied"]
    )
    summary["cs_admm_gaussian_linf_err"] = bp_g["recovery_metrics"]["linf_error"]
    summary["cs_admm_dct_linf_err"] = bp_d["recovery_metrics"]["linf_error"]
    summary["cs_gaussian_mutual_coherence"] = r_cs_gauss["sensing_diagnostics"]["mutual_coherence"]
    summary["cs_gaussian_welch_lb"] = r_cs_gauss["sensing_diagnostics"]["welch_lower_bound"]
    summary["cs_gaussian_emp_rip_delta_k"] = r_cs_gauss["sensing_diagnostics"]["empirical_rip_delta_k"]

    # INV 10: Compressed Sensing FISTA LASSO noisy recovery stability, 100% support F1 & KKT
    r_cs_noisy = compressed_sensing_l1_recovery_action({
        "n": 128, "m": 64, "k": 6, "ensemble": "gaussian", "solver": "fista_lasso",
        "noise_std": 0.02, "seed": seed + 3,
    })
    fl_n = r_cs_noisy["fista_lasso"]
    fl_rm = fl_n["recovery_metrics"]
    checks["inv10_cs_fista_lasso_noise_stability_and_support_f1"] = bool(
        fl_n["kkt_verified"]
        and fl_rm["support_f1"] == 1.0
        and fl_rm["exact_support_recovered"]
        and fl_rm["denoising_gain_vs_ls"] is not None
        and fl_rm["denoising_gain_vs_ls"] > 3.0
        and fl_rm["debiased_stability_ratio_l2_over_noise"] is not None
        and fl_rm["debiased_stability_ratio_l2_over_noise"] < 2.0
    )
    summary["cs_fista_noisy_l2_err"] = fl_rm["l2_error"]
    summary["cs_fista_noisy_debiased_l2_err"] = fl_rm["debiased_l2_error"]
    summary["cs_fista_noisy_support_f1"] = fl_rm["support_f1"]
    summary["cs_fista_noisy_denoising_gain_vs_ls"] = fl_rm["denoising_gain_vs_ls"]
    summary["cs_fista_kkt_residual"] = fl_n["kkt_subdifferential_residual"]

    # INV 11: Fuzzer-proof fail-closed sentinel, malformed inputs, NaN/Inf, caps & strict finite JSON
    adversarial_cases = [
        run_coding_theory_compressed_sensing_oracle(),
        run_coding_theory_compressed_sensing_oracle(None),
        run_coding_theory_compressed_sensing_oracle(12345),
        run_coding_theory_compressed_sensing_oracle(["bad"]),
        run_coding_theory_compressed_sensing_oracle("{truncated"),
        run_coding_theory_compressed_sensing_oracle({"action": "unknown_xyz"}),
        run_coding_theory_compressed_sensing_oracle({"action": "reed_solomon_gf256_codec", "params": None}),
        run_coding_theory_compressed_sensing_oracle({"action": "reed_solomon_gf256_codec", "n": True}),
        run_coding_theory_compressed_sensing_oracle({"action": "reed_solomon_gf256_codec", "n": 300}),
        run_coding_theory_compressed_sensing_oracle({"action": "reed_solomon_gf256_codec", "n": 31, "k": 24}),
        run_coding_theory_compressed_sensing_oracle({"action": "ldpc_belief_propagation_and_shannon", "snr_db": float("nan")}),
        run_coding_theory_compressed_sensing_oracle({"action": "compressed_sensing_l1_recovery", "noise_std": float("inf")}),
        run_coding_theory_compressed_sensing_oracle({"action": "certify_coding_theory_cs_oracle", "out_path": "../../../../etc/passwd"}),
    ]
    fuzz_all_clean = True
    for resp in adversarial_cases:
        if not isinstance(resp, dict) or resp.get("ok") is not False or not resp.get("error"):
            fuzz_all_clean = False
            break
        json.dumps(resp, allow_nan=False)
    checks["inv11_fuzzer_proof_fail_closed_and_strict_finite_json"] = fuzz_all_clean

    # INV 12: Determinism, OpenAI tool schema & owner-sovereign zero mutation
    schema = get_openai_tool_schema()
    d_rs_a = run_tool({"action": "reed_solomon_gf256_codec", "n": 31, "k": 23, "num_errors": 4, "seed": seed})
    d_rs_b = run_tool({"action": "reed_solomon_gf256_codec", "n": 31, "k": 23, "num_errors": 4, "seed": seed})
    d_cs_a = run_tool({"action": "compressed_sensing_l1_recovery", "n": 64, "m": 28, "k": 4, "solver": "admm_bp", "seed": seed})
    d_cs_b = run_tool({"action": "compressed_sensing_l1_recovery", "n": 64, "m": 28, "k": 4, "solver": "admm_bp", "seed": seed})
    det_ok = (
        schema.get("type") == "function"
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and d_rs_a.get("ok") is True
        and d_rs_a == d_rs_b
        and d_cs_a.get("ok") is True
        and d_cs_a == d_cs_b
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
    )
    checks["inv12_determinism_tool_schema_and_owner_sovereign"] = bool(det_ok)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary["base_weight_mutation"] = 0.0
    summary["elapsed_ms"] = elapsed_ms

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "seed": seed,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_receipt(payload)

    if out_path is not None:
        p = Path(out_path)
        if not p.is_absolute():
            p = LAB_ROOT / p
        p = _validate_safe_out_path(p)
        assert p is not None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ===========================================================================
# CLI ENTRYPOINT (`--out`, `--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ===========================================================================


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-42A — Tool #123 / Super-Engine #77: GF(256) Reed-Solomon, "
            "LDPC Sum-Product Belief Propagation, Shannon/Blahut-Arimoto & Compressed Sensing Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full 12-invariant certification.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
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
        verdict = verify_coding_theory_cs_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = run_coding_theory_compressed_sensing_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_coding_theory_cs_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None or args.command == "certify":
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_coding_theory_cs_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_coding_theory_cs_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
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
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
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
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "CodingTheoryOracleError",
    "owner_sovereign_contract",
    "GF256_PRIM_POLY",
    "GF256_ALPHA",
    "GF_EXP",
    "GF_LOG",
    "gf256_mul_direct",
    "gf_add",
    "gf_sub",
    "gf_mul",
    "gf_inv",
    "gf_div",
    "gf_pow",
    "verify_gf256_field_axioms",
    "rs_generator_poly_desc",
    "rs_encode_systematic",
    "rs_compute_syndromes",
    "rs_berlekamp_massey",
    "rs_chien_search",
    "rs_forney_magnitudes",
    "rs_decode",
    "reed_solomon_gf256_codec_action",
    "build_hamming_parity_check",
    "build_qc_ldpc_3_6",
    "get_ldpc_preset_matrix",
    "gf2_nullspace_generator",
    "analyze_tanner_graph",
    "ldpc_sum_product_bp_decode_batch",
    "binary_entropy_bits",
    "q_ary_entropy",
    "shannon_capacity_bsc",
    "shannon_capacity_bec",
    "shannon_capacity_awgn_real",
    "shannon_capacity_z_channel",
    "blahut_arimoto_capacity",
    "compute_classical_coding_bounds",
    "ldpc_belief_propagation_and_shannon_action",
    "build_sensing_matrix",
    "compute_mutual_coherence_and_rip",
    "solve_admm_basis_pursuit",
    "solve_ista_lasso",
    "solve_fista_lasso",
    "compressed_sensing_l1_recovery_action",
    "get_openai_tool_schema",
    "CODING_THEORY_CS_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "run_coding_theory_compressed_sensing_oracle",
    "run_tool",
    "execute_tool",
    "verify_coding_theory_cs_receipt",
    "certify_coding_theory_cs_oracle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
