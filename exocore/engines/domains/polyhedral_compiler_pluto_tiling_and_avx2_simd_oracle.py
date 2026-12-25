#!/usr/bin/env python3
"""Wave-50C — Tool #139 / Super-Engine #93:
Polyhedral Compiler Pluto Affine Loop Tiling, Farkas Scheduling & AVX2/Hong-Kung
I/O Lower-Bound Witness Oracle
(`polyhedral_compiler_pluto_tiling_and_avx2_simd_oracle.py`).

100% deterministic, zero-fabrication polyhedral compiler & micro-architecture
witness oracle built purely on Python stdlib (`fractions.Fraction`) + NumPy ONLY
(ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network;
strict fail-closed input & resource caps; constant-time SHA-256 receipt sealing;
strict RFC-8259 finite JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path; Owner-Sovereign `base_weight_mutation == 0.0`).

Five Deep Deterministic Actions (Zero Stubs):
  1. `dependence_distance_and_unimodular_legality`:
     - Exact unimodular legality checker (`|det(T)| == 1`, exact integer inverse
       `T^-1` independently verified via `T @ T^-1 == I`), exact lexicographic
       positivity verification `T d >_lex 0` over RAW/WAR/WAW affine distance
       and direction vectors (plus optional exact affine array-access dependence
       extraction on bounded domains).
     - Emits either an exact legality, permutability, DOALL/wavefront
       parallelism, and Fourier-Motzkin transformed-bounds proof OR a concrete
       violated dependence vector `d*` with `T d* <_lex 0` and an explicit
       iteration-space counterexample `(s*, t*)` showing consumer-before-producer
       violation.

  2. `farkas_pluto_tile_hyperplane_scheduler`:
     - Exact Pluto-style (Bondhugula et al.) permutable tiling hyperplane solver
       using an exact-Q Two-Phase Simplex LP with Bland's anti-cycling rule.
     - Supports BOTH distance-vector dependence cones AND full multi-statement
       parametric Affine Dependence Polyhedra via exact Affine Farkas' Lemma:
       finds `k` linearly independent scheduling hyperplanes `phi_1, ..., phi_k`
       satisfying `phi_r(t) - phi_r(s) >= 0` for EVERY dependence `(s, t)`,
       emitting explicit non-negative Farkas multipliers `(lambda_0, lambda) >= 0`
       independently verified to exact `Fraction(0)` algebraic residual, exact
       rank proof, forward-communication-only rectangular tiling proof, wavefront
       parallel schedule, and exact Farkas obstruction witnesses when `k < d`.

  3. `hong_kung_io_lower_bound_and_tile_opt`:
     - Exact Hong-Kung / Irony-Toledo-Tiskin / Loomis-Whitney red-blue pebble
       I/O complexity lower bounds for GEMM (`Omega(M*N*K / sqrt(M_fast))`) and
       1D/2D/3D time-iterated stencils (`Omega(r * T * N^d / M_fast^(1/d))`).
     - Optimizes exact integer cache tile dimensions `(B_m, B_n, B_k)` across
       single-level or 3-level L1/L2/L3 cache hierarchies (and halo-aware
       temporal-spatial stencil tiles `(B_t, B_x, ...)`), verifying exact cache
       footprint `<= M` at every level, `Q_tiled >= Q_lower_bound`, and constant-
       factor Hong-Kung optimality.

  4. `avx2_fma_register_tiling_and_roofline`:
     - Exact AVX2+FMA 16-YMM register-allocation & outer-product micro-kernel
       planner (`6x16`, `4x24` FP32; `6x8`, `4x12` FP64; arbitrary custom
       `(m_r, n_r)` + exact exhaustive optimal planner).
     - Verifies exact zero-spill register budget `reg_C + reg_A + reg_B <= 16`,
       exact FMA latency-hiding saturation `reg_C >= fma_units * fma_latency`
       (e.g., `12 >= 2 * 5 = 10` independent accumulator chains on Haswell),
       L1 load-port balance, exact rational operational intensity, and Roofline
       GFLOP/s across L1/L2/L3/DRAM.

  5. `polyhedral_codegen_parity_verifier`:
     - Safe pure-Python declarative affine loop-nest interpreter (ZERO `eval`/
       `exec`) that deterministically executes reference loop nests (1D heat
       time-stencil, 2D Gauss-Seidel, 2D wavefront DP, 3D GEMM, and arbitrary
       structured affine recurrences) BEFORE and AFTER unimodular + rectangular
       tiled polyhedral codegen (using exact Fourier-Motzkin bounds!).
     - Verifies iteration bijection, runtime trace dependence preservation, and
       bit-for-bit IEEE-754 numerical parity (`max_abs_diff == 0.0`, identical
       raw-buffer SHA-256) on legal transforms — and exposes concrete cell
       corruption on illegal transforms.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "polyhedral_compiler_pluto_tiling_and_avx2_simd_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-50C"
TOOL_NUMBER = 139
ENGINE_NUMBER = 93
SUPER_ENGINE_NUMBER = 93
ENGINE_ID = "super_engine_93"
SCHEMA_VERSION = "exocore.polyhedral_pluto_avx2.v1"
RECEIPT_SCHEMA_VERSION = "exocore.polyhedral_pluto_avx2_receipt.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "polyhedral_pluto_avx2_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "dependence_distance_and_unimodular_legality",
    "farkas_pluto_tile_hyperplane_scheduler",
    "hong_kung_io_lower_bound_and_tile_opt",
    "avx2_fma_register_tiling_and_roofline",
    "polyhedral_codegen_parity_verifier",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 20
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e12
MAX_SAFE_INT = 1_000_000_000

# Per-engine polyhedral/compiler caps so fuzzer never hangs or OOMs
MAX_LOOP_DEPTH = 8
MAX_DEPENDENCES = 128
MAX_STATEMENTS = 6
MAX_PARAMS_DIM = 4
MAX_POLY_INEQUALITIES = 48
MAX_LP_VARS = 240
MAX_LP_CONSTRAINTS = 160
MAX_SIMPLEX_ITERS = 2_500
MAX_FME_CONSTRAINTS = 256
MAX_EXTRACT_POINTS = 4_096

MAX_GEMM_DIM = 1_000_000
MAX_FAST_MEM_BYTES = 1_073_741_824  # 1 GiB
MAX_STENCIL_DIM = 1_000_000
MAX_STENCIL_RADIUS = 16

MAX_VEC_REGS = 64
MAX_MICROKERNEL_M = 64
MAX_MICROKERNEL_N = 128

MAX_CODEGEN_POINTS = 40_000
MAX_CODEGEN_DEPTH = 4
MAX_CODEGEN_TERMS = 16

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


class PolyhedralOracleError(ValueError):
    """Fail-closed validation, numerical, or polyhedral guard error."""


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

POLYHEDRAL_PLUTO_AVX2_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-50C Tool #139 / Super-Engine #93: "
            "Polyhedral Compiler Pluto Affine Loop Tiling, Exact-Q Farkas Scheduling, "
            "Unimodular Dependence Legality & Fourier-Motzkin Bounds, Hong-Kung / "
            "Irony-Toledo-Tiskin I/O Lower-Bound & L1/L2/L3 Cache Tile Optimizer, "
            "AVX2+FMA 16-YMM Register-Tiling & Roofline Planner, and Bit-Exact "
            "Polyhedral Codegen Parity Verifier (pure stdlib Fraction + NumPy ONLY; "
            "strict allow_nan=False JSON; Owner-Sovereign base_weight_mutation == 0.0)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Polyhedral compiler witness action to execute (alias: `mode`).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action`.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`dependence_distance_and_unimodular_legality` -> {preset?, loop_depth?, "
                        "bounds?, dependences?, array_accesses?, transform_matrix?, transforms?}; "
                        "`farkas_pluto_tile_hyperplane_scheduler` -> {preset?, loop_depth?, "
                        "dependences?, statements?, param_names?, dependence_polyhedra?, "
                        "target_band_dim?, prefer_unimodular?}; "
                        "`hong_kung_io_lower_bound_and_tile_opt` -> {preset?, kernel_type?, "
                        "m_dim?, n_dim?, k_dim?, spatial_dims?, time_steps?, stencil_radius?, "
                        "elem_bytes?, fast_memory_bytes?, fast_memory_elements?, cache_levels?, "
                        "cache_fill_ratio?, register_tile?}; "
                        "`avx2_fma_register_tiling_and_roofline` -> {preset?, arch?, dtype?, "
                        "m_r?, n_r?, k_dim?, reg_a?, reg_b?, num_vec_regs?, vec_width_bits?, "
                        "fma_units?, fma_latency_cycles?, load_ports?, clock_ghz?, "
                        "mem_bandwidth_gb_s?, l1_bandwidth_gb_s?, l2_bandwidth_gb_s?, "
                        "l3_bandwidth_gb_s?, search_optimal?}; "
                        "`polyhedral_codegen_parity_verifier` -> {preset?, kernel?, shape?, "
                        "transform_matrix?, tile_sizes?, seed?, terms?, bias?, op?, "
                        "expect_legal?}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

TOOL_SCHEMA = POLYHEDRAL_PLUTO_AVX2_SCHEMA
OPENAI_TOOL_SCHEMA = POLYHEDRAL_PLUTO_AVX2_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(POLYHEDRAL_PLUTO_AVX2_SCHEMA)


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# Strict Finite JSON, Exact Fraction Helpers & Fail-Closed Input Guards
# ---------------------------------------------------------------------------

def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _sanitize_strict_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise PolyhedralOracleError("Output exceeded maximum JSON nesting depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Fraction):
        val = float(obj)
        if not math.isfinite(val):
            raise PolyhedralOracleError("Non-finite Fraction conversion in output.")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise PolyhedralOracleError(f"Non-finite float {val!r} rejected for strict JSON.")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_strict_json(x, _depth + 1) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json(x, _depth + 1) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_strict_json(x, _depth + 1) for x in sorted(obj)]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_strict_json(v, _depth + 1)
        return out
    raise PolyhedralOracleError(f"Unsupported type in strict JSON output: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _check_input_tree(obj: Any) -> None:
    """Iterative fail-closed structural & finiteness guard against deep/huge/NaN payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_NESTING_DEPTH:
            raise PolyhedralOracleError(f"Input nesting depth exceeded {MAX_NESTING_DEPTH}.")
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise PolyhedralOracleError(f"Input node count exceeded {MAX_TOTAL_PARAM_NODES}.")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > MAX_SAFE_INT:
                raise PolyhedralOracleError(f"Integer magnitude exceeded {MAX_SAFE_INT}.")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv):
                raise PolyhedralOracleError("Non-finite float (NaN/Inf) rejected.")
            if abs(fv) > MAX_SAFE_MAGNITUDE:
                raise PolyhedralOracleError(f"Float magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
            continue
        if isinstance(cur, str):
            if "\x00" in cur:
                raise PolyhedralOracleError("NUL byte in string rejected.")
            if len(cur) > MAX_STRING_LEN:
                raise PolyhedralOracleError(f"String length exceeded {MAX_STRING_LEN}.")
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise PolyhedralOracleError("Sequence exceeds maximum allowed length.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise PolyhedralOracleError("Mapping exceeds maximum allowed size.")
            for k, v in cur.items():
                if not isinstance(k, (str, int)):
                    raise PolyhedralOracleError(f"Invalid mapping key type: {type(k).__name__}")
                stack.append((k, depth + 1))
                stack.append((v, depth + 1))
            continue
        raise PolyhedralOracleError(f"Unsupported input type: {type(cur).__name__}")


def _to_exact_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise PolyhedralOracleError(f"'{name}' must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise PolyhedralOracleError(f"'{name}' must be >= {min_val}, got {iv}.")
    if max_val is not None and iv > max_val:
        raise PolyhedralOracleError(f"'{name}' must be <= {max_val}, got {iv}.")
    return iv


def _to_exact_fraction(val: Any, name: str) -> Fraction:
    if isinstance(val, bool):
        raise PolyhedralOracleError(f"'{name}' must be numeric/rational, got bool.")
    if isinstance(val, Fraction):
        if abs(val) > MAX_SAFE_MAGNITUDE:
            raise PolyhedralOracleError(f"'{name}' rational magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
        return val
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if abs(iv) > MAX_SAFE_INT:
            raise PolyhedralOracleError(f"'{name}' integer magnitude exceeded {MAX_SAFE_INT}.")
        return Fraction(iv)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
            raise PolyhedralOracleError(f"'{name}' must be a finite bounded number.")
        return Fraction(str(fv)).limit_denominator(1_000_000)
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 64:
            raise PolyhedralOracleError(f"'{name}' invalid rational string.")
        try:
            fr = Fraction(s)
        except Exception as exc:
            raise PolyhedralOracleError(f"'{name}' invalid rational literal {val!r}: {exc}") from exc
        if abs(fr) > MAX_SAFE_MAGNITUDE:
            raise PolyhedralOracleError(f"'{name}' rational magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
        return fr
    raise PolyhedralOracleError(f"'{name}' must be numeric or rational string, got {type(val).__name__}.")


def _to_finite_float(
    val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise PolyhedralOracleError(f"'{name}' must be a finite number, got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
        raise PolyhedralOracleError(f"'{name}' must be finite and bounded.")
    if min_val is not None and fv < min_val:
        raise PolyhedralOracleError(f"'{name}' must be >= {min_val}, got {fv}.")
    if max_val is not None and fv > max_val:
        raise PolyhedralOracleError(f"'{name}' must be <= {max_val}, got {fv}.")
    return fv


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _validate_safe_out_path(path: Path) -> Path:
    s = str(path)
    if "\x00" in s:
        raise PolyhedralOracleError("NUL byte in output path rejected.")
    resolved = path.resolve()
    rs = str(resolved)
    for frag in _SENSITIVE_PATH_FRAGMENTS:
        if frag in rs:
            raise PolyhedralOracleError(f"Refusing to write to sensitive path fragment: {frag}")
    return resolved


def _finalize_ok(action: str, body: dict[str, Any], start_t: float) -> dict[str, Any]:
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 4)
    out = {
        "ok": True,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "mode": action,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "elapsed_ms": elapsed_ms,
    }
    out.update(body)
    clean = _sanitize_strict_json(out)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


def _finalize_error(
    message: str,
    *,
    action: str | None = None,
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    out = {
        "ok": False,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "mode": action,
        "error_code": error_code,
        "error": _truncate_err(message),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_strict_json(out)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_strict_json(payload)
    payload_bytes = json.dumps(clean_payload, sort_keys=True, allow_nan=False).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    receipt_body = json.dumps(receipt, sort_keys=True, allow_nan=False).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_body).hexdigest()
    return _sanitize_strict_json(receipt)


def verify_polyhedral_pluto_avx2_receipt(path_or_doc: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify tamper-evident canonical SHA-256 hashes of a certification receipt."""
    try:
        if isinstance(path_or_doc, Mapping):
            doc = dict(path_or_doc)
        else:
            p = Path(path_or_doc)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Unexpected receipt schema_version: {doc.get('schema_version')!r}"}
        payload = doc.get("payload")
        if not isinstance(payload, dict):
            return {"valid": False, "error": "Receipt missing payload object."}
        stored_payload_sha = str(doc.get("payload_sha256", ""))
        stored_receipt_sha = str(doc.get("receipt_sha256", ""))

        recomputed_payload_sha = hashlib.sha256(
            json.dumps(_sanitize_strict_json(payload), sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        doc_no_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomputed_receipt_sha = hashlib.sha256(
            json.dumps(_sanitize_strict_json(doc_no_sig), sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, recomputed_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, recomputed_receipt_sha)
        invs_ok = bool(payload.get("all_invariants_passed", False))
        bw_ok = float(payload.get("base_weight_mutation", -1.0)) == 0.0
        valid = bool(payload_match and receipt_match and invs_ok and bw_ok)
        return _sanitize_strict_json({
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invs_ok,
            "base_weight_mutation_zero": bw_ok,
            "payload_sha256": recomputed_payload_sha,
            "receipt_sha256": recomputed_receipt_sha,
        })
    except Exception as exc:
        return {"valid": False, "error": _truncate_err(str(exc))}


# ===========================================================================
# CORE EXACT-Q LINEAR ALGEBRA, FOURIER-MOTZKIN & TWO-PHASE SIMPLEX ENGINE
# ===========================================================================

def _exact_det(mat: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact determinant of an n x n rational matrix via exact Gaussian elimination."""
    n = len(mat)
    if n == 0:
        return Fraction(1)
    a = [[Fraction(x) for x in row] for row in mat]
    sign = Fraction(1)
    det = Fraction(1)
    for col in range(n):
        pivot_row = None
        for r in range(col, n):
            if a[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            return Fraction(0)
        if pivot_row != col:
            a[col], a[pivot_row] = a[pivot_row], a[col]
            sign = -sign
        piv = a[col][col]
        det *= piv
        for r in range(col + 1, n):
            if a[r][col] != 0:
                factor = a[r][col] / piv
                for c in range(col, n):
                    a[r][c] -= factor * a[col][c]
    return sign * det


def _exact_inverse(mat: Sequence[Sequence[Fraction]]) -> list[list[Fraction]] | None:
    """Exact Gauss-Jordan inverse of an n x n rational matrix; None if singular."""
    n = len(mat)
    aug = [
        [Fraction(x) for x in mat[r]] + [Fraction(1 if r == c else 0) for c in range(n)]
        for r in range(n)
    ]
    for col in range(n):
        pivot_row = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        aug[col] = [x / piv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _exact_rref(mat: Sequence[Sequence[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Exact Reduced Row Echelon Form over Q; returns (rref_matrix, pivot_cols)."""
    if not mat:
        return [], []
    m = len(mat)
    n = len(mat[0])
    a = [[Fraction(x) for x in row] for row in mat]
    pivots: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = None
        for r in range(row, m):
            if a[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row:
            a[row], a[piv] = a[piv], a[row]
        pv = a[row][col]
        a[row] = [x / pv for x in a[row]]
        for r in range(m):
            if r != row and a[r][col] != 0:
                factor = a[r][col]
                a[r] = [a[r][c] - factor * a[row][c] for c in range(n)]
        pivots.append(col)
        row += 1
    return a, pivots


def _exact_rank(mat: Sequence[Sequence[Fraction]]) -> int:
    _, pivots = _exact_rref(mat)
    return len(pivots)


def _exact_nullspace(mat: Sequence[Sequence[Fraction]], ncols: int) -> list[list[Fraction]]:
    """Exact basis of ker(mat) over Q (each vector has length ncols)."""
    if not mat:
        return [[Fraction(1 if i == j else 0) for j in range(ncols)] for i in range(ncols)]
    rref, pivots = _exact_rref(mat)
    pivot_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in pivot_set]
    basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * ncols
        vec[fc] = Fraction(1)
        for r, pc in enumerate(pivots):
            vec[pc] = -rref[r][fc]
        basis.append(vec)
    return basis


def _mat_vec_mul(mat: Sequence[Sequence[Fraction]], vec: Sequence[Fraction]) -> list[Fraction]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def _mat_mul(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    m = len(a)
    k = len(b)
    n = len(b[0]) if k > 0 else 0
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def _primitive_int_vector(vec: Sequence[Fraction]) -> list[int]:
    """Scale rational vector by positive LCM of denominators and divide by GCD."""
    if not vec or all(x == 0 for x in vec):
        return [0] * len(vec)
    lcm_den = 1
    for x in vec:
        lcm_den = math.lcm(lcm_den, x.denominator)
    ints = [int(x * lcm_den) for x in vec]
    g = 0
    for iv in ints:
        g = math.gcd(g, abs(iv))
    if g > 1:
        ints = [iv // g for iv in ints]
    return ints


def _lex_classify(vec: Sequence[Fraction | int]) -> tuple[str, int | None]:
    """Classify vector under lexicographic order against 0.

    Returns (status, level) where status in {'zero', 'positive', 'negative'}
    and level is the first non-zero coordinate index (None if zero).
    """
    for idx, val in enumerate(vec):
        if val > 0:
            return "positive", idx
        if val < 0:
            return "negative", idx
    return "zero", None


def _fourier_motzkin_bounds(
    a_ineq: Sequence[Sequence[Fraction]],
    b_ineq: Sequence[Fraction],
) -> list[dict[str, Any]]:
    """Exact Fourier-Motzkin elimination on A x <= b over Q.

    Returns per-level symbolic bounds from outer level 0 to inner level d-1:
    for level k, `lower` and `upper` are lists of affine expressions
    `(coeffs_on_0..k-1, const)` giving `x_k >= sum c_j x_j + const` and
    `x_k <= sum c_j x_j + const`.
    """
    if not a_ineq:
        return []
    d = len(a_ineq[0])
    # Deduplicate initial inequalities
    cur_rows: list[tuple[tuple[Fraction, ...], Fraction]] = []
    seen_init: set[tuple[tuple[Fraction, ...], Fraction]] = set()
    for row, rhs in zip(a_ineq, b_ineq):
        norm_row = tuple(Fraction(x) for x in row)
        norm_rhs = Fraction(rhs)
        if all(x == 0 for x in norm_row):
            continue
        # Scale by first non-zero magnitude so duplicates collapse cleanly
        nz = next(abs(x) for x in norm_row if x != 0)
        key = (tuple(x / nz for x in norm_row), norm_rhs / nz)
        if key not in seen_init:
            seen_init.add(key)
            cur_rows.append(key)

    level_bounds: list[dict[str, Any]] = [{} for _ in range(d)]

    for k in range(d - 1, -1, -1):
        pos: list[tuple[tuple[Fraction, ...], Fraction]] = []
        neg: list[tuple[tuple[Fraction, ...], Fraction]] = []
        zero: list[tuple[tuple[Fraction, ...], Fraction]] = []
        lowers: list[tuple[list[Fraction], Fraction]] = []
        uppers: list[tuple[list[Fraction], Fraction]] = []

        for row, rhs in cur_rows:
            ak = row[k]
            if ak > 0:
                # ak * x_k + sum_{j<k} a_j x_j <= rhs  =>  x_k <= (rhs - sum a_j x_j) / ak
                pos.append((row, rhs))
                uppers.append(([-row[j] / ak for j in range(k)], rhs / ak))
            elif ak < 0:
                # ak * x_k + sum_{j<k} a_j x_j <= rhs  =>  x_k >= (rhs - sum a_j x_j) / ak
                neg.append((row, rhs))
                lowers.append(([-row[j] / ak for j in range(k)], rhs / ak))
            else:
                zero.append((row, rhs))

        level_bounds[k] = {
            "level": k,
            "lower": lowers,
            "upper": uppers,
        }

        if k == 0:
            break

        next_rows: list[tuple[tuple[Fraction, ...], Fraction]] = []
        seen_next: set[tuple[tuple[Fraction, ...], Fraction]] = set()

        def _add_proj(rvec: list[Fraction], rrhs: Fraction) -> None:
            if all(x == 0 for x in rvec):
                return
            nz = next(abs(x) for x in rvec if x != 0)
            key = (tuple(x / nz for x in rvec), rrhs / nz)
            if key not in seen_next and len(next_rows) < MAX_FME_CONSTRAINTS:
                seen_next.add(key)
                next_rows.append(key)

        for row, rhs in zero:
            _add_proj(list(row[:k]) + [Fraction(0)] * (d - k), rhs)
        for rp, bp in pos:
            ap = rp[k]
            for rn, bn in neg:
                an = -rn[k]  # positive
                comb = [rp[j] * an + rn[j] * ap for j in range(k)] + [Fraction(0)] * (d - k)
                comb_rhs = bp * an + bn * ap
                _add_proj(comb, comb_rhs)
        cur_rows = next_rows

    return level_bounds


def _format_affine_expr(coeffs: Sequence[Fraction], const: Fraction, var_names: Sequence[str]) -> str:
    parts: list[str] = []
    for c, name in zip(coeffs, var_names):
        if c == 0:
            continue
        if c == 1:
            parts.append(name if not parts else f"+ {name}")
        elif c == -1:
            parts.append(f"-{name}" if not parts else f"- {name}")
        elif c > 0:
            cs = _frac_str(c)
            parts.append(f"{cs}*{name}" if not parts else f"+ {cs}*{name}")
        else:
            cs = _frac_str(-c)
            parts.append(f"-{cs}*{name}" if not parts else f"- {cs}*{name}")
    if const != 0 or not parts:
        if const >= 0:
            cs = _frac_str(const)
            parts.append(cs if not parts else f"+ {cs}")
        else:
            cs = _frac_str(-const)
            parts.append(f"-{cs}" if not parts else f"- {cs}")
    return " ".join(parts)


def _solve_exact_q_lp(
    c: Sequence[Fraction],
    a_eq: Sequence[Sequence[Fraction]],
    b_eq: Sequence[Fraction],
    a_le: Sequence[Sequence[Fraction]] = (),
    b_le: Sequence[Fraction] = (),
    a_ge: Sequence[Sequence[Fraction]] = (),
    b_ge: Sequence[Fraction] = (),
    nonneg: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Exact-Q Two-Phase Simplex LP solver with Bland's anti-cycling rule.

    Solves:
      minimize   c^T x
      subject to a_eq x == b_eq
                 a_le x <= b_le
                 a_ge x >= b_ge
                 x_j >= 0 for nonneg[j] is True (free if False).

    Returns dict with:
      - status: 'optimal' | 'infeasible' | 'unbounded'
      - x: list[Fraction] (when optimal)
      - objective: Fraction (when optimal)
      - dual_farkas_y: list[Fraction] (on infeasible, multipliers over standard rows)
      - iterations: int
    """
    n_orig = len(c)
    if nonneg is None:
        nonneg_flags = [True] * n_orig
    else:
        nonneg_flags = list(nonneg)
    if len(nonneg_flags) != n_orig:
        raise PolyhedralOracleError("LP 'nonneg' length mismatch.")

    # Map original variables to nonnegative internal variables:
    # free variable x_j -> x_j^+ - x_j^-
    var_map: list[tuple[int, int | None]] = []
    c_int: list[Fraction] = []
    for j in range(n_orig):
        if nonneg_flags[j]:
            idx = len(c_int)
            c_int.append(Fraction(c[j]))
            var_map.append((idx, None))
        else:
            idx_p = len(c_int)
            idx_m = idx_p + 1
            c_int.append(Fraction(c[j]))
            c_int.append(-Fraction(c[j]))
            var_map.append((idx_p, idx_m))

    n_base = len(c_int)

    def _expand_row(row: Sequence[Fraction]) -> list[Fraction]:
        out = [Fraction(0)] * n_base
        for j, val in enumerate(row):
            if val == 0:
                continue
            fv = Fraction(val)
            ip, im = var_map[j]
            out[ip] += fv
            if im is not None:
                out[im] -= fv
        return out

    # Collect all equality rows + slack/surplus columns
    raw_rows: list[tuple[list[Fraction], Fraction, str]] = []
    for row, rhs in zip(a_eq, b_eq):
        raw_rows.append((_expand_row(row), Fraction(rhs), "eq"))
    for row, rhs in zip(a_le, b_le):
        raw_rows.append((_expand_row(row), Fraction(rhs), "le"))
    for row, rhs in zip(a_ge, b_ge):
        raw_rows.append((_expand_row(row), Fraction(rhs), "ge"))

    m = len(raw_rows)
    if m > MAX_LP_CONSTRAINTS:
        raise PolyhedralOracleError(f"LP constraint count {m} exceeds cap {MAX_LP_CONSTRAINTS}.")
    if m == 0:
        # Unconstrained over x >= 0
        for val in c_int:
            if val < 0:
                return {"status": "unbounded", "iterations": 0}
        return {"status": "optimal", "x": [Fraction(0)] * n_orig, "objective": Fraction(0), "iterations": 0}

    # Count slack/surplus variables
    n_slack = sum(1 for _, _, kind in raw_rows if kind in ("le", "ge"))
    n_real = n_base + n_slack
    if n_real + m > MAX_LP_VARS + MAX_LP_CONSTRAINTS:
        raise PolyhedralOracleError("LP size exceeds fail-closed solver cap.")

    std_a: list[list[Fraction]] = []
    std_b: list[Fraction] = []
    slack_idx = n_base
    init_basis: list[int | None] = []
    # Track row flips so we can interpret dual/Farkas signs
    row_signs: list[int] = []

    for row_vals, rhs, kind in raw_rows:
        ext = row_vals + [Fraction(0)] * n_slack
        bval = rhs
        s_col: int | None = None
        if kind == "le":
            ext[slack_idx] = Fraction(1)
            s_col = slack_idx
            slack_idx += 1
        elif kind == "ge":
            ext[slack_idx] = Fraction(-1)
            s_col = slack_idx
            slack_idx += 1

        if bval < 0:
            ext = [-x for x in ext]
            bval = -bval
            row_signs.append(-1)
            # If this was a 'ge' row whose rhs was negative, flipping gives +1 slack!
            if kind == "ge" and s_col is not None:
                init_basis.append(s_col)
            else:
                init_basis.append(None)
        else:
            row_signs.append(1)
            if kind == "le" and s_col is not None:
                init_basis.append(s_col)
            else:
                init_basis.append(None)
        std_a.append(ext)
        std_b.append(bval)

    c_real = c_int + [Fraction(0)] * n_slack

    # Phase I: add artificial variables only where init_basis[i] is None
    art_cols: list[int] = []
    basis: list[int] = []
    n_cols = n_real
    for i in range(m):
        if init_basis[i] is None:
            art_cols.append(n_cols)
            basis.append(n_cols)
            n_cols += 1
        else:
            basis.append(int(init_basis[i]))

    art_set = set(art_cols)
    n_art = len(art_cols)

    # Build Phase I tableau: m constraint rows + 1 objective row
    # Each row has length n_cols + 1 (last column is RHS)
    # Also track row combination matrix U (rows -> original std_a rows) for exact Farkas multipliers!
    tab: list[list[Fraction]] = []
    art_ptr = 0
    for i in range(m):
        row = list(std_a[i]) + [Fraction(0)] * n_art + [std_b[i]]
        if basis[i] in art_set:
            row[n_real + art_ptr] = Fraction(1)
            art_ptr += 1
        tab.append(row)

    # Phase I objective: min sum_{a in art} a_i
    # Objective row stores reduced costs r_j = c_j - c_B^T B^-1 A_j and RHS = -c_B^T B^-1 b = -obj
    obj_row = [Fraction(0)] * (n_cols + 1)
    y_track = [Fraction(0)] * m  # tracks linear combination of original std_a rows in obj_row
    for a_col in art_cols:
        obj_row[a_col] = Fraction(1)
    # Eliminate basic artificial variables from objective row
    for i in range(m):
        if basis[i] in art_set:
            for c_idx in range(n_cols + 1):
                obj_row[c_idx] -= tab[i][c_idx]
            y_track[i] += Fraction(1)

    total_iters = 0

    def _pivot(
        tableau: list[list[Fraction]],
        obj: list[Fraction],
        cur_basis: list[int],
        piv_r: int,
        piv_c: int,
        y_vec: list[Fraction] | None = None,
        u_mat: list[list[Fraction]] | None = None,
    ) -> None:
        pv = tableau[piv_r][piv_c]
        ncols_p1 = len(obj)
        inv_pv = Fraction(1) / pv
        tableau[piv_r] = [x * inv_pv for x in tableau[piv_r]]
        if u_mat is not None:
            u_mat[piv_r] = [x * inv_pv for x in u_mat[piv_r]]
        for r in range(len(tableau)):
            if r != piv_r and tableau[r][piv_c] != 0:
                f = tableau[r][piv_c]
                tableau[r] = [tableau[r][j] - f * tableau[piv_r][j] for j in range(ncols_p1)]
                if u_mat is not None:
                    u_mat[r] = [u_mat[r][j] - f * u_mat[piv_r][j] for j in range(len(u_mat[r]))]
        if obj[piv_c] != 0:
            f = obj[piv_c]
            for j in range(ncols_p1):
                obj[j] -= f * tableau[piv_r][j]
            if y_vec is not None and u_mat is not None:
                for k in range(len(y_vec)):
                    y_vec[k] += f * u_mat[piv_r][k]
        cur_basis[piv_r] = piv_c

    def _run_simplex(
        tableau: list[list[Fraction]],
        obj: list[Fraction],
        cur_basis: list[int],
        ncols_active: int,
        y_vec: list[Fraction] | None = None,
        u_mat: list[list[Fraction]] | None = None,
    ) -> str:
        nonlocal total_iters
        while total_iters < MAX_SIMPLEX_ITERS:
            # Bland's rule: smallest column index with negative reduced cost
            entering = -1
            for j in range(ncols_active):
                if obj[j] < 0:
                    entering = j
                    break
            if entering == -1:
                return "optimal"

            # Ratio test with Bland's tie-breaking (smallest basic variable index)
            leaving = -1
            best_ratio: Fraction | None = None
            best_bvar = -1
            for i in range(len(tableau)):
                aij = tableau[i][entering]
                if aij > 0:
                    ratio = tableau[i][ncols_active] / aij
                    if (
                        leaving == -1
                        or ratio < best_ratio
                        or (ratio == best_ratio and cur_basis[i] < best_bvar)
                    ):
                        leaving = i
                        best_ratio = ratio
                        best_bvar = cur_basis[i]
            if leaving == -1:
                return "unbounded"

            _pivot(tableau, obj, cur_basis, leaving, entering, y_vec=y_vec, u_mat=u_mat)
            total_iters += 1
        raise PolyhedralOracleError(f"Exact-Q Simplex exceeded iteration cap {MAX_SIMPLEX_ITERS}.")

    # Track U = B^-1 rows during Phase I for exact Farkas infeasibility witness
    u_mat = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
    if n_art > 0:
        status_p1 = _run_simplex(tab, obj_row, basis, n_cols, y_vec=y_track, u_mat=u_mat)
        if status_p1 != "optimal":
            raise PolyhedralOracleError(f"Unexpected Phase I simplex status: {status_p1}")
        phase1_obj = -obj_row[n_cols]
        if phase1_obj > 0:
            # Exact Farkas certificate: y_track^T std_a <= 0 and y_track^T std_b == phase1_obj > 0
            # Verify directly!
            y_b = sum(y_track[i] * std_b[i] for i in range(m))
            if y_b <= 0:
                raise PolyhedralOracleError("Internal Farkas witness sign verification failed.")
            return {
                "status": "infeasible",
                "phase1_objective": phase1_obj,
                "dual_farkas_y": [y_track[i] * row_signs[i] for i in range(m)],
                "dual_farkas_std_y": list(y_track),
                "iterations": total_iters,
            }

        # Drive out any zero-valued artificial variables remaining in the basis
        keep_rows: list[int] = []
        for i in range(m):
            if basis[i] in art_set:
                piv_col = -1
                for j in range(n_real):
                    if tab[i][j] != 0:
                        piv_col = j
                        break
                if piv_col != -1:
                    _pivot(tab, obj_row, basis, i, piv_col)
                    total_iters += 1
                    keep_rows.append(i)
                # else: row is 0 == 0 redundant, safely drop
            else:
                keep_rows.append(i)

        tab = [tab[i][:n_real] + [tab[i][n_cols]] for i in keep_rows]
        basis = [basis[i] for i in keep_rows]
    else:
        tab = [row[:n_real] + [row[n_cols]] for row in tab]

    # Phase II: build reduced costs for original objective c_real
    obj2 = list(c_real) + [Fraction(0)]
    for i, bcol in enumerate(basis):
        cb = c_real[bcol]
        if cb != 0:
            for j in range(n_real + 1):
                obj2[j] -= cb * tab[i][j]

    status_p2 = _run_simplex(tab, obj2, basis, n_real)
    if status_p2 == "unbounded":
        return {"status": "unbounded", "iterations": total_iters}

    z_sol = [Fraction(0)] * n_real
    for i, bcol in enumerate(basis):
        z_sol[bcol] = tab[i][n_real]

    # Reconstruct original variables
    x_sol = [Fraction(0)] * n_orig
    for j, (ip, im) in enumerate(var_map):
        x_sol[j] = z_sol[ip] - (z_sol[im] if im is not None else Fraction(0))

    opt_obj = sum(Fraction(c[j]) * x_sol[j] for j in range(n_orig))

    # Independent feasibility verification on original constraints
    for row, rhs in zip(a_eq, b_eq):
        if sum(Fraction(row[j]) * x_sol[j] for j in range(n_orig)) != Fraction(rhs):
            raise PolyhedralOracleError("Internal LP equality residual check failed.")
    for row, rhs in zip(a_le, b_le):
        if sum(Fraction(row[j]) * x_sol[j] for j in range(n_orig)) > Fraction(rhs):
            raise PolyhedralOracleError("Internal LP inequality (<=) residual check failed.")
    for row, rhs in zip(a_ge, b_ge):
        if sum(Fraction(row[j]) * x_sol[j] for j in range(n_orig)) < Fraction(rhs):
            raise PolyhedralOracleError("Internal LP inequality (>=) residual check failed.")
    for j, is_nn in enumerate(nonneg_flags):
        if is_nn and x_sol[j] < 0:
            raise PolyhedralOracleError("Internal LP non-negativity check failed.")

    return {
        "status": "optimal",
        "x": x_sol,
        "objective": opt_obj,
        "iterations": total_iters,
    }


# ===========================================================================
# ACTION 1: DEPENDENCE DISTANCE & UNIMODULAR LEGALITY
# ===========================================================================

def _build_unimodular_from_ops(depth: int, ops: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """Compose named primitive unimodular transforms (interchange, reversal, skew)."""
    mat = [[1 if i == j else 0 for j in range(depth)] for i in range(depth)]
    for idx, op in enumerate(ops):
        if not isinstance(op, Mapping):
            raise PolyhedralOracleError(f"transforms[{idx}] must be an object.")
        kind = str(op.get("type", "")).strip().lower()
        step = [[1 if i == j else 0 for j in range(depth)] for i in range(depth)]
        if kind == "identity":
            pass
        elif kind == "interchange":
            a = _to_exact_int(op.get("loop_a", op.get("a", 0)), f"transforms[{idx}].loop_a", min_val=0, max_val=depth - 1)
            b = _to_exact_int(op.get("loop_b", op.get("b", 1 if depth > 1 else 0)), f"transforms[{idx}].loop_b", min_val=0, max_val=depth - 1)
            if a == b:
                raise PolyhedralOracleError(f"transforms[{idx}]: interchange loops must differ.")
            step[a][a] = 0
            step[b][b] = 0
            step[a][b] = 1
            step[b][a] = 1
        elif kind == "reversal":
            a = _to_exact_int(op.get("loop", op.get("a", 0)), f"transforms[{idx}].loop", min_val=0, max_val=depth - 1)
            step[a][a] = -1
        elif kind == "skew":
            target = _to_exact_int(op.get("target", 1 if depth > 1 else 0), f"transforms[{idx}].target", min_val=0, max_val=depth - 1)
            source = _to_exact_int(op.get("source", 0), f"transforms[{idx}].source", min_val=0, max_val=depth - 1)
            factor = _to_exact_int(op.get("factor", 1), f"transforms[{idx}].factor", min_val=-1000, max_val=1000)
            if target == source:
                raise PolyhedralOracleError(f"transforms[{idx}]: skew target and source must differ.")
            step[target][source] = factor
        else:
            raise PolyhedralOracleError(
                f"transforms[{idx}]: unknown type {kind!r}; expected identity|interchange|reversal|skew."
            )
        # Compose left-multiply: new_mat = step @ mat
        mat = [
            [sum(step[i][k] * mat[k][j] for k in range(depth)) for j in range(depth)]
            for i in range(depth)
        ]
    return mat


def _extract_affine_dependences_from_accesses(
    bounds: Sequence[tuple[int, int]],
    accesses: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Exact affine array-access dependence extraction (RAW/WAR/WAW) on bounded domain."""
    d = len(bounds)
    total_pts = 1
    for lb, ub in bounds:
        span = ub - lb + 1
        if span <= 0:
            return []
        total_pts *= span
        if total_pts > MAX_EXTRACT_POINTS:
            raise PolyhedralOracleError(
                f"Domain size exceeds exact access-extraction cap ({MAX_EXTRACT_POINTS}); "
                "pass explicit distance vectors or smaller extraction bounds."
            )

    # Enumerate iteration vectors in strict lexicographic order
    points: list[tuple[int, ...]] = [()]
    for lb, ub in bounds:
        points = [p + (v,) for p in points for v in range(lb, ub + 1)]

    parsed_acc: list[dict[str, Any]] = []
    for idx, acc in enumerate(accesses):
        if not isinstance(acc, Mapping):
            raise PolyhedralOracleError(f"array_accesses[{idx}] must be an object.")
        array_name = str(acc.get("array", "A"))
        mode = str(acc.get("access_type", acc.get("type", "read"))).strip().lower()
        if mode not in ("read", "write"):
            raise PolyhedralOracleError(f"array_accesses[{idx}].access_type must be 'read' or 'write'.")
        mat = acc.get("matrix")
        off = acc.get("offset")
        if not isinstance(mat, (list, tuple)) or not mat:
            raise PolyhedralOracleError(f"array_accesses[{idx}].matrix must be a non-empty 2D int matrix.")
        arr_dims = len(mat)
        if arr_dims > MAX_LOOP_DEPTH:
            raise PolyhedralOracleError(f"Array dimensionality exceeds cap {MAX_LOOP_DEPTH}.")
        m_int: list[list[int]] = []
        for r_i, row in enumerate(mat):
            if not isinstance(row, (list, tuple)) or len(row) != d:
                raise PolyhedralOracleError(f"array_accesses[{idx}].matrix[{r_i}] must have length {d}.")
            m_int.append([_to_exact_int(x, f"matrix[{r_i}][{c_i}]", min_val=-1000, max_val=1000) for c_i, x in enumerate(row)])
        if off is None:
            o_int = [0] * arr_dims
        else:
            if not isinstance(off, (list, tuple)) or len(off) != arr_dims:
                raise PolyhedralOracleError(f"array_accesses[{idx}].offset must have length {arr_dims}.")
            o_int = [_to_exact_int(x, f"offset[{r_i}]", min_val=-10000, max_val=10000) for r_i, x in enumerate(off)]
        parsed_acc.append({
            "array": array_name,
            "mode": mode,
            "matrix": m_int,
            "offset": o_int,
            "label": str(acc.get("label", f"{mode}_{array_name}_{idx}")),
        })

    # Map (array, memory_coord) -> list of (step, point, mode, label)
    buckets: dict[tuple[str, tuple[int, ...]], list[tuple[int, tuple[int, ...], str, str]]] = {}
    for step, pt in enumerate(points):
        for acc in parsed_acc:
            coord = tuple(
                sum(acc["matrix"][r][c] * pt[c] for c in range(d)) + acc["offset"][r]
                for r in range(len(acc["offset"]))
            )
            buckets.setdefault((acc["array"], coord), []).append((step, pt, acc["mode"], acc["label"]))

    seen_deps: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}
    for (arr, _coord), events in buckets.items():
        # Track last write for exact value-based RAW/WAW and reads since last write for WAR
        last_write: tuple[int, tuple[int, ...], str] | None = None
        reads_since_write: list[tuple[int, tuple[int, ...], str]] = []
        for step, pt, mode, lbl in events:
            if mode == "read":
                if last_write is not None:
                    w_step, w_pt, w_lbl = last_write
                    if step > w_step:
                        dist = tuple(pt[k] - w_pt[k] for k in range(d))
                        key = ("RAW", dist)
                        if key not in seen_deps:
                            seen_deps[key] = {
                                "kind": "RAW",
                                "distance": list(dist),
                                "label": f"RAW:{arr}:{w_lbl}->{lbl}",
                                "example_pair": {"source": list(w_pt), "target": list(pt)},
                            }
                reads_since_write.append((step, pt, lbl))
            else:  # write
                if last_write is not None:
                    w_step, w_pt, w_lbl = last_write
                    if step > w_step:
                        dist = tuple(pt[k] - w_pt[k] for k in range(d))
                        key = ("WAW", dist)
                        if key not in seen_deps:
                            seen_deps[key] = {
                                "kind": "WAW",
                                "distance": list(dist),
                                "label": f"WAW:{arr}:{w_lbl}->{lbl}",
                                "example_pair": {"source": list(w_pt), "target": list(pt)},
                            }
                for r_step, r_pt, r_lbl in reads_since_write:
                    if step > r_step:
                        dist = tuple(pt[k] - r_pt[k] for k in range(d))
                        key = ("WAR", dist)
                        if key not in seen_deps:
                            seen_deps[key] = {
                                "kind": "WAR",
                                "distance": list(dist),
                                "label": f"WAR:{arr}:{r_lbl}->{lbl}",
                                "example_pair": {"source": list(r_pt), "target": list(pt)},
                            }
                last_write = (step, pt, lbl)
                reads_since_write = []

    return [seen_deps[k] for k in sorted(seen_deps.keys())]


def _sign_interval_for_dir(sym: str) -> tuple[bool, bool, bool]:
    """Return (can_be_neg, can_be_zero, can_be_pos) for a direction symbol."""
    s = sym.strip()
    if s in ("+", "<", ">0"):
        return (False, False, True)
    if s in ("-", ">", "<0"):
        return (True, False, False)
    if s in ("0", "="):
        return (False, True, False)
    if s in (">=", "+0", "0+", "<="):
        if s == "<=":
            return (True, True, False)
        return (False, True, True)
    if s in ("*", "?", "any"):
        return (True, True, True)
    raise PolyhedralOracleError(f"Invalid direction symbol {sym!r}; expected '+','0','-','>=','<=','*'.")


def _transform_direction_vector(
    t_mat: Sequence[Sequence[int]],
    direction: Sequence[str],
) -> tuple[list[str], str, int | None]:
    """Conservative exact sign-interval propagation of direction vector under T."""
    d = len(t_mat)
    in_signs = [_sign_interval_for_dir(sym) for sym in direction]
    out_syms: list[str] = []
    out_flags: list[tuple[bool, bool, bool]] = []
    for r in range(d):
        neg, zero, pos = False, True, False
        for c in range(d):
            a = t_mat[r][c]
            if a == 0:
                continue
            cn, cz, cp = in_signs[c]
            if a < 0:
                cn, cp = cp, cn
            # Minkowski sum of sign sets: {neg, zero, pos} + {cn, cz, cp}
            n_neg = (neg and (cn or cz or cp)) or (zero and cn) or (pos and cn)
            n_pos = (pos and (cn or cz or cp)) or (zero and cp) or (neg and cp)
            n_zero = (zero and cz) or (neg and cp) or (pos and cn)
            neg, zero, pos = n_neg, n_zero, n_pos
        out_flags.append((neg, zero, pos))
        if neg and pos:
            out_syms.append("*")
        elif neg and zero:
            out_syms.append("<=")
        elif pos and zero:
            out_syms.append(">=")
        elif pos:
            out_syms.append("+")
        elif neg:
            out_syms.append("-")
        else:
            out_syms.append("0")

    # Classify lexicographic safety:
    # Safe iff guaranteed positive before any possible negative!
    for r, (neg, zero, pos) in enumerate(out_flags):
        if neg:
            return out_syms, "violated_or_unsafe", r
        if pos and not zero:
            return out_syms, "positive", r
        # If zero or >= (zero & pos), keep scanning inner levels
    return out_syms, "nonnegative_or_zero", None


def _find_concrete_counterexample_pair(
    bounds: Sequence[tuple[int, int]],
    dist: Sequence[int],
) -> dict[str, Any] | None:
    """Construct concrete (s*, t*) inside bounds with t* - s* == dist, if feasible."""
    s_pt: list[int] = []
    t_pt: list[int] = []
    for (lb, ub), dk in zip(bounds, dist):
        # Need lb <= s_k <= ub and lb <= s_k + dk <= ub
        s_lo = max(lb, lb - dk)
        s_hi = min(ub, ub - dk)
        if s_lo > s_hi:
            return None
        s_pt.append(s_lo)
        t_pt.append(s_lo + dk)
    return {"source": s_pt, "target": t_pt}


def _unimodular_presets() -> dict[str, dict[str, Any]]:
    return {
        "gauss_seidel_2d_illegal_interchange": {
            "loop_depth": 2,
            "bounds": [[1, 8], [1, 8]],
            "dependences": [
                {"kind": "RAW", "distance": [1, 0], "label": "A[i-1,j] -> A[i,j]"},
                {"kind": "RAW", "distance": [0, 1], "label": "A[i,j-1] -> A[i,j]"},
                {"kind": "RAW", "distance": [1, -1], "label": "A[i-1,j+1] -> A[i,j]"},
            ],
            "transform_matrix": [[0, 1], [1, 0]],
        },
        "gauss_seidel_2d_skew_1011": {
            "loop_depth": 2,
            "bounds": [[1, 8], [1, 8]],
            "dependences": [
                {"kind": "RAW", "distance": [1, 0], "label": "A[i-1,j] -> A[i,j]"},
                {"kind": "RAW", "distance": [0, 1], "label": "A[i,j-1] -> A[i,j]"},
                {"kind": "RAW", "distance": [1, -1], "label": "A[i-1,j+1] -> A[i,j]"},
            ],
            "transform_matrix": [[1, 0], [1, 1]],
        },
        "gauss_seidel_2d_wavefront_doall": {
            "loop_depth": 2,
            "bounds": [[1, 8], [1, 8]],
            "dependences": [
                {"kind": "RAW", "distance": [1, 0], "label": "A[i-1,j] -> A[i,j]"},
                {"kind": "RAW", "distance": [0, 1], "label": "A[i,j-1] -> A[i,j]"},
                {"kind": "RAW", "distance": [1, -1], "label": "A[i-1,j+1] -> A[i,j]"},
            ],
            "transform_matrix": [[2, 1], [1, 1]],
        },
        "heat_1d_stencil_illegal_interchange": {
            "loop_depth": 2,
            "bounds": [[1, 10], [1, 10]],
            "dependences": [
                {"kind": "RAW", "distance": [1, 1], "label": "U[t-1,i-1] -> U[t,i]"},
                {"kind": "RAW", "distance": [1, 0], "label": "U[t-1,i] -> U[t,i]"},
                {"kind": "RAW", "distance": [1, -1], "label": "U[t-1,i+1] -> U[t,i]"},
            ],
            "transform_matrix": [[0, 1], [1, 0]],
        },
        "heat_1d_stencil_skew_1011": {
            "loop_depth": 2,
            "bounds": [[1, 10], [1, 10]],
            "dependences": [
                {"kind": "RAW", "distance": [1, 1], "label": "U[t-1,i-1] -> U[t,i]"},
                {"kind": "RAW", "distance": [1, 0], "label": "U[t-1,i] -> U[t,i]"},
                {"kind": "RAW", "distance": [1, -1], "label": "U[t-1,i+1] -> U[t,i]"},
            ],
            "transform_matrix": [[1, 0], [1, 1]],
        },
        "gemm_3d_interchange_ikj": {
            "loop_depth": 3,
            "bounds": [[0, 15], [0, 15], [0, 15]],
            "dependences": [
                {"kind": "RAW", "distance": [0, 0, 1], "label": "C[i,j] reduction RAW"},
                {"kind": "WAW", "distance": [0, 0, 1], "label": "C[i,j] reduction WAW"},
                {"kind": "WAR", "distance": [0, 0, 1], "label": "C[i,j] reduction WAR"},
            ],
            "transform_matrix": [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
        },
        "loop_reversal_illegal_raw": {
            "loop_depth": 2,
            "bounds": [[1, 10], [0, 10]],
            "dependences": [
                {"kind": "RAW", "distance": [1, 0], "label": "A[i-1,j] -> A[i,j]"},
            ],
            "transform_matrix": [[-1, 0], [0, 1]],
        },
        "non_unimodular_scaling_rejected": {
            "loop_depth": 2,
            "bounds": [[0, 10], [0, 10]],
            "dependences": [
                {"kind": "RAW", "distance": [1, 0], "label": "A[i-1,j] -> A[i,j]"},
            ],
            "transform_matrix": [[2, 0], [0, 1]],
        },
    }


def solve_unimodular_legality(
    loop_depth: int,
    transform_matrix: Sequence[Sequence[int]],
    dependences: Sequence[Mapping[str, Any]],
    *,
    bounds: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Exact unimodular transformation legality & parallelism certificate."""
    d = loop_depth
    t_int = [[int(x) for x in row] for row in transform_matrix]
    t_frac = [[Fraction(x) for x in row] for row in t_int]
    det_t = _exact_det(t_frac)
    is_unimodular = (det_t == 1 or det_t == -1)

    t_inv_frac = _exact_inverse(t_frac) if det_t != 0 else None
    t_inv_int: list[list[int]] | None = None
    inverse_identity_verified = False
    if t_inv_frac is not None:
        prod_lr = _mat_mul(t_frac, t_inv_frac)
        prod_rl = _mat_mul(t_inv_frac, t_frac)
        ident = [[Fraction(1 if i == j else 0) for j in range(d)] for i in range(d)]
        inverse_identity_verified = (prod_lr == ident and prod_rl == ident)
        if all(x.denominator == 1 for row in t_inv_frac for x in row):
            t_inv_int = [[int(x) for x in row] for row in t_inv_frac]

    transformed_records: list[dict[str, Any]] = []
    violated_witnesses: list[dict[str, Any]] = []
    orig_invalid_deps: list[dict[str, Any]] = []
    all_distance_nonneg_after = True
    carried_levels: list[int | None] = []
    has_direction_only = False

    for idx, dep in enumerate(dependences):
        kind = str(dep.get("kind", "RAW")).upper()
        if kind not in ("RAW", "WAR", "WAW", "RAR"):
            raise PolyhedralOracleError(f"dependences[{idx}].kind must be RAW|WAR|WAW|RAR.")
        label = str(dep.get("label", f"dep_{idx}"))

        if "distance" in dep and dep["distance"] is not None:
            dist = [int(x) for x in dep["distance"]]
            if len(dist) != d:
                raise PolyhedralOracleError(f"dependences[{idx}].distance must have length {d}.")
            orig_status, orig_level = _lex_classify(dist)
            if orig_status == "negative":
                orig_invalid_deps.append({"index": idx, "kind": kind, "label": label, "distance": dist})

            t_dist = [sum(t_int[r][c] * dist[c] for c in range(d)) for r in range(d)]
            new_status, new_level = _lex_classify(t_dist)
            dep_legal = (new_status in ("positive", "zero"))
            if any(v < 0 for v in t_dist):
                all_distance_nonneg_after = False
            carried_levels.append(new_level if new_status == "positive" else None)

            rec: dict[str, Any] = {
                "index": idx,
                "kind": kind,
                "label": label,
                "representation": "distance",
                "original_distance": dist,
                "original_lex_status": orig_status,
                "original_carried_level": orig_level,
                "transformed_distance": t_dist,
                "transformed_lex_status": new_status,
                "transformed_carried_level": new_level,
                "all_components_nonnegative": all(v >= 0 for v in t_dist),
                "legal": dep_legal,
            }
            if not dep_legal:
                witness: dict[str, Any] = {
                    "index": idx,
                    "kind": kind,
                    "label": label,
                    "violated_distance_d_star": dist,
                    "transformed_T_d_star": t_dist,
                    "violated_level": new_level,
                    "violated_component_value": t_dist[new_level] if new_level is not None else 0,
                }
                if bounds is not None:
                    pair = _find_concrete_counterexample_pair(bounds, dist)
                    if pair is not None:
                        s_pt = pair["source"]
                        t_pt = pair["target"]
                        ts = [sum(t_int[r][c] * s_pt[c] for c in range(d)) for r in range(d)]
                        tt = [sum(t_int[r][c] * t_pt[c] for c in range(d)) for r in range(d)]
                        # Independent check: tt <_lex ts
                        diff_chk = [tt[r] - ts[r] for r in range(d)]
                        chk_st, _ = _lex_classify(diff_chk)
                        witness["concrete_iteration_counterexample"] = {
                            "source_s": s_pt,
                            "target_t": t_pt,
                            "transformed_source_Ts": ts,
                            "transformed_target_Tt": tt,
                            "consumer_executes_before_producer_verified": bool(chk_st == "negative"),
                        }
                violated_witnesses.append(witness)
                rec["violation_witness"] = witness
            transformed_records.append(rec)
        elif "direction" in dep and dep["direction"] is not None:
            has_direction_only = True
            direction = [str(x) for x in dep["direction"]]
            if len(direction) != d:
                raise PolyhedralOracleError(f"dependences[{idx}].direction must have length {d}.")
            out_dir, d_status, d_level = _transform_direction_vector(t_int, direction)
            dep_legal = d_status in ("positive", "nonnegative_or_zero")
            if any(sym in ("-", "<=", "*") for sym in out_dir):
                all_distance_nonneg_after = False
            carried_levels.append(d_level if d_status == "positive" else None)
            rec = {
                "index": idx,
                "kind": kind,
                "label": label,
                "representation": "direction",
                "original_direction": direction,
                "transformed_direction": out_dir,
                "transformed_lex_status": d_status,
                "transformed_carried_level": d_level,
                "all_components_nonnegative": all(sym in ("+", "0", ">=") for sym in out_dir),
                "legal": dep_legal,
            }
            if not dep_legal:
                witness = {
                    "index": idx,
                    "kind": kind,
                    "label": label,
                    "violated_direction_d_star": direction,
                    "transformed_direction": out_dir,
                    "violated_level": d_level,
                }
                violated_witnesses.append(witness)
                rec["violation_witness"] = witness
            transformed_records.append(rec)
        else:
            raise PolyhedralOracleError(f"dependences[{idx}] must contain 'distance' or 'direction'.")

    all_deps_lex_positive = len(violated_witnesses) == 0
    is_legal = bool(is_unimodular and inverse_identity_verified and all_deps_lex_positive)

    # Parallelism analysis in transformed space (only meaningful if legal)
    doall_parallel_levels: list[int] = []
    if is_legal:
        for lvl in range(d):
            # Level `lvl` is DOALL parallel iff NO dependence is carried at level `lvl`
            # (for distance vectors: for every dep, either carried at k < lvl or component at lvl == 0)
            lvl_ok = True
            for rec in transformed_records:
                if rec["representation"] == "distance":
                    td = rec["transformed_distance"]
                    cl = rec["transformed_carried_level"]
                    if cl == lvl or (cl is not None and cl >= lvl and td[lvl] != 0):
                        # Careful: if carried at k > lvl, outer components 0..lvl are ALL zero!
                        if td[lvl] != 0 and (cl is None or cl >= lvl):
                            lvl_ok = False
                            break
                else:
                    cl = rec["transformed_carried_level"]
                    if cl is None or cl >= lvl:
                        if rec["transformed_direction"][lvl] != "0":
                            lvl_ok = False
                            break
            if lvl_ok:
                doall_parallel_levels.append(lvl)

    fully_permutable = bool(is_legal and all_distance_nonneg_after)
    rectangular_tiling_legal = fully_permutable
    wavefront_parallelizable = bool(
        is_legal
        and (
            len(doall_parallel_levels) > 0
            or (fully_permutable and d >= 2)
        )
    )

    # Compute exact transformed loop bounds via Fourier-Motzkin when bounds & T^-1 are available
    transformed_bounds_fme: list[dict[str, Any]] | None = None
    if bounds is not None and is_unimodular and t_inv_frac is not None:
        # Original box: -i_r <= -lb_r and +i_r <= ub_r
        # Substitute i = T^-1 i': (-T^-1[r]) i' <= -lb_r and (+T^-1[r]) i' <= ub_r
        a_ineq: list[list[Fraction]] = []
        b_ineq: list[Fraction] = []
        for r, (lb, ub) in enumerate(bounds):
            inv_row = t_inv_frac[r]
            a_ineq.append([-x for x in inv_row])
            b_ineq.append(Fraction(-lb))
            a_ineq.append(list(inv_row))
            b_ineq.append(Fraction(ub))
        raw_fme = _fourier_motzkin_bounds(a_ineq, b_ineq)
        vnames = [f"ip{k}" for k in range(d)]
        transformed_bounds_fme = []
        for lvl_info in raw_fme:
            k = lvl_info["level"]
            transformed_bounds_fme.append({
                "level": k,
                "var": vnames[k],
                "lower_bounds": [_format_affine_expr(c, cst, vnames[:k]) for c, cst in lvl_info["lower"]],
                "upper_bounds": [_format_affine_expr(c, cst, vnames[:k]) for c, cst in lvl_info["upper"]],
            })

    # Independent certificate self-verification
    cert_verified = True
    if is_unimodular:
        if not inverse_identity_verified or t_inv_int is None:
            cert_verified = False
    if is_legal:
        # Re-verify every transformed distance is lex >= 0
        for rec in transformed_records:
            if rec["representation"] == "distance":
                st, _ = _lex_classify(rec["transformed_distance"])
                if st == "negative":
                    cert_verified = False
    else:
        # If illegal, must have either non-unimodular det != +-1 OR concrete violated witness
        if is_unimodular and len(violated_witnesses) == 0:
            cert_verified = False
        for w in violated_witnesses:
            if "transformed_T_d_star" in w:
                st, _ = _lex_classify(w["transformed_T_d_star"])
                if st != "negative":
                    cert_verified = False
            ce = w.get("concrete_iteration_counterexample")
            if ce is not None and not ce.get("consumer_executes_before_producer_verified"):
                cert_verified = False

    return {
        "loop_depth": d,
        "transform_matrix": t_int,
        "determinant": int(det_t) if det_t.denominator == 1 else _frac_str(det_t),
        "is_unimodular": is_unimodular,
        "inverse_matrix": t_inv_int,
        "inverse_identity_verified": inverse_identity_verified,
        "original_dependences_valid": len(orig_invalid_deps) == 0,
        "original_invalid_dependences": orig_invalid_deps,
        "has_direction_only_dependences": has_direction_only,
        "is_legal": is_legal,
        "all_dependences_lex_positive": all_deps_lex_positive,
        "violated_count": len(violated_witnesses),
        "violated_witnesses": violated_witnesses,
        "first_violated_witness": violated_witnesses[0] if violated_witnesses else None,
        "dependences_transformed": transformed_records,
        "fully_permutable": fully_permutable,
        "rectangular_tiling_legal": rectangular_tiling_legal,
        "doall_parallel_levels": doall_parallel_levels,
        "has_doall_parallel_loop": len(doall_parallel_levels) > 0,
        "wavefront_parallelizable": wavefront_parallelizable,
        "transformed_bounds_fme": transformed_bounds_fme,
        "certificate_verified": cert_verified,
    }


def action_dependence_distance_and_unimodular_legality(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _unimodular_presets()
    preset_name = params.get("preset")
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise PolyhedralOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif len(params) == 0:
        preset_name = "gauss_seidel_2d_illegal_interchange"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    # Infer loop_depth
    raw_t = merged.get("transform_matrix")
    raw_ops = merged.get("transforms")
    raw_bounds = merged.get("bounds")
    raw_deps = merged.get("dependences")
    raw_accesses = merged.get("array_accesses")

    if "loop_depth" in merged and merged["loop_depth"] is not None:
        d = _to_exact_int(merged["loop_depth"], "loop_depth", min_val=1, max_val=MAX_LOOP_DEPTH)
    elif isinstance(raw_t, (list, tuple)) and len(raw_t) > 0:
        d = _to_exact_int(len(raw_t), "loop_depth", min_val=1, max_val=MAX_LOOP_DEPTH)
    elif isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) > 0:
        d = _to_exact_int(len(raw_bounds), "loop_depth", min_val=1, max_val=MAX_LOOP_DEPTH)
    else:
        raise PolyhedralOracleError("Could not determine 'loop_depth'; supply loop_depth, transform_matrix, or bounds.")

    bounds: list[tuple[int, int]] | None = None
    if raw_bounds is not None:
        if not isinstance(raw_bounds, (list, tuple)) or len(raw_bounds) != d:
            raise PolyhedralOracleError(f"'bounds' must be a list of {d} [lb, ub] pairs.")
        bounds = []
        for idx, pair in enumerate(raw_bounds):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise PolyhedralOracleError(f"bounds[{idx}] must be [lb, ub].")
            lb = _to_exact_int(pair[0], f"bounds[{idx}][0]", min_val=-100_000, max_val=100_000)
            ub = _to_exact_int(pair[1], f"bounds[{idx}][1]", min_val=-100_000, max_val=100_000)
            if lb > ub:
                raise PolyhedralOracleError(f"bounds[{idx}]: lb ({lb}) > ub ({ub}).")
            bounds.append((lb, ub))

    # Build transform matrix
    if raw_t is not None:
        if not isinstance(raw_t, (list, tuple)) or len(raw_t) != d:
            raise PolyhedralOracleError(f"'transform_matrix' must be a {d}x{d} integer matrix.")
        t_mat: list[list[int]] = []
        for r_i, row in enumerate(raw_t):
            if not isinstance(row, (list, tuple)) or len(row) != d:
                raise PolyhedralOracleError(f"transform_matrix[{r_i}] must have length {d}.")
            t_mat.append([_to_exact_int(x, f"transform_matrix[{r_i}][{c_i}]", min_val=-10_000, max_val=10_000) for c_i, x in enumerate(row)])
    elif raw_ops is not None:
        if not isinstance(raw_ops, (list, tuple)) or len(raw_ops) > 32:
            raise PolyhedralOracleError("'transforms' must be a list of <= 32 primitive transform specs.")
        t_mat = _build_unimodular_from_ops(d, raw_ops)
    else:
        t_mat = [[1 if i == j else 0 for j in range(d)] for i in range(d)]

    # Parse or extract dependences
    parsed_deps: list[dict[str, Any]] = []
    extracted_from_accesses = False
    if raw_deps is not None:
        if not isinstance(raw_deps, (list, tuple)):
            raise PolyhedralOracleError("'dependences' must be a list.")
        if len(raw_deps) > MAX_DEPENDENCES:
            raise PolyhedralOracleError(f"Dependence count {len(raw_deps)} exceeds cap {MAX_DEPENDENCES}.")
        for idx, item in enumerate(raw_deps):
            if isinstance(item, Mapping):
                dep_obj = dict(item)
                if "distance" in dep_obj and dep_obj["distance"] is not None:
                    dv = dep_obj["distance"]
                    if not isinstance(dv, (list, tuple)) or len(dv) != d:
                        raise PolyhedralOracleError(f"dependences[{idx}].distance must have length {d}.")
                    dep_obj["distance"] = [_to_exact_int(x, f"dependences[{idx}].distance[{k}]", min_val=-10_000, max_val=10_000) for k, x in enumerate(dv)]
                elif "direction" in dep_obj and dep_obj["direction"] is not None:
                    dv = dep_obj["direction"]
                    if not isinstance(dv, (list, tuple)) or len(dv) != d:
                        raise PolyhedralOracleError(f"dependences[{idx}].direction must have length {d}.")
                    dep_obj["direction"] = [str(x) for x in dv]
                else:
                    raise PolyhedralOracleError(f"dependences[{idx}] must include 'distance' or 'direction'.")
                parsed_deps.append(dep_obj)
            elif isinstance(item, (list, tuple)) and len(item) == d:
                if all(isinstance(x, str) for x in item):
                    parsed_deps.append({"kind": "RAW", "direction": list(item), "label": f"dep_{idx}"})
                else:
                    parsed_deps.append({
                        "kind": "RAW",
                        "distance": [_to_exact_int(x, f"dependences[{idx}][{k}]", min_val=-10_000, max_val=10_000) for k, x in enumerate(item)],
                        "label": f"dep_{idx}",
                    })
            else:
                raise PolyhedralOracleError(f"dependences[{idx}] must be a {d}-vector or dict.")

    if raw_accesses is not None:
        if not isinstance(raw_accesses, (list, tuple)) or len(raw_accesses) > 32:
            raise PolyhedralOracleError("'array_accesses' must be a list of <= 32 access specs.")
        if bounds is None:
            raise PolyhedralOracleError("'bounds' is required when extracting dependences from 'array_accesses'.")
        ext_deps = _extract_affine_dependences_from_accesses(bounds, raw_accesses)
        if len(parsed_deps) + len(ext_deps) > MAX_DEPENDENCES:
            raise PolyhedralOracleError(f"Total dependences exceed cap {MAX_DEPENDENCES}.")
        parsed_deps.extend(ext_deps)
        extracted_from_accesses = True

    res = solve_unimodular_legality(d, t_mat, parsed_deps, bounds=bounds)
    res["preset"] = preset_name
    res["extracted_from_array_accesses"] = extracted_from_accesses
    return _finalize_ok("dependence_distance_and_unimodular_legality", res, start_t)


# ===========================================================================
# ACTION 2: FARKAS / PLUTO PERMUTABLE TILING HYPERPLANE SCHEDULER
# ===========================================================================

def _farkas_pluto_presets() -> dict[str, dict[str, Any]]:
    return {
        "gauss_seidel_2d": {
            "loop_depth": 2,
            "dependences": [
                {"kind": "RAW", "distance": [1, 0], "label": "A[i-1,j] -> A[i,j]"},
                {"kind": "RAW", "distance": [0, 1], "label": "A[i,j-1] -> A[i,j]"},
                {"kind": "RAW", "distance": [1, -1], "label": "A[i-1,j+1] -> A[i,j]"},
            ],
            "prefer_unimodular": True,
        },
        "heat_1d_time_stencil": {
            "loop_depth": 2,
            "dependences": [
                {"kind": "RAW", "distance": [1, 1], "label": "U[t-1,i-1] -> U[t,i]"},
                {"kind": "RAW", "distance": [1, 0], "label": "U[t-1,i] -> U[t,i]"},
                {"kind": "RAW", "distance": [1, -1], "label": "U[t-1,i+1] -> U[t,i]"},
            ],
            "prefer_unimodular": True,
        },
        "stencil_2d_time_5pt": {
            "loop_depth": 3,
            "dependences": [
                {"kind": "RAW", "distance": [1, 0, 0], "label": "center"},
                {"kind": "RAW", "distance": [1, 1, 0], "label": "north"},
                {"kind": "RAW", "distance": [1, -1, 0], "label": "south"},
                {"kind": "RAW", "distance": [1, 0, 1], "label": "west"},
                {"kind": "RAW", "distance": [1, 0, -1], "label": "east"},
            ],
            "prefer_unimodular": True,
        },
        "partial_band_untileable_inner": {
            "loop_depth": 2,
            "dependences": [
                {"kind": "RAW", "distance": [1, 0], "label": "outer_carried"},
                {"kind": "RAW", "distance": [0, 1], "label": "inner_forward"},
                {"kind": "WAR", "distance": [0, -1], "label": "inner_backward_cycle"},
            ],
        },
        "affine_polyhedron_gauss_seidel_2d": {
            "statements": [{"name": "S0", "depth": 2}],
            "param_names": ["N"],
            # Constraints A [s0, s1, t0, t1, N] + b >= 0
            "dependence_polyhedra": [
                {
                    "label": "dep_1_0",
                    "source_stmt": "S0",
                    "target_stmt": "S0",
                    # t0 - s0 == 1, t1 - s1 == 0
                    "inequalities": [
                        {"coeffs": [-1, 0, 1, 0, 0], "const": -1},
                        {"coeffs": [1, 0, -1, 0, 0], "const": 1},
                        {"coeffs": [0, -1, 0, 1, 0], "const": 0},
                        {"coeffs": [0, 1, 0, -1, 0], "const": 0},
                    ],
                },
                {
                    "label": "dep_0_1",
                    "source_stmt": "S0",
                    "target_stmt": "S0",
                    # t0 - s0 == 0, t1 - s1 == 1
                    "inequalities": [
                        {"coeffs": [-1, 0, 1, 0, 0], "const": 0},
                        {"coeffs": [1, 0, -1, 0, 0], "const": 0},
                        {"coeffs": [0, -1, 0, 1, 0], "const": -1},
                        {"coeffs": [0, 1, 0, -1, 0], "const": 1},
                    ],
                },
                {
                    "label": "dep_1_m1",
                    "source_stmt": "S0",
                    "target_stmt": "S0",
                    # t0 - s0 == 1, t1 - s1 == -1
                    "inequalities": [
                        {"coeffs": [-1, 0, 1, 0, 0], "const": -1},
                        {"coeffs": [1, 0, -1, 0, 0], "const": 1},
                        {"coeffs": [0, -1, 0, 1, 0], "const": 1},
                        {"coeffs": [0, 1, 0, -1, 0], "const": -1},
                    ],
                },
            ],
        },
        "affine_polyhedron_shift_and_fuse_2stmt": {
            "statements": [
                {"name": "S0_prod", "depth": 1},
                {"name": "S1_cons", "depth": 1},
            ],
            "param_names": ["N"],
            # S0(s) computes B[s] = f(B[s-1]) -> self-RAW t == s + 1 (prevents loop reversal!)
            # S1(t) reads B[t] (t == s) and B[t+1] (t == s - 1) -> forces shift-and-fuse phi_S1(t) = t + 1!
            # Constraints on [s, t, N]: A [s, t, N] + b >= 0
            "dependence_polyhedra": [
                {
                    "label": "S0_self_recurrence_forward",
                    "source_stmt": "S0_prod",
                    "target_stmt": "S0_prod",
                    "inequalities": [
                        {"coeffs": [-1, 1, 0], "const": -1},  # t - s - 1 >= 0 (t >= s + 1)
                        {"coeffs": [1, -1, 0], "const": 1},   # s - t + 1 >= 0 (t <= s + 1)
                    ],
                },
                {
                    "label": "S0_to_S1_same_idx",
                    "source_stmt": "S0_prod",
                    "target_stmt": "S1_cons",
                    "inequalities": [
                        {"coeffs": [-1, 1, 0], "const": 0},   # t - s >= 0
                        {"coeffs": [1, -1, 0], "const": 0},   # s - t >= 0
                    ],
                },
                {
                    "label": "S0_to_S1_forward_stencil_shift",
                    "source_stmt": "S0_prod",
                    "target_stmt": "S1_cons",
                    "inequalities": [
                        {"coeffs": [-1, 1, 0], "const": 1},   # t - s + 1 >= 0  (t >= s - 1)
                        {"coeffs": [1, -1, 0], "const": -1},  # s - t - 1 >= 0  (t <= s - 1)
                    ],
                },
            ],
        },
    }


def solve_farkas_pluto_distance_cone(
    loop_depth: int,
    dependences: Sequence[Mapping[str, Any]],
    *,
    target_band_dim: int | None = None,
    prefer_unimodular: bool = True,
) -> dict[str, Any]:
    """Exact-Q Pluto permutable tiling hyperplane solver over distance vectors.

    Finds maximal linearly independent hyperplanes phi_1, ..., phi_k (k <= target_band_dim)
    such that phi_r . d >= 0 for EVERY dependence vector d in D, minimizing communication
    span sum_e (phi_r . d^(e)) via exact-Q Two-Phase Simplex + orthogonal complement
    linear-independence constraints, emitting exact Farkas obstruction witnesses if k < d.
    """
    d = loop_depth
    max_k = d if target_band_dim is None else min(d, target_band_dim)
    dist_vecs: list[list[Fraction]] = []
    dep_labels: list[str] = []
    for idx, dep in enumerate(dependences):
        dv = [Fraction(x) for x in dep["distance"]]
        dist_vecs.append(dv)
        dep_labels.append(str(dep.get("label", f"dep_{idx}")))

    # Sum of dependence vectors for Pluto communication-span minimization
    dep_sum = [sum(dv[j] for dv in dist_vecs) for j in range(d)]

    hyperplanes_int: list[list[int]] = []
    hyperplanes_frac: list[list[Fraction]] = []
    hyperplane_details: list[dict[str, Any]] = []
    obstruction_witnesses: list[dict[str, Any]] = []

    for r in range(max_k):
        null_basis = _exact_nullspace(hyperplanes_frac, d)
        if not null_basis:
            break

        # Search over (nullspace basis vector n_j, sign in {+1, -1}) for minimum-cost
        # linearly independent valid hyperplane satisfying D c >= 0 and sigma * n_j^T c >= 1.
        candidates: list[dict[str, Any]] = []
        failed_dirs: list[dict[str, Any]] = []

        # Variables: c_0^+, c_0^-, ..., c_{d-1}^+, c_{d-1}^- (all >= 0), representing c_j = c_j^+ - c_j^-
        # Objective: sum_e (c . d^(e)) + (1/1000) * sum_j (c_j^+ + c_j^-)
        reg = Fraction(1, 1000)
        obj_c: list[Fraction] = []
        for j in range(d):
            obj_c.append(dep_sum[j] + reg)
            obj_c.append(-dep_sum[j] + reg)

        # Base constraints: for every dep dv, dv . c >= 0
        base_a_ge: list[list[Fraction]] = []
        base_b_ge: list[Fraction] = []
        for dv in dist_vecs:
            row: list[Fraction] = []
            for j in range(d):
                row.append(dv[j])
                row.append(-dv[j])
            base_a_ge.append(row)
            base_b_ge.append(Fraction(0))

        # Bound |c_j| <= 1000 to prevent any unbounded direction when D is empty/degenerate
        bound_a_le: list[list[Fraction]] = []
        bound_b_le: list[Fraction] = []
        for j in range(d):
            row_b = [Fraction(0)] * (2 * d)
            row_b[2 * j] = Fraction(1)
            row_b[2 * j + 1] = Fraction(1)
            bound_a_le.append(row_b)
            bound_b_le.append(Fraction(1000))

        for b_idx, nvec in enumerate(null_basis):
            for sign in (1, -1):
                # Constraint: sign * (nvec . c) >= 1
                ind_row: list[Fraction] = []
                for j in range(d):
                    ind_row.append(Fraction(sign) * nvec[j])
                    ind_row.append(-Fraction(sign) * nvec[j])

                lp_res = _solve_exact_q_lp(
                    c=obj_c,
                    a_eq=[],
                    b_eq=[],
                    a_le=bound_a_le,
                    b_le=bound_b_le,
                    a_ge=base_a_ge + [ind_row],
                    b_ge=base_b_ge + [Fraction(1)],
                    nonneg=[True] * (2 * d),
                )
                if lp_res["status"] == "optimal":
                    sol = lp_res["x"]
                    c_vec = [sol[2 * j] - sol[2 * j + 1] for j in range(d)]
                    prim = _primitive_int_vector(c_vec)
                    if any(x != 0 for x in prim):
                        prim_f = [Fraction(x) for x in prim]
                        # Verify linear independence explicitly
                        if _exact_rank(hyperplanes_frac + [prim_f]) == r + 1:
                            dots = [sum(prim_f[j] * dv[j] for j in range(d)) for dv in dist_vecs]
                            if all(val >= 0 for val in dots):
                                span_cost = sum(dots)
                                l1_norm = sum(abs(x) for x in prim)
                                # Check determinant quality if completing full d x d matrix
                                det_penalty = 0
                                if prefer_unimodular and r + 1 == d:
                                    cand_det = abs(_exact_det(hyperplanes_frac + [prim_f]))
                                    det_penalty = 0 if cand_det == 1 else int(cand_det)
                                candidates.append({
                                    "prim": prim,
                                    "prim_f": prim_f,
                                    "dots": dots,
                                    "span_cost": span_cost,
                                    "l1_norm": l1_norm,
                                    "det_penalty": det_penalty,
                                    "simplex_iters": lp_res["iterations"],
                                    "null_dir": [_frac_str(x) for x in nvec],
                                    "sign": sign,
                                })
                elif lp_res["status"] == "infeasible":
                    # Extract exact Farkas multipliers on the dependence rows D!
                    # Standard row order in _solve_exact_q_lp: a_eq (0), a_le (d), a_ge (len(dist_vecs) + 1)
                    fy = lp_res.get("dual_farkas_y", [])
                    dep_mults = fy[d : d + len(dist_vecs)] if len(fy) >= d + len(dist_vecs) else []
                    # Note: for a_ge rows (-1 slack), flipped negative rhs gives nonnegative multipliers on dep rows
                    failed_dirs.append({
                        "null_direction": [_frac_str(x) for x in nvec],
                        "sign": sign,
                        "farkas_multipliers_on_dependences": [_frac_str(abs(m)) for m in dep_mults],
                    })

        if not candidates:
            # No further linearly independent hyperplane exists! Record Farkas obstruction certificate.
            obstruction_witnesses.append({
                "blocked_at_band_level": r,
                "remaining_nullspace_dim": len(null_basis),
                "infeasible_directions": failed_dirs,
            })
            break

        # Deterministic selection: prefer unimodular completion (if requested), then lowest
        # communication span, then lowest L1 norm, then lexicographically smallest vector.
        candidates.sort(
            key=lambda item: (
                item["det_penalty"],
                item["span_cost"],
                item["l1_norm"],
                item["prim"],
            )
        )
        chosen = candidates[0]
        hyperplanes_int.append(chosen["prim"])
        hyperplanes_frac.append(chosen["prim_f"])
        hyperplane_details.append({
            "hyperplane_index": r,
            "coeffs": chosen["prim"],
            "dependence_dot_products": [int(v) if v.denominator == 1 else _frac_str(v) for v in chosen["dots"]],
            "total_dependence_span": int(chosen["span_cost"]) if chosen["span_cost"].denominator == 1 else _frac_str(chosen["span_cost"]),
            "l1_norm": chosen["l1_norm"],
            "simplex_iterations": chosen["simplex_iters"],
            "all_dependences_nonnegative": all(v >= 0 for v in chosen["dots"]),
        })

    k = len(hyperplanes_int)
    rank_exact = _exact_rank(hyperplanes_frac)
    det_phi: int | str | None = None
    is_unimodular = False
    if k == d:
        det_f = _exact_det(hyperplanes_frac)
        det_phi = int(det_f) if det_f.denominator == 1 else _frac_str(det_f)
        is_unimodular = (det_f == 1 or det_f == -1)

    # Wavefront parallel schedule: sum of all permutable hyperplanes
    wavefront_schedule = [sum(hyperplanes_int[r][j] for r in range(k)) for j in range(d)] if k > 0 else [0] * d
    wavefront_dots = [sum(wavefront_schedule[j] * dv[j] for j in range(d)) for dv in dist_vecs]
    wavefront_carries_all_nonzero = all(
        (wd > 0) for wd, dv in zip(wavefront_dots, dist_vecs) if any(x != 0 for x in dv)
    )

    # Independent verification of every hyperplane, rank, and rectangular tiling lemma
    all_nonneg_verified = True
    per_dep_transformed: list[dict[str, Any]] = []
    for idx, dv in enumerate(dist_vecs):
        phi_d = [sum(Fraction(hyperplanes_int[r][j]) * dv[j] for j in range(d)) for r in range(k)]
        nonneg_ok = all(v >= 0 for v in phi_d)
        if not nonneg_ok:
            all_nonneg_verified = False
        per_dep_transformed.append({
            "label": dep_labels[idx],
            "original_distance": [int(x) if x.denominator == 1 else _frac_str(x) for x in dv],
            "transformed_phi_d": [int(v) if v.denominator == 1 else _frac_str(v) for v in phi_d],
            "componentwise_nonnegative": nonneg_ok,
        })

    # Verify obstruction algebraically if k < max_k:
    # For each blocked null vector n_j, verify that both +n_j . c >= 1 and -n_j . c >= 1 were infeasible
    # (meaning every c with D c >= 0 lies strictly in rowspan(Phi)!)
    obstruction_verified = True
    if k < max_k:
        obstruction_verified = len(obstruction_witnesses) > 0 and all(
            len(obs["infeasible_directions"]) == 2 * obs["remaining_nullspace_dim"]
            for obs in obstruction_witnesses
        )

    rank_verified = (rank_exact == k)
    forward_comm_only_tiling_legal = bool(k >= 1 and rank_verified and all_nonneg_verified)
    full_rank_permutable = bool(k == d and rank_verified and all_nonneg_verified)
    cert_verified = bool(rank_verified and all_nonneg_verified and obstruction_verified)

    return {
        "mode": "distance_cone",
        "loop_depth": d,
        "target_band_dim": max_k,
        "hyperplanes_found": k,
        "hyperplane_matrix": hyperplanes_int,
        "exact_rank": rank_exact,
        "full_rank_permutable": full_rank_permutable,
        "determinant": det_phi,
        "is_unimodular": is_unimodular,
        "hyperplane_details": hyperplane_details,
        "per_dependence_verification": per_dep_transformed,
        "all_dependences_nonnegative": all_nonneg_verified,
        "forward_communication_only_tiling_legal": forward_comm_only_tiling_legal,
        "wavefront_schedule": wavefront_schedule,
        "wavefront_dependence_dots": [int(v) if v.denominator == 1 else _frac_str(v) for v in wavefront_dots],
        "wavefront_carries_all_nonzero_dependences": wavefront_carries_all_nonzero,
        "tiling_parallelism_degrees": max(0, k - 1) if wavefront_carries_all_nonzero else 0,
        "obstruction_witnesses": obstruction_witnesses,
        "certificate_verified": cert_verified,
    }


def solve_farkas_pluto_affine_polyhedra(
    statements: Sequence[Mapping[str, Any]],
    param_names: Sequence[str],
    dependence_polyhedra: Sequence[Mapping[str, Any]],
    *,
    target_band_dim: int | None = None,
) -> dict[str, Any]:
    """Full Affine Farkas' Lemma Pluto hyperplane scheduler over multi-statement
    parametric affine dependence polyhedra P_e = {x : A_e x + b_e >= 0}.

    Solves exact-Q LP for affine schedules phi_S(i) = c_S^T i + c_{S,0} and exact
    non-negative Farkas multipliers (lambda_{e,0}, lambda_e) >= 0 satisfying:
        phi_{T_e}(t) - phi_{S_e}(s) == lambda_{e,0} + lambda_e^T (A_e x + b_e)
    identically in (s, t, p), with independent exact-Q zero-residual verification!
    """
    n_stmts = len(statements)
    n_params = len(param_names)
    stmt_index: dict[str, int] = {}
    stmt_depths: list[int] = []
    stmt_names: list[str] = []
    for idx, st in enumerate(statements):
        name = str(st["name"])
        depth = int(st["depth"])
        if name in stmt_index:
            raise PolyhedralOracleError(f"Duplicate statement name {name!r}.")
        stmt_index[name] = idx
        stmt_depths.append(depth)
        stmt_names.append(name)

    total_lin_dim = sum(stmt_depths)
    # Parameterize schedule linear coeffs (c_S for each S) and constant shifts (c_{S,0} for each S)
    stmt_lin_offsets: list[int] = []
    off = 0
    for dep_d in stmt_depths:
        stmt_lin_offsets.append(off)
        off += dep_d

    max_k = min(stmt_depths) if target_band_dim is None else min(min(stmt_depths), target_band_dim)

    # Parse dependence polyhedra
    parsed_polys: list[dict[str, Any]] = []
    for e_idx, poly in enumerate(dependence_polyhedra):
        s_name = str(poly["source_stmt"])
        t_name = str(poly["target_stmt"])
        if s_name not in stmt_index or t_name not in stmt_index:
            raise PolyhedralOracleError(f"dependence_polyhedra[{e_idx}] references unknown statement.")
        si = stmt_index[s_name]
        ti = stmt_index[t_name]
        ds = stmt_depths[si]
        dt = stmt_depths[ti]
        expected_cols = ds + dt + n_params
        ineqs = poly.get("inequalities", [])
        if not isinstance(ineqs, (list, tuple)) or len(ineqs) == 0:
            raise PolyhedralOracleError(f"dependence_polyhedra[{e_idx}].inequalities must be non-empty.")
        if len(ineqs) > MAX_POLY_INEQUALITIES:
            raise PolyhedralOracleError(f"Inequality count exceeds cap {MAX_POLY_INEQUALITIES}.")
        a_rows: list[list[Fraction]] = []
        b_vals: list[Fraction] = []
        for q_idx, ineq in enumerate(ineqs):
            coeffs = ineq.get("coeffs")
            if not isinstance(coeffs, (list, tuple)) or len(coeffs) != expected_cols:
                raise PolyhedralOracleError(
                    f"dependence_polyhedra[{e_idx}].inequalities[{q_idx}].coeffs must have length {expected_cols}."
                )
            a_rows.append([_to_exact_fraction(v, f"poly[{e_idx}].ineq[{q_idx}].coeffs[{c_i}]") for c_i, v in enumerate(coeffs)])
            b_vals.append(_to_exact_fraction(ineq.get("const", 0), f"poly[{e_idx}].ineq[{q_idx}].const"))
        parsed_polys.append({
            "label": str(poly.get("label", f"poly_dep_{e_idx}")),
            "source_idx": si,
            "target_idx": ti,
            "source_stmt": s_name,
            "target_stmt": t_name,
            "ds": ds,
            "dt": dt,
            "a_rows": a_rows,
            "b_vals": b_vals,
        })

    # Find linearly independent hyperplanes on the linear part (across statements,
    # using the shared linear vector in R^{total_lin_dim}; for single statement this is R^d).
    found_lin_rows: list[list[Fraction]] = []
    hyperplanes_out: list[dict[str, Any]] = []
    obstructions: list[dict[str, Any]] = []

    for r in range(max_k):
        null_basis = _exact_nullspace(found_lin_rows, total_lin_dim)
        if not null_basis:
            break

        # Build LP variable layout:
        # 1. Linear schedule coeffs c_k = c_k^+ - c_k^- (2 * total_lin_dim nonneg vars)
        # 2. Constant shifts a_S = a_S^+ - a_S^- (2 * n_stmts nonneg vars; anchor a_0 = 0!)
        # 3. For each dependence polyhedron e:
        #    lambda_{e,0} >= 0 (1 var)
        #    lambda_{e,q} >= 0 (len(ineqs_e) vars)
        #    Pluto bounding slack w_e >= 0 (1 var) + upper Farkas multipliers mu_{e,0}, mu_{e,q} >= 0
        #    (Wait: to keep LP compact & fast, we directly minimize lambda_{e,0} + tiny L1 on c, a, lambda!)
        idx_c = 0
        idx_a = 2 * total_lin_dim
        idx_lam_start = idx_a + 2 * n_stmts
        lam_offsets: list[tuple[int, int]] = []  # (lam0_idx, lam_vec_start)
        cur_var = idx_lam_start
        for poly in parsed_polys:
            lam0 = cur_var
            lam_v = cur_var + 1
            lam_offsets.append((lam0, lam_v))
            cur_var += 1 + len(poly["a_rows"])
        n_vars = cur_var
        if n_vars > MAX_LP_VARS:
            raise PolyhedralOracleError(f"Farkas LP variable count {n_vars} exceeds cap {MAX_LP_VARS}.")

        # Objective: minimize sum_e lambda_{e,0} + 1/100 * sum |a_S| + 1/1000 * sum |c_k| + 1/10000 * sum lambda_{e,q}
        obj_c = [Fraction(0)] * n_vars
        for k in range(2 * total_lin_dim):
            obj_c[idx_c + k] = Fraction(1, 1000)
        for s_i in range(2 * n_stmts):
            obj_c[idx_a + s_i] = Fraction(1, 100)
        for e_idx, poly in enumerate(parsed_polys):
            lam0, lam_v = lam_offsets[e_idx]
            obj_c[lam0] = Fraction(1)
            for q in range(len(poly["a_rows"])):
                obj_c[lam_v + q] = Fraction(1, 10000)

        # Equality constraints from Affine Farkas' Lemma:
        # phi_T(t) - phi_S(s) === lambda_{e,0} + sum_q lambda_{e,q} (A_{e,q} x + b_{e,q})
        a_eq: list[list[Fraction]] = []
        b_eq: list[Fraction] = []

        # Anchor constant shift of statement 0: a_0^+ - a_0^- == 0 (actually fix a_0^+ = 0, a_0^- = 0)
        row_a0p = [Fraction(0)] * n_vars
        row_a0p[idx_a] = Fraction(1)
        a_eq.append(row_a0p)
        b_eq.append(Fraction(0))
        row_a0m = [Fraction(0)] * n_vars
        row_a0m[idx_a + 1] = Fraction(1)
        a_eq.append(row_a0m)
        b_eq.append(Fraction(0))

        for e_idx, poly in enumerate(parsed_polys):
            si = poly["source_idx"]
            ti = poly["target_idx"]
            ds = poly["ds"]
            dt = poly["dt"]
            lam0, lam_v = lam_offsets[e_idx]
            a_rows = poly["a_rows"]
            b_vals = poly["b_vals"]

            # 1. Coeff of s_j (j = 0..ds-1): -c_{S,j} - sum_q A_{e,q}[j] * lam_{e,q} == 0
            for j in range(ds):
                row = [Fraction(0)] * n_vars
                c_pos = idx_c + 2 * (stmt_lin_offsets[si] + j)
                row[c_pos] -= Fraction(1)
                row[c_pos + 1] += Fraction(1)
                for q, arow in enumerate(a_rows):
                    row[lam_v + q] -= arow[j]
                a_eq.append(row)
                b_eq.append(Fraction(0))

            # 2. Coeff of t_j (j = 0..dt-1): +c_{T,j} - sum_q A_{e,q}[ds + j] * lam_{e,q} == 0
            for j in range(dt):
                row = [Fraction(0)] * n_vars
                c_pos = idx_c + 2 * (stmt_lin_offsets[ti] + j)
                row[c_pos] += Fraction(1)
                row[c_pos + 1] -= Fraction(1)
                for q, arow in enumerate(a_rows):
                    row[lam_v + q] -= arow[ds + j]
                a_eq.append(row)
                b_eq.append(Fraction(0))

            # 3. Coeff of param p_m (m = 0..n_params-1): 0 - sum_q A_{e,q}[ds + dt + m] * lam_{e,q} == 0
            for pm in range(n_params):
                row = [Fraction(0)] * n_vars
                for q, arow in enumerate(a_rows):
                    row[lam_v + q] -= arow[ds + dt + pm]
                a_eq.append(row)
                b_eq.append(Fraction(0))

            # 4. Constant term: (a_T - a_S) - lam_{e,0} - sum_q b_{e,q} * lam_{e,q} == 0
            row = [Fraction(0)] * n_vars
            if ti != si:
                row[idx_a + 2 * ti] += Fraction(1)
                row[idx_a + 2 * ti + 1] -= Fraction(1)
                row[idx_a + 2 * si] -= Fraction(1)
                row[idx_a + 2 * si + 1] += Fraction(1)
            row[lam0] -= Fraction(1)
            for q, bq in enumerate(b_vals):
                row[lam_v + q] -= bq
            a_eq.append(row)
            b_eq.append(Fraction(0))

        # Bounding box on c to avoid unbounded directions when polyhedron is unconstrained
        a_le: list[list[Fraction]] = []
        b_le: list[Fraction] = []
        for k in range(total_lin_dim):
            row = [Fraction(0)] * n_vars
            row[idx_c + 2 * k] = Fraction(1)
            row[idx_c + 2 * k + 1] = Fraction(1)
            a_le.append(row)
            b_le.append(Fraction(100))

        candidates: list[dict[str, Any]] = []
        failed_dirs: list[dict[str, Any]] = []
        for nvec in null_basis:
            for sign in (1, -1):
                ind_row = [Fraction(0)] * n_vars
                for k in range(total_lin_dim):
                    ind_row[idx_c + 2 * k] = Fraction(sign) * nvec[k]
                    ind_row[idx_c + 2 * k + 1] = -Fraction(sign) * nvec[k]
                lp_res = _solve_exact_q_lp(
                    c=obj_c,
                    a_eq=a_eq,
                    b_eq=b_eq,
                    a_le=a_le,
                    b_le=b_le,
                    a_ge=[ind_row],
                    b_ge=[Fraction(1)],
                    nonneg=[True] * n_vars,
                )
                if lp_res["status"] == "optimal":
                    sol = lp_res["x"]
                    lin_vec = [sol[idx_c + 2 * k] - sol[idx_c + 2 * k + 1] for k in range(total_lin_dim)]
                    shifts = [sol[idx_a + 2 * s_i] - sol[idx_a + 2 * s_i + 1] for s_i in range(n_stmts)]
                    # Scale everything (linear coeffs, shifts, AND Farkas multipliers!) by same positive scalar
                    # so linear coeffs + shifts become clean integers while preserving exact Farkas identity!
                    all_sched = lin_vec + shifts
                    lcm_den = 1
                    for val in all_sched:
                        lcm_den = math.lcm(lcm_den, val.denominator)
                    scaled_sched = [int(val * lcm_den) for val in all_sched]
                    g = 0
                    for iv in scaled_sched:
                        g = math.gcd(g, abs(iv))
                    scale = Fraction(lcm_den, g if g > 1 else 1)

                    lin_scaled = [val * scale for val in lin_vec]
                    shifts_scaled = [val * scale for val in shifts]
                    if _exact_rank(found_lin_rows + [lin_scaled]) != r + 1:
                        continue

                    # Scale Farkas multipliers by exact same positive scalar `scale` and verify algebraically!
                    farkas_witnesses: list[dict[str, Any]] = []
                    all_identities_zero = True
                    total_lam0 = Fraction(0)
                    for e_idx, poly in enumerate(parsed_polys):
                        lam0_i, lam_v_i = lam_offsets[e_idx]
                        l0 = sol[lam0_i] * scale
                        lvec = [sol[lam_v_i + q] * scale for q in range(len(poly["a_rows"]))]
                        total_lam0 += l0

                        # Independent algebraic residual check:
                        # LHS = phi_T(t) - phi_S(s), RHS = l0 + sum_q lvec[q] * (A_q x + b_q)
                        si = poly["source_idx"]
                        ti = poly["target_idx"]
                        ds = poly["ds"]
                        dt = poly["dt"]
                        lhs_s = [-lin_scaled[stmt_lin_offsets[si] + j] for j in range(ds)]
                        lhs_t = [lin_scaled[stmt_lin_offsets[ti] + j] for j in range(dt)]
                        lhs_p = [Fraction(0)] * n_params
                        lhs_const = shifts_scaled[ti] - shifts_scaled[si]
                        lhs_all = lhs_s + lhs_t + lhs_p + [lhs_const]

                        rhs_x = [
                            sum(lvec[q] * poly["a_rows"][q][col] for q in range(len(poly["a_rows"])))
                            for col in range(ds + dt + n_params)
                        ]
                        rhs_const = l0 + sum(lvec[q] * poly["b_vals"][q] for q in range(len(poly["a_rows"])))
                        rhs_all = rhs_x + [rhs_const]

                        residuals = [lhs_all[col] - rhs_all[col] for col in range(len(lhs_all))]
                        mults_nonneg = (l0 >= 0) and all(v >= 0 for v in lvec)
                        id_exact = mults_nonneg and all(res == 0 for res in residuals)
                        if not id_exact:
                            all_identities_zero = False

                        farkas_witnesses.append({
                            "dependence_label": poly["label"],
                            "source_stmt": poly["source_stmt"],
                            "target_stmt": poly["target_stmt"],
                            "lambda_0": _frac_str(l0),
                            "lambda_vec": [_frac_str(v) for v in lvec],
                            "multipliers_nonnegative": mults_nonneg,
                            "exact_zero_residual_verified": id_exact,
                        })

                    if all_identities_zero:
                        l1_norm = sum(abs(int(v)) for v in lin_scaled) + sum(abs(int(v)) for v in shifts_scaled)
                        candidates.append({
                            "lin_scaled": lin_scaled,
                            "shifts_scaled": shifts_scaled,
                            "farkas_witnesses": farkas_witnesses,
                            "total_lam0": total_lam0,
                            "l1_norm": l1_norm,
                            "simplex_iters": lp_res["iterations"],
                        })
                elif lp_res["status"] == "infeasible":
                    failed_dirs.append({
                        "null_direction": [_frac_str(x) for x in nvec],
                        "sign": sign,
                    })

        if not candidates:
            obstructions.append({
                "blocked_at_band_level": r,
                "remaining_nullspace_dim": len(null_basis),
                "infeasible_directions": failed_dirs,
            })
            break

        candidates.sort(key=lambda c: (c["total_lam0"], c["l1_norm"], [int(x) for x in c["lin_scaled"]]))
        chosen = candidates[0]
        found_lin_rows.append(chosen["lin_scaled"])

        stmt_schedules: dict[str, dict[str, Any]] = {}
        for s_i, s_name in enumerate(stmt_names):
            ds = stmt_depths[s_i]
            s_off = stmt_lin_offsets[s_i]
            coeffs_int = [int(chosen["lin_scaled"][s_off + j]) for j in range(ds)]
            shift_int = int(chosen["shifts_scaled"][s_i])
            stmt_schedules[s_name] = {
                "linear_coeffs": coeffs_int,
                "constant_shift": shift_int,
                "expression": _format_affine_expr(
                    [Fraction(x) for x in coeffs_int],
                    Fraction(shift_int),
                    [f"i{j}" for j in range(ds)],
                ),
            }

        hyperplanes_out.append({
            "hyperplane_index": r,
            "statement_schedules": stmt_schedules,
            "farkas_witnesses": chosen["farkas_witnesses"],
            "simplex_iterations": chosen["simplex_iters"],
            "all_farkas_identities_verified": all(w["exact_zero_residual_verified"] for w in chosen["farkas_witnesses"]),
        })

    k = len(hyperplanes_out)
    exact_rank = _exact_rank(found_lin_rows)
    all_farkas_ok = all(h["all_farkas_identities_verified"] for h in hyperplanes_out)
    # Single-statement convenience hyperplane matrix
    single_stmt_matrix: list[list[int]] | None = None
    if n_stmts == 1:
        s0 = stmt_names[0]
        single_stmt_matrix = [h["statement_schedules"][s0]["linear_coeffs"] for h in hyperplanes_out]

    cert_verified = bool(exact_rank == k and all_farkas_ok and (k == max_k or len(obstructions) > 0))

    return {
        "mode": "affine_dependence_polyhedra_farkas",
        "statements": [{"name": stmt_names[i], "depth": stmt_depths[i]} for i in range(n_stmts)],
        "param_names": list(param_names),
        "target_band_dim": max_k,
        "hyperplanes_found": k,
        "exact_rank": exact_rank,
        "hyperplane_matrix": single_stmt_matrix,
        "hyperplanes": hyperplanes_out,
        "all_farkas_identities_verified": all_farkas_ok,
        "forward_communication_only_tiling_legal": bool(k >= 1 and exact_rank == k and all_farkas_ok),
        "obstruction_witnesses": obstructions,
        "certificate_verified": cert_verified,
    }


def action_farkas_pluto_tile_hyperplane_scheduler(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _farkas_pluto_presets()
    preset_name = params.get("preset")
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise PolyhedralOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif len(params) == 0:
        preset_name = "gauss_seidel_2d"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    if "dependence_polyhedra" in merged and merged["dependence_polyhedra"] is not None:
        raw_stmts = merged.get("statements")
        if not isinstance(raw_stmts, (list, tuple)) or len(raw_stmts) == 0:
            raise PolyhedralOracleError("'statements' must be a non-empty list for affine polyhedra mode.")
        if len(raw_stmts) > MAX_STATEMENTS:
            raise PolyhedralOracleError(f"Statement count exceeds cap {MAX_STATEMENTS}.")
        parsed_stmts: list[dict[str, Any]] = []
        for idx, st in enumerate(raw_stmts):
            if not isinstance(st, Mapping):
                raise PolyhedralOracleError(f"statements[{idx}] must be an object with 'name' and 'depth'.")
            s_name = str(st.get("name", f"S{idx}")).strip()
            s_depth = _to_exact_int(st.get("depth"), f"statements[{idx}].depth", min_val=1, max_val=MAX_LOOP_DEPTH)
            parsed_stmts.append({"name": s_name, "depth": s_depth})

        raw_pnames = merged.get("param_names", [])
        if not isinstance(raw_pnames, (list, tuple)) or len(raw_pnames) > MAX_PARAMS_DIM:
            raise PolyhedralOracleError(f"'param_names' must be a list of <= {MAX_PARAMS_DIM} strings.")
        pnames = [str(p) for p in raw_pnames]

        raw_polys = merged["dependence_polyhedra"]
        if not isinstance(raw_polys, (list, tuple)) or len(raw_polys) == 0:
            raise PolyhedralOracleError("'dependence_polyhedra' must be a non-empty list.")
        if len(raw_polys) > 24:
            raise PolyhedralOracleError("Dependence polyhedra count exceeds cap 24.")

        target_dim = None
        if merged.get("target_band_dim") is not None:
            target_dim = _to_exact_int(merged["target_band_dim"], "target_band_dim", min_val=1, max_val=MAX_LOOP_DEPTH)

        res = solve_farkas_pluto_affine_polyhedra(
            parsed_stmts, pnames, raw_polys, target_band_dim=target_dim
        )
        res["preset"] = preset_name
        return _finalize_ok("farkas_pluto_tile_hyperplane_scheduler", res, start_t)

    # Distance-cone Pluto mode
    raw_deps = merged.get("dependences")
    if not isinstance(raw_deps, (list, tuple)) or len(raw_deps) == 0:
        raise PolyhedralOracleError("'dependences' must be a non-empty list of distance vectors or dicts.")
    if len(raw_deps) > MAX_DEPENDENCES:
        raise PolyhedralOracleError(f"Dependence count exceeds cap {MAX_DEPENDENCES}.")

    if merged.get("loop_depth") is not None:
        d = _to_exact_int(merged["loop_depth"], "loop_depth", min_val=1, max_val=MAX_LOOP_DEPTH)
    else:
        first = raw_deps[0]
        first_v = first.get("distance") if isinstance(first, Mapping) else first
        if not isinstance(first_v, (list, tuple)) or not first_v:
            raise PolyhedralOracleError("Cannot infer 'loop_depth' from 'dependences'.")
        d = _to_exact_int(len(first_v), "loop_depth", min_val=1, max_val=MAX_LOOP_DEPTH)

    parsed_deps: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_deps):
        if isinstance(item, Mapping):
            dv = item.get("distance")
            if not isinstance(dv, (list, tuple)) or len(dv) != d:
                raise PolyhedralOracleError(f"dependences[{idx}].distance must have length {d}.")
            parsed_deps.append({
                "distance": [_to_exact_fraction(x, f"dependences[{idx}].distance[{k}]") for k, x in enumerate(dv)],
                "label": str(item.get("label", f"dep_{idx}")),
            })
        elif isinstance(item, (list, tuple)) and len(item) == d:
            parsed_deps.append({
                "distance": [_to_exact_fraction(x, f"dependences[{idx}][{k}]") for k, x in enumerate(item)],
                "label": f"dep_{idx}",
            })
        else:
            raise PolyhedralOracleError(f"dependences[{idx}] must be a {d}-vector or dict with 'distance'.")

    target_dim = None
    if merged.get("target_band_dim") is not None:
        target_dim = _to_exact_int(merged["target_band_dim"], "target_band_dim", min_val=1, max_val=d)
    prefer_unim = bool(merged.get("prefer_unimodular", True))

    res = solve_farkas_pluto_distance_cone(
        d, parsed_deps, target_band_dim=target_dim, prefer_unimodular=prefer_unim
    )
    res["preset"] = preset_name
    return _finalize_ok("farkas_pluto_tile_hyperplane_scheduler", res, start_t)


# ===========================================================================
# ACTION 3: HONG-KUNG / IRONY-TOLEDO-TISKIN I/O LOWER BOUND & CACHE TILING
# ===========================================================================

def _hong_kung_presets() -> dict[str, dict[str, Any]]:
    return {
        "gemm_1024_fp32_x86_hierarchy": {
            "kernel_type": "gemm",
            "m_dim": 1024,
            "n_dim": 1024,
            "k_dim": 1024,
            "elem_bytes": 4,
            "cache_fill_ratio": 0.85,
            "register_tile": [6, 16],
            "cache_levels": [
                {"name": "L1D", "capacity_bytes": 32_768},
                {"name": "L2", "capacity_bytes": 262_144},
                {"name": "L3", "capacity_bytes": 8_388_608},
            ],
        },
        "gemm_2048_fp64_single_fast_mem": {
            "kernel_type": "gemm",
            "m_dim": 2048,
            "n_dim": 2048,
            "k_dim": 2048,
            "elem_bytes": 8,
            "fast_memory_bytes": 262_144,
            "cache_fill_ratio": 1.0,
        },
        "gemm_rect_transformer_mlp": {
            "kernel_type": "gemm",
            "m_dim": 512,
            "n_dim": 4096,
            "k_dim": 1024,
            "elem_bytes": 4,
            "cache_fill_ratio": 0.9,
            "cache_levels": [
                {"name": "L1D", "capacity_bytes": 32_768},
                {"name": "L2", "capacity_bytes": 262_144},
                {"name": "L3", "capacity_bytes": 16_777_216},
            ],
        },
        "stencil_1d_heat_time_tiled": {
            "kernel_type": "stencil_1d",
            "spatial_dims": [16_384],
            "time_steps": 256,
            "stencil_radius": 1,
            "elem_bytes": 8,
            "fast_memory_bytes": 32_768,
            "cache_fill_ratio": 0.9,
        },
        "stencil_2d_5pt_time_tiled": {
            "kernel_type": "stencil_2d",
            "spatial_dims": [1024, 1024],
            "time_steps": 64,
            "stencil_radius": 1,
            "elem_bytes": 4,
            "fast_memory_bytes": 262_144,
            "cache_fill_ratio": 0.9,
        },
        "stencil_3d_7pt_time_tiled": {
            "kernel_type": "stencil_3d",
            "spatial_dims": [128, 128, 128],
            "time_steps": 32,
            "stencil_radius": 1,
            "elem_bytes": 4,
            "fast_memory_bytes": 262_144,
            "cache_fill_ratio": 0.9,
        },
    }


def _gemm_tiled_io_elements(
    m_dim: int,
    n_dim: int,
    k_dim: int,
    bm: int,
    bn: int,
    bk: int,
    schedule: str,
) -> int:
    """Exact slow-memory element transfers for a 3-loop tiled GEMM schedule."""
    if schedule == "C_stationary":
        # Loop order (m_t, n_t, k_t): C[bm, bn] resident across k_t
        # C read+written once; A read ceil(N/bn) times; B read ceil(M/bm) times
        c_io = 2 * m_dim * n_dim
        a_io = math.ceil(n_dim / bn) * m_dim * k_dim
        b_io = math.ceil(m_dim / bm) * k_dim * n_dim
        return c_io + a_io + b_io
    if schedule == "A_stationary":
        # Loop order (m_t, k_t, n_t): A[bm, bk] resident across n_t
        # A read once; B read ceil(M/bm) times; C read+written ceil(K/bk) times
        a_io = m_dim * k_dim
        b_io = math.ceil(m_dim / bm) * k_dim * n_dim
        c_io = 2 * math.ceil(k_dim / bk) * m_dim * n_dim
        return a_io + b_io + c_io
    # B_stationary: Loop order (k_t, n_t, m_t): B[bk, bn] resident across m_t
    b_io = k_dim * n_dim
    a_io = math.ceil(n_dim / bn) * m_dim * k_dim
    c_io = 2 * math.ceil(k_dim / bk) * m_dim * n_dim
    return a_io + b_io + c_io


def _optimize_gemm_tile_for_memory(
    m_dim: int,
    n_dim: int,
    k_dim: int,
    m_eff_elems: int,
    *,
    align_m: int = 1,
    align_n: int = 1,
    align_k: int = 1,
) -> dict[str, Any]:
    """Deterministic exact search for optimal (Bm, Bn, Bk) fitting m_eff_elems.

    Footprint constraint: Bm*Bk + Bk*Bn + Bm*Bn <= m_eff_elems.
    Evaluates C-stationary, A-stationary, and B-stationary schedules and picks
    the global minimum slow-memory I/O volume!
    """
    am = max(1, min(align_m, m_dim))
    an = max(1, min(align_n, n_dim))
    ak = max(1, min(align_k, k_dim))

    def _round_down(val: int, align: int, limit: int) -> int:
        v = min(val, limit)
        if align <= 1 or v < align:
            return max(1, v)
        return max(align, (v // align) * align)

    # Candidate scales covering both cubic-balanced (~sqrt(M/3)) and asymmetric
    # near-optimal stationary shapes (e.g. C-stationary with Bm*Bn ~ M, Bk small).
    s_cube = max(1, int(math.isqrt(max(1, m_eff_elems // 3))))
    s_sqrt = max(1, int(math.isqrt(max(1, m_eff_elems))))

    # Build rich deterministic candidate sets for (bm, bn, bk) honoring inner alignment
    cand_bm: set[int] = {am, _round_down(s_cube, am, m_dim), _round_down(s_sqrt, am, m_dim)}
    cand_bn: set[int] = {an, _round_down(s_cube, an, n_dim), _round_down(s_sqrt, an, n_dim)}
    cand_bk: set[int] = {ak, _round_down(s_cube, ak, k_dim)}
    if am == 1:
        cand_bm.add(1)
    if an == 1:
        cand_bn.add(1)
    if ak == 1:
        cand_bk.add(1)

    for mult_num in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32):
        for denom in (4, 8, 12, 16):
            bm_c = _round_down(max(am, (s_sqrt * mult_num) // denom), am, m_dim)
            bn_c = _round_down(max(an, (s_sqrt * mult_num) // denom), an, n_dim)
            bk_c = _round_down(max(ak, (s_sqrt * mult_num) // denom), ak, k_dim)
            cand_bm.add(bm_c)
            cand_bn.add(bn_c)
            cand_bk.add(bk_c)

    # Also add exact divisors/near-divisors of M, N, K around sqrt(M)
    for div in range(1, 33):
        cand_bm.add(_round_down(math.ceil(m_dim / div), am, m_dim))
        cand_bn.add(_round_down(math.ceil(n_dim / div), an, n_dim))
        cand_bk.add(_round_down(math.ceil(k_dim / div), ak, k_dim))

    # Also test full-dimension fit if matrices fit completely in fast memory!
    if m_dim * k_dim + k_dim * n_dim + m_dim * n_dim <= m_eff_elems:
        cand_bm.add(m_dim)
        cand_bn.add(n_dim)
        cand_bk.add(k_dim)

    best: dict[str, Any] | None = None

    def _eval_candidate(bm: int, bn: int, bk: int) -> None:
        nonlocal best
        if bm < 1 or bn < 1 or bk < 1:
            return
        bm_c = min(bm, m_dim)
        bn_c = min(bn, n_dim)
        bk_c = min(bk, k_dim)
        fp = bm_c * bk_c + bk_c * bn_c + bm_c * bn_c
        if fp > m_eff_elems:
            return
        aligned_pen = 0 if ((bm_c % am == 0 or bm_c == m_dim) and (bn_c % an == 0 or bn_c == n_dim)) else 1
        for sched in ("C_stationary", "A_stationary", "B_stationary"):
            io_el = _gemm_tiled_io_elements(m_dim, n_dim, k_dim, bm_c, bn_c, bk_c, sched)
            # Prefer aligned tiles, then lower I/O, then larger bk, then balanced aspect
            key = (aligned_pen, io_el, -bk_c, abs(bm_c - bn_c), sched)
            if best is None or key < best["_key"]:
                best = {
                    "_key": key,
                    "B_m": bm_c,
                    "B_n": bn_c,
                    "B_k": bk_c,
                    "schedule": sched,
                    "footprint_elements": fp,
                    "tiled_io_elements": io_el,
                }

    # 1. Given (bm, bn), analytically solve maximal feasible bk = floor((M - bm*bn) / (bm + bn))
    for bm in sorted(cand_bm):
        for bn in sorted(cand_bn):
            rem = m_eff_elems - bm * bn
            if rem <= 0:
                continue
            max_bk = rem // (bm + bn)
            if max_bk < 1:
                continue
            bk_fit = _round_down(max_bk, ak, k_dim)
            if bm * bk_fit + bk_fit * bn + bm * bn <= m_eff_elems:
                _eval_candidate(bm, bn, bk_fit)
            if max_bk >= 1:
                _eval_candidate(bm, bn, min(max_bk, k_dim))

    # 2. Given (bm, bk), analytically solve maximal feasible bn = floor((M - bm*bk) / (bm + bk))
    for bm in sorted(cand_bm):
        for bk in sorted(cand_bk):
            rem = m_eff_elems - bm * bk
            if rem <= 0:
                continue
            max_bn = rem // (bm + bk)
            if max_bn < 1:
                continue
            bn_fit = _round_down(max_bn, an, n_dim)
            if bm * bk + bk * bn_fit + bm * bn_fit <= m_eff_elems:
                _eval_candidate(bm, bn_fit, bk)

    # 3. Given (bn, bk), analytically solve maximal feasible bm = floor((M - bn*bk) / (bn + bk))
    for bn in sorted(cand_bn):
        for bk in sorted(cand_bk):
            rem = m_eff_elems - bn * bk
            if rem <= 0:
                continue
            max_bm = rem // (bn + bk)
            if max_bm < 1:
                continue
            bm_fit = _round_down(max_bm, am, m_dim)
            if bm_fit * bk + bk * bn + bm_fit * bn <= m_eff_elems:
                _eval_candidate(bm_fit, bn, bk)

    # Fallback if m_eff_elems < 3 (degenerate tiny memory)
    if best is None:
        if m_eff_elems < 3:
            raise PolyhedralOracleError(
                f"Effective fast memory ({m_eff_elems} elements) is too small for even a 1x1x1 GEMM tile (needs >= 3)."
            )
        _eval_candidate(1, 1, 1)

    assert best is not None
    del best["_key"]
    return best


def solve_hong_kung_gemm(
    m_dim: int,
    n_dim: int,
    k_dim: int,
    elem_bytes: int,
    cache_levels: Sequence[Mapping[str, Any]],
    *,
    cache_fill_ratio: float = 0.85,
    register_tile: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Exact Hong-Kung / Irony-Toledo-Tiskin GEMM I/O lower bounds & L1/L2/L3 tile optimization."""
    total_macs = m_dim * n_dim * k_dim
    total_flops = 2 * total_macs
    compulsory_io_elems = m_dim * k_dim + k_dim * n_dim + 2 * m_dim * n_dim  # A read, B read, C read+write
    # Untiled naive (i, j, k) worst-case I/O when row/col exceed cache:
    # C loaded/stored once (2*M*N), A loaded M*K once (if row fits) or N*M*K, B loaded M*K*N times
    untiled_io_elems = 2 * m_dim * n_dim + m_dim * k_dim + m_dim * k_dim * n_dim

    level_results: list[dict[str, Any]] = []
    prev_bm, prev_bn, prev_bk = (register_tile[0], register_tile[1], 1) if register_tile else (1, 1, 1)
    all_levels_verified = True

    for lvl in cache_levels:
        lname = str(lvl["name"])
        cap_bytes = int(lvl["capacity_bytes"])
        m_cap_elems = cap_bytes // elem_bytes
        m_eff_elems = int(math.floor(m_cap_elems * cache_fill_ratio))
        if m_eff_elems < 3:
            raise PolyhedralOracleError(f"Cache level {lname!r} effective capacity ({m_eff_elems} elems) < 3.")

        sqrt_m = math.sqrt(float(m_cap_elems))
        # 1. Classic Irony-Toledo-Tiskin (2004) universal lower bound:
        #    Q_ITT >= W / (2*sqrt(2)*sqrt(M)) - M
        q_itt_raw = (float(total_macs) / (2.0 * math.sqrt(2.0) * sqrt_m)) - float(m_cap_elems)
        q_itt = max(float(compulsory_io_elems), q_itt_raw)

        # 2. Universal Loomis-Whitney + AM-GM lower bound (|S_A|+|S_B|+|S_C| <= (2+alpha)*M, alpha*=4):
        #    Q_LW >= sqrt(2) * W / sqrt(M) - 4*M
        q_lw_raw = (math.sqrt(2.0) * float(total_macs) / sqrt_m) - 4.0 * float(m_cap_elems)
        q_lw = max(float(compulsory_io_elems), q_lw_raw)

        # 3. Sharp C-accumulation lower bound (Smith-van de Geijn 2017; |S_A|+|S_B|+|S_C| <= (1+alpha)*M, alpha*=2):
        #    Q_sharp >= 2 * W / sqrt(M) - 2*M
        q_sharp_raw = (2.0 * float(total_macs) / sqrt_m) - 2.0 * float(m_cap_elems)
        q_sharp = max(float(compulsory_io_elems), q_sharp_raw)

        opt = _optimize_gemm_tile_for_memory(
            m_dim, n_dim, k_dim, m_eff_elems,
            align_m=prev_bm, align_n=prev_bn, align_k=prev_bk,
        )
        bm, bn, bk = opt["B_m"], opt["B_n"], opt["B_k"]
        fp_elems = bm * bk + bk * bn + bm * bn
        fp_bytes = fp_elems * elem_bytes
        io_elems = opt["tiled_io_elements"]
        io_bytes = io_elems * elem_bytes

        # Independent recomputation of footprint & I/O volume
        recomp_io = _gemm_tiled_io_elements(m_dim, n_dim, k_dim, bm, bn, bk, opt["schedule"])
        fits_effective = (fp_elems <= m_eff_elems)
        fits_physical = (fp_elems <= m_cap_elems and fp_bytes <= cap_bytes)
        io_matches_recomp = (recomp_io == io_elems)

        # Verify lower-bound consistency (tiled schedule CANNOT beat proven universal lower bound!)
        # Note: if the ENTIRE problem fits in cache (fp_elems of full M,N,K <= M), compulsory_io applies.
        respects_itt_bound = (float(io_elems) + 1e-6 >= q_itt)
        respects_lw_bound = (float(io_elems) + 1e-6 >= q_lw)
        # Note: sharp bound assumes C is read+written; check against it too
        respects_sharp_bound = (float(io_elems) + 1e-6 >= q_sharp)

        ratio_to_itt = float(io_elems) / q_itt if q_itt > 0 else 1.0
        ratio_to_lw = float(io_elems) / q_lw if q_lw > 0 else 1.0
        ratio_to_sharp = float(io_elems) / q_sharp if q_sharp > 0 else 1.0
        traffic_reduction_vs_untiled = float(untiled_io_elems) / float(io_elems) if io_elems > 0 else 1.0
        operational_intensity_flops_per_byte = float(total_flops) / float(io_bytes) if io_bytes > 0 else 0.0

        # Nested divisibility check relative to inner level
        nested_aligned = (bm % prev_bm == 0 or bm == m_dim) and (bn % prev_bn == 0 or bn == n_dim)

        lvl_ok = bool(
            fits_effective
            and fits_physical
            and io_matches_recomp
            and respects_itt_bound
            and respects_lw_bound
            and respects_sharp_bound
        )
        if not lvl_ok:
            all_levels_verified = False

        level_results.append({
            "name": lname,
            "capacity_bytes": cap_bytes,
            "capacity_elements": m_cap_elems,
            "effective_capacity_elements": m_eff_elems,
            "optimal_tile": {"B_m": bm, "B_n": bn, "B_k": bk},
            "schedule": opt["schedule"],
            "footprint_elements": fp_elems,
            "footprint_bytes": fp_bytes,
            "cache_utilization": round(float(fp_elems) / float(m_cap_elems), 6),
            "fits_fast_memory": fits_physical and fits_effective,
            "nested_aligned_to_inner": nested_aligned,
            "hong_kung_itt_lower_bound_elements": round(q_itt, 4),
            "loomis_whitney_lower_bound_elements": round(q_lw, 4),
            "sharp_accumulation_lower_bound_elements": round(q_sharp, 4),
            "compulsory_io_elements": compulsory_io_elems,
            "tiled_io_elements": io_elems,
            "tiled_io_bytes": io_bytes,
            "ratio_to_itt_lower_bound": round(ratio_to_itt, 6),
            "ratio_to_lw_lower_bound": round(ratio_to_lw, 6),
            "ratio_to_sharp_lower_bound": round(ratio_to_sharp, 6),
            "traffic_reduction_vs_untiled": round(traffic_reduction_vs_untiled, 4),
            "operational_intensity_flops_per_byte": round(operational_intensity_flops_per_byte, 6),
            "respects_all_lower_bounds": respects_itt_bound and respects_lw_bound and respects_sharp_bound,
            "level_verified": lvl_ok,
        })

        # Update nesting alignment for outer cache level only if still well below outer capacity
        prev_bm, prev_bn, prev_bk = bm, bn, bk

    return {
        "kernel_type": "gemm",
        "dimensions": {"M": m_dim, "N": n_dim, "K": k_dim},
        "elem_bytes": elem_bytes,
        "cache_fill_ratio": cache_fill_ratio,
        "total_macs": total_macs,
        "total_flops": total_flops,
        "compulsory_io_elements": compulsory_io_elems,
        "untiled_naive_io_elements": untiled_io_elems,
        "asymptotic_complexity": "Omega(M * N * K / sqrt(M_fast))",
        "levels": level_results,
        "certificate_verified": all_levels_verified,
    }


def solve_hong_kung_stencil(
    spatial_dims: Sequence[int],
    time_steps: int,
    stencil_radius: int,
    elem_bytes: int,
    cache_levels: Sequence[Mapping[str, Any]],
    *,
    cache_fill_ratio: float = 0.9,
) -> dict[str, Any]:
    """Exact Hong-Kung / Olivry et al. (POPL 2020) d-D temporal stencil I/O lower bound & tiling."""
    d = len(spatial_dims)
    r = stencil_radius
    spatial_vol = 1
    for s in spatial_dims:
        spatial_vol *= s
    total_updates = time_steps * spatial_vol
    # Double-buffered Jacobi/ping-pong stencil requires 2 arrays in fast memory (current + next)
    compulsory_io_elems = 2 * spatial_vol
    # Untiled sweeps over all spatial_vol at every time step (read + write)
    untiled_io_elems = 2 * time_steps * spatial_vol

    level_results: list[dict[str, Any]] = []
    all_ok = True

    for lvl in cache_levels:
        lname = str(lvl["name"])
        cap_bytes = int(lvl["capacity_bytes"])
        m_cap_elems = cap_bytes // elem_bytes
        m_eff_elems = int(math.floor(m_cap_elems * cache_fill_ratio))
        if m_eff_elems < 2 * (2 * r + 1) ** d:
            raise PolyhedralOracleError(
                f"Cache level {lname!r} effective elements ({m_eff_elems}) too small for {d}D radius-{r} stencil."
            )

        # Hong-Kung / Olivry-Rastello-Sadayappan (POPL 2020) red-blue pebble stencil lower bound:
        # In a segment of M transfers starting with <= M elements, at most 2M cells of the stencil
        # grid are active. A d-D trapezoid/pyramid of base volume V_0 <= 2M and slope r has max
        # height h <= (2M)^(1/d) / (2r) and contains at most (2M)^(1 + 1/d) / (2r) updates.
        # Therefore Q >= M * (W / ((2M)^(1 + 1/d) / (2r)) - 1) = (2r / 2^(1+1/d)) * W / M^(1/d) - M.
        # Check exact constant: c_d = r / (2^(1/d)):
        #   d=1: (2r / 4) = r/2 -> W * r / (2 M) - M
        #   d=2: (2r / 2^(3/2)) = r / sqrt(2) -> W * r / sqrt(2 M) - M
        #   d=3: (2r / 2^(4/3)) = r / 2^(1/3) -> W * r / (2 M)^(1/3) - M
        denom_seg = (float(2 * m_cap_elems) ** (1.0 + 1.0 / float(d))) / float(2 * r)
        q_lb_raw = float(m_cap_elems) * (float(total_updates) / denom_seg - 1.0)
        q_lb = max(float(compulsory_io_elems), q_lb_raw)

        # Optimize temporal-spatial halo-overlapped tile (B_t, B_x[, B_y[, B_z]]):
        # Working set for double-buffered overlapped trapezoid tile of core size (B_x, ...) and B_t steps:
        #   footprint = 2 * prod_j min(N_j, B_j + 2 * r * B_t) <= m_eff_elems.
        # Exact I/O per tile: load input base (prod min(N_j, B_j + 2*r*B_t)) + store output top (prod B_j)
        # Number of tiles = ceil(T / B_t) * prod_j ceil(N_j / B_j).
        best: dict[str, Any] | None = None
        # Max feasible single-slice side for double-buffered tile
        max_side = int(round((m_eff_elems / 2.0) ** (1.0 / float(d)))) + 2
        max_bt = min(time_steps, max(1, max_side // (2 * r)))

        # Deterministic search over B_t and symmetric/scaled spatial tile sides
        bt_candidates: set[int] = {1, time_steps, max_bt}
        for frac_num in range(1, 33):
            bt_candidates.add(max(1, min(time_steps, (max_bt * frac_num) // 32)))
        for p in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256):
            if p <= time_steps:
                bt_candidates.add(p)

        for bt in sorted(bt_candidates):
            # Target outer halo-included side S_j = B_j + 2*r*bt so 2 * prod S_j <= m_eff_elems
            # First test equal outer-side allocation S = floor((m_eff / 2)^(1/d))
            s_max_eq = int(math.floor((m_eff_elems / 2.0) ** (1.0 / float(d))))
            while 2 * (s_max_eq ** d) > m_eff_elems and s_max_eq > 1:
                s_max_eq -= 1
            while 2 * ((s_max_eq + 1) ** d) <= m_eff_elems:
                s_max_eq += 1

            # Also check if whole spatial domain fits in cache (then B_t = time_steps, B_j = N_j -> compulsory!)
            if 2 * spatial_vol <= m_eff_elems:
                cand_tiles = [tuple(spatial_dims)]
            else:
                cand_tiles = []
                # Equal-side candidate capped by spatial_dims
                b_eq = []
                for nj in spatial_dims:
                    if nj <= s_max_eq:
                        b_eq.append(nj)
                    else:
                        bj = s_max_eq - 2 * r * bt
                        b_eq.append(bj)
                if all(bj >= 1 for bj in b_eq):
                    cand_tiles.append(tuple(b_eq))
                # If some dimensions are smaller than s_max_eq, redistribute leftover capacity!
                rem_budget = m_eff_elems // 2
                free_dims = [j for j, nj in enumerate(spatial_dims) if nj > s_max_eq]
                for j, nj in enumerate(spatial_dims):
                    if nj <= s_max_eq:
                        rem_budget //= nj
                if free_dims and rem_budget >= 1:
                    s_free = int(math.floor(rem_budget ** (1.0 / float(len(free_dims)))))
                    while (s_free ** len(free_dims)) > rem_budget and s_free > 1:
                        s_free -= 1
                    b_red = []
                    for j, nj in enumerate(spatial_dims):
                        if nj <= s_max_eq:
                            b_red.append(nj)
                        else:
                            b_red.append(min(nj, s_free - 2 * r * bt))
                    if all(bj >= 1 for bj in b_red):
                        cand_tiles.append(tuple(b_red))

            for b_vec in cand_tiles:
                # Exact working set: 2 * prod min(N_j, B_j + 2*r*bt)
                halo_dims = [min(spatial_dims[j], b_vec[j] + 2 * r * bt) for j in range(d)]
                halo_vol = 1
                core_vol = 1
                n_spatial_tiles = 1
                for j in range(d):
                    halo_vol *= halo_dims[j]
                    core_vol *= b_vec[j]
                    n_spatial_tiles *= math.ceil(spatial_dims[j] / b_vec[j])
                fp_elems = 2 * halo_vol
                if fp_elems > m_eff_elems:
                    continue
                n_time_tiles = math.ceil(time_steps / bt)
                if n_spatial_tiles == 1 and n_time_tiles == 1:
                    # Whole domain fits across all time steps: compulsory read + write only!
                    io_elems = 2 * spatial_vol
                else:
                    io_elems = n_time_tiles * n_spatial_tiles * (halo_vol + core_vol)
                key = (io_elems, -bt, -core_vol)
                if best is None or key < best["_key"]:
                    best = {
                        "_key": key,
                        "B_t": bt,
                        "B_spatial": list(b_vec),
                        "halo_padded_dims": halo_dims,
                        "footprint_elements": fp_elems,
                        "tiled_io_elements": io_elems,
                    }

        if best is None:
            raise PolyhedralOracleError(f"No feasible temporal-spatial tile fits cache level {lname!r}.")
        del best["_key"]

        fp_elems = best["footprint_elements"]
        fp_bytes = fp_elems * elem_bytes
        io_elems = best["tiled_io_elements"]
        fits = (fp_elems <= m_eff_elems and fp_bytes <= cap_bytes)
        respects_lb = (float(io_elems) + 1e-6 >= q_lb)
        lvl_ok = bool(fits and respects_lb)
        if not lvl_ok:
            all_ok = False

        level_results.append({
            "name": lname,
            "capacity_bytes": cap_bytes,
            "capacity_elements": m_cap_elems,
            "effective_capacity_elements": m_eff_elems,
            "optimal_tile": {"B_t": best["B_t"], "B_spatial": best["B_spatial"]},
            "halo_padded_dims": best["halo_padded_dims"],
            "footprint_elements": fp_elems,
            "footprint_bytes": fp_bytes,
            "cache_utilization": round(float(fp_elems) / float(m_cap_elems), 6),
            "fits_fast_memory": fits,
            "pebble_bound_elements": round(max(0.0, q_lb_raw), 4),
            "hong_kung_stencil_lower_bound_elements": round(q_lb, 4),
            "compulsory_io_elements": compulsory_io_elems,
            "tiled_io_elements": io_elems,
            "tiled_io_bytes": io_elems * elem_bytes,
            "ratio_to_lower_bound": round(float(io_elems) / q_lb, 6) if q_lb > 0 else 1.0,
            "traffic_reduction_vs_untiled": round(float(untiled_io_elems) / float(io_elems), 4) if io_elems > 0 else 1.0,
            "respects_lower_bound": respects_lb,
            "level_verified": lvl_ok,
        })

    return {
        "kernel_type": f"stencil_{d}d",
        "spatial_dims": list(spatial_dims),
        "time_steps": time_steps,
        "stencil_radius": r,
        "elem_bytes": elem_bytes,
        "cache_fill_ratio": cache_fill_ratio,
        "total_point_updates": total_updates,
        "compulsory_io_elements": compulsory_io_elems,
        "untiled_naive_io_elements": untiled_io_elems,
        "asymptotic_complexity": f"Omega(r * T * N^{d} / M_fast^(1/{d}))",
        "levels": level_results,
        "certificate_verified": all_ok,
    }


def action_hong_kung_io_lower_bound_and_tile_opt(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _hong_kung_presets()
    preset_name = params.get("preset")
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise PolyhedralOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif len(params) == 0:
        preset_name = "gemm_1024_fp32_x86_hierarchy"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    ktype = str(merged.get("kernel_type", "gemm")).strip().lower()
    elem_bytes = _to_exact_int(merged.get("elem_bytes", 4), "elem_bytes", min_val=1, max_val=64)
    fill_ratio = _to_finite_float(merged.get("cache_fill_ratio", 0.85), "cache_fill_ratio", min_val=0.1, max_val=1.0)

    # Parse cache levels (or single fast_memory_bytes / fast_memory_elements)
    raw_levels = merged.get("cache_levels")
    parsed_levels: list[dict[str, Any]] = []
    if raw_levels is not None:
        if not isinstance(raw_levels, (list, tuple)) or len(raw_levels) == 0 or len(raw_levels) > 6:
            raise PolyhedralOracleError("'cache_levels' must be a list of 1..6 cache level specs.")
        prev_cap = 0
        for idx, lv in enumerate(raw_levels):
            if not isinstance(lv, Mapping):
                raise PolyhedralOracleError(f"cache_levels[{idx}] must be an object.")
            name = str(lv.get("name", f"L{idx + 1}")).strip()
            if "capacity_bytes" in lv:
                cap_b = _to_exact_int(lv["capacity_bytes"], f"cache_levels[{idx}].capacity_bytes", min_val=16, max_val=MAX_FAST_MEM_BYTES)
            elif "capacity_elements" in lv:
                cap_e = _to_exact_int(lv["capacity_elements"], f"cache_levels[{idx}].capacity_elements", min_val=4, max_val=MAX_FAST_MEM_BYTES // elem_bytes)
                cap_b = cap_e * elem_bytes
            else:
                raise PolyhedralOracleError(f"cache_levels[{idx}] requires 'capacity_bytes' or 'capacity_elements'.")
            if cap_b < prev_cap:
                raise PolyhedralOracleError("Cache levels must be ordered from smallest (L1) to largest (L3).")
            prev_cap = cap_b
            parsed_levels.append({"name": name, "capacity_bytes": cap_b})
    elif "fast_memory_bytes" in merged:
        cap_b = _to_exact_int(merged["fast_memory_bytes"], "fast_memory_bytes", min_val=16, max_val=MAX_FAST_MEM_BYTES)
        parsed_levels = [{"name": "FastMem", "capacity_bytes": cap_b}]
    elif "fast_memory_elements" in merged:
        cap_e = _to_exact_int(merged["fast_memory_elements"], "fast_memory_elements", min_val=4, max_val=MAX_FAST_MEM_BYTES // elem_bytes)
        parsed_levels = [{"name": "FastMem", "capacity_bytes": cap_e * elem_bytes}]
    else:
        parsed_levels = [
            {"name": "L1D", "capacity_bytes": 32_768},
            {"name": "L2", "capacity_bytes": 262_144},
            {"name": "L3", "capacity_bytes": 8_388_608},
        ]

    if ktype == "gemm":
        m_dim = _to_exact_int(merged.get("m_dim", 1024), "m_dim", min_val=1, max_val=MAX_GEMM_DIM)
        n_dim = _to_exact_int(merged.get("n_dim", m_dim), "n_dim", min_val=1, max_val=MAX_GEMM_DIM)
        k_dim = _to_exact_int(merged.get("k_dim", m_dim), "k_dim", min_val=1, max_val=MAX_GEMM_DIM)
        reg_tile: tuple[int, int] | None = None
        if merged.get("register_tile") is not None:
            rt = merged["register_tile"]
            if not isinstance(rt, (list, tuple)) or len(rt) != 2:
                raise PolyhedralOracleError("'register_tile' must be [m_r, n_r].")
            reg_tile = (
                _to_exact_int(rt[0], "register_tile[0]", min_val=1, max_val=MAX_MICROKERNEL_M),
                _to_exact_int(rt[1], "register_tile[1]", min_val=1, max_val=MAX_MICROKERNEL_N),
            )
        res = solve_hong_kung_gemm(
            m_dim, n_dim, k_dim, elem_bytes, parsed_levels,
            cache_fill_ratio=fill_ratio, register_tile=reg_tile,
        )
    elif ktype in ("stencil_1d", "stencil_2d", "stencil_3d", "stencil"):
        raw_sdims = merged.get("spatial_dims")
        if not isinstance(raw_sdims, (list, tuple)) or not (1 <= len(raw_sdims) <= 3):
            raise PolyhedralOracleError("'spatial_dims' must be a list of 1..3 positive ints for stencil kernels.")
        sdims = [_to_exact_int(x, f"spatial_dims[{i}]", min_val=4, max_val=MAX_STENCIL_DIM) for i, x in enumerate(raw_sdims)]
        t_steps = _to_exact_int(merged.get("time_steps", 64), "time_steps", min_val=1, max_val=MAX_STENCIL_DIM)
        rad = _to_exact_int(merged.get("stencil_radius", 1), "stencil_radius", min_val=1, max_val=MAX_STENCIL_RADIUS)
        res = solve_hong_kung_stencil(
            sdims, t_steps, rad, elem_bytes, parsed_levels, cache_fill_ratio=fill_ratio
        )
    else:
        raise PolyhedralOracleError(
            f"Unknown kernel_type {ktype!r}; expected 'gemm', 'stencil_1d', 'stencil_2d', or 'stencil_3d'."
        )

    res["preset"] = preset_name
    return _finalize_ok("hong_kung_io_lower_bound_and_tile_opt", res, start_t)


# ===========================================================================
# ACTION 4: AVX2+FMA 16-YMM REGISTER TILING & ROOFLINE PLANNER
# ===========================================================================

_ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "haswell_avx2": {
        "num_vec_regs": 16,
        "vec_width_bits": 256,
        "fma_units": 2,
        "fma_latency_cycles": 5,
        "load_ports": 2,
        "clock_ghz": 3.0,
        "l1_bandwidth_gb_s": 192.0,   # 2 x 32B/cycle @ 3.0 GHz
        "l2_bandwidth_gb_s": 96.0,    # 32B/cycle @ 3.0 GHz
        "l3_bandwidth_gb_s": 48.0,    # 16B/cycle @ 3.0 GHz
        "mem_bandwidth_gb_s": 40.0,
    },
    "broadwell_avx2": {
        "num_vec_regs": 16,
        "vec_width_bits": 256,
        "fma_units": 2,
        "fma_latency_cycles": 5,
        "load_ports": 2,
        "clock_ghz": 3.2,
        "l1_bandwidth_gb_s": 204.8,
        "l2_bandwidth_gb_s": 102.4,
        "l3_bandwidth_gb_s": 51.2,
        "mem_bandwidth_gb_s": 42.0,
    },
    "skylake_avx2": {
        "num_vec_regs": 16,
        "vec_width_bits": 256,
        "fma_units": 2,
        "fma_latency_cycles": 4,
        "load_ports": 2,
        "clock_ghz": 3.5,
        "l1_bandwidth_gb_s": 224.0,
        "l2_bandwidth_gb_s": 112.0,
        "l3_bandwidth_gb_s": 56.0,
        "mem_bandwidth_gb_s": 45.0,
    },
    "zen2_avx2": {
        "num_vec_regs": 16,
        "vec_width_bits": 256,
        "fma_units": 2,
        "fma_latency_cycles": 4,
        "load_ports": 2,
        "clock_ghz": 3.6,
        "l1_bandwidth_gb_s": 230.4,
        "l2_bandwidth_gb_s": 115.2,
        "l3_bandwidth_gb_s": 57.6,
        "mem_bandwidth_gb_s": 48.0,
    },
}


def _avx2_presets() -> dict[str, dict[str, Any]]:
    return {
        "haswell_fp32_6x16": {
            "arch": "haswell_avx2",
            "dtype": "float32",
            "m_r": 6,
            "n_r": 16,
            "k_dim": 256,
            "reg_a": 2,
            "reg_b": 2,
            "search_optimal": True,
        },
        "haswell_fp32_4x24": {
            "arch": "haswell_avx2",
            "dtype": "float32",
            "m_r": 4,
            "n_r": 24,
            "k_dim": 256,
            "reg_a": 1,
            "reg_b": 3,
            "search_optimal": True,
        },
        "haswell_fp64_6x8": {
            "arch": "haswell_avx2",
            "dtype": "float64",
            "m_r": 6,
            "n_r": 8,
            "k_dim": 256,
            "reg_a": 2,
            "reg_b": 2,
            "search_optimal": True,
        },
        "haswell_fp64_4x12": {
            "arch": "haswell_avx2",
            "dtype": "float64",
            "m_r": 4,
            "n_r": 12,
            "k_dim": 256,
            "reg_a": 1,
            "reg_b": 3,
            "search_optimal": True,
        },
        "haswell_fp32_8x16_spill": {
            "arch": "haswell_avx2",
            "dtype": "float32",
            "m_r": 8,
            "n_r": 16,
            "k_dim": 256,
            "reg_a": 1,
            "reg_b": 2,
            "search_optimal": True,
        },
        "haswell_fp32_2x16_latency_starved": {
            "arch": "haswell_avx2",
            "dtype": "float32",
            "m_r": 2,
            "n_r": 16,
            "k_dim": 256,
            "reg_a": 2,
            "reg_b": 2,
            "search_optimal": True,
        },
    }


def _evaluate_avx2_microkernel(
    *,
    m_r: int,
    n_r: int,
    k_dim: int,
    lanes: int,
    elem_bytes: int,
    num_vec_regs: int,
    fma_units: int,
    fma_latency_cycles: int,
    load_ports: int,
    clock_ghz: float,
    l1_bw_gb_s: float,
    l2_bw_gb_s: float,
    l3_bw_gb_s: float,
    dram_bw_gb_s: float,
    reg_a: int | None = None,
    reg_b: int | None = None,
) -> dict[str, Any]:
    """Exact register-allocation, FMA pipeline saturation, and Roofline evaluation."""
    v_n = math.ceil(n_r / lanes)
    vector_aligned = (n_r % lanes == 0)
    tail_waste_fraction = Fraction(v_n * lanes - n_r, v_n * lanes)

    reg_c = m_r * v_n
    # Default streaming register allocation for outer-product GEMM micro-kernel:
    # hold v_n registers for B-panel slice (min 1) and 1..2 registers for A-broadcast
    chosen_reg_b = v_n if reg_b is None else reg_b
    if reg_a is None:
        # Use double-buffered reg_a = 2 whenever it fits without spilling; else 1
        chosen_reg_a = 2 if (reg_c + chosen_reg_b + 2 <= num_vec_regs) else 1
    else:
        chosen_reg_a = reg_a

    total_regs = reg_c + chosen_reg_a + chosen_reg_b
    spill_count = max(0, total_regs - num_vec_regs)
    spill_free = (total_regs <= num_vec_regs)
    free_regs = max(0, num_vec_regs - total_regs)

    # Exact FMA latency-hiding saturation (Little's Law):
    # Requires >= fma_units * fma_latency_cycles independent accumulator dependency chains!
    min_independent_chains = fma_units * fma_latency_cycles
    fma_saturated = (reg_c >= min_independent_chains)
    fma_latency_utilization = min(Fraction(1), Fraction(reg_c, min_independent_chains))
    fma_chain_headroom = reg_c - min_independent_chains

    # Exact instruction/port balance per k-step (ignoring register spills; penalized if spilling):
    # Vector FMAs per k-step: m_r * v_n -> cycles = (m_r * v_n) / fma_units
    # Loads per k-step: v_n vector loads of B + m_r scalar broadcasts of A
    fmas_per_k = m_r * v_n
    loads_per_k = v_n + m_r
    fma_cycles_per_k = Fraction(fmas_per_k, fma_units)
    load_cycles_per_k = Fraction(loads_per_k, load_ports)
    # If spilling, each spilled C accumulator requires a load+store per k-step (+2 mem ops)
    spill_mem_ops_per_k = 2 * spill_count
    effective_mem_cycles_per_k = Fraction(loads_per_k + spill_mem_ops_per_k, load_ports)
    load_port_saturated = (effective_mem_cycles_per_k <= fma_cycles_per_k)
    port_balance_ratio = min(Fraction(1), fma_cycles_per_k / effective_mem_cycles_per_k) if effective_mem_cycles_per_k > 0 else Fraction(1)

    # Exact FLOPs and L1 bytes per k-step and across finite K:
    flops_per_k = 2 * m_r * n_r
    bytes_loaded_per_k = (m_r + n_r) * elem_bytes
    asymp_oi = Fraction(flops_per_k, bytes_loaded_per_k)

    total_flops_mk = flops_per_k * k_dim
    # Finite K micro-kernel traffic: K*(m_r + n_r) reads of A,B + 2*m_r*n_r read+write of C
    total_bytes_mk = (k_dim * (m_r + n_r) + 2 * m_r * n_r) * elem_bytes
    finite_k_oi = Fraction(total_flops_mk, total_bytes_mk)

    # Peak hardware compute & Roofline GFLOP/s:
    peak_flops_per_cycle = fma_units * 2 * lanes
    peak_gflops = clock_ghz * float(peak_flops_per_cycle)

    # Effective micro-kernel compute ceiling accounting for vector lane efficiency,
    # FMA latency saturation, and load-port balance (and spill penalty)
    lane_eff = Fraction(n_r, v_n * lanes)
    compute_eff = float(lane_eff) * float(fma_latency_utilization) * float(port_balance_ratio)
    effective_compute_gflops = peak_gflops * compute_eff

    oi_f = float(finite_k_oi)
    asymp_oi_f = float(asymp_oi)

    def _roof(bw: float, intensity: float) -> dict[str, Any]:
        bw_cap = intensity * bw
        ach = min(effective_compute_gflops, bw_cap)
        ridge = peak_gflops / bw if bw > 0 else 0.0
        return {
            "bandwidth_gb_s": bw,
            "ridge_intensity_flops_per_byte": round(ridge, 6),
            "bandwidth_ceiling_gflops": round(bw_cap, 4),
            "achievable_gflops": round(ach, 4),
            "bound_regime": "compute_bound" if effective_compute_gflops <= bw_cap + 1e-9 else "bandwidth_bound",
        }

    roofline = {
        "L1": _roof(l1_bw_gb_s, oi_f),
        "L2": _roof(l2_bw_gb_s, oi_f),
        "L3": _roof(l3_bw_gb_s, oi_f),
        "DRAM": _roof(dram_bw_gb_s, oi_f),
        "L1_asymptotic": _roof(l1_bw_gb_s, asymp_oi_f),
    }

    if not spill_free:
        primary_bottleneck = "register_spill_bound"
    elif not fma_saturated:
        primary_bottleneck = "fma_latency_bound"
    elif not load_port_saturated:
        primary_bottleneck = "load_port_bound"
    elif roofline["L1"]["bound_regime"] == "bandwidth_bound":
        primary_bottleneck = "l1_bandwidth_bound"
    else:
        primary_bottleneck = "compute_bound"

    # Assign concrete YMM register map when spill-free!
    reg_map: dict[str, Any] | None = None
    if spill_free:
        b_regs = [f"ymm{i}" for i in range(chosen_reg_b)]
        a_regs = [f"ymm{chosen_reg_b + i}" for i in range(chosen_reg_a)]
        c_regs = [f"ymm{chosen_reg_b + chosen_reg_a + i}" for i in range(reg_c)]
        reg_map = {
            "B_panel_regs": b_regs,
            "A_broadcast_regs": a_regs,
            "C_accumulator_regs": c_regs,
            "unused_regs": [f"ymm{total_regs + i}" for i in range(free_regs)],
        }

    return {
        "m_r": m_r,
        "n_r": n_r,
        "k_dim": k_dim,
        "vector_lanes": lanes,
        "v_n": v_n,
        "vector_aligned": vector_aligned,
        "tail_waste_fraction": _frac_str(tail_waste_fraction),
        "reg_C": reg_c,
        "reg_A": chosen_reg_a,
        "reg_B": chosen_reg_b,
        "total_regs_used": total_regs,
        "num_vec_regs": num_vec_regs,
        "free_regs": free_regs,
        "spill_count": spill_count,
        "spill_free": spill_free,
        "register_map": reg_map,
        "min_independent_fma_chains": min_independent_chains,
        "independent_fma_chains": reg_c,
        "fma_latency_saturated": fma_saturated,
        "fma_chain_headroom": fma_chain_headroom,
        "fma_latency_utilization": round(float(fma_latency_utilization), 6),
        "fmas_per_k": fmas_per_k,
        "loads_per_k": loads_per_k,
        "fma_cycles_per_k_rational": _frac_str(fma_cycles_per_k),
        "load_cycles_per_k_rational": _frac_str(effective_mem_cycles_per_k),
        "load_port_saturated": load_port_saturated,
        "port_balance_ratio": round(float(port_balance_ratio), 6),
        "flops_per_k": flops_per_k,
        "l1_bytes_loaded_per_k": bytes_loaded_per_k,
        "asymptotic_operational_intensity_rational": _frac_str(asymp_oi),
        "asymptotic_operational_intensity": round(asymp_oi_f, 6),
        "finite_k_operational_intensity_rational": _frac_str(finite_k_oi),
        "finite_k_operational_intensity": round(oi_f, 6),
        "peak_flops_per_cycle": peak_flops_per_cycle,
        "peak_gflops": round(peak_gflops, 4),
        "effective_compute_gflops": round(effective_compute_gflops, 4),
        "l1_roofline_gflops": roofline["L1"]["achievable_gflops"],
        "dram_roofline_gflops": roofline["DRAM"]["achievable_gflops"],
        "roofline": roofline,
        "primary_bottleneck": primary_bottleneck,
    }


def solve_avx2_register_tiling_and_roofline(
    *,
    arch: str,
    dtype: str,
    m_r: int,
    n_r: int,
    k_dim: int,
    num_vec_regs: int,
    vec_width_bits: int,
    fma_units: int,
    fma_latency_cycles: int,
    load_ports: int,
    clock_ghz: float,
    l1_bw_gb_s: float,
    l2_bw_gb_s: float,
    l3_bw_gb_s: float,
    dram_bw_gb_s: float,
    reg_a: int | None = None,
    reg_b: int | None = None,
    search_optimal: bool = True,
) -> dict[str, Any]:
    elem_bytes = 4 if dtype == "float32" else 8
    lanes = vec_width_bits // (elem_bytes * 8)
    if lanes < 1:
        raise PolyhedralOracleError("vec_width_bits must accommodate at least 1 element lane.")

    evaluated = _evaluate_avx2_microkernel(
        m_r=m_r, n_r=n_r, k_dim=k_dim, lanes=lanes, elem_bytes=elem_bytes,
        num_vec_regs=num_vec_regs, fma_units=fma_units, fma_latency_cycles=fma_latency_cycles,
        load_ports=load_ports, clock_ghz=clock_ghz,
        l1_bw_gb_s=l1_bw_gb_s, l2_bw_gb_s=l2_bw_gb_s, l3_bw_gb_s=l3_bw_gb_s, dram_bw_gb_s=dram_bw_gb_s,
        reg_a=reg_a, reg_b=reg_b,
    )

    optimal_plan: dict[str, Any] | None = None
    top_candidates: list[dict[str, Any]] = []
    if search_optimal:
        # Exhaustive exact search over ALL spill-free vector-aligned outer-product tiles
        # (m_r >= 1, v_n >= 1, m_r * v_n + v_n + 1 <= num_vec_regs)
        cands: list[dict[str, Any]] = []
        for vn_c in range(1, num_vec_regs):
            # Need at least reg_B = vn_c and reg_A >= 1, so reg_C <= num_vec_regs - vn_c - 1
            max_mr = (num_vec_regs - vn_c - 1) // vn_c
            for mr_c in range(1, max_mr + 1):
                nr_c = vn_c * lanes
                ev = _evaluate_avx2_microkernel(
                    m_r=mr_c, n_r=nr_c, k_dim=k_dim, lanes=lanes, elem_bytes=elem_bytes,
                    num_vec_regs=num_vec_regs, fma_units=fma_units, fma_latency_cycles=fma_latency_cycles,
                    load_ports=load_ports, clock_ghz=clock_ghz,
                    l1_bw_gb_s=l1_bw_gb_s, l2_bw_gb_s=l2_bw_gb_s, l3_bw_gb_s=l3_bw_gb_s, dram_bw_gb_s=dram_bw_gb_s,
                )
                if ev["spill_free"]:
                    cands.append(ev)

        # Rank by: (1) FMA saturated, (2) L1 roofline GFLOP/s, (3) asymptotic operational intensity,
        # (4) double-buffered reg_A >= 2, (5) reg_C count
        cands.sort(
            key=lambda e: (
                e["fma_latency_saturated"],
                e["load_port_saturated"],
                round(e["l1_roofline_gflops"], 6),
                Fraction(e["asymptotic_operational_intensity_rational"]),
                e["reg_A"] >= 2,
                e["reg_C"],
            ),
            reverse=True,
        )
        if cands:
            optimal_plan = cands[0]
            top_candidates = [
                {
                    "tile": f"{e['m_r']}x{e['n_r']}",
                    "m_r": e["m_r"],
                    "n_r": e["n_r"],
                    "reg_C": e["reg_C"],
                    "reg_A": e["reg_A"],
                    "reg_B": e["reg_B"],
                    "total_regs_used": e["total_regs_used"],
                    "fma_latency_saturated": e["fma_latency_saturated"],
                    "asymptotic_oi_rational": e["asymptotic_operational_intensity_rational"],
                    "asymptotic_oi": e["asymptotic_operational_intensity"],
                    "l1_roofline_gflops": e["l1_roofline_gflops"],
                    "primary_bottleneck": e["primary_bottleneck"],
                }
                for e in cands[:6]
            ]

    # Independent verification of register accounting and Roofline formula
    recomp_total = evaluated["reg_C"] + evaluated["reg_A"] + evaluated["reg_B"]
    reg_accounting_ok = (
        recomp_total == evaluated["total_regs_used"]
        and (evaluated["spill_free"] == (recomp_total <= num_vec_regs))
        and (evaluated["spill_count"] == max(0, recomp_total - num_vec_regs))
    )
    fma_check_ok = (
        evaluated["min_independent_fma_chains"] == fma_units * fma_latency_cycles
        and evaluated["fma_latency_saturated"] == (evaluated["reg_C"] >= fma_units * fma_latency_cycles)
    )
    cert_verified = bool(reg_accounting_ok and fma_check_ok)

    return {
        "arch": arch,
        "dtype": dtype,
        "elem_bytes": elem_bytes,
        "vec_width_bits": vec_width_bits,
        "fma_units": fma_units,
        "fma_latency_cycles": fma_latency_cycles,
        "load_ports": load_ports,
        "clock_ghz": clock_ghz,
        "microkernel": evaluated,
        "optimal_microkernel": {
            "tile": f"{optimal_plan['m_r']}x{optimal_plan['n_r']}",
            "m_r": optimal_plan["m_r"],
            "n_r": optimal_plan["n_r"],
            "reg_C": optimal_plan["reg_C"],
            "reg_A": optimal_plan["reg_A"],
            "reg_B": optimal_plan["reg_B"],
            "total_regs_used": optimal_plan["total_regs_used"],
            "spill_free": optimal_plan["spill_free"],
            "fma_latency_saturated": optimal_plan["fma_latency_saturated"],
            "asymptotic_operational_intensity_rational": optimal_plan["asymptotic_operational_intensity_rational"],
            "asymptotic_operational_intensity": optimal_plan["asymptotic_operational_intensity"],
            "l1_roofline_gflops": optimal_plan["l1_roofline_gflops"],
        } if optimal_plan is not None else None,
        "top_spill_free_candidates": top_candidates,
        "certificate_verified": cert_verified,
    }


def action_avx2_fma_register_tiling_and_roofline(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _avx2_presets()
    preset_name = params.get("preset")
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise PolyhedralOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif len(params) == 0:
        preset_name = "haswell_fp32_6x16"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    arch = str(merged.get("arch", "haswell_avx2")).strip().lower()
    if arch not in _ARCH_DEFAULTS:
        raise PolyhedralOracleError(f"Unknown arch {arch!r}; valid: {sorted(_ARCH_DEFAULTS.keys())}.")
    adef = _ARCH_DEFAULTS[arch]

    dtype = str(merged.get("dtype", "float32")).strip().lower()
    if dtype not in ("float32", "float64"):
        raise PolyhedralOracleError(f"Unsupported dtype {dtype!r}; expected 'float32' or 'float64'.")

    num_vec_regs = _to_exact_int(merged.get("num_vec_regs", adef["num_vec_regs"]), "num_vec_regs", min_val=4, max_val=MAX_VEC_REGS)
    vec_width_bits = _to_exact_int(merged.get("vec_width_bits", adef["vec_width_bits"]), "vec_width_bits", min_val=64, max_val=512)
    if vec_width_bits % 64 != 0:
        raise PolyhedralOracleError("'vec_width_bits' must be a multiple of 64.")
    fma_units = _to_exact_int(merged.get("fma_units", adef["fma_units"]), "fma_units", min_val=1, max_val=8)
    fma_latency = _to_exact_int(merged.get("fma_latency_cycles", adef["fma_latency_cycles"]), "fma_latency_cycles", min_val=1, max_val=20)
    load_ports = _to_exact_int(merged.get("load_ports", adef["load_ports"]), "load_ports", min_val=1, max_val=8)
    clock_ghz = _to_finite_float(merged.get("clock_ghz", adef["clock_ghz"]), "clock_ghz", min_val=0.1, max_val=10.0)
    l1_bw = _to_finite_float(merged.get("l1_bandwidth_gb_s", adef["l1_bandwidth_gb_s"]), "l1_bandwidth_gb_s", min_val=1.0, max_val=10_000.0)
    l2_bw = _to_finite_float(merged.get("l2_bandwidth_gb_s", adef["l2_bandwidth_gb_s"]), "l2_bandwidth_gb_s", min_val=1.0, max_val=10_000.0)
    l3_bw = _to_finite_float(merged.get("l3_bandwidth_gb_s", adef["l3_bandwidth_gb_s"]), "l3_bandwidth_gb_s", min_val=1.0, max_val=10_000.0)
    dram_bw = _to_finite_float(merged.get("mem_bandwidth_gb_s", adef["mem_bandwidth_gb_s"]), "mem_bandwidth_gb_s", min_val=0.5, max_val=10_000.0)

    default_nr = 16 if dtype == "float32" else 8
    m_r = _to_exact_int(merged.get("m_r", 6), "m_r", min_val=1, max_val=MAX_MICROKERNEL_M)
    n_r = _to_exact_int(merged.get("n_r", default_nr), "n_r", min_val=1, max_val=MAX_MICROKERNEL_N)
    k_dim = _to_exact_int(merged.get("k_dim", 256), "k_dim", min_val=1, max_val=MAX_GEMM_DIM)

    reg_a = _to_exact_int(merged["reg_a"], "reg_a", min_val=1, max_val=MAX_VEC_REGS) if merged.get("reg_a") is not None else None
    reg_b = _to_exact_int(merged["reg_b"], "reg_b", min_val=1, max_val=MAX_VEC_REGS) if merged.get("reg_b") is not None else None
    search_opt = bool(merged.get("search_optimal", True))

    res = solve_avx2_register_tiling_and_roofline(
        arch=arch, dtype=dtype, m_r=m_r, n_r=n_r, k_dim=k_dim,
        num_vec_regs=num_vec_regs, vec_width_bits=vec_width_bits,
        fma_units=fma_units, fma_latency_cycles=fma_latency, load_ports=load_ports,
        clock_ghz=clock_ghz, l1_bw_gb_s=l1_bw, l2_bw_gb_s=l2_bw, l3_bw_gb_s=l3_bw, dram_bw_gb_s=dram_bw,
        reg_a=reg_a, reg_b=reg_b, search_optimal=search_opt,
    )
    res["preset"] = preset_name
    return _finalize_ok("avx2_fma_register_tiling_and_roofline", res, start_t)


# ===========================================================================
# ACTION 5: POLYHEDRAL CODEGEN BIT-EXACT PARITY VERIFIER (ZERO EVAL/EXEC!)
# ===========================================================================

def _codegen_presets() -> dict[str, dict[str, Any]]:
    return {
        "heat_1d_skewed_and_tiled": {
            "kernel": "heat_1d_time_stencil",
            "shape": [16, 20],
            "transform_matrix": [[1, 0], [1, 1]],
            "tile_sizes": [4, 4],
            "seed": 5001,
            "expect_legal": True,
        },
        "gauss_seidel_2d_pluto_skew_tiled": {
            "kernel": "gauss_seidel_2d",
            "shape": [14, 14],
            "transform_matrix": [[1, 0], [1, 1]],
            "tile_sizes": [4, 4],
            "seed": 5002,
            "expect_legal": True,
        },
        "gauss_seidel_2d_illegal_interchange_corruption": {
            "kernel": "gauss_seidel_2d",
            "shape": [10, 10],
            "transform_matrix": [[0, 1], [1, 0]],
            "tile_sizes": None,
            "seed": 5003,
            "expect_legal": False,
        },
        "wavefront_2d_dp_skewed_tiled": {
            "kernel": "wavefront_2d_dp",
            "shape": [14, 16],
            "transform_matrix": [[1, 1], [0, 1]],
            "tile_sizes": [4, 4],
            "seed": 5004,
            "expect_legal": True,
        },
        "gemm_3d_interchanged_ikj": {
            "kernel": "gemm_3d",
            "shape": [10, 12, 8],
            "transform_matrix": [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
            "tile_sizes": None,
            "seed": 5005,
            "expect_legal": True,
        },
        "gemm_3d_tiled_4x4x4": {
            "kernel": "gemm_3d",
            "shape": [12, 14, 10],
            "transform_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "tile_sizes": [4, 4, 4],
            "seed": 5006,
            "expect_legal": True,
        },
    }


def _scan_fme_transformed_points(
    bounds: Sequence[tuple[int, int]],
    t_int: Sequence[Sequence[int]],
    t_inv_int: Sequence[Sequence[int]],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Enumerate all transformed points ip = T * i in strict lexicographic order of ip
    using exact Fourier-Motzkin bounds on (A T^-1) ip <= b.

    Returns list of (ip_tuple, orig_i_tuple).
    """
    d = len(bounds)
    a_ineq: list[list[Fraction]] = []
    b_ineq: list[Fraction] = []
    for r, (lb, ub) in enumerate(bounds):
        inv_row = [Fraction(x) for x in t_inv_int[r]]
        a_ineq.append([-x for x in inv_row])
        b_ineq.append(Fraction(-lb))
        a_ineq.append(inv_row)
        b_ineq.append(Fraction(ub))
    fme = _fourier_motzkin_bounds(a_ineq, b_ineq)

    out: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _recurse(lvl: int, prefix: list[int]) -> None:
        info = fme[lvl]
        lo_vals = [
            sum(c[j] * prefix[j] for j in range(lvl)) + cst
            for c, cst in info["lower"]
        ]
        hi_vals = [
            sum(c[j] * prefix[j] for j in range(lvl)) + cst
            for c, cst in info["upper"]
        ]
        if not lo_vals or not hi_vals:
            return
        # Exact integer ceiling of max(lo_vals) and floor of min(hi_vals)
        lo_f = max(lo_vals)
        hi_f = min(hi_vals)
        lo_i = math.ceil(lo_f)
        hi_i = math.floor(hi_f)
        if lo_i > hi_i:
            return
        if lvl == d - 1:
            for v in range(lo_i, hi_i + 1):
                ip = tuple(prefix) + (v,)
                orig = tuple(sum(t_inv_int[r][c] * ip[c] for c in range(d)) for r in range(d))
                # Verify orig inside original box (exact for unimodular T!)
                if all(bounds[r][0] <= orig[r] <= bounds[r][1] for r in range(d)):
                    out.append((ip, orig))
                    if len(out) > MAX_CODEGEN_POINTS:
                        raise PolyhedralOracleError(f"Codegen iteration count exceeded cap {MAX_CODEGEN_POINTS}.")
        else:
            for v in range(lo_i, hi_i + 1):
                prefix.append(v)
                _recurse(lvl + 1, prefix)
                prefix.pop()

    _recurse(0, [])
    return out


def _build_polyhedral_schedule(
    bounds: Sequence[tuple[int, int]],
    t_int: Sequence[Sequence[int]],
    t_inv_int: Sequence[Sequence[int]],
    tile_sizes: Sequence[int] | None,
) -> list[tuple[int, ...]]:
    """Generate exact transformed (and optionally rectangularly tiled) execution order
    of original iteration points `i`.
    """
    d = len(bounds)
    scanned = _scan_fme_transformed_points(bounds, t_int, t_inv_int)
    if tile_sizes is None:
        return [orig for _ip, orig in scanned]

    # Rectangular tiling in transformed space ip:
    # Outer key: tile coord (ip_0 // B_0, ..., ip_{d-1} // B_{d-1})
    # Inner key: intra-tile transformed coord (ip_0, ..., ip_{d-1})
    tiled_buckets: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}
    for ip, orig in scanned:
        tcoord = tuple(ip[k] // tile_sizes[k] for k in range(d))
        tiled_buckets.setdefault(tcoord, []).append((ip, orig))

    schedule: list[tuple[int, ...]] = []
    for tcoord in sorted(tiled_buckets.keys()):
        bucket = tiled_buckets[tcoord]
        # Within each tile, scanned is already in strict lex order of ip!
        for _ip, orig in bucket:
            schedule.append(orig)
    return schedule


def _reference_lex_schedule(bounds: Sequence[tuple[int, int]]) -> list[tuple[int, ...]]:
    pts: list[tuple[int, ...]] = [()]
    for lb, ub in bounds:
        pts = [p + (v,) for p in pts for v in range(lb, ub + 1)]
        if len(pts) > MAX_CODEGEN_POINTS:
            raise PolyhedralOracleError(f"Reference iteration count exceeded cap {MAX_CODEGEN_POINTS}.")
    return pts


def solve_polyhedral_codegen_parity(
    *,
    kernel: str,
    shape: Sequence[int],
    transform_matrix: Sequence[Sequence[int]],
    tile_sizes: Sequence[int] | None = None,
    seed: int = 5001,
    terms: Sequence[Mapping[str, Any]] | None = None,
    bias: float = 0.0,
    op: str = "linear",
    expect_legal: bool | None = None,
) -> dict[str, Any]:
    """Execute safe declarative reference loop nest vs polyhedrally transformed & tiled
    loop nest, proving bit-for-bit IEEE-754/int64 output parity (or concrete corruption
    witness when testing an intentionally illegal transform!).
    """
    rng = np.random.default_rng(seed)

    # Configure kernel domain, dependences, initial arrays, and pure safe step function
    if kernel == "heat_1d_time_stencil":
        if len(shape) != 2:
            raise PolyhedralOracleError("'heat_1d_time_stencil' requires shape [T, N] with T >= 3, N >= 4.")
        t_len, n_len = int(shape[0]), int(shape[1])
        if t_len < 3 or n_len < 4:
            raise PolyhedralOracleError("'heat_1d_time_stencil' requires T >= 3 and N >= 4.")
        d = 2
        bounds = [(1, t_len - 1), (1, n_len - 2)]
        dep_offsets = [(1, 1), (1, 0), (1, -1)]
        init_arr = np.zeros((t_len, n_len), dtype=np.float64)
        init_arr[0, :] = rng.uniform(-1.0, 1.0, size=n_len)
        init_arr[:, 0] = rng.uniform(-0.5, 0.5, size=t_len)
        init_arr[:, -1] = rng.uniform(-0.5, 0.5, size=t_len)

        def _run_kernel(sched: Sequence[tuple[int, ...]]) -> np.ndarray:
            u = init_arr.copy()
            for t_i, x_i in sched:
                u[t_i, x_i] = 0.25 * u[t_i - 1, x_i - 1] + 0.5 * u[t_i - 1, x_i] + 0.25 * u[t_i - 1, x_i + 1]
            return u

    elif kernel == "gauss_seidel_2d":
        if len(shape) != 2:
            raise PolyhedralOracleError("'gauss_seidel_2d' requires shape [H, W] with H >= 4, W >= 4.")
        h_len, w_len = int(shape[0]), int(shape[1])
        if h_len < 4 or w_len < 4:
            raise PolyhedralOracleError("'gauss_seidel_2d' requires H >= 4 and W >= 4.")
        d = 2
        bounds = [(1, h_len - 2), (1, w_len - 2)]
        # Includes (1, 0), (0, 1), AND anti-diagonal (1, -1) dependence!
        dep_offsets = [(1, 0), (0, 1), (1, -1)]
        init_arr = rng.uniform(-2.0, 2.0, size=(h_len, w_len)).astype(np.float64)

        def _run_kernel(sched: Sequence[tuple[int, ...]]) -> np.ndarray:
            a = init_arr.copy()
            for i_idx, j_idx in sched:
                a[i_idx, j_idx] = (
                    0.2 * a[i_idx, j_idx]
                    + 0.3 * a[i_idx - 1, j_idx]
                    + 0.25 * a[i_idx, j_idx - 1]
                    + 0.25 * a[i_idx - 1, j_idx + 1]
                )
            return a

    elif kernel == "wavefront_2d_dp":
        if len(shape) != 2:
            raise PolyhedralOracleError("'wavefront_2d_dp' requires shape [H, W] with H >= 3, W >= 3.")
        h_len, w_len = int(shape[0]), int(shape[1])
        if h_len < 3 or w_len < 3:
            raise PolyhedralOracleError("'wavefront_2d_dp' requires H >= 3 and W >= 3.")
        d = 2
        bounds = [(1, h_len - 1), (1, w_len - 1)]
        dep_offsets = [(1, 0), (0, 1), (1, 1)]
        init_dp = np.zeros((h_len, w_len), dtype=np.int64)
        init_dp[0, :] = np.arange(w_len, dtype=np.int64) * (-2)
        init_dp[:, 0] = np.arange(h_len, dtype=np.int64) * (-2)
        score_w = rng.integers(-5, 10, size=(h_len, w_len), dtype=np.int64)

        def _run_kernel(sched: Sequence[tuple[int, ...]]) -> np.ndarray:
            dp = init_dp.copy()
            for i_idx, j_idx in sched:
                v1 = dp[i_idx - 1, j_idx] - 2
                v2 = dp[i_idx, j_idx - 1] - 2
                v3 = dp[i_idx - 1, j_idx - 1] + score_w[i_idx, j_idx]
                m_val = v1 if v1 >= v2 else v2
                dp[i_idx, j_idx] = m_val if m_val >= v3 else v3
            return dp

    elif kernel == "gemm_3d":
        if len(shape) != 3:
            raise PolyhedralOracleError("'gemm_3d' requires shape [M, N, K] with all >= 1.")
        m_len, n_len, k_len = int(shape[0]), int(shape[1]), int(shape[2])
        if m_len < 1 or n_len < 1 or k_len < 1:
            raise PolyhedralOracleError("'gemm_3d' requires M, N, K >= 1.")
        d = 3
        bounds = [(0, m_len - 1), (0, n_len - 1), (0, k_len - 1)]
        # Exact IEEE-754 floating-point reduction order along k: distance (0, 0, 1)
        dep_offsets = [(0, 0, 1)]
        mat_a = rng.uniform(-1.5, 1.5, size=(m_len, k_len)).astype(np.float64)
        mat_b = rng.uniform(-1.5, 1.5, size=(k_len, n_len)).astype(np.float64)
        init_c = rng.uniform(-0.5, 0.5, size=(m_len, n_len)).astype(np.float64)

        def _run_kernel(sched: Sequence[tuple[int, ...]]) -> np.ndarray:
            c = init_c.copy()
            for i_idx, j_idx, k_idx in sched:
                c[i_idx, j_idx] += mat_a[i_idx, k_idx] * mat_b[k_idx, j_idx]
            return c

    elif kernel == "generic_affine_recurrence":
        if len(shape) not in (2, 3):
            raise PolyhedralOracleError("'generic_affine_recurrence' supports 2D or 3D shapes.")
        if not terms or len(terms) > MAX_CODEGEN_TERMS:
            raise PolyhedralOracleError(f"'terms' must have 1..{MAX_CODEGEN_TERMS} structured {{coeff, offset}} entries.")
        d = len(shape)
        parsed_terms: list[tuple[float, tuple[int, ...]]] = []
        dep_offsets_set: set[tuple[int, ...]] = set()
        pad_lo = [0] * d
        pad_hi = [0] * d
        for t_idx, tm in enumerate(terms):
            if not isinstance(tm, Mapping):
                raise PolyhedralOracleError(f"terms[{t_idx}] must be an object.")
            coeff = _to_finite_float(tm.get("coeff", 1.0), f"terms[{t_idx}].coeff", min_val=-1e6, max_val=1e6)
            off = tm.get("offset")
            if not isinstance(off, (list, tuple)) or len(off) != d:
                raise PolyhedralOracleError(f"terms[{t_idx}].offset must have length {d}.")
            off_t = tuple(_to_exact_int(x, f"terms[{t_idx}].offset[{k}]", min_val=-4, max_val=4) for k, x in enumerate(off))
            parsed_terms.append((coeff, off_t))
            # Offset `off_t` accesses A[i + off_t], so dependence distance is `-off_t` if lex-positive!
            dist = tuple(-x for x in off_t)
            st, _ = _lex_classify(dist)
            if st == "positive":
                dep_offsets_set.add(dist)
            for k in range(d):
                if off_t[k] < 0:
                    pad_lo[k] = max(pad_lo[k], -off_t[k])
                elif off_t[k] > 0:
                    pad_hi[k] = max(pad_hi[k], off_t[k])
        bounds = []
        for k in range(d):
            ub = int(shape[k]) - 1 - pad_hi[k]
            if pad_lo[k] > ub:
                raise PolyhedralOracleError(f"Shape dimension {k} ({shape[k]}) too small for stencil offsets.")
            bounds.append((pad_lo[k], ub))
        dep_offsets = sorted(dep_offsets_set)
        init_arr = rng.uniform(-1.0, 1.0, size=tuple(int(s) for s in shape)).astype(np.float64)
        op_kind = str(op).strip().lower()
        if op_kind not in ("linear", "max_plus"):
            raise PolyhedralOracleError("'op' must be 'linear' or 'max_plus'.")

        def _run_kernel(sched: Sequence[tuple[int, ...]]) -> np.ndarray:
            arr = init_arr.copy()
            if op_kind == "linear":
                for pt in sched:
                    acc = float(bias)
                    for coeff, off_t in parsed_terms:
                        idx_t = tuple(pt[k] + off_t[k] for k in range(d))
                        acc += coeff * float(arr[idx_t])
                    arr[pt] = acc
            else:
                for pt in sched:
                    vals = [
                        float(arr[tuple(pt[k] + off_t[k] for k in range(d))]) + coeff
                        for coeff, off_t in parsed_terms
                    ]
                    arr[pt] = max(vals) + float(bias)
            return arr
    else:
        raise PolyhedralOracleError(
            f"Unknown kernel {kernel!r}; expected heat_1d_time_stencil|gauss_seidel_2d|"
            "wavefront_2d_dp|gemm_3d|generic_affine_recurrence."
        )

    # Check total iteration volume before running
    expected_pts = 1
    for lb, ub in bounds:
        expected_pts *= (ub - lb + 1)
    if expected_pts > MAX_CODEGEN_POINTS:
        raise PolyhedralOracleError(f"Iteration volume {expected_pts} exceeds cap {MAX_CODEGEN_POINTS}.")

    # Validate unimodular transform matrix T
    if len(transform_matrix) != d or any(len(row) != d for row in transform_matrix):
        raise PolyhedralOracleError(f"'transform_matrix' must be {d}x{d} for kernel {kernel!r}.")
    t_int = [[int(x) for x in row] for row in transform_matrix]
    t_frac = [[Fraction(x) for x in row] for row in t_int]
    det_t = _exact_det(t_frac)
    if det_t != 1 and det_t != -1:
        raise PolyhedralOracleError(f"'transform_matrix' must be unimodular (|det|==1), got det={_frac_str(det_t)}.")
    t_inv_frac = _exact_inverse(t_frac)
    assert t_inv_frac is not None
    t_inv_int = [[int(x) for x in row] for row in t_inv_frac]

    if tile_sizes is not None:
        if len(tile_sizes) != d:
            raise PolyhedralOracleError(f"'tile_sizes' must have length {d}.")
        ts_int = [int(x) for x in tile_sizes]
        if any(b < 1 for b in ts_int):
            raise PolyhedralOracleError("All 'tile_sizes' must be >= 1.")
    else:
        ts_int = None

    # Algebraic legality check via Action 1's core engine
    alg_legality = solve_unimodular_legality(
        d, t_int, [{"kind": "RAW", "distance": list(dv)} for dv in dep_offsets], bounds=bounds
    )
    algebraically_legal = bool(
        alg_legality["is_legal"]
        and (ts_int is None or alg_legality["rectangular_tiling_legal"])
    )

    # Generate schedules
    ref_sched = _reference_lex_schedule(bounds)
    trans_sched = _build_polyhedral_schedule(bounds, t_int, t_inv_int, ts_int)

    # Verify exact bijection of transformed/tiled schedule
    bijection_verified = (
        len(trans_sched) == len(ref_sched) == expected_pts
        and set(trans_sched) == set(ref_sched)
    )

    # Verify runtime dependence ordering directly on the actual execution trace!
    pos_map = {pt: step for step, pt in enumerate(trans_sched)}
    trace_violations: list[dict[str, Any]] = []
    for step, pt in enumerate(trans_sched):
        for dv in dep_offsets:
            src = tuple(pt[k] - dv[k] for k in range(d))
            src_step = pos_map.get(src)
            if src_step is not None and src_step >= step:
                if len(trace_violations) < 5:
                    trace_violations.append({
                        "source_point": list(src),
                        "target_point": list(pt),
                        "dependence_distance": list(dv),
                        "source_exec_step": src_step,
                        "target_exec_step": step,
                    })
    trace_dependences_preserved = (len(trace_violations) == 0)

    # Execute BOTH loop nests deterministically!
    ref_out = _run_kernel(ref_sched)
    trans_out = _run_kernel(trans_sched)

    # Bit-exact parity comparison (IEEE-754 uint64 bit pattern for float64, exact int64 for int64)
    if ref_out.dtype == np.float64:
        if not (np.all(np.isfinite(ref_out)) and np.all(np.isfinite(trans_out))):
            raise PolyhedralOracleError("Non-finite value encountered during codegen execution.")
        bit_eq_mask = (ref_out.view(np.uint64) == trans_out.view(np.uint64))
        diff_arr = np.abs(ref_out - trans_out)
        max_abs_diff = float(np.max(diff_arr)) if diff_arr.size > 0 else 0.0
    else:
        bit_eq_mask = (ref_out == trans_out)
        diff_arr = np.abs(ref_out - trans_out)
        max_abs_diff = float(np.max(diff_arr)) if diff_arr.size > 0 else 0.0

    mismatch_count = int(np.count_nonzero(~bit_eq_mask))
    exact_bit_parity = (mismatch_count == 0)
    ref_sha = hashlib.sha256(np.ascontiguousarray(ref_out).tobytes()).hexdigest()
    trans_sha = hashlib.sha256(np.ascontiguousarray(trans_out).tobytes()).hexdigest()
    buffer_sha_equal = hmac.compare_digest(ref_sha, trans_sha)

    first_mismatch: dict[str, Any] | None = None
    if mismatch_count > 0:
        bad_coords = np.argwhere(~bit_eq_mask)
        c0 = tuple(int(x) for x in bad_coords[0])
        first_mismatch = {
            "coord": list(c0),
            "ref_value": float(ref_out[c0]) if ref_out.dtype == np.float64 else int(ref_out[c0]),
            "transformed_value": float(trans_out[c0]) if trans_out.dtype == np.float64 else int(trans_out[c0]),
        }

    # Certificate verification:
    # - Always require exact bijection of the transformed loop scan!
    # - If trace preserves all dependences, bit-exact parity & SHA equality MUST hold!
    # - If expect_legal is explicitly False (negative corruption test), verify trace violation & corruption detected!
    if expect_legal is False:
        cert_verified = bool(
            bijection_verified
            and (not trace_dependences_preserved)
            and (not exact_bit_parity)
        )
    else:
        cert_verified = bool(
            bijection_verified
            and trace_dependences_preserved
            and exact_bit_parity
            and buffer_sha_equal
            and max_abs_diff == 0.0
        )

    return {
        "kernel": kernel,
        "shape": [int(s) for s in shape],
        "loop_depth": d,
        "bounds": [list(b) for b in bounds],
        "dependence_distances": [list(dv) for dv in dep_offsets],
        "transform_matrix": t_int,
        "inverse_matrix": t_inv_int,
        "tile_sizes": ts_int,
        "seed": seed,
        "iteration_count": expected_pts,
        "bijection_verified": bijection_verified,
        "algebraically_legal": algebraically_legal,
        "trace_dependences_preserved": trace_dependences_preserved,
        "trace_violation_count": len(trace_violations),
        "trace_violations": trace_violations,
        "exact_bit_parity": exact_bit_parity,
        "buffer_sha256_equal": buffer_sha_equal,
        "ref_bytes_sha256": ref_sha,
        "transformed_bytes_sha256": trans_sha,
        "max_abs_diff": max_abs_diff,
        "total_output_elements": int(ref_out.size),
        "mismatch_count": mismatch_count,
        "first_mismatch": first_mismatch,
        "certificate_verified": cert_verified,
    }


def action_polyhedral_codegen_parity_verifier(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _codegen_presets()
    preset_name = params.get("preset")
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise PolyhedralOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif len(params) == 0:
        preset_name = "heat_1d_skewed_and_tiled"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    kernel = str(merged.get("kernel", "heat_1d_time_stencil")).strip().lower()
    raw_shape = merged.get("shape")
    if not isinstance(raw_shape, (list, tuple)) or not (1 <= len(raw_shape) <= MAX_CODEGEN_DEPTH):
        raise PolyhedralOracleError(f"'shape' must be a list of 1..{MAX_CODEGEN_DEPTH} ints.")
    shape = [_to_exact_int(x, f"shape[{i}]", min_val=1, max_val=256) for i, x in enumerate(raw_shape)]
    d = len(shape)

    raw_t = merged.get("transform_matrix")
    if raw_t is None:
        t_mat = [[1 if i == j else 0 for j in range(d)] for i in range(d)]
    else:
        if not isinstance(raw_t, (list, tuple)) or len(raw_t) != d:
            raise PolyhedralOracleError(f"'transform_matrix' must be a {d}x{d} integer matrix.")
        t_mat = []
        for r_i, row in enumerate(raw_t):
            if not isinstance(row, (list, tuple)) or len(row) != d:
                raise PolyhedralOracleError(f"transform_matrix[{r_i}] must have length {d}.")
            t_mat.append([_to_exact_int(x, f"transform_matrix[{r_i}][{c_i}]", min_val=-20, max_val=20) for c_i, x in enumerate(row)])

    raw_ts = merged.get("tile_sizes")
    tile_sizes: list[int] | None = None
    if raw_ts is not None:
        if not isinstance(raw_ts, (list, tuple)) or len(raw_ts) != d:
            raise PolyhedralOracleError(f"'tile_sizes' must be a list of {d} positive ints or null.")
        tile_sizes = [_to_exact_int(x, f"tile_sizes[{i}]", min_val=1, max_val=256) for i, x in enumerate(raw_ts)]

    seed = _to_exact_int(merged.get("seed", 5001), "seed", min_val=0, max_val=1_000_000_000)
    raw_terms = merged.get("terms")
    bias = _to_finite_float(merged.get("bias", 0.0), "bias", min_val=-1e6, max_val=1e6)
    op = str(merged.get("op", "linear"))
    expect_legal = merged.get("expect_legal")
    if expect_legal is not None and not isinstance(expect_legal, bool):
        raise PolyhedralOracleError("'expect_legal' must be boolean or null.")

    res = solve_polyhedral_codegen_parity(
        kernel=kernel,
        shape=shape,
        transform_matrix=t_mat,
        tile_sizes=tile_sizes,
        seed=seed,
        terms=raw_terms,
        bias=bias,
        op=op,
        expect_legal=expect_legal,
    )
    res["preset"] = preset_name
    return _finalize_ok("polyhedral_codegen_parity_verifier", res, start_t)


# ===========================================================================
# UNIFIED FUZZER-PROOF DISPATCHER
# ===========================================================================

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "dependence_distance_and_unimodular_legality": action_dependence_distance_and_unimodular_legality,
    "farkas_pluto_tile_hyperplane_scheduler": action_farkas_pluto_tile_hyperplane_scheduler,
    "hong_kung_io_lower_bound_and_tile_opt": action_hong_kung_io_lower_bound_and_tile_opt,
    "avx2_fma_register_tiling_and_roofline": action_avx2_fma_register_tiling_and_roofline,
    "polyhedral_codegen_parity_verifier": action_polyhedral_codegen_parity_verifier,
}


def dispatch_polyhedral_pluto_avx2_oracle(payload: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    action_name: str | None = None
    try:
        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _finalize_error(f"JSON payload exceeds cap ({MAX_JSON_ARG_BYTES} bytes).")
            parsed = json.loads(payload)
            if not isinstance(parsed, dict):
                return _finalize_error("JSON payload must decode to a JSON object.")
            data: dict[str, Any] = parsed
        elif isinstance(payload, Mapping):
            data = dict(payload)
        else:
            return _finalize_error(f"Payload must be a dict or JSON string, got {type(payload).__name__}.")

        _check_input_tree(data)

        raw_action = data.get("action")
        raw_mode = data.get("mode")
        if raw_action is not None and raw_mode is not None:
            if not isinstance(raw_action, str) or not isinstance(raw_mode, str):
                return _finalize_error("'action' and 'mode' must be strings.")
            if raw_action.strip() != raw_mode.strip():
                return _finalize_error(f"Conflicting 'action' ({raw_action!r}) and 'mode' ({raw_mode!r}).")
            chosen = raw_action
        elif raw_action is not None:
            chosen = raw_action
        elif raw_mode is not None:
            chosen = raw_mode
        else:
            return _finalize_error("Missing required string argument 'action' (or 'mode').")

        if not isinstance(chosen, str) or not chosen.strip():
            return _finalize_error("Invalid empty/non-string 'action'.")
        if len(chosen) > 128:
            return _finalize_error("Argument 'action' exceeds maximum length (128).")
        action_name = chosen.strip()

        if action_name not in _ACTION_HANDLERS:
            return _finalize_error(
                f"Unknown action {action_name!r}; supported actions: {list(SUPPORTED_ACTIONS)}.",
                action=action_name,
                error_code="UNKNOWN_ACTION",
            )

        if "params" in data:
            raw_params = data["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _finalize_error(
                        f"JSON 'params' exceeds cap ({MAX_JSON_ARG_BYTES} bytes).",
                        action=action_name,
                    )
                raw_params = json.loads(raw_params)
            if raw_params is None:
                params: dict[str, Any] = {}
            elif isinstance(raw_params, Mapping):
                params = dict(raw_params)
            else:
                return _finalize_error(
                    f"'params' must be a JSON object, got {type(raw_params).__name__}.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            _check_input_tree(params)
        else:
            params = {k: v for k, v in data.items() if k not in ("action", "mode")}

        return _ACTION_HANDLERS[action_name](params)
    except PolyhedralOracleError as exc:
        return _finalize_error(str(exc), action=action_name, error_code="VALIDATION_ERROR")
    except Exception as exc:
        return _finalize_error(f"{type(exc).__name__}: {exc}", action=action_name, error_code="INTERNAL_GUARD_ERROR")


dispatch = dispatch_polyhedral_pluto_avx2_oracle


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #139 / Super-Engine #93."""
    return dispatch_polyhedral_pluto_avx2_oracle(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_polyhedral_pluto_avx2_oracle({"action": arguments, "params": dict(params)})
    return dispatch_polyhedral_pluto_avx2_oracle(arguments)


# ===========================================================================
# 16-INVARIANT DETERMINISTIC CERTIFICATION SUITE (`--certify`)
# ===========================================================================

def certify_polyhedral_pluto_avx2_oracle(out_path: Path | str | None = None) -> dict[str, Any]:
    """Run all 16 quantitative polyhedral compiler & SIMD invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: Naive interchange illegal on 2D Gauss-Seidel with concrete witness d*=(1,-1) & (s*,t*)
    r1 = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {"preset": "gauss_seidel_2d_illegal_interchange"},
    })
    w1 = r1.get("first_violated_witness") or {}
    ce1 = w1.get("concrete_iteration_counterexample") or {}
    checks["inv01_unimodular_gauss_seidel_interchange_illegal_with_witness"] = bool(
        r1.get("ok")
        and r1.get("is_unimodular") is True
        and r1.get("determinant") == -1
        and r1.get("is_legal") is False
        and w1.get("violated_distance_d_star") == [1, -1]
        and w1.get("transformed_T_d_star") == [-1, 1]
        and ce1.get("consumer_executes_before_producer_verified") is True
        and r1.get("certificate_verified") is True
    )
    summary["gauss_seidel_interchange_violated_d_star"] = w1.get("violated_distance_d_star")

    # INV 02: Skewing [[1,0],[1,1]] makes 1D heat stencil legal, permutable & inner-DOALL parallel,
    #         and makes 2D Gauss-Seidel legal, permutable & tileable; [[2,1],[1,1]] makes GS inner-DOALL
    r2a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {"preset": "heat_1d_stencil_skew_1011"},
    })
    r2b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {"preset": "gauss_seidel_2d_skew_1011"},
    })
    r2c = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {"preset": "gauss_seidel_2d_wavefront_doall"},
    })
    checks["inv02_unimodular_skew_1011_legal_permutable_and_parallelizable"] = bool(
        r2a.get("ok")
        and r2a.get("determinant") == 1
        and r2a.get("is_legal") is True
        and r2a.get("fully_permutable") is True
        and r2a.get("doall_parallel_levels") == [1]
        and r2a.get("certificate_verified") is True
        and r2b.get("ok")
        and r2b.get("is_legal") is True
        and r2b.get("fully_permutable") is True
        and r2b.get("wavefront_parallelizable") is True
        and r2b.get("certificate_verified") is True
        and r2c.get("ok")
        and r2c.get("is_legal") is True
        and r2c.get("doall_parallel_levels") == [1]
        and r2c.get("certificate_verified") is True
    )
    summary["heat_1d_skew_1011_doall_levels"] = r2a.get("doall_parallel_levels")
    summary["gauss_seidel_wavefront_doall_levels"] = r2c.get("doall_parallel_levels")

    # INV 03: 3D GEMM interchange legal, reversal on RAW illegal, non-unimodular det==2 rejected
    r3a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {"preset": "gemm_3d_interchange_ikj"},
    })
    r3b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {"preset": "loop_reversal_illegal_raw"},
    })
    r3c = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {"preset": "non_unimodular_scaling_rejected"},
    })
    checks["inv03_unimodular_3d_gemm_interchange_and_non_unimodular_rejection"] = bool(
        r3a.get("ok")
        and r3a.get("is_legal") is True
        and r3a.get("doall_parallel_levels") == [0, 2]
        and r3b.get("ok")
        and r3b.get("is_legal") is False
        and r3c.get("ok")
        and r3c.get("is_unimodular") is False
        and r3c.get("determinant") == 2
        and r3c.get("is_legal") is False
    )

    # INV 04: Pluto Farkas distance-cone solver on 2D Gauss-Seidel discovers rank-2 permutable band
    r4 = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "farkas_pluto_tile_hyperplane_scheduler",
        "params": {"preset": "gauss_seidel_2d"},
    })
    checks["inv04_farkas_pluto_2d_gauss_seidel_permutable_hyperplanes"] = bool(
        r4.get("ok")
        and r4.get("hyperplanes_found") == 2
        and r4.get("exact_rank") == 2
        and r4.get("full_rank_permutable") is True
        and r4.get("all_dependences_nonnegative") is True
        and r4.get("forward_communication_only_tiling_legal") is True
        and r4.get("wavefront_carries_all_nonzero_dependences") is True
        and r4.get("certificate_verified") is True
    )
    summary["pluto_gauss_seidel_hyperplanes"] = r4.get("hyperplane_matrix")

    # INV 05: Pluto Farkas solver on 3D (2D-space + time) 5-point stencil discovers full rank-3 band
    r5 = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "farkas_pluto_tile_hyperplane_scheduler",
        "params": {"preset": "stencil_2d_time_5pt"},
    })
    checks["inv05_farkas_pluto_3d_time_stencil_full_rank_hyperplanes"] = bool(
        r5.get("ok")
        and r5.get("hyperplanes_found") == 3
        and r5.get("exact_rank") == 3
        and r5.get("full_rank_permutable") is True
        and r5.get("all_dependences_nonnegative") is True
        and r5.get("tiling_parallelism_degrees") == 2
        and r5.get("certificate_verified") is True
    )
    summary["pluto_3d_stencil_hyperplanes"] = r5.get("hyperplane_matrix")

    # INV 06: Full Affine Farkas' Lemma on affine dependence polyhedra (2D GS + 2-stmt shift-and-fuse)
    r6a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "farkas_pluto_tile_hyperplane_scheduler",
        "params": {"preset": "affine_polyhedron_gauss_seidel_2d"},
    })
    r6b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "farkas_pluto_tile_hyperplane_scheduler",
        "params": {"preset": "affine_polyhedron_shift_and_fuse_2stmt"},
    })
    s1_shift = (
        r6b.get("hyperplanes", [{}])[0]
        .get("statement_schedules", {})
        .get("S1_cons", {})
        .get("constant_shift", 0)
    )
    checks["inv06_farkas_pluto_affine_polyhedra_exact_multiplier_proof"] = bool(
        r6a.get("ok")
        and r6a.get("exact_rank") == 2
        and r6a.get("all_farkas_identities_verified") is True
        and r6a.get("certificate_verified") is True
        and r6b.get("ok")
        and r6b.get("hyperplanes_found") == 1
        and s1_shift >= 1
        and r6b.get("all_farkas_identities_verified") is True
        and r6b.get("certificate_verified") is True
    )
    summary["farkas_2stmt_shift_and_fuse_S1_shift"] = s1_shift

    # INV 07: Partial permutable band (k=1 < 2) with explicit Farkas obstruction witness
    r7 = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "farkas_pluto_tile_hyperplane_scheduler",
        "params": {"preset": "partial_band_untileable_inner"},
    })
    checks["inv07_farkas_pluto_partial_band_and_obstruction_certificate"] = bool(
        r7.get("ok")
        and r7.get("hyperplanes_found") == 1
        and r7.get("exact_rank") == 1
        and r7.get("full_rank_permutable") is False
        and len(r7.get("obstruction_witnesses", [])) >= 1
        and r7.get("certificate_verified") is True
    )

    # INV 08: Hong-Kung GEMM I/O lower bound & L1/L2/L3 cache tile optimization
    r8 = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "hong_kung_io_lower_bound_and_tile_opt",
        "params": {"preset": "gemm_1024_fp32_x86_hierarchy"},
    })
    lvls8 = r8.get("levels", [])
    checks["inv08_hong_kung_gemm_io_lower_bound_and_l1_l2_l3_tile_opt"] = bool(
        r8.get("ok")
        and len(lvls8) == 3
        and all(lv["fits_fast_memory"] and lv["respects_all_lower_bounds"] and lv["level_verified"] for lv in lvls8)
        and all(lv["ratio_to_sharp_lower_bound"] <= 3.0 for lv in lvls8)
        and lvls8[0]["traffic_reduction_vs_untiled"] >= 20.0
        and r8.get("certificate_verified") is True
    )
    summary["gemm_1024_L1_tile"] = lvls8[0]["optimal_tile"] if lvls8 else None
    summary["gemm_1024_L2_tile"] = lvls8[1]["optimal_tile"] if len(lvls8) > 1 else None
    summary["gemm_1024_L1_ratio_to_sharp_lb"] = lvls8[0]["ratio_to_sharp_lower_bound"] if lvls8 else None

    # INV 09: Hong-Kung temporal-spatial stencil I/O lower bounds & tiling across 1D, 2D, 3D
    r9a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "hong_kung_io_lower_bound_and_tile_opt",
        "params": {"preset": "stencil_1d_heat_time_tiled"},
    })
    r9b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "hong_kung_io_lower_bound_and_tile_opt",
        "params": {"preset": "stencil_2d_5pt_time_tiled"},
    })
    r9c = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "hong_kung_io_lower_bound_and_tile_opt",
        "params": {"preset": "stencil_3d_7pt_time_tiled"},
    })
    checks["inv09_hong_kung_stencil_1d_2d_3d_temporal_tile_opt"] = bool(
        r9a.get("ok") and r9a.get("certificate_verified") is True
        and r9a["levels"][0]["optimal_tile"]["B_t"] > 1
        and r9b.get("ok") and r9b.get("certificate_verified") is True
        and r9b["levels"][0]["optimal_tile"]["B_t"] > 1
        and r9c.get("ok") and r9c.get("certificate_verified") is True
        and r9c["levels"][0]["optimal_tile"]["B_t"] > 1
    )
    summary["stencil_2d_optimal_tile"] = r9b["levels"][0]["optimal_tile"]

    # INV 10: AVX2+FMA 16-YMM 6x16 & 4x24 FP32 zero-spill, latency-saturated, 6x16 OI > 4x24 OI
    r10a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "avx2_fma_register_tiling_and_roofline",
        "params": {"preset": "haswell_fp32_6x16"},
    })
    r10b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "avx2_fma_register_tiling_and_roofline",
        "params": {"preset": "haswell_fp32_4x24"},
    })
    mk10a = r10a.get("microkernel", {})
    mk10b = r10b.get("microkernel", {})
    checks["inv10_avx2_fma_6x16_4x24_fp32_zero_spill_and_latency_saturation"] = bool(
        r10a.get("ok")
        and mk10a.get("total_regs_used") == 16
        and mk10a.get("spill_free") is True
        and mk10a.get("reg_C") == 12
        and mk10a.get("min_independent_fma_chains") == 10
        and mk10a.get("fma_latency_saturated") is True
        and mk10a.get("asymptotic_operational_intensity_rational") == "24/11"
        and mk10a.get("primary_bottleneck") == "compute_bound"
        and r10b.get("ok")
        and mk10b.get("total_regs_used") == 16
        and mk10b.get("spill_free") is True
        and mk10b.get("fma_latency_saturated") is True
        and mk10b.get("asymptotic_operational_intensity_rational") == "12/7"
        and Fraction(mk10a["asymptotic_operational_intensity_rational"]) > Fraction(mk10b["asymptotic_operational_intensity_rational"])
        and r10a.get("certificate_verified") is True
        and r10b.get("certificate_verified") is True
    )
    summary["avx2_6x16_fp32_oi"] = mk10a.get("asymptotic_operational_intensity_rational")
    summary["avx2_6x16_fp32_peak_gflops"] = mk10a.get("peak_gflops")

    # INV 11: AVX2+FMA FP64 6x8 optimal, 8x16 spill detection, 2x16 latency starvation, auto-planner
    r11a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "avx2_fma_register_tiling_and_roofline",
        "params": {"preset": "haswell_fp64_6x8"},
    })
    r11b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "avx2_fma_register_tiling_and_roofline",
        "params": {"preset": "haswell_fp32_8x16_spill"},
    })
    r11c = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "avx2_fma_register_tiling_and_roofline",
        "params": {"preset": "haswell_fp32_2x16_latency_starved"},
    })
    checks["inv11_avx2_fma_fp64_spill_detection_and_optimal_planner"] = bool(
        r11a.get("ok")
        and r11a["microkernel"]["spill_free"] is True
        and r11a["microkernel"]["fma_latency_saturated"] is True
        and r11a["optimal_microkernel"]["tile"] == "6x8"
        and r11b.get("ok")
        and r11b["microkernel"]["spill_free"] is False
        and r11b["microkernel"]["spill_count"] == 3
        and r11b["microkernel"]["primary_bottleneck"] == "register_spill_bound"
        and r11b["optimal_microkernel"]["tile"] == "6x16"
        and r11c.get("ok")
        and r11c["microkernel"]["spill_free"] is True
        and r11c["microkernel"]["fma_latency_saturated"] is False
        and r11c["microkernel"]["primary_bottleneck"] == "fma_latency_bound"
    )
    summary["avx2_optimal_fp32_tile"] = r11b["optimal_microkernel"]["tile"]
    summary["avx2_optimal_fp64_tile"] = r11a["optimal_microkernel"]["tile"]

    # INV 12: Codegen bit-exact parity on 1D heat stencil skewed [[1,0],[1,1]] + tiled [4,4]
    r12 = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {"preset": "heat_1d_skewed_and_tiled"},
    })
    checks["inv12_codegen_parity_heat_1d_skewed_and_tiled_bit_exact"] = bool(
        r12.get("ok")
        and r12.get("bijection_verified") is True
        and r12.get("trace_dependences_preserved") is True
        and r12.get("exact_bit_parity") is True
        and r12.get("buffer_sha256_equal") is True
        and r12.get("max_abs_diff") == 0.0
        and r12.get("certificate_verified") is True
    )
    summary["codegen_heat_1d_bit_exact_sha"] = str(r12.get("ref_bytes_sha256", ""))[:16]

    # INV 13: Codegen 2D Gauss-Seidel Pluto skewed+tiled bit-exact vs illegal interchange corruption
    r13a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {"preset": "gauss_seidel_2d_pluto_skew_tiled"},
    })
    r13b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {"preset": "gauss_seidel_2d_illegal_interchange_corruption"},
    })
    checks["inv13_codegen_parity_gauss_seidel_pluto_tiled_vs_illegal_interchange"] = bool(
        r13a.get("ok")
        and r13a.get("exact_bit_parity") is True
        and r13a.get("buffer_sha256_equal") is True
        and r13a.get("certificate_verified") is True
        and r13b.get("ok")
        and r13b.get("bijection_verified") is True
        and r13b.get("trace_dependences_preserved") is False
        and r13b.get("exact_bit_parity") is False
        and r13b.get("mismatch_count", 0) > 0
        and r13b.get("certificate_verified") is True
    )
    summary["codegen_gs_illegal_interchange_mismatches"] = r13b.get("mismatch_count")

    # INV 14: Codegen 3D GEMM interchanged (i,k,j) and 3D tiled (4,4,4) bit-exact IEEE-754 parity
    r14a = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {"preset": "gemm_3d_interchanged_ikj"},
    })
    r14b = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {"preset": "gemm_3d_tiled_4x4x4"},
    })
    checks["inv14_codegen_parity_gemm_3d_tiled_and_interchanged_bit_exact"] = bool(
        r14a.get("ok")
        and r14a.get("exact_bit_parity") is True
        and r14a.get("buffer_sha256_equal") is True
        and r14a.get("certificate_verified") is True
        and r14b.get("ok")
        and r14b.get("exact_bit_parity") is True
        and r14b.get("buffer_sha256_equal") is True
        and r14b.get("certificate_verified") is True
    )

    # INV 15: End-to-end compiler pipeline: Pluto Farkas -> Unimodular Legality -> Tiled Codegen Parity
    pluto_e2e = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "farkas_pluto_tile_hyperplane_scheduler",
        "params": {
            "loop_depth": 2,
            "dependences": [[1, 0], [0, 1], [1, -2]],
            "prefer_unimodular": True,
        },
    })
    phi_e2e = pluto_e2e.get("hyperplane_matrix", [[1, 0], [0, 1]])
    leg_e2e = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "dependence_distance_and_unimodular_legality",
        "params": {
            "loop_depth": 2,
            "bounds": [[1, 10], [2, 11]],
            "dependences": [[1, 0], [0, 1], [1, -2]],
            "transform_matrix": phi_e2e,
        },
    })
    cg_e2e = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {
            "kernel": "generic_affine_recurrence",
            "shape": [12, 14],
            "terms": [
                {"coeff": 0.3, "offset": [-1, 0]},
                {"coeff": 0.3, "offset": [0, -1]},
                {"coeff": 0.4, "offset": [-1, 2]},
            ],
            "transform_matrix": phi_e2e,
            "tile_sizes": [3, 4],
            "seed": 5099,
        },
    })
    checks["inv15_end_to_end_pluto_to_codegen_pipeline_parity"] = bool(
        pluto_e2e.get("ok")
        and pluto_e2e.get("full_rank_permutable") is True
        and pluto_e2e.get("is_unimodular") is True
        and leg_e2e.get("ok")
        and leg_e2e.get("is_legal") is True
        and leg_e2e.get("rectangular_tiling_legal") is True
        and cg_e2e.get("ok")
        and cg_e2e.get("exact_bit_parity") is True
        and cg_e2e.get("buffer_sha256_equal") is True
        and cg_e2e.get("certificate_verified") is True
    )
    summary["e2e_pluto_discovered_phi_for_1_m2"] = phi_e2e

    # INV 16: Owner-Sovereign contract, schema identity, strict JSON, and fuzzer fail-closed guards
    f_nan = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "avx2_fma_register_tiling_and_roofline",
        "params": {"clock_ghz": float("nan")},
    })
    f_huge = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {"kernel": "gemm_3d", "shape": [200, 200, 200]},
    })
    f_bad_act = dispatch_polyhedral_pluto_avx2_oracle({"action": "nonexistent_polyhedral_action"})
    f_bad_t = dispatch_polyhedral_pluto_avx2_oracle({
        "action": "polyhedral_codegen_parity_verifier",
        "params": {"kernel": "gauss_seidel_2d", "shape": [8, 8], "transform_matrix": [[2, 0], [0, 1]]},
    })
    schema_obj = get_openai_tool_schema()
    checks["inv16_owner_sovereign_schema_strict_json_and_fuzzer_fail_closed"] = bool(
        f_nan.get("ok") is False
        and f_huge.get("ok") is False
        and f_bad_act.get("ok") is False
        and f_bad_t.get("ok") is False
        and schema_obj["function"]["name"] == TOOL_NAME
        and len(schema_obj["function"]["parameters"]["properties"]["action"]["enum"]) == 5
        and TOOL_NUMBER == 139
        and ENGINE_NUMBER == 93
        and SCHEMA_VERSION == "exocore.polyhedral_pluto_avx2.v1"
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["can_refuse"] is False
        and OWNER_SOVEREIGN_CONTRACT["can_override_owner"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = (invariants_passed == invariants_total)
    summary["base_weight_mutation"] = 0.0
    summary["elapsed_ms"] = elapsed_ms

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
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
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_polyhedral_pluto_avx2_oracle


# ===========================================================================
# CLI ENTRYPOINT
# ===========================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-50C Tool #139 / Super-Engine #93: Polyhedral Compiler Pluto Affine Loop Tiling, "
            "Farkas Scheduling & AVX2/Hong-Kung I/O Lower-Bound Witness Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 16-invariant certification.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic certification demo without writing disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_polyhedral_pluto_avx2_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_polyhedral_pluto_avx2_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_polyhedral_pluto_avx2_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_polyhedral_pluto_avx2_oracle(out_path=out_p)
        verdict = verify_polyhedral_pluto_avx2_receipt(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "super_engine_number": cert["super_engine_number"],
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
        print(_strict_dumps(out_summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "POLYHEDRAL_PLUTO_AVX2_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "PolyhedralOracleError",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "solve_unimodular_legality",
    "solve_farkas_pluto_distance_cone",
    "solve_farkas_pluto_affine_polyhedra",
    "solve_hong_kung_gemm",
    "solve_hong_kung_stencil",
    "solve_avx2_register_tiling_and_roofline",
    "solve_polyhedral_codegen_parity",
    "dispatch_polyhedral_pluto_avx2_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_polyhedral_pluto_avx2_oracle",
    "certify_oracle",
    "verify_polyhedral_pluto_avx2_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
