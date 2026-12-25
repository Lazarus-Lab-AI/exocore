#!/usr/bin/env python3
"""Wave-54D — Tool #164 (Final Phase-B Witness Oracle):
Quantum Error Correction — Aaronson-Gottesman 2n x (2n+1) Symplectic Stabilizer
Tableau Simulator, Stabilizer & CSS [[n, k, d]] Code Verifier, Syndrome / MWPM
Rotated Surface Code Decoder, and Knill-Laflamme Algebraic Condition Verifier
(`quantum_error_correction_stabilizer_tableau_and_surface_code_oracle.py`).

100% deterministic, zero-fabrication quantum error-correction witness oracle
built purely on Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO
dynamic code execution, ZERO unsafe deserialization, ZERO subprocess/network
I/O, strict fail-closed input & resource caps, constant-time SHA-256 receipt
sealing, strict RFC-8259 finite JSON via `json.dumps(..., allow_nan=False)` on
EVERY return path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit
findings).

Core Mathematical Subsystems (Zero Stubs):
  1. Aaronson-Gottesman 2n x (2n+1) Symplectic Stabilizer Tableau Simulator:
     - Exact binary symplectic tableau (X block, Z block, phase bit r) tracking
       n destabilizers and n stabilizers for Clifford circuits (`H`, `S`,
       `S_dag`, `X`, `Y`, `Z`, `CNOT`, `CZ`, `SWAP`) and projective Pauli-Z
       measurement (deterministic & seeded stochastic branches).
     - Exact symplectic commutation witness verifying S Omega S^T = 0 (mod 2),
       D Omega S^T = I_n (mod 2), and D Omega D^T = 0 (mod 2) after EVERY gate
       and measurement.
     - Independent dense 2^n complex128 statevector cross-check (for n <= 8:
       Bell, GHZ, 5-qubit & 7-qubit encoding circuits, random 50-gate Clifford
       circuits) verifying <psi|g_i|psi> = +1 and <psi|d_i|psi> = 0 to < 1e-12.
     - Exact symplectic-disentangling Clifford encoding circuit synthesizer for
       arbitrary stabilizer codes.

  2. Stabilizer & CSS Code Parameter Verifier (`[[n, k, d]]`):
     - Built-in canonical library & arbitrary user-supplied Pauli stabilizer
       tables: 3-qubit bit-flip [[3,1,1]], 3-qubit phase-flip [[3,1,1]],
       4-qubit error-detecting [[4,2,2]], 5-qubit Laflamme perfect [[5,1,3]],
       7-qubit Steane CSS [[7,1,3]], 9-qubit Shor degenerate CSS [[9,1,3]], and
       rotated planar surface codes [[d^2, 1, d]] (d = 3, 5, 7).
     - Verifies stabilizer commutativity (S Omega S^T = 0 mod 2), exact F_2
       rank r, logical count k = n - r, canonical logical operators X_L, Z_L
       (explicitly verified or synthesized via symplectic Gram-Schmidt over F_2),
       exact code distance d = min wt(N(S) \\ <S>), degeneracy classification,
       Quantum Singleton Bound n - k >= 2(d - 1), and Quantum Hamming Bound for
       non-degenerate codes.

  3. Syndrome Extraction, Minimum-Weight Decoder & Rotated Surface Code MWPM:
     - Exact syndrome s = S Omega e^T (mod 2) for arbitrary Pauli errors.
     - Exact weight-ordered BFS minimum-weight syndrome decoder for general
       stabilizer codes ([[5,1,3]], [[7,1,3]], [[9,1,3]], custom codes).
     - Exact graph-based Minimum-Weight Perfect Matching (MWPM) / shortest-path
       defect-pairing decoder (exact bitmask DP over defect sets with boundary
       matching option) on rotated planar surface codes [[d^2, 1, d]] (d = 3, 5),
       proving 100% recovery R(s) * e in <S> (zero logical error) across ALL 3n
       single-qubit Pauli errors (and ALL 2,700 weight-2 Pauli errors on d = 5).

  4. Knill-Laflamme Algebraic Condition Verifier:
     - Explicitly constructs code-space projector Pi = (1/2^r) prod(I + g_i)
       and orthonormal logical basis {|i_L>} for n <= 7, directly verifying
       <i_L | E_a^dag E_b | j_L> = C_{ab} delta_{ij} across all pairs of
       weight-1 Pauli errors to < 1e-12 (and proving failure on non-correctable
       weight-2 errors for d = 3 and detection-only [[4,2,2]]).

  5. Independent Machine-Checked Witness Verifier (`verify_qec_stabilizer_witness`):
     - Re-verifies canonical SHA-256 digest AND independently re-checks
       symplectic orthogonality, logical anticommutation, code distance,
       Singleton/Hamming bounds, decoding closure in <S>, and Knill-Laflamme
       matrix residuals, rejecting both digest tampering and semantic forgery.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "quantum_error_correction_stabilizer_tableau_and_surface_code_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-54D"
TOOL_NUMBER = 164
SCHEMA_VERSION = "exocore.qec_stabilizer_surface_code_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.qec_stabilizer_surface_code_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "qec_stabilizer_surface_code_oracle_cert.json"
DEFAULT_SEED = 202654164

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "simulate_clifford_tableau",
    "verify_stabilizer_code",
    "decode_syndrome_and_errors",
    "verify_knill_laflamme",
    "verify_witness",
    "certify_qec_stabilizer_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

SUPPORTED_GATES: tuple[str, ...] = (
    "H",
    "S",
    "S_DAG",
    "X",
    "Y",
    "Z",
    "CNOT",
    "CZ",
    "SWAP",
    "MEASURE_Z",
)

BUILTIN_CODES: tuple[str, ...] = (
    "bit_flip_3",
    "phase_flip_3",
    "four_qubit_422",
    "five_qubit_513",
    "steane_713",
    "shor_913",
    "surface_code_d3",
    "surface_code_d5",
    "surface_code_d7",
)

# Fail-closed resource & security caps
MAX_QUBITS_TABLEAU = 64
MAX_QUBITS_STATEVECTOR = 8
MAX_GATES = 2000
MAX_QUBITS_CODE = 64
MAX_GENERATORS = 64
MAX_QUBITS_KNILL_LAFLAMME = 7
MAX_KL_ERRORS = 128
MAX_SURFACE_DISTANCE = 7
MAX_EXPLICIT_ERRORS_BATCH = 512
MAX_JSON_ARG_BYTES = 512_000
MAX_NESTING_DEPTH = 16
MAX_STRING_LEN = 4096
MAX_TOTAL_PARAM_NODES = 12_000
MAX_SAFE_INT = 10**18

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

_SENSITIVE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc/",
    "/System/",
    "/usr/",
    "/bin/",
    "/sbin/",
    "/dev/",
    "/var/root",
    "/private/etc",
    "/.ssh/",
)

_UNSET: Any = object()


class QECStabilizerOracleError(ValueError):
    """Fail-closed validation, algebraic, or resource-cap error."""

    def __init__(self, message: str, *, error_code: str = "QEC_ORACLE_ERROR", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.error_code = error_code
        self.details = details or {}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

QEC_STABILIZER_SURFACE_CODE_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Deterministic Quantum Error Correction witness oracle: Aaronson-Gottesman "
            "2n x (2n+1) symplectic stabilizer tableau simulator with per-gate symplectic "
            "duality verification and dense 2^n statevector cross-check (n <= 8); exact "
            "[[n, k, d]] stabilizer & CSS code verifier ([[3,1,1]], [[4,2,2]], [[5,1,3]], "
            "[[7,1,3]], [[9,1,3]], rotated planar surface codes [[d^2, 1, d]], and custom "
            "stabilizers) with exact F_2 rank, logical operators, distance d, Quantum "
            "Singleton & Hamming bounds; exact minimum-weight syndrome & rotated surface "
            "code MWPM defect-pairing decoder proving R(s) * e in <S>; exact Knill-Laflamme "
            "algebraic condition verifier (<i_L|E_a^dag E_b|j_L> = C_ab delta_ij); and "
            "independent SHA-256 + semantic witness verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "The QEC stabilizer / surface code oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: n_qubits, gates, preset, seed, "
                        "cross_check_statevector, code_name, stabilizers, logical_x, "
                        "logical_z, surface_distance, error, errors, exhaustive_weight, "
                        "decoder, max_error_weight, error_strings, witness."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

TOOL_SCHEMA = QEC_STABILIZER_SURFACE_CODE_ORACLE_SCHEMA
OPENAI_TOOL_SCHEMA = QEC_STABILIZER_SURFACE_CODE_ORACLE_SCHEMA


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a copy of the Owner-Sovereign invariant contract."""
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(QEC_STABILIZER_SURFACE_CODE_ORACLE_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON, SHA-256 Sealing & Input Hardening Utilities
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize strictly finite RFC-8259 JSON (rejects NaN/Infinity)."""
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False, ensure_ascii=False)


def _sha256_canonical(obj: Any) -> str:
    """Compute canonical SHA-256 hex digest over strictly finite sorted JSON."""
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _validate_safe_out_path(path: Path) -> Path:
    resolved = path.resolve()
    s = str(resolved)
    for frag in _SENSITIVE_PATH_FRAGMENTS:
        if frag in s:
            raise QECStabilizerOracleError(f"Refusing to write to sensitive path: {s}", error_code="UNSAFE_PATH")
    return resolved


def _validate_payload_structure(obj: Any, *, depth: int = 0, counter: list[int] | None = None) -> None:
    """Fail-closed recursive validator rejecting NaN/Inf, deep nesting, oversized strings/ints."""
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_TOTAL_PARAM_NODES:
        raise QECStabilizerOracleError(
            f"Payload exceeds maximum node budget ({MAX_TOTAL_PARAM_NODES})",
            error_code="PAYLOAD_TOO_LARGE",
        )
    if depth > MAX_NESTING_DEPTH:
        raise QECStabilizerOracleError(
            f"Payload nesting depth exceeds maximum ({MAX_NESTING_DEPTH})",
            error_code="PAYLOAD_TOO_DEEP",
        )
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if abs(obj) > MAX_SAFE_INT:
            raise QECStabilizerOracleError(
                f"Integer magnitude exceeds safe bound ({MAX_SAFE_INT})",
                error_code="INT_OUT_OF_RANGE",
            )
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise QECStabilizerOracleError(
                "Non-finite floating-point value (NaN/Inf) is forbidden",
                error_code="NON_FINITE_FLOAT",
            )
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise QECStabilizerOracleError(
                f"String length ({len(obj)}) exceeds maximum ({MAX_STRING_LEN})",
                error_code="STRING_TOO_LONG",
            )
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_TOTAL_PARAM_NODES:
            raise QECStabilizerOracleError("Sequence exceeds maximum length", error_code="SEQUENCE_TOO_LONG")
        for item in obj:
            _validate_payload_structure(item, depth=depth + 1, counter=counter)
        return
    if isinstance(obj, Mapping):
        if len(obj) > MAX_TOTAL_PARAM_NODES:
            raise QECStabilizerOracleError("Mapping exceeds maximum length", error_code="MAPPING_TOO_LONG")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise QECStabilizerOracleError(
                    f"Object keys must be strings, got {type(k).__name__}",
                    error_code="INVALID_KEY_TYPE",
                )
            if len(k) > MAX_STRING_LEN:
                raise QECStabilizerOracleError("Object key exceeds maximum length", error_code="STRING_TOO_LONG")
            _validate_payload_structure(v, depth=depth + 1, counter=counter)
        return
    raise QECStabilizerOracleError(
        f"Unsupported payload value type: {type(obj).__name__}",
        error_code="UNSUPPORTED_TYPE",
    )


def _req_int(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise QECStabilizerOracleError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < lo or val > hi:
        raise QECStabilizerOracleError(f"Parameter '{name}'={val} out of allowed range [{lo}, {hi}]")
    return int(val)


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise QECStabilizerOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _req_str(val: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise QECStabilizerOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if not allow_empty and not val.strip():
        raise QECStabilizerOracleError(f"Parameter '{name}' must be a non-empty string")
    return val


def _seal_witness(doc: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 digest `witness_sha256` and validate strict finite JSON."""
    payload = copy.deepcopy(doc)
    payload.pop("witness_sha256", None)
    digest = _sha256_canonical(payload)
    payload["witness_sha256"] = digest
    # Verify strict RFC-8259 finite serialization
    _strict_dumps(payload)
    return payload


def _ok_response(action: str, data: dict[str, Any]) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "action": action,
        "base_weight_mutation": 0.0,
    }
    resp.update(data)
    return _seal_witness(resp)


def _fail_response(
    action: str,
    message: str,
    *,
    error_code: str = "QEC_ORACLE_ERROR",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "schema_version": SCHEMA_VERSION,
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "action": action,
        "error": message,
        "error_code": error_code,
        "base_weight_mutation": 0.0,
    }
    if details:
        resp["error_details"] = details
    _strict_dumps(resp)
    return resp


# ---------------------------------------------------------------------------
# Symplectic Pauli Algebra & Exact F_2 Linear Algebra
# ---------------------------------------------------------------------------

_CHAR_TO_XZ: dict[str, tuple[int, int]] = {
    "I": (0, 0),
    "X": (1, 0),
    "Z": (0, 1),
    "Y": (1, 1),
}
_XZ_TO_CHAR: dict[tuple[int, int], str] = {v: k for k, v in _CHAR_TO_XZ.items()}


def parse_pauli_string(
    raw: Any,
    *,
    expected_n: int | None = None,
    allow_sign: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse a strict Pauli string like 'XZZXI', '+ZZI', or '-YIX' into (x, z, r_bit)."""
    if not isinstance(raw, str):
        raise QECStabilizerOracleError(f"Pauli string must be str, got {type(raw).__name__}", error_code="INVALID_PAULI")
    if not raw or any(ch.isspace() for ch in raw):
        raise QECStabilizerOracleError(f"Invalid Pauli string (empty or contains whitespace): {raw!r}", error_code="INVALID_PAULI")
    r_bit = 0
    body = raw
    if raw[0] in ("+", "-"):
        if not allow_sign:
            raise QECStabilizerOracleError(f"Sign prefix not allowed in Pauli string: {raw!r}", error_code="INVALID_PAULI")
        r_bit = 1 if raw[0] == "-" else 0
        body = raw[1:]
    if not body:
        raise QECStabilizerOracleError(f"Empty Pauli operator body in {raw!r}", error_code="INVALID_PAULI")
    n = len(body)
    if n > MAX_QUBITS_CODE:
        raise QECStabilizerOracleError(f"Pauli length {n} exceeds cap ({MAX_QUBITS_CODE})", error_code="QUBIT_CAP_EXCEEDED")
    if expected_n is not None and n != expected_n:
        raise QECStabilizerOracleError(
            f"Pauli string {raw!r} has length {n}, expected {expected_n}",
            error_code="PAULI_LENGTH_MISMATCH",
        )
    x = np.zeros(n, dtype=np.uint8)
    z = np.zeros(n, dtype=np.uint8)
    for idx, ch in enumerate(body):
        pair = _CHAR_TO_XZ.get(ch)
        if pair is None:
            raise QECStabilizerOracleError(
                f"Invalid Pauli character {ch!r} at position {idx} in {raw!r}; allowed: I, X, Y, Z",
                error_code="INVALID_PAULI_CHAR",
            )
        x[idx] = pair[0]
        z[idx] = pair[1]
    return x, z, r_bit


def format_pauli_string(
    x: np.ndarray,
    z: np.ndarray,
    r: int | None = None,
    *,
    include_plus: bool = True,
) -> str:
    """Format binary symplectic vectors (x, z) and optional phase bit r to canonical Pauli string."""
    chars = [_XZ_TO_CHAR[(int(x[q]) & 1, int(z[q]) & 1)] for q in range(len(x))]
    body = "".join(chars)
    if r is None:
        return body
    sign = "-" if (int(r) & 1) else ("+" if include_plus else "")
    return sign + body


def pauli_weight(x: np.ndarray, z: np.ndarray) -> int:
    """Exact Pauli weight: number of qubits with non-identity support."""
    return int(np.count_nonzero((x | z) & 1))


def symplectic_inner_product(x1: np.ndarray, z1: np.ndarray, x2: np.ndarray, z2: np.ndarray) -> int:
    """Compute binary symplectic inner product (x1 . z2 + z1 . x2) mod 2."""
    return int(np.sum(((x1 & z2) ^ (z1 & x2)) & 1)) & 1


def symplectic_gram_matrix(x_mat: np.ndarray, z_mat: np.ndarray) -> np.ndarray:
    """Compute S Omega S^T (mod 2) using int64 matrix multiplication (overflow-free)."""
    xi = x_mat.astype(np.int64, copy=False)
    zi = z_mat.astype(np.int64, copy=False)
    return ((xi @ zi.T) + (zi @ xi.T)) & 1


def symplectic_cross_matrix(x1: np.ndarray, z1: np.ndarray, x2: np.ndarray, z2: np.ndarray) -> np.ndarray:
    """Compute A Omega B^T (mod 2) using int64 matrix multiplication (overflow-free)."""
    x1i = x1.astype(np.int64, copy=False)
    z1i = z1.astype(np.int64, copy=False)
    x2i = x2.astype(np.int64, copy=False)
    z2i = z2.astype(np.int64, copy=False)
    return ((x1i @ z2i.T) + (z1i @ x2i.T)) & 1


def _pauli_phase_g_vec(x1: np.ndarray, z1: np.ndarray, x2: np.ndarray, z2: np.ndarray) -> int:
    """Sum of single-qubit Aaronson-Gottesman phase exponents g(x1_j, z1_j, x2_j, z2_j).

    Satisfies P(x1_j, z1_j) * P(x2_j, z2_j) = i^g P(x1_j ^ x2_j, z1_j ^ z2_j).
    """
    x1i = x1.astype(np.int64, copy=False)
    z1i = z1.astype(np.int64, copy=False)
    x2i = x2.astype(np.int64, copy=False)
    z2i = z2.astype(np.int64, copy=False)
    # Case (1,1) Y: z2 - x2
    # Case (1,0) X: z2 * (2*x2 - 1)
    # Case (0,1) Z: x2 * (1 - 2*z2)
    # Case (0,0) I: 0
    is_y = x1i & z1i
    is_x = x1i & (1 - z1i)
    is_z = (1 - x1i) & z1i
    g = is_y * (z2i - x2i) + is_x * (z2i * (2 * x2i - 1)) + is_z * (x2i * (1 - 2 * z2i))
    return int(np.sum(g))


def pauli_multiply_commuting(
    x_left: np.ndarray,
    z_left: np.ndarray,
    r_left: int,
    x_right: np.ndarray,
    z_right: np.ndarray,
    r_right: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Multiply two commuting signed Pauli strings: P_out = P_left * P_right."""
    g_sum = _pauli_phase_g_vec(x_left, z_left, x_right, z_right)
    phase_mod4 = (2 * (int(r_left) & 1) + 2 * (int(r_right) & 1) + g_sum) % 4
    if phase_mod4 not in (0, 2):
        raise QECStabilizerOracleError("Internal error: pauli_multiply_commuting called on anticommuting Paulis")
    return (x_left ^ x_right).astype(np.uint8), (z_left ^ z_right).astype(np.uint8), (1 if phase_mod4 == 2 else 0)


def gf2_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int], int]:
    """Exact Gauss-Jordan Reduced Row Echelon Form over F_2."""
    M = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    if M.ndim != 2:
        raise QECStabilizerOracleError("gf2_rref expects a 2D binary matrix")
    rows, cols = M.shape
    pivot_cols: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = -1
        for i in range(r, rows):
            if M[i, c]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        # Eliminate column c from ALL other rows
        elim_mask = M[:, c].astype(bool)
        elim_mask[r] = False
        if np.any(elim_mask):
            M[elim_mask] ^= M[r]
        pivot_cols.append(c)
        r += 1
    return M, pivot_cols, len(pivot_cols)


def gf2_in_rowspan(rref: np.ndarray, pivot_cols: Sequence[int], vec: np.ndarray) -> bool:
    """Exact O(r * cols) membership test in rowspan(rref) over F_2."""
    v = (np.asarray(vec, dtype=np.uint8) & 1).copy()
    for row_idx, col in enumerate(pivot_cols):
        if v[col]:
            v ^= rref[row_idx]
    return not bool(np.any(v))


def gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Compute an exact basis of ker_{F_2}(mat), shape (nullity, ncols)."""
    rref, pivot_cols, rank = gf2_rref(mat)
    cols = rref.shape[1]
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(cols) if c not in pivot_set]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for k, fc in enumerate(free_cols):
        basis[k, fc] = 1
        for row_idx, pc in enumerate(pivot_cols):
            if rref[row_idx, fc]:
                basis[k, pc] = 1
    return basis


def gf2_solve_linear(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Solve A @ x = b (mod 2). Returns one exact binary vector x, or None if inconsistent."""
    A_bin = (np.asarray(A, dtype=np.uint8) & 1)
    b_bin = (np.asarray(b, dtype=np.uint8) & 1).reshape(-1, 1)
    m, n_vars = A_bin.shape
    if b_bin.shape[0] != m:
        raise QECStabilizerOracleError("Dimension mismatch in gf2_solve_linear")
    aug = np.hstack([A_bin, b_bin])
    rref, pivot_cols, _ = gf2_rref(aug)
    if n_vars in pivot_cols:
        return None
    x = np.zeros(n_vars, dtype=np.uint8)
    for row_idx, pc in enumerate(pivot_cols):
        x[pc] = rref[row_idx, n_vars]
    return x


def gf2_solve_row_combination(basis_rows: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Solve c @ basis_rows = target (mod 2). Returns coefficient vector c or None."""
    return gf2_solve_linear(basis_rows.T, target)


def _apply_omega_right(xz_mat: np.ndarray, n: int) -> np.ndarray:
    """Multiply rows [X | Z] by Omega = [[0, I], [I, 0]] on the right -> [Z | X]."""
    return np.hstack([xz_mat[:, n:], xz_mat[:, :n]])


def symplectic_complete_logicals(H_xz: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize canonical logical operators (X_L, Z_L) via symplectic Gram-Schmidt over F_2.

    Given commuting independent stabilizer matrix H_xz of shape (r, 2n):
      - Returns (LX, LZ), each of shape (k, 2n) with k = n - r, satisfying:
        H_xz Omega LX^T = 0, H_xz Omega LZ^T = 0,
        LX Omega LX^T = 0, LZ Omega LZ^T = 0, LX Omega LZ^T = I_k (mod 2).
    """
    rref_H, piv_H, r = gf2_rref(H_xz)
    k = n - r
    if k == 0:
        return np.zeros((0, 2 * n), dtype=np.uint8), np.zeros((0, 2 * n), dtype=np.uint8)

    # Normalizer N(S) = ker(H_xz @ Omega)
    H_omega = _apply_omega_right(H_xz, n)
    norm_basis = gf2_nullspace(H_omega)

    # Extract 2k basis vectors of N(S) / <S>
    quotient_vecs: list[np.ndarray] = []
    cur_rows = H_xz.copy()
    cur_rref, cur_pivs, _ = gf2_rref(cur_rows)
    for vec in norm_basis:
        if not gf2_in_rowspan(cur_rref, cur_pivs, vec):
            quotient_vecs.append(vec.copy())
            cur_rows = np.vstack([cur_rows, vec.reshape(1, -1)])
            cur_rref, cur_pivs, _ = gf2_rref(cur_rows)
            if len(quotient_vecs) == 2 * k:
                break

    if len(quotient_vecs) != 2 * k:
        raise QECStabilizerOracleError(
            f"Symplectic quotient dimension mismatch: expected {2 * k}, got {len(quotient_vecs)}"
        )

    # Symplectic Gram-Schmidt over F_2
    remaining = [v.copy() for v in quotient_vecs]
    lx_list: list[np.ndarray] = []
    lz_list: list[np.ndarray] = []
    while remaining:
        u = remaining.pop(0)
        partner_idx = -1
        for idx, cand in enumerate(remaining):
            if symplectic_inner_product(u[:n], u[n:], cand[:n], cand[n:]) == 1:
                partner_idx = idx
                break
        if partner_idx == -1:
            raise QECStabilizerOracleError("Degenerate symplectic form on N(S)/<S>")
        v = remaining.pop(partner_idx)
        lx_list.append(u)
        lz_list.append(v)
        # Symplectically orthogonalize all remaining vectors against (u, v)
        new_rem: list[np.ndarray] = []
        for w in remaining:
            w_adj = w.copy()
            if symplectic_inner_product(w_adj[:n], w_adj[n:], v[:n], v[n:]) == 1:
                w_adj ^= u
            if symplectic_inner_product(w_adj[:n], w_adj[n:], u[:n], u[n:]) == 1:
                w_adj ^= v
            new_rem.append(w_adj)
        remaining = new_rem

    return np.vstack(lx_list).astype(np.uint8), np.vstack(lz_list).astype(np.uint8)


def symplectic_complete_destabilizers(
    S_xz: np.ndarray,
    known_D_xz: np.ndarray,
    n: int,
) -> np.ndarray:
    """Complete n commuting independent stabilizer rows S_xz and k known dual rows into full D_xz (n x 2n).

    Satisfies S Omega S^T = 0, D Omega S^T = I_n, D Omega D^T = 0 (mod 2).
    """
    k = known_D_xz.shape[0]
    D_rows = [known_D_xz[j].copy() for j in range(k)]
    S_omega = _apply_omega_right(S_xz, n)

    for m in range(k, n):
        if D_rows:
            D_cur = np.vstack(D_rows)
            D_omega = _apply_omega_right(D_cur, n)
            A = np.vstack([S_omega, D_omega])
        else:
            A = S_omega
        b = np.zeros(A.shape[0], dtype=np.uint8)
        b[m] = 1
        sol = gf2_solve_linear(A, b)
        if sol is None:
            raise QECStabilizerOracleError(f"Failed to synthesize destabilizer row {m}")
        D_rows.append(sol.astype(np.uint8))

    return np.vstack(D_rows).astype(np.uint8)


# ---------------------------------------------------------------------------
# Subsystem 1: Aaronson-Gottesman 2n x (2n+1) Stabilizer Tableau Simulator
#              + Independent Dense 2^n Statevector Cross-Check
# ---------------------------------------------------------------------------


class StabilizerTableau:
    """Exact Aaronson-Gottesman 2n x (2n+1) binary symplectic stabilizer tableau.

    Rows 0..n-1: destabilizers D_0 .. D_{n-1}.
    Rows n..2n-1: stabilizers S_0 .. S_{n-1}.
    Row i represents (-1)^{r_i} prod_q i^{x_{iq} z_{iq}} X_q^{x_{iq}} Z_q^{z_{iq}}.
    """

    def __init__(self, n: int):
        n = _req_int(n, "n_qubits", 1, MAX_QUBITS_TABLEAU)
        self.n = n
        self.x = np.zeros((2 * n, n), dtype=np.uint8)
        self.z = np.zeros((2 * n, n), dtype=np.uint8)
        self.r = np.zeros(2 * n, dtype=np.uint8)
        # Initial state |0>^{\otimes n}: D_i = +X_i, S_i = +Z_i
        idx = np.arange(n)
        self.x[idx, idx] = 1
        self.z[n + idx, idx] = 1

    @classmethod
    def from_rows(
        cls,
        x: np.ndarray,
        z: np.ndarray,
        r: np.ndarray,
    ) -> "StabilizerTableau":
        n = int(x.shape[1])
        tab = cls(n)
        tab.x = (np.asarray(x, dtype=np.uint8) & 1).copy()
        tab.z = (np.asarray(z, dtype=np.uint8) & 1).copy()
        tab.r = (np.asarray(r, dtype=np.uint8) & 1).copy()
        if tab.x.shape != (2 * n, n) or tab.z.shape != (2 * n, n) or tab.r.shape != (2 * n,):
            raise QECStabilizerOracleError("Invalid tableau array dimensions")
        return tab

    def copy(self) -> "StabilizerTableau":
        return StabilizerTableau.from_rows(self.x, self.z, self.r)

    def tableau_matrix(self) -> np.ndarray:
        """Return full 2n x (2n+1) binary tableau matrix [X | Z | r]."""
        return np.hstack([self.x, self.z, self.r.reshape(-1, 1)]).astype(np.uint8)

    def check_symplectic_invariants(self) -> dict[str, Any]:
        """Verify S Omega S^T = 0, D Omega S^T = I_n, and D Omega D^T = 0 (mod 2)."""
        n = self.n
        xD, zD = self.x[:n], self.z[:n]
        xS, zS = self.x[n:], self.z[n:]
        s_gram = symplectic_gram_matrix(xS, zS)
        d_gram = symplectic_gram_matrix(xD, zD)
        ds_cross = symplectic_cross_matrix(xD, zD, xS, zS)
        eye_n = np.eye(n, dtype=np.int64)
        s_comm_ok = bool(np.all(s_gram == 0))
        d_comm_ok = bool(np.all(d_gram == 0))
        duality_ok = bool(np.all(ds_cross == eye_n))
        return {
            "stabilizer_commutativity_ok": s_comm_ok,
            "destabilizer_commutativity_ok": d_comm_ok,
            "destabilizer_stabilizer_duality_ok": duality_ok,
            "all_symplectic_invariants_ok": bool(s_comm_ok and d_comm_ok and duality_ok),
            "stabilizer_anticommuting_entries": int(np.count_nonzero(s_gram)),
            "duality_mismatch_entries": int(np.count_nonzero(ds_cross ^ eye_n)),
        }

    def _check_qubit(self, q: int, name: str = "qubit") -> int:
        return _req_int(q, name, 0, self.n - 1)

    def _rowsum(self, h: int, i: int) -> None:
        """Aaronson-Gottesman rowsum(h, i): row h <- row i * row h."""
        x_out, z_out, r_out = pauli_multiply_commuting(
            self.x[i], self.z[i], int(self.r[i]),
            self.x[h], self.z[h], int(self.r[h]),
        )
        self.x[h] = x_out
        self.z[h] = z_out
        self.r[h] = r_out

    def apply_h(self, a: int) -> None:
        a = self._check_qubit(a)
        self.r ^= (self.x[:, a] & self.z[:, a])
        tmp = self.x[:, a].copy()
        self.x[:, a] = self.z[:, a]
        self.z[:, a] = tmp

    def apply_s(self, a: int) -> None:
        a = self._check_qubit(a)
        self.r ^= (self.x[:, a] & self.z[:, a])
        self.z[:, a] ^= self.x[:, a]

    def apply_s_dag(self, a: int) -> None:
        a = self._check_qubit(a)
        self.r ^= (self.x[:, a] & (self.z[:, a] ^ 1))
        self.z[:, a] ^= self.x[:, a]

    def apply_x(self, a: int) -> None:
        a = self._check_qubit(a)
        self.r ^= self.z[:, a]

    def apply_y(self, a: int) -> None:
        a = self._check_qubit(a)
        self.r ^= (self.x[:, a] ^ self.z[:, a])

    def apply_z(self, a: int) -> None:
        a = self._check_qubit(a)
        self.r ^= self.x[:, a]

    def apply_cnot(self, control: int, target: int) -> None:
        a = self._check_qubit(control, "control")
        b = self._check_qubit(target, "target")
        if a == b:
            raise QECStabilizerOracleError(f"CNOT control and target must be distinct (got {a}, {b})", error_code="INVALID_GATE_TARGET")
        self.r ^= (self.x[:, a] & self.z[:, b] & (self.x[:, b] ^ self.z[:, a] ^ 1))
        self.x[:, b] ^= self.x[:, a]
        self.z[:, a] ^= self.z[:, b]

    def apply_cz(self, a: int, b: int) -> None:
        a = self._check_qubit(a, "qubit_a")
        b = self._check_qubit(b, "qubit_b")
        if a == b:
            raise QECStabilizerOracleError(f"CZ targets must be distinct (got {a}, {b})", error_code="INVALID_GATE_TARGET")
        self.r ^= (self.x[:, a] & self.x[:, b] & (self.z[:, a] ^ self.z[:, b]))
        self.z[:, a] ^= self.x[:, b]
        self.z[:, b] ^= self.x[:, a]

    def apply_swap(self, a: int, b: int) -> None:
        a = self._check_qubit(a, "qubit_a")
        b = self._check_qubit(b, "qubit_b")
        if a == b:
            raise QECStabilizerOracleError(f"SWAP targets must be distinct (got {a}, {b})", error_code="INVALID_GATE_TARGET")
        tx = self.x[:, a].copy()
        self.x[:, a] = self.x[:, b]
        self.x[:, b] = tx
        tz = self.z[:, a].copy()
        self.z[:, a] = self.z[:, b]
        self.z[:, b] = tz

    def measure_z(
        self,
        a: int,
        *,
        rng: np.random.Generator | None = None,
        forced_outcome: int | None = None,
    ) -> dict[str, Any]:
        """Exact Aaronson-Gottesman projective Pauli-Z measurement on qubit a."""
        a = self._check_qubit(a)
        if forced_outcome is not None:
            forced_outcome = _req_int(forced_outcome, "forced_outcome", 0, 1)

        n = self.n
        # Find smallest stabilizer row p in [n, 2n) anticommuting with Z_a (i.e. x[p, a] == 1)
        p = -1
        for row in range(n, 2 * n):
            if self.x[row, a] == 1:
                p = row
                break

        if p != -1:
            # Case 1: Stochastic outcome (50/50)
            for i in range(2 * n):
                if i != p and i != (p - n) and self.x[i, a] == 1:
                    self._rowsum(i, p)
            # Move old stabilizer p to destabilizer p - n
            self.x[p - n] = self.x[p].copy()
            self.z[p - n] = self.z[p].copy()
            self.r[p - n] = self.r[p]
            # Replace stabilizer p with +/- Z_a
            self.x[p, :] = 0
            self.z[p, :] = 0
            self.z[p, a] = 1
            if forced_outcome is not None:
                outcome = forced_outcome
            else:
                local_rng = rng if rng is not None else np.random.default_rng(DEFAULT_SEED)
                outcome = int(local_rng.integers(0, 2))
            self.r[p] = outcome
            return {
                "qubit": a,
                "outcome": outcome,
                "deterministic": False,
                "prob_one": 0.5,
                "pivot_stabilizer_index": p - n,
            }

        # Case 2: Deterministic outcome (Z_a commutes with all stabilizers)
        sx = np.zeros(n, dtype=np.uint8)
        sz = np.zeros(n, dtype=np.uint8)
        sr = 0
        for i in range(n):
            if self.x[i, a] == 1:
                sx, sz, sr = pauli_multiply_commuting(
                    self.x[n + i], self.z[n + i], int(self.r[n + i]),
                    sx, sz, sr,
                )
        # Internal algebraic check: product must equal +/- Z_a
        expected_z = np.zeros(n, dtype=np.uint8)
        expected_z[a] = 1
        if np.any(sx != 0) or np.any(sz != expected_z):
            raise QECStabilizerOracleError("Internal tableau invariant error during deterministic Z measurement")
        outcome = int(sr)
        if forced_outcome is not None and forced_outcome != outcome:
            raise QECStabilizerOracleError(
                f"Forced outcome {forced_outcome} conflicts with deterministic Z-measurement outcome {outcome} on qubit {a}",
                error_code="FORCED_OUTCOME_CONFLICT",
            )
        return {
            "qubit": a,
            "outcome": outcome,
            "deterministic": True,
            "prob_one": float(outcome),
            "pivot_stabilizer_index": None,
        }

    def stabilizer_strings(self) -> list[str]:
        return [format_pauli_string(self.x[self.n + i], self.z[self.n + i], int(self.r[self.n + i])) for i in range(self.n)]

    def destabilizer_strings(self) -> list[str]:
        return [format_pauli_string(self.x[i], self.z[i], int(self.r[i])) for i in range(self.n)]


class DenseStatevectorSimulator:
    """Independent exact 2^n complex128 statevector simulator (n <= 8) for tableau cross-checking.

    Qubit 0 is MSB: index = sum_q bit_q * 2^(n - 1 - q).
    """

    _H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    _S = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    _S_DAG = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
    _X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    _Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    _Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def __init__(self, n: int):
        n = _req_int(n, "n_qubits", 1, MAX_QUBITS_STATEVECTOR)
        self.n = n
        self.psi = np.zeros(1 << n, dtype=np.complex128)
        self.psi[0] = 1.0 + 0.0j

    def _apply_1q(self, gate: np.ndarray, q: int) -> None:
        tensor = self.psi.reshape((2,) * self.n)
        tensor = np.tensordot(gate, tensor, axes=([1], [q]))
        tensor = np.moveaxis(tensor, 0, q)
        self.psi = np.ascontiguousarray(tensor).reshape(-1)

    def apply_h(self, a: int) -> None:
        self._apply_1q(self._H, a)

    def apply_s(self, a: int) -> None:
        self._apply_1q(self._S, a)

    def apply_s_dag(self, a: int) -> None:
        self._apply_1q(self._S_DAG, a)

    def apply_x(self, a: int) -> None:
        self._apply_1q(self._X, a)

    def apply_y(self, a: int) -> None:
        self._apply_1q(self._Y, a)

    def apply_z(self, a: int) -> None:
        self._apply_1q(self._Z, a)

    def apply_cnot(self, control: int, target: int) -> None:
        tensor = self.psi.reshape((2,) * self.n).copy()
        idx_c1 = [slice(None)] * self.n
        idx_c1[control] = 1
        sub = tensor[tuple(idx_c1)]
        # Flip target axis inside the control==1 slice
        t_axis = target if target < control else (target - 1)
        tensor[tuple(idx_c1)] = np.flip(sub, axis=t_axis)
        self.psi = tensor.reshape(-1)

    def apply_cz(self, a: int, b: int) -> None:
        tensor = self.psi.reshape((2,) * self.n).copy()
        idx = [slice(None)] * self.n
        idx[a] = 1
        idx[b] = 1
        tensor[tuple(idx)] *= -1.0
        self.psi = tensor.reshape(-1)

    def apply_swap(self, a: int, b: int) -> None:
        tensor = self.psi.reshape((2,) * self.n)
        tensor = np.swapaxes(tensor, a, b)
        self.psi = np.ascontiguousarray(tensor).reshape(-1)

    def measure_z(self, a: int, *, forced_outcome: int) -> dict[str, Any]:
        tensor = self.psi.reshape((2,) * self.n).copy()
        idx0 = [slice(None)] * self.n
        idx1 = [slice(None)] * self.n
        idx0[a] = 0
        idx1[a] = 1
        p0 = float(np.sum(np.abs(tensor[tuple(idx0)]) ** 2))
        p1 = float(np.sum(np.abs(tensor[tuple(idx1)]) ** 2))
        if forced_outcome == 0:
            if p0 < 1e-12:
                raise QECStabilizerOracleError(f"Dense statevector has zero probability for outcome 0 on qubit {a}")
            tensor[tuple(idx1)] = 0.0
            tensor /= math.sqrt(p0)
        else:
            if p1 < 1e-12:
                raise QECStabilizerOracleError(f"Dense statevector has zero probability for outcome 1 on qubit {a}")
            tensor[tuple(idx0)] = 0.0
            tensor /= math.sqrt(p1)
        self.psi = tensor.reshape(-1)
        return {
            "qubit": a,
            "outcome": forced_outcome,
            "prob_zero": p0,
            "prob_one": p1,
        }


def apply_pauli_to_statevector(
    psi: np.ndarray,
    x_vec: np.ndarray,
    z_vec: np.ndarray,
    r_bit: int,
) -> np.ndarray:
    """Apply signed Pauli operator (-1)^r prod_q P(x_q, z_q) directly to statevector psi."""
    n = len(x_vec)
    tensor = psi.reshape((2,) * n).copy()
    for q in range(n):
        xq = int(x_vec[q]) & 1
        zq = int(z_vec[q]) & 1
        if xq == 0 and zq == 0:
            continue
        if xq == 1 and zq == 0:
            tensor = np.flip(tensor, axis=q)
        elif xq == 0 and zq == 1:
            idx1 = [slice(None)] * n
            idx1[q] = 1
            tensor[tuple(idx1)] *= -1.0
        else:
            # Y|0> = +i|1>, Y|1> = -i|0>
            idx0 = [slice(None)] * n
            idx1 = [slice(None)] * n
            idx0[q] = 0
            idx1[q] = 1
            s0 = tensor[tuple(idx0)].copy()
            s1 = tensor[tuple(idx1)].copy()
            tensor[tuple(idx0)] = -1.0j * s1
            tensor[tuple(idx1)] = 1.0j * s0
    if int(r_bit) & 1:
        tensor = -tensor
    return np.ascontiguousarray(tensor).reshape(-1)


def pauli_expectation_on_state(
    psi: np.ndarray,
    x_vec: np.ndarray,
    z_vec: np.ndarray,
    r_bit: int,
) -> tuple[complex, float]:
    """Return (<psi|P|psi>, ||P|psi> - |psi>||_2) for signed Pauli P."""
    p_psi = apply_pauli_to_statevector(psi, x_vec, z_vec, r_bit)
    exp_val = complex(np.vdot(psi, p_psi))
    eigen_res = float(np.linalg.norm(p_psi - psi))
    return exp_val, eigen_res


def _normalize_gate_spec(gate_obj: Any, n_qubits: int) -> dict[str, Any]:
    """Strictly validate and normalize a single Clifford gate or Z-measurement instruction."""
    if not isinstance(gate_obj, Mapping):
        raise QECStabilizerOracleError(
            f"Each gate instruction must be a dict, got {type(gate_obj).__name__}",
            error_code="INVALID_GATE",
        )
    raw_name = gate_obj.get("gate", gate_obj.get("op", gate_obj.get("name")))
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise QECStabilizerOracleError("Gate dict missing non-empty string field 'gate'", error_code="INVALID_GATE")
    name = raw_name.strip().upper().replace("-", "_")
    if name in ("CX",):
        name = "CNOT"
    elif name in ("SDG", "S†", "SDAG"):
        name = "S_DAG"
    elif name in ("M", "MZ", "MEASURE"):
        name = "MEASURE_Z"
    if name not in SUPPORTED_GATES:
        raise QECStabilizerOracleError(
            f"Unsupported gate {raw_name!r}; allowed: {list(SUPPORTED_GATES)}",
            error_code="UNSUPPORTED_GATE",
        )

    if name in ("H", "S", "S_DAG", "X", "Y", "Z"):
        q = gate_obj.get("target", gate_obj.get("qubit"))
        if q is None and "qubits" in gate_obj and isinstance(gate_obj["qubits"], list) and len(gate_obj["qubits"]) == 1:
            q = gate_obj["qubits"][0]
        q_int = _req_int(q, f"{name}.target", 0, n_qubits - 1)
        return {"gate": name, "target": q_int}

    if name == "MEASURE_Z":
        q = gate_obj.get("target", gate_obj.get("qubit"))
        if q is None and "qubits" in gate_obj and isinstance(gate_obj["qubits"], list) and len(gate_obj["qubits"]) == 1:
            q = gate_obj["qubits"][0]
        q_int = _req_int(q, "MEASURE_Z.target", 0, n_qubits - 1)
        forced = gate_obj.get("forced_outcome")
        if forced is not None:
            forced = _req_int(forced, "MEASURE_Z.forced_outcome", 0, 1)
        out: dict[str, Any] = {"gate": "MEASURE_Z", "target": q_int}
        if forced is not None:
            out["forced_outcome"] = forced
        return out

    if name == "CNOT":
        c = gate_obj.get("control")
        t = gate_obj.get("target")
        if (c is None or t is None) and "qubits" in gate_obj and isinstance(gate_obj["qubits"], list) and len(gate_obj["qubits"]) == 2:
            c, t = gate_obj["qubits"][0], gate_obj["qubits"][1]
        c_int = _req_int(c, "CNOT.control", 0, n_qubits - 1)
        t_int = _req_int(t, "CNOT.target", 0, n_qubits - 1)
        if c_int == t_int:
            raise QECStabilizerOracleError(f"CNOT control and target must be distinct (got {c_int})", error_code="INVALID_GATE_TARGET")
        return {"gate": "CNOT", "control": c_int, "target": t_int}

    # CZ or SWAP
    a = gate_obj.get("control", gate_obj.get("qubit_a", gate_obj.get("a")))
    b = gate_obj.get("target", gate_obj.get("qubit_b", gate_obj.get("b")))
    if (a is None or b is None) and "qubits" in gate_obj and isinstance(gate_obj["qubits"], list) and len(gate_obj["qubits"]) == 2:
        a, b = gate_obj["qubits"][0], gate_obj["qubits"][1]
    a_int = _req_int(a, f"{name}.qubit_a", 0, n_qubits - 1)
    b_int = _req_int(b, f"{name}.qubit_b", 0, n_qubits - 1)
    if a_int == b_int:
        raise QECStabilizerOracleError(f"{name} qubits must be distinct (got {a_int})", error_code="INVALID_GATE_TARGET")
    return {"gate": name, "qubits": [a_int, b_int]}


def _invert_clifford_gate(gate: dict[str, Any]) -> dict[str, Any]:
    g = dict(gate)
    if g["gate"] == "S":
        g["gate"] = "S_DAG"
    elif g["gate"] == "S_DAG":
        g["gate"] = "S"
    return g


def _apply_gate_to_tableau(
    tab: StabilizerTableau,
    gate: dict[str, Any],
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, Any] | None:
    name = gate["gate"]
    if name == "H":
        tab.apply_h(gate["target"])
    elif name == "S":
        tab.apply_s(gate["target"])
    elif name == "S_DAG":
        tab.apply_s_dag(gate["target"])
    elif name == "X":
        tab.apply_x(gate["target"])
    elif name == "Y":
        tab.apply_y(gate["target"])
    elif name == "Z":
        tab.apply_z(gate["target"])
    elif name == "CNOT":
        tab.apply_cnot(gate["control"], gate["target"])
    elif name == "CZ":
        tab.apply_cz(gate["qubits"][0], gate["qubits"][1])
    elif name == "SWAP":
        tab.apply_swap(gate["qubits"][0], gate["qubits"][1])
    elif name == "MEASURE_Z":
        return tab.measure_z(gate["target"], rng=rng, forced_outcome=gate.get("forced_outcome"))
    else:
        raise QECStabilizerOracleError(f"Unsupported gate {name!r}")
    return None


def _apply_gate_to_statevector(
    sv: DenseStatevectorSimulator,
    gate: dict[str, Any],
    *,
    forced_outcome: int | None = None,
) -> dict[str, Any] | None:
    name = gate["gate"]
    if name == "H":
        sv.apply_h(gate["target"])
    elif name == "S":
        sv.apply_s(gate["target"])
    elif name == "S_DAG":
        sv.apply_s_dag(gate["target"])
    elif name == "X":
        sv.apply_x(gate["target"])
    elif name == "Y":
        sv.apply_y(gate["target"])
    elif name == "Z":
        sv.apply_z(gate["target"])
    elif name == "CNOT":
        sv.apply_cnot(gate["control"], gate["target"])
    elif name == "CZ":
        sv.apply_cz(gate["qubits"][0], gate["qubits"][1])
    elif name == "SWAP":
        sv.apply_swap(gate["qubits"][0], gate["qubits"][1])
    elif name == "MEASURE_Z":
        if forced_outcome is None:
            raise QECStabilizerOracleError("Dense statevector cross-check requires measurement outcome")
        return sv.measure_z(gate["target"], forced_outcome=forced_outcome)
    else:
        raise QECStabilizerOracleError(f"Unsupported gate {name!r}")
    return None


def synthesize_stabilizer_encoder_circuit(
    code: "StabilizerCodeSpec",
    *,
    logical_input: str | None = None,
) -> list[dict[str, Any]]:
    """Synthesize an exact O(n^2)-gate Clifford encoding circuit U_enc for ANY stabilizer code.

    Maps |psi_0 ... psi_{k-1}> |0>^{tensor r} -> |psi_L>, preserving exact +1 phases
    on all code stabilizers g_0..g_{r-1} and all logical operators X_L_j, Z_L_j.
    """
    n = code.n
    k = code.k
    r = code.r

    # Build target symplectic tableau for |0...0>_L:
    # Stabilizers: [Z_L_0..Z_L_{k-1}, g_0..g_{r-1}]
    # Destabilizers: [X_L_0..X_L_{k-1}, synthesized duals d_0..d_{r-1}]
    S_xz = np.vstack([code.lz_xz, code.H_xz]) if k > 0 else code.H_xz.copy()
    S_r = np.concatenate([code.lz_r, code.H_r]) if k > 0 else code.H_r.copy()
    D_xz = symplectic_complete_destabilizers(S_xz, code.lx_xz, n)
    D_r = np.zeros(n, dtype=np.uint8)
    if k > 0:
        D_r[:k] = code.lx_r

    tab = StabilizerTableau.from_rows(
        np.vstack([D_xz[:, :n], S_xz[:, :n]]),
        np.vstack([D_xz[:, n:], S_xz[:, n:]]),
        np.concatenate([D_r, S_r]),
    )
    inv_check = tab.check_symplectic_invariants()
    if not inv_check["all_symplectic_invariants_ok"]:
        raise QECStabilizerOracleError("Target code tableau failed symplectic invariant pre-check")

    # Apply symplectic disentangling circuit V taking tab -> identity tableau (D_q=+X_q, S_q=+Z_q)
    v_gates: list[dict[str, Any]] = []

    def emit(g: dict[str, Any]) -> None:
        _apply_gate_to_tableau(tab, g)
        v_gates.append(g)

    for q in range(n):
        s_row = n + q
        # 1. Ensure S_q is non-identity on qubit q
        pivot = -1
        for p in range(q, n):
            if tab.x[s_row, p] or tab.z[s_row, p]:
                pivot = p
                break
        if pivot == -1:
            raise QECStabilizerOracleError(f"Disentangler encountered identity stabilizer at step {q}")
        if pivot != q:
            emit({"gate": "SWAP", "qubits": [q, pivot]})

        # 2. Convert every non-identity Pauli in S_q on qubits p >= q to pure Z
        for p in range(q, n):
            xp = int(tab.x[s_row, p])
            zp = int(tab.z[s_row, p])
            if xp == 1 and zp == 0:
                emit({"gate": "H", "target": p})
            elif xp == 1 and zp == 1:
                emit({"gate": "S_DAG", "target": p})
                emit({"gate": "H", "target": p})

        # 3. Clear Z support from S_q on all qubits p > q via CNOT(p, q)
        for p in range(q + 1, n):
            if tab.z[s_row, p]:
                emit({"gate": "CNOT", "control": p, "target": q})

        # 4. Fix sign of S_q to +Z_q
        if tab.r[s_row]:
            emit({"gate": "X", "target": q})

        # 5. Disentangle D_q onto +X_q without disturbing S_q = +Z_q or qubits < q
        if tab.z[q, q]:
            emit({"gate": "S_DAG", "target": q})
        for p in range(q + 1, n):
            xp = int(tab.x[q, p])
            zp = int(tab.z[q, p])
            if xp == 1 and zp == 0:
                emit({"gate": "CNOT", "control": q, "target": p})
            elif xp == 0 and zp == 1:
                emit({"gate": "CZ", "qubits": [q, p]})
            elif xp == 1 and zp == 1:
                emit({"gate": "S_DAG", "target": p})
                emit({"gate": "CNOT", "control": q, "target": p})
        if tab.r[q]:
            emit({"gate": "Z", "target": q})

    # Verify exact reduction to identity tableau
    eye = np.eye(n, dtype=np.uint8)
    zeros = np.zeros((n, n), dtype=np.uint8)
    if not (
        np.array_equal(tab.x[:n], eye)
        and np.array_equal(tab.z[:n], zeros)
        and np.array_equal(tab.x[n:], zeros)
        and np.array_equal(tab.z[n:], eye)
        and not np.any(tab.r)
    ):
        raise QECStabilizerOracleError("Internal error: Clifford encoder disentangler did not reach identity tableau")

    # Invert V to get encoding circuit U_enc = V^dag
    u_gates = [_invert_clifford_gate(g) for g in reversed(v_gates)]

    # Optional logical state preparation on logical qubits 0..k-1 BEFORE U_enc
    prep_gates: list[dict[str, Any]] = []
    if logical_input is not None:
        if k == 0:
            raise QECStabilizerOracleError("Cannot prepare logical input on a k=0 code")
        if len(logical_input) == 1 and k > 1:
            spec_str = logical_input * k
        elif len(logical_input) == k:
            spec_str = logical_input
        else:
            raise QECStabilizerOracleError(f"logical_input length must be 1 or k={k}, got {len(logical_input)}")
        for j, ch in enumerate(spec_str):
            if ch == "0":
                continue
            elif ch == "1":
                prep_gates.append({"gate": "X", "target": j})
            elif ch == "+":
                prep_gates.append({"gate": "H", "target": j})
            elif ch == "-":
                prep_gates.append({"gate": "X", "target": j})
                prep_gates.append({"gate": "H", "target": j})
            elif ch == "i":
                prep_gates.append({"gate": "H", "target": j})
                prep_gates.append({"gate": "S", "target": j})
            else:
                raise QECStabilizerOracleError(f"Invalid logical_input char {ch!r}; allowed: '0', '1', '+', '-', 'i'")

    return prep_gates + u_gates


def build_circuit_preset(
    preset: str,
    *,
    n_qubits: int | None = None,
    num_gates: int = 50,
    seed: int = DEFAULT_SEED,
    logical_input: str = "0",
) -> tuple[int, list[dict[str, Any]]]:
    """Construct canonical Clifford circuit presets for tableau simulation & verification."""
    p = preset.strip().lower()
    if p == "bell":
        return 2, [{"gate": "H", "target": 0}, {"gate": "CNOT", "control": 0, "target": 1}]
    if p == "ghz":
        n = _req_int(3 if n_qubits is None else n_qubits, "n_qubits", 2, MAX_QUBITS_TABLEAU)
        gates: list[dict[str, Any]] = [{"gate": "H", "target": 0}]
        for q in range(n - 1):
            gates.append({"gate": "CNOT", "control": q, "target": q + 1})
        return n, gates
    if p in ("encode_five_qubit_513", "five_qubit_513"):
        code = get_builtin_code("five_qubit_513")
        return 5, synthesize_stabilizer_encoder_circuit(code, logical_input=logical_input)
    if p in ("encode_steane_713", "steane_713"):
        code = get_builtin_code("steane_713")
        return 7, synthesize_stabilizer_encoder_circuit(code, logical_input=logical_input)
    if p == "random_clifford":
        n = _req_int(6 if n_qubits is None else n_qubits, "n_qubits", 2, MAX_QUBITS_TABLEAU)
        ng = _req_int(num_gates, "num_gates", 1, MAX_GATES)
        sd = _req_int(seed, "seed", 0, 2**32 - 1)
        rng = np.random.default_rng(sd)
        one_q = ("H", "S", "S_DAG", "X", "Y", "Z")
        two_q = ("CNOT", "CZ", "SWAP")
        all_g = one_q + two_q
        gates = []
        for _ in range(ng):
            gname = all_g[int(rng.integers(0, len(all_g)))]
            if gname in one_q:
                gates.append({"gate": gname, "target": int(rng.integers(0, n))})
            else:
                pair = rng.choice(n, size=2, replace=False)
                a, b = int(pair[0]), int(pair[1])
                if gname == "CNOT":
                    gates.append({"gate": "CNOT", "control": a, "target": b})
                else:
                    gates.append({"gate": gname, "qubits": [a, b]})
        return n, gates
    raise QECStabilizerOracleError(
        f"Unknown circuit preset {preset!r}; allowed: bell, ghz, encode_five_qubit_513, encode_steane_713, random_clifford",
        error_code="UNKNOWN_PRESET",
    )


def simulate_clifford_tableau(
    *,
    n_qubits: int | None = None,
    gates: Sequence[Mapping[str, Any]] | None = None,
    preset: str | None = None,
    num_gates: int = 50,
    seed: int = DEFAULT_SEED,
    logical_input: str = "0",
    cross_check_statevector: bool | None = None,
    include_tableau_matrix: bool = True,
) -> dict[str, Any]:
    """Run Aaronson-Gottesman tableau simulation with per-gate symplectic invariant checking
    and optional dense 2^n statevector cross-check (n <= 8).
    """
    sd = _req_int(seed, "seed", 0, 2**32 - 1)
    if preset is not None:
        preset_str = _req_str(preset, "preset")
        n, raw_gates = build_circuit_preset(
            preset_str,
            n_qubits=n_qubits,
            num_gates=num_gates,
            seed=sd,
            logical_input=logical_input,
        )
        if gates is not None:
            if not isinstance(gates, list):
                raise QECStabilizerOracleError("Parameter 'gates' must be a list")
            raw_gates = list(raw_gates) + list(gates)
    else:
        if n_qubits is None:
            raise QECStabilizerOracleError("Must provide 'n_qubits' (or 'preset')")
        n = _req_int(n_qubits, "n_qubits", 1, MAX_QUBITS_TABLEAU)
        if gates is None:
            raw_gates = []
        elif isinstance(gates, list):
            raw_gates = gates
        else:
            raise QECStabilizerOracleError("Parameter 'gates' must be a list")

    if len(raw_gates) > MAX_GATES:
        raise QECStabilizerOracleError(f"Circuit has {len(raw_gates)} gates, exceeding cap ({MAX_GATES})", error_code="GATE_CAP_EXCEEDED")

    norm_gates = [_normalize_gate_spec(g, n) for g in raw_gates]

    if cross_check_statevector is None:
        do_sv = (n <= MAX_QUBITS_STATEVECTOR)
    else:
        do_sv = _req_bool(cross_check_statevector, "cross_check_statevector")
        if do_sv and n > MAX_QUBITS_STATEVECTOR:
            raise QECStabilizerOracleError(
                f"Dense statevector cross-check requires n_qubits <= {MAX_QUBITS_STATEVECTOR}, got {n}",
                error_code="STATEVECTOR_CAP_EXCEEDED",
            )

    tab = StabilizerTableau(n)
    sv = DenseStatevectorSimulator(n) if do_sv else None
    rng = np.random.default_rng(sd)

    # Check initial symplectic invariants
    init_inv = tab.check_symplectic_invariants()
    per_gate_all_ok = init_inv["all_symplectic_invariants_ok"]
    gates_checked = 0
    measurements: list[dict[str, Any]] = []
    max_meas_prob_diff = 0.0

    for step_idx, g in enumerate(norm_gates):
        m_res = _apply_gate_to_tableau(tab, g, rng=rng)
        inv = tab.check_symplectic_invariants()
        if not inv["all_symplectic_invariants_ok"]:
            per_gate_all_ok = False
        gates_checked += 1

        if m_res is not None:
            m_entry: dict[str, Any] = {
                "step": step_idx,
                "qubit": m_res["qubit"],
                "outcome": m_res["outcome"],
                "deterministic": m_res["deterministic"],
                "prob_one": m_res["prob_one"],
            }
            if sv is not None:
                sv_m = _apply_gate_to_statevector(sv, g, forced_outcome=m_res["outcome"])
                assert sv_m is not None
                pdiff = abs(float(sv_m["prob_one"]) - float(m_res["prob_one"]))
                max_meas_prob_diff = max(max_meas_prob_diff, pdiff)
                m_entry["statevector_prob_one"] = float(sv_m["prob_one"])
                m_entry["prob_diff"] = pdiff
            measurements.append(m_entry)
        elif sv is not None:
            _apply_gate_to_statevector(sv, g)

    final_inv = tab.check_symplectic_invariants()
    final_stabs = tab.stabilizer_strings()
    final_destabs = tab.destabilizer_strings()

    sv_report: dict[str, Any] = {"checked": False}
    if sv is not None:
        stab_exps: list[dict[str, Any]] = []
        max_stab_exp_err = 0.0
        max_stab_eigen_res = 0.0
        for i in range(n):
            ev, eres = pauli_expectation_on_state(sv.psi, tab.x[n + i], tab.z[n + i], int(tab.r[n + i]))
            err = abs(ev - (1.0 + 0.0j))
            max_stab_exp_err = max(max_stab_exp_err, float(err))
            max_stab_eigen_res = max(max_stab_eigen_res, float(eres))
            stab_exps.append({
                "index": i,
                "stabilizer": final_stabs[i],
                "expectation_real": float(ev.real),
                "expectation_imag": float(ev.imag),
                "abs_error_from_plus_one": float(err),
                "eigenstate_l2_residual": float(eres),
            })

        max_destab_exp_abs = 0.0
        for i in range(n):
            dev, _ = pauli_expectation_on_state(sv.psi, tab.x[i], tab.z[i], int(tab.r[i]))
            max_destab_exp_abs = max(max_destab_exp_abs, float(abs(dev)))

        norm_err = float(abs(np.linalg.norm(sv.psi) - 1.0))
        sv_report = {
            "checked": True,
            "statevector_dim": 1 << n,
            "state_norm_error": norm_err,
            "max_stabilizer_expectation_error": max_stab_exp_err,
            "max_stabilizer_eigenstate_residual": max_stab_eigen_res,
            "max_destabilizer_expectation_abs": max_destab_exp_abs,
            "max_measurement_prob_diff": float(max_meas_prob_diff),
            "all_stabilizers_plus_one": bool(max_stab_exp_err < 1e-12 and max_stab_eigen_res < 1e-12),
            "all_destabilizers_zero_expectation": bool(max_destab_exp_abs < 1e-12),
            "stabilizer_expectations": stab_exps,
        }

    # Record circuit with realized measurement outcomes so independent verifier can replay deterministically!
    replay_gates: list[dict[str, Any]] = []
    meas_by_step = {m["step"]: m["outcome"] for m in measurements}
    for step_idx, g in enumerate(norm_gates):
        rg = dict(g)
        if rg["gate"] == "MEASURE_Z":
            rg["forced_outcome"] = meas_by_step[step_idx]
        replay_gates.append(rg)

    result: dict[str, Any] = {
        "witness_type": "tableau_simulation",
        "n_qubits": n,
        "num_gates": len(norm_gates),
        "preset": preset,
        "seed": sd,
        "per_gate_symplectic_invariants_ok": bool(per_gate_all_ok),
        "gates_symplectic_checked": gates_checked,
        "final_symplectic_invariants": final_inv,
        "final_destabilizers": final_destabs,
        "final_stabilizers": final_stabs,
        "measurements": measurements,
        "statevector_cross_check": sv_report,
        "replay_circuit": replay_gates if len(replay_gates) <= 200 else [],
        "replay_circuit_included": bool(len(replay_gates) <= 200),
    }
    if include_tableau_matrix and n <= 32:
        result["tableau_shape"] = [2 * n, 2 * n + 1]
        result["tableau_matrix"] = tab.tableau_matrix().tolist()
    else:
        result["tableau_shape"] = [2 * n, 2 * n + 1]
    return result


# ---------------------------------------------------------------------------
# Subsystem 2: Stabilizer & CSS Code Parameter Verifier (`[[n, k, d]]`)
#              + Rotated Planar Surface Code [[d^2, 1, d]] Construction
# ---------------------------------------------------------------------------


@dataclass
class StabilizerCodeSpec:
    """Validated binary-symplectic representation of a stabilizer code."""

    name: str
    n: int
    r: int
    k: int
    stabilizer_strings: list[str]
    logical_x_strings: list[str]
    logical_z_strings: list[str]
    H_xz: np.ndarray  # shape (r, 2n), uint8
    H_r: np.ndarray   # shape (r,), uint8
    lx_xz: np.ndarray  # shape (k, 2n), uint8
    lx_r: np.ndarray   # shape (k,), uint8
    lz_xz: np.ndarray  # shape (k, 2n), uint8
    lz_r: np.ndarray   # shape (k,), uint8
    is_css: bool
    x_stab_indices: list[int]
    z_stab_indices: list[int]
    surface_meta: dict[str, Any] | None = None


def build_rotated_surface_code_definition(d: int) -> dict[str, Any]:
    """Construct exact rotated planar surface code [[d^2, 1, d]] for odd d in {3, 5, 7}.

    Data qubits placed on d x d grid (r, c), index q = r * d + c.
    - Bulk plaquettes (r, c) for 0 <= r, c < d - 1 on 4 qubits {(r,c),(r,c+1),(r+1,c),(r+1,c+1)}:
        (r + c) % 2 == 0 -> X-stabilizer
        (r + c) % 2 == 1 -> Z-stabilizer
    - Top/bottom weight-2 Z-boundary stabilizers adjacent to bulk X-plaquettes:
        top: {(0, c), (0, c+1)} for (0 + c) % 2 == 0
        bottom: {(d-1, c), (d-1, c+1)} for (d - 2 + c) % 2 == 0
    - Left/right weight-2 X-boundary stabilizers adjacent to bulk Z-plaquettes:
        left: {(r, 0), (r+1, 0)} for (r + 0) % 2 == 1
        right: {(r, d-1), (r+1, d-1)} for (r + d - 2) % 2 == 1
    - Logical X: horizontal chain across row 0 (weight d).
    - Logical Z: vertical chain down col 0 (weight d).
    """
    d = _req_int(d, "surface_distance", 3, MAX_SURFACE_DISTANCE)
    if d % 2 == 0:
        raise QECStabilizerOracleError(f"Rotated planar surface code distance d must be odd (3, 5, 7), got {d}")
    n = d * d

    def qidx(row: int, col: int) -> int:
        return row * d + col

    def make_pauli(pauli_char: str, qubits: Sequence[int]) -> str:
        arr = ["I"] * n
        for q in qubits:
            arr[q] = pauli_char
        return "".join(arr)

    x_stabs: list[dict[str, Any]] = []
    z_stabs: list[dict[str, Any]] = []

    # Bulk plaquettes
    for row in range(d - 1):
        for col in range(d - 1):
            qs = [qidx(row, col), qidx(row, col + 1), qidx(row + 1, col), qidx(row + 1, col + 1)]
            if (row + col) % 2 == 0:
                x_stabs.append({"kind": "bulk_X", "plaquette": [row, col], "qubits": qs, "pauli": make_pauli("X", qs)})
            else:
                z_stabs.append({"kind": "bulk_Z", "plaquette": [row, col], "qubits": qs, "pauli": make_pauli("Z", qs)})

    # Left & right X-boundaries (adjacent to bulk Z-plaquettes)
    for row in range(d - 1):
        if (row + 0) % 2 == 1:
            qs = [qidx(row, 0), qidx(row + 1, 0)]
            x_stabs.append({"kind": "left_X", "plaquette": [row, -1], "qubits": qs, "pauli": make_pauli("X", qs)})
        if (row + d - 2) % 2 == 1:
            qs = [qidx(row, d - 1), qidx(row + 1, d - 1)]
            x_stabs.append({"kind": "right_X", "plaquette": [row, d - 1], "qubits": qs, "pauli": make_pauli("X", qs)})

    # Top & bottom Z-boundaries (adjacent to bulk X-plaquettes)
    for col in range(d - 1):
        if (0 + col) % 2 == 0:
            qs = [qidx(0, col), qidx(0, col + 1)]
            z_stabs.append({"kind": "top_Z", "plaquette": [-1, col], "qubits": qs, "pauli": make_pauli("Z", qs)})
        if (d - 2 + col) % 2 == 0:
            qs = [qidx(d - 1, col), qidx(d - 1, col + 1)]
            z_stabs.append({"kind": "bottom_Z", "plaquette": [d - 1, col], "qubits": qs, "pauli": make_pauli("Z", qs)})

    stabilizers = [s["pauli"] for s in x_stabs] + [s["pauli"] for s in z_stabs]
    logical_x = [make_pauli("X", [qidx(0, c) for c in range(d)])]
    logical_z = [make_pauli("Z", [qidx(r, 0) for r in range(d)])]

    return {
        "name": f"surface_code_d{d}",
        "stabilizers": stabilizers,
        "logical_x": logical_x,
        "logical_z": logical_z,
        "surface_meta": {
            "distance": d,
            "grid_shape": [d, d],
            "x_stabilizers": x_stabs,
            "z_stabilizers": z_stabs,
            "num_x_stabilizers": len(x_stabs),
            "num_z_stabilizers": len(z_stabs),
        },
    }


def _builtin_code_raw(code_name: str) -> dict[str, Any]:
    key = code_name.strip().lower()
    if key in ("bit_flip_3", "bitflip_3", "3_1_1_bit_flip"):
        return {
            "name": "bit_flip_3",
            "stabilizers": ["ZZI", "IZZ"],
            "logical_x": ["XXX"],
            "logical_z": ["ZII"],
            "surface_meta": None,
        }
    if key in ("phase_flip_3", "phaseflip_3", "3_1_1_phase_flip"):
        return {
            "name": "phase_flip_3",
            "stabilizers": ["XXI", "IXX"],
            "logical_x": ["XII"],
            "logical_z": ["ZZZ"],
            "surface_meta": None,
        }
    if key in ("four_qubit_422", "422", "4_2_2", "error_detecting_422"):
        return {
            "name": "four_qubit_422",
            "stabilizers": ["XXXX", "ZZZZ"],
            "logical_x": ["XXII", "XIXI"],
            "logical_z": ["ZIZI", "ZZII"],
            "surface_meta": None,
        }
    if key in ("five_qubit_513", "513", "laflamme_513", "perfect_513"):
        return {
            "name": "five_qubit_513",
            "stabilizers": ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
            "logical_x": ["XXXXX"],
            "logical_z": ["ZZZZZ"],
            "surface_meta": None,
        }
    if key in ("steane_713", "713", "steane"):
        return {
            "name": "steane_713",
            "stabilizers": [
                "IIIXXXX",
                "IXXIIXX",
                "XIXIXIX",
                "IIIZZZZ",
                "IZZIIZZ",
                "ZIZIZIZ",
            ],
            "logical_x": ["XXXXXXX"],
            "logical_z": ["ZZZZZZZ"],
            "surface_meta": None,
        }
    if key in ("shor_913", "913", "shor"):
        return {
            "name": "shor_913",
            "stabilizers": [
                "ZZIIIIIII",
                "IZZIIIIII",
                "IIIZZIIII",
                "IIIIZZIII",
                "IIIIIIZZI",
                "IIIIIIIZZ",
                "XXXXXXIII",
                "IIIXXXXXX",
            ],
            "logical_x": ["ZZZZZZZZZ"],
            "logical_z": ["XXXXXXXXX"],
            "surface_meta": None,
        }
    if key in ("surface_code_d3", "surface_d3", "surface_3", "rotated_surface_d3"):
        return build_rotated_surface_code_definition(3)
    if key in ("surface_code_d5", "surface_d5", "surface_5", "rotated_surface_d5"):
        return build_rotated_surface_code_definition(5)
    if key in ("surface_code_d7", "surface_d7", "surface_7", "rotated_surface_d7"):
        return build_rotated_surface_code_definition(7)
    raise QECStabilizerOracleError(
        f"Unknown built-in code {code_name!r}; available: {list(BUILTIN_CODES)}",
        error_code="UNKNOWN_CODE",
    )


def build_stabilizer_code_spec(
    *,
    code_name: str | None = None,
    stabilizers: Sequence[str] | None = None,
    logical_x: Sequence[str] | None = None,
    logical_z: Sequence[str] | None = None,
    surface_distance: int | None = None,
    allow_dependent: bool = False,
) -> StabilizerCodeSpec:
    """Parse, validate, and construct a verified StabilizerCodeSpec."""
    surface_meta: dict[str, Any] | None = None
    name = "custom_stabilizer_code"

    if surface_distance is not None:
        raw = build_rotated_surface_code_definition(surface_distance)
        name = raw["name"]
        stab_strs_raw = raw["stabilizers"]
        lx_strs_raw: Sequence[str] | None = raw["logical_x"]
        lz_strs_raw: Sequence[str] | None = raw["logical_z"]
        surface_meta = raw["surface_meta"]
    elif code_name is not None and stabilizers is None:
        raw = _builtin_code_raw(_req_str(code_name, "code_name"))
        name = raw["name"]
        stab_strs_raw = raw["stabilizers"]
        lx_strs_raw = raw["logical_x"] if logical_x is None else logical_x
        lz_strs_raw = raw["logical_z"] if logical_z is None else logical_z
        surface_meta = raw["surface_meta"]
    elif stabilizers is not None:
        if code_name is not None:
            name = _req_str(code_name, "code_name")
        if not isinstance(stabilizers, list) or len(stabilizers) == 0:
            raise QECStabilizerOracleError("Parameter 'stabilizers' must be a non-empty list of Pauli strings")
        if len(stabilizers) > MAX_GENERATORS:
            raise QECStabilizerOracleError(f"Number of stabilizers ({len(stabilizers)}) exceeds cap ({MAX_GENERATORS})")
        stab_strs_raw = stabilizers
        lx_strs_raw = logical_x
        lz_strs_raw = logical_z
    else:
        raise QECStabilizerOracleError("Must specify 'code_name', 'surface_distance', or 'stabilizers'")

    # Parse stabilizers
    x0, z0, r0 = parse_pauli_string(stab_strs_raw[0], allow_sign=True)
    n = len(x0)
    m = len(stab_strs_raw)
    H_x = np.zeros((m, n), dtype=np.uint8)
    H_z = np.zeros((m, n), dtype=np.uint8)
    H_r = np.zeros(m, dtype=np.uint8)
    canonical_stabs: list[str] = []
    for idx, s_raw in enumerate(stab_strs_raw):
        xi, zi, ri = parse_pauli_string(s_raw, expected_n=n, allow_sign=True)
        if not np.any(xi) and not np.any(zi):
            raise QECStabilizerOracleError(
                f"Stabilizer generator {idx} ({s_raw!r}) is the identity operator",
                error_code="IDENTITY_STABILIZER",
            )
        H_x[idx] = xi
        H_z[idx] = zi
        H_r[idx] = ri
        canonical_stabs.append(format_pauli_string(xi, zi, ri if ri else None, include_plus=False))

    # 1. Verify mutual commutativity: S Omega S^T = 0 (mod 2)
    gram = symplectic_gram_matrix(H_x, H_z)
    if np.any(gram != 0):
        anti_pairs = [
            [int(i), int(j)]
            for i in range(m)
            for j in range(i + 1, m)
            if gram[i, j] != 0
        ]
        raise QECStabilizerOracleError(
            f"Stabilizer generators do not mutually commute ({len(anti_pairs)} anticommuting pairs; first pair: {anti_pairs[0]})",
            error_code="NON_COMMUTING_STABILIZERS",
            details={"anticommuting_pairs": anti_pairs[:16], "total_anticommuting_pairs": len(anti_pairs)},
        )

    # 2. Compute exact F_2 rank & check generator independence
    H_xz = np.hstack([H_x, H_z]).astype(np.uint8)
    _, _, rank = gf2_rref(H_xz)
    if rank < m:
        if not allow_dependent:
            raise QECStabilizerOracleError(
                f"Stabilizer generators are linearly dependent over F_2 (rank={rank} < num_generators={m})",
                error_code="DEPENDENT_STABILIZERS",
                details={"rank": rank, "num_generators": m},
            )
        # Keep maximal independent subset if explicitly allowed
        indep_indices: list[int] = []
        basis_list: list[np.ndarray] = []
        cur_rref = np.zeros((0, 2 * n), dtype=np.uint8)
        cur_pivs: list[int] = []
        for idx in range(m):
            if not gf2_in_rowspan(cur_rref, cur_pivs, H_xz[idx]):
                indep_indices.append(idx)
                basis_list.append(H_xz[idx])
                cur_rref, cur_pivs, _ = gf2_rref(np.vstack(basis_list))
        H_xz = H_xz[indep_indices]
        H_x = H_x[indep_indices]
        H_z = H_z[indep_indices]
        H_r = H_r[indep_indices]
        canonical_stabs = [canonical_stabs[i] for i in indep_indices]
        m = len(indep_indices)

    if rank > n:
        raise QECStabilizerOracleError(f"Stabilizer rank {rank} exceeds qubit count {n}")
    k = n - rank

    # Detect CSS structure: every generator is pure-X or pure-Z
    x_stab_indices: list[int] = []
    z_stab_indices: list[int] = []
    is_css = True
    for idx in range(rank):
        has_x = bool(np.any(H_x[idx]))
        has_z = bool(np.any(H_z[idx]))
        if has_x and not has_z:
            x_stab_indices.append(idx)
        elif has_z and not has_x:
            z_stab_indices.append(idx)
        else:
            is_css = False

    # 3. Validate supplied logical operators OR synthesize canonical symplectic logicals
    if lx_strs_raw is not None or lz_strs_raw is not None:
        if lx_strs_raw is None or lz_strs_raw is None:
            raise QECStabilizerOracleError(
                "Must supply both 'logical_x' and 'logical_z' together (or omit both for automatic synthesis)",
                error_code="INCOMPLETE_LOGICALS",
            )
        if not isinstance(lx_strs_raw, list) or not isinstance(lz_strs_raw, list):
            raise QECStabilizerOracleError("'logical_x' and 'logical_z' must be lists of Pauli strings")
        if len(lx_strs_raw) != k or len(lz_strs_raw) != k:
            raise QECStabilizerOracleError(
                f"Expected k={k} logical_x and logical_z operators, got ({len(lx_strs_raw)}, {len(lz_strs_raw)})",
                error_code="LOGICAL_COUNT_MISMATCH",
            )
        lx_xz = np.zeros((k, 2 * n), dtype=np.uint8)
        lx_r = np.zeros(k, dtype=np.uint8)
        lz_xz = np.zeros((k, 2 * n), dtype=np.uint8)
        lz_r = np.zeros(k, dtype=np.uint8)
        for j in range(k):
            xx, xz, xr = parse_pauli_string(lx_strs_raw[j], expected_n=n, allow_sign=True)
            lx_xz[j, :n] = xx
            lx_xz[j, n:] = xz
            lx_r[j] = xr
            zx, zz, zr = parse_pauli_string(lz_strs_raw[j], expected_n=n, allow_sign=True)
            lz_xz[j, :n] = zx
            lz_xz[j, n:] = zz
            lz_r[j] = zr
    else:
        lx_xz, lz_xz = symplectic_complete_logicals(H_xz, n)
        lx_r = np.zeros(k, dtype=np.uint8)
        lz_r = np.zeros(k, dtype=np.uint8)

    # Verify logical algebraic relations rigorously
    if k > 0:
        if np.any(symplectic_cross_matrix(H_xz[:, :n], H_xz[:, n:], lx_xz[:, :n], lx_xz[:, n:]) != 0):
            raise QECStabilizerOracleError("Supplied logical_x does not commute with all stabilizers", error_code="INVALID_LOGICALS")
        if np.any(symplectic_cross_matrix(H_xz[:, :n], H_xz[:, n:], lz_xz[:, :n], lz_xz[:, n:]) != 0):
            raise QECStabilizerOracleError("Supplied logical_z does not commute with all stabilizers", error_code="INVALID_LOGICALS")
        if np.any(symplectic_gram_matrix(lx_xz[:, :n], lx_xz[:, n:]) != 0):
            raise QECStabilizerOracleError("Supplied logical_x operators do not mutually commute", error_code="INVALID_LOGICALS")
        if np.any(symplectic_gram_matrix(lz_xz[:, :n], lz_xz[:, n:]) != 0):
            raise QECStabilizerOracleError("Supplied logical_z operators do not mutually commute", error_code="INVALID_LOGICALS")
        xz_cross = symplectic_cross_matrix(lx_xz[:, :n], lx_xz[:, n:], lz_xz[:, :n], lz_xz[:, n:])
        if not np.array_equal(xz_cross, np.eye(k, dtype=np.int64)):
            raise QECStabilizerOracleError(
                "Supplied logical operators fail canonical anticommutation (X_i Omega Z_j^T != delta_ij)",
                error_code="INVALID_LOGICALS",
            )
        combined = np.vstack([H_xz, lx_xz, lz_xz])
        _, _, comb_rank = gf2_rref(combined)
        if comb_rank != n + k:
            raise QECStabilizerOracleError(
                f"Logical operators are not independent of stabilizers (rank={comb_rank} != n+k={n + k})",
                error_code="INVALID_LOGICALS",
            )

    lx_strings = [format_pauli_string(lx_xz[j, :n], lx_xz[j, n:], int(lx_r[j]) if lx_r[j] else None, include_plus=False) for j in range(k)]
    lz_strings = [format_pauli_string(lz_xz[j, :n], lz_xz[j, n:], int(lz_r[j]) if lz_r[j] else None, include_plus=False) for j in range(k)]

    return StabilizerCodeSpec(
        name=name,
        n=n,
        r=rank,
        k=k,
        stabilizer_strings=canonical_stabs,
        logical_x_strings=lx_strings,
        logical_z_strings=lz_strings,
        H_xz=H_xz,
        H_r=H_r,
        lx_xz=lx_xz,
        lx_r=lx_r,
        lz_xz=lz_xz,
        lz_r=lz_r,
        is_css=is_css,
        x_stab_indices=x_stab_indices,
        z_stab_indices=z_stab_indices,
        surface_meta=surface_meta,
    )


def get_builtin_code(code_name: str) -> StabilizerCodeSpec:
    return build_stabilizer_code_spec(code_name=code_name)


# ---------------------------------------------------------------------------
# Fast Single-Integer Bitmask Syndrome Tables & Exact Code Distance Engine
# ---------------------------------------------------------------------------


def _build_pauli_bitmask_tables(code: StabilizerCodeSpec) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Precompute single-integer syndrome and logical-commutation bitmasks for every single-qubit Pauli.

    For each qubit q in 0..n-1, returns:
      syn_q[q] = (syn_X, syn_Z, syn_Y) where bit i of syn_P is <g_i, P_q>_Omega.
      log_q[q] = (log_X, log_Z, log_Y) where bits 0..k-1 are <X_L_j, P_q> and bits k..2k-1 are <Z_L_j, P_q>.
    """
    n = code.n
    r = code.r
    k = code.k
    Hx = code.H_xz[:, :n]
    Hz = code.H_xz[:, n:]
    LXx = code.lx_xz[:, :n] if k > 0 else np.zeros((0, n), dtype=np.uint8)
    LXz = code.lx_xz[:, n:] if k > 0 else np.zeros((0, n), dtype=np.uint8)
    LZx = code.lz_xz[:, :n] if k > 0 else np.zeros((0, n), dtype=np.uint8)
    LZz = code.lz_xz[:, n:] if k > 0 else np.zeros((0, n), dtype=np.uint8)

    syn_q: list[tuple[int, int, int]] = []
    log_q: list[tuple[int, int, int]] = []
    for q in range(n):
        # X_q anticommutes with stabilizer i iff Hz[i, q] == 1
        # Z_q anticommutes with stabilizer i iff Hx[i, q] == 1
        # Y_q anticommutes with stabilizer i iff (Hx[i, q] ^ Hz[i, q]) == 1
        sx = 0
        sz = 0
        for i in range(r):
            if Hz[i, q]:
                sx |= (1 << i)
            if Hx[i, q]:
                sz |= (1 << i)
        sy = sx ^ sz
        syn_q.append((sx, sz, sy))

        lx_m = 0
        lz_m = 0
        for j in range(k):
            if LXz[j, q]:
                lx_m |= (1 << j)
            if LXx[j, q]:
                lz_m |= (1 << j)
            if LZz[j, q]:
                lx_m |= (1 << (k + j))
            if LZx[j, q]:
                lz_m |= (1 << (k + j))
        ly_m = lx_m ^ lz_m
        log_q.append((lx_m, lz_m, ly_m))
    return syn_q, log_q


def _compute_css_exact_distance(
    code: StabilizerCodeSpec,
    max_weight_x: int,
    max_weight_z: int,
) -> dict[str, Any]:
    """Exact CSS code distance d = min(d_X, d_Z) via single-integer XOR enumeration."""
    n = code.n
    syn_q, log_q = _build_pauli_bitmask_tables(code)
    # Pure-X logicals: X_q has syndrome syn_q[q][0] and logical parity log_q[q][0]
    sx_arr = [syn_q[q][0] for q in range(n)]
    lx_arr = [log_q[q][0] for q in range(n)]
    # Pure-Z logicals: Z_q has syndrome syn_q[q][1] and logical parity log_q[q][1]
    sz_arr = [syn_q[q][1] for q in range(n)]
    lz_arr = [log_q[q][1] for q in range(n)]

    def search_sector(s_arr: list[int], l_arr: list[int], pauli_char: str, max_w: int) -> tuple[int | None, str | None, int]:
        checked = 0
        for w in range(1, min(max_w, n) + 1):
            for comb in itertools.combinations(range(n), w):
                checked += 1
                s_acc = 0
                for q in comb:
                    s_acc ^= s_arr[q]
                if s_acc == 0:
                    l_acc = 0
                    for q in comb:
                        l_acc ^= l_arr[q]
                    if l_acc != 0:
                        chars = ["I"] * n
                        for q in comb:
                            chars[q] = pauli_char
                        return w, "".join(chars), checked
        return None, None, checked

    d_x, wit_x, chk_x = search_sector(sx_arr, lx_arr, "X", max_weight_x)
    d_z, wit_z, chk_z = search_sector(sz_arr, lz_arr, "Z", max_weight_z)

    if d_x is not None and d_z is not None:
        if d_x <= d_z:
            d, wit = d_x, wit_x
        else:
            d, wit = d_z, wit_z
        return {
            "exact": True,
            "method": "exhaustive_css_weight_enumeration",
            "distance": d,
            "d_x": d_x,
            "d_z": d_z,
            "min_weight_logical_witness": wit,
            "min_weight_x_logical": wit_x,
            "min_weight_z_logical": wit_z,
            "candidates_checked": chk_x + chk_z,
        }
    return {
        "exact": False,
        "method": "exhaustive_css_weight_enumeration_truncated",
        "distance": None,
        "d_x": d_x,
        "d_z": d_z,
        "min_weight_logical_witness": wit_x or wit_z,
        "candidates_checked": chk_x + chk_z,
    }


def _compute_general_exact_distance(code: StabilizerCodeSpec, max_weight: int) -> dict[str, Any]:
    """Exact general stabilizer code distance d = min wt(N(S) \\ <S>) via single-integer XOR search."""
    n = code.n
    syn_q, log_q = _build_pauli_bitmask_tables(code)
    p_chars = ("X", "Z", "Y")
    checked = 0

    for w in range(1, min(max_weight, n) + 1):
        for comb in itertools.combinations(range(n), w):
            # Recursive/nested loop over 3^w Pauli choices on comb
            if w == 1:
                q0 = comb[0]
                for p0 in range(3):
                    checked += 1
                    if syn_q[q0][p0] == 0 and log_q[q0][p0] != 0:
                        chars = ["I"] * n
                        chars[q0] = p_chars[p0]
                        return {
                            "exact": True,
                            "method": "exhaustive_pauli_weight_enumeration",
                            "distance": 1,
                            "min_weight_logical_witness": "".join(chars),
                            "candidates_checked": checked,
                        }
            else:
                for p_tuple in itertools.product(range(3), repeat=w):
                    checked += 1
                    s_acc = 0
                    for idx_c in range(w):
                        s_acc ^= syn_q[comb[idx_c]][p_tuple[idx_c]]
                    if s_acc == 0:
                        l_acc = 0
                        for idx_c in range(w):
                            l_acc ^= log_q[comb[idx_c]][p_tuple[idx_c]]
                        if l_acc != 0:
                            chars = ["I"] * n
                            for idx_c in range(w):
                                chars[comb[idx_c]] = p_chars[p_tuple[idx_c]]
                            return {
                                "exact": True,
                                "method": "exhaustive_pauli_weight_enumeration",
                                "distance": w,
                                "min_weight_logical_witness": "".join(chars),
                                "candidates_checked": checked,
                            }
    return {
        "exact": False,
        "method": "exhaustive_pauli_weight_enumeration_truncated",
        "distance": None,
        "min_weight_logical_witness": None,
        "candidates_checked": checked,
    }


def _surface_code_boundary_distance_proof(code: StabilizerCodeSpec) -> dict[str, Any]:
    """Exact topological shortest-path distance proof on rotated planar surface code detector graphs.

    In the X-detector graph (detects Z-errors), the two rough boundaries are TOP (row 0) and
    BOTTOM (row d-1). Every minimal non-trivial Z-logical is a path connecting TOP to BOTTOM.
    In the Z-detector graph (detects X-errors), the two rough boundaries are LEFT (col 0) and
    RIGHT (col d-1). Every minimal non-trivial X-logical is a path connecting LEFT to RIGHT.
    """
    if code.surface_meta is None:
        raise QECStabilizerOracleError("Code does not carry rotated surface code geometry metadata")
    d = int(code.surface_meta["distance"])
    n = code.n
    x_stabs = code.surface_meta["x_stabilizers"]
    z_stabs = code.surface_meta["z_stabilizers"]

    def shortest_boundary_to_boundary(
        stabs: list[dict[str, Any]],
        side_a_qubits: set[int],
        side_b_qubits: set[int],
        pauli_char: str,
    ) -> tuple[int, str]:
        m = len(stabs)
        node_a = m
        node_b = m + 1
        adj: list[list[tuple[int, int]]] = [[] for _ in range(m + 2)]

        # Map each data qubit to the stabilizers containing it
        q_to_stabs: list[list[int]] = [[] for _ in range(n)]
        for s_idx, s_info in enumerate(stabs):
            for q in s_info["qubits"]:
                q_to_stabs[q].append(s_idx)

        for q in range(n):
            inc = q_to_stabs[q]
            if len(inc) == 2:
                u, v = inc[0], inc[1]
                adj[u].append((v, q))
                adj[v].append((u, q))
            elif len(inc) == 1:
                u = inc[0]
                if q in side_a_qubits:
                    adj[u].append((node_a, q))
                    adj[node_a].append((u, q))
                elif q in side_b_qubits:
                    adj[u].append((node_b, q))
                    adj[node_b].append((u, q))
                else:
                    raise QECStabilizerOracleError(f"Unexpected boundary qubit {q} outside rough boundaries")
            else:
                raise QECStabilizerOracleError(f"Surface code qubit {q} has invalid detector degree {len(inc)}")

        # BFS from node_a to node_b
        dist = [-1] * (m + 2)
        parent: list[tuple[int, int] | None] = [None] * (m + 2)
        dist[node_a] = 0
        dq: deque[int] = deque([node_a])
        while dq:
            u = dq.popleft()
            if u == node_b:
                break
            for v, q in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    parent[v] = (u, q)
                    dq.append(v)
        if dist[node_b] == -1:
            raise QECStabilizerOracleError("Disconnected boundary graph in surface code distance proof")
        # Reconstruct qubit path
        path_qubits: list[int] = []
        cur = node_b
        while cur != node_a:
            prev_info = parent[cur]
            assert prev_info is not None
            prev_u, q = prev_info
            path_qubits.append(q)
            cur = prev_u
        chars = ["I"] * n
        for q in path_qubits:
            chars[q] = pauli_char
        return dist[node_b], "".join(chars)

    top_qubits = {c for c in range(d)}
    bottom_qubits = {(d - 1) * d + c for c in range(d)}
    left_qubits = {r * d for r in range(d)}
    right_qubits = {r * d + (d - 1) for r in range(d)}

    d_z, wit_z = shortest_boundary_to_boundary(x_stabs, top_qubits, bottom_qubits, "Z")
    d_x, wit_x = shortest_boundary_to_boundary(z_stabs, left_qubits, right_qubits, "X")
    return {
        "exact": True,
        "method": "surface_code_boundary_graph_shortest_path",
        "distance": min(d_x, d_z),
        "d_x": d_x,
        "d_z": d_z,
        "min_weight_logical_witness": wit_x if d_x <= d_z else wit_z,
        "min_weight_x_logical": wit_x,
        "min_weight_z_logical": wit_z,
    }


def compute_exact_code_distance(code: StabilizerCodeSpec) -> dict[str, Any]:
    """Compute provably exact code distance d = min wt(N(S) \\ <S>) with witness."""
    if code.k == 0:
        return {
            "exact": True,
            "method": "trivial_k0_stabilizer_state",
            "distance": None,
            "min_weight_logical_witness": None,
        }

    # Upper bound from known logical operators
    known_ub = min(
        [pauli_weight(code.lx_xz[j, :code.n], code.lx_xz[j, code.n:]) for j in range(code.k)]
        + [pauli_weight(code.lz_xz[j, :code.n], code.lz_xz[j, code.n:]) for j in range(code.k)]
    )

    # Surface code d=3, d=5: cross-check BOTH exhaustive CSS enumeration AND topological graph proof!
    if code.surface_meta is not None:
        graph_proof = _surface_code_boundary_distance_proof(code)
        d_surf = int(code.surface_meta["distance"])
        if d_surf <= 5:
            css_proof = _compute_css_exact_distance(code, max_weight_x=d_surf, max_weight_z=d_surf)
            if not css_proof["exact"] or css_proof["distance"] != graph_proof["distance"]:
                raise QECStabilizerOracleError("Surface code CSS enumeration and graph distance proof disagreed")
            # For d=3 (n=9), ALSO cross-check full general (non-CSS) Pauli enumeration!
            if d_surf == 3:
                gen_proof = _compute_general_exact_distance(code, max_weight=3)
                if not gen_proof["exact"] or gen_proof["distance"] != graph_proof["distance"]:
                    raise QECStabilizerOracleError("Surface-3 general Pauli and graph distance proof disagreed")
                css_proof["general_pauli_crosscheck_distance"] = gen_proof["distance"]
            css_proof["graph_shortest_path_distance"] = graph_proof["distance"]
            css_proof["method"] = "exhaustive_css_and_surface_graph_crosschecked"
            return css_proof
        return graph_proof

    # General CSS codes (n <= 25 and manageable search)
    if code.is_css and code.n <= 25:
        cap_w = 5 if code.n > 15 else code.n
        css_proof = _compute_css_exact_distance(code, max_weight_x=cap_w, max_weight_z=cap_w)
        if code.n <= 9 and css_proof["exact"] and css_proof["distance"] is not None and css_proof["distance"] <= 3:
            gen_proof = _compute_general_exact_distance(code, max_weight=css_proof["distance"])
            if not gen_proof["exact"] or gen_proof["distance"] != css_proof["distance"]:
                raise QECStabilizerOracleError("CSS and general Pauli distance cross-check disagreed")
            css_proof["general_pauli_crosscheck_distance"] = gen_proof["distance"]
        return css_proof

    # General non-CSS stabilizer codes
    if code.n <= 12:
        max_w = min(known_ub, 4 if code.n > 9 else code.n)
        return _compute_general_exact_distance(code, max_weight=max_w)

    return {
        "exact": False,
        "method": "logical_upper_bound_only",
        "distance": None,
        "distance_upper_bound": known_ub,
        "min_weight_logical_witness": None,
    }


def _compute_min_stabilizer_weight(code: StabilizerCodeSpec) -> tuple[int, bool]:
    """Return (min_non_identity_stabilizer_weight, is_exact_over_full_group)."""
    n = code.n
    r = code.r
    min_gen_w = min(pauli_weight(code.H_xz[i, :n], code.H_xz[i, n:]) for i in range(r))
    if r <= 12:
        # Exact enumeration over all 2^r - 1 non-identity elements of <S> using integer bitmasks!
        hx_masks = [0] * r
        hz_masks = [0] * r
        for i in range(r):
            mx = 0
            mz = 0
            for q in range(n):
                if code.H_xz[i, q]:
                    mx |= (1 << q)
                if code.H_xz[i, n + q]:
                    mz |= (1 << q)
            hx_masks[i] = mx
            hz_masks[i] = mz
        # Gray-code-style DP over 2^r elements in O(2^r)
        size = 1 << r
        gx = [0] * size
        gz = [0] * size
        best_w = n
        for bit in range(r):
            step = 1 << bit
            mx = hx_masks[bit]
            mz = hz_masks[bit]
            for j in range(step):
                cx = gx[j] ^ mx
                cz = gz[j] ^ mz
                gx[step + j] = cx
                gz[step + j] = cz
                w = (cx | cz).bit_count()
                if w < best_w:
                    best_w = w
        return best_w, True
    return min_gen_w, False


def verify_stabilizer_code(
    *,
    code_name: str | None = None,
    stabilizers: Sequence[str] | None = None,
    logical_x: Sequence[str] | None = None,
    logical_z: Sequence[str] | None = None,
    surface_distance: int | None = None,
    allow_dependent: bool = False,
) -> dict[str, Any]:
    """Verify stabilizer/CSS code [[n, k, d]], commutativity, F_2 rank, logicals, distance, and bounds."""
    code = build_stabilizer_code_spec(
        code_name=code_name,
        stabilizers=stabilizers,
        logical_x=logical_x,
        logical_z=logical_z,
        surface_distance=surface_distance,
        allow_dependent=allow_dependent,
    )
    n, r, k = code.n, code.r, code.k

    # Explicit commutation & anticommutation checks
    s_gram = symplectic_gram_matrix(code.H_xz[:, :n], code.H_xz[:, n:])
    stabilizers_commute = bool(np.all(s_gram == 0))

    logicals_commute_with_s = True
    logicals_anticommute_canonical = True
    if k > 0:
        lx_s = symplectic_cross_matrix(code.H_xz[:, :n], code.H_xz[:, n:], code.lx_xz[:, :n], code.lx_xz[:, n:])
        lz_s = symplectic_cross_matrix(code.H_xz[:, :n], code.H_xz[:, n:], code.lz_xz[:, :n], code.lz_xz[:, n:])
        logicals_commute_with_s = bool(np.all(lx_s == 0) and np.all(lz_s == 0))
        xz_cross = symplectic_cross_matrix(code.lx_xz[:, :n], code.lx_xz[:, n:], code.lz_xz[:, :n], code.lz_xz[:, n:])
        xx_gram = symplectic_gram_matrix(code.lx_xz[:, :n], code.lx_xz[:, n:])
        zz_gram = symplectic_gram_matrix(code.lz_xz[:, :n], code.lz_xz[:, n:])
        logicals_anticommute_canonical = bool(
            np.array_equal(xz_cross, np.eye(k, dtype=np.int64))
            and np.all(xx_gram == 0)
            and np.all(zz_gram == 0)
        )

    dist_info = compute_exact_code_distance(code)
    d = dist_info.get("distance")

    min_stab_w, min_stab_exact = _compute_min_stabilizer_weight(code)
    is_degenerate: bool | None = None
    if d is not None:
        if min_stab_w < d:
            is_degenerate = True
        elif min_stab_exact:
            is_degenerate = False

    # Quantum Singleton Bound: n - k >= 2(d - 1)
    # Quantum Hamming Bound (non-degenerate): sum_{j=0}^t 3^j C(n, j) <= 2^(n - k), t = floor((d-1)/2)
    bounds: dict[str, Any] = {}
    if d is not None:
        singleton_lhs = n - k
        singleton_rhs = 2 * (d - 1)
        singleton_holds = singleton_lhs >= singleton_rhs
        t_corr = (d - 1) // 2
        hamming_lhs = sum(math.comb(n, j) * (3 ** j) for j in range(t_corr + 1))
        hamming_rhs = 1 << (n - k)
        hamming_holds = hamming_lhs <= hamming_rhs
        bounds = {
            "correctable_weight_t": t_corr,
            "quantum_singleton_bound": {
                "formula": "n - k >= 2*(d - 1)",
                "lhs": singleton_lhs,
                "rhs": singleton_rhs,
                "slack": singleton_lhs - singleton_rhs,
                "holds": bool(singleton_holds),
                "is_quantum_mds": bool(singleton_lhs == singleton_rhs),
            },
            "quantum_hamming_bound": {
                "formula": "sum_{j=0}^t 3^j * C(n, j) <= 2^(n - k)",
                "t": t_corr,
                "lhs": int(hamming_lhs),
                "rhs": int(hamming_rhs),
                "holds": bool(hamming_holds),
                "applicable_non_degenerate": bool(is_degenerate is False),
                "is_quantum_perfect": bool(is_degenerate is False and hamming_lhs == hamming_rhs),
            },
        }

    return {
        "witness_type": "stabilizer_code",
        "code_name": code.name,
        "parameters": [n, k, d],
        "notation": f"[[{n}, {k}, {d if d is not None else '?'}]]",
        "n": n,
        "r": r,
        "k": k,
        "d": d,
        "is_css": code.is_css,
        "num_x_stabilizers": len(code.x_stab_indices) if code.is_css else None,
        "num_z_stabilizers": len(code.z_stab_indices) if code.is_css else None,
        "stabilizers_commute": stabilizers_commute,
        "f2_rank": r,
        "generators_independent": True,
        "logicals_commute_with_stabilizers": logicals_commute_with_s,
        "logicals_canonical_anticommutation": logicals_anticommute_canonical,
        "stabilizers": code.stabilizer_strings,
        "logical_x": code.logical_x_strings,
        "logical_z": code.logical_z_strings,
        "distance_proof": dist_info,
        "min_stabilizer_weight": min_stab_w,
        "min_stabilizer_weight_exact": min_stab_exact,
        "is_degenerate": is_degenerate,
        "bounds": bounds,
        "surface_distance": code.surface_meta["distance"] if code.surface_meta else None,
    }


# ---------------------------------------------------------------------------
# Subsystem 3: Syndrome Extraction, Minimum-Weight Decoder &
#              Rotated Surface Code MWPM Defect-Pairing Decoder
# ---------------------------------------------------------------------------


def compute_syndrome_vector(code: StabilizerCodeSpec, err_x: np.ndarray, err_z: np.ndarray) -> np.ndarray:
    """Exact syndrome s = S Omega e^T (mod 2) of shape (r,), uint8."""
    n = code.n
    s = symplectic_cross_matrix(
        code.H_xz[:, :n], code.H_xz[:, n:],
        err_x.reshape(1, n), err_z.reshape(1, n),
    ).reshape(-1)
    return s.astype(np.uint8)


def _syndrome_vec_to_int(s: np.ndarray) -> int:
    val = 0
    for i in range(len(s)):
        if s[i]:
            val |= (1 << i)
    return val


class GeneralMinWeightSyndromeDecoder:
    """Exact weight-ordered minimum-weight syndrome lookup / BFS decoder for general stabilizer codes."""

    def __init__(self, code: StabilizerCodeSpec, *, max_table_weight: int | None = None):
        self.code = code
        self.n = code.n
        self.r = code.r
        self.syn_q, self.log_q = _build_pauli_bitmask_tables(code)
        self.table: dict[int, tuple[int, tuple[tuple[int, int], ...]]] = {0: (0, ())}
        self.max_built_weight = 0

        # Choose safe exact BFS weight budget so lookup build stays well under milliseconds
        if max_table_weight is None:
            if code.n <= 5:
                max_w = 2
            elif code.n <= 7:
                max_w = 2
            elif code.n <= 9:
                max_w = 3
            else:
                max_w = 1
        else:
            max_w = _req_int(max_table_weight, "max_table_weight", 1, 3)

        target_syndromes = (1 << self.r) if self.r <= 14 else 10**9
        for w in range(1, min(max_w, self.n) + 1):
            # Cap candidate count to keep general BFS instant
            est = math.comb(self.n, w) * (3 ** w)
            if est > 120_000:
                break
            self.max_built_weight = w
            for comb in itertools.combinations(range(self.n), w):
                for p_tuple in itertools.product(range(3), repeat=w):
                    s_int = 0
                    for idx_c in range(w):
                        s_int ^= self.syn_q[comb[idx_c]][p_tuple[idx_c]]
                    if s_int not in self.table:
                        self.table[s_int] = (w, tuple((comb[idx_c], p_tuple[idx_c]) for idx_c in range(w)))
            if len(self.table) >= target_syndromes:
                break

    def decode(self, syndrome: np.ndarray) -> dict[str, Any]:
        s_int = _syndrome_vec_to_int(syndrome)
        rec_x = np.zeros(self.n, dtype=np.uint8)
        rec_z = np.zeros(self.n, dtype=np.uint8)

        entry = self.table.get(s_int)
        if entry is not None:
            w, ops = entry
            for q, p_idx in ops:
                if p_idx == 0:
                    rec_x[q] = 1
                elif p_idx == 1:
                    rec_z[q] = 1
                else:
                    rec_x[q] = 1
                    rec_z[q] = 1
            return {
                "recovery_x": rec_x,
                "recovery_z": rec_z,
                "recovery_pauli": format_pauli_string(rec_x, rec_z),
                "recovery_weight": w,
                "decoder_method": "exact_min_weight_bfs_lookup",
                "optimality_certified": True,
            }

        # Fallback: exact F_2 linear solve H Omega r^T = s (mod 2) — always clears syndrome!
        H_omega = _apply_omega_right(self.code.H_xz, self.n)
        sol = gf2_solve_linear(H_omega, syndrome)
        if sol is None:
            raise QECStabilizerOracleError("Inconsistent syndrome vector")
        rec_x = sol[:self.n].astype(np.uint8)
        rec_z = sol[self.n:].astype(np.uint8)
        return {
            "recovery_x": rec_x,
            "recovery_z": rec_z,
            "recovery_pauli": format_pauli_string(rec_x, rec_z),
            "recovery_weight": pauli_weight(rec_x, rec_z),
            "decoder_method": "gf2_linear_coset_solver",
            "optimality_certified": False,
        }


class RotatedSurfaceCodeMWPMDecoder:
    """Exact graph-based Minimum-Weight Perfect Matching / shortest-path defect-pairing decoder
    for rotated planar surface codes [[d^2, 1, d]].

    Decodes Z-errors on the X-stabilizer detector graph G_X and X-errors on the Z-stabilizer
    detector graph G_Z independently (handling Y = i X Z automatically as simultaneous X + Z).
    Uses exact bitmask DP over active defects (globally optimal for ALL syndromes on d=3, d=5,
    and all syndromes with <= 16 defects per sector on d=7).
    """

    def __init__(self, code: StabilizerCodeSpec):
        if code.surface_meta is None:
            raise QECStabilizerOracleError("RotatedSurfaceCodeMWPMDecoder requires a rotated surface code")
        self.code = code
        self.n = code.n
        self.d = int(code.surface_meta["distance"])
        self.x_stabs: list[dict[str, Any]] = code.surface_meta["x_stabilizers"]
        self.z_stabs: list[dict[str, Any]] = code.surface_meta["z_stabilizers"]
        self.num_x = len(self.x_stabs)
        self.num_z = len(self.z_stabs)
        # Precompute all-pairs shortest paths (and shortest path to virtual boundary) in G_X and G_Z
        self.gx_dist, self.gx_paths = self._build_detector_apsp(self.x_stabs)
        self.gz_dist, self.gz_paths = self._build_detector_apsp(self.z_stabs)

    def _build_detector_apsp(
        self,
        stabs: list[dict[str, Any]],
    ) -> tuple[np.ndarray, dict[tuple[int, int], tuple[int, ...]]]:
        """Build detector graph (nodes 0..m-1 + virtual boundary node m) and BFS all-pairs shortest paths."""
        m = len(stabs)
        b_node = m
        adj: list[list[tuple[int, int]]] = [[] for _ in range(m + 1)]
        q_to_stabs: list[list[int]] = [[] for _ in range(self.n)]
        for s_idx, s_info in enumerate(stabs):
            for q in s_info["qubits"]:
                q_to_stabs[q].append(s_idx)

        seen_edges: set[tuple[int, int]] = set()
        for q in range(self.n):
            inc = q_to_stabs[q]
            if len(inc) == 2:
                u, v = inc[0], inc[1]
                edge_key = (min(u, v), max(u, v))
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    adj[u].append((v, q))
                    adj[v].append((u, q))
            elif len(inc) == 1:
                u = inc[0]
                edge_key = (u, b_node)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    adj[u].append((b_node, q))
                    adj[b_node].append((u, q))
            else:
                raise QECStabilizerOracleError(f"Invalid surface detector degree {len(inc)} for qubit {q}")

        dist_mat = np.full((m + 1, m + 1), 10**9, dtype=np.int64)
        paths: dict[tuple[int, int], tuple[int, ...]] = {}

        for src in range(m + 1):
            dist_mat[src, src] = 0
            paths[(src, src)] = ()
            parent: list[tuple[int, int] | None] = [None] * (m + 1)
            dq: deque[int] = deque([src])
            while dq:
                u = dq.popleft()
                du = int(dist_mat[src, u])
                for v, q in adj[u]:
                    if dist_mat[src, v] > du + 1:
                        dist_mat[src, v] = du + 1
                        parent[v] = (u, q)
                        dq.append(v)
            for dst in range(m + 1):
                if dst == src:
                    continue
                chain: list[int] = []
                cur = dst
                while cur != src:
                    p_info = parent[cur]
                    assert p_info is not None
                    pu, q = p_info
                    chain.append(q)
                    cur = pu
                chain.reverse()
                paths[(src, dst)] = tuple(chain)

        return dist_mat, paths

    def _solve_sector_mwpm(
        self,
        defects: list[int],
        dist_mat: np.ndarray,
        paths: dict[tuple[int, int], tuple[int, ...]],
        b_node: int,
    ) -> tuple[np.ndarray, list[dict[str, Any]], bool]:
        """Solve minimum-weight defect pairing (pairwise or to boundary b_node) exactly via bitmask DP."""
        k_d = len(defects)
        rec = np.zeros(self.n, dtype=np.uint8)
        if k_d == 0:
            return rec, [], True

        # Exact bitmask DP for k_d <= 16 (covers 100% of ALL syndromes for d=3 and d=5!)
        if k_d <= 16:
            num_masks = 1 << k_d
            inf = 10**9
            dp = [inf] * num_masks
            choice: list[tuple[int, int]] = [(-1, -1)] * num_masks
            dp[0] = 0

            # Pre-extract small k_d x k_d distance matrix and boundary distances for speed
            d_pair = [[int(dist_mat[defects[i], defects[j]]) for j in range(k_d)] for i in range(k_d)]
            d_bnd = [int(dist_mat[defects[i], b_node]) for i in range(k_d)]

            for mask in range(1, num_masks):
                # Lowest set bit i
                lsb = mask & -mask
                i = lsb.bit_length() - 1
                rem_i = mask ^ lsb
                # Option 1: match i to boundary
                best_cost = d_bnd[i] + dp[rem_i]
                best_choice = (i, -1)
                # Option 2: pair i with another set bit j in rem_i
                sub = rem_i
                while sub:
                    lsb_j = sub & -sub
                    j = lsb_j.bit_length() - 1
                    cost = d_pair[i][j] + dp[rem_i ^ lsb_j]
                    if cost < best_cost:
                        best_cost = cost
                        best_choice = (i, j)
                    sub ^= lsb_j
                dp[mask] = best_cost
                choice[mask] = best_choice

            # Reconstruct optimal matching
            matchings: list[dict[str, Any]] = []
            cur_mask = num_masks - 1
            while cur_mask:
                i, j = choice[cur_mask]
                u = defects[i]
                if j == -1:
                    q_chain = paths[(u, b_node)]
                    for q in q_chain:
                        rec[q] ^= 1
                    matchings.append({"type": "boundary", "defect": u, "qubits": list(q_chain), "weight": len(q_chain)})
                    cur_mask ^= (1 << i)
                else:
                    v = defects[j]
                    q_chain = paths[(u, v)]
                    for q in q_chain:
                        rec[q] ^= 1
                    matchings.append({"type": "pair", "defects": [u, v], "qubits": list(q_chain), "weight": len(q_chain)})
                    cur_mask ^= ((1 << i) | (1 << j))
            return rec, matchings, True

        # Deterministic greedy fallback only when > 16 simultaneous defects in one sector (e.g. high-noise d=7)
        unmatched = set(defects)
        matchings = []
        while unmatched:
            best_c = 10**9
            best_pair: tuple[int, int] = (-1, -1)
            ulist = sorted(unmatched)
            for idx_a, u in enumerate(ulist):
                cb = int(dist_mat[u, b_node])
                if cb < best_c:
                    best_c = cb
                    best_pair = (u, -1)
                for v in ulist[idx_a + 1:]:
                    cp = int(dist_mat[u, v])
                    if cp < best_c:
                        best_c = cp
                        best_pair = (u, v)
            u, v = best_pair
            if v == -1:
                q_chain = paths[(u, b_node)]
                for q in q_chain:
                    rec[q] ^= 1
                matchings.append({"type": "boundary", "defect": u, "qubits": list(q_chain), "weight": len(q_chain)})
                unmatched.remove(u)
            else:
                q_chain = paths[(u, v)]
                for q in q_chain:
                    rec[q] ^= 1
                matchings.append({"type": "pair", "defects": [u, v], "qubits": list(q_chain), "weight": len(q_chain)})
                unmatched.remove(u)
                unmatched.remove(v)
        return rec, matchings, False

    def decode(self, syndrome: np.ndarray) -> dict[str, Any]:
        # Remember: stabilizers ordered [x_stabs..., z_stabs...]
        # X-stabilizer defects detect Z-errors; Z-stabilizer defects detect X-errors!
        s_x = syndrome[:self.num_x]
        s_z = syndrome[self.num_x:self.num_x + self.num_z]
        defects_x = [i for i in range(self.num_x) if s_x[i]]
        defects_z = [i for i in range(self.num_z) if s_z[i]]

        rec_z, match_z, opt_z = self._solve_sector_mwpm(defects_x, self.gx_dist, self.gx_paths, self.num_x)
        rec_x, match_x, opt_x = self._solve_sector_mwpm(defects_z, self.gz_dist, self.gz_paths, self.num_z)

        return {
            "recovery_x": rec_x,
            "recovery_z": rec_z,
            "recovery_pauli": format_pauli_string(rec_x, rec_z),
            "recovery_weight": pauli_weight(rec_x, rec_z),
            "decoder_method": "surface_code_mwpm_bitmask_dp",
            "optimality_certified": bool(opt_x and opt_z),
            "x_detector_defects": defects_x,
            "z_detector_defects": defects_z,
            "z_recovery_matchings": match_z,
            "x_recovery_matchings": match_x,
        }


def _evaluate_error_recovery(
    code: StabilizerCodeSpec,
    err_x: np.ndarray,
    err_z: np.ndarray,
    decoder: GeneralMinWeightSyndromeDecoder | RotatedSurfaceCodeMWPMDecoder,
    *,
    include_stab_decomposition: bool = True,
) -> dict[str, Any]:
    """Decode one Pauli error and verify syndrome clearing & residual closure R(s)*e in <S>."""
    n = code.n
    k = code.k
    syndrome = compute_syndrome_vector(code, err_x, err_z)
    dec = decoder.decode(syndrome)
    rec_x = dec["recovery_x"]
    rec_z = dec["recovery_z"]

    res_x = (err_x ^ rec_x).astype(np.uint8)
    res_z = (err_z ^ rec_z).astype(np.uint8)
    res_syn = compute_syndrome_vector(code, res_x, res_z)
    res_syn_zero = not bool(np.any(res_syn))

    # Logical effect: commutation of residual with logical X and logical Z
    logical_z_flips: list[int] = []
    logical_x_flips: list[int] = []
    if k > 0:
        for j in range(k):
            # Residual anticommutes with Z_L_j -> logical X_j error
            if symplectic_inner_product(code.lz_xz[j, :n], code.lz_xz[j, n:], res_x, res_z):
                logical_x_flips.append(j)
            # Residual anticommutes with X_L_j -> logical Z_j error
            if symplectic_inner_product(code.lx_xz[j, :n], code.lx_xz[j, n:], res_x, res_z):
                logical_z_flips.append(j)
    logical_error = bool(logical_x_flips or logical_z_flips)
    in_stab_group = bool(res_syn_zero and not logical_error)

    stab_coeffs: list[int] | None = None
    if include_stab_decomposition and in_stab_group:
        res_xz = np.concatenate([res_x, res_z])
        c_vec = gf2_solve_row_combination(code.H_xz, res_xz)
        if c_vec is None:
            raise QECStabilizerOracleError("Internal consistency error: zero-logical residual not in rowspan(H)")
        stab_coeffs = [int(v) for v in c_vec]

    out: dict[str, Any] = {
        "error_pauli": format_pauli_string(err_x, err_z),
        "error_weight": pauli_weight(err_x, err_z),
        "syndrome": [int(v) for v in syndrome],
        "recovery_pauli": dec["recovery_pauli"],
        "recovery_weight": dec["recovery_weight"],
        "residual_pauli": format_pauli_string(res_x, res_z),
        "residual_weight": pauli_weight(res_x, res_z),
        "residual_syndrome_zero": res_syn_zero,
        "logical_error": logical_error,
        "logical_x_flips": logical_x_flips,
        "logical_z_flips": logical_z_flips,
        "residual_in_stabilizer_group": in_stab_group,
        "decoder_method": dec["decoder_method"],
        "optimality_certified": dec["optimality_certified"],
    }
    if stab_coeffs is not None:
        out["stabilizer_coefficients"] = stab_coeffs
    if "z_recovery_matchings" in dec:
        out["x_detector_defects"] = dec["x_detector_defects"]
        out["z_detector_defects"] = dec["z_detector_defects"]
        out["z_recovery_matchings"] = dec["z_recovery_matchings"]
        out["x_recovery_matchings"] = dec["x_recovery_matchings"]
    return out


def decode_syndrome_and_errors(
    *,
    code_name: str | None = None,
    stabilizers: Sequence[str] | None = None,
    logical_x: Sequence[str] | None = None,
    logical_z: Sequence[str] | None = None,
    surface_distance: int | None = None,
    error: str | None = None,
    errors: Sequence[str] | None = None,
    exhaustive_weight: int | None = None,
    decoder: str = "auto",
) -> dict[str, Any]:
    """Extract syndromes, decode errors, and verify residual closure R(s)*e in <S>."""
    code = build_stabilizer_code_spec(
        code_name=code_name,
        stabilizers=stabilizers,
        logical_x=logical_x,
        logical_z=logical_z,
        surface_distance=surface_distance,
    )
    dec_mode = _req_str(decoder, "decoder").strip().lower()
    if dec_mode == "auto":
        dec_obj: GeneralMinWeightSyndromeDecoder | RotatedSurfaceCodeMWPMDecoder = (
            RotatedSurfaceCodeMWPMDecoder(code) if code.surface_meta is not None else GeneralMinWeightSyndromeDecoder(code)
        )
    elif dec_mode in ("mwpm", "surface_mwpm"):
        if code.surface_meta is None:
            raise QECStabilizerOracleError("MWPM decoder requires a rotated planar surface code", error_code="INVALID_DECODER")
        dec_obj = RotatedSurfaceCodeMWPMDecoder(code)
    elif dec_mode in ("bfs", "min_weight", "lookup"):
        dec_obj = GeneralMinWeightSyndromeDecoder(code)
    else:
        raise QECStabilizerOracleError(f"Unsupported decoder {decoder!r}; allowed: auto, mwpm, bfs", error_code="INVALID_DECODER")

    n = code.n
    if exhaustive_weight is not None:
        w_ex = _req_int(exhaustive_weight, "exhaustive_weight", 1, 2)
        total_expected = (3 * n) if w_ex == 1 else (math.comb(n, 2) * 9)
        if total_expected > 4000:
            raise QECStabilizerOracleError(
                f"Exhaustive weight-{w_ex} sweep on n={n} has {total_expected} errors, exceeding cap (4000)",
                error_code="SWEEP_CAP_EXCEEDED",
            )
        # Fast vectorized/loop exhaustive verification
        recovered = 0
        logical_errors = 0
        syndrome_failures = 0
        cases_recorded: list[dict[str, Any]] = []
        failed_examples: list[dict[str, Any]] = []
        distinct_syndromes: set[tuple[int, ...]] = set()

        # Record full per-case list for weight-1 sweeps (<= 75 cases); compact sample + 100% tally for weight-2 (2700 cases)
        record_all = (total_expected <= 100)

        if isinstance(dec_obj, RotatedSurfaceCodeMWPMDecoder) and not record_all:
            # Ultra-fast exact verification for large weight-2 surface-5 sweep (2700 errors)
            syn_q, log_q = _build_pauli_bitmask_tables(code)
            p_vecs = ((1, 0), (0, 1), (1, 1))
            num_x = dec_obj.num_x
            num_z = dec_obj.num_z
            for q1, q2 in itertools.combinations(range(n), 2):
                for p1 in range(3):
                    for p2 in range(3):
                        s_int = syn_q[q1][p1] ^ syn_q[q2][p2]
                        l_err_int = log_q[q1][p1] ^ log_q[q2][p2]
                        # Extract defects for X and Z sectors
                        dx = [i for i in range(num_x) if (s_int >> i) & 1]
                        dz = [i for i in range(num_z) if (s_int >> (num_x + i)) & 1]
                        rec_z, _, opt_z = dec_obj._solve_sector_mwpm(dx, dec_obj.gx_dist, dec_obj.gx_paths, num_x)
                        rec_x, _, opt_x = dec_obj._solve_sector_mwpm(dz, dec_obj.gz_dist, dec_obj.gz_paths, num_z)
                        # Compute syndrome and logical effect of recovery
                        s_rec = 0
                        l_rec = 0
                        for q in range(n):
                            rx = int(rec_x[q])
                            rz = int(rec_z[q])
                            if rx and not rz:
                                s_rec ^= syn_q[q][0]
                                l_rec ^= log_q[q][0]
                            elif rz and not rx:
                                s_rec ^= syn_q[q][1]
                                l_rec ^= log_q[q][1]
                            elif rx and rz:
                                s_rec ^= syn_q[q][2]
                                l_rec ^= log_q[q][2]
                        res_s = s_int ^ s_rec
                        res_l = l_err_int ^ l_rec
                        if res_s != 0:
                            syndrome_failures += 1
                        if res_s == 0 and res_l == 0:
                            recovered += 1
                        else:
                            logical_errors += 1
                            if len(failed_examples) < 10:
                                ex = np.zeros(n, dtype=np.uint8)
                                ez = np.zeros(n, dtype=np.uint8)
                                ex[q1], ez[q1] = p_vecs[p1]
                                ex[q2], ez[q2] = p_vecs[p2]
                                failed_examples.append(_evaluate_error_recovery(code, ex, ez, dec_obj, include_stab_decomposition=False))
                        if len(cases_recorded) < 16:
                            ex = np.zeros(n, dtype=np.uint8)
                            ez = np.zeros(n, dtype=np.uint8)
                            ex[q1], ez[q1] = p_vecs[p1]
                            ex[q2], ez[q2] = p_vecs[p2]
                            cases_recorded.append(_evaluate_error_recovery(code, ex, ez, dec_obj, include_stab_decomposition=True))
        else:
            p_vecs = ((1, 0), (0, 1), (1, 1))
            for comb in itertools.combinations(range(n), w_ex):
                for p_tuple in itertools.product(range(3), repeat=w_ex):
                    ex = np.zeros(n, dtype=np.uint8)
                    ez = np.zeros(n, dtype=np.uint8)
                    for idx_c, q in enumerate(comb):
                        ex[q], ez[q] = p_vecs[p_tuple[idx_c]]
                    ev = _evaluate_error_recovery(code, ex, ez, dec_obj, include_stab_decomposition=record_all)
                    distinct_syndromes.add(tuple(ev["syndrome"]))
                    if not ev["residual_syndrome_zero"]:
                        syndrome_failures += 1
                    if ev["residual_in_stabilizer_group"]:
                        recovered += 1
                    else:
                        logical_errors += 1
                        if len(failed_examples) < 10:
                            failed_examples.append(ev)
                    if record_all or len(cases_recorded) < 16:
                        cases_recorded.append(ev)

        return {
            "witness_type": "syndrome_decoding",
            "mode": "exhaustive_sweep",
            "code_name": code.name,
            "n": n,
            "r": code.r,
            "k": code.k,
            "stabilizers": code.stabilizer_strings,
            "logical_x": code.logical_x_strings,
            "logical_z": code.logical_z_strings,
            "surface_distance": code.surface_meta["distance"] if code.surface_meta else None,
            "exhaustive_weight": w_ex,
            "decoder_used": "surface_code_mwpm_bitmask_dp" if isinstance(dec_obj, RotatedSurfaceCodeMWPMDecoder) else "exact_min_weight_bfs_lookup",
            "exhaustive_summary": {
                "weight": w_ex,
                "total_errors": total_expected,
                "recovered_count": recovered,
                "logical_error_count": logical_errors,
                "syndrome_clear_failures": syndrome_failures,
                "recovery_rate": float(recovered) / float(total_expected),
                "all_recovered": bool(recovered == total_expected and logical_errors == 0 and syndrome_failures == 0),
                "distinct_syndromes_observed": len(distinct_syndromes) if distinct_syndromes else None,
                "all_cases_included": record_all,
            },
            "cases": cases_recorded,
            "failed_examples": failed_examples,
        }

    # Explicit single error or batch of errors
    err_list: list[str] = []
    if error is not None:
        err_list.append(_req_str(error, "error"))
    if errors is not None:
        if not isinstance(errors, list) or len(errors) == 0:
            raise QECStabilizerOracleError("Parameter 'errors' must be a non-empty list of Pauli strings")
        if len(errors) > MAX_EXPLICIT_ERRORS_BATCH:
            raise QECStabilizerOracleError(f"Batch exceeds cap ({MAX_EXPLICIT_ERRORS_BATCH})")
        err_list.extend(errors)
    if not err_list:
        raise QECStabilizerOracleError("Must provide 'error', 'errors', or 'exhaustive_weight'")

    cases: list[dict[str, Any]] = []
    recovered = 0
    logical_errors = 0
    for raw_e in err_list:
        ex, ez, _ = parse_pauli_string(raw_e, expected_n=n, allow_sign=True)
        ev = _evaluate_error_recovery(code, ex, ez, dec_obj, include_stab_decomposition=True)
        cases.append(ev)
        if ev["residual_in_stabilizer_group"]:
            recovered += 1
        else:
            logical_errors += 1

    return {
        "witness_type": "syndrome_decoding",
        "mode": "explicit_errors",
        "code_name": code.name,
        "n": n,
        "r": code.r,
        "k": code.k,
        "stabilizers": code.stabilizer_strings,
        "logical_x": code.logical_x_strings,
        "logical_z": code.logical_z_strings,
        "surface_distance": code.surface_meta["distance"] if code.surface_meta else None,
        "decoder_used": "surface_code_mwpm_bitmask_dp" if isinstance(dec_obj, RotatedSurfaceCodeMWPMDecoder) else "exact_min_weight_bfs_lookup",
        "total_errors": len(cases),
        "recovered_count": recovered,
        "logical_error_count": logical_errors,
        "all_recovered": bool(recovered == len(cases) and logical_errors == 0),
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Subsystem 4: Knill-Laflamme Algebraic Condition Verifier (Exact, n <= 7)
# ---------------------------------------------------------------------------

_PAULI_2X2: dict[tuple[int, int], np.ndarray] = {
    (0, 0): np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
}


def build_pauli_dense_matrix(x_vec: np.ndarray, z_vec: np.ndarray, r_bit: int = 0) -> np.ndarray:
    """Construct exact 2^n x 2^n dense complex128 matrix for a Pauli operator (n <= 7)."""
    n = len(x_vec)
    if n > MAX_QUBITS_KNILL_LAFLAMME:
        raise QECStabilizerOracleError(
            f"Dense Pauli matrix requires n <= {MAX_QUBITS_KNILL_LAFLAMME}, got {n}",
            error_code="KNILL_LAFLAMME_CAP_EXCEEDED",
        )
    mat = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for q in range(n):
        mat = np.kron(mat, _PAULI_2X2[(int(x_vec[q]) & 1, int(z_vec[q]) & 1)])
    if int(r_bit) & 1:
        mat = -mat
    return mat


def construct_logical_code_basis(code: StabilizerCodeSpec) -> dict[str, Any]:
    """Explicitly construct code-space projector Pi = (1/2^r) prod(I + g_i) and orthonormal
    logical basis {|b>_L} for b in {0, 1}^k (n <= 7).
    """
    n, r, k = code.n, code.r, code.k
    if n > MAX_QUBITS_KNILL_LAFLAMME:
        raise QECStabilizerOracleError(
            f"Knill-Laflamme exact basis construction requires n <= {MAX_QUBITS_KNILL_LAFLAMME}, got {n}",
            error_code="KNILL_LAFLAMME_CAP_EXCEEDED",
        )
    if k == 0:
        raise QECStabilizerOracleError("Knill-Laflamme verification requires k >= 1 logical qubits")

    dim = 1 << n
    eye = np.eye(dim, dtype=np.complex128)
    stab_mats = [build_pauli_dense_matrix(code.H_xz[i, :n], code.H_xz[i, n:], int(code.H_r[i])) for i in range(r)]
    lx_mats = [build_pauli_dense_matrix(code.lx_xz[j, :n], code.lx_xz[j, n:], int(code.lx_r[j])) for j in range(k)]
    lz_mats = [build_pauli_dense_matrix(code.lz_xz[j, :n], code.lz_xz[j, n:], int(code.lz_r[j])) for j in range(k)]

    # Code-space projector Pi = prod_{i=0}^{r-1} (I + g_i) / 2
    Pi = eye.copy()
    for g_mat in stab_mats:
        Pi = Pi @ (0.5 * (eye + g_mat))

    proj_herm_err = float(np.linalg.norm(Pi - Pi.conj().T))
    proj_idem_err = float(np.linalg.norm(Pi @ Pi - Pi))
    proj_trace = float(np.trace(Pi).real)
    expected_code_dim = 1 << k
    if abs(proj_trace - expected_code_dim) > 1e-9:
        raise QECStabilizerOracleError(f"Code projector trace {proj_trace} != 2^k={expected_code_dim}")

    # Project onto |0...0>_L (simultaneous +1 eigenstate of all stabilizers AND all Z_L_j)
    Pi0 = Pi.copy()
    for lz_mat in lz_mats:
        Pi0 = Pi0 @ (0.5 * (eye + lz_mat))
    pi0_trace = float(np.trace(Pi0).real)
    if abs(pi0_trace - 1.0) > 1e-9:
        raise QECStabilizerOracleError(f"Logical |0>_L projector trace {pi0_trace} != 1.0")

    # Extract highest-norm column of rank-1 projector Pi0 and normalize with canonical deterministic phase
    col_norms = np.linalg.norm(Pi0, axis=0)
    best_col = int(np.argmax(col_norms))
    ket0 = Pi0[:, best_col].copy()
    ket0 /= np.linalg.norm(ket0)
    # Deterministic global phase: first entry with |amp| > 1e-10 made real positive
    for amp in ket0:
        if abs(amp) > 1e-10:
            ket0 *= np.conj(amp) / abs(amp)
            break

    # Generate all 2^k logical basis states |b>_L = (prod_{j: b_j=1} X_L_j) |0...0>_L
    basis_states = np.zeros((expected_code_dim, dim), dtype=np.complex128)
    basis_labels: list[str] = []
    for idx_b in range(expected_code_dim):
        bits = [(idx_b >> (k - 1 - j)) & 1 for j in range(k)]
        psi_b = ket0.copy()
        for j, bit in enumerate(bits):
            if bit:
                psi_b = lx_mats[j] @ psi_b
        basis_states[idx_b] = psi_b
        basis_labels.append("".join(str(b) for b in bits))

    # Independent verification of constructed logical basis
    gram_basis = basis_states.conj() @ basis_states.T
    ortho_err = float(np.max(np.abs(gram_basis - np.eye(expected_code_dim))))

    max_stab_err = 0.0
    for g_mat in stab_mats:
        for idx_b in range(expected_code_dim):
            max_stab_err = max(max_stab_err, float(np.linalg.norm(g_mat @ basis_states[idx_b] - basis_states[idx_b])))

    max_lz_err = 0.0
    for idx_b in range(expected_code_dim):
        bits = [(idx_b >> (k - 1 - j)) & 1 for j in range(k)]
        for j, bit in enumerate(bits):
            sign = -1.0 if bit else 1.0
            max_lz_err = max(max_lz_err, float(np.linalg.norm(lz_mats[j] @ basis_states[idx_b] - sign * basis_states[idx_b])))

    Pi_recon = basis_states.T @ basis_states.conj()
    recon_err = float(np.linalg.norm(Pi_recon - Pi))

    return {
        "Pi": Pi,
        "basis_states": basis_states,
        "basis_labels": basis_labels,
        "code_dim": expected_code_dim,
        "projector_hermitian_error": proj_herm_err,
        "projector_idempotent_error": proj_idem_err,
        "projector_trace": proj_trace,
        "basis_orthonormality_error": ortho_err,
        "basis_stabilizer_eigenstate_error": max_stab_err,
        "basis_logical_z_eigenstate_error": max_lz_err,
        "projector_reconstruction_error": recon_err,
    }


def _generate_pauli_error_strings_up_to_weight(n: int, max_weight: int, *, include_identity: bool = True) -> list[str]:
    out: list[str] = []
    if include_identity:
        out.append("I" * n)
    p_chars = ("X", "Y", "Z")
    for w in range(1, max_weight + 1):
        for comb in itertools.combinations(range(n), w):
            for p_tuple in itertools.product(p_chars, repeat=w):
                arr = ["I"] * n
                for idx_c, q in enumerate(comb):
                    arr[q] = p_tuple[idx_c]
                out.append("".join(arr))
                if len(out) > MAX_KL_ERRORS:
                    raise QECStabilizerOracleError(
                        f"Generated error set exceeds Knill-Laflamme cap ({MAX_KL_ERRORS}); pass explicit 'error_strings'",
                        error_code="KL_ERROR_SET_CAP_EXCEEDED",
                    )
    return out


def verify_knill_laflamme(
    *,
    code_name: str | None = None,
    stabilizers: Sequence[str] | None = None,
    logical_x: Sequence[str] | None = None,
    logical_z: Sequence[str] | None = None,
    error_strings: Sequence[str] | None = None,
    max_error_weight: int = 1,
    include_identity: bool = True,
) -> dict[str, Any]:
    """Verify exact Knill-Laflamme condition <i_L | E_a^dag E_b | j_L> = C_{ab} delta_{ij} (n <= 7)."""
    code = build_stabilizer_code_spec(
        code_name=code_name,
        stabilizers=stabilizers,
        logical_x=logical_x,
        logical_z=logical_z,
    )
    n, k = code.n, code.k
    if n > MAX_QUBITS_KNILL_LAFLAMME:
        raise QECStabilizerOracleError(
            f"Knill-Laflamme dense verification requires n <= {MAX_QUBITS_KNILL_LAFLAMME}, got {n}",
            error_code="KNILL_LAFLAMME_CAP_EXCEEDED",
        )
    inc_id = _req_bool(include_identity, "include_identity")

    if error_strings is not None:
        if not isinstance(error_strings, list) or len(error_strings) == 0:
            raise QECStabilizerOracleError("'error_strings' must be a non-empty list of Pauli strings")
        if len(error_strings) > MAX_KL_ERRORS:
            raise QECStabilizerOracleError(f"'error_strings' count ({len(error_strings)}) exceeds cap ({MAX_KL_ERRORS})")
        err_strs = [str(s) for s in error_strings]
    else:
        mw = _req_int(max_error_weight, "max_error_weight", 0, 2)
        err_strs = _generate_pauli_error_strings_up_to_weight(n, mw, include_identity=inc_id)

    parsed_errors: list[tuple[np.ndarray, np.ndarray, int, str]] = []
    for raw_e in err_strs:
        ex, ez, er = parse_pauli_string(raw_e, expected_n=n, allow_sign=True)
        parsed_errors.append((ex, ez, er, format_pauli_string(ex, ez, er if er else None, include_plus=False)))

    basis_info = construct_logical_code_basis(code)
    basis_states = basis_info["basis_states"]  # shape (code_dim, 2^n)
    code_dim = int(basis_info["code_dim"])
    M = len(parsed_errors)
    dim = 1 << n

    # Compute V[a, i, :] = E_a |i_L> for all a in 0..M-1, i in 0..code_dim-1
    V = np.zeros((M, code_dim, dim), dtype=np.complex128)
    for a, (ex, ez, er, _) in enumerate(parsed_errors):
        for i in range(code_dim):
            V[a, i] = apply_pauli_to_statevector(basis_states[i], ex, ez, er)

    # Exact KL tensor T[a, b, i, j] = <i_L | E_a^dag E_b | j_L> = vdot(V[a, i], V[b, j])
    T = np.einsum("ain,bjn->abij", V.conj(), V)

    # Optimal scalar estimate C[a, b] = (1 / code_dim) * Tr_ij(T[a, b])
    C = np.einsum("abii->ab", T) / float(code_dim)
    eye_k = np.eye(code_dim, dtype=np.complex128)
    R = T - C[:, :, None, None] * eye_k[None, None, :, :]

    abs_R = np.abs(R)
    max_kl_res = float(np.max(abs_R))
    kl_satisfied = bool(max_kl_res < 1e-12)

    # Check Hermitian & PSD properties of C
    c_herm_err = float(np.max(np.abs(C - C.conj().T)))
    c_eigs = np.linalg.eigvalsh(0.5 * (C + C.conj().T))
    c_min_eig = float(np.min(c_eigs))
    c_max_eig = float(np.max(c_eigs))
    c_is_psd = bool(c_herm_err < 1e-12 and c_min_eig >= -1e-11)
    c_is_identity = bool(float(np.max(np.abs(C - np.eye(M, dtype=np.complex128)))) < 1e-12)

    # Error-detection condition: Pi E_b Pi = c_b Pi (rows where E_a = I)
    id_str = "I" * n
    id_indices = [idx for idx, item in enumerate(parsed_errors) if item[3] == id_str]
    detection_res: float | None = None
    detection_ok: bool | None = None
    if id_indices:
        a0 = id_indices[0]
        detection_res = float(np.max(abs_R[a0, :, :, :]))
        detection_ok = bool(detection_res < 1e-12)

    # Identify worst violation pair when KL fails (exact witness of failure!)
    violation: dict[str, Any] | None = None
    if not kl_satisfied:
        flat_idx = int(np.argmax(abs_R))
        wa, wb, wi, wj = np.unravel_index(flat_idx, abs_R.shape)
        wa_i, wb_i = int(wa), int(wb)
        mat_ab = T[wa_i, wb_i]
        violation = {
            "error_a_index": wa_i,
            "error_b_index": wb_i,
            "error_a": parsed_errors[wa_i][3],
            "error_b": parsed_errors[wb_i][3],
            "worst_entry_ij": [int(wi), int(wj)],
            "max_pair_residual": float(np.max(abs_R[wa_i, wb_i])),
            "c_ab_real": float(C[wa_i, wb_i].real),
            "c_ab_imag": float(C[wa_i, wb_i].imag),
            "matrix_real": [[float(mat_ab[r_i, c_i].real) for c_i in range(code_dim)] for r_i in range(code_dim)],
            "matrix_imag": [[float(mat_ab[r_i, c_i].imag) for c_i in range(code_dim)] for r_i in range(code_dim)],
        }

    return {
        "witness_type": "knill_laflamme",
        "code_name": code.name,
        "n": n,
        "r": code.r,
        "k": k,
        "code_dim": code_dim,
        "stabilizers": code.stabilizer_strings,
        "logical_x": code.logical_x_strings,
        "logical_z": code.logical_z_strings,
        "error_set_size": M,
        "error_strings": [item[3] for item in parsed_errors],
        "pairs_checked": M * M,
        "basis_verification": {
            "basis_labels": basis_info["basis_labels"],
            "projector_hermitian_error": basis_info["projector_hermitian_error"],
            "projector_idempotent_error": basis_info["projector_idempotent_error"],
            "projector_trace": basis_info["projector_trace"],
            "basis_orthonormality_error": basis_info["basis_orthonormality_error"],
            "basis_stabilizer_eigenstate_error": basis_info["basis_stabilizer_eigenstate_error"],
            "basis_logical_z_eigenstate_error": basis_info["basis_logical_z_eigenstate_error"],
            "projector_reconstruction_error": basis_info["projector_reconstruction_error"],
        },
        "max_kl_residual": max_kl_res,
        "kl_satisfied": kl_satisfied,
        "c_matrix_hermitian_error": c_herm_err,
        "c_matrix_min_eigenvalue": c_min_eig,
        "c_matrix_max_eigenvalue": c_max_eig,
        "c_matrix_is_psd": c_is_psd,
        "c_matrix_is_identity": c_is_identity,
        "error_detection_residual": detection_res,
        "error_detection_satisfied": detection_ok,
        "violation_witness": violation,
    }


# ---------------------------------------------------------------------------
# Subsystem 5: Independent Machine-Checked Witness Verifier
#              (`verify_qec_stabilizer_witness`)
# ---------------------------------------------------------------------------


def verify_qec_stabilizer_witness(witness: Any) -> dict[str, Any]:
    """Independently machine-check a QEC oracle witness/certificate for BOTH
    cryptographic SHA-256 integrity AND deep mathematical validity.

    Rejects tampered SHA-256 digests AND re-signed semantically forged witnesses.
    """
    if not isinstance(witness, Mapping):
        return {
            "ok": False,
            "valid": False,
            "sha256_valid": False,
            "semantic_valid": False,
            "witness_type": None,
            "checks": {},
            "failures": ["Witness must be a JSON object/dict"],
        }

    checks: dict[str, bool] = {}
    failures: list[str] = []

    # 1. Verify canonical SHA-256 digest (constant-time comparison)
    claimed_sha = witness.get("witness_sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        checks["sha256_present"] = False
        checks["sha256_matches"] = False
        failures.append("Missing or malformed 'witness_sha256' (expected 64-hex SHA-256)")
        sha_ok = False
        recomputed_sha = ""
    else:
        checks["sha256_present"] = True
        unsigned = {k: v for k, v in witness.items() if k != "witness_sha256"}
        try:
            recomputed_sha = _sha256_canonical(unsigned)
            sha_ok = hmac.compare_digest(claimed_sha.lower(), recomputed_sha.lower())
        except Exception as exc:
            recomputed_sha = ""
            sha_ok = False
            failures.append(f"Failed canonical serialization for SHA-256 check: {exc}")
        checks["sha256_matches"] = sha_ok
        if not sha_ok:
            failures.append("SHA-256 digest mismatch (witness was tampered with)")

    wtype = witness.get("witness_type")
    if not isinstance(wtype, str):
        failures.append("Missing required string field 'witness_type'")
        return {
            "ok": True,
            "valid": False,
            "sha256_valid": sha_ok,
            "semantic_valid": False,
            "witness_type": None,
            "checks": checks,
            "failures": failures,
            "recomputed_sha256": recomputed_sha,
        }

    # 2. Deep independent mathematical re-verification by witness_type
    try:
        if wtype == "tableau_simulation":
            _verify_tableau_witness_semantics(witness, checks, failures)
        elif wtype == "stabilizer_code":
            _verify_code_witness_semantics(witness, checks, failures)
        elif wtype == "syndrome_decoding":
            _verify_decoding_witness_semantics(witness, checks, failures)
        elif wtype == "knill_laflamme":
            _verify_kl_witness_semantics(witness, checks, failures)
        else:
            checks["known_witness_type"] = False
            failures.append(f"Unknown witness_type: {wtype!r}")
    except Exception as exc:
        checks["semantic_exception_free"] = False
        failures.append(f"Semantic verification error: {exc}")

    semantic_ok = (len(failures) == 0 if sha_ok else all(v for k, v in checks.items() if not k.startswith("sha256")))
    # Recompute exact semantic validity independently of sha256
    semantic_checks = {k: v for k, v in checks.items() if not k.startswith("sha256")}
    semantic_ok = bool(semantic_checks) and all(semantic_checks.values()) and not any(
        "SHA-256" not in f and "witness_sha256" not in f for f in failures
    )
    valid = bool(sha_ok and semantic_ok and len(failures) == 0)

    return {
        "ok": True,
        "valid": valid,
        "sha256_valid": sha_ok,
        "semantic_valid": semantic_ok,
        "witness_type": wtype,
        "checks": checks,
        "failures": failures,
        "recomputed_sha256": recomputed_sha,
    }


def _verify_tableau_witness_semantics(w: Mapping[str, Any], checks: dict[str, bool], failures: list[str]) -> None:
    n = _req_int(w.get("n_qubits"), "n_qubits", 1, MAX_QUBITS_TABLEAU)
    destabs = w.get("final_destabilizers")
    stabs = w.get("final_stabilizers")
    if not isinstance(destabs, list) or not isinstance(stabs, list) or len(destabs) != n or len(stabs) != n:
        checks["tableau_row_counts"] = False
        failures.append("Tableau destabilizer/stabilizer row count mismatch")
        return
    checks["tableau_row_counts"] = True

    x = np.zeros((2 * n, n), dtype=np.uint8)
    z = np.zeros((2 * n, n), dtype=np.uint8)
    r = np.zeros(2 * n, dtype=np.uint8)
    for i in range(n):
        xd, zd, rd = parse_pauli_string(destabs[i], expected_n=n, allow_sign=True)
        xs, zs, rs = parse_pauli_string(stabs[i], expected_n=n, allow_sign=True)
        x[i], z[i], r[i] = xd, zd, rd
        x[n + i], z[n + i], r[n + i] = xs, zs, rs

    tab = StabilizerTableau.from_rows(x, z, r)
    inv = tab.check_symplectic_invariants()
    checks["symplectic_stabilizer_commutativity"] = inv["stabilizer_commutativity_ok"]
    checks["symplectic_destabilizer_commutativity"] = inv["destabilizer_commutativity_ok"]
    checks["symplectic_duality_I_n"] = inv["destabilizer_stabilizer_duality_ok"]
    if not inv["all_symplectic_invariants_ok"]:
        failures.append("Final tableau violates symplectic invariants (S Omega S^T=0, D Omega S^T=I_n, D Omega D^T=0)")

    claimed_final_inv = w.get("final_symplectic_invariants")
    if isinstance(claimed_final_inv, Mapping):
        inv_match = (bool(claimed_final_inv.get("all_symplectic_invariants_ok")) == inv["all_symplectic_invariants_ok"])
        checks["claimed_symplectic_invariants_consistent"] = inv_match
        if not inv_match:
            failures.append("Claimed final_symplectic_invariants disagrees with independently computed symplectic check")

    # Verify tableau_matrix parity if present
    if "tableau_matrix" in w and w["tableau_matrix"] is not None:
        claimed_mat = np.asarray(w["tableau_matrix"], dtype=np.uint8)
        expected_mat = tab.tableau_matrix()
        mat_ok = bool(claimed_mat.shape == expected_mat.shape and np.array_equal(claimed_mat, expected_mat))
        checks["tableau_matrix_matches_strings"] = mat_ok
        if not mat_ok:
            failures.append("tableau_matrix does not match parsed final_destabilizers/final_stabilizers")

    # Independent replay of replay_circuit against BOTH tableau AND dense statevector (for n <= 8)!
    if w.get("replay_circuit_included") and isinstance(w.get("replay_circuit"), list):
        replay = [_normalize_gate_spec(g, n) for g in w["replay_circuit"]]
        rtab = StabilizerTableau(n)
        for g in replay:
            _apply_gate_to_tableau(rtab, g)
        # Replayed stabilizer strings must match claimed final stabilizers (and destabilizers)
        replay_ok = (rtab.stabilizer_strings() == list(stabs) and rtab.destabilizer_strings() == list(destabs))
        checks["circuit_tableau_replay_matches"] = replay_ok
        if not replay_ok:
            failures.append("Independent tableau replay of circuit disagrees with claimed final tableau")

        if n <= MAX_QUBITS_STATEVECTOR:
            rsv = DenseStatevectorSimulator(n)
            for g in replay:
                _apply_gate_to_statevector(rsv, g, forced_outcome=g.get("forced_outcome"))
            max_err = 0.0
            for i in range(n):
                ev, eres = pauli_expectation_on_state(rsv.psi, x[n + i], z[n + i], int(r[n + i]))
                max_err = max(max_err, float(abs(ev - 1.0)), float(eres))
            sv_ok = bool(max_err < 1e-12)
            checks["dense_statevector_replay_stabilizers_plus_one"] = sv_ok
            if not sv_ok:
                failures.append(f"Dense statevector replay stabilizer error {max_err:.3e} >= 1e-12")


def _verify_code_witness_semantics(w: Mapping[str, Any], checks: dict[str, bool], failures: list[str]) -> None:
    stabs = w.get("stabilizers")
    lx = w.get("logical_x")
    lz = w.get("logical_z")
    if not isinstance(stabs, list) or not isinstance(lx, list) or not isinstance(lz, list):
        checks["code_fields_present"] = False
        failures.append("Missing stabilizers/logical_x/logical_z lists")
        return
    checks["code_fields_present"] = True

    code = build_stabilizer_code_spec(
        code_name=str(w.get("code_name", "verified_code")),
        stabilizers=stabs,
        logical_x=lx,
        logical_z=lz,
    )
    if w.get("surface_distance") is not None:
        d_s = int(w["surface_distance"])
        sdef = build_rotated_surface_code_definition(d_s)
        if sdef["stabilizers"] == list(stabs):
            code.surface_meta = sdef["surface_meta"]

    params_ok = (w.get("n") == code.n and w.get("r") == code.r and w.get("k") == code.k and w.get("f2_rank") == code.r)
    checks["n_r_k_f2_rank_exact"] = params_ok
    if not params_ok:
        failures.append(f"Claimed (n,r,k)=({w.get('n')},{w.get('r')},{w.get('k')}) != verified ({code.n},{code.r},{code.k})")

    # Verify distance witness & exact distance
    claimed_d = w.get("d")
    if code.k > 0 and claimed_d is not None:
        d_int = _req_int(claimed_d, "d", 1, code.n)
        dist_proof = w.get("distance_proof") or {}
        wit_str = dist_proof.get("min_weight_logical_witness")
        if isinstance(wit_str, str):
            wx, wz, _ = parse_pauli_string(wit_str, expected_n=code.n, allow_sign=True)
            w_wt = pauli_weight(wx, wz)
            w_syn_zero = not bool(np.any(compute_syndrome_vector(code, wx, wz)))
            w_nontrivial = any(
                symplectic_inner_product(code.lx_xz[j, :code.n], code.lx_xz[j, code.n:], wx, wz)
                or symplectic_inner_product(code.lz_xz[j, :code.n], code.lz_xz[j, code.n:], wx, wz)
                for j in range(code.k)
            )
            wit_ok = bool(w_wt == d_int and w_syn_zero and w_nontrivial)
            checks["min_weight_logical_witness_valid"] = wit_ok
            if not wit_ok:
                failures.append(f"Claimed min-weight logical witness {wit_str!r} is invalid for distance {d_int}")
        # Independent exact distance verification
        recomputed_dist = compute_exact_code_distance(code)
        if recomputed_dist.get("exact"):
            d_exact_ok = (recomputed_dist["distance"] == d_int)
            checks["exact_distance_verified"] = d_exact_ok
            if not d_exact_ok:
                failures.append(f"Claimed distance {d_int} != exact verified distance {recomputed_dist['distance']}")

        # Verify Quantum Singleton & Hamming bounds
        s_lhs = code.n - code.k
        s_rhs = 2 * (d_int - 1)
        s_ok = (s_lhs >= s_rhs)
        claimed_bounds = w.get("bounds") or {}
        qs = claimed_bounds.get("quantum_singleton_bound") or {}
        qs_match = (qs.get("lhs") == s_lhs and qs.get("rhs") == s_rhs and qs.get("holds") == s_ok)
        checks["quantum_singleton_bound_verified"] = bool(s_ok and qs_match)
        if not checks["quantum_singleton_bound_verified"]:
            failures.append("Quantum Singleton bound mismatch or violation")

        t_corr = (d_int - 1) // 2
        h_lhs = sum(math.comb(code.n, j) * (3 ** j) for j in range(t_corr + 1))
        h_rhs = 1 << (code.n - code.k)
        qh = claimed_bounds.get("quantum_hamming_bound") or {}
        qh_match = (qh.get("lhs") == h_lhs and qh.get("rhs") == h_rhs and qh.get("holds") == (h_lhs <= h_rhs))
        checks["quantum_hamming_bound_verified"] = bool(qh_match)
        if not qh_match:
            failures.append("Quantum Hamming bound calculation mismatch")


def _verify_decoding_witness_semantics(w: Mapping[str, Any], checks: dict[str, bool], failures: list[str]) -> None:
    stabs = w.get("stabilizers")
    lx = w.get("logical_x")
    lz = w.get("logical_z")
    cases = w.get("cases")
    if not isinstance(stabs, list) or not isinstance(lx, list) or not isinstance(lz, list) or not isinstance(cases, list):
        checks["decoding_fields_present"] = False
        failures.append("Missing required fields in decoding witness")
        return
    checks["decoding_fields_present"] = True

    code = build_stabilizer_code_spec(
        code_name=str(w.get("code_name", "decoded_code")),
        stabilizers=stabs,
        logical_x=lx,
        logical_z=lz,
    )
    n, k = code.n, code.k

    all_cases_valid = True
    for idx, c in enumerate(cases):
        ex, ez, _ = parse_pauli_string(c["error_pauli"], expected_n=n, allow_sign=True)
        rx, rz, _ = parse_pauli_string(c["recovery_pauli"], expected_n=n, allow_sign=True)
        syn = compute_syndrome_vector(code, ex, ez)
        if [int(v) for v in syn] != list(c["syndrome"]):
            all_cases_valid = False
            failures.append(f"Case {idx}: claimed syndrome disagrees with S Omega e^T (mod 2)")
            break
        res_x = (ex ^ rx).astype(np.uint8)
        res_z = (ez ^ rz).astype(np.uint8)
        res_syn_zero = not bool(np.any(compute_syndrome_vector(code, res_x, res_z)))
        if res_syn_zero != bool(c["residual_syndrome_zero"]):
            all_cases_valid = False
            failures.append(f"Case {idx}: claimed residual_syndrome_zero disagrees with verification")
            break
        l_err = any(
            symplectic_inner_product(code.lx_xz[j, :n], code.lx_xz[j, n:], res_x, res_z)
            or symplectic_inner_product(code.lz_xz[j, :n], code.lz_xz[j, n:], res_x, res_z)
            for j in range(k)
        )
        in_stab = bool(res_syn_zero and not l_err)
        if l_err != bool(c["logical_error"]) or in_stab != bool(c["residual_in_stabilizer_group"]):
            all_cases_valid = False
            failures.append(f"Case {idx}: claimed logical_error/stabilizer closure disagrees with exact verification")
            break
        if "stabilizer_coefficients" in c and c["stabilizer_coefficients"] is not None:
            coeffs = np.asarray(c["stabilizer_coefficients"], dtype=np.uint8)
            if len(coeffs) != code.r:
                all_cases_valid = False
                failures.append(f"Case {idx}: stabilizer_coefficients length mismatch")
                break
            reconstructed = ((coeffs.astype(np.int64) @ code.H_xz.astype(np.int64)) & 1).astype(np.uint8)
            res_xz = np.concatenate([res_x, res_z])
            if not np.array_equal(reconstructed, res_xz):
                all_cases_valid = False
                failures.append(f"Case {idx}: stabilizer_coefficients do not multiply to residual R(s)*e")
                break
    checks["all_recorded_cases_verified"] = all_cases_valid

    if w.get("mode") == "exhaustive_sweep":
        summ = w.get("exhaustive_summary") or {}
        w_ex = int(summ.get("weight", 0))
        expected_total = (3 * n) if w_ex == 1 else (math.comb(n, 2) * 9 if w_ex == 2 else -1)
        tot_ok = (summ.get("total_errors") == expected_total)
        checks["exhaustive_total_count_exact"] = tot_ok
        if not tot_ok:
            failures.append(f"Exhaustive weight-{w_ex} total_errors {summ.get('total_errors')} != {expected_total}")
        rec_claimed = summ.get("recovered_count")
        log_claimed = summ.get("logical_error_count")
        syn_fail_claimed = summ.get("syndrome_clear_failures", 0)
        tally_consistent = (
            isinstance(rec_claimed, int)
            and isinstance(log_claimed, int)
            and rec_claimed >= 0
            and log_claimed >= 0
            and (rec_claimed + log_claimed == expected_total)
            and (bool(summ.get("all_recovered")) == (rec_claimed == expected_total and log_claimed == 0 and syn_fail_claimed == 0))
            and (not bool(summ.get("all_recovered")) or all(c["residual_in_stabilizer_group"] for c in cases))
        )
        checks["exhaustive_tally_consistent"] = tally_consistent
        if not tally_consistent:
            failures.append("Exhaustive summary tallies are internally inconsistent with total_errors or recorded cases")
        if summ.get("all_cases_included"):
            seen_errors = {c["error_pauli"] for c in cases}
            distinct_ok = (len(seen_errors) == expected_total)
            checks["exhaustive_distinct_errors_complete"] = distinct_ok
            if not distinct_ok:
                failures.append(f"Expected {expected_total} distinct error strings, found {len(seen_errors)}")
            rec_cnt = sum(1 for c in cases if c["residual_in_stabilizer_group"])
            cnt_ok = (rec_cnt == summ.get("recovered_count"))
            checks["exhaustive_recovered_count_matches"] = cnt_ok
            if not cnt_ok:
                failures.append(f"Claimed recovered_count {summ.get('recovered_count')} != observed {rec_cnt}")


def _verify_kl_witness_semantics(w: Mapping[str, Any], checks: dict[str, bool], failures: list[str]) -> None:
    stabs = w.get("stabilizers")
    lx = w.get("logical_x")
    lz = w.get("logical_z")
    err_strs = w.get("error_strings")
    if not isinstance(stabs, list) or not isinstance(lx, list) or not isinstance(lz, list) or not isinstance(err_strs, list):
        checks["kl_fields_present"] = False
        failures.append("Missing required fields in Knill-Laflamme witness")
        return
    checks["kl_fields_present"] = True

    recomputed = verify_knill_laflamme(
        code_name=str(w.get("code_name", "kl_verified_code")),
        stabilizers=stabs,
        logical_x=lx,
        logical_z=lz,
        error_strings=err_strs,
    )
    res_diff = abs(float(w.get("max_kl_residual", -1.0)) - float(recomputed["max_kl_residual"]))
    res_ok = bool(res_diff < 1e-10)
    sat_ok = (bool(w.get("kl_satisfied")) == bool(recomputed["kl_satisfied"]))
    psd_ok = (bool(w.get("c_matrix_is_psd")) == bool(recomputed["c_matrix_is_psd"]))
    checks["kl_residual_matches_independent_recompute"] = res_ok
    checks["kl_satisfied_flag_matches"] = sat_ok
    checks["kl_c_matrix_psd_matches"] = psd_ok
    if not (res_ok and sat_ok and psd_ok):
        failures.append(
            f"Knill-Laflamme recomputation mismatch: claimed residual={w.get('max_kl_residual')}, "
            f"verified={recomputed['max_kl_residual']}, claimed_sat={w.get('kl_satisfied')}, verified_sat={recomputed['kl_satisfied']}"
        )


# ---------------------------------------------------------------------------
# Action Router & Fuzzer-Hardened Dispatcher
# ---------------------------------------------------------------------------


def _execute_action(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action == "simulate_clifford_tableau":
        res = simulate_clifford_tableau(
            n_qubits=params.get("n_qubits"),
            gates=params.get("gates"),
            preset=params.get("preset"),
            num_gates=params.get("num_gates", 50),
            seed=params.get("seed", DEFAULT_SEED),
            logical_input=params.get("logical_input", "0"),
            cross_check_statevector=params.get("cross_check_statevector"),
            include_tableau_matrix=params.get("include_tableau_matrix", True),
        )
        return _ok_response(action, res)

    if action == "verify_stabilizer_code":
        res = verify_stabilizer_code(
            code_name=params.get("code_name"),
            stabilizers=params.get("stabilizers"),
            logical_x=params.get("logical_x"),
            logical_z=params.get("logical_z"),
            surface_distance=params.get("surface_distance"),
            allow_dependent=params.get("allow_dependent", False),
        )
        return _ok_response(action, res)

    if action == "decode_syndrome_and_errors":
        res = decode_syndrome_and_errors(
            code_name=params.get("code_name"),
            stabilizers=params.get("stabilizers"),
            logical_x=params.get("logical_x"),
            logical_z=params.get("logical_z"),
            surface_distance=params.get("surface_distance"),
            error=params.get("error"),
            errors=params.get("errors"),
            exhaustive_weight=params.get("exhaustive_weight"),
            decoder=params.get("decoder", "auto"),
        )
        return _ok_response(action, res)

    if action == "verify_knill_laflamme":
        res = verify_knill_laflamme(
            code_name=params.get("code_name"),
            stabilizers=params.get("stabilizers"),
            logical_x=params.get("logical_x"),
            logical_z=params.get("logical_z"),
            error_strings=params.get("error_strings"),
            max_error_weight=params.get("max_error_weight", 1),
            include_identity=params.get("include_identity", True),
        )
        return _ok_response(action, res)

    if action == "verify_witness":
        witness_obj = params.get("witness", params.get("certificate"))
        if witness_obj is None:
            raise QECStabilizerOracleError("Missing required parameter 'witness'", error_code="MISSING_WITNESS")
        verdict = verify_qec_stabilizer_witness(witness_obj)
        return _ok_response(action, verdict)

    if action == "certify_qec_stabilizer_suite":
        sd = _req_int(params.get("seed", DEFAULT_SEED), "seed", 0, 2**32 - 1)
        cert = certify_qec_stabilizer_surface_code_oracle(out_path=None, seed=sd)
        return _ok_response(action, {
            "witness_type": "certification_suite",
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "checks": cert["payload"]["checks"],
            "summary": cert["payload"]["summary"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
        })

    raise QECStabilizerOracleError(
        f"Unknown action {action!r}; valid actions: {list(SUPPORTED_ACTIONS)}",
        error_code="UNKNOWN_ACTION",
    )


def _unpack_params_from_envelope(envelope: Mapping[str, Any]) -> dict[str, Any]:
    base = {k: v for k, v in envelope.items() if k not in ("action", "mode", "params")}
    if "params" in envelope:
        rp = envelope["params"]
        if isinstance(rp, str):
            if len(rp.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                raise QECStabilizerOracleError(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            try:
                rp = json.loads(rp)
            except json.JSONDecodeError as exc:
                raise QECStabilizerOracleError(f"Invalid JSON in 'params': {exc.msg}") from exc
        if not isinstance(rp, Mapping):
            raise QECStabilizerOracleError(f"'params' must be a JSON object, got {type(rp).__name__}")
        base.update(rp)
    return base


def dispatch_quantum_error_correction_stabilizer_tableau_and_surface_code_oracle(
    action: Any,
    payload: Any = _UNSET,
) -> dict[str, Any]:
    """Fuzzer-hardened dispatcher accepting EITHER `(action: str, payload: dict)`
    OR single-argument OpenAI tool-call dict / JSON string `{'action': ..., 'params': ...}`.

    Never raises uncaught exceptions; always returns strictly finite RFC-8259 JSON dicts.
    """
    resolved_action = ""
    try:
        raw_params: dict[str, Any]
        if payload is _UNSET:
            if isinstance(action, str):
                raw_bytes = action.encode("utf-8", errors="ignore")
                if len(raw_bytes) > MAX_JSON_ARG_BYTES:
                    return _fail_response("", f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)", error_code="PAYLOAD_TOO_LARGE")
                stripped = action.strip()
                if stripped in VALID_ACTIONS:
                    resolved_action = stripped
                    raw_params = {}
                else:
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        return _fail_response("", f"Invalid JSON arguments: {exc.msg}", error_code="INVALID_JSON")
                    if not isinstance(parsed, dict):
                        return _fail_response("", "JSON arguments must decode to a JSON object", error_code="INVALID_JSON")
                    raw_act = parsed.get("action", parsed.get("mode"))
                    if not isinstance(raw_act, str) or not raw_act.strip():
                        return _fail_response("", "Missing or invalid required string field 'action'", error_code="MISSING_ACTION")
                    resolved_action = raw_act.strip()
                    raw_params = _unpack_params_from_envelope(parsed)
            elif isinstance(action, Mapping):
                raw_act = action.get("action", action.get("mode"))
                if not isinstance(raw_act, str) or not raw_act.strip():
                    return _fail_response("", "Missing or invalid required string field 'action'", error_code="MISSING_ACTION")
                resolved_action = raw_act.strip()
                raw_params = _unpack_params_from_envelope(action)
            else:
                return _fail_response("", f"Expected (action, payload) or dict/JSON string, got {type(action).__name__}", error_code="INVALID_ARGUMENTS")
        else:
            if not isinstance(action, str) or not action.strip():
                return _fail_response("", f"Argument 'action' must be a non-empty string, got {type(action).__name__}", error_code="INVALID_ACTION")
            if len(action) > MAX_STRING_LEN:
                return _fail_response("", f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})", error_code="STRING_TOO_LONG")
            resolved_action = action.strip()
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail_response(resolved_action, f"JSON payload exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)", error_code="PAYLOAD_TOO_LARGE")
                try:
                    parsed_p = json.loads(payload)
                except json.JSONDecodeError as exc:
                    return _fail_response(resolved_action, f"Invalid JSON payload: {exc.msg}", error_code="INVALID_JSON")
                if not isinstance(parsed_p, dict):
                    return _fail_response(resolved_action, "JSON payload must decode to a JSON object", error_code="INVALID_JSON")
                raw_params = parsed_p
            elif isinstance(payload, Mapping):
                raw_params = dict(payload)
            else:
                return _fail_response(resolved_action, f"Argument 'payload' must be a dict, got {type(payload).__name__}", error_code="INVALID_PAYLOAD")

        if len(resolved_action) > MAX_STRING_LEN:
            return _fail_response("", f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})", error_code="STRING_TOO_LONG")

        _validate_payload_structure(raw_params)
        serialized_size = len(_strict_dumps(raw_params).encode("utf-8"))
        if serialized_size > MAX_JSON_ARG_BYTES:
            return _fail_response(resolved_action, f"Payload JSON size ({serialized_size} bytes) exceeds cap ({MAX_JSON_ARG_BYTES})", error_code="PAYLOAD_TOO_LARGE")

        return _execute_action(resolved_action, raw_params)
    except QECStabilizerOracleError as exc:
        return _fail_response(resolved_action, str(exc), error_code=exc.error_code, details=exc.details)
    except Exception as exc:
        return _fail_response(resolved_action, f"{type(exc).__name__}: {exc}", error_code="INTERNAL_ERROR")


# Concise aliases
dispatch_qec_stabilizer_surface_code_oracle = dispatch_quantum_error_correction_stabilizer_tableau_and_surface_code_oracle
dispatch = dispatch_quantum_error_correction_stabilizer_tableau_and_surface_code_oracle
run_tool = dispatch_quantum_error_correction_stabilizer_tableau_and_surface_code_oracle
execute_tool = dispatch_quantum_error_correction_stabilizer_tableau_and_surface_code_oracle


# ---------------------------------------------------------------------------
# 16-Invariant Certification Suite (`--certify`) & Receipt Verification
# ---------------------------------------------------------------------------


def verify_qec_stabilizer_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify canonical SHA-256 integrity of a sealed certification receipt."""
    file_sha256: str | None = None
    if isinstance(receipt_or_path, (Path, str)):
        p = Path(receipt_or_path)
        if not p.exists():
            return {"valid": False, "error": f"Receipt file not found: {p}"}
        raw_bytes = p.read_bytes()
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return {"valid": False, "error": f"Invalid receipt JSON: {exc}", "file_sha256": file_sha256}
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "error": "Expected Path, str, or Mapping"}

    if not isinstance(doc, dict) or "payload" not in doc:
        return {"valid": False, "error": "Receipt missing 'payload'", "file_sha256": file_sha256}

    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    recomputed_payload_sha = _sha256_canonical(doc["payload"])
    envelope_no_rsha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    recomputed_receipt_sha = _sha256_canonical(envelope_no_rsha)

    payload_ok = hmac.compare_digest(claimed_payload_sha, recomputed_payload_sha)
    receipt_ok = hmac.compare_digest(claimed_receipt_sha, recomputed_receipt_sha)
    inv_ok = bool(doc["payload"].get("all_invariants_passed", False))
    owner_ok = bool(doc.get("owner_sovereign", {}).get("base_weight_mutation") == 0.0)

    return {
        "valid": bool(payload_ok and receipt_ok and inv_ok and owner_ok),
        "payload_sha256_valid": payload_ok,
        "receipt_sha256_valid": receipt_ok,
        "all_invariants_passed": inv_ok,
        "owner_sovereign_ok": owner_ok,
        "payload_sha256": recomputed_payload_sha,
        "receipt_sha256": recomputed_receipt_sha,
        "file_sha256": file_sha256,
    }


def certify_qec_stabilizer_surface_code_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 deep mathematical certification invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # INV-01: Bell & GHZ tableau vs dense statevector parity (< 1e-12) + per-gate symplectic invariants
    bell = dispatch_qec_stabilizer_surface_code_oracle("simulate_clifford_tableau", {"preset": "bell", "cross_check_statevector": True})
    ghz5 = dispatch_qec_stabilizer_surface_code_oracle("simulate_clifford_tableau", {"preset": "ghz", "n_qubits": 5, "cross_check_statevector": True})
    checks["inv01_tableau_bell_and_ghz_symplectic_and_statevector_parity"] = bool(
        bell["ok"] and ghz5["ok"]
        and bell["per_gate_symplectic_invariants_ok"] and ghz5["per_gate_symplectic_invariants_ok"]
        and set(bell["final_stabilizers"]) == {"+XX", "+ZZ"}
        and bell["statevector_cross_check"]["all_stabilizers_plus_one"]
        and ghz5["statevector_cross_check"]["all_stabilizers_plus_one"]
        and ghz5["statevector_cross_check"]["all_destabilizers_zero_expectation"]
    )

    # INV-02: Random 50-gate Clifford circuit (n=6, all 9 gates) symplectic + statevector parity
    rand50 = dispatch_qec_stabilizer_surface_code_oracle(
        "simulate_clifford_tableau",
        {"preset": "random_clifford", "n_qubits": 6, "num_gates": 50, "seed": seed, "cross_check_statevector": True},
    )
    checks["inv02_tableau_random_50gate_clifford_symplectic_and_statevector"] = bool(
        rand50["ok"]
        and rand50["gates_symplectic_checked"] == 50
        and rand50["per_gate_symplectic_invariants_ok"]
        and rand50["final_symplectic_invariants"]["all_symplectic_invariants_ok"]
        and rand50["statevector_cross_check"]["all_stabilizers_plus_one"]
        and rand50["statevector_cross_check"]["all_destabilizers_zero_expectation"]
    )

    # INV-03: Deterministic & seeded stochastic projective Pauli-Z measurement parity
    meas_bell = dispatch_qec_stabilizer_surface_code_oracle(
        "simulate_clifford_tableau",
        {
            "n_qubits": 2,
            "gates": [
                {"gate": "H", "target": 0},
                {"gate": "CNOT", "control": 0, "target": 1},
                {"gate": "MEASURE_Z", "target": 0},
                {"gate": "MEASURE_Z", "target": 1},
            ],
            "seed": seed + 3,
            "cross_check_statevector": True,
        },
    )
    m_list = meas_bell.get("measurements", [])
    checks["inv03_tableau_projective_measurement_deterministic_and_stochastic"] = bool(
        meas_bell["ok"]
        and len(m_list) == 2
        and (not m_list[0]["deterministic"]) and abs(m_list[0]["prob_one"] - 0.5) < 1e-12
        and m_list[1]["deterministic"] and (m_list[1]["outcome"] == m_list[0]["outcome"])
        and meas_bell["per_gate_symplectic_invariants_ok"]
        and meas_bell["statevector_cross_check"]["all_stabilizers_plus_one"]
        and meas_bell["statevector_cross_check"]["max_measurement_prob_diff"] < 1e-12
    )

    # INV-04: Exact Clifford encoding circuits for [[5,1,3]] and [[7,1,3]] vs dense statevector (< 1e-12)
    enc5_0 = dispatch_qec_stabilizer_surface_code_oracle(
        "simulate_clifford_tableau",
        {"preset": "encode_five_qubit_513", "logical_input": "0", "cross_check_statevector": True},
    )
    enc5_1 = dispatch_qec_stabilizer_surface_code_oracle(
        "simulate_clifford_tableau",
        {"preset": "encode_five_qubit_513", "logical_input": "1", "cross_check_statevector": True},
    )
    enc7_0 = dispatch_qec_stabilizer_surface_code_oracle(
        "simulate_clifford_tableau",
        {"preset": "encode_steane_713", "logical_input": "0", "cross_check_statevector": True},
    )
    enc7_p = dispatch_qec_stabilizer_surface_code_oracle(
        "simulate_clifford_tableau",
        {"preset": "encode_steane_713", "logical_input": "+", "cross_check_statevector": True},
    )
    checks["inv04_clifford_encoding_circuits_5qubit_and_steane_7qubit"] = bool(
        enc5_0["ok"] and enc5_1["ok"] and enc7_0["ok"] and enc7_p["ok"]
        and enc5_0["statevector_cross_check"]["all_stabilizers_plus_one"]
        and enc5_1["statevector_cross_check"]["all_stabilizers_plus_one"]
        and enc7_0["statevector_cross_check"]["all_stabilizers_plus_one"]
        and enc7_p["statevector_cross_check"]["all_stabilizers_plus_one"]
        and "+ZZZZZ" in enc5_0["final_stabilizers"]
        and "-ZZZZZ" in enc5_1["final_stabilizers"]
        and "+XZZXI" in enc5_0["final_stabilizers"]
        and "+ZZZZZZZ" in enc7_0["final_stabilizers"]
        and "+XXXXXXX" in enc7_p["final_stabilizers"]
        and "+IIIXXXX" in enc7_0["final_stabilizers"]
    )

    # INV-05: Exact [[n, k, d]] parameter & distance verification for canonical stabilizer & CSS codes
    c_bf3 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "bit_flip_3"})
    c_pf3 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "phase_flip_3"})
    c_422 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "four_qubit_422"})
    c_513 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "five_qubit_513"})
    c_713 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "steane_713"})
    c_913 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "shor_913"})
    checks["inv05_stabilizer_codes_exact_parameters_513_713_913_422_311"] = bool(
        all(c["ok"] and c["stabilizers_commute"] and c["logicals_canonical_anticommutation"]
            for c in (c_bf3, c_pf3, c_422, c_513, c_713, c_913))
        and c_bf3["parameters"] == [3, 1, 1]
        and c_pf3["parameters"] == [3, 1, 1]
        and c_422["parameters"] == [4, 2, 2] and c_422["is_css"]
        and c_513["parameters"] == [5, 1, 3] and (not c_513["is_css"]) and (c_513["is_degenerate"] is False)
        and c_713["parameters"] == [7, 1, 3] and c_713["is_css"] and (c_713["is_degenerate"] is False)
        and c_913["parameters"] == [9, 1, 3] and c_913["is_css"] and (c_913["is_degenerate"] is True)
    )

    # INV-06: Rotated planar surface codes [[9, 1, 3]] and [[25, 1, 5]] exact parameters & distance proofs
    c_s3 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "surface_code_d3"})
    c_s5 = dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "surface_code_d5"})
    checks["inv06_rotated_surface_codes_d3_and_d5_exact_parameters_and_distance"] = bool(
        c_s3["ok"] and c_s5["ok"]
        and c_s3["parameters"] == [9, 1, 3] and c_s3["is_css"] and c_s3["f2_rank"] == 8
        and c_s3["distance_proof"]["exact"] and c_s3["distance_proof"]["graph_shortest_path_distance"] == 3
        and c_s5["parameters"] == [25, 1, 5] and c_s5["is_css"] and c_s5["f2_rank"] == 24
        and c_s5["distance_proof"]["exact"] and c_s5["distance_proof"]["graph_shortest_path_distance"] == 5
    )

    # INV-07: Quantum Singleton & Quantum Hamming Bounds exact verification
    checks["inv07_quantum_singleton_and_hamming_bounds_exact"] = bool(
        c_513["bounds"]["quantum_singleton_bound"]["holds"]
        and c_513["bounds"]["quantum_singleton_bound"]["is_quantum_mds"]
        and c_513["bounds"]["quantum_hamming_bound"]["is_quantum_perfect"]
        and c_513["bounds"]["quantum_hamming_bound"]["lhs"] == 16
        and c_513["bounds"]["quantum_hamming_bound"]["rhs"] == 16
        and c_422["bounds"]["quantum_singleton_bound"]["is_quantum_mds"]
        and c_713["bounds"]["quantum_singleton_bound"]["holds"]
        and c_713["bounds"]["quantum_hamming_bound"]["holds"]
        and c_713["bounds"]["quantum_hamming_bound"]["lhs"] == 22
        and c_713["bounds"]["quantum_hamming_bound"]["rhs"] == 64
        and c_913["bounds"]["quantum_singleton_bound"]["holds"]
        and c_s3["bounds"]["quantum_singleton_bound"]["holds"]
        and c_s5["bounds"]["quantum_singleton_bound"]["holds"]
    )

    # INV-08: Exhaustive 100% single-qubit Pauli error recovery for [[5,1,3]], [[7,1,3]], and degenerate [[9,1,3]] Shor
    d_513 = dispatch_qec_stabilizer_surface_code_oracle("decode_syndrome_and_errors", {"code_name": "five_qubit_513", "exhaustive_weight": 1})
    d_713 = dispatch_qec_stabilizer_surface_code_oracle("decode_syndrome_and_errors", {"code_name": "steane_713", "exhaustive_weight": 1})
    d_913 = dispatch_qec_stabilizer_surface_code_oracle("decode_syndrome_and_errors", {"code_name": "shor_913", "exhaustive_weight": 1})
    checks["inv08_exhaustive_single_qubit_decoding_513_713_shor913"] = bool(
        d_513["ok"] and d_713["ok"] and d_913["ok"]
        and d_513["exhaustive_summary"]["all_recovered"] and d_513["exhaustive_summary"]["recovered_count"] == 15
        and d_713["exhaustive_summary"]["all_recovered"] and d_713["exhaustive_summary"]["recovered_count"] == 21
        and d_913["exhaustive_summary"]["all_recovered"] and d_913["exhaustive_summary"]["recovered_count"] == 27
    )

    # INV-09: Rotated surface code [[9,1,3]] MWPM exhaustive weight-1 recovery (27/27)
    d_s3 = dispatch_qec_stabilizer_surface_code_oracle(
        "decode_syndrome_and_errors",
        {"code_name": "surface_code_d3", "exhaustive_weight": 1, "decoder": "mwpm"},
    )
    checks["inv09_surface_code_d3_mwpm_exhaustive_weight1_recovery"] = bool(
        d_s3["ok"]
        and d_s3["decoder_used"] == "surface_code_mwpm_bitmask_dp"
        and d_s3["exhaustive_summary"]["all_recovered"]
        and d_s3["exhaustive_summary"]["recovered_count"] == 27
        and d_s3["exhaustive_summary"]["logical_error_count"] == 0
    )

    # INV-10: Rotated surface code [[25,1,5]] MWPM exhaustive weight-1 (75/75) AND weight-2 (2700/2700) recovery!
    d_s5_w1 = dispatch_qec_stabilizer_surface_code_oracle(
        "decode_syndrome_and_errors",
        {"code_name": "surface_code_d5", "exhaustive_weight": 1, "decoder": "mwpm"},
    )
    d_s5_w2 = dispatch_qec_stabilizer_surface_code_oracle(
        "decode_syndrome_and_errors",
        {"code_name": "surface_code_d5", "exhaustive_weight": 2, "decoder": "mwpm"},
    )
    checks["inv10_surface_code_d5_mwpm_exhaustive_weight1_and_weight2_recovery"] = bool(
        d_s5_w1["ok"] and d_s5_w2["ok"]
        and d_s5_w1["exhaustive_summary"]["all_recovered"] and d_s5_w1["exhaustive_summary"]["recovered_count"] == 75
        and d_s5_w2["exhaustive_summary"]["all_recovered"] and d_s5_w2["exhaustive_summary"]["recovered_count"] == 2700
        and d_s5_w2["exhaustive_summary"]["logical_error_count"] == 0
    )

    # INV-11: Knill-Laflamme exact algebraic condition (< 1e-12) on [[5,1,3]] and [[7,1,3]] for weight-1 errors
    kl_513 = dispatch_qec_stabilizer_surface_code_oracle("verify_knill_laflamme", {"code_name": "five_qubit_513", "max_error_weight": 1})
    kl_713 = dispatch_qec_stabilizer_surface_code_oracle("verify_knill_laflamme", {"code_name": "steane_713", "max_error_weight": 1})
    checks["inv11_knill_laflamme_exact_513_and_713_weight1"] = bool(
        kl_513["ok"] and kl_713["ok"]
        and kl_513["kl_satisfied"] and kl_513["max_kl_residual"] < 1e-12 and kl_513["c_matrix_is_identity"] and kl_513["error_set_size"] == 16
        and kl_713["kl_satisfied"] and kl_713["max_kl_residual"] < 1e-12 and kl_713["c_matrix_is_identity"] and kl_713["error_set_size"] == 22
    )

    # INV-12: Knill-Laflamme failure witness on weight-2 errors for [[5,1,3]] & [[7,1,3]], plus [[4,2,2]] detection-only
    kl_513_w2 = dispatch_qec_stabilizer_surface_code_oracle(
        "verify_knill_laflamme",
        {"code_name": "five_qubit_513", "max_error_weight": 2},
    )
    kl_713_w2 = dispatch_qec_stabilizer_surface_code_oracle(
        "verify_knill_laflamme",
        {"code_name": "steane_713", "error_strings": ["IIIIIII", "XIIIIII", "IXXIIII", "XXIIIII", "IIXIIII"]},
    )
    kl_422_w1 = dispatch_qec_stabilizer_surface_code_oracle(
        "verify_knill_laflamme",
        {"code_name": "four_qubit_422", "max_error_weight": 1},
    )
    checks["inv12_knill_laflamme_failure_on_weight2_and_422_detection_only"] = bool(
        kl_513_w2["ok"] and (not kl_513_w2["kl_satisfied"]) and kl_513_w2["max_kl_residual"] >= 0.99 and kl_513_w2["violation_witness"] is not None
        and kl_713_w2["ok"] and (not kl_713_w2["kl_satisfied"]) and kl_713_w2["max_kl_residual"] >= 0.99
        and kl_422_w1["ok"] and (not kl_422_w1["kl_satisfied"]) and kl_422_w1["error_detection_satisfied"]
    )

    # INV-13: Custom user stabilizers (without logicals) -> exact symplectic Gram-Schmidt logical synthesis
    custom_513 = dispatch_qec_stabilizer_surface_code_oracle(
        "verify_stabilizer_code",
        {"stabilizers": ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]},
    )
    checks["inv13_custom_user_code_symplectic_gram_schmidt_logical_synthesis"] = bool(
        custom_513["ok"]
        and custom_513["parameters"] == [5, 1, 3]
        and custom_513["logicals_commute_with_stabilizers"]
        and custom_513["logicals_canonical_anticommutation"]
    )

    # INV-14: Independent witness verifier passes valid witnesses & rejects BOTH SHA-256 tamper AND re-signed semantic forgery!
    v_tab = verify_qec_stabilizer_witness(rand50)
    v_code = verify_qec_stabilizer_witness(c_513)
    v_dec = verify_qec_stabilizer_witness(d_s3)
    v_kl = verify_qec_stabilizer_witness(kl_513)
    tampered_code = copy.deepcopy(c_513)
    tampered_code["d"] = 5
    v_tampered = verify_qec_stabilizer_witness(tampered_code)
    forged_code = _seal_witness({k: v for k, v in tampered_code.items() if k != "witness_sha256"})
    v_forged = verify_qec_stabilizer_witness(forged_code)
    checks["inv14_independent_witness_verifier_and_tamper_rejection"] = bool(
        v_tab["valid"] and v_code["valid"] and v_dec["valid"] and v_kl["valid"]
        and (not v_tampered["valid"]) and (not v_tampered["sha256_valid"])
        and (not v_forged["valid"]) and v_forged["sha256_valid"] and (not v_forged["semantic_valid"])
    )

    # INV-15: Adversarial fuzzer hardening (non-commuting, dependent, invalid Pauli, oversized n, invalid gate, NaN/Inf)
    adv_cases = [
        dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"stabilizers": ["XI", "ZI"]}),
        dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"stabilizers": ["ZZI", "IZZ", "ZIZ"]}),
        dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"stabilizers": ["XZQXI"]}),
        dispatch_qec_stabilizer_surface_code_oracle("simulate_clifford_tableau", {"n_qubits": 999, "gates": []}),
        dispatch_qec_stabilizer_surface_code_oracle("simulate_clifford_tableau", {"n_qubits": 3, "gates": [{"gate": "CNOT", "control": 1, "target": 1}]}),
        dispatch_qec_stabilizer_surface_code_oracle("simulate_clifford_tableau", {"n_qubits": 3, "gates": [{"gate": "H", "target": 5}]}),
        dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "five_qubit_513", "noise": float("nan")}),
        dispatch_qec_stabilizer_surface_code_oracle("verify_stabilizer_code", {"code_name": "five_qubit_513", "noise": float("inf")}),
        dispatch_qec_stabilizer_surface_code_oracle("verify_knill_laflamme", {"code_name": "surface_code_d3"}),
    ]
    adv_ok = all((not r["ok"]) and isinstance(r.get("error"), str) and bool(r["error"]) for r in adv_cases)
    try:
        for r in adv_cases:
            _strict_dumps(r)
        adv_json_ok = True
    except Exception:
        adv_json_ok = False
    checks["inv15_adversarial_fuzzer_hardening_and_finite_json"] = bool(adv_ok and adv_json_ok)

    # INV-16: Schema, both dispatcher calling conventions, SHA-256 determinism, Owner-Sovereign contract
    schema = get_openai_tool_schema()
    r_two_arg = dispatch_quantum_error_correction_stabilizer_tableau_and_surface_code_oracle(
        "verify_stabilizer_code", {"code_name": "five_qubit_513"}
    )
    r_one_arg = dispatch_qec_stabilizer_surface_code_oracle(
        {"action": "verify_stabilizer_code", "params": {"code_name": "five_qubit_513"}}
    )
    checks["inv16_schema_dispatch_determinism_sha256_and_owner_sovereign"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(SUPPORTED_ACTIONS)
        and r_two_arg["ok"] and r_one_arg["ok"]
        and r_two_arg["witness_sha256"] == r_one_arg["witness_sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and r_two_arg["base_weight_mutation"] == 0.0
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = bool(invariants_passed == invariants_total)

    payload: dict[str, Any] = {
        "all_invariants_passed": all_passed,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "ok": all_passed,
        "schema_version": SCHEMA_VERSION,
        "summary": {
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "random_clifford_50gate_max_stab_err": rand50["statevector_cross_check"]["max_stabilizer_expectation_error"],
            "five_qubit_513_params": c_513["parameters"],
            "steane_713_params": c_713["parameters"],
            "shor_913_params": c_913["parameters"],
            "four_qubit_422_params": c_422["parameters"],
            "surface_d3_params": c_s3["parameters"],
            "surface_d5_params": c_s5["parameters"],
            "five_qubit_513_weight1_recovered": f"{d_513['exhaustive_summary']['recovered_count']}/{d_513['exhaustive_summary']['total_errors']}",
            "steane_713_weight1_recovered": f"{d_713['exhaustive_summary']['recovered_count']}/{d_713['exhaustive_summary']['total_errors']}",
            "shor_913_weight1_recovered": f"{d_913['exhaustive_summary']['recovered_count']}/{d_913['exhaustive_summary']['total_errors']}",
            "surface_d3_mwpm_weight1_recovered": f"{d_s3['exhaustive_summary']['recovered_count']}/{d_s3['exhaustive_summary']['total_errors']}",
            "surface_d5_mwpm_weight1_recovered": f"{d_s5_w1['exhaustive_summary']['recovered_count']}/{d_s5_w1['exhaustive_summary']['total_errors']}",
            "surface_d5_mwpm_weight2_recovered": f"{d_s5_w2['exhaustive_summary']['recovered_count']}/{d_s5_w2['exhaustive_summary']['total_errors']}",
            "knill_laflamme_513_max_residual": kl_513["max_kl_residual"],
            "knill_laflamme_713_max_residual": kl_713["max_kl_residual"],
            "knill_laflamme_513_weight2_residual": kl_513_w2["max_kl_residual"],
        },
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "verified": all_passed,
        "wave": WAVE_TAG,
    }

    payload_sha256 = _sha256_canonical(payload)
    receipt: dict[str, Any] = {
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha256,
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
    }
    receipt["receipt_sha256"] = _sha256_canonical(receipt)

    if out_path is not None:
        p = _validate_safe_out_path(Path(out_path))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_qec_stabilizer_surface_code_oracle
run_certification = certify_qec_stabilizer_surface_code_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-54D — Tool #164: Quantum Error Correction — Aaronson-Gottesman Symplectic "
            "Stabilizer Tableau, [[n,k,d]] Stabilizer/CSS Codes, Rotated Surface Code MWPM "
            "Decoder, and Knill-Laflamme Algebraic Condition Witness Oracle."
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
        help="Run full 16-invariant certification and seal audits/qec_stabilizer_surface_code_oracle_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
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
        verdict = verify_qec_stabilizer_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_fail_response("", "Missing --action for run command"), indent=2))
            return 1
        res = dispatch_qec_stabilizer_surface_code_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_qec_stabilizer_surface_code_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(raw_out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        try:
            safe_out = _validate_safe_out_path(out_p)
        except QECStabilizerOracleError as exc:
            print(_strict_dumps(_fail_response("certify", str(exc), error_code=exc.error_code), indent=2))
            return 1
        cert = certify_qec_stabilizer_surface_code_oracle(out_path=safe_out, seed=args.seed)
        verdict = verify_qec_stabilizer_receipt(safe_out)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "wave": cert["wave"],
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "out_path": str(safe_out),
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "receipt_self_verified": verdict.get("valid", False),
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict.get("valid")) else 1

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
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "SUPPORTED_GATES",
    "BUILTIN_CODES",
    "OWNER_SOVEREIGN_CONTRACT",
    "QEC_STABILIZER_SURFACE_CODE_ORACLE_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "QECStabilizerOracleError",
    "StabilizerTableau",
    "DenseStatevectorSimulator",
    "StabilizerCodeSpec",
    "GeneralMinWeightSyndromeDecoder",
    "RotatedSurfaceCodeMWPMDecoder",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "parse_pauli_string",
    "format_pauli_string",
    "pauli_weight",
    "symplectic_inner_product",
    "symplectic_gram_matrix",
    "symplectic_cross_matrix",
    "pauli_multiply_commuting",
    "gf2_rref",
    "gf2_in_rowspan",
    "gf2_nullspace",
    "gf2_solve_linear",
    "gf2_solve_row_combination",
    "symplectic_complete_logicals",
    "symplectic_complete_destabilizers",
    "apply_pauli_to_statevector",
    "pauli_expectation_on_state",
    "synthesize_stabilizer_encoder_circuit",
    "build_circuit_preset",
    "simulate_clifford_tableau",
    "build_rotated_surface_code_definition",
    "build_stabilizer_code_spec",
    "get_builtin_code",
    "compute_exact_code_distance",
    "verify_stabilizer_code",
    "compute_syndrome_vector",
    "decode_syndrome_and_errors",
    "build_pauli_dense_matrix",
    "construct_logical_code_basis",
    "verify_knill_laflamme",
    "verify_qec_stabilizer_witness",
    "verify_qec_stabilizer_receipt",
    "dispatch_quantum_error_correction_stabilizer_tableau_and_surface_code_oracle",
    "dispatch_qec_stabilizer_surface_code_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_qec_stabilizer_surface_code_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
