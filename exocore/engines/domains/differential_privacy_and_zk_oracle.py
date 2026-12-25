#!/usr/bin/env python3
"""Wave 21F Tool #70: Deterministic Differential Privacy Accounting & Zero-Knowledge
Cryptographic Verification Oracle.

100% deterministic, zero-fabrication formal privacy accounting and zero-knowledge
cryptography verification engine built purely on Python stdlib + NumPy (ZERO SciPy,
ZERO SymPy, ZERO eval/exec/compile/__import__, ZERO subprocess/shell=True, ZERO
network calls, strict resource/iteration caps, guaranteed strict finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path).

Actions:
  1. `rdp_privacy_accountant`:
     - Exact Rényi Differential Privacy (RDP) accountant over orders alpha in (1.25 .. 512):
         * Gaussian mechanism: rho(alpha) = alpha / (2 * (sigma / sensitivity)^2)
         * Laplace mechanism: exact closed-form log-sum-exp Mironov (2017) Proposition 2
         * Poisson-subsampled Gaussian mechanism: exact cancellation-free log-sum-exp
           binomial moment expansion for integer orders alpha >= 2, plus convexity-subtracted
           log-space quadrature matching integer orders to < 1e-13 for fractional orders
     - Additive RDP composition over T steps (plus optional heterogeneous mechanism list).
     - Exact optimal Balle et al. (2020) Theorem 21 conversion to (epsilon, delta)-DP AND
       standard Mironov (2017) Proposition 3 bound comparison (strictly proving Balle <= Mironov).
     - Exact monotonic binary search for minimum noise multiplier sigma achieving target (eps, delta).

  2. `dp_sgd_budget_planner`:
     - Given dataset size N, batch size B, epochs E, noise multiplier sigma, clipping norm C,
       and target delta: computes exact Poisson-subsampled (epsilon, delta) trajectory across
       epochs, optimal RDP order alpha*, delta < 1/N safety check, utility-vs-privacy gradient
       SNR diagnostics (summed/averaged noise std, L2 noise norm, per-coord & batch L2 SNR),
       and optional target-epsilon max-safe-epochs & min-sigma planning.

  3. `r1cs_witness_and_underconstrained_audit`:
     - Deterministic Miller-Rabin primality verification of arbitrary-precision modulus p.
     - Exact Python arbitrary-precision modular verification of EVERY R1CS constraint
       (A_i . z) * (B_i . z) == (C_i . z) (mod p) with z[0] == 1 check.
     - Sound linear-Jacobian / nullspace rank audit over F_p via exact modular Gaussian
       elimination (RREF using exact modular inverses pow(piv, -1, p)), detecting unused wires,
       zero-Jacobian wires, rank-deficient private signals, AND constructing exact verified
       alternate witnesses z' != z with identical public inputs via both linear nullspace
       perturbations and single-wire Vieta quadratic branching!

  4. `shamir_feldman_vss_verify`:
     - Exact Shamir (t, n) threshold secret sharing over prime field F_q with exact Lagrange
       interpolation at x = 0 across t-subsets and constructive information-theoretic (t - 1)
       undeterminability proof (exhibiting distinct candidate secrets with unique matching
       degree-(t-1) polynomials).
     - Exact Feldman Verifiable Secret Sharing (VSS) multiplicative-group commitment checks
       g^{s_i} == prod_{j=0}^{t-1} C_j^{x_i^j mod q} (mod P) over verified prime-order-q
       subgroup of Z_P*, detecting corrupted/cheating shares and verifying honest-subset recovery.

  5. `merkle_poseidon_inclusion_audit`:
     - Exact RFC-6962 SHA-256 domain-separated binary Merkle tree (0x00 || leaf,
       0x01 || left || right) preventing second-preimage attacks (plus optional ZK-friendly
       algebraic Poseidon-F_p sponge hash mode with S-box x^5 mod p and Cauchy MDS matrix).
     - O(log n) authentication path generation, constant-time independent verification,
       and full tamper-detection audit (single-bit leaf/sibling/root flip, direction swap,
       and constructive second-preimage internal-node-as-leaf attack proving naive trees fail
       while domain-separated trees block the forgery).

  6. `fiat_shamir_schnorr_zkp`:
     - Exact Schnorr Sigma-protocol NIZK proof of discrete-log knowledge over verified safe-prime
       subgroups (safe_16..safe_256 or custom verified (p, q, g)) using length-prefixed SHA-256
       Fiat-Shamir binding (p, q, g, y, R, context).
     - Independent subgroup-hardened verification rejecting tampered R/c/s/context/y and
       small-subgroup elements (p - 1).
     - Weak Fiat-Shamir vulnerability auditor detecting omitted public bindings (missing y
       Frozen-Heart forgery, missing R universal forgery, missing context replay, missing g)
       with constructive zero-secret forgeries passing weak verifiers and rejected by strong NIZK.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import itertools
import json
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

DEFAULT_RDP_ALPHAS: tuple[float, ...] = (
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    3.0,
    3.5,
    4.0,
    4.5,
    5.0,
    *tuple(float(a) for a in range(6, 65)),
    80.0,
    96.0,
    128.0,
    160.0,
    192.0,
    256.0,
    384.0,
    512.0,
)

# Strict resource caps enforced BEFORE allocation or loops
MAX_RDP_ALPHAS = 256
MAX_RDP_ALPHA_VAL = 1024.0
MAX_RDP_STEPS = 10_000_000
MAX_RDP_MECHANISMS = 64
MAX_SIGMA_SEARCH_ITERS = 64

MAX_DPSGD_DATASET = 10_000_000_000
MAX_DPSGD_EPOCHS = 2_000
MAX_DPSGD_TRAJECTORY_POINTS = 256
MAX_DPSGD_MODEL_DIM = 1_000_000_000_000

MAX_PRIME_BITS = 512
MAX_R1CS_CONSTRAINTS = 512
MAX_R1CS_VARIABLES = 512
MAX_R1CS_NULLSPACE_PREVIEW = 16

MAX_SHAMIR_SHARES = 128
MAX_SHAMIR_SUBSETS = 100
MAX_GROUP_SEARCH_K = 20_000

MAX_MERKLE_LEAVES = 4_096
MAX_MERKLE_PROOF_DEPTH = 64
MAX_MERKLE_VERIFY_ALL = 256
MAX_LEAF_BYTES = 16_384

MAX_CONTEXT_BYTES = 8_192
MAX_STRING_LEN = 512
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ARRAY = 16_384

# Pre-verified Nothing-Up-My-Sleeve (NUMS) Safe Prime Groups: P = 2*q + 1, both P and q prime, g = 4
_NAMED_SAFE_GROUPS: dict[str, dict[str, int | str]] = {
    "safe_16": {
        "name": "safe_16",
        "description": "Largest 16-bit safe prime P = 2^16 - 269, q = (P - 1)/2, g = 4",
        "p": (1 << 16) - 269,
        "q": ((1 << 16) - 270) // 2,
        "g": 4,
    },
    "safe_32": {
        "name": "safe_32",
        "description": "Largest 32-bit safe prime P = 2^32 - 209, q = (P - 1)/2, g = 4",
        "p": (1 << 32) - 209,
        "q": ((1 << 32) - 210) // 2,
        "g": 4,
    },
    "safe_64": {
        "name": "safe_64",
        "description": "Largest 64-bit safe prime P = 2^64 - 1469, q = (P - 1)/2, g = 4",
        "p": (1 << 64) - 1469,
        "q": ((1 << 64) - 1470) // 2,
        "g": 4,
    },
    "safe_128": {
        "name": "safe_128",
        "description": "Largest 128-bit safe prime P = 2^128 - 15449, q = (P - 1)/2, g = 4",
        "p": (1 << 128) - 15449,
        "q": ((1 << 128) - 15450) // 2,
        "g": 4,
    },
    "safe_256": {
        "name": "safe_256",
        "description": "Largest 256-bit safe prime P = 2^256 - 36113, q = (P - 1)/2, g = 4",
        "p": (1 << 256) - 36113,
        "q": ((1 << 256) - 36114) // 2,
        "g": 4,
    },
}

# Verified 64-bit prime with gcd(5, p - 1) == 1 for optional Poseidon-Fp Merkle mode
_DEFAULT_POSEIDON_PRIME = (1 << 64) - 59

# Deterministic Miller-Rabin bases (first 40 primes; 100% deterministic for all n < 3.317e24,
# and zero-randomness deterministic witness check for arbitrary primes up to 512 bits)
_SMALL_PRIMES: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
    31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
    127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
)

VALID_ACTIONS: tuple[str, ...] = (
    "rdp_privacy_accountant",
    "dp_sgd_budget_planner",
    "r1cs_witness_and_underconstrained_audit",
    "shamir_feldman_vss_verify",
    "merkle_poseidon_inclusion_audit",
    "fiat_shamir_schnorr_zkp",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "differential_privacy_and_zk_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 21F Tool #70: Differential Privacy "
            "Accounting & Zero-Knowledge Cryptographic Verification Oracle (pure Python stdlib + "
            "NumPy; zero SciPy/SymPy/eval/exec/shell=True/network; guaranteed strict finite JSON "
            "on every return path). Actions: "
            "`rdp_privacy_accountant` (exact RDP over orders 1.25..512 for Gaussian, closed-form "
            "Laplace, and Poisson-subsampled Gaussian via exact log-sum-exp binomial moments, "
            "T-step composition, optimal Balle et al. 2020 Theorem 21 vs Mironov 2017 (eps, delta) "
            "conversion, and exact minimum-sigma binary search); "
            "`dp_sgd_budget_planner` (exact DP-SGD (eps, delta) trajectory across epochs E for "
            "dataset size N, batch size B, noise multiplier sigma, clipping norm C, target delta, "
            "optimal RDP order alpha*, and utility-vs-privacy gradient SNR diagnostics); "
            "`r1cs_witness_and_underconstrained_audit` (deterministic Miller-Rabin prime check, "
            "exact arbitrary-precision F_p R1CS constraint verification (A_i.z)*(B_i.z)==(C_i.z) "
            "with z[0]=1, exact modular Gaussian-elimination Jacobian/nullspace rank audit, and "
            "constructive alternate-witness detection for under-constrained private signals); "
            "`shamir_feldman_vss_verify` (exact Shamir (t, n) Lagrange interpolation over F_q, "
            "constructive (t-1) information-theoretic failure proof, and Feldman VSS multiplicative "
            "commitment verification g^{s_i} == prod C_j^{i^j} mod P catching cheating shares); "
            "`merkle_poseidon_inclusion_audit` (exact SHA-256 0x00/0x01 domain-separated binary "
            "Merkle tree + optional Poseidon-Fp mode, O(log n) inclusion proofs, tamper audit, "
            "and constructive second-preimage resistance verification); "
            "`fiat_shamir_schnorr_zkp` (exact Schnorr NIZK discrete-log proofs over safe-prime "
            "subgroups with SHA-256 Fiat-Shamir binding (p, q, g, y, R, context), tamper & "
            "small-subgroup rejection, and weak Fiat-Shamir missing-public-input forgery audit)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Formal privacy accounting or zero-knowledge cryptographic action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters (also accepted as top-level flat keys): "
                        "`rdp_privacy_accountant` -> {mechanism, sigma, scale, sensitivity, q, steps, delta, alphas, target_epsilon, conversion_for_search, mechanisms}; "
                        "`dp_sgd_budget_planner` -> {dataset_size, batch_size, epochs, noise_multiplier, clipping_norm, delta, model_dim, steps_per_epoch, target_epsilon, alphas}; "
                        "`r1cs_witness_and_underconstrained_audit` -> {p, A, B, C, z, public_indices, num_public, require_z0_one}; "
                        "`shamir_feldman_vss_verify` -> {threshold, num_shares, secret, p, group, group_modulus, generator, coefficients, seed, shares, commitments, corrupt_shares, max_subsets_to_verify}; "
                        "`merkle_poseidon_inclusion_audit` -> {op, hash_mode, odd_node_policy, leaves, target_index, verify_all_leaves, run_tamper_audit, leaf, proof, root, poseidon_prime}; "
                        "`fiat_shamir_schnorr_zkp` -> {op, group, p, q, g, secret_x, nonce_k, public_y, commitment_R, challenge_c, response_s, context, transcript_inputs, run_tamper_and_forgery_audit}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

# Standard catalog / fuzzer discovery aliases
OPENAI_DIFFERENTIAL_PRIVACY_AND_ZK_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
DIFFERENTIAL_PRIVACY_AND_ZK_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the canonical OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise ValueError("Output nesting depth exceeded maximum (32)")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`json.dumps(..., allow_nan=False)`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict oracle result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "oracle": "differential_privacy_and_zk_oracle",
        "version": ORACLE_VERSION,
        "error": _truncate_err(msg),
    }
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    return val.strip()


def _as_bool(val: Any, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _as_int(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        iv = int(fv)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


def _as_bigint(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_bits: int = MAX_PRIME_BITS,
) -> int:
    """Parse an exact arbitrary-precision integer (int or decimal/hex string) with bit-length cap."""
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 256:
            raise ValueError(f"Parameter '{name}' string is empty or too long")
        try:
            iv = int(s, 0) if s.lower().startswith(("0x", "-0x", "+0x")) else int(s, 10)
        except ValueError as exc:
            raise ValueError(f"Parameter '{name}' is not a valid integer string: {s!r}") from exc
    else:
        raise ValueError(f"Parameter '{name}' must be an exact integer or integer string, got {type(val).__name__}")
    if iv.bit_length() > max_bits:
        raise ValueError(f"Parameter '{name}' exceeds bit-length cap ({max_bits} bits)")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in params and params[k] is not None:
            return params[k]
    return default


def _int_or_str(v: int) -> int | str:
    """Keep integers exact in JSON; preserve int type (Python json supports exact arbitrary ints)."""
    return int(v)


# ---------------------------------------------------------------------------
# Cryptographic Number Theory Primitives (Deterministic Miller-Rabin, F_p RREF)
# ---------------------------------------------------------------------------
def is_prime_deterministic_miller_rabin(n: int) -> tuple[bool, int | None]:
    """Deterministic Miller-Rabin primality test.

    Returns (is_prime, witness_or_factor).
    Exact for all n < 3.317e24 (first 12 prime bases) and uses 40 fixed prime
    bases (zero randomness) for larger arbitrary-precision integers up to 512 bits.
    """
    if n < 2:
        return False, None
    for sp in _SMALL_PRIMES:
        if n == sp:
            return True, None
        if n % sp == 0:
            return False, sp

    # Write n - 1 = d * 2^s with d odd
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1

    bases = _SMALL_PRIMES[:12] if n < (1 << 64) else _SMALL_PRIMES
    for a in bases:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                composite = False
                break
        if composite:
            return False, a
    return True, None


def _require_prime(n: int, name: str) -> None:
    if n < 2:
        raise ValueError(f"Parameter '{name}' must be a prime >= 2, got {n}")
    ok, witness = is_prime_deterministic_miller_rabin(n)
    if not ok:
        raise ValueError(
            f"Parameter '{name}' = {n} is NOT prime (failed deterministic Miller-Rabin; witness={witness})"
        )


def _lp_bytes(data: bytes) -> bytes:
    """4-byte big-endian length-prefixed framing preventing concatenation ambiguity."""
    return len(data).to_bytes(4, "big") + data


def _int_to_min_bytes(val: int) -> bytes:
    if val < 0:
        raise ValueError("Expected non-negative integer for canonical byte encoding")
    if val == 0:
        return b"\x00"
    nbytes = (val.bit_length() + 7) // 8
    return val.to_bytes(nbytes, "big")


def _sha256_int_mod(domain: bytes, parts: Sequence[bytes], mod: int) -> int:
    h = hashlib.sha256()
    h.update(_lp_bytes(domain))
    for part in parts:
        h.update(_lp_bytes(part))
    return int.from_bytes(h.digest(), "big") % mod


def _sha256_expand_int(domain: bytes, parts: Sequence[bytes], upper_exclusive: int) -> int:
    """Deterministically hash domain + parts into [0, upper_exclusive - 1] via counter SHA-256."""
    if upper_exclusive <= 1:
        return 0
    nbytes = max(32, (upper_exclusive.bit_length() + 7) // 8 + 8)
    buf = bytearray()
    counter = 0
    while len(buf) < nbytes:
        h = hashlib.sha256()
        h.update(_lp_bytes(domain))
        h.update(counter.to_bytes(4, "big"))
        for part in parts:
            h.update(_lp_bytes(part))
        buf.extend(h.digest())
        counter += 1
    return int.from_bytes(buf[:nbytes], "big") % upper_exclusive


def _rref_mod_p(matrix: list[list[int]], p: int) -> tuple[list[list[int]], list[int]]:
    """Exact Reduced Row Echelon Form (RREF) over prime field F_p via arbitrary-precision int ops.

    Returns (rref_matrix, pivot_columns).
    """
    m = len(matrix)
    if m == 0:
        return [], []
    n = len(matrix[0])
    a = [[int(v) % p for v in row] for row in matrix]
    pivots: list[int] = []
    row_idx = 0
    for col in range(n):
        if row_idx >= m:
            break
        piv = -1
        for r in range(row_idx, m):
            if a[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        if piv != row_idx:
            a[row_idx], a[piv] = a[piv], a[row_idx]
        inv_p = pow(a[row_idx][col], -1, p)
        if inv_p != 1:
            a[row_idx] = [(val * inv_p) % p for val in a[row_idx]]
        # Eliminate column in all other rows
        piv_row = a[row_idx]
        for r in range(m):
            if r == row_idx:
                continue
            factor = a[r][col]
            if factor != 0:
                cur_row = a[r]
                for c in range(col, n):
                    cur_row[c] = (cur_row[c] - factor * piv_row[c]) % p
        pivots.append(col)
        row_idx += 1
    return a, pivots


def _nullspace_basis_mod_p(matrix: list[list[int]], n_cols: int, p: int) -> tuple[int, list[int], list[int], list[list[int]]]:
    """Compute exact rank, pivot columns, free columns, and nullspace basis over F_p.

    Every returned basis vector v satisfies M * v == 0 (mod p) identically.
    """
    if n_cols == 0:
        return 0, [], [], []
    if not matrix:
        free_cols = list(range(n_cols))
        basis: list[list[int]] = []
        for fc in free_cols[:MAX_R1CS_NULLSPACE_PREVIEW]:
            vec = [0] * n_cols
            vec[fc] = 1
            basis.append(vec)
        return 0, [], free_cols, basis

    rref, pivots = _rref_mod_p(matrix, p)
    pivot_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    basis = []
    for fc in free_cols[:MAX_R1CS_NULLSPACE_PREVIEW]:
        vec = [0] * n_cols
        vec[fc] = 1
        for r_idx, p_col in enumerate(pivots):
            val = rref[r_idx][fc]
            if val != 0:
                vec[p_col] = (p - val) % p
        basis.append(vec)
    return len(pivots), pivots, free_cols, basis


def _resolve_schnorr_group(params: dict[str, Any], *, default_group: str = "safe_64") -> dict[str, Any]:
    """Validate and return a verified prime-order-q multiplicative subgroup (P, q, g) of Z_P*."""
    raw_p = _pick(params, "group_modulus", "P", "p")
    raw_q = _pick(params, "q", "subgroup_order")
    raw_g = _pick(params, "generator", "g")
    group_name = _as_str(params.get("group"), "group", default=default_group)

    if raw_p is not None or raw_q is not None or raw_g is not None or group_name == "custom":
        if raw_p is None or raw_q is None or raw_g is None:
            raise ValueError(
                "Custom Schnorr group requires all three parameters: 'p' (or 'P'), 'q', and 'g'"
            )
        p = _as_bigint(raw_p, "p", min_val=5)
        q = _as_bigint(raw_q, "q", min_val=3)
        g = _as_bigint(raw_g, "g", min_val=2)
        _require_prime(p, "p")
        _require_prime(q, "q")
        if (p - 1) % q != 0:
            raise ValueError(f"Subgroup order q={q} does not divide p - 1 = {p - 1}")
        if g >= p:
            raise ValueError(f"Generator g={g} must satisfy 1 < g < p")
        if pow(g, q, p) != 1:
            raise ValueError(f"Generator g={g} does not have prime order q={q} modulo p={p}")
        return {"name": "custom", "p": p, "q": q, "g": g, "cofactor": (p - 1) // q}

    if group_name not in _NAMED_SAFE_GROUPS:
        raise ValueError(
            f"Unknown named group '{group_name}'; expected one of {sorted(_NAMED_SAFE_GROUPS)} or 'custom'"
        )
    spec = _NAMED_SAFE_GROUPS[group_name]
    p = int(spec["p"])
    q = int(spec["q"])
    g = int(spec["g"])
    # Runtime self-verification of group invariants
    _require_prime(p, "p")
    _require_prime(q, "q")
    if (p - 1) % q != 0 or pow(g, q, p) != 1 or g <= 1 or g >= p:
        raise ValueError(f"Internal group invariant failure for {group_name}")
    return {"name": group_name, "p": p, "q": q, "g": g, "cofactor": (p - 1) // q}


def _find_feldman_group_for_field_prime(q: int) -> tuple[int, int, int]:
    """Deterministically find smallest prime P = k*q + 1 and order-q generator g in Z_P*."""
    _require_prime(q, "p")
    if q < 3:
        raise ValueError(f"Feldman VSS requires odd prime field modulus >= 3, got {q}")
    for k in range(2, MAX_GROUP_SEARCH_K + 1, 2):
        P = k * q + 1
        if P.bit_length() > MAX_PRIME_BITS + 32:
            break
        ok, _ = is_prime_deterministic_miller_rabin(P)
        if not ok:
            continue
        # Find smallest h >= 2 such that g = h^k mod P != 1 (then ord(g) == q since q is prime)
        for h in range(2, min(P, 200)):
            g = pow(h, k, P)
            if g != 1 and pow(g, q, P) == 1:
                return P, g, k
    raise ValueError(
        f"Could not find Feldman group prime P = k*q + 1 within k <= {MAX_GROUP_SEARCH_K}; "
        "supply explicit 'group_modulus' (P) and 'generator' (g)."
    )


# ===========================================================================
# ACTION 1: rdp_privacy_accountant
# ===========================================================================
def _log_expm1(x: float) -> float:
    """Overflow/underflow-safe exact computation of log(exp(x) - 1) for x > 0."""
    if x <= 0.0:
        return -math.inf
    if x <= 0.7:
        return math.log(math.expm1(x))
    return x + math.log1p(-math.exp(-x))


def _rdp_gaussian(alpha: float, sigma: float, sensitivity: float = 1.0) -> float:
    sigma_eff = sigma / sensitivity
    return float(alpha / (2.0 * sigma_eff * sigma_eff))


def _rdp_laplace(alpha: float, scale: float, sensitivity: float = 1.0) -> float:
    """Exact closed-form Mironov (2017) Proposition 2 RDP for Laplace mechanism.

    Uses an exact cancellation-free Taylor series when alpha/lam < 0.05 (preserving
    full 53-bit relative precision even for huge scale lam) and overflow-safe
    log-sum-exp for moderate/large alpha/lam.
    """
    lam = scale / sensitivity
    if alpha / lam < 0.05:
        # Exact expansion: I - 1 = (a(a-1)/((2a-1)*lam^2)) * sum_{k=2}^{14} ((a-1)^{k-1} + (-1)^k a^{k-1}) / (k! * lam^{k-2})
        am1 = alpha - 1.0
        inv_lam = 1.0 / lam
        acc = 0.0
        fact = 1.0
        pow_am1 = am1
        pow_a = alpha
        inv_lam_pow = 1.0
        for k in range(2, 15):
            fact *= float(k)
            sign = 1.0 if (k % 2 == 0) else -1.0
            acc += ((pow_am1 + sign * pow_a) / fact) * inv_lam_pow
            pow_am1 *= am1
            pow_a *= alpha
            inv_lam_pow *= inv_lam
        delta_i = (alpha * am1 / ((2.0 * alpha - 1.0) * lam * lam)) * acc
        val = math.log1p(max(0.0, delta_i)) / am1
        return max(0.0, float(val))

    t1 = math.log(alpha / (2.0 * alpha - 1.0)) + (alpha - 1.0) / lam
    t2 = math.log((alpha - 1.0) / (2.0 * alpha - 1.0)) - alpha / lam
    diff = t2 - t1  # Always strictly negative for alpha > 1, lam > 0
    if diff < -745.0:
        log_sum = t1
    else:
        log_sum = t1 + math.log1p(math.exp(diff))
    val = log_sum / (alpha - 1.0)
    return max(0.0, float(val))


def _rdp_subsampled_gaussian_int(alpha: int, q: float, sigma: float) -> float:
    """Exact cancellation-free log-sum-exp binomial moment computation for integer order alpha >= 2.

    Uses the exact identity:
      A_alpha(q, sigma) = 1 + sum_{k=2}^{alpha} C(alpha, k) (1 - q)^{alpha - k} q^k * expm1(k(k-1)/(2*sigma^2))
      rho(alpha) = log(A_alpha) / (alpha - 1)
    Every summand k >= 2 is strictly positive, eliminating catastrophic cancellation at tiny q
    and preventing float64 overflow at large alpha or small sigma.
    """
    if q >= 1.0:
        return float(alpha / (2.0 * sigma * sigma))
    if q <= 0.0:
        return 0.0
    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    lg_a1 = math.lgamma(alpha + 1)
    inv_2s2 = 0.5 / (sigma * sigma)

    log_terms: list[float] = []
    for k in range(2, alpha + 1):
        ek = k * (k - 1) * inv_2s2
        log_c = lg_a1 - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        lt = log_c + (alpha - k) * log_1mq + k * log_q + _log_expm1(ek)
        if math.isfinite(lt):
            log_terms.append(lt)

    if not log_terms:
        return 0.0
    m = max(log_terms)
    acc = sum(math.exp(t - m) for t in log_terms)
    log_s = m + math.log(acc)
    if log_s <= 0.0:
        log_a = math.log1p(math.exp(log_s))
    else:
        log_a = log_s + math.log1p(math.exp(-log_s))
    return max(0.0, float(log_a / (alpha - 1)))


def _eval_sgm_log_integrand(z: np.ndarray, alpha: float, q: float, sigma: float) -> np.ndarray:
    """Evaluate log( (1/sqrt(2*pi)) * exp(-z^2/2) * ((1+u)^alpha - 1 - alpha*u) ) stably."""
    log_q = math.log(q)
    t = z / sigma - 0.5 / (sigma * sigma)
    log_qe_t = log_q + t
    out = np.full(z.shape, -np.inf, dtype=np.float64)
    log_gauss = -0.5 * math.log(2.0 * math.pi) - 0.5 * z * z

    # Regime 1: u = q*(exp(t) - 1) >> 1 (q*exp(t) > exp(25))
    big = log_qe_t > 25.0
    if np.any(big):
        lu = log_qe_t[big]
        log_g = alpha * lu
        ratio = alpha * np.exp((1.0 - alpha) * lu)
        safe = ratio < 1.0
        log_g = np.where(safe, log_g + np.log1p(-np.where(safe, ratio, 0.0)), log_g)
        out[big] = log_gauss[big] + log_g

    # Regime 2: moderate / small u
    rest = ~big
    if np.any(rest):
        t_r = t[rest]
        lqt_r = log_qe_t[rest]
        # Avoid exp(t) overflow when t > 40 but q is tiny so q*exp(t) <= exp(25)
        u = np.where(t_r > 40.0, np.exp(np.minimum(lqt_r, 25.0)) - q, q * np.expm1(np.minimum(t_r, 40.0)))
        small = np.abs(u) < 2e-2
        g = np.zeros_like(u)
        if np.any(small):
            us = u[small]
            c = 0.5 * alpha * (alpha - 1.0)
            term = c * us * us
            acc = term.copy()
            for k in range(3, 11):
                term = term * ((alpha - (k - 1.0)) / float(k)) * us
                acc += term
            g[small] = acc
        med = ~small
        if np.any(med):
            um = u[med]
            # Clamp log1p argument strictly > -1 for float safety
            g[med] = np.exp(alpha * np.log1p(np.maximum(um, -1.0 + 1e-15))) - 1.0 - alpha * um
        pos = g > 0.0
        vals = np.full_like(u, -np.inf)
        vals[pos] = log_gauss[rest][pos] + np.log(g[pos])
        out[rest] = vals
    return out


def _rdp_subsampled_gaussian_frac(alpha: float, q: float, sigma: float) -> float:
    """Convexity-subtracted log-space composite quadrature for fractional alpha > 1.

    Evaluates A_alpha - 1 = E_{z~N(0,1)}[(1 + u(z))^alpha - 1 - alpha*u(z)] >= 0,
    where u(z) = q*(exp(z/sigma - 1/(2*sigma^2)) - 1), resolving BOTH peaks z=0 and z=alpha/sigma.
    """
    if q >= 1.0:
        return float(alpha / (2.0 * sigma * sigma))
    if q <= 0.0:
        return 0.0

    peak2 = alpha / sigma
    z_lo = -14.0
    z_hi = max(14.0, peak2 + 14.0)

    segments: list[tuple[float, float, int]] = []
    if z_hi - z_lo <= 60.0:
        segments.append((z_lo, z_hi, 601))
    else:
        m1 = 16.0
        m2 = max(m1, peak2 - 16.0)
        segments.append((z_lo, m1, 301))
        if m2 > m1:
            segments.append((m1, m2, 201))
        segments.append((m2, peak2 + 16.0, 321))

    seg_logs: list[np.ndarray] = []
    for a_seg, b_seg, n_pts in segments:
        z = np.linspace(a_seg, b_seg, n_pts)
        dz = (b_seg - a_seg) / float(n_pts - 1)
        w = np.full(n_pts, dz, dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
        li = _eval_sgm_log_integrand(z, alpha, q, sigma)
        seg_logs.append(li + np.log(w))

    all_logs = np.concatenate(seg_logs)
    m = float(np.max(all_logs))
    if not math.isfinite(m):
        return 0.0
    log_s = m + math.log(float(np.sum(np.exp(all_logs - m))))
    if log_s <= 0.0:
        log_a = math.log1p(math.exp(log_s))
    else:
        log_a = log_s + math.log1p(math.exp(-log_s))
    return max(0.0, float(log_a / (alpha - 1.0)))


def _rdp_subsampled_gaussian(alpha: float, q: float, sigma: float, sensitivity: float = 1.0) -> tuple[float, str]:
    sigma_eff = sigma / sensitivity
    if q >= 1.0:
        return _rdp_gaussian(alpha, sigma_eff, 1.0), "exact_gaussian_q1"
    a_round = round(alpha)
    if a_round >= 2 and abs(alpha - float(a_round)) < 1e-12:
        return _rdp_subsampled_gaussian_int(int(a_round), q, sigma_eff), "exact_binomial_logsumexp"
    return _rdp_subsampled_gaussian_frac(alpha, q, sigma_eff), "exact_convexity_quadrature"


def _rdp_to_eps_balle2020(alpha: float, rdp: float, delta: float) -> float:
    """Exact Balle et al. (2020) Theorem 21 optimal conversion from (alpha, rdp)-RDP to (eps, delta)-DP."""
    eps = rdp + math.log((alpha - 1.0) / alpha) - (math.log(delta) + math.log(alpha)) / (alpha - 1.0)
    return max(0.0, float(eps))


def _rdp_to_eps_mironov2017(alpha: float, rdp: float, delta: float) -> float:
    """Standard Mironov (2017) Proposition 3 conversion from (alpha, rdp)-RDP to (eps, delta)-DP."""
    eps = rdp + math.log(1.0 / delta) / (alpha - 1.0)
    return max(0.0, float(eps))


def _parse_alphas(raw_alphas: Any, *, integer_orders_only: bool = False) -> list[float]:
    if raw_alphas is None:
        alphas = list(DEFAULT_RDP_ALPHAS)
    else:
        if not isinstance(raw_alphas, (list, tuple)) or len(raw_alphas) == 0:
            raise ValueError("Parameter 'alphas' must be a non-empty list of real orders > 1.0")
        if len(raw_alphas) > MAX_RDP_ALPHAS:
            raise ValueError(f"Parameter 'alphas' exceeds cap ({MAX_RDP_ALPHAS})")
        alphas = [
            _as_float(a, f"alphas[{i}]", min_val=1.0, max_val=MAX_RDP_ALPHA_VAL, strict_min=True)
            for i, a in enumerate(raw_alphas)
        ]
    if integer_orders_only:
        alphas = [float(round(a)) for a in alphas if round(a) >= 2 and abs(a - round(a)) < 1e-12]
        if not alphas:
            raise ValueError("No integer orders >= 2 available when 'integer_orders_only=True'")
    # Deduplicate and sort ascending
    uniq = sorted({round(a, 12): a for a in alphas}.values())
    return uniq


def _compute_rdp_curve(
    mechanism: str,
    alphas: list[float],
    *,
    sigma: float,
    q: float,
    sensitivity: float,
) -> tuple[list[float], list[str]]:
    vals: list[float] = []
    methods: list[str] = []
    if mechanism == "gaussian":
        for a in alphas:
            vals.append(_rdp_gaussian(a, sigma, sensitivity))
            methods.append("exact_gaussian_closed_form")
    elif mechanism == "laplace":
        for a in alphas:
            vals.append(_rdp_laplace(a, sigma, sensitivity))
            methods.append("exact_laplace_closed_form")
    elif mechanism == "subsampled_gaussian":
        for a in alphas:
            v, m = _rdp_subsampled_gaussian(a, q, sigma, sensitivity)
            vals.append(v)
            methods.append(m)
    else:
        raise ValueError(
            f"Unknown mechanism '{mechanism}'; expected 'gaussian', 'laplace', or 'subsampled_gaussian'"
        )
    return vals, methods


def _best_eps_from_composed_rdp(
    alphas: list[float],
    composed_rdp: list[float],
    delta: float,
) -> dict[str, Any]:
    balle_list = [_rdp_to_eps_balle2020(a, r, delta) for a, r in zip(alphas, composed_rdp)]
    mironov_list = [_rdp_to_eps_mironov2017(a, r, delta) for a, r in zip(alphas, composed_rdp)]
    idx_b = int(np.argmin(balle_list))
    idx_m = int(np.argmin(mironov_list))
    return {
        "balle_list": balle_list,
        "mironov_list": mironov_list,
        "eps_balle": balle_list[idx_b],
        "alpha_balle": alphas[idx_b],
        "rdp_balle": composed_rdp[idx_b],
        "eps_mironov": mironov_list[idx_m],
        "alpha_mironov": alphas[idx_m],
        "rdp_mironov": composed_rdp[idx_m],
    }


def _binary_search_min_sigma(
    *,
    mechanism: str,
    alphas: list[float],
    q: float,
    sensitivity: float,
    steps: int,
    delta: float,
    target_epsilon: float,
    conversion: str = "balle2020",
) -> dict[str, Any]:
    """Exact monotonic bisection for minimum sigma/scale achieving eps <= target_epsilon."""
    if conversion not in ("balle2020", "mironov2017"):
        raise ValueError(f"Unknown conversion '{conversion}'; expected 'balle2020' or 'mironov2017'")

    def eval_eps(sig: float) -> tuple[float, float]:
        per_step, _ = _compute_rdp_curve(mechanism, alphas, sigma=sig, q=q, sensitivity=sensitivity)
        composed = [steps * r for r in per_step]
        best = _best_eps_from_composed_rdp(alphas, composed, delta)
        if conversion == "balle2020":
            return best["eps_balle"], best["alpha_balle"]
        return best["eps_mironov"], best["alpha_mironov"]

    lo = 1e-4
    hi = 1.0
    eps_hi, _ = eval_eps(hi)
    expand_iters = 0
    while eps_hi > target_epsilon and hi < 1e7 and expand_iters < 40:
        lo = hi
        hi *= 2.0
        eps_hi, _ = eval_eps(hi)
        expand_iters += 1
    if eps_hi > target_epsilon:
        raise ValueError(
            f"Target epsilon={target_epsilon} is unachievable even at sigma={hi} (eps={eps_hi:.4g})"
        )

    eps_lo, _ = eval_eps(lo)
    shrink_iters = 0
    while eps_lo <= target_epsilon and lo > 1e-9 and shrink_iters < 30:
        hi = lo
        lo *= 0.5
        eps_lo, _ = eval_eps(lo)
        shrink_iters += 1

    iters = 0
    for it in range(1, MAX_SIGMA_SEARCH_ITERS + 1):
        iters = it
        mid = 0.5 * (lo + hi)
        eps_mid, _ = eval_eps(mid)
        if eps_mid <= target_epsilon:
            hi = mid
        else:
            lo = mid
        if (hi - lo) <= 1e-10 * max(1.0, hi):
            break

    achieved_eps, achieved_alpha = eval_eps(hi)
    gap = target_epsilon - achieved_eps
    return {
        "target_epsilon": target_epsilon,
        "delta": delta,
        "conversion": conversion,
        "min_sigma": hi,
        "achieved_epsilon": achieved_eps,
        "achieved_optimal_alpha": achieved_alpha,
        "epsilon_gap": gap,
        "iterations": iters,
        "target_satisfied": bool(achieved_eps <= target_epsilon + 1e-12),
    }


def solve_rdp_privacy_accountant(params: dict[str, Any]) -> dict[str, Any]:
    delta = _as_float(params.get("delta"), "delta", default=1e-5, min_val=0.0, max_val=1.0, strict_min=True, strict_max=True)
    integer_orders_only = _as_bool(params.get("integer_orders_only"), "integer_orders_only", default=False)
    alphas = _parse_alphas(params.get("alphas"), integer_orders_only=integer_orders_only)
    target_epsilon_raw = params.get("target_epsilon")
    target_epsilon = (
        _as_float(target_epsilon_raw, "target_epsilon", min_val=0.0, max_val=1e6, strict_min=True)
        if target_epsilon_raw is not None
        else None
    )
    conversion_for_search = _as_str(params.get("conversion_for_search"), "conversion_for_search", default="balle2020").lower()

    raw_mechs = params.get("mechanisms")
    if raw_mechs is not None:
        if not isinstance(raw_mechs, list) or len(raw_mechs) == 0:
            raise ValueError("Parameter 'mechanisms' must be a non-empty list of mechanism specs")
        if len(raw_mechs) > MAX_RDP_MECHANISMS:
            raise ValueError(f"Parameter 'mechanisms' exceeds cap ({MAX_RDP_MECHANISMS})")
        composed_rdp = [0.0] * len(alphas)
        total_steps = 0
        mech_summaries: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_mechs):
            if not isinstance(item, dict):
                raise ValueError(f"mechanisms[{idx}] must be an object")
            m_name = _as_str(item.get("mechanism"), f"mechanisms[{idx}].mechanism", default="gaussian").lower()
            m_sens = _as_float(item.get("sensitivity"), f"mechanisms[{idx}].sensitivity", default=1.0, min_val=1e-12, max_val=1e12)
            m_steps = _as_int(item.get("steps"), f"mechanisms[{idx}].steps", default=1, min_val=1, max_val=MAX_RDP_STEPS)
            sig_raw = _pick(item, "scale", "sigma") if m_name == "laplace" else item.get("sigma")
            m_sig = _as_float(sig_raw, f"mechanisms[{idx}].sigma", min_val=1e-6, max_val=1e9)
            m_q = _as_float(item.get("q"), f"mechanisms[{idx}].q", default=1.0, min_val=0.0, max_val=1.0, strict_min=True)
            step_rdp, _ = _compute_rdp_curve(m_name, alphas, sigma=m_sig, q=m_q, sensitivity=m_sens)
            for j in range(len(alphas)):
                composed_rdp[j] += m_steps * step_rdp[j]
            total_steps += m_steps
            mech_summaries.append(
                {"mechanism": m_name, "sigma": m_sig, "q": m_q, "sensitivity": m_sens, "steps": m_steps}
            )
        best = _best_eps_from_composed_rdp(alphas, composed_rdp, delta)
        balle_always_le = all(
            b <= m + 1e-12 for b, m in zip(best["balle_list"], best["mironov_list"])
        )
        rdp_nonneg = all(r >= -1e-15 for r in composed_rdp)
        rdp_monotone = all(
            composed_rdp[i + 1] >= composed_rdp[i] - 1e-12 for i in range(len(composed_rdp) - 1)
        )
        improvement = best["eps_mironov"] - best["eps_balle"]
        curve_preview = [
            {
                "alpha": a,
                "rdp_composed": r,
                "eps_balle2020": eb,
                "eps_mironov2017": em,
            }
            for a, r, eb, em in zip(alphas, composed_rdp, best["balle_list"], best["mironov_list"])
        ]
        verified = bool(balle_always_le and rdp_nonneg and rdp_monotone)
        return {
            "ok": True,
            "action": "rdp_privacy_accountant",
            "oracle": "differential_privacy_and_zk_oracle",
            "version": ORACLE_VERSION,
            "mechanism": "heterogeneous_composition",
            "mechanisms": mech_summaries,
            "total_steps": total_steps,
            "delta": delta,
            "num_orders": len(alphas),
            "alpha_range": [alphas[0], alphas[-1]],
            "balle2020": {
                "epsilon": best["eps_balle"],
                "optimal_alpha": best["alpha_balle"],
                "rdp_at_optimal_alpha": best["rdp_balle"],
                "delta": delta,
            },
            "mironov2017": {
                "epsilon": best["eps_mironov"],
                "optimal_alpha": best["alpha_mironov"],
                "rdp_at_optimal_alpha": best["rdp_mironov"],
                "delta": delta,
            },
            "epsilon_balle": best["eps_balle"],
            "epsilon_mironov": best["eps_mironov"],
            "optimal_alpha_balle": best["alpha_balle"],
            "optimal_alpha_mironov": best["alpha_mironov"],
            "balle_improvement_over_mironov": improvement,
            "balle_strictly_tighter": bool(improvement > 0.0),
            "balle_le_mironov_all_orders": balle_always_le,
            "rdp_monotone_in_alpha": rdp_monotone,
            "rdp_curve": curve_preview,
            "verified": verified,
        }

    mechanism = _as_str(params.get("mechanism"), "mechanism", default="gaussian").lower()
    sensitivity = _as_float(params.get("sensitivity"), "sensitivity", default=1.0, min_val=1e-12, max_val=1e12)
    steps = _as_int(params.get("steps"), "steps", default=1, min_val=1, max_val=MAX_RDP_STEPS)
    q = _as_float(params.get("q"), "q", default=1.0, min_val=0.0, max_val=1.0, strict_min=True)

    sig_raw = _pick(params, "scale", "sigma") if mechanism == "laplace" else _pick(params, "sigma", "noise_multiplier")
    if sig_raw is None and target_epsilon is not None:
        # Allow pure search mode when caller provides target_epsilon without initial sigma
        search_res = _binary_search_min_sigma(
            mechanism=mechanism,
            alphas=alphas,
            q=q,
            sensitivity=sensitivity,
            steps=steps,
            delta=delta,
            target_epsilon=target_epsilon,
            conversion=conversion_for_search,
        )
        sigma = float(search_res["min_sigma"])
    else:
        sigma = _as_float(sig_raw, "sigma", min_val=1e-6, max_val=1e9)
        search_res = (
            _binary_search_min_sigma(
                mechanism=mechanism,
                alphas=alphas,
                q=q,
                sensitivity=sensitivity,
                steps=steps,
                delta=delta,
                target_epsilon=target_epsilon,
                conversion=conversion_for_search,
            )
            if target_epsilon is not None
            else None
        )

    per_step_rdp, methods = _compute_rdp_curve(mechanism, alphas, sigma=sigma, q=q, sensitivity=sensitivity)
    composed_rdp = [steps * r for r in per_step_rdp]
    best = _best_eps_from_composed_rdp(alphas, composed_rdp, delta)

    balle_always_le = all(
        b <= m + 1e-12 for b, m in zip(best["balle_list"], best["mironov_list"])
    )
    rdp_nonneg = all(r >= -1e-15 for r in composed_rdp)
    rdp_monotone = all(
        per_step_rdp[i + 1] >= per_step_rdp[i] - 1e-12 for i in range(len(per_step_rdp) - 1)
    )
    improvement = best["eps_mironov"] - best["eps_balle"]
    curve = [
        {
            "alpha": a,
            "rdp_per_step": rp,
            "rdp_composed": rc,
            "eps_balle2020": eb,
            "eps_mironov2017": em,
            "method": meth,
        }
        for a, rp, rc, eb, em, meth in zip(
            alphas, per_step_rdp, composed_rdp, best["balle_list"], best["mironov_list"], methods
        )
    ]

    verified = bool(
        balle_always_le
        and rdp_nonneg
        and rdp_monotone
        and (search_res is None or search_res["target_satisfied"])
    )
    out: dict[str, Any] = {
        "ok": True,
        "action": "rdp_privacy_accountant",
        "oracle": "differential_privacy_and_zk_oracle",
        "version": ORACLE_VERSION,
        "mechanism": mechanism,
        "sigma": sigma,
        "sensitivity": sensitivity,
        "q": q if mechanism == "subsampled_gaussian" else 1.0,
        "steps": steps,
        "delta": delta,
        "num_orders": len(alphas),
        "alpha_range": [alphas[0], alphas[-1]],
        "balle2020": {
            "epsilon": best["eps_balle"],
            "optimal_alpha": best["alpha_balle"],
            "rdp_at_optimal_alpha": best["rdp_balle"],
            "delta": delta,
        },
        "mironov2017": {
            "epsilon": best["eps_mironov"],
            "optimal_alpha": best["alpha_mironov"],
            "rdp_at_optimal_alpha": best["rdp_mironov"],
            "delta": delta,
        },
        "epsilon_balle": best["eps_balle"],
        "epsilon_mironov": best["eps_mironov"],
        "optimal_alpha_balle": best["alpha_balle"],
        "optimal_alpha_mironov": best["alpha_mironov"],
        "balle_improvement_over_mironov": improvement,
        "balle_strictly_tighter": bool(improvement > 0.0),
        "balle_le_mironov_all_orders": balle_always_le,
        "rdp_monotone_in_alpha": rdp_monotone,
        "rdp_curve": curve,
        "verified": verified,
    }
    if search_res is not None:
        out["min_sigma_search"] = search_res
    return out


# ===========================================================================
# ACTION 2: dp_sgd_budget_planner
# ===========================================================================
def solve_dp_sgd_budget_planner(params: dict[str, Any]) -> dict[str, Any]:
    N = _as_int(_pick(params, "dataset_size", "N"), "dataset_size", min_val=1, max_val=MAX_DPSGD_DATASET)
    B = _as_int(_pick(params, "batch_size", "B"), "batch_size", min_val=1, max_val=N)
    E = _as_int(_pick(params, "epochs", "E"), "epochs", min_val=1, max_val=MAX_DPSGD_EPOCHS)
    sigma = _as_float(_pick(params, "noise_multiplier", "sigma"), "noise_multiplier", min_val=1e-6, max_val=1e9)
    C = _as_float(_pick(params, "clipping_norm", "C"), "clipping_norm", default=1.0, min_val=1e-12, max_val=1e12)
    delta = _as_float(params.get("delta"), "delta", default=1e-5, min_val=0.0, max_val=1.0, strict_min=True, strict_max=True)
    model_dim = _as_int(_pick(params, "model_dim", "d"), "model_dim", default=1, min_val=1, max_val=MAX_DPSGD_MODEL_DIM)

    default_spe = max(1, math.ceil(N / B))
    steps_per_epoch = _as_int(
        params.get("steps_per_epoch"),
        "steps_per_epoch",
        default=default_spe,
        min_val=1,
        max_val=MAX_RDP_STEPS // max(E, 1),
    )
    total_steps = E * steps_per_epoch
    if total_steps > MAX_RDP_STEPS:
        raise ValueError(f"Total DP-SGD steps ({total_steps}) exceeds resource cap ({MAX_RDP_STEPS})")

    q = float(B) / float(N)
    alphas = _parse_alphas(params.get("alphas"), integer_orders_only=False)
    per_step_rdp, _ = _compute_rdp_curve("subsampled_gaussian", alphas, sigma=sigma, q=q, sensitivity=1.0)

    # Determine epoch checkpoints (all epochs if E <= MAX_DPSGD_TRAJECTORY_POINTS, else evenly spaced including 1 & E)
    if E <= MAX_DPSGD_TRAJECTORY_POINTS:
        checkpoint_epochs = list(range(1, E + 1))
    else:
        grid = np.unique(np.round(np.linspace(1, E, MAX_DPSGD_TRAJECTORY_POINTS)).astype(int)).tolist()
        if 1 not in grid:
            grid.insert(0, 1)
        if E not in grid:
            grid.append(E)
        checkpoint_epochs = sorted(set(grid))

    trajectory: list[dict[str, Any]] = []
    for ep in checkpoint_epochs:
        t_ep = ep * steps_per_epoch
        comp = [t_ep * r for r in per_step_rdp]
        best = _best_eps_from_composed_rdp(alphas, comp, delta)
        trajectory.append(
            {
                "epoch": ep,
                "cumulative_steps": t_ep,
                "epsilon_balle": best["eps_balle"],
                "epsilon_mironov": best["eps_mironov"],
                "optimal_alpha": best["alpha_balle"],
                "rdp_at_optimal_alpha": best["rdp_balle"],
                "balle_improvement": best["eps_mironov"] - best["eps_balle"],
            }
        )

    final_pt = trajectory[-1]
    trajectory_monotone = all(
        trajectory[i + 1]["epsilon_balle"] >= trajectory[i]["epsilon_balle"] - 1e-12
        for i in range(len(trajectory) - 1)
    )
    balle_tighter_all = all(
        pt["epsilon_balle"] <= pt["epsilon_mironov"] + 1e-12 for pt in trajectory
    )

    # Utility-vs-Privacy SNR diagnostics
    summed_noise_std = sigma * C
    avg_noise_std = (sigma * C) / float(B)
    sqrt_d = math.sqrt(float(model_dim))
    total_l2_noise_norm = sqrt_d * avg_noise_std
    per_coord_snr = float(B) / sigma
    batch_l2_snr = float(B) / (sigma * sqrt_d)
    batch_l2_snr_db = 20.0 * math.log10(batch_l2_snr)
    noise_to_signal_var_ratio = (float(model_dim) * sigma * sigma) / (float(B) * float(B))
    eps_per_sqrt_step = final_pt["epsilon_balle"] / math.sqrt(float(total_steps))

    delta_safe = bool(delta < (1.0 / float(N)))

    # Optional target-epsilon budget planning
    target_eps_raw = params.get("target_epsilon")
    budget_planning: dict[str, Any] | None = None
    if target_eps_raw is not None:
        target_eps = _as_float(target_eps_raw, "target_epsilon", min_val=0.0, max_val=1e6, strict_min=True)
        # Exact max safe epochs in 0..E via evaluating per-epoch exact RDP
        max_safe_ep = 0
        lo_ep, hi_ep = 1, E
        while lo_ep <= hi_ep:
            mid_ep = (lo_ep + hi_ep) // 2
            comp_mid = [(mid_ep * steps_per_epoch) * r for r in per_step_rdp]
            eps_mid = _best_eps_from_composed_rdp(alphas, comp_mid, delta)["eps_balle"]
            if eps_mid <= target_eps + 1e-12:
                max_safe_ep = mid_ep
                lo_ep = mid_ep + 1
            else:
                hi_ep = mid_ep - 1

        min_sig_info = _binary_search_min_sigma(
            mechanism="subsampled_gaussian",
            alphas=alphas,
            q=q,
            sensitivity=1.0,
            steps=total_steps,
            delta=delta,
            target_epsilon=target_eps,
            conversion="balle2020",
        )
        budget_planning = {
            "target_epsilon": target_eps,
            "within_budget_at_final_epoch": bool(final_pt["epsilon_balle"] <= target_eps + 1e-12),
            "max_safe_epochs": max_safe_ep,
            "recommended_min_sigma_for_all_epochs": min_sig_info["min_sigma"],
            "achieved_epsilon_at_min_sigma": min_sig_info["achieved_epsilon"],
            "target_satisfied_at_min_sigma": min_sig_info["target_satisfied"],
        }

    verified = bool(
        trajectory_monotone
        and balle_tighter_all
        and (budget_planning is None or budget_planning["target_satisfied_at_min_sigma"])
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "dp_sgd_budget_planner",
        "oracle": "differential_privacy_and_zk_oracle",
        "version": ORACLE_VERSION,
        "dataset_size": N,
        "batch_size": B,
        "epochs": E,
        "sampling_rate_q": q,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "noise_multiplier": sigma,
        "clipping_norm": C,
        "model_dim": model_dim,
        "delta": delta,
        "delta_safe_lt_inv_N": delta_safe,
        "final_epsilon_balle": final_pt["epsilon_balle"],
        "final_epsilon_mironov": final_pt["epsilon_mironov"],
        "final_optimal_alpha": final_pt["optimal_alpha"],
        "final_balle_improvement": final_pt["balle_improvement"],
        "trajectory_monotone": trajectory_monotone,
        "epoch_trajectory": trajectory,
        "snr_diagnostics": {
            "per_example_clip_norm_C": C,
            "summed_grad_noise_std": summed_noise_std,
            "averaged_grad_noise_std": avg_noise_std,
            "total_l2_noise_norm": total_l2_noise_norm,
            "per_coord_snr": per_coord_snr,
            "batch_l2_snr": batch_l2_snr,
            "batch_l2_snr_db": batch_l2_snr_db,
            "noise_to_signal_variance_ratio": noise_to_signal_var_ratio,
            "epsilon_per_sqrt_step": eps_per_sqrt_step,
        },
        "verified": verified,
    }
    if budget_planning is not None:
        out["budget_planning"] = budget_planning
    return out


# ===========================================================================
# ACTION 3: r1cs_witness_and_underconstrained_audit
# ===========================================================================
def _parse_r1cs_matrix(raw_mat: Any, name: str, n_vars: int, p: int) -> list[list[int]]:
    """Parse dense OR sparse R1CS constraint matrix into exact m x n_vars int matrix mod p."""
    if not isinstance(raw_mat, list):
        raise ValueError(f"R1CS matrix '{name}' must be a list of constraint rows")
    if len(raw_mat) > MAX_R1CS_CONSTRAINTS:
        raise ValueError(f"R1CS matrix '{name}' exceeds constraint cap ({MAX_R1CS_CONSTRAINTS})")
    rows: list[list[int]] = []
    for i, row in enumerate(raw_mat):
        vec = [0] * n_vars
        if isinstance(row, dict):
            for k, v in row.items():
                col = _as_int(int(k) if isinstance(k, str) and k.strip().isdigit() else k, f"{name}[{i}].col", min_val=0, max_val=n_vars - 1)
                coeff = _as_bigint(v, f"{name}[{i}][{col}]") % p
                vec[col] = (vec[col] + coeff) % p
        elif isinstance(row, list):
            if len(row) == n_vars and (len(row) == 0 or not isinstance(row[0], (list, tuple))):
                for j, v in enumerate(row):
                    vec[j] = _as_bigint(v, f"{name}[{i}][{j}]") % p
            elif all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in row):
                for pair in row:
                    col = _as_int(pair[0], f"{name}[{i}].col", min_val=0, max_val=n_vars - 1)
                    coeff = _as_bigint(pair[1], f"{name}[{i}][{col}]") % p
                    vec[col] = (vec[col] + coeff) % p
            else:
                raise ValueError(
                    f"R1CS row {name}[{i}] has length {len(row)} != num_variables ({n_vars}) "
                    "and is not a sparse [col, val] pair list"
                )
        else:
            raise ValueError(f"R1CS row {name}[{i}] must be a list or dict, got {type(row).__name__}")
        rows.append(vec)
    return rows


def _eval_r1cs_constraints(
    A: list[list[int]],
    B: list[list[int]],
    C: list[list[int]],
    z: list[int],
    p: int,
) -> tuple[list[int], list[int], list[int], list[dict[str, Any]]]:
    a_dots: list[int] = []
    b_dots: list[int] = []
    c_dots: list[int] = []
    failed: list[dict[str, Any]] = []
    n_vars = len(z)
    for i in range(len(A)):
        row_a, row_b, row_c = A[i], B[i], C[i]
        az = 0
        bz = 0
        cz = 0
        for j in range(n_vars):
            zj = z[j]
            if row_a[j]:
                az += row_a[j] * zj
            if row_b[j]:
                bz += row_b[j] * zj
            if row_c[j]:
                cz += row_c[j] * zj
        az %= p
        bz %= p
        cz %= p
        res = (az * bz - cz) % p
        a_dots.append(az)
        b_dots.append(bz)
        c_dots.append(cz)
        if res != 0:
            failed.append(
                {
                    "constraint_index": i,
                    "a_dot_z": _int_or_str(az),
                    "b_dot_z": _int_or_str(bz),
                    "c_dot_z": _int_or_str(cz),
                    "residual": _int_or_str(res),
                }
            )
    return a_dots, b_dots, c_dots, failed


def solve_r1cs_witness_and_underconstrained_audit(params: dict[str, Any]) -> dict[str, Any]:
    raw_p = _pick(params, "p", "prime", "modulus")
    p = _as_bigint(raw_p, "p", min_val=2, max_bits=MAX_PRIME_BITS)
    _require_prime(p, "p")

    raw_z = _pick(params, "z", "witness")
    if not isinstance(raw_z, list) or len(raw_z) == 0:
        raise ValueError("Witness vector 'z' must be a non-empty list of field elements")
    if len(raw_z) > MAX_R1CS_VARIABLES:
        raise ValueError(f"Witness length {len(raw_z)} exceeds cap ({MAX_R1CS_VARIABLES})")
    n_vars = len(raw_z)
    z = [_as_bigint(v, f"z[{j}]") % p for j, v in enumerate(raw_z)]

    require_z0_one = _as_bool(params.get("require_z0_one"), "require_z0_one", default=True)
    z0_is_one = bool(z[0] == 1)
    if require_z0_one and not z0_is_one:
        raise ValueError(f"R1CS constant wire z[0] must equal 1 (mod p), got {z[0]}")

    raw_A = params.get("A")
    raw_B = params.get("B")
    raw_C = params.get("C")
    if raw_A is None or raw_B is None or raw_C is None:
        raise ValueError("R1CS audit requires all three constraint matrices 'A', 'B', and 'C'")

    A = _parse_r1cs_matrix(raw_A, "A", n_vars, p)
    B = _parse_r1cs_matrix(raw_B, "B", n_vars, p)
    C = _parse_r1cs_matrix(raw_C, "C", n_vars, p)
    m = len(A)
    if len(B) != m or len(C) != m:
        raise ValueError(
            f"R1CS matrices A, B, C must have equal constraint count; got len(A)={m}, len(B)={len(B)}, len(C)={len(C)}"
        )

    # Parse public/private index partition (wire 0 is always constant-1 wire)
    raw_pub = params.get("public_indices")
    raw_num_pub = params.get("num_public")
    if raw_pub is not None:
        if not isinstance(raw_pub, list):
            raise ValueError("Parameter 'public_indices' must be a list of column indices")
        pub_set: set[int] = set()
        for idx_i, col in enumerate(raw_pub):
            c_int = _as_int(col, f"public_indices[{idx_i}]", min_val=1, max_val=n_vars - 1)
            pub_set.add(c_int)
        public_indices = sorted(pub_set)
    elif raw_num_pub is not None:
        num_pub = _as_int(raw_num_pub, "num_public", min_val=0, max_val=max(0, n_vars - 1))
        public_indices = list(range(1, 1 + num_pub))
    else:
        public_indices = []

    fixed_set = {0} | set(public_indices)
    private_indices = [j for j in range(1, n_vars) if j not in fixed_set]
    n_priv = len(private_indices)

    # 1. Exact arbitrary-precision constraint verification
    a_dots, b_dots, _c_dots, failed_constraints = _eval_r1cs_constraints(A, B, C, z, p)
    all_satisfied = (len(failed_constraints) == 0) and z0_is_one

    # 2. Exact Jacobian matrix J_priv over F_p:
    #    d/dz_j [(A_i.z)(B_i.z) - (C_i.z)] = A_{i,j}*(B_i.z) + (A_i.z)*B_{i,j} - C_{i,j} (mod p)
    J_priv: list[list[int]] = []
    for i in range(m):
        row_a, row_b, row_c = A[i], B[i], C[i]
        az_i, bz_i = a_dots[i], b_dots[i]
        j_row = [
            (row_a[col] * bz_i + az_i * row_b[col] - row_c[col]) % p
            for col in private_indices
        ]
        J_priv.append(j_row)

    # Identify completely unused private signals & zero-Jacobian columns
    unused_priv: list[int] = []
    zero_jac_priv: list[int] = []
    for local_idx, col in enumerate(private_indices):
        used = any(A[i][col] != 0 or B[i][col] != 0 or C[i][col] != 0 for i in range(m))
        if not used:
            unused_priv.append(col)
        if all(J_priv[i][local_idx] == 0 for i in range(m)):
            zero_jac_priv.append(col)

    # Exact modular Gaussian elimination over F_p
    jac_rank, pivot_local, free_local, null_basis_local = _nullspace_basis_mod_p(J_priv, n_priv, p)
    null_dim = n_priv - jac_rank
    pivot_priv_indices = [private_indices[i] for i in pivot_local]
    free_priv_indices = [private_indices[i] for i in free_local]

    # Verify every basis vector actually satisfies J_priv * v == 0 (mod p)
    nullspace_algebraically_verified = True
    full_null_basis: list[list[int]] = []
    for v_loc in null_basis_local:
        for i in range(m):
            dot = sum(J_priv[i][k] * v_loc[k] for k in range(n_priv)) % p
            if dot != 0:
                nullspace_algebraically_verified = False
        full_delta = [0] * n_vars
        for k, col in enumerate(private_indices):
            full_delta[col] = v_loc[k]
        full_null_basis.append(full_delta)

    # 3. Constructive alternate-witness search (ONLY meaningful when witness z satisfies R1CS)
    alt_witness: list[int] | None = None
    alt_method: str | None = None
    if all_satisfied and n_priv > 0:
        # Strategy A: Exact linear nullspace directions where quadratic term (A_i.Delta)*(B_i.Delta) == 0
        for delta_vec in full_null_basis:
            quad_zero = True
            for i in range(m):
                ad = sum(A[i][j] * delta_vec[j] for j in range(n_vars)) % p
                bd = sum(B[i][j] * delta_vec[j] for j in range(n_vars)) % p
                if (ad * bd) % p != 0:
                    quad_zero = False
                    break
            if quad_zero:
                cand = [(z[j] + delta_vec[j]) % p for j in range(n_vars)]
                if cand != z:
                    _, _, _, f_alt = _eval_r1cs_constraints(A, B, C, cand, p)
                    if len(f_alt) == 0:
                        alt_witness = cand
                        alt_method = "nullspace_linear"
                        break

        # Strategy B: Single-wire exact Vieta quadratic flip F_i(z + t*e_j) = t*J_{i,j} + t^2*(A_{i,j}*B_{i,j}) == 0
        if alt_witness is None:
            for local_idx, col in enumerate(private_indices):
                t_cand: int | None = None
                consistent = True
                for i in range(m):
                    q_coeff = (A[i][col] * B[i][col]) % p
                    l_coeff = J_priv[i][local_idx]
                    if q_coeff == 0 and l_coeff == 0:
                        continue
                    if q_coeff == 0 and l_coeff != 0:
                        consistent = False
                        break
                    # Need q_coeff * t == -l_coeff (mod p) with t != 0
                    t_i = ((-l_coeff) * pow(q_coeff, -1, p)) % p
                    if t_i == 0:
                        consistent = False
                        break
                    if t_cand is None:
                        t_cand = t_i
                    elif t_cand != t_i:
                        consistent = False
                        break
                if consistent and t_cand is not None and t_cand != 0:
                    cand = list(z)
                    cand[col] = (cand[col] + t_cand) % p
                    if cand != z:
                        _, _, _, f_alt = _eval_r1cs_constraints(A, B, C, cand, p)
                        if len(f_alt) == 0:
                            alt_witness = cand
                            alt_method = "single_wire_vieta_quadratic"
                            break

        # Strategy C: Univariate-quadratic Vieta flip + exact F_p linear propagation on remaining private wires
        # Catches missing-booleanity bugs (e.g., b0*(b0-1)=0 & b0 + 2*b1 = out where b1*(b1-1)=0 is forgotten!)
        if alt_witness is None and n_priv <= 32:
            for local_idx, col in enumerate(private_indices):
                # Find any constraint i that is quadratic in `col` alone (no other private wire in A_i, B_i, C_i)
                other_priv = [c for c in private_indices if c != col]
                if not other_priv:
                    continue
                for i in range(m):
                    q_coeff = (A[i][col] * B[i][col]) % p
                    if q_coeff == 0:
                        continue
                    touches_other = any(
                        A[i][oc] != 0 or B[i][oc] != 0 or C[i][oc] != 0 for oc in other_priv
                    )
                    if touches_other:
                        continue
                    l_coeff = J_priv[i][local_idx]
                    t_flip = ((-l_coeff) * pow(q_coeff, -1, p)) % p
                    if t_flip == 0:
                        continue
                    # Fix z[col] -> (z[col] + t_flip) mod p, and solve linear system over remaining private wires
                    # on constraints that are linear in `other_priv` (at least one of A_r, B_r has zero on other_priv)
                    z_base = list(z)
                    z_base[col] = (z_base[col] + t_flip) % p
                    lin_rows: list[list[int]] = []
                    for r in range(m):
                        if r == i:
                            continue
                        a_has = any(A[r][oc] != 0 for oc in other_priv)
                        b_has = any(B[r][oc] != 0 for oc in other_priv)
                        if a_has and b_has:
                            continue
                        # Evaluate constant parts (from fixed wires + flipped col)
                        a_const = sum(A[r][fc] * z_base[fc] for fc in (fixed_set | {col})) % p
                        b_const = sum(B[r][fc] * z_base[fc] for fc in (fixed_set | {col})) % p
                        c_const = sum(C[r][fc] * z_base[fc] for fc in (fixed_set | {col})) % p
                        # Linear coeff of oc: A[r][oc]*b_const + a_const*B[r][oc] - C[r][oc]
                        row_coeffs = [
                            (A[r][oc] * b_const + a_const * B[r][oc] - C[r][oc]) % p
                            for oc in other_priv
                        ]
                        rhs_val = (c_const - a_const * b_const) % p
                        if any(v != 0 for v in row_coeffs) or rhs_val != 0:
                            lin_rows.append(row_coeffs + [rhs_val])
                    if not lin_rows:
                        continue
                    n_other = len(other_priv)
                    aug_rref, aug_pivs = _rref_mod_p(lin_rows, p)
                    # Check consistency (no pivot in augmented RHS column n_other)
                    if n_other in aug_pivs:
                        continue
                    # Construct a particular solution (setting any free variables to their original z values)
                    sol_other = [z[oc] for oc in other_priv]
                    piv_set_o = set(aug_pivs)
                    free_o = [idx_o for idx_o in range(n_other) if idx_o not in piv_set_o]
                    for r_idx, p_col in enumerate(aug_pivs):
                        val_rhs = aug_rref[r_idx][n_other]
                        for fo in free_o:
                            val_rhs = (val_rhs - aug_rref[r_idx][fo] * sol_other[fo]) % p
                        sol_other[p_col] = val_rhs
                    cand = list(z_base)
                    for oc, sval in zip(other_priv, sol_other):
                        cand[oc] = sval % p
                    if cand != z:
                        _, _, _, f_alt = _eval_r1cs_constraints(A, B, C, cand, p)
                        if len(f_alt) == 0:
                            alt_witness = cand
                            alt_method = "vieta_flip_with_linear_propagation"
                            break
                if alt_witness is not None:
                    break

    underconstrained_reasons: list[str] = []
    if unused_priv:
        underconstrained_reasons.append(f"unused_private_signals:{unused_priv}")
    if zero_jac_priv:
        underconstrained_reasons.append(f"zero_jacobian_private_signals:{zero_jac_priv}")
    if null_dim > 0:
        underconstrained_reasons.append(
            f"jacobian_rank_deficient:rank={jac_rank}<n_private={n_priv},nullspace_dim={null_dim}"
        )
    if alt_witness is not None:
        underconstrained_reasons.append(f"constructive_alternate_witness_found:{alt_method}")

    underconstrained_detected = bool(
        len(unused_priv) > 0
        or len(zero_jac_priv) > 0
        or null_dim > 0
        or alt_witness is not None
    )

    if not all_satisfied:
        audit_status = "unsatisfied_witness"
    elif underconstrained_detected:
        audit_status = "underconstrained"
    else:
        audit_status = "sound_locally_determined"

    alt_public_match = (
        all(alt_witness[k] == z[k] for k in fixed_set) if alt_witness is not None else False
    )
    alt_distinct = (alt_witness != z) if alt_witness is not None else False

    out: dict[str, Any] = {
        "ok": True,
        "action": "r1cs_witness_and_underconstrained_audit",
        "oracle": "differential_privacy_and_zk_oracle",
        "version": ORACLE_VERSION,
        "prime_modulus": _int_or_str(p),
        "prime_modulus_str": str(p),
        "prime_bit_length": p.bit_length(),
        "prime_verified": True,
        "num_constraints": m,
        "num_variables": n_vars,
        "public_indices": public_indices,
        "private_indices": private_indices,
        "z0_is_one": z0_is_one,
        "all_constraints_satisfied": all_satisfied,
        "satisfied_count": m - len(failed_constraints),
        "failed_count": len(failed_constraints),
        "failed_constraints": failed_constraints[:32],
        "jacobian_audit": {
            "jacobian_rank": jac_rank,
            "expected_full_rank": n_priv,
            "nullspace_dimension": null_dim,
            "pivot_private_indices": pivot_priv_indices,
            "free_private_indices": free_priv_indices,
            "unused_private_indices": unused_priv,
            "zero_jacobian_private_indices": zero_jac_priv,
            "nullspace_algebraically_verified": nullspace_algebraically_verified,
            "nullspace_basis_preview": [
                [_int_or_str(v) for v in vec] for vec in full_null_basis
            ],
        },
        "underconstrained_detected": underconstrained_detected,
        "underconstrained_reasons": underconstrained_reasons,
        "alternate_witness_found": alt_witness is not None,
        "alternate_witness_method": alt_method,
        "alternate_witness": [_int_or_str(v) for v in alt_witness] if alt_witness is not None else None,
        "alternate_witness_verified": bool(alt_witness is not None and alt_public_match and alt_distinct),
        "alternate_witness_public_match": alt_public_match,
        "alternate_witness_distinct": alt_distinct,
        "audit_status": audit_status,
        "sound_and_satisfied": bool(all_satisfied and not underconstrained_detected and nullspace_algebraically_verified),
        "verified": bool(all_satisfied and not underconstrained_detected and nullspace_algebraically_verified),
    }
    return out


# ===========================================================================
# ACTION 4: shamir_feldman_vss_verify
# ===========================================================================
def _eval_poly_mod(coeffs: list[int], x: int, q: int) -> int:
    """Exact Horner evaluation of sum_{j=0}^{d} coeffs[j] * x^j mod q."""
    acc = 0
    xm = x % q
    for c in reversed(coeffs):
        acc = (acc * xm + c) % q
    return acc


def _lagrange_interpolate_at_zero(points: Sequence[tuple[int, int]], q: int) -> int:
    """Exact Lagrange interpolation f(0) mod q from distinct x-coordinates in F_q."""
    if not points:
        raise ValueError("Cannot Lagrange-interpolate from empty point set")
    xs = [pt[0] % q for pt in points]
    if len(set(xs)) != len(xs):
        raise ValueError("Duplicate x-coordinates modulo q in Lagrange interpolation")
    acc = 0
    k = len(points)
    for i in range(k):
        xi, yi = xs[i], points[i][1] % q
        num = 1
        den = 1
        for j in range(k):
            if i == j:
                continue
            xj = xs[j]
            num = (num * (-xj)) % q
            den = (den * (xi - xj)) % q
        lam_i = (num * pow(den, -1, q)) % q
        acc = (acc + yi * lam_i) % q
    return acc


def _lagrange_poly_coeffs_mod(points: Sequence[tuple[int, int]], q: int) -> list[int]:
    """Construct exact unique degree <= (k-1) polynomial coefficients [c_0, ..., c_{k-1}] over F_q."""
    k = len(points)
    xs = [pt[0] % q for pt in points]
    if len(set(xs)) != k:
        raise ValueError("Duplicate x-coordinates modulo q in polynomial interpolation")
    res = [0] * k
    for i in range(k):
        xi, yi = xs[i], points[i][1] % q
        basis = [1]
        den = 1
        for j in range(k):
            if i == j:
                continue
            xj = xs[j]
            # Multiply basis by (X - xj)
            new_basis = [0] * (len(basis) + 1)
            for idx, coeff in enumerate(basis):
                new_basis[idx] = (new_basis[idx] - coeff * xj) % q
                new_basis[idx + 1] = (new_basis[idx + 1] + coeff) % q
            basis = new_basis
            den = (den * (xi - xj)) % q
        scale = (yi * pow(den, -1, q)) % q
        for idx, coeff in enumerate(basis):
            res[idx] = (res[idx] + coeff * scale) % q
    return res


def _feldman_verify_share(x: int, y: int, commitments: list[int], q: int, P: int, g: int) -> tuple[bool, int, int]:
    lhs = pow(g, y % q, P)
    rhs = 1
    x_pow = 1
    xm = x % q
    for cj in commitments:
        rhs = (rhs * pow(cj, x_pow, P)) % P
        x_pow = (x_pow * xm) % q
    return (lhs == rhs), lhs, rhs


def solve_shamir_feldman_vss_verify(params: dict[str, Any]) -> dict[str, Any]:
    # 1. Resolve Shamir prime field F_q and Feldman multiplicative group (P, q, g)
    raw_q = _pick(params, "p", "field_prime", "q")
    raw_P = _pick(params, "group_modulus", "P")
    raw_g = _pick(params, "generator", "g")
    group_name = params.get("group")

    if raw_P is not None or raw_g is not None:
        if raw_q is None or raw_P is None or raw_g is None:
            raise ValueError("Explicit Feldman group requires all of 'p' (field prime q), 'group_modulus' (P), and 'generator' (g)")
        q = _as_bigint(raw_q, "p", min_val=3)
        P = _as_bigint(raw_P, "group_modulus", min_val=5)
        g = _as_bigint(raw_g, "generator", min_val=2)
        _require_prime(q, "p")
        _require_prime(P, "group_modulus")
        if (P - 1) % q != 0:
            raise ValueError(f"Field prime q={q} does not divide P - 1 = {P - 1}")
        if g >= P or pow(g, q, P) != 1:
            raise ValueError(f"Generator g={g} does not have prime order q={q} modulo P={P}")
        group_label = "custom"
    elif raw_q is not None:
        q = _as_bigint(raw_q, "p", min_val=3)
        P, g, _k = _find_feldman_group_for_field_prime(q)
        group_label = f"derived_from_q_{q.bit_length()}bit"
    else:
        g_name = _as_str(group_name, "group", default="safe_64")
        grp = _resolve_schnorr_group({"group": g_name}, default_group="safe_64")
        P, q, g = grp["p"], grp["q"], grp["g"]
        group_label = grp["name"]

    raw_shares = params.get("shares")
    raw_commitments = params.get("commitments")
    max_subsets = _as_int(params.get("max_subsets_to_verify"), "max_subsets_to_verify", default=20, min_val=1, max_val=MAX_SHAMIR_SUBSETS)

    expected_secret: int | None = None
    dealt_coeffs: list[int] | None = None

    if raw_shares is not None:
        if not isinstance(raw_shares, list) or len(raw_shares) == 0:
            raise ValueError("Parameter 'shares' must be a non-empty list")
        if len(raw_shares) > MAX_SHAMIR_SHARES:
            raise ValueError(f"Number of shares {len(raw_shares)} exceeds cap ({MAX_SHAMIR_SHARES})")
        shares_xy: list[tuple[int, int]] = []
        seen_x: set[int] = set()
        for idx, item in enumerate(raw_shares):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                xi = _as_bigint(item[0], f"shares[{idx}][0]", min_val=1) % q
                yi = _as_bigint(item[1], f"shares[{idx}][1]") % q
            elif isinstance(item, dict):
                xi = _as_bigint(item.get("x"), f"shares[{idx}].x", min_val=1) % q
                yi = _as_bigint(_pick(item, "y", "s", "value"), f"shares[{idx}].y") % q
            else:
                raise ValueError(f"shares[{idx}] must be [x, y] or {{x, y}}")
            if xi == 0:
                raise ValueError(f"Share x-coordinate must be nonzero mod q (x=0 is the secret!)")
            if xi in seen_x:
                raise ValueError(f"Duplicate share x-coordinate {xi} mod q")
            seen_x.add(xi)
            shares_xy.append((xi, yi))
        n = len(shares_xy)
        if raw_commitments is not None:
            if not isinstance(raw_commitments, list) or len(raw_commitments) == 0:
                raise ValueError("Parameter 'commitments' must be a non-empty list of group elements")
            commitments = [_as_bigint(c, f"commitments[{j}]", min_val=1) % P for j, c in enumerate(raw_commitments)]
            for j, cj in enumerate(commitments):
                if cj <= 0 or cj >= P or pow(cj, q, P) != 1:
                    raise ValueError(f"Commitment commitments[{j}]={cj} is not in the prime-order-q subgroup mod P")
            t = _as_int(_pick(params, "threshold", "t"), "threshold", default=len(commitments), min_val=1, max_val=n)
            if len(commitments) != t:
                raise ValueError(f"Commitment count ({len(commitments)}) must match threshold t ({t})")
        else:
            t = _as_int(_pick(params, "threshold", "t"), "threshold", min_val=1, max_val=n)
            # Reconstruct commitments from first t shares if caller omitted commitments
            poly_c = _lagrange_poly_coeffs_mod(shares_xy[:t], q)
            commitments = [pow(g, cj, P) for cj in poly_c]
        raw_exp = _pick(params, "expected_secret", "secret", "secret_val")
        if raw_exp is not None:
            expected_secret = _as_bigint(raw_exp, "secret") % q
    else:
        t = _as_int(_pick(params, "threshold", "t"), "threshold", default=3, min_val=1, max_val=MAX_SHAMIR_SHARES)
        n = _as_int(_pick(params, "num_shares", "n"), "num_shares", default=max(5, t), min_val=t, max_val=MAX_SHAMIR_SHARES)
        if n >= q:
            raise ValueError(f"num_shares ({n}) must be strictly less than field prime q ({q})")
        raw_sec = _pick(params, "secret", "secret_val", "s")
        secret_int = _as_bigint(raw_sec, "secret", default=123456789 % q) % q
        expected_secret = secret_int

        raw_coeffs = params.get("coefficients")
        if raw_coeffs is not None:
            if not isinstance(raw_coeffs, list) or len(raw_coeffs) != t - 1:
                raise ValueError(f"Parameter 'coefficients' must have exact length threshold - 1 ({t - 1})")
            higher = [_as_bigint(c, f"coefficients[{j}]") % q for j, c in enumerate(raw_coeffs)]
        else:
            seed = _as_int(params.get("seed"), "seed", default=2026)
            higher = []
            for j in range(1, t):
                cj = _sha256_expand_int(
                    b"SHAMIR-FELDMAN-COEFF-V1",
                    [str(seed).encode("ascii"), str(q).encode("ascii"), str(j).encode("ascii"), str(secret_int).encode("ascii")],
                    q - 1,
                ) + 1  # Nonzero higher coefficient guarantees exact degree t - 1
                higher.append(cj % q)
        dealt_coeffs = [secret_int] + higher
        commitments = [pow(g, cj, P) for cj in dealt_coeffs]
        shares_xy = [(i, _eval_poly_mod(dealt_coeffs, i, q)) for i in range(1, n + 1)]

        # Optional deterministic cheating-share injection for VSS detection verification
        corrupt_spec = params.get("corrupt_shares")
        if corrupt_spec is not None:
            corrupt_map: dict[int, tuple[str, int]] = {}
            if isinstance(corrupt_spec, dict):
                for k_raw, v_raw in corrupt_spec.items():
                    xk = _as_int(int(k_raw) if isinstance(k_raw, str) and k_raw.strip().isdigit() else k_raw, "corrupt_shares.key", min_val=1, max_val=n)
                    if isinstance(v_raw, dict):
                        if "new_y" in v_raw:
                            corrupt_map[xk] = ("set", _as_bigint(v_raw["new_y"], "new_y") % q)
                        else:
                            corrupt_map[xk] = ("delta", _as_bigint(v_raw.get("delta", 1), "delta") % q)
                    else:
                        corrupt_map[xk] = ("delta", _as_bigint(v_raw, f"corrupt_shares[{xk}]") % q)
            elif isinstance(corrupt_spec, list):
                for idx, entry in enumerate(corrupt_spec):
                    if not isinstance(entry, dict):
                        raise ValueError(f"corrupt_shares[{idx}] must be an object with 'x' and 'delta'/'new_y'")
                    xk = _as_int(entry.get("x"), f"corrupt_shares[{idx}].x", min_val=1, max_val=n)
                    if "new_y" in entry:
                        corrupt_map[xk] = ("set", _as_bigint(entry["new_y"], f"corrupt_shares[{idx}].new_y") % q)
                    else:
                        corrupt_map[xk] = ("delta", _as_bigint(entry.get("delta", 1), f"corrupt_shares[{idx}].delta") % q)
            else:
                raise ValueError("Parameter 'corrupt_shares' must be a dict or list of objects")

            mutated: list[tuple[int, int]] = []
            for xi, yi in shares_xy:
                if xi in corrupt_map:
                    mode_c, val_c = corrupt_map[xi]
                    yi = val_c if mode_c == "set" else (yi + val_c) % q
                mutated.append((xi, yi))
            shares_xy = mutated

    # 2. Feldman VSS verification for EVERY share: g^{s_i} == prod_{j=0}^{t-1} C_j^{x_i^j mod q} (mod P)
    share_reports: list[dict[str, Any]] = []
    valid_shares: list[tuple[int, int]] = []
    corrupted_shares: list[tuple[int, int]] = []
    for xi, yi in shares_xy:
        ok_f, lhs, rhs = _feldman_verify_share(xi, yi, commitments, q, P, g)
        share_reports.append(
            {
                "x": _int_or_str(xi),
                "y": _int_or_str(yi),
                "feldman_lhs": _int_or_str(lhs),
                "feldman_rhs": _int_or_str(rhs),
                "feldman_valid": ok_f,
            }
        )
        if ok_f:
            valid_shares.append((xi, yi))
        else:
            corrupted_shares.append((xi, yi))

    valid_ids = [pt[0] for pt in valid_shares]
    corrupted_ids = [pt[0] for pt in corrupted_shares]
    all_shares_valid = len(corrupted_shares) == 0

    # 3. Exact Shamir Lagrange reconstruction over t-subsets of Feldman-verified valid shares
    subset_checks: list[dict[str, Any]] = []
    reconstructed_secret: int | None = None
    honest_reconstruction_exact = False
    if len(valid_shares) >= t:
        for comb in itertools.islice(itertools.combinations(valid_shares, t), max_subsets):
            rec = _lagrange_interpolate_at_zero(comb, q)
            if reconstructed_secret is None:
                reconstructed_secret = rec
            matches_ref = rec == (expected_secret if expected_secret is not None else reconstructed_secret)
            commitment_matches = pow(g, rec, P) == commitments[0]
            subset_checks.append(
                {
                    "share_ids": [pt[0] for pt in comb],
                    "reconstructed_secret": _int_or_str(rec),
                    "matches_secret": matches_ref,
                    "matches_C0_commitment": commitment_matches,
                }
            )
        honest_reconstruction_exact = all(
            c["matches_secret"] and c["matches_C0_commitment"] for c in subset_checks
        )

    # 4. If corrupted shares exist, explicitly demonstrate that raw Shamir with a corrupted share fails
    corrupted_subset_demo: dict[str, Any] | None = None
    if corrupted_shares and len(valid_shares) >= t - 1:
        bad_subset = [corrupted_shares[0]] + valid_shares[: t - 1]
        bad_rec = _lagrange_interpolate_at_zero(bad_subset, q)
        ref_sec = expected_secret if expected_secret is not None else reconstructed_secret
        corrupted_subset_demo = {
            "share_ids": [pt[0] for pt in bad_subset],
            "corrupted_share_x": corrupted_shares[0][0],
            "raw_lagrange_secret": _int_or_str(bad_rec),
            "matches_true_secret": bool(ref_sec is not None and bad_rec == ref_sec),
            "matches_C0_commitment": bool(pow(g, bad_rec, P) == commitments[0]),
        }

    # 5. Constructive Information-Theoretic (t - 1) Undeterminability Proof
    t_minus_1_proof: dict[str, Any]
    if t == 1:
        t_minus_1_proof = {
            "applicable": False,
            "proved": True,
            "note": "Threshold t=1 requires 1 share; 0 shares trivially reveal no information about S in F_q.",
        }
    elif len(valid_shares) >= t - 1:
        u_shares = valid_shares[: t - 1]
        base_s = reconstructed_secret if reconstructed_secret is not None else (expected_secret if expected_secret is not None else 0)
        cand_s1 = base_s % q
        cand_s2 = (base_s + 1) % q
        poly1 = _lagrange_poly_coeffs_mod([(0, cand_s1)] + list(u_shares), q)
        poly2 = _lagrange_poly_coeffs_mod([(0, cand_s2)] + list(u_shares), q)
        p1_ok = (_eval_poly_mod(poly1, 0, q) == cand_s1) and all(
            _eval_poly_mod(poly1, xi, q) == yi for xi, yi in u_shares
        )
        p2_ok = (_eval_poly_mod(poly2, 0, q) == cand_s2) and all(
            _eval_poly_mod(poly2, xi, q) == yi for xi, yi in u_shares
        )
        proved = bool(cand_s1 != cand_s2 and p1_ok and p2_ok and poly1 != poly2)
        t_minus_1_proof = {
            "applicable": True,
            "subset_share_ids": [pt[0] for pt in u_shares],
            "candidate_secret_1": _int_or_str(cand_s1),
            "candidate_secret_2": _int_or_str(cand_s2),
            "poly1_matches_all_t_minus_1_shares": p1_ok,
            "poly2_matches_all_t_minus_1_shares": p2_ok,
            "distinct_valid_polynomials_exist": bool(poly1 != poly2),
            "proved": proved,
        }
    else:
        t_minus_1_proof = {
            "applicable": False,
            "proved": False,
            "note": "Fewer than t - 1 valid shares available.",
        }

    verified = bool(
        all_shares_valid
        and honest_reconstruction_exact
        and t_minus_1_proof["proved"]
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "shamir_feldman_vss_verify",
        "oracle": "differential_privacy_and_zk_oracle",
        "version": ORACLE_VERSION,
        "group_name": group_label,
        "field_prime_q": _int_or_str(q),
        "field_prime_q_str": str(q),
        "group_modulus_P": _int_or_str(P),
        "group_modulus_P_str": str(P),
        "generator_g": _int_or_str(g),
        "group_verified": True,
        "threshold_t": t,
        "num_shares_n": n,
        "commitments": [_int_or_str(c) for c in commitments],
        "shares": share_reports,
        "valid_share_ids": valid_ids,
        "corrupted_share_ids": corrupted_ids,
        "all_shares_feldman_valid": all_shares_valid,
        "cheating_shares_detected": len(corrupted_ids) > 0,
        "reconstructed_secret": _int_or_str(reconstructed_secret) if reconstructed_secret is not None else None,
        "expected_secret": _int_or_str(expected_secret) if expected_secret is not None else None,
        "subsets_checked_count": len(subset_checks),
        "subset_reconstructions": subset_checks,
        "honest_reconstruction_exact": honest_reconstruction_exact,
        "corrupted_subset_reconstruction": corrupted_subset_demo,
        "t_minus_1_undetermined_proof": t_minus_1_proof,
        "vss_audit_consistent": bool(
            (honest_reconstruction_exact or len(valid_shares) < t)
            and (t_minus_1_proof["proved"] or len(valid_shares) < t - 1)
            and (corrupted_subset_demo is None or not corrupted_subset_demo["matches_C0_commitment"])
        ),
        "verified": verified,
    }
    return out


# ===========================================================================
# ACTION 5: merkle_poseidon_inclusion_audit
# ===========================================================================
def _parse_leaf_bytes(raw: Any, idx: int) -> bytes:
    if isinstance(raw, str):
        b = raw.encode("utf-8")
    elif isinstance(raw, dict) and isinstance(raw.get("hex"), str):
        try:
            b = bytes.fromhex(raw["hex"].strip())
        except ValueError as exc:
            raise ValueError(f"leaves[{idx}].hex is not valid hex") from exc
    elif isinstance(raw, (int, np.integer)) and not isinstance(raw, bool):
        b = str(int(raw)).encode("ascii")
    else:
        raise ValueError(f"leaves[{idx}] must be a string, int, or {{'hex': '...'}}, got {type(raw).__name__}")
    if len(b) > MAX_LEAF_BYTES:
        raise ValueError(f"leaves[{idx}] exceeds byte limit ({MAX_LEAF_BYTES})")
    return b


def _sha256_leaf_hash(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def _sha256_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _sha256_naive_leaf(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _sha256_naive_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(left + right).digest()


def _flip_first_bit(data: bytes) -> bytes:
    if not data:
        return b"\x01"
    return bytes([data[0] ^ 0x01]) + data[1:]


def _build_merkle_levels(
    leaf_hashes: list[Any],
    node_hash_fn: Any,
    odd_node_policy: str,
) -> list[list[Any]]:
    levels: list[list[Any]] = [list(leaf_hashes)]
    cur = list(leaf_hashes)
    while len(cur) > 1:
        nxt: list[Any] = []
        i = 0
        while i < len(cur):
            if i + 1 < len(cur):
                nxt.append(node_hash_fn(cur[i], cur[i + 1]))
            else:
                if odd_node_policy == "duplicate_last":
                    nxt.append(node_hash_fn(cur[i], cur[i]))
                else:
                    # RFC 6962 promote policy (immune to CVE-2012-2459 duplication malleability)
                    nxt.append(cur[i])
            i += 2
        levels.append(nxt)
        cur = nxt
    return levels


def _extract_merkle_proof(
    levels: list[list[Any]],
    target_idx: int,
    odd_node_policy: str,
) -> list[tuple[Any, str]]:
    proof: list[tuple[Any, str]] = []
    idx = target_idx
    for lvl in levels[:-1]:
        n_lvl = len(lvl)
        if idx % 2 == 0:
            sib_idx = idx + 1
            if sib_idx < n_lvl:
                proof.append((lvl[sib_idx], "right"))
            elif odd_node_policy == "duplicate_last":
                proof.append((lvl[idx], "right"))
            # Else promoted: no sibling hash step at this level!
        else:
            proof.append((lvl[idx - 1], "left"))
        idx //= 2
    return proof


def _verify_merkle_proof_generic(
    leaf_hash: Any,
    proof: Sequence[tuple[Any, str]],
    expected_root: Any,
    node_hash_fn: Any,
    equal_fn: Any,
) -> tuple[bool, Any]:
    cur = leaf_hash
    for sibling, pos in proof:
        if pos == "left":
            cur = node_hash_fn(sibling, cur)
        elif pos == "right":
            cur = node_hash_fn(cur, sibling)
        else:
            raise ValueError(f"Invalid Merkle proof step position '{pos}'; expected 'left' or 'right'")
    return bool(equal_fn(cur, expected_root)), cur


# Optional algebraic Poseidon-F_p (width t=3, alpha=5, R_F=8, R_P=12, Cauchy MDS)
def _poseidon_params_for_prime(p: int) -> tuple[list[list[int]], list[list[int]]]:
    """Deterministic Cauchy 3x3 MDS matrix and SHA-256 round constants over F_p."""
    # Cauchy MDS: M[i][j] = 1 / (x_i + y_j) with x = [1, 2, 3], y = [4, 5, 6] (all x_i + y_j in 5..9 < p)
    xs = [1, 2, 3]
    ys = [4, 5, 6]
    mds = [[pow((xs[i] + ys[j]) % p, -1, p) for j in range(3)] for i in range(3)]
    n_rounds = 20  # 4 full + 12 partial + 4 full
    rcs: list[list[int]] = []
    p_bytes = str(p).encode("ascii")
    for r in range(n_rounds):
        row = [
            _sha256_expand_int(b"POSEIDON-RC-V1", [p_bytes, str(r).encode("ascii"), str(c).encode("ascii")], p)
            for c in range(3)
        ]
        rcs.append(row)
    return mds, rcs


def _poseidon_perm_t3(state: list[int], p: int, mds: list[list[int]], rcs: list[list[int]]) -> list[int]:
    st = [x % p for x in state]
    n_rounds = len(rcs)
    for r in range(n_rounds):
        rc = rcs[r]
        st = [(st[i] + rc[i]) % p for i in range(3)]
        if r < 4 or r >= n_rounds - 4:
            st = [pow(x, 5, p) for x in st]
        else:
            st[0] = pow(st[0], 5, p)
        nxt = [0, 0, 0]
        for i in range(3):
            nxt[i] = (mds[i][0] * st[0] + mds[i][1] * st[1] + mds[i][2] * st[2]) % p
        st = nxt
    return st


def _poseidon_leaf_hash(data: bytes, p: int, mds: list[list[int]], rcs: list[list[int]]) -> int:
    # Domain tag 0 in capacity slot; absorb integer digest of leaf bytes in rate slots
    val = int.from_bytes(hashlib.sha256(data).digest(), "big") % p
    st = _poseidon_perm_t3([0, val, len(data) % p], p, mds, rcs)
    return st[1]


def _poseidon_node_hash(left: int, right: int, p: int, mds: list[list[int]], rcs: list[list[int]]) -> int:
    # Domain tag 1 in capacity slot prevents leaf/internal second-preimage confusion
    st = _poseidon_perm_t3([1, left % p, right % p], p, mds, rcs)
    return st[1]


def solve_merkle_poseidon_inclusion_audit(params: dict[str, Any]) -> dict[str, Any]:
    op = _as_str(params.get("op"), "op", default="build_and_audit").lower()
    hash_mode = _as_str(params.get("hash_mode"), "hash_mode", default="sha256_domain_separated").lower()
    odd_policy = _as_str(params.get("odd_node_policy"), "odd_node_policy", default="promote").lower()
    if hash_mode not in ("sha256_domain_separated", "poseidon_fp"):
        raise ValueError(f"Unknown hash_mode '{hash_mode}'; expected 'sha256_domain_separated' or 'poseidon_fp'")
    if odd_policy not in ("promote", "duplicate_last"):
        raise ValueError(f"Unknown odd_node_policy '{odd_policy}'; expected 'promote' or 'duplicate_last'")

    poseidon_p: int | None = None
    mds: list[list[int]] = []
    rcs: list[list[int]] = []
    if hash_mode == "poseidon_fp":
        poseidon_p = _as_bigint(params.get("poseidon_prime"), "poseidon_prime", default=_DEFAULT_POSEIDON_PRIME, min_val=11)
        _require_prime(poseidon_p, "poseidon_prime")
        if math.gcd(5, poseidon_p - 1) != 1:
            raise ValueError(
                f"Poseidon S-box x^5 requires gcd(5, p - 1) == 1, but 5 divides p - 1 for p={poseidon_p}"
            )
        mds, rcs = _poseidon_params_for_prime(poseidon_p)

    # Standalone verification mode
    if op == "verify_proof":
        raw_leaf = params.get("leaf")
        raw_proof = params.get("proof")
        raw_root = _pick(params, "root", "root_hex")
        if raw_leaf is None or raw_proof is None or raw_root is None:
            raise ValueError("op='verify_proof' requires 'leaf', 'proof', and 'root' (or 'root_hex')")
        if not isinstance(raw_proof, list) or len(raw_proof) > MAX_MERKLE_PROOF_DEPTH:
            raise ValueError(f"Parameter 'proof' must be a list of length <= {MAX_MERKLE_PROOF_DEPTH}")
        leaf_b = _parse_leaf_bytes(raw_leaf, 0)
        if hash_mode == "sha256_domain_separated":
            try:
                expected_root_b = bytes.fromhex(_as_str(raw_root, "root"))
            except ValueError as exc:
                raise ValueError("Expected valid 64-hex-char SHA-256 'root'") from exc
            if len(expected_root_b) != 32:
                raise ValueError("SHA-256 Merkle root must be exactly 32 bytes (64 hex chars)")
            proof_steps: list[tuple[bytes, str]] = []
            for idx, step in enumerate(raw_proof):
                if not isinstance(step, dict):
                    raise ValueError(f"proof[{idx}] must be an object with 'sibling_hex' and 'position'")
                sib_hex = _as_str(_pick(step, "sibling_hex", "sibling"), f"proof[{idx}].sibling_hex")
                pos = _as_str(step.get("position"), f"proof[{idx}].position").lower()
                try:
                    sib_b = bytes.fromhex(sib_hex)
                except ValueError as exc:
                    raise ValueError(f"proof[{idx}].sibling_hex is not valid hex") from exc
                if len(sib_b) != 32:
                    raise ValueError(f"proof[{idx}].sibling_hex must decode to 32 bytes")
                proof_steps.append((sib_b, pos))
            lh = _sha256_leaf_hash(leaf_b)
            ok_inc, comp_root = _verify_merkle_proof_generic(
                lh, proof_steps, expected_root_b, _sha256_node_hash, hmac.compare_digest
            )
            return {
                "ok": True,
                "action": "merkle_poseidon_inclusion_audit",
                "oracle": "differential_privacy_and_zk_oracle",
                "version": ORACLE_VERSION,
                "op": "verify_proof",
                "hash_mode": hash_mode,
                "leaf_hash_hex": lh.hex(),
                "computed_root_hex": comp_root.hex(),
                "expected_root_hex": expected_root_b.hex(),
                "proof_length": len(proof_steps),
                "inclusion_verified": ok_inc,
                "verified": ok_inc,
            }
        else:
            assert poseidon_p is not None
            expected_root_i = _as_bigint(raw_root, "root") % poseidon_p
            proof_steps_i: list[tuple[int, str]] = []
            for idx, step in enumerate(raw_proof):
                if not isinstance(step, dict):
                    raise ValueError(f"proof[{idx}] must be an object with 'sibling' and 'position'")
                sib_i = _as_bigint(_pick(step, "sibling", "sibling_int"), f"proof[{idx}].sibling") % poseidon_p
                pos = _as_str(step.get("position"), f"proof[{idx}].position").lower()
                proof_steps_i.append((sib_i, pos))
            lh_i = _poseidon_leaf_hash(leaf_b, poseidon_p, mds, rcs)
            ok_inc, comp_root_i = _verify_merkle_proof_generic(
                lh_i,
                proof_steps_i,
                expected_root_i,
                lambda l, r: _poseidon_node_hash(l, r, poseidon_p, mds, rcs),
                lambda a, b: a == b,
            )
            return {
                "ok": True,
                "action": "merkle_poseidon_inclusion_audit",
                "oracle": "differential_privacy_and_zk_oracle",
                "version": ORACLE_VERSION,
                "op": "verify_proof",
                "hash_mode": hash_mode,
                "poseidon_prime": _int_or_str(poseidon_p),
                "leaf_hash": _int_or_str(lh_i),
                "computed_root": _int_or_str(comp_root_i),
                "expected_root": _int_or_str(expected_root_i),
                "proof_length": len(proof_steps_i),
                "inclusion_verified": ok_inc,
                "verified": ok_inc,
            }

    if op != "build_and_audit":
        raise ValueError(f"Unknown op '{op}'; expected 'build_and_audit' or 'verify_proof'")

    raw_leaves = params.get("leaves")
    if not isinstance(raw_leaves, list) or len(raw_leaves) == 0:
        raise ValueError("Parameter 'leaves' must be a non-empty list")
    if len(raw_leaves) > MAX_MERKLE_LEAVES:
        raise ValueError(f"Number of leaves ({len(raw_leaves)}) exceeds cap ({MAX_MERKLE_LEAVES})")

    leaf_bytes = [_parse_leaf_bytes(lv, i) for i, lv in enumerate(raw_leaves)]
    n = len(leaf_bytes)
    target_idx = _as_int(params.get("target_index"), "target_index", default=0, min_val=0, max_val=n - 1)
    verify_all = _as_bool(params.get("verify_all_leaves"), "verify_all_leaves", default=False)
    run_tamper_audit = _as_bool(params.get("run_tamper_audit"), "run_tamper_audit", default=True)
    expected_max_depth = 0 if n == 1 else math.ceil(math.log2(n))

    if hash_mode == "sha256_domain_separated":
        leaf_hashes = [_sha256_leaf_hash(b) for b in leaf_bytes]
        levels = _build_merkle_levels(leaf_hashes, _sha256_node_hash, odd_policy)
        root_b = levels[-1][0]
        proof_raw = _extract_merkle_proof(levels, target_idx, odd_policy)
        inc_ok, comp_root = _verify_merkle_proof_generic(
            leaf_hashes[target_idx], proof_raw, root_b, _sha256_node_hash, hmac.compare_digest
        )

        all_leaves_ok: bool | None = None
        if verify_all:
            lim = min(n, MAX_MERKLE_VERIFY_ALL)
            all_leaves_ok = True
            for i in range(lim):
                pr_i = _extract_merkle_proof(levels, i, odd_policy)
                ok_i, _ = _verify_merkle_proof_generic(
                    leaf_hashes[i], pr_i, root_b, _sha256_node_hash, hmac.compare_digest
                )
                if not ok_i:
                    all_leaves_ok = False
                    break

        tamper_audit: dict[str, Any] | None = None
        if run_tamper_audit:
            # 1. Single-bit leaf tamper
            bad_leaf_hash = _sha256_leaf_hash(_flip_first_bit(leaf_bytes[target_idx]))
            ok_bad_leaf, _ = _verify_merkle_proof_generic(
                bad_leaf_hash, proof_raw, root_b, _sha256_node_hash, hmac.compare_digest
            )
            # 2. Sibling bit flip
            if proof_raw:
                bad_sib_proof = [(_flip_first_bit(proof_raw[0][0]), proof_raw[0][1])] + list(proof_raw[1:])
                ok_bad_sib, _ = _verify_merkle_proof_generic(
                    leaf_hashes[target_idx], bad_sib_proof, root_b, _sha256_node_hash, hmac.compare_digest
                )
                sib_flip_rejected = not ok_bad_sib
                # 3. Direction swap (only distinguishable when sibling != current node)
                if proof_raw[0][0] != leaf_hashes[target_idx]:
                    swapped_pos = "left" if proof_raw[0][1] == "right" else "right"
                    bad_dir_proof = [(proof_raw[0][0], swapped_pos)] + list(proof_raw[1:])
                    ok_bad_dir, _ = _verify_merkle_proof_generic(
                        leaf_hashes[target_idx], bad_dir_proof, root_b, _sha256_node_hash, hmac.compare_digest
                    )
                    dir_swap_rejected = not ok_bad_dir
                else:
                    dir_swap_rejected = True
            else:
                sib_flip_rejected = True
                dir_swap_rejected = True

            # 4. Root bit flip
            ok_bad_root, _ = _verify_merkle_proof_generic(
                leaf_hashes[target_idx], proof_raw, _flip_first_bit(root_b), _sha256_node_hash, hmac.compare_digest
            )

            # 5. Constructive Second-Preimage Attack (internal node L || R presented as forged 64-byte leaf)
            if n >= 2:
                forged_64b_leaf = leaf_hashes[0] + leaf_hashes[1]
                upper_proof = _extract_merkle_proof(levels[1:], 0, odd_policy)
                # Under our domain-separated tree (0x00 vs 0x01), forged leaf hashes 0x00 || L || R != 0x01 || L || R:
                forged_ds_hash = _sha256_leaf_hash(forged_64b_leaf)
                ok_forged_ds, forged_ds_root = _verify_merkle_proof_generic(
                    forged_ds_hash, upper_proof, root_b, _sha256_node_hash, hmac.compare_digest
                )
                second_preimage_blocked = not ok_forged_ds

                # Contrast: build NAIVE un-separated tree and prove the EXACT SAME attack SUCCEEDS!
                naive_leaves = [_sha256_naive_leaf(b) for b in leaf_bytes]
                naive_levels = _build_merkle_levels(naive_leaves, _sha256_naive_node, odd_policy)
                naive_root = naive_levels[-1][0]
                naive_forged_leaf = naive_leaves[0] + naive_leaves[1]
                naive_upper_proof = _extract_merkle_proof(naive_levels[1:], 0, odd_policy)
                ok_naive_forged, _ = _verify_merkle_proof_generic(
                    _sha256_naive_leaf(naive_forged_leaf),
                    naive_upper_proof,
                    naive_root,
                    _sha256_naive_node,
                    hmac.compare_digest,
                )
                naive_vulnerable = ok_naive_forged
                sp_detail = {
                    "applicable": True,
                    "forged_leaf_len_bytes": len(forged_64b_leaf),
                    "domain_separated_forged_root_hex": forged_ds_root.hex(),
                    "true_root_hex": root_b.hex(),
                    "second_preimage_attack_blocked": second_preimage_blocked,
                    "naive_unseparated_tree_vulnerable": naive_vulnerable,
                }
            else:
                second_preimage_blocked = True
                naive_vulnerable = False
                sp_detail = {
                    "applicable": False,
                    "second_preimage_attack_blocked": True,
                    "naive_unseparated_tree_vulnerable": False,
                }

            all_tampers_rejected = bool(
                (not ok_bad_leaf)
                and sib_flip_rejected
                and dir_swap_rejected
                and (not ok_bad_root)
                and second_preimage_blocked
            )
            tamper_audit = {
                "leaf_bit_flip_rejected": not ok_bad_leaf,
                "sibling_bit_flip_rejected": sib_flip_rejected,
                "direction_swap_rejected": dir_swap_rejected,
                "root_bit_flip_rejected": not ok_bad_root,
                "second_preimage_internal_as_leaf_blocked": second_preimage_blocked,
                "naive_unseparated_tree_vulnerable_to_second_preimage": naive_vulnerable,
                "second_preimage_detail": sp_detail,
                "all_tampers_rejected": all_tampers_rejected,
            }

        is_o_log_n = len(proof_raw) <= expected_max_depth
        verified = bool(
            inc_ok
            and is_o_log_n
            and (all_leaves_ok is None or all_leaves_ok)
            and (tamper_audit is None or tamper_audit["all_tampers_rejected"])
        )
        return {
            "ok": True,
            "action": "merkle_poseidon_inclusion_audit",
            "oracle": "differential_privacy_and_zk_oracle",
            "version": ORACLE_VERSION,
            "op": "build_and_audit",
            "hash_mode": hash_mode,
            "domain_separation_prefixes": {"leaf": "0x00", "internal": "0x01"},
            "odd_node_policy": odd_policy,
            "odd_policy_cve_2012_2459_immune": bool(odd_policy == "promote"),
            "leaf_count": n,
            "tree_depth": len(levels) - 1,
            "root_hex": root_b.hex(),
            "target_index": target_idx,
            "target_leaf_hash_hex": leaf_hashes[target_idx].hex(),
            "proof": [
                {"sibling_hex": sib.hex(), "position": pos} for sib, pos in proof_raw
            ],
            "proof_length": len(proof_raw),
            "expected_max_o_log_n_depth": expected_max_depth,
            "is_o_log_n": is_o_log_n,
            "computed_root_hex": comp_root.hex(),
            "inclusion_verified": inc_ok,
            "all_leaves_verified": all_leaves_ok,
            "tamper_audit": tamper_audit,
            "verified": verified,
        }

    # Poseidon-Fp domain-separated algebraic Merkle tree mode
    assert poseidon_p is not None
    p_node = lambda l, r: _poseidon_node_hash(l, r, poseidon_p, mds, rcs)
    leaf_hashes_i = [_poseidon_leaf_hash(b, poseidon_p, mds, rcs) for b in leaf_bytes]
    levels_i = _build_merkle_levels(leaf_hashes_i, p_node, odd_policy)
    root_i = levels_i[-1][0]
    proof_i = _extract_merkle_proof(levels_i, target_idx, odd_policy)
    inc_ok_i, comp_root_i = _verify_merkle_proof_generic(
        leaf_hashes_i[target_idx], proof_i, root_i, p_node, lambda a, b: a == b
    )

    tamper_audit_i: dict[str, Any] | None = None
    if run_tamper_audit:
        bad_lh = _poseidon_leaf_hash(_flip_first_bit(leaf_bytes[target_idx]), poseidon_p, mds, rcs)
        ok_bl, _ = _verify_merkle_proof_generic(bad_lh, proof_i, root_i, p_node, lambda a, b: a == b)
        if proof_i:
            bad_sib_p = [((proof_i[0][0] + 1) % poseidon_p, proof_i[0][1])] + list(proof_i[1:])
            ok_bs, _ = _verify_merkle_proof_generic(leaf_hashes_i[target_idx], bad_sib_p, root_i, p_node, lambda a, b: a == b)
            sib_rej = not ok_bs
        else:
            sib_rej = True
        ok_br, _ = _verify_merkle_proof_generic(
            leaf_hashes_i[target_idx], proof_i, (root_i + 1) % poseidon_p, p_node, lambda a, b: a == b
        )
        # Domain-tag separation check: capacity tag=0 (leaf) vs tag=1 (node)
        if n >= 2:
            # Verify state([0, L, R]) != state([1, L, R])
            leaf_tag_out = _poseidon_perm_t3([0, leaf_hashes_i[0], leaf_hashes_i[1]], poseidon_p, mds, rcs)[1]
            node_tag_out = _poseidon_node_hash(leaf_hashes_i[0], leaf_hashes_i[1], poseidon_p, mds, rcs)
            sp_blocked = leaf_tag_out != node_tag_out
        else:
            sp_blocked = True
        all_t_rej = bool((not ok_bl) and sib_rej and (not ok_br) and sp_blocked)
        tamper_audit_i = {
            "leaf_bit_flip_rejected": not ok_bl,
            "sibling_tamper_rejected": sib_rej,
            "root_tamper_rejected": not ok_br,
            "second_preimage_domain_tag_separated": sp_blocked,
            "all_tampers_rejected": all_t_rej,
        }

    is_o_log_n_i = len(proof_i) <= expected_max_depth
    verified_i = bool(inc_ok_i and is_o_log_n_i and (tamper_audit_i is None or tamper_audit_i["all_tampers_rejected"]))
    return {
        "ok": True,
        "action": "merkle_poseidon_inclusion_audit",
        "oracle": "differential_privacy_and_zk_oracle",
        "version": ORACLE_VERSION,
        "op": "build_and_audit",
        "hash_mode": hash_mode,
        "poseidon_prime": _int_or_str(poseidon_p),
        "poseidon_sbox_exponent": 5,
        "domain_separation_tags": {"leaf": 0, "internal": 1},
        "odd_node_policy": odd_policy,
        "leaf_count": n,
        "tree_depth": len(levels_i) - 1,
        "root": _int_or_str(root_i),
        "target_index": target_idx,
        "target_leaf_hash": _int_or_str(leaf_hashes_i[target_idx]),
        "proof": [{"sibling": _int_or_str(sib), "position": pos} for sib, pos in proof_i],
        "proof_length": len(proof_i),
        "expected_max_o_log_n_depth": expected_max_depth,
        "is_o_log_n": is_o_log_n_i,
        "computed_root": _int_or_str(comp_root_i),
        "inclusion_verified": inc_ok_i,
        "tamper_audit": tamper_audit_i,
        "verified": verified_i,
    }


# ===========================================================================
# ACTION 6: fiat_shamir_schnorr_zkp
# ===========================================================================
_REQUIRED_FS_BINDINGS: tuple[str, ...] = ("g", "y", "R", "context")


def _schnorr_strong_challenge(p: int, q: int, g: int, y: int, R: int, context_b: bytes) -> int:
    """Strong length-prefixed SHA-256 Fiat-Shamir challenge binding (p, q, g, y, R, context)."""
    return _sha256_int_mod(
        b"FS-SCHNORR-STRONG-V1",
        [
            _int_to_min_bytes(p),
            _int_to_min_bytes(q),
            _int_to_min_bytes(g),
            _int_to_min_bytes(y),
            _int_to_min_bytes(R),
            context_b,
        ],
        q,
    )


def _schnorr_weak_challenge_missing_y(g: int, R: int, context_b: bytes, q: int) -> int:
    """Weak Fiat-Shamir (Frozen-Heart class): omits public key y!"""
    return _sha256_int_mod(
        b"FS-SCHNORR-WEAK-NO-Y-V1",
        [_int_to_min_bytes(g), _int_to_min_bytes(R), context_b],
        q,
    )


def _schnorr_weak_challenge_missing_R(g: int, y: int, context_b: bytes, q: int) -> int:
    """Catastrophically weak Fiat-Shamir: omits commitment R!"""
    return _sha256_int_mod(
        b"FS-SCHNORR-WEAK-NO-R-V1",
        [_int_to_min_bytes(g), _int_to_min_bytes(y), context_b],
        q,
    )


def _schnorr_weak_challenge_missing_context(p: int, q: int, g: int, y: int, R: int) -> int:
    """Weak Fiat-Shamir: omits application context/message (allows cross-context replay)!"""
    return _sha256_int_mod(
        b"FS-SCHNORR-WEAK-NO-CTX-V1",
        [
            _int_to_min_bytes(p),
            _int_to_min_bytes(q),
            _int_to_min_bytes(g),
            _int_to_min_bytes(y),
            _int_to_min_bytes(R),
        ],
        q,
    )


def _schnorr_verify_strong(
    p: int, q: int, g: int, y: int, R: int, c: int, s: int, context_b: bytes
) -> dict[str, Any]:
    y_sub = (1 < y < p) and (pow(y, q, p) == 1)
    r_sub = (1 < R < p) and (pow(R, q, p) == 1)
    c_range = 0 <= c < q
    s_range = 0 <= s < q
    expected_c = _schnorr_strong_challenge(p, q, g, y, R, context_b)
    c_match = c_range and (c == expected_c)
    lhs = pow(g, s % q, p) if s_range else 0
    rhs = (R * pow(y, c % q, p)) % p if (y_sub and r_sub and c_range) else -1
    eq_holds = y_sub and r_sub and c_range and s_range and (lhs == rhs)

    reason = "ok"
    if not y_sub:
        reason = "public_key_y_not_in_prime_order_subgroup"
    elif not r_sub:
        reason = "commitment_R_not_in_prime_order_subgroup"
    elif not s_range:
        reason = "response_s_out_of_range"
    elif not c_match:
        reason = "fiat_shamir_challenge_mismatch"
    elif not eq_holds:
        reason = "schnorr_verification_equation_failed"

    verified = bool(y_sub and r_sub and c_range and s_range and c_match and eq_holds)
    return {
        "verified": verified,
        "subgroup_y_valid": y_sub,
        "subgroup_R_valid": r_sub,
        "challenge_matches": c_match,
        "schnorr_equation_holds": eq_holds,
        "expected_challenge_c": _int_or_str(expected_c),
        "lhs_g_pow_s": _int_or_str(lhs),
        "rhs_R_y_pow_c": _int_or_str(rhs) if rhs >= 0 else None,
        "reason": reason,
    }


def _nums_subgroup_element(p: int, q: int, cofactor: int, tag: bytes) -> int:
    """Nothing-Up-My-Sleeve element in prime-order-q subgroup with unknown discrete log."""
    for ctr in range(1, 256):
        h_int = _sha256_expand_int(b"NUMS-SUBGROUP-V1", [tag, ctr.to_bytes(4, "big")], p - 2) + 2
        elem = pow(h_int, cofactor, p)
        if elem != 1 and pow(elem, q, p) == 1:
            return elem
    raise ValueError("Unable to derive NUMS subgroup element")


def _run_weak_fiat_shamir_forgery_suite(
    p: int,
    q: int,
    g: int,
    cofactor: int,
    target_y: int,
    context_b: bytes,
    valid_proof_no_ctx: tuple[int, int, int] | None,
) -> dict[str, Any]:
    """Constructively forge proofs against weak Fiat-Shamir variants WITHOUT knowing any secret!"""
    # 1. Missing public statement y (Frozen-Heart adaptive statement forgery, ZERO discrete log known):
    #    Choose NUMS R with unknown log_g(R), compute c_w = H_weak(g, R, ctx) != 0, pick s such that
    #    g^s != R (mod p) so y_forged = (g^s * R^{-1})^(c_w^{-1} mod q) mod p lies strictly in (1, p).
    R_nums = _nums_subgroup_element(p, q, cofactor, b"FROZEN-HEART-COMMITMENT")
    c_no_y = _schnorr_weak_challenge_missing_y(g, R_nums, context_b, q)
    for _ in range(min(q, 32)):
        if c_no_y != 0:
            break
        R_nums = (R_nums * g) % p
        if R_nums == 1:
            R_nums = g
        c_no_y = _schnorr_weak_challenge_missing_y(g, R_nums, context_b, q)
    inv_R = pow(R_nums, -1, p)
    inv_c = pow(c_no_y, -1, q)
    s_no_y = 777 % q if (777 % q) != 0 else 1
    y_forged = 1
    for _ in range(min(q, 32)):
        base_val = (pow(g, s_no_y, p) * inv_R) % p
        cand_y = pow(base_val, inv_c, p)
        if cand_y > 1 and _schnorr_strong_challenge(p, q, g, cand_y, R_nums, context_b) != c_no_y:
            y_forged = cand_y
            break
        s_no_y = (s_no_y % (q - 1)) + 1
    # Check weak verifier accepts:
    weak_no_y_eq = pow(g, s_no_y, p) == (R_nums * pow(y_forged, c_no_y, p)) % p
    weak_no_y_hash = c_no_y == _schnorr_weak_challenge_missing_y(g, R_nums, context_b, q)
    weak_no_y_accepted = bool(
        (1 < y_forged < p) and (pow(y_forged, q, p) == 1) and weak_no_y_eq and weak_no_y_hash
    )
    strong_check_no_y = _schnorr_verify_strong(p, q, g, y_forged, R_nums, c_no_y, s_no_y, context_b)

    # 2. Missing commitment R (universal forgery for ANY fixed target_y with unknown secret!):
    #    c_no_R = H_weak(g, target_y, ctx), pick s with R_forged = g^s * y^{-c_no_R} mod p > 1.
    c_no_R = _schnorr_weak_challenge_missing_R(g, target_y, context_b, q)
    s_no_R = 1337 % q if (1337 % q) != 0 else 1
    R_forged = 1
    for _ in range(min(q, 32)):
        cand_R = (pow(g, s_no_R, p) * pow(target_y, (q - c_no_R) % q, p)) % p
        if cand_R > 1 and _schnorr_strong_challenge(p, q, g, target_y, cand_R, context_b) != c_no_R:
            R_forged = cand_R
            break
        s_no_R = (s_no_R % (q - 1)) + 1
    weak_no_R_eq = pow(g, s_no_R, p) == (R_forged * pow(target_y, c_no_R, p)) % p
    weak_no_R_hash = c_no_R == _schnorr_weak_challenge_missing_R(g, target_y, context_b, q)
    weak_no_R_accepted = bool(
        (1 < R_forged < p) and (pow(R_forged, q, p) == 1) and weak_no_R_eq and weak_no_R_hash
    )
    strong_check_no_R = _schnorr_verify_strong(p, q, g, target_y, R_forged, c_no_R, s_no_R, context_b)

    # 3. Missing context (cross-context replay forgery):
    forged_ctx_b = context_b + b"||FORGED-TARGET-CONTEXT"
    if valid_proof_no_ctx is not None:
        R_ctx, c_ctx, s_ctx = valid_proof_no_ctx
    else:
        # Construct valid proof for original context under weak no-ctx hash using a fresh witness
        x_tmp = 19 % (q - 1) + 1
        k_tmp = 31 % (q - 1) + 1
        y_tmp = pow(g, x_tmp, p)
        R_ctx = pow(g, k_tmp, p)
        c_ctx = _schnorr_weak_challenge_missing_context(p, q, g, y_tmp, R_ctx)
        s_ctx = (k_tmp + c_ctx * x_tmp) % q
        target_y_ctx = y_tmp
    if valid_proof_no_ctx is not None:
        target_y_ctx = target_y
    weak_no_ctx_accepted = bool(
        (c_ctx == _schnorr_weak_challenge_missing_context(p, q, g, target_y_ctx, R_ctx))
        and (pow(g, s_ctx, p) == (R_ctx * pow(target_y_ctx, c_ctx, p)) % p)
    )
    strong_check_no_ctx = _schnorr_verify_strong(p, q, g, target_y_ctx, R_ctx, c_ctx, s_ctx, forged_ctx_b)

    return {
        "missing_y_frozen_heart": {
            "y_forged": _int_or_str(y_forged),
            "R": _int_or_str(R_nums),
            "c_weak": _int_or_str(c_no_y),
            "s": _int_or_str(s_no_y),
            "secret_discrete_log_known": False,
            "accepted_by_weak_verifier": weak_no_y_accepted,
            "rejected_by_strong_verifier": not strong_check_no_y["verified"],
            "strong_rejection_reason": strong_check_no_y["reason"],
        },
        "missing_R_universal_forgery": {
            "target_y": _int_or_str(target_y),
            "R_forged": _int_or_str(R_forged),
            "c_weak": _int_or_str(c_no_R),
            "s": _int_or_str(s_no_R),
            "secret_discrete_log_used": False,
            "accepted_by_weak_verifier": weak_no_R_accepted,
            "rejected_by_strong_verifier": not strong_check_no_R["verified"],
            "strong_rejection_reason": strong_check_no_R["reason"],
        },
        "missing_context_replay": {
            "original_context": context_b.decode("utf-8", errors="replace"),
            "replayed_context": forged_ctx_b.decode("utf-8", errors="replace"),
            "accepted_by_weak_verifier": weak_no_ctx_accepted,
            "rejected_by_strong_verifier": not strong_check_no_ctx["verified"],
            "strong_rejection_reason": strong_check_no_ctx["reason"],
        },
        "all_weak_forgeries_succeeded_on_weak_verifiers": bool(
            weak_no_y_accepted and weak_no_R_accepted and weak_no_ctx_accepted
        ),
        "all_weak_forgeries_blocked_by_strong_verifier": bool(
            (not strong_check_no_y["verified"])
            and (not strong_check_no_R["verified"])
            and (not strong_check_no_ctx["verified"])
        ),
    }


def _audit_transcript_bindings(raw_bindings: Any) -> dict[str, Any]:
    if raw_bindings is None:
        audited = list(_REQUIRED_FS_BINDINGS)
    else:
        if not isinstance(raw_bindings, list):
            raise ValueError("Parameter 'transcript_inputs' must be a list of bound transcript field names")
        audited = [_as_str(x, f"transcript_inputs[{i}]") for i, x in enumerate(raw_bindings)]

    norm_set = {item.strip() for item in audited}
    norm_lower = {item.lower() for item in norm_set}
    missing: list[str] = []
    vulns: list[dict[str, str]] = []

    if "g" not in norm_lower:
        missing.append("g")
        vulns.append(
            {
                "missing_field": "g",
                "vulnerability_class": "missing_generator_g_group_substitution",
                "severity": "HIGH",
                "detail": "Omitting generator g allows cross-generator / group parameter substitution.",
            }
        )
    if "y" not in norm_lower:
        missing.append("y")
        vulns.append(
            {
                "missing_field": "y",
                "vulnerability_class": "missing_public_statement_y_frozen_heart",
                "severity": "CRITICAL",
                "detail": "Omitting public statement y enables zero-secret Frozen-Heart adaptive statement forgery.",
            }
        )
    if "r" not in norm_lower:
        missing.append("R")
        vulns.append(
            {
                "missing_field": "R",
                "vulnerability_class": "missing_commitment_R_universal_forgery",
                "severity": "CRITICAL",
                "detail": "Omitting commitment R enables universal zero-secret forgery for any target public key y.",
            }
        )
    if "context" not in norm_lower and "message" not in norm_lower:
        missing.append("context")
        vulns.append(
            {
                "missing_field": "context",
                "vulnerability_class": "missing_context_replay_attack",
                "severity": "HIGH",
                "detail": "Omitting domain/context allows valid proofs to be replayed across arbitrary messages or sessions.",
            }
        )

    return {
        "transcript_inputs_audited": audited,
        "missing_bindings": missing,
        "is_weak_fiat_shamir": len(missing) > 0,
        "vulnerabilities": vulns,
    }


def solve_fiat_shamir_schnorr_zkp(params: dict[str, Any]) -> dict[str, Any]:
    op = _as_str(params.get("op"), "op", default="prove_and_audit").lower()
    if op not in ("prove_and_audit", "prove", "verify", "audit_weak_fiat_shamir"):
        raise ValueError(
            f"Unknown op '{op}'; expected 'prove_and_audit', 'prove', 'verify', or 'audit_weak_fiat_shamir'"
        )

    grp = _resolve_schnorr_group(params, default_group="safe_64")
    p, q, g, cofactor = grp["p"], grp["q"], grp["g"], grp["cofactor"]

    context_str = _as_str(_pick(params, "context", "message"), "context", default="wave21f-schnorr-context-v1", max_len=MAX_CONTEXT_BYTES)
    context_b = context_str.encode("utf-8")
    if len(context_b) > MAX_CONTEXT_BYTES:
        raise ValueError(f"Parameter 'context' exceeds byte cap ({MAX_CONTEXT_BYTES})")

    if op == "verify":
        y = _as_bigint(_pick(params, "public_y", "y"), "public_y", min_val=0)
        R = _as_bigint(_pick(params, "commitment_R", "R"), "commitment_R", min_val=0)
        c = _as_bigint(_pick(params, "challenge_c", "c"), "challenge_c", min_val=0)
        s = _as_bigint(_pick(params, "response_s", "s"), "response_s", min_val=0)
        ver = _schnorr_verify_strong(p, q, g, y, R, c, s, context_b)
        return {
            "ok": True,
            "action": "fiat_shamir_schnorr_zkp",
            "oracle": "differential_privacy_and_zk_oracle",
            "version": ORACLE_VERSION,
            "op": "verify",
            "group_name": grp["name"],
            "p": _int_or_str(p),
            "q": _int_or_str(q),
            "g": _int_or_str(g),
            "group_verified": True,
            "public_y": _int_or_str(y),
            "context": context_str,
            "strong_verification": ver,
            "verified": ver["verified"],
        }

    # Prove (used for prove, prove_and_audit, and audit_weak_fiat_shamir)
    raw_x = _pick(params, "secret_x", "x")
    if raw_x is None:
        x = _sha256_expand_int(b"SCHNORR-DEFAULT-WITNESS-V1", [_int_to_min_bytes(q), context_b], q - 1) + 1
    else:
        x = _as_bigint(raw_x, "secret_x", min_val=1)
        if x >= q:
            raise ValueError(f"Parameter 'secret_x' must lie strictly in [1, q - 1]; got x >= q ({q})")

    raw_k = _pick(params, "nonce_k", "k")
    if raw_k is None:
        k = _sha256_expand_int(
            b"SCHNORR-RFC6979-NONCE-V1",
            [_int_to_min_bytes(p), _int_to_min_bytes(q), _int_to_min_bytes(g), _int_to_min_bytes(x), context_b],
            q - 1,
        ) + 1
    else:
        k = _as_bigint(raw_k, "nonce_k", min_val=1)
        if k >= q:
            raise ValueError(f"Parameter 'nonce_k' must lie strictly in [1, q - 1]; got k >= q ({q})")

    y = pow(g, x, p)
    R = pow(g, k, p)
    c = _schnorr_strong_challenge(p, q, g, y, R, context_b)
    s = (k + c * x) % q

    ver = _schnorr_verify_strong(p, q, g, y, R, c, s, context_b)
    proof_obj = {
        "R": _int_or_str(R),
        "c": _int_or_str(c),
        "s": _int_or_str(s),
        "challenge_binding": ["p", "q", "g", "y", "R", "context"],
    }

    if op == "prove":
        return {
            "ok": True,
            "action": "fiat_shamir_schnorr_zkp",
            "oracle": "differential_privacy_and_zk_oracle",
            "version": ORACLE_VERSION,
            "op": "prove",
            "group_name": grp["name"],
            "p": _int_or_str(p),
            "q": _int_or_str(q),
            "g": _int_or_str(g),
            "group_verified": True,
            "public_y": _int_or_str(y),
            "context": context_str,
            "proof": proof_obj,
            "strong_verification": ver,
            "verified": ver["verified"],
        }

    # Tamper checks & weak Fiat-Shamir forgery suite
    run_audit = _as_bool(params.get("run_tamper_and_forgery_audit"), "run_tamper_and_forgery_audit", default=True)
    transcript_audit = _audit_transcript_bindings(params.get("transcript_inputs"))

    tamper_audit: dict[str, Any] | None = None
    forgery_suite: dict[str, Any] | None = None
    if run_audit:
        # 1. Tampered response s
        t_s = _schnorr_verify_strong(p, q, g, y, R, c, (s + 1) % q, context_b)
        # 2. Tampered commitment R
        t_R = _schnorr_verify_strong(p, q, g, y, (R * g) % p, c, s, context_b)
        # 3. Tampered challenge c
        t_c = _schnorr_verify_strong(p, q, g, y, R, (c + 1) % q, s, context_b)
        # 4. Tampered context
        t_ctx = _schnorr_verify_strong(p, q, g, y, R, c, s, context_b + b"|tampered")
        # 5. Wrong public key y'
        t_y = _schnorr_verify_strong(p, q, g, (y * g) % p, R, c, s, context_b)
        # 6. Small-subgroup element p - 1 (order 2, NOT in prime-order-q subgroup!)
        t_sub_y = _schnorr_verify_strong(p, q, g, p - 1, R, c, s, context_b)
        t_sub_R = _schnorr_verify_strong(p, q, g, y, p - 1, c, s, context_b)
        tamper_audit = {
            "tampered_s_rejected": not t_s["verified"],
            "tampered_R_rejected": not t_R["verified"],
            "tampered_c_rejected": not t_c["verified"],
            "tampered_context_rejected": not t_ctx["verified"],
            "wrong_public_y_rejected": not t_y["verified"],
            "small_subgroup_y_rejected": (not t_sub_y["verified"]) and (not t_sub_y["subgroup_y_valid"]),
            "small_subgroup_R_rejected": (not t_sub_R["verified"]) and (not t_sub_R["subgroup_R_valid"]),
        }
        tamper_audit["all_tampers_rejected"] = all(tamper_audit.values())

        # Weak no-context proof from real witness (for replay demonstration)
        c_no_ctx = _schnorr_weak_challenge_missing_context(p, q, g, y, R)
        s_no_ctx = (k + c_no_ctx * x) % q
        forgery_suite = _run_weak_fiat_shamir_forgery_suite(
            p, q, g, cofactor, y, context_b, (R, c_no_ctx, s_no_ctx)
        )

    weak_fs_report = {
        **transcript_audit,
        "constructive_forgeries": forgery_suite,
    }

    if op == "audit_weak_fiat_shamir":
        verified_out = bool(
            (not transcript_audit["is_weak_fiat_shamir"])
            and ver["verified"]
            and (tamper_audit is None or tamper_audit["all_tampers_rejected"])
            and (forgery_suite is None or forgery_suite["all_weak_forgeries_blocked_by_strong_verifier"])
        )
    else:
        verified_out = bool(
            ver["verified"]
            and (not transcript_audit["is_weak_fiat_shamir"])
            and (tamper_audit is None or tamper_audit["all_tampers_rejected"])
            and (forgery_suite is None or (
                forgery_suite["all_weak_forgeries_succeeded_on_weak_verifiers"]
                and forgery_suite["all_weak_forgeries_blocked_by_strong_verifier"]
            ))
        )

    return {
        "ok": True,
        "action": "fiat_shamir_schnorr_zkp",
        "oracle": "differential_privacy_and_zk_oracle",
        "version": ORACLE_VERSION,
        "op": op,
        "group_name": grp["name"],
        "p": _int_or_str(p),
        "q": _int_or_str(q),
        "g": _int_or_str(g),
        "group_verified": True,
        "public_y": _int_or_str(y),
        "context": context_str,
        "proof": proof_obj,
        "strong_verification": ver,
        "tamper_audit": tamper_audit,
        "weak_fiat_shamir_audit": weak_fs_report,
        "verified": verified_out,
    }


# ===========================================================================
# Unified Fail-Closed Dispatchers
# ===========================================================================
_ACTION_HANDLERS = {
    "rdp_privacy_accountant": solve_rdp_privacy_accountant,
    "dp_sgd_budget_planner": solve_dp_sgd_budget_planner,
    "r1cs_witness_and_underconstrained_audit": solve_r1cs_witness_and_underconstrained_audit,
    "shamir_feldman_vss_verify": solve_shamir_feldman_vss_verify,
    "merkle_poseidon_inclusion_audit": solve_merkle_poseidon_inclusion_audit,
    "fiat_shamir_schnorr_zkp": solve_fiat_shamir_schnorr_zkp,
}


def tool_differential_privacy_and_zk_oracle(
    action: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic oracle entry point."""
    try:
        if not isinstance(action, str) or not action.strip():
            return _fail("Missing or invalid required string argument 'action'")
        if len(action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        act = action.strip()
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Argument 'params' must be a dict, got {type(params).__name__}")

        handler = _ACTION_HANDLERS.get(act)
        if handler is None:
            return _fail(
                f"Unknown differential_privacy_and_zk_oracle action '{act}'; expected one of: "
                + ", ".join(VALID_ACTIONS)
            )
        return _finalize_result(handler(p))
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_differential_privacy_and_zk_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
    """Canonical OpenAI tool-call dispatcher supporting nested `params`, flat dicts, `action`/`mode`, or JSON strings."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(arguments, dict):
            payload = arguments
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        raw_action = payload.get("action") if "action" in payload else payload.get("mode")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing or invalid required string argument 'action' (or 'mode')")
        if len(raw_action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        act = raw_action.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            # Merge any extra top-level keys (excluding action/mode/params) beneath explicit params
            merged = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}
            merged.update(raw_params)
            params = merged
        else:
            params = {k: v for k, v in payload.items() if k not in ("action", "mode")}

        return tool_differential_privacy_and_zk_oracle(act, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard discovery / registry aliases
execute_tool = dispatch_differential_privacy_and_zk_oracle
run_differential_privacy_and_zk_oracle = dispatch_differential_privacy_and_zk_oracle
run_tool = dispatch_differential_privacy_and_zk_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 6 formal DP & ZK actions."""
    # 1. RDP Accountant (Poisson-subsampled Gaussian + Balle vs Mironov + min-sigma search)
    rdp_res = tool_differential_privacy_and_zk_oracle(
        "rdp_privacy_accountant",
        {
            "mechanism": "subsampled_gaussian",
            "q": 0.01,
            "sigma": 1.1,
            "steps": 1000,
            "delta": 1e-5,
            "target_epsilon": 3.0,
        },
    )

    # 2. DP-SGD Budget Planner (MNIST-scale N=60000, B=256, E=10, sigma=1.1, C=1.0, delta=1e-5)
    dpsgd_res = tool_differential_privacy_and_zk_oracle(
        "dp_sgd_budget_planner",
        {
            "dataset_size": 60_000,
            "batch_size": 256,
            "epochs": 10,
            "noise_multiplier": 1.1,
            "clipping_norm": 1.0,
            "delta": 1e-5,
            "model_dim": 100_000,
            "target_epsilon": 3.0,
        },
    )

    # 3. R1CS Witness & Underconstrained Audit:
    #    (a) Vitalik x^3 + x + 5 == 35 over F_101 (sound, locally determined)
    #    Wires: [1, x, out, sym_1, y, sym_2], x=3 -> z=[1, 3, 35, 9, 27, 30], public=[2]
    r1cs_sound = tool_differential_privacy_and_zk_oracle(
        "r1cs_witness_and_underconstrained_audit",
        {
            "p": 101,
            "A": [
                [0, 1, 0, 0, 0, 0],  # x
                [0, 0, 0, 1, 0, 0],  # sym_1
                [0, 1, 0, 0, 1, 0],  # y + x
                [5, 0, 0, 0, 0, 1],  # sym_2 + 5
            ],
            "B": [
                [0, 1, 0, 0, 0, 0],  # x
                [0, 1, 0, 0, 0, 0],  # x
                [1, 0, 0, 0, 0, 0],  # 1
                [1, 0, 0, 0, 0, 0],  # 1
            ],
            "C": [
                [0, 0, 0, 1, 0, 0],  # sym_1
                [0, 0, 0, 0, 1, 0],  # y
                [0, 0, 0, 0, 0, 1],  # sym_2
                [0, 0, 1, 0, 0, 0],  # out
            ],
            "z": [1, 3, 35, 9, 27, 30],
            "public_indices": [2],
        },
    )
    #    (b) Buggy unconstrained bit-check: out = b0 + 2*b1 without b0(b0-1)=0, b1(b1-1)=0
    r1cs_buggy = tool_differential_privacy_and_zk_oracle(
        "r1cs_witness_and_underconstrained_audit",
        {
            "p": 101,
            "A": [[0, 1, 2, 0]],  # b0 + 2*b1
            "B": [[1, 0, 0, 0]],  # 1
            "C": [[0, 0, 0, 1]],  # out
            "z": [1, 1, 1, 3],
            "public_indices": [3],
        },
    )

    # 4. Shamir (3, 5) + Feldman VSS with share #4 corrupted
    vss_res = tool_differential_privacy_and_zk_oracle(
        "shamir_feldman_vss_verify",
        {
            "threshold": 3,
            "num_shares": 5,
            "secret": 20261219,
            "group": "safe_64",
            "corrupt_shares": {"4": 7},
        },
    )

    # 5. SHA-256 Domain-Separated Merkle Tree + Second-Preimage Audit
    merkle_res = tool_differential_privacy_and_zk_oracle(
        "merkle_poseidon_inclusion_audit",
        {
            "leaves": ["tx_alpha", "tx_beta", "tx_gamma", "tx_delta", "tx_epsilon"],
            "target_index": 2,
            "verify_all_leaves": True,
            "run_tamper_audit": True,
        },
    )

    # 6. Fiat-Shamir Schnorr NIZK + Weak Fiat-Shamir Forgery Audit
    schnorr_res = tool_differential_privacy_and_zk_oracle(
        "fiat_shamir_schnorr_zkp",
        {
            "op": "prove_and_audit",
            "group": "safe_64",
            "context": "canonical-wave21f-demo",
        },
    )

    checks = {
        "rdp_balle_tighter_and_min_sigma": bool(
            rdp_res.get("ok")
            and rdp_res.get("verified")
            and rdp_res.get("balle_strictly_tighter")
            and rdp_res.get("min_sigma_search", {}).get("target_satisfied")
        ),
        "dp_sgd_trajectory_and_snr": bool(
            dpsgd_res.get("ok")
            and dpsgd_res.get("verified")
            and dpsgd_res.get("trajectory_monotone")
            and dpsgd_res.get("delta_safe_lt_inv_N")
        ),
        "r1cs_sound_cubic_verified": bool(
            r1cs_sound.get("ok")
            and r1cs_sound.get("verified")
            and r1cs_sound.get("audit_status") == "sound_locally_determined"
        ),
        "r1cs_buggy_bitcheck_underconstrained_caught": bool(
            r1cs_buggy.get("ok")
            and r1cs_buggy.get("all_constraints_satisfied")
            and r1cs_buggy.get("underconstrained_detected")
            and r1cs_buggy.get("alternate_witness_verified")
        ),
        "shamir_feldman_cheating_share_caught_and_honest_recovered": bool(
            vss_res.get("ok")
            and vss_res.get("corrupted_share_ids") == [4]
            and vss_res.get("honest_reconstruction_exact")
            and vss_res.get("t_minus_1_undetermined_proof", {}).get("proved")
        ),
        "merkle_inclusion_and_second_preimage_blocked": bool(
            merkle_res.get("ok")
            and merkle_res.get("verified")
            and merkle_res.get("tamper_audit", {}).get("second_preimage_internal_as_leaf_blocked")
            and merkle_res.get("tamper_audit", {}).get("naive_unseparated_tree_vulnerable_to_second_preimage")
        ),
        "schnorr_strong_verified_and_weak_forgeries_blocked": bool(
            schnorr_res.get("ok")
            and schnorr_res.get("verified")
            and schnorr_res.get("weak_fiat_shamir_audit", {})
            .get("constructive_forgeries", {})
            .get("all_weak_forgeries_succeeded_on_weak_verifiers")
            and schnorr_res.get("weak_fiat_shamir_audit", {})
            .get("constructive_forgeries", {})
            .get("all_weak_forgeries_blocked_by_strong_verifier")
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "differential_privacy_and_zk_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "rdp_eps_balle": rdp_res.get("epsilon_balle"),
                "rdp_eps_mironov": rdp_res.get("epsilon_mironov"),
                "rdp_balle_gain": rdp_res.get("balle_improvement_over_mironov"),
                "rdp_min_sigma_for_eps3": rdp_res.get("min_sigma_search", {}).get("min_sigma"),
                "dpsgd_final_eps_balle": dpsgd_res.get("final_epsilon_balle"),
                "dpsgd_optimal_alpha": dpsgd_res.get("final_optimal_alpha"),
                "dpsgd_batch_l2_snr": dpsgd_res.get("snr_diagnostics", {}).get("batch_l2_snr"),
                "r1cs_cubic_rank": r1cs_sound.get("jacobian_audit", {}).get("jacobian_rank"),
                "r1cs_buggy_nullspace_dim": r1cs_buggy.get("jacobian_audit", {}).get("nullspace_dimension"),
                "vss_caught_corrupted_shares": vss_res.get("corrupted_share_ids"),
                "merkle_root_hex": merkle_res.get("root_hex"),
                "merkle_proof_length": merkle_res.get("proof_length"),
                "schnorr_strong_verified": schnorr_res.get("strong_verification", {}).get("verified"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="differential_privacy_and_zk_oracle",
        description=(
            "Wave 21F Tool #70: Deterministic Differential Privacy Accounting & "
            "Zero-Knowledge Cryptographic Verification Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via action and JSON params.")
    p_run.add_argument("--action", "--mode", dest="action", required=True, type=str, help="Oracle action name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 21F Tool #70 DP & ZK Oracle DEMO] "
                f"RDP_Balle={s['rdp_eps_balle']:.4f} < Mironov={s['rdp_eps_mironov']:.4f} | "
                f"DP-SGD_eps={s['dpsgd_final_eps_balle']:.4f} (alpha*={s['dpsgd_optimal_alpha']}) | "
                f"R1CS_rank={s['r1cs_cubic_rank']}/buggy_null={s['r1cs_buggy_nullspace_dim']} | "
                f"VSS_caught={s['vss_caught_corrupted_shares']} | "
                f"Merkle_len={s['merkle_proof_length']} | "
                f"Schnorr_ok={s['schnorr_strong_verified']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_differential_privacy_and_zk_oracle({"action": args.action, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
