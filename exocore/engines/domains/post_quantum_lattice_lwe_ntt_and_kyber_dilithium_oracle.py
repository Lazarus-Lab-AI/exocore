#!/usr/bin/env python3
"""Wave-51B — Tool #144 / Super-Engine #98: Post-Quantum Lattice Cryptography
(Exact Negacyclic NTT q=3329/8380417, Module-LWE/SIS Noise Margin & LLL Lovasz
Reduction Witness Oracle).

Pure Python Stdlib (`fractions.Fraction`, `hashlib`, `math`, `json`) + NumPy ONLY
(ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network I/O,
strict finite JSON `allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`,
0 DeepAudit findings).

Core Deterministic Subsystems (5 Deep Actions + 15-Invariant Self-Certification):
  1. `negacyclic_ntt_ring_multiply`:
     - Exact negacyclic Number-Theoretic Transform over R_q = Z_q[X]/(X^n + 1):
       * FIPS-203 ML-KEM (Kyber): q = 3329, n = 256, incomplete 128-point
         quadratic-factor NTT with primitive 256th root zeta = 17
         (17^128 == -1 mod 3329, base-case multiplication mod X^2 - zeta^(2*br7(i)+1),
         inverse scale 128^-1 mod 3329 = 3303).
       * FIPS-204 ML-DSA (Dilithium): q = 8380417, n = 256, complete 256-point
         NTT with primitive 512th root zeta = 1753 (1753^256 == -1 mod 8380417,
         pointwise multiplication, inverse scale 256^-1 mod 8380417 = 8347681).
       * General power-of-2 rings (n in {4..512}, prime q with n|(q-1) or 2n|(q-1)).
     - Independently verifies INTT(NTT(a) * NTT(b)) == schoolbook_negacyclic_mul(a, b)
       with 0 modular error across every coefficient, plus round-trip, root-of-unity
       order, linearity, and negacyclic wrap X^n == -1 witnesses.

  2. `mlwe_kyber_toy_and_noise_bound`:
     - Exact deterministic Module-LWE (K-PKE / ML-KEM) KeyGen, Encrypt, and Decrypt
       over Z_q[X]/(X^n + 1) with SHAKE-256 seeded Centered Binomial Distribution
       (CBD_eta) noise and optional FIPS-203 Compress_d / Decompress_d quantization.
     - Computes exact algebraic noise decomposition e_dec = e^T r - s^T(e_1 + du) + e_2 + dv,
       verifies exact coefficient equality with (w - mu) mod+- q, checks infinity norm
       ||e_dec||_inf < floor(q/4), exact zero-error bit recovery, exact Cramér-Chernoff
       decryption-failure probability bound, and exact coupled discrete-convolution DFR.

  3. `lll_exact_q_basis_reduction`:
     - Exact rational (`fractions.Fraction`) Lenstra-Lenstra-Lovasz (LLL) lattice
       basis reduction with zero floating-point drift.
     - Emits the exact unimodular integer transformation matrix U and independently
       verifies from scratch: U @ B == B_red, |det(U)| == 1 (exact Bareiss integer
       determinant + exact integer U^-1), Size-Reduction (max |mu_{i,j}| <= 1/2),
       Lovasz Condition (delta * ||b*_{k-1}||^2 <= ||b*_k + mu_{k,k-1} b*_{k-1}||^2),
       exact Gram-determinant volume invariance, and LLL Hermite bound.
     - Exact rational Babai Nearest-Plane CVP solver verifying fundamental
       parallelepiped projection |<r, b*_i>/||b*_i||^2| <= 1/2 for all i, plus
       CJLOSS subset-sum / knapsack cryptanalysis recovery mode.

  4. `bkz_core_svp_security_estimator`:
     - Deterministic lattice security parameter estimator computing exact Gamma-based
       Gaussian heuristic lambda_1(Lambda), Chen root-Hermite factor delta_0(beta),
       Primal uSVP (Kannan embedding), Dual (ADPS) attack, and MSIS forgery attack
       Core-SVP classical (0.292 * beta) & quantum (0.265 * beta) bit security for
       ML-KEM-512/768/1024 and ML-DSA-44/65/87 (plus custom parameters).

  5. `msis_dilithium_rejection_audit`:
     - Bit-exact FIPS-204 Power2Round, Decompose, HighBits, LowBits, MakeHint, and
       UseHint algebraic identity verification (including wrap-boundary r+ - r0 == q-1
       and sharpness counterexample at |z| == gamma_2 + 1).
     - Exact rejection-sampling acceptance probability (1 - 2*beta/(2*gamma_1))^(n*l),
       strict discrete probability, combined (z, r_0) acceptance rate, and full
       deterministic FIPS-204 ML-DSA KeyGen -> Rejection-Sampled Sign -> Verify
       audit with norm-bound ||z||_inf < gamma_1 - beta and forgery rejection checks.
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
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. Module Metadata, Presets, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "post_quantum_lattice_lwe_ntt_and_kyber_dilithium_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-51B"
TOOL_NUMBER = 144
ENGINE_NUMBER = 98
SUPER_ENGINE_NUMBER = 98
ENGINE_ID = "super_engine_98"
SCHEMA_VERSION = "exocore.pqc_lattice_lwe_ntt.v1"
RECEIPT_SCHEMA_VERSION = "exocore.pqc_lattice_lwe_ntt_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "pqc_lattice_lwe_ntt_cert.json"
DEFAULT_SEED = 20265198

VALID_ACTIONS: tuple[str, ...] = (
    "negacyclic_ntt_ring_multiply",
    "mlwe_kyber_toy_and_noise_bound",
    "lll_exact_q_basis_reduction",
    "bkz_core_svp_security_estimator",
    "msis_dilithium_rejection_audit",
    "certify_pqc_lattice_lwe_ntt_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# FIPS-203 (ML-KEM) & FIPS-204 (ML-DSA) authoritative constants
KYBER_Q = 3329
KYBER_N = 256
KYBER_ZETA = 17
KYBER_INV_128 = 3303  # 128^-1 mod 3329

DILITHIUM_Q = 8380417  # 2^23 - 2^13 + 1
DILITHIUM_N = 256
DILITHIUM_ZETA = 1753
DILITHIUM_INV_256 = 8347681  # 256^-1 mod 8380417
DILITHIUM_D = 13

ML_KEM_PRESETS: dict[str, dict[str, int]] = {
    "ML-KEM-512": {
        "n": 256,
        "k": 2,
        "q": KYBER_Q,
        "eta1": 3,
        "eta2": 2,
        "du": 10,
        "dv": 4,
        "nist_category": 1,
    },
    "ML-KEM-768": {
        "n": 256,
        "k": 3,
        "q": KYBER_Q,
        "eta1": 2,
        "eta2": 2,
        "du": 10,
        "dv": 4,
        "nist_category": 3,
    },
    "ML-KEM-1024": {
        "n": 256,
        "k": 4,
        "q": KYBER_Q,
        "eta1": 2,
        "eta2": 2,
        "du": 11,
        "dv": 5,
        "nist_category": 5,
    },
    "toy_kyber_16": {
        "n": 16,
        "k": 2,
        "q": KYBER_Q,
        "eta1": 2,
        "eta2": 2,
        "du": 10,
        "dv": 4,
        "nist_category": 0,
    },
    "toy_kyber_32": {
        "n": 32,
        "k": 2,
        "q": KYBER_Q,
        "eta1": 2,
        "eta2": 2,
        "du": 10,
        "dv": 4,
        "nist_category": 0,
    },
    "toy_kyber_64": {
        "n": 64,
        "k": 2,
        "q": KYBER_Q,
        "eta1": 2,
        "eta2": 2,
        "du": 10,
        "dv": 4,
        "nist_category": 0,
    },
}

ML_DSA_PRESETS: dict[str, dict[str, int]] = {
    "ML-DSA-44": {
        "n": 256,
        "k": 4,
        "l": 4,
        "q": DILITHIUM_Q,
        "d": DILITHIUM_D,
        "eta": 2,
        "tau": 39,
        "beta": 78,
        "gamma1": 1 << 17,
        "gamma2": (DILITHIUM_Q - 1) // 88,  # 95232
        "omega": 80,
        "nist_category": 2,
    },
    "ML-DSA-65": {
        "n": 256,
        "k": 6,
        "l": 5,
        "q": DILITHIUM_Q,
        "d": DILITHIUM_D,
        "eta": 4,
        "tau": 49,
        "beta": 196,
        "gamma1": 1 << 19,
        "gamma2": (DILITHIUM_Q - 1) // 32,  # 261888
        "omega": 55,
        "nist_category": 3,
    },
    "ML-DSA-87": {
        "n": 256,
        "k": 8,
        "l": 7,
        "q": DILITHIUM_Q,
        "d": DILITHIUM_D,
        "eta": 2,
        "tau": 60,
        "beta": 120,
        "gamma1": 1 << 19,
        "gamma2": (DILITHIUM_Q - 1) // 32,  # 261888
        "omega": 75,
        "nist_category": 5,
    },
}

# Core-SVP asymptotic constants
CORE_SVP_CLASSICAL_CONST = 0.292
CORE_SVP_BDGL_EXACT_CONST = math.log2(math.sqrt(1.5))  # ~0.29248125036
CORE_SVP_QUANTUM_CONST = 0.265
CORE_SVP_SIEVE_LIST_CONST = 0.2075

# Hard fail-closed caps so adversarial fuzzing never hangs or OOMs
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 25_000
MAX_STRING_LEN = 16_384
MAX_INT_BITS = 256

ALLOWED_NTT_DEGREES: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256, 512)
MAX_NTT_Q = (1 << 52) - 1

ALLOWED_MLWE_DEGREES: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
MAX_MLWE_K = 6
MAX_MLWE_ETA = 8
MAX_MLWE_TRIALS = 32
MAX_MLWE_Q = (1 << 30) - 1

MAX_LLL_DIM = 24
MAX_LLL_ENTRY_BITS = 64
MAX_LLL_SWAPS = 25_000
MAX_KNAPSACK_N = 18

MAX_BKZ_BETA = 1600
MAX_BKZ_LWE_DIM = 4096
MAX_BKZ_SAMPLES = 4096
MAX_BKZ_Q = (1 << 60) - 1

MAX_DILITHIUM_AUDIT_SAMPLES = 512
MAX_DILITHIUM_SIGN_ATTEMPTS = 256
MAX_DILITHIUM_K = 8
MAX_DILITHIUM_L = 7

_PARAMS_UNSET: Any = object()

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_refuse": False,
    "can_override_owner": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class PqcLatticeError(ValueError):
    """Fail-closed validation, algebraic, or domain error for Tool #144."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Validate that a contract mapping satisfies all Owner-Sovereign invariants."""
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if not isinstance(val, bool) or val is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return False
            if float(val) != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict Input Sanitization, Finite JSON & Canonical SHA-256 Helpers
# ---------------------------------------------------------------------------


def _error_response(message: str, *, action: str | None = None, code: str = "INVALID_INPUT") -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message)[:1024],
        "error_code": str(code),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "engine_id": ENGINE_ID,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


def _validate_input_tree(obj: Any) -> None:
    """Iterative fail-closed validator for nesting depth, nodes, strings, and finite numbers."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise PqcLatticeError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise PqcLatticeError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if cur.bit_length() > MAX_INT_BITS:
                raise PqcLatticeError(f"Integer magnitude exceeds {MAX_INT_BITS}-bit bound.")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise PqcLatticeError("Non-finite float (NaN or Inf) is forbidden.")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise PqcLatticeError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise PqcLatticeError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise PqcLatticeError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise PqcLatticeError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise PqcLatticeError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise PqcLatticeError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise PqcLatticeError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise PqcLatticeError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PqcLatticeError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PqcLatticeError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise PqcLatticeError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_finite_float(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PqcLatticeError(f"Parameter '{name}' must be a finite number (not bool), got {type(val).__name__}.")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise PqcLatticeError(f"Parameter '{name}' overflows binary64.") from exc
    if not math.isfinite(fval):
        raise PqcLatticeError(f"Parameter '{name}' must be finite.")
    if lo is not None and fval < lo:
        raise PqcLatticeError(f"Parameter '{name}'={fval} below minimum {lo}.")
    if hi is not None and fval > hi:
        raise PqcLatticeError(f"Parameter '{name}'={fval} above maximum {hi}.")
    return fval


def _parse_exact_fraction(val: Any, name: str) -> Fraction:
    """Parse an exact Fraction from int, finite float, 'p/q' string, or [p, q] pair."""
    if isinstance(val, bool):
        raise PqcLatticeError(f"Parameter '{name}' cannot be boolean.")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        if val.bit_length() > MAX_LLL_ENTRY_BITS:
            raise PqcLatticeError(f"Integer '{name}' exceeds {MAX_LLL_ENTRY_BITS}-bit bound.")
        return Fraction(val, 1)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise PqcLatticeError(f"Parameter '{name}' must be finite.")
        return Fraction(str(val))
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 128:
            raise PqcLatticeError(f"Invalid rational string for '{name}'.")
        low = s.lower()
        if any(tok in low for tok in ("nan", "inf", " ", "\t", "\n")):
            raise PqcLatticeError(f"Malformed rational string for '{name}': {s!r}.")
        try:
            frac = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise PqcLatticeError(f"Cannot parse rational '{name}'={s!r}.") from exc
        if frac.numerator.bit_length() > MAX_LLL_ENTRY_BITS or frac.denominator.bit_length() > MAX_LLL_ENTRY_BITS:
            raise PqcLatticeError(f"Rational '{name}' exceeds bit-length cap.")
        return frac
    if isinstance(val, (list, tuple)) and len(val) == 2:
        num = _assert_int_range(val[0], -(1 << MAX_LLL_ENTRY_BITS), 1 << MAX_LLL_ENTRY_BITS, f"{name}[0]")
        den = _assert_int_range(val[1], -(1 << MAX_LLL_ENTRY_BITS), 1 << MAX_LLL_ENTRY_BITS, f"{name}[1]")
        if den == 0:
            raise PqcLatticeError(f"Denominator of '{name}' cannot be zero.")
        return Fraction(num, den)
    raise PqcLatticeError(f"Unsupported rational type for '{name}': {type(val).__name__}.")


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise PqcLatticeError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise PqcLatticeError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise PqcLatticeError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise PqcLatticeError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise PqcLatticeError("Output receipt path must end with '.json'.")
    return resolved


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/Fraction values to strict JSON-safe primitives and reject NaN/Inf."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise PqcLatticeError(f"Non-finite float encountered during JSON serialization: {fval!r}.")
        return fval
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}" if obj.denominator != 1 else str(obj.numerator)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise PqcLatticeError(f"Unsupported type for strict JSON output: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(
        _sanitize_for_strict_json(obj),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fraction_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _shake256_bytes(seed: int, domain: str, length: int) -> bytes:
    """Deterministic domain-separated SHAKE-256 byte stream."""
    h = hashlib.shake_256()
    h.update(f"{TOOL_NAME}|v1|{domain}|{seed}".encode("utf-8"))
    return h.digest(length)


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Exact Negacyclic NTT over Z_q[X]/(X^n + 1)
#    (FIPS-203 ML-KEM q=3329 Incomplete NTT & FIPS-204 ML-DSA q=8380417 Full NTT)
# ---------------------------------------------------------------------------


def is_prime_exact(n: int) -> bool:
    """Deterministic Miller-Rabin primality test exact for all 0 <= n < 2^64."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in small_primes:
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
            return False
    return True


def _bit_reverse(x: int, bits: int) -> int:
    out = 0
    for _ in range(bits):
        out = (out << 1) | (x & 1)
        x >>= 1
    return out


def _verify_primitive_pow2_root(zeta: int, order: int, q: int) -> dict[str, Any]:
    """Verify exact multiplicative order == order (a power of 2) in Z_q^*."""
    if order < 2 or (order & (order - 1)) != 0:
        raise PqcLatticeError(f"Root-of-unity order must be a power of 2 >= 2, got {order}.")
    if not (1 <= zeta < q):
        raise PqcLatticeError(f"Root of unity zeta={zeta} must satisfy 1 <= zeta < q={q}.")
    half = order // 2
    z_half = pow(zeta, half, q)
    z_full = pow(zeta, order, q)
    is_prim = (z_half == q - 1) and (z_full == 1)
    return {
        "zeta": int(zeta),
        "order": int(order),
        "half_order": int(half),
        "zeta_pow_half_order_mod_q": int(z_half),
        "expected_neg_one_mod_q": int(q - 1),
        "zeta_pow_order_mod_q": int(z_full),
        "is_primitive_root_verified": bool(is_prim),
    }


def _find_primitive_pow2_root(order: int, q: int) -> int:
    """Deterministically find a primitive order-th root of unity in Z_q^* (order = 2^k | q-1)."""
    if (q - 1) % order != 0:
        raise PqcLatticeError(f"No primitive {order}-th root of unity exists mod {q}: {order} does not divide {q - 1}.")
    exp = (q - 1) // order
    half = order // 2
    for g in range(2, min(q, 10_000)):
        cand = pow(g, exp, q)
        if pow(cand, half, q) == q - 1:
            return int(cand)
    raise PqcLatticeError(f"Failed to find primitive {order}-th root of unity mod {q}.")


def _resolve_ntt_config(
    *,
    preset: str | None = None,
    n: int | None = None,
    q: int | None = None,
    zeta: int | None = None,
    ntt_mode: str = "auto",
) -> dict[str, Any]:
    """Resolve and strictly validate negacyclic NTT ring configuration."""
    if preset is not None:
        if not isinstance(preset, str):
            raise PqcLatticeError("Parameter 'preset' must be a string.")
        norm = preset.strip().lower().replace("-", "_")
        if norm in ("kyber", "ml_kem", "ml_kem_512", "ml_kem_768", "ml_kem_1024", "fips203", "fips_203"):
            cfg_n, cfg_q, cfg_zeta, cfg_mode = KYBER_N, KYBER_Q, KYBER_ZETA, "incomplete_quadratic"
            preset_label = "FIPS-203 ML-KEM (Kyber)"
        elif norm in ("dilithium", "ml_dsa", "ml_dsa_44", "ml_dsa_65", "ml_dsa_87", "fips204", "fips_204"):
            cfg_n, cfg_q, cfg_zeta, cfg_mode = DILITHIUM_N, DILITHIUM_Q, DILITHIUM_ZETA, "complete_linear"
            preset_label = "FIPS-204 ML-DSA (Dilithium)"
        elif norm == "custom":
            if n is None or q is None:
                raise PqcLatticeError("Preset 'custom' requires explicit 'n' and 'q'.")
            cfg_n, cfg_q, cfg_zeta, cfg_mode = n, q, zeta, ntt_mode
            preset_label = "custom"
        else:
            raise PqcLatticeError(
                f"Unknown NTT preset {preset!r}. Use 'kyber', 'dilithium', or 'custom'."
            )
        if (n is not None or q is not None) and norm != "custom":
            if n is not None:
                cfg_n = n
            if q is not None:
                cfg_q = q
            if zeta is None:
                cfg_zeta = None
            if ntt_mode == "auto":
                cfg_mode = "auto"
        if zeta is not None and norm != "custom":
            cfg_zeta = zeta
        if ntt_mode != "auto" and norm != "custom":
            cfg_mode = ntt_mode
    else:
        cfg_n = KYBER_N if n is None else n
        cfg_q = KYBER_Q if q is None else q
        cfg_zeta = zeta
        cfg_mode = ntt_mode
        preset_label = "custom"
        if cfg_n == KYBER_N and cfg_q == KYBER_Q and cfg_zeta is None and cfg_mode in ("auto", "incomplete_quadratic"):
            cfg_zeta = KYBER_ZETA
            cfg_mode = "incomplete_quadratic"
            preset_label = "FIPS-203 ML-KEM (Kyber)"
        elif cfg_n == DILITHIUM_N and cfg_q == DILITHIUM_Q and cfg_zeta is None and cfg_mode in ("auto", "complete_linear"):
            cfg_zeta = DILITHIUM_ZETA
            cfg_mode = "complete_linear"
            preset_label = "FIPS-204 ML-DSA (Dilithium)"

    cfg_n = _assert_int_range(cfg_n, 4, 512, "n")
    if cfg_n not in ALLOWED_NTT_DEGREES:
        raise PqcLatticeError(f"Ring degree n={cfg_n} must be a power of 2 in {ALLOWED_NTT_DEGREES}.")
    cfg_q = _assert_int_range(cfg_q, 5, MAX_NTT_Q, "q")
    if not is_prime_exact(cfg_q):
        raise PqcLatticeError(f"Modulus q={cfg_q} must be a prime number.")

    if not isinstance(cfg_mode, str) or cfg_mode not in ("auto", "complete_linear", "incomplete_quadratic"):
        raise PqcLatticeError("Parameter 'ntt_mode' must be 'auto', 'complete_linear', or 'incomplete_quadratic'.")

    if cfg_mode == "auto":
        if (cfg_q - 1) % (2 * cfg_n) == 0:
            cfg_mode = "complete_linear"
        elif (cfg_q - 1) % cfg_n == 0:
            cfg_mode = "incomplete_quadratic"
        else:
            raise PqcLatticeError(
                f"Modulus q={cfg_q} does not support negacyclic NTT of degree n={cfg_n}: "
                f"neither 2n={2 * cfg_n} nor n={cfg_n} divides q-1={cfg_q - 1}."
            )
    elif cfg_mode == "complete_linear":
        if (cfg_q - 1) % (2 * cfg_n) != 0:
            raise PqcLatticeError(
                f"Complete negacyclic NTT requires 2n={2 * cfg_n} | (q-1)={cfg_q - 1}; not satisfied for q={cfg_q}."
            )
    else:
        if (cfg_q - 1) % cfg_n != 0:
            raise PqcLatticeError(
                f"Incomplete quadratic-factor negacyclic NTT requires n={cfg_n} | (q-1)={cfg_q - 1}; not satisfied for q={cfg_q}."
            )

    root_order = 2 * cfg_n if cfg_mode == "complete_linear" else cfg_n
    if cfg_zeta is None:
        if cfg_q == KYBER_Q and cfg_n == KYBER_N and cfg_mode == "incomplete_quadratic":
            cfg_zeta = KYBER_ZETA
        elif cfg_q == DILITHIUM_Q and cfg_n == DILITHIUM_N and cfg_mode == "complete_linear":
            cfg_zeta = DILITHIUM_ZETA
        else:
            cfg_zeta = _find_primitive_pow2_root(root_order, cfg_q)
    else:
        cfg_zeta = _assert_int_range(cfg_zeta, 1, cfg_q - 1, "zeta")

    root_witness = _verify_primitive_pow2_root(cfg_zeta, root_order, cfg_q)
    if not root_witness["is_primitive_root_verified"]:
        raise PqcLatticeError(
            f"Provided zeta={cfg_zeta} is NOT a primitive {root_order}-th root of unity mod {cfg_q} "
            f"(zeta^{root_order // 2} mod q = {root_witness['zeta_pow_half_order_mod_q']}, expected {cfg_q - 1})."
        )

    log2_n = cfg_n.bit_length() - 1
    butterfly_layers = log2_n if cfg_mode == "complete_linear" else (log2_n - 1)
    base_case_degree = 1 if cfg_mode == "complete_linear" else 2
    scale_denom = cfg_n if cfg_mode == "complete_linear" else (cfg_n // 2)
    inv_scale = pow(scale_denom, -1, cfg_q)

    return {
        "preset": preset_label,
        "n": cfg_n,
        "q": cfg_q,
        "zeta": cfg_zeta,
        "ntt_mode": cfg_mode,
        "root_order": root_order,
        "butterfly_layers": butterfly_layers,
        "base_case_degree": base_case_degree,
        "inv_scale_factor": int(inv_scale),
        "root_of_unity_witness": root_witness,
    }


def _build_ntt_tables(n: int, q: int, zeta: int, ntt_mode: str) -> dict[str, Any]:
    """Build exact twiddle-factor tables for complete or incomplete negacyclic NTT."""
    log2_n = n.bit_length() - 1
    use_np = (q < (1 << 30))
    if ntt_mode == "incomplete_quadratic":
        bits = log2_n - 1
        fwd_layers: list[tuple[int, Any]] = []
        idx = 1
        length = n // 2
        while length >= 2:
            num_blocks = n // (2 * length)
            tw_list = [pow(zeta, _bit_reverse(idx + b, bits), q) for b in range(num_blocks)]
            idx += num_blocks
            fwd_layers.append((length, np.array(tw_list, dtype=np.int64).reshape(num_blocks, 1) if use_np else tw_list))
            length //= 2

        inv_layers: list[tuple[int, Any]] = []
        idx = (n // 2) - 1
        length = 2
        while length <= n // 2:
            num_blocks = n // (2 * length)
            tw_list = [pow(zeta, _bit_reverse(idx - b, bits), q) for b in range(num_blocks)]
            idx -= num_blocks
            inv_layers.append((length, np.array(tw_list, dtype=np.int64).reshape(num_blocks, 1) if use_np else tw_list))
            length *= 2

        gammas_list = [pow(zeta, 2 * _bit_reverse(i, bits) + 1, q) for i in range(n // 2)]
        gammas = np.array(gammas_list, dtype=np.int64) if use_np else gammas_list
        inv_scale = pow(n // 2, -1, q)
        return {
            "n": n,
            "q": q,
            "zeta": zeta,
            "ntt_mode": ntt_mode,
            "use_np": use_np,
            "fwd_layers": fwd_layers,
            "inv_layers": inv_layers,
            "gammas": gammas,
            "inv_scale": inv_scale,
        }

    # Complete linear-factor negacyclic NTT (FIPS-204 Dilithium style)
    bits = log2_n
    fwd_layers = []
    m = 0
    length = n // 2
    while length >= 1:
        num_blocks = n // (2 * length)
        tw_list = []
        for _ in range(num_blocks):
            m += 1
            tw_list.append(pow(zeta, _bit_reverse(m, bits), q))
        fwd_layers.append((length, np.array(tw_list, dtype=np.int64).reshape(num_blocks, 1) if use_np else tw_list))
        length //= 2

    inv_layers = []
    m = n
    length = 1
    while length < n:
        num_blocks = n // (2 * length)
        tw_list = []
        for _ in range(num_blocks):
            m -= 1
            tw_list.append((-pow(zeta, _bit_reverse(m, bits), q)) % q)
        inv_layers.append((length, np.array(tw_list, dtype=np.int64).reshape(num_blocks, 1) if use_np else tw_list))
        length *= 2

    inv_scale = pow(n, -1, q)
    return {
        "n": n,
        "q": q,
        "zeta": zeta,
        "ntt_mode": ntt_mode,
        "use_np": use_np,
        "fwd_layers": fwd_layers,
        "inv_layers": inv_layers,
        "gammas": None,
        "inv_scale": inv_scale,
    }


_NTT_TABLE_CACHE: dict[tuple[int, int, int, str], dict[str, Any]] = {}


def _get_ntt_tables(n: int, q: int, zeta: int, ntt_mode: str) -> dict[str, Any]:
    key = (n, q, zeta, ntt_mode)
    tbl = _NTT_TABLE_CACHE.get(key)
    if tbl is None:
        if len(_NTT_TABLE_CACHE) > 64:
            _NTT_TABLE_CACHE.clear()
        tbl = _build_ntt_tables(n, q, zeta, ntt_mode)
        _NTT_TABLE_CACHE[key] = tbl
    return tbl


def negacyclic_ntt_forward(poly: Sequence[int] | np.ndarray, *, n: int, q: int, zeta: int, ntt_mode: str) -> list[int]:
    """Exact forward negacyclic NTT over Z_q[X]/(X^n + 1)."""
    tbl = _get_ntt_tables(n, q, zeta, ntt_mode)
    if tbl["use_np"]:
        a = np.asarray(poly, dtype=np.int64).copy() % q
        for length, tw in tbl["fwd_layers"]:
            num_blocks = n // (2 * length)
            v = a.reshape(num_blocks, 2, length)
            t = (v[:, 1, :] * tw) % q
            u = v[:, 0, :].copy()
            v[:, 0, :] = (u + t) % q
            v[:, 1, :] = (u - t) % q
        return [int(x) for x in a.tolist()]

    a_list = [int(x) % q for x in poly]
    for length, tw_list in tbl["fwd_layers"]:
        for b_idx, z in enumerate(tw_list):
            start = b_idx * 2 * length
            for j in range(start, start + length):
                t = (z * a_list[j + length]) % q
                u = a_list[j]
                a_list[j] = (u + t) % q
                a_list[j + length] = (u - t) % q
    return a_list


def negacyclic_ntt_inverse(poly_hat: Sequence[int] | np.ndarray, *, n: int, q: int, zeta: int, ntt_mode: str) -> list[int]:
    """Exact inverse negacyclic NTT over Z_q[X]/(X^n + 1)."""
    tbl = _get_ntt_tables(n, q, zeta, ntt_mode)
    inv_scale = tbl["inv_scale"]
    if tbl["use_np"]:
        a = np.asarray(poly_hat, dtype=np.int64).copy() % q
        if ntt_mode == "incomplete_quadratic":
            for length, tw in tbl["inv_layers"]:
                num_blocks = n // (2 * length)
                v = a.reshape(num_blocks, 2, length)
                u = v[:, 0, :].copy()
                w = v[:, 1, :].copy()
                v[:, 0, :] = (u + w) % q
                v[:, 1, :] = ((w - u) * tw) % q
        else:
            for length, tw in tbl["inv_layers"]:
                num_blocks = n // (2 * length)
                v = a.reshape(num_blocks, 2, length)
                u = v[:, 0, :].copy()
                w = v[:, 1, :].copy()
                v[:, 0, :] = (u + w) % q
                v[:, 1, :] = ((u - w) * tw) % q
        return [int(x) for x in ((a * inv_scale) % q).tolist()]

    a_list = [int(x) % q for x in poly_hat]
    if ntt_mode == "incomplete_quadratic":
        for length, tw_list in tbl["inv_layers"]:
            for b_idx, z in enumerate(tw_list):
                start = b_idx * 2 * length
                for j in range(start, start + length):
                    u = a_list[j]
                    w = a_list[j + length]
                    a_list[j] = (u + w) % q
                    a_list[j + length] = (z * (w - u)) % q
    else:
        for length, tw_list in tbl["inv_layers"]:
            for b_idx, z in enumerate(tw_list):
                start = b_idx * 2 * length
                for j in range(start, start + length):
                    u = a_list[j]
                    w = a_list[j + length]
                    a_list[j] = (u + w) % q
                    a_list[j + length] = (z * (u - w)) % q
    return [(x * inv_scale) % q for x in a_list]


def negacyclic_ntt_multiply_domain(
    a_hat: Sequence[int] | np.ndarray,
    b_hat: Sequence[int] | np.ndarray,
    *,
    n: int,
    q: int,
    zeta: int,
    ntt_mode: str,
) -> list[int]:
    """Exact multiplication in the NTT domain (base-case quadratic for Kyber, pointwise for Dilithium)."""
    tbl = _get_ntt_tables(n, q, zeta, ntt_mode)
    if tbl["use_np"]:
        ah = np.asarray(a_hat, dtype=np.int64) % q
        bh = np.asarray(b_hat, dtype=np.int64) % q
        if ntt_mode == "incomplete_quadratic":
            gammas = tbl["gammas"]
            a0 = ah[0::2]
            a1 = ah[1::2]
            b0 = bh[0::2]
            b1 = bh[1::2]
            c0 = (a0 * b0 + ((a1 * b1) % q) * gammas) % q
            c1 = (a0 * b1 + a1 * b0) % q
            out = np.empty(n, dtype=np.int64)
            out[0::2] = c0
            out[1::2] = c1
            return [int(x) for x in out.tolist()]
        return [int(x) for x in ((ah * bh) % q).tolist()]

    if ntt_mode == "incomplete_quadratic":
        gammas = tbl["gammas"]
        out_list = [0] * n
        for i in range(n // 2):
            a0, a1 = int(a_hat[2 * i]) % q, int(a_hat[2 * i + 1]) % q
            b0, b1 = int(b_hat[2 * i]) % q, int(b_hat[2 * i + 1]) % q
            out_list[2 * i] = (a0 * b0 + a1 * b1 * gammas[i]) % q
            out_list[2 * i + 1] = (a0 * b1 + a1 * b0) % q
        return out_list
    return [(int(x) * int(y)) % q for x, y in zip(a_hat, b_hat)]


def negacyclic_poly_mul_ntt(
    a: Sequence[int],
    b: Sequence[int],
    *,
    n: int,
    q: int,
    zeta: int,
    ntt_mode: str,
) -> list[int]:
    """Compute a * b mod (X^n + 1, q) via exact negacyclic NTT."""
    ah = negacyclic_ntt_forward(a, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    bh = negacyclic_ntt_forward(b, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    ch = negacyclic_ntt_multiply_domain(ah, bh, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    return negacyclic_ntt_inverse(ch, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)


def schoolbook_negacyclic_mul(a: Sequence[int], b: Sequence[int], q: int) -> list[int]:
    """Independent exact O(n^2) schoolbook multiplication in Z_q[X]/(X^n + 1)."""
    n = len(a)
    if len(b) != n:
        raise PqcLatticeError(f"Polynomial length mismatch: len(a)={n} vs len(b)={len(b)}.")
    a_mod = [int(x) % q for x in a]
    b_mod = [int(x) % q for x in b]
    res = [0] * n
    for i, ai in enumerate(a_mod):
        if ai == 0:
            continue
        for j, bj in enumerate(b_mod):
            if bj == 0:
                continue
            idx = i + j
            if idx < n:
                res[idx] = (res[idx] + ai * bj) % q
            else:
                res[idx - n] = (res[idx - n] - ai * bj) % q
    return res


def _parse_poly_coeffs(raw: Any, n: int, q: int, name: str) -> list[int]:
    if not isinstance(raw, (list, tuple)):
        raise PqcLatticeError(f"Polynomial '{name}' must be a list of {n} integers.")
    if len(raw) != n:
        raise PqcLatticeError(f"Polynomial '{name}' length {len(raw)} does not match ring degree n={n}.")
    out: list[int] = []
    for idx, val in enumerate(raw):
        if isinstance(val, bool) or not isinstance(val, int):
            raise PqcLatticeError(f"Coefficient {name}[{idx}] must be an integer (not bool).")
        out.append(int(val) % q)
    return out


def _deterministic_poly(n: int, q: int, seed: int, domain: str) -> list[int]:
    raw = _shake256_bytes(seed, domain, n * 8)
    out: list[int] = []
    for i in range(n):
        word = int.from_bytes(raw[8 * i : 8 * (i + 1)], "little")
        out.append(word % q)
    return out


def negacyclic_ntt_ring_multiply_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact negacyclic NTT multiplication & zero-error schoolbook parity oracle."""
    _validate_allowed_keys(
        params,
        frozenset({"preset", "n", "q", "zeta", "ntt_mode", "poly_a", "poly_b", "seed", "include_vectors"}),
        "negacyclic_ntt_ring_multiply",
    )
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
    include_vectors = _assert_bool(params.get("include_vectors", True), "include_vectors")

    cfg = _resolve_ntt_config(
        preset=params.get("preset"),
        n=params.get("n"),
        q=params.get("q"),
        zeta=params.get("zeta"),
        ntt_mode=params.get("ntt_mode", "auto"),
    )
    n = cfg["n"]
    q = cfg["q"]
    zeta = cfg["zeta"]
    ntt_mode = cfg["ntt_mode"]

    if "poly_a" in params:
        poly_a = _parse_poly_coeffs(params["poly_a"], n, q, "poly_a")
    else:
        poly_a = _deterministic_poly(n, q, seed, f"ntt_poly_a_{cfg['preset']}_{n}_{q}")
    if "poly_b" in params:
        poly_b = _parse_poly_coeffs(params["poly_b"], n, q, "poly_b")
    else:
        poly_b = _deterministic_poly(n, q, seed, f"ntt_poly_b_{cfg['preset']}_{n}_{q}")

    ntt_a = negacyclic_ntt_forward(poly_a, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    ntt_b = negacyclic_ntt_forward(poly_b, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    ntt_prod = negacyclic_ntt_multiply_domain(ntt_a, ntt_b, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    prod_ntt = negacyclic_ntt_inverse(ntt_prod, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)

    # Independent schoolbook negacyclic multiplication
    prod_schoolbook = schoolbook_negacyclic_mul(poly_a, poly_b, q)

    # Independent round-trip checks
    rt_a = negacyclic_ntt_inverse(ntt_a, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    rt_b = negacyclic_ntt_inverse(ntt_b, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)

    def _centered_mod_diff(x: int, y: int, mod: int) -> int:
        d = (x - y) % mod
        return min(d, mod - d)

    mismatched_indices = [i for i in range(n) if prod_ntt[i] != prod_schoolbook[i]]
    max_abs_mod_error = max((_centered_mod_diff(prod_ntt[i], prod_schoolbook[i], q) for i in range(n)), default=0)
    rt_a_err = max((_centered_mod_diff(rt_a[i], poly_a[i], q) for i in range(n)), default=0)
    rt_b_err = max((_centered_mod_diff(rt_b[i], poly_b[i], q) for i in range(n)), default=0)

    # Linearity witness: NTT(a + b) == (NTT(a) + NTT(b)) mod q
    poly_sum = [(poly_a[i] + poly_b[i]) % q for i in range(n)]
    ntt_sum = negacyclic_ntt_forward(poly_sum, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    ntt_a_plus_b = [(ntt_a[i] + ntt_b[i]) % q for i in range(n)]
    linearity_verified = (ntt_sum == ntt_a_plus_b)

    # Negacyclic wrap witness: X^(n-1) * X == -1 == q - 1 mod (X^n + 1)
    x_poly = [0] * n
    x_poly[1] = 1
    xn_minus_1 = [0] * n
    xn_minus_1[n - 1] = 1
    wrap_prod = negacyclic_poly_mul_ntt(xn_minus_1, x_poly, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    expected_neg_one = [q - 1] + [0] * (n - 1)
    negacyclic_wrap_verified = (wrap_prod == expected_neg_one)

    exact_parity_verified = (
        len(mismatched_indices) == 0
        and max_abs_mod_error == 0
        and rt_a_err == 0
        and rt_b_err == 0
        and linearity_verified
        and negacyclic_wrap_verified
        and cfg["root_of_unity_witness"]["is_primitive_root_verified"]
    )

    result: dict[str, Any] = {
        "preset": cfg["preset"],
        "ring": f"Z_{q}[X]/(X^{n} + 1)",
        "n": n,
        "q": q,
        "zeta": zeta,
        "ntt_mode": ntt_mode,
        "butterfly_layers": cfg["butterfly_layers"],
        "base_case_degree": cfg["base_case_degree"],
        "inv_scale_factor": cfg["inv_scale_factor"],
        "root_of_unity_witness": cfg["root_of_unity_witness"],
        "exact_parity_verified": exact_parity_verified,
        "max_abs_mod_error": int(max_abs_mod_error),
        "mismatched_indices": mismatched_indices,
        "roundtrip_a_max_error": int(rt_a_err),
        "roundtrip_b_max_error": int(rt_b_err),
        "linearity_verified": linearity_verified,
        "negacyclic_wrap_verified": negacyclic_wrap_verified,
        "product_sha256": _canonical_sha256(prod_ntt),
        "schoolbook_sha256": _canonical_sha256(prod_schoolbook),
    }
    if include_vectors:
        result["poly_a"] = poly_a
        result["poly_b"] = poly_b
        result["ntt_a"] = ntt_a
        result["ntt_b"] = ntt_b
        result["ntt_product"] = ntt_prod
        result["product_ntt"] = prod_ntt
        result["product_schoolbook"] = prod_schoolbook

    return {
        "ok": True,
        "action": "negacyclic_ntt_ring_multiply",
        "verified": exact_parity_verified,
        "schema_version": SCHEMA_VERSION,
        "result": result,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Module-LWE / ML-KEM KeyGen, Encrypt, Decrypt & Noise Bound
# ---------------------------------------------------------------------------


def _center_mod_q(val: int, q: int) -> int:
    r = val % q
    half = (q - 1) // 2
    return r - q if r > half else r


def _compress_coeff(x: int, q: int, d: int) -> int:
    """FIPS-203 Compress_d(x) = round((2^d / q) * x) mod 2^d using exact integer arithmetic."""
    x_mod = x % q
    return ((2 * (x_mod << d) + q) // (2 * q)) & ((1 << d) - 1)


def _decompress_coeff(y: int, q: int, d: int) -> int:
    """FIPS-203 Decompress_d(y) = round((q / 2^d) * y) using exact integer arithmetic."""
    y_mod = y & ((1 << d) - 1)
    return (q * y_mod + (1 << (d - 1))) >> d


def _cbd_sample_poly(n: int, eta: int, seed: int, domain: str) -> list[int]:
    """Deterministic FIPS-203 Centered Binomial Distribution CBD_eta sampler in [-eta, +eta]."""
    total_bits = 2 * eta * n
    n_bytes = (total_bits + 7) // 8
    buf = _shake256_bytes(seed, domain, n_bytes)
    out: list[int] = []
    bit_pos = 0
    for _ in range(n):
        a_sum = 0
        for _ in range(eta):
            a_sum += (buf[bit_pos >> 3] >> (bit_pos & 7)) & 1
            bit_pos += 1
        b_sum = 0
        for _ in range(eta):
            b_sum += (buf[bit_pos >> 3] >> (bit_pos & 7)) & 1
            bit_pos += 1
        out.append(a_sum - b_sum)
    return out


def _cbd_pmf(eta: int) -> dict[int, float]:
    denom = float(1 << (2 * eta))
    return {m: math.comb(2 * eta, eta + m) / denom for m in range(-eta, eta + 1)}


def _sum_pmf(p1: Mapping[int, float], p2: Mapping[int, float]) -> dict[int, float]:
    out: dict[int, float] = {}
    for x, px in p1.items():
        for y, py in p2.items():
            s = x + y
            out[s] = out.get(s, 0.0) + px * py
    return out


def _prod_pmf(p1: Mapping[int, float], p2: Mapping[int, float]) -> dict[int, float]:
    out: dict[int, float] = {}
    for x, px in p1.items():
        for y, py in p2.items():
            z = x * y
            out[z] = out.get(z, 0.0) + px * py
    return out


def _compress_error_pmf(q: int, d: int) -> dict[int, float]:
    """Exact uniform quantization-error PMF of Decompress_d(Compress_d(x)) - x over Z_q."""
    out: dict[int, float] = {}
    inv_q = 1.0 / float(q)
    for x in range(q):
        c = _compress_coeff(x, q, d)
        dec = _decompress_coeff(c, q, d)
        err = _center_mod_q(dec - x, q)
        out[err] = out.get(err, 0.0) + inv_q
    return out


def _pmf_variance(pmf: Mapping[int, float]) -> float:
    mean = sum(x * p for x, p in pmf.items())
    return sum(((x - mean) ** 2) * p for x, p in pmf.items())


def _log_mgf(pmf: Mapping[int, float], t: float) -> float:
    mx = max(t * x for x in pmf)
    acc = sum(p * math.exp(t * x - mx) for x, p in pmf.items())
    return mx + math.log(acc)


def _pmf_to_array(pmf: Mapping[int, float]) -> tuple[int, np.ndarray]:
    lo = min(pmf)
    hi = max(pmf)
    arr = np.zeros(hi - lo + 1, dtype=np.float64)
    for k, v in pmf.items():
        arr[k - lo] = v
    return lo, arr


def _convolve_pmf_arrays(a: tuple[int, np.ndarray], b: tuple[int, np.ndarray], max_rad: int) -> tuple[int, np.ndarray]:
    lo1, arr1 = a
    lo2, arr2 = b
    lo = lo1 + lo2
    arr = np.convolve(arr1, arr2)
    hi = lo + len(arr) - 1
    if lo < -max_rad:
        cut = -max_rad - lo
        arr[cut] += float(arr[:cut].sum())
        arr = arr[cut:]
        lo = -max_rad
    if hi > max_rad:
        cut = max_rad - lo
        arr[cut] += float(arr[cut + 1 :].sum())
        arr = arr[: cut + 1]
    return lo, arr


def _pow_pmf_array(base: tuple[int, np.ndarray], exp: int, max_rad: int) -> tuple[int, np.ndarray]:
    res: tuple[int, np.ndarray] = (0, np.array([1.0], dtype=np.float64))
    cur = base
    e = exp
    while e > 0:
        if e & 1:
            res = _convolve_pmf_arrays(res, cur, max_rad)
        e >>= 1
        if e > 0:
            cur = _convolve_pmf_arrays(cur, cur, max_rad)
    return res


def compute_mlwe_dfr_bounds(
    *,
    n: int,
    k: int,
    q: int,
    eta1: int,
    eta2: int,
    du: int | None,
    dv: int | None,
) -> dict[str, Any]:
    """Compute exact Cramér-Chernoff DFR upper bound and exact coupled discrete-convolution DFR."""
    p_s = _cbd_pmf(eta1)
    p_e1 = _cbd_pmf(eta2)
    p_er = _prod_pmf(p_s, p_s)

    if du is not None and q <= 16384:
        p_du = _compress_error_pmf(q, du)
        p_e1_plus_du = _sum_pmf(p_e1, p_du)
    elif du is not None:
        # Uniform rounding bound for large q: [-round(q / 2^(du+1)), +round(q / 2^(du+1))]
        rad = max(1, int(round(q / float(1 << (du + 1)))))
        p_du = {m: 1.0 / float(2 * rad + 1) for m in range(-rad, rad + 1)}
        p_e1_plus_du = _sum_pmf(p_e1, p_du)
    else:
        p_du = {0: 1.0}
        p_e1_plus_du = p_e1

    if dv is not None and q <= 16384:
        p_dv = _compress_error_pmf(q, dv)
    elif dv is not None:
        rad = max(1, int(round(q / float(1 << (dv + 1)))))
        p_dv = {m: 1.0 / float(2 * rad + 1) for m in range(-rad, rad + 1)}
    else:
        p_dv = {0: 1.0}

    # Coupled FIPS-203 term: s_j * (e_{1,j} + Delta u_j)
    p_s_e1du = _prod_pmf(p_s, p_e1_plus_du)

    # Exact theoretical noise variance
    var_dec = (
        k * n * _pmf_variance(p_er)
        + k * n * _pmf_variance(p_s_e1du)
        + _pmf_variance(p_e1)
        + _pmf_variance(p_dv)
    )
    std_dec = math.sqrt(max(var_dec, 0.0))

    threshold_fail = (q // 4) + 1  # |e| >= floor(q/4) + 1 = ceil(q/4) causes bit error

    def phi(t: float) -> float:
        return (
            k * n * _log_mgf(p_er, t)
            + k * n * _log_mgf(p_s_e1du, t)
            + _log_mgf(p_e1, t)
            + _log_mgf(p_dv, t)
            - t * float(threshold_fail)
        )

    # Strictly convex minimization via bracketed golden-section search
    lo = 1e-9
    hi = 0.25
    while hi < 64.0 and phi(hi) < phi(hi * 0.5):
        hi *= 2.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a)
    d_pt = a + gr * (b - a)
    fc, fd = phi(c), phi(d_pt)
    for _ in range(120):
        if fc < fd:
            b, d_pt, fd = d_pt, c, fc
            c = b - gr * (b - a)
            fc = phi(c)
        else:
            a, c, fc = c, d_pt, fd
            d_pt = a + gr * (b - a)
            fd = phi(d_pt)
    t_star = 0.5 * (a + b)
    phi_star = min(phi(t_star), 0.0)

    log2_single = min(0.0, (math.log(2.0) + phi_star) / math.log(2.0))
    log2_union = min(0.0, log2_single + math.log2(float(n)))
    union_prob = 2.0 ** log2_union if log2_union > -1000.0 else 0.0

    # Exact discrete convolution PMF (when q <= 16384 so support radius is small and exact)
    exact_conv_log2_single: float | None = None
    exact_conv_log2_union: float | None = None
    chernoff_dominates_exact: bool | None = None
    if q <= 16384 and threshold_fail <= 4096:
        max_rad = threshold_fail + 64
        tot = _pow_pmf_array(_pmf_to_array(p_er), k * n, max_rad)
        tot = _convolve_pmf_arrays(tot, _pow_pmf_array(_pmf_to_array(p_s_e1du), k * n, max_rad), max_rad)
        tot = _convolve_pmf_arrays(tot, _pmf_to_array(p_e1), max_rad)
        tot = _convolve_pmf_arrays(tot, _pmf_to_array(p_dv), max_rad)
        lo_idx, arr = tot
        tail = float(sum(float(arr[i]) for i in range(len(arr)) if abs(lo_idx + i) >= threshold_fail))
        if tail > 0.0:
            exact_conv_log2_single = math.log2(tail)
            exact_conv_log2_union = min(0.0, exact_conv_log2_single + math.log2(float(n)))
            chernoff_dominates_exact = bool(exact_conv_log2_union <= log2_union + 1e-6)
        else:
            exact_conv_log2_single = -1074.0
            exact_conv_log2_union = -1074.0 + math.log2(float(n))
            chernoff_dominates_exact = True

    return {
        "failure_threshold_strict": int(threshold_fail),
        "safe_noise_max_abs": int(q // 4),
        "noise_variance_exact": float(var_dec),
        "noise_std_exact": float(std_dec),
        "chernoff_optimal_t": float(t_star),
        "chernoff_log2_single_coeff_bound": float(log2_single),
        "chernoff_log2_union_bound": float(log2_union),
        "chernoff_union_bound_prob": float(union_prob),
        "exact_conv_log2_single_coeff": exact_conv_log2_single,
        "exact_conv_log2_union_bound": exact_conv_log2_union,
        "chernoff_dominates_exact_conv": chernoff_dominates_exact,
    }


def _poly_add_mod(a: Sequence[int], b: Sequence[int], q: int) -> list[int]:
    return [(int(x) + int(y)) % q for x, y in zip(a, b)]


def _poly_sub_mod(a: Sequence[int], b: Sequence[int], q: int) -> list[int]:
    return [(int(x) - int(y)) % q for x, y in zip(a, b)]


def _run_single_mlwe_cycle(
    *,
    n: int,
    k: int,
    q: int,
    zeta: int,
    ntt_mode: str,
    eta1: int,
    eta2: int,
    du: int | None,
    dv: int | None,
    message_bits: list[int],
    seed: int,
    trial_idx: int,
) -> dict[str, Any]:
    """Run one complete deterministic Module-LWE KeyGen / Encrypt / Decrypt cycle via exact NTT."""
    tag = f"mlwe_t{trial_idx}_n{n}_k{k}_q{q}"

    # 1. KeyGen: A in R_q^(k x k), s_vec, e_vec <- CBD_eta1^k, t = A*s + e
    mat_a_ntt: list[list[list[int]]] = []
    for i in range(k):
        row_ntt: list[list[int]] = []
        for j in range(k):
            a_ij = _deterministic_poly(n, q, seed, f"{tag}_A_{i}_{j}")
            row_ntt.append(negacyclic_ntt_forward(a_ij, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode))
        mat_a_ntt.append(row_ntt)

    s_vec = [_cbd_sample_poly(n, eta1, seed, f"{tag}_s_{i}") for i in range(k)]
    e_vec = [_cbd_sample_poly(n, eta1, seed, f"{tag}_e_{i}") for i in range(k)]
    s_ntt = [negacyclic_ntt_forward(p, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode) for p in s_vec]

    t_vec: list[list[int]] = []
    t_ntt: list[list[int]] = []
    for i in range(k):
        acc_hat = [0] * n
        for j in range(k):
            prod_hat = negacyclic_ntt_multiply_domain(mat_a_ntt[i][j], s_ntt[j], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
            acc_hat = _poly_add_mod(acc_hat, prod_hat, q)
        as_i = negacyclic_ntt_inverse(acc_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        t_i = _poly_add_mod(as_i, e_vec[i], q)
        t_vec.append(t_i)
        t_ntt.append(negacyclic_ntt_forward(t_i, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode))

    # 2. Encrypt: r <- CBD_eta1^k, e1 <- CBD_eta2^k, e2 <- CBD_eta2
    r_vec = [_cbd_sample_poly(n, eta1, seed, f"{tag}_r_{i}") for i in range(k)]
    e1_vec = [_cbd_sample_poly(n, eta2, seed, f"{tag}_e1_{i}") for i in range(k)]
    e2_poly = _cbd_sample_poly(n, eta2, seed, f"{tag}_e2")
    r_ntt = [negacyclic_ntt_forward(p, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode) for p in r_vec]

    # u = A^T * r + e1
    u_raw: list[list[int]] = []
    for j in range(k):
        acc_hat = [0] * n
        for i in range(k):
            prod_hat = negacyclic_ntt_multiply_domain(mat_a_ntt[i][j], r_ntt[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
            acc_hat = _poly_add_mod(acc_hat, prod_hat, q)
        atr_j = negacyclic_ntt_inverse(acc_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        u_raw.append(_poly_add_mod(atr_j, e1_vec[j], q))

    # v = t^T * r + e2 + mu where mu = Decompress_1(m) = (q + 1) // 2 * m
    half_q_enc = (q + 1) // 2
    mu_poly = [half_q_enc if bit == 1 else 0 for bit in message_bits]
    tr_hat = [0] * n
    for i in range(k):
        prod_hat = negacyclic_ntt_multiply_domain(t_ntt[i], r_ntt[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        tr_hat = _poly_add_mod(tr_hat, prod_hat, q)
    tr_poly = negacyclic_ntt_inverse(tr_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    v_raw = _poly_add_mod(_poly_add_mod(tr_poly, e2_poly, q), mu_poly, q)

    # Optional FIPS-203 ciphertext compression
    if du is not None:
        u_ct = [[_decompress_coeff(_compress_coeff(c, q, du), q, du) for c in poly] for poly in u_raw]
        delta_u = [[_center_mod_q(u_ct[i][j] - u_raw[i][j], q) for j in range(n)] for i in range(k)]
    else:
        u_ct = u_raw
        delta_u = [[0] * n for _ in range(k)]

    if dv is not None:
        v_ct = [_decompress_coeff(_compress_coeff(c, q, dv), q, dv) for c in v_raw]
        delta_v = [_center_mod_q(v_ct[j] - v_raw[j], q) for j in range(n)]
    else:
        v_ct = v_raw
        delta_v = [0] * n

    # 3. Decrypt: w = v' - s^T u'
    su_hat = [0] * n
    for i in range(k):
        u_i_hat = negacyclic_ntt_forward(u_ct[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        prod_hat = negacyclic_ntt_multiply_domain(s_ntt[i], u_i_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        su_hat = _poly_add_mod(su_hat, prod_hat, q)
    su_poly = negacyclic_ntt_inverse(su_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    w_poly = _poly_sub_mod(v_ct, su_poly, q)

    recovered_bits = [_compress_coeff(c, q, 1) for c in w_poly]
    bit_errors = sum(1 for a, b in zip(message_bits, recovered_bits) if a != b)

    # 4. Exact algebraic noise decomposition witness:
    #    e_dec = e^T r - s^T (e_1 + delta_u) + e_2 + delta_v (mod q)
    e_dec_direct = [_center_mod_q(w_poly[j] - mu_poly[j], q) for j in range(n)]

    alg_hat = [0] * n
    for i in range(k):
        e_i_hat = negacyclic_ntt_forward(e_vec[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        er_hat = negacyclic_ntt_multiply_domain(e_i_hat, r_ntt[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        e1_du_i = [(e1_vec[i][j] + delta_u[i][j]) % q for j in range(n)]
        e1_du_hat = negacyclic_ntt_forward(e1_du_i, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        se1du_hat = negacyclic_ntt_multiply_domain(s_ntt[i], e1_du_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        alg_hat = _poly_add_mod(alg_hat, _poly_sub_mod(er_hat, se1du_hat, q), q)
    alg_poly = negacyclic_ntt_inverse(alg_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
    e_dec_algebraic = [_center_mod_q(alg_poly[j] + e2_poly[j] + delta_v[j], q) for j in range(n)]

    noise_decomposition_exact_match = (e_dec_direct == e_dec_algebraic)
    noise_inf_norm = max((abs(x) for x in e_dec_direct), default=0)
    noise_l2_norm = math.sqrt(float(sum(x * x for x in e_dec_direct)))
    threshold_q_over_4 = q // 4

    return {
        "recovered_bits": recovered_bits,
        "bit_errors": int(bit_errors),
        "exact_zero_error_recovery": bool(bit_errors == 0),
        "noise_decomposition_exact_match": noise_decomposition_exact_match,
        "noise_inf_norm": int(noise_inf_norm),
        "noise_l2_norm": float(noise_l2_norm),
        "threshold_q_over_4": int(threshold_q_over_4),
        "within_decryption_threshold": bool(noise_inf_norm <= threshold_q_over_4),
        "noise_margin_ratio": float(noise_inf_norm / (q / 4.0)),
        "strict_margin_remaining": int(threshold_q_over_4 - noise_inf_norm),
        "s_inf_norm": int(max(abs(c) for p in s_vec for c in p)),
        "e_inf_norm": int(max(abs(c) for p in e_vec for c in p)),
        "delta_u_inf_norm": int(max(abs(c) for p in delta_u for c in p)),
        "delta_v_inf_norm": int(max(abs(c) for c in delta_v)),
        "e_dec_sample_first_16": e_dec_direct[:16],
    }


def mlwe_kyber_toy_and_noise_bound_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Deterministic Module-LWE KeyGen/Encrypt/Decrypt, noise margin & Chernoff DFR."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "preset",
                "n",
                "k",
                "q",
                "eta1",
                "eta2",
                "du",
                "dv",
                "use_compression",
                "message_bits",
                "seed",
                "num_trials",
            }
        ),
        "mlwe_kyber_toy_and_noise_bound",
    )
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
    num_trials = _assert_int_range(params.get("num_trials", 1), 1, MAX_MLWE_TRIALS, "num_trials")
    use_compression = _assert_bool(params.get("use_compression", True), "use_compression")

    preset_raw = params.get("preset", "ML-KEM-512")
    if preset_raw is not None:
        if not isinstance(preset_raw, str):
            raise PqcLatticeError("Parameter 'preset' must be a string or None.")
        p_lookup = {k_p.lower().replace("-", "_"): k_p for k_p in ML_KEM_PRESETS}
        norm = preset_raw.strip().lower().replace("-", "_")
        if norm == "custom":
            base_cfg = {"n": 32, "k": 2, "q": KYBER_Q, "eta1": 2, "eta2": 2, "du": 10, "dv": 4}
            preset_name = "custom"
        elif norm in p_lookup:
            preset_name = p_lookup[norm]
            base_cfg = dict(ML_KEM_PRESETS[preset_name])
        else:
            raise PqcLatticeError(
                f"Unknown ML-KEM/MLWE preset {preset_raw!r}. Valid: {sorted(ML_KEM_PRESETS.keys()) + ['custom']}."
            )
    else:
        preset_name = "custom"
        base_cfg = {"n": 32, "k": 2, "q": KYBER_Q, "eta1": 2, "eta2": 2, "du": 10, "dv": 4}

    n = _assert_int_range(params.get("n", base_cfg["n"]), 4, 256, "n")
    if n not in ALLOWED_MLWE_DEGREES:
        raise PqcLatticeError(f"Degree n={n} must be a power of 2 in {ALLOWED_MLWE_DEGREES}.")
    k = _assert_int_range(params.get("k", base_cfg["k"]), 1, MAX_MLWE_K, "k")
    q = _assert_int_range(params.get("q", base_cfg["q"]), 17, MAX_MLWE_Q, "q")
    eta1 = _assert_int_range(params.get("eta1", base_cfg["eta1"]), 1, MAX_MLWE_ETA, "eta1")
    eta2 = _assert_int_range(params.get("eta2", base_cfg["eta2"]), 1, MAX_MLWE_ETA, "eta2")

    du: int | None
    dv: int | None
    if use_compression:
        raw_du = params.get("du", base_cfg["du"])
        raw_dv = params.get("dv", base_cfg["dv"])
        du = None if raw_du is None else _assert_int_range(raw_du, 1, 20, "du")
        dv = None if raw_dv is None else _assert_int_range(raw_dv, 1, 20, "dv")
    else:
        du = None
        dv = None

    ntt_cfg = _resolve_ntt_config(n=n, q=q, ntt_mode="auto")

    if "message_bits" in params:
        raw_msg = params["message_bits"]
        if not isinstance(raw_msg, (list, tuple)) or len(raw_msg) != n:
            raise PqcLatticeError(f"Parameter 'message_bits' must be a list of exactly {n} bits (0 or 1).")
        msg_bits = []
        for idx, b in enumerate(raw_msg):
            if isinstance(b, bool) or not isinstance(b, int) or b not in (0, 1):
                raise PqcLatticeError(f"message_bits[{idx}] must be integer 0 or 1.")
            msg_bits.append(int(b))
    else:
        msg_bytes = _shake256_bytes(seed, f"mlwe_msg_{preset_name}_{n}", (n + 7) // 8)
        msg_bits = [(msg_bytes[i >> 3] >> (i & 7)) & 1 for i in range(n)]

    trials: list[dict[str, Any]] = []
    for t_idx in range(num_trials):
        t_msg = msg_bits if t_idx == 0 else [
            (_shake256_bytes(seed, f"mlwe_msg_{t_idx}_{n}", (n + 7) // 8)[i >> 3] >> (i & 7)) & 1 for i in range(n)
        ]
        trials.append(
            _run_single_mlwe_cycle(
                n=n,
                k=k,
                q=q,
                zeta=ntt_cfg["zeta"],
                ntt_mode=ntt_cfg["ntt_mode"],
                eta1=eta1,
                eta2=eta2,
                du=du,
                dv=dv,
                message_bits=t_msg,
                seed=seed,
                trial_idx=t_idx,
            )
        )

    primary = trials[0]
    dfr_bounds = compute_mlwe_dfr_bounds(n=n, k=k, q=q, eta1=eta1, eta2=eta2, du=du, dv=dv)

    trials_zero_error = sum(1 for tr in trials if tr["exact_zero_error_recovery"])
    all_decomp_exact = all(tr["noise_decomposition_exact_match"] for tr in trials)
    max_obs_noise = max(tr["noise_inf_norm"] for tr in trials)
    verified = (
        trials_zero_error == num_trials
        and all_decomp_exact
        and max_obs_noise <= (q // 4)
        and (dfr_bounds["chernoff_dominates_exact_conv"] is not False)
    )

    result: dict[str, Any] = {
        "preset": preset_name,
        "parameters": {
            "n": n,
            "k": k,
            "q": q,
            "eta1": eta1,
            "eta2": eta2,
            "du": du,
            "dv": dv,
            "use_compression": use_compression,
            "ntt_mode": ntt_cfg["ntt_mode"],
            "zeta": ntt_cfg["zeta"],
        },
        "primary_trial": {
            "bit_errors": primary["bit_errors"],
            "exact_zero_error_recovery": primary["exact_zero_error_recovery"],
            "noise_decomposition_exact_match": primary["noise_decomposition_exact_match"],
            "noise_inf_norm": primary["noise_inf_norm"],
            "noise_l2_norm": primary["noise_l2_norm"],
            "threshold_q_over_4": primary["threshold_q_over_4"],
            "exact_boundary_q_over_4": q / 4.0,
            "strict_margin_remaining": primary["strict_margin_remaining"],
            "noise_margin_ratio": primary["noise_margin_ratio"],
            "within_decryption_threshold": primary["within_decryption_threshold"],
            "s_inf_norm": primary["s_inf_norm"],
            "e_inf_norm": primary["e_inf_norm"],
            "delta_u_inf_norm": primary["delta_u_inf_norm"],
            "delta_v_inf_norm": primary["delta_v_inf_norm"],
            "e_dec_sample_first_16": primary["e_dec_sample_first_16"],
            "message_bits_sha256": _canonical_sha256(msg_bits),
            "recovered_bits_sha256": _canonical_sha256(primary["recovered_bits"]),
            "recovered_message_bits": primary["recovered_bits"] if n <= 64 else primary["recovered_bits"][:32],
        },
        "multi_trial_summary": {
            "num_trials": num_trials,
            "trials_zero_error": trials_zero_error,
            "all_noise_decompositions_exact": all_decomp_exact,
            "max_observed_noise_inf_norm": int(max_obs_noise),
            "threshold_q_over_4": int(q // 4),
            "max_observed_margin_ratio": float(max_obs_noise / (q / 4.0)),
        },
        "decryption_failure_probability": dfr_bounds,
    }

    return {
        "ok": True,
        "action": "mlwe_kyber_toy_and_noise_bound",
        "verified": verified,
        "schema_version": SCHEMA_VERSION,
        "result": result,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Exact-Q LLL Lattice Basis Reduction & Babai Nearest-Plane CVP
# ---------------------------------------------------------------------------


def _exact_round_fraction(f: Fraction) -> int:
    """Exact nearest-integer rounding: floor(f + 1/2), guaranteeing |f - round(f)| <= 1/2."""
    return (2 * f.numerator + f.denominator) // (2 * f.denominator)


def _exact_dot_frac(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    acc = Fraction(0)
    for a, b in zip(u, v):
        acc += a * b
    return acc


def _exact_gram_schmidt(basis: Sequence[Sequence[int]]) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Exact rational Gram-Schmidt orthogonalization over Q with zero floating-point drift."""
    m = len(basis)
    d = len(basis[0])
    b_star: list[list[Fraction]] = []
    mu: list[list[Fraction]] = [[Fraction(0) for _ in range(m)] for _ in range(m)]
    b_norms_sq: list[Fraction] = []

    for i in range(m):
        mu[i][i] = Fraction(1)
        vec = [Fraction(x, 1) for x in basis[i]]
        for j in range(i):
            dot_ij = _exact_dot_frac([Fraction(x, 1) for x in basis[i]], b_star[j])
            mu_ij = dot_ij / b_norms_sq[j]
            mu[i][j] = mu_ij
            if mu_ij != 0:
                bj = b_star[j]
                vec = [vec[c] - mu_ij * bj[c] for c in range(d)]
        norm_sq = _exact_dot_frac(vec, vec)
        if norm_sq == 0:
            raise PqcLatticeError(f"Basis rows are linearly dependent at row index {i}; full row rank required.")
        b_star.append(vec)
        b_norms_sq.append(norm_sq)

    return b_star, mu, b_norms_sq


def _exact_int_matmul(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> list[list[int]]:
    rows = len(a)
    inner = len(b)
    cols = len(b[0])
    out = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        ai = a[i]
        oi = out[i]
        for k in range(inner):
            aik = ai[k]
            if aik == 0:
                continue
            bk = b[k]
            for j in range(cols):
                oi[j] += aik * bk[j]
    return out


def _exact_int_det_bareiss(mat: Sequence[Sequence[int]]) -> int:
    """Exact fraction-free Bareiss integer determinant."""
    n = len(mat)
    if n == 0:
        return 1
    m = [[int(x) for x in row] for row in mat]
    sign = 1
    prev_pivot = 1
    for k in range(n):
        pivot_row = -1
        for r in range(k, n):
            if m[r][k] != 0:
                pivot_row = r
                break
        if pivot_row == -1:
            return 0
        if pivot_row != k:
            m[k], m[pivot_row] = m[pivot_row], m[k]
            sign = -sign
        pivot = m[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                m[i][j] = (m[i][j] * pivot - m[i][k] * m[k][j]) // prev_pivot
            m[i][k] = 0
        prev_pivot = pivot
    return sign * m[n - 1][n - 1]


def _exact_unimodular_inverse(u_mat: Sequence[Sequence[int]]) -> list[list[int]]:
    """Compute exact integer inverse of a unimodular matrix (|det(U)| == 1) via exact Fraction Gauss-Jordan."""
    n = len(u_mat)
    aug = [
        [Fraction(int(u_mat[i][j]), 1) for j in range(n)] + [Fraction(1 if i == j else 0, 1) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv == -1:
            raise PqcLatticeError("Transformation matrix U is singular (not unimodular).")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        p_val = aug[col][col]
        aug[col] = [x / p_val for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    inv_int: list[list[int]] = []
    for r in range(n):
        row_out: list[int] = []
        for c in range(n, 2 * n):
            val = aug[r][c]
            if val.denominator != 1:
                raise PqcLatticeError("Matrix inverse is non-integral; matrix is not unimodular.")
            row_out.append(int(val.numerator))
        inv_int.append(row_out)
    return inv_int


def _exact_gram_det(basis: Sequence[Sequence[int]]) -> int:
    """Exact integer determinant of the Gram matrix G = B @ B^T."""
    m = len(basis)
    d = len(basis[0])
    gram = [[sum(int(basis[i][c]) * int(basis[j][c]) for c in range(d)) for j in range(m)] for i in range(m)]
    return _exact_int_det_bareiss(gram)


def lll_reduce_exact_q(
    basis: Sequence[Sequence[int]],
    delta: Fraction = Fraction(3, 4),
    *,
    max_swaps: int = MAX_LLL_SWAPS,
) -> dict[str, Any]:
    """Exact rational LLL reduction with unimodular witness U and from-scratch independent verification."""
    if not (Fraction(1, 4) < delta < Fraction(1, 1)):
        raise PqcLatticeError(f"LLL Lovasz parameter delta={delta} must satisfy 1/4 < delta < 1.")
    m = len(basis)
    d = len(basis[0])
    b_orig = [[int(x) for x in row] for row in basis]
    b_cur = [list(row) for row in b_orig]
    u_cur = [[1 if i == j else 0 for j in range(m)] for i in range(m)]

    # Initial GSO (also checks full row rank)
    _, mu, b_norms = _exact_gram_schmidt(b_cur)

    swaps = 0
    size_reductions = 0
    k = 1
    while k < m:
        # Size-reduce row k against j = k-1 down to 0
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q_int = _exact_round_fraction(mu[k][j])
                if q_int != 0:
                    size_reductions += 1
                    bk = b_cur[k]
                    bj = b_cur[j]
                    for c in range(d):
                        bk[c] -= q_int * bj[c]
                    uk = u_cur[k]
                    uj = u_cur[j]
                    for c in range(m):
                        uk[c] -= q_int * uj[c]
                    for l_idx in range(j):
                        mu[k][l_idx] -= q_int * mu[j][l_idx]
                    mu[k][j] -= q_int

        # Exact rational Lovasz condition: B_k >= (delta - mu_{k,k-1}^2) * B_{k-1}
        mu_prev = mu[k][k - 1]
        if b_norms[k] >= (delta - mu_prev * mu_prev) * b_norms[k - 1]:
            k += 1
        else:
            swaps += 1
            if swaps > max_swaps:
                raise PqcLatticeError(f"LLL exceeded max_swaps={max_swaps}; aborting fail-closed.")
            # Swap rows k and k-1 in B and U
            b_cur[k], b_cur[k - 1] = b_cur[k - 1], b_cur[k]
            u_cur[k], u_cur[k - 1] = u_cur[k - 1], u_cur[k]

            # Exact incremental GSO update
            b_prev = b_norms[k - 1]
            b_k = b_norms[k]
            b_new_prev = b_k + mu_prev * mu_prev * b_prev
            mu_new = (mu_prev * b_prev) / b_new_prev
            b_new_k = (b_k * b_prev) / b_new_prev

            for j in range(k - 1):
                mu[k - 1][j], mu[k][j] = mu[k][j], mu[k - 1][j]
            for i in range(k + 1, m):
                t_val = mu[i][k]
                mu[i][k] = mu[i][k - 1] - mu_prev * t_val
                mu[i][k - 1] = t_val + mu_new * mu[i][k]

            b_norms[k - 1] = b_new_prev
            b_norms[k] = b_new_k
            mu[k][k - 1] = mu_new
            k = max(k - 1, 1)

    # ------------------------------------------------------------------
    # INDEPENDENT FROM-SCRATCH VERIFIER (ZERO TRUST IN INCREMENTAL GSO!)
    # ------------------------------------------------------------------
    ub_prod = _exact_int_matmul(u_cur, b_orig)
    transform_exact_match = (ub_prod == b_cur)

    det_u = _exact_int_det_bareiss(u_cur)
    unimodular_verified = (abs(det_u) == 1)
    u_inv = _exact_unimodular_inverse(u_cur) if unimodular_verified else None
    identity_m = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    u_inv_verified = (
        u_inv is not None
        and _exact_int_matmul(u_cur, u_inv) == identity_m
        and _exact_int_matmul(u_inv, b_cur) == b_orig
    )

    # Fresh exact rational Gram-Schmidt on B_red
    b_star_fresh, mu_fresh, b_norms_fresh = _exact_gram_schmidt(b_cur)

    # 1. Size-Reduction check: |mu_{i,j}| <= 1/2 for all 0 <= j < i < m
    max_abs_mu = Fraction(0)
    size_reduced_verified = True
    for i in range(m):
        for j in range(i):
            amu = abs(mu_fresh[i][j])
            if amu > max_abs_mu:
                max_abs_mu = amu
            if amu > Fraction(1, 2):
                size_reduced_verified = False

    # 2. Lovasz condition check: delta * ||b*_{k-1}||^2 <= ||b*_k + mu_{k,k-1} b*_{k-1}||^2
    lovasz_verified = True
    min_lovasz_ratio: Fraction | None = None
    lovasz_checks: list[dict[str, Any]] = []
    for idx in range(1, m):
        lhs = delta * b_norms_fresh[idx - 1]
        # Directly form vector v = b*_k + mu_{k,k-1} * b*_{k-1} and take exact norm^2!
        v_proj = [
            b_star_fresh[idx][c] + mu_fresh[idx][idx - 1] * b_star_fresh[idx - 1][c]
            for c in range(d)
        ]
        rhs = _exact_dot_frac(v_proj, v_proj)
        ratio = rhs / b_norms_fresh[idx - 1]
        ok_k = (lhs <= rhs)
        if not ok_k:
            lovasz_verified = False
        if min_lovasz_ratio is None or ratio < min_lovasz_ratio:
            min_lovasz_ratio = ratio
        lovasz_checks.append(
            {
                "k": idx,
                "lhs_exact": _fraction_str(lhs),
                "rhs_exact": _fraction_str(rhs),
                "ratio_exact": _fraction_str(ratio),
                "ratio_float": float(ratio),
                "passed": ok_k,
            }
        )

    # 3. Exact Gram determinant volume invariance: det(B B^T) == det(B_red B_red^T) == prod ||b*_i||^2
    gram_det_orig = _exact_gram_det(b_orig)
    gram_det_red = _exact_gram_det(b_cur)
    gso_prod = Fraction(1)
    for bn in b_norms_fresh:
        gso_prod *= bn
    volume_invariance_verified = (
        gram_det_orig == gram_det_red
        and gso_prod.denominator == 1
        and int(gso_prod.numerator) == gram_det_red
        and gram_det_red > 0
    )

    # 4. Exact LLL Hermite theoretical bound on first vector:
    #    ||b_0||^(2m) <= alpha^(m*(m-1)/2) * det(B B^T), where alpha = 1 / (delta - 1/4)
    alpha = Fraction(1, 1) / (delta - Fraction(1, 4))
    b0_norm_sq = Fraction(sum(x * x for x in b_cur[0]), 1)
    lhs_bound = b0_norm_sq ** m
    # alpha^(m*(m-1)/2): note m*(m-1)//2 is always an integer!
    rhs_bound = (alpha ** (m * (m - 1) // 2)) * Fraction(gram_det_red, 1)
    lll_first_vector_bound_verified = (lhs_bound <= rhs_bound)

    # Norms and orthogonality defects (arbitrary-precision int math.log avoids float64 overflow!)
    orig_norms = [math.sqrt(float(sum(x * x for x in row))) for row in b_orig]
    red_norms = [math.sqrt(float(sum(x * x for x in row))) for row in b_cur]
    log_vol = 0.5 * math.log(gram_det_red)
    vol_root_m = math.exp(log_vol / float(m))
    log_od_before = sum(math.log(max(v, 1e-300)) for v in orig_norms) - log_vol
    log_od_after = sum(math.log(max(v, 1e-300)) for v in red_norms) - log_vol
    od_before = math.exp(log_od_before) if log_od_before < 700.0 else None
    od_after = math.exp(log_od_after) if log_od_after < 700.0 else None
    hermite_factor = red_norms[0] / vol_root_m

    all_lll_verified = (
        transform_exact_match
        and unimodular_verified
        and u_inv_verified
        and size_reduced_verified
        and lovasz_verified
        and volume_invariance_verified
        and lll_first_vector_bound_verified
    )

    return {
        "m": m,
        "d": d,
        "delta_exact": _fraction_str(delta),
        "delta_float": float(delta),
        "reduced_basis": b_cur,
        "unimodular_U": u_cur,
        "unimodular_U_inv": u_inv,
        "det_U": int(det_u),
        "swaps": swaps,
        "size_reductions": size_reductions,
        "transform_exact_match": transform_exact_match,
        "unimodular_verified": unimodular_verified,
        "u_inv_verified": u_inv_verified,
        "size_reduced_verified": size_reduced_verified,
        "max_abs_mu_exact": _fraction_str(max_abs_mu),
        "max_abs_mu_float": float(max_abs_mu),
        "lovasz_condition_verified": lovasz_verified,
        "min_lovasz_ratio_exact": _fraction_str(min_lovasz_ratio) if min_lovasz_ratio is not None else None,
        "min_lovasz_ratio_float": float(min_lovasz_ratio) if min_lovasz_ratio is not None else None,
        "lovasz_checks": lovasz_checks,
        "volume_invariance_verified": volume_invariance_verified,
        "gram_determinant_exact": str(gram_det_red),
        "lll_first_vector_bound_verified": lll_first_vector_bound_verified,
        "shortest_vector_norm_before": float(min(orig_norms)),
        "shortest_vector_norm_after": float(red_norms[0]),
        "first_vector_norm_after": float(red_norms[0]),
        "orthogonality_defect_before": float(od_before) if od_before is not None else None,
        "orthogonality_defect_after": float(od_after) if od_after is not None else None,
        "log10_orthogonality_defect_before": float(log_od_before / math.log(10.0)),
        "log10_orthogonality_defect_after": float(log_od_after / math.log(10.0)),
        "hermite_factor_gamma": float(hermite_factor),
        "all_lll_verified": all_lll_verified,
        "_fresh_b_star": b_star_fresh,
        "_fresh_b_norms": b_norms_fresh,
    }


def babai_nearest_plane_cvp_exact_q(
    b_orig: Sequence[Sequence[int]],
    b_red: Sequence[Sequence[int]],
    u_mat: Sequence[Sequence[int]],
    b_star: Sequence[Sequence[Fraction]],
    b_norms: Sequence[Fraction],
    target: Sequence[Fraction],
) -> dict[str, Any]:
    """Exact rational Babai Nearest-Plane CVP solver with fundamental-parallelepiped proof."""
    m = len(b_red)
    d = len(b_red[0])
    if len(target) != d:
        raise PqcLatticeError(f"CVP target dimension {len(target)} does not match ambient dimension d={d}.")

    w = list(target)
    coeffs_red = [0] * m
    for i in range(m - 1, -1, -1):
        proj = _exact_dot_frac(w, b_star[i]) / b_norms[i]
        c_i = _exact_round_fraction(proj)
        coeffs_red[i] = c_i
        if c_i != 0:
            bi = b_red[i]
            w = [w[col] - Fraction(c_i * bi[col], 1) for col in range(d)]

    # Lattice vector v = c_red @ B_red
    v_red = [sum(coeffs_red[i] * b_red[i][col] for i in range(m)) for col in range(d)]
    # Original-basis integer coordinates z = c_red @ U
    coeffs_orig = [sum(coeffs_red[i] * u_mat[i][j] for i in range(m)) for j in range(m)]
    v_orig = [sum(coeffs_orig[j] * b_orig[j][col] for j in range(m)) for col in range(d)]
    lattice_membership_verified = (v_red == v_orig)

    # Residual r = target - v_red
    residual = [target[col] - Fraction(v_red[col], 1) for col in range(d)]
    residual_norm_sq = _exact_dot_frac(residual, residual)

    # Exact Babai fundamental-parallelepiped characterization:
    # For EVERY i in 0..m-1, |<r, b*_i> / ||b*_i||^2| <= 1/2!
    max_abs_proj = Fraction(0)
    parallelepiped_verified = True
    for i in range(m):
        p_i = abs(_exact_dot_frac(residual, b_star[i]) / b_norms[i])
        if p_i > max_abs_proj:
            max_abs_proj = p_i
        if p_i > Fraction(1, 2):
            parallelepiped_verified = False

    return {
        "target_exact": [_fraction_str(x) for x in target],
        "closest_lattice_vector": v_red,
        "reduced_basis_coords": coeffs_red,
        "original_basis_coords": coeffs_orig,
        "lattice_membership_verified": lattice_membership_verified,
        "residual_exact": [_fraction_str(x) for x in residual],
        "residual_norm_sq_exact": _fraction_str(residual_norm_sq),
        "residual_l2_norm": float(math.sqrt(float(residual_norm_sq))),
        "max_abs_gso_projection_exact": _fraction_str(max_abs_proj),
        "max_abs_gso_projection_float": float(max_abs_proj),
        "babai_parallelepiped_verified": parallelepiped_verified,
        "exact_hit": bool(residual_norm_sq == 0),
    }


def _solve_knapsack_cjloss(
    weights: Sequence[int],
    target_sum: int,
    delta: Fraction,
) -> dict[str, Any]:
    """Build CJLOSS (Coster-Joux-LaMacchia-Odlyzko-Schnorr-Stern) lattice and solve via exact-Q LLL."""
    n = len(weights)
    # Row i (0..n-1): 2*e_i in first n coords, 2*N*a_i in last coord
    # Row n: [1, 1, ..., 1, 2*N*S]
    # Short vector x_hat = sum x_i r_i - r_n = (2*x_0 - 1, ..., 2*x_{n-1} - 1, 2*N*(sum x_i a_i - S))
    # When sum x_i a_i == S and x_i in {0, 1}, x_hat in {-1, +1}^n x {0}, norm^2 == n!
    scale_n = max(2, int(math.ceil(math.sqrt(float(n)))) + 2)
    basis: list[list[int]] = []
    for i in range(n):
        row = [0] * (n + 1)
        row[i] = 2
        row[n] = 2 * scale_n * int(weights[i])
        basis.append(row)
    last_row = [1] * n + [2 * scale_n * int(target_sum)]
    basis.append(last_row)

    lll_res = lll_reduce_exact_q(basis, delta=delta)
    recovered_bits: list[int] | None = None
    for row in lll_res["reduced_basis"]:
        if row[n] != 0:
            continue
        if all(c in (-1, 1) for c in row[:n]):
            cand_pos = [(1 + c) // 2 for c in row[:n]]
            cand_neg = [(1 - c) // 2 for c in row[:n]]
            if sum(b * w for b, w in zip(cand_pos, weights)) == target_sum:
                recovered_bits = cand_pos
                break
            if sum(b * w for b, w in zip(cand_neg, weights)) == target_sum:
                recovered_bits = cand_neg
                break

    lll_public = {k: v for k, v in lll_res.items() if not k.startswith("_")}
    return {
        "knapsack_n": n,
        "knapsack_weights": [int(w) for w in weights],
        "knapsack_target": int(target_sum),
        "cjloss_scaling_N": int(scale_n),
        "density": float(n / max(1.0, math.log2(float(max(abs(w) for w in weights) + 1)))),
        "solution_recovered": recovered_bits is not None,
        "recovered_binary_vector": recovered_bits,
        "sum_verified": bool(
            recovered_bits is not None and sum(b * w for b, w in zip(recovered_bits, weights)) == target_sum
        ),
        "lll_witness": lll_public,
    }


def _parse_int_matrix(raw: Any, name: str) -> list[list[int]]:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise PqcLatticeError(f"Parameter '{name}' must be a non-empty 2D list of integers.")
    m = len(raw)
    if m > MAX_LLL_DIM:
        raise PqcLatticeError(f"Basis row count {m} exceeds MAX_LLL_DIM ({MAX_LLL_DIM}).")
    if not isinstance(raw[0], (list, tuple)) or len(raw[0]) == 0:
        raise PqcLatticeError(f"Rows of '{name}' must be non-empty lists of integers.")
    d = len(raw[0])
    if d > MAX_LLL_DIM:
        raise PqcLatticeError(f"Ambient dimension {d} exceeds MAX_LLL_DIM ({MAX_LLL_DIM}).")
    if m > d:
        raise PqcLatticeError(f"Row count m={m} exceeds ambient dimension d={d}; basis cannot have full row rank.")
    bound = 1 << MAX_LLL_ENTRY_BITS
    mat: list[list[int]] = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != d:
            raise PqcLatticeError(f"Row {i} of '{name}' has invalid length; expected {d}.")
        parsed_row: list[int] = []
        for j, val in enumerate(row):
            parsed_row.append(_assert_int_range(val, -bound, bound, f"{name}[{i}][{j}]"))
        mat.append(parsed_row)
    return mat


def lll_exact_q_basis_reduction_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact-Q LLL lattice basis reduction, Lovasz witness & Babai Nearest-Plane CVP."""
    _validate_allowed_keys(
        params,
        frozenset({"basis", "delta", "target", "knapsack_weights", "knapsack_target", "max_swaps"}),
        "lll_exact_q_basis_reduction",
    )
    delta = _parse_exact_fraction(params.get("delta", "3/4"), "delta")
    if not (Fraction(1, 4) < delta < Fraction(1, 1)):
        raise PqcLatticeError(f"Parameter 'delta'={delta} must satisfy 1/4 < delta < 1.")
    max_swaps = _assert_int_range(params.get("max_swaps", MAX_LLL_SWAPS), 1, MAX_LLL_SWAPS, "max_swaps")

    if "knapsack_weights" in params:
        if "basis" in params:
            raise PqcLatticeError("Provide either 'basis' or ('knapsack_weights', 'knapsack_target'), not both.")
        raw_w = params["knapsack_weights"]
        if not isinstance(raw_w, (list, tuple)) or not (2 <= len(raw_w) <= MAX_KNAPSACK_N):
            raise PqcLatticeError(f"'knapsack_weights' must contain between 2 and {MAX_KNAPSACK_N} positive integers.")
        weights = [_assert_int_range(w, 1, 1 << 56, f"knapsack_weights[{i}]") for i, w in enumerate(raw_w)]
        if "knapsack_target" not in params:
            raise PqcLatticeError("'knapsack_target' is required when 'knapsack_weights' is provided.")
        k_target = _assert_int_range(params["knapsack_target"], 0, 1 << 60, "knapsack_target")
        knap_res = _solve_knapsack_cjloss(weights, k_target, delta)
        verified = bool(knap_res["lll_witness"]["all_lll_verified"])
        return {
            "ok": True,
            "action": "lll_exact_q_basis_reduction",
            "verified": verified,
            "schema_version": SCHEMA_VERSION,
            "result": {
                "mode": "cjloss_knapsack_lll",
                **knap_res,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    if "basis" not in params:
        raise PqcLatticeError("Missing required parameter 'basis' (or 'knapsack_weights').")
    basis = _parse_int_matrix(params["basis"], "basis")
    lll_res = lll_reduce_exact_q(basis, delta=delta, max_swaps=max_swaps)

    cvp_res: dict[str, Any] | None = None
    if "target" in params and params["target"] is not None:
        raw_t = params["target"]
        if not isinstance(raw_t, (list, tuple)) or len(raw_t) != lll_res["d"]:
            raise PqcLatticeError(f"CVP 'target' must be a list of {lll_res['d']} numbers/rationals.")
        target_frac = [_parse_exact_fraction(x, f"target[{i}]") for i, x in enumerate(raw_t)]
        cvp_res = babai_nearest_plane_cvp_exact_q(
            basis,
            lll_res["reduced_basis"],
            lll_res["unimodular_U"],
            lll_res["_fresh_b_star"],
            lll_res["_fresh_b_norms"],
            target_frac,
        )

    lll_public = {k: v for k, v in lll_res.items() if not k.startswith("_")}
    if cvp_res is not None:
        lll_public["babai_cvp"] = cvp_res

    verified = bool(
        lll_public["all_lll_verified"]
        and (cvp_res is None or (cvp_res["lattice_membership_verified"] and cvp_res["babai_parallelepiped_verified"]))
    )

    return {
        "ok": True,
        "action": "lll_exact_q_basis_reduction",
        "verified": verified,
        "schema_version": SCHEMA_VERSION,
        "result": {
            "mode": "exact_q_lll_and_babai_cvp" if cvp_res is not None else "exact_q_lll",
            **lll_public,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. Subsystem 4: BKZ Core-SVP Lattice Security Parameter Estimator
# ---------------------------------------------------------------------------


def gaussian_heuristic_exact(dim: int, log_vol: float) -> dict[str, float]:
    """Exact Gamma-function Gaussian heuristic lambda_1(Lambda) = vol(Lambda)^(1/d) / V_d(1)^(1/d)."""
    d = float(dim)
    log_ball_vol = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
    log_gh = (log_vol - log_ball_vol) / d
    log_stirling = 0.5 * math.log(d / (2.0 * math.pi * math.e)) + (log_vol / d)
    gh_val = math.exp(log_gh) if log_gh < 700.0 else float("inf")
    if not math.isfinite(gh_val):
        raise PqcLatticeError("Gaussian heuristic overflows float64; reduce lattice volume or dimension.")
    return {
        "dimension": int(dim),
        "log_volume": float(log_vol),
        "log_unit_ball_volume": float(log_ball_vol),
        "log_gaussian_heuristic": float(log_gh),
        "gaussian_heuristic_lambda1": float(gh_val),
        "stirling_approx_lambda1": float(math.exp(log_stirling)),
        "exact_to_stirling_ratio": float(math.exp(log_gh - log_stirling)),
    }


def root_hermite_factor_delta0(beta: int) -> float:
    """Chen (2013) root-Hermite factor delta_0(beta) for BKZ block size beta >= 2."""
    if beta < 2:
        raise PqcLatticeError(f"BKZ block size beta={beta} must be >= 2.")
    if beta >= 50:
        b = float(beta)
        return float((((math.pi * b) ** (1.0 / b)) * b / (2.0 * math.pi * math.e)) ** (1.0 / (2.0 * (b - 1.0))))
    # Empirical Chen (2013) / LLL anchor points for small beta < 50 (monotonically decreasing)
    delta_50 = (((math.pi * 50.0) ** (1.0 / 50.0)) * 50.0 / (2.0 * math.pi * math.e)) ** (1.0 / 98.0)
    # Smooth log-linear bridge from LLL delta_0(2) = 1.0219 to exact Chen delta_0(50)
    t = (float(beta) - 2.0) / 48.0
    log_d = (1.0 - t) * math.log(1.0219) + t * math.log(delta_50)
    return float(math.exp(log_d))


def _estimate_primal_usvp(n_lwe: int, m_max: int, q: int, sigma: float) -> dict[str, Any]:
    """Primal uSVP (Kannan embedding, ADPS / GSA) minimal BKZ block size beta & Core-SVP bits."""
    log_q = math.log(float(q))
    log_sigma = math.log(sigma)

    def _primal_succeeds(beta: int) -> tuple[bool, int, float]:
        ld = math.log(root_hermite_factor_delta0(beta))
        lhs = log_sigma + 0.5 * math.log(float(beta))
        # Maximize rhs(m) = (2*beta - (n_lwe + m + 1) - 1)*ld + (m / (n_lwe + m + 1))*log_q
        # Continuous optimum for d = n_lwe + m + 1 satisfies (n_lwe + 1)*log_q / d^2 = ld
        d_star = int(round(math.sqrt(float(n_lwe + 1) * log_q / max(ld, 1e-12))))
        m_star = max(1, min(m_max, d_star - n_lwe - 1))
        best_margin = -1e18
        best_m = m_star
        # Search neighborhood around continuous optimum plus endpoints for guaranteed exact integer opt
        candidates = set(range(max(1, m_star - 12), min(m_max, m_star + 12) + 1))
        candidates.add(1)
        candidates.add(m_max)
        for m_val in candidates:
            d = n_lwe + m_val + 1
            rhs = (2.0 * beta - d - 1.0) * ld + (float(m_val) / float(d)) * log_q
            margin = rhs - lhs
            if margin > best_margin:
                best_margin = margin
                best_m = m_val
        return (best_margin >= 0.0), best_m, best_margin

    # Binary search on beta in [50, MAX_BKZ_BETA] (fallback down to 2 for tiny toy instances)
    if _primal_succeeds(2)[0]:
        beta_opt = 2
        _, m_opt, margin = _primal_succeeds(2)
    else:
        lo, hi = 2, MAX_BKZ_BETA
        if not _primal_succeeds(hi)[0]:
            raise PqcLatticeError(f"Primal uSVP block size exceeds MAX_BKZ_BETA={MAX_BKZ_BETA}.")
        while lo < hi:
            mid = (lo + hi) // 2
            if _primal_succeeds(mid)[0]:
                hi = mid
            else:
                lo = mid + 1
        beta_opt = lo
        _, m_opt, margin = _primal_succeeds(beta_opt)

    d_opt = n_lwe + m_opt + 1
    d0 = root_hermite_factor_delta0(beta_opt)
    gh = gaussian_heuristic_exact(d_opt, float(m_opt) * log_q)
    prev_fails = True if beta_opt == 2 else (not _primal_succeeds(beta_opt - 1)[0])

    return {
        "beta": int(beta_opt),
        "optimal_m": int(m_opt),
        "embedding_dim_d": int(d_opt),
        "delta_0": float(d0),
        "gsa_log_margin": float(margin),
        "prev_beta_fails_verified": prev_fails,
        "gaussian_heuristic": gh,
        "classical_core_svp_bits": float(CORE_SVP_CLASSICAL_CONST * beta_opt),
        "classical_bdgl_exact_bits": float(CORE_SVP_BDGL_EXACT_CONST * beta_opt),
        "quantum_core_svp_bits": float(CORE_SVP_QUANTUM_CONST * beta_opt),
    }


def _estimate_dual_attack(n_lwe: int, m_max: int, q: int, sigma: float) -> dict[str, Any]:
    """Dual lattice distinguishing attack (ADPS / Micciancio-Regev) Core-SVP estimator."""
    log_q = math.log(float(q))
    log_2 = math.log(2.0)

    best_classical: dict[str, Any] | None = None
    best_quantum: dict[str, Any] | None = None

    beta_hi = min(MAX_BKZ_BETA, max(200, n_lwe + 250))
    for beta in range(50, beta_hi + 1):
        d0 = root_hermite_factor_delta0(beta)
        ld = math.log(d0)
        d_star = int(round(math.sqrt(float(n_lwe) * log_q / max(ld, 1e-12))))
        d = max(n_lwe + 1, min(n_lwe + m_max, d_star))
        log_ell = (d - 1.0) * ld + (float(n_lwe) / float(d)) * log_q
        if log_ell > 700.0:
            continue
        ell = math.exp(log_ell)
        tau = ell * sigma / float(q)
        if tau > 1e6:
            continue
        log2_r = max(0.0, (4.0 * (math.pi ** 2) * (tau ** 2) - 2.0 * math.log(4.0)) / log_2)
        extra_rep_bits = max(0.0, log2_r - CORE_SVP_SIEVE_LIST_CONST * beta)
        cost_c = CORE_SVP_CLASSICAL_CONST * beta + extra_rep_bits
        cost_q = CORE_SVP_QUANTUM_CONST * beta + extra_rep_bits
        if best_classical is None or cost_c < best_classical["classical_core_svp_bits"]:
            best_classical = {
                "beta": int(beta),
                "optimal_m": int(d - n_lwe),
                "dual_dim_d": int(d),
                "delta_0": float(d0),
                "short_vector_norm_ell": float(ell),
                "log2_distinguishing_advantage": float(-0.5 * log2_r),
                "extra_repetition_bits": float(extra_rep_bits),
                "classical_core_svp_bits": float(cost_c),
                "quantum_core_svp_bits": float(cost_q),
            }
        if best_quantum is None or cost_q < best_quantum["quantum_core_svp_bits"]:
            best_quantum = {
                "beta": int(beta),
                "optimal_m": int(d - n_lwe),
                "dual_dim_d": int(d),
                "delta_0": float(d0),
                "quantum_core_svp_bits": float(cost_q),
            }

    if best_classical is None or best_quantum is None:
        # Toy regime fallback where beta < 50 suffices
        d0 = root_hermite_factor_delta0(2)
        d = n_lwe + m_max
        ell = math.exp((d - 1.0) * math.log(d0) + (float(n_lwe) / float(d)) * log_q)
        best_classical = {
            "beta": 2,
            "optimal_m": int(m_max),
            "dual_dim_d": int(d),
            "delta_0": float(d0),
            "short_vector_norm_ell": float(ell),
            "log2_distinguishing_advantage": 0.0,
            "extra_repetition_bits": 0.0,
            "classical_core_svp_bits": float(CORE_SVP_CLASSICAL_CONST * 2),
            "quantum_core_svp_bits": float(CORE_SVP_QUANTUM_CONST * 2),
        }
        best_quantum = {
            "beta": 2,
            "optimal_m": int(m_max),
            "dual_dim_d": int(d),
            "delta_0": float(d0),
            "quantum_core_svp_bits": float(CORE_SVP_QUANTUM_CONST * 2),
        }

    gh = gaussian_heuristic_exact(best_classical["dual_dim_d"], float(n_lwe) * log_q)
    best_classical["gaussian_heuristic"] = gh
    best_classical["best_quantum_beta"] = best_quantum["beta"]
    best_classical["best_quantum_core_svp_bits"] = best_quantum["quantum_core_svp_bits"]
    return best_classical


def _estimate_msis_forgery(kn: int, max_d: int, q: int, sis_l2_bound: float) -> dict[str, Any]:
    """Module-SIS forgery Core-SVP BKZ estimator: min beta with delta_0(beta)^(d-1)*q^(kn/d) <= B_2."""
    log_q = math.log(float(q))
    log_b = math.log(sis_l2_bound)

    def _sis_succeeds(beta: int) -> tuple[bool, int, float]:
        d0 = root_hermite_factor_delta0(beta)
        ld = math.log(d0)
        d_star = int(round(math.sqrt(float(kn) * log_q / max(ld, 1e-12))))
        d = max(kn + 1, min(max_d, d_star))
        log_len = (d - 1.0) * ld + (float(kn) / float(d)) * log_q
        return (log_len <= log_b), d, log_len

    if _sis_succeeds(2)[0]:
        beta_opt = 2
        _, d_opt, log_len = _sis_succeeds(2)
    else:
        lo, hi = 2, MAX_BKZ_BETA
        if not _sis_succeeds(hi)[0]:
            raise PqcLatticeError(f"MSIS BKZ block size exceeds MAX_BKZ_BETA={MAX_BKZ_BETA}.")
        while lo < hi:
            mid = (lo + hi) // 2
            if _sis_succeeds(mid)[0]:
                hi = mid
            else:
                lo = mid + 1
        beta_opt = lo
        _, d_opt, log_len = _sis_succeeds(beta_opt)

    gh = gaussian_heuristic_exact(d_opt, float(kn) * log_q)
    return {
        "beta": int(beta_opt),
        "sis_dim_d": int(d_opt),
        "q_ary_rows_kn": int(kn),
        "sis_l2_bound": float(sis_l2_bound),
        "achieved_log_norm": float(log_len),
        "delta_0": float(root_hermite_factor_delta0(beta_opt)),
        "gaussian_heuristic": gh,
        "classical_core_svp_bits": float(CORE_SVP_CLASSICAL_CONST * beta_opt),
        "quantum_core_svp_bits": float(CORE_SVP_QUANTUM_CONST * beta_opt),
    }


def _estimate_scheme_preset(name: str) -> dict[str, Any]:
    if name in ML_KEM_PRESETS and name.startswith("ML-KEM"):
        p = ML_KEM_PRESETS[name]
        n_lwe = p["k"] * p["n"]
        m_max = p["k"] * p["n"]
        sigma = math.sqrt(p["eta1"] / 2.0)
        primal = _estimate_primal_usvp(n_lwe, m_max, p["q"], sigma)
        dual = _estimate_dual_attack(n_lwe, m_max, p["q"], sigma)
        overall_c = min(primal["classical_core_svp_bits"], dual["classical_core_svp_bits"])
        overall_q = min(primal["quantum_core_svp_bits"], dual["best_quantum_core_svp_bits"])
        return {
            "scheme": name,
            "family": "FIPS-203 ML-KEM",
            "nist_category": p["nist_category"],
            "parameters": {
                "n": p["n"],
                "k": p["k"],
                "q": p["q"],
                "eta1": p["eta1"],
                "eta2": p["eta2"],
                "n_lwe": n_lwe,
                "m_max": m_max,
                "sigma": float(sigma),
            },
            "primal_usvp": primal,
            "dual_attack": dual,
            "msis_forgery": None,
            "overall_classical_core_svp_bits": float(overall_c),
            "overall_quantum_core_svp_bits": float(overall_q),
        }

    if name in ML_DSA_PRESETS:
        p = ML_DSA_PRESETS[name]
        n_lwe = p["l"] * p["n"]
        m_max = p["k"] * p["n"]
        # Uniform in [-eta, eta]: variance = eta*(eta+1)/3
        sigma = math.sqrt(p["eta"] * (p["eta"] + 1) / 3.0)
        primal = _estimate_primal_usvp(n_lwe, m_max, p["q"], sigma)
        dual = _estimate_dual_attack(n_lwe, m_max, p["q"], sigma)
        sis_l2 = math.sqrt(
            float(p["n"] * p["l"]) * float((p["gamma1"] - p["beta"]) ** 2)
            + float(p["n"] * p["k"]) * float((2 * p["gamma2"]) ** 2)
        )
        msis = _estimate_msis_forgery(p["k"] * p["n"], (p["k"] + p["l"]) * p["n"] + 1, p["q"], sis_l2)
        overall_c = min(
            primal["classical_core_svp_bits"],
            dual["classical_core_svp_bits"],
            msis["classical_core_svp_bits"],
        )
        overall_q = min(
            primal["quantum_core_svp_bits"],
            dual["best_quantum_core_svp_bits"],
            msis["quantum_core_svp_bits"],
        )
        return {
            "scheme": name,
            "family": "FIPS-204 ML-DSA",
            "nist_category": p["nist_category"],
            "parameters": {
                "n": p["n"],
                "k": p["k"],
                "l": p["l"],
                "q": p["q"],
                "eta": p["eta"],
                "gamma1": p["gamma1"],
                "gamma2": p["gamma2"],
                "beta": p["beta"],
                "n_lwe": n_lwe,
                "m_max": m_max,
                "sigma": float(sigma),
            },
            "primal_usvp": primal,
            "dual_attack": dual,
            "msis_forgery": msis,
            "overall_classical_core_svp_bits": float(overall_c),
            "overall_quantum_core_svp_bits": float(overall_q),
        }

    raise PqcLatticeError(f"Unknown NIST scheme preset: {name!r}.")


def bkz_core_svp_security_estimator_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Deterministic BKZ Core-SVP security estimator for ML-KEM, ML-DSA, or custom LWE/SIS."""
    _validate_allowed_keys(
        params,
        frozenset({"scheme", "n_lwe", "m_samples", "q", "sigma", "eta", "dist_type", "sis_l2_bound", "kn_sis", "max_d_sis"}),
        "bkz_core_svp_security_estimator",
    )
    raw_scheme = params.get("scheme", "all_nist_presets")
    if raw_scheme is not None:
        if not isinstance(raw_scheme, str) or not raw_scheme.strip():
            raise PqcLatticeError("Parameter 'scheme' must be a non-empty string or None.")
        norm = raw_scheme.strip().lower().replace("_", "-")
        if norm in ("all-nist-presets", "all", "nist"):
            kem_names = ("ML-KEM-512", "ML-KEM-768", "ML-KEM-1024")
            dsa_names = ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87")
            schemes = {nm: _estimate_scheme_preset(nm) for nm in (*kem_names, *dsa_names)}
            kem_mono = (
                schemes["ML-KEM-512"]["overall_classical_core_svp_bits"]
                < schemes["ML-KEM-768"]["overall_classical_core_svp_bits"]
                < schemes["ML-KEM-1024"]["overall_classical_core_svp_bits"]
            )
            dsa_mono = (
                schemes["ML-DSA-44"]["overall_classical_core_svp_bits"]
                < schemes["ML-DSA-65"]["overall_classical_core_svp_bits"]
                < schemes["ML-DSA-87"]["overall_classical_core_svp_bits"]
            )
            all_prev_fail = all(s["primal_usvp"]["prev_beta_fails_verified"] for s in schemes.values())
            verified = bool(kem_mono and dsa_mono and all_prev_fail)
            return {
                "ok": True,
                "action": "bkz_core_svp_security_estimator",
                "verified": verified,
                "schema_version": SCHEMA_VERSION,
                "result": {
                    "mode": "all_nist_presets",
                    "core_svp_constants": {
                        "classical": CORE_SVP_CLASSICAL_CONST,
                        "classical_bdgl_exact": CORE_SVP_BDGL_EXACT_CONST,
                        "quantum": CORE_SVP_QUANTUM_CONST,
                    },
                    "ml_kem_monotonicity_verified": kem_mono,
                    "ml_dsa_monotonicity_verified": dsa_mono,
                    "schemes": schemes,
                },
                "owner_sovereign": owner_sovereign_contract(),
            }

        preset_map = {
            "ml-kem-512": "ML-KEM-512",
            "kyber-512": "ML-KEM-512",
            "kyber512": "ML-KEM-512",
            "ml-kem-768": "ML-KEM-768",
            "kyber-768": "ML-KEM-768",
            "kyber768": "ML-KEM-768",
            "ml-kem-1024": "ML-KEM-1024",
            "kyber-1024": "ML-KEM-1024",
            "kyber1024": "ML-KEM-1024",
            "ml-dsa-44": "ML-DSA-44",
            "dilithium2": "ML-DSA-44",
            "dilithium-2": "ML-DSA-44",
            "ml-dsa-65": "ML-DSA-65",
            "dilithium3": "ML-DSA-65",
            "dilithium-3": "ML-DSA-65",
            "ml-dsa-87": "ML-DSA-87",
            "dilithium5": "ML-DSA-87",
            "dilithium-5": "ML-DSA-87",
        }
        if norm in preset_map:
            est = _estimate_scheme_preset(preset_map[norm])
            verified = bool(
                est["primal_usvp"]["prev_beta_fails_verified"]
                and est["overall_classical_core_svp_bits"] > est["overall_quantum_core_svp_bits"] > 0.0
            )
            return {
                "ok": True,
                "action": "bkz_core_svp_security_estimator",
                "verified": verified,
                "schema_version": SCHEMA_VERSION,
                "result": {
                    "mode": "preset",
                    "core_svp_constants": {
                        "classical": CORE_SVP_CLASSICAL_CONST,
                        "classical_bdgl_exact": CORE_SVP_BDGL_EXACT_CONST,
                        "quantum": CORE_SVP_QUANTUM_CONST,
                    },
                    **est,
                },
                "owner_sovereign": owner_sovereign_contract(),
            }
        if norm != "custom":
            raise PqcLatticeError(
                f"Unknown scheme {raw_scheme!r}. Use 'ML-KEM-512/768/1024', 'ML-DSA-44/65/87', 'all_nist_presets', or 'custom'."
            )

    # Custom LWE / SIS estimation
    n_lwe = _assert_int_range(params.get("n_lwe"), 32, MAX_BKZ_LWE_DIM, "n_lwe")
    m_samples = _assert_int_range(params.get("m_samples", n_lwe), 1, MAX_BKZ_SAMPLES, "m_samples")
    q = _assert_int_range(params.get("q"), 17, MAX_BKZ_Q, "q")
    if "sigma" in params:
        sigma = _assert_finite_float(params["sigma"], "sigma", lo=1e-6, hi=float(q))
    elif "eta" in params:
        eta = _assert_int_range(params["eta"], 1, 64, "eta")
        dist_type = str(params.get("dist_type", "cbd")).strip().lower()
        if dist_type == "cbd":
            sigma = math.sqrt(eta / 2.0)
        elif dist_type == "uniform":
            sigma = math.sqrt(eta * (eta + 1) / 3.0)
        else:
            raise PqcLatticeError("Parameter 'dist_type' must be 'cbd' or 'uniform'.")
    else:
        raise PqcLatticeError("Custom scheme requires either 'sigma' or 'eta'.")

    primal = _estimate_primal_usvp(n_lwe, m_samples, q, sigma)
    dual = _estimate_dual_attack(n_lwe, m_samples, q, sigma)
    msis_res: dict[str, Any] | None = None
    if "sis_l2_bound" in params and params["sis_l2_bound"] is not None:
        sis_b = _assert_finite_float(params["sis_l2_bound"], "sis_l2_bound", lo=1.0, hi=1e30)
        kn_sis = _assert_int_range(params.get("kn_sis", m_samples), 16, MAX_BKZ_LWE_DIM, "kn_sis")
        max_d_sis = _assert_int_range(params.get("max_d_sis", kn_sis + n_lwe + 1), kn_sis + 1, MAX_BKZ_LWE_DIM + MAX_BKZ_SAMPLES + 1, "max_d_sis")
        msis_res = _estimate_msis_forgery(kn_sis, max_d_sis, q, sis_b)

    overall_c = min(
        primal["classical_core_svp_bits"],
        dual["classical_core_svp_bits"],
        msis_res["classical_core_svp_bits"] if msis_res is not None else float("inf"),
    )
    overall_q = min(
        primal["quantum_core_svp_bits"],
        dual["best_quantum_core_svp_bits"],
        msis_res["quantum_core_svp_bits"] if msis_res is not None else float("inf"),
    )
    return {
        "ok": True,
        "action": "bkz_core_svp_security_estimator",
        "verified": bool(primal["prev_beta_fails_verified"]),
        "schema_version": SCHEMA_VERSION,
        "result": {
            "mode": "custom",
            "parameters": {"n_lwe": n_lwe, "m_samples": m_samples, "q": q, "sigma": float(sigma)},
            "primal_usvp": primal,
            "dual_attack": dual,
            "msis_forgery": msis_res,
            "overall_classical_core_svp_bits": float(overall_c),
            "overall_quantum_core_svp_bits": float(overall_q),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Module-SIS & FIPS-204 Dilithium Rejection-Sampling / Hint Audit
# ---------------------------------------------------------------------------


def _mod_pm_even(r: int, alpha: int) -> int:
    """FIPS-204 r mod+- alpha in (-alpha/2, +alpha/2] for even alpha > 0."""
    rem = r % alpha
    half = alpha // 2
    return rem - alpha if rem > half else rem


def fips204_power2round(r: int, *, q: int = DILITHIUM_Q, d: int = DILITHIUM_D) -> tuple[int, int]:
    """FIPS-204 Algorithm 35: Power2Round(r) -> (r1, r0) with r1 * 2^d + r0 == r mod q."""
    r_plus = r % q
    two_d = 1 << d
    r0 = _mod_pm_even(r_plus, two_d)
    r1 = (r_plus - r0) >> d
    return int(r1), int(r0)


def fips204_decompose(r: int, *, gamma2: int, q: int = DILITHIUM_Q) -> tuple[int, int]:
    """FIPS-204 Algorithm 36: Decompose(r) -> (r1, r0) with (r1 * 2*gamma2 + r0) mod q == r mod q."""
    r_plus = r % q
    alpha = 2 * gamma2
    r0 = _mod_pm_even(r_plus, alpha)
    if r_plus - r0 == q - 1:
        r1 = 0
        r0 = r0 - 1
    else:
        r1 = (r_plus - r0) // alpha
    return int(r1), int(r0)


def fips204_highbits(r: int, *, gamma2: int, q: int = DILITHIUM_Q) -> int:
    return fips204_decompose(r, gamma2=gamma2, q=q)[0]


def fips204_lowbits(r: int, *, gamma2: int, q: int = DILITHIUM_Q) -> int:
    return fips204_decompose(r, gamma2=gamma2, q=q)[1]


def fips204_make_hint(z: int, r: int, *, gamma2: int, q: int = DILITHIUM_Q) -> int:
    """FIPS-204 Algorithm 39: MakeHint(z, r) -> h in {0, 1}."""
    r1 = fips204_highbits(r, gamma2=gamma2, q=q)
    v1 = fips204_highbits(r + z, gamma2=gamma2, q=q)
    return 1 if r1 != v1 else 0


def fips204_use_hint(h: int, r: int, *, gamma2: int, q: int = DILITHIUM_Q) -> int:
    """FIPS-204 Algorithm 40: UseHint(h, r) -> r1' in [0, (q-1)/(2*gamma2) - 1]."""
    m = (q - 1) // (2 * gamma2)
    r1, r0 = fips204_decompose(r, gamma2=gamma2, q=q)
    if h == 1:
        if r0 > 0:
            return int((r1 + 1) % m)
        return int((r1 - 1) % m)
    return int(r1)


def _audit_fips204_rounding_and_hints(
    *,
    q: int,
    d: int,
    gamma2: int,
    seed: int,
    num_samples: int,
    user_r_values: list[int] | None = None,
    user_z_values: list[int] | None = None,
) -> dict[str, Any]:
    """Exhaustive boundary + deterministic sweep verification of FIPS-204 rounding & hint identities."""
    alpha = 2 * gamma2
    m = (q - 1) // alpha
    two_d = 1 << d
    half_two_d = 1 << (d - 1)

    # Critical boundary residues including wrap region [q - gamma2, q - 1]
    boundary_r = sorted(
        {
            x % q
            for x in (
                0,
                1,
                2,
                half_two_d - 1,
                half_two_d,
                half_two_d + 1,
                two_d - 1,
                two_d,
                gamma2 - 1,
                gamma2,
                gamma2 + 1,
                alpha - 1,
                alpha,
                alpha + 1,
                2 * alpha - 1,
                2 * alpha,
                (m - 1) * alpha - 1,
                (m - 1) * alpha,
                (m - 1) * alpha + gamma2,
                q - alpha - 1,
                q - alpha,
                q - gamma2 - 1,
                q - gamma2,
                q - gamma2 + 1,
                q - 2,
                q - 1,
            )
        }
    )

    if user_r_values is not None:
        r_test_set = [x % q for x in user_r_values]
    else:
        raw_bytes = _shake256_bytes(seed, f"fips204_r_sweep_{q}_{gamma2}", num_samples * 4)
        sweep_r = [int.from_bytes(raw_bytes[4 * i : 4 * (i + 1)], "little") % q for i in range(num_samples)]
        r_test_set = boundary_r + sweep_r

    p2r_failures = 0
    decomp_failures = 0
    wrap_cases_exercised = 0
    for r in r_test_set:
        r1_p, r0_p = fips204_power2round(r, q=q, d=d)
        if r1_p * two_d + r0_p != r or not (-half_two_d < r0_p <= half_two_d):
            p2r_failures += 1

        r1_d, r0_d = fips204_decompose(r, gamma2=gamma2, q=q)
        recon = (r1_d * alpha + r0_d) % q
        r0_raw = _mod_pm_even(r, alpha)
        if r - r0_raw == q - 1:
            wrap_cases_exercised += 1
        if recon != r or not (0 <= r1_d < m) or not (-gamma2 <= r0_d <= gamma2):
            decomp_failures += 1

    # Hint identity check: UseHint(MakeHint(z, r), r) == HighBits(r + z) for ALL |z| <= gamma2
    boundary_z = [-gamma2, -gamma2 + 1, -1, 0, 1, gamma2 - 1, gamma2]
    hint_pairs_tested = 0
    hint_failures = 0
    hints_set_count = 0

    for r in boundary_r:
        for z in boundary_z:
            h = fips204_make_hint(z, r, gamma2=gamma2, q=q)
            rec_hi = fips204_use_hint(h, r, gamma2=gamma2, q=q)
            exp_hi = fips204_highbits(r + z, gamma2=gamma2, q=q)
            hint_pairs_tested += 1
            hints_set_count += h
            if rec_hi != exp_hi:
                hint_failures += 1

    if user_z_values is not None:
        z_sweep = user_z_values
    else:
        z_bytes = _shake256_bytes(seed, f"fips204_z_sweep_{q}_{gamma2}", len(r_test_set) * 4)
        span = 2 * gamma2 + 1
        z_sweep = [(int.from_bytes(z_bytes[4 * i : 4 * (i + 1)], "little") % span) - gamma2 for i in range(len(r_test_set))]

    for r, z in zip(r_test_set, z_sweep):
        if abs(z) <= gamma2:
            h = fips204_make_hint(z, r, gamma2=gamma2, q=q)
            rec_hi = fips204_use_hint(h, r, gamma2=gamma2, q=q)
            exp_hi = fips204_highbits(r + z, gamma2=gamma2, q=q)
            hint_pairs_tested += 1
            hints_set_count += h
            if rec_hi != exp_hi:
                hint_failures += 1

    # Sharpness counterexample: at r = 2*gamma2, z = gamma2 + 1 (|z| > gamma2), UseHint FAILS!
    sharp_r = alpha
    sharp_z = gamma2 + 1
    sharp_h = fips204_make_hint(sharp_z, sharp_r, gamma2=gamma2, q=q)
    sharp_use = fips204_use_hint(sharp_h, sharp_r, gamma2=gamma2, q=q)
    sharp_exp = fips204_highbits(sharp_r + sharp_z, gamma2=gamma2, q=q)
    sharpness_counterexample_verified = (sharp_use != sharp_exp)

    return {
        "r_values_tested": len(r_test_set),
        "wrap_boundary_cases_exercised": int(wrap_cases_exercised),
        "power2round_failures": int(p2r_failures),
        "power2round_exact_verified": bool(p2r_failures == 0),
        "decompose_failures": int(decomp_failures),
        "decompose_exact_verified": bool(decomp_failures == 0),
        "hint_pairs_tested": int(hint_pairs_tested),
        "hints_triggered_count": int(hints_set_count),
        "makehint_usehint_failures": int(hint_failures),
        "makehint_usehint_exact_verified": bool(hint_failures == 0),
        "sharpness_counterexample_at_gamma2_plus_1": {
            "r": int(sharp_r),
            "z": int(sharp_z),
            "make_hint": int(sharp_h),
            "use_hint_output": int(sharp_use),
            "true_highbits_r_plus_z": int(sharp_exp),
            "mismatch_verified": sharpness_counterexample_verified,
        },
    }


def _sample_in_ball_fips204(seed_bytes: bytes, n: int, tau: int) -> list[int]:
    """Deterministic FIPS-204 Algorithm 29 SampleInBall producing sparse c in {-1, 0, 1}^n with ||c||_1 = tau."""
    stream = hashlib.shake_256(seed_bytes).digest(8 + 4 * n)
    signs = int.from_bytes(stream[:8], "little")
    c = [0] * n
    pos = 8
    for i in range(n - tau, n):
        while True:
            if pos >= len(stream):
                stream = hashlib.shake_256(stream).digest(256)
                pos = 0
            j = stream[pos]
            pos += 1
            if j <= i:
                break
        c[i] = c[j]
        c[j] = 1 - 2 * (signs & 1)
        signs >>= 1
    return c


def _sample_uniform_eta_poly(n: int, eta: int, seed: int, domain: str) -> list[int]:
    span = 2 * eta + 1
    raw = _shake256_bytes(seed, domain, n * 4)
    return [(int.from_bytes(raw[4 * i : 4 * (i + 1)], "little") % span) - eta for i in range(n)]


def _sample_mask_y_poly(n: int, gamma1: int, seed: int, domain: str) -> list[int]:
    """Uniform masking polynomial in [-gamma1 + 1, gamma1] (exact cardinality 2*gamma1)."""
    span = 2 * gamma1
    raw = _shake256_bytes(seed, domain, n * 4)
    return [(int.from_bytes(raw[4 * i : 4 * (i + 1)], "little") % span) - gamma1 + 1 for i in range(n)]


def _run_mldsa_sign_verify_cycle(
    *,
    preset_name: str,
    n: int,
    k: int,
    l: int,
    q: int,
    d: int,
    eta: int,
    tau: int,
    beta: int,
    gamma1: int,
    gamma2: int,
    omega: int,
    message: str,
    seed: int,
    max_attempts: int,
) -> dict[str, Any]:
    """Full deterministic FIPS-204 ML-DSA KeyGen -> Rejection-Sampled Sign -> Verify cycle via exact NTT."""
    ntt_cfg = _resolve_ntt_config(n=n, q=q, ntt_mode="complete_linear")
    zeta = ntt_cfg["zeta"]
    ntt_mode = ntt_cfg["ntt_mode"]
    tag = f"mldsa_{preset_name}_{k}_{l}"

    # 1. KeyGen: A in R_q^(k x l), s1 in [-eta, eta]^l, s2 in [-eta, eta]^k
    a_ntt: list[list[list[int]]] = []
    for i in range(k):
        row_h: list[list[int]] = []
        for j in range(l):
            a_ij = _deterministic_poly(n, q, seed, f"{tag}_A_{i}_{j}")
            row_h.append(negacyclic_ntt_forward(a_ij, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode))
        a_ntt.append(row_h)

    s1 = [_sample_uniform_eta_poly(n, eta, seed, f"{tag}_s1_{j}") for j in range(l)]
    s2 = [_sample_uniform_eta_poly(n, eta, seed, f"{tag}_s2_{i}") for i in range(k)]
    s1_ntt = [negacyclic_ntt_forward(p, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode) for p in s1]
    s2_ntt = [negacyclic_ntt_forward(p, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode) for p in s2]

    t_vec: list[list[int]] = []
    t1_vec: list[list[int]] = []
    t0_vec: list[list[int]] = []
    for i in range(k):
        acc_hat = [0] * n
        for j in range(l):
            prod = negacyclic_ntt_multiply_domain(a_ntt[i][j], s1_ntt[j], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
            acc_hat = _poly_add_mod(acc_hat, prod, q)
        as1_i = negacyclic_ntt_inverse(acc_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        t_i = _poly_add_mod(as1_i, s2[i], q)
        t_vec.append(t_i)
        p2r = [fips204_power2round(c, q=q, d=d) for c in t_i]
        t1_vec.append([pair[0] for pair in p2r])
        t0_vec.append([pair[1] for pair in p2r])

    t0_ntt = [negacyclic_ntt_forward(p, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode) for p in t0_vec]
    t1_scaled_ntt = [
        negacyclic_ntt_forward([(c << d) % q for c in p], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        for p in t1_vec
    ]

    # 2. Rejection-Sampled Signing Loop
    rejection_counts = {
        "z_norm_exceeded": 0,
        "r0_norm_exceeded": 0,
        "ct0_norm_exceeded": 0,
        "hint_weight_exceeded": 0,
    }
    accepted_sig: dict[str, Any] | None = None
    attempts = 0
    msg_bytes = message.encode("utf-8")

    for kappa in range(max_attempts):
        attempts += 1
        y_vec = [_sample_mask_y_poly(n, gamma1, seed, f"{tag}_y_{kappa}_{j}") for j in range(l)]
        y_ntt = [negacyclic_ntt_forward(p, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode) for p in y_vec]

        w_vec: list[list[int]] = []
        w1_vec: list[list[int]] = []
        for i in range(k):
            acc_hat = [0] * n
            for j in range(l):
                prod = negacyclic_ntt_multiply_domain(a_ntt[i][j], y_ntt[j], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
                acc_hat = _poly_add_mod(acc_hat, prod, q)
            w_i = negacyclic_ntt_inverse(acc_hat, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
            w_vec.append(w_i)
            w1_vec.append([fips204_highbits(c, gamma2=gamma2, q=q) for c in w_i])

        # Challenge c = SampleInBall(H(msg || w1))
        h_in = hashlib.shake_256()
        h_in.update(msg_bytes)
        for poly in w1_vec:
            h_in.update(bytes(c & 0xFF for c in poly))
        c_tilde = h_in.digest(32)
        c_poly = _sample_in_ball_fips204(c_tilde, n, tau)
        c_ntt = negacyclic_ntt_forward(c_poly, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)

        # z = y + c*s1
        z_vec: list[list[int]] = []
        z_inf = 0
        for j in range(l):
            cs1_j = negacyclic_ntt_inverse(
                negacyclic_ntt_multiply_domain(c_ntt, s1_ntt[j], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode),
                n=n,
                q=q,
                zeta=zeta,
                ntt_mode=ntt_mode,
            )
            z_j = [_center_mod_q(y_vec[j][idx] + cs1_j[idx], q) for idx in range(n)]
            z_vec.append(z_j)
            z_inf = max(z_inf, max(abs(x) for x in z_j))

        if z_inf >= gamma1 - beta:
            rejection_counts["z_norm_exceeded"] += 1
            continue

        # r0 = LowBits(w - c*s2)
        w_minus_cs2: list[list[int]] = []
        r0_inf = 0
        for i in range(k):
            cs2_i = negacyclic_ntt_inverse(
                negacyclic_ntt_multiply_domain(c_ntt, s2_ntt[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode),
                n=n,
                q=q,
                zeta=zeta,
                ntt_mode=ntt_mode,
            )
            diff_i = _poly_sub_mod(w_vec[i], cs2_i, q)
            w_minus_cs2.append(diff_i)
            r0_i = [fips204_lowbits(c, gamma2=gamma2, q=q) for c in diff_i]
            r0_inf = max(r0_inf, max(abs(x) for x in r0_i))

        if r0_inf >= gamma2 - beta:
            rejection_counts["r0_norm_exceeded"] += 1
            continue

        # c*t0
        ct0_vec: list[list[int]] = []
        ct0_inf = 0
        for i in range(k):
            ct0_i = negacyclic_ntt_inverse(
                negacyclic_ntt_multiply_domain(c_ntt, t0_ntt[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode),
                n=n,
                q=q,
                zeta=zeta,
                ntt_mode=ntt_mode,
            )
            ct0_centered = [_center_mod_q(x, q) for x in ct0_i]
            ct0_vec.append(ct0_centered)
            ct0_inf = max(ct0_inf, max(abs(x) for x in ct0_centered))

        if ct0_inf >= gamma2:
            rejection_counts["ct0_norm_exceeded"] += 1
            continue

        # Hints h = MakeHint(-c*t0, w - c*s2 + c*t0)
        h_vec: list[list[int]] = []
        h_weight = 0
        for i in range(k):
            base_i = [(w_minus_cs2[i][idx] + ct0_vec[i][idx]) % q for idx in range(n)]
            h_i = [fips204_make_hint(-ct0_vec[i][idx], base_i[idx], gamma2=gamma2, q=q) for idx in range(n)]
            h_vec.append(h_i)
            h_weight += sum(h_i)

        if h_weight > omega:
            rejection_counts["hint_weight_exceeded"] += 1
            continue

        accepted_sig = {
            "kappa_accepted": kappa,
            "attempts": attempts,
            "c_tilde_hex": c_tilde.hex(),
            "c_poly": c_poly,
            "c_ntt": c_ntt,
            "z_vec": z_vec,
            "h_vec": h_vec,
            "w1_vec": w1_vec,
            "w_minus_cs2_plus_ct0": [
                [(w_minus_cs2[i][idx] + ct0_vec[i][idx]) % q for idx in range(n)] for i in range(k)
            ],
            "z_inf_norm": int(z_inf),
            "r0_inf_norm": int(r0_inf),
            "ct0_inf_norm": int(ct0_inf),
            "hint_weight": int(h_weight),
            "challenge_l1_norm": int(sum(abs(x) for x in c_poly)),
        }
        break

    if accepted_sig is None:
        raise PqcLatticeError(
            f"ML-DSA rejection loop did not accept within max_attempts={max_attempts} for {preset_name}."
        )

    # 3. Independent Verifier
    def _verify_sig(msg_str: str, z_cand: list[list[int]], h_cand: list[list[int]], c_tilde_expected_hex: str) -> dict[str, Any]:
        z_max = max(abs(x) for p in z_cand for x in p)
        h_wt = sum(sum(p) for p in h_cand)
        if z_max >= gamma1 - beta:
            return {"valid": False, "reason": "z_norm_bound_violated", "z_inf_norm": int(z_max)}
        if h_wt > omega:
            return {"valid": False, "reason": "hint_weight_violated", "hint_weight": int(h_wt)}
        c_cand = _sample_in_ball_fips204(bytes.fromhex(c_tilde_expected_hex), n, tau)
        c_cand_ntt = negacyclic_ntt_forward(c_cand, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
        z_cand_ntt = [negacyclic_ntt_forward(p, n=n, q=q, zeta=zeta, ntt_mode=ntt_mode) for p in z_cand]

        w_approx_vec: list[list[int]] = []
        w1_prime_vec: list[list[int]] = []
        for i in range(k):
            az_hat = [0] * n
            for j in range(l):
                prod = negacyclic_ntt_multiply_domain(a_ntt[i][j], z_cand_ntt[j], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
                az_hat = _poly_add_mod(az_hat, prod, q)
            ct1_hat = negacyclic_ntt_multiply_domain(c_cand_ntt, t1_scaled_ntt[i], n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
            w_app_i = negacyclic_ntt_inverse(_poly_sub_mod(az_hat, ct1_hat, q), n=n, q=q, zeta=zeta, ntt_mode=ntt_mode)
            w_approx_vec.append(w_app_i)
            w1_prime_vec.append([fips204_use_hint(h_cand[i][idx], w_app_i[idx], gamma2=gamma2, q=q) for idx in range(n)])

        h_ver = hashlib.shake_256()
        h_ver.update(msg_str.encode("utf-8"))
        for poly in w1_prime_vec:
            h_ver.update(bytes(c & 0xFF for c in poly))
        c_ver_hex = h_ver.digest(32).hex()
        ok = hmac.compare_digest(c_ver_hex, c_tilde_expected_hex)
        return {
            "valid": ok,
            "reason": "verified" if ok else "challenge_hash_mismatch",
            "w_approx_vec": w_approx_vec,
            "w1_prime_vec": w1_prime_vec,
            "z_inf_norm": int(z_max),
            "hint_weight": int(h_wt),
        }

    ver_honest = _verify_sig(message, accepted_sig["z_vec"], accepted_sig["h_vec"], accepted_sig["c_tilde_hex"])
    w_approx_exact_algebraic_match = (ver_honest.get("w_approx_vec") == accepted_sig["w_minus_cs2_plus_ct0"])
    w1_reconstructed_exact_match = (ver_honest.get("w1_prime_vec") == accepted_sig["w1_vec"])

    # Negative forgery tests:
    # (a) Perturb z[0][0] so ||z||_inf == gamma1 - beta (violates strict < bound!)
    forged_z = [list(p) for p in accepted_sig["z_vec"]]
    forged_z[0][0] = gamma1 - beta
    ver_forged_z = _verify_sig(message, forged_z, accepted_sig["h_vec"], accepted_sig["c_tilde_hex"])

    # (b) Tampered message must fail challenge hash verification
    ver_tampered_msg = _verify_sig(message + "|tampered", accepted_sig["z_vec"], accepted_sig["h_vec"], accepted_sig["c_tilde_hex"])

    return {
        "attempts_until_accept": int(accepted_sig["attempts"]),
        "rejection_counts_before_accept": rejection_counts,
        "z_inf_norm": accepted_sig["z_inf_norm"],
        "z_bound_gamma1_minus_beta": int(gamma1 - beta),
        "z_norm_margin_remaining": int((gamma1 - beta - 1) - accepted_sig["z_inf_norm"]),
        "z_bound_satisfied": bool(accepted_sig["z_inf_norm"] < gamma1 - beta),
        "r0_inf_norm": accepted_sig["r0_inf_norm"],
        "r0_bound_gamma2_minus_beta": int(gamma2 - beta),
        "r0_bound_satisfied": bool(accepted_sig["r0_inf_norm"] < gamma2 - beta),
        "ct0_inf_norm": accepted_sig["ct0_inf_norm"],
        "ct0_bound_gamma2": int(gamma2),
        "ct0_bound_satisfied": bool(accepted_sig["ct0_inf_norm"] < gamma2),
        "hint_weight": accepted_sig["hint_weight"],
        "hint_weight_limit_omega": int(omega),
        "hint_weight_satisfied": bool(accepted_sig["hint_weight"] <= omega),
        "challenge_l1_norm": accepted_sig["challenge_l1_norm"],
        "challenge_l1_equals_tau": bool(accepted_sig["challenge_l1_norm"] == tau),
        "w_approx_exact_algebraic_match": bool(w_approx_exact_algebraic_match),
        "w1_usehint_exact_match": bool(w1_reconstructed_exact_match),
        "signature_verified": bool(ver_honest["valid"]),
        "forged_z_rejected": bool(ver_forged_z["valid"] is False and ver_forged_z["reason"] == "z_norm_bound_violated"),
        "tampered_message_rejected": bool(ver_tampered_msg["valid"] is False and ver_tampered_msg["reason"] == "challenge_hash_mismatch"),
        "challenge_hash_hex": accepted_sig["c_tilde_hex"],
    }


def msis_dilithium_rejection_audit_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Module-SIS norm-bound, FIPS-204 Decompose/UseHint exactness & rejection-sampling audit."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "preset",
                "q",
                "d",
                "n",
                "k",
                "l",
                "eta",
                "tau",
                "beta",
                "gamma1",
                "gamma2",
                "omega",
                "z_vector",
                "r_values",
                "z_hint_values",
                "message",
                "num_samples",
                "run_sign_verify",
                "max_attempts",
                "seed",
            }
        ),
        "msis_dilithium_rejection_audit",
    )
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
    num_samples = _assert_int_range(params.get("num_samples", 128), 8, MAX_DILITHIUM_AUDIT_SAMPLES, "num_samples")
    run_sign_verify = _assert_bool(params.get("run_sign_verify", True), "run_sign_verify")
    max_attempts = _assert_int_range(params.get("max_attempts", 128), 1, MAX_DILITHIUM_SIGN_ATTEMPTS, "max_attempts")
    message = params.get("message", "FIPS-204 ML-DSA deterministic audit message")
    if not isinstance(message, str) or len(message) > 2048:
        raise PqcLatticeError("Parameter 'message' must be a string <= 2048 chars.")

    preset_raw = params.get("preset", "ML-DSA-44")
    if not isinstance(preset_raw, str):
        raise PqcLatticeError("Parameter 'preset' must be a string.")
    p_map = {
        "ml-dsa-44": "ML-DSA-44",
        "ml_dsa_44": "ML-DSA-44",
        "dilithium2": "ML-DSA-44",
        "ml-dsa-65": "ML-DSA-65",
        "ml_dsa_65": "ML-DSA-65",
        "dilithium3": "ML-DSA-65",
        "ml-dsa-87": "ML-DSA-87",
        "ml_dsa_87": "ML-DSA-87",
        "dilithium5": "ML-DSA-87",
    }
    norm = preset_raw.strip().lower()
    if norm in p_map:
        preset_name = p_map[norm]
        base = dict(ML_DSA_PRESETS[preset_name])
    elif norm == "custom":
        preset_name = "custom"
        base = dict(ML_DSA_PRESETS["ML-DSA-44"])
    else:
        raise PqcLatticeError(f"Unknown ML-DSA preset {preset_raw!r}. Valid: ML-DSA-44, ML-DSA-65, ML-DSA-87, custom.")

    q = _assert_int_range(params.get("q", base["q"]), 257, MAX_NTT_Q, "q")
    if not is_prime_exact(q):
        raise PqcLatticeError(f"Modulus q={q} must be prime.")
    d = _assert_int_range(params.get("d", base["d"]), 1, 20, "d")
    n = _assert_int_range(params.get("n", base["n"]), 4, 256, "n")
    if n not in ALLOWED_MLWE_DEGREES:
        raise PqcLatticeError(f"Degree n={n} must be a power of 2 in {ALLOWED_MLWE_DEGREES}.")
    k = _assert_int_range(params.get("k", base["k"]), 1, MAX_DILITHIUM_K, "k")
    l = _assert_int_range(params.get("l", base["l"]), 1, MAX_DILITHIUM_L, "l")
    eta = _assert_int_range(params.get("eta", base["eta"]), 1, 16, "eta")
    tau = _assert_int_range(params.get("tau", base["tau"]), 1, n, "tau")
    beta = _assert_int_range(params.get("beta", tau * eta), 1, q // 4, "beta")
    gamma1 = _assert_int_range(params.get("gamma1", base["gamma1"]), beta + 2, q // 2, "gamma1")
    gamma2 = _assert_int_range(params.get("gamma2", base["gamma2"]), beta + 2, (q - 1) // 4, "gamma2")
    if (q - 1) % (2 * gamma2) != 0:
        raise PqcLatticeError(f"FIPS-204 Decompose requires 2*gamma2={2 * gamma2} | (q-1)={q - 1}.")
    omega = _assert_int_range(params.get("omega", base["omega"]), 1, k * n, "omega")

    # Optional user-supplied r and z_hint lists
    user_r: list[int] | None = None
    if "r_values" in params and params["r_values"] is not None:
        if not isinstance(params["r_values"], (list, tuple)) or not (1 <= len(params["r_values"]) <= MAX_DILITHIUM_AUDIT_SAMPLES):
            raise PqcLatticeError(f"'r_values' must be a list of 1..{MAX_DILITHIUM_AUDIT_SAMPLES} integers.")
        user_r = [_assert_int_range(v, -q, 2 * q, f"r_values[{i}]") for i, v in enumerate(params["r_values"])]

    user_zh: list[int] | None = None
    if "z_hint_values" in params and params["z_hint_values"] is not None:
        if not isinstance(params["z_hint_values"], (list, tuple)) or not (1 <= len(params["z_hint_values"]) <= MAX_DILITHIUM_AUDIT_SAMPLES):
            raise PqcLatticeError(f"'z_hint_values' must be a list of 1..{MAX_DILITHIUM_AUDIT_SAMPLES} integers.")
        user_zh = [_assert_int_range(v, -q, q, f"z_hint_values[{i}]") for i, v in enumerate(params["z_hint_values"])]

    # Part A: Bit-exact FIPS-204 rounding & hint verification
    rounding_audit = _audit_fips204_rounding_and_hints(
        q=q,
        d=d,
        gamma2=gamma2,
        seed=seed,
        num_samples=num_samples,
        user_r_values=user_r,
        user_z_values=user_zh,
    )

    # Part B: Exact rejection-sampling acceptance probabilities
    # Formula: P_z = (1 - 2*beta / (2*gamma1))^(n*l) = ((gamma1 - beta) / gamma1)^(n*l)
    coord_z_frac = Fraction(2 * gamma1 - 2 * beta, 2 * gamma1)
    coord_r0_frac = Fraction(2 * gamma2 - 2 * beta, 2 * gamma2)
    p_z_accept = math.exp(float(n * l) * math.log1p(-float(beta) / float(gamma1)))
    p_z_accept_direct = (1.0 - (2.0 * beta) / (2.0 * gamma1)) ** (n * l)
    p_z_strict_discrete = math.exp(float(n * l) * math.log(float(2 * (gamma1 - beta) - 1) / float(2 * gamma1)))
    p_r0_accept = math.exp(float(n * k) * math.log1p(-float(beta) / float(gamma2)))
    p_combined = p_z_accept * p_r0_accept
    expected_reps = 1.0 / p_combined if p_combined > 0.0 else float("inf")
    if not math.isfinite(expected_reps):
        raise PqcLatticeError("Rejection-sampling acceptance probability underflowed to zero.")

    rejection_prob_report = {
        "n_times_l": int(n * l),
        "n_times_k": int(n * k),
        "beta": int(beta),
        "gamma1": int(gamma1),
        "gamma2": int(gamma2),
        "gamma1_minus_beta": int(gamma1 - beta),
        "gamma2_minus_beta": int(gamma2 - beta),
        "per_coord_z_accept_exact": _fraction_str(coord_z_frac),
        "per_coord_r0_accept_exact": _fraction_str(coord_r0_frac),
        "p_z_accept_canonical": float(p_z_accept),
        "p_z_accept_direct_pow": float(p_z_accept_direct),
        "p_z_formula_parity_abs_err": float(abs(p_z_accept - p_z_accept_direct)),
        "p_z_accept_strict_discrete": float(p_z_strict_discrete),
        "p_r0_accept_canonical": float(p_r0_accept),
        "p_combined_accept": float(p_combined),
        "expected_signing_attempts": float(expected_reps),
    }

    # Optional user-supplied z_vector Module-SIS norm-bound audit
    user_z_audit: dict[str, Any] | None = None
    if "z_vector" in params and params["z_vector"] is not None:
        raw_z = params["z_vector"]
        if not isinstance(raw_z, (list, tuple)) or len(raw_z) == 0 or len(raw_z) > MAX_DILITHIUM_L * 256:
            raise PqcLatticeError("'z_vector' must be a non-empty list of integers or 2D list of polynomials.")
        flat_z: list[int] = []
        if isinstance(raw_z[0], (list, tuple)):
            for p_idx, poly in enumerate(raw_z):
                if not isinstance(poly, (list, tuple)) or len(poly) > 256:
                    raise PqcLatticeError(f"z_vector[{p_idx}] invalid polynomial length.")
                for c_idx, val in enumerate(poly):
                    flat_z.append(_assert_int_range(val, -q, q, f"z_vector[{p_idx}][{c_idx}]"))
        else:
            for c_idx, val in enumerate(raw_z):
                flat_z.append(_assert_int_range(val, -q, q, f"z_vector[{c_idx}]"))
        z_inf = max(abs(x) for x in flat_z)
        z_l2 = math.sqrt(float(sum(x * x for x in flat_z)))
        bound_z = gamma1 - beta
        user_z_audit = {
            "num_coords": len(flat_z),
            "z_inf_norm": int(z_inf),
            "z_l2_norm": float(z_l2),
            "strict_bound_gamma1_minus_beta": int(bound_z),
            "norm_bound_satisfied": bool(z_inf < bound_z),
            "margin_remaining": int((bound_z - 1) - z_inf),
        }

    # Part C: Full deterministic ML-DSA Sign / Verify cycle
    sign_verify_report: dict[str, Any] | None = None
    if run_sign_verify:
        if (q - 1) % (2 * n) != 0:
            raise PqcLatticeError(f"ML-DSA signing requires complete NTT (2n={2 * n} | q-1={q - 1}).")
        sign_verify_report = _run_mldsa_sign_verify_cycle(
            preset_name=preset_name,
            n=n,
            k=k,
            l=l,
            q=q,
            d=d,
            eta=eta,
            tau=tau,
            beta=beta,
            gamma1=gamma1,
            gamma2=gamma2,
            omega=omega,
            message=message,
            seed=seed,
            max_attempts=max_attempts,
        )

    verified = (
        rounding_audit["power2round_exact_verified"]
        and rounding_audit["decompose_exact_verified"]
        and rounding_audit["makehint_usehint_exact_verified"]
        and rounding_audit["sharpness_counterexample_at_gamma2_plus_1"]["mismatch_verified"]
        and (user_z_audit is None or user_z_audit["norm_bound_satisfied"])
        and (
            sign_verify_report is None
            or (
                sign_verify_report["signature_verified"]
                and sign_verify_report["z_bound_satisfied"]
                and sign_verify_report["r0_bound_satisfied"]
                and sign_verify_report["ct0_bound_satisfied"]
                and sign_verify_report["hint_weight_satisfied"]
                and sign_verify_report["w_approx_exact_algebraic_match"]
                and sign_verify_report["w1_usehint_exact_match"]
                and sign_verify_report["forged_z_rejected"]
                and sign_verify_report["tampered_message_rejected"]
            )
        )
    )

    return {
        "ok": True,
        "action": "msis_dilithium_rejection_audit",
        "verified": bool(verified),
        "schema_version": SCHEMA_VERSION,
        "result": {
            "preset": preset_name,
            "parameters": {
                "q": q,
                "d": d,
                "n": n,
                "k": k,
                "l": l,
                "eta": eta,
                "tau": tau,
                "beta": beta,
                "gamma1": gamma1,
                "gamma2": gamma2,
                "omega": omega,
            },
            "fips204_rounding_and_hints_audit": rounding_audit,
            "rejection_sampling_probability": rejection_prob_report,
            "user_z_norm_audit": user_z_audit,
            "sign_verify_cycle": sign_verify_report,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 8. OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    """Return canonical OpenAI function-calling schema for Tool #144 / Super-Engine #98."""
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-51B Tool #144 / Super-Engine #98: Post-Quantum Lattice Cryptography Witness Oracle. "
                "Exact FIPS-203 ML-KEM (q=3329) & FIPS-204 ML-DSA (q=8380417) negacyclic NTT multiplication "
                "with 0-error schoolbook parity, Module-LWE encryption/decryption & Cramér-Chernoff DFR bounds, "
                "exact-Q LLL lattice basis reduction with unimodular/Lovasz certificates & Babai CVP, "
                "BKZ Core-SVP classical/quantum security estimation, and FIPS-204 ML-DSA Decompose/MakeHint/UseHint "
                "& rejection-sampling audit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Post-quantum lattice cryptography oracle action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Action-specific parameters object (or pass fields flat at top level).",
                        "additionalProperties": True,
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


PQC_LATTICE_LWE_NTT_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = PQC_LATTICE_LWE_NTT_SCHEMA
TOOL_SCHEMA: dict[str, Any] = PQC_LATTICE_LWE_NTT_SCHEMA


# ---------------------------------------------------------------------------
# 9. 15-Invariant Self-Certification & Tamper-Evident SHA-256 Receipt
# ---------------------------------------------------------------------------

_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify canonical SHA-256 integrity and Owner-Sovereign invariants of a certification receipt."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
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
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("engine_id") != ENGINE_ID:
            return {"valid": False, "error": "Module/engine metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_receipt_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_without_receipt_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = payload_match and receipt_match and invariants_ok
        res: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            res["file_sha256"] = file_sha256
            res["file_bytes"] = file_bytes
        return res
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def certify_pqc_lattice_lwe_ntt_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 15 deterministic post-quantum lattice cryptography invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: FIPS-203 ML-KEM (Kyber q=3329, n=256, zeta=17) incomplete NTT 0-error schoolbook parity
    kyber_ntt = negacyclic_ntt_ring_multiply_action(
        {"preset": "kyber", "seed": seed_i, "include_vectors": False}
    )["result"]
    inv01 = (
        kyber_ntt["exact_parity_verified"] is True
        and kyber_ntt["q"] == KYBER_Q
        and kyber_ntt["n"] == KYBER_N
        and kyber_ntt["zeta"] == KYBER_ZETA
        and kyber_ntt["ntt_mode"] == "incomplete_quadratic"
        and kyber_ntt["base_case_degree"] == 2
        and kyber_ntt["max_abs_mod_error"] == 0
        and kyber_ntt["roundtrip_a_max_error"] == 0
        and kyber_ntt["roundtrip_b_max_error"] == 0
        and kyber_ntt["root_of_unity_witness"]["zeta_pow_half_order_mod_q"] == KYBER_Q - 1
    )

    # INV-02: FIPS-204 ML-DSA (Dilithium q=8380417, n=256, zeta=1753) complete NTT 0-error parity
    dil_ntt = negacyclic_ntt_ring_multiply_action(
        {"preset": "dilithium", "seed": seed_i, "include_vectors": False}
    )["result"]
    inv02 = (
        dil_ntt["exact_parity_verified"] is True
        and dil_ntt["q"] == DILITHIUM_Q
        and dil_ntt["n"] == DILITHIUM_N
        and dil_ntt["zeta"] == DILITHIUM_ZETA
        and dil_ntt["ntt_mode"] == "complete_linear"
        and dil_ntt["base_case_degree"] == 1
        and dil_ntt["max_abs_mod_error"] == 0
        and dil_ntt["roundtrip_a_max_error"] == 0
        and dil_ntt["roundtrip_b_max_error"] == 0
        and dil_ntt["root_of_unity_witness"]["zeta_pow_half_order_mod_q"] == DILITHIUM_Q - 1
    )

    # INV-03: Custom power-of-2 negacyclic NTT (both complete 2n|(q-1) and incomplete n|(q-1))
    cust_complete = negacyclic_ntt_ring_multiply_action(
        {"preset": "custom", "n": 16, "q": 97, "seed": seed_i, "include_vectors": False}
    )["result"]
    cust_incomplete = negacyclic_ntt_ring_multiply_action(
        {"preset": "custom", "n": 32, "q": 97, "seed": seed_i, "include_vectors": False}
    )["result"]
    inv03 = (
        cust_complete["exact_parity_verified"] is True
        and cust_complete["ntt_mode"] == "complete_linear"
        and cust_complete["max_abs_mod_error"] == 0
        and cust_incomplete["exact_parity_verified"] is True
        and cust_incomplete["ntt_mode"] == "incomplete_quadratic"
        and cust_incomplete["max_abs_mod_error"] == 0
    )

    # INV-04: Full FIPS-203 ML-KEM-512/768/1024 deterministic KeyGen/Encrypt/Decrypt & noise margin < q/4
    kem512 = mlwe_kyber_toy_and_noise_bound_action({"preset": "ML-KEM-512", "seed": seed_i, "num_trials": 3})["result"]
    kem768 = mlwe_kyber_toy_and_noise_bound_action({"preset": "ML-KEM-768", "seed": seed_i, "num_trials": 2})["result"]
    kem1024 = mlwe_kyber_toy_and_noise_bound_action({"preset": "ML-KEM-1024", "seed": seed_i, "num_trials": 2})["result"]
    inv04 = (
        kem512["multi_trial_summary"]["trials_zero_error"] == 3
        and kem512["multi_trial_summary"]["all_noise_decompositions_exact"] is True
        and kem512["multi_trial_summary"]["max_observed_noise_inf_norm"] < KYBER_Q // 4
        and kem768["multi_trial_summary"]["trials_zero_error"] == 2
        and kem768["multi_trial_summary"]["all_noise_decompositions_exact"] is True
        and kem768["multi_trial_summary"]["max_observed_noise_inf_norm"] < KYBER_Q // 4
        and kem1024["multi_trial_summary"]["trials_zero_error"] == 2
        and kem1024["multi_trial_summary"]["all_noise_decompositions_exact"] is True
        and kem1024["multi_trial_summary"]["max_observed_noise_inf_norm"] < KYBER_Q // 4
    )

    # INV-05: ML-KEM exact Cramér-Chernoff & coupled discrete-convolution DFR bounds & ordering
    dfr512 = kem512["decryption_failure_probability"]
    dfr768 = kem768["decryption_failure_probability"]
    dfr1024 = kem1024["decryption_failure_probability"]
    inv05 = (
        dfr512["chernoff_log2_union_bound"] < -130.0
        and dfr768["chernoff_log2_union_bound"] < -158.0
        and dfr1024["chernoff_log2_union_bound"] < -168.0
        and dfr1024["chernoff_log2_union_bound"] < dfr768["chernoff_log2_union_bound"] < dfr512["chernoff_log2_union_bound"]
        and dfr512["chernoff_dominates_exact_conv"] is True
        and dfr768["chernoff_dominates_exact_conv"] is True
        and dfr1024["chernoff_dominates_exact_conv"] is True
    )

    # INV-06: Exact-Q LLL reduction certificates (delta=3/4 and delta=99/100) on hard scrambled basis
    hard_basis = [
        [1, 0, 0, 0, 123456],
        [0, 1, 0, 0, 234567],
        [0, 0, 1, 0, 345678],
        [0, 0, 0, 1, 456789],
        [12, -7, 19, -5, 1987654],
    ]
    lll_75 = lll_exact_q_basis_reduction_action({"basis": hard_basis, "delta": "3/4"})["result"]
    lll_99 = lll_exact_q_basis_reduction_action({"basis": hard_basis, "delta": "99/100"})["result"]
    inv06 = (
        lll_75["all_lll_verified"] is True
        and abs(lll_75["det_U"]) == 1
        and lll_75["size_reduced_verified"] is True
        and lll_75["lovasz_condition_verified"] is True
        and lll_75["volume_invariance_verified"] is True
        and lll_75["lll_first_vector_bound_verified"] is True
        and lll_75["shortest_vector_norm_after"] < lll_75["shortest_vector_norm_before"]
        and lll_99["all_lll_verified"] is True
        and lll_99["min_lovasz_ratio_float"] >= 0.99 - 1e-12
    )

    # INV-07: Exact-Q Babai Nearest-Plane CVP & CJLOSS Knapsack/Subset-Sum Cryptanalysis
    # Heavily unimodularly scrambled orthogonal lattice (diag 7, 9, 11, 13) + integer noise recovery
    cvp_l = [
        [1, 0, 0, 0],
        [2, 1, 0, 0],
        [-3, 2, 1, 0],
        [4, -1, 3, 1],
    ]
    cvp_u = [
        [1, 3, -2, 5],
        [0, 1, 4, -3],
        [0, 0, 1, 2],
        [0, 0, 0, 1],
    ]
    cvp_unimod = _exact_int_matmul(cvp_l, cvp_u)
    cvp_diag = [
        [7, 0, 0, 0],
        [0, 9, 0, 0],
        [0, 0, 11, 0],
        [0, 0, 0, 13],
    ]
    cvp_basis = _exact_int_matmul(cvp_unimod, cvp_diag)
    secret_coords = [3, -2, 1, 4]
    exact_lat_pt = [sum(secret_coords[i] * cvp_basis[i][j] for i in range(4)) for j in range(4)]
    perturbed_target = [exact_lat_pt[0] + 2, exact_lat_pt[1] - 3, exact_lat_pt[2] + 4, exact_lat_pt[3] - 5]
    cvp_res = lll_exact_q_basis_reduction_action(
        {"basis": cvp_basis, "delta": "99/100", "target": perturbed_target}
    )["result"]
    # Low-density subset-sum instance (CJLOSS recovers exact binary vector!)
    knap_w = [34711, 69427, 138859, 277723, 555451, 1110913, 2221831, 4443671]
    knap_x = [1, 0, 1, 1, 0, 1, 0, 1]
    knap_s = sum(b * w for b, w in zip(knap_x, knap_w))
    knap_res = lll_exact_q_basis_reduction_action(
        {"knapsack_weights": knap_w, "knapsack_target": knap_s, "delta": "99/100"}
    )["result"]
    inv07 = (
        cvp_res["all_lll_verified"] is True
        and cvp_res["babai_cvp"]["lattice_membership_verified"] is True
        and cvp_res["babai_cvp"]["babai_parallelepiped_verified"] is True
        and cvp_res["babai_cvp"]["closest_lattice_vector"] == exact_lat_pt
        and knap_res["lll_witness"]["all_lll_verified"] is True
        and knap_res["solution_recovered"] is True
        and knap_res["recovered_binary_vector"] == knap_x
        and knap_res["sum_verified"] is True
    )

    # INV-08: BKZ Core-SVP estimator for ML-KEM-512/768/1024
    bkz_all = bkz_core_svp_security_estimator_action({"scheme": "all_nist_presets"})["result"]
    sc = bkz_all["schemes"]
    inv08 = (
        bkz_all["ml_kem_monotonicity_verified"] is True
        and 112.0 <= sc["ML-KEM-512"]["overall_classical_core_svp_bits"] <= 125.0
        and 100.0 <= sc["ML-KEM-512"]["overall_quantum_core_svp_bits"] <= 115.0
        and 175.0 <= sc["ML-KEM-768"]["overall_classical_core_svp_bits"] <= 190.0
        and 245.0 <= sc["ML-KEM-1024"]["overall_classical_core_svp_bits"] <= 265.0
        and sc["ML-KEM-512"]["primal_usvp"]["beta"] == 406
        and sc["ML-KEM-768"]["primal_usvp"]["beta"] == 624
        and sc["ML-KEM-1024"]["primal_usvp"]["beta"] == 874
    )

    # INV-09: BKZ Core-SVP estimator for ML-DSA-44/65/87 (MLWE + MSIS)
    inv09 = (
        bkz_all["ml_dsa_monotonicity_verified"] is True
        and 115.0 <= sc["ML-DSA-44"]["overall_classical_core_svp_bits"] <= 130.0
        and 168.0 <= sc["ML-DSA-65"]["overall_classical_core_svp_bits"] <= 190.0
        and 242.0 <= sc["ML-DSA-87"]["overall_classical_core_svp_bits"] <= 262.0
        and sc["ML-DSA-44"]["msis_forgery"] is not None
        and sc["ML-DSA-65"]["msis_forgery"] is not None
        and sc["ML-DSA-87"]["msis_forgery"] is not None
    )

    # INV-10: Bit-exact FIPS-204 Power2Round & Decompose/HighBits/LowBits across all 3 ML-DSA presets
    dsa44 = msis_dilithium_rejection_audit_action({"preset": "ML-DSA-44", "seed": seed_i, "num_samples": 128, "run_sign_verify": True})["result"]
    dsa65 = msis_dilithium_rejection_audit_action({"preset": "ML-DSA-65", "seed": seed_i, "num_samples": 128, "run_sign_verify": True})["result"]
    dsa87 = msis_dilithium_rejection_audit_action({"preset": "ML-DSA-87", "seed": seed_i, "num_samples": 128, "run_sign_verify": False})["result"]
    inv10 = (
        dsa44["fips204_rounding_and_hints_audit"]["power2round_exact_verified"] is True
        and dsa44["fips204_rounding_and_hints_audit"]["decompose_exact_verified"] is True
        and dsa44["fips204_rounding_and_hints_audit"]["wrap_boundary_cases_exercised"] >= 2
        and dsa65["fips204_rounding_and_hints_audit"]["power2round_exact_verified"] is True
        and dsa65["fips204_rounding_and_hints_audit"]["decompose_exact_verified"] is True
        and dsa87["fips204_rounding_and_hints_audit"]["power2round_exact_verified"] is True
        and dsa87["fips204_rounding_and_hints_audit"]["decompose_exact_verified"] is True
    )

    # INV-11: Bit-exact FIPS-204 MakeHint / UseHint identity & sharpness counterexample at |z| = gamma2 + 1
    inv11 = (
        dsa44["fips204_rounding_and_hints_audit"]["makehint_usehint_exact_verified"] is True
        and dsa44["fips204_rounding_and_hints_audit"]["sharpness_counterexample_at_gamma2_plus_1"]["mismatch_verified"] is True
        and dsa65["fips204_rounding_and_hints_audit"]["makehint_usehint_exact_verified"] is True
        and dsa65["fips204_rounding_and_hints_audit"]["sharpness_counterexample_at_gamma2_plus_1"]["mismatch_verified"] is True
        and dsa87["fips204_rounding_and_hints_audit"]["makehint_usehint_exact_verified"] is True
    )

    # INV-12: Exact ML-DSA rejection-sampling acceptance probability & full Sign/Verify + forgery rejection
    p_z_44 = dsa44["rejection_sampling_probability"]["p_z_accept_canonical"]
    p_z_44_expected = (1.0 - (2.0 * 78.0) / (2.0 * (1 << 17))) ** (256 * 4)
    sv44 = dsa44["sign_verify_cycle"]
    sv65 = dsa65["sign_verify_cycle"]
    inv12 = (
        abs(p_z_44 - p_z_44_expected) < 1e-12
        and sv44["signature_verified"] is True
        and sv44["z_bound_satisfied"] is True
        and sv44["r0_bound_satisfied"] is True
        and sv44["ct0_bound_satisfied"] is True
        and sv44["hint_weight_satisfied"] is True
        and sv44["w_approx_exact_algebraic_match"] is True
        and sv44["w1_usehint_exact_match"] is True
        and sv44["forged_z_rejected"] is True
        and sv44["tampered_message_rejected"] is True
        and sv65["signature_verified"] is True
        and sv65["z_bound_satisfied"] is True
        and sv65["forged_z_rejected"] is True
    )

    # INV-13: OpenAI tool schema & unified dispatch (flat, nested params, JSON string)
    schema = get_openai_tool_schema()
    d_flat = dispatch_pqc_lattice_lwe_ntt_oracle({"action": "negacyclic_ntt_ring_multiply", "preset": "kyber", "include_vectors": False})
    d_nested = dispatch_pqc_lattice_lwe_ntt_oracle({"action": "negacyclic_ntt_ring_multiply", "params": {"preset": "kyber", "include_vectors": False}})
    d_json = dispatch_pqc_lattice_lwe_ntt_oracle(json.dumps({"action": "bkz_core_svp_security_estimator", "params": {"scheme": "ML-KEM-768"}}))
    inv13 = (
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and d_flat["ok"] is True
        and d_nested["ok"] is True
        and d_flat["result"]["product_sha256"] == d_nested["result"]["product_sha256"]
        and d_json["ok"] is True
    )

    # INV-14: Adversarial fuzzer fail-closed & strict resource caps
    bad_probes: list[Any] = [
        None,
        "{broken_json",
        {"action": "unknown_action"},
        {"action": "negacyclic_ntt_ring_multiply", "params": {"n": 256, "q": 3330}},  # composite q
        {"action": "negacyclic_ntt_ring_multiply", "params": {"n": 256, "q": 3329, "ntt_mode": "complete_linear"}},
        {"action": "negacyclic_ntt_ring_multiply", "params": {"n": 1024, "q": 8380417}},  # exceeds n cap
        {"action": "lll_exact_q_basis_reduction", "params": {"basis": [[1, 2], [2, 4]]}},  # singular basis
        {"action": "lll_exact_q_basis_reduction", "params": {"basis": [[1, 0], [0, 1]], "delta": "1/4"}},  # delta <= 1/4
        {"action": "lll_exact_q_basis_reduction", "params": {"basis": [[1, 0], [0, 1]], "delta": 1.0}},  # delta >= 1
        {"action": "bkz_core_svp_security_estimator", "params": {"scheme": "custom", "n_lwe": 512, "q": 3329, "sigma": float("nan")}},
        {"action": "mlwe_kyber_toy_and_noise_bound", "params": {"preset": "ML-KEM-512", "k": True}},
        {"action": "certify_pqc_lattice_lwe_ntt_suite", "params": {"out_path": "../../etc/passwd"}},
    ]
    bad_res = [dispatch_pqc_lattice_lwe_ntt_oracle(p) for p in bad_probes]
    inv14 = all(isinstance(r, dict) and r.get("ok") is False for r in bad_res)
    if inv14:
        for r in bad_res:
            json.dumps(r, allow_nan=False)

    # INV-15: Bit-exact determinism, Owner-Sovereign zero weight mutation & bounded runtime
    det1 = _strict_dumps(
        dispatch_pqc_lattice_lwe_ntt_oracle({"action": "negacyclic_ntt_ring_multiply", "preset": "dilithium", "seed": seed_i})
    )
    det2 = _strict_dumps(
        dispatch_pqc_lattice_lwe_ntt_oracle({"action": "negacyclic_ntt_ring_multiply", "preset": "dilithium", "seed": seed_i})
    )
    os_contract = owner_sovereign_contract()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    inv15 = (
        det1 == det2
        and validate_owner_sovereign_contract(os_contract) is True
        and os_contract["base_weight_mutation"] == 0.0
        and elapsed_ms < 10_000.0
    )

    checks: dict[str, bool] = {
        "inv01_kyber_q3329_incomplete_ntt_exact_zero_error": inv01,
        "inv02_dilithium_q8380417_complete_ntt_exact_zero_error": inv02,
        "inv03_custom_negacyclic_ntt_complete_and_incomplete_rings": inv03,
        "inv04_mlwe_mlkem512_768_1024_roundtrip_and_noise_margin": inv04,
        "inv05_mlwe_cramer_chernoff_and_exact_convolution_dfr": inv05,
        "inv06_lll_exact_q_unimodular_size_and_lovasz_certificates": inv06,
        "inv07_lll_babai_cvp_and_knapsack_cryptanalysis_recovery": inv07,
        "inv08_bkz_core_svp_mlkem_512_768_1024_security_bits": inv08,
        "inv09_bkz_core_svp_mldsa_44_65_87_mlwe_and_msis_security": inv09,
        "inv10_fips204_power2round_decompose_highbits_lowbits_exact": inv10,
        "inv11_fips204_makehint_usehint_exact_and_sharpness_bound": inv11,
        "inv12_msis_dilithium_rejection_prob_and_full_sign_verify": inv12,
        "inv13_openai_tool_schema_and_unified_dispatch_contract": inv13,
        "inv14_adversarial_fuzzer_fail_closed_and_resource_caps": inv14,
        "inv15_bit_exact_determinism_owner_sovereign_and_runtime_budget": inv15,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = (passed == total)

    summary: dict[str, Any] = {
        "kyber_ntt_max_abs_mod_error": kyber_ntt["max_abs_mod_error"],
        "dilithium_ntt_max_abs_mod_error": dil_ntt["max_abs_mod_error"],
        "ml_kem_512_max_noise_inf_norm": kem512["multi_trial_summary"]["max_observed_noise_inf_norm"],
        "ml_kem_512_chernoff_log2_dfr": round(dfr512["chernoff_log2_union_bound"], 2),
        "ml_kem_768_chernoff_log2_dfr": round(dfr768["chernoff_log2_union_bound"], 2),
        "ml_kem_1024_chernoff_log2_dfr": round(dfr1024["chernoff_log2_union_bound"], 2),
        "lll_det_U": lll_75["det_U"],
        "lll_99_min_lovasz_ratio": round(float(lll_99["min_lovasz_ratio_float"]), 6),
        "knapsack_cjloss_recovered": knap_res["solution_recovered"],
        "ml_kem_512_classical_core_svp_bits": round(sc["ML-KEM-512"]["overall_classical_core_svp_bits"], 2),
        "ml_kem_768_classical_core_svp_bits": round(sc["ML-KEM-768"]["overall_classical_core_svp_bits"], 2),
        "ml_kem_1024_classical_core_svp_bits": round(sc["ML-KEM-1024"]["overall_classical_core_svp_bits"], 2),
        "ml_dsa_44_classical_core_svp_bits": round(sc["ML-DSA-44"]["overall_classical_core_svp_bits"], 2),
        "ml_dsa_65_classical_core_svp_bits": round(sc["ML-DSA-65"]["overall_classical_core_svp_bits"], 2),
        "ml_dsa_87_classical_core_svp_bits": round(sc["ML-DSA-87"]["overall_classical_core_svp_bits"], 2),
        "ml_dsa_44_p_z_accept": round(p_z_44, 6),
        "ml_dsa_44_sign_attempts": sv44["attempts_until_accept"],
        "ml_dsa_65_sign_attempts": sv65["attempts_until_accept"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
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
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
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
            raise PqcLatticeError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


# ---------------------------------------------------------------------------
# 10. Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def dispatch_pqc_lattice_lwe_ntt_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Tool #144 / Super-Engine #98."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response("Missing required arguments payload.", code="MISSING_ARGS")
        if payload is None:
            return _error_response("Arguments must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON arguments must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Arguments must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        raw_action = parsed_args.get("action")
        raw_mode = parsed_args.get("mode")
        if raw_action is not None:
            if not isinstance(raw_action, str) or not raw_action.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_action.strip()
        elif raw_mode is not None:
            if not isinstance(raw_mode, str) or not raw_mode.strip():
                return _error_response("Argument 'mode' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_mode.strip()
        else:
            return _error_response("Missing required string field 'action'.", code="MISSING_ACTION")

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
                return _error_response(
                    "Field 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response(
                        "JSON 'params' exceeds MAX_JSON_ARG_BYTES.",
                        action=action_name,
                        code="PAYLOAD_TOO_LARGE",
                    )
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response(
                        "Field 'params' must decode to a JSON object.",
                        action=action_name,
                        code="INVALID_PARAMS",
                    )
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON object string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {"action", "mode", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            drop_keys = {"action"} if "action" in parsed_args else {"mode"}
            p_dict = {k: v for k, v in parsed_args.items() if k not in drop_keys}

        _validate_input_tree(p_dict)

        if action_name == "negacyclic_ntt_ring_multiply":
            res = negacyclic_ntt_ring_multiply_action(p_dict)
        elif action_name == "mlwe_kyber_toy_and_noise_bound":
            res = mlwe_kyber_toy_and_noise_bound_action(p_dict)
        elif action_name == "lll_exact_q_basis_reduction":
            res = lll_exact_q_basis_reduction_action(p_dict)
        elif action_name == "bkz_core_svp_security_estimator":
            res = bkz_core_svp_security_estimator_action(p_dict)
        elif action_name == "msis_dilithium_rejection_audit":
            res = msis_dilithium_rejection_audit_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_pqc_lattice_lwe_ntt_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_pqc_lattice_lwe_ntt_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_pqc_lattice_lwe_ntt_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (PqcLatticeError, ValueError, TypeError, OverflowError, ZeroDivisionError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_pqc_lattice_lwe_ntt_oracle = dispatch_pqc_lattice_lwe_ntt_oracle
dispatch_post_quantum_lattice_lwe_ntt_and_kyber_dilithium_oracle = dispatch_pqc_lattice_lwe_ntt_oracle
run_post_quantum_lattice_lwe_ntt_and_kyber_dilithium_oracle = dispatch_pqc_lattice_lwe_ntt_oracle
run_tool = dispatch_pqc_lattice_lwe_ntt_oracle
dispatch_tool = dispatch_pqc_lattice_lwe_ntt_oracle
execute_tool = dispatch_pqc_lattice_lwe_ntt_oracle
certify_oracle = certify_pqc_lattice_lwe_ntt_oracle


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-51B — Tool #144 / Super-Engine #98: Post-Quantum Lattice Cryptography "
            "(Exact Negacyclic NTT q=3329/8380417, Module-LWE/SIS Noise Margin & LLL Lovasz Witness Oracle)."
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
        help="Run full 15-invariant certification and seal audits/pqc_lattice_lwe_ntt_cert.json.",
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
        target = args.verify_receipt if args.verify_receipt is not None else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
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
        res = dispatch_pqc_lattice_lwe_ntt_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_pqc_lattice_lwe_ntt_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_pqc_lattice_lwe_ntt_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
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
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "KYBER_Q",
    "KYBER_N",
    "KYBER_ZETA",
    "KYBER_INV_128",
    "DILITHIUM_Q",
    "DILITHIUM_N",
    "DILITHIUM_ZETA",
    "DILITHIUM_INV_256",
    "DILITHIUM_D",
    "ML_KEM_PRESETS",
    "ML_DSA_PRESETS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "PqcLatticeError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "is_prime_exact",
    "negacyclic_ntt_forward",
    "negacyclic_ntt_inverse",
    "negacyclic_ntt_multiply_domain",
    "negacyclic_poly_mul_ntt",
    "schoolbook_negacyclic_mul",
    "compute_mlwe_dfr_bounds",
    "lll_reduce_exact_q",
    "babai_nearest_plane_cvp_exact_q",
    "gaussian_heuristic_exact",
    "root_hermite_factor_delta0",
    "fips204_power2round",
    "fips204_decompose",
    "fips204_highbits",
    "fips204_lowbits",
    "fips204_make_hint",
    "fips204_use_hint",
    "negacyclic_ntt_ring_multiply_action",
    "mlwe_kyber_toy_and_noise_bound_action",
    "lll_exact_q_basis_reduction_action",
    "bkz_core_svp_security_estimator_action",
    "msis_dilithium_rejection_audit_action",
    "PQC_LATTICE_LWE_NTT_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "verify_certification_receipt",
    "certify_pqc_lattice_lwe_ntt_oracle",
    "certify_oracle",
    "dispatch_pqc_lattice_lwe_ntt_oracle",
    "run_pqc_lattice_lwe_ntt_oracle",
    "dispatch_post_quantum_lattice_lwe_ntt_and_kyber_dilithium_oracle",
    "run_post_quantum_lattice_lwe_ntt_and_kyber_dilithium_oracle",
    "run_tool",
    "dispatch_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
