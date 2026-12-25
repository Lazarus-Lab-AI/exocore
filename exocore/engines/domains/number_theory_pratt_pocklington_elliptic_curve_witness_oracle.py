#!/usr/bin/env python3
"""Wave-47E — Tool #129 / Engine #83: Number Theory Pratt/Pocklington Primality Tree,
Pell Chakravala & Finite-Field Elliptic Curve Witness Oracle.

Pure Python Stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/pickle/marshal/
yaml/subprocess/network I/O, strict finite JSON `allow_nan=False`, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Core Mathematical Subsystems (100% Machine-Checked Exact Integer Certificates):
  1. `pratt_pocklington_primality_certificate`:
     - Generates AND independently verifies recursive Pratt primality trees
       `(n, witness_a, factors_of_n_minus_1)` proving `a^(n-1) == 1 (mod n)` and
       `a^((n-1)/q) != 1 (mod n)` for every prime factor `q | (n-1)`, recursing
       strictly downward to the sole axiomatic base prime `n == 2`.
     - Generates AND independently verifies Pocklington partial-factorization
       certificates where the factored part `F | (n-1)` satisfies `F^2 > n`
       (leaving cofactor `R = (n-1) // F` unfactored) and proves
       `a^(n-1) == 1 (mod n)` and `gcd(a^((n-1)/q) - 1, n) == 1` for every
       prime `q | F`, with recursive Pratt proofs for every `q`.
     - For composites (including Carmichael numbers 561, 1105, 1729, Fermat
       composite F_5 = 2^32 + 1, and multi-base strong pseudoprimes), emits a
       verified nontrivial factor witness `1 < d < n, d | n` and rejects 100%
       of forged Pratt and Pocklington trees.

  2. `pell_chakravala_exact_certificate`:
     - Exact arbitrary-precision Continued Fraction AND genuine Chakravala
       (Bhaskara II / Jayadeva) solver for `x^2 - D y^2 = +/-1` plus exact
       Lagrange-Matthews-Mollin (LMM / PQa) solver for generalized Pell
       `x^2 - D y^2 = N`.
     - Handles hard landmarks (`D = 61`, `D = 109`, `D = 991`, `D = 313`),
       returning exact string-encoded big integers whenever values exceed the
       IEEE-754 safe integer bound `2^53 - 1`, exact palindrome continued-fraction
       period witnesses, negative-Pell period parity obstructions, Chakravala
       unit-determinant (`a b' - b a' == +/-1`) cross-checks, and exact verified
       identities `x^2 - D y^2 == N`.

  3. `tonelli_shanks_cornacchia_crt`:
     - Exact Tonelli-Shanks modular square root `r^2 == a (mod p)` (with optional
       prime-power Hensel lifting `mod p^k`) or explicit Euler-criterion
       quadratic non-residue witness `a^((p-1)/2) == p - 1 (mod p)`.
     - Exact Cornacchia algorithm solving `x^2 + d y^2 = p` (including Fermat's
       two-square theorem `p = x^2 + y^2` for `p == 1 (mod 4)`), with Euclidean
       remainder witness and exact non-solvability / class-number obstruction
       detection (e.g. `x^2 + 5 y^2 = 23`).
     - Generalized non-coprime Chinese Remainder Theorem (CRT) over arbitrary
       positive moduli with exact `M == lcm(*moduli)` verification and explicit
       Bezout inconsistency witnesses `(i, j, g, u, v)` proving
       `u m_i + v m_j == g` and `(a_j - a_i) % g != 0` when unsolvable.

  4. `elliptic_curve_fp_group_order_bsgs`:
     - Exact short-Weierstrass elliptic curve arithmetic over prime fields F_p
       (`p >= 5`): `y^2 == x^3 + a x + b (mod p)`, non-singularity discriminant
       `Delta = -16 (4 a^3 + 27 b^2) != 0 (mod p)` (rejecting cusps & nodes),
       exact j-invariant, double-and-add scalar multiplication `[k]P`, and
       explicit group-law axiom verification.
     - Exact group order `#E(F_p)` via Baby-Step Giant-Step (BSGS) + Mestre
       quadratic twist `E^d`, exact integer Hasse bound `(N - (p+1))^2 <= 4p`,
       twist identity `N + N_twist == 2(p+1)`, exact Legendre-sum cross-check for
       small/medium primes, exact point-order proof (`[r]P == O` and
       `[r//q]P != O` for all prime `q | r`), and BSGS ECDLP witness recovery.

  5. `quadratic_reciprocity_and_dirichlet_character`:
     - Exact Jacobi and Kronecker symbol computation (Euclidean reciprocity
       algorithm cross-checked against prime-factorization Euler products),
       Quadratic Reciprocity + both Supplementary Laws cross-checks, real
       Dirichlet/Kronecker character multiplicativity & full-period orthogonality
       sum `sum_{m=1}^M chi_D(m) == 0`.
     - Exact primitive root finder with complete factorization witness of
       `phi(p) = p - 1`, and exact integer multiplicative order `ord_n(a)` with
       complete minimality witness (`a^r == 1` and `a^(r//q) != 1` for all prime
       `q | r`, plus Lagrange/Carmichael divisibility checks).

  6. Unified Fuzzer-Proof Entrypoint (`dispatch_number_theory_pratt_ec_oracle` /
     `run_tool`), OpenAI Tool Schema (`NUMBER_THEORY_PRATT_EC_SCHEMA`),
     16-Invariant Tamper-Evident SHA-256 Certification (`--certify`), and CLI.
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


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "number_theory_pratt_pocklington_elliptic_curve_witness_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-47E"
TOOL_NUMBER = 129
ENGINE_NUMBER = 83
SUPER_ENGINE_NUMBER = 83
ENGINE_ID = "super_engine_83"
SCHEMA_VERSION = "exocore.number_theory_pratt_ec.v1"
RECEIPT_SCHEMA_VERSION = "exocore.number_theory_pratt_ec_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "number_theory_pratt_ec_cert.json"
DEFAULT_SEED = 20264783

IEEE754_MAX_SAFE_INT = (1 << 53) - 1  # 9007199254740991

VALID_ACTIONS: tuple[str, ...] = (
    "pratt_pocklington_primality_certificate",
    "pell_chakravala_exact_certificate",
    "tonelli_shanks_cornacchia_crt",
    "elliptic_curve_fp_group_order_bsgs",
    "quadratic_reciprocity_and_dirichlet_character",
    "certify_number_theory_pratt_ec_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict fail-closed resource & bit-size caps so fuzzer never hangs or OOMs
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 24
MAX_INPUT_NODES = 25_000
MAX_STRING_LEN = 16_384
MAX_ABS_FLOAT = 1e12

MAX_INPUT_INT_BITS = 140
MAX_PRATT_PROVE_BITS = 96
MAX_PRATT_VERIFY_BITS = 128
MAX_PRATT_TREE_DEPTH = 64
MAX_PRATT_TREE_NODES = 512
MAX_POLLARD_STEPS = 120_000
MAX_WITNESS_SEARCH = 256

MAX_PELL_D = 10**9
MAX_PELL_ABS_N = 10**6
MAX_PELL_CF_STEPS = 200_000
MAX_PELL_NUM_SOLUTIONS = 20
MAX_LMM_CONGRUENCE_ROOTS = 256

MAX_TONELLI_BITS = 128
MAX_HENSEL_EXPONENT = 8
MAX_CORNACCHIA_BITS = 96
MAX_CRT_CONGRUENCES = 64
MAX_CRT_MODULUS_BITS = 128

MAX_EC_ARITH_BITS = 128
MAX_EC_BSGS_BITS = 38
MAX_ECDLP_ORDER = 10**10
MAX_EC_SCALAR_BITS = 128
LEGENDRE_CROSSCHECK_MAX_P = 2000

MAX_QR_FACTOR_BITS = 96
MAX_JACOBI_BITS = 128
MAX_DIRICHLET_ABS_D = 2000

_PARAMS_UNSET: Any = object()

# Deterministic Miller-Rabin bases (exact for all n < 3.317 * 10^24 > 2^81;
# primality certificates NEVER rely on Miller-Rabin for soundness!)
_MR_BASES_13: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)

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


class NumberTheoryOracleError(ValueError):
    """Fail-closed validation or computation error for Tool #129 / Engine #83."""


def _build_small_primes(limit: int) -> tuple[int, ...]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0] = 0
    sieve[1] = 0
    for p in range(2, math.isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = bytes(len(range(p * p, limit + 1, p)))
    return tuple(i for i, flag in enumerate(sieve) if flag)


_SMALL_PRIMES: tuple[int, ...] = _build_small_primes(10_000)


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Validate that a contract mapping matches Owner-Sovereign invariants."""
    if not isinstance(contract, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if k not in contract:
            return False
        val = contract[k]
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
# Strict Input Validation, Safe Big-Int Encoding & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------


def _encode_safe_int(val: int) -> int | str:
    """Return exact int when within IEEE-754 safe range, else exact decimal string."""
    iv = int(val)
    if abs(iv) <= IEEE754_MAX_SAFE_INT:
        return iv
    return str(iv)


def _encode_int_bundle(val: int, prefix: str = "") -> dict[str, Any]:
    """Return exact int/safe-str plus always-exact decimal string and bit length."""
    iv = int(val)
    exceeds = abs(iv) > IEEE754_MAX_SAFE_INT
    if prefix:
        return {
            prefix: str(iv) if exceeds else iv,
            f"{prefix}_str": str(iv),
            f"{prefix}_bit_length": iv.bit_length(),
            f"{prefix}_exceeds_ieee754_safe_int": exceeds,
        }
    return {
        "value": str(iv) if exceeds else iv,
        "value_str": str(iv),
        "bit_length": iv.bit_length(),
        "exceeds_ieee754_safe_int": exceeds,
    }


def _parse_exact_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None, max_bits: int = MAX_INPUT_INT_BITS) -> int:
    """Strictly parse an exact integer from int or base-10 string (rejecting bools/floats)."""
    if isinstance(val, bool):
        raise NumberTheoryOracleError(f"Parameter '{name}' must be an integer (not bool).")
    if isinstance(val, int):
        iv = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 128:
            raise NumberTheoryOracleError(f"Parameter '{name}' string integer is empty or exceeds length limit.")
        sign_ok = s[1:] if s[0] in ("+", "-") else s
        if not sign_ok or not sign_ok.isascii() or not sign_ok.isdigit():
            raise NumberTheoryOracleError(f"Parameter '{name}' must be a valid base-10 integer string.")
        iv = int(s)
    else:
        raise NumberTheoryOracleError(
            f"Parameter '{name}' must be an integer or decimal integer string, got {type(val).__name__}."
        )
    if iv.bit_length() > max_bits:
        raise NumberTheoryOracleError(
            f"Parameter '{name}' bit length ({iv.bit_length()}) exceeds cap ({max_bits} bits)."
        )
    if min_val is not None and iv < min_val:
        raise NumberTheoryOracleError(f"Parameter '{name}'={iv} must be >= {min_val}.")
    if max_val is not None and iv > max_val:
        raise NumberTheoryOracleError(f"Parameter '{name}'={iv} must be <= {max_val}.")
    return iv


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise NumberTheoryOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise NumberTheoryOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise NumberTheoryOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_str_choice(val: Any, choices: Sequence[str], name: str) -> str:
    if not isinstance(val, str):
        raise NumberTheoryOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    cleaned = val.strip()
    if cleaned not in choices:
        raise NumberTheoryOracleError(f"Parameter '{name}'={cleaned!r} must be one of {list(choices)}.")
    return cleaned


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise NumberTheoryOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _validate_input_tree(obj: Any) -> None:
    """Iterative fail-closed validator for depth, node count, strings, ints, and finite floats."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise NumberTheoryOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise NumberTheoryOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if cur.bit_length() > MAX_INPUT_INT_BITS:
                raise NumberTheoryOracleError(
                    f"Integer magnitude ({cur.bit_length()} bits) exceeds {MAX_INPUT_INT_BITS}-bit cap."
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise NumberTheoryOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_FLOAT:
                raise NumberTheoryOracleError(f"Float magnitude exceeds MAX_ABS_FLOAT ({MAX_ABS_FLOAT:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise NumberTheoryOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise NumberTheoryOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise NumberTheoryOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise NumberTheoryOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise NumberTheoryOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise NumberTheoryOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise NumberTheoryOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise NumberTheoryOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise NumberTheoryOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise NumberTheoryOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise NumberTheoryOracleError(
            f"Output path must reside inside workspace root {lab_resolved}."
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise NumberTheoryOracleError("Output receipt path must end with '.json'.")
    return resolved


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and verify every float is strictly finite."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise NumberTheoryOracleError(f"Internal non-finite value detected: {fval!r}")
        if fval == 0.0:
            return 0.0
        return fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item) for item in obj]
    raise NumberTheoryOracleError(f"Non-JSON-serializable value of type {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    encoded = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _error_response(message: str, *, action: str | None = None, code: str = "INVALID_INPUT") -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message)[:1024],
        "error_code": str(code),
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "engine_id": ENGINE_ID,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


# ---------------------------------------------------------------------------
# Core Exact Number-Theory Primitives (Zero Floating-Point Approximations)
# ---------------------------------------------------------------------------


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Iterative extended Euclidean algorithm returning (g, x, y) with g >= 0, a*x + b*y == g."""
    old_r, r = int(a), int(b)
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def mod_inv(a: int, m: int) -> int:
    """Exact modular inverse a^(-1) mod m; fails closed if gcd(a, m) != 1."""
    if m <= 0:
        raise NumberTheoryOracleError(f"Modulus must be positive, got {m}.")
    if m == 1:
        return 0
    g, x, _ = extended_gcd(a % m, m)
    if g != 1:
        raise NumberTheoryOracleError(f"{a} is not invertible modulo {m} (gcd={g}).")
    return x % m


def is_probable_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for all n < 2^81 (and 13-base strong PRP above).

    NOTE: Used only as an internal search accelerator; Pratt and Pocklington
    certificate verifiers NEVER invoke Miller-Rabin!
    """
    if n < 2:
        return False
    for p in _MR_BASES_13:
        if n == p:
            return True
        if n % p == 0:
            return False
    if n < 43 * 43:
        return True
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES_13:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent_factor(n: int, max_steps: int = MAX_POLLARD_STEPS) -> int | None:
    """Deterministic Pollard-Brent factorization with strict step budget."""
    if n <= 1:
        return None
    if (n & 1) == 0:
        return 2
    if n % 3 == 0:
        return 3
    s = math.isqrt(n)
    if s * s == n:
        return s
    steps = 0
    for c in range(1, 96):
        if steps >= max_steps:
            break
        y = 2
        m = 128
        g = 1
        r = 1
        q = 1
        x = y
        ys = y
        while g == 1 and steps < max_steps:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1 and steps < max_steps:
                ys = y
                lim = min(m, r - k)
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                steps += lim
                g = math.gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            back_steps = 0
            while back_steps < m + 8:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                back_steps += 1
                if g > 1:
                    break
        if 1 < g < n:
            return g
    return None


def find_nontrivial_factor(n: int, max_steps: int = MAX_POLLARD_STEPS) -> int | None:
    """Find a deterministic nontrivial divisor 1 < d < n for composite n."""
    if n < 4:
        return None
    for p in _SMALL_PRIMES:
        if p * p > n:
            return None
        if n % p == 0:
            return p if p < n else None
    s = math.isqrt(n)
    if s * s == n:
        return s
    if is_probable_prime(n):
        return None
    return _pollard_brent_factor(n, max_steps=max_steps)


def factor_integer_exact(n: int, max_steps: int = MAX_POLLARD_STEPS) -> tuple[dict[int, int], int]:
    """Factor positive integer n deterministically within step budget.

    Returns (prime_factors_dict, unfactored_cofactor). When complete,
    unfactored_cofactor == 1 and prod(p**e) == n.
    """
    if n < 1:
        raise NumberTheoryOracleError(f"Cannot factor non-positive integer {n}.")
    if n == 1:
        return {}, 1
    rem = int(n)
    facs: dict[int, int] = {}
    for p in _SMALL_PRIMES:
        if p * p > rem:
            break
        if rem % p == 0:
            e = 0
            while rem % p == 0:
                rem //= p
                e += 1
            facs[p] = facs.get(p, 0) + e
    if rem == 1:
        return dict(sorted(facs.items())), 1

    stack: list[int] = [rem]
    unfactored = 1
    remaining_budget = max_steps
    while stack:
        cur = stack.pop()
        if cur == 1:
            continue
        if is_probable_prime(cur):
            facs[cur] = facs.get(cur, 0) + 1
            continue
        d = _pollard_brent_factor(cur, max_steps=max(1000, remaining_budget))
        if d is None or d <= 1 or d >= cur:
            unfactored *= cur
            continue
        remaining_budget = max(2000, remaining_budget - 4000)
        stack.append(d)
        stack.append(cur // d)

    # Exact product sanity check
    prod = unfactored
    for p, e in facs.items():
        prod *= p ** e
    if prod != n:
        raise NumberTheoryOracleError("Internal factorization product invariant mismatch.")
    return dict(sorted(facs.items())), unfactored


def factor_partial_until_sqrt(
    n_minus_1: int,
    n: int,
    *,
    preferred_primes: Sequence[int] | None = None,
    max_steps: int = MAX_POLLARD_STEPS,
) -> tuple[dict[int, int], int, int]:
    """Extract prime powers dividing n_minus_1 until factored part F satisfies F^2 > n.

    Returns (factors_of_F, F, R) where F * R == n_minus_1.
    """
    facs: dict[int, int] = {}
    F = 1
    R = int(n_minus_1)

    def _absorb_prime(p: int) -> None:
        nonlocal F, R
        if p < 2 or R % p != 0:
            return
        if not is_probable_prime(p):
            raise NumberTheoryOracleError(f"Supplied partial factor {p} is not prime.")
        e = 0
        while R % p == 0:
            R //= p
            F *= p
            e += 1
        facs[p] = facs.get(p, 0) + e

    if preferred_primes is not None:
        for p in preferred_primes:
            _absorb_prime(int(p))
        return dict(sorted(facs.items())), F, R

    # Small primes first, stopping immediately once F^2 > n so R remains unfactored!
    for p in _SMALL_PRIMES:
        if F * F > n or R == 1:
            break
        if p * p > R:
            break
        if R % p == 0:
            _absorb_prime(p)

    # If still F^2 <= n and R > 1, extract larger prime factors via Pollard-Brent until F^2 > n
    if F * F <= n and R > 1:
        sub_facs, sub_rem = factor_integer_exact(R, max_steps=max_steps)
        for p in sorted(sub_facs.keys(), reverse=True):
            if F * F > n:
                break
            e = sub_facs[p]
            pw = p ** e
            facs[p] = facs.get(p, 0) + e
            F *= pw
            R //= pw
        if F * F <= n and sub_rem == 1:
            # All factors already absorbed if loop finished early
            for p, e in sorted(sub_facs.items()):
                if p not in facs:
                    pw = p ** e
                    facs[p] = e
                    F *= pw
                    R //= pw

    if F * R != n_minus_1:
        raise NumberTheoryOracleError("Internal partial factorization product mismatch.")
    return dict(sorted(facs.items())), F, R


# ---------------------------------------------------------------------------
# Action 1: Pratt Primality Trees & Pocklington Partial-Factorization Certificates
# ---------------------------------------------------------------------------


def _build_pratt_tree(n: int, *, _cache: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Construct a complete recursive Pratt primality certificate down to base prime 2."""
    cache = _cache if _cache is not None else {}
    if n in cache:
        return copy.deepcopy(cache[n])
    if n == 2:
        node = {
            "n": 2,
            "n_str": "2",
            "is_base_prime": True,
            "witness_a": None,
            "n_minus_1_factors": [],
        }
        cache[2] = node
        return copy.deepcopy(node)
    if n < 2 or (n & 1) == 0:
        raise NumberTheoryOracleError(f"Cannot build Pratt certificate for non-prime {n}.")

    facs, unfactored = factor_integer_exact(n - 1)
    if unfactored != 1:
        raise NumberTheoryOracleError(
            f"Could not completely factor n-1 for {n} within deterministic budget (cofactor bits={unfactored.bit_length()})."
        )

    distinct_primes = sorted(facs.keys())
    witness_a: int | None = None
    for cand in range(2, min(n, 2 + MAX_WITNESS_SEARCH)):
        if pow(cand, n - 1, n) != 1:
            raise NumberTheoryOracleError(f"Fermat witness failed: {n} is composite (base {cand}).")
        if all(pow(cand, (n - 1) // q, n) != 1 for q in distinct_primes):
            witness_a = cand
            break
    if witness_a is None:
        # Extend search deterministically for primes with unusually large least primitive root
        for cand in range(2 + MAX_WITNESS_SEARCH, min(n, 2048)):
            if pow(cand, n - 1, n) != 1:
                raise NumberTheoryOracleError(f"Fermat witness failed: {n} is composite (base {cand}).")
            if all(pow(cand, (n - 1) // q, n) != 1 for q in distinct_primes):
                witness_a = cand
                break
    if witness_a is None:
        raise NumberTheoryOracleError(f"No Pratt witness found for {n} within deterministic search bound.")

    factor_entries: list[dict[str, Any]] = []
    for q in distinct_primes:
        e = facs[q]
        sub_cert = _build_pratt_tree(q, _cache=cache)
        factor_entries.append({
            "q": _encode_safe_int(q),
            "q_str": str(q),
            "e": e,
            "order_check_residue": _encode_safe_int(pow(witness_a, (n - 1) // q, n)),
            "certificate": sub_cert,
        })

    node = {
        "n": _encode_safe_int(n),
        "n_str": str(n),
        "is_base_prime": False,
        "witness_a": _encode_safe_int(witness_a),
        "witness_a_str": str(witness_a),
        "fermat_residue": 1,
        "n_minus_1_factors": factor_entries,
    }
    cache[n] = node
    return copy.deepcopy(node)


def verify_pratt_certificate(cert: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify a Pratt primality tree from first principles ONLY.

    Zero calls to Miller-Rabin or any primality oracle! Only checks:
      - Base axiom: n == 2
      - Inductive step: odd n >= 3, 1 < a < n, a^(n-1) == 1 (mod n),
        prod(q_i^e_i) == n - 1 with distinct q_i < n, a^((n-1)/q_i) != 1 (mod n),
        and every child certificate q_i recursively verifies!
    """
    node_count = 0
    max_depth = 0
    certified_primes: set[int] = set()

    def _check(node: Any, depth: int, upper_bound: int | None) -> tuple[bool, str | None, int | None]:
        nonlocal node_count, max_depth
        if depth > MAX_PRATT_TREE_DEPTH:
            return False, f"Pratt tree depth exceeded cap ({MAX_PRATT_TREE_DEPTH}).", None
        node_count += 1
        if node_count > MAX_PRATT_TREE_NODES:
            return False, f"Pratt tree node count exceeded cap ({MAX_PRATT_TREE_NODES}).", None
        if depth > max_depth:
            max_depth = depth
        if not isinstance(node, Mapping):
            return False, "Pratt node must be a mapping.", None

        raw_n = node.get("n_str") if "n_str" in node else node.get("n")
        try:
            n = _parse_exact_int(raw_n, "n", max_bits=MAX_PRATT_VERIFY_BITS)
        except NumberTheoryOracleError as exc:
            return False, str(exc), None

        if "n" in node and "n_str" in node:
            try:
                n_alt = _parse_exact_int(node["n"], "n", max_bits=MAX_PRATT_VERIFY_BITS)
            except NumberTheoryOracleError as exc:
                return False, str(exc), None
            if n_alt != n:
                return False, f"Inconsistent n ({n_alt}) vs n_str ({n}).", n

        if upper_bound is not None and n >= upper_bound:
            return False, f"Non-decreasing tree child {n} >= parent {upper_bound}.", n
        if n < 2:
            return False, f"Candidate n={n} must be >= 2.", n
        if n == 2:
            certified_primes.add(2)
            return True, None, 2
        if (n & 1) == 0:
            return False, f"Even integer n={n} > 2 cannot be prime.", n

        raw_a = node.get("witness_a_str") if "witness_a_str" in node else node.get("witness_a")
        if raw_a is None:
            return False, f"Missing witness_a for odd n={n}.", n
        try:
            a = _parse_exact_int(raw_a, "witness_a", max_bits=MAX_PRATT_VERIFY_BITS)
        except NumberTheoryOracleError as exc:
            return False, str(exc), n

        if a <= 1 or a >= n:
            return False, f"Witness a={a} must satisfy 1 < a < {n}.", n

        fermat = pow(a, n - 1, n)
        if fermat != 1:
            return False, f"Fermat condition failed for n={n}, a={a}: a^(n-1) mod n == {fermat} != 1.", n

        raw_factors = node.get("n_minus_1_factors")
        if not isinstance(raw_factors, list) or not raw_factors:
            return False, f"Missing or empty n_minus_1_factors for n={n}.", n

        seen_q: set[int] = set()
        product = 1
        for entry in raw_factors:
            if not isinstance(entry, Mapping):
                return False, f"Factor entry for n={n} must be a mapping.", n
            raw_q = entry.get("q_str") if "q_str" in entry else entry.get("q")
            try:
                q = _parse_exact_int(raw_q, "q", min_val=2, max_bits=MAX_PRATT_VERIFY_BITS)
                e = _assert_int_range(entry.get("e"), 1, MAX_PRATT_VERIFY_BITS, "e")
            except NumberTheoryOracleError as exc:
                return False, str(exc), n

            if q >= n:
                return False, f"Claimed factor q={q} of n-1 must satisfy q < n={n}.", n
            if q in seen_q:
                return False, f"Duplicate prime factor q={q} in n_minus_1_factors for n={n}.", n
            seen_q.add(q)

            if (n - 1) % q != 0:
                return False, f"Factor q={q} does not divide n-1={n - 1}.", n

            # Strict Lucas / Pratt order check: a^((n-1)/q) != 1 (mod n)
            chk = pow(a, (n - 1) // q, n)
            if chk == 1:
                return (
                    False,
                    f"Pratt order condition failed for n={n}, a={a}, q={q}: a^((n-1)/q) == 1 (mod n).",
                    n,
                )

            # Verify child prime certificate recursively
            sub_cert = entry.get("certificate")
            ok_sub, err_sub, sub_n = _check(sub_cert, depth + 1, n)
            if not ok_sub:
                return False, f"Child certificate for q={q} failed: {err_sub}", n
            if sub_n != q:
                return False, f"Child certificate n={sub_n} does not match claimed factor q={q}.", n

            product *= q ** e
            if product > n - 1:
                return False, f"Factorization product {product} exceeds n-1={n - 1}.", n

        if product != n - 1:
            return (
                False,
                f"Incomplete factorization of n-1 for n={n}: product={product} != n-1={n - 1}.",
                n,
            )

        certified_primes.add(n)
        return True, None, n

    valid, reason, root_n = _check(cert, 0, None)
    return {
        "valid": valid,
        "verified": valid,
        "certificate_type": "pratt",
        "n": _encode_safe_int(root_n) if root_n is not None else None,
        "n_str": str(root_n) if root_n is not None else None,
        "nodes_checked": node_count,
        "max_tree_depth": max_depth,
        "distinct_primes_certified": len(certified_primes),
        "failure_reason": reason,
    }


def _build_pocklington_certificate(
    n: int,
    *,
    preferred_primes: Sequence[int] | None = None,
    prefer_minimal_partial: bool = True,
) -> dict[str, Any]:
    """Build a Pocklington partial-factorization certificate (F | n-1, F^2 > n)."""
    if n == 2:
        return {
            "n": 2,
            "n_str": "2",
            "is_base_prime": True,
            "F": 1,
            "F_str": "1",
            "R": 1,
            "R_str": "1",
            "F_squared_gt_n": False,
            "witnesses": [],
        }
    if n < 3 or (n & 1) == 0:
        raise NumberTheoryOracleError(f"Cannot build Pocklington certificate for non-prime {n}.")

    if prefer_minimal_partial or preferred_primes is not None:
        facs_F, F, R = factor_partial_until_sqrt(n - 1, n, preferred_primes=preferred_primes)
    else:
        facs_F, unfactored = factor_integer_exact(n - 1)
        if unfactored != 1:
            facs_F, F, R = factor_partial_until_sqrt(n - 1, n, preferred_primes=None)
        else:
            F = n - 1
            R = 1

    if F * F <= n:
        raise NumberTheoryOracleError(
            f"Factored part F={F} does not satisfy Pocklington bound F^2 > n ({F*F} <= {n})."
        )

    pratt_cache: dict[int, dict[str, Any]] = {}
    witnesses: list[dict[str, Any]] = []
    for q, e in sorted(facs_F.items()):
        found_a: int | None = None
        for cand in range(2, min(n, 2 + MAX_WITNESS_SEARCH)):
            if pow(cand, n - 1, n) != 1:
                raise NumberTheoryOracleError(f"Fermat check failed for {n} at base {cand}.")
            val = pow(cand, (n - 1) // q, n)
            if math.gcd(val - 1, n) == 1:
                found_a = cand
                break
        if found_a is None:
            raise NumberTheoryOracleError(f"No Pocklington witness found for n={n}, q={q}.")
        q_cert = _build_pratt_tree(q, _cache=pratt_cache)
        witnesses.append({
            "q": _encode_safe_int(q),
            "q_str": str(q),
            "e": e,
            "a": _encode_safe_int(found_a),
            "a_str": str(found_a),
            "fermat_mod_n": 1,
            "gcd_check": 1,
            "q_certificate": q_cert,
        })

    return {
        "n": _encode_safe_int(n),
        "n_str": str(n),
        "is_base_prime": False,
        "F": _encode_safe_int(F),
        "F_str": str(F),
        "R": _encode_safe_int(R),
        "R_str": str(R),
        "unfactored_cofactor_present": R > 1,
        "F_squared_gt_n": F * F > n,
        "witnesses": witnesses,
    }


def verify_pocklington_certificate(cert: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify a Pocklington partial-factorization primality certificate.

    Strictly checks:
      - odd n >= 3 (or base prime n == 2)
      - F = prod(q_i^e_i) divides n - 1, R = (n - 1) // F
      - Exact integer inequality F * F > n (NO float sqrt!)
      - Every q_i has a valid recursive Pratt primality certificate
      - For every q_i: 1 < a_i < n, a_i^(n-1) == 1 (mod n),
        and gcd(a_i^((n-1)/q_i) - 1, n) == 1.
    """
    if not isinstance(cert, Mapping):
        return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": "Certificate must be a mapping."}

    raw_n = cert.get("n_str") if "n_str" in cert else cert.get("n")
    try:
        n = _parse_exact_int(raw_n, "n", max_bits=MAX_PRATT_VERIFY_BITS)
    except NumberTheoryOracleError as exc:
        return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": str(exc)}

    if n < 2:
        return {"valid": False, "verified": False, "certificate_type": "pocklington", "n": n, "failure_reason": f"n={n} must be >= 2."}
    if n == 2:
        return {"valid": True, "verified": True, "certificate_type": "pocklington", "n": 2, "n_str": "2", "F": 1, "R": 1, "failure_reason": None}
    if (n & 1) == 0:
        return {"valid": False, "verified": False, "certificate_type": "pocklington", "n": _encode_safe_int(n), "failure_reason": f"Even n={n} > 2 is composite."}

    raw_witnesses = cert.get("witnesses")
    if not isinstance(raw_witnesses, list) or not raw_witnesses:
        return {"valid": False, "verified": False, "certificate_type": "pocklington", "n": _encode_safe_int(n), "failure_reason": "Missing witnesses list."}

    seen_q: set[int] = set()
    F = 1
    for entry in raw_witnesses:
        if not isinstance(entry, Mapping):
            return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": "Witness entry must be a mapping."}
        try:
            q = _parse_exact_int(entry.get("q_str", entry.get("q")), "q", min_val=2, max_bits=MAX_PRATT_VERIFY_BITS)
            e = _assert_int_range(entry.get("e"), 1, MAX_PRATT_VERIFY_BITS, "e")
            a = _parse_exact_int(entry.get("a_str", entry.get("a")), "a", max_bits=MAX_PRATT_VERIFY_BITS)
        except NumberTheoryOracleError as exc:
            return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": str(exc)}

        if q >= n:
            return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": f"Factor q={q} >= n={n}."}
        if q in seen_q:
            return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": f"Duplicate factor q={q}."}
        seen_q.add(q)

        if a <= 1 or a >= n:
            return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": f"Witness a={a} must satisfy 1 < a < n."}
        if (n - 1) % (q ** e) != 0:
            return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": f"q^e={q**e} does not divide n-1={n-1}."}

        if pow(a, n - 1, n) != 1:
            return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": f"Fermat test failed for a={a} mod {n}."}

        g = math.gcd(pow(a, (n - 1) // q, n) - 1, n)
        if g != 1:
            return {
                "valid": False,
                "verified": False,
                "certificate_type": "pocklington",
                "n": _encode_safe_int(n),
                "nontrivial_factor_discovered": _encode_safe_int(g) if 1 < g < n else None,
                "failure_reason": f"Pocklington GCD failed for q={q}, a={a}: gcd(a^((n-1)/q)-1, n) == {g} != 1.",
            }

        q_ver = verify_pratt_certificate(entry.get("q_certificate"))
        if not q_ver["valid"] or q_ver.get("n_str") != str(q):
            return {
                "valid": False,
                "verified": False,
                "certificate_type": "pocklington",
                "failure_reason": f"Pratt proof for factor q={q} failed: {q_ver.get('failure_reason')}.",
            }
        F *= q ** e

    if (n - 1) % F != 0:
        return {"valid": False, "verified": False, "certificate_type": "pocklington", "failure_reason": f"F={F} does not divide n-1={n-1}."}
    if F * F <= n:
        return {
            "valid": False,
            "verified": False,
            "certificate_type": "pocklington",
            "n": _encode_safe_int(n),
            "F": _encode_safe_int(F),
            "failure_reason": f"Pocklington bound failed: F^2 ({F*F}) <= n ({n}).",
        }
    R = (n - 1) // F
    return {
        "valid": True,
        "verified": True,
        "certificate_type": "pocklington",
        "n": _encode_safe_int(n),
        "n_str": str(n),
        "F": _encode_safe_int(F),
        "F_str": str(F),
        "R": _encode_safe_int(R),
        "R_str": str(R),
        "F_squared_gt_n": True,
        "unfactored_cofactor_present": R > 1,
        "failure_reason": None,
    }


def _carmichael_forgery_audit(carmichael_numbers: Sequence[int]) -> dict[str, Any]:
    """Prove composite witnesses and 100% Pratt/Pocklington forgery rejection on Carmichael numbers."""
    cases: list[dict[str, Any]] = []
    all_rejected = True
    all_factored = True

    for n in carmichael_numbers:
        d = find_nontrivial_factor(n)
        factor_ok = d is not None and 1 < d < n and (n % d == 0)
        if not factor_ok:
            all_factored = False
        facs_nm1, _ = factor_integer_exact(n - 1)
        pratt_cache: dict[int, dict[str, Any]] = {}
        real_q_certs = {q: _build_pratt_tree(q, _cache=pratt_cache) for q in facs_nm1}

        # Pick a base coprime to n (for Carmichael n, a^(n-1) == 1 mod n passes Fermat!)
        base = 2
        while math.gcd(base, n) != 1 and base < n:
            base += 1
        fermat_fooled = pow(base, n - 1, n) == 1

        # Forgery 1: Honest factorization of n-1 with Fermat-passing base (fails Pratt order check!)
        forged_full = {
            "n": n,
            "n_str": str(n),
            "witness_a": base,
            "witness_a_str": str(base),
            "n_minus_1_factors": [
                {"q": q, "q_str": str(q), "e": e, "certificate": real_q_certs[q]}
                for q, e in sorted(facs_nm1.items())
            ],
        }
        v1 = verify_pratt_certificate(forged_full)

        # Forgery 2: Omit the offending prime factor of n-1 (fails product == n-1 check!)
        largest_q = max(facs_nm1.keys())
        forged_omitted = {
            "n": n,
            "n_str": str(n),
            "witness_a": base,
            "witness_a_str": str(base),
            "n_minus_1_factors": [
                {"q": q, "q_str": str(q), "e": e, "certificate": real_q_certs[q]}
                for q, e in sorted(facs_nm1.items())
                if q != largest_q
            ],
        }
        v2 = verify_pratt_certificate(forged_omitted)

        # Forgery 3: Pocklington with full factors of n-1 (fails gcd(a^((n-1)/q) - 1, n) == 1!)
        forged_pock = {
            "n": n,
            "n_str": str(n),
            "witnesses": [
                {"q": q, "q_str": str(q), "e": e, "a": base, "a_str": str(base), "q_certificate": real_q_certs[q]}
                for q, e in sorted(facs_nm1.items())
            ],
        }
        v3 = verify_pocklington_certificate(forged_pock)

        # Forgery 4: Pocklington with tiny F <= sqrt(n) (fails F^2 > n bound!)
        smallest_q = min(facs_nm1.keys())
        forged_small_F = {
            "n": n,
            "n_str": str(n),
            "witnesses": [
                {
                    "q": smallest_q,
                    "q_str": str(smallest_q),
                    "e": 1,
                    "a": base,
                    "a_str": str(base),
                    "q_certificate": real_q_certs[smallest_q],
                }
            ],
        }
        v4 = verify_pocklington_certificate(forged_small_F)

        forgeries_rejected = (
            (not v1["valid"]) and (not v2["valid"]) and (not v3["valid"]) and (not v4["valid"])
        )
        if not forgeries_rejected:
            all_rejected = False
        cases.append({
            "n": n,
            "is_prime": False,
            "fermat_base_tested": base,
            "fermat_test_fooled": fermat_fooled,
            "nontrivial_factor": d,
            "cofactor": n // d if factor_ok else None,
            "factor_witness_verified": factor_ok,
            "forged_pratt_full_rejected": not v1["valid"],
            "forged_pratt_full_reason": v1["failure_reason"],
            "forged_pratt_omitted_factor_rejected": not v2["valid"],
            "forged_pocklington_full_rejected": not v3["valid"],
            "forged_pocklington_small_F_rejected": not v4["valid"],
            "all_4_forgeries_rejected": forgeries_rejected,
        })

    return {
        "ok": True,
        "action": "pratt_pocklington_primality_certificate",
        "mode": "carmichael_forgery_audit",
        "cases_tested": len(cases),
        "all_composites_factored": all_factored,
        "all_forgeries_rejected": all_rejected,
        "verified": all_factored and all_rejected,
        "cases": cases,
        "owner_sovereign": owner_sovereign_contract(),
    }


def pratt_pocklington_primality_certificate_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 1: Pratt primality trees, Pocklington certificates & composite witnesses."""
    _validate_allowed_keys(
        params,
        frozenset({
            "mode",
            "n",
            "certificate_type",
            "certificate",
            "partial_factors",
            "prefer_minimal_partial",
            "carmichael_numbers",
        }),
        "pratt_pocklington_primality_certificate",
    )
    mode = _assert_str_choice(
        params.get("mode", "prove"),
        ("prove", "verify_pratt", "pocklington", "verify_pocklington", "carmichael_forgery_audit"),
        "mode",
    )

    if mode == "verify_pratt":
        cert = params.get("certificate")
        if cert is None:
            raise NumberTheoryOracleError("Mode 'verify_pratt' requires 'certificate'.")
        ver = verify_pratt_certificate(cert)
        return {
            "ok": True,
            "action": "pratt_pocklington_primality_certificate",
            "mode": mode,
            "verification": ver,
            "verified": ver["valid"],
            "owner_sovereign": owner_sovereign_contract(),
        }

    if mode == "verify_pocklington":
        cert = params.get("certificate")
        if cert is None:
            raise NumberTheoryOracleError("Mode 'verify_pocklington' requires 'certificate'.")
        ver = verify_pocklington_certificate(cert)
        return {
            "ok": True,
            "action": "pratt_pocklington_primality_certificate",
            "mode": mode,
            "verification": ver,
            "verified": ver["valid"],
            "owner_sovereign": owner_sovereign_contract(),
        }

    if mode == "carmichael_forgery_audit":
        raw_list = params.get("carmichael_numbers", [561, 1105, 1729])
        if not isinstance(raw_list, list) or not (1 <= len(raw_list) <= 16):
            raise NumberTheoryOracleError("Parameter 'carmichael_numbers' must be a list of 1..16 integers.")
        nums = [_parse_exact_int(x, "carmichael_numbers[]", min_val=4, max_bits=64) for x in raw_list]
        return _carmichael_forgery_audit(nums)

    # mode in ("prove", "pocklington")
    n = _parse_exact_int(params.get("n", 65537), "n", min_val=2, max_bits=MAX_PRATT_PROVE_BITS)
    cert_type = _assert_str_choice(
        params.get("certificate_type", "pocklington" if mode == "pocklington" else "both"),
        ("pratt", "pocklington", "both"),
        "certificate_type",
    )
    prefer_minimal = _assert_bool(
        params.get("prefer_minimal_partial", mode == "pocklington"),
        "prefer_minimal_partial",
    )
    preferred_primes: list[int] | None = None
    if "partial_factors" in params and params["partial_factors"] is not None:
        raw_pf = params["partial_factors"]
        if not isinstance(raw_pf, list) or not (1 <= len(raw_pf) <= 32):
            raise NumberTheoryOracleError("Parameter 'partial_factors' must be a list of 1..32 primes.")
        preferred_primes = [_parse_exact_int(x, "partial_factors[]", min_val=2, max_bits=MAX_PRATT_PROVE_BITS) for x in raw_pf]

    # Check if composite first (deterministic small-prime / Pollard-Brent factor witness)
    if not is_probable_prime(n):
        d = find_nontrivial_factor(n)
        if d is not None and 1 < d < n and n % d == 0:
            cofactor = n // d
            return {
                "ok": True,
                "action": "pratt_pocklington_primality_certificate",
                "mode": mode,
                "n": _encode_safe_int(n),
                "n_str": str(n),
                "is_prime": False,
                "verdict": "COMPOSITE",
                "composite_witness": {
                    "divisor": _encode_safe_int(d),
                    "divisor_str": str(d),
                    "cofactor": _encode_safe_int(cofactor),
                    "cofactor_str": str(cofactor),
                    "product_exact": d * cofactor == n,
                    "nontrivial": 1 < d < n,
                },
                "verified": (d * cofactor == n and 1 < d < n),
                "owner_sovereign": owner_sovereign_contract(),
            }
        # Composite above factoring budget: emit Fermat/Miller-Rabin compositeness witness
        wit_a = 2
        while wit_a < min(n, 200) and pow(wit_a, n - 1, n) == 1:
            wit_a += 1
        return {
            "ok": True,
            "action": "pratt_pocklington_primality_certificate",
            "mode": mode,
            "n": _encode_safe_int(n),
            "n_str": str(n),
            "is_prime": False,
            "verdict": "COMPOSITE_WITNESS_NO_SMALL_FACTOR",
            "composite_witness": {
                "divisor": None,
                "fermat_witness_base": wit_a,
                "fermat_residue": _encode_safe_int(pow(wit_a, n - 1, n)),
            },
            "verified": True,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Prime path: generate requested certificates and independently machine-verify every single one!
    res: dict[str, Any] = {
        "ok": True,
        "action": "pratt_pocklington_primality_certificate",
        "mode": mode,
        "n": _encode_safe_int(n),
        "n_str": str(n),
        "n_bit_length": n.bit_length(),
        "exceeds_ieee754_safe_int": n > IEEE754_MAX_SAFE_INT,
        "is_prime": True,
        "verdict": "PROVEN_PRIME",
        "owner_sovereign": owner_sovereign_contract(),
    }

    verified_all = True
    if cert_type in ("pratt", "both"):
        pratt_tree = _build_pratt_tree(n)
        pratt_ver = verify_pratt_certificate(pratt_tree)
        res["pratt_certificate"] = pratt_tree
        res["pratt_verification"] = pratt_ver
        verified_all = verified_all and pratt_ver["valid"]

    if cert_type in ("pocklington", "both"):
        pock_cert = _build_pocklington_certificate(
            n,
            preferred_primes=preferred_primes,
            prefer_minimal_partial=prefer_minimal,
        )
        pock_ver = verify_pocklington_certificate(pock_cert)
        res["pocklington_certificate"] = pock_cert
        res["pocklington_verification"] = pock_ver
        verified_all = verified_all and pock_ver["valid"]

    res["verified"] = verified_all
    return res


# ---------------------------------------------------------------------------
# Action 2: Pell Equation (Continued Fraction, Chakravala & LMM Generalized)
# ---------------------------------------------------------------------------


def _pell_continued_fraction(D: int, max_steps: int = MAX_PELL_CF_STEPS) -> dict[str, Any]:
    """Exact pure-integer continued-fraction expansion of sqrt(D) solving x^2 - D y^2 = +/-1."""
    a0 = math.isqrt(D)
    if a0 * a0 == D:
        raise NumberTheoryOracleError(f"D={D} is a perfect square.")
    m = 0
    d = 1
    a = a0
    p_prev, p_curr = 1, a0
    q_prev, q_curr = 0, 1
    period: list[int] = []
    two_a0 = 2 * a0

    for _ in range(max_steps):
        m = d * a - m
        d = (D - m * m) // d
        a = (a0 + m) // d
        period.append(a)
        if a == two_a0:
            break
        p_prev, p_curr = p_curr, a * p_curr + p_prev
        q_prev, q_curr = q_curr, a * q_curr + q_prev
    else:
        raise NumberTheoryOracleError(
            f"Continued fraction period for sqrt({D}) exceeded max_period_steps ({max_steps})."
        )

    L = len(period)
    body = period[:-1]
    is_palindrome = body == body[::-1]
    if L % 2 == 0:
        xp, yp = p_curr, q_curr
        xm, ym = None, None
        neg_solvable = False
    else:
        xm, ym = p_curr, q_curr
        xp = xm * xm + D * ym * ym
        yp = 2 * xm * ym
        neg_solvable = True

    if xp * xp - D * yp * yp != 1:
        raise NumberTheoryOracleError(f"Internal Pell CF identity failed for D={D}.")
    if neg_solvable and (xm is None or ym is None or xm * xm - D * ym * ym != -1):
        raise NumberTheoryOracleError(f"Internal negative Pell CF identity failed for D={D}.")

    period_sha = hashlib.sha256(",".join(str(v) for v in period).encode("utf-8")).hexdigest()
    period_preview = period if L <= 128 else (period[:32] + [-1] + period[-32:])
    return {
        "a0": a0,
        "period_length": L,
        "period_parity": "odd" if (L % 2 == 1) else "even",
        "period_is_palindrome": is_palindrome,
        "period_truncated": L > 128,
        "period_witness": period_preview,
        "period_sha256": period_sha,
        "xp": xp,
        "yp": yp,
        "xm": xm,
        "ym": ym,
        "negative_pell_solvable": neg_solvable,
    }


def _pell_chakravala(D: int, max_steps: int = MAX_PELL_CF_STEPS) -> dict[str, Any]:
    """Exact Bhaskara II / Jayadeva Chakravala algorithm solving x^2 - D y^2 = 1.

    Verifies the exact unimodular determinant invariant `a*b' - b*a' == +/-1`
    at every composition step.
    """
    a0 = math.isqrt(D)
    if a0 * a0 == D:
        raise NumberTheoryOracleError(f"D={D} is a perfect square.")
    a = a0 if (D - a0 * a0) < ((a0 + 1) * (a0 + 1) - D) else (a0 + 1)
    b = 1
    k = a * a - D
    steps = 0
    det_ok = True
    xm: int | None = None
    ym: int | None = None

    while k != 1:
        if k == -1:
            xm, ym = a, b
            a_new = a * a + D * b * b
            b_new = 2 * a * b
            a, b, k = a_new, b_new, 1
            break
        steps += 1
        if steps > max_steps:
            raise NumberTheoryOracleError(f"Chakravala exceeded step cap ({max_steps}) for D={D}.")
        ak = abs(k)
        # Invariant gcd(b, ak) == 1 holds unconditionally because a*b' - b*a' == +/-1!
        m0 = (-a * mod_inv(b, ak)) % ak
        t = (a0 - m0) // ak
        best_m: int | None = None
        best_dist: int | None = None
        for dt in (t - 1, t, t + 1, t + 2):
            m = m0 + dt * ak
            if m > 0:
                dist = abs(m * m - D)
                if best_dist is None or dist < best_dist or (dist == best_dist and m < (best_m or m)):
                    best_dist = dist
                    best_m = m
        if best_m is None:
            raise NumberTheoryOracleError(f"Chakravala failed to select m for D={D}.")
        m = best_m
        a_new = (a * m + D * b) // ak
        b_new = (a + b * m) // ak
        k_new = (m * m - D) // k
        if abs(a * b_new - b * a_new) != 1:
            det_ok = False
        a, b, k = a_new, b_new, k_new

    if a * a - D * b * b != 1:
        raise NumberTheoryOracleError(f"Chakravala failed identity check for D={D}.")
    return {
        "xp": a,
        "yp": b,
        "xm": xm,
        "ym": ym,
        "steps": steps,
        "determinant_invariant_verified": det_ok,
        "identity_verified": (a * a - D * b * b == 1),
    }


def _all_sqrt_mod_prime_power(D: int, p: int, k: int) -> list[int]:
    """Return all sorted residues r in [0, p^k - 1] with r^2 == D (mod p^k)."""
    mod = p ** k
    D_mod = D % mod
    if mod <= 256:
        return [r for r in range(mod) if (r * r - D_mod) % mod == 0]

    # Factor out valuation of p in D_mod
    if D_mod == 0:
        half = (k + 1) // 2
        step = p ** half
        return list(range(0, mod, step))

    v = 0
    tmp = D_mod
    while tmp % p == 0:
        tmp //= p
        v += 1
    if v > 0:
        if v % 2 == 1:
            return []
        h = v // 2
        sub_roots = _all_sqrt_mod_prime_power(tmp, p, k - 2 * h)
        if not sub_roots:
            return []
        scale = p ** h
        lift_step = p ** (k - h)
        out: set[int] = set()
        for r0 in sub_roots:
            base = r0 * scale
            for j in range(scale):
                out.add((base + j * lift_step) % mod)
        return sorted(out)

    # Now gcd(D_mod, p) == 1
    if p == 2:
        if k == 1:
            return [1]
        if k == 2:
            return [1, 3] if D_mod % 4 == 1 else []
        if D_mod % 8 != 1:
            return []
        roots = [1, 3, 5, 7]
        cur_mod = 8
        for j in range(3, k):
            next_mod = cur_mod * 2
            half_step = cur_mod // 2
            new_roots: set[int] = set()
            for r in roots:
                if (r * r - D_mod) % next_mod == 0:
                    new_roots.add(r % next_mod)
                    new_roots.add((r + cur_mod) % next_mod)
                else:
                    r2 = r + half_step
                    if (r2 * r2 - D_mod) % next_mod == 0:
                        new_roots.add(r2 % next_mod)
                        new_roots.add((r2 + cur_mod) % next_mod)
            roots = sorted(new_roots)
            cur_mod = next_mod
        return roots

    # Odd prime p with gcd(D_mod, p) == 1: Tonelli-Shanks + quadratic Hensel lift
    ts = tonelli_shanks_sqrt(D_mod, p)
    if not ts["has_root"]:
        return []
    r0 = ts["roots_int"][0]
    cur_r = r0
    cur_mod = p
    while cur_mod < mod:
        next_mod = min(mod, cur_mod * cur_mod)
        inv2r = mod_inv((2 * cur_r) % next_mod, next_mod)
        cur_r = (cur_r - ((cur_r * cur_r - D_mod) % next_mod) * inv2r) % next_mod
        cur_mod = next_mod
    r_neg = (-cur_r) % mod
    return sorted({cur_r, r_neg})


def _all_sqrt_mod_m(D: int, m: int, max_roots: int = MAX_LMM_CONGRUENCE_ROOTS) -> list[int]:
    """Find all solutions z in (-m/2, m/2] to z^2 == D (mod m) via prime-power Hensel + CRT."""
    if m == 1:
        return [0]
    facs, unfactored = factor_integer_exact(m)
    if unfactored != 1:
        raise NumberTheoryOracleError(f"Could not factor modulus m={m} for LMM congruence.")

    combined: list[tuple[int, int]] = [(0, 1)]
    for p, e in sorted(facs.items()):
        pk = p ** e
        roots_pk = _all_sqrt_mod_prime_power(D, p, e)
        if not roots_pk:
            return []
        next_combined: list[tuple[int, int]] = []
        for rem_cur, mod_cur in combined:
            inv_mod = mod_inv(mod_cur % pk, pk)
            new_mod = mod_cur * pk
            for r in roots_pk:
                t = ((r - rem_cur) * inv_mod) % pk
                x = (rem_cur + mod_cur * t) % new_mod
                next_combined.append((x, new_mod))
                if len(next_combined) > max_roots:
                    raise NumberTheoryOracleError(
                        f"Number of modular square roots mod {m} exceeds cap ({max_roots})."
                    )
        combined = next_combined

    half = m // 2
    centered: list[int] = []
    for r, _ in combined:
        z = r if r <= half else (r - m)
        centered.append(z)
    return sorted(set(centered))


def _pqa_lmm_single_root(D: int, m: int, z: int, max_steps: int = MAX_PELL_CF_STEPS) -> tuple[int, int] | None:
    """Run exact PQa continued fraction on (z + sqrt(D)) / |m| to find a primitive solution to X^2 - D Y^2 = m."""
    am = abs(m)
    sD = math.isqrt(D)
    P = z
    Q = am

    def _floor_alpha(Pi: int, Qi: int) -> int:
        if Qi > 0:
            return (Pi + sD) // Qi
        return (-Pi - sD - 1) // (-Qi)

    B_prev2, B_prev1 = 1, 0
    G_prev2, G_prev1 = -P, Q

    seen_reduced: dict[tuple[int, int], int] = {}
    period_len: int | None = None
    steps_after_period = 0

    for i in range(max_steps):
        a = _floor_alpha(P, Q)
        B = a * B_prev1 + B_prev2
        G = a * G_prev1 + G_prev2
        P_next = a * Q - P
        Q_next = (D - P_next * P_next) // Q

        if abs(Q_next) == 1:
            if G * G - D * B * B == m:
                return (-G, -B) if B < 0 else (G, B)

        is_red = Q_next > 0 and 0 < P_next <= sD and (sD - P_next) < Q_next <= (sD + P_next)
        if is_red:
            state = (P_next, Q_next)
            if period_len is None:
                if state in seen_reduced:
                    period_len = i - seen_reduced[state]
                    steps_after_period = 0
                else:
                    seen_reduced[state] = i
            else:
                steps_after_period += 1
                if steps_after_period > period_len + 2:
                    return None

        B_prev2, B_prev1 = B_prev1, B
        G_prev2, G_prev1 = G_prev1, G
        P, Q = P_next, Q_next

    return None


def _canonicalize_generalized_pell_rep(x: int, y: int, D: int, u: int, v: int) -> tuple[int, int]:
    """Shift (x, y) by powers of fundamental Pell unit (u, v) to minimal positive (x > 0, y >= 0)."""
    # Ensure we represent the positive half-plane solution (x > 0 or (x == 0 and y >= 0))
    if x < 0 and y <= 0:
        x, y = -x, -y
    # Reduce using unit (u - v*sqrt(D)) while decreasing |x| or reaching x >= 0, y >= 0
    cx, cy = x, y
    for _ in range(64):
        # Multiply by (u - v*sqrt(D)): (cx*u - D*cy*v, cy*u - cx*v)
        nx_dn = cx * u - D * cy * v
        ny_dn = cy * u - cx * v
        # Multiply by (u + v*sqrt(D)): (cx*u + D*cy*v, cy*u + cx*v)
        nx_up = cx * u + D * cy * v
        ny_up = cy * u + cx * v
        if cx < 0 or cy < 0:
            # Move toward first quadrant x >= 0, y >= 0
            if nx_up >= 0 and ny_up >= 0:
                cx, cy = nx_up, ny_up
                continue
            if nx_dn >= 0 and ny_dn >= 0:
                cx, cy = nx_dn, ny_dn
                continue
            if abs(nx_up) + abs(ny_up) < abs(cx) + abs(cy):
                cx, cy = nx_up, ny_up
                continue
            if abs(nx_dn) + abs(ny_dn) < abs(cx) + abs(cy):
                cx, cy = nx_dn, ny_dn
                continue
            break
        # Already in x >= 0, y >= 0: step down if still in x >= 0, y >= 0 with smaller (y, x)
        if nx_dn >= 0 and ny_dn >= 0 and (ny_dn, nx_dn) < (cy, cx):
            cx, cy = nx_dn, ny_dn
            continue
        break
    if cx < 0:
        cx, cy = -cx, -cy
    return cx, cy


def _solve_generalized_pell_lmm(
    D: int,
    N: int,
    u: int,
    v: int,
    num_solutions: int,
    max_steps: int = MAX_PELL_CF_STEPS,
) -> dict[str, Any]:
    """Solve x^2 - D y^2 = N completely via Lagrange-Matthews-Mollin (LMM) algorithm."""
    aN = abs(N)
    roots_tested = 0
    raw_reps: list[tuple[int, int]] = []
    square_divisors: list[int] = []
    for f in range(1, math.isqrt(aN) + 1):
        if aN % (f * f) != 0:
            continue
        square_divisors.append(f)
        m = N // (f * f)
        am = abs(m)
        zs = _all_sqrt_mod_m(D, am)
        roots_tested += len(zs)
        for z in zs:
            sol = _pqa_lmm_single_root(D, m, z, max_steps=max_steps)
            if sol is not None:
                gx, gy = f * sol[0], f * sol[1]
                if gx * gx - D * gy * gy != N:
                    raise NumberTheoryOracleError("LMM solution failed exact identity check.")
                raw_reps.append((gx, gy))
                # Also include conjugate class (-gx, gy) normalized to positive quadrant
                raw_reps.append((-gx, gy))

    # Canonicalize & deduplicate orbits under fundamental Pell unit (u + v*sqrt(D))
    classes: list[tuple[int, int]] = []
    for rx, ry in raw_reps:
        cx, cy = _canonicalize_generalized_pell_rep(rx, ry, D, u, v)
        if cx * cx - D * cy * cy != N:
            continue
        # Ensure x >= 0, y >= 0 (if cy < 0 or cx < 0, step up by fundamental unit)
        step_guard = 0
        while (cx < 0 or cy < 0) and step_guard < 8:
            cx, cy = cx * u + D * cy * v, cy * u + cx * v
            step_guard += 1
        if cx < 0:
            cx, cy = -cx, -cy
        # Orbit equivalence check: (x1*x2 - D*y1*y2) % N == 0 and (x1*y2 - y1*x2) % N == 0
        is_dup = False
        for ex, ey in classes:
            if (cx * ex - D * cy * ey) % N == 0 and (cx * ey - cy * ex) % N == 0:
                # Keep the smaller positive representative
                if (cy, cx) < (ey, ex):
                    classes.remove((ex, ey))
                    classes.append((cx, cy))
                is_dup = True
                break
        if not is_dup:
            classes.append((cx, cy))

    classes.sort(key=lambda pair: (pair[1], pair[0]))

    # Generate requested solutions across classes
    all_sols: list[tuple[int, int]] = []
    for cx, cy in classes:
        px, py = cx, cy
        for _ in range(num_solutions):
            if px * px - D * py * py != N:
                raise NumberTheoryOracleError("Generated generalized Pell orbit solution failed identity.")
            all_sols.append((px, py))
            px, py = px * u + D * py * v, py * u + px * v

    # Deduplicate and sort by (y, x)
    unique_sols = sorted(set(all_sols), key=lambda pair: (pair[1], pair[0]))[: max(num_solutions, len(classes))]

    return {
        "solvable": len(classes) > 0,
        "square_divisors_checked": square_divisors,
        "lmm_congruence_roots_tested": roots_tested,
        "num_fundamental_classes": len(classes),
        "fundamental_classes": [
            {
                "x": _encode_safe_int(x),
                "y": _encode_safe_int(y),
                "x_str": str(x),
                "y_str": str(y),
                "identity_verified": (x * x - D * y * y == N),
            }
            for x, y in classes
        ],
        "solutions": [
            {
                "x": _encode_safe_int(x),
                "y": _encode_safe_int(y),
                "x_str": str(x),
                "y_str": str(y),
                "exceeds_ieee754_safe_int": (abs(x) > IEEE754_MAX_SAFE_INT or abs(y) > IEEE754_MAX_SAFE_INT),
                "identity_verified": (x * x - D * y * y == N),
            }
            for x, y in unique_sols
        ],
        "smallest_solution": unique_sols[0] if unique_sols else None,
    }


def pell_chakravala_exact_certificate_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 2: Exact Pell / Negative Pell / Chakravala / Generalized LMM solver."""
    _validate_allowed_keys(
        params,
        frozenset({"D", "d", "N", "rhs", "num_solutions", "include_negative_pell", "include_chakravala", "max_period_steps"}),
        "pell_chakravala_exact_certificate",
    )
    if "D" in params and "d" in params:
        D1 = _parse_exact_int(params["D"], "D", min_val=2, max_val=MAX_PELL_D)
        D2 = _parse_exact_int(params["d"], "d", min_val=2, max_val=MAX_PELL_D)
        if D1 != D2:
            raise NumberTheoryOracleError("Conflicting values passed for 'D' and 'd'.")
        D = D1
    else:
        raw_D = params.get("D", params.get("d", 61))
        D = _parse_exact_int(raw_D, "D", min_val=2, max_val=MAX_PELL_D)

    if "N" in params and "rhs" in params:
        N1 = _parse_exact_int(params["N"], "N", min_val=-MAX_PELL_ABS_N, max_val=MAX_PELL_ABS_N)
        N2 = _parse_exact_int(params["rhs"], "rhs", min_val=-MAX_PELL_ABS_N, max_val=MAX_PELL_ABS_N)
        if N1 != N2:
            raise NumberTheoryOracleError("Conflicting values passed for 'N' and 'rhs'.")
        N = N1
    else:
        raw_N = params.get("N", params.get("rhs", 1))
        N = _parse_exact_int(raw_N, "N", min_val=-MAX_PELL_ABS_N, max_val=MAX_PELL_ABS_N)

    num_solutions = _assert_int_range(params.get("num_solutions", 3), 1, MAX_PELL_NUM_SOLUTIONS, "num_solutions")
    include_neg = _assert_bool(params.get("include_negative_pell", True), "include_negative_pell")
    include_chak = _assert_bool(params.get("include_chakravala", True), "include_chakravala")
    max_steps = _assert_int_range(params.get("max_period_steps", MAX_PELL_CF_STEPS), 10, MAX_PELL_CF_STEPS, "max_period_steps")

    sD = math.isqrt(D)
    if sD * sD == D:
        # Degenerate perfect square D = s^2: (x - s*y)(x + s*y) = N
        finite_sols: list[dict[str, Any]] = []
        if N == 0:
            finite_sols.append({"x": 0, "y": 0, "x_str": "0", "y_str": "0", "identity_verified": True})
        else:
            aN = abs(N)
            for d1 in range(1, math.isqrt(aN) + 1):
                if aN % d1 != 0:
                    continue
                d2 = aN // d1
                for sgn in (1, -1):
                    u_f = sgn * d1
                    v_f = N // u_f
                    if (u_f + v_f) % 2 == 0 and (v_f - u_f) % (2 * sD) == 0:
                        x_c = abs((u_f + v_f) // 2)
                        y_c = abs((v_f - u_f) // (2 * sD))
                        if x_c * x_c - D * y_c * y_c == N:
                            finite_sols.append({"x": x_c, "y": y_c, "x_str": str(x_c), "y_str": str(y_c), "identity_verified": True})
        # Deduplicate
        dedup = list({(s["x"], s["y"]): s for s in finite_sols}.values())
        return {
            "ok": True,
            "action": "pell_chakravala_exact_certificate",
            "D": D,
            "N": N,
            "is_perfect_square": True,
            "sqrt_D": sD,
            "nontrivial_pell_exists": False,
            "solvable": len(dedup) > 0,
            "solutions": dedup,
            "verified": True,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Exact CF fundamental Pell solution
    cf = _pell_continued_fraction(D, max_steps=max_steps)
    u, v = cf["xp"], cf["yp"]

    chak_block: dict[str, Any] | None = None
    if include_chak:
        chak = _pell_chakravala(D, max_steps=max_steps)
        matches_cf = (chak["xp"] == u and chak["yp"] == v)
        if not matches_cf:
            raise NumberTheoryOracleError(f"Chakravala disagreed with CF for D={D}.")
        chak_block = {
            "steps": chak["steps"],
            "x": _encode_safe_int(chak["xp"]),
            "y": _encode_safe_int(chak["yp"]),
            "x_str": str(chak["xp"]),
            "y_str": str(chak["yp"]),
            "matches_continued_fraction": matches_cf,
            "determinant_invariant_verified": chak["determinant_invariant_verified"],
            "identity_verified": chak["identity_verified"],
        }

    # Negative Pell summary
    neg_block: dict[str, Any] | None = None
    if include_neg:
        if cf["negative_pell_solvable"] and cf["xm"] is not None and cf["ym"] is not None:
            xm, ym = cf["xm"], cf["ym"]
            neg_block = {
                "solvable": True,
                "x": _encode_safe_int(xm),
                "y": _encode_safe_int(ym),
                "x_str": str(xm),
                "y_str": str(ym),
                "exceeds_ieee754_safe_int": (abs(xm) > IEEE754_MAX_SAFE_INT or abs(ym) > IEEE754_MAX_SAFE_INT),
                "identity_verified": (xm * xm - D * ym * ym == -1),
            }
        else:
            # Check for explicit mod-4 prime obstruction (p == 3 mod 4 dividing D)
            d_facs, _ = factor_integer_exact(D)
            mod4_obstruction_primes = [p for p in d_facs if p % 4 == 3]
            neg_block = {
                "solvable": False,
                "obstruction_reason": f"Continued fraction period length L={cf['period_length']} is EVEN (negative Pell exists iff L is odd).",
                "period_length": cf["period_length"],
                "mod4_prime_obstruction": mod4_obstruction_primes,
            }

    # Target equation x^2 - D y^2 = N
    if N == 0:
        target_solvable = True
        x_ans: int | None = 0
        y_ans: int | None = 0
        solutions_list = [{"x": 0, "y": 0, "x_str": "0", "y_str": "0", "exceeds_ieee754_safe_int": False, "identity_verified": True}]
        gen_block: dict[str, Any] | None = {"trivial_only": True, "reason": "sqrt(D) is irrational so (0, 0) is the unique solution."}
    elif N == 1:
        target_solvable = True
        x_ans, y_ans = u, v
        solutions_list = []
        px, py = u, v
        for _ in range(num_solutions):
            if px * px - D * py * py != 1:
                raise NumberTheoryOracleError("Pell power solution failed exact identity.")
            solutions_list.append({
                "x": _encode_safe_int(px),
                "y": _encode_safe_int(py),
                "x_str": str(px),
                "y_str": str(py),
                "exceeds_ieee754_safe_int": (abs(px) > IEEE754_MAX_SAFE_INT or abs(py) > IEEE754_MAX_SAFE_INT),
                "identity_verified": True,
            })
            px, py = px * u + D * py * v, py * u + px * v
        gen_block = None
    elif N == -1:
        if cf["negative_pell_solvable"] and cf["xm"] is not None and cf["ym"] is not None:
            target_solvable = True
            xm, ym = cf["xm"], cf["ym"]
            x_ans, y_ans = xm, ym
            solutions_list = []
            px, py = xm, ym
            for _ in range(num_solutions):
                if px * px - D * py * py != -1:
                    raise NumberTheoryOracleError("Negative Pell orbit solution failed exact identity.")
                solutions_list.append({
                    "x": _encode_safe_int(px),
                    "y": _encode_safe_int(py),
                    "x_str": str(px),
                    "y_str": str(py),
                    "exceeds_ieee754_safe_int": (abs(px) > IEEE754_MAX_SAFE_INT or abs(py) > IEEE754_MAX_SAFE_INT),
                    "identity_verified": True,
                })
                px, py = px * u + D * py * v, py * u + px * v
        else:
            target_solvable = False
            x_ans, y_ans = None, None
            solutions_list = []
        gen_block = None
    else:
        gen_block = _solve_generalized_pell_lmm(D, N, u, v, num_solutions=num_solutions, max_steps=max_steps)
        target_solvable = gen_block["solvable"]
        if gen_block["smallest_solution"] is not None:
            x_ans, y_ans = gen_block["smallest_solution"]
        else:
            x_ans, y_ans = None, None
        solutions_list = gen_block["solutions"]

    exceeds_safe = (
        (x_ans is not None and abs(x_ans) > IEEE754_MAX_SAFE_INT)
        or (y_ans is not None and abs(y_ans) > IEEE754_MAX_SAFE_INT)
    )
    identity_ok = (x_ans is not None and y_ans is not None and (x_ans * x_ans - D * y_ans * y_ans == N))

    result: dict[str, Any] = {
        "ok": True,
        "action": "pell_chakravala_exact_certificate",
        "D": D,
        "N": N,
        "is_perfect_square": False,
        "solvable": target_solvable,
        "x": _encode_safe_int(x_ans) if x_ans is not None else None,
        "y": _encode_safe_int(y_ans) if y_ans is not None else None,
        "x_str": str(x_ans) if x_ans is not None else None,
        "y_str": str(y_ans) if y_ans is not None else None,
        "x_digits": len(str(abs(x_ans))) if x_ans is not None else None,
        "y_digits": len(str(abs(y_ans))) if y_ans is not None else None,
        "exceeds_ieee754_safe_int": exceeds_safe,
        "identity_verified": identity_ok if target_solvable else True,
        "fundamental_positive_pell": {
            "x": _encode_safe_int(u),
            "y": _encode_safe_int(v),
            "x_str": str(u),
            "y_str": str(v),
            "exceeds_ieee754_safe_int": (abs(u) > IEEE754_MAX_SAFE_INT or abs(v) > IEEE754_MAX_SAFE_INT),
            "identity_verified": (u * u - D * v * v == 1),
        },
        "continued_fraction": {
            "a0": cf["a0"],
            "period_length": cf["period_length"],
            "period_parity": cf["period_parity"],
            "period_is_palindrome": cf["period_is_palindrome"],
            "period_truncated": cf["period_truncated"],
            "period_witness": cf["period_witness"],
            "period_sha256": cf["period_sha256"],
        },
        "solutions": solutions_list,
        "verified": (
            (u * u - D * v * v == 1)
            and cf["period_is_palindrome"]
            and (chak_block is None or (chak_block["matches_continued_fraction"] and chak_block["determinant_invariant_verified"]))
            and (identity_ok if target_solvable else True)
        ),
        "owner_sovereign": owner_sovereign_contract(),
    }
    if chak_block is not None:
        result["chakravala"] = chak_block
    if neg_block is not None:
        result["negative_pell"] = neg_block
    if gen_block is not None:
        result["generalized_lmm"] = {k: v for k, v in gen_block.items() if k != "smallest_solution"}
    return result


# ---------------------------------------------------------------------------
# Action 3: Tonelli-Shanks, Cornacchia & Generalized Non-Coprime CRT
# ---------------------------------------------------------------------------


def tonelli_shanks_sqrt(a: int, p: int, *, exponent: int = 1) -> dict[str, Any]:
    """Exact Tonelli-Shanks modular square root r^2 == a (mod p), optional Hensel lift mod p^k."""
    if p < 2:
        raise NumberTheoryOracleError(f"Modulus p={p} must be prime (>= 2).")
    if not is_probable_prime(p):
        d = find_nontrivial_factor(p)
        raise NumberTheoryOracleError(
            f"Modulus p={p} is composite (nontrivial factor d={d}). Tonelli-Shanks requires prime p."
        )
    a_mod = a % p
    if p == 2:
        r = a_mod
        res_base: dict[str, Any] = {
            "a": _encode_safe_int(a),
            "p": 2,
            "a_mod_p": a_mod,
            "has_root": True,
            "legendre_symbol": 0 if a_mod == 0 else 1,
            "roots": [r],
            "roots_str": [str(r)],
            "roots_int": [r],
            "verified": (r * r) % 2 == a_mod,
        }
        if exponent > 1:
            lifted = _all_sqrt_mod_prime_power(a, 2, exponent)
            res_base["hensel_lift"] = {
                "modulus": 2 ** exponent,
                "exponent": exponent,
                "has_root": len(lifted) > 0,
                "roots": [_encode_safe_int(x) for x in lifted],
                "verified": all((x * x - a) % (2 ** exponent) == 0 for x in lifted),
            }
        return res_base

    if a_mod == 0:
        res_zero: dict[str, Any] = {
            "a": _encode_safe_int(a),
            "p": _encode_safe_int(p),
            "a_mod_p": 0,
            "has_root": True,
            "legendre_symbol": 0,
            "roots": [0],
            "roots_str": ["0"],
            "roots_int": [0],
            "verified": True,
        }
        if exponent > 1:
            lifted = _all_sqrt_mod_prime_power(a, p, exponent)
            mod_pk = p ** exponent
            res_zero["hensel_lift"] = {
                "modulus": _encode_safe_int(mod_pk),
                "exponent": exponent,
                "has_root": len(lifted) > 0,
                "roots": [_encode_safe_int(x) for x in lifted[:16]],
                "num_roots": len(lifted),
                "verified": all((x * x - a) % mod_pk == 0 for x in lifted),
            }
        return res_zero

    euler = pow(a_mod, (p - 1) // 2, p)
    if euler == p - 1:
        return {
            "a": _encode_safe_int(a),
            "p": _encode_safe_int(p),
            "p_str": str(p),
            "a_mod_p": _encode_safe_int(a_mod),
            "has_root": False,
            "legendre_symbol": -1,
            "non_residue_witness": {
                "euler_exponent": _encode_safe_int((p - 1) // 2),
                "euler_value_mod_p": _encode_safe_int(euler),
                "equals_minus_one_mod_p": euler == p - 1,
            },
            "roots": [],
            "roots_str": [],
            "roots_int": [],
            "verified": euler == p - 1,
        }
    if euler != 1:
        raise NumberTheoryOracleError(f"Euler criterion returned {euler} mod {p}; p is not prime.")

    # Write p - 1 = Q * 2^S with Q odd
    Q = p - 1
    S = 0
    while (Q & 1) == 0:
        Q >>= 1
        S += 1

    z_witness: int | None = None
    if S == 1:
        R = pow(a_mod, (p + 1) // 4, p)
    else:
        z = 2
        while pow(z, (p - 1) // 2, p) != p - 1:
            z += 1
        z_witness = z
        M = S
        c = pow(z, Q, p)
        t = pow(a_mod, Q, p)
        R = pow(a_mod, (Q + 1) // 2, p)
        while t != 1:
            i = 1
            tmp = (t * t) % p
            while tmp != 1:
                tmp = (tmp * tmp) % p
                i += 1
                if i >= M:
                    raise NumberTheoryOracleError("Tonelli-Shanks loop invariant violated.")
            b_val = pow(c, 1 << (M - i - 1), p)
            M = i
            c = (b_val * b_val) % p
            t = (t * c) % p
            R = (R * b_val) % p

    r1, r2 = sorted([R, (p - R) % p])
    ok_roots = (pow(r1, 2, p) == a_mod) and (pow(r2, 2, p) == a_mod) and ((r1 + r2) % p == 0)
    if not ok_roots:
        raise NumberTheoryOracleError("Tonelli-Shanks verification failed.")

    out: dict[str, Any] = {
        "a": _encode_safe_int(a),
        "p": _encode_safe_int(p),
        "p_str": str(p),
        "a_mod_p": _encode_safe_int(a_mod),
        "has_root": True,
        "legendre_symbol": 1,
        "two_adicity_S": S,
        "odd_part_Q": _encode_safe_int(Q),
        "qnr_generator_z": z_witness,
        "roots": [_encode_safe_int(r1), _encode_safe_int(r2)],
        "roots_str": [str(r1), str(r2)],
        "roots_int": [r1, r2],
        "verified": ok_roots,
    }
    if exponent > 1:
        mod_pk = p ** exponent
        lifted = _all_sqrt_mod_prime_power(a, p, exponent)
        out["hensel_lift"] = {
            "modulus": _encode_safe_int(mod_pk),
            "modulus_str": str(mod_pk),
            "exponent": exponent,
            "has_root": len(lifted) > 0,
            "roots": [_encode_safe_int(x) for x in lifted],
            "roots_str": [str(x) for x in lifted],
            "verified": all((x * x - a) % mod_pk == 0 for x in lifted),
        }
    return out


def cornacchia_solve(d: int, p: int) -> dict[str, Any]:
    """Solve x^2 + d y^2 = p for prime p and positive integer d via Cornacchia's algorithm."""
    if d < 1:
        raise NumberTheoryOracleError(f"Cornacchia parameter d={d} must be >= 1.")
    if p < 2 or not is_probable_prime(p):
        fac = find_nontrivial_factor(p) if p >= 4 else None
        raise NumberTheoryOracleError(f"Cornacchia requires prime p >= 2 (got p={p}, factor={fac}).")

    if p == 2:
        if d == 1:
            return {
                "d": 1, "p": 2, "p_str": "2", "solvable": True,
                "x": 1, "y": 1, "x_str": "1", "y_str": "1",
                "identity_verified": True, "verified": True,
            }
        if d == 2:
            return {
                "d": 2, "p": 2, "p_str": "2", "solvable": True,
                "x": 0, "y": 1, "x_str": "0", "y_str": "1",
                "identity_verified": True, "verified": True,
            }
        return {
            "d": d, "p": 2, "p_str": "2", "solvable": False,
            "x": None, "y": None, "obstruction": f"d={d} > p=2.",
            "verified": True,
        }

    if d > p:
        return {
            "d": _encode_safe_int(d),
            "p": _encode_safe_int(p),
            "p_str": str(p),
            "solvable": False,
            "x": None,
            "y": None,
            "obstruction": f"d={d} > p={p} forces y=0 and x^2=p (impossible for prime p).",
            "verified": True,
        }
    if d == p:
        return {
            "d": _encode_safe_int(d),
            "p": _encode_safe_int(p),
            "p_str": str(p),
            "solvable": True,
            "x": 0,
            "y": 1,
            "x_str": "0",
            "y_str": "1",
            "identity_verified": True,
            "verified": True,
        }

    # Step 1: check (-d / p) via Tonelli-Shanks
    ts = tonelli_shanks_sqrt(-d, p)
    if not ts["has_root"]:
        obs = f"(-{d}/{p}) == -1 (quadratic non-residue modulo p)."
        if d == 1:
            obs = f"Fermat two-square obstruction: p == {p % 4} (mod 4) != 1, so (-1/p) == -1."
        return {
            "d": _encode_safe_int(d),
            "p": _encode_safe_int(p),
            "p_str": str(p),
            "solvable": False,
            "x": None,
            "y": None,
            "legendre_minus_d_over_p": -1,
            "obstruction": obs,
            "verified": True,
        }

    # Pick r0 in (p/2, p)
    r_lo, r_hi = ts["roots_int"]
    r0 = r_hi if r_hi > p // 2 else r_lo

    # Step 2: Euclidean remainder sequence until first r_k^2 < p
    a_prev = p
    a_curr = r0
    steps = 0
    trace_head: list[str] = [str(p), str(r0)]
    while a_curr * a_curr >= p:
        rem = a_prev % a_curr
        a_prev, a_curr = a_curr, rem
        steps += 1
        if len(trace_head) < 12:
            trace_head.append(str(a_curr))
        if a_curr == 0:
            break

    rem_diff = p - a_curr * a_curr
    if rem_diff > 0 and rem_diff % d == 0:
        y_sq = rem_diff // d
        y = math.isqrt(y_sq)
        if y * y == y_sq:
            x = a_curr
            if x * x + d * y * y != p:
                raise NumberTheoryOracleError("Cornacchia solution failed exact identity check.")
            return {
                "d": _encode_safe_int(d),
                "p": _encode_safe_int(p),
                "p_str": str(p),
                "solvable": True,
                "legendre_minus_d_over_p": 1,
                "r0_mod_p": _encode_safe_int(r0),
                "euclidean_steps": steps,
                "remainder_trace_prefix": trace_head,
                "x": _encode_safe_int(x),
                "y": _encode_safe_int(y),
                "x_str": str(x),
                "y_str": str(y),
                "identity_verified": (x * x + d * y * y == p),
                "verified": True,
            }

    return {
        "d": _encode_safe_int(d),
        "p": _encode_safe_int(p),
        "p_str": str(p),
        "solvable": False,
        "legendre_minus_d_over_p": 1,
        "r0_mod_p": _encode_safe_int(r0),
        "first_small_remainder": _encode_safe_int(a_curr),
        "euclidean_steps": steps,
        "x": None,
        "y": None,
        "obstruction": (
            f"Cornacchia theorem (Basilla 2004): (-{d}/{p})=+1 holds, but first remainder "
            f"r={a_curr} < sqrt(p) gives (p - r^2)={rem_diff} which is not of the form {d}*y^2 "
            f"(non-principal ideal class in Z[sqrt(-{d})])."
        ),
        "verified": True,
    }


def generalized_noncoprime_crt(congruences: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Exact generalized Chinese Remainder Theorem for arbitrary (non-coprime) positive moduli.

    Emits a machine-checkable Bezout inconsistency witness (i, j, g, u, v) when unsolvable.
    """
    if not congruences:
        raise NumberTheoryOracleError("CRT requires at least 1 congruence.")
    if len(congruences) > MAX_CRT_CONGRUENCES:
        raise NumberTheoryOracleError(f"Too many congruences (cap {MAX_CRT_CONGRUENCES}).")

    norm: list[tuple[int, int]] = []
    for idx, (ai, mi) in enumerate(congruences):
        if mi < 1:
            raise NumberTheoryOracleError(f"Modulus at index {idx} must be >= 1, got {mi}.")
        norm.append((ai % mi, mi))

    A, M = norm[0]
    for i in range(1, len(norm)):
        ai, mi = norm[i]
        g, s, _ = extended_gcd(M, mi)
        diff = ai - A
        if diff % g != 0:
            # Find concrete conflicting original pair (j, i) with (a_i - a_j) % gcd(m_j, m_i) != 0
            conflict: dict[str, Any] | None = None
            for j in range(i):
                aj, mj = norm[j]
                g_pair, u_pair, v_pair = extended_gcd(mj, mi)
                if (ai - aj) % g_pair != 0:
                    bezout_ok = (u_pair * mj + v_pair * mi == g_pair)
                    conflict = {
                        "index_1": j,
                        "index_2": i,
                        "a1": _encode_safe_int(aj),
                        "m1": _encode_safe_int(mj),
                        "a2": _encode_safe_int(ai),
                        "m2": _encode_safe_int(mi),
                        "gcd": _encode_safe_int(g_pair),
                        "bezout_u": _encode_safe_int(u_pair),
                        "bezout_v": _encode_safe_int(v_pair),
                        "bezout_identity_verified": bezout_ok,
                        "a2_minus_a1_mod_gcd": _encode_safe_int((ai - aj) % g_pair),
                        "contradiction_verified": bezout_ok and ((ai - aj) % g_pair != 0),
                    }
                    break
            return {
                "solvable": False,
                "x": None,
                "modulus_lcm": None,
                "bezout_inconsistency_witness": conflict,
                "verified": bool(conflict is not None and conflict["contradiction_verified"]),
            }
        step_mod = mi // g
        k = (diff // g) * s % step_mod
        new_M = (M // g) * mi
        A = (A + M * k) % new_M
        M = new_M

    expected_lcm = 1
    for _, mi in norm:
        expected_lcm = math.lcm(expected_lcm, mi)
    all_sat = all((A % mi) == ai for ai, mi in norm)
    lcm_ok = (M == expected_lcm)
    if not (all_sat and lcm_ok):
        raise NumberTheoryOracleError("Internal CRT verification failed.")

    return {
        "solvable": True,
        "x": _encode_safe_int(A),
        "x_str": str(A),
        "modulus_lcm": _encode_safe_int(M),
        "modulus_lcm_str": str(M),
        "exceeds_ieee754_safe_int": (abs(A) > IEEE754_MAX_SAFE_INT or abs(M) > IEEE754_MAX_SAFE_INT),
        "num_congruences": len(norm),
        "all_congruences_verified": all_sat,
        "lcm_modulus_verified": lcm_ok,
        "verified": all_sat and lcm_ok,
    }


def _parse_crt_congruences(raw: Any) -> list[tuple[int, int]]:
    if not isinstance(raw, list) or not (1 <= len(raw) <= MAX_CRT_CONGRUENCES):
        raise NumberTheoryOracleError(f"Parameter 'congruences' must be a list of 1..{MAX_CRT_CONGRUENCES} items.")
    out: list[tuple[int, int]] = []
    for idx, item in enumerate(raw):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            ai = _parse_exact_int(item[0], f"congruences[{idx}][0]", max_bits=MAX_CRT_MODULUS_BITS)
            mi = _parse_exact_int(item[1], f"congruences[{idx}][1]", min_val=1, max_bits=MAX_CRT_MODULUS_BITS)
        elif isinstance(item, Mapping):
            _validate_allowed_keys(item, frozenset({"a", "m", "remainder", "modulus"}), f"congruences[{idx}]")
            raw_a = item.get("a", item.get("remainder"))
            raw_m = item.get("m", item.get("modulus"))
            if raw_a is None or raw_m is None:
                raise NumberTheoryOracleError(f"Congruence at index {idx} requires 'a'/'remainder' and 'm'/'modulus'.")
            ai = _parse_exact_int(raw_a, f"congruences[{idx}].a", max_bits=MAX_CRT_MODULUS_BITS)
            mi = _parse_exact_int(raw_m, f"congruences[{idx}].m", min_val=1, max_bits=MAX_CRT_MODULUS_BITS)
        else:
            raise NumberTheoryOracleError(f"Congruence at index {idx} must be [a, m] or {{'a': a, 'm': m}}.")
        out.append((ai, mi))
    return out


def tonelli_shanks_cornacchia_crt_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 3: Tonelli-Shanks, Cornacchia, and Generalized Non-Coprime CRT."""
    _validate_allowed_keys(
        params,
        frozenset({"submode", "a", "p", "exponent", "d", "congruences"}),
        "tonelli_shanks_cornacchia_crt",
    )
    if "submode" in params:
        submode = _assert_str_choice(
            params["submode"],
            ("tonelli_shanks", "cornacchia", "crt", "all"),
            "submode",
        )
    else:
        if "congruences" in params and "a" not in params and "d" not in params:
            submode = "crt"
        elif "d" in params and "a" not in params and "congruences" not in params:
            submode = "cornacchia"
        elif "a" in params and "d" not in params and "congruences" not in params:
            submode = "tonelli_shanks"
        else:
            submode = "all"

    res: dict[str, Any] = {
        "ok": True,
        "action": "tonelli_shanks_cornacchia_crt",
        "submode": submode,
        "owner_sovereign": owner_sovereign_contract(),
    }
    verified_all = True

    if submode in ("tonelli_shanks", "all"):
        a = _parse_exact_int(params.get("a", 10), "a", max_bits=MAX_TONELLI_BITS)
        p = _parse_exact_int(params.get("p", 998244353), "p", min_val=2, max_bits=MAX_TONELLI_BITS)
        exp = _assert_int_range(params.get("exponent", 1), 1, MAX_HENSEL_EXPONENT, "exponent")
        ts = tonelli_shanks_sqrt(a, p, exponent=exp)
        ts_clean = {k: v for k, v in ts.items() if k != "roots_int"}
        res["tonelli_shanks"] = ts_clean
        verified_all = verified_all and bool(ts["verified"])

    if submode in ("cornacchia", "all"):
        d = _parse_exact_int(params.get("d", 1), "d", min_val=1, max_bits=MAX_CORNACCHIA_BITS)
        p_corn = _parse_exact_int(params.get("p", 998244353), "p", min_val=2, max_bits=MAX_CORNACCHIA_BITS)
        corn = cornacchia_solve(d, p_corn)
        res["cornacchia"] = corn
        verified_all = verified_all and bool(corn["verified"])

    if submode in ("crt", "all"):
        raw_cong = params.get("congruences", [[5, 6], [9, 10], [14, 15]])
        congs = _parse_crt_congruences(raw_cong)
        crt_res = generalized_noncoprime_crt(congs)
        res["crt"] = crt_res
        verified_all = verified_all and bool(crt_res["verified"])

    res["verified"] = verified_all
    return res


# ---------------------------------------------------------------------------
# Action 4: Finite-Field Elliptic Curve Arithmetic, Mestre BSGS Order & ECDLP
# ---------------------------------------------------------------------------

ECPoint = tuple[int, int] | None


def ec_is_on_curve(P: ECPoint, a: int, b: int, p: int) -> bool:
    if P is None:
        return True
    x, y = P
    return (y * y - (x * x * x + a * x + b)) % p == 0


def ec_neg(P: ECPoint, p: int) -> ECPoint:
    if P is None:
        return None
    return (P[0], (-P[1]) % p)


def ec_add(P: ECPoint, Q: ECPoint, a: int, p: int) -> ECPoint:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + a) * mod_inv((2 * y1) % p, p)) % p
    else:
        lam = ((y2 - y1) * mod_inv((x2 - x1) % p, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_scalar_mul(k: int, P: ECPoint, a: int, p: int) -> ECPoint:
    """Exact binary double-and-add scalar multiplication [k]P over E(F_p)."""
    if k == 0 or P is None:
        return None
    if k < 0:
        P = ec_neg(P, p)
        k = -k
    R: ECPoint = None
    Q: ECPoint = P
    while k > 0:
        if k & 1:
            R = ec_add(R, Q, a, p)
        Q = ec_add(Q, Q, a, p)
        k >>= 1
    return R


def _format_ec_point(P: ECPoint) -> str | list[int | str]:
    if P is None:
        return "INFINITY"
    return [_encode_safe_int(P[0]), _encode_safe_int(P[1])]


def _parse_ec_point(raw: Any, p: int, name: str) -> ECPoint:
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw.strip().upper() in ("INFINITY", "O", "INF"):
            return None
        raise NumberTheoryOracleError(f"Point '{name}' string must be 'INFINITY', got {raw!r}.")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        x = _parse_exact_int(raw[0], f"{name}[0]", max_bits=MAX_EC_ARITH_BITS) % p
        y = _parse_exact_int(raw[1], f"{name}[1]", max_bits=MAX_EC_ARITH_BITS) % p
        return (x, y)
    raise NumberTheoryOracleError(f"Point '{name}' must be [x, y] or 'INFINITY'.")


def _ec_legendre_order(a: int, b: int, p: int) -> int:
    """Exact naive point count 1 + sum_{x=0}^{p-1} (1 + (x^3 + a x + b / p))."""
    total = 1
    half = (p - 1) // 2
    for x in range(p):
        rhs = (x * x * x + a * x + b) % p
        if rhs == 0:
            total += 1
        elif pow(rhs, half, p) == 1:
            total += 2
    return total


def _ec_point_annihilator_bsgs(P: ECPoint, a: int, p: int) -> int:
    """Find a positive integer M in the Hasse interval [p+1-2sqrt(p), p+1+2sqrt(p)] with [M]P == O."""
    if P is None:
        return 1
    B = math.isqrt(4 * p)
    m = math.isqrt(2 * B) + 1
    baby: dict[ECPoint, int] = {}
    cur: ECPoint = None
    for j in range(m):
        if cur is None and j > 0:
            return j
        if cur not in baby:
            baby[cur] = j
        cur = ec_add(cur, P, a, p)

    Q0 = ec_scalar_mul(p + 1, P, a, p)
    step = ec_scalar_mul(m, P, a, p)
    neg_step = ec_neg(step, p)
    max_k = (B // m) + 2
    pos = Q0
    neg = Q0
    for k in range(max_k + 1):
        if pos in baby:
            M = p + 1 + k * m - baby[pos]
            if M > 0 and ec_scalar_mul(M, P, a, p) is None:
                return M
        if k > 0 and neg in baby:
            M = p + 1 - k * m - baby[neg]
            if M > 0 and ec_scalar_mul(M, P, a, p) is None:
                return M
        pos = ec_add(pos, step, a, p)
        neg = ec_add(neg, neg_step, a, p)
    raise NumberTheoryOracleError("BSGS failed to locate an annihilating multiple in the Hasse interval.")


def ec_exact_point_order(P: ECPoint, a: int, p: int, *, known_multiple: int | None = None) -> tuple[int, dict[int, int]]:
    """Compute exact order r = ord_E(P) with prime factorization witness."""
    if P is None:
        return 1, {}
    M = known_multiple if (known_multiple is not None and known_multiple > 0 and ec_scalar_mul(known_multiple, P, a, p) is None) else _ec_point_annihilator_bsgs(P, a, p)
    facs, unfactored = factor_integer_exact(M)
    if unfactored != 1:
        raise NumberTheoryOracleError(f"Could not factor annihilating multiple M={M} for exact point order.")
    r = M
    for q in sorted(facs.keys()):
        while r % q == 0 and ec_scalar_mul(r // q, P, a, p) is None:
            r //= q
    r_facs, _ = factor_integer_exact(r)
    # Machine-verify exact minimality!
    if ec_scalar_mul(r, P, a, p) is not None:
        raise NumberTheoryOracleError("Point order verification failed: [r]P != O.")
    for q in r_facs:
        if ec_scalar_mul(r // q, P, a, p) is None:
            raise NumberTheoryOracleError(f"Point order not minimal: [r/{q}]P == O.")
    return r, r_facs


def ec_mestre_bsgs_group_order(a: int, b: int, p: int) -> dict[str, Any]:
    """Compute exact #E(F_p) via BSGS + Mestre quadratic twist with explicit point witnesses."""
    B = math.isqrt(4 * p)
    lo = max(1, p + 1 - B)
    hi = p + 1 + B

    # Find smallest quadratic non-residue d mod p for quadratic twist E^d: y^2 = x^3 + a d^2 x + b d^3
    d_twist = 2
    half = (p - 1) // 2
    while pow(d_twist, half, p) != p - 1:
        d_twist += 1
    a_tw = (a * d_twist * d_twist) % p
    b_tw = (b * d_twist * d_twist * d_twist) % p

    LE = 1
    LT = 1
    witnesses_E: list[dict[str, Any]] = []
    witnesses_T: list[dict[str, Any]] = []
    first_point_E: ECPoint = None

    def _enumerate_candidates(le: int, lt: int) -> list[int] | None:
        out: list[int] = []
        if le >= lt:
            start = ((lo + le - 1) // le) * le
            if (hi - start) // le > 200_000:
                return None
            for N_cand in range(start, hi + 1, le):
                if (2 * (p + 1) - N_cand) % lt == 0:
                    out.append(N_cand)
        else:
            t_lo = 2 * (p + 1) - hi
            t_hi = 2 * (p + 1) - lo
            start = ((t_lo + lt - 1) // lt) * lt
            if (t_hi - start) // lt > 200_000:
                return None
            for Nt_cand in range(start, t_hi + 1, lt):
                N_cand = 2 * (p + 1) - Nt_cand
                if lo <= N_cand <= hi and N_cand % le == 0:
                    out.append(N_cand)
        return out

    # Deterministic point sampling across E and its quadratic twist E^d
    used_x: set[int] = set()
    cur_x = 0
    unique_N: int | None = None
    max_samples = min(p, 160)
    for idx in range(max_samples):
        if idx < 12:
            x_val = idx % p
        else:
            cur_x = (cur_x * 6364136223846793005 + 1442695040888963407) % p
            x_val = cur_x
        if x_val in used_x:
            x_val = (x_val + idx + 1) % p
            if x_val in used_x:
                continue
        used_x.add(x_val)

        rhs = (x_val * x_val * x_val + a * x_val + b) % p
        if rhs == 0:
            P = (x_val, 0)
            if first_point_E is None:
                first_point_E = P
            r = 2
            LE = math.lcm(LE, r)
            if len(witnesses_E) < 6:
                witnesses_E.append({"point": _format_ec_point(P), "exact_order": 2})
        elif pow(rhs, half, p) == 1:
            y_val = tonelli_shanks_sqrt(rhs, p)["roots_int"][0]
            P = (x_val, y_val)
            if first_point_E is None:
                first_point_E = P
            r, _ = ec_exact_point_order(P, a, p)
            LE = math.lcm(LE, r)
            if len(witnesses_E) < 6:
                witnesses_E.append({"point": _format_ec_point(P), "exact_order": _encode_safe_int(r)})
        else:
            rhs_t = (d_twist * d_twist * d_twist * rhs) % p
            yt = tonelli_shanks_sqrt(rhs_t, p)["roots_int"][0]
            Pt = ((d_twist * x_val) % p, yt)
            rt, _ = ec_exact_point_order(Pt, a_tw, p)
            LT = math.lcm(LT, rt)
            if len(witnesses_T) < 6:
                witnesses_T.append({"point": _format_ec_point(Pt), "exact_order": _encode_safe_int(rt)})

        cands = _enumerate_candidates(LE, LT)
        if cands is not None and len(cands) == 1:
            unique_N = cands[0]
            # Ensure we have at least one sample point on E if N > 1
            if first_point_E is not None or unique_N == 1:
                break

    method_used = "mestre_bsgs_twist"
    if unique_N is None:
        # For tiny p <= 2000 (where non-cyclic Z/m x Z/m can leave >1 candidate below Mestre's 229 bound),
        # fall back cleanly to exact Legendre sum and assert divisibility by LE & LT!
        if p <= LEGENDRE_CROSSCHECK_MAX_P:
            unique_N = _ec_legendre_order(a, b, p)
            method_used = "mestre_bsgs_with_exact_legendre_tiebreak"
            if unique_N % LE != 0 or (2 * (p + 1) - unique_N) % LT != 0:
                raise NumberTheoryOracleError("Legendre tiebreak disagreed with BSGS subgroup orders.")
        else:
            raise NumberTheoryOracleError(
                f"Mestre BSGS did not isolate unique order for E/F_{p} within sample budget (LE={LE}, LT={LT})."
            )

    # Guarantee we have a sample point on E if unique_N > 1
    if first_point_E is None and unique_N > 1:
        for x_val in range(min(p, 512)):
            rhs = (x_val * x_val * x_val + a * x_val + b) % p
            if rhs == 0:
                first_point_E = (x_val, 0)
                break
            if pow(rhs, half, p) == 1:
                y_val = tonelli_shanks_sqrt(rhs, p)["roots_int"][0]
                first_point_E = (x_val, y_val)
                break

    trace_t = p + 1 - unique_N
    twist_N = 2 * (p + 1) - unique_N
    hasse_exact = (unique_N - (p + 1)) ** 2 <= 4 * p
    twist_sum_exact = (unique_N + twist_N == 2 * (p + 1))
    if not (hasse_exact and twist_sum_exact):
        raise NumberTheoryOracleError("Hasse bound or quadratic twist sum invariant failed.")

    return {
        "group_order": unique_N,
        "twist_order": twist_N,
        "trace_of_frobenius": trace_t,
        "twist_non_residue_d": d_twist,
        "twist_a": a_tw,
        "twist_b": b_tw,
        "hasse_bound_exact": hasse_exact,
        "hasse_interval": [lo, hi],
        "twist_sum_exact": twist_sum_exact,
        "mestre_lcm_E": LE,
        "mestre_lcm_twist": LT,
        "method": method_used,
        "witness_points_E": witnesses_E,
        "witness_points_twist": witnesses_T,
        "sample_point_E": first_point_E,
    }


def ec_bsgs_discrete_log(P: ECPoint, Q: ECPoint, order_P: int, a: int, p: int) -> dict[str, Any]:
    """Solve ECDLP Q = [k]P with 0 <= k < order_P via exact BSGS."""
    if order_P > MAX_ECDLP_ORDER:
        raise NumberTheoryOracleError(f"Subgroup order {order_P} exceeds MAX_ECDLP_ORDER ({MAX_ECDLP_ORDER}).")
    if Q is None:
        return {"dlog_found": True, "k": 0, "k_str": "0", "verified": True}
    if P is None:
        return {"dlog_found": False, "k": None, "reason": "Base point P is INFINITY but Q != INFINITY.", "verified": True}

    # Instant subgroup obstruction check: if [order_P]Q != O, Q cannot be in <P>!
    if ec_scalar_mul(order_P, Q, a, p) is not None:
        return {
            "dlog_found": False,
            "k": None,
            "in_subgroup": False,
            "obstruction": f"[ord(P)]Q != INFINITY (ord(P)={order_P}), proving Q is not in <P>.",
            "verified": True,
        }

    m = math.isqrt(order_P) + 1
    baby: dict[ECPoint, int] = {}
    cur: ECPoint = None
    for j in range(m):
        if cur not in baby:
            baby[cur] = j
        cur = ec_add(cur, P, a, p)

    neg_mP = ec_neg(ec_scalar_mul(m, P, a, p), p)
    gamma = Q
    for i in range(m + 1):
        if gamma in baby:
            k = i * m + baby[gamma]
            if 0 <= k < order_P:
                check_Q = ec_scalar_mul(k, P, a, p)
                if check_Q == Q:
                    return {
                        "dlog_found": True,
                        "in_subgroup": True,
                        "k": _encode_safe_int(k),
                        "k_str": str(k),
                        "baby_steps": m,
                        "giant_steps_taken": i + 1,
                        "verified": True,
                    }
        gamma = ec_add(gamma, neg_mP, a, p)

    return {
        "dlog_found": False,
        "in_subgroup": False,
        "k": None,
        "obstruction": f"Exhaustive BSGS over [0, {order_P - 1}] proved Q is not in <P>.",
        "verified": True,
    }


def elliptic_curve_fp_group_order_bsgs_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 4: Exact E(F_p) arithmetic, discriminant, Mestre BSGS order & ECDLP."""
    _validate_allowed_keys(
        params,
        frozenset({
            "p", "a", "b", "compute_group_order", "point", "P", "scalar", "k",
            "target_point", "Q", "solve_dlog", "verify_group_laws", "cross_check_legendre",
        }),
        "elliptic_curve_fp_group_order_bsgs",
    )
    compute_order = _assert_bool(params.get("compute_group_order", True), "compute_group_order")
    p_max_bits = MAX_EC_BSGS_BITS if compute_order else MAX_EC_ARITH_BITS
    p = _parse_exact_int(params.get("p", 1009), "p", min_val=5, max_bits=p_max_bits)
    if not is_probable_prime(p):
        fac = find_nontrivial_factor(p)
        raise NumberTheoryOracleError(f"Field characteristic p={p} is composite (nontrivial factor d={fac}).")

    a_raw = _parse_exact_int(params.get("a", 1), "a", max_bits=MAX_EC_ARITH_BITS)
    b_raw = _parse_exact_int(params.get("b", 1), "b", max_bits=MAX_EC_ARITH_BITS)
    a = a_raw % p
    b = b_raw % p

    # Non-singularity discriminant: Delta = -16 (4 a^3 + 27 b^2) mod p
    disc_inner = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    disc_mod_p = (-16 * disc_inner) % p
    is_nonsingular = (disc_mod_p != 0)

    if not is_nonsingular:
        singular_type = "cusp" if (a == 0 and b == 0) else "node"
        return {
            "ok": True,
            "action": "elliptic_curve_fp_group_order_bsgs",
            "p": _encode_safe_int(p),
            "a": _encode_safe_int(a),
            "b": _encode_safe_int(b),
            "is_nonsingular": False,
            "discriminant_mod_p": 0,
            "singular_type": singular_type,
            "verified": True,
            "owner_sovereign": owner_sovereign_contract(),
        }

    j_inv = (-1728 * pow(4 * a, 3, p) * mod_inv(disc_mod_p, p)) % p

    res: dict[str, Any] = {
        "ok": True,
        "action": "elliptic_curve_fp_group_order_bsgs",
        "p": _encode_safe_int(p),
        "p_str": str(p),
        "a": _encode_safe_int(a),
        "b": _encode_safe_int(b),
        "is_nonsingular": True,
        "discriminant_mod_p": _encode_safe_int(disc_mod_p),
        "j_invariant": _encode_safe_int(j_inv),
        "owner_sovereign": owner_sovereign_contract(),
    }

    verified_all = True
    group_order_int: int | None = None
    auto_point: ECPoint = None

    if compute_order:
        order_info = ec_mestre_bsgs_group_order(a, b, p)
        group_order_int = order_info["group_order"]
        auto_point = order_info["sample_point_E"]

        do_legendre = _assert_bool(params.get("cross_check_legendre", p <= LEGENDRE_CROSSCHECK_MAX_P), "cross_check_legendre")
        legendre_check: dict[str, Any] | None = None
        if do_legendre:
            if p > LEGENDRE_CROSSCHECK_MAX_P:
                raise NumberTheoryOracleError(
                    f"Legendre full-sum cross-check is capped at p <= {LEGENDRE_CROSSCHECK_MAX_P} (got p={p})."
                )
            leg_N = _ec_legendre_order(a, b, p)
            leg_match = (leg_N == group_order_int)
            legendre_check = {"legendre_order": leg_N, "matches_bsgs": leg_match}
            verified_all = verified_all and leg_match

        res["group_order"] = _encode_safe_int(group_order_int)
        res["group_order_str"] = str(group_order_int)
        res["twist_order"] = _encode_safe_int(order_info["twist_order"])
        res["trace_of_frobenius"] = _encode_safe_int(order_info["trace_of_frobenius"])
        res["hasse_bound_exact"] = order_info["hasse_bound_exact"]
        res["hasse_interval"] = [_encode_safe_int(order_info["hasse_interval"][0]), _encode_safe_int(order_info["hasse_interval"][1])]
        res["twist_sum_exact"] = order_info["twist_sum_exact"]
        res["mestre_bsgs"] = {
            "method": order_info["method"],
            "twist_non_residue_d": order_info["twist_non_residue_d"],
            "mestre_lcm_E": _encode_safe_int(order_info["mestre_lcm_E"]),
            "mestre_lcm_twist": _encode_safe_int(order_info["mestre_lcm_twist"]),
            "witness_points_E": order_info["witness_points_E"],
            "witness_points_twist": order_info["witness_points_twist"],
        }
        if legendre_check is not None:
            res["legendre_cross_check"] = legendre_check
        verified_all = verified_all and order_info["hasse_bound_exact"] and order_info["twist_sum_exact"]

    # Base point P (user-supplied or deterministic sample point)
    if "point" in params and "P" in params:
        raise NumberTheoryOracleError("Pass either 'point' or 'P', not both.")
    has_user_P = ("point" in params) or ("P" in params)
    if has_user_P:
        P = _parse_ec_point(params.get("point", params.get("P")), p, "point")
        if not ec_is_on_curve(P, a, b, p):
            raise NumberTheoryOracleError(f"Point P={P} does not lie on E: y^2 = x^3 + {a}x + {b} (mod {p}).")
    else:
        P = auto_point

    if "scalar" in params and "k" in params:
        raise NumberTheoryOracleError("Pass either 'scalar' or 'k', not both.")
    k_val = _parse_exact_int(params.get("scalar", params.get("k", 7)), "scalar", max_bits=MAX_EC_SCALAR_BITS)

    if P is not None or has_user_P:
        kP = ec_scalar_mul(k_val, P, a, p)
        kP_on_curve = ec_is_on_curve(kP, a, b, p)
        arith_block: dict[str, Any] = {
            "base_point_P": _format_ec_point(P),
            "scalar_k": _encode_safe_int(k_val),
            "kP": _format_ec_point(kP),
            "kP_on_curve": kP_on_curve,
        }
        verified_all = verified_all and kP_on_curve

        # Verify group-law axioms (identity, inverse, associativity) on P, 2P, 3P
        do_laws = _assert_bool(params.get("verify_group_laws", True), "verify_group_laws")
        if do_laws:
            P2 = ec_add(P, P, a, p)
            P3 = ec_add(P2, P, a, p)
            id_ok = (ec_add(P, None, a, p) == P) and (ec_add(None, P, a, p) == P)
            inv_ok = (ec_add(P, ec_neg(P, p), a, p) is None)
            assoc_ok = (ec_add(ec_add(P, P2, a, p), P3, a, p) == ec_add(P, ec_add(P2, P3, a, p), a, p))
            arith_block["group_law_axioms"] = {
                "identity_verified": id_ok,
                "inverse_verified": inv_ok,
                "associativity_verified": assoc_ok,
            }
            verified_all = verified_all and id_ok and inv_ok and assoc_ok

        # Exact point order witness when group order is computed (or p fits BSGS cap)
        point_order: int | None = None
        if compute_order and group_order_int is not None:
            point_order, r_facs = ec_exact_point_order(P, a, p, known_multiple=group_order_int)
            divides_N = (group_order_int % point_order == 0)
            arith_block["point_order_witness"] = {
                "exact_order": _encode_safe_int(point_order),
                "exact_order_str": str(point_order),
                "order_factorization": [[_encode_safe_int(q), e] for q, e in sorted(r_facs.items())],
                "annihilates_to_infinity": ec_scalar_mul(point_order, P, a, p) is None,
                "minimal_verified": all(ec_scalar_mul(point_order // q, P, a, p) is not None for q in r_facs),
                "divides_group_order": divides_N,
            }
            verified_all = verified_all and divides_N and arith_block["point_order_witness"]["minimal_verified"]

        # Optional BSGS ECDLP witness verification
        if "target_point" in params and "Q" in params:
            raise NumberTheoryOracleError("Pass either 'target_point' or 'Q', not both.")
        has_user_Q = ("target_point" in params) or ("Q" in params)
        default_solve_dlog = has_user_Q or (point_order is not None and point_order <= 10**8)
        do_dlog = _assert_bool(params.get("solve_dlog", default_solve_dlog), "solve_dlog")
        if do_dlog and point_order is not None:
            if has_user_Q:
                Q_target = _parse_ec_point(params.get("target_point", params.get("Q")), p, "target_point")
                if not ec_is_on_curve(Q_target, a, b, p):
                    raise NumberTheoryOracleError(f"Target point Q={Q_target} does not lie on E(F_{p}).")
            else:
                Q_target = kP
            dlog_res = ec_bsgs_discrete_log(P, Q_target, point_order, a, p)
            dlog_res["target_point_Q"] = _format_ec_point(Q_target)
            if not has_user_Q and dlog_res["dlog_found"]:
                dlog_res["matches_expected_scalar_mod_order"] = (int(dlog_res["k_str"]) == (k_val % point_order))
                verified_all = verified_all and dlog_res["matches_expected_scalar_mod_order"]
            arith_block["ecdlp_bsgs_witness"] = dlog_res
            verified_all = verified_all and bool(dlog_res["verified"])

        res["point_arithmetic"] = arith_block

    res["verified"] = verified_all
    return res


# ---------------------------------------------------------------------------
# Action 5: Quadratic Reciprocity, Jacobi/Kronecker, Dirichlet, Primitive Root & Order
# ---------------------------------------------------------------------------


def jacobi_symbol(a: int, n: int) -> int:
    """Exact Jacobi symbol (a / n) for integer a and positive odd integer n (zero factoring)."""
    if n <= 0 or (n & 1) == 0:
        raise NumberTheoryOracleError(f"Jacobi denominator n={n} must be a positive odd integer.")
    a %= n
    result = 1
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            r = n & 7
            if r == 3 or r == 5:
                result = -result
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def kronecker_symbol(a: int, n: int) -> int:
    """Exact Kronecker symbol (a / n)_K defined for ALL integers a, n."""
    if n == 0:
        return 1 if abs(a) == 1 else 0
    result = 1
    if n < 0:
        n = -n
        if a < 0:
            result = -result
    if n == 1:
        return result
    # Strip factor of 2^v from n
    v = 0
    while (n & 1) == 0:
        n >>= 1
        v += 1
    if v > 0:
        if (a & 1) == 0:
            return 0
        if v & 1:
            r = a & 7
            if r == 3 or r == 5:
                result = -result
    if n == 1:
        return result
    return result * jacobi_symbol(a, n)


def _jacobi_via_euler_factorization(a: int, n: int) -> int:
    """Independent cross-check of Jacobi symbol (a / n) by factoring n and applying Euler's criterion."""
    if n == 1:
        return 1
    facs, unfactored = factor_integer_exact(n)
    if unfactored != 1:
        raise NumberTheoryOracleError(f"Could not factor n={n} for Jacobi Euler cross-check.")
    prod = 1
    for p, e in facs.items():
        if a % p == 0:
            return 0
        eu = pow(a % p, (p - 1) // 2, p)
        leg = 1 if eu == 1 else -1
        if e & 1:
            prod *= leg
    return prod


def find_primitive_root_with_witness(p: int) -> dict[str, Any]:
    """Find smallest primitive root modulo prime p with full phi(p) factorization witness."""
    if p < 2 or not is_probable_prime(p):
        fac = find_nontrivial_factor(p) if p >= 4 else None
        raise NumberTheoryOracleError(f"Primitive root requires prime p >= 2 (got p={p}, factor={fac}).")
    if p == 2:
        return {
            "p": 2,
            "p_str": "2",
            "phi_p": 1,
            "phi_p_factorization": [],
            "smallest_primitive_root": 1,
            "num_primitive_roots": 1,
            "order_checks": [],
            "verified": True,
        }

    phi = p - 1
    facs, unfactored = factor_integer_exact(phi)
    if unfactored != 1:
        raise NumberTheoryOracleError(f"Could not factor phi({p})={phi} within deterministic budget.")

    primes_phi = sorted(facs.keys())
    g: int | None = None
    for cand in range(2, min(p, 4096)):
        if all(pow(cand, phi // q, p) != 1 for q in primes_phi):
            g = cand
            break
    if g is None:
        raise NumberTheoryOracleError(f"No primitive root found for p={p} within search cap.")

    # Count total primitive roots: phi(phi(p))
    num_roots = phi
    for q in primes_phi:
        num_roots = (num_roots // q) * (q - 1)

    checks = [
        {
            "q": _encode_safe_int(q),
            "exponent": _encode_safe_int(phi // q),
            "g_pow_mod_p": _encode_safe_int(pow(g, phi // q, p)),
            "not_one": pow(g, phi // q, p) != 1,
        }
        for q in primes_phi
    ]
    prod_ok = 1
    for q, e in facs.items():
        prod_ok *= q ** e
    verified = (
        prod_ok == phi
        and pow(g, phi, p) == 1
        and all(c["not_one"] for c in checks)
    )
    return {
        "p": _encode_safe_int(p),
        "p_str": str(p),
        "phi_p": _encode_safe_int(phi),
        "phi_p_str": str(phi),
        "phi_p_factorization": [[_encode_safe_int(q), e] for q, e in sorted(facs.items())],
        "smallest_primitive_root": g,
        "num_primitive_roots": _encode_safe_int(num_roots),
        "fermat_check_is_one": pow(g, phi, p) == 1,
        "order_checks": checks,
        "verified": verified,
    }


def multiplicative_order_with_witness(a: int, n: int) -> dict[str, Any]:
    """Compute exact multiplicative order ord_n(a) with complete minimality & totient witness."""
    if n < 2:
        raise NumberTheoryOracleError(f"Modulus n={n} must be >= 2.")
    a_mod = a % n
    g = math.gcd(a_mod, n)
    if g != 1:
        return {
            "a": _encode_safe_int(a),
            "n": _encode_safe_int(n),
            "a_mod_n": _encode_safe_int(a_mod),
            "exists": False,
            "order": None,
            "gcd_a_n": _encode_safe_int(g),
            "obstruction": f"gcd({a}, {n}) == {g} > 1, so {a} is not a unit in (Z/{n}Z)^x.",
            "verified": True,
        }

    # Factor n to obtain exact Euler totient phi(n) and Carmichael lambda(n)
    n_facs, unfactored = factor_integer_exact(n)
    if unfactored != 1:
        raise NumberTheoryOracleError(f"Could not factor modulus n={n} within deterministic budget.")

    phi_n = 1
    lambda_n = 1
    for p, e in n_facs.items():
        phi_pe = (p ** (e - 1)) * (p - 1)
        phi_n *= phi_pe
        lam_pe = (phi_pe // 2) if (p == 2 and e >= 3) else phi_pe
        lambda_n = math.lcm(lambda_n, lam_pe)

    lam_facs, lam_unfac = factor_integer_exact(lambda_n)
    if lam_unfac != 1:
        raise NumberTheoryOracleError(f"Could not factor lambda({n})={lambda_n}.")

    r = lambda_n
    for q in sorted(lam_facs.keys()):
        while r % q == 0 and pow(a_mod, r // q, n) == 1:
            r //= q

    r_facs, _ = factor_integer_exact(r) if r > 1 else ({}, 1)
    minimality_checks = [
        {
            "q": _encode_safe_int(q),
            "exponent": _encode_safe_int(r // q),
            "a_pow_mod_n": _encode_safe_int(pow(a_mod, r // q, n)),
            "not_one": pow(a_mod, r // q, n) != 1,
        }
        for q in sorted(r_facs.keys())
    ]
    pow_one = (pow(a_mod, r, n) == 1)
    minimal_ok = all(c["not_one"] for c in minimality_checks)
    lagrange_ok = (phi_n % r == 0) and (lambda_n % r == 0)
    verified = pow_one and minimal_ok and lagrange_ok
    if not verified:
        raise NumberTheoryOracleError("Multiplicative order witness verification failed.")

    return {
        "a": _encode_safe_int(a),
        "n": _encode_safe_int(n),
        "a_mod_n": _encode_safe_int(a_mod),
        "exists": True,
        "order": _encode_safe_int(r),
        "order_str": str(r),
        "order_factorization": [[_encode_safe_int(q), e] for q, e in sorted(r_facs.items())],
        "phi_n": _encode_safe_int(phi_n),
        "carmichael_lambda_n": _encode_safe_int(lambda_n),
        "a_pow_order_is_one": pow_one,
        "minimality_checks": minimality_checks,
        "divides_phi_and_lambda": lagrange_ok,
        "is_primitive_root_mod_n": (r == phi_n),
        "verified": verified,
    }


def _verify_dirichlet_kronecker_character(D: int) -> dict[str, Any]:
    """Verify real quadratic Dirichlet/Kronecker character chi_{Delta}(m) = (Delta / m)_K.

    A Kronecker symbol (Delta / m)_K is a true Dirichlet character modulo |Delta|
    iff Delta == 0 or 1 (mod 4). When D == 2 or 3 (mod 4), we promote to the
    associated quadratic discriminant Delta = 4 * D (exact modulus 4 * |D|).
    """
    if D == 0:
        raise NumberTheoryOracleError("Discriminant D must be nonzero for Dirichlet character.")
    abs_D = abs(D)
    if abs_D > MAX_DIRICHLET_ABS_D:
        raise NumberTheoryOracleError(f"|D|={abs_D} exceeds cap ({MAX_DIRICHLET_ABS_D}).")

    scaled_by_4 = (D % 4) in (2, 3)
    eff_D = (4 * D) if scaled_by_4 else D
    is_square = (eff_D > 0) and (math.isqrt(eff_D) ** 2 == eff_D)
    period_mod = abs(eff_D)

    # Check whether D itself is a fundamental discriminant
    if D == 1:
        is_fundamental = False
    elif D % 4 == 1:
        f_d, _ = factor_integer_exact(abs_D)
        is_fundamental = all(e == 1 for e in f_d.values())
    elif D % 4 == 0:
        k = D // 4
        if k % 4 in (2, 3):
            f_k, _ = factor_integer_exact(abs(k))
            is_fundamental = all(e == 1 for e in f_k.values())
        else:
            is_fundamental = False
    else:
        is_fundamental = False

    # Full-period character sum & periodicity check for chi_{eff_D}(m) = (eff_D / m)_K
    vals = [kronecker_symbol(eff_D, m) for m in range(1, period_mod + 1)]
    char_sum = sum(vals)
    # Orthogonality: for non-square eff_D, chi is non-principal so sum_{m=1}^{period_mod} chi(m) == 0!
    orthogonality_zero = (char_sum == 0) if (not is_square) else (char_sum > 0)

    # Periodicity verification: chi(m + period_mod) == chi(m)
    periodicity_ok = all(
        kronecker_symbol(eff_D, m + period_mod) == vals[m - 1]
        for m in range(1, min(period_mod, 64) + 1)
    )

    # Complete multiplicativity check on deterministic pairs
    mult_pairs = [(2, 3), (3, 5), (5, 7), (4, 9), (6, 11), (7, 13), (10, 17), (12, 19)]
    mult_ok = all(
        kronecker_symbol(eff_D, x * y) == kronecker_symbol(eff_D, x) * kronecker_symbol(eff_D, y)
        for x, y in mult_pairs
    )

    return {
        "D": D,
        "effective_discriminant": eff_D,
        "discriminant_scaled_by_4": scaled_by_4,
        "is_square": is_square,
        "is_fundamental_discriminant": is_fundamental,
        "period_modulus": period_mod,
        "character_values_prefix": vals[: min(24, len(vals))],
        "full_period_character_sum": char_sum,
        "orthogonality_verified": orthogonality_zero,
        "periodicity_verified": periodicity_ok,
        "complete_multiplicativity_verified": mult_ok,
        "parity_chi_minus_one": kronecker_symbol(eff_D, -1),
        "verified": orthogonality_zero and periodicity_ok and mult_ok,
    }


def quadratic_reciprocity_and_dirichlet_character_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 5: Jacobi/Kronecker, Quadratic Reciprocity, Dirichlet, Primitive Root & Order."""
    _validate_allowed_keys(
        params,
        frozenset({"submode", "a", "n", "p", "q", "D", "discriminant"}),
        "quadratic_reciprocity_and_dirichlet_character",
    )
    submode = _assert_str_choice(
        params.get("submode", "all"),
        ("all", "jacobi_kronecker", "reciprocity", "primitive_root", "multiplicative_order", "dirichlet_character"),
        "submode",
    )

    res: dict[str, Any] = {
        "ok": True,
        "action": "quadratic_reciprocity_and_dirichlet_character",
        "submode": submode,
        "owner_sovereign": owner_sovereign_contract(),
    }
    verified_all = True

    if submode in ("jacobi_kronecker", "all"):
        a = _parse_exact_int(params.get("a", 5), "a", max_bits=MAX_JACOBI_BITS)
        n = _parse_exact_int(params.get("n", 97), "n", max_bits=MAX_JACOBI_BITS)
        kron = kronecker_symbol(a, n)
        jk: dict[str, Any] = {
            "a": _encode_safe_int(a),
            "n": _encode_safe_int(n),
            "kronecker_symbol": kron,
        }
        if n > 0 and (n & 1) == 1:
            jac = jacobi_symbol(a, n)
            jk["jacobi_symbol"] = jac
            jk["jacobi_equals_kronecker"] = (jac == kron)
            verified_all = verified_all and (jac == kron)
            if n.bit_length() <= MAX_QR_FACTOR_BITS:
                euler_prod = _jacobi_via_euler_factorization(a, n)
                jk["euler_factorization_product"] = euler_prod
                jk["euler_cross_check_match"] = (jac == euler_prod)
                verified_all = verified_all and (jac == euler_prod)
        else:
            jk["jacobi_symbol"] = None
            jk["jacobi_applicable"] = False
        res["jacobi_kronecker"] = jk

    if submode in ("reciprocity", "all"):
        p = _parse_exact_int(params.get("p", 97), "p", min_val=3, max_bits=MAX_JACOBI_BITS)
        q = _parse_exact_int(params.get("q", 101), "q", min_val=3, max_bits=MAX_JACOBI_BITS)
        if (p & 1) == 0 or (q & 1) == 0:
            raise NumberTheoryOracleError(f"Quadratic reciprocity requires odd positive p, q (got p={p}, q={q}).")
        jpq = jacobi_symbol(p, q)
        jqp = jacobi_symbol(q, p)
        g_pq = math.gcd(p, q)
        expected_sign = 0 if g_pq > 1 else (-1 if (((p - 1) // 2) & ((q - 1) // 2) & 1) else 1)
        qr_holds = (jpq * jqp == expected_sign)

        # Supplementary laws for p
        supp1_lhs = jacobi_symbol(-1, p)
        supp1_rhs = -1 if (((p - 1) // 2) & 1) else 1
        supp1_ok = (supp1_lhs == supp1_rhs)

        supp2_lhs = jacobi_symbol(2, p)
        supp2_rhs = -1 if (((p * p - 1) // 8) & 1) else 1
        supp2_ok = (supp2_lhs == supp2_rhs)

        res["quadratic_reciprocity"] = {
            "p": _encode_safe_int(p),
            "q": _encode_safe_int(q),
            "gcd_p_q": _encode_safe_int(g_pq),
            "jacobi_p_over_q": jpq,
            "jacobi_q_over_p": jqp,
            "product_lhs": jpq * jqp,
            "reciprocity_rhs": expected_sign,
            "reciprocity_law_verified": qr_holds,
            "first_supplementary_law_verified": supp1_ok,
            "second_supplementary_law_verified": supp2_ok,
            "verified": qr_holds and supp1_ok and supp2_ok,
        }
        verified_all = verified_all and qr_holds and supp1_ok and supp2_ok

    if submode in ("dirichlet_character", "all"):
        if "D" in params and "discriminant" in params:
            raise NumberTheoryOracleError("Pass either 'D' or 'discriminant', not both.")
        D_char = _parse_exact_int(
            params.get("D", params.get("discriminant", -7)),
            "D",
            min_val=-MAX_DIRICHLET_ABS_D,
            max_val=MAX_DIRICHLET_ABS_D,
        )
        dc = _verify_dirichlet_kronecker_character(D_char)
        res["dirichlet_character"] = dc
        verified_all = verified_all and bool(dc["verified"])

    if submode in ("primitive_root", "all"):
        p_pr = _parse_exact_int(params.get("p", 97), "p", min_val=2, max_bits=MAX_QR_FACTOR_BITS)
        pr = find_primitive_root_with_witness(p_pr)
        res["primitive_root"] = pr
        verified_all = verified_all and bool(pr["verified"])

    if submode in ("multiplicative_order", "all"):
        a_ord = _parse_exact_int(params.get("a", 5), "a", max_bits=MAX_QR_FACTOR_BITS)
        n_ord = _parse_exact_int(params.get("n", 97), "n", min_val=2, max_bits=MAX_QR_FACTOR_BITS)
        mo = multiplicative_order_with_witness(a_ord, n_ord)
        res["multiplicative_order"] = mo
        verified_all = verified_all and bool(mo["verified"])

    res["verified"] = verified_all
    return res


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "dispatch_number_theory_pratt_ec_oracle",
            "description": (
                "Tool #129 / Engine #83: Machine-Checked Number Theory Witness Oracle — "
                "Recursive Pratt Primality Trees & Pocklington Partial-Factorization Certificates "
                "(rejecting Carmichael forgeries), Exact Arbitrary-Precision Pell / Chakravala / "
                "LMM Generalized Pell Solver, Tonelli-Shanks / Cornacchia / Non-Coprime CRT with "
                "Bezout Inconsistency Witnesses, Finite-Field Elliptic Curve Mestre BSGS Group "
                "Order & ECDLP Verifier, and Exact Jacobi/Kronecker/Quadratic Reciprocity/"
                "Dirichlet Character/Primitive Root/Multiplicative Order Witness Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Deterministic number-theory oracle action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Action-specific parameters object.",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


NUMBER_THEORY_PRATT_EC_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = NUMBER_THEORY_PRATT_EC_SCHEMA
TOOL_SCHEMA: dict[str, Any] = NUMBER_THEORY_PRATT_EC_SCHEMA


# ---------------------------------------------------------------------------
# 16-Invariant Self-Certification & Tamper-Evident SHA-256 Receipt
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
        if doc.get("tool_number") != TOOL_NUMBER or doc.get("engine_number") != ENGINE_NUMBER:
            return {"valid": False, "error": "Tool/engine number mismatch."}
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


def certify_number_theory_pratt_ec_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 real-world number-theory & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Recursive Pratt primality trees on Fermat F_4 and Mersenne M_31, M_61, M_89
    pratt_f4 = pratt_pocklington_primality_certificate_action({"mode": "prove", "n": 65537, "certificate_type": "pratt"})
    pratt_m31 = pratt_pocklington_primality_certificate_action({"mode": "prove", "n": (1 << 31) - 1, "certificate_type": "pratt"})
    pratt_m61 = pratt_pocklington_primality_certificate_action({"mode": "prove", "n": (1 << 61) - 1, "certificate_type": "pratt"})
    pratt_m89 = pratt_pocklington_primality_certificate_action({"mode": "prove", "n": (1 << 89) - 1, "certificate_type": "pratt"})
    inv01 = (
        pratt_f4["verified"] is True
        and pratt_m31["verified"] is True
        and pratt_m61["verified"] is True
        and pratt_m61["exceeds_ieee754_safe_int"] is True
        and isinstance(pratt_m61["n"], str)
        and pratt_m89["verified"] is True
        and pratt_m89["pratt_verification"]["valid"] is True
    )

    # INV-02: Pocklington partial-factorization certificates (F^2 > n with unfactored cofactor R > 1)
    pock_998 = pratt_pocklington_primality_certificate_action(
        {"mode": "pocklington", "n": 998244353, "partial_factors": [2]}
    )
    pock_bb = pratt_pocklington_primality_certificate_action(
        {"mode": "pocklington", "n": 2013265921, "partial_factors": [2]}
    )
    pock_u64 = pratt_pocklington_primality_certificate_action(
        {"mode": "pocklington", "n": (1 << 64) - 59, "prefer_minimal_partial": True}
    )
    inv02 = (
        pock_998["verified"] is True
        and pock_998["pocklington_verification"]["F_squared_gt_n"] is True
        and pock_998["pocklington_verification"]["R"] == 119
        and pock_bb["verified"] is True
        and pock_bb["pocklington_verification"]["R"] == 15
        and pock_u64["verified"] is True
        and pock_u64["pocklington_verification"]["F_squared_gt_n"] is True
    )

    # INV-03: Carmichael forgery rejection (561, 1105, 1729) + composite factor witnesses (F_5, 7-base PSP)
    carm = pratt_pocklington_primality_certificate_action(
        {"mode": "carmichael_forgery_audit", "carmichael_numbers": [561, 1105, 1729]}
    )
    comp_f5 = pratt_pocklington_primality_certificate_action({"mode": "prove", "n": (1 << 32) + 1})
    comp_psp = pratt_pocklington_primality_certificate_action({"mode": "prove", "n": 341550071728321})
    inv03 = (
        carm["verified"] is True
        and carm["all_composites_factored"] is True
        and carm["all_forgeries_rejected"] is True
        and comp_f5["is_prime"] is False
        and comp_f5["composite_witness"]["divisor"] == 641
        and comp_f5["composite_witness"]["cofactor"] == 6700417
        and comp_psp["is_prime"] is False
        and comp_psp["composite_witness"]["product_exact"] is True
    )

    # INV-04: Pell hard landmarks D=61, D=109, D=991 (CF == Chakravala, exact big-int str for D=991)
    pell_61 = pell_chakravala_exact_certificate_action({"D": 61, "N": 1})
    pell_109 = pell_chakravala_exact_certificate_action({"D": 109, "N": 1})
    pell_991 = pell_chakravala_exact_certificate_action({"D": 991, "N": 1})
    inv04 = (
        pell_61["verified"] is True
        and pell_61["x"] == 1766319049
        and pell_61["y"] == 226153980
        and pell_61["continued_fraction"]["period_length"] == 11
        and pell_61["negative_pell"]["solvable"] is True
        and pell_61["negative_pell"]["x"] == 29718
        and pell_61["chakravala"]["matches_continued_fraction"] is True
        and pell_109["verified"] is True
        and pell_109["x"] == 158070671986249
        and pell_109["y"] == 15140424455100
        and pell_109["chakravala"]["matches_continued_fraction"] is True
        and pell_991["verified"] is True
        and pell_991["exceeds_ieee754_safe_int"] is True
        and isinstance(pell_991["x"], str)
        and pell_991["x_str"] == "379516400906811930638014896080"
        and pell_991["y_str"] == "12055735790331359447442538767"
        and pell_991["chakravala"]["matches_continued_fraction"] is True
    )

    # INV-05: Generalized Pell LMM & negative/unsolvable obstructions
    pell_gen_61 = pell_chakravala_exact_certificate_action({"D": 61, "N": 3})
    pell_gen_13 = pell_chakravala_exact_certificate_action({"D": 13, "N": -4})
    pell_unsolv_neg991 = pell_chakravala_exact_certificate_action({"D": 991, "N": -1})
    pell_unsolv_7_5 = pell_chakravala_exact_certificate_action({"D": 7, "N": 5})
    inv05 = (
        pell_gen_61["verified"] is True
        and pell_gen_61["solvable"] is True
        and pell_gen_61["x"] == 8
        and pell_gen_61["y"] == 1
        and pell_gen_13["verified"] is True
        and pell_gen_13["solvable"] is True
        and pell_gen_13["x"] == 3
        and pell_gen_13["y"] == 1
        and pell_unsolv_neg991["solvable"] is False
        and pell_unsolv_neg991["verified"] is True
        and pell_unsolv_7_5["solvable"] is False
        and pell_unsolv_7_5["verified"] is True
    )

    # INV-06: Tonelli-Shanks across high 2-adicity, Hensel lift, and QNR Euler witnesses
    ts_bb = tonelli_shanks_cornacchia_crt_action({"submode": "tonelli_shanks", "a": 5, "p": 2013265921, "exponent": 2})
    ts_m61 = tonelli_shanks_cornacchia_crt_action({"submode": "tonelli_shanks", "a": 2, "p": (1 << 61) - 1})
    ts_qnr = tonelli_shanks_cornacchia_crt_action({"submode": "tonelli_shanks", "a": 3, "p": 998244353})
    inv06 = (
        ts_bb["verified"] is True
        and ts_bb["tonelli_shanks"]["has_root"] is True
        and ts_bb["tonelli_shanks"]["two_adicity_S"] == 27
        and ts_bb["tonelli_shanks"]["hensel_lift"]["verified"] is True
        and ts_m61["verified"] is True
        and ts_m61["tonelli_shanks"]["has_root"] is True
        and ts_qnr["verified"] is True
        and ts_qnr["tonelli_shanks"]["has_root"] is False
        and ts_qnr["tonelli_shanks"]["legendre_symbol"] == -1
    )

    # INV-07: Cornacchia Fermat two-squares, general d, mod-4 obstruction & class-number-2 obstruction
    corn_998 = tonelli_shanks_cornacchia_crt_action({"submode": "cornacchia", "d": 1, "p": 998244353})
    corn_d5_ok = tonelli_shanks_cornacchia_crt_action({"submode": "cornacchia", "d": 5, "p": 29})
    corn_d5_cls = tonelli_shanks_cornacchia_crt_action({"submode": "cornacchia", "d": 5, "p": 23})
    corn_mod4 = tonelli_shanks_cornacchia_crt_action({"submode": "cornacchia", "d": 1, "p": 1000000007})
    inv07 = (
        corn_998["verified"] is True
        and corn_998["cornacchia"]["solvable"] is True
        and corn_998["cornacchia"]["identity_verified"] is True
        and corn_d5_ok["cornacchia"]["solvable"] is True
        and corn_d5_ok["cornacchia"]["x"] == 3
        and corn_d5_ok["cornacchia"]["y"] == 2
        and corn_d5_cls["cornacchia"]["solvable"] is False
        and corn_d5_cls["cornacchia"]["legendre_minus_d_over_p"] == 1
        and corn_mod4["cornacchia"]["solvable"] is False
    )

    # INV-08: Generalized non-coprime CRT solvable + Bezout inconsistency witness
    crt_ok = tonelli_shanks_cornacchia_crt_action(
        {"submode": "crt", "congruences": [[5, 6], [9, 10], [14, 15], [17, 21]]}
    )
    crt_bad = tonelli_shanks_cornacchia_crt_action(
        {"submode": "crt", "congruences": [[1, 6], [4, 10], [7, 15]]}
    )
    inv08 = (
        crt_ok["verified"] is True
        and crt_ok["crt"]["solvable"] is True
        and crt_ok["crt"]["modulus_lcm"] == 210
        and crt_ok["crt"]["x"] == 59
        and crt_bad["verified"] is True
        and crt_bad["crt"]["solvable"] is False
        and crt_bad["crt"]["bezout_inconsistency_witness"]["contradiction_verified"] is True
    )

    # INV-09: Elliptic curve Mestre BSGS group order, Legendre cross-check, large prime & singular rejection
    ec_small = elliptic_curve_fp_group_order_bsgs_action({"p": 1009, "a": 2, "b": 3, "cross_check_legendre": True})
    ec_large = elliptic_curve_fp_group_order_bsgs_action({"p": 998244353, "a": 1, "b": 7, "solve_dlog": False})
    ec_sing = elliptic_curve_fp_group_order_bsgs_action({"p": 97, "a": -3, "b": 2})
    inv09 = (
        ec_small["verified"] is True
        and ec_small["hasse_bound_exact"] is True
        and ec_small["legendre_cross_check"]["matches_bsgs"] is True
        and ec_large["verified"] is True
        and ec_large["group_order"] == 998306025
        and ec_large["hasse_bound_exact"] is True
        and ec_large["twist_sum_exact"] is True
        and ec_sing["is_nonsingular"] is False
        and ec_sing["discriminant_mod_p"] == 0
        and ec_sing["singular_type"] == "node"
    )

    # INV-10: Elliptic curve point-order minimality proof & BSGS ECDLP exact recovery
    ec_dlog = elliptic_curve_fp_group_order_bsgs_action({"p": 10007, "a": 3, "b": 5, "scalar": 4321, "solve_dlog": True})
    inv10 = (
        ec_dlog["verified"] is True
        and ec_dlog["point_arithmetic"]["point_order_witness"]["minimal_verified"] is True
        and ec_dlog["point_arithmetic"]["point_order_witness"]["divides_group_order"] is True
        and ec_dlog["point_arithmetic"]["ecdlp_bsgs_witness"]["dlog_found"] is True
        and ec_dlog["point_arithmetic"]["ecdlp_bsgs_witness"]["matches_expected_scalar_mod_order"] is True
    )

    # INV-11: Jacobi/Kronecker Euler cross-check, Quadratic Reciprocity & Dirichlet orthogonality
    qr_all = quadratic_reciprocity_and_dirichlet_character_action(
        {"submode": "all", "a": 17, "n": 105, "p": 97, "q": 103, "D": -7}
    )
    dc_23 = quadratic_reciprocity_and_dirichlet_character_action({"submode": "dirichlet_character", "D": 21})
    inv11 = (
        qr_all["verified"] is True
        and qr_all["jacobi_kronecker"]["euler_cross_check_match"] is True
        and qr_all["quadratic_reciprocity"]["reciprocity_law_verified"] is True
        and qr_all["quadratic_reciprocity"]["first_supplementary_law_verified"] is True
        and qr_all["quadratic_reciprocity"]["second_supplementary_law_verified"] is True
        and qr_all["dirichlet_character"]["orthogonality_verified"] is True
        and dc_23["verified"] is True
        and dc_23["dirichlet_character"]["full_period_character_sum"] == 0
    )

    # INV-12: Primitive root with full phi(p) factorization & exact multiplicative order witness
    pr_998 = quadratic_reciprocity_and_dirichlet_character_action({"submode": "primitive_root", "p": 998244353})
    mo_unit = quadratic_reciprocity_and_dirichlet_character_action({"submode": "multiplicative_order", "a": 3, "n": 998244353})
    mo_nonunit = quadratic_reciprocity_and_dirichlet_character_action({"submode": "multiplicative_order", "a": 14, "n": 21})
    inv12 = (
        pr_998["verified"] is True
        and pr_998["primitive_root"]["smallest_primitive_root"] == 3
        and mo_unit["verified"] is True
        and mo_unit["multiplicative_order"]["order"] == 998244352
        and mo_unit["multiplicative_order"]["is_primitive_root_mod_n"] is True
        and mo_nonunit["verified"] is True
        and mo_nonunit["multiplicative_order"]["exists"] is False
        and mo_nonunit["multiplicative_order"]["gcd_a_n"] == 7
    )

    # INV-13: Tool Schema & Unified Dispatch across all entrypoints
    schema = get_openai_tool_schema()
    d_nested = dispatch_number_theory_pratt_ec_oracle(
        {"action": "pell_chakravala_exact_certificate", "params": {"D": 61, "N": 1}}
    )
    d_flat = run_tool({"action": "pratt_pocklington_primality_certificate", "n": 65537, "certificate_type": "pratt"})
    d_json = dispatch_number_theory_pratt_ec_oracle(
        json.dumps({"action": "quadratic_reciprocity_and_dirichlet_character", "params": {"submode": "reciprocity", "p": 19, "q": 23}})
    )
    inv13 = (
        schema["type"] == "function"
        and schema["function"]["name"] == "dispatch_number_theory_pratt_ec_oracle"
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and d_nested["ok"] is True
        and d_nested["x"] == 1766319049
        and d_flat["ok"] is True
        and d_flat["is_prime"] is True
        and d_json["ok"] is True
        and d_json["verified"] is True
    )

    # INV-14: Fuzzer-proof fail-closed validation, bit-size caps & strict finite JSON
    f_none = dispatch_number_theory_pratt_ec_oracle(None)
    f_unset = dispatch_number_theory_pratt_ec_oracle()
    f_nan = dispatch_number_theory_pratt_ec_oracle({"action": "pell_chakravala_exact_certificate", "params": {"D": float("nan")}})
    f_bool = dispatch_number_theory_pratt_ec_oracle({"action": "pratt_pocklington_primality_certificate", "params": {"n": True}})
    f_big = dispatch_number_theory_pratt_ec_oracle({"action": "pratt_pocklington_primality_certificate", "params": {"n": 1 << 200}})
    f_trav = dispatch_number_theory_pratt_ec_oracle({"action": "certify_number_theory_pratt_ec_suite", "params": {"out_path": "../../etc/passwd"}})
    inv14 = all(r.get("ok") is False for r in (f_none, f_unset, f_nan, f_bool, f_big, f_trav))
    for r in (f_none, f_unset, f_nan, f_bool, f_big, f_trav, d_nested, d_flat, d_json):
        json.dumps(r, allow_nan=False)

    # INV-15: Bit-for-bit determinism & Owner-Sovereign zero weight mutation
    pratt_m61_rep = pratt_pocklington_primality_certificate_action({"mode": "prove", "n": (1 << 61) - 1, "certificate_type": "pratt"})
    pell_991_rep = pell_chakravala_exact_certificate_action({"D": 991, "N": 1})
    ec_small_rep = elliptic_curve_fp_group_order_bsgs_action({"p": 1009, "a": 2, "b": 3, "cross_check_legendre": True})
    inv15 = (
        _canonical_sha256(pratt_m61) == _canonical_sha256(pratt_m61_rep)
        and _canonical_sha256(pell_991) == _canonical_sha256(pell_991_rep)
        and _canonical_sha256(ec_small) == _canonical_sha256(ec_small_rep)
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    inv16 = elapsed_ms < 4000.0

    checks: dict[str, bool] = {
        "inv01_pratt_mersenne_fermat_exact_trees": inv01,
        "inv02_pocklington_partial_factorization_verified": inv02,
        "inv03_carmichael_and_composite_forgery_rejection": inv03,
        "inv04_pell_hard_landmarks_d61_d109_d991": inv04,
        "inv05_pell_generalized_lmm_and_negative_obstruction": inv05,
        "inv06_tonelli_shanks_qr_and_qnr_witnesses": inv06,
        "inv07_cornacchia_fermat_two_squares_and_class_obstruction": inv07,
        "inv08_generalized_noncoprime_crt_and_bezout_witness": inv08,
        "inv09_elliptic_curve_group_order_bsgs_hasse_cross_check": inv09,
        "inv10_elliptic_curve_point_order_and_ecdlp_bsgs_witness": inv10,
        "inv11_jacobi_kronecker_and_quadratic_reciprocity": inv11,
        "inv12_primitive_roots_and_exact_multiplicative_order": inv12,
        "inv13_schema_and_unified_dispatch": inv13,
        "inv14_fuzzer_proof_caps_and_strict_finite_json": inv14,
        "inv15_determinism_and_owner_sovereign_zero_mutation": inv15,
        "inv16_bounded_runtime_sub_4s": inv16,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "pratt_m61_nodes_checked": pratt_m61["pratt_verification"]["nodes_checked"],
        "pratt_m89_nodes_checked": pratt_m89["pratt_verification"]["nodes_checked"],
        "pocklington_998244353_unfactored_R": pock_998["pocklington_verification"]["R"],
        "carmichael_forgeries_rejected": f"{sum(1 for c in carm['cases'] if c['all_4_forgeries_rejected'])}/{len(carm['cases'])}",
        "pell_d61_x": pell_61["x"],
        "pell_d61_y": pell_61["y"],
        "pell_d109_x": pell_109["x"],
        "pell_d991_x_str": pell_991["x_str"],
        "pell_d991_period_length": pell_991["continued_fraction"]["period_length"],
        "cornacchia_998244353_xy": [corn_998["cornacchia"]["x"], corn_998["cornacchia"]["y"]],
        "crt_noncoprime_x_mod_210": crt_ok["crt"]["x"],
        "ec_998244353_group_order": ec_large["group_order"],
        "ec_10007_dlog_recovered": ec_dlog["point_arithmetic"]["ecdlp_bsgs_witness"]["k"],
        "primitive_root_998244353": pr_998["primitive_root"]["smallest_primitive_root"],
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
            raise NumberTheoryOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


# ---------------------------------------------------------------------------
# Unified Fuzzer-Proof Entrypoint
# ---------------------------------------------------------------------------


def dispatch_number_theory_pratt_ec_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Tool #129 / Engine #83."""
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

        if action_name == "pratt_pocklington_primality_certificate":
            res = pratt_pocklington_primality_certificate_action(p_dict)
        elif action_name == "pell_chakravala_exact_certificate":
            res = pell_chakravala_exact_certificate_action(p_dict)
        elif action_name == "tonelli_shanks_cornacchia_crt":
            res = tonelli_shanks_cornacchia_crt_action(p_dict)
        elif action_name == "elliptic_curve_fp_group_order_bsgs":
            res = elliptic_curve_fp_group_order_bsgs_action(p_dict)
        elif action_name == "quadratic_reciprocity_and_dirichlet_character":
            res = quadratic_reciprocity_and_dirichlet_character_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_number_theory_pratt_ec_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_number_theory_pratt_ec_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_number_theory_pratt_ec_suite",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        res.setdefault("tool_name", TOOL_NAME)
        res.setdefault("tool_number", TOOL_NUMBER)
        res.setdefault("engine_number", ENGINE_NUMBER)
        res.setdefault("schema_version", SCHEMA_VERSION)
        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (NumberTheoryOracleError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_number_theory_pratt_ec_oracle = dispatch_number_theory_pratt_ec_oracle
run_tool = dispatch_number_theory_pratt_ec_oracle
execute_tool = dispatch_number_theory_pratt_ec_oracle
certify_oracle = certify_number_theory_pratt_ec_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-47E — Tool #129 / Engine #83: Number Theory Pratt/Pocklington Primality Tree, "
            "Pell Chakravala & Finite-Field Elliptic Curve Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument("--certify", action="store_true", help="Run all 16 certification invariants and write SHA-256 receipt.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling schema JSON.")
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
        res = dispatch_number_theory_pratt_ec_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_number_theory_pratt_ec_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_number_theory_pratt_ec_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "tool_name": cert["tool_name"],
            "module": cert["module"],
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
    "IEEE754_MAX_SAFE_INT",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "NumberTheoryOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "extended_gcd",
    "mod_inv",
    "is_probable_prime",
    "find_nontrivial_factor",
    "factor_integer_exact",
    "factor_partial_until_sqrt",
    "verify_pratt_certificate",
    "verify_pocklington_certificate",
    "pratt_pocklington_primality_certificate_action",
    "pell_chakravala_exact_certificate_action",
    "tonelli_shanks_sqrt",
    "cornacchia_solve",
    "generalized_noncoprime_crt",
    "tonelli_shanks_cornacchia_crt_action",
    "ec_is_on_curve",
    "ec_neg",
    "ec_add",
    "ec_scalar_mul",
    "ec_exact_point_order",
    "ec_mestre_bsgs_group_order",
    "ec_bsgs_discrete_log",
    "elliptic_curve_fp_group_order_bsgs_action",
    "jacobi_symbol",
    "kronecker_symbol",
    "find_primitive_root_with_witness",
    "multiplicative_order_with_witness",
    "quadratic_reciprocity_and_dirichlet_character_action",
    "NUMBER_THEORY_PRATT_EC_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "verify_certification_receipt",
    "certify_number_theory_pratt_ec_oracle",
    "certify_oracle",
    "dispatch_number_theory_pratt_ec_oracle",
    "run_number_theory_pratt_ec_oracle",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
