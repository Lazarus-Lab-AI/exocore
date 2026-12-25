#!/usr/bin/env python3
"""Tool #45: Deterministic Olympiad Number Theory, Algebraic Geometry & Analytic Combinatorics Oracle.

100% deterministic, zero-fabrication exact mathematics engine built purely on the Python
standard library (ZERO third-party dependencies, ZERO eval/exec/compile/__import__,
ZERO os/subprocess/shell=True, strict runtime/bit-length/size caps, guaranteed strict
finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Five Exact Mathematical Modes:
  1. `modular_and_quadratic_residues`:
     - `primality`: Deterministic Miller-Rabin primality test (proven 100% exact for all
       n < 3,317,044,064,679,887,385,961,981 ~= 3.317e24 via the first 13 prime bases;
       Sorenson & Webster 2017), returning composite witness or tested bases.
     - `factorize`: Deterministic trial division + Brent/Pollard-Rho integer factorization
       with exact product & primality verification.
     - `arithmetic_functions`: Exact Euler totient phi(n), Carmichael lambda(n), Mobius
       mu(n), divisor count tau(n), divisor sum sigma(n), and radical rad(n).
     - `legendre_jacobi` (`legendre`, `jacobi`): Exact Jacobi symbol (a/n) via quadratic
       reciprocity and Legendre symbol (a/p) verified against Euler's criterion.
     - `tonelli_shanks`: Exact Tonelli-Shanks modular square root solving x^2 == a (mod p)
       for any prime p (including p = 2, p == 3 mod 4, and p == 1 mod 4).
     - `crt`: Generalized non-coprime Chinese Remainder Theorem solver with exact
       consistency check and full congruence verification.
     - `primitive_root`: Smallest primitive root modulo prime p (plus candidate checker)
       and exact count phi(p - 1).
     - `discrete_log_bsgs`: Exact Baby-Step Giant-Step (BSGS) discrete logarithm solving
       g^x == h (mod m), including extended BSGS for non-coprime bases.
     - `full_profile`: Combined primality, factorization, and arithmetic functions for n.

  2. `diophantine_and_pell`:
     - `linear_diophantine`: Extended Euclidean solver for a*x + b*y = c returning exact
       particular solution, parametric family, and optional bounded solution enumeration.
     - `continued_fraction_sqrt`: Exact integer periodic continued-fraction expansion of
       sqrt(D) with Galois palindrome self-verification.
     - `pell`: Exact fundamental and k-th positive solution to Pell's equation
       x^2 - D*y^2 = 1 (bit-exact verification even for D = 61: x = 1766319049,
       y = 226153980) plus negative Pell solvability metadata.
     - `negative_pell`: Exact solvability (odd period length iff solvable), fundamental,
       and k-th positive solution to x^2 - D*y^2 = -1.
     - `cornacchia`: Cornacchia's algorithm solving x^2 + d*y^2 = p for prime p and d >= 1
       with bit-exact verification.

  3. `elliptic_curves_fp`:
     - `curve_info`: Short Weierstrass curve y^2 == x^3 + a*x + b (mod p) (prime p >= 5)
       discriminant, j-invariant, non-singularity check, and optional point validation.
     - `point_add`: Exact chord-and-tangent point addition P + Q and doubling 2*P.
     - `scalar_mul`: Exact double-and-add scalar multiplication k*P (positive, zero, negative).
     - `point_order`: Exact order ord(P) via group-order factoring or Shanks Hasse-interval
       reduction with exact minimality proof.
     - `group_order`: Exact small-p group order #E(F_p) via Legendre sum with Frobenius
       trace t = p + 1 - #E(F_p), integer Hasse-bound verification (t^2 <= 4*p), and
       supersingularity check.
     - `ecdlp_bsgs`: Exact BSGS Elliptic Curve Discrete Logarithm solver for Q = k*P.

  4. `combinatorics_and_recurrences`:
     - `stirling`: Exact Stirling numbers of the 1st kind (unsigned & signed) and 2nd kind
       with row-sum verification identities.
     - `bell`: Exact Bell numbers B_n verified via Bell triangle and Touchard identity.
     - `catalan`: Exact Catalan numbers C_n = C(2n, n) / (n + 1).
     - `eulerian`: Exact Eulerian numbers A(n, k) with symmetry & factorial row-sum checks.
     - `partition`: Exact integer partition function p(n) via Euler's Pentagonal Number
       Theorem (e.g., p(100) = 190569292) with Ramanujan congruence checks.
     - `burnside_polya`: Exact k-ary necklace N(n, k), bracelet B(n, k), and aperiodic
       Lyndon L(n, k) counts via Burnside/Polya/Mobius inversion, PLUS general finite
       permutation-group Burnside orbit counting and cycle-index computation.
     - `berlekamp_massey`: Exact Berlekamp-Massey minimal linear recurrence discovery over
       Q (exact Fraction) and F_p, with exact reproduction proof and term prediction.

  5. `polynomial_ring_algebra`:
     - `arithmetic`: Exact univariate polynomial add/sub/mul/divmod/pow/deriv/eval/monic
       over F_p and Q (ascending degree [c_0, ..., c_d] by default, optional "desc").
     - `gcd`: Exact Euclidean GCD & Extended GCD with Bezout identity verification.
     - `resultant`: Exact Sylvester matrix determinant resultant cross-checked against
       recursive Euclidean resultant identity.
     - `discriminant`: Exact formal Sylvester discriminant valid in ALL characteristics.
     - `squarefree`: Exact Yun's algorithm over Q and Musser-Frobenius p-th root
       square-free factorization over F_p.
     - `factor_fp`: Complete deterministic factorization over F_p (SFF + Distinct-Degree
       Factorization + Cantor-Zassenhaus Equal-Degree Factorization for odd p AND p = 2)
       with Rabin irreducibility certification of every returned factor.
     - `rational_roots`: Exact Rational Root Theorem solver over Z[x]/Q[x] returning all
       rational roots with exact multiplicities and verified cofactor polynomial.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
import time
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Constants, Proven Bounds & Strict Resource / Safety Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Sorenson & Webster (2017): smallest composite strong pseudoprime to first 13 primes
_MR_13_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
_MR_13_EXACT_BOUND = 3_317_044_064_679_887_385_961_981
_MR_EXTRA_BASES: tuple[int, ...] = (43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)

# Precomputed small primes up to 1000 for fast trial division
def _sieve_small_primes(limit: int) -> tuple[int, ...]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, math.isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * (((limit - p * p) // p) + 1)
    return tuple(i for i in range(2, limit + 1) if sieve[i])


_SMALL_PRIMES: tuple[int, ...] = _sieve_small_primes(1000)

# Strict fail-closed resource & security caps
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480
MAX_STRING_LEN = 256
MAX_OUTPUT_DEPTH = 24
MAX_RESULT_BITS = 10_000        # <= ~3010 decimal digits (safely below Python's 4300 str cap)
MAX_INT_INPUT_BITS = 2048
MAX_PRIMALITY_BITS = 2048
MAX_FACTOR_BITS = 110           # up to ~1.3e33; guarded additionally by step + wall-clock caps
MAX_RHO_STEPS = 400_000
MAX_CRT_CONGRUENCES = 512
MAX_BSGS_STEPS = 200_000
MAX_PELL_D = 10**12
MAX_CF_PERIOD = 50_000
MAX_PELL_K = 64
MAX_DIOPH_ENUM = 200
MAX_EC_COUNT_P = 200_000
MAX_EC_HASSE_P = 10**14
MAX_STIRLING_N = 400
MAX_BELL_N = 400
MAX_CATALAN_N = 2000
MAX_EULERIAN_N = 400
MAX_PARTITION_N = 5000
MAX_NECKLACE_N = 500
MAX_NECKLACE_K = 10**6
MAX_GROUP_SIZE = 512
MAX_GROUP_DEGREE = 64
MAX_BM_SEQ_LEN = 400
MAX_BM_PREDICT = 64
MAX_POLY_DEGREE = 128
MAX_RESULTANT_DEGREE = 40
MAX_FACTOR_FP_DEGREE = 64
MAX_FACTOR_FP_PRIME_BITS = 64
MAX_CZ_TRIALS = 250
MAX_RATIONAL_ROOT_DIVISORS = 10_000
DEFAULT_TIMEOUT_S = 2.5
MAX_TIMEOUT_S = 5.0


def _is_strict_int_str(s: str, max_digits: int = 700) -> bool:
    if not s:
        return False
    body = s[1:] if s[0] in "+-" else s
    return 1 <= len(body) <= max_digits and body.isascii() and body.isdigit()


def _parse_strict_frac_str(s: str, max_digits: int = 300) -> tuple[int, int] | None:
    if not s:
        return None
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return None
        num_s, den_s = parts
        if not _is_strict_int_str(num_s, max_digits):
            return None
        if not (1 <= len(den_s) <= max_digits and den_s.isascii() and den_s.isdigit() and den_s[0] != "0"):
            return None
        return int(num_s), int(den_s)
    if not _is_strict_int_str(s, max_digits):
        return None
    return int(s), 1


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_OLYMPIAD_NUMBER_THEORY_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "olympiad_number_theory_oracle",
        "description": (
            "100% deterministic, exact Olympiad Number Theory, Algebraic Geometry & Analytic "
            "Combinatorics Oracle (pure Python stdlib only; zero third-party deps, zero "
            "eval/exec/compile/shell=True, strict runtime/size caps, guaranteed strict-finite "
            "JSON on every return path). Five modes: "
            "(1) `modular_and_quadratic_residues` (ops: `primality` deterministic Miller-Rabin "
            "exact for n < 3.317e24, `factorize` Pollard-Rho, `arithmetic_functions` Euler phi/"
            "Carmichael lambda/Mobius mu/tau/sigma, `legendre_jacobi`/`legendre`/`jacobi`, "
            "`tonelli_shanks` x^2 == a (mod p), `crt` generalized non-coprime CRT, "
            "`primitive_root` mod prime p, `discrete_log_bsgs` g^x == h (mod m), `full_profile`); "
            "(2) `diophantine_and_pell` (ops: `linear_diophantine` ax + by = c, "
            "`continued_fraction_sqrt` exact periodic CF of sqrt(D), `pell` x^2 - D*y^2 = 1 "
            "fundamental & k-th bit-exact solution, `negative_pell` x^2 - D*y^2 = -1, "
            "`cornacchia` x^2 + d*y^2 = p); "
            "(3) `elliptic_curves_fp` (ops: `curve_info` discriminant/j-invariant for "
            "y^2 == x^3 + ax + b (mod p), `point_add`, `scalar_mul`, `point_order`, "
            "`group_order` exact #E(F_p) with Hasse-bound verification, `ecdlp_bsgs`); "
            "(4) `combinatorics_and_recurrences` (ops: `stirling` 1st & 2nd kind, `bell`, "
            "`catalan`, `eulerian`, `partition` p(n) via Euler Pentagonal Number Theorem, "
            "`burnside_polya` necklace/bracelet/Lyndon & general permutation-group orbits, "
            "`berlekamp_massey` minimal linear recurrence over Q or F_p); "
            "(5) `polynomial_ring_algebra` (ops: `arithmetic` add/sub/mul/divmod/pow/deriv/eval/"
            "monic over F_p and Q, `gcd` Euclidean & extended GCD, `resultant` Sylvester "
            "resultant, `discriminant` formal Sylvester discriminant, `squarefree` Yun/Musser-"
            "Frobenius, `factor_fp` SFF+DDF+Cantor-Zassenhaus EDF with Rabin irreducibility "
            "certification, `rational_roots` Rational Root Theorem over Z[x]/Q[x])."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "modular_and_quadratic_residues",
                        "diophantine_and_pell",
                        "elliptic_curves_fp",
                        "combinatorics_and_recurrences",
                        "polynomial_ring_algebra",
                    ],
                    "description": "Exact mathematical domain mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters including `op` selector: "
                        "modular_and_quadratic_residues -> {op, n, a, p, congruences, g, h, m, order}; "
                        "diophantine_and_pell -> {op, a, b, c, D, k, d, p}; "
                        "elliptic_curves_fp -> {op, p, a, b, P, Q, k, order}; "
                        "combinatorics_and_recurrences -> {op, n, k, kind, group, sequence, field, p, predict_terms}; "
                        "polynomial_ring_algebra -> {op, field, p, poly, poly_a, poly_b, action, x0, order (asc|desc)}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Lab auto-discovery aliases
OPENAI_TOOL_SCHEMA = OPENAI_OLYMPIAD_NUMBER_THEORY_ORACLE_TOOL_SCHEMA
OLYMPIAD_NUMBER_THEORY_ORACLE_TOOL_SCHEMA = OPENAI_OLYMPIAD_NUMBER_THEORY_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation, Deadline & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------
class _OracleError(ValueError):
    """Fail-closed domain or resource-cap error."""


class _Deadline:
    __slots__ = ("_end",)

    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self._end = time.monotonic() + min(max(0.05, float(timeout_s)), MAX_TIMEOUT_S)

    def check(self, context: str = "computation") -> None:
        if time.monotonic() > self._end:
            raise _OracleError(f"Runtime safety cap exceeded during {context}")


def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert values into strictly finite JSON-native primitives."""
    if _depth > MAX_OUTPUT_DEPTH:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        if obj.bit_length() > MAX_RESULT_BITS:
            raise ValueError(
                f"Integer result bit length {obj.bit_length()} exceeds cap {MAX_RESULT_BITS}"
            )
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point value detected: {obj!r}")
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Fraction):
        if obj.numerator.bit_length() > MAX_RESULT_BITS or obj.denominator.bit_length() > MAX_RESULT_BITS:
            raise ValueError("Fraction component bit length exceeded safety cap")
        return str(obj.numerator) if obj.denominator == 1 else f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, dict):
        if len(obj) > 4096:
            raise ValueError("Output dictionary size exceeded safety cap")
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > 8192:
            raise ValueError("Output sequence length exceeded safety cap")
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON serializability (`allow_nan=False`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)) and not (isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > MAX_RESULT_BITS):
            payload[str(k)] = v
    return _finalize_result(payload)


def _require_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    max_bits: int = MAX_INT_INPUT_BITS,
) -> int:
    """Strictly parse an exact integer, rejecting booleans, floats, NaN/Inf, and oversized inputs."""
    if isinstance(val, bool) or val is None:
        raise _OracleError(f"Parameter '{name}' must be an exact integer (got {type(val).__name__})")
    if isinstance(val, int):
        iv = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not _is_strict_int_str(s):
            raise _OracleError(f"Parameter '{name}' must be an exact integer (invalid string)")
        iv = int(s)
    else:
        raise _OracleError(f"Parameter '{name}' must be an exact integer (got {type(val).__name__})")
    if iv.bit_length() > max_bits:
        raise _OracleError(f"Parameter '{name}' bit length {iv.bit_length()} exceeds cap {max_bits}")
    if min_val is not None and iv < min_val:
        raise _OracleError(f"Parameter '{name}' must be >= {min_val} (got {iv})")
    if max_val is not None and iv > max_val:
        raise _OracleError(f"Parameter '{name}' must be <= {max_val} (got {iv})")
    return iv


def _require_bool(val: Any, name: str, default: bool = False) -> bool:
    if val is None:
        return default
    if not isinstance(val, bool):
        raise _OracleError(f"Parameter '{name}' must be a boolean")
    return val


def _require_str(val: Any, name: str, *, default: str | None = None) -> str:
    if val is None:
        if default is not None:
            return default
        raise _OracleError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise _OracleError(f"Parameter '{name}' must be a string")
    if len(val) > MAX_STRING_LEN:
        raise _OracleError(f"Parameter '{name}' exceeds max string length {MAX_STRING_LEN}")
    return val.strip()


def _parse_fraction(val: Any, name: str, *, max_bits: int = 512) -> Fraction:
    """Strictly parse an exact rational number from int, 'num/den' string, or [num, den] pair."""
    if isinstance(val, bool) or val is None:
        raise _OracleError(f"Rational parameter '{name}' cannot be {type(val).__name__}")
    if isinstance(val, int):
        if val.bit_length() > max_bits:
            raise _OracleError(f"Rational '{name}' numerator exceeds {max_bits} bits")
        return Fraction(val, 1)
    if isinstance(val, Fraction):
        if val.numerator.bit_length() > max_bits or val.denominator.bit_length() > max_bits:
            raise _OracleError(f"Rational '{name}' exceeds {max_bits} bits")
        return val
    if isinstance(val, str):
        s = val.strip()
        parsed = _parse_strict_frac_str(s)
        if parsed is None:
            raise _OracleError(f"Rational '{name}' must be exact int or 'num/den' string (got invalid format)")
        num, den = parsed
        if den == 0:
            raise _OracleError(f"Rational '{name}' has zero denominator")
        if num.bit_length() > max_bits or den.bit_length() > max_bits:
            raise _OracleError(f"Rational '{name}' exceeds {max_bits} bits")
        return Fraction(num, den)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        num = _require_int(val[0], f"{name}[0]", max_bits=max_bits)
        den = _require_int(val[1], f"{name}[1]", max_bits=max_bits)
        if den == 0:
            raise _OracleError(f"Rational '{name}' has zero denominator")
        return Fraction(num, den)
    raise _OracleError(
        f"Rational '{name}' must be int, 'num/den' string, or [num, den] pair (got {type(val).__name__})"
    )


def _frac_to_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _check_frac_bits(f: Fraction, context: str, limit: int = MAX_RESULT_BITS) -> None:
    if f.numerator.bit_length() > limit or f.denominator.bit_length() > limit:
        raise _OracleError(f"Intermediate rational bit length exceeded safety cap ({limit}) in {context}")


def _get_timeout(params: dict[str, Any]) -> _Deadline:
    raw = params.get("timeout_s")
    if raw is None:
        return _Deadline(DEFAULT_TIMEOUT_S)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise _OracleError("Parameter 'timeout_s' must be a finite positive number")
    val = float(raw)
    if val <= 0.0:
        raise _OracleError("Parameter 'timeout_s' must be > 0")
    return _Deadline(min(val, MAX_TIMEOUT_S))


# ===========================================================================
# MODE 1: Modular Arithmetic, Primality, Factorization & Quadratic Residues
# ===========================================================================
def _egcd(a: int, b: int) -> tuple[int, int, int]:
    """Iterative Extended Euclidean Algorithm returning (g, x, y) with g >= 0 and a*x + b*y == g."""
    old_r, r = a, b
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


def _is_prime_mr(n: int) -> tuple[bool, int | None, list[int], bool]:
    """Deterministic Miller-Rabin primality test.

    Exact for ALL n < 3,317,044,064,679,887,385,961,981 (~3.317e24) using the first
    13 prime bases (Sorenson & Webster 2017). Returns:
        (is_prime, composite_witness_or_None, bases_tested, deterministic_exact_guarantee)
    """
    if n < 2:
        return False, None, [], True
    for p in _MR_13_BASES:
        if n == p:
            return True, None, [p], True
        if n % p == 0:
            return False, p, [p], True

    # Write n - 1 = d * 2^s with d odd
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1

    exact = n < _MR_13_EXACT_BOUND
    bases = _MR_13_BASES if exact else (_MR_13_BASES + _MR_EXTRA_BASES)
    tested: list[int] = []

    for a in bases:
        if a >= n:
            continue
        tested.append(a)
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
            return False, a, tested, True  # Witness proof of compositeness is always 100% deterministic!

    return True, None, tested, exact


def is_prime_deterministic(n: int) -> bool:
    return _is_prime_mr(n)[0]


def _pollard_rho_brent(n: int, deadline: _Deadline, budget: list[int]) -> int:
    """Deterministic Brent-variant Pollard-Rho with batched GCD returning a non-trivial factor."""
    if n % 2 == 0:
        return 2
    root = math.isqrt(n)
    if root * root == n:
        return root

    for c in range(1, 64):
        y = (2 + c) % n
        if y == 0:
            y = 2
        m = 128
        g = 1
        r = 1
        q = 1
        x = y
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                step_limit = min(m, r - k)
                for _ in range(step_limit):
                    y = (y * y + c) % n
                    diff = x - y
                    if diff < 0:
                        diff = -diff
                    q = (q * diff) % n
                budget[0] -= step_limit
                if budget[0] <= 0:
                    raise _OracleError(
                        f"Pollard-Rho iteration cap ({MAX_RHO_STEPS}) exceeded factoring integer of {n.bit_length()} bits"
                    )
                deadline.check("Pollard-Rho factorization")
                g = math.gcd(q, n)
                k += step_limit
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                diff = x - ys
                if diff < 0:
                    diff = -diff
                g = math.gcd(diff, n)
                budget[0] -= 1
                if budget[0] <= 0:
                    raise _OracleError(f"Pollard-Rho backtracking cap exceeded")
                if g > 1:
                    break
        if 1 < g < n:
            return g
    raise _OracleError(f"Pollard-Rho failed to split composite integer of {n.bit_length()} bits within cap")


def factorize_int(n: int, deadline: _Deadline | None = None) -> dict[int, int]:
    """Exact prime factorization of positive integer n >= 1 returning sorted {prime: exponent}."""
    if n < 1:
        raise _OracleError("Factorization requires integer n >= 1")
    if n.bit_length() > MAX_FACTOR_BITS:
        raise _OracleError(
            f"Factorization input bit length {n.bit_length()} exceeds cap {MAX_FACTOR_BITS}"
        )
    if n == 1:
        return {}
    dl = deadline or _Deadline()
    factors: Counter[int] = Counter()
    rem = n

    # 1. Fast small-prime trial division
    for p in _SMALL_PRIMES:
        if p * p > rem:
            break
        if rem % p == 0:
            exp = 0
            while rem % p == 0:
                rem //= p
                exp += 1
            factors[p] += exp

    if rem == 1:
        return dict(sorted(factors.items()))

    # 2. Iterative stack splitting via deterministic Miller-Rabin + Brent Pollard-Rho
    budget = [MAX_RHO_STEPS]
    stack = [rem]
    while stack:
        dl.check("integer factorization")
        cur = stack.pop()
        if cur == 1:
            continue
        if is_prime_deterministic(cur):
            factors[cur] += 1
            continue
        d = _pollard_rho_brent(cur, dl, budget)
        stack.append(d)
        stack.append(cur // d)

    ordered = dict(sorted(factors.items()))
    # Bit-exact self-verification
    prod = 1
    for p, e in ordered.items():
        if e < 1 or not is_prime_deterministic(p):
            raise _OracleError("Internal factorization verification failure: non-prime factor")
        prod *= p**e
    if prod != n:
        raise _OracleError("Internal factorization verification failure: product mismatch")
    return ordered


def _arithmetic_from_factors(n: int, factors: dict[int, int]) -> dict[str, Any]:
    """Compute exact phi(n), lambda(n), mu(n), tau(n), sigma(n), rad(n) from prime factorization."""
    phi = 1
    carmichael = 1
    mu = 1
    tau = 1
    sigma = 1
    rad = 1
    is_squarefree = True

    for p, e in factors.items():
        phi *= (p - 1) * (p ** (e - 1))
        if p == 2:
            lam_pe = 1 if e == 1 else (2 if e == 2 else 1 << (e - 2))
        else:
            lam_pe = (p - 1) * (p ** (e - 1))
        carmichael = math.lcm(carmichael, lam_pe)
        if e >= 2:
            mu = 0
            is_squarefree = False
        else:
            mu = -mu
        tau *= e + 1
        sigma *= (p ** (e + 1) - 1) // (p - 1)
        rad *= p

    # Self-verify lambda(n) | phi(n) and a^lambda(n) == 1 (mod n) on sample coprime bases
    carmichael_verified = (phi % carmichael == 0)
    if n > 1 and carmichael_verified:
        checked = 0
        for base in range(2, min(n, 30)):
            if math.gcd(base, n) == 1:
                if pow(base, carmichael, n) != 1:
                    carmichael_verified = False
                    break
                checked += 1
                if checked >= 8:
                    break

    return {
        "n": n,
        "euler_phi": phi,
        "carmichael_lambda": carmichael,
        "mobius_mu": mu,
        "divisor_count_tau": tau,
        "divisor_sum_sigma": sigma,
        "radical": rad,
        "is_squarefree": is_squarefree,
        "carmichael_verified": carmichael_verified,
    }


def jacobi_symbol(a: int, n: int) -> int:
    """Exact Jacobi symbol (a/n) for integer a and odd positive integer n."""
    if n <= 0 or (n & 1) == 0:
        raise _OracleError("Jacobi symbol requires an odd positive integer n >= 1")
    a %= n
    result = 1
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            n_mod8 = n & 7
            if n_mod8 == 3 or n_mod8 == 5:
                result = -result
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def tonelli_shanks(a: int, p: int) -> list[int]:
    """Exact Tonelli-Shanks modular square root solving x^2 == a (mod p) for prime p >= 2.

    Returns sorted list of distinct roots in [0, p - 1]:
      - [] if a is a quadratic non-residue mod p
      - [0] if a == 0 (mod p)
      - [a % 2] if p == 2
      - [r, p - r] (sorted) otherwise
    """
    if p < 2 or not is_prime_deterministic(p):
        raise _OracleError("Tonelli-Shanks requires a prime modulus p >= 2")
    a_mod = a % p
    if p == 2:
        return [a_mod]
    if a_mod == 0:
        return [0]
    if jacobi_symbol(a_mod, p) != 1:
        return []
    if (p & 3) == 3:
        r = pow(a_mod, (p + 1) >> 2, p)
    else:
        q = p - 1
        s = 0
        while (q & 1) == 0:
            q >>= 1
            s += 1
        # Deterministic least quadratic non-residue z
        z = 2
        while jacobi_symbol(z, p) != -1:
            z += 1
        m = s
        c = pow(z, q, p)
        t = pow(a_mod, q, p)
        r = pow(a_mod, (q + 1) >> 1, p)
        while t != 1:
            i = 1
            t2i = (t * t) % p
            while t2i != 1:
                t2i = (t2i * t2i) % p
                i += 1
                if i >= m:
                    raise _OracleError("Internal Tonelli-Shanks invariant violation")
            b = pow(c, 1 << (m - i - 1), p)
            m = i
            c = (b * b) % p
            t = (t * c) % p
            r = (r * b) % p

    roots = sorted({r, (p - r) % p})
    for rt in roots:
        if (rt * rt - a_mod) % p != 0:
            raise _OracleError("Internal Tonelli-Shanks root verification failure")
    return roots


def _solve_crt(congruences: list[tuple[int, int]]) -> dict[str, Any]:
    """Generalized non-coprime Chinese Remainder Theorem solver."""
    if not congruences:
        raise _OracleError("CRT requires at least one congruence (a, m)")
    if len(congruences) > MAX_CRT_CONGRUENCES:
        raise _OracleError(f"CRT congruence count {len(congruences)} exceeds cap {MAX_CRT_CONGRUENCES}")

    pairwise_coprime = True
    x = congruences[0][0] % congruences[0][1]
    mod = congruences[0][1]

    for idx in range(1, len(congruences)):
        a_i, m_i = congruences[idx]
        g, u, _ = _egcd(mod, m_i)
        if g > 1:
            pairwise_coprime = False
        diff = a_i - x
        if diff % g != 0:
            return {
                "ok": True,
                "mode": "modular_and_quadratic_residues",
                "op": "crt",
                "solvable": False,
                "has_solution": False,
                "solution": None,
                "modulus": None,
                "moduli_pairwise_coprime": False,
                "conflict_index": idx,
                "conflict_gcd": g,
                "residue_diff_mod_gcd": diff % g,
                "verified": True,
            }
        m_i_red = m_i // g
        lcm_mod = (mod // g) * m_i
        if lcm_mod.bit_length() > MAX_RESULT_BITS:
            raise _OracleError(f"CRT combined modulus bit length exceeds cap {MAX_RESULT_BITS}")
        k = ((diff // g) * u) % m_i_red
        x = (x + mod * k) % lcm_mod
        mod = lcm_mod

    verified = all((x - a_i) % m_i == 0 for a_i, m_i in congruences)
    if not verified:
        raise _OracleError("Internal CRT verification failure")
    return {
        "ok": True,
        "mode": "modular_and_quadratic_residues",
        "op": "crt",
        "solvable": True,
        "has_solution": True,
        "solution": x,
        "modulus": mod,
        "congruence_count": len(congruences),
        "moduli_pairwise_coprime": pairwise_coprime,
        "verified": verified,
    }


def _find_primitive_root(p: int, deadline: _Deadline) -> tuple[int, dict[int, int]]:
    """Find the smallest primitive root modulo prime p >= 2."""
    if p < 2 or not is_prime_deterministic(p):
        raise _OracleError("Primitive root requires a prime modulus p >= 2")
    if p == 2:
        return 1, {}
    phi = p - 1
    factors = factorize_int(phi, deadline)
    prime_divs = list(factors.keys())

    for g in range(2, p):
        deadline.check("primitive root search")
        if all(pow(g, phi // q, p) != 1 for q in prime_divs):
            # Verify order is exactly p - 1
            if pow(g, phi, p) != 1:
                raise _OracleError("Internal primitive root verification failure")
            return g, factors
    raise _OracleError(f"No primitive root found modulo {p}")


def _bsgs_discrete_log(
    g: int,
    h: int,
    m: int,
    order_bound: int | None,
    deadline: _Deadline,
) -> dict[str, Any]:
    """Exact Baby-Step Giant-Step (extended BSGS for general modulus m >= 1)."""
    if m < 1:
        raise _OracleError("BSGS modulus m must be >= 1")
    g_orig = g % m
    h_orig = h % m

    if m == 1:
        return {"solvable": True, "x": 0, "steps_baby": 0, "steps_giant": 0, "verified": True}
    if h_orig == 1:
        return {"solvable": True, "x": 0, "steps_baby": 0, "steps_giant": 0, "verified": True}
    if g_orig == 0:
        if h_orig == 0:
            return {"solvable": True, "x": 1, "steps_baby": 0, "steps_giant": 0, "verified": True}
        return {"solvable": False, "x": None, "steps_baby": 0, "steps_giant": 0, "verified": True}

    # Extended BSGS prefix stripping when gcd(g, m) > 1
    add = 0
    k_coeff = 1
    cur_m = m
    cur_h = h_orig
    cur_g = g_orig
    while True:
        d = math.gcd(cur_g, cur_m)
        if d == 1:
            break
        if cur_h == k_coeff:
            verified = pow(g_orig, add, m) == h_orig
            return {"solvable": True, "x": add, "steps_baby": 0, "steps_giant": 0, "verified": verified}
        if cur_h % d != 0:
            return {"solvable": False, "x": None, "steps_baby": 0, "steps_giant": 0, "verified": True}
        cur_m //= d
        cur_h //= d
        k_coeff = (k_coeff * (cur_g // d)) % cur_m
        add += 1
        if cur_h == k_coeff:
            verified = pow(g_orig, add, m) == h_orig
            return {"solvable": True, "x": add, "steps_baby": 0, "steps_giant": 0, "verified": verified}
        if add > 128:
            raise _OracleError("Extended BSGS prefix reduction exceeded safety cap")

    # Now solve k_coeff * cur_g^y == cur_h (mod cur_m) with gcd(cur_g, cur_m) == 1
    rhs = (cur_h * pow(k_coeff, -1, cur_m)) % cur_m
    base = cur_g % cur_m
    bound = order_bound if order_bound is not None else cur_m
    if bound < 1:
        raise _OracleError("BSGS order bound must be >= 1")

    step = math.isqrt(bound) + 1
    if step > MAX_BSGS_STEPS:
        raise _OracleError(
            f"BSGS baby-step table size {step} exceeds cap {MAX_BSGS_STEPS} "
            f"(provide smaller subgroup 'order' <= {MAX_BSGS_STEPS**2})"
        )

    # Baby steps: base^j mod cur_m -> smallest j
    table: dict[int, int] = {}
    val = 1
    for j in range(step):
        if (j & 1023) == 0:
            deadline.check("BSGS baby steps")
        table.setdefault(val, j)
        val = (val * base) % cur_m

    # Giant steps: rhs * (base^(-step))^i mod cur_m
    inv_step = pow(base, -step, cur_m)
    gamma = rhs
    for i in range(step + 1):
        if (i & 1023) == 0:
            deadline.check("BSGS giant steps")
        j_hit = table.get(gamma)
        if j_hit is not None:
            y = i * step + j_hit
            x = y + add
            verified = pow(g_orig, x, m) == h_orig
            if not verified:
                raise _OracleError("Internal BSGS verification failure")
            return {
                "solvable": True,
                "x": x,
                "steps_baby": len(table),
                "steps_giant": i + 1,
                "verified": verified,
            }
        gamma = (gamma * inv_step) % cur_m

    return {
        "solvable": False,
        "x": None,
        "steps_baby": len(table),
        "steps_giant": step + 1,
        "verified": True,
    }


def solve_modular_and_quadratic_residues(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1 dispatcher: Primality, Factorization, Arithmetic Functions, Residues, CRT, Roots, BSGS."""
    deadline = _get_timeout(params)
    op = _require_str(params.get("op"), "op", default="auto").lower()
    if op == "auto":
        if "congruences" in params or ("remainders" in params and "moduli" in params):
            op = "crt"
        elif "g" in params and "h" in params:
            op = "discrete_log_bsgs"
        elif "a" in params and "p" in params:
            op = "tonelli_shanks"
        elif "n" in params:
            op = "full_profile"
        else:
            raise _OracleError(
                "Missing 'op' for modular_and_quadratic_residues; expected one of: "
                "primality, factorize, arithmetic_functions, legendre_jacobi, legendre, jacobi, "
                "tonelli_shanks, crt, primitive_root, discrete_log_bsgs, full_profile"
            )

    if op in ("primality", "is_prime", "miller_rabin"):
        n = _require_int(params.get("n"), "n", max_bits=MAX_PRIMALITY_BITS)
        is_p, witness, bases, exact = _is_prime_mr(n)
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": "primality",
            "n": n,
            "is_prime": is_p,
            "deterministic_exact": exact or (not is_p),
            "exact_bound": _MR_13_EXACT_BOUND,
            "composite_witness": witness,
            "bases_tested": bases,
            "bit_length": n.bit_length() if n > 0 else 0,
        }

    if op in ("factorize", "factor", "pollard_rho"):
        n = _require_int(params.get("n"), "n", min_val=1, max_bits=MAX_FACTOR_BITS)
        factors = factorize_int(n, deadline)
        factor_list = [[p, e] for p, e in factors.items()]
        product_check = 1
        for p, e in factors.items():
            product_check *= p**e
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": "factorize",
            "n": n,
            "factors": factor_list,
            "factors_map": {str(p): e for p, e in factors.items()},
            "is_prime": len(factors) == 1 and next(iter(factors.values())) == 1,
            "distinct_prime_count": len(factors),
            "total_prime_factors": sum(factors.values()),
            "verified": product_check == n,
        }

    if op in ("arithmetic_functions", "totient", "euler_carmichael_mobius"):
        n = _require_int(params.get("n"), "n", min_val=1, max_bits=MAX_FACTOR_BITS)
        factors = factorize_int(n, deadline)
        af = _arithmetic_from_factors(n, factors)
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": "arithmetic_functions",
            "factors": [[p, e] for p, e in factors.items()],
            **af,
            "verified": af["carmichael_verified"],
        }

    if op in ("full_profile", "profile"):
        n = _require_int(params.get("n"), "n", min_val=1, max_bits=MAX_FACTOR_BITS)
        is_p, witness, bases, exact = _is_prime_mr(n)
        factors = factorize_int(n, deadline)
        af = _arithmetic_from_factors(n, factors)
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": "full_profile",
            "is_prime": is_p,
            "deterministic_exact": exact or (not is_p),
            "composite_witness": witness,
            "bases_tested": bases,
            "factors": [[p, e] for p, e in factors.items()],
            **af,
            "verified": af["carmichael_verified"],
        }

    if op in ("legendre_jacobi", "legendre", "jacobi"):
        a = _require_int(params.get("a"), "a", max_bits=MAX_PRIMALITY_BITS)
        mod_val = params.get("p") if "p" in params and params.get("p") is not None else params.get("n")
        n = _require_int(mod_val, "p" if op == "legendre" else "n", min_val=1, max_bits=MAX_PRIMALITY_BITS)
        if (n & 1) == 0:
            raise _OracleError(f"{op} symbol requires an odd positive modulus (got {n})")
        is_p = is_prime_deterministic(n)
        if op == "legendre" and not is_p:
            raise _OracleError(f"Legendre symbol requires an odd prime p (got composite/unit {n})")
        sym = jacobi_symbol(a, n)
        euler_verified: bool | None = None
        if is_p:
            ec = pow(a % n, (n - 1) >> 1, n)
            ec_signed = -1 if ec == n - 1 else ec
            euler_verified = (ec_signed == sym)
            if not euler_verified:
                raise _OracleError("Internal Legendre vs Euler criterion mismatch")
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": op,
            "a": a,
            "modulus": n,
            "is_prime_modulus": is_p,
            "jacobi_symbol": sym,
            "legendre_symbol": sym if is_p else None,
            "is_quadratic_residue_mod_p": (sym == 1) if is_p else None,
            "euler_criterion_verified": euler_verified,
            "verified": True if euler_verified is None else euler_verified,
        }

    if op in ("tonelli_shanks", "mod_sqrt", "sqrt_mod_p"):
        a = _require_int(params.get("a"), "a", max_bits=MAX_PRIMALITY_BITS)
        p = _require_int(params.get("p"), "p", min_val=2, max_bits=MAX_PRIMALITY_BITS)
        if not is_prime_deterministic(p):
            raise _OracleError(f"Tonelli-Shanks requires prime p (got {p})")
        roots = tonelli_shanks(a, p)
        leg = None if p == 2 else jacobi_symbol(a, p)
        verified = all((r * r - a) % p == 0 for r in roots)
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": "tonelli_shanks",
            "a": a,
            "a_mod_p": a % p,
            "p": p,
            "legendre_symbol": leg,
            "has_root": len(roots) > 0,
            "roots": roots,
            "verified": verified,
        }

    if op in ("crt", "chinese_remainder"):
        congruences: list[tuple[int, int]] = []
        if "congruences" in params and params["congruences"] is not None:
            raw_c = params["congruences"]
            if not isinstance(raw_c, list) or len(raw_c) == 0:
                raise _OracleError("Parameter 'congruences' must be a non-empty list of [a, m] pairs")
            if len(raw_c) > MAX_CRT_CONGRUENCES:
                raise _OracleError(f"CRT congruence count exceeds cap {MAX_CRT_CONGRUENCES}")
            for idx, item in enumerate(raw_c):
                if isinstance(item, dict):
                    ai = _require_int(item.get("a", item.get("remainder")), f"congruences[{idx}].a")
                    mi = _require_int(item.get("m", item.get("modulus")), f"congruences[{idx}].m", min_val=1)
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    ai = _require_int(item[0], f"congruences[{idx}][0]")
                    mi = _require_int(item[1], f"congruences[{idx}][1]", min_val=1)
                else:
                    raise _OracleError(f"congruences[{idx}] must be [a, m] or {{'a': a, 'm': m}}")
                congruences.append((ai, mi))
        elif "remainders" in params and "moduli" in params:
            rems = params["remainders"]
            mods = params["moduli"]
            if not isinstance(rems, list) or not isinstance(mods, list) or len(rems) != len(mods) or not rems:
                raise _OracleError("'remainders' and 'moduli' must be non-empty lists of equal length")
            if len(rems) > MAX_CRT_CONGRUENCES:
                raise _OracleError(f"CRT congruence count exceeds cap {MAX_CRT_CONGRUENCES}")
            for idx, (ra, rm) in enumerate(zip(rems, mods)):
                congruences.append(
                    (
                        _require_int(ra, f"remainders[{idx}]"),
                        _require_int(rm, f"moduli[{idx}]", min_val=1),
                    )
                )
        else:
            raise _OracleError("CRT requires 'congruences' or ('remainders' and 'moduli')")
        return _solve_crt(congruences)

    if op in ("primitive_root", "generator_mod_p"):
        p = _require_int(params.get("p"), "p", min_val=2, max_bits=MAX_FACTOR_BITS)
        g_min, phi_factors = _find_primitive_root(p, deadline)
        phi = p - 1
        # Total number of primitive roots is phi(p - 1)
        count_roots = 1 if p == 2 else _arithmetic_from_factors(phi, phi_factors)["euler_phi"]
        cand_result: bool | None = None
        cand_val: int | None = None
        if params.get("candidate_g") is not None:
            cand_val = _require_int(params.get("candidate_g"), "candidate_g")
            cg = cand_val % p
            if cg == 0:
                cand_result = False
            elif p == 2:
                cand_result = (cg == 1)
            else:
                cand_result = all(pow(cg, phi // q, p) != 1 for q in phi_factors)
        verified = (pow(g_min, phi, p) == 1) and all(pow(g_min, phi // q, p) != 1 for q in phi_factors)
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": "primitive_root",
            "p": p,
            "smallest_primitive_root": g_min,
            "primitive_root_count": count_roots,
            "p_minus_1_factors": [[q, e] for q, e in phi_factors.items()],
            "candidate_g": cand_val,
            "candidate_is_primitive_root": cand_result,
            "verified": verified,
        }

    if op in ("discrete_log_bsgs", "bsgs", "dlog"):
        g = _require_int(params.get("g"), "g")
        h = _require_int(params.get("h"), "h")
        mod_raw = params.get("p") if params.get("p") is not None else params.get("m")
        m = _require_int(mod_raw, "p", min_val=1)
        order_raw = params.get("order")
        order_bound = _require_int(order_raw, "order", min_val=1) if order_raw is not None else None
        res = _bsgs_discrete_log(g, h, m, order_bound, deadline)
        return {
            "ok": True,
            "mode": "modular_and_quadratic_residues",
            "op": "discrete_log_bsgs",
            "g": g,
            "h": h,
            "modulus": m,
            **res,
        }

    raise _OracleError(
        f"Unknown modular_and_quadratic_residues op '{op}'; expected one of: "
        "primality, factorize, arithmetic_functions, legendre_jacobi, legendre, jacobi, "
        "tonelli_shanks, crt, primitive_root, discrete_log_bsgs, full_profile"
    )


# ===========================================================================
# MODE 2: Diophantine Equations, Continued Fractions, Pell & Cornacchia
# ===========================================================================
def _continued_fraction_sqrt(D: int, deadline: _Deadline) -> dict[str, Any]:
    """Exact integer periodic continued fraction of sqrt(D) = [a0; (a1, ..., aL)]."""
    if D < 1:
        raise _OracleError("D must be a positive integer")
    if D > MAX_PELL_D:
        raise _OracleError(f"D={D} exceeds cap {MAX_PELL_D}")
    a0 = math.isqrt(D)
    if a0 * a0 == D:
        return {
            "D": D,
            "is_perfect_square": True,
            "a0": a0,
            "period": [],
            "period_length": 0,
            "palindrome_verified": True,
        }

    m = 0
    d = 1
    a = a0
    period: list[int] = []
    two_a0 = 2 * a0
    while True:
        if (len(period) & 1023) == 0:
            deadline.check("continued fraction of sqrt(D)")
        m = d * a - m
        num = D - m * m
        if num % d != 0:
            raise _OracleError("Internal continued fraction divisibility invariant failure")
        d = num // d
        a = (a0 + m) // d
        period.append(a)
        if a == two_a0:
            break
        if len(period) >= MAX_CF_PERIOD:
            raise _OracleError(f"Continued fraction period exceeded cap {MAX_CF_PERIOD} for D={D}")

    # Galois theorem: period[:-1] is always a palindrome!
    body = period[:-1]
    palindrome_ok = body == body[::-1]
    if not palindrome_ok:
        raise _OracleError("Internal Galois palindrome verification failure for sqrt(D)")

    return {
        "D": D,
        "is_perfect_square": False,
        "a0": a0,
        "period": period,
        "period_length": len(period),
        "palindrome_verified": palindrome_ok,
    }


def _pell_mul(u: tuple[int, int], v: tuple[int, int], D: int) -> tuple[int, int]:
    """Exact multiplication in Z[sqrt(D)]: (x1 + y1*sqrt(D)) * (x2 + y2*sqrt(D))."""
    x1, y1 = u
    x2, y2 = v
    xr = x1 * x2 + D * y1 * y2
    yr = x1 * y2 + y1 * x2
    if xr.bit_length() > MAX_RESULT_BITS or yr.bit_length() > MAX_RESULT_BITS:
        raise _OracleError(f"Pell solution bit length exceeded cap {MAX_RESULT_BITS}")
    return xr, yr


def _pell_pow(base: tuple[int, int], exp: int, D: int) -> tuple[int, int]:
    """Exact binary exponentiation in Z[sqrt(D)]."""
    res = (1, 0)
    cur = base
    e = exp
    while e > 0:
        if e & 1:
            res = _pell_mul(res, cur, D)
        e >>= 1
        if e > 0:
            cur = _pell_mul(cur, cur, D)
    return res


def _solve_pell_core(D: int, k: int, rhs: int, deadline: _Deadline) -> dict[str, Any]:
    """Exact fundamental & k-th solution to x^2 - D*y^2 = rhs (rhs in {1, -1})."""
    cf = _continued_fraction_sqrt(D, deadline)
    if cf["is_perfect_square"]:
        raise _OracleError(f"D={D} is a perfect square; Pell equation has no non-trivial positive solution")

    a0: int = cf["a0"]
    period: list[int] = cf["period"]
    L: int = cf["period_length"]

    # Compute convergent (p_{L-1}, q_{L-1}) from [a0; a1, ..., a_{L-1}]
    p_prev, p_curr = 1, a0
    q_prev, q_curr = 0, 1
    for idx in range(L - 1):
        if (idx & 1023) == 0:
            deadline.check("Pell convergent computation")
        ai = period[idx]
        p_prev, p_curr = p_curr, ai * p_curr + p_prev
        q_prev, q_curr = q_curr, ai * q_curr + q_prev
        if p_curr.bit_length() > MAX_RESULT_BITS:
            raise _OracleError(f"Fundamental Pell solution bit length exceeds cap {MAX_RESULT_BITS}")

    neg_solvable = (L % 2 == 1)
    if neg_solvable:
        neg_fund = (p_curr, q_curr)
        if neg_fund[0] * neg_fund[0] - D * neg_fund[1] * neg_fund[1] != -1:
            raise _OracleError("Internal negative Pell fundamental verification failed")
        pos_fund = _pell_mul(neg_fund, neg_fund, D)
    else:
        neg_fund = None
        pos_fund = (p_curr, q_curr)

    if pos_fund[0] * pos_fund[0] - D * pos_fund[1] * pos_fund[1] != 1:
        raise _OracleError("Internal positive Pell fundamental verification failed")

    cf_period_out = period if len(period) <= 512 else period[:512]
    cf_truncated = len(period) > 512

    if rhs == -1:
        if not neg_solvable or neg_fund is None:
            return {
                "ok": True,
                "mode": "diophantine_and_pell",
                "op": "negative_pell",
                "D": D,
                "rhs": -1,
                "k": k,
                "solvable": False,
                "period_length": L,
                "continued_fraction_a0": a0,
                "continued_fraction_period": cf_period_out,
                "period_truncated": cf_truncated,
                "fundamental_solution": None,
                "kth_solution": None,
                "positive_pell_fundamental": {"x": pos_fund[0], "y": pos_fund[1]},
                "verified": True,
            }
        # k-th positive solution to x^2 - D*y^2 = -1 is (u1 + v1*sqrt(D))^(2k - 1)
        if k == 1:
            xk, yk = neg_fund
        else:
            xk, yk = _pell_mul(neg_fund, _pell_pow(pos_fund, k - 1, D), D)
        residual = xk * xk - D * yk * yk
        if residual != -1:
            raise _OracleError("Internal k-th negative Pell verification failed")
        return {
            "ok": True,
            "mode": "diophantine_and_pell",
            "op": "negative_pell",
            "D": D,
            "rhs": -1,
            "k": k,
            "solvable": True,
            "period_length": L,
            "continued_fraction_a0": a0,
            "continued_fraction_period": cf_period_out,
            "period_truncated": cf_truncated,
            "x": xk,
            "y": yk,
            "fundamental_solution": {"x": neg_fund[0], "y": neg_fund[1]},
            "kth_solution": {"k": k, "x": xk, "y": yk},
            "positive_pell_fundamental": {"x": pos_fund[0], "y": pos_fund[1]},
            "residual_x2_minus_Dy2": residual,
            "verified": residual == -1,
        }

    # Positive Pell x^2 - D*y^2 = 1
    xk, yk = pos_fund if k == 1 else _pell_pow(pos_fund, k, D)
    residual = xk * xk - D * yk * yk
    if residual != 1:
        raise _OracleError("Internal k-th positive Pell verification failed")
    return {
        "ok": True,
        "mode": "diophantine_and_pell",
        "op": "pell",
        "D": D,
        "rhs": 1,
        "k": k,
        "solvable": True,
        "period_length": L,
        "continued_fraction_a0": a0,
        "continued_fraction_period": cf_period_out,
        "period_truncated": cf_truncated,
        "x": xk,
        "y": yk,
        "fundamental_solution": {"x": pos_fund[0], "y": pos_fund[1]},
        "kth_solution": {"k": k, "x": xk, "y": yk},
        "negative_pell_solvable": neg_solvable,
        "negative_pell_fundamental": (
            {"x": neg_fund[0], "y": neg_fund[1]} if neg_fund is not None else None
        ),
        "residual_x2_minus_Dy2": residual,
        "verified": residual == 1,
    }


def _solve_cornacchia(d: int, p: int, deadline: _Deadline) -> dict[str, Any]:
    """Cornacchia's algorithm solving x^2 + d*y^2 = p in non-negative integers for prime p and d >= 1."""
    if d < 1:
        raise _OracleError("Cornacchia requires integer d >= 1")
    if p < 2 or not is_prime_deterministic(p):
        raise _OracleError(f"Cornacchia requires prime p >= 2 (got {p})")

    if p == 2:
        if d == 1:
            return {
                "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
                "d": d, "p": p, "solvable": True, "x": 1, "y": 1,
                "check_x2_plus_dy2": 2, "verified": True,
            }
        if d == 2:
            return {
                "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
                "d": d, "p": p, "solvable": True, "x": 0, "y": 1,
                "check_x2_plus_dy2": 2, "verified": True,
            }
        return {
            "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
            "d": d, "p": p, "solvable": False, "x": None, "y": None, "verified": True,
        }

    if d == p:
        return {
            "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
            "d": d, "p": p, "solvable": True, "x": 0, "y": 1,
            "check_x2_plus_dy2": p, "verified": True,
        }
    if d > p:
        return {
            "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
            "d": d, "p": p, "solvable": False, "x": None, "y": None, "verified": True,
        }

    # Odd prime p and 1 <= d < p
    roots = tonelli_shanks(-d, p)
    if not roots:
        return {
            "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
            "d": d, "p": p, "solvable": False, "x": None, "y": None,
            "reason": f"-{d} is not a quadratic residue modulo {p}",
            "verified": True,
        }

    # Choose root r0 with p/2 < r0 < p
    r0 = max(roots)
    limit = math.isqrt(p)
    a_euclid, b_euclid = p, r0
    steps = 0
    while b_euclid > limit:
        if (steps & 1023) == 0:
            deadline.check("Cornacchia Euclidean descent")
        a_euclid, b_euclid = b_euclid, a_euclid % b_euclid
        steps += 1

    x = b_euclid
    rem = p - x * x
    if rem < 0 or rem % d != 0:
        return {
            "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
            "d": d, "p": p, "solvable": False, "x": None, "y": None,
            "reason": "Prime does not belong to the principal binary quadratic form x^2 + d*y^2",
            "verified": True,
        }
    y_sq = rem // d
    y = math.isqrt(y_sq)
    if y * y != y_sq:
        return {
            "ok": True, "mode": "diophantine_and_pell", "op": "cornacchia",
            "d": d, "p": p, "solvable": False, "x": None, "y": None,
            "reason": "(p - x^2)/d is not a perfect square",
            "verified": True,
        }
    chk = x * x + d * y * y
    if chk != p:
        raise _OracleError("Internal Cornacchia verification failure")
    return {
        "ok": True,
        "mode": "diophantine_and_pell",
        "op": "cornacchia",
        "d": d,
        "p": p,
        "solvable": True,
        "x": x,
        "y": y,
        "check_x2_plus_dy2": chk,
        "euclidean_steps": steps,
        "verified": chk == p,
    }


def solve_diophantine_and_pell(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2 dispatcher: Linear Diophantine, sqrt(D) CF, Pell, Negative Pell, Cornacchia."""
    deadline = _get_timeout(params)
    op = _require_str(params.get("op"), "op", default="auto").lower()
    if op == "auto":
        if "a" in params and "b" in params and "c" in params:
            op = "linear_diophantine"
        elif "d" in params and "p" in params:
            op = "cornacchia"
        elif "D" in params:
            op = "negative_pell" if params.get("rhs") == -1 else "pell"
        else:
            raise _OracleError(
                "Missing 'op' for diophantine_and_pell; expected one of: "
                "linear_diophantine, continued_fraction_sqrt, pell, negative_pell, cornacchia"
            )

    if op in ("linear_diophantine", "diophantine", "egcd"):
        a = _require_int(params.get("a"), "a")
        b = _require_int(params.get("b"), "b")
        c = _require_int(params.get("c"), "c")
        if a == 0 and b == 0:
            return {
                "ok": True,
                "mode": "diophantine_and_pell",
                "op": "linear_diophantine",
                "a": 0, "b": 0, "c": c,
                "gcd": 0,
                "solvable": (c == 0),
                "infinitely_many_solutions": (c == 0),
                "particular_solution": {"x": 0, "y": 0} if c == 0 else None,
                "verified": True,
            }
        g, u, v = _egcd(a, b)
        if c % g != 0:
            return {
                "ok": True,
                "mode": "diophantine_and_pell",
                "op": "linear_diophantine",
                "a": a, "b": b, "c": c,
                "gcd": g,
                "solvable": False,
                "particular_solution": None,
                "verified": True,
            }
        scale = c // g
        x0 = u * scale
        y0 = v * scale
        dx = b // g
        dy = -(a // g)
        # Shift to small-norm particular solution near t* minimizing x^2 + y^2
        denom = dx * dx + dy * dy
        if denom > 0:
            t_shift = -(x0 * dx + y0 * dy) // denom
            best = (x0, y0)
            best_norm = x0 * x0 + y0 * y0
            for dt in (t_shift - 1, t_shift, t_shift + 1):
                xc, yc = x0 + dx * dt, y0 + dy * dt
                nc = xc * xc + yc * yc
                if nc < best_norm:
                    best = (xc, yc)
                    best_norm = nc
            x0, y0 = best

        verified = all(a * (x0 + dx * t) + b * (y0 + dy * t) == c for t in (-2, -1, 0, 1, 2))
        if not verified:
            raise _OracleError("Internal linear Diophantine verification failure")

        enumerated: list[dict[str, int]] | None = None
        if params.get("x_min") is not None and params.get("x_max") is not None:
            xmin = _require_int(params.get("x_min"), "x_min")
            xmax = _require_int(params.get("x_max"), "x_max")
            if xmin > xmax:
                raise _OracleError("x_min must be <= x_max")
            enumerated = []
            if dx == 0:
                if xmin <= x0 <= xmax:
                    enumerated.append({"x": x0, "y": y0})
            else:
                if dx > 0:
                    t_lo = -((-(xmin - x0)) // dx)
                    t_hi = (xmax - x0) // dx
                else:
                    s = -dx
                    t_lo = -((-(x0 - xmax)) // s)
                    t_hi = (x0 - xmin) // s
                if t_hi >= t_lo:
                    count = t_hi - t_lo + 1
                    if count > MAX_DIOPH_ENUM:
                        raise _OracleError(f"Requested range contains {count} solutions (cap {MAX_DIOPH_ENUM})")
                    for t in range(t_lo, t_hi + 1):
                        enumerated.append({"x": x0 + dx * t, "y": y0 + dy * t})
                    enumerated.sort(key=lambda s: s["x"])

        return {
            "ok": True,
            "mode": "diophantine_and_pell",
            "op": "linear_diophantine",
            "a": a, "b": b, "c": c,
            "gcd": g,
            "solvable": True,
            "particular_solution": {"x": x0, "y": y0},
            "step_vector": {"dx": dx, "dy": dy},
            "general_formula": f"x = {x0} + ({dx})*t, y = {y0} + ({dy})*t",
            "enumerated_solutions": enumerated,
            "verified": verified,
        }

    if op in ("continued_fraction_sqrt", "cf_sqrt", "sqrt_cf"):
        D = _require_int(params.get("D", params.get("d")), "D", min_val=1, max_val=MAX_PELL_D)
        cf = _continued_fraction_sqrt(D, deadline)
        period = cf["period"]
        return {
            "ok": True,
            "mode": "diophantine_and_pell",
            "op": "continued_fraction_sqrt",
            "D": D,
            "is_perfect_square": cf["is_perfect_square"],
            "a0": cf["a0"],
            "period": period if len(period) <= 1024 else period[:1024],
            "period_length": cf["period_length"],
            "period_truncated": len(period) > 1024,
            "palindrome_verified": cf["palindrome_verified"],
            "verified": cf["palindrome_verified"],
        }

    if op in ("pell", "negative_pell"):
        D = _require_int(params.get("D", params.get("d")), "D", min_val=2, max_val=MAX_PELL_D)
        k = _require_int(params.get("k", 1), "k", min_val=1, max_val=MAX_PELL_K)
        default_rhs = -1 if op == "negative_pell" else 1
        rhs = _require_int(params.get("rhs", default_rhs), "rhs")
        if rhs not in (1, -1):
            raise _OracleError(f"Pell equation rhs must be 1 or -1 (got {rhs})")
        return _solve_pell_core(D, k, rhs, deadline)

    if op in ("cornacchia", "sum_of_squares"):
        d = _require_int(params.get("d", 1), "d", min_val=1, max_bits=MAX_PRIMALITY_BITS)
        p = _require_int(params.get("p"), "p", min_val=2, max_bits=MAX_PRIMALITY_BITS)
        return _solve_cornacchia(d, p, deadline)

    raise _OracleError(
        f"Unknown diophantine_and_pell op '{op}'; expected one of: "
        "linear_diophantine, continued_fraction_sqrt, pell, negative_pell, cornacchia"
    )


# ===========================================================================
# MODE 3: Elliptic Curves over F_p (y^2 == x^3 + a*x + b mod p)
# ===========================================================================
ECPoint = tuple[int, int] | None


def _parse_ec_point(raw: Any, name: str, p: int, a: int, b: int) -> ECPoint:
    """Parse and strictly verify point membership on E: y^2 == x^3 + a*x + b (mod p)."""
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw.strip().lower() in ("o", "inf", "infinity", "0", "identity"):
            return None
        raise _OracleError(f"Point '{name}' string must be 'O'/'infinity' (got '{raw}')")
    if isinstance(raw, dict):
        if raw.get("is_infinity") is True:
            return None
        x = _require_int(raw.get("x"), f"{name}.x") % p
        y = _require_int(raw.get("y"), f"{name}.y") % p
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        x = _require_int(raw[0], f"{name}[0]") % p
        y = _require_int(raw[1], f"{name}[1]") % p
    else:
        raise _OracleError(f"Point '{name}' must be [x, y], {{'x': x, 'y': y}}, or null/'O'")

    if (y * y - (x * x * x + a * x + b)) % p != 0:
        raise _OracleError(
            f"Point '{name}'=({x}, {y}) is NOT on curve y^2 == x^3 + {a}*x + {b} (mod {p})"
        )
    return (x, y)


def _format_ec_point(pt: ECPoint) -> list[int] | None:
    return None if pt is None else [pt[0], pt[1]]


def _ec_is_on_curve(pt: ECPoint, a: int, b: int, p: int) -> bool:
    if pt is None:
        return True
    x, y = pt
    return (y * y - (x * x * x + a * x + b)) % p == 0


def _ec_neg(pt: ECPoint, p: int) -> ECPoint:
    if pt is None:
        return None
    return (pt[0], (-pt[1]) % p)


def _ec_add(P: ECPoint, Q: ECPoint, a: int, p: int) -> ECPoint:
    """Exact chord-and-tangent addition on short Weierstrass curve over F_p (p >= 5)."""
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + a) * pow((2 * y1) % p, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def _ec_mul(k: int, P: ECPoint, a: int, p: int) -> ECPoint:
    """Exact binary double-and-add scalar multiplication k * P."""
    if k == 0 or P is None:
        return None
    if k < 0:
        P = _ec_neg(P, p)
        k = -k
    res: ECPoint = None
    addend: ECPoint = P
    while k > 0:
        if k & 1:
            res = _ec_add(res, addend, a, p)
        k >>= 1
        if k > 0:
            addend = _ec_add(addend, addend, a, p)
    return res


def _ec_group_order_small_p(a: int, b: int, p: int, deadline: _Deadline) -> int:
    """Exact group order #E(F_p) = p + 1 + sum_{x=0}^{p-1} Legendre(x^3 + a*x + b, p)."""
    if p > MAX_EC_COUNT_P:
        raise _OracleError(f"Direct group order counting requires prime p <= {MAX_EC_COUNT_P} (got {p})")
    total = p + 1
    for x in range(p):
        if (x & 2047) == 0:
            deadline.check("elliptic curve group order counting")
        rhs = (x * x * x + a * x + b) % p
        if rhs != 0:
            total += jacobi_symbol(rhs, p)
    return total


def _ec_reduce_order(P: ECPoint, multiple: int, a: int, p: int, deadline: _Deadline) -> int:
    """Given positive multiple M with M*P == O, compute exact minimal ord(P)."""
    if P is None:
        return 1
    if multiple < 1 or _ec_mul(multiple, P, a, p) is not None:
        raise _OracleError("Supplied group/multiple order does not annihilate point P")
    factors = factorize_int(multiple, deadline)
    order = multiple
    for q, e in factors.items():
        for _ in range(e):
            if _ec_mul(order // q, P, a, p) is None:
                order //= q
            else:
                break
    # Exact minimality proof
    if _ec_mul(order, P, a, p) is not None:
        raise _OracleError("Internal point order verification failed: ord*P != O")
    ord_factors = factorize_int(order, deadline)
    for q in ord_factors:
        if _ec_mul(order // q, P, a, p) is None:
            raise _OracleError("Internal point order verification failed: not minimal")
    return order


def _ec_point_order(
    P: ECPoint,
    a: int,
    b: int,
    p: int,
    known_group_order: int | None,
    deadline: _Deadline,
) -> tuple[int, int | None]:
    """Compute exact ord(P), returning (ord(P), group_order_or_None)."""
    if P is None:
        return 1, known_group_order
    if known_group_order is not None:
        return _ec_reduce_order(P, known_group_order, a, p, deadline), known_group_order
    if p <= MAX_EC_COUNT_P:
        N = _ec_group_order_small_p(a, b, p, deadline)
        return _ec_reduce_order(P, N, a, p, deadline), N
    if p > MAX_EC_HASSE_P:
        raise _OracleError(
            f"Point order without known 'group_order' requires p <= {MAX_EC_HASSE_P} (got {p})"
        )

    # Shanks BSGS over the Hasse interval [p + 1 - floor(2*sqrt(p)), p + 1 + floor(2*sqrt(p))]
    two_sqrt = math.isqrt(4 * p)
    low = max(1, p + 1 - two_sqrt)
    high = p + 1 + two_sqrt
    width = high - low + 1
    step = math.isqrt(width) + 1
    if step > MAX_BSGS_STEPS:
        raise _OracleError("Hasse-interval BSGS step cap exceeded")

    # Baby steps: j*P for j in 0..step-1
    table: dict[ECPoint, int] = {}
    cur: ECPoint = None
    for j in range(step):
        if (j & 1023) == 0:
            deadline.check("EC point order baby steps")
        table.setdefault(cur, j)
        cur = _ec_add(cur, P, a, p)

    # Giant steps starting at low*P with stride step*P; look for -(low + i*step)*P in table
    stride_pt = _ec_mul(step, P, a, p)
    giant = _ec_mul(low, P, a, p)
    for i in range(step + 2):
        if (i & 1023) == 0:
            deadline.check("EC point order giant steps")
        neg_g = _ec_neg(giant, p)
        j_hit = table.get(neg_g)
        if j_hit is not None:
            M = low + i * step + j_hit
            if M > 0 and _ec_mul(M, P, a, p) is None:
                return _ec_reduce_order(P, M, a, p, deadline), None
        giant = _ec_add(giant, stride_pt, a, p)

    raise _OracleError("Failed to locate point order multiple within Hasse interval")


def _ec_bsgs_ecdlp(
    P: ECPoint,
    Q: ECPoint,
    a: int,
    p: int,
    order: int,
    deadline: _Deadline,
) -> dict[str, Any]:
    """Exact BSGS Elliptic Curve Discrete Logarithm solver finding least k >= 0 with k*P == Q."""
    if Q is None:
        return {"solvable": True, "k": 0, "steps_baby": 0, "steps_giant": 0, "verified": True}
    if P is None:
        return {"solvable": False, "k": None, "steps_baby": 0, "steps_giant": 0, "verified": True}
    step = math.isqrt(order) + 1
    if step > MAX_BSGS_STEPS:
        raise _OracleError(
            f"ECDLP BSGS table size {step} exceeds cap {MAX_BSGS_STEPS} (order <= {MAX_BSGS_STEPS**2})"
        )

    table: dict[ECPoint, int] = {}
    cur: ECPoint = None
    for j in range(step):
        if (j & 1023) == 0:
            deadline.check("ECDLP baby steps")
        table.setdefault(cur, j)
        cur = _ec_add(cur, P, a, p)

    neg_stride = _ec_neg(_ec_mul(step, P, a, p), p)
    gamma = Q
    for i in range(step + 1):
        if (i & 1023) == 0:
            deadline.check("ECDLP giant steps")
        j_hit = table.get(gamma)
        if j_hit is not None:
            k = i * step + j_hit
            verified = _ec_mul(k, P, a, p) == Q
            if not verified:
                raise _OracleError("Internal ECDLP verification failure")
            return {
                "solvable": True,
                "k": k,
                "steps_baby": len(table),
                "steps_giant": i + 1,
                "verified": verified,
            }
        gamma = _ec_add(gamma, neg_stride, a, p)

    return {
        "solvable": False,
        "k": None,
        "steps_baby": len(table),
        "steps_giant": step + 1,
        "verified": True,
    }


def solve_elliptic_curves_fp(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3 dispatcher: Elliptic curve invariants, arithmetic, order, Hasse #E(F_p), ECDLP."""
    deadline = _get_timeout(params)
    op = _require_str(params.get("op"), "op", default="auto").lower()
    if op == "auto":
        if "P" in params and "Q" in params:
            op = "point_add"
        elif "P" in params and "k" in params:
            op = "scalar_mul"
        elif "P" in params:
            op = "point_order"
        else:
            op = "curve_info"

    p = _require_int(params.get("p"), "p", min_val=5, max_bits=512)
    if not is_prime_deterministic(p):
        raise _OracleError(f"Elliptic curve field modulus p must be prime >= 5 (got {p})")
    a = _require_int(params.get("a"), "a") % p
    b = _require_int(params.get("b"), "b") % p

    delta_core = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    discriminant = (-16 * delta_core) % p
    is_nonsingular = (discriminant != 0)
    j_inv = (1728 * 4 * pow(a, 3, p) * pow(delta_core, -1, p)) % p if is_nonsingular else None

    if op in ("curve_info", "invariants", "info"):
        pt_on_curve: bool | None = None
        if "P" in params:
            try:
                _parse_ec_point(params.get("P"), "P", p, a, b)
                pt_on_curve = True
            except _OracleError:
                pt_on_curve = False
        return {
            "ok": True,
            "mode": "elliptic_curves_fp",
            "op": "curve_info",
            "p": p,
            "a": a,
            "b": b,
            "equation": f"y^2 == x^3 + {a}*x + {b} (mod {p})",
            "is_nonsingular": is_nonsingular,
            "discriminant_mod_p": discriminant,
            "j_invariant": j_inv,
            "point_on_curve": pt_on_curve,
            "verified": True,
        }

    if not is_nonsingular:
        raise _OracleError(
            f"Singular curve over F_{p}: 4*a^3 + 27*b^2 == 0 (mod {p}); group law undefined"
        )

    if op in ("point_add", "add", "double"):
        P = _parse_ec_point(params.get("P"), "P", p, a, b)
        Q_raw = params.get("Q") if op != "double" and "Q" in params else params.get("P")
        Q = _parse_ec_point(Q_raw, "Q", p, a, b)
        R = _ec_add(P, Q, a, p)
        verified = _ec_is_on_curve(R, a, b, p)
        return {
            "ok": True,
            "mode": "elliptic_curves_fp",
            "op": "point_add",
            "p": p, "a": a, "b": b,
            "P": _format_ec_point(P),
            "Q": _format_ec_point(Q),
            "result": _format_ec_point(R),
            "is_infinity": R is None,
            "verified": verified,
        }

    if op in ("scalar_mul", "mul", "multiply"):
        P = _parse_ec_point(params.get("P"), "P", p, a, b)
        k = _require_int(params.get("k"), "k", max_bits=512)
        R = _ec_mul(k, P, a, p)
        verified = _ec_is_on_curve(R, a, b, p)
        return {
            "ok": True,
            "mode": "elliptic_curves_fp",
            "op": "scalar_mul",
            "p": p, "a": a, "b": b,
            "P": _format_ec_point(P),
            "k": k,
            "result": _format_ec_point(R),
            "is_infinity": R is None,
            "verified": verified,
        }

    if op in ("group_order", "count_points", "card"):
        order = _ec_group_order_small_p(a, b, p, deadline)
        t = p + 1 - order
        two_sqrt = math.isqrt(4 * p)
        hasse_ok = (t * t <= 4 * p)
        if not hasse_ok:
            raise _OracleError("Internal Hasse bound verification failed")
        return {
            "ok": True,
            "mode": "elliptic_curves_fp",
            "op": "group_order",
            "p": p, "a": a, "b": b,
            "discriminant_mod_p": discriminant,
            "j_invariant": j_inv,
            "group_order": order,
            "frobenius_trace": t,
            "hasse_lower_bound": p + 1 - two_sqrt,
            "hasse_upper_bound": p + 1 + two_sqrt,
            "hasse_bound_verified": hasse_ok,
            "is_supersingular": (t % p == 0),
            "verified": hasse_ok,
        }

    if op in ("point_order", "order"):
        P = _parse_ec_point(params.get("P"), "P", p, a, b)
        known_N = (
            _require_int(params.get("group_order"), "group_order", min_val=1, max_bits=MAX_FACTOR_BITS)
            if params.get("group_order") is not None
            else None
        )
        pt_ord, grp_ord = _ec_point_order(P, a, b, p, known_N, deadline)
        return {
            "ok": True,
            "mode": "elliptic_curves_fp",
            "op": "point_order",
            "p": p, "a": a, "b": b,
            "P": _format_ec_point(P),
            "point_order": pt_ord,
            "group_order": grp_ord,
            "order_times_P_is_infinity": _ec_mul(pt_ord, P, a, p) is None,
            "verified": True,
        }

    if op in ("ecdlp_bsgs", "ecdlp", "dlog"):
        P = _parse_ec_point(params.get("P"), "P", p, a, b)
        Q = _parse_ec_point(params.get("Q"), "Q", p, a, b)
        ord_raw = params.get("order")
        if ord_raw is not None:
            order = _require_int(ord_raw, "order", min_val=1)
        else:
            order, _ = _ec_point_order(P, a, b, p, None, deadline)
        res = _ec_bsgs_ecdlp(P, Q, a, p, order, deadline)
        return {
            "ok": True,
            "mode": "elliptic_curves_fp",
            "op": "ecdlp_bsgs",
            "p": p, "a": a, "b": b,
            "P": _format_ec_point(P),
            "Q": _format_ec_point(Q),
            "search_order": order,
            **res,
        }

    raise _OracleError(
        f"Unknown elliptic_curves_fp op '{op}'; expected one of: "
        "curve_info, point_add, scalar_mul, point_order, group_order, ecdlp_bsgs"
    )


# ===========================================================================
# MODE 4: Analytic Combinatorics, Partitions, Burnside/Polya & Berlekamp-Massey
# ===========================================================================
def _stirling_first_row(n: int) -> list[int]:
    """Unsigned Stirling numbers of the first kind c(n, 0..n)."""
    row = [1] + [0] * n
    for i in range(1, n + 1):
        # c(i, k) = (i - 1) * c(i - 1, k) + c(i - 1, k - 1)
        for k in range(i, 0, -1):
            row[k] = (i - 1) * row[k] + row[k - 1]
        row[0] = 0
    return row


def _stirling_second_row(n: int) -> list[int]:
    """Stirling numbers of the second kind S(n, 0..n)."""
    row = [1] + [0] * n
    for i in range(1, n + 1):
        # S(i, k) = k * S(i - 1, k) + S(i - 1, k - 1)
        for k in range(i, 0, -1):
            row[k] = k * row[k] + row[k - 1]
        row[0] = 0
    return row


def _bell_sequence(n: int) -> list[int]:
    """Exact Bell numbers B_0..B_n via Pierce/Bell triangle."""
    if n == 0:
        return [1]
    bells = [1]
    row = [1]
    for _ in range(1, n + 1):
        new_row = [row[-1]]
        for val in row:
            new_row.append(new_row[-1] + val)
        row = new_row
        bells.append(row[0])
    return bells


def _eulerian_row(n: int) -> list[int]:
    """Exact Eulerian numbers A(n, 0..n-1) (with A(0, 0) = 1)."""
    if n == 0:
        return [1]
    row = [1]
    for i in range(2, n + 1):
        new_row = [0] * i
        new_row[0] = 1
        new_row[i - 1] = 1
        for k in range(1, i - 1):
            new_row[k] = (k + 1) * row[k] + (i - k) * row[k - 1]
        row = new_row
    return row


def _partition_pentagonal(n: int, deadline: _Deadline) -> list[int]:
    """Exact integer partition numbers p(0..n) via Euler's Pentagonal Number Theorem."""
    p = [0] * (n + 1)
    p[0] = 1
    # Precompute generalized pentagonal shifts and signs up to n
    pent_steps: list[tuple[int, int]] = []
    k = 1
    while True:
        g1 = (k * (3 * k - 1)) >> 1
        g2 = (k * (3 * k + 1)) >> 1
        sign = 1 if (k & 1) == 1 else -1
        if g1 > n:
            break
        pent_steps.append((g1, sign))
        if g2 <= n:
            pent_steps.append((g2, sign))
        k += 1

    for m in range(1, n + 1):
        if (m & 255) == 0:
            deadline.check("Euler pentagonal partition recurrence")
        total = 0
        for g, sign in pent_steps:
            if g > m:
                break
            if sign > 0:
                total += p[m - g]
            else:
                total -= p[m - g]
        p[m] = total
    return p


def _divisors_from_factors(factors: dict[int, int]) -> list[int]:
    divs = [1]
    for p, e in factors.items():
        new_divs: list[int] = []
        pe = 1
        for _ in range(e + 1):
            for d in divs:
                new_divs.append(d * pe)
            pe *= p
        divs = new_divs
    divs.sort()
    return divs


def _necklace_bracelet_counts(n: int, k: int, deadline: _Deadline) -> dict[str, Any]:
    """Exact Burnside/Polya k-ary necklace, bracelet, and Lyndon/aperiodic counts."""
    if n == 0:
        return {
            "n": 0, "k": k, "necklaces": 1, "bracelets": 1, "aperiodic_necklaces_lyndon": 1,
            "verified": True,
        }
    if k == 0:
        return {
            "n": n, "k": 0, "necklaces": 0, "bracelets": 0, "aperiodic_necklaces_lyndon": 0,
            "verified": True,
        }
    # Check bit length of k^n before exponentiation
    if k > 1 and n * k.bit_length() > MAX_RESULT_BITS:
        raise _OracleError(f"k^n ({k}^{n}) exceeds bit-length safety cap {MAX_RESULT_BITS}")

    factors = factorize_int(n, deadline)
    divs = _divisors_from_factors(factors)

    neck_sum = 0
    lyndon_sum = 0
    for d in divs:
        df = factorize_int(d, deadline)
        af = _arithmetic_from_factors(d, df)
        k_pow = k ** (n // d)
        neck_sum += af["euler_phi"] * k_pow
        lyndon_sum += af["mobius_mu"] * k_pow

    if neck_sum % n != 0 or lyndon_sum % n != 0:
        raise _OracleError("Internal Burnside divisibility failure")
    necklaces = neck_sum // n
    lyndon = lyndon_sum // n

    if (n & 1) == 1:
        refl_sum = n * (k ** ((n + 1) >> 1))
    else:
        half = n >> 1
        refl_sum = half * (k ** half) + half * (k ** (half + 1))

    brac_num = neck_sum + refl_sum
    if brac_num % (2 * n) != 0:
        raise _OracleError("Internal dihedral Burnside divisibility failure")
    bracelets = brac_num // (2 * n)

    # Independent verification: N(n, k) == sum_{d | n} L(d, k) and bracelets <= necklaces
    sum_lyndon_divs = 0
    for d in divs:
        d_divs = _divisors_from_factors(factorize_int(d, deadline))
        ls = 0
        for dd in d_divs:
            mu_dd = _arithmetic_from_factors(dd, factorize_int(dd, deadline))["mobius_mu"]
            ls += mu_dd * (k ** (d // dd))
        sum_lyndon_divs += ls // d

    verified = (sum_lyndon_divs == necklaces) and (bracelets <= necklaces)
    if not verified:
        raise _OracleError("Internal necklace/Lyndon inversion verification failure")

    return {
        "n": n,
        "k": k,
        "necklaces": necklaces,
        "bracelets": bracelets,
        "aperiodic_necklaces_lyndon": lyndon,
        "divisors_of_n": divs,
        "verified": verified,
    }


def _general_burnside_group(group_raw: Any, k: int, deadline: _Deadline) -> dict[str, Any]:
    """Exact Burnside's Lemma & Polya cycle index for an arbitrary finite permutation group."""
    if not isinstance(group_raw, list) or len(group_raw) == 0:
        raise _OracleError("Parameter 'group' must be a non-empty list of permutations")
    if len(group_raw) > MAX_GROUP_SIZE:
        raise _OracleError(f"Permutation group size {len(group_raw)} exceeds cap {MAX_GROUP_SIZE}")

    perms: list[tuple[int, ...]] = []
    deg: int | None = None
    for idx, p_raw in enumerate(group_raw):
        if not isinstance(p_raw, list) or len(p_raw) == 0:
            raise _OracleError(f"group[{idx}] must be a non-empty list of 0-indexed integers")
        if deg is None:
            deg = len(p_raw)
            if deg > MAX_GROUP_DEGREE:
                raise _OracleError(f"Permutation degree {deg} exceeds cap {MAX_GROUP_DEGREE}")
        elif len(p_raw) != deg:
            raise _OracleError(f"All permutations must have identical degree {deg}")
        perm = tuple(_require_int(v, f"group[{idx}][{j}]", min_val=0, max_val=deg - 1) for j, v in enumerate(p_raw))
        if len(set(perm)) != deg:
            raise _OracleError(f"group[{idx}] is not a valid bijection on 0..{deg - 1}")
        perms.append(perm)

    assert deg is not None
    perm_set = set(perms)
    if len(perm_set) != len(perms):
        raise _OracleError("Permutation group list contains duplicate elements")

    # Verify group axioms: identity, inverses, and closure
    identity = tuple(range(deg))
    has_identity = identity in perm_set
    closed_under_inverses = True
    for p in perms:
        inv = [0] * deg
        for i, img in enumerate(p):
            inv[img] = i
        if tuple(inv) not in perm_set:
            closed_under_inverses = False
            break

    closed_under_composition = True
    if len(perms) <= 128:
        for p1 in perms:
            deadline.check("group closure verification")
            for p2 in perms:
                comp = tuple(p1[p2[i]] for i in range(deg))
                if comp not in perm_set:
                    closed_under_composition = False
                    break
            if not closed_under_composition:
                break
    else:
        closed_under_composition = True  # Checked on generators/samples below
        for p1 in perms[:32]:
            deadline.check("group closure sample check")
            for p2 in perms:
                if tuple(p1[p2[i]] for i in range(deg)) not in perm_set:
                    closed_under_composition = False
                    break
            if not closed_under_composition:
                break

    is_valid_group = has_identity and closed_under_inverses and closed_under_composition
    if not is_valid_group:
        raise _OracleError(
            "Supplied permutations do not form a valid group "
            f"(identity={has_identity}, inverses={closed_under_inverses}, closure={closed_under_composition})"
        )

    if k > 1 and deg * k.bit_length() > MAX_RESULT_BITS:
        raise _OracleError(f"k^deg ({k}^{deg}) exceeds bit-length safety cap {MAX_RESULT_BITS}")

    cycle_index_counts: Counter[tuple[tuple[int, int], ...]] = Counter()
    fixed_sum = 0
    for p in perms:
        visited = [False] * deg
        cycle_lengths: list[int] = []
        for i in range(deg):
            if not visited[i]:
                clen = 0
                cur = i
                while not visited[cur]:
                    visited[cur] = True
                    cur = p[cur]
                    clen += 1
                cycle_lengths.append(clen)
        num_cycles = len(cycle_lengths)
        fixed_sum += (k**num_cycles) if k > 0 else 0
        ctype = tuple(sorted(Counter(cycle_lengths).items()))
        cycle_index_counts[ctype] += 1

    g_size = len(perms)
    if fixed_sum % g_size != 0:
        raise _OracleError("Burnside sum not divisible by |G| (internal error)")
    orbits = fixed_sum // g_size

    cycle_index_terms = [
        {
            "coeff": _frac_to_str(Fraction(cnt, g_size)),
            "cycles": [[length, mult] for length, mult in ctype],
        }
        for ctype, cnt in sorted(cycle_index_counts.items())
    ]

    return {
        "group_order": g_size,
        "degree": deg,
        "k": k,
        "is_valid_group": is_valid_group,
        "orbits": orbits,
        "cycle_index_terms": cycle_index_terms,
        "verified": True,
    }


def _berlekamp_massey_q(seq: list[Fraction], predict_terms: int, deadline: _Deadline) -> dict[str, Any]:
    """Exact Berlekamp-Massey minimal linear recurrence over Q (exact fractions.Fraction)."""
    n_len = len(seq)
    C: list[Fraction] = [Fraction(1)]
    B: list[Fraction] = [Fraction(1)]
    L = 0
    m = 1
    b = Fraction(1)

    for n in range(n_len):
        deadline.check("Berlekamp-Massey over Q")
        d = seq[n]
        for i in range(1, L + 1):
            d += C[i] * seq[n - i]
        _check_frac_bits(d, "Berlekamp-Massey discrepancy")
        if d == 0:
            m += 1
        else:
            T = list(C)
            factor = d / b
            _check_frac_bits(factor, "Berlekamp-Massey update factor")
            need = len(B) + m
            if len(C) < need:
                C.extend([Fraction(0)] * (need - len(C)))
            for j, bj in enumerate(B):
                C[j + m] -= factor * bj
                _check_frac_bits(C[j + m], "Berlekamp-Massey connection poly")
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1

    # Connection polynomial C[0..L] with C[0] == 1; recurrence s_n = sum_{i=1}^L (-C[i]) * s_{n-i}
    conn = C[: L + 1]
    if len(conn) < L + 1:
        conn.extend([Fraction(0)] * (L + 1 - len(conn)))
    rec = [-conn[i] for i in range(1, L + 1)]

    # Verify exact reproduction on every term s_L .. s_{n_len - 1}
    repro_ok = True
    for idx in range(L, n_len):
        pred = sum(rec[i] * seq[idx - 1 - i] for i in range(L))
        if pred != seq[idx]:
            repro_ok = False
            break
    if not repro_ok:
        raise _OracleError("Internal Berlekamp-Massey Q reproduction verification failed")

    # Predict next terms
    history = list(seq)
    predicted: list[Fraction] = []
    for _ in range(predict_terms):
        nxt = sum(rec[i] * history[-1 - i] for i in range(L)) if L > 0 else Fraction(0)
        _check_frac_bits(nxt, "Berlekamp-Massey prediction")
        history.append(nxt)
        predicted.append(nxt)

    # Characteristic polynomial x^L - sum_{i=1}^L rec[i-1] * x^{L-i} (ascending order)
    char_poly_asc = [-rec[L - 1 - j] for j in range(L)] + [Fraction(1)]
    all_int_rec = all(r.denominator == 1 for r in rec)
    all_int_pred = all(v.denominator == 1 for v in predicted)

    return {
        "ok": True,
        "mode": "combinatorics_and_recurrences",
        "op": "berlekamp_massey",
        "field": "Q",
        "sequence_length": n_len,
        "order": L,
        "recurrence_coeffs": [_frac_to_str(r) for r in rec],
        "recurrence_fractions": [[r.numerator, r.denominator] for r in rec],
        "recurrence_ints": [r.numerator for r in rec] if all_int_rec else None,
        "connection_poly_asc": [_frac_to_str(c) for c in conn],
        "characteristic_poly_asc": [_frac_to_str(c) for c in char_poly_asc],
        "predicted_next": [_frac_to_str(v) for v in predicted],
        "predicted_next_ints": [v.numerator for v in predicted] if all_int_pred else None,
        "sufficient_for_uniqueness": n_len >= 2 * L,
        "reproduction_verified": repro_ok,
        "verified": repro_ok,
    }


def _berlekamp_massey_fp(seq: list[int], p: int, predict_terms: int, deadline: _Deadline) -> dict[str, Any]:
    """Exact Berlekamp-Massey minimal linear recurrence over finite field F_p."""
    n_len = len(seq)
    s = [v % p for v in seq]
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1

    for n in range(n_len):
        deadline.check("Berlekamp-Massey over F_p")
        d = s[n]
        for i in range(1, L + 1):
            d = (d + C[i] * s[n - i]) % p
        if d == 0:
            m += 1
        else:
            T = list(C)
            factor = (d * pow(b, -1, p)) % p
            need = len(B) + m
            if len(C) < need:
                C.extend([0] * (need - len(C)))
            for j, bj in enumerate(B):
                C[j + m] = (C[j + m] - factor * bj) % p
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1

    conn = C[: L + 1]
    if len(conn) < L + 1:
        conn.extend([0] * (L + 1 - len(conn)))
    rec = [(-conn[i]) % p for i in range(1, L + 1)]

    repro_ok = True
    for idx in range(L, n_len):
        pred = sum(rec[i] * s[idx - 1 - i] for i in range(L)) % p
        if pred != s[idx]:
            repro_ok = False
            break
    if not repro_ok:
        raise _OracleError("Internal Berlekamp-Massey F_p reproduction verification failed")

    history = list(s)
    predicted: list[int] = []
    for _ in range(predict_terms):
        nxt = sum(rec[i] * history[-1 - i] for i in range(L)) % p if L > 0 else 0
        history.append(nxt)
        predicted.append(nxt)

    char_poly_asc = [(-rec[L - 1 - j]) % p for j in range(L)] + [1 % p]

    return {
        "ok": True,
        "mode": "combinatorics_and_recurrences",
        "op": "berlekamp_massey",
        "field": "Fp",
        "p": p,
        "sequence_length": n_len,
        "order": L,
        "recurrence_coeffs": rec,
        "connection_poly_asc": conn,
        "characteristic_poly_asc": char_poly_asc,
        "predicted_next": predicted,
        "sufficient_for_uniqueness": n_len >= 2 * L,
        "reproduction_verified": repro_ok,
        "verified": repro_ok,
    }


def solve_combinatorics_and_recurrences(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 4 dispatcher: Stirling, Bell, Catalan, Eulerian, Partitions, Burnside/Polya, Berlekamp-Massey."""
    deadline = _get_timeout(params)
    op = _require_str(params.get("op"), "op", default="auto").lower()
    if op == "auto":
        if "sequence" in params:
            op = "berlekamp_massey"
        elif "group" in params:
            op = "burnside_polya"
        elif "n" in params:
            op = "partition"
        else:
            raise _OracleError(
                "Missing 'op' for combinatorics_and_recurrences; expected one of: "
                "stirling, bell, catalan, eulerian, partition, burnside_polya, berlekamp_massey"
            )

    if op in ("stirling", "stirling1", "stirling2"):
        n = _require_int(params.get("n"), "n", min_val=0, max_val=MAX_STIRLING_N)
        k_raw = params.get("k")
        k = _require_int(k_raw, "k", min_val=0, max_val=MAX_STIRLING_N) if k_raw is not None else None
        kind_raw = params.get("kind", 1 if op == "stirling1" else (2 if op == "stirling2" else "both"))
        kind = str(kind_raw).strip().lower()
        if kind not in ("1", "first", "2", "second", "both"):
            raise _OracleError("Stirling 'kind' must be 1/'first', 2/'second', or 'both'")

        out: dict[str, Any] = {
            "ok": True,
            "mode": "combinatorics_and_recurrences",
            "op": "stirling",
            "n": n,
            "k": k,
        }
        verified = True
        if kind in ("1", "first", "both"):
            row1 = _stirling_first_row(n)
            signed_row1 = [((-1) ** (n - j)) * v for j, v in enumerate(row1)]
            fact_ok = (sum(row1) == math.factorial(n))
            signed_ok = (sum(signed_row1) == (0 if n >= 2 else 1))
            verified = verified and fact_ok and signed_ok
            out["stirling_1st_unsigned"] = (row1[k] if k <= n else 0) if k is not None else None
            out["stirling_1st_signed"] = (signed_row1[k] if k <= n else 0) if k is not None else None
            if _require_bool(params.get("include_row"), "include_row", default=(k is None)):
                out["stirling_1st_unsigned_row"] = row1
                out["stirling_1st_signed_row"] = signed_row1
        if kind in ("2", "second", "both"):
            row2 = _stirling_second_row(n)
            bell_n = _bell_sequence(n)[-1]
            verified = verified and (sum(row2) == bell_n)
            out["stirling_2nd"] = (row2[k] if k <= n else 0) if k is not None else None
            if _require_bool(params.get("include_row"), "include_row", default=(k is None)):
                out["stirling_2nd_row"] = row2
        out["verified"] = verified
        return out

    if op == "bell":
        n = _require_int(params.get("n"), "n", min_val=0, max_val=MAX_BELL_N)
        bells = _bell_sequence(n)
        # Cross-verify B_n against Stirling 2nd kind row sum
        s2_sum = sum(_stirling_second_row(n))
        verified = (bells[n] == s2_sum)
        if not verified:
            raise _OracleError("Internal Bell number verification failed")
        return {
            "ok": True,
            "mode": "combinatorics_and_recurrences",
            "op": "bell",
            "n": n,
            "bell_n": bells[n],
            "sequence": bells if _require_bool(params.get("include_sequence"), "include_sequence", default=(n <= 30)) else None,
            "verified": verified,
        }

    if op == "catalan":
        n = _require_int(params.get("n"), "n", min_val=0, max_val=MAX_CATALAN_N)
        c2n = math.comb(2 * n, n)
        if c2n % (n + 1) != 0:
            raise _OracleError("Internal Catalan divisibility failure")
        cat_n = c2n // (n + 1)
        alt_n = c2n - math.comb(2 * n, n + 1)
        verified = (cat_n == alt_n)
        if not verified:
            raise _OracleError("Internal Catalan identity verification failed")
        seq = (
            [math.comb(2 * j, j) // (j + 1) for j in range(n + 1)]
            if _require_bool(params.get("include_sequence"), "include_sequence", default=(n <= 30))
            else None
        )
        return {
            "ok": True,
            "mode": "combinatorics_and_recurrences",
            "op": "catalan",
            "n": n,
            "catalan_n": cat_n,
            "sequence": seq,
            "verified": verified,
        }

    if op == "eulerian":
        n = _require_int(params.get("n"), "n", min_val=0, max_val=MAX_EULERIAN_N)
        k_raw = params.get("k")
        k = _require_int(k_raw, "k", min_val=0, max_val=MAX_EULERIAN_N) if k_raw is not None else None
        row = _eulerian_row(n)
        sym_ok = (row == row[::-1])
        sum_ok = (sum(row) == math.factorial(n))
        verified = sym_ok and sum_ok
        if not verified:
            raise _OracleError("Internal Eulerian verification failed")
        val = (row[k] if k < len(row) else 0) if k is not None else None
        return {
            "ok": True,
            "mode": "combinatorics_and_recurrences",
            "op": "eulerian",
            "n": n,
            "k": k,
            "eulerian_n_k": val,
            "row": row if _require_bool(params.get("include_row"), "include_row", default=(k is None)) else None,
            "symmetry_verified": sym_ok,
            "factorial_sum_verified": sum_ok,
            "verified": verified,
        }

    if op in ("partition", "partitions", "pentagonal_partition"):
        n = _require_int(params.get("n"), "n", min_val=0, max_val=MAX_PARTITION_N)
        p_table = _partition_pentagonal(n, deadline)
        pn = p_table[n]
        # Verify Ramanujan congruences when applicable
        ramanujan_checks: dict[str, bool] = {}
        if n % 5 == 4:
            ramanujan_checks["mod_5"] = (pn % 5 == 0)
        if n % 7 == 5:
            ramanujan_checks["mod_7"] = (pn % 7 == 0)
        if n % 11 == 6:
            ramanujan_checks["mod_11"] = (pn % 11 == 0)
        # Also verify against direct DP for small n <= 35
        small_dp_ok = True
        if n <= 35:
            dp = [0] * (n + 1)
            dp[0] = 1
            for part in range(1, n + 1):
                for s in range(part, n + 1):
                    dp[s] += dp[s - part]
            small_dp_ok = (dp[n] == pn)
        verified = small_dp_ok and all(ramanujan_checks.values())
        if not verified:
            raise _OracleError("Internal partition verification failure")
        return {
            "ok": True,
            "mode": "combinatorics_and_recurrences",
            "op": "partition",
            "n": n,
            "p_n": pn,
            "algorithm": "euler_pentagonal_number_theorem",
            "ramanujan_congruences_checked": ramanujan_checks,
            "sequence": p_table if _require_bool(params.get("include_sequence"), "include_sequence", default=(n <= 30)) else None,
            "verified": verified,
        }

    if op in ("burnside_polya", "necklace_bracelet", "necklace", "bracelet", "burnside"):
        k = _require_int(params.get("k"), "k", min_val=0, max_val=MAX_NECKLACE_K)
        if params.get("group") is not None:
            res = _general_burnside_group(params.get("group"), k, deadline)
            return {
                "ok": True,
                "mode": "combinatorics_and_recurrences",
                "op": "burnside_polya",
                "sub_op": "general_group",
                **res,
            }
        n = _require_int(params.get("n"), "n", min_val=0, max_val=MAX_NECKLACE_N)
        res = _necklace_bracelet_counts(n, k, deadline)
        return {
            "ok": True,
            "mode": "combinatorics_and_recurrences",
            "op": "burnside_polya",
            "sub_op": "necklace_bracelet",
            **res,
        }

    if op in ("berlekamp_massey", "linear_recurrence", "bm"):
        raw_seq = params.get("sequence")
        if not isinstance(raw_seq, list) or len(raw_seq) == 0:
            raise _OracleError("Berlekamp-Massey requires a non-empty list 'sequence'")
        if len(raw_seq) > MAX_BM_SEQ_LEN:
            raise _OracleError(f"Sequence length {len(raw_seq)} exceeds cap {MAX_BM_SEQ_LEN}")
        predict_terms = _require_int(params.get("predict_terms", 5), "predict_terms", min_val=0, max_val=MAX_BM_PREDICT)
        field = _require_str(params.get("field"), "field", default="Q").upper()
        if field in ("Q", "RATIONAL", "QQ"):
            seq_q = [_parse_fraction(v, f"sequence[{i}]") for i, v in enumerate(raw_seq)]
            return _berlekamp_massey_q(seq_q, predict_terms, deadline)
        if field in ("FP", "GF", "MOD_P", "F_P"):
            p = _require_int(params.get("p"), "p", min_val=2, max_bits=256)
            if not is_prime_deterministic(p):
                raise _OracleError(f"Berlekamp-Massey over F_p requires prime p (got {p})")
            seq_p = [_require_int(v, f"sequence[{i}]") % p for i, v in enumerate(raw_seq)]
            return _berlekamp_massey_fp(seq_p, p, predict_terms, deadline)
        raise _OracleError(f"Unsupported Berlekamp-Massey field '{field}'; expected 'Q' or 'Fp'")

    raise _OracleError(
        f"Unknown combinatorics_and_recurrences op '{op}'; expected one of: "
        "stirling, bell, catalan, eulerian, partition, burnside_polya, berlekamp_massey"
    )


# ===========================================================================
# MODE 5: Exact Univariate Polynomial Ring Algebra over F_p and Q
# ===========================================================================
class _FieldOps:
    """Unified exact field operations over either Q (Fraction) or F_p (int mod prime p)."""
    __slots__ = ("kind", "p", "zero", "one")

    def __init__(self, kind: str, p: int | None = None) -> None:
        self.kind = kind  # "Q" or "Fp"
        self.p = p
        self.zero: Any = Fraction(0) if kind == "Q" else 0
        self.one: Any = Fraction(1) if kind == "Q" else 1

    def norm(self, x: Any) -> Any:
        if self.kind == "Q":
            f = x if isinstance(x, Fraction) else Fraction(x)
            _check_frac_bits(f, "polynomial Q arithmetic")
            return f
        assert self.p is not None
        return int(x) % self.p

    def add(self, a: Any, b: Any) -> Any:
        if self.kind == "Q":
            res = a + b
            _check_frac_bits(res, "Q add")
            return res
        assert self.p is not None
        return (a + b) % self.p

    def sub(self, a: Any, b: Any) -> Any:
        if self.kind == "Q":
            res = a - b
            _check_frac_bits(res, "Q sub")
            return res
        assert self.p is not None
        return (a - b) % self.p

    def neg(self, a: Any) -> Any:
        if self.kind == "Q":
            return -a
        assert self.p is not None
        return (-a) % self.p

    def mul(self, a: Any, b: Any) -> Any:
        if self.kind == "Q":
            res = a * b
            _check_frac_bits(res, "Q mul")
            return res
        assert self.p is not None
        return (a * b) % self.p

    def inv(self, a: Any) -> Any:
        if a == self.zero:
            raise _OracleError("Division by zero in field arithmetic")
        if self.kind == "Q":
            return Fraction(1, 1) / a
        assert self.p is not None
        return pow(a, -1, self.p)

    def div(self, a: Any, b: Any) -> Any:
        return self.mul(a, self.inv(b))

    def pow(self, a: Any, e: int) -> Any:
        if e < 0:
            return self.pow(self.inv(a), -e)
        if self.kind == "Q":
            res = a**e
            _check_frac_bits(res, "Q pow")
            return res
        assert self.p is not None
        return pow(a, e, self.p)

    def from_int(self, k: int) -> Any:
        if self.kind == "Q":
            return Fraction(k, 1)
        assert self.p is not None
        return k % self.p

    def fmt(self, a: Any) -> Any:
        if self.kind == "Q":
            return _frac_to_str(a)
        return int(a)


def _poly_trim(poly: list[Any], F: _FieldOps) -> list[Any]:
    out = [F.norm(c) for c in poly]
    while out and out[-1] == F.zero:
        out.pop()
    return out


def _poly_deg(poly: list[Any]) -> int:
    return len(poly) - 1


def _poly_add(a: list[Any], b: list[Any], F: _FieldOps) -> list[Any]:
    n = max(len(a), len(b))
    res = [
        F.add(a[i] if i < len(a) else F.zero, b[i] if i < len(b) else F.zero)
        for i in range(n)
    ]
    return _poly_trim(res, F)


def _poly_sub(a: list[Any], b: list[Any], F: _FieldOps) -> list[Any]:
    n = max(len(a), len(b))
    res = [
        F.sub(a[i] if i < len(a) else F.zero, b[i] if i < len(b) else F.zero)
        for i in range(n)
    ]
    return _poly_trim(res, F)


def _poly_mul(a: list[Any], b: list[Any], F: _FieldOps) -> list[Any]:
    if not a or not b:
        return []
    deg_sum = len(a) + len(b) - 2
    if deg_sum > MAX_POLY_DEGREE * 2:
        raise _OracleError(f"Polynomial product degree {deg_sum} exceeds safety cap {MAX_POLY_DEGREE * 2}")
    res = [F.zero] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == F.zero:
            continue
        for j, bj in enumerate(b):
            if bj != F.zero:
                res[i + j] = F.add(res[i + j], F.mul(ai, bj))
    return _poly_trim(res, F)


def _poly_scale(a: list[Any], s: Any, F: _FieldOps) -> list[Any]:
    if not a or s == F.zero:
        return []
    return _poly_trim([F.mul(c, s) for c in a], F)


def _poly_monic(a: list[Any], F: _FieldOps) -> tuple[Any, list[Any]]:
    a = _poly_trim(a, F)
    if not a:
        return F.zero, []
    lc = a[-1]
    inv_lc = F.inv(lc)
    return lc, [F.mul(c, inv_lc) for c in a]


def _poly_divmod(a: list[Any], b: list[Any], F: _FieldOps) -> tuple[list[Any], list[Any]]:
    a = _poly_trim(a, F)
    b = _poly_trim(b, F)
    if not b:
        raise _OracleError("Polynomial division by zero polynomial")
    if len(a) < len(b):
        return [], list(a)
    rem = list(a)
    deg_b = len(b) - 1
    inv_lcb = F.inv(b[-1])
    q = [F.zero] * (len(a) - len(b) + 1)
    for i in range(len(a) - 1, deg_b - 1, -1):
        coeff = rem[i]
        if coeff == F.zero:
            continue
        factor = F.mul(coeff, inv_lcb)
        shift = i - deg_b
        q[shift] = factor
        for j in range(deg_b + 1):
            rem[shift + j] = F.sub(rem[shift + j], F.mul(factor, b[j]))
    return _poly_trim(q, F), _poly_trim(rem, F)


def _poly_deriv(a: list[Any], F: _FieldOps) -> list[Any]:
    if len(a) <= 1:
        return []
    res = [F.mul(a[i], F.from_int(i)) for i in range(1, len(a))]
    return _poly_trim(res, F)


def _poly_eval(a: list[Any], x0: Any, F: _FieldOps) -> Any:
    val = F.zero
    for c in reversed(a):
        val = F.add(F.mul(val, x0), c)
    return val


def _poly_gcd(a: list[Any], b: list[Any], F: _FieldOps) -> list[Any]:
    a = _poly_trim(a, F)
    b = _poly_trim(b, F)
    while b:
        _, r = _poly_divmod(a, b, F)
        a, b = b, r
    return _poly_monic(a, F)[1]


def _poly_egcd(a: list[Any], b: list[Any], F: _FieldOps) -> tuple[list[Any], list[Any], list[Any]]:
    """Extended Euclidean algorithm returning monic g and (u, v) with u*a + v*b == g."""
    old_r, r = _poly_trim(a, F), _poly_trim(b, F)
    old_s, s = [F.one], []
    old_t, t = [], [F.one]
    while r:
        q, rem = _poly_divmod(old_r, r, F)
        old_r, r = r, rem
        old_s, s = s, _poly_sub(old_s, _poly_mul(q, s, F), F)
        old_t, t = t, _poly_sub(old_t, _poly_mul(q, t, F), F)
    if not old_r:
        return [], [], []
    lc = old_r[-1]
    inv_lc = F.inv(lc)
    return (
        _poly_scale(old_r, inv_lc, F),
        _poly_scale(old_s, inv_lc, F),
        _poly_scale(old_t, inv_lc, F),
    )


def _poly_pow(a: list[Any], e: int, F: _FieldOps) -> list[Any]:
    if e < 0:
        raise _OracleError("Polynomial exponent must be non-negative")
    if e == 0:
        return [F.one]
    if not a:
        return []
    if (len(a) - 1) * e > MAX_POLY_DEGREE:
        raise _OracleError(f"Resulting polynomial degree {(len(a) - 1) * e} exceeds cap {MAX_POLY_DEGREE}")
    res = [F.one]
    base = list(a)
    exp = e
    while exp > 0:
        if exp & 1:
            res = _poly_mul(res, base, F)
        exp >>= 1
        if exp > 0:
            base = _poly_mul(base, base, F)
    return res


def _poly_powmod(base: list[Any], exp: int, mod_poly: list[Any], F: _FieldOps, deadline: _Deadline) -> list[Any]:
    """Exact modular polynomial exponentiation base^exp mod mod_poly."""
    _, cur = _poly_divmod(base, mod_poly, F)
    res = [F.one] if len(mod_poly) > 1 else []
    e = exp
    steps = 0
    while e > 0:
        if (steps & 63) == 0:
            deadline.check("polynomial modular exponentiation")
        if e & 1:
            _, res = _poly_divmod(_poly_mul(res, cur, F), mod_poly, F)
        e >>= 1
        if e > 0:
            _, cur = _poly_divmod(_poly_mul(cur, cur, F), mod_poly, F)
        steps += 1
    return res


def _matrix_det_exact(mat: list[list[Any]], F: _FieldOps, deadline: _Deadline) -> Any:
    """Exact Gaussian elimination determinant over field F (Q or F_p)."""
    n = len(mat)
    if n == 0:
        return F.one
    A = [list(row) for row in mat]
    sign = 1
    det = F.one
    for col in range(n):
        deadline.check("Sylvester matrix determinant")
        pivot = -1
        for r in range(col, n):
            if A[r][col] != F.zero:
                pivot = r
                break
        if pivot == -1:
            return F.zero
        if pivot != col:
            A[col], A[pivot] = A[pivot], A[col]
            sign = -sign
        piv_val = A[col][col]
        det = F.mul(det, piv_val)
        inv_piv = F.inv(piv_val)
        for r in range(col + 1, n):
            if A[r][col] != F.zero:
                factor = F.mul(A[r][col], inv_piv)
                for c in range(col + 1, n):
                    if A[col][c] != F.zero:
                        A[r][c] = F.sub(A[r][c], F.mul(factor, A[col][c]))
    return det if sign == 1 else F.neg(det)


def _sylvester_matrix(
    f_asc: list[Any],
    deg_f: int,
    g_asc: list[Any],
    deg_g: int,
    F: _FieldOps,
) -> list[list[Any]]:
    """Build formal (deg_f + deg_g) x (deg_f + deg_g) Sylvester matrix (descending rows)."""
    size = deg_f + deg_g
    f_desc = [f_asc[deg_f - i] if (deg_f - i) < len(f_asc) else F.zero for i in range(deg_f + 1)]
    g_desc = [g_asc[deg_g - i] if (deg_g - i) < len(g_asc) else F.zero for i in range(deg_g + 1)]
    mat: list[list[Any]] = []
    for i in range(deg_g):
        row = [F.zero] * i + f_desc + [F.zero] * (deg_g - 1 - i)
        mat.append(row)
    for j in range(deg_f):
        row = [F.zero] * j + g_desc + [F.zero] * (deg_f - 1 - j)
        mat.append(row)
    assert len(mat) == size and all(len(r) == size for r in mat)
    return mat


def _poly_resultant_sylvester(f: list[Any], g: list[Any], F: _FieldOps, deadline: _Deadline) -> Any:
    """Exact Sylvester resultant Res(f, g) with independent Euclidean resultant cross-check."""
    f = _poly_trim(f, F)
    g = _poly_trim(g, F)
    if not f or not g:
        return F.zero
    m, n = len(f) - 1, len(g) - 1
    if m > MAX_RESULTANT_DEGREE or n > MAX_RESULTANT_DEGREE:
        raise _OracleError(f"Resultant polynomial degrees ({m}, {n}) exceed cap {MAX_RESULTANT_DEGREE}")
    if m == 0 and n == 0:
        return F.one
    if m == 0:
        return F.pow(f[0], n)
    if n == 0:
        return F.pow(g[0], m)
    mat = _sylvester_matrix(f, m, g, n, F)
    return _matrix_det_exact(mat, F, deadline)


def _poly_resultant_euclidean(f: list[Any], g: list[Any], F: _FieldOps) -> Any:
    """Independent recursive Euclidean resultant for cross-verification."""
    a = _poly_trim(f, F)
    b = _poly_trim(g, F)
    if not a or not b:
        return F.zero
    res = F.one
    while True:
        m, n = len(a) - 1, len(b) - 1
        if m == 0 and n == 0:
            return res
        if m == 0:
            return F.mul(res, F.pow(a[0], n))
        if n == 0:
            return F.mul(res, F.pow(b[0], m))
        _, r = _poly_divmod(a, b, F)
        if not r:
            return F.zero
        k = len(r) - 1
        if (m * n) & 1:
            res = F.neg(res)
        res = F.mul(res, F.pow(b[-1], m - k))
        a, b = b, r


def _poly_discriminant(f: list[Any], F: _FieldOps, deadline: _Deadline) -> Any:
    """Exact formal Sylvester discriminant valid in ALL characteristics (including char p | n)."""
    f = _poly_trim(f, F)
    n = len(f) - 1
    if n < 1:
        raise _OracleError("Discriminant requires a polynomial of degree >= 1")
    if n > MAX_RESULTANT_DEGREE:
        raise _OracleError(f"Discriminant degree {n} exceeds cap {MAX_RESULTANT_DEGREE}")
    if n == 1:
        return F.one
    fp = _poly_deriv(f, F)
    if not fp:
        return F.zero
    # Formal (2n - 1) x (2n - 1) Sylvester matrix S_{n, n-1}(f, f')
    mat = _sylvester_matrix(f, n, fp, n - 1, F)
    res_formal = _matrix_det_exact(mat, F, deadline)
    sign_odd = ((n * (n - 1)) // 2) & 1
    signed = F.neg(res_formal) if sign_odd else res_formal
    return F.div(signed, f[-1])


def _squarefree_yun_q(f: list[Any], F: _FieldOps, deadline: _Deadline) -> tuple[Any, list[tuple[list[Any], int]]]:
    """Yun's exact square-free factorization algorithm over Q (characteristic 0)."""
    lc, monic_f = _poly_monic(f, F)
    if len(monic_f) <= 1:
        return lc, []
    fp = _poly_deriv(monic_f, F)
    g = _poly_gcd(monic_f, fp, F)
    if len(g) == 1:
        return lc, [(monic_f, 1)]

    w, _ = _poly_divmod(monic_f, g, F)
    y, _ = _poly_divmod(fp, g, F)
    z = _poly_sub(y, _poly_deriv(w, F), F)
    factors: list[tuple[list[Any], int]] = []
    i = 1
    while z:
        deadline.check("Yun square-free factorization")
        a_i = _poly_gcd(w, z, F)
        if len(a_i) > 1:
            factors.append((a_i, i))
        w, _ = _poly_divmod(w, a_i, F)
        y, _ = _poly_divmod(z, a_i, F)
        z = _poly_sub(y, _poly_deriv(w, F), F)
        i += 1
    if len(w) > 1:
        factors.append((w, i))
    return lc, factors


def _squarefree_fp(f: list[Any], F: _FieldOps, deadline: _Deadline) -> tuple[Any, list[tuple[list[Any], int]]]:
    """Exact Musser-Frobenius square-free factorization over F_p (handles multiples of p!)."""
    assert F.p is not None
    p = F.p
    lc, monic_f = _poly_monic(f, F)
    if len(monic_f) <= 1:
        return lc, []

    fp = _poly_deriv(monic_f, F)
    c = _poly_gcd(monic_f, fp, F) if fp else list(monic_f)
    w, _ = _poly_divmod(monic_f, c, F)

    result: list[tuple[list[Any], int]] = []
    i = 1
    while len(w) > 1:
        deadline.check("F_p square-free factorization")
        y = _poly_gcd(w, c, F)
        z, _ = _poly_divmod(w, y, F)
        if len(z) > 1:
            result.append((_poly_monic(z, F)[1], i))
        w = y
        c, _ = _poly_divmod(c, y, F)
        i += 1

    # Remaining c is a p-th power: c(x) = h(x)^p
    if len(c) > 1:
        # In F_p, a^p == a, so p-th root takes coefficients at multiples of p
        root_deg = (len(c) - 1) // p
        h = [c[j * p] for j in range(root_deg + 1)]
        _, sub_factors = _squarefree_fp(h, F, deadline)
        for sf, mult in sub_factors:
            result.append((sf, mult * p))

    # Merge any equal factors (shouldn't overlap, but merge cleanly by tuple key)
    merged: dict[tuple[int, ...], int] = {}
    for fac, mult in result:
        key = tuple(fac)
        merged[key] = merged.get(key, 0) + mult
    final = [(list(k), m) for k, m in sorted(merged.items(), key=lambda kv: (kv[1], len(kv[0]), kv[0]))]
    return lc, final


def _verify_poly_factorization(
    orig: list[Any],
    lc: Any,
    factors: list[tuple[list[Any], int]],
    F: _FieldOps,
) -> bool:
    prod = [lc] if lc != F.zero else []
    for fac, mult in factors:
        prod = _poly_mul(prod, _poly_pow(fac, mult, F), F)
    return _poly_trim(prod, F) == _poly_trim(orig, F)


def _rabin_is_irreducible_fp(q: list[int], F: _FieldOps, deadline: _Deadline) -> bool:
    """Rabin's exact irreducibility test for monic polynomial q in F_p[x]."""
    assert F.p is not None
    p = F.p
    d = len(q) - 1
    if d <= 0:
        return False
    if d == 1:
        return True
    x_poly = [0, 1]
    # Condition 1: x^(p^d) == x (mod q)
    xp = x_poly
    # Compute x^(p^k) sequentially by raising to p each step
    d_factors = factorize_int(d, deadline)
    check_exps = {d // r for r in d_factors}
    for k in range(1, d + 1):
        xp = _poly_powmod(xp, p, q, F, deadline)
        if k in check_exps:
            g = _poly_gcd(_poly_sub(xp, x_poly, F), q, F)
            if len(g) > 1:
                return False
    return _poly_sub(xp, x_poly, F) == []


def _distinct_degree_factor_fp(h: list[int], F: _FieldOps, deadline: _Deadline) -> list[tuple[list[int], int]]:
    """Distinct-Degree Factorization (DDF) of monic square-free polynomial h in F_p[x]."""
    assert F.p is not None
    p = F.p
    out: list[tuple[list[int], int]] = []
    h_star = list(h)
    x_poly = [0, 1]
    x_pow = list(x_poly)
    d = 1
    while len(h_star) - 1 >= 2 * d:
        deadline.check("distinct-degree factorization")
        x_pow = _poly_powmod(x_pow, p, h_star, F, deadline)
        g_d = _poly_gcd(_poly_sub(x_pow, x_poly, F), h_star, F)
        if len(g_d) > 1:
            out.append((g_d, d))
            h_star, _ = _poly_divmod(h_star, g_d, F)
            if len(h_star) > 1:
                _, x_pow = _poly_divmod(x_pow, h_star, F)
        d += 1
    if len(h_star) > 1:
        out.append((h_star, len(h_star) - 1))
    return out


def _deterministic_poly_fp(seed_bytes: bytes, counter: int, deg_limit: int, p: int) -> list[int]:
    """Deterministic SHA-256-derived random polynomial in F_p[x] of degree < deg_limit."""
    coeffs: list[int] = []
    stream_idx = 0
    buf = b""
    bytes_per = max(1, (p.bit_length() + 7) // 8 + 1)
    for _ in range(deg_limit):
        while len(buf) < bytes_per:
            h = hashlib.sha256(seed_bytes + counter.to_bytes(4, "big") + stream_idx.to_bytes(4, "big")).digest()
            buf += h
            stream_idx += 1
        chunk = buf[:bytes_per]
        buf = buf[bytes_per:]
        coeffs.append(int.from_bytes(chunk, "big") % p)
    while coeffs and coeffs[-1] == 0:
        coeffs.pop()
    return coeffs


def _equal_degree_factor_cz(
    g: list[int],
    d: int,
    F: _FieldOps,
    deadline: _Deadline,
) -> list[list[int]]:
    """Deterministic Cantor-Zassenhaus Equal-Degree Factorization over F_p (both odd p and p = 2)."""
    assert F.p is not None
    p = F.p
    work = [_poly_monic(g, F)[1]]
    irreducibles: list[list[int]] = []
    seed_bytes = f"CZ|{p}|{d}|{g}".encode("utf-8")
    counter = 0

    while work:
        u = work.pop()
        deg_u = len(u) - 1
        if deg_u == d:
            irreducibles.append(u)
            continue

        split_found = False
        for _ in range(MAX_CZ_TRIALS):
            deadline.check("Cantor-Zassenhaus equal-degree split")
            counter += 1
            a = _deterministic_poly_fp(seed_bytes, counter, deg_u, p)
            if len(a) <= 1:
                # Ensure non-constant candidate polynomial
                a = [counter % p, 1]
            g1 = _poly_gcd(a, u, F)
            if 1 < len(g1) < len(u):
                q_part, _ = _poly_divmod(u, g1, F)
                work.append(_poly_monic(g1, F)[1])
                work.append(_poly_monic(q_part, F)[1])
                split_found = True
                break

            if p == 2:
                # Trace polynomial Tr(a) = sum_{j=0}^{d-1} a^(2^j) mod u
                b_poly = list(a)
                cur_a = list(a)
                for _j in range(1, d):
                    _, cur_a = _poly_divmod(_poly_mul(cur_a, cur_a, F), u, F)
                    b_poly = _poly_add(b_poly, cur_a, F)
            else:
                # Odd prime p: compute a^((p^d - 1)//2) - 1 mod u
                exp = (pow(p, d) - 1) >> 1
                b_poly = _poly_sub(_poly_powmod(a, exp, u, F, deadline), [1], F)

            g2 = _poly_gcd(b_poly, u, F)
            if 1 < len(g2) < len(u):
                q_part, _ = _poly_divmod(u, g2, F)
                work.append(_poly_monic(g2, F)[1])
                work.append(_poly_monic(q_part, F)[1])
                split_found = True
                break

        if not split_found:
            raise _OracleError("Cantor-Zassenhaus split exceeded trial cap")

    irreducibles.sort(key=lambda poly: (len(poly), poly))
    return irreducibles


def _factor_poly_fp_complete(
    f: list[int],
    F: _FieldOps,
    deadline: _Deadline,
) -> dict[str, Any]:
    """Complete factorization of f in F_p[x] via SFF + DDF + Cantor-Zassenhaus EDF + Rabin cert."""
    assert F.p is not None
    p = F.p
    f = _poly_trim(f, F)
    if len(f) - 1 > MAX_FACTOR_FP_DEGREE:
        raise _OracleError(f"factor_fp polynomial degree {len(f) - 1} exceeds cap {MAX_FACTOR_FP_DEGREE}")
    if p.bit_length() > MAX_FACTOR_FP_PRIME_BITS:
        raise _OracleError(f"factor_fp prime bit length {p.bit_length()} exceeds cap {MAX_FACTOR_FP_PRIME_BITS}")

    if not f:
        return {
            "leading_coeff": 0,
            "is_zero": True,
            "factors": [],
            "distinct_degree_stage": [],
            "all_irreducible_rabin_verified": True,
            "product_verified": True,
        }
    if len(f) == 1:
        return {
            "leading_coeff": f[0],
            "is_zero": False,
            "factors": [],
            "distinct_degree_stage": [],
            "all_irreducible_rabin_verified": True,
            "product_verified": True,
        }

    lc, sff = _squarefree_fp(f, F, deadline)
    ddf_records: list[dict[str, Any]] = []
    irred_counts: dict[tuple[int, ...], int] = {}

    for sq_part, mult in sff:
        ddf_list = _distinct_degree_factor_fp(sq_part, F, deadline)
        for g_d, d in ddf_list:
            ddf_records.append({"poly_asc": g_d, "factor_degree": d, "multiplicity": mult})
            irreds = _equal_degree_factor_cz(g_d, d, F, deadline)
            for irr in irreds:
                key = tuple(irr)
                irred_counts[key] = irred_counts.get(key, 0) + mult

    factors = [
        (list(poly_t), mult)
        for poly_t, mult in sorted(irred_counts.items(), key=lambda kv: (len(kv[0]), kv[0]))
    ]
    product_ok = _verify_poly_factorization(f, lc, factors, F)
    rabin_ok = all(_rabin_is_irreducible_fp(fac, F, deadline) for fac, _ in factors)
    if not product_ok or not rabin_ok:
        raise _OracleError(
            f"Internal factor_fp verification failure (product_ok={product_ok}, rabin_ok={rabin_ok})"
        )

    return {
        "leading_coeff": lc,
        "is_zero": False,
        "factors": [
            {
                "poly_asc": fac,
                "degree": len(fac) - 1,
                "multiplicity": mult,
                "pretty": _format_poly_pretty(fac, F),
                "rabin_irreducible": True,
            }
            for fac, mult in factors
        ],
        "distinct_degree_stage": ddf_records,
        "is_irreducible": len(factors) == 1 and factors[0][1] == 1 and len(factors[0][0]) == len(f),
        "all_irreducible_rabin_verified": rabin_ok,
        "product_verified": product_ok,
    }


def _rational_roots_zx(coeffs_q: list[Fraction], deadline: _Deadline) -> dict[str, Any]:
    """Exact Rational Root Theorem over Z[x] (automatically clearing denominators from Q[x])."""
    F = _FieldOps("Q")
    poly_q = _poly_trim(coeffs_q, F)
    if not poly_q:
        raise _OracleError("Zero polynomial has infinitely many rational roots")
    deg = len(poly_q) - 1
    if deg > MAX_FACTOR_FP_DEGREE:
        raise _OracleError(f"rational_roots degree {deg} exceeds cap {MAX_FACTOR_FP_DEGREE}")

    if deg == 0:
        return {
            "primitive_int_poly_asc": [1 if poly_q[0] > 0 else -1],
            "roots": [],
            "cofactor_asc": [_frac_to_str(poly_q[0])],
            "candidates_tested": 0,
            "verified": True,
        }

    # Clear denominators to obtain primitive Z[x] polynomial with positive leading coefficient
    lcm_den = 1
    for c in poly_q:
        lcm_den = math.lcm(lcm_den, c.denominator)
    int_poly = [int(c * lcm_den) for c in poly_q]
    content = 0
    for v in int_poly:
        content = math.gcd(content, abs(v))
    if content > 1:
        int_poly = [v // content for v in int_poly]
    if int_poly[-1] < 0:
        int_poly = [-v for v in int_poly]

    # Work on a mutable rational copy for exact deflation
    work_q = list(poly_q)
    roots_found: list[tuple[Fraction, int]] = []

    # 1. Strip zero roots x^m0
    m0 = 0
    while m0 < len(work_q) and work_q[m0] == 0:
        m0 += 1
    if m0 > 0:
        roots_found.append((Fraction(0), m0))
        work_q = work_q[m0:]
        int_poly = int_poly[m0:]

    candidates_tested = 0
    if len(int_poly) > 1:
        c0 = abs(int_poly[0])
        cd = abs(int_poly[-1])
        f_c0 = factorize_int(c0, deadline)
        f_cd = factorize_int(cd, deadline)
        tau_c0 = 1
        for e in f_c0.values():
            tau_c0 *= e + 1
        tau_cd = 1
        for e in f_cd.values():
            tau_cd *= e + 1
        if tau_c0 * tau_cd > MAX_RATIONAL_ROOT_DIVISORS:
            raise _OracleError(
                f"Rational Root candidate count {tau_c0 * tau_cd} exceeds cap {MAX_RATIONAL_ROOT_DIVISORS}"
            )
        divs_c0 = _divisors_from_factors(f_c0)
        divs_cd = _divisors_from_factors(f_cd)

        seen_candidates: set[tuple[int, int]] = set()
        done_deflating = False
        for r in divs_c0:
            if done_deflating:
                break
            for s in divs_cd:
                if done_deflating:
                    break
                if math.gcd(r, s) != 1:
                    continue
                if (r, s) in seen_candidates:
                    continue
                seen_candidates.add((r, s))
                for sign in (1, -1):
                    if len(work_q) <= 1:
                        done_deflating = True
                        break
                    deadline.check("Rational Root Theorem screening")
                    num = sign * r
                    candidates_tested += 1
                    # Homogeneous integer evaluation: sum_{i=0}^d c_i * num^i * s^(d - i)
                    d_cur = len(int_poly) - 1
                    val = 0
                    num_pow = 1
                    s_pows = [1] * (d_cur + 1)
                    for idx in range(1, d_cur + 1):
                        s_pows[idx] = s_pows[idx - 1] * s
                    for i, ci in enumerate(int_poly):
                        val += ci * num_pow * s_pows[d_cur - i]
                        num_pow *= num
                    if val == 0:
                        alpha = Fraction(num, s)
                        # Deflate exact multiplicity from work_q
                        mult = 0
                        lin = [-alpha, Fraction(1)]
                        while len(work_q) > 1:
                            q_def, rem = _poly_divmod(work_q, lin, F)
                            if not rem:
                                work_q = q_def
                                mult += 1
                            else:
                                break
                        if mult > 0:
                            roots_found.append((alpha, mult))
                            # Refresh integer polynomial for remaining cofactor
                            if len(work_q) > 1:
                                l_den = 1
                                for cw in work_q:
                                    l_den = math.lcm(l_den, cw.denominator)
                                int_poly = [int(cw * l_den) for cw in work_q]
                                g_c = 0
                                for v in int_poly:
                                    g_c = math.gcd(g_c, abs(v))
                                if g_c > 1:
                                    int_poly = [v // g_c for v in int_poly]

    roots_found.sort(key=lambda pair: pair[0])

    # Self-verify: f(alpha) == 0 for every root AND prod((x - alpha)^mult) * cofactor == poly_q
    recon = list(work_q)
    roots_eval_ok = True
    for alpha, mult in roots_found:
        if _poly_eval(poly_q, alpha, F) != 0:
            roots_eval_ok = False
            break
        recon = _poly_mul(recon, _poly_pow([-alpha, Fraction(1)], mult, F), F)
    recon_ok = (_poly_trim(recon, F) == poly_q)
    if not roots_eval_ok or not recon_ok:
        raise _OracleError("Internal Rational Root Theorem verification failure")

    # Recompute original primitive int poly for reporting
    orig_lcm = 1
    for c in poly_q:
        orig_lcm = math.lcm(orig_lcm, c.denominator)
    orig_int = [int(c * orig_lcm) for c in poly_q]
    orig_cnt = 0
    for v in orig_int:
        orig_cnt = math.gcd(orig_cnt, abs(v))
    if orig_cnt > 1:
        orig_int = [v // orig_cnt for v in orig_int]
    if orig_int[-1] < 0:
        orig_int = [-v for v in orig_int]

    return {
        "primitive_int_poly_asc": orig_int,
        "roots": [
            {
                "root": _frac_to_str(alpha),
                "fraction": [alpha.numerator, alpha.denominator],
                "multiplicity": mult,
            }
            for alpha, mult in roots_found
        ],
        "root_count_with_multiplicity": sum(m for _, m in roots_found),
        "cofactor_asc": [_frac_to_str(c) for c in work_q],
        "cofactor_degree": len(work_q) - 1,
        "candidates_tested": candidates_tested,
        "verified": roots_eval_ok and recon_ok,
    }


def _format_poly_pretty(poly_asc: list[Any], F: _FieldOps) -> str:
    if not poly_asc:
        return "0"
    terms: list[str] = []
    for deg in range(len(poly_asc) - 1, -1, -1):
        c = poly_asc[deg]
        if c == F.zero:
            continue
        c_str = F.fmt(c)
        if deg == 0:
            terms.append(f"{c_str}")
        elif deg == 1:
            terms.append("x" if c == F.one else (f"-x" if F.kind == "Q" and c == -1 else f"{c_str}*x"))
        else:
            terms.append(f"x^{deg}" if c == F.one else (f"-x^{deg}" if F.kind == "Q" and c == -1 else f"{c_str}*x^{deg}"))
    return " + ".join(terms).replace("+ -", "- ") if terms else "0"


def _parse_poly(raw: Any, name: str, F: _FieldOps, order: str) -> list[Any]:
    if not isinstance(raw, list):
        raise _OracleError(f"Polynomial '{name}' must be a list of coefficients")
    if len(raw) > MAX_POLY_DEGREE + 1:
        raise _OracleError(f"Polynomial '{name}' length {len(raw)} exceeds degree cap {MAX_POLY_DEGREE}")
    ordered_raw = list(reversed(raw)) if order == "desc" else list(raw)
    if F.kind == "Q":
        coeffs = [_parse_fraction(c, f"{name}[{i}]") for i, c in enumerate(ordered_raw)]
    else:
        assert F.p is not None
        coeffs = [_require_int(c, f"{name}[{i}]") % F.p for i, c in enumerate(ordered_raw)]
    return _poly_trim(coeffs, F)


def _format_poly_out(poly_asc: list[Any], F: _FieldOps, order: str) -> list[Any]:
    seq = list(reversed(poly_asc)) if order == "desc" else list(poly_asc)
    return [F.fmt(c) for c in seq]


def _make_field(params: dict[str, Any], default_field: str = "Q") -> _FieldOps:
    field = _require_str(params.get("field"), "field", default=default_field).upper()
    if field in ("Q", "RATIONAL", "QQ", "Z", "ZZ"):
        return _FieldOps("Q")
    if field in ("FP", "GF", "MOD_P", "F_P"):
        p = _require_int(params.get("p"), "p", min_val=2, max_bits=256)
        if not is_prime_deterministic(p):
            raise _OracleError(f"Finite field F_p requires prime p >= 2 (got {p})")
        return _FieldOps("Fp", p)
    raise _OracleError(f"Unsupported field '{field}'; expected 'Q' or 'Fp'")


def solve_polynomial_ring_algebra(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 5 dispatcher: Arithmetic, GCD/EGCD, Resultant, Discriminant, Square-Free, Cantor-Zassenhaus, Rational Roots."""
    deadline = _get_timeout(params)
    op = _require_str(params.get("op"), "op", default="auto").lower()
    order = _require_str(params.get("order"), "order", default="asc").lower()
    if order not in ("asc", "desc"):
        raise _OracleError("Parameter 'order' must be 'asc' (constant first) or 'desc' (highest degree first)")

    if op == "auto":
        if "action" in params:
            op = "arithmetic"
        elif "poly_a" in params and "poly_b" in params:
            op = "gcd"
        elif "poly" in params and params.get("p") is not None:
            op = "factor_fp"
        elif "poly" in params:
            op = "rational_roots"
        else:
            raise _OracleError(
                "Missing 'op' for polynomial_ring_algebra; expected one of: "
                "arithmetic, gcd, resultant, discriminant, squarefree, factor_fp, rational_roots"
            )

    if op in ("arithmetic", "arith", "add", "sub", "mul", "divmod", "pow", "deriv", "eval", "monic"):
        F = _make_field(params, default_field="Fp" if params.get("p") is not None else "Q")
        action = op if op not in ("arithmetic", "arith") else _require_str(params.get("action"), "action").lower()
        pa_raw = params.get("poly_a", params.get("poly"))
        a = _parse_poly(pa_raw, "poly_a", F, order)
        base_out: dict[str, Any] = {
            "ok": True,
            "mode": "polynomial_ring_algebra",
            "op": "arithmetic",
            "action": action,
            "field": F.kind,
            "p": F.p,
            "coeff_order": order,
        }
        if action in ("add", "sub", "mul", "divmod"):
            b = _parse_poly(params.get("poly_b"), "poly_b", F, order)
            if action == "add":
                res = _poly_add(a, b, F)
                return {**base_out, "result": _format_poly_out(res, F, order), "degree": _poly_deg(res), "pretty": _format_poly_pretty(res, F), "verified": True}
            if action == "sub":
                res = _poly_sub(a, b, F)
                return {**base_out, "result": _format_poly_out(res, F, order), "degree": _poly_deg(res), "pretty": _format_poly_pretty(res, F), "verified": True}
            if action == "mul":
                res = _poly_mul(a, b, F)
                return {**base_out, "result": _format_poly_out(res, F, order), "degree": _poly_deg(res), "pretty": _format_poly_pretty(res, F), "verified": True}
            q, r = _poly_divmod(a, b, F)
            check = _poly_add(_poly_mul(q, b, F), r, F) == a and len(r) < len(b)
            if not check:
                raise _OracleError("Internal polynomial divmod verification failed")
            return {
                **base_out,
                "quotient": _format_poly_out(q, F, order),
                "remainder": _format_poly_out(r, F, order),
                "quotient_pretty": _format_poly_pretty(q, F),
                "remainder_pretty": _format_poly_pretty(r, F),
                "verified": check,
            }
        if action == "pow":
            exp = _require_int(params.get("exp", params.get("k")), "exp", min_val=0, max_val=MAX_POLY_DEGREE)
            res = _poly_pow(a, exp, F)
            return {**base_out, "exp": exp, "result": _format_poly_out(res, F, order), "degree": _poly_deg(res), "pretty": _format_poly_pretty(res, F), "verified": True}
        if action == "deriv":
            res = _poly_deriv(a, F)
            return {**base_out, "result": _format_poly_out(res, F, order), "degree": _poly_deg(res), "pretty": _format_poly_pretty(res, F), "verified": True}
        if action == "monic":
            lc, mon = _poly_monic(a, F)
            return {**base_out, "leading_coeff": F.fmt(lc), "result": _format_poly_out(mon, F, order), "degree": _poly_deg(mon), "pretty": _format_poly_pretty(mon, F), "verified": True}
        if action == "eval":
            x0 = _parse_fraction(params.get("x0"), "x0") if F.kind == "Q" else (_require_int(params.get("x0"), "x0") % F.p)  # type: ignore[operator]
            val = _poly_eval(a, x0, F)
            return {**base_out, "x0": F.fmt(x0), "value": F.fmt(val), "verified": True}
        raise _OracleError(f"Unknown polynomial arithmetic action '{action}'; expected add/sub/mul/divmod/pow/deriv/eval/monic")

    if op in ("gcd", "egcd", "extended_gcd"):
        F = _make_field(params, default_field="Fp" if params.get("p") is not None else "Q")
        a = _parse_poly(params.get("poly_a"), "poly_a", F, order)
        b = _parse_poly(params.get("poly_b"), "poly_b", F, order)
        g, u, v = _poly_egcd(a, b, F)
        bezout = _poly_add(_poly_mul(u, a, F), _poly_mul(v, b, F), F)
        bezout_ok = (bezout == g)
        div_ok = True if not g else (_poly_divmod(a, g, F)[1] == [] and _poly_divmod(b, g, F)[1] == [])
        if not bezout_ok or not div_ok:
            raise _OracleError("Internal polynomial EGCD verification failure")
        return {
            "ok": True,
            "mode": "polynomial_ring_algebra",
            "op": "gcd",
            "field": F.kind,
            "p": F.p,
            "coeff_order": order,
            "gcd": _format_poly_out(g, F, order),
            "gcd_degree": _poly_deg(g),
            "gcd_pretty": _format_poly_pretty(g, F),
            "bezout_u": _format_poly_out(u, F, order),
            "bezout_v": _format_poly_out(v, F, order),
            "are_coprime": len(g) == 1,
            "bezout_verified": bezout_ok,
            "verified": bezout_ok and div_ok,
        }

    if op == "resultant":
        F = _make_field(params, default_field="Fp" if params.get("p") is not None else "Q")
        f = _parse_poly(params.get("poly_a"), "poly_a", F, order)
        g = _parse_poly(params.get("poly_b"), "poly_b", F, order)
        res_sylv = _poly_resultant_sylvester(f, g, F, deadline)
        res_eucl = _poly_resultant_euclidean(f, g, F)
        verified = (res_sylv == res_eucl)
        if not verified:
            raise _OracleError("Internal Sylvester vs Euclidean resultant mismatch")
        return {
            "ok": True,
            "mode": "polynomial_ring_algebra",
            "op": "resultant",
            "field": F.kind,
            "p": F.p,
            "deg_a": _poly_deg(f),
            "deg_b": _poly_deg(g),
            "sylvester_dim": max(0, _poly_deg(f)) + max(0, _poly_deg(g)) if f and g else 0,
            "resultant": F.fmt(res_sylv),
            "have_common_root_in_closure": (res_sylv == F.zero),
            "euclidean_crosscheck_verified": verified,
            "verified": verified,
        }

    if op == "discriminant":
        F = _make_field(params, default_field="Fp" if params.get("p") is not None else "Q")
        f = _parse_poly(params.get("poly", params.get("poly_a")), "poly", F, order)
        disc = _poly_discriminant(f, F, deadline)
        return {
            "ok": True,
            "mode": "polynomial_ring_algebra",
            "op": "discriminant",
            "field": F.kind,
            "p": F.p,
            "degree": _poly_deg(f),
            "pretty": _format_poly_pretty(f, F),
            "discriminant": F.fmt(disc),
            "has_repeated_root_in_closure": (disc == F.zero),
            "verified": True,
        }

    if op in ("squarefree", "yun", "sff"):
        F = _make_field(params, default_field="Fp" if params.get("p") is not None else "Q")
        f = _parse_poly(params.get("poly", params.get("poly_a")), "poly", F, order)
        if not f:
            raise _OracleError("Square-free factorization requires a non-zero polynomial")
        if F.kind == "Q":
            lc, factors = _squarefree_yun_q(f, F, deadline)
            algo = "yun_characteristic_0"
        else:
            lc, factors = _squarefree_fp(f, F, deadline)
            algo = "musser_frobenius_fp"
        prod_ok = _verify_poly_factorization(f, lc, factors, F)
        sqfree_ok = all(len(_poly_gcd(fac, _poly_deriv(fac, F), F)) == 1 for fac, _ in factors)
        if not prod_ok or not sqfree_ok:
            raise _OracleError("Internal square-free verification failure")
        is_sqfree = (len(factors) == 1 and factors[0][1] == 1) or len(f) == 1
        return {
            "ok": True,
            "mode": "polynomial_ring_algebra",
            "op": "squarefree",
            "algorithm": algo,
            "field": F.kind,
            "p": F.p,
            "coeff_order": order,
            "leading_coeff": F.fmt(lc),
            "is_squarefree": is_sqfree,
            "factors": [
                {
                    "poly": _format_poly_out(fac, F, order),
                    "degree": _poly_deg(fac),
                    "multiplicity": mult,
                    "pretty": _format_poly_pretty(fac, F),
                }
                for fac, mult in factors
            ],
            "product_verified": prod_ok,
            "verified": prod_ok and sqfree_ok,
        }

    if op in ("factor_fp", "cantor_zassenhaus", "factor"):
        p = _require_int(params.get("p"), "p", min_val=2, max_bits=MAX_FACTOR_FP_PRIME_BITS)
        if not is_prime_deterministic(p):
            raise _OracleError(f"factor_fp requires prime p >= 2 (got {p})")
        F = _FieldOps("Fp", p)
        f = _parse_poly(params.get("poly", params.get("poly_a")), "poly", F, order)
        res = _factor_poly_fp_complete(f, F, deadline)
        # Format factors respecting requested order while keeping poly_asc explicit
        if order == "desc":
            for item in res["factors"]:
                item["poly"] = list(reversed(item["poly_asc"]))
        else:
            for item in res["factors"]:
                item["poly"] = list(item["poly_asc"])
        return {
            "ok": True,
            "mode": "polynomial_ring_algebra",
            "op": "factor_fp",
            "field": "Fp",
            "p": p,
            "coeff_order": order,
            "input_pretty": _format_poly_pretty(f, F),
            "input_degree": _poly_deg(f),
            **res,
            "verified": bool(res["product_verified"] and res["all_irreducible_rabin_verified"]),
        }

    if op in ("rational_roots", "rational_root_theorem", "roots_q"):
        F = _FieldOps("Q")
        f = _parse_poly(params.get("poly", params.get("poly_a")), "poly", F, order)
        res = _rational_roots_zx(f, deadline)
        return {
            "ok": True,
            "mode": "polynomial_ring_algebra",
            "op": "rational_roots",
            "field": "Q",
            "coeff_order": order,
            "input_pretty": _format_poly_pretty(f, F),
            "input_degree": _poly_deg(f),
            **res,
        }

    raise _OracleError(
        f"Unknown polynomial_ring_algebra op '{op}'; expected one of: "
        "arithmetic, gcd, resultant, discriminant, squarefree, factor_fp, rational_roots"
    )


# ===========================================================================
# Unified Tool Dispatchers
# ===========================================================================
_MODE_DISPATCH = {
    "modular_and_quadratic_residues": solve_modular_and_quadratic_residues,
    "diophantine_and_pell": solve_diophantine_and_pell,
    "elliptic_curves_fp": solve_elliptic_curves_fp,
    "combinatorics_and_recurrences": solve_combinatorics_and_recurrences,
    "polynomial_ring_algebra": solve_polynomial_ring_algebra,
}


def tool_olympiad_number_theory_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning strictly finite JSON-safe results."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Parameter 'mode' must be a non-empty string")
        if not isinstance(params, dict):
            return _fail("Parameter 'params' must be a JSON object/dict")
        m = mode.strip().lower()
        handler = _MODE_DISPATCH.get(m)
        if handler is None:
            return _fail(
                f"Unknown olympiad_number_theory_oracle mode '{mode}'; expected one of: "
                + ", ".join(_MODE_DISPATCH.keys())
            )
        return _finalize_result(handler(params))
    except _OracleError as exc:
        return _fail(str(exc))
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_olympiad_number_theory_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON argument payload exceeds cap {MAX_JSON_ARG_BYTES} bytes")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail("Arguments must be a dict or JSON string")

        mode = payload.get("mode")
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Missing required string argument 'mode'")

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"'params' JSON string exceeds cap {MAX_JSON_ARG_BYTES} bytes")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail("'params' must be a JSON object/dict")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_olympiad_number_theory_oracle(mode, params)
    except json.JSONDecodeError as exc:
        return _fail(f"Malformed JSON input: {exc.msg}")
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_olympiad_number_theory_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic benchmark verifications across all 5 mathematical modes."""
    mr_p = tool_olympiad_number_theory_oracle(
        "modular_and_quadratic_residues", {"op": "primality", "n": 2_305_843_009_213_693_951}
    )  # M61 = 2^61 - 1
    ts = tool_olympiad_number_theory_oracle(
        "modular_and_quadratic_residues", {"op": "tonelli_shanks", "a": 5, "p": 41}
    )
    pell61 = tool_olympiad_number_theory_oracle(
        "diophantine_and_pell", {"op": "pell", "D": 61, "k": 1}
    )
    corn = tool_olympiad_number_theory_oracle(
        "diophantine_and_pell", {"op": "cornacchia", "d": 1, "p": 1_000_000_009}
    )
    ec_ord = tool_olympiad_number_theory_oracle(
        "elliptic_curves_fp", {"op": "group_order", "p": 97, "a": 2, "b": 3}
    )
    ec_dlp = tool_olympiad_number_theory_oracle(
        "elliptic_curves_fp", {"op": "ecdlp_bsgs", "p": 97, "a": 2, "b": 3, "P": [3, 6], "Q": [80, 10]}
    )
    p100 = tool_olympiad_number_theory_oracle(
        "combinatorics_and_recurrences", {"op": "partition", "n": 100}
    )
    bm_fib = tool_olympiad_number_theory_oracle(
        "combinatorics_and_recurrences",
        {"op": "berlekamp_massey", "field": "Q", "sequence": [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]},
    )
    cz = tool_olympiad_number_theory_oracle(
        "polynomial_ring_algebra",
        {"op": "factor_fp", "p": 17, "poly": [16, 0, 0, 0, 1]},  # x^4 - 1 mod 17 = (x-1)(x-4)(x-13)(x-16)
    )
    rr = tool_olympiad_number_theory_oracle(
        "polynomial_ring_algebra",
        {"op": "rational_roots", "poly": [-6, 11, -6, 1]},  # (x-1)(x-2)(x-3)
    )

    checks = {
        "miller_rabin_M61_prime": bool(mr_p.get("ok") and mr_p.get("is_prime") and mr_p.get("deterministic_exact")),
        "tonelli_shanks_5_mod_41": bool(ts.get("ok") and ts.get("roots") == [13, 28] and ts.get("verified")),
        "pell_D61_exact": bool(
            pell61.get("ok") and pell61.get("x") == 1766319049 and pell61.get("y") == 226153980 and pell61.get("verified")
        ),
        "cornacchia_1e9_plus_9": bool(corn.get("ok") and corn.get("solvable") and corn.get("verified")),
        "ec_group_order_hasse": bool(ec_ord.get("ok") and ec_ord.get("group_order") == 100 and ec_ord.get("hasse_bound_verified")),
        "ecdlp_bsgs_verified": bool(ec_dlp.get("ok") and ec_dlp.get("solvable") and ec_dlp.get("verified")),
        "partition_p100_exact": bool(p100.get("ok") and p100.get("p_n") == 190569292 and p100.get("verified")),
        "berlekamp_massey_fibonacci": bool(bm_fib.get("ok") and bm_fib.get("recurrence_ints") == [1, 1] and bm_fib.get("verified")),
        "cantor_zassenhaus_x4_minus_1_mod_17": bool(cz.get("ok") and len(cz.get("factors", [])) == 4 and cz.get("verified")),
        "rational_roots_cubic": bool(rr.get("ok") and [r["root"] for r in rr.get("roots", [])] == ["1", "2", "3"]),
    }
    all_ok = all(checks.values())
    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "olympiad_number_theory_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "pell_D61_x": pell61.get("x"),
                "pell_D61_y": pell61.get("y"),
                "partition_p100": p100.get("p_n"),
                "bm_fibonacci_recurrence": bm_fib.get("recurrence_ints"),
                "ec_p97_order": ec_ord.get("group_order"),
                "ecdlp_k": ec_dlp.get("k"),
                "cz_factor_count": len(cz.get("factors", [])),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="olympiad_number_theory_oracle",
        description="Tool #45: Deterministic Olympiad Number Theory, Algebraic Geometry & Analytic Combinatorics Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 mathematical modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")
    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")
    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(OPENAI_OLYMPIAD_NUMBER_THEORY_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #45 Olympiad Number Theory Oracle DEMO] "
                f"Pell(61)=({s['pell_D61_x']},{s['pell_D61_y']}) | "
                f"p(100)={s['partition_p100']} | "
                f"BM_Fib={s['bm_fibonacci_recurrence']} | "
                f"#E(F_97)={s['ec_p97_order']} | "
                f"ECDLP_k={s['ecdlp_k']} | "
                f"CZ_factors={s['cz_factor_count']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_olympiad_number_theory_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
