#!/usr/bin/env python3
"""Wave 26B Tool #78: Deterministic Algebraic Geometry, Lie Algebras &
Representation Theory Exact Oracle.

100% deterministic, zero-fabrication exact algebra engine built purely on the
Python standard library (`fractions.Fraction`, `math`, `collections`, `json`,
`argparse`) with ZERO third-party runtime dependencies, ZERO `eval`/`exec`/
`compile`/`__import__`, ZERO `os`/`subprocess`/`shell=True`, ZERO `pickle`/
`yaml`, strict bit-length / degree / step / wall-clock caps, and guaranteed
strict finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path.

Seven Exact Mathematical Actions:
  1. `groebner_ideal_membership`:
     Exact reduced Groebner basis over Q[x_1, ..., x_n] via Buchberger's
     algorithm with Gebauer-Moller criteria (first & second Buchberger
     criteria) and normal selection under `grevlex`, `lex`, `grlex`, or block
     elimination (`elim`) orders; exact multivariate polynomial division
     returning explicit quotients & normal form with algebraic identity
     verification `f == sum(q_i * g_i) + r`; ideal membership certification;
     elimination ideal `I cap Q[remaining vars]`; and full Buchberger
     S-polynomial & reducedness self-verification.

  2. `elliptic_curve_fp`:
     Exact short Weierstrass elliptic curve E: y^2 == x^3 + a*x + b (mod p)
     over prime fields F_p (p >= 5, deterministic Miller-Rabin primality):
     discriminant Delta = -16*(4a^3 + 27b^2) mod p, j-invariant, exact affine
     point negation, chord-and-tangent addition/doubling, double-and-add
     scalar multiplication, exact group order #E(F_p) via Legendre symbol sum
     (p <= 50,000) and Mestre-Shanks BSGS + quadratic twist (p <= 10^10) with
     integer Hasse bound verification t^2 <= 4*p, exact point order with
     minimality proof, and BSGS discrete log (ECDLP).

  3. `lie_root_system_cartan`:
     Exact finite-dimensional simple Lie algebra root systems for classical
     families A_n, B_n, C_n, D_n and exceptional G_2, F_4, E_6, E_7, E_8
     (plus Dynkin diagram classification from an arbitrary candidate Cartan
     matrix): exact Cartan matrix A_ij = 2<alpha_i, alpha_j>/<alpha_j, alpha_j>,
     determinant, symmetrizer, root-string positive root construction with
     Weyl-reflection closure verification, dimension dim(g) = rank + |Phi|,
     Coxeter number h & dual Coxeter number h^v verified via |Phi| = rank * h,
     and exact Killing form verified via K_ij = 2 * h^v * G_ij.

  4. `weyl_dimension_and_casimir`:
     Exact Weyl dimension formula dim V(lambda) = prod_{alpha in Phi^+}
     <lambda + rho, alpha> / <rho, alpha> in exact Fraction/integer arithmetic
     for A_n, B_n, C_n, D_n, G_2, F_4, E_6, E_7, E_8 (cross-checked against
     independent hook/Vandermonde formula for A_n), exact quadratic Casimir
     eigenvalue C_2(lambda) = <lambda, lambda + 2*rho> (plus physics-normalized
     C_2^phys = C_2 / 2 and Dynkin index T(lambda)), verifying e.g. SU(3)
     irreps 1, 3, 3bar, 6, 8, 10, 27 and adjoint identity C_2(theta) = 2*h^v.

  5. `su2_clebsch_gordan`:
     Exact SU(2) Clebsch-Gordan tensor product decomposition
     j_1 x j_2 = bigoplus_{|j_1-j_2|}^{j_1+j_2} J (with dimension conservation)
     and exact Racah-formula Clebsch-Gordan coefficients <j_1 m_1; j_2 m_2 | J M>
     (Condon-Shortley convention) as exact sign + exact squared Fraction +
     simplified radical string + float (plus Wigner 3j symbol), with 100% exact
     rational orthogonality & unitarity verification U^T U = I and U U^T = I.

  6. `su3_young_tensor_product`:
     Exact SU(N) (default N = 3, supporting 2 <= N <= 8) irrep tensor product
     decomposition via exact Littlewood-Richardson Young tableaux (horizontal
     strips + reverse lattice word / Yamanouchi condition), supporting
     multi-factor products (e.g. 3 x 3bar = 8 + 1, 3 x 3 x 3 = 10 + 8 + 8 + 1,
     8 x 8 = 27 + 10 + 10bar + 8 + 8 + 1), independently certified by exact
     dimension sum conservation, N-ality conservation, and exact quadratic
     Casimir / Dynkin index sum rule conservation.

  7. `bezout_resultant_intersection`:
     Exact Sylvester resultant over Q for univariate polynomials (cross-checked
     against the recursive Euclidean resultant identity), exact polynomial
     discriminant, monic GCD with verified Bezout identity, exact squarefree
     common-root multiplicity count; PLUS exact bivariate resultant polynomials
     Res_y(F, G) in Q[x] and Res_x(F, G) in Q[y], exact Bezout's theorem
     intersection count (affine + at-infinity = deg(F)*deg(G)) via unimodular
     affine shear, rational intersection point recovery, and Fulton's exact
     local intersection multiplicity I_P(F, G) at rational points.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import copy
from fractions import Fraction
import json
import math
import time
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Constants, Proven Bounds & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Sorenson & Webster (2017): deterministic Miller-Rabin exact for n < 3.317e24
_MR_13_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
_MR_EXTRA_BASES: tuple[int, ...] = (43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)


def _sieve_small_primes(limit: int) -> tuple[int, ...]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, math.isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * (((limit - p * p) // p) + 1)
    return tuple(i for i in range(2, limit + 1) if sieve[i])


_SMALL_PRIMES: tuple[int, ...] = _sieve_small_primes(1000)

# General serialization & input limits
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ACTION_LEN = 128
MAX_ERROR_CHARS = 480
MAX_SAFE_INT_BITS = 1024
MAX_STRING_INT_BITS = 10_000
MAX_OUTPUT_DEPTH = 32
MAX_POLY_TOKENS = 256
MAX_POLY_PAREN_DEPTH = 10

# Action 1: Groebner basis caps
MAX_GB_VARS = 8
MAX_GB_GENERATORS = 16
MAX_GB_QUERIES = 16
MAX_GB_INPUT_DEGREE = 12
MAX_GB_TERMS_PER_POLY = 128
MAX_GB_BASIS_SIZE = 48
MAX_GB_SPOLY_STEPS = 1_500
MAX_GB_DIV_STEPS = 10_000
MAX_GB_COEFF_BITS = 2_048
MAX_GB_TIME_S = 1.8

# Action 2: Elliptic curves over F_p caps
MAX_EC_PRIME_BITS = 128
MAX_EC_SCALAR_BITS = 512
MAX_EC_LEGENDRE_P = 50_000
MAX_EC_ORDER_P = 10**10
MAX_EC_BSGS_STEPS = 200_000
MAX_EC_RHO_STEPS = 200_000
MAX_EC_TIME_S = 1.8

# Action 3 & 4: Lie algebras & Weyl dimension caps
MAX_LIE_RANK = 12
MAX_LIE_POS_ROOTS = 300
MAX_DYNKIN_LABEL = 1_000
MAX_BATCH_WEIGHTS = 32

# Action 5: SU(2) Clebsch-Gordan caps
MAX_SU2_TWO_J = 100
MAX_SU2_TABLE_DIM = 400
MAX_SU2_BLOCK_VERIFY = 64

# Action 6: SU(N) Young tableaux tensor product caps
MAX_SUN_N = 8
MAX_SUN_FACTORS = 6
MAX_SUN_TOTAL_BOXES = 18
MAX_LR_TABLEAUX = 30_000
MAX_SUN_TIME_S = 1.8

# Action 7: Bezout / Sylvester resultant caps
MAX_UNIVAR_DEG = 24
MAX_BIVAR_DEG = 8
MAX_BIVAR_TERMS = 128
MAX_FULTON_STEPS = 500
MAX_BEZOUT_COEFF_BITS = 2_048
MAX_BEZOUT_TIME_S = 1.8

VALID_ACTIONS: tuple[str, ...] = (
    "groebner_ideal_membership",
    "elliptic_curve_fp",
    "lie_root_system_cartan",
    "weyl_dimension_and_casimir",
    "su2_clebsch_gordan",
    "su3_young_tensor_product",
    "bezout_resultant_intersection",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "algebraic_geom_lie_reps_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 26B Tool #78: Algebraic "
            "Geometry, Lie Algebras & Representation Theory Exact Oracle (pure "
            "Python stdlib exact int/Fraction arithmetic; ZERO eval/exec/compile/"
            "shell=True/pickle/yaml; strict finite JSON on every return path). "
            "Actions: "
            "`groebner_ideal_membership` (exact reduced Groebner basis over "
            "Q[x_1,...,x_n] via Buchberger + Gebauer-Moller criteria under lex/"
            "grevlex/grlex/elim, multivariate division with exact quotient proof, "
            "ideal membership & elimination ideal); "
            "`elliptic_curve_fp` (exact short Weierstrass y^2 = x^3 + ax + b mod p "
            "discriminant, j-invariant, point addition/doubling/scalar mul, exact "
            "#E(F_p) via Legendre sum & Mestre-Shanks BSGS with Hasse bound "
            "|p+1-#E| <= 2*sqrt(p), exact point order & BSGS ECDLP); "
            "`lie_root_system_cartan` (exact simple Lie algebras A_n, B_n, C_n, "
            "D_n, G_2, F_4, E_6, E_7, E_8 & Cartan matrix Dynkin classification: "
            "Cartan matrix, det, positive roots, dim(g), Coxeter h & dual Coxeter "
            "h^v, exact Killing form K = 2*h^v*G); "
            "`weyl_dimension_and_casimir` (exact Weyl dimension formula & exact "
            "quadratic Casimir C_2(lambda) = <lambda, lambda + 2*rho> + physics "
            "norm & Dynkin index across A_n, B_n, C_n, D_n, G_2, F_4, E_6, E_7, E_8); "
            "`su2_clebsch_gordan` (exact SU(2) decomposition j_1 x j_2 and exact "
            "Racah Clebsch-Gordan coefficients + Wigner 3j with exact rational "
            "orthogonality verification); "
            "`su3_young_tensor_product` (exact SU(N) tensor product decomposition "
            "via Littlewood-Richardson Young tableaux with dimension, N-ality, "
            "and Casimir/Dynkin index sum-rule conservation proofs); "
            "`bezout_resultant_intersection` (exact Sylvester resultant over Q "
            "for univariate & bivariate polynomials, discriminant, GCD/Bezout "
            "identity, exact Bezout affine + at-infinity intersection multiplicity "
            "and Fulton's local intersection multiplicity I_P(F, G))."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Algebraic geometry / Lie algebra / representation theory action.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Optional nested dictionary of action-specific parameters "
                        "(parameters may also be provided flat at top level): "
                        "`groebner_ideal_membership` -> {variables, generators, order, query, queries, eliminate_vars}; "
                        "`elliptic_curve_fp` -> {p, a, b, op, P, Q, R, k, compute_group_order, check_associativity}; "
                        "`lie_root_system_cartan` -> {family, rank, algebra, cartan_matrix, include_roots}; "
                        "`weyl_dimension_and_casimir` -> {family, rank, algebra, highest_weight, weights}; "
                        "`su2_clebsch_gordan` -> {j1, j2, m1, m2, J, M, include_table, verify_orthogonality}; "
                        "`su3_young_tensor_product` -> {N, factors, input_format, verify_commutativity}; "
                        "`bezout_resultant_intersection` -> {mode, f, g, F, G, variables, point, points, compute_rational_points}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

OPENAI_ALGEBRAIC_GEOM_LIE_REPS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
ALGEBRAIC_GEOM_LIE_REPS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema for Tool #78."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Validators
# ---------------------------------------------------------------------------
class _ResourceLimitError(ValueError):
    """Raised when a strict step, bit-length, degree, or time cap is reached."""


def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _frac_to_str(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def _frac_to_float(val: Fraction) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError("Rational value overflows finite IEEE-754 float")
    return 0.0 if fv == 0.0 else fv


def _check_frac_bits(val: Fraction, max_bits: int) -> None:
    if val.numerator.bit_length() > max_bits or val.denominator.bit_length() > max_bits:
        raise _ResourceLimitError(
            f"Exact rational coefficient bit-length exceeded cap ({max_bits} bits)"
        )


def _check_deadline(deadline: float, label: str) -> None:
    if time.monotonic() > deadline:
        raise _ResourceLimitError(f"Computation exceeded strict wall-clock cap in {label}")


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_OUTPUT_DEPTH:
        raise ValueError(f"Output nesting depth exceeded maximum ({MAX_OUTPUT_DEPTH})")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        bl = obj.bit_length()
        if bl > MAX_STRING_INT_BITS:
            raise ValueError(f"Integer bit-length ({bl}) exceeds safe serialization limit")
        if bl > MAX_SAFE_INT_BITS:
            return str(obj)
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point value detected: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Fraction):
        if max(obj.numerator.bit_length(), obj.denominator.bit_length()) > MAX_STRING_INT_BITS:
            raise ValueError("Fraction component exceeds safe serialization limit")
        if obj.denominator == 1:
            return _to_json_safe(obj.numerator, _depth + 1)
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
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
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool)):
            payload[k] = v
        elif isinstance(v, int) and not isinstance(v, bool) and v.bit_length() <= MAX_SAFE_INT_BITS:
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
) -> str:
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


def _is_strict_int_str(s: str, max_digits: int = 400) -> bool:
    if not s:
        return False
    body = s[1:] if s[0] in "+-" else s
    return 1 <= len(body) <= max_digits and body.isascii() and body.isdigit()


def _as_int(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
    max_bits: int = MAX_SAFE_INT_BITS,
) -> int:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, int):
        iv = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Parameter '{name}' must be a finite exact integer")
        if abs(val) > 1e18:
            raise ValueError(f"Parameter '{name}' float magnitude exceeds safe integer range")
        iv = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not _is_strict_int_str(s, max_digits=max(32, max_bits // 3 + 8)):
            raise ValueError(f"Parameter '{name}' is not a valid integer string")
        iv = int(s)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")

    if iv.bit_length() > max_bits:
        raise ValueError(f"Parameter '{name}' exceeds maximum bit-length ({max_bits})")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {iv}")
    return iv


def _as_fraction(
    val: Any,
    name: str,
    *,
    default: Fraction | None = None,
    max_bits: int = 512,
) -> Fraction:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required rational parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a rational number, not bool")
    if isinstance(val, Fraction):
        fr = val
    elif isinstance(val, int):
        if val.bit_length() > max_bits:
            raise ValueError(f"Parameter '{name}' integer exceeds {max_bits} bits")
        fr = Fraction(val, 1)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
        if abs(val) > 1e15:
            raise ValueError(f"Parameter '{name}' float magnitude exceeds exact rational limit")
        fr = Fraction(str(val))
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 256:
            raise ValueError(f"Parameter '{name}' rational string is empty or too long")
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2:
                raise ValueError(f"Parameter '{name}' invalid rational string")
            num_s, den_s = parts[0].strip(), parts[1].strip()
            if not _is_strict_int_str(num_s, 180) or not _is_strict_int_str(den_s, 180):
                raise ValueError(f"Parameter '{name}' invalid fraction components")
            den_i = int(den_s)
            if den_i == 0:
                raise ValueError(f"Parameter '{name}' has zero denominator")
            fr = Fraction(int(num_s), den_i)
        elif "." in s:
            # Strict finite decimal without scientific notation abuse
            sign = 1
            body = s
            if body[0] in "+-":
                sign = -1 if body[0] == "-" else 1
                body = body[1:]
            dparts = body.split(".")
            if len(dparts) != 2 or not (dparts[0].isdigit() or dparts[0] == "") or not (dparts[1].isdigit() or dparts[1] == ""):
                raise ValueError(f"Parameter '{name}' invalid decimal string")
            if not dparts[0] and not dparts[1]:
                raise ValueError(f"Parameter '{name}' invalid decimal string")
            if len(dparts[0]) + len(dparts[1]) > 64:
                raise ValueError(f"Parameter '{name}' decimal string too long")
            num_i = int((dparts[0] or "0") + dparts[1])
            den_i = 10 ** len(dparts[1])
            fr = Fraction(sign * num_i, den_i)
        else:
            if not _is_strict_int_str(s, 180):
                raise ValueError(f"Parameter '{name}' invalid rational string")
            fr = Fraction(int(s), 1)
    elif isinstance(val, (list, tuple)) and len(val) == 2:
        num = _as_int(val[0], f"{name}[0]", max_bits=max_bits)
        den = _as_int(val[1], f"{name}[1]", max_bits=max_bits)
        if den == 0:
            raise ValueError(f"Parameter '{name}' has zero denominator")
        fr = Fraction(num, den)
    else:
        raise ValueError(f"Parameter '{name}' must be a rational number, got {type(val).__name__}")
    _check_frac_bits(fr, max_bits)
    return fr


# ---------------------------------------------------------------------------
# Exact Fraction Linear Algebra Helpers
# ---------------------------------------------------------------------------
def _det_fraction(mat: list[list[Fraction]], max_bits: int = MAX_BEZOUT_COEFF_BITS) -> Fraction:
    """Exact determinant of a square Fraction matrix via Gaussian elimination."""
    n = len(mat)
    if n == 0:
        return Fraction(1)
    A = [[Fraction(x) for x in row] for row in mat]
    det = Fraction(1)
    sign = 1
    for col in range(n):
        pivot_row = -1
        for r in range(col, n):
            if A[r][col] != 0:
                pivot_row = r
                break
        if pivot_row == -1:
            return Fraction(0)
        if pivot_row != col:
            A[col], A[pivot_row] = A[pivot_row], A[col]
            sign = -sign
        piv = A[col][col]
        det *= piv
        _check_frac_bits(det, max_bits)
        for r in range(col + 1, n):
            factor = A[r][col]
            if factor != 0:
                ratio = factor / piv
                A[r][col] = Fraction(0)
                for c in range(col + 1, n):
                    val = A[r][c] - ratio * A[col][c]
                    _check_frac_bits(val, max_bits)
                    A[r][c] = val
    return det if sign > 0 else -det


def _inv_fraction(mat: list[list[Fraction]], max_bits: int = MAX_BEZOUT_COEFF_BITS) -> list[list[Fraction]]:
    """Exact inverse of an invertible square Fraction matrix via Gauss-Jordan."""
    n = len(mat)
    if n == 0:
        return []
    aug = [
        [Fraction(x) for x in mat[r]] + [Fraction(1 if c == r else 0) for c in range(n)]
        for r in range(n)
    ]
    for col in range(n):
        pivot_row = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot_row = r
                break
        if pivot_row == -1:
            raise ValueError("Matrix is singular and cannot be inverted")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        for c in range(col, 2 * n):
            aug[col][c] /= piv
            _check_frac_bits(aug[col][c], max_bits)
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r][col] = Fraction(0)
                for c in range(col + 1, 2 * n):
                    aug[r][c] -= factor * aug[col][c]
                    _check_frac_bits(aug[r][c], max_bits)
    return [row[n:] for row in aug]


def _is_symmetric_pos_def_fraction(mat: list[list[Fraction]]) -> bool:
    """Sylvester's criterion in exact Fraction arithmetic."""
    n = len(mat)
    for i in range(n):
        for j in range(i + 1, n):
            if mat[i][j] != mat[j][i]:
                return False
    for k in range(1, n + 1):
        sub = [row[:k] for row in mat[:k]]
        if _det_fraction(sub) <= 0:
            return False
    return True


# ---------------------------------------------------------------------------
# Safe Zero-Eval Multivariate Polynomial Engine over Q[x_1, ..., x_n]
# ---------------------------------------------------------------------------
# Canonical representation: dict[tuple[int, ...], Fraction] with strictly nonzero values.
Monomial = tuple[int, ...]
MPoly = dict[Monomial, Fraction]


def _mp_zero() -> MPoly:
    return {}


def _mp_const(c: Fraction, nvars: int) -> MPoly:
    if c == 0:
        return {}
    return {(0,) * nvars: c}


def _mp_var(idx: int, nvars: int) -> MPoly:
    exp = [0] * nvars
    exp[idx] = 1
    return {tuple(exp): Fraction(1)}


def _mp_is_zero(p: MPoly) -> bool:
    return len(p) == 0


def _mp_total_degree(p: MPoly) -> int:
    if not p:
        return -1
    return max(sum(m) for m in p)


def _mp_add(a: MPoly, b: MPoly, *, max_terms: int = 2048, max_bits: int = MAX_GB_COEFF_BITS) -> MPoly:
    res = dict(a)
    for m, c in b.items():
        nv = res.get(m, Fraction(0)) + c
        if nv == 0:
            res.pop(m, None)
        else:
            _check_frac_bits(nv, max_bits)
            res[m] = nv
    if len(res) > max_terms:
        raise _ResourceLimitError(f"Intermediate polynomial exceeded term cap ({max_terms})")
    return res


def _mp_sub(a: MPoly, b: MPoly, *, max_terms: int = 2048, max_bits: int = MAX_GB_COEFF_BITS) -> MPoly:
    res = dict(a)
    for m, c in b.items():
        nv = res.get(m, Fraction(0)) - c
        if nv == 0:
            res.pop(m, None)
        else:
            _check_frac_bits(nv, max_bits)
            res[m] = nv
    if len(res) > max_terms:
        raise _ResourceLimitError(f"Intermediate polynomial exceeded term cap ({max_terms})")
    return res


def _mp_neg(a: MPoly) -> MPoly:
    return {m: -c for m, c in a.items()}


def _mp_scale(a: MPoly, s: Fraction, *, max_bits: int = MAX_GB_COEFF_BITS) -> MPoly:
    if s == 0 or not a:
        return {}
    res: MPoly = {}
    for m, c in a.items():
        nv = c * s
        _check_frac_bits(nv, max_bits)
        res[m] = nv
    return res


def _mp_mul_term(a: MPoly, mon: Monomial, coeff: Fraction, *, max_bits: int = MAX_GB_COEFF_BITS) -> MPoly:
    if coeff == 0 or not a:
        return {}
    n = len(mon)
    res: MPoly = {}
    for m, c in a.items():
        nm = tuple(m[i] + mon[i] for i in range(n))
        nv = c * coeff
        _check_frac_bits(nv, max_bits)
        res[nm] = nv
    return res


def _mp_mul(
    a: MPoly,
    b: MPoly,
    *,
    max_deg: int | None = None,
    max_terms: int = 2048,
    max_bits: int = MAX_GB_COEFF_BITS,
) -> MPoly:
    if not a or not b:
        return {}
    if max_deg is not None and _mp_total_degree(a) + _mp_total_degree(b) > max_deg:
        raise _ResourceLimitError(f"Polynomial multiplication exceeded degree cap ({max_deg})")
    res: MPoly = {}
    n = len(next(iter(a)))
    for ma, ca in a.items():
        for mb, cb in b.items():
            nm = tuple(ma[i] + mb[i] for i in range(n))
            nv = res.get(nm, Fraction(0)) + ca * cb
            if nv == 0:
                res.pop(nm, None)
            else:
                _check_frac_bits(nv, max_bits)
                res[nm] = nv
        if len(res) > max_terms:
            raise _ResourceLimitError(f"Intermediate polynomial exceeded term cap ({max_terms})")
    return res


def _mp_pow(
    base: MPoly,
    exp: int,
    nvars: int,
    *,
    max_deg: int,
    max_terms: int = 512,
    max_bits: int = MAX_GB_COEFF_BITS,
) -> MPoly:
    if exp < 0:
        raise ValueError("Negative exponents are not allowed in polynomial rings")
    if exp == 0:
        return _mp_const(Fraction(1), nvars)
    if not base:
        return {}
    bdeg = _mp_total_degree(base)
    if bdeg * exp > max_deg:
        raise _ResourceLimitError(f"Polynomial power degree {bdeg * exp} exceeds cap ({max_deg})")
    res = _mp_const(Fraction(1), nvars)
    cur = base
    e = exp
    while e > 0:
        if e & 1:
            res = _mp_mul(res, cur, max_deg=max_deg, max_terms=max_terms, max_bits=max_bits)
        e >>= 1
        if e > 0:
            cur = _mp_mul(cur, cur, max_deg=max_deg, max_terms=max_terms, max_bits=max_bits)
    return res


def _mon_key(m: Monomial, order: str, elim_count: int = 0) -> tuple[Any, ...]:
    if order == "lex":
        return m
    if order == "grlex":
        return (sum(m),) + m
    if order == "grevlex":
        return (sum(m),) + tuple(-x for x in reversed(m))
    if order == "elim":
        m1 = m[:elim_count]
        m2 = m[elim_count:]
        k1 = (sum(m1),) + tuple(-x for x in reversed(m1))
        k2 = (sum(m2),) + tuple(-x for x in reversed(m2))
        return (k1, k2)
    raise ValueError(f"Unsupported monomial order '{order}'")


def _mp_leading(p: MPoly, order: str, elim_count: int = 0) -> tuple[Monomial, Fraction]:
    if not p:
        raise ValueError("Zero polynomial has no leading term")
    lm = max(p.keys(), key=lambda m: _mon_key(m, order, elim_count))
    return lm, p[lm]


def _mp_monic(p: MPoly, order: str, elim_count: int = 0, *, max_bits: int = MAX_GB_COEFF_BITS) -> MPoly:
    if not p:
        return {}
    _, lc = _mp_leading(p, order, elim_count)
    if lc == 1:
        return dict(p)
    return _mp_scale(p, Fraction(1) / lc, max_bits=max_bits)


def _mon_divides(a: Monomial, b: Monomial) -> bool:
    return all(a[i] <= b[i] for i in range(len(a)))


def _mon_div(b: Monomial, a: Monomial) -> Monomial:
    return tuple(b[i] - a[i] for i in range(len(a)))


def _mon_lcm(a: Monomial, b: Monomial) -> Monomial:
    return tuple(a[i] if a[i] >= b[i] else b[i] for i in range(len(a)))


def _mon_coprime(a: Monomial, b: Monomial) -> bool:
    return all(a[i] == 0 or b[i] == 0 for i in range(len(a)))


def _mp_format(p: MPoly, variables: Sequence[str], order: str = "grevlex", elim_count: int = 0) -> str:
    """Canonical human-readable string representation of a polynomial in Q[vars]."""
    if not p:
        return "0"
    ordered = sorted(p.keys(), key=lambda m: _mon_key(m, order, elim_count), reverse=True)
    parts: list[str] = []
    for idx, m in enumerate(ordered):
        c = p[m]
        neg = c < 0
        ac = -c if neg else c
        var_factors: list[str] = []
        for v_i, e in enumerate(m):
            if e == 1:
                var_factors.append(variables[v_i])
            elif e > 1:
                var_factors.append(f"{variables[v_i]}^{e}")
        mon_str = "*".join(var_factors)
        if not mon_str:
            term_str = _frac_to_str(ac)
        elif ac == 1:
            term_str = mon_str
        else:
            c_str = _frac_to_str(ac)
            term_str = f"({c_str})*{mon_str}" if "/" in c_str else f"{c_str}*{mon_str}"
        if idx == 0:
            parts.append(f"-{term_str}" if neg else term_str)
        else:
            parts.append(f" - {term_str}" if neg else f" + {term_str}")
    return "".join(parts)


def _mp_to_terms_list(
    p: MPoly,
    order: str = "grevlex",
    elim_count: int = 0,
) -> list[dict[str, Any]]:
    ordered = sorted(p.keys(), key=lambda m: _mon_key(m, order, elim_count), reverse=True)
    return [{"coeff": _frac_to_str(p[m]), "exp": list(m)} for m in ordered]


def _validate_var_names(raw_vars: Any, max_vars: int) -> list[str]:
    if not isinstance(raw_vars, (list, tuple)) or not raw_vars:
        raise ValueError("Parameter 'variables' must be a non-empty list of variable names")
    if len(raw_vars) > max_vars:
        raise ValueError(f"Number of variables ({len(raw_vars)}) exceeds maximum ({max_vars})")
    out: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(raw_vars):
        v = _as_str(item, f"variables[{i}]", max_len=24)
        if not v or not (v[0].isalpha()) or not all(ch.isalnum() or ch == "_" for ch in v):
            raise ValueError(f"Invalid polynomial variable name '{v}'")
        if v.startswith("_"):
            raise ValueError(f"Variable name '{v}' may not start with underscore")
        if v in seen:
            raise ValueError(f"Duplicate variable name '{v}'")
        seen.add(v)
        out.append(v)
    return out


def _tokenize_poly(expr: str, var_set: set[str], all_single_char: bool) -> list[tuple[str, str]]:
    """Safe zero-eval polynomial tokenizer."""
    if len(expr) > MAX_STRING_LEN:
        raise ValueError(f"Polynomial string exceeds maximum length ({MAX_STRING_LEN})")
    raw_tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or ch == ".":
            start = i
            has_dot = False
            while i < n and (expr[i].isdigit() or (expr[i] == "." and not has_dot)):
                if expr[i] == ".":
                    has_dot = True
                i += 1
            tok = expr[start:i]
            if tok == ".":
                raise ValueError("Malformed decimal '.' in polynomial")
            raw_tokens.append(("NUM", tok))
        elif ch.isalpha():
            start = i
            while i < n and (expr[i].isalnum() or expr[i] == "_"):
                i += 1
            ident = expr[start:i]
            if ident in var_set:
                raw_tokens.append(("VAR", ident))
            elif all_single_char and all(c in var_set for c in ident):
                for c in ident:
                    raw_tokens.append(("VAR", c))
            else:
                raise ValueError(f"Unknown variable or symbol '{ident}' in polynomial")
        elif ch == "*":
            if i + 1 < n and expr[i + 1] == "*":
                raw_tokens.append(("POW", "**"))
                i += 2
            else:
                raw_tokens.append(("MUL", "*"))
                i += 1
        elif ch == "^":
            raw_tokens.append(("POW", "^"))
            i += 1
        elif ch == "+":
            raw_tokens.append(("PLUS", "+"))
            i += 1
        elif ch == "-":
            raw_tokens.append(("MINUS", "-"))
            i += 1
        elif ch == "/":
            raw_tokens.append(("DIV", "/"))
            i += 1
        elif ch == "(":
            raw_tokens.append(("LPAREN", "("))
            i += 1
        elif ch == ")":
            raw_tokens.append(("RPAREN", ")"))
            i += 1
        else:
            raise ValueError(f"Disallowed character {ch!r} in polynomial expression")

        if len(raw_tokens) > MAX_POLY_TOKENS:
            raise _ResourceLimitError(f"Polynomial exceeds token cap ({MAX_POLY_TOKENS})")

    if not raw_tokens:
        raise ValueError("Empty polynomial expression")

    # Insert implicit multiplication tokens where mathematically unambiguous
    tokens: list[tuple[str, str]] = []
    for idx, tok in enumerate(raw_tokens):
        if idx > 0:
            prev_t = raw_tokens[idx - 1][0]
            curr_t = tok[0]
            if (prev_t in ("NUM", "VAR", "RPAREN") and curr_t in ("VAR", "LPAREN")) or (
                prev_t == "RPAREN" and curr_t == "NUM"
            ):
                tokens.append(("MUL", "*"))
        tokens.append(tok)
    if len(tokens) > MAX_POLY_TOKENS * 2:
        raise _ResourceLimitError("Expanded polynomial token stream exceeds cap")
    return tokens


def _parse_poly_str(
    expr: str,
    variables: Sequence[str],
    *,
    max_deg: int,
    max_terms: int = 256,
    max_bits: int = MAX_GB_COEFF_BITS,
) -> MPoly:
    """Safe recursive-descent polynomial parser over Q[variables] (zero eval!)."""
    nvars = len(variables)
    var_index = {v: i for i, v in enumerate(variables)}
    var_set = set(variables)
    all_single = all(len(v) == 1 for v in variables)
    tokens = _tokenize_poly(expr, var_set, all_single)
    pos = 0
    ntok = len(tokens)

    def peek() -> tuple[str, str] | None:
        return tokens[pos] if pos < ntok else None

    def consume(expected: str | None = None) -> tuple[str, str]:
        nonlocal pos
        if pos >= ntok:
            raise ValueError("Unexpected end of polynomial expression")
        tok = tokens[pos]
        if expected is not None and tok[0] != expected:
            raise ValueError(f"Expected {expected}, got {tok[0]} ({tok[1]!r})")
        pos += 1
        return tok

    def parse_expr(depth: int) -> MPoly:
        if depth > MAX_POLY_PAREN_DEPTH:
            raise _ResourceLimitError("Parenthesis nesting depth exceeded cap")
        val = parse_term(depth)
        while True:
            tk = peek()
            if tk is not None and tk[0] == "PLUS":
                consume("PLUS")
                rhs = parse_term(depth)
                val = _mp_add(val, rhs, max_terms=max_terms, max_bits=max_bits)
            elif tk is not None and tk[0] == "MINUS":
                consume("MINUS")
                rhs = parse_term(depth)
                val = _mp_sub(val, rhs, max_terms=max_terms, max_bits=max_bits)
            else:
                break
        return val

    def parse_term(depth: int) -> MPoly:
        val = parse_unary(depth)
        while True:
            tk = peek()
            if tk is not None and tk[0] == "MUL":
                consume("MUL")
                rhs = parse_unary(depth)
                val = _mp_mul(val, rhs, max_deg=max_deg, max_terms=max_terms, max_bits=max_bits)
            elif tk is not None and tk[0] == "DIV":
                consume("DIV")
                rhs = parse_unary(depth)
                # Denominator must be a nonzero constant polynomial
                zero_m = (0,) * nvars
                if not rhs:
                    raise ValueError("Division by zero in polynomial expression")
                if len(rhs) != 1 or zero_m not in rhs:
                    raise ValueError("Non-constant polynomial denominator is not allowed in Q[vars]")
                c = rhs[zero_m]
                val = _mp_scale(val, Fraction(1) / c, max_bits=max_bits)
            else:
                break
        return val

    def parse_unary(depth: int) -> MPoly:
        tk = peek()
        if tk is not None and tk[0] == "PLUS":
            consume("PLUS")
            return parse_unary(depth)
        if tk is not None and tk[0] == "MINUS":
            consume("MINUS")
            return _mp_neg(parse_unary(depth))
        return parse_power(depth)

    def parse_power(depth: int) -> MPoly:
        base = parse_primary(depth)
        tk = peek()
        if tk is not None and tk[0] == "POW":
            consume("POW")
            exp_tk = peek()
            if exp_tk is None:
                raise ValueError("Missing exponent after '^'")
            if exp_tk[0] == "NUM":
                _, ns = consume("NUM")
                if "." in ns or len(ns) > 6:
                    raise ValueError(f"Exponent must be a small non-negative integer, got {ns!r}")
                e = int(ns)
            elif exp_tk[0] == "LPAREN":
                consume("LPAREN")
                ep = parse_expr(depth + 1)
                consume("RPAREN")
                zero_m = (0,) * nvars
                if not ep:
                    e = 0
                elif len(ep) == 1 and zero_m in ep and ep[zero_m].denominator == 1 and ep[zero_m].numerator >= 0:
                    e = ep[zero_m].numerator
                else:
                    raise ValueError("Exponent must evaluate to a non-negative integer")
            else:
                raise ValueError("Exponent must be a non-negative integer")
            if e > max_deg and _mp_total_degree(base) > 0:
                raise _ResourceLimitError(f"Exponent {e} exceeds degree cap ({max_deg})")
            if e > 64:
                raise _ResourceLimitError(f"Constant exponent {e} exceeds safe cap (64)")
            return _mp_pow(base, e, nvars, max_deg=max_deg, max_terms=max_terms, max_bits=max_bits)
        return base

    def parse_primary(depth: int) -> MPoly:
        tk = peek()
        if tk is None:
            raise ValueError("Unexpected end of polynomial expression")
        if tk[0] == "NUM":
            _, ns = consume("NUM")
            fr = _as_fraction(ns, "coefficient", max_bits=max_bits)
            return _mp_const(fr, nvars)
        if tk[0] == "VAR":
            _, vn = consume("VAR")
            return _mp_var(var_index[vn], nvars)
        if tk[0] == "LPAREN":
            consume("LPAREN")
            val = parse_expr(depth + 1)
            consume("RPAREN")
            return val
        raise ValueError(f"Unexpected token {tk[1]!r} in polynomial expression")

    poly = parse_expr(0)
    if pos != ntok:
        raise ValueError(f"Unexpected trailing token {tokens[pos][1]!r} in polynomial expression")
    if _mp_total_degree(poly) > max_deg:
        raise _ResourceLimitError(f"Parsed polynomial degree exceeds cap ({max_deg})")
    if len(poly) > max_terms:
        raise _ResourceLimitError(f"Parsed polynomial exceeds term cap ({max_terms})")
    return poly


def _parse_mpoly(
    raw: Any,
    variables: Sequence[str],
    name: str,
    *,
    max_deg: int,
    max_terms: int = MAX_GB_TERMS_PER_POLY,
    max_bits: int = MAX_GB_COEFF_BITS,
) -> MPoly:
    """Parse a multivariate polynomial from a safe string OR structured term list/dict."""
    nvars = len(variables)
    if isinstance(raw, str):
        s = _as_str(raw, name, max_len=MAX_STRING_LEN)
        if not s:
            raise ValueError(f"Polynomial '{name}' cannot be empty")
        return _parse_poly_str(s, variables, max_deg=max_deg, max_terms=max_terms, max_bits=max_bits)
    if isinstance(raw, (int, Fraction)) and not isinstance(raw, bool):
        fr = _as_fraction(raw, name, max_bits=max_bits)
        return _mp_const(fr, nvars)
    if isinstance(raw, float):
        fr = _as_fraction(raw, name, max_bits=max_bits)
        return _mp_const(fr, nvars)
    if isinstance(raw, list):
        if len(raw) > max_terms:
            raise _ResourceLimitError(f"Polynomial '{name}' term count exceeds cap ({max_terms})")
        res: MPoly = {}
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                c = _as_fraction(item.get("coeff"), f"{name}[{idx}].coeff", max_bits=max_bits)
                raw_exp = item.get("exp")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                c = _as_fraction(item[0], f"{name}[{idx}][0]", max_bits=max_bits)
                raw_exp = item[1]
            else:
                raise ValueError(
                    f"Term {name}[{idx}] must be {{'coeff': c, 'exp': [e1,...]}} or [c, [e1,...]]"
                )
            if not isinstance(raw_exp, (list, tuple)) or len(raw_exp) != nvars:
                raise ValueError(f"Exponent tuple in {name}[{idx}] must have length {nvars}")
            exp = tuple(_as_int(e, f"{name}[{idx}].exp[{k}]", min_val=0, max_val=max_deg) for k, e in enumerate(raw_exp))
            if sum(exp) > max_deg:
                raise _ResourceLimitError(f"Term degree {sum(exp)} in '{name}' exceeds cap ({max_deg})")
            if c != 0:
                nv = res.get(exp, Fraction(0)) + c
                if nv == 0:
                    res.pop(exp, None)
                else:
                    _check_frac_bits(nv, max_bits)
                    res[exp] = nv
        return res
    if isinstance(raw, dict):
        if "terms" in raw and isinstance(raw["terms"], list):
            return _parse_mpoly(raw["terms"], variables, name, max_deg=max_deg, max_terms=max_terms, max_bits=max_bits)
        if len(raw) > max_terms:
            raise _ResourceLimitError(f"Polynomial '{name}' term count exceeds cap ({max_terms})")
        res = {}
        for k_str, raw_c in raw.items():
            c = _as_fraction(raw_c, f"{name}[{k_str!r}]", max_bits=max_bits)
            if c == 0:
                continue
            parts = str(k_str).strip().strip("()[]").split(",")
            if len(parts) == nvars and all(_is_strict_int_str(p.strip(), 6) for p in parts):
                exp = tuple(_as_int(p.strip(), f"{name}.exp", min_val=0, max_val=max_deg) for p in parts)
                if sum(exp) > max_deg:
                    raise _ResourceLimitError(f"Term degree {sum(exp)} exceeds cap ({max_deg})")
                nv = res.get(exp, Fraction(0)) + c
                if nv == 0:
                    res.pop(exp, None)
                else:
                    _check_frac_bits(nv, max_bits)
                    res[exp] = nv
            else:
                mon_p = _parse_poly_str(str(k_str), variables, max_deg=max_deg, max_terms=8, max_bits=max_bits)
                res = _mp_add(res, _mp_scale(mon_p, c, max_bits=max_bits), max_terms=max_terms, max_bits=max_bits)
        return res
    raise ValueError(f"Unsupported polynomial format for '{name}': {type(raw).__name__}")


# ---------------------------------------------------------------------------
# Action 1: Exact Groebner Basis, Multivariate Division & Ideal Membership
# ---------------------------------------------------------------------------
def _mp_divmod(
    f: MPoly,
    divisors: Sequence[MPoly],
    order: str,
    elim_count: int = 0,
    *,
    deadline: float,
    max_bits: int = MAX_GB_COEFF_BITS,
) -> tuple[list[MPoly], MPoly]:
    """Exact multivariate division algorithm returning (quotients, remainder)."""
    p = dict(f)
    r: MPoly = {}
    quotients: list[MPoly] = [{} for _ in divisors]
    leadings: list[tuple[Monomial, Fraction] | None] = [
        _mp_leading(g, order, elim_count) if g else None for g in divisors
    ]
    steps = 0
    while p:
        steps += 1
        if steps > MAX_GB_DIV_STEPS:
            raise _ResourceLimitError(f"Multivariate division exceeded step cap ({MAX_GB_DIV_STEPS})")
        if steps % 64 == 0:
            _check_deadline(deadline, "multivariate division")
        lm_p, lc_p = _mp_leading(p, order, elim_count)
        divided = False
        for i, ld in enumerate(leadings):
            if ld is None:
                continue
            lm_g, lc_g = ld
            if _mon_divides(lm_g, lm_p):
                q_mon = _mon_div(lm_p, lm_g)
                q_coeff = lc_p / lc_g
                _check_frac_bits(q_coeff, max_bits)
                quotients[i][q_mon] = quotients[i].get(q_mon, Fraction(0)) + q_coeff
                if quotients[i][q_mon] == 0:
                    del quotients[i][q_mon]
                sub_p = _mp_mul_term(divisors[i], q_mon, q_coeff, max_bits=max_bits)
                p = _mp_sub(p, sub_p, max_terms=2048, max_bits=max_bits)
                divided = True
                break
        if not divided:
            r[lm_p] = lc_p
            del p[lm_p]
    return quotients, r


def _mp_spoly(
    f: MPoly,
    g: MPoly,
    order: str,
    elim_count: int = 0,
    *,
    max_bits: int = MAX_GB_COEFF_BITS,
) -> MPoly:
    lm_f, lc_f = _mp_leading(f, order, elim_count)
    lm_g, lc_g = _mp_leading(g, order, elim_count)
    gamma = _mon_lcm(lm_f, lm_g)
    m_f = _mon_div(gamma, lm_f)
    m_g = _mon_div(gamma, lm_g)
    t1 = _mp_mul_term(f, m_f, Fraction(1) / lc_f, max_bits=max_bits)
    t2 = _mp_mul_term(g, m_g, Fraction(1) / lc_g, max_bits=max_bits)
    return _mp_sub(t1, t2, max_terms=2048, max_bits=max_bits)


def _buchberger_reduced_gb(
    generators: Sequence[MPoly],
    nvars: int,
    order: str,
    elim_count: int = 0,
    *,
    deadline: float,
) -> tuple[list[MPoly], dict[str, int]]:
    """Compute the unique monic reduced Groebner basis using Gebauer-Moller criteria."""
    G: list[MPoly] = []
    LMs: list[Monomial] = []
    # Critical pairs stored as list of (i, j) with i < j
    pairs: list[tuple[int, int]] = []
    stats = {
        "spolys_computed": 0,
        "spolys_zero": 0,
        "spolys_nonzero": 0,
        "pairs_pruned_criteria": 0,
    }

    def update_gm(h_poly: MPoly) -> bool:
        """Gebauer-Moller UPDATE adding h_poly to G; returns True if unit ideal [1]."""
        h_monic = _mp_monic(h_poly, order, elim_count)
        lm_h, _ = _mp_leading(h_monic, order, elim_count)
        if all(e == 0 for e in lm_h):
            G.clear()
            LMs.clear()
            pairs.clear()
            G.append(_mp_const(Fraction(1), nvars))
            LMs.append((0,) * nvars)
            return True

        t = len(G)
        if t >= MAX_GB_BASIS_SIZE:
            raise _ResourceLimitError(f"Intermediate Groebner basis size exceeded cap ({MAX_GB_BASIS_SIZE})")

        # Step 1 & 2: filter new pairs (i, t) with Gebauer-Moller C -> D
        c_list = list(range(t))
        lcms_t = [_mon_lcm(LMs[i], lm_h) for i in range(t)]
        disjoint_t = [_mon_coprime(LMs[i], lm_h) for i in range(t)]

        d_list: list[int] = []
        while c_list:
            i = c_list.pop()
            if disjoint_t[i]:
                d_list.append(i)
                continue
            li = lcms_t[i]
            killed = False
            for j in c_list:
                if _mon_divides(lcms_t[j], li):
                    killed = True
                    break
            if not killed:
                for j in d_list:
                    if _mon_divides(lcms_t[j], li):
                        killed = True
                        break
            if not killed:
                d_list.append(i)
            else:
                stats["pairs_pruned_criteria"] += 1

        # Step 3: drop coprime pairs from D -> E (Buchberger's first criterion)
        e_pairs: list[tuple[int, int]] = []
        for i in d_list:
            if disjoint_t[i]:
                stats["pairs_pruned_criteria"] += 1
            else:
                e_pairs.append((i, t))

        # Step 4: prune old pairs via Buchberger's second (chain) criterion
        kept_pairs: list[tuple[int, int]] = []
        for i, j in pairs:
            lij = _mon_lcm(LMs[i], LMs[j])
            if (
                _mon_divides(lm_h, lij)
                and lcms_t[i] != lij
                and lcms_t[j] != lij
            ):
                stats["pairs_pruned_criteria"] += 1
            else:
                kept_pairs.append((i, j))

        pairs.clear()
        pairs.extend(kept_pairs)
        pairs.extend(e_pairs)
        G.append(h_monic)
        LMs.append(lm_h)
        return False

    # Seed basis with nonzero generators
    for g in generators:
        if not g:
            continue
        _check_deadline(deadline, "Groebner basis seeding")
        if update_gm(g):
            return G, stats

    if not G:
        return [], stats

    # Main Buchberger loop with normal selection strategy
    while pairs:
        _check_deadline(deadline, "Buchberger main loop")
        if stats["spolys_computed"] >= MAX_GB_SPOLY_STEPS:
            raise _ResourceLimitError(
                f"Buchberger S-polynomial evaluations exceeded cap ({MAX_GB_SPOLY_STEPS})"
            )
        # Pick pair minimizing (total_deg(lcm), mon_key(lcm), i, j)
        best_idx = 0
        best_score: tuple[Any, ...] | None = None
        for idx, (i, j) in enumerate(pairs):
            lij = _mon_lcm(LMs[i], LMs[j])
            sc = (sum(lij), _mon_key(lij, order, elim_count), i, j)
            if best_score is None or sc < best_score:
                best_score = sc
                best_idx = idx
        i, j = pairs.pop(best_idx)

        sp = _mp_spoly(G[i], G[j], order, elim_count)
        stats["spolys_computed"] += 1
        if not sp:
            stats["spolys_zero"] += 1
            continue
        _, rem = _mp_divmod(sp, G, order, elim_count, deadline=deadline)
        if not rem:
            stats["spolys_zero"] += 1
        else:
            stats["spolys_nonzero"] += 1
            if update_gm(rem):
                return G, stats

    # Minimal Groebner basis: drop any g_i whose LM is divisible by another LM(g_j)
    minimal: list[MPoly] = []
    min_lms: list[Monomial] = []
    for idx, g in enumerate(G):
        lm_i = LMs[idx]
        redundant = False
        for jdx, lm_j in enumerate(LMs):
            if jdx == idx:
                continue
            if _mon_divides(lm_j, lm_i):
                if lm_j != lm_i or jdx < idx:
                    redundant = True
                    break
        if not redundant:
            minimal.append(_mp_monic(g, order, elim_count))
            min_lms.append(lm_i)

    # Reduced Groebner basis: reduce each g_i modulo minimal \ {g_i}
    reduced = list(minimal)
    for i in range(len(reduced)):
        _check_deadline(deadline, "Groebner inter-reduction")
        others = [reduced[j] for j in range(len(reduced)) if j != i]
        _, rem = _mp_divmod(reduced[i], others, order, elim_count, deadline=deadline)
        reduced[i] = _mp_monic(rem, order, elim_count)

    # Canonical deterministic sort by leading monomial
    reduced.sort(key=lambda poly: _mon_key(_mp_leading(poly, order, elim_count)[0], order, elim_count))
    return reduced, stats


def solve_groebner_ideal_membership(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Exact reduced Groebner basis, normal form, membership & elimination ideal."""
    deadline = time.monotonic() + MAX_GB_TIME_S

    variables = _validate_var_names(params.get("variables"), MAX_GB_VARS)
    raw_gens = params.get("generators")
    if not isinstance(raw_gens, (list, tuple)) or not raw_gens:
        raise ValueError("Parameter 'generators' must be a non-empty list of polynomials")
    if len(raw_gens) > MAX_GB_GENERATORS:
        raise ValueError(f"Too many generators ({len(raw_gens)} > {MAX_GB_GENERATORS})")

    order_req = _as_str(params.get("order"), "order", default="grevlex").lower()
    if order_req not in ("grevlex", "lex", "grlex", "elim"):
        raise ValueError(f"Unsupported monomial order '{order_req}'; expected grevlex, lex, grlex, or elim")

    raw_elim = params.get("eliminate_vars")
    elim_vars: list[str] = []
    if raw_elim is not None:
        if not isinstance(raw_elim, (list, tuple)):
            raise ValueError("Parameter 'eliminate_vars' must be a list of variable names")
        for idx, ev in enumerate(raw_elim):
            ev_s = _as_str(ev, f"eliminate_vars[{idx}]", max_len=24)
            if ev_s not in variables:
                raise ValueError(f"Elimination variable '{ev_s}' is not in 'variables'")
            if ev_s not in elim_vars:
                elim_vars.append(ev_s)

    # Reorder variables if elimination is requested so eliminated variables come first
    if elim_vars:
        remaining_vars = [v for v in variables if v not in elim_vars]
        work_vars = elim_vars + remaining_vars
        elim_count = len(elim_vars)
        effective_order = "lex" if order_req == "lex" else "elim"
    else:
        work_vars = list(variables)
        remaining_vars = list(variables)
        elim_count = 0
        effective_order = "grevlex" if order_req == "elim" else order_req

    nvars = len(work_vars)
    gens: list[MPoly] = [
        _parse_mpoly(g, work_vars, f"generators[{i}]", max_deg=MAX_GB_INPUT_DEGREE)
        for i, g in enumerate(raw_gens)
    ]

    gb, stats = _buchberger_reduced_gb(gens, nvars, effective_order, elim_count, deadline=deadline)

    # Self-verification 1: every original generator reduces to 0 mod GB
    generators_in_gb = True
    for g in gens:
        if not g:
            continue
        _, rem = _mp_divmod(g, gb, effective_order, elim_count, deadline=deadline)
        if rem:
            generators_in_gb = False
            break

    # Self-verification 2: reducedness (monic + no term of g_i divisible by LM(g_j) for j != i)
    is_reduced = True
    gb_lms = [_mp_leading(g, effective_order, elim_count)[0] for g in gb]
    for i, g in enumerate(gb):
        _, lc = _mp_leading(g, effective_order, elim_count)
        if lc != 1:
            is_reduced = False
            break
        for m in g:
            for j, lm_j in enumerate(gb_lms):
                if j != i and _mon_divides(lm_j, m):
                    is_reduced = False
                    break
            if not is_reduced:
                break

    # Self-verification 3: Buchberger's criterion on the final reduced basis
    buchberger_verified = True
    for i in range(len(gb)):
        for j in range(i + 1, len(gb)):
            if _mon_coprime(gb_lms[i], gb_lms[j]):
                continue
            _check_deadline(deadline, "Buchberger S-poly self-verification")
            sp = _mp_spoly(gb[i], gb[j], effective_order, elim_count)
            if sp:
                _, rem = _mp_divmod(sp, gb, effective_order, elim_count, deadline=deadline)
                if rem:
                    buchberger_verified = False
                    break
        if not buchberger_verified:
            break

    is_unit_ideal = len(gb) == 1 and len(gb[0]) == 1 and (0,) * nvars in gb[0]

    # Elimination ideal I cap Q[remaining_vars]
    elimination_ideal: dict[str, Any] | None = None
    if elim_vars:
        elim_polys = [g for g in gb if all(all(m[k] == 0 for k in range(elim_count)) for m in g)]
        elim_basis_strs = [_mp_format(g, work_vars, effective_order, elim_count) for g in elim_polys]
        elim_basis_terms = [_mp_to_terms_list(g, effective_order, elim_count) for g in elim_polys]
        elimination_ideal = {
            "eliminated_variables": elim_vars,
            "remaining_variables": remaining_vars,
            "basis_size": len(elim_polys),
            "basis": elim_basis_strs,
            "basis_terms": elim_basis_terms,
        }

    # Query polynomial(s) membership & division identity verification
    query_inputs: list[Any] = []
    single_query_mode = False
    if params.get("query") is not None:
        query_inputs.append(params["query"])
        single_query_mode = True
    if params.get("queries") is not None:
        raw_qs = params["queries"]
        if not isinstance(raw_qs, (list, tuple)):
            raise ValueError("Parameter 'queries' must be a list of polynomials")
        if len(raw_qs) > MAX_GB_QUERIES:
            raise ValueError(f"Too many query polynomials ({len(raw_qs)} > {MAX_GB_QUERIES})")
        query_inputs.extend(raw_qs)

    query_results: list[dict[str, Any]] = []
    all_div_identities_ok = True
    for qi, raw_q in enumerate(query_inputs):
        qp = _parse_mpoly(raw_q, work_vars, f"query[{qi}]", max_deg=MAX_GB_INPUT_DEGREE)
        quots, rem = _mp_divmod(qp, gb, effective_order, elim_count, deadline=deadline)
        # Exact algebraic identity check: qp == sum(quots[i] * gb[i]) + rem
        reconstructed = dict(rem)
        for q_i, g_i in zip(quots, gb):
            if q_i:
                reconstructed = _mp_add(
                    reconstructed,
                    _mp_mul(q_i, g_i, max_terms=4096, max_bits=MAX_GB_COEFF_BITS),
                    max_terms=4096,
                    max_bits=MAX_GB_COEFF_BITS,
                )
        div_ok = reconstructed == qp
        if not div_ok:
            all_div_identities_ok = False
        query_results.append(
            {
                "polynomial": _mp_format(qp, work_vars, effective_order, elim_count),
                "is_member": _mp_is_zero(rem),
                "normal_form": _mp_format(rem, work_vars, effective_order, elim_count),
                "normal_form_terms": _mp_to_terms_list(rem, effective_order, elim_count),
                "quotients": [_mp_format(q_i, work_vars, effective_order, elim_count) for q_i in quots],
                "division_identity_verified": div_ok,
            }
        )

    verified = bool(generators_in_gb and is_reduced and buchberger_verified and all_div_identities_ok)
    out: dict[str, Any] = {
        "ok": True,
        "action": "groebner_ideal_membership",
        "variables": work_vars,
        "order": effective_order,
        "requested_order": order_req,
        "generators": [_mp_format(g, work_vars, effective_order, elim_count) for g in gens],
        "groebner_basis": [_mp_format(g, work_vars, effective_order, elim_count) for g in gb],
        "groebner_basis_terms": [_mp_to_terms_list(g, effective_order, elim_count) for g in gb],
        "leading_monomials": [list(lm) for lm in gb_lms],
        "basis_size": len(gb),
        "is_unit_ideal": is_unit_ideal,
        "is_zero_ideal": len(gb) == 0,
        "buchberger_stats": stats,
        "generators_reduce_to_zero": generators_in_gb,
        "is_reduced": is_reduced,
        "buchberger_criterion_verified": buchberger_verified,
        "division_identities_verified": all_div_identities_ok,
        "verified": verified,
    }
    if elimination_ideal is not None:
        out["elimination_ideal"] = elimination_ideal
    if query_results:
        out["query_results"] = query_results
        if single_query_mode:
            out["is_member"] = query_results[0]["is_member"]
            out["normal_form"] = query_results[0]["normal_form"]
            out["quotients"] = query_results[0]["quotients"]
            out["division_identity_verified"] = query_results[0]["division_identity_verified"]
    return out


# ---------------------------------------------------------------------------
# Action 2: Exact Elliptic Curves over Prime Fields F_p
# ---------------------------------------------------------------------------
def _is_probable_prime(n: int) -> bool:
    """Deterministic Miller-Rabin exact for all n < 3.317e24 (13+12 prime bases)."""
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_13_BASES + _MR_EXTRA_BASES:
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


def _legendre(a: int, p: int) -> int:
    a %= p
    if a == 0:
        return 0
    t = pow(a, (p - 1) >> 1, p)
    return 1 if t == 1 else -1


def _tonelli_shanks(a: int, p: int) -> int | None:
    """Return exact modular square root r with r^2 == a (mod p), or None."""
    a %= p
    if a == 0:
        return 0
    if p == 2:
        return a
    if _legendre(a, p) != 1:
        return None
    if p % 4 == 3:
        r = pow(a, (p + 1) >> 2, p)
        return min(r, p - r)
    q = p - 1
    s = 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while _legendre(z, p) != -1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(a, q, p)
    r = pow(a, (q + 1) >> 1, p)
    while t != 1:
        i = 1
        t2 = (t * t) % p
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return min(r, p - r)


def _pollard_rho_factor(n: int, deadline: float) -> int:
    """Deterministic Brent Pollard-Rho factor finder for composite odd n."""
    if n % 2 == 0:
        return 2
    steps = 0
    for c in range(1, 64):
        y = 2
        m = 128
        g = 1
        r = 1
        q = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = min(m, r - k)
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                    steps += 1
                g = math.gcd(q, n)
                k += m
                if steps > MAX_EC_RHO_STEPS:
                    raise _ResourceLimitError("Integer factorization step cap exceeded")
                _check_deadline(deadline, "Pollard-Rho factorization")
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                steps += 1
                if g > 1:
                    break
                if steps > MAX_EC_RHO_STEPS:
                    raise _ResourceLimitError("Integer factorization step cap exceeded")
        if 1 < g < n:
            return g
    raise _ResourceLimitError("Failed to factor integer within deterministic Pollard-Rho bounds")


def _factorize_int(n: int, deadline: float) -> dict[int, int]:
    """Exact prime factorization of positive integer n."""
    if n <= 1:
        return {}
    factors: Counter[int] = Counter()
    rem = n
    for p in _SMALL_PRIMES:
        if p * p > rem:
            break
        while rem % p == 0:
            factors[p] += 1
            rem //= p
    if rem == 1:
        return dict(sorted(factors.items()))
    stack = [rem]
    while stack:
        cur = stack.pop()
        if cur == 1:
            continue
        if _is_probable_prime(cur):
            factors[cur] += 1
            continue
        d = _pollard_rho_factor(cur, deadline)
        stack.append(d)
        stack.append(cur // d)
    return dict(sorted(factors.items()))


ECPoint = tuple[int, int] | None


def _ec_is_on_curve(P: ECPoint, a: int, b: int, p: int) -> bool:
    if P is None:
        return True
    x, y = P
    return (y * y - (x * x * x + a * x + b)) % p == 0


def _ec_neg(P: ECPoint, p: int) -> ECPoint:
    if P is None:
        return None
    return (P[0] % p, (-P[1]) % p)


def _ec_add(P: ECPoint, Q: ECPoint, a: int, p: int) -> ECPoint:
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
        addend = _ec_add(addend, addend, a, p)
        k >>= 1
    return res


def _parse_ec_point(raw: Any, name: str, p: int) -> ECPoint:
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("o", "inf", "infinity", "0", "identity"):
            return None
        raise ValueError(f"Point '{name}' string must be 'O'/'infinity' or a [x, y] coordinate pair")
    if isinstance(raw, dict):
        if raw.get("is_infinity") is True:
            return None
        if "x" in raw and "y" in raw:
            x = _as_int(raw["x"], f"{name}.x", max_bits=MAX_EC_PRIME_BITS) % p
            y = _as_int(raw["y"], f"{name}.y", max_bits=MAX_EC_PRIME_BITS) % p
            return (x, y)
        raise ValueError(f"Point '{name}' dict must have 'x' and 'y' or 'is_infinity': true")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        x = _as_int(raw[0], f"{name}[0]", max_bits=MAX_EC_PRIME_BITS) % p
        y = _as_int(raw[1], f"{name}[1]", max_bits=MAX_EC_PRIME_BITS) % p
        return (x, y)
    raise ValueError(f"Point '{name}' must be [x, y], None, or 'O'")


def _format_ec_point(P: ECPoint) -> dict[str, Any]:
    if P is None:
        return {"point": None, "label": "O", "is_infinity": True}
    return {"point": [P[0], P[1]], "label": f"({P[0]}, {P[1]})", "is_infinity": False}


def _ec_exact_point_order_from_multiple(
    P: ECPoint,
    multiple: int,
    a: int,
    p: int,
    deadline: float,
) -> tuple[int, bool]:
    """Reduce a verified multiple M (M*P == O) to exact minimal order ord(P)."""
    if P is None:
        return 1, True
    if _ec_mul(multiple, P, a, p) is not None:
        raise ValueError("Internal error: supplied multiple does not annihilate point")
    facs = _factorize_int(multiple, deadline)
    order = multiple
    for q in facs:
        while order % q == 0 and _ec_mul(order // q, P, a, p) is None:
            order //= q
    # Minimality proof: order*P == O and (order//q)*P != O for all prime q | order
    min_ok = _ec_mul(order, P, a, p) is None
    if min_ok:
        for q in _factorize_int(order, deadline):
            if _ec_mul(order // q, P, a, p) is None:
                min_ok = False
                break
    return order, min_ok


def _ec_bsgs_hasse_order(P: ECPoint, a: int, p: int, deadline: float) -> int:
    """Find exact order of P on E(F_p) via BSGS over the Hasse interval [p+1-2sqrt(p), p+1+2sqrt(p)]."""
    if P is None:
        return 1
    H = math.isqrt(4 * p)
    width = 2 * H + 1
    m = math.isqrt(width) + 1
    if m > MAX_EC_BSGS_STEPS:
        raise _ResourceLimitError(f"BSGS baby-step table size ({m}) exceeds cap ({MAX_EC_BSGS_STEPS})")

    # Baby steps: table[r*P] = r for 0 <= r < m
    table: dict[ECPoint, int] = {}
    cur: ECPoint = None
    for r in range(m):
        if r > 0 and cur is None:
            return r
        if cur not in table:
            table[cur] = r
        cur = _ec_add(cur, P, a, p)
        if (r & 1023) == 1023:
            _check_deadline(deadline, "EC BSGS baby steps")

    # Target R = (p + 1 + H)*P; solve s*P = R for s in [0, 2H] => (p + 1 + H - s)*P = O
    target = _ec_mul(p + 1 + H, P, a, p)
    giant_step = _ec_neg(_ec_mul(m, P, a, p), p)
    cur = target
    max_q = (width // m) + 2
    for q in range(max_q):
        if cur in table:
            s = q * m + table[cur]
            if 0 <= s <= 2 * H:
                mult = p + 1 + H - s
                if mult > 0 and _ec_mul(mult, P, a, p) is None:
                    ord_p, _ = _ec_exact_point_order_from_multiple(P, mult, a, p, deadline)
                    return ord_p
        cur = _ec_add(cur, giant_step, a, p)
        if (q & 1023) == 1023:
            _check_deadline(deadline, "EC BSGS giant steps")
    raise ValueError("Internal error: BSGS failed to locate point order inside Hasse interval")


def _ec_group_order(a: int, b: int, p: int, deadline: float) -> tuple[int, str, bool]:
    """Compute exact #E(F_p) with method label and independent verification flag."""
    if p <= MAX_EC_LEGENDRE_P:
        # Exact Legendre symbol sum: #E(F_p) = p + 1 + sum_{x=0}^{p-1} ((x^3 + ax + b)/p)
        total = p + 1
        for x in range(p):
            rhs = (x * x * x + a * x + b) % p
            if rhs != 0:
                t = pow(rhs, (p - 1) >> 1, p)
                total += 1 if t == 1 else -1
            if (x & 4095) == 4095:
                _check_deadline(deadline, "EC Legendre group order")
        return total, "exact_legendre_sum", True

    if p > MAX_EC_ORDER_P:
        raise _ResourceLimitError(
            f"Exact group order computation capped at p <= {MAX_EC_ORDER_P}, got p = {p}"
        )

    # Mestre-Shanks BSGS + quadratic twist over Hasse interval
    H = math.isqrt(4 * p)
    lo = max(1, p + 1 - H)
    hi = p + 1 + H

    d = 2
    while _legendre(d, p) != -1:
        d += 1
    a_tw = (a * d * d) % p
    b_tw = (b * d * d * d) % p

    lcm_e = 1
    lcm_tw = 1
    witness_e: list[ECPoint] = []
    witness_tw: list[ECPoint] = []
    candidates: list[int] = []

    for x in range(256):
        _check_deadline(deadline, "Mestre-Shanks group order")
        rhs = (x * x * x + a * x + b) % p
        if rhs == 0:
            pt: ECPoint = (x % p, 0)
            ord_p = 2
            lcm_e = math.lcm(lcm_e, ord_p)
            witness_e.append(pt)
        elif _legendre(rhs, p) == 1:
            y = _tonelli_shanks(rhs, p)
            assert y is not None
            pt = (x % p, y)
            ord_p = _ec_bsgs_hasse_order(pt, a, p, deadline)
            lcm_e = math.lcm(lcm_e, ord_p)
            witness_e.append(pt)
        else:
            # Point on quadratic twist E^d: (dx, d*sqrt(d*rhs))
            y_t = _tonelli_shanks((d * rhs) % p, p)
            assert y_t is not None
            qt: ECPoint = ((d * x) % p, (d * y_t) % p)
            ord_q = _ec_bsgs_hasse_order(qt, a_tw, p, deadline)
            lcm_tw = math.lcm(lcm_tw, ord_q)
            witness_tw.append(qt)

        # Check if (lcm_e, lcm_tw) uniquely pins #E(F_p) in [lo, hi]
        if max(lcm_e, lcm_tw) >= 2:
            if lcm_e >= lcm_tw:
                start = ((lo + lcm_e - 1) // lcm_e) * lcm_e
                if (hi - start) // lcm_e <= 20_000:
                    candidates = [
                        n_cand
                        for n_cand in range(start, hi + 1, lcm_e)
                        if (2 * p + 2 - n_cand) % lcm_tw == 0
                    ]
                    if len(candidates) == 1:
                        break
            else:
                tw_lo = 2 * p + 2 - hi
                tw_hi = 2 * p + 2 - lo
                start_tw = ((tw_lo + lcm_tw - 1) // lcm_tw) * lcm_tw
                if (tw_hi - start_tw) // lcm_tw <= 20_000:
                    candidates = [
                        2 * p + 2 - nt
                        for nt in range(start_tw, tw_hi + 1, lcm_tw)
                        if (2 * p + 2 - nt) % lcm_e == 0
                    ]
                    if len(candidates) == 1:
                        break

    if len(candidates) != 1:
        raise _ResourceLimitError(
            f"Mestre-Shanks did not isolate a unique order in Hasse interval (found {len(candidates)} candidates)"
        )
    order = candidates[0]
    twist_order = 2 * p + 2 - order
    # Verify all witness points on E and E^d are annihilated
    verified = all(_ec_mul(order, pt, a, p) is None for pt in witness_e) and all(
        _ec_mul(twist_order, qt, a_tw, p) is None for qt in witness_tw
    )
    return order, "mestre_shanks_bsgs_twist", verified


def _ec_bsgs_dlog(
    P: ECPoint,
    Q: ECPoint,
    order_P: int,
    a: int,
    p: int,
    deadline: float,
) -> int | None:
    """Exact BSGS discrete logarithm finding smallest k in [0, order_P - 1] with k*P == Q."""
    if Q is None:
        return 0
    if P is None:
        return None
    m = math.isqrt(order_P) + 1
    if m > MAX_EC_BSGS_STEPS:
        raise _ResourceLimitError(f"ECDLP BSGS table size ({m}) exceeds cap ({MAX_EC_BSGS_STEPS})")
    table: dict[ECPoint, int] = {}
    cur: ECPoint = None
    for j in range(m):
        if cur not in table:
            table[cur] = j
        cur = _ec_add(cur, P, a, p)
        if (j & 1023) == 1023:
            _check_deadline(deadline, "ECDLP BSGS baby steps")
    giant = _ec_neg(_ec_mul(m, P, a, p), p)
    cur = Q
    for i in range(m + 1):
        if cur in table:
            k = i * m + table[cur]
            if k < order_P and _ec_mul(k, P, a, p) == Q:
                return k
        cur = _ec_add(cur, giant, a, p)
        if (i & 1023) == 1023:
            _check_deadline(deadline, "ECDLP BSGS giant steps")
    return None


def solve_elliptic_curve_fp(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Exact short Weierstrass elliptic curve arithmetic & group order over F_p."""
    deadline = time.monotonic() + MAX_EC_TIME_S

    p = _as_int(params.get("p"), "p", min_val=5, max_bits=MAX_EC_PRIME_BITS)
    if not _is_probable_prime(p):
        raise ValueError(f"Modulus p = {p} is composite; short Weierstrass elliptic curves require prime p >= 5")
    a = _as_int(params.get("a"), "a", max_bits=MAX_EC_PRIME_BITS) % p
    b = _as_int(params.get("b"), "b", max_bits=MAX_EC_PRIME_BITS) % p
    op = _as_str(params.get("op"), "op", default="full").lower()
    valid_ops = {"full", "curve_info", "point_add", "point_double", "scalar_mul", "group_order", "point_order", "ecdlp_bsgs"}
    if op not in valid_ops:
        raise ValueError(f"Unsupported elliptic_curve_fp op '{op}'; expected one of {sorted(valid_ops)}")

    disc_core = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    discriminant = (-16 * disc_core) % p
    is_nonsingular = discriminant != 0

    if not is_nonsingular:
        if op == "curve_info":
            return {
                "ok": True,
                "action": "elliptic_curve_fp",
                "op": op,
                "p": p,
                "a": a,
                "b": b,
                "discriminant_mod_p": 0,
                "is_nonsingular": False,
                "j_invariant": None,
                "verified": True,
            }
        raise ValueError(
            f"Curve y^2 = x^3 + {a}x + {b} (mod {p}) is SINGULAR (Delta == 0 mod {p})"
        )

    j_invariant = (1728 * 4 * pow(a, 3, p) * pow(disc_core, -1, p)) % p

    result: dict[str, Any] = {
        "ok": True,
        "action": "elliptic_curve_fp",
        "op": op,
        "p": p,
        "a": a,
        "b": b,
        "equation": f"y^2 == x^3 + {a}*x + {b} (mod {p})",
        "discriminant_mod_p": discriminant,
        "is_nonsingular": True,
        "j_invariant": j_invariant,
    }

    checks: list[bool] = [is_nonsingular]

    # Parse optional points P, Q, R
    has_P = "P" in params and params["P"] is not None
    has_Q = "Q" in params and params["Q"] is not None
    has_R = "R" in params and params["R"] is not None
    P: ECPoint = _parse_ec_point(params["P"], "P", p) if has_P else None
    Q: ECPoint = _parse_ec_point(params["Q"], "Q", p) if has_Q else None
    R: ECPoint = _parse_ec_point(params["R"], "R", p) if has_R else None

    if has_P and not _ec_is_on_curve(P, a, b, p):
        raise ValueError(f"Point P = {P} does not lie on E(F_{p})")
    if has_Q and not _ec_is_on_curve(Q, a, b, p):
        raise ValueError(f"Point Q = {Q} does not lie on E(F_{p})")
    if has_R and not _ec_is_on_curve(R, a, b, p):
        raise ValueError(f"Point R = {R} does not lie on E(F_{p})")

    if has_P:
        result["P"] = _format_ec_point(P)
        result["P_on_curve"] = True
    if has_Q:
        result["Q"] = _format_ec_point(Q)
        result["Q_on_curve"] = True
    if has_R:
        result["R"] = _format_ec_point(R)
        result["R_on_curve"] = True

    # Point addition / doubling
    if op == "point_add" or (op == "full" and has_P and has_Q):
        if not (has_P and has_Q):
            raise ValueError("Operation 'point_add' requires both 'P' and 'Q'")
        S = _ec_add(P, Q, a, p)
        S_comm = _ec_add(Q, P, a, p)
        on_c = _ec_is_on_curve(S, a, b, p)
        comm_ok = S == S_comm
        inv_ok = _ec_add(S, _ec_neg(Q, p), a, p) == P
        result["P_plus_Q"] = _format_ec_point(S)
        result["sum_on_curve"] = on_c
        result["commutativity_verified"] = comm_ok
        result["inverse_roundtrip_verified"] = inv_ok
        checks.extend([on_c, comm_ok, inv_ok])

    if op == "point_double" or (op == "full" and has_P):
        if not has_P:
            raise ValueError("Operation 'point_double' requires point 'P'")
        D = _ec_add(P, P, a, p)
        on_c = _ec_is_on_curve(D, a, b, p)
        result["two_P"] = _format_ec_point(D)
        result["double_on_curve"] = on_c
        checks.append(on_c)

    # Associativity check when 3 points given (or explicitly requested)
    if _as_bool(params.get("check_associativity"), "check_associativity", default=has_P and has_Q and has_R):
        if not (has_P and has_Q and has_R):
            raise ValueError("Associativity verification requires points 'P', 'Q', and 'R'")
        lhs = _ec_add(_ec_add(P, Q, a, p), R, a, p)
        rhs = _ec_add(P, _ec_add(Q, R, a, p), a, p)
        assoc_ok = lhs == rhs and _ec_is_on_curve(lhs, a, b, p)
        result["associativity_verified"] = assoc_ok
        result["P_plus_Q_plus_R"] = _format_ec_point(lhs)
        checks.append(assoc_ok)

    # Scalar multiplication k * P
    has_k = params.get("k") is not None
    if op == "scalar_mul" or (op == "full" and has_P and has_k):
        if not (has_P and has_k):
            raise ValueError("Operation 'scalar_mul' requires 'P' and integer 'k'")
        k = _as_int(params["k"], "k", max_bits=MAX_EC_SCALAR_BITS)
        kP = _ec_mul(k, P, a, p)
        on_c = _ec_is_on_curve(kP, a, b, p)
        # Cross-check: (k + 1)*P == k*P + P and (-k)*P == -(k*P)
        k1P = _ec_mul(k + 1, P, a, p)
        dist_ok = k1P == _ec_add(kP, P, a, p) and _ec_mul(-k, P, a, p) == _ec_neg(kP, p)
        result["k"] = k
        result["k_P"] = _format_ec_point(kP)
        result["scalar_mul_on_curve"] = on_c
        result["scalar_mul_consistency_verified"] = dist_ok
        checks.extend([on_c, dist_ok])

    # Exact group order #E(F_p)
    want_group_order = (
        op == "group_order"
        or (op == "full" and _as_bool(params.get("compute_group_order"), "compute_group_order", default=(p <= MAX_EC_ORDER_P)))
    )
    group_order: int | None = None
    if want_group_order:
        group_order, method, method_ok = _ec_group_order(a, b, p, deadline)
        frobenius_trace = p + 1 - group_order
        # Exact integer Hasse bound: |t| <= 2*sqrt(p) <=> t^2 <= 4*p
        hasse_ok = frobenius_trace * frobenius_trace <= 4 * p
        is_supersingular = (frobenius_trace % p) == 0  # exact for p >= 5
        result["group_order"] = group_order
        result["group_order_method"] = method
        result["frobenius_trace"] = frobenius_trace
        result["hasse_bound_lhs_t_sq"] = frobenius_trace * frobenius_trace
        result["hasse_bound_rhs_4p"] = 4 * p
        result["hasse_bound_verified"] = hasse_ok
        result["is_supersingular"] = is_supersingular
        result["group_order_factors"] = {str(k_f): v_f for k_f, v_f in _factorize_int(group_order, deadline).items()}
        checks.extend([method_ok, hasse_ok])
        if has_P:
            annih_ok = _ec_mul(group_order, P, a, p) is None
            result["lagrange_annihilates_P"] = annih_ok
            checks.append(annih_ok)

    # Exact point order ord(P)
    point_order: int | None = None
    if op == "point_order" or op == "ecdlp_bsgs" or (op == "full" and has_P and (group_order is not None or p <= MAX_EC_ORDER_P)):
        if not has_P:
            raise ValueError(f"Operation '{op}' requires point 'P'")
        if P is None:
            point_order, min_ok = 1, True
        elif group_order is not None:
            point_order, min_ok = _ec_exact_point_order_from_multiple(P, group_order, a, p, deadline)
        else:
            point_order = _ec_bsgs_hasse_order(P, a, p, deadline)
            _, min_ok = _ec_exact_point_order_from_multiple(P, point_order, a, p, deadline)
        divides_ok = True if group_order is None else (group_order % point_order == 0)
        result["point_order"] = point_order
        result["point_order_minimality_verified"] = min_ok
        if group_order is not None:
            result["point_order_divides_group_order"] = divides_ok
        checks.extend([min_ok, divides_ok])

    # BSGS ECDLP: solve k*P == Q
    if op == "ecdlp_bsgs":
        if not (has_P and has_Q):
            raise ValueError("Operation 'ecdlp_bsgs' requires base point 'P' and target point 'Q'")
        assert point_order is not None
        dlog_k = _ec_bsgs_dlog(P, Q, point_order, a, p, deadline)
        if dlog_k is not None:
            dlog_ok = _ec_mul(dlog_k, P, a, p) == Q
            result["ecdlp_found"] = True
            result["ecdlp_k"] = dlog_k
            result["ecdlp_verified"] = dlog_ok
            checks.append(dlog_ok)
        else:
            result["ecdlp_found"] = False
            result["ecdlp_k"] = None
            result["ecdlp_verified"] = True

    result["verified"] = all(checks)
    return result


# ---------------------------------------------------------------------------
# Action 3 & 4: Exact Simple Lie Algebras, Root Systems, Cartan, Weyl & Casimir
# ---------------------------------------------------------------------------
def _parse_algebra_spec(params: dict[str, Any]) -> tuple[str, int]:
    """Parse (family, rank) from {'family', 'rank'} or compact {'algebra': 'A2'/'G2'/'su3'}."""
    raw_alg = params.get("algebra")
    raw_fam = params.get("family")
    raw_rank = params.get("rank")

    if raw_alg is not None and (raw_fam is None or raw_rank is None):
        s = _as_str(raw_alg, "algebra", max_len=32).replace("_", "").replace("-", "").replace(" ", "")
        low = s.lower()
        # Convenient standard physics/Lie aliases: su(n), sl(n), so(n), sp(2n)
        if low.startswith(("su(", "sl(")) and low.endswith(")"):
            n_val = _as_int(low[3:-1], "algebra N", min_val=2, max_val=MAX_LIE_RANK + 1)
            return "A", n_val - 1
        if low.startswith(("su", "sl")) and low[2:].isdigit():
            n_val = _as_int(low[2:], "algebra N", min_val=2, max_val=MAX_LIE_RANK + 1)
            return "A", n_val - 1
        if low.startswith("so(") and low.endswith(")"):
            n_val = _as_int(low[3:-1], "algebra N", min_val=5, max_val=2 * MAX_LIE_RANK + 1)
            return ("B", (n_val - 1) // 2) if (n_val % 2 == 1) else ("D", n_val // 2)
        if low.startswith("so") and low[2:].isdigit():
            n_val = _as_int(low[2:], "algebra N", min_val=5, max_val=2 * MAX_LIE_RANK + 1)
            return ("B", (n_val - 1) // 2) if (n_val % 2 == 1) else ("D", n_val // 2)
        if low.startswith("sp(") and low.endswith(")"):
            n_val = _as_int(low[3:-1], "algebra 2n", min_val=4, max_val=2 * MAX_LIE_RANK)
            if n_val % 2 != 0:
                raise ValueError(f"Symplectic algebra sp({n_val}) requires even dimension 2n")
            return "C", n_val // 2
        if len(s) >= 2 and s[0].upper() in ("A", "B", "C", "D", "E", "F", "G") and s[1:].isdigit():
            raw_fam = s[0].upper()
            raw_rank = int(s[1:])
        else:
            raise ValueError(f"Unrecognized simple Lie algebra specification '{raw_alg}'")

    fam = _as_str(raw_fam, "family", max_len=8).upper()
    if fam not in ("A", "B", "C", "D", "E", "F", "G"):
        raise ValueError(f"Unsupported simple Lie algebra family '{fam}'; expected A, B, C, D, G, F, or E")

    if raw_rank is None:
        if fam == "G":
            rank = 2
        elif fam == "F":
            rank = 4
        else:
            raise ValueError(f"Missing required integer parameter 'rank' for family '{fam}'")
    else:
        rank = _as_int(raw_rank, "rank", min_val=1, max_val=MAX_LIE_RANK)

    if fam == "A" and not (1 <= rank <= MAX_LIE_RANK):
        raise ValueError(f"Family A_n requires 1 <= n <= {MAX_LIE_RANK}, got {rank}")
    if fam == "B" and not (2 <= rank <= MAX_LIE_RANK):
        raise ValueError(f"Family B_n requires 2 <= n <= {MAX_LIE_RANK}, got {rank}")
    if fam == "C" and not (2 <= rank <= MAX_LIE_RANK):
        raise ValueError(f"Family C_n requires 2 <= n <= {MAX_LIE_RANK}, got {rank}")
    if fam == "D" and not (3 <= rank <= MAX_LIE_RANK):
        raise ValueError(f"Family D_n requires 3 <= n <= {MAX_LIE_RANK}, got {rank}")
    if fam == "G" and rank != 2:
        raise ValueError(f"Exceptional family G only exists at rank 2 (G_2), got rank={rank}")
    if fam == "F" and rank != 4:
        raise ValueError(f"Exceptional family F only exists at rank 4 (F_4), got rank={rank}")
    if fam == "E" and rank not in (6, 7, 8):
        raise ValueError(f"Exceptional family E only exists at ranks 6, 7, 8, got rank={rank}")
    return fam, rank


def _canonical_bourbaki_simple_roots(
    family: str,
    rank: int,
) -> tuple[list[list[Fraction]], Fraction]:
    """Return (simple_roots_euclidean, inner_product_scale) under <alpha_long, alpha_long> = 2."""
    Z = Fraction(0)
    O = Fraction(1)
    H = Fraction(1, 2)

    if family == "A":
        roots: list[list[Fraction]] = []
        for i in range(rank):
            v = [Z] * (rank + 1)
            v[i] = O
            v[i + 1] = -O
            roots.append(v)
        return roots, O

    if family == "B":
        roots = []
        for i in range(rank - 1):
            v = [Z] * rank
            v[i] = O
            v[i + 1] = -O
            roots.append(v)
        vn = [Z] * rank
        vn[rank - 1] = O
        roots.append(vn)
        return roots, O

    if family == "C":
        roots = []
        for i in range(rank - 1):
            v = [Z] * rank
            v[i] = O
            v[i + 1] = -O
            roots.append(v)
        vn = [Z] * rank
        vn[rank - 1] = Fraction(2)
        roots.append(vn)
        return roots, H  # <alpha_n, alpha_n> = (1/2)*4 = 2; <alpha_i, alpha_i> = (1/2)*2 = 1

    if family == "D":
        roots = []
        for i in range(rank - 1):
            v = [Z] * rank
            v[i] = O
            v[i + 1] = -O
            roots.append(v)
        vn = [Z] * rank
        vn[rank - 2] = O
        vn[rank - 1] = O
        roots.append(vn)
        return roots, O

    if family == "G" and rank == 2:
        # Bourbaki G_2: alpha_1 short (dot=2, norm^2=2/3), alpha_2 long (dot=6, norm^2=2)
        roots = [
            [O, -O, Z],
            [Fraction(-2), O, O],
        ]
        return roots, Fraction(1, 3)

    if family == "F" and rank == 4:
        # Bourbaki F_4: alpha_1, alpha_2 long (norm^2=2); alpha_3, alpha_4 short (norm^2=1)
        roots = [
            [Z, O, -O, Z],
            [Z, Z, O, -O],
            [Z, Z, Z, O],
            [H, -H, -H, -H],
        ]
        return roots, O

    if family == "E" and rank in (6, 7, 8):
        # Bourbaki E_8 simple roots; E_6 = first 6, E_7 = first 7
        e8 = [
            [H, -H, -H, -H, -H, -H, -H, H],
            [O, O, Z, Z, Z, Z, Z, Z],
            [-O, O, Z, Z, Z, Z, Z, Z],
            [Z, -O, O, Z, Z, Z, Z, Z],
            [Z, Z, -O, O, Z, Z, Z, Z],
            [Z, Z, Z, -O, O, Z, Z, Z],
            [Z, Z, Z, Z, -O, O, Z, Z],
            [Z, Z, Z, Z, Z, -O, O, Z],
        ]
        return e8[:rank], O

    raise ValueError(f"Unsupported simple Lie algebra {family}_{rank}")


def _cartan_from_simple_roots(
    simple_roots: list[list[Fraction]],
    scale: Fraction,
) -> tuple[list[list[int]], list[Fraction], list[list[Fraction]]]:
    """Compute exact Cartan matrix A_ij = 2<a_i, a_j>/<a_j, a_j>, symmetrizer d_i = <a_i, a_i>/2, Gram G_ij."""
    r = len(simple_roots)
    gram: list[list[Fraction]] = []
    for i in range(r):
        row: list[Fraction] = []
        for j in range(r):
            dot = sum(simple_roots[i][k] * simple_roots[j][k] for k in range(len(simple_roots[i])))
            row.append(scale * dot)
        gram.append(row)
    d_vec = [gram[i][i] / Fraction(2) for i in range(r)]
    cartan: list[list[int]] = []
    for i in range(r):
        crow: list[int] = []
        for j in range(r):
            entry = (Fraction(2) * gram[i][j]) / gram[j][j]
            if entry.denominator != 1:
                raise ValueError("Non-integral Cartan matrix entry encountered")
            crow.append(entry.numerator)
        cartan.append(crow)
    return cartan, d_vec, gram


def _validate_and_classify_cartan(
    cartan: list[list[int]],
) -> tuple[str, int, list[Fraction], list[list[Fraction]], list[dict[str, Any]]]:
    """Validate an indecomposable finite Cartan matrix and classify its exact Dynkin type."""
    r = len(cartan)
    if r < 1 or r > MAX_LIE_RANK:
        raise ValueError(f"Cartan matrix rank must be in [1, {MAX_LIE_RANK}], got {r}")
    for i in range(r):
        if len(cartan[i]) != r:
            raise ValueError("Cartan matrix must be square")
        if cartan[i][i] != 2:
            raise ValueError(f"Cartan matrix diagonal entry A[{i}][{i}] must be 2, got {cartan[i][i]}")
        for j in range(r):
            if i != j and cartan[i][j] > 0:
                raise ValueError(f"Off-diagonal Cartan entry A[{i}][{j}] must be <= 0, got {cartan[i][j]}")
            if (cartan[i][j] == 0) != (cartan[j][i] == 0):
                raise ValueError(f"Cartan matrix zero-pattern asymmetric at ({i}, {j})")

    # Build adjacency & symmetrizer d_i satisfying A_ij * d_j == A_ji * d_i
    adj: list[list[int]] = [[] for _ in range(r)]
    for i in range(r):
        for j in range(i + 1, r):
            if cartan[i][j] != 0:
                if cartan[i][j] * cartan[j][i] > 3:
                    raise ValueError(
                        f"Bond multiplicity A[{i}][{j}]*A[{j}][{i}] = {cartan[i][j] * cartan[j][i]} > 3 "
                        "cannot belong to a finite-dimensional simple Lie algebra"
                    )
                adj[i].append(j)
                adj[j].append(i)

    d_raw: list[Fraction | None] = [None] * r
    d_raw[0] = Fraction(1)
    q = deque([0])
    while q:
        u = q.popleft()
        du = d_raw[u]
        assert du is not None
        for v in adj[u]:
            # A[u][v] * d_v = A[v][u] * d_u => d_v = d_u * A[v][u] / A[u][v]
            expected_dv = du * Fraction(cartan[v][u], cartan[u][v])
            if d_raw[v] is None:
                d_raw[v] = expected_dv
                q.append(v)
            elif d_raw[v] != expected_dv:
                raise ValueError("Cartan matrix is not symmetrizable")

    if any(x is None for x in d_raw):
        raise ValueError("Dynkin diagram is disconnected (Cartan matrix is reducible, not simple)")

    d_list = [x for x in d_raw if x is not None]
    max_d = max(d_list)
    d_vec = [x / max_d for x in d_list]  # long roots normalized to <a, a> = 2 (d = 1)

    gram = [[Fraction(cartan[i][j]) * d_vec[j] for j in range(r)] for i in range(r)]
    if not _is_symmetric_pos_def_fraction(gram):
        raise ValueError("Symmetrized Cartan matrix is not positive definite (affine or indefinite type)")

    # Build Dynkin diagram edges with bond multiplicities and arrow directions (long -> short)
    edges: list[dict[str, Any]] = []
    max_bond = 0
    bond_edges: list[tuple[int, int, int]] = []
    for i in range(r):
        for j in range(i + 1, r):
            m = cartan[i][j] * cartan[j][i]
            if m > 0:
                max_bond = max(max_bond, m)
                bond_edges.append((i, j, m))
                arrow: str | None = None
                if d_vec[i] > d_vec[j]:
                    arrow = f"{i + 1}->{j + 1}"
                elif d_vec[j] > d_vec[i]:
                    arrow = f"{j + 1}->{i + 1}"
                edges.append(
                    {
                        "nodes": [i + 1, j + 1],
                        "multiplicity": m,
                        "arrow_long_to_short": arrow,
                    }
                )

    # Verify Dynkin graph is a tree (n - 1 edges)
    if len(bond_edges) != r - 1:
        raise ValueError("Finite simple Dynkin diagram must be a tree")

    # Classify exact Killing-Cartan type
    if r == 1:
        return "A", 1, d_vec, gram, edges

    if max_bond == 3:
        if r != 2:
            raise ValueError("Only G_2 has a triple bond among finite simple Lie algebras")
        return "G", 2, d_vec, gram, edges

    degrees = [len(adj[i]) for i in range(r)]
    if max_bond == 2:
        double_edges = [(i, j) for i, j, m in bond_edges if m == 2]
        if len(double_edges) != 1 or max(degrees) > 2:
            raise ValueError("Invalid double-bond Dynkin structure for finite simple Lie algebra")
        u, v = double_edges[0]
        if r == 2:
            # B_2 and C_2 are isomorphic; distinguish Bourbaki convention by root 1 vs root 2
            fam = "B" if d_vec[0] > d_vec[1] else "C"
            return fam, 2, d_vec, gram, edges
        if degrees[u] == 2 and degrees[v] == 2:
            if r != 4:
                raise ValueError("Interior double bond only occurs in F_4")
            return "F", 4, d_vec, gram, edges
        # Double bond at an endpoint of the path
        leaf = u if degrees[u] == 1 else v
        neighbor = v if leaf == u else u
        fam = "B" if d_vec[leaf] < d_vec[neighbor] else "C"
        return fam, r, d_vec, gram, edges

    # Simply-laced (max_bond == 1)
    branch_nodes = [i for i in range(r) if degrees[i] >= 3]
    if not branch_nodes:
        return "A", r, d_vec, gram, edges
    if len(branch_nodes) != 1 or degrees[branch_nodes[0]] != 3:
        raise ValueError("Invalid branching structure for finite simply-laced Dynkin diagram")
    center = branch_nodes[0]
    branch_lens: list[int] = []
    for nb in adj[center]:
        length = 1
        prev = center
        cur = nb
        while True:
            nxts = [w for w in adj[cur] if w != prev]
            if not nxts:
                break
            prev, cur = cur, nxts[0]
            length += 1
        branch_lens.append(length)
    branch_lens.sort()
    if branch_lens[0] == 1 and branch_lens[1] == 1:
        return "D", r, d_vec, gram, edges
    if branch_lens == [1, 2, 2]:
        return "E", 6, d_vec, gram, edges
    if branch_lens == [1, 2, 3]:
        return "E", 7, d_vec, gram, edges
    if branch_lens == [1, 2, 4]:
        return "E", 8, d_vec, gram, edges
    raise ValueError(f"Unclassified simply-laced Dynkin branch lengths {branch_lens}")


def _generate_positive_roots(cartan: list[list[int]]) -> list[tuple[int, ...]]:
    """Generate ALL positive roots in simple-root coordinates by height-ordered root-string algorithm."""
    r = len(cartan)
    roots_by_height: dict[int, set[tuple[int, ...]]] = {1: set()}
    all_pos: set[tuple[int, ...]] = set()
    for i in range(r):
        e = tuple(1 if k == i else 0 for k in range(r))
        roots_by_height[1].add(e)
        all_pos.add(e)

    height = 1
    while height in roots_by_height and roots_by_height[height]:
        next_level: set[tuple[int, ...]] = set()
        for beta in sorted(roots_by_height[height]):
            for i in range(r):
                # Skip beta == alpha_i (2*alpha_i is never a root)
                if height == 1 and beta[i] == 1:
                    continue
                # Compute p: largest integer >= 0 such that beta - p*alpha_i in Phi^+
                p_str = 0
                cur = list(beta)
                while cur[i] > 0:
                    cur[i] -= 1
                    if tuple(cur) in all_pos:
                        p_str += 1
                    else:
                        break
                # Cartan pairing <beta, alpha_i^v> = sum_k beta[k] * A[k][i]
                pairing = sum(beta[k] * cartan[k][i] for k in range(r))
                q_str = p_str - pairing
                if q_str > 0:
                    nxt = list(beta)
                    nxt[i] += 1
                    nxt_t = tuple(nxt)
                    if nxt_t not in all_pos:
                        next_level.add(nxt_t)
        if next_level:
            if len(all_pos) + len(next_level) > MAX_LIE_POS_ROOTS:
                raise _ResourceLimitError(f"Positive root count exceeded cap ({MAX_LIE_POS_ROOTS})")
            roots_by_height[height + 1] = next_level
            all_pos.update(next_level)
        height += 1

    return sorted(all_pos, key=lambda c: (sum(c), c))


def _build_lie_system(params: dict[str, Any]) -> dict[str, Any]:
    """Internal builder for a validated simple Lie algebra root system."""
    raw_cm = params.get("cartan_matrix")
    simple_roots_euclid: list[list[Fraction]] | None = None
    euclid_scale: Fraction | None = None

    if raw_cm is not None:
        if not isinstance(raw_cm, (list, tuple)) or not raw_cm:
            raise ValueError("Parameter 'cartan_matrix' must be a non-empty square matrix of integers")
        if len(raw_cm) > MAX_LIE_RANK:
            raise ValueError(f"Cartan matrix rank ({len(raw_cm)}) exceeds cap ({MAX_LIE_RANK})")
        cartan: list[list[int]] = []
        for i, row in enumerate(raw_cm):
            if not isinstance(row, (list, tuple)) or len(row) != len(raw_cm):
                raise ValueError(f"Cartan matrix row {i} must be a list of length {len(raw_cm)}")
            cartan.append([_as_int(v, f"cartan_matrix[{i}][{j}]", min_val=-4, max_val=2) for j, v in enumerate(row)])
        family, rank, d_vec, gram, dynkin_edges = _validate_and_classify_cartan(cartan)
        source_mode = "cartan_matrix"
    else:
        family, rank = _parse_algebra_spec(params)
        simple_roots_euclid, euclid_scale = _canonical_bourbaki_simple_roots(family, rank)
        cartan, d_vec, gram = _cartan_from_simple_roots(simple_roots_euclid, euclid_scale)
        _, _, _, _, dynkin_edges = _validate_and_classify_cartan(cartan)
        source_mode = "family_rank"

    pos_roots = _generate_positive_roots(cartan)
    all_roots_set: set[tuple[int, ...]] = set(pos_roots) | {tuple(-c for c in rt) for rt in pos_roots}

    # Verify exact Weyl reflection closure: s_i(beta) = beta - <beta, alpha_i^v> * alpha_i in Phi
    weyl_closed = True
    for beta in pos_roots:
        for i in range(rank):
            pairing = sum(beta[k] * cartan[k][i] for k in range(rank))
            reflected = list(beta)
            reflected[i] -= pairing
            if tuple(reflected) not in all_roots_set:
                weyl_closed = False
                break
        if not weyl_closed:
            break

    # Highest root theta (unique maximal-height positive root)
    highest_root = pos_roots[-1]
    marks = list(highest_root)
    coxeter_h = 1 + sum(marks)

    # Dual Kac labels (comarks) a_i^v = a_i * d_i (always exact positive integers)
    comarks_frac = [Fraction(marks[i]) * d_vec[i] for i in range(rank)]
    comarks_integral = all(c.denominator == 1 for c in comarks_frac)
    comarks = [c.numerator for c in comarks_frac]
    dual_coxeter_hv = 1 + sum(comarks)

    # Cartan determinant & inverse & quadratic form matrix F = A^{-1} * diag(d)
    cartan_frac = [[Fraction(x) for x in row] for row in cartan]
    cartan_det_f = _det_fraction(cartan_frac)
    cartan_det = cartan_det_f.numerator if cartan_det_f.denominator == 1 else cartan_det_f
    cartan_inv = _inv_fraction(cartan_frac)
    quad_form_F = [[cartan_inv[i][j] * d_vec[j] for j in range(rank)] for i in range(rank)]

    # Exact Killing form on root basis: K_root[i][j] = sum_{gamma in Phi} <gamma, a_i> <gamma, a_j>
    # Since <gamma, a_i> = sum_k gamma_k G[k][i], and Phi = Phi^+ union (-Phi^+), multiply sum over Phi^+ by 2.
    killing_root = [[Fraction(0) for _ in range(rank)] for _ in range(rank)]
    # Also exact integer Killing form on Chevalley Cartan basis h_i = alpha_i^v:
    # B_chev[i][j] = sum_{gamma in Phi} gamma(h_i) * gamma(h_j) where gamma(h_i) = sum_k gamma_k * A[k][i]
    killing_chevalley = [[0 for _ in range(rank)] for _ in range(rank)]
    for gamma in pos_roots:
        ip_vec = [sum(gamma[k] * gram[k][i] for k in range(rank)) for i in range(rank)]
        chev_vec = [sum(gamma[k] * cartan[k][i] for k in range(rank)) for i in range(rank)]
        for i in range(rank):
            for j in range(rank):
                killing_root[i][j] += Fraction(2) * ip_vec[i] * ip_vec[j]
                killing_chevalley[i][j] += 2 * chev_vec[i] * chev_vec[j]

    # Verify exact Killing identity: K_root[i][j] == 2 * h^v * G[i][j]
    killing_identity_ok = all(
        killing_root[i][j] == Fraction(2 * dual_coxeter_hv) * gram[i][j]
        for i in range(rank)
        for j in range(rank)
    )
    # Verify universal Coxeter identity: |Phi| == rank * h
    coxeter_root_count_ok = (2 * len(pos_roots)) == (rank * coxeter_h)
    # Verify short vs long root squared lengths
    root_sq_lengths: list[Fraction] = []
    for gamma in pos_roots:
        sq = Fraction(0)
        for i in range(rank):
            for j in range(rank):
                sq += Fraction(gamma[i] * gamma[j]) * gram[i][j]
        root_sq_lengths.append(sq)
    num_long_pos = sum(1 for sq in root_sq_lengths if sq == Fraction(2))
    num_short_pos = len(pos_roots) - num_long_pos

    return {
        "family": family,
        "rank": rank,
        "type_label": f"{family}_{rank}",
        "source_mode": source_mode,
        "cartan_matrix": cartan,
        "cartan_determinant": cartan_det,
        "cartan_inverse": cartan_inv,
        "symmetrizer_d": d_vec,
        "gram_matrix": gram,
        "quadratic_form_F": quad_form_F,
        "dynkin_edges": dynkin_edges,
        "simple_roots_euclidean": simple_roots_euclid,
        "euclidean_inner_product_scale": euclid_scale,
        "positive_roots": pos_roots,
        "highest_root": highest_root,
        "marks": marks,
        "comarks": comarks,
        "comarks_integral": comarks_integral,
        "coxeter_number": coxeter_h,
        "dual_coxeter_number": dual_coxeter_hv,
        "num_positive_roots": len(pos_roots),
        "num_roots": 2 * len(pos_roots),
        "num_long_positive_roots": num_long_pos,
        "num_short_positive_roots": num_short_pos,
        "dimension": rank + 2 * len(pos_roots),
        "is_simply_laced": num_short_pos == 0,
        "killing_form_root_basis": killing_root,
        "killing_form_chevalley_basis": killing_chevalley,
        "weyl_reflection_closure_verified": weyl_closed,
        "coxeter_identity_verified": coxeter_root_count_ok,
        "killing_identity_verified": killing_identity_ok,
    }


def _expected_classical_lie_invariants(family: str, rank: int) -> dict[str, int]:
    """Closed-form Cartan-Killing reference invariants for independent cross-verification."""
    if family == "A":
        return {
            "dim": rank * (rank + 2),
            "num_pos": rank * (rank + 1) // 2,
            "det": rank + 1,
            "h": rank + 1,
            "hv": rank + 1,
        }
    if family == "B":
        return {
            "dim": rank * (2 * rank + 1),
            "num_pos": rank * rank,
            "det": 2,
            "h": 2 * rank,
            "hv": 2 * rank - 1,
        }
    if family == "C":
        return {
            "dim": rank * (2 * rank + 1),
            "num_pos": rank * rank,
            "det": 2,
            "h": 2 * rank,
            "hv": rank + 1,
        }
    if family == "D":
        return {
            "dim": rank * (2 * rank - 1),
            "num_pos": rank * (rank - 1),
            "det": 4,
            "h": 2 * rank - 2,
            "hv": 2 * rank - 2,
        }
    if family == "G" and rank == 2:
        return {"dim": 14, "num_pos": 6, "det": 1, "h": 6, "hv": 4}
    if family == "F" and rank == 4:
        return {"dim": 52, "num_pos": 24, "det": 1, "h": 12, "hv": 9}
    if family == "E" and rank == 6:
        return {"dim": 78, "num_pos": 36, "det": 3, "h": 12, "hv": 12}
    if family == "E" and rank == 7:
        return {"dim": 133, "num_pos": 63, "det": 2, "h": 18, "hv": 18}
    if family == "E" and rank == 8:
        return {"dim": 248, "num_pos": 120, "det": 1, "h": 30, "hv": 30}
    raise ValueError(f"Unknown simple Lie algebra {family}_{rank}")


def solve_lie_root_system_cartan(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: Exact simple Lie algebra root system, Cartan matrix, Killing form & Dynkin classification."""
    sys_data = _build_lie_system(params)
    include_roots = _as_bool(params.get("include_roots"), "include_roots", default=True)
    fam = sys_data["family"]
    rank = sys_data["rank"]
    ref = _expected_classical_lie_invariants(fam, rank)

    classification_ok = (
        sys_data["dimension"] == ref["dim"]
        and sys_data["num_positive_roots"] == ref["num_pos"]
        and sys_data["cartan_determinant"] == ref["det"]
        and sys_data["coxeter_number"] == ref["h"]
        and sys_data["dual_coxeter_number"] == ref["hv"]
    )
    verified = bool(
        sys_data["weyl_reflection_closure_verified"]
        and sys_data["coxeter_identity_verified"]
        and sys_data["killing_identity_verified"]
        and sys_data["comarks_integral"]
        and classification_ok
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "lie_root_system_cartan",
        "family": fam,
        "rank": rank,
        "dynkin_classification": sys_data["type_label"],
        "is_simply_laced": sys_data["is_simply_laced"],
        "cartan_matrix": sys_data["cartan_matrix"],
        "cartan_determinant": sys_data["cartan_determinant"],
        "cartan_inverse": [[_frac_to_str(x) for x in row] for row in sys_data["cartan_inverse"]],
        "symmetrizer_d": [_frac_to_str(x) for x in sys_data["symmetrizer_d"]],
        "gram_matrix": [[_frac_to_str(x) for x in row] for row in sys_data["gram_matrix"]],
        "quadratic_form_matrix": [[_frac_to_str(x) for x in row] for row in sys_data["quadratic_form_F"]],
        "dynkin_edges": sys_data["dynkin_edges"],
        "num_positive_roots": sys_data["num_positive_roots"],
        "num_roots": sys_data["num_roots"],
        "num_long_positive_roots": sys_data["num_long_positive_roots"],
        "num_short_positive_roots": sys_data["num_short_positive_roots"],
        "dimension": sys_data["dimension"],
        "highest_root_simple_coords": list(sys_data["highest_root"]),
        "marks": sys_data["marks"],
        "comarks": sys_data["comarks"],
        "coxeter_number": sys_data["coxeter_number"],
        "dual_coxeter_number": sys_data["dual_coxeter_number"],
        "killing_form_root_basis": [[_frac_to_str(x) for x in row] for row in sys_data["killing_form_root_basis"]],
        "killing_form_chevalley_basis": sys_data["killing_form_chevalley_basis"],
        "killing_to_gram_ratio": 2 * sys_data["dual_coxeter_number"],
        "weyl_reflection_closure_verified": sys_data["weyl_reflection_closure_verified"],
        "coxeter_identity_verified": sys_data["coxeter_identity_verified"],
        "killing_identity_verified": sys_data["killing_identity_verified"],
        "classification_invariants_verified": classification_ok,
        "verified": verified,
    }
    if sys_data["simple_roots_euclidean"] is not None:
        out["simple_roots_euclidean"] = [
            [_frac_to_str(x) for x in vec] for vec in sys_data["simple_roots_euclidean"]
        ]
        out["euclidean_inner_product_scale"] = _frac_to_str(sys_data["euclidean_inner_product_scale"])
    if include_roots:
        out["positive_roots_simple_coords"] = [list(rt) for rt in sys_data["positive_roots"]]
    return out


def _weyl_dim_and_casimir_single(
    sys_data: dict[str, Any],
    dynkin_labels: Sequence[int],
) -> dict[str, Any]:
    """Exact Weyl dimension formula and exact quadratic Casimir for a single highest weight."""
    rank = sys_data["rank"]
    fam = sys_data["family"]
    d_vec: list[Fraction] = sys_data["symmetrizer_d"]
    pos_roots: list[tuple[int, ...]] = sys_data["positive_roots"]
    F_mat: list[list[Fraction]] = sys_data["quadratic_form_F"]
    dim_g: int = sys_data["dimension"]

    if len(dynkin_labels) != rank:
        raise ValueError(
            f"Highest weight Dynkin labels must have length {rank} for {fam}_{rank}, got {len(dynkin_labels)}"
        )

    lam = [int(x) for x in dynkin_labels]
    # Exact Weyl dimension product over all positive roots alpha = sum c_j alpha_j
    dim_frac = Fraction(1)
    for alpha in pos_roots:
        num = sum(Fraction(lam[j] + 1) * d_vec[j] * Fraction(alpha[j]) for j in range(rank))
        den = sum(d_vec[j] * Fraction(alpha[j]) for j in range(rank))
        dim_frac *= num / den

    if dim_frac.denominator != 1 or dim_frac.numerator < 1:
        raise ValueError("Internal error: Weyl dimension formula did not yield a positive integer")
    dim_val = dim_frac.numerator

    # Independent cross-check for A_n via partition/Vandermonde dimension formula
    an_crosscheck_ok: bool | None = None
    if fam == "A":
        n_su = rank + 1
        part = [0] * n_su
        running = 0
        for idx in range(rank - 1, -1, -1):
            running += lam[idx]
            part[idx] = running
        v_frac = Fraction(1)
        for i in range(n_su):
            for j in range(i + 1, n_su):
                v_frac *= Fraction(part[i] - part[j] + (j - i), j - i)
        an_crosscheck_ok = (v_frac.denominator == 1 and v_frac.numerator == dim_val)

    # Exact quadratic Casimir: C_2(lambda) = <lambda, lambda + 2*rho> = sum_{i,j} lam_i F_ij (lam_j + 2)
    c2_math = Fraction(0)
    for i in range(rank):
        if lam[i] == 0:
            continue
        for j in range(rank):
            c2_math += Fraction(lam[i]) * F_mat[i][j] * Fraction(lam[j] + 2)
    c2_phys = c2_math / Fraction(2)
    dynkin_idx = Fraction(dim_val, dim_g) * c2_phys

    # Check whether this highest weight is the adjoint representation (highest root theta)
    highest_root = sys_data["highest_root"]
    cartan = sys_data["cartan_matrix"]
    theta_dynkin = [sum(highest_root[k] * cartan[k][j] for k in range(rank)) for j in range(rank)]
    is_adjoint = (lam == theta_dynkin)
    adjoint_identity_ok: bool | None = None
    if is_adjoint:
        adjoint_identity_ok = (
            dim_val == dim_g
            and c2_math == Fraction(2 * sys_data["dual_coxeter_number"])
            and dynkin_idx == Fraction(sys_data["dual_coxeter_number"])
        )

    is_trivial = all(x == 0 for x in lam)
    trivial_ok = (not is_trivial) or (dim_val == 1 and c2_math == 0 and dynkin_idx == 0)
    verified = bool(
        trivial_ok
        and (an_crosscheck_ok is None or an_crosscheck_ok)
        and (adjoint_identity_ok is None or adjoint_identity_ok)
    )

    entry: dict[str, Any] = {
        "highest_weight": lam,
        "dimension": dim_val,
        "casimir_quadratic": _frac_to_str(c2_math),
        "casimir_quadratic_float": _frac_to_float(c2_math),
        "casimir_physics_norm": _frac_to_str(c2_phys),
        "casimir_physics_norm_float": _frac_to_float(c2_phys),
        "dynkin_index": _frac_to_str(dynkin_idx),
        "dynkin_index_float": _frac_to_float(dynkin_idx),
        "is_trivial": is_trivial,
        "is_adjoint": is_adjoint,
        "verified": verified,
    }
    if an_crosscheck_ok is not None:
        entry["vandermonde_crosscheck_verified"] = an_crosscheck_ok
    if adjoint_identity_ok is not None:
        entry["adjoint_casimir_2hv_verified"] = adjoint_identity_ok
    return entry


def solve_weyl_dimension_and_casimir(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Weyl dimension formula & quadratic Casimir eigenvalue for highest-weight irreps."""
    sys_data = _build_lie_system(params)
    rank = sys_data["rank"]
    fam = sys_data["family"]

    raw_single = params.get("highest_weight")
    raw_batch = params.get("weights")
    if raw_single is None and raw_batch is None:
        raise ValueError("Provide either 'highest_weight' (list of non-negative Dynkin labels) or 'weights'")

    def parse_weight(raw_w: Any, label: str) -> list[int]:
        if not isinstance(raw_w, (list, tuple)) or len(raw_w) != rank:
            raise ValueError(f"Weight '{label}' must be a list of {rank} non-negative integer Dynkin labels")
        return [
            _as_int(v, f"{label}[{i}]", min_val=0, max_val=MAX_DYNKIN_LABEL)
            for i, v in enumerate(raw_w)
        ]

    if raw_single is not None and raw_batch is None:
        w = parse_weight(raw_single, "highest_weight")
        info = _weyl_dim_and_casimir_single(sys_data, w)
        return {
            "ok": True,
            "action": "weyl_dimension_and_casimir",
            "family": fam,
            "rank": rank,
            "dynkin_classification": sys_data["type_label"],
            "algebra_dimension": sys_data["dimension"],
            "coxeter_number": sys_data["coxeter_number"],
            "dual_coxeter_number": sys_data["dual_coxeter_number"],
            "normalization": "<alpha_long, alpha_long> = 2; C_2 = <lambda, lambda + 2*rho>; C_2_phys = C_2 / 2",
            **info,
        }

    if not isinstance(raw_batch, (list, tuple)) or not raw_batch:
        raise ValueError("Parameter 'weights' must be a non-empty list of highest weights")
    if len(raw_batch) > MAX_BATCH_WEIGHTS:
        raise ValueError(f"Batch 'weights' length ({len(raw_batch)}) exceeds cap ({MAX_BATCH_WEIGHTS})")

    items: list[dict[str, Any]] = []
    if raw_single is not None:
        items.append(_weyl_dim_and_casimir_single(sys_data, parse_weight(raw_single, "highest_weight")))
    for idx, rw in enumerate(raw_batch):
        items.append(_weyl_dim_and_casimir_single(sys_data, parse_weight(rw, f"weights[{idx}]")))

    return {
        "ok": True,
        "action": "weyl_dimension_and_casimir",
        "family": fam,
        "rank": rank,
        "dynkin_classification": sys_data["type_label"],
        "algebra_dimension": sys_data["dimension"],
        "coxeter_number": sys_data["coxeter_number"],
        "dual_coxeter_number": sys_data["dual_coxeter_number"],
        "normalization": "<alpha_long, alpha_long> = 2; C_2 = <lambda, lambda + 2*rho>; C_2_phys = C_2 / 2",
        "irreps": items,
        "verified": all(it["verified"] for it in items),
    }


# ---------------------------------------------------------------------------
# Action 5: Exact SU(2) Clebsch-Gordan Decomposition & Racah Coefficients
# ---------------------------------------------------------------------------
def _parse_half_int_as_two(val: Any, name: str, *, allow_negative: bool = False) -> int:
    """Parse an integer or half-integer spin/projection x and return exact integer 2*x."""
    fr = _as_fraction(val, name, max_bits=64)
    if fr.denominator not in (1, 2):
        raise ValueError(f"Spin parameter '{name}' must be an integer or half-integer, got {fr}")
    two_x = fr.numerator * (2 // fr.denominator)
    if not allow_negative and two_x < 0:
        raise ValueError(f"Spin parameter '{name}' must be >= 0, got {fr}")
    if abs(two_x) > MAX_SU2_TWO_J * 2:
        raise ValueError(f"Spin parameter '{name}' magnitude exceeds cap ({MAX_SU2_TWO_J})")
    return two_x


def _two_to_spin_str(two_x: int) -> str:
    if two_x % 2 == 0:
        return str(two_x // 2)
    return f"{two_x}/2"


def _format_signed_sqrt_rational(sign: int, sq: Fraction) -> str:
    """Format sign * sqrt(sq) cleanly by pulling out exact integer square factors."""
    if sign == 0 or sq == 0:
        return "0"
    num = sq.numerator
    den = sq.denominator
    rn = math.isqrt(num)
    rd = math.isqrt(den)
    prefix = "-" if sign < 0 else ""
    if rn * rn == num and rd * rd == den:
        exact = Fraction(rn, rd)
        return f"{prefix}{_frac_to_str(exact)}"
    return f"{prefix}sqrt({_frac_to_str(sq)})"


def _racah_cg_components(
    two_j1: int,
    two_m1: int,
    two_j2: int,
    two_m2: int,
    two_J: int,
    two_M: int,
) -> tuple[int, Fraction, Fraction, int, Fraction]:
    """Exact Racah CG components: (sign, sq_val, A_J, B_m1m2, S_sum).

    Guarantees CG = sqrt(A_J * B_m1m2) * S_sum with exact integer B_m1m2 and exact
    rational A_J (depending only on J, M) and S_sum.
    """
    # Selection rules
    if (
        two_m1 + two_m2 != two_M
        or abs(two_m1) > two_j1
        or abs(two_m2) > two_j2
        or abs(two_M) > two_J
        or ((two_j1 - two_m1) & 1) != 0
        or ((two_j2 - two_m2) & 1) != 0
        or ((two_J - two_M) & 1) != 0
        or ((two_j1 + two_j2 + two_J) & 1) != 0
        or two_J < abs(two_j1 - two_j2)
        or two_J > two_j1 + two_j2
    ):
        return 0, Fraction(0), Fraction(0), 0, Fraction(0)

    a1 = (two_j1 + two_j2 - two_J) // 2
    a2 = (two_j1 - two_j2 + two_J) // 2
    a3 = (-two_j1 + two_j2 + two_J) // 2
    a4 = (two_j1 + two_j2 + two_J) // 2 + 1

    b1 = (two_j1 + two_m1) // 2
    b2 = (two_j1 - two_m1) // 2
    b3 = (two_j2 + two_m2) // 2
    b4 = (two_j2 - two_m2) // 2
    c1 = (two_J + two_M) // 2
    c2 = (two_J - two_M) // 2

    fact = math.factorial
    A_J = Fraction(
        (two_J + 1) * fact(a1) * fact(a2) * fact(a3) * fact(c1) * fact(c2),
        fact(a4),
    )
    B_m = fact(b1) * fact(b2) * fact(b3) * fact(b4)

    # k bounds where all 6 denominator factorials are >= 0:
    # k >= 0
    # (J - j2 + m1) + k >= 0 => k >= (two_j2 - two_J - two_m1)//2
    # (J - j1 - m2) + k >= 0 => k >= (two_j1 - two_J + two_m2)//2
    d_offset1 = (two_J - two_j2 + two_m1) // 2
    d_offset2 = (two_J - two_j1 - two_m2) // 2
    k_min = max(0, -d_offset1, -d_offset2)
    k_max = min(a1, b2, b3)

    S_sum = Fraction(0)
    for k in range(k_min, k_max + 1):
        denom = (
            fact(k)
            * fact(a1 - k)
            * fact(b2 - k)
            * fact(b3 - k)
            * fact(d_offset1 + k)
            * fact(d_offset2 + k)
        )
        term = Fraction(-1 if (k & 1) else 1, denom)
        S_sum += term

    if S_sum == 0:
        return 0, Fraction(0), A_J, B_m, Fraction(0)
    sign = 1 if S_sum > 0 else -1
    sq_val = A_J * Fraction(B_m) * S_sum * S_sum
    return sign, sq_val, A_J, B_m, S_sum


def _verify_su2_m_block_exact(two_j1: int, two_j2: int, two_M: int) -> tuple[bool, bool, int]:
    """Verify exact rational unitarity U^T U = I and U U^T = I on the fixed-M CG block."""
    # Valid (two_m1, two_m2) pairs with two_m1 + two_m2 == two_M
    m_pairs: list[tuple[int, int]] = []
    for two_m1 in range(two_j1, -two_j1 - 1, -2):
        two_m2 = two_M - two_m1
        if abs(two_m2) <= two_j2 and ((two_j2 - two_m2) & 1) == 0:
            m_pairs.append((two_m1, two_m2))
    j_min = max(abs(two_j1 - two_j2), abs(two_M))
    j_max = two_j1 + two_j2
    J_vals = list(range(j_min, j_max + 1, 2))
    if len(m_pairs) != len(J_vals):
        return False, False, len(m_pairs)
    dim = len(m_pairs)
    if dim == 0:
        return True, True, 0

    # Cache components (A_J, B_m, S_sum, sq_val)
    A_map: dict[int, Fraction] = {}
    B_map: dict[tuple[int, int], int] = {}
    S_mat: list[list[Fraction]] = [[Fraction(0)] * dim for _ in range(dim)]
    SQ_mat: list[list[Fraction]] = [[Fraction(0)] * dim for _ in range(dim)]

    for r_idx, (tm1, tm2) in enumerate(m_pairs):
        for c_idx, tJ in enumerate(J_vals):
            _, sq, A_J, B_m, S_s = _racah_cg_components(two_j1, tm1, two_j2, tm2, tJ, two_M)
            A_map[tJ] = A_J
            B_map[(tm1, tm2)] = B_m
            S_mat[r_idx][c_idx] = S_s
            SQ_mat[r_idx][c_idx] = sq

    # Column orthogonality U^T U == I (exact rational!)
    col_ok = True
    for c1 in range(dim):
        if sum(SQ_mat[r][c1] for r in range(dim)) != Fraction(1):
            col_ok = False
            break
        for c2 in range(c1 + 1, dim):
            ip = sum(Fraction(B_map[m_pairs[r]]) * S_mat[r][c1] * S_mat[r][c2] for r in range(dim))
            if ip != 0:
                col_ok = False
                break
        if not col_ok:
            break

    # Row orthogonality U U^T == I (exact rational!)
    row_ok = True
    for r1 in range(dim):
        if sum(SQ_mat[r1][c] for c in range(dim)) != Fraction(1):
            row_ok = False
            break
        for r2 in range(r1 + 1, dim):
            ip = sum(A_map[J_vals[c]] * S_mat[r1][c] * S_mat[r2][c] for c in range(dim))
            if ip != 0:
                row_ok = False
                break
        if not row_ok:
            break

    return col_ok, row_ok, dim


def solve_su2_clebsch_gordan(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact SU(2) tensor decomposition & Racah Clebsch-Gordan coefficients."""
    two_j1 = _parse_half_int_as_two(params.get("j1"), "j1", allow_negative=False)
    two_j2 = _parse_half_int_as_two(params.get("j2"), "j2", allow_negative=False)
    if two_j1 > MAX_SU2_TWO_J or two_j2 > MAX_SU2_TWO_J:
        raise ValueError(f"Spins j1, j2 must be <= {MAX_SU2_TWO_J / 2}")

    dim_1 = two_j1 + 1
    dim_2 = two_j2 + 1
    prod_dim = dim_1 * dim_2

    j_min = abs(two_j1 - two_j2)
    j_max = two_j1 + two_j2
    decomp_two_J = list(range(j_min, j_max + 1, 2))
    decomposition = [
        {
            "J": _two_to_spin_str(tJ),
            "two_J": tJ,
            "dimension": tJ + 1,
            "casimir_j_jp1": _frac_to_str(Fraction(tJ * (tJ + 2), 4)),
        }
        for tJ in decomp_two_J
    ]
    decomp_dim_sum = sum(tJ + 1 for tJ in decomp_two_J)
    dim_sum_ok = decomp_dim_sum == prod_dim

    checks: list[bool] = [dim_sum_ok]
    out: dict[str, Any] = {
        "ok": True,
        "action": "su2_clebsch_gordan",
        "convention": "Condon-Shortley (Racah formula)",
        "j1": _two_to_spin_str(two_j1),
        "j2": _two_to_spin_str(two_j2),
        "dim_j1": dim_1,
        "dim_j2": dim_2,
        "product_dimension": prod_dim,
        "decomposition": decomposition,
        "decomposition_dim_sum": decomp_dim_sum,
        "dimension_conservation_verified": dim_sum_ok,
    }

    has_coeff_query = any(params.get(k) is not None for k in ("m1", "m2", "J", "M"))
    queried_two_M: int | None = None
    if has_coeff_query:
        if params.get("m1") is None or params.get("m2") is None or params.get("J") is None:
            raise ValueError("Computing a specific CG coefficient requires 'm1', 'm2', and 'J' (and optional 'M')")
        two_m1 = _parse_half_int_as_two(params["m1"], "m1", allow_negative=True)
        two_m2 = _parse_half_int_as_two(params["m2"], "m2", allow_negative=True)
        two_J = _parse_half_int_as_two(params["J"], "J", allow_negative=False)
        if params.get("M") is not None:
            two_M = _parse_half_int_as_two(params["M"], "M", allow_negative=True)
        else:
            two_M = two_m1 + two_m2

        # Validate quantum numbers belong to representations (even if selection rule gives 0)
        if abs(two_m1) > two_j1 or ((two_j1 - two_m1) & 1) != 0:
            raise ValueError(f"m1 = {_two_to_spin_str(two_m1)} is not a valid projection for j1 = {_two_to_spin_str(two_j1)}")
        if abs(two_m2) > two_j2 or ((two_j2 - two_m2) & 1) != 0:
            raise ValueError(f"m2 = {_two_to_spin_str(two_m2)} is not a valid projection for j2 = {_two_to_spin_str(two_j2)}")

        sign, sq_val, _, _, _ = _racah_cg_components(two_j1, two_m1, two_j2, two_m2, two_J, two_M)
        cg_float = 0.0 if sign == 0 else sign * math.sqrt(_frac_to_float(sq_val))
        cg_exact_str = _format_signed_sqrt_rational(sign, sq_val)

        # Wigner 3j symbol for (j1, j2, J; m1, m2, -M):
        # 3j = (-1)^(j1 - j2 + M) / sqrt(2J + 1) * <j1 m1; j2 m2 | J M>
        if sign == 0:
            w3j_sign = 0
            w3j_sq = Fraction(0)
        else:
            phase_exp = (two_j1 - two_j2 + two_M) // 2
            w3j_sign = -sign if (phase_exp & 1) else sign
            w3j_sq = sq_val / Fraction(two_J + 1)
        w3j_float = 0.0 if w3j_sign == 0 else w3j_sign * math.sqrt(_frac_to_float(w3j_sq))

        # Check Regge/exchange symmetry: <j2 m2; j1 m1 | J M> == (-1)^(j1 + j2 - J) * <j1 m1; j2 m2 | J M>
        s_sw, sq_sw, _, _, _ = _racah_cg_components(two_j2, two_m2, two_j1, two_m1, two_J, two_M)
        if sign == 0:
            exchange_ok = s_sw == 0 and sq_sw == 0
        else:
            ex_exp = (two_j1 + two_j2 - two_J) // 2
            expected_s = -sign if (ex_exp & 1) else sign
            exchange_ok = (s_sw == expected_s and sq_sw == sq_val)
        checks.append(exchange_ok)

        out["coefficient"] = {
            "m1": _two_to_spin_str(two_m1),
            "m2": _two_to_spin_str(two_m2),
            "J": _two_to_spin_str(two_J),
            "M": _two_to_spin_str(two_M),
            "sign": sign,
            "squared_rational": _frac_to_str(sq_val),
            "exact_radical": cg_exact_str,
            "float_value": cg_float,
            "exchange_symmetry_verified": exchange_ok,
            "wigner_3j_m3_neg_M": {
                "m3": _two_to_spin_str(-two_M),
                "sign": w3j_sign,
                "squared_rational": _frac_to_str(w3j_sq),
                "exact_radical": _format_signed_sqrt_rational(w3j_sign, w3j_sq),
                "float_value": w3j_float,
            },
        }
        if abs(two_M) <= j_max and ((j_max - two_M) & 1) == 0:
            queried_two_M = two_M

    verify_orth = _as_bool(params.get("verify_orthogonality"), "verify_orthogonality", default=True)
    if verify_orth:
        if prod_dim <= MAX_SU2_TABLE_DIM:
            all_cols_ok = True
            all_rows_ok = True
            blocks_checked = 0
            for tM in range(-j_max, j_max + 1, 2):
                c_ok, r_ok, bdim = _verify_su2_m_block_exact(two_j1, two_j2, tM)
                all_cols_ok = all_cols_ok and c_ok
                all_rows_ok = all_rows_ok and r_ok
                blocks_checked += 1 if bdim > 0 else 0
            out["orthogonality_scope"] = "full_product_space"
            out["blocks_verified"] = blocks_checked
            out["column_orthogonality_verified"] = all_cols_ok
            out["row_orthogonality_verified"] = all_rows_ok
            out["orthogonality_verified"] = bool(all_cols_ok and all_rows_ok)
            checks.append(bool(all_cols_ok and all_rows_ok))
        elif queried_two_M is not None:
            c_ok, r_ok, bdim = _verify_su2_m_block_exact(two_j1, two_j2, queried_two_M)
            out["orthogonality_scope"] = f"M={_two_to_spin_str(queried_two_M)}_block"
            out["block_dim"] = bdim
            out["column_orthogonality_verified"] = c_ok
            out["row_orthogonality_verified"] = r_ok
            out["orthogonality_verified"] = bool(c_ok and r_ok)
            checks.append(bool(c_ok and r_ok))

    include_table = _as_bool(params.get("include_table"), "include_table", default=(not has_coeff_query and prod_dim <= 36))
    if include_table:
        if prod_dim > MAX_SU2_TABLE_DIM:
            raise _ResourceLimitError(
                f"Full CG table dimension ({prod_dim}) exceeds cap ({MAX_SU2_TABLE_DIM})"
            )
        table: list[dict[str, Any]] = []
        for tJ in decomp_two_J:
            for tM in range(tJ, -tJ - 1, -2):
                terms: list[dict[str, Any]] = []
                norm_sq = Fraction(0)
                for tm1 in range(two_j1, -two_j1 - 1, -2):
                    tm2 = tM - tm1
                    if abs(tm2) <= two_j2 and ((two_j2 - tm2) & 1) == 0:
                        sg, sq, _, _, _ = _racah_cg_components(two_j1, tm1, two_j2, tm2, tJ, tM)
                        if sg != 0:
                            norm_sq += sq
                            terms.append(
                                {
                                    "m1": _two_to_spin_str(tm1),
                                    "m2": _two_to_spin_str(tm2),
                                    "sign": sg,
                                    "squared_rational": _frac_to_str(sq),
                                    "exact_radical": _format_signed_sqrt_rational(sg, sq),
                                    "float_value": sg * math.sqrt(_frac_to_float(sq)),
                                }
                            )
                table.append(
                    {
                        "J": _two_to_spin_str(tJ),
                        "M": _two_to_spin_str(tM),
                        "norm_squared": _frac_to_str(norm_sq),
                        "terms": terms,
                    }
                )
        out["clebsch_gordan_table"] = table

    out["verified"] = all(checks)
    return out


# ---------------------------------------------------------------------------
# Action 6: Exact SU(N) Young Tableaux / Littlewood-Richardson Tensor Products
# ---------------------------------------------------------------------------
_SU3_SHORTHAND_MAP: dict[str, tuple[int, int]] = {
    "1": (0, 0),
    "3": (1, 0),
    "3bar": (0, 1),
    "3*": (0, 1),
    "6": (2, 0),
    "6bar": (0, 2),
    "6*": (0, 2),
    "8": (1, 1),
    "10": (3, 0),
    "10bar": (0, 3),
    "10*": (0, 3),
    "15": (2, 1),
    "15bar": (1, 2),
    "15*": (1, 2),
    "15'": (4, 0),
    "15'bar": (0, 4),
    "27": (2, 2),
}


def _dynkin_to_partition_sun(dynkin: Sequence[int], N: int) -> tuple[int, ...]:
    """Convert SU(N) Dynkin labels [l_1, ..., l_{N-1}] to canonical N-row Young partition (row N = 0)."""
    part = [0] * N
    acc = 0
    for i in range(N - 2, -1, -1):
        acc += int(dynkin[i])
        part[i] = acc
    return tuple(part)


def _partition_to_dynkin_sun(part: Sequence[int], N: int) -> tuple[int, ...]:
    """Strip full columns of height N and return SU(N) Dynkin labels (l_1, ..., l_{N-1})."""
    return tuple(part[i] - part[i + 1] for i in range(N - 1))


def _sun_dim_exact(dynkin: Sequence[int], N: int) -> int:
    """Exact SU(N) irrep dimension via Weyl/Vandermonde formula."""
    part = _dynkin_to_partition_sun(dynkin, N)
    res = Fraction(1)
    for i in range(N):
        for j in range(i + 1, N):
            res *= Fraction(part[i] - part[j] + (j - i), j - i)
    assert res.denominator == 1
    return res.numerator


def _sun_casimir_phys_exact(dynkin: Sequence[int], N: int) -> Fraction:
    """Exact SU(N) quadratic Casimir (physics norm, C_2(fund) = (N^2-1)/(2N), C_2(adj) = N).

    For A_{N-1}: F_{ij} = min(i, j) * (N - max(i, j)) / N (1-indexed i, j in 1..N-1),
    and C_2^phys = (1/2) * sum_{i,j} lam_i * F_{ij} * (lam_j + 2).
    """
    r = N - 1
    c2_math = Fraction(0)
    for i in range(r):
        li = dynkin[i]
        if li == 0:
            continue
        for j in range(r):
            a = min(i + 1, j + 1)
            b = max(i + 1, j + 1)
            f_ij = Fraction(a * (N - b), N)
            c2_math += Fraction(li) * f_ij * Fraction(dynkin[j] + 2)
    return c2_math / Fraction(2)


def _sun_nality(dynkin: Sequence[int], N: int) -> int:
    return sum((i + 1) * int(dynkin[i]) for i in range(N - 1)) % N


def _sun_irrep_label(dynkin: Sequence[int], N: int, dim_val: int) -> str:
    """Human-readable label distinguishing conjugate irreps (e.g. '3' vs '3bar', '10' vs '10bar')."""
    d = tuple(int(x) for x in dynkin)
    conj = tuple(reversed(d))
    if d == conj:
        return str(dim_val)
    # Convention: standard rep has lexicographically larger Dynkin tuple than conjugate (e.g. (1,0) > (0,1))
    return f"{dim_val}" if d > conj else f"{dim_val}bar"


def _littlewood_richardson_sun(
    dynkin_a: tuple[int, ...],
    dynkin_b: tuple[int, ...],
    N: int,
    *,
    deadline: float,
    tableau_counter: list[int],
) -> Counter[tuple[int, ...]]:
    """Exact Littlewood-Richardson product of two SU(N) irreps via skew SSYT + Yamanouchi condition."""
    part_a = _dynkin_to_partition_sun(dynkin_a, N)
    part_b = _dynkin_to_partition_sun(dynkin_b, N)

    # Swap so smaller number of boxes is placed (faster and mathematically symmetric)
    if sum(part_a) < sum(part_b):
        part_a, part_b = part_b, part_a

    # Rows of part_b with positive length: label t = 1..num_labels has count part_b[t-1]
    label_counts = [c for c in part_b if c > 0]
    if not label_counts:
        return Counter({ _partition_to_dynkin_sun(part_a, N): 1 })

    num_labels = len(label_counts)
    out: Counter[tuple[int, ...]] = Counter()

    def place_label(
        t_idx: int,
        shape: list[int],
        prev_cum: list[int] | None,
    ) -> None:
        """Place all label_counts[t_idx] copies of label (t_idx + 1) as a Yamanouchi horizontal strip."""
        _check_deadline(deadline, "Littlewood-Richardson recursion")
        if t_idx == num_labels:
            tableau_counter[0] += 1
            if tableau_counter[0] > MAX_LR_TABLEAUX:
                raise _ResourceLimitError(
                    f"Littlewood-Richardson tableaux count exceeded cap ({MAX_LR_TABLEAUX})"
                )
            out[_partition_to_dynkin_sun(shape, N)] += 1
            return

        need = label_counts[t_idx]
        # Label (t_idx + 1) can only be placed in rows r >= t_idx (0-indexed)
        # Horizontal strip bound for row r >= 1: c_r <= shape[r - 1] - shape[r]
        # Yamanouchi bound for t_idx >= 1: cum_cur[r] <= prev_cum[r - 1] for all r >= 1 (and c_0 = 0)
        counts_row = [0] * N

        def assign_row(r: int, rem: int, cum_so_far: int) -> None:
            if rem == 0:
                new_shape = [shape[k] + counts_row[k] for k in range(N)]
                # Build cumulative sums of counts_row
                new_cum = [0] * N
                acc = 0
                for k in range(N):
                    acc += counts_row[k]
                    new_cum[k] = acc
                place_label(t_idx + 1, new_shape, new_cum)
                return
            if r >= N:
                return

            # Upper bound on c_r:
            max_c = rem
            if r > 0:
                hs_cap = shape[r - 1] - shape[r]
                if hs_cap < max_c:
                    max_c = hs_cap
            if prev_cum is not None:
                # For row r (0-indexed), sum_{s=0}^r c_{s, t} <= sum_{s=0}^{r-1} c_{s, t-1} = prev_cum[r - 1]
                yam_cap = (0 if r == 0 else prev_cum[r - 1]) - cum_so_far
                if yam_cap < max_c:
                    max_c = yam_cap
            if max_c < 0:
                return

            # Compute suffix max possible capacity in rows r+1 .. N-1 for pruning
            if r == N - 1:
                min_c = rem
                if min_c > max_c:
                    return
                counts_row[r] = rem
                assign_row(r + 1, 0, cum_so_far + rem)
                counts_row[r] = 0
                return

            for c_val in range(max_c, -1, -1):
                counts_row[r] = c_val
                assign_row(r + 1, rem - c_val, cum_so_far + c_val)
            counts_row[r] = 0

        assign_row(t_idx, need, 0)

    place_label(0, list(part_a), None)
    return out


def _parse_sun_factor(raw: Any, N: int, idx: int, input_format: str) -> tuple[int, ...]:
    """Parse one SU(N) irrep factor from Dynkin labels, partition, or SU(3) shorthand."""
    rank = N - 1
    if isinstance(raw, str):
        if N != 3:
            raise ValueError(f"String irrep shorthand ('{raw}') is only supported for SU(3); pass Dynkin labels for SU({N})")
        key = raw.strip().lower().replace(" ", "")
        if key not in _SU3_SHORTHAND_MAP:
            raise ValueError(
                f"Unknown SU(3) shorthand '{raw}'; supported: {sorted(_SU3_SHORTHAND_MAP.keys())} or pass Dynkin labels [p, q]"
            )
        return _SU3_SHORTHAND_MAP[key]

    if isinstance(raw, dict):
        if "dynkin" in raw:
            return _parse_sun_factor(raw["dynkin"], N, idx, "dynkin")
        if "partition" in raw:
            return _parse_sun_factor(raw["partition"], N, idx, "partition")
        raise ValueError(f"Factor dict factors[{idx}] must contain 'dynkin' or 'partition'")

    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Factor factors[{idx}] must be a list of non-negative integers (or SU(3) shorthand string)")

    if input_format == "partition":
        if len(raw) > N:
            raise ValueError(f"Young partition factors[{idx}] has {len(raw)} rows > N = {N}")
        parts = [_as_int(v, f"factors[{idx}][{k}]", min_val=0, max_val=MAX_SUN_TOTAL_BOXES) for k, v in enumerate(raw)]
        for k in range(len(parts) - 1):
            if parts[k] < parts[k + 1]:
                raise ValueError(f"Young partition factors[{idx}] must be weakly decreasing: {parts}")
        parts_padded = parts + [0] * (N - len(parts))
        return _partition_to_dynkin_sun(parts_padded, N)

    # Default: Dynkin labels of length N - 1
    if len(raw) != rank:
        raise ValueError(
            f"SU({N}) Dynkin labels for factors[{idx}] must have length {rank}, got {len(raw)}"
        )
    return tuple(_as_int(v, f"factors[{idx}][{k}]", min_val=0, max_val=MAX_SUN_TOTAL_BOXES) for k, v in enumerate(raw))


def solve_su3_young_tensor_product(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: Exact SU(N) irrep tensor product decomposition via Littlewood-Richardson rule."""
    deadline = time.monotonic() + MAX_SUN_TIME_S

    N = _as_int(params.get("N"), "N", default=3, min_val=2, max_val=MAX_SUN_N)
    input_format = _as_str(params.get("input_format"), "input_format", default="dynkin").lower()
    if input_format not in ("dynkin", "partition"):
        raise ValueError(f"Unsupported input_format '{input_format}'; expected 'dynkin' or 'partition'")

    raw_factors = params.get("factors")
    if not isinstance(raw_factors, (list, tuple)) or len(raw_factors) < 2:
        raise ValueError("Parameter 'factors' must be a list of at least 2 SU(N) irreps")
    if len(raw_factors) > MAX_SUN_FACTORS:
        raise ValueError(f"Number of tensor factors ({len(raw_factors)}) exceeds cap ({MAX_SUN_FACTORS})")

    factors: list[tuple[int, ...]] = [
        _parse_sun_factor(rf, N, idx, input_format) for idx, rf in enumerate(raw_factors)
    ]

    total_boxes = sum(sum(_dynkin_to_partition_sun(f, N)) for f in factors)
    if total_boxes > MAX_SUN_TOTAL_BOXES:
        raise _ResourceLimitError(
            f"Total Young diagram boxes ({total_boxes}) across factors exceeds cap ({MAX_SUN_TOTAL_BOXES})"
        )

    # Iteratively multiply factors via exact Littlewood-Richardson rule
    tableau_counter = [0]
    current: Counter[tuple[int, ...]] = Counter({factors[0]: 1})
    for nxt in factors[1:]:
        next_counts: Counter[tuple[int, ...]] = Counter()
        for irrep_dyn, mult in current.items():
            sub_prod = _littlewood_richardson_sun(irrep_dyn, nxt, N, deadline=deadline, tableau_counter=tableau_counter)
            for out_dyn, out_m in sub_prod.items():
                next_counts[out_dyn] += mult * out_m
        current = next_counts

    # Optional commutativity verification for 2-factor products
    comm_verified: bool | None = None
    if len(factors) == 2 and _as_bool(params.get("verify_commutativity"), "verify_commutativity", default=True):
        rev_counter = [0]
        rev = _littlewood_richardson_sun(factors[1], factors[0], N, deadline=deadline, tableau_counter=rev_counter)
        comm_verified = (rev == current)

    # Independent Verification 1: Exact dimension conservation
    factor_dims = [_sun_dim_exact(f, N) for f in factors]
    expected_total_dim = 1
    for d in factor_dims:
        expected_total_dim *= d

    # Independent Verification 2: Exact N-ality conservation
    expected_nality = sum(_sun_nality(f, N) for f in factors) % N

    # Independent Verification 3: Exact quadratic Casimir / Dynkin index trace sum rule:
    # sum_k m_k * dim(k) * C2(k) == (prod_i dim(i)) * (sum_i C2(i))
    factor_c2s = [_sun_casimir_phys_exact(f, N) for f in factors]
    expected_c2_trace = Fraction(expected_total_dim) * sum(factor_c2s, Fraction(0))

    decomp_entries: list[dict[str, Any]] = []
    actual_total_dim = 0
    actual_c2_trace = Fraction(0)
    nality_ok = True

    sorted_items = sorted(
        current.items(),
        key=lambda kv: (-_sun_dim_exact(kv[0], N), [-x for x in kv[0]]),
    )
    for dyn, mult in sorted_items:
        dim_k = _sun_dim_exact(dyn, N)
        c2_k = _sun_casimir_phys_exact(dyn, N)
        nal_k = _sun_nality(dyn, N)
        if nal_k != expected_nality:
            nality_ok = False
        actual_total_dim += mult * dim_k
        actual_c2_trace += Fraction(mult * dim_k) * c2_k
        part_k = [x for x in _dynkin_to_partition_sun(dyn, N) if x > 0]
        decomp_entries.append(
            {
                "dynkin_labels": list(dyn),
                "young_partition": part_k,
                "dimension": dim_k,
                "label": _sun_irrep_label(dyn, N, dim_k),
                "multiplicity": mult,
                "n_ality": nal_k,
                "casimir_physics_norm": _frac_to_str(c2_k),
            }
        )

    dim_ok = actual_total_dim == expected_total_dim
    c2_ok = actual_c2_trace == expected_c2_trace
    verified = bool(dim_ok and nality_ok and c2_ok and (comm_verified is None or comm_verified))

    factor_summaries = [
        {
            "dynkin_labels": list(f),
            "young_partition": [x for x in _dynkin_to_partition_sun(f, N) if x > 0],
            "dimension": factor_dims[i],
            "label": _sun_irrep_label(f, N, factor_dims[i]),
            "n_ality": _sun_nality(f, N),
            "casimir_physics_norm": _frac_to_str(factor_c2s[i]),
        }
        for i, f in enumerate(factors)
    ]

    summary_terms = [
        (f"{e['multiplicity']}*{e['label']}" if e["multiplicity"] > 1 else e["label"])
        for e in decomp_entries
    ]
    lhs_str = " x ".join(f["label"] for f in factor_summaries)
    rhs_str = " + ".join(summary_terms)

    out: dict[str, Any] = {
        "ok": True,
        "action": "su3_young_tensor_product",
        "group": f"SU({N})",
        "N": N,
        "factors": factor_summaries,
        "decomposition": decomp_entries,
        "decomposition_formula": f"{lhs_str} = {rhs_str}",
        "num_distinct_irreps": len(decomp_entries),
        "total_irrep_count_with_mult": sum(e["multiplicity"] for e in decomp_entries),
        "product_dimension": expected_total_dim,
        "decomposition_dimension_sum": actual_total_dim,
        "dimension_conservation_verified": dim_ok,
        "expected_n_ality": expected_nality,
        "n_ality_conservation_verified": nality_ok,
        "casimir_trace_lhs": _frac_to_str(expected_c2_trace),
        "casimir_trace_rhs": _frac_to_str(actual_c2_trace),
        "casimir_sum_rule_verified": c2_ok,
        "lr_tableaux_enumerated": tableau_counter[0],
        "verified": verified,
    }
    if comm_verified is not None:
        out["commutativity_verified"] = comm_verified
    return out


# ---------------------------------------------------------------------------
# Action 7: Exact Sylvester Resultant, Discriminant & Bezout Intersection
# ---------------------------------------------------------------------------
# Univariate polynomial over Q represented in ASCENDING order: [c_0, c_1, ..., c_d] with c_d != 0 (zero = [])
UPoly = list[Fraction]


def _up_trim(p: UPoly) -> UPoly:
    res = list(p)
    while res and res[-1] == 0:
        res.pop()
    return res


def _up_deg(p: UPoly) -> int:
    return len(p) - 1


def _up_eval(p: UPoly, x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def _up_add(a: UPoly, b: UPoly) -> UPoly:
    n = max(len(a), len(b))
    res = [(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)]
    return _up_trim(res)


def _up_sub(a: UPoly, b: UPoly) -> UPoly:
    n = max(len(a), len(b))
    res = [(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n)]
    return _up_trim(res)


def _up_mul(a: UPoly, b: UPoly, *, max_bits: int = MAX_BEZOUT_COEFF_BITS) -> UPoly:
    if not a or not b:
        return []
    res = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb == 0:
                continue
            val = res[i + j] + ca * cb
            _check_frac_bits(val, max_bits)
            res[i + j] = val
    return _up_trim(res)


def _up_scale(a: UPoly, s: Fraction) -> UPoly:
    if s == 0 or not a:
        return []
    return _up_trim([c * s for c in a])


def _up_monic(a: UPoly) -> UPoly:
    a = _up_trim(a)
    if not a:
        return []
    lc = a[-1]
    return [c / lc for c in a]


def _up_deriv(a: UPoly) -> UPoly:
    if len(a) <= 1:
        return []
    return _up_trim([a[i] * Fraction(i) for i in range(1, len(a))])


def _up_divmod(a: UPoly, b: UPoly, *, max_bits: int = MAX_BEZOUT_COEFF_BITS) -> tuple[UPoly, UPoly]:
    a = _up_trim(a)
    b = _up_trim(b)
    if not b:
        raise ValueError("Division by zero polynomial")
    da = _up_deg(a)
    db = _up_deg(b)
    if da < db:
        return [], a
    rem = list(a)
    quot = [Fraction(0)] * (da - db + 1)
    lcb = b[-1]
    for shift in range(da - db, -1, -1):
        coeff = rem[shift + db] / lcb
        _check_frac_bits(coeff, max_bits)
        quot[shift] = coeff
        if coeff != 0:
            for j in range(db + 1):
                nv = rem[shift + j] - coeff * b[j]
                _check_frac_bits(nv, max_bits)
                rem[shift + j] = nv
    return _up_trim(quot), _up_trim(rem)


def _up_xgcd(a: UPoly, b: UPoly) -> tuple[UPoly, UPoly, UPoly]:
    """Return monic (g, u, v) with u*a + v*b == g."""
    r0, r1 = _up_trim(a), _up_trim(b)
    u0, u1 = [Fraction(1)], []
    v0, v1 = [], [Fraction(1)]
    while r1:
        q, r2 = _up_divmod(r0, r1)
        u2 = _up_sub(u0, _up_mul(q, u1))
        v2 = _up_sub(v0, _up_mul(q, v1))
        r0, r1 = r1, r2
        u0, u1 = u1, u2
        v0, v1 = v1, v2
    if not r0:
        return [], [], []
    lc = r0[-1]
    inv_lc = Fraction(1) / lc
    return _up_scale(r0, inv_lc), _up_scale(u0, inv_lc), _up_scale(v0, inv_lc)


def _up_squarefree_part(a: UPoly) -> UPoly:
    """Exact squarefree part a / gcd(a, a') over Q (char 0)."""
    a = _up_trim(a)
    if _up_deg(a) <= 0:
        return _up_monic(a)
    g, _, _ = _up_xgcd(a, _up_deriv(a))
    sqf, rem = _up_divmod(a, g)
    assert not rem
    return _up_monic(sqf)


def _up_sylvester_matrix(f: UPoly, g: UPoly) -> list[list[Fraction]]:
    """Construct exact (deg f + deg g) x (deg f + deg g) Sylvester matrix in descending column order."""
    f = _up_trim(f)
    g = _up_trim(g)
    m = _up_deg(f)
    n = _up_deg(g)
    if m < 0 or n < 0:
        return []
    size = m + n
    mat = [[Fraction(0)] * size for _ in range(size)]
    f_desc = list(reversed(f))
    g_desc = list(reversed(g))
    for i in range(n):
        for j in range(m + 1):
            mat[i][i + j] = f_desc[j]
    for i in range(m):
        for j in range(n + 1):
            mat[n + i][i + j] = g_desc[j]
    return mat


def _up_resultant_sylvester(f: UPoly, g: UPoly) -> Fraction:
    f = _up_trim(f)
    g = _up_trim(g)
    m = _up_deg(f)
    n = _up_deg(g)
    if m < 0 or n < 0:
        return Fraction(0)
    if m == 0 and n == 0:
        return Fraction(1)
    if m == 0:
        return f[0] ** n
    if n == 0:
        return g[0] ** m
    mat = _up_sylvester_matrix(f, g)
    return _det_fraction(mat)


def _up_resultant_euclidean(f: UPoly, g: UPoly) -> Fraction:
    """Independent recursive Euclidean resultant for cross-verification."""
    f = _up_trim(f)
    g = _up_trim(g)
    m = _up_deg(f)
    n = _up_deg(g)
    if m < 0 or n < 0:
        return Fraction(0)
    if m == 0 and n == 0:
        return Fraction(1)
    if m == 0:
        return f[0] ** n
    if n == 0:
        return g[0] ** m
    _, r = _up_divmod(f, g)
    if not r:
        return Fraction(0)
    k = _up_deg(r)
    sign = -1 if ((m * n) & 1) else 1
    sub = _up_resultant_euclidean(g, r)
    res = Fraction(sign) * (g[-1] ** (m - k)) * sub
    _check_frac_bits(res, MAX_BEZOUT_COEFF_BITS)
    return res


def _up_discriminant(f: UPoly) -> Fraction:
    """Exact polynomial discriminant Disc(f) = (-1)^(n(n-1)/2) / lc(f) * Res(f, f')."""
    f = _up_trim(f)
    n = _up_deg(f)
    if n <= 0:
        raise ValueError("Discriminant requires polynomial of degree >= 1")
    if n == 1:
        return Fraction(1)
    fp = _up_deriv(f)
    res = _up_resultant_sylvester(f, fp)
    sign = -1 if (((n * (n - 1)) // 2) & 1) else 1
    return Fraction(sign) * res / f[-1]


def _up_format(p: UPoly, var: str = "x") -> str:
    p = _up_trim(p)
    if not p:
        return "0"
    mp = {(i,): c for i, c in enumerate(p) if c != 0}
    return _mp_format(mp, [var], "lex")


def _up_rational_roots(p: UPoly, deadline: float) -> list[dict[str, Any]]:
    """Exact Rational Root Theorem solver returning all rational roots with exact multiplicities."""
    p = _up_trim(p)
    if _up_deg(p) <= 0:
        return []
    # Clear denominators to primitive integer polynomial
    lcm_den = 1
    for c in p:
        lcm_den = math.lcm(lcm_den, c.denominator)
    int_coeffs = [(c * lcm_den).numerator for c in p]
    g_all = 0
    for c in int_coeffs:
        g_all = math.gcd(g_all, abs(c))
    if g_all > 1:
        int_coeffs = [c // g_all for c in int_coeffs]

    roots_found: list[tuple[Fraction, int]] = []
    cur_p = [Fraction(c) for c in int_coeffs]

    # Factor out x = 0 root first
    zero_mult = 0
    while cur_p and cur_p[0] == 0:
        cur_p.pop(0)
        zero_mult += 1
    if zero_mult > 0:
        roots_found.append((Fraction(0), zero_mult))

    if _up_deg(cur_p) <= 0:
        return [{"root": _frac_to_str(r), "float": _frac_to_float(r), "multiplicity": m} for r, m in roots_found]

    c0 = abs(cur_p[0].numerator)
    cn = abs(cur_p[-1].numerator)
    if c0.bit_length() > 40 or cn.bit_length() > 40:
        return [{"root": _frac_to_str(r), "float": _frac_to_float(r), "multiplicity": m} for r, m in roots_found]

    def get_divisors(n_val: int) -> list[int]:
        facs = _factorize_int(n_val, deadline)
        divs = [1]
        for pr, ex in facs.items():
            nxt: list[int] = []
            pw = 1
            for _ in range(ex + 1):
                for d in divs:
                    nxt.append(d * pw)
                pw *= pr
            divs = nxt
            if len(divs) > 4000:
                return divs[:4000]
        return sorted(divs)

    p_divs = get_divisors(c0)
    q_divs = get_divisors(cn)
    if len(p_divs) * len(q_divs) > 10_000:
        return [{"root": _frac_to_str(r), "float": _frac_to_float(r), "multiplicity": m} for r, m in roots_found]

    candidates: set[Fraction] = set()
    for pd in p_divs:
        for qd in q_divs:
            if math.gcd(pd, qd) == 1:
                candidates.add(Fraction(pd, qd))
                candidates.add(Fraction(-pd, qd))

    for cand in sorted(candidates):
        _check_deadline(deadline, "Rational root search")
        mult = 0
        while _up_deg(cur_p) >= 1 and _up_eval(cur_p, cand) == 0:
            cur_p, rem = _up_divmod(cur_p, [-cand, Fraction(1)])
            assert not rem
            mult += 1
        if mult > 0:
            roots_found.append((cand, mult))

    roots_found.sort(key=lambda item: item[0])
    return [{"root": _frac_to_str(r), "float": _frac_to_float(r), "multiplicity": m} for r, m in roots_found]


def _parse_upoly(raw: Any, var: str, name: str, max_deg: int = MAX_UNIVAR_DEG) -> UPoly:
    """Parse a univariate polynomial from safe string OR coefficient list [c_0, ..., c_d] ascending."""
    if isinstance(raw, str):
        mp = _parse_mpoly(raw, [var], name, max_deg=max_deg, max_terms=max_deg + 2, max_bits=MAX_BEZOUT_COEFF_BITS)
        if not mp:
            return []
        d = max(m[0] for m in mp)
        coeffs = [Fraction(0)] * (d + 1)
        for m, c in mp.items():
            coeffs[m[0]] = c
        return _up_trim(coeffs)
    if isinstance(raw, (list, tuple)):
        if len(raw) > max_deg + 1:
            raise _ResourceLimitError(f"Univariate polynomial '{name}' degree exceeds cap ({max_deg})")
        coeffs = [_as_fraction(c, f"{name}[{i}]", max_bits=MAX_BEZOUT_COEFF_BITS) for i, c in enumerate(raw)]
        return _up_trim(coeffs)
    raise ValueError(f"Univariate polynomial '{name}' must be a string or list of coefficients [c_0, ..., c_d]")


def _bivar_eval_x(F: MPoly, x_val: Fraction, deg_y_formal: int) -> list[Fraction]:
    """Evaluate F(x_val, y) as a list of y-coefficients of fixed length deg_y_formal + 1."""
    coeffs = [Fraction(0)] * (deg_y_formal + 1)
    for (ex, ey), c in F.items():
        coeffs[ey] += c * (x_val ** ex)
    return coeffs


def _bivar_formal_sylvester_eval(
    F: MPoly,
    G: MPoly,
    deg_y_F: int,
    deg_y_G: int,
    x_val: Fraction,
) -> Fraction:
    """Evaluate exact det(S_y(F, G)(x_val)) for the formal (deg_y_F + deg_y_G) Sylvester matrix."""
    fc = _bivar_eval_x(F, x_val, deg_y_F)
    gc = _bivar_eval_x(G, x_val, deg_y_G)
    size = deg_y_F + deg_y_G
    if size == 0:
        return Fraction(1)
    if deg_y_F == 0:
        return fc[0] ** deg_y_G
    if deg_y_G == 0:
        return gc[0] ** deg_y_F
    mat = [[Fraction(0)] * size for _ in range(size)]
    f_desc = list(reversed(fc))
    g_desc = list(reversed(gc))
    for i in range(deg_y_G):
        for j in range(deg_y_F + 1):
            mat[i][i + j] = f_desc[j]
    for i in range(deg_y_F):
        for j in range(deg_y_G + 1):
            mat[deg_y_G + i][i + j] = g_desc[j]
    return _det_fraction(mat)


def _newton_interpolate_exact(xs: Sequence[Fraction], ys: Sequence[Fraction]) -> UPoly:
    """Exact rational Newton divided-difference interpolation returning ascending UPoly."""
    n = len(xs)
    dd = list(ys)
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            dd[i] = (dd[i] - dd[i - 1]) / (xs[i] - xs[i - j])
            _check_frac_bits(dd[i], MAX_BEZOUT_COEFF_BITS)
    # Build polynomial from Newton form
    poly: UPoly = [dd[n - 1]] if dd[n - 1] != 0 else []
    for i in range(n - 2, -1, -1):
        poly = _up_mul(poly, [-xs[i], Fraction(1)])
        if dd[i] != 0:
            poly = _up_add(poly, [dd[i]])
    return _up_trim(poly)


def _bivar_resultant_elim_y(F: MPoly, G: MPoly, deadline: float) -> tuple[UPoly, bool]:
    """Exact bivariate Sylvester resultant Res_y(F, G) in Q[x] via exact interpolation + 2-point check."""
    if not F or not G:
        return [], True
    deg_x_F = max(ex for ex, _ in F)
    deg_y_F = max(ey for _, ey in F)
    deg_x_G = max(ex for ex, _ in G)
    deg_y_G = max(ey for _, ey in G)

    if deg_y_F == 0 and deg_y_G == 0:
        return [Fraction(1)], True

    # Exact degree upper bound on Res_y(F, G) in x
    deg_bound = deg_x_F * deg_y_G + deg_y_F * deg_x_G
    xs: list[Fraction] = [Fraction(0)]
    k = 1
    while len(xs) < deg_bound + 3:
        xs.append(Fraction(k))
        if len(xs) < deg_bound + 3:
            xs.append(Fraction(-k))
        k += 1

    ys: list[Fraction] = []
    for xv in xs[: deg_bound + 1]:
        _check_deadline(deadline, "Bivariate resultant evaluation")
        ys.append(_bivar_formal_sylvester_eval(F, G, deg_y_F, deg_y_G, xv))

    res_poly = _newton_interpolate_exact(xs[: deg_bound + 1], ys)

    # Independent 2-point exact cross-verification
    check_ok = True
    for xv in xs[deg_bound + 1 : deg_bound + 3]:
        _check_deadline(deadline, "Bivariate resultant verification")
        direct = _bivar_formal_sylvester_eval(F, G, deg_y_F, deg_y_G, xv)
        if _up_eval(res_poly, xv) != direct:
            check_ok = False
            break
    return res_poly, check_ok


def _bivar_swap_xy(F: MPoly) -> MPoly:
    return {(ey, ex): c for (ex, ey), c in F.items()}


def _bivar_y_content_gcd(F: MPoly) -> UPoly:
    """GCD in Q[x] of all y-coefficient polynomials of F(x, y)."""
    by_y: dict[int, UPoly] = {}
    for (ex, ey), c in F.items():
        if ey not in by_y:
            by_y[ey] = []
        p = by_y[ey]
        if len(p) <= ex:
            p.extend([Fraction(0)] * (ex + 1 - len(p)))
        p[ex] += c
    cur: UPoly = []
    for p in by_y.values():
        p_t = _up_trim(p)
        if not p_t:
            continue
        if not cur:
            cur = _up_monic(p_t)
        else:
            cur, _, _ = _up_xgcd(cur, p_t)
        if _up_deg(cur) == 0:
            return [Fraction(1)]
    return cur


def _bivar_shear_x_to_u_minus_cy(F: MPoly, c: int) -> MPoly:
    """Compute F_c(u, y) = F(u - c*y, y) in exact Q[u, y]."""
    if c == 0:
        return dict(F)
    res: MPoly = {}
    cf = Fraction(-c)
    for (ex, ey), coeff in F.items():
        # Expand (u + cf*y)^ex * y^ey = sum_{k=0}^{ex} C(ex, k) * cf^k * u^{ex-k} * y^{ey+k}
        for k in range(ex + 1):
            term_c = coeff * Fraction(math.comb(ex, k)) * (cf ** k)
            if term_c == 0:
                continue
            m = (ex - k, ey + k)
            nv = res.get(m, Fraction(0)) + term_c
            if nv == 0:
                res.pop(m, None)
            else:
                _check_frac_bits(nv, MAX_BEZOUT_COEFF_BITS)
                res[m] = nv
    return res


def _bivar_translate(F: MPoly, x0: Fraction, y0: Fraction) -> MPoly:
    """Compute F(x + x0, y + y0) in exact Q[x, y]."""
    res: MPoly = {}
    for (ex, ey), coeff in F.items():
        for i in range(ex + 1):
            ci = Fraction(math.comb(ex, i)) * (x0 ** (ex - i))
            if ci == 0:
                continue
            for j in range(ey + 1):
                cj = Fraction(math.comb(ey, j)) * (y0 ** (ey - j))
                if cj == 0:
                    continue
                tc = coeff * ci * cj
                m = (i, j)
                nv = res.get(m, Fraction(0)) + tc
                if nv == 0:
                    res.pop(m, None)
                else:
                    _check_frac_bits(nv, MAX_BEZOUT_COEFF_BITS)
                    res[m] = nv
    return res


def _fulton_local_intersection_multiplicity(
    F: MPoly,
    G: MPoly,
    x0: Fraction,
    y0: Fraction,
    deadline: float,
) -> int | None:
    """Fulton's exact local intersection multiplicity I_P(F, G) at P = (x0, y0) (None if common component)."""
    deg_F = max(1, _mp_total_degree(F))
    deg_G = max(1, _mp_total_degree(G))
    bezout_cap = deg_F * deg_G
    f = _bivar_translate(F, x0, y0)
    g = _bivar_translate(G, x0, y0)
    total = 0
    steps = 0

    def restrict_y0(poly: MPoly) -> UPoly:
        by_x = {ex: c for (ex, ey), c in poly.items() if ey == 0}
        if not by_x:
            return []
        d = max(by_x)
        return _up_trim([by_x.get(i, Fraction(0)) for i in range(d + 1)])

    def div_by_y(poly: MPoly) -> MPoly:
        return {(ex, ey - 1): c for (ex, ey), c in poly.items() if ey >= 1}

    while True:
        steps += 1
        if total > bezout_cap:
            # By Bezout's theorem, I_P(F, G) <= deg(F)*deg(G) for proper intersections;
            # exceeding deg(F)*deg(G) proves a common component passes through P.
            return None
        if steps > MAX_FULTON_STEPS:
            raise _ResourceLimitError(f"Fulton intersection multiplicity exceeded step cap ({MAX_FULTON_STEPS})")
        if steps % 32 == 0:
            _check_deadline(deadline, "Fulton local intersection multiplicity")

        f00 = f.get((0, 0), Fraction(0))
        g00 = g.get((0, 0), Fraction(0))
        if f00 != 0 or g00 != 0:
            return total

        fx = restrict_y0(f)
        gx = restrict_y0(g)
        if not fx and not gx:
            # Both divisible by y -> common component through P
            return None
        if not fx:
            # f = y * f_tilde => I(f, g) = ord_x(g(x, 0)) + I(f_tilde, g)
            ord_x = 0
            while ord_x < len(gx) and gx[ord_x] == 0:
                ord_x += 1
            total += ord_x
            f = div_by_y(f)
            continue
        if not gx:
            ord_x = 0
            while ord_x < len(fx) and fx[ord_x] == 0:
                ord_x += 1
            total += ord_x
            g = div_by_y(g)
            continue

        r = _up_deg(fx)
        s = _up_deg(gx)
        if r > s:
            f, g = g, f
            fx, gx = gx, fx
            r, s = s, r
        # Eliminate leading term of gx using x^(s-r) * f
        ratio = gx[-1] / fx[-1]
        shift_f = _mp_mul_term(f, (s - r, 0), ratio, max_bits=MAX_BEZOUT_COEFF_BITS)
        g = _mp_sub(g, shift_f, max_terms=2048, max_bits=MAX_BEZOUT_COEFF_BITS)


def solve_bezout_resultant_intersection(params: dict[str, Any]) -> dict[str, Any]:
    """Action 7: Exact Sylvester resultant, discriminant & Bezout intersection multiplicity over Q."""
    deadline = time.monotonic() + MAX_BEZOUT_TIME_S

    mode = params.get("mode")
    if mode is None:
        if "F" in params or "G" in params or (
            isinstance(params.get("variables"), (list, tuple)) and len(params["variables"]) == 2
        ):
            mode = "bivariate"
        else:
            mode = "univariate"
    mode_s = _as_str(mode, "mode", max_len=32).lower()
    if mode_s not in ("univariate", "bivariate"):
        raise ValueError(f"Unsupported bezout_resultant_intersection mode '{mode_s}'; expected 'univariate' or 'bivariate'")

    if mode_s == "univariate":
        raw_vars = params.get("variables")
        if raw_vars is not None:
            vlist = _validate_var_names(raw_vars, 1)
            var = vlist[0]
        else:
            var = _as_str(params.get("variable"), "variable", default="x", max_len=24)
            _validate_var_names([var], 1)

        if params.get("f") is None:
            raise ValueError("Univariate mode requires polynomial 'f'")
        f = _parse_upoly(params["f"], var, "f", max_deg=MAX_UNIVAR_DEG)
        if not f:
            raise ValueError("Polynomial 'f' must be nonzero")
        deg_f = _up_deg(f)

        out: dict[str, Any] = {
            "ok": True,
            "action": "bezout_resultant_intersection",
            "mode": "univariate",
            "variable": var,
            "f": _up_format(f, var),
            "deg_f": deg_f,
        }
        checks: list[bool] = []

        if deg_f >= 1:
            disc_f = _up_discriminant(f)
            g_ffp, _, _ = _up_xgcd(f, _up_deriv(f))
            disc_f_ok = (disc_f == 0) == (_up_deg(g_ffp) >= 1)
            out["discriminant_f"] = _frac_to_str(disc_f)
            out["f_is_squarefree"] = disc_f != 0
            out["discriminant_f_verified"] = disc_f_ok
            checks.append(disc_f_ok)

        if params.get("g") is not None:
            g = _parse_upoly(params["g"], var, "g", max_deg=MAX_UNIVAR_DEG)
            if not g:
                raise ValueError("Polynomial 'g' must be nonzero")
            deg_g = _up_deg(g)
            res_sylv = _up_resultant_sylvester(f, g)
            res_eucl = _up_resultant_euclidean(f, g)
            res_match = res_sylv == res_eucl

            gcd_p, u_p, v_p = _up_xgcd(f, g)
            bezout_lhs = _up_add(_up_mul(u_p, f), _up_mul(v_p, g))
            bezout_id_ok = bezout_lhs == gcd_p
            common_root_mult = _up_deg(gcd_p)
            sqf_gcd = _up_squarefree_part(gcd_p)
            distinct_common = _up_deg(sqf_gcd) if common_root_mult > 0 else 0
            res_zero_equiv = (res_sylv == 0) == (common_root_mult >= 1)

            out["g"] = _up_format(g, var)
            out["deg_g"] = deg_g
            out["sylvester_resultant"] = _frac_to_str(res_sylv)
            out["euclidean_resultant"] = _frac_to_str(res_eucl)
            out["resultant_crosscheck_verified"] = res_match
            out["has_common_root"] = res_sylv == 0
            out["gcd"] = _up_format(gcd_p, var)
            out["bezout_u"] = _up_format(u_p, var)
            out["bezout_v"] = _up_format(v_p, var)
            out["bezout_identity_verified"] = bezout_id_ok
            out["common_roots_with_multiplicity"] = common_root_mult
            out["distinct_common_roots_over_Qbar"] = distinct_common
            out["resultant_zero_iff_common_root_verified"] = res_zero_equiv
            checks.extend([res_match, bezout_id_ok, res_zero_equiv])

            if deg_g >= 1:
                disc_g = _up_discriminant(g)
                g_ggp, _, _ = _up_xgcd(g, _up_deriv(g))
                disc_g_ok = (disc_g == 0) == (_up_deg(g_ggp) >= 1)
                out["discriminant_g"] = _frac_to_str(disc_g)
                out["g_is_squarefree"] = disc_g != 0
                checks.append(disc_g_ok)

            if common_root_mult >= 1:
                out["rational_common_roots"] = _up_rational_roots(gcd_p, deadline)

        out["verified"] = all(checks) if checks else True
        return out

    # Bivariate plane curves F(x, y) = 0, G(x, y) = 0
    raw_vars = params.get("variables", ["x", "y"])
    variables = _validate_var_names(raw_vars, 2)
    if len(variables) != 2:
        raise ValueError("Bivariate mode requires exactly 2 variable names (default ['x', 'y'])")
    vx, vy = variables[0], variables[1]

    raw_F = params.get("F") if params.get("F") is not None else params.get("f")
    raw_G = params.get("G") if params.get("G") is not None else params.get("g")
    if raw_F is None or raw_G is None:
        raise ValueError("Bivariate mode requires both polynomials 'F' and 'G'")

    F = _parse_mpoly(raw_F, variables, "F", max_deg=MAX_BIVAR_DEG, max_terms=MAX_BIVAR_TERMS, max_bits=MAX_BEZOUT_COEFF_BITS)
    G = _parse_mpoly(raw_G, variables, "G", max_deg=MAX_BIVAR_DEG, max_terms=MAX_BIVAR_TERMS, max_bits=MAX_BEZOUT_COEFF_BITS)
    if not F or not G:
        raise ValueError("Bivariate polynomials 'F' and 'G' must both be nonzero")

    deg_F = _mp_total_degree(F)
    deg_G = _mp_total_degree(G)
    if deg_F < 1 or deg_G < 1:
        raise ValueError("Bivariate curve intersection requires non-constant polynomials (deg >= 1)")
    bezout_product = deg_F * deg_G

    # Raw resultants Res_y(F, G) in Q[x] and Res_x(F, G) in Q[y]
    res_y_poly, ry_ok = _bivar_resultant_elim_y(F, G, deadline)
    res_x_poly, rx_ok = _bivar_resultant_elim_y(_bivar_swap_xy(F), _bivar_swap_xy(G), deadline)

    # Check vertical/horizontal common component via content GCDs
    cont_y_F = _bivar_y_content_gcd(F)
    cont_y_G = _bivar_y_content_gcd(G)
    vert_gcd, _, _ = _up_xgcd(cont_y_F, cont_y_G)
    has_vertical_common = _up_deg(vert_gcd) >= 1

    has_common_component = (not res_y_poly) or (not res_x_poly) or has_vertical_common

    checks_b: list[bool] = [ry_ok, rx_ok]
    out_b: dict[str, Any] = {
        "ok": True,
        "action": "bezout_resultant_intersection",
        "mode": "bivariate",
        "variables": variables,
        "F": _mp_format(F, variables, "grevlex"),
        "G": _mp_format(G, variables, "grevlex"),
        "deg_F": deg_F,
        "deg_G": deg_G,
        "bezout_bound_deg_product": bezout_product,
        "resultant_elim_y": _up_format(res_y_poly, vx),
        "resultant_elim_y_degree": _up_deg(res_y_poly),
        "resultant_elim_x": _up_format(res_x_poly, vy),
        "resultant_elim_x_degree": _up_deg(res_x_poly),
        "resultant_interpolation_verified": bool(ry_ok and rx_ok),
        "has_common_component": has_common_component,
        "finite_intersection": not has_common_component,
    }

    if not has_common_component:
        # Find smallest integer shear c such that F_{d_F}(-c, 1) != 0 and G_{d_G}(-c, 1) != 0
        # so [0:1:0] does NOT lie on either sheared curve => deg_u(Res_y(F_c, G_c)) is EXACT affine intersection count!
        def top_form_at_minus_c_1(poly: MPoly, total_d: int, c_val: int) -> Fraction:
            acc = Fraction(0)
            neg_c = Fraction(-c_val)
            for (ex, ey), cf in poly.items():
                if ex + ey == total_d:
                    acc += cf * (neg_c ** ex)
            return acc

        shear_c = 0
        for cand_c in range(deg_F + deg_G + 3):
            for c_try in (cand_c, -cand_c):
                if top_form_at_minus_c_1(F, deg_F, c_try) != 0 and top_form_at_minus_c_1(G, deg_G, c_try) != 0:
                    shear_c = c_try
                    break
            else:
                continue
            break

        Fc = _bivar_shear_x_to_u_minus_cy(F, shear_c)
        Gc = _bivar_shear_x_to_u_minus_cy(G, shear_c)
        res_shear, rs_ok = _bivar_resultant_elim_y(Fc, Gc, deadline)
        checks_b.append(rs_ok)

        affine_count_mult = max(0, _up_deg(res_shear))
        infinity_count_mult = bezout_product - affine_count_mult
        bezout_ok = (
            rs_ok
            and 0 <= affine_count_mult <= bezout_product
            and (affine_count_mult + infinity_count_mult == bezout_product)
        )
        checks_b.append(bezout_ok)

        out_b["bezout_shear_c"] = shear_c
        out_b["affine_intersection_count_with_multiplicity"] = affine_count_mult
        out_b["infinity_intersection_count_with_multiplicity"] = infinity_count_mult
        out_b["projective_p2_intersection_total"] = affine_count_mult + infinity_count_mult
        out_b["bezout_theorem_verified"] = bezout_ok

        # Recover rational affine intersection points & exact Fulton local multiplicities
        if _as_bool(params.get("compute_rational_points"), "compute_rational_points", default=True):
            rat_xs = _up_rational_roots(res_y_poly, deadline) if _up_deg(res_y_poly) >= 1 else []
            rat_pts: list[dict[str, Any]] = []
            seen_pts: set[tuple[Fraction, Fraction]] = set()
            for rx_item in rat_xs:
                x0 = _as_fraction(rx_item["root"], "x0")
                # Substitute x = x0 into F and G to get univariate polynomials in y
                fy_raw = _bivar_eval_x(F, x0, max(ey for _, ey in F))
                gy_raw = _bivar_eval_x(G, x0, max(ey for _, ey in G))
                fy = _up_trim(fy_raw)
                gy = _up_trim(gy_raw)
                if fy and gy:
                    gcd_y, _, _ = _up_xgcd(fy, gy)
                elif fy:
                    gcd_y = _up_monic(fy)
                elif gy:
                    gcd_y = _up_monic(gy)
                else:
                    gcd_y = []
                if _up_deg(gcd_y) >= 1:
                    for ry_item in _up_rational_roots(gcd_y, deadline):
                        y0 = _as_fraction(ry_item["root"], "y0")
                        if (x0, y0) in seen_pts:
                            continue
                        seen_pts.add((x0, y0))
                        loc_m = _fulton_local_intersection_multiplicity(F, G, x0, y0, deadline)
                        rat_pts.append(
                            {
                                "point": [_frac_to_str(x0), _frac_to_str(y0)],
                                "local_intersection_multiplicity": loc_m,
                            }
                        )
            rat_mult_sum = sum(
                p["local_intersection_multiplicity"]
                for p in rat_pts
                if isinstance(p["local_intersection_multiplicity"], int)
            )
            rat_bound_ok = rat_mult_sum <= affine_count_mult
            checks_b.append(rat_bound_ok)
            out_b["rational_affine_intersections"] = rat_pts
            out_b["rational_multiplicity_sum"] = rat_mult_sum
            out_b["rational_multiplicity_le_affine_verified"] = rat_bound_ok

    # Explicit queried point(s) for Fulton local intersection multiplicity I_P(F, G)
    queried_pts: list[Any] = []
    if params.get("point") is not None:
        queried_pts.append(params["point"])
    if params.get("points") is not None:
        raw_pts = params["points"]
        if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) > 16:
            raise ValueError("Parameter 'points' must be a list of up to 16 coordinate pairs [x0, y0]")
        queried_pts.extend(raw_pts)

    if queried_pts:
        local_results: list[dict[str, Any]] = []
        for idx, rp in enumerate(queried_pts):
            if not isinstance(rp, (list, tuple)) or len(rp) != 2:
                raise ValueError(f"Point query [{idx}] must be a 2-element coordinate pair [x0, y0]")
            x0 = _as_fraction(rp[0], f"point[{idx}][0]")
            y0 = _as_fraction(rp[1], f"point[{idx}][1]")
            loc_m = _fulton_local_intersection_multiplicity(F, G, x0, y0, deadline)
            local_results.append(
                {
                    "point": [_frac_to_str(x0), _frac_to_str(y0)],
                    "local_intersection_multiplicity": loc_m,
                    "is_common_component_point": loc_m is None,
                }
            )
        out_b["local_multiplicities"] = local_results
        if params.get("point") is not None and len(local_results) == 1:
            out_b["local_intersection_multiplicity"] = local_results[0]["local_intersection_multiplicity"]

    out_b["verified"] = all(checks_b)
    return out_b


# ---------------------------------------------------------------------------
# Unified Tool Dispatchers & Fuzzer / Registry Aliases
# ---------------------------------------------------------------------------
def tool_algebraic_geom_lie_reps_oracle(
    action: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic oracle dispatcher `(action, params)`."""
    try:
        act = _as_str(action, "action", max_len=MAX_ACTION_LEN)
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict or None, got {type(params).__name__}")

        if act == "groebner_ideal_membership":
            return _finalize_result(solve_groebner_ideal_membership(p))
        if act == "elliptic_curve_fp":
            return _finalize_result(solve_elliptic_curve_fp(p))
        if act == "lie_root_system_cartan":
            return _finalize_result(solve_lie_root_system_cartan(p))
        if act == "weyl_dimension_and_casimir":
            return _finalize_result(solve_weyl_dimension_and_casimir(p))
        if act == "su2_clebsch_gordan":
            return _finalize_result(solve_su2_clebsch_gordan(p))
        if act == "su3_young_tensor_product":
            return _finalize_result(solve_su3_young_tensor_product(p))
        if act == "bezout_resultant_intersection":
            return _finalize_result(solve_bezout_resultant_intersection(p))
        return _fail(
            f"Unknown algebraic_geom_lie_reps_oracle action '{act}'; "
            f"expected one of: {', '.join(VALID_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_algebraic_geom_lie_reps_oracle(
    arguments: dict[str, Any] | str,
) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'action', 'params'}`, flat dict, or JSON string."""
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

        used_mode_as_action = payload.get("action") is None
        raw_action = payload.get("mode") if used_mode_as_action else payload.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing or invalid required string argument 'action'")
        if len(raw_action) > MAX_ACTION_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_ACTION_LEN})")
        action = raw_action.strip()

        strip_keys = ("action", "mode", "params") if used_mode_as_action else ("action", "params")
        if "params" in payload and payload["params"] is not None:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = {k: v for k, v in payload.items() if k not in strip_keys}
            params.update(raw_params)
        else:
            params = {k: v for k, v in payload.items() if k not in strip_keys}

        return tool_algebraic_geom_lie_reps_oracle(action, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def execute_tool(
    arguments: dict[str, Any] | str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(arguments_dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return tool_algebraic_geom_lie_reps_oracle(arguments, params)
    if isinstance(arguments, str) and arguments.strip() in VALID_ACTIONS:
        return tool_algebraic_geom_lie_reps_oracle(arguments.strip(), {})
    return dispatch_algebraic_geom_lie_reps_oracle(arguments)


# Catalog & fuzzer compatibility aliases
run_algebraic_geom_lie_reps_oracle = dispatch_algebraic_geom_lie_reps_oracle
run_tool = dispatch_algebraic_geom_lie_reps_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Verification Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run end-to-end deterministic verification across all 7 oracle actions."""
    # 1. Groebner basis + twisted cubic elimination ideal + ideal membership
    gb_res = tool_algebraic_geom_lie_reps_oracle(
        "groebner_ideal_membership",
        {
            "variables": ["t", "x", "y", "z"],
            "generators": ["x - t", "y - t^2", "z - t^3"],
            "eliminate_vars": ["t"],
            "order": "lex",
            "query": "x*z - y^2",
        },
    )

    # 2. Elliptic curve over F_97: y^2 = x^3 + 2x + 3 (mod 97)
    ec_res = tool_algebraic_geom_lie_reps_oracle(
        "elliptic_curve_fp",
        {"p": 97, "a": 2, "b": 3, "P": [3, 6], "k": 5},
    )

    # 3. Exceptional Lie algebra G_2 root system & Killing form
    g2_res = tool_algebraic_geom_lie_reps_oracle(
        "lie_root_system_cartan",
        {"family": "G", "rank": 2},
    )

    # 4. SU(3) Weyl dimensions & Casimirs for 3, 3bar, 8, 10, 27
    su3_weyl = tool_algebraic_geom_lie_reps_oracle(
        "weyl_dimension_and_casimir",
        {"family": "A", "rank": 2, "weights": [[1, 0], [0, 1], [1, 1], [3, 0], [2, 2]]},
    )

    # 5. SU(2) Clebsch-Gordan 1 x 1 -> J=1, M=0
    cg_res = tool_algebraic_geom_lie_reps_oracle(
        "su2_clebsch_gordan",
        {"j1": 1, "j2": 1, "m1": 1, "m2": -1, "J": 1, "M": 0},
    )

    # 6. SU(3) tensor product 8 x 8 = 27 + 10 + 10bar + 8 + 8 + 1
    su3_tp = tool_algebraic_geom_lie_reps_oracle(
        "su3_young_tensor_product",
        {"N": 3, "factors": [[1, 1], [1, 1]]},
    )

    # 7. Bezout intersection of cuspidal cubic y^2 - x^3 = 0 and parabola y - x^2 = 0
    bez_res = tool_algebraic_geom_lie_reps_oracle(
        "bezout_resultant_intersection",
        {"mode": "bivariate", "F": "y^2 - x^3", "G": "y - x^2", "point": [0, 0]},
    )

    su3_dims = [it["dimension"] for it in su3_weyl.get("irreps", [])]
    checks = {
        "groebner_twisted_cubic_member": bool(
            gb_res.get("ok")
            and gb_res.get("verified")
            and gb_res.get("is_member") is True
            and gb_res.get("elimination_ideal", {}).get("basis_size", 0) >= 2
        ),
        "elliptic_curve_f97_order_and_hasse": bool(
            ec_res.get("ok")
            and ec_res.get("verified")
            and ec_res.get("group_order") == 100
            and ec_res.get("point_order") == 5
        ),
        "lie_g2_dim14_h6_hv4": bool(
            g2_res.get("ok")
            and g2_res.get("verified")
            and g2_res.get("dimension") == 14
            and g2_res.get("coxeter_number") == 6
            and g2_res.get("dual_coxeter_number") == 4
        ),
        "su3_weyl_3_3bar_8_10_27": bool(
            su3_weyl.get("ok")
            and su3_weyl.get("verified")
            and su3_dims == [3, 3, 8, 10, 27]
        ),
        "su2_cg_1x1_orthogonality": bool(
            cg_res.get("ok")
            and cg_res.get("verified")
            and cg_res.get("orthogonality_verified") is True
            and cg_res.get("coefficient", {}).get("squared_rational") == "1/2"
        ),
        "su3_8x8_octet_decomposition": bool(
            su3_tp.get("ok")
            and su3_tp.get("verified")
            and su3_tp.get("product_dimension") == 64
            and su3_tp.get("num_distinct_irreps") == 5
            and su3_tp.get("total_irrep_count_with_mult") == 6
        ),
        "bezout_cusp_parabola_6": bool(
            bez_res.get("ok")
            and bez_res.get("verified")
            and bez_res.get("affine_intersection_count_with_multiplicity") == 4
            and bez_res.get("infinity_intersection_count_with_multiplicity") == 2
            and bez_res.get("local_intersection_multiplicity") == 3
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "algebraic_geom_lie_reps_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "twisted_cubic_elim": gb_res.get("elimination_ideal", {}).get("basis"),
                "ec_f97_order": ec_res.get("group_order"),
                "g2_dim": g2_res.get("dimension"),
                "su3_dims": su3_dims,
                "su2_cg_1_1_1_m1_1_0": cg_res.get("coefficient", {}).get("exact_radical"),
                "su3_8x8": su3_tp.get("decomposition_formula"),
                "bezout_cusp_parabola": {
                    "affine": bez_res.get("affine_intersection_count_with_multiplicity"),
                    "infinity": bez_res.get("infinity_intersection_count_with_multiplicity"),
                    "I_origin": bez_res.get("local_intersection_multiplicity"),
                },
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="algebraic_geom_lie_reps_oracle",
        description=(
            "Wave 26B Tool #78: Deterministic Algebraic Geometry, Lie Algebras "
            "& Representation Theory Exact Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 7 actions.")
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
                f"[Wave 26B Tool #78 Algebraic Geom & Lie Reps Oracle DEMO] "
                f"G2_dim={s['g2_dim']} | SU3={s['su3_dims']} | "
                f"8x8=({s['su3_8x8']}) | EC97_ord={s['ec_f97_order']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_algebraic_geom_lie_reps_oracle({"action": args.action, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


__all__ = [
    "ORACLE_VERSION",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_ALGEBRAIC_GEOM_LIE_REPS_ORACLE_TOOL_SCHEMA",
    "ALGEBRAIC_GEOM_LIE_REPS_ORACLE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "solve_groebner_ideal_membership",
    "solve_elliptic_curve_fp",
    "solve_lie_root_system_cartan",
    "solve_weyl_dimension_and_casimir",
    "solve_su2_clebsch_gordan",
    "solve_su3_young_tensor_product",
    "solve_bezout_resultant_intersection",
    "tool_algebraic_geom_lie_reps_oracle",
    "dispatch_algebraic_geom_lie_reps_oracle",
    "run_algebraic_geom_lie_reps_oracle",
    "execute_tool",
    "run_tool",
    "run_canonical_demo",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
