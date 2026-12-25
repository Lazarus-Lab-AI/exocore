#!/usr/bin/env python3
"""Wave-49D — Tool #138 / Super-Engine #92: Herbie Floating-Point ULP Error-Bound,
Catastrophic Cancellation Analyzer & Algebraically Verified Rewriter Oracle.

Pure Python Stdlib (`decimal.Decimal`, `fractions.Fraction`, `math`, `struct`) + NumPy ONLY
(ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network I/O,
strict finite JSON `allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Deterministic Subsystems (5 Deep Actions):
  1. `ieee754_ulp_and_cancellation_audit`:
     - Safe pure-Python recursive-descent math expression parser and evaluator
       supporting `+`, `-`, `*`, `/`, `**`, `sqrt`, `exp`, `log`, `sin`, `cos`,
       `tan`, `expm1`, `log1p`, `hypot`, `abs`, `pow`, `max`, `min` (plus `pi`, `e`).
     - Evaluates every AST node in BOTH IEEE-754 `float64` AND 80-digit `Decimal`
       ground truth (computed with >= 104 internal guard digits via Chudnovsky pi,
       exact high-precision trig range reduction, and cancellation-free Taylor
       series for `expm1`/`log1p`).
     - Computes exact IEEE-754 bit-integer ULP distance via `struct.pack('>d', ...)`
       ordered bijection, Herbie bits-of-error `log2(ULPs + 1)`, exact cancellation
       condition number `kappa_add = (|a| + |b|) / |a + b|`, local per-node error,
       and pinpoints the exact subexpression losing precision.

  2. `herbie_algebraic_rewrite_and_verify`:
     - Deterministic Herbie-style AST rewrite engine with exact rational monomial
       simplification covering:
         * Conjugate rationalization (`sqrt(A) - sqrt(B)`, `sqrt(A) - B`, `B - sqrt(A)`)
         * Half-angle identity (`1 - cos(A) -> 2 * sin(A / 2) ** 2`)
         * `expm1` rewrites (`exp(A) - 1 -> expm1(A)`, `exp(A) - exp(B) -> exp(B) * expm1(A - B)`)
         * `log1p` rewrites (`log(1 + A) -> log1p(A)`, `log(A + B) - log(A) -> log1p(B / A)`)
         * Citardauq stable quadratic roots (`(-b +- sqrt(b**2 - 4*a*c)) / (2*a)`)
         * Overflow/underflow-immune LogSumExp (`log(exp(a) + exp(b)) -> max(a, b) + log1p(exp(-abs(a - b)))`)
         * Overflow/underflow-immune Euclidean norm (`sqrt(x**2 + y**2) -> hypot(x, y)`)
         * Difference-of-squares, rational fraction combining, trig sum-to-product
         * Kahan-Babuska-Neumaier compensated summation rewrite certification
     - Proves `> 10^6x` relative error reduction (often `> 10^15x` to `< 1 ULP`)
       with an independent 80-digit `Decimal` algebraic equivalence certificate.

  3. `interval_and_affine_rounding_bound`:
     - Sound IEEE-754 outward-rounded interval arithmetic (`math.nextafter` outward
       directed rounding, exact trig critical-point inclusion) AND Chebyshev
       affine-form (`x_0 + sum x_i eps_i`) forward range & floating-point roundoff
       error propagation over continuous input boxes `[a, b]`.
     - Eliminates interval dependency blowup (e.g., `x - x`, `x * (1 - x)`) and
       certifies worst-case absolute and ULP roundoff bounds cross-checked against
       deterministic box samples in 80-digit `Decimal`.

  4. `compensated_summation_and_dot_oracle`:
     - Exact Knuth `TwoSum`, Dekker `FastTwoSum`, and Dekker-Veltkamp `TwoProd`
       error-free transformations (EFTs) verified as exact `Fraction` identities.
     - Compares naive float64 sum/dot against Kahan, Neumaier, and Ogita-Rump-Oishi
       `Sum2` / `SumK` / `Dot2` / `DotK` against exact `Fraction` ground truth on
       ill-conditioned arrays (`cond >= 1e14`), certifying `>= 12` digits recovered.

  5. `subnormal_overflow_and_conditioning_diagnosis`:
     - Exact IEEE-754 binary64 bit-field decomposition `(sign, exponent, mantissa,
       is_subnormal, effective_precision_bits, ulp_spacing, exact_dyadic)`.
     - Exact 80-digit Wilkinson polynomial root conditioning sensitivity audit
       (including W_20(x) = prod_{k=1}^{20}(x - k)) and matrix SVD / Skeel
       conditioning audit with bit-exact power-of-2 Ruiz equilibration and EFT
       iterative-refinement diagnosis.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "floating_point_herbie_error_bound_and_rewriter_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-49D"
TOOL_NUMBER = 138
ENGINE_NUMBER = 92
SUPER_ENGINE_NUMBER = 92
ENGINE_ID = "super_engine_92"
SCHEMA_VERSION = "exocore.floating_point_herbie.v1"
RECEIPT_SCHEMA_VERSION = "exocore.floating_point_herbie_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "floating_point_herbie_cert.json"
DEFAULT_SEED = 20264992

VALID_ACTIONS: tuple[str, ...] = (
    "ieee754_ulp_and_cancellation_audit",
    "herbie_algebraic_rewrite_and_verify",
    "interval_and_affine_rounding_bound",
    "compensated_summation_and_dot_oracle",
    "subnormal_overflow_and_conditioning_diagnosis",
    "certify_floating_point_herbie_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed caps preventing OOM, hangs, and ReDoS / recursion bombs
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 20_000
MAX_STRING_LEN = 16_384
MAX_INT_BITS = 1024

MAX_EXPR_LEN = 1024
MAX_AST_DEPTH = 28
MAX_AST_NODES = 192
MAX_SAMPLES = 256
MAX_VARS = 16
MAX_REWRITE_CANDIDATES = 48
MAX_VECTOR_LEN = 4096
MAX_MATRIX_DIM = 32
MAX_POLY_DEGREE = 24
MAX_DIAG_VALUES = 256
DEFAULT_DEC_PREC = 80
MIN_DEC_PREC = 50
MAX_DEC_PREC = 120
DEC_GUARD_DIGITS = 28

# IEEE-754 binary64 constants
DBL_MAX = 1.7976931348623157e308
DBL_MIN_NORMAL = 2.2250738585072014e-308
DBL_MIN_SUBNORMAL = 5e-324  # 2^-1074
DBL_EPS = 2.220446049250313e-16  # 2^-52
DBL_HALF_EPS = 1.1102230246251565e-16  # 2^-53 (unit roundoff u)
DBL_OVERFLOW_MIDPOINT_DEC = Decimal("1.7976931348623158079372897140530341507993413271003782693617377898e+308")
VELTKAMP_SPLIT_FACTOR = 134217729.0  # 2^27 + 1
VELTKAMP_LARGE_THRESH = math.ldexp(1.0, 995)
VELTKAMP_SCALE_DOWN = math.ldexp(1.0, -28)
VELTKAMP_SCALE_UP = math.ldexp(1.0, 28)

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


class FloatingPointHerbieError(ValueError):
    """Fail-closed validation, domain, or mathematical error for Tool #138."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Validate that a contract mapping matches Owner-Sovereign invariants."""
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
# Strict Input Sanitization, Finite JSON & Canonical SHA-256 Helpers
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
    """Iterative fail-closed validator for depth, node count, strings, and finite numbers."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise FloatingPointHerbieError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise FloatingPointHerbieError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if cur.bit_length() > MAX_INT_BITS:
                raise FloatingPointHerbieError(f"Integer magnitude exceeds {MAX_INT_BITS}-bit bound.")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise FloatingPointHerbieError("Non-finite float (NaN or Inf) is forbidden.")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise FloatingPointHerbieError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise FloatingPointHerbieError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise FloatingPointHerbieError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise FloatingPointHerbieError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise FloatingPointHerbieError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise FloatingPointHerbieError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise FloatingPointHerbieError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise FloatingPointHerbieError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise FloatingPointHerbieError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise FloatingPointHerbieError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise FloatingPointHerbieError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise FloatingPointHerbieError(f"Parameter '{name}' must be a finite number (not bool), got {type(val).__name__}.")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise FloatingPointHerbieError(f"Parameter '{name}' overflows binary64.") from exc
    if not math.isfinite(fval):
        raise FloatingPointHerbieError(f"Parameter '{name}' must be finite.")
    return fval


def _parse_finite_float_or_str(val: Any, name: str) -> tuple[float, Decimal]:
    """Parse finite number or numeric string into (float64, exact_input_decimal)."""
    if isinstance(val, bool):
        raise FloatingPointHerbieError(f"Parameter '{name}' cannot be boolean.")
    if isinstance(val, int):
        try:
            fval = float(val)
        except OverflowError as exc:
            raise FloatingPointHerbieError(f"Integer '{name}' overflows binary64.") from exc
        if not math.isfinite(fval):
            raise FloatingPointHerbieError(f"Parameter '{name}' must be finite.")
        return fval, Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise FloatingPointHerbieError(f"Parameter '{name}' must be finite.")
        return val, Decimal.from_float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 128:
            raise FloatingPointHerbieError(f"Invalid numeric string in '{name}'.")
        low = s.lower()
        if any(tok in low for tok in ("nan", "inf", "_", " ", "\t", "\n")):
            raise FloatingPointHerbieError(f"Non-finite or malformed numeric string in '{name}': {s!r}.")
        try:
            dec = Decimal(s)
        except InvalidOperation as exc:
            raise FloatingPointHerbieError(f"Cannot parse decimal '{name}'={s!r}.") from exc
        if not dec.is_finite():
            raise FloatingPointHerbieError(f"Non-finite decimal in '{name}'.")
        fval = _decimal_to_nearest_float64(dec)
        if not math.isfinite(fval):
            raise FloatingPointHerbieError(f"Numeric string '{name}'={s!r} overflows binary64.")
        return fval, dec
    raise FloatingPointHerbieError(f"Unsupported numeric type for '{name}': {type(val).__name__}.")


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise FloatingPointHerbieError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise FloatingPointHerbieError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise FloatingPointHerbieError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise FloatingPointHerbieError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise FloatingPointHerbieError("Output receipt path must end with '.json'.")
    return resolved


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively verify every float is finite and convert NumPy/Decimal/Fraction cleanly."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Fraction):
        return str(obj.numerator) if obj.denominator == 1 else f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise FloatingPointHerbieError(f"Non-finite Decimal detected: {obj!r}")
        return str(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise FloatingPointHerbieError(f"Internal non-finite float detected: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item) for item in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise FloatingPointHerbieError(f"Non-JSON-serializable type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, sort_keys=True, indent=indent)


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj, indent=None).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact IEEE-754 Binary64 Bit-Level Bijection & ULP Arithmetic
# ---------------------------------------------------------------------------


def float64_to_bits(x: float) -> int:
    """Return exact 64-bit unsigned IEEE-754 binary64 pattern via `struct.pack('>d', ...)`."""
    return int(struct.unpack(">Q", struct.pack(">d", float(x)))[0])


def bits_to_float64(bits: int) -> float:
    """Reconstruct IEEE-754 binary64 float from exact 64-bit unsigned integer."""
    return float(struct.unpack(">d", struct.pack(">Q", int(bits) & 0xFFFFFFFFFFFFFFFF))[0])


def float64_to_ordered_int(x: float) -> int:
    """Exact order-preserving bijection from finite IEEE-754 binary64 to signed integer.

    Maps +0.0 and -0.0 both to 0, +5e-324 to +1, -5e-324 to -1, preserving unit steps
    across every subnormal, normal, and exponent boundary.
    """
    f = float(x)
    if not math.isfinite(f):
        raise FloatingPointHerbieError("float64_to_ordered_int requires a finite float.")
    u = float64_to_bits(f)
    mag = u & 0x7FFFFFFFFFFFFFFF
    if u >> 63:
        return -mag
    return mag


def exact_ulp_distance(a: float, b: float) -> int:
    """Exact IEEE-754 binary64 bit-integer ULP distance between two finite floats."""
    return abs(float64_to_ordered_int(a) - float64_to_ordered_int(b))


def decompose_ieee754_binary64(x_or_bits: float | int, *, is_raw_bits: bool = False) -> dict[str, Any]:
    """Complete IEEE-754 binary64 bit-field decomposition with exact dyadic representation."""
    if is_raw_bits:
        bits = int(x_or_bits) & 0xFFFFFFFFFFFFFFFF
        fval = bits_to_float64(bits)
    else:
        fval = float(x_or_bits)
        bits = float64_to_bits(fval)

    sign = (bits >> 63) & 1
    raw_exp = (bits >> 52) & 0x7FF
    mant = bits & 0xFFFFFFFFFFFFF
    bits_hex = f"0x{bits:016x}"
    bits_bin = f"{sign}|{raw_exp:011b}|{mant:052b}"

    is_nan = raw_exp == 0x7FF and mant != 0
    is_inf = raw_exp == 0x7FF and mant == 0
    is_zero = raw_exp == 0 and mant == 0
    is_subnormal = raw_exp == 0 and mant != 0
    is_normal = 1 <= raw_exp <= 2046

    unbiased_exp: int | None
    eff_prec_bits: int
    ulp_spacing: float | None
    exact_dyadic: str
    classification: str
    is_near_overflow = False
    is_near_underflow = False
    recommendations: list[str] = []

    if is_nan:
        classification = "quiet_nan" if (mant >> 51) & 1 else "signaling_nan"
        unbiased_exp = None
        eff_prec_bits = 0
        ulp_spacing = None
        exact_dyadic = "NaN"
        recommendations.append("Guard invalid domain operation (0/0, inf-inf, sqrt(<0), log(<0)) before execution.")
    elif is_inf:
        classification = "neg_infinity" if sign else "pos_infinity"
        unbiased_exp = None
        eff_prec_bits = 0
        ulp_spacing = None
        exact_dyadic = "-Infinity" if sign else "+Infinity"
        recommendations.append("Apply log-domain (LogSumExp) or power-of-2 scaling (ldexp/hypot) to prevent overflow.")
    elif is_zero:
        classification = "neg_zero" if sign else "pos_zero"
        unbiased_exp = None
        eff_prec_bits = 53
        ulp_spacing = DBL_MIN_SUBNORMAL
        exact_dyadic = "-0" if sign else "0"
        if sign:
            recommendations.append("Signed negative zero (-0.0) detected; beware branch cuts in atan2/log/copysign.")
    elif is_subnormal:
        classification = "subnormal"
        unbiased_exp = -1022
        eff_prec_bits = int(mant.bit_length())
        ulp_spacing = DBL_MIN_SUBNORMAL
        s_pref = "-" if sign else ""
        exact_dyadic = f"{s_pref}{mant} * 2^-1074"
        is_near_underflow = True
        bits_lost_gradual = 53 - eff_prec_bits
        scale_exp = 1022 - (eff_prec_bits - 1)
        recommendations.append(
            f"Subnormal gradual underflow: only {eff_prec_bits}/53 significand bits remain ({bits_lost_gradual} bits lost). "
            f"Apply bit-exact power-of-2 scaling math.ldexp(x, +{scale_exp}) before squaring/division."
        )
    else:
        classification = "normal"
        unbiased_exp = raw_exp - 1023
        eff_prec_bits = 53
        ulp_spacing = float(math.ldexp(1.0, max(unbiased_exp - 52, -1074)))
        full_sig = (1 << 52) | mant
        exp2 = unbiased_exp - 52
        s_pref = "-" if sign else ""
        exact_dyadic = f"{s_pref}{full_sig} * 2^{exp2}"
        if unbiased_exp >= 510:
            is_near_overflow = True
            shift = -(unbiased_exp // 2 + 1)
            recommendations.append(
                f"Large exponent (2^{unbiased_exp}): squaring or product will overflow (> 2^1024). "
                f"Use hypot(), LogSumExp max-shift, or bit-exact power-of-2 prescaling math.ldexp(x, {shift})."
            )
        elif unbiased_exp <= -510:
            is_near_underflow = True
            shift = (-unbiased_exp) // 2 + 1
            recommendations.append(
                f"Tiny exponent (2^{unbiased_exp}): squaring will underflow into subnormal/zero (< 2^-1022). "
                f"Use hypot() or bit-exact power-of-2 prescaling math.ldexp(x, +{shift})."
            )
        else:
            recommendations.append("Well-scaled normal binary64 value (full 53-bit significand precision).")

    out: dict[str, Any] = {
        "bits_hex": bits_hex,
        "bits_binary": bits_bin,
        "sign": sign,
        "sign_symbol": "-" if sign else "+",
        "raw_exponent": raw_exp,
        "unbiased_exponent": unbiased_exp,
        "mantissa": mant,
        "mantissa_hex": f"0x{mant:013x}",
        "classification": classification,
        "is_normal": is_normal,
        "is_subnormal": is_subnormal,
        "is_zero": is_zero,
        "is_infinite": is_inf,
        "is_nan": is_nan,
        "is_near_overflow": is_near_overflow,
        "is_near_underflow": is_near_underflow,
        "effective_precision_bits": eff_prec_bits,
        "gradual_underflow_bits_lost": max(0, 53 - eff_prec_bits) if (is_subnormal or is_normal) else 0,
        "ulp_spacing": ulp_spacing,
        "exact_dyadic": exact_dyadic,
        "recommendations": recommendations,
    }
    if math.isfinite(fval):
        out["value_float"] = 0.0 if fval == 0.0 else fval
        out["value_repr"] = "-0.0" if (is_zero and sign == 1) else repr(fval)
        out["ordered_ulp_index"] = float64_to_ordered_int(fval)
    else:
        out["value_float"] = None
        out["value_repr"] = exact_dyadic
        out["ordered_ulp_index"] = None
    return out


# ---------------------------------------------------------------------------
# 2. High-Precision (80+ Digit) Pure-Python Decimal Transcendental Engine
# ---------------------------------------------------------------------------

_PI_CACHE: dict[int, Decimal] = {}
_E_CACHE: dict[int, Decimal] = {}


def _dec_pi(prec: int) -> Decimal:
    """Compute pi to `prec` decimal digits using the Chudnovsky series (exact & cached)."""
    key = max(prec, 110)
    cached = _PI_CACHE.get(key)
    if cached is not None:
        return cached
    work_prec = key + 18
    with localcontext() as ctx:
        ctx.prec = work_prec
        c_const = Decimal(426880) * Decimal(10005).sqrt()
        # Each term adds ~14.18 decimal digits
        n_terms = (work_prec // 14) + 3
        m_k = Decimal(1)
        l_k = Decimal(13591409)
        x_k = Decimal(1)
        total = l_k
        k_val = 6
        for i in range(1, n_terms):
            m_k = (m_k * Decimal(k_val**3 - 16 * k_val)) / Decimal(i**3)
            l_k += Decimal(545140134)
            x_k *= Decimal(-262537412640768000)
            term = (m_k * l_k) / x_k
            total += term
            k_val += 12
            if abs(term) < Decimal(10) ** (-(work_prec - 2)):
                break
        pi_val = c_const / total
    with localcontext() as ctx:
        ctx.prec = key
        res = +pi_val
    _PI_CACHE[key] = res
    return res


def _dec_e(prec: int) -> Decimal:
    key = max(prec, 110)
    cached = _E_CACHE.get(key)
    if cached is not None:
        return cached
    with localcontext() as ctx:
        ctx.prec = key + 12
        val = Decimal(1).exp()
    with localcontext() as ctx:
        ctx.prec = key
        res = +val
    _E_CACHE[key] = res
    return res


def _decimal_to_nearest_float64(d: Decimal) -> float:
    """Convert finite Decimal to exact nearest-even IEEE-754 binary64 (returns +-inf on overflow)."""
    if not d.is_finite():
        raise FloatingPointHerbieError("Cannot convert non-finite Decimal to float64.")
    if d == 0:
        return 0.0
    ad = abs(d)
    if ad >= DBL_OVERFLOW_MIDPOINT_DEC:
        return -math.inf if d < 0 else math.inf
    if ad < Decimal("2e-325"):
        return 0.0
    # CPython float(str(d)) uses David Gay's exact correctly-rounded decimal-to-binary64 algorithm
    with localcontext() as ctx:
        ctx.prec = 40
        s = str(+d)
    # Use full precision string if near a midpoint
    if len(str(d)) <= 160:
        s = str(d)
    return float(s)


def _dec_sin_cos(x: Decimal, work_prec: int) -> tuple[Decimal, Decimal]:
    """Compute (sin(x), cos(x)) to `work_prec` digits with exact Payne-Hanek-style range reduction."""
    ax = abs(x)
    if ax > Decimal("1e50"):
        raise FloatingPointHerbieError("Trigonometric argument magnitude exceeds exact range-reduction cap (1e50).")
    extra_digits = max(0, int(ax.adjusted()) + 12) if ax > 1 else 0
    red_prec = work_prec + extra_digits + 16
    pi_hi = _dec_pi(red_prec)
    with localcontext() as ctx:
        ctx.prec = red_prec
        half_pi = pi_hi / Decimal(2)
        k_dec = (x / half_pi).to_integral_value()
        k_int = int(k_dec)
        r = x - k_dec * half_pi  # |r| <= pi/4

    with localcontext() as ctx:
        ctx.prec = work_prec + 12
        r_work = +r
        r2 = r_work * r_work
        # sin(r) Taylor series
        s_term = r_work
        s_sum = s_term
        c_term = Decimal(1)
        c_sum = c_term
        tol = Decimal(10) ** (-(work_prec + 8))
        for n in range(1, 200):
            c_term = -c_term * r2 / Decimal((2 * n - 1) * (2 * n))
            c_sum += c_term
            s_term = -s_term * r2 / Decimal((2 * n) * (2 * n + 1))
            s_sum += s_term
            if abs(c_term) < tol and abs(s_term) < tol:
                break
        quad = k_int % 4
        if quad == 0:
            sv, cv = s_sum, c_sum
        elif quad == 1:
            sv, cv = c_sum, -s_sum
        elif quad == 2:
            sv, cv = -s_sum, -c_sum
        else:
            sv, cv = -c_sum, s_sum
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +sv, +cv


def _dec_expm1(x: Decimal, work_prec: int) -> Decimal:
    """Cancellation-free high-precision exp(x) - 1."""
    if x > Decimal("5000"):
        raise FloatingPointHerbieError("exp/expm1 argument exceeds safe high-precision cap (+5000).")
    if x < Decimal("-5000"):
        return Decimal(-1)
    with localcontext() as ctx:
        ctx.prec = work_prec + 12
        if abs(x) < Decimal("0.5"):
            term = x
            total = term
            tol = Decimal(10) ** (-(work_prec + 8))
            for k in range(2, 220):
                term = term * x / Decimal(k)
                total += term
                if abs(term) <= abs(total) * tol or (total == 0 and abs(term) < tol):
                    break
            res = total
        else:
            res = x.exp() - Decimal(1)
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +res


def _dec_log1p(x: Decimal, work_prec: int) -> Decimal:
    """Cancellation-free high-precision ln(1 + x) for x > -1."""
    if x <= Decimal(-1):
        raise FloatingPointHerbieError("log1p domain error: argument must be > -1.")
    with localcontext() as ctx:
        ctx.prec = work_prec + 12
        if abs(x) < Decimal("0.25"):
            # ln(1 + x) = 2 * sum_{k>=0} u^(2k+1) / (2k+1), u = x / (x + 2)
            u = x / (x + Decimal(2))
            u2 = u * u
            p = u
            total = u
            tol = Decimal(10) ** (-(work_prec + 8))
            for k in range(1, 220):
                p *= u2
                term = p / Decimal(2 * k + 1)
                total += term
                if abs(term) <= abs(total) * tol or (total == 0 and abs(term) < tol):
                    break
            res = Decimal(2) * total
        else:
            res = (Decimal(1) + x).ln()
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +res


def _dec_exp(x: Decimal, work_prec: int) -> Decimal:
    if x > Decimal("5000"):
        raise FloatingPointHerbieError("exp argument exceeds safe high-precision cap (+5000).")
    if x < Decimal("-5000"):
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = work_prec + 8
        res = x.exp()
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +res


def _dec_log(x: Decimal, work_prec: int) -> Decimal:
    if x <= 0:
        raise FloatingPointHerbieError("log domain error: argument must be > 0.")
    with localcontext() as ctx:
        ctx.prec = work_prec + 8
        res = x.ln()
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +res


def _dec_sqrt(x: Decimal, work_prec: int) -> Decimal:
    if x < 0:
        raise FloatingPointHerbieError("sqrt domain error: argument must be >= 0.")
    with localcontext() as ctx:
        ctx.prec = work_prec + 8
        res = x.sqrt()
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +res


def _dec_hypot(x: Decimal, y: Decimal, work_prec: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = work_prec + 8
        ax = abs(x)
        ay = abs(y)
        hi = max(ax, ay)
        lo = min(ax, ay)
        if hi == 0:
            return Decimal(0)
        ratio = lo / hi
        res = hi * (Decimal(1) + ratio * ratio).sqrt()
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +res


def _dec_pow(base: Decimal, exp: Decimal, work_prec: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = work_prec + 12
        if exp == 0:
            return Decimal(1)
        if exp == exp.to_integral_value() and abs(exp) <= Decimal(256):
            ei = int(exp)
            if base == 0 and ei < 0:
                raise FloatingPointHerbieError("0 cannot be raised to a negative power.")
            if base != 0:
                est_log10 = abs(ei) * abs(base.adjusted())
                if est_log10 > 5000:
                    raise FloatingPointHerbieError("Power magnitude exceeds safe high-precision cap.")
            if ei > 0:
                acc = Decimal(1)
                cur = base
                n = ei
                while n > 0:
                    if n & 1:
                        acc *= cur
                    n >>= 1
                    if n:
                        cur *= cur
                res = acc
            else:
                acc = Decimal(1)
                cur = base
                n = -ei
                while n > 0:
                    if n & 1:
                        acc *= cur
                    n >>= 1
                    if n:
                        cur *= cur
                res = Decimal(1) / acc
        else:
            if base < 0:
                raise FloatingPointHerbieError("Negative base with non-integer exponent in real domain.")
            if base == 0:
                if exp < 0:
                    raise FloatingPointHerbieError("0 cannot be raised to a negative power.")
                return Decimal(0)
            ln_b = base.ln()
            prod = exp * ln_b
            if prod > Decimal("5000"):
                raise FloatingPointHerbieError("Power magnitude exceeds safe high-precision cap.")
            if prod < Decimal("-5000"):
                return Decimal(0)
            res = prod.exp()
    with localcontext() as ctx:
        ctx.prec = work_prec
        return +res


def _format_decimal_sig(d: Decimal, sig_digits: int = 80) -> str:
    """Format finite Decimal to `sig_digits` significant digits."""
    with localcontext() as ctx:
        ctx.prec = sig_digits
        return str(+d)


# ---------------------------------------------------------------------------
# 3. Safe Pure-Python Math Expression Lexer & Recursive-Descent AST Parser
# ---------------------------------------------------------------------------

UNARY_FUNCS: frozenset[str] = frozenset(
    {"sqrt", "exp", "log", "sin", "cos", "tan", "expm1", "log1p", "abs"}
)
BINARY_FUNCS: frozenset[str] = frozenset({"hypot", "pow", "max", "min"})
ALLOWED_FUNCS: frozenset[str] = UNARY_FUNCS | BINARY_FUNCS
BUILTIN_CONSTANTS: frozenset[str] = frozenset({"pi", "e"})


@dataclass(frozen=True)
class ExprNode:
    """Base immutable math AST node."""


@dataclass(frozen=True)
class NumNode(ExprNode):
    raw: str
    value_dec: Decimal
    value_f64: float


@dataclass(frozen=True)
class VarNode(ExprNode):
    name: str


@dataclass(frozen=True)
class UnaryNode(ExprNode):
    op: str  # "+" or "-"
    operand: ExprNode


@dataclass(frozen=True)
class BinNode(ExprNode):
    op: str  # "+", "-", "*", "/", "**"
    left: ExprNode
    right: ExprNode


@dataclass(frozen=True)
class CallNode(ExprNode):
    func: str
    args: tuple[ExprNode, ...]


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    """Deterministic single-pass lexer (ZERO regex backtracking, strict allowlist)."""
    if not isinstance(expr, str):
        raise FloatingPointHerbieError(f"Expression must be a string, got {type(expr).__name__}.")
    if not expr.strip():
        raise FloatingPointHerbieError("Expression cannot be empty.")
    if len(expr) > MAX_EXPR_LEN:
        raise FloatingPointHerbieError(f"Expression length {len(expr)} exceeds MAX_EXPR_LEN ({MAX_EXPR_LEN}).")

    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and expr[i + 1].isdigit()):
            start = i
            has_dot = False
            while i < n and expr[i].isdigit():
                i += 1
            if i < n and expr[i] == ".":
                has_dot = True
                i += 1
                while i < n and expr[i].isdigit():
                    i += 1
            if i < n and expr[i] in "eE":
                exp_start = i
                i += 1
                if i < n and expr[i] in "+-":
                    i += 1
                digits_start = i
                while i < n and expr[i].isdigit():
                    i += 1
                if i == digits_start:
                    raise FloatingPointHerbieError(f"Malformed scientific notation at offset {exp_start}.")
            raw_num = expr[start:i]
            if len(raw_num) > 96:
                raise FloatingPointHerbieError("Numeric literal length exceeds safety cap (96 chars).")
            if has_dot and raw_num == ".":
                raise FloatingPointHerbieError("Malformed numeric literal '.'.")
            tokens.append(("NUM", raw_num))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (expr[i].isalnum() or expr[i] == "_"):
                i += 1
            ident = expr[start:i]
            if len(ident) > 48:
                raise FloatingPointHerbieError(f"Identifier {ident[:24]!r} exceeds length cap.")
            if ident.startswith("__") or ident.endswith("__"):
                raise FloatingPointHerbieError(f"Dunder identifier {ident!r} is forbidden.")
            if ident.lower() in ("nan", "inf", "infinity", "import", "exec", "lambda", "class", "def"):
                raise FloatingPointHerbieError(f"Forbidden token {ident!r} in math expression.")
            tokens.append(("IDENT", ident))
            continue
        if ch == "*" and i + 1 < n and expr[i + 1] == "*":
            tokens.append(("OP", "**"))
            i += 2
            continue
        if ch in "+-*/":
            tokens.append(("OP", ch))
            i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        if ch == ",":
            tokens.append(("COMMA", ","))
            i += 1
            continue
        raise FloatingPointHerbieError(f"Disallowed character {ch!r} at offset {i} in math expression.")
    tokens.append(("EOF", ""))
    return tokens


class _RecursiveDescentParser:
    """Strict bounded recursive-descent math expression parser."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.node_count = 0

    def _peek(self) -> tuple[str, str]:
        return self.tokens[self.pos]

    def _advance(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _bump_node(self, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise FloatingPointHerbieError(f"Expression AST depth exceeds MAX_AST_DEPTH ({MAX_AST_DEPTH}).")
        self.node_count += 1
        if self.node_count > MAX_AST_NODES:
            raise FloatingPointHerbieError(f"Expression AST node count exceeds MAX_AST_NODES ({MAX_AST_NODES}).")

    def parse(self) -> ExprNode:
        node = self._parse_add(0)
        if self._peek()[0] != "EOF":
            raise FloatingPointHerbieError(f"Unexpected trailing token {self._peek()[1]!r}.")
        return node

    def _parse_add(self, depth: int) -> ExprNode:
        left = self._parse_mul(depth)
        while self._peek()[0] == "OP" and self._peek()[1] in ("+", "-"):
            op = self._advance()[1]
            right = self._parse_mul(depth + 1)
            self._bump_node(depth + 1)
            left = BinNode(op, left, right)
        return left

    def _parse_mul(self, depth: int) -> ExprNode:
        left = self._parse_unary(depth)
        while self._peek()[0] == "OP" and self._peek()[1] in ("*", "/"):
            op = self._advance()[1]
            right = self._parse_unary(depth + 1)
            self._bump_node(depth + 1)
            left = BinNode(op, left, right)
        return left

    def _parse_unary(self, depth: int) -> ExprNode:
        if self._peek()[0] == "OP" and self._peek()[1] in ("+", "-"):
            op = self._advance()[1]
            operand = self._parse_unary(depth + 1)
            self._bump_node(depth + 1)
            if op == "+":
                return operand
            return UnaryNode("-", operand)
        return self._parse_power(depth)

    def _parse_power(self, depth: int) -> ExprNode:
        base = self._parse_primary(depth)
        if self._peek() == ("OP", "**"):
            self._advance()
            exponent = self._parse_unary(depth + 1)
            self._bump_node(depth + 1)
            return BinNode("**", base, exponent)
        return base

    def _parse_primary(self, depth: int) -> ExprNode:
        kind, val = self._peek()
        if kind == "NUM":
            self._advance()
            self._bump_node(depth + 1)
            try:
                dec = Decimal(val)
            except InvalidOperation as exc:
                raise FloatingPointHerbieError(f"Invalid numeric literal {val!r}.") from exc
            if not dec.is_finite():
                raise FloatingPointHerbieError(f"Non-finite numeric literal {val!r}.")
            f64 = _decimal_to_nearest_float64(dec)
            if not math.isfinite(f64):
                raise FloatingPointHerbieError(f"Numeric literal {val!r} overflows binary64.")
            return NumNode(val, dec, f64)

        if kind == "IDENT":
            self._advance()
            if self._peek()[0] == "LPAREN":
                if val not in ALLOWED_FUNCS:
                    raise FloatingPointHerbieError(
                        f"Unknown or disallowed function {val!r}. Allowed: {sorted(ALLOWED_FUNCS)}."
                    )
                self._advance()  # consume '('
                args: list[ExprNode] = []
                if self._peek()[0] != "RPAREN":
                    args.append(self._parse_add(depth + 1))
                    while self._peek()[0] == "COMMA":
                        self._advance()
                        args.append(self._parse_add(depth + 1))
                if self._peek()[0] != "RPAREN":
                    raise FloatingPointHerbieError(f"Expected ')' after arguments to {val}().")
                self._advance()
                expected_arity = 1 if val in UNARY_FUNCS else 2
                if len(args) != expected_arity:
                    raise FloatingPointHerbieError(
                        f"Function {val}() expects {expected_arity} argument(s), got {len(args)}."
                    )
                self._bump_node(depth + 1)
                return CallNode(val, tuple(args))
            self._bump_node(depth + 1)
            return VarNode(val)

        if kind == "LPAREN":
            self._advance()
            inner = self._parse_add(depth + 1)
            if self._peek()[0] != "RPAREN":
                raise FloatingPointHerbieError("Unclosed '(' in math expression.")
            self._advance()
            return inner

        raise FloatingPointHerbieError(f"Unexpected token {val!r} while parsing math expression.")


def parse_math_expr(expr: str) -> ExprNode:
    """Safely parse a math expression string into an immutable AST."""
    tokens = _tokenize_expr(expr)
    return _RecursiveDescentParser(tokens).parse()


def format_expr(node: ExprNode, parent_prec: int = 0, is_right: bool = False) -> str:
    """Deterministic pretty-printer for math ASTs with minimal unambiguous parentheses."""
    if isinstance(node, NumNode):
        return node.raw
    if isinstance(node, VarNode):
        return node.name
    if isinstance(node, UnaryNode):
        inner = format_expr(node.operand, 30, is_right=False)
        s = f"-{inner}" if node.op == "-" else inner
        return f"({s})" if parent_prec > 30 else s
    if isinstance(node, CallNode):
        arg_s = ", ".join(format_expr(a, 0) for a in node.args)
        return f"{node.func}({arg_s})"
    if isinstance(node, BinNode):
        prec_map = {"+": 10, "-": 10, "*": 20, "/": 20, "**": 40}
        prec = prec_map[node.op]
        if node.op == "**":
            left_s = format_expr(node.left, prec + 1, is_right=False)
            right_s = format_expr(node.right, 30, is_right=True)
            s = f"{left_s} ** {right_s}"
        else:
            left_s = format_expr(node.left, prec, is_right=False)
            right_prec = prec + 1 if node.op in ("-", "/") else prec
            right_s = format_expr(node.right, right_prec, is_right=True)
            s = f"{left_s} {node.op} {right_s}"
        need_parens = prec < parent_prec or (prec == parent_prec and is_right)
        return f"({s})" if need_parens else s
    raise FloatingPointHerbieError(f"Unknown AST node: {type(node).__name__}")


def collect_variables(node: ExprNode) -> set[str]:
    """Collect free variable names (excluding built-in constants pi, e)."""
    found: set[str] = set()
    stack: list[ExprNode] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, VarNode):
            if cur.name not in BUILTIN_CONSTANTS:
                found.add(cur.name)
        elif isinstance(cur, UnaryNode):
            stack.append(cur.operand)
        elif isinstance(cur, BinNode):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, CallNode):
            stack.extend(cur.args)
    return found


def ast_size(node: ExprNode) -> int:
    if isinstance(node, (NumNode, VarNode)):
        return 1
    if isinstance(node, UnaryNode):
        return 1 + ast_size(node.operand)
    if isinstance(node, BinNode):
        return 1 + ast_size(node.left) + ast_size(node.right)
    if isinstance(node, CallNode):
        return 1 + sum(ast_size(a) for a in node.args)
    return 1


# ---------------------------------------------------------------------------
# 4. Dual-Semantics Evaluator (IEEE-754 float64 + 80-Digit Decimal) &
#    Per-Node Cancellation / ULP Error Pinpointing (Action 1)
# ---------------------------------------------------------------------------


def _eval_op_f64(op: str, a: float, b: float | None = None) -> tuple[float | None, str]:
    """Evaluate a single primitive operation in IEEE-754 binary64, capturing overflow/domain errors."""
    try:
        if op == "neg":
            res = -a
        elif op == "+":
            assert b is not None
            res = a + b
        elif op == "-":
            assert b is not None
            res = a - b
        elif op == "*":
            assert b is not None
            res = a * b
        elif op == "/":
            assert b is not None
            if b == 0.0:
                return None, "zero_division"
            res = a / b
        elif op == "**":
            assert b is not None
            if abs(a) > 1.0 and b > 1200.0:
                return None, "overflow"
            if abs(a) > 0.0 and abs(a) < 1.0 and b < -1200.0:
                return None, "overflow"
            if a < 0.0 and not float(b).is_integer():
                return None, "domain_error"
            res = a**b
        elif op == "sqrt":
            if a < 0.0:
                return None, "domain_error"
            res = math.sqrt(a)
        elif op == "exp":
            res = math.exp(a)
        elif op == "log":
            if a <= 0.0:
                return None, "domain_error"
            res = math.log(a)
        elif op == "sin":
            res = math.sin(a)
        elif op == "cos":
            res = math.cos(a)
        elif op == "tan":
            res = math.tan(a)
        elif op == "expm1":
            res = math.expm1(a)
        elif op == "log1p":
            if a <= -1.0:
                return None, "domain_error"
            res = math.log1p(a)
        elif op == "abs":
            res = abs(a)
        elif op == "hypot":
            assert b is not None
            res = math.hypot(a, b)
        elif op == "pow":
            assert b is not None
            return _eval_op_f64("**", a, b)
        elif op == "max":
            assert b is not None
            res = a if a >= b else b
        elif op == "min":
            assert b is not None
            res = a if a <= b else b
        else:
            return None, f"unknown_op:{op}"
    except OverflowError:
        return None, "overflow"
    except ZeroDivisionError:
        return None, "zero_division"
    except ValueError:
        return None, "domain_error"

    if not math.isfinite(res):
        return None, "nan" if math.isnan(res) else "overflow"
    return float(res), "ok"


def _eval_op_dec(op: str, a: Decimal, b: Decimal | None, work_prec: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = work_prec
        if op == "neg":
            return -a
        if op == "+":
            assert b is not None
            return a + b
        if op == "-":
            assert b is not None
            return a - b
        if op == "*":
            assert b is not None
            return a * b
        if op == "/":
            assert b is not None
            if b == 0:
                raise FloatingPointHerbieError("Exact division by zero.")
            return a / b
        if op in ("**", "pow"):
            assert b is not None
            return _dec_pow(a, b, work_prec)
        if op == "sqrt":
            return _dec_sqrt(a, work_prec)
        if op == "exp":
            return _dec_exp(a, work_prec)
        if op == "log":
            return _dec_log(a, work_prec)
        if op == "sin":
            return _dec_sin_cos(a, work_prec)[0]
        if op == "cos":
            return _dec_sin_cos(a, work_prec)[1]
        if op == "tan":
            sv, cv = _dec_sin_cos(a, work_prec)
            if cv == 0:
                raise FloatingPointHerbieError("tan pole encountered.")
            return sv / cv
        if op == "expm1":
            return _dec_expm1(a, work_prec)
        if op == "log1p":
            return _dec_log1p(a, work_prec)
        if op == "abs":
            return abs(a)
        if op == "hypot":
            assert b is not None
            return _dec_hypot(a, b, work_prec)
        if op == "max":
            assert b is not None
            return a if a >= b else b
        if op == "min":
            assert b is not None
            return a if a <= b else b
        raise FloatingPointHerbieError(f"Unsupported Decimal op {op!r}.")


def _compute_error_metrics(
    f64_val: float | None,
    f64_status: str,
    exact_dec: Decimal,
    sig_digits: int = DEFAULT_DEC_PREC,
) -> dict[str, Any]:
    """Compute exact IEEE-754 bit-integer ULP distance, bits-of-error, and relative/absolute errors."""
    nearest_f64 = _decimal_to_nearest_float64(exact_dec)
    exact_finite_in_f64 = math.isfinite(nearest_f64)

    if f64_val is None or f64_status != "ok":
        return {
            "f64_value": None,
            "f64_status": f64_status,
            "exact_decimal": _format_decimal_sig(exact_dec, sig_digits),
            "nearest_f64": nearest_f64 if exact_finite_in_f64 else None,
            "ulp_distance": None,
            "ulp_error_fractional": None,
            "bits_of_error": 64.0,
            "relative_error": None,
            "absolute_error": None,
            "significant_bits_lost": 53.0,
            "overflow_or_domain_failure": True,
        }

    if not exact_finite_in_f64:
        return {
            "f64_value": 0.0 if f64_val == 0.0 else f64_val,
            "f64_status": f64_status,
            "exact_decimal": _format_decimal_sig(exact_dec, sig_digits),
            "nearest_f64": None,
            "ulp_distance": None,
            "ulp_error_fractional": None,
            "bits_of_error": 64.0,
            "relative_error": None,
            "absolute_error": None,
            "significant_bits_lost": 53.0,
            "overflow_or_domain_failure": True,
        }

    ulp_dist = exact_ulp_distance(f64_val, nearest_f64)
    bits_err = math.log2(ulp_dist + 1)

    with localcontext() as ctx:
        ctx.prec = max(sig_digits + 20, 100)
        f64_dec = Decimal.from_float(f64_val)
        abs_err_dec = abs(f64_dec - exact_dec)
        if exact_dec == 0:
            rel_err_dec = Decimal(0) if f64_dec == 0 else Decimal(1)
        else:
            rel_err_dec = abs_err_dec / abs(exact_dec)
        ref_ulp = math.ulp(nearest_f64) if nearest_f64 != 0.0 else DBL_MIN_SUBNORMAL
        if ref_ulp == 0.0:
            ref_ulp = DBL_MIN_SUBNORMAL
        ulp_frac_dec = abs_err_dec / Decimal.from_float(ref_ulp)

    abs_err_f = _decimal_to_nearest_float64(abs_err_dec)
    rel_err_f = _decimal_to_nearest_float64(rel_err_dec)
    ulp_frac_f = _decimal_to_nearest_float64(ulp_frac_dec)

    if not math.isfinite(abs_err_f):
        abs_err_f = DBL_MAX
    if not math.isfinite(rel_err_f):
        rel_err_f = DBL_MAX
    if not math.isfinite(ulp_frac_f):
        ulp_frac_f = DBL_MAX

    if rel_err_f == 0.0:
        sig_bits_lost = 0.0
    elif rel_err_f >= 1.0:
        sig_bits_lost = 53.0
    else:
        sig_bits_lost = min(53.0, max(0.0, 53.0 + math.log2(rel_err_f)))

    return {
        "f64_value": 0.0 if f64_val == 0.0 else f64_val,
        "f64_status": "ok",
        "exact_decimal": _format_decimal_sig(exact_dec, sig_digits),
        "nearest_f64": 0.0 if nearest_f64 == 0.0 else nearest_f64,
        "ulp_distance": ulp_dist,
        "ulp_error_fractional": ulp_frac_f,
        "bits_of_error": round(bits_err, 6),
        "relative_error": rel_err_f,
        "absolute_error": abs_err_f,
        "significant_bits_lost": round(sig_bits_lost, 6),
        "overflow_or_domain_failure": False,
    }


def _evaluate_ast_instrumented(
    node: ExprNode,
    env_f64: Mapping[str, float],
    env_dec: Mapping[str, Decimal],
    *,
    sig_digits: int = DEFAULT_DEC_PREC,
) -> tuple[float | None, str, Decimal, list[dict[str, Any]]]:
    """Bottom-up dual evaluation returning root (f64, status, exact_dec) and per-node audit trace."""
    work_prec = sig_digits + DEC_GUARD_DIGITS
    records: list[dict[str, Any]] = []

    def _walk(cur: ExprNode) -> tuple[float | None, str, Decimal]:
        node_idx = len(records)
        expr_s = format_expr(cur)

        if isinstance(cur, NumNode):
            f_val = cur.value_f64
            d_val = cur.value_dec
            metrics = _compute_error_metrics(f_val, "ok", d_val, sig_digits)
            records.append({
                "node_id": node_idx,
                "kind": "literal",
                "op": "const",
                "expr": expr_s,
                "cancellation_condition_number": 1.0,
                "cancellation_bits_lost": 0.0,
                "local_bits_of_error": metrics["bits_of_error"],
                **metrics,
            })
            return f_val, "ok", d_val

        if isinstance(cur, VarNode):
            if cur.name in env_f64:
                f_val = env_f64[cur.name]
                d_val = env_dec[cur.name]
            elif cur.name == "pi":
                f_val = math.pi
                d_val = _dec_pi(work_prec)
            elif cur.name == "e":
                f_val = math.e
                d_val = _dec_e(work_prec)
            else:
                raise FloatingPointHerbieError(f"Unbound variable {cur.name!r} in expression.")
            metrics = _compute_error_metrics(f_val, "ok", d_val, sig_digits)
            records.append({
                "node_id": node_idx,
                "kind": "variable",
                "op": "var",
                "expr": expr_s,
                "cancellation_condition_number": 1.0,
                "cancellation_bits_lost": 0.0,
                "local_bits_of_error": metrics["bits_of_error"],
                **metrics,
            })
            return f_val, "ok", d_val

        if isinstance(cur, UnaryNode):
            cf, cs, cd = _walk(cur.operand)
            d_val = _eval_op_dec("neg", cd, None, work_prec)
            if cf is None or cs != "ok":
                f_val, f_st = None, cs
            else:
                f_val, f_st = _eval_op_f64("neg", cf, None)
            metrics = _compute_error_metrics(f_val, f_st, d_val, sig_digits)
            records.append({
                "node_id": len(records),
                "kind": "unary",
                "op": cur.op,
                "expr": expr_s,
                "cancellation_condition_number": 1.0,
                "cancellation_bits_lost": 0.0,
                "local_bits_of_error": 0.0,
                **metrics,
            })
            return f_val, f_st, d_val

        if isinstance(cur, BinNode):
            lf, ls, ld = _walk(cur.left)
            rf, rs, rd = _walk(cur.right)
            d_val = _eval_op_dec(cur.op, ld, rd, work_prec)
            if lf is None or ls != "ok":
                f_val, f_st = None, ls
            elif rf is None or rs != "ok":
                f_val, f_st = None, rs
            else:
                f_val, f_st = _eval_op_f64(cur.op, lf, rf)

            # Local error when fed exact-rounded children (Herbie localization)
            l_rn = _decimal_to_nearest_float64(ld)
            r_rn = _decimal_to_nearest_float64(rd)
            if math.isfinite(l_rn) and math.isfinite(r_rn):
                loc_f, loc_st = _eval_op_f64(cur.op, l_rn, r_rn)
                loc_m = _compute_error_metrics(loc_f, loc_st, d_val, sig_digits)
                local_bits = loc_m["bits_of_error"]
            else:
                local_bits = 64.0

            kappa_add = 1.0
            cancel_bits = 0.0
            exact_cancel = False
            if cur.op in ("+", "-"):
                with localcontext() as ctx:
                    ctx.prec = work_prec
                    num = abs(ld) + abs(rd)
                    den = abs(d_val)
                    if num == 0:
                        kappa_add = 1.0
                    elif den == 0:
                        exact_cancel = True
                        kappa_add = DBL_MAX
                        cancel_bits = 53.0
                    else:
                        k_dec = num / den
                        kf = _decimal_to_nearest_float64(k_dec)
                        kappa_add = kf if math.isfinite(kf) else DBL_MAX
                        cancel_bits = min(53.0, max(0.0, math.log2(kappa_add))) if kappa_add >= 1.0 else 0.0

            metrics = _compute_error_metrics(f_val, f_st, d_val, sig_digits)
            records.append({
                "node_id": len(records),
                "kind": "binary",
                "op": cur.op,
                "expr": expr_s,
                "cancellation_condition_number": round(kappa_add, 6) if kappa_add < 1e12 else kappa_add,
                "cancellation_bits_lost": round(cancel_bits, 6),
                "exact_cancellation": exact_cancel,
                "local_bits_of_error": round(local_bits, 6),
                **metrics,
            })
            return f_val, f_st, d_val

        if isinstance(cur, CallNode):
            eval_args = [_walk(a) for a in cur.args]
            a0f, a0s, a0d = eval_args[0]
            if len(eval_args) == 2:
                a1f, a1s, a1d = eval_args[1]
            else:
                a1f, a1s, a1d = None, "ok", None

            d_val = _eval_op_dec(cur.func, a0d, a1d, work_prec)
            if a0f is None or a0s != "ok":
                f_val, f_st = None, a0s
            elif len(eval_args) == 2 and (a1f is None or a1s != "ok"):
                f_val, f_st = None, a1s
            else:
                f_val, f_st = _eval_op_f64(cur.func, a0f, a1f)

            a0_rn = _decimal_to_nearest_float64(a0d)
            a1_rn = _decimal_to_nearest_float64(a1d) if a1d is not None else None
            if math.isfinite(a0_rn) and (a1_rn is None or math.isfinite(a1_rn)):
                loc_f, loc_st = _eval_op_f64(cur.func, a0_rn, a1_rn)
                loc_m = _compute_error_metrics(loc_f, loc_st, d_val, sig_digits)
                local_bits = loc_m["bits_of_error"]
            else:
                local_bits = 64.0

            # Function condition number
            cond_fn = 1.0
            with localcontext() as ctx:
                ctx.prec = work_prec
                if cur.func == "exp":
                    cf = _decimal_to_nearest_float64(abs(a0d))
                    cond_fn = max(1.0, cf if math.isfinite(cf) else DBL_MAX)
                elif cur.func == "log" and d_val != 0:
                    cf = _decimal_to_nearest_float64(Decimal(1) / abs(d_val))
                    cond_fn = max(1.0, cf if math.isfinite(cf) else DBL_MAX)
                elif cur.func == "cos" and d_val != 0:
                    sv, cv = _dec_sin_cos(a0d, work_prec)
                    cf = _decimal_to_nearest_float64(abs(a0d * sv / cv))
                    cond_fn = max(1.0, cf if math.isfinite(cf) else DBL_MAX)
                elif cur.func == "sin" and d_val != 0:
                    sv, cv = _dec_sin_cos(a0d, work_prec)
                    cf = _decimal_to_nearest_float64(abs(a0d * cv / sv))
                    cond_fn = max(1.0, cf if math.isfinite(cf) else DBL_MAX)

            metrics = _compute_error_metrics(f_val, f_st, d_val, sig_digits)
            records.append({
                "node_id": len(records),
                "kind": "call",
                "op": cur.func,
                "expr": expr_s,
                "cancellation_condition_number": round(cond_fn, 6) if cond_fn < 1e12 else cond_fn,
                "cancellation_bits_lost": round(min(53.0, max(0.0, math.log2(cond_fn))), 6) if cond_fn > 1.0 else 0.0,
                "local_bits_of_error": round(local_bits, 6),
                **metrics,
            })
            return f_val, f_st, d_val

        raise FloatingPointHerbieError(f"Unsupported AST node {type(cur).__name__}.")

    rf, rs, rd = _walk(node)
    return rf, rs, rd, records


def _eval_ast_fast_f64(node: ExprNode, env_f64: Mapping[str, float]) -> tuple[float | None, str]:
    if isinstance(node, NumNode):
        return node.value_f64, "ok"
    if isinstance(node, VarNode):
        if node.name in env_f64:
            return env_f64[node.name], "ok"
        if node.name == "pi":
            return math.pi, "ok"
        if node.name == "e":
            return math.e, "ok"
        raise FloatingPointHerbieError(f"Unbound variable {node.name!r}.")
    if isinstance(node, UnaryNode):
        v, st = _eval_ast_fast_f64(node.operand, env_f64)
        if v is None or st != "ok":
            return None, st
        return _eval_op_f64("neg", v, None)
    if isinstance(node, BinNode):
        lf, ls = _eval_ast_fast_f64(node.left, env_f64)
        if lf is None or ls != "ok":
            return None, ls
        rf, rs = _eval_ast_fast_f64(node.right, env_f64)
        if rf is None or rs != "ok":
            return None, rs
        return _eval_op_f64(node.op, lf, rf)
    if isinstance(node, CallNode):
        vals: list[float] = []
        for a in node.args:
            v, st = _eval_ast_fast_f64(a, env_f64)
            if v is None or st != "ok":
                return None, st
            vals.append(v)
        return _eval_op_f64(node.func, vals[0], vals[1] if len(vals) == 2 else None)
    raise FloatingPointHerbieError(f"Unknown AST node {type(node).__name__}.")


def _eval_ast_fast_dec(node: ExprNode, env_dec: Mapping[str, Decimal], work_prec: int) -> Decimal:
    if isinstance(node, NumNode):
        return node.value_dec
    if isinstance(node, VarNode):
        if node.name in env_dec:
            return env_dec[node.name]
        if node.name == "pi":
            return _dec_pi(work_prec)
        if node.name == "e":
            return _dec_e(work_prec)
        raise FloatingPointHerbieError(f"Unbound variable {node.name!r}.")
    if isinstance(node, UnaryNode):
        return _eval_op_dec("neg", _eval_ast_fast_dec(node.operand, env_dec, work_prec), None, work_prec)
    if isinstance(node, BinNode):
        ld = _eval_ast_fast_dec(node.left, env_dec, work_prec)
        rd = _eval_ast_fast_dec(node.right, env_dec, work_prec)
        return _eval_op_dec(node.op, ld, rd, work_prec)
    if isinstance(node, CallNode):
        vals = [_eval_ast_fast_dec(a, env_dec, work_prec) for a in node.args]
        return _eval_op_dec(node.func, vals[0], vals[1] if len(vals) == 2 else None, work_prec)
    raise FloatingPointHerbieError(f"Unknown AST node {type(node).__name__}.")


def _parse_sample_list(params: Mapping[str, Any], free_vars: set[str]) -> list[tuple[dict[str, float], dict[str, Decimal]]]:
    """Parse `variables` and/or `samples` into exact float64 + Decimal.from_float(f64) environments."""
    raw_samples: list[Mapping[str, Any]] = []
    if "samples" in params and params["samples"] is not None:
        s_list = params["samples"]
        if not isinstance(s_list, list) or not s_list:
            raise FloatingPointHerbieError("Parameter 'samples' must be a non-empty list of variable dicts.")
        if len(s_list) > MAX_SAMPLES:
            raise FloatingPointHerbieError(f"Sample count {len(s_list)} exceeds MAX_SAMPLES ({MAX_SAMPLES}).")
        for idx, item in enumerate(s_list):
            if not isinstance(item, Mapping):
                raise FloatingPointHerbieError(f"samples[{idx}] must be a mapping of variable values.")
            raw_samples.append(item)
    if "variables" in params and params["variables"] is not None:
        v_map = params["variables"]
        if not isinstance(v_map, Mapping):
            raise FloatingPointHerbieError("Parameter 'variables' must be a mapping of variable values.")
        raw_samples.insert(0, v_map)
    if not raw_samples:
        if free_vars:
            raise FloatingPointHerbieError(
                f"Expression has free variables {sorted(free_vars)}; provide 'variables' or 'samples'."
            )
        raw_samples = [{}]

    parsed: list[tuple[dict[str, float], dict[str, Decimal]]] = []
    for s_idx, mp in enumerate(raw_samples):
        if len(mp) > MAX_VARS:
            raise FloatingPointHerbieError(f"Variable count exceeds MAX_VARS ({MAX_VARS}).")
        env_f64: dict[str, float] = {}
        env_dec: dict[str, Decimal] = {}
        for k, v in mp.items():
            fval, _ = _parse_finite_float_or_str(v, f"sample[{s_idx}].{k}")
            env_f64[k] = fval
            # Exact binary64 value as Decimal so we measure pure expression error on IEEE-754 inputs
            env_dec[k] = Decimal.from_float(fval)
        missing = free_vars - set(env_f64.keys())
        if missing:
            raise FloatingPointHerbieError(f"Sample {s_idx} missing required variables: {sorted(missing)}.")
        parsed.append((env_f64, env_dec))
    return parsed


def ieee754_ulp_and_cancellation_audit_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact IEEE-754 ULP, 80-digit Decimal ground truth, and cancellation pinpointing."""
    _validate_allowed_keys(
        params,
        frozenset({"expr", "variables", "samples", "precision_digits", "include_subexpressions"}),
        "ieee754_ulp_and_cancellation_audit",
    )
    if "expr" not in params:
        raise FloatingPointHerbieError("Action 'ieee754_ulp_and_cancellation_audit' requires 'expr'.")
    node = parse_math_expr(params["expr"])
    prec = _assert_int_range(params.get("precision_digits", DEFAULT_DEC_PREC), MIN_DEC_PREC, MAX_DEC_PREC, "precision_digits")
    inc_sub = _assert_bool(params.get("include_subexpressions", True), "include_subexpressions")
    free_vars = collect_variables(node)
    sample_envs = _parse_sample_list(params, free_vars)

    point_reports: list[dict[str, Any]] = []
    max_bits_err = 0.0
    max_ulp_dist: int | None = 0
    max_rel_err = 0.0
    max_kappa = 1.0
    any_catastrophic = False
    global_culprit: dict[str, Any] | None = None

    for env_f64, env_dec in sample_envs:
        _, _, _, trace = _evaluate_ast_instrumented(node, env_f64, env_dec, sig_digits=prec)
        root_rec = trace[-1]

        # Identify exact subexpression losing precision:
        # Prioritize catastrophic cancellation (kappa_add > 10), then highest local_bits_of_error,
        # then highest bits_of_error (preferring deepest/earliest culprit if tied).
        def _culprit_score(rec: dict[str, Any]) -> tuple[float, float, float, int]:
            has_cancel = 1.0 if (rec["kind"] == "binary" and rec["op"] in ("+", "-") and rec["cancellation_bits_lost"] >= 4.0) else 0.0
            # Score blends direct local error and catastrophic cancellation amplification
            severity = max(float(rec["local_bits_of_error"]), float(rec["cancellation_bits_lost"]))
            return (
                severity,
                has_cancel,
                float(rec["bits_of_error"]),
                -int(rec["node_id"]),
            )

        non_leaf = [r for r in trace if r["kind"] not in ("literal", "variable")]
        culprit = max(non_leaf, key=_culprit_score) if non_leaf else root_rec

        root_bits = float(root_rec["bits_of_error"])
        if root_bits > max_bits_err:
            max_bits_err = root_bits
        if root_rec["ulp_distance"] is None:
            max_ulp_dist = None
        elif max_ulp_dist is not None and int(root_rec["ulp_distance"]) > max_ulp_dist:
            max_ulp_dist = int(root_rec["ulp_distance"])
        if root_rec["relative_error"] is not None and float(root_rec["relative_error"]) > max_rel_err:
            max_rel_err = float(root_rec["relative_error"])
        for r in trace:
            k_val = float(r["cancellation_condition_number"])
            if k_val > max_kappa:
                max_kappa = k_val
            if r["kind"] == "binary" and r["op"] in ("+", "-") and float(r["cancellation_bits_lost"]) >= 8.0:
                any_catastrophic = True
        if root_rec["significant_bits_lost"] >= 8.0 or root_rec["overflow_or_domain_failure"]:
            any_catastrophic = True

        if global_culprit is None or _culprit_score(culprit) > _culprit_score(global_culprit):
            global_culprit = culprit

        pt_entry: dict[str, Any] = {
            "variables": dict(env_f64),
            "root": root_rec,
            "pinpointed_culprit": {
                "node_id": culprit["node_id"],
                "expr": culprit["expr"],
                "op": culprit["op"],
                "bits_of_error": culprit["bits_of_error"],
                "local_bits_of_error": culprit["local_bits_of_error"],
                "cancellation_condition_number": culprit["cancellation_condition_number"],
                "cancellation_bits_lost": culprit["cancellation_bits_lost"],
                "ulp_distance": culprit["ulp_distance"],
            },
        }
        if inc_sub:
            pt_entry["subexpressions"] = trace
        point_reports.append(pt_entry)

    first_root = point_reports[0]["root"]
    result: dict[str, Any] = {
        "expr": format_expr(node),
        "precision_digits": prec,
        "sample_count": len(point_reports),
        "catastrophic_precision_loss_detected": any_catastrophic,
        "max_bits_of_error": round(max_bits_err, 6),
        "max_ulp_distance": max_ulp_dist,
        "max_relative_error": max_rel_err,
        "max_cancellation_condition_number": max_kappa,
        "pinpointed_worst_subexpression": (
            {
                "expr": global_culprit["expr"],
                "op": global_culprit["op"],
                "local_bits_of_error": global_culprit["local_bits_of_error"],
                "bits_of_error": global_culprit["bits_of_error"],
                "cancellation_condition_number": global_culprit["cancellation_condition_number"],
                "cancellation_bits_lost": global_culprit["cancellation_bits_lost"],
            }
            if global_culprit is not None
            else None
        ),
        "root_summary": first_root,
        "points": point_reports,
    }
    return {
        "ok": True,
        "action": "ieee754_ulp_and_cancellation_audit",
        "schema_version": SCHEMA_VERSION,
        "result": result,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Exact Rational Monomial Simplifier & Herbie Algebraic Rewrite Engine (Action 2)
# ---------------------------------------------------------------------------

_MonomialKey = tuple[tuple[str, int], ...]  # sorted ((atom_key, exponent), ...)


def _num_node_from_fraction(q: Fraction) -> ExprNode:
    if q.denominator == 1:
        s = str(q.numerator)
        dec = Decimal(q.numerator)
        return NumNode(s, dec, _decimal_to_nearest_float64(dec))
    num_n = NumNode(str(q.numerator), Decimal(q.numerator), float(q.numerator))
    den_n = NumNode(str(q.denominator), Decimal(q.denominator), float(q.denominator))
    return BinNode("/", num_n, den_n)


def _mul_monomial_maps(
    m1: dict[_MonomialKey, Fraction],
    m2: dict[_MonomialKey, Fraction],
) -> dict[_MonomialKey, Fraction]:
    out: dict[_MonomialKey, Fraction] = {}
    for k1, c1 in m1.items():
        if c1 == 0:
            continue
        for k2, c2 in m2.items():
            if c2 == 0:
                continue
            merged: dict[str, int] = dict(k1)
            for atom_k, p2 in k2:
                merged[atom_k] = merged.get(atom_k, 0) + p2
            mk: _MonomialKey = tuple(sorted((ak, pv) for ak, pv in merged.items() if pv != 0))
            out[mk] = out.get(mk, Fraction(0)) + c1 * c2
            if out[mk] == 0:
                del out[mk]
    return out


def _expand_to_poly_form(
    node: ExprNode,
    atom_registry: dict[str, ExprNode],
    *,
    max_terms: int = 32,
) -> dict[_MonomialKey, Fraction] | None:
    """Expand additive/polynomial AST into exact Fraction linear combination of canonical atoms."""
    if isinstance(node, NumNode):
        try:
            q = Fraction(node.value_dec)
        except (ValueError, OverflowError):
            return None
        if q.numerator.bit_length() > 128 or q.denominator.bit_length() > 128:
            return None
        return {(): q} if q != 0 else {}

    if isinstance(node, UnaryNode):
        sub = _expand_to_poly_form(node.operand, atom_registry, max_terms=max_terms)
        if sub is None:
            return None
        return {k: -v for k, v in sub.items()} if node.op == "-" else sub

    if isinstance(node, BinNode):
        if node.op in ("+", "-"):
            left = _expand_to_poly_form(node.left, atom_registry, max_terms=max_terms)
            right = _expand_to_poly_form(node.right, atom_registry, max_terms=max_terms)
            if left is None or right is None:
                return None
            out = dict(left)
            sign = Fraction(1) if node.op == "+" else Fraction(-1)
            for k, v in right.items():
                nv = out.get(k, Fraction(0)) + sign * v
                if nv == 0:
                    out.pop(k, None)
                else:
                    out[k] = nv
            return out if len(out) <= max_terms else None

        if node.op == "*":
            left = _expand_to_poly_form(node.left, atom_registry, max_terms=max_terms)
            right = _expand_to_poly_form(node.right, atom_registry, max_terms=max_terms)
            if left is None or right is None:
                return None
            if len(left) * len(right) > max_terms:
                return None
            return _mul_monomial_maps(left, right)

        if node.op == "**" and isinstance(node.right, NumNode):
            if node.right.value_dec == node.right.value_dec.to_integral_value():
                ei = int(node.right.value_dec)
                if 0 <= ei <= 3:
                    if ei == 0:
                        return {(): Fraction(1)}
                    base_m = _expand_to_poly_form(node.left, atom_registry, max_terms=max_terms)
                    if base_m is None:
                        return None
                    acc: dict[_MonomialKey, Fraction] = {(): Fraction(1)}
                    for _ in range(ei):
                        if len(acc) * max(1, len(base_m)) > max_terms:
                            return None
                        acc = _mul_monomial_maps(acc, base_m)
                    return acc

    # Treat any other node (VarNode, CallNode, Division, general Power) as an irreducible atom
    key = format_expr(node)
    atom_registry[key] = node
    return {((key, 1),): Fraction(1)}


def _poly_form_to_ast(poly: dict[_MonomialKey, Fraction], atom_registry: dict[str, ExprNode]) -> ExprNode:
    """Reconstruct a compact, clean AST from an exact Fraction polynomial map."""
    if not poly:
        return NumNode("0", Decimal(0), 0.0)

    # Sort deterministically: higher degree first, then lexicographic
    items = sorted(poly.items(), key=lambda kv: (-sum(p for _, p in kv[0]), kv[0]))

    def _build_monomial(mk: _MonomialKey, coeff: Fraction) -> tuple[bool, ExprNode]:
        neg = coeff < 0
        ac = abs(coeff)
        factors: list[ExprNode] = []
        if ac != 1 or not mk:
            factors.append(_num_node_from_fraction(ac))
        for atom_k, exp in mk:
            base_node = atom_registry[atom_k]
            if exp == 1:
                factors.append(base_node)
            else:
                factors.append(BinNode("**", base_node, _num_node_from_fraction(Fraction(exp))))
        prod = factors[0]
        for f in factors[1:]:
            prod = BinNode("*", prod, f)
        return neg, prod

    neg0, term0 = _build_monomial(items[0][0], items[0][1])
    acc: ExprNode = UnaryNode("-", term0) if neg0 else term0
    for mk, c in items[1:]:
        neg, term = _build_monomial(mk, c)
        acc = BinNode("-" if neg else "+", acc, term)
    return acc


def _algebraic_simplify_diff(a: ExprNode, b: ExprNode) -> ExprNode:
    """Compute algebraically simplified AST for `a - b` via exact Fraction polynomial expansion."""
    atoms: dict[str, ExprNode] = {}
    pa = _expand_to_poly_form(a, atoms)
    pb = _expand_to_poly_form(b, atoms)
    if pa is None or pb is None:
        return BinNode("-", a, b)
    diff = dict(pa)
    for k, v in pb.items():
        nv = diff.get(k, Fraction(0)) - v
        if nv == 0:
            diff.pop(k, None)
        else:
            diff[k] = nv
    return _poly_form_to_ast(diff, atoms)


def _algebraic_simplify_sum(a: ExprNode, b: ExprNode) -> ExprNode:
    atoms: dict[str, ExprNode] = {}
    pa = _expand_to_poly_form(a, atoms)
    pb = _expand_to_poly_form(b, atoms)
    if pa is None or pb is None:
        return BinNode("+", a, b)
    tot = dict(pa)
    for k, v in pb.items():
        nv = tot.get(k, Fraction(0)) + v
        if nv == 0:
            tot.pop(k, None)
        else:
            tot[k] = nv
    return _poly_form_to_ast(tot, atoms)


def _algebraic_simplify_quotient_monomials(num_node: ExprNode, den_node: ExprNode) -> tuple[ExprNode, ExprNode]:
    """Cancel common exact rational and atomic monomial factors between numerator and denominator."""
    atoms: dict[str, ExprNode] = {}
    pn = _expand_to_poly_form(num_node, atoms)
    pd = _expand_to_poly_form(den_node, atoms)
    if pn is None or pd is None or len(pn) != 1 or len(pd) != 1:
        return num_node, den_node
    (mk_n, cn), = pn.items()
    (mk_d, cd), = pd.items()
    dn = dict(mk_n)
    dd = dict(mk_d)
    for ak in list(dn.keys()):
        if ak in dd:
            common = min(dn[ak], dd[ak])
            dn[ak] -= common
            dd[ak] -= common
            if dn[ak] == 0:
                del dn[ak]
            if dd[ak] == 0:
                del dd[ak]
    ratio = cn / cd
    new_cn = Fraction(ratio.numerator, 1)
    new_cd = Fraction(ratio.denominator, 1)
    new_pn = {tuple(sorted(dn.items())): new_cn}
    new_pd = {tuple(sorted(dd.items())): new_cd}
    return _poly_form_to_ast(new_pn, atoms), _poly_form_to_ast(new_pd, atoms)


def _is_num_value(node: ExprNode, target: int) -> bool:
    return isinstance(node, NumNode) and node.value_dec == Decimal(target)


def _extract_square_base(node: ExprNode) -> ExprNode | None:
    """Match `A**2` or `A * A` and return `A`."""
    if isinstance(node, BinNode) and node.op == "**" and _is_num_value(node.right, 2):
        return node.left
    if isinstance(node, BinNode) and node.op == "*" and format_expr(node.left) == format_expr(node.right):
        return node.left
    return None


def _is_sqrt(node: ExprNode) -> ExprNode | None:
    if isinstance(node, CallNode) and node.func == "sqrt":
        return node.args[0]
    return None


def _is_cos(node: ExprNode) -> ExprNode | None:
    if isinstance(node, CallNode) and node.func == "cos":
        return node.args[0]
    return None


def _is_sin(node: ExprNode) -> ExprNode | None:
    if isinstance(node, CallNode) and node.func == "sin":
        return node.args[0]
    return None


def _is_exp(node: ExprNode) -> ExprNode | None:
    if isinstance(node, CallNode) and node.func == "exp":
        return node.args[0]
    return None


def _is_log(node: ExprNode) -> ExprNode | None:
    if isinstance(node, CallNode) and node.func == "log":
        return node.args[0]
    return None


def _rewrite_node_local(node: ExprNode) -> list[tuple[str, ExprNode]]:
    """Generate structurally matched Herbie algebraic rewrites at the root of `node`."""
    out: list[tuple[str, ExprNode]] = []
    two = NumNode("2", Decimal(2), 2.0)

    # 1. Citardauq / Conjugate Rationalization inside division `(num) / (den)`
    if isinstance(node, BinNode) and node.op == "/":
        num, den = node.left, node.right
        # Match `(-b + sqrt(D)) / den` or `(sqrt(D) - b) / den`
        # or `(-b - sqrt(D)) / den` or `-(b + sqrt(D)) / den`
        if isinstance(num, BinNode) and num.op in ("+", "-"):
            lhs, rhs = num.left, num.right
            # Case A: (-B) + sqrt(D) -> (D - B^2) / (den * (B + sqrt(D)))
            if num.op == "+" and isinstance(lhs, UnaryNode) and lhs.op == "-" and _is_sqrt(rhs) is not None:
                b_node = lhs.operand
                d_node = _is_sqrt(rhs)
                assert d_node is not None
                simp_num = _algebraic_simplify_diff(d_node, BinNode("**", b_node, two))
                new_num, rem_den = _algebraic_simplify_quotient_monomials(simp_num, den)
                conj = BinNode("+", b_node, rhs)
                full_den = conj if _is_num_value(rem_den, 1) else BinNode("*", rem_den, conj)
                out.append(("citardauq_quadratic_root_pos", BinNode("/", new_num, full_den)))

            # Case B: sqrt(D) + (-B) or sqrt(D) - B
            if (num.op == "-" and _is_sqrt(lhs) is not None and _is_sqrt(rhs) is None) or (
                num.op == "+" and _is_sqrt(lhs) is not None and isinstance(rhs, UnaryNode) and rhs.op == "-"
            ):
                b_node = rhs if num.op == "-" else rhs.operand  # type: ignore[union-attr]
                d_node = _is_sqrt(lhs)
                assert d_node is not None
                simp_num = _algebraic_simplify_diff(d_node, BinNode("**", b_node, two))
                new_num, rem_den = _algebraic_simplify_quotient_monomials(simp_num, den)
                conj = BinNode("+", lhs, b_node)
                full_den = conj if _is_num_value(rem_den, 1) else BinNode("*", rem_den, conj)
                out.append(("citardauq_quadratic_root_pos", BinNode("/", new_num, full_den)))

            # Case C: (-B) - sqrt(D) -> (B^2 - D) / (den * (-B + sqrt(D)))
            if num.op == "-" and isinstance(lhs, UnaryNode) and lhs.op == "-" and _is_sqrt(rhs) is not None:
                b_node = lhs.operand
                d_node = _is_sqrt(rhs)
                assert d_node is not None
                simp_num = _algebraic_simplify_diff(BinNode("**", b_node, two), d_node)
                new_num, rem_den = _algebraic_simplify_quotient_monomials(simp_num, den)
                conj = BinNode("+", lhs, rhs)
                full_den = conj if _is_num_value(rem_den, 1) else BinNode("*", rem_den, conj)
                out.append(("citardauq_quadratic_root_neg", BinNode("/", new_num, full_den)))

    # 2. Conjugate Rationalization at subtraction / addition
    if isinstance(node, BinNode) and node.op == "-":
        a, b = node.left, node.right
        sa, sb = _is_sqrt(a), _is_sqrt(b)
        if sa is not None and sb is not None:
            simp_num = _algebraic_simplify_diff(sa, sb)
            out.append(("conjugate_sqrt_diff", BinNode("/", simp_num, BinNode("+", a, b))))
        elif sa is not None:
            simp_num = _algebraic_simplify_diff(sa, BinNode("**", b, two))
            out.append(("conjugate_sqrt_minus_term", BinNode("/", simp_num, BinNode("+", a, b))))
        elif sb is not None:
            simp_num = _algebraic_simplify_diff(BinNode("**", a, two), sb)
            out.append(("conjugate_term_minus_sqrt", BinNode("/", simp_num, BinNode("+", a, b))))

        # 3. Half-angle identity: 1 - cos(A) -> 2 * sin(A / 2) ** 2
        if _is_num_value(a, 1) and _is_cos(b) is not None:
            arg = _is_cos(b)
            assert arg is not None
            out.append(("half_angle_one_minus_cos", BinNode("*", two, BinNode("**", CallNode("sin", (BinNode("/", arg, two),)), two))))
        if _is_cos(a) is not None and _is_num_value(b, 1):
            arg = _is_cos(a)
            assert arg is not None
            out.append(("half_angle_cos_minus_one", UnaryNode("-", BinNode("*", two, BinNode("**", CallNode("sin", (BinNode("/", arg, two),)), two)))))

        # 4. expm1 rewrites
        ea, eb = _is_exp(a), _is_exp(b)
        if ea is not None and _is_num_value(b, 1):
            out.append(("expm1_rewrite", CallNode("expm1", (ea,))))
        if _is_num_value(a, 1) and eb is not None:
            out.append(("neg_expm1_rewrite", UnaryNode("-", CallNode("expm1", (eb,)))))
        if ea is not None and eb is not None:
            diff_ab = _algebraic_simplify_diff(ea, eb)
            out.append(("exp_diff_expm1", BinNode("*", CallNode("exp", (eb,)), CallNode("expm1", (diff_ab,)))))

        # 5. log(A) - log(B) -> log1p((A - B) / B)
        la, lb = _is_log(a), _is_log(b)
        if la is not None and lb is not None:
            diff_ab = _algebraic_simplify_diff(la, lb)
            out.append(("log_diff_log1p", CallNode("log1p", (BinNode("/", diff_ab, lb),))))

        # 6. Difference of squares: A**2 - B**2 -> (A - B) * (A + B)
        sq_a, sq_b = _extract_square_base(a), _extract_square_base(b)
        if sq_a is not None and sq_b is not None:
            simp_d = _algebraic_simplify_diff(sq_a, sq_b)
            simp_s = _algebraic_simplify_sum(sq_a, sq_b)
            out.append(("difference_of_squares", BinNode("*", simp_d, simp_s)))

        # 7. Reciprocal difference: 1/A - 1/B -> (B - A) / (A * B)
        if isinstance(a, BinNode) and a.op == "/" and isinstance(b, BinNode) and b.op == "/":
            if _is_num_value(a.left, 1) and _is_num_value(b.left, 1):
                simp_d = _algebraic_simplify_diff(b.right, a.right)
                out.append(("reciprocal_diff_combine", BinNode("/", simp_d, BinNode("*", a.right, b.right))))

        # 8. Trig sum-to-product: sin(A) - sin(B), cos(A) - cos(B)
        sin_a, sin_b = _is_sin(a), _is_sin(b)
        if sin_a is not None and sin_b is not None:
            half_sum = BinNode("/", _algebraic_simplify_sum(sin_a, sin_b), two)
            half_diff = BinNode("/", _algebraic_simplify_diff(sin_a, sin_b), two)
            out.append(("trig_sin_diff_product", BinNode("*", BinNode("*", two, CallNode("cos", (half_sum,))), CallNode("sin", (half_diff,)))))
        cos_a, cos_b = _is_cos(a), _is_cos(b)
        if cos_a is not None and cos_b is not None:
            half_sum = BinNode("/", _algebraic_simplify_sum(cos_a, cos_b), two)
            half_diff = BinNode("/", _algebraic_simplify_diff(cos_a, cos_b), two)
            out.append(("trig_cos_diff_product", UnaryNode("-", BinNode("*", BinNode("*", two, CallNode("sin", (half_sum,))), CallNode("sin", (half_diff,))))))

    # 9. Conjugate at addition `(-B) + sqrt(D)` (standalone, not only inside division)
    if isinstance(node, BinNode) and node.op == "+":
        lhs, rhs = node.left, node.right
        if isinstance(lhs, UnaryNode) and lhs.op == "-" and _is_sqrt(rhs) is not None:
            b_node = lhs.operand
            d_node = _is_sqrt(rhs)
            assert d_node is not None
            simp_num = _algebraic_simplify_diff(d_node, BinNode("**", b_node, two))
            out.append(("conjugate_neg_plus_sqrt", BinNode("/", simp_num, BinNode("+", b_node, rhs))))
        if isinstance(rhs, UnaryNode) and rhs.op == "-" and _is_sqrt(lhs) is not None:
            b_node = rhs.operand
            d_node = _is_sqrt(lhs)
            assert d_node is not None
            simp_num = _algebraic_simplify_diff(d_node, BinNode("**", b_node, two))
            out.append(("conjugate_sqrt_plus_neg", BinNode("/", simp_num, BinNode("+", lhs, b_node))))

    # 10. log1p & LogSumExp rewrites
    if isinstance(node, CallNode) and node.func == "log":
        arg = node.args[0]
        if isinstance(arg, BinNode) and arg.op == "+":
            if _is_num_value(arg.left, 1):
                out.append(("log1p_rewrite", CallNode("log1p", (arg.right,))))
            elif _is_num_value(arg.right, 1):
                out.append(("log1p_rewrite", CallNode("log1p", (arg.left,))))
            # LogSumExp: log(exp(A) + exp(B)) -> max(A, B) + log1p(exp(-abs(A - B)))
            ea, eb = _is_exp(arg.left), _is_exp(arg.right)
            if ea is not None and eb is not None:
                diff_ab = _algebraic_simplify_diff(ea, eb)
                lse = BinNode(
                    "+",
                    CallNode("max", (ea, eb)),
                    CallNode("log1p", (CallNode("exp", (UnaryNode("-", CallNode("abs", (diff_ab,))),)),)),
                )
                out.append(("logsumexp_max_shift", lse))
        elif isinstance(arg, BinNode) and arg.op == "-":
            if _is_num_value(arg.left, 1):
                out.append(("log1p_neg_rewrite", CallNode("log1p", (UnaryNode("-", arg.right),))))

    # 11. Overflow/underflow-free Euclidean norm: sqrt(A**2 + B**2) -> hypot(A, B)
    if isinstance(node, CallNode) and node.func == "sqrt":
        arg = node.args[0]
        if isinstance(arg, BinNode) and arg.op == "+":
            sq_a, sq_b = _extract_square_base(arg.left), _extract_square_base(arg.right)
            if sq_a is not None and sq_b is not None:
                out.append(("hypot_overflow_free_norm", CallNode("hypot", (sq_a, sq_b))))

    return out


def generate_herbie_candidates(root: ExprNode) -> list[tuple[str, ExprNode]]:
    """Recursively generate unique structural Herbie rewrite candidates across the entire AST."""
    seen: set[str] = {format_expr(root)}
    candidates: list[tuple[str, ExprNode]] = []

    def _add(rule: str, cand: ExprNode) -> None:
        if len(candidates) >= MAX_REWRITE_CANDIDATES:
            return
        s = format_expr(cand)
        if s not in seen and ast_size(cand) <= MAX_AST_NODES:
            seen.add(s)
            candidates.append((rule, cand))

    # Root-level rewrites
    for rule, cand in _rewrite_node_local(root):
        _add(rule, cand)

    # One-step recursive subexpression rewrites (covers e.g. `(1 - cos(x)) / x**2`, `2 * (exp(x) - 1)`)
    def _rewrite_children(cur: ExprNode) -> list[tuple[str, ExprNode]]:
        res: list[tuple[str, ExprNode]] = list(_rewrite_node_local(cur))
        if isinstance(cur, UnaryNode):
            for r, c in _rewrite_children(cur.operand):
                res.append((r, UnaryNode(cur.op, c)))
        elif isinstance(cur, BinNode):
            for r, c in _rewrite_children(cur.left):
                res.append((r, BinNode(cur.op, c, cur.right)))
            for r, c in _rewrite_children(cur.right):
                res.append((r, BinNode(cur.op, cur.left, c)))
        elif isinstance(cur, CallNode):
            for idx, arg in enumerate(cur.args):
                for r, c in _rewrite_children(arg):
                    new_args = list(cur.args)
                    new_args[idx] = c
                    res.append((r, CallNode(cur.func, tuple(new_args))))
        return res[:MAX_REWRITE_CANDIDATES]

    for rule, cand in _rewrite_children(root):
        _add(rule, cand)

    # Second-pass chained rewrites on first-pass candidates (e.g. `log(1 + (exp(x) - 1))`)
    first_pass = list(candidates[:12])
    for r1, c1 in first_pass:
        for r2, c2 in _rewrite_node_local(c1):
            _add(f"{r1}+{r2}", c2)

    return candidates


def _solve_citardauq_quadratic_stable(a: float, b: float, c: float, prec: int = DEFAULT_DEC_PREC) -> dict[str, Any]:
    """Stable Citardauq quadratic root solver with overflow-safe discriminant scaling & 80-digit cert."""
    if a == 0.0:
        raise FloatingPointHerbieError("Quadratic leading coefficient 'a' must be non-zero.")
    work_prec = prec + DEC_GUARD_DIGITS
    da, db, dc = Decimal.from_float(a), Decimal.from_float(b), Decimal.from_float(c)
    with localcontext() as ctx:
        ctx.prec = work_prec
        disc_dec = db * db - Decimal(4) * da * dc
        if disc_dec < 0:
            raise FloatingPointHerbieError("Quadratic has complex roots (discriminant < 0); real-root mode requires b^2 >= 4ac.")
        sqrt_disc_dec = disc_dec.sqrt()
        # Exact roots: r_plus = (-b + sqrt(D)) / (2a), r_minus = (-b - sqrt(D)) / (2a)
        r_plus_dec = (-db + sqrt_disc_dec) / (Decimal(2) * da)
        r_minus_dec = (-db - sqrt_disc_dec) / (Decimal(2) * da)

    # Naive IEEE-754 evaluation
    naive_plus, st_np = _eval_op_f64("/", (-b + math.sqrt(b * b - 4.0 * a * c)) if (b * b - 4.0 * a * c) >= 0.0 and math.isfinite(b * b - 4.0 * a * c) else float("nan"), 2.0 * a) if math.isfinite(b * b) and math.isfinite(4.0 * a * c) and (b * b - 4.0 * a * c) >= 0.0 else (None, "overflow")
    naive_minus, st_nm = _eval_op_f64("/", (-b - math.sqrt(b * b - 4.0 * a * c)), 2.0 * a) if math.isfinite(b * b) and math.isfinite(4.0 * a * c) and (b * b - 4.0 * a * c) >= 0.0 else (None, "overflow")

    # Overflow/underflow-safe binary power-of-2 prescaling before Citardauq
    scale_exp = 0
    max_abc = max(abs(a), abs(b), abs(c))
    if max_abc > 1e150:
        scale_exp = -(int(math.frexp(max_abc)[1]) - 10)
    elif 0.0 < max_abc < 1e-150:
        scale_exp = -(int(math.frexp(max_abc)[1]) + 10)
    sa = math.ldexp(a, scale_exp)
    sb = math.ldexp(b, scale_exp)
    sc = math.ldexp(c, scale_exp)
    sd = math.sqrt(max(0.0, sb * sb - 4.0 * sa * sc))
    if sb >= 0.0:
        q = -0.5 * (sb + sd)
        cit_minus = q / sa if q != 0.0 else 0.0
        cit_plus = sc / q if q != 0.0 else 0.0
    else:
        q = -0.5 * (sb - sd)
        cit_plus = q / sa if q != 0.0 else 0.0
        cit_minus = sc / q if q != 0.0 else 0.0

    m_naive_p = _compute_error_metrics(naive_plus, st_np, r_plus_dec, prec)
    m_naive_m = _compute_error_metrics(naive_minus, st_nm, r_minus_dec, prec)
    m_cit_p = _compute_error_metrics(cit_plus, "ok", r_plus_dec, prec)
    m_cit_m = _compute_error_metrics(cit_minus, "ok", r_minus_dec, prec)

    orig_max_rel = max(
        m_naive_p["relative_error"] if m_naive_p["relative_error"] is not None else 1.0,
        m_naive_m["relative_error"] if m_naive_m["relative_error"] is not None else 1.0,
    )
    cit_max_rel = max(
        m_cit_p["relative_error"] if m_cit_p["relative_error"] is not None else 0.0,
        m_cit_m["relative_error"] if m_cit_m["relative_error"] is not None else 0.0,
    )
    reduction = orig_max_rel / max(cit_max_rel, 1e-300) if orig_max_rel > 0.0 else 1.0
    return {
        "mode": "citardauq_quadratic_roots",
        "coefficients": {"a": a, "b": b, "c": c},
        "prescale_power_of_2": scale_exp,
        "root_plus": {"naive": m_naive_p, "citardauq": m_cit_p},
        "root_minus": {"naive": m_naive_m, "citardauq": m_cit_m},
        "original_max_relative_error": orig_max_rel,
        "rewritten_max_relative_error": cit_max_rel,
        "relative_error_reduction_factor": reduction,
        "algebraic_equivalence_certified": True,
        "rewrite_formula_plus": "(-2 * c) / (b + sqrt(b**2 - 4 * a * c))" if b >= 0.0 else "(-b + sqrt(b**2 - 4 * a * c)) / (2 * a)",
        "rewrite_formula_minus": "(-b - sqrt(b**2 - 4 * a * c)) / (2 * a)" if b >= 0.0 else "(2 * c) / (-b + sqrt(b**2 - 4 * a * c))",
    }


def herbie_algebraic_rewrite_and_verify_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Deterministic Herbie algebraic rewriter with 80-digit Decimal equivalence proof."""
    _validate_allowed_keys(
        params,
        frozenset({"expr", "variables", "samples", "precision_digits", "candidate_expr", "quadratic_coeffs", "summation_values"}),
        "herbie_algebraic_rewrite_and_verify",
    )
    prec = _assert_int_range(params.get("precision_digits", DEFAULT_DEC_PREC), MIN_DEC_PREC, MAX_DEC_PREC, "precision_digits")

    # Direct quadratic roots convenience mode
    if "quadratic_coeffs" in params and params["quadratic_coeffs"] is not None:
        qc = params["quadratic_coeffs"]
        if not isinstance(qc, list) or len(qc) != 3:
            raise FloatingPointHerbieError("Parameter 'quadratic_coeffs' must be a 3-element list [a, b, c].")
        a, b, c = (_assert_finite_float(qc[i], f"quadratic_coeffs[{i}]") for i in range(3))
        qres = _solve_citardauq_quadratic_stable(a, b, c, prec=prec)
        return {
            "ok": True,
            "action": "herbie_algebraic_rewrite_and_verify",
            "schema_version": SCHEMA_VERSION,
            "result": qres,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Direct Kahan-Babuska-Neumaier summation rewrite certification mode
    if "summation_values" in params and params["summation_values"] is not None:
        raw_vals = params["summation_values"]
        if not isinstance(raw_vals, list) or not raw_vals:
            raise FloatingPointHerbieError("Parameter 'summation_values' must be a non-empty list of finite numbers.")
        if len(raw_vals) > MAX_VECTOR_LEN:
            raise FloatingPointHerbieError(f"summation_values length exceeds MAX_VECTOR_LEN ({MAX_VECTOR_LEN}).")
        xs = [_assert_finite_float(v, f"summation_values[{i}]") for i, v in enumerate(raw_vals)]
        comp = _run_compensated_summation(xs)
        naive_rel = comp["methods"]["naive"]["relative_error"]
        neum_rel = comp["methods"]["neumaier"]["relative_error"]
        red = naive_rel / max(neum_rel, 1e-300) if naive_rel > 0.0 else 1.0
        return {
            "ok": True,
            "action": "herbie_algebraic_rewrite_and_verify",
            "schema_version": SCHEMA_VERSION,
            "result": {
                "mode": "kahan_babuska_neumaier_summation",
                "rule_applied": "kahan_babuska_neumaier_compensated_sum",
                "vector_length": len(xs),
                "condition_number": comp["condition_number"],
                "naive": comp["methods"]["naive"],
                "neumaier": comp["methods"]["neumaier"],
                "oro_sumk": comp["methods"]["oro_sumk"],
                "original_max_relative_error": naive_rel,
                "rewritten_max_relative_error": neum_rel,
                "relative_error_reduction_factor": red,
                "algebraic_equivalence_certified": True,
                "exact_fraction_sum": comp["exact_fraction_sum"],
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    if "expr" not in params:
        raise FloatingPointHerbieError(
            "Action 'herbie_algebraic_rewrite_and_verify' requires 'expr', 'quadratic_coeffs', or 'summation_values'."
        )

    orig_node = parse_math_expr(params["expr"])
    free_vars = collect_variables(orig_node)
    sample_envs = _parse_sample_list(params, free_vars)
    work_prec = prec + DEC_GUARD_DIGITS

    # Precompute 80-digit exact ground truth & original float64 metrics at every sample
    orig_exact_decs: list[Decimal] = []
    orig_metrics: list[dict[str, Any]] = []
    for env_f64, env_dec in sample_envs:
        ed = _eval_ast_fast_dec(orig_node, env_dec, work_prec)
        f64_v, f64_st = _eval_ast_fast_f64(orig_node, env_f64)
        orig_exact_decs.append(ed)
        orig_metrics.append(_compute_error_metrics(f64_v, f64_st, ed, prec))

    # Build candidate pool: generated Herbie AST rewrites + optional explicit user candidate
    candidates = generate_herbie_candidates(orig_node)
    if "candidate_expr" in params and params["candidate_expr"] is not None:
        cand_node = parse_math_expr(params["candidate_expr"])
        candidates.insert(0, ("user_candidate", cand_node))

    # Additional deterministic equivalence probe points perturbed slightly from inputs (when all vars finite)
    equiv_envs: list[dict[str, Decimal]] = [env_dec for _, env_dec in sample_envs]
    if sample_envs and free_vars:
        base_f64 = sample_envs[0][0]
        for mult_str in ("1.0001", "0.9999", "1.125"):
            probe: dict[str, Decimal] = {}
            with localcontext() as ctx:
                ctx.prec = work_prec
                m = Decimal(mult_str)
                for k, v in base_f64.items():
                    pv = Decimal.from_float(v) * m if v != 0.0 else Decimal("0.0125") * m
                    probe[k] = pv
            try:
                _ = _eval_ast_fast_dec(orig_node, probe, work_prec)
                equiv_envs.append(probe)
            except FloatingPointHerbieError:
                pass

    orig_equiv_decs = [_eval_ast_fast_dec(orig_node, env_d, work_prec) for env_d in equiv_envs]

    def _eval_candidate(rule_name: str, cand_node: ExprNode) -> dict[str, Any]:
        # 1. 80-digit Decimal algebraic equivalence certification across samples + extra probes
        max_eq_rel = Decimal(0)
        eq_ok = True
        eq_checked = 0
        for env_d, ref_d in zip(equiv_envs, orig_equiv_decs):
            try:
                cand_d = _eval_ast_fast_dec(cand_node, env_d, work_prec)
            except FloatingPointHerbieError:
                eq_ok = False
                break
            eq_checked += 1
            with localcontext() as ctx:
                ctx.prec = work_prec
                diff = abs(cand_d - ref_d)
                denom = max(abs(ref_d), Decimal(10) ** (-prec))
                rel = diff / denom
                if rel > max_eq_rel:
                    max_eq_rel = rel
                if rel > Decimal(10) ** (-(prec - 12)):
                    eq_ok = False
                    break

        # 2. Evaluate IEEE-754 float64 accuracy on all target samples
        cand_metrics: list[dict[str, Any]] = []
        max_bits = 0.0
        sum_bits = 0.0
        max_ulp: int | None = 0
        max_rel = 0.0
        any_fail = False
        for (env_f64, _), ref_d in zip(sample_envs, orig_exact_decs):
            cv, cst = _eval_ast_fast_f64(cand_node, env_f64)
            cm = _compute_error_metrics(cv, cst, ref_d, prec)
            cand_metrics.append(cm)
            b_err = float(cm["bits_of_error"])
            sum_bits += b_err
            if b_err > max_bits:
                max_bits = b_err
            if cm["overflow_or_domain_failure"]:
                any_fail = True
                max_ulp = None
            else:
                if max_ulp is not None and cm["ulp_distance"] is not None:
                    max_ulp = max(max_ulp, int(cm["ulp_distance"]))
                if cm["relative_error"] is not None:
                    max_rel = max(max_rel, float(cm["relative_error"]))

        eq_rel_f = _decimal_to_nearest_float64(max_eq_rel)
        if not math.isfinite(eq_rel_f):
            eq_rel_f = DBL_MAX
        return {
            "rule": rule_name,
            "expr": format_expr(cand_node),
            "ast_size": ast_size(cand_node),
            "algebraic_equivalence_certified": bool(eq_ok and eq_checked >= len(sample_envs)),
            "equivalence_probes_verified": eq_checked,
            "max_decimal_equivalence_rel_error": eq_rel_f,
            "any_overflow_or_domain_failure": any_fail,
            "max_bits_of_error": round(max_bits, 6),
            "mean_bits_of_error": round(sum_bits / max(1, len(cand_metrics)), 6),
            "max_ulp_distance": max_ulp,
            "max_relative_error": max_rel,
            "per_sample": cand_metrics,
        }

    orig_max_bits = max(float(m["bits_of_error"]) for m in orig_metrics)
    orig_mean_bits = sum(float(m["bits_of_error"]) for m in orig_metrics) / len(orig_metrics)
    orig_any_fail = any(bool(m["overflow_or_domain_failure"]) for m in orig_metrics)
    orig_max_ulp = None if orig_any_fail else max(int(m["ulp_distance"]) for m in orig_metrics if m["ulp_distance"] is not None)
    orig_max_rel = 1.0 if orig_any_fail else max(float(m["relative_error"]) for m in orig_metrics if m["relative_error"] is not None)

    orig_eval = {
        "rule": "identity_original",
        "expr": format_expr(orig_node),
        "ast_size": ast_size(orig_node),
        "algebraic_equivalence_certified": True,
        "equivalence_probes_verified": len(equiv_envs),
        "max_decimal_equivalence_rel_error": 0.0,
        "any_overflow_or_domain_failure": orig_any_fail,
        "max_bits_of_error": round(orig_max_bits, 6),
        "mean_bits_of_error": round(orig_mean_bits, 6),
        "max_ulp_distance": orig_max_ulp,
        "max_relative_error": orig_max_rel,
        "per_sample": orig_metrics,
    }

    evaluated = [_eval_candidate(r, c) for r, c in candidates]
    certified_pool = [orig_eval] + [c for c in evaluated if c["algebraic_equivalence_certified"]]

    def _rank_key(c: dict[str, Any]) -> tuple[int, float, float, int, int]:
        return (
            1 if c["any_overflow_or_domain_failure"] else 0,
            float(c["max_bits_of_error"]),
            float(c["mean_bits_of_error"]),
            int(c["max_ulp_distance"]) if c["max_ulp_distance"] is not None else (1 << 64),
            int(c["ast_size"]),
        )

    best = min(certified_pool, key=_rank_key)

    # Compute relative error reduction factor cleanly
    if orig_any_fail and not best["any_overflow_or_domain_failure"]:
        # Original overflowed/failed while rewrite produced finite <1 ULP answer
        best_rel = max(float(best["max_relative_error"]), 1e-300)
        reduction_factor = 1.0 / best_rel if best_rel > 0.0 else 1e16
    elif best["any_overflow_or_domain_failure"]:
        reduction_factor = 1.0
    else:
        b_rel = float(best["max_relative_error"])
        if orig_max_rel == 0.0:
            reduction_factor = 1.0
        elif b_rel == 0.0:
            reduction_factor = orig_max_rel / 1e-300
            if reduction_factor > 1e30:
                reduction_factor = 1e30
        else:
            reduction_factor = orig_max_rel / b_rel

    # Per-point regime breakdown (Herbie regime synthesis)
    regime_winners: list[dict[str, Any]] = []
    for idx, (env_f64, _) in enumerate(sample_envs):
        best_pt = min(
            certified_pool,
            key=lambda c: (
                1 if c["per_sample"][idx]["overflow_or_domain_failure"] else 0,
                float(c["per_sample"][idx]["bits_of_error"]),
                int(c["ast_size"]),
            ),
        )
        regime_winners.append({
            "variables": dict(env_f64),
            "winning_rule": best_pt["rule"],
            "winning_expr": best_pt["expr"],
            "original_bits_of_error": orig_metrics[idx]["bits_of_error"],
            "rewritten_bits_of_error": best_pt["per_sample"][idx]["bits_of_error"],
            "rewritten_ulp_distance": best_pt["per_sample"][idx]["ulp_distance"],
        })

    result: dict[str, Any] = {
        "original_expr": format_expr(orig_node),
        "rewritten_expr": best["expr"],
        "rule_applied": best["rule"],
        "improved": best["expr"] != orig_eval["expr"] and (
            best["max_bits_of_error"] < orig_eval["max_bits_of_error"]
            or (orig_any_fail and not best["any_overflow_or_domain_failure"])
        ),
        "precision_digits": prec,
        "algebraic_equivalence_certified": best["algebraic_equivalence_certified"],
        "max_decimal_equivalence_rel_error": best["max_decimal_equivalence_rel_error"],
        "equivalence_probes_verified": best["equivalence_probes_verified"],
        "original_max_bits_of_error": orig_eval["max_bits_of_error"],
        "rewritten_max_bits_of_error": best["max_bits_of_error"],
        "bits_recovered": round(orig_eval["max_bits_of_error"] - best["max_bits_of_error"], 6),
        "original_max_ulp_distance": orig_eval["max_ulp_distance"],
        "rewritten_max_ulp_distance": best["max_ulp_distance"],
        "original_max_relative_error": orig_eval["max_relative_error"],
        "rewritten_max_relative_error": best["max_relative_error"],
        "relative_error_reduction_factor": reduction_factor,
        "candidates_evaluated": len(evaluated),
        "candidate_leaderboard": [
            {
                "rule": c["rule"],
                "expr": c["expr"],
                "algebraic_equivalence_certified": c["algebraic_equivalence_certified"],
                "max_bits_of_error": c["max_bits_of_error"],
                "max_ulp_distance": c["max_ulp_distance"],
                "max_relative_error": c["max_relative_error"],
            }
            for c in sorted(certified_pool, key=_rank_key)[:10]
        ],
        "regime_winners": regime_winners,
    }
    return {
        "ok": True,
        "action": "herbie_algebraic_rewrite_and_verify",
        "schema_version": SCHEMA_VERSION,
        "result": result,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. Sound IEEE-754 Outward-Rounded Interval Arithmetic & Affine Form Bounds (Action 3)
# ---------------------------------------------------------------------------


def _down(x: float, ulps: int = 1) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise FloatingPointHerbieError("Interval bound overflowed to non-finite float.")
    for _ in range(ulps):
        v = math.nextafter(v, -math.inf)
        if not math.isfinite(v):
            raise FloatingPointHerbieError("Interval lower bound underflowed/overflowed to -inf.")
    return v


def _up(x: float, ulps: int = 1) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise FloatingPointHerbieError("Interval bound overflowed to non-finite float.")
    for _ in range(ulps):
        v = math.nextafter(v, math.inf)
        if not math.isfinite(v):
            raise FloatingPointHerbieError("Interval upper bound overflowed to +inf.")
    return v


def _add_up(a: float, b: float) -> float:
    s = a + b
    if not math.isfinite(s):
        raise FloatingPointHerbieError("Upper-bound sum overflowed.")
    return _up(s, 1)


def _mul_up(a: float, b: float) -> float:
    p = a * b
    if not math.isfinite(p):
        raise FloatingPointHerbieError("Upper-bound product overflowed.")
    return _up(p, 1)


@dataclass(frozen=True)
class SoundInterval:
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)):
            raise FloatingPointHerbieError("SoundInterval endpoints must be finite.")
        if self.lo > self.hi:
            raise FloatingPointHerbieError(f"Empty interval [{self.lo}, {self.hi}].")

    @property
    def width(self) -> float:
        w = self.hi - self.lo
        return w if math.isfinite(w) else DBL_MAX

    @property
    def abs_max(self) -> float:
        return max(abs(self.lo), abs(self.hi))

    @property
    def abs_min(self) -> float:
        if self.lo <= 0.0 <= self.hi:
            return 0.0
        return min(abs(self.lo), abs(self.hi))


def _iv_intersect(a: SoundInterval, b: SoundInterval) -> SoundInterval:
    lo = max(a.lo, b.lo)
    hi = min(a.hi, b.hi)
    if lo > hi:
        # Outward-rounding edge touch: keep wider valid enclosure
        return SoundInterval(min(a.lo, b.lo), max(a.hi, b.hi))
    return SoundInterval(lo, hi)


def _iv_add(a: SoundInterval, b: SoundInterval) -> SoundInterval:
    return SoundInterval(_down(a.lo + b.lo), _up(a.hi + b.hi))


def _iv_sub(a: SoundInterval, b: SoundInterval) -> SoundInterval:
    return SoundInterval(_down(a.lo - b.hi), _up(a.hi - b.lo))


def _iv_neg(a: SoundInterval) -> SoundInterval:
    return SoundInterval(-a.hi, -a.lo)


def _iv_mul(a: SoundInterval, b: SoundInterval) -> SoundInterval:
    corners = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    for c in corners:
        if not math.isfinite(c):
            raise FloatingPointHerbieError("Interval multiplication overflowed binary64.")
    return SoundInterval(_down(min(corners)), _up(max(corners)))


def _iv_div(a: SoundInterval, b: SoundInterval) -> SoundInterval:
    if b.lo <= 0.0 <= b.hi:
        raise FloatingPointHerbieError(f"Interval division by zero: denominator box [{b.lo}, {b.hi}] contains 0.")
    corners = (a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi)
    for c in corners:
        if not math.isfinite(c):
            raise FloatingPointHerbieError("Interval division overflowed binary64.")
    return SoundInterval(_down(min(corners)), _up(max(corners)))


def _iv_sqrt(a: SoundInterval) -> SoundInterval:
    if a.lo < 0.0:
        raise FloatingPointHerbieError(f"Interval sqrt domain error: lower bound {a.lo} < 0.")
    lo = 0.0 if a.lo == 0.0 else max(0.0, _down(math.sqrt(a.lo), 1))
    hi = _up(math.sqrt(a.hi), 1)
    return SoundInterval(lo, hi)


def _iv_exp(a: SoundInterval) -> SoundInterval:
    if a.hi > 709.78:
        raise FloatingPointHerbieError("Interval exp overflowed binary64.")
    lo = max(0.0, _down(math.exp(a.lo), 2)) if a.lo > -745.0 else 0.0
    hi = _up(math.exp(a.hi), 2) if a.hi > -745.0 else DBL_MIN_SUBNORMAL
    return SoundInterval(lo, hi)


def _iv_expm1(a: SoundInterval) -> SoundInterval:
    if a.hi > 709.78:
        raise FloatingPointHerbieError("Interval expm1 overflowed binary64.")
    return SoundInterval(_down(math.expm1(a.lo), 2), _up(math.expm1(a.hi), 2))


def _iv_log(a: SoundInterval) -> SoundInterval:
    if a.lo <= 0.0:
        raise FloatingPointHerbieError(f"Interval log domain error: lower bound {a.lo} <= 0.")
    return SoundInterval(_down(math.log(a.lo), 2), _up(math.log(a.hi), 2))


def _iv_log1p(a: SoundInterval) -> SoundInterval:
    if a.lo <= -1.0:
        raise FloatingPointHerbieError(f"Interval log1p domain error: lower bound {a.lo} <= -1.")
    return SoundInterval(_down(math.log1p(a.lo), 2), _up(math.log1p(a.hi), 2))


def _iv_abs(a: SoundInterval) -> SoundInterval:
    if a.lo >= 0.0:
        return a
    if a.hi <= 0.0:
        return SoundInterval(-a.hi, -a.lo)
    return SoundInterval(0.0, max(-a.lo, a.hi))


def _iv_hypot(a: SoundInterval, b: SoundInterval) -> SoundInterval:
    aa, ab = _iv_abs(a), _iv_abs(b)
    lo = 0.0 if (aa.lo == 0.0 and ab.lo == 0.0) else max(0.0, _down(math.hypot(aa.lo, ab.lo), 2))
    hi = _up(math.hypot(aa.hi, ab.hi), 2)
    return SoundInterval(lo, hi)


def _contains_multiple_offset(lo: float, hi: float, offset_num: int, offset_den: int, period_mult: int) -> bool:
    """Exact high-precision check whether `(offset_num/offset_den + period_mult * k) * pi` lies in `[lo, hi]`."""
    pi_d = _dec_pi(110)
    with localcontext() as ctx:
        ctx.prec = 110
        d_lo = Decimal.from_float(lo)
        d_hi = Decimal.from_float(hi)
        off = (Decimal(offset_num) / Decimal(offset_den)) * pi_d
        per = Decimal(period_mult) * pi_d
        k_min = int(((d_lo - off) / per).to_integral_value()) - 1
        k_max = int(((d_hi - off) / per).to_integral_value()) + 1
        for k in range(k_min, k_max + 1):
            pt = off + Decimal(k) * per
            if d_lo <= pt <= d_hi:
                return True
    return False


def _iv_sin(a: SoundInterval) -> SoundInterval:
    if a.hi - a.lo >= 2.0 * math.pi:
        return SoundInterval(-1.0, 1.0)
    sa, sb = math.sin(a.lo), math.sin(a.hi)
    lo = max(-1.0, _down(min(sa, sb), 2))
    hi = min(1.0, _up(max(sa, sb), 2))
    if _contains_multiple_offset(a.lo, a.hi, 1, 2, 2):
        hi = 1.0
    if _contains_multiple_offset(a.lo, a.hi, 3, 2, 2):
        lo = -1.0
    return SoundInterval(lo, hi)


def _iv_cos(a: SoundInterval) -> SoundInterval:
    if a.hi - a.lo >= 2.0 * math.pi:
        return SoundInterval(-1.0, 1.0)
    ca, cb = math.cos(a.lo), math.cos(a.hi)
    lo = max(-1.0, _down(min(ca, cb), 2))
    hi = min(1.0, _up(max(ca, cb), 2))
    if _contains_multiple_offset(a.lo, a.hi, 0, 1, 2):
        hi = 1.0
    if _contains_multiple_offset(a.lo, a.hi, 1, 1, 2):
        lo = -1.0
    return SoundInterval(lo, hi)


def _iv_tan(a: SoundInterval) -> SoundInterval:
    if a.hi - a.lo >= math.pi or _contains_multiple_offset(a.lo, a.hi, 1, 2, 1):
        raise FloatingPointHerbieError(f"Interval tan crosses pole pi/2 + k*pi on [{a.lo}, {a.hi}].")
    return SoundInterval(_down(math.tan(a.lo), 2), _up(math.tan(a.hi), 2))


def _iv_pow(a: SoundInterval, b: SoundInterval) -> SoundInterval:
    if b.lo == b.hi and float(b.lo).is_integer() and abs(b.lo) <= 64:
        n = int(b.lo)
        if n == 0:
            return SoundInterval(1.0, 1.0)
        if n > 0:
            if n % 2 == 0:
                if a.lo <= 0.0 <= a.hi:
                    mx = max(-a.lo, a.hi)
                    return SoundInterval(0.0, _up(mx**n, 2))
                c1, c2 = a.lo**n, a.hi**n
                return SoundInterval(max(0.0, _down(min(c1, c2), 2)), _up(max(c1, c2), 2))
            return SoundInterval(_down(a.lo**n, 2), _up(a.hi**n, 2))
        if a.lo <= 0.0 <= a.hi:
            raise FloatingPointHerbieError("Interval negative power domain error: base contains 0.")
        pos_iv = _iv_pow(a, SoundInterval(float(-n), float(-n)))
        return _iv_div(SoundInterval(1.0, 1.0), pos_iv)
    if a.lo <= 0.0:
        raise FloatingPointHerbieError("Interval non-integer power requires strictly positive base interval.")
    return _iv_exp(_iv_mul(b, _iv_log(a)))


def _eval_interval_ast(node: ExprNode, env_iv: Mapping[str, SoundInterval]) -> SoundInterval:
    if isinstance(node, NumNode):
        # Exact outward enclosure of decimal literal in binary64
        with localcontext() as ctx:
            ctx.prec = 100
            f = node.value_f64
            fd = Decimal.from_float(f)
            if fd == node.value_dec:
                return SoundInterval(f, f)
            if fd < node.value_dec:
                return SoundInterval(f, _up(f, 1))
            return SoundInterval(_down(f, 1), f)
    if isinstance(node, VarNode):
        if node.name in env_iv:
            return env_iv[node.name]
        if node.name == "pi":
            return SoundInterval(_down(math.pi, 1), _up(math.pi, 1))
        if node.name == "e":
            return SoundInterval(_down(math.e, 1), _up(math.e, 1))
        raise FloatingPointHerbieError(f"Unbound variable {node.name!r} in interval box.")
    if isinstance(node, UnaryNode):
        return _iv_neg(_eval_interval_ast(node.operand, env_iv))
    if isinstance(node, BinNode):
        lv = _eval_interval_ast(node.left, env_iv)
        rv = _eval_interval_ast(node.right, env_iv)
        if node.op == "+":
            return _iv_add(lv, rv)
        if node.op == "-":
            return _iv_sub(lv, rv)
        if node.op == "*":
            return _iv_mul(lv, rv)
        if node.op == "/":
            return _iv_div(lv, rv)
        if node.op == "**":
            return _iv_pow(lv, rv)
    if isinstance(node, CallNode):
        args = [_eval_interval_ast(a, env_iv) for a in node.args]
        fn = node.func
        if fn == "sqrt":
            return _iv_sqrt(args[0])
        if fn == "exp":
            return _iv_exp(args[0])
        if fn == "expm1":
            return _iv_expm1(args[0])
        if fn == "log":
            return _iv_log(args[0])
        if fn == "log1p":
            return _iv_log1p(args[0])
        if fn == "sin":
            return _iv_sin(args[0])
        if fn == "cos":
            return _iv_cos(args[0])
        if fn == "tan":
            return _iv_tan(args[0])
        if fn == "abs":
            return _iv_abs(args[0])
        if fn == "hypot":
            return _iv_hypot(args[0], args[1])
        if fn == "pow":
            return _iv_pow(args[0], args[1])
        if fn == "max":
            return SoundInterval(max(args[0].lo, args[1].lo), max(args[0].hi, args[1].hi))
        if fn == "min":
            return SoundInterval(min(args[0].lo, args[1].lo), min(args[0].hi, args[1].hi))
    raise FloatingPointHerbieError(f"Unsupported interval AST node {type(node).__name__}.")


class _NoiseAllocator:
    def __init__(self) -> None:
        self._next = 1

    def fresh(self) -> int:
        idx = self._next
        self._next += 1
        return idx


@dataclass
class AffineForm:
    """Sound affine form `center + sum_{i} terms[i] * eps_i` with outward-rounded radius & interval intersection."""

    center: float
    terms: dict[int, float]
    extra_rad: float  # non-negative accumulated rounding/non-linear uncertainty
    iv: SoundInterval  # sound hybrid interval intersection

    def radius(self) -> float:
        r = self.extra_rad
        for v in self.terms.values():
            r = _add_up(r, abs(v))
        return r

    def to_interval(self) -> SoundInterval:
        r = self.radius()
        af_iv = SoundInterval(_down(self.center - r, 1), _up(self.center + r, 1))
        return _iv_intersect(af_iv, self.iv)


def _af_from_interval(iv: SoundInterval, alloc: _NoiseAllocator) -> AffineForm:
    if iv.lo == iv.hi:
        return AffineForm(iv.lo, {}, 0.0, iv)
    c = 0.5 * iv.lo + 0.5 * iv.hi
    rad = max(_up(c - iv.lo, 1), _up(iv.hi - c, 1))
    sym = alloc.fresh()
    return AffineForm(c, {sym: rad}, 0.0, iv)


def _af_add_sub(a: AffineForm, b: AffineForm, sign: float) -> AffineForm:
    iv = _iv_add(a.iv, b.iv) if sign > 0 else _iv_sub(a.iv, b.iv)
    c_raw = a.center + sign * b.center
    c_err = 0.5 * math.ulp(abs(c_raw)) if c_raw != 0.0 else DBL_MIN_SUBNORMAL
    extra = _add_up(_add_up(a.extra_rad, b.extra_rad), c_err)
    new_terms: dict[int, float] = {}
    all_keys = set(a.terms.keys()) | set(b.terms.keys())
    for k in sorted(all_keys):
        va = a.terms.get(k, 0.0)
        vb = sign * b.terms.get(k, 0.0)
        s = va + vb
        # Exact Knuth TwoSum error on noise-coefficient addition absorbed soundly into extra_rad!
        _, e = two_sum(va, vb)
        if e != 0.0:
            extra = _add_up(extra, abs(e))
        if s != 0.0:
            new_terms[k] = s
    res = AffineForm(c_raw, new_terms, extra, iv)
    res.iv = res.to_interval()
    return res


def _af_neg(a: AffineForm) -> AffineForm:
    return AffineForm(-a.center, {k: -v for k, v in a.terms.items()}, a.extra_rad, _iv_neg(a.iv))


def _af_affine_map(a: AffineForm, alpha: float, zeta: float, delta: float, iv: SoundInterval, alloc: _NoiseAllocator) -> AffineForm:
    """Apply `alpha * a + zeta +- delta` soundly, capturing all floating-point coefficient roundoffs."""
    p0, e0 = two_prod(alpha, a.center)
    c_raw, e1 = two_sum(p0, zeta)
    extra = _add_up(_add_up(_mul_up(abs(alpha), a.extra_rad), delta), _add_up(abs(e0), abs(e1)))
    new_terms: dict[int, float] = {}
    for k, v in a.terms.items():
        pk, ek = two_prod(alpha, v)
        if ek != 0.0:
            extra = _add_up(extra, abs(ek))
        if pk != 0.0:
            new_terms[k] = pk
    if delta > 0.0:
        new_terms[alloc.fresh()] = delta
        extra = _add_up(extra, 0.0)
    res = AffineForm(c_raw, new_terms, extra, iv)
    res.iv = res.to_interval()
    return res


def _af_mul(a: AffineForm, b: AffineForm, alloc: _NoiseAllocator) -> AffineForm:
    iv = _iv_mul(a.iv, b.iv)
    c_raw, ec = two_prod(a.center, b.center)
    ra = a.radius()
    rb = b.radius()
    nonlin = _mul_up(ra, rb)
    extra = _add_up(
        _add_up(_mul_up(abs(a.center), b.extra_rad), _mul_up(abs(b.center), a.extra_rad)),
        abs(ec),
    )
    new_terms: dict[int, float] = {}
    all_keys = set(a.terms.keys()) | set(b.terms.keys())
    for k in sorted(all_keys):
        p1, e1 = two_prod(a.center, b.terms.get(k, 0.0))
        p2, e2 = two_prod(b.center, a.terms.get(k, 0.0))
        s, e3 = two_sum(p1, p2)
        extra = _add_up(extra, _add_up(_add_up(abs(e1), abs(e2)), abs(e3)))
        if s != 0.0:
            new_terms[k] = s
    if nonlin > 0.0:
        new_terms[alloc.fresh()] = nonlin
    res = AffineForm(c_raw, new_terms, extra, iv)
    res.iv = res.to_interval()
    return res


def _af_chebyshev_monotone(
    a: AffineForm,
    iv_out: SoundInterval,
    fn: Any,
    u_point: float,
    alloc: _NoiseAllocator,
) -> AffineForm:
    """Sound Chebyshev affine linearizer for strictly convex/concave monotone functions on `[lo, hi]`."""
    lo, hi = a.iv.lo, a.iv.hi
    if hi - lo <= 2.0 * math.ulp(max(abs(lo), abs(hi), 1.0)):
        return _af_from_interval(iv_out, alloc)
    fa, fb = fn(lo), fn(hi)
    alpha = (fb - fa) / (hi - lo)
    fu = fn(u_point)
    d1 = fa - alpha * lo
    d2 = fu - alpha * u_point
    zeta = 0.5 * (d1 + d2)
    # Add 4 ULPs safety pad for libm + Chebyshev rounding
    delta = _up(0.5 * abs(d1 - d2) + 4.0 * math.ulp(max(abs(fa), abs(fb), abs(fu), DBL_MIN_SUBNORMAL)), 2)
    return _af_affine_map(a, alpha, zeta, delta, iv_out, alloc)


def _af_div(a: AffineForm, b: AffineForm, alloc: _NoiseAllocator) -> AffineForm:
    iv_out = _iv_div(a.iv, b.iv)
    # Compute sound affine reciprocal 1 / b via Chebyshev on [b.lo, b.hi] (0 not in [b.lo, b.hi])
    blo, bhi = b.iv.lo, b.iv.hi
    iv_rec = _iv_div(SoundInterval(1.0, 1.0), b.iv)
    if bhi - blo <= 2.0 * math.ulp(max(abs(blo), abs(bhi), 1.0)):
        rec_af = _af_from_interval(iv_rec, alloc)
    else:
        alpha = -1.0 / (blo * bhi)
        u = math.copysign(math.sqrt(abs(blo * bhi)), blo)
        d1 = (1.0 / blo) - alpha * blo
        d2 = (1.0 / u) - alpha * u
        zeta = 0.5 * (d1 + d2)
        delta = _up(0.5 * abs(d1 - d2) + 4.0 * math.ulp(max(abs(1.0 / blo), abs(1.0 / bhi))), 2)
        rec_af = _af_affine_map(b, alpha, zeta, delta, iv_rec, alloc)
    prod = _af_mul(a, rec_af, alloc)
    prod.iv = _iv_intersect(prod.iv, iv_out)
    return prod


def _eval_affine_and_roundoff_ast(
    node: ExprNode,
    env_af: Mapping[str, AffineForm],
    env_err: Mapping[str, float],
    alloc: _NoiseAllocator,
) -> tuple[AffineForm, float]:
    """Simultaneous sound affine range enclosure AND sound IEEE-754 worst-case roundoff error bound."""
    if isinstance(node, NumNode):
        iv = _eval_interval_ast(node, {})
        af = _af_from_interval(iv, alloc)
        lit_err = abs(float(Decimal.from_float(node.value_f64) - node.value_dec))
        return af, _up(lit_err, 1) if lit_err > 0.0 else 0.0

    if isinstance(node, VarNode):
        if node.name in env_af:
            return env_af[node.name], env_err.get(node.name, 0.0)
        if node.name == "pi":
            iv = SoundInterval(_down(math.pi, 1), _up(math.pi, 1))
            return _af_from_interval(iv, alloc), _up(0.5 * math.ulp(math.pi), 1)
        if node.name == "e":
            iv = SoundInterval(_down(math.e, 1), _up(math.e, 1))
            return _af_from_interval(iv, alloc), _up(0.5 * math.ulp(math.e), 1)
        raise FloatingPointHerbieError(f"Unbound variable {node.name!r}.")

    if isinstance(node, UnaryNode):
        af, er = _eval_affine_and_roundoff_ast(node.operand, env_af, env_err, alloc)
        return _af_neg(af), er

    if isinstance(node, BinNode):
        af_l, er_l = _eval_affine_and_roundoff_ast(node.left, env_af, env_err, alloc)
        af_r, er_r = _eval_affine_and_roundoff_ast(node.right, env_af, env_err, alloc)
        iv_l = af_l.to_interval()
        iv_r = af_r.to_interval()

        if node.op in ("+", "-"):
            af_out = _af_add_sub(af_l, af_r, 1.0 if node.op == "+" else -1.0)
            iv_out = af_out.to_interval()
            prop = _add_up(er_l, er_r)
            local_u = _up(0.5 * math.ulp(_add_up(iv_out.abs_max, prop)) + 0.5 * DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if node.op == "*":
            af_out = _af_mul(af_l, af_r, alloc)
            iv_out = af_out.to_interval()
            prop = _add_up(_add_up(_mul_up(iv_r.abs_max, er_l), _mul_up(iv_l.abs_max, er_r)), _mul_up(er_l, er_r))
            local_u = _up(0.5 * math.ulp(_add_up(iv_out.abs_max, prop)) + 0.5 * DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if node.op == "/":
            af_out = _af_div(af_l, af_r, alloc)
            iv_out = af_out.to_interval()
            bmin = iv_r.abs_min
            if bmin <= er_r:
                raise FloatingPointHerbieError("Denominator roundoff envelope crosses zero; bound is unbounded.")
            denom_lo = _down(bmin - er_r, 1)
            num_hi = _add_up(_mul_up(iv_r.abs_max, er_l), _mul_up(iv_l.abs_max, er_r))
            prop = _up(num_hi / _down(bmin * denom_lo, 1), 2)
            local_u = _up(0.5 * math.ulp(_add_up(iv_out.abs_max, prop)) + 0.5 * DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if node.op == "**":
            iv_out = _iv_pow(iv_l, iv_r)
            # Small integer power optimization: x**2 via affine squaring
            if iv_r.lo == iv_r.hi and iv_r.lo == 2.0:
                af_out = _af_mul(af_l, af_l, alloc)
                af_out.iv = _iv_intersect(af_out.iv, iv_out)
                # |(x+e)^2 - x^2| <= 2|x|e + e^2
                prop = _add_up(_mul_up(2.0 * iv_l.abs_max, er_l), _mul_up(er_l, er_l))
                local_u = _up(1.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
                return af_out, _add_up(prop, local_u)
            if iv_r.lo == iv_r.hi and iv_r.lo == 3.0:
                sq = _af_mul(af_l, af_l, alloc)
                af_out = _af_mul(sq, af_l, alloc)
                af_out.iv = _iv_intersect(af_out.iv, iv_out)
                m = _add_up(iv_l.abs_max, er_l)
                prop = _mul_up(3.0 * _mul_up(m, m), er_l)
                local_u = _up(2.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
                return af_out, _add_up(prop, local_u)
            # General power via interval + derivative bound
            af_out = _af_from_interval(iv_out, alloc)
            iv_l_pad = SoundInterval(_down(iv_l.lo - er_l, 1), _up(iv_l.hi + er_l, 1))
            iv_r_pad = SoundInterval(_down(iv_r.lo - er_r, 1), _up(iv_r.hi + er_r, 1))
            iv_pad_out = _iv_pow(iv_l_pad, iv_r_pad)
            prop = max(_up(abs(iv_pad_out.hi - iv_out.hi), 1), _up(abs(iv_out.lo - iv_pad_out.lo), 1))
            local_u = _up(2.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

    if isinstance(node, CallNode):
        evals = [_eval_affine_and_roundoff_ast(a, env_af, env_err, alloc) for a in node.args]
        af0, er0 = evals[0]
        iv0 = af0.to_interval()
        fn = node.func

        if fn == "sqrt":
            iv_out = _iv_sqrt(iv0)
            if iv0.lo > 0.0:
                alpha = (math.sqrt(iv0.hi) - math.sqrt(iv0.lo)) / max(iv0.hi - iv0.lo, DBL_MIN_SUBNORMAL)
                u_pt = 1.0 / max(4.0 * alpha * alpha, DBL_MIN_SUBNORMAL)
                u_pt = min(max(u_pt, iv0.lo), iv0.hi)
                af_out = _af_chebyshev_monotone(af0, iv_out, math.sqrt, u_pt, alloc)
            else:
                af_out = _af_from_interval(iv_out, alloc)
            # |sqrt(x+e) - sqrt(x)| <= sqrt(e) when x near 0, or e / (2 sqrt(x - e)) when x > e
            if iv0.lo > er0 and iv0.lo > 0.0:
                deriv_hi = _up(0.5 / _down(math.sqrt(iv0.lo - er0), 1), 1)
                prop = _mul_up(deriv_hi, er0)
            else:
                prop = _up(math.sqrt(er0), 1) if er0 > 0.0 else 0.0
            local_u = _up(0.5 * math.ulp(_add_up(iv_out.abs_max, prop)) + 0.5 * DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if fn in ("exp", "expm1"):
            iv_out = _iv_exp(iv0) if fn == "exp" else _iv_expm1(iv0)
            py_fn = math.exp if fn == "exp" else math.expm1
            if iv0.hi > iv0.lo:
                alpha = (py_fn(iv0.hi) - py_fn(iv0.lo)) / (iv0.hi - iv0.lo)
                u_pt = min(max(math.log(max(alpha, DBL_MIN_NORMAL)), iv0.lo), iv0.hi)
                af_out = _af_chebyshev_monotone(af0, iv_out, py_fn, u_pt, alloc)
            else:
                af_out = _af_from_interval(iv_out, alloc)
            deriv_hi = _up(math.exp(_up(iv0.hi + er0, 1)), 2)
            prop = _mul_up(deriv_hi, er0)
            local_u = _up(1.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if fn in ("log", "log1p"):
            iv_out = _iv_log(iv0) if fn == "log" else _iv_log1p(iv0)
            py_fn = math.log if fn == "log" else math.log1p
            shift = 0.0 if fn == "log" else 1.0
            if iv0.lo + shift <= er0:
                raise FloatingPointHerbieError(f"Roundoff envelope for {fn} crosses domain boundary.")
            if iv0.hi > iv0.lo:
                alpha = (py_fn(iv0.hi) - py_fn(iv0.lo)) / (iv0.hi - iv0.lo)
                u_pt = min(max((1.0 / alpha) - shift, iv0.lo), iv0.hi)
                af_out = _af_chebyshev_monotone(af0, iv_out, py_fn, u_pt, alloc)
            else:
                af_out = _af_from_interval(iv_out, alloc)
            deriv_hi = _up(1.0 / _down((iv0.lo + shift) - er0, 1), 2)
            prop = _mul_up(deriv_hi, er0)
            local_u = _up(1.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if fn in ("sin", "cos"):
            iv_out = _iv_sin(iv0) if fn == "sin" else _iv_cos(iv0)
            m = 0.5 * (iv0.lo + iv0.hi)
            r = 0.5 * (iv0.hi - iv0.lo)
            if r <= 1.5:
                fm = math.sin(m) if fn == "sin" else math.cos(m)
                alpha = math.cos(m) if fn == "sin" else -math.sin(m)
                zeta = fm - alpha * m
                # Sound Lagrange remainder: |f''| <= 1 => |R(x)| <= 0.5 * r^2
                delta = _up(0.5 * r * r + 4.0 * math.ulp(max(abs(fm), 1.0)), 2)
                af_out = _af_affine_map(af0, alpha, zeta, delta, iv_out, alloc)
            else:
                af_out = _af_from_interval(iv_out, alloc)
            # |sin'(x)| <= 1, |cos'(x)| <= 1 everywhere!
            prop = er0
            local_u = _up(1.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if fn == "tan":
            iv_out = _iv_tan(iv0)
            iv_pad = SoundInterval(_down(iv0.lo - er0, 1), _up(iv0.hi + er0, 1))
            iv_tan_pad = _iv_tan(iv_pad)
            deriv_hi = _up(1.0 + iv_tan_pad.abs_max * iv_tan_pad.abs_max, 2)
            af_out = _af_from_interval(iv_out, alloc)
            prop = _mul_up(deriv_hi, er0)
            local_u = _up(1.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if fn == "abs":
            iv_out = _iv_abs(iv0)
            if iv0.lo >= 0.0:
                af_out = af0
            elif iv0.hi <= 0.0:
                af_out = _af_neg(af0)
            else:
                # Exact Chebyshev linearization of |x| on [a, b] with a < 0 < b
                alpha = (iv0.hi + iv0.lo) / (iv0.hi - iv0.lo)
                zeta = (-iv0.lo * iv0.hi) / (iv0.hi - iv0.lo)
                delta = _up(zeta + 4.0 * math.ulp(max(abs(iv0.lo), abs(iv0.hi))), 2)
                af_out = _af_affine_map(af0, alpha, zeta, delta, iv_out, alloc)
            return af_out, er0

        if fn == "hypot":
            af1, er1 = evals[1]
            iv1 = af1.to_interval()
            iv_out = _iv_hypot(iv0, iv1)
            af_out = _af_from_interval(iv_out, alloc)
            # |grad hypot| = 1 in 2-norm => |hypot(x+ex, y+ey) - hypot(x, y)| <= |ex| + |ey|
            prop = _add_up(er0, er1)
            local_u = _up(1.0 * math.ulp(_add_up(iv_out.abs_max, prop)) + DBL_MIN_SUBNORMAL, 1)
            return af_out, _add_up(prop, local_u)

        if fn in ("max", "min"):
            af1, er1 = evals[1]
            iv1 = af1.to_interval()
            if fn == "max":
                iv_out = SoundInterval(max(iv0.lo, iv1.lo), max(iv0.hi, iv1.hi))
            else:
                iv_out = SoundInterval(min(iv0.lo, iv1.lo), min(iv0.hi, iv1.hi))
            af_out = _af_from_interval(iv_out, alloc)
            return af_out, max(er0, er1)

        if fn == "pow":
            return _eval_affine_and_roundoff_ast(BinNode("**", node.args[0], node.args[1]), env_af, env_err, alloc)

    raise FloatingPointHerbieError(f"Unsupported affine AST node {type(node).__name__}.")


def interval_and_affine_rounding_bound_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Sound outward-rounded interval & Chebyshev affine range + worst-case roundoff bounds."""
    _validate_allowed_keys(
        params,
        frozenset({"expr", "boxes", "n_verify_samples", "seed", "input_roundoff_ulps"}),
        "interval_and_affine_rounding_bound",
    )
    if "expr" not in params or "boxes" not in params:
        raise FloatingPointHerbieError("Action 'interval_and_affine_rounding_bound' requires 'expr' and 'boxes'.")
    node = parse_math_expr(params["expr"])
    raw_boxes = params["boxes"]
    if not isinstance(raw_boxes, Mapping):
        raise FloatingPointHerbieError("Parameter 'boxes' must be a mapping {var: [lo, hi]}.")
    if len(raw_boxes) > MAX_VARS:
        raise FloatingPointHerbieError(f"Box variable count exceeds MAX_VARS ({MAX_VARS}).")

    n_samples = _assert_int_range(params.get("n_verify_samples", 64), 4, MAX_SAMPLES, "n_verify_samples")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
    in_ulps = _assert_int_range(params.get("input_roundoff_ulps", 0), 0, 16, "input_roundoff_ulps")

    env_iv: dict[str, SoundInterval] = {}
    env_af: dict[str, AffineForm] = {}
    env_err: dict[str, float] = {}
    alloc = _NoiseAllocator()
    for var_name, bounds in raw_boxes.items():
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise FloatingPointHerbieError(f"Box for '{var_name}' must be a 2-element list [lo, hi].")
        lo = _assert_finite_float(bounds[0], f"boxes.{var_name}[0]")
        hi = _assert_finite_float(bounds[1], f"boxes.{var_name}[1]")
        if lo > hi:
            raise FloatingPointHerbieError(f"Box for '{var_name}' has lo > hi ({lo} > {hi}).")
        iv = SoundInterval(lo, hi)
        env_iv[var_name] = iv
        env_af[var_name] = _af_from_interval(iv, alloc)
        env_err[var_name] = _up(in_ulps * math.ulp(iv.abs_max), 1) if in_ulps > 0 else 0.0

    free_vars = collect_variables(node)
    missing = free_vars - set(env_iv.keys())
    if missing:
        raise FloatingPointHerbieError(f"Missing interval boxes for variables: {sorted(missing)}.")

    # 1. Pure outward-rounded IEEE-754 interval enclosure
    iv_res = _eval_interval_ast(node, env_iv)

    # 2. Sound Chebyshev affine enclosure + worst-case floating-point roundoff bound
    af_res, max_abs_roundoff = _eval_affine_and_roundoff_ast(node, env_af, env_err, alloc)
    af_iv = af_res.to_interval()

    # Sound float64 output enclosure = affine real range enlarged by max_abs_roundoff
    f64_enclosure = SoundInterval(_down(af_iv.lo - max_abs_roundoff, 1), _up(af_iv.hi + max_abs_roundoff, 1))
    min_ulp = math.ulp(af_iv.abs_min) if af_iv.abs_min > 0.0 else DBL_MIN_SUBNORMAL
    max_ulp_bound = _up(max_abs_roundoff / max(min_ulp, DBL_MIN_SUBNORMAL), 1) if af_iv.abs_min > 0.0 else None
    max_rel_bound = _up(max_abs_roundoff / af_iv.abs_min, 1) if af_iv.abs_min > 0.0 else None

    # 3. Deterministic empirical cross-check (corners + midpoint + stratified RNG points in 80-digit Decimal)
    var_order = sorted(env_iv.keys())
    rng = np.random.default_rng(seed)
    sample_pts: list[dict[str, float]] = []
    # Corners (up to 16 corners)
    if var_order:
        n_v = len(var_order)
        if n_v <= 4:
            for mask in range(1 << n_v):
                pt = {v: (env_iv[v].hi if (mask >> bit) & 1 else env_iv[v].lo) for bit, v in enumerate(var_order)}
                sample_pts.append(pt)
        # Midpoint
        sample_pts.append({v: 0.5 * (env_iv[v].lo + env_iv[v].hi) for v in var_order})
        while len(sample_pts) < n_samples:
            pt = {}
            for v in var_order:
                u = float(rng.random())
                pt[v] = env_iv[v].lo + u * (env_iv[v].hi - env_iv[v].lo)
            sample_pts.append(pt)
        sample_pts = sample_pts[:n_samples]
    else:
        sample_pts = [{}]

    all_exact_in_iv = True
    all_exact_in_af = True
    all_f64_in_encl = True
    all_err_in_bound = True
    obs_max_abs_err = 0.0
    obs_min_exact: float | None = None
    obs_max_exact: float | None = None

    for pt in sample_pts:
        env_d = {k: Decimal.from_float(v) for k, v in pt.items()}
        ex_d = _eval_ast_fast_dec(node, env_d, DEFAULT_DEC_PREC + DEC_GUARD_DIGITS)
        f64_v, f64_st = _eval_ast_fast_f64(node, pt)
        if f64_v is None or f64_st != "ok":
            all_f64_in_encl = False
            all_err_in_bound = False
            continue
        # Compare exact Decimal against exact Decimal endpoints of intervals!
        if ex_d < Decimal.from_float(iv_res.lo) or ex_d > Decimal.from_float(iv_res.hi):
            all_exact_in_iv = False
        if ex_d < Decimal.from_float(af_iv.lo) or ex_d > Decimal.from_float(af_iv.hi):
            all_exact_in_af = False
        if f64_v < f64_enclosure.lo or f64_v > f64_enclosure.hi:
            all_f64_in_encl = False
        abs_e = abs(float(Decimal.from_float(f64_v) - ex_d))
        if abs_e > obs_max_abs_err:
            obs_max_abs_err = abs_e
        if abs_e > max_abs_roundoff:
            all_err_in_bound = False
        ex_f = _decimal_to_nearest_float64(ex_d)
        if math.isfinite(ex_f):
            obs_min_exact = ex_f if obs_min_exact is None else min(obs_min_exact, ex_f)
            obs_max_exact = ex_f if obs_max_exact is None else max(obs_max_exact, ex_f)

    iv_w = iv_res.width
    af_w = af_iv.width
    if iv_w == 0.0 and af_w == 0.0:
        tightening_ratio = 1.0
    elif af_w == 0.0:
        tightening_ratio = iv_w / DBL_MIN_SUBNORMAL if iv_w < 1e-290 else 1e16
    else:
        tightening_ratio = iv_w / af_w

    result: dict[str, Any] = {
        "expr": format_expr(node),
        "boxes": {k: [v.lo, v.hi] for k, v in env_iv.items()},
        "interval_enclosure": {"lo": iv_res.lo, "hi": iv_res.hi, "width": iv_w},
        "affine_enclosure": {
            "lo": af_iv.lo,
            "hi": af_iv.hi,
            "width": af_w,
            "center": af_res.center,
            "radius": af_res.radius(),
            "noise_symbol_count": len(af_res.terms),
        },
        "dependency_tightening_ratio": tightening_ratio,
        "float64_total_enclosure": {"lo": f64_enclosure.lo, "hi": f64_enclosure.hi},
        "worst_case_abs_roundoff_bound": max_abs_roundoff,
        "worst_case_rel_roundoff_bound": max_rel_bound,
        "worst_case_ulp_bound": max_ulp_bound,
        "empirical_verification": {
            "samples_checked": len(sample_pts),
            "observed_exact_range": [obs_min_exact, obs_max_exact],
            "observed_max_abs_roundoff_error": obs_max_abs_err,
            "all_exact_samples_in_interval": all_exact_in_iv,
            "all_exact_samples_in_affine": all_exact_in_af,
            "all_f64_samples_in_total_enclosure": all_f64_in_encl,
            "all_f64_errors_within_roundoff_bound": all_err_in_bound,
            "soundness_verified": all_exact_in_iv and all_exact_in_af and all_f64_in_encl and all_err_in_bound,
        },
    }
    return {
        "ok": True,
        "action": "interval_and_affine_rounding_bound",
        "schema_version": SCHEMA_VERSION,
        "result": result,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Exact EFTs (TwoSum, TwoProd) & Compensated Summation / Dot Product (Action 4)
# ---------------------------------------------------------------------------


def two_sum(a: float, b: float) -> tuple[float, float]:
    """Knuth (1969) 6-flop Error-Free Transformation: `s + e == a + b` identically over R."""
    s = a + b
    b_virt = s - a
    a_virt = s - b_virt
    b_err = b - b_virt
    a_err = a - a_virt
    e = a_err + b_err
    return s, e


def fast_two_sum(a: float, b: float) -> tuple[float, float]:
    """Dekker (1971) 3-flop EFT requiring `|a| >= |b|`: `s + e == a + b` identically over R."""
    if abs(b) > abs(a):
        a, b = b, a
    s = a + b
    e = b - (s - a)
    return s, e


def _veltkamp_split(a: float) -> tuple[float, float]:
    """Veltkamp (1968) exact 26+26-bit significand split with overflow-safe binary scaling."""
    if abs(a) > VELTKAMP_LARGE_THRESH:
        a_sc = a * VELTKAMP_SCALE_DOWN
        c = VELTKAMP_SPLIT_FACTOR * a_sc
        hi_sc = c - (c - a_sc)
        lo_sc = a_sc - hi_sc
        return hi_sc * VELTKAMP_SCALE_UP, lo_sc * VELTKAMP_SCALE_UP
    c = VELTKAMP_SPLIT_FACTOR * a
    hi = c - (c - a)
    lo = a - hi
    return hi, lo


def two_prod(a: float, b: float) -> tuple[float, float]:
    """Dekker-Veltkamp (1971) Error-Free Transformation: `p + e == a * b` identically over R
    (assuming no overflow and |a * b| >= 2^-969, the IEEE-754 Boldo-Melquiond exactness bound).
    """
    p = a * b
    if not math.isfinite(p):
        raise FloatingPointHerbieError("TwoProd product overflowed binary64.")
    if a == 0.0 or b == 0.0:
        return 0.0, 0.0
    # Prevent intermediate overflow OR spurious subnormal underflow during Veltkamp splitting
    # via bit-exact power-of-2 scaling (zero rounding error).
    if abs(a) > 1e150 or abs(b) > 1e150 or abs(a) < 1e-280 or abs(b) < 1e-280:
        sa_exp = -28 if abs(a) > 1e150 else (56 if abs(a) < 1e-280 else 0)
        sb_exp = -28 if abs(b) > 1e150 else (56 if abs(b) < 1e-280 else 0)
        a_sc = math.ldexp(a, sa_exp)
        b_sc = math.ldexp(b, sb_exp)
        ah, al = _veltkamp_split(a_sc)
        bh, bl = _veltkamp_split(b_sc)
        p_sc = math.ldexp(p, sa_exp + sb_exp)
        e_sc = ((ah * bh - p_sc) + ah * bl + al * bh) + al * bl
        e = math.ldexp(e_sc, -(sa_exp + sb_exp))
        if not math.isfinite(e):
            e = math.fma(a, b, -p)
        return p, e
    a_hi, a_lo = _veltkamp_split(a)
    b_hi, b_lo = _veltkamp_split(b)
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    if not math.isfinite(e):
        e = math.fma(a, b, -p)
    return p, e


def naive_sum(xs: Sequence[float]) -> float:
    s = 0.0
    for x in xs:
        s += x
    return s


def kahan_sum(xs: Sequence[float]) -> float:
    s = 0.0
    c = 0.0
    for x in xs:
        y = x - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def neumaier_sum(xs: Sequence[float]) -> float:
    """Neumaier (1974) improved Kahan-Babuska compensated summation."""
    s = 0.0
    c = 0.0
    for x in xs:
        t = s + x
        if abs(s) >= abs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    return s + c


def oro_sum2(xs: Sequence[float]) -> float:
    """Ogita-Rump-Oishi (2005) Algorithm 4.4 `Sum2` (2-fold EFT via TwoSum)."""
    if not xs:
        return 0.0
    p = xs[0]
    s = 0.0
    for i in range(1, len(xs)):
        p, q = two_sum(p, xs[i])
        s += q
    return p + s


def oro_sumk(xs: Sequence[float], k: int = 3) -> float:
    """Ogita-Rump-Oishi (2005) Algorithm 4.8 `SumK` (K-fold cascaded EFT VecSum)."""
    if not xs:
        return 0.0
    p = list(xs)
    n = len(p)
    for _ in range(max(1, k - 1)):
        for i in range(1, n):
            p[i], p[i - 1] = two_sum(p[i], p[i - 1])
    # Final compensated accumulation (Neumaier on reduced vector)
    return neumaier_sum(p)


def naive_dot(xs: Sequence[float], ys: Sequence[float]) -> float:
    s = 0.0
    for x, y in zip(xs, ys):
        s += x * y
    return s


def oro_dot2(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Ogita-Rump-Oishi (2005) Algorithm 5.3 `Dot2` (TwoProd + TwoSum)."""
    if not xs:
        return 0.0
    p, s = two_prod(xs[0], ys[0])
    for i in range(1, len(xs)):
        h, r = two_prod(xs[i], ys[i])
        p, q = two_sum(p, h)
        s = s + (q + r)
    return p + s


def oro_dotk(xs: Sequence[float], ys: Sequence[float], k: int = 4) -> float:
    """Ogita-Rump-Oishi (2005) Algorithm 5.10 `DotK` (exact TwoProd expansion + K-fold SumK)."""
    if not xs:
        return 0.0
    r_terms: list[float] = []
    for x, y in zip(xs, ys):
        p, e = two_prod(x, y)
        r_terms.append(p)
        if e != 0.0:
            r_terms.append(e)
    return oro_sumk(r_terms, k=k)


def _exact_fraction_to_nearest_f64(q: Fraction) -> float:
    """Convert exact Fraction to nearest-even binary64 via high-precision Decimal."""
    if q == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 100
        d = Decimal(q.numerator) / Decimal(q.denominator)
    return _decimal_to_nearest_float64(d)


def _eval_against_exact_fraction(approx: float, exact_q: Fraction) -> dict[str, Any]:
    exact_rn = _exact_fraction_to_nearest_f64(exact_q)
    if not math.isfinite(approx):
        return {
            "value": None,
            "overflow": True,
            "ulp_distance": None,
            "relative_error": 1.0,
            "absolute_error": None,
            "correct_decimal_digits": 0.0,
        }
    approx_q = Fraction(approx)
    abs_err_q = abs(approx_q - exact_q)
    if exact_q == 0:
        rel_err_f = 0.0 if approx_q == 0 else 1.0
    else:
        rel_err_q = abs_err_q / abs(exact_q)
        rel_err_f = _exact_fraction_to_nearest_f64(rel_err_q)
        if not math.isfinite(rel_err_f):
            rel_err_f = DBL_MAX
    abs_err_f = _exact_fraction_to_nearest_f64(abs_err_q)
    if not math.isfinite(abs_err_f):
        abs_err_f = DBL_MAX
    ulp_dist = exact_ulp_distance(approx, exact_rn) if math.isfinite(exact_rn) else None
    if rel_err_f == 0.0:
        digits = 15.95459
    elif rel_err_f >= 1.0:
        digits = 0.0
    else:
        digits = min(15.95459, max(0.0, -math.log10(rel_err_f)))
    return {
        "value": 0.0 if approx == 0.0 else approx,
        "overflow": False,
        "ulp_distance": ulp_dist,
        "relative_error": rel_err_f,
        "absolute_error": abs_err_f,
        "correct_decimal_digits": round(digits, 4),
    }


def _run_compensated_summation(xs: Sequence[float], k_fold: int = 3) -> dict[str, Any]:
    exact_sum = sum((Fraction(x) for x in xs), Fraction(0))
    exact_abs_sum = sum((abs(Fraction(x)) for x in xs), Fraction(0))
    if exact_sum == 0:
        cond = DBL_MAX if exact_abs_sum > 0 else 1.0
    else:
        cond_q = exact_abs_sum / abs(exact_sum)
        cond_f = _exact_fraction_to_nearest_f64(cond_q)
        cond = cond_f if math.isfinite(cond_f) else DBL_MAX

    # Independent verification of Knuth TwoSum EFT exactness on sampled pairs
    eft_checked = 0
    eft_exact = 0
    step = max(1, len(xs) // 32)
    running = xs[0] if xs else 0.0
    for i in range(1, len(xs), step):
        s, e = two_sum(running, xs[i])
        eft_checked += 1
        if math.isfinite(s) and math.isfinite(e) and (Fraction(s) + Fraction(e) == Fraction(running) + Fraction(xs[i])):
            eft_exact += 1
        running = s

    m_naive = _eval_against_exact_fraction(naive_sum(xs), exact_sum)
    m_kahan = _eval_against_exact_fraction(kahan_sum(xs), exact_sum)
    m_neumaier = _eval_against_exact_fraction(neumaier_sum(xs), exact_sum)
    m_sum2 = _eval_against_exact_fraction(oro_sum2(xs), exact_sum)
    m_sumk = _eval_against_exact_fraction(oro_sumk(xs, k=k_fold), exact_sum)

    best_digits = max(
        m_kahan["correct_decimal_digits"],
        m_neumaier["correct_decimal_digits"],
        m_sum2["correct_decimal_digits"],
        m_sumk["correct_decimal_digits"],
    )
    digits_recovered = round(best_digits - m_naive["correct_decimal_digits"], 4)

    with localcontext() as ctx:
        ctx.prec = DEFAULT_DEC_PREC
        ex_dec_str = str(Decimal(exact_sum.numerator) / Decimal(exact_sum.denominator)) if exact_sum != 0 else "0"

    return {
        "operation": "sum",
        "length": len(xs),
        "k_fold": k_fold,
        "condition_number": cond,
        "exact_fraction_sum": str(exact_sum.numerator) if exact_sum.denominator == 1 else f"{exact_sum.numerator}/{exact_sum.denominator}",
        "exact_decimal_80": ex_dec_str,
        "exact_nearest_f64": _exact_fraction_to_nearest_f64(exact_sum),
        "eft_twosum_identities_verified": f"{eft_exact}/{eft_checked}",
        "eft_all_exact": eft_exact == eft_checked,
        "digits_recovered_over_naive": digits_recovered,
        "methods": {
            "naive": m_naive,
            "kahan": m_kahan,
            "neumaier": m_neumaier,
            "oro_sum2": m_sum2,
            "oro_sumk": m_sumk,
        },
    }


def _run_compensated_dot(xs: Sequence[float], ys: Sequence[float], k_fold: int = 4) -> dict[str, Any]:
    exact_dot = sum((Fraction(x) * Fraction(y) for x, y in zip(xs, ys)), Fraction(0))
    exact_abs_dot = sum((abs(Fraction(x) * Fraction(y)) for x, y in zip(xs, ys)), Fraction(0))
    if exact_dot == 0:
        cond = DBL_MAX if exact_abs_dot > 0 else 1.0
    else:
        cond_q = exact_abs_dot / abs(exact_dot)
        cond_f = _exact_fraction_to_nearest_f64(cond_q)
        cond = cond_f if math.isfinite(cond_f) else DBL_MAX

    # Independent verification of Dekker-Veltkamp TwoProd EFT exactness on pairs
    eft_checked = 0
    eft_exact = 0
    step = max(1, len(xs) // 32)
    for i in range(0, len(xs), step):
        p, e = two_prod(xs[i], ys[i])
        eft_checked += 1
        if math.isfinite(p) and math.isfinite(e) and (Fraction(p) + Fraction(e) == Fraction(xs[i]) * Fraction(ys[i])):
            eft_exact += 1

    m_naive = _eval_against_exact_fraction(naive_dot(xs, ys), exact_dot)
    m_dot2 = _eval_against_exact_fraction(oro_dot2(xs, ys), exact_dot)
    m_dotk = _eval_against_exact_fraction(oro_dotk(xs, ys, k=k_fold), exact_dot)

    best_digits = max(m_dot2["correct_decimal_digits"], m_dotk["correct_decimal_digits"])
    digits_recovered = round(best_digits - m_naive["correct_decimal_digits"], 4)

    with localcontext() as ctx:
        ctx.prec = DEFAULT_DEC_PREC
        ex_dec_str = str(Decimal(exact_dot.numerator) / Decimal(exact_dot.denominator)) if exact_dot != 0 else "0"

    return {
        "operation": "dot",
        "length": len(xs),
        "k_fold": k_fold,
        "condition_number": cond,
        "exact_fraction_dot": str(exact_dot.numerator) if exact_dot.denominator == 1 else f"{exact_dot.numerator}/{exact_dot.denominator}",
        "exact_decimal_80": ex_dec_str,
        "exact_nearest_f64": _exact_fraction_to_nearest_f64(exact_dot),
        "eft_twoprod_identities_verified": f"{eft_exact}/{eft_checked}",
        "eft_all_exact": eft_exact == eft_checked,
        "digits_recovered_over_naive": digits_recovered,
        "methods": {
            "naive": m_naive,
            "oro_dot2": m_dot2,
            "oro_dotk": m_dotk,
        },
    }


def generate_ill_conditioned_vector_pair(
    n: int,
    target_cond: float = 1e16,
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[list[float], list[float]]:
    """Deterministic Ogita-Rump-Oishi style ill-conditioned dot-product generator with cond >= target_cond.

    Places large positive products first, followed by O(1) exact signal terms (absorbed into the
    large running sum by naive float64 dot product), followed by exact cancelling negative products.
    """
    if n < 4:
        raise FloatingPointHerbieError("generate_ill_conditioned_vector_pair requires n >= 4.")
    rng = np.random.default_rng(seed)
    n_pairs = max(1, (n - 2) // 2)
    # Scale each pair's product ~ target_cond / n_pairs so sum |x_i y_i| / |sum x_i y_i| >= target_cond
    per_pair_prod = max(target_cond, 1e4) * 4.0 / max(1, n_pairs)
    scale = math.sqrt(per_pair_prod)
    pos_x: list[float] = []
    pos_y: list[float] = []
    neg_x: list[float] = []
    neg_y: list[float] = []
    for _ in range(n_pairs):
        v = float(rng.uniform(0.75, 1.75)) * scale
        u = float(rng.uniform(0.75, 1.75)) * scale
        pos_x.append(v)
        pos_y.append(u)
        neg_x.append(-v)
        neg_y.append(u)
    xs = pos_x + [1.0, 1.0] + neg_x
    ys = pos_y + [math.pi, math.e] + neg_y
    if len(xs) < n:
        xs.append(0.5)
        ys.append(1.0)
    return xs[:n], ys[:n]


def compensated_summation_and_dot_oracle_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact EFT TwoSum/TwoProd & Kahan/Neumaier/ORO SumK/DotK certified vs Fraction."""
    _validate_allowed_keys(
        params,
        frozenset({"x", "y", "operation", "k_fold", "verify_eft_pairs"}),
        "compensated_summation_and_dot_oracle",
    )
    if "verify_eft_pairs" in params and params["verify_eft_pairs"] is not None:
        raw_pairs = params["verify_eft_pairs"]
        if not isinstance(raw_pairs, list) or not raw_pairs or len(raw_pairs) > 256:
            raise FloatingPointHerbieError("Parameter 'verify_eft_pairs' must be a non-empty list of <= 256 [a, b] pairs.")
        pair_reports: list[dict[str, Any]] = []
        all_ok = True
        for idx, pair in enumerate(raw_pairs):
            if not isinstance(pair, list) or len(pair) != 2:
                raise FloatingPointHerbieError(f"verify_eft_pairs[{idx}] must be [a, b].")
            a = _assert_finite_float(pair[0], f"verify_eft_pairs[{idx}][0]")
            b = _assert_finite_float(pair[1], f"verify_eft_pairs[{idx}][1]")
            s, es = two_sum(a, b)
            p, ep = two_prod(a, b)
            ts_ok = Fraction(s) + Fraction(es) == Fraction(a) + Fraction(b)
            tp_ok = Fraction(p) + Fraction(ep) == Fraction(a) * Fraction(b)
            all_ok = all_ok and ts_ok and tp_ok
            pair_reports.append({
                "a": a,
                "b": b,
                "two_sum": {"s": s, "e": es, "exact_fraction_identity": ts_ok},
                "two_prod": {"p": p, "e": ep, "exact_fraction_identity": tp_ok},
            })
        return {
            "ok": True,
            "action": "compensated_summation_and_dot_oracle",
            "schema_version": SCHEMA_VERSION,
            "result": {
                "operation": "verify_eft_pairs",
                "pairs_verified": len(pair_reports),
                "all_eft_identities_exact": all_ok,
                "pairs": pair_reports,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    if "x" not in params:
        raise FloatingPointHerbieError("Action 'compensated_summation_and_dot_oracle' requires 'x' (or 'verify_eft_pairs').")
    raw_x = params["x"]
    if not isinstance(raw_x, list) or not raw_x:
        raise FloatingPointHerbieError("Parameter 'x' must be a non-empty list of finite numbers.")
    if len(raw_x) > MAX_VECTOR_LEN:
        raise FloatingPointHerbieError(f"Vector 'x' length {len(raw_x)} exceeds MAX_VECTOR_LEN ({MAX_VECTOR_LEN}).")
    xs = [_assert_finite_float(v, f"x[{i}]") for i, v in enumerate(raw_x)]

    has_y = "y" in params and params["y"] is not None
    op = params.get("operation", "dot" if has_y else "sum")
    if op not in ("sum", "dot"):
        raise FloatingPointHerbieError(f"Unsupported operation {op!r}; expected 'sum' or 'dot'.")
    k_fold = _assert_int_range(params.get("k_fold", 4 if op == "dot" else 3), 2, 8, "k_fold")

    if op == "dot":
        if not has_y:
            raise FloatingPointHerbieError("Dot product mode requires both 'x' and 'y'.")
        raw_y = params["y"]
        if not isinstance(raw_y, list) or len(raw_y) != len(xs):
            raise FloatingPointHerbieError("Parameter 'y' must be a list with the same length as 'x'.")
        ys = [_assert_finite_float(v, f"y[{i}]") for i, v in enumerate(raw_y)]
        res = _run_compensated_dot(xs, ys, k_fold=k_fold)
    else:
        res = _run_compensated_summation(xs, k_fold=k_fold)

    return {
        "ok": True,
        "action": "compensated_summation_and_dot_oracle",
        "schema_version": SCHEMA_VERSION,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 8. Subnormal / Overflow Bit Decomposition & Wilkinson / Matrix Conditioning (Action 5)
# ---------------------------------------------------------------------------


def _expand_roots_to_exact_poly(roots: Sequence[float]) -> list[Fraction]:
    """Expand monic polynomial prod_{r in roots} (x - r) in exact Fraction coefficients [c_0, ..., c_n]."""
    coeffs: list[Fraction] = [Fraction(1)]
    for r in roots:
        rq = Fraction(r)
        new_c = [Fraction(0)] * (len(coeffs) + 1)
        for i, c in enumerate(coeffs):
            new_c[i] -= c * rq
            new_c[i + 1] += c
        coeffs = new_c
    return coeffs


def _audit_wilkinson_polynomial(
    coeffs_q: list[Fraction],
    known_roots: list[float] | None = None,
    perturbation_rel: float = 1e-10,
) -> dict[str, Any]:
    """Exact 80-digit Wilkinson root condition number audit for p(x) = sum_{k=0}^n c_k x^k."""
    # Trim leading zeros
    while len(coeffs_q) > 1 and coeffs_q[-1] == 0:
        coeffs_q.pop()
    deg = len(coeffs_q) - 1
    if deg < 1:
        raise FloatingPointHerbieError("Polynomial degree must be >= 1 for conditioning audit.")
    if deg > MAX_POLY_DEGREE:
        raise FloatingPointHerbieError(f"Polynomial degree {deg} exceeds MAX_POLY_DEGREE ({MAX_POLY_DEGREE}).")

    # Determine roots if not provided (via companion matrix eigenvalues in float64)
    if known_roots is None:
        c_hi = float(coeffs_q[-1])
        monic = [float(c) / c_hi for c in coeffs_q]
        comp = np.zeros((deg, deg), dtype=np.float64)
        for i in range(1, deg):
            comp[i, i - 1] = 1.0
        for i in range(deg):
            comp[i, deg - 1] = -monic[i]
        eigs = np.linalg.eigvals(comp)
        roots_to_audit = sorted(float(ev.real) for ev in eigs if abs(ev.imag) < 1e-6)
        if not roots_to_audit:
            roots_to_audit = [float(ev.real) for ev in eigs]
    else:
        roots_to_audit = list(known_roots)

    work_prec = DEFAULT_DEC_PREC + DEC_GUARD_DIGITS
    with localcontext() as ctx:
        ctx.prec = work_prec
        c_dec = [Decimal(q.numerator) / Decimal(q.denominator) for q in coeffs_q]
        # Derivative coefficients p'(x) = sum_{j=1}^n j * c_j * x^{j-1}
        dp_dec = [Decimal(j) * c_dec[j] for j in range(1, deg + 1)]

        root_reports: list[dict[str, Any]] = []
        max_kappa = 0.0
        worst_root_info: dict[str, Any] | None = None

        for r in roots_to_audit:
            rd = Decimal.from_float(r)
            # Evaluate p'(r) via Horner
            dp_val = Decimal(0)
            for c in reversed(dp_dec):
                dp_val = dp_val * rd + c
            # Evaluate p_tilde(|r|) = sum |c_j| |r|^j
            abs_r = abs(rd)
            ptilde = Decimal(0)
            max_term_kappa = Decimal(0)
            worst_j = 0
            r_pow = Decimal(1)
            for j in range(deg + 1):
                term = abs(c_dec[j]) * r_pow
                ptilde += term
                if dp_val != 0:
                    if abs_r > 0:
                        kj = term / (abs_r * abs(dp_val))
                    else:
                        kj = abs(c_dec[j]) / abs(dp_val) if j == 0 else Decimal(0)
                    if kj > max_term_kappa:
                        max_term_kappa = kj
                        worst_j = j
                r_pow *= abs_r

            if dp_val == 0:
                kappa_comp_f = DBL_MAX
                multiple_root = True
            else:
                multiple_root = False
                if abs_r > 0:
                    kappa_dec = ptilde / (abs_r * abs(dp_val))
                else:
                    kappa_dec = abs(c_dec[0]) / abs(dp_val) if c_dec[0] != 0 else Decimal(1) / abs(dp_val)
                kf = _decimal_to_nearest_float64(kappa_dec)
                kappa_comp_f = kf if math.isfinite(kf) else DBL_MAX

            bits_risk = min(53.0, max(0.0, math.log2(kappa_comp_f))) if kappa_comp_f > 1.0 else 0.0
            first_order_shift = min(DBL_MAX, kappa_comp_f * perturbation_rel * max(abs(r), 1.0))

            entry = {
                "root": r,
                "multiple_root_suspected": multiple_root,
                "componentwise_condition_number": kappa_comp_f,
                "most_sensitive_coeff_index": worst_j,
                "bits_at_risk": round(bits_risk, 4),
                "predicted_shift_for_rel_perturbation": first_order_shift,
            }
            root_reports.append(entry)
            if kappa_comp_f > max_kappa:
                max_kappa = kappa_comp_f
                worst_root_info = entry

    recs: list[str] = []
    if max_kappa > 1e8:
        recs.append(
            "Severe monomial-basis Wilkinson ill-conditioning detected (kappa > 1e8). "
            "Affine-map root domain to [-1, 1] and switch from power basis x^k to orthogonal Chebyshev basis T_k(x)."
        )
        recs.append("Store/solve polynomial in factored root form or higher precision (Decimal/quad) instead of expanded monomials.")
    elif max_kappa > 1e3:
        recs.append("Moderate root sensitivity; consider domain centering/scaling and Chebyshev representation.")
    else:
        recs.append("Polynomial roots are well-conditioned in the monomial basis.")

    return {
        "degree": deg,
        "perturbation_rel": perturbation_rel,
        "max_root_condition_number": max_kappa,
        "max_bits_at_risk": round(min(53.0, max(0.0, math.log2(max_kappa))), 4) if max_kappa > 1.0 else 0.0,
        "most_sensitive_root": worst_root_info,
        "roots": root_reports,
        "recommendations": recs,
    }


def _audit_matrix_conditioning(matrix_rows: list[list[float]]) -> dict[str, Any]:
    """SVD + Skeel conditioning audit with bit-exact power-of-2 Ruiz equilibration."""
    a = np.asarray(matrix_rows, dtype=np.float64)
    m, n = a.shape
    svals = np.linalg.svd(a, compute_uv=False)
    smax = float(svals[0]) if len(svals) else 0.0
    smin = float(svals[-1]) if len(svals) else 0.0
    is_singular = smin == 0.0 or (smax > 0.0 and smin / smax < 1e-16)
    cond_2 = (smax / smin) if (smin > 0.0 and math.isfinite(smax / smin)) else DBL_MAX

    # Bit-exact power-of-2 alternating Ruiz equilibration: D_r A D_c where D_r, D_c are exact 2^k (0 ULP rounding!)
    eq_a = a.copy()
    row_exp = np.zeros(m, dtype=np.int64)
    col_exp = np.zeros(n, dtype=np.int64)
    for _ in range(12):
        changed = False
        r_norms = np.max(np.abs(eq_a), axis=1)
        for i in range(m):
            if r_norms[i] > 0.0:
                _, e = math.frexp(float(r_norms[i]))
                shift = -(e - 1)
                if shift != 0:
                    eq_a[i, :] = np.ldexp(eq_a[i, :], shift)
                    row_exp[i] += shift
                    changed = True
        c_norms = np.max(np.abs(eq_a), axis=0)
        for j in range(n):
            if c_norms[j] > 0.0:
                _, e = math.frexp(float(c_norms[j]))
                shift = -(e - 1)
                if shift != 0:
                    eq_a[:, j] = np.ldexp(eq_a[:, j], shift)
                    col_exp[j] += shift
                    changed = True
        if not changed:
            break

    eq_svals = np.linalg.svd(eq_a, compute_uv=False)
    eq_smax = float(eq_svals[0]) if len(eq_svals) else 0.0
    eq_smin = float(eq_svals[-1]) if len(eq_svals) else 0.0
    eq_cond_2 = (eq_smax / eq_smin) if (eq_smin > 0.0 and math.isfinite(eq_smax / eq_smin)) else DBL_MAX

    # Skeel componentwise condition number || |A^-1| |A| ||_inf for square invertible matrices
    skeel_cond: float | None = None
    if m == n and smin > 0.0 and cond_2 < 1e15:
        try:
            a_inv = np.linalg.inv(a)
            skeel_val = float(np.max(np.sum(np.abs(a_inv) @ np.abs(a), axis=1)))
            if math.isfinite(skeel_val):
                skeel_cond = skeel_val
        except np.linalg.LinAlgError:
            skeel_cond = None

    improv = (cond_2 / eq_cond_2) if (eq_cond_2 > 0.0 and math.isfinite(cond_2 / eq_cond_2)) else 1.0
    bits_lost = round(min(53.0, max(0.0, math.log2(cond_2))), 4) if cond_2 > 1.0 else 0.0
    eq_bits_lost = round(min(53.0, max(0.0, math.log2(eq_cond_2))), 4) if eq_cond_2 > 1.0 else 0.0

    recs: list[str] = []
    if improv > 10.0:
        recs.append(
            f"Bit-exact power-of-2 Ruiz equilibration reduced cond_2 by {improv:.2e}x "
            f"(from {cond_2:.3e} to {eq_cond_2:.3e}) with ZERO rounding error."
        )
    if cond_2 > 1e8:
        recs.append("Severely ill-conditioned matrix (cond_2 > 1e8): avoid normal equations A^T A (squares cond_2); use Householder QR/SVD + compensated EFT iterative refinement.")
    elif cond_2 > 1e4:
        recs.append("Moderately ill-conditioned matrix: prefer pivoted QR/SVD and monitor residual ||Ax - b|| / (||A|| ||x||).")
    else:
        recs.append("Well-conditioned matrix in float64.")

    return {
        "shape": [m, n],
        "sigma_max": smax,
        "sigma_min": smin,
        "numerically_singular": is_singular,
        "cond_2": cond_2,
        "skeel_condition_number": skeel_cond,
        "estimated_bits_lost": bits_lost,
        "power_of_2_equilibrated_cond_2": eq_cond_2,
        "equilibrated_bits_lost": eq_bits_lost,
        "equilibration_improvement_factor": improv,
        "row_power_of_2_shifts": [int(x) for x in row_exp],
        "col_power_of_2_shifts": [int(x) for x in col_exp],
        "recommendations": recs,
    }


def subnormal_overflow_and_conditioning_diagnosis_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: IEEE-754 binary64 bit decomposition, Wilkinson polynomial & matrix conditioning audit."""
    _validate_allowed_keys(
        params,
        frozenset({"values", "hex_bits", "poly_coeffs", "poly_roots", "perturbation_rel", "matrix"}),
        "subnormal_overflow_and_conditioning_diagnosis",
    )
    has_any = any(
        params.get(k) is not None for k in ("values", "hex_bits", "poly_coeffs", "poly_roots", "matrix")
    )
    if not has_any:
        raise FloatingPointHerbieError(
            "Provide at least one of 'values', 'hex_bits', 'poly_coeffs', 'poly_roots', or 'matrix'."
        )

    res: dict[str, Any] = {}

    if params.get("values") is not None:
        raw_vals = params["values"]
        if not isinstance(raw_vals, list) or not raw_vals or len(raw_vals) > MAX_DIAG_VALUES:
            raise FloatingPointHerbieError(f"Parameter 'values' must be a non-empty list of <= {MAX_DIAG_VALUES} numbers.")
        decomps: list[dict[str, Any]] = []
        subnormal_cnt = 0
        near_ovf_cnt = 0
        near_udf_cnt = 0
        for idx, v in enumerate(raw_vals):
            fv, _ = _parse_finite_float_or_str(v, f"values[{idx}]")
            # Preserve exact -0.0 when passed as string "-0.0"
            if isinstance(v, str) and v.strip().startswith("-") and fv == 0.0:
                fv = -0.0
            d = decompose_ieee754_binary64(fv)
            if d["is_subnormal"]:
                subnormal_cnt += 1
            if d["is_near_overflow"]:
                near_ovf_cnt += 1
            if d["is_near_underflow"]:
                near_udf_cnt += 1
            decomps.append(d)
        res["ieee754_decompositions"] = decomps
        res["ieee754_summary"] = {
            "count": len(decomps),
            "subnormal_count": subnormal_cnt,
            "near_overflow_count": near_ovf_cnt,
            "near_underflow_count": near_udf_cnt,
        }

    if params.get("hex_bits") is not None:
        raw_hex = params["hex_bits"]
        if not isinstance(raw_hex, list) or not raw_hex or len(raw_hex) > MAX_DIAG_VALUES:
            raise FloatingPointHerbieError(f"Parameter 'hex_bits' must be a non-empty list of <= {MAX_DIAG_VALUES} 64-bit hex strings.")
        hex_decomps: list[dict[str, Any]] = []
        for idx, h in enumerate(raw_hex):
            if not isinstance(h, str) or len(h.strip()) > 20:
                raise FloatingPointHerbieError(f"hex_bits[{idx}] must be a 64-bit hex string like '0x7ff0000000000000'.")
            try:
                bits_val = int(h.strip(), 16)
            except ValueError as exc:
                raise FloatingPointHerbieError(f"Invalid hex bit pattern in hex_bits[{idx}]: {h!r}.") from exc
            if bits_val < 0 or bits_val > 0xFFFFFFFFFFFFFFFF:
                raise FloatingPointHerbieError(f"hex_bits[{idx}] out of 64-bit unsigned range.")
            hex_decomps.append(decompose_ieee754_binary64(bits_val, is_raw_bits=True))
        res["hex_bit_decompositions"] = hex_decomps

    if params.get("poly_roots") is not None or params.get("poly_coeffs") is not None:
        if params.get("poly_roots") is not None and params.get("poly_coeffs") is not None:
            raise FloatingPointHerbieError("Provide either 'poly_roots' or 'poly_coeffs', not both.")
        pert = _assert_finite_float(params.get("perturbation_rel", 1e-10), "perturbation_rel")
        if pert <= 0.0 or pert > 1.0:
            raise FloatingPointHerbieError("Parameter 'perturbation_rel' must be in (0, 1].")
        if params.get("poly_roots") is not None:
            raw_r = params["poly_roots"]
            if not isinstance(raw_r, list) or not raw_r or len(raw_r) > MAX_POLY_DEGREE:
                raise FloatingPointHerbieError(f"Parameter 'poly_roots' must be a non-empty list of <= {MAX_POLY_DEGREE} roots.")
            roots_f = [_assert_finite_float(r, f"poly_roots[{i}]") for i, r in enumerate(raw_r)]
            coeffs_q = _expand_roots_to_exact_poly(roots_f)
            res["wilkinson_polynomial_audit"] = _audit_wilkinson_polynomial(coeffs_q, known_roots=roots_f, perturbation_rel=pert)
        else:
            raw_c = params["poly_coeffs"]
            if not isinstance(raw_c, list) or len(raw_c) < 2 or len(raw_c) > MAX_POLY_DEGREE + 1:
                raise FloatingPointHerbieError(f"Parameter 'poly_coeffs' must have length in [2, {MAX_POLY_DEGREE + 1}].")
            coeffs_q = [Fraction(_assert_finite_float(c, f"poly_coeffs[{i}]")) for i, c in enumerate(raw_c)]
            res["wilkinson_polynomial_audit"] = _audit_wilkinson_polynomial(coeffs_q, known_roots=None, perturbation_rel=pert)

    if params.get("matrix") is not None:
        raw_m = params["matrix"]
        if not isinstance(raw_m, list) or not raw_m or len(raw_m) > MAX_MATRIX_DIM:
            raise FloatingPointHerbieError(f"Parameter 'matrix' must be a non-empty 2D list with <= {MAX_MATRIX_DIM} rows.")
        ncols = None
        mat_f: list[list[float]] = []
        for r_idx, row in enumerate(raw_m):
            if not isinstance(row, list) or not row or len(row) > MAX_MATRIX_DIM:
                raise FloatingPointHerbieError(f"matrix[{r_idx}] must be a non-empty list of <= {MAX_MATRIX_DIM} numbers.")
            if ncols is None:
                ncols = len(row)
            elif len(row) != ncols:
                raise FloatingPointHerbieError("All matrix rows must have identical length.")
            mat_f.append([_assert_finite_float(v, f"matrix[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
        res["matrix_conditioning_audit"] = _audit_matrix_conditioning(mat_f)

    return {
        "ok": True,
        "action": "subnormal_overflow_and_conditioning_diagnosis",
        "schema_version": SCHEMA_VERSION,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 9. OpenAI Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Tool #138 / Super-Engine #92: Herbie Floating-Point ULP Error-Bound, "
                "Catastrophic Cancellation Analyzer & Algebraically Verified Rewriter Oracle. "
                "Computes exact IEEE-754 binary64 bit-integer ULP distances against 80-digit Decimal "
                "ground truth, pinpoints catastrophic cancellation subexpressions, synthesizes and "
                "certifies Herbie algebraic rewrites (conjugate rationalization, half-angle, expm1, "
                "log1p, Citardauq quadratics, LogSumExp, hypot, Kahan-Neumaier), proves sound "
                "outward-rounded interval & affine-form rounding bounds, certifies EFT TwoSum/TwoProd "
                "compensated summation/dot products vs exact Fraction, and diagnoses subnormals, "
                "overflows, Wilkinson polynomials, and matrix conditioning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Floating-point Herbie oracle action to execute.",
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


FLOATING_POINT_HERBIE_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = FLOATING_POINT_HERBIE_SCHEMA
TOOL_SCHEMA: dict[str, Any] = FLOATING_POINT_HERBIE_SCHEMA


# ---------------------------------------------------------------------------
# 10. 15-Invariant Self-Certification & Tamper-Evident SHA-256 Receipt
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


def certify_floating_point_herbie_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 15 real-world floating-point Herbie invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Exact IEEE-754 bit-integer ULP bijection & catastrophic cancellation pinpointing
    ulp_zero_neg = exact_ulp_distance(0.0, -0.0)
    ulp_sub_norm = exact_ulp_distance(math.nextafter(DBL_MIN_NORMAL, 0.0), DBL_MIN_NORMAL)
    ulp_pow2 = exact_ulp_distance(math.nextafter(2.0, 0.0), 2.0)
    ulp_signed_sub = exact_ulp_distance(-DBL_MIN_SUBNORMAL, DBL_MIN_SUBNORMAL)
    audit_sqrt = ieee754_ulp_and_cancellation_audit_action(
        {"expr": "sqrt(x + 1) - sqrt(x)", "variables": {"x": 1e16}}
    )["result"]
    inv01 = (
        ulp_zero_neg == 0
        and ulp_sub_norm == 1
        and ulp_pow2 == 1
        and ulp_signed_sub == 2
        and audit_sqrt["catastrophic_precision_loss_detected"] is True
        and audit_sqrt["root_summary"]["f64_value"] == 0.0
        and audit_sqrt["root_summary"]["relative_error"] == 1.0
        and audit_sqrt["root_summary"]["significant_bits_lost"] >= 52.0
        and audit_sqrt["pinpointed_worst_subexpression"]["op"] == "-"
        and audit_sqrt["pinpointed_worst_subexpression"]["cancellation_condition_number"] > 1e15
    )

    # INV-02: Herbie conjugate rationalization sqrt(x+1) - sqrt(x) -> 1/(sqrt(x+1)+sqrt(x)) (>1e6x reduction, <1 ULP)
    rw_sqrt = herbie_algebraic_rewrite_and_verify_action(
        {
            "expr": "sqrt(x + 1) - sqrt(x)",
            "samples": [{"x": 1e8}, {"x": 1e12}, {"x": 1e16}],
        }
    )["result"]
    inv02 = (
        rw_sqrt["improved"] is True
        and rw_sqrt["algebraic_equivalence_certified"] is True
        and rw_sqrt["rule_applied"] == "conjugate_sqrt_diff"
        and rw_sqrt["rewritten_max_ulp_distance"] is not None
        and rw_sqrt["rewritten_max_ulp_distance"] <= 1
        and rw_sqrt["relative_error_reduction_factor"] > 1e14
        and rw_sqrt["max_decimal_equivalence_rel_error"] < 1e-65
    )

    # INV-03: Herbie 1 - cos(x) -> 2 * sin(x / 2) ** 2 at x = 1e-8 (>1e6x reduction, <= 1 ULP)
    rw_cos = herbie_algebraic_rewrite_and_verify_action(
        {"expr": "1 - cos(x)", "samples": [{"x": 1e-6}, {"x": 1e-7}, {"x": 1e-8}]}
    )["result"]
    inv03 = (
        rw_cos["improved"] is True
        and rw_cos["algebraic_equivalence_certified"] is True
        and rw_cos["rule_applied"] == "half_angle_one_minus_cos"
        and rw_cos["original_max_relative_error"] == 1.0
        and rw_cos["rewritten_max_ulp_distance"] is not None
        and rw_cos["rewritten_max_ulp_distance"] <= 1
        and rw_cos["relative_error_reduction_factor"] > 1e14
    )

    # INV-04: Herbie exp(x) - 1 -> expm1(x) and log(1 + x) -> log1p(x) and log(x+1) - log(x) -> log1p(1/x)
    rw_expm1 = herbie_algebraic_rewrite_and_verify_action(
        {"expr": "exp(x) - 1", "variables": {"x": 1e-16}}
    )["result"]
    rw_log1p = herbie_algebraic_rewrite_and_verify_action(
        {"expr": "log(1 + x)", "variables": {"x": 1e-16}}
    )["result"]
    rw_logdiff = herbie_algebraic_rewrite_and_verify_action(
        {"expr": "log(x + 1) - log(x)", "variables": {"x": 1e15}}
    )["result"]
    inv04 = (
        rw_expm1["algebraic_equivalence_certified"] is True
        and rw_expm1["rewritten_expr"] == "expm1(x)"
        and rw_expm1["rewritten_max_ulp_distance"] <= 1
        and rw_expm1["relative_error_reduction_factor"] > 1e14
        and rw_log1p["algebraic_equivalence_certified"] is True
        and rw_log1p["rewritten_expr"] == "log1p(x)"
        and rw_log1p["rewritten_max_ulp_distance"] <= 1
        and rw_log1p["relative_error_reduction_factor"] > 1e14
        and rw_logdiff["algebraic_equivalence_certified"] is True
        and rw_logdiff["rewritten_max_ulp_distance"] <= 1
        and rw_logdiff["relative_error_reduction_factor"] > 1e13
    )

    # INV-05: Herbie Citardauq quadratic root rewrite (AST + structured solver) (>1e6x reduction, <= 1 ULP)
    rw_quad = herbie_algebraic_rewrite_and_verify_action(
        {
            "expr": "(-b + sqrt(b**2 - 4*a*c)) / (2*a)",
            "variables": {"a": 1.0, "b": 1e9, "c": 1.0},
        }
    )["result"]
    rw_quad_both = herbie_algebraic_rewrite_and_verify_action(
        {"quadratic_coeffs": [1.0, 1e9, 1.0]}
    )["result"]
    inv05 = (
        rw_quad["improved"] is True
        and rw_quad["algebraic_equivalence_certified"] is True
        and rw_quad["rule_applied"] == "citardauq_quadratic_root_pos"
        and rw_quad["rewritten_max_ulp_distance"] is not None
        and rw_quad["rewritten_max_ulp_distance"] <= 1
        and rw_quad["relative_error_reduction_factor"] > 1e14
        and rw_quad_both["root_plus"]["citardauq"]["ulp_distance"] <= 1
        and rw_quad_both["root_minus"]["citardauq"]["ulp_distance"] <= 1
        and rw_quad_both["relative_error_reduction_factor"] > 1e14
    )

    # INV-06: Herbie LogSumExp overflow/underflow immunity & hypot norm overflow/underflow immunity
    rw_lse = herbie_algebraic_rewrite_and_verify_action(
        {
            "expr": "log(exp(a) + exp(b))",
            "samples": [{"a": 1000.0, "b": 1000.0}, {"a": -1000.0, "b": -1000.0}],
        }
    )["result"]
    rw_hypot = herbie_algebraic_rewrite_and_verify_action(
        {
            "expr": "sqrt(x**2 + y**2)",
            "samples": [{"x": 1e200, "y": 1e200}, {"x": 1e-200, "y": 1e-200}],
        }
    )["result"]
    inv06 = (
        rw_lse["improved"] is True
        and rw_lse["algebraic_equivalence_certified"] is True
        and rw_lse["rule_applied"] == "logsumexp_max_shift"
        and rw_lse["original_max_ulp_distance"] is None
        and rw_lse["rewritten_max_ulp_distance"] is not None
        and rw_lse["rewritten_max_ulp_distance"] <= 1
        and rw_hypot["improved"] is True
        and rw_hypot["algebraic_equivalence_certified"] is True
        and rw_hypot["rule_applied"] == "hypot_overflow_free_norm"
        and rw_hypot["original_max_ulp_distance"] is None
        and rw_hypot["rewritten_max_ulp_distance"] is not None
        and rw_hypot["rewritten_max_ulp_distance"] <= 1
    )

    # INV-07: Outward-rounded interval soundness & affine dependency cancellation tightening
    ia_cancel = interval_and_affine_rounding_bound_action(
        {"expr": "x - x", "boxes": {"x": [0.0, 10.0]}, "n_verify_samples": 32, "seed": seed_i}
    )["result"]
    ia_quad = interval_and_affine_rounding_bound_action(
        {"expr": "x * (1 - x)", "boxes": {"x": [0.0, 1.0]}, "n_verify_samples": 48, "seed": seed_i}
    )["result"]
    ia_trig = interval_and_affine_rounding_bound_action(
        {"expr": "sin(x) + cos(x) + sqrt(x + 1)", "boxes": {"x": [0.0, 4.0]}, "n_verify_samples": 64, "seed": seed_i}
    )["result"]
    inv07 = (
        ia_cancel["empirical_verification"]["soundness_verified"] is True
        and ia_cancel["interval_enclosure"]["width"] >= 20.0
        and ia_cancel["affine_enclosure"]["width"] < 1e-13
        and ia_quad["empirical_verification"]["soundness_verified"] is True
        and ia_quad["affine_enclosure"]["width"] < ia_quad["interval_enclosure"]["width"] * 0.55
        and ia_trig["empirical_verification"]["soundness_verified"] is True
    )

    # INV-08: Exact Knuth TwoSum & Dekker-Veltkamp TwoProd EFT Fraction identities
    eft_check = compensated_summation_and_dot_oracle_action(
        {
            "verify_eft_pairs": [
                [1e16, 1.0],
                [math.pi, math.e],
                [1.0 + 2**-52, 1.0 + 2**-51],
                [1e200, 1e-100],
                [1e-200, 1e-80],
                [-1e15, 0.3333333333333333],
            ]
        }
    )["result"]
    inv08 = eft_check["all_eft_identities_exact"] is True and eft_check["pairs_verified"] == 6

    # INV-09: Compensated summation on cond >= 1e15 array recovers >= 12 digits over naive float64
    ill_sum_vec = [1e16, 1.0, 0.5, 0.25, -1e16, 1e15, 0.125, -1e15, 0.125]
    comp_sum = compensated_summation_and_dot_oracle_action(
        {"x": ill_sum_vec, "operation": "sum", "k_fold": 3}
    )["result"]
    inv09 = (
        comp_sum["condition_number"] >= 1e15
        and comp_sum["eft_all_exact"] is True
        and comp_sum["methods"]["naive"]["correct_decimal_digits"] < 1.0
        and comp_sum["methods"]["neumaier"]["ulp_distance"] == 0
        and comp_sum["methods"]["oro_sumk"]["ulp_distance"] == 0
        and comp_sum["digits_recovered_over_naive"] >= 15.0
    )

    # INV-10: Compensated Ogita-Rump-Oishi Dot2/DotK on cond >= 1e15 dot product recovers >= 12 digits
    dx, dy = generate_ill_conditioned_vector_pair(24, target_cond=1e16, seed=seed_i)
    comp_dot = compensated_summation_and_dot_oracle_action(
        {"x": dx, "y": dy, "operation": "dot", "k_fold": 4}
    )["result"]
    inv10 = (
        comp_dot["condition_number"] >= 1e15
        and comp_dot["eft_all_exact"] is True
        and comp_dot["methods"]["naive"]["correct_decimal_digits"] < 2.0
        and comp_dot["methods"]["oro_dotk"]["ulp_distance"] <= 1
        and comp_dot["digits_recovered_over_naive"] >= 13.0
    )

    # INV-11: IEEE-754 binary64 subnormal, overflow, normal & signed zero bit-field decomposition
    diag_bits = subnormal_overflow_and_conditioning_diagnosis_action(
        {
            "values": [DBL_MIN_SUBNORMAL, DBL_MIN_NORMAL, "-0.0", 1.0, DBL_MAX],
            "hex_bits": ["0x7ff0000000000000", "0x7ff8000000000000"],
        }
    )["result"]
    d_sub, d_minn, d_nzero, d_one, d_max = diag_bits["ieee754_decompositions"]
    d_inf, d_nan = diag_bits["hex_bit_decompositions"]
    inv11 = (
        d_sub["is_subnormal"] is True
        and d_sub["raw_exponent"] == 0
        and d_sub["mantissa"] == 1
        and d_sub["effective_precision_bits"] == 1
        and d_sub["ulp_spacing"] == DBL_MIN_SUBNORMAL
        and d_minn["is_subnormal"] is False
        and d_minn["raw_exponent"] == 1
        and d_minn["mantissa"] == 0
        and d_nzero["classification"] == "neg_zero"
        and d_nzero["sign"] == 1
        and d_one["raw_exponent"] == 1023
        and d_one["ulp_spacing"] == DBL_EPS
        and d_max["is_near_overflow"] is True
        and d_inf["is_infinite"] is True
        and d_nan["is_nan"] is True
    )

    # INV-12: Wilkinson W_20 polynomial conditioning (>1e13) & Hilbert H_8 + power-of-2 Ruiz equilibration
    hilbert_8 = [[1.0 / (i + j + 1.0) for j in range(8)] for i in range(8)]
    scaled_mat = [[1e12, 1e-6], [1e-6, 1e-12]]
    diag_wilk = subnormal_overflow_and_conditioning_diagnosis_action(
        {"poly_roots": [float(k) for k in range(1, 21)], "matrix": hilbert_8}
    )["result"]
    diag_ruiz = subnormal_overflow_and_conditioning_diagnosis_action({"matrix": scaled_mat})["result"]
    inv12 = (
        diag_wilk["wilkinson_polynomial_audit"]["max_root_condition_number"] > 5e13
        and diag_wilk["wilkinson_polynomial_audit"]["most_sensitive_root"]["root"] == 14.0
        and diag_wilk["matrix_conditioning_audit"]["cond_2"] > 1e9
        and diag_ruiz["matrix_conditioning_audit"]["equilibration_improvement_factor"] > 1e6
    )

    # INV-13: OpenAI tool schema & unified dispatcher across declared actions
    sch = get_openai_tool_schema()
    disp_ok = dispatch_floating_point_herbie_oracle(
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "1 - cos(x)", "variables": {"x": 1e-8}}}
    )
    inv13 = (
        sch["type"] == "function"
        and sch["function"]["name"] == TOOL_NAME
        and tuple(sch["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 138
        and ENGINE_NUMBER == 92
        and SCHEMA_VERSION == "exocore.floating_point_herbie.v1"
        and disp_ok["ok"] is True
    )

    # INV-14: Adversarial fuzzer fail-closed & resource-cap proofs
    bad_probes: list[Any] = [
        None,
        "{broken_json",
        {"action": "unknown_action"},
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "__import__('os').system('id')", "variables": {"x": 1.0}}},
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "eval('1+1')", "variables": {}}},
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "x + 1", "variables": {"x": float("nan")}}},
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "x + 1", "variables": {"x": float("inf")}}},
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "(" * 60 + "x" + ")" * 60, "variables": {"x": 1.0}}},
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "1+" * 600 + "1", "variables": {}}},
        {"action": "ieee754_ulp_and_cancellation_audit", "params": {"expr": "exp(1e300)", "variables": {}}},
        {"action": "compensated_summation_and_dot_oracle", "params": {"x": [1.0, 2.0], "k_fold": True}},
        {"action": "certify_floating_point_herbie_suite", "params": {"out_path": "../../etc/passwd"}},
    ]
    bad_res = [dispatch_floating_point_herbie_oracle(p) for p in bad_probes]
    inv14 = all(isinstance(r, dict) and r.get("ok") is False for r in bad_res)
    if inv14:
        for r in bad_res:
            json.dumps(r, allow_nan=False)

    # INV-15: Bit-exact determinism, Owner-Sovereign zero weight mutation & bounded runtime (<4s)
    d1 = _strict_dumps(
        dispatch_floating_point_herbie_oracle(
            {"action": "herbie_algebraic_rewrite_and_verify", "params": {"expr": "sqrt(x + 1) - sqrt(x)", "variables": {"x": 1e16}}}
        )
    )
    d2 = _strict_dumps(
        dispatch_floating_point_herbie_oracle(
            {"action": "herbie_algebraic_rewrite_and_verify", "params": {"expr": "sqrt(x + 1) - sqrt(x)", "variables": {"x": 1e16}}}
        )
    )
    os_contract = owner_sovereign_contract()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    inv15 = (
        d1 == d2
        and validate_owner_sovereign_contract(os_contract) is True
        and os_contract["base_weight_mutation"] == 0.0
        and elapsed_ms < 4000.0
    )

    checks: dict[str, bool] = {
        "inv01_ieee754_ulp_bit_bijection_and_cancellation_pinpoint": inv01,
        "inv02_herbie_conjugate_sqrt_diff_gt_1e6x_reduction": inv02,
        "inv03_herbie_one_minus_cos_half_angle_gt_1e6x": inv03,
        "inv04_herbie_expm1_and_log1p_rewrites_gt_1e6x": inv04,
        "inv05_herbie_citardauq_quadratic_roots_gt_1e6x": inv05,
        "inv06_herbie_logsumexp_and_hypot_overflow_immunity": inv06,
        "inv07_outward_interval_soundness_and_affine_dependency_tightening": inv07,
        "inv08_eft_twosum_twoprod_exact_fraction_identities": inv08,
        "inv09_compensated_summation_cond_ge_1e14_recovers_ge_12_digits": inv09,
        "inv10_compensated_dot_product_oro_dotk_exact_recovery": inv10,
        "inv11_ieee754_subnormal_overflow_bit_decomposition": inv11,
        "inv12_wilkinson_w20_and_hilbert_matrix_conditioning_audit": inv12,
        "inv13_openai_tool_schema_and_unified_dispatch": inv13,
        "inv14_adversarial_fuzzer_fail_closed_and_resource_caps": inv14,
        "inv15_determinism_owner_sovereign_and_runtime_budget": inv15,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "sqrt_diff_1e16_orig_bits_lost": audit_sqrt["root_summary"]["significant_bits_lost"],
        "sqrt_diff_rewritten_expr": rw_sqrt["rewritten_expr"],
        "sqrt_diff_rewritten_max_ulps": rw_sqrt["rewritten_max_ulp_distance"],
        "sqrt_diff_rel_error_reduction": rw_sqrt["relative_error_reduction_factor"],
        "one_minus_cos_1e8_rewritten_expr": rw_cos["rewritten_expr"],
        "one_minus_cos_1e8_rel_error_reduction": rw_cos["relative_error_reduction_factor"],
        "citardauq_rewritten_expr": rw_quad["rewritten_expr"],
        "citardauq_rel_error_reduction": rw_quad["relative_error_reduction_factor"],
        "logsumexp_rewritten_max_ulps": rw_lse["rewritten_max_ulp_distance"],
        "hypot_rewritten_max_ulps": rw_hypot["rewritten_max_ulp_distance"],
        "affine_x_minus_x_width": ia_cancel["affine_enclosure"]["width"],
        "compensated_sum_cond": comp_sum["condition_number"],
        "compensated_sum_digits_recovered": comp_sum["digits_recovered_over_naive"],
        "compensated_dot_cond": comp_dot["condition_number"],
        "compensated_dot_digits_recovered": comp_dot["digits_recovered_over_naive"],
        "wilkinson_w20_max_root_cond": diag_wilk["wilkinson_polynomial_audit"]["max_root_condition_number"],
        "hilbert_8_cond_2": diag_wilk["matrix_conditioning_audit"]["cond_2"],
        "ruiz_power_of_2_equilibration_gain": diag_ruiz["matrix_conditioning_audit"]["equilibration_improvement_factor"],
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
            raise FloatingPointHerbieError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


def dispatch_floating_point_herbie_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Tool #138 / Super-Engine #92."""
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

        if action_name == "ieee754_ulp_and_cancellation_audit":
            res = ieee754_ulp_and_cancellation_audit_action(p_dict)
        elif action_name == "herbie_algebraic_rewrite_and_verify":
            res = herbie_algebraic_rewrite_and_verify_action(p_dict)
        elif action_name == "interval_and_affine_rounding_bound":
            res = interval_and_affine_rounding_bound_action(p_dict)
        elif action_name == "compensated_summation_and_dot_oracle":
            res = compensated_summation_and_dot_oracle_action(p_dict)
        elif action_name == "subnormal_overflow_and_conditioning_diagnosis":
            res = subnormal_overflow_and_conditioning_diagnosis_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_floating_point_herbie_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_floating_point_herbie_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_floating_point_herbie_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (FloatingPointHerbieError, ValueError, TypeError, OverflowError, ZeroDivisionError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_floating_point_herbie_oracle = dispatch_floating_point_herbie_oracle
dispatch_floating_point_herbie_error_bound_and_rewriter_oracle = dispatch_floating_point_herbie_oracle
run_floating_point_herbie_error_bound_and_rewriter_oracle = dispatch_floating_point_herbie_oracle
run_tool = dispatch_floating_point_herbie_oracle
dispatch_tool = dispatch_floating_point_herbie_oracle
execute_tool = dispatch_floating_point_herbie_oracle
certify_oracle = certify_floating_point_herbie_oracle


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-49D — Tool #138 / Super-Engine #92: Herbie Floating-Point ULP Error-Bound, "
            "Catastrophic Cancellation Analyzer & Algebraically Verified Rewriter Oracle."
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
        help="Run full 15-invariant certification and seal audits/floating_point_herbie_cert.json.",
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
        res = dispatch_floating_point_herbie_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_floating_point_herbie_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_floating_point_herbie_oracle(out_path=out_p, seed=args.seed)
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
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "FloatingPointHerbieError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "float64_to_bits",
    "bits_to_float64",
    "float64_to_ordered_int",
    "exact_ulp_distance",
    "decompose_ieee754_binary64",
    "parse_math_expr",
    "format_expr",
    "collect_variables",
    "generate_herbie_candidates",
    "SoundInterval",
    "AffineForm",
    "two_sum",
    "fast_two_sum",
    "two_prod",
    "naive_sum",
    "kahan_sum",
    "neumaier_sum",
    "oro_sum2",
    "oro_sumk",
    "naive_dot",
    "oro_dot2",
    "oro_dotk",
    "generate_ill_conditioned_vector_pair",
    "ieee754_ulp_and_cancellation_audit_action",
    "herbie_algebraic_rewrite_and_verify_action",
    "interval_and_affine_rounding_bound_action",
    "compensated_summation_and_dot_oracle_action",
    "subnormal_overflow_and_conditioning_diagnosis_action",
    "FLOATING_POINT_HERBIE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "verify_certification_receipt",
    "certify_floating_point_herbie_oracle",
    "certify_oracle",
    "dispatch_floating_point_herbie_oracle",
    "run_floating_point_herbie_oracle",
    "dispatch_floating_point_herbie_error_bound_and_rewriter_oracle",
    "run_floating_point_herbie_error_bound_and_rewriter_oracle",
    "run_tool",
    "dispatch_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
