#!/usr/bin/env python3
"""Wave 21D Tool #68: Deterministic IEEE-754 Formal Error-Bound, Verified
Interval Arithmetic & Sparse Krylov Subspace Oracle.

100% deterministic, zero-fabrication numerical analysis, floating-point formal
error analysis, outward-rounded validated interval numerics, and large-scale
sparse Krylov linear/eigenvalue solver engine built purely on Python stdlib +
NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO eval/exec/compile/__import__, ZERO
subprocess/shell=True, ZERO network/socket, strict resource/iteration caps,
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path).

Six Deep Numerical Analysis & Verification Actions:
  1. `ieee754_ulp_and_rounding_audit`:
     - Exact IEEE-754 binary64 / binary32 / binary16 / bfloat16 bit
       decomposition (sign, biased/unbiased exponent, mantissa bits/hex,
       subnormal/normal/zero/inf/nan classification, exact dyadic Fraction,
       exact ULP verified against `math.ulp`, exact signed/unsigned integer
       ULP distance across exponent & zero boundaries).
     - Exact Higham `gamma_n = n*u/(1 - n*u)` inner-product & matrix-multiply
       forward/backward error bounds compared against exact `Fraction` ground
       truth and target-format rounded evaluation.
     - Exact `Decimal`/`Fraction` catastrophic cancellation audit covering
       Rump's 1988 polynomial, Wilkinson's polynomial & root sensitivity,
       quadratic loss of significance (naive vs Citardauq/Kahan stabilized),
       arbitrary Horner polynomials, and subtractive pairs.

  2. `compensated_exact_summation`:
     - Exact comparison of naive float64 summation vs Kahan vs Neumaier vs
       Shewchuk (`math.fsum`) against exact dyadic `Fraction` ground truth on
       arbitrary or built-in ill-conditioned streams (`neumaier_classic`,
       `kahan_drift`, `shewchuk_extreme`, `cancellation_random`), returning
       exact absolute/relative errors, exact ULP errors, condition number
       `sum(|x_i|) / |sum(x_i)|`, and Higham bound verification.

  3. `verified_interval_root_cert`:
     - Sound outward-rounded IEEE-754 interval arithmetic (`math.nextafter`
       outward rounding on every operation, exact power monotonicity, exact
       high-precision trigonometric extremum enclosures, plus safe hand-written
       recursive-descent parser & forward-mode Interval Dual AD with ZERO
       eval/exec) for polynomials `c_0 + c_1 x + ...` and smooth expressions.
     - Krawczyk operator `K(X)` & Interval Newton operator `N(X)` formally
       certifying mathematical EXISTENCE and UNIQUENESS of a root inside `[a, b]`
       by proving strict inclusion `K(X) subset int(X)` (and contraction factor
       `< 1`, `0 not in f'(X)`), or proving root absence `0 not in f(X)`, plus
       verified Newton/Krawczyk + bisection enclosure tightening to `< 1e-12`
       width with epsilon-inflation re-certification.

  4. `sparse_cg_preconditioned_solve`:
     - Pure-CSR/COO Conjugate Gradient with unpreconditioned (`none`), Jacobi
       (`jacobi`), and Symmetric Gauss-Seidel / SSOR (`ssor`) preconditioning
       on SPD systems (including 1D/2D Dirichlet Poisson & anisotropic PDE
       presets), enforcing symmetry & SPD curvature checks, returning true
       recomputed residual `||b - Ax||_2 / ||b||_2`, iteration trace, Lanczos-
       derived Ritz condition-number estimate, and verification against the
       Chebyshev theoretical convergence bound `2 * ((sqrt(k)-1)/(sqrt(k)+1))^k`.

  5. `lanczos_tridiagonal_eigen`:
     - Exact Symmetric Lanczos with full two-pass Modified Gram-Schmidt
       reorthogonalization (computing extreme eigenvalues/eigenvectors of
       sparse/dense symmetric matrices in O(m*nnz + n*m^2 + m^3) without full
       O(n^3) eigendecomposition), returning Rayleigh-Ritz residual bounds
       `||A v - lambda v||_2`, orthogonality error `||Q^T Q - I||_F`, Lanczos
       relation error, and Gershgorin disc union inclusion verification.

  6. `gmres_restarted_nonsymmetric`:
     - Restarted GMRES(m) with two-pass Modified Gram-Schmidt + numerically
       stable Givens rotations (optional right Jacobi preconditioning) for
       general nonsymmetric linear systems (including 1D/2D convection-
       diffusion & shifted Jordan presets), returning residual history, exact
       Arnoldi factorization error `||A V_k - V_{k+1} H_k||_F`, basis
       orthogonality error, and Rigal-Gaches backward error certificate
       `||r|| / (||A|| ||x|| + ||b||)`.
"""
from __future__ import annotations

import argparse
import copy
import decimal
from fractions import Fraction
import json
import math
import struct
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "ieee754_interval_and_krylov_oracle"
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 68
SCHEMA_VERSION = "exocore.ieee754_interval_and_krylov_oracle.v1"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "ieee754_ulp_and_rounding_audit",
    "compensated_exact_summation",
    "verified_interval_root_cert",
    "sparse_cg_preconditioned_solve",
    "lanczos_tridiagonal_eigen",
    "gmres_restarted_nonsymmetric",
)

# Strict resource caps enforced BEFORE allocations or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_SERIALIZE_ARRAY = 32_768

MAX_AUDIT_VALUES = 64
MAX_HIGHAM_DIM = 128
MAX_WILKINSON_DEGREE = 25
MAX_POLY_DEGREE = 64
MAX_EXPR_LEN = 512
MAX_EXPR_TOKENS = 256
MAX_EXPR_DEPTH = 32

MAX_SUM_LENGTH = 50_000

MAX_INTERVAL_ITERS = 200
MAX_INTERVAL_QUEUE = 256

MAX_MATRIX_N = 2_000
MAX_DENSE_N = 256
MAX_MATRIX_NNZ = 50_000
MAX_CG_ITERS = 2_000
MAX_LANCZOS_STEPS = 300
MAX_LANCZOS_K = 32
MAX_GMRES_RESTART = 200
MAX_GMRES_MAX_RESTARTS = 200
MAX_GMRES_TOTAL_ITERS = 2_000
MAX_HISTORY_POINTS = 512

_DECIMAL_HIGH_PREC = 100
_DECIMAL_TRIG_PREC = 60

# IEEE-754 & bfloat16 format specifications: (total_bits, exp_bits, frac_bits, bias)
IEEE_FORMATS: dict[str, tuple[int, int, int, int]] = {
    "binary64": (64, 11, 52, 1023),
    "binary32": (32, 8, 23, 127),
    "binary16": (16, 5, 10, 15),
    "bfloat16": (16, 8, 7, 127),
}

_FORMAT_ALIASES: dict[str, str] = {
    "binary64": "binary64",
    "float64": "binary64",
    "fp64": "binary64",
    "double": "binary64",
    "binary32": "binary32",
    "float32": "binary32",
    "fp32": "binary32",
    "single": "binary32",
    "binary16": "binary16",
    "float16": "binary16",
    "fp16": "binary16",
    "half": "binary16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ieee754_interval_and_krylov_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 21D Tool #68: IEEE-754 Formal "
            "Error-Bound, Verified Outward-Rounded Interval Arithmetic & Sparse Krylov "
            "Subspace Oracle (pure Python stdlib + NumPy ONLY; zero SciPy/SymPy/eval/exec/"
            "compile/shell=True; guaranteed strict-finite JSON on every return path). "
            "Actions/Modes: "
            "`ieee754_ulp_and_rounding_audit` (ops: `bit_inspect`, `higham_error_bounds`, "
            "`cancellation_audit`: exact binary64/binary32/binary16/bfloat16 bit decomposition, "
            "exact ULP & ULP distance, Higham gamma_n=n*u/(1-n*u) dot/matmul bounds vs exact "
            "Fraction, catastrophic cancellation on Rump polynomial, Wilkinson polynomial, "
            "quadratic loss of significance, Horner polynomials & subtractive pairs); "
            "`compensated_exact_summation` (naive float64 vs Kahan vs Neumaier vs Shewchuk "
            "`math.fsum` vs exact Fraction on user streams or presets `neumaier_classic`, "
            "`kahan_drift`, `shewchuk_extreme`, `cancellation_random`, with exact relative/ULP "
            "error and condition number sum(|x_i|)/|sum(x_i)|); "
            "`verified_interval_root_cert` (outward-rounded `math.nextafter` interval arithmetic "
            "for polynomials c_0 + c_1 x + ... and smooth expressions + Krawczyk K(X) and "
            "Interval Newton N(X) certifying root EXISTENCE & UNIQUENESS via K(X) subset int(X), "
            "or proving root absence, plus bisection/Newton tightening to < 1e-12 width); "
            "`sparse_cg_preconditioned_solve` (pure-CSR/COO Conjugate Gradient with `none`, "
            "`jacobi`, and `ssor` preconditioning on SPD systems and 1D/2D Poisson presets, "
            "returning exact ||b-Ax||_2/||b||_2, iteration trace, Ritz condition-number estimate, "
            "and Chebyshev theoretical convergence bound verification); "
            "`lanczos_tridiagonal_eigen` (Symmetric Lanczos with full two-pass MGS "
            "reorthogonalization computing extreme eigenpairs without full O(n^3) decomposition, "
            "returning Rayleigh-Ritz residuals ||Av-lv||_2, ||Q^T Q - I||_F, and Gershgorin "
            "disc inclusion verification); "
            "`gmres_restarted_nonsymmetric` (Restarted GMRES(m) with two-pass MGS + Givens "
            "rotations for nonsymmetric systems and 1D/2D convection-diffusion presets, returning "
            "residual history, Arnoldi factorization error ||A V_k - V_{k+1} H_k||_F, and "
            "backward error certificate ||r||/(||A|| ||x|| + ||b||))."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Numerical analysis / verified interval / Krylov oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object: "
                        "`ieee754_ulp_and_rounding_audit` -> {op?, format?, compare_formats?, value?, value_b?, raw_bits_hex?, x?, y?, A?, B?, n?, m?, p?, case?, a?, b?, c?, degree?, root_index?, delta?, coeffs?, expr_x?}; "
                        "`compensated_exact_summation` -> {values?, preset?, n?, seed?, scale?}; "
                        "`verified_interval_root_cert` -> {coeffs?, coeffs_order?, expression?, smooth_terms?, a, b, target_width?, max_iter?, tighten?}; "
                        "`sparse_cg_preconditioned_solve` -> {matrix_format?, csr?, coo?, A?, preset?, n?, nx?, ny?, alpha?, beta?, b?, x0?, x_true?, preconditioner?, omega?, tol?, max_iter?, compare_preconditioners?}; "
                        "`lanczos_tridiagonal_eigen` -> {matrix_format?, csr?, coo?, A?, preset?, n?, nx?, ny?, k?, which?, lanczos_steps?, seed?, v0?, tol?}; "
                        "`gmres_restarted_nonsymmetric` -> {matrix_format?, csr?, coo?, A?, preset?, n?, nx?, ny?, nu?, cx?, cy?, lam?, b?, x0?, restart?, max_restarts?, max_iter?, tol?, preconditioner?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Standard catalog & Wave 17-18 discovery aliases
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_IEEE754_INTERVAL_AND_KRYLOV_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
IEEE754_INTERVAL_AND_KRYLOV_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean copy of the OpenAI function-calling schema for Tool #68."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _check_input_nesting(obj: Any, _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Input nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if isinstance(obj, dict):
        if len(obj) > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Input dictionary exceeds maximum key count ({MAX_SERIALIZE_ARRAY})")
        for v in obj.values():
            _check_input_nesting(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_SUM_LENGTH:
            raise ValueError(f"Input list exceeds maximum length ({MAX_SUM_LENGTH})")
        for item in obj:
            if isinstance(item, (dict, list, tuple)):
                _check_input_nesting(item, _depth + 1)


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Output nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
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
    """Guarantee strictly finite JSON serializability (`allow_nan=False`) on EVERY path."""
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
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = 0.0 if v == 0.0 else v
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


def _as_float_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_MATRIX_N,
) -> list[float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a numeric sequence")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {len(seq)}")
    if len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds length cap <= {max_len}, got {len(seq)}")
    out: list[float] = []
    for idx, item in enumerate(seq):
        out.append(_as_float(item, f"{name}[{idx}]"))
    return out


def _as_fraction_input(val: Any, name: str) -> tuple[Fraction, bool]:
    """Parse exact rational from int/float/string (returning `(Fraction, is_neg_zero)`)."""
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be numeric or rational string, not bool")
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1), False
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
        neg_zero = fv == 0.0 and math.copysign(1.0, fv) < 0.0
        return Fraction.from_float(fv), neg_zero
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 128:
            raise ValueError(f"Parameter '{name}' string must be 1..128 chars")
        if s.lower() in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            raise ValueError(f"Parameter '{name}' must be finite, got {s!r}")
        try:
            frac = Fraction(s)
        except Exception as exc:
            raise ValueError(f"Parameter '{name}' is not a valid exact number/rational: {exc}") from exc
        neg_zero = frac == 0 and s.startswith("-")
        return frac, neg_zero
    raise ValueError(f"Parameter '{name}' must be int, float, or rational string, got {type(val).__name__}")


def _downsample_history(hist: list[float], max_pts: int = MAX_HISTORY_POINTS) -> list[float]:
    if len(hist) <= max_pts:
        return [float(v) for v in hist]
    idxs = np.linspace(0, len(hist) - 1, max_pts, dtype=int)
    seen: list[int] = []
    for idx in idxs.tolist():
        if not seen or seen[-1] != idx:
            seen.append(idx)
    if seen[-1] != len(hist) - 1:
        seen.append(len(hist) - 1)
    return [float(hist[i]) for i in seen]


# ---------------------------------------------------------------------------
# Action 1 Helpers: Exact IEEE-754 Bit-Level Encoder/Decoder & Arithmetic
# ---------------------------------------------------------------------------
def _normalize_format(fmt: str) -> str:
    key = fmt.strip().lower()
    if key not in _FORMAT_ALIASES:
        raise ValueError(
            f"Unsupported IEEE-754 format '{fmt}'; expected one of: binary64, binary32, binary16, bfloat16"
        )
    return _FORMAT_ALIASES[key]


def _ge_pow2(num: int, den: int, exp: int) -> bool:
    """Exact comparison: num / den >= 2^exp for positive integers num, den."""
    if exp >= 0:
        return num >= (den << exp)
    return (num << (-exp)) >= den


def _encode_fraction_to_ieee_bits(frac: Fraction, fmt: str, *, neg_zero: bool = False) -> int:
    """Exact IEEE-754 round-to-nearest-even (RNE) encoding of Fraction into format raw bits."""
    total_bits, exp_bits, frac_bits, bias = IEEE_FORMATS[fmt]
    e_all_ones = (1 << exp_bits) - 1
    e_min = 1 - bias
    e_max = bias

    if frac == 0:
        sign_bit = 1 if neg_zero else 0
        return sign_bit << (exp_bits + frac_bits)

    sign_bit = 1 if frac < 0 else 0
    num = abs(frac.numerator)
    den = frac.denominator

    # Exact floor(log2(num / den))
    e = num.bit_length() - den.bit_length()
    while not _ge_pow2(num, den, e):
        e -= 1
    while _ge_pow2(num, den, e + 1):
        e += 1

    if e >= e_min:
        q = e - frac_bits
        is_sub = False
    else:
        q = e_min - frac_bits
        is_sub = True

    if q >= 0:
        sn = num
        sd = den << q
    else:
        sn = num << (-q)
        sd = den

    quot, rem = divmod(sn, sd)
    twice_rem = rem << 1
    if twice_rem > sd or (twice_rem == sd and (quot & 1) == 1):
        quot += 1

    if is_sub:
        if quot == 0:
            biased_exp = 0
            mantissa = 0
        elif quot == (1 << frac_bits):
            biased_exp = 1
            mantissa = 0
        else:
            biased_exp = 0
            mantissa = quot
    else:
        if quot == (1 << (frac_bits + 1)):
            quot >>= 1
            e += 1
        if e > e_max:
            biased_exp = e_all_ones
            mantissa = 0
        else:
            biased_exp = e + bias
            mantissa = quot - (1 << frac_bits)

    return (sign_bit << (exp_bits + frac_bits)) | (biased_exp << frac_bits) | mantissa


def _decode_ieee_bits(raw_bits: int, fmt: str) -> dict[str, Any]:
    """Exact bit decomposition & mathematical interpretation for IEEE-754 / bfloat16."""
    total_bits, exp_bits, frac_bits, bias = IEEE_FORMATS[fmt]
    mask_all = (1 << total_bits) - 1
    if raw_bits < 0 or raw_bits > mask_all:
        raise ValueError(f"Raw bit pattern out of range for {fmt} ({total_bits} bits)")

    e_all_ones = (1 << exp_bits) - 1
    e_min = 1 - bias
    sign_bit = (raw_bits >> (exp_bits + frac_bits)) & 1
    biased_exp = (raw_bits >> frac_bits) & e_all_ones
    mantissa = raw_bits & ((1 << frac_bits) - 1)
    sign_val = -1 if sign_bit else 1

    precision_p = frac_bits + 1
    unit_roundoff_u = math.ldexp(1.0, -precision_p)
    machine_eps = math.ldexp(1.0, -(precision_p - 1))

    is_finite = True
    is_exact_zero = False
    classification: str
    unbiased_exp: int | None
    exact_frac: Fraction | None
    float_val: float | None
    value_repr: str
    ulp_val: float | None
    next_up_val: float | None
    next_down_val: float | None

    if biased_exp == 0:
        unbiased_exp = e_min
        if mantissa == 0:
            is_exact_zero = True
            classification = "negative_zero" if sign_bit else "zero"
            exact_frac = Fraction(0, 1)
            float_val = 0.0
            value_repr = "-0.0" if sign_bit else "0.0"
        else:
            classification = "subnormal"
            exact_frac = Fraction(sign_val * mantissa, 1) * Fraction(1, 1 << (frac_bits - e_min))
            float_val = float(exact_frac)
            value_repr = repr(float_val)
        ulp_exp = e_min - frac_bits
        ulp_val = math.ldexp(1.0, ulp_exp)
    elif biased_exp == e_all_ones:
        is_finite = False
        unbiased_exp = None
        exact_frac = None
        float_val = None
        ulp_val = None
        if mantissa == 0:
            classification = "infinity"
            value_repr = "-inf" if sign_bit else "+inf"
        else:
            quiet_bit = (mantissa >> (frac_bits - 1)) & 1
            classification = "quiet_nan" if quiet_bit else "signaling_nan"
            value_repr = "qNaN" if quiet_bit else "sNaN"
    else:
        classification = "normal"
        unbiased_exp = biased_exp - bias
        sig = (1 << frac_bits) | mantissa
        shift = unbiased_exp - frac_bits
        if shift >= 0:
            exact_frac = Fraction(sign_val * (sig << shift), 1)
        else:
            exact_frac = Fraction(sign_val * sig, 1 << (-shift))
        float_val = float(exact_frac)
        value_repr = repr(float_val)
        ulp_val = math.ldexp(1.0, unbiased_exp - frac_bits)

    # Exact next_up / next_down in this format
    if not is_finite:
        next_up_val = None
        next_down_val = None
    else:
        next_up_bits = _ieee_step_bits(raw_bits, fmt, direction=+1)
        next_down_bits = _ieee_step_bits(raw_bits, fmt, direction=-1)
        next_up_val = _ieee_bits_to_finite_float_or_none(next_up_bits, fmt)
        next_down_val = _ieee_bits_to_finite_float_or_none(next_down_bits, fmt)

    # For binary64, cross-verify ULP against stdlib math.ulp
    stdlib_ulp_match: bool | None = None
    if fmt == "binary64" and is_finite and float_val is not None and ulp_val is not None:
        stdlib_ulp = math.ulp(float_val)
        stdlib_ulp_match = (ulp_val == stdlib_ulp)

    exact_dec_str: str | None = None
    exact_rat_str: str | None = None
    if exact_frac is not None:
        exact_rat_str = (
            str(exact_frac.numerator)
            if exact_frac.denominator == 1
            else f"{exact_frac.numerator}/{exact_frac.denominator}"
        )
        if len(exact_rat_str) > 256:
            exact_rat_str = exact_rat_str[:253] + "..."
        with decimal.localcontext() as ctx:
            ctx.prec = 40
            d_val = decimal.Decimal(exact_frac.numerator) / decimal.Decimal(exact_frac.denominator)
            exact_dec_str = format(d_val.normalize(), "g") if exact_frac != 0 else ("-0" if sign_bit else "0")

    hex_digits = total_bits // 4
    return {
        "format": fmt,
        "total_bits": total_bits,
        "exp_bits": exp_bits,
        "mantissa_bits": frac_bits,
        "precision_p": precision_p,
        "bias": bias,
        "unit_roundoff_u": unit_roundoff_u,
        "machine_epsilon": machine_eps,
        "sign_bit": sign_bit,
        "sign": sign_val,
        "biased_exponent": biased_exp,
        "unbiased_exponent": unbiased_exp,
        "mantissa_int": mantissa,
        "mantissa_hex": f"0x{mantissa:0{(frac_bits + 3) // 4}x}",
        "mantissa_bits_str": format(mantissa, f"0{frac_bits}b"),
        "exponent_bits_str": format(biased_exp, f"0{exp_bits}b"),
        "raw_bits_int": raw_bits,
        "raw_bits_hex": f"0x{raw_bits:0{hex_digits}x}",
        "raw_bits_bin": format(raw_bits, f"0{total_bits}b"),
        "classification": classification,
        "is_finite": is_finite,
        "is_subnormal": classification == "subnormal",
        "is_normal": classification == "normal",
        "is_zero": is_exact_zero,
        "float_value": float_val,
        "value_repr": value_repr,
        "exact_rational": exact_rat_str,
        "exact_decimal_40": exact_dec_str,
        "ulp": ulp_val,
        "stdlib_math_ulp_verified": stdlib_ulp_match,
        "next_up": next_up_val,
        "next_down": next_down_val,
    }


def _ieee_bits_to_fraction(raw_bits: int, fmt: str) -> Fraction | None:
    _, exp_bits, frac_bits, bias = IEEE_FORMATS[fmt]
    e_all_ones = (1 << exp_bits) - 1
    e_min = 1 - bias
    sign_bit = (raw_bits >> (exp_bits + frac_bits)) & 1
    biased_exp = (raw_bits >> frac_bits) & e_all_ones
    mantissa = raw_bits & ((1 << frac_bits) - 1)
    if biased_exp == e_all_ones:
        return None
    sign_val = -1 if sign_bit else 1
    if biased_exp == 0:
        if mantissa == 0:
            return Fraction(0, 1)
        return Fraction(sign_val * mantissa, 1 << (frac_bits - e_min))
    unbiased = biased_exp - bias
    sig = (1 << frac_bits) | mantissa
    shift = unbiased - frac_bits
    if shift >= 0:
        return Fraction(sign_val * (sig << shift), 1)
    return Fraction(sign_val * sig, 1 << (-shift))


def _ieee_bits_to_finite_float_or_none(raw_bits: int, fmt: str) -> float | None:
    frac = _ieee_bits_to_fraction(raw_bits, fmt)
    if frac is None:
        return None
    fv = float(frac)
    return fv if math.isfinite(fv) else None


def _ieee_step_bits(raw_bits: int, fmt: str, direction: int) -> int:
    """Step finite IEEE bit pattern by +1 (toward +inf) or -1 (toward -inf)."""
    total_bits, exp_bits, frac_bits, _ = IEEE_FORMATS[fmt]
    sign_mask = 1 << (total_bits - 1)
    mag_mask = sign_mask - 1
    inf_mag = ((1 << exp_bits) - 1) << frac_bits

    sign_bit = 1 if (raw_bits & sign_mask) else 0
    mag = raw_bits & mag_mask

    if mag == 0:
        return 1 if direction > 0 else (sign_mask | 1)
    if sign_bit == 0:
        if direction > 0:
            return min(mag + 1, inf_mag)
        return mag - 1
    else:
        if direction > 0:
            return (sign_mask | (mag - 1)) if mag > 1 else 0
        return sign_mask | min(mag + 1, inf_mag)


def _ieee_ordered_int(raw_bits: int, fmt: str) -> int:
    """Exact monotonic integer index of a finite IEEE-754 bit pattern (+0 and -0 map to 0)."""
    total_bits, exp_bits, frac_bits, _ = IEEE_FORMATS[fmt]
    sign_mask = 1 << (total_bits - 1)
    mag_mask = sign_mask - 1
    inf_mag = ((1 << exp_bits) - 1) << frac_bits
    mag = raw_bits & mag_mask
    if mag >= inf_mag:
        raise ValueError("Cannot compute ULP distance for non-finite IEEE-754 value")
    if raw_bits & sign_mask:
        return -mag
    return mag


def _ieee_ulp_distance(bits_a: int, bits_b: int, fmt: str) -> int:
    """Exact signed ULP distance (ordered(b) - ordered(a)) in format `fmt`."""
    return _ieee_ordered_int(bits_b, fmt) - _ieee_ordered_int(bits_a, fmt)


def _float64_to_bits(x: float) -> int:
    return int(struct.unpack(">Q", struct.pack(">d", float(x)))[0])


def _float64_ulp_distance(a: float, b: float) -> int:
    return abs(_ieee_ulp_distance(_float64_to_bits(a), _float64_to_bits(b), "binary64"))


def _round_float_to_format(val: float, fmt: str) -> float:
    """Round finite float64 value to exact IEEE-754 format `fmt` (returns float64 representation)."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value encountered during {fmt} rounding: {val!r}")
    if fmt == "binary64":
        return float(val)
    if fmt == "binary32":
        fv = float(struct.unpack(">f", struct.pack(">f", float(val)))[0])
        if not math.isfinite(fv):
            raise OverflowError(f"Value {val!r} overflowed binary32")
        return fv
    neg_zero = val == 0.0 and math.copysign(1.0, val) < 0.0
    bits = _encode_fraction_to_ieee_bits(Fraction.from_float(float(val)), fmt, neg_zero=neg_zero)
    fv = _ieee_bits_to_finite_float_or_none(bits, fmt)
    if fv is None:
        raise OverflowError(f"Value {val!r} overflowed {fmt}")
    return fv


def _higham_gamma(n: int, fmt: str) -> dict[str, Any]:
    """Exact Higham gamma_n = n*u / (1 - n*u) computed with exact Fraction + float64."""
    _, _, frac_bits, _ = IEEE_FORMATS[fmt]
    p = frac_bits + 1
    u_frac = Fraction(1, 1 << p)
    nu_frac = Fraction(n, 1 << p)
    if nu_frac >= 1:
        raise ValueError(
            f"Higham gamma_n undefined: n*u = {float(nu_frac):.6g} >= 1 for n={n}, format={fmt}"
        )
    gamma_frac = nu_frac / (Fraction(1, 1) - nu_frac)
    return {
        "n": n,
        "format": fmt,
        "precision_p": p,
        "unit_roundoff_u": float(u_frac),
        "n_times_u": float(nu_frac),
        "gamma_n": float(gamma_frac),
        "gamma_n_upper_f64": math.nextafter(float(gamma_frac), math.inf),
        "valid": True,
    }


def _audit_bit_inspect(params: dict[str, Any]) -> dict[str, Any]:
    fmt = _normalize_format(_as_str(params.get("format"), "format", default="binary64"))
    compare_formats = _as_bool(params.get("compare_formats"), "compare_formats", default=False)

    if params.get("raw_bits_hex") is not None:
        raw_str = _as_str(params.get("raw_bits_hex"), "raw_bits_hex", max_len=64)
        try:
            raw_int = int(raw_str, 16) if raw_str.lower().startswith("0x") else int(raw_str, 16)
        except ValueError as exc:
            raise ValueError(f"Invalid hexadecimal bit string 'raw_bits_hex': {raw_str!r}") from exc
        info = _decode_ieee_bits(raw_int, fmt)
        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "bit_inspect",
            "verified": True,
            "decomposition": info,
        }

    if "value" not in params or params["value"] is None:
        raise ValueError("bit_inspect requires either 'value' or 'raw_bits_hex'")

    frac_a, neg_zero_a = _as_fraction_input(params["value"], "value")
    bits_a = _encode_fraction_to_ieee_bits(frac_a, fmt, neg_zero=neg_zero_a)
    info_a = _decode_ieee_bits(bits_a, fmt)
    rep_frac_a = _ieee_bits_to_fraction(bits_a, fmt)

    if rep_frac_a is not None:
        err_frac = abs(rep_frac_a - frac_a)
        err_abs = float(err_frac)
        ulp_a = info_a["ulp"]
        err_ulp = float(err_frac / Fraction.from_float(ulp_a)) if (ulp_a and ulp_a > 0.0) else 0.0
        info_a["is_exact_in_format"] = (err_frac == 0)
        info_a["rounding_error_abs"] = err_abs
        info_a["rounding_error_ulp"] = err_ulp
    else:
        info_a["is_exact_in_format"] = False
        info_a["rounding_error_abs"] = None
        info_a["rounding_error_ulp"] = None

    result: dict[str, Any] = {
        "ok": True,
        "action": "ieee754_ulp_and_rounding_audit",
        "op": "bit_inspect",
        "verified": True,
        "decomposition": info_a,
    }

    # Optional ULP distance between value and value_b
    if params.get("value_b") is not None:
        frac_b, neg_zero_b = _as_fraction_input(params["value_b"], "value_b")
        bits_b = _encode_fraction_to_ieee_bits(frac_b, fmt, neg_zero=neg_zero_b)
        info_b = _decode_ieee_bits(bits_b, fmt)
        result["decomposition_b"] = info_b
        if info_a["is_finite"] and info_b["is_finite"]:
            signed_dist = _ieee_ulp_distance(bits_a, bits_b, fmt)
            result["ulp_distance_signed"] = signed_dist
            result["ulp_distance"] = abs(signed_dist)
        else:
            result["ulp_distance_signed"] = None
            result["ulp_distance"] = None

    # Optional side-by-side comparison across all 4 formats
    if compare_formats:
        per_fmt: dict[str, Any] = {}
        for f_name in ("binary64", "binary32", "binary16", "bfloat16"):
            fbits = _encode_fraction_to_ieee_bits(frac_a, f_name, neg_zero=neg_zero_a)
            finfo = _decode_ieee_bits(fbits, f_name)
            rfrac = _ieee_bits_to_fraction(fbits, f_name)
            if rfrac is not None:
                ef = abs(rfrac - frac_a)
                finfo["is_exact_in_format"] = (ef == 0)
                finfo["rounding_error_abs"] = float(ef)
                finfo["rounding_error_rel"] = float(ef / abs(frac_a)) if frac_a != 0 else 0.0
            per_fmt[f_name] = finfo
        result["format_comparison"] = per_fmt

    return result


def _audit_higham_error_bounds(params: dict[str, Any]) -> dict[str, Any]:
    fmt = _normalize_format(_as_str(params.get("format"), "format", default="binary64"))

    # Case A: Inner product x^T y
    if params.get("x") is not None and params.get("y") is not None:
        x_list = _as_float_list(params["x"], "x", min_len=1, max_len=MAX_HIGHAM_DIM)
        y_list = _as_float_list(params["y"], "y", min_len=1, max_len=MAX_HIGHAM_DIM)
        if len(x_list) != len(y_list):
            raise ValueError(f"Vectors x (len {len(x_list)}) and y (len {len(y_list)}) must have equal length")
        n = len(x_list)
        g_info = _higham_gamma(n, fmt)
        gamma_n = g_info["gamma_n"]

        # Convert inputs to target format first (IEEE inputs in format `fmt`)
        xf = [_round_float_to_format(v, fmt) for v in x_list]
        yf = [_round_float_to_format(v, fmt) for v in y_list]

        # Simulated target-format sequential inner product fl(x^T y)
        acc = 0.0
        for xi, yi in zip(xf, yf):
            prod = _round_float_to_format(xi * yi, fmt)
            acc = _round_float_to_format(acc + prod, fmt)

        # Exact Fraction ground truth of the format-represented vectors
        x_frac = [Fraction.from_float(v) for v in xf]
        y_frac = [Fraction.from_float(v) for v in yf]
        exact_dot = sum((a * b for a, b in zip(x_frac, y_frac)), Fraction(0))
        exact_abs_dot = sum((abs(a) * abs(b) for a, b in zip(x_frac, y_frac)), Fraction(0))
        exact_dot_f64 = float(exact_dot)
        abs_err_frac = abs(Fraction.from_float(acc) - exact_dot)
        abs_err = float(abs_err_frac)
        rel_err = float(abs_err_frac / abs(exact_dot)) if exact_dot != 0 else None

        # Higham Theorem 3.1 exact forward bound: gamma_n * (|x|^T |y|)
        _, _, frac_bits, _ = IEEE_FORMATS[fmt]
        u_frac = Fraction(1, 1 << (frac_bits + 1))
        gamma_frac = (Fraction(n, 1) * u_frac) / (Fraction(1, 1) - Fraction(n, 1) * u_frac)
        bound_frac = gamma_frac * exact_abs_dot
        bound_f64 = float(bound_frac)
        bound_holds = abs_err_frac <= bound_frac

        cond_num = float(exact_abs_dot / abs(exact_dot)) if exact_dot != 0 else None
        rel_bound = float(gamma_frac * (exact_abs_dot / abs(exact_dot))) if exact_dot != 0 else None
        cancellation_detected = bool(
            (cond_num is None and exact_abs_dot > 0) or (cond_num is not None and cond_num > 1e4)
        )
        bits_a = _encode_fraction_to_ieee_bits(Fraction.from_float(acc), fmt)
        bits_ref = _encode_fraction_to_ieee_bits(exact_dot, fmt)
        ulp_err = abs(_ieee_ulp_distance(bits_ref, bits_a, fmt))

        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "higham_error_bounds",
            "kernel": "inner_product",
            "verified": bool(bound_holds),
            "higham_gamma": g_info,
            "n": n,
            "computed_fl": acc,
            "exact_reference_f64": exact_dot_f64,
            "abs_error": abs_err,
            "rel_error": rel_err,
            "ulp_error": ulp_err,
            "abs_dot_norm": float(exact_abs_dot),
            "condition_number": cond_num,
            "higham_forward_bound_abs": bound_f64,
            "higham_forward_bound_rel": rel_bound,
            "higham_backward_delta_rel": gamma_n,
            "higham_bound_holds": bool(bound_holds),
            "catastrophic_cancellation_detected": cancellation_detected,
        }

    # Case B: Matrix multiplication A @ B
    if params.get("A") is not None and params.get("B") is not None:
        raw_a = params["A"]
        raw_b = params["B"]
        if not isinstance(raw_a, list) or not isinstance(raw_b, list) or not raw_a or not raw_b:
            raise ValueError("Parameters 'A' and 'B' must be non-empty 2D numeric lists")
        m_dim = len(raw_a)
        k_dim = len(raw_a[0]) if isinstance(raw_a[0], list) else -1
        if m_dim > MAX_HIGHAM_DIM or k_dim < 1 or k_dim > MAX_HIGHAM_DIM:
            raise ValueError(f"Matrix A dimensions must be within 1..{MAX_HIGHAM_DIM}")
        if len(raw_b) != k_dim or not isinstance(raw_b[0], list):
            raise ValueError("Inner dimensions of A and B must match")
        p_dim = len(raw_b[0])
        if p_dim < 1 or p_dim > MAX_HIGHAM_DIM:
            raise ValueError(f"Matrix B column dimension must be within 1..{MAX_HIGHAM_DIM}")

        A_mat: list[list[float]] = []
        for i, row in enumerate(raw_a):
            vals = _as_float_list(row, f"A[{i}]", min_len=k_dim, max_len=k_dim)
            A_mat.append([_round_float_to_format(v, fmt) for v in vals])
        B_mat: list[list[float]] = []
        for i, row in enumerate(raw_b):
            vals = _as_float_list(row, f"B[{i}]", min_len=p_dim, max_len=p_dim)
            B_mat.append([_round_float_to_format(v, fmt) for v in vals])

        g_info = _higham_gamma(k_dim, fmt)
        _, _, frac_bits, _ = IEEE_FORMATS[fmt]
        u_frac = Fraction(1, 1 << (frac_bits + 1))
        gamma_frac = (Fraction(k_dim, 1) * u_frac) / (Fraction(1, 1) - Fraction(k_dim, 1) * u_frac)

        A_fr = [[Fraction.from_float(v) for v in row] for row in A_mat]
        B_fr = [[Fraction.from_float(v) for v in row] for row in B_mat]

        C_fl = np.zeros((m_dim, p_dim), dtype=np.float64)
        C_ex = np.zeros((m_dim, p_dim), dtype=np.float64)
        C_err = np.zeros((m_dim, p_dim), dtype=np.float64)
        C_bnd = np.zeros((m_dim, p_dim), dtype=np.float64)
        all_comp_hold = True
        max_ratio = 0.0

        for i in range(m_dim):
            for j in range(p_dim):
                acc = 0.0
                ex_sum = Fraction(0)
                abs_sum = Fraction(0)
                for t in range(k_dim):
                    prod = _round_float_to_format(A_mat[i][t] * B_mat[t][j], fmt)
                    acc = _round_float_to_format(acc + prod, fmt)
                    ex_sum += A_fr[i][t] * B_fr[t][j]
                    abs_sum += abs(A_fr[i][t]) * abs(B_fr[t][j])
                err_f = abs(Fraction.from_float(acc) - ex_sum)
                bnd_f = gamma_frac * abs_sum
                if err_f > bnd_f:
                    all_comp_hold = False
                if bnd_f > 0:
                    ratio = float(err_f / bnd_f)
                    if ratio > max_ratio:
                        max_ratio = ratio
                C_fl[i, j] = acc
                C_ex[i, j] = float(ex_sum)
                C_err[i, j] = float(err_f)
                C_bnd[i, j] = float(bnd_f)

        frob_err = float(np.linalg.norm(C_err, ord="fro"))
        frob_abs_prod = float(np.linalg.norm(np.abs(np.array(A_mat)) @ np.abs(np.array(B_mat)), ord="fro"))
        frob_bound = g_info["gamma_n"] * frob_abs_prod
        frob_bound_holds = frob_err <= frob_bound * (1.0 + 1e-12) + 1e-300

        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "higham_error_bounds",
            "kernel": "matmul",
            "verified": bool(all_comp_hold and frob_bound_holds),
            "higham_gamma": g_info,
            "shape_A": [m_dim, k_dim],
            "shape_B": [k_dim, p_dim],
            "max_componentwise_abs_error": float(np.max(C_err)),
            "max_componentwise_bound": float(np.max(C_bnd)),
            "max_error_to_bound_ratio": max_ratio,
            "all_componentwise_bounds_hold": bool(all_comp_hold),
            "frobenius_error": frob_err,
            "higham_frobenius_bound": frob_bound,
            "frobenius_bound_holds": bool(frob_bound_holds),
        }

    # Case C: Analytical gamma_n query only
    n_val = _as_int(params.get("n"), "n", default=64, min_val=1, max_val=1_000_000)
    g_info = _higham_gamma(n_val, fmt)
    return {
        "ok": True,
        "action": "ieee754_ulp_and_rounding_audit",
        "op": "higham_error_bounds",
        "kernel": "analytical",
        "verified": True,
        "higham_gamma": g_info,
    }


def _eval_rump_f64(a: float, b: float) -> float:
    """Standard IEEE-754 binary64 evaluation of Rump's 1988 polynomial."""
    a2 = a * a
    b2 = b * b
    b4 = b2 * b2
    b6 = b4 * b2
    b8 = b4 * b4
    return 333.75 * b6 + a2 * (11.0 * a2 * b2 - b6 - 121.0 * b4 - 2.0) + 5.5 * b8 + a / (2.0 * b)


def _eval_rump_exact(a_fr: Fraction, b_fr: Fraction) -> Fraction:
    a2 = a_fr * a_fr
    b2 = b_fr * b_fr
    b4 = b2 * b2
    b6 = b4 * b2
    b8 = b4 * b4
    return (
        Fraction(1335, 4) * b6
        + a2 * (11 * a2 * b2 - b6 - 121 * b4 - 2)
        + Fraction(11, 2) * b8
        + a_fr / (2 * b_fr)
    )


def _wilkinson_coeffs_exact(n: int) -> list[int]:
    """Exact ascending integer coefficients [c_0, c_1, ..., c_n] of prod_{k=1}^n (x - k)."""
    coeffs = [1]
    for k in range(1, n + 1):
        nxt = [0] * (len(coeffs) + 1)
        for i, c in enumerate(coeffs):
            nxt[i] -= k * c
            nxt[i + 1] += c
        coeffs = nxt
    return coeffs


def _audit_cancellation(params: dict[str, Any]) -> dict[str, Any]:
    case = _as_str(params.get("case"), "case", default="rump_polynomial").lower()

    if case == "rump_polynomial":
        a_fr, _ = _as_fraction_input(params.get("a", 77617.0), "a")
        b_fr, _ = _as_fraction_input(params.get("b", 33096.0), "b")
        if b_fr == 0:
            raise ValueError("Rump polynomial requires b != 0")
        a_f64 = float(a_fr)
        b_f64 = float(b_fr)
        if not (math.isfinite(a_f64) and math.isfinite(b_f64)):
            raise ValueError("Rump inputs a, b must fit in finite binary64")

        f64_val = _eval_rump_f64(a_f64, b_f64)
        exact_fr = _eval_rump_exact(a_fr, b_fr)
        exact_f64 = float(exact_fr)

        with decimal.localcontext() as ctx:
            ctx.prec = _DECIMAL_HIGH_PREC
            exact_dec = decimal.Decimal(exact_fr.numerator) / decimal.Decimal(exact_fr.denominator)
            exact_dec_str = format(exact_dec, ".35g")

        f64_is_finite = math.isfinite(f64_val)
        if f64_is_finite:
            err_fr = abs(Fraction.from_float(f64_val) - exact_fr)
            abs_err = float(err_fr)
            rel_err = float(err_fr / abs(exact_fr)) if exact_fr != 0 else None
            ulp_err = _float64_ulp_distance(exact_f64, f64_val)
            wrong_sign = (f64_val * exact_f64 < 0.0)
        else:
            abs_err = None
            rel_err = None
            ulp_err = None
            wrong_sign = None

        # Compute largest intermediate term magnitude to quantify cancellation factor
        b6 = abs(b_fr) ** 6
        b8 = abs(b_fr) ** 8
        a2 = a_fr * a_fr
        max_term = max(
            Fraction(1335, 4) * b6,
            abs(11 * a2 * a2 * (b_fr * b_fr)),
            a2 * b6,
            Fraction(11, 2) * b8,
        )
        cond_est = float(max_term / abs(exact_fr)) if exact_fr != 0 else None
        catastrophic = bool(
            (not f64_is_finite)
            or (rel_err is not None and rel_err > 1e-6)
            or (cond_est is not None and cond_est > 1e12)
        )
        exact_rat_str = (
            str(exact_fr.numerator)
            if exact_fr.denominator == 1
            else f"{exact_fr.numerator}/{exact_fr.denominator}"
        )
        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "cancellation_audit",
            "case": "rump_polynomial",
            "verified": True,
            "a": a_f64,
            "b": b_f64,
            "naive_float64_value": f64_val if f64_is_finite else None,
            "naive_float64_finite": f64_is_finite,
            "exact_rational": exact_rat_str,
            "exact_decimal_35": exact_dec_str,
            "exact_float64": exact_f64,
            "abs_error": abs_err,
            "rel_error": rel_err,
            "ulp_error": ulp_err,
            "wrong_sign": wrong_sign,
            "cancellation_condition_number": cond_est,
            "catastrophic_cancellation_detected": catastrophic,
        }

    if case == "wilkinson_polynomial":
        n = _as_int(params.get("degree", params.get("n")), "degree", default=20, min_val=2, max_val=MAX_WILKINSON_DEGREE)
        root_k = _as_int(params.get("root_index", params.get("k")), "root_index", default=min(16, n), min_val=1, max_val=n)
        x_eval = _as_float(params.get("expr_x", params.get("x")), "x", default=float(root_k))
        delta = _as_float(params.get("delta"), "delta", default=-math.ldexp(1.0, -23))

        coeffs_exact = _wilkinson_coeffs_exact(n)  # ascending [c_0, ..., c_n]
        coeffs_f64 = [float(c) for c in coeffs_exact]

        # Naive Horner evaluation in float64 using rounded float64 coefficients
        val_f64 = 0.0
        for c in reversed(coeffs_f64):
            val_f64 = val_f64 * x_eval + c

        # Exact Fraction evaluation
        x_fr = Fraction.from_float(x_eval)
        val_exact_fr = Fraction(0)
        abs_horner_fr = Fraction(0)
        abs_x_fr = abs(x_fr)
        for c in reversed(coeffs_exact):
            val_exact_fr = val_exact_fr * x_fr + c
            abs_horner_fr = abs_horner_fr * abs_x_fr + abs(c)

        # Exact Wilkinson root sensitivity |dr_k / dc_{n-1}| = k^(n-1) / ((k-1)! (n-k)!)
        denom_fact = math.factorial(root_k - 1) * math.factorial(n - root_k)
        root_deriv_exact = Fraction(root_k ** (n - 1), denom_fact)
        # Relative condition number of root k w.r.t. c_{n-1}: |c_{n-1}| * |dr_k/dc_{n-1}| / k
        c_nm1 = abs(coeffs_exact[n - 1])
        root_rel_cond = float(Fraction(c_nm1, root_k) * root_deriv_exact)

        # Also check perturbed roots via companion matrix of c_{n-1} + delta
        perturbed_has_complex = False
        max_imag_part = 0.0
        if n <= 20:
            c_pert = list(coeffs_f64)
            c_pert[n - 1] += delta
            # Companion matrix for monic polynomial x^n + c_{n-1} x^{n-1} + ... + c_0
            comp = np.zeros((n, n), dtype=np.float64)
            comp[1:, :-1] = np.eye(n - 1, dtype=np.float64)
            comp[:, -1] = -np.array(c_pert[:-1], dtype=np.float64)
            eigvals = np.linalg.eigvals(comp)
            max_imag_part = float(np.max(np.abs(np.imag(eigvals))))
            perturbed_has_complex = max_imag_part > 1e-4

        eval_abs_err = float(abs(Fraction.from_float(val_f64) - val_exact_fr))
        max_coeff_bits = max(abs(c).bit_length() for c in coeffs_exact)
        coeffs_exact_in_f64 = all(int(float(c)) == c for c in coeffs_exact)
        catastrophic = bool(
            (not coeffs_exact_in_f64)
            or (eval_abs_err > 1.0)
            or (root_rel_cond > 1e6)
            or perturbed_has_complex
        )
        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "cancellation_audit",
            "case": "wilkinson_polynomial",
            "verified": True,
            "degree": n,
            "root_index": root_k,
            "x_eval": x_eval,
            "delta_c_nm1": delta,
            "naive_horner_float64": val_f64,
            "exact_value_f64": float(val_exact_fr),
            "eval_abs_error": eval_abs_err,
            "eval_condition_sum_abs_terms": float(abs_horner_fr),
            "all_coeffs_exact_in_binary64": coeffs_exact_in_f64,
            "max_coeff_bit_length": max_coeff_bits,
            "root_sensitivity_dr_dc_nm1": float(root_deriv_exact),
            "root_relative_condition_number": root_rel_cond,
            "perturbed_max_imag_root_part": max_imag_part,
            "perturbed_complex_roots_induced": perturbed_has_complex,
            "catastrophic_cancellation_detected": catastrophic,
        }

    if case == "quadratic_loss_of_significance":
        a = _as_float(params.get("a"), "a", default=1.0)
        b = _as_float(params.get("b"), "b", default=1e8)
        c = _as_float(params.get("c"), "c", default=1.0)
        if a == 0.0:
            raise ValueError("Quadratic equation requires a != 0")

        disc_f64 = b * b - 4.0 * a * c
        if disc_f64 < 0.0:
            raise ValueError("Quadratic cancellation audit requires real roots (b^2 - 4ac >= 0)")

        sqrt_d = math.sqrt(disc_f64)
        # Naive formula suffers cancellation on the smaller-magnitude root
        if b >= 0.0:
            x_small_naive = (-b + sqrt_d) / (2.0 * a)
            x_large = (-b - sqrt_d) / (2.0 * a)
            x_small_stable = (2.0 * c) / (-b - sqrt_d) if (-b - sqrt_d) != 0.0 else 0.0
        else:
            x_small_naive = (-b - sqrt_d) / (2.0 * a)
            x_large = (-b + sqrt_d) / (2.0 * a)
            x_small_stable = (2.0 * c) / (-b + sqrt_d) if (-b + sqrt_d) != 0.0 else 0.0

        # 100-digit Decimal reference
        with decimal.localcontext() as ctx:
            ctx.prec = _DECIMAL_HIGH_PREC
            da = decimal.Decimal(Fraction.from_float(a).numerator) / decimal.Decimal(Fraction.from_float(a).denominator)
            db = decimal.Decimal(Fraction.from_float(b).numerator) / decimal.Decimal(Fraction.from_float(b).denominator)
            dc = decimal.Decimal(Fraction.from_float(c).numerator) / decimal.Decimal(Fraction.from_float(c).denominator)
            disc_dec = db * db - decimal.Decimal(4) * da * dc
            if disc_dec < 0:
                raise ValueError("Exact discriminant is negative; no real roots")
            s_dec = disc_dec.sqrt()
            if db >= 0:
                x_small_dec = (decimal.Decimal(2) * dc) / (-db - s_dec) if (-db - s_dec) != 0 else decimal.Decimal(0)
            else:
                x_small_dec = (decimal.Decimal(2) * dc) / (-db + s_dec) if (-db + s_dec) != 0 else decimal.Decimal(0)
            x_small_exact_f64 = float(x_small_dec)
            naive_rel = float(abs(decimal.Decimal(x_small_naive) - x_small_dec) / abs(x_small_dec)) if x_small_dec != 0 else abs(x_small_naive)
            stable_rel = float(abs(decimal.Decimal(x_small_stable) - x_small_dec) / abs(x_small_dec)) if x_small_dec != 0 else abs(x_small_stable)

        naive_ulp = _float64_ulp_distance(x_small_exact_f64, x_small_naive)
        stable_ulp = _float64_ulp_distance(x_small_exact_f64, x_small_stable)
        catastrophic = bool(naive_rel > 1e-8 or naive_ulp > 1000)

        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "cancellation_audit",
            "case": "quadratic_loss_of_significance",
            "verified": bool(stable_ulp <= 4),
            "a": a,
            "b": b,
            "c": c,
            "x_large_root": x_large,
            "x_small_naive": x_small_naive,
            "x_small_stabilized": x_small_stable,
            "x_small_exact_f64": x_small_exact_f64,
            "naive_rel_error": naive_rel,
            "stabilized_rel_error": stable_rel,
            "naive_ulp_error": naive_ulp,
            "stabilized_ulp_error": stable_ulp,
            "catastrophic_cancellation_detected": catastrophic,
        }

    if case == "polynomial_horner":
        raw_coeffs = params.get("coeffs")
        if not isinstance(raw_coeffs, list) or not raw_coeffs or len(raw_coeffs) > MAX_POLY_DEGREE + 1:
            raise ValueError(f"polynomial_horner requires non-empty 'coeffs' list of length <= {MAX_POLY_DEGREE + 1}")
        x_fr, _ = _as_fraction_input(params.get("expr_x", params.get("x", 1.0)), "x")
        x_f64 = float(x_fr)
        c_fr_list = [_as_fraction_input(c, f"coeffs[{i}]")[0] for i, c in enumerate(raw_coeffs)]
        c_f64_list = [float(c) for c in c_fr_list]
        deg = len(c_fr_list) - 1

        # Naive Horner in float64
        p_f64 = 0.0
        for c in reversed(c_f64_list):
            p_f64 = p_f64 * x_f64 + c

        # Exact Fraction Horner & condition polynomial p_tilde(|x|)
        p_ex = Fraction(0)
        p_abs = Fraction(0)
        ax = abs(x_fr)
        for c in reversed(c_fr_list):
            p_ex = p_ex * x_fr + c
            p_abs = p_abs * ax + abs(c)

        g2d = _higham_gamma(max(1, 2 * deg), "binary64")
        p_ex_f64 = float(p_ex)
        err_fr = abs(Fraction.from_float(p_f64) - p_ex)
        abs_err = float(err_fr)
        rel_err = float(err_fr / abs(p_ex)) if p_ex != 0 else None
        cond_num = float(p_abs / abs(p_ex)) if p_ex != 0 else None
        horner_bound = g2d["gamma_n"] * float(p_abs)
        ulp_err = _float64_ulp_distance(p_ex_f64, p_f64)

        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "cancellation_audit",
            "case": "polynomial_horner",
            "verified": True,
            "degree": deg,
            "x": x_f64,
            "horner_float64": p_f64,
            "exact_f64": p_ex_f64,
            "abs_error": abs_err,
            "rel_error": rel_err,
            "ulp_error": ulp_err,
            "condition_number": cond_num,
            "higham_horner_bound": horner_bound,
            "higham_bound_holds": bool(abs_err <= horner_bound * (1.0 + 1e-12) + 1e-300),
            "catastrophic_cancellation_detected": bool(
                (cond_num is None and p_abs > 0) or (cond_num is not None and cond_num > 1e6)
            ),
        }

    if case == "subtractive_pair":
        a_fr, _ = _as_fraction_input(params.get("a", "1.000000000001"), "a")
        b_fr, _ = _as_fraction_input(params.get("b", "1.0"), "b")
        a_f64 = float(a_fr)
        b_f64 = float(b_fr)
        diff_f64 = a_f64 - b_f64
        diff_ex = a_fr - b_fr
        diff_ex_f64 = float(diff_ex)
        err_fr = abs(Fraction.from_float(diff_f64) - diff_ex)
        cond_num = float((abs(a_fr) + abs(b_fr)) / abs(diff_ex)) if diff_ex != 0 else None
        rel_err = float(err_fr / abs(diff_ex)) if diff_ex != 0 else None
        ulp_err = _float64_ulp_distance(diff_ex_f64, diff_f64)
        return {
            "ok": True,
            "action": "ieee754_ulp_and_rounding_audit",
            "op": "cancellation_audit",
            "case": "subtractive_pair",
            "verified": True,
            "a_f64": a_f64,
            "b_f64": b_f64,
            "diff_float64": diff_f64,
            "diff_exact_f64": diff_ex_f64,
            "abs_error": float(err_fr),
            "rel_error": rel_err,
            "ulp_error": ulp_err,
            "condition_number": cond_num,
            "catastrophic_cancellation_detected": bool(
                (cond_num is None and (a_fr != 0 or b_fr != 0))
                or (cond_num is not None and cond_num > 1e6)
            ),
        }

    raise ValueError(
        f"Unknown cancellation_audit case '{case}'; expected one of: "
        "rump_polynomial, wilkinson_polynomial, quadratic_loss_of_significance, "
        "polynomial_horner, subtractive_pair"
    )


def solve_ieee754_ulp_and_rounding_audit(params: dict[str, Any]) -> dict[str, Any]:
    op = params.get("op")
    if op is None:
        # Auto-infer op from parameters for convenience
        if "case" in params:
            op_name = "cancellation_audit"
        elif ("x" in params and "y" in params) or ("A" in params and "B" in params):
            op_name = "higham_error_bounds"
        elif "value" in params or "raw_bits_hex" in params:
            op_name = "bit_inspect"
        elif "n" in params:
            op_name = "higham_error_bounds"
        else:
            op_name = "bit_inspect"
    else:
        op_name = _as_str(op, "op").lower()

    if op_name == "bit_inspect":
        return _audit_bit_inspect(params)
    if op_name == "higham_error_bounds":
        return _audit_higham_error_bounds(params)
    if op_name == "cancellation_audit":
        return _audit_cancellation(params)
    raise ValueError(
        f"Unknown ieee754_ulp_and_rounding_audit op '{op_name}'; expected one of: "
        "bit_inspect, higham_error_bounds, cancellation_audit"
    )


# ---------------------------------------------------------------------------
# Action 2: Compensated Exact Summation
# ---------------------------------------------------------------------------
def _generate_summation_preset(preset: str, params: dict[str, Any]) -> list[float]:
    p = preset.strip().lower()
    if p == "neumaier_classic":
        return [1.0, 1e100, 1.0, -1e100]
    if p == "kahan_drift":
        n = _as_int(params.get("n"), "n", default=10_000, min_val=10, max_val=MAX_SUM_LENGTH - 1)
        return [1.0] + [1e-16] * n
    if p == "shewchuk_extreme":
        return [1e40, 1e20, 1.0, -1e40, -1e20, 1e-16, -1e-16, 0.5]
    if p == "cancellation_random":
        n = _as_int(params.get("n"), "n", default=200, min_val=4, max_val=MAX_SUM_LENGTH)
        seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
        scale = _as_float(params.get("scale"), "scale", default=1e12, min_val=1.0, max_val=1e100)
        rng = np.random.default_rng(seed)
        half = n // 2
        big = rng.uniform(0.5, 1.5, size=half) * scale
        tiny = rng.uniform(-1.0, 1.0, size=n - 2 * half) if (n - 2 * half) > 0 else np.array([], dtype=np.float64)
        # Interleave paired big cancellations with unit-scale signal terms
        stream = np.concatenate([big, np.ones(min(10, half)), -big, tiny])
        perm = rng.permutation(len(stream))
        return [float(v) for v in stream[perm][:MAX_SUM_LENGTH]]
    raise ValueError(
        f"Unknown summation preset '{preset}'; expected one of: "
        "neumaier_classic, kahan_drift, shewchuk_extreme, cancellation_random"
    )


def _sum_naive(xs: Sequence[float]) -> float:
    s = 0.0
    for x in xs:
        s += x
    return s


def _sum_kahan(xs: Sequence[float]) -> float:
    s = 0.0
    c = 0.0
    for x in xs:
        y = x - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def _sum_neumaier(xs: Sequence[float]) -> float:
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


def _safe_fraction_to_float(fr: Fraction) -> float | None:
    """Convert Fraction to finite binary64 float, returning None on overflow instead of raising."""
    try:
        v = float(fr)
    except OverflowError:
        return None
    return v if math.isfinite(v) else None


def solve_compensated_exact_summation(params: dict[str, Any]) -> dict[str, Any]:
    if params.get("values") is not None:
        xs = _as_float_list(params["values"], "values", min_len=1, max_len=MAX_SUM_LENGTH)
        source_desc = "custom"
    elif params.get("preset") is not None:
        preset = _as_str(params["preset"], "preset")
        xs = _generate_summation_preset(preset, params)
        source_desc = f"preset:{preset.lower()}"
    else:
        raise ValueError("compensated_exact_summation requires 'values' or 'preset'")

    n = len(xs)

    # Exact Fraction ground truth (exact dyadic representation of each binary64 float)
    exact_sum_fr = Fraction(0)
    exact_abs_sum_fr = Fraction(0)
    for x in xs:
        fx = Fraction.from_float(x)
        exact_sum_fr += fx
        exact_abs_sum_fr += abs(fx)

    exact_rounded_f64 = _safe_fraction_to_float(exact_sum_fr)
    if exact_rounded_f64 is None:
        raise OverflowError("Exact sum overflows IEEE-754 binary64")

    abs_sum_f64_opt = _safe_fraction_to_float(exact_abs_sum_fr)
    exact_abs_sum_f64 = abs_sum_f64_opt if abs_sum_f64_opt is not None else 1e308
    exact_sum_is_zero = (exact_sum_fr == 0)
    if exact_sum_is_zero:
        cond_num: float | None = None if exact_abs_sum_fr > 0 else 1.0
        cond_inf = bool(exact_abs_sum_fr > 0)
    else:
        cond_val = _safe_fraction_to_float(exact_abs_sum_fr / abs(exact_sum_fr))
        if cond_val is not None:
            cond_num = cond_val
            cond_inf = False
        else:
            cond_num = None
            cond_inf = True

    val_naive = _sum_naive(xs)
    val_kahan = _sum_kahan(xs)
    val_neumaier = _sum_neumaier(xs)
    val_shewchuk = math.fsum(xs)

    for label, v in (
        ("naive", val_naive),
        ("kahan", val_kahan),
        ("neumaier", val_neumaier),
        ("shewchuk_fsum", val_shewchuk),
    ):
        if not math.isfinite(v):
            raise OverflowError(f"Summation method '{label}' overflowed binary64")

    ulp_ref = math.ulp(exact_rounded_f64)
    ulp_ref_fr = Fraction.from_float(ulp_ref) if ulp_ref > 0.0 else None

    def _score_method(val: float) -> dict[str, Any]:
        err_fr = abs(Fraction.from_float(val) - exact_sum_fr)
        abs_err = _safe_fraction_to_float(err_fr)
        if abs_err is None:
            abs_err = 1e308
        rel_err = _safe_fraction_to_float(err_fr / abs(exact_sum_fr)) if not exact_sum_is_zero else None
        ulp_err_int = _float64_ulp_distance(exact_rounded_f64, val)
        ulp_err_cont = _safe_fraction_to_float(err_fr / ulp_ref_fr) if ulp_ref_fr is not None else 0.0
        return {
            "value": val,
            "abs_error": abs_err,
            "rel_error": rel_err,
            "ulp_error": ulp_err_int,
            "ulp_error_continuous": ulp_err_cont,
            "exact_f64_match": bool(val == exact_rounded_f64),
        }

    methods = {
        "naive": _score_method(val_naive),
        "kahan": _score_method(val_kahan),
        "neumaier": _score_method(val_neumaier),
        "shewchuk_fsum": _score_method(val_shewchuk),
    }

    # Higham naive summation worst-case error bound: gamma_{n-1} * sum(|x_i|)
    u_fr = Fraction(1, 1 << 53)
    nm1 = max(1, n - 1)
    gamma_fr = Fraction(nm1, 1) * u_fr / (Fraction(1, 1) - Fraction(nm1, 1) * u_fr)
    higham_naive_bound_fr = gamma_fr * exact_abs_sum_fr
    naive_err_fr = abs(Fraction.from_float(val_naive) - exact_sum_fr)
    higham_naive_bound_holds = bool(naive_err_fr <= higham_naive_bound_fr)

    # Shewchuk math.fsum must be correctly rounded (0 ULP error from exact_rounded_f64)
    shewchuk_exact_verified = bool(methods["shewchuk_fsum"]["ulp_error"] == 0)

    ranking = sorted(methods.keys(), key=lambda m: (methods[m]["abs_error"], methods[m]["ulp_error"]))

    if cond_inf or (cond_num is not None and cond_num >= 1e12):
        severity = "catastrophic"
    elif cond_num is not None and cond_num >= 1e6:
        severity = "ill_conditioned"
    elif cond_num is not None and cond_num >= 1e2:
        severity = "moderate"
    else:
        severity = "well_conditioned"

    exact_rat_str = (
        str(exact_sum_fr.numerator)
        if exact_sum_fr.denominator == 1
        else f"{exact_sum_fr.numerator}/{exact_sum_fr.denominator}"
    )
    if len(exact_rat_str) > 256:
        exact_rat_str = exact_rat_str[:253] + "..."

    hb_f64 = _safe_fraction_to_float(higham_naive_bound_fr)
    return {
        "ok": True,
        "action": "compensated_exact_summation",
        "verified": bool(shewchuk_exact_verified and higham_naive_bound_holds),
        "source": source_desc,
        "count": n,
        "exact_fraction_str": exact_rat_str,
        "exact_rounded_float64": exact_rounded_f64,
        "exact_sum_is_zero": exact_sum_is_zero,
        "sum_abs_magnitudes": exact_abs_sum_f64,
        "condition_number": cond_num,
        "condition_number_infinite": cond_inf,
        "cancellation_severity": severity,
        "methods": methods,
        "ranking_best_to_worst": ranking,
        "higham_naive_bound": hb_f64 if hb_f64 is not None else 1e308,
        "higham_naive_bound_holds": higham_naive_bound_holds,
        "shewchuk_exact_f64_verified": shewchuk_exact_verified,
    }


# ---------------------------------------------------------------------------
# Action 3: Sound Outward-Rounded IEEE-754 Interval Arithmetic & Krawczyk Cert
# ---------------------------------------------------------------------------
def _rd(x: float) -> float:
    if not math.isfinite(x):
        raise OverflowError(f"Interval overflow/non-finite bound: {x!r}")
    r = math.nextafter(x, -math.inf)
    if not math.isfinite(r):
        raise OverflowError("Interval lower bound underflowed/overflowed to non-finite")
    return r


def _ru(x: float) -> float:
    if not math.isfinite(x):
        raise OverflowError(f"Interval overflow/non-finite bound: {x!r}")
    r = math.nextafter(x, math.inf)
    if not math.isfinite(r):
        raise OverflowError("Interval upper bound overflowed to non-finite")
    return r


def _rd2(x: float) -> float:
    """Two-ULP outward downward rounding for libm transcendentals (<= 1 ULP accuracy)."""
    return _rd(_rd(x))


def _ru2(x: float) -> float:
    """Two-ULP outward upward rounding for libm transcendentals (<= 1 ULP accuracy)."""
    return _ru(_ru(x))


class Interval:
    """Sound IEEE-754 outward-rounded closed real interval [lo, hi]."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: float, hi: float) -> None:
        flo = float(lo)
        fhi = float(hi)
        if not (math.isfinite(flo) and math.isfinite(fhi)):
            raise OverflowError(f"Non-finite interval endpoint: [{flo!r}, {fhi!r}]")
        if flo > fhi:
            raise ValueError(f"Empty/inverted interval: [{flo}, {fhi}]")
        self.lo = 0.0 if flo == 0.0 else flo
        self.hi = 0.0 if fhi == 0.0 else fhi

    @classmethod
    def point(cls, x: float) -> Interval:
        return cls(x, x)

    @classmethod
    def from_fraction(cls, fr: Fraction) -> Interval:
        f = float(fr)
        if not math.isfinite(f):
            raise OverflowError("Fraction overflows binary64 interval")
        r = Fraction.from_float(f)
        if r == fr:
            return cls(f, f)
        if r < fr:
            return cls(f, _ru(f))
        return cls(_rd(f), f)

    @property
    def mid(self) -> float:
        # Overflow-safe midpoint guaranteed inside [lo, hi]
        m = self.lo + 0.5 * (self.hi - self.lo)
        if not math.isfinite(m):
            m = 0.5 * self.lo + 0.5 * self.hi
        return min(max(m, self.lo), self.hi)

    @property
    def width(self) -> float:
        if self.lo == self.hi:
            return 0.0
        return _ru(self.hi - self.lo)

    @property
    def mag(self) -> float:
        return max(abs(self.lo), abs(self.hi))

    def contains_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def subset_of(self, other: Interval) -> bool:
        return self.lo >= other.lo and self.hi <= other.hi

    def strict_subset_of(self, other: Interval) -> bool:
        return self.lo > other.lo and self.hi < other.hi

    def intersect(self, other: Interval) -> Interval | None:
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi:
            return None
        return Interval(lo, hi)

    def hull(self, other: Interval) -> Interval:
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __add__(self, other: Interval) -> Interval:
        s_lo = self.lo + other.lo
        lo = s_lo if (self.lo == 0.0 or other.lo == 0.0 or s_lo == 0.0) else _rd(s_lo)
        s_hi = self.hi + other.hi
        hi = s_hi if (self.hi == 0.0 or other.hi == 0.0 or s_hi == 0.0) else _ru(s_hi)
        return Interval(lo, hi)

    def __sub__(self, other: Interval) -> Interval:
        s_lo = self.lo - other.hi
        lo = s_lo if (self.lo == 0.0 or other.hi == 0.0 or s_lo == 0.0) else _rd(s_lo)
        s_hi = self.hi - other.lo
        hi = s_hi if (self.hi == 0.0 or other.lo == 0.0 or s_hi == 0.0) else _ru(s_hi)
        return Interval(lo, hi)

    def __mul__(self, other: Interval) -> Interval:
        lows: list[float] = []
        highs: list[float] = []
        for a in (self.lo, self.hi):
            for b in (other.lo, other.hi):
                if a == 0.0 or b == 0.0:
                    lows.append(0.0)
                    highs.append(0.0)
                else:
                    p = a * b
                    if not math.isfinite(p):
                        raise OverflowError("Interval multiplication overflow")
                    lows.append(_rd(p))
                    highs.append(_ru(p))
        return Interval(min(lows), max(highs))

    def __truediv__(self, other: Interval) -> Interval:
        if other.contains_zero():
            raise ZeroDivisionError("Interval division by interval containing zero")
        lows: list[float] = []
        highs: list[float] = []
        for a in (self.lo, self.hi):
            for b in (other.lo, other.hi):
                if a == 0.0:
                    lows.append(0.0)
                    highs.append(0.0)
                else:
                    q = a / b
                    if not math.isfinite(q):
                        raise OverflowError("Interval division overflow")
                    lows.append(_rd(q))
                    highs.append(_ru(q))
        return Interval(min(lows), max(highs))


def _iv_pow_pos_scalar(x: float, n: int) -> Interval:
    """Outward-rounded enclosure of x^n for scalar x and integer n >= 0."""
    if n == 0:
        return Interval(1.0, 1.0)
    if n == 1:
        return Interval(x, x)
    res = Interval(1.0, 1.0)
    base = Interval(x, x)
    exp = n
    while exp > 0:
        if exp & 1:
            res = res * base
        exp >>= 1
        if exp > 0:
            base = base * base
    return res


def _iv_pow_int(x: Interval, n: int) -> Interval:
    """Tight, sound outward-rounded interval integer power X^n (n >= 0)."""
    if n < 0:
        return Interval(1.0, 1.0) / _iv_pow_int(x, -n)
    if n == 0:
        return Interval(1.0, 1.0)
    if n == 1:
        return x
    if n % 2 == 0:
        if x.lo <= 0.0 <= x.hi:
            top = _iv_pow_pos_scalar(max(abs(x.lo), abs(x.hi)), n).hi
            return Interval(0.0, top)
        if x.hi < 0.0:
            return Interval(_iv_pow_pos_scalar(x.hi, n).lo, _iv_pow_pos_scalar(x.lo, n).hi)
        return Interval(_iv_pow_pos_scalar(x.lo, n).lo, _iv_pow_pos_scalar(x.hi, n).hi)
    # Odd positive n: strictly increasing on R
    return Interval(_iv_pow_pos_scalar(x.lo, n).lo, _iv_pow_pos_scalar(x.hi, n).hi)


def _decimal_pi() -> decimal.Decimal:
    """Compute pi to 60 digits deterministically via Machin's formula (pure stdlib)."""
    with decimal.localcontext() as ctx:
        ctx.prec = _DECIMAL_TRIG_PREC + 10

        def _atan_inv(m: int) -> decimal.Decimal:
            m2 = m * m
            term = decimal.Decimal(1) / decimal.Decimal(m)
            total = term
            k = 1
            while True:
                term = -term / m2
                add = term / decimal.Decimal(2 * k + 1)
                if add == 0:
                    break
                total += add
                k += 1
            return total

        pi_val = decimal.Decimal(4) * (decimal.Decimal(4) * _atan_inv(5) - _atan_inv(239))
    return +pi_val


_PI_DEC_60 = _decimal_pi()


def _interval_contains_pi_multiple(lo: float, hi: float, offset_half_pi: int) -> bool:
    """Exact check whether [lo, hi] contains (2k + offset_half_pi/2)*pi, i.e. offset*pi/2 + 2*k*pi."""
    with decimal.localcontext() as ctx:
        ctx.prec = _DECIMAL_TRIG_PREC
        two_pi = decimal.Decimal(2) * _PI_DEC_60
        shift = decimal.Decimal(offset_half_pi) * _PI_DEC_60 / decimal.Decimal(2)
        d_lo = decimal.Decimal(Fraction.from_float(lo).numerator) / decimal.Decimal(Fraction.from_float(lo).denominator)
        d_hi = decimal.Decimal(Fraction.from_float(hi).numerator) / decimal.Decimal(Fraction.from_float(hi).denominator)
        k_min = math.ceil((d_lo - shift) / two_pi)
        k_max = math.floor((d_hi - shift) / two_pi)
        return k_min <= k_max


def _iv_sin(x: Interval) -> Interval:
    if x.hi - x.lo >= 2.0 * math.pi:
        return Interval(-1.0, 1.0)
    s1 = math.sin(x.lo)
    s2 = math.sin(x.hi)
    lo = max(-1.0, min(_rd2(s1), _rd2(s2)))
    hi = min(1.0, max(_ru2(s1), _ru2(s2)))
    if _interval_contains_pi_multiple(x.lo, x.hi, 1):  # pi/2 + 2kpi
        hi = 1.0
    if _interval_contains_pi_multiple(x.lo, x.hi, 3):  # 3pi/2 + 2kpi
        lo = -1.0
    return Interval(lo, hi)


def _iv_cos(x: Interval) -> Interval:
    if x.hi - x.lo >= 2.0 * math.pi:
        return Interval(-1.0, 1.0)
    c1 = math.cos(x.lo)
    c2 = math.cos(x.hi)
    lo = max(-1.0, min(_rd2(c1), _rd2(c2)))
    hi = min(1.0, max(_ru2(c1), _ru2(c2)))
    if _interval_contains_pi_multiple(x.lo, x.hi, 0):  # 2kpi
        hi = 1.0
    if _interval_contains_pi_multiple(x.lo, x.hi, 2):  # pi + 2kpi
        lo = -1.0
    return Interval(lo, hi)


def _iv_exp(x: Interval) -> Interval:
    if x.hi > 709.0:
        raise OverflowError("Interval exp() overflow")
    lo = max(0.0, _rd2(math.exp(x.lo))) if x.lo > -745.0 else 0.0
    hi = _ru2(math.exp(x.hi))
    return Interval(lo, hi)


def _iv_log(x: Interval) -> Interval:
    if x.lo <= 0.0:
        raise ValueError("Interval log() domain error: interval contains non-positive values")
    return Interval(_rd2(math.log(x.lo)), _ru2(math.log(x.hi)))


def _iv_sqrt(x: Interval) -> Interval:
    if x.lo < 0.0:
        raise ValueError("Interval sqrt() domain error: interval contains negative values")
    lo = 0.0 if x.lo == 0.0 else max(0.0, _rd(math.sqrt(x.lo)))
    hi = 0.0 if x.hi == 0.0 else _ru(math.sqrt(x.hi))
    return Interval(lo, hi)


class IntervalDual:
    """Forward-mode Automatic Differentiation over outward-rounded Intervals: (f(X), f'(X))."""

    __slots__ = ("val", "der")

    def __init__(self, val: Interval, der: Interval) -> None:
        self.val = val
        self.der = der

    def __neg__(self) -> IntervalDual:
        return IntervalDual(-self.val, -self.der)

    def __add__(self, other: IntervalDual) -> IntervalDual:
        return IntervalDual(self.val + other.val, self.der + other.der)

    def __sub__(self, other: IntervalDual) -> IntervalDual:
        return IntervalDual(self.val - other.val, self.der - other.der)

    def __mul__(self, other: IntervalDual) -> IntervalDual:
        return IntervalDual(
            self.val * other.val,
            self.der * other.val + self.val * other.der,
        )

    def __truediv__(self, other: IntervalDual) -> IntervalDual:
        v = self.val / other.val
        denom = _iv_pow_int(other.val, 2)
        d = (self.der * other.val - self.val * other.der) / denom
        return IntervalDual(v, d)


# Safe hand-written tokenizer & recursive-descent expression AST (ZERO eval/exec/compile!)
def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    if len(expr) > MAX_EXPR_LEN:
        raise ValueError(f"Expression exceeds max length ({MAX_EXPR_LEN})")
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or ch == ".":
            start = i
            has_dot = (ch == ".")
            i += 1
            while i < n and (expr[i].isdigit() or (expr[i] == "." and not has_dot)):
                if expr[i] == ".":
                    has_dot = True
                i += 1
            if i < n and expr[i] in ("e", "E"):
                i += 1
                if i < n and expr[i] in ("+", "-"):
                    i += 1
                exp_start = i
                while i < n and expr[i].isdigit():
                    i += 1
                if i == exp_start:
                    raise ValueError(f"Malformed exponent in expression at position {start}")
            tokens.append(("NUM", expr[start:i]))
        elif ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (expr[i].isalnum() or expr[i] == "_"):
                i += 1
            tokens.append(("IDENT", expr[start:i]))
        elif ch == "*" and i + 1 < n and expr[i + 1] == "*":
            tokens.append(("POW", "**"))
            i += 2
        elif ch == "^":
            tokens.append(("POW", "^"))
            i += 1
        elif ch in "+-*/()":
            tokens.append((ch, ch))
            i += 1
        else:
            raise ValueError(f"Unsupported character '{ch}' in expression at position {i}")
        if len(tokens) > MAX_EXPR_TOKENS:
            raise ValueError(f"Expression exceeds max token count ({MAX_EXPR_TOKENS})")
    tokens.append(("EOF", ""))
    return tokens


_ALLOWED_EXPR_FUNCS = frozenset({"sin", "cos", "exp", "log", "sqrt"})


class _ExprParser:
    """Hand-written LL(1) recursive-descent parser for smooth 1D real expressions."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0

    def _peek(self) -> tuple[str, str]:
        return self.tokens[self.pos]

    def _consume(self, expected_kind: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        if expected_kind is not None and tok[0] != expected_kind:
            raise ValueError(f"Expected '{expected_kind}', got '{tok[1] or tok[0]}'")
        self.pos += 1
        return tok

    def parse(self) -> tuple[Any, ...]:
        node = self._parse_add()
        if self._peek()[0] != "EOF":
            raise ValueError(f"Unexpected trailing token '{self._peek()[1]}'")
        return node

    def _parse_add(self) -> tuple[Any, ...]:
        node = self._parse_mul()
        while self._peek()[0] in ("+", "-"):
            op = self._consume()[0]
            rhs = self._parse_mul()
            node = ("BIN", op, node, rhs)
        return node

    def _parse_mul(self) -> tuple[Any, ...]:
        node = self._parse_unary()
        while self._peek()[0] in ("*", "/"):
            op = self._consume()[0]
            rhs = self._parse_unary()
            node = ("BIN", op, node, rhs)
        return node

    def _parse_unary(self) -> tuple[Any, ...]:
        if self._peek()[0] == "+":
            self._consume("+")
            return self._parse_unary()
        if self._peek()[0] == "-":
            self._consume("-")
            return ("NEG", self._parse_unary())
        return self._parse_pow()

    def _parse_pow(self) -> tuple[Any, ...]:
        base = self._parse_primary()
        if self._peek()[0] == "POW":
            self._consume("POW")
            exp_node = self._parse_unary()
            return ("POW", base, exp_node)
        return base

    def _parse_primary(self) -> tuple[Any, ...]:
        self.depth += 1
        if self.depth > MAX_EXPR_DEPTH:
            raise ValueError(f"Expression nesting exceeds max depth ({MAX_EXPR_DEPTH})")
        try:
            kind, text = self._peek()
            if kind == "NUM":
                self._consume("NUM")
                fr = Fraction(text)
                return ("CONST", Interval.from_fraction(fr), fr)
            if kind == "IDENT":
                self._consume("IDENT")
                low = text.lower()
                if low == "x":
                    return ("VAR",)
                if low == "pi":
                    return ("CONST", Interval(_rd(math.pi), _ru(math.pi)), None)
                if low == "e":
                    return ("CONST", Interval(_rd(math.e), _ru(math.e)), None)
                if low in _ALLOWED_EXPR_FUNCS:
                    self._consume("(")
                    arg = self._parse_add()
                    self._consume(")")
                    return ("FUNC", low, arg)
                raise ValueError(f"Unknown identifier '{text}' in expression (allowed: x, pi, e, sin, cos, exp, log, sqrt)")
            if kind == "(":
                self._consume("(")
                inner = self._parse_add()
                self._consume(")")
                return inner
            raise ValueError(f"Unexpected token '{text or kind}' in expression")
        finally:
            self.depth -= 1


def _eval_expr_ast_dual(node: tuple[Any, ...], x_dual: IntervalDual) -> IntervalDual:
    tag = node[0]
    if tag == "VAR":
        return x_dual
    if tag == "CONST":
        return IntervalDual(node[1], Interval(0.0, 0.0))
    if tag == "NEG":
        return -_eval_expr_ast_dual(node[1], x_dual)
    if tag == "BIN":
        op = node[1]
        lhs = _eval_expr_ast_dual(node[2], x_dual)
        rhs = _eval_expr_ast_dual(node[3], x_dual)
        if op == "+":
            return lhs + rhs
        if op == "-":
            return lhs - rhs
        if op == "*":
            return lhs * rhs
        if op == "/":
            return lhs / rhs
        raise ValueError(f"Unsupported binary op {op!r}")
    if tag == "POW":
        base = _eval_expr_ast_dual(node[1], x_dual)
        exp_ast = node[2]
        # Require integer exponent (positive or negative) for exact interval power
        sign = 1
        inner = exp_ast
        if inner[0] == "NEG":
            sign = -1
            inner = inner[1]
        if inner[0] != "CONST" or inner[2] is None or inner[2].denominator != 1:
            raise ValueError("Interval expression exponent must be an integer constant")
        n = sign * int(inner[2].numerator)
        if abs(n) > MAX_POLY_DEGREE:
            raise ValueError(f"Integer exponent |{n}| exceeds cap ({MAX_POLY_DEGREE})")
        val = _iv_pow_int(base.val, n)
        if n == 0:
            der = Interval(0.0, 0.0)
        else:
            der = Interval(float(n), float(n)) * _iv_pow_int(base.val, n - 1) * base.der
        return IntervalDual(val, der)
    if tag == "FUNC":
        fname = node[1]
        arg = _eval_expr_ast_dual(node[2], x_dual)
        if fname == "sin":
            return IntervalDual(_iv_sin(arg.val), _iv_cos(arg.val) * arg.der)
        if fname == "cos":
            return IntervalDual(_iv_cos(arg.val), (-_iv_sin(arg.val)) * arg.der)
        if fname == "exp":
            ev = _iv_exp(arg.val)
            return IntervalDual(ev, ev * arg.der)
        if fname == "log":
            return IntervalDual(_iv_log(arg.val), arg.der / arg.val)
        if fname == "sqrt":
            sv = _iv_sqrt(arg.val)
            return IntervalDual(sv, arg.der / (Interval(2.0, 2.0) * sv))
        raise ValueError(f"Unsupported function {fname!r}")
    raise ValueError(f"Invalid AST node tag {tag!r}")


def _poly_horner_interval(coeffs_iv: list[Interval], x: Interval) -> Interval:
    acc = coeffs_iv[-1]
    for c in reversed(coeffs_iv[:-1]):
        acc = acc * x + c
    return acc


def _poly_deriv_coeffs(coeffs_iv: list[Interval]) -> list[Interval]:
    if len(coeffs_iv) <= 1:
        return [Interval(0.0, 0.0)]
    return [Interval(float(k), float(k)) * coeffs_iv[k] for k in range(1, len(coeffs_iv))]


def _build_interval_evaluator(params: dict[str, Any]) -> tuple[Any, str]:
    """Build a sound interval evaluator returning `(f(X), f'(X))` for polynomial/smooth inputs."""
    has_coeffs = params.get("coeffs") is not None
    has_expr = params.get("expression") is not None
    has_smooth = params.get("smooth_terms") is not None

    if not (has_coeffs or has_expr or has_smooth):
        raise ValueError("verified_interval_root_cert requires 'coeffs', 'expression', or 'smooth_terms'")

    poly_coeffs_iv: list[Interval] | None = None
    poly_dcoeffs_iv: list[Interval] | None = None
    if has_coeffs:
        raw_c = params["coeffs"]
        if not isinstance(raw_c, list) or not raw_c or len(raw_c) > MAX_POLY_DEGREE + 1:
            raise ValueError(f"'coeffs' must be a non-empty list of length <= {MAX_POLY_DEGREE + 1}")
        order = _as_str(params.get("coeffs_order"), "coeffs_order", default="ascending").lower()
        if order not in ("ascending", "descending"):
            raise ValueError("'coeffs_order' must be 'ascending' or 'descending'")
        ordered = list(raw_c) if order == "ascending" else list(reversed(raw_c))
        poly_coeffs_iv = [Interval.from_fraction(_as_fraction_input(c, f"coeffs[{i}]")[0]) for i, c in enumerate(ordered)]
        poly_dcoeffs_iv = _poly_deriv_coeffs(poly_coeffs_iv)

    smooth_specs: list[tuple[str, Interval, Interval, Interval]] = []
    if has_smooth:
        raw_s = params["smooth_terms"]
        if not isinstance(raw_s, list) or len(raw_s) > 32:
            raise ValueError("'smooth_terms' must be a list of <= 32 term dicts")
        for idx, term in enumerate(raw_s):
            if not isinstance(term, dict):
                raise ValueError(f"smooth_terms[{idx}] must be an object")
            kind = _as_str(term.get("kind"), f"smooth_terms[{idx}].kind").lower()
            if kind not in _ALLOWED_EXPR_FUNCS:
                raise ValueError(f"smooth_terms[{idx}].kind must be one of {sorted(_ALLOWED_EXPR_FUNCS)}")
            coeff = Interval.from_fraction(_as_fraction_input(term.get("coeff", 1.0), f"smooth_terms[{idx}].coeff")[0])
            freq = Interval.from_fraction(_as_fraction_input(term.get("freq", 1.0), f"smooth_terms[{idx}].freq")[0])
            phase = Interval.from_fraction(_as_fraction_input(term.get("phase", 0.0), f"smooth_terms[{idx}].phase")[0])
            smooth_specs.append((kind, coeff, freq, phase))

    expr_ast: tuple[Any, ...] | None = None
    if has_expr:
        expr_str = _as_str(params["expression"], "expression", max_len=MAX_EXPR_LEN)
        if not expr_str:
            raise ValueError("'expression' cannot be empty")
        tokens = _tokenize_expr(expr_str)
        expr_ast = _ExprParser(tokens).parse()

    # Check non-constant trivial zero polynomial
    if poly_coeffs_iv is not None and not smooth_specs and expr_ast is None:
        if all(c.lo == 0.0 and c.hi == 0.0 for c in poly_coeffs_iv):
            raise ValueError("Identically zero polynomial has infinitely many roots; cannot certify isolated root")

    def _eval_raw(x: Interval) -> tuple[Interval, Interval]:
        total_val = Interval(0.0, 0.0)
        total_der = Interval(0.0, 0.0)
        if poly_coeffs_iv is not None and poly_dcoeffs_iv is not None:
            total_val = total_val + _poly_horner_interval(poly_coeffs_iv, x)
            total_der = total_der + _poly_horner_interval(poly_dcoeffs_iv, x)
        if smooth_specs:
            for kind, coeff, freq, phase in smooth_specs:
                arg = freq * x + phase
                if kind == "sin":
                    v = _iv_sin(arg)
                    d = _iv_cos(arg) * freq
                elif kind == "cos":
                    v = _iv_cos(arg)
                    d = (-_iv_sin(arg)) * freq
                elif kind == "exp":
                    v = _iv_exp(arg)
                    d = v * freq
                elif kind == "log":
                    v = _iv_log(arg)
                    d = freq / arg
                else:  # sqrt
                    v = _iv_sqrt(arg)
                    d = freq / (Interval(2.0, 2.0) * v)
                total_val = total_val + coeff * v
                total_der = total_der + coeff * d
        if expr_ast is not None:
            dual = _eval_expr_ast_dual(expr_ast, IntervalDual(x, Interval(1.0, 1.0)))
            total_val = total_val + dual.val
            total_der = total_der + dual.der
        return total_val, total_der

    def _eval_tight(x: Interval) -> tuple[Interval, Interval]:
        """Evaluate f(X), f'(X) and tighten f(X) via Mean-Value Form intersection."""
        val_raw, der = _eval_raw(x)
        if x.lo == x.hi:
            return val_raw, der
        m = x.mid
        fm, _ = _eval_raw(Interval.point(m))
        mvf = fm + der * (x - Interval.point(m))
        inter = val_raw.intersect(mvf)
        return (inter if inter is not None else val_raw), der

    kind_desc = "expression" if has_expr else ("polynomial_plus_smooth" if (has_coeffs and has_smooth) else ("polynomial" if has_coeffs else "smooth"))
    return _eval_tight, kind_desc


def _krawczyk_and_newton_step(eval_fn: Any, x: Interval) -> dict[str, Any]:
    """Evaluate sound Krawczyk operator K(X) and Interval Newton operator N(X) on X."""
    m = x.mid
    m_iv = Interval.point(m)
    fx, dfx = eval_fn(x)
    fm, _ = eval_fn(m_iv)

    # Krawczyk operator: K(X) = m - Y*f(m) + (1 - Y*f'(X))*(X - m)
    df_mid = dfx.mid
    krawczyk_iv: Interval | None = None
    krawczyk_subset_int = False
    krawczyk_subset = False
    krawczyk_disjoint = False
    contraction_factor: float | None = None

    if df_mid != 0.0 and math.isfinite(1.0 / df_mid):
        y_scalar = 1.0 / df_mid
        y_iv = Interval.point(y_scalar)
        one_minus_y_df = Interval(1.0, 1.0) - y_iv * dfx
        contraction_factor = one_minus_y_df.mag
        krawczyk_iv = m_iv - y_iv * fm + one_minus_y_df * (x - m_iv)
        krawczyk_subset_int = krawczyk_iv.strict_subset_of(x)
        krawczyk_subset = krawczyk_iv.subset_of(x)
        krawczyk_disjoint = krawczyk_iv.intersect(x) is None

    # Interval Newton operator: N(X) = m - f(m) / f'(X), valid when 0 not in f'(X)
    newton_iv: Interval | None = None
    newton_subset_int = False
    newton_subset = False
    newton_disjoint = False
    deriv_contains_zero = dfx.contains_zero()

    if not deriv_contains_zero:
        newton_iv = m_iv - (fm / dfx)
        newton_subset_int = newton_iv.strict_subset_of(x)
        newton_subset = newton_iv.subset_of(x)
        newton_disjoint = newton_iv.intersect(x) is None

    # Formal theorems:
    # 1. K(X) subset int(X) AND contraction_factor < 1 => existence & uniqueness in K(X) subset X
    # 2. 0 not in f'(X) AND N(X) subset X => existence & uniqueness in N(X) subset X
    # 3. 0 not in f(X) OR K(X) cap X == empty OR N(X) cap X == empty => NO root in X
    krawczyk_certifies_unique = bool(
        krawczyk_subset_int and (contraction_factor is not None and contraction_factor < 1.0)
    )
    newton_certifies_unique = bool((not deriv_contains_zero) and newton_subset)
    no_root = bool((not fx.contains_zero()) or krawczyk_disjoint or newton_disjoint)

    return {
        "x": x,
        "fx": fx,
        "dfx": dfx,
        "fm": fm,
        "mid": m,
        "krawczyk": krawczyk_iv,
        "newton": newton_iv,
        "krawczyk_subset_int": krawczyk_subset_int,
        "krawczyk_subset": krawczyk_subset,
        "krawczyk_disjoint": krawczyk_disjoint,
        "contraction_factor": contraction_factor,
        "newton_subset_int": newton_subset_int,
        "newton_subset": newton_subset,
        "newton_disjoint": newton_disjoint,
        "deriv_contains_zero": deriv_contains_zero,
        "krawczyk_certifies_unique": krawczyk_certifies_unique,
        "newton_certifies_unique": newton_certifies_unique,
        "no_root_proved": no_root,
    }


def solve_verified_interval_root_cert(params: dict[str, Any]) -> dict[str, Any]:
    a = _as_float(params.get("a"), "a")
    b = _as_float(params.get("b"), "b")
    if not (a < b):
        raise ValueError(f"Interval bracket requires a < b, got [{a}, {b}]")

    target_width = _as_float(
        params.get("target_width"),
        "target_width",
        default=1e-12,
        min_val=1e-15,
        max_val=1e-1,
    )
    max_iter = _as_int(params.get("max_iter"), "max_iter", default=120, min_val=1, max_val=MAX_INTERVAL_ITERS)
    tighten = _as_bool(params.get("tighten"), "tighten", default=True)

    eval_fn, expr_kind = _build_interval_evaluator(params)
    x0 = Interval(a, b)
    init_step = _krawczyk_and_newton_step(eval_fn, x0)

    def _iv_to_list(iv: Interval | None) -> list[float] | None:
        return [iv.lo, iv.hi] if iv is not None else None

    initial_report = {
        "bracket": [x0.lo, x0.hi],
        "width": x0.width,
        "f_enclosure": _iv_to_list(init_step["fx"]),
        "df_enclosure": _iv_to_list(init_step["dfx"]),
        "krawczyk_interval": _iv_to_list(init_step["krawczyk"]),
        "newton_interval": _iv_to_list(init_step["newton"]),
        "krawczyk_subset_int": init_step["krawczyk_subset_int"],
        "newton_subset": init_step["newton_subset"],
        "contraction_factor": init_step["contraction_factor"],
        "existence_certified": bool(init_step["krawczyk_certifies_unique"] or init_step["newton_certifies_unique"]),
        "uniqueness_certified": bool(init_step["krawczyk_certifies_unique"] or init_step["newton_certifies_unique"]),
        "no_root_proved": init_step["no_root_proved"],
    }

    # Immediate proof of NO root in [a, b]
    if init_step["no_root_proved"]:
        return {
            "ok": True,
            "action": "verified_interval_root_cert",
            "expression_kind": expr_kind,
            "verified": True,
            "status": "proved_no_root",
            "existence_certified": False,
            "uniqueness_certified": False,
            "global_uniqueness_in_bracket": False,
            "no_root_certified": True,
            "singular_derivative_detected": False,
            "initial_assessment": initial_report,
            "final_enclosure": None,
            "final_width": None,
            "iterations": 0,
            "pruned_subintervals": 1,
        }

    # Branch-and-prune Interval Newton + Krawczyk + Bisection solver
    worklist: list[Interval] = [x0]
    certified_roots: list[dict[str, Any]] = []
    uncertain_boxes: list[Interval] = []
    pruned_count = 0
    iterations = 0

    if not tighten:
        # Single-box certification only
        step = init_step
        is_cert = bool(step["krawczyk_certifies_unique"] or step["newton_certifies_unique"])
        return {
            "ok": True,
            "action": "verified_interval_root_cert",
            "expression_kind": expr_kind,
            "verified": is_cert,
            "status": "certified_unique_root" if is_cert else "inconclusive_without_tightening",
            "existence_certified": is_cert,
            "uniqueness_certified": is_cert,
            "global_uniqueness_in_bracket": is_cert,
            "no_root_certified": False,
            "singular_derivative_detected": bool(step["deriv_contains_zero"]),
            "initial_assessment": initial_report,
            "final_enclosure": [x0.lo, x0.hi],
            "final_midpoint": x0.mid,
            "final_width": x0.width,
            "krawczyk_cert_box": [x0.lo, x0.hi] if step["krawczyk_certifies_unique"] else None,
            "krawczyk_image": _iv_to_list(step["krawczyk"]),
            "krawczyk_subset_int": step["krawczyk_subset_int"],
            "contraction_factor": step["contraction_factor"],
            "iterations": 1,
            "pruned_subintervals": 0,
        }

    while worklist and iterations < max_iter:
        iterations += 1
        cur = worklist.pop()
        step = _krawczyk_and_newton_step(eval_fn, cur)

        if step["no_root_proved"]:
            pruned_count += 1
            continue

        # Tighten via valid intersection with K(X) and N(X)
        nxt: Interval | None = cur
        if step["krawczyk"] is not None:
            nxt = nxt.intersect(step["krawczyk"])
            if nxt is None:
                pruned_count += 1
                continue
        if step["newton"] is not None:
            nxt = nxt.intersect(step["newton"])
            if nxt is None:
                pruned_count += 1
                continue

        # Check convergence
        if nxt.width < target_width or nxt.lo == nxt.hi or _ru(nxt.lo) >= nxt.hi:
            # Verify root existence & uniqueness via epsilon-inflation Krawczyk box inside [a, b]
            cert_box: Interval | None = None
            cert_step: dict[str, Any] | None = None
            # Try tightening parent `cur` first (if it already certified K(cur) subset int(cur))
            if step["krawczyk_certifies_unique"] and nxt.subset_of(cur):
                cert_box = cur
                cert_step = step
            else:
                m_c = nxt.mid
                base_rad = max(nxt.width, 1e-13 * max(1.0, abs(m_c)))
                for scale in (4.0, 16.0, 128.0, 1024.0, 1e4):
                    rad = base_rad * scale
                    cand_lo = max(a, _rd(m_c - rad))
                    cand_hi = min(b, _ru(m_c + rad))
                    if cand_lo < nxt.lo and nxt.hi < cand_hi:
                        cand = Interval(cand_lo, cand_hi)
                        c_step = _krawczyk_and_newton_step(eval_fn, cand)
                        if c_step["krawczyk_certifies_unique"] and nxt.subset_of(c_step["krawczyk"]):
                            cert_box = cand
                            cert_step = c_step
                            break
                        if c_step["newton_certifies_unique"] and nxt.subset_of(c_step["newton"]):
                            cert_box = cand
                            cert_step = c_step
                            break

            if cert_box is not None and cert_step is not None:
                # Merge duplicate detections of the same root
                duplicate = False
                for existing in certified_roots:
                    ex_box = Interval(existing["cert_box"][0], existing["cert_box"][1])
                    if ex_box.intersect(cert_box) is not None:
                        duplicate = True
                        break
                if not duplicate:
                    fx_tight, dfx_tight = eval_fn(nxt)
                    certified_roots.append({
                        "enclosure": [nxt.lo, nxt.hi],
                        "midpoint": nxt.mid,
                        "width": nxt.width,
                        "f_enclosure": [fx_tight.lo, fx_tight.hi],
                        "df_enclosure": [dfx_tight.lo, dfx_tight.hi],
                        "cert_box": [cert_box.lo, cert_box.hi],
                        "krawczyk_image": _iv_to_list(cert_step["krawczyk"]),
                        "newton_image": _iv_to_list(cert_step["newton"]),
                        "krawczyk_subset_int": bool(cert_step["krawczyk_subset_int"]),
                        "newton_subset": bool(cert_step["newton_subset"]),
                        "contraction_factor": cert_step["contraction_factor"],
                        "existence_certified": True,
                        "uniqueness_in_cert_box": True,
                    })
            else:
                uncertain_boxes.append(nxt)
            continue

        # If operator achieved significant contraction (< 0.75x width), iterate directly; else bisect
        if nxt.width <= 0.75 * cur.width:
            worklist.append(nxt)
        else:
            if len(worklist) + 2 > MAX_INTERVAL_QUEUE:
                uncertain_boxes.append(nxt)
                continue
            mid = nxt.mid
            if mid <= nxt.lo or mid >= nxt.hi:
                uncertain_boxes.append(nxt)
                continue
            # Push right first so left is explored first deterministically
            worklist.append(Interval(mid, nxt.hi))
            worklist.append(Interval(nxt.lo, mid))

    # Any remaining boxes in worklist are uncertain
    uncertain_boxes.extend(worklist)
    certified_roots.sort(key=lambda r: r["midpoint"])

    if not certified_roots and not uncertain_boxes:
        return {
            "ok": True,
            "action": "verified_interval_root_cert",
            "expression_kind": expr_kind,
            "verified": True,
            "status": "proved_no_root",
            "existence_certified": False,
            "uniqueness_certified": False,
            "global_uniqueness_in_bracket": False,
            "no_root_certified": True,
            "singular_derivative_detected": False,
            "initial_assessment": initial_report,
            "final_enclosure": None,
            "final_width": None,
            "iterations": iterations,
            "pruned_subintervals": pruned_count,
        }

    if certified_roots:
        primary = certified_roots[0]
        global_unique = bool(len(certified_roots) == 1 and len(uncertain_boxes) == 0)
        return {
            "ok": True,
            "action": "verified_interval_root_cert",
            "expression_kind": expr_kind,
            "verified": bool(primary["existence_certified"] and primary["width"] < target_width),
            "status": "certified_unique_root" if global_unique else "certified_root_enclosure",
            "existence_certified": True,
            "uniqueness_certified": bool(primary["uniqueness_in_cert_box"]),
            "global_uniqueness_in_bracket": global_unique,
            "no_root_certified": False,
            "singular_derivative_detected": bool(len(uncertain_boxes) > 0),
            "initial_assessment": initial_report,
            "final_enclosure": primary["enclosure"],
            "final_midpoint": primary["midpoint"],
            "final_width": primary["width"],
            "target_width": target_width,
            "width_below_target": bool(primary["width"] < target_width),
            "krawczyk_cert_box": primary["cert_box"],
            "krawczyk_image": primary["krawczyk_image"],
            "newton_image": primary["newton_image"],
            "krawczyk_subset_int": primary["krawczyk_subset_int"],
            "newton_subset": primary["newton_subset"],
            "contraction_factor": primary["contraction_factor"],
            "certified_root_count": len(certified_roots),
            "certified_roots": certified_roots[:16],
            "uncertain_box_count": len(uncertain_boxes),
            "iterations": iterations,
            "pruned_subintervals": pruned_count,
        }

    # Uncertified (e.g., even-multiplicity / singular derivative root like (x - 1)^2)
    best_u = min(uncertain_boxes, key=lambda iv: iv.width)
    fu, dfu = eval_fn(best_u)
    hull_u = uncertain_boxes[0]
    for ubox in uncertain_boxes[1:]:
        hull_u = hull_u.hull(ubox)
    _, df_hull = eval_fn(hull_u)
    singular_detected = bool(
        dfu.contains_zero()
        or df_hull.contains_zero()
        or any(eval_fn(ubox)[1].contains_zero() for ubox in uncertain_boxes[:64])
    )
    return {
        "ok": True,
        "action": "verified_interval_root_cert",
        "expression_kind": expr_kind,
        "verified": False,
        "status": "uncertified_singular_or_multiple_root",
        "existence_certified": False,
        "uniqueness_certified": False,
        "global_uniqueness_in_bracket": False,
        "no_root_certified": False,
        "singular_derivative_detected": singular_detected,
        "initial_assessment": initial_report,
        "final_enclosure": [best_u.lo, best_u.hi],
        "final_midpoint": best_u.mid,
        "final_width": best_u.width,
        "f_enclosure": [fu.lo, fu.hi],
        "df_enclosure": [dfu.lo, dfu.hi],
        "uncertain_box_count": len(uncertain_boxes),
        "iterations": iterations,
        "pruned_subintervals": pruned_count,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Sparse CSR Matrix Representation & PDE Benchmark Generators
# ---------------------------------------------------------------------------
class CSRMatrix:
    """Validated canonical sorted sparse CSR square matrix (pure NumPy + stdlib)."""

    __slots__ = (
        "n",
        "indptr",
        "indices",
        "data",
        "row_ids",
        "diag",
        "frobenius_norm",
        "inf_norm",
        "lower_rows",
        "upper_rows",
    )

    def __init__(
        self,
        n: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
    ) -> None:
        self.n = n
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.row_ids = (
            np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
            if data.size > 0
            else np.empty(0, dtype=np.int64)
        )
        diag = np.zeros(n, dtype=np.float64)
        if data.size > 0:
            diag_mask = self.row_ids == self.indices
            if np.any(diag_mask):
                np.add.at(diag, self.row_ids[diag_mask], self.data[diag_mask])
        self.diag = diag
        self.frobenius_norm = float(np.linalg.norm(self.data)) if data.size > 0 else 0.0
        if data.size > 0:
            row_abs_sums = np.bincount(self.row_ids, weights=np.abs(self.data), minlength=n)
            self.inf_norm = float(np.max(row_abs_sums))
        else:
            self.inf_norm = 0.0
        self.lower_rows: list[list[tuple[int, float]]] | None = None
        self.upper_rows: list[list[tuple[int, float]]] | None = None

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        if self.data.size == 0:
            return np.zeros(self.n, dtype=np.float64)
        return np.bincount(self.row_ids, weights=self.data * x[self.indices], minlength=self.n).astype(
            np.float64, copy=False
        )

    def symmetry_error(self) -> float:
        """Exact relative Frobenius symmetry error ||A - A^T||_F / (||A||_F + 1e-30)."""
        if self.data.size == 0:
            return 0.0
        entries: dict[tuple[int, int], float] = {}
        r_list = self.row_ids.tolist()
        c_list = self.indices.tolist()
        v_list = self.data.tolist()
        for r, c, v in zip(r_list, c_list, v_list):
            if r != c:
                entries[(r, c)] = entries.get((r, c), 0.0) + v
        sq_diff = 0.0
        for (r, c), v in entries.items():
            vt = entries.get((c, r), 0.0)
            d = v - vt
            sq_diff += d * d
        return math.sqrt(sq_diff) / (self.frobenius_norm + 1e-30)

    def ensure_triangular_lists(self) -> None:
        if self.lower_rows is not None and self.upper_rows is not None:
            return
        lower: list[list[tuple[int, float]]] = [[] for _ in range(self.n)]
        upper: list[list[tuple[int, float]]] = [[] for _ in range(self.n)]
        r_list = self.row_ids.tolist()
        c_list = self.indices.tolist()
        v_list = self.data.tolist()
        for r, c, v in zip(r_list, c_list, v_list):
            if c < r:
                lower[r].append((c, v))
            elif c > r:
                upper[r].append((c, v))
        self.lower_rows = lower
        self.upper_rows = upper

    def apply_ssor(self, r: np.ndarray, omega: float) -> np.ndarray:
        """Apply M_SSOR(omega)^(-1) r where M_SSOR = 1/(w(2-w)) (D + w L) D^(-1) (D + w U)."""
        self.ensure_triangular_lists()
        assert self.lower_rows is not None and self.upper_rows is not None
        n = self.n
        diag = self.diag.tolist()
        lower = self.lower_rows
        upper = self.upper_rows
        r_list = r.tolist()

        # Forward solve: (D + omega * L) y = r
        y = [0.0] * n
        for i in range(n):
            s = r_list[i]
            for j, aij in lower[i]:
                s -= omega * aij * y[j]
            y[i] = s / diag[i]

        # Diagonal scaling: w = omega * (2 - omega) * D * y
        scale = omega * (2.0 - omega)
        w_vec = [scale * diag[i] * y[i] for i in range(n)]

        # Backward solve: (D + omega * U) z = w
        z = [0.0] * n
        for i in range(n - 1, -1, -1):
            s = w_vec[i]
            for j, aij in upper[i]:
                s -= omega * aij * z[j]
            z[i] = s / diag[i]

        return np.array(z, dtype=np.float64)

    def gershgorin_intervals(self) -> tuple[list[tuple[float, float]], float, float]:
        """Compute merged disjoint Gershgorin real intervals + global [min, max]."""
        off_abs = np.zeros(self.n, dtype=np.float64)
        if self.data.size > 0:
            off_mask = self.row_ids != self.indices
            if np.any(off_mask):
                np.add.at(off_abs, self.row_ids[off_mask], np.abs(self.data[off_mask]))
        raw_ivs = sorted((float(self.diag[i] - off_abs[i]), float(self.diag[i] + off_abs[i])) for i in range(self.n))
        merged: list[tuple[float, float]] = []
        for lo, hi in raw_ivs:
            if not merged or lo > merged[-1][1]:
                merged.append((lo, hi))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        return merged, merged[0][0], merged[-1][1]


def _csr_from_coo(n: int, rows: Sequence[int], cols: Sequence[int], data: Sequence[float]) -> CSRMatrix:
    if n < 1 or n > MAX_MATRIX_N:
        raise ValueError(f"Matrix dimension n must be in 1..{MAX_MATRIX_N}, got {n}")
    if len(rows) != len(cols) or len(rows) != len(data):
        raise ValueError("COO arrays rows, cols, data must have identical length")
    if len(data) > MAX_MATRIX_NNZ:
        raise ValueError(f"Sparse matrix nnz ({len(data)}) exceeds cap ({MAX_MATRIX_NNZ})")

    acc: dict[tuple[int, int], float] = {}
    for idx, (r_raw, c_raw, v_raw) in enumerate(zip(rows, cols, data)):
        r = _as_int(r_raw, f"rows[{idx}]", min_val=0, max_val=n - 1)
        c = _as_int(c_raw, f"cols[{idx}]", min_val=0, max_val=n - 1)
        v = _as_float(v_raw, f"data[{idx}]")
        key = (r, c)
        acc[key] = acc.get(key, 0.0) + v

    by_row: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (r, c), v in acc.items():
        if v != 0.0:
            by_row[r].append((c, v))

    indptr = [0]
    indices: list[int] = []
    vals: list[float] = []
    for r in range(n):
        row_items = sorted(by_row[r], key=lambda t: t[0])
        for c, v in row_items:
            indices.append(c)
            vals.append(v)
        indptr.append(len(indices))

    return CSRMatrix(
        n,
        np.array(indptr, dtype=np.int64),
        np.array(indices, dtype=np.int64),
        np.array(vals, dtype=np.float64),
    )


def _csr_from_csr_dict(spec: dict[str, Any]) -> CSRMatrix:
    if not isinstance(spec, dict):
        raise ValueError("'csr' specification must be a dict with keys n, indptr, indices, data")
    n = _as_int(spec.get("n"), "csr.n", min_val=1, max_val=MAX_MATRIX_N)
    raw_indptr = spec.get("indptr")
    raw_indices = spec.get("indices")
    raw_data = spec.get("data")
    if not isinstance(raw_indptr, list) or not isinstance(raw_indices, list) or not isinstance(raw_data, list):
        raise ValueError("CSR requires list fields 'indptr', 'indices', 'data'")
    if len(raw_indptr) != n + 1:
        raise ValueError(f"CSR indptr length must be n+1 ({n + 1}), got {len(raw_indptr)}")
    if len(raw_indices) != len(raw_data):
        raise ValueError("CSR indices and data must have equal length")
    if len(raw_data) > MAX_MATRIX_NNZ:
        raise ValueError(f"CSR nnz ({len(raw_data)}) exceeds cap ({MAX_MATRIX_NNZ})")

    indptr_ints = [_as_int(v, f"csr.indptr[{i}]", min_val=0, max_val=len(raw_data)) for i, v in enumerate(raw_indptr)]
    if indptr_ints[0] != 0 or indptr_ints[-1] != len(raw_data):
        raise ValueError("CSR indptr must start at 0 and end at len(data)")
    for i in range(n):
        if indptr_ints[i] > indptr_ints[i + 1]:
            raise ValueError(f"CSR indptr is not non-decreasing at row {i}")

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for r in range(n):
        for k in range(indptr_ints[r], indptr_ints[r + 1]):
            rows.append(r)
            cols.append(_as_int(raw_indices[k], f"csr.indices[{k}]", min_val=0, max_val=n - 1))
            vals.append(_as_float(raw_data[k], f"csr.data[{k}]"))
    return _csr_from_coo(n, rows, cols, vals)


def _csr_from_dense(raw_a: Any) -> CSRMatrix:
    if not isinstance(raw_a, list) or not raw_a:
        raise ValueError("'A' must be a non-empty 2D square matrix")
    n = len(raw_a)
    if n > MAX_DENSE_N:
        raise ValueError(f"Dense matrix dimension n={n} exceeds cap ({MAX_DENSE_N}); use CSR/COO for larger matrices")
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, row in enumerate(raw_a):
        row_vals = _as_float_list(row, f"A[{i}]", min_len=n, max_len=n)
        for j, v in enumerate(row_vals):
            if v != 0.0:
                rows.append(i)
                cols.append(j)
                vals.append(v)
    return _csr_from_coo(n, rows, cols, vals)


def _build_poisson_1d(n: int) -> tuple[CSRMatrix, dict[str, Any]]:
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(2.0)
        if i > 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(-1.0)
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(-1.0)
    lam_min = 4.0 * math.sin(math.pi / (2.0 * (n + 1))) ** 2
    lam_max = 4.0 * math.sin(n * math.pi / (2.0 * (n + 1))) ** 2
    meta = {
        "preset": "poisson_1d",
        "analytical_lambda_min": lam_min,
        "analytical_lambda_max": lam_max,
        "analytical_condition_number": lam_max / lam_min,
    }
    return _csr_from_coo(n, rows, cols, vals), meta


def _build_poisson_2d(nx: int, ny: int, alpha: float = 1.0, beta: float = 1.0) -> tuple[CSRMatrix, dict[str, Any]]:
    n = nx * ny
    if n > MAX_MATRIX_N:
        raise ValueError(f"2D grid size nx*ny={n} exceeds cap ({MAX_MATRIX_N})")
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    diag_val = 2.0 * (alpha + beta)
    for iy in range(ny):
        for ix in range(nx):
            idx = iy * nx + ix
            rows.append(idx)
            cols.append(idx)
            vals.append(diag_val)
            if ix > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-alpha)
            if ix + 1 < nx:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-alpha)
            if iy > 0:
                rows.append(idx)
                cols.append(idx - nx)
                vals.append(-beta)
            if iy + 1 < ny:
                rows.append(idx)
                cols.append(idx + nx)
                vals.append(-beta)
    lam_min = 4.0 * alpha * math.sin(math.pi / (2.0 * (nx + 1))) ** 2 + 4.0 * beta * math.sin(math.pi / (2.0 * (ny + 1))) ** 2
    lam_max = 4.0 * alpha * math.sin(nx * math.pi / (2.0 * (nx + 1))) ** 2 + 4.0 * beta * math.sin(ny * math.pi / (2.0 * (ny + 1))) ** 2
    meta = {
        "preset": "poisson_2d" if (alpha == 1.0 and beta == 1.0) else "anisotropic_2d",
        "nx": nx,
        "ny": ny,
        "alpha": alpha,
        "beta": beta,
        "analytical_lambda_min": lam_min,
        "analytical_lambda_max": lam_max,
        "analytical_condition_number": lam_max / lam_min,
    }
    return _csr_from_coo(n, rows, cols, vals), meta


def _build_convection_diffusion_1d(n: int, nu: float, c: float) -> tuple[CSRMatrix, dict[str, Any]]:
    """1D steady convection-diffusion -nu u'' + c u' = f (upwind/central FD, nonsymmetric)."""
    h = 1.0 / float(n + 1)
    # Central diffusion + upwind convection for stability at all Peclet numbers
    a_diff = nu / (h * h)
    c_pos = max(c, 0.0) / h
    c_neg = max(-c, 0.0) / h
    d_val = 2.0 * a_diff + c_pos + c_neg
    sub_val = -a_diff - c_pos
    sup_val = -a_diff - c_neg

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(d_val)
        if i > 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(sub_val)
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(sup_val)
    meta = {
        "preset": "convection_diffusion_1d",
        "n": n,
        "nu": nu,
        "c": c,
        "h": h,
        "peclet_mesh": abs(c) * h / (2.0 * nu),
    }
    return _csr_from_coo(n, rows, cols, vals), meta


def _build_convection_diffusion_2d(nx: int, ny: int, nu: float, cx: float, cy: float) -> tuple[CSRMatrix, dict[str, Any]]:
    """2D steady convection-diffusion -nu Delta u + cx u_x + cy u_y = f (upwind nonsymmetric)."""
    n = nx * ny
    if n > MAX_MATRIX_N:
        raise ValueError(f"2D grid size nx*ny={n} exceeds cap ({MAX_MATRIX_N})")
    hx = 1.0 / float(nx + 1)
    hy = 1.0 / float(ny + 1)
    dx = nu / (hx * hx)
    dy = nu / (hy * hy)
    cx_p, cx_m = max(cx, 0.0) / hx, max(-cx, 0.0) / hx
    cy_p, cy_m = max(cy, 0.0) / hy, max(-cy, 0.0) / hy
    diag_v = 2.0 * dx + 2.0 * dy + cx_p + cx_m + cy_p + cy_m

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for iy in range(ny):
        for ix in range(nx):
            idx = iy * nx + ix
            rows.append(idx)
            cols.append(idx)
            vals.append(diag_v)
            if ix > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-dx - cx_p)
            if ix + 1 < nx:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-dx - cx_m)
            if iy > 0:
                rows.append(idx)
                cols.append(idx - nx)
                vals.append(-dy - cy_p)
            if iy + 1 < ny:
                rows.append(idx)
                cols.append(idx + nx)
                vals.append(-dy - cy_m)
    meta = {
        "preset": "convection_diffusion_2d",
        "nx": nx,
        "ny": ny,
        "nu": nu,
        "cx": cx,
        "cy": cy,
    }
    return _csr_from_coo(n, rows, cols, vals), meta


def _parse_sparse_matrix(params: dict[str, Any], *, allow_nonsymmetric_presets: bool = False) -> tuple[CSRMatrix, dict[str, Any]]:
    meta: dict[str, Any] = {}
    if params.get("csr") is not None:
        return _csr_from_csr_dict(params["csr"]), {"source": "csr"}
    if params.get("coo") is not None:
        spec = params["coo"]
        if not isinstance(spec, dict):
            raise ValueError("'coo' specification must be a dict with keys n, rows, cols, data")
        n = _as_int(spec.get("n"), "coo.n", min_val=1, max_val=MAX_MATRIX_N)
        rows = spec.get("rows")
        cols = spec.get("cols")
        data = spec.get("data")
        if not isinstance(rows, list) or not isinstance(cols, list) or not isinstance(data, list):
            raise ValueError("COO requires list fields 'rows', 'cols', 'data'")
        return _csr_from_coo(n, rows, cols, data), {"source": "coo"}
    if params.get("A") is not None:
        return _csr_from_dense(params["A"]), {"source": "dense"}

    preset = _as_str(params.get("preset"), "preset", default="poisson_1d").lower()
    if preset == "poisson_1d":
        n = _as_int(params.get("n"), "n", default=50, min_val=2, max_val=MAX_MATRIX_N)
        return _build_poisson_1d(n)
    if preset == "poisson_2d":
        nx = _as_int(params.get("nx"), "nx", default=10, min_val=2, max_val=64)
        ny = _as_int(params.get("ny"), "ny", default=nx, min_val=2, max_val=64)
        return _build_poisson_2d(nx, ny, 1.0, 1.0)
    if preset == "anisotropic_2d":
        nx = _as_int(params.get("nx"), "nx", default=10, min_val=2, max_val=64)
        ny = _as_int(params.get("ny"), "ny", default=nx, min_val=2, max_val=64)
        alpha = _as_float(params.get("alpha"), "alpha", default=10.0, min_val=1e-6, max_val=1e6)
        beta = _as_float(params.get("beta"), "beta", default=1.0, min_val=1e-6, max_val=1e6)
        return _build_poisson_2d(nx, ny, alpha, beta)
    if preset == "spd_diagonal_scaled":
        n = _as_int(params.get("n"), "n", default=40, min_val=2, max_val=MAX_MATRIX_N)
        # D^(1/2) * Poisson_1D * D^(1/2) with wide diagonal scaling (Jacobi recovers Poisson_1D!)
        scales = [10.0 ** (3.0 * i / max(1, n - 1)) for i in range(n)]
        rows_s: list[int] = []
        cols_s: list[int] = []
        vals_s: list[float] = []
        for i in range(n):
            rows_s.append(i)
            cols_s.append(i)
            vals_s.append(2.0 * scales[i] * scales[i])
            if i > 0:
                v = -scales[i] * scales[i - 1]
                rows_s.append(i)
                cols_s.append(i - 1)
                vals_s.append(v)
            if i + 1 < n:
                v = -scales[i] * scales[i + 1]
                rows_s.append(i)
                cols_s.append(i + 1)
                vals_s.append(v)
        return _csr_from_coo(n, rows_s, cols_s, vals_s), {"preset": "spd_diagonal_scaled", "n": n}
    if preset == "wilkinson_tridiag":
        n = _as_int(params.get("n"), "n", default=21, min_val=3, max_val=MAX_MATRIX_N)
        mid = (n - 1) / 2.0
        rows_w: list[int] = []
        cols_w: list[int] = []
        vals_w: list[float] = []
        for i in range(n):
            rows_w.append(i)
            cols_w.append(i)
            vals_w.append(abs(i - mid))
            if i > 0:
                rows_w.append(i)
                cols_w.append(i - 1)
                vals_w.append(1.0)
            if i + 1 < n:
                rows_w.append(i)
                cols_w.append(i + 1)
                vals_w.append(1.0)
        return _csr_from_coo(n, rows_w, cols_w, vals_w), {"preset": "wilkinson_tridiag", "n": n}

    if allow_nonsymmetric_presets:
        if preset == "convection_diffusion_1d":
            n = _as_int(params.get("n"), "n", default=50, min_val=2, max_val=MAX_MATRIX_N)
            nu = _as_float(params.get("nu"), "nu", default=0.05, min_val=1e-6, max_val=1e4)
            c = _as_float(params.get("c"), "c", default=2.0, min_val=-1e4, max_val=1e4)
            return _build_convection_diffusion_1d(n, nu, c)
        if preset == "convection_diffusion_2d":
            nx = _as_int(params.get("nx"), "nx", default=10, min_val=2, max_val=64)
            ny = _as_int(params.get("ny"), "ny", default=nx, min_val=2, max_val=64)
            nu = _as_float(params.get("nu"), "nu", default=0.05, min_val=1e-6, max_val=1e4)
            cx = _as_float(params.get("cx"), "cx", default=3.0, min_val=-1e4, max_val=1e4)
            cy = _as_float(params.get("cy"), "cy", default=1.5, min_val=-1e4, max_val=1e4)
            return _build_convection_diffusion_2d(nx, ny, nu, cx, cy)
        if preset == "jordan_shifted":
            n = _as_int(params.get("n"), "n", default=20, min_val=2, max_val=MAX_MATRIX_N)
            lam = _as_float(params.get("lam"), "lam", default=3.0)
            if abs(lam) < 1e-12:
                raise ValueError("jordan_shifted requires nonzero 'lam'")
            rows_j: list[int] = []
            cols_j: list[int] = []
            vals_j: list[float] = []
            for i in range(n):
                rows_j.append(i)
                cols_j.append(i)
                vals_j.append(lam)
                if i + 1 < n:
                    rows_j.append(i)
                    cols_j.append(i + 1)
                    vals_j.append(1.0)
            return _csr_from_coo(n, rows_j, cols_j, vals_j), {"preset": "jordan_shifted", "n": n, "lam": lam}

    raise ValueError(f"Unknown matrix preset '{preset}'")


# ---------------------------------------------------------------------------
# Action 4: Preconditioned Sparse Conjugate Gradient (Jacobi & SSOR)
# ---------------------------------------------------------------------------
def _run_pcg_single(
    A: CSRMatrix,
    b: np.ndarray,
    x0: np.ndarray,
    *,
    preconditioner: str,
    omega: float,
    tol: float,
    max_iter: int,
    x_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    n = A.n
    norm_b = float(np.linalg.norm(b))
    if norm_b == 0.0:
        x_zero = np.zeros(n, dtype=np.float64)
        return {
            "converged": True,
            "iterations": 0,
            "preconditioner": preconditioner,
            "omega": omega if preconditioner == "ssor" else None,
            "solution": x_zero,
            "true_residual_norm": 0.0,
            "relative_residual": 0.0,
            "recursive_vs_true_residual_gap": 0.0,
            "residual_history": [0.0],
            "ritz_lambda_min": None,
            "ritz_lambda_max": None,
            "ritz_condition_number": None,
            "chebyshev_rate": None,
            "chebyshev_bound_verified": True,
            "chebyshev_checks": [],
        }

    if preconditioner in ("jacobi", "ssor"):
        if np.any(A.diag <= 0.0):
            raise ValueError(
                f"Preconditioner '{preconditioner}' requires strictly positive diagonal (min diag = {float(np.min(A.diag)):.3e})"
            )

    inv_diag = (1.0 / A.diag) if preconditioner == "jacobi" else None

    def _apply_m_inv(r_vec: np.ndarray) -> np.ndarray:
        if preconditioner == "none":
            return r_vec.copy()
        if preconditioner == "jacobi":
            assert inv_diag is not None
            return inv_diag * r_vec
        return A.apply_ssor(r_vec, omega)

    x = x0.copy()
    r = b - A.matvec(x)
    r_norm = float(np.linalg.norm(r))
    rel_res = r_norm / norm_b
    res_hist: list[float] = [rel_res]

    # Store iterates at checkpoints to verify exact A-norm Chebyshev bound
    track_step = max(1, max_iter // 64)
    saved_iterates: list[tuple[int, np.ndarray]] = [(0, x.copy())]

    if rel_res <= tol:
        return {
            "converged": True,
            "iterations": 0,
            "preconditioner": preconditioner,
            "omega": omega if preconditioner == "ssor" else None,
            "solution": x,
            "true_residual_norm": r_norm,
            "relative_residual": rel_res,
            "recursive_vs_true_residual_gap": 0.0,
            "residual_history": res_hist,
            "ritz_lambda_min": None,
            "ritz_lambda_max": None,
            "ritz_condition_number": None,
            "chebyshev_rate": None,
            "chebyshev_bound_verified": True,
            "chebyshev_checks": [],
        }

    z = _apply_m_inv(r)
    rz = float(np.dot(r, z))
    if not math.isfinite(rz) or rz <= 0.0:
        raise ValueError("Preconditioner M is not symmetric positive definite (r^T M^(-1) r <= 0)")
    p = z.copy()

    alphas: list[float] = []
    betas: list[float] = []
    converged = False
    iters = 0

    for k in range(1, max_iter + 1):
        Ap = A.matvec(p)
        pAp = float(np.dot(p, Ap))
        if not math.isfinite(pAp) or pAp <= 0.0:
            raise ValueError(
                f"SPD violation detected at CG iteration {k}: p^T A p = {pAp:.6e} <= 0 (matrix is not positive definite)"
            )
        alpha = rz / pAp
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"Non-positive CG step alpha={alpha!r} at iteration {k}")

        x = x + alpha * p
        r = r - alpha * Ap
        r_norm = float(np.linalg.norm(r))
        rel_res = r_norm / norm_b
        res_hist.append(rel_res)
        alphas.append(alpha)
        iters = k

        if k % track_step == 0 or k <= 20:
            saved_iterates.append((k, x.copy()))

        if rel_res <= tol:
            converged = True
            break

        z = _apply_m_inv(r)
        rz_new = float(np.dot(r, z))
        if not math.isfinite(rz_new) or rz_new < 0.0:
            raise ValueError(f"Preconditioner breakdown at CG iteration {k}: r^T z = {rz_new:.6e} < 0")
        if rz_new == 0.0:
            converged = (rel_res <= tol)
            break
        beta = rz_new / rz
        betas.append(beta)
        p = z + beta * p
        rz = rz_new

    # Always recompute TRUE sparse residual directly from A * x
    r_true = b - A.matvec(x)
    true_res_norm = float(np.linalg.norm(r_true))
    true_rel_res = true_res_norm / norm_b
    rec_vs_true_gap = abs(true_res_norm - r_norm) / (norm_b + 1e-30)
    converged = bool(true_rel_res <= tol * 10.0 and (converged or true_rel_res <= tol))

    # Build Lanczos tridiagonal T_m from PCG (alpha_k, beta_k) for Ritz condition-number estimate
    # Cap m at min(len(alphas), 300) for fast O(m^3) tridiagonal eigvalsh
    m_trid = min(len(alphas), MAX_LANCZOS_STEPS)
    ritz_lmin: float | None = None
    ritz_lmax: float | None = None
    ritz_cond: float | None = None
    cheb_rate: float | None = None

    if m_trid >= 1:
        T_mat = np.zeros((m_trid, m_trid), dtype=np.float64)
        for i in range(m_trid):
            d_i = 1.0 / alphas[i]
            if i > 0:
                d_i += betas[i - 1] / alphas[i - 1]
            T_mat[i, i] = d_i
            if i + 1 < m_trid and i < len(betas) and betas[i] > 0.0:
                off = math.sqrt(betas[i]) / alphas[i]
                T_mat[i, i + 1] = off
                T_mat[i + 1, i] = off
        eigs = np.linalg.eigvalsh(T_mat)
        pos_eigs = eigs[eigs > 0.0]
        if pos_eigs.size >= 1:
            ritz_lmin = float(pos_eigs[0])
            ritz_lmax = float(pos_eigs[-1])
            ritz_cond = max(1.0, ritz_lmax / ritz_lmin)
            s_k = math.sqrt(ritz_cond)
            cheb_rate = (s_k - 1.0) / (s_k + 1.0)

    # Verify theoretical Chebyshev A-norm convergence bound AND A-norm monotonicity:
    # ||x_k - x*||_A / ||x_0 - x*||_A <= 2 * ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k
    ref_sol = x_ref if x_ref is not None else (x if converged else None)
    cheb_verified = True
    a_norm_monotonic = True
    cheb_checks: list[dict[str, Any]] = []
    if ref_sol is not None and ritz_cond is not None and cheb_rate is not None:
        e0 = ref_sol - x0
        e0_A_sq = float(np.dot(e0, A.matvec(e0)))
        if e0_A_sq > 0.0:
            e0_A = math.sqrt(e0_A_sq)
            prev_ratio: float | None = None
            for k_step, x_k in saved_iterates:
                ek = ref_sol - x_k
                ek_A_sq = max(0.0, float(np.dot(ek, A.matvec(ek))))
                ek_A = math.sqrt(ek_A_sq)
                ratio = ek_A / e0_A
                # Skip machine-precision floor iterates where rounding noise dominates
                if ratio < 1e-11:
                    continue
                if prev_ratio is not None and ratio > prev_ratio * (1.0 + 1e-9) + 1e-13:
                    a_norm_monotonic = False
                prev_ratio = ratio
                bound_k = 2.0 * (cheb_rate ** k_step)
                ok_k = bool(ratio <= bound_k * (1.0 + 1e-6) + 1e-12)
                cheb_checks.append({
                    "k": k_step,
                    "a_norm_error_ratio": ratio,
                    "chebyshev_bound": bound_k,
                    "holds": ok_k,
                })
                if not ok_k:
                    cheb_verified = False

    return {
        "converged": converged,
        "iterations": iters,
        "preconditioner": preconditioner,
        "omega": omega if preconditioner == "ssor" else None,
        "solution": x,
        "true_residual_norm": true_res_norm,
        "relative_residual": true_rel_res,
        "recursive_vs_true_residual_gap": rec_vs_true_gap,
        "residual_history": _downsample_history(res_hist),
        "ritz_lambda_min": ritz_lmin,
        "ritz_lambda_max": ritz_lmax,
        "ritz_condition_number": ritz_cond,
        "chebyshev_rate": cheb_rate,
        "chebyshev_bound_verified": cheb_verified,
        "a_norm_error_monotonic": a_norm_monotonic,
        "chebyshev_checks": cheb_checks[:32],
    }


def solve_sparse_cg_preconditioned_solve(params: dict[str, Any]) -> dict[str, Any]:
    A, meta = _parse_sparse_matrix(params, allow_nonsymmetric_presets=False)
    n = A.n

    sym_err = A.symmetry_error()
    if sym_err > 1e-11:
        raise ValueError(
            f"Conjugate Gradient requires a symmetric matrix (||A - A^T||_F / ||A||_F = {sym_err:.3e} > 1e-11)"
        )

    precond = _as_str(params.get("preconditioner"), "preconditioner", default="jacobi").lower()
    if precond not in ("none", "jacobi", "ssor"):
        raise ValueError(f"Unsupported CG preconditioner '{precond}'; expected one of: none, jacobi, ssor")
    omega = _as_float(params.get("omega"), "omega", default=1.0, min_val=0.0, max_val=2.0, strict_min=True, strict_max=True)
    tol = _as_float(params.get("tol"), "tol", default=1e-10, min_val=1e-15, max_val=1e-1)
    max_iter = _as_int(params.get("max_iter"), "max_iter", default=min(MAX_CG_ITERS, max(50, 4 * n)), min_val=1, max_val=MAX_CG_ITERS)
    compare = _as_bool(params.get("compare_preconditioners"), "compare_preconditioners", default=False)

    x_true: np.ndarray | None = None
    if params.get("x_true") is not None:
        x_true = np.array(_as_float_list(params["x_true"], "x_true", min_len=n, max_len=n), dtype=np.float64)

    if params.get("b") is not None:
        b = np.array(_as_float_list(params["b"], "b", min_len=n, max_len=n), dtype=np.float64)
    elif x_true is not None:
        b = A.matvec(x_true)
    else:
        # Deterministic smooth manufactured RHS with known solution x_true = sin(pi * (i+1)/(n+1))
        idx = np.arange(1, n + 1, dtype=np.float64)
        x_true = np.sin(math.pi * idx / float(n + 1))
        b = A.matvec(x_true)

    if params.get("x0") is not None:
        x0 = np.array(_as_float_list(params["x0"], "x0", min_len=n, max_len=n), dtype=np.float64)
    else:
        x0 = np.zeros(n, dtype=np.float64)

    primary = _run_pcg_single(
        A, b, x0,
        preconditioner=precond,
        omega=omega,
        tol=tol,
        max_iter=max_iter,
        x_ref=x_true,
    )

    sol = primary.pop("solution")
    # If x_true is known, verify solution error directly
    sol_rel_err: float | None = None
    if x_true is not None and float(np.linalg.norm(x_true)) > 0.0:
        sol_rel_err = float(np.linalg.norm(sol - x_true) / np.linalg.norm(x_true))

    # For analytical presets with unpreconditioned CG, also cross-check Chebyshev bound with exact kappa
    exact_cheb_verified: bool | None = None
    if precond == "none" and "analytical_condition_number" in meta and primary["chebyshev_checks"]:
        k_exact = float(meta["analytical_condition_number"])
        r_exact = (math.sqrt(k_exact) - 1.0) / (math.sqrt(k_exact) + 1.0)
        exact_cheb_verified = all(
            chk["a_norm_error_ratio"] <= 2.0 * (r_exact ** chk["k"]) * (1.0 + 1e-9) + 1e-12
            for chk in primary["chebyshev_checks"]
        )

    out: dict[str, Any] = {
        "ok": True,
        "action": "sparse_cg_preconditioned_solve",
        "verified": bool(primary["converged"] and primary["relative_residual"] <= tol * 10.0),
        "matrix_meta": meta,
        "n": n,
        "nnz": A.nnz,
        "symmetry_error": sym_err,
        "tol": tol,
        "max_iter": max_iter,
        **primary,
        "solution_rel_error_vs_true": sol_rel_err,
        "analytical_chebyshev_bound_verified": exact_cheb_verified,
        "solution_l2_norm": float(np.linalg.norm(sol)),
        "solution_preview": sol[: min(n, 32)].tolist(),
    }
    if n <= 256:
        out["solution"] = sol.tolist()

    if compare:
        comp_map: dict[str, Any] = {}
        for p_mode in ("none", "jacobi", "ssor"):
            if p_mode == precond:
                comp_map[p_mode] = {
                    "converged": primary["converged"],
                    "iterations": primary["iterations"],
                    "relative_residual": primary["relative_residual"],
                    "ritz_condition_number": primary["ritz_condition_number"],
                }
            else:
                res_p = _run_pcg_single(
                    A, b, x0,
                    preconditioner=p_mode,
                    omega=omega,
                    tol=tol,
                    max_iter=max_iter,
                    x_ref=x_true,
                )
                comp_map[p_mode] = {
                    "converged": res_p["converged"],
                    "iterations": res_p["iterations"],
                    "relative_residual": res_p["relative_residual"],
                    "ritz_condition_number": res_p["ritz_condition_number"],
                }
        out["preconditioner_comparison"] = comp_map

    return out


# ---------------------------------------------------------------------------
# Action 5: Exact Symmetric Lanczos with Full Two-Pass MGS Reorthogonalization
# ---------------------------------------------------------------------------
def solve_lanczos_tridiagonal_eigen(params: dict[str, Any]) -> dict[str, Any]:
    A, meta = _parse_sparse_matrix(params, allow_nonsymmetric_presets=False)
    n = A.n

    sym_err = A.symmetry_error()
    if sym_err > 1e-11:
        raise ValueError(
            f"Symmetric Lanczos requires a symmetric matrix (||A - A^T||_F / ||A||_F = {sym_err:.3e} > 1e-11)"
        )

    k = _as_int(params.get("k"), "k", default=min(4, n), min_val=1, max_val=min(n, MAX_LANCZOS_K))
    which = _as_str(params.get("which"), "which", default="both").lower()
    if which not in ("largest", "smallest", "both"):
        raise ValueError(f"Parameter 'which' must be 'largest', 'smallest', or 'both', got {which!r}")
    default_steps = min(n, max(20, 4 * k + 16), MAX_LANCZOS_STEPS)
    m_req = _as_int(
        params.get("lanczos_steps"),
        "lanczos_steps",
        default=default_steps,
        min_val=k,
        max_val=min(n, MAX_LANCZOS_STEPS),
    )
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    tol = _as_float(params.get("tol"), "tol", default=1e-8, min_val=1e-14, max_val=1e-1)

    rng = np.random.default_rng(seed)
    if params.get("v0") is not None:
        v0 = np.array(_as_float_list(params["v0"], "v0", min_len=n, max_len=n), dtype=np.float64)
        nv0 = float(np.linalg.norm(v0))
        if nv0 == 0.0:
            raise ValueError("Initial Lanczos vector 'v0' must be nonzero")
        q0 = v0 / nv0
    else:
        v0 = rng.standard_normal(n)
        q0 = v0 / float(np.linalg.norm(v0))

    Q = np.zeros((n, m_req), dtype=np.float64)
    alphas = np.zeros(m_req, dtype=np.float64)
    betas = np.zeros(m_req, dtype=np.float64)
    Q[:, 0] = q0

    a_scale = A.frobenius_norm + 1.0
    breakdown_tol = 1e-14 * a_scale
    actual_m = 0
    invariant_restarts = 0
    last_residual_vec = np.zeros(n, dtype=np.float64)

    for j in range(m_req):
        actual_m = j + 1
        qj = Q[:, j]
        w = A.matvec(qj)
        if j > 0 and betas[j - 1] > 0.0:
            w = w - betas[j - 1] * Q[:, j - 1]
        alpha_j = float(np.dot(qj, w))
        w = w - alpha_j * qj

        # Full two-pass Modified Gram-Schmidt reorthogonalization (Kahan-Parlett)
        Q_cur = Q[:, : j + 1]
        for pass_idx in range(2):
            h = Q_cur.T @ w
            w = w - Q_cur @ h
            if pass_idx == 0:
                alpha_j += float(h[j])

        alphas[j] = alpha_j
        beta_j = float(np.linalg.norm(w))
        betas[j] = beta_j
        last_residual_vec = w

        if j + 1 < m_req:
            if beta_j > breakdown_tol:
                Q[:, j + 1] = w / beta_j
            else:
                # Exact A-invariant Krylov subspace reached; inject fresh orthogonal unit vector
                betas[j] = 0.0
                found_orth = False
                for _attempt in range(8):
                    cand = rng.standard_normal(n)
                    for _p in range(2):
                        cand = cand - Q_cur @ (Q_cur.T @ cand)
                    cn = float(np.linalg.norm(cand))
                    if cn > 1e-10:
                        Q[:, j + 1] = cand / cn
                        invariant_restarts += 1
                        found_orth = True
                        break
                if not found_orth:
                    break

    Qm = Q[:, :actual_m]
    Tm = np.zeros((actual_m, actual_m), dtype=np.float64)
    for i in range(actual_m):
        Tm[i, i] = alphas[i]
        if i + 1 < actual_m:
            Tm[i, i + 1] = betas[i]
            Tm[i + 1, i] = betas[i]

    # Exact orthogonality error ||Q^T Q - I||_F
    gram_diff = (Qm.T @ Qm) - np.eye(actual_m, dtype=np.float64)
    orth_err_fro = float(np.linalg.norm(gram_diff, ord="fro"))
    orth_err_max = float(np.max(np.abs(gram_diff)))

    # Exact Lanczos relation error ||A Q_m - Q_m T_m - r_m e_m^T||_F / (||A||_F + 1e-30)
    AQ = np.column_stack([A.matvec(Qm[:, j]) for j in range(actual_m)])
    QT = Qm @ Tm
    QT[:, -1] += last_residual_vec
    lanczos_rel_err = float(np.linalg.norm(AQ - QT, ord="fro")) / (A.frobenius_norm + 1e-30)

    # Tridiagonal eigendecomposition O(m^3) << O(n^3)
    ritz_vals, ritz_s = np.linalg.eigh(Tm)  # sorted ascending

    if which == "smallest":
        sel_indices = list(range(min(k, actual_m)))
    elif which == "largest":
        sel_indices = list(range(max(0, actual_m - k), actual_m))
    else:  # both
        k_low = k // 2
        k_high = k - k_low
        low_idxs = list(range(min(k_low, actual_m)))
        high_idxs = list(range(max(len(low_idxs), actual_m - k_high), actual_m))
        sel_indices = sorted(set(low_idxs + high_idxs))

    beta_last = float(betas[actual_m - 1])
    merged_gersh, g_min, g_max = A.gershgorin_intervals()

    def _in_gershgorin_union(lam: float, resid_bound: float = 0.0) -> bool:
        eps_g = resid_bound + 1e-10 * (1.0 + abs(lam) + A.inf_norm)
        return any((lo - eps_g) <= lam <= (hi + eps_g) for lo, hi in merged_gersh)

    def _in_gershgorin_hull(lam: float) -> bool:
        eps_g = 1e-10 * (1.0 + abs(lam) + A.inf_norm)
        return (g_min - eps_g) <= lam <= (g_max + eps_g)

    eigenpairs: list[dict[str, Any]] = []
    max_rr_res = 0.0
    max_trid_gap = 0.0
    all_gersh_ok = True

    for idx in sel_indices:
        lam = float(ritz_vals[idx])
        s_vec = ritz_s[:, idx]
        v = Qm @ s_vec
        v_norm = float(np.linalg.norm(v))
        if v_norm > 0.0:
            v = v / v_norm
        av = A.matvec(v)
        rr_res = float(np.linalg.norm(av - lam * v))
        trid_bound = abs(beta_last * float(s_vec[-1]))
        if invariant_restarts == 0:
            max_trid_gap = max(max_trid_gap, abs(rr_res - trid_bound))
        # By Bauer-Fike + Gershgorin: exact eigenvalue is within rr_res of lam AND inside Gershgorin union
        in_gersh = _in_gershgorin_union(lam, rr_res)
        if not in_gersh:
            all_gersh_ok = False
        if rr_res > max_rr_res:
            max_rr_res = rr_res
        eigenpairs.append({
            "eigenvalue": lam,
            "rayleigh_ritz_residual": rr_res,
            "tridiagonal_residual_bound": trid_bound,
            "eigenvalue_error_upper_bound": rr_res,  # Bauer-Fike / Krylov-Bogoliubov for symmetric A
            "in_gershgorin_union": in_gersh,
            "converged": bool(rr_res <= tol * (1.0 + abs(lam))),
            "eigenvector_l2_norm": float(np.linalg.norm(v)),
            "eigenvector_preview": v[: min(n, 16)].tolist(),
        })

    # Every Ritz value (Rayleigh quotient) MUST lie in the Gershgorin convex hull [g_min, g_max]
    all_ritz_in_hull = all(_in_gershgorin_hull(float(lam)) for lam in ritz_vals.tolist())
    selected_eigs = [ep["eigenvalue"] for ep in eigenpairs]
    all_converged = all(ep["converged"] for ep in eigenpairs)

    return {
        "ok": True,
        "action": "lanczos_tridiagonal_eigen",
        "verified": bool(
            orth_err_fro < 1e-11
            and lanczos_rel_err < 1e-11
            and all_gersh_ok
            and all_ritz_in_hull
        ),
        "matrix_meta": meta,
        "n": n,
        "nnz": A.nnz,
        "symmetry_error": sym_err,
        "which": which,
        "k_requested": k,
        "lanczos_steps_executed": actual_m,
        "invariant_subspace_restarts": invariant_restarts,
        "orthogonality_error_fro": orth_err_fro,
        "orthogonality_error_max": orth_err_max,
        "lanczos_relation_error_rel": lanczos_rel_err,
        "max_tridiag_vs_direct_residual_gap": max_trid_gap if invariant_restarts == 0 else None,
        "smallest_ritz_eigenvalue": float(ritz_vals[0]),
        "largest_ritz_eigenvalue": float(ritz_vals[-1]),
        "spectral_radius_estimate": float(max(abs(ritz_vals[0]), abs(ritz_vals[-1]))),
        "selected_eigenvalues": selected_eigs,
        "eigenpairs": eigenpairs,
        "max_rayleigh_ritz_residual": max_rr_res,
        "all_selected_converged": all_converged,
        "gershgorin_global_bounds": [g_min, g_max],
        "gershgorin_merged_intervals_count": len(merged_gersh),
        "gershgorin_merged_intervals": [[lo, hi] for lo, hi in merged_gersh[:32]],
        "gershgorin_all_included": bool(all_gersh_ok and all_ritz_in_hull),
    }


# ---------------------------------------------------------------------------
# Action 6: Restarted GMRES(m) with Two-Pass MGS + Givens Rotations
# ---------------------------------------------------------------------------
def solve_gmres_restarted_nonsymmetric(params: dict[str, Any]) -> dict[str, Any]:
    A, meta = _parse_sparse_matrix(params, allow_nonsymmetric_presets=True)
    n = A.n

    restart = _as_int(
        params.get("restart", params.get("m")),
        "restart",
        default=min(n, 30),
        min_val=1,
        max_val=min(n, MAX_GMRES_RESTART),
    )
    max_restarts = _as_int(
        params.get("max_restarts"),
        "max_restarts",
        default=50,
        min_val=1,
        max_val=MAX_GMRES_MAX_RESTARTS,
    )
    max_iter = _as_int(
        params.get("max_iter"),
        "max_iter",
        default=min(MAX_GMRES_TOTAL_ITERS, max_restarts * restart),
        min_val=1,
        max_val=MAX_GMRES_TOTAL_ITERS,
    )
    tol = _as_float(params.get("tol"), "tol", default=1e-10, min_val=1e-15, max_val=1e-1)
    precond = _as_str(params.get("preconditioner"), "preconditioner", default="none").lower()
    if precond not in ("none", "jacobi"):
        raise ValueError(f"Unsupported GMRES preconditioner '{precond}'; expected 'none' or 'jacobi'")

    inv_diag: np.ndarray | None = None
    if precond == "jacobi":
        if np.any(np.abs(A.diag) <= 1e-15):
            raise ValueError("GMRES Jacobi right preconditioner requires nonzero diagonal entries")
        inv_diag = 1.0 / A.diag

    x_true: np.ndarray | None = None
    if params.get("x_true") is not None:
        x_true = np.array(_as_float_list(params["x_true"], "x_true", min_len=n, max_len=n), dtype=np.float64)

    if params.get("b") is not None:
        b = np.array(_as_float_list(params["b"], "b", min_len=n, max_len=n), dtype=np.float64)
    elif x_true is not None:
        b = A.matvec(x_true)
    else:
        idx = np.arange(1, n + 1, dtype=np.float64)
        x_true = np.sin(math.pi * idx / float(n + 1)) + 0.25 * np.cos(2.0 * math.pi * idx / float(n + 1))
        b = A.matvec(x_true)

    if params.get("x0") is not None:
        x = np.array(_as_float_list(params["x0"], "x0", min_len=n, max_len=n), dtype=np.float64)
    else:
        x = np.zeros(n, dtype=np.float64)

    norm_b = float(np.linalg.norm(b))
    if norm_b == 0.0:
        x_zero = np.zeros(n, dtype=np.float64)
        return {
            "ok": True,
            "action": "gmres_restarted_nonsymmetric",
            "verified": True,
            "matrix_meta": meta,
            "n": n,
            "nnz": A.nnz,
            "symmetry_error": A.symmetry_error(),
            "restart_m": restart,
            "preconditioner": precond,
            "converged": True,
            "total_iterations": 0,
            "restarts_executed": 0,
            "true_residual_norm": 0.0,
            "relative_residual": 0.0,
            "residual_history": [0.0],
            "arnoldi_factorization_error_fro": 0.0,
            "arnoldi_factorization_error_rel": 0.0,
            "arnoldi_orthogonality_error_fro": 0.0,
            "backward_error_frobenius": 0.0,
            "backward_error_inf": 0.0,
            "monotonic_within_cycles": True,
            "solution_l2_norm": 0.0,
            "solution_preview": [0.0] * min(n, 32),
            **({"solution": [0.0] * n} if n <= 256 else {}),
        }

    if A.frobenius_norm == 0.0:
        raise ValueError("Singular zero matrix A with nonzero RHS b has no solution")

    # Fast O(n) check for identically zero rows with nonzero RHS (provably inconsistent/singular)
    row_nnz = np.diff(A.indptr)
    zero_row_inconsistent = np.where((row_nnz == 0) & (np.abs(b) > 0.0))[0]
    if zero_row_inconsistent.size > 0:
        r_idx = int(zero_row_inconsistent[0])
        raise ValueError(
            f"Singular inconsistent linear system: row {r_idx} of A is identically zero while b[{r_idx}] = {float(b[r_idx]):.3e} != 0"
        )

    def _apply_op(v: np.ndarray) -> np.ndarray:
        if inv_diag is not None:
            return A.matvec(inv_diag * v)
        return A.matvec(v)

    r0 = b - A.matvec(x)
    beta0 = float(np.linalg.norm(r0))
    res_hist: list[float] = [beta0 / norm_b]

    total_iters = 0
    restarts_used = 0
    converged = bool(beta0 / norm_b <= tol)
    max_arnoldi_fro = 0.0
    max_arnoldi_rel = 0.0
    max_arnoldi_orth = 0.0
    last_arnoldi_fro = 0.0
    last_arnoldi_rel = 0.0
    last_arnoldi_orth = 0.0
    monotonic_within_cycles = True
    op_scale = (float(np.linalg.norm(A.data * inv_diag[A.indices])) if (inv_diag is not None and A.data.size > 0) else A.frobenius_norm) + 1e-30

    while not converged and restarts_used < max_restarts and total_iters < max_iter:
        r = b - A.matvec(x)
        beta = float(np.linalg.norm(r))
        if beta / norm_b <= tol:
            converged = True
            break

        m_cycle = min(restart, max_iter - total_iters)
        V = np.zeros((n, m_cycle + 1), dtype=np.float64)
        H_raw = np.zeros((m_cycle + 1, m_cycle), dtype=np.float64)
        R = np.zeros((m_cycle + 1, m_cycle), dtype=np.float64)
        cs = np.zeros(m_cycle, dtype=np.float64)
        sn = np.zeros(m_cycle, dtype=np.float64)
        g = np.zeros(m_cycle + 1, dtype=np.float64)

        V[:, 0] = r / beta
        g[0] = beta
        k_done = 0
        prev_cycle_res = beta / norm_b
        happy_breakdown = False

        for j in range(m_cycle):
            w = _apply_op(V[:, j])
            # Two-pass Modified Gram-Schmidt (DGKS) for full machine-precision orthogonality
            for i in range(j + 1):
                hij = float(np.dot(V[:, i], w))
                H_raw[i, j] = hij
                w = w - hij * V[:, i]
            for i in range(j + 1):
                delta_h = float(np.dot(V[:, i], w))
                H_raw[i, j] += delta_h
                w = w - delta_h * V[:, i]

            h_next = float(np.linalg.norm(w))
            H_raw[j + 1, j] = h_next
            if h_next > 1e-15 * (op_scale + 1.0):
                V[:, j + 1] = w / h_next
            else:
                # Invariant Krylov subspace reached (happy or singular breakdown)
                H_raw[j + 1, j] = 0.0
                V[:, j + 1] = 0.0
                happy_breakdown = True

            # Copy column j to Givens-rotated upper triangular factor R
            R[: j + 2, j] = H_raw[: j + 2, j]
            for i in range(j):
                tmp = cs[i] * R[i, j] + sn[i] * R[i + 1, j]
                R[i + 1, j] = -sn[i] * R[i, j] + cs[i] * R[i + 1, j]
                R[i, j] = tmp

            # Stable Givens rotation eliminating R[j + 1, j]
            denom = math.hypot(float(R[j, j]), float(R[j + 1, j]))
            if denom <= 1e-15 * (op_scale + 1.0):
                # Singular Hessenberg system at step j
                if abs(g[j]) / norm_b <= tol:
                    # Residual already converged
                    converged = True
                    break
                raise ValueError(
                    f"Singular or rank-deficient matrix detected in GMRES at cycle {restarts_used + 1}, step {j + 1} "
                    f"(zero Givens pivot with relative residual {abs(g[j]) / norm_b:.3e})"
                )

            cs[j] = float(R[j, j]) / denom
            sn[j] = float(R[j + 1, j]) / denom
            R[j, j] = denom
            R[j + 1, j] = 0.0

            g_next = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            g[j + 1] = g_next

            k_done = j + 1
            total_iters += 1
            est_rel = abs(float(g[j + 1])) / norm_b
            if est_rel > prev_cycle_res * (1.0 + 1e-10) + 1e-15:
                monotonic_within_cycles = False
            prev_cycle_res = est_rel
            res_hist.append(est_rel)

            if est_rel <= tol or happy_breakdown:
                break

        if k_done == 0:
            break

        # Backward substitution on R[:k_done, :k_done] y = g[:k_done]
        y = np.zeros(k_done, dtype=np.float64)
        for i in range(k_done - 1, -1, -1):
            piv = float(R[i, i])
            if abs(piv) <= 1e-15 * (op_scale + 1.0):
                raise ValueError(
                    f"Singular upper-triangular Hessenberg factor in GMRES at cycle {restarts_used + 1}, row {i}"
                )
            rhs_i = float(g[i]) - float(np.dot(R[i, i + 1 : k_done], y[i + 1 : k_done]))
            y[i] = rhs_i / piv

        delta_x = V[:, :k_done] @ y
        if inv_diag is not None:
            delta_x = inv_diag * delta_x
        x = x + delta_x

        # Verify exact Arnoldi factorization error ||Op(V_k) - V_{k+1} H_k||_F
        Vk = V[:, :k_done]
        Vkp1 = V[:, : k_done + 1]
        Hk = H_raw[: k_done + 1, :k_done]
        AVk = np.column_stack([_apply_op(Vk[:, col]) for col in range(k_done)])
        arnoldi_fro = float(np.linalg.norm(AVk - (Vkp1 @ Hk), ord="fro"))
        arnoldi_rel = arnoldi_fro / op_scale

        # Check orthogonality of non-zero Arnoldi basis vectors
        n_basis = k_done if happy_breakdown else (k_done + 1)
        Vb = V[:, :n_basis]
        orth_fro = float(np.linalg.norm((Vb.T @ Vb) - np.eye(n_basis, dtype=np.float64), ord="fro"))

        last_arnoldi_fro = arnoldi_fro
        last_arnoldi_rel = arnoldi_rel
        last_arnoldi_orth = orth_fro
        max_arnoldi_fro = max(max_arnoldi_fro, arnoldi_fro)
        max_arnoldi_rel = max(max_arnoldi_rel, arnoldi_rel)
        max_arnoldi_orth = max(max_arnoldi_orth, orth_fro)

        restarts_used += 1
        r_check = b - A.matvec(x)
        true_rel_check = float(np.linalg.norm(r_check)) / norm_b
        if true_rel_check <= tol:
            converged = True
            break
        if happy_breakdown and true_rel_check > tol * 10.0:
            raise ValueError(
                f"Singular or inconsistent linear system detected in GMRES: Krylov breakdown at step {k_done} "
                f"with unresolved relative residual {true_rel_check:.3e}"
            )

    # Final exact residual & Rigal-Gaches backward error certificate
    r_true = b - A.matvec(x)
    true_res_norm = float(np.linalg.norm(r_true))
    true_rel_res = true_res_norm / norm_b
    norm_x = float(np.linalg.norm(x))
    backward_err_fro = true_res_norm / (A.frobenius_norm * norm_x + norm_b)

    r_inf = float(np.max(np.abs(r_true)))
    x_inf = float(np.max(np.abs(x)))
    b_inf = float(np.max(np.abs(b)))
    backward_err_inf = r_inf / (A.inf_norm * x_inf + b_inf) if (A.inf_norm * x_inf + b_inf) > 0.0 else 0.0

    sol_rel_err: float | None = None
    if x_true is not None and float(np.linalg.norm(x_true)) > 0.0:
        sol_rel_err = float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true))

    out: dict[str, Any] = {
        "ok": True,
        "action": "gmres_restarted_nonsymmetric",
        "verified": bool(
            converged
            and true_rel_res <= tol * 10.0
            and max_arnoldi_rel < 1e-11
            and max_arnoldi_orth < 1e-11
            and monotonic_within_cycles
        ),
        "matrix_meta": meta,
        "n": n,
        "nnz": A.nnz,
        "symmetry_error": A.symmetry_error(),
        "is_nonsymmetric": bool(A.symmetry_error() > 1e-11),
        "restart_m": restart,
        "preconditioner": precond,
        "tol": tol,
        "converged": converged,
        "total_iterations": total_iters,
        "restarts_executed": restarts_used,
        "true_residual_norm": true_res_norm,
        "relative_residual": true_rel_res,
        "residual_history": _downsample_history(res_hist),
        "arnoldi_factorization_error_fro": last_arnoldi_fro,
        "arnoldi_factorization_error_rel": last_arnoldi_rel,
        "max_arnoldi_factorization_error_fro": max_arnoldi_fro,
        "max_arnoldi_factorization_error_rel": max_arnoldi_rel,
        "arnoldi_orthogonality_error_fro": last_arnoldi_orth,
        "max_arnoldi_orthogonality_error_fro": max_arnoldi_orth,
        "backward_error_frobenius": backward_err_fro,
        "backward_error_inf": backward_err_inf,
        "monotonic_within_cycles": monotonic_within_cycles,
        "solution_rel_error_vs_true": sol_rel_err,
        "solution_l2_norm": norm_x,
        "solution_preview": x[: min(n, 32)].tolist(),
    }
    if n <= 256:
        out["solution"] = x.tolist()
    return out


# ---------------------------------------------------------------------------
# Unified Dispatchers & OpenAI Tool Execution Entry Points
# ---------------------------------------------------------------------------
def tool_ieee754_interval_and_krylov_oracle(
    mode: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct typed dispatcher `(mode, params)` with strict fail-closed JSON sanitization."""
    try:
        m = _as_str(mode, "mode")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            _check_input_nesting(params)
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict, got {type(params).__name__}")

        if m == "ieee754_ulp_and_rounding_audit":
            return _finalize_result(solve_ieee754_ulp_and_rounding_audit(p))
        if m == "compensated_exact_summation":
            return _finalize_result(solve_compensated_exact_summation(p))
        if m == "verified_interval_root_cert":
            return _finalize_result(solve_verified_interval_root_cert(p))
        if m == "sparse_cg_preconditioned_solve":
            return _finalize_result(solve_sparse_cg_preconditioned_solve(p))
        if m == "lanczos_tridiagonal_eigen":
            return _finalize_result(solve_lanczos_tridiagonal_eigen(p))
        if m == "gmres_restarted_nonsymmetric":
            return _finalize_result(solve_gmres_restarted_nonsymmetric(p))
        return _fail(
            f"Unknown {ORACLE_NAME} action/mode '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_ieee754_interval_and_krylov_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{mode|action, params}`, flat dict, or JSON string."""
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

        _check_input_nesting(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(
                    f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided"
                )
            chosen_mode = raw_mode
        elif raw_mode is not None:
            chosen_mode = raw_mode
        elif raw_action is not None:
            chosen_mode = raw_action
        else:
            return _fail("Missing required string argument 'mode' (or 'action')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'mode'")
        if len(chosen_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = chosen_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_ieee754_interval_and_krylov_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard catalog, runner & Wave 17-21 discovery aliases
execute_tool = dispatch_ieee754_interval_and_krylov_oracle
run_ieee754_interval_and_krylov_oracle = dispatch_ieee754_interval_and_krylov_oracle
run_tool = dispatch_ieee754_interval_and_krylov_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 6 oracle actions."""
    r_bits = tool_ieee754_interval_and_krylov_oracle(
        "ieee754_ulp_and_rounding_audit",
        {"op": "bit_inspect", "value": "0.1", "format": "binary64", "compare_formats": True},
    )
    r_rump = tool_ieee754_interval_and_krylov_oracle(
        "ieee754_ulp_and_rounding_audit",
        {"op": "cancellation_audit", "case": "rump_polynomial"},
    )
    r_sum = tool_ieee754_interval_and_krylov_oracle(
        "compensated_exact_summation",
        {"preset": "shewchuk_extreme"},
    )
    r_iv = tool_ieee754_interval_and_krylov_oracle(
        "verified_interval_root_cert",
        {"coeffs": [-5, -2, 0, 1], "a": 1.0, "b": 3.0, "target_width": 1e-12},
    )
    r_cg = tool_ieee754_interval_and_krylov_oracle(
        "sparse_cg_preconditioned_solve",
        {"preset": "poisson_2d", "nx": 10, "ny": 10, "preconditioner": "ssor", "tol": 1e-11, "compare_preconditioners": True},
    )
    r_lanc = tool_ieee754_interval_and_krylov_oracle(
        "lanczos_tridiagonal_eigen",
        {"preset": "poisson_2d", "nx": 10, "ny": 10, "k": 2, "which": "both", "lanczos_steps": 60},
    )
    r_gmres = tool_ieee754_interval_and_krylov_oracle(
        "gmres_restarted_nonsymmetric",
        {"preset": "convection_diffusion_2d", "nx": 8, "ny": 8, "nu": 0.05, "cx": 3.0, "cy": 1.5, "restart": 20, "tol": 1e-11},
    )

    checks = {
        "ieee754_bits_and_ulp_verified": bool(
            r_bits.get("ok") and r_bits.get("verified")
            and r_bits.get("decomposition", {}).get("stdlib_math_ulp_verified") is True
        ),
        "rump_catastrophic_cancellation_detected": bool(
            r_rump.get("ok") and r_rump.get("catastrophic_cancellation_detected") is True
            and r_rump.get("exact_rational") == "-54767/66192"
        ),
        "compensated_summation_shewchuk_exact": bool(
            r_sum.get("ok") and r_sum.get("verified")
            and r_sum.get("methods", {}).get("shewchuk_fsum", {}).get("ulp_error") == 0
            and r_sum.get("methods", {}).get("naive", {}).get("abs_error", 0.0) > 0.5
        ),
        "interval_krawczyk_wallis_root_certified": bool(
            r_iv.get("ok") and r_iv.get("verified")
            and r_iv.get("existence_certified") is True
            and r_iv.get("uniqueness_certified") is True
            and r_iv.get("krawczyk_subset_int") is True
            and r_iv.get("final_width", 1.0) < 1e-12
        ),
        "sparse_cg_ssor_poisson_2d_verified": bool(
            r_cg.get("ok") and r_cg.get("verified")
            and r_cg.get("relative_residual", 1.0) < 1e-10
            and r_cg.get("chebyshev_bound_verified") is True
        ),
        "lanczos_poisson_2d_orth_rr_and_gershgorin": bool(
            r_lanc.get("ok") and r_lanc.get("verified")
            and r_lanc.get("orthogonality_error_fro", 1.0) < 1e-12
            and r_lanc.get("max_rayleigh_ritz_residual", 1.0) < 1e-12
            and r_lanc.get("all_selected_converged") is True
            and r_lanc.get("gershgorin_all_included") is True
        ),
        "gmres_convdiff_2d_arnoldi_and_backward_err": bool(
            r_gmres.get("ok") and r_gmres.get("verified")
            and r_gmres.get("relative_residual", 1.0) < 1e-10
            and r_gmres.get("arnoldi_factorization_error_rel", 1.0) < 1e-12
            and r_gmres.get("backward_error_frobenius", 1.0) < 1e-10
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result({
        "ok": all_ok,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "summary": {
            "rump_exact_rational": r_rump.get("exact_rational"),
            "rump_naive_f64": r_rump.get("naive_float64_value"),
            "shewchuk_cond": r_sum.get("condition_number"),
            "wallis_root_mid": r_iv.get("final_midpoint"),
            "wallis_root_width": r_iv.get("final_width"),
            "cg_ssor_iters": r_cg.get("iterations"),
            "cg_ssor_rel_res": r_cg.get("relative_residual"),
            "lanczos_orth_err": r_lanc.get("orthogonality_error_fro"),
            "lanczos_max_rr_res": r_lanc.get("max_rayleigh_ritz_residual"),
            "gmres_iters": r_gmres.get("total_iterations"),
            "gmres_arnoldi_rel": r_gmres.get("arnoldi_factorization_error_rel"),
            "gmres_backward_err": r_gmres.get("backward_error_frobenius"),
        },
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 21D Tool #68: Deterministic IEEE-754 Formal Error-Bound, "
            "Verified Interval Arithmetic & Sparse Krylov Subspace Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode/action and JSON params.")
    p_run.add_argument("--mode", "--action", dest="mode", required=True, type=str, help="Oracle action/mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(get_openai_tool_schema(), indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 21D Tool #68 IEEE-754 Interval & Krylov Oracle DEMO] "
                f"RumpExact={s['rump_exact_rational']} | "
                f"WallisWidth={s['wallis_root_width']:.2e} | "
                f"CG_SSOR_iters={s['cg_ssor_iters']} (res={s['cg_ssor_rel_res']:.2e}) | "
                f"LanczosOrth={s['lanczos_orth_err']:.2e} | "
                f"GMRES_iters={s['gmres_iters']} (arn={s['gmres_arnoldi_rel']:.2e}, bwd={s['gmres_backward_err']:.2e}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_ieee754_interval_and_krylov_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
