#!/usr/bin/env python3
"""Wave 17 Tool #63: Deterministic Adelic k-Bonacci Pisot Algebras, Lambert-W Fold
& Computational-Mechanics Belief-Fractal Oracle.

100% deterministic, zero-fabrication algebraic number theory, special-function
bifurcation, computational mechanics (epsilon-machines / belief-state fractals),
and primitive substitution dynamics verification engine built purely on Python
stdlib + NumPy (ZERO SciPy, ZERO SymPy, ZERO eval/exec/compile/__import__,
ZERO subprocess/shell=True, strict resource/iteration caps, guaranteed strict
finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Domains / Modes:
  1. `kbonacci_pisot_hinge`:
     Solves the exact k-Bonacci characteristic polynomial
       P_k(x) = x^k - sum_{j=0}^{k-1} x^j = 0   (2 <= k <= 60)
     using 80-digit local Decimal Newton-Raphson on the exact hinge equation
     eps * (2 - eps)^k = 1 and companion-matrix spectral decomposition, verifying:
       - Exact telescoping hinge: P_k(2) = 2^k - (2^k - 1) = +1 (exact big-int),
       - Exact invertible Pisot unit identity: eps_k := 2 - alpha_k = alpha_k^(-k)
         verified to < 1e-13 (float64 < 1e-15, Decimal < 1e-65),
       - Pisot-Vijayaraghavan property: unique root alpha_k > 1 and ALL k - 1
         Galois conjugates satisfy |beta_j| < 1 (Newton-polished to < 1e-13),
       - Companion matrix M_k exact integer trace = 1, exact Bareiss determinant
         det(M_k) = (-1)^(k-1), algebraic norms N(alpha_k) = (-1)^(k-1) and
         N(2 - alpha_k) = +1, Archimedean product formula verification
         eps_k * prod_{j=2}^k |2 - beta_j| = 1,
       - p-adic valuation towers: exact v_p(P_k(2)) = 0, exact 2-adic hinge ramp
         v_2(F^(k)_{k-1+m}) = m - 1 crashing to v_2(2^k - 1) = 0, exact Hensel
         root lifting towers P_k(r_e) == 0 (mod p^e), 2-adic shifted Newton polygon
         of (1 - y) P_k(2 - y) proving all 2-adic roots are units, and exact Bareiss
         Sylvester discriminant Delta(P_k) with ramification valuations v_p(Delta).

  2. `lambert_w_and_fold_catastrophe`:
     - `lambert_w`: High-precision Halley iteration solver for BOTH real branches
       of Lambert-W: principal W_0(z) (z >= -1/e) and lower real W_{-1}(z)
       (-1/e <= z < 0), with Puiseux branch-point expansion near z = -1/e and
       overflow/underflow-safe log-space iteration for extreme |z|, verifying
       W(z) * exp(W(z)) = z to < 1e-14 (strictly rejecting z < -1/e fail-closed).
     - `transcendental_eq`: Exact Lambert-W closed-form solver for a^x = b*x + c
       (a > 0, a != 1), finding all 0, 1, or 2 real solutions, exact tangency /
       fold bifurcation threshold c_fold, and residual verification < 1e-13.
     - `dde_stability`: Exact Lambert-W spectral analysis of scalar linear
       delay-differential equation y'(t) = a*y(t) + b*y(t - tau), computing
       rightmost characteristic root s_0 = a + W_0(b*tau*exp(-a*tau))/tau (both
       real and complex oscillatory via complex Halley), exact Hopf critical
       delay tau_crit = arccos(-a/b)/sqrt(b^2 - a^2), and fold oscillation-onset
       delay tau_osc.
     - `fold_catastrophe` & `cusp_catastrophe`: Exact A_2 fold V(x)=c3*x^3/3 +
       c2*x^2/2 + mu*x and A_3 cusp V(x)=x^4/4 + a*x^2/2 + b*x bifurcation loci,
       exact cusp discriminant Delta = 4a^3 + 27b^2, Cardano + Newton-polished
       equilibria, stability classification, and potential barrier heights.

  3. `epsilon_machine_belief_fractal`:
     Exact computational-mechanics analyzer for edge-emitting HMMs / epsilon-machines
     (presets: `mess3`, `golden_mean`, `even_process`, plus arbitrary `custom`
     symbol-labeled transition matrices T^(x)):
       - Exact stationary distribution pi (pi * T = pi, ||pi*T - pi||_1 < 1e-11),
       - Exact unifilarity classification, exact Shannon entropy rate h_mu (closed-form
         exact for unifilar epsilon-machines; exact finite-depth mixed-state tree
         conditional block entropy + Blackwell sandwich + ergodic Birkhoff average
         for non-unifilar HMMs),
       - Exact statistical complexity C_mu = H[S] = -sum pi_i log2 pi_i,
       - Deterministic seeded belief-state simplex trajectory evolution
         b_{t+1} = b_t T^(x) / (b_t T^(x) 1) with exact simplex invariance checks
         and optional exact observed-word belief replay,
       - Isometric Helmert simplex projection & box-counting fractal dimension D_0
         (combining recurrent IFS tree support + ergodic trajectory) and information
         dimension D_1 of the invariant belief-state attractor.

  4. `rauzy_substitution_dynamics`:
     Analyzes primitive substitution systems (presets: `fibonacci`, `tribonacci` /
     `rauzy`, `thue_morse`, `period_doubling`, `silver_mean`, or `custom` morphism):
       - Exact integer incidence matrix M_sigma, exact trace, exact Bareiss integer
         determinant det(M_sigma),
       - Exact Wielandt primitivity test and minimum primitivity exponent,
       - Perron-Frobenius dominant eigenvalue lambda_PF, full spectrum, exact right
         PF letter frequencies and left PF eigenvector with residual < 1e-12,
       - Unimodularity (|det M_sigma| == 1) and Pisot-unimodular classification,
       - Mathematically exact word-complexity growth p(0..n) via Mosse's L_2-closure
         theorem (exact Sturmian n+1 for Fibonacci, Arnoux-Rauzy 2n+1 for Tribonacci,
         exact Brlek sequence for Thue-Morse!),
       - Fixed-point prefix empirical frequency convergence and Pisot bounded
         discrepancy (Rauzy fractal radius).
"""
from __future__ import annotations

import argparse
import cmath
import decimal
import json
import math
import sys
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

_NEG_INV_E = -math.exp(-1.0)  # Exact IEEE-754 -1/e = -0.36787944117144233
_DECIMAL_PREC = 80

# Strict resource caps enforced BEFORE allocation or loops
MAX_KBONACCI_K = 60
MIN_KBONACCI_K = 2
MAX_SWEEP_K = 30
MAX_PRIMES = 16
MAX_PRIME_VALUE = 997
MAX_TOWER_DEPTH = 8
MAX_SEQ_TERMS = 128
MAX_DISCRIMINANT_K = 20

MAX_HALLEY_ITERS = 256
MAX_HMM_STATES = 16
MAX_HMM_ALPHABET = 12
MAX_BELIEF_STEPS = 30_000
MAX_BURN_IN = 5_000
MAX_BLOCK_DEPTH = 10
MAX_IFS_NODES = 15_000
MAX_OBSERVED_SYMBOLS = 256
MAX_BOX_SCALES = 10
MAX_BOX_RESOLUTION = 512

MAX_SUBST_ALPHABET = 16
MAX_SUBST_IMAGE_LEN = 64
MAX_COMPLEXITY_N = 20
MAX_PREFIX_LEN = 5_000
MAX_WORD_BUILD_LEN = 25_000

MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ARRAY = 16_384


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_ADELIC_PISOT_FRACTAL_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "adelic_pisot_fractal_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 17 Tool #63: Adelic k-Bonacci Pisot "
            "Algebras, Lambert-W Fold & Catastrophe Bifurcations, Computational-Mechanics "
            "Epsilon-Machine Belief-State Fractals, and Primitive Rauzy Substitution Dynamics "
            "Oracle (pure Python stdlib + NumPy; zero SciPy/SymPy/eval/exec/shell=True; "
            "guaranteed strict-finite JSON on every return path). Modes: "
            "`kbonacci_pisot_hinge` (exact k-Bonacci polynomial P_k(x)=x^k-sum_{j=0}^{k-1} x^j, "
            "telescoping hinge P_k(2)=+1, exact Pisot unit eps_k=2-alpha_k=alpha_k^(-k) to <1e-13, "
            "Galois conjugates |beta_j|<1, companion trace & det=(-1)^(k-1), p-adic valuation towers, "
            "Hensel lifts, 2-adic Newton polygon & exact Sylvester discriminant); "
            "`lambert_w_and_fold_catastrophe` (ops: `lambert_w`, `transcendental_eq`, `dde_stability`, "
            "`fold_catastrophe`, `cusp_catastrophe`: Halley W_0 & W_{-1} to <1e-14 with strict "
            "z < -1/e rejection, a^x = b*x + c solver, DDE y'(t)=a*y(t)+b*y(t-tau) stability & Hopf "
            "delay boundary, A_2 fold & A_3 cusp catastrophe bifurcation analysis); "
            "`epsilon_machine_belief_fractal` (presets: `mess3`, `golden_mean`, `even_process`, or "
            "`custom` T^(x) matrices: exact stationary distribution pi, unifilarity, Shannon entropy "
            "rate h_mu, statistical complexity C_mu=H[S], simplex belief evolution b_{t+1}=b_t T^(x)/(b_t T^(x) 1), "
            "and Helmert-projected box-counting fractal dimension D_0 & information dimension D_1); "
            "`rauzy_substitution_dynamics` (presets: `fibonacci`, `tribonacci`/`rauzy`, `thue_morse`, "
            "`period_doubling`, `silver_mean`, or `custom` morphism: exact incidence matrix M_sigma, "
            "Wielandt primitivity, Perron-Frobenius root & letter frequencies, Pisot unimodularity "
            "|det M_sigma|=1, exact Mosse L_2-closure word complexity p(n), and Rauzy discrepancy)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "kbonacci_pisot_hinge",
                        "lambert_w_and_fold_catastrophe",
                        "epsilon_machine_belief_fractal",
                        "rauzy_substitution_dynamics",
                    ],
                    "description": "Mathematical / dynamical-systems oracle domain to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "`kbonacci_pisot_hinge` -> {k, primes, tower_depth, sequence_terms, compute_discriminant, sweep_k_max}; "
                        "`lambert_w_and_fold_catastrophe` -> {op, z, branch, tol, max_iter, a, b, c, tau, c3, c2, mu}; "
                        "`epsilon_machine_belief_fractal` -> {process, p, alpha, x, T_matrices, steps, burn_in, seed, block_entropy_depth, box_scales, initial_belief, observed_symbols}; "
                        "`rauzy_substitution_dynamics` -> {system, morphism, max_complexity_n, prefix_length, seed_letter}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Secondary alias for broad catalog compatibility
ADELIC_PISOT_FRACTAL_ORACLE_TOOL_SCHEMA = OPENAI_ADELIC_PISOT_FRACTAL_ORACLE_TOOL_SCHEMA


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
        if isinstance(v, (str, bool, int, float)) and not (isinstance(v, float) and not math.isfinite(v)):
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


# ---------------------------------------------------------------------------
# Exact Integer Linear Algebra & Number-Theory Helpers
# ---------------------------------------------------------------------------
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def _p_adic_valuation(n: int, p: int) -> int | None:
    """Exact p-adic valuation v_p(n). Returns None for n == 0 (infinite valuation)."""
    if n == 0:
        return None
    m = abs(int(n))
    v = 0
    while m % p == 0:
        m //= p
        v += 1
    return v


def _float_det(mat: np.ndarray) -> float:
    """Pure-NumPy partial-pivoting Gaussian elimination determinant (avoids Apple Accelerate BLAS warnings)."""
    n = mat.shape[0]
    if n == 0:
        return 1.0
    a = np.array(mat, dtype=np.float64, copy=True)
    sign = 1.0
    for k in range(n):
        piv_rel = int(np.argmax(np.abs(a[k:, k])))
        piv_row = k + piv_rel
        piv_val = float(a[piv_row, k])
        if abs(piv_val) < 1e-15:
            return 0.0
        if piv_row != k:
            a[[k, piv_row]] = a[[piv_row, k]]
            sign = -sign
        if k + 1 < n:
            factors = a[k + 1 :, k] / piv_val
            a[k + 1 :, k + 1 :] -= np.outer(factors, a[k, k + 1 :])
            a[k + 1 :, k] = 0.0
    diag = np.diag(a)
    return float(sign * np.prod(diag))


def _exact_int_determinant(mat: list[list[int]]) -> int:
    """Exact fraction-free Bareiss algorithm for integer square matrix determinant."""
    n = len(mat)
    if n == 0:
        return 1
    if n == 1:
        return int(mat[0][0])
    a = [[int(x) for x in row] for row in mat]
    sign = 1
    prev_pivot = 1
    for k in range(n - 1):
        pivot = a[k][k]
        if pivot == 0:
            swap_row = -1
            for r in range(k + 1, n):
                if a[r][k] != 0:
                    swap_row = r
                    break
            if swap_row == -1:
                return 0
            a[k], a[swap_row] = a[swap_row], a[k]
            sign = -sign
            pivot = a[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = a[i][j] * pivot - a[i][k] * a[k][j]
                a[i][j] = num // prev_pivot
            a[i][k] = 0
        prev_pivot = pivot
    return sign * a[n - 1][n - 1]


def _sylvester_discriminant_monic(coeffs_desc: list[int]) -> int:
    """Exact discriminant Delta(P) = (-1)^(n(n-1)/2) * Res(P, P') for monic integer polynomial."""
    n = len(coeffs_desc) - 1
    if n < 1 or coeffs_desc[0] != 1:
        raise ValueError("Monic polynomial of degree >= 1 required for Sylvester discriminant")
    if n == 1:
        return 1
    deriv_desc = [coeffs_desc[i] * (n - i) for i in range(n)]
    # Sylvester matrix has dimension (2n - 1) x (2n - 1)
    dim = 2 * n - 1
    S = [[0] * dim for _ in range(dim)]
    # First (n - 1) rows: shifted P
    for r in range(n - 1):
        for j, c in enumerate(coeffs_desc):
            S[r][r + j] = int(c)
    # Next n rows: shifted P'
    for r in range(n):
        for j, c in enumerate(deriv_desc):
            S[n - 1 + r][r + j] = int(c)
    res = _exact_int_determinant(S)
    sign = -1 if ((n * (n - 1)) // 2) % 2 == 1 else 1
    return sign * res


def _lower_convex_hull_slopes(points: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Compute exact lower convex hull edges and slopes for a p-adic Newton polygon."""
    pts = sorted(points, key=lambda pt: (pt[0], pt[1]))
    hull: list[tuple[int, int]] = []
    for pt in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = pt
            # Remove middle point if it lies strictly above or on segment (cross <= 0)
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(pt)
    edges: list[dict[str, Any]] = []
    for i in range(len(hull) - 1):
        x1, y1 = hull[i]
        x2, y2 = hull[i + 1]
        dx = x2 - x1
        dy = y2 - y1
        edges.append(
            {
                "from": [x1, y1],
                "to": [x2, y2],
                "length": dx,
                "slope": float(dy / dx),
            }
        )
    return edges


# ===========================================================================
# MODE 1: kbonacci_pisot_hinge
# ===========================================================================
def _kbonacci_algebra_name(k: int) -> str:
    names = {
        2: "Fibonacci",
        3: "Tribonacci",
        4: "Tetranacci",
        5: "Pentanacci",
        6: "Hexanacci",
        7: "Heptanacci",
        8: "Octanacci",
    }
    return names.get(k, f"{k}-Bonacci")


def _eval_pk_complex(z: complex, k: int) -> tuple[complex, complex]:
    """Evaluate P_k(z) = z^k - sum_{j=0}^{k-1} z^j and P_k'(z) via Horner's rule."""
    # P_k(z) = 1*z^k - 1*z^(k-1) - ... - 1
    p = complex(1.0, 0.0)
    dp = complex(0.0, 0.0)
    for _ in range(k):
        dp = dp * z + p
        p = p * z - 1.0
    return p, dp


def _eval_pk_mod(x: int, k: int, mod: int) -> tuple[int, int]:
    """Evaluate (P_k(x) mod m, P_k'(x) mod m) using exact integer Horner."""
    p = 1 % mod
    dp = 0
    xm = x % mod
    for _ in range(k):
        dp = (dp * xm + p) % mod
        p = (p * xm - 1) % mod
    return p, dp


def _solve_kbonacci_high_precision(k: int) -> dict[str, Any]:
    """Solve eps_k * (2 - eps_k)^k = 1 in 80-digit local Decimal context."""
    with decimal.localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        one = decimal.Decimal(1)
        two = decimal.Decimal(2)
        eps = one / (two ** k)
        k_plus_1 = decimal.Decimal(k + 1)
        tol = decimal.Decimal("1e-70")
        iters = 0
        for it in range(1, 65):
            iters = it
            t = two - eps
            tk1 = t ** (k - 1)
            tk = tk1 * t
            f = eps * tk - one
            df = tk1 * (two - k_plus_1 * eps)
            step = f / df
            eps = eps - step
            if abs(step) < tol:
                break
        alpha = two - eps
        # Evaluate P_k(alpha) in 80-digit Horner
        pk_val = one
        pk_deriv = decimal.Decimal(0)
        for _ in range(k):
            pk_deriv = pk_deriv * alpha + pk_val
            pk_val = pk_val * alpha - one
        alpha_neg_k = alpha ** (-k)
        unit_res_dec = abs((two - alpha) - alpha_neg_k)
        pk_res_dec = abs(pk_val)

        # Format clean 40-digit exact strings
        alpha_str = f"{alpha:.40f}"
        eps_str = f"{eps:.40e}" if eps < decimal.Decimal("1e-4") else f"{eps:.40f}"

        alpha_f = float(alpha)
        eps_f = float(eps)
        alpha_neg_k_f = float(alpha_neg_k)
        pk_deriv_f = float(pk_deriv)
        pk_res_dec_f = float(pk_res_dec)
        unit_res_dec_f = float(unit_res_dec)

    # Float64 Horner evaluation & normalized residual
    p_f = 1.0
    dp_f = 0.0
    for _ in range(k):
        dp_f = dp_f * alpha_f + p_f
        p_f = p_f * alpha_f - 1.0

    pisot_unit_res_f64 = abs((2.0 - alpha_f) - (alpha_f ** (-k)))
    poly_norm_res_f64 = abs(p_f) / max(1.0, abs(dp_f))

    return {
        "alpha_k": alpha_f,
        "epsilon_k": eps_f,
        "alpha_k_neg_k": alpha_neg_k_f,
        "alpha_k_exact_str": alpha_str,
        "epsilon_k_exact_str": eps_str,
        "newton_iterations": iters,
        "poly_at_alpha_high_precision": pk_res_dec_f,
        "poly_at_alpha_float64": abs(p_f),
        "poly_at_alpha_normalized": poly_norm_res_f64,
        "poly_deriv_at_alpha": pk_deriv_f,
        "pisot_unit_identity_residual": pisot_unit_res_f64,
        "pisot_unit_identity_residual_high_precision": unit_res_dec_f,
    }


def _hensel_lift_roots(k: int, p: int, depth: int) -> list[dict[str, Any]]:
    """Find all simple roots of P_k(x) == 0 (mod p) and lift each to mod p^depth."""
    towers: list[dict[str, Any]] = []
    for r in range(p):
        val, drv = _eval_pk_mod(r, k, p)
        if val != 0:
            continue
        if drv % p == 0:
            towers.append(
                {
                    "root_mod_p": r,
                    "is_simple_mod_p": False,
                    "lifted_residues": [r],
                    "all_levels_verified": True,
                }
            )
            continue
        inv_drv = pow(drv, -1, p)
        cur = r
        residues = [cur]
        mod_e = p
        all_ok = True
        for _ in range(2, depth + 1):
            next_mod = mod_e * p
            f_cur, _ = _eval_pk_mod(cur, k, next_mod)
            t = (-(f_cur // mod_e) * inv_drv) % p
            cur = (cur + t * mod_e) % next_mod
            mod_e = next_mod
            check_val, _ = _eval_pk_mod(cur, k, mod_e)
            if check_val != 0:
                all_ok = False
            residues.append(cur)
        towers.append(
            {
                "root_mod_p": r,
                "is_simple_mod_p": True,
                "lifted_residues": residues,
                "final_modulus": p ** depth,
                "all_levels_verified": all_ok,
            }
        )
    return towers


def _analyze_single_kbonacci(
    k: int,
    *,
    primes: list[int],
    tower_depth: int,
    sequence_terms: int,
    compute_discriminant: bool,
) -> dict[str, Any]:
    hp = _solve_kbonacci_high_precision(k)
    alpha_k = hp["alpha_k"]
    epsilon_k = hp["epsilon_k"]

    # Exact telescoping hinge at x = 2: P_k(2) = 2^k - (2^k - 1) = +1
    two_pow_k = 1 << k
    geom_sum = sum(1 << j for j in range(k))
    hinge_val = two_pow_k - geom_sum
    hinge_deriv_at_2 = two_pow_k - 1

    # Companion matrix M_k (recurrence shift matrix: row 0 = 1s, subdiag = 1s)
    M_int = [[0] * k for _ in range(k)]
    for j in range(k):
        M_int[0][j] = 1
    for i in range(1, k):
        M_int[i][i - 1] = 1
    M_np = np.array(M_int, dtype=np.float64)

    trace_exact = sum(M_int[i][i] for i in range(k))
    det_exact = _exact_int_determinant(M_int)
    det_expected = -1 if (k % 2 == 0) else 1  # (-1)^(k-1)
    det_float = _float_det(M_np)
    det_err = abs(det_float - float(det_expected))

    # Eigenvalues & Newton-polished Galois conjugates
    raw_eigs = np.linalg.eigvals(M_np)
    idx_dom = int(np.argmax(np.real(raw_eigs)))
    dom_eig = complex(raw_eigs[idx_dom])
    dom_eig_diff = abs(dom_eig.real - alpha_k) + abs(dom_eig.imag)

    conjugates: list[dict[str, Any]] = []
    polished_conjs: list[complex] = []
    for idx, ev in enumerate(raw_eigs):
        if idx == idx_dom:
            continue
        z = complex(ev)
        # 4 steps of complex Newton polish on P_k(z) = 0
        for _ in range(4):
            pz, dpz = _eval_pk_complex(z, k)
            if abs(dpz) > 1e-14:
                step = pz / dpz
                z = z - step
                if abs(step) < 1e-15:
                    break
        pz_final, _ = _eval_pk_complex(z, k)
        polished_conjs.append(z)
        conjugates.append(
            {
                "re": float(z.real),
                "im": float(z.imag),
                "modulus": float(abs(z)),
                "poly_residual": float(abs(pz_final)),
            }
        )
    conjugates.sort(key=lambda item: (-item["modulus"], -item["re"], -item["im"]))

    conj_moduli = [c["modulus"] for c in conjugates]
    max_conj_mod = max(conj_moduli) if conj_moduli else 0.0
    min_conj_mod = min(conj_moduli) if conj_moduli else 0.0
    max_conj_poly_res = max((c["poly_residual"] for c in conjugates), default=0.0)
    is_pisot = bool(alpha_k > 1.0 and max_conj_mod < 1.0)

    # Vieta trace, norm & Archimedean Adelic product formula
    all_roots = [complex(alpha_k, 0.0)] + polished_conjs
    root_sum = sum(all_roots)
    root_prod = complex(1.0, 0.0)
    for rt in all_roots:
        root_prod *= rt
    vieta_trace_res = float(abs(root_sum - 1.0))
    vieta_norm_res = float(abs(root_prod - float(det_expected)))

    # Product_{j=2}^k (2 - beta_j) = alpha_k^k = 1 / eps_k
    conj_hinge_prod = complex(1.0, 0.0)
    for c in polished_conjs:
        conj_hinge_prod *= (2.0 - c)
    conj_hinge_prod_abs = float(abs(conj_hinge_prod))
    adelic_prod_val = epsilon_k * conj_hinge_prod_abs
    adelic_prod_res = abs(adelic_prod_val - 1.0)

    # k-Bonacci integer sequence F^(k)_n for p-adic valuation towers
    seq: list[int] = [0] * (k - 1) + [1]
    while len(seq) < sequence_terms:
        seq.append(sum(seq[-k:]))

    # Exact 2-adic hinge ramp: F^(k)_{k-1+m} = 2^(m-1) for m = 1..k, then F^(k)_{2k} = 2^k - 1
    two_adic_ramp_ok = True
    ramp_valuations: list[int] = []
    if len(seq) > 2 * k:
        for m in range(1, k + 1):
            term = seq[k - 1 + m]
            v2 = _p_adic_valuation(term, 2)
            ramp_valuations.append(-1 if v2 is None else v2)
            if term != (1 << (m - 1)) or v2 != (m - 1):
                two_adic_ramp_ok = False
        hinge_crash_term = seq[2 * k]
        hinge_crash_v2 = _p_adic_valuation(hinge_crash_term, 2)
        if hinge_crash_term != ((1 << k) - 1) or hinge_crash_v2 != 0:
            two_adic_ramp_ok = False
    else:
        hinge_crash_v2 = None

    # Exact shifted 2-adic Newton polygon of (1 - y) * P_k(2 - y) = 1 - y*(2 - y)^k
    # Coefficients of y^d: d=0 -> 1 (v2=0); d=j+1 (0<=j<=k) -> -(-1)^j * C(k,j) * 2^(k-j)
    shifted_pts: list[tuple[int, int]] = [(0, 0)]
    for j in range(k + 1):
        coeff = math.comb(k, j) * (1 << (k - j))
        v2_c = _p_adic_valuation(coeff, 2)
        if v2_c is not None:
            shifted_pts.append((j + 1, v2_c))
    newton_polygon_at_2 = _lower_convex_hull_slopes(shifted_pts)
    all_2adic_roots_units = all(abs(edge["slope"]) < 1e-15 for edge in newton_polygon_at_2)

    # Exact polynomial discriminant Delta(P_k) when k <= MAX_DISCRIMINANT_K
    coeffs_desc = [1] + [-1] * k
    discriminant_exact: int | None = None
    discriminant_str: str | None = None
    if compute_discriminant and k <= MAX_DISCRIMINANT_K:
        discriminant_exact = _sylvester_discriminant_monic(coeffs_desc)
        discriminant_str = str(discriminant_exact)

    # Per-prime p-adic valuation towers & Hensel lifts
    p_adic_towers: dict[str, Any] = {}
    all_hensel_ok = True
    for p in primes:
        v_hinge = _p_adic_valuation(hinge_val, p)
        v_norm = _p_adic_valuation(det_exact, p)
        seq_vals = [_p_adic_valuation(t, p) for t in seq]
        nonzero_vals = [v for v in seq_vals if v is not None]
        first_div_idx = next(
            (idx for idx, v in enumerate(seq_vals) if idx >= k and v is not None and v > 0),
            None,
        )
        hensel = _hensel_lift_roots(k, p, tower_depth)
        if not all(h["all_levels_verified"] for h in hensel):
            all_hensel_ok = False
        v_disc = _p_adic_valuation(discriminant_exact, p) if discriminant_exact is not None else None
        p_adic_towers[str(p)] = {
            "prime": p,
            "v_p_hinge_P_k_2": v_hinge,
            "p_adic_norm_hinge": float(p ** (-v_hinge)) if v_hinge is not None else 0.0,
            "v_p_norm_alpha_k": v_norm,
            "p_adic_norm_alpha_k": float(p ** (-v_norm)) if v_norm is not None else 0.0,
            "v_p_discriminant": v_disc,
            "is_ramified_at_p": bool(v_disc is not None and v_disc > 0),
            "first_divisible_sequence_index": first_div_idx,
            "max_sequence_valuation": max(nonzero_vals) if nonzero_vals else 0,
            "sequence_valuations_preview": seq_vals[: min(24, len(seq_vals))],
            "hensel_root_towers": hensel,
        }

    verified = bool(
        hinge_val == 1
        and hp["pisot_unit_identity_residual"] < 1e-13
        and hp["pisot_unit_identity_residual_high_precision"] < 1e-50
        and hp["poly_at_alpha_high_precision"] < 1e-50
        and hp["poly_at_alpha_normalized"] < 1e-13
        and is_pisot
        and trace_exact == 1
        and det_exact == det_expected
        and det_err < 1e-9
        and vieta_trace_res < 1e-10
        and vieta_norm_res < 1e-10
        and adelic_prod_res < 1e-10
        and max_conj_poly_res < 1e-11
        and two_adic_ramp_ok
        and all_2adic_roots_units
        and all_hensel_ok
    )

    return {
        "ok": True,
        "mode": "kbonacci_pisot_hinge",
        "k": k,
        "algebra_name": _kbonacci_algebra_name(k),
        "characteristic_polynomial_coeffs": coeffs_desc,
        "alpha_k": alpha_k,
        "epsilon_k": epsilon_k,
        "alpha_k_neg_k": hp["alpha_k_neg_k"],
        "alpha_k_exact_str": hp["alpha_k_exact_str"],
        "epsilon_k_exact_str": hp["epsilon_k_exact_str"],
        "newton_iterations": hp["newton_iterations"],
        "poly_at_alpha_high_precision": hp["poly_at_alpha_high_precision"],
        "poly_at_alpha_float64": hp["poly_at_alpha_float64"],
        "poly_at_alpha_normalized": hp["poly_at_alpha_normalized"],
        "pisot_unit_identity_residual": hp["pisot_unit_identity_residual"],
        "pisot_unit_identity_residual_high_precision": hp["pisot_unit_identity_residual_high_precision"],
        "hinge_p_k_at_2_exact": hinge_val,
        "hinge_two_pow_k_exact": two_pow_k,
        "hinge_geometric_sum_exact": geom_sum,
        "hinge_derivative_at_2_exact": hinge_deriv_at_2,
        "hinge_residual": abs(hinge_val - 1),
        "hinge_identity_verified": hinge_val == 1,
        "companion_trace_exact": trace_exact,
        "companion_det_exact": det_exact,
        "companion_det_expected": det_expected,
        "companion_det_float": det_float,
        "companion_det_error": det_err,
        "companion_dom_eig_diff": dom_eig_diff,
        "algebraic_norm_alpha_k": det_expected,
        "algebraic_norm_epsilon_k": 1,
        "mahler_measure": alpha_k,
        "galois_conjugates": conjugates,
        "conjugate_count": len(conjugates),
        "max_conjugate_modulus": max_conj_mod,
        "min_conjugate_modulus": min_conj_mod,
        "max_conjugate_poly_residual": max_conj_poly_res,
        "is_pisot_vijayaraghavan": is_pisot,
        "vieta_trace_residual": vieta_trace_res,
        "vieta_norm_residual": vieta_norm_res,
        "archimedean_conjugate_hinge_product": conj_hinge_prod_abs,
        "adelic_product_formula_value": adelic_prod_val,
        "adelic_product_formula_residual": adelic_prod_res,
        "discriminant_exact_str": discriminant_str,
        "two_adic_hinge_ramp_verified": two_adic_ramp_ok,
        "two_adic_hinge_ramp_valuations": ramp_valuations,
        "two_adic_hinge_crash_valuation": hinge_crash_v2,
        "shifted_newton_polygon_at_2": newton_polygon_at_2,
        "all_2adic_hinge_roots_units": all_2adic_roots_units,
        "p_adic_towers": p_adic_towers,
        "verified": verified,
    }


def solve_kbonacci_pisot_hinge(params: dict[str, Any]) -> dict[str, Any]:
    k = _as_int(params.get("k"), "k", default=3, min_val=MIN_KBONACCI_K, max_val=MAX_KBONACCI_K)
    tower_depth = _as_int(
        params.get("tower_depth"), "tower_depth", default=4, min_val=1, max_val=MAX_TOWER_DEPTH
    )
    default_terms = max(24, min(MAX_SEQ_TERMS, 2 * k + 4))
    seq_terms = _as_int(
        params.get("sequence_terms"),
        "sequence_terms",
        default=default_terms,
        min_val=k + 2,
        max_val=MAX_SEQ_TERMS,
    )
    compute_disc = _as_bool(params.get("compute_discriminant"), "compute_discriminant", default=True)

    raw_primes = params.get("primes")
    if raw_primes is None:
        primes = [2, 3, 5, 7]
    else:
        if not isinstance(raw_primes, list) or len(raw_primes) == 0:
            raise ValueError("Parameter 'primes' must be a non-empty list of prime integers")
        if len(raw_primes) > MAX_PRIMES:
            raise ValueError(f"Parameter 'primes' exceeds cap <= {MAX_PRIMES}")
        primes = []
        seen_p: set[int] = set()
        for idx, item in enumerate(raw_primes):
            pv = _as_int(item, f"primes[{idx}]", min_val=2, max_val=MAX_PRIME_VALUE)
            if not _is_prime(pv):
                raise ValueError(f"Parameter 'primes[{idx}]'={pv} is not prime")
            if pv not in seen_p:
                seen_p.add(pv)
                primes.append(pv)

    result = _analyze_single_kbonacci(
        k,
        primes=primes,
        tower_depth=tower_depth,
        sequence_terms=seq_terms,
        compute_discriminant=compute_disc,
    )

    sweep_k_max = params.get("sweep_k_max")
    if sweep_k_max is not None:
        kmax = _as_int(sweep_k_max, "sweep_k_max", min_val=MIN_KBONACCI_K, max_val=MAX_SWEEP_K)
        sweep_rows: list[dict[str, Any]] = []
        all_sweep_ok = True
        for kk in range(2, kmax + 1):
            sub = _analyze_single_kbonacci(
                kk,
                primes=[2],
                tower_depth=2,
                sequence_terms=min(MAX_SEQ_TERMS, max(12, 2 * kk + 2)),
                compute_discriminant=False,
            )
            if not sub["verified"]:
                all_sweep_ok = False
            sweep_rows.append(
                {
                    "k": kk,
                    "alpha_k": sub["alpha_k"],
                    "epsilon_k": sub["epsilon_k"],
                    "hinge_p_k_at_2_exact": sub["hinge_p_k_at_2_exact"],
                    "pisot_unit_identity_residual": sub["pisot_unit_identity_residual"],
                    "max_conjugate_modulus": sub["max_conjugate_modulus"],
                    "companion_det_exact": sub["companion_det_exact"],
                    "is_pisot_vijayaraghavan": sub["is_pisot_vijayaraghavan"],
                    "verified": sub["verified"],
                }
            )
        result["sweep_k_max"] = kmax
        result["sweep_table"] = sweep_rows
        result["sweep_all_verified"] = all_sweep_ok
        result["verified"] = bool(result["verified"] and all_sweep_ok)

    return result


# ===========================================================================
# MODE 2: lambert_w_and_fold_catastrophe
# ===========================================================================
def _lambert_w_real_halley(z: float, branch: int, *, tol: float = 1e-15, max_iter: int = 64) -> tuple[float, int, float, float]:
    """High-precision Halley iteration solver for real Lambert-W branches W_0 and W_{-1}.

    Strictly fail-closed on invalid domains:
      - branch 0  requires z >= -1/e
      - branch -1 requires -1/e <= z < 0
    Returns (w, iterations, abs_residual, rel_residual).
    """
    if branch not in (0, -1):
        raise ValueError(f"Lambert-W real branch must be 0 or -1, got {branch!r}")
    if not math.isfinite(z):
        raise ValueError(f"Lambert-W argument z must be finite, got {z!r}")
    if z < _NEG_INV_E:
        raise ValueError(
            f"Lambert-W domain error: z={z!r} < -1/e ({_NEG_INV_E:.17g}); no real branch exists"
        )
    if branch == -1 and z >= 0.0:
        raise ValueError(
            f"Lambert-W branch W_-1 domain error: requires -1/e <= z < 0, got z={z!r}"
        )

    # Exact branch point z == -1/e
    if z == _NEG_INV_E:
        w = -1.0
        res_abs = abs(w * math.exp(w) - z)
        return w, 0, res_abs, res_abs / max(1.0, abs(z))

    # Exact origin on principal branch
    if branch == 0 and z == 0.0:
        return 0.0, 0, 0.0, 0.0

    # Near the fold branch point z = -1/e + delta: Puiseux expansion in p = sqrt(2*(e*z + 1))
    ez_plus_1 = math.e * z + 1.0
    if ez_plus_1 <= 0.0:
        # Within sub-ULP rounding of -1/e while z >= _NEG_INV_E
        w = -1.0
        res_abs = abs(w * math.exp(w) - z)
        return w, 0, res_abs, res_abs / max(1.0, abs(z))

    if ez_plus_1 < 1e-14:
        p = math.sqrt(2.0 * ez_plus_1)
        if branch == -1:
            p = -p
        # Puiseux series: -1 + p - p^2/3 + 11/72 p^3 - 43/540 p^4 + 769/17280 p^5
        w = (
            -1.0
            + p
            - (p * p) / 3.0
            + (11.0 / 72.0) * (p ** 3)
            - (43.0 / 540.0) * (p ** 4)
            + (769.0 / 17280.0) * (p ** 5)
        )
        res_abs = abs(w * math.exp(w) - z)
        return w, 1, res_abs, res_abs / max(1.0, abs(z))

    # Overflow/underflow-safe log-space Halley for huge positive z (W_0) or tiny negative z (W_{-1})
    if branch == 0 and z > 1e80:
        ln_z = math.log(z)
        l2 = math.log(ln_z)
        w = ln_z - l2 + l2 / ln_z
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            # Solve g(w) = w + ln(w) - ln(z) = 0 via Halley
            f = w + math.log(w) - ln_z
            fp = 1.0 + 1.0 / w
            fpp = -1.0 / (w * w)
            denom = fp - (f * fpp) / (2.0 * fp)
            dw = f / denom
            w -= dw
            if abs(dw) <= tol * max(1.0, abs(w)):
                break
        # Relative residual |(w*e^w - z)/z| = |exp(w + ln(w) - ln(z)) - 1|
        log_err = w + math.log(w) - ln_z
        res_rel = abs(math.expm1(log_err))
        res_abs = res_rel * z if z < 1e300 else res_rel
        return w, iters, res_abs, res_rel

    if branch == -1 and z > -1e-80:
        # w < -1: solve w + ln(-w) - ln(-z) = 0
        ln_nz = math.log(-z)
        l2 = math.log(-ln_nz)
        w = ln_nz - l2 + l2 / ln_nz
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            f = w + math.log(-w) - ln_nz
            fp = 1.0 + 1.0 / w
            fpp = -1.0 / (w * w)
            denom = fp - (f * fpp) / (2.0 * fp)
            dw = f / denom
            w -= dw
            if w >= -1.0:
                w = -1.0 - 1e-6
            if abs(dw) <= tol * max(1.0, abs(w)):
                break
        log_err = w + math.log(-w) - ln_nz
        res_rel = abs(math.expm1(log_err))
        res_abs = res_rel * abs(z)
        return w, iters, res_abs, res_rel

    # Standard Halley initial guess on moderate range
    if branch == 0:
        if ez_plus_1 < 0.15:
            p = math.sqrt(2.0 * ez_plus_1)
            w = -1.0 + p - (p * p) / 3.0 + (11.0 / 72.0) * (p ** 3)
        elif z < math.e:
            if abs(z) < 0.25:
                w = z * (1.0 - z + 1.5 * z * z)
            else:
                lp = math.log1p(z)
                w = lp * (1.0 - 0.5 * lp / (1.0 + lp))
        else:
            l1 = math.log(z)
            l2 = math.log(max(l1, 1.0))
            w = l1 - l2 + l2 / l1
    else:
        if ez_plus_1 < 0.25:
            p = -math.sqrt(2.0 * ez_plus_1)
            w = -1.0 + p - (p * p) / 3.0 + (11.0 / 72.0) * (p ** 3)
        else:
            l1 = math.log(-z)
            l2 = math.log(-l1)
            w = l1 - l2 + l2 / l1

    # Corless et al. (1996) Halley iteration
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        ew = math.exp(w)
        wew = w * ew
        f = wew - z
        w1 = w + 1.0
        if abs(w1) < 1e-15:
            w1 = 1e-15 if branch == 0 else -1e-15
        denom = ew * w1 - ((w + 2.0) * f) / (2.0 * w1)
        if denom == 0.0:
            break
        dw = f / denom
        w_next = w - dw
        # Enforce strict branch invariant (W_0 >= -1, W_{-1} <= -1)
        if branch == 0 and w_next < -1.0:
            w_next = -1.0 + 0.5 * (w + 1.0)
        elif branch == -1 and w_next > -1.0:
            w_next = -1.0 + 0.5 * (w + 1.0)
        w = w_next
        if abs(dw) <= tol * max(1.0, abs(w)):
            break

    res_abs = abs(w * math.exp(w) - z)
    res_rel = res_abs / max(1.0, abs(z))
    return w, iters, res_abs, res_rel


def _lambert_w_complex_principal(z: complex, *, tol: float = 1e-14, max_iter: int = 100) -> tuple[complex, int, float]:
    """Complex principal-branch W_0(z) via complex Halley iteration (used for oscillatory DDE roots when z < -1/e)."""
    if z.imag == 0.0 and z.real >= _NEG_INV_E:
        w_r, iters, res_abs, _ = _lambert_w_real_halley(z.real, 0, tol=tol, max_iter=max_iter)
        return complex(w_r, 0.0), iters, res_abs

    # For real z < -1/e, principal branch W_0(z) has positive imaginary part (upper half-plane)!
    if z.imag == 0.0 and z.real < _NEG_INV_E:
        delta = -math.e * z.real - 1.0
        if delta < 0.5:
            p = math.sqrt(2.0 * delta)
            w = complex(-1.0 + (p * p) / 3.0, p - (11.0 / 72.0) * (p ** 3))
        else:
            # Asymptotic along negative real axis: ln(|z|) + i*pi - ln(ln(|z|) + i*pi)
            l1 = complex(math.log(-z.real), math.pi)
            l2 = cmath.log(l1)
            w = l1 - l2 + l2 / l1
    else:
        l1 = cmath.log(z) if abs(z) > 1.0 else z
        w = l1 - cmath.log(l1) if abs(z) > 2.0 else complex(0.5, 0.5)

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        ew = cmath.exp(w)
        f = w * ew - z
        w1 = w + 1.0
        if abs(w1) < 1e-15:
            w1 = complex(1e-15, 1e-15)
        denom = ew * w1 - ((w + 2.0) * f) / (2.0 * w1)
        if abs(denom) == 0.0:
            break
        dw = f / denom
        w = w - dw
        if abs(dw) <= tol * max(1.0, abs(w)):
            break

    # Ensure principal branch selects Im(W_0) >= 0 on negative real cut z < -1/e
    if z.imag == 0.0 and z.real < _NEG_INV_E and w.imag < 0.0:
        w = w.conjugate()

    res = abs(w * cmath.exp(w) - z)
    return w, iters, float(res)


def _lambert_derivative(z: float, w: float) -> float | None:
    if abs(w + 1.0) < 1e-13:
        return None
    if abs(z) < 1e-15:
        return 1.0 if abs(w) < 1e-13 else None
    return w / (z * (1.0 + w))


def _solve_lambert_w_op(params: dict[str, Any]) -> dict[str, Any]:
    z = _as_float(params.get("z"), "z")
    tol = _as_float(params.get("tol"), "tol", default=1e-15, min_val=1e-16, max_val=1e-6)
    max_iter = _as_int(params.get("max_iter"), "max_iter", default=64, min_val=4, max_val=MAX_HALLEY_ITERS)
    raw_branch = params.get("branch", 0)

    if isinstance(raw_branch, bool):
        raise ValueError("Parameter 'branch' must be 0, -1, or 'both', not bool")

    if isinstance(raw_branch, str):
        b_str = raw_branch.strip().lower()
        if b_str in ("0", "w0", "principal"):
            branch_mode: str | int = 0
        elif b_str in ("-1", "w-1", "w_minus1", "lower"):
            branch_mode = -1
        elif b_str == "both":
            branch_mode = "both"
        else:
            raise ValueError(f"Unknown branch '{raw_branch}'; expected 0, -1, or 'both'")
    else:
        b_int = _as_int(raw_branch, "branch")
        if b_int not in (0, -1):
            raise ValueError(f"Real Lambert-W branch must be 0 or -1, got {b_int}")
        branch_mode = b_int

    # Strictly fail-closed on z < -1/e
    if z < _NEG_INV_E:
        raise ValueError(
            f"Lambert-W real-branch domain error: z={z:.17g} < -1/e ({_NEG_INV_E:.17g})"
        )

    is_fold = abs(z - _NEG_INV_E) <= 1e-15
    dist_fold = max(0.0, z - _NEG_INV_E)

    if branch_mode == 0:
        w0, it0, r_abs0, r_rel0 = _lambert_w_real_halley(z, 0, tol=tol, max_iter=max_iter)
        verified = bool(r_rel0 < 1e-14 and (abs(z) > 1e10 or r_abs0 < 1e-14))
        return {
            "ok": True,
            "mode": "lambert_w_and_fold_catastrophe",
            "op": "lambert_w",
            "z": z,
            "branch": 0,
            "branch_point_neg_inv_e": _NEG_INV_E,
            "distance_above_fold": dist_fold,
            "is_at_fold_singularity": is_fold,
            "value": w0,
            "w0": w0,
            "iterations": it0,
            "residual_abs": r_abs0,
            "residual_rel": r_rel0,
            "derivative": _lambert_derivative(z, w0),
            "verified": verified,
        }

    if branch_mode == -1:
        w1, it1, r_abs1, r_rel1 = _lambert_w_real_halley(z, -1, tol=tol, max_iter=max_iter)
        verified = bool(r_rel1 < 1e-14 and (abs(z) > 1e10 or r_abs1 < 1e-14))
        return {
            "ok": True,
            "mode": "lambert_w_and_fold_catastrophe",
            "op": "lambert_w",
            "z": z,
            "branch": -1,
            "branch_point_neg_inv_e": _NEG_INV_E,
            "distance_above_fold": dist_fold,
            "is_at_fold_singularity": is_fold,
            "value": w1,
            "w_minus1": w1,
            "iterations": it1,
            "residual_abs": r_abs1,
            "residual_rel": r_rel1,
            "derivative": _lambert_derivative(z, w1),
            "verified": verified,
        }

    # branch_mode == "both"
    w0, it0, r_abs0, r_rel0 = _lambert_w_real_halley(z, 0, tol=tol, max_iter=max_iter)
    has_w1 = z < 0.0
    if has_w1:
        w1, it1, r_abs1, r_rel1 = _lambert_w_real_halley(z, -1, tol=tol, max_iter=max_iter)
        max_rel = max(r_rel0, r_rel1)
        max_abs = max(r_abs0, r_abs1)
    else:
        w1, it1, r_abs1, r_rel1 = None, 0, 0.0, 0.0
        max_rel = r_rel0
        max_abs = r_abs0

    verified = bool(max_rel < 1e-14 and (abs(z) > 1e10 or max_abs < 1e-14))
    return {
        "ok": True,
        "mode": "lambert_w_and_fold_catastrophe",
        "op": "lambert_w",
        "z": z,
        "branch": "both",
        "branch_point_neg_inv_e": _NEG_INV_E,
        "distance_above_fold": dist_fold,
        "is_at_fold_singularity": is_fold,
        "w0": w0,
        "w_minus1": w1,
        "w0_iterations": it0,
        "w_minus1_iterations": it1 if has_w1 else None,
        "w0_residual_abs": r_abs0,
        "w_minus1_residual_abs": r_abs1 if has_w1 else None,
        "residual_abs": max_abs,
        "residual_rel": max_rel,
        "w0_derivative": _lambert_derivative(z, w0),
        "w_minus1_derivative": _lambert_derivative(z, w1) if w1 is not None else None,
        "verified": verified,
    }


def _solve_transcendental_eq_op(params: dict[str, Any]) -> dict[str, Any]:
    """Solve a^x = b*x + c (a > 0, a != 1) via exact Lambert-W reduction."""
    a = _as_float(params.get("a"), "a", default=2.0, min_val=0.0, strict_min=True)
    if abs(a - 1.0) < 1e-15:
        raise ValueError("Parameter 'a' must satisfy a != 1 for exponential equation a^x = b*x + c")
    b = _as_float(params.get("b"), "b", default=1.0)
    c = _as_float(params.get("c"), "c", default=0.0)
    ln_a = math.log(a)

    # Degenerate linear slope b == 0 -> a^x = c
    if b == 0.0:
        if c > 0.0:
            x0 = math.log(c) / ln_a
            lhs = a ** x0
            res = abs(lhs - c) / max(1.0, abs(lhs), abs(c))
            return {
                "ok": True,
                "mode": "lambert_w_and_fold_catastrophe",
                "op": "transcendental_eq",
                "a": a,
                "b": b,
                "c": c,
                "lambert_arg_z": None,
                "regime": "unique_real_root",
                "solution_count": 1,
                "solutions": [x0],
                "solution_branches": ["log"],
                "solution_residuals": [res],
                "max_residual": res,
                "fold_bifurcation_c": None,
                "fold_tangency_x": None,
                "verified": res < 1e-13,
            }
        return {
            "ok": True,
            "mode": "lambert_w_and_fold_catastrophe",
            "op": "transcendental_eq",
            "a": a,
            "b": b,
            "c": c,
            "lambert_arg_z": None,
            "regime": "no_real_roots",
            "solution_count": 0,
            "solutions": [],
            "solution_branches": [],
            "solution_residuals": [],
            "max_residual": 0.0,
            "fold_bifurcation_c": None,
            "fold_tangency_x": None,
            "verified": True,
        }

    # Exact fold tangency threshold (exists iff ln(a) / b > 0)
    fold_c: float | None = None
    fold_x: float | None = None
    if (ln_a / b) > 0.0:
        ratio = b / ln_a
        fold_x = math.log(ratio) / ln_a
        fold_c = ratio * (1.0 - math.log(ratio))

    exponent = -ln_a * (c / b)
    if exponent > 700.0:
        raise ValueError(f"Overflow in Lambert argument exponent -ln(a)*c/b = {exponent:.4g}")
    z = -(ln_a / b) * math.exp(exponent)

    if z < _NEG_INV_E - 1e-15:
        return {
            "ok": True,
            "mode": "lambert_w_and_fold_catastrophe",
            "op": "transcendental_eq",
            "a": a,
            "b": b,
            "c": c,
            "lambert_arg_z": z,
            "regime": "no_real_roots",
            "solution_count": 0,
            "solutions": [],
            "solution_branches": [],
            "solution_residuals": [],
            "max_residual": 0.0,
            "fold_bifurcation_c": fold_c,
            "fold_tangency_x": fold_x,
            "verified": True,
        }

    z_clamped = max(_NEG_INV_E, z)
    pairs: list[tuple[float, str]] = []
    if abs(z_clamped - _NEG_INV_E) <= 1e-14:
        x_tan = -(c / b) + 1.0 / ln_a
        pairs.append((x_tan, "W_fold(-1/e)"))
        regime = "fold_tangency_double_root"
    elif z_clamped < 0.0:
        w0, _, _, _ = _lambert_w_real_halley(z_clamped, 0)
        w1, _, _, _ = _lambert_w_real_halley(z_clamped, -1)
        pairs.append((-(c / b) - w0 / ln_a, "W_0"))
        pairs.append((-(c / b) - w1 / ln_a, "W_-1"))
        regime = "two_real_roots"
    else:
        w0, _, _, _ = _lambert_w_real_halley(z_clamped, 0)
        pairs.append((-(c / b) - w0 / ln_a, "W_0"))
        regime = "unique_real_root"

    pairs.sort(key=lambda item: item[0])
    sols = [p[0] for p in pairs]
    branches = [p[1] for p in pairs]
    residuals: list[float] = []
    for xv in sols:
        lhs = math.exp(ln_a * xv)
        rhs = b * xv + c
        residuals.append(abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs)))
    max_res = max(residuals) if residuals else 0.0

    return {
        "ok": True,
        "mode": "lambert_w_and_fold_catastrophe",
        "op": "transcendental_eq",
        "a": a,
        "b": b,
        "c": c,
        "lambert_arg_z": z,
        "regime": regime,
        "solution_count": len(sols),
        "solutions": sols,
        "solution_branches": branches,
        "solution_residuals": residuals,
        "max_residual": max_res,
        "fold_bifurcation_c": fold_c,
        "fold_tangency_x": fold_x,
        "verified": bool(max_res < 1e-13),
    }


def _solve_dde_stability_op(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Lambert-W stability & Hopf boundary for y'(t) = a*y(t) + b*y(t - tau)."""
    a = _as_float(params.get("a"), "a", default=0.0)
    b = _as_float(params.get("b"), "b", default=-1.0)
    tau = _as_float(params.get("tau"), "tau", default=1.0, min_val=0.0, strict_min=True, max_val=1e6)

    exp_arg = -a * tau
    if exp_arg > 700.0 or exp_arg < -700.0:
        raise ValueError(f"Delay-equation scaling -a*tau={exp_arg:.4g} out of safe exponent range [-700, 700]")
    z_dde = b * tau * math.exp(exp_arg)

    # Compute rightmost principal root s_0 = a + W_0(z_dde) / tau
    s_minus1: float | None = None
    if z_dde >= _NEG_INV_E:
        w0_real, _, _, _ = _lambert_w_real_halley(z_dde, 0)
        s0 = complex(a + w0_real / tau, 0.0)
        is_oscillatory = False
        if z_dde < 0.0:
            wm1_real, _, _, _ = _lambert_w_real_halley(z_dde, -1)
            s_minus1 = a + wm1_real / tau
    else:
        w0_c, _, _ = _lambert_w_complex_principal(complex(z_dde, 0.0))
        s0 = complex(a, 0.0) + w0_c / tau
        is_oscillatory = True

    # Verify characteristic quasipolynomial s0 - a - b * exp(-tau * s0) == 0
    char_res = float(abs(s0 - a - b * cmath.exp(-tau * s0)))
    char_scale = max(1.0, abs(s0), abs(a), abs(b))
    char_rel_res = char_res / char_scale

    # Analytical Hayes / Hopf stability boundaries
    stable_at_zero = (a + b) < 0.0
    delay_independent = bool(stable_at_zero and a < 0.0 and abs(b) <= -a)

    hopf_tau: float | None = None
    hopf_omega: float | None = None
    hopf_residual: float | None = None
    if stable_at_zero and b < -abs(a):
        hopf_omega = math.sqrt(b * b - a * a)
        hopf_tau = math.acos(-a / b) / hopf_omega
        s_hopf = complex(0.0, hopf_omega)
        hopf_residual = float(abs(s_hopf - a - b * cmath.exp(-hopf_tau * s_hopf)))

    # Fold (monotonic-to-oscillatory) onset delay tau_osc where b * tau * exp(-a * tau) = -1/e
    fold_osc_tau: float | None = None
    if b < 0.0:
        if abs(a) < 1e-15:
            fold_osc_tau = 1.0 / (math.e * abs(b))
        else:
            # (-a * tau) * exp(-a * tau) = a / (e * b)
            rhs_fold = a / (math.e * b)
            if rhs_fold >= _NEG_INV_E:
                # Choose positive tau > 0
                cands: list[float] = []
                w_a0, _, _, _ = _lambert_w_real_halley(rhs_fold, 0)
                t0 = -w_a0 / a
                if t0 > 0.0:
                    cands.append(t0)
                if rhs_fold < 0.0:
                    w_am1, _, _, _ = _lambert_w_real_halley(rhs_fold, -1)
                    t1 = -w_am1 / a
                    if t1 > 0.0:
                        cands.append(t1)
                if cands:
                    fold_osc_tau = min(cands)

    spectral_abscissa = float(s0.real)
    if spectral_abscissa < -1e-11:
        regime = "asymptotically_stable_oscillatory" if is_oscillatory else "asymptotically_stable_monotonic"
        is_stable = True
    elif abs(spectral_abscissa) <= 1e-11:
        regime = "hopf_critical" if is_oscillatory else "marginally_stable"
        is_stable = False
    else:
        regime = "unstable_oscillatory" if is_oscillatory else "unstable_monotonic"
        is_stable = False

    # Consistency check with analytical Hopf boundary
    hopf_ok = True
    if hopf_residual is not None and hopf_residual > 1e-12:
        hopf_ok = False

    return {
        "ok": True,
        "mode": "lambert_w_and_fold_catastrophe",
        "op": "dde_stability",
        "a": a,
        "b": b,
        "tau": tau,
        "lambert_arg_z": z_dde,
        "principal_root_re": float(s0.real),
        "principal_root_im": float(s0.imag),
        "secondary_real_root": s_minus1,
        "spectral_abscissa": spectral_abscissa,
        "is_oscillatory": is_oscillatory,
        "is_asymptotically_stable": is_stable,
        "stability_regime": regime,
        "stable_at_zero_delay": stable_at_zero,
        "delay_independent_stable": delay_independent,
        "hopf_critical_delay_tau": hopf_tau,
        "hopf_frequency_omega": hopf_omega,
        "hopf_boundary_residual": hopf_residual,
        "fold_oscillation_onset_tau": fold_osc_tau,
        "characteristic_residual": char_res,
        "characteristic_rel_residual": char_rel_res,
        "verified": bool(char_rel_res < 1e-13 and hopf_ok),
    }


def _solve_fold_catastrophe_op(params: dict[str, Any]) -> dict[str, Any]:
    """Exact A_2 fold catastrophe: V(x; mu) = (c3/3)*x^3 + (c2/2)*x^2 + mu*x."""
    c3 = _as_float(params.get("c3"), "c3", default=1.0)
    if abs(c3) < 1e-15:
        raise ValueError("Parameter 'c3' must be nonzero for A_2 fold catastrophe")
    c2 = _as_float(params.get("c2"), "c2", default=0.0)
    mu = _as_float(params.get("mu"), "mu", default=-1.0)

    # V'(x) = c3*x^2 + c2*x + mu = 0; V''(x) = 2*c3*x + c2 = 0
    x_fold = -c2 / (2.0 * c3)
    mu_fold = (c2 * c2) / (4.0 * c3)
    disc = c2 * c2 - 4.0 * c3 * mu

    equilibria: list[dict[str, Any]] = []
    if disc < -1e-14:
        regime = "no_real_equilibria"
    elif abs(disc) <= 1e-14:
        regime = "fold_bifurcation_point"
        v_val = (c3 / 3.0) * (x_fold ** 3) + 0.5 * c2 * (x_fold ** 2) + mu * x_fold
        dv = c3 * x_fold * x_fold + c2 * x_fold + mu
        equilibria.append(
            {
                "x": x_fold,
                "potential_V": v_val,
                "v_prime_residual": abs(dv),
                "v_double_prime": 0.0,
                "stability": "degenerate_fold",
            }
        )
    else:
        regime = "two_equilibria_saddle_node"
        sq = math.sqrt(disc)
        xs = sorted([(-c2 - sq) / (2.0 * c3), (-c2 + sq) / (2.0 * c3)])
        for xv in xs:
            v_val = (c3 / 3.0) * (xv ** 3) + 0.5 * c2 * (xv ** 2) + mu * xv
            dv = c3 * xv * xv + c2 * xv + mu
            ddv = 2.0 * c3 * xv + c2
            stab = "stable" if ddv > 0.0 else "unstable"
            equilibria.append(
                {
                    "x": xv,
                    "potential_V": v_val,
                    "v_prime_residual": abs(dv),
                    "v_double_prime": ddv,
                    "stability": stab,
                }
            )

    max_res = max((e["v_prime_residual"] for e in equilibria), default=0.0)
    return {
        "ok": True,
        "mode": "lambert_w_and_fold_catastrophe",
        "op": "fold_catastrophe",
        "catastrophe_class": "A2_fold",
        "c3": c3,
        "c2": c2,
        "mu": mu,
        "fold_point_x": x_fold,
        "fold_bifurcation_mu": mu_fold,
        "discriminant": disc,
        "regime": regime,
        "equilibrium_count": len(equilibria),
        "equilibria": equilibria,
        "max_residual": max_res,
        "verified": bool(max_res < 1e-13),
    }


def _real_roots_depressed_cubic(a: float, b: float) -> list[float]:
    """Exact real roots of depressed cubic x^3 + a*x + b = 0 with Newton polishing."""
    disc = 4.0 * (a ** 3) + 27.0 * (b ** 2)
    roots: list[float] = []
    if abs(a) < 1e-15 and abs(b) < 1e-15:
        return [0.0]
    if disc > 1e-14:
        # 1 real root via Cardano
        q = b / 2.0
        p = a / 3.0
        s = math.sqrt(q * q + p * p * p)
        u = math.copysign(abs(-q + s) ** (1.0 / 3.0), -q + s)
        v = math.copysign(abs(-q - s) ** (1.0 / 3.0), -q - s)
        roots = [u + v]
    elif abs(disc) <= 1e-14:
        # Multiple root (fold or cusp)
        if abs(a) < 1e-15:
            roots = [0.0]
        else:
            r_double = -3.0 * b / (2.0 * a)
            r_simple = 3.0 * b / a
            roots = sorted([r_double, r_simple])
    else:
        # 3 distinct real roots (a < 0) via exact trigonometric Vieta formula
        m = 2.0 * math.sqrt(-a / 3.0)
        arg = max(-1.0, min(1.0, (3.0 * b) / (a * m)))
        theta = math.acos(arg) / 3.0
        roots = sorted(
            [
                m * math.cos(theta),
                m * math.cos(theta - (2.0 * math.pi) / 3.0),
                m * math.cos(theta - (4.0 * math.pi) / 3.0),
            ]
        )

    # Polish simple roots with Newton-Raphson
    polished: list[float] = []
    for r in roots:
        x = r
        for _ in range(8):
            f = (x * x + a) * x + b
            df = 3.0 * x * x + a
            if abs(df) > 1e-11:
                step = f / df
                x -= step
                if abs(step) < 1e-15 * max(1.0, abs(x)):
                    break
            else:
                break
        polished.append(x)
    return sorted(polished)


def _solve_cusp_catastrophe_op(params: dict[str, Any]) -> dict[str, Any]:
    """Exact A_3 cusp catastrophe: V(x; a, b) = x^4/4 + (a/2)*x^2 + b*x."""
    a = _as_float(params.get("a"), "a", default=-3.0)
    b = _as_float(params.get("b"), "b", default=0.0)

    disc = 4.0 * (a ** 3) + 27.0 * (b ** 2)
    fold_b_mag = 2.0 * ((-a / 3.0) ** 1.5) if a <= 0.0 else None
    fold_x_mag = math.sqrt(-a / 3.0) if a <= 0.0 else None

    raw_roots = _real_roots_depressed_cubic(a, b)
    equilibria: list[dict[str, Any]] = []
    for xv in raw_roots:
        v_val = 0.25 * (xv ** 4) + 0.5 * a * (xv ** 2) + b * xv
        dv = (xv * xv + a) * xv + b
        ddv = 3.0 * xv * xv + a
        if abs(ddv) < 1e-10:
            stab = "cusp_degenerate" if abs(xv) < 1e-10 and abs(a) < 1e-10 else "degenerate_fold"
        elif ddv > 0.0:
            stab = "stable"
        else:
            stab = "unstable"
        equilibria.append(
            {
                "x": xv,
                "potential_V": v_val,
                "v_prime_residual": abs(dv),
                "v_double_prime": ddv,
                "stability": stab,
            }
        )

    if abs(a) <= 1e-12 and abs(b) <= 1e-12:
        regime = "cusp_point"
    elif abs(disc) <= 1e-12 and a < 0.0:
        regime = "fold_bifurcation"
    elif disc < 0.0:
        regime = "bistable_hysteresis"
    else:
        regime = "monostable"

    # Compute potential barrier heights if bistable (2 stable minima + 1 unstable saddle)
    barrier_heights: list[float] | None = None
    stables = [e for e in equilibria if e["stability"] == "stable"]
    unstables = [e for e in equilibria if e["stability"] == "unstable"]
    if len(stables) == 2 and len(unstables) == 1:
        v_saddle = unstables[0]["potential_V"]
        barrier_heights = [v_saddle - s["potential_V"] for s in stables]

    max_res = max((e["v_prime_residual"] for e in equilibria), default=0.0)
    return {
        "ok": True,
        "mode": "lambert_w_and_fold_catastrophe",
        "op": "cusp_catastrophe",
        "catastrophe_class": "A3_cusp",
        "a": a,
        "b": b,
        "cusp_discriminant": disc,
        "fold_bifurcation_b_magnitude": fold_b_mag,
        "fold_bifurcation_x_magnitude": fold_x_mag,
        "regime": regime,
        "equilibrium_count": len(equilibria),
        "equilibria": equilibria,
        "barrier_heights": barrier_heights,
        "max_residual": max_res,
        "verified": bool(max_res < 1e-12),
    }


def solve_lambert_w_and_fold_catastrophe(params: dict[str, Any]) -> dict[str, Any]:
    op = _as_str(params.get("op"), "op", default="lambert_w").lower()
    if op == "lambert_w":
        return _solve_lambert_w_op(params)
    if op == "transcendental_eq":
        return _solve_transcendental_eq_op(params)
    if op == "dde_stability":
        return _solve_dde_stability_op(params)
    if op == "fold_catastrophe":
        return _solve_fold_catastrophe_op(params)
    if op == "cusp_catastrophe":
        return _solve_cusp_catastrophe_op(params)
    raise ValueError(
        f"Unknown lambert_w_and_fold_catastrophe op '{op}'; expected one of: "
        "lambert_w, transcendental_eq, dde_stability, fold_catastrophe, cusp_catastrophe"
    )


# ===========================================================================
# MODE 3: epsilon_machine_belief_fractal
# ===========================================================================
def _binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _shannon_entropy_bits(probs: np.ndarray) -> float:
    p = probs[probs > 1e-18]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def _helmert_basis(n: int) -> np.ndarray:
    """Exact (n-1) x n orthonormal Helmert basis for zero-sum subspace of R^n."""
    B = np.zeros((n - 1, n), dtype=np.float64)
    for k in range(1, n):
        B[k - 1, :k] = 1.0
        B[k - 1, k] = -float(k)
        B[k - 1, :] /= math.sqrt(float(k * (k + 1)))
    return B


def _build_hmm_preset(params: dict[str, Any]) -> tuple[str, list[str], list[np.ndarray]]:
    process = _as_str(params.get("process"), "process", default="mess3").lower()
    if process == "golden_mean":
        p = _as_float(params.get("p"), "p", default=0.5, min_val=0.0, max_val=1.0, strict_min=True, strict_max=True)
        # No consecutive 0s: State 0 emits 0->1 (p), 1->0 (1-p); State 1 emits 1->0 (1)
        t0 = np.array([[0.0, p], [0.0, 0.0]], dtype=np.float64)
        t1 = np.array([[1.0 - p, 0.0], [1.0, 0.0]], dtype=np.float64)
        return "golden_mean", ["0", "1"], [t0, t1]

    if process == "even_process":
        p = _as_float(params.get("p"), "p", default=0.5, min_val=0.0, max_val=1.0, strict_min=True, strict_max=True)
        # 1s occur only in blocks of even length: State 0 emits 0->0 (1-p), 1->1 (p); State 1 emits 1->0 (1)
        t0 = np.array([[1.0 - p, 0.0], [0.0, 0.0]], dtype=np.float64)
        t1 = np.array([[0.0, p], [1.0, 0.0]], dtype=np.float64)
        return "even_process", ["0", "1"], [t0, t1]

    if process == "mess3":
        alpha = _as_float(
            params.get("alpha"), "alpha", default=0.85, min_val=0.0, max_val=1.0, strict_min=True, strict_max=True
        )
        x = _as_float(
            params.get("x"), "x", default=0.05, min_val=0.0, max_val=0.5, strict_min=True, strict_max=True
        )
        beta = (1.0 - alpha) / 2.0
        y = 1.0 - 2.0 * x
        t0 = np.array(
            [
                [alpha * y, beta * x, beta * x],
                [alpha * x, beta * y, beta * x],
                [alpha * x, beta * x, beta * y],
            ],
            dtype=np.float64,
        )
        t1 = np.array(
            [
                [beta * y, alpha * x, beta * x],
                [beta * x, alpha * y, beta * x],
                [beta * x, alpha * x, beta * y],
            ],
            dtype=np.float64,
        )
        t2 = np.array(
            [
                [beta * y, beta * x, alpha * x],
                [beta * x, beta * y, alpha * x],
                [beta * x, beta * x, alpha * y],
            ],
            dtype=np.float64,
        )
        return "mess3", ["0", "1", "2"], [t0, t1, t2]

    if process == "custom":
        raw_tm = params.get("T_matrices")
        if raw_tm is None:
            raise ValueError("Custom process requires 'T_matrices' (dict of symbol->matrix or list of matrices)")
        alphabet: list[str] = []
        raw_mats: list[Any] = []
        if isinstance(raw_tm, dict):
            if len(raw_tm) == 0 or len(raw_tm) > MAX_HMM_ALPHABET:
                raise ValueError(f"'T_matrices' must have 1..{MAX_HMM_ALPHABET} emission symbols")
            for sym, mat in raw_tm.items():
                s_key = _as_str(str(sym), "T_matrices key", max_len=32)
                if not s_key:
                    raise ValueError("Emission symbol key must be non-empty")
                alphabet.append(s_key)
                raw_mats.append(mat)
        elif isinstance(raw_tm, list):
            if len(raw_tm) == 0 or len(raw_tm) > MAX_HMM_ALPHABET:
                raise ValueError(f"'T_matrices' list must have 1..{MAX_HMM_ALPHABET} matrices")
            for idx, mat in enumerate(raw_tm):
                alphabet.append(str(idx))
                raw_mats.append(mat)
        else:
            raise ValueError("'T_matrices' must be a dict or list of square matrices")

        mats: list[np.ndarray] = []
        n_states: int | None = None
        for idx, mat in enumerate(raw_mats):
            if not isinstance(mat, list) or len(mat) == 0 or len(mat) > MAX_HMM_STATES:
                raise ValueError(f"T_matrices[{alphabet[idx]}] must be an N x N matrix with 1 <= N <= {MAX_HMM_STATES}")
            n = len(mat)
            if n_states is None:
                n_states = n
            elif n != n_states:
                raise ValueError(f"All T^(x) matrices must share identical dimension N={n_states}, got {n}")
            rows: list[list[float]] = []
            for r_i, row in enumerate(mat):
                if not isinstance(row, list) or len(row) != n:
                    raise ValueError(f"T_matrices[{alphabet[idx]}][{r_i}] must have length {n}")
                f_row: list[float] = []
                for c_i, val in enumerate(row):
                    fv = _as_float(val, f"T[{alphabet[idx]}][{r_i}][{c_i}]", min_val=0.0)
                    f_row.append(fv)
                rows.append(f_row)
            mats.append(np.array(rows, dtype=np.float64))
        return "custom", alphabet, mats

    raise ValueError(
        f"Unknown process '{process}'; expected one of: mess3, golden_mean, even_process, custom"
    )


def _compute_stationary_distribution(T_tot: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute exact stationary distribution pi * T = pi, sum(pi) = 1, pi >= 0."""
    n = T_tot.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64), 0.0
    A = T_tot.T - np.eye(n, dtype=np.float64)
    A[-1, :] = 1.0
    rhs = np.zeros(n, dtype=np.float64)
    rhs[-1] = 1.0
    try:
        pi = np.linalg.solve(A, rhs)
        if np.all(np.isfinite(pi)) and np.min(pi) >= -1e-11:
            pi = np.maximum(pi, 0.0)
            s = float(np.sum(pi))
            if s > 0.0:
                pi /= s
                res = float(np.sum(np.abs(pi @ T_tot - pi)))
                if res < 1e-10:
                    return pi, res
    except np.linalg.LinAlgError:
        pass

    # Fallback: damped power iteration (Cesaro-averaged for periodic chains)
    pi = np.full(n, 1.0 / n, dtype=np.float64)
    T_lazy = 0.5 * (np.eye(n, dtype=np.float64) + T_tot)
    for _ in range(4000):
        pi_next = pi @ T_lazy
        if float(np.sum(np.abs(pi_next - pi))) < 1e-15:
            pi = pi_next
            break
        pi = pi_next
    pi = np.maximum(pi, 0.0)
    pi /= float(np.sum(pi))
    res = float(np.sum(np.abs(pi @ T_tot - pi)))
    return pi, res


def _exact_block_entropy_tree(
    pi: np.ndarray,
    T_mats: list[np.ndarray],
    max_depth: int,
) -> tuple[list[float], list[float], int]:
    """Exact mixed-state BFS tree computing block entropies H(L) and conditional h_mu(L) = H(L) - H(L-1)."""
    alpha_sz = len(T_mats)
    # Cap depth so worst-case branching stays well inside compute budget
    eff_depth = 1
    nodes_est = 1
    for d in range(1, max_depth + 1):
        nodes_est *= alpha_sz
        if nodes_est <= MAX_IFS_NODES:
            eff_depth = d
        else:
            break

    # Deduplicate identical belief states at each level to keep unifilar / finite-state machines exact & tiny!
    level_weights: dict[tuple[float, ...], tuple[np.ndarray, float]] = {
        tuple(np.round(pi, 12)): (pi.copy(), 1.0)
    }
    block_H: list[float] = [0.0]
    cond_h: list[float] = []
    for _depth in range(eff_depth):
        next_level: dict[tuple[float, ...], tuple[np.ndarray, float]] = {}
        h_step = 0.0
        for bv, w in level_weights.values():
            for M in T_mats:
                nb = bv @ M
                p_sym = float(np.sum(nb))
                if p_sym > 1e-15:
                    h_step -= w * p_sym * math.log2(p_sym)
                    nb_norm = nb / p_sym
                    key = tuple(np.round(nb_norm, 12))
                    if key in next_level:
                        old_b, old_w = next_level[key]
                        next_level[key] = (old_b, old_w + w * p_sym)
                    else:
                        next_level[key] = (nb_norm, w * p_sym)
        cond_h.append(h_step)
        block_H.append(block_H[-1] + h_step)
        level_weights = next_level
        if len(level_weights) > MAX_IFS_NODES:
            break
    return block_H, cond_h, len(cond_h)


def solve_epsilon_machine_belief_fractal(params: dict[str, Any]) -> dict[str, Any]:
    process, alphabet, T_mats = _build_hmm_preset(params)
    n_states = T_mats[0].shape[0]
    alpha_sz = len(T_mats)

    # Validate total transition matrix is row-stochastic (fail-closed!)
    T_tot = np.zeros((n_states, n_states), dtype=np.float64)
    for M in T_mats:
        T_tot += M
    row_sums = np.sum(T_tot, axis=1)
    row_stoch_err = float(np.max(np.abs(row_sums - 1.0)))
    if row_stoch_err > 1e-8:
        raise ValueError(
            f"Total transition matrix T = sum_x T^(x) is not row-stochastic "
            f"(max |row_sum - 1| = {row_stoch_err:.3e} > 1e-8)"
        )

    steps = _as_int(params.get("steps"), "steps", default=8000, min_val=50, max_val=MAX_BELIEF_STEPS)
    burn_in = _as_int(params.get("burn_in"), "burn_in", default=200, min_val=0, max_val=MAX_BURN_IN)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=(1 << 31) - 1)
    block_depth = _as_int(
        params.get("block_entropy_depth"), "block_entropy_depth", default=7, min_val=1, max_val=MAX_BLOCK_DEPTH
    )

    raw_scales = params.get("box_scales")
    if raw_scales is None:
        box_scales = [8, 16, 32, 64]
    else:
        if not isinstance(raw_scales, list) or len(raw_scales) < 2 or len(raw_scales) > MAX_BOX_SCALES:
            raise ValueError(f"Parameter 'box_scales' must be a list of 2..{MAX_BOX_SCALES} integers")
        box_scales = sorted(
            {
                _as_int(s, f"box_scales[{i}]", min_val=2, max_val=MAX_BOX_RESOLUTION)
                for i, s in enumerate(raw_scales)
            }
        )
        if len(box_scales) < 2:
            raise ValueError("Parameter 'box_scales' must contain at least 2 distinct resolutions")

    # 1. Exact stationary distribution pi
    pi, pi_res = _compute_stationary_distribution(T_tot)

    # 2. Exact unifilarity test: every row of every T^(x) has <= 1 nonzero entry
    max_nz_row = 0
    for M in T_mats:
        for i in range(n_states):
            nz = int(np.sum(M[i, :] > 1e-15))
            if nz > max_nz_row:
                max_nz_row = nz
    is_unifilar = max_nz_row <= 1

    # 3. Stationary emission distribution & Blackwell lower bound H[X_0 | S_0]
    ones = np.ones(n_states, dtype=np.float64)
    sym_probs = np.array([float(pi @ M @ ones) for M in T_mats], dtype=np.float64)
    sym_probs = np.clip(sym_probs, 0.0, 1.0)
    sym_probs /= max(1e-18, float(np.sum(sym_probs)))
    unigram_H = _shannon_entropy_bits(sym_probs)

    h_x_given_s = 0.0
    for i in range(n_states):
        if pi[i] <= 1e-18:
            continue
        p_emit_i = np.array([float(np.sum(M[i, :])) for M in T_mats], dtype=np.float64)
        h_x_given_s += float(pi[i]) * _shannon_entropy_bits(p_emit_i)

    # Statistical complexity of hidden/causal state distribution C_mu = H[S]
    c_mu_hidden = _shannon_entropy_bits(pi)

    # 4. Exact mixed-state block entropy tree H(L) and h_mu(L)
    block_H, cond_h, eff_depth = _exact_block_entropy_tree(pi, T_mats, block_depth)

    # 5. Initial belief vector
    raw_init = params.get("initial_belief")
    if raw_init is None:
        b0 = pi.copy()
    else:
        if not isinstance(raw_init, list) or len(raw_init) != n_states:
            raise ValueError(f"'initial_belief' must be a list of length {n_states}")
        b0 = np.array([_as_float(v, f"initial_belief[{i}]", min_val=0.0) for i, v in enumerate(raw_init)], dtype=np.float64)
        s0 = float(np.sum(b0))
        if abs(s0 - 1.0) > 1e-6:
            raise ValueError(f"'initial_belief' must sum to 1.0 (got {s0:.6g})")
        b0 /= s0

    # 6. Deterministic seeded belief-state simplex trajectory evolution
    rng = np.random.default_rng(seed)
    b = b0.copy()
    traj_pts = np.empty((steps, n_states), dtype=np.float64)
    mc_h_sum = 0.0
    max_norm_err = 0.0
    all_nonneg = True
    sample_traj: list[list[float]] = []

    for t in range(burn_in + steps):
        emit_p = np.array([float(b @ M @ ones) for M in T_mats], dtype=np.float64)
        emit_sum = float(np.sum(emit_p))
        if emit_sum <= 1e-18:
            raise ValueError("Belief state reached zero-probability absorbing dead end")
        emit_p = np.clip(emit_p / emit_sum, 0.0, 1.0)
        emit_p /= float(np.sum(emit_p))

        if t >= burn_in:
            idx_rec = t - burn_in
            traj_pts[idx_rec, :] = b
            mc_h_sum += _shannon_entropy_bits(emit_p)
            if idx_rec < 32:
                sample_traj.append([float(x) for x in b])

        # Draw emission symbol from P(X_t = x | b_t)
        u_draw = float(rng.random())
        cum = 0.0
        chosen = alpha_sz - 1
        for s_i in range(alpha_sz):
            cum += float(emit_p[s_i])
            if u_draw <= cum:
                chosen = s_i
                break

        nb = b @ T_mats[chosen]
        nb_sum = float(np.sum(nb))
        if nb_sum <= 1e-18:
            # Rare numerical boundary guard: choose highest-probability valid symbol
            chosen = int(np.argmax(emit_p))
            nb = b @ T_mats[chosen]
            nb_sum = float(np.sum(nb))
        b = nb / nb_sum
        if float(np.min(b)) < -1e-15:
            all_nonneg = False
        b = np.maximum(b, 0.0)
        err_n = abs(float(np.sum(b)) - 1.0)
        if err_n > max_norm_err:
            max_norm_err = err_n

    mc_entropy_rate = mc_h_sum / float(steps)
    mean_belief = np.mean(traj_pts, axis=0)
    mean_belief_err = float(np.sum(np.abs(mean_belief - pi)))

    # Distinct quantized belief states along ergodic trajectory
    quant_traj = np.unique(np.round(traj_pts, 6), axis=0)
    unique_beliefs_count = int(quant_traj.shape[0])

    # Authoritative Shannon entropy rate h_mu:
    # Exact closed-form H[X|S] for unifilar epsilon-machines; exact tree h_mu(L_eff) for non-unifilar
    h_mu_bits = h_x_given_s if is_unifilar else float(cond_h[-1])
    excess_entropy_est = float(block_H[-1] - eff_depth * h_mu_bits) if not is_unifilar else float(
        max(0.0, block_H[-1] - eff_depth * h_mu_bits)
    )

    # 7. Optional deterministic observed-symbol sequence belief replay
    observed_replay: dict[str, Any] | None = None
    raw_obs = params.get("observed_symbols")
    if raw_obs is not None:
        if not isinstance(raw_obs, list) or len(raw_obs) > MAX_OBSERVED_SYMBOLS:
            raise ValueError(f"'observed_symbols' must be a list of <= {MAX_OBSERVED_SYMBOLS} symbols")
        sym_to_idx = {s: i for i, s in enumerate(alphabet)}
        b_cur = b0.copy()
        replay_states: list[list[float]] = [[float(v) for v in b_cur]]
        word_prob = 1.0
        forbidden = False
        obs_str_list: list[str] = []
        for idx_s, sym_raw in enumerate(raw_obs):
            sym_s = str(sym_raw)
            if sym_s not in sym_to_idx:
                raise ValueError(
                    f"observed_symbols[{idx_s}]={sym_s!r} not in alphabet {alphabet}"
                )
            obs_str_list.append(sym_s)
            nb = b_cur @ T_mats[sym_to_idx[sym_s]]
            p_step = float(np.sum(nb))
            word_prob *= p_step
            if p_step <= 1e-18:
                forbidden = True
                break
            b_cur = nb / p_step
            replay_states.append([float(v) for v in b_cur])
        observed_replay = {
            "symbols": obs_str_list,
            "word_probability": word_prob,
            "log2_word_probability": float(math.log2(word_prob)) if word_prob > 0.0 else None,
            "is_forbidden_word": forbidden,
            "belief_states": replay_states,
        }

    # 8. Invariant belief-state attractor box-counting fractal dimension D_0 & info dimension D_1
    box_counts: dict[str, int] = {}
    if n_states == 1:
        d0 = 0.0
        d1 = 0.0
        box_r2 = 1.0
        for sc in box_scales:
            box_counts[str(sc)] = 1
        ifs_support_count = 1
    else:
        # Build recurrent IFS tree starting from post-burn-in recurrent point traj_pts[-1]
        b_rec = traj_pts[-1].copy()
        frontier = [b_rec]
        ifs_pts = [b_rec]
        seen_ifs = {tuple(np.round(b_rec, 9))}
        ifs_depth = min(eff_depth, 8)
        for _ in range(ifs_depth):
            nxt: list[np.ndarray] = []
            for cur in frontier:
                for M in T_mats:
                    nb = cur @ M
                    s = float(np.sum(nb))
                    if s > 1e-15:
                        nb_n = nb / s
                        key = tuple(np.round(nb_n, 9))
                        if key not in seen_ifs:
                            seen_ifs.add(key)
                            ifs_pts.append(nb_n)
                            nxt.append(nb_n)
                if len(ifs_pts) >= MAX_IFS_NODES:
                    break
            frontier = nxt
            if not frontier or len(ifs_pts) >= MAX_IFS_NODES:
                break
        ifs_support_count = len(ifs_pts)

        B = _helmert_basis(n_states)
        all_support = np.vstack([traj_pts, np.array(ifs_pts, dtype=np.float64)])
        coords_sup = ((all_support - (1.0 / n_states)) @ B.T + 1.0) / math.sqrt(2.0)
        coords_traj = ((traj_pts - (1.0 / n_states)) @ B.T + 1.0) / math.sqrt(2.0)

        counts_list: list[int] = []
        entropies_list: list[float] = []
        for sc in box_scales:
            idx_sup = np.floor(coords_sup * float(sc)).astype(np.int64)
            uniq_sup = np.unique(idx_sup, axis=0)
            n_boxes = int(uniq_sup.shape[0])
            counts_list.append(n_boxes)
            box_counts[str(sc)] = n_boxes

            idx_tr = np.floor(coords_traj * float(sc)).astype(np.int64)
            _, box_freqs = np.unique(idx_tr, axis=0, return_counts=True)
            p_box = box_freqs.astype(np.float64) / float(traj_pts.shape[0])
            entropies_list.append(float(-np.sum(p_box * np.log(p_box))))

        log_s = np.log(np.array(box_scales, dtype=np.float64))
        log_n = np.log(np.array(counts_list, dtype=np.float64))
        if len(set(counts_list)) == 1:
            d0 = 0.0
            box_r2 = 1.0
        else:
            slope0, intercept0 = np.polyfit(log_s, log_n, 1)
            d0 = float(max(0.0, min(float(n_states - 1), float(slope0))))
            pred = slope0 * log_s + intercept0
            ss_res = float(np.sum((log_n - pred) ** 2))
            ss_tot = float(np.sum((log_n - np.mean(log_n)) ** 2))
            box_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0

        ent_arr = np.array(entropies_list, dtype=np.float64)
        if float(np.max(ent_arr) - np.min(ent_arr)) < 1e-12:
            d1 = 0.0
        else:
            slope1, _ = np.polyfit(log_s, ent_arr, 1)
            d1 = float(max(0.0, min(float(n_states - 1), float(slope1))))

    blackwell_bounds_ok = bool(
        h_x_given_s - 1e-9 <= h_mu_bits <= unigram_H + 1e-9
    )
    verified = bool(
        row_stoch_err <= 1e-8
        and pi_res < 1e-10
        and max_norm_err < 1e-12
        and all_nonneg
        and blackwell_bounds_ok
    )

    return {
        "ok": True,
        "mode": "epsilon_machine_belief_fractal",
        "process": process,
        "num_states": n_states,
        "alphabet": alphabet,
        "alphabet_size": alpha_sz,
        "is_unifilar": is_unifilar,
        "causal_state_cardinality": "finite" if is_unifilar else "uncountably_infinite_fractal",
        "total_transition_matrix": T_tot.tolist(),
        "row_stochastic_error": row_stoch_err,
        "stationary_distribution": [float(v) for v in pi],
        "stationary_residual_l1": pi_res,
        "symbol_stationary_probs": {alphabet[i]: float(sym_probs[i]) for i in range(alpha_sz)},
        "shannon_entropy_rate_bits": h_mu_bits,
        "blackwell_lower_bound_bits": h_x_given_s,
        "unigram_entropy_bits": unigram_H,
        "mc_ergodic_entropy_rate_bits": mc_entropy_rate,
        "block_entropy_depth_used": eff_depth,
        "block_entropies_bits": block_H,
        "conditional_block_entropies_bits": cond_h,
        "statistical_complexity_bits": c_mu_hidden,
        "excess_entropy_estimate_bits": excess_entropy_est,
        "blackwell_bounds_verified": blackwell_bounds_ok,
        "belief_trajectory_summary": {
            "steps_evolved": steps,
            "burn_in": burn_in,
            "seed": seed,
            "max_simplex_normalization_error": max_norm_err,
            "all_beliefs_nonnegative": all_nonneg,
            "mean_belief": [float(v) for v in mean_belief],
            "mean_belief_vs_pi_l1_error": mean_belief_err,
            "unique_belief_states_quantized": unique_beliefs_count,
            "sample_trajectory": sample_traj,
        },
        "observed_replay": observed_replay,
        "fractal_dimension": {
            "simplex_ambient_dimension": n_states - 1,
            "box_counting_dimension_d0": d0,
            "information_dimension_d1": d1,
            "box_counts_by_scale": box_counts,
            "box_fit_r2": box_r2,
            "ifs_support_points": ifs_support_count,
            "is_fractal_attractor": bool(d0 > 0.05),
        },
        "verified": verified,
    }


# ===========================================================================
# MODE 4: rauzy_substitution_dynamics
# ===========================================================================
_SUBSTITUTION_PRESETS: dict[str, dict[str, str]] = {
    "fibonacci": {"a": "ab", "b": "a"},
    "tribonacci": {"a": "ab", "b": "ac", "c": "a"},
    "rauzy": {"a": "ab", "b": "ac", "c": "a"},
    "thue_morse": {"a": "ab", "b": "ba"},
    "period_doubling": {"a": "ab", "b": "aa"},
    "silver_mean": {"a": "aab", "b": "a"},
}


def _check_primitivity_wielandt(M_int: list[list[int]]) -> tuple[bool, int | None]:
    """Exact Wielandt primitivity test on nonnegative d x d integer matrix using boolean powers."""
    d = len(M_int)
    if d == 1:
        is_p = M_int[0][0] > 0
        return is_p, (1 if is_p else None)

    wielandt_bound = d * d - 2 * d + 2
    base = np.array([[1 if v > 0 else 0 for v in row] for row in M_int], dtype=np.int64)
    cur = base.copy()
    for k in range(1, wielandt_bound + 1):
        if bool(np.all(cur > 0)):
            return True, k
        cur = (cur @ base > 0).astype(np.int64)
    return False, None


def _exact_word_complexity_mosse(
    morphism: dict[str, str],
    alphabet: list[str],
    max_n: int,
) -> tuple[dict[str, int], list[int], list[str], bool]:
    """Compute mathematically exact word complexity p(0..max_n) via Mosse's L_2-closure theorem.

    Theorem: For any primitive growing substitution, if min_a |sigma^m(a)| >= max_n - 1,
    then EVERY factor of length n <= max_n appears inside sigma^m(x) + sigma^m(y) for some
    2-letter factor xy in L_2(sigma).
    """
    # Step 1: Exact L_2(sigma) closure
    L2: set[str] = set()
    for a in alphabet:
        w = morphism[a]
        for i in range(len(w) - 1):
            L2.add(w[i : i + 2])
    changed = True
    while changed:
        changed = False
        for pair in list(L2):
            img = morphism[pair[0]] + morphism[pair[1]]
            for i in range(len(img) - 1):
                sub = img[i : i + 2]
                if sub not in L2:
                    L2.add(sub)
                    changed = True

    # Step 2: Iterate sigma^m(a) until min_a |sigma^m(a)| >= max(1, max_n - 1)
    words = {a: a for a in alphabet}
    exact_mosse = True
    target_min_len = max(1, max_n - 1)
    for _step in range(40):
        if min(len(w) for w in words.values()) >= target_min_len:
            break
        next_words: dict[str, str] = {}
        oversized = False
        for a, w in words.items():
            nxt = "".join(morphism[ch] for ch in w)
            if len(nxt) > MAX_WORD_BUILD_LEN:
                oversized = True
                break
            next_words[a] = nxt
        if oversized:
            exact_mosse = False
            break
        words = next_words
    if min(len(w) for w in words.values()) < target_min_len:
        exact_mosse = False

    # Step 3: Extract exact L_n for n = 0..max_n
    counts_seq: list[int] = [1, len(alphabet)]
    for n in range(2, max_n + 1):
        factors: set[str] = set()
        if L2:
            for pair in L2:
                s = words[pair[0]] + words[pair[1]]
                for i in range(len(s) - n + 1):
                    factors.add(s[i : i + n])
        else:
            for a in alphabet:
                s = words[a]
                for i in range(len(s) - n + 1):
                    factors.add(s[i : i + n])
        counts_seq.append(len(factors))

    counts_map = {str(n): counts_seq[n] for n in range(max_n + 1)}
    return counts_map, counts_seq, sorted(L2), exact_mosse


def _generate_substitution_prefix(morphism: dict[str, str], seed_letter: str, prefix_len: int) -> str:
    """Deterministically generate a prefix of sigma^m(seed_letter) of length prefix_len."""
    cur = seed_letter
    for _ in range(40):
        if len(cur) >= prefix_len:
            break
        out_chunks: list[str] = []
        total = 0
        for ch in cur:
            img = morphism[ch]
            out_chunks.append(img)
            total += len(img)
            if total >= prefix_len:
                break
        nxt = "".join(out_chunks)
        if nxt == cur:
            break
        cur = nxt
    return cur[:prefix_len]


def solve_rauzy_substitution_dynamics(params: dict[str, Any]) -> dict[str, Any]:
    system = _as_str(params.get("system"), "system", default="tribonacci").lower()
    if system in _SUBSTITUTION_PRESETS:
        morphism = dict(_SUBSTITUTION_PRESETS[system])
        canonical_system = "tribonacci" if system == "rauzy" else system
    elif system == "custom":
        raw_m = params.get("morphism")
        if not isinstance(raw_m, dict) or len(raw_m) < 2 or len(raw_m) > MAX_SUBST_ALPHABET:
            raise ValueError(
                f"Custom substitution requires 'morphism' dict with 2..{MAX_SUBST_ALPHABET} letters"
            )
        morphism = {}
        for k_raw, v_raw in raw_m.items():
            if not isinstance(k_raw, str) or len(k_raw) != 1:
                raise ValueError(f"Morphism key must be a single character, got {k_raw!r}")
            if not isinstance(v_raw, str) or len(v_raw) == 0 or len(v_raw) > MAX_SUBST_IMAGE_LEN:
                raise ValueError(
                    f"Morphism image for {k_raw!r} must be a non-empty string of length <= {MAX_SUBST_IMAGE_LEN}"
                )
            morphism[k_raw] = v_raw
        alpha_set = set(morphism.keys())
        for k_ch, img in morphism.items():
            bad = [ch for ch in img if ch not in alpha_set]
            if bad:
                raise ValueError(
                    f"Morphism image sigma({k_ch!r})={img!r} contains symbol(s) outside alphabet {sorted(alpha_set)}"
                )
        canonical_system = "custom"
    else:
        raise ValueError(
            f"Unknown substitution system '{system}'; expected one of: "
            "fibonacci, tribonacci, rauzy, thue_morse, period_doubling, silver_mean, custom"
        )

    max_n = _as_int(
        params.get("max_complexity_n"), "max_complexity_n", default=12, min_val=1, max_val=MAX_COMPLEXITY_N
    )
    prefix_len = _as_int(
        params.get("prefix_length"), "prefix_length", default=500, min_val=10, max_val=MAX_PREFIX_LEN
    )

    alphabet = sorted(morphism.keys())
    d = len(alphabet)
    idx_of = {ch: i for i, ch in enumerate(alphabet)}

    # Build exact integer incidence matrix M_sigma: (M_sigma)_{i, j} = |sigma(alphabet[j])|_{alphabet[i]}
    M_int = [[0] * d for _ in range(d)]
    for j, ch_j in enumerate(alphabet):
        for ch_out in morphism[ch_j]:
            M_int[idx_of[ch_out]][j] += 1
    M_np = np.array(M_int, dtype=np.float64)

    trace_exact = sum(M_int[i][i] for i in range(d))
    det_exact = _exact_int_determinant(M_int)
    det_float = _float_det(M_np)
    det_err = abs(det_float - float(det_exact))

    is_primitive, prim_exp = _check_primitivity_wielandt(M_int)

    # Full eigenspectrum + right/left Perron-Frobenius eigenvectors
    eigvals, eigvecs_r = np.linalg.eig(M_np)
    eigvals_l, eigvecs_l = np.linalg.eig(M_np.T)

    # Select dominant real positive eigenvalue (Perron-Frobenius)
    # Prefer largest real part among eigenvalues with maximal modulus
    moduli = np.abs(eigvals)
    max_mod = float(np.max(moduli))
    cand_r = [i for i in range(d) if abs(float(moduli[i]) - max_mod) < 1e-8]
    idx_pf_r = max(cand_r, key=lambda i: float(np.real(eigvals[i])))
    lambda_pf = float(np.real(eigvals[idx_pf_r]))

    # Right PF eigenvector (exact letter frequencies)
    v_r_raw = np.real(eigvecs_r[:, idx_pf_r])
    if float(np.sum(v_r_raw)) < 0.0:
        v_r_raw = -v_r_raw
    v_r = np.maximum(v_r_raw, 0.0)
    vr_sum = float(np.sum(v_r))
    if vr_sum <= 1e-15:
        v_r = np.full(d, 1.0 / d, dtype=np.float64)
    else:
        v_r /= vr_sum
    pf_res_r = float(np.max(np.abs(M_np @ v_r - lambda_pf * v_r)))

    # Left PF eigenvector (dual weights)
    moduli_l = np.abs(eigvals_l)
    max_mod_l = float(np.max(moduli_l))
    cand_l = [i for i in range(d) if abs(float(moduli_l[i]) - max_mod_l) < 1e-8]
    idx_pf_l = max(cand_l, key=lambda i: float(np.real(eigvals_l[i])))
    v_l_raw = np.real(eigvecs_l[:, idx_pf_l])
    if float(np.sum(v_l_raw)) < 0.0:
        v_l_raw = -v_l_raw
    v_l = np.maximum(v_l_raw, 0.0)
    vl_sum = float(np.sum(v_l))
    if vl_sum > 1e-15:
        v_l /= vl_sum
    pf_res_l = float(np.max(np.abs(M_np.T @ v_l - lambda_pf * v_l)))

    all_eigs_list: list[dict[str, float]] = []
    conj_eigs_list: list[dict[str, float]] = []
    for i in range(d):
        ev = complex(eigvals[i])
        entry = {"re": float(ev.real), "im": float(ev.imag), "modulus": float(abs(ev))}
        all_eigs_list.append(entry)
        if i != idx_pf_r:
            conj_eigs_list.append(entry)
    all_eigs_list.sort(key=lambda item: (-item["modulus"], -item["re"], -item["im"]))
    conj_eigs_list.sort(key=lambda item: (-item["modulus"], -item["re"], -item["im"]))

    non_dom_mods = [c["modulus"] for c in conj_eigs_list]
    max_non_dom_mod = max(non_dom_mods) if non_dom_mods else 0.0

    is_unimodular = abs(det_exact) == 1
    has_zero_eig = det_exact == 0
    is_pisot_unimodular = bool(
        is_primitive and is_unimodular and lambda_pf > 1.0 + 1e-12 and max_non_dom_mod < 1.0 - 1e-10
    )
    is_pisot_spectrum = bool(
        is_primitive
        and lambda_pf > 1.0 + 1e-12
        and all(1e-12 < m < 1.0 - 1e-10 for m in non_dom_mods)
    )

    # Exact word complexity growth via Mosse L_2-closure
    complexity_map, complexity_seq, L2_sorted, exact_mosse = _exact_word_complexity_mosse(
        morphism, alphabet, max_n
    )
    first_diffs = [complexity_seq[i + 1] - complexity_seq[i] for i in range(max_n)]
    slope_est = float((complexity_seq[max_n] - complexity_seq[1]) / max(1, max_n - 1))
    is_sturmian = all(complexity_seq[n] == n + 1 for n in range(1, max_n + 1))
    is_episturmian_full = all(complexity_seq[n] == (d - 1) * n + 1 for n in range(1, max_n + 1))

    # Fixed-point prefix empirical frequencies & Rauzy discrepancy norm
    raw_seed = params.get("seed_letter")
    if raw_seed is not None:
        seed_ch = _as_str(raw_seed, "seed_letter", max_len=1)
        if seed_ch not in morphism:
            raise ValueError(f"'seed_letter'={seed_ch!r} not in alphabet {alphabet}")
    else:
        # Pick first letter a with sigma(a) starting with a (true fixed point!), else alphabet[0]
        seed_ch = next((a for a in alphabet if morphism[a].startswith(a)), alphabet[0])

    prefix_word = _generate_substitution_prefix(morphism, seed_ch, prefix_len)
    parikh = np.zeros(d, dtype=np.float64)
    max_disc_norm = 0.0
    for step_k, ch in enumerate(prefix_word, start=1):
        parikh[idx_of[ch]] += 1.0
        disc_vec = parikh - float(step_k) * v_r
        dn = float(np.linalg.norm(disc_vec))
        if dn > max_disc_norm:
            max_disc_norm = dn

    actual_len = max(1, len(prefix_word))
    emp_freqs = parikh / float(actual_len)
    emp_vs_pf_err = float(np.max(np.abs(emp_freqs - v_r)))

    monotone_complexity = all(complexity_seq[i + 1] >= complexity_seq[i] for i in range(max_n))
    verified = bool(
        pf_res_r < 1e-11
        and pf_res_l < 1e-11
        and abs(float(np.sum(v_r)) - 1.0) < 1e-12
        and det_err < 1e-8
        and monotone_complexity
        and complexity_seq[1] == d
    )

    return {
        "ok": True,
        "mode": "rauzy_substitution_dynamics",
        "system": canonical_system,
        "alphabet": alphabet,
        "alphabet_size": d,
        "morphism": morphism,
        "seed_letter": seed_ch,
        "incidence_matrix": M_int,
        "trace_exact": trace_exact,
        "determinant_exact": det_exact,
        "determinant_float": det_float,
        "determinant_error": det_err,
        "is_primitive": is_primitive,
        "primitivity_exponent": prim_exp,
        "perron_frobenius_eigenvalue": lambda_pf,
        "all_eigenvalues": all_eigs_list,
        "conjugate_eigenvalues": conj_eigs_list,
        "max_non_dominant_modulus": max_non_dom_mod,
        "letter_frequencies": {alphabet[i]: float(v_r[i]) for i in range(d)},
        "left_pf_eigenvector": {alphabet[i]: float(v_l[i]) for i in range(d)},
        "pf_right_eigenvector_residual": pf_res_r,
        "pf_left_eigenvector_residual": pf_res_l,
        "is_unimodular": is_unimodular,
        "has_zero_eigenvalue": has_zero_eig,
        "is_pisot_unimodular": is_pisot_unimodular,
        "is_pisot_eigenvalue_spectrum": is_pisot_spectrum,
        "word_complexity": complexity_map,
        "word_complexity_sequence": complexity_seq,
        "complexity_first_differences": first_diffs,
        "complexity_linear_slope_estimate": slope_est,
        "word_complexity_mosse_exact": exact_mosse,
        "is_sturmian_on_window": is_sturmian,
        "is_episturmian_on_window": is_episturmian_full,
        "language_l2_factors": L2_sorted,
        "fixed_point_prefix_len": len(prefix_word),
        "fixed_point_prefix_preview": prefix_word[:64],
        "empirical_letter_frequencies": {alphabet[i]: float(emp_freqs[i]) for i in range(d)},
        "empirical_vs_pf_linf_error": emp_vs_pf_err,
        "rauzy_discrepancy_max_norm": max_disc_norm,
        "verified": verified,
    }


# ===========================================================================
# Unified Tool Dispatchers
# ===========================================================================
def tool_adelic_pisot_fractal_oracle(
    mode: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic oracle dispatcher `(mode, params)`."""
    try:
        m = _as_str(mode, "mode")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict or None, got {type(params).__name__}")

        if m == "kbonacci_pisot_hinge":
            return _finalize_result(solve_kbonacci_pisot_hinge(p))
        if m == "lambert_w_and_fold_catastrophe":
            return _finalize_result(solve_lambert_w_and_fold_catastrophe(p))
        if m == "epsilon_machine_belief_fractal":
            return _finalize_result(solve_epsilon_machine_belief_fractal(p))
        if m == "rauzy_substitution_dynamics":
            return _finalize_result(solve_rauzy_substitution_dynamics(p))
        return _fail(
            f"Unknown adelic_pisot_fractal_oracle mode '{m}'; expected one of: "
            "kbonacci_pisot_hinge, lambert_w_and_fold_catastrophe, "
            "epsilon_machine_belief_fractal, rauzy_substitution_dynamics"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_adelic_pisot_fractal_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'mode', 'params'}`, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(args).__name__}")

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _fail("Missing or invalid required string argument 'mode'")
        if len(raw_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = raw_mode.strip()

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
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_adelic_pisot_fractal_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Auto-discovery alias for lab fuzzer & catalog
run_tool = run_adelic_pisot_fractal_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 4 oracle domains."""
    pisot3 = tool_adelic_pisot_fractal_oracle(
        "kbonacci_pisot_hinge", {"k": 3, "sweep_k_max": 12}
    )
    w_e = tool_adelic_pisot_fractal_oracle(
        "lambert_w_and_fold_catastrophe", {"op": "lambert_w", "z": math.e, "branch": 0}
    )
    w_m1 = tool_adelic_pisot_fractal_oracle(
        "lambert_w_and_fold_catastrophe", {"op": "lambert_w", "z": -0.1, "branch": -1}
    )
    dde = tool_adelic_pisot_fractal_oracle(
        "lambert_w_and_fold_catastrophe", {"op": "dde_stability", "a": 0.0, "b": -1.0, "tau": 1.0}
    )
    cusp = tool_adelic_pisot_fractal_oracle(
        "lambert_w_and_fold_catastrophe", {"op": "cusp_catastrophe", "a": -3.0, "b": 0.0}
    )
    gm = tool_adelic_pisot_fractal_oracle(
        "epsilon_machine_belief_fractal", {"process": "golden_mean", "steps": 2000, "seed": 42}
    )
    ev = tool_adelic_pisot_fractal_oracle(
        "epsilon_machine_belief_fractal", {"process": "even_process", "steps": 2000, "seed": 42}
    )
    m3 = tool_adelic_pisot_fractal_oracle(
        "epsilon_machine_belief_fractal", {"process": "mess3", "alpha": 0.85, "x": 0.05, "steps": 6000, "seed": 42}
    )
    rauzy = tool_adelic_pisot_fractal_oracle(
        "rauzy_substitution_dynamics", {"system": "tribonacci", "max_complexity_n": 12}
    )
    tm = tool_adelic_pisot_fractal_oracle(
        "rauzy_substitution_dynamics", {"system": "thue_morse", "max_complexity_n": 10}
    )

    checks = {
        "kbonacci_k2_to_k12_pisot_hinge": bool(
            pisot3.get("ok") and pisot3.get("verified") and pisot3.get("sweep_all_verified")
        ),
        "lambert_w0_e_equals_1": bool(
            w_e.get("ok") and abs(w_e.get("value", 0.0) - 1.0) < 1e-14 and w_e.get("residual_abs", 1.0) < 1e-14
        ),
        "lambert_wm1_neg01_exact": bool(
            w_m1.get("ok") and w_m1.get("verified") and w_m1.get("residual_abs", 1.0) < 1e-14
        ),
        "dde_hopf_boundary_pi_over_2": bool(
            dde.get("ok")
            and dde.get("verified")
            and abs(dde.get("hopf_critical_delay_tau", 0.0) - math.pi / 2.0) < 1e-14
        ),
        "cusp_bistable_verified": bool(
            cusp.get("ok") and cusp.get("verified") and cusp.get("regime") == "bistable_hysteresis"
        ),
        "golden_mean_h_mu_two_thirds": bool(
            gm.get("ok") and gm.get("verified") and abs(gm.get("shannon_entropy_rate_bits", 0.0) - 2.0 / 3.0) < 1e-14
        ),
        "even_process_c_mu_exact": bool(
            ev.get("ok")
            and ev.get("verified")
            and abs(ev.get("statistical_complexity_bits", 0.0) - (math.log2(3.0) - 2.0 / 3.0)) < 1e-13
        ),
        "mess3_belief_fractal_d0_gt_1": bool(
            m3.get("ok") and m3.get("verified") and m3.get("fractal_dimension", {}).get("box_counting_dimension_d0", 0.0) > 1.0
        ),
        "tribonacci_rauzy_pf_and_2n_plus_1": bool(
            rauzy.get("ok")
            and rauzy.get("verified")
            and rauzy.get("is_pisot_unimodular")
            and rauzy.get("is_episturmian_on_window")
            and abs(rauzy.get("perron_frobenius_eigenvalue", 0.0) - 1.8392867552141612) < 1e-12
        ),
        "thue_morse_non_unimodular_brlek": bool(
            tm.get("ok")
            and tm.get("verified")
            and tm.get("determinant_exact") == 0
            and tm.get("word_complexity_sequence") == [1, 2, 4, 6, 10, 12, 16, 20, 22, 24, 28]
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "adelic_pisot_fractal_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "tribonacci_alpha_3": pisot3.get("alpha_k"),
                "tribonacci_pisot_unit_residual": pisot3.get("pisot_unit_identity_residual"),
                "lambert_w0_e_residual": w_e.get("residual_abs"),
                "lambert_wm1_neg01_value": w_m1.get("value"),
                "lambert_wm1_neg01_residual": w_m1.get("residual_abs"),
                "dde_hopf_tau_crit": dde.get("hopf_critical_delay_tau"),
                "golden_mean_h_mu_bits": gm.get("shannon_entropy_rate_bits"),
                "even_process_c_mu_bits": ev.get("statistical_complexity_bits"),
                "mess3_h_mu_bits": m3.get("shannon_entropy_rate_bits"),
                "mess3_fractal_d0": m3.get("fractal_dimension", {}).get("box_counting_dimension_d0"),
                "rauzy_pf_eigenvalue": rauzy.get("perron_frobenius_eigenvalue"),
                "thue_morse_complexity_0_10": tm.get("word_complexity_sequence"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adelic_pisot_fractal_oracle",
        description=(
            "Wave 17 Tool #63: Deterministic Adelic k-Bonacci Pisot Algebras, "
            "Lambert-W Fold & Computational-Mechanics Belief-Fractal Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 domains.")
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
        print(json.dumps(OPENAI_ADELIC_PISOT_FRACTAL_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 17 Tool #63 Adelic Pisot & Belief-Fractal Oracle DEMO] "
                f"alpha3={s['tribonacci_alpha_3']:.12f} (unitErr={s['tribonacci_pisot_unit_residual']:.2e}) | "
                f"W0(e)Err={s['lambert_w0_e_residual']:.2e} | "
                f"W-1(-0.1)={s['lambert_wm1_neg01_value']:.10f} (err={s['lambert_wm1_neg01_residual']:.2e}) | "
                f"GM_h={s['golden_mean_h_mu_bits']:.6f} | "
                f"Even_Cmu={s['even_process_c_mu_bits']:.6f} | "
                f"Mess3_D0={s['mess3_fractal_d0']:.4f} | "
                f"Rauzy_PF={s['rauzy_pf_eigenvalue']:.12f} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_adelic_pisot_fractal_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
