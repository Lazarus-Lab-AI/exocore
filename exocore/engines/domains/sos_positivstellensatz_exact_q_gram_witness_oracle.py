#!/usr/bin/env python3
"""Wave-47C — Tool #127 / Engine #81: Exact-Q Sum-of-Squares (SOS) &
Positivstellensatz Gram-Matrix Witness Oracle.

Pure Python Stdlib (`fractions.Fraction`, `decimal.Decimal`) + NumPy ONLY
(ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network I/O,
strict finite JSON `allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Exact-Q Mathematical Subsystems (5 Deep Deterministic Actions):
  1. `univariate_sos_witness`:
     - Given a univariate rational polynomial p(x) = sum_{k=0}^{2d} c_k x^k
       (degree <= 12, exact Fraction coefficients), runs exact square-free
       factorization p(x) = g(x)^2 * h(x) over Q[x] and exact Sturm real-root
       counting/isolation on h(x).
     - Either (a) certifies p(x) >= 0 for all x in R by constructing an exact
       rational PSD Gram matrix Q in Q^{(d+1)x(d+1)} AND exact rational pivoted
       P Q P^T = L D L^T factorization (D_i >= 0) proving
       p(x) === v(x)^T Q v(x) === sum_i D_i q_i(x)^2 identically in Q[x]
       (`exact_identity_residual == "0"`), using interior delta-margin spectral
       factorization (with high-precision Decimal Aberth-Ehrlich fallback) plus
       exact affine subspace projection, OR
     - (b) returns an independently verified exact rational counterexample
       x* in Q with p(x*) < 0.

  2. `multivariate_gram_witness_verify`:
     - Given multivariate polynomial p(x_1, ..., x_n) (1 <= n <= 6, degree <= 12),
       optional monomial basis v(x) (automatically pruned via exact half-Newton
       polytope if omitted), and optional candidate rational/float Gram matrix Q:
     - Verification mode: independently checks exact symmetry Q == Q^T, exact
       polynomial identity v(x)^T Q v(x) === p(x) over Q[x_1, ..., x_n], exact
       pivoted L D L^T PSD certification (D_i >= 0), exact Bareiss Sylvester
       leading principal minors, and explicit exact SOS square re-expansion.
       Rejects non-PSD candidates with an exact rational negative-curvature
       vector w in Q^m proving w^T Q w < 0.
     - Synthesis mode: combines exact iterative zero-diagonal facial reduction,
       Douglas-Rachford / Dykstra alternating projections onto the affine
       coefficient-matching subspace A and PSD cone S_+^m, progressive exact-Q
       rationalization + affine projection, and Peyrl-Parrilo rational kernel
       facial projection for rank-deficient boundary witnesses.
     - Proves non-SOS nonnegative polynomials like the Motzkin polynomial
       M(x, y) = x^4 y^2 + x^2 y^4 - 3 x^2 y^2 + 1 have NO degree-3 SOS Gram
       matrix (emitting exact facial-reduction and/or exact dual PSD moment
       matrix M(y) >= 0 with <M(y), p> < 0), while synthesizing and certifying
       Artin's Hilbert 17th Problem identity that (x^2 + y^2) M(x, y) IS an
       exact-Q Sum of Squares!

  3. `putinar_interval_positivstellensatz`:
     - Proves p(x) >= gamma on compact rational interval x in [a, b] (a < b,
       even OR odd degree <= 12) by constructing exact-Q Lukacs/Putinar SOS
       certificates:
         p(x) - gamma === sigma_0(x) + (x - a)(b - x) sigma_1(x)
       via exact Mobius-Cayley reduction x = (a + b t^2)/(1 + t^2), exact
       square-free & Sturm analysis on [0, +inf), exact rational Gram matrices
       Q_0, Q_1 >= 0, exact pivoted L D L^T factorizations, and independent
       exact Q[x] expansion verification (`exact_identity_residual == "0"`).
     - If p(x) < gamma somewhere on [a, b], returns an independently verified
       exact rational counterexample x* in [a, b] with p(x*) < gamma.

  4. `global_polynomial_lower_bound`:
     - Computes tight certified SOS lower bound gamma* for univariate (global R
       or compact [a, b]) and multivariate polynomials via bisection + exact-Q
       Gram rationalization, independently verifying p(x) - gamma* is an exact
       sum of rational squares (`exact_identity_residual == "0"`) alongside a
       certified rational upper-bound evaluation witness p(x_upper) >= inf p.

  5. `newton_polytope_monomial_prune`:
     - Computes the exact half-Newton polytope (1/2) conv(supp(p)) cap Z_{>=0}^n
       to prune redundant monomials before Gram construction:
       * 1D: exact integer interval bounds.
       * 2D: exact integer Andrew's monotone chain convex hull + exact edge
         half-spaces.
       * nD (3 <= n <= 6): exact rational Phase-I Simplex with Bland's
         anti-cycling rule over `Fraction`, yielding exact extreme vertices,
         exact convex-combination membership witnesses, and exact dual
         separating hyperplanes for excluded lattice points.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from decimal import Decimal, localcontext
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
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "sos_positivstellensatz_exact_q_gram_witness_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-47C"
TOOL_NUMBER = 127
ENGINE_NUMBER = 81
SUPER_ENGINE_NUMBER = 81
ENGINE_ID = "super_engine_81"
SCHEMA_VERSION = "exocore.sos_positivstellensatz_exact_q.v1"
RECEIPT_SCHEMA_VERSION = "exocore.sos_positivstellensatz_exact_q_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "sos_positivstellensatz_exact_q_cert.json"
DEFAULT_SEED = 20264781

VALID_ACTIONS: tuple[str, ...] = (
    "univariate_sos_witness",
    "multivariate_gram_witness_verify",
    "putinar_interval_positivstellensatz",
    "global_polynomial_lower_bound",
    "newton_polytope_monomial_prune",
    "certify_sos_positivstellensatz_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed caps preventing OOM, hangs, and numerical blowup
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 20_000
MAX_STRING_LEN = 16_384
MAX_ABS_NUM = 1e12
MAX_INT_BITS = 128

MAX_DEGREE = 12
MAX_VARS = 6
MAX_TERMS = 128
MAX_BASIS_SIZE = 48
MAX_NEWTON_CANDIDATES = 2500
MAX_BISECTION_ITERS = 64
MAX_AP_ITERS = 3000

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


class SosExactQOracleError(ValueError):
    """Fail-closed validation or mathematical error for Tool #127."""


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
# Strict Input Sanitization, Rational Parsing & Strict Finite JSON Helpers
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
            raise SosExactQOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise SosExactQOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if cur.bit_length() > MAX_INT_BITS:
                raise SosExactQOracleError(f"Integer magnitude exceeds {MAX_INT_BITS}-bit bound.")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise SosExactQOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_NUM:
                raise SosExactQOracleError(f"Float magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise SosExactQOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise SosExactQOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise SosExactQOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise SosExactQOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise SosExactQOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise SosExactQOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, Fraction):
            if cur.numerator.bit_length() > MAX_INT_BITS or cur.denominator.bit_length() > MAX_INT_BITS:
                raise SosExactQOracleError("Fraction bit-length exceeds resource cap.")
            continue
        raise SosExactQOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise SosExactQOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise SosExactQOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SosExactQOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise SosExactQOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_float_range(val: Any, lo: float, hi: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SosExactQOracleError(f"Parameter '{name}' must be numeric (not bool), got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise SosExactQOracleError(f"Parameter '{name}' must be finite.")
    if fval < lo or fval > hi:
        raise SosExactQOracleError(f"Parameter '{name}'={fval} out of bounds [{lo}, {hi}].")
    return fval


def parse_exact_fraction(val: Any, name: str = "value") -> Fraction:
    """Parse int, finite float, exact string ('p/q' or decimal), Fraction, or {'num','den'} to Fraction."""
    if isinstance(val, bool):
        raise SosExactQOracleError(f"Parameter '{name}' cannot be boolean.")
    if isinstance(val, Fraction):
        res = val
    elif isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS:
            raise SosExactQOracleError(f"Integer '{name}' exceeds bit bound.")
        res = Fraction(val, 1)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise SosExactQOracleError(f"Non-finite float in '{name}' is forbidden.")
        if abs(val) > MAX_ABS_NUM:
            raise SosExactQOracleError(f"Float magnitude in '{name}' exceeds {MAX_ABS_NUM:g}.")
        res = Fraction(str(val))
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 128:
            raise SosExactQOracleError(f"Invalid rational string in '{name}'.")
        low = s.lower()
        if any(tok in low for tok in ("nan", "inf", "_", " ", "\t", "\n")):
            raise SosExactQOracleError(f"Malformed rational string in '{name}': {s!r}.")
        try:
            res = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise SosExactQOracleError(f"Cannot parse rational '{name}'={s!r}: {exc}") from exc
    elif isinstance(val, Mapping):
        if set(val.keys()) != {"num", "den"}:
            raise SosExactQOracleError(f"Rational object '{name}' must have exact keys {{'num', 'den'}}.")
        num = val["num"]
        den = val["den"]
        if isinstance(num, bool) or not isinstance(num, int) or isinstance(den, bool) or not isinstance(den, int):
            raise SosExactQOracleError(f"Rational object '{name}' num/den must be integers.")
        if den == 0:
            raise SosExactQOracleError(f"Zero denominator in '{name}'.")
        res = Fraction(num, den)
    else:
        raise SosExactQOracleError(f"Unsupported rational type for '{name}': {type(val).__name__}.")

    if res.numerator.bit_length() > MAX_INT_BITS * 2 or res.denominator.bit_length() > MAX_INT_BITS * 2:
        raise SosExactQOracleError(f"Rational '{name}' exceeds bit-length safety cap.")
    if abs(float(res)) > MAX_ABS_NUM:
        raise SosExactQOracleError(f"Rational '{name}' magnitude exceeds {MAX_ABS_NUM:g}.")
    return res


def frac_str(q: Fraction) -> str:
    """Canonical exact string representation of a Fraction ('p' if den == 1 else 'p/q')."""
    if q.denominator == 1:
        return str(q.numerator)
    return f"{q.numerator}/{q.denominator}"


def frac_float(q: Fraction) -> float:
    """Safe finite float conversion of a Fraction."""
    try:
        f = float(q)
    except OverflowError as exc:
        raise SosExactQOracleError("Fraction overflow during float projection.") from exc
    if not math.isfinite(f):
        raise SosExactQOracleError("Non-finite float projection from Fraction.")
    return 0.0 if f == 0.0 else f


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise SosExactQOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise SosExactQOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise SosExactQOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise SosExactQOracleError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise SosExactQOracleError("Output receipt path must end with '.json'.")
    return resolved


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert Fractions and NumPy scalars/arrays and verify every float is strictly finite."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Fraction):
        return frac_str(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise SosExactQOracleError(f"Internal non-finite value detected: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item) for item in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise SosExactQOracleError(f"Non-JSON-serializable type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, sort_keys=True, indent=indent)


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj, indent=None).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact-Q Linear Algebra: Symmetric Pivoted LDL^T, Bareiss Minors & RREF
# ---------------------------------------------------------------------------


def _lcm_int(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if (a and b) else 0


def exact_matrix_symmetry_check(Q: Sequence[Sequence[Fraction]]) -> tuple[bool, Fraction]:
    """Verify Q is square and strictly symmetric Q == Q^T over exact Q."""
    m = len(Q)
    max_asym = Fraction(0)
    for i in range(m):
        if len(Q[i]) != m:
            raise SosExactQOracleError("Gram matrix must be square.")
        for j in range(i + 1, m):
            diff = abs(Q[i][j] - Q[j][i])
            if diff > max_asym:
                max_asym = diff
    return (max_asym == 0), max_asym


def exact_pivoted_ldlt(Q: Sequence[Sequence[Fraction]]) -> dict[str, Any]:
    """Exact-Q complete diagonal-pivoting symmetric factorization P Q P^T = L D L^T.

    Necessary and sufficient PSD criterion over exact Q (handles rank-deficient
    and zero-diagonal boundary matrices identically without floating-point error):
      - If Q >= 0: returns exact unit-lower-triangular L, diagonal D >= 0,
        permutation perm, exact rank, and independent verification that
        P^T L D L^T P == Q identically.
      - If Q is NOT PSD: returns is_psd=False and an explicit exact rational
        negative-curvature witness vector w in Q^m satisfying w^T Q w < 0.
    """
    m = len(Q)
    if m == 0:
        return {
            "is_psd": True,
            "is_pd": True,
            "rank": 0,
            "perm": [],
            "L": [],
            "D": [],
            "reconstruction_exact": True,
            "negative_witness": None,
            "negative_quadratic_value": None,
        }

    is_sym, max_asym = exact_matrix_symmetry_check(Q)
    if not is_sym:
        return {
            "is_psd": False,
            "is_pd": False,
            "rank": 0,
            "perm": list(range(m)),
            "L": [],
            "D": [],
            "reconstruction_exact": False,
            "error": f"Matrix is asymmetric (max |Q_ij - Q_ji| = {frac_str(max_asym)}).",
            "negative_witness": None,
            "negative_quadratic_value": None,
        }

    A: list[list[Fraction]] = [[Q[i][j] for j in range(m)] for i in range(m)]
    L: list[list[Fraction]] = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
    D: list[Fraction] = [Fraction(0) for _ in range(m)]
    perm: list[int] = list(range(m))

    def _solve_back_witness(y_perm: list[Fraction], step_k: int) -> tuple[list[Fraction], Fraction]:
        """Solve L^T z = y_perm (for L built through columns 0..step_k-1), then w = P^T z."""
        z = list(y_perm)
        for col in range(step_k - 1, -1, -1):
            s = z[col]
            for row in range(col + 1, m):
                s -= L[row][col] * z[row]
            z[col] = s
        w = [Fraction(0) for _ in range(m)]
        for pos, orig_idx in enumerate(perm):
            w[orig_idx] = z[pos]
        # Independently compute w^T Q w in exact Q
        qval = Fraction(0)
        for i in range(m):
            if w[i] == 0:
                continue
            for j in range(m):
                if w[j] != 0:
                    qval += w[i] * Q[i][j] * w[j]
        return w, qval

    rank = 0
    for k in range(m):
        # 1. Check for any negative diagonal entry -> immediate exact non-PSD witness
        neg_idx = -1
        for i in range(k, m):
            if A[i][i] < 0:
                neg_idx = i
                break
        if neg_idx >= 0:
            y_perm = [Fraction(1 if idx == neg_idx else 0) for idx in range(m)]
            w, qval = _solve_back_witness(y_perm, k)
            return {
                "is_psd": False,
                "is_pd": False,
                "rank": rank,
                "perm": perm,
                "L": L,
                "D": D,
                "reconstruction_exact": False,
                "negative_witness": w,
                "negative_quadratic_value": qval,
            }

        # 2. Complete diagonal pivoting: select largest remaining diagonal entry
        piv_row = k
        piv_val = A[k][k]
        for i in range(k + 1, m):
            if A[i][i] > piv_val:
                piv_val = A[i][i]
                piv_row = i

        if piv_val == 0:
            # All remaining diagonals are 0 -> remaining block MUST be identically 0 for PSD
            for i in range(k, m):
                for j in range(i + 1, m):
                    if A[i][j] != 0:
                        sgn = Fraction(1) if A[i][j] > 0 else Fraction(-1)
                        y_perm = [Fraction(0) for _ in range(m)]
                        y_perm[i] = Fraction(1)
                        y_perm[j] = -sgn
                        w, qval = _solve_back_witness(y_perm, k)
                        return {
                            "is_psd": False,
                            "is_pd": False,
                            "rank": rank,
                            "perm": perm,
                            "L": L,
                            "D": D,
                            "reconstruction_exact": False,
                            "negative_witness": w,
                            "negative_quadratic_value": qval,
                        }
            # Remaining trailing block is identically zero: exact PSD of rank k!
            break

        # 3. Swap pivot row/col k <-> piv_row
        if piv_row != k:
            perm[k], perm[piv_row] = perm[piv_row], perm[k]
            A[k], A[piv_row] = A[piv_row], A[k]
            for i in range(m):
                A[i][k], A[i][piv_row] = A[i][piv_row], A[i][k]
            for j in range(k):
                L[k][j], L[piv_row][j] = L[piv_row][j], L[k][j]

        D[k] = A[k][k]
        rank += 1
        inv_dk = Fraction(1) / D[k]
        for i in range(k + 1, m):
            L[i][k] = A[i][k] * inv_dk

        # Schur complement update
        for i in range(k + 1, m):
            lik = L[i][k]
            if lik == 0:
                continue
            for j in range(i, m):
                ajk = A[k][j]
                if ajk != 0:
                    val = A[i][j] - lik * ajk
                    A[i][j] = val
                    A[j][i] = val
        for i in range(k + 1, m):
            A[i][k] = Fraction(0)
            A[k][i] = Fraction(0)

    # 4. Independent exact reconstruction check: P^T L D L^T P == Q
    recon_ok = True
    inv_perm = [0] * m
    for pos, orig in enumerate(perm):
        inv_perm[orig] = pos
    for i in range(m):
        pi = inv_perm[i]
        for j in range(i, m):
            pj = inv_perm[j]
            s = Fraction(0)
            for k_idx in range(rank):
                s += L[pi][k_idx] * D[k_idx] * L[pj][k_idx]
            if s != Q[i][j]:
                recon_ok = False
                break
        if not recon_ok:
            break

    is_pd = (rank == m) and all(d > 0 for d in D)
    return {
        "is_psd": recon_ok,
        "is_pd": bool(is_pd and recon_ok),
        "rank": rank,
        "perm": perm,
        "L": L,
        "D": D,
        "reconstruction_exact": recon_ok,
        "negative_witness": None,
        "negative_quadratic_value": None,
    }


def exact_bareiss_determinant(mat: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact fraction-free Bareiss determinant over Q (row-scaled to exact integers)."""
    n = len(mat)
    if n == 0:
        return Fraction(1)
    if n == 1:
        return mat[0][0]

    # Scale each row to integers to avoid Fraction blowup inside Bareiss
    row_scales: list[int] = []
    M: list[list[int]] = []
    for i in range(n):
        den_lcm = 1
        for j in range(n):
            den_lcm = _lcm_int(den_lcm, mat[i][j].denominator)
        row_scales.append(den_lcm)
        M.append([int(mat[i][j].numerator * (den_lcm // mat[i][j].denominator)) for j in range(n)])

    sign = 1
    prev_piv = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            swap_r = -1
            for r in range(k + 1, n):
                if M[r][k] != 0:
                    swap_r = r
                    break
            if swap_r < 0:
                return Fraction(0)
            M[k], M[swap_r] = M[swap_r], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, n):
            mik = M[i][k]
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - mik * M[k][j]) // prev_piv
            M[i][k] = 0
        prev_piv = piv

    det_int = sign * M[n - 1][n - 1]
    scale_prod = 1
    for sc in row_scales:
        scale_prod *= sc
    return Fraction(det_int, scale_prod)


def exact_sylvester_leading_minors(Q: Sequence[Sequence[Fraction]]) -> list[Fraction]:
    """Compute exact Sylvester leading principal minors Delta_1, ..., Delta_m over Q."""
    m = len(Q)
    minors: list[Fraction] = []
    for k in range(1, m + 1):
        sub = [[Q[i][j] for j in range(k)] for i in range(k)]
        minors.append(exact_bareiss_determinant(sub))
    return minors


def exact_nullspace_basis(A: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Compute an exact-Q basis of ker(A) = {x : A x = 0} via exact RREF."""
    if not A:
        return []
    m = len(A)
    n = len(A[0])
    M = [[A[i][j] for j in range(n)] for i in range(m)]
    piv_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = -1
        for r in range(row, m):
            if M[r][col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != row:
            M[row], M[piv] = M[piv], M[row]
        scale = M[row][col]
        M[row] = [val / scale for val in M[row]]
        for r in range(m):
            if r != row and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][c] - factor * M[row][c] for c in range(n)]
        piv_cols.append(col)
        row += 1

    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0) for _ in range(n)]
        vec[fc] = Fraction(1)
        for r_idx, pc in enumerate(piv_cols):
            vec[pc] = -M[r_idx][fc]
        basis.append(vec)
    return basis


def exact_solve_linear_system_particular(
    A: Sequence[Sequence[Fraction]], b: Sequence[Fraction]
) -> list[Fraction] | None:
    """Solve A x = b over exact Q; returns a particular solution x or None if inconsistent."""
    m = len(A)
    if m == 0:
        return []
    n = len(A[0])
    aug = [[A[i][j] for j in range(n)] + [b[i]] for i in range(m)]
    piv_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = -1
        for r in range(row, m):
            if aug[r][col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != row:
            aug[row], aug[piv] = aug[piv], aug[row]
        scale = aug[row][col]
        aug[row] = [val / scale for val in aug[row]]
        for r in range(m):
            if r != row and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[row][c] for c in range(n + 1)]
        piv_cols.append(col)
        row += 1

    for r in range(row, m):
        if aug[r][n] != 0:
            return None
    x = [Fraction(0) for _ in range(n)]
    for r_idx, pc in enumerate(piv_cols):
        x[pc] = aug[r_idx][n]
    return x


def exact_min_norm_solution(
    A: Sequence[Sequence[Fraction]], b: Sequence[Fraction]
) -> list[Fraction] | None:
    """Compute minimum-Euclidean-norm exact-Q solution to A x = b via independent rows of A."""
    m = len(A)
    if m == 0:
        return []
    n = len(A[0])
    # Extract independent rows & verify consistency via exact RREF on [A | b]
    aug = [[A[i][j] for j in range(n)] + [b[i]] for i in range(m)]
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = -1
        for r in range(row, m):
            if aug[r][col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != row:
            aug[row], aug[piv] = aug[piv], aug[row]
        scale = aug[row][col]
        aug[row] = [val / scale for val in aug[row]]
        for r in range(m):
            if r != row and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[row][c] for c in range(n + 1)]
        row += 1

    for r in range(row, m):
        if aug[r][n] != 0:
            return None

    r_rank = row
    if r_rank == 0:
        return [Fraction(0) for _ in range(n)]

    A_ind = [aug[i][:n] for i in range(r_rank)]
    b_ind = [aug[i][n] for i in range(r_rank)]
    # Solve (A_ind A_ind^T) y = b_ind, then x = A_ind^T y
    G = [
        [sum(A_ind[i][k] * A_ind[j][k] for k in range(n)) for j in range(r_rank)]
        for i in range(r_rank)
    ]
    y = exact_solve_linear_system_particular(G, b_ind)
    if y is None:
        return None
    return [sum(A_ind[i][j] * y[i] for i in range(r_rank)) for j in range(n)]


# ---------------------------------------------------------------------------
# 2. Exact-Q Univariate Polynomial Ring Q[x], Square-Free & Sturm Isolation
# ---------------------------------------------------------------------------


def upoly_trim(p: Sequence[Fraction]) -> list[Fraction]:
    out = list(p)
    while out and out[-1] == 0:
        out.pop()
    return out


def upoly_deg(p: Sequence[Fraction]) -> int:
    t = upoly_trim(p)
    return len(t) - 1


def upoly_eval(p: Sequence[Fraction], x: Fraction) -> Fraction:
    res = Fraction(0)
    for c in reversed(p):
        res = res * x + c
    return res


def upoly_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    res = [Fraction(0)] * n
    for i in range(len(a)):
        res[i] += a[i]
    for i in range(len(b)):
        res[i] += b[i]
    return upoly_trim(res)


def upoly_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    res = [Fraction(0)] * n
    for i in range(len(a)):
        res[i] += a[i]
    for i in range(len(b)):
        res[i] -= b[i]
    return upoly_trim(res)


def upoly_scale(a: Sequence[Fraction], s: Fraction) -> list[Fraction]:
    if s == 0:
        return []
    return upoly_trim([c * s for c in a])


def upoly_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    at = upoly_trim(a)
    bt = upoly_trim(b)
    if not at or not bt:
        return []
    res = [Fraction(0)] * (len(at) + len(bt) - 1)
    for i, ca in enumerate(at):
        if ca == 0:
            continue
        for j, cb in enumerate(bt):
            if cb != 0:
                res[i + j] += ca * cb
    return upoly_trim(res)


def upoly_pow(a: Sequence[Fraction], exp: int) -> list[Fraction]:
    res = [Fraction(1)]
    base = upoly_trim(a)
    e = exp
    while e > 0:
        if e & 1:
            res = upoly_mul(res, base)
        e >>= 1
        if e > 0:
            base = upoly_mul(base, base)
    return res


def upoly_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    bt = upoly_trim(b)
    if not bt:
        raise SosExactQOracleError("Polynomial division by zero polynomial.")
    rem = upoly_trim(a)
    db = len(bt) - 1
    lc_b = bt[-1]
    if len(rem) - 1 < db:
        return [], rem
    q = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db and rem:
        shift = len(rem) - 1 - db
        coef = rem[-1] / lc_b
        q[shift] = coef
        for j in range(db + 1):
            rem[shift + j] -= coef * bt[j]
        rem = upoly_trim(rem)
    return upoly_trim(q), rem


def upoly_monic(a: Sequence[Fraction]) -> list[Fraction]:
    at = upoly_trim(a)
    if not at:
        return []
    lc = at[-1]
    return [c / lc for c in at]


def upoly_gcd(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    x = upoly_monic(a)
    y = upoly_monic(b)
    while y:
        _, r = upoly_divmod(x, y)
        x, y = y, upoly_monic(r)
    return x


def upoly_deriv(a: Sequence[Fraction]) -> list[Fraction]:
    at = upoly_trim(a)
    if len(at) <= 1:
        return []
    return upoly_trim([at[k] * k for k in range(1, len(at))])


def upoly_square_free_decomposition(p: Sequence[Fraction]) -> tuple[Fraction, dict[int, list[Fraction]]]:
    """Exact Musser square-free decomposition: p(x) = lc * prod_{m} f_m(x)^m over Q[x]."""
    pt = upoly_trim(p)
    if not pt:
        return Fraction(0), {}
    lc = pt[-1]
    f = upoly_monic(pt)
    if len(f) <= 1:
        return lc, {}

    df = upoly_deriv(f)
    g = upoly_gcd(f, df)
    w, rem = upoly_divmod(f, g)
    if rem:
        raise SosExactQOracleError("Internal exact polynomial division error in square-free decomposition.")
    w = upoly_monic(w)

    factors: dict[int, list[Fraction]] = {}
    mult = 1
    while upoly_deg(w) > 0:
        y = upoly_gcd(w, g)
        z, rem_z = upoly_divmod(w, y)
        if rem_z:
            raise SosExactQOracleError("Internal exact GCD error in square-free decomposition.")
        z = upoly_monic(z)
        if upoly_deg(z) > 0:
            factors[mult] = z
        g, rem_g = upoly_divmod(g, y)
        if rem_g:
            raise SosExactQOracleError("Internal exact GCD error in square-free decomposition.")
        g = upoly_monic(g)
        w = y
        mult += 1
    return lc, factors


def upoly_split_square_and_squarefree(p: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    """Factor nonzero p(x) = g(x)^2 * h(x) over Q[x] where h is square-free."""
    lc, factors = upoly_square_free_decomposition(p)
    if lc == 0:
        return [], []
    g = [Fraction(1)]
    h = [lc]
    for mult, fm in sorted(factors.items()):
        if mult >= 2:
            g = upoly_mul(g, upoly_pow(fm, mult // 2))
        if mult % 2 == 1:
            h = upoly_mul(h, fm)
    return upoly_trim(g), upoly_trim(h)


def upoly_cauchy_root_bound(p: Sequence[Fraction]) -> Fraction:
    """Exact rational Cauchy upper bound B > 0 such that all roots satisfy |r| < B."""
    pt = upoly_trim(p)
    if len(pt) <= 1:
        return Fraction(1)
    lc_abs = abs(pt[-1])
    max_ratio = Fraction(0)
    for c in pt[:-1]:
        r = abs(c) / lc_abs
        if r > max_ratio:
            max_ratio = r
    return Fraction(int(math.ceil(float(max_ratio))) + 2, 1)


def _sign_variations(signs: Sequence[int]) -> int:
    nz = [s for s in signs if s != 0]
    flips = 0
    for i in range(len(nz) - 1):
        if nz[i] * nz[i + 1] < 0:
            flips += 1
    return flips


def sturm_sequence_squarefree(f: Sequence[Fraction]) -> list[list[Fraction]]:
    """Build exact-Q Sturm sequence for a square-free polynomial f with positive-scalar normalization."""
    ft = upoly_trim(f)
    if len(ft) <= 1:
        return [ft] if ft else []
    s0 = upoly_scale(ft, Fraction(1) / abs(ft[-1]))
    df = upoly_deriv(s0)
    s1 = upoly_scale(df, Fraction(1) / abs(df[-1])) if df else []
    seq = [s0]
    if s1:
        seq.append(s1)
    while len(seq[-1]) > 1:
        _, rem = upoly_divmod(seq[-2], seq[-1])
        if not rem:
            break
        nxt = upoly_scale(rem, Fraction(-1) / abs(rem[-1]))
        seq.append(nxt)
    return seq


def sturm_variations_at_point(seq: Sequence[Sequence[Fraction]], x: Fraction) -> int:
    signs: list[int] = []
    for poly in seq:
        v = upoly_eval(poly, x)
        signs.append(1 if v > 0 else (-1 if v < 0 else 0))
    return _sign_variations(signs)


def sturm_variations_at_inf(seq: Sequence[Sequence[Fraction]], positive_inf: bool) -> int:
    signs: list[int] = []
    for poly in seq:
        if not poly:
            continue
        lc_sgn = 1 if poly[-1] > 0 else -1
        deg = len(poly) - 1
        if positive_inf or (deg % 2 == 0):
            signs.append(lc_sgn)
        else:
            signs.append(-lc_sgn)
    return _sign_variations(signs)


def sturm_count_real_roots_all(f: Sequence[Fraction]) -> int:
    """Exact count of distinct real roots of square-free polynomial f in (-inf, +inf)."""
    ft = upoly_trim(f)
    if len(ft) <= 1:
        return 0
    seq = sturm_sequence_squarefree(ft)
    return sturm_variations_at_inf(seq, False) - sturm_variations_at_inf(seq, True)


def sturm_count_real_roots_positive(f: Sequence[Fraction]) -> int:
    """Exact count of real roots of square-free polynomial f in (0, +inf) assuming f(0) != 0."""
    ft = upoly_trim(f)
    if len(ft) <= 1:
        return 0
    if upoly_eval(ft, Fraction(0)) == 0:
        raise SosExactQOracleError("sturm_count_real_roots_positive requires f(0) != 0.")
    seq = sturm_sequence_squarefree(ft)
    return sturm_variations_at_point(seq, Fraction(0)) - sturm_variations_at_inf(seq, True)


def sturm_isolate_real_roots(
    f: Sequence[Fraction],
    lo: Fraction,
    hi: Fraction,
) -> list[tuple[Fraction, Fraction]]:
    """Isolate every real root of square-free f in open interval (lo, hi) where f(lo)!=0, f(hi)!=0.

    Returns disjoint rational intervals (a_j, b_j) each containing exactly 1 root
    with f(a_j) * f(b_j) < 0.
    """
    ft = upoly_trim(f)
    if len(ft) <= 1:
        return []
    seq = sturm_sequence_squarefree(ft)
    v_lo = sturm_variations_at_point(seq, lo)
    v_hi = sturm_variations_at_point(seq, hi)
    total = v_lo - v_hi
    if total <= 0:
        return []

    isolated: list[tuple[Fraction, Fraction]] = []
    stack: list[tuple[Fraction, Fraction, int, int]] = [(lo, hi, v_lo, v_hi)]
    deg = len(ft) - 1

    while stack:
        a, b, va, vb = stack.pop()
        cnt = va - vb
        if cnt <= 0:
            continue
        if cnt == 1:
            isolated.append((a, b))
            continue
        # Find a rational split point strictly inside (a, b) that is NOT a root of f
        mid = (a + b) / 2
        if upoly_eval(ft, mid) == 0:
            found_split = False
            for denom in range(3, deg + 5):
                cand = a + (b - a) * Fraction(1, denom)
                if upoly_eval(ft, cand) != 0:
                    mid = cand
                    found_split = True
                    break
            if not found_split:
                raise SosExactQOracleError("Failed to choose non-root Sturm split point.")
        vm = sturm_variations_at_point(seq, mid)
        if vm - vb > 0:
            stack.append((mid, b, vm, vb))
        if va - vm > 0:
            stack.append((a, mid, va, vm))

    isolated.sort(key=lambda iv: iv[0])
    return isolated


def find_exact_negative_point_univariate(
    p: Sequence[Fraction],
    lo: Fraction | None = None,
    hi: Fraction | None = None,
) -> Fraction | None:
    """Return an exact rational x* with p(x*) < 0 (on R if lo=hi=None, or on [lo, hi])."""
    pt = upoly_trim(p)
    if not pt:
        return None
    if lo is not None and hi is not None:
        if upoly_eval(pt, lo) < 0:
            return lo
        if upoly_eval(pt, hi) < 0:
            return hi
        g, h = upoly_split_square_and_squarefree(pt)
        # Strip any exact boundary roots at lo or hi from h
        h_inner = list(h)
        while h_inner and upoly_eval(h_inner, lo) == 0:
            h_inner, _ = upoly_divmod(h_inner, [-lo, Fraction(1)])
        while h_inner and upoly_eval(h_inner, hi) == 0:
            h_inner, _ = upoly_divmod(h_inner, [-hi, Fraction(1)])
        # Quick midpoint check
        mid0 = (lo + hi) / 2
        if upoly_eval(pt, mid0) < 0:
            return mid0
        if upoly_deg(h_inner) <= 0:
            return None
        ivs = sturm_isolate_real_roots(h_inner, lo, hi)
        if not ivs:
            # No sign change inside (lo, hi): sign is constant on (lo, hi)
            # Check a point not a root of g
            for k in range(1, upoly_deg(g) + 4):
                cand = lo + (hi - lo) * Fraction(k, upoly_deg(g) + 5)
                if upoly_eval(pt, cand) < 0:
                    return cand
            return None
        # At least one simple root of h_inner inside (lo, hi) -> sign flip guaranteed!
        for a, b in ivs:
            if upoly_eval(pt, a) < 0:
                return a
            if upoly_eval(pt, b) < 0:
                return b
            # If endpoint hit a root of g, step slightly inside from the side where h_inner < 0
            neg_end = a if upoly_eval(h_inner, a) < 0 else b
            other_end = b if neg_end == a else a
            cur_a, cur_b = neg_end, other_end
            for _ in range(80):
                probe = (cur_a * 3 + cur_b) / 4
                if upoly_eval(pt, probe) < 0:
                    return probe
                if upoly_eval(h_inner, probe) < 0:
                    cur_a = probe
                else:
                    cur_b = probe
        return None

    # Global R search
    deg = len(pt) - 1
    lc = pt[-1]
    if deg == 0:
        return Fraction(0) if lc < 0 else None
    B = upoly_cauchy_root_bound(pt)
    if deg % 2 == 1:
        x_try = -B if lc > 0 else B
        while upoly_eval(pt, x_try) >= 0:
            x_try *= 2
        return x_try
    if lc < 0:
        x_try = B
        while upoly_eval(pt, x_try) >= 0:
            x_try *= 2
        return x_try

    # Even degree, positive leading coeff: check square-free part h
    if upoly_eval(pt, Fraction(0)) < 0:
        return Fraction(0)
    g, h = upoly_split_square_and_squarefree(pt)
    if sturm_count_real_roots_all(h) == 0:
        return None
    Bh = upoly_cauchy_root_bound(h)
    while upoly_eval(h, -Bh) == 0 or upoly_eval(h, Bh) == 0:
        Bh += 1
    ivs = sturm_isolate_real_roots(h, -Bh, Bh)
    for a, b in ivs:
        if upoly_eval(pt, a) < 0:
            return a
        if upoly_eval(pt, b) < 0:
            return b
        neg_end = a if upoly_eval(h, a) < 0 else b
        other_end = b if neg_end == a else a
        cur_a, cur_b = neg_end, other_end
        for _ in range(80):
            probe = (cur_a * 3 + cur_b) / 4
            if upoly_eval(pt, probe) < 0:
                return probe
            if upoly_eval(h, probe) < 0:
                cur_a = probe
            else:
                cur_b = probe
    return None


# ---------------------------------------------------------------------------
# 3. High-Precision Complex Root Finding (Float64 + 70-digit Decimal Fallback)
# ---------------------------------------------------------------------------


def _polish_roots_float64(coeffs_asc: Sequence[float], roots: np.ndarray, iters: int = 8) -> np.ndarray:
    """Complex Newton-Raphson polishing on ascending coefficients."""
    n = len(coeffs_asc) - 1
    dcoeffs = [coeffs_asc[k] * k for k in range(1, n + 1)]
    out = np.array(roots, dtype=np.complex128)
    for idx in range(len(out)):
        z = complex(out[idx])
        for _ in range(iters):
            pv = 0j
            for c in reversed(coeffs_asc):
                pv = pv * z + c
            dpv = 0j
            for c in reversed(dcoeffs):
                dpv = dpv * z + c
            if abs(dpv) < 1e-300:
                break
            dz = pv / dpv
            z -= dz
            if abs(dz) <= 1e-15 * max(1.0, abs(z)):
                break
        out[idx] = z
    return out


def _dec_complex_mul(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _dec_complex_div(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    denom = b[0] * b[0] + b[1] * b[1]
    return ((a[0] * b[0] + a[1] * b[1]) / denom, (a[1] * b[0] - a[0] * b[1]) / denom)


def _dec_complex_abs(a: tuple[Decimal, Decimal]) -> Decimal:
    return (a[0] * a[0] + a[1] * a[1]).sqrt()


def _dec_complex_sqrt_upper(a: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    """Principal square root with Im(z) >= 0 (and Re(z) >= 0 if Im == 0)."""
    re, im = a
    r = _dec_complex_abs(a)
    two = Decimal(2)
    if im >= 0:
        u = ((r + re) / two).sqrt()
        v = ((r - re) / two).sqrt()
        return (u, v)
    u = ((r + re) / two).sqrt()
    v = ((r - re) / two).sqrt()
    return (-u, v)


def _aberth_ehrlich_decimal_roots(
    coeffs_asc: Sequence[Fraction],
    init_roots: np.ndarray | None = None,
    precision: int = 70,
    max_iters: int = 120,
) -> list[tuple[Decimal, Decimal]]:
    """Arbitrary-precision Aberth-Ehrlich simultaneous root finder in stdlib Decimal."""
    n = len(coeffs_asc) - 1
    if n <= 0:
        return []
    with localcontext() as ctx:
        ctx.prec = precision
        lc = Decimal(coeffs_asc[-1].numerator) / Decimal(coeffs_asc[-1].denominator)
        c_dec = [(Decimal(c.numerator) / Decimal(c.denominator)) / lc for c in coeffs_asc]
        dc_dec = [c_dec[k] * Decimal(k) for k in range(1, n + 1)]

        # Initialize roots from float64 roots (perturbed slightly if duplicate) or Cauchy circle
        zs: list[tuple[Decimal, Decimal]] = []
        if init_roots is not None and len(init_roots) == n:
            for k, r in enumerate(init_roots):
                re = Decimal(repr(float(r.real))) + Decimal(k + 1) * Decimal("1e-18")
                im = Decimal(repr(float(r.imag))) + Decimal(k + 3) * Decimal("1.3e-18")
                zs.append((re, im))
        else:
            rad = Decimal(1) + max(abs(c) for c in c_dec[:-1])
            for k in range(n):
                ang = 2.0 * math.pi * k / n + 0.13791
                zs.append((rad * Decimal(repr(math.cos(ang))), rad * Decimal(repr(math.sin(ang)))))

        tol = Decimal(10) ** (-(precision - 15))
        for _ in range(max_iters):
            max_step = Decimal(0)
            new_zs: list[tuple[Decimal, Decimal]] = []
            for i in range(n):
                zi = zs[i]
                # Horner eval p(zi) and p'(zi)
                pv = (Decimal(0), Decimal(0))
                for c in reversed(c_dec):
                    pv = (pv[0] * zi[0] - pv[1] * zi[1] + c, pv[0] * zi[1] + pv[1] * zi[0])
                dpv = (Decimal(0), Decimal(0))
                for c in reversed(dc_dec):
                    dpv = (dpv[0] * zi[0] - dpv[1] * zi[1] + c, dpv[0] * zi[1] + dpv[1] * zi[0])
                if _dec_complex_abs(pv) <= tol:
                    new_zs.append(zi)
                    continue
                if _dec_complex_abs(dpv) == 0:
                    new_zs.append((zi[0] + Decimal("1e-12"), zi[1] + Decimal("1e-12")))
                    continue
                newton = _dec_complex_div(pv, dpv)
                s_re = Decimal(0)
                s_im = Decimal(0)
                for j in range(n):
                    if j == i:
                        continue
                    diff = (zi[0] - zs[j][0], zi[1] - zs[j][1])
                    if _dec_complex_abs(diff) == 0:
                        diff = (Decimal("1e-20"), Decimal("1e-20"))
                    inv = _dec_complex_div((Decimal(1), Decimal(0)), diff)
                    s_re += inv[0]
                    s_im += inv[1]
                denom_ab = (
                    Decimal(1) - (newton[0] * s_re - newton[1] * s_im),
                    -(newton[0] * s_im + newton[1] * s_re),
                )
                if _dec_complex_abs(denom_ab) == 0:
                    step = newton
                else:
                    step = _dec_complex_div(newton, denom_ab)
                step_mag = _dec_complex_abs(step)
                if step_mag > max_step:
                    max_step = step_mag
                new_zs.append((zi[0] - step[0], zi[1] - step[1]))
            zs = new_zs
            if max_step <= tol:
                break
        return zs


# ---------------------------------------------------------------------------
# 4. Exact-Q Univariate SOS Gram Construction (Action 1)
# ---------------------------------------------------------------------------


def _project_univariate_gram_exact_affine(
    Q_init: Sequence[Sequence[Fraction]],
    target_coeffs: Sequence[Fraction],
) -> list[list[Fraction]]:
    """Exact-Q orthogonal projection of symmetric Q_init onto {Q : v(x)^T Q v(x) == target}."""
    m = len(Q_init)
    deg = 2 * (m - 1)
    target = [target_coeffs[k] if k < len(target_coeffs) else Fraction(0) for k in range(deg + 1)]
    Q = [[(Q_init[i][j] + Q_init[j][i]) / 2 for j in range(m)] for i in range(m)]

    # Group pairs (i, j) by anti-diagonal s = i + j
    for s in range(deg + 1):
        i_lo = max(0, s - (m - 1))
        i_hi = min(m - 1, s)
        count = i_hi - i_lo + 1
        cur_sum = Fraction(0)
        for i in range(i_lo, i_hi + 1):
            cur_sum += Q[i][s - i]
        delta = (target[s] - cur_sum) / count
        for i in range(i_lo, i_hi + 1):
            Q[i][s - i] += delta
    return Q


def _expand_univariate_gram_poly(Q: Sequence[Sequence[Fraction]]) -> list[Fraction]:
    m = len(Q)
    if m == 0:
        return []
    coeffs = [Fraction(0)] * (2 * m - 1)
    for i in range(m):
        for j in range(m):
            coeffs[i + j] += Q[i][j]
    return upoly_trim(coeffs)


def _rationalize_float_matrix(
    Q_flt: np.ndarray,
    max_den: int | None,
    snap_zero_tol: float = 1e-10,
) -> list[list[Fraction]]:
    m = Q_flt.shape[0]
    Q_sym = 0.5 * (Q_flt + Q_flt.T)
    out: list[list[Fraction]] = [[Fraction(0)] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            val = float(Q_sym[i, j])
            if max_den is not None and abs(val) < snap_zero_tol:
                q = Fraction(0)
            else:
                q = Fraction(val).limit_denominator(max_den) if max_den is not None else Fraction(val)
            out[i][j] = q
            out[j][i] = q
    return out


def _construct_strict_positive_univariate_gram(h: Sequence[Fraction]) -> list[list[Fraction]]:
    """Construct exact rational Q_h > 0 with v_h(x)^T Q_h v_h(x) === h(x) for h(x) > 0 on R."""
    ht = upoly_trim(h)
    deg = len(ht) - 1
    if deg == 0:
        return [[ht[0]]]
    if deg % 2 != 0 or ht[-1] <= 0:
        raise SosExactQOracleError("Strict positive Gram requires even degree and positive leading coeff.")
    d = deg // 2
    m = d + 1

    # 1. Fast analytic check: uniform affine projection of 0 (succeeds immediately on diagonal/simple polys!)
    zero_mat = [[Fraction(0)] * m for _ in range(m)]
    q_cand0 = _project_univariate_gram_exact_affine(zero_mat, ht)
    if exact_pivoted_ldlt(q_cand0)["is_psd"]:
        return q_cand0

    # 2. Compute exact dyadic delta > 0 such that h_delta(x) = h(x) - delta * sum_{k=0}^d x^{2k} > 0 on R
    diag_poly = [Fraction(1 if k % 2 == 0 else 0) for k in range(deg + 1)]
    # Safe initial upper bound: strictly less than both constant and leading coeffs
    min_end = min(ht[0], ht[-1])
    delta = min_end / 4
    h_delta = upoly_sub(ht, upoly_scale(diag_poly, delta))
    # Halve delta until Sturm proves h_delta has 0 real roots (always terminates because inf h / diag > 0)
    for _ in range(160):
        if len(h_delta) == deg + 1 and h_delta[-1] > 0 and h_delta[0] > 0:
            _, h_sf = upoly_split_square_and_squarefree(h_delta)
            if sturm_count_real_roots_all(h_sf) == 0:
                break
        delta /= 2
        h_delta = upoly_sub(ht, upoly_scale(diag_poly, delta))
    else:
        raise SosExactQOracleError("Failed to find positive interior margin delta for univariate polynomial.")

    # Use half of verified delta to remain deeply inside the interior
    delta /= 2
    h_delta = upoly_sub(ht, upoly_scale(diag_poly, delta))
    lc_delta = h_delta[-1]

    # 3. Fast path: float64 companion-matrix roots + Newton polishing
    coeffs_asc_flt = [float(c) for c in h_delta]
    raw_roots = np.roots(coeffs_asc_flt[::-1])
    roots = _polish_roots_float64(coeffs_asc_flt, raw_roots, iters=10)
    # Pair conjugate roots by taking the d roots with largest imaginary parts
    order = np.argsort(-roots.imag)
    upper_roots = roots[order[:d]]

    # Build A(x) + i B(x) = prod_{r in upper_roots} (x - r) in ascending powers
    poly_c = np.array([1.0 + 0.0j], dtype=np.complex128)
    for r in upper_roots:
        poly_c = np.convolve(poly_c, np.array([-r, 1.0 + 0.0j], dtype=np.complex128))
    a_vec = poly_c.real
    b_vec = poly_c.imag
    c_flt = float(lc_delta)
    d_flt = float(delta)
    Q_flt = c_flt * (np.outer(a_vec, a_vec) + np.outer(b_vec, b_vec)) + d_flt * np.eye(m)

    for max_den in (10, 100, 1000, 10_000, 10**6, 10**9, 10**12, None):
        Q_rat = _rationalize_float_matrix(Q_flt, max_den=max_den, snap_zero_tol=1e-11)
        Q_proj = _project_univariate_gram_exact_affine(Q_rat, ht)
        if exact_pivoted_ldlt(Q_proj)["is_psd"]:
            return Q_proj

    # 4. Guaranteed high-precision fallback: 70-digit Decimal Aberth-Ehrlich roots -> exact Fraction
    dec_roots = _aberth_ehrlich_decimal_roots(h_delta, init_roots=roots, precision=70, max_iters=140)
    dec_roots.sort(key=lambda z: -z[1])
    upper_dec = dec_roots[:d]
    with localcontext() as ctx:
        ctx.prec = 70
        poly_dec: list[tuple[Decimal, Decimal]] = [(Decimal(1), Decimal(0))]
        for r_re, r_im in upper_dec:
            nxt: list[tuple[Decimal, Decimal]] = [(Decimal(0), Decimal(0))] * (len(poly_dec) + 1)
            for idx, (cr, ci) in enumerate(poly_dec):
                # multiply by (-r)
                pr = -(cr * r_re - ci * r_im)
                pi = -(cr * r_im + ci * r_re)
                nxt[idx] = (nxt[idx][0] + pr, nxt[idx][1] + pi)
                # multiply by x
                nxt[idx + 1] = (nxt[idx + 1][0] + cr, nxt[idx + 1][1] + ci)
            poly_dec = nxt
        a_frac = [Fraction(re) for re, _ in poly_dec]
        b_frac = [Fraction(im) for _, im in poly_dec]

    Q_hp: list[list[Fraction]] = [[Fraction(0)] * m for _ in range(m)]
    for i in range(m):
        for j in range(m):
            Q_hp[i][j] = lc_delta * (a_frac[i] * a_frac[j] + b_frac[i] * b_frac[j])
        Q_hp[i][i] += delta
    Q_proj_hp = _project_univariate_gram_exact_affine(Q_hp, ht)
    if exact_pivoted_ldlt(Q_proj_hp)["is_psd"]:
        return Q_proj_hp

    raise SosExactQOracleError("Unable to certify exact-Q PSD Gram matrix for univariate polynomial.")


def _lift_univariate_gram_by_square_factor(
    Q_h: Sequence[Sequence[Fraction]],
    g: Sequence[Fraction],
) -> list[list[Fraction]]:
    """Given h(x) = v_h(x)^T Q_h v_h(x), construct exact Q = M_g Q_h M_g^T for g(x)^2 h(x)."""
    gt = upoly_trim(g)
    m_h = len(Q_h)
    deg_g = len(gt) - 1
    m = m_h + deg_g
    # M_g has shape (m, m_h) where (M_g^T v(x))_j = x^j * g(x) = sum_k g_k x^{j+k}
    M: list[list[Fraction]] = [[Fraction(0)] * m_h for _ in range(m)]
    for j in range(m_h):
        for k, gk in enumerate(gt):
            M[j + k][j] = gk

    # Temp = M @ Q_h (shape m x m_h)
    tmp: list[list[Fraction]] = [[Fraction(0)] * m_h for _ in range(m)]
    for i in range(m):
        for k in range(m_h):
            s = Fraction(0)
            for t in range(m_h):
                if M[i][t] != 0 and Q_h[t][k] != 0:
                    s += M[i][t] * Q_h[t][k]
            tmp[i][k] = s

    # Q = Temp @ M^T (shape m x m)
    Q: list[list[Fraction]] = [[Fraction(0)] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            s = Fraction(0)
            for k in range(m_h):
                if tmp[i][k] != 0 and M[j][k] != 0:
                    s += tmp[i][k] * M[j][k]
            Q[i][j] = s
            Q[j][i] = s
    return Q


def _extract_univariate_sos_terms_from_ldlt(
    ldlt: Mapping[str, Any],
) -> list[tuple[Fraction, list[Fraction]]]:
    """From exact pivoted P Q P^T = L D L^T, extract exact (D_k, q_k(x)) pairs."""
    perm: list[int] = ldlt["perm"]
    L: list[list[Fraction]] = ldlt["L"]
    D: list[Fraction] = ldlt["D"]
    m = len(perm)
    terms: list[tuple[Fraction, list[Fraction]]] = []
    for k in range(ldlt["rank"]):
        dk = D[k]
        if dk <= 0:
            continue
        qk = [Fraction(0)] * m
        for j in range(k, m):
            if L[j][k] != 0:
                qk[perm[j]] = L[j][k]
        terms.append((dk, upoly_trim(qk)))
    return terms


def _verify_univariate_sos_terms(
    target_coeffs: Sequence[Fraction],
    terms: Sequence[tuple[Fraction, Sequence[Fraction]]],
) -> tuple[bool, list[Fraction]]:
    """Independently expand sum_i D_i q_i(x)^2 and verify exact identity with target."""
    acc: list[Fraction] = []
    for dk, qk in terms:
        if dk < 0:
            return False, [Fraction(-1)]
        sq = upoly_mul(qk, qk)
        acc = upoly_add(acc, upoly_scale(sq, dk))
    residual = upoly_sub(acc, upoly_trim(target_coeffs))
    return (len(residual) == 0), residual


def compute_univariate_sos_witness(coeffs: Sequence[Fraction]) -> dict[str, Any]:
    """Core Action 1 solver: exact-Q SOS Gram + LDL^T certificate OR rational counterexample."""
    pt = upoly_trim(coeffs)
    deg = len(pt) - 1
    if deg > MAX_DEGREE:
        raise SosExactQOracleError(f"Univariate polynomial degree {deg} exceeds MAX_DEGREE ({MAX_DEGREE}).")

    # Zero polynomial
    if deg < 0:
        return {
            "is_sos": True,
            "is_globally_nonnegative": True,
            "verified": True,
            "degree": -1,
            "gram_dim": 1,
            "gram_matrix": [["0"]],
            "ldlt_perm": [0],
            "ldlt_L": [["1"]],
            "ldlt_D": ["0"],
            "gram_rank": 0,
            "gram_psd": True,
            "gram_pd": False,
            "sylvester_leading_minors": ["0"],
            "sos_terms": [],
            "exact_identity_residual": "0",
            "exact_sos_expansion_residual": "0",
            "exact_gram_residual_poly": [],
            "counterexample_x": None,
            "counterexample_value": None,
            "counterexample_verified": False,
        }

    # Check nonnegativity and extract exact counterexample if negative anywhere
    x_neg = find_exact_negative_point_univariate(pt)
    if x_neg is not None:
        val_neg = upoly_eval(pt, x_neg)
        if not (val_neg < 0):
            raise SosExactQOracleError("Internal counterexample verification failed.")
        return {
            "is_sos": False,
            "is_globally_nonnegative": False,
            "verified": True,
            "degree": deg,
            "gram_dim": None,
            "gram_matrix": None,
            "ldlt_perm": None,
            "ldlt_L": None,
            "ldlt_D": None,
            "gram_rank": None,
            "gram_psd": False,
            "gram_pd": False,
            "sylvester_leading_minors": None,
            "sos_terms": [],
            "exact_identity_residual": None,
            "exact_sos_expansion_residual": None,
            "counterexample_x": frac_str(x_neg),
            "counterexample_x_float": frac_float(x_neg),
            "counterexample_value": frac_str(val_neg),
            "counterexample_value_float": frac_float(val_neg),
            "counterexample_verified": True,
        }

    # Globally nonnegative! Factor p(x) = g(x)^2 * h(x), build strict Q_h > 0, lift Q = M_g Q_h M_g^T
    g, h = upoly_split_square_and_squarefree(pt)
    Q_h = _construct_strict_positive_univariate_gram(h)
    Q = _lift_univariate_gram_by_square_factor(Q_h, g)

    # Independent verification: exact pivoted LDL^T, exact Gram expansion, exact SOS square expansion
    ldlt = exact_pivoted_ldlt(Q)
    if not ldlt["is_psd"]:
        raise SosExactQOracleError("Constructed univariate Gram matrix failed exact-Q LDL^T check.")
    expanded_gram = _expand_univariate_gram_poly(Q)
    gram_res_poly = upoly_sub(expanded_gram, pt)
    sos_terms = _extract_univariate_sos_terms_from_ldlt(ldlt)
    sos_ok, sos_res_poly = _verify_univariate_sos_terms(pt, sos_terms)
    minors = exact_sylvester_leading_minors(Q)

    gram_res_norm = sum((abs(c) for c in gram_res_poly), Fraction(0))
    sos_res_norm = sum((abs(c) for c in sos_res_poly), Fraction(0))
    verified = bool(ldlt["is_psd"] and ldlt["reconstruction_exact"] and gram_res_norm == 0 and sos_ok and sos_res_norm == 0)
    if not verified:
        raise SosExactQOracleError("Univariate SOS certificate failed independent exact verification.")

    return {
        "is_sos": True,
        "is_globally_nonnegative": True,
        "verified": True,
        "degree": deg,
        "gram_dim": len(Q),
        "gram_matrix": [[frac_str(v) for v in row] for row in Q],
        "ldlt_perm": ldlt["perm"],
        "ldlt_L": [[frac_str(v) for v in row] for row in ldlt["L"]],
        "ldlt_D": [frac_str(v) for v in ldlt["D"]],
        "gram_rank": ldlt["rank"],
        "gram_psd": True,
        "gram_pd": ldlt["is_pd"],
        "ldlt_reconstruction_exact": ldlt["reconstruction_exact"],
        "sylvester_leading_minors": [frac_str(m_val) for m_val in minors],
        "square_factor_g": [frac_str(c) for c in g],
        "strict_positive_factor_h": [frac_str(c) for c in h],
        "sos_terms": [
            {"weight": frac_str(dk), "poly_coeffs": [frac_str(c) for c in qk]}
            for dk, qk in sos_terms
        ],
        "exact_identity_residual": frac_str(gram_res_norm),
        "exact_sos_expansion_residual": frac_str(sos_res_norm),
        "exact_gram_residual_poly": [frac_str(c) for c in gram_res_poly],
        "counterexample_x": None,
        "counterexample_value": None,
        "counterexample_verified": False,
    }


# ---------------------------------------------------------------------------
# 5. Exact-Q Multivariate Polynomials & Exact Half-Newton Polytope (Action 5)
# ---------------------------------------------------------------------------

ExpTuple = tuple[int, ...]
MPoly = dict[ExpTuple, Fraction]


def mpoly_clean(poly: Mapping[ExpTuple, Fraction]) -> MPoly:
    return {e: c for e, c in poly.items() if c != 0}


def mpoly_add(a: MPoly, b: MPoly) -> MPoly:
    out = dict(a)
    for e, c in b.items():
        nv = out.get(e, Fraction(0)) + c
        if nv == 0:
            out.pop(e, None)
        else:
            out[e] = nv
    return out


def mpoly_sub(a: MPoly, b: MPoly) -> MPoly:
    out = dict(a)
    for e, c in b.items():
        nv = out.get(e, Fraction(0)) - c
        if nv == 0:
            out.pop(e, None)
        else:
            out[e] = nv
    return out


def mpoly_mul(a: MPoly, b: MPoly) -> MPoly:
    out: MPoly = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            ec = tuple(x + y for x, y in zip(ea, eb))
            nv = out.get(ec, Fraction(0)) + ca * cb
            if nv == 0:
                out.pop(ec, None)
            else:
                out[ec] = nv
    return out


def mpoly_scale(a: MPoly, s: Fraction) -> MPoly:
    if s == 0:
        return {}
    return {e: c * s for e, c in a.items()}


def mpoly_eval(poly: MPoly, pt: Sequence[Fraction]) -> Fraction:
    total = Fraction(0)
    for exp, coeff in poly.items():
        term = coeff
        for xi, ei in zip(pt, exp):
            if ei:
                term *= xi**ei
        total += term
    return total


def mpoly_total_degree(poly: MPoly) -> int:
    if not poly:
        return -1
    return max(sum(e) for e in poly)


def enumerate_monomials_up_to_degree(num_vars: int, max_deg: int) -> list[ExpTuple]:
    """Enumerate all exponent tuples e in Z_{>=0}^{num_vars} with sum(e) <= max_deg."""
    res: list[ExpTuple] = []

    def _rec(var_idx: int, rem: int, cur: list[int]) -> None:
        if var_idx == num_vars - 1:
            for e in range(rem + 1):
                res.append(tuple(cur + [e]))
            return
        for e in range(rem + 1):
            cur.append(e)
            _rec(var_idx + 1, rem - e, cur)
            cur.pop()

    _rec(0, max_deg, [])
    res.sort(key=lambda e: (sum(e), e))
    return res


def _exact_phase1_simplex_convex_membership(
    vertices: Sequence[ExpTuple],
    query: ExpTuple,
) -> tuple[bool, list[Fraction] | None, tuple[list[Fraction], Fraction] | None]:
    """Exact-Q Phase-I Simplex (Bland's rule) deciding query in conv(vertices).

    Returns:
      - (True, weights, None) if query = sum_i weights[i] * vertices[i], weights >= 0, sum = 1.
      - (False, None, (w, tau)) if w^T v <= tau for all v in vertices AND w^T query > tau.
    """
    K = len(vertices)
    if K == 0:
        raise SosExactQOracleError("Empty vertex set in convex membership test.")
    n = len(query)
    if K == 1:
        if vertices[0] == query:
            return True, [Fraction(1)], None
        w = [Fraction(query[j] - vertices[0][j]) for j in range(n)]
        tau = sum(w[j] * vertices[0][j] for j in range(n))
        return False, None, (w, tau)

    # Check exact vertex hit first
    for idx, v in enumerate(vertices):
        if v == query:
            weights = [Fraction(1 if i == idx else 0) for i in range(K)]
            return True, weights, None

    # m = n + 1 equality rows: [v_0, ..., v_{K-1}; 1, ..., 1] lambda + I_m a = [query; 1]
    m = n + 1
    N = K + m
    # All coordinates of vertices and query are >= 0, and last entry is 1 > 0 -> b >= 0!
    b = [Fraction(query[r]) for r in range(n)] + [Fraction(1)]
    T: list[list[Fraction]] = [[Fraction(0)] * (N + 1) for _ in range(m + 1)]
    for r in range(m):
        for j in range(K):
            T[r][j] = Fraction(vertices[j][r]) if r < n else Fraction(1)
        T[r][K + r] = Fraction(1)
        T[r][N] = b[r]

    # Objective row m: sum_j T[m, j] x_j - obj = T[m, N], initialized by subtracting all constraint rows
    for j in range(K):
        T[m][j] = -sum(T[r][j] for r in range(m))
    for r in range(m):
        T[m][K + r] = Fraction(0)
    T[m][N] = -sum(b)

    basis = [K + r for r in range(m)]

    # Bland's rule pivot loop (guaranteed finite termination with zero cycling)
    max_pivots = 5000
    for _ in range(max_pivots):
        # Enter: smallest variable index with strictly negative reduced cost
        enter = -1
        for j in range(N):
            if T[m][j] < 0:
                enter = j
                break
        if enter < 0:
            break

        # Leave: minimum ratio test, tie-break by smallest basis variable index (Bland's rule)
        leave_row = -1
        best_ratio: Fraction | None = None
        for r in range(m):
            a_re = T[r][enter]
            if a_re > 0:
                ratio = T[r][N] / a_re
                if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[r] < basis[leave_row]):
                    best_ratio = ratio
                    leave_row = r
        if leave_row < 0:
            raise SosExactQOracleError("Unbounded Phase-I Simplex tableau (unexpected).")

        piv = T[leave_row][enter]
        inv_piv = Fraction(1) / piv
        T[leave_row] = [val * inv_piv for val in T[leave_row]]
        for r in range(m + 1):
            if r != leave_row and T[r][enter] != 0:
                factor = T[r][enter]
                T[r] = [T[r][c] - factor * T[leave_row][c] for c in range(N + 1)]
        basis[leave_row] = enter

    obj_opt = -T[m][N]
    if obj_opt == 0:
        weights = [Fraction(0)] * K
        for r, var_idx in enumerate(basis):
            if var_idx < K:
                weights[var_idx] = T[r][N]
        # Independent exact verification
        if sum(weights) != 1 or any(w < 0 for w in weights):
            raise SosExactQOracleError("Internal Simplex convex weight verification failed.")
        for d_idx in range(n):
            if sum(weights[j] * vertices[j][d_idx] for j in range(K)) != query[d_idx]:
                raise SosExactQOracleError("Internal Simplex convex combination identity failed.")
        return True, weights, None

    # Extract exact dual separating hyperplane from artificial reduced costs:
    # u_r = T[m, K + r] - 1, -u = (w, -tau) => w_j = -u_j, tau = u_n
    u = [T[m][K + r] - Fraction(1) for r in range(m)]
    w = [-u[j] for j in range(n)]
    tau = u[n]
    # Independent exact verification of separation
    for v in vertices:
        if sum(w[j] * v[j] for j in range(n)) > tau:
            raise SosExactQOracleError("Internal Simplex dual separator verification failed on vertex.")
    if not (sum(w[j] * query[j] for j in range(n)) > tau):
        raise SosExactQOracleError("Internal Simplex dual separator verification failed on query.")
    return False, None, (w, tau)


def _cross_2d(o: ExpTuple, a: ExpTuple, b: ExpTuple) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull_2d_exact(points: Sequence[ExpTuple]) -> list[ExpTuple]:
    """Exact integer Andrew's monotone chain 2D convex hull (CCW extreme vertices only)."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts
    lower: list[ExpTuple] = []
    for p in pts:
        while len(lower) >= 2 and _cross_2d(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[ExpTuple] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross_2d(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return hull


def _point_in_hull_2d_exact(hull: Sequence[ExpTuple], q: ExpTuple) -> bool:
    """Exact integer point-in-convex-polygon test (inclusive of boundary)."""
    k = len(hull)
    if k == 0:
        return False
    if k == 1:
        return q == hull[0]
    if k == 2:
        a, b = hull[0], hull[1]
        if _cross_2d(a, b, q) != 0:
            return False
        return (
            min(a[0], b[0]) <= q[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= q[1] <= max(a[1], b[1])
        )
    for i in range(k):
        a = hull[i]
        b = hull[(i + 1) % k]
        if _cross_2d(a, b, q) < 0:
            return False
    return True


def _hull_2d_halfspaces(hull: Sequence[ExpTuple]) -> list[dict[str, Any]]:
    """Return exact integer half-space inequalities a*x + b*y <= c for 2D convex hull."""
    k = len(hull)
    if k < 2:
        return []
    spaces: list[dict[str, Any]] = []
    edges = [(hull[i], hull[(i + 1) % k]) for i in range(k)] if k >= 3 else [(hull[0], hull[1]), (hull[1], hull[0])]
    for p1, p2 in edges:
        # CCW edge p1->p2: interior satisfies (p2-p1) x (q-p1) >= 0 <=> (p2.y - p1.y)*x - (p2.x - p1.x)*y <= rhs
        a = p2[1] - p1[1]
        b = -(p2[0] - p1[0])
        c = a * p1[0] + b * p1[1]
        g = math.gcd(math.gcd(abs(a), abs(b)), abs(c))
        if g > 1:
            a //= g
            b //= g
            c //= g
        spaces.append({"normal": [a, b], "rhs": c})
    return spaces


def compute_newton_polytope_pruning(
    poly: MPoly,
    num_vars: int,
    *,
    include_constant: bool = False,
    include_witnesses: bool = True,
) -> dict[str, Any]:
    """Core Action 5: exact 1D/2D/nD half-Newton polytope (1/2) conv(supp(p)) cap Z_{>=0}^n."""
    cleaned = mpoly_clean(poly)
    if num_vars < 1 or num_vars > MAX_VARS:
        raise SosExactQOracleError(f"num_vars={num_vars} out of bounds [1, {MAX_VARS}].")
    if not cleaned:
        return {
            "num_vars": num_vars,
            "total_degree": -1,
            "half_degree": 0,
            "support_size": 0,
            "extreme_vertices": [],
            "all_extreme_vertices_even": True,
            "all_extreme_coeffs_positive": True,
            "full_basis_count": 1,
            "pruned_basis_count": 0,
            "pruned_out_count": 1,
            "pruning_ratio": 1.0,
            "pruned_monomials": [],
            "hull_halfspaces_2d": None,
            "membership_method": "empty_polynomial",
        }

    total_deg = mpoly_total_degree(cleaned)
    if total_deg > MAX_DEGREE:
        raise SosExactQOracleError(f"Polynomial total degree {total_deg} exceeds MAX_DEGREE ({MAX_DEGREE}).")

    supp = sorted(cleaned.keys())
    if include_constant:
        zero_exp = tuple([0] * num_vars)
        if zero_exp not in supp:
            supp = sorted(supp + [zero_exp])

    half_deg = total_deg // 2
    full_basis_count = math.comb(num_vars + half_deg, num_vars)

    # Bounding box + total degree range of conv(supp)
    min_coords = [min(e[j] for e in supp) for j in range(num_vars)]
    max_coords = [max(e[j] for e in supp) for j in range(num_vars)]
    min_sum = min(sum(e) for e in supp)
    max_sum = max(sum(e) for e in supp)

    # Enumerate bounding-box lattice candidates alpha such that 2*alpha is in box and sum range
    lo_a = [(min_coords[j] + 1) // 2 for j in range(num_vars)]
    hi_a = [max_coords[j] // 2 for j in range(num_vars)]
    lo_sum_a = (min_sum + 1) // 2
    hi_sum_a = max_sum // 2

    candidates: list[ExpTuple] = []

    def _gen_cands(idx: int, cur_sum: int, cur: list[int]) -> None:
        if len(candidates) > MAX_NEWTON_CANDIDATES:
            raise SosExactQOracleError(
                f"Newton polytope candidate lattice exceeds MAX_NEWTON_CANDIDATES ({MAX_NEWTON_CANDIDATES})."
            )
        if idx == num_vars:
            if lo_sum_a <= cur_sum <= hi_sum_a:
                candidates.append(tuple(cur))
            return
        max_rem_sum = sum(hi_a[idx + 1 :])
        min_rem_sum = sum(lo_a[idx + 1 :])
        for val in range(lo_a[idx], hi_a[idx] + 1):
            ns = cur_sum + val
            if ns + min_rem_sum > hi_sum_a:
                break
            if ns + max_rem_sum < lo_sum_a:
                continue
            cur.append(val)
            _gen_cands(idx + 1, ns, cur)
            cur.pop()

    _gen_cands(0, 0, [])
    candidates.sort(key=lambda e: (sum(e), e))

    pruned: list[ExpTuple] = []
    extreme_vertices: list[ExpTuple] = []
    halfspaces_2d: list[dict[str, Any]] | None = None
    sample_witnesses: list[dict[str, Any]] = []
    method = ""

    if num_vars == 1:
        method = "exact_1d_interval"
        lo_v, hi_v = supp[0], supp[-1]
        extreme_vertices = [lo_v] if lo_v == hi_v else [lo_v, hi_v]
        for a in candidates:
            if lo_v[0] <= 2 * a[0] <= hi_v[0]:
                pruned.append(a)
    elif num_vars == 2:
        method = "exact_2d_integer_monotone_chain_hull"
        extreme_vertices = _convex_hull_2d_exact(supp)
        halfspaces_2d = _hull_2d_halfspaces(extreme_vertices)
        for a in candidates:
            q = (2 * a[0], 2 * a[1])
            if _point_in_hull_2d_exact(extreme_vertices, q):
                pruned.append(a)
    else:
        method = "exact_nd_rational_phase1_simplex_bland"
        # First compute exact extreme vertices of conv(supp)
        if len(supp) <= 2:
            extreme_vertices = list(supp)
        else:
            extreme_vertices = []
            for idx, s_pt in enumerate(supp):
                others = [supp[j] for j in range(len(supp)) if j != idx]
                inside, _, _ = _exact_phase1_simplex_convex_membership(others, s_pt)
                if not inside:
                    extreme_vertices.append(s_pt)
        cached_seps: list[tuple[list[Fraction], Fraction]] = []
        for a in candidates:
            q = tuple(2 * x for x in a)
            # Fast O(n) exact rejection via previously discovered separating hyperplanes
            rejected_cached = False
            for w_sep, tau_sep in cached_seps:
                if sum(w_sep[j] * q[j] for j in range(num_vars)) > tau_sep:
                    rejected_cached = True
                    break
            if rejected_cached:
                continue
            inside, weights, sep = _exact_phase1_simplex_convex_membership(extreme_vertices, q)
            if inside:
                pruned.append(a)
                if include_witnesses and len(sample_witnesses) < 16 and weights is not None:
                    sample_witnesses.append({
                        "monomial": list(a),
                        "doubled_point": list(q),
                        "convex_weights": [
                            {"vertex": list(extreme_vertices[i]), "weight": frac_str(weights[i])}
                            for i in range(len(extreme_vertices))
                            if weights[i] != 0
                        ],
                    })
            elif sep is not None:
                cached_seps.append(sep)

    # Check exact Reznick necessary conditions on original support extreme vertices
    orig_extremes = [v for v in extreme_vertices if v in cleaned]
    all_even = all(all(coord % 2 == 0 for coord in v) for v in orig_extremes)
    all_pos = all(cleaned[v] > 0 for v in orig_extremes)
    pruned_out = max(0, full_basis_count - len(pruned))
    pruning_ratio = (float(pruned_out) / float(full_basis_count)) if full_basis_count > 0 else 0.0

    return {
        "num_vars": num_vars,
        "total_degree": total_deg,
        "half_degree": half_deg,
        "support_size": len(cleaned),
        "extreme_vertices": [list(v) for v in extreme_vertices],
        "all_extreme_vertices_even": all_even,
        "all_extreme_coeffs_positive": all_pos,
        "full_basis_count": full_basis_count,
        "pruned_basis_count": len(pruned),
        "pruned_out_count": pruned_out,
        "pruning_ratio": pruning_ratio,
        "pruned_monomials": [list(a) for a in pruned],
        "hull_halfspaces_2d": halfspaces_2d,
        "sample_convex_witnesses": sample_witnesses if include_witnesses else [],
        "membership_method": method,
    }


# ---------------------------------------------------------------------------
# 6. Exact-Q Multivariate Gram Verification, Synthesis & Refutation (Action 2)
# ---------------------------------------------------------------------------


def _build_exponent_groups(basis: Sequence[ExpTuple]) -> dict[ExpTuple, list[tuple[int, int]]]:
    groups: dict[ExpTuple, list[tuple[int, int]]] = {}
    m = len(basis)
    for i in range(m):
        ai = basis[i]
        for j in range(m):
            aj = basis[j]
            s = tuple(x + y for x, y in zip(ai, aj))
            groups.setdefault(s, []).append((i, j))
    return groups


def _expand_multivariate_gram(basis: Sequence[ExpTuple], Q: Sequence[Sequence[Fraction]]) -> MPoly:
    m = len(basis)
    out: MPoly = {}
    for i in range(m):
        ai = basis[i]
        for j in range(m):
            qij = Q[i][j]
            if qij == 0:
                continue
            s = tuple(x + y for x, y in zip(ai, basis[j]))
            nv = out.get(s, Fraction(0)) + qij
            if nv == 0:
                out.pop(s, None)
            else:
                out[s] = nv
    return out


def _project_multivariate_affine_exact(
    Q_init: Sequence[Sequence[Fraction]],
    groups: Mapping[ExpTuple, list[tuple[int, int]]],
    poly: MPoly,
) -> list[list[Fraction]]:
    m = len(Q_init)
    Q = [[(Q_init[i][j] + Q_init[j][i]) / 2 for j in range(m)] for i in range(m)]
    for exp, pairs in groups.items():
        target = poly.get(exp, Fraction(0))
        cur = sum((Q[i][j] for i, j in pairs), Fraction(0))
        delta = (target - cur) / len(pairs)
        for i, j in pairs:
            Q[i][j] += delta
    return Q


def _project_multivariate_affine_float(
    X: np.ndarray,
    group_indices: Sequence[tuple[np.ndarray, np.ndarray, float, int]],
) -> np.ndarray:
    Y = 0.5 * (X + X.T)
    for rows, cols, target, cnt in group_indices:
        cur = float(np.sum(Y[rows, cols]))
        delta = (target - cur) / cnt
        Y[rows, cols] += delta
    return 0.5 * (Y + Y.T)


def _project_psd_float(X: np.ndarray) -> np.ndarray:
    S = 0.5 * (X + X.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    pos = np.maximum(eigvals, 0.0)
    res = (eigvecs * pos) @ eigvecs.T
    return 0.5 * (res + res.T)


def _exact_facial_reduction_multivariate(
    poly: MPoly,
    basis: Sequence[ExpTuple],
) -> dict[str, Any]:
    """Exact iterative zero-diagonal facial reduction over Q.

    Proves which basis monomials MUST have identically zero rows/columns in ANY
    PSD Gram matrix, and detects immediate algebraic infeasibility (e.g. Motzkin!).
    """
    active = list(range(len(basis)))
    eliminated: list[dict[str, Any]] = []

    while True:
        sub_basis = [basis[i] for i in active]
        groups = _build_exponent_groups(sub_basis)
        changed = False
        to_remove: list[int] = []
        for local_idx, orig_idx in enumerate(active):
            double_exp = tuple(2 * x for x in basis[orig_idx])
            pairs = groups.get(double_exp, [])
            if len(pairs) == 1 and pairs[0] == (local_idx, local_idx):
                c_val = poly.get(double_exp, Fraction(0))
                if c_val < 0:
                    return {
                        "feasible": False,
                        "reason": (
                            f"After exact zero-diagonal facial reduction, monomial {list(basis[orig_idx])} "
                            f"uniquely realizes exponent {list(double_exp)} with negative coefficient "
                            f"{frac_str(c_val)}, forcing Gram diagonal Q_ii = {frac_str(c_val)} < 0."
                        ),
                        "active_indices": active,
                        "eliminated_steps": eliminated,
                        "forced_negative_monomial": list(basis[orig_idx]),
                        "forced_negative_exponent": list(double_exp),
                        "forced_negative_coeff": frac_str(c_val),
                    }
                if c_val == 0:
                    to_remove.append(orig_idx)
                    eliminated.append({
                        "monomial": list(basis[orig_idx]),
                        "doubled_exponent": list(double_exp),
                        "reason": "unique_diagonal_zero_coeff_forces_zero_row_col",
                    })
                    changed = True
        if not changed:
            break
        rem_set = set(to_remove)
        active = [idx for idx in active if idx not in rem_set]

    # Verify all terms of poly are still covered by active x active
    active_basis = [basis[i] for i in active]
    active_groups = _build_exponent_groups(active_basis)
    uncovered = [e for e in poly if e not in active_groups]
    if uncovered:
        e0 = sorted(uncovered)[0]
        return {
            "feasible": False,
            "reason": (
                f"Polynomial term exponent {list(e0)} (coeff {frac_str(poly[e0])}) cannot be realized "
                f"by any pair of surviving basis monomials after exact facial reduction."
            ),
            "active_indices": active,
            "eliminated_steps": eliminated,
            "uncovered_exponents": [list(e) for e in sorted(uncovered)],
        }

    return {
        "feasible": True,
        "active_indices": active,
        "eliminated_steps": eliminated,
    }


def _build_exact_dual_moment_matrix(
    basis: Sequence[ExpTuple],
    moments: Mapping[ExpTuple, Fraction],
) -> list[list[Fraction]]:
    m = len(basis)
    M: list[list[Fraction]] = [[Fraction(0)] * m for _ in range(m)]
    for i in range(m):
        ai = basis[i]
        for j in range(m):
            s = tuple(x + y for x, y in zip(ai, basis[j]))
            M[i][j] = moments.get(s, Fraction(0))
    return M


def _verify_dual_moment_refutation(
    poly: MPoly,
    basis: Sequence[ExpTuple],
    moments: Mapping[ExpTuple, Fraction],
) -> dict[str, Any]:
    """Independently verify M(y) >= 0 (exact pivoted LDL^T) AND <M(y), Q> = sum y_b c_b < 0."""
    M = _build_exact_dual_moment_matrix(basis, moments)
    ldlt = exact_pivoted_ldlt(M)
    linear_val = sum((moments.get(e, Fraction(0)) * c for e, c in poly.items()), Fraction(0))
    valid = bool(ldlt["is_psd"] and linear_val < 0)
    return {
        "valid": valid,
        "moment_matrix_psd": ldlt["is_psd"],
        "moment_matrix_rank": ldlt["rank"],
        "linear_functional_value": frac_str(linear_val),
        "linear_functional_value_float": frac_float(linear_val),
        "moments": {",".join(str(x) for x in e): frac_str(v) for e, v in sorted(moments.items()) if v != 0},
        "moment_matrix": [[frac_str(v) for v in row] for row in M],
    }


def _synthesize_empirical_pd_moments(
    basis: Sequence[ExpTuple],
    num_vars: int,
) -> dict[ExpTuple, Fraction]:
    """Build exact-Q PSD moment vector y_beta = sum_s (x^{(s)})^beta from deterministic lattice samples."""
    m = len(basis)
    exps_needed: set[ExpTuple] = set()
    for i in range(m):
        for j in range(m):
            exps_needed.add(tuple(a + b for a, b in zip(basis[i], basis[j])))

    rng = np.random.default_rng(20264781)
    n_samples = max(2 * m + 6, 20)
    moments: dict[ExpTuple, Fraction] = {e: Fraction(0) for e in exps_needed}
    for s_idx in range(n_samples):
        if s_idx == 0:
            pt = [Fraction(0)] * num_vars
        else:
            pt = [Fraction(int(v), 3) for v in rng.integers(-4, 5, size=num_vars)]
        for e in exps_needed:
            val = Fraction(1)
            for xi, ei in zip(pt, e):
                if ei:
                    val *= xi**ei
            moments[e] += val
    return moments


def _peyrl_parrilo_rational_kernel_project(
    Q_num: np.ndarray,
    sub_basis: Sequence[ExpTuple],
    groups: Mapping[ExpTuple, list[tuple[int, int]]],
    poly: MPoly,
) -> list[list[Fraction]] | None:
    """Peyrl-Parrilo (2008) exact-Q rational kernel facial projection for boundary PSD Gram matrices."""
    m = len(sub_basis)
    S = 0.5 * (Q_num + Q_num.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    max_eig = max(1.0, float(np.max(eigvals)))

    for tol in (1e-6, 1e-5, 1e-8, 1e-4):
        null_cols = [j for j in range(m) if eigvals[j] <= tol * max_eig]
        if not null_cols or len(null_cols) >= m:
            continue
        # Compute numerical RREF of N^T (shape k x m) and rationalize pivot rows
        N_mat = eigvecs[:, null_cols].T.copy()
        k_null = N_mat.shape[0]
        row = 0
        for col in range(m):
            if row >= k_null:
                break
            piv = row + int(np.argmax(np.abs(N_mat[row:, col])))
            if abs(N_mat[piv, col]) < 1e-6:
                continue
            if piv != row:
                N_mat[[row, piv]] = N_mat[[piv, row]]
            N_mat[row] /= N_mat[row, col]
            for r in range(k_null):
                if r != row:
                    N_mat[r] -= N_mat[r, col] * N_mat[row]
            row += 1

        for max_den in (12, 100, 1000, 10**5):
            N_rat: list[list[Fraction]] = []
            for r in range(row):
                rr: list[Fraction] = []
                for c in range(m):
                    v = float(N_mat[r, c])
                    if abs(v) < 1e-6:
                        rr.append(Fraction(0))
                    else:
                        rr.append(Fraction(v).limit_denominator(max_den))
                if any(x != 0 for x in rr):
                    N_rat.append(rr)
            if not N_rat:
                continue
            # Exact-Q basis K (columns are basis vectors of ker(N_rat))
            ker_vecs = exact_nullspace_basis(N_rat)
            r_dim = len(ker_vecs)
            if r_dim == 0 or r_dim >= m:
                continue
            # K has shape m x r_dim
            K_mat = [[ker_vecs[c][i] for c in range(r_dim)] for i in range(m)]
            K_flt = np.array([[float(K_mat[i][c]) for c in range(r_dim)] for i in range(m)], dtype=np.float64)
            # Compute numerical reduced Gram Q_tilde_num = K^+ Q_num (K^+)^T
            K_pinv = np.linalg.pinv(K_flt)
            Qt_num = 0.5 * (K_pinv @ S @ K_pinv.T + (K_pinv @ S @ K_pinv.T).T)
            Qt_rat = _rationalize_float_matrix(Qt_num, max_den=max(1000, max_den * 10), snap_zero_tol=1e-9)

            # Build exact linear system M_red * delta_sym = residual for Q = K (Qt_rat + Delta) K^T
            # Parameterize upper triangle of r_dim x r_dim symmetric matrix (num_vars_sym = r*(r+1)/2)
            sym_pairs: list[tuple[int, int]] = []
            for a in range(r_dim):
                for b in range(a, r_dim):
                    sym_pairs.append((a, b))
            n_sym = len(sym_pairs)

            # Compute current K Qt_rat K^T
            K_Qt = [
                [sum(K_mat[i][a] * Qt_rat[a][b] for a in range(r_dim)) for b in range(r_dim)]
                for i in range(m)
            ]
            Q_cur = [
                [sum(K_Qt[i][b] * K_mat[j][b] for b in range(r_dim)) for j in range(m)]
                for i in range(m)
            ]

            exps_ordered = sorted(groups.keys())
            A_sys: list[list[Fraction]] = []
            b_sys: list[Fraction] = []
            for exp in exps_ordered:
                pairs = groups[exp]
                cur_val = sum((Q_cur[i][j] for i, j in pairs), Fraction(0))
                rhs = poly.get(exp, Fraction(0)) - cur_val
                row_coeffs: list[Fraction] = []
                for a, b in sym_pairs:
                    if a == b:
                        coeff = sum((K_mat[i][a] * K_mat[j][a] for i, j in pairs), Fraction(0))
                    else:
                        coeff = sum((K_mat[i][a] * K_mat[j][b] + K_mat[i][b] * K_mat[j][a] for i, j in pairs), Fraction(0))
                    row_coeffs.append(coeff)
                A_sys.append(row_coeffs)
                b_sys.append(rhs)

            delta_vec = exact_min_norm_solution(A_sys, b_sys)
            if delta_vec is None:
                continue

            Qt_final = [[Qt_rat[a][b] for b in range(r_dim)] for a in range(r_dim)]
            for idx_s, (a, b) in enumerate(sym_pairs):
                Qt_final[a][b] += delta_vec[idx_s]
                if a != b:
                    Qt_final[b][a] += delta_vec[idx_s]

            if not exact_pivoted_ldlt(Qt_final)["is_psd"]:
                continue

            # Lift Q_final = K Qt_final K^T
            K_Qtf = [
                [sum(K_mat[i][a] * Qt_final[a][b] for a in range(r_dim)) for b in range(r_dim)]
                for i in range(m)
            ]
            Q_final = [
                [sum(K_Qtf[i][b] * K_mat[j][b] for b in range(r_dim)) for j in range(m)]
                for i in range(m)
            ]
            if exact_pivoted_ldlt(Q_final)["is_psd"]:
                if _expand_multivariate_gram(sub_basis, Q_final) == poly:
                    return Q_final
    return None


def _run_alternating_projections_multivariate(
    poly: MPoly,
    sub_basis: Sequence[ExpTuple],
    max_iters: int = MAX_AP_ITERS,
    *,
    feas_tol: float = 1e-11,
    skip_dykstra: bool = False,
) -> dict[str, Any]:
    """Run Douglas-Rachford + Dykstra alternating projections on A cap S_+^m."""
    m = len(sub_basis)
    groups = _build_exponent_groups(sub_basis)
    group_indices: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    for exp, pairs in groups.items():
        rows = np.array([i for i, _ in pairs], dtype=np.int64)
        cols = np.array([j for _, j in pairs], dtype=np.int64)
        target = float(poly.get(exp, Fraction(0)))
        group_indices.append((rows, cols, target, len(pairs)))

    scale_p = max(1.0, sum(abs(float(c)) for c in poly.values()))
    tau = scale_p / max(1, m)

    # 1. Douglas-Rachford splitting starting from centered interior tau * I
    Z = tau * np.eye(m, dtype=np.float64)
    rho = 1.35
    best_Y = np.zeros((m, m), dtype=np.float64)
    best_gap = float("inf")
    converged_feasible = False

    for it in range(max_iters):
        Y = _project_multivariate_affine_float(Z, group_indices)
        X = _project_psd_float(2.0 * Y - Z)
        diff = X - Y
        gap = float(np.linalg.norm(diff, "fro"))
        denom_scale = max(1.0, float(np.linalg.norm(Y, "fro")))
        if gap < best_gap:
            best_gap = gap
            best_Y = Y.copy()
        if gap <= feas_tol * denom_scale:
            converged_feasible = True
            best_Y = Y
            break
        Z = Z + rho * diff

    if converged_feasible:
        return {
            "status": "feasible_numerical",
            "Q_num": best_Y,
            "gap": best_gap,
            "solver": "douglas_rachford",
        }
    if skip_dykstra:
        return {
            "status": "infeasible_numerical",
            "V_sep": np.zeros((m, m), dtype=np.float64),
            "X_near": best_Y,
            "Y_near": best_Y,
            "gap": best_gap,
            "solver": "douglas_rachford_fast_probe",
        }

    # 2. Dykstra's projection algorithm (provably converges to exact nearest pair (X*, Y*) even if infeasible!)
    X = np.zeros((m, m), dtype=np.float64)
    P_inc = np.zeros((m, m), dtype=np.float64)
    Q_inc = np.zeros((m, m), dtype=np.float64)
    prev_V = np.zeros((m, m), dtype=np.float64)

    for it in range(max_iters):
        Y = _project_multivariate_affine_float(X + P_inc, group_indices)
        P_inc = X + P_inc - Y
        X = _project_psd_float(Y + Q_inc)
        Q_inc = Y + Q_inc - X
        V = X - Y
        gap = float(np.linalg.norm(V, "fro"))
        denom_scale = max(1.0, float(np.linalg.norm(Y, "fro")))
        if gap <= 1e-9 * denom_scale:
            return {
                "status": "feasible_numerical",
                "Q_num": Y,
                "gap": gap,
                "solver": "dykstra",
            }
        if it >= 30 and it % 10 == 0:
            v_delta = float(np.linalg.norm(V - prev_V, "fro"))
            if v_delta <= 1e-11 * max(1.0, gap) and gap > 1e-6:
                return {
                    "status": "infeasible_numerical",
                    "V_sep": V,
                    "X_near": X,
                    "Y_near": Y,
                    "gap": gap,
                    "solver": "dykstra_separating_hyperplane",
                }
        prev_V = V

    V_final = X - Y
    gap_final = float(np.linalg.norm(V_final, "fro"))
    if gap_final <= 1e-7 * max(1.0, float(np.linalg.norm(Y, "fro"))):
        return {
            "status": "feasible_numerical",
            "Q_num": Y,
            "gap": gap_final,
            "solver": "dykstra",
        }
    return {
        "status": "infeasible_numerical",
        "V_sep": V_final,
        "X_near": X,
        "Y_near": Y,
        "gap": gap_final,
        "solver": "dykstra_separating_hyperplane",
    }


def _extract_multivariate_sos_terms(
    basis: Sequence[ExpTuple],
    ldlt: Mapping[str, Any],
) -> list[tuple[Fraction, MPoly]]:
    perm: list[int] = ldlt["perm"]
    L: list[list[Fraction]] = ldlt["L"]
    D: list[Fraction] = ldlt["D"]
    m = len(basis)
    terms: list[tuple[Fraction, MPoly]] = []
    for k in range(ldlt["rank"]):
        dk = D[k]
        if dk <= 0:
            continue
        qk: MPoly = {}
        for j in range(k, m):
            ljk = L[j][k]
            if ljk != 0:
                exp = basis[perm[j]]
                qk[exp] = qk.get(exp, Fraction(0)) + ljk
        qk = mpoly_clean(qk)
        if qk:
            terms.append((dk, qk))
    return terms


def _verify_multivariate_sos_terms(
    target: MPoly,
    terms: Sequence[tuple[Fraction, MPoly]],
) -> tuple[bool, MPoly]:
    acc: MPoly = {}
    for dk, qk in terms:
        if dk < 0:
            return False, {tuple(): Fraction(-1)}
        sq = mpoly_mul(qk, qk)
        acc = mpoly_add(acc, mpoly_scale(sq, dk))
    res = mpoly_sub(acc, target)
    return (len(res) == 0), res


def verify_candidate_multivariate_gram(
    poly: MPoly,
    num_vars: int,
    basis: Sequence[ExpTuple],
    Q: Sequence[Sequence[Fraction]],
) -> dict[str, Any]:
    """Independently verify candidate Gram matrix Q: symmetry, exact identity, and exact-Q PSD."""
    m = len(basis)
    if len(Q) != m or any(len(row) != m for row in Q):
        raise SosExactQOracleError(f"Gram matrix shape does not match basis size {m}.")

    is_sym, max_asym = exact_matrix_symmetry_check(Q)
    expanded = _expand_multivariate_gram(basis, Q)
    residual_poly = mpoly_sub(expanded, poly)
    res_l1 = sum((abs(c) for c in residual_poly.values()), Fraction(0))
    identity_exact = (res_l1 == 0)

    ldlt = exact_pivoted_ldlt(Q)
    minors = exact_sylvester_leading_minors(Q) if is_sym else []

    sos_terms_out: list[dict[str, Any]] = []
    sos_exp_res_l1 = Fraction(0)
    sos_exp_exact = False
    if is_sym and ldlt["is_psd"] and identity_exact:
        sos_terms = _extract_multivariate_sos_terms(basis, ldlt)
        sos_exp_exact, sos_res = _verify_multivariate_sos_terms(poly, sos_terms)
        sos_exp_res_l1 = sum((abs(c) for c in sos_res.values()), Fraction(0))
        sos_terms_out = [
            {
                "weight": frac_str(dk),
                "poly_terms": [{"exp": list(e), "coeff": frac_str(c)} for e, c in sorted(qk.items())],
            }
            for dk, qk in sos_terms
        ]

    verified = bool(is_sym and identity_exact and ldlt["is_psd"] and ldlt["reconstruction_exact"] and sos_exp_exact)
    neg_w = ldlt.get("negative_witness")
    neg_qval = ldlt.get("negative_quadratic_value")

    return {
        "mode": "verify_candidate",
        "num_vars": num_vars,
        "basis_size": m,
        "basis": [list(e) for e in basis],
        "is_sos": verified,
        "verified": verified,
        "gram_symmetric": is_sym,
        "max_asymmetry": frac_str(max_asym),
        "identity_exact": identity_exact,
        "exact_identity_residual": frac_str(res_l1),
        "mismatched_terms": [
            {"exp": list(e), "residual": frac_str(c)} for e, c in sorted(residual_poly.items())[:16]
        ],
        "gram_psd": bool(ldlt["is_psd"]),
        "gram_pd": bool(ldlt["is_pd"]),
        "gram_rank": ldlt["rank"],
        "ldlt_perm": ldlt["perm"],
        "ldlt_D": [frac_str(v) for v in ldlt["D"]],
        "ldlt_reconstruction_exact": bool(ldlt["reconstruction_exact"]),
        "sylvester_leading_minors": [frac_str(v) for v in minors],
        "negative_curvature_witness": [frac_str(v) for v in neg_w] if neg_w is not None else None,
        "negative_curvature_value": frac_str(neg_qval) if neg_qval is not None else None,
        "sos_terms": sos_terms_out,
        "exact_sos_expansion_residual": frac_str(sos_exp_res_l1) if verified else None,
        "gram_matrix": [[frac_str(v) for v in row] for row in Q],
    }


def _embed_sub_gram(full_m: int, active_indices: Sequence[int], Q_sub: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    Q_full = [[Fraction(0)] * full_m for _ in range(full_m)]
    for li, oi in enumerate(active_indices):
        for lj, oj in enumerate(active_indices):
            Q_full[oi][oj] = Q_sub[li][lj]
    return Q_full


def _attempt_dual_refutation_from_V(
    poly: MPoly,
    num_vars: int,
    basis: Sequence[ExpTuple],
    V_sep: np.ndarray,
) -> dict[str, Any] | None:
    """Rationalize separating moment matrix V_sep into exact-Q dual certificate M(y)>=0, <M(y),p><0.

    Uses Dual Douglas-Rachford projection onto {M(y) in H : sum y_b c_b = -1} cap {M >= eps I}
    to push the separating dual moment matrix cleanly into the strict PSD interior before
    exact-Q rationalization and exact pivoted LDL^T certification.
    """
    m = len(basis)
    groups = _build_exponent_groups(basis)
    group_list: list[tuple[ExpTuple, np.ndarray, np.ndarray, float, int]] = []
    denom_norm = 0.0
    for exp, pairs in groups.items():
        rows = np.array([i for i, _ in pairs], dtype=np.int64)
        cols = np.array([j for _, j in pairs], dtype=np.int64)
        c_flt = float(poly.get(exp, Fraction(0)))
        cnt = len(pairs)
        group_list.append((exp, rows, cols, c_flt, cnt))
        denom_norm += (c_flt * c_flt) / cnt

    def _proj_dual_hyperplane(M_in: np.ndarray) -> tuple[np.ndarray, dict[ExpTuple, float]]:
        S = 0.5 * (M_in + M_in.T)
        y_map: dict[ExpTuple, float] = {}
        cur_val = 0.0
        for exp, rows, cols, c_flt, cnt in group_list:
            yv = float(np.mean(S[rows, cols]))
            y_map[exp] = yv
            cur_val += c_flt * yv
        if denom_norm > 0.0:
            alpha = (-1.0 - cur_val) / denom_norm
            for exp, rows, cols, c_flt, cnt in group_list:
                if c_flt != 0.0:
                    y_map[exp] += alpha * (c_flt / cnt)
        M_out = np.zeros((m, m), dtype=np.float64)
        for exp, rows, cols, _c, _cnt in group_list:
            M_out[rows, cols] = y_map[exp]
        return 0.5 * (M_out + M_out.T), y_map

    def _try_rat(y_flt: Mapping[ExpTuple, float]) -> dict[str, Any] | None:
        for max_den in (12, 100, 1000, 10**6, 10**9, 10**12):
            y_rat = {
                e: (Fraction(0) if (max_den <= 10**6 and abs(v) < 1e-10) else Fraction(v).limit_denominator(max_den))
                for e, v in y_flt.items()
            }
            ver = _verify_dual_moment_refutation(poly, basis, y_rat)
            if ver["valid"]:
                return ver
        return None

    # 1. Direct rationalization of raw V_sep
    y_raw: dict[ExpTuple, float] = {
        exp: float(np.mean(V_sep[rows, cols])) for exp, rows, cols, _c, _cnt in group_list
    }
    direct = _try_rat(y_raw)
    if direct is not None:
        return direct

    # 2. Dual Douglas-Rachford refinement into strict PSD interior {M >= eps I} cap {M(y) : <M, p> = -1}
    if denom_norm > 0.0:
        cur_l = sum(y_raw[exp] * c_flt for exp, _r, _c, c_flt, _cnt in group_list)
        scale_init = (-1.0 / cur_l) if cur_l < -1e-12 else 1.0
        Z_base = 0.5 * (V_sep + V_sep.T) * scale_init
        for eps_margin in (1e-4, 1e-5, 1e-6, 0.0):
            Z = Z_base.copy()
            for it in range(600):
                Y_d, y_cur = _proj_dual_hyperplane(Z)
                # Project 2 Y_d - Z onto {M >= eps_margin * I}
                R = 0.5 * ((2.0 * Y_d - Z) + (2.0 * Y_d - Z).T)
                evals, evecs = np.linalg.eigh(R)
                clipped = np.maximum(evals, eps_margin)
                X_d = (evecs * clipped) @ evecs.T
                X_d = 0.5 * (X_d + X_d.T)
                Z = Z + 1.3 * (X_d - Y_d)
                if it % 20 == 19 or it < 15:
                    min_e = float(np.min(np.linalg.eigvalsh(Y_d)))
                    if min_e > 1e-9:
                        ver = _try_rat(y_cur)
                        if ver is not None:
                            return ver
            # Final check at end of eps_margin loop
            Y_d, y_cur = _proj_dual_hyperplane(Z)
            ver = _try_rat(y_cur)
            if ver is not None:
                return ver

    # 3. Empirical PD moment nudge fallback
    y_pd = _synthesize_empirical_pd_moments(basis, num_vars)
    y_base = {e: Fraction(v).limit_denominator(10**6) for e, v in y_raw.items()}
    base_val = sum((y_base.get(e, Fraction(0)) * c for e, c in poly.items()), Fraction(0))
    pd_val = sum((y_pd.get(e, Fraction(0)) * c for e, c in poly.items()), Fraction(0))
    if base_val < 0:
        for exp_k in range(2, 18):
            eta = Fraction(1, 10**exp_k)
            if base_val + eta * pd_val >= 0:
                continue
            y_mix = {e: y_base.get(e, Fraction(0)) + eta * y_pd.get(e, Fraction(0)) for e in groups}
            ver = _verify_dual_moment_refutation(poly, basis, y_mix)
            if ver["valid"]:
                return ver
    return None


def synthesize_and_verify_multivariate_gram(
    poly: MPoly,
    num_vars: int,
    basis: Sequence[ExpTuple] | None = None,
    *,
    use_newton_pruning: bool = True,
    max_iters: int = MAX_AP_ITERS,
) -> dict[str, Any]:
    """Synthesize and independently certify exact-Q multivariate Gram matrix (or exact non-SOS refutation)."""
    cleaned = mpoly_clean(poly)
    total_deg = mpoly_total_degree(cleaned)
    if total_deg > MAX_DEGREE:
        raise SosExactQOracleError(f"Multivariate polynomial degree {total_deg} exceeds MAX_DEGREE ({MAX_DEGREE}).")

    newton_info: dict[str, Any] | None = None
    if basis is None:
        if not cleaned:
            chosen_basis: list[ExpTuple] = [tuple([0] * num_vars)]
        elif use_newton_pruning:
            newton_info = compute_newton_polytope_pruning(cleaned, num_vars, include_witnesses=False)
            chosen_basis = [tuple(e) for e in newton_info["pruned_monomials"]]
        else:
            if total_deg % 2 != 0:
                chosen_basis = enumerate_monomials_up_to_degree(num_vars, (total_deg + 1) // 2)
            else:
                chosen_basis = enumerate_monomials_up_to_degree(num_vars, total_deg // 2)
    else:
        chosen_basis = list(basis)

    if len(chosen_basis) > MAX_BASIS_SIZE:
        raise SosExactQOracleError(
            f"Monomial basis size {len(chosen_basis)} exceeds MAX_BASIS_SIZE ({MAX_BASIS_SIZE})."
        )

    # Zero polynomial
    if not cleaned:
        m0 = max(1, len(chosen_basis))
        b0 = chosen_basis if chosen_basis else [tuple([0] * num_vars)]
        Q0 = [[Fraction(0)] * m0 for _ in range(m0)]
        res = verify_candidate_multivariate_gram(cleaned, num_vars, b0, Q0)
        res["mode"] = "synthesize_and_verify"
        res["synthesis_method"] = "trivial_zero_polynomial"
        return res

    # If chosen_basis is empty (e.g. odd-degree vertex with no half-integer points)
    if not chosen_basis:
        return {
            "mode": "synthesize_and_verify",
            "num_vars": num_vars,
            "basis_size": 0,
            "basis": [],
            "is_sos": False,
            "sos_infeasible_certified": True,
            "verified": True,
            "refutation_method": "empty_half_newton_polytope",
            "refutation_reason": "Half-Newton polytope contains no integer monomials covering polynomial support.",
            "newton_pruning": newton_info,
        }

    # Phase 1: Exact iterative zero-diagonal facial reduction over Q
    facial = _exact_facial_reduction_multivariate(cleaned, chosen_basis)
    if not facial["feasible"]:
        # Also attempt exact dual moment refutation on the surviving reduced basis if applicable
        dual_cert: dict[str, Any] | None = None
        if "forced_negative_exponent" in facial:
            neg_exp = tuple(facial["forced_negative_exponent"])
            active_idx = facial["active_indices"]
            active_basis = [chosen_basis[i] for i in active_idx]
            active_groups = _build_exponent_groups(active_basis)
            # On the active basis, y_{neg_exp} = 1 and all other y = 0 gives M(y) = e_k e_k^T >= 0 and <M(y), p> < 0!
            y_act = {e: Fraction(1 if e == neg_exp else 0) for e in active_groups}
            dual_cert = _verify_dual_moment_refutation(cleaned, active_basis, y_act)
            dual_cert["scope"] = "facial_reduced_basis"
            dual_cert["reduced_basis"] = [list(e) for e in active_basis]

        return {
            "mode": "synthesize_and_verify",
            "num_vars": num_vars,
            "basis_size": len(chosen_basis),
            "basis": [list(e) for e in chosen_basis],
            "is_sos": False,
            "sos_infeasible_certified": True,
            "verified": True,
            "refutation_method": "exact_q_zero_diagonal_facial_reduction",
            "refutation_reason": facial["reason"],
            "facial_reduction": facial,
            "dual_moment_refutation": dual_cert,
            "newton_pruning": newton_info,
        }

    active_indices: list[int] = facial["active_indices"]
    sub_basis = [chosen_basis[i] for i in active_indices]
    m_sub = len(sub_basis)
    sub_groups = _build_exponent_groups(sub_basis)

    # Phase 2: Fast analytic uniform affine projection from 0
    zero_sub = [[Fraction(0)] * m_sub for _ in range(m_sub)]
    Q_aff0 = _project_multivariate_affine_exact(zero_sub, sub_groups, cleaned)
    if exact_pivoted_ldlt(Q_aff0)["is_psd"]:
        Q_full = _embed_sub_gram(len(chosen_basis), active_indices, Q_aff0)
        res = verify_candidate_multivariate_gram(cleaned, num_vars, chosen_basis, Q_full)
        res["mode"] = "synthesize_and_verify"
        res["synthesis_method"] = "exact_affine_projection_analytic"
        res["facial_reduction"] = facial
        res["newton_pruning"] = newton_info
        return res

    # Phase 3: Douglas-Rachford + Dykstra alternating projections on A cap S_+^{m_sub}
    ap_res = _run_alternating_projections_multivariate(cleaned, sub_basis, max_iters=max_iters)

    if ap_res["status"] == "feasible_numerical":
        Q_num = ap_res["Q_num"]

        # Phase 4a: Progressive exact-Q rationalization + exact affine projection
        for max_den in (1, 2, 4, 12, 60, 1000, 10**5, 10**8, 10**11, None):
            Q_rat = _rationalize_float_matrix(Q_num, max_den=max_den, snap_zero_tol=1e-8 if (max_den and max_den <= 1000) else 1e-11)
            Q_proj = _project_multivariate_affine_exact(Q_rat, sub_groups, cleaned)
            if exact_pivoted_ldlt(Q_proj)["is_psd"]:
                Q_full = _embed_sub_gram(len(chosen_basis), active_indices, Q_proj)
                res = verify_candidate_multivariate_gram(cleaned, num_vars, chosen_basis, Q_full)
                res["mode"] = "synthesize_and_verify"
                res["synthesis_method"] = f"{ap_res['solver']}_exact_q_rationalization"
                res["rationalization_max_den"] = max_den
                res["facial_reduction"] = facial
                res["newton_pruning"] = newton_info
                return res

        # Phase 4b: Peyrl-Parrilo rational kernel projection for rank-deficient boundary witnesses
        Q_pp = _peyrl_parrilo_rational_kernel_project(Q_num, sub_basis, sub_groups, cleaned)
        if Q_pp is not None:
            Q_full = _embed_sub_gram(len(chosen_basis), active_indices, Q_pp)
            res = verify_candidate_multivariate_gram(cleaned, num_vars, chosen_basis, Q_full)
            res["mode"] = "synthesize_and_verify"
            res["synthesis_method"] = f"{ap_res['solver']}_peyrl_parrilo_rational_kernel"
            res["facial_reduction"] = facial
            res["newton_pruning"] = newton_info
            return res

        return {
            "mode": "synthesize_and_verify",
            "num_vars": num_vars,
            "basis_size": len(chosen_basis),
            "basis": [list(e) for e in chosen_basis],
            "is_sos": False,
            "sos_infeasible_certified": False,
            "verified": False,
            "refutation_method": "numerical_feasible_rationalization_unresolved",
            "numerical_gap": ap_res["gap"],
            "facial_reduction": facial,
            "newton_pruning": newton_info,
        }

    # Infeasible via Dykstra: construct exact-Q dual separating moment matrix M(y) >= 0 with <M(y), p> < 0!
    V_sep = ap_res["V_sep"]
    dual_cert = _attempt_dual_refutation_from_V(cleaned, num_vars, sub_basis, V_sep)
    certified_infeasible = bool(dual_cert is not None and dual_cert["valid"])
    return {
        "mode": "synthesize_and_verify",
        "num_vars": num_vars,
        "basis_size": len(chosen_basis),
        "basis": [list(e) for e in chosen_basis],
        "is_sos": False,
        "sos_infeasible_certified": certified_infeasible,
        "verified": certified_infeasible,
        "refutation_method": (
            "exact_q_dual_psd_moment_separating_hyperplane"
            if certified_infeasible
            else "dykstra_numerical_separation"
        ),
        "numerical_separation_gap": ap_res["gap"],
        "facial_reduction": facial,
        "dual_moment_refutation": dual_cert,
        "newton_pruning": newton_info,
    }


# ---------------------------------------------------------------------------
# 7. Exact-Q Putinar / Lukacs Interval Positivstellensatz (Action 3)
# ---------------------------------------------------------------------------


def _project_halfline_coupled_grams_exact(
    Qe_init: Sequence[Sequence[Fraction]],
    Qo_init: Sequence[Sequence[Fraction]],
    target_G: Sequence[Fraction],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Exact-Q orthogonal projection of (Q_even, Q_odd) onto v_e(s)^T Q_e v_e(s) + s v_o(s)^T Q_o v_o(s) == target_G."""
    me = len(Qe_init)
    mo = len(Qo_init)
    deg = len(target_G) - 1
    Qe = [[(Qe_init[i][j] + Qe_init[j][i]) / 2 for j in range(me)] for i in range(me)]
    Qo = [[(Qo_init[i][j] + Qo_init[j][i]) / 2 for j in range(mo)] for i in range(mo)]

    # Group pairs contributing to each power s^k:
    # From Qe: (i, j) contributes to s^{i+j}
    # From Qo: (i, j) contributes to s^{i+j+1}
    max_pow = max(deg, 2 * (me - 1) if me > 0 else 0, (2 * (mo - 1) + 1) if mo > 0 else 0)
    for k in range(max_pow + 1):
        tgt = target_G[k] if k < len(target_G) else Fraction(0)
        e_pairs = [(i, k - i) for i in range(me) if 0 <= k - i < me]
        o_pairs = [(i, k - 1 - i) for i in range(mo) if 0 <= k - 1 - i < mo]
        total_cnt = len(e_pairs) + len(o_pairs)
        if total_cnt == 0:
            continue
        cur = sum((Qe[i][j] for i, j in e_pairs), Fraction(0)) + sum((Qo[i][j] for i, j in o_pairs), Fraction(0))
        delta = (tgt - cur) / total_cnt
        for i, j in e_pairs:
            Qe[i][j] += delta
        for i, j in o_pairs:
            Qo[i][j] += delta
    return Qe, Qo


def _construct_halfline_sos_decomposition(h_G: Sequence[Fraction]) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Given square-free h_G(s) > 0 for ALL s >= 0, construct exact-Q Q_e, Q_o >= 0 with
    h_G(s) === v_e(s)^T Q_e v_e(s) + s * v_o(s)^T Q_o v_o(s).
    """
    ht = upoly_trim(h_G)
    L = len(ht) - 1
    if L == 0:
        return [[ht[0]]], []
    me = (L // 2) + 1
    mo = ((L - 1) // 2) + 1

    # 1. Fast analytic check
    ze = [[Fraction(0)] * me for _ in range(me)]
    zo = [[Fraction(0)] * mo for _ in range(mo)]
    qe0, qo0 = _project_halfline_coupled_grams_exact(ze, zo, ht)
    if exact_pivoted_ldlt(qe0)["is_psd"] and exact_pivoted_ldlt(qo0)["is_psd"]:
        return qe0, qo0

    # 2. Interior margin delta > 0 such that h_G(s) - delta * sum_{j=0}^L s^j > 0 for all s >= 0
    ones_poly = [Fraction(1)] * (L + 1)
    delta = min(ht[0], ht[-1]) / 4
    h_del = upoly_sub(ht, upoly_scale(ones_poly, delta))
    for _ in range(160):
        if len(h_del) == L + 1 and h_del[0] > 0 and h_del[-1] > 0:
            _, h_sf = upoly_split_square_and_squarefree(h_del)
            if upoly_eval(h_sf, Fraction(0)) != 0 and sturm_count_real_roots_positive(h_sf) == 0:
                break
        delta /= 2
        h_del = upoly_sub(ht, upoly_scale(ones_poly, delta))
    else:
        raise SosExactQOracleError("Failed to find positive halfline interior margin delta.")

    delta /= 2
    h_del = upoly_sub(ht, upoly_scale(ones_poly, delta))
    lc_del = h_del[-1]

    # 3. Factor h_del(s) = lc_del * (A(s)^2 + s B(s)^2) via float64 roots + Newton polishing
    coeffs_asc_flt = [float(c) for c in h_del]
    raw_roots = np.roots(coeffs_asc_flt[::-1])
    roots = _polish_roots_float64(coeffs_asc_flt, raw_roots, iters=10)

    # Separate negative real roots and complex conjugate pairs (Im > 0)
    used = [False] * L
    # Build P(t) = A(t^2) + i * t * B(t^2) as arrays a_poly (in s), b_poly (in s)
    a_poly = np.array([1.0], dtype=np.float64)
    b_poly = np.array([0.0], dtype=np.float64)

    def _mul_ab_flt(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # (A1(s) + i sqrt(s) B1(s)) (A2(s) + i sqrt(s) B2(s))
        # = (A1 A2 - s B1 B2) + i sqrt(s) (A1 B2 + B1 A2)
        p_aa = np.convolve(a1, a2)
        p_bb = np.convolve(b1, b2)
        p_sbb = np.concatenate(([0.0], p_bb))
        na = max(len(p_aa), len(p_sbb))
        new_a = np.zeros(na, dtype=np.float64)
        new_a[: len(p_aa)] += p_aa
        new_a[: len(p_sbb)] -= p_sbb

        p_ab = np.convolve(a1, b2)
        p_ba = np.convolve(b1, a2)
        nb = max(len(p_ab), len(p_ba))
        new_b = np.zeros(nb, dtype=np.float64)
        new_b[: len(p_ab)] += p_ab
        new_b[: len(p_ba)] += p_ba
        return new_a, new_b

    # Sort roots so complex roots with largest |Im| are paired first
    idx_order = sorted(range(L), key=lambda k: -abs(roots[k].imag))
    for i in idx_order:
        if used[i]:
            continue
        r = roots[i]
        if abs(r.imag) > 1e-8:
            # Find closest conjugate partner
            best_j = -1
            best_d = float("inf")
            for j in range(L):
                if j != i and not used[j]:
                    d_c = abs(roots[j] - np.conj(r))
                    if d_c < best_d:
                        best_d = d_c
                        best_j = j
            if best_j >= 0:
                used[i] = True
                used[best_j] = True
                r_up = r if r.imag > 0 else roots[best_j]
                z = np.sqrt(r_up)
                if z.imag < 0:
                    z = -z
                # Factor (s - |z|^2) + i sqrt(s) (-2 Im(z)) -> modulus^2 = (s - r_up)(s - conj(r_up))
                fa = np.array([-(abs(z) ** 2), 1.0], dtype=np.float64)
                fb = np.array([-2.0 * z.imag], dtype=np.float64)
                a_poly, b_poly = _mul_ab_flt(a_poly, b_poly, fa, fb)
                continue
        # Negative real root r = -rho < 0 -> (sqrt(rho) + i sqrt(s))
        used[i] = True
        rho = max(0.0, -float(r.real))
        fa = np.array([math.sqrt(rho)], dtype=np.float64)
        fb = np.array([1.0], dtype=np.float64)
        a_poly, b_poly = _mul_ab_flt(a_poly, b_poly, fa, fb)

    a_vec = np.zeros(me, dtype=np.float64)
    a_vec[: min(me, len(a_poly))] = a_poly[:me]
    b_vec = np.zeros(mo, dtype=np.float64)
    b_vec[: min(mo, len(b_poly))] = b_poly[:mo]

    c_flt = float(lc_del)
    d_flt = float(delta)
    Qe_flt = c_flt * np.outer(a_vec, a_vec) + d_flt * np.eye(me)
    Qo_flt = c_flt * np.outer(b_vec, b_vec) + d_flt * np.eye(mo)

    for max_den in (10, 100, 1000, 10_000, 10**6, 10**9, 10**12, None):
        Qe_rat = _rationalize_float_matrix(Qe_flt, max_den=max_den, snap_zero_tol=1e-11)
        Qo_rat = _rationalize_float_matrix(Qo_flt, max_den=max_den, snap_zero_tol=1e-11)
        Qe_p, Qo_p = _project_halfline_coupled_grams_exact(Qe_rat, Qo_rat, ht)
        if exact_pivoted_ldlt(Qe_p)["is_psd"] and exact_pivoted_ldlt(Qo_p)["is_psd"]:
            return Qe_p, Qo_p

    # 4. Guaranteed high-precision Decimal Aberth-Ehrlich fallback
    dec_roots = _aberth_ehrlich_decimal_roots(h_del, init_roots=roots, precision=70, max_iters=140)
    with localcontext() as ctx:
        ctx.prec = 70
        used_d = [False] * L
        a_dec: list[Decimal] = [Decimal(1)]
        b_dec: list[Decimal] = [Decimal(0)]

        def _mul_ab_dec(a1: list[Decimal], b1: list[Decimal], a2: list[Decimal], b2: list[Decimal]) -> tuple[list[Decimal], list[Decimal]]:
            na = max(len(a1) + len(a2) - 1, len(b1) + len(b2))
            new_a = [Decimal(0)] * na
            for ii, va in enumerate(a1):
                for jj, vb in enumerate(a2):
                    new_a[ii + jj] += va * vb
            for ii, va in enumerate(b1):
                for jj, vb in enumerate(b2):
                    new_a[ii + jj + 1] -= va * vb
            nb = max(len(a1) + len(b2) - 1, len(b1) + len(a2) - 1)
            new_b = [Decimal(0)] * nb
            for ii, va in enumerate(a1):
                for jj, vb in enumerate(b2):
                    new_b[ii + jj] += va * vb
            for ii, va in enumerate(b1):
                for jj, vb in enumerate(a2):
                    new_b[ii + jj] += va * vb
            return new_a, new_b

        idx_ord = sorted(range(L), key=lambda k: -abs(dec_roots[k][1]))
        for i in idx_ord:
            if used_d[i]:
                continue
            r_re, r_im = dec_roots[i]
            if abs(r_im) > Decimal("1e-25"):
                best_j = -1
                best_d: Decimal | None = None
                for j in range(L):
                    if j != i and not used_d[j]:
                        diff = (dec_roots[j][0] - r_re, dec_roots[j][1] + r_im)
                        dm = _dec_complex_abs(diff)
                        if best_d is None or dm < best_d:
                            best_d = dm
                            best_j = j
                if best_j >= 0:
                    used_d[i] = True
                    used_d[best_j] = True
                    r_up = dec_roots[i] if r_im > 0 else dec_roots[best_j]
                    z_re, z_im = _dec_complex_sqrt_upper(r_up)
                    mod2 = z_re * z_re + z_im * z_im
                    a_dec, b_dec = _mul_ab_dec(a_dec, b_dec, [-mod2, Decimal(1)], [-Decimal(2) * z_im])
                    continue
            used_d[i] = True
            rho = max(Decimal(0), -r_re)
            a_dec, b_dec = _mul_ab_dec(a_dec, b_dec, [rho.sqrt()], [Decimal(1)])

        af = [Fraction(a_dec[i]) if i < len(a_dec) else Fraction(0) for i in range(me)]
        bf = [Fraction(b_dec[i]) if i < len(b_dec) else Fraction(0) for i in range(mo)]

    Qe_hp = [[lc_del * af[i] * af[j] + (delta if i == j else Fraction(0)) for j in range(me)] for i in range(me)]
    Qo_hp = [[lc_del * bf[i] * bf[j] + (delta if i == j else Fraction(0)) for j in range(mo)] for i in range(mo)]
    Qe_p, Qo_p = _project_halfline_coupled_grams_exact(Qe_hp, Qo_hp, ht)
    if exact_pivoted_ldlt(Qe_p)["is_psd"] and exact_pivoted_ldlt(Qo_p)["is_psd"]:
        return Qe_p, Qo_p

    raise SosExactQOracleError("Failed to construct exact-Q halfline SOS decomposition.")


def _inverse_mobius_poly(u_s: Sequence[Fraction], deg_target: int, a: Fraction, b: Fraction) -> list[Fraction]:
    """Compute exact polynomial (b - x)^{deg_target} * u((x - a) / (b - x)) in Q[x]."""
    p_xa = [-a, Fraction(1)]       # (x - a)
    p_bx = [b, Fraction(-1)]       # (b - x)
    acc: list[Fraction] = []
    for k, ck in enumerate(u_s):
        if ck == 0:
            continue
        if k > deg_target:
            raise SosExactQOracleError("Internal degree overflow in inverse Mobius transform.")
        term = upoly_scale(upoly_mul(upoly_pow(p_xa, k), upoly_pow(p_bx, deg_target - k)), ck)
        acc = upoly_add(acc, term)
    return acc


def _sos_terms_to_exact_gram(terms: Sequence[tuple[Fraction, Sequence[Fraction]]], dim: int) -> list[list[Fraction]]:
    """Assemble exact rational Gram matrix Q = sum_i D_i q_i q_i^T of size dim x dim."""
    Q = [[Fraction(0)] * dim for _ in range(dim)]
    for dk, qk in terms:
        if dk == 0:
            continue
        for i, ci in enumerate(qk):
            if ci == 0:
                continue
            for j, cj in enumerate(qk):
                if cj != 0:
                    Q[i][j] += dk * ci * cj
    return Q


def compute_putinar_interval_positivstellensatz(
    coeffs: Sequence[Fraction],
    a: Fraction,
    b: Fraction,
    gamma: Fraction = Fraction(0),
) -> dict[str, Any]:
    """Core Action 3: exact-Q Putinar/Lukacs certificate p(x) - gamma = sigma_0(x) + (x-a)(b-x) sigma_1(x)."""
    if not (a < b):
        raise SosExactQOracleError(f"Interval must satisfy a < b, got [{frac_str(a)}, {frac_str(b)}].")
    p_orig = upoly_trim(coeffs)
    if upoly_deg(p_orig) > MAX_DEGREE:
        raise SosExactQOracleError(f"Polynomial degree {upoly_deg(p_orig)} exceeds MAX_DEGREE ({MAX_DEGREE}).")

    f = upoly_sub(p_orig, [gamma]) if gamma != 0 else list(p_orig)
    deg_f = upoly_deg(f)

    # Trivial zero polynomial f == 0
    if deg_f < 0:
        return {
            "certified_nonnegative_on_interval": True,
            "verified": True,
            "interval": [frac_str(a), frac_str(b)],
            "gamma": frac_str(gamma),
            "degree": -1,
            "sigma_0_poly": [],
            "sigma_1_poly": [],
            "sigma_0_gram": [["0"]],
            "sigma_1_gram": [],
            "sigma_0_terms": [],
            "sigma_1_terms": [],
            "exact_identity_residual": "0",
            "counterexample_x": None,
            "counterexample_value": None,
            "counterexample_verified": False,
        }

    # Check if f(x) < 0 anywhere on [a, b]
    x_neg = find_exact_negative_point_univariate(f, lo=a, hi=b)
    if x_neg is not None:
        p_val = upoly_eval(p_orig, x_neg)
        margin = p_val - gamma
        if not (a <= x_neg <= b and margin < 0):
            raise SosExactQOracleError("Internal Putinar counterexample verification failed.")
        return {
            "certified_nonnegative_on_interval": False,
            "verified": True,
            "interval": [frac_str(a), frac_str(b)],
            "gamma": frac_str(gamma),
            "degree": deg_f,
            "sigma_0_poly": None,
            "sigma_1_poly": None,
            "sigma_0_gram": None,
            "sigma_1_gram": None,
            "sigma_0_terms": [],
            "sigma_1_terms": [],
            "exact_identity_residual": None,
            "counterexample_x": frac_str(x_neg),
            "counterexample_x_float": frac_float(x_neg),
            "counterexample_p_value": frac_str(p_val),
            "counterexample_value": frac_str(margin),
            "counterexample_value_float": frac_float(margin),
            "counterexample_verified": True,
        }

    # Constant positive polynomial f(x) = c_0 > 0
    if deg_f == 0:
        c0 = f[0]
        return {
            "certified_nonnegative_on_interval": True,
            "verified": True,
            "interval": [frac_str(a), frac_str(b)],
            "gamma": frac_str(gamma),
            "degree": 0,
            "sigma_0_poly": [frac_str(c0)],
            "sigma_1_poly": [],
            "sigma_0_gram": [[frac_str(c0)]],
            "sigma_1_gram": [],
            "sigma_0_ldlt_D": [frac_str(c0)],
            "sigma_1_ldlt_D": [],
            "sigma_0_terms": [{"weight": frac_str(c0), "poly_coeffs": ["1"]}],
            "sigma_1_terms": [],
            "exact_identity_residual": "0",
            "counterexample_x": None,
            "counterexample_value": None,
            "counterexample_verified": False,
        }

    # General degree >= 1: Mobius-Cayley reduction with even degree 2d >= deg(f)
    d = (deg_f + 1) // 2
    two_d = 2 * d
    # G(s) = (1 + s)^{2d} f((a + b s) / (1 + s)) = sum_{k=0}^{deg_f} f_k (a + b s)^k (1 + s)^{2d - k}
    p_abs = [a, b]
    p_1s = [Fraction(1), Fraction(1)]
    G: list[Fraction] = []
    for k, fk in enumerate(f):
        if fk == 0:
            continue
        term = upoly_scale(upoly_mul(upoly_pow(p_abs, k), upoly_pow(p_1s, two_d - k)), fk)
        G = upoly_add(G, term)
    G = upoly_trim(G)

    # Factor out exact power s^k_zero at s = 0 (which corresponds to x = a!)
    k_zero = 0
    while k_zero < len(G) and G[k_zero] == 0:
        k_zero += 1
    G_nz = G[k_zero:]  # G_nz(0) != 0 and G_nz(s) >= 0 for all s >= 0

    # Split square factors g_G(s)^2 from G_nz(s)
    g_G, h_G = upoly_split_square_and_squarefree(G_nz)
    # h_G(s) > 0 strictly for all s >= 0!
    Qe_h, Qo_h = _construct_halfline_sos_decomposition(h_G)
    ldlt_e = exact_pivoted_ldlt(Qe_h)
    ldlt_o = exact_pivoted_ldlt(Qo_h)
    if not (ldlt_e["is_psd"] and ldlt_o["is_psd"]):
        raise SosExactQOracleError("Halfline Gram matrices failed exact-Q LDL^T check.")

    u_terms_h = _extract_univariate_sos_terms_from_ldlt(ldlt_e)
    w_terms_h = _extract_univariate_sos_terms_from_ldlt(ldlt_o)

    # Recombine with g_G(s)^2 and s^{k_zero}:
    # G(s) = s^{k_zero} * g_G(s)^2 * (sum D_i u_i(s)^2 + s sum D_j w_j(s)^2)
    q_zero = k_zero // 2
    s_pow_q = [Fraction(0)] * q_zero + [Fraction(1)]
    mult_base = upoly_mul(s_pow_q, g_G)

    if k_zero % 2 == 0:
        u_terms_G = [(dk, upoly_mul(mult_base, uk)) for dk, uk in u_terms_h]
        w_terms_G = [(dk, upoly_mul(mult_base, wk)) for dk, wk in w_terms_h]
    else:
        # s * (sum u^2 + s sum w^2) = sum (s * w)^2 + s * sum u^2
        s_mult_base = [Fraction(0)] + mult_base
        u_terms_G = [(dk, upoly_mul(s_mult_base, wk)) for dk, wk in w_terms_h]
        w_terms_G = [(dk, upoly_mul(mult_base, uk)) for dk, uk in u_terms_h]

    # Exact inverse Mobius transform to Q[x]:
    # f(x) = sum D_i A_i(x)^2 + (x - a)(b - x) sum D_j B_j(x)^2
    scale_inv = Fraction(1) / ((b - a) ** two_d)
    A_terms: list[tuple[Fraction, list[Fraction]]] = []
    for dk, uk in u_terms_G:
        Ax = _inverse_mobius_poly(uk, d, a, b)
        if Ax:
            A_terms.append((dk * scale_inv, Ax))

    B_terms: list[tuple[Fraction, list[Fraction]]] = []
    for dk, wk in w_terms_G:
        Bx = _inverse_mobius_poly(wk, d - 1, a, b)
        if Bx:
            B_terms.append((dk * scale_inv, Bx))

    # Build exact Gram matrices Q_0 (dim d+1) and Q_1 (dim d) and independently verify via exact LDL^T!
    Q0 = _sos_terms_to_exact_gram(A_terms, d + 1)
    Q1 = _sos_terms_to_exact_gram(B_terms, d) if d > 0 else []
    ldlt_0 = exact_pivoted_ldlt(Q0)
    ldlt_1 = exact_pivoted_ldlt(Q1)
    if not (ldlt_0["is_psd"] and ldlt_1["is_psd"]):
        raise SosExactQOracleError("Putinar Gram matrices failed exact-Q LDL^T verification.")

    # Extract canonical minimal-rank SOS terms from exact LDL^T of Q0 and Q1
    s0_terms = _extract_univariate_sos_terms_from_ldlt(ldlt_0)
    s1_terms = _extract_univariate_sos_terms_from_ldlt(ldlt_1)
    sigma_0 = _expand_univariate_gram_poly(Q0)
    sigma_1 = _expand_univariate_gram_poly(Q1)

    # INDEPENDENT EXACT POLYNOMIAL EXPANSION CHECK:
    # Check sigma_0 == sum D0 q0^2, sigma_1 == sum D1 q1^2, and sigma_0 + (x-a)(b-x) sigma_1 === p(x) - gamma
    s0_ok, s0_res = _verify_univariate_sos_terms(sigma_0, s0_terms)
    s1_ok, s1_res = _verify_univariate_sos_terms(sigma_1, s1_terms)
    weight_poly = upoly_mul([-a, Fraction(1)], [b, Fraction(-1)])  # (x - a)(b - x)
    reconstructed_f = upoly_add(sigma_0, upoly_mul(weight_poly, sigma_1))
    id_res_poly = upoly_sub(reconstructed_f, f)
    id_res_l1 = sum((abs(c) for c in id_res_poly), Fraction(0))

    verified = bool(
        ldlt_0["is_psd"]
        and ldlt_1["is_psd"]
        and ldlt_0["reconstruction_exact"]
        and ldlt_1["reconstruction_exact"]
        and s0_ok
        and s1_ok
        and not s0_res
        and not s1_res
        and id_res_l1 == 0
    )
    if not verified:
        raise SosExactQOracleError("Putinar interval certificate failed independent exact polynomial expansion check.")

    return {
        "certified_nonnegative_on_interval": True,
        "verified": True,
        "interval": [frac_str(a), frac_str(b)],
        "interval_weight_poly": [frac_str(c) for c in weight_poly],
        "gamma": frac_str(gamma),
        "degree": deg_f,
        "sigma_0_poly": [frac_str(c) for c in sigma_0],
        "sigma_1_poly": [frac_str(c) for c in sigma_1],
        "sigma_0_gram": [[frac_str(v) for v in row] for row in Q0],
        "sigma_1_gram": [[frac_str(v) for v in row] for row in Q1],
        "sigma_0_ldlt_D": [frac_str(v) for v in ldlt_0["D"]],
        "sigma_1_ldlt_D": [frac_str(v) for v in ldlt_1["D"]],
        "sigma_0_rank": ldlt_0["rank"],
        "sigma_1_rank": ldlt_1["rank"],
        "sigma_0_terms": [
            {"weight": frac_str(dk), "poly_coeffs": [frac_str(c) for c in qk]}
            for dk, qk in s0_terms
        ],
        "sigma_1_terms": [
            {"weight": frac_str(dk), "poly_coeffs": [frac_str(c) for c in qk]}
            for dk, qk in s1_terms
        ],
        "exact_identity_residual": frac_str(id_res_l1),
        "counterexample_x": None,
        "counterexample_value": None,
        "counterexample_verified": False,
    }


# ---------------------------------------------------------------------------
# 8. Exact-Q Global & Compact Polynomial Lower Bound via Bisection (Action 4)
# ---------------------------------------------------------------------------


def _univariate_is_nonneg_exact(p: Sequence[Fraction], a: Fraction | None = None, b: Fraction | None = None) -> bool:
    """Fast exact-Q Sturm decision for p(x) >= 0 on R (or on [a, b])."""
    return find_exact_negative_point_univariate(p, lo=a, hi=b) is None


def compute_univariate_lower_bound(
    coeffs: Sequence[Fraction],
    *,
    tol: float = 1e-8,
    domain: tuple[Fraction, Fraction] | None = None,
) -> dict[str, Any]:
    """Find tight certified exact-Q SOS lower bound gamma* for univariate p(x) on R or [a, b]."""
    pt = upoly_trim(coeffs)
    deg = len(pt) - 1
    if deg > MAX_DEGREE:
        raise SosExactQOracleError(f"Polynomial degree {deg} exceeds MAX_DEGREE ({MAX_DEGREE}).")

    # Constant or zero
    if deg <= 0:
        c0 = pt[0] if deg == 0 else Fraction(0)
        cert = (
            compute_putinar_interval_positivstellensatz(pt, domain[0], domain[1], c0)
            if domain is not None
            else compute_univariate_sos_witness(upoly_sub(pt, [c0]))
        )
        x_w = domain[0] if domain is not None else Fraction(0)
        return {
            "polynomial_type": "univariate",
            "is_bounded_below": True,
            "verified": True,
            "domain": [frac_str(domain[0]), frac_str(domain[1])] if domain is not None else "R",
            "certified_lower_bound": frac_str(c0),
            "certified_lower_bound_float": frac_float(c0),
            "upper_bound": frac_str(c0),
            "upper_bound_float": frac_float(c0),
            "upper_bound_witness_x": frac_str(x_w),
            "duality_gap": "0",
            "duality_gap_float": 0.0,
            "bisection_iterations": 0,
            "exact_identity_residual": "0",
            "certificate": cert,
        }

    # Global unbounded check
    if domain is None and (deg % 2 == 1 or pt[-1] < 0):
        return {
            "polynomial_type": "univariate",
            "is_bounded_below": False,
            "verified": True,
            "domain": "R",
            "reason": "Odd degree or negative leading coefficient implies inf_{x in R} p(x) = -infinity.",
            "certified_lower_bound": None,
            "certificate": None,
        }

    # Build tight rational upper bound from endpoints + rationalized critical points of p'(x) = 0
    sample_xs: list[Fraction] = []
    if domain is not None:
        a, b = domain
        sample_xs.extend([a, b, (a + b) / 2])
    else:
        sample_xs.extend([Fraction(0), Fraction(1), Fraction(-1)])

    dp = upoly_deriv(pt)
    if len(dp) >= 2:
        dp_roots = np.roots([float(c) for c in reversed(dp)])
        for r in dp_roots:
            if abs(r.imag) < 1e-6 and math.isfinite(r.real) and abs(r.real) < 1e6:
                for md in (12, 10**4, 10**8):
                    xr = Fraction(float(r.real)).limit_denominator(md)
                    if domain is None or (domain[0] <= xr <= domain[1]):
                        sample_xs.append(xr)

    best_x = sample_xs[0]
    best_val = upoly_eval(pt, best_x)
    for x in sample_xs[1:]:
        v = upoly_eval(pt, x)
        if v < best_val:
            best_val = v
            best_x = x

    gamma_hi = best_val
    lo_d = domain[0] if domain is not None else None
    hi_d = domain[1] if domain is not None else None

    # Check if best_x ALREADY attains the exact global minimum (gap == 0!)
    if _univariate_is_nonneg_exact(upoly_sub(pt, [gamma_hi]), a=lo_d, b=hi_d):
        gamma_star = gamma_hi
        iters = 0
    else:
        # Bracket below by doubling step downward
        step = Fraction(1)
        gamma_lo = gamma_hi - step
        for _ in range(80):
            if _univariate_is_nonneg_exact(upoly_sub(pt, [gamma_lo]), a=lo_d, b=hi_d):
                break
            step *= 2
            gamma_lo = gamma_hi - step
        else:
            raise SosExactQOracleError("Failed to bracket univariate polynomial lower bound.")

        tol_frac = Fraction(str(tol))
        iters = 0
        for it in range(1, MAX_BISECTION_ITERS + 1):
            if gamma_hi - gamma_lo <= tol_frac:
                break
            mid = (gamma_lo + gamma_hi) / 2
            x_bad = find_exact_negative_point_univariate(upoly_sub(pt, [mid]), lo=lo_d, hi=hi_d)
            if x_bad is None:
                gamma_lo = mid
            else:
                v_bad = upoly_eval(pt, x_bad)
                if v_bad < best_val:
                    best_val = v_bad
                    best_x = x_bad
                gamma_hi = min(mid, best_val)
            iters = it
        gamma_star = gamma_lo

    # Construct full exact-Q certificate for p(x) - gamma_star >= 0
    if domain is not None:
        cert = compute_putinar_interval_positivstellensatz(pt, domain[0], domain[1], gamma_star)
        cert_ok = bool(cert["certified_nonnegative_on_interval"] and cert["verified"])
    else:
        cert = compute_univariate_sos_witness(upoly_sub(pt, [gamma_star]))
        cert_ok = bool(cert["is_sos"] and cert["verified"])

    if not cert_ok:
        raise SosExactQOracleError("Lower bound SOS certificate verification failed.")

    gap = best_val - gamma_star
    if gap < 0:
        raise SosExactQOracleError("Internal duality gap inconsistency (upper < lower).")

    return {
        "polynomial_type": "univariate",
        "is_bounded_below": True,
        "verified": True,
        "domain": [frac_str(domain[0]), frac_str(domain[1])] if domain is not None else "R",
        "certified_lower_bound": frac_str(gamma_star),
        "certified_lower_bound_float": frac_float(gamma_star),
        "upper_bound": frac_str(best_val),
        "upper_bound_float": frac_float(best_val),
        "upper_bound_witness_x": frac_str(best_x),
        "upper_bound_witness_x_float": frac_float(best_x),
        "duality_gap": frac_str(gap),
        "duality_gap_float": frac_float(gap),
        "bisection_iterations": iters,
        "exact_identity_residual": cert["exact_identity_residual"],
        "certificate": cert,
    }


def compute_multivariate_lower_bound(
    poly: MPoly,
    num_vars: int,
    *,
    tol: float = 1e-4,
    basis: Sequence[ExpTuple] | None = None,
) -> dict[str, Any]:
    """Find tight certified exact-Q SOS lower bound gamma* for multivariate polynomial via bisection."""
    cleaned = mpoly_clean(poly)
    total_deg = mpoly_total_degree(cleaned)
    if total_deg > MAX_DEGREE:
        raise SosExactQOracleError(f"Polynomial degree {total_deg} exceeds MAX_DEGREE ({MAX_DEGREE}).")
    zero_exp = tuple([0] * num_vars)

    if basis is None:
        newton = compute_newton_polytope_pruning(cleaned, num_vars, include_constant=True, include_witnesses=False)
        chosen_basis = [tuple(e) for e in newton["pruned_monomials"]]
    else:
        chosen_basis = list(basis)
        if zero_exp not in chosen_basis:
            chosen_basis = [zero_exp] + chosen_basis

    if len(chosen_basis) > MAX_BASIS_SIZE:
        raise SosExactQOracleError(f"Basis size {len(chosen_basis)} exceeds MAX_BASIS_SIZE ({MAX_BASIS_SIZE}).")

    # Sample deterministic rational points + gradient-descent polish to get a tight rational upper bound
    rng = np.random.default_rng(20264781)
    best_x = [Fraction(0)] * num_vars
    best_val = mpoly_eval(cleaned, best_x)
    grid_vals = [Fraction(k, 2) for k in range(-4, 5)]
    sample_pts: list[list[Fraction]] = [[Fraction(v)] * num_vars for v in grid_vals]
    for _ in range(60):
        sample_pts.append([Fraction(int(v), 2) for v in rng.integers(-4, 5, size=num_vars)])
    for pt in sample_pts:
        v = mpoly_eval(cleaned, pt)
        if v < best_val:
            best_val = v
            best_x = pt

    # Backtracking gradient-descent refinement from best_x (rationalized to exact Fraction witness!)
    terms_flt = [(exp, float(coeff)) for exp, coeff in cleaned.items()]

    def _eval_and_grad_flt(xv: np.ndarray) -> tuple[float, np.ndarray]:
        val_f = 0.0
        grad_f = np.zeros(num_vars, dtype=np.float64)
        for exp, cf in terms_flt:
            prod = cf
            for j, ej in enumerate(exp):
                if ej:
                    prod *= float(xv[j]) ** ej
            val_f += prod
            for j, ej in enumerate(exp):
                if ej:
                    dp = cf * ej
                    for k, ek in enumerate(exp):
                        pw = ek - 1 if k == j else ek
                        if pw:
                            dp *= float(xv[k]) ** pw
                    grad_f[j] += dp
        return val_f, grad_f

    x_gd = np.array([float(x) for x in best_x], dtype=np.float64)
    val_gd, grad_gd = _eval_and_grad_flt(x_gd)
    for _ in range(40):
        gnorm = float(np.linalg.norm(grad_gd))
        if not math.isfinite(gnorm) or gnorm < 1e-10:
            break
        step_gd = 1.0 / max(1.0, gnorm)
        improved = False
        for _ls in range(18):
            cand = x_gd - step_gd * grad_gd
            if not np.all(np.isfinite(cand)) or float(np.max(np.abs(cand))) > 1e5:
                step_gd *= 0.5
                continue
            vc, gc = _eval_and_grad_flt(cand)
            if math.isfinite(vc) and vc < val_gd - 1e-12:
                x_gd, val_gd, grad_gd = cand, vc, gc
                improved = True
                break
            step_gd *= 0.5
        if not improved:
            break

    for md in (12, 10**3, 10**5):
        if np.all(np.isfinite(x_gd)) and float(np.max(np.abs(x_gd))) < 1e5:
            x_rat = [Fraction(float(v)).limit_denominator(md) for v in x_gd]
            v_rat = mpoly_eval(cleaned, x_rat)
            if v_rat < best_val:
                best_val = v_rat
                best_x = x_rat

    def _shifted(g_val: Fraction) -> MPoly:
        return mpoly_sub(cleaned, {zero_exp: g_val})

    def _fast_sos_feasible(g_val: Fraction) -> bool:
        sh = _shifted(g_val)
        fr = _exact_facial_reduction_multivariate(sh, chosen_basis)
        if not fr["feasible"]:
            return False
        sub_b = [chosen_basis[i] for i in fr["active_indices"]]
        ap = _run_alternating_projections_multivariate(
            sh, sub_b, max_iters=1400, feas_tol=1e-7, skip_dykstra=True
        )
        return ap["status"] == "feasible_numerical"

    gamma_hi = best_val
    # First check if gamma_hi is already SOS feasible (exact optimum attained at sample point!)
    if _fast_sos_feasible(gamma_hi):
        cert_hi = synthesize_and_verify_multivariate_gram(_shifted(gamma_hi), num_vars, chosen_basis)
        if cert_hi.get("is_sos") and cert_hi.get("verified"):
            return {
                "polynomial_type": "multivariate",
                "num_vars": num_vars,
                "is_bounded_below": True,
                "sos_bounded_below": True,
                "verified": True,
                "certified_lower_bound": frac_str(gamma_hi),
                "certified_lower_bound_float": frac_float(gamma_hi),
                "upper_bound": frac_str(best_val),
                "upper_bound_float": frac_float(best_val),
                "upper_bound_witness_x": [frac_str(x) for x in best_x],
                "duality_gap": "0",
                "duality_gap_float": 0.0,
                "bisection_iterations": 0,
                "exact_identity_residual": cert_hi["exact_identity_residual"],
                "certificate": cert_hi,
            }

    # Bracket below via doubling downward
    step = Fraction(1)
    gamma_lo = gamma_hi - step
    found_lo = False
    for _ in range(24):
        if _fast_sos_feasible(gamma_lo):
            found_lo = True
            break
        step *= 2
        gamma_lo = gamma_hi - step

    if not found_lo:
        # Check whether structurally SOS-unbounded (e.g. Motzkin has NO degree-3 SOS lower bound for ANY gamma!)
        probe_cert = synthesize_and_verify_multivariate_gram(_shifted(gamma_lo), num_vars, chosen_basis)
        return {
            "polynomial_type": "multivariate",
            "num_vars": num_vars,
            "is_bounded_below": None,
            "sos_bounded_below": False,
            "verified": bool(probe_cert.get("sos_infeasible_certified", False)),
            "reason": "No SOS lower bound exists in the given monomial basis (polynomial is either unbounded below or non-SOS at this degree, e.g., Motzkin).",
            "upper_bound": frac_str(best_val),
            "upper_bound_witness_x": [frac_str(x) for x in best_x],
            "refutation_probe": probe_cert,
        }

    # Bisect [gamma_lo, gamma_hi]
    tol_frac = Fraction(str(tol))
    iters = 0
    for it in range(1, 36):
        if gamma_hi - gamma_lo <= tol_frac:
            break
        mid = (gamma_lo + gamma_hi) / 2
        if _fast_sos_feasible(mid):
            gamma_lo = mid
        else:
            gamma_hi = mid
        iters = it

    # Final exact-Q certification (back off by tiny safety step if right on the numerical boundary)
    gamma_star = gamma_lo
    cert: dict[str, Any] | None = None
    for backoff_k in range(6):
        cand_g = gamma_star if backoff_k == 0 else (gamma_star - tol_frac * Fraction(1, 2) * (2 ** (backoff_k - 1)))
        c_try = synthesize_and_verify_multivariate_gram(_shifted(cand_g), num_vars, chosen_basis, max_iters=MAX_AP_ITERS)
        if c_try.get("is_sos") and c_try.get("verified"):
            gamma_star = cand_g
            cert = c_try
            break

    if cert is None:
        raise SosExactQOracleError("Failed to certify exact-Q multivariate SOS lower bound.")

    gap = best_val - gamma_star
    return {
        "polynomial_type": "multivariate",
        "num_vars": num_vars,
        "is_bounded_below": True,
        "sos_bounded_below": True,
        "verified": True,
        "certified_lower_bound": frac_str(gamma_star),
        "certified_lower_bound_float": frac_float(gamma_star),
        "upper_bound": frac_str(best_val),
        "upper_bound_float": frac_float(best_val),
        "upper_bound_witness_x": [frac_str(x) for x in best_x],
        "duality_gap": frac_str(gap),
        "duality_gap_float": frac_float(gap),
        "bisection_iterations": iters,
        "exact_identity_residual": cert["exact_identity_residual"],
        "certificate": cert,
    }


# ---------------------------------------------------------------------------
# 9. Input Parsers & Action Handlers (All 5 Core Actions)
# ---------------------------------------------------------------------------


def _parse_univariate_coeffs(raw: Any, name: str = "coeffs") -> list[Fraction]:
    if not isinstance(raw, list) or len(raw) == 0:
        raise SosExactQOracleError(f"Parameter '{name}' must be a non-empty list of rational coefficients.")
    if len(raw) - 1 > MAX_DEGREE:
        raise SosExactQOracleError(
            f"Polynomial degree {len(raw) - 1} exceeds MAX_DEGREE ({MAX_DEGREE})."
        )
    return [parse_exact_fraction(c, f"{name}[{i}]") for i, c in enumerate(raw)]


def _parse_exp_tuple(raw: Any, num_vars: int, name: str = "exp") -> ExpTuple:
    if isinstance(raw, (list, tuple)):
        if len(raw) != num_vars:
            raise SosExactQOracleError(f"Exponent '{name}' length {len(raw)} != num_vars ({num_vars}).")
        out = tuple(_assert_int_range(e, 0, MAX_DEGREE, f"{name}[{i}]") for i, e in enumerate(raw))
        if sum(out) > MAX_DEGREE:
            raise SosExactQOracleError(f"Exponent '{name}' total degree {sum(out)} exceeds MAX_DEGREE ({MAX_DEGREE}).")
        return out
    raise SosExactQOracleError(f"Exponent '{name}' must be a list of {num_vars} non-negative integers.")


def _parse_multivariate_poly(raw_terms: Any, num_vars: int) -> MPoly:
    """Parse multivariate polynomial from list of {'exp':[...], 'coeff':...} OR mapping {'e1,e2': coeff}."""
    poly: MPoly = {}
    if isinstance(raw_terms, list):
        if len(raw_terms) > MAX_TERMS:
            raise SosExactQOracleError(f"Term count {len(raw_terms)} exceeds MAX_TERMS ({MAX_TERMS}).")
        for idx, item in enumerate(raw_terms):
            if not isinstance(item, Mapping):
                raise SosExactQOracleError(f"terms[{idx}] must be an object with 'exp' and 'coeff'.")
            _validate_allowed_keys(item, frozenset({"exp", "coeff"}), f"terms[{idx}]")
            if "exp" not in item or "coeff" not in item:
                raise SosExactQOracleError(f"terms[{idx}] requires both 'exp' and 'coeff'.")
            exp = _parse_exp_tuple(item["exp"], num_vars, f"terms[{idx}].exp")
            coeff = parse_exact_fraction(item["coeff"], f"terms[{idx}].coeff")
            if coeff != 0:
                poly[exp] = poly.get(exp, Fraction(0)) + coeff
    elif isinstance(raw_terms, Mapping):
        if len(raw_terms) > MAX_TERMS:
            raise SosExactQOracleError(f"Term count {len(raw_terms)} exceeds MAX_TERMS ({MAX_TERMS}).")
        for key, raw_c in raw_terms.items():
            if not isinstance(key, str):
                raise SosExactQOracleError("Polynomial mapping keys must be strings like '4,2' or '(4,2)'.")
            cleaned_k = key.strip()
            if cleaned_k.startswith("(") and cleaned_k.endswith(")"):
                cleaned_k = cleaned_k[1:-1]
            parts = [p.strip() for p in cleaned_k.split(",") if p.strip() != ""]
            if len(parts) != num_vars:
                raise SosExactQOracleError(f"Exponent key {key!r} does not have {num_vars} coordinates.")
            try:
                ints = [int(p) for p in parts]
            except ValueError as exc:
                raise SosExactQOracleError(f"Invalid integer exponent in key {key!r}.") from exc
            exp = _parse_exp_tuple(ints, num_vars, f"key[{key}]")
            coeff = parse_exact_fraction(raw_c, f"poly[{key}]")
            if coeff != 0:
                poly[exp] = poly.get(exp, Fraction(0)) + coeff
    else:
        raise SosExactQOracleError("Parameter 'terms' must be a list of term objects or an exponent->coeff mapping.")
    cleaned = mpoly_clean(poly)
    if mpoly_total_degree(cleaned) > MAX_DEGREE:
        raise SosExactQOracleError(f"Polynomial degree exceeds MAX_DEGREE ({MAX_DEGREE}).")
    return cleaned


def _parse_basis(raw_basis: Any, num_vars: int) -> list[ExpTuple]:
    if not isinstance(raw_basis, list) or len(raw_basis) == 0:
        raise SosExactQOracleError("Parameter 'basis' must be a non-empty list of exponent tuples.")
    if len(raw_basis) > MAX_BASIS_SIZE:
        raise SosExactQOracleError(f"Basis size {len(raw_basis)} exceeds MAX_BASIS_SIZE ({MAX_BASIS_SIZE}).")
    seen: set[ExpTuple] = set()
    out: list[ExpTuple] = []
    for i, item in enumerate(raw_basis):
        exp = _parse_exp_tuple(item, num_vars, f"basis[{i}]")
        if sum(exp) > MAX_DEGREE // 2:
            raise SosExactQOracleError(
                f"Basis monomial {list(exp)} has degree {sum(exp)} > MAX_DEGREE // 2 ({MAX_DEGREE // 2})."
            )
        if exp in seen:
            raise SosExactQOracleError(f"Duplicate monomial {list(exp)} in 'basis'.")
        seen.add(exp)
        out.append(exp)
    return out


def _parse_gram_matrix(raw_Q: Any, expected_dim: int) -> list[list[Fraction]]:
    if not isinstance(raw_Q, list) or len(raw_Q) != expected_dim:
        raise SosExactQOracleError(f"Parameter 'gram_matrix' must be a {expected_dim}x{expected_dim} list of lists.")
    Q: list[list[Fraction]] = []
    for i, row in enumerate(raw_Q):
        if not isinstance(row, list) or len(row) != expected_dim:
            raise SosExactQOracleError(f"gram_matrix[{i}] must be a list of length {expected_dim}.")
        Q.append([parse_exact_fraction(v, f"gram_matrix[{i}][{j}]") for j, v in enumerate(row)])
    return Q


def univariate_sos_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(params, frozenset({"coeffs"}), "univariate_sos_witness")
    if "coeffs" not in params:
        raise SosExactQOracleError("Action 'univariate_sos_witness' requires parameter 'coeffs'.")
    coeffs = _parse_univariate_coeffs(params["coeffs"], "coeffs")
    res = compute_univariate_sos_witness(coeffs)
    return {
        "ok": True,
        "action": "univariate_sos_witness",
        "schema_version": SCHEMA_VERSION,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


def multivariate_gram_witness_verify_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"num_vars", "terms", "basis", "gram_matrix", "use_newton_pruning", "max_iters"}),
        "multivariate_gram_witness_verify",
    )
    if "num_vars" not in params or "terms" not in params:
        raise SosExactQOracleError("Action 'multivariate_gram_witness_verify' requires 'num_vars' and 'terms'.")
    num_vars = _assert_int_range(params["num_vars"], 1, MAX_VARS, "num_vars")
    poly = _parse_multivariate_poly(params["terms"], num_vars)
    use_newton = _assert_bool(params.get("use_newton_pruning", True), "use_newton_pruning")
    max_iters = _assert_int_range(params.get("max_iters", MAX_AP_ITERS), 50, MAX_AP_ITERS, "max_iters")

    raw_basis = params.get("basis")
    parsed_basis = _parse_basis(raw_basis, num_vars) if raw_basis is not None else None

    if "gram_matrix" in params and params["gram_matrix"] is not None:
        if parsed_basis is None:
            raise SosExactQOracleError("Parameter 'basis' is required when verifying an explicit 'gram_matrix'.")
        Q = _parse_gram_matrix(params["gram_matrix"], len(parsed_basis))
        res = verify_candidate_multivariate_gram(poly, num_vars, parsed_basis, Q)
    else:
        res = synthesize_and_verify_multivariate_gram(
            poly, num_vars, parsed_basis, use_newton_pruning=use_newton, max_iters=max_iters
        )

    return {
        "ok": True,
        "action": "multivariate_gram_witness_verify",
        "schema_version": SCHEMA_VERSION,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


def putinar_interval_positivstellensatz_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"coeffs", "a", "b", "gamma"}),
        "putinar_interval_positivstellensatz",
    )
    for req in ("coeffs", "a", "b"):
        if req not in params:
            raise SosExactQOracleError(f"Action 'putinar_interval_positivstellensatz' requires parameter '{req}'.")
    coeffs = _parse_univariate_coeffs(params["coeffs"], "coeffs")
    a = parse_exact_fraction(params["a"], "a")
    b = parse_exact_fraction(params["b"], "b")
    gamma = parse_exact_fraction(params.get("gamma", 0), "gamma")
    res = compute_putinar_interval_positivstellensatz(coeffs, a, b, gamma)
    return {
        "ok": True,
        "action": "putinar_interval_positivstellensatz",
        "schema_version": SCHEMA_VERSION,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


def global_polynomial_lower_bound_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"coeffs", "num_vars", "terms", "basis", "domain", "tol"}),
        "global_polynomial_lower_bound",
    )
    has_uni = "coeffs" in params and params["coeffs"] is not None
    has_multi = "terms" in params and params["terms"] is not None
    if has_uni and has_multi:
        raise SosExactQOracleError("Specify either univariate 'coeffs' or multivariate ('num_vars', 'terms'), not both.")
    if not has_uni and not has_multi:
        raise SosExactQOracleError("Action 'global_polynomial_lower_bound' requires 'coeffs' or ('num_vars', 'terms').")

    if has_uni:
        if "num_vars" in params or "basis" in params:
            raise SosExactQOracleError("Parameters 'num_vars'/'basis' are only valid for multivariate lower bounds.")
        coeffs = _parse_univariate_coeffs(params["coeffs"], "coeffs")
        tol = _assert_float_range(params.get("tol", 1e-8), 1e-12, 1.0, "tol")
        domain: tuple[Fraction, Fraction] | None = None
        if "domain" in params and params["domain"] is not None:
            raw_dom = params["domain"]
            if not isinstance(raw_dom, list) or len(raw_dom) != 2:
                raise SosExactQOracleError("Parameter 'domain' must be a 2-element list [a, b].")
            da = parse_exact_fraction(raw_dom[0], "domain[0]")
            db = parse_exact_fraction(raw_dom[1], "domain[1]")
            if not (da < db):
                raise SosExactQOracleError("Parameter 'domain' must satisfy a < b.")
            domain = (da, db)
        res = compute_univariate_lower_bound(coeffs, tol=tol, domain=domain)
    else:
        if "domain" in params and params["domain"] is not None:
            raise SosExactQOracleError("Parameter 'domain' is only supported for univariate lower bounds.")
        if "num_vars" not in params:
            raise SosExactQOracleError("Multivariate lower bound requires 'num_vars'.")
        num_vars = _assert_int_range(params["num_vars"], 1, MAX_VARS, "num_vars")
        poly = _parse_multivariate_poly(params["terms"], num_vars)
        tol = _assert_float_range(params.get("tol", 1e-4), 1e-7, 1.0, "tol")
        raw_basis = params.get("basis")
        parsed_basis = _parse_basis(raw_basis, num_vars) if raw_basis is not None else None
        res = compute_multivariate_lower_bound(poly, num_vars, tol=tol, basis=parsed_basis)

    return {
        "ok": True,
        "action": "global_polynomial_lower_bound",
        "schema_version": SCHEMA_VERSION,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


def newton_polytope_monomial_prune_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(
        params,
        frozenset({"num_vars", "terms", "include_constant", "include_witnesses"}),
        "newton_polytope_monomial_prune",
    )
    if "num_vars" not in params or "terms" not in params:
        raise SosExactQOracleError("Action 'newton_polytope_monomial_prune' requires 'num_vars' and 'terms'.")
    num_vars = _assert_int_range(params["num_vars"], 1, MAX_VARS, "num_vars")
    poly = _parse_multivariate_poly(params["terms"], num_vars)
    inc_const = _assert_bool(params.get("include_constant", False), "include_constant")
    inc_wit = _assert_bool(params.get("include_witnesses", True), "include_witnesses")
    res = compute_newton_polytope_pruning(poly, num_vars, include_constant=inc_const, include_witnesses=inc_wit)
    return {
        "ok": True,
        "action": "newton_polytope_monomial_prune",
        "schema_version": SCHEMA_VERSION,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Tool #127 / Engine #81: Exact-Q Sum-of-Squares (SOS) & Positivstellensatz "
                "Gram-Matrix Witness Oracle. Certifies univariate and multivariate polynomial "
                "nonnegativity via exact rational PSD Gram matrices and exact pivoted LDL^T "
                "factorizations, Putinar/Lukacs compact-interval Positivstellensatz certificates, "
                "certified global polynomial lower bounds, Motzkin non-SOS refutations & Artin "
                "Hilbert-17th SOS lifts, and exact 2D/nD half-Newton polytope monomial pruning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Exact-Q SOS oracle action to execute.",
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


SOS_POSITIVSTELLENSATZ_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = SOS_POSITIVSTELLENSATZ_SCHEMA
TOOL_SCHEMA: dict[str, Any] = SOS_POSITIVSTELLENSATZ_SCHEMA


# ---------------------------------------------------------------------------
# 11. 14-Invariant Self-Certification & Tamper-Evident SHA-256 Receipt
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


def certify_sos_positivstellensatz_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 14 real-world exact-Q SOS & Positivstellensatz invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Univariate strictly positive square-free degree-6 & degree-4 exact-Q SOS Gram + LDL^T
    # (x^2 + 1)^2 (x^2 - 2x + 2) + 1 = x^6 - 2x^5 + 4x^4 - 4x^3 + 5x^2 - 2x + 3 (square-free, strictly > 0)
    uni_deg6 = univariate_sos_witness_action({"coeffs": [3, -2, 5, -4, 4, -2, 1]})["result"]
    uni_deg4 = univariate_sos_witness_action({"coeffs": [2, -4, 6, -4, 1]})["result"]
    inv01 = (
        uni_deg6["is_sos"] is True
        and uni_deg6["verified"] is True
        and uni_deg6["gram_pd"] is True
        and uni_deg6["exact_identity_residual"] == "0"
        and uni_deg6["exact_sos_expansion_residual"] == "0"
        and uni_deg4["is_sos"] is True
        and uni_deg4["exact_identity_residual"] == "0"
    )

    # INV-02: Univariate boundary SOS with irrational real roots (x^2 - 2)^2 (x^2 + x + 1)
    # (x^2 - 2)^2 (x^2 + x + 1) = (x^4 - 4x^2 + 4)(x^2 + x + 1) = 4 + 4x - 4x^3 - 3x^4 + x^5 + x^6
    uni_irrat = univariate_sos_witness_action({"coeffs": [4, 4, 0, -4, -3, 1, 1]})["result"]
    inv02 = (
        uni_irrat["is_sos"] is True
        and uni_irrat["verified"] is True
        and uni_irrat["gram_psd"] is True
        and uni_irrat["gram_pd"] is False
        and uni_irrat["gram_rank"] < uni_irrat["gram_dim"]
        and uni_irrat["exact_identity_residual"] == "0"
        and uni_irrat["exact_sos_expansion_residual"] == "0"
    )

    # INV-03: Univariate negative counterexample detection (shallow -1/1000 dip near sqrt(2) + odd degree)
    uni_dip = univariate_sos_witness_action({"coeffs": ["3999/1000", 0, -4, 0, 1]})["result"]
    uni_odd = univariate_sos_witness_action({"coeffs": [100, 0, 0, 1]})["result"]
    inv03 = (
        uni_dip["is_sos"] is False
        and uni_dip["counterexample_verified"] is True
        and parse_exact_fraction(uni_dip["counterexample_value"]) < 0
        and uni_odd["is_sos"] is False
        and uni_odd["counterexample_verified"] is True
        and parse_exact_fraction(uni_odd["counterexample_value"]) < 0
    )

    # INV-04: Multivariate explicit candidate Gram verify + tamper rejection (negative curvature witness & residual)
    # p(x, y) = 2 x^4 + 2 x^3 y - x^2 y^2 + 5 y^4 on basis [x^2, y^2, xy]
    parrilo_terms = {"4,0": 2, "3,1": 2, "2,2": -1, "0,4": 5}
    parrilo_basis = [[2, 0], [0, 2], [1, 1]]
    parrilo_Q_good = [[2, -3, 1], [-3, 5, 0], [1, 0, 5]]
    parrilo_Q_nonpsd = [[2, 0, 1], [0, 5, 0], [1, 0, -1]]
    parrilo_Q_mismatch = [[2, -3, 1], [-3, 6, 0], [1, 0, 5]]
    mv_good = multivariate_gram_witness_verify_action(
        {"num_vars": 2, "terms": parrilo_terms, "basis": parrilo_basis, "gram_matrix": parrilo_Q_good}
    )["result"]
    mv_bad_psd = multivariate_gram_witness_verify_action(
        {"num_vars": 2, "terms": parrilo_terms, "basis": parrilo_basis, "gram_matrix": parrilo_Q_nonpsd}
    )["result"]
    mv_bad_id = multivariate_gram_witness_verify_action(
        {"num_vars": 2, "terms": parrilo_terms, "basis": parrilo_basis, "gram_matrix": parrilo_Q_mismatch}
    )["result"]
    inv04 = (
        mv_good["verified"] is True
        and mv_good["gram_psd"] is True
        and mv_good["identity_exact"] is True
        and mv_good["exact_identity_residual"] == "0"
        and mv_good["exact_sos_expansion_residual"] == "0"
        and mv_bad_psd["verified"] is False
        and mv_bad_psd["gram_psd"] is False
        and mv_bad_psd["negative_curvature_witness"] is not None
        and parse_exact_fraction(mv_bad_psd["negative_curvature_value"]) < 0
        and mv_bad_id["verified"] is False
        and mv_bad_id["identity_exact"] is False
    )

    # INV-05: Multivariate Gram synthesis from scratch (Parrilo 2D quartic + 3D quartic)
    mv_syn2 = multivariate_gram_witness_verify_action({"num_vars": 2, "terms": parrilo_terms})["result"]
    terms_3d = {"4,0,0": 1, "0,4,0": 1, "0,0,4": 1, "2,2,0": -1, "2,0,2": 2, "0,2,2": 2, "0,0,0": 1}
    mv_syn3 = multivariate_gram_witness_verify_action({"num_vars": 3, "terms": terms_3d})["result"]
    inv05 = (
        mv_syn2["is_sos"] is True
        and mv_syn2["verified"] is True
        and mv_syn2["exact_identity_residual"] == "0"
        and mv_syn3["is_sos"] is True
        and mv_syn3["verified"] is True
        and mv_syn3["exact_identity_residual"] == "0"
    )

    # INV-06: Motzkin polynomial M(x,y) = x^4 y^2 + x^2 y^4 - 3 x^2 y^2 + 1 exact non-SOS refutation (full & pruned!)
    motzkin_terms = {"4,2": 1, "2,4": 1, "2,2": -3, "0,0": 1}
    motzkin_pruned = multivariate_gram_witness_verify_action(
        {"num_vars": 2, "terms": motzkin_terms, "use_newton_pruning": True}
    )["result"]
    motzkin_full = multivariate_gram_witness_verify_action(
        {"num_vars": 2, "terms": motzkin_terms, "use_newton_pruning": False}
    )["result"]
    inv06 = (
        motzkin_pruned["is_sos"] is False
        and motzkin_pruned["sos_infeasible_certified"] is True
        and motzkin_pruned["verified"] is True
        and motzkin_pruned["dual_moment_refutation"] is not None
        and motzkin_pruned["dual_moment_refutation"]["valid"] is True
        and motzkin_full["is_sos"] is False
        and motzkin_full["sos_infeasible_certified"] is True
        and motzkin_full["verified"] is True
        and motzkin_full["basis_size"] == 10
    )

    # INV-07: Artin's Hilbert 17th Problem lift: (x^2 + y^2) M(x,y) IS an exact-Q Sum of Squares!
    motzkin_lift_terms = {"6,2": 1, "4,4": 2, "2,6": 1, "4,2": -3, "2,4": -3, "2,0": 1, "0,2": 1}
    motzkin_lift = multivariate_gram_witness_verify_action(
        {"num_vars": 2, "terms": motzkin_lift_terms, "use_newton_pruning": True}
    )["result"]
    inv07 = (
        motzkin_lift["is_sos"] is True
        and motzkin_lift["verified"] is True
        and motzkin_lift["gram_psd"] is True
        and motzkin_lift["exact_identity_residual"] == "0"
        and motzkin_lift["exact_sos_expansion_residual"] == "0"
        and motzkin_lift["gram_rank"] == 3
    )

    # INV-08: Putinar compact interval Positivstellensatz (odd degree with double+boundary roots, even non-global, & refutation)
    # p1(x) = x^3 - 3x + 2 = (x - 1)^2 (x + 2) >= 0 on [-2, 3]
    put_odd = putinar_interval_positivstellensatz_action({"coeffs": [2, -3, 0, 1], "a": -2, "b": 3, "gamma": 0})["result"]
    # p2(x) = -x^4 + 4x^2 + 1 >= 1 on [-2, 2] (negative for |x| > 2!)
    put_even = putinar_interval_positivstellensatz_action({"coeffs": [1, 0, 4, 0, -1], "a": -2, "b": 2, "gamma": 1})["result"]
    # Refutation: p1(x) >= 1/2 fails on [-2, 3] (at x = 1, p1(1) = 0 < 1/2)
    put_fail = putinar_interval_positivstellensatz_action({"coeffs": [2, -3, 0, 1], "a": -2, "b": 3, "gamma": "1/2"})["result"]
    inv08 = (
        put_odd["certified_nonnegative_on_interval"] is True
        and put_odd["verified"] is True
        and put_odd["exact_identity_residual"] == "0"
        and put_even["certified_nonnegative_on_interval"] is True
        and put_even["verified"] is True
        and put_even["exact_identity_residual"] == "0"
        and put_fail["certified_nonnegative_on_interval"] is False
        and put_fail["counterexample_verified"] is True
        and parse_exact_fraction(put_fail["counterexample_value"]) < 0
    )

    # INV-09: Global polynomial lower bound (univariate & multivariate exact-Q certified bounds)
    # Univariate: p(x) = (x - 1)^4 - 4(x - 1)^2 + 8 = x^4 - 4x^3 + 2x^2 + 4x + 5, true global min = 4
    lb_uni = global_polynomial_lower_bound_action({"coeffs": [5, 4, 2, -4, 1], "tol": 1e-8})["result"]
    # Multivariate: p(x, y) = x^4 + y^4 - 4xy + 5, true global min = 3 at (1,1) and (-1,-1)
    lb_mv = global_polynomial_lower_bound_action(
        {"num_vars": 2, "terms": {"4,0": 1, "0,4": 1, "1,1": -4, "0,0": 5}, "tol": 1e-4}
    )["result"]
    inv09 = (
        lb_uni["verified"] is True
        and lb_uni["exact_identity_residual"] == "0"
        and abs(lb_uni["certified_lower_bound_float"] - 4.0) < 1e-7
        and lb_uni["duality_gap_float"] <= 1e-7
        and lb_mv["verified"] is True
        and lb_mv["exact_identity_residual"] == "0"
        and abs(lb_mv["certified_lower_bound_float"] - 3.0) < 1e-3
    )

    # INV-10: Exact 2D & 3D half-Newton polytope pruning (Motzkin 10->4, Artin lift 15->8, Choi-Lam 3D 10->4)
    np_motz = newton_polytope_monomial_prune_action({"num_vars": 2, "terms": motzkin_terms})["result"]
    np_lift = newton_polytope_monomial_prune_action({"num_vars": 2, "terms": motzkin_lift_terms})["result"]
    choi_lam_terms = {"2,2,0": 1, "0,2,2": 1, "2,0,2": 1, "0,0,0": 1, "1,1,1": -4}
    np_choi = newton_polytope_monomial_prune_action({"num_vars": 3, "terms": choi_lam_terms})["result"]
    inv10 = (
        np_motz["full_basis_count"] == 10
        and np_motz["pruned_basis_count"] == 4
        and sorted(np_motz["pruned_monomials"]) == [[0, 0], [1, 1], [1, 2], [2, 1]]
        and np_lift["full_basis_count"] == 15
        and np_lift["pruned_basis_count"] == 8
        and np_choi["full_basis_count"] == 10
        and np_choi["pruned_basis_count"] == 4
        and sorted(np_choi["pruned_monomials"]) == [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]
    )

    # INV-11: Tool schema & unified dispatcher across all declared actions
    sch = get_openai_tool_schema()
    disp_check = dispatch_sos_positivstellensatz_oracle(
        {"action": "univariate_sos_witness", "params": {"coeffs": [1, 0, 1]}}
    )
    inv11 = (
        sch["type"] == "function"
        and sch["function"]["name"] == TOOL_NAME
        and tuple(sch["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 127
        and ENGINE_NUMBER == 81
        and disp_check["ok"] is True
        and disp_check["result"]["exact_identity_residual"] == "0"
    )

    # INV-12: Fail-closed adversarial probes (NaN, Inf, high degree > 12, malformed JSON, unknown action, bool-as-int, path traversal)
    bad_probes = [
        None,
        "{broken_json",
        {"action": "unknown_action"},
        {"action": "univariate_sos_witness", "params": {"coeffs": [float("nan"), 1]}},
        {"action": "univariate_sos_witness", "params": {"coeffs": [float("inf"), 1]}},
        {"action": "univariate_sos_witness", "params": {"coeffs": [1] * 15}},  # degree 14 > 12
        {"action": "multivariate_gram_witness_verify", "params": {"num_vars": True, "terms": {"0,0": 1}}},
        {"action": "putinar_interval_positivstellensatz", "params": {"coeffs": [1, 0, 1], "a": 2, "b": 1}},
        {"action": "certify_sos_positivstellensatz_suite", "params": {"out_path": "../../etc/passwd"}},
    ]
    bad_results = [dispatch_sos_positivstellensatz_oracle(p) for p in bad_probes]
    inv12 = all(isinstance(r, dict) and r.get("ok") is False for r in bad_results)
    if inv12:
        for r in bad_results:
            json.dumps(r, allow_nan=False)

    # INV-13: Determinism & Owner-Sovereign zero weight mutation
    d1 = _strict_dumps(dispatch_sos_positivstellensatz_oracle({"action": "univariate_sos_witness", "params": {"coeffs": [2, -2, 5, -4, 4, -2, 1]}}))
    d2 = _strict_dumps(dispatch_sos_positivstellensatz_oracle({"action": "univariate_sos_witness", "params": {"coeffs": [2, -2, 5, -4, 4, -2, 1]}}))
    os_contract = owner_sovereign_contract()
    inv13 = (
        d1 == d2
        and validate_owner_sovereign_contract(os_contract) is True
        and os_contract["base_weight_mutation"] == 0.0
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    inv14 = elapsed_ms < 4000.0

    checks: dict[str, bool] = {
        "inv01_univariate_strict_interior_sos_exact_q": inv01,
        "inv02_univariate_boundary_irrational_root_sos_exact_q": inv02,
        "inv03_univariate_negative_counterexample_exact_q": inv03,
        "inv04_multivariate_candidate_gram_verify_and_tamper_reject": inv04,
        "inv05_multivariate_gram_synthesis_interior_exact_q": inv05,
        "inv06_motzkin_non_sos_refutation_exact_q": inv06,
        "inv07_hilbert17_artin_motzkin_multiplier_exact_q_sos": inv07,
        "inv08_putinar_interval_positivstellensatz_even_and_odd_exact_q": inv08,
        "inv09_global_polynomial_lower_bound_univariate_and_multivariate": inv09,
        "inv10_newton_polytope_2d_and_nd_exact_lattice_pruning": inv10,
        "inv11_tool_schema_and_unified_dispatch": inv11,
        "inv12_fuzzer_proof_fail_closed_and_degree_cap": inv12,
        "inv13_determinism_and_owner_sovereign_zero_mutation": inv13,
        "inv14_bounded_runtime_sub_4s": inv14,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "univariate_deg6_gram_rank": uni_deg6["gram_rank"],
        "univariate_irrational_root_rank": uni_irrat["gram_rank"],
        "univariate_dip_counterexample_x": uni_dip["counterexample_x"],
        "motzkin_degree3_sos_feasible": motzkin_full["is_sos"],
        "motzkin_dual_moment_functional": motzkin_pruned["dual_moment_refutation"]["linear_functional_value"],
        "artin_motzkin_lift_sos_verified": motzkin_lift["verified"],
        "artin_motzkin_lift_gram_rank": motzkin_lift["gram_rank"],
        "putinar_odd_interval_residual": put_odd["exact_identity_residual"],
        "putinar_even_interval_residual": put_even["exact_identity_residual"],
        "global_lb_univariate": lb_uni["certified_lower_bound_float"],
        "global_lb_multivariate": lb_mv["certified_lower_bound_float"],
        "newton_motzkin_pruned": f"{np_motz['full_basis_count']}->{np_motz['pruned_basis_count']}",
        "newton_artin_lift_pruned": f"{np_lift['full_basis_count']}->{np_lift['pruned_basis_count']}",
        "newton_choi_lam_3d_pruned": f"{np_choi['full_basis_count']}->{np_choi['pruned_basis_count']}",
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
            raise SosExactQOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


def dispatch_sos_positivstellensatz_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Tool #127 / Engine #81."""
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

        if action_name == "univariate_sos_witness":
            res = univariate_sos_witness_action(p_dict)
        elif action_name == "multivariate_gram_witness_verify":
            res = multivariate_gram_witness_verify_action(p_dict)
        elif action_name == "putinar_interval_positivstellensatz":
            res = putinar_interval_positivstellensatz_action(p_dict)
        elif action_name == "global_polynomial_lower_bound":
            res = global_polynomial_lower_bound_action(p_dict)
        elif action_name == "newton_polytope_monomial_prune":
            res = newton_polytope_monomial_prune_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_sos_positivstellensatz_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_sos_positivstellensatz_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_sos_positivstellensatz_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (SosExactQOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_sos_positivstellensatz_oracle = dispatch_sos_positivstellensatz_oracle
run_sos_positivstellensatz_exact_q_gram_witness_oracle = dispatch_sos_positivstellensatz_oracle
dispatch_sos_positivstellensatz_exact_q_gram_witness_oracle = dispatch_sos_positivstellensatz_oracle
run_tool = dispatch_sos_positivstellensatz_oracle
dispatch_tool = dispatch_sos_positivstellensatz_oracle
execute_tool = dispatch_sos_positivstellensatz_oracle
certify_oracle = certify_sos_positivstellensatz_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-47C — Tool #127 / Engine #81: Exact-Q Sum-of-Squares (SOS) & "
            "Positivstellensatz Gram-Matrix Witness Oracle."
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
        help="Run full 14-invariant certification and seal audits/sos_positivstellensatz_exact_q_cert.json.",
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
        res = dispatch_sos_positivstellensatz_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_sos_positivstellensatz_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_sos_positivstellensatz_oracle(out_path=out_p, seed=args.seed)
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
    "MAX_DEGREE",
    "MAX_VARS",
    "MAX_BASIS_SIZE",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "SosExactQOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "parse_exact_fraction",
    "frac_str",
    "frac_float",
    "exact_matrix_symmetry_check",
    "exact_pivoted_ldlt",
    "exact_bareiss_determinant",
    "exact_sylvester_leading_minors",
    "exact_nullspace_basis",
    "exact_solve_linear_system_particular",
    "exact_min_norm_solution",
    "upoly_trim",
    "upoly_deg",
    "upoly_eval",
    "upoly_add",
    "upoly_sub",
    "upoly_scale",
    "upoly_mul",
    "upoly_pow",
    "upoly_divmod",
    "upoly_gcd",
    "upoly_deriv",
    "upoly_square_free_decomposition",
    "upoly_split_square_and_squarefree",
    "sturm_sequence_squarefree",
    "sturm_count_real_roots_all",
    "sturm_count_real_roots_positive",
    "sturm_isolate_real_roots",
    "find_exact_negative_point_univariate",
    "compute_univariate_sos_witness",
    "mpoly_clean",
    "mpoly_add",
    "mpoly_sub",
    "mpoly_mul",
    "mpoly_scale",
    "mpoly_eval",
    "mpoly_total_degree",
    "enumerate_monomials_up_to_degree",
    "compute_newton_polytope_pruning",
    "verify_candidate_multivariate_gram",
    "synthesize_and_verify_multivariate_gram",
    "compute_putinar_interval_positivstellensatz",
    "compute_univariate_lower_bound",
    "compute_multivariate_lower_bound",
    "univariate_sos_witness_action",
    "multivariate_gram_witness_verify_action",
    "putinar_interval_positivstellensatz_action",
    "global_polynomial_lower_bound_action",
    "newton_polytope_monomial_prune_action",
    "SOS_POSITIVSTELLENSATZ_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "verify_certification_receipt",
    "certify_sos_positivstellensatz_oracle",
    "certify_oracle",
    "dispatch_sos_positivstellensatz_oracle",
    "run_sos_positivstellensatz_oracle",
    "run_sos_positivstellensatz_exact_q_gram_witness_oracle",
    "dispatch_sos_positivstellensatz_exact_q_gram_witness_oracle",
    "run_tool",
    "dispatch_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
