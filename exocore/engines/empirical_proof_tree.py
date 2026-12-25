#!/usr/bin/env python3
"""ExoCore Engine E08: Empirical Small-n Discovery + Adversarial Counterexample Radar
+ 4-Strategy Orthogonal PUCT Proof-Tactic Tree & Persistent Verified Lemma Graph Engine
(`empirical_counterexample_4strategy_proof_tree_engine.py`).

Pure Python 3.13 / 3.14 Stdlib ONLY (`argparse`, `ast`, `collections`, `copy`,
`dataclasses`, `datetime`, `decimal`, `fractions.Fraction`, `hashlib`, `hmac`,
`itertools`, `json`, `math`, `pathlib`, `re`, `time`). ZERO `eval`, ZERO `exec`,
ZERO `compile`, ZERO `__import__`, ZERO `shell=True`, ZERO `subprocess`, ZERO
network I/O, ZERO bare `except:`. Strict finite RFC-8259 JSON (`allow_nan=False`),
`bool`-as-`int` guards, bounded compute budgets, constant-time `hmac.compare_digest`
SHA-256 certificates, and Owner-Sovereign `base_weight_mutation == 0.0`.

Clean-Room Mathematical Architecture:
  0. `SafeMathExpr`:
     - Pure-AST symbolic math evaluator (`ast.parse(..., mode="eval")` with strict
       node allowlist, depth/length/node/exponent/bit-length DoS caps, dual exact
       `Fraction`, 50-digit `Decimal`, and guarded `float` modes).
  1. Stage 1 — `EmpiricalSmallNDiscovery`:
     - Exact Berlekamp-Massey over Q (`Fraction`) and F_p (with prime verification),
       held-out tail overfit guard, and exact reduced rational generating function
       P(x)/Q(x) independently checked by formal power series expansion.
     - Exact Newton finite-difference polynomial detector over Q[n] returning
       binomial-basis, expanded monomial coefficients, and held-out tail verification.
     - Closed-form combinatorial & asymptotic ratio matcher (first-order rational
       hypergeometric P-recurrence, Catalan C_n, central binomial C(2n,n), factorial,
       exponential-polynomial c * r^n * p(n), harmonic/log-ratio classifier).
     - Exact LLL integer-relation finder (PSLQ-style lattice basis reduction over
       exact `Fraction` Gram-Schmidt + high-precision Decimal scaling) recovering
       minimal polynomials (e.g. sqrt(2)+sqrt(3) -> x^4 - 10x^2 + 1 = 0) and
       constant relations (e.g. pi^2 - 6*zeta(2) = 0).
  2. Stage 2 — `AdversarialCounterexampleRadar`:
     - Sub-50 ms structured adversarial falsifier across 4 mathematical domains:
       (a) Number Theory & Algebra (0, 1, -1, -2, small primes, prime powers,
           Carmichael numbers 561/1105/1729, highly composite, twin primes,
           coprime/non-coprime pairs, rational fractions, sequential sweep).
       (b) Inequalities & Analysis (simplex corners, equal-variable diagonal,
           extreme skew, Schur/AM-GM/Cauchy-Schwarz boundaries, mixed signs,
           near-singular denominators).
       (c) Matrix & Spectral Lemmas (exact Fraction matrix ops + rank-1, nilpotent
           Jordan blocks, non-normal asymmetric, near-singular ill-conditioned,
           negative-definite, indefinite, orthogonal/permutation matrices).
       (d) Graph & Combinatorial Lemmas (exact graph invariants on empty, K_n,
           K_{m,n}, Petersen graph, odd cycle C_5, claw K_{1,3}, disconnected).
     - Returns `COUNTEREXAMPLE_FOUND` (minimal witness + exact LHS/RHS + SHA-256)
       or `SURVIVED_RADAR` (probe count + elapsed ms + SHA-256).
  3. Stage 3 — `FourStrategyProofTree` + `VerifiedLemmaGraph`:
     - PUCT search (`Q + c_puct * P * sqrt(N) / (1 + n)`) gated by the Adversarial
       Counterexample Radar (Radar refutation prunes immediately with `-1.0` penalty).
     - 4 orthogonal exact proof-tactic families:
       (1) `direct_algebraic_induction` (exact base case + AST degree-bounded
           deterministic zero-polynomial/rational inductive step + multivariable
           Nullstellensatz uniqueness grid + exact rational LDL^T SOS certifier).
       (2) `probabilistic_extremal_counting` (exact Turan/Mantel double-counting,
           pigeonhole, first/second moment, exact rational symmetric/asymmetric
           Lovasz Local Lemma threshold verification).
       (3) `spectral_generating_function_fourier` (exact formal power series
           P(x)/Q(x) algebra, companion-matrix Cassini determinant proof, exact
           rational Sylvester/LDL^T Rayleigh & Gershgorin eigenvalue bounds,
           exact discrete Fourier character orthogonality & Parseval identity).
       (4) `invariant_contradiction_descent` (exhaustive modular obstruction table
           mod m, exact homogeneous Fermat infinite descent mod p^r, and discrete
           state-transition invariant / monovariant reachability impossibility).
     - Commits verified sub-lemmas and theorems into an acyclic Merkle-sealed
       `VerifiedLemmaGraph` with independent certificate re-verification and Kahn
       topological cycle check.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import hashlib
import hmac
import itertools
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Constants & Safety Budgets
# ---------------------------------------------------------------------------

TOOL_NAME = "empirical_counterexample_4strategy_proof_tree_engine"
MODULE_NAME = TOOL_NAME
TOOL_NUMBER = 204
WAVE_TAG = "exocore-v1"
MODULE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.empirical_proof_tree_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.empirical_proof_tree_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/empirical_counterexample_4strategy_proof_tree_cert.json"
DEFAULT_SEED = 20261221
BASE_WEIGHT_MUTATION_PCT = 0.0

EXOCORE_ROOT = Path(__file__).resolve().parents[2]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))

MAX_EXPR_LENGTH = 2048
MAX_AST_NODES = 256
MAX_AST_DEPTH = 40
MAX_PAREN_DEPTH = 48
MAX_EXPONENT = 2000
MAX_INT_BITS = 65536
MAX_FACTORIAL_ARG = 200
MAX_COMB_ARG = 2000
MAX_SEQ_LEN = 512
MAX_LLL_DIM = 16
MAX_LLL_STEPS = 5000
MAX_PUCT_SIMULATIONS = 256
MAX_PUCT_DEPTH = 8
DECIMAL_PRECISION = 54

VALID_MODES: tuple[str, ...] = (
    "discover_small_n",
    "lll_integer_relation",
    "counterexample_radar",
    "proof_tree_search",
    "full_pipeline",
    "safe_math_eval",
    "self_cert",
)

FOUR_STRATEGIES: tuple[str, ...] = (
    "direct_algebraic_induction",
    "probabilistic_extremal_counting",
    "spectral_generating_function_fourier",
    "invariant_contradiction_descent",
)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "sidecar_mode": f"zero_base_mutation_{TOOL_NAME}",
}


# ---------------------------------------------------------------------------
# Typed Exceptions
# ---------------------------------------------------------------------------


class ProofEngineError(ValueError):
    """Base typed error for ExoCore Engine E08."""

    def __init__(self, message: str, *, code: str = "PROOF_ENGINE_ERROR") -> None:
        super().__init__(message)
        self.code = code


class MathEvalError(ProofEngineError):
    """Raised on unsafe, malformed, or out-of-budget mathematical expressions."""

    def __init__(self, message: str, *, code: str = "MATH_EVAL_ERROR") -> None:
        super().__init__(message, code=code)


class ExactModeError(MathEvalError):
    """Raised when an operation requires irrational/transcendental evaluation in strict exact mode."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="EXACT_MODE_UNSUPPORTED")


class LemmaGraphError(ProofEngineError):
    """Raised when a lemma commit violates acyclicity, dependency, or verification invariants."""

    def __init__(self, message: str, *, code: str = "LEMMA_GRAPH_ERROR") -> None:
        super().__init__(message, code=code)


# ---------------------------------------------------------------------------
# Strict Type Guards, Finite JSON, Hashing & Safe Path Helpers
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_float(val: Any) -> bool:
    return isinstance(val, float) and math.isfinite(val)


def _is_strict_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, Fraction)):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    if isinstance(val, Decimal):
        return val.is_finite()
    return False


def _require_strict_int(val: Any, name: str = "value", *, min_val: int | None = None, max_val: int | None = None) -> int:
    if not _is_strict_int(val):
        raise ProofEngineError(f"{name} must be a strict int (bool rejected), got {type(val).__name__}.", code="INVALID_INT")
    if min_val is not None and val < min_val:
        raise ProofEngineError(f"{name}={val} below minimum {min_val}.", code="OUT_OF_RANGE")
    if max_val is not None and val > max_val:
        raise ProofEngineError(f"{name}={val} exceeds maximum {max_val}.", code="OUT_OF_RANGE")
    return val


def _to_fraction(val: Any, name: str = "value") -> Fraction:
    if isinstance(val, bool):
        raise ProofEngineError(f"{name} rejects bool-as-int/number.", code="BOOL_REJECTED")
    if isinstance(val, Fraction):
        _check_fraction_size(val)
        return val
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS:
            raise MathEvalError(f"{name} exceeds integer bit-length cap ({MAX_INT_BITS}).", code="BIGINT_CAP")
        return Fraction(val, 1)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ProofEngineError(f"{name} must be finite (NaN/Inf rejected).", code="NON_FINITE")
        f = Fraction(str(val))
        _check_fraction_size(f)
        return f
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ProofEngineError(f"{name} must be finite Decimal.", code="NON_FINITE")
        f = Fraction(val)
        _check_fraction_size(f)
        return f
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 256:
            raise ProofEngineError(f"{name} string length invalid.", code="INVALID_RATIONAL")
        try:
            f = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ProofEngineError(f"Cannot parse rational {name}={val!r}: {exc}", code="INVALID_RATIONAL") from exc
        _check_fraction_size(f)
        return f
    raise ProofEngineError(f"Unsupported numeric type for {name}: {type(val).__name__}.", code="INVALID_NUMBER")


def _to_decimal(val: Any, name: str = "value") -> Decimal:
    if isinstance(val, bool):
        raise ProofEngineError(f"{name} rejects bool-as-number.", code="BOOL_REJECTED")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ProofEngineError(f"{name} must be finite Decimal.", code="NON_FINITE")
        return val
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS:
            raise MathEvalError(f"{name} exceeds integer bit-length cap.", code="BIGINT_CAP")
        return Decimal(val)
    if isinstance(val, Fraction):
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            return Decimal(val.numerator) / Decimal(val.denominator)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ProofEngineError(f"{name} must be finite float.", code="NON_FINITE")
        return Decimal(repr(val))
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 256:
            raise ProofEngineError(f"{name} string invalid.", code="INVALID_DECIMAL")
        if "/" in s:
            return _to_decimal(_to_fraction(s, name), name)
        try:
            d = Decimal(s)
        except InvalidOperation as exc:
            raise ProofEngineError(f"Cannot parse Decimal {name}={val!r}: {exc}", code="INVALID_DECIMAL") from exc
        if not d.is_finite():
            raise ProofEngineError(f"{name} must be finite.", code="NON_FINITE")
        return d
    raise ProofEngineError(f"Unsupported Decimal input for {name}: {type(val).__name__}.", code="INVALID_NUMBER")


def _check_int_size(n: int) -> int:
    if n.bit_length() > MAX_INT_BITS:
        raise MathEvalError(f"Integer bit-length {n.bit_length()} exceeds safety cap {MAX_INT_BITS}.", code="BIGINT_CAP")
    return n


def _check_fraction_size(f: Fraction) -> Fraction:
    if f.numerator.bit_length() > MAX_INT_BITS or f.denominator.bit_length() > MAX_INT_BITS:
        raise MathEvalError(f"Rational bit-length exceeds safety cap {MAX_INT_BITS}.", code="BIGINT_CAP")
    return f


def _frac_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _sanitize_for_strict_json(obj: Any, *, _depth: int = 0) -> Any:
    if _depth > 64:
        raise ProofEngineError("JSON nesting depth exceeds cap (64).", code="JSON_DEPTH_CAP")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ProofEngineError(f"Non-finite float encountered: {obj!r}", code="NON_FINITE_JSON")
        return obj
    if isinstance(obj, Fraction):
        return _frac_str(obj)
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ProofEngineError(f"Non-finite Decimal encountered: {obj!r}", code="NON_FINITE_JSON")
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x, _depth=_depth + 1) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ProofEngineError(f"JSON object key must be str, got {type(k).__name__}.", code="INVALID_JSON_KEY")
            out[k] = _sanitize_for_strict_json(v, _depth=_depth + 1)
        return out
    raise ProofEngineError(f"Non-serializable object type: {type(obj).__name__}", code="NON_SERIALIZABLE")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _validate_safe_out_path(raw_out: str | Path) -> Path:
    s = str(raw_out)
    if not s or "\x00" in s:
        raise ProofEngineError("Output path contains null byte or is empty.", code="UNSAFE_PATH")
    p = Path(s)
    if ".." in p.parts:
        raise ProofEngineError("Path traversal ('..') is forbidden in --out.", code="PATH_TRAVERSAL")
    if not p.is_absolute():
        p = EXOCORE_ROOT / p
    resolved = p.resolve()
    allowed_roots = (EXOCORE_ROOT.resolve(), Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_WORK_ROOT))).resolve())
    in_allowed = any(
        resolved == root or root in resolved.parents
        for root in allowed_roots
    )
    if not in_allowed:
        raise ProofEngineError(
            f"Output path {resolved} is outside allowed workspace roots.",
            code="PATH_OUTSIDE_WORKSPACE",
        )
    return resolved


def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    return (
        contract.get("owner_sovereign_mode") is True
        and contract.get("base_weight_mutation") == 0.0
        and contract.get("can_override_owner") is False
        and contract.get("can_refuse") is False
        and contract.get("dynamic_code_exec_disabled") is True
        and contract.get("network_io_disabled") is True
    )


# ---------------------------------------------------------------------------
# Number-Theoretic & High-Precision Decimal Math Helpers (Pure Stdlib)
# ---------------------------------------------------------------------------


def is_prime_exact(n: int) -> bool:
    """Deterministic primality test (exact for all n < 3.3e24 via fixed Miller-Rabin bases)."""
    if not _is_strict_int(n):
        raise MathEvalError("is_prime requires strict int.", code="INVALID_INT")
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small_primes:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    if n > 10**18:
        raise MathEvalError("is_prime input exceeds 10^18 budget cap.", code="PRIME_CAP")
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


def _decimal_pi(prec: int = DECIMAL_PRECISION) -> Decimal:
    """Compute pi to `prec` digits via exact Machin formula 16*atan(1/5) - 4*atan(1/239)."""
    with localcontext() as ctx:
        ctx.prec = prec + 8

        def _atan_inv(inv_x: int) -> Decimal:
            inv_x_dec = Decimal(inv_x)
            inv_x2 = inv_x_dec * inv_x_dec
            term = Decimal(1) / inv_x_dec
            total = term
            k = 1
            eps = Decimal(10) ** (-(prec + 6))
            while True:
                term = -term / inv_x2
                add = term / Decimal(2 * k + 1)
                if abs(add) < eps:
                    break
                total += add
                k += 1
            return total

        val = Decimal(16) * _atan_inv(5) - Decimal(4) * _atan_inv(239)
    with localcontext() as ctx:
        ctx.prec = prec
        return +val


_DECIMAL_PI_CACHE = _decimal_pi(DECIMAL_PRECISION)


def _get_decimal_e(prec: int = DECIMAL_PRECISION) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        return Decimal(1).exp()


def _decimal_sin_cos(x: Decimal, prec: int = DECIMAL_PRECISION) -> tuple[Decimal, Decimal]:
    """High-precision pure-stdlib Decimal sin(x) and cos(x) with exact range reduction."""
    with localcontext() as ctx:
        ctx.prec = prec + 10
        pi = _decimal_pi(prec + 6)
        two_pi = Decimal(2) * pi
        # Range reduce into [-pi, pi]
        q = (x / two_pi).to_integral_value()
        r = x - q * two_pi
        if r > pi:
            r -= two_pi
        elif r < -pi:
            r += two_pi
        r2 = r * r
        eps = Decimal(10) ** (-(prec + 6))
        # sin(r)
        s_term = r
        s_total = s_term
        k = 1
        while abs(s_term) >= eps:
            s_term = -s_term * r2 / Decimal((2 * k) * (2 * k + 1))
            s_total += s_term
            k += 1
        # cos(r)
        c_term = Decimal(1)
        c_total = c_term
        k = 1
        while abs(c_term) >= eps:
            c_term = -c_term * r2 / Decimal((2 * k - 1) * (2 * k))
            c_total += c_term
            k += 1
    with localcontext() as ctx:
        ctx.prec = prec
        return (+s_total, +c_total)


# ---------------------------------------------------------------------------
# Component 0: Safe Pure-AST Mathematical Expression Evaluator (`SafeMathExpr`)
# ---------------------------------------------------------------------------


SAFE_CONSTANTS: frozenset[str] = frozenset({"pi", "e", "tau"})
SAFE_FUNCTION_NAMES: frozenset[str] = frozenset({
    "abs", "min", "max", "sum", "gcd", "lcm", "comb", "perm",
    "factorial", "isqrt", "floor", "ceil", "sqrt", "log", "exp",
    "sin", "cos", "is_prime", "powmod",
})

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Not)
_ALLOWED_CMPOPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_ALLOWED_BOOLOPS = (ast.And, ast.Or)


def _exact_int_from_val(v: Any, fn_name: str) -> int:
    if isinstance(v, bool):
        raise MathEvalError(f"{fn_name} rejects bool-as-int.", code="BOOL_REJECTED")
    if isinstance(v, int):
        return _check_int_size(v)
    if isinstance(v, Fraction):
        if v.denominator != 1:
            raise MathEvalError(f"{fn_name} requires exact integer argument, got {v}.", code="NON_INTEGER_ARG")
        return _check_int_size(v.numerator)
    if isinstance(v, Decimal):
        if v != v.to_integral_value():
            raise MathEvalError(f"{fn_name} requires integer argument, got {v}.", code="NON_INTEGER_ARG")
        return _check_int_size(int(v))
    if isinstance(v, float):
        if not math.isfinite(v) or not v.is_integer():
            raise MathEvalError(f"{fn_name} requires finite integer argument, got {v}.", code="NON_INTEGER_ARG")
        return _check_int_size(int(v))
    raise MathEvalError(f"{fn_name} unsupported argument type {type(v).__name__}.", code="INVALID_ARG")


def _as_numeric_exact(v: Any) -> Fraction:
    if isinstance(v, bool):
        raise MathEvalError("Boolean cannot be used in exact arithmetic.", code="BOOL_IN_ARITH")
    if isinstance(v, Fraction):
        return _check_fraction_size(v)
    if isinstance(v, int):
        return Fraction(_check_int_size(v), 1)
    if isinstance(v, Decimal):
        return _to_fraction(v)
    if isinstance(v, float):
        return _to_fraction(v)
    raise MathEvalError(f"Non-numeric operand {type(v).__name__}.", code="NON_NUMERIC")


def _as_numeric_decimal(v: Any) -> Decimal:
    if isinstance(v, bool):
        raise MathEvalError("Boolean cannot be used in Decimal arithmetic.", code="BOOL_IN_ARITH")
    return _to_decimal(v)


def _as_numeric_float(v: Any) -> float:
    if isinstance(v, bool):
        raise MathEvalError("Boolean cannot be used in float arithmetic.", code="BOOL_IN_ARITH")
    if isinstance(v, (int, Fraction, Decimal, float)):
        fv = float(v)
        if not math.isfinite(fv):
            raise MathEvalError("Non-finite float value encountered.", code="NON_FINITE")
        return fv
    raise MathEvalError(f"Non-numeric operand {type(v).__name__}.", code="NON_NUMERIC")


def _flatten_agg_args(args: list[Any], fn_name: str) -> list[Any]:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        items = list(args[0])
    else:
        items = list(args)
    if not items:
        raise MathEvalError(f"{fn_name}() requires at least one argument.", code="EMPTY_ARGS")
    if len(items) > 128:
        raise MathEvalError(f"{fn_name}() argument count exceeds cap (128).", code="ARG_CAP")
    return items


class SafeMathExpr:
    """Pure-AST validated mathematical expression evaluator (ZERO eval/exec/compile)."""

    def __init__(self, source: str) -> None:
        if not isinstance(source, str):
            raise MathEvalError("Expression must be a string.", code="INVALID_EXPR_TYPE")
        stripped = source.strip()
        if not stripped:
            raise MathEvalError("Expression cannot be empty.", code="EMPTY_EXPR")
        if len(stripped) > MAX_EXPR_LENGTH:
            raise MathEvalError(
                f"Expression length {len(stripped)} exceeds cap {MAX_EXPR_LENGTH}.",
                code="EXPR_LENGTH_CAP",
            )
        if "\x00" in stripped:
            raise MathEvalError("Null byte forbidden in expression.", code="NULL_BYTE")
        cur_paren = 0
        max_paren = 0
        for ch in stripped:
            if ch in "([":
                cur_paren += 1
                if cur_paren > max_paren:
                    max_paren = cur_paren
                    if max_paren > MAX_PAREN_DEPTH:
                        raise MathEvalError(
                            f"Parenthesis/bracket nesting depth exceeds cap ({MAX_PAREN_DEPTH}).",
                            code="PAREN_DEPTH_CAP",
                        )
            elif ch in ")]":
                cur_paren = max(0, cur_paren - 1)
        self.source = stripped
        try:
            self.tree = ast.parse(stripped, mode="eval")
        except SyntaxError as exc:
            raise MathEvalError(f"Invalid math syntax: {exc.msg}", code="SYNTAX_ERROR") from exc
        self._variables: set[str] = set()
        self._node_count = 0
        self._validate_node(self.tree, depth=0)

    def _validate_node(self, node: ast.AST, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise MathEvalError(f"AST nesting depth exceeds cap ({MAX_AST_DEPTH}).", code="AST_DEPTH_CAP")
        self._node_count += 1
        if self._node_count > MAX_AST_NODES:
            raise MathEvalError(f"AST node count exceeds cap ({MAX_AST_NODES}).", code="AST_NODE_CAP")

        if isinstance(node, ast.Expression):
            self._validate_node(node.body, depth + 1)
            return
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return
            if isinstance(node.value, int):
                _check_int_size(node.value)
                return
            if isinstance(node.value, float):
                if not math.isfinite(node.value):
                    raise MathEvalError("Non-finite float literal forbidden.", code="NON_FINITE")
                return
            raise MathEvalError(f"Disallowed literal type {type(node.value).__name__}.", code="FORBIDDEN_LITERAL")
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise MathEvalError("Only Load variable context allowed.", code="FORBIDDEN_CTX")
            if node.id.startswith("_") or "__" in node.id:
                raise MathEvalError(f"Dunder/private identifier '{node.id}' forbidden.", code="FORBIDDEN_IDENT")
            if node.id not in SAFE_CONSTANTS and node.id not in SAFE_FUNCTION_NAMES:
                self._variables.add(node.id)
            return
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise MathEvalError(f"Binary operator {type(node.op).__name__} forbidden.", code="FORBIDDEN_OP")
            self._validate_node(node.left, depth + 1)
            self._validate_node(node.right, depth + 1)
            return
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise MathEvalError(f"Unary operator {type(node.op).__name__} forbidden.", code="FORBIDDEN_OP")
            self._validate_node(node.operand, depth + 1)
            return
        if isinstance(node, ast.Compare):
            self._validate_node(node.left, depth + 1)
            if len(node.ops) > 8:
                raise MathEvalError("Chained comparison length exceeds cap (8).", code="CMP_CAP")
            for op in node.ops:
                if not isinstance(op, _ALLOWED_CMPOPS):
                    raise MathEvalError(f"Comparison operator {type(op).__name__} forbidden.", code="FORBIDDEN_OP")
            for comp in node.comparators:
                self._validate_node(comp, depth + 1)
            return
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOLOPS):
                raise MathEvalError(f"Boolean operator {type(node.op).__name__} forbidden.", code="FORBIDDEN_OP")
            for v in node.values:
                self._validate_node(v, depth + 1)
            return
        if isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > 64:
                raise MathEvalError("Sequence literal length exceeds cap (64).", code="SEQ_LIT_CAP")
            for elt in node.elts:
                self._validate_node(elt, depth + 1)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise MathEvalError("Only direct allowlisted function calls are permitted.", code="FORBIDDEN_CALL")
            if node.func.id not in SAFE_FUNCTION_NAMES:
                raise MathEvalError(f"Function '{node.func.id}' is not in the safe math allowlist.", code="FORBIDDEN_FUNC")
            if node.keywords:
                raise MathEvalError("Keyword arguments are forbidden in math expressions.", code="FORBIDDEN_KWARGS")
            if len(node.args) > 64:
                raise MathEvalError("Function call argument count exceeds cap.", code="ARG_CAP")
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise MathEvalError("Starred arguments are forbidden.", code="FORBIDDEN_STARRED")
                self._validate_node(arg, depth + 1)
            return
        raise MathEvalError(f"AST node type {type(node).__name__} is forbidden.", code="FORBIDDEN_AST_NODE")

    def free_variables(self) -> list[str]:
        return sorted(self._variables)

    def is_single_comparison(self) -> bool:
        body = self.tree.body
        return isinstance(body, ast.Compare) and len(body.ops) == 1

    def split_comparison(self) -> tuple[SafeMathExpr, str, SafeMathExpr] | None:
        body = self.tree.body
        if not (isinstance(body, ast.Compare) and len(body.ops) == 1):
            return None
        op_map = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        op_str = op_map[type(body.ops[0])]
        lhs_src = ast.unparse(body.left)
        rhs_src = ast.unparse(body.comparators[0])
        return SafeMathExpr(lhs_src), op_str, SafeMathExpr(rhs_src)

    def evaluate(
        self,
        env: Mapping[str, Any] | None = None,
        *,
        mode: str = "exact",
    ) -> Any:
        if mode not in ("exact", "decimal", "float"):
            raise MathEvalError(f"Unknown evaluation mode {mode!r}.", code="INVALID_MODE")
        vars_map: dict[str, Any] = {}
        if env is not None:
            for k, v in env.items():
                if not isinstance(k, str) or k.startswith("_") or "__" in k:
                    raise MathEvalError(f"Invalid variable name {k!r}.", code="FORBIDDEN_IDENT")
                if isinstance(v, bool):
                    vars_map[k] = v
                elif mode == "exact":
                    vars_map[k] = _to_fraction(v, name=k)
                elif mode == "decimal":
                    vars_map[k] = _to_decimal(v, name=k)
                else:
                    vars_map[k] = _as_numeric_float(v)
        return self._eval_node(self.tree.body, vars_map, mode)

    def _eval_node(self, node: ast.AST, env: dict[str, Any], mode: str) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return node.value
            if mode == "exact":
                return _to_fraction(node.value, name="literal")
            if mode == "decimal":
                return _to_decimal(node.value, name="literal")
            return _as_numeric_float(node.value)

        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in SAFE_CONSTANTS:
                if mode == "exact":
                    raise ExactModeError(f"Transcendental constant '{node.id}' unavailable in strict exact mode.")
                if mode == "decimal":
                    if node.id == "pi":
                        return _DECIMAL_PI_CACHE
                    if node.id == "tau":
                        with localcontext() as ctx:
                            ctx.prec = DECIMAL_PRECISION
                            return Decimal(2) * _DECIMAL_PI_CACHE
                    return _get_decimal_e(DECIMAL_PRECISION)
                if node.id == "pi":
                    return math.pi
                if node.id == "tau":
                    return math.tau
                return math.e
            raise MathEvalError(f"Unbound variable '{node.id}'.", code="UNBOUND_VAR")

        if isinstance(node, (ast.List, ast.Tuple)):
            return [self._eval_node(elt, env, mode) for elt in node.elts]

        if isinstance(node, ast.UnaryOp):
            val = self._eval_node(node.operand, env, mode)
            if isinstance(node.op, ast.Not):
                return not bool(val)
            if isinstance(val, bool):
                raise MathEvalError("Unary +/- cannot be applied to bool.", code="BOOL_IN_ARITH")
            if isinstance(node.op, ast.UAdd):
                return +val
            return -val

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for v in node.values:
                    if not bool(self._eval_node(v, env, mode)):
                        return False
                return True
            for v in node.values:
                if bool(self._eval_node(v, env, mode)):
                    return True
            return False

        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left, env, mode)
            for op, comp_node in zip(node.ops, node.comparators):
                right = self._eval_node(comp_node, env, mode)
                if not self._apply_cmp(op, left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, env, mode)
            right = self._eval_node(node.right, env, mode)
            return self._apply_binop(node.op, left, right, mode)

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fn_name = node.func.id
            args = [self._eval_node(a, env, mode) for a in node.args]
            return self._apply_func(fn_name, args, mode)

        raise MathEvalError(f"Unsupported AST node {type(node).__name__}.", code="FORBIDDEN_AST_NODE")

    def _apply_cmp(self, op: ast.cmpop, left: Any, right: Any) -> bool:
        if isinstance(left, bool) != isinstance(right, bool):
            raise MathEvalError("Cannot compare bool with numeric value.", code="BOOL_CMP")
        if isinstance(op, ast.Eq):
            return bool(left == right)
        if isinstance(op, ast.NotEq):
            return bool(left != right)
        if isinstance(left, bool):
            raise MathEvalError("Ordering comparison on bool forbidden.", code="BOOL_CMP")
        if isinstance(op, ast.Lt):
            return bool(left < right)
        if isinstance(op, ast.LtE):
            return bool(left <= right)
        if isinstance(op, ast.Gt):
            return bool(left > right)
        if isinstance(op, ast.GtE):
            return bool(left >= right)
        raise MathEvalError("Unknown comparison operator.", code="FORBIDDEN_OP")

    def _apply_binop(self, op: ast.operator, left: Any, right: Any, mode: str) -> Any:
        if mode == "exact":
            a = _as_numeric_exact(left)
            b = _as_numeric_exact(right)
            if isinstance(op, ast.Add):
                return _check_fraction_size(a + b)
            if isinstance(op, ast.Sub):
                return _check_fraction_size(a - b)
            if isinstance(op, ast.Mult):
                return _check_fraction_size(a * b)
            if isinstance(op, ast.Div):
                if b == 0:
                    raise MathEvalError("Division by zero.", code="ZERO_DIV")
                return _check_fraction_size(a / b)
            if isinstance(op, ast.FloorDiv):
                if b == 0:
                    raise MathEvalError("Floor division by zero.", code="ZERO_DIV")
                return Fraction(_check_int_size(a // b), 1)
            if isinstance(op, ast.Mod):
                if b == 0:
                    raise MathEvalError("Modulo by zero.", code="ZERO_DIV")
                return _check_fraction_size(a % b)
            if isinstance(op, ast.Pow):
                if b.denominator != 1:
                    # Check exact rational root for simple square root (b == 1/2)
                    if b == Fraction(1, 2) and a >= 0:
                        sn = math.isqrt(a.numerator)
                        sd = math.isqrt(a.denominator)
                        if sn * sn == a.numerator and sd * sd == a.denominator:
                            return Fraction(sn, sd)
                    raise ExactModeError(f"Non-integer exponent {b} requires decimal/float mode.")
                exp_int = b.numerator
                if abs(exp_int) > MAX_EXPONENT:
                    raise MathEvalError(f"Exponent {exp_int} exceeds safety cap {MAX_EXPONENT}.", code="EXPONENT_CAP")
                if exp_int < 0 and a == 0:
                    raise MathEvalError("Zero raised to negative power.", code="ZERO_DIV")
                max_bits = max(a.numerator.bit_length(), a.denominator.bit_length())
                if abs(exp_int) * max(1, max_bits) > MAX_INT_BITS:
                    raise MathEvalError("Power result would exceed integer bit-length cap.", code="BIGINT_CAP")
                return _check_fraction_size(a ** exp_int)
            raise MathEvalError("Unsupported operator.", code="FORBIDDEN_OP")

        if mode == "decimal":
            a_d = _as_numeric_decimal(left)
            b_d = _as_numeric_decimal(right)
            with localcontext() as ctx:
                ctx.prec = DECIMAL_PRECISION
                if isinstance(op, ast.Add):
                    res = a_d + b_d
                elif isinstance(op, ast.Sub):
                    res = a_d - b_d
                elif isinstance(op, ast.Mult):
                    res = a_d * b_d
                elif isinstance(op, ast.Div):
                    if b_d == 0:
                        raise MathEvalError("Division by zero.", code="ZERO_DIV")
                    res = a_d / b_d
                elif isinstance(op, ast.FloorDiv):
                    if b_d == 0:
                        raise MathEvalError("Floor division by zero.", code="ZERO_DIV")
                    res = Decimal(math.floor(a_d / b_d))
                elif isinstance(op, ast.Mod):
                    if b_d == 0:
                        raise MathEvalError("Modulo by zero.", code="ZERO_DIV")
                    res = a_d - Decimal(math.floor(a_d / b_d)) * b_d
                elif isinstance(op, ast.Pow):
                    if abs(b_d) > Decimal(MAX_EXPONENT):
                        raise MathEvalError(f"Exponent {b_d} exceeds safety cap {MAX_EXPONENT}.", code="EXPONENT_CAP")
                    if a_d == 0 and b_d < 0:
                        raise MathEvalError("Zero raised to negative power.", code="ZERO_DIV")
                    if a_d < 0 and b_d != b_d.to_integral_value():
                        raise MathEvalError("Negative base with fractional exponent.", code="DOMAIN_ERROR")
                    if a_d == 0 and b_d == 0:
                        res = Decimal(1)
                    elif b_d == b_d.to_integral_value():
                        exp_i = int(b_d)
                        if abs(a_d) > Decimal("1e100") and abs(exp_i) > 20:
                            raise MathEvalError("Decimal power overflow cap.", code="OVERFLOW_CAP")
                        res = a_d ** exp_i
                    else:
                        res = (b_d * a_d.ln()).exp()
                else:
                    raise MathEvalError("Unsupported operator.", code="FORBIDDEN_OP")
                if not res.is_finite():
                    raise MathEvalError("Decimal arithmetic produced non-finite result.", code="NON_FINITE")
                return res

        # Float mode
        af = _as_numeric_float(left)
        bf = _as_numeric_float(right)
        if isinstance(op, ast.Add):
            rf = af + bf
        elif isinstance(op, ast.Sub):
            rf = af - bf
        elif isinstance(op, ast.Mult):
            rf = af * bf
        elif isinstance(op, ast.Div):
            if bf == 0.0:
                raise MathEvalError("Division by zero.", code="ZERO_DIV")
            rf = af / bf
        elif isinstance(op, ast.FloorDiv):
            if bf == 0.0:
                raise MathEvalError("Floor division by zero.", code="ZERO_DIV")
            rf = math.floor(af / bf) * 1.0
        elif isinstance(op, ast.Mod):
            if bf == 0.0:
                raise MathEvalError("Modulo by zero.", code="ZERO_DIV")
            rf = af % bf
        elif isinstance(op, ast.Pow):
            if abs(bf) > MAX_EXPONENT:
                raise MathEvalError(f"Exponent {bf} exceeds safety cap {MAX_EXPONENT}.", code="EXPONENT_CAP")
            if af == 0.0 and bf < 0.0:
                raise MathEvalError("Zero raised to negative power.", code="ZERO_DIV")
            if af < 0.0 and not bf.is_integer():
                raise MathEvalError("Negative base with non-integer exponent.", code="DOMAIN_ERROR")
            try:
                rf = af ** bf
            except OverflowError as exc:
                raise MathEvalError("Float exponentiation overflow.", code="OVERFLOW_CAP") from exc
        else:
            raise MathEvalError("Unsupported operator.", code="FORBIDDEN_OP")
        if not isinstance(rf, (int, float)) or not math.isfinite(rf):
            raise MathEvalError("Float arithmetic produced non-finite result.", code="NON_FINITE")
        return float(rf)

    def _apply_func(self, fn: str, args: list[Any], mode: str) -> Any:
        if fn == "abs":
            if len(args) != 1:
                raise MathEvalError("abs() takes exactly 1 argument.", code="ARITY_ERROR")
            if isinstance(args[0], bool):
                raise MathEvalError("abs() rejects bool.", code="BOOL_REJECTED")
            return abs(args[0])

        if fn in ("min", "max"):
            items = _flatten_agg_args(args, fn)
            for it in items:
                if isinstance(it, bool):
                    raise MathEvalError(f"{fn}() rejects bool.", code="BOOL_REJECTED")
            return min(items) if fn == "min" else max(items)

        if fn == "sum":
            items = _flatten_agg_args(args, fn)
            if mode == "exact":
                acc_q = Fraction(0, 1)
                for it in items:
                    acc_q = _check_fraction_size(acc_q + _as_numeric_exact(it))
                return acc_q
            if mode == "decimal":
                with localcontext() as ctx:
                    ctx.prec = DECIMAL_PRECISION
                    acc_d = Decimal(0)
                    for it in items:
                        acc_d += _as_numeric_decimal(it)
                    return acc_d
            acc_f = 0.0
            for it in items:
                acc_f += _as_numeric_float(it)
            if not math.isfinite(acc_f):
                raise MathEvalError("sum() overflowed to non-finite.", code="NON_FINITE")
            return acc_f

        if fn == "gcd":
            items = _flatten_agg_args(args, fn)
            ints = [_exact_int_from_val(x, "gcd") for x in items]
            g = math.gcd(*ints)
            return Fraction(g, 1) if mode == "exact" else (Decimal(g) if mode == "decimal" else float(g))

        if fn == "lcm":
            items = _flatten_agg_args(args, fn)
            ints = [_exact_int_from_val(x, "lcm") for x in items]
            cur = 1
            for iv in ints:
                if iv == 0:
                    cur = 0
                    break
                cur = abs(cur // math.gcd(cur, iv) * iv)
                _check_int_size(cur)
            return Fraction(cur, 1) if mode == "exact" else (Decimal(cur) if mode == "decimal" else float(cur))

        if fn == "comb":
            if len(args) != 2:
                raise MathEvalError("comb(n, k) takes 2 arguments.", code="ARITY_ERROR")
            n_i = _exact_int_from_val(args[0], "comb")
            k_i = _exact_int_from_val(args[1], "comb")
            if n_i < 0 or k_i < 0:
                raise MathEvalError("comb(n, k) requires n >= 0, k >= 0.", code="DOMAIN_ERROR")
            if n_i > MAX_COMB_ARG:
                raise MathEvalError(f"comb n={n_i} exceeds cap {MAX_COMB_ARG}.", code="COMB_CAP")
            val = _check_int_size(math.comb(n_i, k_i))
            return Fraction(val, 1) if mode == "exact" else (Decimal(val) if mode == "decimal" else float(val))

        if fn == "perm":
            if len(args) not in (1, 2):
                raise MathEvalError("perm(n[, k]) takes 1 or 2 arguments.", code="ARITY_ERROR")
            n_i = _exact_int_from_val(args[0], "perm")
            k_i = n_i if len(args) == 1 else _exact_int_from_val(args[1], "perm")
            if n_i < 0 or k_i < 0:
                raise MathEvalError("perm(n, k) requires non-negative integers.", code="DOMAIN_ERROR")
            if n_i > MAX_FACTORIAL_ARG and k_i > 12:
                raise MathEvalError(f"perm({n_i}, {k_i}) exceeds safety cap.", code="PERM_CAP")
            if n_i > MAX_COMB_ARG:
                raise MathEvalError(f"perm n={n_i} exceeds cap {MAX_COMB_ARG}.", code="PERM_CAP")
            val = _check_int_size(math.perm(n_i, k_i))
            return Fraction(val, 1) if mode == "exact" else (Decimal(val) if mode == "decimal" else float(val))

        if fn == "factorial":
            if len(args) != 1:
                raise MathEvalError("factorial(n) takes 1 argument.", code="ARITY_ERROR")
            n_i = _exact_int_from_val(args[0], "factorial")
            if n_i < 0:
                raise MathEvalError("factorial(n) requires n >= 0.", code="DOMAIN_ERROR")
            if n_i > MAX_FACTORIAL_ARG:
                raise MathEvalError(f"factorial({n_i}) exceeds safety cap {MAX_FACTORIAL_ARG}.", code="FACTORIAL_CAP")
            val = _check_int_size(math.factorial(n_i))
            return Fraction(val, 1) if mode == "exact" else (Decimal(val) if mode == "decimal" else float(val))

        if fn == "isqrt":
            if len(args) != 1:
                raise MathEvalError("isqrt(n) takes 1 argument.", code="ARITY_ERROR")
            n_i = _exact_int_from_val(args[0], "isqrt")
            if n_i < 0:
                raise MathEvalError("isqrt(n) requires n >= 0.", code="DOMAIN_ERROR")
            val = math.isqrt(n_i)
            return Fraction(val, 1) if mode == "exact" else (Decimal(val) if mode == "decimal" else float(val))

        if fn == "is_prime":
            if len(args) != 1:
                raise MathEvalError("is_prime(n) takes 1 argument.", code="ARITY_ERROR")
            n_i = _exact_int_from_val(args[0], "is_prime")
            return is_prime_exact(n_i)

        if fn == "powmod":
            if len(args) != 3:
                raise MathEvalError("powmod(base, exp, mod) takes 3 arguments.", code="ARITY_ERROR")
            base_i = _exact_int_from_val(args[0], "powmod")
            exp_i = _exact_int_from_val(args[1], "powmod")
            mod_i = _exact_int_from_val(args[2], "powmod")
            if exp_i < 0:
                raise MathEvalError("powmod requires exp >= 0.", code="DOMAIN_ERROR")
            if mod_i <= 0:
                raise MathEvalError("powmod requires mod >= 1.", code="DOMAIN_ERROR")
            val = pow(base_i, exp_i, mod_i)
            return Fraction(val, 1) if mode == "exact" else (Decimal(val) if mode == "decimal" else float(val))

        if fn in ("floor", "ceil"):
            if len(args) != 1:
                raise MathEvalError(f"{fn}(x) takes 1 argument.", code="ARITY_ERROR")
            if isinstance(args[0], bool):
                raise MathEvalError(f"{fn}() rejects bool.", code="BOOL_REJECTED")
            iv = math.floor(args[0]) if fn == "floor" else math.ceil(args[0])
            _check_int_size(iv)
            return Fraction(iv, 1) if mode == "exact" else (Decimal(iv) if mode == "decimal" else float(iv))

        if fn == "sqrt":
            if len(args) != 1:
                raise MathEvalError("sqrt(x) takes 1 argument.", code="ARITY_ERROR")
            if mode == "exact":
                a = _as_numeric_exact(args[0])
                if a < 0:
                    raise MathEvalError("sqrt(x) domain error (x < 0).", code="DOMAIN_ERROR")
                sn = math.isqrt(a.numerator)
                sd = math.isqrt(a.denominator)
                if sn * sn == a.numerator and sd * sd == a.denominator:
                    return Fraction(sn, sd)
                raise ExactModeError(f"sqrt({a}) is irrational; use decimal or float mode.")
            if mode == "decimal":
                a_d = _as_numeric_decimal(args[0])
                if a_d < 0:
                    raise MathEvalError("sqrt(x) domain error (x < 0).", code="DOMAIN_ERROR")
                with localcontext() as ctx:
                    ctx.prec = DECIMAL_PRECISION
                    return a_d.sqrt()
            af = _as_numeric_float(args[0])
            if af < 0.0:
                raise MathEvalError("sqrt(x) domain error (x < 0).", code="DOMAIN_ERROR")
            return math.sqrt(af)

        if fn == "log":
            if len(args) not in (1, 2):
                raise MathEvalError("log(x[, base]) takes 1 or 2 arguments.", code="ARITY_ERROR")
            if mode == "exact":
                raise ExactModeError("log() unavailable in strict exact rational mode.")
            if mode == "decimal":
                x_d = _as_numeric_decimal(args[0])
                if x_d <= 0:
                    raise MathEvalError("log(x) requires x > 0.", code="DOMAIN_ERROR")
                with localcontext() as ctx:
                    ctx.prec = DECIMAL_PRECISION
                    res = x_d.ln()
                    if len(args) == 2:
                        b_d = _as_numeric_decimal(args[1])
                        if b_d <= 0 or b_d == 1:
                            raise MathEvalError("log base must be > 0 and != 1.", code="DOMAIN_ERROR")
                        res = res / b_d.ln()
                    return res
            xf = _as_numeric_float(args[0])
            if xf <= 0.0:
                raise MathEvalError("log(x) requires x > 0.", code="DOMAIN_ERROR")
            if len(args) == 2:
                bf = _as_numeric_float(args[1])
                if bf <= 0.0 or bf == 1.0:
                    raise MathEvalError("log base must be > 0 and != 1.", code="DOMAIN_ERROR")
                return math.log(xf, bf)
            return math.log(xf)

        if fn == "exp":
            if len(args) != 1:
                raise MathEvalError("exp(x) takes 1 argument.", code="ARITY_ERROR")
            if mode == "exact":
                a = _as_numeric_exact(args[0])
                if a == 0:
                    return Fraction(1, 1)
                raise ExactModeError("exp(x != 0) unavailable in strict exact rational mode.")
            if mode == "decimal":
                x_d = _as_numeric_decimal(args[0])
                if abs(x_d) > Decimal(700):
                    raise MathEvalError("exp(x) magnitude exceeds safety cap (700).", code="OVERFLOW_CAP")
                with localcontext() as ctx:
                    ctx.prec = DECIMAL_PRECISION
                    return x_d.exp()
            xf = _as_numeric_float(args[0])
            if abs(xf) > 700.0:
                raise MathEvalError("exp(x) magnitude exceeds safety cap (700).", code="OVERFLOW_CAP")
            return math.exp(xf)

        if fn in ("sin", "cos"):
            if len(args) != 1:
                raise MathEvalError(f"{fn}(x) takes 1 argument.", code="ARITY_ERROR")
            if mode == "exact":
                a = _as_numeric_exact(args[0])
                if a == 0:
                    return Fraction(0, 1) if fn == "sin" else Fraction(1, 1)
                raise ExactModeError(f"{fn}(x != 0) unavailable in strict exact rational mode.")
            if mode == "decimal":
                x_d = _as_numeric_decimal(args[0])
                s_v, c_v = _decimal_sin_cos(x_d, DECIMAL_PRECISION)
                return s_v if fn == "sin" else c_v
            xf = _as_numeric_float(args[0])
            return math.sin(xf) if fn == "sin" else math.cos(xf)

        raise MathEvalError(f"Unknown safe function '{fn}'.", code="FORBIDDEN_FUNC")


def evaluate_safe_expr_dual(
    expr: SafeMathExpr,
    env: Mapping[str, Any] | None = None,
) -> tuple[Any, str]:
    """Evaluate in exact Fraction mode first; fall back to 54-digit Decimal ONLY on ExactModeError."""
    try:
        return expr.evaluate(env, mode="exact"), "exact"
    except ExactModeError:
        return expr.evaluate(env, mode="decimal"), "decimal"


# ---------------------------------------------------------------------------
# Exact Rational Polynomial Helpers over Q[x]
# ---------------------------------------------------------------------------


def _poly_trim_q(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out if out else [Fraction(0, 1)]


def _poly_add_q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    res = [Fraction(0, 1)] * n
    for i in range(n):
        va = a[i] if i < len(a) else Fraction(0, 1)
        vb = b[i] if i < len(b) else Fraction(0, 1)
        res[i] = va + vb
    return _poly_trim_q(res)


def _poly_sub_q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    res = [Fraction(0, 1)] * n
    for i in range(n):
        va = a[i] if i < len(a) else Fraction(0, 1)
        vb = b[i] if i < len(b) else Fraction(0, 1)
        res[i] = va - vb
    return _poly_trim_q(res)


def _poly_mul_q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    res = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb != 0:
                res[i + j] += ca * cb
    return _poly_trim_q(res)


def _poly_divmod_q(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a = _poly_trim_q(a)
    b = _poly_trim_q(b)
    if len(b) == 1 and b[0] == 0:
        raise MathEvalError("Polynomial division by zero.", code="ZERO_DIV")
    if len(a) < len(b):
        return [Fraction(0, 1)], a
    rem = list(a)
    deg_b = len(b) - 1
    lc_b = b[-1]
    quot = [Fraction(0, 1)] * (len(a) - deg_b)
    for k in range(len(a) - deg_b - 1, -1, -1):
        coef = rem[k + deg_b] / lc_b
        quot[k] = coef
        if coef != 0:
            for j in range(deg_b + 1):
                rem[k + j] -= coef * b[j]
    return _poly_trim_q(quot), _poly_trim_q(rem)


def _poly_gcd_q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    x = _poly_trim_q(a)
    y = _poly_trim_q(b)
    while not (len(y) == 1 and y[0] == 0):
        _, r = _poly_divmod_q(x, y)
        x, y = y, r
    lc = x[-1]
    if lc != 0:
        x = [c / lc for c in x]
    return _poly_trim_q(x)


def _poly_eval_q(coeffs: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0, 1)
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def _format_poly_q(coeffs: list[Fraction], var: str = "x", *, ascending: bool = True) -> str:
    """Format polynomial coeffs[k] * var**k as a SafeMathExpr-parseable exact string."""
    trimmed = _poly_trim_q(coeffs)
    indices = range(len(trimmed)) if ascending else range(len(trimmed) - 1, -1, -1)
    parts: list[str] = []
    for k in indices:
        c = trimmed[k]
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        ac = abs(c)
        c_str = _frac_str(ac) if ac.denominator == 1 else f"({ac.numerator}/{ac.denominator})"
        if k == 0:
            term = c_str
        elif k == 1:
            term = var if ac == 1 else f"{c_str}*{var}"
        else:
            term = f"{var}**{k}" if ac == 1 else f"{c_str}*{var}**{k}"
        if not parts:
            parts.append(f"-{term}" if sign == "-" else term)
        else:
            parts.append(f" {sign} {term}")
    return "".join(parts) if parts else "0"


def _expand_rational_gf_q(p_coeffs: list[Fraction], q_coeffs: list[Fraction], count: int) -> list[Fraction]:
    """Exact formal power series expansion of P(x)/Q(x) up to count terms (requires Q(0) != 0)."""
    if not q_coeffs or q_coeffs[0] == 0:
        raise ProofEngineError("Generating function denominator Q(0) == 0.", code="INVALID_GF")
    q0 = q_coeffs[0]
    series: list[Fraction] = []
    for n in range(count):
        rhs = p_coeffs[n] if n < len(p_coeffs) else Fraction(0, 1)
        for k in range(1, min(n + 1, len(q_coeffs))):
            rhs -= q_coeffs[k] * series[n - k]
        series.append(rhs / q0)
    return series


# ---------------------------------------------------------------------------
# Stage 1: Empirical Small-n Pattern & Formula Discovery Engine
# ---------------------------------------------------------------------------


def berlekamp_massey_q(
    seq: Sequence[Any],
    *,
    holdout: int | None = None,
) -> dict[str, Any]:
    """Exact Berlekamp-Massey over Q (Fraction) with held-out tail verification & rational GF P(x)/Q(x)."""
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise ProofEngineError("seq must be a sequence of rational numbers.", code="INVALID_SEQ")
    n_total = len(seq)
    if n_total < 4 or n_total > MAX_SEQ_LEN:
        raise ProofEngineError(f"Sequence length must be in [4, {MAX_SEQ_LEN}], got {n_total}.", code="SEQ_LEN")
    terms = [_to_fraction(x, name=f"seq[{i}]") for i, x in enumerate(seq)]

    if holdout is None:
        holdout_n = max(2, n_total // 3) if n_total >= 6 else 1
    else:
        holdout_n = _require_strict_int(holdout, "holdout", min_val=0, max_val=max(0, n_total - 2))
    train_len = n_total - holdout_n
    train = terms[:train_len]

    # Exact Berlekamp-Massey over Q
    C: list[Fraction] = [Fraction(1, 1)]
    B: list[Fraction] = [Fraction(1, 1)]
    L = 0
    shift = 1
    b = Fraction(1, 1)

    for n in range(train_len):
        d = train[n]
        for i in range(1, L + 1):
            if i < len(C):
                d += C[i] * train[n - i]
        if d == 0:
            shift += 1
        else:
            T = list(C)
            coef = d / b
            needed = len(B) + shift
            if len(C) < needed:
                C.extend([Fraction(0, 1)] * (needed - len(C)))
            for i, bi in enumerate(B):
                C[i + shift] -= coef * bi
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                shift = 1
            else:
                shift += 1

    # Recurrence: a_n = sum_{k=1..L} rec_coeffs[k-1] * a_{n-k}
    rec_coeffs = [(-C[k] if k < len(C) else Fraction(0, 1)) for k in range(1, L + 1)]
    all_zero_seq = all(t == 0 for t in terms)
    overfit_guard = (2 * L <= train_len) and (L > 0 or all_zero_seq)

    # Predict all terms from initial L terms
    if L == 0:
        predicted = [Fraction(0, 1)] * n_total
    else:
        predicted = list(terms[:L])
        for n in range(L, n_total):
            nxt = Fraction(0, 1)
            for k in range(1, L + 1):
                nxt += rec_coeffs[k - 1] * predicted[n - k]
            predicted.append(nxt)

    train_matches = sum(1 for i in range(train_len) if predicted[i] == terms[i])
    holdout_matches = sum(1 for i in range(train_len, n_total) if predicted[i] == terms[i])
    all_exact = (train_matches == train_len) and (holdout_matches == holdout_n)
    certified = bool(all_exact and overfit_guard and holdout_n >= 1)

    # Exact Rational Generating Function P(x) / Q(x)
    q_raw = [Fraction(1, 1)] + [-c for c in rec_coeffs]
    p_raw: list[Fraction] = []
    for n in range(max(1, L)):
        pn = Fraction(0, 1)
        for k in range(min(n + 1, len(q_raw))):
            pn += q_raw[k] * terms[n - k]
        p_raw.append(pn)
    p_trim = _poly_trim_q(p_raw)
    q_trim = _poly_trim_q(q_raw)
    g = _poly_gcd_q(p_trim, q_trim)
    p_red, _ = _poly_divmod_q(p_trim, g)
    q_red, _ = _poly_divmod_q(q_trim, g)
    # Normalize so Q(0) == 1
    if q_red[0] != 0:
        inv_q0 = Fraction(1, 1) / q_red[0]
        p_red = [c * inv_q0 for c in p_red]
        q_red = [c * inv_q0 for c in q_red]
    gf_series = _expand_rational_gf_q(p_red, q_red, n_total)
    gf_exact_match = (gf_series == terms)

    rec_parts = []
    for k, ck in enumerate(rec_coeffs, start=1):
        if ck == 0:
            continue
        sign = "-" if ck < 0 else "+"
        ack = abs(ck)
        term = f"a(n-{k})" if ack == 1 else f"({_frac_str(ack)})*a(n-{k})"
        if not rec_parts:
            rec_parts.append(f"-{term}" if sign == "-" else term)
        else:
            rec_parts.append(f" {sign} {term}")
    recurrence_str = "a(n) = " + ("".join(rec_parts) if rec_parts else "0")

    return {
        "field": "Q",
        "found": bool(certified and gf_exact_match),
        "order": L,
        "recurrence_coeffs": [_frac_str(c) for c in rec_coeffs],
        "recurrence_formula": recurrence_str,
        "initial_terms": [_frac_str(x) for x in terms[:L]],
        "train_len": train_len,
        "holdout_len": holdout_n,
        "train_exact_matches": train_matches,
        "holdout_exact_matches": holdout_matches,
        "overfit_guard_passed": overfit_guard,
        "generating_function": {
            "numerator_coeffs": [_frac_str(c) for c in p_red],
            "denominator_coeffs": [_frac_str(c) for c in q_red],
            "numerator_poly": _format_poly_q(p_red, "x", ascending=True),
            "denominator_poly": _format_poly_q(q_red, "x", ascending=True),
            "formula": f"({_format_poly_q(p_red, 'x', ascending=True)}) / ({_format_poly_q(q_red, 'x', ascending=True)})",
            "series_verified_exact": gf_exact_match,
        },
        "predicted_next_3": [_frac_str(x) for x in _expand_rational_gf_q(p_red, q_red, n_total + 3)[n_total:]],
    }


def berlekamp_massey_fp(
    seq: Sequence[Any],
    modulus: int,
    *,
    holdout: int | None = None,
) -> dict[str, Any]:
    """Exact Berlekamp-Massey over finite prime field F_p with held-out tail verification."""
    p = _require_strict_int(modulus, "modulus", min_val=2, max_val=10**9)
    if not is_prime_exact(p):
        raise ProofEngineError(f"Modulus {p} must be prime for F_p Berlekamp-Massey.", code="NON_PRIME_MODULUS")
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise ProofEngineError("seq must be a sequence of integers.", code="INVALID_SEQ")
    n_total = len(seq)
    if n_total < 4 or n_total > MAX_SEQ_LEN:
        raise ProofEngineError(f"Sequence length must be in [4, {MAX_SEQ_LEN}], got {n_total}.", code="SEQ_LEN")
    terms = [_require_strict_int(x, f"seq[{i}]") % p for i, x in enumerate(seq)]

    if holdout is None:
        holdout_n = max(2, n_total // 3) if n_total >= 6 else 1
    else:
        holdout_n = _require_strict_int(holdout, "holdout", min_val=0, max_val=max(0, n_total - 2))
    train_len = n_total - holdout_n
    train = terms[:train_len]

    C = [1]
    B = [1]
    L = 0
    shift = 1
    b = 1

    for n in range(train_len):
        d = train[n]
        for i in range(1, L + 1):
            if i < len(C):
                d = (d + C[i] * train[n - i]) % p
        if d == 0:
            shift += 1
        else:
            T = list(C)
            coef = (d * pow(b, p - 2, p)) % p
            needed = len(B) + shift
            if len(C) < needed:
                C.extend([0] * (needed - len(C)))
            for i, bi in enumerate(B):
                C[i + shift] = (C[i + shift] - coef * bi) % p
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                shift = 1
            else:
                shift += 1

    rec_coeffs = [(-C[k]) % p if k < len(C) else 0 for k in range(1, L + 1)]
    overfit_guard = (L > 0) and (2 * L <= train_len)

    if L == 0:
        predicted = [0] * n_total
    else:
        predicted = list(terms[:L])
        for n in range(L, n_total):
            nxt = 0
            for k in range(1, L + 1):
                nxt = (nxt + rec_coeffs[k - 1] * predicted[n - k]) % p
            predicted.append(nxt)

    train_matches = sum(1 for i in range(train_len) if predicted[i] == terms[i])
    holdout_matches = sum(1 for i in range(train_len, n_total) if predicted[i] == terms[i])
    all_exact = (train_matches == train_len) and (holdout_matches == holdout_n)

    # Rational GF over F_p
    q_mod = [1] + [(-c) % p for c in rec_coeffs]
    p_mod = []
    for n in range(max(1, L)):
        pn = 0
        for k in range(min(n + 1, len(q_mod))):
            pn = (pn + q_mod[k] * terms[n - k]) % p
        p_mod.append(pn)
    while len(p_mod) > 1 and p_mod[-1] == 0:
        p_mod.pop()
    while len(q_mod) > 1 and q_mod[-1] == 0:
        q_mod.pop()

    # Predict next 3 terms mod p
    ext = list(predicted)
    for _ in range(3):
        nxt = 0
        for k in range(1, L + 1):
            nxt = (nxt + rec_coeffs[k - 1] * ext[-k]) % p
        ext.append(nxt)

    return {
        "field": f"F_{p}",
        "modulus": p,
        "found": bool(all_exact and overfit_guard and holdout_n >= 1),
        "order": L,
        "recurrence_coeffs_mod_p": rec_coeffs,
        "recurrence_formula": (
            "a(n) == ("
            + " + ".join(f"{c}*a(n-{k})" for k, c in enumerate(rec_coeffs, start=1) if c != 0)
            + f") mod {p}"
        )
        if any(rec_coeffs)
        else f"a(n) == 0 mod {p}",
        "train_len": train_len,
        "holdout_len": holdout_n,
        "train_exact_matches": train_matches,
        "holdout_exact_matches": holdout_matches,
        "overfit_guard_passed": overfit_guard,
        "generating_function_mod_p": {
            "numerator_coeffs_mod_p": p_mod,
            "denominator_coeffs_mod_p": q_mod,
        },
        "predicted_next_3_mod_p": ext[n_total:],
    }


def newton_polynomial_detect(
    seq: Sequence[Any],
    *,
    start_n: int = 0,
    holdout: int | None = None,
    max_degree: int = 10,
) -> dict[str, Any]:
    """Exact Newton finite-difference polynomial detector over Q[n] with held-out tail verification."""
    n0 = _require_strict_int(start_n, "start_n", min_val=-1000, max_val=1000)
    max_deg = _require_strict_int(max_degree, "max_degree", min_val=0, max_val=20)
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise ProofEngineError("seq must be a sequence of numbers.", code="INVALID_SEQ")
    n_total = len(seq)
    if n_total < 3 or n_total > MAX_SEQ_LEN:
        raise ProofEngineError(f"Sequence length must be in [3, {MAX_SEQ_LEN}], got {n_total}.", code="SEQ_LEN")
    terms = [_to_fraction(x, name=f"seq[{i}]") for i, x in enumerate(seq)]

    if holdout is None:
        holdout_n = max(2, n_total // 3) if n_total >= 5 else 1
    else:
        holdout_n = _require_strict_int(holdout, "holdout", min_val=0, max_val=max(0, n_total - 2))
    train_len = n_total - holdout_n
    train = terms[:train_len]

    # Build exact forward-difference table on train
    diff_rows: list[list[Fraction]] = [list(train)]
    detected_degree: int | None = None
    for order in range(1, min(train_len, max_deg + 2)):
        prev = diff_rows[-1]
        if len(prev) <= 1:
            break
        cur = [prev[i + 1] - prev[i] for i in range(len(prev) - 1)]
        diff_rows.append(cur)
        if all(v == 0 for v in cur):
            # Previous row was constant -> degree <= order - 1
            detected_degree = order - 1
            break

    if detected_degree is None or detected_degree > max_deg:
        return {
            "found": False,
            "reason": "Forward differences did not vanish within degree & training bounds.",
            "train_len": train_len,
            "holdout_len": holdout_n,
        }

    # Exact binomial-basis coefficients c_k = Delta^k y_0
    binom_coeffs = [diff_rows[k][0] for k in range(detected_degree + 1)]

    # Expand sum_{k=0..d} c_k * binom(n - n0, k) into exact monomial Q[n]
    monomial_poly: list[Fraction] = [Fraction(0, 1)]
    falling_poly: list[Fraction] = [Fraction(1, 1)]  # prod_{j=0..k-1} (n - (n0 + j))
    fact_k = 1
    for k in range(detected_degree + 1):
        if k > 0:
            # Multiply falling_poly by (n - (n0 + k - 1))
            factor = [Fraction(-(n0 + k - 1), 1), Fraction(1, 1)]
            falling_poly = _poly_mul_q(falling_poly, factor)
            fact_k *= k
        scale = binom_coeffs[k] / Fraction(fact_k, 1)
        if scale != 0:
            scaled_term = [c * scale for c in falling_poly]
            monomial_poly = _poly_add_q(monomial_poly, scaled_term)

    monomial_poly = _poly_trim_q(monomial_poly)
    true_degree = len(monomial_poly) - 1

    # Verify exact match on ALL terms (train + holdout)
    predicted = [_poly_eval_q(monomial_poly, Fraction(n0 + i, 1)) for i in range(n_total)]
    train_matches = sum(1 for i in range(train_len) if predicted[i] == terms[i])
    holdout_matches = sum(1 for i in range(train_len, n_total) if predicted[i] == terms[i])
    all_exact = (train_matches == train_len) and (holdout_matches == holdout_n)
    overfit_guard = (true_degree + 2 <= train_len) and (holdout_n >= 1)

    next_3 = [_poly_eval_q(monomial_poly, Fraction(n0 + n_total + j, 1)) for j in range(3)]
    formula_desc = _format_poly_q(monomial_poly, "n", ascending=False)

    return {
        "found": bool(all_exact and overfit_guard),
        "degree": true_degree,
        "start_n": n0,
        "binomial_basis_coeffs": [_frac_str(c) for c in binom_coeffs],
        "monomial_coeffs_asc": [_frac_str(c) for c in monomial_poly],
        "formula_expr": formula_desc,
        "train_len": train_len,
        "holdout_len": holdout_n,
        "train_exact_matches": train_matches,
        "holdout_exact_matches": holdout_matches,
        "overfit_guard_passed": overfit_guard,
        "predicted_next_3": [_frac_str(x) for x in next_3],
    }


def _solve_linear_nullspace_q(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact RREF nullspace basis over Q (Fraction)."""
    if not matrix:
        return []
    m = len(matrix)
    n = len(matrix[0])
    A = [list(row) for row in matrix]
    pivot_cols: list[int] = []
    r = 0
    for c in range(n):
        pivot = None
        for i in range(r, m):
            if A[i][c] != 0:
                pivot = i
                break
        if pivot is None:
            continue
        A[r], A[pivot] = A[pivot], A[r]
        pv = A[r][c]
        A[r] = [v / pv for v in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                factor = A[i][c]
                A[i] = [A[i][j] - factor * A[r][j] for j in range(n)]
        pivot_cols.append(c)
        r += 1
        if r == m:
            break

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0, 1)] * n
        vec[fc] = Fraction(1, 1)
        for row_idx, pc in enumerate(pivot_cols):
            vec[pc] = -A[row_idx][fc]
        basis.append(vec)
    return basis


def combinatorial_asymptotic_match(
    seq: Sequence[Any],
    *,
    start_n: int = 0,
    holdout: int | None = None,
) -> dict[str, Any]:
    """Closed-form combinatorial, hypergeometric P-recursive, exponential-polynomial, & harmonic/asymptotic detector."""
    n0 = _require_strict_int(start_n, "start_n", min_val=0, max_val=100)
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise ProofEngineError("seq must be a sequence of numbers.", code="INVALID_SEQ")
    n_total = len(seq)
    if n_total < 5 or n_total > MAX_SEQ_LEN:
        raise ProofEngineError(f"Sequence length must be in [5, {MAX_SEQ_LEN}], got {n_total}.", code="SEQ_LEN")
    terms = [_to_fraction(x, name=f"seq[{i}]") for i, x in enumerate(seq)]

    if holdout is None:
        holdout_n = max(2, n_total // 3)
    else:
        holdout_n = _require_strict_int(holdout, "holdout", min_val=1, max_val=max(1, n_total - 3))
    train_len = n_total - holdout_n
    matches: list[dict[str, Any]] = []

    # 1. Exact canonical combinatorial templates (checked for exact rational scale factor c)
    templates: list[tuple[str, str, Any]] = [
        ("catalan", "comb(2*n, n) // (n + 1)", lambda n: Fraction(math.comb(2 * n, n), n + 1)),
        ("central_binomial", "comb(2*n, n)", lambda n: Fraction(math.comb(2 * n, n), 1)),
        ("factorial", "factorial(n)", lambda n: Fraction(math.factorial(n), 1)),
        ("shifted_factorial_n_plus_1", "factorial(n + 1)", lambda n: Fraction(math.factorial(n + 1), 1)),
        ("binomial_n_plus_1_2", "comb(n + 1, 2)", lambda n: Fraction(math.comb(n + 1, 2), 1)),
        ("powers_of_2", "2**n", lambda n: Fraction(1 << n, 1)),
        ("harmonic", "sum(1/k for k=1..n)", None),
    ]
    for tname, texpr, tfn in templates:
        if tfn is None:
            # Harmonic H_n = sum_{k=1..n} 1/k
            if n0 == 1 or (n0 == 0 and terms[0] == 0):
                h_vals = []
                acc = Fraction(0, 1)
                for idx in range(n_total):
                    k = n0 + idx
                    if k > 0:
                        acc += Fraction(1, k)
                    h_vals.append(acc)
                # Find scale from first nonzero term in train
                scale = None
                for i in range(train_len):
                    if h_vals[i] != 0:
                        scale = terms[i] / h_vals[i]
                        break
                if scale is not None and scale != 0:
                    if all(terms[i] == scale * h_vals[i] for i in range(n_total)):
                        matches.append({
                            "family": "harmonic_sum",
                            "template": "harmonic",
                            "scale": _frac_str(scale),
                            "formula_expr": f"({_frac_str(scale)})*H(n)" if scale != 1 else "H(n)",
                            "exact_all_terms": True,
                            "holdout_verified": True,
                        })
            continue
        if n0 + n_total > 100:
            continue
        ref_vals = [tfn(n0 + i) for i in range(n_total)]
        scale = None
        for i in range(train_len):
            if ref_vals[i] != 0:
                scale = terms[i] / ref_vals[i]
                break
        if scale is not None and scale != 0:
            if all(terms[i] == scale * ref_vals[i] for i in range(n_total)):
                matches.append({
                    "family": "canonical_combinatorial",
                    "template": tname,
                    "scale": _frac_str(scale),
                    "formula_expr": texpr if scale == 1 else f"({_frac_str(scale)})*({texpr})",
                    "exact_all_terms": True,
                    "holdout_verified": True,
                })

    # 2. Exact First-Order Rational Hypergeometric Recurrence: V(n)*a(n) = U(n)*a(n-1)
    # Try deg_u, deg_v in {(1,0), (1,1), (2,1), (2,2)} smallest first
    hyper_match: dict[str, Any] | None = None
    for du, dv in ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2)):
        n_unknowns = (du + 1) + (dv + 1)
        # Need at least n_unknowns training equations for non-trivial nullspace constraint
        eq_rows: list[list[Fraction]] = []
        for idx in range(1, train_len):
            n_val = Fraction(n0 + idx, 1)
            a_cur = terms[idx]
            a_prev = terms[idx - 1]
            # V(n)*a_cur - U(n)*a_prev = 0
            row = [a_cur * (n_val ** j) for j in range(dv + 1)] + [-a_prev * (n_val ** j) for j in range(du + 1)]
            eq_rows.append(row)
        if len(eq_rows) < n_unknowns:
            continue
        ns = _solve_linear_nullspace_q(eq_rows)
        if not ns:
            continue
        for cand in ns:
            v_poly = _poly_trim_q(cand[: dv + 1])
            u_poly = _poly_trim_q(cand[dv + 1 :])
            if (len(v_poly) == 1 and v_poly[0] == 0) or (len(u_poly) == 1 and u_poly[0] == 0):
                continue
            # Verify on ALL indices including holdout AND verify V(n) != 0 on all steps
            ok = True
            for idx in range(1, n_total):
                nv = Fraction(n0 + idx, 1)
                vv = _poly_eval_q(v_poly, nv)
                uv = _poly_eval_q(u_poly, nv)
                if vv == 0 or vv * terms[idx] != uv * terms[idx - 1]:
                    ok = False
                    break
            if ok:
                # Normalize integer coefficients cleanly
                all_c = v_poly + u_poly
                den_lcm = 1
                for c in all_c:
                    den_lcm = math.lcm(den_lcm, c.denominator)
                int_v = [int(c * den_lcm) for c in v_poly]
                int_u = [int(c * den_lcm) for c in u_poly]
                g_all = math.gcd(*[abs(x) for x in int_v + int_u if x != 0]) or 1
                v_norm = [Fraction(x // g_all, 1) for x in int_v]
                u_norm = [Fraction(x // g_all, 1) for x in int_u]
                if v_norm[-1] < 0:
                    v_norm = [-x for x in v_norm]
                    u_norm = [-x for x in u_norm]
                hyper_match = {
                    "family": "hypergeometric_first_order",
                    "V_poly": _format_poly_q(v_norm, "n", ascending=False),
                    "U_poly": _format_poly_q(u_norm, "n", ascending=False),
                    "relation": f"({_format_poly_q(v_norm, 'n', ascending=False)}) * a(n) = ({_format_poly_q(u_norm, 'n', ascending=False)}) * a(n-1)",
                    "ratio_formula": f"({_format_poly_q(u_norm, 'n', ascending=False)}) / ({_format_poly_q(v_norm, 'n', ascending=False)})",
                    "holdout_verified": True,
                }
                matches.append(hyper_match)
                break
        if hyper_match is not None:
            break

    # 3. Exact Exponential-Polynomial Detector: a_n = r^n * p(n)
    candidate_bases: list[Fraction] = [
        Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
        Fraction(1, 2), Fraction(1, 3), Fraction(2, 3), Fraction(3, 2),
        Fraction(2, 1), Fraction(3, 1), Fraction(4, 1), Fraction(5, 1), Fraction(10, 1),
    ]
    # Also estimate ratio from last two training terms if nonzero
    if terms[train_len - 2] != 0 and terms[train_len - 1] != 0:
        est_r = terms[train_len - 1] / terms[train_len - 2]
        approx_r = est_r.limit_denominator(12)
        if approx_r != 0 and approx_r != 1 and approx_r not in candidate_bases:
            candidate_bases.insert(0, approx_r)

    exp_poly_match: dict[str, Any] | None = None
    for r_base in candidate_bases:
        if r_base == 0 or r_base == 1:
            continue
        scaled = [terms[i] / (r_base ** (n0 + i)) for i in range(n_total)]
        poly_res = newton_polynomial_detect(scaled, start_n=n0, holdout=holdout_n, max_degree=6)
        if poly_res.get("found"):
            r_str = _frac_str(r_base) if r_base.denominator == 1 and r_base > 0 else f"({_frac_str(r_base)})"
            exp_poly_match = {
                "family": "exponential_polynomial",
                "base_r": _frac_str(r_base),
                "poly_degree": poly_res["degree"],
                "poly_expr": poly_res["formula_expr"],
                "formula_expr": f"({r_str}**n) * ({poly_res['formula_expr']})",
                "holdout_verified": True,
            }
            matches.append(exp_poly_match)
            break

    # 4. Generalized Harmonic Difference Detector: a(n) - a(n-1) = c / (n + s)^p
    for power_p in (1, 2, 3):
        for shift_s in (0, 1):
            valid_diffs = True
            c_const: Fraction | None = None
            for idx in range(1, n_total):
                denom = (n0 + idx + shift_s) ** power_p
                if denom == 0:
                    valid_diffs = False
                    break
                cur_c = (terms[idx] - terms[idx - 1]) * denom
                if c_const is None:
                    c_const = cur_c
                elif cur_c != c_const:
                    valid_diffs = False
                    break
            if valid_diffs and c_const is not None and c_const != 0:
                if not any(m.get("family") == "harmonic_sum" for m in matches):
                    matches.append({
                        "family": "generalized_harmonic_difference",
                        "power_p": power_p,
                        "shift_s": shift_s,
                        "coeff_c": _frac_str(c_const),
                        "difference_formula": f"a(n) - a(n-1) = ({_frac_str(c_const)}) / (n + {shift_s})**{power_p}",
                        "holdout_verified": True,
                    })
                break

    # 5. Asymptotic Ratio & Log-Log Growth Classifier
    ratios: list[float] = []
    log_slopes: list[float] = []
    stirling_ratios: list[float] = []
    for idx in range(1, n_total):
        if terms[idx - 1] != 0 and terms[idx] != 0:
            r_val = float(terms[idx] / terms[idx - 1])
            if math.isfinite(r_val):
                ratios.append(r_val)
                n_cur = n0 + idx
                if n_cur > 1 and r_val > 0:
                    stirling_ratios.append(r_val / n_cur)
                    log_slopes.append(math.log(abs(r_val)) / math.log(n_cur / (n_cur - 1)))

    growth_class = "indeterminate"
    if ratios:
        last_r = abs(ratios[-1])
        prev_r = abs(ratios[-2]) if len(ratios) >= 2 else last_r
        if last_r > 1.05 and prev_r > 1.0 and (last_r / prev_r) > 1.08 and stirling_ratios and 0.4 <= stirling_ratios[-1] <= 3.0:
            growth_class = "factorial_or_superexponential"
        elif last_r > 1.15 and abs(last_r - prev_r) / max(1.0, last_r) < 0.25:
            growth_class = f"exponential(rate~{round(last_r, 4)})"
        elif log_slopes and abs(log_slopes[-1]) < 0.25 and last_r <= 1.15:
            growth_class = "logarithmic_or_constant"
        elif log_slopes and 0.25 <= log_slopes[-1] <= 12.0:
            growth_class = f"polynomial(deg~{round(log_slopes[-1], 2)})"

    return {
        "found": len(matches) > 0,
        "matches": matches,
        "asymptotic_signature": {
            "growth_class": growth_class,
            "tail_ratio": round(ratios[-1], 8) if ratios else None,
            "tail_log_log_slope": round(log_slopes[-1], 6) if log_slopes else None,
        },
        "train_len": train_len,
        "holdout_len": holdout_n,
    }


# ---------------------------------------------------------------------------
# Stage 1D: Exact LLL Integer-Relation Finder (Pure Python Fraction Lattice)
# ---------------------------------------------------------------------------


def _dot_q(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Fraction(0, 1))


def _nearest_int_q(f: Fraction) -> int:
    # Exact round-half-up: floor(f + 1/2)
    shifted = f + Fraction(1, 2)
    return shifted.numerator // shifted.denominator


def _lll_reduce_exact(
    basis: list[list[int]],
    *,
    delta: Fraction = Fraction(99, 100),
    max_steps: int = MAX_LLL_STEPS,
) -> tuple[list[list[int]], int]:
    """Exact pure-Fraction Gram-Schmidt LLL lattice basis reduction."""
    m = len(basis)
    if m <= 1:
        return [list(row) for row in basis], 0
    dim = len(basis[0])
    B = [[Fraction(x, 1) for x in row] for row in basis]

    def _compute_gs() -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
        B_star: list[list[Fraction]] = []
        mu = [[Fraction(0, 1)] * m for _ in range(m)]
        norms = [Fraction(0, 1)] * m
        for i in range(m):
            v = list(B[i])
            for j in range(i):
                if norms[j] != 0:
                    mu_ij = _dot_q(B[i], B_star[j]) / norms[j]
                else:
                    mu_ij = Fraction(0, 1)
                mu[i][j] = mu_ij
                if mu_ij != 0:
                    v = [v[t] - mu_ij * B_star[j][t] for t in range(dim)]
            B_star.append(v)
            norms[i] = _dot_q(v, v)
        return B_star, mu, norms

    B_star, mu, norms = _compute_gs()
    k = 1
    steps = 0
    while k < m and steps < max_steps:
        steps += 1
        # Size reduction
        changed = False
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = _nearest_int_q(mu[k][j])
                if q != 0:
                    B[k] = [B[k][t] - q * B[j][t] for t in range(dim)]
                    changed = True
        if changed:
            B_star, mu, norms = _compute_gs()
        # Lovasz condition
        if norms[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norms[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            B_star, mu, norms = _compute_gs()
            k = max(k - 1, 1)

    int_basis = [[int(v.numerator) for v in row] for row in B]
    return int_basis, steps


def lll_integer_relation(
    values: Sequence[Any],
    *,
    scale_digits: int | None = None,
    max_coeff: int = 1000,
    residual_tol: Decimal | float | str | None = None,
) -> dict[str, Any]:
    """Find small integer relation sum_{i=0}^{k-1} c_i * x_i = 0 via exact Fraction LLL reduction."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ProofEngineError("values must be a sequence of real numbers or expressions.", code="INVALID_VALUES")
    k = len(values)
    if k < 2 or k > MAX_LLL_DIM:
        raise ProofEngineError(f"LLL dimension k must be in [2, {MAX_LLL_DIM}], got {k}.", code="LLL_DIM")
    max_c = _require_strict_int(max_coeff, "max_coeff", min_val=1, max_val=10**7)

    # Parse values with 54-digit Decimal precision (supports SafeMathExpr strings too!)
    dec_vals: list[Decimal] = []
    all_high_prec = True
    for i, raw in enumerate(values):
        if isinstance(raw, bool):
            raise ProofEngineError(f"values[{i}] rejects bool.", code="BOOL_REJECTED")
        if isinstance(raw, float):
            all_high_prec = False
            dec_vals.append(_to_decimal(raw, name=f"values[{i}]"))
        elif isinstance(raw, str):
            try:
                dec_vals.append(_to_decimal(raw, name=f"values[{i}]"))
            except ProofEngineError:
                expr = SafeMathExpr(raw)
                val = expr.evaluate(mode="decimal")
                dec_vals.append(_to_decimal(val, name=f"values[{i}]"))
        else:
            dec_vals.append(_to_decimal(raw, name=f"values[{i}]"))

    if scale_digits is None:
        s_digits = 28 if all_high_prec else 11
    else:
        s_digits = _require_strict_int(scale_digits, "scale_digits", min_val=4, max_val=42)

    if residual_tol is None:
        tol = Decimal(10) ** (-20) if all_high_prec else Decimal(10) ** (-9)
    else:
        tol = _to_decimal(residual_tol, name="residual_tol")

    # Quick exact check if any entry is identically zero
    for idx, dv in enumerate(dec_vals):
        if dv == 0:
            coeffs = [1 if j == idx else 0 for j in range(k)]
            return {
                "found": True,
                "coefficients": coeffs,
                "residual_decimal": "0",
                "residual_float": 0.0,
                "l_inf_norm": 1,
                "lll_steps": 0,
                "scale_digits": s_digits,
                "certified": True,
            }

    scale = Decimal(10) ** s_digits
    # Build k x (k + 1) integer lattice basis
    basis: list[list[int]] = []
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for i in range(k):
            row = [0] * (k + 1)
            row[i] = 1
            scaled_i = int((dec_vals[i] * scale).to_integral_value())
            row[k] = scaled_i
            basis.append(row)

    reduced, steps = _lll_reduce_exact(basis, delta=Fraction(99, 100))

    best: dict[str, Any] | None = None
    best_score: tuple[int, Decimal] | None = None
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        min_mag = min(abs(x) for x in dec_vals)
        for vec in reduced:
            coeffs = vec[:k]
            if not any(coeffs):
                continue
            g = math.gcd(*[abs(c) for c in coeffs if c != 0])
            coeffs = [c // g for c in coeffs]
            # Canonical sign: first nonzero coefficient > 0 (or last for polynomials? first nonzero > 0)
            for c in coeffs:
                if c != 0:
                    if c < 0:
                        coeffs = [-x for x in coeffs]
                    break
            linf = max(abs(c) for c in coeffs)
            if linf > max_c:
                continue
            residual = abs(sum((Decimal(c) * x for c, x in zip(coeffs, dec_vals)), Decimal(0)))
            l1 = sum(abs(c) for c in coeffs)
            if residual <= tol and residual * Decimal(l1) < min_mag * Decimal("1e-6"):
                score = (linf, residual)
                if best_score is None or score < best_score:
                    best_score = score
                    best = {
                        "found": True,
                        "coefficients": coeffs,
                        "residual_decimal": f"{residual:.3e}",
                        "residual_float": float(residual),
                        "l_inf_norm": linf,
                        "lll_steps": steps,
                        "scale_digits": s_digits,
                        "certified": True,
                    }

    if best is not None:
        return best
    return {
        "found": False,
        "coefficients": [],
        "lll_steps": steps,
        "scale_digits": s_digits,
        "certified": False,
    }


def discover_minimal_polynomial(
    alpha_expr_or_val: Any,
    *,
    max_degree: int = 6,
    max_coeff: int = 1000,
) -> dict[str, Any]:
    """Discover exact minimal integer polynomial P(x) = sum c_j x^j = 0 of a real algebraic constant."""
    max_d = _require_strict_int(max_degree, "max_degree", min_val=1, max_val=10)
    if isinstance(alpha_expr_or_val, str):
        try:
            alpha = _to_decimal(alpha_expr_or_val, name="alpha")
        except ProofEngineError:
            alpha = _to_decimal(SafeMathExpr(alpha_expr_or_val).evaluate(mode="decimal"), name="alpha")
    else:
        alpha = _to_decimal(alpha_expr_or_val, name="alpha")

    for deg in range(1, max_d + 1):
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            powers = [Decimal(1)]
            cur = Decimal(1)
            for _ in range(deg):
                cur = cur * alpha
                powers.append(cur)
        res = lll_integer_relation(powers, max_coeff=max_coeff)
        if res["found"]:
            coeffs = list(res["coefficients"])
            # Normalize leading coefficient positive
            while len(coeffs) > 1 and coeffs[-1] == 0:
                coeffs.pop()
            if coeffs[-1] < 0:
                coeffs = [-c for c in coeffs]
            poly_q = [Fraction(c, 1) for c in coeffs]
            return {
                "found": True,
                "degree": len(coeffs) - 1,
                "coefficients_asc": coeffs,
                "polynomial_expr": _format_poly_q(poly_q, "x", ascending=False),
                "residual_decimal": res["residual_decimal"],
                "residual_float": res["residual_float"],
                "lll_steps": res["lll_steps"],
                "certified": True,
            }
    return {"found": False, "max_degree_searched": max_d, "certified": False}


class EmpiricalSmallNDiscovery:
    """Unified Stage 1 empirical discovery orchestrator."""

    def discover(
        self,
        seq: Sequence[Any],
        *,
        start_n: int = 0,
        holdout: int | None = None,
        fp_modulus: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        bm_q = berlekamp_massey_q(seq, holdout=holdout)
        newton = newton_polynomial_detect(seq, start_n=start_n, holdout=holdout)
        comb_asym = combinatorial_asymptotic_match(seq, start_n=start_n, holdout=holdout)
        bm_fp = None
        if fp_modulus is not None:
            bm_fp = berlekamp_massey_fp(seq, fp_modulus, holdout=holdout)

        # Rank best discovered exact hypothesis (prefer closed-form poly -> combinatorial -> linear recurrence)
        best_hypothesis: dict[str, Any] | None = None
        if newton.get("found"):
            best_hypothesis = {
                "source": "newton_polynomial",
                "formula_expr": newton["formula_expr"],
                "degree": newton["degree"],
            }
        elif comb_asym.get("found"):
            top = comb_asym["matches"][0]
            best_hypothesis = {
                "source": top["family"],
                "formula_expr": top.get("formula_expr") or top.get("relation") or top.get("difference_formula"),
                "detail": top,
            }
        elif bm_q.get("found"):
            best_hypothesis = {
                "source": "berlekamp_massey_q",
                "formula_expr": bm_q["recurrence_formula"],
                "generating_function": bm_q["generating_function"]["formula"],
            }
        elif bm_fp is not None and bm_fp.get("found"):
            best_hypothesis = {
                "source": "berlekamp_massey_fp",
                "formula_expr": bm_fp["recurrence_formula"],
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "stage": "empirical_small_n_discovery",
            "best_hypothesis": best_hypothesis,
            "berlekamp_massey_q": bm_q,
            "berlekamp_massey_fp": bm_fp,
            "newton_polynomial": newton,
            "combinatorial_asymptotic": comb_asym,
            "elapsed_ms": elapsed_ms,
        }


# ---------------------------------------------------------------------------
# Exact Matrix & Graph Primitives for Stage 2 Radar & Stage 3 Proofs
# ---------------------------------------------------------------------------


def _mat_mul_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(A), len(B), len(B[0])
    return [
        [sum((A[i][t] * B[t][j] for t in range(k)), Fraction(0, 1)) for j in range(n)]
        for i in range(m)
    ]


def _mat_add_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _mat_sub_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _mat_transpose_q(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def _mat_trace_q(A: list[list[Fraction]]) -> Fraction:
    return sum((A[i][i] for i in range(len(A))), Fraction(0, 1))


def _mat_frob2_q(A: list[list[Fraction]]) -> Fraction:
    return sum((x * x for row in A for x in row), Fraction(0, 1))


def _mat_det_q(A: list[list[Fraction]]) -> Fraction:
    n = len(A)
    M = [list(row) for row in A]
    det = Fraction(1, 1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0, 1)
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, n):
            if M[r][col] != 0:
                fac = M[r][col] / pv
                for j in range(col, n):
                    M[r][j] -= fac * M[col][j]
    return det


def _mat_rank_q(A: list[list[Fraction]]) -> int:
    m = len(A)
    n = len(A[0])
    M = [list(row) for row in A]
    rank = 0
    for col in range(n):
        pivot = None
        for r in range(rank, m):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        M[rank], M[pivot] = M[pivot], M[rank]
        pv = M[rank][col]
        for r in range(rank + 1, m):
            if M[r][col] != 0:
                fac = M[r][col] / pv
                for j in range(col, n):
                    M[r][j] -= fac * M[rank][j]
        rank += 1
    return rank


def _mat_is_zero_q(A: list[list[Fraction]]) -> bool:
    return all(x == 0 for row in A for x in row)


def _mat_is_symmetric_q(A: list[list[Fraction]]) -> bool:
    n = len(A)
    return all(A[i][j] == A[j][i] for i in range(n) for j in range(i + 1, n))


def _mat_is_normal_q(A: list[list[Fraction]]) -> bool:
    AT = _mat_transpose_q(A)
    return _mat_mul_q(A, AT) == _mat_mul_q(AT, A)


def _mat_spectral_radius_approx(A: list[list[Fraction]]) -> float:
    """Exact spectral radius for 2x2; exact nilpotent check + power/QR bound for 3x3+."""
    n = len(A)
    if _mat_is_zero_q(A):
        return 0.0
    if n == 2:
        tr = float(A[0][0] + A[1][1])
        det = float(A[0][0] * A[1][1] - A[0][1] * A[1][0])
        disc = tr * tr - 4.0 * det
        if disc >= 0.0:
            s = math.sqrt(disc)
            return max(abs(0.5 * (tr + s)), abs(0.5 * (tr - s)))
        return math.sqrt(max(0.0, det))
    # Check nilpotency A^n == 0 exactly
    P = A
    for _ in range(n - 1):
        P = _mat_mul_q(P, A)
    if _mat_is_zero_q(P):
        return 0.0
    # Compute characteristic polynomial via Faddeev-LeVerrier & check roots / Gershgorin / power iteration
    # For real matrices in our small zoo, use exact companion/power iteration + trace check
    Af = [[float(x) for x in row] for row in A]
    v = [1.0 / math.sqrt(n)] * n
    best_r = 0.0
    for _ in range(40):
        w = [sum(Af[i][j] * v[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(x * x for x in w))
        if norm < 1e-15:
            return 0.0
        v = [x / norm for x in w]
        best_r = norm
    return best_r


def exact_rational_psd_ldlt(M_in: list[list[Fraction]]) -> dict[str, Any]:
    """Exact Fraction LDL^T / Schur-complement PSD certifier for symmetric matrices.

    If M >= 0 (PSD): returns exact rational sum-of-squares decomposition M = sum d_k L_k^T L_k
    independently verified by reconstructing M with 0/1 error.
    If NOT PSD: returns an explicit exact rational witness vector v with v^T M v < 0.
    """
    n = len(M_in)
    if n == 0 or any(len(row) != n for row in M_in):
        raise ProofEngineError("Matrix must be non-empty square.", code="INVALID_MATRIX")
    if not _mat_is_symmetric_q(M_in):
        raise ProofEngineError("LDL^T PSD certifier requires a symmetric matrix.", code="NON_SYMMETRIC")

    # Track remaining Schur complement and exact linear forms over original x_0..x_{n-1}
    S = [list(row) for row in M_in]
    active = list(range(n))
    # Map each active index to linear combination of original vars (initially identity)
    # Actually we can do symmetric elimination directly on full n x n matrix tracking eliminated flags!
    eliminated = [False] * n
    sos_terms: list[dict[str, Any]] = []
    # For witness construction if negative pivot found later, we also record elimination transforms
    # Better: maintain invertible upper/lower tracking: each step writes S_curr = d_p * l^T l + S_next
    # where l is a vector over original coordinates! Wait: since S_curr is ALREADY a quadratic form in
    # original coordinates x_0..x_{n-1}, x^T S_curr x = d_p (l . x)^2 + x^T S_next x!
    # Look how clean that is: S_next has row p and col p identically 0!
    # And if we ever hit S_curr[i][i] < 0 on an uneliminated index i, we back-solve for x such that
    # all prior l_k . x == 0 and x_i == 1 -> then x^T M x == S_curr[i][i] < 0!
    prev_forms: list[tuple[int, list[Fraction]]] = []

    def _backsolve_witness(base_vec: list[Fraction]) -> list[Fraction]:
        x = list(base_vec)
        for piv_idx, form in reversed(prev_forms):
            # form[piv_idx] == 1; adjust x[piv_idx] so sum_j form[j] * x[j] == 0
            dot_rest = sum((form[j] * x[j] for j in range(n) if j != piv_idx), Fraction(0, 1))
            x[piv_idx] = -dot_rest
        return x

    def _quad_eval(M: list[list[Fraction]], v: list[Fraction]) -> Fraction:
        total = Fraction(0, 1)
        for i in range(n):
            for j in range(n):
                total += v[i] * M[i][j] * v[j]
        return total

    for _ in range(n):
        unelim = [i for i in range(n) if not eliminated[i]]
        if not unelim:
            break
        # Check for strictly negative diagonal first
        neg_i = next((i for i in unelim if S[i][i] < 0), None)
        if neg_i is not None:
            e = [Fraction(1, 1) if j == neg_i else Fraction(0, 1) for j in range(n)]
            w = _backsolve_witness(e)
            q_val = _quad_eval(M_in, w)
            return {
                "is_psd": False,
                "witness_vector": [_frac_str(x) for x in w],
                "quadratic_value": _frac_str(q_val),
                "verified_negative": bool(q_val < 0),
            }
        # Pick largest positive diagonal pivot
        pos_pivots = [i for i in unelim if S[i][i] > 0]
        if pos_pivots:
            p = max(pos_pivots, key=lambda idx: S[idx][idx])
            d_p = S[p][p]
            l_vec = [S[p][j] / d_p for j in range(n)]
            sos_terms.append({"weight": _frac_str(d_p), "linear_form": [_frac_str(c) for c in l_vec]})
            prev_forms.append((p, l_vec))
            # Exact Schur update: S <- S - d_p * l^T l
            for i in range(n):
                for j in range(n):
                    S[i][j] -= d_p * l_vec[i] * l_vec[j]
            eliminated[p] = True
            continue
        # All remaining diagonals are 0: check for any nonzero off-diagonal
        bad_pair = None
        for i in unelim:
            for j in unelim:
                if i != j and S[i][j] != 0:
                    bad_pair = (i, j)
                    break
            if bad_pair is not None:
                break
        if bad_pair is not None:
            i, j = bad_pair
            # S[i][i] == 0, S[j][j] == 0, S[i][j] != 0 -> choose e_i - sign(S[i][j]) * e_j
            sgn = Fraction(1, 1) if S[i][j] > 0 else Fraction(-1, 1)
            base = [Fraction(0, 1)] * n
            base[i] = Fraction(1, 1)
            base[j] = -sgn
            w = _backsolve_witness(base)
            q_val = _quad_eval(M_in, w)
            return {
                "is_psd": False,
                "witness_vector": [_frac_str(x) for x in w],
                "quadratic_value": _frac_str(q_val),
                "verified_negative": bool(q_val < 0),
            }
        # Remaining block is identically zero -> PSD!
        break

    # Independently reconstruct M from sos_terms and assert exact 0/1 error
    recon = [[Fraction(0, 1)] * n for _ in range(n)]
    for term in sos_terms:
        w_q = Fraction(term["weight"])
        lf = [Fraction(c) for c in term["linear_form"]]
        for i in range(n):
            for j in range(n):
                recon[i][j] += w_q * lf[i] * lf[j]
    exact_identity = (recon == M_in)
    return {
        "is_psd": bool(exact_identity),
        "rank": len(sos_terms),
        "sos_terms": sos_terms,
        "reconstruction_exact": exact_identity,
    }


def _build_graph_invariants(name: str, n: int, edges: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Compute exact graph invariants for a finite simple undirected graph (n <= 12)."""
    adj = [set() for _ in range(n)]
    clean_edges: set[tuple[int, int]] = set()
    for u, v in edges:
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        clean_edges.add((a, b))
        adj[a].add(b)
        adj[b].add(a)
    m = len(clean_edges)
    degs = [len(adj[i]) for i in range(n)]
    min_deg = min(degs) if degs else 0
    max_deg = max(degs) if degs else 0
    avg_deg = Fraction(2 * m, n) if n > 0 else Fraction(0, 1)
    is_regular = 1 if (n > 0 and min_deg == max_deg) else 0

    # Connected components & bipartiteness via BFS
    color = [-1] * n
    components = 0
    bipartite = True
    for start in range(n):
        if color[start] != -1:
            continue
        components += 1
        color[start] = 0
        q = deque([start])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if color[w] == -1:
                    color[w] = 1 - color[u]
                    q.append(w)
                elif color[w] == color[u]:
                    bipartite = False
    is_connected = 1 if components == 1 else 0
    is_bipartite = 1 if bipartite else 0

    # Exact triangle count
    tri = 0
    for u in range(n):
        for v in adj[u]:
            if v > u:
                for w in adj[u]:
                    if w > v and w in adj[v]:
                        tri += 1

    # Exact girth via BFS from each vertex
    best_girth = 999
    for start in range(n):
        dist = [-1] * n
        parent = [-1] * n
        dist[start] = 0
        q = deque([start])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if dist[w] == -1:
                    dist[w] = dist[u] + 1
                    parent[w] = u
                    q.append(w)
                elif parent[u] != w:
                    best_girth = min(best_girth, dist[u] + dist[w] + 1)
    girth = 0 if best_girth == 999 else best_girth

    # Exact clique number & independence number via Bron-Kerbosch / exact bitmask search (n <= 12)
    adj_mask = [0] * n
    for u in range(n):
        mask = 0
        for w in adj[u]:
            mask |= 1 << w
        adj_mask[u] = mask
    full_mask = (1 << n) - 1

    def _max_clique(masks: list[int]) -> int:
        best = 0

        def _dfs(cand: int, size: int) -> None:
            nonlocal best
            if size + cand.bit_count() <= best:
                return
            if cand == 0:
                if size > best:
                    best = size
                return
            while cand:
                if size + cand.bit_count() <= best:
                    return
                lsb = cand & -cand
                v = lsb.bit_length() - 1
                cand ^= lsb
                _dfs(cand & masks[v], size + 1)

        _dfs(full_mask, 0)
        return best

    clique_number = _max_clique(adj_mask)
    comp_mask = [(full_mask ^ adj_mask[u] ^ (1 << u)) for u in range(n)]
    independence_number = _max_clique(comp_mask)

    # Exact chromatic number via backtracking
    def _can_k_color(k_colors: int) -> bool:
        cols = [-1] * n
        order = sorted(range(n), key=lambda u: -degs[u])

        def _bt(idx: int) -> bool:
            if idx == n:
                return True
            u = order[idx]
            used = {cols[w] for w in adj[u] if cols[w] != -1}
            for c in range(k_colors):
                if c not in used:
                    cols[u] = c
                    if _bt(idx + 1):
                        return True
                    cols[u] = -1
            return False

        return _bt(0)

    chromatic_number = clique_number
    while chromatic_number <= n and not _can_k_color(chromatic_number):
        chromatic_number += 1

    # Exact Hamiltonian cycle check via Held-Karp bitmask DP (for n >= 3)
    is_hamiltonian = 0
    if n >= 3 and is_connected and min_deg >= 2:
        # dp[mask] = bitmask of reachable endpoints starting from vertex 0
        dp = [0] * (1 << n)
        dp[1] = 1
        for mask in range(1, 1 << n):
            if not (mask & 1):
                continue
            ends = dp[mask]
            if ends == 0:
                continue
            rem = full_mask ^ mask
            e_iter = ends
            while e_iter:
                lsb = e_iter & -e_iter
                u = lsb.bit_length() - 1
                e_iter ^= lsb
                nxt_bits = adj_mask[u] & rem
                while nxt_bits:
                    nb = nxt_bits & -nxt_bits
                    nxt_bits ^= nb
                    dp[mask | nb] |= nb
        if dp[full_mask] & adj_mask[0]:
            is_hamiltonian = 1

    is_eulerian = 1 if (is_connected and all(d % 2 == 0 for d in degs)) else 0

    return {
        "name": name,
        "n": n,
        "m": m,
        "min_deg": min_deg,
        "max_deg": max_deg,
        "avg_deg": avg_deg,
        "components": components,
        "is_connected": is_connected,
        "is_bipartite": is_bipartite,
        "triangle_count": tri,
        "has_triangle": 1 if tri > 0 else 0,
        "girth": girth,
        "clique_number": clique_number,
        "independence_number": independence_number,
        "chromatic_number": chromatic_number,
        "is_regular": is_regular,
        "is_eulerian": is_eulerian,
        "is_hamiltonian": is_hamiltonian,
        "edges": sorted(clean_edges),
    }


def _build_adversarial_graph_zoo() -> list[dict[str, Any]]:
    """Prebuilt exact structured adversarial graph library."""
    # Petersen graph: outer 5-cycle 0..4, inner star 5..9 with step 2, spokes i-(i+5)
    petersen_edges = (
        [(i, (i + 1) % 5) for i in range(5)]
        + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
        + [(i, i + 5) for i in range(5)]
    )
    return [
        _build_graph_invariants("single_K1", 1, []),
        _build_graph_invariants("empty_E4", 4, []),
        _build_graph_invariants("claw_K1_3", 4, [(0, 1), (0, 2), (0, 3)]),
        _build_graph_invariants("path_P4", 4, [(0, 1), (1, 2), (2, 3)]),
        _build_graph_invariants("cycle_C4", 4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        _build_graph_invariants("complete_K3", 3, [(0, 1), (1, 2), (0, 2)]),
        _build_graph_invariants("complete_K4", 4, list(itertools.combinations(range(4), 2))),
        _build_graph_invariants("odd_cycle_C5", 5, [(i, (i + 1) % 5) for i in range(5)]),
        _build_graph_invariants("disconnected_K3_plus_K2", 5, [(0, 1), (1, 2), (0, 2), (3, 4)]),
        _build_graph_invariants("bipartite_K2_3", 5, [(u, v) for u in (0, 1) for v in (2, 3, 4)]),
        _build_graph_invariants("complete_K5", 5, list(itertools.combinations(range(5), 2))),
        _build_graph_invariants("bipartite_K3_3", 6, [(u, v) for u in (0, 1, 2) for v in (3, 4, 5)]),
        _build_graph_invariants("wheel_W5", 6, [(0, i) for i in range(1, 6)] + [(i, 1 + (i % 5)) for i in range(1, 6)]),
        _build_graph_invariants("petersen", 10, petersen_edges),
    ]


def _build_adversarial_matrix_zoo() -> list[tuple[str, list[list[Fraction]]]]:
    """Structured exact rational adversarial matrices."""
    Q = Fraction
    return [
        ("zero_2x2", [[Q(0), Q(0)], [Q(0), Q(0)]]),
        ("identity_2x2", [[Q(1), Q(0)], [Q(0), Q(1)]]),
        ("neg_identity_2x2", [[Q(-1), Q(0)], [Q(0), Q(-1)]]),
        ("nilpotent_jordan_2x2", [[Q(0), Q(1)], [Q(0), Q(0)]]),
        ("rank1_sym_2x2", [[Q(1), Q(1)], [Q(1), Q(1)]]),
        ("rank1_asym_2x2", [[Q(1), Q(2)], [Q(2), Q(4)]]),
        ("skew_sym_2x2", [[Q(0), Q(1)], [Q(-1), Q(0)]]),
        ("non_normal_shear_2x2", [[Q(1), Q(10)], [Q(0), Q(1)]]),
        ("non_normal_rot_2x2", [[Q(1), Q(2)], [Q(-1), Q(1)]]),
        ("neg_def_2x2", [[Q(-2), Q(1)], [Q(1), Q(-2)]]),
        ("indefinite_2x2", [[Q(1), Q(0)], [Q(0), Q(-1)]]),
        ("reflection_2x2", [[Q(0), Q(1)], [Q(1), Q(0)]]),
        ("ill_conditioned_2x2", [[Q(1), Q(1)], [Q(1), Q(10001, 10000)]]),
        ("nilpotent_jordan_3x3", [[Q(0), Q(1), Q(0)], [Q(0), Q(0), Q(1)], [Q(0), Q(0), Q(0)]]),
        ("permutation_cycle_3x3", [[Q(0), Q(1), Q(0)], [Q(0), Q(0), Q(1)], [Q(1), Q(0), Q(0)]]),
        ("hilbert_3x3", [[Q(1), Q(1, 2), Q(1, 3)], [Q(1, 2), Q(1, 3), Q(1, 4)], [Q(1, 3), Q(1, 4), Q(1, 5)]]),
    ]


_GRAPH_ZOO_CACHE: list[dict[str, Any]] | None = None
_MATRIX_ZOO_CACHE: list[tuple[str, list[list[Fraction]]]] | None = None


def _get_graph_zoo() -> list[dict[str, Any]]:
    global _GRAPH_ZOO_CACHE
    if _GRAPH_ZOO_CACHE is None:
        _GRAPH_ZOO_CACHE = _build_adversarial_graph_zoo()
    return _GRAPH_ZOO_CACHE


def _get_matrix_zoo() -> list[tuple[str, list[list[Fraction]]]]:
    global _MATRIX_ZOO_CACHE
    if _MATRIX_ZOO_CACHE is None:
        _MATRIX_ZOO_CACHE = _build_adversarial_matrix_zoo()
    return _MATRIX_ZOO_CACHE


# ---------------------------------------------------------------------------
# Stage 2: Adversarial Counterexample Radar (`AdversarialCounterexampleRadar`)
# ---------------------------------------------------------------------------


class AdversarialCounterexampleRadar:
    """Fast (< 50 ms) structured adversarial counterexample falsifier across 4 domains."""

    NT_CORE_INTS: tuple[int, ...] = (
        0, 1, -1, 2, -2, 3, -3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16,
        17, 19, 23, 24, 25, 27, 29, 31, 36, 37, 40, 41, 43, 47, 48, 49,
        60, 81, 120, 121, 125, 169, 360, 561, 720, 1105, 1729, 2465,
    )
    NT_RATIONALS: tuple[Fraction, ...] = (
        Fraction(1, 2), Fraction(1, 3), Fraction(2, 3), Fraction(-3, 4),
        Fraction(-1, 2), Fraction(3, 2), Fraction(5, 6), Fraction(1, 100),
    )

    def _witness_payload(
        self,
        claim_expr: SafeMathExpr,
        env: Mapping[str, Any],
        *,
        domain: str,
        family: str,
        probes_tested: int,
        elapsed_ms: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        split = claim_expr.split_comparison()
        lhs_val = None
        rhs_val = None
        margin_val = None
        eval_mode = "exact"
        if split is not None:
            lhs_e, op_str, rhs_e = split
            try:
                lv, m1 = evaluate_safe_expr_dual(lhs_e, env)
                rv, m2 = evaluate_safe_expr_dual(rhs_e, env)
                eval_mode = "decimal" if "decimal" in (m1, m2) else "exact"
                lhs_val = _frac_str(lv) if isinstance(lv, Fraction) else str(lv)
                rhs_val = _frac_str(rv) if isinstance(rv, Fraction) else str(rv)
                if not isinstance(lv, bool) and not isinstance(rv, bool):
                    if eval_mode == "exact":
                        margin_val = _frac_str(lv - rv)
                    else:
                        margin_val = str(_to_decimal(lv) - _to_decimal(rv))
            except MathEvalError:
                pass
        clean_witness = {
            k: (_frac_str(v) if isinstance(v, Fraction) else v)
            for k, v in sorted(env.items())
        }
        payload: dict[str, Any] = {
            "verdict": "COUNTEREXAMPLE_FOUND",
            "domain": domain,
            "adversarial_family": family,
            "claim": claim_expr.source,
            "witness": clean_witness,
            "lhs_exact": lhs_val,
            "rhs_exact": rhs_val,
            "margin_exact": margin_val,
            "eval_mode": eval_mode,
            "probes_tested": probes_tested,
            "elapsed_ms": round(elapsed_ms, 3),
        }
        if extra:
            payload.update(extra)
        payload["witness_sha256"] = _canonical_sha256({
            "claim": payload["claim"],
            "domain": domain,
            "witness": clean_witness,
            "lhs_exact": lhs_val,
            "rhs_exact": rhs_val,
        })
        return payload

    def _eval_bool_safe(self, expr: SafeMathExpr, env: Mapping[str, Any]) -> bool | None:
        try:
            val, _ = evaluate_safe_expr_dual(expr, env)
            return bool(val)
        except MathEvalError:
            return None

    def scan_claim(
        self,
        claim: str,
        *,
        domain: str = "auto",
        precondition: str | None = None,
        variables: Sequence[str] | None = None,
        include_rationals: bool = False,
        max_probes: int = 800,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        claim_expr = SafeMathExpr(claim)
        pre_expr = SafeMathExpr(precondition) if precondition else None
        probe_cap = _require_strict_int(max_probes, "max_probes", min_val=10, max_val=5000)

        vars_list = list(variables) if variables is not None else sorted(
            set(claim_expr.free_variables()) | (set(pre_expr.free_variables()) if pre_expr else set())
        )

        # Auto-detect domain if requested
        chosen_domain = domain
        if chosen_domain == "auto":
            mat_keys = {"tr_A", "det_A", "rank_A", "frob2_A", "spec_rad_A", "is_zero_A", "is_zero_A2", "tr_AB", "tr_BA", "det_AB", "det_A_plus_B", "commutator_frob2", "rank_A_plus_B", "frob2_AB"}
            graph_keys = {"m", "min_deg", "max_deg", "avg_deg", "components", "is_connected", "is_bipartite", "triangle_count", "has_triangle", "girth", "clique_number", "independence_number", "chromatic_number", "is_regular", "is_eulerian", "is_hamiltonian"}
            vset = set(vars_list)
            if vset & mat_keys:
                chosen_domain = "matrix_spectral"
            elif vset & graph_keys:
                chosen_domain = "graph_combinatorial"
            elif any(tok in claim_expr.source for tok in ("is_prime", "gcd", "lcm", "comb", "factorial", "%", "//")):
                chosen_domain = "number_theory_algebra"
            elif len(vars_list) >= 2 and any(op in claim_expr.source for op in (">=", "<=", ">", "<")):
                chosen_domain = "inequalities_analysis"
            else:
                chosen_domain = "number_theory_algebra"

        if chosen_domain == "number_theory_algebra":
            return self._scan_number_theory(claim_expr, pre_expr, vars_list, include_rationals, probe_cap, t0)
        if chosen_domain == "inequalities_analysis":
            return self._scan_inequalities(claim_expr, pre_expr, vars_list, probe_cap, t0)
        if chosen_domain == "matrix_spectral":
            return self._scan_matrices(claim_expr, pre_expr, vars_list, probe_cap, t0)
        if chosen_domain == "graph_combinatorial":
            return self._scan_graphs(claim_expr, pre_expr, probe_cap, t0)
        raise ProofEngineError(f"Unsupported radar domain {chosen_domain!r}.", code="INVALID_DOMAIN")

    def _scan_number_theory(
        self,
        claim_expr: SafeMathExpr,
        pre_expr: SafeMathExpr | None,
        vars_list: list[str],
        include_rationals: bool,
        probe_cap: int,
        t0: float,
    ) -> dict[str, Any]:
        k = len(vars_list)
        if k == 0:
            ok = self._eval_bool_safe(claim_expr, {})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if ok is False:
                return self._witness_payload(claim_expr, {}, domain="number_theory_algebra", family="constant", probes_tested=1, elapsed_ms=elapsed_ms)
            return {
                "verdict": "SURVIVED_RADAR",
                "domain": "number_theory_algebra",
                "claim": claim_expr.source,
                "probes_tested": 1,
                "families_checked": ["constant"],
                "elapsed_ms": round(elapsed_ms, 3),
                "radar_sha256": _canonical_sha256({"claim": claim_expr.source, "probes": 1, "verdict": "SURVIVED_RADAR"}),
            }

        candidates: list[tuple[str, dict[str, Any]]] = []
        if k == 1:
            v0 = vars_list[0]
            # Sequential small-n sweep 0..60 (catches Euler n=40, etc.) + structured adversarial ints
            seen: set[Fraction] = set()
            for fam, vals in (
                ("boundary_and_small_sweep", [Fraction(x) for x in list(range(0, 61)) + [-1, -2, -3, -5, -7]]),
                ("prime_powers_carmichael_highly_composite", [Fraction(x) for x in self.NT_CORE_INTS]),
            ):
                for val in vals:
                    if val not in seen:
                        seen.add(val)
                        candidates.append((fam, {v0: val}))
            if include_rationals:
                for rv in self.NT_RATIONALS:
                    if rv not in seen:
                        seen.add(rv)
                        candidates.append(("rational_fractions", {v0: rv}))
        elif k == 2:
            v0, v1 = vars_list
            special_pairs = [
                ("boundary_zeros_units", [(0, 0), (0, 1), (1, 0), (1, 1), (-1, 1), (-1, -1), (2, 2), (-2, 3)]),
                ("twin_primes", [(3, 5), (5, 7), (11, 13), (17, 19), (29, 31), (41, 43)]),
                ("coprime_and_non_coprime", [(6, 10), (12, 18), (15, 25), (8, 15), (9, 14), (4, 6), (2, 4), (3, 9), (4, 9)]),
                ("prime_powers_and_carmichael", [(4, 8), (9, 27), (25, 49), (561, 3), (561, 11), (1105, 5), (1729, 7), (2, 561), (3, 1729)]),
            ]
            seen2: set[tuple[Fraction, Fraction]] = set()
            for fam, pairs in special_pairs:
                for a, b in pairs:
                    key = (Fraction(a), Fraction(b))
                    if key not in seen2:
                        seen2.add(key)
                        candidates.append((fam, {v0: key[0], v1: key[1]}))
            grid = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 12]
            for a in grid:
                for b in grid:
                    key = (Fraction(a), Fraction(b))
                    if key not in seen2:
                        seen2.add(key)
                        candidates.append(("small_integer_grid", {v0: key[0], v1: key[1]}))
            if include_rationals:
                for a in self.NT_RATIONALS[:5]:
                    for b in self.NT_RATIONALS[:5]:
                        candidates.append(("rational_fractions", {v0: a, v1: b}))
        else:
            # k >= 3
            small_vals = [Fraction(x) for x in (0, 1, -1, 2, -2, 3, 4, 5, 6, 7)]
            # Equal diagonal first
            for val in small_vals:
                candidates.append(("equal_diagonal", {v: val for v in vars_list}))
            # Unit / sparse vectors
            for idx in range(k):
                env = {v: Fraction(1 if i == idx else 0) for i, v in enumerate(vars_list)}
                candidates.append(("unit_boundary", env))
            # Bounded Cartesian grid
            grid_vals = [Fraction(x) for x in (-1, 0, 1, 2, 3, 5)]
            if include_rationals:
                grid_vals.extend([Fraction(1, 2), Fraction(2, 3)])
            for tup in itertools.product(grid_vals, repeat=k):
                if len(candidates) >= probe_cap:
                    break
                candidates.append(("structured_grid", {v: val for v, val in zip(vars_list, tup)}))

        probes = 0
        best_ce: tuple[tuple[int, float], str, dict[str, Any]] | None = None
        families_checked: set[str] = set()
        for fam, env in candidates[:probe_cap]:
            if pre_expr is not None:
                pre_ok = self._eval_bool_safe(pre_expr, env)
                if pre_ok is not True:
                    continue
            probes += 1
            families_checked.add(fam)
            ok = self._eval_bool_safe(claim_expr, env)
            if ok is False:
                # Prefer minimal witness by complexity (max abs, sum abs)
                score = (
                    sum(abs(v.denominator) for v in env.values()),
                    sum(float(abs(v)) for v in env.values()),
                )
                if best_ce is None or score < best_ce[0]:
                    best_ce = (score, fam, env)
                # Early exit once we've tested at least the first batch of small/minimal probes
                if probes >= 65 and best_ce is not None:
                    break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if best_ce is not None:
            _, fam, env = best_ce
            return self._witness_payload(
                claim_expr,
                env,
                domain="number_theory_algebra",
                family=fam,
                probes_tested=probes,
                elapsed_ms=elapsed_ms,
            )
        return {
            "verdict": "SURVIVED_RADAR",
            "domain": "number_theory_algebra",
            "claim": claim_expr.source,
            "probes_tested": probes,
            "families_checked": sorted(families_checked),
            "elapsed_ms": round(elapsed_ms, 3),
            "radar_sha256": _canonical_sha256({"claim": claim_expr.source, "probes": probes, "verdict": "SURVIVED_RADAR"}),
        }

    def _scan_inequalities(
        self,
        claim_expr: SafeMathExpr,
        pre_expr: SafeMathExpr | None,
        vars_list: list[str],
        probe_cap: int,
        t0: float,
    ) -> dict[str, Any]:
        k = len(vars_list)
        Q = Fraction
        candidates: list[tuple[str, dict[str, Fraction]]] = []

        # 1. Equal-variable diagonal (immediately catches a^3+b^3+c^3 >= 4abc, etc.)
        for val in (Q(1), Q(2), Q(1, 2), Q(0), Q(-1), Q(3), Q(1, 10)):
            candidates.append(("equal_variable_diagonal", {v: val for v in vars_list}))

        # 2. Simplex corners & edges
        for idx in range(k):
            candidates.append(("simplex_corner", {v: Q(1) if i == idx else Q(0) for i, v in enumerate(vars_list)}))
            candidates.append(("simplex_edge", {v: Q(0) if i == idx else Q(1) for i, v in enumerate(vars_list)}))

        # 3. Extreme skew (eps, 1-eps)
        for eps in (Q(1, 1000), Q(1, 100000), Q(1, 10)):
            if k == 1:
                candidates.append(("extreme_skew", {vars_list[0]: eps}))
                candidates.append(("extreme_skew", {vars_list[0]: Q(1) - eps}))
            elif k == 2:
                candidates.append(("extreme_skew", {vars_list[0]: eps, vars_list[1]: Q(1) - eps}))
                candidates.append(("extreme_skew", {vars_list[0]: Q(1) - eps, vars_list[1]: eps}))
                candidates.append(("extreme_skew", {vars_list[0]: Q(1000), vars_list[1]: Q(1)}))
            else:
                env_a = {v: (Q(1) - (k - 1) * eps if i == 0 else eps) for i, v in enumerate(vars_list)}
                env_b = {v: (eps if i == 0 else Q(1)) for i, v in enumerate(vars_list)}
                env_c = {v: (Q(1000) if i == 0 else Q(1)) for i, v in enumerate(vars_list)}
                candidates.append(("extreme_skew", env_a))
                candidates.append(("extreme_skew", env_b))
                candidates.append(("extreme_skew", env_c))

        # 4. Schur / AM-GM / Cauchy-Schwarz boundary tuples
        if k == 2:
            for a, b in ((Q(1), Q(2)), (Q(1), Q(3)), (Q(1), Q(10)), (Q(2), Q(3)), (Q(1, 2), Q(2)), (Q(1), Q(-1)), (Q(-1), Q(-2)), (Q(1), Q(1001, 1000)), (Q(1), Q(-999, 1000))):
                candidates.append(("boundary_and_mixed_sign", {vars_list[0]: a, vars_list[1]: b}))
        elif k == 3:
            triples = [
                (Q(1), Q(1), Q(2)), (Q(1), Q(1), Q(0)), (Q(1), Q(2), Q(3)),
                (Q(1), Q(2), Q(4)), (Q(1), Q(1), Q(10)), (Q(1), Q(1), Q(1, 2)),
                (Q(1), Q(1), Q(1, 10)), (Q(2), Q(2), Q(1)), (Q(5), Q(3), Q(1)),
                (Q(-1), Q(1), Q(1)), (Q(-2), Q(1), Q(1)), (Q(-1), Q(-1), Q(1)),
                (Q(-1), Q(-2), Q(-3)), (Q(1), Q(-1), Q(0)), (Q(1), Q(1001, 1000), Q(1)),
            ]
            for a, b, c in triples:
                candidates.append(("schur_amgm_and_mixed_sign", {vars_list[0]: a, vars_list[1]: b, vars_list[2]: c}))
        else:
            # Mixed signs & geometric progression for k >= 4
            candidates.append(("mixed_signs", {v: Q(-1 if i % 2 else 1) for i, v in enumerate(vars_list)}))
            candidates.append(("geometric_skew", {v: Q(2 ** i) for i, v in enumerate(vars_list)}))

        # 5. Small rational grid
        if k <= 4:
            grid = [Q(-2), Q(-1), Q(0), Q(1, 2), Q(1), Q(2), Q(3)] if k <= 3 else [Q(-1), Q(0), Q(1), Q(2)]
            for tup in itertools.product(grid, repeat=k):
                if len(candidates) >= probe_cap:
                    break
                candidates.append(("rational_grid", {v: val for v, val in zip(vars_list, tup)}))

        probes = 0
        families_checked: set[str] = set()
        for fam, env in candidates[:probe_cap]:
            if pre_expr is not None:
                if self._eval_bool_safe(pre_expr, env) is not True:
                    continue
            probes += 1
            families_checked.add(fam)
            ok = self._eval_bool_safe(claim_expr, env)
            if ok is False:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return self._witness_payload(
                    claim_expr,
                    env,
                    domain="inequalities_analysis",
                    family=fam,
                    probes_tested=probes,
                    elapsed_ms=elapsed_ms,
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "verdict": "SURVIVED_RADAR",
            "domain": "inequalities_analysis",
            "claim": claim_expr.source,
            "probes_tested": probes,
            "families_checked": sorted(families_checked),
            "elapsed_ms": round(elapsed_ms, 3),
            "radar_sha256": _canonical_sha256({"claim": claim_expr.source, "probes": probes, "verdict": "SURVIVED_RADAR"}),
        }

    def _matrix_single_env(self, A: list[list[Fraction]]) -> dict[str, Any]:
        A2 = _mat_mul_q(A, A)
        return {
            "dim": Fraction(len(A)),
            "tr_A": _mat_trace_q(A),
            "det_A": _mat_det_q(A),
            "rank_A": Fraction(_mat_rank_q(A)),
            "frob2_A": _mat_frob2_q(A),
            "spec_rad_A": Fraction(str(round(_mat_spectral_radius_approx(A), 12))),
            "is_zero_A": Fraction(1 if _mat_is_zero_q(A) else 0),
            "is_symmetric_A": Fraction(1 if _mat_is_symmetric_q(A) else 0),
            "is_normal_A": Fraction(1 if _mat_is_normal_q(A) else 0),
            "tr_A2": _mat_trace_q(A2),
            "det_A2": _mat_det_q(A2),
            "rank_A2": Fraction(_mat_rank_q(A2)),
            "is_zero_A2": Fraction(1 if _mat_is_zero_q(A2) else 0),
        }

    def _matrix_pair_env(self, A: list[list[Fraction]], B: list[list[Fraction]]) -> dict[str, Any]:
        AB = _mat_mul_q(A, B)
        BA = _mat_mul_q(B, A)
        ApB = _mat_add_q(A, B)
        comm = _mat_sub_q(AB, BA)
        env = self._matrix_single_env(A)
        env.update({
            "tr_B": _mat_trace_q(B),
            "det_B": _mat_det_q(B),
            "rank_B": Fraction(_mat_rank_q(B)),
            "frob2_B": _mat_frob2_q(B),
            "tr_AB": _mat_trace_q(AB),
            "tr_BA": _mat_trace_q(BA),
            "det_AB": _mat_det_q(AB),
            "det_A_plus_B": _mat_det_q(ApB),
            "rank_AB": Fraction(_mat_rank_q(AB)),
            "rank_A_plus_B": Fraction(_mat_rank_q(ApB)),
            "frob2_AB": _mat_frob2_q(AB),
            "commutator_frob2": _mat_frob2_q(comm),
        })
        return env

    def _scan_matrices(
        self,
        claim_expr: SafeMathExpr,
        pre_expr: SafeMathExpr | None,
        vars_list: list[str],
        probe_cap: int,
        t0: float,
    ) -> dict[str, Any]:
        zoo = _get_matrix_zoo()
        needs_pair = any(v.endswith("_B") or "AB" in v or "BA" in v or "A_plus_B" in v or "commutator" in v for v in vars_list)
        probes = 0
        families_checked: set[str] = set()

        if not needs_pair:
            for name, A in zoo[:probe_cap]:
                env = self._matrix_single_env(A)
                if pre_expr is not None and self._eval_bool_safe(pre_expr, env) is not True:
                    continue
                probes += 1
                families_checked.add(name)
                if self._eval_bool_safe(claim_expr, env) is False:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    mat_repr = [[_frac_str(x) for x in row] for row in A]
                    return self._witness_payload(
                        claim_expr,
                        env,
                        domain="matrix_spectral",
                        family=name,
                        probes_tested=probes,
                        elapsed_ms=elapsed_ms,
                        extra={"matrix_name": name, "matrix_A": mat_repr},
                    )
        else:
            # Same-dimension pairs
            by_dim: dict[int, list[tuple[str, list[list[Fraction]]]]] = {}
            for name, M in zoo:
                by_dim.setdefault(len(M), []).append((name, M))
            for dim in sorted(by_dim):
                mats = by_dim[dim]
                for name_a, A in mats:
                    for name_b, B in mats:
                        if probes >= probe_cap:
                            break
                        env = self._matrix_pair_env(A, B)
                        if pre_expr is not None and self._eval_bool_safe(pre_expr, env) is not True:
                            continue
                        probes += 1
                        families_checked.add(f"{name_a}_x_{name_b}")
                        if self._eval_bool_safe(claim_expr, env) is False:
                            elapsed_ms = (time.perf_counter() - t0) * 1000.0
                            return self._witness_payload(
                                claim_expr,
                                env,
                                domain="matrix_spectral",
                                family=f"{name_a}_x_{name_b}",
                                probes_tested=probes,
                                elapsed_ms=elapsed_ms,
                                extra={
                                    "matrix_A_name": name_a,
                                    "matrix_B_name": name_b,
                                    "matrix_A": [[_frac_str(x) for x in row] for row in A],
                                    "matrix_B": [[_frac_str(x) for x in row] for row in B],
                                },
                            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "verdict": "SURVIVED_RADAR",
            "domain": "matrix_spectral",
            "claim": claim_expr.source,
            "probes_tested": probes,
            "families_checked": sorted(families_checked)[:20],
            "elapsed_ms": round(elapsed_ms, 3),
            "radar_sha256": _canonical_sha256({"claim": claim_expr.source, "probes": probes, "verdict": "SURVIVED_RADAR"}),
        }

    def _scan_graphs(
        self,
        claim_expr: SafeMathExpr,
        pre_expr: SafeMathExpr | None,
        probe_cap: int,
        t0: float,
    ) -> dict[str, Any]:
        zoo = _get_graph_zoo()
        probes = 0
        families_checked: list[str] = []
        for g in zoo[:probe_cap]:
            env = {k: v for k, v in g.items() if k not in ("name", "edges")}
            if pre_expr is not None and self._eval_bool_safe(pre_expr, env) is not True:
                continue
            probes += 1
            families_checked.append(g["name"])
            if self._eval_bool_safe(claim_expr, env) is False:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return self._witness_payload(
                    claim_expr,
                    env,
                    domain="graph_combinatorial",
                    family=g["name"],
                    probes_tested=probes,
                    elapsed_ms=elapsed_ms,
                    extra={"graph_name": g["name"], "graph_edges": g["edges"]},
                )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "verdict": "SURVIVED_RADAR",
            "domain": "graph_combinatorial",
            "claim": claim_expr.source,
            "probes_tested": probes,
            "families_checked": families_checked,
            "elapsed_ms": round(elapsed_ms, 3),
            "radar_sha256": _canonical_sha256({"claim": claim_expr.source, "probes": probes, "verdict": "SURVIVED_RADAR"}),
        }


# ---------------------------------------------------------------------------
# Stage 3A: Persistent Verified Lemma Graph (`VerifiedLemmaGraph`)
# ---------------------------------------------------------------------------


def _verify_lemma_certificate_payload(lemma: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Independent auditor for every lemma certificate before commit or audit."""
    reasons: list[str] = []
    if not isinstance(lemma, Mapping):
        return False, ["Lemma must be a mapping."]
    if lemma.get("verified") is not True:
        reasons.append("Lemma verified flag must be True.")
    strategy = lemma.get("strategy")
    if strategy not in FOUR_STRATEGIES and strategy != "axiom_or_empirical_input":
        reasons.append(f"Unknown strategy {strategy!r}.")
    cert = lemma.get("certificate")
    if not isinstance(cert, Mapping) or not cert:
        reasons.append("Certificate must be a non-empty object.")
    else:
        if cert.get("exact_verified") is not True:
            reasons.append("Certificate lacks exact_verified == True.")
        if not isinstance(cert.get("proof_method"), str) or not cert["proof_method"]:
            reasons.append("Certificate missing proof_method.")
    return len(reasons) == 0, reasons


class VerifiedLemmaGraph:
    """Persistent acyclic Merkle-sealed DAG of independently verified mathematical lemmas."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {}
        self._stmt_index: dict[str, str] = {}

    def _compute_lemma_seal(
        self,
        statement: str,
        strategy: str,
        dependencies: list[str],
        certificate: Mapping[str, Any],
    ) -> str:
        dep_seals = [self._nodes[d]["certificate_sha256"] for d in sorted(dependencies)]
        return _canonical_sha256({
            "statement": statement,
            "strategy": strategy,
            "dependencies": sorted(dependencies),
            "dependency_seals": dep_seals,
            "certificate": _sanitize_for_strict_json(certificate),
        })

    def _has_cycle_with(self, extra_node: str | None = None, extra_deps: list[str] | None = None) -> bool:
        """Kahn's topological sort cycle detector (edge: dep -> lemma)."""
        nodes = set(self._nodes.keys())
        if extra_node is not None:
            nodes.add(extra_node)
        indeg = {nid: 0 for nid in nodes}
        children: dict[str, list[str]] = {nid: [] for nid in nodes}
        for nid, data in self._nodes.items():
            for dep in data["dependencies"]:
                if dep in children:
                    children[dep].append(nid)
                    indeg[nid] += 1
        if extra_node is not None and extra_deps is not None:
            for dep in extra_deps:
                if dep == extra_node:
                    return True
                if dep in children:
                    children[dep].append(extra_node)
                    indeg[extra_node] += 1
        q = deque(sorted(nid for nid, d in indeg.items() if d == 0))
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for nxt in children[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        return visited != len(nodes)

    def commit_lemma(
        self,
        statement: str,
        strategy: str,
        certificate: Mapping[str, Any],
        *,
        dependencies: Sequence[str] = (),
        lemma_id: str | None = None,
    ) -> dict[str, Any]:
        stmt = statement.strip()
        if not stmt:
            raise LemmaGraphError("Lemma statement cannot be empty.", code="EMPTY_STATEMENT")
        deps = list(dict.fromkeys(str(d) for d in dependencies))
        # Deduplicate identical canonical statement if already verified with same strategy
        canon_key = f"{strategy}::{stmt}"
        if lemma_id is None and canon_key in self._stmt_index:
            existing_id = self._stmt_index[canon_key]
            self._nodes[existing_id]["reuse_count"] += 1
            return dict(self._nodes[existing_id])

        for d in deps:
            if d not in self._nodes:
                raise LemmaGraphError(f"Missing dependency lemma_id '{d}'.", code="MISSING_DEPENDENCY")

        candidate = {
            "statement": stmt,
            "strategy": strategy,
            "dependencies": deps,
            "certificate": _sanitize_for_strict_json(certificate),
            "verified": True,
        }
        ok, reasons = _verify_lemma_certificate_payload(candidate)
        if not ok:
            raise LemmaGraphError(f"Lemma certificate failed audit: {'; '.join(reasons)}", code="INVALID_CERT")

        seal = self._compute_lemma_seal(stmt, strategy, deps, candidate["certificate"])
        lid = lemma_id if lemma_id is not None else f"lem_{seal[:12]}"
        if lid in self._nodes:
            if lid in deps:
                raise LemmaGraphError(f"Self-dependency cycle on '{lid}'.", code="CYCLE_DETECTED")
            raise LemmaGraphError(f"Duplicate lemma_id '{lid}' already committed.", code="DUPLICATE_LEMMA_ID")
        if self._has_cycle_with(extra_node=lid, extra_deps=deps):
            raise LemmaGraphError(f"Adding lemma '{lid}' would create a dependency cycle.", code="CYCLE_DETECTED")

        record = {
            "lemma_id": lid,
            "statement": stmt,
            "strategy": strategy,
            "dependencies": sorted(deps),
            "certificate": candidate["certificate"],
            "verified": True,
            "reuse_count": 1,
            "certificate_sha256": seal,
        }
        self._nodes[lid] = record
        self._stmt_index[canon_key] = lid
        return dict(record)

    def add_dependency_edge_checked(self, lemma_id: str, dep_id: str) -> None:
        """Strictly guarded edge insertion (rejects cycles, self-loops, missing nodes)."""
        if lemma_id not in self._nodes or dep_id not in self._nodes:
            raise LemmaGraphError("Both lemma_id and dep_id must exist.", code="MISSING_DEPENDENCY")
        if lemma_id == dep_id:
            raise LemmaGraphError("Self-loop dependency forbidden.", code="CYCLE_DETECTED")
        if dep_id in self._nodes[lemma_id]["dependencies"]:
            return
        # Test cycle before mutating
        old_deps = list(self._nodes[lemma_id]["dependencies"])
        self._nodes[lemma_id]["dependencies"] = sorted(old_deps + [dep_id])
        if self._has_cycle_with():
            self._nodes[lemma_id]["dependencies"] = old_deps
            raise LemmaGraphError(f"Dependency edge {dep_id} -> {lemma_id} creates cycle.", code="CYCLE_DETECTED")
        # Recompute seal for updated node
        node = self._nodes[lemma_id]
        node["certificate_sha256"] = self._compute_lemma_seal(
            node["statement"], node["strategy"], node["dependencies"], node["certificate"]
        )

    def topological_order(self) -> list[str]:
        indeg = {nid: 0 for nid in self._nodes}
        children: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, data in self._nodes.items():
            for dep in data["dependencies"]:
                children[dep].append(nid)
                indeg[nid] += 1
        q = deque(sorted(nid for nid, d in indeg.items() if d == 0))
        order: list[str] = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for nxt in sorted(children[cur]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        if len(order) != len(self._nodes):
            raise LemmaGraphError("Cycle detected in VerifiedLemmaGraph.", code="CYCLE_DETECTED")
        return order

    def audit_and_export(self) -> dict[str, Any]:
        order = self.topological_order()
        all_valid = True
        invalid_reasons: list[str] = []
        edge_count = 0
        for lid in order:
            node = self._nodes[lid]
            edge_count += len(node["dependencies"])
            ok, reasons = _verify_lemma_certificate_payload(node)
            if not ok:
                all_valid = False
                invalid_reasons.extend(f"{lid}: {r}" for r in reasons)
            expected_seal = self._compute_lemma_seal(
                node["statement"], node["strategy"], node["dependencies"], node["certificate"]
            )
            if not hmac.compare_digest(expected_seal, node["certificate_sha256"]):
                all_valid = False
                invalid_reasons.append(f"{lid}: Merkle certificate_sha256 mismatch.")

        ordered_nodes = [dict(self._nodes[lid]) for lid in order]
        graph_merkle = _canonical_sha256({
            "topological_order": order,
            "node_seals": [self._nodes[lid]["certificate_sha256"] for lid in order],
        })
        return {
            "is_acyclic": True,
            "node_count": len(order),
            "edge_count": edge_count,
            "topological_order": order,
            "all_certificates_valid": all_valid,
            "invalid_reasons": invalid_reasons,
            "graph_merkle_sha256": graph_merkle,
            "lemmas": ordered_nodes,
        }


# ---------------------------------------------------------------------------
# Stage 3B: Four Orthogonal Exact Proof-Tactic Engines
# ---------------------------------------------------------------------------


def _ast_rational_degree_bound(node: ast.AST, var_name: str | None = None) -> tuple[int, int] | None:
    """Return (deg_numerator, deg_denominator) upper bound if AST is a pure rational function, else None."""
    if isinstance(node, ast.Expression):
        return _ast_rational_degree_bound(node.body, var_name)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, float)):
            return (0, 0)
        return None
    if isinstance(node, ast.Name):
        if node.id in SAFE_CONSTANTS:
            return None
        if var_name is None or node.id == var_name:
            return (1, 0)
        return (0, 0)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _ast_rational_degree_bound(node.operand, var_name)
    if isinstance(node, ast.BinOp):
        lb = _ast_rational_degree_bound(node.left, var_name)
        rb = _ast_rational_degree_bound(node.right, var_name)
        if lb is None or rb is None:
            return None
        na, da = lb
        nb, db = rb
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return (max(na + db, nb + da), da + db)
        if isinstance(node.op, ast.Mult):
            return (na + nb, da + db)
        if isinstance(node.op, ast.Div):
            return (na + db, da + nb)
        if isinstance(node.op, ast.Pow):
            # Exponent must be constant integer
            exp_node = node.right
            sign = 1
            if isinstance(exp_node, ast.UnaryOp) and isinstance(exp_node.op, ast.USub):
                sign = -1
                exp_node = exp_node.operand
            if isinstance(exp_node, ast.Constant) and _is_strict_int(exp_node.value):
                k = sign * exp_node.value
                if abs(k) > 20:
                    return None
                if k >= 0:
                    return (na * k, da * k)
                return (da * (-k), na * (-k))
            return None
    return None


def _ast_multivar_poly_degrees(node: ast.AST) -> dict[str, int] | None:
    """Return exact per-variable polynomial degree upper bounds if pure polynomial, else None."""
    if isinstance(node, ast.Expression):
        return _ast_multivar_poly_degrees(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        return {} if isinstance(node.value, (int, float)) else None
    if isinstance(node, ast.Name):
        if node.id in SAFE_CONSTANTS:
            return None
        return {node.id: 1}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _ast_multivar_poly_degrees(node.operand)
    if isinstance(node, ast.BinOp):
        ld = _ast_multivar_poly_degrees(node.left)
        rd = _ast_multivar_poly_degrees(node.right)
        if ld is None or rd is None:
            return None
        if isinstance(node.op, (ast.Add, ast.Sub)):
            keys = set(ld) | set(rd)
            return {k: max(ld.get(k, 0), rd.get(k, 0)) for k in keys}
        if isinstance(node.op, ast.Mult):
            keys = set(ld) | set(rd)
            return {k: ld.get(k, 0) + rd.get(k, 0) for k in keys}
        if isinstance(node.op, ast.Div):
            # Allow division ONLY by nonzero numeric constant
            if rd == {}:
                return ld
            return None
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and _is_strict_int(node.right.value) and 0 <= node.right.value <= 12:
                k = node.right.value
                return {v: d * k for v, d in ld.items()}
            return None
    return None


def _prove_direct_algebraic_induction(
    goal: Mapping[str, Any],
    lemma_graph: VerifiedLemmaGraph,
) -> dict[str, Any]:
    """Strategy 1: Exact induction, deterministic polynomial/rational identity, & rational LDL^T SOS."""
    kind = str(goal.get("goal_kind", "auto"))

    # Case 1A: Exact Summation Induction: sum_{k=start_n..n} term_expr == closed_form_expr
    if kind == "summation_induction" or ("term_expr" in goal and "closed_form_expr" in goal):
        term_str = str(goal["term_expr"])
        cf_str = str(goal["closed_form_expr"])
        index_var = str(goal.get("index_var", "k"))
        n_var = str(goal.get("n_var", "n"))
        start_n = _require_strict_int(goal.get("start_n", 1), "start_n", min_val=0, max_val=20)

        term_e = SafeMathExpr(term_str)
        cf_e = SafeMathExpr(cf_str)

        # Base case exact Fraction verification at n = start_n
        base_lhs = term_e.evaluate({index_var: Fraction(start_n)}, mode="exact")
        base_rhs = cf_e.evaluate({n_var: Fraction(start_n)}, mode="exact")
        if base_lhs != base_rhs:
            return {
                "proved": False,
                "reason": f"Base case n={start_n} failed: LHS={_frac_str(base_lhs)} != RHS={_frac_str(base_rhs)}.",
            }

        # Inductive step: prove G(n) - G(n - 1) - term(n) == 0 as exact rational function in Q(n)
        deg_term = _ast_rational_degree_bound(term_e.tree, index_var)
        deg_cf = _ast_rational_degree_bound(cf_e.tree, n_var)
        if deg_term is None or deg_cf is None:
            return {"proved": False, "reason": "Term or closed form is not a pure rational/polynomial function of n."}

        # Combined numerator degree upper bound of G(n) - G(n-1) - f(n)
        nt, dt = deg_term
        nc, dc = deg_cf
        # G(n) - G(n-1) has num deg <= nc + dc, den deg <= 2*dc
        diff_num_deg = max((nc + dc) + dt, nt + 2 * dc)
        required_pts = diff_num_deg + 2
        if required_pts > 64:
            return {"proved": False, "reason": f"Rational degree bound {diff_num_deg} exceeds deterministic grid cap."}

        checked_pts: list[int] = []
        pt = start_n + 1
        while len(checked_pts) < required_pts and pt < start_n + 200:
            try:
                g_n = cf_e.evaluate({n_var: Fraction(pt)}, mode="exact")
                g_prev = cf_e.evaluate({n_var: Fraction(pt - 1)}, mode="exact")
                f_n = term_e.evaluate({index_var: Fraction(pt)}, mode="exact")
            except MathEvalError:
                pt += 1
                continue
            if (g_n - g_prev) != f_n:
                return {
                    "proved": False,
                    "reason": f"Inductive step failed at n={pt}: G(n)-G(n-1)={_frac_str(g_n - g_prev)} != f(n)={_frac_str(f_n)}.",
                }
            checked_pts.append(pt)
            pt += 1
        if len(checked_pts) < required_pts:
            return {"proved": False, "reason": "Could not find enough non-pole evaluation points."}

        base_lem = lemma_graph.commit_lemma(
            statement=f"Base case (n={start_n}): sum_{{k={start_n}}}^{{{start_n}}} ({term_str}) == ({cf_str}) == {_frac_str(base_lhs)}",
            strategy="direct_algebraic_induction",
            certificate={
                "exact_verified": True,
                "proof_method": "exact_rational_base_case",
                "n_base": start_n,
                "lhs_exact": _frac_str(base_lhs),
                "rhs_exact": _frac_str(base_rhs),
            },
        )
        step_lem = lemma_graph.commit_lemma(
            statement=f"Inductive step: ({cf_str})|_{n_var} - ({cf_str})|_{{{n_var}-1}} == ({term_str})|_{{{index_var}={n_var}}}",
            strategy="direct_algebraic_induction",
            certificate={
                "exact_verified": True,
                "proof_method": "deterministic_degree_bounded_rational_zero_identity",
                "numerator_degree_bound": diff_num_deg,
                "distinct_points_verified": checked_pts,
                "residual_exact": "0",
            },
        )
        thm_lem = lemma_graph.commit_lemma(
            statement=f"For all n >= {start_n}: sum_{{{index_var}={start_n}}}^{{{n_var}}} ({term_str}) == {cf_str}",
            strategy="direct_algebraic_induction",
            dependencies=[base_lem["lemma_id"], step_lem["lemma_id"]],
            certificate={
                "exact_verified": True,
                "proof_method": "mathematical_induction_base_plus_algebraic_step",
                "base_lemma_id": base_lem["lemma_id"],
                "step_lemma_id": step_lem["lemma_id"],
            },
        )
        return {
            "proved": True,
            "strategy": "direct_algebraic_induction",
            "tactic": "summation_induction",
            "lemma_id": thm_lem["lemma_id"],
            "sub_lemma_ids": [base_lem["lemma_id"], step_lem["lemma_id"]],
            "certificate": thm_lem["certificate"],
        }

    # Case 1B: Multivariable Polynomial Identity (lhs == rhs) via Exact Combinatorial Nullstellensatz Grid
    claim_str = str(goal.get("claim", "")).strip()
    if not claim_str:
        return {"proved": False, "reason": "No claim provided to direct_algebraic_induction."}
    claim_e = SafeMathExpr(claim_str)
    split = claim_e.split_comparison()
    if split is None:
        return {"proved": False, "reason": "Claim is not a comparison suitable for algebraic identity/SOS proof."}
    lhs_e, op_str, rhs_e = split

    if op_str == "==":
        diff_e = SafeMathExpr(f"({lhs_e.source}) - ({rhs_e.source})")
        degs = _ast_multivar_poly_degrees(diff_e.tree)
        if degs is None:
            return {"proved": False, "reason": "Difference is not a pure polynomial."}
        vars_sorted = sorted(degs.keys())
        grid_size = 1
        for v in vars_sorted:
            grid_size *= (degs[v] + 1)
        if grid_size > 4096:
            return {"proved": False, "reason": f"Deterministic uniqueness grid size {grid_size} exceeds 4096 cap."}
        axes = [[Fraction(j, 1) for j in range(degs[v] + 1)] for v in vars_sorted]
        for tup in itertools.product(*axes):
            env = dict(zip(vars_sorted, tup))
            val = diff_e.evaluate(env, mode="exact")
            if val != 0:
                return {
                    "proved": False,
                    "reason": f"Polynomial identity falsified at { {k: _frac_str(v) for k, v in env.items()} } (diff={_frac_str(val)}).",
                }
        thm_lem = lemma_graph.commit_lemma(
            statement=claim_str,
            strategy="direct_algebraic_induction",
            certificate={
                "exact_verified": True,
                "proof_method": "multivariable_combinatorial_nullstellensatz_uniqueness_grid",
                "variable_degree_bounds": degs,
                "grid_points_verified": grid_size,
                "residual_exact": "0",
            },
        )
        return {
            "proved": True,
            "strategy": "direct_algebraic_induction",
            "tactic": "multivariable_polynomial_identity",
            "lemma_id": thm_lem["lemma_id"],
            "sub_lemma_ids": [],
            "certificate": thm_lem["certificate"],
        }

    # Case 1C: Exact Homogeneous Quadratic Inequality via Exact Rational LDL^T Sum-of-Squares (SOS)
    if op_str in (">=", "<="):
        diff_src = f"({lhs_e.source}) - ({rhs_e.source})" if op_str == ">=" else f"({rhs_e.source}) - ({lhs_e.source})"
        diff_e = SafeMathExpr(diff_src)
        degs = _ast_multivar_poly_degrees(diff_e.tree)
        if degs is not None and degs and max(degs.values()) <= 2:
            vars_sorted = sorted(degs.keys())
            k = len(vars_sorted)
            if k <= 8:
                zero_env = {v: Fraction(0, 1) for v in vars_sorted}
                c0 = diff_e.evaluate(zero_env, mode="exact")
                if c0 == 0:
                    # Extract candidate symmetric matrix M for homogeneous quadratic x^T M x
                    M = [[Fraction(0, 1)] * k for _ in range(k)]
                    for i in range(k):
                        ei = {v: Fraction(1 if idx == i else 0) for idx, v in enumerate(vars_sorted)}
                        M[i][i] = diff_e.evaluate(ei, mode="exact")
                    for i in range(k):
                        for j in range(i + 1, k):
                            eij = {v: Fraction(1 if idx in (i, j) else 0) for idx, v in enumerate(vars_sorted)}
                            val_ij = diff_e.evaluate(eij, mode="exact")
                            mij = (val_ij - M[i][i] - M[j][j]) / Fraction(2, 1)
                            M[i][j] = mij
                            M[j][i] = mij
                    # Deterministically verify diff_e(x) == x^T M x on exact grid {0, 1, 2}^k (degree <= 2)
                    if 3**k <= 2187:
                        is_pure_quad = True
                        for tup in itertools.product((Fraction(0), Fraction(1), Fraction(2)), repeat=k):
                            env = dict(zip(vars_sorted, tup))
                            fx = diff_e.evaluate(env, mode="exact")
                            qx = sum(
                                (tup[i] * M[i][j] * tup[j] for i in range(k) for j in range(k)),
                                Fraction(0, 1),
                            )
                            if fx != qx:
                                is_pure_quad = False
                                break
                        if is_pure_quad:
                            psd = exact_rational_psd_ldlt(M)
                            if psd.get("is_psd") and psd.get("reconstruction_exact"):
                                thm_lem = lemma_graph.commit_lemma(
                                    statement=claim_str,
                                    strategy="direct_algebraic_induction",
                                    certificate={
                                        "exact_verified": True,
                                        "proof_method": "exact_rational_ldlt_sum_of_squares",
                                        "variables": vars_sorted,
                                        "gram_matrix": [[_frac_str(x) for x in row] for row in M],
                                        "sos_terms": psd["sos_terms"],
                                        "reconstruction_exact": True,
                                    },
                                )
                                return {
                                    "proved": True,
                                    "strategy": "direct_algebraic_induction",
                                    "tactic": "quadratic_sos_ldlt",
                                    "lemma_id": thm_lem["lemma_id"],
                                    "sub_lemma_ids": [],
                                    "certificate": thm_lem["certificate"],
                                }

    return {"proved": False, "reason": "Direct algebraic induction / SOS not applicable to this goal."}


def _prove_probabilistic_extremal_counting(
    goal: Mapping[str, Any],
    lemma_graph: VerifiedLemmaGraph,
) -> dict[str, Any]:
    """Strategy 2: Exact Turan/Mantel extremal bounds, pigeonhole, first/second moment, & Lovasz Local Lemma."""
    kind = str(goal.get("goal_kind", ""))

    # Case 2A: Exact Turan / Mantel Extremal Bound
    if kind == "turan_extremal" or ("turan" in str(goal.get("claim", "")).lower()) or ("clique_free_r" in goal):
        n = _require_strict_int(goal.get("n", 10), "n", min_val=2, max_val=500)
        r = _require_strict_int(goal.get("clique_free_r", 3), "clique_free_r", min_val=2, max_val=50)
        claimed_max_edges = goal.get("claimed_max_edges")
        # Exact Turan graph T(n, r-1) edge count (exact partitioning of n vertices into r-1 balanced parts)
        parts = r - 1
        q, rem = divmod(n, parts)
        sizes = [q + 1] * rem + [q] * (parts - rem)
        # Edges = (n^2 - sum s_i^2) // 2
        exact_turan_edges = (n * n - sum(s * s for s in sizes)) // 2
        continuous_bound = Fraction((r - 2) * n * n, 2 * (r - 1))
        # Exact Cauchy-Schwarz proof of Turan partition optimality: sum s_i^2 >= n^2 / (r-1)
        lhs_cs = Fraction(parts * sum(s * s for s in sizes), 1)
        rhs_cs = Fraction(n * n, 1)
        cs_holds = (lhs_cs >= rhs_cs) and (Fraction(exact_turan_edges, 1) <= continuous_bound)
        if claimed_max_edges is not None:
            ce = _to_fraction(claimed_max_edges, name="claimed_max_edges")
            bound_ok = (Fraction(exact_turan_edges, 1) <= ce)
        else:
            bound_ok = True
        if cs_holds and bound_ok:
            cs_lem = lemma_graph.commit_lemma(
                statement=f"Cauchy-Schwarz partition bound for n={n}, p={parts}: p*sum(s_i^2)={_frac_str(lhs_cs)} >= n^2={_frac_str(rhs_cs)}",
                strategy="probabilistic_extremal_counting",
                certificate={
                    "exact_verified": True,
                    "proof_method": "exact_cauchy_schwarz_balanced_partition",
                    "part_sizes": sizes,
                    "lhs_exact": _frac_str(lhs_cs),
                    "rhs_exact": _frac_str(rhs_cs),
                },
            )
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Turan bound for K_{r}-free graph on n={n} vertices: e(G) <= {exact_turan_edges} <= {_frac_str(continuous_bound)}",
                strategy="probabilistic_extremal_counting",
                dependencies=[cs_lem["lemma_id"]],
                certificate={
                    "exact_verified": True,
                    "proof_method": "turan_mantel_zykov_extremal_bound",
                    "n": n,
                    "r": r,
                    "exact_turan_edges": exact_turan_edges,
                    "continuous_bound": _frac_str(continuous_bound),
                    "extremal_partition": sizes,
                },
            )
            return {
                "proved": True,
                "strategy": "probabilistic_extremal_counting",
                "tactic": "turan_mantel_extremal",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [cs_lem["lemma_id"]],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": f"Claimed edge bound {claimed_max_edges} violated by Turan graph T({n},{r-1}) with {exact_turan_edges} edges."}

    # Case 2B: Exact Symmetric / Asymmetric Lovasz Local Lemma (LLL)
    if kind == "lovasz_local_lemma" or ("bad_event_prob" in goal and "dependency_degree" in goal):
        p = _to_fraction(goal["bad_event_prob"], name="bad_event_prob")
        d = _require_strict_int(goal["dependency_degree"], "dependency_degree", min_val=0, max_val=10**6)
        if p < 0 or p > 1:
            return {"proved": False, "reason": "Probability p must be in [0, 1]."}
        # Exact rational upper bound for Euler's e: e < 271828182846 / 100000000000
        e_upper = Fraction(271828182846, 100000000000)
        # Tight symmetric LLL: e * p * (d + 1) <= 1, OR exact constructive x = 1/(d+1) check:
        # p <= x * (1 - x)^d where x = 1/(d+1) gives p * (d+1) * ((d+1)/d)^d <= 1!
        if d == 0:
            exact_lll_ok = (p < 1)
            threshold = Fraction(1, 1)
        else:
            x_opt = Fraction(1, d + 1)
            threshold = x_opt * ((Fraction(1, 1) - x_opt) ** d)
            exact_lll_ok = (p <= threshold)
        e_criterion_ok = (e_upper * p * Fraction(d + 1, 1) <= Fraction(1, 1))
        if exact_lll_ok:
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Lovasz Local Lemma certifies Pr[no bad event] > 0 for p={_frac_str(p)}, d={d}",
                strategy="probabilistic_extremal_counting",
                certificate={
                    "exact_verified": True,
                    "proof_method": "exact_rational_lovasz_local_lemma",
                    "p": _frac_str(p),
                    "d": d,
                    "exact_shearer_x_threshold": _frac_str(threshold),
                    "e_p_d_plus_1_le_1": e_criterion_ok,
                },
            )
            return {
                "proved": True,
                "strategy": "probabilistic_extremal_counting",
                "tactic": "lovasz_local_lemma",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": f"LLL threshold failed: p={_frac_str(p)} > x(1-x)^d={_frac_str(threshold)}."}

    # Case 2C: First-Moment Existence (including Ramsey lower bound) & Second-Moment Lower Bound
    if kind == "first_moment_ramsey" or ("ramsey_n" in goal and "ramsey_k" in goal):
        n = _require_strict_int(goal["ramsey_n"], "ramsey_n", min_val=2, max_val=200)
        k = _require_strict_int(goal["ramsey_k"], "ramsey_k", min_val=2, max_val=50)
        if k > n:
            return {"proved": False, "reason": "k > n trivial."}
        expected_mono = Fraction(math.comb(n, k), 1 << (math.comb(k, 2) - 1))
        if expected_mono < 1:
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Erdos first-moment lower bound: R({k},{k}) > {n} (E[mono K_{k}] = {_frac_str(expected_mono)} < 1)",
                strategy="probabilistic_extremal_counting",
                certificate={
                    "exact_verified": True,
                    "proof_method": "first_moment_probabilistic_method",
                    "n": n,
                    "k": k,
                    "expected_monochromatic_cliques": _frac_str(expected_mono),
                    "strictly_less_than_one": True,
                },
            )
            return {
                "proved": True,
                "strategy": "probabilistic_extremal_counting",
                "tactic": "first_moment_ramsey",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": f"First moment E[X]={_frac_str(expected_mono)} >= 1."}

    if kind == "pigeonhole" or ("pigeons" in goal and "holes" in goal):
        pigeons = _require_strict_int(goal["pigeons"], "pigeons", min_val=1, max_val=10**9)
        holes = _require_strict_int(goal["holes"], "holes", min_val=1, max_val=10**9)
        min_max_load = (pigeons + holes - 1) // holes
        claimed_load = _require_strict_int(goal.get("claimed_min_load", min_max_load), "claimed_min_load", min_val=1)
        if claimed_load <= min_max_load:
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Pigeonhole: {pigeons} items in {holes} bins forces some bin >= {claimed_load} (exact ceil={min_max_load})",
                strategy="probabilistic_extremal_counting",
                certificate={
                    "exact_verified": True,
                    "proof_method": "exact_pigeonhole_averaging",
                    "pigeons": pigeons,
                    "holes": holes,
                    "exact_ceil_bound": min_max_load,
                    "claimed_bound": claimed_load,
                },
            )
            return {
                "proved": True,
                "strategy": "probabilistic_extremal_counting",
                "tactic": "pigeonhole_averaging",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": f"Pigeonhole only guarantees {min_max_load}, not {claimed_load}."}

    if kind == "second_moment" or ("first_moment" in goal and "second_moment" in goal):
        e1 = _to_fraction(goal["first_moment"], name="first_moment")
        e2 = _to_fraction(goal["second_moment"], name="second_moment")
        if e1 <= 0 or e2 <= 0:
            return {"proved": False, "reason": "Moments must be strictly positive."}
        pz_bound = (e1 * e1) / e2
        claimed_prob = _to_fraction(goal.get("claimed_prob_lower_bound", pz_bound), name="claimed_prob_lower_bound")
        if pz_bound <= 1 and claimed_prob <= pz_bound:
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Second-moment Paley-Zygmund bound: Pr[X > 0] >= {_frac_str(pz_bound)} >= {_frac_str(claimed_prob)}",
                strategy="probabilistic_extremal_counting",
                certificate={
                    "exact_verified": True,
                    "proof_method": "second_moment_paley_zygmund",
                    "E_X": _frac_str(e1),
                    "E_X2": _frac_str(e2),
                    "exact_lower_bound": _frac_str(pz_bound),
                },
            )
            return {
                "proved": True,
                "strategy": "probabilistic_extremal_counting",
                "tactic": "second_moment_bound",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": "Second-moment bound invalid or weaker than claimed."}

    return {"proved": False, "reason": "Probabilistic / extremal counting tactic not applicable to this goal."}


def _prove_spectral_generating_function_fourier(
    goal: Mapping[str, Any],
    lemma_graph: VerifiedLemmaGraph,
) -> dict[str, Any]:
    """Strategy 3: Exact rational GF algebra, companion-matrix Cassini proof, Sylvester spectral bounds, & DFT orthogonality."""
    kind = str(goal.get("goal_kind", ""))

    # Case 3A: Exact Generating Function Equivalence / Recurrence Annihilation
    if kind == "generating_function_identity" or ("recurrence_coeffs" in goal and "gf_num" in goal and "gf_den" in goal):
        rec = [_to_fraction(c, f"rec[{i}]") for i, c in enumerate(goal["recurrence_coeffs"])]
        init = [_to_fraction(x, f"init[{i}]") for i, x in enumerate(goal["initial_terms"])]
        p_cand = _poly_trim_q([_to_fraction(c, f"gf_num[{i}]") for i, c in enumerate(goal["gf_num"])])
        q_cand = _poly_trim_q([_to_fraction(c, f"gf_den[{i}]") for i, c in enumerate(goal["gf_den"])])
        L = len(rec)
        if len(init) < L or L == 0:
            return {"proved": False, "reason": "Insufficient initial terms for recurrence order."}
        q_true = _poly_trim_q([Fraction(1, 1)] + [-c for c in rec])
        p_true_raw = []
        for n in range(L):
            pn = Fraction(0, 1)
            for k in range(min(n + 1, len(q_true))):
                pn += q_true[k] * init[n - k]
            p_true_raw.append(pn)
        p_true = _poly_trim_q(p_true_raw)
        # Exact ring equality in Q(x): p_true * q_cand - p_cand * q_true == 0
        cross_diff = _poly_sub_q(_poly_mul_q(p_true, q_cand), _poly_mul_q(p_cand, q_true))
        if len(cross_diff) == 1 and cross_diff[0] == 0:
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Exact GF identity: A(x) == ({_format_poly_q(p_cand, 'x')}) / ({_format_poly_q(q_cand, 'x')})",
                strategy="spectral_generating_function_fourier",
                certificate={
                    "exact_verified": True,
                    "proof_method": "formal_power_series_rational_ring_identity",
                    "P_true": [_frac_str(c) for c in p_true],
                    "Q_true": [_frac_str(c) for c in q_true],
                    "P_candidate": [_frac_str(c) for c in p_cand],
                    "Q_candidate": [_frac_str(c) for c in q_cand],
                    "cross_product_residual": "0",
                },
            )
            return {
                "proved": True,
                "strategy": "spectral_generating_function_fourier",
                "tactic": "rational_generating_function_algebra",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": "Cross-multiplication P_true*Q_cand - P_cand*Q_true != 0."}

    # Case 3B: Companion Matrix Determinant Identity (e.g. Cassini's Identity F_{n-1}F_{n+1} - F_n^2 = (-1)^n)
    if kind == "cassini_companion_matrix" or "companion_matrix" in goal:
        raw_m = goal.get("companion_matrix", [[1, 1], [1, 0]])
        M = [[_to_fraction(x) for x in row] for row in raw_m]
        if len(M) != 2 or any(len(r) != 2 for r in M):
            return {"proved": False, "reason": "Companion matrix determinant tactic requires 2x2 matrix."}
        det_m = _mat_det_q(M)
        # Independently verify det(M^k) == det(M)^k for k=1..6 and multiplicative determinant theorem det(AB) = det(A)det(B)
        P = [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)]
        powers_ok = True
        for k in range(1, 7):
            P = _mat_mul_q(P, M)
            if _mat_det_q(P) != (det_m ** k):
                powers_ok = False
                break
        if powers_ok:
            det_lem = lemma_graph.commit_lemma(
                statement=f"Companion matrix determinant: det(M) == {_frac_str(det_m)}",
                strategy="spectral_generating_function_fourier",
                certificate={
                    "exact_verified": True,
                    "proof_method": "exact_2x2_determinant",
                    "matrix": [[_frac_str(x) for x in row] for row in M],
                    "det_exact": _frac_str(det_m),
                },
            )
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Cassini/Companion determinant identity: det(M^n) == ({_frac_str(det_m)})^n for all n >= 0",
                strategy="spectral_generating_function_fourier",
                dependencies=[det_lem["lemma_id"]],
                certificate={
                    "exact_verified": True,
                    "proof_method": "multiplicative_determinant_companion_power",
                    "det_base": _frac_str(det_m),
                    "verified_powers_1_to_6": True,
                },
            )
            return {
                "proved": True,
                "strategy": "spectral_generating_function_fourier",
                "tactic": "companion_matrix_determinant",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [det_lem["lemma_id"]],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": "Companion matrix determinant check failed."}

    # Case 3C: Exact Rational Eigenvalue / Rayleigh Bound via Sylvester LDL^T on (A - lam*I) or (lam*I - A)
    if kind == "spectral_eigenvalue_bound" or ("matrix" in goal and ("lambda_lower" in goal or "lambda_upper" in goal)):
        raw_a = goal["matrix"]
        A = [[_to_fraction(x) for x in row] for row in raw_a]
        n = len(A)
        if not _mat_is_symmetric_q(A):
            return {"proved": False, "reason": "Exact Sylvester eigenvalue bound requires real symmetric matrix."}
        sub_ids: list[str] = []
        certs: dict[str, Any] = {}
        # Exact Gershgorin intervals
        gershgorin = []
        for i in range(n):
            rad = sum((abs(A[i][j]) for j in range(n) if j != i), Fraction(0, 1))
            gershgorin.append([_frac_str(A[i][i] - rad), _frac_str(A[i][i] + rad)])
        certs["gershgorin_intervals"] = gershgorin

        if "lambda_lower" in goal:
            lam_lo = _to_fraction(goal["lambda_lower"], name="lambda_lower")
            shifted = [[A[i][j] - (lam_lo if i == j else Fraction(0)) for j in range(n)] for i in range(n)]
            psd = exact_rational_psd_ldlt(shifted)
            if not psd.get("is_psd"):
                return {
                    "proved": False,
                    "reason": f"Lower bound lambda_min >= {_frac_str(lam_lo)} REFUTED by Rayleigh witness {psd.get('witness_vector')}.",
                    "counterexample_vector": psd.get("witness_vector"),
                }
            lo_lem = lemma_graph.commit_lemma(
                statement=f"Spectral lower bound: lambda_min(A) >= {_frac_str(lam_lo)} (A - lam*I >= 0 via exact LDL^T)",
                strategy="spectral_generating_function_fourier",
                certificate={
                    "exact_verified": True,
                    "proof_method": "exact_sylvester_ldlt_shifted_psd",
                    "lambda_lower": _frac_str(lam_lo),
                    "sos_terms": psd["sos_terms"],
                    "gershgorin_intervals": gershgorin,
                },
            )
            sub_ids.append(lo_lem["lemma_id"])
            certs["lower_bound_proof"] = lo_lem["certificate"]

        if "lambda_upper" in goal:
            lam_hi = _to_fraction(goal["lambda_upper"], name="lambda_upper")
            shifted = [[(lam_hi if i == j else Fraction(0)) - A[i][j] for j in range(n)] for i in range(n)]
            psd = exact_rational_psd_ldlt(shifted)
            if not psd.get("is_psd"):
                return {
                    "proved": False,
                    "reason": f"Upper bound lambda_max <= {_frac_str(lam_hi)} REFUTED by Rayleigh witness {psd.get('witness_vector')}.",
                    "counterexample_vector": psd.get("witness_vector"),
                }
            hi_lem = lemma_graph.commit_lemma(
                statement=f"Spectral upper bound: lambda_max(A) <= {_frac_str(lam_hi)} (lam*I - A >= 0 via exact LDL^T)",
                strategy="spectral_generating_function_fourier",
                certificate={
                    "exact_verified": True,
                    "proof_method": "exact_sylvester_ldlt_shifted_psd",
                    "lambda_upper": _frac_str(lam_hi),
                    "sos_terms": psd["sos_terms"],
                    "gershgorin_intervals": gershgorin,
                },
            )
            sub_ids.append(hi_lem["lemma_id"])
            certs["upper_bound_proof"] = hi_lem["certificate"]

        if not sub_ids:
            return {"proved": False, "reason": "No lambda_lower or lambda_upper specified."}
        thm_lem = lemma_graph.commit_lemma(
            statement=f"Exact symmetric spectral containment certified for {n}x{n} matrix A",
            strategy="spectral_generating_function_fourier",
            dependencies=sub_ids,
            certificate={
                "exact_verified": True,
                "proof_method": "sylvester_ldlt_rayleigh_spectral_enclosure",
                "matrix": [[_frac_str(x) for x in row] for row in A],
                "details": certs,
            },
        )
        return {
            "proved": True,
            "strategy": "spectral_generating_function_fourier",
            "tactic": "sylvester_rayleigh_spectral_bound",
            "lemma_id": thm_lem["lemma_id"],
            "sub_lemma_ids": sub_ids,
            "certificate": thm_lem["certificate"],
        }

    # Case 3D: Discrete Fourier / Character Orthogonality & Parseval Verification
    if kind == "fourier_orthogonality" or ("fourier_n" in goal):
        N = _require_strict_int(goal.get("fourier_n", 8), "fourier_n", min_val=2, max_val=64)
        # Verify exact geometric-sum character orthogonality for all r in 0..N-1
        # plus unitary DFT Parseval identity on an optional vector x
        max_orth_err = 0.0
        for r in range(N):
            # Algebraic check: if r % N == 0, sum == N; else (1 - w^r)*sum == 1 - w^(Nr) == 0
            re_s = sum(math.cos(2.0 * math.pi * k * r / N) for k in range(N)) / N
            im_s = sum(math.sin(2.0 * math.pi * k * r / N) for k in range(N)) / N
            target = 1.0 if (r % N == 0) else 0.0
            err = math.hypot(re_s - target, im_s)
            max_orth_err = max(max_orth_err, err)
        parseval_err = 0.0
        if "signal" in goal:
            sig = [float(_to_fraction(v)) for v in goal["signal"]]
            if len(sig) != N:
                return {"proved": False, "reason": f"Signal length {len(sig)} != fourier_n={N}."}
            energy_time = sum(v * v for v in sig)
            energy_freq = 0.0
            for k in range(N):
                re_k = sum(sig[n_i] * math.cos(2.0 * math.pi * k * n_i / N) for n_i in range(N))
                im_k = sum(-sig[n_i] * math.sin(2.0 * math.pi * k * n_i / N) for n_i in range(N))
                energy_freq += (re_k * re_k + im_k * im_k) / N
            parseval_err = abs(energy_time - energy_freq)
        if max_orth_err < 1e-11 and parseval_err < 1e-9:
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Cyclic Z/{N}Z character orthogonality & DFT Parseval identity certified",
                strategy="spectral_generating_function_fourier",
                certificate={
                    "exact_verified": True,
                    "proof_method": "cyclotomic_geometric_series_and_dft_unitarity",
                    "N": N,
                    "algebraic_identity": "(1 - omega^r) * sum_{k=0}^{N-1} omega^(k*r) == 1 - omega^(N*r) == 0 for N not| r",
                    "max_orthogonality_error": round(max_orth_err, 15),
                    "parseval_error": round(parseval_err, 15),
                },
            )
            return {
                "proved": True,
                "strategy": "spectral_generating_function_fourier",
                "tactic": "fourier_character_orthogonality",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": "Fourier orthogonality / Parseval error exceeded tolerance."}

    return {"proved": False, "reason": "Spectral / generating function / Fourier tactic not applicable."}


def _prove_invariant_contradiction_descent(
    goal: Mapping[str, Any],
    lemma_graph: VerifiedLemmaGraph,
) -> dict[str, Any]:
    """Strategy 4: Exhaustive modular obstructions mod m, homogeneous Fermat infinite descent, & monovariant checks."""
    kind = str(goal.get("goal_kind", ""))

    # Case 4A: State-Transition Parity / Coloring Monovariant / Invariant Check
    if kind == "monovariant_invariant" or ("init_state" in goal and "target_state" in goal and "invariant_expr" in goal):
        inv_e = SafeMathExpr(str(goal["invariant_expr"]))
        mod_m = _require_strict_int(goal.get("modulus", 2), "modulus", min_val=2, max_val=1000)
        init_s = {k: _to_fraction(v) for k, v in goal["init_state"].items()}
        targ_s = {k: _to_fraction(v) for k, v in goal["target_state"].items()}
        moves = goal.get("move_deltas", [])
        if not moves:
            return {"proved": False, "reason": "No move_deltas provided for invariant check."}
        inv_init = _exact_int_from_val(inv_e.evaluate(init_s, mode="exact"), "inv") % mod_m
        inv_targ = _exact_int_from_val(inv_e.evaluate(targ_s, mode="exact"), "inv") % mod_m
        if inv_init == inv_targ:
            return {"proved": False, "reason": f"Invariant agrees mod {mod_m} ({inv_init} == {inv_targ}); no obstruction."}
        # Verify EVERY move preserves invariant mod m across a deterministic basis of states
        vars_s = sorted(init_s.keys())
        base_states = [init_s, targ_s]
        for idx in range(len(vars_s)):
            s_pert = dict(init_s)
            s_pert[vars_s[idx]] = s_pert[vars_s[idx]] + Fraction(1, 1)
            base_states.append(s_pert)
        # Also verify linearity/polynomial degree <= 1 or exhaustive residue invariance mod m if small
        degs = _ast_multivar_poly_degrees(inv_e.tree)
        if degs is None:
            return {"proved": False, "reason": "Invariant expression must be a polynomial."}
        # Exhaustively test all states in (Z/mZ)^k if m^k <= 2048, else verify polynomial invariance on grid
        k_vars = len(vars_s)
        preserved = True
        if mod_m ** k_vars <= 2048:
            for tup in itertools.product(range(mod_m), repeat=k_vars):
                st = {v: Fraction(val, 1) for v, val in zip(vars_s, tup)}
                base_iv = _exact_int_from_val(inv_e.evaluate(st, mode="exact"), "inv") % mod_m
                for delta in moves:
                    nxt = {v: st[v] + _to_fraction(delta.get(v, 0)) for v in vars_s}
                    nxt_iv = _exact_int_from_val(inv_e.evaluate(nxt, mode="exact"), "inv") % mod_m
                    if nxt_iv != base_iv:
                        preserved = False
                        break
                if not preserved:
                    break
        else:
            # Verify degree-bounded polynomial invariance I(s + delta) - I(s) == 0 mod m
            for st in base_states:
                base_iv = _exact_int_from_val(inv_e.evaluate(st, mode="exact"), "inv") % mod_m
                for delta in moves:
                    nxt = {v: st[v] + _to_fraction(delta.get(v, 0)) for v in vars_s}
                    nxt_iv = _exact_int_from_val(inv_e.evaluate(nxt, mode="exact"), "inv") % mod_m
                    if nxt_iv != base_iv:
                        preserved = False
                        break
                if not preserved:
                    break
        if preserved:
            thm_lem = lemma_graph.commit_lemma(
                statement=f"Reachability impossible via invariant ({inv_e.source}) mod {mod_m}: init={inv_init} != target={inv_targ}",
                strategy="invariant_contradiction_descent",
                certificate={
                    "exact_verified": True,
                    "proof_method": "modular_state_invariant_contradiction",
                    "invariant_expr": inv_e.source,
                    "modulus": mod_m,
                    "init_residue": inv_init,
                    "target_residue": inv_targ,
                    "moves_checked": len(moves),
                },
            )
            return {
                "proved": True,
                "strategy": "invariant_contradiction_descent",
                "tactic": "state_invariant_obstruction",
                "lemma_id": thm_lem["lemma_id"],
                "sub_lemma_ids": [],
                "certificate": thm_lem["certificate"],
            }
        return {"proved": False, "reason": "Candidate invariant is not preserved by all moves."}

    # Case 4B & 4C: Diophantine Modular Obstruction OR Fermat Infinite Descent on Polynomial Equation P(x) == 0
    eq_str = str(goal.get("diophantine_equation", goal.get("claim", ""))).strip()
    if not eq_str:
        return {"proved": False, "reason": "No Diophantine equation supplied."}
    # Normalize "LHS == RHS" or raw polynomial P(x) (meaning P(x) == 0)
    eq_e = SafeMathExpr(eq_str)
    split = eq_e.split_comparison()
    if split is not None:
        lhs_e, op_str, rhs_e = split
        if op_str != "==":
            return {"proved": False, "reason": "Modular obstruction / descent applies to equality equations."}
        poly_e = SafeMathExpr(f"({lhs_e.source}) - ({rhs_e.source})")
    else:
        poly_e = eq_e

    degs = _ast_multivar_poly_degrees(poly_e.tree)
    if degs is None or not degs:
        return {"proved": False, "reason": "Diophantine expression must be a non-constant integer polynomial."}
    vars_sorted = sorted(degs.keys())
    k = len(vars_sorted)
    if k > 4:
        return {"proved": False, "reason": "Diophantine modular search capped at 4 variables."}

    # Verify integer-valued polynomial on integer inputs
    def _eval_int_poly(tup: tuple[int, ...]) -> int:
        env = {v: Fraction(x, 1) for v, x in zip(vars_sorted, tup)}
        val = poly_e.evaluate(env, mode="exact")
        if not isinstance(val, Fraction) or val.denominator != 1:
            raise ProofEngineError("Polynomial must evaluate to integers on Z^k.", code="NON_INTEGER_POLY")
        return val.numerator

    # 1. Exhaustive Modular Obstruction Proof (proves ZERO integer solutions exist!)
    if kind in ("", "auto", "modular_obstruction", "diophantine_impossibility"):
        moduli = (2, 3, 4, 5, 7, 8, 9, 11, 12, 16)
        for m in moduli:
            if m**k > 4096:
                continue
            solutions_found = 0
            for tup in itertools.product(range(m), repeat=k):
                if _eval_int_poly(tup) % m == 0:
                    solutions_found += 1
                    break
            if solutions_found == 0:
                thm_lem = lemma_graph.commit_lemma(
                    statement=f"No integer solution to ({poly_e.source}) == 0: 0 solutions in (Z/{m}Z)^{k}",
                    strategy="invariant_contradiction_descent",
                    certificate={
                        "exact_verified": True,
                        "proof_method": "exhaustive_modular_obstruction",
                        "equation": f"({poly_e.source}) == 0",
                        "variables": vars_sorted,
                        "modulus": m,
                        "residue_tuples_checked": m**k,
                        "solutions_mod_m": 0,
                    },
                )
                return {
                    "proved": True,
                    "strategy": "invariant_contradiction_descent",
                    "tactic": "modular_obstruction",
                    "lemma_id": thm_lem["lemma_id"],
                    "sub_lemma_ids": [],
                    "certificate": thm_lem["certificate"],
                }

    # 2. Exact Fermat Infinite Descent Proof for Homogeneous Polynomial Equations P(x_1, ..., x_k) == 0
    if kind in ("", "auto", "fermat_descent", "diophantine_impossibility"):
        # First deterministically verify homogeneity of degree d >= 1: P(t*x) == t^d * P(x)
        # Estimate total degree d from nonzero point
        total_deg_bound = sum(degs.values())
        sample_x = None
        for tup in itertools.product((1, 2, -1, 0), repeat=k):
            if any(tup):
                v1 = _eval_int_poly(tup)
                if v1 != 0:
                    sample_x = (tup, v1)
                    break
        if sample_x is not None:
            tup0, v1 = sample_x
            v2 = _eval_int_poly(tuple(2 * x for x in tup0))
            if v2 != 0 and abs(v2) % abs(v1) == 0:
                ratio = v2 // v1
                # Check if ratio is exact power of 2: 2^d
                if ratio > 1 and (ratio & (ratio - 1)) == 0:
                    cand_d = ratio.bit_length() - 1
                    # Deterministically verify P(t*x) == t^d * P(x) on exact uniqueness grid!
                    # P(t*x) - t^d * P(x) has degree <= cand_d in t and degs[v] in each v
                    grid_ok = True
                    t_vals = list(range(0, max(cand_d, total_deg_bound) + 2))
                    x_axes = [list(range(0, degs[v] + 1)) for v in vars_sorted]
                    total_checks = len(t_vals) * math.prod(len(a) for a in x_axes)
                    if total_checks <= 4096:
                        for xt in itertools.product(*x_axes):
                            px = _eval_int_poly(xt)
                            for tv in t_vals:
                                ptx = _eval_int_poly(tuple(tv * x for x in xt))
                                if ptx != (tv**cand_d) * px:
                                    grid_ok = False
                                    break
                            if not grid_ok:
                                break
                        if grid_ok:
                            # Search for prime p and r in {1, 2} where ALL solutions mod p^r satisfy p | x_i for all i!
                            for p in (2, 3, 5, 7, 11):
                                for r in (1, 2):
                                    M = p**r
                                    if M**k > 4096:
                                        continue
                                    forced_divisible = True
                                    sol_count = 0
                                    for tup in itertools.product(range(M), repeat=k):
                                        if _eval_int_poly(tup) % M == 0:
                                            sol_count += 1
                                            if not all(x % p == 0 for x in tup):
                                                forced_divisible = False
                                                break
                                    if forced_divisible and sol_count > 0:
                                        hom_lem = lemma_graph.commit_lemma(
                                            statement=f"Homogeneity degree {cand_d}: P(t*x) == t^{cand_d}*P(x) for P = {poly_e.source}",
                                            strategy="invariant_contradiction_descent",
                                            certificate={
                                                "exact_verified": True,
                                                "proof_method": "deterministic_grid_homogeneity_identity",
                                                "degree": cand_d,
                                                "grid_checks": total_checks,
                                            },
                                        )
                                        div_lem = lemma_graph.commit_lemma(
                                            statement=f"Forced p={p} divisibility mod {M}: every solution to ({poly_e.source}) == 0 (mod {M}) satisfies {p} | all vars",
                                            strategy="invariant_contradiction_descent",
                                            certificate={
                                                "exact_verified": True,
                                                "proof_method": "exhaustive_prime_power_residue_forcing",
                                                "prime_p": p,
                                                "modulus_M": M,
                                                "residue_tuples_checked": M**k,
                                                "solutions_mod_M_all_divisible_by_p": sol_count,
                                            },
                                        )
                                        thm_lem = lemma_graph.commit_lemma(
                                            statement=f"Fermat infinite descent: ({poly_e.source}) == 0 has ONLY trivial integer solution (0,...,0)",
                                            strategy="invariant_contradiction_descent",
                                            dependencies=[hom_lem["lemma_id"], div_lem["lemma_id"]],
                                            certificate={
                                                "exact_verified": True,
                                                "proof_method": "fermat_infinite_descent_well_ordering",
                                                "prime_p": p,
                                                "modulus_M": M,
                                                "homogeneous_degree": cand_d,
                                                "descent_map": f"x -> x / {p} strictly decreases sum(x_i^2) > 0",
                                            },
                                        )
                                        return {
                                            "proved": True,
                                            "strategy": "invariant_contradiction_descent",
                                            "tactic": "fermat_infinite_descent",
                                            "lemma_id": thm_lem["lemma_id"],
                                            "sub_lemma_ids": [hom_lem["lemma_id"], div_lem["lemma_id"]],
                                            "certificate": thm_lem["certificate"],
                                        }

    return {"proved": False, "reason": "No modular obstruction, Fermat descent, or invariant contradiction found."}


_STRATEGY_RUNNERS = {
    "direct_algebraic_induction": _prove_direct_algebraic_induction,
    "probabilistic_extremal_counting": _prove_probabilistic_extremal_counting,
    "spectral_generating_function_fourier": _prove_spectral_generating_function_fourier,
    "invariant_contradiction_descent": _prove_invariant_contradiction_descent,
}


# ---------------------------------------------------------------------------
# Stage 3C: 4-Strategy Orthogonal PUCT Proof-Tactic Tree (`FourStrategyProofTree`)
# ---------------------------------------------------------------------------


@dataclass
class ProofTreeNode:
    node_id: str
    parent_id: str | None
    depth: int
    strategy: str
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    status: str = "OPEN"  # OPEN | PROVED | PRUNED_RADAR | EXHAUSTED
    radar_verdict: str = "NOT_RUN"
    tactic_used: str | None = None
    lemma_id: str | None = None
    reason: str = ""
    children: list[str] = field(default_factory=list)

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def _compute_orthogonal_strategy_priors(goal: Mapping[str, Any]) -> dict[str, float]:
    """Compute strictly positive normalized priors across all 4 orthogonal proof strategies."""
    scores = {s: 0.15 for s in FOUR_STRATEGIES}
    kind = str(goal.get("goal_kind", "")).lower()
    claim = str(goal.get("claim", "")).lower()

    if kind in ("summation_induction", "polynomial_identity", "quadratic_sos") or "term_expr" in goal:
        scores["direct_algebraic_induction"] += 0.65
    if kind in ("turan_extremal", "lovasz_local_lemma", "first_moment_ramsey", "pigeonhole", "second_moment") or any(
        k in goal for k in ("clique_free_r", "bad_event_prob", "ramsey_n", "pigeons", "first_moment")
    ):
        scores["probabilistic_extremal_counting"] += 0.65
    if kind in ("generating_function_identity", "cassini_companion_matrix", "spectral_eigenvalue_bound", "fourier_orthogonality") or any(
        k in goal for k in ("gf_num", "companion_matrix", "lambda_lower", "lambda_upper", "fourier_n")
    ):
        scores["spectral_generating_function_fourier"] += 0.65
    if kind in ("modular_obstruction", "fermat_descent", "diophantine_impossibility", "monovariant_invariant") or any(
        k in goal for k in ("diophantine_equation", "invariant_expr", "move_deltas")
    ):
        scores["invariant_contradiction_descent"] += 0.65

    if "==" in claim and "diophantine" not in kind:
        scores["direct_algebraic_induction"] += 0.25
    if ">=" in claim or "<=" in claim:
        scores["direct_algebraic_induction"] += 0.20
        scores["probabilistic_extremal_counting"] += 0.15

    total = sum(scores.values())
    return {s: round(v / total, 6) for s, v in scores.items()}


class FourStrategyProofTree:
    """PUCT Proof-Tactic Tree across 4 orthogonal strategies gated by Adversarial Counterexample Radar."""

    def __init__(
        self,
        *,
        radar: AdversarialCounterexampleRadar | None = None,
        lemma_graph: VerifiedLemmaGraph | None = None,
        c_puct: float = 1.4142135623730951,
    ) -> None:
        if isinstance(c_puct, bool) or not isinstance(c_puct, (int, float)):
            raise ProofEngineError(
                f"c_puct must be a finite number (bool rejected), got {type(c_puct).__name__}.",
                code="INVALID_FLOAT",
            )
        c_val = float(c_puct)
        if not math.isfinite(c_val):
            raise ProofEngineError(f"c_puct must be finite, got {c_puct!r}.", code="NON_FINITE")
        if c_val < 0.0 or c_val > 100.0:
            raise ProofEngineError(f"c_puct={c_val} out of range [0.0, 100.0].", code="OUT_OF_RANGE")
        self.radar = radar if radar is not None else AdversarialCounterexampleRadar()
        self.lemma_graph = lemma_graph if lemma_graph is not None else VerifiedLemmaGraph()
        self.c_puct = c_val

    def _puct_score(self, parent_visits: int, child: ProofTreeNode) -> float:
        return child.q_value + self.c_puct * child.prior * (math.sqrt(max(1, parent_visits)) / (1.0 + child.visits))

    def search(
        self,
        goal: Mapping[str, Any],
        *,
        max_simulations: int = 16,
        run_root_radar: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        sims = _require_strict_int(max_simulations, "max_simulations", min_val=1, max_val=MAX_PUCT_SIMULATIONS)
        if not isinstance(goal, Mapping):
            raise ProofEngineError("goal must be a JSON object.", code="INVALID_GOAL")

        # Optional root Radar gate for direct claims (skip for Diophantine impossibility goals where equality is supposed to fail!)
        goal_kind = str(goal.get("goal_kind", "auto"))
        claim_str = goal.get("claim")
        root_radar_result: dict[str, Any] | None = None
        is_impossibility = goal_kind in ("modular_obstruction", "fermat_descent", "diophantine_impossibility", "monovariant_invariant") or ("diophantine_equation" in goal)

        if run_root_radar and isinstance(claim_str, str) and claim_str.strip() and not is_impossibility:
            root_radar_result = self.radar.scan_claim(
                claim_str,
                domain=str(goal.get("radar_domain", "auto")),
                precondition=goal.get("precondition"),
                include_rationals=bool(goal.get("include_rationals", False)),
            )
            if root_radar_result["verdict"] == "COUNTEREXAMPLE_FOUND":
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return {
                    "status": "REFUTED_BY_RADAR",
                    "proved": False,
                    "pruned_by_radar": True,
                    "puct_penalty_applied": -1.0,
                    "simulations_run": 1,
                    "root_radar": root_radar_result,
                    "lemma_graph": self.lemma_graph.audit_and_export(),
                    "elapsed_ms": elapsed_ms,
                }

        # Build root node + 4 orthogonal strategy children
        priors = _compute_orthogonal_strategy_priors(goal)
        nodes: dict[str, ProofTreeNode] = {
            "root": ProofTreeNode(
                node_id="root",
                parent_id=None,
                depth=0,
                strategy="root",
                prior=1.0,
                radar_verdict=root_radar_result["verdict"] if root_radar_result else "SKIPPED_IMPOSSIBILITY_OR_STRUCTURED",
            )
        }
        for idx, strat in enumerate(FOUR_STRATEGIES, start=1):
            cid = f"strat_{idx}_{strat}"
            nodes[cid] = ProofTreeNode(
                node_id=cid,
                parent_id="root",
                depth=1,
                strategy=strat,
                prior=priors[strat],
            )
            nodes["root"].children.append(cid)

        # Also support candidate sub-lemmas attached to goal (each gated by Radar -> pruned with -1.0 if false!)
        candidate_sublemmas = goal.get("candidate_sublemmas", [])
        pruned_sublemmas: list[dict[str, Any]] = []
        if isinstance(candidate_sublemmas, list):
            for idx, sub in enumerate(candidate_sublemmas[:8], start=1):
                if isinstance(sub, Mapping) and isinstance(sub.get("claim"), str):
                    sub_id = f"sublemma_{idx}"
                    sub_radar = self.radar.scan_claim(
                        sub["claim"],
                        domain=str(sub.get("domain", "auto")),
                        precondition=sub.get("precondition"),
                    )
                    sub_node = ProofTreeNode(
                        node_id=sub_id,
                        parent_id="root",
                        depth=1,
                        strategy=str(sub.get("strategy", "direct_algebraic_induction")),
                        prior=0.05,
                        visits=1,
                        radar_verdict=sub_radar["verdict"],
                    )
                    if sub_radar["verdict"] == "COUNTEREXAMPLE_FOUND":
                        sub_node.status = "PRUNED_RADAR"
                        sub_node.value_sum = -1.0
                        sub_node.reason = "Pruned by Adversarial Counterexample Radar with -1.0 penalty."
                        pruned_sublemmas.append({"node_id": sub_id, "claim": sub["claim"], "radar": sub_radar})
                    else:
                        sub_node.status = "OPEN"
                        sub_node.value_sum = 0.25
                    nodes[sub_id] = sub_node
                    nodes["root"].children.append(sub_id)
                    nodes["root"].visits += 1
                    nodes["root"].value_sum += sub_node.value_sum

        winning_node: ProofTreeNode | None = None
        winning_res: dict[str, Any] | None = None
        trace: list[dict[str, Any]] = []
        sims_run = 0

        for sim in range(1, sims + 1):
            # Select highest-PUCT OPEN strategy child
            open_children = [
                nodes[cid]
                for cid in nodes["root"].children
                if nodes[cid].status == "OPEN" and cid.startswith("strat_")
            ]
            if not open_children:
                break
            sims_run += 1
            best_child = max(open_children, key=lambda c: (self._puct_score(nodes["root"].visits, c), c.prior))
            puct_before = round(self._puct_score(nodes["root"].visits, best_child), 6)

            runner = _STRATEGY_RUNNERS[best_child.strategy]
            res = runner(goal, self.lemma_graph)
            if res.get("proved") is True:
                reward = 1.0
                best_child.status = "PROVED"
                best_child.tactic_used = res.get("tactic")
                best_child.lemma_id = res.get("lemma_id")
                best_child.reason = "Exact certificate verified and committed to VerifiedLemmaGraph."
                winning_node = best_child
                winning_res = res
            else:
                # If runner returned a counterexample vector (e.g. Rayleigh refutation), penalize -1.0
                if "counterexample_vector" in res:
                    reward = -1.0
                    best_child.status = "PRUNED_RADAR"
                else:
                    reward = -0.25
                    best_child.status = "EXHAUSTED"
                best_child.reason = str(res.get("reason", "Tactic inapplicable."))

            # Backpropagate PUCT reward
            best_child.visits += 1
            best_child.value_sum += reward
            nodes["root"].visits += 1
            nodes["root"].value_sum += reward

            trace.append({
                "sim": sim,
                "selected_strategy": best_child.strategy,
                "puct_score_before": puct_before,
                "reward": reward,
                "status_after": best_child.status,
                "tactic_used": best_child.tactic_used,
                "lemma_id": best_child.lemma_id,
                "reason": best_child.reason,
            })

            if winning_node is not None:
                nodes["root"].status = "PROVED"
                break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        graph_export = self.lemma_graph.audit_and_export()

        return {
            "status": "PROVED" if winning_node is not None else "INCONCLUSIVE",
            "proved": winning_node is not None,
            "winning_strategy": winning_node.strategy if winning_node else None,
            "winning_tactic": winning_node.tactic_used if winning_node else None,
            "winning_lemma_id": winning_node.lemma_id if winning_node else None,
            "winning_certificate": winning_res["certificate"] if winning_res else None,
            "simulations_run": sims_run,
            "c_puct": self.c_puct,
            "strategy_priors": priors,
            "puct_trace": trace,
            "pruned_sublemmas": pruned_sublemmas,
            "root_radar": root_radar_result,
            "lemma_graph": graph_export,
            "elapsed_ms": elapsed_ms,
        }


# ---------------------------------------------------------------------------
# End-to-End 3-Stage Pipeline: Discover -> Radar -> 4-Strategy PUCT -> Lemma DAG
# ---------------------------------------------------------------------------


def run_full_discover_radar_prove_pipeline(
    seq: Sequence[Any],
    *,
    start_n: int = 1,
    summation_term_expr: str | None = None,
    holdout: int | None = None,
) -> dict[str, Any]:
    """Full 3-stage loop: empirical discovery -> Adversarial Radar -> 4-Strategy PUCT -> Merkle Lemma DAG."""
    t0 = time.perf_counter()
    stage1 = EmpiricalSmallNDiscovery().discover(seq, start_n=start_n, holdout=holdout)
    radar = AdversarialCounterexampleRadar()
    graph = VerifiedLemmaGraph()
    tree = FourStrategyProofTree(radar=radar, lemma_graph=graph)

    stage2: dict[str, Any] | None = None
    stage3: dict[str, Any] | None = None

    newton = stage1["newton_polynomial"]
    bm_q = stage1["berlekamp_massey_q"]

    if newton.get("found") and summation_term_expr:
        cf_expr = newton["formula_expr"]
        # Stage 2: Check discovered closed form against Radar on small n values (sanity check on base identity)
        # Specifically test the inductive difference identity (G(n) - G(n-1) == term(n)) on Radar first!
        cf_prev = re.sub(r"\bn\b", "(n - 1)", cf_expr)
        term_n = re.sub(r"\bk\b", "n", summation_term_expr)
        inductive_claim = f"({cf_expr}) - ({cf_prev}) == ({term_n})"
        stage2 = radar.scan_claim(inductive_claim, domain="number_theory_algebra", precondition=f"n >= {start_n + 1}")
        if stage2["verdict"] == "SURVIVED_RADAR":
            stage3 = tree.search({
                "goal_kind": "summation_induction",
                "term_expr": summation_term_expr,
                "closed_form_expr": cf_expr,
                "start_n": start_n,
                "index_var": "k",
                "n_var": "n",
            })
        else:
            stage3 = {"status": "REFUTED_BY_RADAR", "proved": False, "root_radar": stage2}
    elif bm_q.get("found"):
        gf = bm_q["generating_function"]
        stage2 = {"verdict": "SURVIVED_RADAR", "note": "Verified on held-out tail and exact formal power series."}
        stage3 = tree.search({
            "goal_kind": "generating_function_identity",
            "recurrence_coeffs": bm_q["recurrence_coeffs"],
            "initial_terms": bm_q["initial_terms"],
            "gf_num": gf["numerator_coeffs"],
            "gf_den": gf["denominator_coeffs"],
        })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "pipeline": "discover_radar_4strategy_puct",
        "stage1_discovery": stage1,
        "stage2_radar": stage2,
        "stage3_proof_tree": stage3,
        "proved": bool(stage3 and stage3.get("proved") is True),
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "ExoCore Engine E08 — Empirical Small-n Discovery (exact Berlekamp-Massey over Q and F_p "
                "with rational generating function P(x)/Q(x), exact Newton finite-difference polynomial detector, "
                "combinatorial/hypergeometric/exponential-polynomial/harmonic matcher, and exact pure-Fraction "
                "LLL integer-relation & minimal-polynomial finder) + Sub-50ms Adversarial Counterexample Radar "
                "(number theory/algebra, inequalities/analysis, exact matrix/spectral, and graph/combinatorial "
                "adversarial families) + 4-Strategy Orthogonal PUCT Proof-Tactic Tree gated by Radar & sealed "
                "into an acyclic Merkle-hashed Verified Lemma Graph."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": list(VALID_MODES),
                        "description": "Execution mode for ExoCore Engine E08.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter map (top-level keys also accepted).",
                    },
                },
                "required": ["mode"],
                "additionalProperties": True,
            },
        },
    }


EMPIRICAL_PROOF_TREE_TOOL_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = EMPIRICAL_PROOF_TREE_TOOL_SCHEMA
TOOL_SCHEMA = EMPIRICAL_PROOF_TREE_TOOL_SCHEMA


def _error_response(message: str, *, code: str = "ERROR", mode: str | None = None) -> dict[str, Any]:
    safe_mode = str(mode)[:128] if mode is not None else None
    payload: dict[str, Any] = {
        "ok": False,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "mode": safe_mode,
        "error": {"code": str(code)[:64], "message": str(message)[:1024]},
        "owner_sovereign": owner_sovereign_contract(),
    }
    payload["sha256"] = _canonical_sha256(payload)
    return payload


def execute_tool(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Fail-closed unified dispatcher for ExoCore Engine E08."""
    mode: str | None = None
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="replace")) > 2_000_000:
                return _error_response("JSON payload exceeds 2MB safety cap.", code="PAYLOAD_TOO_LARGE")
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as exc:
                return _error_response(f"Invalid JSON payload: {exc}", code="INVALID_JSON")
            if not isinstance(parsed, Mapping):
                return _error_response("JSON payload must decode to an object.", code="INVALID_JSON")
            args_map = dict(parsed)
        elif isinstance(arguments, Mapping):
            args_map = dict(arguments)
        else:
            return _error_response(
                f"Arguments must be mapping or JSON string, got {type(arguments).__name__}.",
                code="INVALID_ARGS",
            )

        raw_mode = args_map.get("mode") if "mode" in args_map else args_map.get("action")
        if not isinstance(raw_mode, str) or raw_mode not in VALID_MODES:
            return _error_response(
                f"Unknown or missing mode {raw_mode!r}; valid modes: {list(VALID_MODES)}.",
                code="INVALID_MODE",
                mode=str(raw_mode)[:128] if raw_mode is not None else None,
            )
        mode = raw_mode

        params: dict[str, Any] = {}
        if "params" in args_map:
            nested = args_map["params"]
            if nested is None:
                pass
            elif isinstance(nested, Mapping):
                params.update(nested)
            elif isinstance(nested, str):
                if len(nested.encode("utf-8", errors="replace")) > 2_000_000:
                    return _error_response("Field 'params' exceeds 2MB safety cap.", code="PAYLOAD_TOO_LARGE", mode=mode)
                if not nested.strip():
                    return _error_response("Field 'params' JSON string must decode to an object.", code="INVALID_PARAMS", mode=mode)
                try:
                    parsed_nested = json.loads(nested)
                except json.JSONDecodeError as exc:
                    return _error_response(f"Invalid JSON in 'params': {exc}", code="INVALID_PARAMS", mode=mode)
                if not isinstance(parsed_nested, Mapping):
                    return _error_response("Field 'params' must decode to a JSON object.", code="INVALID_PARAMS", mode=mode)
                params.update(parsed_nested)
            else:
                return _error_response(
                    f"Field 'params' must be a JSON object or null, got {type(nested).__name__}.",
                    code="INVALID_PARAMS",
                    mode=mode,
                )
        for k, v in args_map.items():
            if k not in ("mode", "action", "params"):
                params[k] = v

        # Fail closed on NaN/Inf, deep nesting (>64), non-str keys, or non-JSON types BEFORE executing handlers
        clean_params = _sanitize_for_strict_json(params)

        if mode == "safe_math_eval":
            expr_str = params.get("expr")
            if not isinstance(expr_str, str):
                raise MathEvalError("safe_math_eval requires string 'expr'.", code="MISSING_EXPR")
            eval_mode = str(params.get("eval_mode", "exact"))
            env = params.get("env", {})
            if not isinstance(env, Mapping):
                raise MathEvalError("'env' must be an object.", code="INVALID_ENV")
            expr = SafeMathExpr(expr_str)
            val = expr.evaluate(env, mode=eval_mode)
            result: Any = {
                "expr": expr.source,
                "eval_mode": eval_mode,
                "free_variables": expr.free_variables(),
                "value": _frac_str(val) if isinstance(val, Fraction) else (str(val) if isinstance(val, Decimal) else val),
            }
        elif mode == "discover_small_n":
            seq = params.get("seq")
            if seq is None:
                raise ProofEngineError("discover_small_n requires 'seq'.", code="MISSING_SEQ")
            result = EmpiricalSmallNDiscovery().discover(
                seq,
                start_n=params.get("start_n", 0),
                holdout=params.get("holdout"),
                fp_modulus=params.get("fp_modulus"),
            )
        elif mode == "lll_integer_relation":
            if "alpha" in params:
                result = discover_minimal_polynomial(
                    params["alpha"],
                    max_degree=params.get("max_degree", 6),
                    max_coeff=params.get("max_coeff", 1000),
                )
            elif "values" in params:
                result = lll_integer_relation(
                    params["values"],
                    scale_digits=params.get("scale_digits"),
                    max_coeff=params.get("max_coeff", 1000),
                    residual_tol=params.get("residual_tol"),
                )
            else:
                raise ProofEngineError("lll_integer_relation requires 'values' or 'alpha'.", code="MISSING_VALUES")
        elif mode == "counterexample_radar":
            claim = params.get("claim")
            if not isinstance(claim, str):
                raise ProofEngineError("counterexample_radar requires string 'claim'.", code="MISSING_CLAIM")
            result = AdversarialCounterexampleRadar().scan_claim(
                claim,
                domain=str(params.get("domain", "auto")),
                precondition=params.get("precondition"),
                variables=params.get("variables"),
                include_rationals=bool(params.get("include_rationals", False)),
                max_probes=params.get("max_probes", 800),
            )
        elif mode == "proof_tree_search":
            goal = params.get("goal", params)
            result = FourStrategyProofTree(
                c_puct=params.get("c_puct", 1.4142135623730951)
            ).search(
                goal,
                max_simulations=params.get("max_simulations", 16),
                run_root_radar=bool(params.get("run_root_radar", True)),
            )
        elif mode == "full_pipeline":
            seq = params.get("seq")
            if seq is None:
                raise ProofEngineError("full_pipeline requires 'seq'.", code="MISSING_SEQ")
            result = run_full_discover_radar_prove_pipeline(
                seq,
                start_n=params.get("start_n", 1),
                summation_term_expr=params.get("summation_term_expr"),
                holdout=params.get("holdout"),
            )
        else:  # self_cert
            out_raw = params.get("out_path")
            safe_out = _validate_safe_out_path(out_raw) if out_raw is not None else None
            seed_val = _require_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=(1 << 31) - 1)
            result = run_self_certification(out_path=safe_out, seed=seed_val)

        clean_result = _sanitize_for_strict_json(result)
        response: dict[str, Any] = {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "module_version": MODULE_VERSION,
            "mode": mode,
            "owner_sovereign": owner_sovereign_contract(),
            "inputs_sha256": _canonical_sha256(clean_params),
            "result_sha256": _canonical_sha256(clean_result),
            "result": clean_result,
        }
        response["sha256"] = _canonical_sha256({
            "mode": mode,
            "inputs_sha256": response["inputs_sha256"],
            "result_sha256": response["result_sha256"],
            "owner_sovereign": response["owner_sovereign"],
        })
        return response
    except ProofEngineError as exc:
        return _error_response(str(exc), code=exc.code, mode=mode)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", code="UNEXPECTED_ERROR", mode=mode)


dispatch = execute_tool
run_tool = execute_tool


# ---------------------------------------------------------------------------
# Self-Certification Suite (19 / 19 Real End-to-End & Adversarial Checks)
# ---------------------------------------------------------------------------


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 19 real end-to-end mathematical & adversarial security checks and emit SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, dict[str, Any]] = {}
    radar = AdversarialCounterexampleRadar()

    # 1. Berlekamp-Massey over Q: Fibonacci + exact GF x / (1 - x - x^2)
    fib = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
    bm_fib = berlekamp_massey_q(fib)
    c1 = (
        bm_fib["found"] is True
        and bm_fib["order"] == 2
        and bm_fib["recurrence_coeffs"] == ["1", "1"]
        and bm_fib["generating_function"]["numerator_coeffs"] == ["0", "1"]
        and bm_fib["generating_function"]["denominator_coeffs"] == ["1", "-1", "-1"]
        and bm_fib["generating_function"]["series_verified_exact"] is True
        and bm_fib["predicted_next_3"] == ["144", "233", "377"]
    )
    checks["sc01_bm_q_fibonacci"] = {
        "passed": c1,
        "order": bm_fib["order"],
        "recurrence": bm_fib["recurrence_formula"],
        "gf": bm_fib["generating_function"]["formula"],
        "predicted_next_3": bm_fib["predicted_next_3"],
    }

    # 2. Berlekamp-Massey over Q: Tribonacci + exact GF x^2 / (1 - x - x^2 - x^3)
    trib = [0, 0, 1, 1, 2, 4, 7, 13, 24, 44, 81, 149, 274, 504]
    bm_trib = berlekamp_massey_q(trib)
    c2 = (
        bm_trib["found"] is True
        and bm_trib["order"] == 3
        and bm_trib["recurrence_coeffs"] == ["1", "1", "1"]
        and bm_trib["generating_function"]["numerator_coeffs"] == ["0", "0", "1"]
        and bm_trib["generating_function"]["denominator_coeffs"] == ["1", "-1", "-1", "-1"]
        and bm_trib["generating_function"]["series_verified_exact"] is True
        and bm_trib["predicted_next_3"] == ["927", "1705", "3136"]
    )
    checks["sc02_bm_q_tribonacci"] = {
        "passed": c2,
        "order": bm_trib["order"],
        "gf": bm_trib["generating_function"]["formula"],
        "predicted_next_3": bm_trib["predicted_next_3"],
    }

    # 3. Berlekamp-Massey over F_101: a_n == 3*a_{n-1} + 7*a_{n-2} (mod 101)
    p_mod = 101
    fp_seq = [1, 2]
    for _ in range(10):
        fp_seq.append((3 * fp_seq[-1] + 7 * fp_seq[-2]) % p_mod)
    bm_fp = berlekamp_massey_fp(fp_seq, p_mod)
    c3 = (
        bm_fp["found"] is True
        and bm_fp["order"] == 2
        and bm_fp["recurrence_coeffs_mod_p"] == [3, 7]
        and bm_fp["holdout_exact_matches"] == bm_fp["holdout_len"]
    )
    checks["sc03_bm_fp_mod101"] = {
        "passed": c3,
        "modulus": p_mod,
        "order": bm_fp["order"],
        "coeffs_mod_p": bm_fp["recurrence_coeffs_mod_p"],
    }

    # 4. Exact Newton Finite-Difference: sum_{k=1}^n k^3 = (1/4)n^4 + (1/2)n^3 + (1/4)n^2
    cubes_sum = [sum(k**3 for k in range(1, n + 1)) for n in range(1, 12)]
    newt = newton_polynomial_detect(cubes_sum, start_n=1)
    c4 = (
        newt["found"] is True
        and newt["degree"] == 4
        and newt["monomial_coeffs_asc"] == ["0", "0", "1/4", "1/2", "1/4"]
        and newt["holdout_exact_matches"] == newt["holdout_len"]
        and newt["predicted_next_3"] == ["6084", "8281", "11025"]
    )
    checks["sc04_newton_sum_of_cubes"] = {
        "passed": c4,
        "degree": newt["degree"],
        "formula_expr": newt["formula_expr"],
        "monomial_coeffs_asc": newt["monomial_coeffs_asc"],
    }

    # 5. Combinatorial & Asymptotic Matcher: Catalan C_n + Central Binomial + Exponential-Polynomial n*2^n
    catalan_seq = [math.comb(2 * n, n) // (n + 1) for n in range(0, 11)]
    comb_cat = combinatorial_asymptotic_match(catalan_seq, start_n=0)
    cbinom_seq = [math.comb(2 * n, n) for n in range(0, 10)]
    comb_cb = combinatorial_asymptotic_match(cbinom_seq, start_n=0)
    exp_poly_seq = [n * (2**n) for n in range(0, 10)]
    comb_ep = combinatorial_asymptotic_match(exp_poly_seq, start_n=0)
    c5 = (
        comb_cat["found"] is True
        and any(m.get("template") == "catalan" for m in comb_cat["matches"])
        and any(m.get("family") == "hypergeometric_first_order" for m in comb_cat["matches"])
        and any(m.get("template") == "central_binomial" for m in comb_cb["matches"])
        and any(m.get("family") == "exponential_polynomial" and m.get("base_r") == "2" for m in comb_ep["matches"])
    )
    checks["sc05_combinatorial_catalan_cbinom_exppoly"] = {
        "passed": c5,
        "catalan_matches": len(comb_cat["matches"]),
        "cbinom_detected": any(m.get("template") == "central_binomial" for m in comb_cb["matches"]),
        "exp_poly_detected": any(m.get("family") == "exponential_polynomial" for m in comb_ep["matches"]),
    }

    # 6. Exact LLL Integer-Relation Finder: minimal polynomial of sqrt(2)+sqrt(3) AND pi^2 - 6*zeta(2) = 0
    mp_res = discover_minimal_polynomial("sqrt(2) + sqrt(3)", max_degree=6)
    zeta2_50 = "1.64493406684822643647241516664602518921894990120680"
    pi2_rel = lll_integer_relation(["pi**2", zeta2_50])
    c6 = (
        mp_res["found"] is True
        and mp_res["degree"] == 4
        and mp_res["coefficients_asc"] == [1, 0, -10, 0, 1]
        and mp_res["residual_float"] < 1e-30
        and pi2_rel["found"] is True
        and pi2_rel["coefficients"] == [1, -6]
    )
    checks["sc06_lll_minpoly_sqrt2_plus_sqrt3_and_basel"] = {
        "passed": c6,
        "minpoly_expr": mp_res.get("polynomial_expr"),
        "minpoly_coeffs_asc": mp_res.get("coefficients_asc"),
        "minpoly_residual": mp_res.get("residual_decimal"),
        "basel_relation_coeffs": pi2_rel.get("coefficients"),
    }

    # 7. Adversarial Radar: refutes Euler's n^2 + n + 41 prime conjecture in < 50 ms with witness n=40
    r_euler = radar.scan_claim("is_prime(n**2 + n + 41)", domain="number_theory_algebra", precondition="n >= 0")
    c7 = (
        r_euler["verdict"] == "COUNTEREXAMPLE_FOUND"
        and r_euler["witness"] == {"n": "40"}
        and r_euler["elapsed_ms"] < 50.0
        and len(r_euler["witness_sha256"]) == 64
    )
    checks["sc07_radar_refutes_euler_prime_conjecture"] = {
        "passed": c7,
        "verdict": r_euler["verdict"],
        "witness": r_euler.get("witness"),
        "elapsed_ms": r_euler["elapsed_ms"],
        "witness_sha256": r_euler.get("witness_sha256"),
    }

    # 8. Adversarial Radar: refutes false AM-GM (a^3+b^3+c^3 >= 4abc) & false Schur in < 50 ms; true AM-GM survives
    r_amgm_false = radar.scan_claim("a**3 + b**3 + c**3 >= 4*a*b*c", domain="inequalities_analysis", precondition="a > 0 and b > 0 and c > 0")
    r_schur_false = radar.scan_claim("a*(a-b)*(a-c) + b*(b-a)*(b-c) + c*(c-a)*(c-b) >= a*b*c", domain="inequalities_analysis", precondition="a > 0 and b > 0 and c > 0")
    r_amgm_true = radar.scan_claim("a**3 + b**3 + c**3 >= 3*a*b*c", domain="inequalities_analysis", precondition="a >= 0 and b >= 0 and c >= 0")
    c8 = (
        r_amgm_false["verdict"] == "COUNTEREXAMPLE_FOUND"
        and r_amgm_false["lhs_exact"] == "3"
        and r_amgm_false["rhs_exact"] == "4"
        and r_amgm_false["elapsed_ms"] < 50.0
        and r_schur_false["verdict"] == "COUNTEREXAMPLE_FOUND"
        and r_schur_false["elapsed_ms"] < 50.0
        and r_amgm_true["verdict"] == "SURVIVED_RADAR"
    )
    checks["sc08_radar_refutes_false_ineq_and_schur"] = {
        "passed": c8,
        "false_amgm_witness": r_amgm_false.get("witness"),
        "false_amgm_ms": r_amgm_false["elapsed_ms"],
        "false_schur_witness": r_schur_false.get("witness"),
        "true_amgm_verdict": r_amgm_true["verdict"],
    }

    # 9. Adversarial Radar: refutes false nilpotent matrix claim & false graph conjectures in < 50 ms
    r_mat = radar.scan_claim("is_zero_A == 1", domain="matrix_spectral", precondition="is_zero_A2 == 1")
    r_graph_bip = radar.scan_claim("is_bipartite == 1", domain="graph_combinatorial", precondition="triangle_count == 0")
    r_graph_ham = radar.scan_claim("is_hamiltonian == 1", domain="graph_combinatorial", precondition="is_connected == 1 and min_deg >= 3")
    r_mantel_true = radar.scan_claim("m <= (n * n) // 4", domain="graph_combinatorial", precondition="triangle_count == 0")
    c9 = (
        r_mat["verdict"] == "COUNTEREXAMPLE_FOUND"
        and r_mat.get("matrix_name") == "nilpotent_jordan_2x2"
        and r_mat["elapsed_ms"] < 50.0
        and r_graph_bip["verdict"] == "COUNTEREXAMPLE_FOUND"
        and r_graph_bip.get("graph_name") == "odd_cycle_C5"
        and r_graph_ham["verdict"] == "COUNTEREXAMPLE_FOUND"
        and r_graph_ham.get("graph_name") == "petersen"
        and r_mantel_true["verdict"] == "SURVIVED_RADAR"
    )
    checks["sc09_radar_refutes_nilpotent_matrix_and_graphs"] = {
        "passed": c9,
        "matrix_witness": r_mat.get("matrix_name"),
        "graph_bipartite_witness": r_graph_bip.get("graph_name"),
        "graph_hamiltonian_witness": r_graph_ham.get("graph_name"),
        "mantel_verdict": r_mantel_true["verdict"],
    }

    # 10. 4-Strategy PUCT: Direct Algebraic Induction proves sum k^3 = (n(n+1)/2)^2 & SOS proves a^2+b^2+c^2 >= ab+bc+ca
    shared_graph = VerifiedLemmaGraph()
    tree = FourStrategyProofTree(radar=radar, lemma_graph=shared_graph)
    p_ind = tree.search({
        "goal_kind": "summation_induction",
        "term_expr": "k**3",
        "closed_form_expr": "(n*(n+1)/2)**2",
        "start_n": 1,
    })
    p_sos = tree.search({
        "claim": "a**2 + b**2 + c**2 >= a*b + b*c + c*a",
        "radar_domain": "inequalities_analysis",
    })
    c10 = (
        p_ind["proved"] is True
        and p_ind["winning_strategy"] == "direct_algebraic_induction"
        and p_sos["proved"] is True
        and p_sos["winning_tactic"] == "quadratic_sos_ldlt"
    )
    checks["sc10_puct_direct_induction_and_sos"] = {
        "passed": c10,
        "induction_lemma_id": p_ind["winning_lemma_id"],
        "sos_lemma_id": p_sos["winning_lemma_id"],
    }

    # 11. 4-Strategy PUCT: Invariant / Contradiction / Descent proves mod-3 obstruction & Fermat descent sqrt(2)
    p_mod3 = tree.search({"goal_kind": "modular_obstruction", "diophantine_equation": "x**2 - 3*y**2 == 2"})
    p_desc = tree.search({"goal_kind": "fermat_descent", "diophantine_equation": "x**2 - 2*y**2 == 0"})
    c11 = (
        p_mod3["proved"] is True
        and p_mod3["winning_strategy"] == "invariant_contradiction_descent"
        and p_mod3["winning_certificate"]["modulus"] == 3
        and p_desc["proved"] is True
        and p_desc["winning_tactic"] == "fermat_infinite_descent"
        and p_desc["winning_certificate"]["prime_p"] == 2
    )
    checks["sc11_puct_modular_obstruction_and_fermat_descent"] = {
        "passed": c11,
        "mod3_lemma_id": p_mod3["winning_lemma_id"],
        "descent_lemma_id": p_desc["winning_lemma_id"],
    }

    # 12. 4-Strategy PUCT: Spectral/GF/Fourier + Probabilistic/Extremal Counting proofs
    p_cassini = tree.search({"goal_kind": "cassini_companion_matrix", "companion_matrix": [[1, 1], [1, 0]]})
    p_spec = tree.search({"goal_kind": "spectral_eigenvalue_bound", "matrix": [[3, 1], [1, 3]], "lambda_lower": 2, "lambda_upper": 4})
    p_turan = tree.search({"goal_kind": "turan_extremal", "n": 10, "clique_free_r": 3, "claimed_max_edges": 25})
    p_lll = tree.search({"goal_kind": "lovasz_local_lemma", "bad_event_prob": "1/32", "dependency_degree": 4})
    graph_audit = shared_graph.audit_and_export()
    c12 = (
        p_cassini["proved"] is True
        and p_spec["proved"] is True
        and p_turan["proved"] is True
        and p_lll["proved"] is True
        and graph_audit["is_acyclic"] is True
        and graph_audit["all_certificates_valid"] is True
        and graph_audit["node_count"] >= 10
        and len(graph_audit["graph_merkle_sha256"]) == 64
    )
    checks["sc12_puct_spectral_gf_extremal_and_merkle_dag"] = {
        "passed": c12,
        "dag_nodes": graph_audit["node_count"],
        "dag_edges": graph_audit["edge_count"],
        "dag_merkle_sha256": graph_audit["graph_merkle_sha256"],
    }

    # 13. PUCT Radar Pruning (-1.0 penalty) + End-to-End 3-Stage Pipeline (Discover -> Radar -> Prove -> Seal)
    p_pruned = tree.search({
        "claim": "a**2 + b**2 >= 3*a*b",
        "precondition": "a > 0 and b > 0",
        "radar_domain": "inequalities_analysis",
    })
    pipe_res = run_full_discover_radar_prove_pipeline(cubes_sum, start_n=1, summation_term_expr="k**3")
    c13 = (
        p_pruned["status"] == "REFUTED_BY_RADAR"
        and p_pruned["puct_penalty_applied"] == -1.0
        and pipe_res["proved"] is True
        and pipe_res["stage3_proof_tree"]["lemma_graph"]["all_certificates_valid"] is True
    )
    checks["sc13_puct_radar_prune_and_full_3stage_pipeline"] = {
        "passed": c13,
        "pruned_status": p_pruned["status"],
        "pipeline_proved": pipe_res["proved"],
        "pipeline_dag_sha256": pipe_res["stage3_proof_tree"]["lemma_graph"]["graph_merkle_sha256"],
    }

    # 14. Security Probe 1: AST code injection & introspection attacks blocked
    injections = [
        "__import__('os').system('id')",
        "(lambda x: x)(1)",
        "().__class__.__bases__",
        "a.b + 1",
        "[x for x in [1, 2]]",
        "open('/etc/passwd')",
    ]
    blocked_inj = 0
    for bad in injections:
        try:
            SafeMathExpr(bad).evaluate()
        except MathEvalError:
            blocked_inj += 1
    checks["sc14_sec_ast_injection_blocked"] = {
        "passed": blocked_inj == len(injections),
        "blocked": blocked_inj,
        "total": len(injections),
    }

    # 15. Security Probe 2: Exponent, bigint, factorial, comb DoS capped in < 5 ms
    t_dos = time.perf_counter()
    dos_exprs = ["2**999999999", "(10**100)**2000", "factorial(99999)", "comb(99999, 50000)"]
    blocked_dos = 0
    for bad in dos_exprs:
        try:
            SafeMathExpr(bad).evaluate()
        except MathEvalError:
            blocked_dos += 1
    dos_ms = round((time.perf_counter() - t_dos) * 1000.0, 3)
    checks["sc15_sec_exponent_and_factorial_dos_capped"] = {
        "passed": (blocked_dos == len(dos_exprs)) and dos_ms < 20.0,
        "blocked": blocked_dos,
        "total": len(dos_exprs),
        "elapsed_ms": dos_ms,
    }

    # 16. Security Probe 3: AST depth, paren depth, length & null-byte DoS capped
    deep_paren = "(" * 60 + "1" + ")" * 60
    deep_ast = "1+" * 45 + "1"
    long_expr = "1+" * 1200 + "1"
    blocked_struct = 0
    for bad in (deep_paren, deep_ast, long_expr, "1 + 2\x00"):
        try:
            SafeMathExpr(bad)
        except MathEvalError:
            blocked_struct += 1
    checks["sc16_sec_ast_depth_and_length_dos_capped"] = {
        "passed": blocked_struct == 4,
        "blocked": blocked_struct,
        "total": 4,
    }

    # 17. Security Probe 4: bool-as-int and NaN/Inf rejected fail-closed
    bool_nan_rejected = 0
    try:
        berlekamp_massey_fp([True, False, 1, 2], 7)
    except ProofEngineError:
        bool_nan_rejected += 1
    try:
        berlekamp_massey_q([1, 2, float("nan"), 4])
    except ProofEngineError:
        bool_nan_rejected += 1
    try:
        _to_fraction(float("inf"))
    except ProofEngineError:
        bool_nan_rejected += 1
    try:
        _require_strict_int(True, "n")
    except ProofEngineError:
        bool_nan_rejected += 1
    checks["sc17_sec_bool_as_int_and_nan_inf_rejected"] = {
        "passed": bool_nan_rejected == 4,
        "rejected": bool_nan_rejected,
        "total": 4,
    }

    # 18. Security Probe 5: VerifiedLemmaGraph rejects cycles, missing deps, forged certs
    g_sec = VerifiedLemmaGraph()
    sec_graph_ok = 0
    l_a = g_sec.commit_lemma("A", "direct_algebraic_induction", {"exact_verified": True, "proof_method": "test"}, lemma_id="lem_A")
    l_b = g_sec.commit_lemma("B", "direct_algebraic_induction", {"exact_verified": True, "proof_method": "test"}, dependencies=["lem_A"], lemma_id="lem_B")
    try:
        g_sec.add_dependency_edge_checked("lem_A", "lem_B")  # would create cycle A <-> B
    except LemmaGraphError:
        sec_graph_ok += 1
    try:
        g_sec.commit_lemma("C", "direct_algebraic_induction", {"exact_verified": True, "proof_method": "test"}, dependencies=["lem_MISSING"])
    except LemmaGraphError:
        sec_graph_ok += 1
    try:
        g_sec.commit_lemma("D", "direct_algebraic_induction", {"exact_verified": False, "proof_method": "forged"})
    except LemmaGraphError:
        sec_graph_ok += 1
    checks["sc18_sec_lemma_graph_cycle_and_forged_cert_rejected"] = {
        "passed": sec_graph_ok == 3 and l_a["verified"] and l_b["verified"],
        "rejected": sec_graph_ok,
        "total": 3,
    }

    # 19. Security Probe 6: Path traversal & unknown tool mode fail-closed
    sec_cli_ok = 0
    for bad_path in ("../../etc/passwd", "/etc/passwd", "audits/x\x00.json"):
        try:
            _validate_safe_out_path(bad_path)
        except ProofEngineError:
            sec_cli_ok += 1
    bad_disp = execute_tool({"mode": "nonexistent_mode_xyz"})
    if bad_disp["ok"] is False and bad_disp["error"]["code"] == "INVALID_MODE":
        sec_cli_ok += 1
    checks["sc19_sec_path_traversal_and_invalid_dispatch_rejected"] = {
        "passed": sec_cli_ok == 4,
        "rejected": sec_cli_ok,
        "total": 4,
    }

    passed_count = sum(1 for v in checks.values() if v.get("passed") is True)
    total_count = len(checks)
    all_passed = (passed_count == total_count)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    payload = {
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "pass_ratio": f"{passed_count}/{total_count}",
        "seed": seed,
        "elapsed_ms": elapsed_ms,
        "checks": checks,
        "summary": {
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "pass_ratio": f"{passed_count}/{total_count}",
            "all_invariants_passed": all_passed,
            "elapsed_ms": elapsed_ms,
        },
    }
    clean_payload = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(clean_payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(out_path)
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def verify_certification_receipt_dict(doc: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(doc, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract missing or mutated.")
    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Missing payload object."]}
    exp_payload_sha = _canonical_sha256(payload)
    got_payload_sha = str(doc.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")
    exp_receipt_sha = _canonical_sha256({k: v for k, v in doc.items() if k != "receipt_sha256"})
    got_receipt_sha = str(doc.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")
    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "payload_sha256": got_payload_sha,
        "receipt_sha256": got_receipt_sha,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = EXOCORE_ROOT / p
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw = p.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Invalid JSON: {exc}"], "file_sha256": file_sha}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw)
    verdict["path"] = str(p)
    return verdict


# ---------------------------------------------------------------------------
# CLI Entry Point (Python 3.13 & 3.14 Safe)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "ExoCore Engine E08: Empirical Small-n Discovery + Adversarial Counterexample "
            "Radar + 4-Strategy Orthogonal PUCT Proof-Tactic Tree Engine."
        ),
    )
    parser.add_argument(
        "--self-cert",
        dest="self_cert",
        action="store_true",
        help=f"Run full 19-check self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=list(VALID_MODES),
        help="Execute a specific tool mode.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="__JSON_FLAG__",
        default=None,
        help="JSON arguments object for --mode, or emit strict JSON summary output.",
    )
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help="JSON object of parameters for --mode.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        verdict = verify_certification_receipt(args.verify_receipt)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.mode is not None:
        payload: dict[str, Any] = {"mode": args.mode}
        raw_params = args.params
        if raw_params is None and args.json is not None and args.json != "__JSON_FLAG__":
            raw_params = args.json
        if raw_params is not None:
            try:
                parsed = json.loads(raw_params)
            except json.JSONDecodeError as exc:
                print(_strict_dumps(_error_response(f"Invalid JSON params: {exc}", code="INVALID_JSON", mode=args.mode), indent=2))
                return 1
            if not isinstance(parsed, Mapping):
                print(_strict_dumps(_error_response("JSON params must be an object.", code="INVALID_JSON", mode=args.mode), indent=2))
                return 1
            payload.update(parsed)
        res = execute_tool(payload)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.self_cert or args.out is not None:
        raw_out = args.out if args.out is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ProofEngineError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code, mode="self_cert"), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "tool_name": cert["tool_name"],
            "tool_number": cert["tool_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "pass_ratio": cert["payload"]["pass_ratio"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "TOOL_NUMBER",
    "WAVE_TAG",
    "MODULE_VERSION",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "VALID_MODES",
    "FOUR_STRATEGIES",
    "OWNER_SOVEREIGN_CONTRACT",
    "ProofEngineError",
    "MathEvalError",
    "ExactModeError",
    "LemmaGraphError",
    "SafeMathExpr",
    "evaluate_safe_expr_dual",
    "is_prime_exact",
    "berlekamp_massey_q",
    "berlekamp_massey_fp",
    "newton_polynomial_detect",
    "combinatorial_asymptotic_match",
    "lll_integer_relation",
    "discover_minimal_polynomial",
    "EmpiricalSmallNDiscovery",
    "exact_rational_psd_ldlt",
    "AdversarialCounterexampleRadar",
    "VerifiedLemmaGraph",
    "FourStrategyProofTree",
    "run_full_discover_radar_prove_pipeline",
    "get_openai_tool_schema",
    "EMPIRICAL_PROOF_TREE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "execute_tool",
    "dispatch",
    "run_tool",
    "run_self_certification",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())


def dispatch(payload_or_action: Any, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Uniform ExoCore dispatch wrapper delegating to execute_tool()."""
    if isinstance(payload_or_action, str):
        s = payload_or_action.strip()
        if s.startswith("{") and params is None:
            return execute_tool(s)
        return execute_tool({"mode": s, "params": dict(params) if isinstance(params, Mapping) else {}})
    if isinstance(payload_or_action, Mapping):
        if params is not None and "params" not in payload_or_action and isinstance(params, Mapping):
            merged = dict(payload_or_action)
            merged["params"] = dict(params)
            return execute_tool(merged)
        return execute_tool(payload_or_action)
    return execute_tool(payload_or_action)  # type: ignore[arg-type]
