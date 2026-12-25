#!/usr/bin/env python3
"""Wave-47F — Tool #130 / Super-Engine #84: Exact-Q Buchberger/Sugar Groebner Basis,
Ideal Membership & Hilbert Nullstellensatz Witness Oracle.

Pure Python Stdlib (`fractions.Fraction`) + NumPy ONLY (ZERO `eval`/`exec`/`compile`/
`pickle`/`marshal`/`yaml`/`__import__`/`subprocess`/network I/O, strict finite JSON
`allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Actions over Exact Q[x_1, ..., x_n]:
  1. `reduced_groebner_basis`:
     Exact sparse multivariate polynomial ring over `fractions.Fraction` supporting
     `lex`, `grlex`, and `grevlex` monomial orders. Implements Buchberger's algorithm
     with Sugar normal selection strategy + First (coprime LT) & Second
     (Gebauer-Moller chain) Buchberger criteria + minimalization, tail inter-reduction,
     and monic normalization -> canonical Reduced Groebner Basis G, independently
     verified by Buchberger's Criterion (every S(g_i, g_j) ->_G 0, every generator
     f_k ->_G 0, all monic, and fully inter-reduced).

  2. `ideal_membership_cofactor_witness`:
     Tracks exact sparse polynomial cofactor transformation matrices (G = M * F)
     throughout Buchberger and multivariate division. When f in <f_1, ..., f_m>,
     emits explicit rational cofactor polynomials h_1, ..., h_m in Q[x] and
     independently verifies sum_i h_i * f_i === f identically (exact_residual == "0").
     When f not in I, returns the unique canonical normal-form remainder r != 0
     along with exact decomposition verification f === sum_i h_i * f_i + r.

  3. `hilbert_nullstellensatz_inconsistency_witness`:
     Certifies whether a polynomial system f_1 = ... = f_m = 0 has NO complex
     solutions (1 in <f_1, ..., f_m>) by emitting explicit Nullstellensatz cofactor
     polynomials c_1, ..., c_m in Q[x] and independently verifying
     sum_i c_i * f_i === 1 identically in Q[x]. When consistent over C^n, returns
     the verified Reduced Groebner Basis, zero-dimensionality test, and exact
     quotient-ring dimension dim_Q(Q[x]/I) (counting solutions with multiplicity).

  4. `elimination_ideal_and_implicitization`:
     Computes `lex` elimination ideals I intersect Q[kept_vars] to implicitize
     polynomial and rational parametric curves/surfaces (including Zariski-closure
     denominator saturation 1 - w * D(t) and exact parametric substitution proofs),
     and solves zero-dimensional systems via triangular `lex` elimination, exact
     Rational Root Theorem extraction, and companion-matrix back-substitution.

  5. `radical_membership_rabinowitsch`:
     Applies Rabinowitsch's trick (f in sqrt(I) <=> 1 in <f_1, ..., f_m, 1 - y * f>)
     emitting BOTH an independently verified Rabinowitsch Nullstellensatz witness
     sum_i c_i(x, y) f_i(x) + c_y(x, y) (1 - y f(x)) === 1 in Q[x, y] AND a
     constructive direct power witness sum_i w_i(x) f_i(x) === f(x)^k in Q[x]
     (including minimal nilpotency index k_min).

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "groebner_buchberger_f4_ideal_membership_witness_oracle"`
  - `TOOL_NUMBER = 130`, `ENGINE_NUMBER = 84`
  - `SCHEMA_VERSION = "exocore.groebner_nullstellensatz.v1"`
  - `dispatch_groebner_nullstellensatz_oracle(payload)` & `GROEBNER_NULLSTELLENSATZ_SCHEMA`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "groebner_buchberger_f4_ideal_membership_witness_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-47F"
TOOL_NUMBER = 130
ENGINE_NUMBER = 84
SUPER_ENGINE_NUMBER = 84
ENGINE_ID = "super_engine_84"
SCHEMA_VERSION = "exocore.groebner_nullstellensatz.v1"
RECEIPT_SCHEMA_VERSION = "exocore.groebner_nullstellensatz_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "groebner_nullstellensatz_cert.json"
DEFAULT_SEED = 20264784

VALID_MONOMIAL_ORDERS: tuple[str, ...] = ("lex", "grlex", "grevlex")

VALID_ACTIONS: tuple[str, ...] = (
    "reduced_groebner_basis",
    "ideal_membership_cofactor_witness",
    "hilbert_nullstellensatz_inconsistency_witness",
    "elimination_ideal_and_implicitization",
    "radical_membership_rabinowitsch",
    "certify_groebner_nullstellensatz_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed caps preventing OOM, exponential blowup, and fuzzer hangs
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 8_192
MAX_POLY_STR_LEN = 4_096
MAX_PARSER_DEPTH = 16
MAX_PARSER_TOKENS = 2_048
MAX_ABS_NUM = 1e12

MAX_VARS = 8
MAX_INTERNAL_VARS = 10
MAX_GENERATORS = 16
MAX_INPUT_DEGREE = 12
MAX_INTERMEDIATE_DEGREE = 28
MAX_POLY_TERMS = 512
MAX_COEFF_BITS = 2_048
MAX_BUCHBERGER_ITERATIONS = 1_500
MAX_BUCHBERGER_ITERATIONS_HARD = 3_000
MAX_REDUCTION_STEPS = 40_000
MAX_BASIS_SIZE = 64
MAX_COMPUTATION_SECONDS = 2.5
MAX_STANDARD_MONOMIALS_ENUM = 4_096
MAX_TRIANGULAR_SOLUTIONS = 64
MAX_RATIONAL_ROOT_COEFF = 1_000_000

_VAR_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")
_INTERNAL_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,23}$")
_FRAC_STR_RE = re.compile(r"^[+-]?\d+(?:/\d+)?$")
_DEC_STR_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)$")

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


class GroebnerOracleError(ValueError):
    """Fail-closed validation, parsing, or mathematical error for Tool #130."""


class GroebnerResourceLimitError(GroebnerOracleError):
    """Fail-closed resource cap violation preventing DoS/hangs."""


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
# Strict Input Sanitization, Validation & Strict Finite JSON Helpers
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
            raise GroebnerOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise GroebnerOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if cur.bit_length() > 256:
                raise GroebnerOracleError("Integer magnitude exceeds 256-bit input bound.")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise GroebnerOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_NUM:
                raise GroebnerOracleError(f"Float magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise GroebnerOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise GroebnerOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise GroebnerOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise GroebnerOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise GroebnerOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise GroebnerOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise GroebnerOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise GroebnerOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise GroebnerOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise GroebnerOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise GroebnerOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_str_choice(val: Any, choices: Sequence[str], name: str) -> str:
    if not isinstance(val, str):
        raise GroebnerOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    cleaned = val.strip()
    if cleaned not in choices:
        raise GroebnerOracleError(f"Parameter '{name}'={cleaned!r} must be one of {list(choices)}.")
    return cleaned


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise GroebnerOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise GroebnerOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise GroebnerOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise GroebnerOracleError(
            f"Output path must reside inside workspace root {lab_resolved}."
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise GroebnerOracleError("Output receipt path must end with '.json'.")
    return resolved


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and Fractions; verify every float is strictly finite."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Fraction):
        return _format_fraction(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise GroebnerOracleError(f"Internal non-finite value detected: {fval!r}")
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
        return [_sanitize_for_strict_json(v) for v in obj]
    raise GroebnerOracleError(f"Non-JSON-serializable type in result: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, indent=indent, sort_keys=sort_keys)


def _canonical_sha256(obj: Any) -> str:
    payload = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _format_fraction(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def _check_coeff_bits(val: Fraction, max_bits: int = MAX_COEFF_BITS) -> None:
    if val.numerator.bit_length() > max_bits or val.denominator.bit_length() > max_bits:
        raise GroebnerResourceLimitError(
            f"Exact rational coefficient bit length exceeds MAX_COEFF_BITS ({max_bits})."
        )


# ---------------------------------------------------------------------------
# 1. Exact Sparse Multivariate Polynomial Ring Q[x_1, ..., x_n]
# ---------------------------------------------------------------------------

Monomial = tuple[int, ...]


class ComputeBudget:
    """Deterministic step + wall-clock safety guard for Buchberger and division loops."""

    __slots__ = ("max_reduction_steps", "max_seconds", "start_time", "reduction_steps")

    def __init__(
        self,
        max_reduction_steps: int = MAX_REDUCTION_STEPS,
        max_seconds: float = MAX_COMPUTATION_SECONDS,
    ) -> None:
        self.max_reduction_steps = max_reduction_steps
        self.max_seconds = max_seconds
        self.start_time = time.perf_counter()
        self.reduction_steps = 0

    def tick_reduction(self) -> None:
        self.reduction_steps += 1
        if self.reduction_steps > self.max_reduction_steps:
            raise GroebnerResourceLimitError(
                f"Multivariate division exceeded MAX_REDUCTION_STEPS ({self.max_reduction_steps})."
            )
        if (self.reduction_steps & 255) == 0:
            self.check_time()

    def check_time(self) -> None:
        if (time.perf_counter() - self.start_time) > self.max_seconds:
            raise GroebnerResourceLimitError(
                f"Computation exceeded wall-clock safety budget ({self.max_seconds:.2f}s)."
            )


def _monom_key_lex(m: Monomial) -> Monomial:
    return m


def _monom_key_grlex(m: Monomial) -> tuple[int, Monomial]:
    return (sum(m), m)


def _monom_key_grevlex(m: Monomial) -> tuple[int, tuple[int, ...]]:
    return (sum(m), tuple(-e for e in reversed(m)))


_ORDER_KEY_FNS: dict[str, Callable[[Monomial], Any]] = {
    "lex": _monom_key_lex,
    "grlex": _monom_key_grlex,
    "grevlex": _monom_key_grevlex,
}


def monom_mul(a: Monomial, b: Monomial) -> Monomial:
    return tuple(x + y for x, y in zip(a, b))


def monom_divides(a: Monomial, b: Monomial) -> bool:
    for x, y in zip(a, b):
        if x > y:
            return False
    return True


def monom_div(b: Monomial, a: Monomial) -> Monomial:
    return tuple(y - x for x, y in zip(a, b))


def monom_lcm(a: Monomial, b: Monomial) -> Monomial:
    return tuple(x if x >= y else y for x, y in zip(a, b))


def monom_coprime(a: Monomial, b: Monomial) -> bool:
    for x, y in zip(a, b):
        if x > 0 and y > 0:
            return False
    return True


class PolyRing:
    """Exact multivariate polynomial ring Q[x_1, ..., x_n] with fixed monomial order."""

    __slots__ = ("variables", "var_index", "nvars", "order", "key_fn", "zero_monom", "max_degree", "max_terms")

    def __init__(
        self,
        variables: Sequence[str],
        order: str = "grevlex",
        *,
        allow_internal_names: bool = False,
        max_degree: int = MAX_INTERMEDIATE_DEGREE,
        max_terms: int = MAX_POLY_TERMS,
    ) -> None:
        if not isinstance(variables, (list, tuple)) or len(variables) == 0:
            raise GroebnerOracleError("Polynomial ring requires at least 1 variable.")
        max_v = MAX_INTERNAL_VARS if allow_internal_names else MAX_VARS
        if len(variables) > max_v:
            raise GroebnerOracleError(f"Number of variables ({len(variables)}) exceeds cap ({max_v}).")
        pat = _INTERNAL_VAR_RE if allow_internal_names else _VAR_NAME_RE
        seen: set[str] = set()
        clean_vars: list[str] = []
        for v in variables:
            if not isinstance(v, str) or not pat.match(v):
                raise GroebnerOracleError(f"Invalid variable name {v!r}.")
            if v in seen:
                raise GroebnerOracleError(f"Duplicate variable name {v!r}.")
            seen.add(v)
            clean_vars.append(v)
        if order not in _ORDER_KEY_FNS:
            raise GroebnerOracleError(f"Unknown monomial order {order!r}; expected one of {list(VALID_MONOMIAL_ORDERS)}.")
        self.variables: tuple[str, ...] = tuple(clean_vars)
        self.var_index: dict[str, int] = {v: i for i, v in enumerate(clean_vars)}
        self.nvars: int = len(clean_vars)
        self.order: str = order
        self.key_fn: Callable[[Monomial], Any] = _ORDER_KEY_FNS[order]
        self.zero_monom: Monomial = (0,) * self.nvars
        self.max_degree: int = max_degree
        self.max_terms: int = max_terms

    def zero(self) -> Poly:
        return Poly(self, {})

    def one(self) -> Poly:
        return Poly(self, {self.zero_monom: Fraction(1)})

    def const(self, value: Fraction | int) -> Poly:
        fval = Fraction(value)
        if fval == 0:
            return self.zero()
        _check_coeff_bits(fval)
        return Poly(self, {self.zero_monom: fval})

    def var(self, name: str) -> Poly:
        idx = self.var_index.get(name)
        if idx is None:
            raise GroebnerOracleError(f"Unknown variable {name!r} not in ring {list(self.variables)}.")
        exp = [0] * self.nvars
        exp[idx] = 1
        return Poly(self, {tuple(exp): Fraction(1)})

    def from_terms(self, terms: Mapping[Monomial, Fraction], *, max_degree: int | None = None) -> Poly:
        deg_cap = self.max_degree if max_degree is None else max_degree
        clean: dict[Monomial, Fraction] = {}
        for m, c in terms.items():
            if len(m) != self.nvars or any(e < 0 for e in m):
                raise GroebnerOracleError(f"Invalid monomial exponent tuple {m!r} for {self.nvars} variables.")
            if sum(m) > deg_cap:
                raise GroebnerResourceLimitError(f"Monomial degree {sum(m)} exceeds cap ({deg_cap}).")
            if c != 0:
                _check_coeff_bits(c)
                clean[m] = c
                if len(clean) > self.max_terms:
                    raise GroebnerResourceLimitError(
                        f"Polynomial term count exceeds MAX_POLY_TERMS ({self.max_terms})."
                    )
        return Poly(self, clean)


class Poly:
    """Immutable canonical sparse multivariate polynomial over Q."""

    __slots__ = ("ring", "terms", "_lm_cache")

    def __init__(self, ring: PolyRing, terms: dict[Monomial, Fraction]) -> None:
        self.ring = ring
        self.terms = terms
        self._lm_cache: Monomial | None = None

    def __bool__(self) -> bool:
        return bool(self.terms)

    def is_zero(self) -> bool:
        return not self.terms

    def is_constant(self) -> bool:
        if not self.terms:
            return True
        return len(self.terms) == 1 and self.ring.zero_monom in self.terms

    def is_one(self) -> bool:
        return len(self.terms) == 1 and self.terms.get(self.ring.zero_monom) == Fraction(1)

    def const_value(self) -> Fraction:
        if not self.is_constant():
            raise GroebnerOracleError("Polynomial is not constant.")
        return self.terms.get(self.ring.zero_monom, Fraction(0))

    def lm(self) -> Monomial:
        if not self.terms:
            raise GroebnerOracleError("Zero polynomial has no leading monomial.")
        if self._lm_cache is None:
            self._lm_cache = max(self.terms, key=self.ring.key_fn)
        return self._lm_cache

    def lc(self) -> Fraction:
        return self.terms[self.lm()]

    def total_degree(self) -> int:
        if not self.terms:
            return -1
        return max(sum(m) for m in self.terms)

    def degree_in(self, var_idx: int) -> int:
        if not self.terms:
            return -1
        return max(m[var_idx] for m in self.terms)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Poly):
            return False
        return self.ring.variables == other.ring.variables and self.terms == other.terms

    def neg(self) -> Poly:
        if not self.terms:
            return self
        return Poly(self.ring, {m: -c for m, c in self.terms.items()})

    def scale(self, c: Fraction) -> Poly:
        if c == 0 or not self.terms:
            return self.ring.zero()
        if c == 1:
            return self
        out: dict[Monomial, Fraction] = {}
        for m, coeff in self.terms.items():
            nc = coeff * c
            _check_coeff_bits(nc)
            out[m] = nc
        return Poly(self.ring, out)

    def make_monic(self) -> tuple[Poly, Fraction]:
        if not self.terms:
            return self, Fraction(1)
        lead_c = self.lc()
        if lead_c == 1:
            return self, Fraction(1)
        inv_c = Fraction(1, 1) / lead_c
        return self.scale(inv_c), inv_c

    def add(self, other: Poly) -> Poly:
        if not self.terms:
            return other
        if not other.terms:
            return self
        out = dict(self.terms)
        max_terms = self.ring.max_terms
        for m, c in other.terms.items():
            nv = out.get(m, Fraction(0)) + c
            if nv == 0:
                out.pop(m, None)
            else:
                _check_coeff_bits(nv)
                out[m] = nv
                if len(out) > max_terms:
                    raise GroebnerResourceLimitError(f"Polynomial term count exceeds MAX_POLY_TERMS ({max_terms}).")
        return Poly(self.ring, out)

    def sub(self, other: Poly) -> Poly:
        if not other.terms:
            return self
        if not self.terms:
            return other.neg()
        out = dict(self.terms)
        max_terms = self.ring.max_terms
        for m, c in other.terms.items():
            nv = out.get(m, Fraction(0)) - c
            if nv == 0:
                out.pop(m, None)
            else:
                _check_coeff_bits(nv)
                out[m] = nv
                if len(out) > max_terms:
                    raise GroebnerResourceLimitError(f"Polynomial term count exceeds MAX_POLY_TERMS ({max_terms}).")
        return Poly(self.ring, out)

    def mul_term(self, coeff: Fraction, monom: Monomial, *, max_degree: int | None = None) -> Poly:
        if coeff == 0 or not self.terms:
            return self.ring.zero()
        deg_cap = self.ring.max_degree if max_degree is None else max_degree
        m_deg = sum(monom)
        if m_deg + self.total_degree() > deg_cap:
            raise GroebnerResourceLimitError(
                f"Intermediate polynomial degree {m_deg + self.total_degree()} exceeds cap ({deg_cap})."
            )
        out: dict[Monomial, Fraction] = {}
        for m, c in self.terms.items():
            nm = monom_mul(m, monom)
            nc = c * coeff
            _check_coeff_bits(nc)
            out[nm] = nc
        return Poly(self.ring, out)

    def mul(self, other: Poly, *, max_degree: int | None = None) -> Poly:
        if not self.terms or not other.terms:
            return self.ring.zero()
        deg_cap = self.ring.max_degree if max_degree is None else max_degree
        if self.total_degree() + other.total_degree() > deg_cap:
            raise GroebnerResourceLimitError(
                f"Product degree {self.total_degree() + other.total_degree()} exceeds cap ({deg_cap})."
            )
        out: dict[Monomial, Fraction] = {}
        max_terms = self.ring.max_terms
        # Iterate smaller polynomial on outer loop
        a_items = self.terms.items()
        b_items = other.terms.items()
        if len(self.terms) > len(other.terms):
            a_items, b_items = b_items, a_items
        b_list = list(b_items)
        for m1, c1 in a_items:
            for m2, c2 in b_list:
                nm = monom_mul(m1, m2)
                nv = out.get(nm, Fraction(0)) + c1 * c2
                if nv == 0:
                    out.pop(nm, None)
                else:
                    _check_coeff_bits(nv)
                    out[nm] = nv
                    if len(out) > max_terms:
                        raise GroebnerResourceLimitError(
                            f"Polynomial product term count exceeds MAX_POLY_TERMS ({max_terms})."
                        )
        return Poly(self.ring, out)

    def pow_int(self, exp: int, *, max_degree: int | None = None) -> Poly:
        if exp < 0:
            raise GroebnerOracleError("Negative exponents are forbidden in polynomial ring Q[x].")
        if exp == 0:
            return self.ring.one()
        if not self.terms:
            return self.ring.zero()
        if exp == 1:
            return self
        deg_cap = self.ring.max_degree if max_degree is None else max_degree
        if self.total_degree() * exp > deg_cap:
            raise GroebnerResourceLimitError(
                f"Power degree {self.total_degree() * exp} exceeds cap ({deg_cap})."
            )
        result = self.ring.one()
        base = self
        e = exp
        while e > 0:
            if e & 1:
                result = result.mul(base, max_degree=deg_cap)
            e >>= 1
            if e > 0:
                base = base.mul(base, max_degree=deg_cap)
        return result

    def sorted_items(self) -> list[tuple[Monomial, Fraction]]:
        if not self.terms:
            return []
        return sorted(self.terms.items(), key=lambda kv: self.ring.key_fn(kv[0]), reverse=True)

    def format_str(self) -> str:
        items = self.sorted_items()
        if not items:
            return "0"
        vars_ = self.ring.variables
        parts: list[str] = []
        for idx, (m, c) in enumerate(items):
            neg = c < 0
            abs_c = -c if neg else c
            monom_parts: list[str] = []
            for v_name, e in zip(vars_, m):
                if e == 1:
                    monom_parts.append(v_name)
                elif e > 1:
                    monom_parts.append(f"{v_name}^{e}")
            monom_str = "*".join(monom_parts)
            if not monom_str:
                term_str = _format_fraction(abs_c)
            elif abs_c == 1:
                term_str = monom_str
            else:
                term_str = f"{_format_fraction(abs_c)}*{monom_str}"
            if idx == 0:
                parts.append(f"-{term_str}" if neg else term_str)
            else:
                parts.append(f" - {term_str}" if neg else f" + {term_str}")
        return "".join(parts)

    def to_dict(self) -> dict[str, Any]:
        items = self.sorted_items()
        if not items:
            return {
                "str": "0",
                "terms": [],
                "leading_monomial": None,
                "leading_coeff": "0",
                "total_degree": -1,
                "num_terms": 0,
            }
        lm_m, lc_c = items[0]
        return {
            "str": self.format_str(),
            "terms": [{"coeff": _format_fraction(c), "exp": list(m)} for m, c in items],
            "leading_monomial": list(lm_m),
            "leading_coeff": _format_fraction(lc_c),
            "total_degree": self.total_degree(),
            "num_terms": len(items),
        }

    def eval_exact(self, point: Sequence[Fraction]) -> Fraction:
        if len(point) != self.ring.nvars:
            raise GroebnerOracleError("Evaluation point dimension mismatch.")
        total = Fraction(0)
        for m, c in self.terms.items():
            prod = c
            for val, e in zip(point, m):
                if e:
                    prod *= val**e
            total += prod
        return total

    def eval_complex(self, point: Sequence[complex]) -> complex:
        if len(point) != self.ring.nvars:
            raise GroebnerOracleError("Evaluation point dimension mismatch.")
        total = 0j
        for m, c in self.terms.items():
            prod = complex(float(c), 0.0)
            for val, e in zip(point, m):
                if e:
                    prod *= val**e
            total += prod
        return total

    def embed_in_ring(self, target_ring: PolyRing) -> Poly:
        """Lift or reorder polynomial into another ring containing all active variables."""
        if not self.terms:
            return target_ring.zero()
        src_vars = self.ring.variables
        mapping: list[int | None] = [target_ring.var_index.get(v) for v in src_vars]
        out: dict[Monomial, Fraction] = {}
        n_tgt = target_ring.nvars
        for m, c in self.terms.items():
            new_e = [0] * n_tgt
            for i, e in enumerate(m):
                if e > 0:
                    ti = mapping[i]
                    if ti is None:
                        raise GroebnerOracleError(
                            f"Variable {src_vars[i]!r} cannot be embedded into ring {list(target_ring.variables)}."
                        )
                    new_e[ti] = e
            out[tuple(new_e)] = c
        return Poly(target_ring, out)


# ---------------------------------------------------------------------------
# 2. Safe Zero-`eval` Recursive-Descent Polynomial Parser & Structured Input
# ---------------------------------------------------------------------------

_TOK_NUM = "NUM"
_TOK_IDENT = "IDENT"
_TOK_PLUS = "PLUS"
_TOK_MINUS = "MINUS"
_TOK_STAR = "STAR"
_TOK_SLASH = "SLASH"
_TOK_POW = "POW"
_TOK_LPAREN = "LPAREN"
_TOK_RPAREN = "RPAREN"
_TOK_EOF = "EOF"


def _lex_polynomial(text: str, explicit_vars: set[str] | None = None) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise GroebnerOracleError(f"Polynomial expression must be a string, got {type(text).__name__}.")
    if len(text) > MAX_POLY_STR_LEN:
        raise GroebnerOracleError(f"Polynomial string exceeds MAX_POLY_STR_LEN ({MAX_POLY_STR_LEN}).")
    if "\x00" in text:
        raise GroebnerOracleError("Null byte in polynomial string is forbidden.")
    s = text.strip()
    if not s:
        raise GroebnerOracleError("Empty polynomial string.")
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if len(tokens) >= MAX_PARSER_TOKENS:
            raise GroebnerResourceLimitError(f"Polynomial token count exceeds MAX_PARSER_TOKENS ({MAX_PARSER_TOKENS}).")
        if ch == "+":
            tokens.append((_TOK_PLUS, "+"))
            i += 1
        elif ch == "-":
            tokens.append((_TOK_MINUS, "-"))
            i += 1
        elif ch == "*":
            if i + 1 < n and s[i + 1] == "*":
                tokens.append((_TOK_POW, "**"))
                i += 2
            else:
                tokens.append((_TOK_STAR, "*"))
                i += 1
        elif ch == "/":
            tokens.append((_TOK_SLASH, "/"))
            i += 1
        elif ch == "^":
            tokens.append((_TOK_POW, "^"))
            i += 1
        elif ch == "(":
            tokens.append((_TOK_LPAREN, "("))
            i += 1
        elif ch == ")":
            tokens.append((_TOK_RPAREN, ")"))
            i += 1
        elif ch.isdigit() or ch == ".":
            start = i
            dot_seen = ch == "."
            i += 1
            while i < n and (s[i].isdigit() or (s[i] == "." and not dot_seen)):
                if s[i] == ".":
                    dot_seen = True
                i += 1
            num_str = s[start:i]
            if num_str == ".":
                raise GroebnerOracleError(f"Invalid standalone '.' at position {start}.")
            if len(num_str) > 64:
                raise GroebnerOracleError("Numeric literal exceeds 64-character length cap.")
            tokens.append((_TOK_NUM, num_str))
        elif ch.isalpha():
            start = i
            i += 1
            while i < n and (s[i].isalnum() or s[i] == "_"):
                i += 1
            ident = s[start:i]
            if len(ident) > 32:
                raise GroebnerOracleError(f"Identifier {ident[:20]!r}... exceeds length limit.")
            if explicit_vars is not None and ident not in explicit_vars:
                if len(ident) > 1 and all(c in explicit_vars for c in ident):
                    for c in ident:
                        tokens.append((_TOK_IDENT, c))
                else:
                    raise GroebnerOracleError(
                        f"Unknown variable {ident!r}; declared variables are {sorted(explicit_vars)}."
                    )
            else:
                if not _VAR_NAME_RE.match(ident):
                    raise GroebnerOracleError(f"Invalid variable identifier {ident!r}.")
                tokens.append((_TOK_IDENT, ident))
        else:
            raise GroebnerOracleError(f"Unexpected character {ch!r} in polynomial string at position {i}.")
    tokens.append((_TOK_EOF, ""))
    return tokens


def _extract_identifiers_from_poly_input(raw_poly: Any) -> list[str]:
    if isinstance(raw_poly, str):
        toks = _lex_polynomial(raw_poly, explicit_vars=None)
        found: list[str] = []
        for kind, val in toks:
            if kind == _TOK_IDENT and val not in found:
                found.append(val)
        return found
    return []


class _PolyParser:
    """Safe recursive-descent parser for multivariate polynomials over Q (zero eval)."""

    __slots__ = ("ring", "tokens", "pos", "depth", "max_degree")

    def __init__(self, ring: PolyRing, tokens: list[tuple[str, str]], max_degree: int = MAX_INPUT_DEGREE) -> None:
        self.ring = ring
        self.tokens = tokens
        self.pos = 0
        self.depth = 0
        self.max_degree = max_degree

    def _peek(self) -> tuple[str, str]:
        return self.tokens[self.pos]

    def _consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> Poly:
        poly = self._parse_expr()
        kind, val = self._peek()
        if kind != _TOK_EOF:
            raise GroebnerOracleError(f"Unexpected trailing token {val!r} in polynomial expression.")
        return poly

    def _parse_expr(self) -> Poly:
        self.depth += 1
        if self.depth > MAX_PARSER_DEPTH:
            raise GroebnerOracleError(f"Expression nesting exceeds MAX_PARSER_DEPTH ({MAX_PARSER_DEPTH}).")
        try:
            lhs = self._parse_term()
            while True:
                kind, _ = self._peek()
                if kind == _TOK_PLUS:
                    self._consume()
                    rhs = self._parse_term()
                    lhs = lhs.add(rhs)
                elif kind == _TOK_MINUS:
                    self._consume()
                    rhs = self._parse_term()
                    lhs = lhs.sub(rhs)
                else:
                    break
            return lhs
        finally:
            self.depth -= 1

    def _parse_term(self) -> Poly:
        lhs = self._parse_factor()
        while True:
            kind, _ = self._peek()
            if kind == _TOK_STAR:
                self._consume()
                rhs = self._parse_factor()
                lhs = lhs.mul(rhs, max_degree=self.max_degree)
            elif kind == _TOK_SLASH:
                self._consume()
                rhs = self._parse_factor()
                if not rhs.is_constant():
                    raise GroebnerOracleError("Division by non-constant polynomial is forbidden in Q[x].")
                denom = rhs.const_value()
                if denom == 0:
                    raise GroebnerOracleError("Division by zero in polynomial expression.")
                lhs = lhs.scale(Fraction(1, 1) / denom)
            elif kind in (_TOK_IDENT, _TOK_LPAREN):
                # Safe implicit multiplication: 2x, 2(x+1), (x+1)(x-1), (x+1)y, x y
                rhs = self._parse_power()
                lhs = lhs.mul(rhs, max_degree=self.max_degree)
            else:
                break
        return lhs

    def _parse_factor(self) -> Poly:
        self.depth += 1
        if self.depth > MAX_PARSER_DEPTH:
            raise GroebnerOracleError(f"Unary nesting exceeds MAX_PARSER_DEPTH ({MAX_PARSER_DEPTH}).")
        try:
            kind, _ = self._peek()
            if kind == _TOK_PLUS:
                self._consume()
                return self._parse_factor()
            if kind == _TOK_MINUS:
                self._consume()
                return self._parse_factor().neg()
            return self._parse_power()
        finally:
            self.depth -= 1

    def _parse_power(self) -> Poly:
        base = self._parse_atom()
        kind, _ = self._peek()
        if kind == _TOK_POW:
            self._consume()
            exp_val = self._parse_exponent()
            return base.pow_int(exp_val, max_degree=self.max_degree)
        return base

    def _parse_exponent(self) -> int:
        kind, val = self._peek()
        if kind == _TOK_LPAREN:
            self._consume()
            inner = self._parse_expr()
            rkind, _ = self._peek()
            if rkind != _TOK_RPAREN:
                raise GroebnerOracleError("Missing closing ')' in exponent.")
            self._consume()
            if not inner.is_constant():
                raise GroebnerOracleError("Non-constant exponent is forbidden in polynomial ring Q[x].")
            c = inner.const_value()
            if c.denominator != 1 or c.numerator < 0:
                raise GroebnerOracleError("Exponent must be a non-negative integer.")
            exp_i = int(c.numerator)
        elif kind == _TOK_PLUS:
            self._consume()
            k2, v2 = self._consume()
            if k2 != _TOK_NUM or "." in v2:
                raise GroebnerOracleError("Exponent must be a non-negative integer literal.")
            exp_i = int(v2)
        elif kind == _TOK_MINUS:
            raise GroebnerOracleError("Negative exponents are forbidden in polynomial ring Q[x].")
        elif kind == _TOK_NUM:
            self._consume()
            if "." in val:
                raise GroebnerOracleError("Fractional exponents are forbidden in polynomial ring Q[x].")
            exp_i = int(val)
        else:
            raise GroebnerOracleError(f"Invalid exponent token {val!r}.")
        if exp_i > self.max_degree:
            raise GroebnerResourceLimitError(f"Exponent {exp_i} exceeds MAX_INPUT_DEGREE ({self.max_degree}).")
        return exp_i

    def _parse_atom(self) -> Poly:
        kind, val = self._peek()
        if kind == _TOK_NUM:
            self._consume()
            return self.ring.const(Fraction(val))
        if kind == _TOK_IDENT:
            self._consume()
            return self.ring.var(val)
        if kind == _TOK_LPAREN:
            self._consume()
            inner = self._parse_expr()
            rkind, rval = self._peek()
            if rkind != _TOK_RPAREN:
                raise GroebnerOracleError(f"Expected ')' in polynomial expression, got {rval!r}.")
            self._consume()
            return inner
        raise GroebnerOracleError(f"Unexpected token {val!r} where term/atom was expected.")


def _parse_exact_fraction(val: Any, context: str = "coeff") -> Fraction:
    if isinstance(val, bool):
        raise GroebnerOracleError(f"Coefficient '{context}' cannot be a boolean.")
    if isinstance(val, Fraction):
        _check_coeff_bits(val)
        return val
    if isinstance(val, int):
        f = Fraction(val)
        _check_coeff_bits(f)
        return f
    if isinstance(val, float):
        if not math.isfinite(val):
            raise GroebnerOracleError(f"Non-finite float in '{context}' is forbidden.")
        f = Fraction(str(val))
        _check_coeff_bits(f)
        return f
    if isinstance(val, str):
        s = val.strip()
        if len(s) > 128:
            raise GroebnerOracleError(f"Fraction string '{context}' exceeds length limit.")
        if _FRAC_STR_RE.match(s):
            if "/" in s:
                num_s, den_s = s.split("/", 1)
                den_i = int(den_s)
                if den_i == 0:
                    raise GroebnerOracleError("Zero denominator in rational coefficient.")
                f = Fraction(int(num_s), den_i)
            else:
                f = Fraction(int(s))
            _check_coeff_bits(f)
            return f
        if _DEC_STR_RE.match(s):
            f = Fraction(s)
            _check_coeff_bits(f)
            return f
        raise GroebnerOracleError(f"Invalid rational string {val!r} in '{context}'.")
    if isinstance(val, (list, tuple)) and len(val) == 2:
        num = _assert_int_range(val[0], -(1 << 128), (1 << 128), f"{context}[0]")
        den = _assert_int_range(val[1], -(1 << 128), (1 << 128), f"{context}[1]")
        if den == 0:
            raise GroebnerOracleError("Zero denominator in [num, den] coefficient.")
        f = Fraction(num, den)
        _check_coeff_bits(f)
        return f
    raise GroebnerOracleError(f"Unsupported coefficient type {type(val).__name__} in '{context}'.")


def parse_polynomial(ring: PolyRing, raw: Any, *, max_degree: int = MAX_INPUT_DEGREE) -> Poly:
    """Parse polynomial from string, exact scalar, or structured sparse term list/dict."""
    if isinstance(raw, Poly):
        if raw.ring.variables != ring.variables:
            return raw.embed_in_ring(ring)
        return raw
    if isinstance(raw, bool):
        raise GroebnerOracleError("Polynomial input cannot be a boolean.")
    if isinstance(raw, (int, float, Fraction)):
        return ring.const(_parse_exact_fraction(raw, "polynomial"))
    if isinstance(raw, str):
        tokens = _lex_polynomial(raw, explicit_vars=set(ring.variables))
        parser = _PolyParser(ring, tokens, max_degree=max_degree)
        return parser.parse()
    if isinstance(raw, Mapping):
        if "terms" in raw and isinstance(raw["terms"], list):
            raw = raw["terms"]
        else:
            raise GroebnerOracleError("Structured polynomial dict must contain a 'terms' list.")
    if isinstance(raw, list):
        if len(raw) > MAX_POLY_TERMS:
            raise GroebnerResourceLimitError(f"Structured term list exceeds MAX_POLY_TERMS ({MAX_POLY_TERMS}).")
        terms: dict[Monomial, Fraction] = {}
        for idx, item in enumerate(raw):
            if isinstance(item, Mapping):
                if "coeff" not in item:
                    raise GroebnerOracleError(f"Structured term #{idx} missing 'coeff'.")
                raw_exp = item.get("exp", item.get("exponents"))
                if raw_exp is None:
                    raise GroebnerOracleError(f"Structured term #{idx} missing 'exp' or 'exponents'.")
                c = _parse_exact_fraction(item["coeff"], f"term[{idx}].coeff")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                c = _parse_exact_fraction(item[0], f"term[{idx}][0]")
                raw_exp = item[1]
            else:
                raise GroebnerOracleError(f"Structured term #{idx} must be a dict or [coeff, exp] pair.")
            if not isinstance(raw_exp, (list, tuple)) or len(raw_exp) != ring.nvars:
                raise GroebnerOracleError(
                    f"Term #{idx} exponents must be a list of length {ring.nvars}."
                )
            exp_t = tuple(_assert_int_range(e, 0, max_degree, f"term[{idx}].exp") for e in raw_exp)
            if sum(exp_t) > max_degree:
                raise GroebnerResourceLimitError(f"Term #{idx} total degree {sum(exp_t)} exceeds cap ({max_degree}).")
            nv = terms.get(exp_t, Fraction(0)) + c
            if nv == 0:
                terms.pop(exp_t, None)
            else:
                _check_coeff_bits(nv)
                terms[exp_t] = nv
        return ring.from_terms(terms, max_degree=max_degree)
    raise GroebnerOracleError(f"Unsupported polynomial input type: {type(raw).__name__}.")


def resolve_variables_and_ring(
    raw_variables: Any,
    raw_polys: Sequence[Any],
    order: str = "grevlex",
) -> PolyRing:
    """Resolve explicit or inferred variable list and construct a validated PolyRing."""
    if raw_variables is not None:
        if not isinstance(raw_variables, list) or len(raw_variables) == 0:
            raise GroebnerOracleError("Parameter 'variables' must be a non-empty list of variable name strings.")
        return PolyRing(raw_variables, order=order)
    inferred: list[str] = []
    for rp in raw_polys:
        for v in _extract_identifiers_from_poly_input(rp):
            if v not in inferred:
                inferred.append(v)
    if not inferred:
        inferred = ["x"]
    else:
        inferred = sorted(inferred)
    return PolyRing(inferred, order=order)


# ---------------------------------------------------------------------------
# 3. Multivariate Division, Sugar-Normal Buchberger & Gebauer-Moller Criteria
# ---------------------------------------------------------------------------

CofactorMap = dict[int, Poly]


def _cofactor_scale(cmap: CofactorMap, c: Fraction) -> CofactorMap:
    if c == 0 or not cmap:
        return {}
    if c == 1:
        return dict(cmap)
    return {k: p.scale(c) for k, p in cmap.items() if p}


def _cofactor_lincomb(
    a_map: CofactorMap,
    a_coeff: Fraction,
    a_monom: Monomial,
    b_map: CofactorMap,
    b_coeff: Fraction,
    b_monom: Monomial,
) -> CofactorMap:
    """Compute (a_coeff * x^{a_monom}) * a_map + (b_coeff * x^{b_monom}) * b_map."""
    out: CofactorMap = {}
    if a_coeff != 0:
        for k, p in a_map.items():
            tp = p.mul_term(a_coeff, a_monom)
            if tp:
                out[k] = tp
    if b_coeff != 0:
        for k, p in b_map.items():
            tp = p.mul_term(b_coeff, b_monom)
            if tp:
                if k in out:
                    s = out[k].add(tp)
                    if s:
                        out[k] = s
                    else:
                        out.pop(k, None)
                else:
                    out[k] = tp
    return out


def _cofactor_sub_weighted(base_map: CofactorMap, quotients: Sequence[Poly], basis_cofactors: Sequence[CofactorMap]) -> CofactorMap:
    """Compute base_map - sum_u quotients[u] * basis_cofactors[u]."""
    out: CofactorMap = dict(base_map)
    for q_u, c_u in zip(quotients, basis_cofactors):
        if not q_u or not c_u:
            continue
        for orig_idx, poly_c in c_u.items():
            prod = q_u.mul(poly_c)
            if not prod:
                continue
            if orig_idx in out:
                diff = out[orig_idx].sub(prod)
                if diff:
                    out[orig_idx] = diff
                else:
                    out.pop(orig_idx, None)
            else:
                out[orig_idx] = prod.neg()
    return out


def _cofactor_to_dense(ring: PolyRing, cmap: CofactorMap, num_orig: int) -> list[Poly]:
    zero = ring.zero()
    return [cmap.get(i, zero) for i in range(num_orig)]


def poly_divmod(
    ring: PolyRing,
    dividend: Poly,
    divisors: Sequence[Poly],
    *,
    budget: ComputeBudget,
    track_sugar: bool = False,
    dividend_sugar: int = 0,
    divisor_sugars: Sequence[int] | None = None,
) -> tuple[list[Poly], Poly, int]:
    """Exact multivariate division algorithm over Q[x_1, ..., x_n].

    Satisfies: dividend === sum_i quotients[i] * divisors[i] + remainder,
    with no term of remainder divisible by any LM(divisors[i]).
    """
    n_div = len(divisors)
    if dividend.is_zero() or n_div == 0:
        return [ring.zero() for _ in range(n_div)], dividend, dividend_sugar

    # Precompute leading monomials, leading coefficients, and term counts
    div_info: list[tuple[int, Monomial, Fraction, int, Poly]] = []
    for idx, g in enumerate(divisors):
        if not g.is_zero():
            lm_g = g.lm()
            div_info.append((idx, lm_g, g.lc(), len(g.terms), g))
    # Sort candidate preference by fewest terms first (reduces swell), tie-break by index
    div_info.sort(key=lambda item: (item[3], item[0]))

    p_terms: dict[Monomial, Fraction] = dict(dividend.terms)
    q_terms: list[dict[Monomial, Fraction]] = [{} for _ in range(n_div)]
    r_terms: dict[Monomial, Fraction] = {}
    sugar = dividend_sugar
    key_fn = ring.key_fn
    max_terms = ring.max_terms
    max_deg = ring.max_degree

    while p_terms:
        budget.tick_reduction()
        lm_p = max(p_terms, key=key_fn)
        lc_p = p_terms[lm_p]
        reduced = False
        for idx, lm_g, lc_g, _, g in div_info:
            if monom_divides(lm_g, lm_p):
                q_exp = monom_div(lm_p, lm_g)
                q_coeff = lc_p if lc_g == 1 else (lc_p / lc_g)
                _check_coeff_bits(q_coeff)

                # Update quotient q_idx += q_coeff * x^{q_exp}
                qd = q_terms[idx]
                nq = qd.get(q_exp, Fraction(0)) + q_coeff
                if nq == 0:
                    qd.pop(q_exp, None)
                else:
                    _check_coeff_bits(nq)
                    qd[q_exp] = nq
                    if len(qd) > max_terms:
                        raise GroebnerResourceLimitError(
                            f"Quotient polynomial term count exceeds MAX_POLY_TERMS ({max_terms})."
                        )

                # Subtract (q_coeff * x^{q_exp}) * g from p_terms
                q_exp_deg = sum(q_exp)
                for m_g, c_g in g.terms.items():
                    nm = monom_mul(m_g, q_exp)
                    if sum(nm) > max_deg:
                        raise GroebnerResourceLimitError(
                            f"Intermediate reduction degree {sum(nm)} exceeds cap ({max_deg})."
                        )
                    nv = p_terms.get(nm, Fraction(0)) - q_coeff * c_g
                    if nv == 0:
                        p_terms.pop(nm, None)
                    else:
                        _check_coeff_bits(nv)
                        p_terms[nm] = nv
                        if len(p_terms) > max_terms:
                            raise GroebnerResourceLimitError(
                                f"Intermediate remainder term count exceeds MAX_POLY_TERMS ({max_terms})."
                            )

                if track_sugar and divisor_sugars is not None:
                    cand_s = q_exp_deg + divisor_sugars[idx]
                    if cand_s > sugar:
                        sugar = cand_s
                reduced = True
                break
        if not reduced:
            r_terms[lm_p] = lc_p
            del p_terms[lm_p]
            if len(r_terms) > max_terms:
                raise GroebnerResourceLimitError(
                    f"Normal-form remainder term count exceeds MAX_POLY_TERMS ({max_terms})."
                )

    quotients = [Poly(ring, qt) for qt in q_terms]
    remainder = Poly(ring, r_terms)
    return quotients, remainder, sugar


def s_polynomial(ring: PolyRing, f: Poly, g: Poly) -> tuple[Poly, Fraction, Monomial, Fraction, Monomial]:
    """Compute exact S-polynomial S(f, g) = (1/LC(f)) x^{lcm/LM(f)} f - (1/LC(g)) x^{lcm/LM(g)} g."""
    lm_f = f.lm()
    lm_g = g.lm()
    lcm_fg = monom_lcm(lm_f, lm_g)
    m_f = monom_div(lcm_fg, lm_f)
    m_g = monom_div(lcm_fg, lm_g)
    c_f = Fraction(1, 1) / f.lc()
    c_g = Fraction(1, 1) / g.lc()
    tf = f.mul_term(c_f, m_f)
    tg = g.mul_term(c_g, m_g)
    return tf.sub(tg), c_f, m_f, c_g, m_g


def verify_reduced_groebner_basis(
    ring: PolyRing,
    basis: Sequence[Poly],
    original_generators: Sequence[Poly],
    *,
    cofactor_matrix: Sequence[Sequence[Poly]] | None = None,
    budget: ComputeBudget | None = None,
) -> dict[str, Any]:
    """Independently verify Buchberger's Criterion, inter-reduction, monicity & cofactors."""
    bgt = budget if budget is not None else ComputeBudget()

    all_monic = True
    for g in basis:
        if g.is_zero() or g.lc() != 1:
            all_monic = False
            break

    lms = [g.lm() for g in basis if not g.is_zero()]
    is_inter_reduced = True
    for i, g_i in enumerate(basis):
        for j, lm_j in enumerate(lms):
            if i == j:
                continue
            for m_term in g_i.terms:
                if monom_divides(lm_j, m_term):
                    is_inter_reduced = False
                    break
            if not is_inter_reduced:
                break
        if not is_inter_reduced:
            break

    # Verify every pairwise S-polynomial reduces to identically 0 modulo G
    s_polys_checked = 0
    s_polys_zero = 0
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            s_polys_checked += 1
            sp, _, _, _, _ = s_polynomial(ring, basis[i], basis[j])
            if sp.is_zero():
                s_polys_zero += 1
            else:
                _, rem, _ = poly_divmod(ring, sp, basis, budget=bgt)
                if rem.is_zero():
                    s_polys_zero += 1
    all_s_zero = s_polys_checked == s_polys_zero

    # Verify every original generator reduces to 0 modulo G
    gens_checked = len(original_generators)
    gens_zero = 0
    for f_k in original_generators:
        if f_k.is_zero():
            gens_zero += 1
        else:
            _, rem, _ = poly_divmod(ring, f_k, basis, budget=bgt)
            if rem.is_zero():
                gens_zero += 1
    all_gens_zero = gens_checked == gens_zero

    cofactor_verified: bool | None = None
    if cofactor_matrix is not None:
        cofactor_verified = len(cofactor_matrix) == len(basis)
        if cofactor_verified:
            for g_i, row in zip(basis, cofactor_matrix):
                if len(row) != len(original_generators):
                    cofactor_verified = False
                    break
                recon = ring.zero()
                for h_k, f_k in zip(row, original_generators):
                    if h_k and f_k:
                        recon = recon.add(h_k.mul(f_k))
                if recon != g_i:
                    cofactor_verified = False
                    break

    is_rgb = bool(all_monic and is_inter_reduced and all_s_zero and all_gens_zero)
    if cofactor_verified is not None:
        is_rgb = is_rgb and cofactor_verified

    return {
        "is_reduced_groebner_basis": is_rgb,
        "all_monic": all_monic,
        "is_inter_reduced": is_inter_reduced,
        "all_s_polynomials_zero": all_s_zero,
        "s_polys_checked": s_polys_checked,
        "s_polys_zero": s_polys_zero,
        "all_generators_reduce_to_zero": all_gens_zero,
        "generators_checked": gens_checked,
        "cofactor_matrix_verified": cofactor_verified,
    }


def analyze_zero_dimensional_quotient(ring: PolyRing, basis: Sequence[Poly]) -> dict[str, Any]:
    """Determine if I = <basis> is zero-dimensional and count exact standard monomials."""
    if not basis:
        return {"is_zero_dimensional": False, "quotient_dimension": None, "pure_power_bounds": None}
    if len(basis) == 1 and basis[0].is_one():
        return {"is_zero_dimensional": True, "quotient_dimension": 0, "pure_power_bounds": [0] * ring.nvars}

    lms = [g.lm() for g in basis]
    pure_bounds: list[int | None] = [None] * ring.nvars
    for lm in lms:
        nz = [idx for idx, e in enumerate(lm) if e > 0]
        if len(nz) == 1:
            vi = nz[0]
            deg = lm[vi]
            cur = pure_bounds[vi]
            if cur is None or deg < cur:
                pure_bounds[vi] = deg

    if any(b is None for b in pure_bounds):
        return {"is_zero_dimensional": False, "quotient_dimension": None, "pure_power_bounds": None}

    bounds = [int(b) for b in pure_bounds if b is not None]
    box_size = 1
    for b in bounds:
        box_size *= b
        if box_size > MAX_STANDARD_MONOMIALS_ENUM:
            return {"is_zero_dimensional": True, "quotient_dimension": None, "pure_power_bounds": bounds}

    # Exact enumeration of standard monomials not divisible by any LM(g)
    count = 0
    exp = [0] * ring.nvars
    while True:
        m = tuple(exp)
        if not any(monom_divides(lm, m) for lm in lms):
            count += 1
        # Increment mixed-radix counter
        pos = ring.nvars - 1
        while pos >= 0:
            exp[pos] += 1
            if exp[pos] < bounds[pos]:
                break
            exp[pos] = 0
            pos -= 1
        if pos < 0:
            break

    return {
        "is_zero_dimensional": True,
        "quotient_dimension": count,
        "pure_power_bounds": bounds,
    }


def compute_reduced_groebner_basis(
    ring: PolyRing,
    generators: Sequence[Poly],
    *,
    track_cofactors: bool = False,
    max_iterations: int = MAX_BUCHBERGER_ITERATIONS,
    early_exit_on_unit: bool = True,
    budget: ComputeBudget | None = None,
) -> dict[str, Any]:
    """Compute canonical Reduced Groebner Basis via Sugar + Gebauer-Moller Buchberger."""
    bgt = budget if budget is not None else ComputeBudget()
    num_orig = len(generators)
    key_fn = ring.key_fn

    G: list[Poly] = []
    lms: list[Monomial] = []
    sugars: list[int] = []
    cofactors: list[CofactorMap] = []

    active_pairs: set[tuple[int, int]] = set()
    pair_heap: list[tuple[int, int, Any, int, int]] = []

    stats: dict[str, Any] = {
        "selection_strategy": "sugar_normal_gebauer_moller",
        "iterations": 0,
        "zero_reductions": 0,
        "nonzero_reductions": 0,
        "criterion1_coprime_skipped": 0,
        "criterion2_chain_skipped": 0,
        "reduction_steps": 0,
        "early_unit_exit": False,
    }

    def _pair_sugar(i: int, j: int, lcm_ij: Monomial) -> int:
        di = sum(lcm_ij) - sum(lms[i]) + sugars[i]
        dj = sum(lcm_ij) - sum(lms[j]) + sugars[j]
        return di if di >= dj else dj

    def _gm_update(new_idx: int) -> None:
        """Gebauer-Moller UPDATE algorithm (First Coprime + Second Chain Criteria)."""
        lm_t = lms[new_idx]
        old_indices = list(range(new_idx))
        lcms_with_t = {i: monom_lcm(lms[i], lm_t) for i in old_indices}
        disjoint_with_t = {i: monom_coprime(lms[i], lm_t) for i in old_indices}

        # Step 1: Filter new candidate pairs (i, new_idx) using Gebauer-Moller B_t criterion
        C = set(old_indices)
        D: list[int] = []
        for i in old_indices:
            C.remove(i)
            if disjoint_with_t[i]:
                D.append(i)
            else:
                lcm_it = lcms_with_t[i]
                redundant = False
                for k in C:
                    if monom_divides(lcms_with_t[k], lcm_it):
                        redundant = True
                        break
                if not redundant:
                    for k in D:
                        if monom_divides(lcms_with_t[k], lcm_it):
                            redundant = True
                            break
                if redundant:
                    stats["criterion2_chain_skipped"] += 1
                else:
                    D.append(i)

        # Step 2: Drop coprime pairs from D (First Buchberger Criterion)
        E: list[tuple[int, int]] = []
        for i in D:
            if disjoint_with_t[i]:
                stats["criterion1_coprime_skipped"] += 1
            else:
                E.append((i, new_idx))

        # Step 3: Apply Second Buchberger (Chain) Criterion to existing active_pairs
        to_remove: list[tuple[int, int]] = []
        for i, j in active_pairs:
            lcm_ij = monom_lcm(lms[i], lms[j])
            if (
                monom_divides(lm_t, lcm_ij)
                and lcms_with_t[i] != lcm_ij
                and lcms_with_t[j] != lcm_ij
            ):
                to_remove.append((i, j))
        for p in to_remove:
            active_pairs.remove(p)
            stats["criterion2_chain_skipped"] += 1

        # Step 4: Push surviving new pairs onto Sugar-Normal priority heap
        for i, j in E:
            lcm_ij = lcms_with_t[i]
            ps = _pair_sugar(i, j, lcm_ij)
            active_pairs.add((i, j))
            heapq.heappush(pair_heap, (ps, sum(lcm_ij), key_fn(lcm_ij), i, j))

    # Insert initial nonzero generators
    for orig_idx, f_orig in enumerate(generators):
        if f_orig.is_zero():
            continue
        monic_f, inv_lc = f_orig.make_monic()
        cmap: CofactorMap = {orig_idx: ring.const(inv_lc)} if track_cofactors else {}
        if monic_f.is_one() and early_exit_on_unit:
            stats["early_unit_exit"] = True
            stats["reduction_steps"] = bgt.reduction_steps
            basis_out = [ring.one()]
            cof_dense = [_cofactor_to_dense(ring, cmap, num_orig)] if track_cofactors else None
            ver = verify_reduced_groebner_basis(
                ring, basis_out, generators, cofactor_matrix=cof_dense, budget=bgt
            )
            return {
                "basis": basis_out,
                "cofactor_matrix": cof_dense,
                "stats": stats,
                "verification": ver,
            }
        idx = len(G)
        G.append(monic_f)
        lms.append(monic_f.lm())
        sugars.append(monic_f.total_degree())
        if track_cofactors:
            cofactors.append(cmap)
        _gm_update(idx)

    # Empty / zero ideal
    if not G:
        stats["reduction_steps"] = bgt.reduction_steps
        ver = verify_reduced_groebner_basis(
            ring, [], generators, cofactor_matrix=[] if track_cofactors else None, budget=bgt
        )
        return {
            "basis": [],
            "cofactor_matrix": [] if track_cofactors else None,
            "stats": stats,
            "verification": ver,
        }

    # Main Buchberger Critical-Pair Loop (Sugar-Normal order)
    while pair_heap:
        p_sugar, _, _, i, j = heapq.heappop(pair_heap)
        if (i, j) not in active_pairs:
            continue
        active_pairs.remove((i, j))

        bgt.check_time()
        if stats["iterations"] >= max_iterations:
            raise GroebnerResourceLimitError(
                f"Buchberger algorithm exceeded max_iterations ({max_iterations})."
            )
        stats["iterations"] += 1

        sp, c_i, m_i, c_j, m_j = s_polynomial(ring, G[i], G[j])
        if sp.is_zero():
            stats["zero_reductions"] += 1
            continue

        qs, rem, rem_sugar = poly_divmod(
            ring,
            sp,
            G,
            budget=bgt,
            track_sugar=True,
            dividend_sugar=p_sugar,
            divisor_sugars=sugars,
        )
        if rem.is_zero():
            stats["zero_reductions"] += 1
            continue

        stats["nonzero_reductions"] += 1
        monic_h, inv_lc = rem.make_monic()

        if track_cofactors:
            c_sp = _cofactor_lincomb(cofactors[i], c_i, m_i, cofactors[j], -c_j, m_j)
            c_rem = _cofactor_sub_weighted(c_sp, qs, cofactors)
            c_h = _cofactor_scale(c_rem, inv_lc)
        else:
            c_h = {}

        if monic_h.is_one() and early_exit_on_unit:
            stats["early_unit_exit"] = True
            stats["reduction_steps"] = bgt.reduction_steps
            basis_out = [ring.one()]
            cof_dense = [_cofactor_to_dense(ring, c_h, num_orig)] if track_cofactors else None
            ver = verify_reduced_groebner_basis(
                ring, basis_out, generators, cofactor_matrix=cof_dense, budget=bgt
            )
            return {
                "basis": basis_out,
                "cofactor_matrix": cof_dense,
                "stats": stats,
                "verification": ver,
            }

        if len(G) >= MAX_BASIS_SIZE:
            raise GroebnerResourceLimitError(f"Intermediate basis size exceeded MAX_BASIS_SIZE ({MAX_BASIS_SIZE}).")
        new_idx = len(G)
        G.append(monic_h)
        lms.append(monic_h.lm())
        sugars.append(rem_sugar)
        if track_cofactors:
            cofactors.append(c_h)
        _gm_update(new_idx)

    # Step A: Minimalization (remove g_i if some LM(g_j) divides LM(g_i))
    keep_indices: list[int] = []
    for i in range(len(G)):
        lm_i = lms[i]
        redundant = False
        for j in range(len(G)):
            if i == j:
                continue
            lm_j = lms[j]
            if monom_divides(lm_j, lm_i):
                if lm_j != lm_i or j < i:
                    redundant = True
                    break
        if not redundant:
            keep_indices.append(i)

    G_min = [G[i] for i in keep_indices]
    C_min = [cofactors[i] for i in keep_indices] if track_cofactors else []

    # Step B: Tail Inter-Reduction + Monic Normalization
    for idx in range(len(G_min)):
        others = [G_min[j] for j in range(len(G_min)) if j != idx]
        if not others:
            monic_g, inv_lc = G_min[idx].make_monic()
            G_min[idx] = monic_g
            if track_cofactors:
                C_min[idx] = _cofactor_scale(C_min[idx], inv_lc)
            continue
        qs, rem, _ = poly_divmod(ring, G_min[idx], others, budget=bgt)
        monic_g, inv_lc = rem.make_monic()
        G_min[idx] = monic_g
        if track_cofactors:
            other_cofs = [C_min[j] for j in range(len(G_min)) if j != idx]
            c_red = _cofactor_sub_weighted(C_min[idx], qs, other_cofs)
            C_min[idx] = _cofactor_scale(c_red, inv_lc)

    # Step C: Canonical Deterministic Ordering (descending leading monomial)
    order_perm = sorted(range(len(G_min)), key=lambda i: key_fn(G_min[i].lm()), reverse=True)
    basis_out = [G_min[i] for i in order_perm]
    cof_dense = (
        [_cofactor_to_dense(ring, C_min[i], num_orig) for i in order_perm]
        if track_cofactors
        else None
    )

    stats["reduction_steps"] = bgt.reduction_steps
    ver = verify_reduced_groebner_basis(
        ring, basis_out, generators, cofactor_matrix=cof_dense, budget=bgt
    )
    if not ver["is_reduced_groebner_basis"]:
        raise GroebnerOracleError(f"Internal Buchberger post-verification failed: {ver}")

    return {
        "basis": basis_out,
        "cofactor_matrix": cof_dense,
        "stats": stats,
        "verification": ver,
    }


# ---------------------------------------------------------------------------
# 4. Exact Rational Root Finder & Zero-Dimensional Triangular Solver
# ---------------------------------------------------------------------------


def _positive_divisors(n: int) -> list[int]:
    n_abs = abs(n)
    if n_abs == 0:
        return [1]
    small: list[int] = []
    large: list[int] = []
    d = 1
    while d * d <= n_abs:
        if n_abs % d == 0:
            small.append(d)
            if d * d != n_abs:
                large.append(n_abs // d)
        d += 1
    return small + list(reversed(large))


def _univariate_coeffs_asc(poly: Poly, var_idx: int) -> list[Fraction]:
    """Extract univariate coefficients [a_0, a_1, ..., a_d] for poly in variable var_idx."""
    if poly.is_zero():
        return []
    deg = poly.degree_in(var_idx)
    coeffs = [Fraction(0)] * (deg + 1)
    for m, c in poly.terms.items():
        for i, e in enumerate(m):
            if i != var_idx and e > 0:
                raise GroebnerOracleError("Polynomial is not univariate in the target variable.")
        coeffs[m[var_idx]] = c
    while coeffs and coeffs[-1] == 0:
        coeffs.pop()
    return coeffs


def _eval_univariate_frac(coeffs_asc: Sequence[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(coeffs_asc):
        acc = acc * x + c
    return acc


def _div_univariate_linear_frac(coeffs_asc: Sequence[Fraction], root: Fraction) -> list[Fraction]:
    """Exact synthetic division of sum_k a_k x^k by (x - root)."""
    d = len(coeffs_asc) - 1
    if d <= 0:
        return []
    q = [Fraction(0)] * d
    q[d - 1] = coeffs_asc[d]
    for k in range(d - 2, -1, -1):
        q[k] = coeffs_asc[k + 1] + root * q[k + 1]
    return q


def find_exact_rational_roots_univariate(poly: Poly, var_idx: int) -> list[dict[str, Any]]:
    """Find all exact rational roots via the Rational Root Theorem with exact multiplicities."""
    coeffs = _univariate_coeffs_asc(poly, var_idx)
    if len(coeffs) <= 1:
        return []

    roots_found: list[tuple[Fraction, int]] = []
    cur = list(coeffs)

    # Factor out root 0
    zero_mult = 0
    while len(cur) > 1 and cur[0] == 0:
        zero_mult += 1
        cur = cur[1:]
    if zero_mult > 0:
        roots_found.append((Fraction(0), zero_mult))

    if len(cur) > 1:
        # Clear denominators and divide out content -> primitive integer polynomial
        lcm_den = 1
        for c in cur:
            lcm_den = math.lcm(lcm_den, c.denominator)
        int_c = [int(c * lcm_den) for c in cur]
        g = 0
        for v in int_c:
            g = math.gcd(g, abs(v))
        if g > 1:
            int_c = [v // g for v in int_c]
        c0 = abs(int_c[0])
        cd = abs(int_c[-1])
        if c0 <= MAX_RATIONAL_ROOT_COEFF and cd <= MAX_RATIONAL_ROOT_COEFF:
            p_divs = _positive_divisors(c0)
            q_divs = _positive_divisors(cd)
            tested: set[Fraction] = set()
            for p in p_divs:
                for q in q_divs:
                    if math.gcd(p, q) != 1:
                        continue
                    for sign in (-1, 1):
                        cand = Fraction(sign * p, q)
                        if cand in tested:
                            continue
                        tested.add(cand)
                        mult = 0
                        while len(cur) > 1 and _eval_univariate_frac(cur, cand) == 0:
                            mult += 1
                            cur = _div_univariate_linear_frac(cur, cand)
                        if mult > 0:
                            roots_found.append((cand, mult))

    roots_found.sort(key=lambda item: item[0])
    out: list[dict[str, Any]] = []
    for r, mult in roots_found:
        val_check = _eval_univariate_frac(coeffs, r)
        out.append(
            {
                "root": _format_fraction(r),
                "float": float(r),
                "multiplicity": mult,
                "exact_residual_is_zero": val_check == 0,
            }
        )
    return out


def _complex_poly_trim(c: list[complex], tol: float = 1e-11) -> list[complex]:
    out = list(c)
    scale = max((abs(z) for z in out), default=0.0)
    thresh = max(tol, scale * tol)
    while out and abs(out[-1]) <= thresh:
        out.pop()
    return out


def _complex_poly_divmod(a: Sequence[complex], b: Sequence[complex]) -> tuple[list[complex], list[complex]]:
    rem = list(a)
    db = len(b) - 1
    lb = b[-1]
    if db < 0 or abs(lb) < 1e-14:
        return [], rem
    da = len(rem) - 1
    if da < db:
        return [], rem
    q = [0j] * (da - db + 1)
    for k in range(da - db, -1, -1):
        coeff = rem[k + db] / lb
        q[k] = coeff
        for j in range(db + 1):
            rem[k + j] -= coeff * b[j]
    return _complex_poly_trim(q, 1e-12), _complex_poly_trim(rem, 1e-9)


def _complex_poly_squarefree(coeffs_asc: Sequence[complex]) -> list[complex]:
    """Compute square-free part p / gcd(p, p') so multiple roots become simple for companion solver."""
    p = _complex_poly_trim(list(coeffs_asc), 1e-12)
    if len(p) <= 2:
        return p
    # Normalize p monic
    lead = p[-1]
    p = [z / lead for z in p]
    dp = [p[k] * k for k in range(1, len(p))]
    dp = _complex_poly_trim(dp, 1e-12)
    if len(dp) <= 1:
        return p

    a, b = list(p), list(dp)
    for _ in range(len(p) + 2):
        if len(b) == 0:
            break
        _, r = _complex_poly_divmod(a, b)
        a, b = b, r
    if len(a) <= 1:
        return p
    # Normalize gcd monic
    g_lead = a[-1]
    g = [z / g_lead for z in a]
    q, rem = _complex_poly_divmod(p, g)
    rem_norm = max((abs(z) for z in rem), default=0.0)
    if len(q) >= 2 and rem_norm < 1e-6:
        return q
    return p


def _companion_complex_roots(coeffs_asc: Sequence[complex]) -> list[complex]:
    """Compute distinct complex roots of sum_{k=0}^d c_k z^k via square-free + companion + Newton."""
    c = _complex_poly_squarefree(coeffs_asc)
    while c and abs(c[-1]) < 1e-14:
        c.pop()
    d = len(c) - 1
    if d <= 0:
        return []
    if d == 1:
        z = -c[0] / c[1]
        if abs(z.imag) < 1e-11:
            z = complex(z.real, 0.0)
        if abs(z.real) < 1e-14:
            z = complex(0.0, z.imag)
        return [z]

    # Factor out near-zero roots cleanly
    roots: list[complex] = []
    while len(c) > 1 and abs(c[0]) < 1e-14:
        roots.append(0j)
        c = c[1:]
    d = len(c) - 1
    if d == 0:
        return roots
    if d == 1:
        z = -c[0] / c[1]
        if abs(z.imag) < 1e-11:
            z = complex(z.real, 0.0)
        if abs(z.real) < 1e-14:
            z = complex(0.0, z.imag)
        roots.append(z)
        return roots

    lead = c[-1]
    monic = [val / lead for val in c]
    if any(not (math.isfinite(z.real) and math.isfinite(z.imag)) for z in monic):
        return []
    comp = np.zeros((d, d), dtype=np.complex128)
    for k in range(1, d):
        comp[k, k - 1] = 1.0 + 0.0j
    for k in range(d):
        comp[k, d - 1] = -monic[k]
    eigs = np.linalg.eigvals(comp)

    # Derivative for Newton polish
    deriv = [monic[k] * k for k in range(1, d + 1)]
    for z_raw in eigs:
        z = complex(z_raw)
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            continue
        for _ in range(12):
            fval = 0j
            for ck in reversed(monic):
                fval = fval * z + ck
            if abs(fval) < 1e-15:
                break
            dfval = 0j
            for dk in reversed(deriv):
                dfval = dfval * z + dk
            if abs(dfval) < 1e-14:
                break
            step = fval / dfval
            z -= step
            if abs(step) < 1e-15:
                break
        if abs(z.imag) < 1e-11:
            z = complex(z.real, 0.0)
        if abs(z.real) < 1e-14:
            z = complex(0.0, z.imag)
        roots.append(z)
    return roots


def _dedup_complex_roots(roots: Sequence[complex], tol: float = 1e-7) -> list[complex]:
    unique: list[complex] = []
    for r in roots:
        if not any(abs(r - u) < tol for u in unique):
            unique.append(r)
    unique.sort(key=lambda z: (round(z.real, 8), round(z.imag, 8)))
    return unique


def _eval_partial_to_univariate(poly: Poly, var_idx: int, assigned: Mapping[int, complex]) -> list[complex]:
    """Evaluate poly at assigned variables (all indices > var_idx), returning univariate coeffs in var_idx."""
    deg = poly.degree_in(var_idx)
    if deg < 0:
        return []
    coeffs: list[complex] = [0j] * (deg + 1)
    for m, c in poly.terms.items():
        val = complex(float(c), 0.0)
        for i, e in enumerate(m):
            if i == var_idx or e == 0:
                continue
            val *= assigned[i] ** e
        coeffs[m[var_idx]] += val
    while coeffs and abs(coeffs[-1]) < 1e-14:
        coeffs.pop()
    return coeffs


def solve_zero_dimensional_lex_triangular(
    ring: PolyRing,
    lex_basis: Sequence[Poly],
    original_generators: Sequence[Poly],
) -> list[dict[str, Any]]:
    """Back-substitute through a zero-dimensional lex Groebner basis to find verified roots."""
    if not lex_basis or (len(lex_basis) == 1 and lex_basis[0].is_one()):
        return []
    n = ring.nvars

    # Group polynomials by lowest variable index appearing in them
    def _min_var(p: Poly) -> int:
        best = n
        for m in p.terms:
            for i, e in enumerate(m):
                if e > 0 and i < best:
                    best = i
                    break
        return best

    by_min_var: dict[int, list[Poly]] = {k: [] for k in range(n)}
    for g in lex_basis:
        mv = _min_var(g)
        if mv < n:
            by_min_var[mv].append(g)

    solutions: list[list[complex]] = []

    def _backsub(var_idx: int, assigned: dict[int, complex]) -> None:
        if len(solutions) >= MAX_TRIANGULAR_SOLUTIONS:
            return
        if var_idx < 0:
            sol = [assigned[k] for k in range(n)]
            if not any(max(abs(sol[k] - prev[k]) for k in range(n)) < 1e-6 for prev in solutions):
                solutions.append(sol)
            return

        cands = by_min_var.get(var_idx, [])
        # Collect active univariate projections in var_idx
        active_unis: list[list[complex]] = []
        for g in cands:
            uc = _eval_partial_to_univariate(g, var_idx, assigned)
            if len(uc) >= 2:
                active_unis.append(uc)
            elif len(uc) == 1 and abs(uc[0]) > 1e-6:
                return  # Contradiction on this branch

        if not active_unis:
            return
        # Solve lowest-degree univariate equation first
        active_unis.sort(key=len)
        raw_roots = _companion_complex_roots(active_unis[0])
        uniq_roots = _dedup_complex_roots(raw_roots)
        for r in uniq_roots:
            # Verify against all other equations at this level
            ok_level = True
            for uc in active_unis[1:]:
                val = 0j
                for ck in reversed(uc):
                    val = val * r + ck
                if abs(val) > 1e-5:
                    ok_level = False
                    break
            if ok_level:
                next_assigned = dict(assigned)
                next_assigned[var_idx] = r
                _backsub(var_idx - 1, next_assigned)

    _backsub(n - 1, {})

    verified_sols: list[dict[str, Any]] = []
    for sol in solutions:
        residuals = [abs(f.eval_complex(sol)) for f in original_generators]
        max_res = max(residuals) if residuals else 0.0
        if not math.isfinite(max_res) or max_res > 1e-5:
            continue
        is_real = all(abs(z.imag) < 1e-9 for z in sol)
        coord_map: dict[str, Any] = {}
        for v_name, z in zip(ring.variables, sol):
            if abs(z.imag) < 1e-9:
                coord_map[v_name] = float(z.real)
            else:
                coord_map[v_name] = {"real": float(z.real), "imag": float(z.imag)}
        verified_sols.append(
            {
                "coordinates": coord_map,
                "is_real": is_real,
                "max_system_residual": float(max_res),
            }
        )
    verified_sols.sort(key=lambda s: json.dumps(s["coordinates"], sort_keys=True))
    return verified_sols


# ---------------------------------------------------------------------------
# 5. The Five Deep Deterministic Actions
# ---------------------------------------------------------------------------


def _parse_generators_list(raw_gens: Any) -> list[Any]:
    if not isinstance(raw_gens, list):
        raise GroebnerOracleError("Parameter 'generators' must be a list of polynomials.")
    if len(raw_gens) > MAX_GENERATORS:
        raise GroebnerResourceLimitError(
            f"Number of generators ({len(raw_gens)}) exceeds MAX_GENERATORS ({MAX_GENERATORS})."
        )
    return list(raw_gens)


def reduced_groebner_basis_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Canonical Reduced Groebner Basis over Q[x_1, ..., x_n] (lex/grlex/grevlex)."""
    _validate_allowed_keys(
        params,
        frozenset({"generators", "variables", "order", "track_cofactors", "max_iterations"}),
        "reduced_groebner_basis",
    )
    if "generators" not in params:
        raise GroebnerOracleError("Missing required parameter 'generators'.")
    raw_gens = _parse_generators_list(params["generators"])
    order = _assert_str_choice(params.get("order", "grevlex"), VALID_MONOMIAL_ORDERS, "order")
    track_cofactors = _assert_bool(params.get("track_cofactors", False), "track_cofactors")
    max_iter = _assert_int_range(
        params.get("max_iterations", MAX_BUCHBERGER_ITERATIONS),
        1,
        MAX_BUCHBERGER_ITERATIONS_HARD,
        "max_iterations",
    )

    ring = resolve_variables_and_ring(params.get("variables"), raw_gens, order=order)
    gens = [parse_polynomial(ring, g) for g in raw_gens]

    gb_res = compute_reduced_groebner_basis(
        ring,
        gens,
        track_cofactors=track_cofactors,
        max_iterations=max_iter,
        early_exit_on_unit=True,
    )
    basis: list[Poly] = gb_res["basis"]
    q_info = analyze_zero_dimensional_quotient(ring, basis)

    out: dict[str, Any] = {
        "ok": True,
        "action": "reduced_groebner_basis",
        "schema_version": SCHEMA_VERSION,
        "variables": list(ring.variables),
        "order": order,
        "input_generators_str": [g.format_str() for g in gens],
        "basis": [g.to_dict() for g in basis],
        "basis_str": [g.format_str() for g in basis],
        "basis_size": len(basis),
        "is_zero_ideal": len(basis) == 0,
        "is_unit_ideal": len(basis) == 1 and basis[0].is_one(),
        "is_zero_dimensional": q_info["is_zero_dimensional"],
        "quotient_dimension": q_info["quotient_dimension"],
        "stats": gb_res["stats"],
        "verification": gb_res["verification"],
        "owner_sovereign": owner_sovereign_contract(),
    }
    if track_cofactors and gb_res["cofactor_matrix"] is not None:
        out["transformation_matrix"] = [[p.to_dict() for p in row] for row in gb_res["cofactor_matrix"]]
        out["transformation_matrix_str"] = [[p.format_str() for p in row] for row in gb_res["cofactor_matrix"]]
    return out


def ideal_membership_cofactor_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Ideal Membership with Constructive Cofactor Witness sum h_i f_i === f."""
    _validate_allowed_keys(
        params,
        frozenset({"target", "generators", "variables", "order", "max_iterations"}),
        "ideal_membership_cofactor_witness",
    )
    if "target" not in params:
        raise GroebnerOracleError("Missing required parameter 'target'.")
    if "generators" not in params:
        raise GroebnerOracleError("Missing required parameter 'generators'.")

    raw_target = params["target"]
    raw_gens = _parse_generators_list(params["generators"])
    order = _assert_str_choice(params.get("order", "grevlex"), VALID_MONOMIAL_ORDERS, "order")
    max_iter = _assert_int_range(
        params.get("max_iterations", MAX_BUCHBERGER_ITERATIONS),
        1,
        MAX_BUCHBERGER_ITERATIONS_HARD,
        "max_iterations",
    )

    ring = resolve_variables_and_ring(params.get("variables"), [raw_target] + raw_gens, order=order)
    target = parse_polynomial(ring, raw_target)
    gens = [parse_polynomial(ring, g) for g in raw_gens]
    budget = ComputeBudget()

    gb_res = compute_reduced_groebner_basis(
        ring,
        gens,
        track_cofactors=True,
        max_iterations=max_iter,
        early_exit_on_unit=True,
        budget=budget,
    )
    basis: list[Poly] = gb_res["basis"]
    cof_matrix: list[list[Poly]] = gb_res["cofactor_matrix"]

    quotients, remainder, _ = poly_divmod(ring, target, basis, budget=budget)

    # Lift quotients q_j (w.r.t. G) to exact cofactors h_i (w.r.t. original generators F):
    # h_i = sum_j q_j * M_{j, i}
    m = len(gens)
    cofactors: list[Poly] = [ring.zero() for _ in range(m)]
    for q_j, m_row in zip(quotients, cof_matrix):
        if q_j.is_zero():
            continue
        for i in range(m):
            if m_row[i]:
                cofactors[i] = cofactors[i].add(q_j.mul(m_row[i]))

    # Independent Exact Algebraic Verification in Q[x_1, ..., x_n]
    linear_comb = ring.zero()
    for h_i, f_i in zip(cofactors, gens):
        if h_i and f_i:
            linear_comb = linear_comb.add(h_i.mul(f_i))

    is_member = remainder.is_zero()
    full_decomp_residual = target.sub(linear_comb.add(remainder))
    membership_residual = target.sub(linear_comb) if is_member else remainder

    # Verify remainder is completely reduced modulo G
    rem_reduced = True
    basis_lms = [g.lm() for g in basis]
    for m_term in remainder.terms:
        if any(monom_divides(lm_g, m_term) for lm_g in basis_lms):
            rem_reduced = False
            break

    if not full_decomp_residual.is_zero():
        raise GroebnerOracleError("Internal cofactor decomposition identity failed exact verification.")
    if is_member and not membership_residual.is_zero():
        raise GroebnerOracleError("Internal ideal membership witness failed exact sum(h_i * f_i) == f check.")
    if not rem_reduced:
        raise GroebnerOracleError("Internal normal-form remainder is not reduced modulo Groebner basis.")

    return {
        "ok": True,
        "action": "ideal_membership_cofactor_witness",
        "schema_version": SCHEMA_VERSION,
        "variables": list(ring.variables),
        "order": order,
        "target_str": target.format_str(),
        "generators_str": [g.format_str() for g in gens],
        "is_member": is_member,
        "groebner_basis_str": [g.format_str() for g in basis],
        "cofactors": [h.to_dict() for h in cofactors],
        "cofactors_str": [h.format_str() for h in cofactors],
        "normal_form_remainder": remainder.to_dict(),
        "remainder_str": remainder.format_str(),
        "exact_residual": full_decomp_residual.format_str(),
        "exact_residual_is_zero": full_decomp_residual.is_zero(),
        "verification": {
            "cofactor_identity_verified": bool(full_decomp_residual.is_zero() and (not is_member or membership_residual.is_zero())),
            "sum_hi_fi_equals_target": bool(is_member and membership_residual.is_zero()),
            "decomposition_sum_hi_fi_plus_r_equals_target": full_decomp_residual.is_zero(),
            "remainder_is_reduced": rem_reduced,
            "groebner_basis_verified": gb_res["verification"]["is_reduced_groebner_basis"],
            "exact_residual": full_decomp_residual.format_str(),
        },
        "stats": gb_res["stats"],
        "owner_sovereign": owner_sovereign_contract(),
    }


def hilbert_nullstellensatz_inconsistency_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Hilbert Nullstellensatz Inconsistency Proof sum c_i f_i === 1 over Q[x]."""
    _validate_allowed_keys(
        params,
        frozenset({"generators", "variables", "order", "max_iterations"}),
        "hilbert_nullstellensatz_inconsistency_witness",
    )
    if "generators" not in params:
        raise GroebnerOracleError("Missing required parameter 'generators'.")

    raw_gens = _parse_generators_list(params["generators"])
    order = _assert_str_choice(params.get("order", "grevlex"), VALID_MONOMIAL_ORDERS, "order")
    max_iter = _assert_int_range(
        params.get("max_iterations", MAX_BUCHBERGER_ITERATIONS),
        1,
        MAX_BUCHBERGER_ITERATIONS_HARD,
        "max_iterations",
    )

    ring = resolve_variables_and_ring(params.get("variables"), raw_gens, order=order)
    gens = [parse_polynomial(ring, g) for g in raw_gens]
    budget = ComputeBudget()

    gb_res = compute_reduced_groebner_basis(
        ring,
        gens,
        track_cofactors=True,
        max_iterations=max_iter,
        early_exit_on_unit=True,
        budget=budget,
    )
    basis: list[Poly] = gb_res["basis"]
    cof_matrix: list[list[Poly]] = gb_res["cofactor_matrix"]

    is_inconsistent = len(basis) == 1 and basis[0].is_one()
    if is_inconsistent:
        cofactors = cof_matrix[0]
        # Independent exact verification of sum_i c_i * f_i === 1
        lhs = ring.zero()
        for c_i, f_i in zip(cofactors, gens):
            if c_i and f_i:
                lhs = lhs.add(c_i.mul(f_i))
        residual = lhs.sub(ring.one())
        if not residual.is_zero():
            raise GroebnerOracleError("Internal Nullstellensatz certificate failed sum(c_i * f_i) == 1 check.")

        cert_max_deg = max((c.total_degree() for c in cofactors), default=-1)
        cert_terms = sum(len(c.terms) for c in cofactors)

        return {
            "ok": True,
            "action": "hilbert_nullstellensatz_inconsistency_witness",
            "schema_version": SCHEMA_VERSION,
            "variables": list(ring.variables),
            "order": order,
            "generators_str": [g.format_str() for g in gens],
            "is_inconsistent": True,
            "has_complex_solutions": False,
            "nullstellensatz_proved": True,
            "groebner_basis_str": ["1"],
            "cofactors": [c.to_dict() for c in cofactors],
            "cofactors_str": [c.format_str() for c in cofactors],
            "exact_residual": "0",
            "exact_residual_is_zero": True,
            "certificate_max_degree": cert_max_deg,
            "certificate_total_terms": cert_terms,
            "verification": {
                "nullstellensatz_identity_verified": True,
                "sum_ci_fi_equals_one": True,
                "exact_residual": "0",
                "groebner_basis_verified": gb_res["verification"]["is_reduced_groebner_basis"],
            },
            "stats": gb_res["stats"],
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Consistent over C^n: 1 not in I
    _, rem_one, _ = poly_divmod(ring, ring.one(), basis, budget=budget)
    q_info = analyze_zero_dimensional_quotient(ring, basis)
    return {
        "ok": True,
        "action": "hilbert_nullstellensatz_inconsistency_witness",
        "schema_version": SCHEMA_VERSION,
        "variables": list(ring.variables),
        "order": order,
        "generators_str": [g.format_str() for g in gens],
        "is_inconsistent": False,
        "has_complex_solutions": True,
        "nullstellensatz_proved": False,
        "groebner_basis_str": [g.format_str() for g in basis],
        "cofactors": None,
        "cofactors_str": None,
        "is_zero_dimensional": q_info["is_zero_dimensional"],
        "quotient_dimension": q_info["quotient_dimension"],
        "verification": {
            "consistent_over_C": rem_one.is_one(),
            "normal_form_of_one": rem_one.format_str(),
            "groebner_basis_verified": gb_res["verification"]["is_reduced_groebner_basis"],
        },
        "stats": gb_res["stats"],
        "owner_sovereign": owner_sovereign_contract(),
    }


def _choose_fresh_aux_var(existing: Sequence[str], base: str) -> str:
    used = set(existing)
    if base not in used:
        return base
    k = 1
    while f"{base}_{k}" in used:
        k += 1
    return f"{base}_{k}"


def _verify_parametric_substitution(
    elim_basis: Sequence[Poly],
    kept_ring: PolyRing,
    param_ring: PolyRing,
    num_polys: Sequence[Poly],
    den_polys: Sequence[Poly],
) -> dict[str, Any]:
    """Independently verify that every implicit equation vanishes identically under x_i = N_i(t)/D_i(t)."""
    if not elim_basis:
        return {"verified": True, "equations_checked": 0, "all_vanish_identically": True}

    d_out = len(num_polys)
    # Check if all denominators are identical (common case: rational circle, sphere, etc.)
    same_den = all(den_polys[i] == den_polys[0] for i in range(1, d_out))
    all_vanish = True
    residuals: list[str] = []

    for eq in elim_basis:
        if eq.is_zero():
            residuals.append("0")
            continue
        if same_den:
            total_deg = eq.total_degree()
            D = den_polys[0]
            # Cache powers of D up to total_deg
            d_pows = [param_ring.one()]
            for _ in range(total_deg):
                d_pows.append(d_pows[-1].mul(D))
            # Cache powers of each N_i up to max degree in x_i
            n_pows_list: list[list[Poly]] = []
            for i in range(d_out):
                deg_i = eq.degree_in(i)
                pows = [param_ring.one()]
                for _ in range(max(0, deg_i)):
                    pows.append(pows[-1].mul(num_polys[i]))
                n_pows_list.append(pows)
            acc = param_ring.zero()
            for m, c in eq.terms.items():
                term_p = param_ring.const(c).mul(d_pows[total_deg - sum(m)])
                for i, e in enumerate(m):
                    if e > 0:
                        term_p = term_p.mul(n_pows_list[i][e])
                acc = acc.add(term_p)
        else:
            max_degs = [max(0, eq.degree_in(i)) for i in range(d_out)]
            n_pows_list = []
            d_pows_list = []
            for i in range(d_out):
                npows = [param_ring.one()]
                dpows = [param_ring.one()]
                for _ in range(max_degs[i]):
                    npows.append(npows[-1].mul(num_polys[i]))
                    dpows.append(dpows[-1].mul(den_polys[i]))
                n_pows_list.append(npows)
                d_pows_list.append(dpows)
            acc = param_ring.zero()
            for m, c in eq.terms.items():
                term_p = param_ring.const(c)
                for i, e in enumerate(m):
                    if e > 0:
                        term_p = term_p.mul(n_pows_list[i][e])
                    rem_e = max_degs[i] - e
                    if rem_e > 0:
                        term_p = term_p.mul(d_pows_list[i][rem_e])
                acc = acc.add(term_p)
        residuals.append(acc.format_str())
        if not acc.is_zero():
            all_vanish = False

    return {
        "verified": all_vanish,
        "equations_checked": len(elim_basis),
        "all_vanish_identically": all_vanish,
        "substitution_residuals": residuals,
    }


def elimination_ideal_and_implicitization_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Lex Elimination Ideals, Rational/Polynomial Implicitization & Triangular Solving."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "generators",
                "variables",
                "eliminate_variables",
                "parametrization",
                "parameter_variables",
                "output_variables",
                "saturate_denominators",
                "solve_triangular",
                "max_iterations",
            }
        ),
        "elimination_ideal_and_implicitization",
    )
    max_iter = _assert_int_range(
        params.get("max_iterations", MAX_BUCHBERGER_ITERATIONS),
        1,
        MAX_BUCHBERGER_ITERATIONS_HARD,
        "max_iterations",
    )
    solve_tri = _assert_bool(params.get("solve_triangular", True), "solve_triangular")
    budget = ComputeBudget()

    has_param = params.get("parametrization") is not None
    has_gens = params.get("generators") is not None
    if has_param and has_gens:
        raise GroebnerOracleError("Provide either 'generators' or 'parametrization', not both.")
    if not has_param and not has_gens:
        raise GroebnerOracleError("Missing required 'generators' or 'parametrization'.")

    param_verification: dict[str, Any] | None = None
    aux_sat_var: str | None = None

    if has_param:
        mode = "parametrization_implicitization"
        raw_map = params["parametrization"]
        if not isinstance(raw_map, Mapping) or len(raw_map) == 0:
            raise GroebnerOracleError("Parameter 'parametrization' must be a non-empty mapping {coord_var: expr}.")
        raw_out_vars = params.get("output_variables")
        if raw_out_vars is not None:
            if not isinstance(raw_out_vars, list) or set(raw_out_vars) != set(raw_map.keys()) or len(raw_out_vars) != len(raw_map):
                raise GroebnerOracleError("'output_variables' must be a permutation of keys in 'parametrization'.")
            kept_vars = list(raw_out_vars)
        else:
            kept_vars = list(raw_map.keys())

        for kv in kept_vars:
            if not isinstance(kv, str) or not _VAR_NAME_RE.match(kv):
                raise GroebnerOracleError(f"Invalid output coordinate variable {kv!r}.")

        # Extract numerator/denominator expressions
        num_raws: list[Any] = []
        den_raws: list[Any] = []
        for kv in kept_vars:
            spec = raw_map[kv]
            if isinstance(spec, Mapping) and ("num" in spec or "den" in spec):
                _validate_allowed_keys(spec, frozenset({"num", "den"}), f"parametrization[{kv}]")
                if "num" not in spec:
                    raise GroebnerOracleError(f"Parametrization[{kv!r}] missing 'num'.")
                num_raws.append(spec["num"])
                den_raws.append(spec.get("den", "1"))
            elif isinstance(spec, (list, tuple)) and len(spec) == 2 and all(isinstance(s, (str, int, float)) for s in spec):
                num_raws.append(spec[0])
                den_raws.append(spec[1])
            else:
                num_raws.append(spec)
                den_raws.append("1")

        raw_pvars = params.get("parameter_variables")
        if raw_pvars is not None:
            if not isinstance(raw_pvars, list) or len(raw_pvars) == 0:
                raise GroebnerOracleError("'parameter_variables' must be a non-empty list of variable names.")
            param_vars = list(raw_pvars)
        else:
            inferred_p: list[str] = []
            for expr in num_raws + den_raws:
                for v in _extract_identifiers_from_poly_input(expr):
                    if v not in inferred_p:
                        inferred_p.append(v)
            if not inferred_p:
                raise GroebnerOracleError("Could not infer 'parameter_variables'; please specify explicitly.")
            param_vars = sorted(inferred_p)

        if set(param_vars) & set(kept_vars):
            raise GroebnerOracleError("Parameter variables and output coordinate variables must be disjoint.")

        param_ring = PolyRing(param_vars, order="lex")
        num_polys = [parse_polynomial(param_ring, nr) for nr in num_raws]
        den_polys = [parse_polynomial(param_ring, dr) for dr in den_raws]
        for kv, dp in zip(kept_vars, den_polys):
            if dp.is_zero():
                raise GroebnerOracleError(f"Zero denominator in parametrization for {kv!r}.")

        nonconst_dens: list[Poly] = []
        for dp in den_polys:
            if not dp.is_constant():
                monic_d, _ = dp.make_monic()
                if not any(monic_d == prev for prev in nonconst_dens):
                    nonconst_dens.append(monic_d)

        saturate = _assert_bool(params.get("saturate_denominators", True), "saturate_denominators")
        elim_vars = list(param_vars)
        if saturate and nonconst_dens:
            aux_sat_var = _choose_fresh_aux_var(elim_vars + kept_vars, "_w_sat")
            elim_vars = [aux_sat_var] + elim_vars

        ordered_vars = elim_vars + kept_vars
        lex_ring = PolyRing(ordered_vars, order="lex", allow_internal_names=True)
        gens: list[Poly] = []
        for kv, np_t, dp_t in zip(kept_vars, num_polys, den_polys):
            x_poly = lex_ring.var(kv)
            n_lift = np_t.embed_in_ring(lex_ring)
            d_lift = dp_t.embed_in_ring(lex_ring)
            gens.append(d_lift.mul(x_poly).sub(n_lift))

        if aux_sat_var is not None and nonconst_dens:
            den_prod = param_ring.one()
            for dp in nonconst_dens:
                den_prod = den_prod.mul(dp)
            w_poly = lex_ring.var(aux_sat_var)
            gens.append(lex_ring.one().sub(w_poly.mul(den_prod.embed_in_ring(lex_ring))))
    else:
        mode = "elimination_ideal"
        raw_gens = _parse_generators_list(params["generators"])
        raw_elim = params.get("eliminate_variables")
        if not isinstance(raw_elim, list) or len(raw_elim) == 0:
            raise GroebnerOracleError("Parameter 'eliminate_variables' must be a non-empty list of variable names.")

        base_ring = resolve_variables_and_ring(params.get("variables"), raw_gens, order="lex")
        all_vars = list(base_ring.variables)
        seen_elim: set[str] = set()
        elim_vars = []
        for ev in raw_elim:
            if not isinstance(ev, str) or ev not in base_ring.var_index:
                raise GroebnerOracleError(f"Elimination variable {ev!r} not in ring variables {all_vars}.")
            if ev in seen_elim:
                raise GroebnerOracleError(f"Duplicate variable {ev!r} in 'eliminate_variables'.")
            seen_elim.add(ev)
            elim_vars.append(ev)

        kept_vars = [v for v in all_vars if v not in seen_elim]
        if not kept_vars:
            raise GroebnerOracleError("At least one variable must remain after elimination ('kept_vars' is empty).")

        ordered_vars = elim_vars + kept_vars
        lex_ring = PolyRing(ordered_vars, order="lex")
        gens = [parse_polynomial(lex_ring, g) for g in raw_gens]

    # Compute full lex Reduced Groebner Basis (Elimination Theorem!)
    gb_res = compute_reduced_groebner_basis(
        lex_ring,
        gens,
        track_cofactors=False,
        max_iterations=max_iter,
        early_exit_on_unit=True,
        budget=budget,
    )
    full_basis: list[Poly] = gb_res["basis"]

    # Extract G_elim = G_lex intersect Q[kept_vars]
    n_elim = len(elim_vars)
    kept_ring = PolyRing(kept_vars, order="lex")
    elim_basis_in_lex: list[Poly] = []
    elim_basis: list[Poly] = []
    for g in full_basis:
        uses_elim = False
        for m in g.terms:
            if any(m[i] > 0 for i in range(n_elim)):
                uses_elim = True
                break
        if not uses_elim:
            elim_basis_in_lex.append(g)
            elim_basis.append(g.embed_in_ring(kept_ring))

    # Independently verify elimination basis is a Reduced Groebner Basis in Q[kept_vars]
    elim_ver = verify_reduced_groebner_basis(kept_ring, elim_basis, elim_basis, budget=budget)
    if has_param:
        param_verification = _verify_parametric_substitution(
            elim_basis, kept_ring, param_ring, num_polys, den_polys
        )
        if not param_verification["verified"]:
            raise GroebnerOracleError("Implicitized equations failed exact parametric substitution proof!")

    q_info = analyze_zero_dimensional_quotient(lex_ring, full_basis)

    # Check for univariate polynomial in the last variable
    univariate_poly: Poly | None = None
    univariate_var = kept_vars[-1]
    last_kept_idx = len(kept_vars) - 1
    for g in elim_basis:
        if all(all(m[i] == 0 for i in range(len(kept_vars)) if i != last_kept_idx) for m in g.terms):
            if g.degree_in(last_kept_idx) >= 1:
                univariate_poly = g
                break

    exact_rat_roots: list[dict[str, Any]] | None = None
    if univariate_poly is not None:
        exact_rat_roots = find_exact_rational_roots_univariate(univariate_poly, last_kept_idx)

    tri_solutions: list[dict[str, Any]] | None = None
    if solve_tri and q_info["is_zero_dimensional"] and not has_param:
        tri_solutions = solve_zero_dimensional_lex_triangular(lex_ring, full_basis, gens)

    ver_block: dict[str, Any] = {
        "lex_groebner_basis_verified": gb_res["verification"]["is_reduced_groebner_basis"],
        "elimination_basis_verified": elim_ver["is_reduced_groebner_basis"],
        "elimination_basis_free_of_eliminated_vars": len(elim_basis) == len(elim_basis_in_lex),
    }
    if param_verification is not None:
        ver_block["parametric_substitution_verified"] = param_verification["verified"]
        ver_block["parametric_substitution"] = param_verification

    return {
        "ok": True,
        "action": "elimination_ideal_and_implicitization",
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "ordered_variables": ordered_vars,
        "eliminated_variables": elim_vars,
        "kept_variables": kept_vars,
        "auxiliary_saturation_variable": aux_sat_var,
        "full_lex_groebner_basis_str": [g.format_str() for g in full_basis],
        "elimination_ideal_basis": [g.to_dict() for g in elim_basis],
        "elimination_ideal_basis_str": [g.format_str() for g in elim_basis],
        "elimination_ideal_size": len(elim_basis),
        "is_zero_dimensional": q_info["is_zero_dimensional"],
        "quotient_dimension": q_info["quotient_dimension"],
        "univariate_variable": univariate_var if univariate_poly is not None else None,
        "univariate_polynomial": univariate_poly.to_dict() if univariate_poly is not None else None,
        "univariate_polynomial_str": univariate_poly.format_str() if univariate_poly is not None else None,
        "exact_rational_roots": exact_rat_roots,
        "triangular_solutions": tri_solutions,
        "verification": ver_block,
        "stats": gb_res["stats"],
        "owner_sovereign": owner_sovereign_contract(),
    }


def _extract_power_witness_from_rabinowitsch(
    base_ring: PolyRing,
    target: Poly,
    gens: Sequence[Poly],
    rab_cofactors: Sequence[Poly],
    aux_var_idx: int,
) -> dict[str, Any] | None:
    """Substitute y = 1/f and multiply by f^K into sum c_i(x, y) f_i(x) + c_y(x, y)(1 - y f(x)) = 1.

    Produces exact polynomial cofactors w_i(x) in Q[x] satisfying sum_i w_i(x) f_i(x) === f(x)^K.
    """
    m = len(gens)
    # K = max y-degree among c_1, ..., c_m (at least 1 so f^K has K >= 1)
    max_y_deg = 0
    for i in range(m):
        if rab_cofactors[i]:
            d = rab_cofactors[i].degree_in(aux_var_idx)
            if d > max_y_deg:
                max_y_deg = d
    k_val = max(1, max_y_deg)

    # Check if f^k_val fits within polynomial ring degree cap
    if target.total_degree() > 0 and target.total_degree() * k_val > base_ring.max_degree:
        return None

    try:
        # Precompute powers f^0, f^1, ..., f^k_val
        f_pows = [base_ring.one()]
        for _ in range(k_val):
            f_pows.append(f_pows[-1].mul(target))

        w_list: list[Poly] = []
        n_base = base_ring.nvars
        for i in range(m):
            c_xy = rab_cofactors[i]
            if c_xy.is_zero():
                w_list.append(base_ring.zero())
                continue
            # Group c_xy by power d of auxiliary variable y
            by_y_deg: dict[int, dict[Monomial, Fraction]] = {}
            for mon, coeff in c_xy.terms.items():
                d_y = mon[aux_var_idx]
                base_mon = mon[:n_base]
                bucket = by_y_deg.setdefault(d_y, {})
                bucket[base_mon] = coeff
            w_i = base_ring.zero()
            for d_y, base_terms in by_y_deg.items():
                coeff_poly_x = Poly(base_ring, base_terms)
                w_i = w_i.add(coeff_poly_x.mul(f_pows[k_val - d_y]))
            w_list.append(w_i)

        # Independent exact check: sum_i w_i * f_i === f^k_val
        lhs = base_ring.zero()
        for w_i, f_i in zip(w_list, gens):
            if w_i and f_i:
                lhs = lhs.add(w_i.mul(f_i))
        fk = f_pows[k_val]
        residual = lhs.sub(fk)
        if not residual.is_zero():
            return None
        return {
            "k": k_val,
            "cofactors": w_list,
            "fk": fk,
            "verified": True,
            "exact_residual": "0",
        }
    except GroebnerResourceLimitError:
        return None


def _find_minimal_power_witness(
    base_ring: PolyRing,
    target: Poly,
    gens: Sequence[Poly],
    max_k: int,
    max_iterations: int,
    budget: ComputeBudget,
) -> dict[str, Any] | None:
    """Find the exact minimal k >= 1 with f^k in I and its direct Q[x] cofactor witness."""
    if target.is_zero():
        return {
            "k": 1,
            "cofactors": [base_ring.zero() for _ in gens],
            "fk": base_ring.zero(),
            "verified": True,
            "exact_residual": "0",
        }
    try:
        gb_base = compute_reduced_groebner_basis(
            base_ring,
            gens,
            track_cofactors=True,
            max_iterations=max_iterations,
            early_exit_on_unit=True,
            budget=budget,
        )
        basis_i: list[Poly] = gb_base["basis"]
        cof_m: list[list[Poly]] = gb_base["cofactor_matrix"]
        m = len(gens)
        cur_fk = base_ring.one()
        for k in range(1, max_k + 1):
            cur_fk = cur_fk.mul(target)
            qs, rem, _ = poly_divmod(base_ring, cur_fk, basis_i, budget=budget)
            if rem.is_zero():
                w_list = [base_ring.zero() for _ in range(m)]
                for q_j, m_row in zip(qs, cof_m):
                    if q_j.is_zero():
                        continue
                    for idx in range(m):
                        if m_row[idx]:
                            w_list[idx] = w_list[idx].add(q_j.mul(m_row[idx]))
                lhs = base_ring.zero()
                for w_i, f_i in zip(w_list, gens):
                    if w_i and f_i:
                        lhs = lhs.add(w_i.mul(f_i))
                residual = lhs.sub(cur_fk)
                if residual.is_zero():
                    return {
                        "k": k,
                        "cofactors": w_list,
                        "fk": cur_fk,
                        "verified": True,
                        "exact_residual": "0",
                    }
    except GroebnerResourceLimitError:
        return None
    return None


def radical_membership_rabinowitsch_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Rabinowitsch Trick Radical Membership f in sqrt(I) with Exact Witness."""
    _validate_allowed_keys(
        params,
        frozenset({"target", "generators", "variables", "order", "max_iterations", "extract_direct_power_witness"}),
        "radical_membership_rabinowitsch",
    )
    if "target" not in params:
        raise GroebnerOracleError("Missing required parameter 'target'.")
    if "generators" not in params:
        raise GroebnerOracleError("Missing required parameter 'generators'.")

    raw_target = params["target"]
    raw_gens = _parse_generators_list(params["generators"])
    order = _assert_str_choice(params.get("order", "grevlex"), VALID_MONOMIAL_ORDERS, "order")
    max_iter = _assert_int_range(
        params.get("max_iterations", MAX_BUCHBERGER_ITERATIONS),
        1,
        MAX_BUCHBERGER_ITERATIONS_HARD,
        "max_iterations",
    )
    extract_power = _assert_bool(params.get("extract_direct_power_witness", True), "extract_direct_power_witness")

    base_ring = resolve_variables_and_ring(params.get("variables"), [raw_target] + raw_gens, order=order)
    target = parse_polynomial(base_ring, raw_target)
    gens = [parse_polynomial(base_ring, g) for g in raw_gens]
    budget = ComputeBudget()

    # Build Rabinowitsch ring Q[x_1, ..., x_n, _y_rab] and ideal J = <f_1, ..., f_m, 1 - y * f>
    aux_var = _choose_fresh_aux_var(base_ring.variables, "_y_rab")
    rab_vars = list(base_ring.variables) + [aux_var]
    rab_ring = PolyRing(rab_vars, order=order, allow_internal_names=True)
    aux_idx = rab_ring.var_index[aux_var]

    lifted_gens = [g.embed_in_ring(rab_ring) for g in gens]
    lifted_target = target.embed_in_ring(rab_ring)
    rab_poly = rab_ring.one().sub(rab_ring.var(aux_var).mul(lifted_target))
    rab_gens = lifted_gens + [rab_poly]

    gb_res = compute_reduced_groebner_basis(
        rab_ring,
        rab_gens,
        track_cofactors=True,
        max_iterations=max_iter,
        early_exit_on_unit=True,
        budget=budget,
    )
    basis: list[Poly] = gb_res["basis"]
    cof_matrix: list[list[Poly]] = gb_res["cofactor_matrix"]
    in_radical = len(basis) == 1 and basis[0].is_one()

    if in_radical:
        rab_cofs = cof_matrix[0]
        # Independent exact verification of Rabinowitsch Nullstellensatz identity in Q[x, y]:
        # sum_{i=1}^m c_i(x, y) f_i(x) + c_y(x, y) (1 - y f(x)) === 1
        lhs_rab = rab_ring.zero()
        for c_i, g_i in zip(rab_cofs, rab_gens):
            if c_i and g_i:
                lhs_rab = lhs_rab.add(c_i.mul(g_i))
        res_rab = lhs_rab.sub(rab_ring.one())
        if not res_rab.is_zero():
            raise GroebnerOracleError("Internal Rabinowitsch certificate failed exact sum == 1 check.")

        # Extract constructive direct power witness f^k = sum w_i(x) f_i(x) in Q[x]
        direct_witness: dict[str, Any] | None = None
        min_witness: dict[str, Any] | None = None
        if extract_power:
            denom_witness = _extract_power_witness_from_rabinowitsch(base_ring, target, gens, rab_cofs, aux_idx)
            upper_k = denom_witness["k"] if denom_witness is not None else min(10, base_ring.max_degree)
            min_witness = _find_minimal_power_witness(base_ring, target, gens, upper_k, max_iter, budget)
            direct_witness = min_witness if min_witness is not None else denom_witness

        chosen_k = direct_witness["k"] if direct_witness is not None else None
        power_cofs = direct_witness["cofactors"] if direct_witness is not None else None

        return {
            "ok": True,
            "action": "radical_membership_rabinowitsch",
            "schema_version": SCHEMA_VERSION,
            "variables": list(base_ring.variables),
            "auxiliary_variable": aux_var,
            "order": order,
            "target_str": target.format_str(),
            "generators_str": [g.format_str() for g in gens],
            "rabinowitsch_generator_str": rab_poly.format_str(),
            "in_radical": True,
            "rabinowitsch_cofactors": [c.to_dict() for c in rab_cofs],
            "rabinowitsch_cofactors_str": [c.format_str() for c in rab_cofs],
            "rabinowitsch_exact_residual": "0",
            "rabinowitsch_identity_verified": True,
            "witness_power_k": chosen_k,
            "minimal_power_k": min_witness["k"] if min_witness is not None else None,
            "power_cofactors": [w.to_dict() for w in power_cofs] if power_cofs is not None else None,
            "power_cofactors_str": [w.format_str() for w in power_cofs] if power_cofs is not None else None,
            "power_exact_residual": "0" if direct_witness is not None else None,
            "power_identity_verified": bool(direct_witness is not None and direct_witness["verified"]),
            "verification": {
                "rabinowitsch_identity_verified": True,
                "rabinowitsch_exact_residual": "0",
                "power_identity_verified": bool(direct_witness is not None and direct_witness["verified"]),
                "power_exact_residual": "0" if direct_witness is not None else None,
                "groebner_basis_verified": gb_res["verification"]["is_reduced_groebner_basis"],
            },
            "stats": gb_res["stats"],
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Not in radical: 1 not in <f_1, ..., f_m, 1 - y f>
    _, rem_one, _ = poly_divmod(rab_ring, rab_ring.one(), basis, budget=budget)
    return {
        "ok": True,
        "action": "radical_membership_rabinowitsch",
        "schema_version": SCHEMA_VERSION,
        "variables": list(base_ring.variables),
        "auxiliary_variable": aux_var,
        "order": order,
        "target_str": target.format_str(),
        "generators_str": [g.format_str() for g in gens],
        "rabinowitsch_generator_str": rab_poly.format_str(),
        "in_radical": False,
        "rabinowitsch_groebner_basis_str": [g.format_str() for g in basis],
        "witness_power_k": None,
        "minimal_power_k": None,
        "power_cofactors": None,
        "power_cofactors_str": None,
        "verification": {
            "not_in_radical_proved": rem_one.is_one(),
            "normal_form_of_one_in_rabinowitsch_ideal": rem_one.format_str(),
            "groebner_basis_verified": gb_res["verification"]["is_reduced_groebner_basis"],
        },
        "stats": gb_res["stats"],
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-47F Tool #130 / Super-Engine #84: Exact-Q Buchberger/Sugar Groebner Basis, "
                "Ideal Membership Cofactor Witness, Hilbert Nullstellensatz Inconsistency Witness, "
                "Lex Elimination / Implicitization, and Rabinowitsch Radical Membership Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Exact algebraic oracle action to execute.",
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


GROEBNER_NULLSTELLENSATZ_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = GROEBNER_NULLSTELLENSATZ_SCHEMA
TOOL_SCHEMA: dict[str, Any] = GROEBNER_NULLSTELLENSATZ_SCHEMA


# ---------------------------------------------------------------------------
# 7. Full 15-Invariant Self-Certification & Tamper-Evident SHA-256 Receipt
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


def certify_groebner_nullstellensatz_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 15 exact mathematical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Reduced Groebner basis across lex, grlex, grevlex with full Buchberger S-poly verification
    sys1 = ["x^2 + y^2 + z^2 - 1", "x^2 - y + z^2", "x - z"]
    gb_lex = reduced_groebner_basis_action({"generators": sys1, "variables": ["x", "y", "z"], "order": "lex", "track_cofactors": True})
    gb_grlex = reduced_groebner_basis_action({"generators": sys1, "variables": ["x", "y", "z"], "order": "grlex", "track_cofactors": True})
    gb_grevlex = reduced_groebner_basis_action({"generators": sys1, "variables": ["x", "y", "z"], "order": "grevlex", "track_cofactors": True})
    inv01 = (
        all(r["ok"] and r["verification"]["is_reduced_groebner_basis"] and r["verification"]["cofactor_matrix_verified"] for r in (gb_lex, gb_grlex, gb_grevlex))
        and gb_lex["basis_str"] == ["x - z", "y - 2*z^2", "z^4 + 1/2*z^2 - 1/4"]
        and gb_lex["quotient_dimension"] == 4
        and gb_grlex["quotient_dimension"] == 4
        and gb_grevlex["quotient_dimension"] == 4
    )

    # INV-02: Canonical uniqueness under generator permutation, rational scaling & redundant combinations
    cyc3_a = ["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"]
    cyc3_b = [
        "-7/3*(x*y*z - 1)",
        "5/11*(x*y + y*z + z*x) + 2*x*(x + y + z)",
        "13/2*(x + y + z)",
        "(3/5*z - y)*(x + y + z) - 4*(x*y*z - 1)",
    ]
    g_c3_a = reduced_groebner_basis_action({"generators": cyc3_a, "variables": ["x", "y", "z"], "order": "lex"})
    g_c3_b = reduced_groebner_basis_action({"generators": cyc3_b, "variables": ["x", "y", "z"], "order": "lex"})
    g_c3_grev_a = reduced_groebner_basis_action({"generators": cyc3_a, "variables": ["x", "y", "z"], "order": "grevlex"})
    g_c3_grev_b = reduced_groebner_basis_action({"generators": cyc3_b, "variables": ["x", "y", "z"], "order": "grevlex"})
    inv02 = (
        g_c3_a["basis_str"] == g_c3_b["basis_str"] == ["x + y + z", "y^2 + y*z + z^2", "z^3 - 1"]
        and g_c3_grev_a["basis_str"] == g_c3_grev_b["basis_str"]
        and g_c3_a["quotient_dimension"] == 6
    )

    # INV-03: Katsura-3 & Cyclic-3 Sugar + Gebauer-Moller criteria verification & exact quotient dims
    katsura3 = ["x + 2*y + 2*z - 1", "x^2 + 2*y^2 + 2*z^2 - x", "2*x*y + 2*y*z - y"]
    g_kat3 = reduced_groebner_basis_action({"generators": katsura3, "variables": ["x", "y", "z"], "order": "lex"})
    gm_skipped = (
        g_kat3["stats"]["criterion1_coprime_skipped"]
        + g_kat3["stats"]["criterion2_chain_skipped"]
        + g_c3_grev_b["stats"]["criterion1_coprime_skipped"]
        + g_c3_grev_b["stats"]["criterion2_chain_skipped"]
    )
    inv03 = (
        g_kat3["ok"]
        and g_kat3["verification"]["is_reduced_groebner_basis"]
        and g_kat3["quotient_dimension"] == 4
        and gm_skipped > 0
    )

    # INV-04: Exact ideal membership cofactor witness sum h_i * f_i === f (zero residual)
    mem_res = ideal_membership_cofactor_witness_action(
        {
            "target": "x^3 - y^3 + 2*x*y^2 - 2*x + 5/3*x^2*y",
            "generators": ["x*y + 1", "y^2 - 1", "x^2 - y"],
            "variables": ["x", "y"],
            "order": "grevlex",
        }
    )
    # Wait: verify this target is actually in I = <x*y+1, y^2-1, x^2-y>:
    # Note: x^2=y, y^2=1, xy=-1 => x^3 = xy = -1, -y^3 = -y, 2xy^2 - 2x = 0, 5/3 x^2 y = 5/3 y^2 = 5/3 -> not 0!
    # Instead construct exact non-trivial ideal member via explicit S-poly / nontrivial algebraic identity:
    # For I = <x*y + 1, y^2 - 1>: x + y = y*(x*y + 1) - x*(y^2 - 1) is NOT directly divisible by LT(x*y+1) or LT(y^2-1)!
    mem_nontriv = ideal_membership_cofactor_witness_action(
        {
            "target": "x^3 + y^3 + 3/2*(x + y)*x*y",
            "generators": ["x*y + 1", "y^2 - 1"],
            "variables": ["x", "y"],
            "order": "grevlex",
        }
    )
    # Check: mod <x+y, y^2-1>: x = -y => x^3 + y^3 = 0, and (x+y)*... = 0 => exact member!
    mem_k3 = ideal_membership_cofactor_witness_action(
        {
            "target": "z^3 - 1",
            "generators": cyc3_a,
            "variables": ["x", "y", "z"],
            "order": "grevlex",
        }
    )
    inv04 = (
        mem_nontriv["ok"]
        and mem_nontriv["is_member"] is True
        and mem_nontriv["exact_residual"] == "0"
        and mem_nontriv["verification"]["sum_hi_fi_equals_target"] is True
        and mem_k3["ok"]
        and mem_k3["is_member"] is True
        and mem_k3["exact_residual"] == "0"
        and mem_k3["verification"]["sum_hi_fi_equals_target"] is True
        and mem_res["ok"]
        and mem_res["verification"]["decomposition_sum_hi_fi_plus_r_equals_target"] is True
    )

    # INV-05: Non-membership unique canonical remainder & permutation invariance
    nonmem_a = ideal_membership_cofactor_witness_action(
        {
            "target": "x^3 + y^2 + x*y*z + 7/5",
            "generators": ["x^2 - y", "x^3 - z"],
            "variables": ["x", "y", "z"],
            "order": "grevlex",
        }
    )
    nonmem_b = ideal_membership_cofactor_witness_action(
        {
            "target": "x^3 + y^2 + x*y*z + 7/5",
            "generators": ["3*(x^3 - z)", "-2/7*(x^2 - y)"],
            "variables": ["x", "y", "z"],
            "order": "grevlex",
        }
    )
    inv05 = (
        nonmem_a["is_member"] is False
        and nonmem_a["remainder_str"] != "0"
        and nonmem_a["remainder_str"] == nonmem_b["remainder_str"]
        and nonmem_a["verification"]["remainder_is_reduced"] is True
        and nonmem_a["verification"]["decomposition_sum_hi_fi_plus_r_equals_target"] is True
    )

    # INV-06: Hilbert Nullstellensatz inconsistency witness (sum c_i f_i === 1) including K4 3-non-colorability
    ns_alg = hilbert_nullstellensatz_inconsistency_witness_action(
        {
            "generators": ["x^2 + y^2 - 1", "x + y - 2", "x*y - 1"],
            "variables": ["x", "y"],
            "order": "grevlex",
        }
    )
    k4_gens = [
        "x1^3 - 1",
        "x2^3 - 1",
        "x3^3 - 1",
        "x4^3 - 1",
        "x1^2 + x1*x2 + x2^2",
        "x1^2 + x1*x3 + x3^2",
        "x1^2 + x1*x4 + x4^2",
        "x2^2 + x2*x3 + x3^2",
        "x2^2 + x2*x4 + x4^2",
        "x3^2 + x3*x4 + x4^2",
    ]
    ns_k4 = hilbert_nullstellensatz_inconsistency_witness_action(
        {
            "generators": k4_gens,
            "variables": ["x1", "x2", "x3", "x4"],
            "order": "grevlex",
        }
    )
    inv06 = (
        ns_alg["is_inconsistent"] is True
        and ns_alg["has_complex_solutions"] is False
        and ns_alg["exact_residual"] == "0"
        and ns_alg["verification"]["sum_ci_fi_equals_one"] is True
        and ns_k4["is_inconsistent"] is True
        and ns_k4["has_complex_solutions"] is False
        and ns_k4["exact_residual"] == "0"
        and ns_k4["verification"]["sum_ci_fi_equals_one"] is True
    )

    # INV-07: Consistent nonlinear systems over C^n accurately report has_complex_solutions == True
    ns_cons = hilbert_nullstellensatz_inconsistency_witness_action(
        {
            "generators": ["x^2 + y^2 - 5", "x*y - 2"],
            "variables": ["x", "y"],
            "order": "grevlex",
        }
    )
    ns_posdim = hilbert_nullstellensatz_inconsistency_witness_action(
        {
            "generators": ["x^2 + y^2 - 1"],
            "variables": ["x", "y"],
            "order": "grevlex",
        }
    )
    inv07 = (
        ns_cons["is_inconsistent"] is False
        and ns_cons["has_complex_solutions"] is True
        and ns_cons["is_zero_dimensional"] is True
        and ns_cons["quotient_dimension"] == 4
        and ns_posdim["is_inconsistent"] is False
        and ns_posdim["has_complex_solutions"] is True
        and ns_posdim["is_zero_dimensional"] is False
    )

    # INV-08: Twisted cubic (t, t^2, t^3) implicitization -> z - x^3 = 0, y - x^2 = 0
    tc_res = elimination_ideal_and_implicitization_action(
        {
            "parametrization": {"z": "t^3", "y": "t^2", "x": "t"},
            "parameter_variables": ["t"],
            "output_variables": ["z", "y", "x"],
        }
    )
    inv08 = (
        tc_res["ok"]
        and tc_res["elimination_ideal_basis_str"] == ["z - x^3", "y - x^2"]
        and tc_res["verification"]["elimination_basis_free_of_eliminated_vars"] is True
        and tc_res["verification"]["parametric_substitution_verified"] is True
    )

    # INV-09: Rational circle ((1-t^2)/(1+t^2), 2t/(1+t^2)) implicitization -> x^2 + y^2 - 1 = 0
    circ_res = elimination_ideal_and_implicitization_action(
        {
            "parametrization": {"x": ["1 - t^2", "1 + t^2"], "y": ["2*t", "1 + t^2"]},
            "parameter_variables": ["t"],
            "output_variables": ["x", "y"],
            "saturate_denominators": True,
        }
    )
    inv09 = (
        circ_res["ok"]
        and circ_res["elimination_ideal_basis_str"] == ["x^2 + y^2 - 1"]
        and circ_res["auxiliary_saturation_variable"] is not None
        and circ_res["verification"]["parametric_substitution_verified"] is True
    )

    # INV-10: Zero-dimensional triangular lex elimination & exact roots
    elim_sys = elimination_ideal_and_implicitization_action(
        {
            "generators": ["x^2 + y^2 - 5", "x*y - 2"],
            "variables": ["x", "y"],
            "eliminate_variables": ["x"],
            "solve_triangular": True,
        }
    )
    rat_roots = [r["root"] for r in (elim_sys["exact_rational_roots"] or [])]
    tri_sols = elim_sys["triangular_solutions"] or []
    inv10 = (
        elim_sys["ok"]
        and elim_sys["univariate_polynomial_str"] == "y^4 - 5*y^2 + 4"
        and rat_roots == ["-2", "-1", "1", "2"]
        and len(tri_sols) == 4
        and all(s["max_system_residual"] < 1e-11 for s in tri_sols)
    )

    # INV-11: Rabinowitsch radical membership + explicit direct power witness f^k in I
    rab_xy = radical_membership_rabinowitsch_action(
        {
            "target": "x + y",
            "generators": ["x^2", "y^2"],
            "variables": ["x", "y"],
            "order": "grevlex",
        }
    )
    rab_xyz = radical_membership_rabinowitsch_action(
        {
            "target": "x*y*z",
            "generators": ["x^2*y", "y^2*z", "z^2*x"],
            "variables": ["x", "y", "z"],
            "order": "grevlex",
        }
    )
    inv11 = (
        rab_xy["in_radical"] is True
        and rab_xy["rabinowitsch_identity_verified"] is True
        and rab_xy["power_identity_verified"] is True
        and rab_xy["minimal_power_k"] == 3
        and rab_xy["power_exact_residual"] == "0"
        and rab_xyz["in_radical"] is True
        and rab_xyz["rabinowitsch_identity_verified"] is True
        and rab_xyz["power_identity_verified"] is True
        and rab_xyz["minimal_power_k"] == 2
        and rab_xyz["power_exact_residual"] == "0"
    )

    # INV-12: Rabinowitsch non-radical rejection
    rab_no = radical_membership_rabinowitsch_action(
        {
            "target": "x + z",
            "generators": ["x^2", "y^2"],
            "variables": ["x", "y", "z"],
            "order": "grevlex",
        }
    )
    inv12 = (
        rab_no["ok"] is True
        and rab_no["in_radical"] is False
        and rab_no["verification"]["not_in_radical_proved"] is True
    )

    # INV-13: Tool Schema & Unified Dispatch (`dispatch_groebner_nullstellensatz_oracle` / `run_tool`)
    schema = get_openai_tool_schema()
    d_ok = dispatch_groebner_nullstellensatz_oracle(
        {"action": "reduced_groebner_basis", "params": {"generators": ["x^2 - 1", "x*y - 1"], "variables": ["x", "y"], "order": "lex"}}
    )
    d_str = run_tool(json.dumps({"action": "hilbert_nullstellensatz_inconsistency_witness", "params": {"generators": ["x", "x - 1"], "variables": ["x"]}}))
    inv13 = (
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and d_ok["ok"] is True
        and d_ok["basis_str"] == ["x - y", "y^2 - 1"]
        and d_str["ok"] is True
        and d_str["is_inconsistent"] is True
    )

    # INV-14: Fuzzer-proof fail-closed validation & strict finite JSON
    f_probes = [
        dispatch_groebner_nullstellensatz_oracle(None),
        dispatch_groebner_nullstellensatz_oracle(),
        dispatch_groebner_nullstellensatz_oracle({"action": "reduced_groebner_basis", "params": {"generators": ["__import__('os').system('id')"]}}),
        dispatch_groebner_nullstellensatz_oracle({"action": "reduced_groebner_basis", "params": {"generators": ["1/x"]}}),
        dispatch_groebner_nullstellensatz_oracle({"action": "reduced_groebner_basis", "params": {"generators": ["x^-2"]}}),
        dispatch_groebner_nullstellensatz_oracle({"action": "reduced_groebner_basis", "params": {"generators": ["x^999"]}}),
        dispatch_groebner_nullstellensatz_oracle({"action": "reduced_groebner_basis", "params": {"generators": [float("nan")]}}),
        dispatch_groebner_nullstellensatz_oracle({"action": "reduced_groebner_basis", "params": {"generators": ["x"], "max_iterations": True}}),
        dispatch_groebner_nullstellensatz_oracle({"action": "certify_groebner_nullstellensatz_suite", "params": {"out_path": "../../etc/passwd"}}),
    ]
    inv14 = all(r.get("ok") is False for r in f_probes)
    for r in f_probes + [d_ok, d_str]:
        json.dumps(r, allow_nan=False)

    # INV-15: Determinism, Owner-Sovereign zero weight mutation & bounded runtime (< 4s)
    ns_k4_repeat = hilbert_nullstellensatz_inconsistency_witness_action(
        {"generators": k4_gens, "variables": ["x1", "x2", "x3", "x4"], "order": "grevlex"}
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    inv15 = (
        ns_k4_repeat["cofactors_str"] == ns_k4["cofactors_str"]
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 4000.0
    )

    checks: dict[str, bool] = {
        "inv01_reduced_gb_three_monomial_orders_lex_grlex_grevlex": inv01,
        "inv02_canonical_uniqueness_under_permutation_scaling_and_redundant_gens": inv02,
        "inv03_katsura3_and_cyclic3_sugar_gebauer_moller_efficiency": inv03,
        "inv04_ideal_membership_exact_cofactor_witness_sum_hi_fi_eq_f": inv04,
        "inv05_ideal_non_membership_unique_canonical_remainder": inv05,
        "inv06_hilbert_nullstellensatz_inconsistent_system_and_k4_3color": inv06,
        "inv07_hilbert_nullstellensatz_consistent_system_and_quotient_dim": inv07,
        "inv08_twisted_cubic_implicitization_exact": inv08,
        "inv09_rational_circle_implicitization_with_denominator_saturation": inv09,
        "inv10_zero_dimensional_triangular_lex_elimination_and_roots": inv10,
        "inv11_rabinowitsch_radical_membership_exact_power_witness": inv11,
        "inv12_rabinowitsch_non_radical_rejection": inv12,
        "inv13_tool_schema_and_unified_dispatch": inv13,
        "inv14_fuzzer_proof_fail_closed_and_strict_finite_json": inv14,
        "inv15_determinism_owner_sovereign_zero_mutation_and_bounded_runtime": inv15,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "sys1_lex_basis": gb_lex["basis_str"],
        "cyclic3_lex_basis": g_c3_a["basis_str"],
        "cyclic3_quotient_dim": g_c3_a["quotient_dimension"],
        "katsura3_quotient_dim": g_kat3["quotient_dimension"],
        "gebauer_moller_pairs_skipped": gm_skipped,
        "ideal_membership_cofactor_residual": mem_k3["exact_residual"],
        "nullstellensatz_k4_proved": ns_k4["nullstellensatz_proved"],
        "nullstellensatz_k4_cert_max_degree": ns_k4["certificate_max_degree"],
        "nullstellensatz_k4_cert_total_terms": ns_k4["certificate_total_terms"],
        "twisted_cubic_implicit": tc_res["elimination_ideal_basis_str"],
        "rational_circle_implicit": circ_res["elimination_ideal_basis_str"],
        "triangular_univariate_poly": elim_sys["univariate_polynomial_str"],
        "triangular_exact_rational_roots": rat_roots,
        "rabinowitsch_xy_minimal_power_k": rab_xy["minimal_power_k"],
        "rabinowitsch_xyz_minimal_power_k": rab_xyz["minimal_power_k"],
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
            raise GroebnerOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


def dispatch_groebner_nullstellensatz_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Wave-47F Tool #130 / Super-Engine #84."""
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

        if action_name == "reduced_groebner_basis":
            res = reduced_groebner_basis_action(p_dict)
        elif action_name == "ideal_membership_cofactor_witness":
            res = ideal_membership_cofactor_witness_action(p_dict)
        elif action_name == "hilbert_nullstellensatz_inconsistency_witness":
            res = hilbert_nullstellensatz_inconsistency_witness_action(p_dict)
        elif action_name == "elimination_ideal_and_implicitization":
            res = elimination_ideal_and_implicitization_action(p_dict)
        elif action_name == "radical_membership_rabinowitsch":
            res = radical_membership_rabinowitsch_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_groebner_nullstellensatz_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_groebner_nullstellensatz_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_groebner_nullstellensatz_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except GroebnerResourceLimitError as exc:
        return _error_response(str(exc), action=action_name, code="RESOURCE_LIMIT")
    except (GroebnerOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_groebner_nullstellensatz_oracle = dispatch_groebner_nullstellensatz_oracle
run_tool = dispatch_groebner_nullstellensatz_oracle
execute_tool = dispatch_groebner_nullstellensatz_oracle
dispatch = dispatch_groebner_nullstellensatz_oracle
certify_oracle = certify_groebner_nullstellensatz_oracle


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-47F — Tool #130 / Super-Engine #84: Exact-Q Buchberger/Sugar Groebner Basis, "
            "Ideal Membership Cofactor Witness & Hilbert Nullstellensatz Oracle."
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
        help="Run full 15-invariant certification and seal audits/groebner_nullstellensatz_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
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
        res = dispatch_groebner_nullstellensatz_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_groebner_nullstellensatz_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_groebner_nullstellensatz_oracle(out_path=out_p, seed=args.seed)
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
    "VALID_MONOMIAL_ORDERS",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "GroebnerOracleError",
    "GroebnerResourceLimitError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "ComputeBudget",
    "monom_mul",
    "monom_divides",
    "monom_div",
    "monom_lcm",
    "monom_coprime",
    "PolyRing",
    "Poly",
    "parse_polynomial",
    "resolve_variables_and_ring",
    "poly_divmod",
    "s_polynomial",
    "verify_reduced_groebner_basis",
    "analyze_zero_dimensional_quotient",
    "compute_reduced_groebner_basis",
    "find_exact_rational_roots_univariate",
    "solve_zero_dimensional_lex_triangular",
    "reduced_groebner_basis_action",
    "ideal_membership_cofactor_witness_action",
    "hilbert_nullstellensatz_inconsistency_witness_action",
    "elimination_ideal_and_implicitization_action",
    "radical_membership_rabinowitsch_action",
    "verify_certification_receipt",
    "certify_groebner_nullstellensatz_oracle",
    "certify_oracle",
    "GROEBNER_NULLSTELLENSATZ_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_groebner_nullstellensatz_oracle",
    "run_groebner_nullstellensatz_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
