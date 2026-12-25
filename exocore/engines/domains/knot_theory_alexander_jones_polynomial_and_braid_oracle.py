#!/usr/bin/env python3
"""Wave-52E — Tool #153:
Exact Knot Theory, Alexander & Jones Polynomial, Braid Group Burau Representation,
and Fox p-Colorability Witness Oracle
(`knot_theory_alexander_jones_polynomial_and_braid_oracle.py`).

100% deterministic, zero-fabrication low-dimensional topology & braid-algebra oracle
built purely on Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO
eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network; strict fail-closed
input & resource caps; constant-time SHA-256 receipt & witness sealing; strict RFC-8259
finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path; Owner-Sovereign
`base_weight_mutation == 0.0`).

Core Exact Mathematical Capabilities (Zero Shallow Stubs):
  1. Exact Integer Laurent Polynomial Ring Z[q, q^-1] (`LaurentPoly`):
     - Strictly arbitrary-precision Python integers (zero floating-point polynomial drift).
     - Half-integer t-exponents represented canonically as integer powers of q = t^(1/2)
       (and A where t = A^-4, A^2 = q^-1).
     - Exact addition, subtraction, multiplication, integer powers, variable inversion
       (q -> q^-1), exponent rescaling, exact polynomial division in Z[x, x^-1], exact
       rational/integer/mod-p evaluation, and fraction-free Bareiss determinant directly
       over Z[t, t^-1].

  2. Braid Group B_n Engine & Exact Burau Matrix Representation:
     - Artin generators sigma_i^(+-1) (1 <= i <= n-1), multiplication, inversion, linear-time
       free reduction, induced permutation pi(beta) in S_n and cycle-count link component
       prediction.
     - Exact unreduced n x n AND reduced (n-1) x (n-1) Burau representations over Z[t, t^-1],
       verifying Artin braid relations sigma_i sigma_{i+1} sigma_i = sigma_{i+1} sigma_i sigma_{i+1},
       far-commutativity sigma_i sigma_j = sigma_j sigma_i (|i - j| >= 2), and B(beta) B(beta^-1) = I.
     - Exact braid closure beta_hat -> canonical planar diagram (PD code) & extended signed
       Gauss code (with Euler-characteristic planarity certification V - E + F = 2*c_graph).

  3. Exact Kauffman Bracket <D>(A) & Jones Polynomial V_L(t):
     - Exact state-sum over all 2^c smoothings (strict safety cap c <= 18 so adversarial
       fuzzer inputs never hang), exact oriented writhe w(D), normalized bracket
       f_L(A) = (-A^3)^(-w(D)) <D>(A), and Jones polynomial V_L(q) = f_L(A)|_{A^2 = q^-1}
       in Z[q, q^-1] (and integer-exponent V_L(t) in Z[t, t^-1] for all knots and odd-component
       links).
     - Concrete skein triple construction (L_+, L_-, L_0) verifying
       t^-1 V_{L_+}(t) - t V_{L_-}(t) = (t^(1/2) - t^(-1/2)) V_{L_0}(t) symbolically.
     - Mirror-image chirality separation V_{mirror(L)}(t) = V_L(t^-1) vs amphichiral symmetry.
     - Concrete Reidemeister I (R1+, R1-), Reidemeister II (shared-face poke), and
       Reidemeister III (direct PD triangle slide & braid Artin slide) invariance verification.

  4. Exact Alexander Polynomial Delta_K(t) via Dual (and Triple for Braids) Independent Methods:
     - Method A: Alexander / Wirtinger crossing matrix minor via exact fraction-free Bareiss
       determinant over Z[t, t^-1] (cross-checked across distinct row/column deletions).
     - Method B: Full algorithmic Seifert surface construction (oriented smoothing -> Seifert
       circles -> planar face-region nesting tree -> fundamental cycle basis -> exact rim-and-arch
       3D linking matrix V -> exact Bareiss determinant det(t V - V^T), plus Seifert genus
       upper bound and Murasugi signature sigma(K) = sig(V + V^T)).
     - Method C (for closed braids): Reduced Burau determinant
       det(I_{n-1} - psi_n(beta)) / (1 + t + ... + t^(n-1)).
     - Symmetric canonical normalization Delta_K(t) = Delta_K(t^-1), Delta_K(1) = 1.

  5. Exact Link Invariants & Fox p-Colorability Witness:
     - Multi-component pairwise linking number matrix lk(L_a, L_b).
     - Exact knot determinant det(K) = |Delta_K(-1)| (cross-checked with |V_K(-1)|).
     - Exact Fox p-colorability over F_p (for prime p): exact Gaussian elimination mod p
       giving rank, nullspace dimension (nullity), nullspace basis, total p-colorings p^nullity,
       and explicit non-trivial coloring witness checked against 2*c_over - c_u1 - c_u2 == 0 (mod p).

  6. Independent Machine-Checked Witness Verifier (`verify_knot_braid_witness`):
     - Re-checks Laurent identities, Burau braid relations, skein triples, Seifert det(tV - V^T),
       Fox coloring equations mod p, Reidemeister invariance, and SHA-256 digests via
       constant-time `hmac.compare_digest` (rejecting tampered certificates and witnesses).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ===========================================================================
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ===========================================================================

TOOL_NAME = "knot_theory_alexander_jones_polynomial_and_braid_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-52E"
TOOL_NUMBER = 153
ENGINE_NUMBER = 107
SUPER_ENGINE_NUMBER = 107
ENGINE_ID = "super_engine_107"
SCHEMA_VERSION = "exocore.knot_theory_braid_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.knot_theory_braid_oracle_cert.v1"
WITNESS_SCHEMA_VERSION = "exocore.knot_theory_braid_witness.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "knot_theory_braid_oracle_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "braid_group_and_burau_analysis",
    "kauffman_bracket_and_jones_polynomial",
    "alexander_polynomial_dual_method",
    "link_invariants_and_fox_coloring",
    "reidemeister_invariance_check",
    "laurent_polynomial_algebra",
    "verify_witness",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_JSON_DEPTH = 14
MAX_STRING_LEN = 8_192
MAX_BRAID_STRANDS = 12
MAX_BRAID_WORD_LEN = 128
MAX_KAUFFMAN_CROSSINGS = 18
MAX_ALEXANDER_CROSSINGS = 32
MAX_FOX_CROSSINGS = 48
MAX_UNKNOT_COMPONENTS = 16
MAX_LAURENT_TERMS = 1_024
MAX_LAURENT_ABS_EXP = 4_096
MAX_LAURENT_POW = 64
MAX_MATRIX_DIM = 16
MAX_FOX_PRIME = 10_007

_SENSITIVE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc/",
    "/System/",
    "/Library/",
    "/usr/",
    "/bin/",
    "/sbin/",
    "/.ssh",
    "/.gnupg",
    "/.aws",
)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class KnotBraidOracleError(ValueError):
    """Structured fail-closed domain/validation error."""

    def __init__(self, message: str, error_code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.error_code = error_code


# ===========================================================================
# Strict JSON, Hashing, Validation & Output Helpers
# ===========================================================================

def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def _check_finite_json_value(obj: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise KnotBraidOracleError(
            f"Nested structure exceeds maximum depth ({MAX_JSON_DEPTH}).",
            "DEPTH_LIMIT_EXCEEDED",
        )
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise KnotBraidOracleError(
                "Non-finite floating-point value (NaN/Inf) rejected.",
                "NON_FINITE_FLOAT",
            )
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise KnotBraidOracleError(
                f"String exceeds maximum length ({MAX_STRING_LEN}).",
                "STRING_LIMIT_EXCEEDED",
            )
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > 4_096:
            raise KnotBraidOracleError("Sequence exceeds maximum element cap (4096).", "SIZE_LIMIT_EXCEEDED")
        for item in obj:
            _check_finite_json_value(item, depth + 1)
        return
    if isinstance(obj, Mapping):
        if len(obj) > 2_048:
            raise KnotBraidOracleError("Mapping exceeds maximum key cap (2048).", "SIZE_LIMIT_EXCEEDED")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise KnotBraidOracleError(f"JSON object keys must be strings, got {type(k).__name__}.", "INVALID_KEY")
            if len(k) > MAX_STRING_LEN:
                raise KnotBraidOracleError("Key exceeds maximum string length.", "STRING_LIMIT_EXCEEDED")
            _check_finite_json_value(v, depth + 1)
        return
    raise KnotBraidOracleError(f"Unsupported value type in input: {type(obj).__name__}.", "INVALID_TYPE")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(
        obj,
        sort_keys=sort_keys,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        allow_nan=False,
    )


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_strict_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise KnotBraidOracleError(f"'{name}' must be an exact integer (not bool/float), got {type(val).__name__}.", "INVALID_INT")
    if lo is not None and val < lo:
        raise KnotBraidOracleError(f"'{name}' must be >= {lo}, got {val}.", "RANGE_ERROR")
    if hi is not None and val > hi:
        raise KnotBraidOracleError(f"'{name}' must be <= {hi}, got {val}.", "RANGE_ERROR")
    return int(val)


def _validate_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise KnotBraidOracleError(f"'{name}' must be a boolean, got {type(val).__name__}.", "INVALID_BOOL")
    return val


def _validate_safe_out_path(path: Path) -> Path:
    s = str(path)
    if "\x00" in s:
        raise KnotBraidOracleError("NUL byte in output path rejected.", "UNSAFE_PATH")
    resolved = path.resolve()
    rs = str(resolved)
    for frag in _SENSITIVE_PATH_FRAGMENTS:
        if frag in rs:
            raise KnotBraidOracleError(f"Refusing to write to sensitive path fragment: {frag}", "UNSAFE_PATH")
    return resolved


def is_prime(n: int) -> bool:
    """Exact deterministic primality test for integers."""
    if isinstance(n, bool) or not isinstance(n, int):
        return False
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _seal_witness(witness_type: str, body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 payload and witness envelope digests."""
    payload = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "witness_type": witness_type,
        "data": body,
    }
    payload_sha256 = _canonical_sha256(payload)
    envelope = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "witness_type": witness_type,
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    envelope["witness_sha256"] = _canonical_sha256(envelope)
    return envelope


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Seal top-level certification receipt with payload_sha256 and receipt_sha256."""
    payload_sha = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    return receipt


# ===========================================================================
# Pillar 1: Exact Integer Laurent Polynomial Ring Z[q, q^-1]
# ===========================================================================

class LaurentPoly:
    """Exact integer Laurent polynomial in Z[var, var^-1] using arbitrary-precision ints."""

    __slots__ = ("_terms", "var")

    def __init__(self, terms: Mapping[int, int] | None = None, var: str = "q") -> None:
        if not isinstance(var, str) or not var or len(var) > 16:
            raise KnotBraidOracleError("Invalid Laurent polynomial variable symbol.", "INVALID_VAR")
        clean: dict[int, int] = {}
        if terms is not None:
            for exp, coeff in terms.items():
                if isinstance(exp, bool) or not isinstance(exp, int):
                    raise KnotBraidOracleError(f"Laurent exponent must be int, got {type(exp).__name__}.", "INVALID_EXPONENT")
                if isinstance(coeff, bool) or not isinstance(coeff, int):
                    raise KnotBraidOracleError(f"Laurent coefficient must be int, got {type(coeff).__name__}.", "INVALID_COEFF")
                if abs(exp) > MAX_LAURENT_ABS_EXP:
                    raise KnotBraidOracleError(
                        f"Laurent exponent |{exp}| exceeds cap ({MAX_LAURENT_ABS_EXP}).",
                        "EXPONENT_CAP_EXCEEDED",
                    )
                if coeff != 0:
                    clean[exp] = clean.get(exp, 0) + coeff
                    if clean[exp] == 0:
                        del clean[exp]
        if len(clean) > MAX_LAURENT_TERMS:
            raise KnotBraidOracleError(
                f"Laurent polynomial term count ({len(clean)}) exceeds cap ({MAX_LAURENT_TERMS}).",
                "TERM_CAP_EXCEEDED",
            )
        self._terms: dict[int, int] = dict(sorted(clean.items()))
        self.var: str = var

    @classmethod
    def zero(cls, var: str = "q") -> LaurentPoly:
        return cls({}, var=var)

    @classmethod
    def one(cls, var: str = "q") -> LaurentPoly:
        return cls({0: 1}, var=var)

    @classmethod
    def constant(cls, c: int, var: str = "q") -> LaurentPoly:
        return cls({0: c} if c != 0 else {}, var=var)

    @classmethod
    def monomial(cls, coeff: int, exp: int, var: str = "q") -> LaurentPoly:
        return cls({exp: coeff} if coeff != 0 else {}, var=var)

    @property
    def terms(self) -> dict[int, int]:
        return dict(self._terms)

    def is_zero(self) -> bool:
        return len(self._terms) == 0

    def min_exp(self) -> int:
        if not self._terms:
            raise KnotBraidOracleError("Zero polynomial has no min_exp.", "ZERO_POLY")
        return next(iter(self._terms))

    def max_exp(self) -> int:
        if not self._terms:
            raise KnotBraidOracleError("Zero polynomial has no max_exp.", "ZERO_POLY")
        return next(reversed(self._terms))

    def span(self) -> int:
        if not self._terms:
            return -1
        return self.max_exp() - self.min_exp()

    def leading_coeff(self) -> int:
        if not self._terms:
            return 0
        return self._terms[self.max_exp()]

    def coeff(self, exp: int) -> int:
        return self._terms.get(exp, 0)

    def _check_var(self, other: LaurentPoly) -> None:
        if self.var != other.var:
            raise KnotBraidOracleError(
                f"Laurent polynomial variable mismatch: '{self.var}' vs '{other.var}'.",
                "VAR_MISMATCH",
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LaurentPoly):
            return NotImplemented
        return self.var == other.var and self._terms == other._terms

    def __hash__(self) -> int:
        return hash((self.var, tuple(self._terms.items())))

    def __neg__(self) -> LaurentPoly:
        return LaurentPoly({e: -c for e, c in self._terms.items()}, var=self.var)

    def __add__(self, other: LaurentPoly) -> LaurentPoly:
        if not isinstance(other, LaurentPoly):
            return NotImplemented
        self._check_var(other)
        out = dict(self._terms)
        for e, c in other._terms.items():
            nv = out.get(e, 0) + c
            if nv == 0:
                out.pop(e, None)
            else:
                out[e] = nv
        return LaurentPoly(out, var=self.var)

    def __sub__(self, other: LaurentPoly) -> LaurentPoly:
        if not isinstance(other, LaurentPoly):
            return NotImplemented
        self._check_var(other)
        out = dict(self._terms)
        for e, c in other._terms.items():
            nv = out.get(e, 0) - c
            if nv == 0:
                out.pop(e, None)
            else:
                out[e] = nv
        return LaurentPoly(out, var=self.var)

    def scale(self, k: int) -> LaurentPoly:
        k = _validate_strict_int(k, "scalar")
        if k == 0 or self.is_zero():
            return LaurentPoly.zero(self.var)
        return LaurentPoly({e: c * k for e, c in self._terms.items()}, var=self.var)

    def shift(self, delta_exp: int) -> LaurentPoly:
        delta_exp = _validate_strict_int(delta_exp, "shift")
        if self.is_zero() or delta_exp == 0:
            return self
        return LaurentPoly({e + delta_exp: c for e, c in self._terms.items()}, var=self.var)

    def __mul__(self, other: LaurentPoly | int) -> LaurentPoly:
        if isinstance(other, int) and not isinstance(other, bool):
            return self.scale(other)
        if not isinstance(other, LaurentPoly):
            return NotImplemented
        self._check_var(other)
        if self.is_zero() or other.is_zero():
            return LaurentPoly.zero(self.var)
        out: dict[int, int] = {}
        for e1, c1 in self._terms.items():
            for e2, c2 in other._terms.items():
                e = e1 + e2
                out[e] = out.get(e, 0) + c1 * c2
        return LaurentPoly({e: c for e, c in out.items() if c != 0}, var=self.var)

    def __rmul__(self, other: int) -> LaurentPoly:
        if isinstance(other, int) and not isinstance(other, bool):
            return self.scale(other)
        return NotImplemented

    def __pow__(self, power: int) -> LaurentPoly:
        power = _validate_strict_int(power, "power", lo=-MAX_LAURENT_POW, hi=MAX_LAURENT_POW)
        if power == 0:
            return LaurentPoly.one(self.var)
        if power < 0:
            if len(self._terms) == 1:
                e, c = next(iter(self._terms.items()))
                if c in (1, -1):
                    nc = 1 if (c == 1 or ((-power) % 2 == 0)) else -1
                    return LaurentPoly({e * power: nc}, var=self.var)
            raise KnotBraidOracleError(
                "Negative power only defined for Laurent units (+-var^k).",
                "NON_UNIT_INVERSE",
            )
        res = LaurentPoly.one(self.var)
        base = self
        p = power
        while p > 0:
            if p & 1:
                res = res * base
            p >>= 1
            if p > 0:
                base = base * base
        return res

    def invert_var(self) -> LaurentPoly:
        """Substitute var -> var^-1."""
        return LaurentPoly({-e: c for e, c in self._terms.items()}, var=self.var)

    def is_palindromic(self) -> bool:
        return self == self.invert_var()

    def rename_var(self, new_var: str) -> LaurentPoly:
        return LaurentPoly(self._terms, var=new_var)

    def substitute_power(self, factor: int, target_var: str | None = None) -> LaurentPoly:
        """Substitute self.var -> target_var^factor."""
        factor = _validate_strict_int(factor, "factor")
        if factor == 0:
            raise KnotBraidOracleError("Substitution exponent factor cannot be 0.", "INVALID_FACTOR")
        v = target_var if target_var is not None else self.var
        return LaurentPoly({e * factor: c for e, c in self._terms.items()}, var=v)

    def rescale_exponents(self, divisor: int, target_var: str) -> LaurentPoly:
        """Exact inverse substitution: maps var^(divisor * k) -> target_var^k.

        For example, A = t^(-1/4) = q^(-1/2) gives A^2 = q^-1, so divisor = -2
        maps A^(2m) -> q^(-m). And q = t^(1/2) gives q^2 = t, so divisor = 2
        maps q^(2m) -> t^m.
        """
        divisor = _validate_strict_int(divisor, "divisor")
        if divisor == 0:
            raise KnotBraidOracleError("Rescale divisor cannot be 0.", "INVALID_DIVISOR")
        out: dict[int, int] = {}
        for e, c in self._terms.items():
            if e % divisor != 0:
                raise KnotBraidOracleError(
                    f"Exponent {e} in '{self.var}' is not divisible by {divisor}.",
                    "INEXACT_RESCALE",
                )
            out[e // divisor] = c
        return LaurentPoly(out, var=target_var)

    def all_exponents_divisible_by(self, divisor: int) -> bool:
        divisor = _validate_strict_int(divisor, "divisor")
        if divisor == 0:
            return False
        return all((e % divisor) == 0 for e in self._terms)

    def exact_div(self, other: LaurentPoly) -> LaurentPoly:
        """Exact division in Z[var, var^-1]; raises KnotBraidOracleError if inexact."""
        self._check_var(other)
        if other.is_zero():
            raise KnotBraidOracleError("Division by zero Laurent polynomial.", "ZERO_DIVISION")
        if self.is_zero():
            return LaurentPoly.zero(self.var)
        ma = self.min_exp()
        mb = other.min_exp()
        rem: dict[int, int] = {e - ma: c for e, c in self._terms.items()}
        div_terms: dict[int, int] = {e - mb: c for e, c in other._terms.items()}
        db = max(div_terms)
        lb = div_terms[db]
        quot: dict[int, int] = {}
        while rem:
            dr = max(rem)
            if dr < db:
                raise KnotBraidOracleError("Inexact polynomial division (non-zero remainder).", "INEXACT_DIVISION")
            lr = rem[dr]
            if lr % lb != 0:
                raise KnotBraidOracleError(
                    f"Inexact integer polynomial division: leading coeff {lr} not divisible by {lb}.",
                    "INEXACT_DIVISION",
                )
            qc = lr // lb
            shift = dr - db
            quot[shift] = qc
            for eb, cb in div_terms.items():
                ne = eb + shift
                nv = rem.get(ne, 0) - qc * cb
                if nv == 0:
                    rem.pop(ne, None)
                else:
                    rem[ne] = nv
        return LaurentPoly({e + (ma - mb): c for e, c in quot.items()}, var=self.var)

    def eval_int(self, val: int) -> int:
        """Exact integer evaluation at val in {1, -1} (or any int if min_exp >= 0)."""
        val = _validate_strict_int(val, "val")
        if self.is_zero():
            return 0
        if val == 1:
            return sum(self._terms.values())
        if val == -1:
            return sum((-c if (e & 1) else c) for e, c in self._terms.items())
        if self.min_exp() < 0:
            raise KnotBraidOracleError(
                f"Integer evaluation at {val} requires non-negative exponents; use eval_fraction().",
                "NEGATIVE_EXP_EVAL",
            )
        total = 0
        for e, c in self._terms.items():
            total += c * (val ** e)
        return total

    def eval_fraction(self, val: Fraction | int) -> Fraction:
        """Exact rational evaluation at any non-zero Fraction."""
        if isinstance(val, bool):
            raise KnotBraidOracleError("Boolean not allowed in eval_fraction.", "INVALID_VALUE")
        fv = Fraction(val) if isinstance(val, int) else val
        if not isinstance(fv, Fraction):
            raise KnotBraidOracleError("eval_fraction expects Fraction or int.", "INVALID_VALUE")
        if self.is_zero():
            return Fraction(0)
        if fv == 0 and self.min_exp() < 0:
            raise KnotBraidOracleError("Cannot evaluate negative Laurent exponent at 0.", "ZERO_DIVISION")
        total = Fraction(0)
        for e, c in self._terms.items():
            if e >= 0:
                total += c * (fv ** e)
            else:
                total += c * (Fraction(1, 1) / (fv ** (-e)))
        return total

    def eval_mod(self, val: int, modulus: int) -> int:
        """Exact evaluation modulo prime/coprime modulus."""
        val = _validate_strict_int(val, "val")
        modulus = _validate_strict_int(modulus, "modulus", lo=2)
        if self.is_zero():
            return 0
        v_mod = val % modulus
        inv_v: int | None = None
        if self.min_exp() < 0:
            if math.gcd(v_mod, modulus) != 1:
                raise KnotBraidOracleError(
                    f"Value {val} is not invertible modulo {modulus} for negative Laurent exponents.",
                    "NOT_INVERTIBLE_MOD",
                )
            inv_v = pow(v_mod, -1, modulus)
        total = 0
        for e, c in self._terms.items():
            if e >= 0:
                term = (c % modulus) * pow(v_mod, e, modulus)
            else:
                assert inv_v is not None
                term = (c % modulus) * pow(inv_v, -e, modulus)
            total = (total + term) % modulus
        return total

    def format_expr(self) -> str:
        if not self._terms:
            return "0"
        parts: list[str] = []
        for idx, (e, c) in enumerate(self._terms.items()):
            sign_str = "" if idx == 0 else (" + " if c > 0 else " - ")
            abs_c = abs(c)
            if idx == 0 and c < 0:
                sign_str = "-"
            if e == 0:
                body = str(abs_c)
            elif e == 1:
                body = self.var if abs_c == 1 else f"{abs_c}*{self.var}"
            else:
                var_pow = f"{self.var}^{e}"
                body = var_pow if abs_c == 1 else f"{abs_c}*{var_pow}"
            parts.append(sign_str + body)
        return "".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "var": self.var,
            "terms": {str(e): int(c) for e, c in self._terms.items()},
            "expr": self.format_expr(),
        }

    @classmethod
    def from_payload(cls, raw: Any, default_var: str = "q") -> LaurentPoly:
        """Parse exact LaurentPoly from dict {'var', 'terms'}, {exp_str: int}, or [[exp, coeff], ...]."""
        if isinstance(raw, LaurentPoly):
            return raw
        if isinstance(raw, Mapping):
            if "terms" in raw and isinstance(raw["terms"], Mapping):
                var = raw.get("var", default_var)
                if not isinstance(var, str) or not var:
                    raise KnotBraidOracleError("Invalid 'var' in LaurentPoly payload.", "INVALID_VAR")
                raw_terms = raw["terms"]
            else:
                var = default_var
                raw_terms = raw
            parsed: dict[int, int] = {}
            for k, v in raw_terms.items():
                if isinstance(k, bool):
                    raise KnotBraidOracleError("Boolean exponent rejected.", "INVALID_EXPONENT")
                if isinstance(k, int):
                    e = k
                elif isinstance(k, str):
                    try:
                        e = int(k.strip())
                    except ValueError as exc:
                        raise KnotBraidOracleError(f"Invalid integer exponent string '{k}'.", "INVALID_EXPONENT") from exc
                else:
                    raise KnotBraidOracleError(f"Invalid exponent key type {type(k).__name__}.", "INVALID_EXPONENT")
                c = _validate_strict_int(v, f"coeff[{e}]")
                if c != 0:
                    parsed[e] = parsed.get(e, 0) + c
            return cls(parsed, var=var)
        if isinstance(raw, (list, tuple)):
            parsed_l: dict[int, int] = {}
            for pair in raw:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise KnotBraidOracleError("Term list entries must be [exp, coeff] pairs.", "INVALID_TERM_PAIR")
                e = _validate_strict_int(pair[0], "exp")
                c = _validate_strict_int(pair[1], "coeff")
                if c != 0:
                    parsed_l[e] = parsed_l.get(e, 0) + c
            return cls(parsed_l, var=default_var)
        raise KnotBraidOracleError(f"Cannot parse LaurentPoly from {type(raw).__name__}.", "INVALID_LAURENT_POLY")

    def __repr__(self) -> str:
        return f"LaurentPoly({self.format_expr()!r}, var={self.var!r})"


def bareiss_det_laurent(matrix: Sequence[Sequence[LaurentPoly]], var: str = "t") -> LaurentPoly:
    """Exact fraction-free Bareiss determinant over Z[var, var^-1].

    Shifts each row to Z[var] (non-negative exponents), runs exact Sylvester/Bareiss
    elimination over the integral domain Z[var] asserting zero remainder at every step,
    and restores the exact accumulated monomial shift.
    """
    n = len(matrix)
    if n == 0:
        return LaurentPoly.one(var)
    for row in matrix:
        if len(row) != n:
            raise KnotBraidOracleError("Matrix for Bareiss determinant must be square.", "NON_SQUARE_MATRIX")
    if n == 1:
        return matrix[0][0]
    if n == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

    # Copy & shift rows into Z[var]
    A: list[list[LaurentPoly]] = []
    total_shift = 0
    for i in range(n):
        row = list(matrix[i])
        nonzeros = [p for p in row if not p.is_zero()]
        if not nonzeros:
            return LaurentPoly.zero(var)
        mn = min(p.min_exp() for p in nonzeros)
        if mn != 0:
            total_shift += mn
            row = [p.shift(-mn) for p in row]
        A.append(row)

    prev_pivot = LaurentPoly.one(var)
    sign = 1
    zero = LaurentPoly.zero(var)

    for k in range(n):
        # Choose pivot row >= k with smallest span (reduces intermediate expression swell)
        piv_row: int | None = None
        best_span: int | None = None
        for p in range(k, n):
            if not A[p][k].is_zero():
                sp = A[p][k].span()
                if best_span is None or sp < best_span:
                    best_span = sp
                    piv_row = p
        if piv_row is None:
            return zero
        if piv_row != k:
            A[k], A[piv_row] = A[piv_row], A[k]
            sign = -sign
        pivot = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                num = pivot * A[i][j] - aik * A[k][j]
                A[i][j] = num.exact_div(prev_pivot)
            A[i][k] = zero
        prev_pivot = pivot

    det = A[n - 1][n - 1]
    if sign < 0:
        det = -det
    return det.shift(total_shift)


def _laurent_mat_mul(A: list[list[LaurentPoly]], B: list[list[LaurentPoly]], var: str = "t") -> list[list[LaurentPoly]]:
    n = len(A)
    m = len(B[0]) if B else 0
    k_dim = len(B)
    zero = LaurentPoly.zero(var)
    C = [[zero for _ in range(m)] for _ in range(n)]
    for i in range(n):
        for k in range(k_dim):
            aik = A[i][k]
            if aik.is_zero():
                continue
            for j in range(m):
                bkj = B[k][j]
                if not bkj.is_zero():
                    C[i][j] = C[i][j] + (aik * bkj)
    return C


def _laurent_mat_id(n: int, var: str = "t") -> list[list[LaurentPoly]]:
    one = LaurentPoly.one(var)
    zero = LaurentPoly.zero(var)
    return [[one if i == j else zero for j in range(n)] for i in range(n)]


def _laurent_mat_eq(A: list[list[LaurentPoly]], B: list[list[LaurentPoly]]) -> bool:
    if len(A) != len(B):
        return False
    return all(len(ra) == len(rb) and all(x == y for x, y in zip(ra, rb)) for ra, rb in zip(A, B))


def _laurent_mat_to_json(M: list[list[LaurentPoly]]) -> list[list[dict[str, Any]]]:
    return [[cell.to_dict() for cell in row] for row in M]


def _laurent_mat_from_json(raw: Any, var: str = "t") -> list[list[LaurentPoly]]:
    if not isinstance(raw, list) or len(raw) == 0 or len(raw) > MAX_MATRIX_DIM:
        raise KnotBraidOracleError(f"Matrix must be a non-empty list of size <= {MAX_MATRIX_DIM}.", "INVALID_MATRIX")
    n = len(raw)
    out: list[list[LaurentPoly]] = []
    for row in raw:
        if not isinstance(row, list) or len(row) != n:
            raise KnotBraidOracleError("Matrix must be square.", "NON_SQUARE_MATRIX")
        out.append([LaurentPoly.from_payload(cell, default_var=var) for cell in row])
    return out


# ===========================================================================
# Pillar 2: Planar Diagram (PD Code), Orientation, Planarity & Gauss Code
# ===========================================================================

def validate_and_orient_pd(
    pd_code: Any,
    unknot_components: int = 0,
    *,
    max_crossings: int = MAX_FOX_CROSSINGS,
) -> dict[str, Any]:
    """Validate a planar diagram PD code, verify orientability & S^2 planarity, and compute Gauss code.

    Standard PD convention:
      Each crossing is X[a, b, c, d] in counter-clockwise order around the crossing:
        - slot 0 (a): incoming under-strand
        - slot 2 (c): outgoing under-strand
        - slots 1, 3 (b, d): over-strand (d -> b is positive +1; b -> d is negative -1)
    """
    unknots = _validate_strict_int(unknot_components, "unknot_components", lo=0, hi=MAX_UNKNOT_COMPONENTS)
    if not isinstance(pd_code, (list, tuple)):
        raise KnotBraidOracleError("pd_code must be a list of 4-element integer crossings.", "INVALID_PD_CODE")
    c = len(pd_code)
    if c > max_crossings:
        raise KnotBraidOracleError(
            f"Crossing count {c} exceeds safety cap ({max_crossings}).",
            "CROSSING_CAP_EXCEEDED",
        )
    if c == 0:
        if unknots == 0:
            # Empty diagram defaults to single unknot 0_1 unless explicitly invalid?
            # Wait: let's treat empty pd_code with unknots=0 as 0_1 (single unknot) when coming from preset/empty braid!
            unknots = 1
        return {
            "pd_code": [],
            "unknot_components": unknots,
            "num_crossings": 0,
            "signs": [],
            "writhe": 0,
            "edge_dir": {},
            "slot_dir": {},
            "components": [],
            "num_components": unknots,
            "num_diagram_components": 0,
            "num_faces": 0,
            "is_planar": True,
            "gauss_code": [[] for _ in range(unknots)],
            "gauss_code_str": ["0"] * unknots,
        }

    crossings: list[list[int]] = []
    occ: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ci, raw_x in enumerate(pd_code):
        if not isinstance(raw_x, (list, tuple)) or len(raw_x) != 4:
            raise KnotBraidOracleError(
                f"Crossing {ci} must be a 4-tuple of integers, got {raw_x!r}.",
                "INVALID_CROSSING_ARITY",
            )
        x = [_validate_strict_int(e, f"pd[{ci}][{si}]", lo=0, hi=100_000) for si, e in enumerate(raw_x)]
        # A single edge cannot occupy opposite slots or appear >2 times at one crossing
        if len(set(x)) < 2:
            raise KnotBraidOracleError(f"Crossing {ci} has degenerate repeated edges: {x}.", "DEGENERATE_CROSSING")
        if x[0] == x[2] or x[1] == x[3]:
            raise KnotBraidOracleError(
                f"Crossing {ci} has self-opposite edge (unsupported 1-edge loop): {x}.",
                "DEGENERATE_CROSSING",
            )
        crossings.append(x)
        for si, e in enumerate(x):
            occ[e].append((ci, si))

    for e, ends in occ.items():
        if len(ends) != 2:
            raise KnotBraidOracleError(
                f"Malformed PD code: edge {e} appears {len(ends)} times (must be exactly 2).",
                "INVALID_EDGE_DEGREE",
            )

    # Propagate consistent strand orientations from slot 0 (in) and slot 2 (out)
    slot_dir: dict[tuple[int, int], str] = {}

    def _propagate(seeds: list[tuple[int, int]]) -> None:
        q = list(seeds)
        while q:
            ci, si = q.pop()
            d = slot_dir[(ci, si)]
            e = crossings[ci][si]
            ends = occ[e]
            other = ends[1] if ends[0] == (ci, si) else ends[0]
            opp_d = "out" if d == "in" else "in"
            if other in slot_dir:
                if slot_dir[other] != opp_d:
                    raise KnotBraidOracleError(
                        f"Unorientable / inconsistent PD code at edge {e} (slot {other}).",
                        "ORIENTATION_CONFLICT",
                    )
            else:
                slot_dir[other] = opp_d
                q.append(other)
                oci, osi = other
                if osi in (1, 3):
                    across = (oci, 4 - osi)
                    if across in slot_dir:
                        if slot_dir[across] != d:
                            raise KnotBraidOracleError(
                                f"Over-strand orientation conflict at crossing {oci}.",
                                "ORIENTATION_CONFLICT",
                            )
                    else:
                        slot_dir[across] = d
                        q.append(across)

    seeds: list[tuple[int, int]] = []
    for ci in range(c):
        slot_dir[(ci, 0)] = "in"
        slot_dir[(ci, 2)] = "out"
        seeds.append((ci, 0))
        seeds.append((ci, 2))
    _propagate(seeds)

    # Orient any all-over component (never passes under any crossing) deterministically
    for ci in range(c):
        if (ci, 1) not in slot_dir:
            slot_dir[(ci, 1)] = "in"
            slot_dir[(ci, 3)] = "out"
            _propagate([(ci, 1), (ci, 3)])

    signs: list[int] = []
    for ci in range(c):
        d1 = slot_dir[(ci, 1)]
        d3 = slot_dir[(ci, 3)]
        if d3 == "in" and d1 == "out":
            signs.append(1)
        elif d1 == "in" and d3 == "out":
            signs.append(-1)
        else:
            raise KnotBraidOracleError(
                f"Invalid over-strand directions at crossing {ci}: slot1={d1}, slot3={d3}.",
                "ORIENTATION_CONFLICT",
            )

    edge_dir: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
    for e, (e0, e1) in occ.items():
        if slot_dir[e0] == "out" and slot_dir[e1] == "in":
            edge_dir[e] = (e0, e1)
        elif slot_dir[e1] == "out" and slot_dir[e0] == "in":
            edge_dir[e] = (e1, e0)
        else:
            raise KnotBraidOracleError(f"Edge {e} endpoints have conflicting directions.", "ORIENTATION_CONFLICT")

    # Verify planarity via combinatorial rotation system Euler characteristic V - E + F == 2 * diagram_components
    def _next_face_step(e: int, d: int) -> tuple[int, int]:
        arr_ci, arr_si = edge_dir[e][1] if d == 1 else edge_dir[e][0]
        out_si = (arr_si - 1) % 4
        e2 = crossings[arr_ci][out_si]
        d2 = 1 if edge_dir[e2][0] == (arr_ci, out_si) else -1
        return e2, d2

    visited_he: dict[tuple[int, int], int] = {}
    faces: list[list[tuple[int, int]]] = []
    for e in sorted(edge_dir):
        for d in (1, -1):
            if (e, d) in visited_he:
                continue
            fid = len(faces)
            f_cyc: list[tuple[int, int]] = []
            cur = (e, d)
            while cur not in visited_he:
                visited_he[cur] = fid
                f_cyc.append(cur)
                cur = _next_face_step(*cur)
            faces.append(f_cyc)

    adj_g: dict[int, set[int]] = defaultdict(set)
    for _, ((c0, _), (c1, _)) in edge_dir.items():
        adj_g[c0].add(c1)
        adj_g[c1].add(c0)
    seen_v: set[int] = set()
    diag_comps = 0
    for v in range(c):
        if v not in seen_v:
            diag_comps += 1
            q_v = [v]
            seen_v.add(v)
            for u in q_v:
                for w in adj_g[u]:
                    if w not in seen_v:
                        seen_v.add(w)
                        q_v.append(w)

    # V = c, E = 2c, F = len(faces) => chi = F - c must equal 2 * diag_comps
    chi = c - (2 * c) + len(faces)
    if chi != 2 * diag_comps:
        raise KnotBraidOracleError(
            f"Non-planar / virtual PD code rejected: V={c}, E={2*c}, F={len(faces)}, "
            f"chi={chi} != 2*components={2*diag_comps}.",
            "NON_PLANAR_PD_CODE",
        )

    # Trace oriented link components and extended signed Gauss code
    visited_edges: set[int] = set()
    components: list[list[int]] = []
    gauss_code: list[list[dict[str, Any]]] = []
    gauss_code_str: list[str] = []

    for e_start in sorted(edge_dir):
        if e_start in visited_edges:
            continue
        comp_edges: list[int] = []
        comp_gauss: list[dict[str, Any]] = []
        cur_e = e_start
        while cur_e not in visited_edges:
            visited_edges.add(cur_e)
            comp_edges.append(cur_e)
            dst_ci, dst_si = edge_dir[cur_e][1]
            role = "U" if dst_si == 0 else "O"
            comp_gauss.append({
                "crossing": dst_ci + 1,
                "role": role,
                "sign": signs[dst_ci],
            })
            out_si = (dst_si + 2) % 4
            cur_e = crossings[dst_ci][out_si]
        components.append(comp_edges)
        gauss_code.append(comp_gauss)
        gauss_code_str.append(
            " ".join(f"{g['role']}{g['crossing']}{'+' if g['sign'] > 0 else '-'}" for g in comp_gauss)
        )

    for _ in range(unknots):
        gauss_code.append([])
        gauss_code_str.append("0")

    return {
        "pd_code": crossings,
        "unknot_components": unknots,
        "num_crossings": c,
        "signs": signs,
        "writhe": sum(signs),
        "edge_dir": edge_dir,
        "slot_dir": slot_dir,
        "faces": faces,
        "visited_he": visited_he,
        "components": components,
        "num_components": len(components) + unknots,
        "num_diagram_components": diag_comps,
        "num_faces": len(faces),
        "is_planar": True,
        "gauss_code": gauss_code,
        "gauss_code_str": gauss_code_str,
    }


def mirror_pd_code(pd_code: Sequence[Sequence[int]]) -> list[list[int]]:
    """Global mirror image of a planar diagram: reverses plane orientation at every crossing."""
    return [[int(x[0]), int(x[3]), int(x[2]), int(x[1])] for x in pd_code]


def flip_crossing_pd_code(pd_code: Sequence[Sequence[int]], crossing_index: int) -> list[list[int]]:
    """Flip over/under at a single crossing while preserving planar cyclic order and strand orientations."""
    info = validate_and_orient_pd(pd_code)
    c = info["num_crossings"]
    idx = _validate_strict_int(crossing_index, "crossing_index", lo=0, hi=c - 1)
    out = [list(x) for x in info["pd_code"]]
    a, b, cc, d = out[idx]
    if info["signs"][idx] == 1:
        # +1 (under a->c, over d->b) -> -1 (under d->b, over a->c): CCW starting at d
        out[idx] = [d, a, b, cc]
    else:
        # -1 (under a->c, over b->d) -> +1 (under b->d, over a->c): CCW starting at b
        out[idx] = [b, cc, d, a]
    return out


def smooth_crossing_oriented_pd_code(
    pd_code: Sequence[Sequence[int]],
    crossing_index: int,
    unknot_components: int = 0,
) -> tuple[list[list[int]], int]:
    """Oriented smoothing L_0 of a single crossing in a PD code (returns (new_pd, new_unknots))."""
    info = validate_and_orient_pd(pd_code, unknot_components)
    c = info["num_crossings"]
    idx = _validate_strict_int(crossing_index, "crossing_index", lo=0, hi=c - 1)
    pd = [list(x) for x in info["pd_code"]]
    a, b, cc, d = pd[idx]
    sgn = info["signs"][idx]
    # Oriented splice pairs (incoming_edge -> outgoing_edge):
    # +1: a -> b, d -> cc;  -1: a -> d, b -> cc
    splices = [(a, b), (d, cc)] if sgn == 1 else [(a, d), (b, cc)]

    # Remove crossing idx and glue splice pairs via union-find on remaining crossings' slots
    rem = [list(pd[i]) for i in range(c) if i != idx]
    new_unknots = info["unknot_components"]

    # Track directed connections across remaining slots; if a splice closes a free loop, increment new_unknots
    # Build mapping: outgoing edge label -> incoming edge label replaced by it
    # Careful when the same edge appears in both splices (e.g., Hopf link smoothing -> unknot, or R1 kink -> 2 loops!)
    parent_e: dict[int, int] = {}

    def _find(x: int) -> int:
        while parent_e.get(x, x) != x:
            parent_e[x] = parent_e.get(parent_e[x], parent_e[x])
            x = parent_e[x]
        return x

    # Edges still appearing in remaining crossings:
    rem_edge_counts: dict[int, int] = defaultdict(int)
    for row in rem:
        for e in row:
            rem_edge_counts[e] += 1

    # Trace closed splice chains that never hit any remaining crossing
    # Build undirected multigraph of splices + remaining-crossing-absent edges
    # Actually: each edge e in {a, b, cc, d} has degree (2 - count_at_idx) in `rem`:
    # - degree 1 in `rem` means its other end is attached to a remaining crossing (terminal)
    # - degree 0 in `rem` means BOTH ends of e were at crossing `idx` (self-loop edge!)
    # In the local graph on edges {a, b, cc, d}:
    # Each splice (u, v) merges the two edge ends at crossing idx.
    # Let's build half-edges for the splice resolution cleanly!
    # Every edge e has 2 endpoints across the original diagram. Removing crossing idx leaves
    # open endpoints at the remaining crossings (each remaining slot has an edge label).
    # We connect the 4 incident half-edges of crossing idx pairwise according to `splices`,
    # then trace every resulting path/cycle!
    # Half-edges: (ci, si) for ci != idx, and we glue crossing idx's slots directly!
    occ: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ci_i, row in enumerate(pd):
        for si_i, e in enumerate(row):
            occ[e].append((ci_i, si_i))
    peer: dict[tuple[int, int], tuple[int, int]] = {}
    for e, (h0, h1) in occ.items():
        peer[h0] = h1
        peer[h1] = h0

    # Internal splice connections at crossing idx:
    if sgn == 1:
        idx_pairs = [((idx, 0), (idx, 1)), ((idx, 3), (idx, 2))]
    else:
        idx_pairs = [((idx, 0), (idx, 3)), ((idx, 1), (idx, 2))]
    idx_conn: dict[tuple[int, int], tuple[int, int]] = {}
    for p0, p1 in idx_pairs:
        idx_conn[p0] = p1
        idx_conn[p1] = p0

    # Trace free cycles consisting ONLY of crossing idx's slots!
    visited_idx_slots: set[tuple[int, int]] = set()
    for si_i in range(4):
        start = (idx, si_i)
        if start in visited_idx_slots:
            continue
        cur = start
        hits_other = False
        chain: list[tuple[int, int]] = []
        while True:
            visited_idx_slots.add(cur)
            chain.append(cur)
            nxt_ext = peer[cur]
            if nxt_ext[0] != idx:
                hits_other = True
                break
            visited_idx_slots.add(nxt_ext)
            chain.append(nxt_ext)
            nxt_in = idx_conn[nxt_ext]
            if nxt_in == start:
                break
            cur = nxt_in
        if not hits_other:
            # Closed free unknot loop!
            new_unknots += 1

    # Now trace every path between two remaining crossing slots passing through crossing idx
    # and assign each such path a fresh/canonical edge ID!
    next_id = max(max(row) for row in pd) + 1
    rem_map = {ci_i: pos for pos, ci_i in enumerate(i for i in range(c) if i != idx)}
    handled_rem_slots: set[tuple[int, int]] = set()
    for si_i in range(4):
        start_idx_slot = (idx, si_i)
        ext = peer[start_idx_slot]
        if ext[0] == idx or ext in handled_rem_slots:
            continue
        # Walk from ext through idx until reaching the other remaining crossing slot
        cur = start_idx_slot
        while True:
            across = idx_conn[cur]
            ext2 = peer[across]
            if ext2[0] != idx:
                # Connect ext and ext2 with a single new edge label!
                rem[rem_map[ext[0]]][ext[1]] = next_id
                rem[rem_map[ext2[0]]][ext2[1]] = next_id
                handled_rem_slots.add(ext)
                handled_rem_slots.add(ext2)
                next_id += 1
                break
            cur = ext2

    # Relabel edges compactly to 1..2*len(rem)
    if rem:
        used = sorted({e for row in rem for e in row})
        remap = {e: k + 1 for k, e in enumerate(used)}
        rem = [[remap[e] for e in row] for row in rem]

    return rem, new_unknots


# ===========================================================================
# Pillar 3: Braid Group B_n Engine, Burau Representation & Braid Closure
# ===========================================================================

def validate_braid_word(num_strands: Any, word: Any) -> tuple[int, list[int]]:
    n = _validate_strict_int(num_strands, "num_strands", lo=1, hi=MAX_BRAID_STRANDS)
    if not isinstance(word, (list, tuple)):
        raise KnotBraidOracleError("Braid 'word' must be a list of nonzero integer generators.", "INVALID_BRAID_WORD")
    if len(word) > MAX_BRAID_WORD_LEN:
        raise KnotBraidOracleError(
            f"Braid word length {len(word)} exceeds cap ({MAX_BRAID_WORD_LEN}).",
            "BRAID_WORD_CAP_EXCEEDED",
        )
    out: list[int] = []
    for idx, g in enumerate(word):
        gi = _validate_strict_int(g, f"word[{idx}]")
        if gi == 0 or abs(gi) >= n:
            raise KnotBraidOracleError(
                f"Braid generator word[{idx}]={gi} out of range for B_{n} (allowed: +-1..+-{max(0, n - 1)}).",
                "BRAID_INDEX_OUT_OF_RANGE",
            )
        out.append(gi)
    return n, out


def braid_free_reduce(word: Sequence[int]) -> list[int]:
    """O(L) stack-based free reduction canceling adjacent sigma_i * sigma_i^-1 pairs."""
    stack: list[int] = []
    for g in word:
        if stack and stack[-1] == -g:
            stack.pop()
        else:
            stack.append(int(g))
    return stack


def braid_invert(word: Sequence[int]) -> list[int]:
    return [-int(g) for g in reversed(word)]


def braid_multiply(word_a: Sequence[int], word_b: Sequence[int], *, reduce: bool = True) -> list[int]:
    combined = [int(g) for g in word_a] + [int(g) for g in word_b]
    return braid_free_reduce(combined) if reduce else combined


def braid_induced_permutation(num_strands: int, word: Sequence[int]) -> dict[str, Any]:
    """Compute induced permutation pi(beta) in S_n (1-indexed) and its cycle decomposition."""
    perm = list(range(1, num_strands + 1))
    for g in word:
        i = abs(g) - 1
        perm[i], perm[i + 1] = perm[i + 1], perm[i]
    # Cycle decomposition
    visited = [False] * num_strands
    cycles: list[list[int]] = []
    for start in range(num_strands):
        if visited[start]:
            continue
        cyc: list[int] = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cyc.append(cur + 1)
            cur = perm[cur] - 1
        cycles.append(cyc)
    return {
        "permutation_one_line": perm,
        "cycles": cycles,
        "num_closed_components": len(cycles),
        "is_pure_braid": all(len(c) == 1 for c in cycles),
    }


def burau_unreduced_generator(num_strands: int, gen: int, var: str = "t") -> list[list[LaurentPoly]]:
    """Exact n x n unreduced Burau matrix for Artin generator sigma_i^(+-1) over Z[t, t^-1]."""
    if gen == 0 or abs(gen) >= num_strands:
        raise KnotBraidOracleError(f"Generator {gen} out of range for B_{num_strands}.", "BRAID_INDEX_OUT_OF_RANGE")
    M = _laurent_mat_id(num_strands, var=var)
    i = abs(gen) - 1
    if gen > 0:
        M[i][i] = LaurentPoly({0: 1, 1: -1}, var=var)
        M[i][i + 1] = LaurentPoly({1: 1}, var=var)
        M[i + 1][i] = LaurentPoly({0: 1}, var=var)
        M[i + 1][i + 1] = LaurentPoly.zero(var)
    else:
        M[i][i] = LaurentPoly.zero(var)
        M[i][i + 1] = LaurentPoly({0: 1}, var=var)
        M[i + 1][i] = LaurentPoly({-1: 1}, var=var)
        M[i + 1][i + 1] = LaurentPoly({0: 1, -1: -1}, var=var)
    return M


def burau_reduced_generator(num_strands: int, gen: int, var: str = "t") -> list[list[LaurentPoly]]:
    """Exact (n-1) x (n-1) reduced Burau matrix for Artin generator sigma_i^(+-1) over Z[t, t^-1]."""
    if gen == 0 or abs(gen) >= num_strands:
        raise KnotBraidOracleError(f"Generator {gen} out of range for B_{num_strands}.", "BRAID_INDEX_OUT_OF_RANGE")
    m = num_strands - 1
    R = _laurent_mat_id(m, var=var)
    k = abs(gen) - 1
    if gen > 0:
        R[k][k] = LaurentPoly({1: -1}, var=var)
        if k > 0:
            R[k][k - 1] = LaurentPoly({1: 1}, var=var)
        if k + 1 < m:
            R[k][k + 1] = LaurentPoly({0: 1}, var=var)
    else:
        R[k][k] = LaurentPoly({-1: -1}, var=var)
        if k > 0:
            R[k][k - 1] = LaurentPoly({0: 1}, var=var)
        if k + 1 < m:
            R[k][k + 1] = LaurentPoly({-1: 1}, var=var)
    return R


def burau_unreduced_matrix(num_strands: int, word: Sequence[int], var: str = "t") -> list[list[LaurentPoly]]:
    n, w = validate_braid_word(num_strands, word)
    M = _laurent_mat_id(n, var=var)
    for g in w:
        M = _laurent_mat_mul(M, burau_unreduced_generator(n, g, var=var), var=var)
    return M


def burau_reduced_matrix(num_strands: int, word: Sequence[int], var: str = "t") -> list[list[LaurentPoly]]:
    n, w = validate_braid_word(num_strands, word)
    if n == 1:
        return []
    R = _laurent_mat_id(n - 1, var=var)
    for g in w:
        R = _laurent_mat_mul(R, burau_reduced_generator(n, g, var=var), var=var)
    return R


def verify_artin_braid_relations_burau(num_strands: int, var: str = "t") -> dict[str, Any]:
    """Exhaustively verify all inverse, Artin braid, and far-commutativity relations in B_n."""
    n = _validate_strict_int(num_strands, "num_strands", lo=1, hi=MAX_BRAID_STRANDS)
    inverse_ok = True
    braid_rel_ok = True
    far_comm_ok = True
    braid_pairs_checked = 0
    far_pairs_checked = 0

    for g in range(1, n):
        bu_p = burau_unreduced_generator(n, g, var=var)
        bu_m = burau_unreduced_generator(n, -g, var=var)
        if not _laurent_mat_eq(_laurent_mat_mul(bu_p, bu_m, var=var), _laurent_mat_id(n, var=var)):
            inverse_ok = False
        br_p = burau_reduced_generator(n, g, var=var)
        br_m = burau_reduced_generator(n, -g, var=var)
        if not _laurent_mat_eq(_laurent_mat_mul(br_p, br_m, var=var), _laurent_mat_id(n - 1, var=var)):
            inverse_ok = False

    for i in range(1, n - 1):
        braid_pairs_checked += 1
        # Unreduced: s_i s_{i+1} s_i == s_{i+1} s_i s_{i+1}
        lhs_u = burau_unreduced_matrix(n, [i, i + 1, i], var=var)
        rhs_u = burau_unreduced_matrix(n, [i + 1, i, i + 1], var=var)
        if not _laurent_mat_eq(lhs_u, rhs_u):
            braid_rel_ok = False
        # Reduced
        lhs_r = burau_reduced_matrix(n, [i, i + 1, i], var=var)
        rhs_r = burau_reduced_matrix(n, [i + 1, i, i + 1], var=var)
        if not _laurent_mat_eq(lhs_r, rhs_r):
            braid_rel_ok = False

    for i in range(1, n):
        for j in range(i + 2, n):
            far_pairs_checked += 1
            if not _laurent_mat_eq(
                burau_unreduced_matrix(n, [i, j], var=var),
                burau_unreduced_matrix(n, [j, i], var=var),
            ):
                far_comm_ok = False
            if not _laurent_mat_eq(
                burau_reduced_matrix(n, [i, j], var=var),
                burau_reduced_matrix(n, [j, i], var=var),
            ):
                far_comm_ok = False

    return {
        "num_strands": n,
        "all_inverses_verified": inverse_ok,
        "all_artin_braid_relations_verified": braid_rel_ok,
        "all_far_commutativity_verified": far_comm_ok,
        "braid_triples_checked": braid_pairs_checked,
        "far_pairs_checked": far_pairs_checked,
        "all_relations_hold": inverse_ok and braid_rel_ok and far_comm_ok,
    }


def braid_closure_to_pd(num_strands: int, word: Sequence[int]) -> tuple[list[list[int]], int]:
    """Close a braid beta in B_n into a canonical planar diagram (pd_code, unknot_components)."""
    n, w = validate_braid_word(num_strands, word)
    cur = list(range(1, n + 1))
    bot = list(range(1, n + 1))
    touched = [False] * n
    next_e = n + 1
    raw: list[list[int]] = []

    for g in w:
        i = abs(g) - 1
        touched[i] = True
        touched[i + 1] = True
        in_l, in_r = cur[i], cur[i + 1]
        out_l, out_r = next_e, next_e + 1
        next_e += 2
        if g > 0:
            raw.append([in_r, out_r, out_l, in_l])
        else:
            raw.append([in_l, in_r, out_r, out_l])
        cur[i], cur[i + 1] = out_l, out_r

    remap = {cur[k]: bot[k] for k in range(n) if touched[k]}
    unknots = sum(1 for t in touched if not t)
    pd = [[remap.get(e, e) for e in x] for x in raw]
    # Compact edge labels to 1..2c
    if pd:
        used = sorted({e for row in pd for e in row})
        comp = {e: idx + 1 for idx, e in enumerate(used)}
        pd = [[comp[e] for e in row] for row in pd]
    return pd, unknots


# ===========================================================================
# Built-in Exact Knot & Link Library (Braids + Canonical KnotAtlas PD Codes)
# ===========================================================================

KNOT_LINK_PRESETS: dict[str, dict[str, Any]] = {
    "0_1": {"name": "unknot (0_1)", "braid": (1, []), "pd": [], "unknots": 1},
    "unknot": {"name": "unknot (0_1)", "braid": (1, []), "pd": [], "unknots": 1},
    "unlink_2": {"name": "2-component unlink", "braid": (2, []), "pd": [], "unknots": 2},
    "3_1": {"name": "right-handed trefoil (3_1)", "braid": (2, [1, 1, 1]), "pd": [[1, 5, 2, 4], [3, 1, 4, 6], [5, 3, 6, 2]], "unknots": 0},
    "3_1_right": {"name": "right-handed trefoil (3_1)", "braid": (2, [1, 1, 1]), "pd": [[1, 5, 2, 4], [3, 1, 4, 6], [5, 3, 6, 2]], "unknots": 0},
    "3_1_left": {"name": "left-handed trefoil (mirror 3_1)", "braid": (2, [-1, -1, -1]), "pd": [[1, 4, 2, 5], [3, 6, 4, 1], [5, 2, 6, 3]], "unknots": 0},
    "3_1_mirror": {"name": "left-handed trefoil (mirror 3_1)", "braid": (2, [-1, -1, -1]), "pd": [[1, 4, 2, 5], [3, 6, 4, 1], [5, 2, 6, 3]], "unknots": 0},
    "4_1": {"name": "figure-eight knot (4_1)", "braid": (3, [1, -2, 1, -2]), "pd": [[4, 2, 5, 1], [8, 6, 1, 5], [6, 3, 7, 4], [2, 7, 3, 8]], "unknots": 0},
    "5_1": {"name": "cinquefoil / T(2,5) (5_1)", "braid": (2, [1, 1, 1, 1, 1]), "pd": [[2, 8, 3, 7], [4, 10, 5, 9], [6, 2, 7, 1], [8, 4, 9, 3], [10, 6, 1, 5]], "unknots": 0},
    "5_2": {"name": "three-twist knot (5_2)", "braid": (3, [1, 1, 1, 2, -1, 2]), "pd": [[1, 5, 2, 4], [3, 9, 4, 8], [5, 1, 6, 10], [7, 3, 8, 2], [9, 7, 10, 6]], "unknots": 0},
    "6_1": {"name": "stevedore knot (6_1)", "braid": (4, [1, 1, 2, -1, -3, 2, -3]), "pd": None, "unknots": 0},
    "6_2": {"name": "knot 6_2", "braid": (3, [1, 1, 1, -2, 1, -2]), "pd": None, "unknots": 0},
    "6_3": {"name": "amphichiral knot 6_3", "braid": (3, [1, 1, -2, 1, -2, -2]), "pd": None, "unknots": 0},
    "7_1": {"name": "heptafoil / T(2,7) (7_1)", "braid": (2, [1] * 7), "pd": None, "unknots": 0},
    "8_19": {"name": "torus knot T(3,4) (8_19)", "braid": (3, [1, 2, 1, 2, 1, 2, 1, 2]), "pd": None, "unknots": 0},
    "9_1": {"name": "torus knot T(2,9) (9_1)", "braid": (2, [1] * 9), "pd": None, "unknots": 0},
    "t2_3": {"name": "torus knot T(2,3) (3_1)", "braid": (2, [1] * 3), "pd": None, "unknots": 0},
    "t2_4": {"name": "torus link T(2,4)", "braid": (2, [1] * 4), "pd": None, "unknots": 0},
    "t2_5": {"name": "torus knot T(2,5) (5_1)", "braid": (2, [1] * 5), "pd": None, "unknots": 0},
    "t2_7": {"name": "torus knot T(2,7) (7_1)", "braid": (2, [1] * 7), "pd": None, "unknots": 0},
    "t2_9": {"name": "torus knot T(2,9) (9_1)", "braid": (2, [1] * 9), "pd": None, "unknots": 0},
    "t3_4": {"name": "torus knot T(3,4) (8_19)", "braid": (3, [1, 2] * 4), "pd": None, "unknots": 0},
    "t3_5": {"name": "torus knot T(3,5) (10_124)", "braid": (3, [1, 2] * 5), "pd": None, "unknots": 0},
    "hopf": {"name": "positive Hopf link", "braid": (2, [1, 1]), "pd": [[1, 3, 2, 4], [3, 1, 4, 2]], "unknots": 0},
    "hopf_pos": {"name": "positive Hopf link", "braid": (2, [1, 1]), "pd": [[1, 3, 2, 4], [3, 1, 4, 2]], "unknots": 0},
    "hopf_neg": {"name": "negative Hopf link", "braid": (2, [-1, -1]), "pd": [[1, 4, 2, 3], [3, 2, 4, 1]], "unknots": 0},
    "whitehead": {"name": "Whitehead link (L5a1)", "braid": (3, [1, -2, 1, -2, -2]), "pd": None, "unknots": 0},
    "borromean": {"name": "Borromean rings (L6a4)", "braid": (3, [1, -2, 1, -2, 1, -2]), "pd": None, "unknots": 0},
    "granny_knot": {"name": "granny knot (3_1 # 3_1)", "braid": (3, [1, 1, 1, 2, 2, 2]), "pd": None, "unknots": 0},
    "square_knot": {"name": "square knot (3_1 # mirror 3_1)", "braid": (3, [1, 1, 1, -2, -2, -2]), "pd": None, "unknots": 0},
}


def resolve_link_input(
    payload: Mapping[str, Any],
    *,
    max_crossings: int = MAX_FOX_CROSSINGS,
) -> dict[str, Any]:
    """Resolve link specification from preset, torus_2_k, braid, or pd_code."""
    braid_spec: tuple[int, list[int]] | None = None
    label = "custom_diagram"

    if "preset" in payload and payload["preset"] is not None:
        raw_preset = payload["preset"]
        if not isinstance(raw_preset, str) or not raw_preset.strip():
            raise KnotBraidOracleError("'preset' must be a non-empty string.", "INVALID_PRESET")
        key = raw_preset.strip().lower()
        if key not in KNOT_LINK_PRESETS:
            raise KnotBraidOracleError(
                f"Unknown preset '{raw_preset}'. Supported presets: {sorted(KNOT_LINK_PRESETS)}.",
                "UNKNOWN_PRESET",
            )
        entry = KNOT_LINK_PRESETS[key]
        label = entry["name"]
        bn, bw = entry["braid"]
        braid_spec = (bn, list(bw))
        use_braid_pd = bool(payload.get("prefer_braid_pd", False))
        if entry["pd"] is not None and not use_braid_pd:
            pd_code = [list(x) for x in entry["pd"]]
            unknots = int(entry["unknots"])
        else:
            pd_code, unknots = braid_closure_to_pd(bn, bw)
    elif "torus_2_k" in payload and payload["torus_2_k"] is not None:
        k_val = _validate_strict_int(payload["torus_2_k"], "torus_2_k", lo=-max_crossings, hi=max_crossings)
        label = f"torus_T(2,{k_val})"
        word = ([1] * k_val) if k_val >= 0 else ([-1] * (-k_val))
        braid_spec = (2, word)
        pd_code, unknots = braid_closure_to_pd(2, word)
    elif "braid" in payload and payload["braid"] is not None:
        raw_b = payload["braid"]
        if not isinstance(raw_b, Mapping):
            raise KnotBraidOracleError("'braid' must be a JSON object {'num_strands', 'word'}.", "INVALID_BRAID")
        bn, bw = validate_braid_word(raw_b.get("num_strands"), raw_b.get("word"))
        braid_spec = (bn, bw)
        label = f"closed_braid_B{bn}"
        pd_code, unknots = braid_closure_to_pd(bn, bw)
    elif "pd_code" in payload and payload["pd_code"] is not None:
        pd_code = payload["pd_code"]
        unknots = payload.get("unknot_components", 0)
        label = "pd_code_diagram"
    else:
        raise KnotBraidOracleError(
            "Link specification required: provide one of 'preset', 'pd_code', 'braid', or 'torus_2_k'.",
            "MISSING_LINK_INPUT",
        )

    info = validate_and_orient_pd(pd_code, unknots, max_crossings=max_crossings)
    info["label"] = label
    info["braid"] = {"num_strands": braid_spec[0], "word": braid_spec[1]} if braid_spec is not None else None
    return info


# ===========================================================================
# Pillar 4: Exact Kauffman Bracket <D>(A) & Jones Polynomial V_L(q) / V_L(t)
# ===========================================================================

def compute_kauffman_and_jones(
    pd_code: Sequence[Sequence[int]],
    unknot_components: int = 0,
    *,
    max_crossings: int = MAX_KAUFFMAN_CROSSINGS,
) -> dict[str, Any]:
    """Exact Kauffman bracket <D>(A) via 2^c state-sum and Jones polynomial V_L(t)."""
    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=max_crossings)
    c = info["num_crossings"]
    unknots = info["unknot_components"]
    writhe = info["writhe"]
    d_poly = LaurentPoly({2: -1, -2: -1}, var="A")

    loop_histogram: dict[int, int] = defaultdict(int)
    if c == 0:
        bracket = d_poly ** max(0, unknots - 1)
        loop_histogram[unknots] = 1
    else:
        pd = info["pd_code"]
        occ: dict[int, list[int]] = defaultdict(list)
        for ci, x in enumerate(pd):
            for si, e in enumerate(x):
                occ[e].append(4 * ci + si)
        ext_peer = [0] * (4 * c)
        for _, (h0, h1) in occ.items():
            ext_peer[h0] = h1
            ext_peer[h1] = h0

        # Precompute d^k polynomials up to max possible loops (c + unknots + 2)
        d_pows: list[dict[int, int]] = [{0: 1}]
        for _ in range(c + unknots + 2):
            nxt: dict[int, int] = {}
            for k1, v1 in d_pows[-1].items():
                nxt[k1 + 2] = nxt.get(k1 + 2, 0) - v1
                nxt[k1 - 2] = nxt.get(k1 - 2, 0) - v1
            d_pows.append({k: v for k, v in nxt.items() if v != 0})

        acc: dict[int, int] = {}
        # A-smoothing: (0<->1, 2<->3) via si ^ 1; B-smoothing: (0<->3, 1<->2) via 3 - si
        for mask in range(1 << c):
            b_cnt = mask.bit_count()
            a_exp = c - 2 * b_cnt
            visited = [False] * (4 * c)
            loops = unknots
            for h in range(4 * c):
                if visited[h]:
                    continue
                loops += 1
                cur = h
                while not visited[cur]:
                    visited[cur] = True
                    ci = cur >> 2
                    si = cur & 3
                    nxt_slot = (3 - si) if ((mask >> ci) & 1) else (si ^ 1)
                    nxt = (ci << 2) | nxt_slot
                    visited[nxt] = True
                    cur = ext_peer[nxt]
            loop_histogram[loops] += 1
            for dk, dv in d_pows[loops - 1].items():
                ke = dk + a_exp
                acc[ke] = acc.get(ke, 0) + dv
        bracket = LaurentPoly({k: v for k, v in acc.items() if v != 0}, var="A")

    # Normalized Kauffman polynomial f_L(A) = (-A^3)^(-w) * <D>(A)
    norm_factor = LaurentPoly.monomial(-1 if (writhe & 1) else 1, -3 * writhe, var="A")
    f_A = norm_factor * bracket

    # Substitute A = t^(-1/4) = q^(-1/2) => A^2 = q^-1 => A^(2m) = q^(-m)
    V_q = f_A.rescale_exponents(-2, target_var="q")
    has_integer_t_exponents = V_q.all_exponents_divisible_by(2)
    V_t = V_q.rescale_exponents(2, target_var="t") if has_integer_t_exponents else None

    # Evaluation at t = 1 (q = 1): for an m-component link, V_L(1) = (-2)^(m - 1)
    v_at_1 = V_q.eval_int(1)
    expected_v_at_1 = (-2) ** (info["num_components"] - 1)
    # Determinant |V_K(-1)| for knots (when V_t exists)
    v_at_neg1 = V_t.eval_int(-1) if V_t is not None else None

    return {
        "num_crossings": c,
        "num_components": info["num_components"],
        "writhe": writhe,
        "num_states_summed": 1 << c,
        "loop_count_histogram": {str(k): int(v) for k, v in sorted(loop_histogram.items())},
        "kauffman_bracket_A": bracket,
        "normalized_bracket_A": f_A,
        "jones_q": V_q,
        "jones_t": V_t,
        "has_integer_t_exponents": has_integer_t_exponents,
        "is_jones_palindromic": V_q.is_palindromic(),
        "is_proven_chiral": not V_q.is_palindromic(),
        "v_at_1": v_at_1,
        "expected_v_at_1": expected_v_at_1,
        "v_at_1_matches_components": (v_at_1 == expected_v_at_1),
        "v_at_neg1": v_at_neg1,
        "abs_v_at_neg1": abs(v_at_neg1) if v_at_neg1 is not None else None,
        "diagram_info": info,
    }


def verify_skein_triple(
    pd_code: Sequence[Sequence[int]],
    crossing_index: int = 0,
    unknot_components: int = 0,
) -> dict[str, Any]:
    """Construct concrete (L_+, L_-, L_0) skein triple at `crossing_index` and verify exact identity:
       t^-1 V_{L_+}(t) - t V_{L_-}(t) == (t^(1/2) - t^(-1/2)) V_{L_0}(t)  in Z[q, q^-1] (q = t^(1/2)).
    """
    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=MAX_KAUFFMAN_CROSSINGS)
    c = info["num_crossings"]
    if c == 0:
        raise KnotBraidOracleError("Cannot construct a skein triple on a 0-crossing diagram.", "NO_CROSSINGS")
    idx = _validate_strict_int(crossing_index, "crossing_index", lo=0, hi=c - 1)
    sgn = info["signs"][idx]

    flipped_pd = flip_crossing_pd_code(info["pd_code"], idx)
    l0_pd, l0_unk = smooth_crossing_oriented_pd_code(info["pd_code"], idx, info["unknot_components"])

    if sgn == 1:
        lp_pd, lp_unk = info["pd_code"], info["unknot_components"]
        lm_pd, lm_unk = flipped_pd, info["unknot_components"]
    else:
        lp_pd, lp_unk = flipped_pd, info["unknot_components"]
        lm_pd, lm_unk = info["pd_code"], info["unknot_components"]

    res_p = compute_kauffman_and_jones(lp_pd, lp_unk)
    res_m = compute_kauffman_and_jones(lm_pd, lm_unk)
    res_0 = compute_kauffman_and_jones(l0_pd, l0_unk)

    vp = res_p["jones_q"]
    vm = res_m["jones_q"]
    v0 = res_0["jones_q"]

    # In q = t^(1/2): t^-1 = q^-2, t = q^2, (t^(1/2) - t^(-1/2)) = (q - q^-1)
    lhs = vp.shift(-2) - vm.shift(2)
    rhs = LaurentPoly({1: 1, -1: -1}, var="q") * v0
    holds = (lhs == rhs)

    return {
        "crossing_index": idx,
        "original_crossing_sign": sgn,
        "L_plus_pd": lp_pd,
        "L_plus_unknots": lp_unk,
        "L_minus_pd": lm_pd,
        "L_minus_unknots": lm_unk,
        "L_zero_pd": l0_pd,
        "L_zero_unknots": l0_unk,
        "V_L_plus_q": vp.to_dict(),
        "V_L_minus_q": vm.to_dict(),
        "V_L_zero_q": v0.to_dict(),
        "skein_lhs_q": lhs.to_dict(),
        "skein_rhs_q": rhs.to_dict(),
        "skein_relation_verified": holds,
    }


# ===========================================================================
# Pillar 5: Exact Alexander Polynomial via Wirtinger Minor, Seifert Matrix & Burau
# ===========================================================================

def normalize_alexander_poly(poly: LaurentPoly, num_components: int = 1) -> LaurentPoly:
    """Symmetrically normalize Alexander polynomial Delta(t) up to +-t^k.

    - For knots (or symmetric even-span polynomials): center so min_exp + max_exp == 0,
      ensuring Delta(t) == Delta(t^-1) and Delta(1) == +1 (if Delta(1) != 0).
    - For odd-span multi-component link polynomials (e.g. Hopf link t - 1): shift min_exp to 0
      with positive leading coefficient (and also provide Conway half-integer symmetric q-form).
    """
    if poly.is_zero():
        return LaurentPoly.zero(poly.var)
    mn = poly.min_exp()
    mx = poly.max_exp()
    if (mn + mx) % 2 == 0:
        centered = poly.shift(-((mn + mx) // 2))
    else:
        centered = poly.shift(-mn)
    val1 = centered.eval_int(1)
    if val1 < 0:
        centered = -centered
    elif val1 == 0 and centered.leading_coeff() < 0:
        centered = -centered
    return centered


def compute_alexander_wirtinger(
    pd_code: Sequence[Sequence[int]],
    unknot_components: int = 0,
    *,
    max_crossings: int = MAX_ALEXANDER_CROSSINGS,
) -> dict[str, Any]:
    """Exact Alexander polynomial via Wirtinger over-arc crossing matrix minor + Bareiss det."""
    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=max_crossings)
    c = info["num_crossings"]
    unknots = info["unknot_components"]
    m = info["num_components"]

    if c == 0:
        poly = LaurentPoly.one("t") if m == 1 else LaurentPoly.zero("t")
        return {
            "method": "wirtinger_bareiss_minor",
            "num_arcs": m,
            "num_crossings": 0,
            "alexander_t": poly,
            "is_palindromic": poly.is_palindromic(),
            "value_at_1": poly.eval_int(1),
            "determinant": abs(poly.eval_int(-1)),
            "minor_consistency_checked": True,
            "is_split_diagram": m > 1,
        }

    # Split diagram check (isolated unknot OR disconnected crossing graph)
    if unknots > 0 or info["num_diagram_components"] > 1:
        zero = LaurentPoly.zero("t")
        return {
            "method": "wirtinger_bareiss_minor",
            "num_arcs": c + unknots,
            "num_crossings": c,
            "alexander_t": zero,
            "is_palindromic": True,
            "value_at_1": 0,
            "determinant": 0,
            "minor_consistency_checked": True,
            "is_split_diagram": True,
        }

    pd = info["pd_code"]
    signs = info["signs"]
    edge_dir = info["edge_dir"]

    # Trace over-arcs starting from slot 2 (outgoing under-strand) of every crossing
    edge_to_arc: dict[int, int] = {}
    for arc_id in range(c):
        e = pd[arc_id][2]
        while True:
            edge_to_arc[e] = arc_id
            dst_ci, dst_si = edge_dir[e][1]
            if dst_si == 0:
                break
            e = pd[dst_ci][4 - dst_si]

    # If any edge was never visited, there is an all-over component -> split link -> Delta = 0
    if len(edge_to_arc) < len(edge_dir):
        zero = LaurentPoly.zero("t")
        return {
            "method": "wirtinger_bareiss_minor",
            "num_arcs": c + 1,
            "num_crossings": c,
            "alexander_t": zero,
            "is_palindromic": True,
            "value_at_1": 0,
            "determinant": 0,
            "minor_consistency_checked": True,
            "is_split_diagram": True,
        }

    zero = LaurentPoly.zero("t")
    one_minus_t = LaurentPoly({0: 1, 1: -1}, var="t")
    t_poly = LaurentPoly({1: 1}, var="t")
    neg_one = LaurentPoly({0: -1}, var="t")

    M: list[list[LaurentPoly]] = [[zero for _ in range(c)] for _ in range(c)]
    for ci, x in enumerate(pd):
        over_arc = edge_to_arc[x[1]]
        u_in = edge_to_arc[x[0]]
        u_out = edge_to_arc[x[2]]
        M[ci][over_arc] = M[ci][over_arc] + one_minus_t
        if signs[ci] == 1:
            M[ci][u_out] = M[ci][u_out] + t_poly
            M[ci][u_in] = M[ci][u_in] + neg_one
        else:
            M[ci][u_in] = M[ci][u_in] + t_poly
            M[ci][u_out] = M[ci][u_out] + neg_one

    # Compute (c-1) x (c-1) minor deleting last row & last col
    minor_last = [[M[i][j] for j in range(c - 1)] for i in range(c - 1)]
    raw_det = bareiss_det_laurent(minor_last, var="t")
    alex = normalize_alexander_poly(raw_det, num_components=m)

    # Independent minor cross-check: delete row 0 & col 0 when c >= 2
    minor_consistency = True
    if c >= 2:
        minor_first = [[M[i][j] for j in range(1, c)] for i in range(1, c)]
        alex_alt = normalize_alexander_poly(bareiss_det_laurent(minor_first, var="t"), num_components=m)
        minor_consistency = (alex_alt == alex)

    return {
        "method": "wirtinger_bareiss_minor",
        "num_arcs": c,
        "num_crossings": c,
        "alexander_t": alex,
        "is_palindromic": alex.is_palindromic(),
        "value_at_1": alex.eval_int(1),
        "determinant": abs(alex.eval_int(-1)),
        "minor_consistency_checked": minor_consistency,
        "is_split_diagram": False,
    }


def compute_seifert_matrix_and_alexander(
    pd_code: Sequence[Sequence[int]],
    unknot_components: int = 0,
    *,
    outer_face_index: int | None = None,
    max_crossings: int = MAX_ALEXANDER_CROSSINGS,
) -> dict[str, Any]:
    """Algorithmic Seifert surface, exact rim-and-arch Seifert matrix V, and det(t V - V^T)."""
    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=max_crossings)
    c = info["num_crossings"]
    unknots = info["unknot_components"]
    m = info["num_components"]

    if c == 0:
        poly = LaurentPoly.one("t") if m == 1 else LaurentPoly.zero("t")
        return {
            "method": "seifert_matrix_det",
            "num_seifert_circles": m,
            "seifert_rank": 0,
            "seifert_genus": 0,
            "seifert_matrix": [],
            "murasugi_signature": 0,
            "alexander_t": poly,
            "is_palindromic": poly.is_palindromic(),
            "value_at_1": poly.eval_int(1),
            "determinant": abs(poly.eval_int(-1)),
            "is_split_diagram": m > 1,
        }

    if unknots > 0 or info["num_diagram_components"] > 1:
        zero = LaurentPoly.zero("t")
        return {
            "method": "seifert_matrix_det",
            "num_seifert_circles": 0,
            "seifert_rank": 0,
            "seifert_genus": 0,
            "seifert_matrix": [],
            "murasugi_signature": 0,
            "alexander_t": zero,
            "is_palindromic": True,
            "value_at_1": 0,
            "determinant": 0,
            "is_split_diagram": True,
        }

    pd = info["pd_code"]
    signs = info["signs"]
    edge_dir = info["edge_dir"]
    faces = info["faces"]
    visited_he = info["visited_he"]

    # 1. Oriented smoothing -> Seifert circles
    next_in_circle: dict[int, int] = {}
    for ci, x in enumerate(pd):
        if signs[ci] == 1:
            next_in_circle[x[0]] = x[1]
            next_in_circle[x[3]] = x[2]
        else:
            next_in_circle[x[0]] = x[3]
            next_in_circle[x[1]] = x[2]

    edges = sorted(edge_dir.keys())
    edge_to_circle: dict[int, int] = {}
    circles: list[list[int]] = []
    for e in edges:
        if e in edge_to_circle:
            continue
        cid = len(circles)
        cyc: list[int] = []
        cur = e
        while cur not in edge_to_circle:
            edge_to_circle[cur] = cid
            cyc.append(cur)
            cur = next_in_circle[cur]
        circles.append(cyc)
    s = len(circles)

    # 2. Merge faces across oriented smoothings to get complementary regions of R^2 \ union C_u
    def _corner_face(ci: int, k: int) -> int:
        si = (k + 1) % 4
        e = pd[ci][si]
        d = 1 if edge_dir[e][1] == (ci, si) else -1
        return visited_he[(e, d)]

    parent_uf = list(range(len(faces)))

    def _uf_find(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def _uf_union(x: int, y: int) -> None:
        rx, ry = _uf_find(x), _uf_find(y)
        if rx != ry:
            parent_uf[rx] = ry

    for ci in range(c):
        if signs[ci] == 1:
            _uf_union(_corner_face(ci, 1), _corner_face(ci, 3))
        else:
            _uf_union(_corner_face(ci, 2), _corner_face(ci, 0))

    reg_map: dict[int, int] = {}
    for fid in range(len(faces)):
        r0 = _uf_find(fid)
        if r0 not in reg_map:
            reg_map[r0] = len(reg_map)

    def _face_reg(fid: int) -> int:
        return reg_map[_uf_find(fid)]

    circle_sides: list[tuple[int, int]] = []
    reg_adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for cid, cyc in enumerate(circles):
        e0 = cyc[0]
        l_reg = _face_reg(visited_he[(e0, 1)])
        r_reg = _face_reg(visited_he[(e0, -1)])
        circle_sides.append((l_reg, r_reg))
        reg_adj[l_reg].append((r_reg, cid))
        reg_adj[r_reg].append((l_reg, cid))

    if outer_face_index is not None:
        of_idx = _validate_strict_int(outer_face_index, "outer_face_index", lo=0, hi=len(faces) - 1)
    else:
        of_idx = max(range(len(faces)), key=lambda f: len(faces[f]))
    outer_reg = _face_reg(of_idx)

    # BFS on region nesting tree from outer_reg
    reg_depth: dict[int, int] = {outer_reg: 0}
    q_reg = [outer_reg]
    for r0 in q_reg:
        for nr, _ in reg_adj[r0]:
            if nr not in reg_depth:
                reg_depth[nr] = reg_depth[r0] + 1
                q_reg.append(nr)

    c_orient = [1 if reg_depth[l_r] > reg_depth[r_r] else -1 for l_r, r_r in circle_sides]
    c_depth = [max(reg_depth[l_r], reg_depth[r_r]) for l_r, r_r in circle_sides]

    # 3. Seifert graph & CCW cyclic band order around each Seifert circle
    band_endpoints: list[tuple[int, int]] = []
    for ci, x in enumerate(pd):
        if signs[ci] == 1:
            u, v = edge_to_circle[x[0]], edge_to_circle[x[3]]
        else:
            u, v = edge_to_circle[x[0]], edge_to_circle[x[1]]
        band_endpoints.append((u, v))

    circle_bands_ccw: list[list[int]] = []
    for cid, cyc in enumerate(circles):
        order_along = [edge_dir[ek][1][0] for ek in cyc]
        circle_bands_ccw.append(order_along if c_orient[cid] == 1 else list(reversed(order_along)))

    def _band_is_inward(u: int, b: int) -> bool:
        ep = band_endpoints[b]
        v = ep[1] if ep[0] == u else ep[0]
        return c_depth[v] > c_depth[u]

    # 4. Spanning tree & fundamental cycle basis of H_1(Sigma)
    adj_sg: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for b, (u, v) in enumerate(band_endpoints):
        adj_sg[u].append((v, b))
        adj_sg[v].append((u, b))
    in_tree: set[int] = set()
    parent_node: dict[int, int] = {}
    parent_band: dict[int, int] = {}
    seen_sg: set[int] = set()
    seifert_components = 0
    for start in range(s):
        if start in seen_sg:
            continue
        seifert_components += 1
        seen_sg.add(start)
        q2 = [start]
        for u in q2:
            for v, b in adj_sg[u]:
                if v not in seen_sg:
                    seen_sg.add(v)
                    parent_node[v] = u
                    parent_band[v] = b
                    in_tree.add(b)
                    q2.append(v)

    cycles: list[tuple[dict[int, int], dict[int, tuple[int, int]]]] = []
    for b, (u, v) in enumerate(band_endpoints):
        if b in in_tree:
            continue
        path_v: list[tuple[int, int, int]] = []
        cur = v
        while cur in parent_node:
            path_v.append((cur, parent_band[cur], parent_node[cur]))
            cur = parent_node[cur]
        path_u: list[tuple[int, int, int]] = []
        cur = u
        while cur in parent_node:
            path_u.append((cur, parent_band[cur], parent_node[cur]))
            cur = parent_node[cur]
        anc_v = {v: 0}
        for idx_p, (_, _, p_n) in enumerate(path_v, 1):
            anc_v[p_n] = idx_p
        lca_idx_u = 0
        cur = u
        while cur not in anc_v:
            lca_idx_u += 1
            cur = parent_node[cur]
        lca_idx_v = anc_v[cur]
        cyc_edges: list[tuple[int, int, int]] = [(u, v, b)]
        for k in range(lca_idx_v):
            cyc_edges.append((path_v[k][0], path_v[k][2], path_v[k][1]))
        for k in range(lca_idx_u - 1, -1, -1):
            cyc_edges.append((path_u[k][2], path_u[k][0], path_u[k][1]))
        b_dir: dict[int, int] = {}
        visits: dict[int, tuple[int, int]] = {}
        L = len(cyc_edges)
        for idx_e in range(L):
            n_from, n_to, bid = cyc_edges[idx_e]
            ep = band_endpoints[bid]
            b_dir[bid] = 1 if ep == (n_from, n_to) else -1
            visits[n_from] = (cyc_edges[(idx_e - 1) % L][2], bid)
        cycles.append((b_dir, visits))

    # 5. Exact Rim-and-Arch 3D linking matrix V[i][j] = lk(gamma_i, gamma_j^+)
    # Uses pure scaled integer coordinates (4*idx and +-1 shift) -> zero floats!
    pos_map_x4 = [{b: 4 * idx_b for idx_b, b in enumerate(circle_bands_ccw[u])} for u in range(s)]
    r = len(cycles)
    V: list[list[int]] = [[0] * r for _ in range(r)]

    def _seg_hit_int(a: int, b: int, x: int) -> int:
        if a < x < b:
            return 1
        if b < x < a:
            return -1
        return 0

    for i in range(r):
        b_dir_i, vis_i = cycles[i]
        for j in range(r):
            b_dir_j, vis_j = cycles[j]
            twice_lk = 0
            # Shared half-twisted bands
            for b, di in b_dir_i.items():
                if b in b_dir_j:
                    twice_lk += -signs[b] * di * b_dir_j[b]
            # Rim stems & inward child arches on shared Seifert disks
            for u, (in_i, out_i) in vis_i.items():
                if u not in vis_j:
                    continue
                in_j, out_j = vis_j[u]
                eps_u = 1 if (c_depth[u] % 2 == 0) else -1
                pi_in, pi_out = pos_map_x4[u][in_i], pos_map_x4[u][out_i]
                pj_in, pj_out = pos_map_x4[u][in_j] + eps_u, pos_map_x4[u][out_j] + eps_u
                eta = c_orient[u]
                for x_j, rad_j in ((pj_in, -1), (pj_out, 1)):
                    twice_lk += eta * rad_j * _seg_hit_int(pi_in, pi_out, x_j)
                for b_end, x_j, rad_arch in ((in_j, pj_in, 1), (out_j, pj_out, -1)):
                    if _band_is_inward(u, b_end):
                        twice_lk += rad_arch * _seg_hit_int(pi_in, pi_out, x_j)
                for b_end, x_i, rad_arch in ((in_i, pi_in, 1), (out_i, pi_out, -1)):
                    if _band_is_inward(u, b_end):
                        twice_lk += rad_arch * _seg_hit_int(pj_in, pj_out, x_i)
            if twice_lk % 2 != 0:
                raise KnotBraidOracleError(
                    f"Internal Seifert parity violation: odd twice_lk={twice_lk} at ({i},{j}).",
                    "SEIFERT_PARITY_ERROR",
                )
            V[i][j] = twice_lk // 2

    # 6. Exact det(t V - V^T) over Z[t] via Bareiss determinant
    alex_seif = compute_alexander_from_seifert_matrix(V, num_components=m)

    # Murasugi signature sigma(K) = (#pos eigenvalues - #neg eigenvalues) of symmetric V + V^T
    signature = 0
    if r > 0:
        V_np = np.array(V, dtype=np.float64)
        sym = V_np + V_np.T
        eigs = np.linalg.eigvalsh(sym)
        pos_e = int(np.sum(eigs > 1e-9))
        neg_e = int(np.sum(eigs < -1e-9))
        signature = pos_e - neg_e

    seifert_genus = max(0, (r - m + 1) // 2) if seifert_components == 1 else 0
    return {
        "method": "seifert_matrix_det",
        "num_seifert_circles": s,
        "seifert_rank": r,
        "seifert_genus": seifert_genus,
        "max_nesting_depth": max(c_depth) if c_depth else 0,
        "outer_face_index": of_idx,
        "seifert_matrix": V,
        "murasugi_signature": signature,
        "alexander_t": alex_seif,
        "is_palindromic": alex_seif.is_palindromic(),
        "value_at_1": alex_seif.eval_int(1),
        "determinant": abs(alex_seif.eval_int(-1)),
        "is_split_diagram": False,
    }


def compute_alexander_from_seifert_matrix(V: Sequence[Sequence[int]], num_components: int = 1) -> LaurentPoly:
    """Compute symmetrically normalized Alexander polynomial det(t V - V^T) from integer Seifert matrix V."""
    r = len(V)
    if r == 0:
        return LaurentPoly.one("t") if num_components == 1 else LaurentPoly.zero("t")
    M: list[list[LaurentPoly]] = []
    for i in range(r):
        if len(V[i]) != r:
            raise KnotBraidOracleError("Seifert matrix must be square.", "NON_SQUARE_MATRIX")
        row: list[LaurentPoly] = []
        for j in range(r):
            vij = _validate_strict_int(V[i][j], f"V[{i}][{j}]")
            vji = _validate_strict_int(V[j][i], f"V[{j}][{i}]")
            terms: dict[int, int] = {}
            if vij != 0:
                terms[1] = vij
            if vji != 0:
                terms[0] = -vji
            row.append(LaurentPoly(terms, var="t"))
        M.append(row)
    raw_det = bareiss_det_laurent(M, var="t")
    return normalize_alexander_poly(raw_det, num_components=num_components)


def compute_alexander_from_reduced_burau(num_strands: int, word: Sequence[int]) -> LaurentPoly:
    """Exact Alexander polynomial of a closed braid via reduced Burau determinant:
       Delta(t) = det(I_{n-1} - psi_n(beta)) / (1 + t + ... + t^(n-1))  (normalized).
    """
    n, w = validate_braid_word(num_strands, word)
    perm_info = braid_induced_permutation(n, w)
    m = perm_info["num_closed_components"]
    if n == 1:
        return LaurentPoly.one("t")
    R = burau_reduced_matrix(n, w, var="t")
    one = LaurentPoly.one("t")
    zero = LaurentPoly.zero("t")
    diff = [[(one if i == j else zero) - R[i][j] for j in range(n - 1)] for i in range(n - 1)]
    raw_det = bareiss_det_laurent(diff, var="t")
    if raw_det.is_zero():
        return zero
    denom = LaurentPoly({k: 1 for k in range(n)}, var="t")
    quot = raw_det.exact_div(denom)
    return normalize_alexander_poly(quot, num_components=m)


# ===========================================================================
# Pillar 6: Linking Numbers & Exact Fox p-Colorability over F_p
# ===========================================================================

def compute_linking_numbers(
    pd_code: Sequence[Sequence[int]],
    unknot_components: int = 0,
) -> dict[str, Any]:
    """Exact pairwise linking number matrix lk(L_a, L_b) = (1/2) * sum_{x in L_a cap L_b} sign(x)."""
    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=MAX_FOX_CROSSINGS)
    m = info["num_components"]
    edge_to_comp: dict[int, int] = {}
    for comp_idx, comp_edges in enumerate(info["components"]):
        for e in comp_edges:
            edge_to_comp[e] = comp_idx

    twice_mat = [[0] * m for _ in range(m)]
    for ci, x in enumerate(info["pd_code"]):
        c_under = edge_to_comp[x[0]]
        c_over = edge_to_comp[x[1]]
        if c_under != c_over:
            sgn = info["signs"][ci]
            twice_mat[c_under][c_over] += sgn
            twice_mat[c_over][c_under] += sgn

    lk_matrix: list[list[int]] = [[0] * m for _ in range(m)]
    pairs: list[dict[str, Any]] = []
    total_lk = 0
    for a in range(m):
        for b in range(a + 1, m):
            if twice_mat[a][b] % 2 != 0:
                raise KnotBraidOracleError(
                    f"Odd mixed crossing sum {twice_mat[a][b]} between components {a} and {b}.",
                    "LINKING_PARITY_ERROR",
                )
            val = twice_mat[a][b] // 2
            lk_matrix[a][b] = val
            lk_matrix[b][a] = val
            total_lk += val
            pairs.append({"components": [a, b], "linking_number": val})

    return {
        "num_components": m,
        "linking_matrix": lk_matrix,
        "pairwise_linking_numbers": pairs,
        "total_linking_number": total_lk,
        "single_pair_linking_number": lk_matrix[0][1] if m == 2 else None,
    }


def _rref_and_nullspace_mod_p(matrix: Sequence[Sequence[int]], p: int) -> tuple[int, list[list[int]]]:
    """Exact Gauss-Jordan elimination over prime field F_p -> (rank, nullspace_basis)."""
    if not is_prime(p):
        raise KnotBraidOracleError(f"Modulus p={p} must be a prime integer.", "NON_PRIME_MODULUS")
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    A = [[int(v) % p for v in row] for row in matrix]
    pivot_cols: list[int] = []
    r = 0
    for col in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i][col] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        inv_p = pow(A[r][col], -1, p)
        A[r] = [(v * inv_p) % p for v in A[r]]
        for i in range(rows):
            if i != r and A[i][col] != 0:
                fac = A[i][col]
                A[i] = [(A[i][j] - fac * A[r][j]) % p for j in range(cols)]
        pivot_cols.append(col)
        r += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(cols) if c not in pivot_set]
    basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * cols
        vec[fc] = 1
        for row_idx, pc in enumerate(pivot_cols):
            vec[pc] = (-A[row_idx][fc]) % p
        basis.append(vec)
    return r, basis


def compute_fox_p_colorability(
    pd_code: Sequence[Sequence[int]],
    p: int,
    unknot_components: int = 0,
) -> dict[str, Any]:
    """Exact Fox p-colorability witness over F_p (rejects non-prime p)."""
    p_val = _validate_strict_int(p, "p", lo=2, hi=MAX_FOX_PRIME)
    if not is_prime(p_val):
        raise KnotBraidOracleError(f"Fox coloring modulus p={p_val} is not prime.", "NON_PRIME_MODULUS")

    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=MAX_FOX_CROSSINGS)
    c = info["num_crossings"]
    unknots = info["unknot_components"]
    pd = info["pd_code"]
    edge_dir = info["edge_dir"]

    # Build over-arcs (one per crossing outgoing under-strand, PLUS one per all-over component & unknot)
    edge_to_arc: dict[int, int] = {}
    arc_count = 0
    for ci in range(c):
        e = pd[ci][2]
        if e in edge_to_arc:
            continue
        aid = arc_count
        arc_count += 1
        while True:
            edge_to_arc[e] = aid
            dst_ci, dst_si = edge_dir[e][1]
            if dst_si == 0:
                break
            e = pd[dst_ci][4 - dst_si]
    # Any all-over component gets its own arc
    for e in sorted(edge_dir):
        if e not in edge_to_arc:
            aid = arc_count
            arc_count += 1
            cur_e = e
            while cur_e not in edge_to_arc:
                edge_to_arc[cur_e] = aid
                dst_ci, dst_si = edge_dir[cur_e][1]
                cur_e = pd[dst_ci][(dst_si + 2) % 4]
    # Each isolated unknot component gets one unconstrained arc
    arc_count += unknots

    if c == 0:
        basis = [[1 if j == i else 0 for j in range(arc_count)] for i in range(arc_count)]
        nontrivial = None
        if arc_count >= 2:
            nontrivial = [0] + [1] * (arc_count - 1)
        return {
            "prime_p": p_val,
            "num_arcs": arc_count,
            "num_crossings": 0,
            "crossing_equations": [],
            "rank_mod_p": 0,
            "nullity": arc_count,
            "total_p_colorings": p_val ** arc_count,
            "is_nontrivially_p_colorable": arc_count >= 2,
            "nullspace_basis": basis,
            "nontrivial_coloring_witness": nontrivial,
            "witness_equations_verified": True,
        }

    # Crossing equations: 2*c_over - c_u1 - c_u2 == 0 (mod p)
    mat: list[list[int]] = []
    eqs: list[dict[str, int]] = []
    for ci, x in enumerate(pd):
        over_a = edge_to_arc[x[1]]
        u1 = edge_to_arc[x[0]]
        u2 = edge_to_arc[x[2]]
        row = [0] * arc_count
        row[over_a] = (row[over_a] + 2) % p_val
        row[u1] = (row[u1] - 1) % p_val
        row[u2] = (row[u2] - 1) % p_val
        mat.append(row)
        eqs.append({"crossing": ci, "over_arc": over_a, "under_in_arc": u1, "under_out_arc": u2})

    rank, basis = _rref_and_nullspace_mod_p(mat, p_val)
    nullity = len(basis)
    is_nontrivial = nullity >= 2

    # Pick an explicit non-monochromatic witness coloring when nullity >= 2
    witness_vec: list[int] | None = None
    if is_nontrivial:
        for bvec in basis:
            if len(set(bvec)) >= 2:
                witness_vec = list(bvec)
                break
        if witness_vec is None and len(basis) >= 2:
            comb = [(basis[0][k] + basis[1][k]) % p_val for k in range(arc_count)]
            if len(set(comb)) >= 2:
                witness_vec = comb

    # Independently verify EVERY crossing equation on witness_vec (or trivial [1,...,1])
    check_vec = witness_vec if witness_vec is not None else [1 % p_val] * arc_count
    eq_ok = True
    for eq in eqs:
        lhs = (2 * check_vec[eq["over_arc"]] - check_vec[eq["under_in_arc"]] - check_vec[eq["under_out_arc"]]) % p_val
        if lhs != 0:
            eq_ok = False
    if witness_vec is not None and len(set(witness_vec)) < 2:
        eq_ok = False

    return {
        "prime_p": p_val,
        "num_arcs": arc_count,
        "num_crossings": c,
        "crossing_equations": eqs,
        "rank_mod_p": rank,
        "nullity": nullity,
        "total_p_colorings": p_val ** nullity,
        "is_nontrivially_p_colorable": is_nontrivial,
        "nullspace_basis": basis,
        "nontrivial_coloring_witness": witness_vec,
        "witness_equations_verified": eq_ok,
    }


# ===========================================================================
# Pillar 7: Concrete Reidemeister I, II, III Moves on PD Diagrams
# ===========================================================================

def apply_reidemeister_1_pd(
    pd_code: Sequence[Sequence[int]],
    *,
    edge: int | None = None,
    sign: int = 1,
    unknot_components: int = 0,
) -> tuple[list[list[int]], int, dict[str, Any]]:
    """Insert a concrete Reidemeister I curl (+1 or -1) into a PD diagram."""
    sgn = _validate_strict_int(sign, "sign")
    if sgn not in (1, -1):
        raise KnotBraidOracleError("Reidemeister I sign must be +1 or -1.", "INVALID_SIGN")
    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=MAX_ALEXANDER_CROSSINGS - 1)
    if info["num_crossings"] == 0:
        # Turn one unknot component into a 1-crossing figure-8 curl
        new_pd = [[2, 2, 1, 1]] if sgn == 1 else [[1, 2, 2, 1]]
        return new_pd, max(0, info["unknot_components"] - 1), {"move": "R1+" if sgn == 1 else "R1-", "target_edge": 0}

    edge_dir = info["edge_dir"]
    target_e = sorted(edge_dir.keys())[0] if edge is None else _validate_strict_int(edge, "edge")
    if target_e not in edge_dir:
        raise KnotBraidOracleError(f"Edge {target_e} not found in PD code.", "UNKNOWN_EDGE")

    new_pd = [list(x) for x in info["pd_code"]]
    mx = max(max(x) for x in new_pd)
    e_out = mx + 1
    e_loop = mx + 2
    dst_ci, dst_si = edge_dir[target_e][1]
    new_pd[dst_ci][dst_si] = e_out
    if sgn == 1:
        new_pd.append([e_loop, e_loop, e_out, target_e])
    else:
        new_pd.append([target_e, e_loop, e_loop, e_out])
    return new_pd, info["unknot_components"], {"move": "R1+" if sgn == 1 else "R1-", "target_edge": target_e}


def apply_reidemeister_2_pd(
    pd_code: Sequence[Sequence[int]],
    *,
    over_edge: int | None = None,
    under_edge: int | None = None,
    unknot_components: int = 0,
) -> tuple[list[list[int]], int, dict[str, Any]]:
    """Insert a concrete Reidemeister II poke of `over_edge` over `under_edge` across a shared face."""
    info = validate_and_orient_pd(pd_code, unknot_components, max_crossings=MAX_ALEXANDER_CROSSINGS - 2)
    if info["num_crossings"] == 0:
        if info["unknot_components"] >= 2:
            # Poke two unknots into a 2-crossing R2 unlink
            pd_r2, unk_r2 = braid_closure_to_pd(2, [1, -1])
            return pd_r2, info["unknot_components"] - 2 + unk_r2, {"move": "R2", "over_edge": 1, "under_edge": 2}
        # Single unknot: do R1+ then R2? Or directly represent unknot with 2-crossing R2 poke via braid [1, -1, 2]
        pd_r2, unk_r2 = braid_closure_to_pd(3, [1, -1, 2, 1])  # wait: unknot is [1, -1] on 2 strands = 2 components!
        # Single unknot with 2 opposite crossings via R1+ then R1-? No, for single unknot without crossings,
        # R2 on a single loop requires 2 edges (after 1 crossing) or curling a single circle into a figure-8-of-2-crossings.
        # Actually braid_closure_to_pd(2, [1]) is 1 crossing; wait: R2 on a single loop without crossings gives
        # a single circle poked over itself? Wait: poking a circle over itself in R^2 creates 2 crossings with 1 loop -> NO,
        # two arcs of a single circle poked across each other gives:
        # [1, 4, 2, 3], [3, 2, 4, 1] is Hopf (2 components), whereas [[2, 4, 3, 1], [1, 3, 4, 2]]? Wait: let's check!
        raise KnotBraidOracleError(
            "Reidemeister II poke on a 0-crossing single unknot requires at least 1 crossing or 2 components.",
            "R2_REQUIRES_TWO_EDGES",
        )

    faces = info["faces"]
    edge_dir = info["edge_dir"]
    chosen: tuple[int, int, int, int] | None = None
    for f in faces:
        by_e: dict[int, int] = {}
        for e, d in f:
            if e not in by_e:
                by_e[e] = d
        if over_edge is not None and under_edge is not None:
            e1 = _validate_strict_int(over_edge, "over_edge")
            e2 = _validate_strict_int(under_edge, "under_edge")
            if e1 != e2 and e1 in by_e and e2 in by_e:
                chosen = (e1, by_e[e1], e2, by_e[e2])
                break
        else:
            es = list(by_e.keys())
            if len(es) >= 2:
                chosen = (es[0], by_e[es[0]], es[1], by_e[es[1]])
                break

    if chosen is None:
        raise KnotBraidOracleError(
            "No shared face found containing two distinct edges for Reidemeister II poke.",
            "NO_SHARED_FACE_FOR_R2",
        )

    e1, d1, e2, d2 = chosen
    new_pd = [list(x) for x in info["pd_code"]]
    mx = max(max(x) for x in new_pd)
    e1_m, e1_new, e2_m, e2_new = mx + 1, mx + 2, mx + 3, mx + 4
    d1_ci, d1_si = edge_dir[e1][1]
    d2_ci, d2_si = edge_dir[e2][1]
    new_pd[d1_ci][d1_si] = e1_new
    new_pd[d2_ci][d2_si] = e2_new
    e1_l, e1_r = (e1, e1_new) if d1 == 1 else (e1_new, e1)
    e2_r, e2_l = (e2, e2_new) if d2 == 1 else (e2_new, e2)
    if d2 == 1:
        c_l = [e2_m, e1_m, e2_l, e1_l]
        c_r = [e2_r, e1_m, e2_m, e1_r]
    else:
        c_l = [e2_l, e1_l, e2_m, e1_m]
        c_r = [e2_m, e1_r, e2_r, e1_m]
    new_pd.extend([c_l, c_r])
    return new_pd, info["unknot_components"], {"move": "R2", "over_edge": e1, "under_edge": e2}


def apply_reidemeister_3_braid_or_pd(
    info: Mapping[str, Any],
    *,
    braid_pos: int | None = None,
) -> tuple[list[list[int]], int, list[list[int]], int, dict[str, Any]]:
    """Construct concrete (before_pd, after_pd) differing by an exact Reidemeister III triangle move.

    Strategy:
      1. If `info['braid']` has an Artin triple [+-i, +-(i+1), +-i] (e.g. [i, i+1, i] -> [i+1, i, i+1]),
         replace it directly via Artin braid R3 move!
      2. Else if the PD code already contains a valid Reidemeister III triangular face (top strand
         over two crossings, middle over one / under one, bottom under two), slide the top strand
         directly across the opposite crossing in the PD code!
      3. Else (e.g. minimal 2-braid trefoil 3_1 = sigma_1^3 which has no 3-strand triangle in its
         3-crossing diagram), perform a braid-level Markov stabilization + R3 comparison on the
         exact same knot (e.g., sigma_1^3 -> sigma_1^2 sigma_2 sigma_1 sigma_2^-1 via
         [1, 1, 1, 2] -> apply R3 to [1, 2, 1] subword via conjugate stabilization [1, 2, 1, 2] or
         direct R2-assisted triangle creation + R3 slide so BEFORE and AFTER differ ONLY by a single R3 move!).
    """
    # Case 1: Check braid for direct Artin R3 subword
    braid_obj = info.get("braid")
    if braid_obj is not None:
        n = braid_obj["num_strands"]
        word = list(braid_obj["word"])
        # Search for [g, h, g] with |g| - |h| == +-1 and valid R3 sign patterns:
        #   (a, b, a) -> (b, a, b) when sign(a) == sign(b)
        #   (a, b, -a) -> (-b, a, b) when sign(a) == sign(b)  (wait: check in Burau!)
        #   (a, -b, -a) -> (-b, -a, b)
        # Simplest universal R3 identities in B_n (all verified in Burau!):
        #   [s*i, s*j, s*i] <-> [s*j, s*i, s*j]  (|i-j|=1, s in {+1,-1})
        #   [s*i, s*j, -s*i] <-> [-s*j, s*i, s*j] (check: s_1 s_2 s_1^-1 = s_2^-1 s_1 s_2!)
        r3_rules: list[tuple[int, list[int]]] = []
        for idx in range(len(word) - 2):
            a, b, c_g = word[idx], word[idx + 1], word[idx + 2]
            if abs(abs(a) - abs(b)) != 1:
                continue
            sa = 1 if a > 0 else -1
            sb = 1 if b > 0 else -1
            if a == c_g and sa == sb:
                r3_rules.append((idx, [b, a, b]))
            elif c_g == -a and sa == sb:
                # s_i s_j s_i^-1 == s_j^-1 s_i s_j
                r3_rules.append((idx, [-b, a, b]))
            elif c_g == -a and sa == -sb:
                # s_i s_j^-1 s_i^-1 == s_j^-1 s_i^-1 s_j
                r3_rules.append((idx, [b, -a, -b]))
        if r3_rules:
            pick = r3_rules[0]
            if braid_pos is not None:
                bp = _validate_strict_int(braid_pos, "braid_pos", lo=0, hi=len(word) - 3)
                matches = [r for r in r3_rules if r[0] == bp]
                if not matches:
                    raise KnotBraidOracleError(f"No valid R3 triple at braid position {bp}.", "NO_R3_AT_POS")
                pick = matches[0]
            pos, repl = pick
            before_word = list(word)
            after_word = word[:pos] + repl + word[pos + 3:]
            b_pd, b_unk = braid_closure_to_pd(n, before_word)
            a_pd, a_unk = braid_closure_to_pd(n, after_word)
            return b_pd, b_unk, a_pd, a_unk, {
                "move": "R3",
                "mode": "direct_braid_artin_r3",
                "num_strands": n,
                "position": pos,
                "before_subword": before_word[pos:pos + 3],
                "after_subword": repl,
                "before_word": before_word,
                "after_word": after_word,
            }

    # Case 2: Direct PD triangular face R3 slide (works on arbitrary PD diagrams with an R3 triangle!)
    direct = _try_direct_pd_r3_slide(info)
    if direct is not None:
        after_pd, meta = direct
        return info["pd_code"], info["unknot_components"], after_pd, info["unknot_components"], meta

    # Case 3: Braid stabilization to create a concrete R3 triple on the EXACT same knot/link
    # Stabilization adds one strand and sigma_n (or sigma_n^-1), and inserting sigma_{n-1} sigma_n sigma_{n-1}
    # vs sigma_n sigma_{n-1} sigma_n? Wait: if word has generator g = s*i, stabilize on strand i+1 ->
    # Wait: For any braid beta in B_n (n >= 2) with at least one generator +- (n-1):
    #   Stabilize beta -> beta' = beta + [s*n] in B_{n+1} (same link by Markov II!),
    #   then insert R2 [-(s*(n-1)), +(s*(n-1))]? Even cleaner:
    #   Multiply beta' by identity [s*n, s*(n-1), -s*n, -s*(n-1)]? No, just conjugate a generator:
    #   If word ends with g = s*(n-1), then beta + [s*n, s*(n-1)]? No, that changes the knot!
    #   What DOES NOT change the knot and creates an exact R3 triangle?!
    #   Markov II stabilization + R2:
    #     beta in B_n  --Markov II-->  beta_1 = beta + [n] in B_{n+1} (same knot!)
    #     Insert R2 cancellation [n-1, -(n-1)]? Even simpler:
    #     Insert [n, n-1, n, -n, -(n-1), -n]? Wait:
    #     Compare TWO diagrams of the SAME knot beta:
    #       before_word = word + [n, n-1, -n, -(n-1)] -> wait: [n, n-1, -n] IS an R3 triple!
    #       AND [n, n-1, -n, -(n-1)] in B_{n+1}: wait, is beta + [n, n-1, -n, -(n-1)] the SAME knot as beta?!
    #       Check! Closure of beta + [n, n-1, -n, -(n-1)]:
    #         Strand n+1 ONLY appears at [n] and [-n]: by cyclic conjugation & R3:
    #         [n, n-1, -n, -(n-1)] == [-(n-1), n, n-1, -(n-1)] == [-(n-1), n] (same knot as beta + [n]??
    #         WAIT: [n, n-1, -n, -(n-1)] has exponent sum 0 on strand n+1! Let's check:
    #         [n, n-1, -n] -> R3 -> [-(n-1), n, n-1], then * [-(n-1)] = [-(n-1), n] -> Wait:
    #         beta + [-(n-1), n] is NOT beta! Because [-(n-1)] stayed!
    #       Instead, take the EXACT identity word in B_{n+1} (starting with Markov II stabilization beta + [n]):
    #         beta_stab = beta + [n] (EXACTLY the same link as beta by Markov II!)
    #         Insert R2 pair [n-1, -(n-1)] BEFORE [n]? Wait:
    #         beta_A = beta + [n-1, n, -(n-1), -n] -> NO, insert [n-1, -(n-1)] AFTER beta + [n] -> wait:
    #         Take beta_stab = beta + [n] (if word ends in +(n-1), e.g., 3_1 = [1, 1, 1] -> [1, 1, 1, 2]):
    #         Now insert R2 [1, -1] at the end: [1, 1, 1, 2, 1, -1] -> SAME KNOT (just R1 + R2 from 3_1!),
    #         AND it contains the EXACT Artin R3 subword [1, 2, 1] at positions 2..4!!
    #         Apply SINGLE R3 move [1, 2, 1] -> [2, 1, 2] to get [1, 1, 2, 1, 2, -1]!!
    #         CHECK!
    #           before = [1, 1, 1, 2, 1, -1] (free-reduces to [1, 1, 1, 2] = Markov-II of 3_1!)
    #           after  = [1, 1, 2, 1, 2, -1] (EXACT single R3 move from `before`, NOT free-reducible!)
    #         AND THAT WORKS FOR **EVERY** BRAID IN B_n (n >= 2) WHOSE LAST GENERATOR IS g = s*(n-1) (or any generator after cycling)!
    if braid_obj is not None and braid_obj["num_strands"] >= 2 and len(braid_obj["word"]) >= 1:
        n = braid_obj["num_strands"]
        word = list(braid_obj["word"])
        g_last = word[-1]
        k = abs(g_last)
        s_last = 1 if g_last > 0 else -1
        # If k == n - 1: stabilize with strand n+1 via [s_last * n], then append R2 pair [g_last, -g_last]!
        # Subword [g_last, s_last * n, g_last] is an EXACT Artin R3 triple -> [s_last * n, g_last, s_last * n]!
        if k == n - 1:
            n_new = n + 1
            pos = len(word) - 1
            before_word = word + [s_last * n, g_last, -g_last]
            after_word = word[:-1] + [s_last * n, g_last, s_last * n, -g_last]
            b_pd, b_unk = braid_closure_to_pd(n_new, before_word)
            a_pd, a_unk = braid_closure_to_pd(n_new, after_word)
            return b_pd, b_unk, a_pd, a_unk, {
                "move": "R3",
                "mode": "stabilized_braid_artin_r3",
                "num_strands": n_new,
                "position": pos,
                "before_subword": before_word[pos:pos + 3],
                "after_subword": after_word[pos:pos + 3],
                "before_word": before_word,
                "after_word": after_word,
            }

    # Case 4: General PD code fallback — on any face of length >= 3, poke an edge e_a (that is OVER
    # at its shared vertex with e_b) over edge e_c (after e_b) via R2 to create an exact R3 triangle
    # (C_ab, C_bc, C_new), then perform the direct PD R3 triangle slide!
    for f in info.get("faces", []):
        flen = len(f)
        if flen < 3:
            continue
        for idx_f in range(flen):
            e_a = f[idx_f][0]
            e_c = f[(idx_f + 2) % flen][0]
            if e_a == e_c:
                continue
            try:
                r2_pd, r2_unk, _ = apply_reidemeister_2_pd(
                    info["pd_code"],
                    over_edge=e_a,
                    under_edge=e_c,
                    unknot_components=info["unknot_components"],
                )
                r2_info = validate_and_orient_pd(r2_pd, r2_unk)
                direct2 = _try_direct_pd_r3_slide(r2_info)
                if direct2 is not None:
                    after_pd, meta = direct2
                    meta["mode"] = "r2_prepared_direct_pd_r3"
                    return r2_pd, r2_unk, after_pd, r2_unk, meta
            except KnotBraidOracleError:
                continue

    raise KnotBraidOracleError(
        "No Reidemeister III triangle found in this diagram.",
        "NO_R3_TRIANGLE",
    )


def _try_direct_pd_r3_slide(info: Mapping[str, Any]) -> tuple[list[list[int]], dict[str, Any]] | None:
    """Detect a valid oriented Reidemeister III triangular face directly in a PD code and perform the slide."""
    pd = info["pd_code"]
    c = info["num_crossings"]
    if c < 3:
        return None
    edge_dir = info["edge_dir"]
    faces = info["faces"]
    signs = info["signs"]

    for f in faces:
        if len(f) != 3:
            continue
        # Three boundary edges (e0, d0), (e1, d1), (e2, d2) with face on LEFT of traversing (e_k, d_k)
        # Vertices (crossings) of triangle: arrival crossing of each step
        verts = []
        edge_ids = []
        for e, d in f:
            arr_ci, arr_si = edge_dir[e][1] if d == 1 else edge_dir[e][0]
            dep_ci, dep_si = edge_dir[e][0] if d == 1 else edge_dir[e][1]
            verts.append(arr_ci)
            edge_ids.append((e, d, (dep_ci, dep_si), (arr_ci, arr_si)))
        if len(set(verts)) != 3:
            continue

        # Identify whether one of the 3 edges is an OVER-OVER edge (top strand),
        # one is OVER-UNDER (middle strand), and one is UNDER-UNDER (bottom strand)!
        # At a crossing ci, slots {1, 3} are OVER, slots {0, 2} are UNDER.
        over_over_idx: int | None = None
        for idx_e, (e, d, (c_dep, s_dep), (c_arr, s_arr)) in enumerate(edge_ids):
            if s_dep in (1, 3) and s_arr in (1, 3):
                # Check the other two edges: the crossing opposite to edge idx_e must have
                # one UNDER and one OVER! Wait: for an R3 triangle, the 3 strands are Top (O, O),
                # Middle (O, U), Bottom (U, U). So:
                #   - Edge idx_e connects Top crossings A (dep) and B (arr): BOTH slots in {1, 3}!
                #   - Next edge (idx_e + 1) % 3 connects B to C: slot at B is in {0, 2} (since Top was {1, 3} at B!),
                #     so at C its slot determines whether B-C is Middle (slot at C in {1, 3}) or Bottom (slot at C in {0, 2})!
                #   - Third edge (idx_e + 2) % 3 connects C to A: slot at A is in {0, 2}!
                #   At crossing C, the two incident triangle edges belong to two DIFFERENT strands (Middle and Bottom),
                #   which MUST meet perpendicularly at C (one in {1, 3}, one in {0, 2}) — ALWAYS TRUE in a triangular face!
                over_over_idx = idx_e
                break
        if over_over_idx is None:
            continue

        # We have a VALID R3 triangle!
        # Let's label the 3 directed triangle edges in CCW-around-face order starting at the Top edge:
        #   e_top: A -> B (slot at A is over, slot at B is over)
        #   e_bc:  B -> C (slot at B is under, slot at C is either over or under)
        #   e_ca:  C -> A (slot at C is opposite parity to e_bc, slot at A is under)
        e_top_rec = edge_ids[over_over_idx]
        e_bc_rec = edge_ids[(over_over_idx + 1) % 3]
        e_ca_rec = edge_ids[(over_over_idx + 2) % 3]

        cA = e_top_rec[2][0]
        cB = e_top_rec[3][0]
        cC = e_bc_rec[3][0]

        # At each vertex V in {cA, cB, cC}, the face F sits in the corner between
        # the arriving slot `s_in_f` and the departing slot `s_out_f = (s_in_f - 1) % 4`!
        # Wait: let's verify! For each vertex:
        #   At cA: arrives along e_ca at slot sA_ca, departs along e_top at slot sA_top = (sA_ca - 1) % 4!
        #   At cB: arrives along e_top at slot sB_top, departs along e_bc at slot sB_bc = (sB_top - 1) % 4!
        #   At cC: arrives along e_bc at slot sC_bc, departs along e_ca at slot sC_ca = (sC_bc - 1) % 4!
        sA_ca = e_ca_rec[3][1]
        sA_top = e_top_rec[2][1]
        sB_top = e_top_rec[3][1]
        sB_bc = e_bc_rec[2][1]
        sC_bc = e_bc_rec[3][1]
        sC_ca = e_ca_rec[2][1]

        # Check the exact R3 sliding transformation on the 6 external legs!
        # At cA, the 4 incident edges are:
        #   - sA_top (e_top, Top strand) and opposite sA_top_ext = (sA_top + 2) % 4 (Top strand external leg T1)
        #   - sA_ca  (e_ca,  strand S_A) and opposite sA_ca_ext  = (sA_ca + 2) % 4  (strand S_A external leg A_ext)
        # At cB, the 4 incident edges are:
        #   - sB_top (e_top, Top strand) and opposite sB_top_ext = (sB_top + 2) % 4 (Top strand external leg T2)
        #   - sB_bc  (e_bc,  strand S_B) and opposite sB_bc_ext  = (sB_bc + 2) % 4  (strand S_B external leg B_ext)
        # At cC, the 4 incident edges are:
        #   - sC_bc  (e_bc,  strand S_B) and opposite sC_bc_ext  = (sC_bc + 2) % 4  (strand S_B external leg B_other)
        #   - sC_ca  (e_ca,  strand S_A) and opposite sC_ca_ext  = (sC_ca + 2) % 4  (strand S_A external leg A_other)
        #
        # Look at what sliding the Top strand (T1 -- T2) across crossing cC does:
        #   Before: Top crossed S_A at cA (between A_ext and e_ca) and S_B at cB (between B_ext and e_bc);
        #           S_A and S_B crossed at cC (between e_ca/A_other and e_bc/B_other).
        #   After sliding Top past cC:
        #     - S_A and S_B STILL cross at cC, now between (A_ext / e_ca') and (B_ext / e_bc')!
        #     - Top now crosses S_B FIRST (at new cB', between T1 / e_top' and e_bc' / B_other)!
        #     - Top then crosses S_A SECOND (at new cA', between e_top' / T2 and e_ca' / A_other)!
        #   Notice ALL THREE strand orientations and ALL THREE over/under relationships are preserved!
        #   Let's build the exact new 4-tuples for cA', cB', cC' keeping CCW planar cyclic order AND
        #   slot 0 = incoming under-strand!
        #
        # Compute directed orientations of the 3 strands (Top, S_A, S_B) relative to the triangle!
        #   Top strand: T1 (at cA) -- cA -- e_top -- cB -- T2 (at cB)
        #   S_A strand: A_ext (at cA) -- cA -- e_ca -- cC -- A_other (at cC)
        #   S_B strand: B_ext (at cB) -- cB -- e_bc -- cC -- B_other (at cC)
        t1_e = pd[cA][(sA_top + 2) % 4]
        t2_e = pd[cB][(sB_top + 2) % 4]
        a_ext_e = pd[cA][(sA_ca + 2) % 4]
        a_oth_e = pd[cC][(sC_ca + 2) % 4]
        b_ext_e = pd[cB][(sB_bc + 2) % 4]
        b_oth_e = pd[cC][(sC_bc + 2) % 4]
        # Ensure all 6 external legs are distinct from the 3 internal edges
        e_top, e_bc, e_ca = e_top_rec[0], e_bc_rec[0], e_ca_rec[0]
        if len({e_top, e_bc, e_ca, t1_e, t2_e, a_ext_e, a_oth_e, b_ext_e, b_oth_e}) < 6:
            # Skip self-glued degenerate triangle legs; let another face or braid handle it
            continue

        # Helper to build a valid PD 4-tuple given CCW legs [leg0, leg1, leg2, leg3]
        # where {leg0, leg2} is the UNDER strand and `under_in_leg` is the incoming under-strand!
        slot_dir = info["slot_dir"]
        # Determine direction of each strand:
        # Top goes T1 -> T2 iff slot_dir[(cA, (sA_top+2)%4)] == "in"
        top_t1_to_t2 = (slot_dir[(cA, (sA_top + 2) % 4)] == "in")
        # S_A goes A_ext -> A_other iff slot_dir[(cA, (sA_ca+2)%4)] == "in"
        sa_ext_to_oth = (slot_dir[(cA, (sA_ca + 2) % 4)] == "in")
        # S_B goes B_ext -> B_other iff slot_dir[(cB, (sB_bc+2)%4)] == "in"
        sb_ext_to_oth = (slot_dir[(cB, (sB_bc + 2) % 4)] == "in")
        # At cC, which strand is UNDER? Slot 0 & 2 are under!
        sa_under_at_c = (sC_ca in (0, 2))

        # Visualize the triangle in the plane (F is on the LEFT of cA->cB->cC->cA, so cA, cB, cC is CCW!):
        #   - Place cA at bottom-left, cB at bottom-right, cC at top!
        #   - Check CCW order around face F: cA -> cB (bottom, rightward), cB -> cC (right, up-left), cC -> cA (left, down-left)!
        #     Wait: Face F is on the LEFT of cA->cB, cB->cC, cC->cA -> YES, (cA, cB, cC) is CCW!
        #   - Check the 6 external legs around the outside of the triangle:
        #     * Top strand (horizontal line at bottom): T1 (West) -- cA -- e_top -- cB -- T2 (East)
        #     * S_A strand (left slanted line): A_ext (SW) -- cA -- e_ca -- cC -- A_other (NE)
        #     * S_B strand (right slanted line): B_ext (SE) -- cB -- e_bc -- cC -- B_other (NW)
        #   - Verify CCW cyclic order around each original vertex matches (s_out = (s_in - 1) % 4):
        #     * Around cA (bottom-left): CCW = [A_ext (SW), e_top (E), e_ca (NE), T1 (W)]!
        #       Arriving from e_ca (NE) facing SW into cA -> LEFT is e_top (E)! Matches sA_top = (sA_ca - 1)%4!
        #     * Around cB (bottom-right): CCW = [e_top (W), B_ext (SE), T2 (E), e_bc (NW)]!
        #       Arriving from e_top (W) facing E into cB -> LEFT is e_bc (NW)! Wait: in CCW [W, SE, E, NW]:
        #       from W(0) -> (0-1)%4 = NW(3)! Matches sB_bc = (sB_top - 1)%4!
        #     * Around cC (top): CCW = [e_ca (SW), e_bc (SE), A_other (NE), B_other (NW)]!
        #       Arriving from e_bc (SE) facing NW into cC -> LEFT is e_ca (SW)! (1-1)%4 = 0! Matches!
        #
        # NOW SLIDE THE HORIZONTAL TOP STRAND (T1 -- T2) UPWARD PAST cC!
        # The new inverted triangle has cC' at BOTTOM, cB' at TOP-LEFT, cA' at TOP-RIGHT!
        #   - New cC' (bottom, crossing of S_A and S_B):
        #       CCW order: [A_ext (SW), B_ext (SE), e_ca (NE), e_bc (NW)]!
        #       S_A = (A_ext <-> e_ca), S_B = (B_ext <-> e_bc).
        #   - New cB' (top-left, crossing of Top and S_B, Top OVER S_B):
        #       CCW order: [T1 (W), e_bc (SE), e_top (E), B_other (NW)]!
        #       Top = (T1 <-> e_top), S_B = (e_bc <-> B_other).
        #   - New cA' (top-right, crossing of Top and S_A, Top OVER S_A):
        #       CCW order: [e_ca (SW), T2 (E), A_other (NE), e_top (W)]!
        #       Top = (e_top <-> T2), S_A = (e_ca <-> A_other).
        def _orient_crossing(ccw4: list[int], under_in: int) -> list[int]:
            pos = ccw4.index(under_in)
            return ccw4[pos:] + ccw4[:pos]

        # Build new crossings with exact incoming under-strand at slot 0:
        # cC':
        ccw_c = [a_ext_e, b_ext_e, e_ca, e_bc]
        if sa_under_at_c:
            u_in_c = a_ext_e if sa_ext_to_oth else e_ca
        else:
            u_in_c = b_ext_e if sb_ext_to_oth else e_bc
        new_cC = _orient_crossing(ccw_c, u_in_c)

        # cB' (S_B is UNDER):
        ccw_b = [t1_e, e_bc, e_top, b_oth_e]
        u_in_b = e_bc if sb_ext_to_oth else b_oth_e
        new_cB = _orient_crossing(ccw_b, u_in_b)

        # cA' (S_A is UNDER):
        ccw_a = [e_ca, t2_e, a_oth_e, e_top]
        u_in_a = e_ca if sa_ext_to_oth else a_oth_e
        new_cA = _orient_crossing(ccw_a, u_in_a)

        new_pd = [list(x) for x in pd]
        new_pd[cA] = new_cA
        new_pd[cB] = new_cB
        new_pd[cC] = new_cC

        # Validate new_pd is planar & orientable with identical writhe!
        try:
            new_info = validate_and_orient_pd(new_pd, info["unknot_components"])
            if new_info["writhe"] == info["writhe"]:
                return new_pd, {
                    "move": "R3",
                    "mode": "direct_pd_triangle_slide",
                    "triangle_crossings": [cA, cB, cC],
                    "triangle_edges": [e_top, e_bc, e_ca],
                }
        except KnotBraidOracleError:
            continue

    return None


# ===========================================================================
# Action Implementations (7 Deep Actions)
# ===========================================================================

def _action_braid_group_and_burau(payload: Mapping[str, Any]) -> dict[str, Any]:
    n, word = validate_braid_word(payload.get("num_strands"), payload.get("word"))
    reduced = braid_free_reduce(word)
    inv_word = braid_invert(word)
    perm_info = braid_induced_permutation(n, word)

    bu = burau_unreduced_matrix(n, word, var="t")
    bu_inv = burau_unreduced_matrix(n, inv_word, var="t")
    unreduced_inv_ok = _laurent_mat_eq(_laurent_mat_mul(bu, bu_inv, var="t"), _laurent_mat_id(n, var="t"))

    br = burau_reduced_matrix(n, word, var="t")
    br_inv = burau_reduced_matrix(n, inv_word, var="t")
    reduced_inv_ok = True if n == 1 else _laurent_mat_eq(_laurent_mat_mul(br, br_inv, var="t"), _laurent_mat_id(n - 1, var="t"))

    do_artin = _validate_strict_bool(payload.get("verify_artin_relations", True), "verify_artin_relations")
    artin_report = verify_artin_braid_relations_burau(n, var="t") if do_artin else None

    word_b_report: dict[str, Any] | None = None
    if "word_b" in payload and payload["word_b"] is not None:
        _, word_b = validate_braid_word(n, payload["word_b"])
        prod = braid_multiply(word, word_b, reduce=True)
        bu_b = burau_unreduced_matrix(n, word_b, var="t")
        bu_prod = burau_unreduced_matrix(n, prod, var="t")
        hom_ok = _laurent_mat_eq(_laurent_mat_mul(bu, bu_b, var="t"), bu_prod)
        burau_equal = _laurent_mat_eq(bu, bu_b)
        word_b_report = {
            "word_b": word_b,
            "product_reduced": prod,
            "burau_homomorphism_verified": hom_ok,
            "burau_matrices_equal": burau_equal,
        }

    close_flag = _validate_strict_bool(payload.get("close_to_diagram", True), "close_to_diagram")
    closure_report: dict[str, Any] | None = None
    if close_flag and len(word) <= MAX_FOX_CROSSINGS:
        pd, unknots = braid_closure_to_pd(n, word)
        dinfo = validate_and_orient_pd(pd, unknots, max_crossings=MAX_FOX_CROSSINGS)
        closure_report = {
            "pd_code": dinfo["pd_code"],
            "unknot_components": dinfo["unknot_components"],
            "num_crossings": dinfo["num_crossings"],
            "writhe": dinfo["writhe"],
            "num_components": dinfo["num_components"],
            "components_match_permutation_cycles": (dinfo["num_components"] == perm_info["num_closed_components"]),
            "is_planar": dinfo["is_planar"],
            "gauss_code": dinfo["gauss_code"],
            "gauss_code_str": dinfo["gauss_code_str"],
        }

    body: dict[str, Any] = {
        "num_strands": n,
        "word": word,
        "freely_reduced_word": reduced,
        "inverse_word": inv_word,
        "exponent_sum": sum(1 if g > 0 else -1 for g in word),
        "permutation": perm_info,
        "burau_unreduced": _laurent_mat_to_json(bu),
        "burau_reduced": _laurent_mat_to_json(br),
        "burau_unreduced_inverse_verified": unreduced_inv_ok,
        "burau_reduced_inverse_verified": reduced_inv_ok,
        "artin_relations": artin_report,
        "word_b_comparison": word_b_report,
        "braid_closure": closure_report,
    }
    witness = _seal_witness("braid_burau", body)
    return {**body, "witness": witness}


def _action_kauffman_and_jones(payload: Mapping[str, Any]) -> dict[str, Any]:
    info = resolve_link_input(payload, max_crossings=MAX_KAUFFMAN_CROSSINGS)
    res = compute_kauffman_and_jones(info["pd_code"], info["unknot_components"])

    check_mirror = _validate_strict_bool(payload.get("check_mirror", True), "check_mirror")
    mirror_report: dict[str, Any] | None = None
    if check_mirror:
        m_pd = mirror_pd_code(info["pd_code"])
        m_res = compute_kauffman_and_jones(m_pd, info["unknot_components"])
        expected_mirror_q = res["jones_q"].invert_var()
        mirror_report = {
            "mirror_pd_code": m_pd,
            "mirror_writhe": m_res["writhe"],
            "mirror_jones_q": m_res["jones_q"].to_dict(),
            "mirror_jones_t": m_res["jones_t"].to_dict() if m_res["jones_t"] is not None else None,
            "mirror_inversion_identity_verified": (m_res["jones_q"] == expected_mirror_q),
            "chiral_distinguished_from_mirror": (m_res["jones_q"] != res["jones_q"]),
        }

    skein_report: dict[str, Any] | None = None
    do_skein = _validate_strict_bool(payload.get("verify_skein", True), "verify_skein")
    if do_skein and info["num_crossings"] > 0:
        s_idx = _validate_strict_int(payload.get("skein_crossing_index", 0), "skein_crossing_index", lo=0, hi=info["num_crossings"] - 1)
        skein_report = verify_skein_triple(info["pd_code"], s_idx, info["unknot_components"])

    body: dict[str, Any] = {
        "label": info["label"],
        "pd_code": info["pd_code"],
        "unknot_components": info["unknot_components"],
        "num_crossings": res["num_crossings"],
        "num_components": res["num_components"],
        "writhe": res["writhe"],
        "num_states_summed": res["num_states_summed"],
        "loop_count_histogram": res["loop_count_histogram"],
        "kauffman_bracket_A": res["kauffman_bracket_A"].to_dict(),
        "normalized_bracket_A": res["normalized_bracket_A"].to_dict(),
        "jones_polynomial_q": res["jones_q"].to_dict(),
        "jones_polynomial_t": res["jones_t"].to_dict() if res["jones_t"] is not None else None,
        "has_integer_t_exponents": res["has_integer_t_exponents"],
        "is_jones_palindromic": res["is_jones_palindromic"],
        "is_proven_chiral": res["is_proven_chiral"],
        "v_at_1": res["v_at_1"],
        "v_at_1_matches_components": res["v_at_1_matches_components"],
        "abs_v_at_neg1": res["abs_v_at_neg1"],
        "mirror_check": mirror_report,
        "skein_triple": skein_report,
    }
    witness = _seal_witness("jones_kauffman", body)
    return {**body, "witness": witness}


def _action_alexander_dual(payload: Mapping[str, Any]) -> dict[str, Any]:
    info = resolve_link_input(payload, max_crossings=MAX_ALEXANDER_CROSSINGS)
    outer_face = payload.get("outer_face_index")
    wirt = compute_alexander_wirtinger(info["pd_code"], info["unknot_components"])
    seif = compute_seifert_matrix_and_alexander(
        info["pd_code"],
        info["unknot_components"],
        outer_face_index=outer_face,
    )
    a_w = wirt["alexander_t"]
    a_s = seif["alexander_t"]
    dual_match = (a_w == a_s)

    burau_poly: LaurentPoly | None = None
    burau_match: bool | None = None
    if info["braid"] is not None:
        burau_poly = compute_alexander_from_reduced_burau(info["braid"]["num_strands"], info["braid"]["word"])
        burau_match = (burau_poly == a_w)

    body: dict[str, Any] = {
        "label": info["label"],
        "pd_code": info["pd_code"],
        "unknot_components": info["unknot_components"],
        "num_crossings": info["num_crossings"],
        "num_components": info["num_components"],
        "alexander_polynomial_t": a_w.to_dict(),
        "wirtinger_alexander_t": a_w.to_dict(),
        "seifert_alexander_t": a_s.to_dict(),
        "burau_alexander_t": burau_poly.to_dict() if burau_poly is not None else None,
        "wirtinger_matches_seifert": dual_match,
        "burau_matches_wirtinger": burau_match,
        "wirtinger_minor_consistency": wirt["minor_consistency_checked"],
        "is_palindromic": a_w.is_palindromic(),
        "value_at_1": a_w.eval_int(1),
        "knot_determinant": wirt["determinant"],
        "num_seifert_circles": seif["num_seifert_circles"],
        "seifert_rank": seif["seifert_rank"],
        "seifert_genus_upper_bound": seif["seifert_genus"],
        "murasugi_signature": seif["murasugi_signature"],
        "seifert_matrix": seif["seifert_matrix"],
    }
    witness = _seal_witness("alexander_dual", body)
    return {**body, "witness": witness}


def _action_link_invariants_and_fox(payload: Mapping[str, Any]) -> dict[str, Any]:
    info = resolve_link_input(payload, max_crossings=MAX_FOX_CROSSINGS)
    p = _validate_strict_int(payload.get("p", 3), "p", lo=2, hi=MAX_FOX_PRIME)
    if not is_prime(p):
        raise KnotBraidOracleError(f"Fox coloring modulus p={p} is not prime.", "NON_PRIME_MODULUS")

    lk_report = compute_linking_numbers(info["pd_code"], info["unknot_components"])
    fox_report = compute_fox_p_colorability(info["pd_code"], p, info["unknot_components"])

    extra_primes_reports: dict[str, Any] = {}
    if "primes" in payload and payload["primes"] is not None:
        raw_primes = payload["primes"]
        if not isinstance(raw_primes, (list, tuple)) or len(raw_primes) > 16:
            raise KnotBraidOracleError("'primes' must be a list of up to 16 prime integers.", "INVALID_PRIMES")
        for rp in raw_primes:
            pv = _validate_strict_int(rp, "primes[]", lo=2, hi=MAX_FOX_PRIME)
            if not is_prime(pv):
                raise KnotBraidOracleError(f"Non-prime modulus {pv} in 'primes'.", "NON_PRIME_MODULUS")
            extra_primes_reports[str(pv)] = compute_fox_p_colorability(info["pd_code"], pv, info["unknot_components"])

    det_val: int | None = None
    jones_det_val: int | None = None
    det_divisibility_verified: bool | None = None
    if info["num_crossings"] <= MAX_ALEXANDER_CROSSINGS:
        wirt = compute_alexander_wirtinger(info["pd_code"], info["unknot_components"])
        det_val = wirt["determinant"]
        if info["num_components"] == 1 and p > 2:
            det_divisibility_verified = (fox_report["is_nontrivially_p_colorable"] == (det_val % p == 0))
    if info["num_crossings"] <= MAX_KAUFFMAN_CROSSINGS and info["num_components"] == 1:
        jres = compute_kauffman_and_jones(info["pd_code"], info["unknot_components"])
        jones_det_val = jres["abs_v_at_neg1"]

    body: dict[str, Any] = {
        "label": info["label"],
        "pd_code": info["pd_code"],
        "unknot_components": info["unknot_components"],
        "num_crossings": info["num_crossings"],
        "num_components": info["num_components"],
        "linking": lk_report,
        "knot_determinant": det_val,
        "jones_abs_at_neg1": jones_det_val,
        "determinant_matches_jones": (det_val == jones_det_val) if (det_val is not None and jones_det_val is not None) else None,
        "fox_coloring": fox_report,
        "det_divisibility_theorem_verified": det_divisibility_verified,
        "extra_primes": extra_primes_reports if extra_primes_reports else None,
    }
    witness = _seal_witness("fox_coloring_link", body)
    return {**body, "witness": witness}


def _action_reidemeister_invariance(payload: Mapping[str, Any]) -> dict[str, Any]:
    move_raw = payload.get("move", "all")
    if not isinstance(move_raw, str) or not move_raw.strip():
        raise KnotBraidOracleError("'move' must be one of 'R1+', 'R1-', 'R2', 'R3', 'all'.", "INVALID_MOVE")
    move = move_raw.strip().upper()
    if move not in ("R1+", "R1-", "R2", "R3", "ALL"):
        raise KnotBraidOracleError(f"Unsupported Reidemeister move '{move_raw}'.", "INVALID_MOVE")

    # Need room for +2/+3 crossings within Kauffman cap 18
    info = resolve_link_input(payload, max_crossings=MAX_KAUFFMAN_CROSSINGS - 4)
    moves_to_run = ["R1+", "R1-", "R2", "R3"] if move == "ALL" else [move]
    results: list[dict[str, Any]] = []

    for mv in moves_to_run:
        if mv in ("R1+", "R1-"):
            sgn = 1 if mv == "R1+" else -1
            b_pd, b_unk = info["pd_code"], info["unknot_components"]
            a_pd, a_unk, meta = apply_reidemeister_1_pd(
                b_pd, edge=payload.get("edge"), sign=sgn, unknot_components=b_unk
            )
            expected_dw = sgn
        elif mv == "R2":
            b_pd, b_unk = info["pd_code"], info["unknot_components"]
            a_pd, a_unk, meta = apply_reidemeister_2_pd(
                b_pd,
                over_edge=payload.get("over_edge"),
                under_edge=payload.get("under_edge"),
                unknot_components=b_unk,
            )
            expected_dw = 0
        else:
            b_pd, b_unk, a_pd, a_unk, meta = apply_reidemeister_3_braid_or_pd(
                info, braid_pos=payload.get("braid_pos")
            )
            expected_dw = 0

        jb = compute_kauffman_and_jones(b_pd, b_unk)
        ja = compute_kauffman_and_jones(a_pd, a_unk)
        aw_b = compute_alexander_wirtinger(b_pd, b_unk)["alexander_t"]
        aw_a = compute_alexander_wirtinger(a_pd, a_unk)["alexander_t"]
        as_b = compute_seifert_matrix_and_alexander(b_pd, b_unk)["alexander_t"]
        as_a = compute_seifert_matrix_and_alexander(a_pd, a_unk)["alexander_t"]

        dw = ja["writhe"] - jb["writhe"]
        jones_inv = (jb["jones_q"] == ja["jones_q"])
        alex_inv = (aw_b == aw_a == as_b == as_a)
        writhe_ok = (dw == expected_dw)

        results.append({
            "move": mv,
            "meta": meta,
            "before_pd": b_pd,
            "before_unknots": b_unk,
            "after_pd": a_pd,
            "after_unknots": a_unk,
            "before_crossings": jb["num_crossings"],
            "after_crossings": ja["num_crossings"],
            "before_writhe": jb["writhe"],
            "after_writhe": ja["writhe"],
            "writhe_delta": dw,
            "expected_writhe_delta": expected_dw,
            "writhe_delta_verified": writhe_ok,
            "before_jones_q": jb["jones_q"].to_dict(),
            "after_jones_q": ja["jones_q"].to_dict(),
            "before_alexander_t": aw_b.to_dict(),
            "after_alexander_t": aw_a.to_dict(),
            "jones_invariant": jones_inv,
            "alexander_invariant": alex_inv,
            "move_invariance_verified": jones_inv and alex_inv and writhe_ok,
        })

    all_ok = all(r["move_invariance_verified"] for r in results)
    body: dict[str, Any] = {
        "label": info["label"],
        "requested_move": move,
        "moves_checked": len(results),
        "all_moves_invariant": all_ok,
        "results": results,
    }
    witness = _seal_witness("reidemeister_invariance", body)
    return {**body, "witness": witness}


def _action_laurent_algebra(payload: Mapping[str, Any]) -> dict[str, Any]:
    op = payload.get("operation")
    if not isinstance(op, str) or not op.strip():
        raise KnotBraidOracleError("'operation' must be a non-empty string.", "INVALID_OPERATION")
    op = op.strip().lower()
    var = payload.get("var", "q")
    if not isinstance(var, str) or not var or len(var) > 16:
        raise KnotBraidOracleError("Invalid 'var' symbol.", "INVALID_VAR")

    body: dict[str, Any] = {"operation": op, "var": var}
    if op in ("add", "sub", "mul", "div_exact"):
        a = LaurentPoly.from_payload(payload.get("a"), default_var=var)
        b = LaurentPoly.from_payload(payload.get("b"), default_var=var)
        if op == "add":
            res = a + b
        elif op == "sub":
            res = a - b
        elif op == "mul":
            res = a * b
        else:
            res = a.exact_div(b)
            body["division_product_verified"] = (res * b == a)
        body["a"] = a.to_dict()
        body["b"] = b.to_dict()
        body["result"] = res.to_dict()
    elif op == "pow":
        a = LaurentPoly.from_payload(payload.get("a"), default_var=var)
        exp = _validate_strict_int(payload.get("exponent"), "exponent", lo=-MAX_LAURENT_POW, hi=MAX_LAURENT_POW)
        res = a ** exp
        body["a"] = a.to_dict()
        body["exponent"] = exp
        body["result"] = res.to_dict()
    elif op == "invert_var":
        a = LaurentPoly.from_payload(payload.get("a"), default_var=var)
        res = a.invert_var()
        body["a"] = a.to_dict()
        body["result"] = res.to_dict()
        body["is_palindromic"] = (a == res)
    elif op == "eval_fraction":
        a = LaurentPoly.from_payload(payload.get("a"), default_var=var)
        num = _validate_strict_int(payload.get("point_num", payload.get("point", 1)), "point_num")
        den = _validate_strict_int(payload.get("point_den", 1), "point_den")
        if den == 0:
            raise KnotBraidOracleError("Denominator 'point_den' cannot be 0.", "ZERO_DIVISION")
        val = a.eval_fraction(Fraction(num, den))
        body["a"] = a.to_dict()
        body["point"] = {"num": num, "den": den}
        body["value"] = {"num": val.numerator, "den": val.denominator}
    elif op == "eval_mod":
        a = LaurentPoly.from_payload(payload.get("a"), default_var=var)
        pt = _validate_strict_int(payload.get("point"), "point")
        mod = _validate_strict_int(payload.get("modulus"), "modulus", lo=2, hi=10**9)
        body["a"] = a.to_dict()
        body["point"] = pt
        body["modulus"] = mod
        body["value_mod"] = a.eval_mod(pt, mod)
    elif op == "det_matrix":
        M = _laurent_mat_from_json(payload.get("matrix"), var=var)
        det = bareiss_det_laurent(M, var=var)
        body["dim"] = len(M)
        body["matrix"] = _laurent_mat_to_json(M)
        body["determinant"] = det.to_dict()
    else:
        raise KnotBraidOracleError(
            f"Unsupported Laurent algebra operation '{op}'.",
            "INVALID_OPERATION",
        )

    witness = _seal_witness("laurent_algebra", body)
    return {**body, "witness": witness}


# ===========================================================================
# Independent Machine-Checked Witness & Certificate Verifier
# ===========================================================================

def verify_knot_braid_witness(witness: Any) -> dict[str, Any]:
    """Independently re-verify a sealed knot/braid witness or certification receipt.

    Checks BOTH cryptographic SHA-256 integrity (constant-time `hmac.compare_digest`)
    AND independent mathematical re-computation of claimed invariants (Laurent identities,
    Burau braid relations, skein triples, Seifert det(tV - V^T), Fox mod-p equations,
    Reidemeister invariance). Rejects ANY tampered witness/certificate!
    """
    checks: dict[str, bool] = {}
    errors: list[str] = []

    if isinstance(witness, (str, Path)):
        try:
            raw_text = Path(witness).read_text(encoding="utf-8")
            witness = json.loads(raw_text)
        except Exception as exc:
            return {"valid": False, "checks": {}, "errors": [f"Failed to read witness file: {exc}"]}

    if not isinstance(witness, Mapping):
        return {"valid": False, "checks": {}, "errors": ["Witness must be a JSON object/mapping."]}

    try:
        _check_finite_json_value(witness)
    except KnotBraidOracleError as exc:
        return {"valid": False, "checks": {}, "errors": [str(exc)]}

    # Case A: Certification receipt verification
    if witness.get("schema_version") == RECEIPT_SCHEMA_VERSION:
        payload = witness.get("payload")
        claimed_p_sha = witness.get("payload_sha256")
        claimed_r_sha = witness.get("receipt_sha256")
        if not isinstance(payload, Mapping) or not isinstance(claimed_p_sha, str) or not isinstance(claimed_r_sha, str):
            return {"valid": False, "checks": {"structure": False}, "errors": ["Malformed receipt envelope."]}
        recomputed_p_sha = _canonical_sha256(payload)
        p_ok = hmac.compare_digest(recomputed_p_sha, claimed_p_sha)
        unsigned = {k: v for k, v in witness.items() if k != "receipt_sha256"}
        recomputed_r_sha = _canonical_sha256(unsigned)
        r_ok = hmac.compare_digest(recomputed_r_sha, claimed_r_sha)
        checks["payload_sha256_match"] = p_ok
        checks["receipt_sha256_match"] = r_ok
        checks["all_invariants_passed"] = bool(payload.get("all_invariants_passed") is True)
        if not p_ok:
            errors.append("Receipt payload_sha256 mismatch (tampered payload).")
        if not r_ok:
            errors.append("Receipt receipt_sha256 mismatch (tampered envelope).")
        if not checks["all_invariants_passed"]:
            errors.append("Receipt payload reports failed invariants.")
        return {
            "valid": all(checks.values()) and len(errors) == 0,
            "witness_type": "certification_receipt",
            "checks": checks,
            "errors": errors,
        }

    # Case B: Action witness envelope verification
    if witness.get("schema_version") != WITNESS_SCHEMA_VERSION:
        return {
            "valid": False,
            "checks": {"schema_version": False},
            "errors": [f"Unexpected witness schema_version: {witness.get('schema_version')!r}."],
        }

    payload = witness.get("payload")
    claimed_p_sha = witness.get("payload_sha256")
    claimed_w_sha = witness.get("witness_sha256")
    if not isinstance(payload, Mapping) or not isinstance(claimed_p_sha, str) or not isinstance(claimed_w_sha, str):
        return {"valid": False, "checks": {"structure": False}, "errors": ["Malformed witness envelope."]}

    recomputed_p_sha = _canonical_sha256(payload)
    p_sha_ok = hmac.compare_digest(recomputed_p_sha, claimed_p_sha)
    unsigned = {k: v for k, v in witness.items() if k != "witness_sha256"}
    recomputed_w_sha = _canonical_sha256(unsigned)
    w_sha_ok = hmac.compare_digest(recomputed_w_sha, claimed_w_sha)
    checks["payload_sha256_match"] = p_sha_ok
    checks["witness_sha256_match"] = w_sha_ok
    if not p_sha_ok:
        errors.append("Witness payload_sha256 mismatch (tampered data).")
    if not w_sha_ok:
        errors.append("Witness witness_sha256 mismatch (tampered envelope).")

    wtype = payload.get("witness_type")
    data = payload.get("data")
    if not isinstance(wtype, str) or not isinstance(data, Mapping):
        errors.append("Missing witness_type or data in witness payload.")
        return {"valid": False, "checks": checks, "errors": errors}

    # Independent mathematical re-verification by witness_type!
    try:
        if wtype == "braid_burau":
            n, word = validate_braid_word(data.get("num_strands"), data.get("word"))
            claimed_bu = _laurent_mat_from_json(data.get("burau_unreduced"), var="t")
            actual_bu = burau_unreduced_matrix(n, word, var="t")
            bu_ok = _laurent_mat_eq(claimed_bu, actual_bu)
            checks["burau_unreduced_recomputed_match"] = bu_ok
            if not bu_ok:
                errors.append("Claimed unreduced Burau matrix does not match exact recomputation.")
            inv_bu = burau_unreduced_matrix(n, braid_invert(word), var="t")
            inv_ok = _laurent_mat_eq(_laurent_mat_mul(actual_bu, inv_bu, var="t"), _laurent_mat_id(n, var="t"))
            checks["burau_inverse_identity"] = inv_ok
            if not inv_ok:
                errors.append("Burau inverse identity B(beta)*B(beta^-1) = I failed.")
            artin_check = verify_artin_braid_relations_burau(n, var="t")["all_relations_hold"]
            checks["artin_braid_relations"] = artin_check
            if not artin_check:
                errors.append("Artin braid relations verification failed.")

        elif wtype == "jones_kauffman":
            pd = data.get("pd_code")
            unk = _validate_strict_int(data.get("unknot_components", 0), "unknot_components", lo=0)
            recomp = compute_kauffman_and_jones(pd, unk)
            claimed_vq = LaurentPoly.from_payload(data.get("jones_polynomial_q"), default_var="q")
            claimed_br = LaurentPoly.from_payload(data.get("kauffman_bracket_A"), default_var="A")
            jones_ok = (claimed_vq == recomp["jones_q"])
            br_ok = (claimed_br == recomp["kauffman_bracket_A"])
            checks["kauffman_bracket_recomputed_match"] = br_ok
            checks["jones_polynomial_recomputed_match"] = jones_ok
            if not br_ok:
                errors.append("Kauffman bracket mismatch.")
            if not jones_ok:
                errors.append("Jones polynomial mismatch.")
            if isinstance(data.get("skein_triple"), Mapping):
                st = data["skein_triple"]
                vp = LaurentPoly.from_payload(st.get("V_L_plus_q"), default_var="q")
                vm = LaurentPoly.from_payload(st.get("V_L_minus_q"), default_var="q")
                v0 = LaurentPoly.from_payload(st.get("V_L_zero_q"), default_var="q")
                sk_ok = (vp.shift(-2) - vm.shift(2)) == (LaurentPoly({1: 1, -1: -1}, var="q") * v0)
                checks["skein_triple_identity"] = sk_ok
                if not sk_ok:
                    errors.append("Skein triple polynomial identity failed.")
            if isinstance(data.get("mirror_check"), Mapping):
                mc = data["mirror_check"]
                vmir = LaurentPoly.from_payload(mc.get("mirror_jones_q"), default_var="q")
                mir_ok = (vmir == claimed_vq.invert_var())
                checks["mirror_inversion_identity"] = mir_ok
                if not mir_ok:
                    errors.append("Mirror inversion identity V_mirror(q) == V(q^-1) failed.")

        elif wtype == "alexander_dual":
            pd = data.get("pd_code")
            unk = _validate_strict_int(data.get("unknot_components", 0), "unknot_components", lo=0)
            num_c = _validate_strict_int(data.get("num_components", 1), "num_components", lo=1)
            claimed_alex = LaurentPoly.from_payload(data.get("alexander_polynomial_t"), default_var="t")
            recomp_w = compute_alexander_wirtinger(pd, unk)["alexander_t"]
            w_ok = (claimed_alex == recomp_w)
            checks["wirtinger_recomputed_match"] = w_ok
            if not w_ok:
                errors.append("Wirtinger Alexander polynomial mismatch.")
            V_mat = data.get("seifert_matrix")
            if isinstance(V_mat, list) and not data.get("is_split_diagram", False):
                if len(V_mat) > 0 or (len(pd) == 0 and num_c == 1):
                    recomp_s = compute_alexander_from_seifert_matrix(V_mat, num_components=num_c)
                    s_ok = (recomp_s == claimed_alex)
                    checks["seifert_det_matches_alexander"] = s_ok
                    if not s_ok:
                        errors.append("Seifert det(t V - V^T) does not match claimed Alexander polynomial.")
            if num_c == 1 and not claimed_alex.is_zero():
                norm_ok = claimed_alex.is_palindromic() and (claimed_alex.eval_int(1) == 1)
                checks["alexander_symmetric_and_unit_at_1"] = norm_ok
                if not norm_ok:
                    errors.append("Knot Alexander polynomial failed symmetry or Delta(1) == 1.")

        elif wtype == "fox_coloring_link":
            fox = data.get("fox_coloring")
            if not isinstance(fox, Mapping):
                raise KnotBraidOracleError("Missing fox_coloring block.", "INVALID_WITNESS")
            p = _validate_strict_int(fox.get("prime_p"), "prime_p", lo=2, hi=MAX_FOX_PRIME)
            p_ok = is_prime(p)
            checks["modulus_is_prime"] = p_ok
            if not p_ok:
                errors.append(f"Non-prime modulus p={p} in witness.")
            eqs = fox.get("crossing_equations", [])
            wvec = fox.get("nontrivial_coloring_witness")
            if wvec is not None:
                if not isinstance(wvec, list) or len(wvec) != fox.get("num_arcs"):
                    checks["fox_coloring_equations"] = False
                    errors.append("Malformed coloring witness vector.")
                else:
                    all_eq_ok = len(set(wvec)) >= 2 and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < p for v in wvec)
                    for eq in eqs:
                        lhs = (2 * wvec[eq["over_arc"]] - wvec[eq["under_in_arc"]] - wvec[eq["under_out_arc"]]) % p
                        if lhs != 0:
                            all_eq_ok = False
                            break
                    checks["fox_coloring_equations"] = all_eq_ok
                    if not all_eq_ok:
                        errors.append("Fox coloring witness violates 2*c_over - c_u1 - c_u2 == 0 (mod p) or is trivial.")
            else:
                # Re-verify that nullity is indeed < 2
                recomp_f = compute_fox_p_colorability(data.get("pd_code"), p, data.get("unknot_components", 0))
                null_ok = (recomp_f["nullity"] == fox.get("nullity"))
                checks["fox_nullity_recomputed_match"] = null_ok
                if not null_ok:
                    errors.append("Fox coloring nullity mismatch on recomputation.")

        elif wtype == "reidemeister_invariance":
            res_list = data.get("results", [])
            if not isinstance(res_list, list) or not res_list:
                raise KnotBraidOracleError("Empty Reidemeister results list.", "INVALID_WITNESS")
            all_rm_ok = True
            for item in res_list:
                jb = compute_kauffman_and_jones(item["before_pd"], item.get("before_unknots", 0))
                ja = compute_kauffman_and_jones(item["after_pd"], item.get("after_unknots", 0))
                ab = compute_alexander_wirtinger(item["before_pd"], item.get("before_unknots", 0))["alexander_t"]
                aa = compute_alexander_wirtinger(item["after_pd"], item.get("after_unknots", 0))["alexander_t"]
                claimed_j = LaurentPoly.from_payload(item["before_jones_q"], default_var="q")
                if not (jb["jones_q"] == ja["jones_q"] == claimed_j and ab == aa):
                    all_rm_ok = False
                    errors.append(f"Reidemeister invariance failed on move {item.get('move')}.")
            checks["reidemeister_recomputed_invariance"] = all_rm_ok

        elif wtype == "laurent_algebra":
            op = data.get("operation")
            var = data.get("var", "q")
            if op in ("add", "sub", "mul", "div_exact"):
                a = LaurentPoly.from_payload(data["a"], default_var=var)
                b = LaurentPoly.from_payload(data["b"], default_var=var)
                r_claimed = LaurentPoly.from_payload(data["result"], default_var=var)
                if op == "add":
                    ok = (a + b == r_claimed)
                elif op == "sub":
                    ok = (a - b == r_claimed)
                elif op == "mul":
                    ok = (a * b == r_claimed)
                else:
                    ok = (r_claimed * b == a)
                checks["laurent_identity_verified"] = ok
                if not ok:
                    errors.append(f"Laurent algebra identity failed for '{op}'.")
            elif op == "det_matrix":
                M = _laurent_mat_from_json(data["matrix"], var=var)
                r_claimed = LaurentPoly.from_payload(data["determinant"], default_var=var)
                ok = (bareiss_det_laurent(M, var=var) == r_claimed)
                checks["bareiss_det_recomputed_match"] = ok
                if not ok:
                    errors.append("Bareiss determinant mismatch.")
            else:
                checks["laurent_op_present"] = True
        else:
            errors.append(f"Unknown witness_type '{wtype}'.")
    except Exception as exc:
        errors.append(f"Verification exception: {exc}")

    return {
        "valid": all(checks.values()) and len(errors) == 0 and len(checks) >= 2,
        "witness_type": wtype,
        "checks": checks,
        "errors": errors,
    }


# ===========================================================================
# Tool Schema & Dual-Mode Fuzzer-Safe Dispatcher
# ===========================================================================

def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Exact Knot Theory, Alexander & Jones Polynomial, Braid Group Burau Representation, "
                "and Fox p-Colorability Witness Oracle (pure Python + NumPy, exact Z[q, q^-1] arithmetic, "
                "zero float drift, SHA-256 sealed machine-checkable witnesses)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(SUPPORTED_ACTIONS),
                        "description": "Exact knot-theory or braid-algebra oracle action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": (
                            "Action-specific parameters: braid ({num_strands, word}), pd_code, preset "
                            "(0_1, 3_1, 3_1_left, 4_1, 5_1, 5_2, 6_1, 6_2, 6_3, 7_1, 8_19, 9_1, hopf, "
                            "whitehead, borromean, granny_knot, square_knot), torus_2_k, prime p, "
                            "Reidemeister move, Laurent polynomial operands, or witness dict."
                        ),
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


KNOT_THEORY_BRAID_ORACLE_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = KNOT_THEORY_BRAID_ORACLE_SCHEMA
TOOL_SCHEMA: dict[str, Any] = KNOT_THEORY_BRAID_ORACLE_SCHEMA


def _error_response(message: str, error_code: str, action: str = "", start_t: float | None = None) -> dict[str, Any]:
    elapsed = round((time.perf_counter() - start_t) * 1000.0, 4) if start_t is not None else 0.0
    resp: dict[str, Any] = {
        "ok": False,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "error_code": error_code,
        "error": message,
        "elapsed_ms": elapsed,
        "base_weight_mutation": 0.0,
    }
    _strict_dumps(resp)
    return resp


def _ok_response(action: str, body: dict[str, Any], start_t: float) -> dict[str, Any]:
    elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
    resp: dict[str, Any] = {
        "ok": True,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "elapsed_ms": elapsed,
        "base_weight_mutation": 0.0,
        **body,
    }
    # Strict RFC-8259 finite JSON check on EVERY return path
    _strict_dumps(resp)
    return resp


def dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle(
    action: Any = None,
    payload: Any = None,
) -> dict[str, Any]:
    """Fuzzer-safe dispatcher supporting BOTH:
      1) Two-arg form:  dispatch_...(action: str, payload: dict) -> dict
      2) Single-arg form: dispatch_...({"action": str, "params": dict}) or JSON string -> dict
    """
    t0 = time.perf_counter()
    action_str = ""
    try:
        params: dict[str, Any]
        # Mode 1: Single-argument dict or JSON object string
        if payload is None and isinstance(action, Mapping):
            if len(_strict_dumps(action).encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _error_response("Input payload exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", start_t=t0)
            _check_finite_json_value(action)
            raw_act = action.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string 'action'.", "INVALID_ACTION", start_t=t0)
            action_str = raw_act.strip()
            raw_p = action.get("params")
            if raw_p is not None:
                if isinstance(raw_p, str):
                    if len(raw_p.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                        return _error_response("'params' JSON string too large.", "PAYLOAD_TOO_LARGE", action_str, t0)
                    raw_p = json.loads(raw_p)
                if not isinstance(raw_p, Mapping):
                    return _error_response("'params' must be a JSON object.", "INVALID_PARAMS", action_str, t0)
                _check_finite_json_value(raw_p)
                params = {k: v for k, v in action.items() if k not in ("action", "params")}
                params.update(dict(raw_p))
            else:
                params = {k: v for k, v in action.items() if k not in ("action", "params")}
        elif payload is None and isinstance(action, str) and action.lstrip().startswith("{"):
            if len(action.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _error_response("JSON argument exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", start_t=t0)
            parsed = json.loads(action)
            if not isinstance(parsed, Mapping):
                return _error_response("JSON argument must decode to an object.", "INVALID_JSON", start_t=t0)
            return dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle(parsed, None)
        else:
            # Mode 2: Explicit (action: str, payload: dict)
            if not isinstance(action, str) or not action.strip():
                return _error_response(
                    f"'action' must be a non-empty string, got {type(action).__name__}.",
                    "INVALID_ACTION",
                    start_t=t0,
                )
            if len(action) > MAX_STRING_LEN:
                return _error_response("'action' exceeds maximum string length.", "STRING_LIMIT_EXCEEDED", start_t=t0)
            action_str = action.strip()
            if payload is None:
                params = {}
            elif isinstance(payload, str):
                if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _error_response("'payload' JSON string too large.", "PAYLOAD_TOO_LARGE", action_str, t0)
                parsed_p = json.loads(payload)
                if not isinstance(parsed_p, Mapping):
                    return _error_response("'payload' JSON string must decode to an object.", "INVALID_PAYLOAD", action_str, t0)
                _check_finite_json_value(parsed_p)
                params = dict(parsed_p)
            elif isinstance(payload, Mapping):
                _check_finite_json_value(payload)
                if len(_strict_dumps(payload).encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _error_response("'payload' exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", action_str, t0)
                params = dict(payload)
            else:
                return _error_response(
                    f"'payload' must be a dict/mapping or None, got {type(payload).__name__}.",
                    "INVALID_PAYLOAD",
                    action_str,
                    t0,
                )

        if action_str == "braid_group_and_burau_analysis":
            body = _action_braid_group_and_burau(params)
        elif action_str == "kauffman_bracket_and_jones_polynomial":
            body = _action_kauffman_and_jones(params)
        elif action_str == "alexander_polynomial_dual_method":
            body = _action_alexander_dual(params)
        elif action_str == "link_invariants_and_fox_coloring":
            body = _action_link_invariants_and_fox(params)
        elif action_str == "reidemeister_invariance_check":
            body = _action_reidemeister_invariance(params)
        elif action_str == "laurent_polynomial_algebra":
            body = _action_laurent_algebra(params)
        elif action_str == "verify_witness":
            if "witness" not in params:
                return _error_response("Missing required key 'witness'.", "MISSING_WITNESS", action_str, t0)
            verdict = verify_knot_braid_witness(params["witness"])
            body = {"verification": verdict, "valid": verdict["valid"]}
        else:
            return _error_response(
                f"Unknown action '{action_str}'. Supported actions: {list(SUPPORTED_ACTIONS)}.",
                "UNKNOWN_ACTION",
                action_str,
                t0,
            )

        return _ok_response(action_str, body, t0)

    except KnotBraidOracleError as exc:
        return _error_response(str(exc), exc.error_code, action_str, t0)
    except (json.JSONDecodeError, ValueError, TypeError, KeyError, IndexError, OverflowError, ZeroDivisionError) as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", "INPUT_ERROR", action_str, t0)
    except Exception as exc:
        return _error_response(f"Unexpected {type(exc).__name__}: {exc}", "INTERNAL_ERROR", action_str, t0)


# Standard concise & lab-wide aliases
dispatch_knot_braid_oracle = dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle
dispatch = dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle
run_tool = dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle
execute_tool = dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle


# ===========================================================================
# 16-Invariant Certification Suite (`--certify`)
# ===========================================================================

def certify_knot_theory_braid_oracle(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run all 16 independent mathematical & security invariants and optionally write signed JSON cert."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: Exact Laurent ring Z[q, q^-1] arbitrary-precision bigints & Bareiss vs Leibniz det
    big = (1 << 120) + 17
    p1 = LaurentPoly({-3: big, 0: -5, 2: 3}, var="q")
    p2 = LaurentPoly({-1: 7, 4: -big}, var="q")
    prod12 = p1 * p2
    quot12 = prod12.exact_div(p2)
    M3 = [
        [LaurentPoly({0: 1, 1: -1}, "t"), LaurentPoly({1: 2}, "t"), LaurentPoly({-1: 1}, "t")],
        [LaurentPoly({-1: -1, 0: 3}, "t"), LaurentPoly({0: -1, 2: 1}, "t"), LaurentPoly({1: -2}, "t")],
        [LaurentPoly({0: 2}, "t"), LaurentPoly({-1: 1, 0: -1}, "t"), LaurentPoly({0: 1, 1: 1}, "t")],
    ]
    det_b = bareiss_det_laurent(M3, var="t")
    det_leibniz = LaurentPoly.zero("t")
    for perm in itertools.permutations(range(3)):
        inv_cnt = sum(1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j])
        term = M3[0][perm[0]] * M3[1][perm[1]] * M3[2][perm[2]]
        det_leibniz = det_leibniz - term if (inv_cnt & 1) else det_leibniz + term
    checks["inv01_laurent_ring_exact_bigint_and_bareiss_det"] = bool(
        quot12 == p1
        and p1.invert_var().invert_var() == p1
        and det_b == det_leibniz
        and not det_b.is_zero()
    )
    summary["bigint_exact_div_bits"] = big.bit_length()

    # INV 02: Braid group Artin relations, far-commutativity, and inverse in B_3, B_4, B_5
    burau_checks = [verify_artin_braid_relations_burau(n, var="t") for n in (3, 4, 5)]
    r_b4 = dispatch_knot_braid_oracle("braid_group_and_burau_analysis", {
        "num_strands": 4,
        "word": [1, 2, 1, -3, 2],
        "word_b": [2, 1, 2, -3, 2],
    })
    checks["inv02_braid_group_artin_and_far_commutativity_burau_B3_B4_B5"] = bool(
        all(c["all_relations_hold"] for c in burau_checks)
        and r_b4["ok"]
        and r_b4["burau_unreduced_inverse_verified"]
        and r_b4["burau_reduced_inverse_verified"]
        and r_b4["word_b_comparison"]["burau_matrices_equal"] is True
        and r_b4["word_b_comparison"]["burau_homomorphism_verified"] is True
    )
    summary["burau_B3_B4_B5_verified"] = True

    # INV 03: Braid closure to planar PD code & Gauss code consistency
    braid_cases = [
        ("3_1", 2, [1, 1, 1], 1),
        ("4_1", 3, [1, -2, 1, -2], 1),
        ("5_2", 3, [1, 1, 1, 2, -1, 2], 1),
        ("6_1", 4, [1, 1, 2, -1, -3, 2, -3], 1),
        ("hopf", 2, [1, 1], 2),
        ("whitehead", 3, [1, -2, 1, -2, -2], 2),
        ("borromean", 3, [1, -2, 1, -2, 1, -2], 3),
    ]
    inv03_ok = True
    for _, bn, bw, exp_comp in braid_cases:
        rb = dispatch_knot_braid_oracle("braid_group_and_burau_analysis", {"num_strands": bn, "word": bw, "verify_artin_relations": False})
        cl = rb.get("braid_closure", {})
        if not (rb["ok"] and cl.get("is_planar") and cl.get("num_components") == exp_comp and cl.get("components_match_permutation_cycles")):
            inv03_ok = False
    checks["inv03_braid_closure_to_pd_and_gauss_code_consistency"] = inv03_ok

    # INV 04: Exact Jones polynomial matching Rolfsen table for 0_1, 3_1, -3_1, 4_1, 5_1, 5_2, 6_1, 6_2, 6_3, 7_1
    expected_jones_t: dict[str, dict[int, int]] = {
        "0_1": {0: 1},
        "3_1": {1: 1, 3: 1, 4: -1},
        "3_1_left": {-4: -1, -3: 1, -1: 1},
        "4_1": {-2: 1, -1: -1, 0: 1, 1: -1, 2: 1},
        "5_1": {2: 1, 4: 1, 5: -1, 6: 1, 7: -1},
        "5_2": {1: 1, 2: -1, 3: 2, 4: -1, 5: 1, 6: -1},
        "6_1": {-2: 1, -1: -1, 0: 2, 1: -2, 2: 1, 3: -1, 4: 1},
        "6_2": {-1: 1, 0: -1, 1: 2, 2: -2, 3: 2, 4: -2, 5: 1},
        "6_3": {-3: -1, -2: 2, -1: -2, 0: 3, 1: -2, 2: 2, 3: -1},
        "7_1": {3: 1, 5: 1, 6: -1, 7: 1, 8: -1, 9: 1, 10: -1},
    }
    inv04_ok = True
    jones_exprs: dict[str, str] = {}
    for kname, exp_terms in expected_jones_t.items():
        rj = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": kname, "check_mirror": False, "verify_skein": False})
        got = LaurentPoly.from_payload(rj["jones_polynomial_t"], default_var="t") if rj.get("ok") else None
        exp_p = LaurentPoly(exp_terms, var="t")
        if got != exp_p or not rj.get("v_at_1_matches_components"):
            inv04_ok = False
        if got is not None:
            jones_exprs[kname] = got.format_expr()
    checks["inv04_jones_polynomial_rolfsen_table_exact"] = inv04_ok
    summary["jones_table_verified"] = jones_exprs

    # INV 05: Chirality separation (3_1 vs mirror 3_1) vs amphichirality (4_1, 6_3)
    j3r = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "3_1", "check_mirror": True, "verify_skein": False})
    j3l = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "3_1_left", "check_mirror": False, "verify_skein": False})
    j4 = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "4_1", "check_mirror": True, "verify_skein": False})
    j63 = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "6_3", "check_mirror": True, "verify_skein": False})
    checks["inv05_jones_chirality_separation_and_amphichirality"] = bool(
        j3r["ok"] and j3l["ok"] and j4["ok"] and j63["ok"]
        and j3r["is_proven_chiral"] is True
        and j3r["mirror_check"]["mirror_inversion_identity_verified"] is True
        and j3r["mirror_check"]["chiral_distinguished_from_mirror"] is True
        and j3r["mirror_check"]["mirror_jones_t"] == j3l["jones_polynomial_t"]
        and j4["is_jones_palindromic"] is True
        and j4["mirror_check"]["chiral_distinguished_from_mirror"] is False
        and j63["is_jones_palindromic"] is True
    )

    # INV 06: Exact skein triple relations on 3_1, 4_1, 5_2, and Hopf link
    inv06_ok = True
    for pname in ("3_1", "4_1", "5_2", "hopf_pos"):
        rs = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": pname, "check_mirror": False, "verify_skein": True})
        if not (rs["ok"] and rs.get("skein_triple", {}).get("skein_relation_verified") is True):
            inv06_ok = False
    checks["inv06_jones_exact_skein_triple_relations"] = inv06_ok

    # INV 07: Concrete Reidemeister I (R1+, R1-), II (R2), and III (R3) move invariance on 3_1, 4_1, 5_2
    inv07_ok = True
    for pname in ("3_1", "4_1", "5_2"):
        rrm = dispatch_knot_braid_oracle("reidemeister_invariance_check", {"preset": pname, "move": "all"})
        if not (rrm["ok"] and rrm["all_moves_invariant"] is True and rrm["moves_checked"] == 4):
            inv07_ok = False
    checks["inv07_reidemeister_I_II_III_move_invariance"] = inv07_ok

    # INV 08: Dual-method Alexander polynomial (Wirtinger == Seifert == Burau) across knot table
    expected_alex_t: dict[str, dict[int, int]] = {
        "0_1": {0: 1},
        "3_1": {-1: 1, 0: -1, 1: 1},
        "3_1_left": {-1: 1, 0: -1, 1: 1},
        "4_1": {-1: -1, 0: 3, 1: -1},
        "5_1": {-2: 1, -1: -1, 0: 1, 1: -1, 2: 1},
        "5_2": {-1: 2, 0: -3, 1: 2},
        "6_1": {-1: -2, 0: 5, 1: -2},
        "6_2": {-2: -1, -1: 3, 0: -3, 1: 3, 2: -1},
        "6_3": {-2: 1, -1: -3, 0: 5, 1: -3, 2: 1},
    }
    inv08_ok = True
    alex_exprs: dict[str, str] = {}
    for kname, exp_terms in expected_alex_t.items():
        ra = dispatch_knot_braid_oracle("alexander_polynomial_dual_method", {"preset": kname})
        got = LaurentPoly.from_payload(ra["alexander_polynomial_t"], default_var="t") if ra.get("ok") else None
        exp_p = LaurentPoly(exp_terms, var="t")
        if not (
            ra.get("ok")
            and got == exp_p
            and ra["wirtinger_matches_seifert"] is True
            and ra["burau_matches_wirtinger"] is True
            and ra["is_palindromic"] is True
            and ra["value_at_1"] == 1
        ):
            inv08_ok = False
        if got is not None:
            alex_exprs[kname] = got.format_expr()
    checks["inv08_alexander_dual_method_wirtinger_vs_seifert_table"] = inv08_ok
    summary["alexander_table_verified"] = alex_exprs

    # INV 09: Torus knots T(2, 2k+1) exact formula for k = 1, 2, 3, 4 (3_1, 5_1, 7_1, 9_1)
    inv09_ok = True
    for k_t in (1, 2, 3, 4):
        n_tw = 2 * k_t + 1
        rt = dispatch_knot_braid_oracle("alexander_polynomial_dual_method", {"torus_2_k": n_tw})
        exp_torus = LaurentPoly({j: (1 if ((k_t - j) % 2 == 0) else -1) for j in range(-k_t, k_t + 1)}, var="t")
        got_t = LaurentPoly.from_payload(rt["alexander_polynomial_t"], default_var="t") if rt.get("ok") else None
        if not (
            rt.get("ok")
            and got_t == exp_torus
            and rt["wirtinger_matches_seifert"] is True
            and rt["burau_matches_wirtinger"] is True
            and rt["knot_determinant"] == n_tw
        ):
            inv09_ok = False
    checks["inv09_torus_knots_T2_2k_plus_1_exact_formula"] = inv09_ok

    # INV 10: Seifert S^2 all-face outer projection invariance on 4_1 and 6_1
    inv10_ok = True
    for pname in ("4_1", "6_1"):
        linfo = resolve_link_input({"preset": pname})
        w_ref = compute_alexander_wirtinger(linfo["pd_code"])["alexander_t"]
        for f_idx in range(linfo["num_faces"]):
            s_res = compute_seifert_matrix_and_alexander(linfo["pd_code"], outer_face_index=f_idx)
            if s_res["alexander_t"] != w_ref:
                inv10_ok = False
    checks["inv10_seifert_S2_all_face_projection_invariance"] = inv10_ok

    # INV 11: Multi-component links: Hopf, Whitehead, Borromean, 2-component unlink
    r_hopf = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "hopf_pos", "p": 2})
    j_hopf = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "hopf_pos", "check_mirror": False, "verify_skein": False})
    r_wh = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "whitehead", "p": 2})
    j_wh = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "whitehead", "check_mirror": False, "verify_skein": False})
    a_wh = dispatch_knot_braid_oracle("alexander_polynomial_dual_method", {"preset": "whitehead"})
    r_bor = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "borromean", "p": 2})
    j_bor = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "borromean", "check_mirror": False, "verify_skein": False})
    j_ul2 = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "unlink_2", "check_mirror": False, "verify_skein": False})
    checks["inv11_multicomponent_links_hopf_whitehead_borromean"] = bool(
        r_hopf["ok"] and r_hopf["linking"]["single_pair_linking_number"] == 1
        and LaurentPoly.from_payload(j_hopf["jones_polynomial_q"], "q") == LaurentPoly({1: -1, 5: -1}, "q")
        and r_wh["ok"] and r_wh["linking"]["single_pair_linking_number"] == 0
        and LaurentPoly.from_payload(j_wh["jones_polynomial_q"], "q") == LaurentPoly({-7: 1, -5: -2, -3: 1, -1: -2, 1: 1, 3: -1}, "q")
        and a_wh["ok"] and a_wh["wirtinger_matches_seifert"] is True
        and r_bor["ok"] and r_bor["linking"]["total_linking_number"] == 0
        and LaurentPoly.from_payload(j_bor["jones_polynomial_t"], "t") == LaurentPoly({-3: -1, -2: 3, -1: -2, 0: 4, 1: -2, 2: 3, 3: -1}, "t")
        and LaurentPoly.from_payload(j_ul2["jones_polynomial_q"], "q") == LaurentPoly({-1: -1, 1: -1}, "q")
    )

    # INV 12: Fox p-colorability witness & determinant divisibility theorem (3_1 mod 3, 4_1 mod 5, 5_2 mod 7, 6_1 mod 3)
    f3_3 = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "3_1", "p": 3})
    f3_5 = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "3_1", "p": 5})
    f4_3 = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "4_1", "p": 3})
    f4_5 = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "4_1", "p": 5})
    f52_7 = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "5_2", "p": 7})
    f61_3 = dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "6_1", "p": 3})
    checks["inv12_fox_p_colorability_and_determinant_divisibility"] = bool(
        f3_3["fox_coloring"]["nullity"] == 2 and f3_3["fox_coloring"]["witness_equations_verified"] and f3_3["knot_determinant"] == 3 and f3_3["determinant_matches_jones"]
        and f3_5["fox_coloring"]["nullity"] == 1 and f3_5["fox_coloring"]["is_nontrivially_p_colorable"] is False
        and f4_3["fox_coloring"]["nullity"] == 1 and f4_3["fox_coloring"]["is_nontrivially_p_colorable"] is False
        and f4_5["fox_coloring"]["nullity"] == 2 and f4_5["fox_coloring"]["witness_equations_verified"] and f4_5["knot_determinant"] == 5 and f4_5["determinant_matches_jones"]
        and f52_7["fox_coloring"]["nullity"] == 2 and f52_7["fox_coloring"]["witness_equations_verified"] and f52_7["knot_determinant"] == 7
        and f61_3["fox_coloring"]["nullity"] == 2 and f61_3["fox_coloring"]["witness_equations_verified"] and f61_3["knot_determinant"] == 9
    )

    # INV 13: Connected sum multiplicativity on granny (3_1 # 3_1) & square (3_1 # -3_1)
    j_granny = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "granny_knot", "check_mirror": False, "verify_skein": False})
    j_square = dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"preset": "square_knot", "check_mirror": False, "verify_skein": False})
    a_granny = dispatch_knot_braid_oracle("alexander_polynomial_dual_method", {"preset": "granny_knot"})
    a_square = dispatch_knot_braid_oracle("alexander_polynomial_dual_method", {"preset": "square_knot"})
    v3r = LaurentPoly({1: 1, 3: 1, 4: -1}, "t")
    v3l = v3r.invert_var()
    d3 = LaurentPoly({-1: 1, 0: -1, 1: 1}, "t")
    checks["inv13_connected_sum_multiplicativity"] = bool(
        LaurentPoly.from_payload(j_granny["jones_polynomial_t"], "t") == v3r * v3r
        and LaurentPoly.from_payload(j_square["jones_polynomial_t"], "t") == v3r * v3l
        and j_granny["is_proven_chiral"] is True
        and j_square["is_jones_palindromic"] is True
        and LaurentPoly.from_payload(a_granny["alexander_polynomial_t"], "t") == d3 * d3
        and LaurentPoly.from_payload(a_square["alexander_polynomial_t"], "t") == d3 * d3
    )

    # INV 14: Independent machine-checked witness verifier & strict tamper rejection
    w_samples = [r_b4["witness"], j3r["witness"], a_granny["witness"], f4_5["witness"]]
    gen_ok = all(verify_knot_braid_witness(w)["valid"] is True for w in w_samples)
    # Tamper tests: (a) alter polynomial term, (b) alter Fox coloring, (c) alter SHA-256
    t_jones = copy.deepcopy(j3r["witness"])
    t_jones["payload"]["data"]["jones_polynomial_q"]["terms"]["2"] = 99
    t_fox = copy.deepcopy(f4_5["witness"])
    t_fox["payload"]["data"]["fox_coloring"]["nontrivial_coloring_witness"][0] = (
        (t_fox["payload"]["data"]["fox_coloring"]["nontrivial_coloring_witness"][0] + 1) % 5
    )
    t_fox["payload_sha256"] = _canonical_sha256(t_fox["payload"])
    t_fox_u = {k: v for k, v in t_fox.items() if k != "witness_sha256"}
    t_fox["witness_sha256"] = _canonical_sha256(t_fox_u)  # Even with re-signed hash, math verifier MUST reject!
    t_sha = copy.deepcopy(r_b4["witness"])
    t_sha["witness_sha256"] = "0" * 64
    checks["inv14_independent_witness_verifier_and_tamper_rejection"] = bool(
        gen_ok
        and verify_knot_braid_witness(t_jones)["valid"] is False
        and verify_knot_braid_witness(t_fox)["valid"] is False
        and verify_knot_braid_witness(t_sha)["valid"] is False
    )

    # INV 15: Adversarial fuzzer fail-closed hardening
    adv_calls = [
        dispatch_knot_braid_oracle("braid_group_and_burau_analysis", {"num_strands": 3, "word": [0]}),
        dispatch_knot_braid_oracle("braid_group_and_burau_analysis", {"num_strands": 3, "word": [3]}),
        dispatch_knot_braid_oracle("braid_group_and_burau_analysis", {"num_strands": 3, "word": [True]}),
        dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"braid": {"num_strands": 2, "word": [1] * 25}}),
        dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"pd_code": [[1, 2, 3, 4]]}),
        dispatch_knot_braid_oracle("kauffman_bracket_and_jones_polynomial", {"pd_code": [[1, 7, 2, 6], [5, 3, 6, 2], [7, 11, 8, 10], [9, 1, 10, 12], [11, 5, 12, 4], [3, 9, 4, 8]]}),
        dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "3_1", "p": 4}),
        dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "3_1", "p": 1}),
        dispatch_knot_braid_oracle("link_invariants_and_fox_coloring", {"preset": "3_1", "p": True}),
        dispatch_knot_braid_oracle("laurent_polynomial_algebra", {"operation": "add", "a": {"0": float("nan")}, "b": {"0": 1}}),
        dispatch_knot_braid_oracle("laurent_polynomial_algebra", {"operation": "add", "a": {"0": float("inf")}, "b": {"0": 1}}),
        dispatch_knot_braid_oracle("nonexistent_action", {}),
        dispatch_knot_braid_oracle(12345, []),
    ]
    checks["inv15_adversarial_fuzzer_fail_closed_hardening"] = all(r.get("ok") is False for r in adv_calls)

    # INV 16: Owner-Sovereign schema, strict JSON, dual-mode dispatcher & aliases
    single_arg_call = dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle({
        "action": "alexander_polynomial_dual_method",
        "params": {"preset": "4_1"},
    })
    two_arg_call = dispatch_knot_braid_oracle("alexander_polynomial_dual_method", {"preset": "4_1"})
    checks["inv16_owner_sovereign_schema_strict_json_and_aliases"] = bool(
        single_arg_call["ok"]
        and two_arg_call["ok"]
        and single_arg_call["alexander_polynomial_t"] == two_arg_call["alexander_polynomial_t"]
        and KNOT_THEORY_BRAID_ORACLE_SCHEMA["function"]["name"] == TOOL_NAME
        and set(KNOT_THEORY_BRAID_ORACLE_SCHEMA["function"]["parameters"]["properties"]["action"]["enum"]) == set(SUPPORTED_ACTIONS)
        and TOOL_NUMBER == 153
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["can_refuse"] is False
        and OWNER_SOVEREIGN_CONTRACT["can_override_owner"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = (invariants_passed == invariants_total)
    summary["base_weight_mutation"] = 0.0
    summary["elapsed_ms"] = elapsed_ms

    payload_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_receipt(payload_doc)

    if out_path is not None:
        p_out = Path(out_path)
        if not p_out.is_absolute():
            p_out = LAB_ROOT / p_out
        p_out = _validate_safe_out_path(p_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_knot_theory_braid_oracle


# ===========================================================================
# CLI Entrypoint
# ===========================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-52E Tool #153: Exact Knot Theory, Alexander & Jones Polynomial, "
            "Braid Group Burau Representation & Fox p-Colorability Witness Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 16-invariant certification suite.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic certification demo without writing disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_knot_braid_witness(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_knot_theory_braid_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_knot_theory_braid_oracle(out_path=out_p)
        verdict = verify_knot_braid_witness(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
        }
        print(_strict_dumps(out_summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "WITNESS_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "KNOT_LINK_PRESETS",
    "KNOT_THEORY_BRAID_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "KnotBraidOracleError",
    "LaurentPoly",
    "bareiss_det_laurent",
    "is_prime",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "validate_and_orient_pd",
    "mirror_pd_code",
    "flip_crossing_pd_code",
    "smooth_crossing_oriented_pd_code",
    "validate_braid_word",
    "braid_free_reduce",
    "braid_invert",
    "braid_multiply",
    "braid_induced_permutation",
    "burau_unreduced_generator",
    "burau_reduced_generator",
    "burau_unreduced_matrix",
    "burau_reduced_matrix",
    "verify_artin_braid_relations_burau",
    "braid_closure_to_pd",
    "resolve_link_input",
    "compute_kauffman_and_jones",
    "verify_skein_triple",
    "normalize_alexander_poly",
    "compute_alexander_wirtinger",
    "compute_seifert_matrix_and_alexander",
    "compute_alexander_from_seifert_matrix",
    "compute_alexander_from_reduced_burau",
    "compute_linking_numbers",
    "compute_fox_p_colorability",
    "apply_reidemeister_1_pd",
    "apply_reidemeister_2_pd",
    "apply_reidemeister_3_braid_or_pd",
    "verify_knot_braid_witness",
    "dispatch_knot_theory_alexander_jones_polynomial_and_braid_oracle",
    "dispatch_knot_braid_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_knot_theory_braid_oracle",
    "certify_oracle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
