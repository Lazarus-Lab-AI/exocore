#!/usr/bin/env python3
"""Wave-52D — Tool #152: Combinatorial Designs (BIBD, Steiner Triple Systems,
Finite Projective/Affine Planes, Complete MOLS, Sylvester/Paley Hadamard Matrices
& Error-Correcting Codes, Hall/Hopcroft-Karp Latin Rectangle Completion, and
Extremal Turan/Ramsey Graph Witnesses) Oracle.

Pure Python Stdlib + NumPy ONLY (ZERO external dependencies, ZERO eval/exec/
compile/__import__/pickle/marshal/yaml/subprocess/network I/O, strict finite
JSON `allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`, 0
DeepAudit findings).

Core Deterministic Subsystems:
  1. `bibd_feasibility_and_sts`:
     - Exact BIBD(v, k, lambda) parameter feasibility: integrality of r and b
       (r*(k-1) == lambda*(v-1), b*k == v*r), Fisher's inequality (b >= v for
       incomplete designs k < v), and exact Bruck-Ryser-Chowla (BRC) /
       Schutzenberger necessary conditions via exact Hilbert symbols for
       symmetric BIBDs (b == v, r == k).
     - Exact Bose construction (v = 6t + 3) and exact Skolem construction
       (v = 6t + 1) generating genuine Steiner Triple Systems STS(v), plus
       Hadamard 2-design / projective / affine / complete BIBD construction and
       arbitrary user-supplied block-design auditing.
     - Independent incidence-matrix verifier confirming exact integer equation
       N @ N^T == (r - lambda) * I_v + lambda * J_v and exact pair multiplicity
       == lambda for every unordered pair {x, y}.

  2. `projective_affine_plane_and_mols`:
     - Exact finite field GF(q) arithmetic for primes p and prime powers
       q = p^m (including q in {4, 8, 9, 16, 25}) using dynamically verified
       irreducible polynomials over F_p and full field-axiom self-checks.
     - Finite projective plane PG(2, q) (q^2 + q + 1 points/lines, exact primal
       N @ N^T = q I + J and dual N^T @ N = q I + J certificates) and finite
       affine plane AG(2, q) (q^2 points, q^2 + q lines, q + 1 parallel classes).
     - Complete set of q - 1 Mutually Orthogonal Latin Squares (MOLS) of order q
       with exhaustive pairwise orthogonality certificate across all C(q-1, 2)
       pairs. Rejects non-prime-power orders cleanly.

  3. `hadamard_matrix_and_code`:
     - Exact Sylvester (n = 2^k), Paley Type I (n = p + 1, p == 3 mod 4 prime),
       and Paley Type II (n = 2(p + 1), p == 1 mod 4 prime) Hadamard matrices
       (plus Kronecker/prime-power auto support up to cap), normalized to
       H[0, :] == +1 and H[:, 0] == +1, with exact H in {-1, +1}^{n x n} and
       H @ H^T == n * I_n certificate.
     - Derived Hadamard (n, 2n, n/2) binary error-correcting code with exact
       all-pairs Hamming distance spectrum, minimum-distance witness d_min == n/2,
       and Plotkin bound equality verification, plus optional symmetric Hadamard
       2-design BIBD(n-1, n/2-1, n/4-1) derivation for n >= 4.

  4. `latin_rectangle_completion`:
     - Exact Hall's Marriage Theorem + Hopcroft-Karp O(E sqrt(V)) bipartite
       matching engine extending any valid r x n Latin rectangle to a full n x n
       Latin square, emitting per-row (n - k)-regularity and perfect-matching
       certificates and independently verifying the completed square.

  5. `extremal_turan_and_ramsey`:
     - Exact Turan graph T(n, r) construction, exact edge count optimality check,
       K_{r+1}-freeness verification, explicit K_{r+1} clique witnesses for EVERY
       single added non-edge (supersaturation proof), and custom graph auditing.
     - Exact Ramsey number witnesses for R(3, 3) = 6 (C_5 lower bound + exhaustive
       0-avoiding-graph upper bound), R(3, 4) = R(4, 3) = 9 (circulant Ci_8(1, 4)
       lower bound + Handshaking Lemma & exact backtracking upper bound), R(2, k) = k,
       and R(4, 4) >= 18 (Paley-17 lower bound), plus explicit clique/independent-set
       extraction on arbitrary user graphs.

  6. `verify_combinatorial_design_witness`:
     - Independent machine-checked witness verifier recomputing canonical SHA-256
       digests (constant-time comparison) AND independently verifying all
       mathematical equations from scratch (rejecting data tampering, digest
       tampering, and forged digests over invalid mathematics).
"""
from __future__ import annotations

import argparse
from collections import deque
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
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "combinatorial_designs_steiner_hadamard_and_latin_square_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-52D"
TOOL_NUMBER = 152
SCHEMA_VERSION = "exocore.combinatorial_designs_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.combinatorial_designs_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "combinatorial_designs_oracle_cert.json"
DEFAULT_SEED = 202652152

VALID_ACTIONS: tuple[str, ...] = (
    "bibd_feasibility_and_sts",
    "projective_affine_plane_and_mols",
    "hadamard_matrix_and_code",
    "latin_rectangle_completion",
    "extremal_turan_and_ramsey",
    "verify_combinatorial_design_witness",
    "certify_combinatorial_designs_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict fail-closed caps enforced BEFORE allocations or heavy loops
MAX_JSON_ARG_BYTES = 2_097_152
MAX_STRING_LEN = 16_384
MAX_TREE_DEPTH = 16
MAX_TREE_NODES = 250_000

MAX_BIBD_FEASIBILITY_V = 10_000
MAX_STS_CONSTRUCT_V = 99
MAX_BIBD_VERIFY_V = 300
MAX_BIBD_VERIFY_BLOCKS = 4_000

MAX_PLANE_Q = 25
MAX_HADAMARD_N = 64
MAX_LATIN_N = 64
MAX_TURAN_N = 64
MAX_RAMSEY_GRAPH_N = 24

_UNSET = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "read_only_telemetry": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "pure_stdlib_numpy_only": True,
    "strict_finite_json": True,
}


class CombinatorialDesignError(ValueError):
    """Structured fail-closed domain error for Tool #152."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Digest, Path Safety & Input Validation Helpers
# ---------------------------------------------------------------------------


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/Python objects into strict finite JSON primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise CombinatorialDesignError(
                f"Non-finite floating-point value encountered: {fval!r}.",
                code="NON_FINITE_NUMBER",
            )
        return fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CombinatorialDesignError(
                    f"JSON object keys must be strings, got {type(k).__name__}.",
                    code="INVALID_KEY_TYPE",
                )
            out[k] = _sanitize_for_strict_json(v)
        return out
    raise CombinatorialDesignError(
        f"Unsupported value type for strict JSON: {type(obj).__name__}.",
        code="UNSERIALIZABLE_TYPE",
    )


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _seal_witness(witness_body: dict[str, Any]) -> dict[str, Any]:
    clean_body = _sanitize_for_strict_json(witness_body)
    if "witness_sha256" in clean_body:
        clean_body = {k: v for k, v in clean_body.items() if k != "witness_sha256"}
    digest = _canonical_sha256(clean_body)
    sealed = dict(clean_body)
    sealed["witness_sha256"] = digest
    return sealed


def _validate_input_tree(obj: Any, *, max_depth: int = MAX_TREE_DEPTH, max_nodes: int = MAX_TREE_NODES) -> None:
    """Iterative fail-closed validator rejecting NaN/Inf, excessive depth, or huge payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            raise CombinatorialDesignError(
                f"Input payload exceeds MAX_TREE_NODES ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise CombinatorialDesignError(
                f"Input nesting depth exceeds MAX_TREE_DEPTH ({max_depth}).",
                code="MAX_DEPTH_EXCEEDED",
            )
        if cur is None or isinstance(cur, (bool, np.bool_)):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 128):
                raise CombinatorialDesignError("Integer magnitude exceeds safe 128-bit cap.", code="INTEGER_OVERFLOW")
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise CombinatorialDesignError("Non-finite float (NaN/Inf) rejected.", code="NON_FINITE_NUMBER")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise CombinatorialDesignError(
                    f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, np.ndarray):
            if cur.size > max_nodes:
                raise CombinatorialDesignError("NumPy array exceeds node cap.", code="PAYLOAD_TOO_LARGE")
            stack.append((cur.tolist(), depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > max_nodes:
                raise CombinatorialDesignError("Sequence exceeds node cap.", code="PAYLOAD_TOO_LARGE")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, Mapping):
            if len(cur) > max_nodes:
                raise CombinatorialDesignError("Mapping exceeds node cap.", code="PAYLOAD_TOO_LARGE")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CombinatorialDesignError(
                        f"Mapping keys must be strings, got {type(k).__name__}.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise CombinatorialDesignError("Mapping key exceeds MAX_STRING_LEN.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        raise CombinatorialDesignError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="INVALID_INPUT_TYPE",
        )


def _assert_strict_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise CombinatorialDesignError(
            f"Parameter '{name}' must be an integer (not bool/float/str), got {type(val).__name__}.",
            code="INVALID_INTEGER",
        )
    ival = int(val)
    if lo is not None and ival < lo:
        raise CombinatorialDesignError(
            f"Parameter '{name}' must be >= {lo}, got {ival}.",
            code="OUT_OF_RANGE",
        )
    if hi is not None and ival > hi:
        raise CombinatorialDesignError(
            f"Parameter '{name}' must be <= {hi} (fail-closed resource cap), got {ival}.",
            code="RESOURCE_CAP_EXCEEDED",
        )
    return ival


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise CombinatorialDesignError(
            f"Parameter '{name}' must be a boolean, got {type(val).__name__}.",
            code="INVALID_BOOLEAN",
        )
    return bool(val)


def _assert_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise CombinatorialDesignError(
            f"Unexpected parameter(s) for '{context}': {extra}. Allowed: {sorted(allowed)}.",
            code="UNKNOWN_KEYS",
        )


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise CombinatorialDesignError("out_path must be a non-empty string.", code="INVALID_PATH")
    if "\x00" in raw:
        raise CombinatorialDesignError("NUL byte rejected in out_path.", code="PATH_TRAVERSAL")
    p = Path(raw)
    if ".." in p.parts:
        raise CombinatorialDesignError("Path traversal ('..') rejected in out_path.", code="PATH_TRAVERSAL")
    resolved = (p if p.is_absolute() else (LAB_ROOT / p)).resolve()
    lab_resolved = LAB_ROOT.resolve()
    if resolved != lab_resolved and lab_resolved not in resolved.parents:
        raise CombinatorialDesignError(
            f"out_path must stay inside lab root ({lab_resolved}), got {resolved}.",
            code="PATH_TRAVERSAL",
        )
    return resolved


def _error_response(message: str, *, action: str | None = None, code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    return {
        "ok": False,
        "action": action,
        "error": message,
        "error_code": code,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 3. Exact Number Theory & Finite Field GF(q) Engine (q = p^m)
# ---------------------------------------------------------------------------


def is_prime_exact(n: int) -> bool:
    """Deterministic primality test (exact for all integers n <= 10^12 and beyond)."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small_primes:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def prime_factorization(n: int) -> dict[int, int]:
    """Exact prime factorization for positive integer n."""
    if n < 1:
        raise CombinatorialDesignError(f"Expected positive integer for factorization, got {n}.")
    factors: dict[int, int] = {}
    rem = n
    d = 2
    while d * d <= rem:
        while rem % d == 0:
            factors[d] = factors.get(d, 0) + 1
            rem //= d
        d = 3 if d == 2 else d + 2
    if rem > 1:
        factors[rem] = factors.get(rem, 0) + 1
    return factors


def prime_power_decomposition(q: int) -> tuple[int, int] | None:
    """Return (p, m) if q == p^m with p prime and m >= 1, else None."""
    if q < 2:
        return None
    fac = prime_factorization(q)
    if len(fac) != 1:
        return None
    p, m = next(iter(fac.items()))
    return (p, m)


def legendre_symbol(a: int, p: int) -> int:
    """Exact Legendre symbol (a / p) in {-1, 0, +1} for odd prime p."""
    if p <= 2 or not is_prime_exact(p):
        raise CombinatorialDesignError(f"Legendre symbol requires odd prime p, got {p}.")
    a_mod = a % p
    if a_mod == 0:
        return 0
    val = pow(a_mod, (p - 1) // 2, p)
    return 1 if val == 1 else -1


def _squarefree_signed(n: int) -> int:
    if n == 0:
        return 0
    sign = -1 if n < 0 else 1
    fac = prime_factorization(abs(n))
    out = 1
    for p, exp in fac.items():
        if exp % 2 == 1:
            out *= p
    return sign * out


def hilbert_symbol(a: int, b: int, p: int) -> int:
    """Exact Hilbert symbol (a, b)_p in {-1, +1} for nonzero ints a, b and prime p."""
    if a == 0 or b == 0:
        raise CombinatorialDesignError("Hilbert symbol requires nonzero integers.")
    alpha = 0
    u = a
    while u % p == 0:
        u //= p
        alpha += 1
    beta = 0
    v = b
    while v % p == 0:
        v //= p
        beta += 1
    if p == 2:
        exp = (
            ((u - 1) // 2) * ((v - 1) // 2)
            + alpha * ((v * v - 1) // 8)
            + beta * ((u * u - 1) // 8)
        )
        return -1 if (exp % 2 != 0) else 1
    # Odd prime p
    sign = -1 if (alpha % 2 == 1 and beta % 2 == 1 and ((p - 1) // 2) % 2 == 1) else 1
    if beta % 2 == 1:
        sign *= legendre_symbol(u, p)
    if alpha % 2 == 1:
        sign *= legendre_symbol(v, p)
    return sign


def bruck_ryser_chowla_check(v: int, k: int, lam: int) -> dict[str, Any]:
    """Exact Bruck-Ryser-Chowla / Schutzenberger check for symmetric BIBD(v, k, lam)."""
    n = k - lam
    if v % 2 == 0:
        root = math.isqrt(n)
        is_sq = root * root == n
        return {
            "applicable": True,
            "parity": "even_v",
            "order_n": n,
            "passes": is_sq,
            "reason": (
                f"v={v} is even and k-lambda={n}={root}^2 is a perfect square (Schutzenberger satisfied)."
                if is_sq
                else f"v={v} is even but k-lambda={n} is NOT a perfect square (violates Schutzenberger/BRC theorem)."
            ),
            "failing_prime": None,
            "failing_primes": [],
        }
    # Odd v: z^2 = n * x^2 + (-1)^((v-1)/2) * lam * y^2 has a nontrivial integer solution
    # iff Hilbert symbol (a, b)_p == +1 for all primes p dividing 2*a*b (and at infinity, where a > 0 => +1).
    sign_b = -1 if (((v - 1) // 2) % 2 == 1) else 1
    a = _squarefree_signed(n)
    b = _squarefree_signed(sign_b * lam)
    primes_to_check = {2}
    primes_to_check.update(prime_factorization(abs(a)).keys())
    primes_to_check.update(prime_factorization(abs(b)).keys())
    symbols: dict[str, int] = {}
    failing_primes: list[int] = []
    for p in sorted(primes_to_check):
        hs = hilbert_symbol(a, b, p)
        symbols[str(p)] = hs
        if hs == -1:
            failing_primes.append(p)
    failing_prime: int | None = failing_primes[0] if failing_primes else None
    # Sanity-check Hilbert reciprocity: product over all places (infinity is +1 since a > 0) == +1
    prod_hs = 1
    for hs in symbols.values():
        prod_hs *= hs
    passes = len(failing_primes) == 0
    return {
        "applicable": True,
        "parity": "odd_v",
        "order_n": n,
        "squarefree_a": a,
        "squarefree_b": b,
        "hilbert_symbols": symbols,
        "hilbert_reciprocity_product": prod_hs,
        "passes": passes,
        "failing_prime": failing_prime,
        "failing_primes": failing_primes,
        "reason": (
            f"v={v} is odd and all Hilbert symbols ({a}, {b})_p == +1 (BRC satisfied)."
            if passes
            else f"v={v} is odd and Hilbert symbols ({a}, {b})_p == -1 at primes {failing_primes} (violates Bruck-Ryser-Chowla theorem)."
        ),
    }


# --- Polynomial arithmetic over F_p for constructing GF(p^m) ---


def _poly_trim(a: list[int], p: int) -> list[int]:
    out = [c % p for c in a]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out if out else [0]


def _poly_deg(a: list[int]) -> int:
    if len(a) == 1 and a[0] == 0:
        return -1
    return len(a) - 1


def _poly_add(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    res = [((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return _poly_trim(res, p)


def _poly_sub(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    res = [((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return _poly_trim(res, p)


def _poly_mul(a: list[int], b: list[int], p: int) -> list[int]:
    if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
        return [0]
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                if cb:
                    res[i + j] = (res[i + j] + ca * cb) % p
    return _poly_trim(res, p)


def _poly_divmod(a: list[int], b: list[int], p: int) -> tuple[list[int], list[int]]:
    a = _poly_trim(a, p)
    b = _poly_trim(b, p)
    db = _poly_deg(b)
    if db < 0:
        raise ZeroDivisionError("Polynomial division by zero.")
    da = _poly_deg(a)
    if da < db:
        return [0], a
    inv_lead = pow(b[-1], p - 2, p)
    rem = list(a)
    quot = [0] * (da - db + 1)
    for shift in range(da - db, -1, -1):
        coef = rem[shift + db] % p
        if coef != 0:
            factor = (coef * inv_lead) % p
            quot[shift] = factor
            for j in range(db + 1):
                rem[shift + j] = (rem[shift + j] - factor * b[j]) % p
    return _poly_trim(quot, p), _poly_trim(rem, p)


def _poly_gcd(a: list[int], b: list[int], p: int) -> list[int]:
    a = _poly_trim(a, p)
    b = _poly_trim(b, p)
    while _poly_deg(b) >= 0:
        _, r = _poly_divmod(a, b, p)
        a, b = b, r
    if _poly_deg(a) >= 0:
        inv_lead = pow(a[-1], p - 2, p)
        a = [(c * inv_lead) % p for c in a]
    return a


def _poly_pow_mod(base: list[int], exp: int, mod_poly: list[int], p: int) -> list[int]:
    result = [1]
    cur = _poly_divmod(base, mod_poly, p)[1]
    e = exp
    while e > 0:
        if e & 1:
            result = _poly_divmod(_poly_mul(result, cur, p), mod_poly, p)[1]
        cur = _poly_divmod(_poly_mul(cur, cur, p), mod_poly, p)[1]
        e >>= 1
    return result


def is_irreducible_over_fp(poly: list[int], p: int) -> bool:
    """Rabin irreducibility test for monic polynomial over F_p."""
    poly = _poly_trim(poly, p)
    m = _poly_deg(poly)
    if m <= 0:
        return False
    if m == 1:
        return True
    if poly[0] == 0:
        return False
    x_poly = [0, 1]
    # Check x^(p^m) == x (mod poly)
    xp = x_poly
    for d in range(1, m + 1):
        xp = _poly_pow_mod(xp, p, poly, p)
        if d <= m // 2:
            g = _poly_gcd(_poly_sub(xp, x_poly, p), poly, p)
            if _poly_deg(g) > 0:
                return False
    return _poly_trim(_poly_sub(xp, x_poly, p), p) == [0]


def find_irreducible_poly(p: int, m: int) -> list[int]:
    """Deterministically find a canonical monic irreducible polynomial of degree m over F_p."""
    if m == 1:
        return [0, 1]
    # Preferred canonical Conway/primitive polynomials (dynamically verified!)
    preferred: dict[tuple[int, int], list[int]] = {
        (2, 2): [1, 1, 1],           # x^2 + x + 1
        (2, 3): [1, 1, 0, 1],        # x^3 + x + 1
        (2, 4): [1, 1, 0, 0, 1],     # x^4 + x + 1
        (2, 5): [1, 0, 1, 0, 0, 1],  # x^5 + x^2 + 1
        (3, 2): [2, 1, 1],           # x^2 + x + 2
        (3, 3): [1, 2, 0, 1],        # x^3 + 2x + 1
        (5, 2): [2, 1, 1],           # x^2 + x + 2
    }
    cand = preferred.get((p, m))
    if cand is not None and is_irreducible_over_fp(cand, p):
        return list(cand)
    # Deterministic lexicographic search over monic degree-m polynomials with nonzero constant term
    total = p ** m
    for idx in range(1, total):
        if idx % p == 0:
            continue
        coeffs = []
        tmp = idx
        for _ in range(m):
            coeffs.append(tmp % p)
            tmp //= p
        coeffs.append(1)
        if is_irreducible_over_fp(coeffs, p):
            return coeffs
    raise CombinatorialDesignError(f"Failed to construct irreducible polynomial for GF({p}^{m}).")


class FiniteFieldGF:
    """Exact finite field GF(q) with q = p^m, element indices 0..q-1 (0=zero, 1=one)."""

    def __init__(self, q: int) -> None:
        decomp = prime_power_decomposition(q)
        if decomp is None:
            raise CombinatorialDesignError(
                f"Order q={q} is NOT a prime power (cannot construct finite field GF({q})).",
                code="NON_PRIME_POWER_ORDER",
            )
        self.q = q
        self.p, self.m = decomp
        self.mod_poly = find_irreducible_poly(self.p, self.m)
        self.add_table: list[list[int]] = [[0] * q for _ in range(q)]
        self.sub_table: list[list[int]] = [[0] * q for _ in range(q)]
        self.mul_table: list[list[int]] = [[0] * q for _ in range(q)]
        self.inv_table: list[int] = [0] * q

        if self.m == 1:
            p = self.p
            for a in range(p):
                for b in range(p):
                    self.add_table[a][b] = (a + b) % p
                    self.sub_table[a][b] = (a - b) % p
                    self.mul_table[a][b] = (a * b) % p
                if a > 0:
                    self.inv_table[a] = pow(a, p - 2, p)
        else:
            polys = [self._int_to_poly(a) for a in range(q)]
            for a in range(q):
                pa = polys[a]
                for b in range(q):
                    pb = polys[b]
                    self.add_table[a][b] = self._poly_to_int(_poly_add(pa, pb, self.p))
                    self.sub_table[a][b] = self._poly_to_int(_poly_sub(pa, pb, self.p))
                    prod_rem = _poly_divmod(_poly_mul(pa, pb, self.p), self.mod_poly, self.p)[1]
                    self.mul_table[a][b] = self._poly_to_int(prod_rem)
            for a in range(1, q):
                inv_a = None
                for b in range(1, q):
                    if self.mul_table[a][b] == 1:
                        inv_a = b
                        break
                if inv_a is None:
                    raise CombinatorialDesignError(f"Multiplicative inverse missing in GF({q}) for {a}.")
                self.inv_table[a] = inv_a

    def _int_to_poly(self, a: int) -> list[int]:
        coeffs: list[int] = []
        tmp = a
        for _ in range(self.m):
            coeffs.append(tmp % self.p)
            tmp //= self.p
        return _poly_trim(coeffs, self.p)

    def _poly_to_int(self, poly: list[int]) -> int:
        val = 0
        mult = 1
        for c in poly:
            val += (c % self.p) * mult
            mult *= self.p
        return val

    def add(self, a: int, b: int) -> int:
        return self.add_table[a][b]

    def sub(self, a: int, b: int) -> int:
        return self.sub_table[a][b]

    def mul(self, a: int, b: int) -> int:
        return self.mul_table[a][b]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Division by zero in GF(q).")
        return self.inv_table[a]

    def neg(self, a: int) -> int:
        return self.sub_table[0][a]

    def verify_field_axioms(self) -> dict[str, Any]:
        """Exhaustively verify GF(q) additive/multiplicative group and distributive axioms."""
        q = self.q
        add_id = all(self.add_table[a][0] == a and self.add_table[0][a] == a for a in range(q))
        mul_id = all(self.mul_table[a][1] == a and self.mul_table[1][a] == a for a in range(q))
        add_comm = all(self.add_table[a][b] == self.add_table[b][a] for a in range(q) for b in range(q))
        mul_comm = all(self.mul_table[a][b] == self.mul_table[b][a] for a in range(q) for b in range(q))
        inverses_ok = all(self.mul_table[a][self.inv_table[a]] == 1 for a in range(1, q))
        add_inv_ok = all(self.add_table[a][self.sub_table[0][a]] == 0 for a in range(q))
        # Distributive law: check exhaustively for q <= 25 (25^3 = 15,625 ops, < 1ms)
        distrib = True
        for a in range(q):
            for b in range(q):
                ab_add = self.add_table[a][b]
                for c in range(q):
                    if self.mul_table[c][ab_add] != self.add_table[self.mul_table[c][a]][self.mul_table[c][b]]:
                        distrib = False
                        break
                if not distrib:
                    break
            if not distrib:
                break
        poly_irred = True if self.m == 1 else is_irreducible_over_fp(self.mod_poly, self.p)
        all_ok = all([add_id, mul_id, add_comm, mul_comm, inverses_ok, add_inv_ok, distrib, poly_irred])
        return {
            "q": q,
            "characteristic_p": self.p,
            "extension_degree_m": self.m,
            "irreducible_polynomial_coeffs_asc": list(self.mod_poly),
            "polynomial_irreducible": poly_irred,
            "additive_identity_ok": add_id,
            "multiplicative_identity_ok": mul_id,
            "commutativity_ok": add_comm and mul_comm,
            "additive_inverses_ok": add_inv_ok,
            "multiplicative_inverses_ok": inverses_ok,
            "distributivity_ok": distrib,
            "all_axioms_verified": all_ok,
        }


# ---------------------------------------------------------------------------
# 4. Subsystem 1: BIBD(v, k, lambda) Feasibility & Exact STS(v) (Bose/Skolem)
# ---------------------------------------------------------------------------


def check_bibd_feasibility(v: int, k: int, lam: int) -> dict[str, Any]:
    """Exact parameter feasibility, Fisher's inequality, and BRC check for BIBD(v, k, lam)."""
    v = _assert_strict_int(v, "v", lo=2, hi=MAX_BIBD_FEASIBILITY_V)
    k = _assert_strict_int(k, "k", lo=2, hi=v)
    lam = _assert_strict_int(lam, "lambda", lo=1, hi=10_000_000)

    is_trivial_complete = (k == v)
    r_num = lam * (v - 1)
    r_den = k - 1
    r_integral = (r_num % r_den == 0)
    r_val = r_num // r_den if r_integral else None

    b_integral = False
    b_val: int | None = None
    if r_integral and r_val is not None:
        b_num = v * r_val
        b_integral = (b_num % k == 0)
        b_val = b_num // k if b_integral else None

    fisher_applicable = (k < v)
    fisher_holds = (not fisher_applicable) or (b_val is not None and b_val >= v)

    is_symmetric = bool(r_integral and b_integral and b_val == v and r_val == k and k < v)
    brc_result: dict[str, Any]
    if is_symmetric:
        brc_result = bruck_ryser_chowla_check(v, k, lam)
    else:
        brc_result = {"applicable": False, "passes": True, "reason": "Design is not a non-trivial symmetric BIBD."}

    reasons: list[str] = []
    if not r_integral:
        reasons.append(f"r = lambda*(v-1)/(k-1) = {r_num}/{r_den} is not an integer.")
    if r_integral and not b_integral:
        reasons.append(f"b = v*r/k = {v}*{r_val}/{k} is not an integer.")
    if r_integral and b_integral and not fisher_holds:
        reasons.append(f"Fisher's inequality violated: b={b_val} < v={v} for incomplete design k={k} < v={v}.")
    if is_symmetric and not brc_result["passes"]:
        reasons.append(brc_result["reason"])

    feasible = bool(r_integral and b_integral and fisher_holds and brc_result["passes"])
    sts_admissible = bool(k == 3 and lam == 1 and v >= 3 and (v % 6 in (1, 3)))
    sts_construction: str | None = None
    if sts_admissible:
        sts_construction = "bose" if (v % 6 == 3) else "skolem"

    return {
        "v": v,
        "k": k,
        "lambda": lam,
        "r": r_val,
        "b": b_val,
        "r_equation_exact": r_integral,
        "b_equation_exact": b_integral,
        "is_trivial_complete": is_trivial_complete,
        "is_symmetric": is_symmetric,
        "fisher_inequality_applicable": fisher_applicable,
        "fisher_inequality_holds": fisher_holds,
        "bruck_ryser_chowla": brc_result,
        "necessary_conditions_satisfied": feasible,
        "is_sts_admissible": sts_admissible,
        "sts_construction_method": sts_construction,
        "infeasibility_reasons": reasons,
    }


def construct_sts_bose(v: int) -> tuple[list[list[int]], dict[str, Any]]:
    """Exact Bose construction for Steiner Triple System STS(v) with v = 6t + 3 (t >= 0)."""
    v = _assert_strict_int(v, "v", lo=3, hi=MAX_STS_CONSTRUCT_V)
    if v % 6 != 3:
        raise CombinatorialDesignError(
            f"Bose construction requires v == 3 (mod 6) (v = 6t + 3), got v={v}.",
            code="INFEASIBLE_STS_ORDER",
        )
    t = (v - 3) // 6
    m = 2 * t + 1  # odd order of symmetric idempotent quasigroup (Z_m, o)
    half_inv = t + 1  # 2 * (t + 1) == 1 (mod m)

    def pt(x: int, layer: int) -> int:
        return layer * m + x

    blocks: list[list[int]] = []
    # Type 1: m vertical blocks {(x, 0), (x, 1), (x, 2)}
    for x in range(m):
        blocks.append(sorted([pt(x, 0), pt(x, 1), pt(x, 2)]))

    # Type 2: 3 * C(m, 2) blocks {(x, i), (y, i), (x o y, (i+1) mod 3)}
    for x in range(m):
        for y in range(x + 1, m):
            z = ((x + y) * half_inv) % m
            for layer in range(3):
                blocks.append(sorted([pt(x, layer), pt(y, layer), pt(z, (layer + 1) % 3)]))

    blocks.sort()
    meta = {
        "construction": "bose",
        "v": v,
        "t": t,
        "quasigroup_order_m": m,
        "type1_blocks": m,
        "type2_blocks": 3 * m * (m - 1) // 2,
        "total_blocks": len(blocks),
    }
    return blocks, meta


def construct_sts_skolem(v: int) -> tuple[list[list[int]], dict[str, Any]]:
    """Exact Skolem construction for Steiner Triple System STS(v) with v = 6t + 1 (t >= 1)."""
    v = _assert_strict_int(v, "v", lo=7, hi=MAX_STS_CONSTRUCT_V)
    if v % 6 != 1:
        raise CombinatorialDesignError(
            f"Skolem construction requires v == 1 (mod 6) (v = 6t + 1, t >= 1), got v={v}.",
            code="INFEASIBLE_STS_ORDER",
        )
    t = (v - 1) // 6
    m = 2 * t  # even order of half-idempotent commutative quasigroup (Z_{2t}, o)
    inf_pt = 3 * m  # vertex index 6t

    def pt(x: int, layer: int) -> int:
        return layer * m + x

    def qop(x: int, y: int) -> int:
        s = (x + y) % m
        if s % 2 == 0:
            return s // 2
        return t + (s - 1) // 2

    blocks: list[list[int]] = []
    # Type 1: t vertical blocks {(x, 0), (x, 1), (x, 2)} for 0 <= x < t
    for x in range(t):
        blocks.append(sorted([pt(x, 0), pt(x, 1), pt(x, 2)]))

    # Type 2: 3t infinity blocks {inf, (t + x, i), (x, (i+1) mod 3)} for 0 <= x < t
    for x in range(t):
        for layer in range(3):
            blocks.append(sorted([inf_pt, pt(t + x, layer), pt(x, (layer + 1) % 3)]))

    # Type 3: 3 * C(2t, 2) blocks {(x, i), (y, i), (x o y, (i+1) mod 3)} for 0 <= x < y < 2t
    for x in range(m):
        for y in range(x + 1, m):
            z = qop(x, y)
            for layer in range(3):
                blocks.append(sorted([pt(x, layer), pt(y, layer), pt(z, (layer + 1) % 3)]))

    blocks.sort()
    meta = {
        "construction": "skolem",
        "v": v,
        "t": t,
        "quasigroup_order_2t": m,
        "infinity_vertex": inf_pt,
        "type1_blocks": t,
        "type2_blocks": 3 * t,
        "type3_blocks": 3 * m * (m - 1) // 2,
        "total_blocks": len(blocks),
    }
    return blocks, meta


def construct_sts(v: int) -> tuple[list[list[int]], dict[str, Any]]:
    """Construct exact STS(v) via Bose (v == 3 mod 6) or Skolem (v == 1 mod 6)."""
    v = _assert_strict_int(v, "v", lo=3, hi=MAX_STS_CONSTRUCT_V)
    if v % 6 == 3:
        return construct_sts_bose(v)
    if v % 6 == 1:
        return construct_sts_skolem(v)
    raise CombinatorialDesignError(
        f"STS(v) exists if and only if v == 1 or 3 (mod 6); v={v} has v mod 6 == {v % 6}.",
        code="INFEASIBLE_STS_ORDER",
    )


def verify_bibd_incidence(
    v: int,
    k: int,
    lam: int,
    blocks: Sequence[Sequence[int]],
    *,
    expected_incidence: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Independent incidence-matrix verifier for BIBD(v, k, lambda)."""
    v = _assert_strict_int(v, "v", lo=2, hi=MAX_BIBD_VERIFY_V)
    k = _assert_strict_int(k, "k", lo=2, hi=v)
    lam = _assert_strict_int(lam, "lambda", lo=1, hi=10_000_000)

    if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
        return {"valid": False, "error": "blocks must be a sequence of integer sequences."}
    if len(blocks) > MAX_BIBD_VERIFY_BLOCKS:
        return {"valid": False, "error": f"Block count {len(blocks)} exceeds cap {MAX_BIBD_VERIFY_BLOCKS}."}

    feas = check_bibd_feasibility(v, k, lam)
    if not feas["necessary_conditions_satisfied"]:
        return {
            "valid": False,
            "error": "Parameters fail BIBD necessary conditions.",
            "feasibility": feas,
        }

    b_expected = int(feas["b"])
    r_expected = int(feas["r"])
    b_actual = len(blocks)
    if b_actual != b_expected:
        return {
            "valid": False,
            "error": f"Expected b={b_expected} blocks, got {b_actual}.",
            "b_expected": b_expected,
            "b_actual": b_actual,
        }

    N = np.zeros((v, b_actual), dtype=np.int64)
    pair_counts: dict[tuple[int, int], int] = {}
    for bi, blk in enumerate(blocks):
        if not isinstance(blk, Sequence) or isinstance(blk, (str, bytes)):
            return {"valid": False, "error": f"Block {bi} is not a sequence."}
        if len(blk) != k:
            return {"valid": False, "error": f"Block {bi} has size {len(blk)}, expected k={k}."}
        seen_in_blk: set[int] = set()
        pts: list[int] = []
        for elem in blk:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
                return {"valid": False, "error": f"Non-integer element in block {bi}."}
            e_int = int(elem)
            if e_int < 0 or e_int >= v:
                return {"valid": False, "error": f"Point {e_int} out of range [0, {v-1}] in block {bi}."}
            if e_int in seen_in_blk:
                return {"valid": False, "error": f"Duplicate point {e_int} inside block {bi}."}
            seen_in_blk.add(e_int)
            pts.append(e_int)
            N[e_int, bi] = 1
        pts.sort()
        for i in range(k):
            for j in range(i + 1, k):
                pair = (pts[i], pts[j])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    # Check optional supplied incidence matrix parity
    supplied_incidence_matches = True
    if expected_incidence is not None:
        try:
            if len(expected_incidence) != v:
                supplied_incidence_matches = False
            else:
                for row_i, row in enumerate(expected_incidence):
                    if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != b_actual:
                        supplied_incidence_matches = False
                        break
                    for col_j, val in enumerate(row):
                        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                            supplied_incidence_matches = False
                            break
                        if int(val) != int(N[row_i, col_j]):
                            supplied_incidence_matches = False
                            break
                    if not supplied_incidence_matches:
                        break
        except Exception:
            supplied_incidence_matches = False

    # Independent matrix equation check: N @ N^T == (r - lam) I_v + lam J_v
    NNt = N @ N.T
    target = (r_expected - lam) * np.eye(v, dtype=np.int64) + lam * np.ones((v, v), dtype=np.int64)
    incidence_eq_exact = bool(np.array_equal(NNt, target))
    max_incidence_residual = int(np.max(np.abs(NNt - target)))

    row_sums = N.sum(axis=1)
    col_sums = N.sum(axis=0)
    replication_uniform = bool(np.all(row_sums == r_expected))
    block_size_uniform = bool(np.all(col_sums == k))

    # Independent exhaustive pair count verification over ALL C(v, 2) pairs
    total_pairs = v * (v - 1) // 2
    bad_pairs = 0
    for x in range(v):
        for y in range(x + 1, v):
            if pair_counts.get((x, y), 0) != lam:
                bad_pairs += 1
    every_pair_exact_lambda = (bad_pairs == 0 and len(pair_counts) == total_pairs)

    fisher_holds = (k == v) or (b_actual >= v)
    dual_symmetric_eq: bool | None = None
    if b_actual == v and k < v:
        NtN = N.T @ N
        dual_symmetric_eq = bool(np.array_equal(NtN, target))

    all_ok = bool(
        incidence_eq_exact
        and replication_uniform
        and block_size_uniform
        and every_pair_exact_lambda
        and fisher_holds
        and supplied_incidence_matches
        and (dual_symmetric_eq is not False)
    )
    return {
        "valid": all_ok,
        "v": v,
        "k": k,
        "lambda": lam,
        "r": r_expected,
        "b": b_actual,
        "incidence_equation_NNt_exact": incidence_eq_exact,
        "max_incidence_residual": max_incidence_residual,
        "replication_uniform_r": replication_uniform,
        "block_size_uniform_k": block_size_uniform,
        "total_unordered_pairs": total_pairs,
        "pairs_violating_lambda": bad_pairs,
        "every_pair_exact_lambda": every_pair_exact_lambda,
        "fisher_inequality_holds": fisher_holds,
        "dual_symmetric_NtN_exact": dual_symmetric_eq,
        "supplied_incidence_matches": supplied_incidence_matches,
        "incidence_matrix_shape": [v, b_actual],
    }


def bibd_feasibility_and_sts_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"v", "k", "lambda", "lambda_param", "construct", "method", "blocks", "include_incidence_matrix"}),
        "bibd_feasibility_and_sts",
    )
    if "v" not in params:
        raise CombinatorialDesignError("Missing required integer parameter 'v'.", code="MISSING_PARAM")
    v = _assert_strict_int(params["v"], "v", lo=2, hi=MAX_BIBD_FEASIBILITY_V)
    k = _assert_strict_int(params.get("k", 3), "k", lo=2, hi=v)
    if "lambda" in params and "lambda_param" in params:
        raise CombinatorialDesignError("Provide only one of 'lambda' or 'lambda_param'.", code="AMBIGUOUS_PARAM")
    raw_lam = params.get("lambda", params.get("lambda_param", 1))
    lam = _assert_strict_int(raw_lam, "lambda", lo=1, hi=10_000_000)

    construct = _assert_strict_bool(params.get("construct", True), "construct")
    include_inc = _assert_strict_bool(params.get("include_incidence_matrix", False), "include_incidence_matrix")
    method = params.get("method", "auto")
    if not isinstance(method, str) or method not in ("auto", "bose", "skolem", "complete", "hadamard_2design"):
        raise CombinatorialDesignError(
            f"Invalid method {method!r}; expected one of auto/bose/skolem/complete/hadamard_2design.",
            code="INVALID_METHOD",
        )

    feas = check_bibd_feasibility(v, k, lam)
    user_blocks = params.get("blocks")

    blocks: list[list[int]] | None = None
    construction_meta: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    witness: dict[str, Any] | None = None

    if user_blocks is not None:
        if not isinstance(user_blocks, list):
            raise CombinatorialDesignError("Parameter 'blocks' must be a list of integer lists.", code="INVALID_BLOCKS")
        if v > MAX_BIBD_VERIFY_V:
            raise CombinatorialDesignError(f"v={v} exceeds verification cap {MAX_BIBD_VERIFY_V}.", code="RESOURCE_CAP_EXCEEDED")
        verification = verify_bibd_incidence(v, k, lam, user_blocks)
        if not verification["valid"]:
            return {
                "ok": False,
                "action": "bibd_feasibility_and_sts",
                "error": verification.get("error", "Supplied block design failed BIBD incidence verification."),
                "error_code": "INVALID_BIBD_BLOCKS",
                "feasibility": feas,
                "verification": verification,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }
        blocks = [sorted(int(x) for x in blk) for blk in user_blocks]
        construction_meta = {"construction": "user_supplied", "v": v, "k": k, "lambda": lam, "total_blocks": len(blocks)}
    elif construct:
        if not feas["necessary_conditions_satisfied"]:
            return {
                "ok": False,
                "action": "bibd_feasibility_and_sts",
                "error": "; ".join(feas["infeasibility_reasons"]) or "Infeasible BIBD parameters.",
                "error_code": "INFEASIBLE_BIBD_PARAMETERS",
                "feasibility": feas,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }
        if method == "bose":
            if k != 3 or lam != 1:
                raise CombinatorialDesignError("Bose construction is exclusively for STS(v) with k=3, lambda=1.", code="INCOMPATIBLE_METHOD")
            blocks, construction_meta = construct_sts_bose(v)
        elif method == "skolem":
            if k != 3 or lam != 1:
                raise CombinatorialDesignError("Skolem construction is exclusively for STS(v) with k=3, lambda=1.", code="INCOMPATIBLE_METHOD")
            blocks, construction_meta = construct_sts_skolem(v)
        elif method == "complete":
            if k != v:
                raise CombinatorialDesignError("method='complete' requires k == v.", code="INCOMPATIBLE_METHOD")
            blocks = [list(range(v)) for _ in range(lam)]
            construction_meta = {"construction": "complete_trivial", "v": v, "k": k, "lambda": lam, "total_blocks": len(blocks)}
        elif method == "hadamard_2design":
            t_param = lam + 1
            if not (v == 4 * t_param - 1 and k == 2 * t_param - 1 and 4 * t_param <= MAX_HADAMARD_N):
                raise CombinatorialDesignError(
                    f"Hadamard 2-design requires (v, k, lambda) = (4t-1, 2t-1, t-1) with 4t <= {MAX_HADAMARD_N}.",
                    code="INCOMPATIBLE_METHOD",
                )
            H, h_meta = construct_hadamard_matrix(4 * t_param, method="auto", normalize=True)
            blocks = hadamard_to_symmetric_bibd_blocks(H)
            construction_meta = {"construction": "hadamard_2design", "hadamard_order": 4 * t_param, "hadamard_method": h_meta["method"], "total_blocks": len(blocks)}
        else:
            # method == "auto"
            if k == 3 and lam == 1:
                blocks, construction_meta = construct_sts(v)
            elif k == v:
                blocks = [list(range(v)) for _ in range(lam)]
                construction_meta = {"construction": "complete_trivial", "v": v, "k": k, "lambda": lam, "total_blocks": len(blocks)}
            elif lam == 1 and k >= 3:
                q_proj = k - 1
                if v == q_proj * q_proj + q_proj + 1 and prime_power_decomposition(q_proj) is not None and q_proj <= MAX_PLANE_Q:
                    pg = construct_projective_plane(q_proj)
                    blocks = pg["lines"]
                    construction_meta = {"construction": f"PG(2,{q_proj})", "q": q_proj, "total_blocks": len(blocks)}
                elif v == k * k and prime_power_decomposition(k) is not None and k <= MAX_PLANE_Q:
                    ag = construct_affine_plane(k)
                    blocks = ag["lines"]
                    construction_meta = {"construction": f"AG(2,{k})", "q": k, "total_blocks": len(blocks)}
            if blocks is None:
                t_param = lam + 1
                if v == 4 * t_param - 1 and k == 2 * t_param - 1 and 4 * t_param <= MAX_HADAMARD_N:
                    H, h_meta = construct_hadamard_matrix(4 * t_param, method="auto", normalize=True)
                    blocks = hadamard_to_symmetric_bibd_blocks(H)
                    construction_meta = {"construction": "hadamard_2design", "hadamard_order": 4 * t_param, "hadamard_method": h_meta["method"], "total_blocks": len(blocks)}
            if blocks is None:
                raise CombinatorialDesignError(
                    f"Parameters BIBD({v}, {k}, {lam}) satisfy necessary conditions, but no direct constructive family (STS/PG/AG/Hadamard-2) applies; pass construct=False for feasibility-only or supply blocks to verify.",
                    code="NO_DIRECT_CONSTRUCTION",
                )

        verification = verify_bibd_incidence(v, k, lam, blocks)
        if not verification["valid"]:
            raise CombinatorialDesignError("Internal BIBD construction failed incidence verification.", code="INTERNAL_VERIFY_FAIL")

    if blocks is not None and verification is not None:
        witness_body: dict[str, Any] = {
            "witness_type": "bibd_sts",
            "v": v,
            "k": k,
            "lambda": lam,
            "r": int(feas["r"]),
            "b": len(blocks),
            "construction": construction_meta,
            "blocks": blocks,
        }
        if include_inc:
            N_mat = np.zeros((v, len(blocks)), dtype=np.int64)
            for bi, blk in enumerate(blocks):
                for pt_i in blk:
                    N_mat[pt_i, bi] = 1
            witness_body["incidence_matrix"] = N_mat.tolist()
        witness = _seal_witness(witness_body)

    return {
        "ok": True,
        "action": "bibd_feasibility_and_sts",
        "feasibility": feas,
        "constructed": blocks is not None,
        "construction_meta": construction_meta,
        "blocks": blocks,
        "verification": verification,
        "witness": witness,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Subsystem 2: Finite Projective/Affine Planes & Complete Sets of MOLS
# ---------------------------------------------------------------------------


def construct_projective_plane(q: int) -> dict[str, Any]:
    """Construct PG(2, q) over GF(q) with exact primal & dual incidence certificates."""
    q = _assert_strict_int(q, "q", lo=2, hi=MAX_PLANE_Q)
    gf = FiniteFieldGF(q)
    # Canonical projective points [x:y:z] with first nonzero coordinate equal to 1
    points: list[list[int]] = []
    for y in range(q):
        for z in range(q):
            points.append([1, y, z])
    for z in range(q):
        points.append([0, 1, z])
    points.append([0, 0, 1])

    v = len(points)  # q^2 + q + 1
    # Canonical line equations [a:b:c] (same canonical indexing)
    line_coeffs = list(points)
    lines: list[list[int]] = []
    N = np.zeros((v, v), dtype=np.int64)

    for li, (a, b, c) in enumerate(line_coeffs):
        line_pts: list[int] = []
        for pi, (x, y, z) in enumerate(points):
            s = gf.add(gf.add(gf.mul(a, x), gf.mul(b, y)), gf.mul(c, z))
            if s == 0:
                line_pts.append(pi)
                N[pi, li] = 1
        lines.append(line_pts)

    NNt = N @ N.T
    NtN = N.T @ N
    target = q * np.eye(v, dtype=np.int64) + np.ones((v, v), dtype=np.int64)
    primal_exact = bool(np.array_equal(NNt, target))
    dual_exact = bool(np.array_equal(NtN, target))
    all_line_sizes = all(len(ln) == q + 1 for ln in lines)

    return {
        "q": q,
        "num_points": v,
        "num_lines": v,
        "points_per_line": q + 1,
        "lines_per_point": q + 1,
        "points": points,
        "lines": lines,
        "verification": {
            "valid": bool(primal_exact and dual_exact and all_line_sizes),
            "primal_NNt_eq_qI_plus_J": primal_exact,
            "dual_NtN_eq_qI_plus_J": dual_exact,
            "all_lines_size_q_plus_1": all_line_sizes,
            "unique_line_through_every_pair": primal_exact,
            "unique_intersection_every_two_lines": dual_exact,
        },
    }


def construct_affine_plane(q: int) -> dict[str, Any]:
    """Construct AG(2, q) over GF(q) with exact incidence & parallel-class certificates."""
    q = _assert_strict_int(q, "q", lo=2, hi=MAX_PLANE_Q)
    gf = FiniteFieldGF(q)
    points: list[list[int]] = [[x, y] for x in range(q) for y in range(q)]
    v = q * q
    b = q * q + q

    lines: list[list[int]] = []
    parallel_classes: list[list[int]] = []
    N = np.zeros((v, b), dtype=np.int64)

    # q slope classes: y = m * x + c
    for m in range(q):
        cls_indices: list[int] = []
        for c in range(q):
            li = len(lines)
            pts = [x * q + gf.add(gf.mul(m, x), c) for x in range(q)]
            pts.sort()
            lines.append(pts)
            cls_indices.append(li)
            for p_idx in pts:
                N[p_idx, li] = 1
        parallel_classes.append(cls_indices)

    # 1 vertical class: x = c
    vert_cls: list[int] = []
    for c in range(q):
        li = len(lines)
        pts = [c * q + y for y in range(q)]
        lines.append(pts)
        vert_cls.append(li)
        for p_idx in pts:
            N[p_idx, li] = 1
    parallel_classes.append(vert_cls)

    NNt = N @ N.T
    target = q * np.eye(v, dtype=np.int64) + np.ones((v, v), dtype=np.int64)
    incidence_exact = bool(np.array_equal(NNt, target))

    # Verify parallel classes partition all points cleanly
    parallel_ok = (len(parallel_classes) == q + 1)
    all_lines_covered: set[int] = set()
    for cls in parallel_classes:
        if len(cls) != q:
            parallel_ok = False
            break
        union_pts: set[int] = set()
        for li in cls:
            all_lines_covered.add(li)
            for pt_i in lines[li]:
                if pt_i in union_pts:
                    parallel_ok = False
                    break
                union_pts.add(pt_i)
        if len(union_pts) != v:
            parallel_ok = False
            break
    if len(all_lines_covered) != b:
        parallel_ok = False

    return {
        "q": q,
        "num_points": v,
        "num_lines": b,
        "points_per_line": q,
        "lines_per_point": q + 1,
        "num_parallel_classes": len(parallel_classes),
        "points": points,
        "lines": lines,
        "parallel_classes": parallel_classes,
        "verification": {
            "valid": bool(incidence_exact and parallel_ok),
            "incidence_NNt_eq_qI_plus_J": incidence_exact,
            "parallel_classes_partition_exact": parallel_ok,
        },
    }


def verify_latin_square_matrix(square: Sequence[Sequence[int]], n: int | None = None) -> dict[str, Any]:
    """Independently verify that a matrix is a genuine n x n Latin square on {0, ..., n-1}."""
    if not isinstance(square, Sequence) or isinstance(square, (str, bytes)) or len(square) == 0:
        return {"valid": False, "error": "Latin square must be a non-empty 2D sequence."}
    dim = len(square) if n is None else n
    if len(square) != dim:
        return {"valid": False, "error": f"Expected {dim} rows, got {len(square)}."}
    expected = set(range(dim))
    grid: list[list[int]] = []
    for r_idx, row in enumerate(square):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != dim:
            return {"valid": False, "error": f"Row {r_idx} does not have length {dim}."}
        parsed: list[int] = []
        for c_idx, val in enumerate(row):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                return {"valid": False, "error": f"Non-integer entry at ({r_idx}, {c_idx})."}
            iv = int(val)
            if iv < 0 or iv >= dim:
                return {"valid": False, "error": f"Entry {iv} out of range [0, {dim-1}] at ({r_idx}, {c_idx})."}
            parsed.append(iv)
        if set(parsed) != expected:
            return {"valid": False, "error": f"Row {r_idx} is not a permutation of 0..{dim-1}."}
        grid.append(parsed)

    for c_idx in range(dim):
        col = {grid[r_idx][c_idx] for r_idx in range(dim)}
        if col != expected:
            return {"valid": False, "error": f"Column {c_idx} is not a permutation of 0..{dim-1}."}

    return {"valid": True, "order": dim}


def verify_mols_collection(squares: Sequence[Sequence[Sequence[int]]], q: int) -> dict[str, Any]:
    """Independently verify every square is Latin AND every pair (a < b) is orthogonal."""
    if not isinstance(squares, Sequence) or isinstance(squares, (str, bytes)):
        return {"valid": False, "error": "squares must be a sequence of matrices."}
    count = len(squares)
    if count == 0:
        return {"valid": False, "error": "MOLS collection cannot be empty."}
    for idx, sq in enumerate(squares):
        chk = verify_latin_square_matrix(sq, n=q)
        if not chk["valid"]:
            return {"valid": False, "error": f"Square {idx} failed Latin check: {chk.get('error')}"}

    total_pairs = count * (count - 1) // 2
    verified_pairs = 0
    for a in range(count):
        sq_a = squares[a]
        for b in range(a + 1, count):
            sq_b = squares[b]
            seen: set[tuple[int, int]] = set()
            for i in range(q):
                row_a = sq_a[i]
                row_b = sq_b[i]
                for j in range(q):
                    seen.add((int(row_a[j]), int(row_b[j])))
            if len(seen) != q * q:
                return {
                    "valid": False,
                    "error": f"Squares ({a}, {b}) are NOT orthogonal: only {len(seen)}/{q*q} distinct ordered pairs.",
                    "failing_pair": [a, b],
                    "distinct_pairs_found": len(seen),
                    "expected_pairs": q * q,
                }
            verified_pairs += 1

    return {
        "valid": True,
        "order": q,
        "num_squares": count,
        "is_complete_set": (count == q - 1),
        "pairs_checked": total_pairs,
        "pairs_verified_orthogonal": verified_pairs,
        "all_squares_latin": True,
        "all_pairs_orthogonal": (verified_pairs == total_pairs),
    }


def construct_complete_mols(q: int) -> dict[str, Any]:
    """Construct complete set of q - 1 Mutually Orthogonal Latin Squares of prime-power order q."""
    q = _assert_strict_int(q, "q", lo=2, hi=MAX_PLANE_Q)
    gf = FiniteFieldGF(q)
    squares: list[list[list[int]]] = []
    # L^(a)[i, j] = a * i + j in GF(q), for a in {1, ..., q-1}
    for a in range(1, q):
        sq = [[gf.add(gf.mul(a, i), j) for j in range(q)] for i in range(q)]
        squares.append(sq)
    verif = verify_mols_collection(squares, q)
    return {
        "q": q,
        "num_squares": len(squares),
        "squares": squares,
        "verification": verif,
    }


def projective_affine_plane_and_mols_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"q", "structure", "verify_field"}),
        "projective_affine_plane_and_mols",
    )
    if "q" not in params:
        raise CombinatorialDesignError("Missing required integer parameter 'q'.", code="MISSING_PARAM")
    q = _assert_strict_int(params["q"], "q", lo=2, hi=MAX_PLANE_Q)
    structure = params.get("structure", "all")
    if not isinstance(structure, str) or structure not in ("all", "pg", "ag", "mols"):
        raise CombinatorialDesignError(
            f"Invalid structure {structure!r}; expected one of all/pg/ag/mols.",
            code="INVALID_STRUCTURE",
        )
    verify_field = _assert_strict_bool(params.get("verify_field", True), "verify_field")

    # Enforce prime-power order cleanly
    gf = FiniteFieldGF(q)
    field_cert = gf.verify_field_axioms() if verify_field else {
        "q": q,
        "characteristic_p": gf.p,
        "extension_degree_m": gf.m,
        "irreducible_polynomial_coeffs_asc": list(gf.mod_poly),
    }

    pg_data = construct_projective_plane(q) if structure in ("all", "pg") else None
    ag_data = construct_affine_plane(q) if structure in ("all", "ag") else None
    mols_data = construct_complete_mols(q) if structure in ("all", "mols") else None

    witnesses: dict[str, Any] = {}
    if pg_data is not None:
        witnesses["projective_plane"] = _seal_witness({
            "witness_type": "projective_plane",
            "q": q,
            "v": pg_data["num_points"],
            "lines": pg_data["lines"],
        })
    if ag_data is not None:
        witnesses["affine_plane"] = _seal_witness({
            "witness_type": "affine_plane",
            "q": q,
            "v": ag_data["num_points"],
            "lines": ag_data["lines"],
            "parallel_classes": ag_data["parallel_classes"],
        })
    if mols_data is not None:
        witnesses["mols"] = _seal_witness({
            "witness_type": "mols",
            "q": q,
            "complete_set": True,
            "squares": mols_data["squares"],
        })

    primary_witness = (
        witnesses["mols"]
        if structure == "mols"
        else (witnesses["projective_plane"] if "projective_plane" in witnesses else witnesses["affine_plane"])
    )

    return {
        "ok": True,
        "action": "projective_affine_plane_and_mols",
        "q": q,
        "structure": structure,
        "field": field_cert,
        "projective_plane": pg_data,
        "affine_plane": ag_data,
        "mols": mols_data,
        "witness": primary_witness,
        "witnesses": witnesses,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. Subsystem 3: Hadamard Matrices (Sylvester, Paley I, Paley II) & Codes
# ---------------------------------------------------------------------------


def normalize_hadamard_matrix(H: np.ndarray) -> np.ndarray:
    """Normalize Hadamard matrix so row 0 and column 0 are identically +1."""
    Hn = H.astype(np.int64, copy=True)
    n = Hn.shape[0]
    for j in range(n):
        if Hn[0, j] == -1:
            Hn[:, j] = -Hn[:, j]
    for i in range(n):
        if Hn[i, 0] == -1:
            Hn[i, :] = -Hn[i, :]
    return Hn


def _sylvester_hadamard(n: int) -> np.ndarray:
    if n < 1 or (n & (n - 1)) != 0:
        raise CombinatorialDesignError(
            f"Sylvester construction requires n = 2^k, got n={n}.",
            code="INVALID_SYLVESTER_ORDER",
        )
    H = np.array([[1]], dtype=np.int64)
    while H.shape[0] < n:
        top = np.hstack([H, H])
        bot = np.hstack([H, -H])
        H = np.vstack([top, bot])
    return H


def _jacobsthal_matrix_prime(p: int) -> np.ndarray:
    Q = np.zeros((p, p), dtype=np.int64)
    leg = [legendre_symbol(a, p) for a in range(p)]
    for i in range(p):
        for j in range(p):
            Q[i, j] = leg[(i - j) % p]
    return Q


def _jacobsthal_matrix_gf(q: int) -> np.ndarray:
    gf = FiniteFieldGF(q)
    squares: set[int] = set()
    for a in range(1, q):
        squares.add(gf.mul(a, a))
    chi = [0] + [1 if a in squares else -1 for a in range(1, q)]
    Q = np.zeros((q, q), dtype=np.int64)
    for i in range(q):
        for j in range(q):
            Q[i, j] = chi[gf.sub(i, j)]
    return Q


def _paley_type_i_hadamard(n: int, *, allow_prime_power: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    q = n - 1
    if q < 3 or q % 4 != 3:
        raise CombinatorialDesignError(
            f"Paley Type I requires n = p + 1 with p == 3 (mod 4) prime, got n={n} (p={q}).",
            code="INVALID_PALEY1_ORDER",
        )
    if is_prime_exact(q):
        Q = _jacobsthal_matrix_prime(q)
        kind = "prime"
    elif allow_prime_power and prime_power_decomposition(q) is not None:
        Q = _jacobsthal_matrix_gf(q)
        kind = "prime_power"
    else:
        raise CombinatorialDesignError(
            f"Paley Type I requires prime p = n - 1 == 3 (mod 4); n - 1 = {q} is not prime.",
            code="INVALID_PALEY1_ORDER",
        )
    H = np.ones((n, n), dtype=np.int64)
    H[1:, 1:] = Q - np.eye(q, dtype=np.int64)
    return H, {"method": "paley_1", "q": q, "field_kind": kind}


def _paley_type_ii_hadamard(n: int, *, allow_prime_power: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    if n < 12 or n % 2 != 0:
        raise CombinatorialDesignError(
            f"Paley Type II requires n = 2(p + 1) with p == 1 (mod 4) prime, got n={n}.",
            code="INVALID_PALEY2_ORDER",
        )
    q = (n // 2) - 1
    if q < 5 or q % 4 != 1:
        raise CombinatorialDesignError(
            f"Paley Type II requires n = 2(p + 1) with p == 1 (mod 4) prime, got n={n} (p={q}).",
            code="INVALID_PALEY2_ORDER",
        )
    if is_prime_exact(q):
        Q = _jacobsthal_matrix_prime(q)
        kind = "prime"
    elif allow_prime_power and prime_power_decomposition(q) is not None:
        Q = _jacobsthal_matrix_gf(q)
        kind = "prime_power"
    else:
        raise CombinatorialDesignError(
            f"Paley Type II requires prime p = n/2 - 1 == 1 (mod 4); n/2 - 1 = {q} is not prime.",
            code="INVALID_PALEY2_ORDER",
        )
    m = q + 1
    S = np.zeros((m, m), dtype=np.int64)
    S[0, 1:] = 1
    S[1:, 0] = 1
    S[1:, 1:] = Q
    A = np.array([[1, 1], [1, -1]], dtype=np.int64)
    B = np.array([[1, -1], [-1, -1]], dtype=np.int64)
    H_raw = np.kron(S, A) + np.kron(np.eye(m, dtype=np.int64), B)
    return H_raw, {"method": "paley_2", "q": q, "field_kind": kind}


def construct_hadamard_matrix(
    n: int,
    *,
    method: str = "auto",
    normalize: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct exact Hadamard matrix of order n using Sylvester, Paley I, or Paley II."""
    n = _assert_strict_int(n, "n", lo=1, hi=MAX_HADAMARD_N)
    if n not in (1, 2) and n % 4 != 0:
        raise CombinatorialDesignError(
            f"Hadamard matrix of order n={n} cannot exist: necessary condition is n in {{1, 2}} or n == 0 (mod 4).",
            code="INFEASIBLE_HADAMARD_ORDER",
        )
    if method == "sylvester":
        H = _sylvester_hadamard(n)
        meta: dict[str, Any] = {"method": "sylvester", "power_k": n.bit_length() - 1}
    elif method == "paley_1":
        H, meta = _paley_type_i_hadamard(n, allow_prime_power=False)
    elif method == "paley_2":
        H, meta = _paley_type_ii_hadamard(n, allow_prime_power=False)
    elif method == "auto":
        if (n & (n - 1)) == 0:
            H = _sylvester_hadamard(n)
            meta = {"method": "sylvester", "power_k": n.bit_length() - 1}
        elif (n - 1) % 4 == 3 and is_prime_exact(n - 1):
            H, meta = _paley_type_i_hadamard(n, allow_prime_power=False)
        elif n % 2 == 0 and ((n // 2) - 1) % 4 == 1 and is_prime_exact((n // 2) - 1):
            H, meta = _paley_type_ii_hadamard(n, allow_prime_power=False)
        elif (n - 1) % 4 == 3 and prime_power_decomposition(n - 1) is not None:
            H, meta = _paley_type_i_hadamard(n, allow_prime_power=True)
        elif n % 2 == 0 and ((n // 2) - 1) % 4 == 1 and prime_power_decomposition((n // 2) - 1) is not None:
            H, meta = _paley_type_ii_hadamard(n, allow_prime_power=True)
        elif n % 2 == 0 and ((n // 2) in (1, 2) or (n // 2) % 4 == 0):
            H_half, sub_meta = construct_hadamard_matrix(n // 2, method="auto", normalize=True)
            H2 = _sylvester_hadamard(2)
            H = np.kron(H2, H_half)
            meta = {"method": "kronecker_2x", "sub_order": n // 2, "sub_method": sub_meta["method"]}
        else:
            raise CombinatorialDesignError(
                f"No supported Hadamard construction for n={n}.",
                code="UNSUPPORTED_HADAMARD_ORDER",
            )
    else:
        raise CombinatorialDesignError(
            f"Invalid Hadamard method {method!r}; expected auto/sylvester/paley_1/paley_2.",
            code="INVALID_METHOD",
        )

    if normalize:
        H = normalize_hadamard_matrix(H)
    meta["n"] = n
    meta["normalized"] = normalize
    return H, meta


def derive_hadamard_binary_code(H: np.ndarray) -> dict[str, Any]:
    """Derive the (n, 2n, n/2) binary Hadamard error-correcting code and verify exact minimum distance."""
    n = int(H.shape[0])
    # Map +1 -> 0, -1 -> 1 for rows of H and -H
    C_pos = ((1 - H) // 2).astype(np.int64)
    C_neg = ((1 + H) // 2).astype(np.int64)
    codewords = np.vstack([C_pos, C_neg])  # shape (2n, n)
    M = int(codewords.shape[0])  # 2n

    # Exact all-pairs Hamming distance matrix:
    # For x, y in {0, 1}^n, d_H(x, y) = sum((x - y)^2) = w(x) + w(y) - 2 * x . y
    weights = codewords.sum(axis=1)
    gram = codewords @ codewords.T
    dist_mat = weights[:, None] + weights[None, :] - 2 * gram

    # Extract off-diagonal distance spectrum
    off_diag_mask = ~np.eye(M, dtype=bool)
    off_dists = dist_mat[off_diag_mask]
    min_dist = int(np.min(off_dists))
    max_dist = int(np.max(off_dists))

    dist_hist: dict[str, int] = {}
    unique_vals, counts = np.unique(off_dists, return_counts=True)
    for uv, cnt in zip(unique_vals.tolist(), counts.tolist()):
        dist_hist[str(int(uv))] = int(cnt // 2)  # unordered pairs

    weight_hist: dict[str, int] = {}
    uw_vals, uw_cnts = np.unique(weights, return_counts=True)
    for wv, wc in zip(uw_vals.tolist(), uw_cnts.tolist()):
        weight_hist[str(int(wv))] = int(wc)

    expected_dmin = 1 if n == 1 else (n // 2)
    min_dist_exact = (min_dist == expected_dmin)
    plotkin_tight = (n >= 2 and min_dist * 2 == n and M == 2 * n)
    t_correctable = (min_dist - 1) // 2
    distinct_codewords = len({tuple(row.tolist()) for row in codewords}) == M

    return {
        "block_length_n": n,
        "num_codewords_M": M,
        "minimum_distance_d": min_dist,
        "expected_minimum_distance": expected_dmin,
        "max_distance": max_dist,
        "error_correction_capability_t": t_correctable,
        "all_codewords_distinct": distinct_codewords,
        "minimum_distance_exact": min_dist_exact,
        "achieves_plotkin_bound_equality": plotkin_tight,
        "pairwise_distance_spectrum": dist_hist,
        "weight_enumerator": weight_hist,
        "codewords": codewords.tolist(),
    }


def hadamard_to_symmetric_bibd_blocks(H: np.ndarray) -> list[list[int]]:
    """Derive symmetric Hadamard 2-design BIBD(n-1, n/2-1, n/4-1) from normalized Hadamard matrix (n >= 4)."""
    Hn = normalize_hadamard_matrix(H)
    n = int(Hn.shape[0])
    if n < 4 or n % 4 != 0:
        raise CombinatorialDesignError(f"Hadamard 2-design requires n = 4t >= 4, got n={n}.")
    core = Hn[1:, 1:]  # (n-1) x (n-1)
    v = n - 1
    blocks: list[list[int]] = []
    for row_i in range(v):
        blk = [col_j for col_j in range(v) if int(core[row_i, col_j]) == 1]
        blocks.append(blk)
    return blocks


def verify_hadamard_matrix(
    H_raw: Sequence[Sequence[int]],
    *,
    expect_normalized: bool = False,
    expected_codewords: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Independent verifier for Hadamard matrix H in {-1, +1}^{n x n} and H H^T == n I_n."""
    if not isinstance(H_raw, Sequence) or isinstance(H_raw, (str, bytes)) or len(H_raw) == 0:
        return {"valid": False, "error": "Hadamard matrix must be a non-empty 2D sequence."}
    n = len(H_raw)
    if n > MAX_HADAMARD_N:
        return {"valid": False, "error": f"Order n={n} exceeds cap {MAX_HADAMARD_N}."}
    if n not in (1, 2) and n % 4 != 0:
        return {"valid": False, "error": f"Order n={n} violates Hadamard necessary condition."}

    H = np.zeros((n, n), dtype=np.int64)
    for i, row in enumerate(H_raw):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != n:
            return {"valid": False, "error": f"Row {i} does not have length {n}."}
        for j, val in enumerate(row):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                return {"valid": False, "error": f"Non-integer entry at ({i}, {j})."}
            iv = int(val)
            if iv not in (-1, 1):
                return {"valid": False, "error": f"Entry {iv} at ({i}, {j}) is not in {{-1, +1}}."}
            H[i, j] = iv

    HHt = H @ H.T
    target = n * np.eye(n, dtype=np.int64)
    ortho_exact = bool(np.array_equal(HHt, target))
    max_resid = int(np.max(np.abs(HHt - target)))
    is_norm = bool(np.all(H[0, :] == 1) and np.all(H[:, 0] == 1))
    norm_ok = (not expect_normalized) or is_norm

    code_ok = True
    code_min_dist: int | None = None
    if expected_codewords is not None:
        derived = derive_hadamard_binary_code(H)
        code_min_dist = int(derived["minimum_distance_d"])
        try:
            if len(expected_codewords) != 2 * n:
                code_ok = False
            else:
                # Re-verify supplied codewords directly (not only derived!)
                C_sup = np.zeros((2 * n, n), dtype=np.int64)
                for ci, cw in enumerate(expected_codewords):
                    if not isinstance(cw, Sequence) or isinstance(cw, (str, bytes)) or len(cw) != n:
                        code_ok = False
                        break
                    for cj, bit in enumerate(cw):
                        if isinstance(bit, (bool, np.bool_)) or not isinstance(bit, (int, np.integer)):
                            code_ok = False
                            break
                        ib = int(bit)
                        if ib not in (0, 1):
                            code_ok = False
                            break
                        C_sup[ci, cj] = ib
                    if not code_ok:
                        break
                if code_ok:
                    expected_arr = np.array(derived["codewords"], dtype=np.int64)
                    if not np.array_equal(C_sup, expected_arr):
                        code_ok = False
                    else:
                        w = C_sup.sum(axis=1)
                        dm = w[:, None] + w[None, :] - 2 * (C_sup @ C_sup.T)
                        od = dm[~np.eye(2 * n, dtype=bool)]
                        dmin = int(np.min(od))
                        code_min_dist = dmin
                        if dmin != (1 if n == 1 else n // 2):
                            code_ok = False
        except Exception:
            code_ok = False

    return {
        "valid": bool(ortho_exact and norm_ok and code_ok),
        "n": n,
        "entries_strictly_pm1": True,
        "HHt_eq_nI_exact": ortho_exact,
        "max_orthogonality_residual": max_resid,
        "is_normalized": is_norm,
        "normalization_requirement_met": norm_ok,
        "code_verified": code_ok,
        "code_min_distance": code_min_dist,
    }


def hadamard_matrix_and_code_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"n", "method", "normalize", "include_code", "include_bibd", "matrix"}),
        "hadamard_matrix_and_code",
    )
    user_matrix = params.get("matrix")
    normalize = _assert_strict_bool(params.get("normalize", True), "normalize")
    include_code = _assert_strict_bool(params.get("include_code", True), "include_code")
    include_bibd = _assert_strict_bool(params.get("include_bibd", False), "include_bibd")

    if user_matrix is not None:
        if not isinstance(user_matrix, list):
            raise CombinatorialDesignError("Parameter 'matrix' must be a 2D list of +/-1 integers.", code="INVALID_MATRIX")
        verif = verify_hadamard_matrix(user_matrix, expect_normalized=normalize)
        if not verif["valid"]:
            return {
                "ok": False,
                "action": "hadamard_matrix_and_code",
                "error": verif.get("error", "Supplied matrix failed Hadamard verification."),
                "error_code": "INVALID_HADAMARD_MATRIX",
                "verification": verif,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }
        H = np.array(user_matrix, dtype=np.int64)
        n = int(H.shape[0])
        meta: dict[str, Any] = {"method": "user_supplied", "n": n, "normalized": verif["is_normalized"]}
    else:
        if "n" not in params:
            raise CombinatorialDesignError("Missing required integer parameter 'n'.", code="MISSING_PARAM")
        n = _assert_strict_int(params["n"], "n", lo=1, hi=MAX_HADAMARD_N)
        method = params.get("method", "auto")
        if not isinstance(method, str):
            raise CombinatorialDesignError("Parameter 'method' must be a string.", code="INVALID_METHOD")
        H, meta = construct_hadamard_matrix(n, method=method, normalize=normalize)

    code_info = derive_hadamard_binary_code(H) if include_code else None
    verif = verify_hadamard_matrix(
        H.tolist(),
        expect_normalized=normalize,
        expected_codewords=code_info["codewords"] if code_info is not None else None,
    )
    if not verif["valid"]:
        raise CombinatorialDesignError("Internal Hadamard verification failed.", code="INTERNAL_VERIFY_FAIL")

    bibd_info: dict[str, Any] | None = None
    if include_bibd and n >= 4:
        blocks = hadamard_to_symmetric_bibd_blocks(H)
        v_d, k_d, lam_d = n - 1, n // 2 - 1, n // 4 - 1
        bibd_verif = verify_bibd_incidence(v_d, k_d, lam_d, blocks)
        bibd_info = {
            "v": v_d,
            "k": k_d,
            "lambda": lam_d,
            "blocks": blocks,
            "verification": bibd_verif,
            "witness": _seal_witness({
                "witness_type": "bibd_sts",
                "v": v_d,
                "k": k_d,
                "lambda": lam_d,
                "r": k_d,
                "b": v_d,
                "construction": {"construction": "hadamard_2design", "hadamard_order": n},
                "blocks": blocks,
            }),
        }

    witness_body: dict[str, Any] = {
        "witness_type": "hadamard",
        "n": n,
        "method": meta["method"],
        "normalized": bool(verif["is_normalized"]),
        "matrix": H.tolist(),
    }
    if code_info is not None:
        witness_body["codewords"] = code_info["codewords"]
        witness_body["code_min_distance"] = code_info["minimum_distance_d"]
    witness = _seal_witness(witness_body)

    return {
        "ok": True,
        "action": "hadamard_matrix_and_code",
        "n": n,
        "meta": meta,
        "matrix": H.tolist(),
        "verification": verif,
        "hadamard_code": code_info,
        "derived_bibd": bibd_info,
        "witness": witness,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Subsystem 4: Latin Rectangle Completion (Hall's Marriage + Hopcroft-Karp)
# ---------------------------------------------------------------------------


def hopcroft_karp_bipartite_matching(num_left: int, num_right: int, adj: list[list[int]]) -> tuple[list[int], list[int], int]:
    """Exact Hopcroft-Karp O(E sqrt(V)) maximum cardinality bipartite matching."""
    pair_u = [-1] * num_left
    pair_v = [-1] * num_right
    dist = [0] * num_left
    inf = 10**9

    def bfs() -> bool:
        q: deque[int] = deque()
        found_aug = False
        for u in range(num_left):
            if pair_u[u] == -1:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = inf
        while q:
            u = q.popleft()
            for v in adj[u]:
                pu = pair_v[v]
                if pu == -1:
                    found_aug = True
                elif dist[pu] == inf:
                    dist[pu] = dist[u] + 1
                    q.append(pu)
        return found_aug

    def dfs(u: int) -> bool:
        for v in adj[u]:
            pu = pair_v[v]
            if pu == -1 or (dist[pu] == dist[u] + 1 and dfs(pu)):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = inf
        return False

    matching = 0
    while bfs():
        for u in range(num_left):
            if pair_u[u] == -1 and dfs(u):
                matching += 1
    return pair_u, pair_v, matching


def validate_latin_rectangle(rect: Sequence[Sequence[int]], n_hint: int | None = None) -> tuple[list[list[int]], int, int]:
    """Strictly validate an r x n Latin rectangle on {0, ..., n-1}."""
    if not isinstance(rect, Sequence) or isinstance(rect, (str, bytes)):
        raise CombinatorialDesignError("Latin rectangle must be a list of integer rows.", code="INVALID_LATIN_RECTANGLE")
    r = len(rect)
    if r == 0:
        if n_hint is None:
            raise CombinatorialDesignError("Empty Latin rectangle requires explicit parameter 'n'.", code="MISSING_PARAM")
        n = _assert_strict_int(n_hint, "n", lo=1, hi=MAX_LATIN_N)
        return [], 0, n

    if not isinstance(rect[0], Sequence) or isinstance(rect[0], (str, bytes)):
        raise CombinatorialDesignError("Each row of Latin rectangle must be a sequence.", code="INVALID_LATIN_RECTANGLE")
    n = len(rect[0])
    if n < 1 or n > MAX_LATIN_N:
        raise CombinatorialDesignError(f"Latin order n={n} must be in [1, {MAX_LATIN_N}].", code="RESOURCE_CAP_EXCEEDED")
    if n_hint is not None and _assert_strict_int(n_hint, "n", lo=1, hi=MAX_LATIN_N) != n:
        raise CombinatorialDesignError(f"Provided n={n_hint} does not match rectangle width {n}.", code="DIMENSION_MISMATCH")
    if r > n:
        raise CombinatorialDesignError(f"Latin rectangle has r={r} > n={n} rows.", code="INVALID_LATIN_RECTANGLE")

    expected = set(range(n))
    rows: list[list[int]] = []
    col_seen: list[set[int]] = [set() for _ in range(n)]
    for i, raw_row in enumerate(rect):
        if not isinstance(raw_row, Sequence) or isinstance(raw_row, (str, bytes)) or len(raw_row) != n:
            raise CombinatorialDesignError(f"Row {i} has length != n ({n}).", code="INVALID_LATIN_RECTANGLE")
        row: list[int] = []
        for j, val in enumerate(raw_row):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                raise CombinatorialDesignError(f"Non-integer entry at ({i}, {j}).", code="INVALID_LATIN_RECTANGLE")
            iv = int(val)
            if iv < 0 or iv >= n:
                raise CombinatorialDesignError(f"Entry {iv} out of range [0, {n-1}] at ({i}, {j}).", code="INVALID_LATIN_RECTANGLE")
            if iv in col_seen[j]:
                raise CombinatorialDesignError(
                    f"Duplicate symbol {iv} in column {j} (row {i} conflicts with earlier row).",
                    code="DUPLICATE_IN_COLUMN",
                )
            col_seen[j].add(iv)
            row.append(iv)
        if set(row) != expected:
            raise CombinatorialDesignError(
                f"Row {i} is not a permutation of 0..{n-1}.",
                code="DUPLICATE_IN_ROW",
            )
        rows.append(row)
    return rows, r, n


def complete_latin_rectangle_hall(rect: Sequence[Sequence[int]], n_hint: int | None = None) -> dict[str, Any]:
    """Extend any valid r x n Latin rectangle to a full n x n Latin square via Hall + Hopcroft-Karp."""
    initial_rows, r, n = validate_latin_rectangle(rect, n_hint=n_hint)
    completed: list[list[int]] = [list(row) for row in initial_rows]
    col_used: list[set[int]] = [set() for _ in range(n)]
    for row in completed:
        for j, sym in enumerate(row):
            col_used[j].add(sym)

    hall_steps: list[dict[str, Any]] = []
    for k in range(r, n):
        deg_expected = n - k
        # Left vertices = columns 0..n-1, Right vertices = symbols 0..n-1
        adj: list[list[int]] = []
        right_deg = [0] * n
        for j in range(n):
            missing = [s for s in range(n) if s not in col_used[j]]
            adj.append(missing)
            for s in missing:
                right_deg[s] += 1
        left_uniform = all(len(adj[j]) == deg_expected for j in range(n))
        right_uniform = all(right_deg[s] == deg_expected for s in range(n))

        pair_u, _pair_v, matched = hopcroft_karp_bipartite_matching(n, n, adj)
        if matched != n or any(sym == -1 for sym in pair_u):
            raise CombinatorialDesignError("Hopcroft-Karp failed to find perfect matching (impossible for regular bipartite graph).", code="INTERNAL_MATCHING_FAIL")

        new_row = list(pair_u)
        edges_valid = all(new_row[j] not in col_used[j] for j in range(n)) and len(set(new_row)) == n
        for j, sym in enumerate(new_row):
            col_used[j].add(sym)
        completed.append(new_row)

        hall_steps.append({
            "added_row_index": k,
            "regularity_degree": deg_expected,
            "left_degrees_uniform": left_uniform,
            "right_degrees_uniform": right_uniform,
            "hall_condition_guaranteed_by_regularity": bool(left_uniform and right_uniform and deg_expected >= 1),
            "hopcroft_karp_matching_size": matched,
            "all_matched_edges_valid": edges_valid,
            "added_row": new_row,
        })

    sq_verif = verify_latin_square_matrix(completed, n=n)
    prefix_ok = (completed[:r] == initial_rows)
    return {
        "order_n": n,
        "initial_rows_r": r,
        "rows_added": n - r,
        "initial_rectangle": initial_rows,
        "completed_square": completed,
        "hall_steps": hall_steps,
        "verification": {
            "valid": bool(sq_verif["valid"] and prefix_ok and all(st["hall_condition_guaranteed_by_regularity"] and st["all_matched_edges_valid"] for st in hall_steps)),
            "completed_is_latin_square": sq_verif["valid"],
            "initial_prefix_preserved": prefix_ok,
            "all_hall_steps_verified": all(st["hall_condition_guaranteed_by_regularity"] and st["all_matched_edges_valid"] for st in hall_steps),
        },
    }


def latin_rectangle_completion_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"rectangle", "rows", "n"}),
        "latin_rectangle_completion",
    )
    if "rectangle" in params and "rows" in params:
        raise CombinatorialDesignError("Provide only one of 'rectangle' or 'rows'.", code="AMBIGUOUS_PARAM")
    raw_rect = params.get("rectangle", params.get("rows"))
    n_hint = params.get("n")
    if raw_rect is None:
        if n_hint is None:
            raise CombinatorialDesignError("Provide 'rectangle' (or 'rows') or integer 'n'.", code="MISSING_PARAM")
        raw_rect = []
    res = complete_latin_rectangle_hall(raw_rect, n_hint=n_hint)
    witness = _seal_witness({
        "witness_type": "latin_completion",
        "order_n": res["order_n"],
        "initial_rows_r": res["initial_rows_r"],
        "initial_rectangle": res["initial_rectangle"],
        "completed_square": res["completed_square"],
        "hall_steps": res["hall_steps"],
    })
    return {
        "ok": True,
        "action": "latin_rectangle_completion",
        "order_n": res["order_n"],
        "initial_rows_r": res["initial_rows_r"],
        "rows_added": res["rows_added"],
        "initial_rectangle": res["initial_rectangle"],
        "completed_square": res["completed_square"],
        "hall_steps": res["hall_steps"],
        "verification": res["verification"],
        "witness": witness,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 8. Subsystem 5: Extremal Graph Witnesses — Turan T(n, r) & Ramsey Numbers
# ---------------------------------------------------------------------------


def _build_adj_bitmasks(n: int, edges: Sequence[Sequence[int]]) -> tuple[list[int], list[list[int]]]:
    adj = [0] * n
    norm_edges: set[tuple[int, int]] = set()
    for e_idx, edge in enumerate(edges):
        if not isinstance(edge, Sequence) or isinstance(edge, (str, bytes)) or len(edge) != 2:
            raise CombinatorialDesignError(f"Edge {e_idx} must be a 2-element integer pair.", code="INVALID_GRAPH")
        u = _assert_strict_int(edge[0], f"edges[{e_idx}][0]", lo=0, hi=n - 1)
        v = _assert_strict_int(edge[1], f"edges[{e_idx}][1]", lo=0, hi=n - 1)
        if u == v:
            raise CombinatorialDesignError(f"Self-loop ({u}, {v}) not allowed in simple graph.", code="INVALID_GRAPH")
        a, b = (u, v) if u < v else (v, u)
        norm_edges.add((a, b))
        adj[a] |= (1 << b)
        adj[b] |= (1 << a)
    return adj, [[a, b] for (a, b) in sorted(norm_edges)]


def find_clique_of_size(adj: list[int], target_k: int) -> list[int] | None:
    """Exact bitmask branch-and-bound finder for a clique of size target_k."""
    n = len(adj)
    if target_k <= 0:
        return []
    if target_k == 1:
        return [0] if n >= 1 else None
    if target_k > n:
        return None

    chosen: list[int] = []

    def backtrack(cand_mask: int, needed: int) -> bool:
        if needed == 0:
            return True
        if cand_mask.bit_count() < needed:
            return False
        m = cand_mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            chosen.append(v)
            if backtrack(m & adj[v], needed - 1):
                return True
            chosen.pop()
            if m.bit_count() < needed:
                break
        return False

    full_mask = (1 << n) - 1
    if backtrack(full_mask, target_k):
        return sorted(chosen)
    return None


def find_independent_set_of_size(adj: list[int], target_t: int) -> list[int] | None:
    """Exact bitmask finder for an independent set of size target_t (clique in complement)."""
    n = len(adj)
    full = (1 << n) - 1
    comp = [(full ^ adj[i]) & ~(1 << i) for i in range(n)]
    return find_clique_of_size(comp, target_t)


def turan_edge_count(n: int, r: int) -> int:
    """Exact number of edges in the Turan graph T(n, r) (max edges in K_{r+1}-free graph)."""
    q, rem = divmod(n, r)
    # rem parts of size q+1, (r - rem) parts of size q
    intra = rem * (q + 1) * q // 2 + (r - rem) * q * (q - 1) // 2
    return n * (n - 1) // 2 - intra


def construct_turan_graph(n: int, r: int) -> dict[str, Any]:
    """Construct exact Turan graph T(n, r) with K_{r+1}-freeness & supersaturation witnesses."""
    n = _assert_strict_int(n, "n", lo=1, hi=MAX_TURAN_N)
    r = _assert_strict_int(r, "r", lo=1, hi=MAX_TURAN_N)
    q, rem = divmod(n, r)
    parts: list[list[int]] = []
    vertex_part: list[int] = [0] * n
    cur = 0
    for p_idx in range(r):
        sz = q + 1 if p_idx < rem else q
        part = list(range(cur, cur + sz))
        parts.append(part)
        for v in part:
            vertex_part[v] = p_idx
        cur += sz

    edges: list[list[int]] = []
    non_edges: list[list[int]] = []
    adj = [0] * n
    for u in range(n):
        for v in range(u + 1, n):
            if vertex_part[u] != vertex_part[v]:
                edges.append([u, v])
                adj[u] |= (1 << v)
                adj[v] |= (1 << u)
            else:
                non_edges.append([u, v])

    expected_edges = turan_edge_count(n, r)
    turan_upper_bound = int(math.floor((1.0 - 1.0 / r) * (n * n) / 2.0))

    # Structural K_{r+1}-freeness check: no edge inside any part, AND direct clique check for small n
    proper_r_coloring = all(vertex_part[u] != vertex_part[v] for u, v in edges)
    direct_clique_check = find_clique_of_size(adj, r + 1) is None if n <= 36 else None
    max_clique_witness = [part[0] for part in parts if part]

    # Supersaturation optimality proof: adding ANY single non-edge creates an explicit verified K_{r+1}!
    # (Possible whenever every part is non-empty, i.e., n > r; if n <= r, T(n, r) = K_n has 0 non-edges.)
    non_edge_clique_witnesses: list[dict[str, Any]] = []
    all_non_edges_force_kr1 = True
    non_empty_parts = [p for p in parts if p]
    for u, v in non_edges:
        p_uv = vertex_part[u]
        clique = [u, v]
        for p_idx, part in enumerate(parts):
            if p_idx != p_uv and part:
                clique.append(part[0])
        clique.sort()
        # Verify clique is genuinely a K_{r+1} in T(n, r) + {(u, v)}
        ok_clique = (len(clique) == r + 1)
        if ok_clique:
            for i in range(len(clique)):
                for j in range(i + 1, len(clique)):
                    a, b = clique[i], clique[j]
                    if not ((a == u and b == v) or ((adj[a] >> b) & 1)):
                        ok_clique = False
                        break
                if not ok_clique:
                    break
        if not ok_clique:
            all_non_edges_force_kr1 = False
        non_edge_clique_witnesses.append({"added_edge": [u, v], "forced_k_r_plus_1_clique": clique, "verified": ok_clique})

    # Keep witness compact while proving EVERY non-edge: store up to 32 explicit samples + exhaustive boolean
    sample_witnesses = non_edge_clique_witnesses[:32]
    all_ok = bool(
        len(edges) == expected_edges
        and proper_r_coloring
        and (direct_clique_check is not False)
        and all_non_edges_force_kr1
        and len(max_clique_witness) == min(n, r)
        and len(non_empty_parts) == min(n, r)
    )
    return {
        "n": n,
        "r": r,
        "forbidden_clique_size": r + 1,
        "parts": parts,
        "part_sizes": [len(p) for p in parts],
        "edge_count": len(edges),
        "exact_turan_number_ex": expected_edges,
        "mantel_turan_floor_bound": turan_upper_bound,
        "non_edge_count": len(non_edges),
        "edges": edges,
        "max_clique_witness": max_clique_witness,
        "plus_one_edge_clique_witnesses": sample_witnesses,
        "all_non_edges_checked_count": len(non_edges),
        "verification": {
            "valid": all_ok,
            "edge_count_matches_exact_turan_formula": len(edges) == expected_edges,
            "proper_r_coloring_proves_kr1_free": proper_r_coloring,
            "direct_bitmask_kr1_free_check": direct_clique_check,
            "every_added_non_edge_forces_verified_kr1": all_non_edges_force_kr1,
            "clique_number_omega": len(max_clique_witness),
        },
    }


def _prove_ramsey_upper_bound_backtrack(n: int, s: int, t: int) -> dict[str, Any]:
    """Exact assumption-free branch-and-bound search over all n-vertex graphs (up to vertex-0 symmetry).

    Proves exhaustively whether any n-vertex graph avoids both K_s and an independent set of size t.
    """
    nodes_visited = 0
    found_avoiding: list[list[int]] | None = None

    def search_full() -> None:
        nonlocal nodes_visited, found_avoiding
        # Pure vertex-relabeling symmetry: fix vertex 0 to have neighbors {1, ..., d0} for EVERY d0 in 0..n-1
        for d0 in range(n):
            def dfs_vertex(k: int, cur_adj: list[int]) -> bool:
                nonlocal nodes_visited, found_avoiding
                nodes_visited += 1
                if k == n:
                    if find_clique_of_size(cur_adj, s) is None and find_independent_set_of_size(cur_adj, t) is None:
                        edges_out = []
                        for i in range(n):
                            for j in range(i + 1, n):
                                if (cur_adj[i] >> j) & 1:
                                    edges_out.append([i, j])
                        found_avoiding = edges_out
                        return True
                    return False

                fixed_0 = 1 if k <= d0 else 0
                if s == 3 and k <= d0:
                    # Since 0 is adjacent to 1..k, no edges can exist among 1..k (else triangle with 0).
                    # Thus {1, ..., k} is an independent set of size k, so k >= t is immediately impossible.
                    if k >= t:
                        return False
                    cur_adj[k] = 1
                    cur_adj[0] |= (1 << k)
                    ok = dfs_vertex(k + 1, cur_adj)
                    cur_adj[k] = 0
                    cur_adj[0] &= ~(1 << k)
                    return ok

                def assign_edges(j: int, nb_mask: int, non_nb_mask: int) -> bool:
                    if j == k:
                        cur_adj[k] = nb_mask
                        m = nb_mask
                        while m:
                            lsb = m & -m
                            u = lsb.bit_length() - 1
                            cur_adj[u] |= (1 << k)
                            m ^= lsb
                        res = dfs_vertex(k + 1, cur_adj)
                        m = nb_mask
                        while m:
                            lsb = m & -m
                            u = lsb.bit_length() - 1
                            cur_adj[u] &= ~(1 << k)
                            m ^= lsb
                        cur_adj[k] = 0
                        return res

                    # Branch 1: add edge (k, j) — prune iff adding j creates K_s with k
                    can_add = True
                    if s == 3 and (cur_adj[j] & nb_mask) != 0:
                        can_add = False
                    if can_add:
                        if assign_edges(j + 1, nb_mask | (1 << j), non_nb_mask):
                            return True

                    # Branch 2: omit edge (k, j) — prune iff adding j creates indep_t with k
                    can_omit = True
                    if t == 3:
                        if (non_nb_mask & ~cur_adj[j]) != 0:
                            can_omit = False
                    elif t == 4:
                        cands = non_nb_mask & ~cur_adj[j]
                        mm = cands
                        while mm:
                            lsb = mm & -mm
                            u = lsb.bit_length() - 1
                            mm ^= lsb
                            if (mm & ~cur_adj[u]) != 0:
                                can_omit = False
                                break
                    if can_omit:
                        if assign_edges(j + 1, nb_mask, non_nb_mask | (1 << j)):
                            return True
                    return False

                init_nb = 1 if fixed_0 else 0
                init_non_nb = 0 if fixed_0 else 1
                return assign_edges(1, init_nb, init_non_nb)

            if dfs_vertex(1, [0] * n):
                return

    search_full()
    return {
        "n": n,
        "s": s,
        "t": t,
        "avoiding_graph_exists": found_avoiding is not None,
        "avoiding_graphs_found": 1 if found_avoiding is not None else 0,
        "search_nodes_visited": nodes_visited,
        "upper_bound_proved": found_avoiding is None,
    }


def construct_ramsey_witness(s: int, t: int, user_n: int | None = None, user_edges: Sequence[Sequence[int]] | None = None) -> dict[str, Any]:
    """Construct exact Ramsey lower/upper bound witnesses for R(3,3)=6, R(3,4)=9, R(2,k)=k, R(4,4)>=18."""
    s = _assert_strict_int(s, "s", lo=2, hi=8)
    t = _assert_strict_int(t, "t", lo=2, hi=8)

    swapped = False
    ss, tt = s, t
    if ss > tt:
        ss, tt = tt, ss
        swapped = True

    exact_value: int | None = None
    lower_n: int
    lower_edges: list[list[int]]
    lower_name: str
    upper_proof: dict[str, Any] | None = None

    if ss == 2:
        exact_value = tt
        lower_n = tt - 1
        lower_edges = []  # empty graph on t-1 vertices: no K_2, max indep set t-1
        lower_name = f"E_{lower_n}_empty_graph"
        upper_proof = {
            "method": "trivial_dichotomy",
            "n": tt,
            "upper_bound_proved": True,
            "explanation": f"Any graph on {tt} vertices either has >=1 edge (a K_2) or 0 edges (an independent set of size {tt}).",
        }
    elif (ss, tt) == (3, 3):
        exact_value = 6
        lower_n = 5
        lower_edges = [[i, (i + 1) % 5] for i in range(5)]  # C_5
        lower_name = "C_5_pentagon"
        bt = _prove_ramsey_upper_bound_backtrack(6, 3, 3)
        upper_proof = {
            "method": "pigeonhole_and_exact_backtracking",
            "n": 6,
            "pigeonhole_argument": "Vertex 0 has 5 others => >=3 neighbors (edge->K_3, none->indep_3) or >=3 non-neighbors (non-edge->indep_3, all->K_3).",
            "backtracking_certificate": bt,
            "upper_bound_proved": bool(bt["upper_bound_proved"]),
        }
    elif (ss, tt) == (3, 4):
        exact_value = 9
        lower_n = 8
        # Circulant Ci_8(1, 4): edges at cyclic distance 1 or 4
        edges_set: set[tuple[int, int]] = set()
        for u in range(8):
            for step in (1, 4):
                v = (u + step) % 8
                a, b = (u, v) if u < v else (v, u)
                edges_set.add((a, b))
        lower_edges = [[a, b] for a, b in sorted(edges_set)]
        lower_name = "Ci_8(1,4)_wagner_circulant"
        bt = _prove_ramsey_upper_bound_backtrack(9, 3, 4)
        upper_proof = {
            "method": "handshaking_lemma_and_exact_backtracking",
            "n": 9,
            "handshaking_argument": "Every vertex must have deg <= R(2,4)-1 = 3 and non-deg <= R(3,3)-1 = 5 => deg == 3 everywhere; 9 * 3 = 27 is odd, impossible by Handshaking Lemma.",
            "degree_sum_contradiction": 9 * 3,
            "backtracking_certificate": bt,
            "upper_bound_proved": bool(bt["upper_bound_proved"]),
        }
    elif (ss, tt) == (4, 4):
        exact_value = 18
        lower_n = 17
        # Paley graph P_17: quadratic residues mod 17
        qres = {(a * a) % 17 for a in range(1, 17)}
        lower_edges = [[u, v] for u in range(17) for v in range(u + 1, 17) if (v - u) % 17 in qres]
        lower_name = "Paley_17"
        upper_proof = {
            "method": "known_exact_value_lower_bound_verified",
            "n": 18,
            "note": "Exact lower bound R(4,4) >= 18 machine-verified via Paley-17 (zero K_4, zero indep_4); upper bound R(4,4) <= 18 is Greenwood-Gleason (1955).",
            "upper_bound_proved": None,
        }
    else:
        raise CombinatorialDesignError(
            f"Supported Ramsey witness pairs are (2,k), (k,2), (3,3), (3,4), (4,3), (4,4); got ({s}, {t}).",
            code="UNSUPPORTED_RAMSEY_PAIR",
        )

    # If caller requested (s, t) with s > t, take the complement of lower-bound graph!
    if swapped:
        edge_set = {(a, b) for a, b in lower_edges}
        lower_edges = [[u, v] for u in range(lower_n) for v in range(u + 1, lower_n) if (u, v) not in edge_set]
        lower_name = f"complement({lower_name})"

    # Independently verify the lower-bound graph avoids BOTH K_s and independent set of size t
    lower_adj, lower_edges_norm = _build_adj_bitmasks(lower_n, lower_edges)
    clique_found = find_clique_of_size(lower_adj, s)
    indep_found = find_independent_set_of_size(lower_adj, t)
    lower_bound_verified = (clique_found is None and indep_found is None)

    user_graph_audit: dict[str, Any] | None = None
    if user_edges is not None:
        if user_n is None:
            raise CombinatorialDesignError("Providing 'edges' for Ramsey audit also requires integer 'n'.", code="MISSING_PARAM")
        un = _assert_strict_int(user_n, "n", lo=1, hi=MAX_RAMSEY_GRAPH_N)
        u_adj, u_edges = _build_adj_bitmasks(un, user_edges)
        u_clique = find_clique_of_size(u_adj, s)
        u_indep = find_independent_set_of_size(u_adj, t)
        user_graph_audit = {
            "n": un,
            "edge_count": len(u_edges),
            "s": s,
            "t": t,
            "clique_witness": u_clique,
            "independent_set_witness": u_indep,
            "has_ramsey_monochromatic_subgraph": bool(u_clique is not None or u_indep is not None),
        }

    return {
        "s": s,
        "t": t,
        "ramsey_number_R_s_t": exact_value,
        "lower_bound_witness": {
            "graph_name": lower_name,
            "n": lower_n,
            "edge_count": len(lower_edges_norm),
            "edges": lower_edges_norm,
            "clique_of_size_s_found": clique_found,
            "independent_set_of_size_t_found": indep_found,
            "avoids_both_verified": lower_bound_verified,
        },
        "upper_bound_proof": upper_proof,
        "user_graph_audit": user_graph_audit,
        "verification": {
            "valid": bool(lower_bound_verified and (upper_proof is None or upper_proof.get("upper_bound_proved") is not False)),
            "lower_bound_verified": lower_bound_verified,
            "upper_bound_proved_exact": upper_proof.get("upper_bound_proved") if upper_proof else None,
        },
    }


def extremal_turan_and_ramsey_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"problem", "n", "r", "s", "t", "edges"}),
        "extremal_turan_and_ramsey",
    )
    problem = params.get("problem", "turan")
    if not isinstance(problem, str) or problem not in ("turan", "ramsey"):
        raise CombinatorialDesignError(
            f"Invalid problem {problem!r}; expected 'turan' or 'ramsey'.",
            code="INVALID_PROBLEM",
        )

    if problem == "turan":
        if "n" not in params or "r" not in params:
            raise CombinatorialDesignError("Turan problem requires integer parameters 'n' and 'r'.", code="MISSING_PARAM")
        n = _assert_strict_int(params["n"], "n", lo=1, hi=MAX_TURAN_N)
        r = _assert_strict_int(params["r"], "r", lo=1, hi=MAX_TURAN_N)
        turan = construct_turan_graph(n, r)

        user_audit: dict[str, Any] | None = None
        if "edges" in params and params["edges"] is not None:
            if not isinstance(params["edges"], list):
                raise CombinatorialDesignError("Parameter 'edges' must be a list of [u, v] pairs.", code="INVALID_GRAPH")
            u_adj, u_edges = _build_adj_bitmasks(n, params["edges"])
            clique_kr1 = find_clique_of_size(u_adj, r + 1)
            exceeds_turan = len(u_edges) > turan["exact_turan_number_ex"]
            user_audit = {
                "n": n,
                "r": r,
                "edge_count": len(u_edges),
                "turan_bound": turan["exact_turan_number_ex"],
                "exceeds_turan_bound": exceeds_turan,
                "is_kr1_free": clique_kr1 is None,
                "forced_kr1_clique_witness": clique_kr1,
                "turan_theorem_consistent": (not exceeds_turan) or (clique_kr1 is not None),
            }

        witness = _seal_witness({
            "witness_type": "turan_ramsey",
            "sub_type": "turan",
            "n": n,
            "r": r,
            "parts": turan["parts"],
            "edge_count": turan["edge_count"],
            "edges": turan["edges"],
            "plus_one_edge_clique_witnesses": turan["plus_one_edge_clique_witnesses"],
        })
        return {
            "ok": True,
            "action": "extremal_turan_and_ramsey",
            "problem": "turan",
            "turan": turan,
            "user_graph_audit": user_audit,
            "verification": turan["verification"],
            "witness": witness,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # problem == "ramsey"
    if "s" not in params or "t" not in params:
        raise CombinatorialDesignError("Ramsey problem requires integer parameters 's' and 't'.", code="MISSING_PARAM")
    s = _assert_strict_int(params["s"], "s", lo=2, hi=8)
    t = _assert_strict_int(params["t"], "t", lo=2, hi=8)
    user_n = params.get("n")
    user_edges = params.get("edges")
    if user_edges is not None and not isinstance(user_edges, list):
        raise CombinatorialDesignError("Parameter 'edges' must be a list of [u, v] pairs.", code="INVALID_GRAPH")
    ramsey = construct_ramsey_witness(s, t, user_n=user_n, user_edges=user_edges)
    witness = _seal_witness({
        "witness_type": "turan_ramsey",
        "sub_type": "ramsey",
        "s": s,
        "t": t,
        "ramsey_number_R_s_t": ramsey["ramsey_number_R_s_t"],
        "lower_bound_n": ramsey["lower_bound_witness"]["n"],
        "lower_bound_edges": ramsey["lower_bound_witness"]["edges"],
        "user_graph_audit": ramsey["user_graph_audit"],
    })
    return {
        "ok": True,
        "action": "extremal_turan_and_ramsey",
        "problem": "ramsey",
        "ramsey": ramsey,
        "verification": ramsey["verification"],
        "witness": witness,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 9. Independent Machine-Checked Witness Verifier (Anti-Tamper + Math Checks)
# ---------------------------------------------------------------------------


def verify_combinatorial_design_witness(
    witness_obj: Any,
    *,
    require_digest: bool = True,
) -> dict[str, Any]:
    """Independently verify BOTH SHA-256 digest AND all mathematical equations of any Tool #152 witness."""
    try:
        if not isinstance(witness_obj, Mapping):
            return {
                "valid": False,
                "digest_valid": False,
                "math_valid": False,
                "tampered": True,
                "error": f"Witness must be a mapping/dict, got {type(witness_obj).__name__}.",
            }
        _validate_input_tree(witness_obj)
        # Allow passing either a full action response containing "witness" or the witness dict directly
        if "witness_type" not in witness_obj and isinstance(witness_obj.get("witness"), Mapping):
            w = dict(witness_obj["witness"])
        else:
            w = dict(witness_obj)

        wtype = w.get("witness_type")
        if not isinstance(wtype, str):
            return {
                "valid": False,
                "digest_valid": False,
                "math_valid": False,
                "tampered": True,
                "error": "Missing or non-string 'witness_type'.",
            }

        # 1. Independent SHA-256 digest check (constant-time comparison)
        claimed_digest = w.get("witness_sha256")
        body = {k: v for k, v in w.items() if k != "witness_sha256"}
        computed_digest = _canonical_sha256(body)
        if claimed_digest is None:
            digest_valid = not require_digest
            digest_reason = "No witness_sha256 present." if require_digest else "Digest omitted (require_digest=False)."
        elif not isinstance(claimed_digest, str) or len(claimed_digest) != 64:
            digest_valid = False
            digest_reason = "Malformed witness_sha256 (must be 64-char hex)."
        else:
            digest_valid = hmac.compare_digest(claimed_digest, computed_digest)
            digest_reason = "SHA-256 digest matches canonical payload." if digest_valid else "SHA-256 digest MISMATCH (witness tampered!)."

        # 2. Independent from-scratch mathematical verification by witness_type
        math_details: dict[str, Any]
        if wtype == "bibd_sts":
            v = _assert_strict_int(w.get("v"), "v", lo=2, hi=MAX_BIBD_VERIFY_V)
            k = _assert_strict_int(w.get("k"), "k", lo=2, hi=v)
            lam = _assert_strict_int(w.get("lambda"), "lambda", lo=1, hi=10_000_000)
            blocks = w.get("blocks")
            inc_mat = w.get("incidence_matrix")
            math_details = verify_bibd_incidence(v, k, lam, blocks, expected_incidence=inc_mat)
            if "b" in w and int(w["b"]) != math_details.get("b"):
                math_details["valid"] = False
                math_details["error"] = "Claimed b does not match actual block count."
            if "r" in w and int(w["r"]) != math_details.get("r"):
                math_details["valid"] = False
                math_details["error"] = "Claimed r does not match actual replication number."

        elif wtype == "projective_plane":
            q = _assert_strict_int(w.get("q"), "q", lo=2, hi=MAX_PLANE_Q)
            if prime_power_decomposition(q) is None:
                math_details = {"valid": False, "error": f"q={q} is not a prime power."}
            else:
                v = q * q + q + 1
                lines = w.get("lines")
                bibd_chk = verify_bibd_incidence(v, q + 1, 1, lines)
                dual_ok = bool(bibd_chk.get("dual_symmetric_NtN_exact"))
                math_details = dict(bibd_chk)
                math_details["q"] = q
                math_details["valid"] = bool(bibd_chk.get("valid") and dual_ok and w.get("v") == v)

        elif wtype == "affine_plane":
            q = _assert_strict_int(w.get("q"), "q", lo=2, hi=MAX_PLANE_Q)
            if prime_power_decomposition(q) is None:
                math_details = {"valid": False, "error": f"q={q} is not a prime power."}
            else:
                v = q * q
                b = q * q + q
                lines = w.get("lines")
                bibd_chk = verify_bibd_incidence(v, q, 1, lines)
                p_classes = w.get("parallel_classes")
                p_ok = isinstance(p_classes, list) and len(p_classes) == q + 1
                if p_ok and bibd_chk.get("valid"):
                    used_lines: set[int] = set()
                    for cls in p_classes:
                        if not isinstance(cls, list) or len(cls) != q:
                            p_ok = False
                            break
                        pts_seen: set[int] = set()
                        for li in cls:
                            if isinstance(li, (bool, np.bool_)) or not isinstance(li, int) or li < 0 or li >= b:
                                p_ok = False
                                break
                            used_lines.add(li)
                            for pt_i in lines[li]:
                                if pt_i in pts_seen:
                                    p_ok = False
                                    break
                                pts_seen.add(pt_i)
                        if len(pts_seen) != v:
                            p_ok = False
                            break
                    if len(used_lines) != b:
                        p_ok = False
                math_details = dict(bibd_chk)
                math_details["parallel_classes_valid"] = p_ok
                math_details["valid"] = bool(bibd_chk.get("valid") and p_ok and w.get("v") == v)

        elif wtype == "mols":
            q = _assert_strict_int(w.get("q"), "q", lo=2, hi=MAX_PLANE_Q)
            squares = w.get("squares")
            mols_chk = verify_mols_collection(squares, q)
            expect_complete = bool(w.get("complete_set", False))
            if expect_complete and not mols_chk.get("is_complete_set"):
                mols_chk["valid"] = False
                mols_chk["error"] = f"Claimed complete set of MOLS({q}), expected {q-1} squares."
            math_details = mols_chk

        elif wtype == "hadamard":
            n = _assert_strict_int(w.get("n"), "n", lo=1, hi=MAX_HADAMARD_N)
            mat = w.get("matrix")
            expect_norm = bool(w.get("normalized", False))
            cws = w.get("codewords")
            h_chk = verify_hadamard_matrix(mat, expect_normalized=expect_norm, expected_codewords=cws)
            if h_chk.get("n") != n:
                h_chk["valid"] = False
                h_chk["error"] = f"Claimed n={n} mismatches matrix dimension {h_chk.get('n')}."
            if "code_min_distance" in w and cws is not None:
                if w["code_min_distance"] != h_chk.get("code_min_distance"):
                    h_chk["valid"] = False
                    h_chk["error"] = "Claimed code_min_distance mismatches computed Hamming minimum distance."
            math_details = h_chk

        elif wtype == "latin_completion":
            n = _assert_strict_int(w.get("order_n"), "order_n", lo=1, hi=MAX_LATIN_N)
            r = _assert_strict_int(w.get("initial_rows_r"), "initial_rows_r", lo=0, hi=n)
            init_rect = w.get("initial_rectangle")
            comp_sq = w.get("completed_square")
            steps = w.get("hall_steps")
            try:
                norm_rect, r_actual, n_actual = validate_latin_rectangle(init_rect, n_hint=n)
            except CombinatorialDesignError as exc:
                math_details = {"valid": False, "error": f"Invalid initial_rectangle: {exc}"}
            else:
                sq_chk = verify_latin_square_matrix(comp_sq, n=n)
                prefix_ok = bool(sq_chk.get("valid") and r_actual == r and n_actual == n and comp_sq[:r] == norm_rect)
                steps_ok = isinstance(steps, list) and len(steps) == (n - r)
                if steps_ok and prefix_ok:
                    for idx, st in enumerate(steps):
                        k_row = r + idx
                        if (
                            not isinstance(st, Mapping)
                            or st.get("added_row_index") != k_row
                            or st.get("regularity_degree") != n - k_row
                            or st.get("hopcroft_karp_matching_size") != n
                            or st.get("added_row") != comp_sq[k_row]
                        ):
                            steps_ok = False
                            break
                math_details = {
                    "valid": bool(sq_chk.get("valid") and prefix_ok and steps_ok),
                    "order_n": n,
                    "initial_rows_r": r,
                    "completed_is_latin_square": bool(sq_chk.get("valid")),
                    "initial_prefix_preserved": prefix_ok,
                    "hall_steps_consistent": steps_ok,
                }

        elif wtype == "turan_ramsey":
            sub = w.get("sub_type")
            if sub == "turan":
                n = _assert_strict_int(w.get("n"), "n", lo=1, hi=MAX_TURAN_N)
                r = _assert_strict_int(w.get("r"), "r", lo=1, hi=MAX_TURAN_N)
                parts = w.get("parts")
                edges = w.get("edges")
                plus_one = w.get("plus_one_edge_clique_witnesses", [])
                if not isinstance(parts, list) or len(parts) != r or not isinstance(edges, list):
                    math_details = {"valid": False, "error": "Malformed Turan parts or edges."}
                else:
                    # Verify balanced partition of 0..n-1
                    flat = [v for p in parts for v in p]
                    sizes = [len(p) for p in parts]
                    balanced_ok = (sorted(flat) == list(range(n))) and ((max(sizes) - min(sizes)) <= 1)
                    vpart = {}
                    for pi, p in enumerate(parts):
                        for v in p:
                            vpart[v] = pi
                    adj, norm_edges = _build_adj_bitmasks(n, edges)
                    expected_edges = [[u, v] for u in range(n) for v in range(u + 1, n) if vpart.get(u) != vpart.get(v)]
                    edges_exact = (norm_edges == expected_edges) and (len(norm_edges) == turan_edge_count(n, r)) and (w.get("edge_count") == len(norm_edges))
                    kr1_free = all(vpart.get(u) != vpart.get(v) for u, v in norm_edges)
                    # Verify every listed plus-one clique witness
                    cliques_ok = isinstance(plus_one, list)
                    if cliques_ok:
                        for item in plus_one:
                            if not isinstance(item, Mapping):
                                cliques_ok = False
                                break
                            ae = item.get("added_edge")
                            clq = item.get("forced_k_r_plus_1_clique")
                            if not isinstance(ae, list) or len(ae) != 2 or not isinstance(clq, list) or len(clq) != r + 1:
                                cliques_ok = False
                                break
                            au, av = int(ae[0]), int(ae[1])
                            if au > av:
                                au, av = av, au
                            if (adj[au] >> av) & 1:
                                cliques_ok = False  # was already an edge!
                                break
                            if len(set(clq)) != r + 1:
                                cliques_ok = False
                                break
                            for i in range(len(clq)):
                                for j in range(i + 1, len(clq)):
                                    x, y = int(clq[i]), int(clq[j])
                                    if x > y:
                                        x, y = y, x
                                    if not ((x == au and y == av) or ((adj[x] >> y) & 1)):
                                        cliques_ok = False
                                        break
                                if not cliques_ok:
                                    break
                    math_details = {
                        "valid": bool(balanced_ok and edges_exact and kr1_free and cliques_ok),
                        "balanced_partition_ok": balanced_ok,
                        "edges_exact_turan": edges_exact,
                        "kr1_free": kr1_free,
                        "plus_one_cliques_verified": cliques_ok,
                    }
            elif sub == "ramsey":
                s = _assert_strict_int(w.get("s"), "s", lo=2, hi=8)
                t = _assert_strict_int(w.get("t"), "t", lo=2, hi=8)
                ln = _assert_strict_int(w.get("lower_bound_n"), "lower_bound_n", lo=1, hi=MAX_RAMSEY_GRAPH_N)
                ledges = w.get("lower_bound_edges")
                if not isinstance(ledges, list):
                    math_details = {"valid": False, "error": "Malformed lower_bound_edges."}
                else:
                    adj, _ = _build_adj_bitmasks(ln, ledges)
                    has_ks = find_clique_of_size(adj, s) is not None
                    has_it = find_independent_set_of_size(adj, t) is not None
                    avoids_both = (not has_ks) and (not has_it)
                    ramsey_val = w.get("ramsey_number_R_s_t")
                    n_consistent = (ramsey_val is None) or (int(ramsey_val) == ln + 1)
                    math_details = {
                        "valid": bool(avoids_both and n_consistent),
                        "s": s,
                        "t": t,
                        "lower_bound_n": ln,
                        "avoids_K_s": not has_ks,
                        "avoids_indep_t": not has_it,
                        "n_consistent_with_R_s_t": n_consistent,
                    }
            else:
                math_details = {"valid": False, "error": f"Unknown turan_ramsey sub_type {sub!r}."}
        else:
            math_details = {"valid": False, "error": f"Unknown witness_type {wtype!r}."}

        math_valid = bool(math_details.get("valid", False))
        overall_valid = bool(digest_valid and math_valid)
        tampered = not overall_valid
        return {
            "valid": overall_valid,
            "witness_type": wtype,
            "digest_valid": digest_valid,
            "digest_reason": digest_reason,
            "claimed_sha256": claimed_digest,
            "computed_sha256": computed_digest,
            "math_valid": math_valid,
            "tampered": tampered,
            "math_details": math_details,
        }
    except (CombinatorialDesignError, ValueError, TypeError, OverflowError, KeyError) as exc:
        return {
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "tampered": True,
            "error": str(exc),
        }


def verify_combinatorial_design_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"witness", "require_digest"}),
        "verify_combinatorial_design_witness",
    )
    if "witness" not in params:
        raise CombinatorialDesignError("Missing required parameter 'witness'.", code="MISSING_PARAM")
    require_digest = _assert_strict_bool(params.get("require_digest", True), "require_digest")
    verdict = verify_combinatorial_design_witness(params["witness"], require_digest=require_digest)
    return {
        "ok": True,
        "action": "verify_combinatorial_design_witness",
        "valid": verdict["valid"],
        "verdict": verdict,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Fuzzer-Proof Dual-Convention Dispatcher
# ---------------------------------------------------------------------------

COMBINATORIAL_DESIGNS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #152: Exact Combinatorial Designs Oracle (BIBD feasibility/Fisher/BRC, "
            "Bose & Skolem Steiner Triple Systems STS(v), Finite Fields GF(q), Projective Planes PG(2,q), "
            "Affine Planes AG(2,q), Complete q-1 MOLS, Sylvester/Paley-I/Paley-II Hadamard Matrices & "
            "Derived (n, 2n, n/2) Error-Correcting Codes, Hall/Hopcroft-Karp Latin Rectangle Completion, "
            "Turan T(n,r) & Ramsey R(3,3)/R(3,4) Extremal Graph Witnesses, and Independent Anti-Tamper "
            "SHA-256 Witness Verifier)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Combinatorial design oracle action to execute.",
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

OPENAI_TOOL_SCHEMA = COMBINATORIAL_DESIGNS_ORACLE_SCHEMA
TOOL_SCHEMA = COMBINATORIAL_DESIGNS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(COMBINATORIAL_DESIGNS_ORACLE_SCHEMA)


def dispatch_combinatorial_designs_steiner_hadamard_and_latin_square_oracle(
    action: Any = _UNSET,
    payload: Any = _UNSET,
) -> dict[str, Any]:
    """Standard fuzzer-safe dispatcher supporting both (action, payload) and single-dict/JSON calls."""
    global _DEFAULT_CERT_CACHE
    chosen_action: str | None = None
    try:
        if action is _UNSET:
            return _error_response("Missing required 'action' argument.", code="MISSING_ACTION")

        p_dict: dict[str, Any]
        if payload is _UNSET:
            # Single-argument form: dict, JSON string, or bare action string
            if action is None:
                return _error_response("Action/payload cannot be None.", code="NONE_ARGS")
            if isinstance(action, str):
                stripped = action.strip()
                if not stripped:
                    return _error_response("Empty action/JSON string.", code="INVALID_ACTION")
                if stripped.startswith("{"):
                    if len(action.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                        return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
                    parsed = json.loads(stripped)
                    if not isinstance(parsed, dict):
                        return _error_response("JSON string must decode to an object.", code="INVALID_ROOT")
                    _validate_input_tree(parsed)
                    raw_act = parsed.get("action")
                    if not isinstance(raw_act, str) or not raw_act.strip():
                        return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                    chosen_action = raw_act.strip()
                    if "params" in parsed:
                        raw_in = parsed["params"]
                        if not isinstance(raw_in, Mapping):
                            return _error_response("Field 'params' must be a JSON object.", action=chosen_action, code="INVALID_PARAMS")
                        extra_top = set(parsed.keys()) - {"action", "params"}
                        if extra_top:
                            return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                        p_dict = dict(raw_in)
                    else:
                        p_dict = {k: v for k, v in parsed.items() if k != "action"}
                else:
                    chosen_action = stripped
                    p_dict = {}
            elif isinstance(action, Mapping):
                parsed = dict(action)
                _validate_input_tree(parsed)
                raw_act = parsed.get("action")
                if not isinstance(raw_act, str) or not raw_act.strip():
                    return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                chosen_action = raw_act.strip()
                if "params" in parsed:
                    raw_in = parsed["params"]
                    if isinstance(raw_in, str):
                        if len(raw_in.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                            return _error_response("JSON 'params' exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                        decoded = json.loads(raw_in) if raw_in.strip() else {}
                        if not isinstance(decoded, dict):
                            return _error_response("Field 'params' must decode to a JSON object.", action=chosen_action, code="INVALID_PARAMS")
                        p_dict = decoded
                    elif isinstance(raw_in, Mapping):
                        p_dict = dict(raw_in)
                    else:
                        return _error_response("Field 'params' must be a dict or JSON object string.", action=chosen_action, code="INVALID_PARAMS")
                    extra_top = set(parsed.keys()) - {"action", "params"}
                    if extra_top:
                        return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                else:
                    p_dict = {k: v for k, v in parsed.items() if k != "action"}
            else:
                return _error_response(
                    f"First argument must be an action string or dict, got {type(action).__name__}.",
                    code="INVALID_ACTION",
                )
        else:
            # Two-argument form: (action: str, payload: dict)
            if not isinstance(action, str) or not action.strip():
                return _error_response(
                    f"Argument 'action' must be a non-empty string, got {type(action).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = action.strip()
            if payload is None:
                return _error_response(
                    "Argument 'payload' must be a dict or JSON object string, not None.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                decoded = json.loads(payload) if payload.strip() else {}
                if not isinstance(decoded, dict):
                    return _error_response("JSON payload must decode to an object.", action=chosen_action, code="INVALID_PAYLOAD")
                p_dict = decoded
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"Argument 'payload' must be a dict or JSON string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)

        if chosen_action == "bibd_feasibility_and_sts":
            res = bibd_feasibility_and_sts_action(p_dict)
        elif chosen_action == "projective_affine_plane_and_mols":
            res = projective_affine_plane_and_mols_action(p_dict)
        elif chosen_action == "hadamard_matrix_and_code":
            res = hadamard_matrix_and_code_action(p_dict)
        elif chosen_action == "latin_rectangle_completion":
            res = latin_rectangle_completion_action(p_dict)
        elif chosen_action == "extremal_turan_and_ramsey":
            res = extremal_turan_and_ramsey_action(p_dict)
        elif chosen_action == "verify_combinatorial_design_witness":
            res = verify_combinatorial_design_witness_action(p_dict)
        else:
            _assert_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_combinatorial_designs_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_strict_int(p_dict.get("seed", DEFAULT_SEED), "seed", lo=0, hi=(1 << 31) - 1)
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_combinatorial_designs_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_combinatorial_designs_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except CombinatorialDesignError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=chosen_action, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=chosen_action, code="INTERNAL_ERROR")


dispatch_combinatorial_designs_oracle = dispatch_combinatorial_designs_steiner_hadamard_and_latin_square_oracle
run_combinatorial_designs_oracle = dispatch_combinatorial_designs_steiner_hadamard_and_latin_square_oracle
run_tool = dispatch_combinatorial_designs_steiner_hadamard_and_latin_square_oracle
dispatch_tool = dispatch_combinatorial_designs_steiner_hadamard_and_latin_square_oracle
execute_tool = dispatch_combinatorial_designs_steiner_hadamard_and_latin_square_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Self-Certification Suite & Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt(path_or_doc: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 payload and receipt integrity of a certification JSON file or dict."""
    try:
        file_sha256: str | None = None
        file_bytes: int | None = None
        if isinstance(path_or_doc, (Path, str)):
            p = Path(path_or_doc)
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(path_or_doc, Mapping):
            doc = dict(path_or_doc)
        else:
            return {"valid": False, "error": "Unsupported receipt type."}

        payload = doc.get("payload")
        claimed_p_sha = doc.get("payload_sha256")
        claimed_r_sha = doc.get("receipt_sha256")
        if not isinstance(payload, Mapping) or not isinstance(claimed_p_sha, str) or not isinstance(claimed_r_sha, str):
            return {"valid": False, "error": "Missing payload or SHA-256 fields."}

        recomp_p_sha = _canonical_sha256(payload)
        payload_ok = hmac.compare_digest(claimed_p_sha, recomp_p_sha)
        doc_no_r = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomp_r_sha = _canonical_sha256(doc_no_r)
        receipt_ok = hmac.compare_digest(claimed_r_sha, recomp_r_sha)
        all_inv_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_ok and receipt_ok and all_inv_ok)
        return {
            "valid": valid,
            "payload_sha256_matches": payload_ok,
            "receipt_sha256_matches": receipt_ok,
            "all_invariants_passed": all_inv_ok,
            "payload_sha256": recomp_p_sha,
            "receipt_sha256": recomp_r_sha,
            "file_sha256": file_sha256,
            "file_bytes": file_bytes,
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


def certify_combinatorial_designs_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 deterministic mathematical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: BIBD feasibility, Fisher's inequality, and BRC rejections
    f_ok = check_bibd_feasibility(7, 3, 1)["necessary_conditions_satisfied"]
    f_brc_even = check_bibd_feasibility(22, 7, 2)  # symmetric even v, k-lam=5 not square
    f_brc_odd = check_bibd_feasibility(43, 7, 1)   # symmetric PG(2,6), odd v, fails BRC at p in {2, 3}
    f_integ = check_bibd_feasibility(10, 3, 1)     # r = 9/2 not integer
    checks["inv01_bibd_feasibility_fisher_and_brc_rejection"] = bool(
        f_ok
        and (not f_brc_even["necessary_conditions_satisfied"])
        and (not f_brc_even["bruck_ryser_chowla"]["passes"])
        and (not f_brc_odd["necessary_conditions_satisfied"])
        and (not f_brc_odd["bruck_ryser_chowla"]["passes"])
        and (f_brc_odd["bruck_ryser_chowla"]["failing_primes"] == [2, 3])
        and (f_brc_odd["bruck_ryser_chowla"]["hilbert_reciprocity_product"] == 1)
        and (not f_integ["necessary_conditions_satisfied"])
    )

    # Inv 02: STS Bose construction (v = 6t + 3: 9, 15, 21)
    bose_ok = True
    for v_b in (9, 15, 21):
        r_b = bibd_feasibility_and_sts_action({"v": v_b, "k": 3, "lambda": 1, "method": "bose"})
        if not (
            r_b["ok"]
            and r_b["construction_meta"]["construction"] == "bose"
            and r_b["verification"]["valid"]
            and r_b["verification"]["incidence_equation_NNt_exact"]
            and r_b["verification"]["every_pair_exact_lambda"]
            and len(r_b["blocks"]) == v_b * (v_b - 1) // 6
        ):
            bose_ok = False
    checks["inv02_sts_bose_construction_exact_incidence"] = bose_ok

    # Inv 03: STS Skolem construction (v = 6t + 1: 7, 13, 19, 25)
    skolem_ok = True
    sts7_res = None
    for v_s in (7, 13, 19, 25):
        r_s = bibd_feasibility_and_sts_action({"v": v_s, "k": 3, "lambda": 1, "method": "skolem"})
        if v_s == 7:
            sts7_res = r_s
        if not (
            r_s["ok"]
            and r_s["construction_meta"]["construction"] == "skolem"
            and r_s["verification"]["valid"]
            and r_s["verification"]["incidence_equation_NNt_exact"]
            and r_s["verification"]["every_pair_exact_lambda"]
            and len(r_s["blocks"]) == v_s * (v_s - 1) // 6
        ):
            skolem_ok = False
    checks["inv03_sts_skolem_construction_exact_incidence"] = skolem_ok

    # Inv 04: Finite fields GF(q) axioms for primes and prime powers {2, 3, 4, 5, 7, 8, 9, 16}
    gf_ok = all(FiniteFieldGF(q).verify_field_axioms()["all_axioms_verified"] for q in (2, 3, 4, 5, 7, 8, 9, 16))
    checks["inv04_gf_prime_and_prime_power_field_axioms"] = gf_ok

    # Inv 05: PG(2, q) and AG(2, q) exact primal/dual incidence & parallel classes
    planes_ok = True
    pg2_res = None
    for q_p in (2, 3, 4, 5, 7, 8, 9, 16):
        rp = projective_affine_plane_and_mols_action({"q": q_p, "structure": "all"})
        if q_p == 2:
            pg2_res = rp
        if not (
            rp["ok"]
            and rp["projective_plane"]["verification"]["valid"]
            and rp["projective_plane"]["num_points"] == q_p * q_p + q_p + 1
            and rp["affine_plane"]["verification"]["valid"]
            and rp["affine_plane"]["num_points"] == q_p * q_p
            and rp["affine_plane"]["num_parallel_classes"] == q_p + 1
        ):
            planes_ok = False
    checks["inv05_projective_and_affine_planes_exact_duality"] = planes_ok

    # Inv 06: Complete sets of q - 1 MOLS for q in {3, 4, 5, 7, 8, 9, 16}
    mols_ok = True
    mols9_res = None
    for q_m in (3, 4, 5, 7, 8, 9, 16):
        rm = projective_affine_plane_and_mols_action({"q": q_m, "structure": "mols"})
        if q_m == 9:
            mols9_res = rm
        if not (
            rm["ok"]
            and rm["mols"]["num_squares"] == q_m - 1
            and rm["mols"]["verification"]["valid"]
            and rm["mols"]["verification"]["is_complete_set"]
            and rm["mols"]["verification"]["all_pairs_orthogonal"]
        ):
            mols_ok = False
    checks["inv06_complete_mols_pairwise_orthogonality"] = mols_ok

    # Inv 07: Sylvester Hadamard matrices n in {1, 2, 4, 8, 16, 32}
    sylv_ok = True
    h8_res = None
    for n_s in (1, 2, 4, 8, 16, 32):
        rh = hadamard_matrix_and_code_action({"n": n_s, "method": "sylvester", "normalize": True, "include_bibd": (n_s == 8)})
        if n_s == 8:
            h8_res = rh
        if not (rh["ok"] and rh["verification"]["valid"] and rh["verification"]["HHt_eq_nI_exact"] and rh["verification"]["is_normalized"]):
            sylv_ok = False
    checks["inv07_hadamard_sylvester_normalized_orthogonality"] = sylv_ok

    # Inv 08: Paley Type I (12, 20, 24, 32) and Paley Type II (12, 28, 36)
    paley_ok = True
    for n_p1 in (12, 20, 24, 32):
        r1 = hadamard_matrix_and_code_action({"n": n_p1, "method": "paley_1", "normalize": True})
        if not (r1["ok"] and r1["verification"]["valid"] and r1["verification"]["HHt_eq_nI_exact"] and r1["verification"]["is_normalized"]):
            paley_ok = False
    h28_res = None
    for n_p2 in (12, 28, 36):
        r2 = hadamard_matrix_and_code_action({"n": n_p2, "method": "paley_2", "normalize": True})
        if n_p2 == 28:
            h28_res = r2
        if not (r2["ok"] and r2["verification"]["valid"] and r2["verification"]["HHt_eq_nI_exact"] and r2["verification"]["is_normalized"]):
            paley_ok = False
    checks["inv08_hadamard_paley_type_i_and_ii_orthogonality"] = paley_ok

    # Inv 09: Hadamard (n, 2n, n/2) error-correcting code distance & Plotkin equality
    code_ok = True
    for n_c in (8, 12, 16, 24, 28, 32):
        rc = hadamard_matrix_and_code_action({"n": n_c, "method": "auto", "include_code": True})
        hc = rc["hadamard_code"]
        if not (
            rc["ok"]
            and hc["num_codewords_M"] == 2 * n_c
            and hc["minimum_distance_d"] == n_c // 2
            and hc["minimum_distance_exact"]
            and hc["achieves_plotkin_bound_equality"]
            and hc["all_codewords_distinct"]
        ):
            code_ok = False
    checks["inv09_hadamard_error_correcting_code_plotkin_tightness"] = code_ok

    # Inv 10: Cross-engine Fano plane BIBD(7, 3, 1) triple equivalence (Skolem STS(7), PG(2,2), H_8 2-design)
    fano_triple_ok = bool(
        sts7_res is not None
        and pg2_res is not None
        and h8_res is not None
        and h8_res["derived_bibd"] is not None
        and h8_res["derived_bibd"]["v"] == 7
        and h8_res["derived_bibd"]["k"] == 3
        and h8_res["derived_bibd"]["lambda"] == 1
        and h8_res["derived_bibd"]["verification"]["valid"]
        and verify_combinatorial_design_witness(sts7_res["witness"])["valid"]
        and verify_combinatorial_design_witness(pg2_res["witnesses"]["projective_plane"])["valid"]
        and verify_combinatorial_design_witness(h8_res["derived_bibd"]["witness"])["valid"]
    )
    checks["inv10_cross_engine_fano_triple_equivalence"] = fano_triple_ok

    # Inv 11: Latin rectangle completion via Hall + Hopcroft-Karp
    rect_3x6 = [
        [0, 1, 2, 3, 4, 5],
        [1, 0, 3, 4, 5, 2],
        [2, 3, 4, 5, 0, 1],
    ]
    rect_4x8 = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 2, 3, 4, 5, 6, 7, 0],
        [2, 0, 4, 5, 6, 7, 1, 3],
        [3, 4, 5, 6, 7, 0, 2, 1],
    ]
    lc1 = latin_rectangle_completion_action({"rectangle": rect_3x6})
    lc2 = latin_rectangle_completion_action({"rectangle": rect_4x8})
    lc3 = latin_rectangle_completion_action({"n": 12})
    checks["inv11_latin_rectangle_hall_hopcroft_karp_completion"] = bool(
        lc1["ok"] and lc1["verification"]["valid"]
        and lc2["ok"] and lc2["verification"]["valid"]
        and lc3["ok"] and lc3["verification"]["valid"] and lc3["order_n"] == 12
    )

    # Inv 12: Turan T(n, r) exact optimality & supersaturation
    turan_ok = True
    t10_3 = None
    for nt, rt, exp_e in ((7, 3, 16), (10, 3, 33), (12, 4, 54), (9, 2, 20)):
        rt_res = extremal_turan_and_ramsey_action({"problem": "turan", "n": nt, "r": rt})
        if (nt, rt) == (10, 3):
            t10_3 = rt_res
        if not (
            rt_res["ok"]
            and rt_res["turan"]["edge_count"] == exp_e
            and rt_res["turan"]["verification"]["valid"]
            and rt_res["turan"]["verification"]["every_added_non_edge_forces_verified_kr1"]
        ):
            turan_ok = False
    checks["inv12_turan_graph_exact_optimality_and_supersaturation"] = turan_ok

    # Inv 13: Ramsey R(3,3)=6, R(3,4)=9 exact bounds & R(4,4)>=18 Paley-17 witness
    r33 = extremal_turan_and_ramsey_action({"problem": "ramsey", "s": 3, "t": 3})
    r34 = extremal_turan_and_ramsey_action({"problem": "ramsey", "s": 3, "t": 4})
    r44 = extremal_turan_and_ramsey_action({"problem": "ramsey", "s": 4, "t": 4})
    checks["inv13_ramsey_r33_and_r34_exact_bounds_and_witnesses"] = bool(
        r33["ok"] and r33["ramsey"]["ramsey_number_R_s_t"] == 6
        and r33["ramsey"]["lower_bound_witness"]["avoids_both_verified"]
        and r33["ramsey"]["upper_bound_proof"]["upper_bound_proved"]
        and r34["ok"] and r34["ramsey"]["ramsey_number_R_s_t"] == 9
        and r34["ramsey"]["lower_bound_witness"]["avoids_both_verified"]
        and r34["ramsey"]["upper_bound_proof"]["upper_bound_proved"]
        and r44["ok"] and r44["ramsey"]["lower_bound_witness"]["n"] == 17
        and r44["ramsey"]["lower_bound_witness"]["avoids_both_verified"]
    )

    # Inv 14: Independent witness verifier accepts genuine witnesses & rejects ALL tampered witnesses
    genuine_list = [
        sts7_res["witness"],
        pg2_res["witnesses"]["projective_plane"],
        pg2_res["witnesses"]["affine_plane"],
        mols9_res["witness"],
        h28_res["witness"],
        lc1["witness"],
        t10_3["witness"],
        r34["witness"],
    ]
    all_genuine_pass = all(verify_combinatorial_design_witness(w)["valid"] for w in genuine_list)

    # Tamper 1: flip digest
    tampered_digest = copy.deepcopy(h28_res["witness"])
    tampered_digest["witness_sha256"] = ("0" if tampered_digest["witness_sha256"][0] != "0" else "1") + tampered_digest["witness_sha256"][1:]
    v_td = verify_combinatorial_design_witness(tampered_digest)

    # Tamper 2: mutate math entry without updating digest
    tampered_data = copy.deepcopy(sts7_res["witness"])
    tampered_data["blocks"][0][0] = (tampered_data["blocks"][0][0] + 1) % 7
    v_tda = verify_combinatorial_design_witness(tampered_data)

    # Tamper 3: mutate Hadamard entry AND forge valid SHA-256 digest over corrupted matrix!
    forged_h = copy.deepcopy(h28_res["witness"])
    forged_h["matrix"][1][1] = -forged_h["matrix"][1][1]
    forged_h_body = {k: v for k, v in forged_h.items() if k != "witness_sha256"}
    forged_h["witness_sha256"] = _canonical_sha256(forged_h_body)
    v_forged = verify_combinatorial_design_witness(forged_h)

    checks["inv14_independent_witness_verifier_and_tamper_rejection"] = bool(
        all_genuine_pass
        and (not v_td["valid"]) and (not v_td["digest_valid"])
        and (not v_tda["valid"]) and (not v_tda["digest_valid"])
        and (not v_forged["valid"]) and v_forged["digest_valid"] and (not v_forged["math_valid"])
    )

    # Inv 15: Adversarial fuzzer & fail-closed hardening (>= 15 probes)
    adversarial_probes: list[tuple[Any, Any]] = [
        ("bibd_feasibility_and_sts", {"v": 10, "k": 3, "lambda": 1}),
        ("bibd_feasibility_and_sts", {"v": 22, "k": 7, "lambda": 2}),
        ("bibd_feasibility_and_sts", {"v": 10**9, "k": 3, "lambda": 1}),
        ("projective_affine_plane_and_mols", {"q": 6}),
        ("projective_affine_plane_and_mols", {"q": 10}),
        ("projective_affine_plane_and_mols", {"q": 12}),
        ("projective_affine_plane_and_mols", {"q": 101}),
        ("hadamard_matrix_and_code", {"n": 6}),
        ("hadamard_matrix_and_code", {"n": 28, "method": "paley_1"}),
        ("hadamard_matrix_and_code", {"n": 1024}),
        ("hadamard_matrix_and_code", {"matrix": [[1, 1], [1, 1]]}),
        ("latin_rectangle_completion", {"rectangle": [[0, 1, 2], [0, 2, 1]]}),
        ("latin_rectangle_completion", {"rectangle": [[0, 1], [1]]}),
        ("extremal_turan_and_ramsey", {"problem": "turan", "n": float("nan"), "r": 2}),
        ("extremal_turan_and_ramsey", {"problem": "turan", "n": True, "r": 2}),
        ("certify_combinatorial_designs_suite", {"out_path": "../../etc/passwd"}),
        ("nonexistent_action", {}),
        (None, None),
    ]
    probes_rejected = 0
    max_probe_ms = 0.0
    for act, pay in adversarial_probes:
        tp0 = time.perf_counter()
        out_p = dispatch_combinatorial_designs_oracle(act, pay)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        if dt_ms > max_probe_ms:
            max_probe_ms = dt_ms
        json.dumps(out_p, allow_nan=False)
        if out_p.get("ok") is False and isinstance(out_p.get("error"), str):
            probes_rejected += 1
    checks["inv15_adversarial_fuzzer_and_fail_closed_hardening"] = (probes_rejected == len(adversarial_probes))

    # Inv 16: Schema, dual-call & dict-call dispatcher parity, determinism, and owner-sovereign contract
    schema = get_openai_tool_schema()
    d_pair = dispatch_combinatorial_designs_oracle("bibd_feasibility_and_sts", {"v": 9, "k": 3, "lambda": 1})
    d_dict = dispatch_combinatorial_designs_oracle({"action": "bibd_feasibility_and_sts", "v": 9, "k": 3, "lambda": 1})
    d_pair2 = dispatch_combinatorial_designs_oracle("bibd_feasibility_and_sts", {"v": 9, "k": 3, "lambda": 1})
    checks["inv16_schema_dispatcher_determinism_and_sha256_integrity"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and d_pair["ok"] is True
        and _canonical_sha256(d_pair) == _canonical_sha256(d_dict)
        and _canonical_sha256(d_pair) == _canonical_sha256(d_pair2)
        and d_pair["owner_sovereign"]["base_weight_mutation"] == 0.0
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed_cnt = sum(1 for v in checks.values() if v)
    total_cnt = len(checks)
    all_passed = (passed_cnt == total_cnt)

    payload_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": seed,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_cnt,
        "invariants_total": total_cnt,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": {
            "status": "PASS" if all_passed else "FAIL",
            "invariants_ratio": f"{passed_cnt}/{total_cnt}",
            "sts_verified_orders": [7, 9, 13, 15, 19, 21, 25],
            "planes_and_mols_verified_q": [2, 3, 4, 5, 7, 8, 9, 16],
            "hadamard_verified_orders": [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36],
            "ramsey_exact_verified": {"R(3,3)": 6, "R(3,4)": 9, "R(4,4)_lower_bound": 18},
            "adversarial_probes_rejected": f"{probes_rejected}/{len(adversarial_probes)}",
            "adversarial_max_probe_ms": round(max_probe_ms, 3),
            "elapsed_ms": elapsed_ms,
            "base_weight_mutation": 0.0,
        },
    }
    payload_sha256 = _canonical_sha256(payload_doc)

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise CombinatorialDesignError("Invalid out_path.", code="INVALID_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_combinatorial_designs_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-52D — Tool #152: Combinatorial Designs (BIBD, Bose/Skolem STS, "
            "PG/AG Planes, Complete MOLS, Sylvester/Paley Hadamard Matrices & Codes, "
            "Hall/Hopcroft-Karp Latin Completion, Turan/Ramsey Witnesses) Oracle."
        ),
    )
    parser.add_argument("command", nargs="?", choices=("certify", "verify-receipt", "schema", "demo", "run"), default=None)
    parser.add_argument("--certify", action="store_true", help=f"Run 16-invariant certification and write {DEFAULT_CERT_REL_PATH}.")
    parser.add_argument("--out", type=str, default=None, help=f"Output receipt JSON path (default: {DEFAULT_CERT_REL_PATH}).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print COMBINATORIAL_DESIGNS_ORACLE_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification summary without writing to disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification receipt JSON file.",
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
            print(_strict_dumps(_error_response("Missing --action for run command.", code="MISSING_ACTION"), indent=2))
            return 1
        res = dispatch_combinatorial_designs_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_combinatorial_designs_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", code="INVALID_PATH"), indent=2))
            return 1
        cert = certify_combinatorial_designs_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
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
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "CombinatorialDesignError",
    "owner_sovereign_contract",
    "is_prime_exact",
    "prime_factorization",
    "prime_power_decomposition",
    "legendre_symbol",
    "hilbert_symbol",
    "bruck_ryser_chowla_check",
    "is_irreducible_over_fp",
    "find_irreducible_poly",
    "FiniteFieldGF",
    "check_bibd_feasibility",
    "construct_sts_bose",
    "construct_sts_skolem",
    "construct_sts",
    "verify_bibd_incidence",
    "construct_projective_plane",
    "construct_affine_plane",
    "verify_latin_square_matrix",
    "verify_mols_collection",
    "construct_complete_mols",
    "normalize_hadamard_matrix",
    "construct_hadamard_matrix",
    "derive_hadamard_binary_code",
    "hadamard_to_symmetric_bibd_blocks",
    "verify_hadamard_matrix",
    "hopcroft_karp_bipartite_matching",
    "validate_latin_rectangle",
    "complete_latin_rectangle_hall",
    "find_clique_of_size",
    "find_independent_set_of_size",
    "turan_edge_count",
    "construct_turan_graph",
    "construct_ramsey_witness",
    "verify_combinatorial_design_witness",
    "bibd_feasibility_and_sts_action",
    "projective_affine_plane_and_mols_action",
    "hadamard_matrix_and_code_action",
    "latin_rectangle_completion_action",
    "extremal_turan_and_ramsey_action",
    "verify_combinatorial_design_witness_action",
    "COMBINATORIAL_DESIGNS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_combinatorial_designs_steiner_hadamard_and_latin_square_oracle",
    "dispatch_combinatorial_designs_oracle",
    "run_combinatorial_designs_oracle",
    "run_tool",
    "dispatch_tool",
    "execute_tool",
    "verify_certification_receipt",
    "certify_combinatorial_designs_oracle",
    "certify_oracle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
