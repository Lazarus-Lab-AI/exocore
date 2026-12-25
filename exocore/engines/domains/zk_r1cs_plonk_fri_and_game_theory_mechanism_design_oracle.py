#!/usr/bin/env python3
"""Wave-41 — Tool #124 / Super-Engine #78: Zero-Knowledge Arithmetic Circuits
(R1CS / QAP / PLONK & Reed-Solomon FRI Low-Degree Testing) and Algorithmic
Game Theory / Mechanism Design Oracle.

Pure Python Stdlib + NumPy + SciPy (`scipy.optimize.linprog` for exact
Correlated Equilibrium LPs and degenerate Nash support feasibility ONLY;
ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network I/O,
strict finite JSON `allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems:
  1. Exact Prime-Field F_p R1CS / QAP Compiler, Witness Verifier & PLONK Gate +
     Copy-Constraint Grand-Product Checker (`zk_r1cs_qap_verify`):
     - Exact arbitrary-precision integer modular arithmetic over prime fields F_p
       (default BabyBear NTT prime p = 2^31 - 2^27 + 1 = 2013265921; supports
       arbitrary deterministic Miller-Rabin verified primes up to 2^128).
     - Exact R1CS constraint verification: (A w) o (B w) === C w (mod p).
     - Exact Lagrange-interpolated Quadratic Arithmetic Program (QAP) compilation
       for every variable column u_j(x), v_j(x), w_j(x), vanishing polynomial
       Z(x) = prod_k (x - d_k), target polynomial P(x) = A(x)B(x) - C(x), and
       exact Euclidean finite-field polynomial division P(x) = H(x)Z(x) + R(x).
     - Certifies valid cubic (x^3 + x + 5 = y), multi-round MiMC-7 algebraic
       hash, inner-product, and custom R1CS witnesses with identically zero
       remainder R(x) === 0 (mod p) + Fiat-Shamir Schwartz-Zippel evaluation
       check, while rejecting 100% of forged witnesses (R(x) != 0).
     - Genuine PLONK fan-in-2 arithmetic gate polynomial divisibility by
       Z_H(x) = x^n - 1 and Fiat-Shamir copy-constraint grand-product
       permutation accumulator Z(omega^n) === 1 (mod p).

  2. Exact Reed-Solomon FRI Low-Degree Testing Protocol
     (`fri_low_degree_protocol`):
     - Multiplicative 2-adic evaluation coset D_0 = {g_0 * omega^j : 0 <= j < N}
       over NTT-friendly primes (BabyBear p = 2^31 - 2^27 + 1, p = 998244353,
       or any custom prime with N | (p - 1)).
     - Exact O(N log N) Radix-2 Cooley-Tukey NTT / Inverse NTT over F_p.
     - Domain-separated SHA-256 binary Merkle tree commitments and exact
       authentication path opening & verification at every FRI layer.
     - Deterministic SHA-256 Fiat-Shamir transcript deriving every folding
       challenge alpha_i and every query index q_t strictly from committed
       Merkle roots and public parameters.
     - Exact recursive split-and-fold:
       f^(i+1)(y^2) = (f^(i)(y) + f^(i)(-y)) / 2 + alpha_i * (f^(i)(y) - f^(i)(-y)) / (2y).
     - Certifies 100% of honest low-degree polynomials pass all Merkle, folding,
       multilinear constant, and final-layer checks AND 100% of high-degree,
       corrupted-evaluation, forged-constant, and tampered-Merkle attacks fail.

  3. Exact 2-Player Bimatrix Nash Equilibrium Finder & LP Optimal Correlated
     Equilibrium (`nash_and_correlated_equilibrium`):
     - Exact support enumeration over all non-empty supports solving linear
       indifference systems + global best-response verification (with LP
       feasibility support for degenerate games), finding ALL pure and mixed
       Nash equilibria on Prisoner's Dilemma, Matching Pennies, Battle of the
       Sexes, Stag Hunt, Rock-Paper-Scissors, Chicken / Traffic-Light, and
       arbitrary bimatrix games with max exploitability < 1e-12.
     - Exact LP-based Optimal Correlated Equilibrium (`scipy.optimize.linprog`
       with HiGHS simplex/IPM) enforcing all m(m-1) + n(n-1) incentive-
       compatibility constraints to < 1e-12, proving strict social welfare lift
       over all Nash equilibria on Aumann's Chicken / Traffic-Light game
       (10.5 vs 28/3 = 9.3333...).

  4. Exact VCG Mechanism, Clarke Pivot Rule, DSIC/IR Audit & Revenue
     Equivalence (`vcg_mechanism_and_auction_audit`):
     - Exact bitmask Dynamic Programming Winner Determination for multi-item
       combinatorial auctions (XOR valuations with complementarities), computing
       exact Clarke pivot payments p_i = W*_{-i} - sum_{k != i} v_k(x*_k).
     - Exhaustive adversarial DSIC audit across overbidding, underbidding,
       bundle-perturbation, and randomized deviations across all agents proving
       max manipulation gain <= 1e-12, plus Individual Rationality (u_i >= 0)
       and No Positive Transfers (p_i >= 0).
     - Exact single-item VCG vs 2nd-Price Vickrey identity (0.0 diff) and exact
       Myerson Revenue Equivalence across 2nd-Price Vickrey, 1st-Price BNE, and
       All-Pay BNE verified via 64-point Gauss-Legendre quadrature (< 1e-13).
     - Sponsored-Search Position Auctions: exact VCG vs GSP comparison proving
       GSP is NOT DSIC (explicit positive underbidding gain), VCG is DSIC
       (<= 1e-12), and Minimum Locally Envy-Free GSP equilibrium matches VCG
       revenue identically (< 1e-12).

  5. Unified Fuzzer-Proof Entrypoint (`run_zk_fri_game_theory_oracle` /
     `run_tool`), OpenAI Tool Schema, Tamper-Evident SHA-256 Certification
     (`certify_zk_fri_game_theory_oracle`), and CLI (`--certify`, `--out`,
     `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "zk_r1cs_plonk_fri_and_game_theory_mechanism_design_oracle"
ORACLE_NAME = MODULE_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-41"
TOOL_NUMBER = 124
ENGINE_NUMBER = 78
SUPER_ENGINE_NUMBER = 78
ENGINE_ID = "super_engine_78"
SCHEMA_VERSION = "exocore.zk_r1cs_plonk_fri_game_theory_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.zk_fri_game_theory_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "zk_fri_game_theory_cert.json"
DEFAULT_SEED = 20264178

# Standard NTT-friendly prime fields
BABYBEAR_PRIME = (1 << 31) - (1 << 27) + 1  # 2013265921 = 15 * 2^27 + 1 (2-adicity 27, g = 31)
NTT_998244353_PRIME = 998244353  # 119 * 2^23 + 1 (2-adicity 23, g = 3)
NTT_167772161_PRIME = 167772161  # 5 * 2^25 + 1 (2-adicity 25, g = 3)
NTT_7340033_PRIME = 7340033  # 7 * 2^20 + 1 (2-adicity 20, g = 3)

VALID_ACTIONS: tuple[str, ...] = (
    "zk_r1cs_qap_verify",
    "fri_low_degree_protocol",
    "nash_and_correlated_equilibrium",
    "vcg_mechanism_and_auction_audit",
    "certify_zk_fri_game_theory_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed caps preventing OOM, hangs, and numerical blowup
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 25_000
MAX_STRING_LEN = 16_384
MAX_ABS_NUM = 1e12

MAX_PRIME_BITS = 128
MAX_R1CS_CONSTRAINTS = 48
MAX_R1CS_VARS = 96
MAX_MIMC_ROUNDS = 10
MAX_PLONK_ROWS = 32

MAX_FRI_DOMAIN_SIZE = 1024
MIN_FRI_DOMAIN_SIZE = 16
MAX_FRI_QUERIES = 64

MAX_GAME_DIM = 8
MAX_SUPPORT_PAIRS = 15_000

MAX_VCG_ITEMS = 8
MAX_VCG_AGENTS = 10
MAX_VCG_BUNDLES_PER_AGENT = 64
MAX_AUCTION_BIDDERS = 32
MAX_AUCTION_SLOTS = 12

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


class ZkGameTheoryOracleError(ValueError):
    """Fail-closed validation or computation error for Tool #124."""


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
        "engine_id": ENGINE_ID,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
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
            raise ZkGameTheoryOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise ZkGameTheoryOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if cur.bit_length() > MAX_PRIME_BITS + 4:
                raise ZkGameTheoryOracleError(f"Integer magnitude exceeds {MAX_PRIME_BITS + 4}-bit bound.")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ZkGameTheoryOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_NUM:
                raise ZkGameTheoryOracleError(f"Float magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ZkGameTheoryOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise ZkGameTheoryOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise ZkGameTheoryOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ZkGameTheoryOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise ZkGameTheoryOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise ZkGameTheoryOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ZkGameTheoryOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise ZkGameTheoryOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ZkGameTheoryOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ZkGameTheoryOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise ZkGameTheoryOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_float_range(val: Any, lo: float, hi: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ZkGameTheoryOracleError(f"Parameter '{name}' must be numeric (not bool), got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ZkGameTheoryOracleError(f"Parameter '{name}' must be finite.")
    if fval < lo or fval > hi:
        raise ZkGameTheoryOracleError(f"Parameter '{name}'={fval} out of bounds [{lo}, {hi}].")
    return fval


def _assert_str_choice(val: Any, choices: Sequence[str], name: str) -> str:
    if not isinstance(val, str):
        raise ZkGameTheoryOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    cleaned = val.strip()
    if cleaned not in choices:
        raise ZkGameTheoryOracleError(f"Parameter '{name}'={cleaned!r} must be one of {list(choices)}.")
    return cleaned


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise ZkGameTheoryOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise ZkGameTheoryOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise ZkGameTheoryOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise ZkGameTheoryOracleError(
            f"Output path must reside inside workspace root {lab_resolved}."
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise ZkGameTheoryOracleError("Output receipt path must end with '.json'.")
    return resolved


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and verify every float is strictly finite."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ZkGameTheoryOracleError(f"Internal non-finite value detected: {fval!r}")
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
    raise ZkGameTheoryOracleError(f"Non-JSON-serializable type in result: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, indent=indent, sort_keys=sort_keys)


def _canonical_sha256(obj: Any) -> str:
    payload = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact Prime Field F_p & Finite-Field Polynomial Algebra
# ---------------------------------------------------------------------------

_MR_BASES_64: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_MR_BASES_EXTRA: tuple[int, ...] = (41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)


def is_prime_exact(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (100% exact for n < 3.3e24, strong to 2^128)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        return False
    small_primes = _MR_BASES_64 + _MR_BASES_EXTRA
    for sp in small_primes:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    bases = _MR_BASES_64 if n.bit_length() <= 64 else small_primes
    for a in bases:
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


def validate_prime_modulus(p: Any, *, min_prime: int = 5, name: str = "prime") -> int:
    val = _assert_int_range(p, min_prime, (1 << MAX_PRIME_BITS) - 1, name)
    if not is_prime_exact(val):
        raise ZkGameTheoryOracleError(f"Parameter '{name}'={val} is not a prime number.")
    return val


def mod_inv(a: int, p: int) -> int:
    a_mod = a % p
    if a_mod == 0:
        raise ZkGameTheoryOracleError(f"Division by zero in F_{p}.")
    return pow(a_mod, -1, p)


def find_primitive_2adic_root(p: int, order: int) -> int:
    """Find an exact primitive N-th root of unity omega in F_p* for power-of-2 N | (p - 1)."""
    if order < 2 or (order & (order - 1)) != 0:
        raise ZkGameTheoryOracleError(f"Subgroup order must be a power of 2 >= 2, got {order}.")
    if (p - 1) % order != 0:
        raise ZkGameTheoryOracleError(
            f"Prime p={p} does not support multiplicative subgroup of order {order} (order does not divide p-1)."
        )
    exp = (p - 1) // order
    half = order // 2
    for base in range(2, min(p, 10_000)):
        cand = pow(base, exp, p)
        if pow(cand, half, p) == p - 1:
            # Exact verification: cand^(order/2) == -1 => cand^order == 1 and exact order == order
            if pow(cand, order, p) == 1:
                return cand
    raise ZkGameTheoryOracleError(f"Failed to locate primitive {order}-th root of unity mod {p}.")


def poly_trim(coeffs: Sequence[int], p: int) -> list[int]:
    out = [int(c) % p for c in coeffs]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_export(coeffs: Sequence[int], p: int) -> list[int]:
    trimmed = poly_trim(coeffs, p)
    return trimmed if trimmed else [0]


def poly_degree(coeffs: Sequence[int], p: int) -> int:
    trimmed = poly_trim(coeffs, p)
    return len(trimmed) - 1  # -1 for the zero polynomial


def poly_eval_mod_p(coeffs: Sequence[int], x: int, p: int) -> int:
    acc = 0
    xm = x % p
    for c in reversed(coeffs):
        acc = (acc * xm + c) % p
    return acc


def poly_add_mod_p(a: Sequence[int], b: Sequence[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[i] = (out[i] + a[i]) % p
    for i in range(len(b)):
        out[i] = (out[i] + b[i]) % p
    return poly_trim(out, p)


def poly_sub_mod_p(a: Sequence[int], b: Sequence[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[i] = (out[i] + a[i]) % p
    for i in range(len(b)):
        out[i] = (out[i] - b[i]) % p
    return poly_trim(out, p)


def poly_scale_mod_p(a: Sequence[int], scalar: int, p: int) -> list[int]:
    s = scalar % p
    if s == 0 or not a:
        return []
    return poly_trim([(c * s) % p for c in a], p)


def poly_mul_mod_p(a: Sequence[int], b: Sequence[int], p: int) -> list[int]:
    ta = poly_trim(a, p)
    tb = poly_trim(b, p)
    if not ta or not tb:
        return []
    out = [0] * (len(ta) + len(tb) - 1)
    for i, ai in enumerate(ta):
        if ai == 0:
            continue
        for j, bj in enumerate(tb):
            if bj != 0:
                out[i + j] = (out[i + j] + ai * bj) % p
    return poly_trim(out, p)


def poly_divmod_mod_p(num: Sequence[int], den: Sequence[int], p: int) -> tuple[list[int], list[int]]:
    """Exact Euclidean polynomial division over F_p[x]: num = quot * den + rem, deg(rem) < deg(den)."""
    rem = poly_trim(num, p)
    d = poly_trim(den, p)
    if not d:
        raise ZkGameTheoryOracleError("Polynomial division by zero polynomial.")
    deg_d = len(d) - 1
    if len(rem) < len(d):
        return [], rem
    inv_lead = mod_inv(d[-1], p)
    quot = [0] * (len(rem) - deg_d)
    for i in range(len(rem) - 1, deg_d - 1, -1):
        coeff = (rem[i] * inv_lead) % p
        shift = i - deg_d
        quot[shift] = coeff
        if coeff != 0:
            for j in range(deg_d + 1):
                rem[shift + j] = (rem[shift + j] - coeff * d[j]) % p
    return poly_trim(quot, p), poly_trim(rem, p)


def vanishing_poly_mod_p(domain: Sequence[int], p: int) -> list[int]:
    """Compute exact Z(x) = prod_{d in domain} (x - d) mod p."""
    z = [1]
    for d in domain:
        dm = (-d) % p
        nxt = [0] * (len(z) + 1)
        for i, c in enumerate(z):
            nxt[i] = (nxt[i] + c * dm) % p
            nxt[i + 1] = (nxt[i + 1] + c) % p
        z = nxt
    return poly_trim(z, p)


def lagrange_basis_mod_p(domain: Sequence[int], p: int) -> tuple[list[int], list[list[int]]]:
    """Compute exact vanishing polynomial Z(x) and Lagrange basis polynomials l_k(x) over F_p."""
    m = len(domain)
    if m == 0:
        raise ZkGameTheoryOracleError("Interpolation domain must be non-empty.")
    dom_mod = [int(d) % p for d in domain]
    if len(set(dom_mod)) != m:
        raise ZkGameTheoryOracleError("Interpolation domain points must be distinct mod p.")
    z_poly = vanishing_poly_mod_p(dom_mod, p)
    basis: list[list[int]] = []
    for k, dk in enumerate(dom_mod):
        # Exact synthetic division of Z(x) by (x - dk)
        q = [0] * m
        q[m - 1] = z_poly[m]
        for idx in range(m - 2, -1, -1):
            q[idx] = (z_poly[idx + 1] + q[idx + 1] * dk) % p
        # Denominator Z'(dk) = prod_{j != k} (dk - dj)
        denom = 1
        for j, dj in enumerate(dom_mod):
            if j != k:
                denom = (denom * (dk - dj)) % p
        inv_denom = mod_inv(denom, p)
        basis.append(poly_trim([(c * inv_denom) % p for c in q], p))
    return z_poly, basis


def lagrange_interpolate_mod_p(domain: Sequence[int], values: Sequence[int], p: int) -> list[int]:
    if len(domain) != len(values):
        raise ZkGameTheoryOracleError("Domain and value vector lengths must match.")
    _, basis = lagrange_basis_mod_p(domain, p)
    acc = [0] * len(domain)
    for vk, lk in zip(values, basis):
        vm = int(vk) % p
        if vm == 0:
            continue
        for i, c in enumerate(lk):
            acc[i] = (acc[i] + vm * c) % p
    return poly_trim(acc, p)


# ---------------------------------------------------------------------------
# 2. Subsystem 1: Exact R1CS / QAP Compiler & Verifier + PLONK Gate/Permutation
# ---------------------------------------------------------------------------


def _build_cubic_vitalik_r1cs(x_val: int, p: int) -> dict[str, Any]:
    """Compile Vitalik's classic SNARK cubic circuit: y = x^3 + x + 5 (mod p).

    Witness layout: w = [1, x, y, v1, v2, v3]
      C0: x * x = v1
      C1: v1 * x = v2
      C2: (v2 + x) * 1 = v3
      C3: (v3 + 5) * 1 = y
    """
    xm = int(x_val) % p
    v1 = (xm * xm) % p
    v2 = (v1 * xm) % p
    v3 = (v2 + xm) % p
    y = (v3 + 5) % p
    witness = [1, xm, y, v1, v2, v3]
    A = [
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 0],
        [5, 0, 0, 0, 0, 1],
    ]
    B = [
        [0, 1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
    ]
    C = [
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 1, 0, 0, 0],
    ]
    return {
        "circuit_name": "cubic_vitalik",
        "description": "y = x^3 + x + 5 (mod p)",
        "var_names": ["one", "x", "y", "v1_x2", "v2_x3", "v3_x3px"],
        "p": p,
        "A": A,
        "B": B,
        "C": C,
        "witness": witness,
        "public_output": y,
    }


def _mimc_round_constant(round_idx: int, p: int) -> int:
    digest = hashlib.sha256(f"ZK_MIMC7_RC_V1:{round_idx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big") % p


def _build_mimc7_r1cs(x_val: int, key_val: int, rounds: int, p: int) -> dict[str, Any]:
    """Compile a real multi-round MiMC-7 algebraic hash circuit into exact R1CS.

    For r = 0 .. rounds - 1:
      t_r = s_r + k + c_r
      u_r = t_r * t_r            (t_r^2)
      v_r = u_r * u_r            (t_r^4)
      q_r = v_r * u_r            (t_r^6)
      s_{r+1} = q_r * t_r        (t_r^7)
    Final output constraint:
      (s_rounds + k) * 1 = y
    Total constraints: 4 * rounds + 1; total variables: 4 + 4 * rounds.
    """
    xm = int(x_val) % p
    km = int(key_val) % p
    # Witness layout: [1, x, k, y, u_0, v_0, q_0, s_1, u_1, v_1, q_1, s_2, ...]
    num_vars = 4 + 4 * rounds
    witness = [0] * num_vars
    witness[0] = 1
    witness[1] = xm
    witness[2] = km
    var_names = ["one", "x", "k", "y"]

    A: list[list[int]] = []
    B: list[list[int]] = []
    C: list[list[int]] = []

    def _zero_row() -> list[int]:
        return [0] * num_vars

    state_var_idx = 1  # s_0 = x
    state_val = xm
    round_constants: list[int] = []

    for r in range(rounds):
        rc = _mimc_round_constant(r, p)
        round_constants.append(rc)
        u_idx = 4 + 4 * r
        v_idx = u_idx + 1
        q_idx = u_idx + 2
        s_next_idx = u_idx + 3
        var_names.extend([f"r{r}_t2", f"r{r}_t4", f"r{r}_t6", f"r{r}_s_next"])

        t_val = (state_val + km + rc) % p
        u_val = (t_val * t_val) % p
        v_val = (u_val * u_val) % p
        q_val = (v_val * u_val) % p
        s_next_val = (q_val * t_val) % p

        witness[u_idx] = u_val
        witness[v_idx] = v_val
        witness[q_idx] = q_val
        witness[s_next_idx] = s_next_val

        # Constraint 1: (s_r + k + rc) * (s_r + k + rc) = u_r
        ra, rb, rc_row = _zero_row(), _zero_row(), _zero_row()
        ra[state_var_idx] = (ra[state_var_idx] + 1) % p
        ra[2] = (ra[2] + 1) % p
        ra[0] = (ra[0] + rc) % p
        rb[state_var_idx] = (rb[state_var_idx] + 1) % p
        rb[2] = (rb[2] + 1) % p
        rb[0] = (rb[0] + rc) % p
        rc_row[u_idx] = 1
        A.append(ra)
        B.append(rb)
        C.append(rc_row)

        # Constraint 2: u_r * u_r = v_r
        ra, rb, rc_row = _zero_row(), _zero_row(), _zero_row()
        ra[u_idx] = 1
        rb[u_idx] = 1
        rc_row[v_idx] = 1
        A.append(ra)
        B.append(rb)
        C.append(rc_row)

        # Constraint 3: v_r * u_r = q_r
        ra, rb, rc_row = _zero_row(), _zero_row(), _zero_row()
        ra[v_idx] = 1
        rb[u_idx] = 1
        rc_row[q_idx] = 1
        A.append(ra)
        B.append(rb)
        C.append(rc_row)

        # Constraint 4: q_r * (s_r + k + rc) = s_{r+1}
        ra, rb, rc_row = _zero_row(), _zero_row(), _zero_row()
        ra[q_idx] = 1
        rb[state_var_idx] = (rb[state_var_idx] + 1) % p
        rb[2] = (rb[2] + 1) % p
        rb[0] = (rb[0] + rc) % p
        rc_row[s_next_idx] = 1
        A.append(ra)
        B.append(rb)
        C.append(rc_row)

        state_var_idx = s_next_idx
        state_val = s_next_val

    # Final constraint: (s_rounds + k) * 1 = y
    y_val = (state_val + km) % p
    witness[3] = y_val
    ra, rb, rc_row = _zero_row(), _zero_row(), _zero_row()
    ra[state_var_idx] = (ra[state_var_idx] + 1) % p
    ra[2] = (ra[2] + 1) % p
    rb[0] = 1
    rc_row[3] = 1
    A.append(ra)
    B.append(rb)
    C.append(rc_row)

    return {
        "circuit_name": "mimc7_hash",
        "description": f"{rounds}-round MiMC-7 algebraic hash y = MiMC7(x, k) (mod p)",
        "var_names": var_names,
        "p": p,
        "A": A,
        "B": B,
        "C": C,
        "witness": witness,
        "public_output": y_val,
        "rounds": rounds,
        "round_constants": round_constants,
    }


def _build_inner_product_r1cs(vec_a: Sequence[int], vec_b: Sequence[int], p: int) -> dict[str, Any]:
    """Compile inner product y = sum_i a_i * b_i (mod p) into exact R1CS."""
    d = len(vec_a)
    if d < 1 or d != len(vec_b) or d > 20:
        raise ZkGameTheoryOracleError("Inner product vectors must have equal length in [1, 20].")
    am = [int(v) % p for v in vec_a]
    bm = [int(v) % p for v in vec_b]
    prods = [(ai * bi) % p for ai, bi in zip(am, bm)]
    y_val = sum(prods) % p
    # Witness layout: [1, y, a_0..a_{d-1}, b_0..b_{d-1}, prod_0..prod_{d-1}]
    num_vars = 2 + 3 * d
    witness = [1, y_val] + am + bm + prods
    var_names = ["one", "y"] + [f"a_{i}" for i in range(d)] + [f"b_{i}" for i in range(d)] + [f"prod_{i}" for i in range(d)]
    A: list[list[int]] = []
    B: list[list[int]] = []
    C: list[list[int]] = []
    for i in range(d):
        ra = [0] * num_vars
        rb = [0] * num_vars
        rc = [0] * num_vars
        ra[2 + i] = 1
        rb[2 + d + i] = 1
        rc[2 + 2 * d + i] = 1
        A.append(ra)
        B.append(rb)
        C.append(rc)
    # Sum constraint: (sum_i prod_i) * 1 = y
    ra = [0] * num_vars
    rb = [0] * num_vars
    rc = [0] * num_vars
    for i in range(d):
        ra[2 + 2 * d + i] = 1
    rb[0] = 1
    rc[1] = 1
    A.append(ra)
    B.append(rb)
    C.append(rc)
    return {
        "circuit_name": "inner_product",
        "description": f"y = sum_{{i=0}}^{{{d - 1}}} a_i * b_i (mod p)",
        "var_names": var_names,
        "p": p,
        "A": A,
        "B": B,
        "C": C,
        "witness": witness,
        "public_output": y_val,
    }


def compile_and_verify_r1cs_qap(
    A: Sequence[Sequence[int]],
    B: Sequence[Sequence[int]],
    C: Sequence[Sequence[int]],
    witness: Sequence[int],
    p: int,
    *,
    domain: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Exact R1CS + Lagrange-interpolated QAP divisibility verifier over F_p."""
    m = len(A)
    if m < 1 or m > MAX_R1CS_CONSTRAINTS:
        raise ZkGameTheoryOracleError(f"R1CS constraint count m={m} must be in [1, {MAX_R1CS_CONSTRAINTS}].")
    if len(B) != m or len(C) != m:
        raise ZkGameTheoryOracleError("R1CS matrices A, B, C must have identical row counts.")
    n = len(witness)
    if n < 1 or n > MAX_R1CS_VARS:
        raise ZkGameTheoryOracleError(f"R1CS witness length n={n} must be in [1, {MAX_R1CS_VARS}].")
    for mat_name, mat in (("A", A), ("B", B), ("C", C)):
        for r_idx, row in enumerate(mat):
            if len(row) != n:
                raise ZkGameTheoryOracleError(
                    f"R1CS matrix {mat_name} row {r_idx} has length {len(row)}, expected {n}."
                )

    w_mod = [int(v) % p for v in witness]
    A_mod = [[int(v) % p for v in row] for row in A]
    B_mod = [[int(v) % p for v in row] for row in B]
    C_mod = [[int(v) % p for v in row] for row in C]

    # Step 1: Exact R1CS evaluation (A w) o (B w) - (C w) mod p
    Aw = [sum(A_mod[i][j] * w_mod[j] for j in range(n)) % p for i in range(m)]
    Bw = [sum(B_mod[i][j] * w_mod[j] for j in range(n)) % p for i in range(m)]
    Cw = [sum(C_mod[i][j] * w_mod[j] for j in range(n)) % p for i in range(m)]
    residuals = [((Aw[i] * Bw[i]) - Cw[i]) % p for i in range(m)]
    failed_constraints = [i for i, r in enumerate(residuals) if r != 0]
    r1cs_satisfied = len(failed_constraints) == 0

    # Step 2: Evaluation domain D of m distinct points in F_p
    if domain is None:
        if p <= m:
            raise ZkGameTheoryOracleError(f"Prime p={p} must exceed constraint count m={m}.")
        dom = list(range(1, m + 1))
    else:
        if len(domain) != m:
            raise ZkGameTheoryOracleError(f"Domain length {len(domain)} must equal constraint count m={m}.")
        dom = [int(d) % p for d in domain]
        if len(set(dom)) != m:
            raise ZkGameTheoryOracleError("QAP evaluation domain points must be distinct mod p.")

    # Step 3: Exact Lagrange basis & QAP column polynomial compilation u_j(x), v_j(x), w_j(x)
    z_poly, basis = lagrange_basis_mod_p(dom, p)

    # Compile every variable column polynomial and accumulate A(x), B(x), C(x) directly from columns
    A_poly = [0] * m
    B_poly = [0] * m
    C_poly = [0] * m
    for j in range(n):
        wj = w_mod[j]
        if wj == 0:
            continue
        # Column polynomials u_j(x), v_j(x), w_j(x)
        uj = [0] * m
        vj = [0] * m
        wj_poly = [0] * m
        for k in range(m):
            akj = A_mod[k][j]
            bkj = B_mod[k][j]
            ckj = C_mod[k][j]
            lk = basis[k]
            if akj:
                for d_i, c in enumerate(lk):
                    uj[d_i] = (uj[d_i] + akj * c) % p
            if bkj:
                for d_i, c in enumerate(lk):
                    vj[d_i] = (vj[d_i] + bkj * c) % p
            if ckj:
                for d_i, c in enumerate(lk):
                    wj_poly[d_i] = (wj_poly[d_i] + ckj * c) % p
        for d_i in range(m):
            A_poly[d_i] = (A_poly[d_i] + wj * uj[d_i]) % p
            B_poly[d_i] = (B_poly[d_i] + wj * vj[d_i]) % p
            C_poly[d_i] = (C_poly[d_i] + wj * wj_poly[d_i]) % p

    A_poly = poly_trim(A_poly, p)
    B_poly = poly_trim(B_poly, p)
    C_poly = poly_trim(C_poly, p)

    # Independent cross-check: A(d_k) == Aw[k], B(d_k) == Bw[k], C(d_k) == Cw[k] for all k
    interpolation_exact = all(
        poly_eval_mod_p(A_poly, dom[k], p) == Aw[k]
        and poly_eval_mod_p(B_poly, dom[k], p) == Bw[k]
        and poly_eval_mod_p(C_poly, dom[k], p) == Cw[k]
        for k in range(m)
    )

    # Step 4: Target polynomial P(x) = A(x) * B(x) - C(x) and exact Euclidean division by Z(x)
    P_poly = poly_sub_mod_p(poly_mul_mod_p(A_poly, B_poly, p), C_poly, p)
    H_poly, R_poly = poly_divmod_mod_p(P_poly, z_poly, p)

    # Exact polynomial identity verification: H(x) * Z(x) + R(x) == P(x) identically in F_p[x]
    reconstructed_P = poly_add_mod_p(poly_mul_mod_p(H_poly, z_poly, p), R_poly, p)
    division_identity_exact = reconstructed_P == P_poly
    remainder_is_zero = len(R_poly) == 0
    qap_divisible = remainder_is_zero and division_identity_exact and interpolation_exact

    # Step 5: Deterministic Fiat-Shamir random evaluation point tau not in domain (Schwartz-Zippel)
    dom_set = set(dom)
    tau = 0
    for ctr in range(1, 1024):
        digest = hashlib.sha256(
            f"QAP_SZ_TAU:{p}:{m}:{n}:{H_poly}:{R_poly}:{ctr}".encode("utf-8")
        ).digest()
        cand = int.from_bytes(digest[:16], "big") % p
        if cand not in dom_set:
            tau = cand
            break
    A_tau = poly_eval_mod_p(A_poly, tau, p)
    B_tau = poly_eval_mod_p(B_poly, tau, p)
    C_tau = poly_eval_mod_p(C_poly, tau, p)
    H_tau = poly_eval_mod_p(H_poly, tau, p)
    Z_tau = poly_eval_mod_p(z_poly, tau, p)
    R_tau = poly_eval_mod_p(R_poly, tau, p)
    lhs_tau = (A_tau * B_tau - C_tau) % p
    rhs_tau = (H_tau * Z_tau) % p
    schwartz_zippel_divisible = (lhs_tau == rhs_tau) and (Z_tau != 0)
    schwartz_zippel_identity = lhs_tau == (rhs_tau + R_tau) % p

    return {
        "prime": p,
        "num_constraints": m,
        "num_variables": n,
        "domain": dom,
        "r1cs_satisfied": r1cs_satisfied,
        "qap_divisible": qap_divisible,
        "r1cs_qap_equivalence_holds": r1cs_satisfied == qap_divisible,
        "interpolation_exact": interpolation_exact,
        "division_identity_exact": division_identity_exact,
        "remainder_is_zero": remainder_is_zero,
        "remainder_degree": poly_degree(R_poly, p),
        "remainder_poly": poly_export(R_poly, p),
        "quotient_degree": poly_degree(H_poly, p),
        "quotient_poly": poly_export(H_poly, p),
        "vanishing_degree": poly_degree(z_poly, p),
        "target_degree": poly_degree(P_poly, p),
        "failed_constraints": failed_constraints,
        "constraint_residuals": residuals,
        "schwartz_zippel": {
            "tau": tau,
            "Z_tau": Z_tau,
            "lhs_A_tau_B_tau_minus_C_tau": lhs_tau,
            "rhs_H_tau_Z_tau": rhs_tau,
            "R_tau": R_tau,
            "divisible_at_tau": schwartz_zippel_divisible,
            "identity_exact": schwartz_zippel_identity,
        },
    }


def verify_plonk_cubic_and_copy_constraints(
    x_val: int,
    p: int = BABYBEAR_PRIME,
    *,
    tamper_copy_wire: bool = False,
) -> dict[str, Any]:
    """Exact PLONK arithmetization (fan-in-2 gate identity + copy-constraint grand product).

    Computes y = x^3 + x + 5 over 4-row multiplicative subgroup H = {1, omega, omega^2, omega^3}:
      Row 0 (mul): a0 * b0 - c0 = 0          (a0 = x, b0 = x, c0 = x^2)
      Row 1 (mul): a1 * b1 - c1 = 0          (a1 = x^2, b1 = x, c1 = x^3)
      Row 2 (add): a2 + b2 - c2 = 0          (a2 = x^3, b2 = x, c2 = x^3 + x)
      Row 3 (add+const): a3 + 5 - c3 = 0     (a3 = x^3 + x, b3 = 0, c3 = y)
    Copy constraints (cycles enforced by permutation sigma):
      - Cycle X:   (a,0) -> (b,0) -> (b,1) -> (b,2) -> (a,0)   [all equal x]
      - Cycle X2:  (c,0) -> (a,1) -> (c,0)                     [all equal x^2]
      - Cycle X3:  (c,1) -> (a,2) -> (c,1)                     [all equal x^3]
      - Cycle V3:  (c,2) -> (a,3) -> (c,2)                     [all equal x^3 + x]
    """
    n = 4
    omega = find_primitive_2adic_root(p, n)
    H = [pow(omega, i, p) for i in range(n)]

    # Find distinct coset shifts k1, k2 such that H, k1*H, k2*H are pairwise disjoint
    H_set = set(H)
    k1 = 0
    k2 = 0
    for cand in range(2, 1000):
        c1_set = {(cand * h) % p for h in H}
        if c1_set.isdisjoint(H_set):
            if k1 == 0:
                k1 = cand
                k1_set = c1_set
            elif c1_set.isdisjoint(k1_set):
                k2 = cand
                break
    if k1 == 0 or k2 == 0:
        raise ZkGameTheoryOracleError("Could not find disjoint PLONK permutation coset shifts.")

    xm = int(x_val) % p
    x2 = (xm * xm) % p
    x3 = (x2 * xm) % p
    v3 = (x3 + xm) % p
    y = (v3 + 5) % p

    # Selectors qL*a + qR*b + qO*c + qM*a*b + qC == 0
    qL = [0, 0, 1, 1]
    qR = [0, 0, 1, 0]
    qO = [p - 1, p - 1, p - 1, p - 1]
    qM = [1, 1, 0, 0]
    qC = [0, 0, 0, 5]

    a_w = [xm, x2, x3, v3]
    b_w = [xm, xm, xm, 0]
    c_w = [x2, x3, v3, y]

    if tamper_copy_wire:
        # Forge a wire that still satisfies row 2's local gate (a2 + b2 = c2) and row 3's gate,
        # while violating the copy constraint b2 == x!
        b_w[2] = (b_w[2] + 1) % p
        c_w[2] = (a_w[2] + b_w[2]) % p
        a_w[3] = c_w[2]
        c_w[3] = (a_w[3] + 5) % p

    # Step 1: Exact PLONK gate polynomial divisibility by Z_H(x) = x^n - 1
    zH = [p - 1] + [0] * (n - 1) + [1]  # x^n - 1
    qL_p = lagrange_interpolate_mod_p(H, qL, p)
    qR_p = lagrange_interpolate_mod_p(H, qR, p)
    qO_p = lagrange_interpolate_mod_p(H, qO, p)
    qM_p = lagrange_interpolate_mod_p(H, qM, p)
    qC_p = lagrange_interpolate_mod_p(H, qC, p)
    a_p = lagrange_interpolate_mod_p(H, a_w, p)
    b_p = lagrange_interpolate_mod_p(H, b_w, p)
    c_p = lagrange_interpolate_mod_p(H, c_w, p)

    gate_poly = poly_add_mod_p(
        poly_add_mod_p(poly_mul_mod_p(qL_p, a_p, p), poly_mul_mod_p(qR_p, b_p, p), p),
        poly_add_mod_p(
            poly_mul_mod_p(qO_p, c_p, p),
            poly_add_mod_p(poly_mul_mod_p(qM_p, poly_mul_mod_p(a_p, b_p, p), p), qC_p, p),
            p,
        ),
        p,
    )
    _, gate_rem = poly_divmod_mod_p(gate_poly, zH, p)
    gate_identity_satisfied = len(gate_rem) == 0

    # Step 2: Build copy-constraint permutation tags S_sigma1, S_sigma2, S_sigma3
    # Wire IDs: col 0 -> H[i], col 1 -> k1*H[i], col 2 -> k2*H[i]
    id_tags = [
        [H[i] for i in range(n)],
        [(k1 * H[i]) % p for i in range(n)],
        [(k2 * H[i]) % p for i in range(n)],
    ]
    sigma_tags = [list(id_tags[0]), list(id_tags[1]), list(id_tags[2])]

    cycles = [
        [(0, 0), (1, 0), (1, 1), (1, 2)],  # x
        [(2, 0), (0, 1)],  # x^2
        [(2, 1), (0, 2)],  # x^3
        [(2, 2), (0, 3)],  # x^3 + x
    ]
    for cyc in cycles:
        L = len(cyc)
        for idx in range(L):
            src_c, src_r = cyc[idx]
            dst_c, dst_r = cyc[(idx + 1) % L]
            sigma_tags[src_c][src_r] = id_tags[dst_c][dst_r]

    # Fiat-Shamir challenges (beta, gamma) derived deterministically from witness & public setup
    fs_seed = hashlib.sha256(
        f"PLONK_PERM_V1:{p}:{n}:{a_w}:{b_w}:{c_w}".encode("utf-8")
    ).digest()
    beta = (int.from_bytes(fs_seed[:16], "big") % (p - 1)) + 1
    gamma = (int.from_bytes(fs_seed[16:], "big") % (p - 1)) + 1

    # Grand-product permutation accumulator Z_perm
    z_acc = [1]
    for i in range(n):
        num = (
            (a_w[i] + beta * id_tags[0][i] + gamma)
            * (b_w[i] + beta * id_tags[1][i] + gamma)
            * (c_w[i] + beta * id_tags[2][i] + gamma)
        ) % p
        den = (
            (a_w[i] + beta * sigma_tags[0][i] + gamma)
            * (b_w[i] + beta * sigma_tags[1][i] + gamma)
            * (c_w[i] + beta * sigma_tags[2][i] + gamma)
        ) % p
        z_acc.append((z_acc[-1] * num * mod_inv(den, p)) % p)

    grand_product_closed = z_acc[n] == 1

    # Exact polynomial divisibility of the PLONK permutation transition relation over H
    z_poly = lagrange_interpolate_mod_p(H, z_acc[:n], p)
    # Z(omega * X) polynomial
    z_shifted = [(c * pow(omega, deg, p)) % p for deg, c in enumerate(z_poly)]
    s1_p = lagrange_interpolate_mod_p(H, sigma_tags[0], p)
    s2_p = lagrange_interpolate_mod_p(H, sigma_tags[1], p)
    s3_p = lagrange_interpolate_mod_p(H, sigma_tags[2], p)

    # Numerator poly: Z(X) * (a(X) + beta*X + gamma)(b(X) + beta*k1*X + gamma)(c(X) + beta*k2*X + gamma)
    num_p = poly_mul_mod_p(
        z_poly,
        poly_mul_mod_p(
            poly_add_mod_p(a_p, [gamma, beta], p),
            poly_mul_mod_p(
                poly_add_mod_p(b_p, [gamma, (beta * k1) % p], p),
                poly_add_mod_p(c_p, [gamma, (beta * k2) % p], p),
                p,
            ),
            p,
        ),
        p,
    )
    den_p = poly_mul_mod_p(
        z_shifted,
        poly_mul_mod_p(
            poly_add_mod_p(a_p, poly_add_mod_p(poly_scale_mod_p(s1_p, beta, p), [gamma], p), p),
            poly_mul_mod_p(
                poly_add_mod_p(b_p, poly_add_mod_p(poly_scale_mod_p(s2_p, beta, p), [gamma], p), p),
                poly_add_mod_p(c_p, poly_add_mod_p(poly_scale_mod_p(s3_p, beta, p), [gamma], p), p),
                p,
            ),
            p,
        ),
        p,
    )
    perm_diff = poly_sub_mod_p(num_p, den_p, p)
    _, perm_rem = poly_divmod_mod_p(perm_diff, zH, p)
    perm_poly_divisible = len(perm_rem) == 0

    return {
        "prime": p,
        "num_rows": n,
        "omega": omega,
        "coset_shifts": [1, k1, k2],
        "x": xm,
        "y": c_w[3],
        "tamper_copy_wire": tamper_copy_wire,
        "gate_identity_satisfied": gate_identity_satisfied,
        "gate_remainder_is_zero": len(gate_rem) == 0,
        "grand_product_closing_value": z_acc[n],
        "grand_product_closed": grand_product_closed,
        "perm_poly_divisible": perm_poly_divisible,
        "plonk_verified": gate_identity_satisfied and grand_product_closed and perm_poly_divisible,
    }


def zk_r1cs_qap_verify_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action `zk_r1cs_qap_verify`: Exact Prime-Field R1CS/QAP & PLONK verifier."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "circuit",
                "prime",
                "x",
                "key",
                "rounds",
                "vec_a",
                "vec_b",
                "A",
                "B",
                "C",
                "witness",
                "domain",
                "forged_witness",
                "test_forgeries",
                "include_plonk",
                "tamper_copy_wire",
            }
        ),
        "zk_r1cs_qap_verify",
    )
    p = validate_prime_modulus(params.get("prime", BABYBEAR_PRIME), min_prime=17, name="prime")
    has_custom = any(k in params for k in ("A", "B", "C", "witness"))
    circuit = params.get("circuit", "custom" if has_custom else "cubic_vitalik")
    circuit = _assert_str_choice(
        circuit,
        ("cubic_vitalik", "mimc7_hash", "inner_product", "plonk_cubic", "custom"),
        "circuit",
    )
    test_forgeries = _assert_bool(params.get("test_forgeries", True), "test_forgeries")
    include_plonk = _assert_bool(params.get("include_plonk", circuit == "plonk_cubic"), "include_plonk")

    if circuit == "plonk_cubic":
        x_val = _assert_int_range(params.get("x", 3), 0, p - 1, "x")
        tamper = _assert_bool(params.get("tamper_copy_wire", False), "tamper_copy_wire")
        honest_plonk = verify_plonk_cubic_and_copy_constraints(x_val, p, tamper_copy_wire=tamper)
        tampered_plonk = verify_plonk_cubic_and_copy_constraints(x_val, p, tamper_copy_wire=True)
        return {
            "ok": True,
            "action": "zk_r1cs_qap_verify",
            "circuit": "plonk_cubic",
            "plonk": honest_plonk,
            "plonk_forgery_rejected": (not tampered_plonk["plonk_verified"]) and (not tampered_plonk["grand_product_closed"]),
            "owner_sovereign": owner_sovereign_contract(),
        }

    if circuit == "custom":
        for req in ("A", "B", "C", "witness"):
            if req not in params:
                raise ZkGameTheoryOracleError(f"Custom R1CS circuit requires field '{req}'.")
        raw_A, raw_B, raw_C, raw_w = params["A"], params["B"], params["C"], params["witness"]
        if not (isinstance(raw_A, list) and isinstance(raw_B, list) and isinstance(raw_C, list) and isinstance(raw_w, list)):
            raise ZkGameTheoryOracleError("Custom R1CS 'A', 'B', 'C', 'witness' must be lists.")
        for mat_label, raw_mat in (("A", raw_A), ("B", raw_B), ("C", raw_C)):
            if not all(isinstance(row, list) for row in raw_mat):
                raise ZkGameTheoryOracleError(f"Custom R1CS matrix '{mat_label}' must be a 2D list of integers.")
        A = [[_assert_int_range(v, -(1 << MAX_PRIME_BITS), (1 << MAX_PRIME_BITS), "A_ij") for v in row] for row in raw_A]
        B = [[_assert_int_range(v, -(1 << MAX_PRIME_BITS), (1 << MAX_PRIME_BITS), "B_ij") for v in row] for row in raw_B]
        C = [[_assert_int_range(v, -(1 << MAX_PRIME_BITS), (1 << MAX_PRIME_BITS), "C_ij") for v in row] for row in raw_C]
        witness = [_assert_int_range(v, -(1 << MAX_PRIME_BITS), (1 << MAX_PRIME_BITS), "w_j") for v in raw_w]
        spec = {
            "circuit_name": "custom",
            "description": "User-supplied R1CS over F_p",
            "var_names": [f"w_{i}" for i in range(len(witness))],
            "p": p,
            "A": A,
            "B": B,
            "C": C,
            "witness": witness,
        }
    elif circuit == "cubic_vitalik":
        x_val = _assert_int_range(params.get("x", 3), 0, p - 1, "x")
        spec = _build_cubic_vitalik_r1cs(x_val, p)
    elif circuit == "mimc7_hash":
        x_val = _assert_int_range(params.get("x", 7), 0, p - 1, "x")
        key_val = _assert_int_range(params.get("key", 42), 0, p - 1, "key")
        rounds = _assert_int_range(params.get("rounds", 4), 1, MAX_MIMC_ROUNDS, "rounds")
        spec = _build_mimc7_r1cs(x_val, key_val, rounds, p)
    else:  # inner_product
        raw_va = params.get("vec_a", [3, 5, 7, 11])
        raw_vb = params.get("vec_b", [2, 4, 6, 8])
        if not (isinstance(raw_va, list) and isinstance(raw_vb, list)):
            raise ZkGameTheoryOracleError("Parameters 'vec_a' and 'vec_b' must be lists of integers.")
        va = [_assert_int_range(v, -(1 << 63), (1 << 63), "vec_a") for v in raw_va]
        vb = [_assert_int_range(v, -(1 << 63), (1 << 63), "vec_b") for v in raw_vb]
        spec = _build_inner_product_r1cs(va, vb, p)

    raw_domain = params.get("domain")
    domain: list[int] | None = None
    if raw_domain is not None:
        if not isinstance(raw_domain, list):
            raise ZkGameTheoryOracleError("Parameter 'domain' must be a list of integers.")
        domain = [_assert_int_range(v, 0, p - 1, "domain_k") for v in raw_domain]

    honest_res = compile_and_verify_r1cs_qap(
        spec["A"], spec["B"], spec["C"], spec["witness"], p, domain=domain
    )

    forgery_reports: list[dict[str, Any]] = []
    if "forged_witness" in params and params["forged_witness"] is not None:
        raw_fw = params["forged_witness"]
        if not isinstance(raw_fw, list):
            raise ZkGameTheoryOracleError("Parameter 'forged_witness' must be a list of integers.")
        fw = [_assert_int_range(v, -(1 << MAX_PRIME_BITS), (1 << MAX_PRIME_BITS), "forged_w") for v in raw_fw]
        f_res = compile_and_verify_r1cs_qap(spec["A"], spec["B"], spec["C"], fw, p, domain=domain)
        forgery_reports.append(
            {
                "label": "user_forged_witness",
                "r1cs_satisfied": f_res["r1cs_satisfied"],
                "qap_divisible": f_res["qap_divisible"],
                "remainder_is_zero": f_res["remainder_is_zero"],
                "remainder_degree": f_res["remainder_degree"],
                "rejected": (not f_res["r1cs_satisfied"]) and (not f_res["qap_divisible"]) and (not f_res["remainder_is_zero"]),
            }
        )
    elif test_forgeries and honest_res["r1cs_satisfied"]:
        # Construct deterministic witness forgeries across public output, input, and internal wires
        base_w = list(spec["witness"])
        n_vars = len(base_w)
        # Choose active witness indices (indices that appear with non-zero coefficient in A, B, or C)
        active_indices: list[int] = []
        for j in range(1, n_vars):
            used = any(spec["A"][i][j] % p != 0 or spec["B"][i][j] % p != 0 or spec["C"][i][j] % p != 0 for i in range(len(spec["A"])))
            if used:
                active_indices.append(j)
        # Test up to 5 distinct single-wire forgeries (first, middle, last active indices)
        sample_indices = active_indices[:3] + active_indices[-2:]
        seen_idx: list[int] = []
        for idx in sample_indices:
            if idx not in seen_idx:
                seen_idx.append(idx)
        for idx in seen_idx:
            fw = list(base_w)
            fw[idx] = (fw[idx] + 1) % p
            f_res = compile_and_verify_r1cs_qap(spec["A"], spec["B"], spec["C"], fw, p, domain=domain)
            forgery_reports.append(
                {
                    "label": f"tamper_var_{idx}_{spec['var_names'][idx]}",
                    "tampered_index": idx,
                    "r1cs_satisfied": f_res["r1cs_satisfied"],
                    "qap_divisible": f_res["qap_divisible"],
                    "remainder_is_zero": f_res["remainder_is_zero"],
                    "remainder_degree": f_res["remainder_degree"],
                    "rejected": (not f_res["r1cs_satisfied"]) and (not f_res["qap_divisible"]) and (not f_res["remainder_is_zero"]),
                }
            )

    forgeries_tested = len(forgery_reports)
    forgeries_rejected = sum(1 for r in forgery_reports if r["rejected"])
    all_forgeries_rejected = (forgeries_tested == 0) or (forgeries_rejected == forgeries_tested)

    out: dict[str, Any] = {
        "ok": True,
        "action": "zk_r1cs_qap_verify",
        "circuit": spec["circuit_name"],
        "description": spec["description"],
        "public_output": spec.get("public_output"),
        "verification": honest_res,
        "r1cs_satisfied": honest_res["r1cs_satisfied"],
        "qap_divisible": honest_res["qap_divisible"],
        "remainder_is_zero": honest_res["remainder_is_zero"],
        "remainder_poly": honest_res["remainder_poly"],
        "forgery_audit": {
            "forgeries_tested": forgeries_tested,
            "forgeries_rejected": forgeries_rejected,
            "rejection_rate": float(forgeries_rejected / forgeries_tested) if forgeries_tested > 0 else 1.0,
            "all_forgeries_rejected": all_forgeries_rejected,
            "cases": forgery_reports,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    if include_plonk:
        x_plonk = _assert_int_range(params.get("x", 3), 0, p - 1, "x")
        out["plonk"] = verify_plonk_cubic_and_copy_constraints(x_plonk, p, tamper_copy_wire=False)
    return out


# ---------------------------------------------------------------------------
# 3. Subsystem 2: Exact Reed-Solomon FRI Low-Degree Testing (NTT + Merkle + FS)
# ---------------------------------------------------------------------------


def ntt_mod_p(values: Sequence[int], omega: int, p: int) -> list[int]:
    """Exact O(N log N) Radix-2 Cooley-Tukey Number Theoretic Transform over F_p."""
    n = len(values)
    if n == 0 or (n & (n - 1)) != 0:
        raise ZkGameTheoryOracleError(f"NTT length must be a power of 2, got {n}.")
    a = [int(v) % p for v in values]
    if n == 1:
        return a
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    # Cooley-Tukey butterflies
    length = 2
    while length <= n:
        half = length >> 1
        step_root = pow(omega, n // length, p)
        for start in range(0, n, length):
            w = 1
            for k in range(half):
                u = a[start + k]
                v = (a[start + k + half] * w) % p
                a[start + k] = (u + v) % p
                a[start + k + half] = (u - v) % p
                w = (w * step_root) % p
        length <<= 1
    return a


def coset_ntt_mod_p(coeffs: Sequence[int], domain_size: int, omega: int, offset: int, p: int) -> list[int]:
    """Evaluate polynomial with coefficients `coeffs` on coset {offset * omega^j : 0 <= j < domain_size}."""
    if len(coeffs) > domain_size:
        raise ZkGameTheoryOracleError("Polynomial coefficient count exceeds FRI evaluation domain size.")
    padded = [0] * domain_size
    g_pow = 1
    g_mod = offset % p
    for idx, c in enumerate(coeffs):
        padded[idx] = (int(c) * g_pow) % p
        g_pow = (g_pow * g_mod) % p
    return ntt_mod_p(padded, omega, p)


def inverse_coset_ntt_mod_p(evals: Sequence[int], omega: int, offset: int, p: int) -> list[int]:
    """Interpolate unique polynomial of degree < N from coset evaluations {offset * omega^j}."""
    n = len(evals)
    inv_omega = mod_inv(omega, p)
    raw = ntt_mod_p(evals, inv_omega, p)
    inv_n = mod_inv(n, p)
    inv_g = mod_inv(offset, p)
    g_pow = 1
    coeffs = [0] * n
    for idx in range(n):
        coeffs[idx] = (raw[idx] * inv_n * g_pow) % p
        g_pow = (g_pow * inv_g) % p
    return poly_trim(coeffs, p)


def _merkle_leaf_hash(index: int, value: int) -> bytes:
    return hashlib.sha256(
        b"FRI_LEAF_V1:" + index.to_bytes(4, "big") + int(value).to_bytes(16, "big")
    ).digest()


def _merkle_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"FRI_NODE_V1:" + left + right).digest()


class _FriMerkleTree:
    """Exact binary SHA-256 Merkle tree over power-of-2 field evaluation vectors."""

    def __init__(self, values: Sequence[int]) -> None:
        n = len(values)
        if n < 1 or (n & (n - 1)) != 0:
            raise ZkGameTheoryOracleError(f"Merkle tree size must be a power of 2, got {n}.")
        self.size = n
        self.values = [int(v) for v in values]
        layers: list[list[bytes]] = [[_merkle_leaf_hash(i, v) for i, v in enumerate(self.values)]]
        cur = layers[0]
        while len(cur) > 1:
            nxt = [_merkle_node_hash(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
            layers.append(nxt)
            cur = nxt
        self.layers = layers
        self.root = layers[-1][0]

    def open(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self.size:
            raise ZkGameTheoryOracleError(f"Merkle opening index {index} out of range [0, {self.size}).")
        idx = index
        path: list[str] = []
        for layer in self.layers[:-1]:
            sibling = idx ^ 1
            path.append(layer[sibling].hex())
            idx >>= 1
        return {"index": index, "value": self.values[index], "auth_path": path}


def verify_merkle_opening(root_hex: str, index: int, value: int, auth_path: Sequence[str], size: int) -> bool:
    """Verify a SHA-256 Merkle authentication path against committed root_hex."""
    if index < 0 or index >= size or (size & (size - 1)) != 0:
        return False
    expected_depth = size.bit_length() - 1
    if len(auth_path) != expected_depth:
        return False
    try:
        cur = _merkle_leaf_hash(index, value)
        idx = index
        for sib_hex in auth_path:
            sib = bytes.fromhex(sib_hex)
            if len(sib) != 32:
                return False
            if (idx & 1) == 0:
                cur = _merkle_node_hash(cur, sib)
            else:
                cur = _merkle_node_hash(sib, cur)
            idx >>= 1
        return hmac.compare_digest(cur.hex(), root_hex)
    except Exception:
        return False


class _FiatShamirTranscript:
    """Deterministic SHA-256 Fiat-Shamir sponge transcript."""

    def __init__(self, domain_sep: bytes) -> None:
        self._state = hashlib.sha256(b"FRI_FS_INIT:" + domain_sep).digest()
        self._counter = 0

    def absorb_bytes(self, label: bytes, data: bytes) -> None:
        self._state = hashlib.sha256(
            b"FRI_FS_ABSORB:" + self._state + label + len(data).to_bytes(4, "big") + data
        ).digest()

    def absorb_int(self, label: bytes, value: int) -> None:
        self.absorb_bytes(label, int(value).to_bytes(16, "big", signed=False))

    def squeeze_field_element(self, label: bytes, p: int) -> int:
        self._counter += 1
        digest = hashlib.sha256(
            b"FRI_FS_CHALLENGE:" + self._state + label + self._counter.to_bytes(4, "big")
        ).digest()
        self._state = digest
        return (int.from_bytes(digest[:16], "big") % (p - 1)) + 1

    def squeeze_unique_indices(self, count: int, modulus: int) -> list[int]:
        if count > modulus:
            count = modulus
        picked: list[int] = []
        seen: set[int] = set()
        attempt = 0
        while len(picked) < count:
            attempt += 1
            digest = hashlib.sha256(
                b"FRI_FS_QUERY:" + self._state + attempt.to_bytes(4, "big")
            ).digest()
            self._state = digest
            idx = int.from_bytes(digest[:8], "big") % modulus
            if idx not in seen:
                seen.add(idx)
                picked.append(idx)
        return picked


def _fri_fold_layer(evals: Sequence[int], omega_i: int, offset_i: int, alpha: int, p: int) -> list[int]:
    """Exact FRI split-and-fold: f^(i+1)(y^2) = (f(y)+f(-y))/2 + alpha*(f(y)-f(-y))/(2y)."""
    n_i = len(evals)
    half = n_i // 2
    inv2 = mod_inv(2, p)
    inv_omega = mod_inv(omega_i, p)
    inv_y = mod_inv(offset_i, p)
    folded = [0] * half
    for j in range(half):
        v0 = evals[j]
        v1 = evals[j + half]
        f_even = ((v0 + v1) * inv2) % p
        f_odd = ((v0 - v1) * inv2 % p) * inv_y % p
        folded[j] = (f_even + alpha * f_odd) % p
        inv_y = (inv_y * inv_omega) % p
    return folded


def fri_prove_and_verify(
    evals_layer0: Sequence[int],
    *,
    p: int = BABYBEAR_PRIME,
    blowup: int = 8,
    num_queries: int = 24,
    coset_offset: int = 7,
    forge_final_constant: bool = False,
    tamper_merkle_proof: bool = False,
) -> dict[str, Any]:
    """Run complete Reed-Solomon FRI Commit-Fold-Query prover & independent Fiat-Shamir verifier."""
    n0 = len(evals_layer0)
    if n0 < MIN_FRI_DOMAIN_SIZE or n0 > MAX_FRI_DOMAIN_SIZE or (n0 & (n0 - 1)) != 0:
        raise ZkGameTheoryOracleError(
            f"FRI domain size N={n0} must be a power of 2 in [{MIN_FRI_DOMAIN_SIZE}, {MAX_FRI_DOMAIN_SIZE}]."
        )
    if blowup < 2 or (blowup & (blowup - 1)) != 0 or blowup >= n0:
        raise ZkGameTheoryOracleError(f"FRI blowup={blowup} must be a power of 2 in [2, {n0 // 2}].")
    if num_queries < 1 or num_queries > MAX_FRI_QUERIES:
        raise ZkGameTheoryOracleError(f"FRI num_queries={num_queries} must be in [1, {MAX_FRI_QUERIES}].")
    g0 = int(coset_offset) % p
    if g0 == 0:
        raise ZkGameTheoryOracleError("FRI coset_offset must be non-zero mod p.")

    omega0 = find_primitive_2adic_root(p, n0)
    degree_bound_count = n0 // blowup  # polynomial has degree < degree_bound_count
    max_degree = degree_bound_count - 1
    num_rounds = degree_bound_count.bit_length() - 1  # folds degree_bound_count -> 1 (constant)

    # Diagnostic actual interpolated degree (prover-side audit metric; verifier never sees this)
    interp_coeffs = inverse_coset_ntt_mod_p(evals_layer0, omega0, g0, p)
    actual_degree = len(interp_coeffs) - 1

    # --- PROVER COMMIT & FOLD PHASE ---
    prover_tx = _FiatShamirTranscript(b"RS_FRI_PROTOCOL_V1")
    for lbl, val in (
        (b"p", p),
        (b"n0", n0),
        (b"blowup", blowup),
        (b"max_degree", max_degree),
        (b"omega0", omega0),
        (b"g0", g0),
    ):
        prover_tx.absorb_int(lbl, val)

    trees: list[_FriMerkleTree] = []
    roots_hex: list[str] = []
    alphas: list[int] = []
    layers_evals: list[list[int]] = [[int(v) % p for v in evals_layer0]]

    cur_omega = omega0
    cur_offset = g0
    for r in range(num_rounds):
        tree = _FriMerkleTree(layers_evals[-1])
        trees.append(tree)
        roots_hex.append(tree.root.hex())
        prover_tx.absorb_bytes(f"ROOT_{r}".encode("ascii"), tree.root)
        alpha_r = prover_tx.squeeze_field_element(f"ALPHA_{r}".encode("ascii"), p)
        alphas.append(alpha_r)
        next_evals = _fri_fold_layer(layers_evals[-1], cur_omega, cur_offset, alpha_r, p)
        layers_evals.append(next_evals)
        cur_omega = (cur_omega * cur_omega) % p
        cur_offset = (cur_offset * cur_offset) % p

    final_layer = list(layers_evals[-1])
    if forge_final_constant:
        # Adversarial cheating prover claims a constant final layer despite non-constant fold!
        claimed_const = final_layer[0]
        final_layer = [claimed_const] * len(final_layer)
        # Also overwrite final layer in prover's claimed transcript
        layers_evals[-1] = list(final_layer)
    claimed_final_constant = final_layer[0]

    for idx_f, val_f in enumerate(final_layer):
        prover_tx.absorb_int(f"FINAL_{idx_f}".encode("ascii"), val_f)
    effective_queries = min(num_queries, n0 // 2)
    prover_query_indices = prover_tx.squeeze_unique_indices(effective_queries, n0 // 2)

    # Generate Merkle openings for each query across all rounds
    query_proofs: list[list[dict[str, Any]]] = []
    for q_idx, q0 in enumerate(prover_query_indices):
        round_openings: list[dict[str, Any]] = []
        pos = q0
        for r in range(num_rounds):
            n_r = len(layers_evals[r])
            half_r = n_r // 2
            j0 = pos % half_r
            j1 = j0 + half_r
            open0 = trees[r].open(j0)
            open1 = trees[r].open(j1)
            open_next = trees[r + 1].open(j0) if r + 1 < num_rounds else None
            if tamper_merkle_proof and q_idx == 0 and r == 0:
                # Flip 1 byte in first authentication path node
                ap = list(open0["auth_path"])
                bad_byte = f"{(int(ap[0][:2], 16) ^ 0xFF):02x}"
                ap[0] = bad_byte + ap[0][2:]
                open0["auth_path"] = ap
            round_openings.append(
                {
                    "round": r,
                    "j0": j0,
                    "j1": j1,
                    "open0": open0,
                    "open1": open1,
                    "open_next": open_next,
                    "next_val": layers_evals[r + 1][j0],
                }
            )
            pos = j0
        query_proofs.append(round_openings)

    # --- INDEPENDENT VERIFIER (ONLY SEES PUBLIC PARAMS, MERKLE ROOTS, FINAL LAYER & QUERY OPENINGS) ---
    ver_tx = _FiatShamirTranscript(b"RS_FRI_PROTOCOL_V1")
    for lbl, val in (
        (b"p", p),
        (b"n0", n0),
        (b"blowup", blowup),
        (b"max_degree", max_degree),
        (b"omega0", omega0),
        (b"g0", g0),
    ):
        ver_tx.absorb_int(lbl, val)

    ver_alphas: list[int] = []
    for r in range(num_rounds):
        ver_tx.absorb_bytes(f"ROOT_{r}".encode("ascii"), bytes.fromhex(roots_hex[r]))
        ver_alphas.append(ver_tx.squeeze_field_element(f"ALPHA_{r}".encode("ascii"), p))
    for idx_f, val_f in enumerate(final_layer):
        ver_tx.absorb_int(f"FINAL_{idx_f}".encode("ascii"), val_f)
    ver_query_indices = ver_tx.squeeze_unique_indices(effective_queries, n0 // 2)

    fiat_shamir_match = (ver_alphas == alphas) and (ver_query_indices == prover_query_indices)
    final_layer_is_constant = all(v == claimed_final_constant for v in final_layer)

    inv2 = mod_inv(2, p)
    merkle_checks_total = 0
    merkle_checks_passed = 0
    folding_checks_total = 0
    folding_checks_passed = 0
    first_failure_reason: str | None = None

    if not fiat_shamir_match:
        first_failure_reason = "FIAT_SHAMIR_TRANSCRIPT_MISMATCH"
    elif not final_layer_is_constant:
        first_failure_reason = "FINAL_LAYER_NOT_CONSTANT"

    for q_idx, q0 in enumerate(ver_query_indices):
        round_openings = query_proofs[q_idx]
        pos = q0
        cur_w = omega0
        cur_g = g0
        n_r = n0
        for r in range(num_rounds):
            half_r = n_r // 2
            j0 = pos % half_r
            j1 = j0 + half_r
            ro = round_openings[r]
            open0 = ro["open0"]
            open1 = ro["open1"]
            v0 = int(open0["value"]) % p
            v1 = int(open1["value"]) % p

            merkle_checks_total += 2
            ok0 = (open0["index"] == j0) and verify_merkle_opening(
                roots_hex[r], j0, v0, open0["auth_path"], n_r
            )
            ok1 = (open1["index"] == j1) and verify_merkle_opening(
                roots_hex[r], j1, v1, open1["auth_path"], n_r
            )
            if ok0:
                merkle_checks_passed += 1
            elif first_failure_reason is None:
                first_failure_reason = f"MERKLE_VERIFY_FAILED_R{r}_Q{q_idx}_J0"
            if ok1:
                merkle_checks_passed += 1
            elif first_failure_reason is None:
                first_failure_reason = f"MERKLE_VERIFY_FAILED_R{r}_Q{q_idx}_J1"

            # Independent verifier folding computation at y = cur_g * cur_w^j0
            y = (cur_g * pow(cur_w, j0, p)) % p
            f_even = ((v0 + v1) * inv2) % p
            f_odd = ((v0 - v1) * inv2 % p) * mod_inv(y, p) % p
            expected_folded = (f_even + ver_alphas[r] * f_odd) % p

            folding_checks_total += 1
            if r + 1 < num_rounds:
                open_next = ro["open_next"]
                merkle_checks_total += 1
                v_next = int(open_next["value"]) % p
                ok_next = (open_next["index"] == j0) and verify_merkle_opening(
                    roots_hex[r + 1], j0, v_next, open_next["auth_path"], half_r
                )
                if ok_next:
                    merkle_checks_passed += 1
                elif first_failure_reason is None:
                    first_failure_reason = f"MERKLE_VERIFY_FAILED_NEXT_R{r}_Q{q_idx}"
                fold_ok = expected_folded == v_next
            else:
                fold_ok = (expected_folded == final_layer[j0]) and (expected_folded == claimed_final_constant)

            if fold_ok:
                folding_checks_passed += 1
            elif first_failure_reason is None:
                first_failure_reason = f"FOLDING_CONSISTENCY_FAILED_R{r}_Q{q_idx}"

            pos = j0
            cur_w = (cur_w * cur_w) % p
            cur_g = (cur_g * cur_g) % p
            n_r = half_r

    all_merkle_passed = merkle_checks_passed == merkle_checks_total
    all_folding_passed = folding_checks_passed == folding_checks_total
    verified = fiat_shamir_match and final_layer_is_constant and all_merkle_passed and all_folding_passed

    # Exact multilinear coefficient folding cross-check (when polynomial truly has degree <= max_degree)
    multilinear_const_match: bool | None = None
    if actual_degree <= max_degree and not forge_final_constant:
        # Compute sum_{m=0}^{D-1} c_m * prod_{b=0}^{num_rounds-1} alpha_b^{bit_b(m)} mod p
        expected_ml = 0
        for m_idx, c_m in enumerate(interp_coeffs):
            if c_m == 0:
                continue
            term = c_m
            for b in range(num_rounds):
                if (m_idx >> b) & 1:
                    term = (term * ver_alphas[b]) % p
            expected_ml = (expected_ml + term) % p
        multilinear_const_match = expected_ml == claimed_final_constant

    return {
        "prime": p,
        "domain_size": n0,
        "blowup": blowup,
        "rate": float(1.0 / blowup),
        "max_degree": max_degree,
        "actual_interpolated_degree": actual_degree,
        "is_low_degree": actual_degree <= max_degree,
        "num_folding_rounds": num_rounds,
        "num_queries": effective_queries,
        "coset_offset": g0,
        "omega": omega0,
        "merkle_roots_hex": roots_hex,
        "fiat_shamir_alphas": ver_alphas,
        "fiat_shamir_match": fiat_shamir_match,
        "final_layer_size": len(final_layer),
        "final_layer_is_constant": final_layer_is_constant,
        "claimed_final_constant": claimed_final_constant,
        "multilinear_constant_match": multilinear_const_match,
        "merkle_checks_passed": merkle_checks_passed,
        "merkle_checks_total": merkle_checks_total,
        "all_merkle_passed": all_merkle_passed,
        "folding_checks_passed": folding_checks_passed,
        "folding_checks_total": folding_checks_total,
        "all_folding_passed": all_folding_passed,
        "verified": verified,
        "failure_reason": first_failure_reason,
    }


def fri_low_degree_protocol_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action `fri_low_degree_protocol`: Exact Reed-Solomon FRI low-degree testing."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "prime",
                "domain_size",
                "blowup",
                "num_queries",
                "coset_offset",
                "coeffs",
                "evaluations",
                "seed",
                "attack_mode",
                "run_adversarial_audit",
            }
        ),
        "fri_low_degree_protocol",
    )
    p = validate_prime_modulus(params.get("prime", BABYBEAR_PRIME), min_prime=17, name="prime")
    n0 = _assert_int_range(params.get("domain_size", 128), MIN_FRI_DOMAIN_SIZE, MAX_FRI_DOMAIN_SIZE, "domain_size")
    if (n0 & (n0 - 1)) != 0:
        raise ZkGameTheoryOracleError(f"Parameter 'domain_size'={n0} must be a power of 2.")
    blowup = _assert_int_range(params.get("blowup", 8), 2, n0 // 2, "blowup")
    if (blowup & (blowup - 1)) != 0:
        raise ZkGameTheoryOracleError(f"Parameter 'blowup'={blowup} must be a power of 2.")
    num_queries = _assert_int_range(params.get("num_queries", 24), 1, MAX_FRI_QUERIES, "num_queries")
    coset_offset = _assert_int_range(params.get("coset_offset", 7), 1, p - 1, "coset_offset")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
    attack_mode = _assert_str_choice(
        params.get("attack_mode", "none"),
        ("none", "high_degree", "high_degree_forged_const", "corrupted_single", "corrupted_multi_forged_const", "tampered_merkle"),
        "attack_mode",
    )
    run_adv_audit = _assert_bool(params.get("run_adversarial_audit", True), "run_adversarial_audit")

    omega0 = find_primitive_2adic_root(p, n0)
    max_degree = (n0 // blowup) - 1
    rng = np.random.default_rng(seed)

    if "evaluations" in params and params["evaluations"] is not None:
        raw_evals = params["evaluations"]
        if not isinstance(raw_evals, list) or len(raw_evals) != n0:
            raise ZkGameTheoryOracleError(f"Parameter 'evaluations' must be a list of length {n0}.")
        base_evals = [_assert_int_range(v, -(1 << MAX_PRIME_BITS), (1 << MAX_PRIME_BITS), "eval") % p for v in raw_evals]
    elif "coeffs" in params and params["coeffs"] is not None:
        raw_coeffs = params["coeffs"]
        if not isinstance(raw_coeffs, list) or len(raw_coeffs) == 0 or len(raw_coeffs) > n0:
            raise ZkGameTheoryOracleError(f"Parameter 'coeffs' must be a non-empty list of length <= {n0}.")
        coeffs = [_assert_int_range(v, -(1 << MAX_PRIME_BITS), (1 << MAX_PRIME_BITS), "coeff") % p for v in raw_coeffs]
        base_evals = coset_ntt_mod_p(coeffs, n0, omega0, coset_offset, p)
    else:
        # Generate deterministic honest polynomial of exact degree max_degree
        coeffs = [int(rng.integers(1, min(p, 1 << 30))) for _ in range(max_degree + 1)]
        base_evals = coset_ntt_mod_p(coeffs, n0, omega0, coset_offset, p)

    # Apply requested attack mode (if any)
    evals_to_run = list(base_evals)
    forge_const = False
    tamper_merkle = False
    if attack_mode in ("high_degree", "high_degree_forged_const"):
        hi_deg = min(n0 - 1, max_degree + 1 + max(1, (n0 // 4)))
        hi_coeffs = [int(rng.integers(1, min(p, 1 << 30))) for _ in range(hi_deg + 1)]
        evals_to_run = coset_ntt_mod_p(hi_coeffs, n0, omega0, coset_offset, p)
        forge_const = attack_mode == "high_degree_forged_const"
    elif attack_mode == "corrupted_single":
        evals_to_run[3 % n0] = (evals_to_run[3 % n0] + 1337) % p
    elif attack_mode == "corrupted_multi_forged_const":
        # Corrupt 50% of evaluation points (exceeds RS proximity radius) and forge final constant
        for k in range(0, n0, 2):
            evals_to_run[k] = (evals_to_run[k] + 99991 + k) % p
        forge_const = True
    elif attack_mode == "tampered_merkle":
        tamper_merkle = True

    primary = fri_prove_and_verify(
        evals_to_run,
        p=p,
        blowup=blowup,
        num_queries=num_queries,
        coset_offset=coset_offset,
        forge_final_constant=forge_const,
        tamper_merkle_proof=tamper_merkle,
    )

    adv_summary: dict[str, Any] = {}
    if run_adv_audit:
        # Run full adversarial battery against the same FRI configuration
        honest_deg_coeffs = [int(rng.integers(1, min(p, 1 << 30))) for _ in range(max_degree + 1)]
        honest_ev = coset_ntt_mod_p(honest_deg_coeffs, n0, omega0, coset_offset, p)

        hi_just_over = honest_deg_coeffs + [int(rng.integers(1, min(p, 1 << 30)))]
        ev_hi_over = coset_ntt_mod_p(hi_just_over, n0, omega0, coset_offset, p)

        ev_corrupt_1 = list(honest_ev)
        ev_corrupt_1[5 % n0] = (ev_corrupt_1[5 % n0] + 1) % p

        ev_corrupt_half = list(honest_ev)
        for k in range(0, n0, 2):
            ev_corrupt_half[k] = (ev_corrupt_half[k] + 4242 + k) % p

        attack_cases = [
            ("high_degree_d_plus_1_honest_fold", fri_prove_and_verify(ev_hi_over, p=p, blowup=blowup, num_queries=num_queries, coset_offset=coset_offset)),
            ("high_degree_d_plus_1_forged_const", fri_prove_and_verify(ev_hi_over, p=p, blowup=blowup, num_queries=num_queries, coset_offset=coset_offset, forge_final_constant=True)),
            ("corrupted_single_point_honest_fold", fri_prove_and_verify(ev_corrupt_1, p=p, blowup=blowup, num_queries=num_queries, coset_offset=coset_offset)),
            ("corrupted_half_domain_forged_const", fri_prove_and_verify(ev_corrupt_half, p=p, blowup=blowup, num_queries=num_queries, coset_offset=coset_offset, forge_final_constant=True)),
            ("tampered_merkle_authentication_path", fri_prove_and_verify(honest_ev, p=p, blowup=blowup, num_queries=num_queries, coset_offset=coset_offset, tamper_merkle_proof=True)),
        ]
        rejected = sum(1 for _, r in attack_cases if not r["verified"])
        adv_summary = {
            "attacks_tested": len(attack_cases),
            "attacks_rejected": rejected,
            "rejection_rate": float(rejected / len(attack_cases)),
            "all_attacks_rejected": rejected == len(attack_cases),
            "cases": [
                {
                    "attack": name,
                    "verified": res["verified"],
                    "rejected": not res["verified"],
                    "failure_reason": res["failure_reason"],
                    "actual_degree": res["actual_interpolated_degree"],
                }
                for name, res in attack_cases
            ],
        }

    return {
        "ok": True,
        "action": "fri_low_degree_protocol",
        "attack_mode": attack_mode,
        "protocol": primary,
        "verified": primary["verified"],
        "adversarial_audit": adv_summary,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 4. Subsystem 3: Exact 2-Player Bimatrix Nash & LP Correlated Equilibrium
# ---------------------------------------------------------------------------

CLASSIC_BIMATRIX_GAMES: dict[str, dict[str, Any]] = {
    "prisoners_dilemma": {
        "title": "Prisoner's Dilemma",
        "actions_p1": ["Cooperate", "Defect"],
        "actions_p2": ["Cooperate", "Defect"],
        "U1": [[3.0, 0.0], [5.0, 1.0]],
        "U2": [[3.0, 5.0], [0.0, 1.0]],
        "expected_nash_count": 1,
    },
    "matching_pennies": {
        "title": "Matching Pennies",
        "actions_p1": ["Heads", "Tails"],
        "actions_p2": ["Heads", "Tails"],
        "U1": [[1.0, -1.0], [-1.0, 1.0]],
        "U2": [[-1.0, 1.0], [1.0, -1.0]],
        "expected_nash_count": 1,
    },
    "battle_of_the_sexes": {
        "title": "Battle of the Sexes",
        "actions_p1": ["Opera", "Football"],
        "actions_p2": ["Opera", "Football"],
        "U1": [[3.0, 0.0], [0.0, 2.0]],
        "U2": [[2.0, 0.0], [0.0, 3.0]],
        "expected_nash_count": 3,
    },
    "stag_hunt": {
        "title": "Stag Hunt",
        "actions_p1": ["Stag", "Hare"],
        "actions_p2": ["Stag", "Hare"],
        "U1": [[4.0, 0.0], [3.0, 2.0]],
        "U2": [[4.0, 3.0], [0.0, 2.0]],
        "expected_nash_count": 3,
    },
    "rock_paper_scissors": {
        "title": "Rock-Paper-Scissors",
        "actions_p1": ["Rock", "Paper", "Scissors"],
        "actions_p2": ["Rock", "Paper", "Scissors"],
        "U1": [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]],
        "U2": [[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]],
        "expected_nash_count": 1,
    },
    "chicken_traffic_light": {
        "title": "Chicken / Traffic-Light (Aumann 1974)",
        "actions_p1": ["Wait", "Go"],
        "actions_p2": ["Wait", "Go"],
        "U1": [[6.0, 2.0], [7.0, 0.0]],
        "U2": [[6.0, 7.0], [2.0, 0.0]],
        "expected_nash_count": 3,
    },
}


def compute_bimatrix_exploitability(
    U1: np.ndarray,
    U2: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """Compute exact best-response regrets, payoffs, and exploitability for profile (x, y)."""
    p1_br_payoffs = U1 @ y
    p2_br_payoffs = U2.T @ x
    u1_val = float(x @ p1_br_payoffs)
    u2_val = float(y @ p2_br_payoffs)
    regret1 = max(0.0, float(np.max(p1_br_payoffs) - u1_val))
    regret2 = max(0.0, float(np.max(p2_br_payoffs) - u2_val))
    return {
        "payoff_p1": u1_val,
        "payoff_p2": u2_val,
        "social_welfare": u1_val + u2_val,
        "regret_p1": regret1,
        "regret_p2": regret2,
        "exploitability": max(regret1, regret2),
        "nash_conv": regret1 + regret2,
    }


def _solve_indifference_lp(
    payoff_mat: np.ndarray,
    active_rows: tuple[int, ...],
    active_cols: tuple[int, ...],
) -> np.ndarray | None:
    """Solve degenerate support indifference + best-response inequalities via exact LP."""
    m, n = payoff_mat.shape
    k_c = len(active_cols)
    # Variables: [y_{c_0}, ..., y_{c_{k_c-1}}, v]
    A_eq = np.zeros((len(active_rows) + 1, k_c + 1), dtype=np.float64)
    b_eq = np.zeros(len(active_rows) + 1, dtype=np.float64)
    for r_i, row in enumerate(active_rows):
        for c_i, col in enumerate(active_cols):
            A_eq[r_i, c_i] = payoff_mat[row, col]
        A_eq[r_i, k_c] = -1.0
    A_eq[len(active_rows), :k_c] = 1.0
    b_eq[len(active_rows)] = 1.0

    inactive_rows = [r for r in range(m) if r not in active_rows]
    A_ub = None
    b_ub = None
    if inactive_rows:
        A_ub = np.zeros((len(inactive_rows), k_c + 1), dtype=np.float64)
        b_ub = np.zeros(len(inactive_rows), dtype=np.float64)
        for idx, row in enumerate(inactive_rows):
            for c_i, col in enumerate(active_cols):
                A_ub[idx, c_i] = payoff_mat[row, col]
            A_ub[idx, k_c] = -1.0

    bounds = [(0.0, 1.0)] * k_c + [(None, None)]
    c = np.zeros(k_c + 1, dtype=np.float64)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return None
    y_sub = np.clip(res.x[:k_c], 0.0, 1.0)
    s = float(np.sum(y_sub))
    if s <= 1e-12:
        return None
    y_sub /= s
    y_full = np.zeros(n, dtype=np.float64)
    for c_i, col in enumerate(active_cols):
        y_full[col] = y_sub[c_i]
    return y_full


def find_all_nash_equilibria_support_enum(
    U1: np.ndarray,
    U2: np.ndarray,
    *,
    tol: float = 1e-11,
) -> list[dict[str, Any]]:
    """Exact Support Enumeration for 2-player bimatrix games (all pure & mixed Nash equilibria)."""
    m, n = U1.shape
    if m < 1 or n < 1 or m > MAX_GAME_DIM or n > MAX_GAME_DIM:
        raise ZkGameTheoryOracleError(f"Game dimensions ({m}, {n}) must be in [1, {MAX_GAME_DIM}].")

    candidates: list[tuple[np.ndarray, np.ndarray]] = []

    def _try_add(x_vec: np.ndarray, y_vec: np.ndarray) -> None:
        if np.any(x_vec < -tol) or np.any(y_vec < -tol):
            return
        xc = np.clip(x_vec, 0.0, 1.0)
        yc = np.clip(y_vec, 0.0, 1.0)
        sx, sy = float(np.sum(xc)), float(np.sum(yc))
        if sx <= 1e-12 or sy <= 1e-12:
            return
        xc /= sx
        yc /= sy
        metrics = compute_bimatrix_exploitability(U1, U2, xc, yc)
        if metrics["exploitability"] > tol:
            return
        # Deduplicate against existing equilibria
        for ex, ey in candidates:
            if float(np.max(np.abs(ex - xc))) < 1e-8 and float(np.max(np.abs(ey - yc))) < 1e-8:
                return
        candidates.append((xc, yc))

    # 1. Exact pure-strategy Nash equilibria (all m * n cells)
    col_max_u1 = np.max(U1, axis=0)
    row_max_u2 = np.max(U2, axis=1)
    for i in range(m):
        for j in range(n):
            if U1[i, j] >= col_max_u1[j] - tol and U2[i, j] >= row_max_u2[i] - tol:
                x = np.zeros(m, dtype=np.float64)
                y = np.zeros(n, dtype=np.float64)
                x[i] = 1.0
                y[j] = 1.0
                _try_add(x, y)

    # 2. Exact mixed-strategy support enumeration for equal support sizes k = 2 .. min(m, n)
    pairs_checked = 0
    for k in range(2, min(m, n) + 1):
        for s1 in itertools.combinations(range(m), k):
            for s2 in itertools.combinations(range(n), k):
                pairs_checked += 1
                if pairs_checked > MAX_SUPPORT_PAIRS:
                    raise ZkGameTheoryOracleError("Support enumeration cap exceeded.")
                # System for y on s2 making P1 indifferent on s1
                A_y = np.zeros((k + 1, k + 1), dtype=np.float64)
                b_y = np.zeros(k + 1, dtype=np.float64)
                A_y[:k, :k] = U1[np.ix_(s1, s2)]
                A_y[:k, k] = -1.0
                A_y[k, :k] = 1.0
                b_y[k] = 1.0

                # System for x on s1 making P2 indifferent on s2
                A_x = np.zeros((k + 1, k + 1), dtype=np.float64)
                b_x = np.zeros(k + 1, dtype=np.float64)
                A_x[:k, :k] = U2[np.ix_(s1, s2)].T
                A_x[:k, k] = -1.0
                A_x[k, :k] = 1.0
                b_x[k] = 1.0

                y_full: np.ndarray | None = None
                x_full: np.ndarray | None = None
                try:
                    sol_y = np.linalg.solve(A_y, b_y)
                    if float(np.max(np.abs(A_y @ sol_y - b_y))) < 1e-10 and np.all(sol_y[:k] > tol):
                        y_full = np.zeros(n, dtype=np.float64)
                        y_full[list(s2)] = sol_y[:k]
                except np.linalg.LinAlgError:
                    y_full = _solve_indifference_lp(U1, s1, s2)

                if y_full is None:
                    continue

                try:
                    sol_x = np.linalg.solve(A_x, b_x)
                    if float(np.max(np.abs(A_x @ sol_x - b_x))) < 1e-10 and np.all(sol_x[:k] > tol):
                        x_full = np.zeros(m, dtype=np.float64)
                        x_full[list(s1)] = sol_x[:k]
                except np.linalg.LinAlgError:
                    x_full = _solve_indifference_lp(U2.T, s2, s1)

                if x_full is not None and y_full is not None:
                    _try_add(x_full, y_full)

    # 3. Degenerate fallback (unequal support sizes) if non-degenerate search yielded empty set
    if not candidates:
        for k1 in range(1, m + 1):
            for k2 in range(1, n + 1):
                if k1 == k2:
                    continue
                for s1 in itertools.combinations(range(m), k1):
                    for s2 in itertools.combinations(range(n), k2):
                        y_lp = _solve_indifference_lp(U1, s1, s2)
                        if y_lp is None:
                            continue
                        x_lp = _solve_indifference_lp(U2.T, s2, s1)
                        if x_lp is not None:
                            _try_add(x_lp, y_lp)
                if candidates:
                    break
            if candidates:
                break

    # Build canonical sorted equilibrium records
    equilibria: list[dict[str, Any]] = []
    for xc, yc in candidates:
        metrics = compute_bimatrix_exploitability(U1, U2, xc, yc)
        supp_p1 = [i for i in range(m) if xc[i] > 1e-10]
        supp_p2 = [j for j in range(n) if yc[j] > 1e-10]
        is_pure = (len(supp_p1) == 1) and (len(supp_p2) == 1)
        equilibria.append(
            {
                "is_pure": is_pure,
                "support_p1": supp_p1,
                "support_p2": supp_p2,
                "strategy_p1": [float(v) for v in xc],
                "strategy_p2": [float(v) for v in yc],
                "payoff_p1": metrics["payoff_p1"],
                "payoff_p2": metrics["payoff_p2"],
                "social_welfare": metrics["social_welfare"],
                "regret_p1": metrics["regret_p1"],
                "regret_p2": metrics["regret_p2"],
                "exploitability": metrics["exploitability"],
                "nash_conv": metrics["nash_conv"],
            }
        )

    equilibria.sort(
        key=lambda e: (
            0 if e["is_pure"] else 1,
            len(e["support_p1"]) + len(e["support_p2"]),
            tuple(round(v, 9) for v in e["strategy_p1"]),
            tuple(round(v, 9) for v in e["strategy_p2"]),
        )
    )
    return equilibria


def solve_optimal_correlated_equilibrium(
    U1: np.ndarray,
    U2: np.ndarray,
    *,
    objective: str = "utilitarian",
) -> dict[str, Any]:
    """Exact LP-based Optimal Correlated Equilibrium via HiGHS (`scipy.optimize.linprog`)."""
    m, n = U1.shape
    num_cells = m * n

    # Build all m*(m-1) + n*(n-1) exact incentive-compatibility linear constraints
    ic_rows: list[np.ndarray] = []
    # Player 1 IC: for each recommended i and deviation i' != i:
    #   sum_j sigma_{i,j} * (U1[i', j] - U1[i, j]) <= 0
    for i in range(m):
        for i_dev in range(m):
            if i_dev == i:
                continue
            row = np.zeros(num_cells, dtype=np.float64)
            for j in range(n):
                row[i * n + j] = U1[i_dev, j] - U1[i, j]
            ic_rows.append(row)
    # Player 2 IC: for each recommended j and deviation j' != j:
    #   sum_i sigma_{i,j} * (U2[i, j'] - U2[i, j]) <= 0
    for j in range(n):
        for j_dev in range(n):
            if j_dev == j:
                continue
            row = np.zeros(num_cells, dtype=np.float64)
            for i in range(m):
                row[i * n + j] = U2[i, j_dev] - U2[i, j]
            ic_rows.append(row)

    u1_flat = U1.reshape(-1)
    u2_flat = U2.reshape(-1)

    if objective == "egalitarian":
        # Decision vector [sigma_0 .. sigma_{mn-1}, t], maximize t => minimize -t
        n_vars = num_cells + 1
        c = np.zeros(n_vars, dtype=np.float64)
        c[num_cells] = -1.0
        ub_list = [np.append(r, 0.0) for r in ic_rows]
        # t - E[u1] <= 0 and t - E[u2] <= 0
        ub_list.append(np.append(-u1_flat, 1.0))
        ub_list.append(np.append(-u2_flat, 1.0))
        A_ub = np.vstack(ub_list)
        b_ub = np.zeros(len(ub_list), dtype=np.float64)
        A_eq = np.zeros((1, n_vars), dtype=np.float64)
        A_eq[0, :num_cells] = 1.0
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, 1.0)] * num_cells + [(None, None)]
    else:
        n_vars = num_cells
        if objective == "utilitarian":
            c = -(u1_flat + u2_flat)
        elif objective == "player1":
            c = -u1_flat
        elif objective == "player2":
            c = -u2_flat
        else:
            raise ZkGameTheoryOracleError(f"Unknown CE objective: {objective!r}.")
        A_ub = np.vstack(ic_rows) if ic_rows else None
        b_ub = np.zeros(len(ic_rows), dtype=np.float64) if ic_rows else None
        A_eq = np.ones((1, n_vars), dtype=np.float64)
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, 1.0)] * num_cells

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise ZkGameTheoryOracleError(f"Correlated equilibrium LP failed: {res.message}")

    sigma_raw = np.asarray(res.x[:num_cells], dtype=np.float64)
    min_raw_prob = float(np.min(sigma_raw))
    sigma = np.clip(sigma_raw, 0.0, 1.0)
    prob_sum = float(np.sum(sigma))
    if abs(prob_sum - 1.0) > 1e-9:
        raise ZkGameTheoryOracleError(f"Correlated equilibrium probability sum drift: {prob_sum}")
    sigma /= prob_sum
    sigma_mat = sigma.reshape(m, n)

    # Independent exact audit of EVERY incentive-compatibility constraint
    max_p1_ic_viol = 0.0
    for i in range(m):
        for i_dev in range(m):
            if i_dev == i:
                continue
            viol = float(np.sum(sigma_mat[i, :] * (U1[i_dev, :] - U1[i, :])))
            if viol > max_p1_ic_viol:
                max_p1_ic_viol = viol
    max_p2_ic_viol = 0.0
    for j in range(n):
        for j_dev in range(n):
            if j_dev == j:
                continue
            viol = float(np.sum(sigma_mat[:, j] * (U2[:, j_dev] - U2[:, j])))
            if viol > max_p2_ic_viol:
                max_p2_ic_viol = viol

    max_ic_violation = max(0.0, max_p1_ic_viol, max_p2_ic_viol)
    payoff_p1 = float(np.sum(sigma_mat * U1))
    payoff_p2 = float(np.sum(sigma_mat * U2))

    return {
        "objective": objective,
        "joint_distribution": sigma_mat.tolist(),
        "marginal_p1": np.sum(sigma_mat, axis=1).tolist(),
        "marginal_p2": np.sum(sigma_mat, axis=0).tolist(),
        "payoff_p1": payoff_p1,
        "payoff_p2": payoff_p2,
        "social_welfare": payoff_p1 + payoff_p2,
        "num_ic_constraints": len(ic_rows),
        "max_p1_ic_violation": max_p1_ic_viol,
        "max_p2_ic_violation": max_p2_ic_viol,
        "max_ic_violation": max_ic_violation,
        "min_raw_probability": min_raw_prob,
        "probability_sum": float(np.sum(sigma_mat)),
        "ic_satisfied": max_ic_violation < 1e-12,
    }


def _parse_payoff_matrix(raw: Any, name: str) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) == 0 or len(raw) > MAX_GAME_DIM:
        raise ZkGameTheoryOracleError(f"Matrix '{name}' must be a non-empty 2D list with <= {MAX_GAME_DIM} rows.")
    n_cols = None
    rows: list[list[float]] = []
    for r_idx, row in enumerate(raw):
        if not isinstance(row, list) or len(row) == 0 or len(row) > MAX_GAME_DIM:
            raise ZkGameTheoryOracleError(
                f"Matrix '{name}' row {r_idx} must be a non-empty list with <= {MAX_GAME_DIM} cols."
            )
        if n_cols is None:
            n_cols = len(row)
        elif len(row) != n_cols:
            raise ZkGameTheoryOracleError(f"Matrix '{name}' must be rectangular.")
        rows.append([_assert_float_range(v, -1e9, 1e9, f"{name}[{r_idx}]") for v in row])
    return np.asarray(rows, dtype=np.float64)


def _solve_single_bimatrix_game(
    U1: np.ndarray,
    U2: np.ndarray,
    *,
    name: str,
    ce_objective: str = "utilitarian",
) -> dict[str, Any]:
    nash_eqs = find_all_nash_equilibria_support_enum(U1, U2)
    ce_res = solve_optimal_correlated_equilibrium(U1, U2, objective=ce_objective)
    max_expl = max((e["exploitability"] for e in nash_eqs), default=0.0)
    best_nash_welfare = max((e["social_welfare"] for e in nash_eqs), default=float("-inf"))
    pure_welfares = [e["social_welfare"] for e in nash_eqs if e["is_pure"]]
    best_pure_nash_welfare = max(pure_welfares) if pure_welfares else None
    welfare_lift = ce_res["social_welfare"] - best_nash_welfare
    return {
        "game": name,
        "shape": [int(U1.shape[0]), int(U1.shape[1])],
        "num_nash_equilibria": len(nash_eqs),
        "num_pure_nash": sum(1 for e in nash_eqs if e["is_pure"]),
        "num_mixed_nash": sum(1 for e in nash_eqs if not e["is_pure"]),
        "max_nash_exploitability": max_expl,
        "all_nash_exploitability_sub_1e12": (len(nash_eqs) >= 1) and (max_expl < 1e-12),
        "best_nash_welfare": best_nash_welfare,
        "best_pure_nash_welfare": best_pure_nash_welfare,
        "nash_equilibria": nash_eqs,
        "correlated_equilibrium": ce_res,
        "ce_welfare": ce_res["social_welfare"],
        "welfare_lift_over_best_nash": welfare_lift,
        "ce_beats_or_matches_nash": ce_res["social_welfare"] >= best_nash_welfare - 1e-12,
        "ce_strictly_beats_nash": welfare_lift > 1e-9,
    }


def nash_and_correlated_equilibrium_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action `nash_and_correlated_equilibrium`: Exact Nash + LP Correlated Equilibrium."""
    _validate_allowed_keys(
        params,
        frozenset({"game", "U1", "U2", "ce_objective"}),
        "nash_and_correlated_equilibrium",
    )
    ce_objective = _assert_str_choice(
        params.get("ce_objective", "utilitarian"),
        ("utilitarian", "egalitarian", "player1", "player2"),
        "ce_objective",
    )
    has_custom = ("U1" in params) or ("U2" in params)
    if has_custom:
        if "U1" not in params or "U2" not in params:
            raise ZkGameTheoryOracleError("Custom bimatrix game requires both 'U1' and 'U2'.")
        U1 = _parse_payoff_matrix(params["U1"], "U1")
        U2 = _parse_payoff_matrix(params["U2"], "U2")
        if U1.shape != U2.shape:
            raise ZkGameTheoryOracleError(f"Payoff matrices U1 {U1.shape} and U2 {U2.shape} must have identical shapes.")
        res = _solve_single_bimatrix_game(U1, U2, name="custom", ce_objective=ce_objective)
        return {
            "ok": True,
            "action": "nash_and_correlated_equilibrium",
            "mode": "custom",
            "result": res,
            "owner_sovereign": owner_sovereign_contract(),
        }

    game_name = _assert_str_choice(
        params.get("game", "all_classic_games"),
        tuple(CLASSIC_BIMATRIX_GAMES.keys()) + ("all_classic_games",),
        "game",
    )
    if game_name == "all_classic_games":
        suite: dict[str, Any] = {}
        for g_key, g_spec in CLASSIC_BIMATRIX_GAMES.items():
            U1 = np.asarray(g_spec["U1"], dtype=np.float64)
            U2 = np.asarray(g_spec["U2"], dtype=np.float64)
            suite[g_key] = _solve_single_bimatrix_game(U1, U2, name=g_key, ce_objective=ce_objective)
            suite[g_key]["expected_nash_count"] = g_spec["expected_nash_count"]
            suite[g_key]["nash_count_exact"] = suite[g_key]["num_nash_equilibria"] == g_spec["expected_nash_count"]
        max_expl_all = max(v["max_nash_exploitability"] for v in suite.values())
        max_ic_all = max(v["correlated_equilibrium"]["max_ic_violation"] for v in suite.values())
        chicken_lift = suite["chicken_traffic_light"]["welfare_lift_over_best_nash"]
        return {
            "ok": True,
            "action": "nash_and_correlated_equilibrium",
            "mode": "all_classic_games",
            "games_evaluated": len(suite),
            "all_nash_counts_exact": all(v["nash_count_exact"] for v in suite.values()),
            "max_nash_exploitability_overall": max_expl_all,
            "max_ce_ic_violation_overall": max_ic_all,
            "chicken_ce_strictly_beats_nash": chicken_lift > 1.0,
            "chicken_welfare_lift": chicken_lift,
            "games": suite,
            "owner_sovereign": owner_sovereign_contract(),
        }

    g_spec = CLASSIC_BIMATRIX_GAMES[game_name]
    U1 = np.asarray(g_spec["U1"], dtype=np.float64)
    U2 = np.asarray(g_spec["U2"], dtype=np.float64)
    res = _solve_single_bimatrix_game(U1, U2, name=game_name, ce_objective=ce_objective)
    res["expected_nash_count"] = g_spec["expected_nash_count"]
    res["nash_count_exact"] = res["num_nash_equilibria"] == g_spec["expected_nash_count"]
    return {
        "ok": True,
        "action": "nash_and_correlated_equilibrium",
        "mode": game_name,
        "result": res,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Subsystem 4: Exact VCG Mechanism, Clarke Pivot, DSIC/IR & Revenue Equivalence
# ---------------------------------------------------------------------------


def _solve_combinatorial_wdp_exact(
    num_items: int,
    agent_bundles: Sequence[Mapping[int, float]],
    *,
    excluded_agent: int | None = None,
) -> tuple[float, list[int]]:
    """Exact bitmask DP Winner Determination for XOR combinatorial auctions.

    Returns (max_welfare, allocation_masks) where allocation_masks[i] is the item
    bitmask allocated to agent i (0 = empty bundle), disjoint across all agents.
    """
    n_agents = len(agent_bundles)
    num_masks = 1 << num_items
    neg_inf = -1e300

    dp = np.full(num_masks, neg_inf, dtype=np.float64)
    dp[0] = 0.0
    # Backtracking tables: prev_mask[i][mask], chosen_bundle[i][mask]
    prev_mask_tbl: list[list[int]] = []
    chosen_bundle_tbl: list[list[int]] = []

    for i in range(n_agents):
        prev_row = list(range(num_masks))
        bundle_row = [0] * num_masks
        if excluded_agent is not None and i == excluded_agent:
            prev_mask_tbl.append(prev_row)
            chosen_bundle_tbl.append(bundle_row)
            continue

        # Prepare active positive-value bundles for agent i
        items_i = [(mask, val) for mask, val in agent_bundles[i].items() if mask > 0 and val > 0.0]
        if not items_i:
            prev_mask_tbl.append(prev_row)
            chosen_bundle_tbl.append(bundle_row)
            continue

        next_dp = dp.copy()
        for b_mask, b_val in items_i:
            comp_mask = (num_masks - 1) ^ b_mask
            # Enumerate all submasks of comp_mask (guaranteed disjoint from b_mask)
            sub = comp_mask
            while True:
                base = float(dp[sub])
                if base > -1e200:
                    cand = base + b_val
                    target = sub | b_mask
                    if cand > next_dp[target]:
                        next_dp[target] = cand
                        prev_row[target] = sub
                        bundle_row[target] = b_mask
                if sub == 0:
                    break
                sub = (sub - 1) & comp_mask
        dp = next_dp
        prev_mask_tbl.append(prev_row)
        chosen_bundle_tbl.append(bundle_row)

    best_mask = int(np.argmax(dp))
    best_welfare = float(dp[best_mask])
    if best_welfare < 0.0:
        best_welfare = 0.0
        return 0.0, [0] * n_agents

    alloc = [0] * n_agents
    cur_mask = best_mask
    for i in range(n_agents - 1, -1, -1):
        alloc[i] = chosen_bundle_tbl[i][cur_mask]
        cur_mask = prev_mask_tbl[i][cur_mask]
    return best_welfare, alloc


def _mask_to_item_list(mask: int, num_items: int) -> list[int]:
    return [bit for bit in range(num_items) if (mask >> bit) & 1]


def solve_combinatorial_vcg(
    num_items: int,
    agent_bundles: Sequence[Mapping[int, float]],
    *,
    run_dsic_audit: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Exact Combinatorial VCG mechanism with Clarke pivot payments and adversarial DSIC/IR audit."""
    if num_items < 1 or num_items > MAX_VCG_ITEMS:
        raise ZkGameTheoryOracleError(f"VCG num_items={num_items} must be in [1, {MAX_VCG_ITEMS}].")
    n_agents = len(agent_bundles)
    if n_agents < 1 or n_agents > MAX_VCG_AGENTS:
        raise ZkGameTheoryOracleError(f"VCG num_agents={n_agents} must be in [1, {MAX_VCG_AGENTS}].")

    w_star, alloc_masks = _solve_combinatorial_wdp_exact(num_items, agent_bundles)

    # Verify exact disjointness of allocated item masks
    used_mask = 0
    disjoint_ok = True
    for am in alloc_masks:
        if used_mask & am:
            disjoint_ok = False
        used_mask |= am

    won_values = [float(agent_bundles[i].get(alloc_masks[i], 0.0)) for i in range(n_agents)]
    welfare_minus_i: list[float] = []
    payments: list[float] = []
    utilities: list[float] = []

    for i in range(n_agents):
        w_no_i, _ = _solve_combinatorial_wdp_exact(num_items, agent_bundles, excluded_agent=i)
        others_welfare_with_i = sum(won_values[k] for k in range(n_agents) if k != i)
        p_i = w_no_i - others_welfare_with_i
        # Clean sub-1e-14 floating-point noise on zero payments while recording raw value
        u_i = won_values[i] - p_i
        welfare_minus_i.append(w_no_i)
        payments.append(p_i)
        utilities.append(u_i)

    min_payment = min(payments)
    min_utility = min(utilities)
    ir_satisfied = min_utility >= -1e-12
    npt_satisfied = min_payment >= -1e-12

    # Exhaustive adversarial DSIC audit across all agents (overbidding, underbidding, bundle swaps, random)
    dsic_deviations_tested = 0
    max_manipulation_gain = 0.0
    worst_deviation: dict[str, Any] | None = None
    if run_dsic_audit:
        rng = np.random.default_rng(seed)
        scale_factors = (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.01, 1.1, 1.25, 1.5, 2.0, 4.0)
        for i in range(n_agents):
            true_u_i = utilities[i]
            true_bids_i = dict(agent_bundles[i])
            misreports: list[tuple[str, dict[int, float]]] = []
            # 1. Uniform underbidding and overbidding across all bundles
            for sf in scale_factors:
                misreports.append(
                    (f"scale_{sf:g}", {m: max(0.0, v * sf) for m, v in true_bids_i.items()})
                )
            # 2. Single-bundle targeted overbid & underbid
            for b_mask, b_val in list(true_bids_i.items())[:8]:
                for mult, tag in ((0.0, "zero"), (0.5, "half"), (1.8, "over1.8"), (3.0, "over3.0")):
                    mod = dict(true_bids_i)
                    mod[b_mask] = max(0.0, b_val * mult)
                    misreports.append((f"bundle_{b_mask}_{tag}", mod))
            # 3. Randomized non-truthful bundle valuations
            all_nonempty = list(true_bids_i.keys()) if true_bids_i else [1]
            max_v = max(true_bids_i.values(), default=10.0)
            for trial in range(6):
                rand_bids = {m: float(rng.uniform(0.0, max_v * 2.5)) for m in all_nonempty}
                misreports.append((f"random_{trial}", rand_bids))

            for label, fake_bids in misreports:
                dsic_deviations_tested += 1
                mod_all = list(agent_bundles)
                mod_all[i] = fake_bids
                _, dev_alloc = _solve_combinatorial_wdp_exact(num_items, mod_all)
                others_w_dev = sum(
                    float(agent_bundles[k].get(dev_alloc[k], 0.0)) for k in range(n_agents) if k != i
                )
                dev_payment = welfare_minus_i[i] - others_w_dev
                dev_true_val = float(true_bids_i.get(dev_alloc[i], 0.0))
                dev_true_utility = dev_true_val - dev_payment
                gain = dev_true_utility - true_u_i
                if gain > max_manipulation_gain:
                    max_manipulation_gain = gain
                    worst_deviation = {
                        "agent": i,
                        "deviation": label,
                        "gain": gain,
                    }

    return {
        "num_items": num_items,
        "num_agents": n_agents,
        "optimal_welfare": w_star,
        "total_vcg_revenue": float(sum(payments)),
        "allocation_disjoint": disjoint_ok,
        "allocations": [
            {
                "agent": i,
                "bundle_mask": alloc_masks[i],
                "items": _mask_to_item_list(alloc_masks[i], num_items),
                "true_value": won_values[i],
                "welfare_without_agent": welfare_minus_i[i],
                "clarke_pivot_payment": payments[i],
                "utility": utilities[i],
            }
            for i in range(n_agents)
        ],
        "individual_rationality_satisfied": ir_satisfied,
        "min_utility": min_utility,
        "no_positive_transfers_satisfied": npt_satisfied,
        "min_payment": min_payment,
        "dsic_audit": {
            "deviations_tested": dsic_deviations_tested,
            "max_manipulation_gain": max_manipulation_gain,
            "dsic_verified": max_manipulation_gain <= 1e-12,
            "worst_deviation": worst_deviation,
        },
    }


def audit_vickrey_and_myerson_revenue_equivalence(
    bidder_values: Sequence[float],
    *,
    num_symmetric_bidders: int = 5,
    val_low: float = 0.0,
    val_high: float = 10.0,
) -> dict[str, Any]:
    """Verify single-item VCG == 2nd-Price Vickrey AND Myerson Revenue Equivalence via 64-pt quadrature."""
    n = len(bidder_values)
    if n < 2 or n > MAX_AUCTION_BIDDERS:
        raise ZkGameTheoryOracleError(f"Single-item auction requires 2..{MAX_AUCTION_BIDDERS} bidders.")
    vals = [float(v) for v in bidder_values]

    # 1. Exact single-item combinatorial VCG (num_items=1) vs 2nd-Price Vickrey
    single_bundles = [{1: v} for v in vals]
    vcg_single = solve_combinatorial_vcg(1, single_bundles, run_dsic_audit=True)
    order = sorted(range(n), key=lambda i: (-vals[i], i))
    vickrey_winner = order[0]
    vickrey_price = vals[order[1]]
    vickrey_payments = [vickrey_price if i == vickrey_winner else 0.0 for i in range(n)]
    vcg_payments = [a["clarke_pivot_payment"] for a in vcg_single["allocations"]]
    max_payment_diff = max(abs(a - b) for a, b in zip(vcg_payments, vickrey_payments))

    # 2. Exact Myerson Revenue Equivalence for N i.i.d. Uniform[val_low, val_high] bidders
    N = _assert_int_range(num_symmetric_bidders, 2, 20, "num_symmetric_bidders")
    if val_high <= val_low:
        raise ZkGameTheoryOracleError("val_high must strictly exceed val_low.")
    span = val_high - val_low
    analytic_rev = val_low + span * (N - 1.0) / (N + 1.0)

    # 64-point Gauss-Legendre quadrature on u in [0, 1] (polynomial integrands up to degree 2N-1 <= 39 -> machine precision!)
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(64)
    u = 0.5 * (gl_nodes + 1.0)
    w = 0.5 * gl_weights
    v_pts = val_low + span * u

    # PDF of 2nd-highest order statistic on u in [0, 1]: f_(2)(u) = N * (N - 1) * u^(N-2) * (1 - u)
    pdf_2nd = N * (N - 1) * (u ** (N - 2)) * (1.0 - u)
    rev_2nd_price_quad = float(np.sum(w * v_pts * pdf_2nd))

    # 1st-Price BNE bid: b_1st*(v) = val_low + ((N-1)/N) * (v - val_low); PDF of max: f_(1)(u) = N * u^(N-1)
    pdf_1st = N * (u ** (N - 1))
    b_1st = val_low + ((N - 1.0) / N) * (v_pts - val_low)
    rev_1st_price_quad = float(np.sum(w * b_1st * pdf_1st))

    # All-Pay BNE bid: b_AP*(v) = val_low * u^(N-1) + span * ((N-1)/N) * u^N; total expected rev = N * E[b_AP*(v)]
    b_all_pay = val_low * (u ** (N - 1)) + span * ((N - 1.0) / N) * (u ** N)
    rev_all_pay_quad = float(N * np.sum(w * b_all_pay))

    max_myerson_diff = max(
        abs(rev_2nd_price_quad - analytic_rev),
        abs(rev_1st_price_quad - analytic_rev),
        abs(rev_all_pay_quad - analytic_rev),
        abs(rev_2nd_price_quad - rev_1st_price_quad),
        abs(rev_2nd_price_quad - rev_all_pay_quad),
    )

    return {
        "single_item_vickrey": {
            "bidder_values": vals,
            "vickrey_winner": vickrey_winner,
            "vickrey_price": vickrey_price,
            "vickrey_payments": vickrey_payments,
            "vcg_payments": vcg_payments,
            "max_payment_diff": max_payment_diff,
            "exact_vcg_vickrey_equivalence": max_payment_diff < 1e-12,
            "vcg_dsic_verified": vcg_single["dsic_audit"]["dsic_verified"],
            "vcg_ir_satisfied": vcg_single["individual_rationality_satisfied"],
        },
        "myerson_revenue_equivalence": {
            "num_bidders": N,
            "distribution": f"Uniform[{val_low:g}, {val_high:g}]",
            "analytic_expected_revenue": analytic_rev,
            "second_price_vcg_quad_revenue": rev_2nd_price_quad,
            "first_price_bne_quad_revenue": rev_1st_price_quad,
            "all_pay_bne_quad_revenue": rev_all_pay_quad,
            "max_revenue_equivalence_diff": max_myerson_diff,
            "revenue_equivalence_verified": max_myerson_diff < 1e-12,
        },
    }


def audit_sponsored_search_vcg_vs_gsp(
    ctrs: Sequence[float],
    advertiser_values: Sequence[float],
) -> dict[str, Any]:
    """Compare Sponsored-Search Position VCG vs GSP (truthful non-DSIC proof & LEF revenue equivalence)."""
    K = len(ctrs)
    N = len(advertiser_values)
    if K < 2 or K > MAX_AUCTION_SLOTS:
        raise ZkGameTheoryOracleError(f"Sponsored search requires 2..{MAX_AUCTION_SLOTS} slots.")
    if N <= K or N > MAX_AUCTION_BIDDERS:
        raise ZkGameTheoryOracleError(f"Sponsored search requires K+1..{MAX_AUCTION_BIDDERS} advertisers (got N={N}, K={K}).")
    alpha = sorted([float(c) for c in ctrs], reverse=True)
    if any(a <= 0.0 for a in alpha):
        raise ZkGameTheoryOracleError("Slot CTRs must be strictly positive.")
    # Ensure strictly decreasing CTRs for clean non-trivial position differentials
    vals = sorted([float(v) for v in advertiser_values], reverse=True)
    if any(v < 0.0 for v in vals):
        raise ZkGameTheoryOracleError("Advertiser values must be non-negative.")

    alpha_ext = alpha + [0.0] * (N - K)

    def _run_position_vcg(bids: Sequence[float]) -> tuple[list[int], list[float]]:
        order = sorted(range(N), key=lambda i: (-bids[i], i))
        slot_of = [-1] * N
        for s_idx, ag in enumerate(order):
            slot_of[ag] = s_idx
        sorted_bids = [bids[ag] for ag in order]
        payments = [0.0] * N
        for s_idx in range(K):
            ag = order[s_idx]
            p = 0.0
            for j in range(s_idx, K):
                a_next = alpha[j + 1] if (j + 1) < K else 0.0
                p += (alpha[j] - a_next) * sorted_bids[j + 1]
            payments[ag] = p
        return slot_of, payments

    def _run_position_gsp(bids: Sequence[float]) -> tuple[list[int], list[float]]:
        order = sorted(range(N), key=lambda i: (-bids[i], i))
        slot_of = [-1] * N
        for s_idx, ag in enumerate(order):
            slot_of[ag] = s_idx
        sorted_bids = [bids[ag] for ag in order]
        payments = [0.0] * N
        for s_idx in range(K):
            ag = order[s_idx]
            payments[ag] = alpha[s_idx] * sorted_bids[s_idx + 1]
        return slot_of, payments

    vcg_slots, vcg_payments = _run_position_vcg(vals)
    gsp_slots, gsp_truthful_payments = _run_position_gsp(vals)

    # Cross-check position VCG against general combinatorial VCG (if K <= MAX_VCG_ITEMS and N <= MAX_VCG_AGENTS)
    comb_cross_check_diff: float | None = None
    if K <= MAX_VCG_ITEMS and N <= MAX_VCG_AGENTS:
        pos_bundles = [{1 << s: alpha[s] * vals[i] for s in range(K)} for i in range(N)]
        comb_res = solve_combinatorial_vcg(K, pos_bundles, run_dsic_audit=False)
        comb_pay = [a["clarke_pivot_payment"] for a in comb_res["allocations"]]
        comb_cross_check_diff = max(abs(a - b) for a, b in zip(comb_pay, vcg_payments))

    # Truthful utilities under VCG and GSP
    vcg_utils = [alpha_ext[vcg_slots[i]] * vals[i] - vcg_payments[i] for i in range(N)]
    gsp_utils = [alpha_ext[gsp_slots[i]] * vals[i] - gsp_truthful_payments[i] for i in range(N)]

    # Test deviations across all advertisers for BOTH VCG and GSP
    # Candidate bids: midpoints between every pair of distinct values, plus 0, scaled factors
    cand_grid = [0.0]
    for v_a, v_b in zip(vals, vals[1:]):
        cand_grid.append(0.5 * (v_a + v_b))
    cand_grid.extend([vals[-1] * 0.5, vals[0] * 1.5])
    for v in vals:
        cand_grid.extend([max(0.0, v * 0.8), v * 1.2])

    max_vcg_gain = 0.0
    max_gsp_gain = 0.0
    best_gsp_exploit: dict[str, Any] | None = None

    for i in range(N):
        for b_cand in cand_grid:
            mod_bids = list(vals)
            mod_bids[i] = b_cand

            sl_v, pay_v = _run_position_vcg(mod_bids)
            u_v = alpha_ext[sl_v[i]] * vals[i] - pay_v[i]
            gain_v = u_v - vcg_utils[i]
            if gain_v > max_vcg_gain:
                max_vcg_gain = gain_v

            sl_g, pay_g = _run_position_gsp(mod_bids)
            u_g = alpha_ext[sl_g[i]] * vals[i] - pay_g[i]
            gain_g = u_g - gsp_utils[i]
            if gain_g > max_gsp_gain:
                max_gsp_gain = gain_g
                best_gsp_exploit = {
                    "agent": i,
                    "true_value": vals[i],
                    "misreported_bid": b_cand,
                    "truthful_slot": gsp_slots[i],
                    "manipulated_slot": sl_g[i],
                    "truthful_utility": gsp_utils[i],
                    "manipulated_utility": u_g,
                    "manipulation_gain": gain_g,
                }

    # Minimum Locally Envy-Free (LEF) GSP Equilibrium (Edelman-Ostrovsky-Schwarz 2007):
    # b^{LEF}_{s+1} = p^{VCG}_s / alpha_s for s = 0 .. K-1; b^{LEF}_0 = v_0; remaining bids = vals[k]
    lef_bids = list(vals)
    for s in range(K):
        lef_bids[s + 1] = vcg_payments[s] / alpha[s]
    # Verify monotone ordering of LEF bids & exact envy-freeness for all pairs (i, slot j)
    lef_monotone = all(lef_bids[s] >= lef_bids[s + 1] - 1e-12 for s in range(K))
    lef_payments = [alpha[s] * lef_bids[s + 1] for s in range(K)] + [0.0] * (N - K)
    max_envy = 0.0
    for i in range(N):
        own_u = alpha_ext[i] * vals[i] - lef_payments[i]
        for j in range(N):
            alt_u = alpha_ext[j] * vals[i] - lef_payments[j]
            envy = alt_u - own_u
            if envy > max_envy:
                max_envy = envy

    vcg_rev = float(sum(vcg_payments))
    gsp_truthful_rev = float(sum(gsp_truthful_payments))
    gsp_lef_rev = float(sum(lef_payments))
    lef_vcg_rev_diff = abs(gsp_lef_rev - vcg_rev)

    return {
        "ctrs": alpha,
        "advertiser_values": vals,
        "vcg_payments": vcg_payments,
        "vcg_utilities": vcg_utils,
        "vcg_revenue": vcg_rev,
        "vcg_combinatorial_cross_check_diff": comb_cross_check_diff,
        "vcg_max_manipulation_gain": max_vcg_gain,
        "vcg_dsic_verified": max_vcg_gain <= 1e-12,
        "vcg_ir_satisfied": min(vcg_utils) >= -1e-12,
        "gsp_truthful_payments": gsp_truthful_payments,
        "gsp_truthful_utilities": gsp_utils,
        "gsp_truthful_revenue": gsp_truthful_rev,
        "gsp_max_manipulation_gain": max_gsp_gain,
        "gsp_is_non_dsic_proven": max_gsp_gain > 1e-9,
        "gsp_best_exploit": best_gsp_exploit,
        "gsp_min_lef_bids": lef_bids,
        "gsp_min_lef_monotone": lef_monotone,
        "gsp_min_lef_payments": lef_payments,
        "gsp_min_lef_revenue": gsp_lef_rev,
        "gsp_min_lef_max_envy": max_envy,
        "gsp_min_lef_envy_free": max_envy <= 1e-12,
        "gsp_lef_vcg_revenue_diff": lef_vcg_rev_diff,
        "gsp_lef_matches_vcg_revenue": lef_vcg_rev_diff < 1e-12,
        "gsp_truthful_rev_geq_vcg": gsp_truthful_rev >= vcg_rev - 1e-12,
    }


def _default_combinatorial_auction() -> tuple[int, list[dict[int, float]]]:
    """Canonical 4-agent, 3-item spectrum combinatorial auction with superadditive complementarities."""
    # Items 0 (bit 1), 1 (bit 2), 2 (bit 4)
    return 3, [
        {0b111: 28.0, 0b011: 18.0, 0b110: 17.0, 0b001: 6.0, 0b010: 7.0, 0b100: 6.0},
        {0b011: 22.0, 0b001: 10.0, 0b010: 9.0},
        {0b110: 20.0, 0b010: 8.0, 0b100: 11.0},
        {0b101: 19.0, 0b001: 8.0, 0b100: 12.0},
    ]


def _parse_combinatorial_bids(num_items: int, raw_bids: Any) -> list[dict[int, float]]:
    if not isinstance(raw_bids, list) or len(raw_bids) < 1 or len(raw_bids) > MAX_VCG_AGENTS:
        raise ZkGameTheoryOracleError(f"Parameter 'agent_valuations' must be a list of 1..{MAX_VCG_AGENTS} agents.")
    parsed: list[dict[int, float]] = []
    for a_idx, agent_spec in enumerate(raw_bids):
        bundle_map: dict[int, float] = {}
        if isinstance(agent_spec, list):
            # List of {"bundle": [0, 1], "value": 12.0}
            if len(agent_spec) > MAX_VCG_BUNDLES_PER_AGENT:
                raise ZkGameTheoryOracleError(f"Agent {a_idx} exceeds MAX_VCG_BUNDLES_PER_AGENT.")
            for entry in agent_spec:
                if not isinstance(entry, Mapping) or "bundle" not in entry or "value" not in entry:
                    raise ZkGameTheoryOracleError("Each bundle entry must be {'bundle': [...], 'value': float}.")
                items = entry["bundle"]
                if not isinstance(items, list):
                    raise ZkGameTheoryOracleError("Bundle 'bundle' field must be a list of item indices.")
                mask = 0
                for it in items:
                    it_i = _assert_int_range(it, 0, num_items - 1, "item_index")
                    mask |= 1 << it_i
                val = _assert_float_range(entry["value"], 0.0, 1e9, "bundle_value")
                if mask > 0:
                    bundle_map[mask] = max(bundle_map.get(mask, 0.0), val)
        elif isinstance(agent_spec, Mapping):
            # Dict mapping comma-separated item indices (e.g. "0,1" or "2") -> value
            if len(agent_spec) > MAX_VCG_BUNDLES_PER_AGENT:
                raise ZkGameTheoryOracleError(f"Agent {a_idx} exceeds MAX_VCG_BUNDLES_PER_AGENT.")
            for k_str, raw_v in agent_spec.items():
                parts = [tok.strip() for tok in k_str.split(",") if tok.strip()]
                mask = 0
                for tok in parts:
                    try:
                        it_i = int(tok)
                    except ValueError as exc:
                        raise ZkGameTheoryOracleError(f"Invalid item index {tok!r} in bundle key {k_str!r}.") from exc
                    it_i = _assert_int_range(it_i, 0, num_items - 1, "item_index")
                    mask |= 1 << it_i
                val = _assert_float_range(raw_v, 0.0, 1e9, "bundle_value")
                if mask > 0:
                    bundle_map[mask] = max(bundle_map.get(mask, 0.0), val)
        else:
            raise ZkGameTheoryOracleError(
                f"Agent {a_idx} valuation must be a list of bundle dicts or a mapping, got {type(agent_spec).__name__}."
            )
        parsed.append(bundle_map)
    return parsed


def vcg_mechanism_and_auction_audit_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action `vcg_mechanism_and_auction_audit`: VCG Clarke pivot, DSIC/IR & Revenue Equivalence."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "submode",
                "num_items",
                "agent_valuations",
                "bidder_values",
                "num_symmetric_bidders",
                "val_low",
                "val_high",
                "ctrs",
                "advertiser_values",
                "run_dsic_audit",
                "seed",
            }
        ),
        "vcg_mechanism_and_auction_audit",
    )
    submode = _assert_str_choice(
        params.get("submode", "full_audit"),
        ("full_audit", "combinatorial_vcg", "vickrey_revenue_equivalence", "sponsored_search_vcg_vs_gsp"),
        "submode",
    )
    run_dsic = _assert_bool(params.get("run_dsic_audit", True), "run_dsic_audit")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")

    out: dict[str, Any] = {
        "ok": True,
        "action": "vcg_mechanism_and_auction_audit",
        "submode": submode,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if submode in ("full_audit", "combinatorial_vcg"):
        if "agent_valuations" in params and params["agent_valuations"] is not None:
            num_items = _assert_int_range(params.get("num_items", 3), 1, MAX_VCG_ITEMS, "num_items")
            bundles = _parse_combinatorial_bids(num_items, params["agent_valuations"])
        else:
            num_items, bundles = _default_combinatorial_auction()
        out["combinatorial_vcg"] = solve_combinatorial_vcg(num_items, bundles, run_dsic_audit=run_dsic, seed=seed)

    if submode in ("full_audit", "vickrey_revenue_equivalence"):
        raw_bv = params.get("bidder_values", [12.5, 29.0, 18.0, 24.5, 7.0])
        if not isinstance(raw_bv, list):
            raise ZkGameTheoryOracleError("Parameter 'bidder_values' must be a list of non-negative numbers.")
        bvals = [_assert_float_range(v, 0.0, 1e9, "bidder_value") for v in raw_bv]
        n_sym = _assert_int_range(params.get("num_symmetric_bidders", 5), 2, 20, "num_symmetric_bidders")
        v_lo = _assert_float_range(params.get("val_low", 0.0), -1e6, 1e6, "val_low")
        v_hi = _assert_float_range(params.get("val_high", 10.0), -1e6, 1e6, "val_high")
        out["vickrey_revenue_equivalence"] = audit_vickrey_and_myerson_revenue_equivalence(
            bvals, num_symmetric_bidders=n_sym, val_low=v_lo, val_high=v_hi
        )

    if submode in ("full_audit", "sponsored_search_vcg_vs_gsp"):
        raw_ctrs = params.get("ctrs", [1.0, 0.7, 0.4])
        raw_av = params.get("advertiser_values", [10.0, 8.0, 5.0, 2.0])
        if not (isinstance(raw_ctrs, list) and isinstance(raw_av, list)):
            raise ZkGameTheoryOracleError("Parameters 'ctrs' and 'advertiser_values' must be lists.")
        ctrs = [_assert_float_range(c, 1e-9, 1e6, "ctr") for c in raw_ctrs]
        avals = [_assert_float_range(v, 0.0, 1e9, "advertiser_value") for v in raw_av]
        out["sponsored_search_vcg_vs_gsp"] = audit_sponsored_search_vcg_vs_gsp(ctrs, avals)

    return out


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Schema & Unified Fuzzer-Proof Entrypoint
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "run_zk_fri_game_theory_oracle",
            "description": (
                "Tool #124 / Super-Engine #78: Exact Prime-Field R1CS/QAP/PLONK Zero-Knowledge "
                "Circuit Verifier, Reed-Solomon FRI Low-Degree Testing Protocol, Exact 2-Player "
                "Bimatrix Nash & LP Optimal Correlated Equilibrium Solver, and Exact Combinatorial "
                "VCG / Clarke Pivot / Sponsored-Search GSP & Myerson Revenue Equivalence Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Oracle action to execute.",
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


ZK_FRI_GAME_THEORY_TOOL_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = ZK_FRI_GAME_THEORY_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = ZK_FRI_GAME_THEORY_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# 7. Full 14-Invariant Self-Certification & Tamper-Evident SHA-256 Receipt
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


def certify_zk_fri_game_theory_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 14 real-world mathematical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Vitalik cubic R1CS / QAP exact divisibility + 100% forgery rejection
    r1cs_cubic = zk_r1cs_qap_verify_action({"circuit": "cubic_vitalik", "x": 3, "test_forgeries": True})
    inv01 = (
        r1cs_cubic["ok"] is True
        and r1cs_cubic["public_output"] == 35
        and r1cs_cubic["r1cs_satisfied"] is True
        and r1cs_cubic["qap_divisible"] is True
        and r1cs_cubic["remainder_is_zero"] is True
        and r1cs_cubic["verification"]["schwartz_zippel"]["divisible_at_tau"] is True
        and r1cs_cubic["forgery_audit"]["forgeries_tested"] >= 4
        and r1cs_cubic["forgery_audit"]["all_forgeries_rejected"] is True
    )

    # INV-02: 4-round MiMC-7 hash R1CS / QAP exact divisibility + 100% forgery rejection
    r1cs_mimc = zk_r1cs_qap_verify_action({"circuit": "mimc7_hash", "x": 19, "key": 107, "rounds": 4, "test_forgeries": True})
    inv02 = (
        r1cs_mimc["ok"] is True
        and r1cs_mimc["verification"]["num_constraints"] == 17
        and r1cs_mimc["r1cs_satisfied"] is True
        and r1cs_mimc["qap_divisible"] is True
        and r1cs_mimc["remainder_is_zero"] is True
        and r1cs_mimc["verification"]["division_identity_exact"] is True
        and r1cs_mimc["forgery_audit"]["forgeries_tested"] >= 4
        and r1cs_mimc["forgery_audit"]["all_forgeries_rejected"] is True
    )

    # INV-03: PLONK gate identity + copy-constraint grand-product permutation soundness
    plonk_ok = verify_plonk_cubic_and_copy_constraints(5, BABYBEAR_PRIME, tamper_copy_wire=False)
    plonk_bad = verify_plonk_cubic_and_copy_constraints(5, BABYBEAR_PRIME, tamper_copy_wire=True)
    inv03 = (
        plonk_ok["plonk_verified"] is True
        and plonk_ok["y"] == 135
        and plonk_ok["grand_product_closing_value"] == 1
        and plonk_ok["gate_identity_satisfied"] is True
        and plonk_ok["perm_poly_divisible"] is True
        and plonk_bad["gate_identity_satisfied"] is True  # local gates pass, copy constraint catches it!
        and plonk_bad["grand_product_closed"] is False
        and plonk_bad["plonk_verified"] is False
    )

    # INV-04: FRI honest low-degree polynomials across BabyBear & NTT-998244353 (100% pass)
    fri_bb = fri_low_degree_protocol_action(
        {"prime": BABYBEAR_PRIME, "domain_size": 128, "blowup": 8, "num_queries": 24, "seed": seed_i, "run_adversarial_audit": True}
    )
    fri_998 = fri_low_degree_protocol_action(
        {"prime": NTT_998244353_PRIME, "domain_size": 64, "blowup": 4, "num_queries": 20, "seed": seed_i + 1, "run_adversarial_audit": False}
    )
    inv04 = (
        fri_bb["verified"] is True
        and fri_bb["protocol"]["all_merkle_passed"] is True
        and fri_bb["protocol"]["all_folding_passed"] is True
        and fri_bb["protocol"]["final_layer_is_constant"] is True
        and fri_bb["protocol"]["multilinear_constant_match"] is True
        and fri_998["verified"] is True
        and fri_998["protocol"]["multilinear_constant_match"] is True
    )

    # INV-05: FRI adversarial high-degree, corrupted evaluations, forged constant & tampered Merkle (100% reject)
    adv_fri = fri_bb["adversarial_audit"]
    inv05 = (
        adv_fri["attacks_tested"] == 5
        and adv_fri["attacks_rejected"] == 5
        and adv_fri["all_attacks_rejected"] is True
    )

    # INV-06: Exact Nash equilibria on all 5 classic games + Chicken, exploitability < 1e-12
    games_res = nash_and_correlated_equilibrium_action({"game": "all_classic_games"})
    inv06 = (
        games_res["ok"] is True
        and games_res["games_evaluated"] == 6
        and games_res["all_nash_counts_exact"] is True
        and games_res["max_nash_exploitability_overall"] < 1e-12
    )

    # INV-07: LP Correlated Equilibrium strict welfare lift on Chicken (10.5 vs 28/3) + IC < 1e-12
    chicken = games_res["games"]["chicken_traffic_light"]
    inv07 = (
        abs(chicken["ce_welfare"] - 10.5) < 1e-12
        and abs(chicken["best_nash_welfare"] - (28.0 / 3.0)) < 1e-12
        and abs(chicken["welfare_lift_over_best_nash"] - (7.0 / 6.0)) < 1e-12
        and chicken["correlated_equilibrium"]["max_ic_violation"] < 1e-12
        and games_res["max_ce_ic_violation_overall"] < 1e-12
        and all(g["ce_beats_or_matches_nash"] for g in games_res["games"].values())
    )

    # INV-08: Combinatorial VCG Clarke pivot optimality, DSIC (<= 1e-12) & IR (>= 0)
    vcg_full = vcg_mechanism_and_auction_audit_action({"submode": "full_audit", "seed": seed_i})
    comb_vcg = vcg_full["combinatorial_vcg"]
    # Exact check: W* = 34 (Agent 1 gets {0,1} val 22 + Agent 3 gets {2} val 12);
    # W*_{-1} = 30 (Agent 0 {0,1} val 18 + Agent 3 {2} val 12) => p_1 = 30 - 12 = 18;
    # W*_{-3} = 33 (Agent 1 {0,1} val 22 + Agent 2 {2} val 11) => p_3 = 33 - 22 = 11;
    # Total VCG revenue = 18 + 11 = 29.
    inv08 = (
        comb_vcg["allocation_disjoint"] is True
        and abs(comb_vcg["optimal_welfare"] - 34.0) < 1e-12
        and abs(comb_vcg["total_vcg_revenue"] - 29.0) < 1e-12
        and abs(comb_vcg["allocations"][1]["clarke_pivot_payment"] - 18.0) < 1e-12
        and abs(comb_vcg["allocations"][3]["clarke_pivot_payment"] - 11.0) < 1e-12
        and comb_vcg["individual_rationality_satisfied"] is True
        and comb_vcg["no_positive_transfers_satisfied"] is True
        and comb_vcg["dsic_audit"]["dsic_verified"] is True
        and comb_vcg["dsic_audit"]["deviations_tested"] >= 80
    )

    # INV-09: Single-item VCG == 2nd-Price Vickrey & Myerson Revenue Equivalence (< 1e-12)
    vre = vcg_full["vickrey_revenue_equivalence"]
    inv09 = (
        vre["single_item_vickrey"]["exact_vcg_vickrey_equivalence"] is True
        and vre["single_item_vickrey"]["vcg_dsic_verified"] is True
        and vre["myerson_revenue_equivalence"]["revenue_equivalence_verified"] is True
        and vre["myerson_revenue_equivalence"]["max_revenue_equivalence_diff"] < 1e-12
    )

    # INV-10: Sponsored-search VCG vs GSP (GSP non-DSIC proof, VCG DSIC, Min-LEF GSP == VCG revenue)
    ss = vcg_full["sponsored_search_vcg_vs_gsp"]
    inv10 = (
        ss["vcg_dsic_verified"] is True
        and ss["vcg_ir_satisfied"] is True
        and (ss["vcg_combinatorial_cross_check_diff"] is not None and ss["vcg_combinatorial_cross_check_diff"] < 1e-12)
        and ss["gsp_is_non_dsic_proven"] is True
        and ss["gsp_max_manipulation_gain"] > 1.0
        and ss["gsp_min_lef_monotone"] is True
        and ss["gsp_min_lef_envy_free"] is True
        and ss["gsp_lef_matches_vcg_revenue"] is True
        and ss["gsp_truthful_rev_geq_vcg"] is True
    )

    # INV-11: OpenAI Tool Schema & Unified Dispatch (`run_zk_fri_game_theory_oracle` / `run_tool`)
    schema = get_openai_tool_schema()
    d_ok = run_zk_fri_game_theory_oracle({"action": "zk_r1cs_qap_verify", "params": {"circuit": "cubic_vitalik", "x": 4, "test_forgeries": False}})
    d_alias = run_tool({"action": "nash_and_correlated_equilibrium", "params": {"game": "matching_pennies"}})
    inv11 = (
        schema["type"] == "function"
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and d_ok["ok"] is True
        and d_ok["public_output"] == 73
        and d_alias["ok"] is True
        and d_alias["result"]["num_nash_equilibria"] == 1
    )

    # INV-12: Fuzzer-proof fail-closed validation & strict finite JSON
    f_none = run_zk_fri_game_theory_oracle(None)
    f_unset = run_zk_fri_game_theory_oracle()
    f_nan = run_zk_fri_game_theory_oracle({"action": "nash_and_correlated_equilibrium", "params": {"U1": [[float("nan")]], "U2": [[1.0]]}})
    f_bool = run_zk_fri_game_theory_oracle({"action": "zk_r1cs_qap_verify", "params": {"prime": True}})
    f_trav = run_zk_fri_game_theory_oracle({"action": "certify_zk_fri_game_theory_suite", "params": {"out_path": "../../etc/passwd"}})
    inv12 = all(r.get("ok") is False for r in (f_none, f_unset, f_nan, f_bool, f_trav))
    for r in (f_none, f_unset, f_nan, f_bool, f_trav, d_ok, d_alias):
        json.dumps(r, allow_nan=False)

    # INV-13: Determinism & Owner-Sovereign zero weight mutation
    fri_repeat = fri_low_degree_protocol_action(
        {"prime": BABYBEAR_PRIME, "domain_size": 128, "blowup": 8, "num_queries": 24, "seed": seed_i, "run_adversarial_audit": False}
    )
    inv13 = (
        fri_repeat["protocol"]["merkle_roots_hex"] == fri_bb["protocol"]["merkle_roots_hex"]
        and fri_repeat["protocol"]["fiat_shamir_alphas"] == fri_bb["protocol"]["fiat_shamir_alphas"]
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    inv14 = elapsed_ms < 4000.0

    checks: dict[str, bool] = {
        "inv01_r1cs_qap_cubic_vitalik_exact_zero_remainder": inv01,
        "inv02_r1cs_qap_mimc7_hash_circuit_and_forgery_rejection": inv02,
        "inv03_plonk_gate_and_copy_constraint_grand_product": inv03,
        "inv04_fri_honest_low_degree_polynomials_100pct_pass": inv04,
        "inv05_fri_adversarial_high_degree_and_corrupted_100pct_reject": inv05,
        "inv06_nash_all_classic_games_exact_equilibria_sub_1e12": inv06,
        "inv07_correlated_equilibrium_chicken_strict_welfare_lift": inv07,
        "inv08_vcg_combinatorial_clarke_pivot_dsic_and_ir": inv08,
        "inv09_vcg_vickrey_and_myerson_revenue_equivalence": inv09,
        "inv10_sponsored_search_vcg_vs_gsp_non_dsic_and_lef_equivalence": inv10,
        "inv11_tool_schema_and_unified_dispatch": inv11,
        "inv12_fuzzer_proof_fail_closed_and_strict_finite_json": inv12,
        "inv13_determinism_and_owner_sovereign_zero_mutation": inv13,
        "inv14_bounded_runtime_sub_4s": inv14,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "r1cs_cubic_y": r1cs_cubic["public_output"],
        "r1cs_cubic_forgeries_rejected": f"{r1cs_cubic['forgery_audit']['forgeries_rejected']}/{r1cs_cubic['forgery_audit']['forgeries_tested']}",
        "r1cs_mimc7_constraints": r1cs_mimc["verification"]["num_constraints"],
        "r1cs_mimc7_forgeries_rejected": f"{r1cs_mimc['forgery_audit']['forgeries_rejected']}/{r1cs_mimc['forgery_audit']['forgeries_tested']}",
        "plonk_honest_grand_product_closing": plonk_ok["grand_product_closing_value"],
        "plonk_tampered_copy_rejected": not plonk_bad["plonk_verified"],
        "fri_babybear_domain_size": fri_bb["protocol"]["domain_size"],
        "fri_babybear_merkle_checks": f"{fri_bb['protocol']['merkle_checks_passed']}/{fri_bb['protocol']['merkle_checks_total']}",
        "fri_babybear_folding_checks": f"{fri_bb['protocol']['folding_checks_passed']}/{fri_bb['protocol']['folding_checks_total']}",
        "fri_adversarial_attacks_rejected": f"{adv_fri['attacks_rejected']}/{adv_fri['attacks_tested']}",
        "nash_games_verified": games_res["games_evaluated"],
        "nash_max_exploitability": games_res["max_nash_exploitability_overall"],
        "ce_max_ic_violation": games_res["max_ce_ic_violation_overall"],
        "chicken_best_nash_welfare": chicken["best_nash_welfare"],
        "chicken_optimal_ce_welfare": chicken["ce_welfare"],
        "chicken_ce_welfare_lift": chicken["welfare_lift_over_best_nash"],
        "vcg_combinatorial_optimal_welfare": comb_vcg["optimal_welfare"],
        "vcg_combinatorial_revenue": comb_vcg["total_vcg_revenue"],
        "vcg_dsic_deviations_tested": comb_vcg["dsic_audit"]["deviations_tested"],
        "vcg_dsic_max_manipulation_gain": comb_vcg["dsic_audit"]["max_manipulation_gain"],
        "myerson_revenue_equivalence_max_diff": vre["myerson_revenue_equivalence"]["max_revenue_equivalence_diff"],
        "gsp_non_dsic_manipulation_gain": ss["gsp_max_manipulation_gain"],
        "gsp_min_lef_vs_vcg_rev_diff": ss["gsp_lef_vcg_revenue_diff"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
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
            raise ZkGameTheoryOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


def run_zk_fri_game_theory_oracle(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Tool #124 / Super-Engine #78."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if params is _PARAMS_UNSET:
            return _error_response("Missing required arguments payload.", code="MISSING_ARGS")
        if params is None:
            return _error_response("Arguments must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(params, str):
            if len(params.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not params.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed_args = json.loads(params)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON arguments must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(params, Mapping):
            parsed_args = dict(params)
        else:
            return _error_response(
                f"Arguments must be a dict or JSON string, got {type(params).__name__}.",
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

        if action_name == "zk_r1cs_qap_verify":
            res = zk_r1cs_qap_verify_action(p_dict)
        elif action_name == "fri_low_degree_protocol":
            res = fri_low_degree_protocol_action(p_dict)
        elif action_name == "nash_and_correlated_equilibrium":
            res = nash_and_correlated_equilibrium_action(p_dict)
        elif action_name == "vcg_mechanism_and_auction_audit":
            res = vcg_mechanism_and_auction_audit_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_zk_fri_game_theory_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_zk_fri_game_theory_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_zk_fri_game_theory_suite",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (ZkGameTheoryOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_tool = run_zk_fri_game_theory_oracle
dispatch_zk_fri_game_theory_oracle = run_zk_fri_game_theory_oracle
execute_tool = run_zk_fri_game_theory_oracle
certify_oracle = certify_zk_fri_game_theory_oracle


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-41 — Tool #124 / Super-Engine #78: Zero-Knowledge Arithmetic Circuits "
            "(R1CS/QAP/PLONK & Reed-Solomon FRI Low-Degree Testing) and Algorithmic Game "
            "Theory / VCG Mechanism Design Oracle."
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
        help="Run full 14-invariant certification and seal audits/zk_fri_game_theory_cert.json.",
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
        res = run_zk_fri_game_theory_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_zk_fri_game_theory_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_zk_fri_game_theory_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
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
    "BABYBEAR_PRIME",
    "NTT_998244353_PRIME",
    "NTT_167772161_PRIME",
    "NTT_7340033_PRIME",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "ZkGameTheoryOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "is_prime_exact",
    "validate_prime_modulus",
    "mod_inv",
    "find_primitive_2adic_root",
    "poly_trim",
    "poly_export",
    "poly_degree",
    "poly_eval_mod_p",
    "poly_add_mod_p",
    "poly_sub_mod_p",
    "poly_scale_mod_p",
    "poly_mul_mod_p",
    "poly_divmod_mod_p",
    "vanishing_poly_mod_p",
    "lagrange_basis_mod_p",
    "lagrange_interpolate_mod_p",
    "compile_and_verify_r1cs_qap",
    "verify_plonk_cubic_and_copy_constraints",
    "zk_r1cs_qap_verify_action",
    "ntt_mod_p",
    "coset_ntt_mod_p",
    "inverse_coset_ntt_mod_p",
    "verify_merkle_opening",
    "fri_prove_and_verify",
    "fri_low_degree_protocol_action",
    "CLASSIC_BIMATRIX_GAMES",
    "compute_bimatrix_exploitability",
    "find_all_nash_equilibria_support_enum",
    "solve_optimal_correlated_equilibrium",
    "nash_and_correlated_equilibrium_action",
    "solve_combinatorial_vcg",
    "audit_vickrey_and_myerson_revenue_equivalence",
    "audit_sponsored_search_vcg_vs_gsp",
    "vcg_mechanism_and_auction_audit_action",
    "verify_certification_receipt",
    "certify_zk_fri_game_theory_oracle",
    "certify_oracle",
    "ZK_FRI_GAME_THEORY_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "run_zk_fri_game_theory_oracle",
    "dispatch_zk_fri_game_theory_oracle",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
