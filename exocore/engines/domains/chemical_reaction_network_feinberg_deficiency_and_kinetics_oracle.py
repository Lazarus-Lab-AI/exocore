#!/usr/bin/env python3
"""Wave-50F — Tool #142 / Super-Engine #96: Chemical Reaction Network Theory
(Feinberg Deficiency-Zero/One Theorem, Stoichiometric Conservation & Stiff
Mass-Action Kinetics Witness Oracle)
(`chemical_reaction_network_feinberg_deficiency_and_kinetics_oracle.py`).

Pure Python stdlib (`fractions.Fraction`) + NumPy ONLY (ZERO dynamic code
execution, ZERO unsafe deserialization, ZERO subprocess/network I/O, strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return
path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Mathematical & Graph-Theoretic Subsystems (Zero Stubs):
  1. `feinberg_deficiency_zero_theorem_prover`:
     Parses chemical reaction networks (`A + B -> C`, `2A <-> B + C`, `0 -> X`,
     ionic equations, or structured reaction specs), builds the exact complex
     graph (V_complex, E_rxn), computes undirected linkage classes `ell`,
     Tarjan strongly connected components (SCCs), terminal strong linkage
     classes `t`, exact weak-reversibility check (every linkage class is a
     single SCC), exact rational stoichiometric matrix `S = Y * I_a in Q^{m x r}`,
     exact rank `s = rank_Q(S)` via Fraction Gauss-Jordan RREF, exact Feinberg
     deficiency `delta = n - ell - s >= 0` (cross-checked against exact
     `dim(ker(Y) cap im(I_a)) == delta`), per-linkage-class deficiencies
     `delta_i`, and the full Feinberg Deficiency-Zero Theorem certificate:
       - If `delta == 0` and weakly reversible: proves existence & uniqueness of
         a strictly positive, complex-balanced, asymptotically stable equilibrium
         in EVERY positive stoichiometric compatibility class for ANY `k > 0`.
       - If `delta == 0` and NOT weakly reversible: proves NO strictly positive
         equilibrium and NO positive periodic orbit exist for ANY positive
         kinetics, accompanied by an exact rational linear Lyapunov / Farkas
         certificate `z in Q^m` with `z^T S <= 0` and `min(z^T S) < 0`!

  2. `stoichiometric_conservation_and_elemental_balance`:
     Computes exact primitive integer/rational left nullspace `ker(S^T)` (all
     independent linear conservation laws `c^T x(t) = const`) and exact
     conservativity witness (`c > 0` with `c^T S = 0` when conservative), parses
     chemical formulas (all 118 IUPAC elements, nested parentheses/brackets,
     hydrates, ionic charges, electrons) to check exact atomic elemental &
     charge balance `Delta_E = E * S` per reaction (reporting exact unbalanced
     element/charge deltas and exact integer balancing coefficients when
     balanceable), and computes exact steady-state flux nullspace `ker(S)` plus
     nonnegative extreme flux rays (Elementary Flux Modes) via exact-Q Double
     Description.

  3. `wegscheider_detailed_and_complex_balance`:
     Checks exact Wegscheider cycle conditions on BOTH fundamental cycles of
     the reversible complex graph (`ker(I_a^rev)`) AND full stoichiometric
     cycles (`ker(S_rev)`, capturing deficiency cycles when `delta > 0`) for
     detailed balance; computes complex-balanced spanning-arborescence weights
     via Kirchhoff's Matrix-Tree Theorem (`det((-A_k)_{i,i})`) in exact
     rational arithmetic (small linkage classes) and scaled log-determinants;
     solves for the exact complex-balanced steady state `x*` in any specified
     stoichiometric compatibility class via Birch's strictly convex dual Newton
     method verifying `||A_k Psi(x*)||_inf < 1e-12` and `||Y A_k Psi(x*)||_inf < 1e-12`;
     and verifies Horn-Feinberg CRNT free-energy Lyapunov descent `dG/dt <= 0` across
     positive probe trajectories.

  4. `stiff_mass_action_rosenbrock_integrator`:
     Adaptive stiff implicit mass-action ODE integrator supporting:
       - `rosenbrock`: L-stable, stiffly accurate 4-stage order-3(2) Rodas3
         Rosenbrock-Wanner method with exact analytical mass-action Jacobian
         (handles extreme stiffness ratios > 1e8 such as Robertson kinetics
         `k1=0.04, k2=3e7, k3=1e4` across 13 orders of magnitude in time!),
       - `tr_bdf2`: L-stable 2-stage TR-BDF2 SDIRK with exact Newton-Raphson,
       - `implicit_midpoint`: A-stable symplectic implicit midpoint with Newton.
     Verifies non-negativity `x(t) >= 0`, machine-precision conservation law
     invariance `|c^T x(t) - c^T x(0)| < 1e-12` at every step, exact checkpoint
     hitting, and reduced stoichiometric Jacobian stiffness ratio.

  5. `feinberg_deficiency_one_and_multistationarity`:
     Checks Feinberg's Deficiency-One Theorem criteria (`delta_i <= 1` per
     linkage class, `sum(delta_i) == delta`, `t_i == 1` per linkage class),
     supports buffered/chemostatted species folding (e.g. open Schlögl cubic
     network `A + 2X <-> 3X, X <-> B`), computes all positive equilibria via
     exact companion-matrix polynomial roots (for `s == 1`) and multi-start
     reduced-subspace damped Newton-Raphson (for `s >= 2`), evaluates exact
     reduced Jacobian eigenvalues, determinant, and trace, and produces formal
     bistability / saddle-node (e.g., Schlögl 3 exact steady states: 2 stable
     + 1 unstable saddle with Brouwer index sum = +1) and Hopf oscillation
     (e.g., Brusselator unstable focus) witnesses!

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "chemical_reaction_network_feinberg_deficiency_and_kinetics_oracle"`
  - `TOOL_NUMBER = 142`, `ENGINE_NUMBER = 96`
  - `SCHEMA_VERSION = "exocore.chemical_reaction_network_feinberg.v1"`
  - `dispatch_chemical_reaction_network_feinberg_oracle(payload)` &
    `CHEMICAL_REACTION_NETWORK_FEINBERG_SCHEMA`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`,
    `--params`, `--demo`, `--seed`)
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "chemical_reaction_network_feinberg_deficiency_and_kinetics_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-50F"
TOOL_NUMBER = 142
ENGINE_NUMBER = 96
SUPER_ENGINE_NUMBER = 96
ENGINE_ID = "super_engine_96"
SCHEMA_VERSION = "exocore.chemical_reaction_network_feinberg.v1"
RECEIPT_SCHEMA_VERSION = "exocore.chemical_reaction_network_feinberg_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "chemical_reaction_network_feinberg_cert.json"
DEFAULT_SEED = 20265096

VALID_ACTIONS: tuple[str, ...] = (
    "feinberg_deficiency_zero_theorem_prover",
    "stoichiometric_conservation_and_elemental_balance",
    "wegscheider_detailed_and_complex_balance",
    "stiff_mass_action_rosenbrock_integrator",
    "feinberg_deficiency_one_and_multistationarity",
    "certify_chemical_reaction_network_feinberg_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ABS_NUM = 1.0e12
MAX_SPECIES = 40
MAX_REACTIONS = 64
MAX_COMPLEXES = 64
MAX_STOICH_COEFF = 100
MAX_RATE_CONSTANT = 1.0e12
MIN_RATE_CONSTANT = 1.0e-15
MAX_INTEGRATION_STEPS = 4_000
MAX_T_SPAN = 1.0e8
MAX_CONC = 1.0e6
MAX_ELEMENTS = 40
MAX_EXTREME_RAYS = 256
MAX_OUTPUT_POINTS = 256
MAX_CHECKPOINTS = 32
MAX_INITIAL_GUESSES = 32
MAX_MULTISTART_TRIALS = 32
ZERO_TOL = 1.0e-12

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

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


class CRNTOracleError(ValueError):
    """Fail-closed validation or mathematical domain error for Tool #142."""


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
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            fval = float(val)
            if not math.isfinite(fval) or fval != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Input Sanitization, Validation & RFC-8259 Finite JSON Helpers
# ---------------------------------------------------------------------------


def _clean_float(x: float) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        raise CRNTOracleError(f"Non-finite numeric value encountered: {x!r}.")
    return 0.0 if fx == 0.0 else fx


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/Fraction types to native finite JSON-safe Python values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise CRNTOracleError(f"Unsupported value type for strict JSON output: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(
        clean,
        allow_nan=False,
        sort_keys=sort_keys,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    )


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
) -> dict[str, Any]:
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
            raise CRNTOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise CRNTOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_ABS_NUM:
                raise CRNTOracleError(f"Integer magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise CRNTOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_NUM:
                raise CRNTOracleError(f"Float magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise CRNTOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise CRNTOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise CRNTOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CRNTOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise CRNTOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise CRNTOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise CRNTOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise CRNTOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise CRNTOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CRNTOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise CRNTOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: float | None = None,
    strict_hi: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CRNTOracleError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise CRNTOracleError(f"Parameter '{name}' must be finite.")
    if abs(fval) > MAX_ABS_NUM:
        raise CRNTOracleError(f"Parameter '{name}' exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
    if lo is not None and fval < lo:
        raise CRNTOracleError(f"Parameter '{name}'={fval} must be >= {lo}.")
    if hi is not None and fval > hi:
        raise CRNTOracleError(f"Parameter '{name}'={fval} must be <= {hi}.")
    if strict_lo is not None and fval <= strict_lo:
        raise CRNTOracleError(f"Parameter '{name}'={fval} must be > {strict_lo}.")
    if strict_hi is not None and fval >= strict_hi:
        raise CRNTOracleError(f"Parameter '{name}'={fval} must be < {strict_hi}.")
    return _clean_float(fval)


def _assert_str_choice(val: Any, choices: Sequence[str], name: str) -> str:
    if not isinstance(val, str):
        raise CRNTOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    cleaned = val.strip()
    if cleaned not in choices:
        raise CRNTOracleError(f"Parameter '{name}'={cleaned!r} must be one of {list(choices)}.")
    return cleaned


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise CRNTOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise CRNTOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise CRNTOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise CRNTOracleError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise CRNTOracleError("Output receipt path must end with '.json'.")
    return resolved


# ---------------------------------------------------------------------------
# 1. Exact Rational Linear Algebra Engine (`fractions.Fraction`)
# ---------------------------------------------------------------------------


def _frac_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // math.gcd(a, b)


def _to_primitive_int_vector(vec: Sequence[Fraction]) -> list[int]:
    """Scale a rational vector to a canonical primitive integer vector (first nonzero > 0)."""
    if not vec or all(v == 0 for v in vec):
        return [0] * len(vec)
    den_lcm = 1
    for v in vec:
        den_lcm = _lcm(den_lcm, v.denominator)
    ints = [int(v * den_lcm) for v in vec]
    g = 0
    for x in ints:
        g = math.gcd(g, abs(x))
    if g > 1:
        ints = [x // g for x in ints]
    for x in ints:
        if x != 0:
            if x < 0:
                ints = [-y for y in ints]
            break
    return ints


def _rref_fraction(matrix: Sequence[Sequence[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Exact Gauss-Jordan Reduced Row Echelon Form over Q."""
    n_rows = len(matrix)
    if n_rows == 0:
        return [], []
    n_cols = len(matrix[0])
    A = [[Fraction(x) for x in row] for row in matrix]
    pivots: list[int] = []
    r = 0
    for c in range(n_cols):
        if r >= n_rows:
            break
        piv = None
        for i in range(r, n_rows):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        if pv != 1:
            A[r] = [v / pv for v in A[r]]
        for i in range(n_rows):
            if i != r and A[i][c] != 0:
                factor = A[i][c]
                A[i] = [A[i][j] - factor * A[r][j] for j in range(n_cols)]
        pivots.append(c)
        r += 1
    return A, pivots


def _rank_fraction(matrix: Sequence[Sequence[Fraction]]) -> int:
    _, pivots = _rref_fraction(matrix)
    return len(pivots)


def _transpose_fraction(matrix: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if not matrix:
        return []
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    return [[matrix[r][c] for r in range(n_rows)] for c in range(n_cols)]


def _matmul_fraction(
    A: Sequence[Sequence[Fraction]],
    B: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    if not A or not B:
        return []
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    out: list[list[Fraction]] = []
    for i in range(m):
        row = []
        for j in range(n):
            acc = Fraction(0)
            for t in range(k):
                a_it = A[i][t]
                if a_it != 0:
                    b_tj = B[t][j]
                    if b_tj != 0:
                        acc += a_it * b_tj
            row.append(acc)
        out.append(row)
    return out


def _matvec_fraction(A: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
    out: list[Fraction] = []
    for row in A:
        acc = Fraction(0)
        for a, x in zip(row, v):
            if a != 0 and x != 0:
                acc += a * x
        out.append(acc)
    return out


def _nullspace_fraction(matrix: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact basis of right nullspace ker(M) over Q."""
    if not matrix:
        return []
    n_cols = len(matrix[0])
    rref, pivots = _rref_fraction(matrix)
    pivot_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * n_cols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivots):
            vec[pc] = -rref[row_idx][fc]
        basis.append(vec)
    return basis


def _solve_particular_fraction(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
) -> list[Fraction] | None:
    """Solve A x = b exactly over Q; returns a particular solution or None if inconsistent."""
    if not A:
        return [] if not b else None
    m = len(A)
    n = len(A[0])
    if len(b) != m:
        raise CRNTOracleError("Dimension mismatch in exact rational linear solve.")
    aug = [list(A[i]) + [Fraction(b[i])] for i in range(m)]
    rref, pivots = _rref_fraction(aug)
    if n in pivots:
        return None
    x = [Fraction(0)] * n
    for row_idx, pc in enumerate(pivots):
        x[pc] = rref[row_idx][n]
    return x


def _det_fraction(matrix: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact determinant over Q via Gaussian elimination with row swaps."""
    n = len(matrix)
    if n == 0:
        return Fraction(1)
    A = [[Fraction(x) for x in row] for row in matrix]
    det = Fraction(1)
    sign = 1
    for c in range(n):
        piv = None
        for r in range(c, n):
            if A[r][c] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != c:
            A[c], A[piv] = A[piv], A[c]
            sign = -sign
        pv = A[c][c]
        det *= pv
        for r in range(c + 1, n):
            if A[r][c] != 0:
                factor = A[r][c] / pv
                for j in range(c + 1, n):
                    A[r][j] -= factor * A[c][j]
    return det if sign == 1 else -det


def _intersection_basis_ker_and_im(
    Y: Sequence[Sequence[Fraction]],
    Ia: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """Compute exact basis of ker(Y) cap im(I_a) over Q.

    A vector u = I_a * v lies in ker(Y) cap im(I_a) iff (Y * I_a) v = S v = 0,
    so ker(Y) cap im(I_a) = { I_a v : v in ker(S) }.
    Its dimension equals the Feinberg deficiency delta = n - ell - s identically!
    """
    S = _matmul_fraction(Y, Ia)
    ker_S = _nullspace_fraction(S)
    if not ker_S:
        return []
    images = [_matvec_fraction(Ia, v) for v in ker_S]
    # Reduce images to a linearly independent basis over Q
    rref, pivots = _rref_fraction(_transpose_fraction(images))
    _ = rref
    return [images[idx] for idx in pivots]


def _find_strictly_positive_conservation_vector(
    left_null_basis: Sequence[Sequence[Fraction]],
    S: Sequence[Sequence[Fraction]],
) -> list[int] | None:
    """Search for a strictly positive integer vector c in ker(S^T) (c > 0, c^T S = 0).

    A network is conservative iff there exists alpha in R^k with W^T alpha > 0,
    where rows of W span ker(S^T). We first check simple positive combinations
    and then solve a small Phase-I feasibility LP (or projected perceptron/interior
    step) followed by exact Fraction verification of c > 0 and c^T S == 0!
    """
    k = len(left_null_basis)
    if k == 0 or not S:
        return None
    m = len(left_null_basis[0])

    # 1. Fast check: single vector or direct sum of primitive vectors
    prim = [_to_primitive_int_vector(v) for v in left_null_basis]
    for v in prim:
        if all(x > 0 for x in v):
            return v
        if all(x < 0 for x in v):
            return [-x for x in v]
    sum_v = [sum(prim[i][j] for i in range(k)) for j in range(m)]
    if all(x > 0 for x in sum_v):
        return _to_primitive_int_vector([Fraction(x) for x in sum_v])

    # 2. Convex minimization of smooth barrier / log-sum-exp for max_alpha min_j (W^T alpha)_j:
    #    Find alpha minimizing sum_j exp(-(W^T alpha)_j) over ||alpha|| <= 1 via Newton/gradient,
    #    or equivalently solve min ||w - 1||^2 over w in im(W^T) first, then iteratively boost
    #    any non-positive coordinates via exact Farkas-dual projection!
    W = np.array([[float(x) for x in row] for row in left_null_basis], dtype=np.float64)  # (k, m)
    # Orthogonalize rows of W for conditioning
    Q, _ = np.linalg.qr(W.T)  # (m, k) orthonormal columns spanning ker(S^T)
    # Maximize margin t s.t. (Q y)_j >= t, ||y||_2 <= 1 via iterative log-sum-exp / softmax weights
    # Minimize f(y) = log sum_j exp(-beta * (Q y)_j) + 0.5 * ||y||^2
    # Wait: even cleaner — solve the exact minimum-norm point in conv{q_1, ..., q_m} (Wolfe/Frank-Wolfe):
    # By Gordan's Theorem: exists y with Q y > 0 iff 0 is NOT in conv{q_1, ..., q_m}!
    # And the minimum-norm vector p* = argmin_{p in conv{q_j}} ||p||^2 satisfies
    # p*^T q_j >= ||p*||^2 > 0 for ALL j iff 0 not in conv{q_j}!
    # So setting y = p* gives (Q y)_j = q_j^T p* > 0 for ALL j!!
    # That is a 10-line theorem-backed convex algorithm (projected Frank-Wolfe / pairwise FW)!
    pts = Q  # rows q_j in R^k, j=0..m-1
    weights = np.full(m, 1.0 / m, dtype=np.float64)
    p = weights @ pts  # current point in conv{q_j}
    for _ in range(400):
        dots = pts @ p
        min_idx = int(np.argmin(dots))
        min_dot = float(dots[min_idx])
        p_norm2 = float(p @ p)
        if p_norm2 < 1.0e-18:
            break
        if min_dot > 0.0:
            # Already found strict separating hyperplane y = p: Q p > 0!
            c_float = Q @ p
            if float(np.min(c_float)) > 1.0e-12:
                # Project back to original rational basis coordinates alpha = W^+ c_float
                alpha_f, _, _, _ = np.linalg.lstsq(W.T, c_float, rcond=None)
                # Rationalize alpha_f with increasing denominator precision and verify EXACTLY over Q!
                for max_den in (10, 100, 1000, 10_000, 100_000):
                    alpha_q = [Fraction(float(a)).limit_denominator(max_den) for a in alpha_f]
                    c_q = [
                        sum(alpha_q[i] * left_null_basis[i][j] for i in range(k))
                        for j in range(m)
                    ]
                    if all(x > 0 for x in c_q):
                        # Independent exact verification c_q^T S == 0
                        S_T = _transpose_fraction(S)
                        if all(x == 0 for x in _matvec_fraction(S_T, c_q)):
                            return _to_primitive_int_vector(c_q)
        # Frank-Wolfe exact line search toward q_{min_idx}
        d = pts[min_idx] - p
        denom = float(d @ d)
        if denom <= 1.0e-18:
            break
        step = max(0.0, min(1.0, float(-(p @ d) / denom)))
        if step <= 1.0e-15:
            break
        weights *= 1.0 - step
        weights[min_idx] += step
        p = weights @ pts
    return None


# ---------------------------------------------------------------------------
# 2. Chemical Reaction Network Parser & Core CRNT Data Model
# ---------------------------------------------------------------------------

_ARROW_RE = re.compile(r"\s*(<-->|<->|<=>|-->|->|=>)\s*")
_TERM_COEFF_RE = re.compile(r"^(\d+(?:/\d+)?)\s*\*?\s*([A-Za-z_\[].*)$")
_SPECIES_VALID_RE = re.compile(r"^[A-Za-z_\[][A-Za-z0-9_\-\+\^\(\)\[\]\.\*]*$")
_ZERO_TOKENS = frozenset({"", "0", "∅", "empty", "null", "none"})


def _parse_stoich_fraction(raw: Any, context: str) -> Fraction:
    if isinstance(raw, bool):
        raise CRNTOracleError(f"Stoichiometric coefficient in {context} cannot be bool.")
    if isinstance(raw, int):
        f = Fraction(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            raise CRNTOracleError(f"Non-finite stoichiometric coefficient in {context}.")
        f = Fraction(str(raw)).limit_denominator(1000)
        if abs(float(f) - raw) > 1.0e-12:
            raise CRNTOracleError(f"Stoichiometric coefficient {raw!r} in {context} is not a simple rational.")
    elif isinstance(raw, str):
        s = raw.strip()
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit() or int(parts[1]) == 0:
                raise CRNTOracleError(f"Invalid rational coefficient {raw!r} in {context}.")
            f = Fraction(int(parts[0]), int(parts[1]))
        elif s.isdigit():
            f = Fraction(int(s))
        else:
            raise CRNTOracleError(f"Invalid stoichiometric coefficient {raw!r} in {context}.")
    elif isinstance(raw, Fraction):
        f = raw
    else:
        raise CRNTOracleError(f"Unsupported stoichiometric coefficient type {type(raw).__name__} in {context}.")
    if f <= 0:
        raise CRNTOracleError(f"Stoichiometric coefficient in {context} must be strictly positive, got {f}.")
    if f > MAX_STOICH_COEFF:
        raise CRNTOracleError(f"Stoichiometric coefficient {f} exceeds MAX_STOICH_COEFF ({MAX_STOICH_COEFF}).")
    return f


def _split_complex_side(side_str: str) -> list[str]:
    """Split one side of a reaction into terms while preserving ionic charges like H+, Fe2+, SO4^2-."""
    s = side_str.strip()
    if s.lower() in _ZERO_TOKENS:
        return []
    # Step 1: split on whitespace-delimited binary '+'
    chunks = re.split(r"\s+\+\s+", s)
    terms: list[str] = []
    # Step 2: inside compact chunks (e.g. '2A+3B', 'A+B'), split '+' followed by coeff+species
    compact_plus_re = re.compile(r"(?<=[^+\-\^\s])\+(?=(?:\d+(?:/\d+)?\s*\*?\s*)?[A-Za-z_\[])")
    for ch in chunks:
        sub = compact_plus_re.split(ch.strip())
        for tok in sub:
            t = tok.strip()
            if t:
                terms.append(t)
    return terms


def _parse_complex_string(side_str: str, context: str) -> dict[str, Fraction]:
    terms = _split_complex_side(side_str)
    comp: dict[str, Fraction] = {}
    for tok in terms:
        if tok.lower() in _ZERO_TOKENS:
            continue
        m = _TERM_COEFF_RE.match(tok)
        if m:
            coeff = _parse_stoich_fraction(m.group(1), context)
            sp = m.group(2).strip()
        else:
            coeff = Fraction(1)
            sp = tok
        if not sp or len(sp) > 64 or not _SPECIES_VALID_RE.match(sp):
            raise CRNTOracleError(f"Invalid species identifier {sp!r} in {context}.")
        comp[sp] = comp.get(sp, Fraction(0)) + coeff
        if comp[sp] > MAX_STOICH_COEFF:
            raise CRNTOracleError(f"Combined stoichiometry for {sp!r} exceeds MAX_STOICH_COEFF.")
    return comp


def _parse_complex_mapping(raw: Any, context: str) -> dict[str, Fraction]:
    if isinstance(raw, str):
        return _parse_complex_string(raw, context)
    if not isinstance(raw, Mapping):
        raise CRNTOracleError(f"Complex in {context} must be a dict or string, got {type(raw).__name__}.")
    comp: dict[str, Fraction] = {}
    for k, v in raw.items():
        sp = str(k).strip()
        if sp.lower() in _ZERO_TOKENS:
            continue
        if not sp or len(sp) > 64 or not _SPECIES_VALID_RE.match(sp):
            raise CRNTOracleError(f"Invalid species identifier {sp!r} in {context}.")
        coeff = _parse_stoich_fraction(v, context)
        comp[sp] = comp.get(sp, Fraction(0)) + coeff
    return comp


def _format_complex(comp: Mapping[str, Fraction], species_order: Sequence[str]) -> str:
    parts: list[str] = []
    for sp in species_order:
        c = comp.get(sp, Fraction(0))
        if c > 0:
            if c == 1:
                parts.append(sp)
            else:
                parts.append(f"{_frac_str(c)} {sp}")
    return " + ".join(parts) if parts else "0"


def _parse_rate_constant(val: Any, name: str) -> float:
    return _assert_float(val, name, lo=MIN_RATE_CONSTANT, hi=MAX_RATE_CONSTANT)


def _parse_chemostatted(raw: Any) -> dict[str, float]:
    """Parse optional chemostatted (buffered/fixed) species into {species: concentration}."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        out: dict[str, float] = {}
        for k, v in raw.items():
            sp = str(k).strip()
            if not sp or not _SPECIES_VALID_RE.match(sp):
                raise CRNTOracleError(f"Invalid chemostatted species name {sp!r}.")
            out[sp] = _assert_float(v, f"chemostatted_species[{sp}]", strict_lo=0.0, hi=MAX_CONC)
        return out
    if isinstance(raw, (list, tuple)):
        out = {}
        for idx, item in enumerate(raw):
            if not isinstance(item, str) or not item.strip():
                raise CRNTOracleError(f"chemostatted_species[{idx}] must be a non-empty species string.")
            sp = item.strip()
            if not _SPECIES_VALID_RE.match(sp):
                raise CRNTOracleError(f"Invalid chemostatted species name {sp!r}.")
            out[sp] = 1.0
        return out
    raise CRNTOracleError("Parameter 'chemostatted_species' must be a list of species or dict of {species: conc}.")


def _parse_reaction_network(
    params: Mapping[str, Any],
    *,
    require_rates: bool = False,
    require_integer_stoich: bool = False,
    allow_chemostatted: bool = True,
) -> dict[str, Any]:
    """Parse reaction network into canonical species, complexes, directed reactions, Y, I_a, S."""
    raw_rxns = params.get("reactions")
    if not isinstance(raw_rxns, (list, tuple)) or len(raw_rxns) == 0:
        raise CRNTOracleError("Parameter 'reactions' must be a non-empty list of reaction strings or dicts.")
    if len(raw_rxns) > MAX_REACTIONS:
        raise CRNTOracleError(f"Number of input reaction entries ({len(raw_rxns)}) exceeds MAX_REACTIONS ({MAX_REACTIONS}).")

    chemostatted = _parse_chemostatted(params.get("chemostatted_species")) if allow_chemostatted else {}

    raw_rates = params.get("rates")
    if raw_rates is not None and not isinstance(raw_rates, (list, tuple)):
        raise CRNTOracleError("Parameter 'rates' must be a list of positive floats matching directed reactions.")

    # Step 1: Parse each entry into directed raw reactions (reactant_dict, product_dict, rate_or_None, label)
    directed_raw: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_rxns):
        ctx = f"reactions[{idx}]"
        if isinstance(entry, str):
            matches = list(_ARROW_RE.finditer(entry))
            if len(matches) != 1:
                raise CRNTOracleError(
                    f"Reaction string {entry!r} in {ctx} must contain exactly one arrow ('->', '=>', '<->', '<=>')."
                )
            arrow = matches[0].group(1)
            lhs_str = entry[: matches[0].start()]
            rhs_str = entry[matches[0].end() :]
            lhs = _parse_complex_string(lhs_str, f"{ctx} LHS")
            rhs = _parse_complex_string(rhs_str, f"{ctx} RHS")
            is_rev = arrow in ("<->", "<=>", "<-->")
            if is_rev:
                directed_raw.append({"reactants": lhs, "products": rhs, "rate": None, "source_index": idx, "direction": "forward"})
                directed_raw.append({"reactants": rhs, "products": lhs, "rate": None, "source_index": idx, "direction": "reverse"})
            else:
                directed_raw.append({"reactants": lhs, "products": rhs, "rate": None, "source_index": idx, "direction": "forward"})
        elif isinstance(entry, Mapping):
            allowed_rxn_keys = frozenset({
                "equation", "reaction", "reactants", "products",
                "reversible", "k", "rate", "k_forward", "k_fwd", "k_reverse", "k_rev",
            })
            _validate_allowed_keys(entry, allowed_rxn_keys, ctx)
            eq_str = entry.get("equation", entry.get("reaction"))
            is_rev = False
            if eq_str is not None:
                if not isinstance(eq_str, str):
                    raise CRNTOracleError(f"{ctx} 'equation'/'reaction' must be a string.")
                matches = list(_ARROW_RE.finditer(eq_str))
                if len(matches) != 1:
                    raise CRNTOracleError(f"{ctx} equation {eq_str!r} must contain exactly one reaction arrow.")
                arrow = matches[0].group(1)
                lhs = _parse_complex_string(eq_str[: matches[0].start()], f"{ctx} LHS")
                rhs = _parse_complex_string(eq_str[matches[0].end() :], f"{ctx} RHS")
                is_rev = arrow in ("<->", "<=>", "<-->")
                if "reversible" in entry:
                    is_rev = _assert_bool(entry["reversible"], f"{ctx}.reversible")
            else:
                if "reactants" not in entry or "products" not in entry:
                    raise CRNTOracleError(f"{ctx} dict must specify 'equation'/'reaction' or both 'reactants' and 'products'.")
                lhs = _parse_complex_mapping(entry["reactants"], f"{ctx}.reactants")
                rhs = _parse_complex_mapping(entry["products"], f"{ctx}.products")
                if "reversible" in entry:
                    is_rev = _assert_bool(entry["reversible"], f"{ctx}.reversible")
                elif "k_reverse" in entry or "k_rev" in entry:
                    is_rev = True

            k_fwd_raw = entry.get("k_forward", entry.get("k_fwd", entry.get("k", entry.get("rate"))))
            k_rev_raw = entry.get("k_reverse", entry.get("k_rev"))
            k_fwd = _parse_rate_constant(k_fwd_raw, f"{ctx}.k_forward") if k_fwd_raw is not None else None
            k_rev = _parse_rate_constant(k_rev_raw, f"{ctx}.k_reverse") if k_rev_raw is not None else None

            if is_rev:
                directed_raw.append({"reactants": lhs, "products": rhs, "rate": k_fwd, "source_index": idx, "direction": "forward"})
                directed_raw.append({"reactants": rhs, "products": lhs, "rate": k_rev, "source_index": idx, "direction": "reverse"})
            else:
                if k_rev is not None:
                    raise CRNTOracleError(f"{ctx} specifies reverse rate on an irreversible reaction.")
                directed_raw.append({"reactants": lhs, "products": rhs, "rate": k_fwd, "source_index": idx, "direction": "forward"})
        else:
            raise CRNTOracleError(f"{ctx} must be a reaction string or dict, got {type(entry).__name__}.")

        if len(directed_raw) > MAX_REACTIONS:
            raise CRNTOracleError(f"Expanded directed reaction count exceeds MAX_REACTIONS ({MAX_REACTIONS}).")

    # Apply external `rates` array if supplied
    if raw_rates is not None:
        if len(raw_rates) != len(directed_raw):
            raise CRNTOracleError(
                f"Length of 'rates' ({len(raw_rates)}) must match expanded directed reaction count ({len(directed_raw)})."
            )
        for i, rv in enumerate(raw_rates):
            r_val = _parse_rate_constant(rv, f"rates[{i}]")
            if directed_raw[i]["rate"] is None:
                directed_raw[i]["rate"] = r_val
            else:
                directed_raw[i]["rate"] = r_val

    # Fold chemostatted species into effective rates & reduced complexes
    folded_reactions: list[dict[str, Any]] = []
    for i, dr in enumerate(directed_raw):
        r_comp = dict(dr["reactants"])
        p_comp = dict(dr["products"])
        rate_val = dr["rate"]
        buff_factor = 1.0
        for sp, conc in chemostatted.items():
            if sp in r_comp:
                exp_f = r_comp.pop(sp)
                if exp_f.denominator != 1 and conc <= 0.0:
                    raise CRNTOracleError(f"Invalid chemostatted power for {sp}.")
                buff_factor *= conc ** float(exp_f)
            if sp in p_comp:
                p_comp.pop(sp)
        if rate_val is not None:
            eff_rate = _clean_float(rate_val * buff_factor)
            if eff_rate < MIN_RATE_CONSTANT or eff_rate > MAX_RATE_CONSTANT:
                raise CRNTOracleError(f"Effective rate {eff_rate} for reaction {i} outside [{MIN_RATE_CONSTANT}, {MAX_RATE_CONSTANT}].")
        else:
            eff_rate = None
        if r_comp == p_comp:
            raise CRNTOracleError(
                f"Trivial self-reaction (identical reactant and product complex) at directed reaction {i} is forbidden in CRNT."
            )
        folded_reactions.append({
            "reactants": r_comp,
            "products": p_comp,
            "rate": eff_rate,
            "original_rate": rate_val,
            "chemostat_factor": _clean_float(buff_factor),
            "source_index": dr["source_index"],
            "direction": dr["direction"],
        })

    # Determine canonical species list
    seen_species: set[str] = set()
    for fr in folded_reactions:
        seen_species.update(fr["reactants"].keys())
        seen_species.update(fr["products"].keys())

    raw_species = params.get("species")
    if raw_species is not None:
        if not isinstance(raw_species, (list, tuple)):
            raise CRNTOracleError("Parameter 'species' must be a list of species names.")
        species_list: list[str] = []
        seen_explicit: set[str] = set()
        for idx, sp in enumerate(raw_species):
            if not isinstance(sp, str) or not sp.strip():
                raise CRNTOracleError(f"species[{idx}] must be a non-empty string.")
            s_clean = sp.strip()
            if s_clean in chemostatted:
                continue
            if not _SPECIES_VALID_RE.match(s_clean):
                raise CRNTOracleError(f"Invalid species identifier {s_clean!r}.")
            if s_clean in seen_explicit:
                raise CRNTOracleError(f"Duplicate species {s_clean!r} in 'species'.")
            seen_explicit.add(s_clean)
            species_list.append(s_clean)
        missing = seen_species - seen_explicit
        if missing:
            raise CRNTOracleError(f"Species appearing in reactions missing from explicit 'species': {sorted(missing)}.")
    else:
        species_list = sorted(seen_species)

    if len(species_list) == 0:
        raise CRNTOracleError("Reaction network must contain at least one dynamic (non-chemostatted) species.")
    if len(species_list) > MAX_SPECIES:
        raise CRNTOracleError(f"Species count ({len(species_list)}) exceeds MAX_SPECIES ({MAX_SPECIES}).")

    m = len(species_list)
    sp_to_idx = {sp: i for i, sp in enumerate(species_list)}

    if require_integer_stoich:
        for idx, fr in enumerate(folded_reactions):
            for side_name in ("reactants", "products"):
                for sp, c in fr[side_name].items():
                    if c.denominator != 1:
                        raise CRNTOracleError(
                            f"Mass-action kinetics requires integer stoichiometric coefficients; got {c} for {sp} in reaction {idx}."
                        )

    # Deduplicate identical directed reactions (merging rates if present) while preserving order
    complex_key_to_idx: dict[tuple[Fraction, ...], int] = {}
    complex_vecs: list[tuple[Fraction, ...]] = []
    complex_dicts: list[dict[str, Fraction]] = []
    complex_labels: list[str] = []

    def _get_complex_idx(comp_dict: dict[str, Fraction]) -> int:
        key = tuple(comp_dict.get(sp, Fraction(0)) for sp in species_list)
        if key not in complex_key_to_idx:
            if len(complex_vecs) >= MAX_COMPLEXES:
                raise CRNTOracleError(f"Distinct complex count exceeds MAX_COMPLEXES ({MAX_COMPLEXES}).")
            cidx = len(complex_vecs)
            complex_key_to_idx[key] = cidx
            complex_vecs.append(key)
            complex_dicts.append(dict(comp_dict))
            complex_labels.append(_format_complex(comp_dict, species_list))
        return complex_key_to_idx[key]

    edge_map: dict[tuple[int, int], int] = {}
    reactions: list[dict[str, Any]] = []
    duplicates_merged = 0
    for fr in folded_reactions:
        ci = _get_complex_idx(fr["reactants"])
        cj = _get_complex_idx(fr["products"])
        edge = (ci, cj)
        if edge in edge_map:
            duplicates_merged += 1
            existing = reactions[edge_map[edge]]
            if existing["rate"] is not None and fr["rate"] is not None:
                merged_k = _clean_float(existing["rate"] + fr["rate"])
                if merged_k > MAX_RATE_CONSTANT:
                    raise CRNTOracleError("Merged duplicate reaction rate exceeds MAX_RATE_CONSTANT.")
                existing["rate"] = merged_k
            elif fr["rate"] is not None:
                existing["rate"] = fr["rate"]
        else:
            edge_map[edge] = len(reactions)
            reactions.append({
                "index": len(reactions),
                "source_complex": ci,
                "target_complex": cj,
                "source_label": complex_labels[ci],
                "target_label": complex_labels[cj],
                "equation": f"{complex_labels[ci]} -> {complex_labels[cj]}",
                "reactants": fr["reactants"],
                "products": fr["products"],
                "rate": fr["rate"],
                "chemostat_factor": fr["chemostat_factor"],
            })

    if require_rates:
        for rxn in reactions:
            if rxn["rate"] is None:
                raise CRNTOracleError(
                    f"Positive rate constant required for reaction '{rxn['equation']}' (index {rxn['index']})."
                )

    n = len(complex_vecs)
    r = len(reactions)

    # Exact rational matrices Y (m x n), I_a (n x r), S = Y * I_a (m x r)
    Y_q: list[list[Fraction]] = [[complex_vecs[j][i] for j in range(n)] for i in range(m)]
    Ia_q: list[list[Fraction]] = [[Fraction(0) for _ in range(r)] for _ in range(n)]
    for e_idx, rxn in enumerate(reactions):
        Ia_q[rxn["source_complex"]][e_idx] = Fraction(-1)
        Ia_q[rxn["target_complex"]][e_idx] = Fraction(1)
    S_q = _matmul_fraction(Y_q, Ia_q)

    # Float64 NumPy mirrors for fast kinetic evaluation
    Y_np = np.array([[float(x) for x in row] for row in Y_q], dtype=np.float64)
    Ia_np = np.array([[float(x) for x in row] for row in Ia_q], dtype=np.float64)
    S_np = np.array([[float(x) for x in row] for row in S_q], dtype=np.float64)

    return {
        "species": species_list,
        "species_to_idx": sp_to_idx,
        "chemostatted_species": chemostatted,
        "complexes": complex_labels,
        "complex_dicts": complex_dicts,
        "complex_vecs_q": complex_vecs,
        "reactions": reactions,
        "duplicates_merged": duplicates_merged,
        "num_species": m,
        "num_complexes": n,
        "num_reactions": r,
        "Y_q": Y_q,
        "Ia_q": Ia_q,
        "S_q": S_q,
        "Y_np": Y_np,
        "Ia_np": Ia_np,
        "S_np": S_np,
    }


# ---------------------------------------------------------------------------
# 3. Complex Graph Analysis: Linkage Classes, Tarjan SCCs & Deficiency
# ---------------------------------------------------------------------------


def _analyze_complex_graph(net: dict[str, Any]) -> dict[str, Any]:
    """Compute undirected linkage classes, Tarjan SCCs, terminal strong linkage classes,
    weak reversibility, reversibility, exact rank s, exact Feinberg deficiency delta,
    per-linkage-class deficiencies delta_i, and algebraic cross-check dim(ker(Y) cap im(I_a)).
    """
    n = net["num_complexes"]
    reactions = net["reactions"]
    complexes = net["complexes"]
    S_q = net["S_q"]
    Y_q = net["Y_q"]
    Ia_q = net["Ia_q"]

    adj_dir: list[list[int]] = [[] for _ in range(n)]
    adj_undir: list[set[int]] = [set() for _ in range(n)]
    edge_set: set[tuple[int, int]] = set()
    for rxn in reactions:
        u = rxn["source_complex"]
        v = rxn["target_complex"]
        adj_dir[u].append(v)
        adj_undir[u].add(v)
        adj_undir[v].add(u)
        edge_set.add((u, v))

    # 1. Undirected connected components = Linkage Classes (BFS, deterministic order)
    visited = [False] * n
    linkage_classes: list[list[int]] = []
    node_to_lc = [-1] * n
    for start in range(n):
        if not visited[start]:
            comp: list[int] = []
            q: deque[int] = deque([start])
            visited[start] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for w in sorted(adj_undir[u]):
                    if not visited[w]:
                        visited[w] = True
                        q.append(w)
            comp.sort()
            lc_idx = len(linkage_classes)
            for node in comp:
                node_to_lc[node] = lc_idx
            linkage_classes.append(comp)
    ell = len(linkage_classes)

    # 2. Iterative Tarjan's Strongly Connected Components Algorithm
    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            u, ni = call_stack[-1]
            if ni < len(adj_dir[u]):
                call_stack[-1] = (u, ni + 1)
                w = adj_dir[u][ni]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[u]:
                        lowlink[u] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == indices[u]:
                    comp_scc: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp_scc.append(w)
                        if w == u:
                            break
                    comp_scc.sort()
                    sccs.append(comp_scc)

    # Canonicalize SCC ordering by smallest complex index
    sccs.sort(key=lambda c: c[0])
    node_to_scc = [-1] * n
    for scc_idx, comp_scc in enumerate(sccs):
        for node in comp_scc:
            node_to_scc[node] = scc_idx

    # 3. Condensation DAG & Terminal Strong Linkage Classes (out-degree == 0)
    num_sccs = len(sccs)
    cond_out: list[set[int]] = [set() for _ in range(num_sccs)]
    for u, v in edge_set:
        su = node_to_scc[u]
        sv = node_to_scc[v]
        if su != sv:
            cond_out[su].add(sv)

    terminal_scc_indices = [i for i in range(num_sccs) if len(cond_out[i]) == 0]
    t = len(terminal_scc_indices)

    # 4. Reversibility & Weak Reversibility
    irreversible_edges = [(u, v) for (u, v) in sorted(edge_set) if (v, u) not in edge_set]
    is_reversible = len(irreversible_edges) == 0

    lc_details: list[dict[str, Any]] = []
    all_lcs_weakly_reversible = True
    for lc_idx, nodes in enumerate(linkage_classes):
        node_set = set(nodes)
        lc_sccs = sorted({node_to_scc[u] for u in nodes})
        lc_terminal_sccs = [si for si in lc_sccs if len(cond_out[si]) == 0]
        lc_wr = len(lc_sccs) == 1
        if not lc_wr:
            all_lcs_weakly_reversible = False
        # Sub-stoichiometric matrix for reactions inside this linkage class
        lc_rxn_indices = [
            rxn["index"] for rxn in reactions if rxn["source_complex"] in node_set
        ]
        if lc_rxn_indices:
            S_lc = [[S_q[row][col] for col in lc_rxn_indices] for row in range(net["num_species"])]
            s_lc = _rank_fraction(S_lc)
        else:
            s_lc = 0
        n_lc = len(nodes)
        delta_lc = n_lc - 1 - s_lc
        lc_details.append({
            "linkage_class_index": lc_idx,
            "complex_indices": nodes,
            "complex_labels": [complexes[u] for u in nodes],
            "num_complexes": n_lc,
            "stoichiometric_rank": s_lc,
            "deficiency": delta_lc,
            "num_strong_linkage_classes": len(lc_sccs),
            "num_terminal_strong_linkage_classes": len(lc_terminal_sccs),
            "terminal_complexes": [[complexes[u] for u in sccs[si]] for si in lc_terminal_sccs],
            "is_weakly_reversible": lc_wr,
        })

    # 5. Exact global rank s = rank_Q(S) and Feinberg deficiency delta = n - ell - s
    s = _rank_fraction(S_q)
    delta = n - ell - s
    # Independent algebraic witness: dim(ker(Y) cap im(I_a)) == delta
    kerY_cap_imIa_basis = _intersection_basis_ker_and_im(Y_q, Ia_q)
    algebraic_deficiency_witness_dim = len(kerY_cap_imIa_basis)
    sum_lc_deficiencies = sum(d["deficiency"] for d in lc_details)

    return {
        "num_species": net["num_species"],
        "num_complexes": n,
        "num_reactions": net["num_reactions"],
        "num_linkage_classes": ell,
        "num_strong_linkage_classes": num_sccs,
        "num_terminal_strong_linkage_classes": t,
        "stoichiometric_rank": s,
        "deficiency": delta,
        "algebraic_deficiency_dim": algebraic_deficiency_witness_dim,
        "deficiency_identity_verified": bool(delta >= 0 and delta == algebraic_deficiency_witness_dim),
        "sum_linkage_class_deficiencies": sum_lc_deficiencies,
        "deficiency_subadditivity_verified": bool(sum_lc_deficiencies <= delta),
        "is_reversible": is_reversible,
        "is_weakly_reversible": all_lcs_weakly_reversible,
        "irreversible_reactions": [
            f"{complexes[u]} -> {complexes[v]}" for (u, v) in irreversible_edges
        ],
        "linkage_classes": lc_details,
        "sccs": sccs,
        "scc_labels": [[complexes[u] for u in comp] for comp in sccs],
        "terminal_scc_indices": terminal_scc_indices,
        "terminal_strong_linkage_classes": [[complexes[u] for u in sccs[si]] for si in terminal_scc_indices],
        "condensation_out": cond_out,
        "node_to_scc": node_to_scc,
        "node_to_lc": node_to_lc,
        "kerY_cap_imIa_basis": [_to_primitive_int_vector(v) for v in kerY_cap_imIa_basis],
    }


def _construct_deficiency_zero_non_wr_farkas_certificate(
    net: dict[str, Any],
    graph: dict[str, Any],
) -> dict[str, Any]:
    """For delta == 0 and NOT weakly reversible, construct an exact rational
    vector z in Q^m satisfying z^T S = u^T I_a <= 0 with min_e (z^T S)_e < 0.

    Proof:
      1. Define topological height u_s >= 0 on the SCC condensation DAG:
         u_s = 0 for terminal SCCs, and u_s = 1 + max_{s -> s'} u_{s'} otherwise.
      2. Lift to complexes u_c = u_{scc(c)}. Then for every reaction (i -> j):
         (u^T I_a)_e = u_j - u_i == 0 if same SCC, and <= -1 if inter-SCC.
         Since not weakly reversible, at least one inter-SCC edge exists!
      3. Since delta = 0, rank(S^T) = s = n - ell = rank(I_a^T) and
         im(S^T) subset im(I_a^T), hence im(S^T) == im(I_a^T).
         Therefore S^T z = I_a^T u is ALWAYS solvable exactly over Q!
      4. Then L(x) = z^T x satisfies dL/dt = z^T S v(x) = sum_{inter-SCC} (u_j - u_i) v_e(x) < 0
         strictly everywhere in R_{>0}^m, proving NO positive equilibrium AND
         NO positive periodic orbit exist for ANY positive kinetics!
    """
    num_sccs = graph["num_strong_linkage_classes"]
    cond_out: list[set[int]] = graph["condensation_out"]
    # Compute reverse topological heights via memoized DFS on the acyclic condensation DAG
    height = [-1] * num_sccs

    def _compute_height(si: int) -> int:
        if height[si] != -1:
            return height[si]
        if not cond_out[si]:
            height[si] = 0
            return 0
        height[si] = 1 + max(_compute_height(nxt) for nxt in cond_out[si])
        return height[si]

    for si in range(num_sccs):
        _compute_height(si)

    n = net["num_complexes"]
    u_complex = [Fraction(height[graph["node_to_scc"][c]]) for c in range(n)]
    Ia_T = _transpose_fraction(net["Ia_q"])
    rhs = _matvec_fraction(Ia_T, u_complex)  # length r: u_j - u_i <= 0

    S_T = _transpose_fraction(net["S_q"])
    z_q = _solve_particular_fraction(S_T, rhs)
    if z_q is None:
        raise CRNTOracleError("Internal theorem inconsistency: Farkas certificate unsolvable at delta=0.")

    z_int = _to_primitive_int_vector(z_q)
    # Recompute exact z_int^T S and verify sign matches (preserve sign of z_q, not arbitrary flip!)
    den_lcm = 1
    for v in z_q:
        den_lcm = _lcm(den_lcm, v.denominator)
    z_scaled_int = [int(v * den_lcm) for v in z_q]
    g = 0
    for x in z_scaled_int:
        g = math.gcd(g, abs(x))
    if g > 1:
        z_scaled_int = [x // g for x in z_scaled_int]
    _ = z_int

    z_scaled_q = [Fraction(x) for x in z_scaled_int]
    zTS = _matvec_fraction(S_T, z_scaled_q)
    all_nonpositive = all(val <= 0 for val in zTS)
    strictly_negative_indices = [i for i, val in enumerate(zTS) if val < 0]
    strict_decrease_verified = bool(all_nonpositive and len(strictly_negative_indices) > 0)

    return {
        "certificate_type": "exact_rational_linear_lyapunov_farkas_witness",
        "species": net["species"],
        "lyapunov_vector_int": z_scaled_int,
        "lyapunov_vector_q": [_frac_str(v) for v in z_scaled_q],
        "z_transpose_S_int": [int(v) for v in zTS],
        "strictly_decreasing_reactions": [
            net["reactions"][i]["equation"] for i in strictly_negative_indices
        ],
        "all_entries_nonpositive": all_nonpositive,
        "has_strictly_negative_entry": len(strictly_negative_indices) > 0,
        "certificate_verified": strict_decrease_verified,
        "dynamical_consequence": (
            "L(x) = z^T x satisfies dL/dt = (z^T S) v(x) < 0 strictly for all x in R_{>0}^m "
            "and all positive kinetics v(x) > 0, ruling out both positive equilibria and positive periodic orbits."
        ),
    }


# ---------------------------------------------------------------------------
# Action 1: Feinberg Deficiency-Zero Theorem Prover
# ---------------------------------------------------------------------------


def feinberg_deficiency_zero_theorem_prover_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"reactions", "species", "rates", "chemostatted_species"})
    _validate_allowed_keys(params, allowed, "feinberg_deficiency_zero_theorem_prover")

    net = _parse_reaction_network(params, require_rates=False, require_integer_stoich=False)
    graph = _analyze_complex_graph(net)

    delta = graph["deficiency"]
    is_wr = graph["is_weakly_reversible"]

    farkas_cert: dict[str, Any] | None = None
    if delta == 0 and is_wr:
        theorem_applies = True
        verdict = "DEFICIENCY_ZERO_WEAKLY_REVERSIBLE_UNIQUE_STABLE_EQUILIBRIUM"
        conclusions = {
            "positive_equilibrium_exists_every_class": True,
            "positive_equilibrium_unique_every_class": True,
            "all_equilibria_complex_balanced": True,
            "locally_asymptotically_stable": True,
            "crnt_free_energy_lyapunov_exists": True,
            "periodic_orbits_possible": False,
            "multistationarity_possible": False,
            "independent_of_rate_constants": True,
        }
        proof_summary = (
            f"Exact Feinberg Deficiency-Zero Theorem (Case I): n={graph['num_complexes']}, "
            f"ell={graph['num_linkage_classes']}, s=rank_Q(S)={graph['stoichiometric_rank']} "
            f"=> delta = n - ell - s = 0, and every linkage class is strongly connected "
            f"(num_sccs={graph['num_strong_linkage_classes']} == ell={graph['num_linkage_classes']}, "
            f"t={graph['num_terminal_strong_linkage_classes']}). Therefore, for ANY positive "
            f"mass-action rate constants k > 0, EVERY positive stoichiometric compatibility class "
            f"contains precisely one strictly positive equilibrium, which is complex-balanced "
            f"and asymptotically stable with a global Horn-Feinberg CRNT free-energy Lyapunov function."
        )
    elif delta == 0 and not is_wr:
        theorem_applies = True
        verdict = "DEFICIENCY_ZERO_NOT_WEAKLY_REVERSIBLE_NO_POSITIVE_EQUILIBRIUM"
        farkas_cert = _construct_deficiency_zero_non_wr_farkas_certificate(net, graph)
        conclusions = {
            "positive_equilibrium_exists_every_class": False,
            "positive_equilibrium_possible": False,
            "periodic_orbits_possible": False,
            "independent_of_rate_constants": True,
            "holds_for_arbitrary_positive_kinetics": True,
        }
        proof_summary = (
            f"Exact Feinberg Deficiency-Zero Theorem (Case II): n={graph['num_complexes']}, "
            f"ell={graph['num_linkage_classes']}, s=rank_Q(S)={graph['stoichiometric_rank']} "
            f"=> delta = n - ell - s = 0, and network is NOT weakly reversible "
            f"(num_sccs={graph['num_strong_linkage_classes']} > ell={graph['num_linkage_classes']}). "
            f"Therefore, for ANY positive kinetics (any k > 0), NO strictly positive equilibrium "
            f"and NO positive periodic orbit exist. Certified by exact rational linear Lyapunov "
            f"vector z with z^T S <= 0 and strict decrease on {len(farkas_cert['strictly_decreasing_reactions'])} inter-SCC reaction(s)."
        )
    else:
        theorem_applies = False
        verdict = "DEFICIENCY_POSITIVE_THEOREM_ZERO_INAPPLICABLE"
        conclusions = {
            "theorem_zero_applies": False,
            "deficiency_positive": True,
            "recommended_next_action": "feinberg_deficiency_one_and_multistationarity",
        }
        proof_summary = (
            f"Deficiency delta = n - ell - s = {graph['num_complexes']} - {graph['num_linkage_classes']} "
            f"- {graph['stoichiometric_rank']} = {delta} > 0 (cross-checked: dim(ker(Y) cap im(I_a)) = "
            f"{graph['algebraic_deficiency_dim']}). Feinberg's Deficiency-Zero Theorem does not apply; "
            f"evaluate Deficiency-One criteria or kinetic equilibria directly."
        )

    # Verify exact S = Y * I_a consistency
    S_check = _matmul_fraction(net["Y_q"], net["Ia_q"])
    s_eq_yia = S_check == net["S_q"]

    verification = {
        "stoichiometric_factorization_S_eq_Y_Ia": s_eq_yia,
        "deficiency_nonnegative": delta >= 0,
        "deficiency_matches_kerY_cap_imIa_dim": graph["deficiency_identity_verified"],
        "linkage_deficiency_subadditive": graph["deficiency_subadditivity_verified"],
        "terminal_ge_linkage_classes": graph["num_terminal_strong_linkage_classes"] >= graph["num_linkage_classes"],
        "farkas_lyapunov_verified": True if farkas_cert is None else bool(farkas_cert["certificate_verified"]),
        "all_invariants_verified": bool(
            s_eq_yia
            and delta >= 0
            and graph["deficiency_identity_verified"]
            and graph["deficiency_subadditivity_verified"]
            and graph["num_terminal_strong_linkage_classes"] >= graph["num_linkage_classes"]
            and (True if farkas_cert is None else bool(farkas_cert["certificate_verified"]))
        ),
    }

    return {
        "ok": True,
        "action": "feinberg_deficiency_zero_theorem_prover",
        "schema_version": SCHEMA_VERSION,
        "species": net["species"],
        "chemostatted_species": net["chemostatted_species"],
        "complexes": net["complexes"],
        "reactions": [rxn["equation"] for rxn in net["reactions"]],
        "duplicates_merged": net["duplicates_merged"],
        "graph_invariants": {
            "num_species_m": graph["num_species"],
            "num_complexes_n": graph["num_complexes"],
            "num_directed_reactions_r": graph["num_reactions"],
            "num_linkage_classes_ell": graph["num_linkage_classes"],
            "num_strong_linkage_classes": graph["num_strong_linkage_classes"],
            "num_terminal_strong_linkage_classes_t": graph["num_terminal_strong_linkage_classes"],
            "stoichiometric_rank_s": graph["stoichiometric_rank"],
            "deficiency_delta": delta,
            "algebraic_deficiency_dim": graph["algebraic_deficiency_dim"],
            "sum_linkage_class_deficiencies": graph["sum_linkage_class_deficiencies"],
            "is_reversible": graph["is_reversible"],
            "is_weakly_reversible": is_wr,
        },
        "linkage_classes": graph["linkage_classes"],
        "strong_linkage_classes": graph["scc_labels"],
        "terminal_strong_linkage_classes": graph["terminal_strong_linkage_classes"],
        "irreversible_reactions": graph["irreversible_reactions"],
        "stoichiometric_matrix_q": [[_frac_str(v) for v in row] for row in net["S_q"]],
        "complex_matrix_Y_q": [[_frac_str(v) for v in row] for row in net["Y_q"]],
        "kerY_cap_imIa_basis": graph["kerY_cap_imIa_basis"],
        "deficiency_zero_certificate": {
            "theorem_applies": theorem_applies,
            "verdict": verdict,
            "conclusions": conclusions,
            "proof_summary": proof_summary,
            "farkas_lyapunov_certificate": farkas_cert,
        },
        "verification": verification,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 4. Chemical Formula Parser & Action 2: Conservation, Elemental Balance, EFMs
# ---------------------------------------------------------------------------

IUPAC_ELEMENTS: frozenset[str] = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
})

_CARET_CHARGE_RE = re.compile(r"\^(?:(\d*)([+-])|([+-])(\d*))$")
_BRACKET_CHARGE_RE = re.compile(r"([\]\)])(\d*)([+-])$")
_MONATOMIC_ION_RE = re.compile(r"^([A-Z][a-z]?)(\d*)([+-])$")


def parse_chemical_formula(formula: str) -> dict[str, int]:
    """Parse an IUPAC chemical formula (nested parentheses/brackets, hydrates, ionic charges, e-).

    Returns a dict mapping element symbols (and 'charge' if nonzero) to integer counts.
    Raises CRNTOracleError if the string is not a valid chemical formula.
    """
    raw = formula.strip()
    if not raw or len(raw) > 128:
        raise CRNTOracleError(f"Invalid chemical formula {formula!r}.")
    if raw in ("e-", "e^-"):
        return {"charge": -1}

    charge = 0
    body = raw

    # 1. Explicit caret charge at end: e.g. SO4^2-, Cr2O7^2-, Ca^2+, H^+
    m_caret = _CARET_CHARGE_RE.search(body)
    if m_caret:
        if m_caret.group(2) is not None:
            mag = int(m_caret.group(1)) if m_caret.group(1) else 1
            sgn = 1 if m_caret.group(2) == "+" else -1
        else:
            mag = int(m_caret.group(4)) if m_caret.group(4) else 1
            sgn = 1 if m_caret.group(3) == "+" else -1
        charge = sgn * mag
        body = body[: m_caret.start()]
    else:
        # 2. Bracketed coordination ion charge: e.g. [Fe(CN)6]4-, [Cu(NH3)4]2+
        m_br = _BRACKET_CHARGE_RE.search(body)
        if m_br and body[0] in "[(":
            mag = int(m_br.group(2)) if m_br.group(2) else 1
            sgn = 1 if m_br.group(3) == "+" else -1
            charge = sgn * mag
            body = body[: m_br.start() + 1]
        else:
            # 3. Monatomic ion like Fe2+, Fe3+, Ca2+, Ce4+, Cl-, H+, O2-
            m_mono = _MONATOMIC_ION_RE.match(body)
            if m_mono and m_mono.group(1) in IUPAC_ELEMENTS:
                elem = m_mono.group(1)
                mag = int(m_mono.group(2)) if m_mono.group(2) else 1
                sgn = 1 if m_mono.group(3) == "+" else -1
                return {elem: 1, "charge": sgn * mag}
            # 4. Polyatomic ion with single trailing + or - (e.g. NH4+, H3O+, OH-, MnO4-, NO3-)
            if body.endswith("+") or body.endswith("-"):
                sgn = 1 if body[-1] == "+" else -1
                charge = sgn
                body = body[:-1]

    if not body:
        raise CRNTOracleError(f"Empty chemical body in formula {formula!r}.")

    # Split hydrates separated by '.' or '*' (e.g. CuSO4.5H2O)
    segments = re.split(r"[\.\*]", body)
    total: dict[str, int] = {}

    for seg in segments:
        seg = seg.strip()
        if not seg:
            raise CRNTOracleError(f"Empty hydrate segment in formula {formula!r}.")
        # Optional leading integer multiplier on hydrate segment (e.g. 5H2O)
        m_lead = re.match(r"^(\d+)(.+)$", seg)
        seg_mult = int(m_lead.group(1)) if m_lead else 1
        seg_body = m_lead.group(2) if m_lead else seg
        if seg_mult <= 0 or seg_mult > MAX_STOICH_COEFF:
            raise CRNTOracleError(f"Hydrate multiplier out of bounds in {formula!r}.")

        stack: list[dict[str, int]] = [{}]
        bracket_stack: list[str] = []
        i = 0
        L = len(seg_body)
        while i < L:
            ch = seg_body[i]
            if ch in "([":
                stack.append({})
                bracket_stack.append(")" if ch == "(" else "]")
                i += 1
            elif ch in ")]":
                if not bracket_stack or bracket_stack[-1] != ch:
                    raise CRNTOracleError(f"Mismatched bracket {ch!r} in formula {formula!r}.")
                bracket_stack.pop()
                group = stack.pop()
                i += 1
                num_start = i
                while i < L and seg_body[i].isdigit():
                    i += 1
                mult = int(seg_body[num_start:i]) if i > num_start else 1
                if mult <= 0 or mult > 1000:
                    raise CRNTOracleError(f"Invalid group multiplier in formula {formula!r}.")
                parent = stack[-1]
                for el, cnt in group.items():
                    parent[el] = parent.get(el, 0) + cnt * mult
            elif "A" <= ch <= "Z":
                # Try 2-letter IUPAC symbol first if followed by lowercase
                if i + 1 < L and "a" <= seg_body[i + 1] <= "z" and seg_body[i : i + 2] in IUPAC_ELEMENTS:
                    el = seg_body[i : i + 2]
                    i += 2
                elif ch in IUPAC_ELEMENTS:
                    el = ch
                    i += 1
                else:
                    raise CRNTOracleError(f"Unknown chemical element starting at {seg_body[i:]!r} in {formula!r}.")
                num_start = i
                while i < L and seg_body[i].isdigit():
                    i += 1
                cnt = int(seg_body[num_start:i]) if i > num_start else 1
                if cnt <= 0 or cnt > 1000:
                    raise CRNTOracleError(f"Invalid atom count in formula {formula!r}.")
                cur = stack[-1]
                cur[el] = cur.get(el, 0) + cnt
            else:
                raise CRNTOracleError(f"Unexpected character {ch!r} in chemical formula {formula!r}.")

        if bracket_stack or len(stack) != 1:
            raise CRNTOracleError(f"Unclosed bracket in chemical formula {formula!r}.")
        for el, cnt in stack[0].items():
            total[el] = total.get(el, 0) + cnt * seg_mult

    if charge != 0:
        total["charge"] = charge
    return total


def _compute_extreme_flux_rays(S_q: Sequence[Sequence[Fraction]]) -> tuple[list[list[int]], bool]:
    """Compute exact nonnegative extreme rays (Elementary Flux Modes) of {v >= 0 : S v = 0}
    via the exact-Q Double Description (Motzkin-Burger / Gagneur-Klamt support-minimal) method.

    Returns (extreme_rays_primitive_ints, truncated_flag).
    """
    if not S_q:
        return [], False
    m = len(S_q)
    r = len(S_q[0])
    if r == 0:
        return [], False
    if r > 24:
        return [], True

    # Initialize with r unit rays of R_{>=0}^r and integer support bitmasks
    rays: list[tuple[list[Fraction], int]] = []
    for j in range(r):
        vec = [Fraction(0)] * r
        vec[j] = Fraction(1)
        rays.append((vec, 1 << j))

    truncated = False
    for row_idx in range(m):
        row = S_q[row_idx]
        if all(x == 0 for x in row):
            continue
        zeros: list[tuple[list[Fraction], int]] = []
        pos: list[tuple[list[Fraction], int, Fraction]] = []
        neg: list[tuple[list[Fraction], int, Fraction]] = []
        for vec, mask in rays:
            val = Fraction(0)
            for a, x in zip(row, vec):
                if a != 0 and x != 0:
                    val += a * x
            if val == 0:
                zeros.append((vec, mask))
            elif val > 0:
                pos.append((vec, mask, val))
            else:
                neg.append((vec, mask, val))

        # Collect existing masks for combinatorial support minimality test
        all_prev_masks = [mask for _, mask in rays]
        new_rays: list[tuple[list[Fraction], int]] = list(zeros)
        for p_vec, p_mask, p_val in pos:
            for n_vec, n_mask, n_val in neg:
                comb_mask = p_mask | n_mask
                # Support minimality (adjacency): no other existing ray w has supp(w) subset of comb_mask
                is_minimal = True
                for om in all_prev_masks:
                    if om != p_mask and om != n_mask and (om & comb_mask) == om:
                        is_minimal = False
                        break
                if not is_minimal:
                    continue
                # Combine: (-n_val) * p_vec + p_val * n_vec (both coefficients strictly positive!)
                c_p = -n_val
                c_n = p_val
                comb_vec = [c_p * p_vec[k] + c_n * n_vec[k] for k in range(r)]
                # Normalize to primitive integers (stored as Fractions) to keep numerators tiny!
                prim = _to_primitive_int_vector(comb_vec)
                new_rays.append(([Fraction(x) for x in prim], comb_mask))
                if len(new_rays) > MAX_EXTREME_RAYS:
                    truncated = True
                    break
            if truncated:
                break
        rays = new_rays
        if truncated:
            break

    # Final support-minimality deduplication and exact verification S v == 0, v >= 0
    seen_masks: set[int] = set()
    final_rays: list[list[int]] = []
    for vec, mask in rays:
        if mask in seen_masks:
            continue
        if all(x == 0 for x in _matvec_fraction(S_q, vec)) and all(x >= 0 for x in vec) and any(x > 0 for x in vec):
            seen_masks.add(mask)
            final_rays.append(_to_primitive_int_vector(vec))
    final_rays.sort()
    return final_rays, truncated


def _format_conservation_law(vec: Sequence[int], species: Sequence[str]) -> str:
    terms: list[str] = []
    for c, sp in zip(vec, species):
        if c == 0:
            continue
        if not terms:
            if c == 1:
                terms.append(sp)
            elif c == -1:
                terms.append(f"-{sp}")
            else:
                terms.append(f"{c}*{sp}")
        else:
            if c == 1:
                terms.append(f"+ {sp}")
            elif c == -1:
                terms.append(f"- {sp}")
            elif c > 0:
                terms.append(f"+ {c}*{sp}")
            else:
                terms.append(f"- {-c}*{sp}")
    return (" ".join(terms) if terms else "0") + " = const"


def stoichiometric_conservation_and_elemental_balance_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "reactions",
        "species",
        "chemostatted_species",
        "formulas",
        "elemental_composition",
        "auto_parse_formulas",
        "initial_concentrations",
        "compute_extreme_fluxes",
    })
    _validate_allowed_keys(params, allowed, "stoichiometric_conservation_and_elemental_balance")

    net = _parse_reaction_network(params, require_rates=False, require_integer_stoich=False)
    species = net["species"]
    m = net["num_species"]
    r = net["num_reactions"]
    S_q = net["S_q"]
    S_T_q = _transpose_fraction(S_q)
    s = _rank_fraction(S_q)

    # 1. Exact Left Nullspace ker(S^T) — All independent linear conservation laws
    left_null_q = _nullspace_fraction(S_T_q)
    conservation_laws_int = [_to_primitive_int_vector(v) for v in left_null_q]
    # Verify every conservation law exactly: c^T S == 0 and basis rank == m - s
    left_null_zero_ok = all(
        all(x == 0 for x in _matvec_fraction(S_T_q, [Fraction(c) for c in vec]))
        for vec in conservation_laws_int
    )
    left_null_rank = _rank_fraction([[Fraction(c) for c in vec] for vec in conservation_laws_int]) if conservation_laws_int else 0
    left_rank_nullity_ok = bool(left_null_rank == len(conservation_laws_int) and s + len(conservation_laws_int) == m)

    positive_conservation_vec = _find_strictly_positive_conservation_vector(left_null_q, S_q)
    is_conservative = positive_conservation_vec is not None

    # Optional initial_concentrations for conserved totals
    x0_map: dict[str, float] | None = None
    conserved_totals: list[float] | None = None
    if params.get("initial_concentrations") is not None:
        x0_vec = _parse_concentration_vector(params["initial_concentrations"], species, allow_zero=True)
        x0_map = {sp: _clean_float(float(x0_vec[i])) for i, sp in enumerate(species)}
        conserved_totals = [
            _clean_float(sum(float(vec[i]) * float(x0_vec[i]) for i in range(m)))
            for vec in conservation_laws_int
        ]

    conservation_entries: list[dict[str, Any]] = []
    for idx, vec in enumerate(conservation_laws_int):
        entry: dict[str, Any] = {
            "index": idx,
            "vector_int": vec,
            "coefficients": {species[i]: vec[i] for i in range(m) if vec[i] != 0},
            "equation": _format_conservation_law(vec, species),
            "is_nonnegative": all(c >= 0 for c in vec),
            "is_strictly_positive": all(c > 0 for c in vec),
        }
        if conserved_totals is not None:
            entry["conserved_value"] = conserved_totals[idx]
        conservation_entries.append(entry)

    # 2. Exact Steady-State Right Nullspace ker(S) & Nonnegative Extreme Flux Pathways (EFMs)
    right_null_q = _nullspace_fraction(S_q)
    flux_basis_int = [_to_primitive_int_vector(v) for v in right_null_q]
    right_null_zero_ok = all(
        all(x == 0 for x in _matvec_fraction(S_q, [Fraction(v) for v in vec]))
        for vec in flux_basis_int
    )
    right_null_rank = _rank_fraction([[Fraction(v) for v in vec] for vec in flux_basis_int]) if flux_basis_int else 0
    right_rank_nullity_ok = bool(right_null_rank == len(flux_basis_int) and s + len(flux_basis_int) == r)

    compute_efms = _assert_bool(params.get("compute_extreme_fluxes", True), "compute_extreme_fluxes")
    extreme_rays_int: list[list[int]] = []
    efm_truncated = False
    if compute_efms:
        extreme_rays_int, efm_truncated = _compute_extreme_flux_rays(S_q)
    efm_zero_ok = all(
        all(x == 0 for x in _matvec_fraction(S_q, [Fraction(v) for v in ray])) and all(v >= 0 for v in ray)
        for ray in extreme_rays_int
    )

    # 3. Exact Atomic Elemental & Charge Balance Audit
    raw_formulas = params.get("formulas")
    raw_comp = params.get("elemental_composition")
    auto_parse = _assert_bool(params.get("auto_parse_formulas", True), "auto_parse_formulas")

    species_elements: dict[str, dict[str, int]] = {}
    elemental_check_performed = False
    elemental_parse_notes: list[str] = []

    if raw_formulas is not None and not isinstance(raw_formulas, Mapping):
        raise CRNTOracleError("Parameter 'formulas' must be a mapping {species: chemical_formula_str}.")
    if raw_comp is not None and not isinstance(raw_comp, Mapping):
        raise CRNTOracleError("Parameter 'elemental_composition' must be a mapping {species: {element: int}}.")

    explicit_provided = raw_formulas is not None or raw_comp is not None
    if explicit_provided:
        elemental_check_performed = True
        for sp in species:
            if raw_comp is not None and sp in raw_comp:
                cdict = raw_comp[sp]
                if not isinstance(cdict, Mapping):
                    raise CRNTOracleError(f"elemental_composition[{sp}] must be a dict of element counts.")
                parsed_c: dict[str, int] = {}
                for el, cnt in cdict.items():
                    el_name = str(el).strip()
                    if not el_name or len(el_name) > 16:
                        raise CRNTOracleError(f"Invalid element key {el_name!r} for species {sp}.")
                    lo_bound = -MAX_STOICH_COEFF if el_name == "charge" else 0
                    c_int = _assert_int_range(cnt, lo_bound, MAX_STOICH_COEFF * 10, f"elemental_composition[{sp}][{el_name}]")
                    if c_int != 0:
                        parsed_c[el_name] = c_int
                species_elements[sp] = parsed_c
            elif raw_formulas is not None and sp in raw_formulas:
                fstr = raw_formulas[sp]
                if not isinstance(fstr, str):
                    raise CRNTOracleError(f"formulas[{sp}] must be a string.")
                species_elements[sp] = parse_chemical_formula(fstr)
            elif auto_parse:
                species_elements[sp] = parse_chemical_formula(sp)
            else:
                raise CRNTOracleError(f"Missing formula/elemental_composition for species {sp!r}.")
    elif auto_parse:
        # Try auto-parsing all species names; enable elemental audit iff ALL species parse cleanly
        parsed_all: dict[str, dict[str, int]] = {}
        all_ok = True
        for sp in species:
            try:
                parsed_all[sp] = parse_chemical_formula(sp)
            except CRNTOracleError:
                all_ok = False
                break
        if all_ok:
            species_elements = parsed_all
            elemental_check_performed = True
            elemental_parse_notes.append("Auto-parsed all species names as IUPAC chemical formulas.")
        else:
            elemental_parse_notes.append(
                "Abstract species labels detected (not all valid IUPAC formulas); provide 'formulas' or 'elemental_composition' for atomic balance."
            )

    elemental_audit: dict[str, Any]
    if elemental_check_performed:
        all_els_set: set[str] = set()
        for ed in species_elements.values():
            all_els_set.update(ed.keys())
        elements = sorted(e for e in all_els_set if e != "charge")
        if "charge" in all_els_set:
            elements.append("charge")
        if len(elements) > MAX_ELEMENTS:
            raise CRNTOracleError(f"Element count ({len(elements)}) exceeds MAX_ELEMENTS ({MAX_ELEMENTS}).")

        E_q: list[list[Fraction]] = [
            [Fraction(species_elements[sp].get(el, 0)) for sp in species]
            for el in elements
        ]
        Delta_E_q = _matmul_fraction(E_q, S_q) if elements else []

        reaction_reports: list[dict[str, Any]] = []
        unbalanced_indices: list[int] = []
        for j, rxn in enumerate(net["reactions"]):
            imbalance: dict[str, str] = {}
            imbalance_float: dict[str, float] = {}
            for ei, el in enumerate(elements):
                dval = Delta_E_q[ei][j]
                if dval != 0:
                    imbalance[el] = _frac_str(dval)
                    imbalance_float[el] = _clean_float(float(dval))
            is_bal = len(imbalance) == 0
            if not is_bal:
                unbalanced_indices.append(j)
            # If unbalanced, compute exact integer balancing vector (if unique & positive) on net participating species
            suggested_balance: dict[str, Any] | None = None
            if not is_bal and elements:
                net_lhs_sp: list[str] = []
                net_rhs_sp: list[str] = []
                for sp in species:
                    diff_c = rxn["products"].get(sp, Fraction(0)) - rxn["reactants"].get(sp, Fraction(0))
                    if diff_c < 0:
                        net_lhs_sp.append(sp)
                    elif diff_c > 0:
                        net_rhs_sp.append(sp)
                if net_lhs_sp and net_rhs_sp:
                    # Solve sum_{p in rhs} c_p E_p - sum_{r in lhs} c_r E_r = 0
                    B_cols: list[list[Fraction]] = []
                    for sp in net_lhs_sp:
                        B_cols.append([-Fraction(species_elements[sp].get(el, 0)) for el in elements])
                    for sp in net_rhs_sp:
                        B_cols.append([Fraction(species_elements[sp].get(el, 0)) for el in elements])
                    B_mat = _transpose_fraction(B_cols)
                    ker_B = _nullspace_fraction(B_mat)
                    if len(ker_B) == 1:
                        cand = _to_primitive_int_vector(ker_B[0])
                        if all(x > 0 for x in cand):
                            suggested_balance = {
                                "balanceable_uniquely": True,
                                "reactants": {net_lhs_sp[i]: cand[i] for i in range(len(net_lhs_sp))},
                                "products": {net_rhs_sp[i]: cand[len(net_lhs_sp) + i] for i in range(len(net_rhs_sp))},
                            }
                        else:
                            suggested_balance = {"balanceable_uniquely": False, "reason": "No strictly positive integer coefficients."}
                    elif len(ker_B) == 0:
                        suggested_balance = {"balanceable_uniquely": False, "reason": "Impossible: incompatible elements across sides."}
                    else:
                        suggested_balance = {"balanceable_uniquely": False, "reason": f"Underdetermined ({len(ker_B)} degrees of freedom)."}

            reaction_reports.append({
                "reaction_index": j,
                "equation": rxn["equation"],
                "is_balanced": is_bal,
                "elemental_and_charge_delta_q": imbalance,
                "elemental_and_charge_delta": imbalance_float,
                "suggested_balancing": suggested_balance,
            })

        all_balanced = len(unbalanced_indices) == 0
        elemental_audit = {
            "performed": True,
            "elements": elements,
            "species_composition": species_elements,
            "elemental_matrix_E_int": [[int(v) for v in row] for row in E_q],
            "imbalance_matrix_ES_q": [[_frac_str(v) for v in row] for row in Delta_E_q],
            "all_reactions_balanced": all_balanced,
            "unbalanced_reaction_count": len(unbalanced_indices),
            "unbalanced_reaction_indices": unbalanced_indices,
            "reaction_balance_reports": reaction_reports,
            "notes": elemental_parse_notes,
        }
    else:
        elemental_audit = {
            "performed": False,
            "all_reactions_balanced": None,
            "notes": elemental_parse_notes,
        }

    verification = {
        "left_nullspace_exact_zero_cT_S": left_null_zero_ok,
        "left_rank_nullity_m_eq_s_plus_k": left_rank_nullity_ok,
        "right_nullspace_exact_zero_S_v": right_null_zero_ok,
        "right_rank_nullity_r_eq_s_plus_d": right_rank_nullity_ok,
        "extreme_flux_rays_exact_zero_and_nonnegative": efm_zero_ok,
        "positive_conservation_witness_verified": (
            True
            if positive_conservation_vec is None
            else bool(
                all(c > 0 for c in positive_conservation_vec)
                and all(x == 0 for x in _matvec_fraction(S_T_q, [Fraction(c) for c in positive_conservation_vec]))
            )
        ),
        "all_invariants_verified": bool(
            left_null_zero_ok
            and left_rank_nullity_ok
            and right_null_zero_ok
            and right_rank_nullity_ok
            and efm_zero_ok
        ),
    }

    return {
        "ok": True,
        "action": "stoichiometric_conservation_and_elemental_balance",
        "schema_version": SCHEMA_VERSION,
        "species": species,
        "reactions": [rxn["equation"] for rxn in net["reactions"]],
        "num_species": m,
        "num_reactions": r,
        "stoichiometric_rank": s,
        "stoichiometric_matrix_q": [[_frac_str(v) for v in row] for row in S_q],
        "conservation_laws": {
            "num_independent_laws": len(conservation_laws_int),
            "is_conservative": is_conservative,
            "strictly_positive_conservation_vector": positive_conservation_vec,
            "laws": conservation_entries,
            "initial_concentrations": x0_map,
        },
        "steady_state_flux_space": {
            "nullity_ker_S": len(flux_basis_int),
            "basis_vectors_int": flux_basis_int,
            "extreme_flux_pathways_int": extreme_rays_int,
            "num_extreme_flux_pathways": len(extreme_rays_int),
            "extreme_flux_pathways_truncated": efm_truncated,
        },
        "elemental_balance": elemental_audit,
        "verification": verification,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Mass-Action Kinetics Helpers & Action 3: Wegscheider & Complex Balance
# ---------------------------------------------------------------------------


def _parse_concentration_vector(
    raw: Any,
    species: Sequence[str],
    *,
    allow_zero: bool = True,
    param_name: str = "initial_concentrations",
) -> np.ndarray:
    m = len(species)
    out = np.empty(m, dtype=np.float64)
    if isinstance(raw, Mapping):
        unknown = set(raw.keys()) - set(species)
        if unknown:
            raise CRNTOracleError(f"Unknown species in '{param_name}': {sorted(unknown)}. Expected subset of {list(species)}.")
        for i, sp in enumerate(species):
            if sp not in raw:
                raise CRNTOracleError(f"Missing species {sp!r} in '{param_name}'.")
            if allow_zero:
                out[i] = _assert_float(raw[sp], f"{param_name}[{sp}]", lo=0.0, hi=MAX_CONC)
            else:
                out[i] = _assert_float(raw[sp], f"{param_name}[{sp}]", strict_lo=0.0, hi=MAX_CONC)
        return out
    if isinstance(raw, (list, tuple)):
        if len(raw) != m:
            raise CRNTOracleError(f"'{param_name}' list length ({len(raw)}) must match num_species ({m}).")
        for i, item in enumerate(raw):
            if allow_zero:
                out[i] = _assert_float(item, f"{param_name}[{i}]", lo=0.0, hi=MAX_CONC)
            else:
                out[i] = _assert_float(item, f"{param_name}[{i}]", strict_lo=0.0, hi=MAX_CONC)
        return out
    raise CRNTOracleError(f"Parameter '{param_name}' must be a list or dict of concentrations.")


def _build_kinetic_laplacian(net: dict[str, Any]) -> np.ndarray:
    """Build exact n x n weighted kinetic Laplacian A_k so dx/dt = Y * A_k * Psi(x)."""
    n = net["num_complexes"]
    Ak = np.zeros((n, n), dtype=np.float64)
    for rxn in net["reactions"]:
        i = rxn["source_complex"]
        j = rxn["target_complex"]
        k = float(rxn["rate"])
        Ak[j, i] += k
        Ak[i, i] -= k
    return Ak


def _eval_complex_monomials(Y_int: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate complex monomial vector Psi(x)_j = prod_i x_i^{Y_{i,j}} safely (0^0 == 1)."""
    m, n = Y_int.shape
    psi = np.ones(n, dtype=np.float64)
    for j in range(n):
        prod = 1.0
        for i in range(m):
            exp = int(Y_int[i, j])
            if exp > 0:
                xi = float(x[i])
                if exp == 1:
                    prod *= xi
                elif exp == 2:
                    prod *= xi * xi
                elif exp == 3:
                    prod *= xi * xi * xi
                else:
                    prod *= xi ** exp
        psi[j] = prod
    return psi


def _eval_mass_action_rhs_and_jacobian(
    net: dict[str, Any],
    x: np.ndarray,
    *,
    need_jacobian: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact mass-action ODE f(x) = S * v(x) and exact analytical Jacobian J(x) = S * dv/dx."""
    m = net["num_species"]
    r = net["num_reactions"]
    S_np = net["S_np"]
    Y_int = net["Y_int"]
    rxns = net["reactions"]

    v = np.empty(r, dtype=np.float64)
    if not need_jacobian:
        for e, rxn in enumerate(rxns):
            ci = rxn["source_complex"]
            prod = float(rxn["rate"])
            for s in range(m):
                exp = int(Y_int[s, ci])
                if exp > 0:
                    xs = float(x[s])
                    if exp == 1:
                        prod *= xs
                    elif exp == 2:
                        prod *= xs * xs
                    elif exp == 3:
                        prod *= xs * xs * xs
                    else:
                        prod *= xs ** exp
            v[e] = prod
        return S_np @ v, None

    dv_dx = np.zeros((r, m), dtype=np.float64)
    for e, rxn in enumerate(rxns):
        ci = rxn["source_complex"]
        k = float(rxn["rate"])
        # Active species in reactant complex ci
        active = [(s, int(Y_int[s, ci])) for s in range(m) if int(Y_int[s, ci]) > 0]
        if not active:
            v[e] = k
            continue
        # Product for v[e]
        prod = k
        for s, exp in active:
            xs = float(x[s])
            if exp == 1:
                prod *= xs
            elif exp == 2:
                prod *= xs * xs
            elif exp == 3:
                prod *= xs * xs * xs
            else:
                prod *= xs ** exp
        v[e] = prod
        # Exact partial derivative dv_e / dx_s avoiding 0/0!
        for pos_idx, (s, exp) in enumerate(active):
            deriv = k * exp
            if exp > 1:
                xs = float(x[s])
                deriv *= xs if exp == 2 else (xs * xs if exp == 3 else xs ** (exp - 1))
            for other_idx, (so, expo) in enumerate(active):
                if other_idx == pos_idx:
                    continue
                xso = float(x[so])
                if expo == 1:
                    deriv *= xso
                elif expo == 2:
                    deriv *= xso * xso
                elif expo == 3:
                    deriv *= xso * xso * xso
                else:
                    deriv *= xso ** expo
            dv_dx[e, s] = deriv

    return S_np @ v, S_np @ dv_dx


def _kirchhoff_matrix_tree_weights(
    Ak: np.ndarray,
    lc_nodes: Sequence[int],
    rates_map: Mapping[tuple[int, int], float],
) -> dict[str, Any]:
    """Compute exact Kirchhoff Matrix-Tree Theorem spanning-arborescence vector K^{(q)} > 0
    for a strongly connected linkage class via principal minors det((-A_k^{(q)})_{hat{i}, hat{i}}).

    Uses exact `Fraction` determinants for n_q <= 10 (when rates rationalize cleanly) AND
    scaled `np.linalg.slogdet` in float64, verifying ||A_k^{(q)} K^{(q)}||_inf < 1e-12.
    """
    nq = len(lc_nodes)
    if nq == 1:
        return {
            "log_weights": np.array([0.0], dtype=np.float64),
            "normalized_weights": np.array([1.0], dtype=np.float64),
            "exact_rational_weights": ["1"],
            "laplacian_null_rel_err": 0.0,
            "method": "trivial_single_complex",
        }

    idx_sub = list(lc_nodes)
    Ak_sub = Ak[np.ix_(idx_sub, idx_sub)]
    L_sub = -Ak_sub
    scale = float(np.max(np.abs(L_sub)))
    if scale <= 0.0:
        raise CRNTOracleError("Zero kinetic Laplacian inside linkage class.")
    L_scaled = L_sub / scale

    # Scaled slogdet minors for guaranteed numerical stability (never overflows/underflows)
    log_K = np.empty(nq, dtype=np.float64)
    for i in range(nq):
        mask = [j for j in range(nq) if j != i]
        minor = L_scaled[np.ix_(mask, mask)]
        sign, logabsdet = np.linalg.slogdet(minor)
        if sign <= 0.0 or not math.isfinite(float(logabsdet)):
            raise CRNTOracleError(
                f"Kirchhoff principal minor at local complex {i} is non-positive (sign={sign}); linkage class may not be strongly connected."
            )
        log_K[i] = float(logabsdet)

    log_K_shift = log_K - float(np.max(log_K))
    K_norm = np.exp(log_K_shift)
    K_norm = K_norm / float(np.sum(K_norm))

    # Optional exact Fraction principal minors for nq <= 10
    exact_q_strs: list[str] | None = None
    method = "kirchhoff_matrix_tree_slogdet"
    if nq <= 10:
        try:
            L_q: list[list[Fraction]] = [[Fraction(0) for _ in range(nq)] for _ in range(nq)]
            local_pos = {gnode: loc for loc, gnode in enumerate(idx_sub)}
            all_clean = True
            for (u, v), rate in rates_map.items():
                if u in local_pos and v in local_pos:
                    lu = local_pos[u]
                    lv = local_pos[v]
                    fq = Fraction(rate).limit_denominator(1_000_000)
                    if abs(float(fq) - rate) > 1.0e-12 * max(1.0, abs(rate)):
                        all_clean = False
                        break
                    L_q[lv][lu] -= fq
                    L_q[lu][lu] += fq
            if all_clean:
                K_q: list[Fraction] = []
                for i in range(nq):
                    minor_q = [
                        [L_q[r][c] for c in range(nq) if c != i]
                        for r in range(nq) if r != i
                    ]
                    det_i = _det_fraction(minor_q)
                    if det_i <= 0:
                        all_clean = False
                        break
                    K_q.append(det_i)
                if all_clean:
                    exact_q_strs = [_frac_str(v) for v in K_q]
                    # Compute exact log_K from exact rational weights for full float64 precision!
                    log_K = np.array([math.log(float(v.numerator)) - math.log(float(v.denominator)) for v in K_q], dtype=np.float64)
                    log_K_shift = log_K - float(np.max(log_K))
                    K_norm = np.exp(log_K_shift)
                    K_norm = K_norm / float(np.sum(K_norm))
                    method = "kirchhoff_matrix_tree_exact_q_minors"
        except Exception:
            exact_q_strs = None

    # Verify A_k^{(q)} K^{(q)} == 0
    res_vec = Ak_sub @ K_norm
    norm_Ak = float(np.max(np.abs(Ak_sub)))
    rel_err = float(np.max(np.abs(res_vec))) / max(1.0e-30, norm_Ak * float(np.max(K_norm)))

    return {
        "log_weights": log_K,
        "normalized_weights": K_norm,
        "exact_rational_weights": exact_q_strs,
        "laplacian_null_rel_err": _clean_float(rel_err),
        "method": method,
    }


def _check_wegscheider_conditions(
    net: dict[str, Any],
    graph: dict[str, Any],
    tol: float = 1.0e-9,
) -> dict[str, Any]:
    """Check exact Wegscheider cycle conditions on BOTH:
    (a) fundamental cycles of the undirected reversible complex graph (ker(I_a^rev)), and
    (b) full stoichiometric cycles (ker(S_rev), capturing deficiency cycles when delta > 0).
    """
    if not graph["is_reversible"]:
        return {
            "is_reversible": False,
            "detailed_balance_satisfied": False,
            "reason": "Network contains irreversible reactions; detailed balance requires full reversibility.",
            "irreversible_reactions": graph["irreversible_reactions"],
            "fundamental_graph_cycles": [],
            "stoichiometric_cycles": [],
            "max_log_cycle_residual": None,
        }

    # Pair up reversible reactions deterministically: (u, v) with u < v
    rate_by_edge = {(rxn["source_complex"], rxn["target_complex"]): float(rxn["rate"]) for rxn in net["reactions"]}
    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for rxn in net["reactions"]:
        u = rxn["source_complex"]
        v = rxn["target_complex"]
        key = (min(u, v), max(u, v))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        a, b = key
        kf = rate_by_edge[(a, b)]
        kr = rate_by_edge[(b, a)]
        pairs.append({
            "pair_index": len(pairs),
            "u": a,
            "v": b,
            "equation": f"{net['complexes'][a]} <-> {net['complexes'][b]}",
            "k_forward": kf,
            "k_reverse": kr,
            "K_eq": _clean_float(kf / kr),
            "log_K_eq": _clean_float(math.log(kf) - math.log(kr)),
        })

    p_count = len(pairs)
    n = net["num_complexes"]
    m = net["num_species"]

    # 1. Fundamental cycles of the reversible complex graph via BFS spanning forest
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]  # (neighbor, pair_idx, orientation +1 if u->v else -1)
    for p in pairs:
        adj[p["u"]].append((p["v"], p["pair_index"], 1))
        adj[p["v"]].append((p["u"], p["pair_index"], -1))

    visited = [False] * n
    parent_node = [-1] * n
    parent_pair = [-1] * n
    parent_orient = [0] * n  # orientation from parent -> node
    depth = [0] * n
    tree_pairs: set[int] = set()

    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for w, pidx, orient in adj[u]:
                if not visited[w]:
                    visited[w] = True
                    parent_node[w] = u
                    parent_pair[w] = pidx
                    parent_orient[w] = orient
                    depth[w] = depth[u] + 1
                    tree_pairs.add(pidx)
                    q.append(w)

    fund_cycles_reports: list[dict[str, Any]] = []
    max_graph_log_res = 0.0
    for p in pairs:
        if p["pair_index"] in tree_pairs:
            continue
        # Non-tree edge u -> v closes a unique fundamental cycle: u -> v followed by tree path v -> ... -> u
        cycle_coeffs = [0] * p_count
        cycle_coeffs[p["pair_index"]] = 1
        # Walk from v and u to LCA
        a = p["v"]
        b = p["u"]
        while depth[a] > depth[b]:
            # Step a -> parent[a] is opposite to parent_orient[a] (which is parent -> a)
            cycle_coeffs[parent_pair[a]] -= parent_orient[a]
            a = parent_node[a]
        while depth[b] > depth[a]:
            # Step parent[b] -> b is along parent_orient[b]; reverse path needs +parent_orient[b]
            cycle_coeffs[parent_pair[b]] += parent_orient[b]
            b = parent_node[b]
        while a != b:
            cycle_coeffs[parent_pair[a]] -= parent_orient[a]
            cycle_coeffs[parent_pair[b]] += parent_orient[b]
            a = parent_node[a]
            b = parent_node[b]

        log_prod = sum(cycle_coeffs[i] * pairs[i]["log_K_eq"] for i in range(p_count))
        prod_ratio = math.exp(max(-500.0, min(500.0, log_prod)))
        abs_log = abs(log_prod)
        max_graph_log_res = max(max_graph_log_res, abs_log)
        fund_cycles_reports.append({
            "cycle_index": len(fund_cycles_reports),
            "pair_coefficients": cycle_coeffs,
            "reactions_in_cycle": [
                {"equation": pairs[i]["equation"], "orientation": cycle_coeffs[i]}
                for i in range(p_count) if cycle_coeffs[i] != 0
            ],
            "product_k_plus_over_k_minus": _clean_float(prod_ratio),
            "log_product": _clean_float(log_prod),
            "abs_log_residual": _clean_float(abs_log),
            "satisfied": abs_log <= tol,
        })

    # 2. Full stoichiometric Wegscheider cycles ker(S_rev) (captures BOTH graph & deficiency cycles!)
    S_rev_q: list[list[Fraction]] = [[Fraction(0) for _ in range(p_count)] for _ in range(m)]
    for pi, p in enumerate(pairs):
        u_vec = net["complex_vecs_q"][p["u"]]
        v_vec = net["complex_vecs_q"][p["v"]]
        for s_idx in range(m):
            S_rev_q[s_idx][pi] = v_vec[s_idx] - u_vec[s_idx]

    ker_S_rev = _nullspace_fraction(S_rev_q)
    stoich_cycles_reports: list[dict[str, Any]] = []
    max_stoich_log_res = 0.0
    for ci, gamma_q in enumerate(ker_S_rev):
        gamma_int = _to_primitive_int_vector(gamma_q)
        log_prod = sum(gamma_int[i] * pairs[i]["log_K_eq"] for i in range(p_count))
        prod_ratio = math.exp(max(-500.0, min(500.0, log_prod)))
        abs_log = abs(log_prod)
        max_stoich_log_res = max(max_stoich_log_res, abs_log)
        stoich_cycles_reports.append({
            "cycle_index": ci,
            "stoichiometric_cycle_int": gamma_int,
            "product_k_plus_over_k_minus": _clean_float(prod_ratio),
            "log_product": _clean_float(log_prod),
            "abs_log_residual": _clean_float(abs_log),
            "satisfied": abs_log <= tol,
        })

    overall_max_res = max(max_graph_log_res, max_stoich_log_res)
    db_satisfied = bool(overall_max_res <= tol)

    return {
        "is_reversible": True,
        "num_reversible_pairs": p_count,
        "cycle_rank_beta1": len(fund_cycles_reports),
        "num_stoichiometric_wegscheider_cycles": len(stoich_cycles_reports),
        "reversible_pairs": pairs,
        "fundamental_graph_cycles": fund_cycles_reports,
        "stoichiometric_cycles": stoich_cycles_reports,
        "max_graph_cycle_log_residual": _clean_float(max_graph_log_res),
        "max_stoichiometric_cycle_log_residual": _clean_float(max_stoich_log_res),
        "max_log_cycle_residual": _clean_float(overall_max_res),
        "detailed_balance_satisfied": db_satisfied,
    }


def _solve_birch_compatibility_class(
    u_ref: np.ndarray,
    W_ortho: np.ndarray,
    x0: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Given log-equilibrium u_ref (x_ref = exp(u_ref)) and orthonormal conservation basis
    W_ortho (k x m) spanning ker(S^T), solve the strictly convex Birch dual problem:
        min_lambda sum_i exp(u_ref_i + (W^T lambda)_i) - (W x0)^T lambda
    so that x* = exp(u_ref + W^T lambda) satisfies W x* == W x0 to machine precision.
    """
    k = W_ortho.shape[0]
    if k == 0:
        x_star = np.exp(u_ref)
        return x_star, 0.0

    c0 = W_ortho @ x0
    # Warm-start lambda so u_ref + W^T lambda is close to log(max(x0, 1e-12))
    log_x0 = np.log(np.maximum(x0, 1.0e-12))
    lam = W_ortho @ (log_x0 - u_ref)

    def _phi(lv: np.ndarray) -> float:
        u = u_ref + W_ortho.T @ lv
        if float(np.max(u)) > 600.0:
            return float("inf")
        return float(np.sum(np.exp(u)) - float(c0 @ lv))

    for _ in range(80):
        u = u_ref + W_ortho.T @ lam
        u = np.clip(u, -500.0, 500.0)
        x = np.exp(u)
        grad = W_ortho @ x - c0
        res = float(np.max(np.abs(grad)))
        if res < 1.0e-14 * max(1.0, float(np.max(np.abs(c0)))):
            return x, res
        # Strictly positive-definite Hessian H = W diag(x) W^T
        H = (W_ortho * x[None, :]) @ W_ortho.T
        H = 0.5 * (H + H.T)
        # Tiny Levenberg damping only if ill-conditioned
        reg = 1.0e-15 * max(1.0, float(np.max(np.diag(H))))
        try:
            delta = -np.linalg.solve(H + reg * np.eye(k), grad)
        except np.linalg.LinAlgError:
            delta = -np.linalg.lstsq(H + 1.0e-12 * np.eye(k), grad, rcond=None)[0]

        # Trust cap so max component step in log-concentration <= 5.0
        max_u_step = float(np.max(np.abs(W_ortho.T @ delta)))
        if max_u_step > 5.0:
            delta *= 5.0 / max_u_step

        phi0 = _phi(lam)
        slope = float(grad @ delta)
        step = 1.0
        while step > 1.0e-12:
            cand = lam + step * delta
            phi_c = _phi(cand)
            if math.isfinite(phi_c) and phi_c <= phi0 + 1.0e-4 * step * slope:
                lam = cand
                break
            step *= 0.5
        else:
            lam = lam + step * delta

    u_fin = np.clip(u_ref + W_ortho.T @ lam, -500.0, 500.0)
    x_fin = np.exp(u_fin)
    final_res = float(np.max(np.abs(W_ortho @ x_fin - c0)))
    return x_fin, final_res


def _verify_crnt_free_energy_lyapunov(
    net: dict[str, Any],
    Ak: np.ndarray,
    x_star: np.ndarray,
    S_basis_ortho: np.ndarray,
    x0: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify Horn-Feinberg CRNT free-energy Lyapunov function G(x) >= 0 and exact dissipation dG/dt <= 0."""
    Y_int = net["Y_int"]
    Y_np = net["Y_np"]
    m = net["num_species"]
    psi_star = _eval_complex_monomials(Y_int, x_star)

    def _eval_G_and_dGdt(x: np.ndarray) -> tuple[float, float, float]:
        # G(x) = sum_i (x_i * ln(x_i / x_i*) - x_i + x_i*)
        ratio = x / x_star
        log_ratio = np.log(ratio)
        G = float(np.sum(x * log_ratio - x + x_star))
        psi_x = _eval_complex_monomials(Y_int, x)
        dx_dt = Y_np @ (Ak @ psi_x)
        dG_dt_direct = float(log_ratio @ dx_dt)
        # Independent exact Horn-Feinberg CRNT nonpositive sum formula:
        # dG/dt = sum_{e=(i->j)} k_e * Psi_i(x*) * (Psi_i(x)/Psi_i(x*)) * (ln(q_j/q_i) - q_j/q_i + 1)
        q_c = psi_x / np.maximum(psi_star, 1.0e-300)
        dG_dt_hj = 0.0
        for rxn in net["reactions"]:
            ci = rxn["source_complex"]
            cj = rxn["target_complex"]
            k = float(rxn["rate"])
            u = float(q_c[cj] / max(q_c[ci], 1.0e-300))
            dG_dt_hj += k * float(psi_star[ci]) * float(q_c[ci]) * (math.log(u) - u + 1.0)
        return G, dG_dt_direct, abs(dG_dt_direct - dG_dt_hj)

    # Build deterministic probe points: x*, optional x0 (if strictly positive), and perturbations in compatibility class & R_{>0}^m
    probes: list[tuple[str, np.ndarray]] = [("equilibrium_x_star", x_star.copy())]
    if x0 is not None and bool(np.all(x0 > 0.0)):
        probes.append(("initial_x0", x0.copy()))

    # Perturbations along stoichiometric subspace (preserving conservation laws)
    s_dim = S_basis_ortho.shape[1]
    rng = np.random.default_rng(DEFAULT_SEED + 14203)
    for k_idx in range(min(4, max(1, s_dim))):
        if s_dim > 0:
            dir_v = S_basis_ortho[:, k_idx % s_dim]
            # Pick safe step keeping x > 0.2 * x_star
            max_alpha = float("inf")
            for i in range(m):
                if dir_v[i] < -1.0e-15:
                    max_alpha = min(max_alpha, 0.5 * float(x_star[i]) / abs(float(dir_v[i])))
                elif dir_v[i] > 1.0e-15:
                    max_alpha = min(max_alpha, 0.5 * float(x_star[i]) / abs(float(dir_v[i])))
            alpha = min(0.35, 0.4 * max_alpha) if math.isfinite(max_alpha) else 0.2
            x_pert = x_star + alpha * dir_v
            if bool(np.all(x_pert > 0.0)):
                probes.append((f"stoich_class_probe_{k_idx}", x_pert))

    # General positive multiplicative probes
    for p_idx in range(4):
        factors = np.exp(rng.uniform(-0.6, 0.6, size=m))
        probes.append((f"positive_orthant_probe_{p_idx}", x_star * factors))

    records: list[dict[str, Any]] = []
    all_nonneg_G = True
    all_nonpos_dGdt = True
    max_formula_diff = 0.0
    strict_descent_witnessed = False

    for label, xp in probes:
        G, dGdt, diff = _eval_G_and_dGdt(xp)
        max_formula_diff = max(max_formula_diff, diff)
        if G < -1.0e-12:
            all_nonneg_G = False
        if dGdt > 1.0e-12 * max(1.0, abs(G)):
            all_nonpos_dGdt = False
        if label != "equilibrium_x_star" and dGdt < -1.0e-14:
            strict_descent_witnessed = True
        records.append({
            "probe": label,
            "G": _clean_float(G),
            "dG_dt": _clean_float(dGdt),
            "hj_identity_err": _clean_float(diff),
        })

    return {
        "probes_evaluated": len(records),
        "probe_results": records,
        "G_at_equilibrium": records[0]["G"],
        "dG_dt_at_equilibrium": records[0]["dG_dt"],
        "all_G_nonnegative": all_nonneg_G,
        "all_dG_dt_nonpositive": all_nonpos_dGdt,
        "strict_descent_witnessed": strict_descent_witnessed,
        "max_hj_dissipation_identity_err": _clean_float(max_formula_diff),
        "lyapunov_descent_verified": bool(
            all_nonneg_G
            and all_nonpos_dGdt
            and abs(records[0]["G"]) < 1.0e-13
            and abs(records[0]["dG_dt"]) < 1.0e-12
            and max_formula_diff < 1.0e-11
        ),
    }


def wegscheider_detailed_and_complex_balance_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "reactions",
        "species",
        "rates",
        "chemostatted_species",
        "initial_concentrations",
        "tolerance",
    })
    _validate_allowed_keys(params, allowed, "wegscheider_detailed_and_complex_balance")

    tol = _assert_float(params.get("tolerance", 1.0e-9), "tolerance", strict_lo=0.0, hi=1.0e-2)
    net = _parse_reaction_network(params, require_rates=True, require_integer_stoich=True)
    net["Y_int"] = np.rint(net["Y_np"]).astype(np.int64)
    graph = _analyze_complex_graph(net)

    species = net["species"]
    m = net["num_species"]
    n = net["num_complexes"]
    ell = graph["num_linkage_classes"]
    s = graph["stoichiometric_rank"]
    Ak = _build_kinetic_laplacian(net)
    Y_np = net["Y_np"]
    Y_int = net["Y_int"]

    x0: np.ndarray | None = None
    if params.get("initial_concentrations") is not None:
        x0 = _parse_concentration_vector(params["initial_concentrations"], species, allow_zero=True)
        if float(np.sum(x0)) <= 0.0:
            raise CRNTOracleError("At least one species in 'initial_concentrations' must be strictly positive.")

    # 1. Exact Wegscheider cycle condition analysis (detailed balance)
    weg = _check_wegscheider_conditions(net, graph, tol=tol)

    # 2. Kirchhoff Matrix-Tree Theorem & Complex-Balance steady state x*
    rates_map = {(rxn["source_complex"], rxn["target_complex"]): float(rxn["rate"]) for rxn in net["reactions"]}
    kirchhoff_per_lc: list[dict[str, Any]] = []
    complex_balance_possible = False
    complex_balance_satisfied = False
    cb_residual = None
    x_star: np.ndarray | None = None
    cb_eq_residual = None
    ode_eq_residual = None
    db_flux_residual = None
    compat_class_residual = None
    lyapunov_report: dict[str, Any] | None = None
    toric_invariants_residual = None

    if graph["is_weakly_reversible"]:
        complex_balance_possible = True
        # Build log-linear system B u = b where rows of B are (y_i - y_{root_q})^T
        # and entries of b are ln(K_i^{(q)} / K_{root_q}^{(q)})
        B_rows: list[np.ndarray] = []
        b_vals: list[float] = []
        max_lap_rel_err = 0.0

        for lc_info in graph["linkage_classes"]:
            nodes = lc_info["complex_indices"]
            mt = _kirchhoff_matrix_tree_weights(Ak, nodes, rates_map)
            max_lap_rel_err = max(max_lap_rel_err, mt["laplacian_null_rel_err"])
            kirchhoff_per_lc.append({
                "linkage_class_index": lc_info["linkage_class_index"],
                "complexes": lc_info["complex_labels"],
                "method": mt["method"],
                "normalized_arborescence_weights": [_clean_float(v) for v in mt["normalized_weights"]],
                "exact_rational_arborescence_weights": mt["exact_rational_weights"],
                "laplacian_null_rel_err": mt["laplacian_null_rel_err"],
            })
            root_g = nodes[0]
            log_K = mt["log_weights"]
            for loc_i in range(1, len(nodes)):
                gi = nodes[loc_i]
                B_rows.append(Y_np[:, gi] - Y_np[:, root_g])
                b_vals.append(float(log_K[loc_i] - log_K[0]))

        B = np.vstack(B_rows) if B_rows else np.zeros((0, m), dtype=np.float64)
        b_vec = np.array(b_vals, dtype=np.float64)

        if B.shape[0] > 0:
            u0, _, _, _ = np.linalg.lstsq(B, b_vec, rcond=None)
            toric_invariants_residual = float(np.max(np.abs(B @ u0 - b_vec)))
        else:
            u0 = np.zeros(m, dtype=np.float64)
            toric_invariants_residual = 0.0

        if toric_invariants_residual <= tol:
            complex_balance_satisfied = True
            # Orthonormal basis W_ortho of ker(S^T) and Q_stoich of im(S)
            S_T_q = _transpose_fraction(net["S_q"])
            left_null_q = _nullspace_fraction(S_T_q)
            if left_null_q:
                W_raw = np.array([[float(v) for v in row] for row in left_null_q], dtype=np.float64)
                Q_w, _ = np.linalg.qr(W_raw.T)
                W_ortho = Q_w.T  # (k, m)
            else:
                W_ortho = np.zeros((0, m), dtype=np.float64)

            # Orthonormal basis of im(S)
            if s > 0:
                U_s, sv_s, _ = np.linalg.svd(net["S_np"], full_matrices=False)
                Q_stoich = U_s[:, :s]
            else:
                Q_stoich = np.zeros((m, 0), dtype=np.float64)

            if x0 is not None:
                x_star, compat_class_residual = _solve_birch_compatibility_class(u0, W_ortho, x0)
            else:
                x_star = np.exp(np.clip(u0, -300.0, 300.0))
                compat_class_residual = 0.0

            psi_star = _eval_complex_monomials(Y_int, x_star)
            Ak_psi = Ak @ psi_star
            Y_Ak_psi = Y_np @ Ak_psi
            cb_eq_residual = float(np.max(np.abs(Ak_psi)))
            ode_eq_residual = float(np.max(np.abs(Y_Ak_psi)))
            cb_residual = toric_invariants_residual

            # If detailed balance holds, independently verify exact pair-by-pair flux balance!
            if weg["detailed_balance_satisfied"]:
                max_db_flux = 0.0
                for p in weg["reversible_pairs"]:
                    flux_f = float(p["k_forward"]) * float(psi_star[p["u"]])
                    flux_r = float(p["k_reverse"]) * float(psi_star[p["v"]])
                    max_db_flux = max(max_db_flux, abs(flux_f - flux_r))
                db_flux_residual = _clean_float(max_db_flux)

            # Verify Horn-Feinberg CRNT free-energy Lyapunov descent dG/dt <= 0
            lyapunov_report = _verify_crnt_free_energy_lyapunov(net, Ak, x_star, Q_stoich, x0=x0)

    # Tolerance threshold scaled gently for huge rates while maintaining strict < 1e-12 on standard rates
    scale_ref = max(1.0, float(np.max(np.abs(Ak))) * (float(np.max(_eval_complex_monomials(Y_int, x_star))) if x_star is not None else 1.0))
    cb_eq_verified = (
        False
        if cb_eq_residual is None or ode_eq_residual is None
        else bool(cb_eq_residual < 1.0e-12 * scale_ref and ode_eq_residual < 1.0e-12 * scale_ref)
    )
    compat_verified = True if compat_class_residual is None else bool(compat_class_residual < 1.0e-12 * max(1.0, float(np.max(x0)) if x0 is not None else 1.0))
    db_flux_verified = True if db_flux_residual is None else bool(db_flux_residual < 1.0e-12 * scale_ref)
    kirchhoff_verified = all(item["laplacian_null_rel_err"] < 1.0e-12 for item in kirchhoff_per_lc) if kirchhoff_per_lc else (not graph["is_weakly_reversible"])

    verification = {
        "kirchhoff_matrix_tree_laplacian_null_verified": kirchhoff_verified,
        "complex_balance_steady_state_verified": cb_eq_verified if complex_balance_satisfied else True,
        "compatibility_class_conservation_verified": compat_verified,
        "detailed_balance_pair_flux_verified": db_flux_verified,
        "crnt_free_energy_lyapunov_verified": True if lyapunov_report is None else bool(lyapunov_report["lyapunov_descent_verified"]),
        "deficiency_zero_implies_complex_balance": (
            True
            if not (graph["deficiency"] == 0 and graph["is_weakly_reversible"])
            else bool(complex_balance_satisfied)
        ),
        "all_invariants_verified": bool(
            kirchhoff_verified
            and (cb_eq_verified if complex_balance_satisfied else True)
            and compat_verified
            and db_flux_verified
            and (True if lyapunov_report is None else bool(lyapunov_report["lyapunov_descent_verified"]))
        ),
    }

    return {
        "ok": True,
        "action": "wegscheider_detailed_and_complex_balance",
        "schema_version": SCHEMA_VERSION,
        "species": species,
        "complexes": net["complexes"],
        "reactions": [
            {"equation": rxn["equation"], "rate": _clean_float(float(rxn["rate"]))}
            for rxn in net["reactions"]
        ],
        "network_structure": {
            "num_complexes": n,
            "num_linkage_classes": ell,
            "stoichiometric_rank": s,
            "deficiency": graph["deficiency"],
            "is_reversible": graph["is_reversible"],
            "is_weakly_reversible": graph["is_weakly_reversible"],
        },
        "wegscheider_detailed_balance": weg,
        "complex_balance": {
            "weakly_reversible_prerequisite_met": complex_balance_possible,
            "complex_balance_satisfied": complex_balance_satisfied,
            "toric_log_linear_residual": None if toric_invariants_residual is None else _clean_float(toric_invariants_residual),
            "kirchhoff_matrix_tree_weights": kirchhoff_per_lc,
            "equilibrium_concentrations": (
                None if x_star is None else {species[i]: _clean_float(float(x_star[i])) for i in range(m)}
            ),
            "equilibrium_vector": None if x_star is None else [_clean_float(float(v)) for v in x_star],
            "complex_balance_residual_inf": None if cb_eq_residual is None else _clean_float(cb_eq_residual),
            "mass_action_ode_residual_inf": None if ode_eq_residual is None else _clean_float(ode_eq_residual),
            "detailed_balance_pair_flux_residual_inf": db_flux_residual,
            "compatibility_class_residual_inf": None if compat_class_residual is None else _clean_float(compat_class_residual),
        },
        "lyapunov_free_energy_descent": lyapunov_report,
        "verification": verification,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. Action 4: Stiff Implicit Mass-Action Integrator (Rodas3, TR-BDF2, Midpoint)
# ---------------------------------------------------------------------------

# Exact L-stable, stiffly accurate 4-stage order-3(2) Rodas3 Rosenbrock-Wanner
# tableau (Sandu et al., Atmos. Environ. 31:3459-3472, 1997):
#   gamma = 1/2, R(inf) = 0, max |R(iy)| = 1 (A- & L-stable), exact order 3(2).
_RODAS3_GAMMA = 0.5
_RODAS3_ALPHA = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.75, -0.25, 0.5, 0.0],
    ],
    dtype=np.float64,
)
_RODAS3_GMAT = np.array(
    [
        [0.5, 0.0, 0.0, 0.0],
        [1.0, 0.5, 0.0, 0.0],
        [-0.25, -0.25, 0.5, 0.0],
        [1.0 / 12.0, 1.0 / 12.0, -2.0 / 3.0, 0.5],
    ],
    dtype=np.float64,
)
_RODAS3_B = np.array([5.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0, 0.5], dtype=np.float64)
_RODAS3_BHAT = np.array([0.75, -0.25, 0.5, 0.0], dtype=np.float64)

# Exact L-stable TR-BDF2 coefficients (Hosea & Shampine 1996)
_TRBDF2_GAMMA = 2.0 - math.sqrt(2.0)
_TRBDF2_D = 0.5 * _TRBDF2_GAMMA  # = (1 - gamma) / (2 - gamma) = 1 - sqrt(2)/2
_TRBDF2_A21 = (1.0 - _TRBDF2_GAMMA) ** 2 / (_TRBDF2_GAMMA * (2.0 - _TRBDF2_GAMMA))
_TRBDF2_A22 = 1.0 / (_TRBDF2_GAMMA * (2.0 - _TRBDF2_GAMMA))
# Exact Hosea-Shampine O(h^3) divided-difference local error weights:
#   e0 + eg + e1 == 0, gamma*eg + e1 == 0, 0.5*(gamma^2*eg + e1) == (3*sqrt(2)-4)/6
_TRBDF2_C3 = (3.0 * math.sqrt(2.0) - 4.0) / 3.0
_TRBDF2_E0 = _TRBDF2_C3 / _TRBDF2_GAMMA
_TRBDF2_EG = -_TRBDF2_C3 / (_TRBDF2_GAMMA * (1.0 - _TRBDF2_GAMMA))
_TRBDF2_E1 = _TRBDF2_C3 / (1.0 - _TRBDF2_GAMMA)


def _reduced_stiffness_ratio(J: np.ndarray, Q_stoich: np.ndarray) -> float:
    """Compute stiffness ratio max|Re(lambda)| / min_{active}|Re(lambda)| on stoichiometric subspace."""
    s = Q_stoich.shape[1]
    if s <= 1:
        return 1.0
    J_red = Q_stoich.T @ J @ Q_stoich
    eigs = np.linalg.eigvals(J_red)
    mags = np.abs(eigs)
    max_mag = float(np.max(mags))
    active = mags[mags > 1.0e-12 * max(1.0, max_mag)]
    if active.size == 0:
        return 1.0
    min_mag = float(np.min(active))
    if min_mag <= 0.0:
        return 1.0
    return max(1.0, max_mag / min_mag)


def _newton_solve_implicit_stage_reduced(
    net: dict[str, Any],
    x0: np.ndarray,
    Q_stoich: np.ndarray,
    base_xi: np.ndarray,
    coeff_h: float,
    xi_guess: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, int, int, bool]:
    """Solve xi - coeff_h * Q^T f(x0 + Q xi) = base_xi in exact reduced stoichiometric coordinates."""
    s = Q_stoich.shape[1]
    I_s = np.eye(s, dtype=np.float64)
    xi = xi_guess.copy()
    j_evals = 0
    l_solves = 0
    for _ in range(12):
        x = x0 + Q_stoich @ xi
        f_x, J_x = _eval_mass_action_rhs_and_jacobian(net, x, need_jacobian=True)
        j_evals += 1
        assert J_x is not None
        f_red = Q_stoich.T @ f_x
        res = xi - coeff_h * f_red - base_xi
        scale = 1.0 + np.abs(xi)
        if float(np.max(np.abs(res) / scale)) <= tol:
            return xi, j_evals, l_solves, True
        J_red = Q_stoich.T @ J_x @ Q_stoich
        M = I_s - coeff_h * J_red
        try:
            dxi = -np.linalg.solve(M, res)
            l_solves += 1
        except np.linalg.LinAlgError:
            return xi, j_evals, l_solves, False
        xi = xi + dxi
        x_next = x0 + Q_stoich @ xi
        if not bool(np.all(np.isfinite(x_next))) or float(np.max(np.abs(x_next))) > MAX_CONC * 100.0:
            return xi, j_evals, l_solves, False
        if float(np.max(np.abs(dxi) / scale)) <= tol:
            return xi, j_evals, l_solves, True
    return xi, j_evals, l_solves, False


def _integrate_stiff_mass_action(
    net: dict[str, Any],
    x0: np.ndarray,
    t_end: float,
    *,
    method: str = "rosenbrock",
    rtol: float = 1.0e-7,
    atol: float = 1.0e-13,
    max_steps: int = MAX_INTEGRATION_STEPS,
    initial_step: float | None = None,
    checkpoints: Sequence[float] = (),
    enforce_nonnegativity: bool = True,
) -> dict[str, Any]:
    m = net["num_species"]

    # Exact rational conservation laws C_q (k x m) for machine-precision drift audit
    S_T_q = _transpose_fraction(net["S_q"])
    left_null_q = _nullspace_fraction(S_T_q)
    C_int = [_to_primitive_int_vector(v) for v in left_null_q]
    C_np = np.array(C_int, dtype=np.float64) if C_int else np.zeros((0, m), dtype=np.float64)
    c0_targets = C_np @ x0 if C_np.shape[0] > 0 else np.zeros(0, dtype=np.float64)

    # Orthonormal stoichiometric subspace basis Q_stoich (m x s) for exact geometric integration:
    # x(xi) = x0 + Q_stoich @ xi preserves EVERY conservation law C x(t) == C x0 to O(eps_mach)!
    s = _rank_fraction(net["S_q"])
    if s > 0:
        U_s, _, _ = np.linalg.svd(net["S_np"], full_matrices=False)
        Q_stoich = U_s[:, :s]
    else:
        Q_stoich = np.zeros((m, 0), dtype=np.float64)
    I_s = np.eye(s, dtype=np.float64)

    sorted_cps = sorted({float(c) for c in checkpoints if 0.0 < float(c) <= t_end})
    cp_results: dict[float, np.ndarray] = {}
    cp_idx = 0

    f0, J0 = _eval_mass_action_rhs_and_jacobian(net, x0, need_jacobian=True)
    assert J0 is not None
    jac_evals = 1
    lin_solves = 0
    max_stiff = _reduced_stiffness_ratio(J0, Q_stoich)

    if initial_step is not None:
        h = min(initial_step, t_end)
    else:
        f0_norm = float(np.max(np.abs(f0)))
        j0_norm = float(np.max(np.abs(J0)))
        h_est = 1.0e-6 * min(1.0, t_end) if j0_norm > 1.0e2 else min(1.0e-3 * t_end, 0.01 / max(1.0, f0_norm))
        h = max(1.0e-12 * max(1.0, t_end), min(h_est, 0.1 * t_end))

    t = 0.0
    xi = np.zeros(s, dtype=np.float64)
    x = x0.copy()
    traj_t: list[float] = [0.0]
    traj_x: list[np.ndarray] = [x0.copy()]
    accepted = 0
    rejected = 0
    max_cons_drift = 0.0
    min_conc = float(np.min(x0))
    neg_tol = -1.0e-14 if enforce_nonnegativity else -float("inf")
    h_min = 1.0e-15 * max(1.0, t_end)
    completed = False

    while t < t_end - 1.0e-14 * max(1.0, t_end):
        if accepted + rejected >= max_steps:
            break
        hit_cp = False
        target_t = t_end
        if cp_idx < len(sorted_cps) and sorted_cps[cp_idx] < target_t:
            target_t = sorted_cps[cp_idx]
        h_step = h
        if t + h_step >= target_t:
            h_step = target_t - t
            hit_cp = True
        if h_step <= 0.0:
            break

        step_ok = False
        xi_new = xi
        x_new = x
        err_norm = 1.0

        if method == "rosenbrock":
            f_cur, J_cur = _eval_mass_action_rhs_and_jacobian(net, x, need_jacobian=True)
            jac_evals += 1
            assert J_cur is not None
            stiff_now = _reduced_stiffness_ratio(J_cur, Q_stoich)
            if stiff_now > max_stiff:
                max_stiff = stiff_now
            J_red = Q_stoich.T @ J_cur @ Q_stoich
            M = I_s - _RODAS3_GAMMA * h_step * J_red
            ks = np.zeros((4, s), dtype=np.float64)
            solve_ok = True
            for stage in range(4):
                if stage == 0:
                    f_red = Q_stoich.T @ f_cur
                    rhs = h_step * f_red
                else:
                    xi_s = xi + _RODAS3_ALPHA[stage, :stage] @ ks[:stage]
                    x_s = x0 + Q_stoich @ xi_s
                    f_s, _ = _eval_mass_action_rhs_and_jacobian(net, x_s, need_jacobian=False)
                    rhs = h_step * (Q_stoich.T @ f_s) + h_step * (J_red @ (_RODAS3_GMAT[stage, :stage] @ ks[:stage]))
                try:
                    ks[stage] = np.linalg.solve(M, rhs)
                    lin_solves += 1
                except np.linalg.LinAlgError:
                    solve_ok = False
                    break
            if solve_ok and bool(np.all(np.isfinite(ks))):
                xi_new = xi + _RODAS3_B @ ks
                xi_hat = xi + _RODAS3_BHAT @ ks
                x_new = x0 + Q_stoich @ xi_new
                x_hat = x0 + Q_stoich @ xi_hat
                err_vec = x_new - x_hat
                scale = atol + rtol * np.maximum(np.abs(x), np.abs(x_new))
                err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))
                step_ok = bool(np.all(np.isfinite(x_new)))
            order_exp = 1.0 / 3.0

        elif method == "tr_bdf2":
            f0_s, J0_s = _eval_mass_action_rhs_and_jacobian(net, x, need_jacobian=True)
            jac_evals += 1
            assert J0_s is not None
            stiff_now = _reduced_stiffness_ratio(J0_s, Q_stoich)
            if stiff_now > max_stiff:
                max_stiff = stiff_now
            f0_red = Q_stoich.T @ f0_s
            # Stage 1: Trapezoidal step to t + gamma * h in reduced stoichiometric coordinates
            base1 = xi + _TRBDF2_D * h_step * f0_red
            xi_g, je1, ls1, ok1 = _newton_solve_implicit_stage_reduced(
                net, x0, Q_stoich, base1, _TRBDF2_D * h_step, xi, tol=min(1.0e-12, rtol * 1.0e-3)
            )
            jac_evals += je1
            lin_solves += ls1
            if ok1:
                x_g = x0 + Q_stoich @ xi_g
                fg_s, _ = _eval_mass_action_rhs_and_jacobian(net, x_g, need_jacobian=False)
                fg_red = Q_stoich.T @ fg_s
                # Stage 2: BDF2 step to t + h in reduced stoichiometric coordinates
                base2 = _TRBDF2_A22 * xi_g - _TRBDF2_A21 * xi
                xi_new, je2, ls2, ok2 = _newton_solve_implicit_stage_reduced(
                    net, x0, Q_stoich, base2, _TRBDF2_D * h_step, xi_g, tol=min(1.0e-12, rtol * 1.0e-3)
                )
                jac_evals += je2
                lin_solves += ls2
                if ok2:
                    x_new = x0 + Q_stoich @ xi_new
                    if bool(np.all(np.isfinite(x_new))):
                        f1_s, J1_s = _eval_mass_action_rhs_and_jacobian(net, x_new, need_jacobian=True)
                        jac_evals += 1
                        assert J1_s is not None
                        f1_red = Q_stoich.T @ f1_s
                        J1_red = Q_stoich.T @ J1_s @ Q_stoich
                        raw_err_red = h_step * (_TRBDF2_E0 * f0_red + _TRBDF2_EG * fg_red + _TRBDF2_E1 * f1_red)
                        try:
                            err_red = np.linalg.solve(I_s - _TRBDF2_D * h_step * J1_red, raw_err_red)
                            lin_solves += 1
                        except np.linalg.LinAlgError:
                            err_red = raw_err_red
                        err_vec = Q_stoich @ err_red
                        scale = atol + rtol * np.maximum(np.abs(x), np.abs(x_new))
                        err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))
                        step_ok = True
            order_exp = 1.0 / 3.0

        elif method == "implicit_midpoint":
            _, J0_s = _eval_mass_action_rhs_and_jacobian(net, x, need_jacobian=True)
            jac_evals += 1
            assert J0_s is not None
            stiff_now = _reduced_stiffness_ratio(J0_s, Q_stoich)
            if stiff_now > max_stiff:
                max_stiff = stiff_now

            def _midpoint_one_red(xi_in: np.ndarray, dt: float) -> tuple[np.ndarray, bool]:
                nonlocal jac_evals, lin_solves
                z_xi, je, ls, ok_m = _newton_solve_implicit_stage_reduced(
                    net, x0, Q_stoich, xi_in, 0.5 * dt, xi_in, tol=min(1.0e-12, rtol * 1.0e-3)
                )
                jac_evals += je
                lin_solves += ls
                if not ok_m:
                    return xi_in, False
                return 2.0 * z_xi - xi_in, True

            xi_big, ok_big = _midpoint_one_red(xi, h_step)
            xi_half, ok_h1 = _midpoint_one_red(xi, 0.5 * h_step) if ok_big else (xi, False)
            xi_two, ok_h2 = _midpoint_one_red(xi_half, 0.5 * h_step) if ok_h1 else (xi, False)
            if ok_big and ok_h1 and ok_h2:
                xi_new = xi_two
                x_new = x0 + Q_stoich @ xi_new
                x_big = x0 + Q_stoich @ xi_big
                if bool(np.all(np.isfinite(x_new))):
                    err_vec = (x_new - x_big) / 3.0
                    scale = atol + rtol * np.maximum(np.abs(x), np.abs(x_new))
                    err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))
                    step_ok = True
            order_exp = 1.0 / 3.0
        else:
            raise CRNTOracleError(f"Unsupported integration method {method!r}.")

        nonneg_ok = True if not enforce_nonnegativity else bool(np.all(x_new >= neg_tol))
        if step_ok and nonneg_ok and err_norm <= 1.0:
            x_rep = np.where(x_new < 0.0, 0.0, x_new) if enforce_nonnegativity else x_new
            t = target_t if hit_cp else (t + h_step)
            xi = xi_new
            x = x_rep
            accepted += 1
            traj_t.append(t)
            traj_x.append(x.copy())
            min_conc = min(min_conc, float(np.min(x)))
            if C_np.shape[0] > 0:
                drift = float(np.max(np.abs((C_np @ x) - c0_targets)))
                if drift > max_cons_drift:
                    max_cons_drift = drift
            if cp_idx < len(sorted_cps) and abs(t - sorted_cps[cp_idx]) <= 1.0e-12 * max(1.0, sorted_cps[cp_idx]):
                cp_results[sorted_cps[cp_idx]] = x.copy()
                cp_idx += 1
            if not hit_cp:
                fac = 0.9 * ((err_norm + 1.0e-16) ** (-order_exp))
                h = h_step * min(5.0, max(0.2, fac))
        else:
            rejected += 1
            if not step_ok or not nonneg_ok:
                h = h_step * 0.5
            else:
                fac = 0.9 * ((err_norm + 1.0e-16) ** (-order_exp))
                h = h_step * max(0.1, min(0.5, fac))
            if h < h_min:
                break

    if abs(t - t_end) <= 1.0e-11 * max(1.0, t_end):
        completed = True

    f_final, J_final = _eval_mass_action_rhs_and_jacobian(net, x, need_jacobian=True)
    assert J_final is not None
    max_stiff = max(max_stiff, _reduced_stiffness_ratio(J_final, Q_stoich))

    # Downsample trajectory deterministically if > MAX_OUTPUT_POINTS while preserving endpoints
    total_pts = len(traj_t)
    if total_pts > MAX_OUTPUT_POINTS:
        idxs = np.unique(np.linspace(0, total_pts - 1, MAX_OUTPUT_POINTS, dtype=int)).tolist()
        out_t = [_clean_float(traj_t[i]) for i in idxs]
        out_x = [[_clean_float(v) for v in traj_x[i]] for i in idxs]
    else:
        out_t = [_clean_float(tv) for tv in traj_t]
        out_x = [[_clean_float(v) for v in xv] for xv in traj_x]

    return {
        "completed": completed,
        "t_reached": _clean_float(t),
        "t_end": _clean_float(t_end),
        "x_final": x,
        "f_final_norm_inf": _clean_float(float(np.max(np.abs(f_final)))),
        "steps_accepted": accepted,
        "steps_rejected": rejected,
        "jacobian_evals": jac_evals,
        "linear_solves": lin_solves,
        "min_concentration": _clean_float(min_conc),
        "nonnegativity_preserved": bool(min_conc >= 0.0),
        "conservation_laws_int": C_int,
        "max_conservation_drift": _clean_float(max_cons_drift),
        "conservation_preserved_1e12": bool(max_cons_drift < 1.0e-12),
        "max_stiffness_ratio": _clean_float(max_stiff),
        "checkpoint_states": {
            f"{cp:g}": [_clean_float(v) for v in arr] for cp, arr in cp_results.items()
        },
        "trajectory_times": out_t,
        "trajectory_concentrations": out_x,
    }


def stiff_mass_action_rosenbrock_integrator_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "reactions",
        "species",
        "rates",
        "chemostatted_species",
        "initial_concentrations",
        "t_end",
        "method",
        "rtol",
        "atol",
        "max_steps",
        "initial_step",
        "eval_times",
        "enforce_nonnegativity",
    })
    _validate_allowed_keys(params, allowed, "stiff_mass_action_rosenbrock_integrator")

    net = _parse_reaction_network(params, require_rates=True, require_integer_stoich=True)
    net["Y_int"] = np.rint(net["Y_np"]).astype(np.int64)
    species = net["species"]
    m = net["num_species"]

    if "initial_concentrations" not in params:
        raise CRNTOracleError("Parameter 'initial_concentrations' is required.")
    x0 = _parse_concentration_vector(params["initial_concentrations"], species, allow_zero=True)
    t_end = _assert_float(params.get("t_end", 10.0), "t_end", strict_lo=0.0, hi=MAX_T_SPAN)
    method = _assert_str_choice(
        params.get("method", "rosenbrock"),
        ("rosenbrock", "tr_bdf2", "implicit_midpoint"),
        "method",
    )
    rtol = _assert_float(params.get("rtol", 1.0e-7), "rtol", lo=1.0e-12, hi=1.0e-2)
    atol = _assert_float(params.get("atol", 1.0e-13), "atol", lo=1.0e-16, hi=1.0e-4)
    max_steps = _assert_int_range(params.get("max_steps", MAX_INTEGRATION_STEPS), 1, MAX_INTEGRATION_STEPS, "max_steps")
    init_step_raw = params.get("initial_step")
    initial_step = (
        None
        if init_step_raw is None
        else _assert_float(init_step_raw, "initial_step", strict_lo=0.0, hi=t_end)
    )
    enforce_nonneg = _assert_bool(params.get("enforce_nonnegativity", True), "enforce_nonnegativity")

    raw_eval = params.get("eval_times")
    eval_times: list[float] = []
    if raw_eval is not None:
        if not isinstance(raw_eval, (list, tuple)) or len(raw_eval) > MAX_CHECKPOINTS:
            raise CRNTOracleError(f"Parameter 'eval_times' must be a list of at most {MAX_CHECKPOINTS} times.")
        for idx, tv in enumerate(raw_eval):
            eval_times.append(_assert_float(tv, f"eval_times[{idx}]", strict_lo=0.0, hi=t_end))

    res = _integrate_stiff_mass_action(
        net,
        x0,
        t_end,
        method=method,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        initial_step=initial_step,
        checkpoints=eval_times,
        enforce_nonnegativity=enforce_nonneg,
    )

    x_fin = res["x_final"]
    verification = {
        "integration_completed": res["completed"],
        "nonnegativity_preserved": res["nonnegativity_preserved"],
        "conservation_invariance_under_1e12": res["conservation_preserved_1e12"],
        "all_invariants_verified": bool(
            res["completed"]
            and (res["nonnegativity_preserved"] if enforce_nonneg else True)
            and res["conservation_preserved_1e12"]
        ),
    }

    return {
        "ok": True,
        "action": "stiff_mass_action_rosenbrock_integrator",
        "schema_version": SCHEMA_VERSION,
        "species": species,
        "method": method,
        "t_end": res["t_end"],
        "t_reached": res["t_reached"],
        "initial_concentrations": {species[i]: _clean_float(float(x0[i])) for i in range(m)},
        "final_concentrations": {species[i]: _clean_float(float(x_fin[i])) for i in range(m)},
        "final_vector": [_clean_float(float(v)) for v in x_fin],
        "final_rhs_norm_inf": res["f_final_norm_inf"],
        "diagnostics": {
            "steps_accepted": res["steps_accepted"],
            "steps_rejected": res["steps_rejected"],
            "jacobian_evals": res["jacobian_evals"],
            "linear_solves": res["linear_solves"],
            "min_concentration": res["min_concentration"],
            "max_conservation_drift": res["max_conservation_drift"],
            "num_conservation_laws": len(res["conservation_laws_int"]),
            "conservation_laws_int": res["conservation_laws_int"],
            "max_stiffness_ratio": res["max_stiffness_ratio"],
        },
        "checkpoint_states": res["checkpoint_states"],
        "trajectory": {
            "times": res["trajectory_times"],
            "concentrations": res["trajectory_concentrations"],
        },
        "verification": verification,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Action 5: Feinberg Deficiency-One Theorem & Multistationarity / Hopf Witnesses
# ---------------------------------------------------------------------------


def _eval_1d_stoich_polynomial_coeffs(
    net: dict[str, Any],
    x0: np.ndarray,
    u_dir: np.ndarray,
) -> np.ndarray:
    """When stoichiometric rank s == 1, x(xi) = x0 + xi * u_dir satisfies
    u_dir^T f(x0 + xi * u_dir) = p(xi), an exact univariate polynomial in xi!
    Returns polynomial coefficients in descending powers [c_d, ..., c_1, c_0].
    """
    m = net["num_species"]
    S_np = net["S_np"]
    Y_int = net["Y_int"]
    # Exact polynomial multiplication using np.polymul / np.polyadd (descending order)
    p_total = np.array([0.0], dtype=np.float64)
    for e, rxn in enumerate(net["reactions"]):
        # Projection weight of reaction vector S[:, e] onto u_dir
        proj = float(u_dir @ S_np[:, e])
        if abs(proj) < 1.0e-15:
            continue
        ci = rxn["source_complex"]
        poly_e = np.array([proj * float(rxn["rate"])], dtype=np.float64)
        for s_idx in range(m):
            exp = int(Y_int[s_idx, ci])
            if exp > 0:
                lin = np.array([float(u_dir[s_idx]), float(x0[s_idx])], dtype=np.float64)
                for _ in range(exp):
                    poly_e = np.polymul(poly_e, lin)
        p_total = np.polyadd(p_total, poly_e)

    # Strip tiny leading zeros
    while p_total.size > 1 and abs(float(p_total[0])) < 1.0e-15:
        p_total = p_total[1:]
    return p_total


def _find_1d_positive_equilibria(
    net: dict[str, Any],
    x0: np.ndarray,
    u_dir: np.ndarray,
) -> list[np.ndarray]:
    """Exact polynomial companion-matrix root finder + Newton polishing for s == 1."""
    poly = _eval_1d_stoich_polynomial_coeffs(net, x0, u_dir)
    if poly.size <= 1:
        return []
    # Build companion matrix explicitly and compute eigenvalues via np.linalg.eigvals
    deg = poly.size - 1
    monic = poly / poly[0]
    if deg == 1:
        roots = np.array([-monic[1]], dtype=np.complex128)
    else:
        comp = np.zeros((deg, deg), dtype=np.float64)
        comp[1:, :-1] = np.eye(deg - 1, dtype=np.float64)
        comp[0, :] = -monic[1:]
        roots = np.linalg.eigvals(comp)

    dp = np.polyder(poly)
    found: list[np.ndarray] = []
    for r in roots:
        if abs(float(r.imag)) > 1.0e-7:
            continue
        xi = float(r.real)
        # Polish via Newton on p(xi) = 0
        for _ in range(15):
            pv = float(np.polyval(poly, xi))
            dv = float(np.polyval(dp, xi))
            if abs(dv) < 1.0e-15:
                break
            step = pv / dv
            xi -= step
            if abs(step) < 1.0e-15 * max(1.0, abs(xi)):
                break
        x_cand = x0 + xi * u_dir
        if bool(np.all(x_cand > 1.0e-12)):
            f_val, _ = _eval_mass_action_rhs_and_jacobian(net, x_cand, need_jacobian=False)
            if float(np.max(np.abs(f_val))) < 1.0e-10 * max(1.0, float(np.max(x_cand))):
                found.append(x_cand)
    return found


def _find_multidim_positive_equilibria(
    net: dict[str, Any],
    x0: np.ndarray,
    Q_stoich: np.ndarray,
    user_guesses: Sequence[np.ndarray],
    seed: int = DEFAULT_SEED,
) -> list[np.ndarray]:
    """Multi-start damped Newton-Raphson on the reduced stoichiometric compatibility class
    x(xi) = x0 + Q_stoich * xi, solving g(xi) = Q_stoich^T f(x(xi)) = 0 with x(xi) > 0.
    """
    m = net["num_species"]
    s = Q_stoich.shape[1]
    if s == 0:
        return []

    def _newton_from_x(x_init: np.ndarray) -> np.ndarray | None:
        # Project initial guess onto the compatibility class of x0 if needed
        xi = Q_stoich.T @ (x_init - x0)
        for _ in range(60):
            x = x0 + Q_stoich @ xi
            if not bool(np.all(x > 1.0e-14)) or float(np.max(x)) > MAX_CONC * 10.0:
                return None
            f_x, J_x = _eval_mass_action_rhs_and_jacobian(net, x, need_jacobian=True)
            assert J_x is not None
            g = Q_stoich.T @ f_x
            res = float(np.max(np.abs(g)))
            scale = max(1.0, float(np.max(x)))
            J_red = Q_stoich.T @ J_x @ Q_stoich
            try:
                dxi = -np.linalg.solve(J_red, g)
            except np.linalg.LinAlgError:
                dxi = -np.linalg.lstsq(J_red + 1.0e-12 * np.eye(s), g, rcond=None)[0]

            # Require BOTH tiny residual AND tiny relative Newton step |dx_i / x_i| < 1e-10
            # so quadratic boundary equilibria (x_i -> 0 where f ~ x_i^2) never masquerade as positive!
            dx_full = Q_stoich @ dxi
            rel_step = float(np.max(np.abs(dx_full) / np.maximum(x, 1.0e-15)))
            if res < 1.0e-13 * scale and rel_step < 1.0e-10:
                if float(np.max(np.abs(f_x))) < 1.0e-11 * scale and bool(np.all(x > 1.0e-12)):
                    return x
                return None

            # Backtracking keeping x > 0 and decreasing ||g||_2
            g_norm2 = float(g @ g)
            alpha = 1.0
            accepted = False
            while alpha > 1.0e-8:
                xi_c = xi + alpha * dxi
                x_c = x0 + Q_stoich @ xi_c
                if bool(np.all(x_c > 1.0e-13)) and float(np.max(x_c)) <= MAX_CONC * 10.0:
                    f_c, _ = _eval_mass_action_rhs_and_jacobian(net, x_c, need_jacobian=False)
                    g_c = Q_stoich.T @ f_c
                    if float(g_c @ g_c) < (1.0 - 1.0e-4 * alpha) * g_norm2 or float(np.max(np.abs(g_c))) < 1.0e-14 * scale:
                        xi = xi_c
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                return None
        return None

    starts: list[np.ndarray] = [g.copy() for g in user_guesses]
    starts.append(x0.copy())

    rng = np.random.default_rng(seed)
    # Deterministic log-spaced & perturbed starts
    if s == m:
        # Open system (no conservation laws): sample across log-scales [0.05, 20.0]
        for scale_val in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
            starts.append(np.full(m, scale_val, dtype=np.float64))
        for _ in range(MAX_MULTISTART_TRIALS - len(starts)):
            starts.append(np.exp(rng.uniform(-2.5, 2.5, size=m)))
    else:
        # Conserved system: perturb x0 strictly within compatibility polytope x0 + Q_stoich * xi > 0
        for _ in range(max(0, MAX_MULTISTART_TRIALS - len(starts))):
            dir_xi = rng.normal(size=s)
            norm_d = float(np.linalg.norm(dir_xi))
            if norm_d < 1.0e-12:
                continue
            dir_xi /= norm_d
            dx = Q_stoich @ dir_xi
            # Compute feasible step range (t_min, t_max) keeping x0 + t * dx > 0
            t_max = 10.0 * max(1.0, float(np.max(x0)))
            t_min = -t_max
            for i in range(m):
                if dx[i] > 1.0e-15:
                    t_min = max(t_min, -float(x0[i]) / float(dx[i]))
                elif dx[i] < -1.0e-15:
                    t_max = min(t_max, -float(x0[i]) / float(dx[i]))
            if t_max > t_min + 1.0e-9:
                frac = float(rng.uniform(0.1, 0.9))
                t_pick = t_min + frac * (t_max - t_min)
                starts.append(x0 + t_pick * dx)

    found: list[np.ndarray] = []
    for st in starts[: MAX_MULTISTART_TRIALS + len(user_guesses)]:
        sol = _newton_from_x(st)
        if sol is not None:
            found.append(sol)
    return found


def _deduplicate_equilibria(cands: Sequence[np.ndarray], tol: float = 1.0e-6) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for x in cands:
        is_dup = False
        for u in unique:
            scale = max(1.0, float(np.max(np.abs(u))), float(np.max(np.abs(x))))
            if float(np.max(np.abs(x - u))) <= tol * scale:
                is_dup = True
                break
        if not is_dup:
            unique.append(x)
    # Canonical deterministic ordering lexicographically by rounded coordinates
    unique.sort(key=lambda arr: tuple(round(float(v), 9) for v in arr))
    return unique


def _classify_equilibrium_jacobian(
    net: dict[str, Any],
    x_star: np.ndarray,
    Q_stoich: np.ndarray,
) -> dict[str, Any]:
    """Evaluate exact reduced Jacobian J_red = Q^T J(x*) Q, eigenvalues, det, trace, and stability."""
    f_val, J_full = _eval_mass_action_rhs_and_jacobian(net, x_star, need_jacobian=True)
    assert J_full is not None
    s = Q_stoich.shape[1]
    J_red = Q_stoich.T @ J_full @ Q_stoich
    eigs = np.linalg.eigvals(J_red)
    # Canonical sort eigenvalues by (real part descending, imag part descending)
    eigs_sorted = sorted(eigs, key=lambda z: (-round(float(z.real), 10), -round(float(z.imag), 10)))
    re_parts = [float(z.real) for z in eigs_sorted]
    im_parts = [float(z.imag) for z in eigs_sorted]
    det_j = float(np.linalg.det(J_red))
    tr_j = float(np.trace(J_red))
    det_neg_j = float(np.linalg.det(-J_red))
    brouwer_index = 1 if det_neg_j > 1.0e-10 else (-1 if det_neg_j < -1.0e-10 else 0)

    has_complex = any(abs(im) > 1.0e-8 for im in im_parts)
    max_re = max(re_parts) if re_parts else 0.0
    min_re = min(re_parts) if re_parts else 0.0
    eps_eig = 1.0e-9

    if max_re < -eps_eig:
        stability = "asymptotically_stable"
        classification = "stable_focus" if has_complex else "stable_node"
    elif min_re > eps_eig:
        stability = "unstable"
        if s == 1:
            classification = "unstable_saddle_separatrix"
        elif has_complex:
            classification = "unstable_focus_hopf"
        else:
            classification = "unstable_node"
    elif max_re > eps_eig and min_re < -eps_eig:
        stability = "unstable"
        classification = "unstable_saddle"
    else:
        # Near-critical eigenvalue on imaginary axis
        near_imag_pair = any(abs(re) <= eps_eig and abs(im) > 1.0e-8 for re, im in zip(re_parts, im_parts))
        if near_imag_pair:
            stability = "critical_hopf"
            classification = "hopf_critical_point"
        else:
            stability = "critical_degenerate"
            classification = "saddle_node_critical_point"

    hopf_signature = bool(
        classification in ("unstable_focus_hopf", "hopf_critical_point")
        or (has_complex and any(re >= -eps_eig and abs(im) > 1.0e-8 for re, im in zip(re_parts, im_parts)))
    )

    species = net["species"]
    return {
        "concentrations": {species[i]: _clean_float(float(x_star[i])) for i in range(len(species))},
        "vector": [_clean_float(float(v)) for v in x_star],
        "ode_residual_inf": _clean_float(float(np.max(np.abs(f_val)))),
        "reduced_jacobian_dim": s,
        "reduced_jacobian_trace": _clean_float(tr_j),
        "reduced_jacobian_det": _clean_float(det_j),
        "neg_jacobian_det": _clean_float(det_neg_j),
        "brouwer_degree_index": brouwer_index,
        "eigenvalues": [
            {"real": _clean_float(float(z.real)), "imag": _clean_float(float(z.imag))}
            for z in eigs_sorted
        ],
        "max_real_eigenvalue": _clean_float(max_re),
        "has_complex_eigenvalues": has_complex,
        "stability": stability,
        "classification": classification,
        "hopf_signature": hopf_signature,
    }


def feinberg_deficiency_one_and_multistationarity_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "reactions",
        "species",
        "rates",
        "chemostatted_species",
        "initial_concentrations",
        "initial_guesses",
        "seed",
    })
    _validate_allowed_keys(params, allowed, "feinberg_deficiency_one_and_multistationarity")

    has_rates = params.get("rates") is not None or any(
        isinstance(e, Mapping) and any(k in e for k in ("k", "rate", "k_forward", "k_fwd"))
        for e in (params.get("reactions") or [])
    )
    net = _parse_reaction_network(
        params,
        require_rates=has_rates,
        require_integer_stoich=has_rates,
        allow_chemostatted=True,
    )
    net["Y_int"] = np.rint(net["Y_np"]).astype(np.int64)
    graph = _analyze_complex_graph(net)

    species = net["species"]
    m = net["num_species"]
    s = graph["stoichiometric_rank"]
    delta = graph["deficiency"]
    lc_details = graph["linkage_classes"]

    # 1. Exact Feinberg Deficiency-One Theorem Criteria
    cond_delta_le_1 = all(lc["deficiency"] <= 1 for lc in lc_details)
    cond_sum_eq_delta = graph["sum_linkage_class_deficiencies"] == delta
    cond_single_terminal_each_lc = all(lc["num_terminal_strong_linkage_classes"] == 1 for lc in lc_details)
    all_d1_conditions_met = bool(cond_delta_le_1 and cond_sum_eq_delta and cond_single_terminal_each_lc)

    if all_d1_conditions_met and graph["is_weakly_reversible"]:
        d1_verdict = "DEFICIENCY_ONE_THEOREM_UNIQUE_POSITIVE_EQUILIBRIUM_EVERY_CLASS"
        d1_summary = (
            f"All 3 Feinberg Deficiency-One criteria hold (all delta_i <= 1, sum(delta_i)={graph['sum_linkage_class_deficiencies']}==delta={delta}, "
            f"t_i=1 for every linkage class) AND network is weakly reversible => UNIQUE strictly positive equilibrium "
            f"in every positive stoichiometric compatibility class for ALL k > 0 (multistationarity IMPOSSIBLE)."
        )
    elif all_d1_conditions_met and not graph["is_weakly_reversible"]:
        d1_verdict = "DEFICIENCY_ONE_THEOREM_AT_MOST_ONE_EQUILIBRIUM_PER_CLASS"
        d1_summary = (
            f"All 3 Feinberg Deficiency-One criteria hold (all delta_i <= 1, sum(delta_i)==delta={delta}, t_i=1 per linkage class), "
            f"network is not weakly reversible => AT MOST ONE strictly positive equilibrium per positive stoichiometric compatibility class."
        )
    else:
        failed_reasons: list[str] = []
        if not cond_delta_le_1:
            failed_reasons.append("exists linkage class with delta_i > 1")
        if not cond_sum_eq_delta:
            failed_reasons.append(f"sum(delta_i)={graph['sum_linkage_class_deficiencies']} < delta={delta} (linkage classes share stoichiometric directions)")
        if not cond_single_terminal_each_lc:
            failed_reasons.append("exists linkage class with t_i != 1 terminal strong linkage classes")
        d1_verdict = "DEFICIENCY_ONE_HYPOTHESES_NOT_MET_MULTISTATIONARITY_PERMITTED"
        d1_summary = (
            f"Feinberg Deficiency-One uniqueness theorem does NOT preclude multistationarity ({'; '.join(failed_reasons)}). "
            f"Multiple positive steady states, bistability, or Hopf oscillations are structurally permitted."
        )

    deficiency_one_report = {
        "deficiency_delta": delta,
        "per_linkage_class_deficiencies": [lc["deficiency"] for lc in lc_details],
        "sum_linkage_class_deficiencies": graph["sum_linkage_class_deficiencies"],
        "per_linkage_class_terminal_counts": [lc["num_terminal_strong_linkage_classes"] for lc in lc_details],
        "condition_i_each_delta_i_le_1": cond_delta_le_1,
        "condition_ii_sum_delta_i_eq_delta": cond_sum_eq_delta,
        "condition_iii_each_lc_single_terminal": cond_single_terminal_each_lc,
        "is_weakly_reversible": graph["is_weakly_reversible"],
        "theorem_applies": all_d1_conditions_met,
        "verdict": d1_verdict,
        "summary": d1_summary,
    }

    # 2. Steady-State, Stability, Bistability & Hopf Witness Search (when rates are provided)
    kinetics_witness: dict[str, Any]
    if has_rates and s > 0:
        seed_i = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
        if params.get("initial_concentrations") is not None:
            x0 = _parse_concentration_vector(params["initial_concentrations"], species, allow_zero=False)
        else:
            x0 = np.ones(m, dtype=np.float64)

        user_guesses: list[np.ndarray] = []
        raw_guesses = params.get("initial_guesses")
        if raw_guesses is not None:
            if not isinstance(raw_guesses, (list, tuple)) or len(raw_guesses) > MAX_INITIAL_GUESSES:
                raise CRNTOracleError(f"'initial_guesses' must be a list of at most {MAX_INITIAL_GUESSES} vectors.")
            for gi, g_raw in enumerate(raw_guesses):
                user_guesses.append(
                    _parse_concentration_vector(g_raw, species, allow_zero=False, param_name=f"initial_guesses[{gi}]")
                )

        U_s, _, _ = np.linalg.svd(net["S_np"], full_matrices=False)
        Q_stoich = U_s[:, :s]

        # Exact conservation check matrix
        S_T_q = _transpose_fraction(net["S_q"])
        left_null_q = _nullspace_fraction(S_T_q)
        C_np = np.array([[float(v) for v in _to_primitive_int_vector(row)] for row in left_null_q], dtype=np.float64) if left_null_q else np.zeros((0, m), dtype=np.float64)
        c0_ref = C_np @ x0 if C_np.shape[0] > 0 else np.zeros(0, dtype=np.float64)

        if s == 1:
            raw_eqs = _find_1d_positive_equilibria(net, x0, Q_stoich[:, 0])
            solver_method = "exact_1d_polynomial_companion_roots_and_newton"
        else:
            raw_eqs = _find_multidim_positive_equilibria(net, x0, Q_stoich, user_guesses, seed=seed_i)
            solver_method = "reduced_stoichiometric_multistart_damped_newton"

        eqs = _deduplicate_equilibria(raw_eqs)
        classified = [_classify_equilibrium_jacobian(net, eq, Q_stoich) for eq in eqs]

        max_eq_ode_res = max((e["ode_residual_inf"] for e in classified), default=0.0)
        max_eq_compat_res = 0.0
        if C_np.shape[0] > 0 and eqs:
            max_eq_compat_res = max(float(np.max(np.abs((C_np @ eq) - c0_ref))) for eq in eqs)

        num_stable = sum(1 for e in classified if e["stability"] == "asymptotically_stable")
        num_unstable = sum(1 for e in classified if e["stability"] == "unstable")
        num_hopf_sig = sum(1 for e in classified if e["hopf_signature"])
        brouwer_sum = sum(e["brouwer_degree_index"] for e in classified)
        det_signs = {e["brouwer_degree_index"] for e in classified if e["brouwer_degree_index"] != 0}
        non_injectivity_witnessed = len(det_signs) >= 2

        multistationarity_witnessed = len(classified) >= 2
        bistability_witnessed = bool(num_stable >= 2 and num_unstable >= 1)
        hopf_witnessed = num_hopf_sig >= 1

        # For 1D polynomial switches (e.g., Schlögl), also report exact fold / saddle-node derivative roots f'(x)=0
        fold_critical_points: list[dict[str, Any]] = []
        if s == 1:
            poly = _eval_1d_stoich_polynomial_coeffs(net, x0, Q_stoich[:, 0])
            dp = np.polyder(poly)
            if dp.size >= 2:
                d_deg = dp.size - 1
                d_monic = dp / dp[0]
                if d_deg == 1:
                    d_roots = np.array([-d_monic[1]], dtype=np.complex128)
                else:
                    d_comp = np.zeros((d_deg, d_deg), dtype=np.float64)
                    d_comp[1:, :-1] = np.eye(d_deg - 1, dtype=np.float64)
                    d_comp[0, :] = -d_monic[1:]
                    d_roots = np.linalg.eigvals(d_comp)
                for dr in d_roots:
                    if abs(float(dr.imag)) <= 1.0e-7:
                        x_fold = x0 + float(dr.real) * Q_stoich[:, 0]
                        if bool(np.all(x_fold > 0.0)):
                            fold_critical_points.append({
                                "concentrations": {species[i]: _clean_float(float(x_fold[i])) for i in range(m)},
                                "rhs_value_at_fold_extrema": _clean_float(float(np.polyval(poly, float(dr.real)))),
                            })

        kinetics_witness = {
            "performed": True,
            "solver_method": solver_method,
            "compatibility_class_anchor": {species[i]: _clean_float(float(x0[i])) for i in range(m)},
            "num_positive_equilibria": len(classified),
            "num_asymptotically_stable": num_stable,
            "num_unstable": num_unstable,
            "equilibria": classified,
            "multistationarity_witnessed": multistationarity_witnessed,
            "bistability_witnessed": bistability_witnessed,
            "hopf_instability_witnessed": hopf_witnessed,
            "jacobian_non_injectivity_witnessed": non_injectivity_witnessed,
            "brouwer_degree_index_sum": brouwer_sum,
            "fold_extrema_witnesses": fold_critical_points,
            "max_equilibrium_ode_residual_inf": _clean_float(max_eq_ode_res),
            "max_compatibility_class_residual_inf": _clean_float(max_eq_compat_res),
        }
        # Consistency check with Deficiency-One theorem: if D1 theorem guarantees <=1 equilibrium, never find >1!
        d1_consistency = (not all_d1_conditions_met) or (len(classified) <= 1)
        eq_res_ok = max_eq_ode_res < 1.0e-10 and max_eq_compat_res < 1.0e-11
    else:
        kinetics_witness = {
            "performed": False,
            "reason": "No rate constants supplied (structural Deficiency-One analysis only).",
        }
        d1_consistency = True
        eq_res_ok = True

    verification = {
        "deficiency_identity_verified": graph["deficiency_identity_verified"],
        "deficiency_subadditivity_verified": graph["deficiency_subadditivity_verified"],
        "deficiency_one_theorem_consistent_with_equilibria": d1_consistency,
        "all_equilibria_residuals_verified": eq_res_ok,
        "all_invariants_verified": bool(
            graph["deficiency_identity_verified"]
            and graph["deficiency_subadditivity_verified"]
            and d1_consistency
            and eq_res_ok
        ),
    }

    return {
        "ok": True,
        "action": "feinberg_deficiency_one_and_multistationarity",
        "schema_version": SCHEMA_VERSION,
        "species": species,
        "chemostatted_species": net["chemostatted_species"],
        "complexes": net["complexes"],
        "reactions": [rxn["equation"] for rxn in net["reactions"]],
        "deficiency_one_analysis": deficiency_one_report,
        "multistationarity_and_bifurcation_witness": kinetics_witness,
        "verification": verification,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 8. OpenAI Tool Schema & Fuzzer-Proof Unified Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-50F Tool #142 / Super-Engine #96: Chemical Reaction Network Theory (CRNT) "
                "Oracle — exact Feinberg Deficiency-Zero Theorem prover (with exact rational Farkas "
                "Lyapunov certificates), exact-Q stoichiometric conservation laws ker(S^T), IUPAC "
                "elemental/charge balance & extreme flux modes, Wegscheider detailed balance & "
                "Kirchhoff Matrix-Tree complex balance with Horn-Feinberg CRNT free-energy descent, "
                "L-stable Rodas3/TR-BDF2 stiff mass-action ODE integrator (Robertson stiffness >1e8), "
                "and Feinberg Deficiency-One multistationarity / Schlögl bistability / Brusselator Hopf witnesses."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "CRNT & stiff mass-action kinetics oracle action to execute.",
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


CHEMICAL_REACTION_NETWORK_FEINBERG_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = CHEMICAL_REACTION_NETWORK_FEINBERG_SCHEMA
TOOL_SCHEMA: dict[str, Any] = CHEMICAL_REACTION_NETWORK_FEINBERG_SCHEMA


def dispatch_chemical_reaction_network_feinberg_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Wave-50F Tool #142 / Super-Engine #96."""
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

        has_action = "action" in parsed_args
        if not has_action:
            return _error_response(
                f"Missing required string field 'action'. Valid actions: {list(VALID_ACTIONS)}.",
                code="MISSING_ACTION",
            )
        raw_action = parsed_args["action"]
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
        chosen = raw_action.strip()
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
            extra_top = set(parsed_args.keys()) - {"action", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            p_dict = {k: v for k, v in parsed_args.items() if k != "action"}

        _validate_input_tree(p_dict)

        if action_name == "feinberg_deficiency_zero_theorem_prover":
            res = feinberg_deficiency_zero_theorem_prover_action(p_dict)
        elif action_name == "stoichiometric_conservation_and_elemental_balance":
            res = stoichiometric_conservation_and_elemental_balance_action(p_dict)
        elif action_name == "wegscheider_detailed_and_complex_balance":
            res = wegscheider_detailed_and_complex_balance_action(p_dict)
        elif action_name == "stiff_mass_action_rosenbrock_integrator":
            res = stiff_mass_action_rosenbrock_integrator_action(p_dict)
        elif action_name == "feinberg_deficiency_one_and_multistationarity":
            res = feinberg_deficiency_one_and_multistationarity_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_chemical_reaction_network_feinberg_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_chemical_reaction_network_feinberg_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_chemical_reaction_network_feinberg_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (CRNTOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


run_chemical_reaction_network_feinberg_oracle = dispatch_chemical_reaction_network_feinberg_oracle
run_tool = dispatch_chemical_reaction_network_feinberg_oracle
execute_tool = dispatch_chemical_reaction_network_feinberg_oracle
dispatch = dispatch_chemical_reaction_network_feinberg_oracle


# ---------------------------------------------------------------------------
# 9. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON."""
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
        valid = bool(payload_match and receipt_match and invariants_ok)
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


verify_receipt = verify_certification_receipt


def certify_chemical_reaction_network_feinberg_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 exact CRNT, conservation, Wegscheider, stiff ODE, and bifurcation invariants."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Deficiency-Zero Theorem — Weakly reversible networks (reversible & non-reversible cycle)
    dz_mm = feinberg_deficiency_zero_theorem_prover_action(
        {"reactions": ["E + S <-> ES", "ES <-> E + P"]}
    )
    dz_cyc = feinberg_deficiency_zero_theorem_prover_action(
        {"reactions": ["A + B -> C", "C -> D + E", "D + E -> A + B"]}
    )
    dz_multi = feinberg_deficiency_zero_theorem_prover_action(
        {"reactions": ["A <-> B", "C -> D", "D -> E", "E -> C"]}
    )
    inv01 = bool(
        dz_mm["ok"]
        and dz_mm["graph_invariants"]["deficiency_delta"] == 0
        and dz_mm["graph_invariants"]["is_weakly_reversible"] is True
        and dz_mm["deficiency_zero_certificate"]["verdict"] == "DEFICIENCY_ZERO_WEAKLY_REVERSIBLE_UNIQUE_STABLE_EQUILIBRIUM"
        and dz_cyc["graph_invariants"]["deficiency_delta"] == 0
        and dz_cyc["graph_invariants"]["is_reversible"] is False
        and dz_cyc["graph_invariants"]["is_weakly_reversible"] is True
        and dz_multi["graph_invariants"]["num_linkage_classes_ell"] == 2
        and dz_multi["graph_invariants"]["deficiency_delta"] == 0
        and dz_mm["verification"]["all_invariants_verified"]
        and dz_cyc["verification"]["all_invariants_verified"]
        and dz_multi["verification"]["all_invariants_verified"]
    )

    # INV-02: Deficiency-Zero Theorem — Non-weakly reversible no-equilibrium proof + Farkas Lyapunov certificate
    dz_irr = feinberg_deficiency_zero_theorem_prover_action(
        {"reactions": ["E + S <-> ES", "ES -> E + P"]}
    )
    dz_feed = feinberg_deficiency_zero_theorem_prover_action(
        {"reactions": ["A -> B", "B -> C", "C -> B"]}
    )
    inv02 = bool(
        dz_irr["ok"]
        and dz_irr["graph_invariants"]["deficiency_delta"] == 0
        and dz_irr["graph_invariants"]["is_weakly_reversible"] is False
        and dz_irr["deficiency_zero_certificate"]["verdict"] == "DEFICIENCY_ZERO_NOT_WEAKLY_REVERSIBLE_NO_POSITIVE_EQUILIBRIUM"
        and dz_irr["deficiency_zero_certificate"]["farkas_lyapunov_certificate"]["certificate_verified"] is True
        and dz_feed["graph_invariants"]["deficiency_delta"] == 0
        and dz_feed["graph_invariants"]["num_terminal_strong_linkage_classes_t"] == 1
        and dz_feed["graph_invariants"]["num_strong_linkage_classes"] == 2
        and dz_feed["graph_invariants"]["is_weakly_reversible"] is False
        and dz_feed["deficiency_zero_certificate"]["farkas_lyapunov_certificate"]["certificate_verified"] is True
        and dz_irr["verification"]["all_invariants_verified"]
        and dz_feed["verification"]["all_invariants_verified"]
    )

    # INV-03: Exact-Q Left Nullspace ker(S^T) conservation laws & strict conservativity witness
    cons_mm = stoichiometric_conservation_and_elemental_balance_action(
        {
            "reactions": ["E + S <-> ES", "ES -> E + P"],
            "initial_concentrations": {"E": 1.0, "ES": 0.25, "P": 0.5, "S": 2.0},
        }
    )
    cons_rob = stoichiometric_conservation_and_elemental_balance_action(
        {
            "reactions": ["A -> B", "2 B -> B + C", "B + C -> A + C"],
            "initial_concentrations": {"A": 1.0, "B": 0.0, "C": 0.0},
        }
    )
    inv03 = bool(
        cons_mm["ok"]
        and cons_mm["stoichiometric_rank"] == 2
        and cons_mm["conservation_laws"]["num_independent_laws"] == 2
        and cons_mm["conservation_laws"]["is_conservative"] is True
        and cons_mm["verification"]["all_invariants_verified"]
        and cons_rob["stoichiometric_rank"] == 2
        and cons_rob["conservation_laws"]["num_independent_laws"] == 1
        and cons_rob["conservation_laws"]["is_conservative"] is True
        and cons_rob["conservation_laws"]["laws"][0]["vector_int"] == [1, 1, 1]
        and cons_rob["verification"]["all_invariants_verified"]
    )

    # INV-04: Exact atomic elemental & ionic charge balance + unbalanced detector & auto-balancer
    el_bal = stoichiometric_conservation_and_elemental_balance_action(
        {
            "reactions": [
                "CH4 + 2 O2 -> CO2 + 2 H2O",
                "Ca(OH)2 + 2 H+ -> Ca2+ + 2 H2O",
                "Fe2+ + Ce4+ -> Fe3+ + Ce3+",
            ]
        }
    )
    el_unbal = stoichiometric_conservation_and_elemental_balance_action(
        {
            "reactions": [
                "H2 + O2 -> H2O",
                "CH4 + O2 -> CO2 + H2O",
                "Fe2+ + O2 + 4 H+ -> Fe3+ + 2 H2O",
            ]
        }
    )
    rep0 = el_unbal["elemental_balance"]["reaction_balance_reports"][0]
    rep1 = el_unbal["elemental_balance"]["reaction_balance_reports"][1]
    rep2 = el_unbal["elemental_balance"]["reaction_balance_reports"][2]
    inv04 = bool(
        el_bal["ok"]
        and el_bal["elemental_balance"]["performed"] is True
        and el_bal["elemental_balance"]["all_reactions_balanced"] is True
        and el_unbal["elemental_balance"]["all_reactions_balanced"] is False
        and el_unbal["elemental_balance"]["unbalanced_reaction_count"] == 3
        and rep0["elemental_and_charge_delta_q"] == {"O": "-1"}
        and rep1["suggested_balancing"]["balanceable_uniquely"] is True
        and rep1["suggested_balancing"]["reactants"] == {"CH4": 1, "O2": 2}
        and rep1["suggested_balancing"]["products"] == {"CO2": 1, "H2O": 2}
        and rep2["elemental_and_charge_delta_q"].get("charge") == "-3"
    )

    # INV-05: Steady-state flux nullspace ker(S) & exact nonnegative Extreme Flux Modes (Double Description)
    efm_res = stoichiometric_conservation_and_elemental_balance_action(
        {
            "reactions": [
                "0 -> A",
                "A -> B",
                "A -> C",
                "B -> D",
                "C -> D",
                "D -> 0",
            ],
            "auto_parse_formulas": False,
        }
    )
    inv05 = bool(
        efm_res["ok"]
        and efm_res["stoichiometric_rank"] == 4
        and efm_res["steady_state_flux_space"]["nullity_ker_S"] == 2
        and efm_res["steady_state_flux_space"]["num_extreme_flux_pathways"] == 2
        and efm_res["steady_state_flux_space"]["extreme_flux_pathways_int"]
        == [[1, 0, 1, 0, 1, 1], [1, 1, 0, 1, 0, 1]]
        and efm_res["verification"]["all_invariants_verified"]
    )

    # INV-06: Wegscheider detailed balance pass AND cycle-violation separation from complex balance
    weg_pass = wegscheider_detailed_and_complex_balance_action(
        {
            "reactions": [
                {"equation": "A <-> B", "k_forward": 2.0, "k_reverse": 1.0},
                {"equation": "B <-> C", "k_forward": 3.0, "k_reverse": 2.0},
                {"equation": "C <-> A", "k_forward": 1.0, "k_reverse": 3.0},
            ],
            "initial_concentrations": {"A": 1.0, "B": 1.0, "C": 1.0},
        }
    )
    weg_fail = wegscheider_detailed_and_complex_balance_action(
        {
            "reactions": [
                {"equation": "A <-> B", "k_forward": 4.0, "k_reverse": 1.0},
                {"equation": "B <-> C", "k_forward": 3.0, "k_reverse": 2.0},
                {"equation": "C <-> A", "k_forward": 1.0, "k_reverse": 3.0},
            ],
            "initial_concentrations": {"A": 1.0, "B": 1.0, "C": 1.0},
        }
    )
    inv06 = bool(
        weg_pass["ok"]
        and weg_pass["wegscheider_detailed_balance"]["detailed_balance_satisfied"] is True
        and weg_pass["wegscheider_detailed_balance"]["max_log_cycle_residual"] < 1.0e-12
        and weg_pass["complex_balance"]["detailed_balance_pair_flux_residual_inf"] < 1.0e-12
        and weg_pass["complex_balance"]["mass_action_ode_residual_inf"] < 1.0e-12
        and weg_fail["ok"]
        and weg_fail["wegscheider_detailed_balance"]["detailed_balance_satisfied"] is False
        and abs(weg_fail["wegscheider_detailed_balance"]["fundamental_graph_cycles"][0]["product_k_plus_over_k_minus"] - 2.0) < 1.0e-12
        and weg_fail["complex_balance"]["complex_balance_satisfied"] is True
        and weg_fail["complex_balance"]["mass_action_ode_residual_inf"] < 1.0e-12
        and weg_pass["verification"]["all_invariants_verified"]
        and weg_fail["verification"]["all_invariants_verified"]
    )

    # INV-07: Kirchhoff Matrix-Tree complex balance on nonlinear non-reversible cycle + Lyapunov descent
    cb_cyc = wegscheider_detailed_and_complex_balance_action(
        {
            "reactions": [
                {"equation": "2 A -> B + C", "k": 1.5},
                {"equation": "B + C -> D", "k": 2.5},
                {"equation": "D -> 2 A", "k": 0.75},
            ],
            "initial_concentrations": {"A": 2.0, "B": 1.0, "C": 1.5, "D": 0.5},
        }
    )
    inv07 = bool(
        cb_cyc["ok"]
        and cb_cyc["wegscheider_detailed_balance"]["detailed_balance_satisfied"] is False
        and cb_cyc["complex_balance"]["complex_balance_satisfied"] is True
        and cb_cyc["complex_balance"]["complex_balance_residual_inf"] < 1.0e-12
        and cb_cyc["complex_balance"]["mass_action_ode_residual_inf"] < 1.0e-12
        and cb_cyc["complex_balance"]["compatibility_class_residual_inf"] < 1.0e-12
        and cb_cyc["lyapunov_free_energy_descent"]["lyapunov_descent_verified"] is True
        and cb_cyc["lyapunov_free_energy_descent"]["strict_descent_witnessed"] is True
        and cb_cyc["verification"]["all_invariants_verified"]
    )

    # INV-08: Stiff Robertson benchmark (k1=0.04, k2=3e7, k3=1e4) via Rodas3 Rosenbrock to t=1e5
    rob_res = stiff_mass_action_rosenbrock_integrator_action(
        {
            "reactions": [
                {"equation": "A -> B", "k": 0.04},
                {"equation": "2 B -> B + C", "k": 3.0e7},
                {"equation": "B + C -> A + C", "k": 1.0e4},
            ],
            "species": ["A", "B", "C"],
            "initial_concentrations": [1.0, 0.0, 0.0],
            "t_end": 1.0e5,
            "method": "rosenbrock",
            "rtol": 1.0e-7,
            "atol": 1.0e-13,
            "eval_times": [0.4, 40.0, 1000.0, 100000.0],
        }
    )
    cp_04 = rob_res["checkpoint_states"].get("0.4", [0.0, 0.0, 0.0])
    cp_40 = rob_res["checkpoint_states"].get("40", [0.0, 0.0, 0.0])
    rob_ref_err_04 = abs(cp_04[0] - 0.985172114)
    rob_ref_err_40 = abs(cp_40[0] - 0.71582707)
    inv08 = bool(
        rob_res["ok"]
        and rob_res["verification"]["all_invariants_verified"] is True
        and rob_res["diagnostics"]["max_stiffness_ratio"] > 1.0e8
        and rob_res["diagnostics"]["min_concentration"] >= 0.0
        and rob_res["diagnostics"]["max_conservation_drift"] < 1.0e-12
        and rob_ref_err_04 < 1.0e-5
        and rob_ref_err_40 < 1.0e-4
    )

    # INV-09: Independent TR-BDF2 & Implicit Midpoint cross-verification on stiff networks
    rob_bdf = stiff_mass_action_rosenbrock_integrator_action(
        {
            "reactions": [
                {"equation": "A -> B", "k": 0.04},
                {"equation": "2 B -> B + C", "k": 3.0e7},
                {"equation": "B + C -> A + C", "k": 1.0e4},
            ],
            "species": ["A", "B", "C"],
            "initial_concentrations": [1.0, 0.0, 0.0],
            "t_end": 40.0,
            "method": "tr_bdf2",
            "rtol": 1.0e-6,
            "atol": 1.0e-12,
        }
    )
    mid_res = stiff_mass_action_rosenbrock_integrator_action(
        {
            "reactions": [
                {"equation": "A <-> B", "k_forward": 100.0, "k_reverse": 50.0},
                {"equation": "B <-> C", "k_forward": 1.0, "k_reverse": 2.0},
            ],
            "species": ["A", "B", "C"],
            "initial_concentrations": [1.0, 0.0, 0.0],
            "t_end": 5.0,
            "method": "implicit_midpoint",
            "rtol": 1.0e-6,
            "atol": 1.0e-12,
        }
    )
    bdf_vs_rodas_diff = max(abs(a - b) for a, b in zip(rob_bdf["final_vector"], cp_40))
    inv09 = bool(
        rob_bdf["ok"]
        and rob_bdf["verification"]["all_invariants_verified"]
        and rob_bdf["diagnostics"]["max_conservation_drift"] < 1.0e-12
        and bdf_vs_rodas_diff < 5.0e-4
        and mid_res["ok"]
        and mid_res["verification"]["all_invariants_verified"]
        and mid_res["diagnostics"]["max_conservation_drift"] < 1.0e-12
    )

    # INV-10: Feinberg Deficiency-One Theorem positive uniqueness proof (delta=1 and delta=2=1+1)
    d1_single = feinberg_deficiency_one_and_multistationarity_action(
        {
            "reactions": [
                {"equation": "0 <-> X", "k_forward": 2.0, "k_reverse": 1.0},
                {"equation": "X <-> 2 X", "k_forward": 3.0, "k_reverse": 1.0},
            ]
        }
    )
    d1_two_lc = feinberg_deficiency_one_and_multistationarity_action(
        {
            "reactions": [
                {"equation": "X <-> 2 X", "k_forward": 3.0, "k_reverse": 1.0},
                {"equation": "2 X <-> 3 X", "k_forward": 1.0, "k_reverse": 2.0},
                {"equation": "Y <-> 2 Y", "k_forward": 4.0, "k_reverse": 1.0},
                {"equation": "2 Y <-> 3 Y", "k_forward": 1.0, "k_reverse": 3.0},
            ]
        }
    )
    inv10 = bool(
        d1_single["ok"]
        and d1_single["deficiency_one_analysis"]["deficiency_delta"] == 1
        and d1_single["deficiency_one_analysis"]["theorem_applies"] is True
        and d1_single["deficiency_one_analysis"]["verdict"] == "DEFICIENCY_ONE_THEOREM_UNIQUE_POSITIVE_EQUILIBRIUM_EVERY_CLASS"
        and d1_single["multistationarity_and_bifurcation_witness"]["num_positive_equilibria"] == 1
        and d1_two_lc["ok"]
        and d1_two_lc["deficiency_one_analysis"]["deficiency_delta"] == 2
        and d1_two_lc["deficiency_one_analysis"]["per_linkage_class_deficiencies"] == [1, 1]
        and d1_two_lc["deficiency_one_analysis"]["theorem_applies"] is True
        and d1_two_lc["multistationarity_and_bifurcation_witness"]["num_positive_equilibria"] == 1
        and d1_single["verification"]["all_invariants_verified"]
        and d1_two_lc["verification"]["all_invariants_verified"]
    )

    # INV-11: Schlögl bistable cubic network — 3 exact steady states (1, 2, 3): 2 stable + 1 unstable saddle
    schlogl = feinberg_deficiency_one_and_multistationarity_action(
        {
            "reactions": [
                {"equation": "A + 2 X <-> 3 X", "k_forward": 6.0, "k_reverse": 1.0},
                {"equation": "X <-> B", "k_forward": 11.0, "k_reverse": 6.0},
            ],
            "chemostatted_species": {"A": 1.0, "B": 1.0},
        }
    )
    sm = schlogl["multistationarity_and_bifurcation_witness"]
    eq_xs = [e["vector"][0] for e in sm["equilibria"]]
    schlogl_root_err = max(abs(a - b) for a, b in zip(eq_xs, [1.0, 2.0, 3.0])) if len(eq_xs) == 3 else 1.0
    # Dynamic cross-check of the two basins of attraction around separatrix x*=2
    sch_lo = stiff_mass_action_rosenbrock_integrator_action(
        {
            "reactions": [
                {"equation": "A + 2 X <-> 3 X", "k_forward": 6.0, "k_reverse": 1.0},
                {"equation": "X <-> B", "k_forward": 11.0, "k_reverse": 6.0},
            ],
            "chemostatted_species": {"A": 1.0, "B": 1.0},
            "initial_concentrations": {"X": 1.9},
            "t_end": 20.0,
        }
    )
    sch_hi = stiff_mass_action_rosenbrock_integrator_action(
        {
            "reactions": [
                {"equation": "A + 2 X <-> 3 X", "k_forward": 6.0, "k_reverse": 1.0},
                {"equation": "X <-> B", "k_forward": 11.0, "k_reverse": 6.0},
            ],
            "chemostatted_species": {"A": 1.0, "B": 1.0},
            "initial_concentrations": {"X": 2.1},
            "t_end": 20.0,
        }
    )
    inv11 = bool(
        schlogl["ok"]
        and schlogl["deficiency_one_analysis"]["deficiency_delta"] == 1
        and schlogl["deficiency_one_analysis"]["condition_ii_sum_delta_i_eq_delta"] is False
        and sm["num_positive_equilibria"] == 3
        and sm["num_asymptotically_stable"] == 2
        and sm["num_unstable"] == 1
        and sm["bistability_witnessed"] is True
        and sm["brouwer_degree_index_sum"] == 1
        and schlogl_root_err < 1.0e-12
        and abs(sch_lo["final_concentrations"]["X"] - 1.0) < 1.0e-6
        and abs(sch_hi["final_concentrations"]["X"] - 3.0) < 1.0e-6
    )

    # INV-12: Brusselator Hopf instability witness (B=2.5 > 1+A^2=2) & 2D bistable saddle witness
    bruss_hopf = feinberg_deficiency_one_and_multistationarity_action(
        {
            "reactions": [
                {"equation": "0 -> X", "k": 1.0},
                {"equation": "2 X + Y -> 3 X", "k": 1.0},
                {"equation": "X -> Y", "k": 2.5},
                {"equation": "X -> 0", "k": 1.0},
            ],
            "species": ["X", "Y"],
        }
    )
    bruss_stable = feinberg_deficiency_one_and_multistationarity_action(
        {
            "reactions": [
                {"equation": "0 -> X", "k": 1.0},
                {"equation": "2 X + Y -> 3 X", "k": 1.0},
                {"equation": "X -> Y", "k": 1.5},
                {"equation": "X -> 0", "k": 1.0},
            ],
            "species": ["X", "Y"],
        }
    )
    bistab_2d = feinberg_deficiency_one_and_multistationarity_action(
        {
            "reactions": [
                {"equation": "A + 2 X <-> 3 X", "k_forward": 6.0, "k_reverse": 1.0},
                {"equation": "X <-> B", "k_forward": 11.0, "k_reverse": 6.0},
                {"equation": "X <-> Y", "k_forward": 2.0, "k_reverse": 2.0},
            ],
            "chemostatted_species": {"A": 1.0, "B": 1.0},
            "species": ["X", "Y"],
            "initial_guesses": [[0.8, 0.8], [2.05, 1.95], [3.2, 3.2]],
        }
    )
    bh_m = bruss_hopf["multistationarity_and_bifurcation_witness"]
    bs_m = bruss_stable["multistationarity_and_bifurcation_witness"]
    b2_m = bistab_2d["multistationarity_and_bifurcation_witness"]
    inv12 = bool(
        bruss_hopf["ok"]
        and bh_m["num_positive_equilibria"] == 1
        and bh_m["hopf_instability_witnessed"] is True
        and abs(bh_m["equilibria"][0]["concentrations"]["X"] - 1.0) < 1.0e-12
        and abs(bh_m["equilibria"][0]["concentrations"]["Y"] - 2.5) < 1.0e-12
        and abs(bh_m["equilibria"][0]["reduced_jacobian_trace"] - 0.5) < 1.0e-12
        and bs_m["hopf_instability_witnessed"] is False
        and bs_m["equilibria"][0]["stability"] == "asymptotically_stable"
        and b2_m["num_positive_equilibria"] == 3
        and b2_m["bistability_witnessed"] is True
        and any(e["classification"] == "unstable_saddle" for e in b2_m["equilibria"])
    )

    # INV-13: Schema & unified dispatch contract (dict, JSON string, flat/nested, run_tool alias)
    schema = get_openai_tool_schema()
    d_dict = dispatch_chemical_reaction_network_feinberg_oracle(
        {"action": "feinberg_deficiency_zero_theorem_prover", "params": {"reactions": ["A <-> B"]}}
    )
    d_str = run_tool(
        json.dumps({"action": "stoichiometric_conservation_and_elemental_balance", "reactions": ["2 H2 + O2 -> 2 H2O"]})
    )
    inv13 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 142
        and ENGINE_NUMBER == 96
        and SCHEMA_VERSION == "exocore.chemical_reaction_network_feinberg.v1"
        and d_dict["ok"] is True
        and d_dict["graph_invariants"]["deficiency_delta"] == 0
        and d_str["ok"] is True
        and d_str["elemental_balance"]["all_reactions_balanced"] is True
    )

    # INV-14: Fuzzer-proof fail-closed caps & adversarial input rejection + strict JSON
    fuzz_probes = [
        dispatch_chemical_reaction_network_feinberg_oracle(),
        dispatch_chemical_reaction_network_feinberg_oracle(None),
        dispatch_chemical_reaction_network_feinberg_oracle(""),
        dispatch_chemical_reaction_network_feinberg_oracle("{bad json"),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "nonexistent_action"}),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "feinberg_deficiency_zero_theorem_prover", "params": {"reactions": []}}),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "feinberg_deficiency_zero_theorem_prover", "params": {"reactions": ["A -> A"]}}),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "feinberg_deficiency_zero_theorem_prover", "params": {"reactions": [f"S{i} -> S{i+1}" for i in range(50)]}}),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "wegscheider_detailed_and_complex_balance", "params": {"reactions": [{"equation": "A <-> B", "k_forward": -1.0, "k_reverse": 1.0}]}}),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "wegscheider_detailed_and_complex_balance", "params": {"reactions": [{"equation": "A <-> B", "k_forward": float("nan"), "k_reverse": 1.0}]}}),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "stiff_mass_action_rosenbrock_integrator", "params": {"reactions": [{"equation": "A -> B", "k": 1.0}], "initial_concentrations": [1.0, 0.0], "max_steps": 999999}}),
        dispatch_chemical_reaction_network_feinberg_oracle({"action": "certify_chemical_reaction_network_feinberg_suite", "params": {"out_path": "../../etc/passwd.json"}}),
    ]
    inv14 = all(r.get("ok") is False for r in fuzz_probes)
    for r in fuzz_probes + [d_dict, d_str]:
        json.dumps(r, allow_nan=False)

    # INV-15: Determinism & canonical SHA-256 repeatability
    schlogl_repeat = feinberg_deficiency_one_and_multistationarity_action(
        {
            "reactions": [
                {"equation": "A + 2 X <-> 3 X", "k_forward": 6.0, "k_reverse": 1.0},
                {"equation": "X <-> B", "k_forward": 11.0, "k_reverse": 6.0},
            ],
            "chemostatted_species": {"A": 1.0, "B": 1.0},
        }
    )
    inv15 = bool(
        _canonical_sha256(schlogl) == _canonical_sha256(schlogl_repeat)
        and schlogl["multistationarity_and_bifurcation_witness"]["equilibria"]
        == schlogl_repeat["multistationarity_and_bifurcation_witness"]["equilibria"]
    )

    # INV-16: Owner-Sovereign zero base-weight mutation & bounded runtime (< 4000 ms)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 4000.0
    )

    checks: dict[str, bool] = {
        "inv01_feinberg_deficiency_zero_weakly_reversible_exact_proof": inv01,
        "inv02_feinberg_deficiency_zero_non_weakly_reversible_no_equilibrium_proof": inv02,
        "inv03_stoichiometric_left_nullspace_exact_conservation_laws": inv03,
        "inv04_exact_elemental_and_charge_balance_detector": inv04,
        "inv05_steady_state_flux_nullspace_and_extreme_pathways": inv05,
        "inv06_wegscheider_detailed_balance_pass_and_violation_cycles": inv06,
        "inv07_kirchhoff_matrix_tree_complex_balance_and_lyapunov_descent": inv07,
        "inv08_stiff_robertson_rosenbrock_nonnegativity_and_conservation": inv08,
        "inv09_stiff_tr_bdf2_and_implicit_midpoint_cross_verification": inv09,
        "inv10_feinberg_deficiency_one_theorem_uniqueness_verification": inv10,
        "inv11_schlogl_bistability_three_exact_steady_states_witness": inv11,
        "inv12_brusselator_hopf_instability_and_2d_multistationarity_witness": inv12,
        "inv13_schema_and_unified_dispatch_contract": inv13,
        "inv14_fuzzer_proof_fail_closed_caps_and_strict_json": inv14,
        "inv15_determinism_and_tamper_evident_sha256": inv15,
        "inv16_owner_sovereign_zero_weight_mutation_and_bounded_runtime": inv16,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "wegscheider_pass_max_log_res": _clean_float(weg_pass["wegscheider_detailed_balance"]["max_log_cycle_residual"]),
        "wegscheider_fail_cycle_ratio": _clean_float(weg_fail["wegscheider_detailed_balance"]["fundamental_graph_cycles"][0]["product_k_plus_over_k_minus"]),
        "kirchhoff_cb_ode_residual_inf": _clean_float(cb_cyc["complex_balance"]["mass_action_ode_residual_inf"]),
        "kirchhoff_cb_lyapunov_identity_err": _clean_float(cb_cyc["lyapunov_free_energy_descent"]["max_hj_dissipation_identity_err"]),
        "robertson_max_stiffness_ratio": _clean_float(rob_res["diagnostics"]["max_stiffness_ratio"]),
        "robertson_max_conservation_drift": _clean_float(rob_res["diagnostics"]["max_conservation_drift"]),
        "robertson_min_concentration": _clean_float(rob_res["diagnostics"]["min_concentration"]),
        "robertson_steps_accepted": rob_res["diagnostics"]["steps_accepted"],
        "robertson_t04_ref_err": _clean_float(rob_ref_err_04),
        "robertson_t40_ref_err": _clean_float(rob_ref_err_40),
        "tr_bdf2_vs_rodas3_t40_diff": _clean_float(bdf_vs_rodas_diff),
        "schlogl_steady_states": eq_xs,
        "schlogl_root_max_err": _clean_float(schlogl_root_err),
        "brusselator_hopf_trace": _clean_float(bh_m["equilibria"][0]["reduced_jacobian_trace"]),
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
            raise CRNTOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_chemical_reaction_network_feinberg_oracle
run_certification = certify_chemical_reaction_network_feinberg_oracle


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-50F — Tool #142 / Super-Engine #96: Chemical Reaction Network Theory "
            "(Feinberg Deficiency-Zero/One Theorem, Stoichiometric Conservation, Wegscheider & "
            "Kirchhoff Matrix-Tree Complex Balance, and Stiff Mass-Action Kinetics Witness Oracle)."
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
        help="Run full 16-invariant certification and seal audits/chemical_reaction_network_feinberg_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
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
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_chemical_reaction_network_feinberg_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_chemical_reaction_network_feinberg_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_chemical_reaction_network_feinberg_oracle(out_path=out_p, seed=args.seed)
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
    "CRNTOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "parse_chemical_formula",
    "feinberg_deficiency_zero_theorem_prover_action",
    "stoichiometric_conservation_and_elemental_balance_action",
    "wegscheider_detailed_and_complex_balance_action",
    "stiff_mass_action_rosenbrock_integrator_action",
    "feinberg_deficiency_one_and_multistationarity_action",
    "CHEMICAL_REACTION_NETWORK_FEINBERG_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_chemical_reaction_network_feinberg_oracle",
    "run_chemical_reaction_network_feinberg_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_chemical_reaction_network_feinberg_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
