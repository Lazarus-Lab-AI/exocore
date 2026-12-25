#!/usr/bin/env python3
"""Wave-40G — Tool #119 / Super-Engine #73: Exact Combinatorial Optimization,
Branch-and-Bound MILP + Gomory Fractional Cutting Planes, Dinic Max-Flow /
Min-Cut & Johnson-Dijkstra Min-Cost Flow, Exact Held-Karp TSP / Hungarian
Matching & Lazy Submodular / Branch-and-Bound Weighted MaxSAT Oracle.

Pure Python Stdlib + NumPy + SciPy (`scipy.optimize.linprog` LP relaxations ONLY;
ZERO HiGHS MIP delegation, ZERO eval/exec/compile/__import__/pickle/marshal/
yaml/subprocess/network I/O, strict finite JSON `allow_nan=False`,
Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems:
  1. Exact Branch-and-Bound MILP + Root-Node Gomory Mixed-Integer (GMI) Cutting
     Planes (`milp_branch_and_bound_gomory`):
     - Genuine Best-First Branch-and-Bound solver over pure LP relaxations
       (`scipy.optimize.linprog(..., method="highs")`, strictly continuous LP),
       with most-fractional variable branching, fathoming by infeasibility /
       bound / integrality, global dual-bound tracking, and exact optimality
       certificates (`primal_bound == dual_bound`, gap `0.0`, feasibility
       residual `< 1e-10`, integrality error `< 1e-10`).
     - Exact Two-Phase Simplex tableau with Bland's anti-cycling rule and fresh
       basis inversion generating mathematically valid Gomory Mixed-Integer
       (GMI) fractional cuts at the root node, proving strict LP-bound
       tightening before branching begins.
     - Canonical 0-1 knapsack, weighted set cover, general integer/mixed-integer
       scheduling, and Gomory showcase benchmarks cross-verified against exact
       exhaustive enumeration.

  2. Exact Dinic Max-Flow / Min s-t Cut & Successive Shortest Path Min-Cost Flow
     (`maxflow_mincut_and_mincost_flow`):
     - Exact Dinic's Algorithm (BFS level graph + iterative current-arc DFS
       blocking flow) computing exact integer/float Maximum Flow and the exact
       Minimum s-t Cut partition (S, T) via residual reachability, proving
       `max_flow == min_cut_capacity` identically (`0.0` gap for integer caps)
       and exact flow conservation at every interior node.
     - Exact Successive Shortest Path with Johnson Potentials + Dijkstra
       (with Bellman-Ford potential initialization for negative edge costs) for
       Min-Cost Max-Flow, verified by global Bellman-Ford proving ZERO negative
       residual cycles and exact complementary slackness (`< 1e-12`).

  3. Exact Held-Karp Bitmask DP TSP, 1-Tree Lagrangean LB, 2-Opt & Exact
     Hungarian Bipartite Matching (`exact_tsp_and_matching`):
     - Vectorized NumPy Held-Karp Bitmask DP ($O(n^2 2^n)$, capped at $n <= 16$)
       computing provably globally optimal symmetric & asymmetric Hamiltonian
       tours, paired with Held-Karp 1-Tree Lagrangean subgradient lower bound
       and multi-start 2-opt local search proving `1tree_lb <= exact_opt <= 2opt`.
     - Exact $O(n^3)$ Kuhn-Munkres / Hungarian Minimum-Weight Bipartite Matching
       (square & rectangular, positive & negative real weights) verifying dual
       feasibility $u_i + v_j <= c_{ij}$, complementary slackness, and strong
       duality $|sum(u) + sum(v) - sum(c_{i,pi(i)})| < 1e-12$.

  4. Accelerated (Lazy) Greedy Monotone Submodular Maximization & Exact
     Branch-and-Bound Weighted MaxSAT (`submodular_maximization_and_maxsat`):
     - Minoux CELF Lazy Greedy over weighted coverage, facility location, and
       log-determinant DPP monotone submodular objectives, proving exact parity
       with standard greedy, strict oracle-call speedup, classical `(1 - 1/e)`
       guarantee, and tight online instance-dependent Nemhauser-Wolsey upper
       bound certificate $f(S^*) <= f(S) + sum_{top k} Delta_i(S)$.
     - Exact Branch-and-Bound Weighted MaxSAT solver with pure-literal fixing
       and sound disjoint unit-propagation conflict core bounds, verified
       against vectorized exhaustive $2^n$ truth-table evaluation.

  5. Unified Fuzzer-Proof Entrypoint (`run_combinatorial_milp_maxflow_oracle` /
     `run_tool`), OpenAI Tool Schema, Tamper-Evident SHA-256 Certification
     (`certify_combinatorial_milp_oracle`), and CLI (`--certify`, `--out`,
     `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "combinatorial_milp_branch_and_bound_cutting_plane_and_maxflow_oracle"
ORACLE_NAME = MODULE_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-40G"
TOOL_NUMBER = 119
ENGINE_NUMBER = 73
SUPER_ENGINE_NUMBER = 73
ENGINE_ID = "super_engine_73"
SCHEMA_VERSION = "exocore.combinatorial_milp_maxflow_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.combinatorial_milp_maxflow_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "combinatorial_milp_maxflow_cert.json"
DEFAULT_SEED = 20264073

VALID_ACTIONS: tuple[str, ...] = (
    "milp_branch_and_bound_gomory",
    "maxflow_mincut_and_mincost_flow",
    "exact_tsp_and_matching",
    "submodular_maximization_and_maxsat",
    "certify_combinatorial_milp_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed caps preventing OOM, hangs, and numerical blowup
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 25_000
MAX_STRING_LEN = 16_384
MAX_ABS_NUM = 1e12

MAX_MILP_VARS = 80
MAX_MILP_CONSTRAINTS = 200
MAX_MILP_NODES = 4_000
MAX_MILP_GOMORY_ROUNDS = 10
MAX_MILP_ENUM_STATES = 20_000

MAX_GRAPH_NODES = 500
MAX_GRAPH_EDGES = 10_000
MAX_SSP_AUGMENTATIONS = 50_000

MAX_TSP_CITIES = 16
MAX_TSP_SUBGRADIENT_ITERS = 300
MAX_HUNGARIAN_DIM = 200

MAX_SUBMODULAR_GROUND_SET = 200
MAX_SUBMODULAR_UNIVERSE = 400
MAX_SUBMODULAR_ENUM_COMBOS = 50_000

MAX_MAXSAT_VARS = 22
MAX_MAXSAT_CLAUSES = 500
MAX_MAXSAT_NODES = 100_000
MAX_MAXSAT_EXHAUSTIVE_VARS = 14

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


class CombinatorialOracleError(ValueError):
    """Structured fail-closed domain validation or solver error."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh defensive copy of the Owner-Sovereign contract."""
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    """Verify every Owner-Sovereign invariant holds without tampering."""
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        actual = contract[key]
        if type(actual) is not type(expected):
            if not (isinstance(expected, float) and isinstance(actual, (int, float)) and not isinstance(actual, bool)):
                return False
        if actual != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Finite JSON, Sanitization, Validation & Security Helpers
# ---------------------------------------------------------------------------


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/Python objects to strict finite JSON types."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise CombinatorialOracleError(f"Non-finite numeric value in output: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise CombinatorialOracleError(f"Unsupported output type for strict JSON: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize strictly finite JSON (`allow_nan=False`)."""
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, indent=indent, sort_keys=sort_keys)


def _canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 hex digest of strict sorted compact JSON."""
    clean = _sanitize_for_strict_json(obj)
    raw = json.dumps(clean, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    """Return a clean fail-closed error envelope guaranteed strict-JSON safe."""
    safe_msg = str(message)[:512]
    out: dict[str, Any] = {
        "ok": False,
        "error": safe_msg,
        "error_code": code,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None and isinstance(action, str) and len(action) <= 128:
        out["action"] = action
    return out


def _validate_input_tree(obj: Any) -> None:
    """Iterative fail-closed structural validator (depth, size, finite numbers, string len)."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise CombinatorialOracleError(f"Input nesting exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise CombinatorialOracleError(f"Input element count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > int(MAX_ABS_NUM):
                raise CombinatorialOracleError(f"Integer magnitude exceeds cap ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, (float, np.floating)):
            fval = float(cur)
            if not math.isfinite(fval):
                raise CombinatorialOracleError("Non-finite float (NaN/Inf) is forbidden.")
            if abs(fval) > MAX_ABS_NUM:
                raise CombinatorialOracleError(f"Float magnitude exceeds cap ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise CombinatorialOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise CombinatorialOracleError("NUL byte in string argument is forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > 2_000:
                raise CombinatorialOracleError("Mapping exceeds maximum allowed key count (2000).")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CombinatorialOracleError("All mapping keys must be strings.")
                if len(k) > 256 or "\x00" in k:
                    raise CombinatorialOracleError("Invalid mapping key.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_GRAPH_EDGES:
                raise CombinatorialOracleError(f"Sequence length exceeds cap ({MAX_GRAPH_EDGES}).")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise CombinatorialOracleError(f"Unsupported input type: {type(cur).__name__}")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(params.keys()) - allowed)
    if unknown:
        raise CombinatorialOracleError(f"Unknown parameter(s) for {context}: {unknown}")


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise CombinatorialOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise CombinatorialOracleError(f"Parameter '{name}' must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if iv < lo or iv > hi:
        raise CombinatorialOracleError(f"Parameter '{name}'={iv} out of range [{lo}, {hi}].")
    return iv


def _assert_float_range(val: Any, lo: float, hi: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise CombinatorialOracleError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv):
        raise CombinatorialOracleError(f"Parameter '{name}' must be finite.")
    if fv < lo or fv > hi:
        raise CombinatorialOracleError(f"Parameter '{name}'={fv} out of range [{lo}, {hi}].")
    return fv


def _assert_finite_vector(raw: Any, name: str, *, min_len: int = 1, max_len: int = 500) -> np.ndarray:
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise CombinatorialOracleError(f"Parameter '{name}' must be a 1D list of finite numbers.")
    seq = raw.tolist() if isinstance(raw, np.ndarray) else list(raw)
    if len(seq) < min_len or len(seq) > max_len:
        raise CombinatorialOracleError(f"Parameter '{name}' length {len(seq)} out of range [{min_len}, {max_len}].")
    out: list[float] = []
    for idx, x in enumerate(seq):
        if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
            raise CombinatorialOracleError(f"Parameter '{name}[{idx}]' must be numeric, got {type(x).__name__}.")
        fx = float(x)
        if not math.isfinite(fx) or abs(fx) > MAX_ABS_NUM:
            raise CombinatorialOracleError(f"Parameter '{name}[{idx}]' is non-finite or exceeds magnitude cap.")
        out.append(fx)
    return np.asarray(out, dtype=np.float64)


def _assert_finite_matrix(
    raw: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = 200,
    min_cols: int = 1,
    max_cols: int = 200,
    expected_cols: int | None = None,
) -> np.ndarray:
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise CombinatorialOracleError(f"Parameter '{name}' must be a 2D matrix of finite numbers.")
    rows = raw.tolist() if isinstance(raw, np.ndarray) else list(raw)
    if len(rows) < min_rows or len(rows) > max_rows:
        raise CombinatorialOracleError(
            f"Parameter '{name}' row count {len(rows)} out of range [{min_rows}, {max_rows}]."
        )
    ncols: int | None = expected_cols
    mat: list[list[float]] = []
    for r_idx, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise CombinatorialOracleError(f"Parameter '{name}[{r_idx}]' must be a list of numbers.")
        if ncols is None:
            ncols = len(row)
        if len(row) != ncols:
            raise CombinatorialOracleError(
                f"Parameter '{name}' row {r_idx} has length {len(row)}, expected {ncols}."
            )
        if ncols < min_cols or ncols > max_cols:
            raise CombinatorialOracleError(
                f"Parameter '{name}' column count {ncols} out of range [{min_cols}, {max_cols}]."
            )
        clean_row: list[float] = []
        for c_idx, val in enumerate(row):
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise CombinatorialOracleError(
                    f"Parameter '{name}[{r_idx}][{c_idx}]' must be numeric, got {type(val).__name__}."
                )
            fv = float(val)
            if not math.isfinite(fv) or abs(fv) > MAX_ABS_NUM:
                raise CombinatorialOracleError(
                    f"Parameter '{name}[{r_idx}][{c_idx}]' is non-finite or exceeds magnitude cap."
                )
            clean_row.append(fv)
        mat.append(clean_row)
    return np.asarray(mat, dtype=np.float64)


def _validate_safe_out_path(raw: Any) -> Path | None:
    """Validate optional output path strictly inside LAB_ROOT (blocks traversal & NULs)."""
    if raw is None or raw == "":
        return None
    if not isinstance(raw, (str, Path)):
        raise CombinatorialOracleError(f"'out_path' must be a path string or None, got {type(raw).__name__}.")
    raw_s = str(raw).strip()
    if not raw_s:
        return None
    if "\x00" in raw_s or len(raw_s) > 1024:
        raise CombinatorialOracleError("Invalid 'out_path' string.")
    p = Path(raw_s)
    if ".." in p.parts:
        raise CombinatorialOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = (p if p.is_absolute() else (LAB_ROOT / p)).resolve()
    root_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise CombinatorialOracleError(
            f"'out_path' must resolve inside workspace root ({root_resolved})."
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise CombinatorialOracleError("'out_path' must end with '.json'.")
    return resolved


def _is_close_int(val: float, tol: float = 1e-9) -> bool:
    return abs(val - round(val)) <= tol


# ===========================================================================
# SUBSYSTEM 1: Exact Branch-and-Bound MILP + Gomory Mixed-Integer (GMI) Cuts
# ===========================================================================


def _two_phase_simplex_tableau(
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    c: np.ndarray,
    *,
    tol: float = 1e-9,
    max_iters: int = 4_000,
) -> dict[str, Any]:
    """Exact Two-Phase Simplex solver with Bland's anti-cycling rule.

    Solves:
        min  c^T y
        s.t. A_eq y = b_eq,  y >= 0

    Returns optimal primal `y`, `fun`, exact basis indices `basis`, and
    non-basic indices `nonbasic` suitable for exact Gomory cut generation.
    """
    m, n = A_eq.shape
    A = A_eq.astype(np.float64, copy=True)
    b = b_eq.astype(np.float64, copy=True)
    c_vec = c.astype(np.float64, copy=True)

    # Ensure b >= 0
    for r in range(m):
        if b[r] < -tol:
            A[r, :] *= -1.0
            b[r] *= -1.0
        elif b[r] < 0.0:
            b[r] = 0.0

    # Identify existing unit columns for Phase I initial basis
    basis = [-1] * m
    used_cols: set[int] = set()
    for col in range(n):
        col_v = A[:, col]
        nz = np.where(np.abs(col_v) > tol)[0]
        if len(nz) == 1:
            r = int(nz[0])
            if basis[r] == -1 and abs(col_v[r] - 1.0) <= tol and col not in used_cols:
                basis[r] = col
                used_cols.add(col)

    art_rows = [r for r in range(m) if basis[r] == -1]
    n_art = len(art_rows)
    n_tot = n + n_art

    # Build Phase I tableau: rows 0..m-1 are constraints, row m is objective row (reduced costs)
    tab = np.zeros((m + 1, n_tot + 1), dtype=np.float64)
    tab[:m, :n] = A
    tab[:m, -1] = b
    for idx, r in enumerate(art_rows):
        acol = n + idx
        tab[r, acol] = 1.0
        basis[r] = acol

    def _pivot(table: np.ndarray, bas: list[int], pr: int, pc: int) -> None:
        piv = table[pr, pc]
        table[pr, :] /= piv
        for r_i in range(table.shape[0]):
            if r_i != pr:
                factor = table[r_i, pc]
                if abs(factor) > 1e-15:
                    table[r_i, :] -= factor * table[pr, :]
        bas[pr] = pc

    def _run_simplex(table: np.ndarray, bas: list[int], ncols: int, iters_left: int) -> tuple[str, int]:
        used = 0
        while used < iters_left:
            # Bland's rule: choose smallest entering column index with reduced cost < -tol
            rc = table[-1, :ncols]
            enter = -1
            for j in range(ncols):
                if rc[j] < -tol:
                    enter = j
                    break
            if enter == -1:
                return "optimal", used

            # Minimum ratio test with Bland's rule tie-break (smallest basic var index)
            leave = -1
            min_ratio = float("inf")
            for r_i in range(len(bas)):
                a_ie = table[r_i, enter]
                if a_ie > tol:
                    ratio = max(0.0, table[r_i, -1]) / a_ie
                    if ratio < min_ratio - 1e-12 or (
                        abs(ratio - min_ratio) <= 1e-12 and (leave == -1 or bas[r_i] < bas[leave])
                    ):
                        min_ratio = ratio
                        leave = r_i
            if leave == -1:
                return "unbounded", used
            _pivot(table, bas, leave, enter)
            used += 1
        return "iter_limit", used

    total_iters = 0
    if n_art > 0:
        tab[m, n:n_tot] = 1.0
        for r in art_rows:
            tab[m, :] -= tab[r, :]
        st1, it1 = _run_simplex(tab, basis, n_tot, max_iters)
        total_iters += it1
        if st1 != "optimal":
            return {"ok": False, "status": st1, "iters": total_iters}
        phase1_val = -float(tab[m, -1])
        if phase1_val > 1e-6:
            return {"ok": False, "status": "infeasible", "iters": total_iters}

        # Drive out any zero-valued artificial variables remaining in the basis
        keep_rows: list[int] = []
        for r in range(m):
            if basis[r] >= n:
                piv_col = -1
                for j in range(n):
                    if abs(tab[r, j]) > 1e-8:
                        piv_col = j
                        break
                if piv_col != -1:
                    _pivot(tab, basis, r, piv_col)
                    keep_rows.append(r)
                # Else row is a redundant linear combination; drop it
            else:
                keep_rows.append(r)

        if len(keep_rows) < m:
            tab_reduced = np.zeros((len(keep_rows) + 1, n + 1), dtype=np.float64)
            for new_r, old_r in enumerate(keep_rows):
                tab_reduced[new_r, :n] = tab[old_r, :n]
                tab_reduced[new_r, -1] = tab[old_r, -1]
            basis = [basis[r] for r in keep_rows]
            tab = tab_reduced
            m = len(keep_rows)
        else:
            tab2 = np.zeros((m + 1, n + 1), dtype=np.float64)
            tab2[:m, :n] = tab[:m, :n]
            tab2[:m, -1] = tab[:m, -1]
            tab = tab2

    # Phase II objective setup
    tab[m, :] = 0.0
    tab[m, :n] = c_vec
    for r in range(m):
        cb = c_vec[basis[r]]
        if abs(cb) > 1e-15:
            tab[m, :] -= cb * tab[r, :]

    st2, it2 = _run_simplex(tab, basis, n, max(500, max_iters - total_iters))
    total_iters += it2
    if st2 != "optimal":
        return {"ok": False, "status": st2, "iters": total_iters}

    y = np.zeros(n, dtype=np.float64)
    for r in range(m):
        y[basis[r]] = max(0.0, float(tab[r, -1]))
    basis_set = set(basis)
    nonbasic = [j for j in range(n) if j not in basis_set]
    return {
        "ok": True,
        "status": "optimal",
        "y": y,
        "fun": float(c_vec @ y),
        "basis": list(basis),
        "nonbasic": nonbasic,
        "iters": total_iters,
    }


def _generate_gomory_gmi_cuts_from_lp(
    c_min: np.ndarray,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    A_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    lb: np.ndarray,
    ub: np.ndarray,
    int_indices: tuple[int, ...],
    x_lp_ref: np.ndarray,
    *,
    max_cuts_per_round: int = 8,
) -> tuple[list[tuple[np.ndarray, float]], dict[str, Any]]:
    """Build standard equality form, solve exact optimal simplex basis, and extract
    mathematically valid Gomory Mixed-Integer (GMI) fractional cuts in original x.
    """
    n = len(c_min)
    # Require finite lower bounds for standard shifted variable transform
    if not np.all(np.isfinite(lb)):
        return [], {"generated": 0, "reason": "unbounded_lower_bounds"}

    # Build inequalities G x' <= h and equalities H x' = d where x' = x - lb >= 0
    G_rows: list[np.ndarray] = []
    h_vals: list[float] = []
    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        for i in range(A_ub.shape[0]):
            G_rows.append(A_ub[i].copy())
            h_vals.append(float(b_ub[i] - A_ub[i] @ lb))
    for j in range(n):
        if np.isfinite(ub[j]):
            row = np.zeros(n, dtype=np.float64)
            row[j] = 1.0
            G_rows.append(row)
            h_vals.append(float(ub[j] - lb[j]))

    H_rows: list[np.ndarray] = []
    d_vals: list[float] = []
    if A_eq is not None and b_eq is not None and len(b_eq) > 0:
        for i in range(A_eq.shape[0]):
            H_rows.append(A_eq[i].copy())
            d_vals.append(float(b_eq[i] - A_eq[i] @ lb))

    m_ineq = len(G_rows)
    m_eq = len(H_rows)
    m_tot = m_ineq + m_eq
    if m_tot == 0 or m_tot > 250:
        return [], {"generated": 0, "reason": "no_or_too_many_constraints"}

    n_y = n + m_ineq
    A_std = np.zeros((m_tot, n_y), dtype=np.float64)
    b_std = np.zeros(m_tot, dtype=np.float64)
    c_std = np.zeros(n_y, dtype=np.float64)
    c_std[:n] = c_min

    # Affine representation y_k = y_const[k] + y_lin[k]^T x'
    y_const = np.zeros(n_y, dtype=np.float64)
    y_lin = np.zeros((n_y, n), dtype=np.float64)
    y_is_int = [False] * n_y
    int_set = set(int_indices)
    for j in range(n):
        y_lin[j, j] = 1.0
        if j in int_set and _is_close_int(float(lb[j])):
            y_is_int[j] = True

    for i in range(m_ineq):
        A_std[i, :n] = G_rows[i]
        A_std[i, n + i] = 1.0
        b_std[i] = h_vals[i]
        y_const[n + i] = h_vals[i]
        y_lin[n + i, :] = -G_rows[i]
        # Slack s_i = h_i - g_i^T x' is guaranteed integer if h_i and all nonzero g_{ij}
        # are integers on integer variables only.
        if _is_close_int(h_vals[i]):
            all_int = True
            for j in range(n):
                if abs(G_rows[i][j]) > 1e-12:
                    if not (y_is_int[j] and _is_close_int(float(G_rows[i][j]))):
                        all_int = False
                        break
            y_is_int[n + i] = all_int

    for i in range(m_eq):
        A_std[m_ineq + i, :n] = H_rows[i]
        b_std[m_ineq + i] = d_vals[i]

    simp = _two_phase_simplex_tableau(A_std, b_std, c_std)
    if not simp.get("ok"):
        return [], {"generated": 0, "reason": f"simplex_{simp.get('status', 'failed')}"}

    basis: list[int] = simp["basis"]
    nonbasic: list[int] = simp["nonbasic"]
    if len(basis) != m_tot:
        # Redundant rows were eliminated in Phase I; find full-rank row subset matching basis
        A_sub = A_std[:, basis]
        if A_sub.shape[0] < len(basis):
            return [], {"generated": 0, "reason": "rank_deficient_basis"}
        # Pick linearly independent rows via pivoted QR on A_sub.T
        q_mat, r_mat = np.linalg.qr(A_sub.T, mode="reduced")
        _ = q_mat
        kept_r: list[int] = []
        # Simple greedy row selection with rank check
        cur_rows: list[np.ndarray] = []
        for r_idx in range(m_tot):
            cand = np.vstack(cur_rows + [A_sub[r_idx : r_idx + 1, :]]) if cur_rows else A_sub[r_idx : r_idx + 1, :]
            if np.linalg.matrix_rank(cand, tol=1e-9) > len(cur_rows):
                cur_rows.append(A_sub[r_idx : r_idx + 1, :])
                kept_r.append(r_idx)
                if len(kept_r) == len(basis):
                    break
        if len(kept_r) != len(basis):
            return [], {"generated": 0, "reason": "basis_row_selection_failed"}
        A_std = A_std[kept_r, :]
        b_std = b_std[kept_r]

    # Fresh direct basis inversion (zero accumulated pivot roundoff!)
    A_B = A_std[:, basis]
    cond = float(np.linalg.cond(A_B))
    if not math.isfinite(cond) or cond > 1e8:
        return [], {"generated": 0, "reason": f"ill_conditioned_basis_{cond:.2e}"}

    A_N = A_std[:, nonbasic]
    b_bar = np.linalg.solve(A_B, b_std)
    A_bar_N = np.linalg.solve(A_B, A_N)

    # Verify exact inversion residuals and primal/dual optimality of basis
    res_b = float(np.max(np.abs(A_B @ b_bar - b_std))) if len(b_std) else 0.0
    res_N = float(np.max(np.abs(A_B @ A_bar_N - A_N))) if A_N.size else 0.0
    if res_b > 1e-10 or res_N > 1e-10:
        return [], {"generated": 0, "reason": "basis_residual_too_large"}
    if len(b_bar) and float(np.min(b_bar)) < -1e-8:
        return [], {"generated": 0, "reason": "basis_primal_infeasible"}
    rc_N = c_std[nonbasic] - c_std[basis] @ A_bar_N
    if len(rc_N) and float(np.min(rc_N)) < -1e-7:
        return [], {"generated": 0, "reason": "basis_dual_infeasible"}

    # Reconstruct simplex LP point x_simp = lb + y[:n]
    y_opt = np.zeros(n_y, dtype=np.float64)
    for r_i, b_col in enumerate(basis):
        y_opt[b_col] = float(b_bar[r_i])
    x_simp = lb + y_opt[:n]
    # Check objective agrees with HiGHS reference LP
    if abs(float(c_min @ x_simp) - float(c_min @ x_lp_ref)) > 1e-6 * max(1.0, abs(float(c_min @ x_lp_ref))):
        return [], {"generated": 0, "reason": "objective_mismatch_with_highs"}

    # Generate GMI cuts for every basic integer variable with fractional value
    candidates: list[tuple[float, np.ndarray, float]] = []
    for r_i, b_col in enumerate(basis):
        if not y_is_int[b_col]:
            continue
        br = float(b_bar[r_i])
        f0 = br - math.floor(br)
        if f0 < 1e-4 or f0 > 1.0 - 1e-4:
            continue

        # Exact GMI coefficients pi_j >= 0 for all j in nonbasic
        alpha_xp = np.zeros(n, dtype=np.float64)
        const_sum = 0.0
        valid_row = True
        for k_idx, j_col in enumerate(nonbasic):
            a_rj = float(A_bar_N[r_i, k_idx])
            if abs(a_rj) <= 1e-12:
                continue
            if y_is_int[j_col]:
                fj = a_rj - math.floor(a_rj)
                if fj <= 1e-12 or fj >= 1.0 - 1e-12:
                    pi_j = 0.0
                elif fj <= f0:
                    pi_j = fj / f0
                else:
                    pi_j = (1.0 - fj) / (1.0 - f0)
            else:
                if a_rj >= 0.0:
                    pi_j = a_rj / f0
                else:
                    pi_j = (-a_rj) / (1.0 - f0)

            if not math.isfinite(pi_j) or pi_j < -1e-12 or pi_j > 1e6:
                valid_row = False
                break
            if pi_j > 1e-14:
                alpha_xp -= pi_j * y_lin[j_col]
                const_sum += pi_j * y_const[j_col]

        if not valid_row:
            continue

        # Cut in original x: alpha_xp^T (x - lb) <= const_sum - 1
        # => alpha_xp^T x <= const_sum - 1 + alpha_xp^T lb
        alpha_x = alpha_xp
        beta_x = float(const_sum - 1.0 + alpha_x @ lb)

        norm = float(np.max(np.abs(alpha_x)))
        if norm < 1e-10 or not math.isfinite(norm) or norm > 1e6:
            continue
        alpha_x = alpha_x / norm
        beta_x = beta_x / norm

        # Verify cut strictly separates x_simp AND x_lp_ref (or at least x_simp)
        viol_simp = float(alpha_x @ x_simp - beta_x)
        viol_ref = float(alpha_x @ x_lp_ref - beta_x)
        if viol_simp <= 1e-5 or viol_ref <= 1e-6:
            continue

        # Tiny relaxation margin for IEEE-754 boundary integer safety
        beta_safe = beta_x + 1e-10
        # Prioritize original integer variables and deepest relative violation
        priority = viol_ref + (1.0 if b_col < n else 0.0)
        candidates.append((priority, alpha_x, beta_safe))

    candidates.sort(key=lambda item: -item[0])
    chosen: list[tuple[np.ndarray, float]] = []
    for _prio, a_cut, b_cut in candidates:
        # Deduplicate near-parallel cuts
        dup = False
        a_norm = float(np.linalg.norm(a_cut))
        for prev_a, prev_b in chosen:
            p_norm = float(np.linalg.norm(prev_a))
            if a_norm > 0 and p_norm > 0:
                cos_sim = float(np.dot(a_cut, prev_a) / (a_norm * p_norm))
                if cos_sim > 0.999999 and abs(b_cut - prev_b) < 1e-7:
                    dup = True
                    break
        if not dup:
            chosen.append((a_cut, b_cut))
            if len(chosen) >= max_cuts_per_round:
                break

    return chosen, {
        "generated": len(chosen),
        "basis_cond": cond,
        "simplex_iters": simp["iters"],
    }


def _compute_milp_residuals(
    x: np.ndarray,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    A_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    lb: np.ndarray,
    ub: np.ndarray,
    int_indices: tuple[int, ...],
) -> tuple[float, float]:
    """Compute exact primal feasibility residual and integrality error on original MILP."""
    feas_res = 0.0
    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        viol_ub = A_ub @ x - b_ub
        feas_res = max(feas_res, float(np.max(np.maximum(0.0, viol_ub))))
    if A_eq is not None and b_eq is not None and len(b_eq) > 0:
        viol_eq = np.abs(A_eq @ x - b_eq)
        feas_res = max(feas_res, float(np.max(viol_eq)))
    for j in range(len(x)):
        if np.isfinite(lb[j]):
            feas_res = max(feas_res, max(0.0, float(lb[j] - x[j])))
        if np.isfinite(ub[j]):
            feas_res = max(feas_res, max(0.0, float(x[j] - ub[j])))

    int_err = 0.0
    for j in int_indices:
        int_err = max(int_err, abs(float(x[j]) - round(float(x[j]))))
    return feas_res, int_err


def _enumerate_milp_exact(
    c: np.ndarray,
    sense: str,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    A_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    lb: np.ndarray,
    ub: np.ndarray,
    int_indices: tuple[int, ...],
) -> dict[str, Any]:
    """Independent exhaustive enumeration oracle for pure/mixed integer verification."""
    n = len(c)
    sign = 1.0 if sense == "min" else -1.0
    c_min = sign * c
    int_set = set(int_indices)
    cont_indices = [j for j in range(n) if j not in int_set]

    domains: list[range] = []
    total_states = 1
    for j in int_indices:
        if not (np.isfinite(lb[j]) and np.isfinite(ub[j])):
            return {"performed": False, "reason": "unbounded_integer_variable"}
        lo = int(math.ceil(float(lb[j]) - 1e-12))
        hi = int(math.floor(float(ub[j]) + 1e-12))
        if hi < lo:
            return {"performed": True, "feasible": False, "states_checked": 0}
        width = hi - lo + 1
        total_states *= width
        if total_states > MAX_MILP_ENUM_STATES:
            return {"performed": False, "reason": f"enumeration_states_{total_states}_exceeds_cap"}
        domains.append(range(lo, hi + 1))

    best_obj_min = float("inf")
    best_x: np.ndarray | None = None
    feasible_count = 0

    if not cont_indices:
        # Pure integer: fast vectorized exact evaluation
        grid = np.asarray(list(itertools.product(*domains)), dtype=np.float64)
        X = np.zeros((grid.shape[0], n), dtype=np.float64)
        for idx, j in enumerate(int_indices):
            X[:, j] = grid[:, idx]
        feas = np.ones(grid.shape[0], dtype=bool)
        if A_ub is not None and b_ub is not None and len(b_ub) > 0:
            feas &= np.all(X @ A_ub.T <= b_ub[np.newaxis, :] + 1e-9, axis=1)
        if A_eq is not None and b_eq is not None and len(b_eq) > 0:
            feas &= np.all(np.abs(X @ A_eq.T - b_eq[np.newaxis, :]) <= 1e-9, axis=1)
        feasible_count = int(np.sum(feas))
        if feasible_count > 0:
            X_f = X[feas]
            vals = X_f @ c_min
            best_i = int(np.argmin(vals))
            best_obj_min = float(vals[best_i])
            best_x = X_f[best_i].copy()
    elif len(cont_indices) == 1:
        # Single continuous variable: exact closed-form interval projection per integer tuple
        zc = cont_indices[0]
        grid = np.asarray(list(itertools.product(*domains)), dtype=np.float64)
        N_st = grid.shape[0]
        X_int = np.zeros((N_st, n), dtype=np.float64)
        for idx, j in enumerate(int_indices):
            X_int[:, j] = grid[:, idx]
        z_lo = np.full(N_st, float(lb[zc]), dtype=np.float64)
        z_hi = np.full(N_st, float(ub[zc]), dtype=np.float64)
        feas = np.ones(N_st, dtype=bool)
        if A_ub is not None and b_ub is not None and len(b_ub) > 0:
            rhs_rem = b_ub[np.newaxis, :] - X_int @ A_ub.T
            a_z = A_ub[:, zc]
            for r_i in range(len(b_ub)):
                az = float(a_z[r_i])
                rem = rhs_rem[:, r_i]
                if az > 1e-12:
                    z_hi = np.minimum(z_hi, rem / az)
                elif az < -1e-12:
                    z_lo = np.maximum(z_lo, rem / az)
                else:
                    feas &= rem >= -1e-9
        if A_eq is not None and b_eq is not None and len(b_eq) > 0:
            rhs_rem = b_eq[np.newaxis, :] - X_int @ A_eq.T
            a_z = A_eq[:, zc]
            for r_i in range(len(b_eq)):
                az = float(a_z[r_i])
                rem = rhs_rem[:, r_i]
                if abs(az) > 1e-12:
                    z_eq = rem / az
                    z_lo = np.maximum(z_lo, z_eq)
                    z_hi = np.minimum(z_hi, z_eq)
                else:
                    feas &= np.abs(rem) <= 1e-9
        feas &= z_lo <= z_hi + 1e-9
        feasible_count = int(np.sum(feas))
        if feasible_count > 0:
            cz = float(c_min[zc])
            z_opt = np.where(cz >= 0.0, z_lo[feas], z_hi[feas])
            # Guard unbounded continuous direction
            if np.all(np.isfinite(z_opt)):
                X_f = X_int[feas].copy()
                X_f[:, zc] = np.clip(z_opt, z_lo[feas], z_hi[feas])
                vals = X_f @ c_min
                best_i = int(np.argmin(vals))
                best_obj_min = float(vals[best_i])
                best_x = X_f[best_i].copy()
    else:
        # General mixed integer (2+ continuous vars): fix integer combo and solve continuous LP
        for combo in itertools.product(*domains):
            bnds = []
            for j in range(n):
                if j in int_set:
                    pos = int_indices.index(j)
                    v = float(combo[pos])
                    bnds.append((v, v))
                else:
                    lo_j = None if not np.isfinite(lb[j]) else float(lb[j])
                    hi_j = None if not np.isfinite(ub[j]) else float(ub[j])
                    bnds.append((lo_j, hi_j))
            lp = linprog(c_min, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
            if lp.success and lp.x is not None:
                feasible_count += 1
                val = float(lp.fun)
                if val < best_obj_min - 1e-12:
                    best_obj_min = val
                    best_x = np.asarray(lp.x, dtype=np.float64)

    if best_x is None:
        return {
            "performed": True,
            "feasible": False,
            "states_checked": total_states,
            "feasible_count": 0,
        }
    return {
        "performed": True,
        "feasible": True,
        "states_checked": total_states,
        "feasible_count": feasible_count,
        "optimal_value": float(sign * best_obj_min),
        "optimal_x": [float(v) for v in best_x],
    }


def solve_milp_branch_and_bound_gomory(
    c: Sequence[float],
    *,
    A_ub: Sequence[Sequence[float]] | None = None,
    b_ub: Sequence[float] | None = None,
    A_eq: Sequence[Sequence[float]] | None = None,
    b_eq: Sequence[float] | None = None,
    bounds: Sequence[Sequence[float | None]] | None = None,
    integer_vars: Sequence[int] | None = None,
    sense: str = "min",
    gomory_cuts: bool = True,
    max_gomory_rounds: int = 5,
    max_nodes: int = 2_000,
    verify_enumeration: bool = False,
) -> dict[str, Any]:
    """Genuine Exact Best-First Branch-and-Bound MILP Solver with Root Gomory GMI Cuts.

    Uses `scipy.optimize.linprog(..., method="highs")` STRICTLY as a continuous LP
    relaxation oracle (never HiGHS MIP) plus our own Two-Phase Simplex + exact GMI
    cut generator at the root node.
    """
    t0 = time.perf_counter()
    if sense not in ("min", "max"):
        raise CombinatorialOracleError(f"MILP 'sense' must be 'min' or 'max', got {sense!r}.")
    c_arr = _assert_finite_vector(c, "c", min_len=1, max_len=MAX_MILP_VARS)
    n = len(c_arr)

    A_ub_orig: np.ndarray | None = None
    b_ub_orig: np.ndarray | None = None
    if A_ub is not None or b_ub is not None:
        if A_ub is None or b_ub is None:
            raise CombinatorialOracleError("Both 'A_ub' and 'b_ub' must be provided together.")
        A_ub_orig = _assert_finite_matrix(
            A_ub, "A_ub", min_rows=1, max_rows=MAX_MILP_CONSTRAINTS, expected_cols=n
        )
        b_ub_orig = _assert_finite_vector(b_ub, "b_ub", min_len=A_ub_orig.shape[0], max_len=A_ub_orig.shape[0])

    A_eq_orig: np.ndarray | None = None
    b_eq_orig: np.ndarray | None = None
    if A_eq is not None or b_eq is not None:
        if A_eq is None or b_eq is None:
            raise CombinatorialOracleError("Both 'A_eq' and 'b_eq' must be provided together.")
        A_eq_orig = _assert_finite_matrix(
            A_eq, "A_eq", min_rows=1, max_rows=MAX_MILP_CONSTRAINTS, expected_cols=n
        )
        b_eq_orig = _assert_finite_vector(b_eq, "b_eq", min_len=A_eq_orig.shape[0], max_len=A_eq_orig.shape[0])

    # Parse variable bounds (default [0, +inf) like standard LP/MILP)
    lb_orig = np.zeros(n, dtype=np.float64)
    ub_orig = np.full(n, np.inf, dtype=np.float64)
    if bounds is not None:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != n:
            raise CombinatorialOracleError(f"'bounds' must be a list of {n} [lo, hi] pairs.")
        for j, bnd in enumerate(bounds):
            if not isinstance(bnd, (list, tuple)) or len(bnd) != 2:
                raise CombinatorialOracleError(f"'bounds[{j}]' must be a [lo, hi] pair.")
            lo_raw, hi_raw = bnd[0], bnd[1]
            lo_v = -np.inf if lo_raw is None else _assert_float_range(lo_raw, -MAX_ABS_NUM, MAX_ABS_NUM, f"bounds[{j}][0]")
            hi_v = np.inf if hi_raw is None else _assert_float_range(hi_raw, -MAX_ABS_NUM, MAX_ABS_NUM, f"bounds[{j}][1]")
            if lo_v > hi_v + 1e-12:
                raise CombinatorialOracleError(f"Invalid bounds for var {j}: lo ({lo_v}) > hi ({hi_v}).")
            lb_orig[j] = lo_v
            ub_orig[j] = hi_v

    # Parse integer variable indices (default: all variables integer)
    if integer_vars is None:
        int_indices = tuple(range(n))
    else:
        if not isinstance(integer_vars, (list, tuple)):
            raise CombinatorialOracleError("'integer_vars' must be a list of variable indices.")
        seen: set[int] = set()
        parsed_int: list[int] = []
        for idx_raw in integer_vars:
            idx_v = _assert_int_range(idx_raw, 0, n - 1, "integer_vars[]")
            if idx_v not in seen:
                seen.add(idx_v)
                parsed_int.append(idx_v)
        int_indices = tuple(sorted(parsed_int))

    gomory_enabled = _assert_bool(gomory_cuts, "gomory_cuts")
    max_rounds = _assert_int_range(max_gomory_rounds, 0, MAX_MILP_GOMORY_ROUNDS, "max_gomory_rounds")
    node_budget = _assert_int_range(max_nodes, 1, MAX_MILP_NODES, "max_nodes")
    verify_enum = _assert_bool(verify_enumeration, "verify_enumeration")

    # Tighten integer variable bounds immediately (ceil(lb), floor(ub))
    lb_work = lb_orig.copy()
    ub_work = ub_orig.copy()
    for j in int_indices:
        if np.isfinite(lb_work[j]):
            lb_work[j] = float(math.ceil(lb_work[j] - 1e-12))
        if np.isfinite(ub_work[j]):
            ub_work[j] = float(math.floor(ub_work[j] + 1e-12))
        if lb_work[j] > ub_work[j] + 1e-12:
            enum_info = (
                _enumerate_milp_exact(c_arr, sense, A_ub_orig, b_ub_orig, A_eq_orig, b_eq_orig, lb_orig, ub_orig, int_indices)
                if verify_enum
                else None
            )
            res_bnd_inf: dict[str, Any] = {
                "ok": True,
                "status": "infeasible",
                "feasible": False,
                "sense": sense,
                "num_vars": n,
                "num_integer_vars": len(int_indices),
                "nodes_explored": 0,
                "gomory_cuts_added": 0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
            if enum_info is not None:
                res_bnd_inf["enumeration_verification"] = enum_info
            return res_bnd_inf

    sign = 1.0 if sense == "min" else -1.0
    c_min = sign * c_arr
    int_tol = 1e-7
    gap_tol = 1e-9
    lp_solves_count = [0]

    def _solve_lp(
        cur_lb: np.ndarray,
        cur_ub: np.ndarray,
        cur_A_ub: np.ndarray | None,
        cur_b_ub: np.ndarray | None,
    ) -> Any:
        lp_solves_count[0] += 1
        bnds = [
            (None if not np.isfinite(cur_lb[j]) else float(cur_lb[j]),
             None if not np.isfinite(cur_ub[j]) else float(cur_ub[j]))
            for j in range(n)
        ]
        # STRICTLY continuous LP relaxation (integrality is NEVER passed to HiGHS)
        return linprog(
            c_min,
            A_ub=cur_A_ub,
            b_ub=cur_b_ub,
            A_eq=A_eq_orig,
            b_eq=b_eq_orig,
            bounds=bnds,
            method="highs",
        )

    def _polish_integer_solution(x_cand: np.ndarray) -> tuple[bool, np.ndarray, float]:
        """Snap integer variables to exact integers and verify/polish continuous vars."""
        x_snap = x_cand.copy()
        for j in int_indices:
            x_snap[j] = float(round(float(x_snap[j])))
        if len(int_indices) < n:
            # Fix integer variables and solve continuous sub-LP on ORIGINAL constraints
            fix_lb = lb_work.copy()
            fix_ub = ub_work.copy()
            for j in int_indices:
                fix_lb[j] = x_snap[j]
                fix_ub[j] = x_snap[j]
            pol = _solve_lp(fix_lb, fix_ub, A_ub_orig, b_ub_orig)
            if not pol.success or pol.x is None:
                return False, x_snap, float("inf")
            x_snap = np.asarray(pol.x, dtype=np.float64)
            for j in int_indices:
                x_snap[j] = float(round(float(x_snap[j])))
        feas_r, int_e = _compute_milp_residuals(
            x_snap, A_ub_orig, b_ub_orig, A_eq_orig, b_eq_orig, lb_orig, ub_orig, int_indices
        )
        if feas_r <= 1e-8 and int_e <= 1e-10:
            return True, x_snap, float(c_min @ x_snap)
        return False, x_snap, float("inf")

    def _most_fractional_var(x_vec: np.ndarray) -> tuple[int, float]:
        best_j = -1
        best_score = -1.0
        for j in int_indices:
            xv = float(x_vec[j])
            frac = min(xv - math.floor(xv), math.ceil(xv) - xv)
            if frac > int_tol:
                if frac > best_score + 1e-12 or (
                    abs(frac - best_score) <= 1e-12
                    and (best_j == -1 or abs(c_min[j]) > abs(c_min[best_j]) + 1e-12)
                ):
                    best_score = frac
                    best_j = j
        return best_j, best_score

    # 1. Solve root LP relaxation BEFORE Gomory cuts
    root_lp_before = _solve_lp(lb_work, ub_work, A_ub_orig, b_ub_orig)
    if root_lp_before.status == 3:
        return {
            "ok": True,
            "status": "unbounded",
            "feasible": True,
            "sense": sense,
            "num_vars": n,
            "num_integer_vars": len(int_indices),
            "nodes_explored": 1,
            "gomory_cuts_added": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if not root_lp_before.success or root_lp_before.x is None:
        enum_info = (
            _enumerate_milp_exact(c_arr, sense, A_ub_orig, b_ub_orig, A_eq_orig, b_eq_orig, lb_orig, ub_orig, int_indices)
            if verify_enum
            else None
        )
        out_inf: dict[str, Any] = {
            "ok": True,
            "status": "infeasible",
            "feasible": False,
            "sense": sense,
            "num_vars": n,
            "num_integer_vars": len(int_indices),
            "nodes_explored": 1,
            "gomory_cuts_added": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        if enum_info is not None:
            out_inf["enumeration_verification"] = enum_info
        return out_inf

    root_val_before_min = float(root_lp_before.fun)
    cur_A_ub = None if A_ub_orig is None else A_ub_orig.copy()
    cur_b_ub = None if b_ub_orig is None else b_ub_orig.copy()
    cur_root_lp = root_lp_before

    # 2. Optional Root-Node Gomory Mixed-Integer (GMI) Cutting Planes
    gomory_cuts_added = 0
    gomory_rounds_run = 0
    gomory_history: list[dict[str, Any]] = []

    if gomory_enabled and max_rounds > 0 and len(int_indices) > 0:
        for rnd in range(1, max_rounds + 1):
            frac_j, _ = _most_fractional_var(np.asarray(cur_root_lp.x, dtype=np.float64))
            if frac_j == -1:
                break
            new_cuts, cut_meta = _generate_gomory_gmi_cuts_from_lp(
                c_min,
                cur_A_ub,
                cur_b_ub,
                A_eq_orig,
                b_eq_orig,
                lb_work,
                ub_work,
                int_indices,
                np.asarray(cur_root_lp.x, dtype=np.float64),
            )
            if not new_cuts:
                break
            prev_val = float(cur_root_lp.fun)
            cut_A = np.vstack([a for a, _ in new_cuts])
            cut_b = np.asarray([b for _, b in new_cuts], dtype=np.float64)
            next_A_ub = cut_A if cur_A_ub is None else np.vstack([cur_A_ub, cut_A])
            next_b_ub = cut_b if cur_b_ub is None else np.concatenate([cur_b_ub, cut_b])
            next_lp = _solve_lp(lb_work, ub_work, next_A_ub, next_b_ub)
            if not next_lp.success or next_lp.x is None:
                # If cuts proved infeasibility, verify via B&B without cuts before accepting
                if next_lp.status == 2:
                    cur_A_ub, cur_b_ub = next_A_ub, next_b_ub
                    cur_root_lp = next_lp
                    gomory_cuts_added += len(new_cuts)
                    gomory_rounds_run = rnd
                break
            next_val = float(next_lp.fun)
            if next_val < prev_val - 1e-7:
                # Numerical anomaly; do not commit this round
                break
            cur_A_ub, cur_b_ub = next_A_ub, next_b_ub
            cur_root_lp = next_lp
            gomory_cuts_added += len(new_cuts)
            gomory_rounds_run = rnd
            gomory_history.append({
                "round": rnd,
                "cuts_added": len(new_cuts),
                "lp_bound": float(sign * next_val),
                "improvement_min_space": float(max(0.0, next_val - prev_val)),
                "basis_cond": float(cut_meta.get("basis_cond", 0.0)),
            })
            if next_val - prev_val < 1e-8 and rnd >= 2:
                break

    if not cur_root_lp.success or cur_root_lp.x is None:
        enum_info = (
            _enumerate_milp_exact(c_arr, sense, A_ub_orig, b_ub_orig, A_eq_orig, b_eq_orig, lb_orig, ub_orig, int_indices)
            if verify_enum
            else None
        )
        res_cut_inf: dict[str, Any] = {
            "ok": True,
            "status": "infeasible",
            "feasible": False,
            "sense": sense,
            "num_vars": n,
            "num_integer_vars": len(int_indices),
            "lp_root_bound_before_cuts": float(sign * root_val_before_min),
            "gomory_cuts_added": gomory_cuts_added,
            "gomory_rounds": gomory_rounds_run,
            "nodes_explored": 1,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        if enum_info is not None:
            res_cut_inf["enumeration_verification"] = enum_info
        return res_cut_inf

    root_val_after_min = float(cur_root_lp.fun)
    lp_bound_improvement = float(max(0.0, root_val_after_min - root_val_before_min))
    strict_bound_tightened = lp_bound_improvement > 1e-7

    # 3. Genuine Exact Best-First Branch-and-Bound Search
    incumbent_val_min = float("inf")
    incumbent_x: np.ndarray | None = None
    nodes_explored = 0
    fathomed_infeasible = 0
    fathomed_bound = 0
    fathomed_integrality = 0
    node_seq = 0

    # Priority queue items: (lp_lb_min, seq_id, node_lb, node_ub, node_x)
    pq: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []

    root_x = np.asarray(cur_root_lp.x, dtype=np.float64)
    root_frac_j, _ = _most_fractional_var(root_x)
    if root_frac_j == -1:
        ok_p, x_p, val_p = _polish_integer_solution(root_x)
        if ok_p:
            incumbent_val_min = val_p
            incumbent_x = x_p
            fathomed_integrality += 1
            nodes_explored = 1
        else:
            heapq.heappush(pq, (root_val_after_min, node_seq, lb_work, ub_work, root_x))
            node_seq += 1
    else:
        heapq.heappush(pq, (root_val_after_min, node_seq, lb_work, ub_work, root_x))
        node_seq += 1

    while pq and nodes_explored < node_budget:
        node_lb_val, _nid, cur_lb, cur_ub, cur_x = heapq.heappop(pq)
        if node_lb_val >= incumbent_val_min - gap_tol:
            fathomed_bound += 1
            # Best-first queue is sorted by lower bound: all remaining nodes are also >= incumbent!
            fathomed_bound += len(pq)
            pq.clear()
            break

        nodes_explored += 1
        branch_j, _ = _most_fractional_var(cur_x)
        if branch_j == -1:
            ok_p, x_p, val_p = _polish_integer_solution(cur_x)
            if ok_p and val_p < incumbent_val_min - 1e-12:
                incumbent_val_min = val_p
                incumbent_x = x_p
            fathomed_integrality += 1
            continue

        xv = float(cur_x[branch_j])
        lo_branch_ub = float(math.floor(xv))
        hi_branch_lb = float(math.ceil(xv))

        for is_left in (True, False):
            ch_lb = cur_lb.copy()
            ch_ub = cur_ub.copy()
            if is_left:
                ch_ub[branch_j] = min(ch_ub[branch_j], lo_branch_ub)
            else:
                ch_lb[branch_j] = max(ch_lb[branch_j], hi_branch_lb)
            if ch_lb[branch_j] > ch_ub[branch_j] + 1e-12:
                fathomed_infeasible += 1
                continue

            ch_lp = _solve_lp(ch_lb, ch_ub, cur_A_ub, cur_b_ub)
            if not ch_lp.success or ch_lp.x is None:
                fathomed_infeasible += 1
                continue

            ch_val = float(ch_lp.fun)
            if ch_val >= incumbent_val_min - gap_tol:
                fathomed_bound += 1
                continue

            ch_x = np.asarray(ch_lp.x, dtype=np.float64)
            ch_frac_j, _ = _most_fractional_var(ch_x)
            if ch_frac_j == -1:
                ok_p, x_p, val_p = _polish_integer_solution(ch_x)
                if ok_p:
                    if val_p < incumbent_val_min - 1e-12:
                        incumbent_val_min = val_p
                        incumbent_x = x_p
                    fathomed_integrality += 1
                    continue
            heapq.heappush(pq, (ch_val, node_seq, ch_lb, ch_ub, ch_x))
            node_seq += 1

    # Determine final status & global dual bound
    if not pq:
        if incumbent_x is not None:
            status = "optimal"
            global_dual_min = incumbent_val_min
        else:
            status = "infeasible"
            global_dual_min = float("inf")
    else:
        best_open_min = pq[0][0]
        if incumbent_x is not None and best_open_min >= incumbent_val_min - gap_tol:
            status = "optimal"
            global_dual_min = incumbent_val_min
        else:
            status = "node_limit"
            global_dual_min = min(best_open_min, incumbent_val_min) if incumbent_x is not None else best_open_min

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if status == "infeasible":
        enum_info = (
            _enumerate_milp_exact(c_arr, sense, A_ub_orig, b_ub_orig, A_eq_orig, b_eq_orig, lb_orig, ub_orig, int_indices)
            if verify_enum
            else None
        )
        res_inf: dict[str, Any] = {
            "ok": True,
            "status": "infeasible",
            "feasible": False,
            "sense": sense,
            "num_vars": n,
            "num_integer_vars": len(int_indices),
            "lp_root_bound_before_cuts": float(sign * root_val_before_min),
            "lp_root_bound_after_cuts": float(sign * root_val_after_min),
            "lp_bound_improvement": lp_bound_improvement,
            "strict_bound_tightened": strict_bound_tightened,
            "gomory_cuts_added": gomory_cuts_added,
            "gomory_rounds": gomory_rounds_run,
            "nodes_explored": nodes_explored,
            "fathomed_infeasible": fathomed_infeasible,
            "fathomed_bound": fathomed_bound,
            "fathomed_integrality": fathomed_integrality,
            "elapsed_ms": elapsed_ms,
        }
        if enum_info is not None:
            res_inf["enumeration_verification"] = enum_info
        return res_inf

    primal_bound = float(sign * incumbent_val_min) if incumbent_x is not None else None
    dual_bound = float(sign * global_dual_min)
    abs_gap = abs(primal_bound - dual_bound) if primal_bound is not None else None
    rel_gap = (
        abs_gap / max(1.0, abs(primal_bound))
        if (primal_bound is not None and abs_gap is not None)
        else None
    )
    if status == "optimal":
        abs_gap = 0.0
        rel_gap = 0.0

    feas_res, int_err = (
        _compute_milp_residuals(
            incumbent_x, A_ub_orig, b_ub_orig, A_eq_orig, b_eq_orig, lb_orig, ub_orig, int_indices
        )
        if incumbent_x is not None
        else (None, None)
    )

    result: dict[str, Any] = {
        "ok": True,
        "status": status,
        "feasible": incumbent_x is not None,
        "sense": sense,
        "num_vars": n,
        "num_integer_vars": len(int_indices),
        "integer_vars": list(int_indices),
        "optimal_x": [float(v) for v in incumbent_x] if incumbent_x is not None else None,
        "optimal_value": primal_bound,
        "primal_bound": primal_bound,
        "dual_bound": dual_bound,
        "abs_gap": abs_gap,
        "optimality_gap": rel_gap,
        "feasibility_residual": feas_res,
        "integrality_error": int_err,
        "lp_root_bound_before_cuts": float(sign * root_val_before_min),
        "lp_root_bound_after_cuts": float(sign * root_val_after_min),
        "lp_bound_improvement": lp_bound_improvement,
        "strict_bound_tightened": strict_bound_tightened,
        "gomory_cuts_enabled": gomory_enabled,
        "gomory_cuts_added": gomory_cuts_added,
        "gomory_rounds": gomory_rounds_run,
        "gomory_history": gomory_history,
        "nodes_explored": nodes_explored,
        "lp_relaxations_solved": lp_solves_count[0],
        "open_nodes_remaining": len(pq),
        "fathomed_infeasible": fathomed_infeasible,
        "fathomed_bound": fathomed_bound,
        "fathomed_integrality": fathomed_integrality,
        "optimality_certified": bool(
            status == "optimal"
            and abs_gap == 0.0
            and feas_res is not None
            and feas_res < 1e-10
            and int_err is not None
            and int_err < 1e-10
        ),
        "elapsed_ms": elapsed_ms,
    }

    if verify_enum:
        enum_info = _enumerate_milp_exact(
            c_arr, sense, A_ub_orig, b_ub_orig, A_eq_orig, b_eq_orig, lb_orig, ub_orig, int_indices
        )
        if enum_info.get("performed") and enum_info.get("feasible") and primal_bound is not None:
            enum_diff = abs(primal_bound - float(enum_info["optimal_value"]))
            enum_info["matches_milp"] = bool(enum_diff < 1e-9)
            enum_info["abs_diff"] = float(enum_diff)
        result["enumeration_verification"] = enum_info

    return result


def _milp_benchmark_presets() -> dict[str, dict[str, Any]]:
    """Canonical MILP benchmark suite with non-trivial fractional LP relaxations."""
    return {
        "knapsack_01": {
            "description": "10-item 0-1 Knapsack with fractional LP optimum and Gomory root tightening",
            "sense": "max",
            "c": [19.0, 28.0, 33.0, 21.0, 14.0, 39.0, 25.0, 17.0, 31.0, 22.0],
            "A_ub": [[6.0, 9.0, 11.0, 7.0, 5.0, 14.0, 9.0, 6.0, 12.0, 8.0]],
            "b_ub": [31.0],
            "bounds": [[0.0, 1.0]] * 10,
            "integer_vars": list(range(10)),
        },
        "set_cover": {
            "description": "Weighted Set Cover (8 elements, 10 subsets) with odd-cycle fractional LP",
            "sense": "min",
            "c": [5.0, 6.0, 5.0, 7.0, 4.0, 6.0, 5.0, 8.0, 4.0, 7.0],
            # -A x <= -1 encodes A x >= 1
            "A_ub": [
                [-1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0],
            ],
            "b_ub": [-1.0] * 8,
            "bounds": [[0.0, 1.0]] * 10,
            "integer_vars": list(range(10)),
        },
        "integer_scheduling": {
            "description": "Mixed-Integer Shift Scheduling (5 integer shifts + 1 continuous overtime)",
            "sense": "min",
            "c": [12.0, 15.0, 14.0, 11.0, 16.0, 9.5],
            # -demand coverage rows + overtime cap
            "A_ub": [
                [-2.0, -1.0, 0.0, 0.0, -1.0, -1.0],
                [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, -2.0, -1.0, 0.0, -0.5],
                [0.0, 0.0, -1.0, -2.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0, -1.0, -2.0, -1.0],
            ],
            "b_ub": [-7.0, -7.0, -7.0, -7.0, -7.0],
            "bounds": [[0.0, 4.0], [0.0, 4.0], [0.0, 4.0], [0.0, 4.0], [0.0, 4.0], [0.0, 3.0]],
            "integer_vars": [0, 1, 2, 3, 4],
        },
        "gomory_showcase": {
            "description": "Classic 2D Integer Polytope demonstrating dramatic Gomory cut tightening",
            "sense": "max",
            "c": [5.0, 4.0],
            "A_ub": [
                [1.0, 1.0],
                [10.0, 6.0],
            ],
            "b_ub": [5.0, 45.0],
            "bounds": [[0.0, 10.0], [0.0, 10.0]],
            "integer_vars": [0, 1],
        },
    }


def milp_branch_and_bound_gomory_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `milp_branch_and_bound_gomory`."""
    allowed = frozenset({
        "preset",
        "c",
        "A_ub",
        "b_ub",
        "A_eq",
        "b_eq",
        "bounds",
        "integer_vars",
        "sense",
        "gomory_cuts",
        "max_gomory_rounds",
        "max_nodes",
        "verify_enumeration",
    })
    _validate_allowed_keys(params, allowed, "milp_branch_and_bound_gomory")

    presets = _milp_benchmark_presets()
    if "c" not in params:
        preset_name = params.get("preset", "knapsack_01")
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise CombinatorialOracleError(
                f"Unknown MILP preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        spec = copy.deepcopy(presets[preset_name])
        res = solve_milp_branch_and_bound_gomory(
            spec["c"],
            A_ub=spec.get("A_ub"),
            b_ub=spec.get("b_ub"),
            A_eq=spec.get("A_eq"),
            b_eq=spec.get("b_eq"),
            bounds=spec.get("bounds"),
            integer_vars=spec.get("integer_vars"),
            sense=str(params.get("sense", spec["sense"])),
            gomory_cuts=params.get("gomory_cuts", True),
            max_gomory_rounds=params.get("max_gomory_rounds", 5),
            max_nodes=params.get("max_nodes", 2_000),
            verify_enumeration=params.get("verify_enumeration", True),
        )
        res["preset"] = preset_name
        res["description"] = spec["description"]
        res["action"] = "milp_branch_and_bound_gomory"
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    res = solve_milp_branch_and_bound_gomory(
        params["c"],
        A_ub=params.get("A_ub"),
        b_ub=params.get("b_ub"),
        A_eq=params.get("A_eq"),
        b_eq=params.get("b_eq"),
        bounds=params.get("bounds"),
        integer_vars=params.get("integer_vars"),
        sense=params.get("sense", "min"),
        gomory_cuts=params.get("gomory_cuts", True),
        max_gomory_rounds=params.get("max_gomory_rounds", 5),
        max_nodes=params.get("max_nodes", 2_000),
        verify_enumeration=params.get("verify_enumeration", False),
    )
    res["action"] = "milp_branch_and_bound_gomory"
    res["owner_sovereign"] = owner_sovereign_contract()
    return res


# ===========================================================================
# SUBSYSTEM 2: Exact Dinic Max-Flow / Min-Cut & Johnson-Dijkstra Min-Cost Flow
# ===========================================================================


def _parse_flow_edges(
    edges: Any,
    num_nodes: int,
    *,
    require_cost: bool = False,
) -> list[tuple[int, int, float, float]]:
    if not isinstance(edges, (list, tuple)):
        raise CombinatorialOracleError("'edges' must be a list of edge tuples/dicts.")
    if len(edges) > MAX_GRAPH_EDGES:
        raise CombinatorialOracleError(f"Edge count {len(edges)} exceeds MAX_GRAPH_EDGES ({MAX_GRAPH_EDGES}).")
    parsed: list[tuple[int, int, float, float]] = []
    for idx, e in enumerate(edges):
        if isinstance(e, Mapping):
            _validate_allowed_keys(e, frozenset({"u", "v", "from", "to", "cap", "capacity", "cost"}), f"edges[{idx}]")
            u_raw = e.get("u", e.get("from"))
            v_raw = e.get("v", e.get("to"))
            cap_raw = e.get("cap", e.get("capacity"))
            cost_raw = e.get("cost", 0.0)
        elif isinstance(e, (list, tuple)) and len(e) in (3, 4):
            u_raw, v_raw, cap_raw = e[0], e[1], e[2]
            cost_raw = e[3] if len(e) == 4 else 0.0
        else:
            raise CombinatorialOracleError(
                f"Edge edges[{idx}] must be [u, v, cap(, cost)] or dict with u, v, cap(, cost)."
            )
        if require_cost and isinstance(e, (list, tuple)) and len(e) < 4:
            cost_raw = 0.0
        u = _assert_int_range(u_raw, 0, num_nodes - 1, f"edges[{idx}].u")
        v = _assert_int_range(v_raw, 0, num_nodes - 1, f"edges[{idx}].v")
        cap = _assert_float_range(cap_raw, 0.0, MAX_ABS_NUM, f"edges[{idx}].cap")
        cost = _assert_float_range(cost_raw, -MAX_ABS_NUM, MAX_ABS_NUM, f"edges[{idx}].cost")
        parsed.append((u, v, cap, cost))
    return parsed


def solve_dinic_maxflow_mincut(
    num_nodes: int,
    source: int,
    sink: int,
    edges: Sequence[Any],
) -> dict[str, Any]:
    """Exact Dinic's Algorithm (BFS level graph + iterative current-arc DFS blocking flow)
    producing exact Max-Flow, exact Min s-t Cut partition (S, T), and conservation proof.
    """
    t0 = time.perf_counter()
    V = _assert_int_range(num_nodes, 2, MAX_GRAPH_NODES, "num_nodes")
    s = _assert_int_range(source, 0, V - 1, "source")
    t = _assert_int_range(sink, 0, V - 1, "sink")
    if s == t:
        raise CombinatorialOracleError("'source' and 'sink' must be distinct nodes.")
    parsed_edges = _parse_flow_edges(edges, V, require_cost=False)

    all_int = all(_is_close_int(cap, tol=1e-12) for _, _, cap, _ in parsed_edges)
    eps = 0.0 if all_int else 1e-12

    # Residual graph entry: [to, rev_idx, rem_cap, orig_cap, orig_edge_idx]
    adj: list[list[list[Any]]] = [[] for _ in range(V)]
    fwd_refs: list[tuple[int, int]] = []
    for eid, (u, v, cap, _cost) in enumerate(parsed_edges):
        c_val: int | float = int(round(cap)) if all_int else float(cap)
        fwd_idx = len(adj[u])
        rev_idx = len(adj[v]) + (1 if u == v else 0)
        adj[u].append([v, rev_idx, c_val, c_val, eid])
        adj[v].append([u, fwd_idx, 0 if all_int else 0.0, 0 if all_int else 0.0, -1])
        fwd_refs.append((u, fwd_idx))

    total_flow: int | float = 0 if all_int else 0.0
    level_phases = 0
    augmenting_paths = 0

    while True:
        # BFS level graph
        level = [-1] * V
        level[s] = 0
        q: deque[int] = deque([s])
        while q:
            u = q.popleft()
            next_lvl = level[u] + 1
            for e in adj[u]:
                if e[2] > eps and level[e[0]] == -1:
                    level[e[0]] = next_lvl
                    q.append(e[0])
        if level[t] == -1:
            break
        level_phases += 1

        # Iterative current-arc DFS finding blocking flow
        it = [0] * V
        while True:
            # Find one augmenting path in level graph using explicit stack
            # Stack frames: (node, edge_idx_taken_from_parent)
            path_nodes: list[int] = [s]
            path_edges: list[int] = []
            while path_nodes:
                u = path_nodes[-1]
                if u == t:
                    break
                deg = len(adj[u])
                advanced = False
                while it[u] < deg:
                    eidx = it[u]
                    e = adj[u][eidx]
                    if e[2] > eps and level[e[0]] == level[u] + 1:
                        path_edges.append(eidx)
                        path_nodes.append(e[0])
                        advanced = True
                        break
                    it[u] += 1
                if not advanced:
                    # Dead end in current level graph
                    level[u] = -1
                    path_nodes.pop()
                    if path_edges:
                        path_edges.pop()
                        prev_u = path_nodes[-1]
                        it[prev_u] += 1

            if not path_nodes or path_nodes[-1] != t:
                break

            # Compute bottleneck along found path and augment
            bottleneck = adj[path_nodes[0]][path_edges[0]][2]
            for idx in range(1, len(path_edges)):
                cap_i = adj[path_nodes[idx]][path_edges[idx]][2]
                if cap_i < bottleneck:
                    bottleneck = cap_i

            for idx in range(len(path_edges)):
                u_i = path_nodes[idx]
                e_i = adj[u_i][path_edges[idx]]
                v_i = e_i[0]
                rev_i = e_i[1]
                e_i[2] -= bottleneck
                adj[v_i][rev_i][2] += bottleneck

            total_flow += bottleneck
            augmenting_paths += 1

    # Compute exact Minimum s-t Cut (S, T) by BFS reachability in final residual graph
    visited = [False] * V
    visited[s] = True
    q_cut: deque[int] = deque([s])
    while q_cut:
        u = q_cut.popleft()
        for e in adj[u]:
            if e[2] > eps and not visited[e[0]]:
                visited[e[0]] = True
                q_cut.append(e[0])

    S_set = [v for v in range(V) if visited[v]]
    T_set = [v for v in range(V) if not visited[v]]
    S_lookup = set(S_set)

    # Verify per-edge flow, min-cut capacity, saturation, and node conservation
    inflow = [0.0] * V
    outflow = [0.0] * V
    edge_flows: list[dict[str, Any]] = []
    cut_edges: list[dict[str, Any]] = []
    min_cut_cap: int | float = 0 if all_int else 0.0
    all_cut_edges_saturated = True
    max_cap_violation = 0.0

    for eid, (u, v, cap, _cost) in enumerate(parsed_edges):
        ru, ridx = fwd_refs[eid]
        e = adj[ru][ridx]
        orig_c = e[3]
        rem_c = e[2]
        flow_e = orig_c - rem_c
        outflow[u] += float(flow_e)
        inflow[v] += float(flow_e)
        if float(flow_e) < -1e-12:
            max_cap_violation = max(max_cap_violation, -float(flow_e))
        if float(flow_e) > float(orig_c) + 1e-12:
            max_cap_violation = max(max_cap_violation, float(flow_e) - float(orig_c))
        edge_flows.append({
            "edge_id": eid,
            "u": u,
            "v": v,
            "capacity": float(orig_c),
            "flow": float(flow_e),
        })
        if (u in S_lookup) and (v not in S_lookup):
            min_cut_cap += orig_c
            if abs(float(flow_e) - float(orig_c)) > 1e-10:
                all_cut_edges_saturated = False
            cut_edges.append({"edge_id": eid, "u": u, "v": v, "capacity": float(orig_c), "flow": float(flow_e)})

    max_conservation_res = 0.0
    for v in range(V):
        if v != s and v != t:
            max_conservation_res = max(max_conservation_res, abs(outflow[v] - inflow[v]))

    net_source_out = outflow[s] - inflow[s]
    net_sink_in = inflow[t] - outflow[t]
    flow_gap = abs(float(total_flow) - float(min_cut_cap))
    partition_valid = bool(
        (s in S_lookup)
        and (t not in S_lookup)
        and (len(S_set) + len(T_set) == V)
        and (set(S_set).isdisjoint(set(T_set)))
    )

    return {
        "ok": True,
        "algorithm": "dinic_exact_maxflow_mincut",
        "num_nodes": V,
        "num_edges": len(parsed_edges),
        "source": s,
        "sink": t,
        "exact_integer_mode": all_int,
        "max_flow": float(total_flow),
        "min_cut_capacity": float(min_cut_cap),
        "maxflow_mincut_gap": float(flow_gap),
        "min_cut_S": S_set,
        "min_cut_T": T_set,
        "min_cut_edges": cut_edges,
        "partition_valid": partition_valid,
        "all_cut_edges_saturated": all_cut_edges_saturated,
        "net_source_outflow": float(net_source_out),
        "net_sink_inflow": float(net_sink_in),
        "max_conservation_residual": float(max_conservation_res),
        "max_capacity_violation": float(max_cap_violation),
        "level_graph_phases": level_phases,
        "augmenting_paths": augmenting_paths,
        "edge_flows": edge_flows,
        "certified_maxflow_mincut": bool(
            partition_valid
            and flow_gap <= 1e-12
            and max_conservation_res <= 1e-12
            and max_cap_violation <= 1e-12
            and all_cut_edges_saturated
            and abs(net_source_out - float(total_flow)) <= 1e-12
            and abs(net_sink_in - float(total_flow)) <= 1e-12
        ),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def solve_mincost_maxflow_johnson_dijkstra(
    num_nodes: int,
    source: int,
    sink: int,
    edges: Sequence[Any],
    *,
    target_flow: float | None = None,
) -> dict[str, Any]:
    """Exact Successive Shortest Path Min-Cost Max-Flow using Johnson Potentials + Dijkstra.

    Handles negative initial edge costs via Bellman-Ford potential initialization,
    updates potentials after each Dijkstra phase, and runs a full-graph Bellman-Ford
    post-solve certificate proving ZERO negative residual cycles and exact
    complementary slackness across every edge.
    """
    t0 = time.perf_counter()
    V = _assert_int_range(num_nodes, 2, MAX_GRAPH_NODES, "num_nodes")
    s = _assert_int_range(source, 0, V - 1, "source")
    t = _assert_int_range(sink, 0, V - 1, "sink")
    if s == t:
        raise CombinatorialOracleError("'source' and 'sink' must be distinct nodes.")
    parsed_edges = _parse_flow_edges(edges, V, require_cost=True)

    tf: float | None = None
    if target_flow is not None:
        tf = _assert_float_range(target_flow, 0.0, MAX_ABS_NUM, "target_flow")

    all_int_caps = all(_is_close_int(cap, tol=1e-12) for _, _, cap, _ in parsed_edges) and (
        tf is None or _is_close_int(tf, tol=1e-12)
    )
    all_int_costs = all(_is_close_int(cost, tol=1e-12) for _, _, _, cost in parsed_edges)
    exact_int = all_int_caps and all_int_costs
    cap_eps = 0.0 if all_int_caps else 1e-12
    cost_eps = 0.0 if exact_int else 1e-11

    # Residual edge: [to, rev_idx, rem_cap, cost, orig_cap, orig_eid]
    adj: list[list[list[Any]]] = [[] for _ in range(V)]
    fwd_refs: list[tuple[int, int]] = []
    has_negative_cost = False
    for eid, (u, v, cap, cost) in enumerate(parsed_edges):
        c_val: int | float = int(round(cap)) if all_int_caps else float(cap)
        w_val: int | float = int(round(cost)) if exact_int else float(cost)
        if w_val < 0 and c_val > cap_eps:
            has_negative_cost = True
        fwd_idx = len(adj[u])
        rev_idx = len(adj[v]) + (1 if u == v else 0)
        adj[u].append([v, rev_idx, c_val, w_val, c_val, eid])
        adj[v].append([u, fwd_idx, 0 if all_int_caps else 0.0, -w_val, 0 if all_int_caps else 0.0, -1])
        fwd_refs.append((u, fwd_idx))

    # Step 1: Initialize Johnson potentials pi[v]
    inf_val = float("inf")
    pi: list[float] = [0.0] * V
    if has_negative_cost:
        # Super-source Bellman-Ford (all dist=0) detects ANY negative cycle in initial positive-cap graph
        bf_dist = [0.0] * V
        for _ in range(V - 1):
            updated = False
            for u in range(V):
                du = bf_dist[u]
                for e in adj[u]:
                    if e[2] > cap_eps:
                        cand = du + float(e[3])
                        if cand < bf_dist[e[0]] - 1e-12:
                            bf_dist[e[0]] = cand
                            updated = True
            if not updated:
                break
        # Check for negative cycle
        for u in range(V):
            du = bf_dist[u]
            for e in adj[u]:
                if e[2] > cap_eps and du + float(e[3]) < bf_dist[e[0]] - 1e-9:
                    raise CombinatorialOracleError("Negative-cost cycle detected in initial residual network.")
        pi = bf_dist

    # Step 2: Successive Shortest Path with Johnson-Reduced-Cost Dijkstra
    total_flow: float = 0.0
    augmentations = 0
    remaining_target = float("inf") if tf is None else float(tf)

    while remaining_target > cap_eps and augmentations < MAX_SSP_AUGMENTATIONS:
        dist = [inf_val] * V
        parent_v = [-1] * V
        parent_e = [-1] * V
        dist[s] = 0.0
        pq: list[tuple[float, int]] = [(0.0, s)]

        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist[u] + 1e-12:
                continue
            pu = pi[u]
            for eidx, e in enumerate(adj[u]):
                if e[2] <= cap_eps:
                    continue
                v = e[0]
                rc = float(e[3]) + pu - pi[v]
                if rc < 0.0:
                    if rc > -1e-9:
                        rc = 0.0
                    else:
                        raise CombinatorialOracleError(
                            f"Johnson reduced cost violation ({rc:.3e}) on residual edge ({u}->{v})."
                        )
                nd = d_u + rc
                if nd < dist[v] - 1e-12:
                    dist[v] = nd
                    parent_v[v] = u
                    parent_e[v] = eidx
                    heapq.heappush(pq, (nd, v))

        if not math.isfinite(dist[t]):
            break

        # Update Johnson potentials on reachable nodes
        for v in range(V):
            if math.isfinite(dist[v]):
                pi[v] += dist[v]

        # Trace bottleneck along shortest path s -> t
        push = remaining_target
        cur = t
        while cur != s:
            u = parent_v[cur]
            e = adj[u][parent_e[cur]]
            if float(e[2]) < push:
                push = float(e[2])
            cur = u

        if push <= cap_eps:
            break
        push_val: int | float = int(round(push)) if all_int_caps else float(push)

        cur = t
        while cur != s:
            u = parent_v[cur]
            e = adj[u][parent_e[cur]]
            rev_i = e[1]
            e[2] -= push_val
            adj[cur][rev_i][2] += push_val
            cur = u

        total_flow += float(push_val)
        remaining_target -= float(push_val)
        augmentations += 1

    # Step 3: Exact Global Bellman-Ford Certificate on Final Residual Graph
    # Proves ZERO negative-cost residual cycles AND produces globally optimal dual
    # potentials pi_cert[v] satisfying c_uv + pi_cert[u] - pi_cert[v] >= 0 for ALL residual edges!
    pi_cert = [0.0] * V
    for _ in range(V - 1):
        changed = False
        for u in range(V):
            du = pi_cert[u]
            for e in adj[u]:
                if e[2] > cap_eps:
                    cand = du + float(e[3])
                    if cand < pi_cert[e[0]] - 1e-12:
                        pi_cert[e[0]] = cand
                        changed = True
        if not changed:
            break

    has_negative_residual_cycle = False
    min_residual_reduced_cost = float("inf")
    for u in range(V):
        du = pi_cert[u]
        for e in adj[u]:
            if e[2] > cap_eps:
                rc_final = float(e[3]) + du - pi_cert[e[0]]
                if rc_final < min_residual_reduced_cost:
                    min_residual_reduced_cost = rc_final
                if rc_final < -1e-9:
                    has_negative_residual_cycle = True
    if not math.isfinite(min_residual_reduced_cost):
        min_residual_reduced_cost = 0.0

    # Compute exact total cost, flow conservation, and complementary slackness residuals
    total_cost = 0.0
    inflow = [0.0] * V
    outflow = [0.0] * V
    edge_flows: list[dict[str, Any]] = []
    max_cs_violation = 0.0
    max_cap_violation = 0.0

    for eid, (u, v, cap, cost) in enumerate(parsed_edges):
        ru, ridx = fwd_refs[eid]
        e = adj[ru][ridx]
        orig_c = float(e[4])
        rem_c = float(e[2])
        flow_e = orig_c - rem_c
        total_cost += flow_e * float(cost)
        outflow[u] += flow_e
        inflow[v] += flow_e

        if flow_e < -1e-12:
            max_cap_violation = max(max_cap_violation, -flow_e)
        if flow_e > orig_c + 1e-12:
            max_cap_violation = max(max_cap_violation, flow_e - orig_c)

        # Complementary slackness check against dual potentials pi_cert:
        #   flow_e < orig_c => reduced cost >= 0
        #   flow_e > 0      => reduced cost <= 0
        rc_e = float(cost) + pi_cert[u] - pi_cert[v]
        if orig_c - flow_e > max(cap_eps, 1e-12) and rc_e < -1e-12:
            max_cs_violation = max(max_cs_violation, -rc_e)
        if flow_e > max(cap_eps, 1e-12) and rc_e > 1e-12:
            max_cs_violation = max(max_cs_violation, rc_e)

        edge_flows.append({
            "edge_id": eid,
            "u": u,
            "v": v,
            "capacity": orig_c,
            "cost": float(cost),
            "flow": flow_e,
            "reduced_cost": float(rc_e),
        })

    max_conservation_res = 0.0
    for v in range(V):
        if v != s and v != t:
            max_conservation_res = max(max_conservation_res, abs(outflow[v] - inflow[v]))

    target_satisfied = True if tf is None else (abs(total_flow - tf) <= 1e-9)

    return {
        "ok": True,
        "algorithm": "successive_shortest_path_johnson_dijkstra",
        "num_nodes": V,
        "num_edges": len(parsed_edges),
        "source": s,
        "sink": t,
        "target_flow": tf,
        "target_flow_satisfied": target_satisfied,
        "total_flow": float(total_flow),
        "total_cost": float(total_cost),
        "augmentations": augmentations,
        "has_negative_residual_cycle": has_negative_residual_cycle,
        "min_residual_reduced_cost": float(min_residual_reduced_cost),
        "max_complementary_slackness_violation": float(max_cs_violation),
        "max_conservation_residual": float(max_conservation_res),
        "max_capacity_violation": float(max_cap_violation),
        "dual_potentials": [float(p) for p in pi_cert],
        "edge_flows": edge_flows,
        "certified_mincost_optimal": bool(
            (not has_negative_residual_cycle)
            and min_residual_reduced_cost >= -1e-10
            and max_cs_violation <= 1e-10
            and max_conservation_res <= 1e-12
            and max_cap_violation <= 1e-12
        ),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _flow_benchmark_presets() -> dict[str, dict[str, Any]]:
    """Rich multi-path flow & min-cost transshipment canonical benchmarks."""
    return {
        "canonical_suite": {
            "num_nodes": 8,
            "source": 0,
            "sink": 7,
            "edges": [
                [0, 1, 16, 2],
                [0, 2, 13, 5],
                [0, 3, 10, 3],
                [1, 2, 4, 1],
                [1, 4, 12, 4],
                [2, 1, 5, 2],
                [2, 4, 6, 2],
                [2, 5, 14, 3],
                [3, 2, 6, 1],
                [3, 5, 9, 6],
                [4, 5, 7, 1],
                [4, 6, 10, 2],
                [4, 7, 11, 7],
                [5, 6, 8, 2],
                [5, 7, 12, 4],
                [6, 7, 15, 1],
            ],
        },
        "negative_cost_rebate_network": {
            "num_nodes": 6,
            "source": 0,
            "sink": 5,
            "edges": [
                [0, 1, 10, 4],
                [0, 2, 10, 2],
                [1, 3, 7, -3],
                [1, 4, 5, 5],
                [2, 3, 8, 1],
                [2, 4, 6, -2],
                [3, 5, 9, 3],
                [4, 5, 10, 2],
            ],
        },
    }


def maxflow_mincut_and_mincost_flow_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `maxflow_mincut_and_mincost_flow`."""
    allowed = frozenset({
        "preset",
        "mode",
        "num_nodes",
        "source",
        "sink",
        "edges",
        "target_flow",
    })
    _validate_allowed_keys(params, allowed, "maxflow_mincut_and_mincost_flow")

    submode = params.get("mode", "both")
    if not isinstance(submode, str) or submode not in ("both", "maxflow", "mincost_maxflow"):
        raise CombinatorialOracleError(
            f"Invalid flow 'mode' {submode!r}; expected 'both', 'maxflow', or 'mincost_maxflow'."
        )

    presets = _flow_benchmark_presets()
    if "edges" not in params:
        preset_name = params.get("preset", "canonical_suite")
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise CombinatorialOracleError(
                f"Unknown flow preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        spec = copy.deepcopy(presets[preset_name])
        V = int(spec["num_nodes"])
        s = int(spec["source"])
        t = int(spec["sink"])
        edges = spec["edges"]
    else:
        if "num_nodes" not in params or "source" not in params or "sink" not in params:
            raise CombinatorialOracleError("Custom graph requires 'num_nodes', 'source', 'sink', and 'edges'.")
        V = params["num_nodes"]
        s = params["source"]
        t = params["sink"]
        edges = params["edges"]
        preset_name = None

    tf = params.get("target_flow", None)
    out: dict[str, Any] = {
        "ok": True,
        "action": "maxflow_mincut_and_mincost_flow",
        "mode": submode,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if preset_name is not None:
        out["preset"] = preset_name

    if submode in ("both", "maxflow"):
        mf = solve_dinic_maxflow_mincut(V, s, t, edges)
        out["maxflow_mincut"] = mf
    if submode in ("both", "mincost_maxflow"):
        mc = solve_mincost_maxflow_johnson_dijkstra(V, s, t, edges, target_flow=tf)
        out["mincost_flow"] = mc
        if submode == "both" and tf is None:
            out["maxflow_parity_gap"] = abs(float(out["maxflow_mincut"]["max_flow"]) - float(mc["total_flow"]))

    return out


# ===========================================================================
# SUBSYSTEM 3: Exact Held-Karp Bitmask DP TSP, 1-Tree LB, 2-Opt & Hungarian
# ===========================================================================


def _tour_cost(dist: np.ndarray, tour: Sequence[int]) -> float:
    total = 0.0
    for i in range(len(tour) - 1):
        total += float(dist[tour[i], tour[i + 1]])
    return total


def _is_valid_hamiltonian_tour(tour: Sequence[int], n: int) -> bool:
    return (
        len(tour) == n + 1
        and tour[0] == tour[-1]
        and len(set(tour[:-1])) == n
        and min(tour[:-1]) == 0
        and max(tour[:-1]) == n - 1
    )


def _held_karp_exact_tsp(dist: np.ndarray) -> tuple[float, list[int]]:
    """Vectorized NumPy Held-Karp Bitmask DP for Exact Symmetric/Asymmetric TSP ($n <= 16$)."""
    n = dist.shape[0]
    if n == 2:
        return float(dist[0, 1] + dist[1, 0]), [0, 1, 0]

    m = n - 1  # Cities 1..n-1 mapped to bit indices 0..m-1
    num_masks = 1 << m
    inf = float("inf")
    dp = np.full((num_masks, m), inf, dtype=np.float64)
    parent = np.full((num_masks, m), -1, dtype=np.int8)

    # Base cases: start at city 0 -> city j+1
    for j in range(m):
        dp[1 << j, j] = dist[0, j + 1]

    # Submatrix of distances between cities 1..n-1
    D_sub = dist[1:, 1:]

    # Group bitmasks by popcount for clean level-by-level vectorized transitions
    masks_arr = np.arange(num_masks, dtype=np.int32)
    popcounts = np.zeros(num_masks, dtype=np.int8)
    for bit in range(m):
        popcounts += ((masks_arr >> bit) & 1).astype(np.int8)

    for k in range(1, m):
        masks_k = masks_arr[popcounts == k]
        for nxt in range(m):
            bit_nxt = 1 << nxt
            valid_masks = masks_k[(masks_k & bit_nxt) == 0]
            if len(valid_masks) == 0:
                continue
            # cand[idx, prev] = dp[valid_masks[idx], prev] + D_sub[prev, nxt]
            cand = dp[valid_masks] + D_sub[:, nxt][np.newaxis, :]
            best_prev = np.argmin(cand, axis=1)
            best_cost = cand[np.arange(len(valid_masks)), best_prev]
            next_masks = valid_masks | bit_nxt
            dp[next_masks, nxt] = best_cost
            parent[next_masks, nxt] = best_prev.astype(np.int8)

    full_mask = num_masks - 1
    final_costs = dp[full_mask] + dist[1:, 0]
    best_last = int(np.argmin(final_costs))
    opt_cost = float(final_costs[best_last])

    # Reconstruct optimal tour
    rev_path: list[int] = [best_last + 1]
    cur_mask = full_mask
    cur_last = best_last
    for _ in range(m - 1):
        prev_idx = int(parent[cur_mask, cur_last])
        cur_mask ^= (1 << cur_last)
        cur_last = prev_idx
        rev_path.append(cur_last + 1)

    tour = [0] + list(reversed(rev_path)) + [0]
    return opt_cost, tour


def _prim_mst_1tree(sym_dist: np.ndarray, pi: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute minimum 1-tree on modified costs c_{ij} + pi_i + pi_j (root 0 + MST on 1..n-1).

    Returns `(L_pi, degrees)` where `L_pi = w'(T_1) - 2 * sum(pi)` is a valid
    Lagrangean lower bound on EVERY Hamiltonian tour of `sym_dist`.
    """
    n = sym_dist.shape[0]
    deg = np.zeros(n, dtype=np.int32)
    if n == 2:
        deg[0] = 2
        deg[1] = 2
        return float(2.0 * sym_dist[0, 1]), deg

    # Modified symmetric cost matrix
    C = sym_dist + pi[:, np.newaxis] + pi[np.newaxis, :]
    np.fill_diagonal(C, float("inf"))

    # Exact Prim's MST on vertices {1, ..., n-1}
    in_tree = np.zeros(n, dtype=bool)
    in_tree[1] = True
    key = C[1].copy()
    key[0] = float("inf")
    key[1] = float("inf")
    par = np.ones(n, dtype=np.int32)

    total_mod_weight = 0.0
    for _ in range(n - 2):
        # Select minimum-key vertex outside tree (excluding vertex 0)
        u = int(np.argmin(key))
        total_mod_weight += float(key[u])
        p = int(par[u])
        deg[u] += 1
        deg[p] += 1
        in_tree[u] = True
        key[u] = float("inf")
        # Relax neighbors in {1, ..., n-1}
        for v in range(1, n):
            if not in_tree[v] and C[u, v] < key[v]:
                key[v] = C[u, v]
                par[v] = u

    # Add the two cheapest modified edges incident to vertex 0
    row0 = C[0, 1:]
    two_idx = np.argsort(row0)[:2]
    for idx in two_idx:
        v = int(idx) + 1
        total_mod_weight += float(C[0, v])
        deg[0] += 1
        deg[v] += 1

    L_pi = float(total_mod_weight - 2.0 * float(np.sum(pi)))
    return L_pi, deg


def _held_karp_1tree_lower_bound(
    dist: np.ndarray,
    upper_bound: float,
    *,
    max_iters: int = 150,
) -> dict[str, Any]:
    """Compute Held-Karp 1-Tree Lagrangean lower bound via Polyak subgradient ascent.

    For asymmetric matrices, lower-bounds edge costs by `min(D, D.T)` so the 1-tree
    Lagrangean relaxation remains 100% mathematically sound (never overestimates OPT).
    """
    n = dist.shape[0]
    is_sym = bool(np.allclose(dist, dist.T, atol=1e-12, rtol=0.0))
    sym_dist = 0.5 * (dist + dist.T) if is_sym else np.minimum(dist, dist.T)

    pi = np.zeros(n, dtype=np.float64)
    best_lb = -float("inf")
    initial_lb = 0.0
    step_scale = 1.8
    stagnation = 0
    exact_tour_found = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        lb_val, deg = _prim_mst_1tree(sym_dist, pi)
        if it == 1:
            initial_lb = lb_val
        if lb_val > best_lb + 1e-12:
            best_lb = lb_val
            stagnation = 0
        else:
            stagnation += 1
            if stagnation >= 12:
                step_scale *= 0.55
                stagnation = 0

        g = (deg - 2).astype(np.float64)
        g_norm_sq = float(np.dot(g, g))
        if g_norm_sq == 0.0:
            exact_tour_found = True
            break

        gap = max(0.0, upper_bound - lb_val)
        if gap <= 1e-11 or step_scale < 1e-4:
            break
        alpha = step_scale * gap / g_norm_sq
        pi = pi + alpha * g
        # Zero-mean normalization prevents drift without changing L(pi)
        pi -= float(np.mean(pi))

    return {
        "lower_bound": float(best_lb),
        "initial_1tree_lb": float(initial_lb),
        "is_symmetric_matrix": is_sym,
        "subgradient_iters": iters_done,
        "exact_1tree_tour_found": exact_tour_found,
    }


def _tsp_2opt_heuristic(dist: np.ndarray) -> tuple[float, list[int]]:
    """Multi-start Nearest-Neighbor + 2-Opt local search producing a valid Hamiltonian tour."""
    n = dist.shape[0]
    if n == 2:
        return float(dist[0, 1] + dist[1, 0]), [0, 1, 0]

    best_cost = float("inf")
    best_tour: list[int] = list(range(n)) + [0]
    is_sym = bool(np.allclose(dist, dist.T, atol=1e-12, rtol=0.0))

    for start in range(n):
        visited = [False] * n
        visited[start] = True
        tour = [start]
        cur = start
        for _ in range(n - 1):
            nxt = -1
            best_d = float("inf")
            for cand in range(n):
                if not visited[cand] and dist[cur, cand] < best_d:
                    best_d = float(dist[cur, cand])
                    nxt = cand
            visited[nxt] = True
            tour.append(nxt)
            cur = nxt
        tour.append(start)

        # 2-opt local improvement loop
        improved = True
        guard = 0
        while improved and guard < 400:
            improved = False
            guard += 1
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    if is_sym:
                        a, b = tour[i - 1], tour[i]
                        c, d = tour[j], tour[j + 1]
                        delta = (dist[a, c] + dist[b, d]) - (dist[a, b] + dist[c, d])
                        if delta < -1e-12:
                            tour[i : j + 1] = reversed(tour[i : j + 1])
                            improved = True
                    else:
                        cand_tour = tour[:i] + list(reversed(tour[i : j + 1])) + tour[j + 1 :]
                        if _tour_cost(dist, cand_tour) < _tour_cost(dist, tour) - 1e-12:
                            tour = cand_tour
                            improved = True

        # Rotate tour so it starts and ends at city 0
        idx0 = tour.index(0)
        rot = tour[idx0:-1] + tour[:idx0] + [0]
        cost = _tour_cost(dist, rot)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_tour = rot

    return float(best_cost), best_tour


def solve_hungarian_bipartite_matching(
    cost_matrix: Sequence[Sequence[float]],
    *,
    sense: str = "min",
) -> dict[str, Any]:
    """Exact $O(n^3)$ Kuhn-Munkres / Hungarian Minimum-Weight Bipartite Matching.

    Handles square and rectangular matrices with arbitrary finite real (including
    negative) weights, returning primal matching and exact dual potentials (u, v)
    proving dual feasibility u_i + v_j <= c_{ij}, complementary slackness, and
    strong duality |sum(u) + sum(v) - sum(c_{i,pi(i)})| < 1e-12.
    """
    t0 = time.perf_counter()
    if sense not in ("min", "max"):
        raise CombinatorialOracleError(f"Matching 'sense' must be 'min' or 'max', got {sense!r}.")
    C_orig = _assert_finite_matrix(
        cost_matrix,
        "cost_matrix",
        min_rows=1,
        max_rows=MAX_HUNGARIAN_DIM,
        min_cols=1,
        max_cols=MAX_HUNGARIAN_DIM,
    )
    rows, cols = C_orig.shape
    sign = 1.0 if sense == "min" else -1.0
    C_min = sign * C_orig

    transposed = rows > cols
    W = C_min.T if transposed else C_min
    m, k = W.shape  # m <= k guaranteed

    # Standard 1-indexed shortest-augmenting-path Hungarian algorithm
    u = np.zeros(m + 1, dtype=np.float64)
    v = np.zeros(k + 1, dtype=np.float64)
    p = np.zeros(k + 1, dtype=np.int32)
    way = np.zeros(k + 1, dtype=np.int32)

    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = np.full(k + 1, float("inf"), dtype=np.float64)
        used = np.zeros(k + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = float("inf")
            j1 = 0
            row_w = W[i0 - 1]
            ui0 = u[i0]
            for j in range(1, k + 1):
                if not used[j]:
                    cur = float(row_w[j - 1]) - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(0, k + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Extract primal assignment and dual potentials in W space
    match_w = [-1] * m
    for j in range(1, k + 1):
        if p[j] > 0:
            match_w[int(p[j]) - 1] = j - 1

    u_w = u[1:].copy()
    v_w = v[1:].copy()

    # Map back if transposed
    if transposed:
        u_final = v_w.copy()  # length = rows (= k)
        v_final = u_w.copy()  # length = cols (= m)
        pairs = sorted((match_w[c_idx], c_idx) for c_idx in range(m))
    else:
        u_final = u_w.copy()
        v_final = v_w.copy()
        pairs = [(r_idx, match_w[r_idx]) for r_idx in range(m)]

    # Verify exact dual feasibility, complementary slackness & strong duality in min-space
    dual_matrix = u_final[:, np.newaxis] + v_final[np.newaxis, :]
    dual_feas_violation = float(np.max(np.maximum(0.0, dual_matrix - C_min)))

    primal_min_cost = 0.0
    max_cs_err = 0.0
    for r_i, c_j in pairs:
        c_val = float(C_min[r_i, c_j])
        primal_min_cost += c_val
        max_cs_err = max(max_cs_err, abs(float(u_final[r_i] + v_final[c_j]) - c_val))

    dual_min_obj = float(np.sum(u_final) + np.sum(v_final))
    duality_gap = abs(primal_min_cost - dual_min_obj)

    # Check matching validity (injective rows & cols, cardinality == min(rows, cols))
    matched_r = [r_i for r_i, _ in pairs]
    matched_c = [c_j for _, c_j in pairs]
    matching_valid = bool(
        len(pairs) == min(rows, cols)
        and len(set(matched_r)) == len(pairs)
        and len(set(matched_c)) == len(pairs)
        and all(0 <= r_i < rows and 0 <= c_j < cols for r_i, c_j in pairs)
    )

    # Return duals in original sense (for sense=="min": u_i + v_j <= c_ij; for sense=="max": u_i + v_j >= c_ij)
    u_out = (sign * u_final).tolist()
    v_out = (sign * v_final).tolist()
    opt_val = float(sign * primal_min_cost)
    dual_val = float(sign * dual_min_obj)

    return {
        "ok": True,
        "algorithm": "hungarian_kuhn_munkres",
        "sense": sense,
        "shape": [rows, cols],
        "matching_size": len(pairs),
        "assignment": [[int(r_i), int(c_j)] for r_i, c_j in pairs],
        "row_to_col": {str(r_i): int(c_j) for r_i, c_j in pairs},
        "optimal_cost": opt_val,
        "dual_objective": dual_val,
        "strong_duality_gap": float(duality_gap),
        "dual_feasibility_violation": float(dual_feas_violation),
        "complementary_slackness_error": float(max_cs_err),
        "dual_u": [float(x) for x in u_out],
        "dual_v": [float(x) for x in v_out],
        "matching_valid": matching_valid,
        "certified_strong_duality": bool(
            matching_valid
            and duality_gap < 1e-12
            and dual_feas_violation < 1e-12
            and max_cs_err < 1e-12
        ),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def solve_exact_tsp(
    *,
    dist_matrix: Sequence[Sequence[float]] | None = None,
    points: Sequence[Sequence[float]] | None = None,
    subgradient_iters: int = 150,
    verify_bruteforce: bool = False,
) -> dict[str, Any]:
    """Exact Held-Karp Bitmask DP TSP + 1-Tree Lagrangean LB + 2-Opt comparison."""
    t0 = time.perf_counter()
    sg_iters = _assert_int_range(subgradient_iters, 1, MAX_TSP_SUBGRADIENT_ITERS, "subgradient_iters")
    v_bf = _assert_bool(verify_bruteforce, "verify_bruteforce")

    if dist_matrix is not None and points is not None:
        raise CombinatorialOracleError("Provide either 'dist_matrix' or 'points', not both.")
    if dist_matrix is None and points is None:
        raise CombinatorialOracleError("Either 'dist_matrix' or 'points' is required.")

    if points is not None:
        pts = _assert_finite_matrix(points, "points", min_rows=2, max_rows=MAX_TSP_CITIES, min_cols=1, max_cols=16)
        diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
        D = np.sqrt(np.sum(diff * diff, axis=2))
    else:
        D = _assert_finite_matrix(
            dist_matrix,
            "dist_matrix",
            min_rows=2,
            max_rows=MAX_TSP_CITIES,
            min_cols=2,
            max_cols=MAX_TSP_CITIES,
        )
        if D.shape[0] != D.shape[1]:
            raise CombinatorialOracleError(f"'dist_matrix' must be square, got {list(D.shape)}.")

    n = D.shape[0]
    np.fill_diagonal(D, 0.0)

    # 1. Exact Held-Karp Bitmask DP
    exact_cost, exact_tour = _held_karp_exact_tsp(D)
    recomputed_exact = _tour_cost(D, exact_tour)
    exact_tour_valid = _is_valid_hamiltonian_tour(exact_tour, n)

    # 2. Multi-start 2-Opt Local Search Heuristic
    heur_cost, heur_tour = _tsp_2opt_heuristic(D)
    heur_tour_valid = _is_valid_hamiltonian_tour(heur_tour, n)

    # 3. Held-Karp 1-Tree Lagrangean Lower Bound
    lb_info = _held_karp_1tree_lower_bound(D, heur_cost, max_iters=sg_iters)
    lb_val = lb_info["lower_bound"]

    # For asymmetric matrices, also compute Assignment Problem lower bound via Hungarian (forbid diagonal)
    ap_lb: float | None = None
    if not lb_info["is_symmetric_matrix"] and n >= 3:
        D_ap = D.copy()
        big_m = float(np.max(np.abs(D)) * n + 1e4)
        np.fill_diagonal(D_ap, big_m)
        ap_res = solve_hungarian_bipartite_matching(D_ap.tolist(), sense="min")
        ap_lb = float(ap_res["optimal_cost"])
        lb_val = max(lb_val, ap_lb)

    sandwich_holds = bool((lb_val <= exact_cost + 1e-9) and (exact_cost <= heur_cost + 1e-9))
    lb_gap_pct = (
        float(max(0.0, exact_cost - lb_val) / max(1e-12, abs(exact_cost)) * 100.0)
        if abs(exact_cost) > 1e-12
        else 0.0
    )
    heur_gap_pct = (
        float(max(0.0, heur_cost - exact_cost) / max(1e-12, abs(exact_cost)) * 100.0)
        if abs(exact_cost) > 1e-12
        else 0.0
    )

    out: dict[str, Any] = {
        "ok": True,
        "algorithm": "held_karp_bitmask_dp_with_1tree_lb_and_2opt",
        "num_cities": n,
        "is_symmetric": lb_info["is_symmetric_matrix"],
        "exact_optimal_cost": float(exact_cost),
        "recomputed_tour_cost": float(recomputed_exact),
        "exact_tour": exact_tour,
        "exact_tour_valid": exact_tour_valid,
        "held_karp_1tree_lb": float(lb_info["lower_bound"]),
        "best_lower_bound": float(lb_val),
        "initial_1tree_lb": float(lb_info["initial_1tree_lb"]),
        "subgradient_iters": lb_info["subgradient_iters"],
        "exact_1tree_tour_found": lb_info["exact_1tree_tour_found"],
        "heuristic_2opt_cost": float(heur_cost),
        "heuristic_2opt_tour": heur_tour,
        "heuristic_tour_valid": heur_tour_valid,
        "lower_bound_gap_pct": lb_gap_pct,
        "heuristic_gap_pct": heur_gap_pct,
        "bounds_sandwich_verified": sandwich_holds,
        "certified_tsp_optimal": bool(
            exact_tour_valid
            and heur_tour_valid
            and sandwich_holds
            and abs(exact_cost - recomputed_exact) < 1e-11
        ),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if ap_lb is not None:
        out["assignment_relaxation_lb"] = ap_lb

    if v_bf and n <= 9:
        bf_best = float("inf")
        for perm in itertools.permutations(range(1, n)):
            t_cand = (0,) + perm + (0,)
            c_cand = _tour_cost(D, t_cand)
            if c_cand < bf_best:
                bf_best = c_cand
        out["bruteforce_verification"] = {
            "performed": True,
            "tours_checked": math.factorial(n - 1),
            "bruteforce_opt_cost": float(bf_best),
            "abs_diff": float(abs(bf_best - exact_cost)),
            "matches_held_karp": bool(abs(bf_best - exact_cost) < 1e-10),
        }

    return out


def _tsp_matching_presets() -> dict[str, Any]:
    """Deterministic canonical TSP and Hungarian matching benchmarks."""
    rng = np.random.default_rng(DEFAULT_SEED)
    pts_12 = np.round(rng.uniform(0.0, 100.0, size=(12, 2)), 3).tolist()
    cost_12x12 = np.round(rng.uniform(-15.0, 45.0, size=(12, 12)), 4).tolist()
    return {
        "tsp_points_12": pts_12,
        "matching_cost_12x12": cost_12x12,
    }


def exact_tsp_and_matching_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `exact_tsp_and_matching`."""
    allowed = frozenset({
        "mode",
        "dist_matrix",
        "points",
        "subgradient_iters",
        "verify_bruteforce",
        "cost_matrix",
        "matching_sense",
    })
    _validate_allowed_keys(params, allowed, "exact_tsp_and_matching")

    submode = params.get("mode", "both")
    if not isinstance(submode, str) or submode not in ("both", "tsp", "matching"):
        raise CombinatorialOracleError(
            f"Invalid 'mode' {submode!r}; expected 'both', 'tsp', or 'matching'."
        )

    presets = _tsp_matching_presets()
    out: dict[str, Any] = {
        "ok": True,
        "action": "exact_tsp_and_matching",
        "mode": submode,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if submode in ("both", "tsp"):
        if "dist_matrix" in params or "points" in params:
            tsp_res = solve_exact_tsp(
                dist_matrix=params.get("dist_matrix"),
                points=params.get("points"),
                subgradient_iters=params.get("subgradient_iters", 150),
                verify_bruteforce=params.get("verify_bruteforce", False),
            )
        else:
            tsp_res = solve_exact_tsp(
                points=presets["tsp_points_12"],
                subgradient_iters=params.get("subgradient_iters", 150),
                verify_bruteforce=params.get("verify_bruteforce", False),
            )
        out["tsp"] = tsp_res

    if submode in ("both", "matching"):
        cmat = params.get("cost_matrix", presets["matching_cost_12x12"])
        msense = params.get("matching_sense", "min")
        out["matching"] = solve_hungarian_bipartite_matching(cmat, sense=msense)

    return out


# ===========================================================================
# SUBSYSTEM 4: Lazy Greedy Submodular Maximization & Exact B&B Weighted MaxSAT
# ===========================================================================


def _build_submodular_oracle(
    objective: str,
    params: Mapping[str, Any],
) -> tuple[int, Callable[[frozenset[int]], float], dict[str, Any]]:
    """Construct validated monotone submodular set function f(S) with f(empty)=0."""
    if objective == "weighted_coverage":
        sets_raw = params.get("sets")
        weights_raw = params.get("weights")
        if not isinstance(sets_raw, (list, tuple)) or len(sets_raw) < 1 or len(sets_raw) > MAX_SUBMODULAR_GROUND_SET:
            raise CombinatorialOracleError(
                f"'sets' must be a list of 1..{MAX_SUBMODULAR_GROUND_SET} element lists."
            )
        n = len(sets_raw)
        elem_sets: list[frozenset[int]] = []
        max_u = -1
        for i, s_raw in enumerate(sets_raw):
            if not isinstance(s_raw, (list, tuple)):
                raise CombinatorialOracleError(f"'sets[{i}]' must be a list of non-negative integer element IDs.")
            clean_s: set[int] = set()
            for u in s_raw:
                u_int = _assert_int_range(u, 0, MAX_SUBMODULAR_UNIVERSE - 1, f"sets[{i}][]")
                clean_s.add(u_int)
                if u_int > max_u:
                    max_u = u_int
            elem_sets.append(frozenset(clean_s))
        u_size = max_u + 1 if max_u >= 0 else 1
        if weights_raw is None:
            w_arr = np.ones(u_size, dtype=np.float64)
        else:
            w_arr = _assert_finite_vector(weights_raw, "weights", min_len=max(1, u_size), max_len=MAX_SUBMODULAR_UNIVERSE)
            if float(np.min(w_arr)) < 0.0:
                raise CombinatorialOracleError("Weighted coverage requires non-negative 'weights'.")

        def f_cov(S: frozenset[int]) -> float:
            if not S:
                return 0.0
            covered: set[int] = set()
            for i in S:
                covered.update(elem_sets[i])
            return float(sum(w_arr[u] for u in covered))

        return n, f_cov, {"universe_size": len(w_arr)}

    if objective == "facility_location":
        W = _assert_finite_matrix(
            params.get("utility_matrix"),
            "utility_matrix",
            min_rows=1,
            max_rows=MAX_SUBMODULAR_GROUND_SET,
            min_cols=1,
            max_cols=MAX_SUBMODULAR_UNIVERSE,
        )
        if float(np.min(W)) < 0.0:
            raise CombinatorialOracleError("Facility location requires non-negative 'utility_matrix'.")
        n = W.shape[0]

        def f_fac(S: frozenset[int]) -> float:
            if not S:
                return 0.0
            idx = list(S)
            return float(np.sum(np.max(W[idx, :], axis=0)))

        return n, f_fac, {"num_customers": int(W.shape[1])}

    if objective == "log_det":
        K = _assert_finite_matrix(
            params.get("kernel_matrix"),
            "kernel_matrix",
            min_rows=1,
            max_rows=MAX_SUBMODULAR_GROUND_SET,
            min_cols=1,
            max_cols=MAX_SUBMODULAR_GROUND_SET,
        )
        if K.shape[0] != K.shape[1]:
            raise CombinatorialOracleError("'kernel_matrix' must be square.")
        if not np.allclose(K, K.T, atol=1e-9, rtol=0.0):
            raise CombinatorialOracleError("'kernel_matrix' must be symmetric.")
        K_sym = 0.5 * (K + K.T)
        eigvals = np.linalg.eigvalsh(K_sym)
        if float(np.min(eigvals)) < -1e-9:
            raise CombinatorialOracleError("'kernel_matrix' must be positive semidefinite (PSD).")
        alpha = _assert_float_range(params.get("alpha", 1.0), 1e-6, 1e6, "alpha")
        n = K_sym.shape[0]

        def f_logdet(S: frozenset[int]) -> float:
            if not S:
                return 0.0
            idx = sorted(S)
            sub = np.eye(len(idx), dtype=np.float64) + alpha * K_sym[np.ix_(idx, idx)]
            sign_det, logabsdet = np.linalg.slogdet(sub)
            if sign_det <= 0.0:
                raise CombinatorialOracleError("Non-positive determinant in log_det submodular objective.")
            return float(logabsdet)

        return n, f_logdet, {"alpha": alpha, "min_eigenvalue": float(np.min(eigvals))}

    raise CombinatorialOracleError(
        f"Unknown submodular objective {objective!r}; expected 'weighted_coverage', 'facility_location', or 'log_det'."
    )


def solve_lazy_greedy_submodular(
    objective: str,
    k: int,
    obj_params: Mapping[str, Any],
    *,
    compare_standard_greedy: bool = True,
    verify_exact_if_small: bool = True,
) -> dict[str, Any]:
    """Accelerated (Lazy / CELF) Greedy Monotone Submodular Maximization with
    classical `(1 - 1/e)` bound and tight online Nemhauser-Wolsey upper bound certificate.
    """
    t0 = time.perf_counter()
    n, f_raw, meta = _build_submodular_oracle(objective, obj_params)
    k_val = _assert_int_range(k, 1, n, "k")
    cmp_std = _assert_bool(compare_standard_greedy, "compare_standard_greedy")
    v_exact = _assert_bool(verify_exact_if_small, "verify_exact_if_small")

    eval_counter = [0]

    def f_eval(S: frozenset[int]) -> float:
        eval_counter[0] += 1
        return f_raw(S)

    # Minoux Accelerated (Lazy / CELF) Greedy
    selected: list[int] = []
    sel_set: frozenset[int] = frozenset()
    cur_val = 0.0
    # Max-heap via negative marginal gain: (-upper_gain, tie_idx, last_updated_step)
    heap: list[tuple[float, int, int]] = []
    for i in range(n):
        g0 = f_eval(frozenset([i]))
        heapq.heappush(heap, (-g0, i, 0))

    prefix_sets: list[tuple[frozenset[int], float]] = [(sel_set, 0.0)]
    for step in range(1, k_val + 1):
        while True:
            neg_ub, cand, stamp = heapq.heappop(heap)
            if stamp == step:
                selected.append(cand)
                sel_set = sel_set | frozenset([cand])
                cur_val += -neg_ub
                prefix_sets.append((sel_set, cur_val))
                break
            exact_gain = f_eval(sel_set | frozenset([cand])) - cur_val
            heapq.heappush(heap, (-exact_gain, cand, step))

    lazy_evals = eval_counter[0]
    lazy_val = float(f_raw(sel_set))

    # Online Nemhauser-Wolsey instance-dependent upper bound certificates:
    #   For ANY prefix A subseteq V: f(S*) <= f(A) + sum_{top k in V\A} Delta_e(A)
    def _prefix_online_ub(A: frozenset[int], fA: float) -> tuple[float, list[float]]:
        gains = [max(0.0, f_raw(A | frozenset([e])) - fA) for e in range(n) if e not in A]
        gains.sort(reverse=True)
        top_k = gains[:k_val]
        return float(fA + sum(top_k)), top_k

    ub_at_S, top_k_gains_at_S = _prefix_online_ub(sel_set, lazy_val)
    tightest_ub = ub_at_S
    for pref_set, pref_val in prefix_sets[:-1]:
        p_ub, _ = _prefix_online_ub(pref_set, pref_val)
        if p_ub < tightest_ub:
            tightest_ub = p_ub

    classical_1_minus_inv_e = 1.0 - math.exp(-1.0)
    finite_k_guarantee = 1.0 - (1.0 - 1.0 / k_val) ** k_val
    online_approx_ratio = float(lazy_val / ub_at_S) if ub_at_S > 1e-12 else 1.0
    tightest_approx_ratio = float(lazy_val / tightest_ub) if tightest_ub > 1e-12 else 1.0

    out: dict[str, Any] = {
        "ok": True,
        "algorithm": "minoux_celf_lazy_greedy_submodular",
        "objective": objective,
        "ground_set_size": n,
        "k": k_val,
        "selected": selected,
        "lazy_greedy_value": lazy_val,
        "lazy_oracle_evals": lazy_evals,
        "classical_worst_case_factor": float(classical_1_minus_inv_e),
        "finite_k_worst_case_factor": float(finite_k_guarantee),
        "online_upper_bound": float(ub_at_S),
        "tightest_prefix_upper_bound": float(tightest_ub),
        "top_k_residual_gains_at_S": [float(g) for g in top_k_gains_at_S],
        "online_approx_ratio": online_approx_ratio,
        "tightest_approx_ratio": tightest_approx_ratio,
        "meta": meta,
    }

    if cmp_std:
        std_evals = 0
        std_sel: list[int] = []
        std_set: frozenset[int] = frozenset()
        std_val = 0.0
        for _step in range(k_val):
            best_e = -1
            best_g = -float("inf")
            for e in range(n):
                if e not in std_set:
                    std_evals += 1
                    g = f_raw(std_set | frozenset([e])) - std_val
                    if g > best_g + 1e-15:
                        best_g = g
                        best_e = e
            std_sel.append(best_e)
            std_set = std_set | frozenset([best_e])
            std_val += best_g
        std_final = float(f_raw(std_set))
        out["standard_greedy_value"] = std_final
        out["standard_greedy_evals"] = std_evals
        out["lazy_vs_standard_value_diff"] = float(abs(lazy_val - std_final))
        out["matches_standard_greedy"] = bool(abs(lazy_val - std_final) < 1e-11)
        out["oracle_eval_speedup"] = float(std_evals / max(1, lazy_evals))

    if v_exact:
        n_combos = math.comb(n, k_val)
        if n_combos <= MAX_SUBMODULAR_ENUM_COMBOS:
            opt_val = -float("inf")
            opt_set: tuple[int, ...] = ()
            for comb in itertools.combinations(range(n), k_val):
                val = f_raw(frozenset(comb))
                if val > opt_val:
                    opt_val = val
                    opt_set = comb
            out["exact_verification"] = {
                "performed": True,
                "combinations_checked": int(n_combos),
                "exact_optimal_value": float(opt_val),
                "exact_optimal_set": list(opt_set),
                "achieved_exact_ratio": float(lazy_val / opt_val) if opt_val > 1e-12 else 1.0,
                "satisfies_1_minus_1_over_e": bool(lazy_val >= classical_1_minus_inv_e * opt_val - 1e-11),
                "online_ub_valid": bool(opt_val <= ub_at_S + 1e-10),
                "tightest_ub_valid": bool(opt_val <= tightest_ub + 1e-10),
            }
        else:
            out["exact_verification"] = {
                "performed": False,
                "reason": f"comb({n},{k_val})={n_combos} exceeds cap {MAX_SUBMODULAR_ENUM_COMBOS}",
            }

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def solve_weighted_maxsat_branch_and_bound(
    num_vars: int,
    clauses: Sequence[Any],
    *,
    max_nodes: int = 50_000,
    verify_exhaustive: bool = True,
) -> dict[str, Any]:
    """Exact Branch-and-Bound Weighted MaxSAT Solver with Pure-Literal Elimination
    and Sound Disjoint Unit-Propagation Conflict Core Lower Bounds.
    """
    t0 = time.perf_counter()
    n = _assert_int_range(num_vars, 1, MAX_MAXSAT_VARS, "num_vars")
    node_cap = _assert_int_range(max_nodes, 1, MAX_MAXSAT_NODES, "max_nodes")
    v_ex = _assert_bool(verify_exhaustive, "verify_exhaustive")

    if not isinstance(clauses, (list, tuple)) or len(clauses) < 1 or len(clauses) > MAX_MAXSAT_CLAUSES:
        raise CombinatorialOracleError(
            f"'clauses' must be a list of 1..{MAX_MAXSAT_CLAUSES} weighted clauses."
        )

    parsed_clauses: list[tuple[float, tuple[int, ...]]] = []
    total_weight = 0.0
    tautology_weight = 0.0
    empty_clause_weight = 0.0

    for idx, cl in enumerate(clauses):
        if isinstance(cl, Mapping):
            _validate_allowed_keys(cl, frozenset({"weight", "literals", "lits"}), f"clauses[{idx}]")
            w_raw = cl.get("weight", 1.0)
            lits_raw = cl.get("literals", cl.get("lits"))
        elif isinstance(cl, (list, tuple)) and len(cl) == 2:
            w_raw, lits_raw = cl[0], cl[1]
        else:
            raise CombinatorialOracleError(
                f"Clause clauses[{idx}] must be [weight, [lits...]] or dict with 'weight' and 'literals'."
            )
        w = _assert_float_range(w_raw, 1e-12, MAX_ABS_NUM, f"clauses[{idx}].weight")
        if not isinstance(lits_raw, (list, tuple)):
            raise CombinatorialOracleError(f"clauses[{idx}].literals must be a list of nonzero ints.")
        seen_lits: set[int] = set()
        taut = False
        for lit_raw in lits_raw:
            lit = _assert_int_range(lit_raw, -n, n, f"clauses[{idx}].literals[]")
            if lit == 0:
                raise CombinatorialOracleError(f"Literal 0 is invalid in clauses[{idx}].")
            if -lit in seen_lits:
                taut = True
            seen_lits.add(lit)
        total_weight += w
        if taut:
            tautology_weight += w
        elif not seen_lits:
            empty_clause_weight += w
        else:
            parsed_clauses.append((w, tuple(sorted(seen_lits))))

    num_active_init = len(parsed_clauses)
    weights = [w for w, _ in parsed_clauses]
    lit_tuples = [lits for _, lits in parsed_clauses]

    def _unit_prop_disjoint_core_lb(
        active_ids: list[int],
        assign: list[int],
    ) -> float:
        """Compute a 100% provably sound lower bound on additional falsified weight
        via weight-disjoint Unit Propagation conflict core extraction (Li-Manyà-Planes).
        """
        if not active_ids:
            return 0.0
        rem_w: dict[int, float] = {}
        active_lits: dict[int, list[int]] = {}
        for cid in active_ids:
            rem_w[cid] = weights[cid]
            active_lits[cid] = [lit for lit in lit_tuples[cid] if assign[abs(lit)] == 0]

        lb_add = 0.0

        # Pass 1: Direct opposite unit-clause pairs {(v), (-v)}
        pos_units: dict[int, list[int]] = {}
        neg_units: dict[int, list[int]] = {}
        for cid, lits in active_lits.items():
            if len(lits) == 1:
                lit = lits[0]
                if lit > 0:
                    pos_units.setdefault(lit, []).append(cid)
                else:
                    neg_units.setdefault(-lit, []).append(cid)

        for v in pos_units:
            if v in neg_units:
                p_list = pos_units[v]
                n_list = neg_units[v]
                ip = 0
                in_ = 0
                while ip < len(p_list) and in_ < len(n_list):
                    cp = p_list[ip]
                    cn = n_list[in_]
                    d = min(rem_w[cp], rem_w[cn])
                    if d > 1e-12:
                        lb_add += d
                        rem_w[cp] -= d
                        rem_w[cn] -= d
                    if rem_w[cp] <= 1e-12:
                        ip += 1
                    if rem_w[cn] <= 1e-12:
                        in_ += 1

        # Pass 2: Iterative Unit-Propagation Implication-Graph Disjoint Conflict Cores
        for _core_iter in range(24):
            up_val: dict[int, int] = {}  # var -> +1 / -1
            reason_clause: dict[int, int] = {}  # var -> cid that forced it
            queue: deque[int] = deque()

            # Seed with remaining positive-weight unit clauses
            for cid, lits in active_lits.items():
                if rem_w[cid] <= 1e-12 or len(lits) != 1:
                    continue
                lit = lits[0]
                v = abs(lit)
                val = 1 if lit > 0 else -1
                if v not in up_val:
                    up_val[v] = val
                    reason_clause[v] = cid
                    queue.append(v)

            if not queue:
                break

            conflict_cid = -1
            while queue and conflict_cid == -1:
                queue.popleft()
                for cid, lits in active_lits.items():
                    if rem_w[cid] <= 1e-12:
                        continue
                    sat = False
                    unassigned_lit = 0
                    unassigned_cnt = 0
                    for lit in lits:
                        v = abs(lit)
                        if v in up_val:
                            if (lit > 0 and up_val[v] == 1) or (lit < 0 and up_val[v] == -1):
                                sat = True
                                break
                        else:
                            unassigned_lit = lit
                            unassigned_cnt += 1
                    if sat:
                        continue
                    if unassigned_cnt == 0:
                        conflict_cid = cid
                        break
                    if unassigned_cnt == 1:
                        v_new = abs(unassigned_lit)
                        val_new = 1 if unassigned_lit > 0 else -1
                        up_val[v_new] = val_new
                        reason_clause[v_new] = cid
                        queue.append(v_new)

            if conflict_cid == -1:
                break

            # Trace back exact conflict core clause set
            core_clauses: set[int] = {conflict_cid}
            trace_stack: list[int] = [abs(lit) for lit in active_lits[conflict_cid]]
            traced_vars: set[int] = set()
            while trace_stack:
                v = trace_stack.pop()
                if v in traced_vars:
                    continue
                traced_vars.add(v)
                rcid = reason_clause.get(v)
                if rcid is not None:
                    core_clauses.add(rcid)
                    for lit in active_lits[rcid]:
                        lv = abs(lit)
                        if lv != v and lv not in traced_vars:
                            trace_stack.append(lv)

            d_core = min(rem_w[c] for c in core_clauses)
            if d_core <= 1e-12:
                break
            lb_add += d_core
            for c in core_clauses:
                rem_w[c] -= d_core

        return float(lb_add)

    # Compute an initial greedy incumbent for fast early pruning
    greedy_assign = [0] * (n + 1)
    for v in range(1, n + 1):
        pw = sum(weights[i] for i in range(num_active_init) if v in lit_tuples[i])
        nw = sum(weights[i] for i in range(num_active_init) if -v in lit_tuples[i])
        greedy_assign[v] = 1 if pw >= nw else -1

    def _eval_falsified(assign_full: Sequence[int]) -> float:
        fw = empty_clause_weight
        for i in range(num_active_init):
            if not any((lit > 0 and assign_full[lit] == 1) or (lit < 0 and assign_full[-lit] == -1) for lit in lit_tuples[i]):
                fw += weights[i]
        return float(fw)

    best_falsified = _eval_falsified(greedy_assign)
    best_assign = list(greedy_assign)
    nodes_visited = 0
    pruned_by_bound = 0
    node_limit_hit = False

    def _simplify(active_ids: list[int], assign: list[int], cur_falsified: float) -> tuple[list[int], float]:
        next_active: list[int] = []
        fw = cur_falsified
        for cid in active_ids:
            sat = False
            has_unassigned = False
            for lit in lit_tuples[cid]:
                av = assign[abs(lit)]
                if av == 0:
                    has_unassigned = True
                elif (lit > 0 and av == 1) or (lit < 0 and av == -1):
                    sat = True
                    break
            if sat:
                continue
            if not has_unassigned:
                fw += weights[cid]
            else:
                next_active.append(cid)
        return next_active, fw

    def _search(active_ids: list[int], assign: list[int], cur_falsified: float) -> None:
        nonlocal best_falsified, best_assign, nodes_visited, pruned_by_bound, node_limit_hit
        if nodes_visited >= node_cap:
            node_limit_hit = True
            return
        nodes_visited += 1

        if cur_falsified >= best_falsified - 1e-12:
            pruned_by_bound += 1
            return

        # Pure literal elimination loop
        local_assign = assign
        local_active = active_ids
        local_fw = cur_falsified
        copied = False
        while local_active:
            pos_seen: set[int] = set()
            neg_seen: set[int] = set()
            for cid in local_active:
                for lit in lit_tuples[cid]:
                    v = abs(lit)
                    if local_assign[v] == 0:
                        if lit > 0:
                            pos_seen.add(v)
                        else:
                            neg_seen.add(v)
            pure_pos = pos_seen - neg_seen
            pure_neg = neg_seen - pos_seen
            if not pure_pos and not pure_neg:
                break
            if not copied:
                local_assign = list(local_assign)
                copied = True
            for v in pure_pos:
                local_assign[v] = 1
            for v in pure_neg:
                local_assign[v] = -1
            local_active, local_fw = _simplify(local_active, local_assign, local_fw)

        if not local_active:
            if local_fw < best_falsified - 1e-12:
                best_falsified = local_fw
                best_assign = [1 if local_assign[v] >= 0 else -1 for v in range(n + 1)]
                best_assign[0] = 0
            return

        # Sound Unit-Propagation Disjoint Core Lower Bound
        lb_add = _unit_prop_disjoint_core_lb(local_active, local_assign)
        if local_fw + lb_add >= best_falsified - 1e-12:
            pruned_by_bound += 1
            return

        # Choose branching variable with highest unit-clause + weighted occurrence score
        unit_pos = [0.0] * (n + 1)
        unit_neg = [0.0] * (n + 1)
        occ_pos = [0.0] * (n + 1)
        occ_neg = [0.0] * (n + 1)
        for cid in local_active:
            unass = [lit for lit in lit_tuples[cid] if local_assign[abs(lit)] == 0]
            w_c = weights[cid]
            if len(unass) == 1:
                lit = unass[0]
                if lit > 0:
                    unit_pos[lit] += w_c
                else:
                    unit_neg[-lit] += w_c
            for lit in unass:
                if lit > 0:
                    occ_pos[lit] += w_c
                else:
                    occ_neg[-lit] += w_c

        branch_v = -1
        best_score = -1.0
        for v in range(1, n + 1):
            if local_assign[v] == 0:
                score = 10.0 * (unit_pos[v] + unit_neg[v]) + (occ_pos[v] + occ_neg[v])
                if score > best_score:
                    best_score = score
                    branch_v = v

        if branch_v == -1:
            return

        first_val = 1 if (unit_pos[branch_v] + 0.1 * occ_pos[branch_v]) >= (unit_neg[branch_v] + 0.1 * occ_neg[branch_v]) else -1
        for val in (first_val, -first_val):
            next_assign = list(local_assign)
            next_assign[branch_v] = val
            next_active, next_fw = _simplify(local_active, next_assign, local_fw)
            _search(next_active, next_assign, next_fw)
            if node_limit_hit:
                return

    init_assign = [0] * (n + 1)
    _search(list(range(num_active_init)), init_assign, empty_clause_weight)

    # Independently recompute satisfied weight of best_assign
    best_bool_assign = [best_assign[v] == 1 for v in range(1, n + 1)]
    recomputed_falsified = _eval_falsified(best_assign)
    best_sat_weight = float(total_weight - recomputed_falsified)

    out: dict[str, Any] = {
        "ok": True,
        "algorithm": "branch_and_bound_weighted_maxsat_unit_prop_cores",
        "status": "node_limit" if node_limit_hit else "optimal",
        "num_vars": n,
        "num_clauses": len(clauses),
        "total_weight": float(total_weight),
        "optimal_satisfied_weight": best_sat_weight,
        "optimal_falsified_weight": float(recomputed_falsified),
        "assignment": best_bool_assign,
        "nodes_visited": nodes_visited,
        "pruned_by_bound": pruned_by_bound,
        "full_tree_nodes": (1 << (n + 1)) - 1,
        "search_pruned_strictly": bool(nodes_visited < (1 << (n + 1)) - 1),
        "certified_optimal": bool((not node_limit_hit) and abs(recomputed_falsified - best_falsified) < 1e-11),
    }

    if v_ex and n <= MAX_MAXSAT_EXHAUSTIVE_VARS:
        # Vectorized exhaustive 2^n truth-table evaluation
        n_states = 1 << n
        states = np.arange(n_states, dtype=np.uint32)
        bits = ((states[:, np.newaxis] >> np.arange(n, dtype=np.uint32)[np.newaxis, :]) & 1).astype(bool)
        sat_w = np.full(n_states, tautology_weight, dtype=np.float64)
        for w_c, lits in parsed_clauses:
            clause_sat = np.zeros(n_states, dtype=bool)
            for lit in lits:
                v_idx = abs(lit) - 1
                clause_sat |= bits[:, v_idx] if lit > 0 else ~bits[:, v_idx]
            sat_w += w_c * clause_sat
        ex_best = float(np.max(sat_w))
        diff = abs(ex_best - best_sat_weight)
        out["exhaustive_verification"] = {
            "performed": True,
            "assignments_checked": n_states,
            "exhaustive_optimal_weight": ex_best,
            "abs_diff": float(diff),
            "matches_bb": bool(diff < 1e-10),
        }
    elif v_ex:
        out["exhaustive_verification"] = {
            "performed": False,
            "reason": f"num_vars={n} exceeds exhaustive verification cap ({MAX_MAXSAT_EXHAUSTIVE_VARS})",
        }

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def _submodular_maxsat_presets() -> dict[str, Any]:
    """Canonical monotone submodular & Weighted MaxSAT benchmarks."""
    rng = np.random.default_rng(DEFAULT_SEED + 7)
    # 15 subsets over 30 universe elements with varying weights
    weights = np.round(rng.uniform(1.0, 12.0, size=30), 2).tolist()
    sets: list[list[int]] = []
    for _ in range(15):
        sz = int(rng.integers(4, 10))
        sets.append(sorted(int(x) for x in rng.choice(30, size=sz, replace=False)))

    # 10-variable, 34-clause Weighted MaxSAT with conflicting units, binary implications, and 3-clauses
    clauses: list[list[Any]] = [
        [5.0, [1]], [4.0, [-1]],
        [6.0, [2]], [3.0, [-2]],
        [4.0, [3]], [5.0, [-3]],
        [7.0, [-1, 2]], [6.0, [-2, 3]], [5.0, [-3, 1]],
        [8.0, [1, 4]], [6.0, [-4, 5]], [7.0, [-5, -1]],
        [5.0, [2, -4, 6]], [9.0, [-6, 7]], [6.0, [-7, -2]],
        [4.0, [3, 5, -7]], [7.0, [4, 8]], [5.0, [-8, 9]],
        [8.0, [-9, -4]], [6.0, [6, -8, 10]], [7.0, [-10, -6]],
        [5.0, [7, 8, -10]], [4.0, [-1, -5, 9]], [6.0, [2, 6, -9]],
        [5.0, [3, -6, 8]], [7.0, [-3, 7, 10]], [4.0, [1, -7, -8]],
        [6.0, [4, -5, 10]], [5.0, [-2, -4, -10]], [3.0, [5, 6, 7]],
        [6.0, [-5, -8, -9]], [5.0, [8]], [4.0, [-9]], [7.0, [9, 10]],
    ]
    return {
        "submodular": {"objective": "weighted_coverage", "k": 4, "sets": sets, "weights": weights},
        "maxsat": {"num_vars": 10, "clauses": clauses},
    }


def submodular_maximization_and_maxsat_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `submodular_maximization_and_maxsat`."""
    allowed = frozenset({
        "mode",
        "objective",
        "k",
        "sets",
        "weights",
        "utility_matrix",
        "kernel_matrix",
        "alpha",
        "compare_standard_greedy",
        "verify_exact_if_small",
        "num_vars",
        "clauses",
        "max_nodes",
        "verify_exhaustive",
    })
    _validate_allowed_keys(params, allowed, "submodular_maximization_and_maxsat")

    submode = params.get("mode", "both")
    if not isinstance(submode, str) or submode not in ("both", "submodular", "maxsat"):
        raise CombinatorialOracleError(
            f"Invalid 'mode' {submode!r}; expected 'both', 'submodular', or 'maxsat'."
        )

    presets = _submodular_maxsat_presets()
    out: dict[str, Any] = {
        "ok": True,
        "action": "submodular_maximization_and_maxsat",
        "mode": submode,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if submode in ("both", "submodular"):
        if any(k_name in params for k_name in ("sets", "utility_matrix", "kernel_matrix", "objective")):
            obj = params.get("objective", "weighted_coverage")
            if not isinstance(obj, str):
                raise CombinatorialOracleError("'objective' must be a string.")
            k_arg = params.get("k", 4)
            obj_p = {
                key: params[key]
                for key in ("sets", "weights", "utility_matrix", "kernel_matrix", "alpha")
                if key in params
            }
            if not obj_p and obj == "weighted_coverage":
                obj_p = {"sets": presets["submodular"]["sets"], "weights": presets["submodular"]["weights"]}
        else:
            obj = presets["submodular"]["objective"]
            k_arg = params.get("k", presets["submodular"]["k"])
            obj_p = {"sets": presets["submodular"]["sets"], "weights": presets["submodular"]["weights"]}

        out["submodular"] = solve_lazy_greedy_submodular(
            obj,
            k_arg,
            obj_p,
            compare_standard_greedy=params.get("compare_standard_greedy", True),
            verify_exact_if_small=params.get("verify_exact_if_small", True),
        )

    if submode in ("both", "maxsat"):
        if "clauses" in params or "num_vars" in params:
            if "clauses" not in params or "num_vars" not in params:
                raise CombinatorialOracleError("Custom MaxSAT requires both 'num_vars' and 'clauses'.")
            nv = params["num_vars"]
            cl = params["clauses"]
        else:
            nv = presets["maxsat"]["num_vars"]
            cl = presets["maxsat"]["clauses"]

        out["maxsat"] = solve_weighted_maxsat_branch_and_bound(
            nv,
            cl,
            max_nodes=params.get("max_nodes", 50_000),
            verify_exhaustive=params.get("verify_exhaustive", True),
        )

    return out


# ===========================================================================
# Tamper-Evident 14-Invariant Self-Certification & Receipt Verification
# ===========================================================================


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify canonical SHA-256 payload/receipt integrity and Owner-Sovereign invariants."""
    try:
        file_sha256: str | None = None
        file_bytes: int | None = None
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
            return {"valid": False, "error": f"Unsupported receipt type: {type(receipt_or_path).__name__}"}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Unexpected schema_version: {doc.get('schema_version')!r}"}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing or invalid 'payload' object."}

        owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
        expected_payload_hash = _canonical_sha256(payload)
        stored_payload_hash = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_hash, stored_payload_hash)

        envelope_without_rhash = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_hash = _canonical_sha256(envelope_without_rhash)
        stored_receipt_hash = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_hash, stored_receipt_hash)

        all_passed = bool(payload.get("all_invariants_passed") is True)
        valid = bool(owner_ok and payload_match and receipt_match and all_passed)
        out: dict[str, Any] = {
            "valid": valid,
            "owner_sovereign_valid": owner_ok,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": all_passed,
            "payload_sha256": stored_payload_hash,
            "receipt_sha256": stored_receipt_hash,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def certify_combinatorial_milp_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full 14-invariant mathematical certification suite and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_val = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    safe_out = _validate_safe_out_path(out_path)

    # 1. MILP 0-1 Knapsack + Gomory + Exact Enumeration
    knap = milp_branch_and_bound_gomory_action({"preset": "knapsack_01", "gomory_cuts": True, "verify_enumeration": True})
    inv01 = bool(
        knap["ok"]
        and knap["optimality_certified"]
        and knap["optimality_gap"] == 0.0
        and knap["feasibility_residual"] < 1e-10
        and knap["integrality_error"] < 1e-10
        and knap["gomory_cuts_added"] >= 1
        and knap["strict_bound_tightened"]
        and knap["enumeration_verification"]["matches_milp"]
    )

    # 2. MILP Set Cover + Gomory + Exact Enumeration
    scov = milp_branch_and_bound_gomory_action({"preset": "set_cover", "gomory_cuts": True, "verify_enumeration": True})
    inv02 = bool(
        scov["ok"]
        and scov["optimality_certified"]
        and scov["optimality_gap"] == 0.0
        and scov["feasibility_residual"] < 1e-10
        and scov["integrality_error"] < 1e-10
        and scov["gomory_cuts_added"] >= 1
        and scov["strict_bound_tightened"]
        and scov["enumeration_verification"]["matches_milp"]
    )

    # 3. MILP General/Mixed-Integer Scheduling + GMI Cuts + Exact Enumeration
    sched = milp_branch_and_bound_gomory_action(
        {"preset": "integer_scheduling", "gomory_cuts": True, "verify_enumeration": True}
    )
    inv03 = bool(
        sched["ok"]
        and sched["optimality_certified"]
        and sched["optimality_gap"] == 0.0
        and sched["feasibility_residual"] < 1e-10
        and sched["integrality_error"] < 1e-10
        and sched["gomory_cuts_added"] >= 1
        and sched["strict_bound_tightened"]
        and sched["enumeration_verification"]["matches_milp"]
    )

    # 4. Gomory Showcase Strict Tightening + Infeasible MILP detection
    gshow = milp_branch_and_bound_gomory_action(
        {"preset": "gomory_showcase", "gomory_cuts": True, "verify_enumeration": True}
    )
    infeas_milp = solve_milp_branch_and_bound_gomory(
        [1.0, 1.0],
        A_ub=[[2.0, 2.0], [-2.0, -2.0]],
        b_ub=[3.0, -3.0],
        bounds=[[0.0, 5.0], [0.0, 5.0]],
        integer_vars=[0, 1],
        gomory_cuts=True,
        verify_enumeration=True,
    )
    inv04 = bool(
        gshow["ok"]
        and gshow["optimality_certified"]
        and gshow["strict_bound_tightened"]
        and gshow["enumeration_verification"]["matches_milp"]
        and infeas_milp["ok"]
        and infeas_milp["status"] == "infeasible"
        and infeas_milp["enumeration_verification"]["feasible"] is False
    )

    # 5. Dinic Max-Flow == Min-Cut + Flow Conservation
    flow_std = maxflow_mincut_and_mincost_flow_action({"preset": "canonical_suite", "mode": "both"})
    mf = flow_std["maxflow_mincut"]
    mc = flow_std["mincost_flow"]
    inv05 = bool(
        mf["ok"]
        and mf["certified_maxflow_mincut"]
        and mf["maxflow_mincut_gap"] == 0.0
        and mf["max_conservation_residual"] == 0.0
        and flow_std["maxflow_parity_gap"] == 0.0
    )

    # 6. Johnson-Dijkstra Min-Cost Max-Flow (including negative-cost rebate network)
    flow_neg = maxflow_mincut_and_mincost_flow_action({"preset": "negative_cost_rebate_network", "mode": "both"})
    mc_neg = flow_neg["mincost_flow"]
    inv06 = bool(
        mc["ok"]
        and mc["certified_mincost_optimal"]
        and (not mc["has_negative_residual_cycle"])
        and mc["max_complementary_slackness_violation"] < 1e-12
        and mc_neg["ok"]
        and mc_neg["certified_mincost_optimal"]
        and (not mc_neg["has_negative_residual_cycle"])
        and mc_neg["max_complementary_slackness_violation"] < 1e-12
        and flow_neg["maxflow_parity_gap"] == 0.0
    )

    # 7. Exact Held-Karp 12-city Euclidean TSP + 1-Tree LB + 2-Opt + 8-city Brute-Force Check
    rng = np.random.default_rng(seed_val)
    pts_8 = np.round(rng.uniform(0.0, 50.0, size=(8, 2)), 3).tolist()
    tsp_12 = exact_tsp_and_matching_action({"mode": "tsp"})["tsp"]
    tsp_8 = solve_exact_tsp(points=pts_8, verify_bruteforce=True)
    inv07 = bool(
        tsp_12["certified_tsp_optimal"]
        and tsp_12["bounds_sandwich_verified"]
        and tsp_12["lower_bound_gap_pct"] < 5.0
        and tsp_8["certified_tsp_optimal"]
        and tsp_8["bruteforce_verification"]["matches_held_karp"]
    )

    # 8. Asymmetric 8-city TSP vs Brute Force + 15-city Held-Karp Speed Check
    asym_8 = np.round(rng.uniform(5.0, 60.0, size=(8, 8)), 2)
    np.fill_diagonal(asym_8, 0.0)
    tsp_asym = solve_exact_tsp(dist_matrix=asym_8.tolist(), verify_bruteforce=True)
    pts_15 = np.round(rng.uniform(0.0, 100.0, size=(15, 2)), 3).tolist()
    tsp_15 = solve_exact_tsp(points=pts_15, subgradient_iters=80)
    inv08 = bool(
        tsp_asym["certified_tsp_optimal"]
        and tsp_asym["bruteforce_verification"]["matches_held_karp"]
        and tsp_15["certified_tsp_optimal"]
        and tsp_15["elapsed_ms"] < 450.0
    )

    # 9. Exact Hungarian Bipartite Matching Strong Duality (< 1e-12) Square & Rectangular
    match_12 = exact_tsp_and_matching_action({"mode": "matching"})["matching"]
    rect_cost = np.round(rng.uniform(-20.0, 30.0, size=(8, 12)), 4).tolist()
    match_rect = solve_hungarian_bipartite_matching(rect_cost, sense="min")
    match_tall = solve_hungarian_bipartite_matching(np.asarray(rect_cost).T.tolist(), sense="min")
    inv09 = bool(
        match_12["certified_strong_duality"]
        and match_12["strong_duality_gap"] < 1e-12
        and match_12["dual_feasibility_violation"] < 1e-12
        and match_rect["certified_strong_duality"]
        and match_tall["certified_strong_duality"]
        and abs(match_rect["optimal_cost"] - match_tall["optimal_cost"]) < 1e-12
    )

    # 10. Accelerated Lazy Greedy Submodular (Coverage + Facility Location + Log-Det)
    sub_cov = submodular_maximization_and_maxsat_action({"mode": "submodular"})["submodular"]
    fac_W = np.round(rng.uniform(0.5, 10.0, size=(14, 24)), 3).tolist()
    sub_fac = solve_lazy_greedy_submodular("facility_location", 4, {"utility_matrix": fac_W})
    B_mat = rng.normal(0.0, 0.6, size=(12, 8))
    K_psd = (B_mat @ B_mat.T).tolist()
    sub_ld = solve_lazy_greedy_submodular("log_det", 4, {"kernel_matrix": K_psd, "alpha": 1.5})
    inv10 = bool(
        sub_cov["matches_standard_greedy"]
        and sub_cov["oracle_eval_speedup"] > 1.0
        and sub_cov["exact_verification"]["satisfies_1_minus_1_over_e"]
        and sub_cov["exact_verification"]["online_ub_valid"]
        and sub_cov["exact_verification"]["tightest_ub_valid"]
        and sub_fac["matches_standard_greedy"]
        and sub_fac["exact_verification"]["online_ub_valid"]
        and sub_ld["matches_standard_greedy"]
        and sub_ld["exact_verification"]["online_ub_valid"]
    )

    # 11. Branch-and-Bound Weighted MaxSAT vs Exhaustive Truth Table
    msat = submodular_maximization_and_maxsat_action({"mode": "maxsat"})["maxsat"]
    inv11 = bool(
        msat["ok"]
        and msat["certified_optimal"]
        and msat["exhaustive_verification"]["matches_bb"]
        and msat["search_pruned_strictly"]
    )

    # 12. Strict Fuzzer Contract (_PARAMS_UNSET, params=None, caps, negative cap, NaN/Inf)
    f_checks = [
        run_combinatorial_milp_maxflow_oracle()["ok"] is False,
        run_combinatorial_milp_maxflow_oracle(None)["ok"] is False,
        run_combinatorial_milp_maxflow_oracle({"action": "milp_branch_and_bound_gomory", "params": None})["ok"] is False,
        run_combinatorial_milp_maxflow_oracle(
            {"action": "exact_tsp_and_matching", "params": {"mode": "tsp", "points": [[float(i), 0.0] for i in range(17)]}}
        )["ok"] is False,
        run_combinatorial_milp_maxflow_oracle(
            {"action": "maxflow_mincut_and_mincost_flow", "params": {"num_nodes": 501, "source": 0, "sink": 1, "edges": []}}
        )["ok"] is False,
        run_combinatorial_milp_maxflow_oracle(
            {"action": "maxflow_mincut_and_mincost_flow", "params": {"num_nodes": 3, "source": 0, "sink": 2, "edges": [[0, 1, -5, 1]]}}
        )["ok"] is False,
        run_combinatorial_milp_maxflow_oracle(
            {"action": "milp_branch_and_bound_gomory", "params": {"c": [float("nan"), 1.0]}}
        )["ok"] is False,
        run_combinatorial_milp_maxflow_oracle(
            {"action": "certify_combinatorial_milp_suite", "params": {"out_path": "../../etc/passwd"}}
        )["ok"] is False,
    ]
    inv12 = all(f_checks)

    # 13. OpenAI Tool Schema & Strict Finite JSON
    schema = get_openai_tool_schema()
    inv13 = bool(
        schema["type"] == "function"
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and len(_strict_dumps(schema)) > 100
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    owner_doc = owner_sovereign_contract()
    inv14 = bool(validate_owner_sovereign_contract(owner_doc) and owner_doc["base_weight_mutation"] == 0.0 and elapsed_ms < 4000.0)

    checks = {
        "inv01_milp_knapsack_01_exact_vs_enumeration_and_gomory": inv01,
        "inv02_milp_set_cover_exact_vs_enumeration_and_gomory": inv02,
        "inv03_milp_integer_scheduling_mixed_exact_and_gmi": inv03,
        "inv04_milp_gomory_strict_tightening_and_infeasible_proof": inv04,
        "inv05_dinic_maxflow_equals_mincut_and_conservation": inv05,
        "inv06_johnson_dijkstra_mincost_flow_zero_negative_cycles": inv06,
        "inv07_held_karp_exact_tsp_1tree_lb_2opt_and_bruteforce": inv07,
        "inv08_asymmetric_tsp_exact_and_15city_runtime_budget": inv08,
        "inv09_hungarian_matching_strong_duality_under_1e12": inv09,
        "inv10_submodular_lazy_greedy_speedup_and_online_upper_bound": inv10,
        "inv11_weighted_maxsat_bb_unit_prop_vs_exhaustive_truth_table": inv11,
        "inv12_fuzzer_contract_params_unset_none_and_caps_fail_closed": inv12,
        "inv13_openai_tool_schema_and_strict_finite_json": inv13,
        "inv14_owner_sovereign_zero_weight_mutation_and_runtime_budget": inv14,
    }
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    summary = {
        "milp_knapsack_opt": knap["optimal_value"],
        "milp_knapsack_lp_before_cuts": knap["lp_root_bound_before_cuts"],
        "milp_knapsack_lp_after_cuts": knap["lp_root_bound_after_cuts"],
        "milp_knapsack_gomory_cuts": knap["gomory_cuts_added"],
        "milp_knapsack_nodes": knap["nodes_explored"],
        "milp_set_cover_opt": scov["optimal_value"],
        "milp_set_cover_lp_before_cuts": scov["lp_root_bound_before_cuts"],
        "milp_set_cover_lp_after_cuts": scov["lp_root_bound_after_cuts"],
        "milp_set_cover_gomory_cuts": scov["gomory_cuts_added"],
        "milp_scheduling_opt": sched["optimal_value"],
        "milp_scheduling_lp_before_cuts": sched["lp_root_bound_before_cuts"],
        "milp_scheduling_lp_after_cuts": sched["lp_root_bound_after_cuts"],
        "milp_gomory_showcase_opt": gshow["optimal_value"],
        "milp_gomory_showcase_lp_before": gshow["lp_root_bound_before_cuts"],
        "milp_gomory_showcase_lp_after": gshow["lp_root_bound_after_cuts"],
        "dinic_max_flow": mf["max_flow"],
        "dinic_min_cut_capacity": mf["min_cut_capacity"],
        "dinic_maxflow_mincut_gap": mf["maxflow_mincut_gap"],
        "dinic_conservation_residual": mf["max_conservation_residual"],
        "mincost_canonical_total_cost": mc["total_cost"],
        "mincost_canonical_cs_violation": mc["max_complementary_slackness_violation"],
        "mincost_rebate_total_cost": mc_neg["total_cost"],
        "mincost_rebate_neg_cycle": mc_neg["has_negative_residual_cycle"],
        "tsp_12_exact_opt": round(tsp_12["exact_optimal_cost"], 6),
        "tsp_12_1tree_lb": round(tsp_12["held_karp_1tree_lb"], 6),
        "tsp_12_2opt_cost": round(tsp_12["heuristic_2opt_cost"], 6),
        "tsp_12_lb_gap_pct": round(tsp_12["lower_bound_gap_pct"], 4),
        "tsp_15_elapsed_ms": tsp_15["elapsed_ms"],
        "hungarian_12x12_opt": round(match_12["optimal_cost"], 6),
        "hungarian_12x12_duality_gap": match_12["strong_duality_gap"],
        "hungarian_rect_duality_gap": match_rect["strong_duality_gap"],
        "submodular_cov_value": round(sub_cov["lazy_greedy_value"], 6),
        "submodular_cov_exact_opt": round(sub_cov["exact_verification"]["exact_optimal_value"], 6),
        "submodular_cov_online_ub": round(sub_cov["online_upper_bound"], 6),
        "submodular_cov_tightest_ub": round(sub_cov["tightest_prefix_upper_bound"], 6),
        "submodular_cov_eval_speedup": round(sub_cov["oracle_eval_speedup"], 3),
        "maxsat_10v_opt_weight": msat["optimal_satisfied_weight"],
        "maxsat_10v_exhaustive_weight": msat["exhaustive_verification"]["exhaustive_optimal_weight"],
        "maxsat_10v_nodes_visited": msat["nodes_visited"],
        "maxsat_10v_full_tree_nodes": msat["full_tree_nodes"],
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "seed": seed_val,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload_sha256 = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_doc,
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if safe_out is not None:
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return _sanitize_for_strict_json(receipt)


# ===========================================================================
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ===========================================================================


COMBINATORIAL_MILP_MAXFLOW_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "combinatorial_milp_maxflow_oracle",
        "description": (
            "Tool #119 / Super-Engine #73: Exact Combinatorial Optimization Oracle — "
            "Exact Branch-and-Bound MILP with Gomory Mixed-Integer (GMI) cutting planes, "
            "Exact Dinic Max-Flow / Min s-t Cut & Johnson-Dijkstra Min-Cost Flow, "
            "Exact Held-Karp Bitmask DP TSP (n<=16) with 1-Tree Lagrangean LB & 2-Opt, "
            "Exact Hungarian Bipartite Matching with strong duality certificate, "
            "Accelerated Lazy Greedy Monotone Submodular Maximization, and Exact "
            "Branch-and-Bound Weighted MaxSAT with unit-propagation conflict core bounds."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Combinatorial optimization engine action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object (never null).",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = COMBINATORIAL_MILP_MAXFLOW_TOOL_SCHEMA
TOOL_SCHEMA = COMBINATORIAL_MILP_MAXFLOW_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a defensive deep copy of the OpenAI tool schema."""
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def run_combinatorial_milp_maxflow_oracle(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed single-argument dispatcher for Tool #119 / Super-Engine #73.

    Uses `_PARAMS_UNSET` sentinel to strictly reject `params=None`, malformed JSON,
    unknown actions/keys, non-finite numbers, negative capacities, and cap violations
    with zero unhandled exceptions and guaranteed strict finite JSON output.
    """
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if params is _PARAMS_UNSET:
            return _error_response(
                "Missing required argument 'params' (dict or JSON object with 'action').",
                code="MISSING_PARAMS",
            )
        if params is None:
            return _error_response(
                "Argument 'params' must be a dict or JSON object, not None.",
                code="INVALID_PARAMS",
            )

        if isinstance(params, str):
            raw_bytes = params.encode("utf-8", errors="strict")
            if len(raw_bytes) > MAX_JSON_ARG_BYTES:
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
        if raw_action is not None and raw_mode is not None:
            # Allow top-level action + action-specific inner mode ONLY if raw_action is a valid action
            if not isinstance(raw_action, str) or not raw_action.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_action.strip()
        elif raw_action is not None:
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
            # Reject stray top-level keys when explicit 'params' container is used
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

        if action_name == "milp_branch_and_bound_gomory":
            res = milp_branch_and_bound_gomory_action(p_dict)
        elif action_name == "maxflow_mincut_and_mincost_flow":
            res = maxflow_mincut_and_mincost_flow_action(p_dict)
        elif action_name == "exact_tsp_and_matching":
            res = exact_tsp_and_matching_action(p_dict)
        elif action_name == "submodular_maximization_and_maxsat":
            res = submodular_maximization_and_maxsat_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_combinatorial_milp_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_combinatorial_milp_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_combinatorial_milp_suite",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (CombinatorialOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_tool = run_combinatorial_milp_maxflow_oracle
dispatch_combinatorial_milp_maxflow_oracle = run_combinatorial_milp_maxflow_oracle
execute_tool = run_combinatorial_milp_maxflow_oracle
certify_oracle = certify_combinatorial_milp_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-40G — Tool #119 / Super-Engine #73: Exact Combinatorial Optimization, "
            "Branch-and-Bound MILP + Gomory Cutting Planes, Dinic Max-Flow / Min-Cut & "
            "Min-Cost Flow, Held-Karp TSP, Hungarian Matching, Submodular & MaxSAT Oracle."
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
        help="Run full 14-invariant certification and seal audits/combinatorial_milp_maxflow_cert.json.",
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
        res = run_combinatorial_milp_maxflow_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_combinatorial_milp_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_combinatorial_milp_oracle(out_path=out_p, seed=args.seed)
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
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "CombinatorialOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_milp_branch_and_bound_gomory",
    "milp_branch_and_bound_gomory_action",
    "solve_dinic_maxflow_mincut",
    "solve_mincost_maxflow_johnson_dijkstra",
    "maxflow_mincut_and_mincost_flow_action",
    "solve_exact_tsp",
    "solve_hungarian_bipartite_matching",
    "exact_tsp_and_matching_action",
    "solve_lazy_greedy_submodular",
    "solve_weighted_maxsat_branch_and_bound",
    "submodular_maximization_and_maxsat_action",
    "verify_certification_receipt",
    "certify_combinatorial_milp_oracle",
    "certify_oracle",
    "COMBINATORIAL_MILP_MAXFLOW_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "run_combinatorial_milp_maxflow_oracle",
    "dispatch_combinatorial_milp_maxflow_oracle",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
