#!/usr/bin/env python3
"""Tool #33: Deterministic Game Theory, Nash Equilibrium, Mechanism Design,
VCG Auctions, Stable Matching & Social Choice Oracle.

100% deterministic, zero-fabrication game theory, auctions, cooperative games,
matching markets, and voting verification engine built purely on Python stdlib
+ NumPy (ZERO SciPy dependency, ZERO eval/exec/compile/__import__, strict
resource/iteration caps, guaranteed finite JSON-serializable responses).

Modes:
  1. `nash_and_minimax_games`:
     - Exact Pure-Strategy Nash Equilibria & ALL Mixed-Strategy Nash Equilibria
       for arbitrary 2-player finite bimatrix games (A, B) via exact support
       enumeration (up to 6x6, plus automatic IESDS reduction lifting for larger
       games when the surviving core is <= 6x6), verifying exact best-response
       indifference and zero unilateral deviation gain (< 1e-10) on EVERY
       returned equilibrium.
     - Exact Iterated Elimination of Strictly Dominated Strategies (IESDS)
       supporting BOTH pure-strategy and mixed-strategy strict dominance via
       exact Two-Phase Simplex LP with verified strict-margin witnesses.
     - Exact 2-Player Zero-Sum Minimax Value & Optimal Mixed Strategies via a
       pure-Python/NumPy exact Two-Phase Simplex LP solver (Dantzig pricing with
       Bland's anti-cycling fallback; zero SciPy!), independently solving both
       primal (Row) and dual (Col) LPs and verifying exact strong duality
       |v_col - v_row| < 1e-10.
     - Exact Social Welfare Optimum, Price of Anarchy (PoA), and Price of
       Stability (PoS) across all equilibria and across pure equilibria.

  2. `auctions_vcg_and_shapley`:
     - Exact VCG (Vickrey-Clarke-Groves) Multi-Slot Sponsored-Search Position
       Auctions and Exact Combinatorial XOR-Bundle Auctions: globally optimal
       winner determination, exact Clarke pivot payments, bidder utilities,
       revenue, individual rationality (u_i >= 0), no positive transfers
       (p_i >= 0), and empirical/exhaustive DSIC truthfulness verification
       proving zero unilateral gain from misreporting.
     - Exact Shapley Value cooperative TU game credit/cost allocation (exact
       subset enumeration up to n <= 12 players) verifying all 4 Shapley axioms
       (Efficiency, Symmetry, Dummy/Null Player, Additivity), checking whether
       the Shapley allocation lies inside the Core (both value games and cost-
       sharing games such as the Airport Game), and checking general Core
       non-emptiness via exact Two-Phase Simplex LP (up to n <= 8).

  3. `stable_matching_gale_shapley`:
     - Exact Gale-Shapley Deferred Acceptance supporting both proposer-optimal
       and receiver-optimal runs (and side-by-side uniqueness comparison),
       incomplete preference lists (unacceptable partners), and many-to-one
       Hospital-Resident capacities.
     - Independent O(|A|*|B|) Zero-Blocking-Pair Stability Verifier auditing
       matching symmetry, capacity bounds, individual rationality, and every
       non-matched pair for blocking deviations (also exposed directly via
       `op="verify_matching"`).

  4. `social_choice_voting`:
     - Complete ranked-choice voting verifier over arbitrary (weighted or
       individual) ballot profiles computing:
         * Plurality (First-Past-The-Post)
         * Borda Count
         * Instant-Runoff Voting (IRV / Hare) with full round-by-round trace
         * Exact Pairwise Majority Matrix, Condorcet Winner / Loser, and exact
           Smith Set (via Kosaraju SCC condensation) with explicit Condorcet
           paradox cycle witness detection
         * Schulze Beatpath Method (exact Floyd-Warshall strongest widest paths)
         * Exact Kemeny-Young optimal consensus ranking(s) via Held-Karp
           bitmask DP (up to m <= 8 candidates)
     - Explicitly flags Condorcet paradoxes, cross-rule winner divergences, and
       constructively detects verified Arrow Independence of Irrelevant
       Alternatives (IIA) violations by single-loser elimination.
"""
from __future__ import annotations

import itertools
import json
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource, Numerical & Safety Caps
# ---------------------------------------------------------------------------
_MAX_BIMATRIX_DIM = 50
_MAX_SUPPORT_ENUM_DIM = 6
_MAX_SIMPLEX_ITERS = 15_000
_MAX_SIMPLEX_VARS = 512
_MAX_SIMPLEX_ROWS = 512
_MAX_SPONSORED_BIDDERS = 500
_MAX_SPONSORED_SLOTS = 500
_MAX_COMB_ITEMS = 16
_MAX_COMB_BIDDERS = 16
_MAX_COMB_BIDS = 256
_MAX_WDP_NODES = 500_000
_MAX_SHAPLEY_PLAYERS = 12
_MAX_CORE_LP_PLAYERS = 8
_MAX_MATCHING_AGENTS = 500
_MAX_VOTING_CANDIDATES = 50
_MAX_KEMENY_CANDIDATES = 8
_MAX_VOTING_BALLOTS = 100_000
_MAX_KEMENY_TIED_RANKINGS = 20

_NE_TOL = 1e-10
_DUALITY_TOL = 1e-10
_LP_TOL = 1e-10
_DOM_TOL = 1e-9


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
GAME_THEORY_MECHANISM_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "game_theory_mechanism_oracle",
        "description": (
            "100% deterministic Game Theory, Nash Equilibrium, Mechanism Design, VCG Auctions, "
            "Cooperative Shapley Value, Stable Matching & Social Choice Voting Verifier "
            "(pure Python stdlib + NumPy; zero SciPy, zero eval/exec). Modes: "
            "`nash_and_minimax_games` (ops: `full_analysis`, `nash`, `iesds`, `minimax`, "
            "`social_welfare` — exact pure & all mixed Nash equilibria via support enumeration "
            "up to 6x6 with <1e-10 best-response indifference & zero-deviation verification, "
            "exact pure+mixed IESDS, pure-NumPy Two-Phase Simplex LP zero-sum minimax solver "
            "with <1e-10 strong duality verification, and Social Welfare / Price of Anarchy / "
            "Price of Stability), "
            "`auctions_vcg_and_shapley` (ops: `vcg_sponsored_search`, `vcg_combinatorial`, "
            "`shapley_value` — exact multi-slot & combinatorial VCG allocation, Clarke pivot "
            "payments, individual rationality & empirical/exhaustive DSIC truthfulness check; "
            "exact Shapley value up to n<=12 verifying all 4 axioms Efficiency/Symmetry/Dummy/"
            "Additivity plus exact Core membership & Core non-emptiness check for value & cost games), "
            "`stable_matching_gale_shapley` (ops: `gale_shapley`, `verify_matching` — exact "
            "Gale-Shapley Deferred Acceptance with proposer-optimal & receiver-optimal runs, "
            "incomplete preference lists, many-to-one Hospital-Resident capacities, and an "
            "independent O(n^2) zero-blocking-pair stability verifier), "
            "`social_choice_voting` (ops: `full_analysis` — Plurality, Borda Count, IRV, "
            "pairwise Condorcet Winner / Smith Set / Condorcet cycle detection, Schulze Beatpath "
            "Floyd-Warshall strongest paths, exact Kemeny-Young optimal consensus ranking up to "
            "m<=8 via Held-Karp DP, and explicit Condorcet paradox & Arrow/IIA divergence auditing)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "nash_and_minimax_games",
                        "auctions_vcg_and_shapley",
                        "stable_matching_gale_shapley",
                        "social_choice_voting",
                    ],
                    "description": (
                        "Game theory, mechanism design/auctions/Shapley, stable matching, "
                        "or social choice voting mode."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Shared Validation, Parsing & JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return x


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be an integer")
        return int(s, 10)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isfinite(f) and f.is_integer():
            return int(f)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _clean_zero(val: float, tol: float = 1e-15) -> float:
    return 0.0 if abs(val) < tol else float(val)


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy types/arrays to strict JSON-clean finite primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in JSON serialization: {f!r}")
        return 0.0 if f == 0.0 else f
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


def _parse_matrix_2d(raw: Any, name: str, max_dim: int = _MAX_BIMATRIX_DIM) -> np.ndarray:
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a 2D numeric matrix")
    if isinstance(raw, np.ndarray):
        raw_list = raw.tolist()
    else:
        raw_list = list(raw)
    m = len(raw_list)
    if m < 1 or m > max_dim:
        raise ValueError(f"Matrix '{name}' row count {m} out of allowed range [1, {max_dim}]")
    if not isinstance(raw_list[0], (list, tuple)):
        raise ValueError(f"Matrix '{name}' must be a 2D list of rows")
    n = len(raw_list[0])
    if n < 1 or n > max_dim:
        raise ValueError(f"Matrix '{name}' column count {n} out of allowed range [1, {max_dim}]")
    mat = np.empty((m, n), dtype=np.float64)
    for i in range(m):
        row = raw_list[i]
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"Matrix '{name}' row {i} must have length {n}")
        for j in range(n):
            mat[i, j] = _as_finite_float(row[j], f"{name}[{i}][{j}]")
    return mat


# ===========================================================================
# Pure-Python / NumPy Exact Two-Phase Simplex LP Solver (ZERO SciPy!)
# ===========================================================================
def _simplex_pivot(tab: np.ndarray, leave_row: int, enter_col: int) -> None:
    """In-place Gauss-Jordan pivot on tableau row `leave_row`, column `enter_col`."""
    piv = tab[leave_row, enter_col]
    tab[leave_row, :] /= piv
    tab[leave_row, enter_col] = 1.0
    n_rows = tab.shape[0]
    factors = tab[:, enter_col].copy()
    factors[leave_row] = 0.0
    nz = np.abs(factors) > 0.0
    if np.any(nz):
        tab[nz, :] -= np.outer(factors[nz], tab[leave_row, :])
        tab[nz, enter_col] = 0.0


def _simplex_run_phase(
    tab: np.ndarray,
    basic_vars: list[int],
    n_vars: int,
    max_iters: int = _MAX_SIMPLEX_ITERS,
    tol: float = 1e-10,
) -> tuple[str, int]:
    """Run Simplex iterations minimizing the objective in `tab[-1, :]`.

    Uses Dantzig's most-negative reduced cost rule with automatic switch to
    Bland's anti-cycling rule upon consecutive degenerate pivots.
    Returns `(status, iterations)` where status in {"optimal", "unbounded", "max_iter"}.
    """
    m = len(basic_vars)
    use_bland = False
    degenerate_streak = 0

    for it in range(1, max_iters + 1):
        rc = tab[-1, :n_vars]
        neg_cols = np.where(rc < -tol)[0]
        if neg_cols.size == 0:
            return "optimal", it - 1

        if use_bland:
            enter = int(neg_cols[0])
        else:
            enter = int(neg_cols[int(np.argmin(rc[neg_cols]))])

        col = tab[:m, enter]
        pos_rows = np.where(col > tol)[0]
        if pos_rows.size == 0:
            return "unbounded", it

        rhs = np.maximum(tab[pos_rows, -1], 0.0)
        ratios = rhs / col[pos_rows]
        min_ratio = float(np.min(ratios))

        # Ratio test with exact Bland tie-breaking among tied minimum ratios
        tied_mask = ratios <= min_ratio + 1e-12 * max(1.0, min_ratio)
        tied_rows = pos_rows[tied_mask]
        if tied_rows.size == 1:
            leave = int(tied_rows[0])
        else:
            # Prefer smallest basic variable index (Bland's rule)
            leave = int(min(tied_rows, key=lambda r: basic_vars[int(r)]))

        if min_ratio <= 1e-12:
            degenerate_streak += 1
            if degenerate_streak >= 2:
                use_bland = True
        else:
            degenerate_streak = 0

        _simplex_pivot(tab, leave, enter)
        basic_vars[leave] = enter

    return "max_iter", max_iters


def _solve_lp_two_phase(
    c: np.ndarray,
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    A_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    max_iters: int = _MAX_SIMPLEX_ITERS,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Exact pure-NumPy Two-Phase Simplex LP solver (ZERO SciPy).

    Solves:
        minimize    c^T x
        subject to  A_ub x <= b_ub
                    A_eq x == b_eq
                    x >= 0

    Returns dict with keys:
        status: "optimal" | "infeasible" | "unbounded" | "max_iter"
        x: np.ndarray (if optimal)
        objective: float (if optimal)
        iterations: int
        max_constraint_violation: float (if optimal)
    """
    c_vec = np.asarray(c, dtype=np.float64).ravel()
    n_orig = c_vec.size
    if n_orig < 1:
        raise ValueError("LP requires at least 1 decision variable")

    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []
    # Track slack column info per row: +1 means immediate slack basis, -1 means surplus, 0 means equality
    row_slack_sign: list[int] = []

    if A_ub is not None and b_ub is not None:
        A_u = np.asarray(A_ub, dtype=np.float64)
        b_u = np.asarray(b_ub, dtype=np.float64).ravel()
        if A_u.size > 0:
            if A_u.ndim != 2 or A_u.shape[1] != n_orig or A_u.shape[0] != b_u.size:
                raise ValueError("Incompatible dimensions in A_ub / b_ub")
            for i in range(A_u.shape[0]):
                if b_u[i] >= 0.0:
                    rows_A.append(A_u[i].copy())
                    rows_b.append(float(b_u[i]))
                    row_slack_sign.append(1)
                else:
                    rows_A.append(-A_u[i].copy())
                    rows_b.append(float(-b_u[i]))
                    row_slack_sign.append(-1)

    if A_eq is not None and b_eq is not None:
        A_e = np.asarray(A_eq, dtype=np.float64)
        b_e = np.asarray(b_eq, dtype=np.float64).ravel()
        if A_e.size > 0:
            if A_e.ndim != 2 or A_e.shape[1] != n_orig or A_e.shape[0] != b_e.size:
                raise ValueError("Incompatible dimensions in A_eq / b_eq")
            for i in range(A_e.shape[0]):
                if b_e[i] >= 0.0:
                    rows_A.append(A_e[i].copy())
                    rows_b.append(float(b_e[i]))
                else:
                    rows_A.append(-A_e[i].copy())
                    rows_b.append(float(-b_e[i]))
                row_slack_sign.append(0)

    m = len(rows_A)
    if m == 0:
        if np.any(c_vec < -tol):
            return {"status": "unbounded", "iterations": 0}
        x0 = np.zeros(n_orig, dtype=np.float64)
        return {
            "status": "optimal",
            "x": x0,
            "objective": 0.0,
            "iterations": 0,
            "max_constraint_violation": 0.0,
        }

    n_slacks = sum(1 for s in row_slack_sign if s != 0)
    n_struct = n_orig + n_slacks
    art_rows = [i for i, s in enumerate(row_slack_sign) if s != 1]
    n_art = len(art_rows)
    n_total = n_struct + n_art

    if m > _MAX_SIMPLEX_ROWS or n_total > _MAX_SIMPLEX_VARS:
        raise ValueError(f"LP size ({m} rows, {n_total} vars) exceeds safety cap")

    # Build Phase-I (or direct Phase-II if n_art == 0) tableau: (m + 1) x (n_total + 1)
    tab = np.zeros((m + 1, n_total + 1), dtype=np.float64)
    basic_vars: list[int] = [-1] * m
    slack_col = n_orig
    art_col = n_struct

    for i in range(m):
        tab[i, :n_orig] = rows_A[i]
        tab[i, -1] = rows_b[i]
        sign = row_slack_sign[i]
        if sign == 1:
            tab[i, slack_col] = 1.0
            basic_vars[i] = slack_col
            slack_col += 1
        elif sign == -1:
            tab[i, slack_col] = -1.0
            slack_col += 1
            tab[i, art_col] = 1.0
            basic_vars[i] = art_col
            art_col += 1
        else:
            tab[i, art_col] = 1.0
            basic_vars[i] = art_col
            art_col += 1

    total_iters = 0

    # --- Phase I: minimize sum of artificial variables ---
    if n_art > 0:
        tab[-1, n_struct:n_total] = 1.0
        for i in art_rows:
            tab[-1, :] -= tab[i, :]
        status1, it1 = _simplex_run_phase(tab, basic_vars, n_total, max_iters=max_iters, tol=tol)
        total_iters += it1
        if status1 != "optimal":
            return {"status": status1, "iterations": total_iters}

        # Phase-I objective is -tab[-1, -1] (since we subtracted basic rows from c^T x - z = 0 -> RHS holds -z)
        phase1_obj = -float(tab[-1, -1])
        if phase1_obj > 1e-7:
            return {"status": "infeasible", "phase1_residual": phase1_obj, "iterations": total_iters}

        # Drive out any zero-valued artificial variables remaining in basis
        rows_to_drop: set[int] = set()
        for r in range(m):
            if basic_vars[r] >= n_struct:
                row_struct = np.abs(tab[r, :n_struct])
                best_j = int(np.argmax(row_struct))
                if row_struct[best_j] > 1e-9:
                    _simplex_pivot(tab, r, best_j)
                    basic_vars[r] = best_j
                else:
                    rows_to_drop.add(r)

        if rows_to_drop:
            keep_rows = [r for r in range(m) if r not in rows_to_drop]
            if keep_rows:
                tab = np.vstack([tab[keep_rows, :], tab[-1:, :]])
                basic_vars = [basic_vars[r] for r in keep_rows]
            else:
                tab = tab[-1:, :]
                basic_vars = []
            m = len(basic_vars)

        # Strip artificial columns cleanly
        tab = np.hstack([tab[:, :n_struct], tab[:, -1:]])

    # --- Phase II: install true objective and price out basic variables ---
    c_full = np.zeros(n_struct, dtype=np.float64)
    c_full[:n_orig] = c_vec
    tab[-1, :n_struct] = c_full
    tab[-1, -1] = 0.0
    for r in range(m):
        cb = c_full[basic_vars[r]]
        if abs(cb) > 0.0:
            tab[-1, :] -= cb * tab[r, :]

    rem_iters = max(1, max_iters - total_iters)
    status2, it2 = _simplex_run_phase(tab, basic_vars, n_struct, max_iters=rem_iters, tol=tol)
    total_iters += it2
    if status2 != "optimal":
        return {"status": status2, "iterations": total_iters}

    x_full = np.zeros(n_struct, dtype=np.float64)
    for r in range(m):
        bv = basic_vars[r]
        if bv < n_struct:
            x_full[bv] = tab[r, -1]

    x = x_full[:n_orig].copy()
    # Clamp numerical noise strictly inside [-1e-9, 0) to 0.0
    if np.any(x < -1e-7):
        return {"status": "infeasible", "iterations": total_iters}
    x = np.where(x < 0.0, 0.0, x)

    # Independent constraint residual verification
    max_viol = 0.0
    if A_ub is not None and b_ub is not None:
        A_u = np.asarray(A_ub, dtype=np.float64)
        b_u = np.asarray(b_ub, dtype=np.float64).ravel()
        if A_u.size > 0:
            viol_u = float(np.max(A_u @ x - b_u))
            max_viol = max(max_viol, viol_u)
    if A_eq is not None and b_eq is not None:
        A_e = np.asarray(A_eq, dtype=np.float64)
        b_e = np.asarray(b_eq, dtype=np.float64).ravel()
        if A_e.size > 0:
            viol_e = float(np.max(np.abs(A_e @ x - b_e)))
            max_viol = max(max_viol, viol_e)

    if max_viol > 1e-6:
        return {
            "status": "infeasible",
            "iterations": total_iters,
            "max_constraint_violation": max_viol,
        }

    obj = float(c_vec @ x)
    return {
        "status": "optimal",
        "x": x,
        "objective": obj,
        "iterations": total_iters,
        "max_constraint_violation": max(0.0, max_viol),
    }


# ===========================================================================
# MODE 1: Nash Equilibrium, IESDS, Zero-Sum Minimax LP, Social Welfare / PoA
# ===========================================================================
def _parse_bimatrix_inputs(params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str], list[str], bool]:
    """Parse (A, B) payoff matrices and strategy labels from flexible keys."""
    if "bimatrix" in params or "payoffs" in params:
        raw_bm = params.get("bimatrix", params.get("payoffs"))
        if not isinstance(raw_bm, (list, tuple)) or len(raw_bm) < 1:
            raise ValueError("'bimatrix'/'payoffs' must be a non-empty 2D grid of [row_payoff, col_payoff] pairs")
        m = len(raw_bm)
        if m > _MAX_BIMATRIX_DIM:
            raise ValueError(f"Row count {m} exceeds cap {_MAX_BIMATRIX_DIM}")
        n = len(raw_bm[0])
        if n < 1 or n > _MAX_BIMATRIX_DIM:
            raise ValueError(f"Column count {n} out of allowed range [1, {_MAX_BIMATRIX_DIM}]")
        A = np.empty((m, n), dtype=np.float64)
        B = np.empty((m, n), dtype=np.float64)
        for i in range(m):
            if len(raw_bm[i]) != n:
                raise ValueError(f"Row {i} of bimatrix must have length {n}")
            for j in range(n):
                cell = raw_bm[i][j]
                if not isinstance(cell, (list, tuple)) or len(cell) != 2:
                    raise ValueError(f"Cell [{i}][{j}] must be a 2-element [row_payoff, col_payoff] pair")
                A[i, j] = _as_finite_float(cell[0], f"bimatrix[{i}][{j}][0]")
                B[i, j] = _as_finite_float(cell[1], f"bimatrix[{i}][{j}][1]")
        explicit_zero_sum = bool(params.get("zero_sum", False))
    else:
        raw_A = params.get("payoff_row", params.get("A", params.get("row_payoffs", params.get("payoff_matrix"))))
        if raw_A is None:
            raise ValueError(
                "Missing payoff matrix: provide 'payoff_row'/'A' (and optional 'payoff_col'/'B') "
                "or 'bimatrix'/'payoffs' or 'payoff_matrix'"
            )
        A = _parse_matrix_2d(raw_A, "payoff_row")
        raw_B = params.get("payoff_col", params.get("B", params.get("col_payoffs")))
        explicit_zero_sum = bool(params.get("zero_sum", False))
        if raw_B is None:
            B = -A.copy()
            explicit_zero_sum = True
        else:
            B = _parse_matrix_2d(raw_B, "payoff_col")
            if A.shape != B.shape:
                raise ValueError(f"Payoff matrices shape mismatch: A={A.shape} vs B={B.shape}")

    m, n = A.shape
    raw_rl = params.get("row_strategies", params.get("row_labels"))
    raw_cl = params.get("col_strategies", params.get("col_labels"))
    if raw_rl is not None:
        if not isinstance(raw_rl, (list, tuple)) or len(raw_rl) != m:
            raise ValueError(f"'row_strategies' must be a list of length {m}")
        row_labels = [str(s) for s in raw_rl]
    else:
        row_labels = [f"R{i}" for i in range(m)]

    if raw_cl is not None:
        if not isinstance(raw_cl, (list, tuple)) or len(raw_cl) != n:
            raise ValueError(f"'col_strategies' must be a list of length {n}")
        col_labels = [str(s) for s in raw_cl]
    else:
        col_labels = [f"C{j}" for j in range(n)]

    is_zero_sum = explicit_zero_sum or bool(np.allclose(A + B, 0.0, atol=1e-12))
    if explicit_zero_sum and not np.allclose(A + B, 0.0, atol=1e-10):
        raise ValueError("zero_sum=True was requested, but A + B is not zero")
    return A, B, row_labels, col_labels, is_zero_sum


def _verify_nash_equilibrium(
    A: np.ndarray,
    B: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    tol: float = _NE_TOL,
) -> dict[str, Any] | None:
    """Independent exact verifier for a candidate 2-player Nash equilibrium (p, q).

    Checks simplex validity, best-response indifference on support, and zero
    unilateral deviation gain (< tol). Returns verified dict or None if invalid.
    """
    m, n = A.shape
    p_arr = np.asarray(p, dtype=np.float64).ravel()
    q_arr = np.asarray(q, dtype=np.float64).ravel()
    if p_arr.size != m or q_arr.size != n:
        return None
    if np.any(p_arr < -1e-11) or np.any(q_arr < -1e-11):
        return None
    p_clean = np.where(np.abs(p_arr) < 1e-12, 0.0, p_arr)
    q_clean = np.where(np.abs(q_arr) < 1e-12, 0.0, q_arr)
    sum_p = float(np.sum(p_clean))
    sum_q = float(np.sum(q_clean))
    if abs(sum_p - 1.0) > 1e-9 or abs(sum_q - 1.0) > 1e-9:
        return None
    p_clean = p_clean / sum_p
    q_clean = q_clean / sum_q

    row_action_payoffs = A @ q_clean
    col_action_payoffs = B.T @ p_clean
    row_payoff = float(p_clean @ row_action_payoffs)
    col_payoff = float(q_clean @ col_action_payoffs)

    row_br = float(np.max(row_action_payoffs))
    col_br = float(np.max(col_action_payoffs))
    row_dev_gain = max(0.0, row_br - row_payoff)
    col_dev_gain = max(0.0, col_br - col_payoff)
    max_dev_gain = max(row_dev_gain, col_dev_gain)

    row_supp = [int(i) for i in range(m) if p_clean[i] > 1e-10]
    col_supp = [int(j) for j in range(n) if q_clean[j] > 1e-10]
    if not row_supp or not col_supp:
        return None

    row_indiff_err = max(abs(float(row_action_payoffs[i]) - row_payoff) for i in row_supp)
    col_indiff_err = max(abs(float(col_action_payoffs[j]) - col_payoff) for j in col_supp)

    if max_dev_gain >= tol or row_indiff_err >= tol or col_indiff_err >= tol:
        return None

    is_pure = (len(row_supp) == 1 and len(col_supp) == 1)
    is_strict = False
    if is_pure:
        ri, cj = row_supp[0], col_supp[0]
        row_strict = all(row_action_payoffs[r] < row_payoff - tol for r in range(m) if r != ri)
        col_strict = all(col_action_payoffs[c] < col_payoff - tol for c in range(n) if c != cj)
        is_strict = bool(row_strict and col_strict)

    eq_rec: dict[str, Any] = {
        "type": "pure" if is_pure else "mixed",
        "is_pure": is_pure,
        "is_strict": is_strict,
        "row_strategy": [_clean_zero(v) for v in p_clean.tolist()],
        "col_strategy": [_clean_zero(v) for v in q_clean.tolist()],
        "row_support": row_supp,
        "col_support": col_supp,
        "row_support_labels": [row_labels[i] for i in row_supp],
        "col_support_labels": [col_labels[j] for j in col_supp],
        "row_payoff": _clean_zero(row_payoff),
        "col_payoff": _clean_zero(col_payoff),
        "social_welfare": _clean_zero(row_payoff + col_payoff),
        "row_deviation_gain": _clean_zero(row_dev_gain),
        "col_deviation_gain": _clean_zero(col_dev_gain),
        "max_deviation_gain": _clean_zero(max_dev_gain),
        "row_indifference_error": _clean_zero(row_indiff_err),
        "col_indifference_error": _clean_zero(col_indiff_err),
        "verified_nash": True,
    }
    if is_pure:
        eq_rec["pure_profile"] = [row_supp[0], col_supp[0]]
        eq_rec["pure_profile_labels"] = [row_labels[row_supp[0]], col_labels[col_supp[0]]]
    return eq_rec


def _find_pure_nash_equilibria(
    A: np.ndarray,
    B: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
) -> list[dict[str, Any]]:
    m, n = A.shape
    col_max_A = np.max(A, axis=0)
    row_max_B = np.max(B, axis=1)
    pure_eqs: list[dict[str, Any]] = []
    for i in range(m):
        for j in range(n):
            if A[i, j] >= col_max_A[j] - _NE_TOL and B[i, j] >= row_max_B[i] - _NE_TOL:
                p = np.zeros(m, dtype=np.float64)
                q = np.zeros(n, dtype=np.float64)
                p[i] = 1.0
                q[j] = 1.0
                verified = _verify_nash_equilibrium(A, B, p, q, row_labels, col_labels)
                if verified is not None:
                    pure_eqs.append(verified)
    return pure_eqs


def _lp_find_strict_support_strategy(
    M: np.ndarray,
    my_supp: tuple[int, ...],
    opp_supp: tuple[int, ...],
    m_full: int,
    n_full: int,
) -> np.ndarray | None:
    """Find a strategy q supported strictly on `opp_supp` such that `my_supp` <= BR(q) for payoff matrix M.

    Variables: [q_j for j in opp_supp (k vars), u_pos, u_neg, t] >= 0 (k + 3 vars).
    Maximize t (i.e. minimize -t) subject to:
      sum_j M[i, j] q_j - u_pos + u_neg == 0    for i in my_supp
      sum_j M[i, j] q_j - u_pos + u_neg <= 0    for i not in my_supp
      sum_j q_j == 1
      -q_j + t <= 0                              for j in opp_supp
    Returns full-length strategy q (length n_full) if strictly positive t > 1e-10, else None.
    """
    k = len(opp_supp)
    # Shift M strictly positive so equilibrium payoff u' >= 1.0 > 0 (single non-negative var u)
    M_pos = M - float(np.min(M)) + 1.0
    n_vars = k + 2  # q_0..q_{k-1}, u, t
    idx_u = k
    idx_t = k + 1

    c = np.zeros(n_vars, dtype=np.float64)
    c[idx_t] = -1.0  # maximize t

    my_set = set(my_supp)
    eq_rows: list[np.ndarray] = []
    eq_rhs: list[float] = []
    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []

    # sum q_j == 1
    r_sum = np.zeros(n_vars, dtype=np.float64)
    r_sum[:k] = 1.0
    eq_rows.append(r_sum)
    eq_rhs.append(1.0)

    for i in range(m_full):
        row = np.zeros(n_vars, dtype=np.float64)
        for pos, j in enumerate(opp_supp):
            row[pos] = M_pos[i, j]
        row[idx_u] = -1.0
        if i in my_set:
            eq_rows.append(row)
            eq_rhs.append(0.0)
        else:
            ub_rows.append(row)
            ub_rhs.append(0.0)

    for pos in range(k):
        row = np.zeros(n_vars, dtype=np.float64)
        row[pos] = -1.0
        row[idx_t] = 1.0
        ub_rows.append(row)
        ub_rhs.append(0.0)

    res = _solve_lp_two_phase(
        c=c,
        A_ub=np.array(ub_rows, dtype=np.float64) if ub_rows else None,
        b_ub=np.array(ub_rhs, dtype=np.float64) if ub_rhs else None,
        A_eq=np.array(eq_rows, dtype=np.float64),
        b_eq=np.array(eq_rhs, dtype=np.float64),
    )
    if res.get("status") != "optimal":
        return None
    x = res["x"]
    t_val = float(x[idx_t])
    if t_val <= 1e-10:
        return None
    q_full = np.zeros(n_full, dtype=np.float64)
    for pos, j in enumerate(opp_supp):
        q_full[j] = float(x[pos])
    s = float(np.sum(q_full))
    if s <= 0.0:
        return None
    return q_full / s


def _solve_square_indifference(sub_M: np.ndarray) -> tuple[str, np.ndarray | None]:
    """Solve [sub_M, -1; 1^T, 0] [x; u] = [0; 1].

    Returns:
        ("unique", x) if uniquely solvable with strictly positive x > 1e-10
        ("invalid", None) if uniquely solvable but x has non-positive entry
        ("singular", None) if coefficient matrix is rank-deficient (degenerate game)
    """
    k = sub_M.shape[0]
    K = np.zeros((k + 1, k + 1), dtype=np.float64)
    K[:k, :k] = sub_M
    K[:k, k] = -1.0
    K[k, :k] = 1.0
    rhs = np.zeros(k + 1, dtype=np.float64)
    rhs[k] = 1.0

    # Check conditioning via SVD so near-singular degenerate matrices are never mishandled
    svals = np.linalg.svd(K, compute_uv=False)
    scale = float(svals[0]) if svals.size > 0 else 0.0
    if scale < 1e-14 or float(svals[-1]) < 1e-11 * max(1.0, scale):
        return "singular", None

    sol = np.linalg.solve(K, rhs)
    x = sol[:k]
    if np.any(x <= 1e-10):
        return "invalid", None
    s = float(np.sum(x))
    if abs(s - 1.0) > 1e-8:
        return "invalid", None
    return "unique", x / s


def _enumerate_bimatrix_nash_equilibria(
    A: np.ndarray,
    B: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
) -> tuple[list[dict[str, Any]], bool]:
    """Exact support enumeration for ALL Nash equilibria of (A, B) up to 6x6.

    Handles both non-degenerate square supports AND singular/degenerate supports.
    Returns `(equilibria, degenerate_component_detected)`.
    """
    m, n = A.shape
    if m > _MAX_SUPPORT_ENUM_DIM or n > _MAX_SUPPORT_ENUM_DIM:
        raise ValueError(
            f"Support enumeration cap is {_MAX_SUPPORT_ENUM_DIM}x{_MAX_SUPPORT_ENUM_DIM}, got {m}x{n}"
        )

    found: list[dict[str, Any]] = []
    degenerate_detected = False

    def _add_if_unique(eq: dict[str, Any] | None) -> None:
        if eq is None:
            return
        p_new = np.array(eq["row_strategy"], dtype=np.float64)
        q_new = np.array(eq["col_strategy"], dtype=np.float64)
        for ex in found:
            p_old = np.array(ex["row_strategy"], dtype=np.float64)
            q_old = np.array(ex["col_strategy"], dtype=np.float64)
            if np.max(np.abs(p_new - p_old)) < 1e-7 and np.max(np.abs(q_new - q_old)) < 1e-7:
                return
        found.append(eq)

    # Phase 1: All equal-size support pairs |I| = |J| = k (exact for every non-degenerate NE)
    for k in range(1, min(m, n) + 1):
        for I in itertools.combinations(range(m), k):
            for J in itertools.combinations(range(n), k):
                if k == 1:
                    p = np.zeros(m, dtype=np.float64)
                    q = np.zeros(n, dtype=np.float64)
                    p[I[0]] = 1.0
                    q[J[0]] = 1.0
                    _add_if_unique(_verify_nash_equilibrium(A, B, p, q, row_labels, col_labels))
                    continue

                A_sub = A[np.ix_(I, J)]
                B_sub_T = B[np.ix_(I, J)].T

                st_q, q_sub = _solve_square_indifference(A_sub)
                if st_q == "invalid":
                    continue
                st_p, p_sub = _solve_square_indifference(B_sub_T)
                if st_p == "invalid":
                    continue

                if st_q == "unique" and st_p == "unique":
                    p_full = np.zeros(m, dtype=np.float64)
                    q_full = np.zeros(n, dtype=np.float64)
                    for idx_pos, r_idx in enumerate(I):
                        p_full[r_idx] = p_sub[idx_pos]
                    for idx_pos, c_idx in enumerate(J):
                        q_full[c_idx] = q_sub[idx_pos]
                    _add_if_unique(_verify_nash_equilibrium(A, B, p_full, q_full, row_labels, col_labels))
                else:
                    # Singular indifference system -> degenerate game; probe strictly-supported face via LP
                    if st_q == "unique":
                        q_full = np.zeros(n, dtype=np.float64)
                        for idx_pos, c_idx in enumerate(J):
                            q_full[c_idx] = q_sub[idx_pos]
                    else:
                        q_full = _lp_find_strict_support_strategy(A, I, J, m, n)
                    if q_full is None:
                        continue

                    if st_p == "unique":
                        p_full = np.zeros(m, dtype=np.float64)
                        for idx_pos, r_idx in enumerate(I):
                            p_full[r_idx] = p_sub[idx_pos]
                    else:
                        p_full = _lp_find_strict_support_strategy(B.T, J, I, n, m)
                    if p_full is None:
                        continue

                    eq = _verify_nash_equilibrium(A, B, p_full, q_full, row_labels, col_labels)
                    if eq is not None:
                        eq["degenerate_component"] = True
                        degenerate_detected = True
                        _add_if_unique(eq)

    # Phase 2: If no equilibrium was found yet (can only happen in a degenerate game with
    # strictly unequal supports), probe unequal support pairs via exact LP feasibility
    if not found:
        for k1 in range(1, m + 1):
            for k2 in range(1, n + 1):
                if k1 == k2:
                    continue
                for I in itertools.combinations(range(m), k1):
                    for J in itertools.combinations(range(n), k2):
                        q_full = _lp_find_strict_support_strategy(A, I, J, m, n)
                        if q_full is None:
                            continue
                        p_full = _lp_find_strict_support_strategy(B.T, J, I, n, m)
                        if p_full is None:
                            continue
                        eq = _verify_nash_equilibrium(A, B, p_full, q_full, row_labels, col_labels)
                        if eq is not None:
                            eq["degenerate_component"] = True
                            degenerate_detected = True
                            _add_if_unique(eq)

    # Deterministic canonical sort: pure first, then increasing support size, then lexicographic
    found.sort(
        key=lambda e: (
            0 if e["is_pure"] else 1,
            len(e["row_support"]) + len(e["col_support"]),
            tuple(e["row_support"]),
            tuple(e["col_support"]),
            tuple(round(v, 8) for v in e["row_strategy"]),
            tuple(round(v, 8) for v in e["col_strategy"]),
        )
    )
    return found, degenerate_detected


def _check_strict_dominance(
    payoff_matrix: np.ndarray,
    active_self: list[int],
    active_opp: list[int],
    cand_pos: int,
) -> tuple[bool, str, np.ndarray | None, float]:
    """Check whether action `active_self[cand_pos]` is strictly dominated by a pure or mixed strategy.

    `payoff_matrix` is oriented so rows are the player's own actions and columns are opponent actions.
    Returns `(is_dominated, dominance_type, witness_weights_over_others, exact_min_margin)`.
    """
    k = len(active_self)
    if k <= 1:
        return False, "none", None, 0.0

    sub = payoff_matrix[np.ix_(active_self, active_opp)]
    target = sub[cand_pos, :]
    others_pos = [p for p in range(k) if p != cand_pos]
    others_mat = sub[others_pos, :]  # shape (k-1, len(active_opp))

    # 1. Check pure strict dominance first (gives cleanest witness when available)
    diffs = others_mat - target[np.newaxis, :]
    min_margins = np.min(diffs, axis=1)
    best_p = int(np.argmax(min_margins))
    if float(min_margins[best_p]) > _DOM_TOL:
        w = np.zeros(k - 1, dtype=np.float64)
        w[best_p] = 1.0
        return True, "pure", w, float(min_margins[best_p])

    if k <= 2:
        return False, "none", None, float(min_margins[best_p])

    # 2. Check mixed-strategy strict dominance via exact Two-Phase Simplex LP:
    #    maximize delta  s.t.  sum_r w_r * (others[r, j] - target[j]) >= delta  forall j
    #                          sum_r w_r == 1, w_r >= 0, delta >= 0
    n_other = k - 1
    n_opp = len(active_opp)
    n_vars = n_other + 1  # w_0..w_{n_other-1}, delta >= 0

    c = np.zeros(n_vars, dtype=np.float64)
    c[-1] = -1.0  # minimize -delta

    # -sum_r diffs[r, j] w_r + delta <= 0  for each opponent action j
    A_ub = np.zeros((n_opp, n_vars), dtype=np.float64)
    A_ub[:, :n_other] = -diffs.T
    A_ub[:, -1] = 1.0
    b_ub = np.zeros(n_opp, dtype=np.float64)

    A_eq = np.zeros((1, n_vars), dtype=np.float64)
    A_eq[0, :n_other] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)

    res = _solve_lp_two_phase(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq)
    if res.get("status") != "optimal":
        return False, "none", None, 0.0

    w = res["x"][:n_other]
    s = float(np.sum(w))
    if s <= 0.0:
        return False, "none", None, 0.0
    w = w / s
    # Independently compute exact minimum strict margin across all active opponent actions
    exact_margin = float(np.min(w @ diffs))
    if exact_margin > _DOM_TOL:
        return True, "mixed", w, exact_margin
    return False, "none", None, exact_margin


def _run_iesds(
    A: np.ndarray,
    B: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
) -> dict[str, Any]:
    """Exact Iterated Elimination of Strictly Dominated Strategies (pure + mixed witnesses)."""
    m, n = A.shape
    active_rows = list(range(m))
    active_cols = list(range(n))
    trace: list[dict[str, Any]] = []
    eliminated_rows: list[int] = []
    eliminated_cols: list[int] = []
    round_idx = 0
    all_verified = True

    while True:
        round_idx += 1
        changed = False

        # Check rows (using A)
        if len(active_rows) > 1:
            for pos in range(len(active_rows)):
                dom, dom_type, w, margin = _check_strict_dominance(A, active_rows, active_cols, pos)
                if dom and w is not None:
                    elim_idx = active_rows[pos]
                    other_indices = [r for p, r in enumerate(active_rows) if p != pos]
                    # Independent verification of witness
                    w_full_margin = float(
                        np.min(w @ A[np.ix_(other_indices, active_cols)] - A[elim_idx, active_cols])
                    )
                    verified_step = bool(
                        w_full_margin > _DOM_TOL
                        and abs(float(np.sum(w)) - 1.0) < 1e-9
                        and float(np.min(w)) >= -1e-12
                    )
                    all_verified = all_verified and verified_step
                    dominating_mix = {
                        row_labels[other_indices[k_i]]: _clean_zero(float(w[k_i]))
                        for k_i in range(len(other_indices))
                        if w[k_i] > 1e-10
                    }
                    trace.append(
                        {
                            "round": round_idx,
                            "player": "row",
                            "eliminated_index": elim_idx,
                            "eliminated_label": row_labels[elim_idx],
                            "dominance_type": dom_type,
                            "dominated_by": dominating_mix,
                            "min_strict_margin": _clean_zero(w_full_margin),
                            "verified": verified_step,
                        }
                    )
                    active_rows.pop(pos)
                    eliminated_rows.append(elim_idx)
                    changed = True
                    break

        # Check cols (using B^T so rows of matrix are col player's own actions)
        if len(active_cols) > 1:
            BT = B.T
            for pos in range(len(active_cols)):
                dom, dom_type, w, margin = _check_strict_dominance(BT, active_cols, active_rows, pos)
                if dom and w is not None:
                    elim_idx = active_cols[pos]
                    other_indices = [c for p, c in enumerate(active_cols) if p != pos]
                    w_full_margin = float(
                        np.min(w @ BT[np.ix_(other_indices, active_rows)] - BT[elim_idx, active_rows])
                    )
                    verified_step = bool(
                        w_full_margin > _DOM_TOL
                        and abs(float(np.sum(w)) - 1.0) < 1e-9
                        and float(np.min(w)) >= -1e-12
                    )
                    all_verified = all_verified and verified_step
                    dominating_mix = {
                        col_labels[other_indices[k_i]]: _clean_zero(float(w[k_i]))
                        for k_i in range(len(other_indices))
                        if w[k_i] > 1e-10
                    }
                    trace.append(
                        {
                            "round": round_idx,
                            "player": "col",
                            "eliminated_index": elim_idx,
                            "eliminated_label": col_labels[elim_idx],
                            "dominance_type": dom_type,
                            "dominated_by": dominating_mix,
                            "min_strict_margin": _clean_zero(w_full_margin),
                            "verified": verified_step,
                        }
                    )
                    active_cols.pop(pos)
                    eliminated_cols.append(elim_idx)
                    changed = True
                    break

        if not changed:
            break

    reduced_A = A[np.ix_(active_rows, active_cols)]
    reduced_B = B[np.ix_(active_rows, active_cols)]
    dom_solvable = (len(active_rows) == 1 and len(active_cols) == 1)

    return {
        "surviving_row_indices": active_rows,
        "surviving_row_labels": [row_labels[i] for i in active_rows],
        "surviving_col_indices": active_cols,
        "surviving_col_labels": [col_labels[j] for j in active_cols],
        "eliminated_row_indices": eliminated_rows,
        "eliminated_row_labels": [row_labels[i] for i in eliminated_rows],
        "eliminated_col_indices": eliminated_cols,
        "eliminated_col_labels": [col_labels[j] for j in eliminated_cols],
        "eliminated_count": len(eliminated_rows) + len(eliminated_cols),
        "elimination_trace": trace,
        "dominance_solvable": dom_solvable,
        "unique_surviving_profile": [active_rows[0], active_cols[0]] if dom_solvable else None,
        "unique_surviving_profile_labels": (
            [row_labels[active_rows[0]], col_labels[active_cols[0]]] if dom_solvable else None
        ),
        "reduced_payoff_row": reduced_A.tolist(),
        "reduced_payoff_col": reduced_B.tolist(),
        "all_eliminations_verified": all_verified,
    }


def _solve_zero_sum_minimax_lp(
    A: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
) -> dict[str, Any]:
    """Exact 2-player zero-sum minimax solver via independent primal & dual Two-Phase Simplex LPs.

    Row maximizes min_j (A^T p)_j; Col minimizes max_i (A q)_i.
    Solves both shifted LPs independently (zero SciPy) and verifies exact strong
    duality |v_col - v_row| < 1e-10.
    """
    m, n = A.shape
    min_entry = float(np.min(A))
    shift = max(0.0, 1.0 - min_entry)
    A_pos = A + shift  # strictly >= 1.0 everywhere, so shifted game value v' >= 1.0 > 0

    # --- Primal (Row) LP: minimize 1^T y  s.t.  -A_pos^T y <= -1_n, y >= 0 ---
    c_row = np.ones(m, dtype=np.float64)
    A_ub_row = -A_pos.T
    b_ub_row = -np.ones(n, dtype=np.float64)
    res_row = _solve_lp_two_phase(c=c_row, A_ub=A_ub_row, b_ub=b_ub_row)
    if res_row.get("status") != "optimal":
        raise RuntimeError(f"Row minimax LP failed with status: {res_row.get('status')}")

    y_opt = res_row["x"]
    sum_y = float(np.sum(y_opt))
    if sum_y <= 0.0:
        raise RuntimeError("Invalid zero sum in Row minimax LP solution")
    p_opt = y_opt / sum_y
    v_row_lp = (1.0 / sum_y) - shift

    # --- Dual (Col) LP: maximize 1^T z  <=>  minimize -1^T z  s.t.  A_pos z <= 1_m, z >= 0 ---
    c_col = -np.ones(n, dtype=np.float64)
    A_ub_col = A_pos
    b_ub_col = np.ones(m, dtype=np.float64)
    res_col = _solve_lp_two_phase(c=c_col, A_ub=A_ub_col, b_ub=b_ub_col)
    if res_col.get("status") != "optimal":
        raise RuntimeError(f"Col minimax LP failed with status: {res_col.get('status')}")

    z_opt = res_col["x"]
    sum_z = float(np.sum(z_opt))
    if sum_z <= 0.0:
        raise RuntimeError("Invalid zero sum in Col minimax LP solution")
    q_opt = z_opt / sum_z
    v_col_lp = (1.0 / sum_z) - shift

    # --- Independent non-circular Strong Duality & Saddle-Point Verification ---
    row_payoffs_vs_q = A @ q_opt
    col_payoffs_vs_p = A.T @ p_opt  # Row's payoff against each Col pure action
    v_row_verified = float(np.min(col_payoffs_vs_p))  # Row's exact guaranteed floor
    v_col_verified = float(np.max(row_payoffs_vs_q))  # Col's exact guaranteed ceiling
    expected_value = float(p_opt @ A @ q_opt)
    duality_gap = abs(v_col_verified - v_row_verified)
    lp_duality_gap = abs(v_col_lp - v_row_lp)

    p_simplex_ok = bool(abs(float(np.sum(p_opt)) - 1.0) < 1e-10 and float(np.min(p_opt)) >= -1e-12)
    q_simplex_ok = bool(abs(float(np.sum(q_opt)) - 1.0) < 1e-10 and float(np.min(q_opt)) >= -1e-12)
    strong_duality_verified = bool(
        p_simplex_ok
        and q_simplex_ok
        and duality_gap < _DUALITY_TOL
        and lp_duality_gap < _DUALITY_TOL
        and abs(expected_value - v_row_verified) < _DUALITY_TOL
        and abs(expected_value - v_col_verified) < _DUALITY_TOL
    )

    p_clean = np.where(np.abs(p_opt) < 1e-12, 0.0, p_opt)
    q_clean = np.where(np.abs(q_opt) < 1e-12, 0.0, q_opt)
    p_clean = p_clean / float(np.sum(p_clean))
    q_clean = q_clean / float(np.sum(q_clean))

    # Pure saddle-point check (maximin == minimax in pure strategies)
    pure_maximin = float(np.max(np.min(A, axis=1)))
    pure_minimax = float(np.min(np.max(A, axis=0)))
    has_pure_saddle = bool(abs(pure_minimax - pure_maximin) < _DUALITY_TOL)

    return {
        "game_value": _clean_zero(expected_value),
        "v_row": _clean_zero(v_row_verified),
        "v_col": _clean_zero(v_col_verified),
        "v_row_lp": _clean_zero(v_row_lp),
        "v_col_lp": _clean_zero(v_col_lp),
        "duality_gap": _clean_zero(duality_gap),
        "strong_duality_verified": strong_duality_verified,
        "row_optimal_strategy": [_clean_zero(v) for v in p_clean.tolist()],
        "col_optimal_strategy": [_clean_zero(v) for v in q_clean.tolist()],
        "row_optimal_named": {
            row_labels[i]: _clean_zero(float(p_clean[i])) for i in range(m)
        },
        "col_optimal_named": {
            col_labels[j]: _clean_zero(float(q_clean[j])) for j in range(n)
        },
        "pure_maximin": _clean_zero(pure_maximin),
        "pure_minimax": _clean_zero(pure_minimax),
        "has_pure_saddle_point": has_pure_saddle,
        "row_lp_iterations": int(res_row["iterations"]),
        "col_lp_iterations": int(res_col["iterations"]),
        "solver": "pure_numpy_two_phase_simplex",
    }


def _compute_social_welfare_and_poa_pos(
    A: np.ndarray,
    B: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    equilibria: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact Social Welfare Optimum, Price of Anarchy (PoA) & Price of Stability (PoS)."""
    W = A + B
    w_opt = float(np.max(W))
    m, n = W.shape
    opt_profiles: list[list[int]] = []
    opt_profile_labels: list[list[str]] = []
    for i in range(m):
        for j in range(n):
            if abs(float(W[i, j]) - w_opt) < 1e-10:
                opt_profiles.append([i, j])
                opt_profile_labels.append([row_labels[i], col_labels[j]])

    def _ratio(opt_val: float, eq_val: float) -> tuple[float | None, str]:
        if abs(opt_val - eq_val) < 1e-11:
            return 1.0, "exact_optimal"
        if opt_val > 1e-11 and eq_val > 1e-11:
            return float(opt_val / eq_val), "welfare_ratio_opt_over_ne"
        if opt_val < -1e-11 and eq_val < -1e-11:
            return float(eq_val / opt_val), "cost_ratio_negated_payoffs"
        return None, "undefined_zero_or_mixed_sign_welfare"

    result: dict[str, Any] = {
        "social_welfare_optimum": _clean_zero(w_opt),
        "optimal_profiles": opt_profiles,
        "optimal_profile_labels": opt_profile_labels,
        "equilibria_evaluated": len(equilibria),
    }

    if not equilibria:
        result.update(
            {
                "best_nash_welfare": None,
                "worst_nash_welfare": None,
                "price_of_anarchy": None,
                "price_of_stability": None,
                "welfare_loss_worst": None,
                "welfare_loss_best": None,
                "pure_price_of_anarchy": None,
                "pure_price_of_stability": None,
            }
        )
        return result

    welfares = [float(e["social_welfare"]) for e in equilibria]
    w_best = max(welfares)
    w_worst = min(welfares)
    poa, poa_conv = _ratio(w_opt, w_worst)
    pos, pos_conv = _ratio(w_opt, w_best)

    pure_welfares = [float(e["social_welfare"]) for e in equilibria if e["is_pure"]]
    if pure_welfares:
        pure_poa, _ = _ratio(w_opt, min(pure_welfares))
        pure_pos, _ = _ratio(w_opt, max(pure_welfares))
    else:
        pure_poa, pure_pos = None, None

    result.update(
        {
            "best_nash_welfare": _clean_zero(w_best),
            "worst_nash_welfare": _clean_zero(w_worst),
            "welfare_loss_worst": _clean_zero(max(0.0, w_opt - w_worst)),
            "welfare_loss_best": _clean_zero(max(0.0, w_opt - w_best)),
            "price_of_anarchy": _clean_zero(poa) if poa is not None else None,
            "price_of_stability": _clean_zero(pos) if pos is not None else None,
            "poa_convention": poa_conv,
            "pos_convention": pos_conv,
            "pure_price_of_anarchy": _clean_zero(pure_poa) if pure_poa is not None else None,
            "pure_price_of_stability": _clean_zero(pure_pos) if pure_pos is not None else None,
        }
    )
    return result


def solve_nash_and_minimax_games(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1: Exact Bimatrix Nash Equilibria, IESDS, Zero-Sum Minimax LP & PoA/PoS."""
    op = str(params.get("op", "full_analysis")).lower().strip()
    A, B, row_labels, col_labels, is_zero_sum = _parse_bimatrix_inputs(params)
    m, n = A.shape
    is_constant_sum = bool(np.allclose(A + B, float(A[0, 0] + B[0, 0]), atol=1e-12))

    if op in ("iesds", "dominated_strategies", "iterated_dominance"):
        iesds = _run_iesds(A, B, row_labels, col_labels)
        return {
            "ok": True,
            "mode": "nash_and_minimax_games",
            "op": "iesds",
            "dimensions": [m, n],
            "row_labels": row_labels,
            "col_labels": col_labels,
            "is_zero_sum": is_zero_sum,
            "iesds": iesds,
            **iesds,
        }

    if op in ("minimax", "zero_sum", "zero_sum_lp"):
        if not is_zero_sum and not bool(params.get("force_row_matrix_minimax", False)):
            return {
                "ok": False,
                "error": (
                    "Game is not zero-sum (A + B != 0). Supply only 'payoff_matrix'/'A' (or B = -A), "
                    "or set force_row_matrix_minimax=True to solve minimax for matrix A."
                ),
            }
        mm = _solve_zero_sum_minimax_lp(A, row_labels, col_labels)
        # Also verify the returned minimax strategies form an exact Nash equilibrium of (A, -A)
        ne_check = _verify_nash_equilibrium(
            A,
            -A,
            np.array(mm["row_optimal_strategy"], dtype=np.float64),
            np.array(mm["col_optimal_strategy"], dtype=np.float64),
            row_labels,
            col_labels,
        )
        return {
            "ok": True,
            "mode": "nash_and_minimax_games",
            "op": "minimax",
            "dimensions": [m, n],
            "row_labels": row_labels,
            "col_labels": col_labels,
            "is_zero_sum": is_zero_sum,
            "minimax": mm,
            **mm,
            "minimax_is_verified_nash": ne_check is not None,
        }

    if op not in ("full_analysis", "nash", "bimatrix_nash", "social_welfare", "poa_pos"):
        return {
            "ok": False,
            "error": (
                f"Unknown nash_and_minimax_games op '{op}'; expected one of: "
                "full_analysis, nash, iesds, minimax, social_welfare"
            ),
        }

    # Always run exact IESDS (strictly dominated strategies carry 0 weight in every NE)
    iesds = _run_iesds(A, B, row_labels, col_labels)
    surv_r = iesds["surviving_row_indices"]
    surv_c = iesds["surviving_col_indices"]

    # Enumerate ALL pure + mixed NEs if full game or IESDS-reduced game is <= 6x6
    degenerate_detected = False
    mixed_enum_complete = False
    mixed_enum_note: str | None = None

    if m <= _MAX_SUPPORT_ENUM_DIM and n <= _MAX_SUPPORT_ENUM_DIM:
        all_eqs, degenerate_detected = _enumerate_bimatrix_nash_equilibria(A, B, row_labels, col_labels)
        mixed_enum_complete = True
    elif len(surv_r) <= _MAX_SUPPORT_ENUM_DIM and len(surv_c) <= _MAX_SUPPORT_ENUM_DIM:
        # Lift exact equilibria from the IESDS-reduced game back to the full game and independently verify
        red_A = A[np.ix_(surv_r, surv_c)]
        red_B = B[np.ix_(surv_r, surv_c)]
        red_rl = [row_labels[i] for i in surv_r]
        red_cl = [col_labels[j] for j in surv_c]
        red_eqs, degenerate_detected = _enumerate_bimatrix_nash_equilibria(red_A, red_B, red_rl, red_cl)
        all_eqs = []
        for req in red_eqs:
            p_full = np.zeros(m, dtype=np.float64)
            q_full = np.zeros(n, dtype=np.float64)
            for idx_pos, r_idx in enumerate(surv_r):
                p_full[r_idx] = req["row_strategy"][idx_pos]
            for idx_pos, c_idx in enumerate(surv_c):
                q_full[c_idx] = req["col_strategy"][idx_pos]
            ver = _verify_nash_equilibrium(A, B, p_full, q_full, row_labels, col_labels)
            if ver is not None:
                if req.get("degenerate_component"):
                    ver["degenerate_component"] = True
                all_eqs.append(ver)
        mixed_enum_complete = True
        mixed_enum_note = "Solved via exact IESDS reduction lifting + full-game verification"
    else:
        all_eqs = _find_pure_nash_equilibria(A, B, row_labels, col_labels)
        mixed_enum_complete = False
        mixed_enum_note = (
            f"Reduced dimensions {len(surv_r)}x{len(surv_c)} exceed exact support-enumeration cap "
            f"{_MAX_SUPPORT_ENUM_DIM}x{_MAX_SUPPORT_ENUM_DIM}; pure equilibria enumerated"
        )

    pure_eqs = [e for e in all_eqs if e["is_pure"]]
    strictly_mixed_eqs = [e for e in all_eqs if not e["is_pure"]]

    # Zero-sum minimax LP (whenever zero-sum or constant-sum!)
    minimax_res: dict[str, Any] | None = None
    if is_zero_sum or is_constant_sum:
        minimax_res = _solve_zero_sum_minimax_lp(A, row_labels, col_labels)
        # If mixed enumeration was skipped (e.g. > 6x6 zero-sum), include the verified minimax NE!
        if not mixed_enum_complete and minimax_res["strong_duality_verified"]:
            mm_ne = _verify_nash_equilibrium(
                A,
                B,
                np.array(minimax_res["row_optimal_strategy"], dtype=np.float64),
                np.array(minimax_res["col_optimal_strategy"], dtype=np.float64),
                row_labels,
                col_labels,
            )
            if mm_ne is not None:
                # Add if not already present
                p_mm = np.array(mm_ne["row_strategy"])
                q_mm = np.array(mm_ne["col_strategy"])
                dup = any(
                    np.max(np.abs(p_mm - np.array(ex["row_strategy"]))) < 1e-7
                    and np.max(np.abs(q_mm - np.array(ex["col_strategy"]))) < 1e-7
                    for ex in all_eqs
                )
                if not dup:
                    all_eqs.append(mm_ne)
                    if mm_ne["is_pure"]:
                        pure_eqs.append(mm_ne)
                    else:
                        strictly_mixed_eqs.append(mm_ne)

    welfare = _compute_social_welfare_and_poa_pos(A, B, row_labels, col_labels, all_eqs)
    all_eq_verified = all(e["verified_nash"] and e["max_deviation_gain"] < _NE_TOL for e in all_eqs)

    return {
        "ok": True,
        "mode": "nash_and_minimax_games",
        "op": op,
        "dimensions": [m, n],
        "row_labels": row_labels,
        "col_labels": col_labels,
        "is_zero_sum": is_zero_sum,
        "is_constant_sum": is_constant_sum,
        "nash_equilibria": all_eqs,
        "pure_nash_equilibria": pure_eqs,
        "mixed_nash_equilibria": strictly_mixed_eqs,
        "nash_count": len(all_eqs),
        "pure_nash_count": len(pure_eqs),
        "mixed_nash_count": len(strictly_mixed_eqs),
        "mixed_enumeration_complete": mixed_enum_complete,
        "mixed_enumeration_note": mixed_enum_note,
        "degenerate_component_detected": degenerate_detected,
        "all_equilibria_verified": all_eq_verified,
        "max_deviation_gain_across_all_ne": (
            max(e["max_deviation_gain"] for e in all_eqs) if all_eqs else 0.0
        ),
        "iesds": iesds,
        "minimax": minimax_res,
        "social_welfare": welfare,
    }


# ===========================================================================
# MODE 2: VCG Auctions (Sponsored Search & Combinatorial) + Shapley Value & Core
# ===========================================================================
def _vcg_sponsored_search_core(
    valuations: list[float],
    ctrs_sorted: list[float],
) -> tuple[list[int | None], list[float], float]:
    """Core exact multi-slot VCG allocation & Clarke pivot payments.

    `valuations`: length n (>= 0)
    `ctrs_sorted`: length k, sorted descending (>= 0)
    Returns `(slot_of_bidder, payments, total_welfare)` where `slot_of_bidder[i]` is
    0-indexed slot rank or None if unassigned.
    """
    n = len(valuations)
    k = len(ctrs_sorted)
    # Deterministic descending valuation order (tie-break by original bidder index)
    order = sorted(range(n), key=lambda i: (-valuations[i], i))
    assigned_count = min(n, k)

    slot_of_bidder: list[int | None] = [None] * n
    total_welfare = 0.0
    for r in range(assigned_count):
        b_idx = order[r]
        if valuations[b_idx] > 0.0 and ctrs_sorted[r] > 0.0:
            slot_of_bidder[b_idx] = r
            total_welfare += valuations[b_idx] * ctrs_sorted[r]

    # Exact Clarke pivot payment: W_{-i}^* - sum_{j != i} v_j * ctr_{slot(j)}
    payments = [0.0] * n
    for r in range(assigned_count):
        b_idx = order[r]
        if slot_of_bidder[b_idx] is None:
            payments[b_idx] = 0.0
            continue
        others_order = [idx for idx in order if idx != b_idx]
        w_without_i = 0.0
        for s in range(min(len(others_order), k)):
            if valuations[others_order[s]] > 0.0 and ctrs_sorted[s] > 0.0:
                w_without_i += valuations[others_order[s]] * ctrs_sorted[s]
        others_welfare_with_i = total_welfare - valuations[b_idx] * ctrs_sorted[r]
        payments[b_idx] = max(0.0, w_without_i - others_welfare_with_i)

    return slot_of_bidder, payments, total_welfare


def _solve_vcg_sponsored_search(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Multi-Slot Sponsored-Search VCG Auction + Exhaustive DSIC Misreport Audit."""
    raw_bidders = params.get("bidders", params.get("valuations", params.get("bids")))
    if raw_bidders is None:
        raise ValueError("Missing 'bidders'/'valuations'/'bids' for VCG sponsored-search auction")

    bidder_names: list[str] = []
    valuations: list[float] = []
    if isinstance(raw_bidders, dict):
        for k_name, v_val in raw_bidders.items():
            bidder_names.append(str(k_name))
            v_num = _as_finite_float(v_val, f"bidders[{k_name}]")
            if v_num < 0.0:
                raise ValueError(f"Valuation for '{k_name}' must be >= 0, got {v_num}")
            valuations.append(v_num)
    elif isinstance(raw_bidders, (list, tuple)):
        for idx, item in enumerate(raw_bidders):
            if isinstance(item, dict):
                b_name = str(item.get("bidder", item.get("id", item.get("name", f"B{idx}"))))
                raw_v = item.get("value", item.get("valuation", item.get("bid")))
                if raw_v is None:
                    raise ValueError(f"Bidder entry {idx} missing 'value'/'valuation'/'bid'")
                v_num = _as_finite_float(raw_v, f"bidders[{idx}].value")
            else:
                b_name = f"B{idx}"
                v_num = _as_finite_float(item, f"bidders[{idx}]")
            if v_num < 0.0:
                raise ValueError(f"Valuation for '{b_name}' must be >= 0, got {v_num}")
            bidder_names.append(b_name)
            valuations.append(v_num)
    else:
        raise ValueError("'bidders'/'valuations' must be a list or dict")

    n = len(valuations)
    if n < 1 or n > _MAX_SPONSORED_BIDDERS:
        raise ValueError(f"Bidder count {n} out of allowed range [1, {_MAX_SPONSORED_BIDDERS}]")
    if len(set(bidder_names)) != n:
        raise ValueError("Bidder names must be unique")

    raw_ctrs = params.get("slot_ctrs", params.get("ctrs", params.get("click_through_rates")))
    if raw_ctrs is None:
        # Default single-item Vickrey 2nd-price auction if slot_ctrs omitted and num_slots given
        num_slots = _as_strict_int(params.get("num_slots", 1), "num_slots")
        if num_slots < 1 or num_slots > _MAX_SPONSORED_SLOTS:
            raise ValueError(f"'num_slots' {num_slots} out of allowed range [1, {_MAX_SPONSORED_SLOTS}]")
        slot_specs = [(f"slot_{s}", 1.0) for s in range(num_slots)]
    elif isinstance(raw_ctrs, (list, tuple)):
        if len(raw_ctrs) < 1 or len(raw_ctrs) > _MAX_SPONSORED_SLOTS:
            raise ValueError(f"Slot count {len(raw_ctrs)} out of allowed range [1, {_MAX_SPONSORED_SLOTS}]")
        slot_specs = []
        for s, item in enumerate(raw_ctrs):
            if isinstance(item, dict):
                s_name = str(item.get("slot", item.get("id", f"slot_{s}")))
                ctr = _as_finite_float(item.get("ctr", item.get("rate")), f"slot_ctrs[{s}].ctr")
            else:
                s_name = f"slot_{s}"
                ctr = _as_finite_float(item, f"slot_ctrs[{s}]")
            if ctr < 0.0:
                raise ValueError(f"Slot CTR for '{s_name}' must be >= 0, got {ctr}")
            slot_specs.append((s_name, ctr))
    else:
        raise ValueError("'slot_ctrs' must be a list of non-negative numbers")

    # Sort slots in descending CTR order (preserving original slot names)
    slot_specs_sorted = sorted(slot_specs, key=lambda pair: -pair[1])
    slot_names_sorted = [s[0] for s in slot_specs_sorted]
    ctrs_sorted = [s[1] for s in slot_specs_sorted]
    k = len(ctrs_sorted)

    slot_of_bidder, payments, total_welfare = _vcg_sponsored_search_core(valuations, ctrs_sorted)

    # Independent closed-form telescoping Clarke payment cross-check:
    # p_(r) == sum_{s=r}^{k-1} v_(s+1) * (ctr_s - ctr_{s+1})
    order = sorted(range(n), key=lambda i: (-valuations[i], i))
    max_formula_diff = 0.0
    for r in range(min(n, k)):
        b_idx = order[r]
        if slot_of_bidder[b_idx] is None:
            closed_p = 0.0
        else:
            closed_p = 0.0
            for s in range(r, k):
                v_next = valuations[order[s + 1]] if (s + 1) < n else 0.0
                ctr_next = ctrs_sorted[s + 1] if (s + 1) < k else 0.0
                closed_p += v_next * (ctrs_sorted[s] - ctr_next)
        max_formula_diff = max(max_formula_diff, abs(payments[b_idx] - closed_p))

    allocations: list[dict[str, Any]] = []
    utilities: list[float] = []
    ir_ok = True
    npt_ok = True
    for i in range(n):
        s_idx = slot_of_bidder[i]
        ctr_i = ctrs_sorted[s_idx] if s_idx is not None else 0.0
        gross_val = valuations[i] * ctr_i
        pay_i = payments[i]
        util_i = gross_val - pay_i
        utilities.append(util_i)
        if util_i < -1e-10:
            ir_ok = False
        if pay_i < -1e-10:
            npt_ok = False
        allocations.append(
            {
                "bidder": bidder_names[i],
                "valuation_per_click": _clean_zero(valuations[i]),
                "assigned_slot_rank": s_idx,
                "assigned_slot": slot_names_sorted[s_idx] if s_idx is not None else None,
                "assigned_ctr": _clean_zero(ctr_i),
                "gross_value": _clean_zero(gross_val),
                "clarke_payment": _clean_zero(pay_i),
                "price_per_click": _clean_zero(pay_i / ctr_i) if ctr_i > 0.0 else 0.0,
                "utility": _clean_zero(util_i),
            }
        )

    # Exhaustive exact DSIC misreport check across ALL intervals of opponent bids
    # (Utility vs bid_i is piecewise constant with breakpoints only at opponent bids!)
    max_misreport_gain = 0.0
    misreports_tested = 0
    if bool(params.get("verify_dsic", True)):
        for i in range(n):
            v_true = valuations[i]
            u_true = utilities[i]
            opp_vals = sorted(set(valuations[j] for j in range(n) if j != i))
            # Build exhaustive representative bid grid spanning every interval & breakpoint
            candidates: list[float] = [0.0]
            if opp_vals:
                if opp_vals[0] > 0.0:
                    candidates.append(0.5 * opp_vals[0])
                for idx_o, ov in enumerate(opp_vals):
                    candidates.append(ov)
                    if idx_o + 1 < len(opp_vals):
                        candidates.append(0.5 * (ov + opp_vals[idx_o + 1]))
                candidates.append(opp_vals[-1] + max(1.0, 0.5 * opp_vals[-1]))
            else:
                candidates.append(max(1.0, 2.0 * v_true))
            # Also include slight perturbations around v_true
            if v_true > 0.0:
                candidates.extend([max(0.0, 0.5 * v_true), 0.999 * v_true, 1.001 * v_true, 2.0 * v_true])

            for b_mis in candidates:
                mis_vals = list(valuations)
                mis_vals[i] = b_mis
                s_mis, p_mis, _ = _vcg_sponsored_search_core(mis_vals, ctrs_sorted)
                ctr_mis = ctrs_sorted[s_mis[i]] if s_mis[i] is not None else 0.0
                # TRUE utility under misreport b_mis
                u_mis_true = v_true * ctr_mis - p_mis[i]
                gain = u_mis_true - u_true
                if gain > max_misreport_gain:
                    max_misreport_gain = gain
                misreports_tested += 1

    dsic_verified = bool(ir_ok and npt_ok and max_misreport_gain <= 1e-10 and max_formula_diff < 1e-10)

    return {
        "ok": True,
        "mode": "auctions_vcg_and_shapley",
        "op": "vcg_sponsored_search",
        "num_bidders": n,
        "num_slots": k,
        "slots_ordered": [{"slot": slot_names_sorted[s], "ctr": ctrs_sorted[s]} for s in range(k)],
        "allocations": allocations,
        "payments_by_bidder": {a["bidder"]: a["clarke_payment"] for a in allocations},
        "utilities_by_bidder": {a["bidder"]: a["utility"] for a in allocations},
        "total_social_welfare": _clean_zero(total_welfare),
        "total_revenue": _clean_zero(sum(payments)),
        "total_bidder_surplus": _clean_zero(sum(utilities)),
        "clarke_telescoping_formula_error": _clean_zero(max_formula_diff),
        "individual_rationality_verified": ir_ok,
        "no_positive_transfers_verified": npt_ok,
        "dsic_verified": dsic_verified,
        "misreports_tested": misreports_tested,
        "max_misreport_gain": _clean_zero(max(0.0, max_misreport_gain)),
    }


def _solve_combinatorial_wdp(
    bidder_options: list[list[tuple[int, float]]],
    exclude_bidder: int | None = None,
) -> tuple[float, list[int]]:
    """Exact Winner Determination Problem (WDP) for XOR-bid combinatorial VCG auction.

    `bidder_options[i]` is a list of `(bitmask, valuation)` pairs for bidder `i`
    (always includes `(0, 0.0)` as option index 0).
    Returns `(optimal_welfare, chosen_mask_per_bidder)`.
    """
    n = len(bidder_options)
    active = [i for i in range(n) if i != exclude_bidder]
    if not active:
        return 0.0, [0] * n

    # Pre-sort each bidder's options by descending valuation (tie-break by smallest mask)
    sorted_opts: list[list[tuple[int, float]]] = []
    max_per_bidder: list[float] = []
    for i in active:
        opts = sorted(bidder_options[i], key=lambda mv: (-mv[1], mv[0]))
        sorted_opts.append(opts)
        max_per_bidder.append(opts[0][1])

    # Order active bidders by descending max valuation for strong branch-and-bound pruning
    order_pos = sorted(range(len(active)), key=lambda idx: (-max_per_bidder[idx], active[idx]))
    ordered_bidders = [active[idx] for idx in order_pos]
    ordered_opts = [sorted_opts[idx] for idx in order_pos]
    k = len(ordered_bidders)

    suffix_max = [0.0] * (k + 1)
    for pos in range(k - 1, -1, -1):
        suffix_max[pos] = suffix_max[pos + 1] + ordered_opts[pos][0][1]

    best_val = -1.0
    best_choice = [0] * k
    cur_choice = [0] * k
    nodes = 0

    def _dfs(pos: int, used_mask: int, cur_val: float) -> None:
        nonlocal best_val, best_choice, nodes
        nodes += 1
        if nodes > _MAX_WDP_NODES:
            raise ValueError(f"Combinatorial WDP search exceeded node cap {_MAX_WDP_NODES}")
        if cur_val + suffix_max[pos] < best_val - 1e-12:
            return
        if pos == k:
            if cur_val > best_val + 1e-12:
                best_val = cur_val
                best_choice = list(cur_choice)
            elif abs(cur_val - best_val) <= 1e-12 and cur_choice < best_choice:
                best_choice = list(cur_choice)
            return
        for mask, val in ordered_opts[pos]:
            if (used_mask & mask) == 0:
                cur_choice[pos] = mask
                _dfs(pos + 1, used_mask | mask, cur_val + val)

    _dfs(0, 0, 0.0)

    chosen_masks = [0] * n
    for pos, b_idx in enumerate(ordered_bidders):
        chosen_masks[b_idx] = best_choice[pos]
    return max(0.0, best_val), chosen_masks


def _solve_vcg_combinatorial(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Combinatorial XOR-Bid VCG Auction + Clarke Pivot Payments + DSIC Audit."""
    raw_items = params.get("items")
    raw_bids = params.get("bids", params.get("bidders"))
    if raw_bids is None:
        raise ValueError("Missing 'bids'/'bidders' for combinatorial VCG auction")

    # Parse item universe
    item_list: list[str] = []
    if raw_items is not None:
        if not isinstance(raw_items, (list, tuple)) or len(raw_items) < 1:
            raise ValueError("'items' must be a non-empty list of item names")
        item_list = [str(x) for x in raw_items]
        if len(set(item_list)) != len(item_list):
            raise ValueError("'items' must contain unique item names")

    # Normalize bidder -> list of (bundle_items, value)
    parsed_bidders: list[tuple[str, list[tuple[list[str], float]]]] = []
    total_bid_count = 0

    if isinstance(raw_bids, dict):
        # Format: {"B1": [{"bundle": ["A", "B"], "value": 10}, ...]} OR {"B1": {"A,B": 10, ...}}
        for b_name, b_spec in raw_bids.items():
            b_entries: list[tuple[list[str], float]] = []
            if isinstance(b_spec, list):
                for e_idx, entry in enumerate(b_spec):
                    if not isinstance(entry, dict):
                        raise ValueError(f"Bid entry {e_idx} for '{b_name}' must be a dict")
                    bundle = entry.get("bundle", entry.get("items"))
                    if not isinstance(bundle, (list, tuple)):
                        raise ValueError(f"Bid entry {e_idx} for '{b_name}' missing 'bundle'/'items' list")
                    val = _as_finite_float(entry.get("value", entry.get("bid")), f"bids[{b_name}][{e_idx}].value")
                    if val < 0.0:
                        raise ValueError(f"Bid valuation must be >= 0, got {val}")
                    b_entries.append(([str(x) for x in bundle], val))
                    total_bid_count += 1
            elif isinstance(b_spec, dict):
                for b_key, v_raw in b_spec.items():
                    val = _as_finite_float(v_raw, f"bids[{b_name}][{b_key}]")
                    if val < 0.0:
                        raise ValueError(f"Bid valuation must be >= 0, got {val}")
                    b_key_s = str(b_key).strip()
                    bundle = [s.strip() for s in b_key_s.split(",") if s.strip()] if b_key_s else []
                    b_entries.append((bundle, val))
                    total_bid_count += 1
            else:
                raise ValueError(f"Unsupported bid format for bidder '{b_name}'")
            parsed_bidders.append((str(b_name), b_entries))
    elif isinstance(raw_bids, list):
        # Format 1: list of {"bidder": "B1", "bundle": ["A", "B"], "value": 10}
        # Format 2: list of {"bidder": "B1", "bundles": [{"bundle": [...], "value": 10}, ...]}
        grouped: dict[str, list[tuple[list[str], float]]] = {}
        order_names: list[str] = []
        for idx, entry in enumerate(raw_bids):
            if not isinstance(entry, dict):
                raise ValueError(f"bids[{idx}] must be a dict")
            b_name = str(entry.get("bidder", entry.get("id", f"B{idx}")))
            if b_name not in grouped:
                grouped[b_name] = []
                order_names.append(b_name)
            if "bundles" in entry and isinstance(entry["bundles"], list):
                for sub_i, sub in enumerate(entry["bundles"]):
                    bundle = sub.get("bundle", sub.get("items"))
                    val = _as_finite_float(sub.get("value", sub.get("bid")), f"bids[{idx}].bundles[{sub_i}].value")
                    if val < 0.0:
                        raise ValueError(f"Bid valuation must be >= 0, got {val}")
                    grouped[b_name].append(([str(x) for x in bundle], val))
                    total_bid_count += 1
            else:
                bundle = entry.get("bundle", entry.get("items"))
                if not isinstance(bundle, (list, tuple)):
                    raise ValueError(f"bids[{idx}] missing 'bundle'/'items' list")
                val = _as_finite_float(entry.get("value", entry.get("bid")), f"bids[{idx}].value")
                if val < 0.0:
                    raise ValueError(f"Bid valuation must be >= 0, got {val}")
                grouped[b_name].append(([str(x) for x in bundle], val))
                total_bid_count += 1
        parsed_bidders = [(bn, grouped[bn]) for bn in order_names]
    else:
        raise ValueError("'bids' must be a list or dict")

    if not item_list:
        inferred = sorted({it for _, entries in parsed_bidders for bundle, _ in entries for it in bundle})
        if not inferred:
            raise ValueError("No items found in combinatorial auction")
        item_list = inferred

    m_items = len(item_list)
    n_bidders = len(parsed_bidders)
    if m_items > _MAX_COMB_ITEMS:
        raise ValueError(f"Item count {m_items} exceeds cap {_MAX_COMB_ITEMS}")
    if n_bidders < 1 or n_bidders > _MAX_COMB_BIDDERS:
        raise ValueError(f"Bidder count {n_bidders} out of allowed range [1, {_MAX_COMB_BIDDERS}]")
    if total_bid_count > _MAX_COMB_BIDS:
        raise ValueError(f"Total bundle bids {total_bid_count} exceeds cap {_MAX_COMB_BIDS}")

    item_to_bit = {name: (1 << idx) for idx, name in enumerate(item_list)}
    bidder_names = [b[0] for b in parsed_bidders]

    # Build deduplicated XOR option lists (always including (0, 0.0); if duplicate bundle for same bidder, keep max)
    bidder_options: list[list[tuple[int, float]]] = []
    bidder_val_map: list[dict[int, float]] = []
    for b_name, entries in parsed_bidders:
        mask_to_val: dict[int, float] = {0: 0.0}
        for bundle, val in entries:
            mask = 0
            for it in bundle:
                if it not in item_to_bit:
                    raise ValueError(f"Bidder '{b_name}' references unknown item '{it}'")
                if mask & item_to_bit[it]:
                    raise ValueError(f"Duplicate item '{it}' in bundle for bidder '{b_name}'")
                mask |= item_to_bit[it]
            if mask == 0 and val > 1e-12:
                raise ValueError(f"Bidder '{b_name}' cannot assign positive value {val} to the empty bundle")
            if mask not in mask_to_val or val > mask_to_val[mask]:
                mask_to_val[mask] = val
        bidder_val_map.append(mask_to_val)
        bidder_options.append(list(mask_to_val.items()))

    def _mask_to_items(mask: int) -> list[str]:
        return [item_list[idx] for idx in range(m_items) if mask & (1 << idx)]

    def _run_vcg_instance(opts: list[list[tuple[int, float]]], val_maps: list[dict[int, float]]) -> tuple[float, list[int], list[float]]:
        w_star, alloc_masks = _solve_combinatorial_wdp(opts, exclude_bidder=None)
        pays = [0.0] * n_bidders
        for i in range(n_bidders):
            w_minus_i, _ = _solve_combinatorial_wdp(opts, exclude_bidder=i)
            others_with_i = w_star - val_maps[i].get(alloc_masks[i], 0.0)
            pays[i] = max(0.0, w_minus_i - others_with_i)
        return w_star, alloc_masks, pays

    w_star, alloc_masks, payments = _run_vcg_instance(bidder_options, bidder_val_map)

    # Independent disjointness check
    union_mask = 0
    disjoint_ok = True
    for mk in alloc_masks:
        if union_mask & mk:
            disjoint_ok = False
        union_mask |= mk

    allocations: list[dict[str, Any]] = []
    utilities: list[float] = []
    ir_ok = True
    npt_ok = True
    for i in range(n_bidders):
        mk = alloc_masks[i]
        val_i = bidder_val_map[i].get(mk, 0.0)
        pay_i = payments[i]
        util_i = val_i - pay_i
        utilities.append(util_i)
        if util_i < -1e-10:
            ir_ok = False
        if pay_i < -1e-10:
            npt_ok = False
        allocations.append(
            {
                "bidder": bidder_names[i],
                "won_bundle": _mask_to_items(mk),
                "won_value": _clean_zero(val_i),
                "clarke_payment": _clean_zero(pay_i),
                "utility": _clean_zero(util_i),
            }
        )

    # Empirical DSIC misreport stress check across scaling, single-bundle inflation/shaving & drops
    max_misreport_gain = 0.0
    misreports_tested = 0
    if bool(params.get("verify_dsic", True)):
        for i in range(n_bidders):
            true_map = bidder_val_map[i]
            u_true = utilities[i]
            nonempty_masks = [mk for mk in true_map if mk != 0]

            misreport_maps: list[dict[int, float]] = []
            # 1. Global scaling misreports
            for scale in (0.0, 0.25, 0.5, 0.85, 1.15, 1.5, 2.5):
                misreport_maps.append({mk: (0.0 if mk == 0 else scale * v) for mk, v in true_map.items()})
            # 2. Per-bundle shaving, dropping, and aggressive overbidding
            for target_mk in nonempty_masks:
                drop_m = dict(true_map)
                drop_m[target_mk] = 0.0
                misreport_maps.append(drop_m)

                over_m = dict(true_map)
                over_m[target_mk] = true_map[target_mk] + w_star + 1.0
                misreport_maps.append(over_m)

                if payments[i] > 0.0:
                    shave_m = dict(true_map)
                    shave_m[target_mk] = max(0.0, payments[i] - 0.01)
                    misreport_maps.append(shave_m)

            for m_map in misreport_maps:
                mod_maps = list(bidder_val_map)
                mod_maps[i] = m_map
                mod_opts = list(bidder_options)
                mod_opts[i] = list(m_map.items())
                _, m_alloc, m_pays = _run_vcg_instance(mod_opts, mod_maps)
                # Evaluate TRUE utility using bidder i's true valuation map
                u_mis_true = true_map.get(m_alloc[i], 0.0) - m_pays[i]
                gain = u_mis_true - u_true
                if gain > max_misreport_gain:
                    max_misreport_gain = gain
                misreports_tested += 1

    dsic_verified = bool(disjoint_ok and ir_ok and npt_ok and max_misreport_gain <= 1e-10)

    return {
        "ok": True,
        "mode": "auctions_vcg_and_shapley",
        "op": "vcg_combinatorial",
        "items": item_list,
        "num_bidders": n_bidders,
        "allocations": allocations,
        "payments_by_bidder": {a["bidder"]: a["clarke_payment"] for a in allocations},
        "utilities_by_bidder": {a["bidder"]: a["utility"] for a in allocations},
        "total_social_welfare": _clean_zero(w_star),
        "total_revenue": _clean_zero(sum(payments)),
        "total_bidder_surplus": _clean_zero(sum(utilities)),
        "disjoint_allocation_verified": disjoint_ok,
        "individual_rationality_verified": ir_ok,
        "no_positive_transfers_verified": npt_ok,
        "dsic_verified": dsic_verified,
        "misreports_tested": misreports_tested,
        "max_misreport_gain": _clean_zero(max(0.0, max_misreport_gain)),
    }


def _parse_coalition_values(
    raw_v: Any,
    players: list[str],
    default_value: float = 0.0,
) -> np.ndarray:
    """Parse TU cooperative game characteristic function into array of length 2^n indexed by bitmask."""
    n = len(players)
    size = 1 << n
    player_to_idx = {p: i for i, p in enumerate(players)}
    all_single_char = all(len(p) == 1 for p in players)

    v = np.full(size, default_value, dtype=np.float64)
    v[0] = 0.0

    if isinstance(raw_v, (list, tuple, np.ndarray)):
        if len(raw_v) != size:
            raise ValueError(f"Characteristic function list must have length 2^{n}={size}, got {len(raw_v)}")
        for mask in range(size):
            v[mask] = _as_finite_float(raw_v[mask], f"coalition_values[{mask}]")
        if abs(v[0]) > 1e-12:
            raise ValueError(f"Empty coalition v(empty) must be 0.0, got {v[0]}")
        v[0] = 0.0
        return v

    if not isinstance(raw_v, dict):
        raise ValueError("'characteristic_function'/'coalition_values' must be a dict or length-2^n list")

    for raw_key, raw_val in raw_v.items():
        val = _as_finite_float(raw_val, f"v[{raw_key!r}]")
        mask = 0
        if isinstance(raw_key, (int, np.integer)) and not isinstance(raw_key, bool):
            mask = int(raw_key)
            if mask < 0 or mask >= size:
                raise ValueError(f"Coalition bitmask {mask} out of range [0, {size - 1}]")
        elif isinstance(raw_key, (tuple, list, frozenset, set)):
            for p in raw_key:
                ps = str(p)
                if ps not in player_to_idx:
                    raise ValueError(f"Unknown player '{ps}' in coalition {raw_key!r}")
                mask |= 1 << player_to_idx[ps]
        elif isinstance(raw_key, str):
            ks = raw_key.strip()
            if ks in ("", "{}", "[]", "()", "empty", "EMPTY"):
                mask = 0
            elif ks in player_to_idx:
                mask = 1 << player_to_idx[ks]
            elif "," in ks:
                cleaned = ks.strip("{}[]()")
                parts = [p.strip().strip("'\"") for p in cleaned.split(",") if p.strip()]
                for ps in parts:
                    if ps not in player_to_idx:
                        raise ValueError(f"Unknown player '{ps}' in coalition key '{raw_key}'")
                    mask |= 1 << player_to_idx[ps]
            elif ks.isdigit() and ks not in player_to_idx:
                mask = int(ks)
                if mask < 0 or mask >= size:
                    raise ValueError(f"Coalition bitmask '{ks}' out of range [0, {size - 1}]")
            elif all_single_char and all(ch in player_to_idx for ch in ks):
                for ch in ks:
                    mask |= 1 << player_to_idx[ch]
            else:
                cleaned = ks.strip("{}[]()").strip()
                if cleaned in player_to_idx:
                    mask = 1 << player_to_idx[cleaned]
                else:
                    raise ValueError(f"Cannot parse coalition key '{raw_key}' over players {players}")
        else:
            raise ValueError(f"Unsupported coalition key type: {type(raw_key).__name__}")

        if mask == 0 and abs(val) > 1e-12:
            raise ValueError(f"Empty coalition v(empty) must be 0.0, got {val}")
        v[mask] = val

    v[0] = 0.0
    return v


def _compute_shapley_vector(v: np.ndarray, n: int) -> np.ndarray:
    """Exact Shapley value by subset enumeration using integer factorial numerators."""
    facts = [math.factorial(k) for k in range(n + 1)]
    denom = float(facts[n])
    weights = np.array([facts[s] * facts[n - s - 1] / denom for s in range(n)], dtype=np.float64)

    size = 1 << n
    popcount = np.array([bin(mask).count("1") for mask in range(size)], dtype=np.int64)
    phi = np.zeros(n, dtype=np.float64)
    for i in range(n):
        bit = 1 << i
        # All subsets S not containing i
        s_masks = np.arange(size, dtype=np.int64)
        no_i = s_masks[(s_masks & bit) == 0]
        marginals = v[no_i | bit] - v[no_i]
        w_vec = weights[popcount[no_i]]
        phi[i] = float(np.sum(w_vec * marginals))
    return phi


def _check_core_lp_feasibility(v: np.ndarray, n: int, game_type: str) -> dict[str, Any]:
    """Check whether the Core of an n-player TU game is non-empty via exact Two-Phase Simplex LP.

    Uses exact non-negative shift:
      - Value game: y_i = x_i - v({i}) >= 0  (since Core requires x_i >= v({i}))
        s.t. sum_{i in S} y_i >= v(S) - sum_{i in S} v({i})  for |S| >= 2, S != N
             sum_{i in N} y_i == v(N) - sum_{i in N} v({i})
      - Cost game:  y_i = c({i}) - x_i >= 0  (since Core requires x_i <= c({i}))
        s.t. sum_{i in S} y_i >= sum_{i in S} c({i}) - c(S)  for |S| >= 2, S != N
             sum_{i in N} y_i == sum_{i in N} c({i}) - c(N)
    """
    full_mask = (1 << n) - 1
    singles = np.array([v[1 << i] for i in range(n)], dtype=np.float64)

    if game_type == "cost":
        rhs_grand = float(np.sum(singles) - v[full_mask])
    else:
        rhs_grand = float(v[full_mask] - np.sum(singles))

    if rhs_grand < -1e-10:
        return {"core_is_nonempty": False, "sample_core_allocation": None}

    if n == 1:
        return {"core_is_nonempty": True, "sample_core_allocation": [float(v[1])]}

    A_ub_rows: list[np.ndarray] = []
    b_ub_vals: list[float] = []
    for mask in range(1, full_mask):
        if (mask & (mask - 1)) == 0:
            # Singleton already encoded by y_i >= 0
            continue
        row = np.zeros(n, dtype=np.float64)
        single_sum = 0.0
        for i in range(n):
            if mask & (1 << i):
                row[i] = -1.0  # -sum y_i <= -req
                single_sum += singles[i]
        req = (single_sum - v[mask]) if game_type == "cost" else (v[mask] - single_sum)
        A_ub_rows.append(row)
        b_ub_vals.append(-float(req))

    A_eq = np.ones((1, n), dtype=np.float64)
    b_eq = np.array([rhs_grand], dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)

    res = _solve_lp_two_phase(
        c=c,
        A_ub=np.array(A_ub_rows, dtype=np.float64) if A_ub_rows else None,
        b_ub=np.array(b_ub_vals, dtype=np.float64) if b_ub_vals else None,
        A_eq=A_eq,
        b_eq=b_eq,
    )
    if res.get("status") != "optimal":
        return {"core_is_nonempty": False, "sample_core_allocation": None}

    y = res["x"]
    x = (singles - y) if game_type == "cost" else (singles + y)
    # Independently verify the found Core allocation against every coalition!
    for mask in range(1, full_mask + 1):
        s_sum = float(sum(x[i] for i in range(n) if mask & (1 << i)))
        if game_type == "cost":
            if s_sum > v[mask] + 1e-8:
                return {"core_is_nonempty": False, "sample_core_allocation": None}
        else:
            if s_sum < v[mask] - 1e-8:
                return {"core_is_nonempty": False, "sample_core_allocation": None}
    if abs(float(np.sum(x)) - float(v[full_mask])) > 1e-8:
        return {"core_is_nonempty": False, "sample_core_allocation": None}

    return {
        "core_is_nonempty": True,
        "sample_core_allocation": [_clean_zero(val) for val in x.tolist()],
    }


def _solve_shapley_value(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Shapley Value + 4-Axiom Proof + Exact Core Membership & Non-Emptiness Audit."""
    raw_players = params.get("players")
    if raw_players is not None:
        if not isinstance(raw_players, (list, tuple)) or len(raw_players) < 1:
            raise ValueError("'players' must be a non-empty list of player identifiers")
        players = [str(p) for p in raw_players]
    elif "n_players" in params:
        n_p = _as_strict_int(params["n_players"], "n_players")
        if n_p < 1:
            raise ValueError("'n_players' must be >= 1")
        players = [f"P{i}" for i in range(n_p)]
    elif "runway_costs" in params or "airport_costs" in params:
        raw_rc = params.get("runway_costs", params.get("airport_costs"))
        if isinstance(raw_rc, dict):
            players = [str(k) for k in raw_rc.keys()]
        elif isinstance(raw_rc, (list, tuple)):
            players = [f"A{i}" for i in range(len(raw_rc))]
        else:
            raise ValueError("'runway_costs'/'airport_costs' must be a list or dict")
    else:
        raise ValueError("Missing 'players' or 'n_players' (or 'runway_costs' for airport game)")

    n = len(players)
    if n < 1 or n > _MAX_SHAPLEY_PLAYERS:
        raise ValueError(f"Player count {n} out of allowed range [1, {_MAX_SHAPLEY_PLAYERS}]")
    if len(set(players)) != n:
        raise ValueError("Player names must be unique")

    game_type = str(params.get("game_type", "value")).lower().strip()
    if game_type not in ("value", "cost"):
        raise ValueError(f"'game_type' must be 'value' or 'cost', got '{game_type}'")

    # Convenient direct support for Airport Cost-Sharing Game (`runway_costs` / `airport_costs`)
    if "runway_costs" in params or "airport_costs" in params:
        raw_rc = params.get("runway_costs", params.get("airport_costs"))
        if isinstance(raw_rc, dict):
            costs = [_as_finite_float(raw_rc[p], f"runway_costs[{p}]") for p in players]
        else:
            if len(raw_rc) != n:
                raise ValueError("'runway_costs' length must match 'players' length")
            costs = [_as_finite_float(raw_rc[i], f"runway_costs[{i}]") for i in range(n)]
        if any(c < 0.0 for c in costs):
            raise ValueError("Airport runway costs must be >= 0")
        if "game_type" not in params:
            game_type = "cost"
        size = 1 << n
        v = np.zeros(size, dtype=np.float64)
        for mask in range(1, size):
            v[mask] = max(costs[i] for i in range(n) if mask & (1 << i))
    else:
        raw_v = params.get("characteristic_function", params.get("coalition_values", params.get("v")))
        if raw_v is None:
            raise ValueError("Missing 'characteristic_function'/'coalition_values'/'v'")
        default_val = _as_finite_float(params.get("default_value", 0.0), "default_value")
        v = _parse_coalition_values(raw_v, players, default_value=default_val)

    full_mask = (1 << n) - 1
    phi = _compute_shapley_vector(v, n)

    # --- Axiom 1: Efficiency (sum phi_i == v(N)) ---
    grand_value = float(v[full_mask])
    phi_sum = float(np.sum(phi))
    efficiency_err = abs(phi_sum - grand_value)
    efficiency_ok = bool(efficiency_err < 1e-10)

    # --- Axiom 2: Symmetry ---
    symmetric_pairs: list[list[str]] = []
    max_symmetry_err = 0.0
    size = 1 << n
    for i in range(n):
        bit_i = 1 << i
        for j in range(i + 1, n):
            bit_j = 1 << j
            both = bit_i | bit_j
            is_sym = True
            for mask in range(size):
                if (mask & both) == 0:
                    if abs(v[mask | bit_i] - v[mask | bit_j]) > 1e-11:
                        is_sym = False
                        break
            if is_sym:
                symmetric_pairs.append([players[i], players[j]])
                max_symmetry_err = max(max_symmetry_err, abs(float(phi[i] - phi[j])))
    symmetry_ok = bool(max_symmetry_err < 1e-10)

    # --- Axiom 3: Dummy Player (v(S u {i}) - v(S) == v({i}) for all S not containing i) ---
    dummy_players: list[str] = []
    null_players: list[str] = []
    max_dummy_err = 0.0
    for i in range(n):
        bit_i = 1 << i
        vi = float(v[bit_i])
        is_dummy = True
        for mask in range(size):
            if (mask & bit_i) == 0:
                if abs((v[mask | bit_i] - v[mask]) - vi) > 1e-11:
                    is_dummy = False
                    break
        if is_dummy:
            dummy_players.append(players[i])
            if abs(vi) < 1e-11:
                null_players.append(players[i])
            max_dummy_err = max(max_dummy_err, abs(float(phi[i]) - vi))
    dummy_ok = bool(max_dummy_err < 1e-10)

    # --- Axiom 4: Additivity (phi(v1 + v2) == phi(v1) + phi(v2)) ---
    raw_v2 = params.get("characteristic_function_2", params.get("v2"))
    if raw_v2 is not None:
        v2 = _parse_coalition_values(raw_v2, players, default_value=0.0)
        phi_v2 = _compute_shapley_vector(v2, n)
        phi_sum_game = _compute_shapley_vector(v + v2, n)
        additivity_err = float(np.max(np.abs(phi_sum_game - (phi + phi_v2))))
        additivity_source = "user_supplied_v2"
    else:
        # Non-trivial deterministic decomposition v == v_a + v_b (modular + remainder)
        v_a = np.zeros(size, dtype=np.float64)
        for mask in range(1, size):
            lin = sum((i + 1.0) * (0.25 if (mask & (1 << i)) else 0.0) for i in range(n))
            v_a[mask] = 0.37 * v[mask] + lin
        v_b = v - v_a
        phi_a = _compute_shapley_vector(v_a, n)
        phi_b = _compute_shapley_vector(v_b, n)
        additivity_err = float(np.max(np.abs(phi - (phi_a + phi_b))))
        additivity_source = "exact_decomposition_v_eq_va_plus_vb"
    additivity_ok = bool(additivity_err < 1e-10)

    all_axioms_verified = bool(efficiency_ok and symmetry_ok and dummy_ok and additivity_ok)

    # --- Exact Core Membership Verification over ALL 2^n - 2 proper non-empty coalitions ---
    blocking_coalitions: list[dict[str, Any]] = []
    max_excess = -math.inf
    for mask in range(1, full_mask):
        coal_alloc = float(sum(phi[i] for i in range(n) if mask & (1 << i)))
        coal_val = float(v[mask])
        # Excess > 0 means coalition strictly blocks the allocation
        excess = (coal_alloc - coal_val) if game_type == "cost" else (coal_val - coal_alloc)
        if excess > max_excess:
            max_excess = excess
        if excess > 1e-10:
            members = [players[i] for i in range(n) if mask & (1 << i)]
            blocking_coalitions.append(
                {
                    "coalition": members,
                    "coalition_value": _clean_zero(coal_val),
                    "shapley_coalition_sum": _clean_zero(coal_alloc),
                    "excess": _clean_zero(excess),
                }
            )
    if max_excess == -math.inf:
        max_excess = 0.0

    shapley_in_core = bool(efficiency_ok and len(blocking_coalitions) == 0)

    # Also check general Core non-emptiness via exact LP when n <= _MAX_CORE_LP_PLAYERS
    if shapley_in_core:
        core_lp_info: dict[str, Any] = {
            "core_is_nonempty": True,
            "sample_core_allocation": [_clean_zero(val) for val in phi.tolist()],
            "checked_via": "shapley_witness",
        }
    elif n <= _MAX_CORE_LP_PLAYERS:
        core_lp_info = _check_core_lp_feasibility(v, n, game_type)
        core_lp_info["checked_via"] = "two_phase_simplex_lp"
    else:
        core_lp_info = {
            "core_is_nonempty": None,
            "sample_core_allocation": None,
            "checked_via": f"skipped_n_gt_{_MAX_CORE_LP_PLAYERS}",
        }

    return {
        "ok": True,
        "mode": "auctions_vcg_and_shapley",
        "op": "shapley_value",
        "game_type": game_type,
        "players": players,
        "n_players": n,
        "grand_coalition_value": _clean_zero(grand_value),
        "shapley_values": {players[i]: _clean_zero(float(phi[i])) for i in range(n)},
        "shapley_vector": [_clean_zero(val) for val in phi.tolist()],
        "axioms": {
            "efficiency": {
                "verified": efficiency_ok,
                "sum_shapley": _clean_zero(phi_sum),
                "grand_coalition_value": _clean_zero(grand_value),
                "error": _clean_zero(efficiency_err),
            },
            "symmetry": {
                "verified": symmetry_ok,
                "symmetric_pairs": symmetric_pairs,
                "max_error": _clean_zero(max_symmetry_err),
            },
            "dummy_player": {
                "verified": dummy_ok,
                "dummy_players": dummy_players,
                "null_players": null_players,
                "max_error": _clean_zero(max_dummy_err),
            },
            "additivity": {
                "verified": additivity_ok,
                "source": additivity_source,
                "max_error": _clean_zero(additivity_err),
            },
            "all_four_axioms_verified": all_axioms_verified,
        },
        "core_check": {
            "game_type": game_type,
            "shapley_in_core": shapley_in_core,
            "coalitions_checked": max(0, (1 << n) - 2),
            "max_coalition_excess": _clean_zero(max_excess),
            "blocking_coalition_count": len(blocking_coalitions),
            "blocking_coalitions": blocking_coalitions[:50],
            **core_lp_info,
        },
        "shapley_in_core": shapley_in_core,
        "all_four_axioms_verified": all_axioms_verified,
    }


def solve_auctions_vcg_and_shapley(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2 dispatcher: VCG Auctions (Sponsored Search & Combinatorial) & Shapley Value."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("characteristic_function", "coalition_values", "v", "runway_costs", "airport_costs")):
            op = "shapley_value"
        elif "items" in params or (
            isinstance(params.get("bids"), list)
            and params["bids"]
            and isinstance(params["bids"][0], dict)
            and ("bundle" in params["bids"][0] or "bundles" in params["bids"][0] or "items" in params["bids"][0])
        ):
            op = "vcg_combinatorial"
        elif any(k in params for k in ("slot_ctrs", "ctrs", "click_through_rates", "bidders", "valuations", "bids")):
            op = "vcg_sponsored_search"
        else:
            return {
                "ok": False,
                "error": (
                    "Missing 'op' or recognizable inputs for auctions_vcg_and_shapley; "
                    "expected 'vcg_sponsored_search', 'vcg_combinatorial', or 'shapley_value'"
                ),
            }

    if op in ("vcg_sponsored_search", "vcg_position", "sponsored_search", "position_auction", "vickrey"):
        return _solve_vcg_sponsored_search(params)
    if op in ("vcg_combinatorial", "combinatorial_vcg", "vcg_bundle", "vcg"):
        if "slot_ctrs" in params or "ctrs" in params or "click_through_rates" in params:
            return _solve_vcg_sponsored_search(params)
        return _solve_vcg_combinatorial(params)
    if op in ("shapley_value", "shapley", "cooperative_game", "airport_game"):
        return _solve_shapley_value(params)

    return {
        "ok": False,
        "error": (
            f"Unknown auctions_vcg_and_shapley op '{op}'; expected "
            "'vcg_sponsored_search', 'vcg_combinatorial', or 'shapley_value'"
        ),
    }


# ===========================================================================
# MODE 3: Stable Matching (Gale-Shapley DA + Hospital-Resident + O(n^2) Audit)
# ===========================================================================
def _parse_matching_inputs(
    params: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, int], dict[str, int]]:
    """Parse proposer/receiver preference lists (possibly incomplete) and capacities."""
    raw_prop = params.get(
        "proposer_prefs",
        params.get(
            "proposers",
            params.get("men_prefs", params.get("residents_prefs", params.get("side_a_prefs"))),
        ),
    )
    raw_recv = params.get(
        "receiver_prefs",
        params.get(
            "receivers",
            params.get("women_prefs", params.get("hospitals_prefs", params.get("side_b_prefs"))),
        ),
    )
    if not isinstance(raw_prop, dict) or not raw_prop:
        raise ValueError("Missing non-empty 'proposer_prefs' (or 'residents_prefs'/'men_prefs') dict")
    if not isinstance(raw_recv, dict) or not raw_recv:
        raise ValueError("Missing non-empty 'receiver_prefs' (or 'hospitals_prefs'/'women_prefs') dict")

    if len(raw_prop) > _MAX_MATCHING_AGENTS or len(raw_recv) > _MAX_MATCHING_AGENTS:
        raise ValueError(f"Agent count exceeds cap {_MAX_MATCHING_AGENTS}")

    prop_names = [str(k) for k in raw_prop.keys()]
    recv_names = [str(k) for k in raw_recv.keys()]
    prop_set = set(prop_names)
    recv_set = set(recv_names)

    proposer_prefs: dict[str, list[str]] = {}
    for a_raw, plist in raw_prop.items():
        a = str(a_raw)
        if not isinstance(plist, (list, tuple)):
            raise ValueError(f"Preference list for proposer '{a}' must be a list")
        seen: set[str] = set()
        cleaned: list[str] = []
        for b_raw in plist:
            b = str(b_raw)
            if b not in recv_set:
                raise ValueError(f"Proposer '{a}' references unknown receiver '{b}'")
            if b in seen:
                raise ValueError(f"Duplicate receiver '{b}' in proposer '{a}' preference list")
            seen.add(b)
            cleaned.append(b)
        proposer_prefs[a] = cleaned

    receiver_prefs: dict[str, list[str]] = {}
    for b_raw, plist in raw_recv.items():
        b = str(b_raw)
        if not isinstance(plist, (list, tuple)):
            raise ValueError(f"Preference list for receiver '{b}' must be a list")
        seen_a: set[str] = set()
        cleaned_a: list[str] = []
        for a_raw in plist:
            a = str(a_raw)
            if a not in prop_set:
                raise ValueError(f"Receiver '{b}' references unknown proposer '{a}'")
            if a in seen_a:
                raise ValueError(f"Duplicate proposer '{a}' in receiver '{b}' preference list")
            seen_a.add(a)
            cleaned_a.append(a)
        receiver_prefs[b] = cleaned_a

    # Parse capacities (defaults to 1 for every agent)
    prop_caps: dict[str, int] = {a: 1 for a in prop_names}
    recv_caps: dict[str, int] = {b: 1 for b in recv_names}

    raw_rcap = params.get("receiver_capacities", params.get("hospital_capacities", params.get("capacities")))
    if raw_rcap is not None:
        if not isinstance(raw_rcap, dict):
            raise ValueError("'receiver_capacities'/'capacities' must be a dict")
        for k_raw, cap_val in raw_rcap.items():
            ks = str(k_raw)
            cap_int = _as_strict_int(cap_val, f"capacities[{ks}]")
            if cap_int < 0:
                raise ValueError(f"Capacity for '{ks}' must be >= 0, got {cap_int}")
            if ks in recv_caps:
                recv_caps[ks] = cap_int
            elif ks in prop_caps and "capacities" in params:
                prop_caps[ks] = cap_int
            else:
                raise ValueError(f"Unknown agent '{ks}' in capacities")

    raw_pcap = params.get("proposer_capacities", params.get("resident_capacities"))
    if raw_pcap is not None:
        if not isinstance(raw_pcap, dict):
            raise ValueError("'proposer_capacities' must be a dict")
        for k_raw, cap_val in raw_pcap.items():
            ks = str(k_raw)
            if ks not in prop_caps:
                raise ValueError(f"Unknown proposer '{ks}' in proposer_capacities")
            cap_int = _as_strict_int(cap_val, f"proposer_capacities[{ks}]")
            if cap_int < 0:
                raise ValueError(f"Capacity for '{ks}' must be >= 0, got {cap_int}")
            prop_caps[ks] = cap_int

    return proposer_prefs, receiver_prefs, prop_caps, recv_caps


def _verify_stable_matching_o_n2(
    proposer_prefs: dict[str, list[str]],
    receiver_prefs: dict[str, list[str]],
    prop_caps: dict[str, int],
    recv_caps: dict[str, int],
    prop_matches: dict[str, list[str]],
    recv_matches: dict[str, list[str]],
) -> dict[str, Any]:
    """Independent O(|A|*|B|) Zero-Blocking-Pair Stability Verifier.

    Independently verifies:
      1. Bijective/symmetric edge consistency between proposer and receiver matchings;
      2. Capacity constraints for every proposer and receiver;
      3. Individual rationality (mutual acceptability on incomplete lists);
      4. Zero blocking pairs across ALL |A| x |B| pairs.
    """
    prop_rank = {a: {b: r for r, b in enumerate(plist)} for a, plist in proposer_prefs.items()}
    recv_rank = {b: {a: r for r, a in enumerate(plist)} for b, plist in receiver_prefs.items()}

    symmetry_violations: list[str] = []
    capacity_violations: list[str] = []
    ir_violations: list[dict[str, str]] = []
    blocking_pairs: list[dict[str, Any]] = []

    # 1. Symmetry, duplicates & capacity checks
    for a in proposer_prefs:
        ms = prop_matches.get(a, [])
        if len(set(ms)) != len(ms):
            symmetry_violations.append(f"Duplicate match for proposer '{a}'")
        if len(ms) > prop_caps[a]:
            capacity_violations.append(f"Proposer '{a}' has {len(ms)} matches > capacity {prop_caps[a]}")
        for b in ms:
            if b not in receiver_prefs or a not in recv_matches.get(b, []):
                symmetry_violations.append(f"Asymmetric match ({a}, {b})")
            if b not in prop_rank[a] or a not in recv_rank.get(b, {}):
                ir_violations.append({"proposer": a, "receiver": b, "reason": "unacceptable_partner"})

    for b in receiver_prefs:
        ms = recv_matches.get(b, [])
        if len(set(ms)) != len(ms):
            symmetry_violations.append(f"Duplicate match for receiver '{b}'")
        if len(ms) > recv_caps[b]:
            capacity_violations.append(f"Receiver '{b}' has {len(ms)} matches > capacity {recv_caps[b]}")
        for a in ms:
            if a not in proposer_prefs or b not in prop_matches.get(a, []):
                symmetry_violations.append(f"Asymmetric match ({a}, {b})")

    # 2. Exhaustive O(|A| * |B|) blocking-pair audit
    prop_match_sets = {a: set(prop_matches.get(a, [])) for a in proposer_prefs}
    # Precompute worst current match rank for each agent at full capacity
    prop_worst_rank: dict[str, int | None] = {}
    for a in proposer_prefs:
        ms = prop_matches.get(a, [])
        if prop_caps[a] == 0:
            prop_worst_rank[a] = -1  # cannot accept anyone
        elif len(ms) < prop_caps[a]:
            prop_worst_rank[a] = None  # has open slot -> prefers ANY acceptable partner
        else:
            ranks = [prop_rank[a][b] for b in ms if b in prop_rank[a]]
            prop_worst_rank[a] = max(ranks) if ranks else None

    recv_worst_rank: dict[str, int | None] = {}
    for b in receiver_prefs:
        ms = recv_matches.get(b, [])
        if recv_caps[b] == 0:
            recv_worst_rank[b] = -1
        elif len(ms) < recv_caps[b]:
            recv_worst_rank[b] = None
        else:
            ranks = [recv_rank[b][a] for a in ms if a in recv_rank[b]]
            recv_worst_rank[b] = max(ranks) if ranks else None

    pairs_checked = 0
    for a in proposer_prefs:
        r_map_a = prop_rank[a]
        worst_a = prop_worst_rank[a]
        matched_a = prop_match_sets[a]
        for b in receiver_prefs:
            pairs_checked += 1
            if b in matched_a:
                continue
            if b not in r_map_a or a not in recv_rank[b]:
                continue
            if worst_a == -1 or recv_worst_rank[b] == -1:
                continue

            ra = r_map_a[b]
            rb = recv_rank[b][a]
            a_wants_b = (worst_a is None) or (ra < worst_a)
            b_wants_a = (recv_worst_rank[b] is None) or (rb < recv_worst_rank[b])
            if a_wants_b and b_wants_a:
                blocking_pairs.append(
                    {
                        "proposer": a,
                        "receiver": b,
                        "proposer_rank_of_receiver": ra,
                        "receiver_rank_of_proposer": rb,
                    }
                )

    is_valid_matching = (len(symmetry_violations) == 0 and len(capacity_violations) == 0)
    individually_rational = (len(ir_violations) == 0)
    is_stable = bool(is_valid_matching and individually_rational and len(blocking_pairs) == 0)

    return {
        "is_stable": is_stable,
        "valid_matching": is_valid_matching,
        "individually_rational": individually_rational,
        "capacities_satisfied": len(capacity_violations) == 0,
        "symmetry_violations": symmetry_violations,
        "capacity_violations": capacity_violations,
        "ir_violations": ir_violations,
        "blocking_pair_count": len(blocking_pairs),
        "blocking_pairs": blocking_pairs[:50],
        "pairs_checked": pairs_checked,
    }


def _run_gale_shapley_da(
    proposer_prefs: dict[str, list[str]],
    receiver_prefs: dict[str, list[str]],
    prop_caps: dict[str, int],
    recv_caps: dict[str, int],
) -> dict[str, Any]:
    """Exact Gale-Shapley Deferred Acceptance (proposers propose to receivers).

    Supports incomplete preference lists and arbitrary capacities on both sides
    (standard 1-to-1 stable marriage AND many-to-one Hospital-Resident matching).
    """
    recv_rank = {b: {a: r for r, a in enumerate(plist)} for b, plist in receiver_prefs.items()}
    prop_rank = {a: {b: r for r, b in enumerate(plist)} for a, plist in proposer_prefs.items()}

    next_proposal_idx: dict[str, int] = {a: 0 for a in proposer_prefs}
    prop_held: dict[str, set[str]] = {a: set() for a in proposer_prefs}
    recv_held: dict[str, set[str]] = {b: set() for b in receiver_prefs}

    rounds = 0
    total_proposals = 0

    while True:
        # Collect proposals from every proposer with remaining capacity and unproposed partners
        incoming: dict[str, list[str]] = {}
        any_proposal = False
        for a, plist in proposer_prefs.items():
            cap_a = prop_caps[a]
            sent_a = 0
            while (len(prop_held[a]) + sent_a) < cap_a and next_proposal_idx[a] < len(plist):
                b = plist[next_proposal_idx[a]]
                next_proposal_idx[a] += 1
                incoming.setdefault(b, []).append(a)
                sent_a += 1
                total_proposals += 1
                any_proposal = True

        if not any_proposal:
            break
        rounds += 1

        # Each receiver tentatively accepts its top cap_b acceptable proposers and rejects the rest
        for b, new_props in incoming.items():
            cap_b = recv_caps[b]
            r_map = recv_rank[b]
            pool = list(recv_held[b] | set(new_props))
            acceptable = [a for a in pool if a in r_map]
            acceptable.sort(key=lambda a: r_map[a])
            kept = set(acceptable[:cap_b])

            # Remove rejected previously held proposers
            for old_a in list(recv_held[b]):
                if old_a not in kept:
                    prop_held[old_a].discard(b)
            # Register newly kept proposers
            for new_a in kept:
                prop_held[new_a].add(b)
            recv_held[b] = kept

    # Canonical ordering of each agent's matches by their own preference list
    prop_matches = {
        a: sorted(prop_held[a], key=lambda b: prop_rank[a][b]) for a in proposer_prefs
    }
    recv_matches = {
        b: sorted(recv_held[b], key=lambda a: recv_rank[b][a]) for b in receiver_prefs
    }

    verification = _verify_stable_matching_o_n2(
        proposer_prefs, receiver_prefs, prop_caps, recv_caps, prop_matches, recv_matches
    )

    is_one_to_one = all(c <= 1 for c in prop_caps.values()) and all(c <= 1 for c in recv_caps.values())
    simple_matching = (
        {a: (ms[0] if ms else None) for a, ms in prop_matches.items()} if is_one_to_one else None
    )

    unmatched_proposers = [a for a, ms in prop_matches.items() if len(ms) == 0]
    unmatched_receivers = [b for b, ms in recv_matches.items() if len(ms) == 0]
    underfilled_receivers = {
        b: recv_caps[b] - len(ms) for b, ms in recv_matches.items() if len(ms) < recv_caps[b]
    }

    # Welfare/rank metrics (0-indexed ranks; lower is better!)
    prop_ranks_achieved = [prop_rank[a][b] for a, ms in prop_matches.items() for b in ms]
    recv_ranks_achieved = [recv_rank[b][a] for b, ms in recv_matches.items() for a in ms]

    return {
        "proposer_matches": prop_matches,
        "receiver_matches": recv_matches,
        "matching": simple_matching if is_one_to_one else prop_matches,
        "matched_pair_count": sum(len(ms) for ms in prop_matches.values()),
        "unmatched_proposers": unmatched_proposers,
        "unmatched_receivers": unmatched_receivers,
        "underfilled_receivers": underfilled_receivers,
        "rounds": rounds,
        "total_proposals": total_proposals,
        "proposer_total_rank": int(sum(prop_ranks_achieved)),
        "receiver_total_rank": int(sum(recv_ranks_achieved)),
        "proposer_avg_rank": (
            _clean_zero(sum(prop_ranks_achieved) / len(prop_ranks_achieved))
            if prop_ranks_achieved
            else None
        ),
        "receiver_avg_rank": (
            _clean_zero(sum(recv_ranks_achieved) / len(recv_ranks_achieved))
            if recv_ranks_achieved
            else None
        ),
        **verification,
    }


def solve_stable_matching_gale_shapley(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3: Exact Gale-Shapley Deferred Acceptance & O(n^2) Stability Verifier."""
    op = str(params.get("op", "gale_shapley")).lower().strip()
    proposer_prefs, receiver_prefs, prop_caps, recv_caps = _parse_matching_inputs(params)

    if op in ("verify_matching", "verify", "audit_stability", "check_blocking_pairs"):
        raw_match = params.get("matching", params.get("proposer_matches"))
        if not isinstance(raw_match, dict):
            raise ValueError("Missing 'matching' dict for verify_matching")
        prop_matches: dict[str, list[str]] = {a: [] for a in proposer_prefs}
        recv_matches: dict[str, list[str]] = {b: [] for b in receiver_prefs}
        for a_raw, target in raw_match.items():
            a = str(a_raw)
            if a not in proposer_prefs:
                raise ValueError(f"Unknown proposer '{a}' in candidate matching")
            if target is None:
                t_list: list[str] = []
            elif isinstance(target, (list, tuple)):
                t_list = [str(x) for x in target]
            else:
                t_list = [str(target)]
            prop_matches[a] = t_list
            for b in t_list:
                if b in recv_matches:
                    recv_matches[b].append(a)
                else:
                    recv_matches[b] = [a]

        ver = _verify_stable_matching_o_n2(
            proposer_prefs, receiver_prefs, prop_caps, recv_caps, prop_matches, recv_matches
        )
        return {
            "ok": True,
            "mode": "stable_matching_gale_shapley",
            "op": "verify_matching",
            "proposer_matches": prop_matches,
            "receiver_matches": recv_matches,
            **ver,
        }

    if op not in ("gale_shapley", "deferred_acceptance", "hospital_resident", "full_analysis"):
        return {
            "ok": False,
            "error": (
                f"Unknown stable_matching_gale_shapley op '{op}'; expected "
                "'gale_shapley' or 'verify_matching'"
            ),
        }

    proposing_side = str(params.get("proposing_side", "both")).lower().strip()
    if proposing_side in ("proposer", "proposers", "men", "residents", "side_a"):
        proposing_side = "proposers"
    elif proposing_side in ("receiver", "receivers", "women", "hospitals", "side_b"):
        proposing_side = "receivers"
    elif proposing_side not in ("both",):
        raise ValueError(f"Invalid proposing_side '{proposing_side}'; expected 'proposers', 'receivers', or 'both'")

    def _run_receiver_proposing() -> dict[str, Any]:
        raw_rev = _run_gale_shapley_da(receiver_prefs, proposer_prefs, recv_caps, prop_caps)
        # Re-orient keys back into original (proposer, receiver) frame for uniform comparison
        p_matches = raw_rev["receiver_matches"]
        r_matches = raw_rev["proposer_matches"]
        ver_oriented = _verify_stable_matching_o_n2(
            proposer_prefs, receiver_prefs, prop_caps, recv_caps, p_matches, r_matches
        )
        is_1to1 = all(c <= 1 for c in prop_caps.values()) and all(c <= 1 for c in recv_caps.values())
        return {
            "proposer_matches": p_matches,
            "receiver_matches": r_matches,
            "matching": ({a: (ms[0] if ms else None) for a, ms in p_matches.items()} if is_1to1 else p_matches),
            "matched_pair_count": raw_rev["matched_pair_count"],
            "unmatched_proposers": raw_rev["unmatched_receivers"],
            "unmatched_receivers": raw_rev["unmatched_proposers"],
            "underfilled_receivers": {
                b: recv_caps[b] - len(r_matches[b]) for b in receiver_prefs if len(r_matches[b]) < recv_caps[b]
            },
            "rounds": raw_rev["rounds"],
            "total_proposals": raw_rev["total_proposals"],
            "proposer_total_rank": raw_rev["receiver_total_rank"],
            "receiver_total_rank": raw_rev["proposer_total_rank"],
            "proposer_avg_rank": raw_rev["receiver_avg_rank"],
            "receiver_avg_rank": raw_rev["proposer_avg_rank"],
            **ver_oriented,
        }

    prop_opt: dict[str, Any] | None = None
    recv_opt: dict[str, Any] | None = None

    if proposing_side in ("proposers", "both"):
        prop_opt = _run_gale_shapley_da(proposer_prefs, receiver_prefs, prop_caps, recv_caps)
    if proposing_side in ("receivers", "both"):
        recv_opt = _run_receiver_proposing()

    primary = prop_opt if prop_opt is not None else recv_opt
    assert primary is not None

    unique_stable: bool | None = None
    rural_hospitals_verified: bool | None = None
    if prop_opt is not None and recv_opt is not None:
        unique_stable = bool(prop_opt["proposer_matches"] == recv_opt["proposer_matches"])
        # Rural Hospitals Theorem check: every hospital/receiver fills exact same seat count in both extrema
        rural_hospitals_verified = bool(
            all(
                len(prop_opt["receiver_matches"][b]) == len(recv_opt["receiver_matches"][b])
                for b in receiver_prefs
            )
            and all(
                len(prop_opt["proposer_matches"][a]) == len(recv_opt["proposer_matches"][a])
                for a in proposer_prefs
            )
        )

    return {
        "ok": True,
        "mode": "stable_matching_gale_shapley",
        "op": "gale_shapley",
        "proposing_side": proposing_side,
        "num_proposers": len(proposer_prefs),
        "num_receivers": len(receiver_prefs),
        "proposer_capacities": prop_caps,
        "receiver_capacities": recv_caps,
        "proposer_optimal": prop_opt,
        "receiver_optimal": recv_opt,
        "unique_stable_matching": unique_stable,
        "rural_hospitals_theorem_verified": rural_hospitals_verified,
        # Surface primary matching & stability verification at top level for direct convenience
        "matching": primary["matching"],
        "proposer_matches": primary["proposer_matches"],
        "receiver_matches": primary["receiver_matches"],
        "is_stable": primary["is_stable"],
        "blocking_pair_count": primary["blocking_pair_count"],
        "blocking_pairs": primary["blocking_pairs"],
        "pairs_checked": primary["pairs_checked"],
    }


# ===========================================================================
# MODE 4: Social Choice Voting (Plurality, Borda, IRV, Condorcet/Smith,
#         Schulze Beatpath, Exact Kemeny-Young DP, Paradox & Arrow/IIA Audit)
# ===========================================================================
def _parse_voting_profile(params: dict[str, Any]) -> tuple[list[str], list[tuple[list[int], float]]]:
    """Parse candidate list and weighted ranked ballots into integer-indexed form."""
    raw_ballots = params.get("ballots", params.get("profiles", params.get("rankings")))
    if not isinstance(raw_ballots, (list, tuple)) or len(raw_ballots) < 1:
        raise ValueError("Missing non-empty 'ballots'/'profiles'/'rankings' list")
    if len(raw_ballots) > _MAX_VOTING_BALLOTS:
        raise ValueError(f"Ballot entry count {len(raw_ballots)} exceeds cap {_MAX_VOTING_BALLOTS}")

    # First pass: extract (ranking_str_list, weight)
    extracted: list[tuple[list[str], float]] = []
    seen_cands: set[str] = set()
    for idx, entry in enumerate(raw_ballots):
        if isinstance(entry, dict):
            raw_r = entry.get("ranking", entry.get("order", entry.get("ballot", entry.get("prefs"))))
            if not isinstance(raw_r, (list, tuple)):
                raise ValueError(f"Ballot entry {idx} missing 'ranking'/'order' list")
            w_raw = entry.get("count", entry.get("weight", entry.get("voters", 1)))
            weight = _as_finite_float(w_raw, f"ballots[{idx}].count")
            if weight < 0.0:
                raise ValueError(f"Ballot entry {idx} weight must be >= 0, got {weight}")
            ranking = [str(c) for c in raw_r]
        elif isinstance(entry, (list, tuple)):
            ranking = [str(c) for c in entry]
            weight = 1.0
        else:
            raise ValueError(f"Ballot entry {idx} must be a list of candidates or a {{ranking, count}} dict")
        if len(set(ranking)) != len(ranking):
            raise ValueError(f"Ballot entry {idx} contains duplicate candidates: {ranking}")
        for c in ranking:
            seen_cands.add(c)
        if weight > 0.0:
            extracted.append((ranking, weight))

    if not extracted:
        raise ValueError("Total positive ballot weight must be > 0")

    raw_cands = params.get("candidates")
    if raw_cands is not None:
        if not isinstance(raw_cands, (list, tuple)) or len(raw_cands) < 2:
            raise ValueError("'candidates' must be a list of at least 2 candidate names")
        candidates = [str(c) for c in raw_cands]
        if len(set(candidates)) != len(candidates):
            raise ValueError("'candidates' must contain unique names")
        cand_set = set(candidates)
        unknown = seen_cands - cand_set
        if unknown:
            raise ValueError(f"Ballots contain candidates not listed in 'candidates': {sorted(unknown)}")
    else:
        candidates = sorted(seen_cands)
        if len(candidates) < 2:
            raise ValueError("Voting profile requires at least 2 distinct candidates")

    if len(candidates) > _MAX_VOTING_CANDIDATES:
        raise ValueError(f"Candidate count {len(candidates)} exceeds cap {_MAX_VOTING_CANDIDATES}")

    c_to_idx = {c: i for i, c in enumerate(candidates)}
    indexed_ballots = [([c_to_idx[c] for c in r], w) for r, w in extracted]
    return candidates, indexed_ballots


def _compute_pairwise_matrix(m: int, ballots: list[tuple[list[int], float]]) -> np.ndarray:
    """Exact m x m pairwise matrix P where P[i, j] = total weight preferring i over j."""
    P = np.zeros((m, m), dtype=np.float64)
    for ranking, w in ballots:
        # Ranked candidates beat all later ranked candidates AND all unranked candidates
        ranked_set = set(ranking)
        for pos_a in range(len(ranking)):
            a = ranking[pos_a]
            for pos_b in range(pos_a + 1, len(ranking)):
                P[a, ranking[pos_b]] += w
            if len(ranked_set) < m:
                for b in range(m):
                    if b not in ranked_set:
                        P[a, b] += w
    return P


def _rule_plurality(candidates: list[str], ballots: list[tuple[list[int], float]]) -> dict[str, Any]:
    m = len(candidates)
    scores = [0.0] * m
    for ranking, w in ballots:
        if ranking:
            scores[ranking[0]] += w
    max_s = max(scores)
    winners = [candidates[i] for i in range(m) if abs(scores[i] - max_s) < 1e-10]
    order = sorted(range(m), key=lambda i: (-scores[i], candidates[i]))
    return {
        "scores": {candidates[i]: _clean_zero(scores[i]) for i in range(m)},
        "ranking": [candidates[i] for i in order],
        "winners": winners,
        "winner": winners[0],
        "is_tie": len(winners) > 1,
    }


def _rule_borda(candidates: list[str], ballots: list[tuple[list[int], float]]) -> dict[str, Any]:
    m = len(candidates)
    scores = [0.0] * m
    for ranking, w in ballots:
        for pos, c_idx in enumerate(ranking):
            scores[c_idx] += w * float(m - 1 - pos)
    max_s = max(scores)
    winners = [candidates[i] for i in range(m) if abs(scores[i] - max_s) < 1e-10]
    order = sorted(range(m), key=lambda i: (-scores[i], candidates[i]))
    return {
        "scores": {candidates[i]: _clean_zero(scores[i]) for i in range(m)},
        "ranking": [candidates[i] for i in order],
        "winners": winners,
        "winner": winners[0],
        "is_tie": len(winners) > 1,
    }


def _rule_irv(candidates: list[str], ballots: list[tuple[list[int], float]]) -> dict[str, Any]:
    """Instant-Runoff Voting (Hare) with exact round-by-round tally & elimination trace."""
    m = len(candidates)
    active: set[int] = set(range(m))
    rounds: list[dict[str, Any]] = []
    tie_occurred = False
    elim_order: list[str] = []

    while len(active) > 1:
        tallies: dict[int, float] = {i: 0.0 for i in active}
        exhausted = 0.0
        for ranking, w in ballots:
            chosen = None
            for c_idx in ranking:
                if c_idx in active:
                    chosen = c_idx
                    break
            if chosen is not None:
                tallies[chosen] += w
            else:
                exhausted += w

        active_total = sum(tallies.values())
        max_v = max(tallies.values())
        min_v = min(tallies.values())

        # Check strict majority (> 50% of active non-exhausted votes)
        maj_winners = [i for i in sorted(active) if active_total > 0.0 and tallies[i] > 0.5 * active_total + 1e-12]
        if maj_winners:
            w_idx = maj_winners[0]
            rounds.append(
                {
                    "round": len(rounds) + 1,
                    "tallies": {candidates[i]: _clean_zero(tallies[i]) for i in sorted(active)},
                    "exhausted_votes": _clean_zero(exhausted),
                    "majority_winner": candidates[w_idx],
                    "eliminated": None,
                }
            )
            others = [candidates[i] for i in sorted(active, key=lambda x: (-tallies[x], candidates[x])) if i != w_idx]
            full_ranking = [candidates[w_idx]] + others + list(reversed(elim_order))
            return {
                "winner": candidates[w_idx],
                "winners": [candidates[w_idx]],
                "is_tie": False,
                "tie_occurred_in_elimination": tie_occurred,
                "rounds": rounds,
                "elimination_order": elim_order,
                "ranking": full_ranking,
            }

        # Check exact all-way tie among all remaining active candidates
        if abs(max_v - min_v) < 1e-10:
            tied_names = [candidates[i] for i in sorted(active)]
            rounds.append(
                {
                    "round": len(rounds) + 1,
                    "tallies": {candidates[i]: _clean_zero(tallies[i]) for i in sorted(active)},
                    "exhausted_votes": _clean_zero(exhausted),
                    "majority_winner": None,
                    "eliminated": None,
                    "all_remaining_tied": tied_names,
                }
            )
            return {
                "winner": tied_names[0],
                "winners": tied_names,
                "is_tie": True,
                "tie_occurred_in_elimination": True,
                "rounds": rounds,
                "elimination_order": elim_order,
                "ranking": tied_names + list(reversed(elim_order)),
            }

        # Eliminate lowest-tally candidate (deterministic reverse-lexicographic tiebreak if tied for last)
        lowest = [i for i in sorted(active) if abs(tallies[i] - min_v) < 1e-10]
        if len(lowest) > 1:
            tie_occurred = True
        elim_idx = sorted(lowest, key=lambda i: candidates[i], reverse=True)[0]
        active.remove(elim_idx)
        elim_order.append(candidates[elim_idx])
        rounds.append(
            {
                "round": len(rounds) + 1,
                "tallies": {candidates[i]: _clean_zero(tallies[i]) for i in sorted(tallies.keys())},
                "exhausted_votes": _clean_zero(exhausted),
                "majority_winner": None,
                "eliminated": candidates[elim_idx],
                "tied_for_last": [candidates[i] for i in lowest] if len(lowest) > 1 else [],
            }
        )

    last_idx = next(iter(active))
    return {
        "winner": candidates[last_idx],
        "winners": [candidates[last_idx]],
        "is_tie": False,
        "tie_occurred_in_elimination": tie_occurred,
        "rounds": rounds,
        "elimination_order": elim_order,
        "ranking": [candidates[last_idx]] + list(reversed(elim_order)),
    }


def _find_directed_cycle(adj: list[list[int]]) -> list[int] | None:
    """Find a deterministic directed cycle in graph `adj` via 3-color DFS, or None if acyclic."""
    m = len(adj)
    color = [0] * m  # 0=unvisited, 1=visiting, 2=done
    parent = [-1] * m

    for start in range(m):
        if color[start] != 0:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        color[start] = 1
        while stack:
            u, edge_i = stack[-1]
            if edge_i < len(adj[u]):
                stack[-1] = (u, edge_i + 1)
                v = adj[u][edge_i]
                if color[v] == 0:
                    parent[v] = u
                    color[v] = 1
                    stack.append((v, 0))
                elif color[v] == 1:
                    # Reconstruct cycle v -> ... -> u -> v
                    cyc: list[int] = []
                    cur = u
                    while cur != v and cur != -1:
                        cyc.append(cur)
                        cur = parent[cur]
                    cyc.append(v)
                    cyc.reverse()
                    cyc.append(v)
                    return cyc
            else:
                color[u] = 2
                stack.pop()
    return None


def _compute_condorcet_and_smith_set(candidates: list[str], P: np.ndarray) -> dict[str, Any]:
    """Exact pairwise Condorcet winner/loser, Smith Set (Kosaraju SCC) & cycle witness."""
    m = len(candidates)
    strict_adj: list[list[int]] = [[] for _ in range(m)]
    weak_adj: list[list[int]] = [[] for _ in range(m)]
    weak_rev: list[list[int]] = [[] for _ in range(m)]
    strict_wins = [0] * m
    strict_losses = [0] * m

    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if P[i, j] > P[j, i] + 1e-10:
                strict_adj[i].append(j)
                weak_adj[i].append(j)
                weak_rev[j].append(i)
                strict_wins[i] += 1
                strict_losses[j] += 1
            elif abs(P[i, j] - P[j, i]) <= 1e-10:
                weak_adj[i].append(j)
                weak_rev[j].append(i)

    condorcet_winner = None
    for i in range(m):
        if strict_wins[i] == m - 1:
            condorcet_winner = candidates[i]
            break

    weak_condorcet_winners = [candidates[i] for i in range(m) if strict_losses[i] == 0]
    condorcet_loser = None
    for i in range(m):
        if strict_losses[i] == m - 1:
            condorcet_loser = candidates[i]
            break

    # Exact Smith Set via Kosaraju SCC on weak-dominance graph (beats-or-ties)
    visited = [False] * m
    finish_order: list[int] = []
    for start in range(m):
        if visited[start]:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        visited[start] = True
        while stack:
            u, idx = stack[-1]
            if idx < len(weak_adj[u]):
                stack[-1] = (u, idx + 1)
                v = weak_adj[u][idx]
                if not visited[v]:
                    visited[v] = True
                    stack.append((v, 0))
            else:
                finish_order.append(u)
                stack.pop()

    comp_id = [-1] * m
    comps: list[list[int]] = []
    for node in reversed(finish_order):
        if comp_id[node] != -1:
            continue
        cid = len(comps)
        comp: list[int] = []
        q = [node]
        comp_id[node] = cid
        while q:
            u = q.pop()
            comp.append(u)
            for v in weak_rev[u]:
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    q.append(v)
        comps.append(sorted(comp))

    # Source SCC (zero incoming edges from outside SCC) is the unique exact Smith Set
    in_deg = [0] * len(comps)
    for u in range(m):
        for v in weak_adj[u]:
            if comp_id[u] != comp_id[v]:
                in_deg[comp_id[v]] += 1

    source_cids = [cid for cid, d in enumerate(in_deg) if d == 0]
    smith_indices = sorted(i for cid in source_cids for i in comps[cid])
    smith_set = [candidates[i] for i in smith_indices]

    # Verify Smith Set property directly: every s in S strictly beats every t not in S
    smith_set_idx_set = set(smith_indices)
    smith_verified = all(
        P[s, t] > P[t, s] + 1e-10
        for s in smith_indices
        for t in range(m)
        if t not in smith_set_idx_set
    )

    # Detect strict majority cycle inside the Smith Set (top-cycle paradox) and anywhere in graph
    smith_sub_adj: list[list[int]] = [[] for _ in range(len(smith_indices))]
    idx_to_sub = {orig: pos for pos, orig in enumerate(smith_indices)}
    for orig in smith_indices:
        for nb in strict_adj[orig]:
            if nb in idx_to_sub:
                smith_sub_adj[idx_to_sub[orig]].append(idx_to_sub[nb])
    top_cyc_sub = _find_directed_cycle(smith_sub_adj)
    top_cycle = [candidates[smith_indices[p]] for p in top_cyc_sub] if top_cyc_sub is not None else None

    any_cyc_idx = _find_directed_cycle(strict_adj)
    any_cycle = [candidates[i] for i in any_cyc_idx] if any_cyc_idx is not None else None

    has_condorcet_cycle = any_cycle is not None
    condorcet_paradox_detected = bool(condorcet_winner is None and top_cycle is not None)

    return {
        "condorcet_winner": condorcet_winner,
        "weak_condorcet_winners": weak_condorcet_winners,
        "condorcet_loser": condorcet_loser,
        "smith_set": smith_set,
        "smith_set_verified": smith_verified,
        "has_condorcet_cycle": has_condorcet_cycle,
        "condorcet_paradox_detected": condorcet_paradox_detected,
        "top_cycle_witness": top_cycle,
        "witness_cycle": top_cycle if top_cycle is not None else any_cycle,
        "pairwise_strict_wins": {candidates[i]: strict_wins[i] for i in range(m)},
    }


def _rule_schulze(candidates: list[str], P: np.ndarray, strength_mode: str = "winning_votes") -> dict[str, Any]:
    """Exact Schulze Beatpath Method via Floyd-Warshall strongest widest-path DP."""
    m = len(candidates)
    p = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if P[i, j] > P[j, i] + 1e-10:
                if strength_mode == "margins":
                    p[i, j] = P[i, j] - P[j, i]
                else:
                    p[i, j] = P[i, j]

    # Exact Floyd-Warshall widest-path closure
    for k in range(m):
        for i in range(m):
            if i == k:
                continue
            pik = p[i, k]
            if pik <= 0.0:
                continue
            for j in range(m):
                if j == i or j == k:
                    continue
                cand = pik if pik < p[k, j] else p[k, j]
                if cand > p[i, j]:
                    p[i, j] = cand

    # Schulze strict relation: i >_S j iff p[i, j] > p[j, i]
    schulze_wins = [0] * m
    schulze_losses = [0] * m
    for i in range(m):
        for j in range(m):
            if i != j:
                if p[i, j] > p[j, i] + 1e-10:
                    schulze_wins[i] += 1
                    schulze_losses[j] += 1

    # Verify transitivity of Schulze strict relation (Schulze 2011 Theorem)
    transitive_ok = True
    for i in range(m):
        for j in range(m):
            if i != j and p[i, j] > p[j, i] + 1e-10:
                for k in range(m):
                    if k != i and k != j and p[j, k] > p[k, j] + 1e-10:
                        if not (p[i, k] > p[k, i] + 1e-10):
                            transitive_ok = False

    winners = [candidates[i] for i in range(m) if schulze_losses[i] == 0]
    order = sorted(range(m), key=lambda i: (schulze_losses[i], -schulze_wins[i], candidates[i]))

    return {
        "strength_mode": strength_mode,
        "strongest_path_matrix": [[_clean_zero(float(p[i, j])) for j in range(m)] for i in range(m)],
        "schulze_wins": {candidates[i]: schulze_wins[i] for i in range(m)},
        "winners": winners,
        "winner": winners[0],
        "is_tie": len(winners) > 1,
        "ranking": [candidates[i] for i in order],
        "transitivity_verified": transitive_ok,
    }


def _rule_kemeny_young(candidates: list[str], P: np.ndarray) -> dict[str, Any]:
    """Exact Kemeny-Young optimal consensus ranking via Held-Karp bitmask DP (up to m <= 8).

    Maximizes KemenyScore(pi) = sum_{a < b} P[pi(a), pi(b)], which is identically
    equivalent to minimizing total Kendall-tau pairwise disagreements.
    """
    m = len(candidates)
    if m > _MAX_KEMENY_CANDIDATES:
        return {
            "computed": False,
            "reason": f"Candidate count {m} exceeds exact Kemeny-Young cap {_MAX_KEMENY_CANDIDATES}",
            "winner": None,
            "winners": [],
            "optimal_rankings": [],
        }

    size = 1 << m
    full_mask = size - 1
    total_pair_weight = float(np.sum(P))  # sum_{i != j} P[i, j]

    # Precompute incremental score gain(mask, u) = sum_{s in mask} P[s, u]
    dp = np.full(size, -math.inf, dtype=np.float64)
    dp[0] = 0.0
    # Store predecessor candidates achieving optimal score at each mask (for tie reconstruction)
    preds: list[list[int]] = [[] for _ in range(size)]

    for mask in range(1, size):
        best_val = -math.inf
        best_last: list[int] = []
        # Try placing u as the last element of subset `mask`
        for u in range(m):
            bit = 1 << u
            if not (mask & bit):
                continue
            prev = mask ^ bit
            # Sum P[s, u] over s in prev
            gain = 0.0
            for s in range(m):
                if prev & (1 << s):
                    gain += float(P[s, u])
            val = float(dp[prev]) + gain
            if val > best_val + 1e-10:
                best_val = val
                best_last = [u]
            elif abs(val - best_val) <= 1e-10:
                best_last.append(u)
        dp[mask] = best_val
        preds[mask] = best_last

    best_score = float(dp[full_mask])
    min_kendall_dist = max(0.0, total_pair_weight - best_score)

    # Count total optimal rankings exactly & extract up to _MAX_KEMENY_TIED_RANKINGS deterministically
    count_memo: dict[int, int] = {0: 1}

    def _count_opt(mask: int) -> int:
        if mask in count_memo:
            return count_memo[mask]
        c_tot = sum(_count_opt(mask ^ (1 << u)) for u in preds[mask])
        count_memo[mask] = c_tot
        return c_tot

    optimal_count = _count_opt(full_mask)

    optimal_idx_rankings: list[list[int]] = []

    def _collect(mask: int, suffix_rev: list[int]) -> None:
        if len(optimal_idx_rankings) >= _MAX_KEMENY_TIED_RANKINGS:
            return
        if mask == 0:
            optimal_idx_rankings.append(list(reversed(suffix_rev)))
            return
        for u in preds[mask]:
            suffix_rev.append(u)
            _collect(mask ^ (1 << u), suffix_rev)
            suffix_rev.pop()
            if len(optimal_idx_rankings) >= _MAX_KEMENY_TIED_RANKINGS:
                return

    _collect(full_mask, [])
    optimal_idx_rankings.sort(key=lambda r: tuple(candidates[i] for i in r))

    # Independent verification of every returned optimal ranking's exact Kemeny score
    verified_all = True
    for r in optimal_idx_rankings:
        direct_score = 0.0
        for a in range(m):
            for b in range(a + 1, m):
                direct_score += float(P[r[a], r[b]])
        if abs(direct_score - best_score) > 1e-9:
            verified_all = False

    optimal_rankings = [[candidates[i] for i in r] for r in optimal_idx_rankings]
    winners_set: list[str] = []
    for r in optimal_rankings:
        if r[0] not in winners_set:
            winners_set.append(r[0])

    return {
        "computed": True,
        "optimal_score": _clean_zero(best_score),
        "min_kendall_tau_distance": _clean_zero(min_kendall_dist),
        "optimal_ranking_count": optimal_count,
        "optimal_ranking": optimal_rankings[0],
        "optimal_rankings": optimal_rankings,
        "winners": winners_set,
        "winner": winners_set[0],
        "is_tie": len(winners_set) > 1 or optimal_count > 1,
        "score_verified": verified_all,
    }


def _check_iia_violations(
    candidates: list[str],
    ballots: list[tuple[list[int], float]],
    full_winners: dict[str, tuple[str | None, bool]],
    schulze_strength: str,
) -> list[dict[str, Any]]:
    """Constructively detect verified Arrow IIA violations via single-loser elimination.

    For each voting rule R with a unique winner w on full candidate set C, drops each
    non-winning candidate z != w, restricts all ballots to C \\ {z}, re-runs R, and
    records a verified IIA violation whenever the winner changes from w to w' != w.
    """
    m = len(candidates)
    if m < 3:
        return []

    violations: list[dict[str, Any]] = []
    for drop_idx in range(m):
        drop_name = candidates[drop_idx]
        sub_cands = [candidates[i] for i in range(m) if i != drop_idx]
        old_to_new = {}
        nxt = 0
        for i in range(m):
            if i != drop_idx:
                old_to_new[i] = nxt
                nxt += 1
        sub_ballots = [([old_to_new[c] for c in r if c != drop_idx], w) for r, w in ballots]
        sub_P = _compute_pairwise_matrix(m - 1, sub_ballots)

        sub_results: dict[str, dict[str, Any]] = {
            "plurality": _rule_plurality(sub_cands, sub_ballots),
            "borda": _rule_borda(sub_cands, sub_ballots),
            "irv": _rule_irv(sub_cands, sub_ballots),
            "schulze": _rule_schulze(sub_cands, sub_P, strength_mode=schulze_strength),
        }
        if (m - 1) <= _MAX_KEMENY_CANDIDATES and "kemeny_young" in full_winners:
            sub_results["kemeny_young"] = _rule_kemeny_young(sub_cands, sub_P)

        for rule_name, (orig_w, orig_tie) in full_winners.items():
            if orig_w is None or orig_tie or drop_name == orig_w:
                continue
            sub_res = sub_results.get(rule_name)
            if not sub_res:
                continue
            sub_winners = sub_res.get("winners", [])
            sub_w = sub_res.get("winner")
            if sub_winners != [orig_w]:
                severity = "winner_reversal" if (orig_w not in sub_winners) else "unique_winner_broken_to_tie"
                violations.append(
                    {
                        "rule": rule_name,
                        "severity": severity,
                        "full_winner": orig_w,
                        "dropped_irrelevant_candidate": drop_name,
                        "reduced_winners": sub_winners,
                        "reduced_winner": sub_w,
                        "description": (
                            f"Dropping non-winner '{drop_name}' changed {rule_name} winner "
                            f"from '{orig_w}' to {sub_winners}"
                        ),
                    }
                )
    return violations


def solve_social_choice_voting(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 4: Complete Ranked-Choice Social Choice Voting & Paradox/IIA Verifier."""
    op = str(params.get("op", "full_analysis")).lower().strip()
    if op not in (
        "full_analysis",
        "voting",
        "social_choice",
        "plurality",
        "borda",
        "irv",
        "condorcet",
        "schulze",
        "kemeny_young",
    ):
        return {
            "ok": False,
            "error": (
                f"Unknown social_choice_voting op '{op}'; expected 'full_analysis' or a rule name "
                "(plurality, borda, irv, condorcet, schulze, kemeny_young)"
            ),
        }

    candidates, ballots = _parse_voting_profile(params)
    m = len(candidates)
    total_voters = float(sum(w for _, w in ballots))
    schulze_strength = str(params.get("schulze_strength", "winning_votes")).lower().strip()
    if schulze_strength not in ("winning_votes", "margins"):
        raise ValueError(f"Invalid schulze_strength '{schulze_strength}'; expected 'winning_votes' or 'margins'")

    P = _compute_pairwise_matrix(m, ballots)
    margins = P - P.T

    plurality = _rule_plurality(candidates, ballots)
    borda = _rule_borda(candidates, ballots)
    irv = _rule_irv(candidates, ballots)
    condorcet = _compute_condorcet_and_smith_set(candidates, P)
    schulze = _rule_schulze(candidates, P, strength_mode=schulze_strength)
    kemeny_young = _rule_kemeny_young(candidates, P)

    # Condorcet-criterion & Smith-criterion self-consistency checks
    cw = condorcet["condorcet_winner"]
    smith_set = set(condorcet["smith_set"])
    schulze_respects_condorcet = (cw is None) or (schulze["winners"] == [cw])
    schulze_in_smith = all(w in smith_set for w in schulze["winners"])
    kemeny_respects_condorcet = (
        True if (cw is None or not kemeny_young["computed"]) else (kemeny_young["winners"] == [cw])
    )
    kemeny_in_smith = (
        True if not kemeny_young["computed"] else all(w in smith_set for w in kemeny_young["winners"])
    )

    winners_by_rule: dict[str, str | None] = {
        "plurality": plurality["winner"],
        "borda": borda["winner"],
        "irv": irv["winner"],
        "condorcet": cw,
        "schulze": schulze["winner"],
        "kemeny_young": kemeny_young["winner"] if kemeny_young["computed"] else None,
    }
    winner_sets_by_rule: dict[str, list[str]] = {
        "plurality": plurality["winners"],
        "borda": borda["winners"],
        "irv": irv["winners"],
        "condorcet": [cw] if cw is not None else [],
        "schulze": schulze["winners"],
        "kemeny_young": kemeny_young["winners"] if kemeny_young["computed"] else [],
    }

    decisive_winners = {k: v for k, v in winners_by_rule.items() if v is not None}
    distinct_winners = sorted(set(decisive_winners.values()))
    rules_diverge = len(distinct_winners) > 1 or (cw is None)
    plurality_condorcet_divergence = bool(cw is not None and cw not in plurality["winners"])
    borda_condorcet_divergence = bool(cw is not None and cw not in borda["winners"])
    irv_condorcet_divergence = bool(cw is not None and cw not in irv["winners"])

    # Constructive Arrow IIA violation check
    check_iia = bool(params.get("check_iia", True)) and m <= 12
    full_winners_meta: dict[str, tuple[str | None, bool]] = {
        "plurality": (plurality["winner"], plurality["is_tie"]),
        "borda": (borda["winner"], borda["is_tie"]),
        "irv": (irv["winner"], irv["is_tie"]),
        "schulze": (schulze["winner"], schulze["is_tie"]),
    }
    if kemeny_young["computed"]:
        full_winners_meta["kemeny_young"] = (kemeny_young["winner"], len(kemeny_young["winners"]) > 1)

    iia_violations = (
        _check_iia_violations(candidates, ballots, full_winners_meta, schulze_strength) if check_iia else []
    )

    paradox_and_divergence_flags = {
        "condorcet_paradox_detected": condorcet["condorcet_paradox_detected"],
        "has_condorcet_cycle": condorcet["has_condorcet_cycle"],
        "witness_cycle": condorcet["witness_cycle"],
        "rules_diverge": rules_diverge,
        "distinct_winners_across_rules": distinct_winners,
        "plurality_condorcet_divergence": plurality_condorcet_divergence,
        "borda_condorcet_divergence": borda_condorcet_divergence,
        "irv_condorcet_divergence": irv_condorcet_divergence,
        "iia_violation_detected": len(iia_violations) > 0,
        "iia_violation_count": len(iia_violations),
        "iia_violations": iia_violations,
        "arrow_iia_divergence_flagged": bool(
            rules_diverge or len(iia_violations) > 0 or condorcet["condorcet_paradox_detected"]
        ),
    }

    return {
        "ok": True,
        "mode": "social_choice_voting",
        "op": op,
        "candidates": candidates,
        "num_candidates": m,
        "total_voters": _clean_zero(total_voters),
        "pairwise_matrix": [[_clean_zero(float(P[i, j])) for j in range(m)] for i in range(m)],
        "pairwise_margin_matrix": [[_clean_zero(float(margins[i, j])) for j in range(m)] for i in range(m)],
        "plurality": plurality,
        "borda": borda,
        "irv": irv,
        "condorcet": condorcet,
        "schulze": schulze,
        "kemeny_young": kemeny_young,
        "winners_by_rule": winners_by_rule,
        "winner_sets_by_rule": winner_sets_by_rule,
        "paradox_and_divergence": paradox_and_divergence_flags,
        "consistency_checks": {
            "smith_set_verified": condorcet["smith_set_verified"],
            "schulze_transitivity_verified": schulze["transitivity_verified"],
            "schulze_respects_condorcet": schulze_respects_condorcet,
            "schulze_in_smith_set": schulze_in_smith,
            "kemeny_respects_condorcet": kemeny_respects_condorcet,
            "kemeny_in_smith_set": kemeny_in_smith,
            "kemeny_score_verified": kemeny_young.get("score_verified", True),
        },
    }


# ===========================================================================
# Unified Dispatchers
# ===========================================================================
def tool_game_theory_mechanism_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed finite JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "nash_and_minimax_games":
            return _to_json_safe(solve_nash_and_minimax_games(params))
        if m == "auctions_vcg_and_shapley":
            return _to_json_safe(solve_auctions_vcg_and_shapley(params))
        if m == "stable_matching_gale_shapley":
            return _to_json_safe(solve_stable_matching_gale_shapley(params))
        if m == "social_choice_voting":
            return _to_json_safe(solve_social_choice_voting(params))
        return {
            "ok": False,
            "error": (
                f"Unknown game_theory_mechanism_oracle mode '{mode}'; expected one of: "
                "nash_and_minimax_games, auctions_vcg_and_shapley, "
                "stable_matching_gale_shapley, social_choice_voting"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_game_theory_mechanism_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_game_theory_mechanism_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


__all__ = [
    "GAME_THEORY_MECHANISM_TOOL_SCHEMA",
    "tool_game_theory_mechanism_oracle",
    "run_game_theory_mechanism_oracle",
    "solve_nash_and_minimax_games",
    "solve_auctions_vcg_and_shapley",
    "solve_stable_matching_gale_shapley",
    "solve_social_choice_voting",
]
