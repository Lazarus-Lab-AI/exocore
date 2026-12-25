#!/usr/bin/env python3
"""Tool #16: Deterministic Formal Proof, Induction, SAT & Dimensional-Analysis Invariant Engine.

100% deterministic, zero-fabrication, zero host-process `eval()` formal verification engine
(pure Python stdlib with optional NumPy root-seeding for high-degree exact rational SOS):

Modes:
  1. `sat_and_resolution_cert`:
     - Pure-Python CDCL SAT solver (2-watched literals, unit propagation, iterated level-0
       pure-literal elimination, 1-UIP conflict analysis, VSIDS activity & phase saving,
       strict variable/clause/conflict/decision/timeout caps so it never hangs).
     - Returns verified satisfying assignment OR `UNSAT` accompanied by a pruned, machine-
       checkable binary resolution proof certificate.
     - Zero-trust Resolution Proof Certificate Verifier `verify_resolution_proof(clauses, proof_steps)`
       validating every derived clause is an exact binary resolution step ending in `[]`.
  2. `symbolic_induction_and_sos`:
     - Exact rational arithmetic (`fractions.Fraction`) and quadratic field extensions
       Q(sqrt(D)) via a zero-`eval()` safe AST compiler (works with pure stdlib, zero SymPy
       dependency).
     - Mathematical induction prover for closed-form sums (checking base cases n_0, n_0+1 and
       exact symbolic difference F(n+1) - F(n) - step(n) == 0), linear recurrences (including
       Fibonacci Binet formula in Q(sqrt(5)), recurrence sum identities, and polynomial
       recurrence identities such as Cassini's identity), and multivariate polynomial/rational
       identities.
     - Exact univariate polynomial non-negativity prover (p(x) >= lower_bound for all real x)
       via square-free decomposition + exact Sturm real-root counting + exact rational Sum-of-
       Squares (SOS) decomposition certificate (verified by exact polynomial expansion) OR an
       exact rational counterexample x* where p(x*) < lower_bound.
  3. `dimensional_buckingham_pi`:
     - Complete 7-base-unit SI dimensional algebra [M, L, T, I, Theta, N, J] with 70+ physical
       quantities & fundamental constants plus custom exponent vectors.
     - Zero-`eval()` AST dimensional homogeneity checker for candidate physical equations
       (catches mismatched sums, non-dimensionless exponents or transcendental arguments, and
       LHS/RHS mismatches).
     - Exact integer nullspace basis via rational RREF to derive Buckingham-Pi dimensionless
       groups (e.g., Reynolds number, pendulum period, Magnetic Reynolds, Alfven Mach, Plasma
       Beta) with exact D * v == 0 verification.
  4. `hoare_contract_checker`:
     - Executes a Python function in a hardened isolated subprocess (`-B -P -s`, stripped env,
       timeout, `RLIMIT_CPU`, `RLIMIT_FSIZE=0`, AST static guard, allowlisted pure builtins)
       against explicit precondition, postcondition, and invariant predicates using
       deterministic edge-case + seeded property-based fuzzing (`int`, `float`, `bool`, `str`,
       `list[T]`).
     - Returns a shrunk minimal concrete counterexample on violation OR a non-vacuous
       bounded-model-check certificate with exact test counts and deterministic SHA-256 receipt.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from fractions import Fraction
from functools import reduce
from typing import Any


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
FORMAL_PROOF_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "formal_proof_and_invariant_engine",
        "description": (
            "100% deterministic, zero-fabrication Formal Proof, Induction, SAT & Dimensional-Analysis "
            "Invariant Engine (zero host eval()). Modes: "
            "`sat_and_resolution_cert` (pure-Python CDCL SAT solver with unit propagation, "
            "pure-literal elimination, strict resource caps, automatic UNSAT binary resolution "
            "proof emission, and zero-trust verify_resolution_proof checker), "
            "`symbolic_induction_and_sos` (exact Fraction / Q(sqrt(D)) mathematical induction "
            "for closed-form sums, linear recurrences including Fibonacci/Binet/Cassini, "
            "polynomial/rational identities, and exact rational Sum-of-Squares non-negativity "
            "certificates or exact rational counterexamples), "
            "`dimensional_buckingham_pi` (7-base-unit SI dimensional algebra [M,L,T,I,Theta,N,J], "
            "formula dimensional homogeneity verifier, and exact integer-nullspace Buckingham-Pi "
            "dimensionless group derivation), "
            "`hoare_contract_checker` (hardened isolated `-B -P -s` subprocess Hoare contract "
            "verifier with deterministic edge-case + property fuzzing, minimal counterexample "
            "shrinking, and SHA-256 bounded-model-check receipts)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "sat_and_resolution_cert",
                        "symbolic_induction_and_sos",
                        "dimensional_buckingham_pi",
                        "hoare_contract_checker",
                    ],
                    "description": "Formal verification engine mode.",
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
# Shared Validation, Hashing & JSON Helpers
# ---------------------------------------------------------------------------
def _to_json_safe(obj: Any) -> Any:
    """Recursively convert Fractions and containers into JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Fraction):
        return str(obj.numerator) if obj.denominator == 1 else f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
        return obj
    return str(obj)


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(_to_json_safe(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be an integer")
        return int(s, 10)
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return x


def _as_fraction(val: Any, name: str = "value") -> Fraction:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a rational number, not {type(val).__name__}")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be a non-empty rational string")
        return Fraction(s)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Parameter '{name}' must be finite")
        return Fraction(str(val))
    raise ValueError(f"Parameter '{name}' cannot be converted to exact Fraction: {val!r}")


def _fmt_frac(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // math.gcd(abs(a), abs(b))


def _gcd_list(vals: list[int]) -> int:
    g = 0
    for v in vals:
        g = math.gcd(g, abs(v))
    return g


# ===========================================================================
# MODE 1: SAT SOLVER (CDCL + UNIT PROP + PURE LITERAL) & RESOLUTION VERIFIER
# ===========================================================================
SAT_HARD_MAX_VARS = 2000
SAT_HARD_MAX_CLAUSES = 20000
SAT_HARD_MAX_CONFLICTS = 200000
SAT_HARD_MAX_DECISIONS = 500000
SAT_HARD_MAX_TIMEOUT_SEC = 15.0
SAT_HARD_MAX_PROOF_STEPS = 50000


def parse_dimacs_cnf(text: str) -> list[list[int]]:
    """Parse a standard DIMACS CNF string into a list of integer literal clauses."""
    clauses: list[list[int]] = []
    current: list[int] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c") or line.startswith("p") or line.startswith("%"):
            if line.startswith("%"):
                break
            continue
        for tok in line.split():
            lit = int(tok, 10)
            if lit == 0:
                clauses.append(current)
                current = []
            else:
                current.append(lit)
    if current:
        clauses.append(current)
    return clauses


def _validate_clauses(clauses: Any, max_vars: int, max_clauses: int) -> tuple[list[list[int]], set[int]]:
    if not isinstance(clauses, list):
        raise ValueError("`clauses` must be a list of clauses (each a list of non-zero ints)")
    if len(clauses) > max_clauses:
        raise ValueError(f"Clause count {len(clauses)} exceeds hard cap {max_clauses}")
    clean: list[list[int]] = []
    all_vars: set[int] = set()
    for idx, cl in enumerate(clauses):
        if not isinstance(cl, (list, tuple)):
            raise ValueError(f"Clause {idx} must be a list of non-zero integers")
        c_list: list[int] = []
        for lit in cl:
            lv = _as_strict_int(lit, f"clauses[{idx}]")
            if lv == 0:
                raise ValueError(f"Clause {idx} contains invalid literal 0")
            c_list.append(lv)
            all_vars.add(abs(lv))
        clean.append(c_list)
    if len(all_vars) > max_vars:
        raise ValueError(f"Variable count {len(all_vars)} exceeds hard cap {max_vars}")
    return clean, all_vars


def verify_resolution_proof(
    clauses: list[list[int]],
    proof_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Zero-trust binary resolution proof certificate verifier.

    Clauses 0..m-1 are the input CNF clauses. Each step in `proof_steps` derives
    clause index m + step_idx (or explicit monotonic `id` matching m + step_idx) from
    exactly two earlier parent clauses `parents: [p1, p2]` via exact binary resolution
    on a single complementary variable `pivot` (inferred uniquely if omitted).
    Returns valid=True iff every step is an exact binary resolution AND the empty
    clause [] is derived (at the final step, or already present in input `clauses`
    when `proof_steps` is empty).
    """
    try:
        clean_clauses, _ = _validate_clauses(clauses, SAT_HARD_MAX_VARS, SAT_HARD_MAX_CLAUSES)
    except Exception as exc:
        return {
            "ok": False,
            "valid": False,
            "derived_empty_clause": False,
            "steps_checked": 0,
            "failure_step": None,
            "failure_reason": f"Invalid input clauses: {exc}",
        }

    if not isinstance(proof_steps, list):
        return {
            "ok": False,
            "valid": False,
            "derived_empty_clause": False,
            "steps_checked": 0,
            "failure_step": None,
            "failure_reason": "`proof_steps` must be a list of resolution step dicts",
        }

    if len(proof_steps) > SAT_HARD_MAX_PROOF_STEPS:
        return {
            "ok": False,
            "valid": False,
            "derived_empty_clause": False,
            "steps_checked": 0,
            "failure_step": None,
            "failure_reason": f"proof_steps length {len(proof_steps)} exceeds cap {SAT_HARD_MAX_PROOF_STEPS}",
        }

    clause_db: list[frozenset[int]] = [frozenset(c) for c in clean_clauses]
    m = len(clause_db)

    if len(proof_steps) == 0:
        has_empty = any(len(c) == 0 for c in clause_db)
        if has_empty:
            return {
                "ok": True,
                "valid": True,
                "derived_empty_clause": True,
                "steps_checked": 0,
                "failure_step": None,
                "failure_reason": None,
                "certificate_sha256": _canonical_sha256({"clauses": clean_clauses, "proof_steps": []}),
            }
        return {
            "ok": True,
            "valid": False,
            "derived_empty_clause": False,
            "steps_checked": 0,
            "failure_step": None,
            "failure_reason": "Empty proof_steps provided, but empty clause [] is not in input clauses",
        }

    canonical_steps: list[dict[str, Any]] = []
    for step_idx, step in enumerate(proof_steps):
        expected_id = m + step_idx
        if not isinstance(step, dict):
            return {
                "ok": True,
                "valid": False,
                "derived_empty_clause": False,
                "steps_checked": step_idx,
                "failure_step": step_idx,
                "failure_reason": f"Step {step_idx} must be a dict",
            }
        if "id" in step and step["id"] is not None:
            try:
                claimed_id = _as_strict_int(step["id"], f"proof_steps[{step_idx}].id")
            except ValueError as exc:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": str(exc),
                }
            if claimed_id != expected_id:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": f"Step {step_idx} id={claimed_id} does not match expected sequential id {expected_id}",
                }

        # Extract parent indices
        if "parents" in step:
            parents_raw = step["parents"]
            if not isinstance(parents_raw, (list, tuple)) or len(parents_raw) != 2:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": f"Step {step_idx} `parents` must contain exactly 2 parent clause indices",
                }
            p1_raw, p2_raw = parents_raw[0], parents_raw[1]
        elif "c1" in step and "c2" in step:
            p1_raw, p2_raw = step["c1"], step["c2"]
        else:
            return {
                "ok": True,
                "valid": False,
                "derived_empty_clause": False,
                "steps_checked": step_idx,
                "failure_step": step_idx,
                "failure_reason": f"Step {step_idx} missing `parents: [p1, p2]`",
            }

        try:
            p1 = _as_strict_int(p1_raw, f"step[{step_idx}].parents[0]")
            p2 = _as_strict_int(p2_raw, f"step[{step_idx}].parents[1]")
        except ValueError as exc:
            return {
                "ok": True,
                "valid": False,
                "derived_empty_clause": False,
                "steps_checked": step_idx,
                "failure_step": step_idx,
                "failure_reason": str(exc),
            }

        if not (0 <= p1 < expected_id and 0 <= p2 < expected_id):
            return {
                "ok": True,
                "valid": False,
                "derived_empty_clause": False,
                "steps_checked": step_idx,
                "failure_step": step_idx,
                "failure_reason": (
                    f"Step {step_idx} parent index out of range: parents=[{p1}, {p2}], "
                    f"must satisfy 0 <= parent < {expected_id}"
                ),
            }

        if "clause" not in step or not isinstance(step["clause"], (list, tuple)):
            return {
                "ok": True,
                "valid": False,
                "derived_empty_clause": False,
                "steps_checked": step_idx,
                "failure_step": step_idx,
                "failure_reason": f"Step {step_idx} missing valid `clause` list",
            }

        claimed_lits: set[int] = set()
        for lit in step["clause"]:
            try:
                lv = _as_strict_int(lit, f"step[{step_idx}].clause")
            except ValueError as exc:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": str(exc),
                }
            if lv == 0:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": f"Step {step_idx} claimed clause contains invalid literal 0",
                }
            claimed_lits.add(lv)

        c1 = clause_db[p1]
        c2 = clause_db[p2]

        # Find complementary variables across c1 and c2
        comp_vars: set[int] = set()
        for lit in c1:
            if -lit in c2:
                comp_vars.add(abs(lit))

        if "pivot" in step and step["pivot"] is not None:
            try:
                pivot = _as_strict_int(step["pivot"], f"step[{step_idx}].pivot")
            except ValueError as exc:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": str(exc),
                }
            if pivot <= 0:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": f"Step {step_idx} pivot must be a positive variable integer, got {pivot}",
                }
            if pivot not in comp_vars:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": (
                        f"Step {step_idx} pivot {pivot} is not complementary between "
                        f"clause {p1}={sorted(c1)} and clause {p2}={sorted(c2)}"
                    ),
                }
        else:
            if len(comp_vars) != 1:
                return {
                    "ok": True,
                    "valid": False,
                    "derived_empty_clause": False,
                    "steps_checked": step_idx,
                    "failure_step": step_idx,
                    "failure_reason": (
                        f"Step {step_idx} expected exactly 1 complementary pivot between "
                        f"clause {p1} and clause {p2}, found {sorted(comp_vars)}"
                    ),
                }
            pivot = next(iter(comp_vars))

        # Exact binary resolution on pivot
        if pivot in c1 and -pivot in c2:
            expected_resolvent = (c1 - {pivot}) | (c2 - {-pivot})
        elif -pivot in c1 and pivot in c2:
            expected_resolvent = (c1 - {-pivot}) | (c2 - {pivot})
        else:
            return {
                "ok": True,
                "valid": False,
                "derived_empty_clause": False,
                "steps_checked": step_idx,
                "failure_step": step_idx,
                "failure_reason": f"Step {step_idx} pivot {pivot} polarity mismatch",
            }

        if frozenset(claimed_lits) != expected_resolvent:
            return {
                "ok": True,
                "valid": False,
                "derived_empty_clause": False,
                "steps_checked": step_idx,
                "failure_step": step_idx,
                "failure_reason": (
                    f"Step {step_idx} resolvent mismatch on pivot {pivot}: "
                    f"claimed {sorted(claimed_lits, key=lambda x: (abs(x), x))}, "
                    f"expected {sorted(expected_resolvent, key=lambda x: (abs(x), x))}"
                ),
            }

        clause_db.append(expected_resolvent)
        canonical_steps.append(
            {
                "id": expected_id,
                "parents": [p1, p2],
                "pivot": pivot,
                "clause": sorted(expected_resolvent, key=lambda x: (abs(x), x)),
            }
        )

    final_clause = clause_db[-1]
    if len(final_clause) != 0:
        return {
            "ok": True,
            "valid": False,
            "derived_empty_clause": False,
            "steps_checked": len(proof_steps),
            "failure_step": len(proof_steps) - 1,
            "failure_reason": f"Final derived clause is not empty: {sorted(final_clause)}",
        }

    return {
        "ok": True,
        "valid": True,
        "derived_empty_clause": True,
        "steps_checked": len(proof_steps),
        "failure_step": None,
        "failure_reason": None,
        "certificate_sha256": _canonical_sha256(
            {"clauses": clean_clauses, "proof_steps": canonical_steps}
        ),
    }


class _CDCLSolver:
    """Deterministic CDCL SAT solver with 2-watched literals, pure-literal elimination,
    1-UIP conflict analysis, VSIDS activity heuristic, and exact resolution proof trace."""

    def __init__(
        self,
        clauses: list[list[int]],
        all_vars: set[int],
        *,
        max_conflicts: int = 50000,
        max_decisions: int = 100000,
        timeout_sec: float = 5.0,
        use_pure_literal: bool = True,
        emit_proof: bool = True,
    ) -> None:
        self.orig_clauses = clauses
        self.all_vars = sorted(all_vars)
        self.max_conflicts = max_conflicts
        self.max_decisions = max_decisions
        self.timeout_sec = timeout_sec
        self.use_pure_literal = use_pure_literal
        self.emit_proof = emit_proof

        # Proof database: 0..m-1 are original clauses
        self.m = len(clauses)
        self.proof_clauses: list[frozenset[int]] = [frozenset(c) for c in clauses]
        self.proof_origins: list[tuple[int, int, int] | None] = [None] * self.m

        # Assignment state
        self.val: dict[int, bool] = {}
        self.level: dict[int, int] = {}
        self.reason: dict[int, int | None] = {}
        self.trail: list[int] = []
        self.trail_lim: list[int] = []
        self.qhead: int = 0

        # Active clause storage & 2-watched literals
        self.clause_lits: dict[int, list[int]] = {}
        self.watches: dict[int, list[int]] = {}
        self.active_cids: list[int] = []

        # Pure-literal eliminated assignments
        self.pure_assignments: dict[int, bool] = {}

        # VSIDS activity & phase saving
        self.activity: dict[int, float] = {v: 0.0 for v in self.all_vars}
        self.var_inc: float = 1.0
        self.saved_phase: dict[int, bool] = {}

        # Stats
        self.conflicts = 0
        self.decisions = 0
        self.propagations = 0
        self.learned_clauses = 0
        self.pure_literals_eliminated = 0
        self.start_time = time.monotonic()

    def _lit_val(self, lit: int) -> bool | None:
        v = abs(lit)
        if v not in self.val:
            return None
        return self.val[v] if lit > 0 else (not self.val[v])

    def _current_level(self) -> int:
        return len(self.trail_lim)

    def _enqueue(self, lit: int, reason_cid: int | None) -> bool:
        lv = self._lit_val(lit)
        if lv is not None:
            return lv
        v = abs(lit)
        self.val[v] = lit > 0
        self.level[v] = self._current_level()
        self.reason[v] = reason_cid
        self.trail.append(lit)
        return True

    def _attach_clause(self, cid: int, lits: list[int]) -> None:
        self.clause_lits[cid] = lits
        self.active_cids.append(cid)
        if len(lits) >= 2:
            self.watches.setdefault(lits[0], []).append(cid)
            self.watches.setdefault(lits[1], []).append(cid)

    def _propagate(self) -> int | None:
        """2-watched-literal unit propagation. Returns conflicting cid or None."""
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            self.propagations += 1
            false_lit = -p
            wlist = self.watches.get(false_lit)
            if not wlist:
                continue
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                c = self.clause_lits[cid]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                if self._lit_val(c[0]) is True:
                    i += 1
                    continue
                found = False
                for k in range(2, len(c)):
                    if self._lit_val(c[k]) is not False:
                        c[1], c[k] = c[k], c[1]
                        self.watches.setdefault(c[1], []).append(cid)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                if self._lit_val(c[0]) is False:
                    return cid
                # Unit propagation on c[0]
                self._enqueue(c[0], cid)
                i += 1
        return None

    def _backjump(self, target_level: int) -> None:
        if self._current_level() <= target_level:
            return
        cut = self.trail_lim[target_level]
        while len(self.trail) > cut:
            lit = self.trail.pop()
            v = abs(lit)
            self.saved_phase[v] = lit > 0
            del self.val[v]
            del self.level[v]
            del self.reason[v]
        del self.trail_lim[target_level:]
        self.qhead = len(self.trail)

    def _bump_var(self, v: int) -> None:
        self.activity[v] = self.activity.get(v, 0.0) + self.var_inc
        if self.activity[v] > 1e100:
            for k in self.activity:
                self.activity[k] *= 1e-100
            self.var_inc *= 1e-100

    def _decay_vars(self) -> None:
        self.var_inc /= 0.95

    def _record_resolution(self, cid_a: int, cid_b: int, pivot: int, resolvent: frozenset[int]) -> int:
        new_cid = len(self.proof_clauses)
        self.proof_clauses.append(resolvent)
        self.proof_origins.append((cid_a, cid_b, pivot))
        return new_cid

    def _resolve_level0_conflict(self, conflict_cid: int) -> int:
        """Resolve a level-0 conflict down to the exact empty clause []."""
        cur_cid = conflict_cid
        cur_set = set(self.proof_clauses[conflict_cid])
        # Walk backwards on level-0 trail resolving every falsified literal
        idx = len(self.trail) - 1
        while cur_set and idx >= 0:
            lit = self.trail[idx]
            idx -= 1
            if -lit in cur_set:
                v = abs(lit)
                ant_cid = self.reason[v]
                if ant_cid is None:
                    raise RuntimeError(f"Level-0 literal {lit} unexpectedly missing reason clause")
                ant_set = self.proof_clauses[ant_cid]
                new_set = (cur_set - {-lit}) | (ant_set - {lit})
                cur_cid = self._record_resolution(cur_cid, ant_cid, v, frozenset(new_set))
                cur_set = set(new_set)
        if cur_set:
            raise RuntimeError(f"Level-0 conflict resolution did not reach empty clause: {cur_set}")
        return cur_cid

    def _analyze_conflict(self, conflict_cid: int) -> tuple[int, list[int], int]:
        """1-UIP conflict analysis with exact binary resolution logging.

        Returns (learned_cid, ordered_learned_lits, backjump_level).
        """
        cur_lvl = self._current_level()
        cur_cid = conflict_cid
        cur_set = set(self.proof_clauses[conflict_cid])
        for lit in cur_set:
            self._bump_var(abs(lit))

        def count_at_cur_lvl() -> int:
            return sum(1 for l in cur_set if self.level.get(abs(l), -1) == cur_lvl)

        idx = len(self.trail) - 1
        while count_at_cur_lvl() > 1:
            while idx >= 0 and (-self.trail[idx]) not in cur_set:
                idx -= 1
            if idx < 0:
                raise RuntimeError("Trail exhausted before reaching 1-UIP")
            lit = self.trail[idx]
            idx -= 1
            v = abs(lit)
            ant_cid = self.reason[v]
            if ant_cid is None:
                raise RuntimeError(f"Decision literal {lit} hit while count_at_cur_lvl > 1")
            ant_set = self.proof_clauses[ant_cid]
            for al in ant_set:
                self._bump_var(abs(al))
            new_set = (cur_set - {-lit}) | (ant_set - {lit})
            cur_cid = self._record_resolution(cur_cid, ant_cid, v, frozenset(new_set))
            cur_set = set(new_set)

        self._decay_vars()

        # Put unique current-level literal at index 0, highest lower-level literal at index 1
        uip_lit: int | None = None
        others: list[int] = []
        for l in cur_set:
            if self.level.get(abs(l), 0) == cur_lvl:
                uip_lit = l
            else:
                others.append(l)
        if uip_lit is None:
            raise RuntimeError("1-UIP literal missing after conflict analysis")
        others.sort(key=lambda l: (-self.level.get(abs(l), 0), abs(l), l))
        backjump_level = self.level[abs(others[0])] if others else 0
        ordered = [uip_lit] + others
        return cur_cid, ordered, backjump_level

    def _extract_pruned_proof(self, empty_cid: int) -> list[dict[str, Any]]:
        """Backwards-prune proof graph from `empty_cid` and emit compact sequential steps."""
        if empty_cid < self.m:
            return []
        needed: set[int] = set()
        stack = [empty_cid]
        while stack:
            cid = stack.pop()
            if cid < self.m or cid in needed:
                continue
            needed.add(cid)
            origin = self.proof_origins[cid]
            if origin is not None:
                p1, p2, _ = origin
                if p1 >= self.m:
                    stack.append(p1)
                if p2 >= self.m:
                    stack.append(p2)

        ordered_cids = sorted(needed)
        if len(ordered_cids) > SAT_HARD_MAX_PROOF_STEPS:
            return []
        remap: dict[int, int] = {i: i for i in range(self.m)}
        steps: list[dict[str, Any]] = []
        for idx, old_cid in enumerate(ordered_cids):
            new_id = self.m + idx
            remap[old_cid] = new_id
            origin = self.proof_origins[old_cid]
            assert origin is not None
            p1, p2, pivot = origin
            steps.append(
                {
                    "id": new_id,
                    "parents": [remap[p1], remap[p2]],
                    "pivot": pivot,
                    "clause": sorted(self.proof_clauses[old_cid], key=lambda x: (abs(x), x)),
                }
            )
        return steps

    def _eliminate_level0_pure_literals(self, candidates: list[tuple[int, list[int]]]) -> list[tuple[int, list[int]]]:
        """Iterated pure-literal elimination at decision level 0 on non-satisfied clauses."""
        active = list(candidates)
        while True:
            # Filter already-satisfied clauses under level-0 units
            unsat_active: list[tuple[int, list[int]]] = []
            pos_vars: set[int] = set()
            neg_vars: set[int] = set()
            for cid, lits in active:
                if any(self._lit_val(l) is True for l in lits):
                    continue
                unsat_active.append((cid, lits))
                for l in lits:
                    if self._lit_val(l) is None:
                        if l > 0:
                            pos_vars.add(l)
                        else:
                            neg_vars.add(-l)
            pure_pos = pos_vars - neg_vars
            pure_neg = neg_vars - pos_vars
            if not pure_pos and not pure_neg:
                return unsat_active
            for v in sorted(pure_pos):
                self.pure_assignments[v] = True
                self.pure_literals_eliminated += 1
            for v in sorted(pure_neg):
                self.pure_assignments[v] = False
                self.pure_literals_eliminated += 1
            pure_true_lits = set(pure_pos) | {-v for v in pure_neg}
            active = [(cid, lits) for cid, lits in unsat_active if not any(l in pure_true_lits for l in lits)]

    def _pick_branch_var(self, active_vars: list[int]) -> int | None:
        best_v: int | None = None
        best_act = -1.0
        for v in active_vars:
            if v not in self.val:
                act = self.activity.get(v, 0.0)
                if best_v is None or act > best_act or (act == best_act and v < best_v):
                    best_v = v
                    best_act = act
        return best_v

    def _build_full_model(self) -> dict[int, bool]:
        model: dict[int, bool] = {}
        for v in self.all_vars:
            if v in self.val:
                model[v] = self.val[v]
            elif v in self.pure_assignments:
                model[v] = self.pure_assignments[v]
            else:
                model[v] = False
        return model

    def _verify_model(self, model: dict[int, bool]) -> bool:
        for cl in self.orig_clauses:
            if not any((model.get(abs(l), False) if l > 0 else (not model.get(abs(l), False))) for l in cl):
                return False
        return True

    def _make_unsat_result(self, empty_cid: int) -> dict[str, Any]:
        proof_steps: list[dict[str, Any]] = []
        proof_verified = False
        proof_cert_sha256: str | None = None
        if self.emit_proof:
            proof_steps = self._extract_pruned_proof(empty_cid)
            if proof_steps or empty_cid < self.m:
                ver = verify_resolution_proof(self.orig_clauses, proof_steps)
                proof_verified = bool(ver.get("valid"))
                proof_cert_sha256 = ver.get("certificate_sha256")
        return {
            "ok": True,
            "status": "UNSAT",
            "satisfiable": False,
            "assignment": None,
            "resolution_proof": proof_steps if self.emit_proof else None,
            "proof_step_count": len(proof_steps),
            "proof_verified": proof_verified,
            "certificate_sha256": proof_cert_sha256,
            "stats": {
                "variables": len(self.all_vars),
                "clauses": self.m,
                "conflicts": self.conflicts,
                "decisions": self.decisions,
                "propagations": self.propagations,
                "learned_clauses": self.learned_clauses,
                "pure_literals_eliminated": self.pure_literals_eliminated,
            },
        }

    def solve(self) -> dict[str, Any]:
        if self.m == 0:
            return {
                "ok": True,
                "status": "SAT",
                "satisfiable": True,
                "assignment": {},
                "assignment_verified": True,
                "stats": {
                    "variables": 0,
                    "clauses": 0,
                    "conflicts": 0,
                    "decisions": 0,
                    "propagations": 0,
                    "learned_clauses": 0,
                    "pure_literals_eliminated": 0,
                },
            }

        # Step 1: Scan input clauses for empty clauses, tautologies, units, and non-units
        non_taut_clauses: list[tuple[int, list[int]]] = []
        for cid, cl_set in enumerate(self.proof_clauses):
            if len(cl_set) == 0:
                return self._make_unsat_result(cid)
            if any(-l in cl_set for l in cl_set):
                continue  # tautology
            lits = sorted(cl_set, key=lambda x: (abs(x), x))
            for l in lits:
                self.activity[abs(l)] = self.activity.get(abs(l), 0.0) + 1.0
            non_taut_clauses.append((cid, lits))

        # Enqueue original unit clauses at level 0
        non_unit_candidates: list[tuple[int, list[int]]] = []
        for cid, lits in non_taut_clauses:
            if len(lits) == 1:
                if not self._enqueue(lits[0], cid):
                    empty_cid = self._resolve_level0_conflict(cid)
                    return self._make_unsat_result(empty_cid)
            else:
                non_unit_candidates.append((cid, lits))

        # Propagate level-0 units via a temporary pass before pure-literal elimination
        # (attach all non-unit clauses first to catch immediate level-0 unit chains)
        changed = True
        while changed:
            changed = False
            for cid, lits in non_unit_candidates:
                if any(self._lit_val(l) is True for l in lits):
                    continue
                unassigned = [l for l in lits if self._lit_val(l) is None]
                if len(unassigned) == 0:
                    empty_cid = self._resolve_level0_conflict(cid)
                    return self._make_unsat_result(empty_cid)
                if len(unassigned) == 1:
                    if not self._enqueue(unassigned[0], cid):
                        empty_cid = self._resolve_level0_conflict(cid)
                        return self._make_unsat_result(empty_cid)
                    changed = True

        # Step 2: Iterated level-0 pure-literal elimination
        if self.use_pure_literal:
            remaining = self._eliminate_level0_pure_literals(non_unit_candidates)
        else:
            remaining = [
                (cid, lits)
                for cid, lits in non_unit_candidates
                if not any(self._lit_val(l) is True for l in lits)
            ]

        # Attach remaining active clauses to 2-watched literals (put unassigned literals at [0],[1])
        active_var_set: set[int] = set()
        for cid, lits in remaining:
            if any(self._lit_val(l) is True for l in lits):
                continue
            unassigned = [l for l in lits if self._lit_val(l) is None]
            falsified = [l for l in lits if self._lit_val(l) is False]
            if len(unassigned) == 0:
                empty_cid = self._resolve_level0_conflict(cid)
                return self._make_unsat_result(empty_cid)
            if len(unassigned) == 1:
                if not self._enqueue(unassigned[0], cid):
                    empty_cid = self._resolve_level0_conflict(cid)
                    return self._make_unsat_result(empty_cid)
                continue
            ordered = unassigned + falsified
            self._attach_clause(cid, ordered)
            for l in unassigned:
                active_var_set.add(abs(l))

        active_vars = sorted(active_var_set)

        # Step 3: Main CDCL search loop
        while True:
            conflict_cid = self._propagate()
            if conflict_cid is not None:
                self.conflicts += 1
                if self._current_level() == 0:
                    empty_cid = self._resolve_level0_conflict(conflict_cid)
                    return self._make_unsat_result(empty_cid)
                if self.conflicts >= self.max_conflicts:
                    return {
                        "ok": True,
                        "status": "UNKNOWN",
                        "satisfiable": None,
                        "reason": f"conflict_cap_exceeded ({self.max_conflicts})",
                        "stats": {
                            "conflicts": self.conflicts,
                            "decisions": self.decisions,
                            "propagations": self.propagations,
                            "learned_clauses": self.learned_clauses,
                            "pure_literals_eliminated": self.pure_literals_eliminated,
                        },
                    }
                if (time.monotonic() - self.start_time) > self.timeout_sec:
                    return {
                        "ok": True,
                        "status": "UNKNOWN",
                        "satisfiable": None,
                        "reason": f"timeout_exceeded ({self.timeout_sec}s)",
                        "stats": {
                            "conflicts": self.conflicts,
                            "decisions": self.decisions,
                            "propagations": self.propagations,
                            "learned_clauses": self.learned_clauses,
                            "pure_literals_eliminated": self.pure_literals_eliminated,
                        },
                    }
                learned_cid, learned_lits, bj_level = self._analyze_conflict(conflict_cid)
                self.learned_clauses += 1
                self._backjump(bj_level)
                if len(learned_lits) >= 2:
                    self._attach_clause(learned_cid, learned_lits)
                ok_enq = self._enqueue(learned_lits[0], learned_cid)
                if not ok_enq:
                    empty_cid = self._resolve_level0_conflict(learned_cid)
                    return self._make_unsat_result(empty_cid)
            else:
                v = self._pick_branch_var(active_vars)
                if v is None:
                    model = self._build_full_model()
                    verified = self._verify_model(model)
                    if not verified:
                        raise RuntimeError("Internal solver error: generated model failed verification")
                    return {
                        "ok": True,
                        "status": "SAT",
                        "satisfiable": True,
                        "assignment": {str(k): val for k, val in sorted(model.items())},
                        "assignment_int_keys": model,
                        "assignment_verified": True,
                        "stats": {
                            "variables": len(self.all_vars),
                            "clauses": self.m,
                            "conflicts": self.conflicts,
                            "decisions": self.decisions,
                            "propagations": self.propagations,
                            "learned_clauses": self.learned_clauses,
                            "pure_literals_eliminated": self.pure_literals_eliminated,
                        },
                    }
                self.decisions += 1
                if self.decisions >= self.max_decisions:
                    return {
                        "ok": True,
                        "status": "UNKNOWN",
                        "satisfiable": None,
                        "reason": f"decision_cap_exceeded ({self.max_decisions})",
                        "stats": {
                            "conflicts": self.conflicts,
                            "decisions": self.decisions,
                            "propagations": self.propagations,
                            "learned_clauses": self.learned_clauses,
                            "pure_literals_eliminated": self.pure_literals_eliminated,
                        },
                    }
                if (time.monotonic() - self.start_time) > self.timeout_sec:
                    return {
                        "ok": True,
                        "status": "UNKNOWN",
                        "satisfiable": None,
                        "reason": f"timeout_exceeded ({self.timeout_sec}s)",
                        "stats": {
                            "conflicts": self.conflicts,
                            "decisions": self.decisions,
                            "propagations": self.propagations,
                            "learned_clauses": self.learned_clauses,
                            "pure_literals_eliminated": self.pure_literals_eliminated,
                        },
                    }
                self.trail_lim.append(len(self.trail))
                polarity = self.saved_phase.get(v, True)
                self._enqueue(v if polarity else -v, None)


def solve_sat_and_resolution_cert(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1 dispatcher: SAT solving (CDCL) and zero-trust resolution proof verification."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        op = "verify_resolution" if "proof_steps" in params else "solve"

    if "dimacs" in params and "clauses" not in params:
        clauses_raw = parse_dimacs_cnf(str(params["dimacs"]))
    else:
        clauses_raw = params.get("clauses")
        if clauses_raw is None:
            return {"ok": False, "error": "Provide `clauses` (list[list[int]]) or `dimacs` CNF string"}

    if op in ("verify_resolution", "verify_proof", "verify"):
        proof_steps = params.get("proof_steps")
        if proof_steps is None:
            return {"ok": False, "error": "`proof_steps` is required for verify_resolution"}
        res = verify_resolution_proof(clauses_raw, proof_steps)
        res["mode"] = "sat_and_resolution_cert"
        res["op"] = "verify_resolution"
        return res

    if op in ("solve", "solve_and_verify"):
        max_vars = min(_as_strict_int(params.get("max_vars", 500), "max_vars"), SAT_HARD_MAX_VARS)
        max_clauses = min(_as_strict_int(params.get("max_clauses", 5000), "max_clauses"), SAT_HARD_MAX_CLAUSES)
        max_conflicts = min(_as_strict_int(params.get("max_conflicts", 50000), "max_conflicts"), SAT_HARD_MAX_CONFLICTS)
        max_decisions = min(_as_strict_int(params.get("max_decisions", 100000), "max_decisions"), SAT_HARD_MAX_DECISIONS)
        timeout_sec = min(max(_as_finite_float(params.get("timeout_sec", 5.0), "timeout_sec"), 0.05), SAT_HARD_MAX_TIMEOUT_SEC)
        use_pure_literal = bool(params.get("use_pure_literal", True))
        emit_proof = bool(params.get("emit_proof", True))

        clean_clauses, all_vars = _validate_clauses(clauses_raw, max_vars, max_clauses)
        solver = _CDCLSolver(
            clean_clauses,
            all_vars,
            max_conflicts=max_conflicts,
            max_decisions=max_decisions,
            timeout_sec=timeout_sec,
            use_pure_literal=use_pure_literal,
            emit_proof=emit_proof,
        )
        res = solver.solve()
        res["mode"] = "sat_and_resolution_cert"
        res["op"] = "solve"
        if res.get("status") == "SAT" and "var_names" in params and isinstance(params["var_names"], (list, dict)):
            int_model = res.get("assignment_int_keys") or {}
            vn = params["var_names"]
            if isinstance(vn, list):
                res["named_assignment"] = {
                    str(name): bool(int_model.get(i + 1, False)) for i, name in enumerate(vn)
                }
            elif isinstance(vn, dict):
                res["named_assignment"] = {
                    str(name): bool(int_model.get(_as_strict_int(vid, "var_names"), False))
                    for vid, name in vn.items()
                }
        res.pop("assignment_int_keys", None)
        return res

    return {
        "ok": False,
        "error": f"Unknown sat_and_resolution_cert op '{op}'; expected 'solve' or 'verify_resolution'",
    }


# ===========================================================================
# MODE 2: SYMBOLIC INDUCTION, RECURRENCES & EXACT RATIONAL SOS PROVER
# ===========================================================================
def _squarefree_decompose_int(n: int) -> tuple[int, int]:
    """Decompose positive integer n = s^2 * d where d >= 1 is square-free. Returns (s, d)."""
    if n <= 0:
        raise ValueError(f"Expected positive integer for sqrt, got {n}")
    s = 1
    d = n
    f = 2
    while f * f <= d:
        while d % (f * f) == 0:
            s *= f
            d //= f * f
        f += 1 if f == 2 else 2
    return s, d


class QExt:
    """Exact element a + b*sqrt(D) in the quadratic field Q(sqrt(D)), D >= 1 square-free."""

    __slots__ = ("a", "b", "D")

    def __init__(self, a: Fraction | int, b: Fraction | int = 0, D: int = 1) -> None:
        fa = a if isinstance(a, Fraction) else Fraction(a)
        fb = b if isinstance(b, Fraction) else Fraction(b)
        if D == 1:
            self.a = fa + fb
            self.b = Fraction(0)
            self.D = 1
        elif fb == 0:
            self.a = fa
            self.b = Fraction(0)
            self.D = 1
        else:
            self.a = fa
            self.b = fb
            self.D = D

    @staticmethod
    def sqrt_rational(val: Fraction) -> QExt:
        if val < 0:
            raise ValueError(f"Cannot take real square root of negative rational {val}")
        if val == 0:
            return QExt(0)
        # sqrt(p/q) = sqrt(p*q) / q
        p, q = val.numerator, val.denominator
        s, d = _squarefree_decompose_int(p * q)
        if d == 1:
            return QExt(Fraction(s, q))
        return QExt(0, Fraction(s, q), d)

    def _compat_D(self, other: QExt) -> int:
        if self.D == 1:
            return other.D
        if other.D == 1 or self.D == other.D:
            return self.D
        raise ValueError(
            f"Incompatible quadratic radicals sqrt({self.D}) and sqrt({other.D}) in single Q(sqrt(D)) field"
        )

    def is_zero(self) -> bool:
        return self.a == 0 and self.b == 0

    def is_rational(self) -> bool:
        return self.b == 0

    def as_fraction(self) -> Fraction:
        if self.b != 0:
            raise ValueError(f"Value {self} is irrational")
        return self.a

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)):
            other = QExt(other)
        if not isinstance(other, QExt):
            return False
        return self.a == other.a and self.b == other.b and self.D == other.D

    def __hash__(self) -> int:
        return hash((self.a, self.b, self.D))

    def __neg__(self) -> QExt:
        return QExt(-self.a, -self.b, self.D)

    def __add__(self, other: QExt | int | Fraction) -> QExt:
        o = other if isinstance(other, QExt) else QExt(other)
        d = self._compat_D(o)
        return QExt(self.a + o.a, self.b + o.b, d)

    def __sub__(self, other: QExt | int | Fraction) -> QExt:
        o = other if isinstance(other, QExt) else QExt(other)
        d = self._compat_D(o)
        return QExt(self.a - o.a, self.b - o.b, d)

    def __mul__(self, other: QExt | int | Fraction) -> QExt:
        o = other if isinstance(other, QExt) else QExt(other)
        d = self._compat_D(o)
        return QExt(self.a * o.a + self.b * o.b * d, self.a * o.b + self.b * o.a, d)

    def __truediv__(self, other: QExt | int | Fraction) -> QExt:
        o = other if isinstance(other, QExt) else QExt(other)
        if o.is_zero():
            raise ZeroDivisionError("Division by zero in Q(sqrt(D))")
        d = self._compat_D(o)
        denom = o.a * o.a - o.b * o.b * d
        if denom == 0:
            raise ZeroDivisionError("Zero norm in Q(sqrt(D))")
        inv = QExt(o.a / denom, -o.b / denom, d)
        return self * inv

    def __pow__(self, exp: int) -> QExt:
        if not isinstance(exp, int):
            raise ValueError("Exponent in Q(sqrt(D)) must be an integer")
        if exp == 0:
            return QExt(1)
        if exp < 0:
            return (QExt(1) / self) ** (-exp)
        res = QExt(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def canonical_key(self) -> str:
        if self.b == 0:
            return _fmt_frac(self.a)
        return f"({_fmt_frac(self.a)}+({_fmt_frac(self.b)})*sqrt({self.D}))"

    def __str__(self) -> str:
        if self.b == 0:
            return _fmt_frac(self.a)
        if self.a == 0:
            if self.b == 1:
                return f"sqrt({self.D})"
            if self.b == -1:
                return f"-sqrt({self.D})"
            return f"({_fmt_frac(self.b)})*sqrt({self.D})"
        sign = "+" if self.b > 0 else "-"
        b_abs = abs(self.b)
        b_str = f"sqrt({self.D})" if b_abs == 1 else f"({_fmt_frac(b_abs)})*sqrt({self.D})"
        return f"({_fmt_frac(self.a)} {sign} {b_str})"


Monomial = tuple[tuple[str, int], ...]
ONE_MONO: Monomial = ()


def _mul_mono(m1: Monomial, m2: Monomial) -> Monomial:
    if not m1:
        return m2
    if not m2:
        return m1
    acc: dict[str, int] = dict(m1)
    for k, e in m2:
        acc[k] = acc.get(k, 0) + e
    return tuple(sorted((k, e) for k, e in acc.items() if e != 0))


class MultiPoly:
    """Exact multivariate polynomial over QExt."""

    __slots__ = ("terms",)

    def __init__(self, terms: dict[Monomial, QExt] | None = None) -> None:
        clean: dict[Monomial, QExt] = {}
        if terms:
            for m, c in terms.items():
                qc = c if isinstance(c, QExt) else QExt(c)
                if not qc.is_zero():
                    clean[m] = qc
        self.terms = clean

    @staticmethod
    def const(val: QExt | Fraction | int) -> MultiPoly:
        q = val if isinstance(val, QExt) else QExt(val)
        return MultiPoly({ONE_MONO: q}) if not q.is_zero() else MultiPoly()

    @staticmethod
    def var(name: str) -> MultiPoly:
        return MultiPoly({((name, 1),): QExt(1)})

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def is_const(self) -> bool:
        return len(self.terms) == 0 or (len(self.terms) == 1 and ONE_MONO in self.terms)

    def const_val(self) -> QExt:
        if not self.is_const():
            raise ValueError("Polynomial is not constant")
        return self.terms.get(ONE_MONO, QExt(0))

    def variables(self) -> set[str]:
        vs: set[str] = set()
        for m in self.terms:
            for k, _ in m:
                vs.add(k)
        return vs

    def __neg__(self) -> MultiPoly:
        return MultiPoly({m: -c for m, c in self.terms.items()})

    def __add__(self, other: MultiPoly) -> MultiPoly:
        out = dict(self.terms)
        for m, c in other.terms.items():
            nv = out[m] + c if m in out else c
            if nv.is_zero():
                out.pop(m, None)
            else:
                out[m] = nv
        return MultiPoly(out)

    def __sub__(self, other: MultiPoly) -> MultiPoly:
        return self + (-other)

    def __mul__(self, other: MultiPoly) -> MultiPoly:
        if self.is_zero() or other.is_zero():
            return MultiPoly()
        out: dict[Monomial, QExt] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                mm = _mul_mono(m1, m2)
                prod = c1 * c2
                nv = out[mm] + prod if mm in out else prod
                if nv.is_zero():
                    out.pop(mm, None)
                else:
                    out[mm] = nv
        return MultiPoly(out)

    def scale(self, scalar: QExt) -> MultiPoly:
        if scalar.is_zero():
            return MultiPoly()
        return MultiPoly({m: c * scalar for m, c in self.terms.items()})

    def __pow__(self, exp: int) -> MultiPoly:
        if not isinstance(exp, int) or exp < 0:
            raise ValueError(f"Polynomial power must be non-negative int, got {exp}")
        if exp > 30:
            raise ValueError(f"Polynomial power {exp} exceeds safety cap 30")
        res = MultiPoly.const(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def substitute(self, mapping: dict[str, MultiPoly]) -> MultiPoly:
        acc = MultiPoly()
        for mono, coeff in self.terms.items():
            term = MultiPoly.const(coeff)
            for v, e in mono:
                sub = mapping.get(v)
                if sub is None:
                    term = term * MultiPoly({((v, e),): QExt(1)})
                else:
                    term = term * (sub ** e)
            acc = acc + term
        return acc

    def eval_at(self, env: dict[str, QExt]) -> QExt:
        total = QExt(0)
        for mono, coeff in self.terms.items():
            val = coeff
            for v, e in mono:
                if v not in env:
                    raise ValueError(f"Unbound variable '{v}' during evaluation")
                val = val * (env[v] ** e)
            total = total + val
        return total

    def to_univariate_fractions(self, var_name: str) -> list[Fraction]:
        """Extract exact Fraction coefficient list [c_0, c_1, ..., c_d] for univariate polynomial."""
        max_deg = 0
        coeffs: dict[int, Fraction] = {}
        for mono, c in self.terms.items():
            if not c.is_rational():
                raise ValueError(f"Non-rational coefficient {c} in univariate rational polynomial")
            if len(mono) == 0:
                deg = 0
            elif len(mono) == 1 and mono[0][0] == var_name:
                deg = mono[0][1]
            else:
                extra = [k for k, _ in mono if k != var_name]
                raise ValueError(f"Expected univariate polynomial in '{var_name}', found variables {extra}")
            coeffs[deg] = coeffs.get(deg, Fraction(0)) + c.as_fraction()
            if deg > max_deg:
                max_deg = deg
        out = [coeffs.get(i, Fraction(0)) for i in range(max_deg + 1)]
        return _upoly_trim(out)

    def __str__(self) -> str:
        if self.is_zero():
            return "0"
        ordered = sorted(
            self.terms.items(),
            key=lambda kv: (-sum(e for _, e in kv[0]), kv[0]),
        )
        parts: list[str] = []
        for mono, coeff in ordered:
            m_str = "*".join(f"{v}^{e}" if e != 1 else v for v, e in mono)
            if not m_str:
                parts.append(str(coeff))
            elif coeff == QExt(1):
                parts.append(m_str)
            elif coeff == QExt(-1):
                parts.append(f"-{m_str}")
            else:
                parts.append(f"({coeff})*{m_str}")
        return " + ".join(parts).replace("+ -", "- ")


class RatFunc:
    """Exact rational function num / den over MultiPoly."""

    __slots__ = ("num", "den")

    def __init__(self, num: MultiPoly, den: MultiPoly | None = None) -> None:
        self.num = num
        self.den = MultiPoly.const(1) if den is None else den
        if self.den.is_zero():
            raise ZeroDivisionError("Zero denominator in rational function")
        if self.num.is_zero():
            self.den = MultiPoly.const(1)
        elif self.den.is_const():
            inv = QExt(1) / self.den.const_val()
            self.num = self.num.scale(inv)
            self.den = MultiPoly.const(1)

    @staticmethod
    def const(val: QExt | Fraction | int) -> RatFunc:
        return RatFunc(MultiPoly.const(val))

    @staticmethod
    def var(name: str) -> RatFunc:
        return RatFunc(MultiPoly.var(name))

    def is_zero(self) -> bool:
        return self.num.is_zero()

    def is_const(self) -> bool:
        return self.num.is_const() and self.den.is_const()

    def const_val(self) -> QExt:
        if not self.is_const():
            raise ValueError("Rational function is not constant")
        return self.num.const_val() / self.den.const_val()

    def __neg__(self) -> RatFunc:
        return RatFunc(-self.num, self.den)

    def __add__(self, other: RatFunc) -> RatFunc:
        if self.den.terms == other.den.terms:
            return RatFunc(self.num + other.num, self.den)
        return RatFunc(self.num * other.den + other.num * self.den, self.den * other.den)

    def __sub__(self, other: RatFunc) -> RatFunc:
        return self + (-other)

    def __mul__(self, other: RatFunc) -> RatFunc:
        return RatFunc(self.num * other.num, self.den * other.den)

    def __truediv__(self, other: RatFunc) -> RatFunc:
        if other.is_zero():
            raise ZeroDivisionError("Division by zero rational function")
        return RatFunc(self.num * other.den, self.den * other.num)

    def __pow__(self, exp: int) -> RatFunc:
        if not isinstance(exp, int):
            raise ValueError("Exponent must be an integer")
        if exp == 0:
            return RatFunc.const(1)
        if exp < 0:
            if self.is_zero():
                raise ZeroDivisionError("Negative power of zero")
            return RatFunc(self.den ** (-exp), self.num ** (-exp))
        return RatFunc(self.num ** exp, self.den ** exp)

    def substitute(self, mapping: dict[str, MultiPoly]) -> RatFunc:
        return RatFunc(self.num.substitute(mapping), self.den.substitute(mapping))

    def eval_at(self, env: dict[str, QExt]) -> QExt:
        dv = self.den.eval_at(env)
        if dv.is_zero():
            raise ZeroDivisionError("Denominator vanished at evaluation point")
        return self.num.eval_at(env) / dv

    def __str__(self) -> str:
        if self.den.is_const() and self.den.const_val() == QExt(1):
            return str(self.num)
        return f"({self.num}) / ({self.den})"


class _ExpRegistry:
    """Tracks symbolic exponentials b^n so shifting n -> n+m and concrete evaluation are 100% exact."""

    def __init__(self) -> None:
        self.key_to_var: dict[str, str] = {}
        self.var_to_base: dict[str, QExt] = {}

    def register(self, base: QExt) -> str:
        k = base.canonical_key()
        if k not in self.key_to_var:
            vname = f"__EXP_{len(self.key_to_var)}__"
            self.key_to_var[k] = vname
            self.var_to_base[vname] = base
        return self.key_to_var[k]


def _normalize_math_expr(expr: str) -> str:
    """Convert '^' to '**' in math expressions safely (no bitwise XOR in symbolic algebra)."""
    return expr.strip().replace("^", "**")


def _extract_linear_in_var(rf: RatFunc, var_name: str) -> tuple[int, int] | None:
    """If `rf` is an integer linear expression c*var_name + d, return (c, d); else None."""
    if not rf.den.is_const() or rf.den.const_val() != QExt(1):
        return None
    c_val = Fraction(0)
    d_val = Fraction(0)
    for mono, coeff in rf.num.terms.items():
        if not coeff.is_rational():
            return None
        if len(mono) == 0:
            d_val += coeff.as_fraction()
        elif len(mono) == 1 and mono[0] == (var_name, 1):
            c_val += coeff.as_fraction()
        else:
            return None
    if c_val.denominator != 1 or d_val.denominator != 1:
        return None
    return int(c_val.numerator), int(d_val.numerator)


def _parse_symbolic_expr(
    expr_str: str,
    *,
    index_var: str = "n",
    exp_registry: _ExpRegistry | None = None,
    seq_resolver: Any = None,
    allowed_seq_names: set[str] | None = None,
) -> RatFunc:
    """Zero-`eval()` AST compiler turning a mathematical string into an exact RatFunc over Q(sqrt(D))."""
    cleaned = _normalize_math_expr(expr_str)
    if not cleaned:
        raise ValueError("Expression string cannot be empty")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in expression '{expr_str}': {exc}") from exc

    reg = exp_registry if exp_registry is not None else _ExpRegistry()
    seq_names = allowed_seq_names or set()

    def compile_node(node: ast.AST) -> RatFunc:
        if isinstance(node, ast.Expression):
            return compile_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Boolean literals are not allowed in symbolic math expressions")
            if isinstance(node.value, int):
                return RatFunc.const(QExt(node.value))
            if isinstance(node.value, float):
                return RatFunc.const(QExt(_as_fraction(node.value)))
            raise ValueError(f"Unsupported constant {node.value!r}")
        if isinstance(node, ast.Name):
            return RatFunc.var(node.id)
        if isinstance(node, ast.UnaryOp):
            operand = compile_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary operator {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = compile_node(node.left)
            right = compile_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                if right.is_const():
                    rv = right.const_val()
                    if not rv.is_rational():
                        raise ValueError("Irrational exponent is not supported")
                    frac = rv.as_fraction()
                    if frac.denominator == 1:
                        return left ** int(frac.numerator)
                    if frac == Fraction(1, 2) and left.is_const() and left.const_val().is_rational():
                        return RatFunc.const(QExt.sqrt_rational(left.const_val().as_fraction()))
                    raise ValueError(f"Non-integer exponent {frac} only supported for rational sqrt")
                # Check exponential of constant base: base ** (c * index_var + d)
                if left.is_const():
                    lin = _extract_linear_in_var(right, index_var)
                    if lin is not None:
                        c_lin, d_lin = lin
                        base = left.const_val()
                        if c_lin == 0:
                            return RatFunc.const(base ** d_lin)
                        if base == QExt(1):
                            return RatFunc.const(1)
                        if base.is_zero():
                            raise ValueError("0**n exponential form is ambiguous for general n")
                        eff_base = base ** c_lin
                        scale = base ** d_lin
                        if eff_base == QExt(1):
                            return RatFunc.const(scale)
                        vname = reg.register(eff_base)
                        return RatFunc.const(scale) * RatFunc.var(vname)
                raise ValueError(f"Unsupported symbolic exponent in expression '{expr_str}'")
            raise ValueError(f"Unsupported binary operator {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("Only simple named function calls without keyword args are allowed")
            fname = node.func.id
            if fname == "sqrt":
                if len(node.args) != 1:
                    raise ValueError("sqrt() takes exactly 1 argument")
                arg = compile_node(node.args[0])
                if not arg.is_const() or not arg.const_val().is_rational():
                    raise ValueError("sqrt() argument must be a non-negative rational constant")
                return RatFunc.const(QExt.sqrt_rational(arg.const_val().as_fraction()))
            if fname == "Fraction":
                if len(node.args) == 2:
                    a1 = compile_node(node.args[0])
                    a2 = compile_node(node.args[1])
                    return a1 / a2
                if len(node.args) == 1:
                    return compile_node(node.args[0])
                raise ValueError("Fraction() takes 1 or 2 arguments")
            if fname in seq_names and seq_resolver is not None:
                if len(node.args) != 1:
                    raise ValueError(f"Sequence {fname}(...) takes exactly 1 index argument")
                idx_expr = compile_node(node.args[0])
                lin = _extract_linear_in_var(idx_expr, index_var)
                if lin is None or lin[0] != 1:
                    raise ValueError(
                        f"Sequence call {fname}(...) must have index of form '{index_var} + offset'"
                    )
                return seq_resolver(fname, lin[1])
            raise ValueError(f"Disallowed function call '{fname}' in symbolic math expression")
        raise ValueError(f"Disallowed AST node {type(node).__name__} in symbolic math expression")

    return compile_node(tree)


def _shift_ratfunc(rf: RatFunc, var_name: str, delta: int, reg: _ExpRegistry) -> RatFunc:
    """Exact substitution var_name -> var_name + delta, updating registered exponentials b^n -> b^delta * b^n."""
    mapping: dict[str, MultiPoly] = {
        var_name: MultiPoly.var(var_name) + MultiPoly.const(delta),
    }
    for vname, base in reg.var_to_base.items():
        mapping[vname] = MultiPoly.var(vname).scale(base ** delta)
    return rf.substitute(mapping)


def _eval_ratfunc_at_int(rf: RatFunc, var_name: str, n_val: int, reg: _ExpRegistry) -> QExt:
    env: dict[str, QExt] = {var_name: QExt(n_val)}
    for vname, base in reg.var_to_base.items():
        env[vname] = base ** n_val
    return rf.eval_at(env)


# --- Univariate exact Fraction polynomial algebra & Sturm/SOS ---
def _upoly_trim(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out if out else [Fraction(0)]


def _upoly_deg(p: list[Fraction]) -> int:
    pt = _upoly_trim(p)
    if len(pt) == 1 and pt[0] == 0:
        return -1
    return len(pt) - 1


def _upoly_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0))
        for i in range(n)
    ]
    return _upoly_trim(out)


def _upoly_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0))
        for i in range(n)
    ]
    return _upoly_trim(out)


def _upoly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if _upoly_deg(a) < 0 or _upoly_deg(b) < 0:
        return [Fraction(0)]
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb != 0:
                out[i + j] += ca * cb
    return _upoly_trim(out)


def _upoly_scale(a: list[Fraction], c: Fraction) -> list[Fraction]:
    if c == 0:
        return [Fraction(0)]
    return _upoly_trim([x * c for x in a])


def _upoly_monic(a: list[Fraction]) -> list[Fraction]:
    at = _upoly_trim(a)
    if _upoly_deg(at) < 0:
        return [Fraction(0)]
    lc = at[-1]
    return [x / lc for x in at]


def _upoly_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    bt = _upoly_trim(b)
    db = _upoly_deg(bt)
    if db < 0:
        raise ZeroDivisionError("Polynomial division by zero")
    rem = list(_upoly_trim(a))
    da = _upoly_deg(rem)
    if da < db:
        return [Fraction(0)], rem
    quot = [Fraction(0)] * (da - db + 1)
    lcb = bt[-1]
    for i in range(da - db, -1, -1):
        if len(rem) > i + db:
            c = rem[i + db] / lcb
            quot[i] = c
            if c != 0:
                for j in range(db + 1):
                    rem[i + j] -= c * bt[j]
    return _upoly_trim(quot), _upoly_trim(rem)


def _upoly_gcd(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    x = _upoly_trim(a)
    y = _upoly_trim(b)
    while _upoly_deg(y) >= 0:
        _, r = _upoly_divmod(x, y)
        x, y = y, r
    return _upoly_monic(x)


def _upoly_deriv(a: list[Fraction]) -> list[Fraction]:
    at = _upoly_trim(a)
    if len(at) <= 1:
        return [Fraction(0)]
    return _upoly_trim([at[i] * i for i in range(1, len(at))])


def _upoly_eval(a: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(a):
        acc = acc * x + c
    return acc


def _upoly_str(a: list[Fraction], var: str = "x") -> str:
    at = _upoly_trim(a)
    if _upoly_deg(at) < 0:
        return "0"
    parts: list[str] = []
    for deg in range(len(at) - 1, -1, -1):
        c = at[deg]
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        ca = abs(c)
        if deg == 0:
            term = _fmt_frac(ca)
        elif deg == 1:
            term = var if ca == 1 else f"({_fmt_frac(ca)})*{var}" if ca.denominator != 1 else f"{ca.numerator}*{var}"
        else:
            term = (
                f"{var}^{deg}"
                if ca == 1
                else f"({_fmt_frac(ca)})*{var}^{deg}" if ca.denominator != 1 else f"{ca.numerator}*{var}^{deg}"
            )
        if not parts:
            parts.append(f"-{term}" if sign == "-" else term)
        else:
            parts.append(f" {sign} {term}")
    return "".join(parts)


def _upoly_squarefree_split(p: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    """Split non-zero p(x) = S(x)^2 * q_sf(x) where q_sf is square-free (only odd-multiplicity roots)."""
    pt = _upoly_trim(p)
    lc = pt[-1]
    f = _upoly_monic(pt)
    if _upoly_deg(f) <= 1:
        return [Fraction(1)], pt

    # Standard square-free factorization: f = prod_{i>=1} a_i^i
    # Using Yun/elementary repeated gcd
    g = _upoly_gcd(f, _upoly_deriv(f))
    w, _ = _upoly_divmod(f, g)
    s_poly = [Fraction(1)]
    odd_poly = [Fraction(1)]
    mult = 1
    while _upoly_deg(w) > 0:
        y = _upoly_gcd(w, g)
        z, _ = _upoly_divmod(w, y)  # exact multiplicity `mult` factor
        if _upoly_deg(z) > 0:
            for _ in range(mult // 2):
                s_poly = _upoly_mul(s_poly, z)
            if mult % 2 == 1:
                odd_poly = _upoly_mul(odd_poly, z)
        w = y
        g, _ = _upoly_divmod(g, y)
        mult += 1

    # Verify exact identity S^2 * lc * odd_poly == p
    q_sf = _upoly_scale(odd_poly, lc)
    check = _upoly_mul(_upoly_mul(s_poly, s_poly), q_sf)
    if check != pt:
        # Fallback: no splitting (keep S=1, q_sf=p)
        return [Fraction(1)], pt
    return s_poly, q_sf


def _sturm_sequence(p: list[Fraction]) -> list[list[Fraction]]:
    """Build exact Sturm sequence for square-free polynomial p over Q."""
    seq = [_upoly_trim(p)]
    dp = _upoly_deriv(p)
    if _upoly_deg(dp) < 0:
        return seq
    seq.append(dp)
    while _upoly_deg(seq[-1]) > 0:
        _, r = _upoly_divmod(seq[-2], seq[-1])
        if _upoly_deg(r) < 0:
            break
        neg_r = [-c for c in r]
        # Scale by positive constant to keep Fraction sizes compact without changing signs!
        den_lcm = reduce(_lcm, [c.denominator for c in neg_r if c != 0], 1)
        int_coeffs = [int((c * den_lcm).numerator) for c in neg_r]
        g = _gcd_list(int_coeffs)
        if g > 1:
            int_coeffs = [c // g for c in int_coeffs]
        seq.append([Fraction(c, 1) for c in int_coeffs])
    return seq


def _sign_variations(signs: list[int]) -> int:
    nz = [s for s in signs if s != 0]
    return sum(1 for i in range(len(nz) - 1) if nz[i] * nz[i + 1] < 0)


def _sturm_variations_at(seq: list[list[Fraction]], x: Fraction) -> int:
    signs: list[int] = []
    for poly in seq:
        v = _upoly_eval(poly, x)
        signs.append(1 if v > 0 else (-1 if v < 0 else 0))
    return _sign_variations(signs)


def _sturm_total_real_roots(p: list[Fraction]) -> int:
    """Exact number of distinct real roots of square-free polynomial p via Sturm's theorem."""
    seq = _sturm_sequence(p)
    signs_neg_inf: list[int] = []
    signs_pos_inf: list[int] = []
    for poly in seq:
        deg = _upoly_deg(poly)
        if deg < 0:
            continue
        lc_sign = 1 if poly[-1] > 0 else -1
        signs_pos_inf.append(lc_sign)
        signs_neg_inf.append(lc_sign if deg % 2 == 0 else -lc_sign)
    return _sign_variations(signs_neg_inf) - _sign_variations(signs_pos_inf)


def _cauchy_root_bound(p: list[Fraction]) -> Fraction:
    pt = _upoly_trim(p)
    lc = abs(pt[-1])
    if len(pt) <= 1:
        return Fraction(1)
    max_ratio = max(abs(c) / lc for c in pt[:-1])
    return Fraction(1) + max_ratio


def _find_exact_negative_counterexample(
    full_poly: list[Fraction],
    sf_poly: list[Fraction],
) -> Fraction:
    """Find an exact rational x* where full_poly(x*) < 0 (guaranteed when sf_poly has real roots)."""
    # 1. Try clean small rationals first
    candidates: list[Fraction] = [Fraction(0)]
    for k in range(1, 21):
        candidates.append(Fraction(k))
        candidates.append(Fraction(-k))
    for k in range(1, 21, 2):
        candidates.append(Fraction(k, 2))
        candidates.append(Fraction(-k, 2))
    for x in candidates:
        if _upoly_eval(full_poly, x) < 0:
            return x

    # 2. Sturm bisection on [-R, R] to isolate a simple root of sf_poly and step to negative side
    r_bound = Fraction(math.ceil(_cauchy_root_bound(sf_poly)) + 1)
    seq = _sturm_sequence(sf_poly)
    lo, hi = -r_bound, r_bound
    for _ in range(120):
        mid = (lo + hi) / 2
        if _upoly_eval(full_poly, mid) < 0:
            return mid
        if _upoly_eval(full_poly, lo) < 0:
            return lo
        if _upoly_eval(full_poly, hi) < 0:
            return hi
        v_lo = _sturm_variations_at(seq, lo)
        v_mid = _sturm_variations_at(seq, mid)
        v_hi = _sturm_variations_at(seq, hi)
        left_roots = v_lo - v_mid
        right_roots = v_mid - v_hi
        # Check if mid itself is a root of sf_poly
        if _upoly_eval(sf_poly, mid) == 0:
            eps = (hi - lo) / 8
            for probe in (mid - eps, mid + eps):
                if _upoly_eval(full_poly, probe) < 0:
                    return probe
            # Shrink around mid
            lo, hi = mid - eps, mid + eps
            continue
        if left_roots > 0 and right_roots == 0:
            hi = mid
        elif right_roots > 0 and left_roots == 0:
            lo = mid
        elif left_roots == 1:
            hi = mid
        elif right_roots == 1:
            lo = mid
        elif left_roots > 0:
            hi = mid
        else:
            lo = mid
    raise RuntimeError("Failed to isolate rational negative point despite Sturm root count > 0")


def _rational_ldlt(mat: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[Fraction]] | None:
    """Exact rational LDL^T decomposition of symmetric matrix `mat` (returns None if not PSD)."""
    n = len(mat)
    L = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        s = mat[j][j] - sum(L[j][k] * L[j][k] * D[k] for k in range(j))
        if s < 0:
            return None
        D[j] = s
        if s == 0:
            for i in range(j + 1, n):
                rem = mat[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))
                if rem != 0:
                    return None
                L[i][j] = Fraction(0)
        else:
            for i in range(j + 1, n):
                num = mat[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))
                L[i][j] = num / s
    return L, D


def _sos_from_gram(gram: list[list[Fraction]]) -> list[tuple[Fraction, list[Fraction]]] | None:
    """Extract exact rational SOS terms [(w_j, q_j_coeffs), ...] from a PSD Gram matrix."""
    res = _rational_ldlt(gram)
    if res is None:
        return None
    L, D = res
    n = len(D)
    terms: list[tuple[Fraction, list[Fraction]]] = []
    # M = L * diag(D) * L^T => v^T M v = sum_k D[k] * (sum_i L[i][k] * x^i)^2
    for k in range(n):
        if D[k] > 0:
            q_coeffs = _upoly_trim([L[i][k] for i in range(n)])
            terms.append((D[k], q_coeffs))
    return terms


def _verify_sos_exact(
    target_poly: list[Fraction],
    sos_terms: list[tuple[Fraction, list[Fraction]]],
) -> bool:
    """Zero-trust exact algebraic check: sum_j w_j * q_j(x)^2 == target_poly(x) and w_j > 0."""
    acc = [Fraction(0)]
    for w, q in sos_terms:
        if w <= 0:
            return False
        acc = _upoly_add(acc, _upoly_scale(_upoly_mul(q, q), w))
    return _upoly_trim(acc) == _upoly_trim(target_poly)


def _construct_sos_for_positive_even(p: list[Fraction]) -> list[tuple[Fraction, list[Fraction]]]:
    """Construct exact rational SOS for strictly positive even-degree polynomial p(x) > 0."""
    pt = _upoly_trim(p)
    deg = _upoly_deg(pt)
    if deg == 0:
        return [(pt[0], [Fraction(1)])] if pt[0] > 0 else []
    if deg == 2:
        c0, b, a = pt[0], pt[1], pt[2]
        rem = c0 - (b * b) / (4 * a)
        terms: list[tuple[Fraction, list[Fraction]]] = [(a, [b / (2 * a), Fraction(1)])]
        if rem > 0:
            terms.append((rem, [Fraction(1)]))
        return terms

    # Fast clean exact path for quartic (deg == 4) via 1-parameter Gram family Q(lam)
    if deg == 4:
        a0, a1, a2, a3, a4 = pt
        # Complete square on (a4*x^2 + (a3/2)*x + gamma)^2 / a4
        # Remainder quadratic: (a2 - a3^2/(4a4) - 2*gamma)*x^2 + (a1 - a3*gamma/a4)*x + (a0 - gamma^2/a4)
        gamma_candidates: list[Fraction] = [
            (a2 - (a3 * a3) / (4 * a4)) / 2,
            Fraction(0),
            a2 / 2,
            a2 / 4,
            a2 / 6,
            (a2 - (a3 * a3) / (4 * a4)) / 4,
        ]
        if a3 != 0:
            gamma_candidates.append(a1 * a4 / a3)
        # Also test small rational grid around the depressed center
        g_center = (a2 - (a3 * a3) / (4 * a4)) / 2
        for num in range(-8, 9):
            gamma_candidates.append(g_center + Fraction(num, 4))
            gamma_candidates.append(Fraction(num, 2))
        for gamma in gamma_candidates:
            r2 = a2 - (a3 * a3) / (4 * a4) - 2 * gamma
            r1 = a1 - (a3 * gamma) / a4
            r0 = a0 - (gamma * gamma) / a4
            q1_poly = [gamma / a4, a3 / (2 * a4), Fraction(1)]
            if r2 == 0 and r1 == 0 and r0 >= 0:
                terms = [(a4, q1_poly)]
                if r0 > 0:
                    terms.append((r0, [Fraction(1)]))
                if _verify_sos_exact(pt, terms):
                    return terms
            elif r2 > 0 and (r1 * r1 - 4 * r2 * r0) <= 0:
                terms = [(a4, q1_poly), (r2, [r1 / (2 * r2), Fraction(1)])]
                rem0 = r0 - (r1 * r1) / (4 * r2)
                if rem0 > 0:
                    terms.append((rem0, [Fraction(1)]))
                if _verify_sos_exact(pt, terms):
                    return terms

    # General exact Peyrl-Parrilo epsilon-shifted Gram-matrix LDL^T for any even degree 2k >= 4
    k = deg // 2
    basis_poly = [Fraction(1) if i % 2 == 0 else Fraction(0) for i in range(deg + 1)]

    # Find exact rational epsilon > 0 such that p(x) - eps * sum_{r=0}^k x^{2r} still has 0 real roots
    eps = min(pt[0], pt[-1]) / 2
    if eps <= 0:
        eps = Fraction(1, 16)
    h_eps: list[Fraction] | None = None
    for _ in range(80):
        cand = _upoly_sub(pt, _upoly_scale(basis_poly, eps))
        if _upoly_deg(cand) == deg and cand[-1] > 0 and _sturm_total_real_roots(cand) == 0:
            h_eps = cand
            break
        eps /= 2
    if h_eps is None:
        raise RuntimeError("Could not find strictly positive epsilon shift for SOS certificate")

    # Compute approximate spectral factorization h_eps(x) ~ u(x)^2 + v(x)^2 via complex roots
    # (NumPy used ONLY as an untrusted hint; final certificate is 100% exact Fraction & verified!)
    import numpy as np

    coeffs_desc = [float(c) for c in reversed(h_eps)]
    roots = np.roots(coeffs_desc)
    upper_roots = [r for r in roots if r.imag > 0]
    if len(upper_roots) != k:
        # Pair by sorting imaginary part descending
        upper_roots = sorted(roots, key=lambda z: -z.imag)[:k]
    factor = np.array([math.sqrt(float(h_eps[-1])) + 0j], dtype=complex)
    for r in upper_roots:
        factor = np.convolve(factor, np.array([1.0, -r], dtype=complex))
    # factor is descending; convert to ascending [c_0, ..., c_k]
    u_float = [float(z.real) for z in reversed(factor)]
    v_float = [float(z.imag) for z in reversed(factor)]

    for denom_cap in (10**3, 10**5, 10**7, 10**10, 10**13):
        u_hat = [Fraction(val).limit_denominator(denom_cap) for val in u_float]
        v_hat = [Fraction(val).limit_denominator(denom_cap) for val in v_float]
        approx_sq = _upoly_add(_upoly_mul(u_hat, u_hat), _upoly_mul(v_hat, v_hat))
        rem = _upoly_sub(pt, approx_sq)
        # Pad rem to length deg + 1
        rem_pad = rem + [Fraction(0)] * max(0, deg + 1 - len(rem))
        # Build canonical tridiagonal exact rational Gram matrix for rem(x)
        gram = [[Fraction(0) for _ in range(k + 1)] for _ in range(k + 1)]
        for r in range(k + 1):
            gram[r][r] = rem_pad[2 * r]
        for r in range(k):
            half_odd = rem_pad[2 * r + 1] / 2
            gram[r][r + 1] = half_odd
            gram[r + 1][r] = half_odd
        rem_sos = _sos_from_gram(gram)
        if rem_sos is not None:
            terms: list[tuple[Fraction, list[Fraction]]] = []
            if _upoly_deg(u_hat) >= 0:
                terms.append((Fraction(1), _upoly_trim(u_hat)))
            if _upoly_deg(v_hat) >= 0:
                terms.append((Fraction(1), _upoly_trim(v_hat)))
            terms.extend(rem_sos)
            if _verify_sos_exact(pt, terms):
                return terms

    raise RuntimeError("Exact rational SOS Gram-matrix rounding failed to achieve PSD residual")


def _prove_sos_nonnegativity(params: dict[str, Any]) -> dict[str, Any]:
    """Prove forall x in R: p(x) >= lower_bound via exact SOS certificate, or return counterexample x*."""
    var_name = str(params.get("variable", "x")).strip() or "x"
    lower_bound = _as_fraction(params.get("lower_bound", 0), "lower_bound")

    if "polynomial" in params:
        rf = _parse_symbolic_expr(str(params["polynomial"]), index_var=var_name)
        if not rf.den.is_const():
            return {"ok": False, "error": "SOS non-negativity requires a polynomial, not a rational function with variable denominator"}
        poly_coeffs = rf.num.to_univariate_fractions(var_name)
    elif "coeffs" in params:
        poly_coeffs = _upoly_trim([_as_fraction(c, f"coeffs[{i}]") for i, c in enumerate(params["coeffs"])])
    elif "coeffs_desc" in params:
        poly_coeffs = _upoly_trim(
            [_as_fraction(c, f"coeffs_desc[{i}]") for i, c in enumerate(reversed(params["coeffs_desc"]))]
        )
    else:
        return {"ok": False, "error": "Provide `polynomial` string, `coeffs` (low-to-high), or `coeffs_desc` (high-to-low)"}

    deg_orig = _upoly_deg(poly_coeffs)
    if deg_orig > 12:
        return {"ok": False, "error": f"Polynomial degree {deg_orig} exceeds exact SOS cap 12"}

    # Shifted target q(x) = p(x) - lower_bound >= 0
    q_poly = _upoly_sub(poly_coeffs, [lower_bound])
    deg = _upoly_deg(q_poly)

    base_meta = {
        "ok": True,
        "mode": "symbolic_induction_and_sos",
        "op": "sos_nonnegativity",
        "variable": var_name,
        "polynomial": _upoly_str(poly_coeffs, var_name),
        "lower_bound": _fmt_frac(lower_bound),
        "shifted_polynomial": _upoly_str(q_poly, var_name),
        "degree": max(deg_orig, 0),
    }

    # Case 1: Constant shifted polynomial
    if deg <= 0:
        cval = q_poly[0]
        if cval >= 0:
            terms = [(cval, [Fraction(1)])] if cval > 0 else []
            return {
                **base_meta,
                "proved": True,
                "nonnegative": True,
                "strictly_greater_than_bound": cval > 0,
                "sos_terms": [{"weight": _fmt_frac(w), "poly": _upoly_str(qp, var_name)} for w, qp in terms],
                "sos_verified_exact": _verify_sos_exact(q_poly, terms),
                "counterexample_x": None,
            }
        return {
            **base_meta,
            "proved": False,
            "nonnegative": False,
            "strictly_greater_than_bound": False,
            "sos_terms": None,
            "counterexample_x": "0",
            "counterexample_value": _fmt_frac(poly_coeffs[0]),
            "counterexample_margin": _fmt_frac(cval),
            "reason": f"Constant polynomial value {_fmt_frac(poly_coeffs[0])} < {_fmt_frac(lower_bound)}",
        }

    # Case 2: Odd degree or negative leading coefficient -> unbounded below
    if deg % 2 == 1 or q_poly[-1] < 0:
        x_star: Fraction | None = None
        for cand in (Fraction(0), Fraction(1), Fraction(-1), Fraction(2), Fraction(-2)):
            if _upoly_eval(q_poly, cand) < 0:
                x_star = cand
                break
        if x_star is None:
            r_int = math.ceil(_cauchy_root_bound(q_poly)) + 1
            x_star = Fraction(-r_int) if (deg % 2 == 1 and q_poly[-1] > 0) else Fraction(r_int)
            while _upoly_eval(q_poly, x_star) >= 0:
                x_star *= 2
        val_star = _upoly_eval(poly_coeffs, x_star)
        margin = val_star - lower_bound
        assert margin < 0
        return {
            **base_meta,
            "proved": False,
            "nonnegative": False,
            "strictly_greater_than_bound": False,
            "sos_terms": None,
            "counterexample_x": _fmt_frac(x_star),
            "counterexample_value": _fmt_frac(val_star),
            "counterexample_margin": _fmt_frac(margin),
            "reason": "Odd degree or negative leading coefficient is unbounded below on R",
        }

    # Case 3: Quadratic fast path with exact discriminant
    if deg == 2:
        c0, b, a = q_poly[0], q_poly[1], q_poly[2]
        disc = b * b - 4 * a * c0
        vertex_x = -b / (2 * a)
        vertex_q = c0 - (b * b) / (4 * a)
        if disc > 0:
            val_star = _upoly_eval(poly_coeffs, vertex_x)
            return {
                **base_meta,
                "proved": False,
                "nonnegative": False,
                "strictly_greater_than_bound": False,
                "discriminant": _fmt_frac(disc),
                "sos_terms": None,
                "counterexample_x": _fmt_frac(vertex_x),
                "counterexample_value": _fmt_frac(val_star),
                "counterexample_margin": _fmt_frac(vertex_q),
                "reason": f"Quadratic discriminant {_fmt_frac(disc)} > 0",
            }
        terms = [(a, [b / (2 * a), Fraction(1)])]
        if vertex_q > 0:
            terms.append((vertex_q, [Fraction(1)]))
        verified = _verify_sos_exact(q_poly, terms)
        return {
            **base_meta,
            "proved": verified,
            "nonnegative": True,
            "strictly_greater_than_bound": vertex_q > 0,
            "discriminant": _fmt_frac(disc),
            "global_minimum_x": _fmt_frac(vertex_x),
            "global_minimum_value": _fmt_frac(lower_bound + vertex_q),
            "sos_terms": [{"weight": _fmt_frac(w), "poly": _upoly_str(qp, var_name)} for w, qp in terms],
            "sos_verified_exact": verified,
            "counterexample_x": None,
        }

    # Case 4: Even degree >= 4 with positive leading coefficient
    s_poly, q_sf = _upoly_squarefree_split(q_poly)
    n_roots = _sturm_total_real_roots(q_sf) if _upoly_deg(q_sf) > 0 else 0

    if n_roots > 0:
        x_star = _find_exact_negative_counterexample(q_poly, q_sf)
        val_star = _upoly_eval(poly_coeffs, x_star)
        margin = val_star - lower_bound
        assert margin < 0
        return {
            **base_meta,
            "proved": False,
            "nonnegative": False,
            "strictly_greater_than_bound": False,
            "sturm_odd_mult_real_roots": n_roots,
            "sos_terms": None,
            "counterexample_x": _fmt_frac(x_star),
            "counterexample_value": _fmt_frac(val_star),
            "counterexample_margin": _fmt_frac(margin),
            "reason": f"Indefinite polynomial: Sturm detected {n_roots} sign-changing real root(s)",
        }

    # Proved non-negative! Construct exact rational SOS certificate for q_sf, then multiply by S(x)
    sf_sos = _construct_sos_for_positive_even(q_sf)
    full_sos = [(w, _upoly_mul(s_poly, u)) for w, u in sf_sos]
    verified = _verify_sos_exact(q_poly, full_sos)
    if not verified:
        raise RuntimeError("Internal SOS verification mismatch")

    # Check if strictly > lower_bound (S(x) has no real roots)
    s_has_real_roots = False
    if _upoly_deg(s_poly) > 0:
        s_gcd = _upoly_gcd(s_poly, _upoly_deriv(s_poly))
        s_sqfree, _ = _upoly_divmod(s_poly, s_gcd)
        s_has_real_roots = _sturm_total_real_roots(s_sqfree) > 0

    sos_repr = " + ".join(
        f"({_fmt_frac(w)})*({_upoly_str(qp, var_name)})^2" for w, qp in full_sos
    )
    return {
        **base_meta,
        "proved": True,
        "nonnegative": True,
        "strictly_greater_than_bound": not s_has_real_roots,
        "sturm_odd_mult_real_roots": 0,
        "sos_expression": sos_repr,
        "sos_terms": [
            {"weight": _fmt_frac(w), "poly": _upoly_str(qp, var_name), "coeffs": [_fmt_frac(c) for c in qp]}
            for w, qp in full_sos
        ],
        "sos_verified_exact": True,
        "certificate_sha256": _canonical_sha256(
            {"poly": [_fmt_frac(c) for c in poly_coeffs], "lower_bound": _fmt_frac(lower_bound), "sos": sos_repr}
        ),
        "counterexample_x": None,
    }


def _prove_induction_sum(params: dict[str, Any]) -> dict[str, Any]:
    """Prove sum_{k=k0}^n term(k) = closed_form(n) or F(n+1) - F(n) = step(n) by exact induction."""
    closed_form_str = str(params.get("closed_form") or params.get("F") or "").strip()
    if not closed_form_str:
        return {"ok": False, "error": "`closed_form` (or `F`) expression is required"}

    var_n = str(params.get("var", "n")).strip() or "n"
    n0 = _as_strict_int(params.get("n0", params.get("start", 1)), "n0")
    reg = _ExpRegistry()

    f_n = _parse_symbolic_expr(closed_form_str, index_var=var_n, exp_registry=reg)
    f_n1 = _shift_ratfunc(f_n, var_n, 1, reg)

    if "term" in params and params["term"] is not None:
        term_str = str(params["term"]).strip()
        summand_var = str(params.get("summand_var", "")).strip()
        if not summand_var:
            # Auto-detect 'k' if referenced, else var_n
            tree = ast.parse(_normalize_math_expr(term_str), mode="eval")
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            summand_var = "k" if "k" in names else var_n
        term_k = _parse_symbolic_expr(term_str, index_var=summand_var, exp_registry=reg)
        # Map summand_var -> var_n if different
        if summand_var != var_n:
            term_n = term_k.substitute({summand_var: MultiPoly.var(var_n)})
        else:
            term_n = term_k
        step_n = _shift_ratfunc(term_n, var_n, 1, reg)  # term(n+1)

        # Base case checks at n = n0 and n = n0 + 1
        base_checks: list[dict[str, Any]] = []
        base_ok = True
        running_sum = QExt(0)
        for idx_val in (n0, n0 + 1):
            t_val = _eval_ratfunc_at_int(term_n, var_n, idx_val, reg)
            running_sum = running_sum + t_val
            f_val = _eval_ratfunc_at_int(f_n, var_n, idx_val, reg)
            match = running_sum == f_val
            base_checks.append(
                {
                    "n": idx_val,
                    "lhs_sum": str(running_sum),
                    "rhs_closed_form": str(f_val),
                    "holds": match,
                }
            )
            if not match:
                base_ok = False
    elif "step" in params and params["step"] is not None:
        step_str = str(params["step"]).strip()
        step_n = _parse_symbolic_expr(step_str, index_var=var_n, exp_registry=reg)
        base_val_raw = params.get("base_value")
        if base_val_raw is None:
            return {"ok": False, "error": "When providing `step`, also provide `base_value` = F(n0)"}
        base_target = QExt(_as_fraction(base_val_raw, "base_value"))
        f0 = _eval_ratfunc_at_int(f_n, var_n, n0, reg)
        s0 = _eval_ratfunc_at_int(step_n, var_n, n0, reg)
        f1 = _eval_ratfunc_at_int(f_n, var_n, n0 + 1, reg)
        b0_ok = f0 == base_target
        b1_ok = f1 == (base_target + s0)
        base_ok = b0_ok and b1_ok
        base_checks = [
            {"n": n0, "expected": str(base_target), "rhs_closed_form": str(f0), "holds": b0_ok},
            {"n": n0 + 1, "expected": str(base_target + s0), "rhs_closed_form": str(f1), "holds": b1_ok},
        ]
    else:
        return {"ok": False, "error": "Provide either `term` (summand a_k) or `step` (increment F(n+1)-F(n))"}

    inductive_diff = f_n1 - f_n - step_n
    inductive_ok = inductive_diff.is_zero()
    proved = base_ok and inductive_ok

    counterexample_n: int | None = None
    if not proved:
        for bc in base_checks:
            if not bc["holds"]:
                counterexample_n = bc["n"]
                break
        if counterexample_n is None:
            for probe in range(n0, n0 + 25):
                try:
                    dv = _eval_ratfunc_at_int(inductive_diff, var_n, probe, reg)
                    if not dv.is_zero():
                        counterexample_n = probe
                        break
                except ZeroDivisionError:
                    counterexample_n = probe
                    break

    return {
        "ok": True,
        "mode": "symbolic_induction_and_sos",
        "op": "induction_sum",
        "proved": proved,
        "n0": n0,
        "closed_form": closed_form_str,
        "base_cases_verified": base_ok,
        "base_checks": base_checks,
        "inductive_step_verified": inductive_ok,
        "inductive_residual": str(inductive_diff),
        "counterexample_n": counterexample_n,
        "certificate_sha256": _canonical_sha256(
            {"closed_form": closed_form_str, "n0": n0, "proved": proved, "residual": str(inductive_diff)}
        )
        if proved
        else None,
    }


def _parse_linear_recurrence_spec(
    params: dict[str, Any],
) -> tuple[str, list[Fraction], list[Fraction], RatFunc, int, _ExpRegistry]:
    """Parse linear recurrence specification:
    a(n+k) = c_0*a(n) + c_1*a(n+1) + ... + c_{k-1}*a(n+k-1) + inhom(n)
    Note: if `coeffs` is passed as [c_lag1, c_lag2, ..., c_lagk] (i.e. a(n) = c_lag1*a(n-1) + ...),
    we reverse it internally to ascending offset [c_0, ..., c_{k-1}]!
    If `equation` is passed, e.g. 'F(n+2) = F(n+1) + F(n)', parse directly with zero ambiguity.
    """
    seq_name = str(params.get("seq_name", "")).strip()
    n0 = _as_strict_int(params.get("n0", 0), "n0")
    reg = _ExpRegistry()

    initial_raw = params.get("initial") or params.get("initial_values")
    if not isinstance(initial_raw, list) or len(initial_raw) == 0:
        raise ValueError("`initial` (list of initial sequence values starting at n0) is required")
    initial = [_as_fraction(v, f"initial[{i}]") for i, v in enumerate(initial_raw)]

    if "equation" in params and params["equation"]:
        eq_str = str(params["equation"]).strip()
        if "=" not in eq_str:
            raise ValueError("`equation` must contain '=' (e.g. 'F(n+2) = F(n+1) + F(n)')")
        lhs_s, rhs_s = eq_str.split("=", 1)
        # Detect sequence name from LHS like F(n+2) or a(n+2)
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.+)\)\s*$", lhs_s)
        if not m:
            raise ValueError(f"Recurrence LHS must be of form 'F(n+k)', got '{lhs_s.strip()}'")
        seq_name = seq_name or m.group(1)
        lhs_idx = _parse_symbolic_expr(m.group(2), index_var="n")
        lin_lhs = _extract_linear_in_var(lhs_idx, "n")
        if lin_lhs is None or lin_lhs[0] != 1 or lin_lhs[1] < 1:
            raise ValueError(f"Recurrence LHS index must be 'n + k' with k >= 1, got '{m.group(2)}'")
        order = lin_lhs[1]
        if len(initial) < order:
            raise ValueError(f"Recurrence of order {order} requires at least {order} initial values")

        offsets_seen: set[int] = set()

        def _seq_var_resolver(fname: str, offset: int) -> RatFunc:
            if offset < 0 or offset >= order:
                raise ValueError(
                    f"RHS sequence reference {fname}(n+{offset}) out of range 0..{order - 1}"
                )
            offsets_seen.add(offset)
            return RatFunc.var(f"__SEQ_{offset}__")

        rhs_rf = _parse_symbolic_expr(
            rhs_s,
            index_var="n",
            exp_registry=reg,
            seq_resolver=_seq_var_resolver,
            allowed_seq_names={seq_name},
        )
        if not rhs_rf.den.is_const():
            raise ValueError("Recurrence RHS must be linear in sequence terms (no variable denominators)")
        coeffs_asc = [Fraction(0)] * order
        inhom_terms: dict[Monomial, QExt] = {}
        for mono, coeff in rhs_rf.num.terms.items():
            seq_vars_in_mono = [(v, e) for v, e in mono if v.startswith("__SEQ_")]
            if len(seq_vars_in_mono) == 0:
                inhom_terms[mono] = coeff
            elif len(seq_vars_in_mono) == 1 and len(mono) == 1 and seq_vars_in_mono[0][1] == 1:
                if not coeff.is_rational():
                    raise ValueError("Linear recurrence coefficients must be rational")
                off = int(seq_vars_in_mono[0][0].replace("__SEQ_", "").replace("__", ""))
                coeffs_asc[off] += coeff.as_fraction()
            else:
                raise ValueError("Recurrence must be linear with constant coefficients")
        inhom = RatFunc(MultiPoly(inhom_terms))
        return seq_name, coeffs_asc, initial, inhom, n0, reg

    # Otherwise read `coeffs`: [c_1, c_2, ..., c_k] meaning a(n) = c_1*a(n-1) + ... + c_k*a(n-k)
    seq_name = seq_name or "a"
    coeffs_raw = params.get("coeffs")
    if not isinstance(coeffs_raw, list) or len(coeffs_raw) == 0:
        raise ValueError("Provide either `equation` (e.g. 'F(n+2) = F(n+1) + F(n)') or `coeffs`")
    coeffs_lag = [_as_fraction(c, f"coeffs[{i}]") for i, c in enumerate(coeffs_raw)]
    order = len(coeffs_lag)
    if len(initial) < order:
        raise ValueError(f"Recurrence of order {order} requires at least {order} initial values")
    coeffs_asc = list(reversed(coeffs_lag))
    inhom_str = str(params.get("inhom", params.get("forcing", "0"))).strip() or "0"
    inhom = _parse_symbolic_expr(inhom_str, index_var="n", exp_registry=reg)
    return seq_name, coeffs_asc, initial, inhom, n0, reg


def _eval_recurrence_table(
    coeffs_asc: list[Fraction],
    initial: list[Fraction],
    inhom: RatFunc,
    n0: int,
    reg: _ExpRegistry,
    max_n: int,
) -> dict[int, QExt]:
    """Compute exact sequence values a(n0) .. a(max_n)."""
    k = len(coeffs_asc)
    table: dict[int, QExt] = {}
    for i, val in enumerate(initial):
        table[n0 + i] = QExt(val)
    cur = n0 + len(initial)
    while cur <= max_n:
        idx_base = cur - k
        acc = _eval_ratfunc_at_int(inhom, "n", idx_base, reg)
        for j, cj in enumerate(coeffs_asc):
            acc = acc + table[idx_base + j] * QExt(cj)
        table[cur] = acc
        cur += 1
    return table


def _prove_induction_recurrence(params: dict[str, Any]) -> dict[str, Any]:
    """Prove closed-form formulas (including Binet in Q(sqrt(5))), recurrence polynomial
    identities (like Cassini's identity), or recurrence sum identities by exact strong induction."""
    seq_name, coeffs_asc, initial, inhom, n0, reg = _parse_linear_recurrence_spec(params)
    order = len(coeffs_asc)
    seq_aliases = {seq_name, "a", "F"}

    # Mode A: Verify a closed-form F(n) satisfies the recurrence + initial conditions
    if "closed_form" in params and params["closed_form"] is not None and "term" not in params:
        cf_str = str(params["closed_form"]).strip()
        f_n = _parse_symbolic_expr(cf_str, index_var="n", exp_registry=reg)

        # Check base cases n0 .. n0 + order (checks all k initial conditions + 1 step beyond)
        table = _eval_recurrence_table(coeffs_asc, initial, inhom, n0, reg, n0 + order + 2)
        base_checks: list[dict[str, Any]] = []
        base_ok = True
        for nv in range(n0, n0 + order + 1):
            fv = _eval_ratfunc_at_int(f_n, "n", nv, reg)
            tv = table[nv]
            ok_i = fv == tv
            base_checks.append({"n": nv, "sequence_value": str(tv), "closed_form_value": str(fv), "holds": ok_i})
            if not ok_i:
                base_ok = False

        # Inductive step: F(n+k) - sum_{j=0}^{k-1} c_j * F(n+j) - inhom(n) == 0
        lhs = _shift_ratfunc(f_n, "n", order, reg)
        rhs = inhom
        for j, cj in enumerate(coeffs_asc):
            if cj != 0:
                rhs = rhs + RatFunc.const(QExt(cj)) * _shift_ratfunc(f_n, "n", j, reg)
        residual = lhs - rhs
        inductive_ok = residual.is_zero()
        proved = base_ok and inductive_ok

        return {
            "ok": True,
            "mode": "symbolic_induction_and_sos",
            "op": "induction_recurrence",
            "subop": "closed_form",
            "seq_name": seq_name,
            "order": order,
            "proved": proved,
            "base_cases_verified": base_ok,
            "base_checks": base_checks,
            "inductive_step_verified": inductive_ok,
            "inductive_residual": str(residual),
            "certificate_sha256": _canonical_sha256(
                {"seq_name": seq_name, "closed_form": cf_str, "proved": proved, "residual": str(residual)}
            )
            if proved
            else None,
        }

    # Helper to reduce a(n + offset) (offset >= 0) to exact linear combination of __SEQ_0__ .. __SEQ_{k-1}__
    reduction_cache: dict[int, RatFunc] = {}

    def reduce_seq(offset: int) -> RatFunc:
        if offset < 0:
            raise ValueError(f"Negative offset {offset} must be shifted before reduction")
        if offset in reduction_cache:
            return reduction_cache[offset]
        if offset < order:
            rf = RatFunc.var(f"__SEQ_{offset}__")
        else:
            step_shift = offset - order
            rf = _shift_ratfunc(inhom, "n", step_shift, reg)
            for j, cj in enumerate(coeffs_asc):
                if cj != 0:
                    rf = rf + RatFunc.const(QExt(cj)) * reduce_seq(step_shift + j)
        reduction_cache[offset] = rf
        return rf

    # Mode B: Recurrence sum identity sum_{k=start}^n term(k) = closed_form(n)
    if "term" in params and "closed_form" in params:
        term_str = str(params["term"]).strip()
        cf_str = str(params["closed_form"]).strip()
        start_n = _as_strict_int(params.get("start", n0), "start")

        # Parse expressions recording sequence offsets, using placeholders before shifting n/exponentials
        def _parse_seq_expr_shifted(expr_s: str, var_name: str, extra_shift: int) -> tuple[RatFunc, int, int]:
            offsets: list[int] = []
            placeholders: dict[str, int] = {}

            def _tag(_fn: str, off: int) -> RatFunc:
                offsets.append(off + extra_shift)
                key = f"__SEQ_PH_{off}__"
                placeholders[key] = off
                return RatFunc.var(key)

            rf = _parse_symbolic_expr(
                expr_s, index_var=var_name, exp_registry=reg, seq_resolver=_tag, allowed_seq_names=seq_aliases
            )
            if var_name != "n":
                rf = rf.substitute({var_name: MultiPoly.var("n")})
            if extra_shift != 0:
                rf = _shift_ratfunc(rf, "n", extra_shift, reg)
            sub_map: dict[str, MultiPoly] = {}
            for key, off in placeholders.items():
                red = reduce_seq(off + extra_shift)
                if not red.den.is_const():
                    raise ValueError("Recurrence reduction produced non-constant denominator")
                sub_map[key] = red.num
            if sub_map:
                rf = rf.substitute(sub_map)
            min_off = min(offsets) if offsets else 0
            max_off = max(offsets) if offsets else 0
            return rf, min_off, max_off

        # Determine summand var
        t_ast = ast.parse(_normalize_math_expr(term_str), mode="eval")
        t_names = {node.id for node in ast.walk(t_ast) if isinstance(node, ast.Name)}
        s_var = "k" if "k" in t_names else "n"

        f_n, _, max_f_off = _parse_seq_expr_shifted(cf_str, "n", 0)
        f_n1, _, _ = _parse_seq_expr_shifted(cf_str, "n", 1)
        term_n1, _, max_t_off = _parse_seq_expr_shifted(term_str, s_var, 1)
        term_n0_expr, _, _ = _parse_seq_expr_shifted(term_str, s_var, 0)

        # Base checks at start_n and start_n + 1
        max_needed = start_n + max(max_f_off, max_t_off, order) + 4
        table = _eval_recurrence_table(coeffs_asc, initial, inhom, n0, reg, max_needed)

        def eval_with_seq(rf: RatFunc, n_val: int) -> QExt:
            env: dict[str, QExt] = {"n": QExt(n_val)}
            for j in range(order):
                env[f"__SEQ_{j}__"] = table[n_val + j]
            for vname, base in reg.var_to_base.items():
                env[vname] = base ** n_val
            return rf.eval_at(env)

        base_checks = []
        base_ok = True
        running = QExt(0)
        for nv in (start_n, start_n + 1):
            running = running + eval_with_seq(term_n0_expr, nv)
            fv = eval_with_seq(f_n, nv)
            holds = running == fv
            base_checks.append({"n": nv, "lhs_sum": str(running), "rhs_closed_form": str(fv), "holds": holds})
            if not holds:
                base_ok = False

        diff = f_n1 - f_n - term_n1
        inductive_ok = diff.is_zero()
        proved = base_ok and inductive_ok
        return {
            "ok": True,
            "mode": "symbolic_induction_and_sos",
            "op": "induction_recurrence",
            "subop": "sum_identity",
            "seq_name": seq_name,
            "proved": proved,
            "base_cases_verified": base_ok,
            "base_checks": base_checks,
            "inductive_step_verified": inductive_ok,
            "inductive_residual": str(diff),
            "certificate_sha256": _canonical_sha256(
                {"seq_name": seq_name, "term": term_str, "closed_form": cf_str, "proved": proved}
            )
            if proved
            else None,
        }

    # Mode C: Polynomial recurrence identity I(n) = 0 (e.g. Cassini's identity F(n+1)*F(n-1) - F(n)^2 = (-1)^n)
    if "identity" in params and params["identity"]:
        id_str = str(params["identity"]).strip()
        if "=" in id_str:
            lhs_i, rhs_i = id_str.split("=", 1)
            expr_zero = f"({lhs_i}) - ({rhs_i})"
        else:
            expr_zero = id_str
        start_n = _as_strict_int(params.get("start", n0), "start")

        # First scan all offsets so we can shift negative offsets (like n-1) to >= 0
        seen_offsets: list[int] = []

        def _scan_id(_fn: str, off: int) -> RatFunc:
            seen_offsets.append(off)
            return RatFunc.const(1)

        _parse_symbolic_expr(expr_zero, index_var="n", exp_registry=reg, seq_resolver=_scan_id, allowed_seq_names=seq_aliases)
        shift_neg = max(0, -min(seen_offsets)) if seen_offsets else 0
        max_off = max(seen_offsets) if seen_offsets else 0
        # Evaluate I(m + shift_neg) for m = n - shift_neg >= start_n - shift_neg
        m0 = start_n - shift_neg
        if m0 < n0:
            return {"ok": False, "error": f"Identity references index below n0={n0} at start={start_n}"}

        def _build_shifted(delta: int) -> RatFunc:
            placeholders: dict[str, int] = {}

            def _tag(_fn: str, off: int) -> RatFunc:
                key = f"__SEQ_PH_{off}__"
                placeholders[key] = off
                return RatFunc.var(key)

            rf_tagged = _parse_symbolic_expr(
                expr_zero, index_var="n", exp_registry=reg, seq_resolver=_tag, allowed_seq_names=seq_aliases
            )
            rf_shifted = _shift_ratfunc(rf_tagged, "n", shift_neg + delta, reg)
            # Substitute each placeholder with its reduced expression at (off + shift_neg + delta)
            sub_map: dict[str, MultiPoly] = {}
            for key, off in placeholders.items():
                red = reduce_seq(off + shift_neg + delta)
                if not red.den.is_const():
                    raise ValueError("Recurrence reduction produced non-constant denominator")
                sub_map[key] = red.num
            return rf_shifted.substitute(sub_map)

        i_m = _build_shifted(0)
        i_m1 = _build_shifted(1)

        # Base case check at m = m0 (i.e. n = start_n) and m0 + 1
        table = _eval_recurrence_table(coeffs_asc, initial, inhom, n0, reg, m0 + shift_neg + max_off + order + 4)

        def eval_m(rf: RatFunc, mv: int) -> QExt:
            env: dict[str, QExt] = {"n": QExt(mv)}
            for j in range(order):
                env[f"__SEQ_{j}__"] = table[mv + j]
            for vname, base in reg.var_to_base.items():
                env[vname] = base ** mv
            return rf.eval_at(env)

        base_checks = []
        base_ok = True
        for mv in (m0, m0 + 1):
            val = eval_m(i_m, mv)
            holds = val.is_zero()
            base_checks.append({"n": mv + shift_neg, "residual_value": str(val), "holds": holds})
            if not holds:
                base_ok = False

        # Inductive step: either I(m) == 0 directly, OR I(m+1) == lambda * I(m) for exact constant lambda!
        inductive_ok = False
        inductive_multiplier: str | None = None
        if i_m.is_zero():
            inductive_ok = True
            inductive_multiplier = "0 (algebraic identity)"
        elif not i_m.is_zero() and not i_m1.is_zero():
            # Check exact scalar ratio I(m+1) / I(m) = const
            # Compare numerator/denominator polynomials via leading monomial ratio
            if i_m.den.terms == i_m1.den.terms:
                first_m = next(iter(i_m.num.terms.keys()))
                if first_m in i_m1.num.terms:
                    lam = i_m1.num.terms[first_m] / i_m.num.terms[first_m]
                    if (i_m1 - RatFunc.const(lam) * i_m).is_zero():
                        inductive_ok = True
                        inductive_multiplier = str(lam)
        elif i_m1.is_zero():
            inductive_ok = True
            inductive_multiplier = "0"

        proved = base_ok and inductive_ok
        return {
            "ok": True,
            "mode": "symbolic_induction_and_sos",
            "op": "induction_recurrence",
            "subop": "identity",
            "seq_name": seq_name,
            "identity": id_str,
            "proved": proved,
            "base_cases_verified": base_ok,
            "base_checks": base_checks,
            "inductive_step_verified": inductive_ok,
            "inductive_multiplier": inductive_multiplier,
            "reduced_step_expr": str(i_m),
            "certificate_sha256": _canonical_sha256(
                {"seq_name": seq_name, "identity": id_str, "proved": proved, "multiplier": inductive_multiplier}
            )
            if proved
            else None,
        }

    return {
        "ok": False,
        "error": "Provide `closed_form`, `identity`, or (`term` + `closed_form`) for induction_recurrence",
    }


def _prove_polynomial_identity(params: dict[str, Any]) -> dict[str, Any]:
    """Verify exact multivariate polynomial/rational identity lhs == rhs over Q(sqrt(D))."""
    if "equation" in params and "=" in str(params["equation"]):
        lhs_s, rhs_s = str(params["equation"]).split("=", 1)
    else:
        lhs_s = str(params.get("lhs", "")).strip()
        rhs_s = str(params.get("rhs", "")).strip()
    if not lhs_s or not rhs_s:
        return {"ok": False, "error": "Provide `lhs` and `rhs` (or `equation` containing '=')"}
    reg = _ExpRegistry()
    lhs = _parse_symbolic_expr(lhs_s, exp_registry=reg)
    rhs = _parse_symbolic_expr(rhs_s, exp_registry=reg)
    diff = lhs - rhs
    holds = diff.is_zero()
    counterexample: dict[str, str] | None = None
    if not holds:
        vs = sorted(diff.num.variables() | diff.den.variables())
        # Deterministic small integer probe for counterexample
        for base_v in range(0, 7):
            env = {v: QExt(base_v + i) for i, v in enumerate(vs)}
            try:
                val = diff.eval_at(env)
                if not val.is_zero():
                    counterexample = {v: str(env[v]) for v in vs}
                    break
            except ZeroDivisionError:
                continue
    return {
        "ok": True,
        "mode": "symbolic_induction_and_sos",
        "op": "polynomial_identity",
        "proved": holds,
        "identity_holds": holds,
        "residual": str(diff),
        "counterexample": counterexample,
    }


def solve_symbolic_induction_and_sos(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2 dispatcher: induction sums, linear recurrences, polynomial identities, and SOS."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("polynomial", "coeffs_desc")):
            op = "sos_nonnegativity"
        elif any(k in params for k in ("initial", "initial_values", "recurrence")):
            op = "induction_recurrence"
        elif "lhs" in params and "rhs" in params:
            op = "polynomial_identity"
        else:
            op = "induction_sum"

    if op in ("induction_sum", "induction", "sum"):
        return _prove_induction_sum(params)
    if op in ("induction_recurrence", "recurrence"):
        return _prove_induction_recurrence(params)
    if op in ("sos_nonnegativity", "sos", "polynomial_nonnegativity"):
        return _prove_sos_nonnegativity(params)
    if op in ("polynomial_identity", "identity"):
        return _prove_polynomial_identity(params)
    return {
        "ok": False,
        "error": (
            f"Unknown symbolic_induction_and_sos op '{op}'; expected one of: "
            "induction_sum, induction_recurrence, sos_nonnegativity, polynomial_identity"
        ),
    }


# ===========================================================================
# MODE 3: 7-BASE-UNIT SI DIMENSIONAL ANALYSIS & BUCKINGHAM-PI NULLSPACE
# ===========================================================================
SI_BASE_DIMS: tuple[str, ...] = ("M", "L", "T", "I", "Theta", "N", "J")

# Exact 7-base SI dimension exponents: [M, L, T, I, Theta, N, J]
SI_QUANTITY_CATALOG: dict[str, tuple[int, int, int, int, int, int, int]] = {
    # Base & dimensionless
    "dimensionless": (0, 0, 0, 0, 0, 0, 0),
    "angle": (0, 0, 0, 0, 0, 0, 0),
    "mass": (1, 0, 0, 0, 0, 0, 0),
    "length": (0, 1, 0, 0, 0, 0, 0),
    "time": (0, 0, 1, 0, 0, 0, 0),
    "period": (0, 0, 1, 0, 0, 0, 0),
    "current": (0, 0, 0, 1, 0, 0, 0),
    "electric_current": (0, 0, 0, 1, 0, 0, 0),
    "temperature": (0, 0, 0, 0, 1, 0, 0),
    "amount": (0, 0, 0, 0, 0, 1, 0),
    "amount_of_substance": (0, 0, 0, 0, 0, 1, 0),
    "luminous_intensity": (0, 0, 0, 0, 0, 0, 1),
    # Geometry, kinematics & mechanics
    "area": (0, 2, 0, 0, 0, 0, 0),
    "volume": (0, 3, 0, 0, 0, 0, 0),
    "wavenumber": (0, -1, 0, 0, 0, 0, 0),
    "number_density": (0, -3, 0, 0, 0, 0, 0),
    "frequency": (0, 0, -1, 0, 0, 0, 0),
    "angular_frequency": (0, 0, -1, 0, 0, 0, 0),
    "velocity": (0, 1, -1, 0, 0, 0, 0),
    "speed": (0, 1, -1, 0, 0, 0, 0),
    "speed_of_light": (0, 1, -1, 0, 0, 0, 0),
    "acceleration": (0, 1, -2, 0, 0, 0, 0),
    "gravity": (0, 1, -2, 0, 0, 0, 0),
    "angular_acceleration": (0, 0, -2, 0, 0, 0, 0),
    "momentum": (1, 1, -1, 0, 0, 0, 0),
    "angular_momentum": (1, 2, -1, 0, 0, 0, 0),
    "action": (1, 2, -1, 0, 0, 0, 0),
    "planck": (1, 2, -1, 0, 0, 0, 0),
    "planck_constant": (1, 2, -1, 0, 0, 0, 0),
    "force": (1, 1, -2, 0, 0, 0, 0),
    "energy": (1, 2, -2, 0, 0, 0, 0),
    "work": (1, 2, -2, 0, 0, 0, 0),
    "torque": (1, 2, -2, 0, 0, 0, 0),
    "power": (1, 2, -3, 0, 0, 0, 0),
    "pressure": (1, -1, -2, 0, 0, 0, 0),
    "stress": (1, -1, -2, 0, 0, 0, 0),
    "energy_density": (1, -1, -2, 0, 0, 0, 0),
    "density": (1, -3, 0, 0, 0, 0, 0),
    "mass_density": (1, -3, 0, 0, 0, 0, 0),
    "viscosity": (1, -1, -1, 0, 0, 0, 0),
    "dynamic_viscosity": (1, -1, -1, 0, 0, 0, 0),
    "kinematic_viscosity": (0, 2, -1, 0, 0, 0, 0),
    "diffusivity": (0, 2, -1, 0, 0, 0, 0),
    "magnetic_diffusivity": (0, 2, -1, 0, 0, 0, 0),
    "thermal_diffusivity": (0, 2, -1, 0, 0, 0, 0),
    "surface_tension": (1, 0, -2, 0, 0, 0, 0),
    "spring_constant": (1, 0, -2, 0, 0, 0, 0),
    "moment_of_inertia": (1, 2, 0, 0, 0, 0, 0),
    "volumetric_flow_rate": (0, 3, -1, 0, 0, 0, 0),
    "mass_flow_rate": (1, 0, -1, 0, 0, 0, 0),
    "intensity": (1, 0, -3, 0, 0, 0, 0),
    "heat_flux": (1, 0, -3, 0, 0, 0, 0),
    "gravitational_constant": (-1, 3, -2, 0, 0, 0, 0),
    # Electromagnetism & Plasma
    "charge": (0, 0, 1, 1, 0, 0, 0),
    "electric_charge": (0, 0, 1, 1, 0, 0, 0),
    "charge_density": (0, -3, 1, 1, 0, 0, 0),
    "current_density": (0, -2, 0, 1, 0, 0, 0),
    "voltage": (1, 2, -3, -1, 0, 0, 0),
    "electric_potential": (1, 2, -3, -1, 0, 0, 0),
    "electric_field": (1, 1, -3, -1, 0, 0, 0),
    "magnetic_field": (1, 0, -2, -1, 0, 0, 0),
    "magnetic_flux": (1, 2, -2, -1, 0, 0, 0),
    "magnetic_field_strength": (0, -1, 0, 1, 0, 0, 0),
    "resistance": (1, 2, -3, -2, 0, 0, 0),
    "impedance": (1, 2, -3, -2, 0, 0, 0),
    "conductance": (-1, -2, 3, 2, 0, 0, 0),
    "resistivity": (1, 3, -3, -2, 0, 0, 0),
    "conductivity": (-1, -3, 3, 2, 0, 0, 0),
    "electrical_conductivity": (-1, -3, 3, 2, 0, 0, 0),
    "capacitance": (-1, -2, 4, 2, 0, 0, 0),
    "inductance": (1, 2, -2, -2, 0, 0, 0),
    "permittivity": (-1, -3, 4, 2, 0, 0, 0),
    "permeability": (1, 1, -2, -2, 0, 0, 0),
    # Thermodynamics, Chemistry & Photometry
    "entropy": (1, 2, -2, 0, -1, 0, 0),
    "heat_capacity": (1, 2, -2, 0, -1, 0, 0),
    "boltzmann": (1, 2, -2, 0, -1, 0, 0),
    "boltzmann_constant": (1, 2, -2, 0, -1, 0, 0),
    "specific_heat": (0, 2, -2, 0, -1, 0, 0),
    "thermal_conductivity": (1, 1, -3, 0, -1, 0, 0),
    "gas_constant": (1, 2, -2, 0, -1, -1, 0),
    "molar_mass": (1, 0, 0, 0, 0, -1, 0),
    "molar_concentration": (0, -3, 0, 0, 0, 1, 0),
    "stefan_boltzmann": (1, 0, -3, 0, -4, 0, 0),
    "luminous_flux": (0, 0, 0, 0, 0, 0, 1),
    "illuminance": (0, -2, 0, 0, 0, 0, 1),
}

# Built-in physical constant symbol defaults (used if not overridden in `variables`)
SI_BUILTIN_CONSTANTS: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "pi": (0, 0, 0, 0, 0, 0, 0),
    "e": (0, 0, 0, 0, 0, 0, 0),
    "c": SI_QUANTITY_CATALOG["speed_of_light"],
    "h": SI_QUANTITY_CATALOG["planck_constant"],
    "hbar": SI_QUANTITY_CATALOG["planck_constant"],
    "k_B": SI_QUANTITY_CATALOG["boltzmann_constant"],
    "kB": SI_QUANTITY_CATALOG["boltzmann_constant"],
    "G": SI_QUANTITY_CATALOG["gravitational_constant"],
    "eps0": SI_QUANTITY_CATALOG["permittivity"],
    "epsilon_0": SI_QUANTITY_CATALOG["permittivity"],
    "mu0": SI_QUANTITY_CATALOG["permeability"],
    "mu_0": SI_QUANTITY_CATALOG["permeability"],
    "q_e": SI_QUANTITY_CATALOG["electric_charge"],
    "e_charge": SI_QUANTITY_CATALOG["electric_charge"],
    "R_gas": SI_QUANTITY_CATALOG["gas_constant"],
    "sigma_SB": SI_QUANTITY_CATALOG["stefan_boltzmann"],
}

DimVec = tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction]
DIM_ZERO: DimVec = (Fraction(0),) * 7


def _dim_add(a: DimVec, b: DimVec) -> DimVec:
    return tuple(a[i] + b[i] for i in range(7))  # type: ignore[return-value]


def _dim_sub(a: DimVec, b: DimVec) -> DimVec:
    return tuple(a[i] - b[i] for i in range(7))  # type: ignore[return-value]


def _dim_scale(a: DimVec, s: Fraction) -> DimVec:
    return tuple(a[i] * s for i in range(7))  # type: ignore[return-value]


def _format_dim_vec(d: DimVec) -> str:
    parts = []
    for sym, exp in zip(SI_BASE_DIMS, d):
        if exp != 0:
            parts.append(sym if exp == 1 else f"{sym}^{_fmt_frac(exp)}")
    return " * ".join(parts) if parts else "1 (dimensionless)"


def _match_catalog_quantities(d: DimVec) -> list[str]:
    if not all(x.denominator == 1 for x in d):
        return []
    key = tuple(int(x.numerator) for x in d)
    return sorted(name for name, vec in SI_QUANTITY_CATALOG.items() if vec == key)


def _resolve_dim_spec(spec: Any, var_name: str) -> DimVec:
    """Resolve either a catalog name, constant symbol, or explicit 7-vector [M,L,T,I,Theta,N,J]."""
    if isinstance(spec, str):
        s = spec.strip()
        s_low = s.lower()
        if s_low in SI_QUANTITY_CATALOG:
            return tuple(Fraction(x) for x in SI_QUANTITY_CATALOG[s_low])  # type: ignore[return-value]
        if s in SI_BUILTIN_CONSTANTS:
            return tuple(Fraction(x) for x in SI_BUILTIN_CONSTANTS[s])  # type: ignore[return-value]
        # Convenience short aliases
        short_aliases = {
            "b": "magnetic_field",
            "e_field": "electric_field",
            "b_field": "magnetic_field",
            "rho": "density",
            "mu": "dynamic_viscosity",
            "nu": "kinematic_viscosity",
            "v": "velocity",
            "a": "acceleration",
            "g": "acceleration",
            "f": "force",
            "p": "pressure",
            "q": "charge",
            "i": "current",
            "t": "time",
            "l": "length",
            "m": "mass",
            "sigma": "conductivity",
        }
        if s_low in short_aliases:
            return tuple(Fraction(x) for x in SI_QUANTITY_CATALOG[short_aliases[s_low]])  # type: ignore[return-value]
        raise ValueError(f"Unknown SI physical quantity '{spec}' for variable '{var_name}'")
    if isinstance(spec, (list, tuple)):
        if len(spec) == 3:
            # Allow mechanical shorthand [M, L, T] padded with zeros
            vals = [_as_fraction(x, f"{var_name}[{i}]") for i, x in enumerate(spec)] + [Fraction(0)] * 4
            return tuple(vals)  # type: ignore[return-value]
        if len(spec) == 7:
            return tuple(_as_fraction(x, f"{var_name}[{i}]") for i, x in enumerate(spec))  # type: ignore[return-value]
        raise ValueError(f"Dimension vector for '{var_name}' must have length 7 [M,L,T,I,Theta,N,J] (or 3 [M,L,T])")
    if isinstance(spec, dict):
        if "dims" in spec:
            return _resolve_dim_spec(spec["dims"], var_name)
        if "quantity" in spec:
            return _resolve_dim_spec(spec["quantity"], var_name)
        # Allow sparse dict like {"M": 1, "L": -1, "T": -2}
        vec = [Fraction(0)] * 7
        for i, base_sym in enumerate(SI_BASE_DIMS):
            if base_sym in spec:
                vec[i] = _as_fraction(spec[base_sym], f"{var_name}.{base_sym}")
        return tuple(vec)  # type: ignore[return-value]
    raise ValueError(f"Invalid dimension specification for '{var_name}': {spec!r}")


_DIM_TRANSCENDENTALS = {
    "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "exp", "log", "ln", "log10", "log2",
}


def _eval_dim_ast(
    expr_str: str,
    var_dims: dict[str, DimVec],
    errors: list[str],
) -> tuple[DimVec, Fraction | None]:
    """Zero-`eval()` dimensional AST evaluator returning (DimVec, exact_numeric_const_or_None)."""
    cleaned = _normalize_math_expr(expr_str)
    if not cleaned:
        raise ValueError("Formula expression cannot be empty")
    tree = ast.parse(cleaned, mode="eval")

    def walk(node: ast.AST) -> tuple[DimVec, Fraction | None]:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Boolean literal not allowed in physics formula")
            if isinstance(node.value, (int, float)):
                return DIM_ZERO, _as_fraction(node.value)
            raise ValueError(f"Unsupported constant {node.value!r}")
        if isinstance(node, ast.Name):
            name = node.id
            if name in var_dims:
                return var_dims[name], None
            if name in SI_BUILTIN_CONSTANTS:
                return tuple(Fraction(x) for x in SI_BUILTIN_CONSTANTS[name]), None  # type: ignore[return-value]
            raise ValueError(f"Undeclared variable '{name}' in formula; declare it in `variables`")
        if isinstance(node, ast.UnaryOp):
            d, c = walk(node.operand)
            if isinstance(node.op, ast.UAdd):
                return d, c
            if isinstance(node.op, ast.USub):
                return d, (-c if c is not None else None)
            raise ValueError(f"Unsupported unary op {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            dl, cl = walk(node.left)
            dr, cr = walk(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if dl != dr:
                    errors.append(
                        f"Incompatible dimensions in {'+' if isinstance(node.op, ast.Add) else '-'}: "
                        f"[{_format_dim_vec(dl)}] vs [{_format_dim_vec(dr)}]"
                    )
                val = (cl + cr if isinstance(node.op, ast.Add) else cl - cr) if (cl is not None and cr is not None) else None
                return dl, val
            if isinstance(node.op, ast.Mult):
                val = cl * cr if (cl is not None and cr is not None) else None
                return _dim_add(dl, dr), val
            if isinstance(node.op, ast.Div):
                val = (cl / cr) if (cl is not None and cr is not None and cr != 0) else None
                return _dim_sub(dl, dr), val
            if isinstance(node.op, ast.Pow):
                if dr != DIM_ZERO:
                    errors.append(
                        f"Exponent must be dimensionless, got [{_format_dim_vec(dr)}]"
                    )
                    return dl, None
                if dl == DIM_ZERO:
                    val = None
                    if cl is not None and cr is not None and cr.denominator == 1:
                        val = cl ** int(cr.numerator)
                    return DIM_ZERO, val
                if cr is None:
                    errors.append(
                        f"Non-constant exponent on dimensional quantity [{_format_dim_vec(dl)}] is not dimensionally fixed"
                    )
                    return dl, None
                return _dim_scale(dl, cr), None
            raise ValueError(f"Unsupported binary op {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("Only simple math function calls are allowed in dimensional formulas")
            fn = node.func.id
            if len(node.args) != 1:
                raise ValueError(f"Function '{fn}' takes exactly 1 argument")
            da, _ = walk(node.args[0])
            if fn == "sqrt":
                return _dim_scale(da, Fraction(1, 2)), None
            if fn == "cbrt":
                return _dim_scale(da, Fraction(1, 3)), None
            if fn == "abs":
                return da, None
            if fn in _DIM_TRANSCENDENTALS:
                if da != DIM_ZERO:
                    errors.append(
                        f"Transcendental function '{fn}(...)' requires dimensionless argument, got [{_format_dim_vec(da)}]"
                    )
                return DIM_ZERO, None
            raise ValueError(f"Unsupported function '{fn}' in dimensional formula")
        raise ValueError(f"Unsupported AST construct {type(node).__name__} in formula")

    return walk(tree)


def _exact_integer_nullspace(matrix: list[list[Fraction]]) -> tuple[int, list[list[int]]]:
    """Exact RREF over Q returning (rank, list of primitive integer nullspace basis vectors)."""
    if not matrix or not matrix[0]:
        return 0, []
    rows = len(matrix)
    cols = len(matrix[0])
    A = [list(r) for r in matrix]

    pivot_cols: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = None
        for i in range(r, rows):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        A[r] = [x / pv for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                fac = A[i][c]
                A[i] = [A[i][j] - fac * A[r][j] for j in range(cols)]
        pivot_cols.append(c)
        r += 1

    rank = len(pivot_cols)
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(cols) if c not in pivot_set]

    basis: list[list[int]] = []
    for fc in free_cols:
        vec_q = [Fraction(0)] * cols
        vec_q[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivot_cols):
            vec_q[pc] = -A[row_idx][fc]
        # Clear denominators -> primitive integer vector
        den_lcm = reduce(_lcm, [x.denominator for x in vec_q], 1)
        vec_int = [int((x * den_lcm).numerator) for x in vec_q]
        g = _gcd_list(vec_int)
        if g > 1:
            vec_int = [x // g for x in vec_int]
        # Canonical sign: first non-zero entry is positive
        for x in vec_int:
            if x != 0:
                if x < 0:
                    vec_int = [-y for y in vec_int]
                break
        basis.append(vec_int)
    return rank, basis


def _format_pi_group(var_names: list[str], exponents: list[int]) -> str:
    num_parts: list[str] = []
    den_parts: list[str] = []
    for name, e in zip(var_names, exponents):
        if e > 0:
            num_parts.append(name if e == 1 else f"{name}^{e}")
        elif e < 0:
            ae = -e
            den_parts.append(name if ae == 1 else f"{name}^{ae}")
    num_s = " * ".join(num_parts) if num_parts else "1"
    if not den_parts:
        return num_s
    den_s = " * ".join(den_parts)
    if len(den_parts) > 1:
        return f"{num_s} / ({den_s})"
    return f"{num_s} / {den_s}"


def _recognize_named_pi_group(var_dims: list[DimVec], exponents: list[int]) -> str | None:
    """Identify famous physics dimensionless numbers by dimensional signature of active terms."""
    active: list[tuple[tuple[int, ...], int]] = []
    for d, e in zip(var_dims, exponents):
        if e != 0 and all(x.denominator == 1 for x in d):
            active.append((tuple(int(x.numerator) for x in d), e))
    if not active:
        return None
    sig_pos = tuple(sorted(active))
    sig_neg = tuple(sorted((d, -e) for d, e in active))

    known: dict[str, list[tuple[tuple[int, ...], int]]] = {
        "Reynolds number (Re = rho * v * L / mu)": [
            (SI_QUANTITY_CATALOG["density"], 1),
            (SI_QUANTITY_CATALOG["velocity"], 1),
            (SI_QUANTITY_CATALOG["length"], 1),
            (SI_QUANTITY_CATALOG["dynamic_viscosity"], -1),
        ],
        "Pendulum period group (Pi = T^2 * g / L = (T * sqrt(g/L))^2)": [
            (SI_QUANTITY_CATALOG["time"], 2),
            (SI_QUANTITY_CATALOG["acceleration"], 1),
            (SI_QUANTITY_CATALOG["length"], -1),
        ],
        "Magnetic Reynolds number (Rm = mu0 * sigma * v * L)": [
            (SI_QUANTITY_CATALOG["permeability"], 1),
            (SI_QUANTITY_CATALOG["conductivity"], 1),
            (SI_QUANTITY_CATALOG["velocity"], 1),
            (SI_QUANTITY_CATALOG["length"], 1),
        ],
        "Plasma Beta group (beta ~ p * mu0 / B^2)": [
            (SI_QUANTITY_CATALOG["pressure"], 1),
            (SI_QUANTITY_CATALOG["permeability"], 1),
            (SI_QUANTITY_CATALOG["magnetic_field"], -2),
        ],
        "Alfven Mach squared (M_A^2 = v^2 * rho * mu0 / B^2)": [
            (SI_QUANTITY_CATALOG["velocity"], 2),
            (SI_QUANTITY_CATALOG["density"], 1),
            (SI_QUANTITY_CATALOG["permeability"], 1),
            (SI_QUANTITY_CATALOG["magnetic_field"], -2),
        ],
        "Froude squared (Fr^2 = v^2 / (g * L))": [
            (SI_QUANTITY_CATALOG["velocity"], 2),
            (SI_QUANTITY_CATALOG["acceleration"], -1),
            (SI_QUANTITY_CATALOG["length"], -1),
        ],
        "Weber number (We = rho * v^2 * L / sigma_st)": [
            (SI_QUANTITY_CATALOG["density"], 1),
            (SI_QUANTITY_CATALOG["velocity"], 2),
            (SI_QUANTITY_CATALOG["length"], 1),
            (SI_QUANTITY_CATALOG["surface_tension"], -1),
        ],
        "Strouhal number (St = f * L / v)": [
            (SI_QUANTITY_CATALOG["frequency"], 1),
            (SI_QUANTITY_CATALOG["length"], 1),
            (SI_QUANTITY_CATALOG["velocity"], -1),
        ],
    }
    for label, pattern in known.items():
        pat_sorted = tuple(sorted(pattern))
        if sig_pos == pat_sorted or sig_neg == pat_sorted:
            return label
    return None


def solve_dimensional_buckingham_pi(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3 dispatcher: SI formula homogeneity check, Buckingham-Pi nullspace, and catalog lookup."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if "formula" in params or ("lhs" in params and "rhs" in params):
            op = "check_formula"
        elif "variables" in params:
            op = "buckingham_pi"
        else:
            op = "catalog"

    if op in ("catalog", "lookup"):
        query = str(params.get("query", "")).lower().strip()
        if query:
            if query in SI_QUANTITY_CATALOG:
                vec = SI_QUANTITY_CATALOG[query]
                return {
                    "ok": True,
                    "mode": "dimensional_buckingham_pi",
                    "op": "catalog",
                    "quantity": query,
                    "base_order": list(SI_BASE_DIMS),
                    "exponents": list(vec),
                    "dimension_str": _format_dim_vec(tuple(Fraction(x) for x in vec)),  # type: ignore[arg-type]
                }
            return {"ok": False, "error": f"Unknown quantity '{query}' in SI catalog"}
        return {
            "ok": True,
            "mode": "dimensional_buckingham_pi",
            "op": "catalog",
            "base_order": list(SI_BASE_DIMS),
            "quantity_count": len(SI_QUANTITY_CATALOG),
            "quantities": {k: list(v) for k, v in sorted(SI_QUANTITY_CATALOG.items())},
        }

    if op in ("check_formula", "check_homogeneity", "verify_formula"):
        raw_vars = params.get("variables") or {}
        if not isinstance(raw_vars, dict):
            return {"ok": False, "error": "`variables` must be a dict mapping symbol -> quantity or 7-vector"}
        var_dims: dict[str, DimVec] = {
            str(k).strip(): _resolve_dim_spec(v, str(k).strip()) for k, v in raw_vars.items()
        }

        if "formula" in params and params["formula"]:
            f_str = str(params["formula"]).strip()
            if "=" in f_str:
                lhs_s, rhs_s = f_str.split("=", 1)
            else:
                lhs_s, rhs_s = f_str, None
        else:
            lhs_s = str(params.get("lhs", "")).strip()
            rhs_s = str(params.get("rhs", "")).strip() if params.get("rhs") is not None else None
        if not lhs_s:
            return {"ok": False, "error": "Provide `formula` (e.g. 'E = m * c**2') or `lhs`/`rhs`"}

        errors: list[str] = []
        lhs_dim, _ = _eval_dim_ast(lhs_s, var_dims, errors)
        if rhs_s is None:
            return {
                "ok": True,
                "mode": "dimensional_buckingham_pi",
                "op": "check_formula",
                "base_order": list(SI_BASE_DIMS),
                "homogeneous": len(errors) == 0,
                "expression_dimension": [_fmt_frac(x) for x in lhs_dim],
                "expression_dimension_str": _format_dim_vec(lhs_dim),
                "matching_quantities": _match_catalog_quantities(lhs_dim),
                "errors": errors,
            }

        rhs_dim, _ = _eval_dim_ast(rhs_s, var_dims, errors)
        diff = _dim_sub(lhs_dim, rhs_dim)
        sides_match = diff == DIM_ZERO
        if not sides_match:
            errors.append(
                f"LHS/RHS dimensional mismatch: LHS=[{_format_dim_vec(lhs_dim)}] vs "
                f"RHS=[{_format_dim_vec(rhs_dim)}], diff=[{_format_dim_vec(diff)}]"
            )
        homogeneous = len(errors) == 0
        return {
            "ok": True,
            "mode": "dimensional_buckingham_pi",
            "op": "check_formula",
            "base_order": list(SI_BASE_DIMS),
            "homogeneous": homogeneous,
            "sides_match": sides_match,
            "lhs_dimension": [_fmt_frac(x) for x in lhs_dim],
            "lhs_dimension_str": _format_dim_vec(lhs_dim),
            "lhs_matching_quantities": _match_catalog_quantities(lhs_dim),
            "rhs_dimension": [_fmt_frac(x) for x in rhs_dim],
            "rhs_dimension_str": _format_dim_vec(rhs_dim),
            "rhs_matching_quantities": _match_catalog_quantities(rhs_dim),
            "dimension_mismatch": [_fmt_frac(x) for x in diff],
            "errors": errors,
        }

    if op in ("buckingham_pi", "nullspace", "derive_pi_groups"):
        raw_vars = params.get("variables")
        if raw_vars is None:
            return {"ok": False, "error": "`variables` is required for buckingham_pi"}

        var_names: list[str] = []
        var_dims_list: list[DimVec] = []
        if isinstance(raw_vars, dict):
            for k, v in raw_vars.items():
                name = str(k).strip()
                var_names.append(name)
                var_dims_list.append(_resolve_dim_spec(v, name))
        elif isinstance(raw_vars, list):
            for item in raw_vars:
                if not isinstance(item, dict) or "name" not in item:
                    return {"ok": False, "error": "List entries in `variables` must be dicts with `name` and `quantity`/`dims`"}
                name = str(item["name"]).strip()
                var_names.append(name)
                var_dims_list.append(_resolve_dim_spec(item, name))
        else:
            return {"ok": False, "error": "`variables` must be a dict or list of variable spec dicts"}

        if len(var_names) == 0:
            return {"ok": False, "error": "`variables` cannot be empty"}
        if len(set(var_names)) != len(var_names):
            return {"ok": False, "error": "Duplicate variable names in `variables`"}

        target_var = str(params.get("target_variable", "")).strip() or None
        n = len(var_names)

        # Optional column permutation placing target_variable last so RREF isolates it as a free variable
        perm = list(range(n))
        if target_var is not None:
            if target_var not in var_names:
                return {"ok": False, "error": f"target_variable '{target_var}' not in variables"}
            t_idx = var_names.index(target_var)
            perm = [i for i in range(n) if i != t_idx] + [t_idx]

        # Build 7 x n dimensional matrix in permuted order
        mat_perm: list[list[Fraction]] = [
            [var_dims_list[perm[col]][row] for col in range(n)]
            for row in range(7)
        ]
        rank, basis_perm = _exact_integer_nullspace(mat_perm)

        # Unpermute each basis vector back to original variable order & re-canonicalize sign
        pi_groups: list[dict[str, Any]] = []
        all_verified = True
        for idx, vec_p in enumerate(basis_perm):
            vec = [0] * n
            for col_p, orig_col in enumerate(perm):
                vec[orig_col] = vec_p[col_p]
            # Canonical sign: if target_variable has non-zero exponent make it positive; else first non-zero positive
            if target_var is not None and vec[var_names.index(target_var)] < 0:
                vec = [-x for x in vec]
            elif target_var is None:
                for x in vec:
                    if x != 0:
                        if x < 0:
                            vec = [-y for y in vec]
                        break
            # Exact verification D * vec == 0
            dim_check = [
                sum(var_dims_list[j][row] * vec[j] for j in range(n))
                for row in range(7)
            ]
            is_dimless = all(v == 0 for v in dim_check)
            if not is_dimless:
                all_verified = False

            group_info: dict[str, Any] = {
                "name": f"Pi_{idx + 1}",
                "exponents": {vn: e for vn, e in zip(var_names, vec)},
                "vector": vec,
                "formula": _format_pi_group(var_names, vec),
                "verified_dimensionless": is_dimless,
            }
            recognized = _recognize_named_pi_group(var_dims_list, vec)
            if recognized is not None:
                group_info["recognized_group"] = recognized
            if target_var is not None:
                t_exp = vec[var_names.index(target_var)]
                if t_exp != 0:
                    unit_exps = {
                        vn: _fmt_frac(Fraction(e, t_exp))
                        for vn, e in zip(var_names, vec)
                    }
                    # Target scaling: target ~ prod_{j != t} var_j^(-e_j / t_exp)
                    rhs_factors = []
                    for vn, e in zip(var_names, vec):
                        if vn == target_var or e == 0:
                            continue
                        pow_f = Fraction(-e, t_exp)
                        rhs_factors.append(vn if pow_f == 1 else f"{vn}^({_fmt_frac(pow_f)})")
                    group_info["unit_target_exponents"] = unit_exps
                    group_info["target_scaling_law"] = (
                        f"{target_var} ~ " + (" * ".join(rhs_factors) if rhs_factors else "1")
                    )
            pi_groups.append(group_info)

        # Verify linear independence of basis vectors
        if pi_groups:
            basis_mat = [[Fraction(x) for x in g["vector"]] for g in pi_groups]
            basis_rank, _ = _exact_integer_nullspace(basis_mat)
            independent = basis_rank == len(pi_groups)
        else:
            independent = True

        return {
            "ok": True,
            "mode": "dimensional_buckingham_pi",
            "op": "buckingham_pi",
            "base_order": list(SI_BASE_DIMS),
            "variables": var_names,
            "dimensional_matrix": [
                [_fmt_frac(var_dims_list[j][row]) for j in range(n)]
                for row in range(7)
            ],
            "num_variables": n,
            "dimensional_rank": rank,
            "num_pi_groups": n - rank,
            "pi_groups": pi_groups,
            "all_groups_verified_dimensionless": all_verified,
            "basis_linearly_independent": independent,
            "certificate_sha256": _canonical_sha256(
                {"variables": var_names, "rank": rank, "pi_groups": [g["vector"] for g in pi_groups]}
            ),
        }

    return {
        "ok": False,
        "error": f"Unknown dimensional_buckingham_pi op '{op}'; expected 'check_formula', 'buckingham_pi', or 'catalog'",
    }


# ===========================================================================
# MODE 4: ISOLATED HOARE CONTRACT CHECKER (BOUNDED MODEL CHECK + SHRINKING)
# ===========================================================================
_HOARE_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "fractions",
        "decimal",
        "itertools",
        "functools",
        "collections",
        "bisect",
        "heapq",
        "string",
        "re",
        "typing",
        "statistics",
        "copy",
        "operator",
    }
)

_HOARE_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__code__",
        "__closure__",
        "__class__",
        "__dict__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__reduce__",
        "__reduce_ex__",
    }
)

_HOARE_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "memoryview",
    }
)


def _static_audit_hoare_ast(code: str, predicates: list[str], func_name: str | None) -> str:
    """Static AST security & syntax verification in parent process (zero execution)."""
    if not code or not code.strip():
        raise ValueError("`code` (Python function source) cannot be empty")
    if len(code) > 40_000:
        raise ValueError("`code` exceeds 40 KB safety cap")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in `code`: {exc}") from exc

    top_defs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            top_defs.append(node.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _HOARE_ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import '{alias.name}' in isolated Hoare sandbox")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _HOARE_ALLOWED_IMPORTS:
                raise ValueError(f"Disallowed from-import '{node.module}' in isolated Hoare sandbox")
        elif isinstance(node, ast.Attribute):
            if node.attr in _HOARE_FORBIDDEN_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__")):
                raise ValueError(f"Disallowed dunder attribute access '{node.attr}' in Hoare sandbox")
        elif isinstance(node, ast.Name):
            if node.id in _HOARE_FORBIDDEN_CALLS:
                raise ValueError(f"Disallowed identifier '{node.id}' in Hoare sandbox")

    for idx, pred in enumerate(predicates):
        if len(pred) > 4000:
            raise ValueError(f"Predicate #{idx} exceeds length cap")
        try:
            ptree = ast.parse(pred, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Syntax error in predicate '{pred}': {exc}") from exc
        for node in ast.walk(ptree):
            if isinstance(node, ast.Attribute):
                if node.attr in _HOARE_FORBIDDEN_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__")):
                    raise ValueError(f"Disallowed dunder attribute '{node.attr}' in predicate")
            elif isinstance(node, ast.Name):
                if node.id in _HOARE_FORBIDDEN_CALLS:
                    raise ValueError(f"Disallowed identifier '{node.id}' in predicate")

    resolved_name = (func_name or "").strip()
    if not resolved_name:
        if len(top_defs) == 1:
            resolved_name = top_defs[0]
        else:
            raise ValueError(
                f"Specify `function_name` explicitly (found top-level defs: {top_defs})"
            )
    elif resolved_name not in top_defs:
        raise ValueError(f"Function '{resolved_name}' not found among top-level defs: {top_defs}")

    return resolved_name


def _normalize_arg_specs(raw_specs: Any) -> list[dict[str, Any]]:
    """Normalize `arg_specs` into a deterministic ordered list of typed parameter specs."""
    specs: list[dict[str, Any]] = []
    if isinstance(raw_specs, dict):
        for k, v in raw_specs.items():
            if isinstance(v, str):
                specs.append({"name": str(k), "type": v.strip().lower()})
            elif isinstance(v, dict):
                entry = dict(v)
                entry["name"] = str(k)
                entry["type"] = str(entry.get("type", "int")).strip().lower()
                specs.append(entry)
            else:
                raise ValueError(f"Invalid arg_spec for '{k}': {v!r}")
    elif isinstance(raw_specs, list):
        for item in raw_specs:
            if not isinstance(item, dict) or "name" not in item:
                raise ValueError("List `arg_specs` items must be dicts with `name` and `type`")
            entry = dict(item)
            entry["name"] = str(entry["name"])
            entry["type"] = str(entry.get("type", "int")).strip().lower()
            specs.append(entry)
    else:
        raise ValueError("`arg_specs` must be a dict or list of parameter specifications")
    return specs


# Self-contained hardened subprocess harness script (runs under python3 -B -P -s with stripped env)
_HOARE_HARNESS_SCRIPT = r'''
import ast
import copy
import json
import math
import random
import resource
import sys

def _main():
    raw = sys.stdin.read()
    cfg = json.loads(raw)

    cpu_limit = int(cfg["cpu_limit_sec"])
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except (ValueError, OSError):
        pass

    allowed_imports = set(cfg["allowed_imports"])
    real_import = __import__

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if level != 0 or root not in allowed_imports:
            raise ImportError(f"Import '{name}' is blocked in isolated Hoare sandbox")
        return real_import(name, globals, locals, fromlist, level)

    safe_builtins = {
        "__import__": safe_import,
        "abs": abs, "all": all, "any": any, "ascii": ascii, "bin": bin,
        "bool": bool, "bytearray": bytearray, "bytes": bytes, "callable": callable,
        "chr": chr, "complex": complex, "dict": dict, "divmod": divmod,
        "enumerate": enumerate, "filter": filter, "float": float, "format": format,
        "frozenset": frozenset, "hash": hash, "hex": hex, "int": int,
        "isinstance": isinstance, "issubclass": issubclass, "iter": iter,
        "len": len, "list": list, "map": map, "max": max, "min": min,
        "next": next, "object": object, "oct": oct, "ord": ord, "pow": pow,
        "range": range, "repr": repr, "reversed": reversed, "round": round,
        "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
        "tuple": tuple, "type": type, "zip": zip,
        "ArithmeticError": ArithmeticError, "AssertionError": AssertionError,
        "AttributeError": AttributeError, "Exception": Exception,
        "IndexError": IndexError, "KeyError": KeyError, "LookupError": LookupError,
        "NotImplementedError": NotImplementedError, "OverflowError": OverflowError,
        "RuntimeError": RuntimeError, "StopIteration": StopIteration,
        "TypeError": TypeError, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
        "True": True, "False": False, "None": None,
    }

    user_ns = {"__builtins__": safe_builtins, "math": math}
    code_obj = compile(ast.parse(cfg["code"], mode="exec"), "<user_code>", "exec")
    exec(code_obj, user_ns, user_ns)

    fn = user_ns[cfg["function_name"]]
    pre_code = compile(ast.parse(cfg["precondition"], mode="eval"), "<precondition>", "eval")
    post_codes = [
        (p, compile(ast.parse(p, mode="eval"), f"<postcondition_{i}>", "eval"))
        for i, p in enumerate(cfg["postconditions"])
    ]
    inv_codes = [
        (p, compile(ast.parse(p, mode="eval"), f"<invariant_{i}>", "eval"))
        for i, p in enumerate(cfg["invariants"])
    ]
    forbid_mutation = bool(cfg.get("forbid_input_mutation", False))
    allow_exceptions = bool(cfg.get("allow_exceptions", False))

    arg_specs = cfg["arg_specs"]
    arg_names = [s["name"] for s in arg_specs]
    rng = random.Random(int(cfg["seed"]))

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def edge_values(spec):
        t = spec["type"]
        if t == "int":
            lo = int(spec.get("min_val", -20))
            hi = int(spec.get("max_val", 20))
            base = [0, 1, -1, 2, -2, lo, hi, lo + 1, hi - 1, 5, -5, 10, -10]
            out = []
            for x in base:
                cx = clamp(x, lo, hi)
                if cx not in out:
                    out.append(cx)
            return out
        if t == "float":
            lo = float(spec.get("min_val", -20.0))
            hi = float(spec.get("max_val", 20.0))
            base = [0.0, 1.0, -1.0, 0.5, -0.5, 1e-6, -1e-6, lo, hi, (lo + hi) / 2.0]
            out = []
            for x in base:
                cx = clamp(x, lo, hi)
                if cx not in out:
                    out.append(cx)
            return out
        if t == "bool":
            return [False, True]
        if t == "str":
            min_l = int(spec.get("min_len", 0))
            max_l = int(spec.get("max_len", 10))
            alpha = str(spec.get("alphabet", "abc"))
            ch0 = alpha[0] if alpha else "a"
            ch1 = alpha[1] if len(alpha) > 1 else ch0
            cands = ["", ch0, ch1, ch0 + ch0, ch0 + ch1, ch1 + ch0, ch0 + ch1 + ch0, ch0 * min(max_l, 5)]
            out = []
            for s in cands:
                if min_l <= len(s) <= max_l and s not in out:
                    out.append(s)
            if not out:
                out.append(ch0 * min_l)
            return out
        if t in ("list", "list[int]", "list[float]", "list[str]", "list[bool]"):
            min_l = int(spec.get("min_len", 0))
            max_l = int(spec.get("max_len", 8))
            want_sorted = bool(spec.get("sorted", False))
            if t in ("list", "list[int]"):
                lo = int(spec.get("min_val", -10))
                hi = int(spec.get("max_val", 10))
                z = clamp(0, lo, hi)
                o = clamp(1, lo, hi)
                m = clamp(-1, lo, hi)
                raw_lists = [
                    [], [z], [o], [lo], [hi],
                    [z, z], [m, o], [o, m], [lo, hi],
                    [m, z, o], [o, z, m], [lo, z, hi],
                    [clamp(1, lo, hi), clamp(2, lo, hi), clamp(3, lo, hi), clamp(4, lo, hi)],
                ]
            elif t == "list[float]":
                lo = float(spec.get("min_val", -10.0))
                hi = float(spec.get("max_val", 10.0))
                z = clamp(0.0, lo, hi)
                o = clamp(1.0, lo, hi)
                raw_lists = [[], [z], [o], [lo, hi], [hi, lo], [lo, z, hi]]
            elif t == "list[bool]":
                raw_lists = [[], [False], [True], [False, True], [True, False], [False, False]]
            else:
                raw_lists = [[], [""], ["a"], ["a", "b"], ["b", "a"], ["a", "a"]]
            out = []
            for lst in raw_lists:
                if min_l <= len(lst) <= max_l:
                    cand = sorted(lst) if want_sorted else lst
                    if cand not in out:
                        out.append(cand)
            if not out:
                elem = 0 if "int" in t or t == "list" else (0.0 if "float" in t else (False if "bool" in t else "a"))
                out.append([elem] * min_l)
            return out
        raise ValueError(f"Unsupported arg_spec type '{t}'")

    def rand_value(spec):
        t = spec["type"]
        if t == "int":
            return rng.randint(int(spec.get("min_val", -20)), int(spec.get("max_val", 20)))
        if t == "float":
            lo = float(spec.get("min_val", -20.0))
            hi = float(spec.get("max_val", 20.0))
            return round(rng.uniform(lo, hi), 4)
        if t == "bool":
            return rng.choice([False, True])
        if t == "str":
            min_l = int(spec.get("min_len", 0))
            max_l = int(spec.get("max_len", 10))
            alpha = str(spec.get("alphabet", "abcde")) or "a"
            ln = rng.randint(min_l, max_l)
            return "".join(rng.choice(alpha) for _ in range(ln))
        if t in ("list", "list[int]"):
            min_l = int(spec.get("min_len", 0))
            max_l = int(spec.get("max_len", 10))
            lo = int(spec.get("min_val", -15))
            hi = int(spec.get("max_val", 15))
            ln = rng.randint(min_l, max_l)
            arr = [rng.randint(lo, hi) for _ in range(ln)]
            if spec.get("sorted", False):
                arr.sort()
            return arr
        if t == "list[float]":
            min_l = int(spec.get("min_len", 0))
            max_l = int(spec.get("max_len", 10))
            lo = float(spec.get("min_val", -15.0))
            hi = float(spec.get("max_val", 15.0))
            ln = rng.randint(min_l, max_l)
            arr = [round(rng.uniform(lo, hi), 4) for _ in range(ln)]
            if spec.get("sorted", False):
                arr.sort()
            return arr
        if t == "list[bool]":
            min_l = int(spec.get("min_len", 0))
            max_l = int(spec.get("max_len", 8))
            arr = [rng.choice([False, True]) for _ in range(rng.randint(min_l, max_l))]
            if spec.get("sorted", False):
                arr.sort()
            return arr
        if t == "list[str]":
            min_l = int(spec.get("min_len", 0))
            max_l = int(spec.get("max_len", 8))
            alpha = str(spec.get("alphabet", "abc")) or "a"
            arr = ["".join(rng.choice(alpha) for _ in range(rng.randint(0, 4))) for _ in range(rng.randint(min_l, max_l))]
            if spec.get("sorted", False):
                arr.sort()
            return arr
        raise ValueError(f"Unsupported arg_spec type '{t}'")

    def build_cases():
        cases = []
        # 1. Explicit cases first
        for ec in cfg.get("explicit_cases", []):
            if isinstance(ec, dict):
                cases.append(dict(ec))
            elif isinstance(ec, list) and len(ec) == len(arg_names):
                cases.append({k: v for k, v in zip(arg_names, ec)})

        # 2. Deterministic edge cases (full Cartesian if small, else pairwise/zipped)
        if arg_specs:
            edges_per_arg = [edge_values(s) for s in arg_specs]
            prod_size = 1
            for el in edges_per_arg:
                prod_size *= max(1, len(el))
            if prod_size <= 250:
                combos = [()]
                for el in edges_per_arg:
                    combos = [c + (v,) for c in combos for v in el]
                for tup in combos:
                    cases.append({k: copy.deepcopy(v) for k, v in zip(arg_names, tup)})
            else:
                max_e = max(len(el) for el in edges_per_arg)
                for i in range(max_e):
                    cases.append({k: copy.deepcopy(el[i % len(el)]) for k, el in zip(arg_names, edges_per_arg)})
                # Boundary combinations of first/last edge values
                for i in range(len(arg_specs)):
                    for v in edges_per_arg[i]:
                        row = {k: copy.deepcopy(el[0]) for k, el in zip(arg_names, edges_per_arg)}
                        row[arg_names[i]] = copy.deepcopy(v)
                        cases.append(row)

            # 3. Seeded fuzz cases (with smart cross-arg element mining for list + scalar pairs)
            num_fuzz = int(cfg.get("num_fuzz_cases", 200))
            list_int_args = [s["name"] for s in arg_specs if s["type"] in ("list", "list[int]")]
            int_args = [s["name"] for s in arg_specs if s["type"] == "int"]
            for fidx in range(num_fuzz):
                row = {s["name"]: rand_value(s) for s in arg_specs}
                # On half the fuzz cases when a list[int] and scalar int coexist, mine list boundaries
                if list_int_args and int_args and (fidx % 2 == 0):
                    lst = row[list_int_args[0]]
                    if lst:
                        pick_mode = (fidx // 2) % 5
                        if pick_mode == 0:
                            row[int_args[0]] = lst[0]
                        elif pick_mode == 1:
                            row[int_args[0]] = lst[-1]
                        elif pick_mode == 2:
                            row[int_args[0]] = lst[len(lst) // 2]
                        elif pick_mode == 3:
                            row[int_args[0]] = lst[0] - 1
                        else:
                            row[int_args[0]] = lst[-1] + 1
                cases.append(row)
        return cases

    def eval_pre(case_args):
        ns = {"__builtins__": safe_builtins, "math": math}
        ns.update(copy.deepcopy(case_args))
        return bool(eval(pre_code, ns, ns))

    def check_case(case_args):
        """Returns None if passes, or failure dict if violates contract."""
        pre_ok = eval_pre(case_args)
        if not pre_ok:
            return "SKIP"
        old_args = copy.deepcopy(case_args)
        call_args = copy.deepcopy(case_args)
        try:
            res = fn(**call_args)
        except Exception as exc:
            if allow_exceptions:
                return None
            return {
                "violation_type": "exception",
                "violated_predicate": None,
                "exception": f"{type(exc).__name__}: {exc}",
                "actual_result": None,
                "inputs": old_args,
            }

        mutated = [k for k in arg_names if call_args[k] != old_args[k]]
        if forbid_mutation and mutated:
            return {
                "violation_type": "input_mutation",
                "violated_predicate": f"forbid_input_mutation({mutated})",
                "exception": None,
                "actual_result": res,
                "inputs": old_args,
                "mutated_inputs": mutated,
            }

        ns = {"__builtins__": safe_builtins, "math": math, "result": res}
        for k in arg_names:
            ns[k] = call_args[k]
            ns[f"old_{k}"] = old_args[k]
            ns[f"after_{k}"] = call_args[k]

        for p_str, p_code in post_codes:
            try:
                ok = bool(eval(p_code, ns, ns))
            except Exception as exc:
                return {
                    "violation_type": "postcondition_error",
                    "violated_predicate": p_str,
                    "exception": f"{type(exc).__name__}: {exc}",
                    "actual_result": res,
                    "inputs": old_args,
                }
            if not ok:
                return {
                    "violation_type": "postcondition",
                    "violated_predicate": p_str,
                    "exception": None,
                    "actual_result": res,
                    "inputs": old_args,
                }

        for p_str, p_code in inv_codes:
            try:
                ok = bool(eval(p_code, ns, ns))
            except Exception as exc:
                return {
                    "violation_type": "invariant_error",
                    "violated_predicate": p_str,
                    "exception": f"{type(exc).__name__}: {exc}",
                    "actual_result": res,
                    "inputs": old_args,
                }
            if not ok:
                return {
                    "violation_type": "invariant",
                    "violated_predicate": p_str,
                    "exception": None,
                    "actual_result": res,
                    "inputs": old_args,
                }
        return None

    def shrink_candidates(val, spec):
        t = spec["type"]
        if t == "int":
            lo = int(spec.get("min_val", -10**9))
            hi = int(spec.get("max_val", 10**9))
            cands = []
            if val != 0 and lo <= 0 <= hi:
                cands.append(0)
            if abs(val) > 1:
                half = int(val / 2)
                if lo <= half <= hi and half != val:
                    cands.append(half)
            step = val - 1 if val > 0 else val + 1
            if val != 0 and lo <= step <= hi:
                cands.append(step)
            return cands
        if t == "float":
            cands = []
            if val != 0.0:
                cands.append(0.0)
                if abs(val) > 1e-3:
                    cands.append(round(val / 2.0, 2))
                r1 = round(val, 1)
                if r1 != val:
                    cands.append(r1)
            return cands
        if t == "bool":
            return [False] if val is True else []
        if t == "str":
            min_l = int(spec.get("min_len", 0))
            cands = []
            if len(val) > min_l:
                if min_l == 0:
                    cands.append("")
                if len(val) > min_l + 1:
                    cands.append(val[: max(min_l, len(val) // 2)])
                    cands.append(val[len(val) // 2 :])
                for i in range(len(val)):
                    sub = val[:i] + val[i + 1 :]
                    if len(sub) >= min_l:
                        cands.append(sub)
            return cands
        if t.startswith("list"):
            min_l = int(spec.get("min_len", 0))
            cands = []
            if len(val) > min_l:
                if min_l == 0:
                    cands.append([])
                if len(val) > min_l + 1:
                    h = max(min_l, len(val) // 2)
                    cands.append(val[:h])
                    cands.append(val[len(val) - h :])
                for i in range(len(val)):
                    sub = val[:i] + val[i + 1 :]
                    if len(sub) >= min_l:
                        cands.append(sub)
            # Shrink individual elements
            if t in ("list", "list[int]"):
                elem_spec = {"type": "int", "min_val": spec.get("min_val", -10**9), "max_val": spec.get("max_val", 10**9)}
            elif t == "list[float]":
                elem_spec = {"type": "float"}
            elif t == "list[bool]":
                elem_spec = {"type": "bool"}
            else:
                elem_spec = {"type": "str", "min_len": 0}
            for i, el in enumerate(val):
                for sc in shrink_candidates(el, elem_spec):
                    nxt = list(val)
                    nxt[i] = sc
                    if spec.get("sorted", False):
                        nxt.sort()
                    if nxt != val:
                        cands.append(nxt)
            return cands
        return []

    def _replace_int_everywhere(inputs_dict, old_v, new_v, spec_map):
        out = {}
        changed = False
        for k, val in inputs_dict.items():
            t = spec_map[k]["type"]
            lo = int(spec_map[k].get("min_val", -10**9))
            hi = int(spec_map[k].get("max_val", 10**9))
            if t == "int" and val == old_v and lo <= new_v <= hi:
                out[k] = new_v
                changed = True
            elif t in ("list", "list[int]") and isinstance(val, list) and old_v in val and lo <= new_v <= hi:
                nxt = [new_v if x == old_v else x for x in val]
                if spec_map[k].get("sorted", False):
                    nxt.sort()
                out[k] = nxt
                changed = True
            else:
                out[k] = copy.deepcopy(val)
        return out if changed else None

    def shrink_failure(fail_info):
        cur_fail = fail_info
        spec_map = {s["name"]: s for s in arg_specs}
        steps = 0
        improved = True
        while improved and steps < 250:
            improved = False
            cur_inputs = cur_fail["inputs"]
            for name in arg_names:
                spec = spec_map[name]
                for cand_val in shrink_candidates(cur_inputs[name], spec):
                    steps += 1
                    if steps >= 250:
                        break
                    trial = copy.deepcopy(cur_inputs)
                    trial[name] = cand_val
                    res = check_case(trial)
                    if isinstance(res, dict):
                        cur_fail = res
                        improved = True
                        break
                if improved:
                    break
            # Coupled multi-argument shrink: simultaneously shrink shared non-zero ints (e.g. arr=[7], target=7 -> [0], 0)
            if not improved and len(arg_names) >= 2 and steps < 250:
                seen_ints = set()
                for k, val in cur_inputs.items():
                    t = spec_map[k]["type"]
                    if t == "int" and val != 0:
                        seen_ints.add(val)
                    elif t in ("list", "list[int]") and isinstance(val, list):
                        for x in val:
                            if x != 0:
                                seen_ints.add(x)
                for old_v in sorted(seen_ints, key=lambda x: (-abs(x), x)):
                    targets = [0]
                    if abs(old_v) > 1:
                        targets.append(int(old_v / 2))
                    targets.append(old_v - 1 if old_v > 0 else old_v + 1)
                    for new_v in targets:
                        if new_v == old_v:
                            continue
                        trial = _replace_int_everywhere(cur_inputs, old_v, new_v, spec_map)
                        if trial is None:
                            continue
                        steps += 1
                        if steps >= 250:
                            break
                        res = check_case(trial)
                        if isinstance(res, dict):
                            cur_fail = res
                            improved = True
                            break
                    if improved or steps >= 250:
                        break
        return cur_fail, steps

    cases = build_cases()
    cases_generated = len(cases)
    cases_skipped = 0
    cases_tested = 0
    cases_passed = 0

    for c_args in cases:
        outcome = check_case(c_args)
        if outcome == "SKIP":
            cases_skipped += 1
            continue
        cases_tested += 1
        if outcome is None:
            cases_passed += 1
            continue
        # Counterexample found -> deterministically shrink to minimal counterexample
        initial_ce = copy.deepcopy(outcome["inputs"])
        shrunk, shrink_steps = shrink_failure(outcome)
        print(json.dumps({
            "status": "COUNTEREXAMPLE_FOUND",
            "verified": False,
            "cases_generated": cases_generated,
            "cases_skipped_precondition": cases_skipped,
            "cases_tested": cases_tested,
            "cases_passed": cases_passed,
            "counterexample": shrunk["inputs"],
            "initial_counterexample": initial_ce,
            "shrink_steps": shrink_steps,
            "violation_type": shrunk["violation_type"],
            "violated_predicate": shrunk["violated_predicate"],
            "actual_result": repr(shrunk["actual_result"]) if not isinstance(shrunk["actual_result"], (int, float, bool, str, list, dict, type(None))) else shrunk["actual_result"],
            "exception": shrunk.get("exception"),
        }))
        return

    if cases_tested == 0:
        print(json.dumps({
            "status": "VACUOUS_PRECONDITION",
            "verified": False,
            "cases_generated": cases_generated,
            "cases_skipped_precondition": cases_skipped,
            "cases_tested": 0,
            "cases_passed": 0,
            "error": "0 generated inputs satisfied the precondition; cannot issue a non-vacuous certificate",
        }))
        return

    print(json.dumps({
        "status": "VERIFIED_BOUNDED",
        "verified": True,
        "cases_generated": cases_generated,
        "cases_skipped_precondition": cases_skipped,
        "cases_tested": cases_tested,
        "cases_passed": cases_passed,
    }))

if __name__ == "__main__":
    _main()
'''


def solve_hoare_contract_checker(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 4: Hardened isolated subprocess Hoare contract checker with shrinking & SHA-256 receipt."""
    code = str(params.get("code") or params.get("source_code") or "")
    func_name_raw = params.get("function_name") or params.get("func_name")
    precondition = str(params.get("precondition", "True") or "True").strip()

    raw_post = params.get("postcondition", params.get("postconditions"))
    if raw_post is None:
        return {"ok": False, "error": "`postcondition` (string or list of strings) is required"}
    postconditions = [str(raw_post).strip()] if isinstance(raw_post, str) else [str(p).strip() for p in raw_post]
    postconditions = [p for p in postconditions if p]
    if not postconditions:
        return {"ok": False, "error": "`postcondition` cannot be empty"}

    raw_inv = params.get("invariant", params.get("invariants"))
    if raw_inv is None:
        invariants: list[str] = []
    elif isinstance(raw_inv, str):
        invariants = [raw_inv.strip()] if raw_inv.strip() else []
    else:
        invariants = [str(p).strip() for p in raw_inv if str(p).strip()]

    raw_specs = params.get("arg_specs", params.get("param_types"))
    if raw_specs is None:
        return {"ok": False, "error": "`arg_specs` (dict or list of typed parameter specs) is required"}
    arg_specs = _normalize_arg_specs(raw_specs)

    func_name = _static_audit_hoare_ast(code, [precondition] + postconditions + invariants, func_name_raw)

    seed = _as_strict_int(params.get("seed", 42), "seed")
    num_fuzz = min(max(_as_strict_int(params.get("num_fuzz_cases", 200), "num_fuzz_cases"), 0), 2000)
    timeout_sec = min(max(_as_finite_float(params.get("timeout_sec", 3.0), "timeout_sec"), 0.2), 10.0)
    cpu_limit_sec = max(1, int(math.ceil(timeout_sec)))
    explicit_cases = list(params.get("explicit_cases", []))
    forbid_mutation = bool(params.get("forbid_input_mutation", False))
    allow_exceptions = bool(params.get("allow_exceptions", False))

    payload = {
        "code": code,
        "function_name": func_name,
        "precondition": precondition,
        "postconditions": postconditions,
        "invariants": invariants,
        "arg_specs": arg_specs,
        "explicit_cases": explicit_cases,
        "num_fuzz_cases": num_fuzz,
        "seed": seed,
        "cpu_limit_sec": cpu_limit_sec,
        "allowed_imports": sorted(_HOARE_ALLOWED_IMPORTS),
        "forbid_input_mutation": forbid_mutation,
        "allow_exceptions": allow_exceptions,
    }

    isolation_meta = {
        "python_flags": ["-B", "-P", "-s"],
        "stripped_env": True,
        "rlimit_cpu_sec": cpu_limit_sec,
        "rlimit_fsize_bytes": 0,
        "timeout_sec": timeout_sec,
    }
    code_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()

    cmd = [sys.executable, "-B", "-P", "-s", "-c", _HOARE_HARNESS_SCRIPT]
    stripped_env = {
        "PATH": "",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }

    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=stripped_env,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": True,
            "mode": "hoare_contract_checker",
            "function_name": func_name,
            "status": "TIMEOUT",
            "verified": False,
            "error": f"Isolated subprocess exceeded timeout ({timeout_sec}s)",
            "code_sha256": code_sha256,
            "isolation": isolation_meta,
        }

    if proc.returncode != 0:
        stderr_snip = (proc.stderr or "").strip()[-800:]
        is_cpu = proc.returncode in (-24, 152, 137, -9)  # SIGXCPU / SIGKILL
        return {
            "ok": True,
            "mode": "hoare_contract_checker",
            "function_name": func_name,
            "status": "RESOURCE_LIMIT" if is_cpu else "SANDBOX_ERROR",
            "verified": False,
            "returncode": proc.returncode,
            "error": stderr_snip or f"Subprocess exited with code {proc.returncode}",
            "code_sha256": code_sha256,
            "isolation": isolation_meta,
        }

    stdout_text = (proc.stdout or "").strip()
    if not stdout_text:
        return {
            "ok": False,
            "mode": "hoare_contract_checker",
            "error": "Isolated subprocess produced empty output",
            "isolation": isolation_meta,
        }
    # Parse last JSON line (in case user code printed anything via print? Note print isn't in safe_builtins!)
    last_line = stdout_text.splitlines()[-1]
    result = json.loads(last_line)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "hoare_contract_checker",
        "function_name": func_name,
        "seed": seed,
        "code_sha256": code_sha256,
        "isolation": isolation_meta,
        **result,
    }

    if out.get("status") == "VERIFIED_BOUNDED" and out.get("verified") is True:
        receipt_body = {
            "code_sha256": code_sha256,
            "function_name": func_name,
            "precondition": precondition,
            "postconditions": postconditions,
            "invariants": invariants,
            "arg_specs": arg_specs,
            "seed": seed,
            "cases_tested": out["cases_tested"],
            "cases_passed": out["cases_passed"],
            "status": "VERIFIED_BOUNDED",
        }
        out["receipt_sha256"] = _canonical_sha256(receipt_body)
    else:
        out["receipt_sha256"] = None

    return out


# ===========================================================================
# UNIFIED DISPATCHERS
# ===========================================================================
def tool_formal_proof_and_invariant_engine(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct (mode, params) dispatcher matching tool_optimization_graph_oracle style."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "`params` must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "sat_and_resolution_cert":
            return _to_json_safe(solve_sat_and_resolution_cert(params))
        if m == "symbolic_induction_and_sos":
            return _to_json_safe(solve_symbolic_induction_and_sos(params))
        if m == "dimensional_buckingham_pi":
            return _to_json_safe(solve_dimensional_buckingham_pi(params))
        if m == "hoare_contract_checker":
            return _to_json_safe(solve_hoare_contract_checker(params))
        return {
            "ok": False,
            "error": (
                f"Unknown formal_proof_and_invariant_engine mode '{mode}'; expected one of: "
                "sat_and_resolution_cert, symbolic_induction_and_sos, "
                "dimensional_buckingham_pi, hoare_contract_checker"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_formal_proof_and_invariant_engine(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_formal_proof_and_invariant_engine(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
