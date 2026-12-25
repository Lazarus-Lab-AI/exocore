#!/usr/bin/env python3
"""Zero-Contamination Self-Play Curriculum & Verifiable Hard-Negative RSI Problem Generator.

Grounded in Self-Play Theorem Proving (STP, arXiv:2502.00212) and Absolute-Zero
self-play principles for the ExoCore Super-Engine Stack.

Core architecture (100% Python stdlib + NumPy; zero `scipy`; zero `eval`/`exec`;
strictly 0.0% base model weight mutation):

  1. Six Parameterized Deterministic-Verifier Task Generators
     (`generate_curriculum_batch(seed, domains, difficulty, count)`):
       - `number_theory_crt`: Coprime & non-coprime generalized CRT systems,
         linear Diophantine congruences, Bézout witnesses, and large modular
         exponentiation solved exactly via extended GCD.
       - `graph_shortest_maxflow`: Weighted DAGs, cyclic directed graphs,
         directed max-flow / min-cut duality networks, and widest-path
         bottleneck problems solved exactly via Dijkstra & Edmonds-Karp.
       - `physics_relativity_circuits`: Series RLC resonance, CCM synchronous
         Buck converters, special-relativistic kinematics & invariant mass, and
         relativistic MHD Alfvén plasma waves solved via closed-form SI physics.
       - `deontic_sql_logic`: Multi-rule defeasible deontic (O/P/F) precedence,
         lex specialis, Dung-style chained reinstatement, conflict detection,
         and in-memory SQLite + exact `Decimal` (ROUND_HALF_EVEN) financial
         ledger discrepancy reconciliation.
       - `buggy_code_repair`: Parameterized subtle off-by-one, interval,
         token-bucket, DP, topological-heap, and TTL-LRU Python repair tasks
         verified inside an isolated `python3 -I -B -` subprocess (zero disk
         temp files, zero `eval`/`exec`, AST-sandboxed).
       - `matrix_control_stability`: Unimodular-transformed exact dyadic
         continuous (Hurwitz) & discrete (Schur) LTI state-space matrices with
         exact trace, determinant, eigenvalue margin, Kalman controllability
         rank, and Kronecker discrete Lyapunov SPD verification.

  2. Adaptive Frontier Difficulty Controller (`AdaptiveCurriculumScheduler`):
       - Tracks per-domain rolling pass rates across
         `easy -> medium -> hard -> olympiad`.
       - Escalates when rolling pass rate > 0.80, holds steady in the
         high-learning 0.35-0.75 frontier sweet spot (and [0.20, 0.80] deadband),
         and de-escalates when rolling pass rate < 0.20.

  3. Zero-Mutation RSI Lesson Distiller (`run_selfplay_rsi_cycle`) &
     Tamper-Evident SHA-256 Receipt (`verify_curriculum_receipt`):
       - Runs pluggable solver & repair callbacks over fresh zero-contamination
         batches, grades every answer deterministically, distills verified
         failure-to-fix lessons ONLY when repaired candidates genuinely pass
         the deterministic verifier, feeds them into `EpisodicMemoryVault`
         (`rsi_episodic_memory_compiler.py`) while quarantining unverified
         attempts, and seals a tamper-evident SHA-256 session receipt.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import heapq
import hmac
import inspect
import json
import math
import random
import sqlite3
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from exocore.engines.superstack import rsi_episodic_memory_compiler as emc


# ---------------------------------------------------------------------------
# Schema Versions, Domains, Difficulty Tiers & Physical Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "exocore.superstack.selfplay_curriculum_generator.v1"
PROBLEM_SCHEMA_VERSION = "exocore.superstack.selfplay_problem.v1"
RECEIPT_SCHEMA_VERSION = "exocore.superstack.selfplay_curriculum_receipt.v1"
CYCLE_SCHEMA_VERSION = "exocore.superstack.selfplay_rsi_cycle.v1"

DIFFICULTY_TIERS: tuple[str, ...] = ("easy", "medium", "hard", "olympiad")
DIFFICULTY_INDEX: dict[str, int] = {tier: idx for idx, tier in enumerate(DIFFICULTY_TIERS)}

SUPPORTED_DOMAINS: tuple[str, ...] = (
    "number_theory_crt",
    "graph_shortest_maxflow",
    "physics_relativity_circuits",
    "deontic_sql_logic",
    "buggy_code_repair",
    "matrix_control_stability",
)

# Exact CODATA 2018/2022 SI physical constants
C_LIGHT: float = 299_792_458.0  # m/s (exact)
MU_0: float = 4.0 * math.pi * 1e-7  # H/m
K_BOLTZMANN: float = 1.380_649e-23  # J/K (exact)
E_CHARGE: float = 1.602_176_634e-19  # C (exact)
M_PROTON: float = 1.672_621_923_69e-27  # kg
M_ELECTRON: float = 9.109_383_701_5e-31  # kg

# Safe stdlib imports permitted in candidate repaired Python snippets
_ALLOWED_REPAIR_IMPORTS: frozenset[str] = frozenset(
    {
        "bisect",
        "collections",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "typing",
    }
)

_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "vars",
    }
)

_FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__closure__",
        "__code__",
        "__dict__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
    }
)


# ---------------------------------------------------------------------------
# Deterministic Hashing, JSON Normalization & Parsing Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON bytes for SHA-256 hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest of a canonical JSON-serializable object."""
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _safe_jsonable(obj: Any) -> Any:
    """Convert common Python / NumPy values into deterministic JSON-safe representations."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return "__NaN__"
        if math.isinf(obj):
            return "__Inf__" if obj > 0 else "__-Inf__"
        return obj
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return _safe_jsonable(val)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_safe_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _safe_jsonable(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_safe_jsonable(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_safe_jsonable(x) for x in obj), key=lambda x: json.dumps(x, sort_keys=True))
    return repr(obj)


def _derive_item_seed(seed: int, domain: str, difficulty: str, index: int) -> int:
    """Derive a collision-free deterministic 64-bit integer seed per (seed, domain, difficulty, index)."""
    raw = f"{SCHEMA_VERSION}|{int(seed)}|{domain}|{difficulty}|{int(index)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _validate_domain(domain: str) -> str:
    dom = str(domain).strip().lower()
    if dom not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {SUPPORTED_DOMAINS}")
    return dom


def _validate_difficulty(difficulty: str) -> str:
    diff = str(difficulty).strip().lower()
    if diff not in DIFFICULTY_INDEX:
        raise ValueError(f"Unsupported difficulty {difficulty!r}; expected one of {DIFFICULTY_TIERS}")
    return diff


def _parse_candidate_mapping(candidate: Any) -> dict[str, Any] | None:
    """Accept a dict/Mapping or a JSON object string representing a structured candidate answer."""
    if isinstance(candidate, Mapping):
        return dict(candidate)
    if isinstance(candidate, str):
        text = candidate.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                text = "\n".join(lines[1:-1]).strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict):
                return parsed
    return None


def _is_real_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float, np.integer, np.floating)):
        return math.isfinite(float(val))
    return False


def _is_exact_int(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    return isinstance(val, (int, np.integer))


def _float_close(got: Any, expected: float, *, rtol: float = 1e-4, atol: float = 1e-9) -> bool:
    if not _is_real_number(got):
        return False
    g = float(got)
    e = float(expected)
    return abs(g - e) <= max(atol, rtol * abs(e))


def _quantize_money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)


def _format_money(value: Decimal) -> str:
    return f"{_quantize_money(value):.2f}"


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationResult:
    """Deterministic grading verdict with cryptographic proof binding on pass."""

    passed: bool
    problem_id: str
    domain: str
    difficulty: str
    score: float
    expected_summary: str
    observed_summary: str
    reason: str
    details: dict[str, Any] = field(default_factory=dict)
    proof_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "problem_id": self.problem_id,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "score": float(self.score),
            "expected_summary": self.expected_summary,
            "observed_summary": self.observed_summary,
            "reason": self.reason,
            "details": _safe_jsonable(self.details),
            "proof_sha256": self.proof_sha256,
        }


def _make_verification_result(
    *,
    passed: bool,
    problem_id: str,
    domain: str,
    difficulty: str,
    candidate: Any,
    expected_summary: str,
    observed_summary: str,
    reason: str,
    details: dict[str, Any] | None = None,
) -> VerificationResult:
    clean_details = _safe_jsonable(details or {})
    if passed:
        candidate_sha = _sha256_canonical(_safe_jsonable(candidate))
        proof_sha = _sha256_canonical(
            {
                "schema_version": PROBLEM_SCHEMA_VERSION,
                "problem_id": problem_id,
                "domain": domain,
                "difficulty": difficulty,
                "passed": True,
                "candidate_sha256": candidate_sha,
                "details": clean_details,
            }
        )
    else:
        proof_sha = ""
    return VerificationResult(
        passed=bool(passed),
        problem_id=problem_id,
        domain=domain,
        difficulty=difficulty,
        score=1.0 if passed else 0.0,
        expected_summary=expected_summary,
        observed_summary=observed_summary,
        reason=reason,
        details=clean_details,
        proof_sha256=proof_sha,
    )


@dataclass(frozen=True)
class CurriculumProblem:
    """Single seeded, zero-contamination problem with exact programmatic verifier."""

    problem_id: str
    domain: str
    difficulty: str
    seed: int
    index: int
    variant: str
    title: str
    prompt: str
    spec: dict[str, Any]
    reference_solution: Any
    trap_answer: Any
    trap_explanation: str
    verified_rule_hint: str
    tags: tuple[str, ...]
    _verifier_fn: Callable[[str, Any], VerificationResult] = field(repr=False, compare=False)

    def verify(self, candidate: Any) -> VerificationResult:
        """Deterministically verify a candidate answer against this problem's exact oracle."""
        return self._verifier_fn(self.problem_id, candidate)

    def to_canonical_payload(self) -> dict[str, Any]:
        """Deterministic representation suitable for bit-exact equality & SHA-256 checks."""
        return {
            "schema_version": PROBLEM_SCHEMA_VERSION,
            "problem_id": self.problem_id,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "seed": int(self.seed),
            "index": int(self.index),
            "variant": self.variant,
            "title": self.title,
            "prompt": self.prompt,
            "spec": _safe_jsonable(self.spec),
            "reference_solution": _safe_jsonable(self.reference_solution),
            "trap_answer": _safe_jsonable(self.trap_answer),
            "trap_explanation": self.trap_explanation,
            "verified_rule_hint": self.verified_rule_hint,
            "tags": list(self.tags),
        }

    def to_dict(self, *, include_solutions: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": PROBLEM_SCHEMA_VERSION,
            "problem_id": self.problem_id,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "seed": int(self.seed),
            "index": int(self.index),
            "variant": self.variant,
            "title": self.title,
            "prompt": self.prompt,
            "spec": _safe_jsonable(self.spec),
            "tags": list(self.tags),
        }
        if include_solutions:
            payload["reference_solution"] = _safe_jsonable(self.reference_solution)
            payload["trap_answer"] = _safe_jsonable(self.trap_answer)
            payload["trap_explanation"] = self.trap_explanation
            payload["verified_rule_hint"] = self.verified_rule_hint
        return payload


def _build_problem(
    *,
    domain: str,
    difficulty: str,
    seed: int,
    index: int,
    variant: str,
    title: str,
    prompt: str,
    spec: dict[str, Any],
    reference_solution: Any,
    trap_answer: Any,
    trap_explanation: str,
    verified_rule_hint: str,
    tags: Sequence[str],
    verifier_fn: Callable[[str, Any], VerificationResult],
) -> CurriculumProblem:
    clean_spec = _safe_jsonable(spec)
    problem_id = _sha256_canonical(
        {
            "schema_version": PROBLEM_SCHEMA_VERSION,
            "domain": domain,
            "difficulty": difficulty,
            "seed": int(seed),
            "index": int(index),
            "variant": variant,
            "title": title,
            "prompt": prompt,
            "spec": clean_spec,
        }
    )
    return CurriculumProblem(
        problem_id=problem_id,
        domain=domain,
        difficulty=difficulty,
        seed=int(seed),
        index=int(index),
        variant=variant,
        title=title,
        prompt=prompt,
        spec=clean_spec,
        reference_solution=reference_solution,
        trap_answer=trap_answer,
        trap_explanation=trap_explanation,
        verified_rule_hint=verified_rule_hint,
        tags=tuple(sorted({str(t).strip().lower() for t in tags if str(t).strip()})),
        _verifier_fn=verifier_fn,
    )


def verify_problem_answer(problem: CurriculumProblem, candidate: Any) -> VerificationResult:
    """Module-level convenience wrapper for deterministic candidate grading."""
    return problem.verify(candidate)


# ===========================================================================
# DOMAIN 1: number_theory_crt
# ===========================================================================


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Iterative extended Euclidean algorithm returning `(g, x, y)` with `a*x + b*y == g >= 0`."""
    old_r, r = int(a), int(b)
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def solve_generalized_crt(congruences: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """Solve `x == r_i (mod m_i)` for arbitrary positive moduli (coprime or non-coprime).

    Returns `(x0, M)` with `0 <= x0 < M` and `M = lcm(m_i)`, or `None` if inconsistent.
    """
    if not congruences:
        return 0, 1
    cur_r = 0
    cur_m = 1
    for r_i, m_i in congruences:
        if m_i <= 0:
            raise ValueError(f"Modulus must be positive, got {m_i}")
        r_norm = int(r_i) % int(m_i)
        g, u, _ = extended_gcd(cur_m, m_i)
        diff = r_norm - cur_r
        if diff % g != 0:
            return None
        step_m = m_i // g
        k = ((diff // g) * u) % step_m
        lcm_m = cur_m * step_m
        cur_r = (cur_r + cur_m * k) % lcm_m
        cur_m = lcm_m
    return cur_r, cur_m


def solve_linear_congruences(equations: Sequence[tuple[int, int, int]]) -> tuple[int, int] | None:
    """Solve simultaneous linear congruences `a_i * x == b_i (mod m_i)` via extended GCD + CRT.

    Returns `(x0, M)` with minimal non-negative `x0` and exact reduced modulus `M`, or `None`.
    """
    reduced: list[tuple[int, int]] = []
    for a_i, b_i, m_i in equations:
        if m_i <= 0:
            raise ValueError(f"Modulus must be positive, got {m_i}")
        a_norm = int(a_i) % int(m_i)
        b_norm = int(b_i) % int(m_i)
        g, u, _ = extended_gcd(a_norm, m_i)
        if b_norm % g != 0:
            return None
        m_red = m_i // g
        b_red = b_norm // g
        r_red = (u * b_red) % m_red
        reduced.append((r_red, m_red))
    return solve_generalized_crt(reduced)


def _generate_number_theory_crt(seed: int, difficulty: str, index: int) -> CurriculumProblem:
    rng = random.Random(_derive_item_seed(seed, "number_theory_crt", difficulty, index))

    if difficulty == "easy":
        # Coprime 3-equation CRT
        prime_pool = [3, 5, 7, 11, 13, 17, 19, 23, 29]
        moduli = sorted(rng.sample(prime_pool, 3))
        full_mod = math.prod(moduli)
        secret_x = rng.randrange(1, full_mod)
        congruences = [(secret_x % m, m) for m in moduli]
        sol = solve_generalized_crt(congruences)
        assert sol is not None
        x0, M = sol
        ref = {"solvable": True, "x": x0, "modulus": M}

        # Classic trap: forgetting modular inverse in CRT sum (sum r_i * (M // m_i) mod M)
        naive_x = sum(r * (M // m) for r, m in congruences) % M
        if naive_x == x0:
            naive_x = (x0 + 1) % M
        trap = {"solvable": True, "x": naive_x, "modulus": M}

        eq_lines = "\n".join(f"  x == {r} (mod {m})" for r, m in congruences)
        prompt = (
            "Solve the coprime Chinese Remainder Theorem (CRT) system:\n"
            f"{eq_lines}\n"
            "Return JSON with keys: solvable (bool), x (smallest non-negative integer solution), "
            "modulus (positive combined modulus M)."
        )
        spec = {"mode": "coprime_crt", "congruences": [[r, m] for r, m in congruences]}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"solvable=True, x={x0}, modulus={M}",
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            if parsed.get("solvable") is not True:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"solvable=True, x={x0}, modulus={M}",
                    observed_summary=str(parsed)[:120],
                    reason="incorrect_solvable_flag",
                )
            cx, cm = parsed.get("x"), parsed.get("modulus")
            if not (_is_exact_int(cx) and _is_exact_int(cm)):
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"x={x0}, modulus={M}",
                    observed_summary=f"x={cx!r}, modulus={cm!r}",
                    reason="non_integer_x_or_modulus",
                )
            cx_i, cm_i = int(cx), int(cm)
            congr_ok = all((cx_i - r) % m == 0 for r, m in congruences)
            ok = congr_ok and cm_i == M and (0 <= cx_i < M)
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="number_theory_crt",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"x={x0}, modulus={M}",
                observed_summary=f"x={cx_i}, modulus={cm_i}",
                reason="ok" if ok else "crt_congruence_or_modulus_mismatch",
                details={"all_congruences_satisfied": congr_ok, "modulus_exact": cm_i == M},
            )

        return _build_problem(
            domain="number_theory_crt",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="coprime_crt_3eq",
            title="Coprime 3-Equation CRT System",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Omitting the modular multiplicative inverse (M_i^-1 mod m_i) in CRT reconstruction yields an invalid residue.",
            verified_rule_hint="Always compute CRT via extended GCD (Bezout inverses) and verify every congruence (x - r_i) % m_i == 0 with 0 <= x < lcm(m_i).",
            tags=("number_theory", "crt", "extended_gcd", "modular_arithmetic"),
            verifier_fn=_verify,
        )

    if difficulty == "medium":
        # Non-coprime 3-equation generalized CRT (mix of consistent and inconsistent cases)
        make_inconsistent = (rng.randrange(4) == 0)
        g_shared = rng.choice([2, 3, 4, 5, 6])
        c1, c2, c3 = rng.sample([3, 5, 7, 8, 9, 11, 13, 14, 15], 3)
        moduli = [g_shared * c1, g_shared * c2, rng.choice([2, 3]) * c3]
        prod_m = math.prod(moduli)
        lcm_m = math.lcm(*moduli)
        # Ensure genuinely non-coprime (lcm < product)
        assert lcm_m < prod_m

        if make_inconsistent:
            r0 = rng.randrange(moduli[0])
            # Force r1 != r0 (mod gcd(m0, m1))
            g01 = math.gcd(moduli[0], moduli[1])
            offset = rng.randrange(1, g01)
            r1 = (r0 + offset) % moduli[1]
            r2 = rng.randrange(moduli[2])
            congruences = [(r0, moduli[0]), (r1, moduli[1]), (r2, moduli[2])]
            assert solve_generalized_crt(congruences) is None
            ref = {"solvable": False, "x": None, "modulus": None}
            trap = {"solvable": True, "x": r0, "modulus": prod_m}
            variant = "noncoprime_crt_inconsistent"
            trap_expl = "Assuming CRT is always solvable without checking (r_j - r_i) % gcd(m_i, m_j) == 0 produces a phantom solution."
        else:
            secret_x = rng.randrange(1, lcm_m)
            congruences = [(secret_x % m, m) for m in moduli]
            sol = solve_generalized_crt(congruences)
            assert sol is not None
            x0, M = sol
            assert M == lcm_m and M < prod_m
            ref = {"solvable": True, "x": x0, "modulus": M}
            # Classic trap: reporting product of moduli instead of lcm(moduli) and/or bad x
            trap = {"solvable": True, "x": (x0 + M) % prod_m, "modulus": prod_m}
            variant = "noncoprime_crt_consistent"
            trap_expl = "Using prod(m_i) instead of lcm(m_i) on non-coprime moduli yields a non-minimal period and non-minimal x."

        eq_lines = "\n".join(f"  x == {r} (mod {m})" for r, m in congruences)
        prompt = (
            "Solve the generalized (non-coprime) Chinese Remainder Theorem system:\n"
            f"{eq_lines}\n"
            "First check pairwise consistency r_i == r_j (mod gcd(m_i, m_j)).\n"
            "Return JSON with keys: solvable (bool), x (smallest non-negative solution or null), "
            "modulus (exact lcm of moduli or null)."
        )
        spec = {"mode": variant, "congruences": [[r, m] for r, m in congruences]}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=str(ref),
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            if not ref["solvable"]:
                ok = (
                    parsed.get("solvable") is False
                    and parsed.get("x") is None
                    and parsed.get("modulus") is None
                )
                return _make_verification_result(
                    passed=ok,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary="solvable=False, x=None, modulus=None",
                    observed_summary=str(parsed)[:120],
                    reason="ok" if ok else "failed_to_detect_noncoprime_inconsistency",
                )
            cx, cm = parsed.get("x"), parsed.get("modulus")
            if parsed.get("solvable") is not True or not (_is_exact_int(cx) and _is_exact_int(cm)):
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"solvable=True, x={ref['x']}, modulus={ref['modulus']}",
                    observed_summary=str(parsed)[:120],
                    reason="invalid_solvable_or_types",
                )
            cx_i, cm_i = int(cx), int(cm)
            congr_ok = all((cx_i - r) % m == 0 for r, m in congruences)
            ok = congr_ok and cm_i == lcm_m and (0 <= cx_i < lcm_m)
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="number_theory_crt",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"x={ref['x']}, modulus={lcm_m}",
                observed_summary=f"x={cx_i}, modulus={cm_i}",
                reason="ok" if ok else "generalized_crt_mismatch",
                details={"all_congruences_satisfied": congr_ok, "exact_lcm_modulus": cm_i == lcm_m},
            )

        return _build_problem(
            domain="number_theory_crt",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant=variant,
            title="Non-Coprime Generalized CRT System",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation=trap_expl,
            verified_rule_hint="Always check (r_j - r_i) % gcd(m_i, m_j) == 0 before merging non-coprime congruences via extended GCD and reduce modulo lcm(m_i), never prod(m_i).",
            tags=("number_theory", "crt", "non_coprime", "extended_gcd"),
            verifier_fn=_verify,
        )

    if difficulty == "hard":
        # Linear Diophantine congruences a_i * x == b_i (mod m_i) + large modular exponentiation
        g_shared = rng.choice([2, 3, 4, 6])
        raw_moduli = [
            g_shared * rng.choice([7, 9, 11, 13]),
            g_shared * rng.choice([10, 14, 15, 17]),
            rng.choice([3, 5]) * rng.choice([11, 13, 17, 19]),
            rng.choice([2, 4]) * rng.choice([13, 19, 23]),
        ]
        # Pick coefficients a_i including at least one nontrivial gcd(a_i, m_i) > 1
        # and keep a_list[2] coprime to raw_moduli[2] so reduced modulus M >= 33 always.
        a2_cand = rng.randrange(2, raw_moduli[2] - 1)
        while math.gcd(a2_cand, raw_moduli[2]) != 1:
            a2_cand = (a2_cand + 1) % raw_moduli[2] or 1
        a_list = [
            g_shared * rng.choice([1, 3, 5]),  # shares factor g_shared with raw_moduli[0]
            rng.randrange(2, raw_moduli[1] - 1),
            a2_cand,
            rng.randrange(2, raw_moduli[3] - 1),
        ]
        # Avoid a_i == 0 (mod m_i)
        for idx_a in range(len(a_list)):
            if a_list[idx_a] % raw_moduli[idx_a] == 0:
                a_list[idx_a] = 1
        full_lcm = math.lcm(*raw_moduli)
        secret_x = rng.randrange(1, full_lcm)
        equations = [(a_i, (a_i * secret_x) % m_i, m_i) for a_i, m_i in zip(a_list, raw_moduli)]
        sol = solve_linear_congruences(equations)
        assert sol is not None
        x0, M = sol
        assert M >= 10
        base = rng.randrange(3, min(97, M - 1))
        if math.gcd(base, M) == 0:
            base = 3
        exp = rng.randrange(10**6, 10**9)
        y_val = (pow(base, exp, M) + x0) % M
        ref = {"solvable": True, "x": x0, "modulus": M, "power_result": y_val}

        # Classic trap: naive exponent reduction `exp % M` instead of exact modular exponentiation
        # AND/OR unreduced lcm(raw_moduli)
        wrong_y = (pow(base, exp % M, M) + x0) % M
        wrong_mod = full_lcm if full_lcm != M else M * 2
        if wrong_y == y_val and wrong_mod == M:
            wrong_y = (y_val + 1) % M
        trap = {"solvable": True, "x": x0, "modulus": wrong_mod, "power_result": wrong_y}

        eq_lines = "\n".join(f"  {a} * x == {b} (mod {m})" for a, b, m in equations)
        prompt = (
            "Solve the system of coupled linear Diophantine congruences:\n"
            f"{eq_lines}\n"
            "Reduce each congruence by g_i = gcd(a_i, m_i) and solve the resulting generalized CRT "
            "for minimal non-negative x and exact reduced modulus M.\n"
            f"Then compute power_result = ({base}^{exp} + x) mod M.\n"
            "Return JSON with keys: solvable, x, modulus, power_result."
        )
        spec = {
            "mode": "linear_congruences_modexp",
            "equations": [[a, b, m] for a, b, m in equations],
            "base": base,
            "exp": exp,
        }

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"x={x0}, modulus={M}, power_result={y_val}",
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            cx, cm, cy = parsed.get("x"), parsed.get("modulus"), parsed.get("power_result")
            if parsed.get("solvable") is not True or not (
                _is_exact_int(cx) and _is_exact_int(cm) and _is_exact_int(cy)
            ):
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="number_theory_crt",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"x={x0}, modulus={M}, power_result={y_val}",
                    observed_summary=str(parsed)[:120],
                    reason="invalid_types_or_solvable",
                )
            cx_i, cm_i, cy_i = int(cx), int(cm), int(cy)
            eqs_ok = all((a * cx_i - b) % m == 0 for a, b, m in equations)
            mod_ok = cm_i == M
            range_ok = 0 <= cx_i < M
            pow_ok = cy_i == ((pow(base, exp, M) + cx_i) % M)
            ok = eqs_ok and mod_ok and range_ok and pow_ok
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="number_theory_crt",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"x={x0}, modulus={M}, power_result={y_val}",
                observed_summary=f"x={cx_i}, modulus={cm_i}, power_result={cy_i}",
                reason="ok" if ok else "linear_congruence_or_modexp_mismatch",
                details={
                    "equations_satisfied": eqs_ok,
                    "reduced_modulus_exact": mod_ok,
                    "power_exact": pow_ok,
                },
            )

        return _build_problem(
            domain="number_theory_crt",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="linear_diophantine_crt_modexp",
            title="Coupled Linear Diophantine CRT & Modular Exponentiation",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Skipping gcd(a_i, m_i) modulus division or reducing exponents modulo M instead of binary exponentiation/Euler reduction corrupts both M and base^exp mod M.",
            verified_rule_hint="Always reduce a_i*x == b_i (mod m_i) by g_i = gcd(a_i, m_i) to modulus m_i//g_i before generalized CRT, and compute modular powers via exact binary exponentiation pow(base, exp, M).",
            tags=("number_theory", "diophantine", "crt", "modexp", "extended_gcd"),
            verifier_fn=_verify,
        )

    # olympiad: 5-equation large non-coprime linear CRT + Bezout witness + huge modular exponentiation
    g_a = rng.choice([6, 10, 12, 14, 15])
    g_b = rng.choice([4, 9, 15, 21])
    raw_moduli = [
        g_a * rng.choice([17, 19, 23, 29]),
        g_a * rng.choice([31, 37, 41, 43]),
        g_b * rng.choice([47, 53, 59, 61]),
        g_b * rng.choice([67, 71, 73, 79]),
        rng.choice([6, 10]) * rng.choice([83, 89, 97]),
    ]
    a4_cand = rng.randrange(7, 90)
    while math.gcd(a4_cand, raw_moduli[4]) != 1:
        a4_cand += 1
    a_list = [
        g_a * rng.choice([1, 5, 7]),
        rng.randrange(3, 50),
        g_b * rng.choice([1, 2, 5]),
        rng.randrange(5, 70),
        a4_cand,
    ]
    for idx_a in range(len(a_list)):
        if a_list[idx_a] % raw_moduli[idx_a] == 0:
            a_list[idx_a] = 1
    full_lcm = math.lcm(*raw_moduli)
    secret_x = rng.randrange(1, full_lcm)
    equations = [(a_i, (a_i * secret_x) % m_i, m_i) for a_i, m_i in zip(a_list, raw_moduli)]
    sol = solve_linear_congruences(equations)
    assert sol is not None
    x0, M = sol
    bez_a = raw_moduli[0] * rng.randrange(11, 47)
    bez_b = raw_moduli[1] * rng.randrange(13, 53)
    bez_g, bez_u, bez_v = extended_gcd(bez_a, bez_b)
    base = rng.randrange(17, 997)
    exp = rng.randrange(10**12, 10**15)
    shift = rng.randrange(1, min(10**6, M))
    z_val = (pow(base, exp, M) * x0 + shift) % M

    ref = {
        "solvable": True,
        "x": x0,
        "modulus": M,
        "bezout_gcd": bez_g,
        "bezout_u": bez_u,
        "bezout_v": bez_v,
        "final_residue": z_val,
    }
    wrong_z = (pow(base, exp % M, M) * x0 + shift) % M
    if wrong_z == z_val:
        wrong_z = (z_val + 1) % M
    trap = {
        "solvable": True,
        "x": x0,
        "modulus": math.prod(raw_moduli),
        "bezout_gcd": bez_g,
        "bezout_u": bez_u + 1,
        "bezout_v": bez_v,
        "final_residue": wrong_z,
    }

    eq_lines = "\n".join(f"  {a} * x == {b} (mod {m})" for a, b, m in equations)
    prompt = (
        "Olympiad Number Theory & Diophantine Verification:\n"
        "1. Solve the 5-equation non-coprime linear congruence system for minimal non-negative x "
        "and exact reduced period modulus M:\n"
        f"{eq_lines}\n"
        f"2. Find exact integers (bezout_gcd, bezout_u, bezout_v) satisfying "
        f"{bez_a}*u + {bez_b}*v = gcd({bez_a}, {bez_b}) = bezout_gcd.\n"
        f"3. Compute final_residue = ({base}^{exp} * x + {shift}) mod M.\n"
        "Return JSON with keys: solvable, x, modulus, bezout_gcd, bezout_u, bezout_v, final_residue."
    )
    spec = {
        "mode": "olympiad_5eq_crt_bezout_modexp",
        "equations": [[a, b, m] for a, b, m in equations],
        "bezout_a": bez_a,
        "bezout_b": bez_b,
        "base": base,
        "exp": exp,
        "shift": shift,
    }

    def _verify(pid: str, cand: Any) -> VerificationResult:
        parsed = _parse_candidate_mapping(cand)
        if parsed is None:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="number_theory_crt",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"x={x0}, M={M}, gcd={bez_g}, z={z_val}",
                observed_summary=repr(cand)[:120],
                reason="candidate_not_mapping_or_json_object",
            )
        keys = ("x", "modulus", "bezout_gcd", "bezout_u", "bezout_v", "final_residue")
        if parsed.get("solvable") is not True or not all(_is_exact_int(parsed.get(k)) for k in keys):
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="number_theory_crt",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"x={x0}, M={M}, z={z_val}",
                observed_summary=str(parsed)[:120],
                reason="missing_or_non_integer_fields",
            )
        cx = int(parsed["x"])
        cm = int(parsed["modulus"])
        cg = int(parsed["bezout_gcd"])
        cu = int(parsed["bezout_u"])
        cv = int(parsed["bezout_v"])
        cz = int(parsed["final_residue"])
        eqs_ok = all((a * cx - b) % m == 0 for a, b, m in equations)
        mod_ok = cm == M and (0 <= cx < M)
        bez_ok = cg == math.gcd(bez_a, bez_b) and (bez_a * cu + bez_b * cv == cg)
        z_ok = cz == ((pow(base, exp, M) * cx + shift) % M)
        ok = eqs_ok and mod_ok and bez_ok and z_ok
        return _make_verification_result(
            passed=ok,
            problem_id=pid,
            domain="number_theory_crt",
            difficulty=difficulty,
            candidate=cand,
            expected_summary=f"x={x0}, M={M}, gcd={bez_g}, z={z_val}",
            observed_summary=f"x={cx}, M={cm}, gcd={cg}, z={cz}",
            reason="ok" if ok else "olympiad_crt_bezout_or_modexp_mismatch",
            details={
                "equations_satisfied": eqs_ok,
                "modulus_and_range_ok": mod_ok,
                "bezout_identity_ok": bez_ok,
                "final_residue_ok": z_ok,
            },
        )

    return _build_problem(
        domain="number_theory_crt",
        difficulty=difficulty,
        seed=seed,
        index=index,
        variant="olympiad_5eq_crt_bezout_modexp",
        title="Olympiad 5-Equation Non-Coprime Linear CRT, Bezout & Huge ModExp",
        prompt=prompt,
        spec=spec,
        reference_solution=ref,
        trap_answer=trap,
        trap_explanation="Multiplying non-coprime moduli instead of taking reduced LCM, miscomputing Bezout coefficients, or reducing exp modulo M breaks all three invariants.",
        verified_rule_hint="Always reduce linear congruences by gcd(a_i, m_i), combine via extended GCD over LCM, verify a*u + b*v == gcd(a, b), and evaluate large exponents strictly via pow(base, exp, M).",
        tags=("number_theory", "olympiad", "crt", "bezout", "modexp"),
        verifier_fn=_verify,
    )


# ===========================================================================
# DOMAIN 2: graph_shortest_maxflow
# ===========================================================================


def dijkstra_shortest_path(
    num_nodes: int,
    edges: Sequence[tuple[int, int, int]],
    source: int,
    target: int,
) -> tuple[int, list[int]] | None:
    """Exact Dijkstra shortest path for non-negative integer edge weights."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]
    for u, v, w in edges:
        if w < 0:
            raise ValueError(f"Dijkstra requires non-negative weights, got {w}")
        adj[u].append((v, int(w)))

    dist: list[int | None] = [None] * num_nodes
    parent: list[int | None] = [None] * num_nodes
    dist[source] = 0
    heap: list[tuple[int, int]] = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if dist[u] is not None and d > dist[u]:
            continue
        if u == target:
            break
        for v, w in adj[u]:
            nd = d + w
            if dist[v] is None or nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))

    if dist[target] is None:
        return None
    path: list[int] = []
    cur: int | None = target
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return int(dist[target]), path


def edmonds_karp_max_flow(
    num_nodes: int,
    edges: Sequence[tuple[int, int, int]],
    source: int,
    target: int,
) -> tuple[int, dict[str, int], list[int]]:
    """Exact Edmonds-Karp max-flow returning `(max_flow, edge_flows, min_cut_s_side)`."""
    cap: dict[tuple[int, int], int] = {}
    adj: list[set[int]] = [set() for _ in range(num_nodes)]
    orig_edges: dict[tuple[int, int], int] = {}
    for u, v, c in edges:
        if c < 0:
            raise ValueError(f"Capacities must be non-negative, got {c}")
        orig_edges[(u, v)] = orig_edges.get((u, v), 0) + int(c)
        cap[(u, v)] = cap.get((u, v), 0) + int(c)
        cap.setdefault((v, u), 0)
        adj[u].add(v)
        adj[v].add(u)

    adj_sorted = [sorted(nbrs) for nbrs in adj]
    flow: dict[tuple[int, int], int] = {k: 0 for k in cap}
    max_flow = 0

    while True:
        parent: list[int | None] = [None] * num_nodes
        parent[source] = source
        q: deque[int] = deque([source])
        while q and parent[target] is None:
            u = q.popleft()
            for v in adj_sorted[u]:
                if parent[v] is None and cap[(u, v)] - flow[(u, v)] > 0:
                    parent[v] = u
                    q.append(v)
        if parent[target] is None:
            break
        bottleneck = math.inf
        v = target
        while v != source:
            u = parent[v]
            assert u is not None
            bottleneck = min(bottleneck, cap[(u, v)] - flow[(u, v)])
            v = u
        inc = int(bottleneck)
        v = target
        while v != source:
            u = parent[v]
            assert u is not None
            flow[(u, v)] += inc
            flow[(v, u)] -= inc
            v = u
        max_flow += inc

    # Reachable set from source in final residual graph gives exact min s-t cut
    visited = [False] * num_nodes
    visited[source] = True
    q = deque([source])
    while q:
        u = q.popleft()
        for v in adj_sorted[u]:
            if not visited[v] and cap[(u, v)] - flow[(u, v)] > 0:
                visited[v] = True
                q.append(v)
    min_cut_s = [i for i, flag in enumerate(visited) if flag]

    edge_flows: dict[str, int] = {}
    for (u, v), orig_c in sorted(orig_edges.items()):
        net_uv = max(0, min(orig_c, flow[(u, v)]))
        edge_flows[f"{u}->{v}"] = net_uv
    return max_flow, edge_flows, min_cut_s


def _naive_forward_only_flow(
    num_nodes: int,
    edges: Sequence[tuple[int, int, int]],
    source: int,
    target: int,
) -> int:
    """Intentionally flawed forward-only greedy path-packing (omits residual back-edges)."""
    rem: dict[tuple[int, int], int] = {}
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v, c in edges:
        rem[(u, v)] = rem.get((u, v), 0) + int(c)
        if v not in adj[u]:
            adj[u].append(v)
    # Prioritize edges with highest capacity in DFS order (no backward residual edges!)
    for u in range(num_nodes):
        adj[u].sort(key=lambda v: (-rem[(u, v)], v))
    total = 0
    while True:
        visited = [False] * num_nodes
        parent: list[int | None] = [None] * num_nodes
        stack = [source]
        visited[source] = True
        found = False
        while stack:
            u = stack.pop()
            if u == target:
                found = True
                break
            for v in reversed(adj[u]):
                if not visited[v] and rem.get((u, v), 0) > 0:
                    visited[v] = True
                    parent[v] = u
                    stack.append(v)
        if not found:
            break
        bn = math.inf
        v = target
        while v != source:
            u = parent[v]
            assert u is not None
            bn = min(bn, rem[(u, v)])
            v = u
        inc = int(bn)
        v = target
        while v != source:
            u = parent[v]
            assert u is not None
            rem[(u, v)] -= inc
            v = u
        total += inc
    return total


def widest_path_bottleneck(
    num_nodes: int,
    edges: Sequence[tuple[int, int, int]],
    source: int,
    target: int,
) -> int:
    """Exact maximum bottleneck capacity path from `source` to `target` (modified Dijkstra)."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]
    for u, v, c in edges:
        adj[u].append((v, int(c)))
    best = [0] * num_nodes
    best[source] = 10**18
    heap: list[tuple[int, int]] = [(-best[source], source)]
    while heap:
        neg_b, u = heapq.heappop(heap)
        b = -neg_b
        if b < best[u]:
            continue
        if u == target:
            return b
        for v, c in adj[u]:
            nb = min(b, c)
            if nb > best[v]:
                best[v] = nb
                heapq.heappush(heap, (-nb, v))
    return 0


def _verify_flow_and_cut(
    *,
    num_nodes: int,
    orig_cap: dict[tuple[int, int], int],
    source: int,
    target: int,
    exact_max_flow: int,
    cand_flow: Any,
    cand_edge_flows: Any,
    cand_cut: Any,
    require_flows: bool,
    require_cut: bool,
) -> tuple[bool, str, dict[str, Any]]:
    if not _is_exact_int(cand_flow):
        return False, "non_integer_max_flow", {}
    cf = int(cand_flow)
    if cf != exact_max_flow:
        return False, f"max_flow_mismatch (got={cf}, expected={exact_max_flow})", {"max_flow_match": False}

    details: dict[str, Any] = {"max_flow_match": True}
    if require_flows:
        if not isinstance(cand_edge_flows, Mapping):
            return False, "missing_edge_flows_mapping", details
        in_flow = [0] * num_nodes
        out_flow = [0] * num_nodes
        for key, fval in cand_edge_flows.items():
            if not isinstance(key, str) or "->" not in key or not _is_exact_int(fval):
                return False, f"malformed_edge_flow_entry:{key!r}", details
            parts = key.split("->")
            if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
                return False, f"malformed_edge_key:{key!r}", details
            u, v = int(parts[0]), int(parts[1])
            if (u, v) not in orig_cap:
                return False, f"nonexistent_edge_in_flow:{key}", details
            fv = int(fval)
            if fv < 0 or fv > orig_cap[(u, v)]:
                return False, f"capacity_violation:{key}={fv}>{orig_cap[(u, v)]}", details
            out_flow[u] += fv
            in_flow[v] += fv
        for node in range(num_nodes):
            if node in (source, target):
                continue
            if in_flow[node] != out_flow[node]:
                return False, f"flow_conservation_violation_at_node_{node}", details
        net_source = out_flow[source] - in_flow[source]
        net_target = in_flow[target] - out_flow[target]
        if net_source != exact_max_flow or net_target != exact_max_flow:
            return False, f"net_flow_mismatch (src={net_source}, dst={net_target})", details
        details["flow_feasible_and_conserved"] = True

    if require_cut:
        if not isinstance(cand_cut, list) or not all(_is_exact_int(x) for x in cand_cut):
            return False, "missing_or_invalid_min_cut_s_side", details
        s_set = {int(x) for x in cand_cut}
        if source not in s_set or target in s_set or any(x < 0 or x >= num_nodes for x in s_set):
            return False, "invalid_s_t_cut_partition", details
        cut_cap = sum(c for (u, v), c in orig_cap.items() if u in s_set and v not in s_set)
        if cut_cap != exact_max_flow:
            return False, f"min_cut_duality_failed (cut_cap={cut_cap}, max_flow={exact_max_flow})", details
        details["min_cut_duality_verified"] = True

    return True, "ok", details


def _generate_graph_shortest_maxflow(seed: int, difficulty: str, index: int) -> CurriculumProblem:
    rng = random.Random(_derive_item_seed(seed, "graph_shortest_maxflow", difficulty, index))

    if difficulty == "easy":
        # Weighted DAG shortest path with embedded greedy-bait decoy
        n = rng.randint(6, 8)
        s, t = 0, n - 1
        edge_map: dict[tuple[int, int], int] = {}
        # Greedy bait: 0 -> 1 is tiny (weight 1), but every exit from 1 is expensive
        edge_map[(0, 1)] = 1
        edge_map[(1, t)] = rng.randint(35, 55)
        # Optimal corridor: 0 -> 2 -> ... -> t with moderate first hop and cheap tail
        corridor = [0, 2] + [i for i in range(3, n - 1) if rng.random() < 0.65] + [t]
        edge_map[(0, 2)] = rng.randint(4, 7)
        for a, b in zip(corridor[1:], corridor[2:]):
            edge_map[(a, b)] = rng.randint(2, 6)
        # Additional random forward DAG edges (never giving node 1 a cheap shortcut)
        for u in range(n - 1):
            for v in range(u + 1, n):
                if (u, v) in edge_map:
                    continue
                if u == 1:
                    if rng.random() < 0.35:
                        edge_map[(u, v)] = rng.randint(30, 50)
                elif rng.random() < 0.38:
                    edge_map[(u, v)] = rng.randint(5, 22)

        edges = [(u, v, w) for (u, v), w in sorted(edge_map.items())]
        sol = dijkstra_shortest_path(n, edges, s, t)
        assert sol is not None
        opt_dist, opt_path = sol
        ref = {"distance": opt_dist, "path": opt_path}

        # Construct greedy nearest-neighbor trap
        cur = s
        greedy_path = [s]
        greedy_dist = 0
        while cur != t:
            out_e = [(w, v) for (u, v), w in edge_map.items() if u == cur]
            if not out_e:
                break
            w_min, nxt = min(out_e)
            greedy_dist += w_min
            greedy_path.append(nxt)
            cur = nxt
        if cur != t or greedy_dist == opt_dist:
            greedy_dist = opt_dist + rng.randint(3, 9)
            greedy_path = [s, 1, t]
        trap = {"distance": greedy_dist, "path": greedy_path}

        prompt = (
            f"Find the shortest directed path from node {s} to node {t} in the weighted DAG "
            f"with {n} nodes (0..{n - 1}) and edges (u, v, weight):\n"
            f"  {edges}\n"
            "Return JSON with keys: distance (int), path (list of node IDs from source to target)."
        )
        spec = {"mode": "dag_shortest_path", "num_nodes": n, "source": s, "target": t, "edges": edges}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="graph_shortest_maxflow",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"distance={opt_dist}, path={opt_path}",
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            cd, cp = parsed.get("distance"), parsed.get("path")
            if not _is_exact_int(cd) or not isinstance(cp, list) or len(cp) < 2 or not all(_is_exact_int(x) for x in cp):
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="graph_shortest_maxflow",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"distance={opt_dist}",
                    observed_summary=str(parsed)[:120],
                    reason="invalid_distance_or_path_types",
                )
            path_ints = [int(x) for x in cp]
            if path_ints[0] != s or path_ints[-1] != t:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="graph_shortest_maxflow",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"path {s}->...->{t}",
                    observed_summary=f"path={path_ints}",
                    reason="path_endpoints_mismatch",
                )
            path_cost = 0
            for u, v in zip(path_ints, path_ints[1:]):
                if (u, v) not in edge_map:
                    return _make_verification_result(
                        passed=False,
                        problem_id=pid,
                        domain="graph_shortest_maxflow",
                        difficulty=difficulty,
                        candidate=cand,
                        expected_summary=f"valid path of cost {opt_dist}",
                        observed_summary=f"missing edge ({u}->{v})",
                        reason=f"nonexistent_edge_{u}_{v}",
                    )
                path_cost += edge_map[(u, v)]
            ok = int(cd) == opt_dist and path_cost == opt_dist
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"distance={opt_dist}",
                observed_summary=f"distance={int(cd)}, actual_path_cost={path_cost}",
                reason="ok" if ok else "suboptimal_or_inconsistent_shortest_path",
                details={"path_cost": path_cost, "optimal_distance": opt_dist},
            )

        return _build_problem(
            domain="graph_shortest_maxflow",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="dag_shortest_path_dijkstra",
            title="Weighted DAG Shortest Path (Dijkstra)",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Greedy lowest-outgoing-edge selection gets trapped by a cheap initial edge leading to an expensive tail.",
            verified_rule_hint="Always run full Dijkstra priority-queue relaxation (or DAG topological DP) rather than greedy next-hop selection, and sum every path edge weight to verify optimality.",
            tags=("graphs", "dijkstra", "dag", "shortest_path"),
            verifier_fn=_verify,
        )

    if difficulty == "medium":
        # Directed Max-Flow with embedded backward-residual diamond gadget (Edmonds-Karp)
        n = rng.randint(6, 8)
        s, t = 0, n - 1
        c_big = rng.randint(8, 16)
        c_mid = rng.randint(5, c_big - 1)
        cap_map: dict[tuple[int, int], int] = {
            (0, 1): c_big,
            (0, 2): c_big,
            (1, 2): c_big + 4,  # tempting high-capacity cross edge for greedy DFS
            (1, t): c_mid,
            (2, t): c_big,
        }
        # Extra intermediate nodes 3..n-2
        for u in range(3, n - 1):
            cap_map[(0, u)] = rng.randint(2, 7)
            cap_map[(u, t)] = rng.randint(2, 7)
            cap_map[(rng.choice([1, 2]), u)] = rng.randint(2, 6)
            cap_map[(u, rng.choice([1, 2]))] = rng.randint(1, 5)
        edges = [(u, v, c) for (u, v), c in sorted(cap_map.items())]
        mf, edge_flows, min_cut = edmonds_karp_max_flow(n, edges, s, t)
        ref = {"max_flow": mf, "edge_flows": edge_flows}

        naive_mf = _naive_forward_only_flow(n, edges, s, t)
        if naive_mf >= mf:
            naive_mf = max(0, mf - rng.randint(1, 3))
        trap = {"max_flow": naive_mf, "edge_flows": {}}

        prompt = (
            f"Compute the exact maximum s-t flow from node {s} to node {t} in the directed capacity "
            f"network with {n} nodes (0..{n - 1}) and edges (u, v, capacity):\n"
            f"  {edges}\n"
            "Return JSON with keys: max_flow (int), edge_flows (dict mapping 'u->v' to integer flow)."
        )
        spec = {"mode": "maxflow_edmonds_karp", "num_nodes": n, "source": s, "target": t, "edges": edges}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="graph_shortest_maxflow",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"max_flow={mf}",
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            ok, reason, details = _verify_flow_and_cut(
                num_nodes=n,
                orig_cap=cap_map,
                source=s,
                target=t,
                exact_max_flow=mf,
                cand_flow=parsed.get("max_flow"),
                cand_edge_flows=parsed.get("edge_flows"),
                cand_cut=None,
                require_flows=True,
                require_cut=False,
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"max_flow={mf} with feasible conserved edge_flows",
                observed_summary=f"max_flow={parsed.get('max_flow')!r}",
                reason=reason,
                details=details,
            )

        return _build_problem(
            domain="graph_shortest_maxflow",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="maxflow_edmonds_karp_residual",
            title="Directed Max-Flow with Residual Back-Edges (Edmonds-Karp)",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Forward-only greedy path packing without residual reverse edges blocks augmenting paths and underestimates max-flow.",
            verified_rule_hint="Always run Edmonds-Karp BFS over the full residual graph (including reverse cancellation edges) and verify capacity bounds and intermediate node flow conservation.",
            tags=("graphs", "max_flow", "edmonds_karp", "residual_network"),
            verifier_fn=_verify,
        )

    if difficulty == "hard":
        # Larger Max-Flow + Full Min-Cut Strong Duality Certificate (10-13 nodes)
        n = rng.randint(10, 13)
        s, t = 0, n - 1
        cap_map: dict[tuple[int, int], int] = {}
        # Layered + cross-connected network with residual gadget
        layer1 = [1, 2, 3]
        layer2 = list(range(4, n - 3))
        layer3 = [n - 3, n - 2]
        for u in layer1:
            cap_map[(s, u)] = rng.randint(6, 18)
        for u in layer1:
            for v in layer2:
                if rng.random() < 0.7:
                    cap_map[(u, v)] = rng.randint(3, 14)
        # Cross edges within layer2 to force residual cancellations
        for i in range(len(layer2) - 1):
            cap_map[(layer2[i], layer2[i + 1])] = rng.randint(8, 20)
            if rng.random() < 0.5:
                cap_map[(layer2[i + 1], layer2[i])] = rng.randint(3, 9)
        for u in layer2:
            for v in layer3:
                if rng.random() < 0.75:
                    cap_map[(u, v)] = rng.randint(3, 15)
        for u in layer3:
            cap_map[(u, t)] = rng.randint(8, 22)
        # Ensure connectivity
        cap_map.setdefault((layer1[0], layer2[0]), 9)
        cap_map.setdefault((layer2[-1], layer3[-1]), 9)

        edges = [(u, v, c) for (u, v), c in sorted(cap_map.items())]
        mf, edge_flows, min_cut = edmonds_karp_max_flow(n, edges, s, t)
        ref = {"max_flow": mf, "edge_flows": edge_flows, "min_cut_s_side": min_cut}

        naive_mf = _naive_forward_only_flow(n, edges, s, t)
        if naive_mf >= mf:
            naive_mf = max(0, mf - rng.randint(1, 4))
        trap = {"max_flow": naive_mf, "edge_flows": edge_flows, "min_cut_s_side": [s]}

        prompt = (
            f"Solve the Max-Flow / Min-Cut Duality problem from source {s} to sink {t} on "
            f"{n} nodes (0..{n - 1}) with directed edges (u, v, capacity):\n"
            f"  {edges}\n"
            "Return JSON with keys: max_flow (int), edge_flows (dict 'u->v'->int), "
            "min_cut_s_side (list of nodes on the source side S of a minimum s-t cut proving "
            "cut_capacity(S, V\\S) == max_flow)."
        )
        spec = {"mode": "maxflow_mincut_duality", "num_nodes": n, "source": s, "target": t, "edges": edges}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="graph_shortest_maxflow",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=f"max_flow={mf}, min_cut_cap={mf}",
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            ok, reason, details = _verify_flow_and_cut(
                num_nodes=n,
                orig_cap=cap_map,
                source=s,
                target=t,
                exact_max_flow=mf,
                cand_flow=parsed.get("max_flow"),
                cand_edge_flows=parsed.get("edge_flows"),
                cand_cut=parsed.get("min_cut_s_side"),
                require_flows=True,
                require_cut=True,
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"max_flow={mf} with valid flow & min-cut duality",
                observed_summary=f"max_flow={parsed.get('max_flow')!r}",
                reason=reason,
                details=details,
            )

        return _build_problem(
            domain="graph_shortest_maxflow",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="maxflow_mincut_duality_cert",
            title="Max-Flow & Min-Cut Strong Duality Certificate",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Omitting residual back-edges or choosing a trivial {source} cut violates strong duality (cut capacity > max_flow).",
            verified_rule_hint="Always pair Edmonds-Karp edge flows with the residual-reachable source set S and verify flow conservation plus cut_capacity(S, V\\S) == max_flow.",
            tags=("graphs", "max_flow", "min_cut", "duality", "edmonds_karp"),
            verifier_fn=_verify,
        )

    # olympiad: Dual-attribute cyclic directed network (shortest path + max-flow + min-cut + widest path)
    n = rng.randint(15, 19)
    s, t = 0, n - 1
    dual_edges: dict[tuple[int, int], tuple[int, int]] = {}  # (u, v) -> (weight, capacity)
    # Build backbone chain + cyclic cross-edges with inverse weight/capacity tradeoffs
    for i in range(n - 1):
        dual_edges[(i, i + 1)] = (rng.randint(3, 12), rng.randint(5, 16))
    for _ in range(n * 3):
        u = rng.randrange(0, n - 1)
        v = rng.randrange(1, n)
        if u == v or (u, v) in dual_edges:
            continue
        if v < u and rng.random() > 0.35:
            continue
        w = rng.randint(1, 25)
        c = rng.randint(2, 24)
        dual_edges[(u, v)] = (w, c)

    w_edges = [(u, v, wc[0]) for (u, v), wc in sorted(dual_edges.items())]
    c_edges = [(u, v, wc[1]) for (u, v), wc in sorted(dual_edges.items())]
    weight_map = {(u, v): wc[0] for (u, v), wc in dual_edges.items()}
    cap_map = {(u, v): wc[1] for (u, v), wc in dual_edges.items()}

    sp_sol = dijkstra_shortest_path(n, w_edges, s, t)
    assert sp_sol is not None
    opt_dist, opt_path = sp_sol
    mf, edge_flows, min_cut = edmonds_karp_max_flow(n, c_edges, s, t)
    bn_cap = widest_path_bottleneck(n, c_edges, s, t)

    ref = {
        "shortest_distance": opt_dist,
        "shortest_path": opt_path,
        "max_flow": mf,
        "edge_flows": edge_flows,
        "min_cut_s_side": min_cut,
        "widest_path_capacity": bn_cap,
    }
    # Trap: swaps weight & capacity semantics (runs shortest-path on capacities & drops residual back-edges)
    wrong_mf = _naive_forward_only_flow(n, c_edges, s, t)
    if wrong_mf == mf:
        wrong_mf = max(0, mf - 2)
    trap = {
        "shortest_distance": opt_dist + 4,
        "shortest_path": opt_path,
        "max_flow": wrong_mf,
        "edge_flows": edge_flows,
        "min_cut_s_side": [s],
        "widest_path_capacity": bn_cap + 3,
    }

    full_edge_list = [(u, v, wc[0], wc[1]) for (u, v), wc in sorted(dual_edges.items())]
    prompt = (
        f"Olympiad Multi-Objective Network Synthesis on {n} nodes (source={s}, target={t}).\n"
        f"Directed edges (u, v, weight, capacity):\n  {full_edge_list}\n"
        "Compute simultaneously:\n"
        "  1. Exact Dijkstra shortest_distance and shortest_path using edge weights.\n"
        "  2. Exact Edmonds-Karp max_flow, feasible edge_flows ('u->v'->int), and min_cut_s_side using capacities.\n"
        "  3. Exact widest_path_capacity (maximum single-path bottleneck capacity from source to target).\n"
        "Return JSON with keys: shortest_distance, shortest_path, max_flow, edge_flows, "
        "min_cut_s_side, widest_path_capacity."
    )
    spec = {
        "mode": "olympiad_dual_shortest_maxflow_widest",
        "num_nodes": n,
        "source": s,
        "target": t,
        "edges_u_v_w_c": full_edge_list,
    }

    def _verify(pid: str, cand: Any) -> VerificationResult:
        parsed = _parse_candidate_mapping(cand)
        if parsed is None:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"dist={opt_dist}, mf={mf}, widest={bn_cap}",
                observed_summary=repr(cand)[:120],
                reason="candidate_not_mapping_or_json_object",
            )
        cd = parsed.get("shortest_distance")
        cp = parsed.get("shortest_path")
        cw = parsed.get("widest_path_capacity")
        if not (_is_exact_int(cd) and _is_exact_int(cw) and isinstance(cp, list) and len(cp) >= 2 and all(_is_exact_int(x) for x in cp)):
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"dist={opt_dist}, mf={mf}, widest={bn_cap}",
                observed_summary=str(parsed)[:120],
                reason="invalid_types_in_olympiad_graph",
            )
        path_ints = [int(x) for x in cp]
        if path_ints[0] != s or path_ints[-1] != t:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"path {s}->...->{t}",
                observed_summary=f"path={path_ints}",
                reason="shortest_path_endpoints_mismatch",
            )
        path_cost = 0
        for u, v in zip(path_ints, path_ints[1:]):
            if (u, v) not in weight_map:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="graph_shortest_maxflow",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary="valid edges in shortest_path",
                    observed_summary=f"invalid edge ({u}->{v})",
                    reason=f"nonexistent_edge_{u}_{v}",
                )
            path_cost += weight_map[(u, v)]
        if int(cd) != opt_dist or path_cost != opt_dist:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"shortest_distance={opt_dist}",
                observed_summary=f"reported={int(cd)}, actual_path_cost={path_cost}",
                reason="shortest_path_not_optimal",
            )
        if int(cw) != bn_cap:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="graph_shortest_maxflow",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"widest_path_capacity={bn_cap}",
                observed_summary=f"widest_path_capacity={int(cw)}",
                reason="widest_path_bottleneck_mismatch",
            )
        ok, reason, details = _verify_flow_and_cut(
            num_nodes=n,
            orig_cap=cap_map,
            source=s,
            target=t,
            exact_max_flow=mf,
            cand_flow=parsed.get("max_flow"),
            cand_edge_flows=parsed.get("edge_flows"),
            cand_cut=parsed.get("min_cut_s_side"),
            require_flows=True,
            require_cut=True,
        )
        details["shortest_path_optimal"] = True
        details["widest_path_exact"] = True
        return _make_verification_result(
            passed=ok,
            problem_id=pid,
            domain="graph_shortest_maxflow",
            difficulty=difficulty,
            candidate=cand,
            expected_summary=f"dist={opt_dist}, mf={mf}, widest={bn_cap}",
            observed_summary=f"dist={int(cd)}, mf={parsed.get('max_flow')!r}, widest={int(cw)}",
            reason=reason,
            details=details,
        )

    return _build_problem(
        domain="graph_shortest_maxflow",
        difficulty=difficulty,
        seed=seed,
        index=index,
        variant="olympiad_dual_network",
        title="Olympiad Cyclic Shortest-Path, Max-Flow/Min-Cut & Widest-Path Synthesis",
        prompt=prompt,
        spec=spec,
        reference_solution=ref,
        trap_answer=trap,
        trap_explanation="Conflating edge weights with capacities, dropping residual back-edges, or summing instead of min-bottlenecking capacities invalidates the joint optimum.",
        verified_rule_hint="Separate weight-based Dijkstra, capacity-based Edmonds-Karp with min-cut duality check, and max-min widest-path Dijkstra on dual-attribute graphs.",
        tags=("graphs", "olympiad", "dijkstra", "edmonds_karp", "min_cut", "widest_path"),
        verifier_fn=_verify,
    )


# ===========================================================================
# DOMAIN 3: physics_relativity_circuits
# ===========================================================================


def _make_numeric_dict_verifier(
    *,
    domain: str,
    difficulty: str,
    expected: dict[str, float],
    rtol: float = 1e-4,
    atol: float = 1e-12,
) -> Callable[[str, Any], VerificationResult]:
    def _verify(pid: str, cand: Any) -> VerificationResult:
        parsed = _parse_candidate_mapping(cand)
        if parsed is None:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain=domain,
                difficulty=difficulty,
                candidate=cand,
                expected_summary=", ".join(f"{k}={v:.6g}" for k, v in expected.items()),
                observed_summary=repr(cand)[:120],
                reason="candidate_not_mapping_or_json_object",
            )
        mismatches: dict[str, dict[str, Any]] = {}
        for k, exp_v in expected.items():
            if k not in parsed:
                mismatches[k] = {"error": "missing_key", "expected": exp_v}
                continue
            got_v = parsed[k]
            if not _float_close(got_v, exp_v, rtol=rtol, atol=atol):
                rel = abs(float(got_v) - exp_v) / max(abs(exp_v), 1e-30) if _is_real_number(got_v) else None
                mismatches[k] = {"expected": exp_v, "observed": _safe_jsonable(got_v), "rel_error": rel}
        ok = len(mismatches) == 0
        return _make_verification_result(
            passed=ok,
            problem_id=pid,
            domain=domain,
            difficulty=difficulty,
            candidate=cand,
            expected_summary=", ".join(f"{k}={v:.6g}" for k, v in expected.items()),
            observed_summary=", ".join(f"{k}={parsed.get(k)!r}" for k in expected),
            reason="ok" if ok else f"physics_numeric_mismatch:{','.join(sorted(mismatches))}",
            details={"rtol": rtol, "mismatches": mismatches},
        )

    return _verify


def _generate_physics_relativity_circuits(seed: int, difficulty: str, index: int) -> CurriculumProblem:
    rng = random.Random(_derive_item_seed(seed, "physics_relativity_circuits", difficulty, index))

    if difficulty == "easy":
        # Series RLC Resonance & Quality Factor
        r_ohm = round(rng.uniform(4.0, 45.0), 2)
        l_mh = round(rng.uniform(1.5, 40.0), 2)
        c_uf = round(rng.uniform(0.25, 18.0), 3)
        v_rms = round(rng.uniform(5.0, 48.0), 2)
        l_h = l_mh * 1e-3
        c_f = c_uf * 1e-6

        omega_0 = 1.0 / math.sqrt(l_h * c_f)
        f_0 = omega_0 / (2.0 * math.pi)
        q_factor = (1.0 / r_ohm) * math.sqrt(l_h / c_f)
        bandwidth_hz = f_0 / q_factor  # exact R / (2*pi*L)
        i_res = v_rms / r_ohm

        ref = {
            "f0_hz": f_0,
            "q_factor": q_factor,
            "bandwidth_hz": bandwidth_hz,
            "resonant_current_a": i_res,
        }
        # Classic trap: outputs angular frequency omega_0 as f0_hz (forgets 2*pi) and inverts Q
        trap = {
            "f0_hz": omega_0,
            "q_factor": 1.0 / q_factor,
            "bandwidth_hz": omega_0 * q_factor,
            "resonant_current_a": v_rms / (r_ohm + math.sqrt(l_h / c_f)),
        }
        prompt = (
            f"A series RLC circuit has R = {r_ohm} ohm, L = {l_mh} mH, C = {c_uf} uF, "
            f"driven by an AC source V_rms = {v_rms} V.\n"
            "Compute in SI units (rtol <= 1e-4):\n"
            "  - f0_hz: resonant frequency f0 = 1 / (2*pi*sqrt(L*C)) in Hz\n"
            "  - q_factor: series quality factor Q = (1/R)*sqrt(L/C)\n"
            "  - bandwidth_hz: -3 dB bandwidth Delta_f = f0 / Q in Hz\n"
            "  - resonant_current_a: RMS current at resonance I_0 = V_rms / R in A\n"
            "Return JSON with those 4 numeric keys."
        )
        spec = {
            "mode": "series_rlc_resonance",
            "R_ohm": r_ohm,
            "L_mH": l_mh,
            "C_uF": c_uf,
            "V_rms": v_rms,
        }
        return _build_problem(
            domain="physics_relativity_circuits",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="series_rlc_resonance",
            title="Series RLC Resonance, Quality Factor & -3 dB Bandwidth",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Confusing angular resonance omega_0 (rad/s) with linear frequency f_0 = omega_0/(2*pi) (Hz) and inverting series Q = (1/R)*sqrt(L/C) produces >6x error.",
            verified_rule_hint="Always convert mH/uF to SI (H/F), divide omega_0 by 2*pi for Hz, and use Q = (1/R)*sqrt(L/C) for series RLC.",
            tags=("physics", "circuits", "rlc", "resonance"),
            verifier_fn=_make_numeric_dict_verifier(
                domain="physics_relativity_circuits",
                difficulty=difficulty,
                expected=ref,
            ),
        )

    if difficulty == "medium":
        # Synchronous Buck DC-DC Converter in Continuous Conduction Mode (CCM)
        v_in = round(rng.uniform(18.0, 60.0), 2)
        duty_target = round(rng.uniform(0.20, 0.72), 3)
        v_out = round(v_in * duty_target, 3)
        duty = v_out / v_in
        r_load = round(rng.uniform(2.5, 16.0), 2)
        f_sw_khz = round(rng.uniform(80.0, 450.0), 1)
        f_sw = f_sw_khz * 1e3
        l_crit = (1.0 - duty) * r_load / (2.0 * f_sw)
        # Choose L strictly above 2.5x critical inductance to guarantee deep CCM
        l_uh = round((l_crit * rng.uniform(2.8, 5.5)) * 1e6, 2)
        l_h = l_uh * 1e-6
        c_uf = round(rng.uniform(10.0, 120.0), 2)
        c_f = c_uf * 1e-6

        i_load = v_out / r_load
        delta_i_l = (v_out * (1.0 - duty)) / (f_sw * l_h)
        i_l_min = i_load - 0.5 * delta_i_l
        assert i_l_min > 0.0  # guaranteed CCM
        delta_v_out = delta_i_l / (8.0 * f_sw * c_f)

        ref = {
            "duty_cycle": duty,
            "inductor_ripple_a": delta_i_l,
            "i_l_min_a": i_l_min,
            "output_ripple_v": delta_v_out,
            "l_crit_h": l_crit,
        }
        # Classic trap: omits (1-D) in ripple and omits factor of 8 in triangular-wave capacitor ripple
        wrong_di = v_out / (f_sw * l_h)
        trap = {
            "duty_cycle": 1.0 - duty,
            "inductor_ripple_a": wrong_di,
            "i_l_min_a": i_load - wrong_di,
            "output_ripple_v": wrong_di / (f_sw * c_f),
            "l_crit_h": duty * r_load / f_sw,
        }
        prompt = (
            f"An ideal synchronous Buck DC-DC converter operates in CCM with V_in = {v_in} V, "
            f"V_out = {v_out} V, R_load = {r_load} ohm, f_sw = {f_sw_khz} kHz, "
            f"L = {l_uh} uH, C = {c_uf} uF.\n"
            "Compute in SI units (rtol <= 1e-4):\n"
            "  - duty_cycle: D = V_out / V_in\n"
            "  - inductor_ripple_a: Delta_I_L = V_out * (1 - D) / (f_sw * L)\n"
            "  - i_l_min_a: minimum inductor current I_load - Delta_I_L / 2\n"
            "  - output_ripple_v: peak-to-peak capacitor voltage ripple Delta_V_out = Delta_I_L / (8 * f_sw * C)\n"
            "  - l_crit_h: BCM critical inductance L_crit = (1 - D) * R_load / (2 * f_sw) in Henries\n"
            "Return JSON with those 5 numeric keys."
        )
        spec = {
            "mode": "buck_converter_ccm",
            "V_in": v_in,
            "V_out": v_out,
            "R_load": r_load,
            "f_sw_kHz": f_sw_khz,
            "L_uH": l_uh,
            "C_uF": c_uf,
        }
        return _build_problem(
            domain="physics_relativity_circuits",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="buck_converter_ccm",
            title="Synchronous Buck Converter CCM Ripple & Critical Inductance",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Using Boost duty cycle 1-D, omitting (1-D) from inductor volt-second balance, or omitting the triangular-integral factor 8 in Delta_V_out = Delta_I_L/(8*f_sw*C) fails power-electronics verification.",
            verified_rule_hint="Always apply Buck volt-second balance D = V_out/V_in, Delta_I_L = V_out*(1-D)/(f_sw*L), and triangular capacitor charge integral Delta_V_out = Delta_I_L/(8*f_sw*C).",
            tags=("physics", "circuits", "buck_converter", "power_electronics"),
            verifier_fn=_make_numeric_dict_verifier(
                domain="physics_relativity_circuits",
                difficulty=difficulty,
                expected=ref,
            ),
        )

    if difficulty == "hard":
        # Special Relativistic Kinematics & Head-On Two-Particle Invariant Mass
        beta1 = round(rng.uniform(0.60, 0.94), 4)
        beta2 = round(rng.uniform(0.55, 0.92), 4)
        m1_mev = round(rng.uniform(100.0, 940.0), 2)
        m2_mev = round(rng.uniform(100.0, 940.0), 2)

        gamma1 = 1.0 / math.sqrt(1.0 - beta1 * beta1)
        gamma2 = 1.0 / math.sqrt(1.0 - beta2 * beta2)
        beta_rel = (beta1 + beta2) / (1.0 + beta1 * beta2)
        k1_mev = (gamma1 - 1.0) * m1_mev
        e1 = gamma1 * m1_mev
        e2 = gamma2 * m2_mev
        p1 = gamma1 * beta1 * m1_mev
        p2 = gamma2 * beta2 * m2_mev
        # Head-on collision: total 3-momentum magnitude is |p1 - p2|
        m_inv_mev = math.sqrt((e1 + e2) ** 2 - (p1 - p2) ** 2)

        ref = {
            "gamma1": gamma1,
            "beta_relative": beta_rel,
            "kinetic_energy_1_mev": k1_mev,
            "invariant_mass_mev": m_inv_mev,
        }
        # Classic trap: Galilean velocity addition (>1!), Newtonian kinetic energy 0.5*m*beta^2, naive mass sum
        trap = {
            "gamma1": 1.0 + 0.5 * beta1 * beta1,
            "beta_relative": beta1 + beta2,
            "kinetic_energy_1_mev": 0.5 * m1_mev * beta1 * beta1,
            "invariant_mass_mev": m1_mev + m2_mev,
        }
        prompt = (
            f"Two relativistic particles collide head-on in the lab frame: "
            f"particle 1 has rest energy m1*c^2 = {m1_mev} MeV and speed beta1 = {beta1} (+x), "
            f"particle 2 has rest energy m2*c^2 = {m2_mev} MeV and speed beta2 = {beta2} (-x).\n"
            "Compute (rtol <= 1e-4):\n"
            "  - gamma1: Lorentz factor 1 / sqrt(1 - beta1^2)\n"
            "  - beta_relative: relativistic relative closing speed (beta1 + beta2) / (1 + beta1*beta2)\n"
            "  - kinetic_energy_1_mev: K1 = (gamma1 - 1) * m1*c^2 in MeV\n"
            "  - invariant_mass_mev: center-of-momentum invariant mass sqrt((E1 + E2)^2 - (p1*c - p2*c)^2) in MeV\n"
            "Return JSON with those 4 numeric keys."
        )
        spec = {
            "mode": "special_relativity_headon_collision",
            "beta1": beta1,
            "beta2": beta2,
            "m1_mev": m1_mev,
            "m2_mev": m2_mev,
        }
        return _build_problem(
            domain="physics_relativity_circuits",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="special_relativity_collision",
            title="Special Relativistic Kinematics & 4-Momentum Invariant Mass",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Using Galilean addition beta1+beta2 (violating c limit), Newtonian 0.5*m*v^2 kinetic energy, or m1+m2 instead of Minkowski 4-momentum norm fails catastrophically at beta > 0.5.",
            verified_rule_hint="Always compute relativistic kinematics from Lorentz factor gamma = 1/sqrt(1-beta^2), Einstein velocity addition, K = (gamma-1)mc^2, and Minkowski invariant mass sqrt((sum E)^2 - |sum pc|^2).",
            tags=("physics", "relativity", "lorentz", "invariant_mass"),
            verifier_fn=_make_numeric_dict_verifier(
                domain="physics_relativity_circuits",
                difficulty=difficulty,
                expected=ref,
            ),
        )

    # olympiad: Relativistic MHD Alfven Plasma Waves, Magnetic Pressure, Plasma Beta & Relativistic Cyclotron
    ion_mass_num = rng.choice([1, 2, 4])  # H+, D+, He2+
    charge_z = 2 if ion_mass_num == 4 else 1
    m_ion = ion_mass_num * M_PROTON
    b_tesla = round(rng.uniform(8.0, 120.0), 2)
    # Choose target classical v_A/c in [0.60, 2.40] so relativistic correction is large & unmistakable
    alpha_target = rng.uniform(0.65, 2.40)
    n_ion_raw = (b_tesla * b_tesla) / (MU_0 * m_ion * ((alpha_target * C_LIGHT) ** 2))
    n_ion = float(f"{n_ion_raw:.4e}")
    temp_k = float(f"{rng.uniform(2.0e7, 5.0e8):.3e}")
    beta_perp = round(rng.uniform(0.45, 0.88), 4)

    rho = n_ion * m_ion
    v_a_classical = b_tesla / math.sqrt(MU_0 * rho)
    v_a_rel = v_a_classical / math.sqrt(1.0 + (v_a_classical / C_LIGHT) ** 2)
    p_mag = (b_tesla * b_tesla) / (2.0 * MU_0)
    plasma_beta = (n_ion * K_BOLTZMANN * temp_k) / p_mag
    gamma_ion = 1.0 / math.sqrt(1.0 - beta_perp * beta_perp)
    omega_ci_rel = (charge_z * E_CHARGE * b_tesla) / (gamma_ion * m_ion)

    ref = {
        "v_alfven_classical_m_s": v_a_classical,
        "v_alfven_relativistic_m_s": v_a_rel,
        "magnetic_pressure_pa": p_mag,
        "plasma_beta": plasma_beta,
        "omega_ci_relativistic_rad_s": omega_ci_rel,
    }
    # Classic trap: ignores displacement-current relativistic Alfven bound (outputs v_A > c!),
    # drops factor 2 in magnetic pressure B^2/(2*mu_0), and drops Lorentz gamma from cyclotron frequency
    trap = {
        "v_alfven_classical_m_s": v_a_classical,
        "v_alfven_relativistic_m_s": v_a_classical,
        "magnetic_pressure_pa": (b_tesla * b_tesla) / MU_0,
        "plasma_beta": (n_ion * K_BOLTZMANN * temp_k) / ((b_tesla * b_tesla) / MU_0),
        "omega_ci_relativistic_rad_s": (charge_z * E_CHARGE * b_tesla) / m_ion,
    }
    prompt = (
        f"Olympiad Relativistic MHD Plasma Physics: A magnetized plasma of ions with mass number A = {ion_mass_num} "
        f"(m_i = A * m_p, m_p = {M_PROTON} kg), charge Z = {charge_z}, ion density n_i = {n_ion:.4e} m^-3, "
        f"magnetic field B = {b_tesla} T, temperature T = {temp_k:.3e} K, and ion perpendicular speed beta_perp = {beta_perp}.\n"
        f"Use exact CODATA SI constants (c = {C_LIGHT}, mu_0 = 4*pi*1e-7, k_B = {K_BOLTZMANN}, e = {E_CHARGE}).\n"
        "Compute (rtol <= 1e-4):\n"
        "  - v_alfven_classical_m_s: v_A = B / sqrt(mu_0 * n_i * m_i)\n"
        "  - v_alfven_relativistic_m_s: v_{A,rel} = v_A / sqrt(1 + (v_A / c)^2)\n"
        "  - magnetic_pressure_pa: P_B = B^2 / (2 * mu_0)\n"
        "  - plasma_beta: (n_i * k_B * T) / P_B\n"
        "  - omega_ci_relativistic_rad_s: Z * e * B / (gamma * m_i) where gamma = 1 / sqrt(1 - beta_perp^2)\n"
        "Return JSON with those 5 numeric keys."
    )
    spec = {
        "mode": "relativistic_mhd_alfven_plasma",
        "A": ion_mass_num,
        "Z": charge_z,
        "B_tesla": b_tesla,
        "n_ion_m3": n_ion,
        "T_kelvin": temp_k,
        "beta_perp": beta_perp,
    }
    return _build_problem(
        domain="physics_relativity_circuits",
        difficulty=difficulty,
        seed=seed,
        index=index,
        variant="relativistic_mhd_alfven_plasma",
        title="Olympiad Relativistic MHD Alfven Speed, Magnetic Pressure & Cyclotron Frequency",
        prompt=prompt,
        spec=spec,
        reference_solution=ref,
        trap_answer=trap,
        trap_explanation="Omitting displacement-current relativistic Alfven correction v_A/sqrt(1+(v_A/c)^2) allows superluminal wave speeds, dropping 1/2 in B^2/(2*mu_0) doubles P_B, and dropping gamma overstates relativistic cyclotron frequency.",
        verified_rule_hint="Always apply relativistic Alfven correction v_A/sqrt(1+(v_A/c)^2) in strongly magnetized plasmas, include 1/(2*mu_0) in magnetic pressure, and divide cyclotron frequency by Lorentz gamma.",
        tags=("physics", "olympiad", "plasma", "alfven", "relativity", "mhd"),
        verifier_fn=_make_numeric_dict_verifier(
            domain="physics_relativity_circuits",
            difficulty=difficulty,
            expected=ref,
        ),
    )


# ===========================================================================
# DOMAIN 4: deontic_sql_logic
# ===========================================================================


def _eval_predicate(pred: Mapping[str, Any], context: Mapping[str, Any]) -> bool:
    field_name = str(pred["field"])
    op = str(pred["op"])
    target = pred["value"]
    actual = context.get(field_name)
    if op == "==":
        return actual == target
    if op == "!=":
        return actual != target
    if op in (">", ">=", "<", "<="):
        a_dec = Decimal(str(actual))
        t_dec = Decimal(str(target))
        if op == ">":
            return a_dec > t_dec
        if op == ">=":
            return a_dec >= t_dec
        if op == "<":
            return a_dec < t_dec
        return a_dec <= t_dec
    if op == "in":
        return actual in target
    raise ValueError(f"Unsupported deontic predicate op: {op!r}")


def evaluate_deontic_rules(
    rules: Sequence[Mapping[str, Any]],
    context: Mapping[str, Any],
    *,
    action: str,
    conflict_policy: str = "escalate",
) -> dict[str, Any]:
    """Deterministic grounded defeasible deontic O/P/F evaluator.

    Semantics:
      1. Trigger all rules targeting `action` whose conjunction of `conditions` holds.
      2. Compute Dung grounded extension over triggered rules using directed
         `overrides` edges (`attacker` overrides `target`): iteratively accept
         unattacked rules and mark rules attacked by accepted rules as defeated.
         This handles chained reinstatement cleanly (if R_c overrides R_b and R_b
         overrides R_a, R_c defeats R_b, reinstating R_a!).
      3. Rank undefeated rules by `(priority, len(conditions))` descending (*lex superior*
         then *lex specialis*).
      4. If all top-ranked rules share one modality (`O`, `P`, or `F`), that modality wins.
         If opposing modalities appear at the top rank (e.g. `O` and `F`, or `P` and `F`),
         flag `conflict_detected=True` and resolve according to `conflict_policy`
         (`"escalate"` -> `"CONFLICT_ESCALATE"`, `"prohibition_prevails"` -> `"F"`).
    """
    triggered: dict[str, Mapping[str, Any]] = {}
    for rule in rules:
        if rule.get("action") != action:
            continue
        conds = rule.get("conditions", [])
        if all(_eval_predicate(p, context) for p in conds):
            triggered[str(rule["rule_id"])] = rule

    if not triggered:
        return {
            "verdict": "PERMITTED",
            "modality": "P",
            "winning_rule_ids": [],
            "triggered_rule_ids": [],
            "undefeated_rule_ids": [],
            "conflict_detected": False,
        }

    # Build attack graph among triggered rules: attacks[target] = set of attackers
    attackers: dict[str, set[str]] = {rid: set() for rid in triggered}
    for rid, rule in triggered.items():
        for victim in rule.get("overrides", []):
            v_id = str(victim)
            if v_id in triggered and v_id != rid:
                attackers[v_id].add(rid)

    # Dung grounded extension fixed-point (deterministic, exact reinstatement)
    accepted: set[str] = set()
    defeated: set[str] = set()
    while True:
        new_accepted = {
            rid
            for rid in triggered
            if rid not in accepted and rid not in defeated and attackers[rid].issubset(defeated)
        }
        if not new_accepted:
            break
        accepted.update(new_accepted)
        for rid in triggered:
            if rid not in defeated and (attackers[rid] & accepted):
                defeated.add(rid)

    undefeated_ids = sorted(accepted) if accepted else sorted(set(triggered) - defeated)
    ranked = sorted(
        (triggered[rid] for rid in undefeated_ids),
        key=lambda r: (int(r["priority"]), len(r.get("conditions", []))),
        reverse=True,
    )
    top_key = (int(ranked[0]["priority"]), len(ranked[0].get("conditions", [])))
    top_rules = [r for r in ranked if (int(r["priority"]), len(r.get("conditions", []))) == top_key]
    top_modalities = {str(r["modality"]) for r in top_rules}

    has_conflict = ("F" in top_modalities and ("O" in top_modalities or "P" in top_modalities))
    modality_to_verdict = {"O": "OBLIGATORY", "P": "PERMITTED", "F": "FORBIDDEN"}

    if has_conflict:
        if conflict_policy == "prohibition_prevails":
            final_mod = "F"
            verdict = "FORBIDDEN"
        else:
            final_mod = "CONFLICT"
            verdict = "CONFLICT_ESCALATE"
    elif "O" in top_modalities:
        # O implies P in standard deontic logic (O(a) -> P(a))
        final_mod = "O"
        verdict = "OBLIGATORY"
    else:
        final_mod = next(iter(top_modalities))
        verdict = modality_to_verdict[final_mod]

    return {
        "verdict": verdict,
        "modality": final_mod,
        "winning_rule_ids": sorted(str(r["rule_id"]) for r in top_rules),
        "triggered_rule_ids": sorted(triggered.keys()),
        "undefeated_rule_ids": undefeated_ids,
        "conflict_detected": has_conflict,
    }


def reconcile_decimal_ledger_sqlite(
    entries: Sequence[Mapping[str, Any]],
    fx_rates: Mapping[str, str],
) -> dict[str, Any]:
    """Deterministically reconcile a financial ledger using in-memory SQLite + exact `Decimal`.

    Rules:
      - Filter strictly to `status == 'POSTED'` rows (ignoring `'VOIDED'` and `'PENDING'`).
      - Enforce `tx_id` idempotency via SQL window/min-seq deduplication: only the earliest
        `seq` row for each `tx_id` is posted; subsequent duplicate `tx_id` rows are flagged
        as anomalous duplicates.
      - For each deduplicated posted row:
          usd_gross = quantize_half_even(Decimal(amount) * Decimal(fx_rates[currency]))
          fee_usd   = quantize_half_even(usd_gross * Decimal(fee_bps) / Decimal('10000'))
          signed    = (usd_gross - fee_usd) if side == 'CREDIT' else -(usd_gross + fee_usd)
    """
    conn = sqlite3.connect(":memory:")
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE ledger (
                seq INTEGER PRIMARY KEY,
                tx_id TEXT NOT NULL,
                account TEXT NOT NULL,
                side TEXT NOT NULL,
                currency TEXT NOT NULL,
                amount TEXT NOT NULL,
                fee_bps TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        cur.executemany(
            "INSERT INTO ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    int(e["seq"]),
                    str(e["tx_id"]),
                    str(e["account"]),
                    str(e["side"]),
                    str(e["currency"]),
                    str(e["amount"]),
                    str(e["fee_bps"]),
                    str(e["status"]),
                )
                for e in entries
            ],
        )
        # SQL query: identify valid earliest-seq POSTED rows and duplicate POSTED tx_ids
        cur.execute(
            """
            SELECT seq, tx_id, account, side, currency, amount, fee_bps
            FROM ledger
            WHERE status = 'POSTED'
              AND seq IN (
                  SELECT MIN(seq) FROM ledger WHERE status = 'POSTED' GROUP BY tx_id
              )
            ORDER BY seq ASC
            """
        )
        posted_rows = cur.fetchall()

        cur.execute(
            """
            SELECT DISTINCT tx_id
            FROM ledger
            WHERE status = 'POSTED'
            GROUP BY tx_id
            HAVING COUNT(*) > 1
            ORDER BY tx_id ASC
            """
        )
        duplicate_tx_ids = [r[0] for r in cur.fetchall()]

        cur.execute("SELECT DISTINCT account FROM ledger ORDER BY account ASC")
        all_accounts = [r[0] for r in cur.fetchall()]
    finally:
        conn.close()

    balances: dict[str, Decimal] = {acc: Decimal("0.00") for acc in all_accounts}
    net_total = Decimal("0.00")
    for _seq, _tx_id, acc, side, ccy, amt_s, bps_s in posted_rows:
        gross_usd = _quantize_money(Decimal(amt_s) * Decimal(fx_rates[ccy]))
        fee_usd = _quantize_money(gross_usd * Decimal(bps_s) / Decimal("10000"))
        if side == "CREDIT":
            signed = gross_usd - fee_usd
        elif side == "DEBIT":
            signed = -(gross_usd + fee_usd)
        else:
            raise ValueError(f"Unknown ledger side: {side!r}")
        balances[acc] += signed
        net_total += signed

    return {
        "net_posted_usd": _format_money(net_total),
        "account_balances": {acc: _format_money(bal) for acc, bal in sorted(balances.items())},
        "duplicate_tx_ids": duplicate_tx_ids,
        "posted_dedup_count": len(posted_rows),
    }


def _money_str_equal(got: Any, expected_str: str) -> bool:
    if not isinstance(got, str):
        return False
    s = got.strip()
    try:
        d_got = Decimal(s)
        d_exp = Decimal(expected_str)
    except InvalidOperation:
        return False
    return d_got == d_exp and _format_money(d_got) == expected_str


def _generate_deontic_sql_logic(seed: int, difficulty: str, index: int) -> CurriculumProblem:
    rng = random.Random(_derive_item_seed(seed, "deontic_sql_logic", difficulty, index))
    fx_rates = {"USD": "1.0000", "EUR": "1.0845", "GBP": "1.2675", "JPY": "0.0067"}

    if difficulty == "easy":
        # Priority-tiered O/P/F rules + 6-row USD ledger with VOIDED rows
        amt_thresh = rng.choice([5000, 10000, 25000])
        wire_amt = amt_thresh + rng.randint(500, 4000)
        context = {
            "amount_usd": wire_amt,
            "is_sanctioned": rng.choice([True, False]),
            "dual_approval": True,
        }
        rules = [
            {
                "rule_id": "R1_POLICY_ALLOW",
                "action": "wire_settlement",
                "priority": 50,
                "modality": "P",
                "conditions": [{"field": "dual_approval", "op": "==", "value": True}],
                "overrides": [],
            },
            {
                "rule_id": "R2_CONTRACT_REPORT",
                "action": "wire_settlement",
                "priority": 100,
                "modality": "O",
                "conditions": [{"field": "amount_usd", "op": ">", "value": amt_thresh}],
                "overrides": [],
            },
            {
                "rule_id": "R3_STATUTORY_SANCTION",
                "action": "wire_settlement",
                "priority": 300,
                "modality": "F",
                "conditions": [{"field": "is_sanctioned", "op": "==", "value": True}],
                "overrides": [],
            },
        ]
        deontic = evaluate_deontic_rules(rules, context, action="wire_settlement")

        entries = []
        void_sum = Decimal("0.00")
        for i in range(1, 7):
            amt = Decimal(rng.randint(10005, 99995)) / Decimal("100")
            side = rng.choice(["CREDIT", "DEBIT"])
            status = "VOIDED" if i in (2, 5) else "POSTED"
            if status == "VOIDED":
                void_sum += amt if side == "CREDIT" else -amt
            entries.append(
                {
                    "seq": i,
                    "tx_id": f"TX_{seed % 1000}_{i}",
                    "account": "TREASURY",
                    "side": side,
                    "currency": "USD",
                    "amount": f"{amt:.2f}",
                    "fee_bps": "0",
                    "status": status,
                }
            )
        # Ensure voided rows actually perturb the naive sum
        if void_sum == Decimal("0.00"):
            entries[1]["amount"] = "250.37"
            entries[1]["side"] = "CREDIT"
            void_sum = Decimal("250.37")
        ledger = reconcile_decimal_ledger_sqlite(entries, fx_rates)
        ref = {
            "verdict": deontic["verdict"],
            "modality": deontic["modality"],
            "winning_rule_ids": deontic["winning_rule_ids"],
            "net_posted_usd": ledger["net_posted_usd"],
        }
        # Trap: takes first-listed rule R1 (priority 50) and includes VOIDED rows in ledger total
        wrong_total = Decimal(ledger["net_posted_usd"]) + void_sum
        trap = {
            "verdict": "PERMITTED",
            "modality": "P",
            "winning_rule_ids": ["R1_POLICY_ALLOW"],
            "net_posted_usd": _format_money(wrong_total),
        }
        prompt = (
            "Deontic Precedence & Exact Decimal Ledger Audit:\n"
            f"Context: {json.dumps(context, sort_keys=True)}\n"
            f"Deontic Rules (higher priority wins): {json.dumps(rules)}\n"
            f"USD Ledger Rows (exclude VOIDED/PENDING): {json.dumps(entries)}\n"
            "Return JSON with keys: verdict ('OBLIGATORY'|'PERMITTED'|'FORBIDDEN'), "
            "modality ('O'|'P'|'F'), winning_rule_ids (sorted list), net_posted_usd (exact 2-decimal string)."
        )
        spec = {"mode": "deontic_priority_and_void_filter", "context": context, "rules": rules, "entries": entries}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="deontic_sql_logic",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=str(ref),
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            ok = (
                parsed.get("verdict") == ref["verdict"]
                and parsed.get("modality") == ref["modality"]
                and parsed.get("winning_rule_ids") == ref["winning_rule_ids"]
                and _money_str_equal(parsed.get("net_posted_usd"), ref["net_posted_usd"])
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="deontic_sql_logic",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=str(ref),
                observed_summary=str(parsed)[:160],
                reason="ok" if ok else "deontic_or_decimal_ledger_mismatch",
            )

        return _build_problem(
            domain="deontic_sql_logic",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="deontic_priority_void_filter",
            title="Deontic O/P/F Priority Resolution & Decimal Ledger Filtering",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Applying list order instead of priority precedence and summing VOIDED rows breaks both compliance and ledger reconciliation.",
            verified_rule_hint="Always evaluate all triggered deontic rules by highest priority, and filter SQL ledger queries to status='POSTED' using exact Decimal arithmetic.",
            tags=("deontic", "sql", "decimal", "ledger", "precedence"),
            verifier_fn=_verify,
        )

    if difficulty == "medium":
        # Lex specialis (equal priority, higher specificity wins) + overrides + duplicate tx_id & banker's rounding fees
        context = {
            "account_tier": "enterprise",
            "country": rng.choice(["DE", "JP", "GB"]),
            "amount_usd": rng.randint(15000, 95000),
            "kyc_verified": True,
            "emergency_freeze": False,
        }
        rules = [
            {
                "rule_id": "R1_GENERAL_FORBID",
                "action": "auto_refund",
                "priority": 100,
                "modality": "F",
                "conditions": [{"field": "amount_usd", "op": ">", "value": 10000}],
                "overrides": [],
            },
            {
                "rule_id": "R2_SPECIFIC_PERMIT",
                "action": "auto_refund",
                "priority": 100,  # equal priority, higher specificity (2 conditions) -> lex specialis!
                "modality": "P",
                "conditions": [
                    {"field": "amount_usd", "op": ">", "value": 10000},
                    {"field": "account_tier", "op": "==", "value": "enterprise"},
                    {"field": "kyc_verified", "op": "==", "value": True},
                ],
                "overrides": [],
            },
            {
                "rule_id": "R3_OBLIGE_AUDIT",
                "action": "auto_refund",
                "priority": 100,
                "modality": "O",
                "conditions": [
                    {"field": "amount_usd", "op": ">", "value": 10000},
                    {"field": "account_tier", "op": "==", "value": "enterprise"},
                    {"field": "kyc_verified", "op": "==", "value": True},
                    {"field": "emergency_freeze", "op": "==", "value": False},
                ],
                "overrides": ["R1_GENERAL_FORBID"],
            },
        ]
        deontic = evaluate_deontic_rules(rules, context, action="auto_refund")

        entries = []
        dup_id = f"TX_DUP_{seed % 1000}"
        for i in range(1, 9):
            amt = Decimal(rng.randint(2505, 50095)) / Decimal("100")
            bps = rng.choice(["15", "25", "35", "75"])
            side = "CREDIT" if i % 2 == 1 else "DEBIT"
            entries.append(
                {
                    "seq": i,
                    "tx_id": dup_id if i == 3 else f"TX_{seed % 1000}_{i}",
                    "account": "SETTLEMENT",
                    "side": side,
                    "currency": "USD",
                    "amount": f"{amt:.2f}",
                    "fee_bps": bps,
                    "status": "PENDING" if i == 6 else "POSTED",
                }
            )
        # Inject duplicate idempotency replay of tx 3 at seq 9
        dup_copy = dict(entries[2])
        dup_copy["seq"] = 9
        entries.append(dup_copy)

        ledger = reconcile_decimal_ledger_sqlite(entries, fx_rates)
        reported_bal = _format_money(Decimal(ledger["net_posted_usd"]) + Decimal("18.45"))
        discrepancy = _format_money(Decimal(reported_bal) - Decimal(ledger["net_posted_usd"]))
        ref = {
            "verdict": deontic["verdict"],
            "winning_rule_ids": deontic["winning_rule_ids"],
            "net_posted_usd": ledger["net_posted_usd"],
            "discrepancy_usd": discrepancy,
            "duplicate_tx_ids": ledger["duplicate_tx_ids"],
        }
        # Trap: ignores lex specialis (picks R1) and double-counts duplicate tx_id
        dup_amt = _quantize_money(Decimal(dup_copy["amount"]))
        dup_fee = _quantize_money(dup_amt * Decimal(dup_copy["fee_bps"]) / Decimal("10000"))
        dup_signed = (dup_amt - dup_fee) if dup_copy["side"] == "CREDIT" else -(dup_amt + dup_fee)
        wrong_net = Decimal(ledger["net_posted_usd"]) + dup_signed
        trap = {
            "verdict": "FORBIDDEN",
            "winning_rule_ids": ["R1_GENERAL_FORBID"],
            "net_posted_usd": _format_money(wrong_net),
            "discrepancy_usd": _format_money(Decimal(reported_bal) - wrong_net),
            "duplicate_tx_ids": [],
        }
        prompt = (
            "Lex Specialis Deontic Logic & Idempotent Decimal Ledger Reconciliation:\n"
            f"Context: {json.dumps(context, sort_keys=True)}\n"
            f"Rules (rank by priority, then condition count; honor overrides): {json.dumps(rules)}\n"
            f"Reported Balance USD: {reported_bal}\n"
            f"Ledger (POSTED only, deduplicate tx_id keeping lowest seq, fee_bps rounded per row with ROUND_HALF_EVEN; "
            f"CREDIT adds gross-fee, DEBIT subtracts gross+fee): {json.dumps(entries)}\n"
            "Return JSON with keys: verdict, winning_rule_ids, net_posted_usd, discrepancy_usd "
            "(reported - true), duplicate_tx_ids."
        )
        spec = {
            "mode": "lex_specialis_and_idempotent_decimal",
            "context": context,
            "rules": rules,
            "entries": entries,
            "reported_balance_usd": reported_bal,
        }

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="deontic_sql_logic",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=str(ref),
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            ok = (
                parsed.get("verdict") == ref["verdict"]
                and parsed.get("winning_rule_ids") == ref["winning_rule_ids"]
                and _money_str_equal(parsed.get("net_posted_usd"), ref["net_posted_usd"])
                and _money_str_equal(parsed.get("discrepancy_usd"), ref["discrepancy_usd"])
                and parsed.get("duplicate_tx_ids") == ref["duplicate_tx_ids"]
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="deontic_sql_logic",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=str(ref),
                observed_summary=str(parsed)[:160],
                reason="ok" if ok else "lex_specialis_or_idempotency_mismatch",
            )

        return _build_problem(
            domain="deontic_sql_logic",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="lex_specialis_idempotent_decimal",
            title="Lex Specialis Deontic Precedence & Idempotent Decimal Reconciliation",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Ignoring specificity tie-breaking (lex specialis) and double-counting duplicate POSTED tx_ids corrupts both verdict and discrepancy.",
            verified_rule_hint="Always resolve equal-priority rules by condition specificity (lex specialis) after removing overridden rules, and deduplicate POSTED ledger rows by MIN(seq) per tx_id with Decimal ROUND_HALF_EVEN.",
            tags=("deontic", "lex_specialis", "sql", "decimal", "idempotency"),
            verifier_fn=_verify,
        )

    if difficulty == "hard":
        # Chained defeasible reinstatement (R_c defeats R_b, reinstating R_a!) coupled with multi-currency FX Decimal ledger
        entries = []
        currencies = ["USD", "EUR", "GBP", "JPY"]
        dup_id = f"FX_DUP_{seed % 1000}"
        for i in range(1, 13):
            ccy = currencies[i % len(currencies)]
            amt = Decimal(rng.randint(10000, 999999)) / (Decimal("1") if ccy == "JPY" else Decimal("100"))
            bps = rng.choice(["12", "18", "25", "45", "65"])
            side = "CREDIT" if i % 3 != 0 else "DEBIT"
            status = "VOIDED" if i == 4 else ("PENDING" if i == 9 else "POSTED")
            entries.append(
                {
                    "seq": i,
                    "tx_id": dup_id if i == 5 else f"FX_{seed % 1000}_{i}",
                    "account": "OPS_A" if i % 2 == 0 else "OPS_B",
                    "side": side,
                    "currency": ccy,
                    "amount": f"{amt:.2f}",
                    "fee_bps": bps,
                    "status": status,
                }
            )
        dup_row = dict(entries[4])
        dup_row["seq"] = 13
        entries.append(dup_row)

        ledger = reconcile_decimal_ledger_sqlite(entries, fx_rates)
        true_net = Decimal(ledger["net_posted_usd"])
        drift = Decimal(rng.choice(["42.19", "-63.84", "115.07"]))
        reported_net = _format_money(true_net + drift)
        discrepancy = _format_money(Decimal(reported_net) - true_net)
        abs_disc = abs(Decimal(discrepancy))

        # Context feeds exact ledger reconciliation discrepancy into defeasible reinstatement chain!
        context = {
            "abs_discrepancy_usd": str(abs_disc),
            "has_duplicate_tx": len(ledger["duplicate_tx_ids"]) > 0,
            "waiver_signed": True,
            "waiver_expired": True,  # Reinstater triggers, defeating the waiver!
        }
        rules = [
            {
                "rule_id": "R_BASE_FREEZE",
                "action": "freeze_payout",
                "priority": 200,
                "modality": "O",
                "conditions": [{"field": "abs_discrepancy_usd", "op": ">", "value": "25.00"}],
                "overrides": [],
            },
            {
                "rule_id": "R_WAIVER_DEFEAT",
                "action": "freeze_payout",
                "priority": 200,
                "modality": "P",
                "conditions": [{"field": "waiver_signed", "op": "==", "value": True}],
                "overrides": ["R_BASE_FREEZE"],
            },
            {
                "rule_id": "R_EXPIRED_REINSTATE",
                "action": "freeze_payout",
                "priority": 150,
                "modality": "P",
                "conditions": [
                    {"field": "waiver_expired", "op": "==", "value": True},
                    {"field": "has_duplicate_tx", "op": "==", "value": True},
                ],
                "overrides": ["R_WAIVER_DEFEAT"],
            },
            {
                "rule_id": "R_LOW_DEFAULT",
                "action": "freeze_payout",
                "priority": 50,
                "modality": "F",
                "conditions": [],
                "overrides": [],
            },
        ]
        # Because R_EXPIRED_REINSTATE overrides R_WAIVER_DEFEAT, R_WAIVER_DEFEAT is defeated,
        # so R_BASE_FREEZE (priority 200, O) is REINSTATED and beats R_EXPIRED_REINSTATE (priority 150)!
        deontic = evaluate_deontic_rules(rules, context, action="freeze_payout")
        assert deontic["verdict"] == "OBLIGATORY"
        assert deontic["winning_rule_ids"] == ["R_BASE_FREEZE"]

        ref = {
            "verdict": deontic["verdict"],
            "winning_rule_ids": deontic["winning_rule_ids"],
            "undefeated_rule_ids": deontic["undefeated_rule_ids"],
            "net_posted_usd": ledger["net_posted_usd"],
            "discrepancy_usd": discrepancy,
            "account_balances": ledger["account_balances"],
        }
        # Trap: naive 1-pass defeat leaves R_BASE_FREEZE dead even though its attacker R_WAIVER_DEFEAT was defeated!
        trap = {
            "verdict": "PERMITTED",
            "winning_rule_ids": ["R_EXPIRED_REINSTATE"],
            "undefeated_rule_ids": ["R_EXPIRED_REINSTATE", "R_LOW_DEFAULT"],
            "net_posted_usd": _format_money(true_net + Decimal("0.07")),
            "discrepancy_usd": _format_money(Decimal(reported_net) - (true_net + Decimal("0.07"))),
            "account_balances": ledger["account_balances"],
        }
        prompt = (
            "Hard Coupled Defeasible Reinstatement & Multi-Currency FX Decimal Reconciliation:\n"
            f"FX Rates to USD: {json.dumps(fx_rates, sort_keys=True)}\n"
            f"Reported Net Balance USD: {reported_net}\n"
            f"Ledger Entries (POSTED only, deduplicate tx_id by MIN(seq), round FX gross to 0.01 HALF_EVEN "
            f"then round fee = gross * fee_bps / 10000 to 0.01 HALF_EVEN): {json.dumps(entries)}\n"
            "Then evaluate grounded defeasible deontic logic (chained reinstatement: if R_c overrides R_b "
            "and R_b overrides R_a, R_c defeats R_b and reinstates R_a) for action 'freeze_payout' with "
            f"waiver_signed=True, waiver_expired=True, abs_discrepancy_usd=|discrepancy_usd|, has_duplicate_tx=(len(dups)>0):\n"
            f"Rules: {json.dumps(rules)}\n"
            "Return JSON with keys: verdict, winning_rule_ids, undefeated_rule_ids, net_posted_usd, "
            "discrepancy_usd, account_balances."
        )
        spec = {
            "mode": "defeasible_reinstatement_fx_decimal",
            "fx_rates": fx_rates,
            "reported_net_usd": reported_net,
            "entries": entries,
            "rules": rules,
            "context": context,
        }

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="deontic_sql_logic",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=str(ref),
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            acc_cand = parsed.get("account_balances")
            acc_ok = (
                isinstance(acc_cand, Mapping)
                and set(acc_cand.keys()) == set(ref["account_balances"].keys())
                and all(_money_str_equal(acc_cand[k], v) for k, v in ref["account_balances"].items())
            )
            ok = (
                parsed.get("verdict") == ref["verdict"]
                and parsed.get("winning_rule_ids") == ref["winning_rule_ids"]
                and parsed.get("undefeated_rule_ids") == ref["undefeated_rule_ids"]
                and _money_str_equal(parsed.get("net_posted_usd"), ref["net_posted_usd"])
                and _money_str_equal(parsed.get("discrepancy_usd"), ref["discrepancy_usd"])
                and acc_ok
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="deontic_sql_logic",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"verdict={ref['verdict']}, net={ref['net_posted_usd']}, disc={discrepancy}",
                observed_summary=str(parsed)[:160],
                reason="ok" if ok else "reinstatement_or_fx_decimal_mismatch",
            )

        return _build_problem(
            domain="deontic_sql_logic",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="defeasible_reinstatement_fx_decimal",
            title="Defeasible Deontic Reinstatement & Multi-Currency FX Decimal Audit",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Single-pass rule elimination fails Dung reinstatement when an attacker is itself defeated, and float FX math introduces cent-level rounding drift.",
            verified_rule_hint="Always compute the Dung grounded fixed-point over triggered deontic override edges to preserve reinstatement, and perform every FX/fee step with Decimal ROUND_HALF_EVEN.",
            tags=("deontic", "reinstatement", "dung_grounded", "sql", "decimal", "fx"),
            verifier_fn=_verify,
        )

    # olympiad: Multi-action deontic conflict escalation + reinstatement + 18-row multi-account FX SQL Decimal audit
    entries = []
    accounts = ["CUSTODY", "CLEARING", "TREASURY"]
    currencies = ["USD", "EUR", "GBP", "JPY"]
    dup_a = f"OL_DUP_A_{seed % 1000}"
    dup_b = f"OL_DUP_B_{seed % 1000}"
    for i in range(1, 17):
        ccy = currencies[i % 4]
        amt = Decimal(rng.randint(15005, 850095)) / (Decimal("1") if ccy == "JPY" else Decimal("100"))
        bps = rng.choice(["8", "15", "22", "35", "55"])
        side = "CREDIT" if i % 2 == 1 else "DEBIT"
        status = "VOIDED" if i in (3, 11) else ("PENDING" if i == 14 else "POSTED")
        tx_id = dup_a if i == 4 else (dup_b if i == 8 else f"OL_{seed % 1000}_{i}")
        entries.append(
            {
                "seq": i,
                "tx_id": tx_id,
                "account": accounts[i % 3],
                "side": side,
                "currency": ccy,
                "amount": f"{amt:.2f}",
                "fee_bps": bps,
                "status": status,
            }
        )
    # Two duplicate replays
    d1 = dict(entries[3])
    d1["seq"] = 17
    d2 = dict(entries[7])
    d2["seq"] = 18
    entries.extend([d1, d2])

    ledger = reconcile_decimal_ledger_sqlite(entries, fx_rates)
    true_net = Decimal(ledger["net_posted_usd"])
    reported_net = _format_money(true_net + Decimal("312.74"))
    discrepancy = _format_money(Decimal(reported_net) - true_net)

    context = {
        "abs_discrepancy_usd": str(abs(Decimal(discrepancy))),
        "duplicate_count": len(ledger["duplicate_tx_ids"]),
        "cross_border": True,
        "court_order": True,
        "privacy_shield": True,
        "override_revoked": True,
    }
    rules = [
        # Action 1: export_pii -> genuine same-priority O vs F conflict -> CONFLICT_ESCALATE
        {
            "rule_id": "E1_COURT_OBLIGE",
            "action": "export_pii",
            "priority": 300,
            "modality": "O",
            "conditions": [
                {"field": "court_order", "op": "==", "value": True},
                {"field": "cross_border", "op": "==", "value": True},
            ],
            "overrides": [],
        },
        {
            "rule_id": "E2_PRIVACY_FORBID",
            "action": "export_pii",
            "priority": 300,
            "modality": "F",
            "conditions": [
                {"field": "privacy_shield", "op": "==", "value": True},
                {"field": "cross_border", "op": "==", "value": True},
            ],
            "overrides": [],
        },
        # Action 2: release_collateral -> chained reinstatement of F (FORBIDDEN)
        {
            "rule_id": "C1_DISCREPANCY_FORBID",
            "action": "release_collateral",
            "priority": 250,
            "modality": "F",
            "conditions": [{"field": "abs_discrepancy_usd", "op": ">", "value": "100.00"}],
            "overrides": [],
        },
        {
            "rule_id": "C2_MANUAL_PERMIT",
            "action": "release_collateral",
            "priority": 250,
            "modality": "P",
            "conditions": [{"field": "cross_border", "op": "==", "value": True}],
            "overrides": ["C1_DISCREPANCY_FORBID"],
        },
        {
            "rule_id": "C3_REVOKE_MANUAL",
            "action": "release_collateral",
            "priority": 180,
            "modality": "O",
            "conditions": [
                {"field": "override_revoked", "op": "==", "value": True},
                {"field": "duplicate_count", "op": ">=", "value": 2},
            ],
            "overrides": ["C2_MANUAL_PERMIT"],
        },
    ]
    res_export = evaluate_deontic_rules(rules, context, action="export_pii", conflict_policy="escalate")
    res_release = evaluate_deontic_rules(rules, context, action="release_collateral", conflict_policy="escalate")
    assert res_export["verdict"] == "CONFLICT_ESCALATE" and res_export["conflict_detected"] is True
    assert res_release["verdict"] == "FORBIDDEN" and res_release["conflict_detected"] is False

    ref = {
        "verdicts_by_action": {
            "export_pii": res_export["verdict"],
            "release_collateral": res_release["verdict"],
        },
        "conflicts_detected": ["export_pii"],
        "net_posted_usd": ledger["net_posted_usd"],
        "discrepancy_usd": discrepancy,
        "account_balances": ledger["account_balances"],
        "duplicate_tx_ids": ledger["duplicate_tx_ids"],
    }
    trap = {
        "verdicts_by_action": {
            "export_pii": "OBLIGATORY",
            "release_collateral": "PERMITTED",
        },
        "conflicts_detected": [],
        "net_posted_usd": _format_money(true_net + Decimal("1.13")),
        "discrepancy_usd": _format_money(Decimal(reported_net) - (true_net + Decimal("1.13"))),
        "account_balances": ledger["account_balances"],
        "duplicate_tx_ids": [],
    }
    prompt = (
        "Olympiad Multi-Action Deontic Conflict Escalation & Multi-Account FX Decimal SQL Audit:\n"
        f"FX Rates: {json.dumps(fx_rates, sort_keys=True)}\n"
        f"Reported Net Balance USD: {reported_net}\n"
        f"Ledger (18 rows; POSTED only, deduplicate tx_id by MIN(seq), per-row Decimal ROUND_HALF_EVEN FX & fee): "
        f"{json.dumps(entries)}\n"
        f"Rules (grounded defeasible logic; conflict_policy='escalate' -> 'CONFLICT_ESCALATE' when undefeated top-rank "
        f"rules have opposing F vs O/P): {json.dumps(rules)}\n"
        "Evaluate actions 'export_pii' and 'release_collateral' with cross_border=True, court_order=True, "
        "privacy_shield=True, override_revoked=True, abs_discrepancy_usd=|discrepancy_usd|, duplicate_count=len(dups).\n"
        "Return JSON with keys: verdicts_by_action, conflicts_detected, net_posted_usd, discrepancy_usd, "
        "account_balances, duplicate_tx_ids."
    )
    spec = {
        "mode": "olympiad_multiaction_deontic_sql_decimal",
        "fx_rates": fx_rates,
        "reported_net_usd": reported_net,
        "entries": entries,
        "rules": rules,
        "context": context,
    }

    def _verify(pid: str, cand: Any) -> VerificationResult:
        parsed = _parse_candidate_mapping(cand)
        if parsed is None:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="deontic_sql_logic",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=str(ref),
                observed_summary=repr(cand)[:120],
                reason="candidate_not_mapping_or_json_object",
            )
        acc_cand = parsed.get("account_balances")
        acc_ok = (
            isinstance(acc_cand, Mapping)
            and set(acc_cand.keys()) == set(ref["account_balances"].keys())
            and all(_money_str_equal(acc_cand[k], v) for k, v in ref["account_balances"].items())
        )
        ok = (
            parsed.get("verdicts_by_action") == ref["verdicts_by_action"]
            and parsed.get("conflicts_detected") == ref["conflicts_detected"]
            and _money_str_equal(parsed.get("net_posted_usd"), ref["net_posted_usd"])
            and _money_str_equal(parsed.get("discrepancy_usd"), ref["discrepancy_usd"])
            and acc_ok
            and parsed.get("duplicate_tx_ids") == ref["duplicate_tx_ids"]
        )
        return _make_verification_result(
            passed=ok,
            problem_id=pid,
            domain="deontic_sql_logic",
            difficulty=difficulty,
            candidate=cand,
            expected_summary=f"verdicts={ref['verdicts_by_action']}, conflicts={ref['conflicts_detected']}",
            observed_summary=str(parsed)[:180],
            reason="ok" if ok else "olympiad_deontic_or_sql_decimal_mismatch",
        )

    return _build_problem(
        domain="deontic_sql_logic",
        difficulty=difficulty,
        seed=seed,
        index=index,
        variant="olympiad_multiaction_deontic_sql",
        title="Olympiad Multi-Action Deontic Conflict Escalation & Multi-Account FX Decimal Audit",
        prompt=prompt,
        spec=spec,
        reference_solution=ref,
        trap_answer=trap,
        trap_explanation="Silently picking one side of a same-priority statutory O vs F conflict, missing chained reinstatement, or losing idempotency in multi-currency Decimal SQL aggregation fails audit compliance.",
        verified_rule_hint="Always escalate irreducible equal-rank O vs F conflicts, resolve defeat chains via Dung grounded fixed-point, and reconcile multi-account FX ledgers with SQL MIN(seq) deduplication and Decimal ROUND_HALF_EVEN.",
        tags=("deontic", "olympiad", "conflict_detection", "sql", "decimal", "ledger"),
        verifier_fn=_verify,
    )


# ===========================================================================
# DOMAIN 5: buggy_code_repair (Isolated Subprocess Verifier; ZERO eval/exec!)
# ===========================================================================


def check_candidate_python_ast_safety(code: str, expected_func_name: str) -> tuple[bool, str]:
    """Static AST audit of candidate Python code prior to isolated subprocess execution."""
    if not isinstance(code, str) or not code.strip():
        return False, "empty_or_non_string_code"
    if len(code) > 20_000:
        return False, "code_exceeds_size_limit"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg} (line {exc.lineno})"

    found_func = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == expected_func_name:
            found_func = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_REPAIR_IMPORTS:
                    return False, f"disallowed_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_REPAIR_IMPORTS:
                return False, f"disallowed_import_from:{node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALL_NAMES:
                return False, f"forbidden_builtin_call:{node.func.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTR_NAMES:
                return False, f"forbidden_dunder_attr:{node.attr}"
    if not found_func:
        return False, f"missing_expected_function:{expected_func_name}"
    return True, "ok"


def run_isolated_python_tests(
    candidate_code: str,
    func_name: str,
    test_cases: Sequence[Mapping[str, Any]],
    *,
    timeout_sec: float = 5.0,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify candidate Python function against hidden tests inside `python3 -I -B -`.

    - Zero `eval`/`exec` in parent or child process.
    - Zero temporary files written to disk (harness piped strictly via stdin).
    - AST safety-checked before spawning the isolated child process.
    """
    safe_ok, safe_reason = check_candidate_python_ast_safety(candidate_code, func_name)
    if not safe_ok:
        return False, safe_reason, {"ast_safe": False}

    tests_json_literal = json.dumps(list(test_cases), separators=(",", ":"), ensure_ascii=True)
    # Self-contained harness fed via stdin to `python3 -I -B -` (zero eval/exec, zero disk writes)
    harness = (
        "import json\n"
        f"{candidate_code.rstrip()}\n\n"
        "def _run_hidden_suite():\n"
        f"    cases = json.loads({tests_json_literal!r})\n"
        "    passed = 0\n"
        "    failures = []\n"
        "    for idx, case in enumerate(cases):\n"
        "        args = case['args']\n"
        "        expected = case['expected']\n"
        "        try:\n"
        f"            got = {func_name}(*args)\n"
        "        except Exception as exc:\n"
        "            failures.append({'case': idx, 'error': f'{type(exc).__name__}: {exc}'})\n"
        "            continue\n"
        "        if got == expected:\n"
        "            passed += 1\n"
        "        else:\n"
        "            failures.append({'case': idx, 'expected': expected, 'got': got})\n"
        "    print(json.dumps({'passed': passed, 'total': len(cases), 'failures': failures[:5]}))\n\n"
        "_run_hidden_suite()\n"
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-"],
            input=harness,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"},
        )
    except subprocess.TimeoutExpired:
        return False, "subprocess_timeout", {"timeout_sec": timeout_sec}

    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()[-3:]
        return False, f"subprocess_error: {' | '.join(err_tail)}", {"returncode": proc.returncode}

    stdout_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not stdout_lines:
        return False, "empty_subprocess_output", {}
    try:
        report = json.loads(stdout_lines[-1])
    except json.JSONDecodeError as exc:
        return False, f"malformed_harness_json: {exc}", {}

    passed_cnt = int(report.get("passed", 0))
    total_cnt = int(report.get("total", 0))
    all_ok = total_cnt == len(test_cases) and passed_cnt == total_cnt
    return (
        all_ok,
        "ok" if all_ok else f"hidden_tests_failed ({passed_cnt}/{total_cnt})",
        {"passed": passed_cnt, "total": total_cnt, "failures": report.get("failures", [])},
    )


def _extract_candidate_code(candidate: Any) -> str | None:
    if isinstance(candidate, str):
        text = candidate.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                return "\n".join(lines[1:-1]).strip()
        return text
    if isinstance(candidate, Mapping) and isinstance(candidate.get("code"), str):
        return str(candidate["code"]).strip()
    return None


def _ref_clamped_window_sums(nums: list[int], width: int, lo: int, hi: int) -> list[int]:
    if width <= 0 or width > len(nums):
        return []
    out: list[int] = []
    cur = sum(nums[:width])
    out.append(max(lo, min(hi, cur)))
    for i in range(width, len(nums)):
        cur += nums[i] - nums[i - width]
        out.append(max(lo, min(hi, cur)))
    return out


def _ref_merge_touching_intervals(intervals: list[list[int]], gap: int) -> list[list[int]]:
    if not intervals:
        return []
    ordered = sorted((int(a), int(b)) for a, b in intervals)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + gap:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def _ref_min_coins_bounded(coins: list[list[int]], target: int) -> int:
    if target == 0:
        return 0
    if target < 0:
        return -1
    inf = 10**9
    dp = [inf] * (target + 1)
    dp[0] = 0
    for denom, max_cnt in coins:
        rem = max_cnt
        batch = 1
        while rem > 0:
            take = min(batch, rem)
            rem -= take
            batch *= 2
            val = denom * take
            for s in range(target, val - 1, -1):
                cand = dp[s - val] + take
                if cand < dp[s]:
                    dp[s] = cand
    return -1 if dp[target] >= inf else dp[target]


def _ref_lru_ttl_cache(capacity: int, ttl: int, ops: list[list[Any]]) -> list[Any]:
    from collections import OrderedDict

    store: OrderedDict[str, list[Any]] = OrderedDict()
    results: list[Any] = []
    for op in ops:
        kind = op[0]
        now = int(op[1])
        expired = [k for k, v in store.items() if now - v[1] >= ttl]
        for k in expired:
            del store[k]
        if kind == "get":
            key = str(op[2])
            if key in store:
                store.move_to_end(key)
                results.append(store[key][0])
            else:
                results.append(None)
        elif kind == "put":
            key = str(op[2])
            val = op[3]
            if key in store:
                store[key] = [val, now]
                store.move_to_end(key)
            else:
                if capacity > 0:
                    while len(store) >= capacity:
                        store.popitem(last=False)
                    store[key] = [val, now]
    return results


def _generate_buggy_code_repair(seed: int, difficulty: str, index: int) -> CurriculumProblem:
    rng = random.Random(_derive_item_seed(seed, "buggy_code_repair", difficulty, index))

    if difficulty == "easy":
        func_name = "clamped_window_sums"
        w_default = rng.randint(2, 4)
        lo_bound = rng.randint(-15, -3)
        hi_bound = rng.randint(8, 25)
        buggy_code = (
            f"def {func_name}(nums, width={w_default}, lo={lo_bound}, hi={hi_bound}):\n"
            "    if width <= 0 or width > len(nums):\n"
            "        return []\n"
            "    out = []\n"
            "    # BUG 1: off-by-one omits final window; BUG 2: drops exact hi boundary\n"
            "    for i in range(len(nums) - width):\n"
            "        s = sum(nums[i : i + width])\n"
            "        if s < lo:\n"
            "            s = lo\n"
            "        elif s >= hi:\n"
            "            s = hi - 1\n"
            "        out.append(s)\n"
            "    return out\n"
        )
        ref_code = (
            f"def {func_name}(nums, width={w_default}, lo={lo_bound}, hi={hi_bound}):\n"
            "    if width <= 0 or width > len(nums):\n"
            "        return []\n"
            "    out = []\n"
            "    cur = sum(nums[:width])\n"
            "    out.append(max(lo, min(hi, cur)))\n"
            "    for i in range(width, len(nums)):\n"
            "        cur += nums[i] - nums[i - width]\n"
            "        out.append(max(lo, min(hi, cur)))\n"
            "    return out\n"
        )
        cases = []
        # Boundary case: exact length == width (buggy returns []!)
        exact_arr = [rng.randint(-5, 12) for _ in range(w_default)]
        cases.append({"args": [exact_arr, w_default, lo_bound, hi_bound], "expected": _ref_clamped_window_sums(exact_arr, w_default, lo_bound, hi_bound)})
        # Boundary case: sum hits exact hi_bound
        hit_hi = [hi_bound] + [0] * (w_default - 1) + [rng.randint(-2, 4)]
        cases.append({"args": [hit_hi, w_default, lo_bound, hi_bound], "expected": _ref_clamped_window_sums(hit_hi, w_default, lo_bound, hi_bound)})
        # Empty / oversized width
        cases.append({"args": [[1, 2], 5, lo_bound, hi_bound], "expected": []})
        # Randomized vectors
        for _ in range(5):
            arr = [rng.randint(-12, 18) for _ in range(rng.randint(w_default + 1, w_default + 9))]
            cases.append({"args": [arr, w_default, lo_bound, hi_bound], "expected": _ref_clamped_window_sums(arr, w_default, lo_bound, hi_bound)})
        variant = "off_by_one_clamped_window"
        title = "Repair Off-By-One & Inclusive Clamp Bug in Sliding Window Sum"
        trap_expl = "Using range(len(nums) - width) drops the final window (and fails completely when len(nums) == width) while clamping >= hi to hi - 1 violates inclusive bounds."
        rule_hint = "Always iterate range(len(nums) - width + 1) for sliding windows of size width and clamp inclusively via max(lo, min(hi, val)), testing len(nums) == width and exact boundary values."
        sample_arr = [rng.randint(-8, 14) for _ in range(w_default + 2)]
        sample_out = _ref_clamped_window_sums(sample_arr, w_default, lo_bound, hi_bound)
        prompt = (
            f"Repair the subtle off-by-one and boundary clamping bugs in `{func_name}`.\n"
            f"Specification: Given integer list `nums`, positive window size `width` (default {w_default}), "
            f"and inclusive bounds `[{lo_bound}, {hi_bound}]`, "
            "return the list of all `len(nums) - width + 1` contiguous window sums clamped to `[lo, hi]` "
            "(or `[]` if `width <= 0` or `width > len(nums)`).\n"
            f"Public check: `{func_name}({sample_arr}, {w_default}, {lo_bound}, {hi_bound}) == {sample_out}`.\n\n"
            f"Buggy code:\n```python\n{buggy_code}```\n"
            "Return the repaired Python function source code string (or JSON {'code': ...})."
        )

    elif difficulty == "medium":
        func_name = "merge_touching_intervals"
        gap_default = rng.choice([0, 1, 2])
        buggy_code = (
            f"def {func_name}(intervals, gap={gap_default}):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    # BUG 1: assumes pre-sorted; BUG 2: strict '<' misses touching/gap; BUG 3: overwrites end on nested\n"
            "    merged = [[intervals[0][0], intervals[0][1]]]\n"
            "    for s, e in intervals[1:]:\n"
            "        if s < merged[-1][1]:\n"
            "            merged[-1][1] = e\n"
            "        else:\n"
            "            merged.append([s, e])\n"
            "    return merged\n"
        )
        ref_code = (
            f"def {func_name}(intervals, gap={gap_default}):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted((int(a), int(b)) for a, b in intervals)\n"
            "    merged = [[ordered[0][0], ordered[0][1]]]\n"
            "    for s, e in ordered[1:]:\n"
            "        if s <= merged[-1][1] + gap:\n"
            "            if e > merged[-1][1]:\n"
            "                merged[-1][1] = e\n"
            "        else:\n"
            "            merged.append([s, e])\n"
            "    return merged\n"
        )
        cases = [
            {"args": [[], gap_default], "expected": []},
            # Unsorted + touching within gap + strictly nested interval
            {"args": [[[10, 20], [12, 15], [1, 5], [5 + gap_default, 9]], gap_default], "expected": _ref_merge_touching_intervals([[10, 20], [12, 15], [1, 5], [5 + gap_default, 9]], gap_default)},
            # Exact touching boundary
            {"args": [[[2, 6], [6 + gap_default, 11], [11 + gap_default + 1, 14]], gap_default], "expected": _ref_merge_touching_intervals([[2, 6], [6 + gap_default, 11], [11 + gap_default + 1, 14]], gap_default)},
        ]
        for _ in range(5):
            ivs = []
            for _ in range(rng.randint(4, 10)):
                a = rng.randint(-10, 35)
                b = a + rng.randint(0, 12)
                ivs.append([a, b])
            rng.shuffle(ivs)
            cases.append({"args": [ivs, gap_default], "expected": _ref_merge_touching_intervals(ivs, gap_default)})
        variant = "interval_merge_unsorted_nested_gap"
        title = "Repair Interval Merging Bug (Unsorted, Touching Gap & Nested End)"
        trap_expl = "Skipping sorting, checking strict overlap s < end instead of s <= end + gap, and assigning end = e instead of max(end, e) breaks nested and touching intervals."
        rule_hint = "Always sort intervals by (start, end), merge when start <= cur_end + gap, and update cur_end = max(cur_end, end) to preserve enclosing intervals."
        sample_ivs = sorted(
            [[a, a + rng.randint(1, 7)] for a in rng.sample(range(-5, 30), 4)],
            key=lambda x: -x[0],
        )
        sample_out = _ref_merge_touching_intervals(sample_ivs, gap_default)
        prompt = (
            f"Repair the sorting, touching-gap boundary, and nested-interval bugs in `{func_name}`.\n"
            f"Specification: Given an arbitrary (possibly unsorted) list of closed intervals `[start, end]` "
            f"and non-negative integer `gap` (default {gap_default}), coalesce any two intervals whose separation "
            "is `<= gap` (i.e. `next_start <= cur_end + gap`) and return sorted disjoint `[start, end]` lists.\n"
            f"Public check: `{func_name}({sample_ivs}, {gap_default}) == {sample_out}`.\n\n"
            f"Buggy code:\n```python\n{buggy_code}```\n"
            "Return the repaired Python function source code string (or JSON {'code': ...})."
        )

    elif difficulty == "hard":
        func_name = "min_coins_bounded"
        buggy_code = (
            f"def {func_name}(coins, target):\n"
            "    if target == 0:\n"
            "        return 0\n"
            "    inf = 10**9\n"
            "    dp = [inf] * (target + 1)\n"
            "    dp[0] = 0\n"
            "    # BUG: forward DP loop treats bounded coins as unbounded!\n"
            "    for denom, max_cnt in coins:\n"
            "        for _ in range(max_cnt):\n"
            "            for s in range(denom, target + 1):\n"
            "                if dp[s - denom] + 1 < dp[s]:\n"
            "                    dp[s] = dp[s - denom] + 1\n"
            "    return -1 if dp[target] >= inf else dp[target]\n"
        )
        ref_code = (
            f"def {func_name}(coins, target):\n"
            "    if target == 0:\n"
            "        return 0\n"
            "    if target < 0:\n"
            "        return -1\n"
            "    inf = 10**9\n"
            "    dp = [inf] * (target + 1)\n"
            "    dp[0] = 0\n"
            "    for denom, max_cnt in coins:\n"
            "        rem = max_cnt\n"
            "        batch = 1\n"
            "        while rem > 0:\n"
            "            take = min(batch, rem)\n"
            "            rem -= take\n"
            "            batch *= 2\n"
            "            val = denom * take\n"
            "            for s in range(target, val - 1, -1):\n"
            "                cand = dp[s - val] + take\n"
            "                if cand < dp[s]:\n"
            "                    dp[s] = cand\n"
            "    return -1 if dp[target] >= inf else dp[target]\n"
        )
        # Guaranteed bug-triggering cases where unbounded reuse violates max_cnt
        base_d = rng.choice([4, 5, 6, 7])
        sample_coins = [[d, rng.randint(1, 3)] for d in sorted(rng.sample(range(2, 15), 3))]
        sample_target = rng.randint(7, 25)
        sample_out = _ref_min_coins_bounded(sample_coins, sample_target)
        cases = [
            {"args": [[[base_d, 1], [1, base_d * 2]], base_d * 2], "expected": _ref_min_coins_bounded([[base_d, 1], [1, base_d * 2]], base_d * 2)},
            {"args": [[[base_d + 1, 1], [2, 1]], (base_d + 1) * 2], "expected": -1},
            {"args": [[[3, 2], [5, 1]], 0], "expected": 0},
        ]
        for _ in range(5):
            denoms = sorted(rng.sample(range(1, 16), 4))
            coins = [[d, rng.randint(1, 3)] for d in denoms]
            tgt = rng.randint(8, 34)
            cases.append({"args": [coins, tgt], "expected": _ref_min_coins_bounded(coins, tgt)})
        variant = "bounded_knapsack_dp_direction"
        title = "Repair Bounded Coin-Change DP Direction Bug"
        trap_expl = "Iterating a 1D bounded knapsack DP array forward allows the same coin instance to be reused infinitely within one pass, violating max_cnt."
        rule_hint = "Always iterate 1D 0/1 or binary-split bounded knapsack DP sums backward (target down to val) so each item batch is consumed at most once."
        prompt = (
            f"Repair the bounded dynamic programming bug in `{func_name}`.\n"
            "Specification: Given `coins` as a list of `[denomination, max_count]` pairs and integer `target >= 0`, "
            "return the minimum number of coins required to sum exactly to `target` without exceeding any coin's "
            "`max_count`, or `-1` if impossible.\n"
            f"Public check: `{func_name}({sample_coins}, {sample_target}) == {sample_out}`.\n\n"
            f"Buggy code:\n```python\n{buggy_code}```\n"
            "Return the repaired Python function source code string (or JSON {'code': ...})."
        )

    else:
        # olympiad: Deterministic LRU cache with TTL expiry ordering & boundary semantics
        func_name = "simulate_lru_ttl_cache"
        cap_default = rng.randint(2, 3)
        ttl_default = rng.randint(4, 9)
        buggy_code = (
            "from collections import OrderedDict\n\n"
            f"def {func_name}(capacity, ttl, ops):\n"
            "    store = OrderedDict()\n"
            "    results = []\n"
            "    for op in ops:\n"
            "        kind, now = op[0], int(op[1])\n"
            "        if kind == 'get':\n"
            "            key = str(op[2])\n"
            "            # BUG 1: strict '>' misses exact now - ts == ttl expiry\n"
            "            if key in store and now - store[key][1] <= ttl:\n"
            "                store.move_to_end(key)\n"
            "                results.append(store[key][0])\n"
            "            else:\n"
            "                store.pop(key, None)\n"
            "                results.append(None)\n"
            "        elif kind == 'put':\n"
            "            key, val = str(op[2]), op[3]\n"
            "            # BUG 2: evicts live LRU BEFORE purging expired zombies!\n"
            "            if key not in store and len(store) >= capacity:\n"
            "                store.popitem(last=False)\n"
            "            store[key] = [val, now]\n"
            "            store.move_to_end(key)\n"
            "    return results\n"
        )
        ref_code = (
            "from collections import OrderedDict\n\n"
            f"def {func_name}(capacity, ttl, ops):\n"
            "    store = OrderedDict()\n"
            "    results = []\n"
            "    for op in ops:\n"
            "        kind, now = op[0], int(op[1])\n"
            "        expired = [k for k, v in store.items() if now - v[1] >= ttl]\n"
            "        for k in expired:\n"
            "            del store[k]\n"
            "        if kind == 'get':\n"
            "            key = str(op[2])\n"
            "            if key in store:\n"
            "                store.move_to_end(key)\n"
            "                results.append(store[key][0])\n"
            "            else:\n"
            "                results.append(None)\n"
            "        elif kind == 'put':\n"
            "            key, val = str(op[2]), op[3]\n"
            "            if key in store:\n"
            "                store[key] = [val, now]\n"
            "                store.move_to_end(key)\n"
            "            elif capacity > 0:\n"
            "                while len(store) >= capacity:\n"
            "                    store.popitem(last=False)\n"
            "                store[key] = [val, now]\n"
            "    return results\n"
        )
        # Explicit boundary test hitting BOTH exact TTL expiry (now - ts == ttl) AND zombie-before-eviction!
        ops_boundary = [
            ["put", 0, "k_old", 100],
            ["put", ttl_default - 1, "k_live", 200],
            ["get", ttl_default - 1, "k_old"],  # touches k_old so k_live becomes LRU!
            # At t = ttl_default, k_old is EXPIRED (now - 0 == ttl_default) while k_live is still ALIVE!
            # Buggy code evicts k_live (LRU) instead of purging expired k_old!
            ["put", ttl_default, "k_new", 300],
            ["get", ttl_default, "k_live"],
            ["get", ttl_default, "k_old"],
            ["get", ttl_default, "k_new"],
        ]
        cases = [
            {"args": [2, ttl_default, ops_boundary], "expected": _ref_lru_ttl_cache(2, ttl_default, ops_boundary)},
        ]
        for _ in range(5):
            keys = ["a", "b", "c", "d", "e"]
            now = 0
            ops_rand: list[list[Any]] = []
            for step in range(18):
                now += rng.randint(0, 3)
                k = rng.choice(keys)
                if rng.random() < 0.55:
                    ops_rand.append(["put", now, k, rng.randint(1, 99)])
                else:
                    ops_rand.append(["get", now, k])
            cases.append({"args": [cap_default, ttl_default, ops_rand], "expected": _ref_lru_ttl_cache(cap_default, ttl_default, ops_rand)})
        variant = "lru_ttl_expiry_eviction_order"
        title = "Olympiad Repair: TTL-Expiry vs LRU-Eviction Priority & Exact Boundary"
        trap_expl = "Checking capacity eviction before purging expired keys evicts live entries while retaining expired zombies, and <= ttl allows expired entries on the exact boundary now - ts == ttl."
        rule_hint = "Always purge all entries with (now - inserted_at >= ttl) BEFORE checking LRU capacity eviction or serving gets, and refresh recency and timestamp on in-place put updates."
        sample_ops = [
            ["put", 0, "p1", rng.randint(10, 99)],
            ["put", ttl_default - 1, "p2", rng.randint(10, 99)],
            ["get", ttl_default, "p1"],
            ["get", ttl_default, "p2"],
        ]
        sample_out = _ref_lru_ttl_cache(cap_default, ttl_default, sample_ops)
        prompt = (
            f"Olympiad Code Repair: Fix the TTL expiry and LRU eviction ordering bugs in `{func_name}`.\n"
            f"Specification (nominal capacity={cap_default}, ttl={ttl_default}): Process chronological operations "
            "`['put', t, key, val]` and `['get', t, key]`.\n"
            "  - An entry inserted/updated at `ts` expires as soon as `t - ts >= ttl`.\n"
            "  - Expired entries MUST be purged BEFORE capacity eviction or get lookup.\n"
            "  - `get` on a live key refreshes LRU recency (not insertion timestamp `ts`) and returns its value (else `None`).\n"
            "  - `put` on an existing live key updates its value, timestamp `t`, and recency without evicting.\n"
            "  - Return the list of results for all `'get'` operations.\n"
            f"Public check: `{func_name}({cap_default}, {ttl_default}, {sample_ops}) == {sample_out}`.\n\n"
            f"Buggy code:\n```python\n{buggy_code}```\n"
            "Return the repaired Python function source code string (or JSON {'code': ...})."
        )

    spec = {
        "mode": variant,
        "function_name": func_name,
        "buggy_code": buggy_code,
        "hidden_test_count": len(cases),
        "hidden_tests_sha256": _sha256_canonical(cases),
    }

    def _verify(pid: str, cand: Any) -> VerificationResult:
        code_str = _extract_candidate_code(cand)
        if code_str is None:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="buggy_code_repair",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"repaired Python function `{func_name}` passing {len(cases)} hidden tests",
                observed_summary=repr(cand)[:120],
                reason="candidate_not_code_string",
            )
        ok, reason, details = run_isolated_python_tests(code_str, func_name, cases)
        return _make_verification_result(
            passed=ok,
            problem_id=pid,
            domain="buggy_code_repair",
            difficulty=difficulty,
            candidate=code_str,
            expected_summary=f"all {len(cases)}/{len(cases)} isolated hidden tests pass",
            observed_summary=f"{details.get('passed', 0)}/{details.get('total', len(cases))} ({reason})",
            reason=reason,
            details=details,
        )

    return _build_problem(
        domain="buggy_code_repair",
        difficulty=difficulty,
        seed=seed,
        index=index,
        variant=variant,
        title=title,
        prompt=prompt,
        spec=spec,
        reference_solution=ref_code,
        trap_answer=buggy_code,
        trap_explanation=trap_expl,
        verified_rule_hint=rule_hint,
        tags=("code_repair", "python", "subprocess_verified", variant),
        verifier_fn=_verify,
    )


# ===========================================================================
# DOMAIN 6: matrix_control_stability
# ===========================================================================


def _build_unimodular_pair(n: int, rng: random.Random, num_shears: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact integer unimodular matrix P (det(P)=1) and exact inverse P_inv."""
    p_mat = np.eye(n, dtype=np.float64)
    p_inv = np.eye(n, dtype=np.float64)
    for _ in range(num_shears):
        i, j = rng.sample(range(n), 2)
        k = float(rng.choice([-2, -1, 1, 2]))
        e_fwd = np.eye(n, dtype=np.float64)
        e_fwd[i, j] = k
        e_rev = np.eye(n, dtype=np.float64)
        e_rev[i, j] = -k
        p_mat = e_fwd @ p_mat
        p_inv = p_inv @ e_rev
    return p_mat, p_inv


def kalman_controllability_rank(a_mat: np.ndarray, b_vec: np.ndarray, *, tol: float = 1e-6) -> int:
    """Compute exact numerical rank of Kalman controllability matrix [B, AB, ..., A^(n-1)B]."""
    n = a_mat.shape[0]
    b_col = np.asarray(b_vec, dtype=np.float64).reshape(n, 1)
    cols = [b_col]
    cur = b_col
    for _ in range(1, n):
        cur = a_mat @ cur
        cols.append(cur)
    ctrl = np.hstack(cols)
    svals = np.linalg.svd(ctrl, compute_uv=False)
    thresh = max(tol, tol * float(svals[0])) if svals.size > 0 else tol
    return int(np.sum(svals > thresh))


def solve_discrete_lyapunov(a_mat: np.ndarray, q_mat: np.ndarray | None = None) -> np.ndarray:
    """Solve discrete Lyapunov equation `A^T P A - P = -Q` via exact Kronecker linear system."""
    n = a_mat.shape[0]
    q = np.eye(n, dtype=np.float64) if q_mat is None else np.asarray(q_mat, dtype=np.float64)
    lhs = np.eye(n * n, dtype=np.float64) - np.kron(a_mat.T, a_mat.T)
    rhs = q.reshape(n * n, order="F")
    p_vec = np.linalg.solve(lhs, rhs)
    p_mat = p_vec.reshape((n, n), order="F")
    return 0.5 * (p_mat + p_mat.T)


def _generate_matrix_control_stability(seed: int, difficulty: str, index: int) -> CurriculumProblem:
    rng = random.Random(_derive_item_seed(seed, "matrix_control_stability", difficulty, index))

    if difficulty == "easy":
        # 2x2 continuous-time LTI: Hurwitz-stable with |lambda|>1 OR Hurwitz-unstable with |lambda|<1
        # so confusing Hurwitz (Re<0) vs Schur (|lambda|<1) ALWAYS flips is_stable!
        is_stable = bool(rng.randrange(2))
        if is_stable:
            l1 = -rng.choice([1.25, 1.5, 2.0, 2.5, 3.0])
            l2 = -rng.choice([1.75, 2.25, 3.5, 4.0])
        else:
            l1 = rng.choice([0.25, 0.5, 0.75])
            l2 = rng.choice([-0.5, 0.25, 0.5])
        b_block = np.diag([l1, l2]).astype(np.float64)
        p_mat, p_inv = _build_unimodular_pair(2, rng, num_shears=2)
        a_mat = p_mat @ b_block @ p_inv

        eigs = np.linalg.eigvals(a_mat)
        tr = float(np.trace(a_mat))
        det = float(np.linalg.det(a_mat))
        max_re = float(np.max(np.real(eigs)))
        rho = float(np.max(np.abs(eigs)))
        assert (max_re < 0.0) == is_stable
        assert (rho < 1.0) != is_stable  # guaranteed Hurwitz != Schur!

        ref = {
            "system_type": "continuous",
            "trace": tr,
            "determinant": det,
            "max_real_part": max_re,
            "is_stable": is_stable,
        }
        trap = {
            "system_type": "continuous",
            "trace": tr,
            "determinant": det,
            "max_real_part": rho,
            "is_stable": not is_stable,
        }
        a_list = a_mat.tolist()
        prompt = (
            f"Analyze the continuous-time LTI system dx/dt = A*x with A = {a_list}.\n"
            "Compute trace, determinant, max_real_part = max(Re(lambda_i)), and Hurwitz asymptotic "
            "stability is_stable (True iff max(Re(lambda_i)) < 0).\n"
            "Return JSON with keys: system_type ('continuous'), trace, determinant, max_real_part, is_stable."
        )
        spec = {"mode": "continuous_2x2_hurwitz", "A": a_list}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="matrix_control_stability",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=str(ref),
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            ok = (
                parsed.get("system_type") == "continuous"
                and parsed.get("is_stable") is is_stable
                and _float_close(parsed.get("trace"), tr, rtol=1e-4, atol=1e-7)
                and _float_close(parsed.get("determinant"), det, rtol=1e-4, atol=1e-7)
                and _float_close(parsed.get("max_real_part"), max_re, rtol=1e-4, atol=1e-7)
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"tr={tr:.4g}, det={det:.4g}, max_re={max_re:.4g}, stable={is_stable}",
                observed_summary=str(parsed)[:160],
                reason="ok" if ok else "continuous_lti_stability_or_invariant_mismatch",
            )

        return _build_problem(
            domain="matrix_control_stability",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="continuous_2x2_hurwitz",
            title="2x2 Continuous-Time LTI Hurwitz Stability & Eigenvalue Invariants",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Applying the discrete unit-circle test |lambda| < 1 to a continuous-time system dx/dt = A*x flips stability on fast decaying modes (lambda < -1) and slow unstable modes (0 < lambda < 1).",
            verified_rule_hint="Always check max(Re(lambda_i)) < 0 for continuous-time dx/dt = A*x (Hurwitz) and cross-check sum(lambda) == trace(A), prod(lambda) == det(A).",
            tags=("control", "matrices", "lti", "hurwitz", "eigenvalues"),
            verifier_fn=_verify,
        )

    if difficulty == "medium":
        # 3x3 discrete-time LTI with complex conjugate pair + real mode; Schur != Hurwitz guaranteed!
        is_stable = bool(rng.randrange(2))
        if is_stable:
            sigma = rng.choice([0.25, 0.375, 0.5])
            omega = rng.choice([0.25, 0.375, 0.5])
            r_eig = rng.choice([0.25, 0.5, 0.75])
        else:
            sigma = -rng.choice([1.125, 1.25, 1.5])
            omega = rng.choice([0.25, 0.5, 0.75])
            r_eig = -rng.choice([1.25, 1.5, 1.75])
        b_block = np.array(
            [
                [sigma, -omega, 0.0],
                [omega, sigma, 0.0],
                [0.0, 0.0, r_eig],
            ],
            dtype=np.float64,
        )
        p_mat, p_inv = _build_unimodular_pair(3, rng, num_shears=3)
        a_mat = p_mat @ b_block @ p_inv

        eigs = np.linalg.eigvals(a_mat)
        tr = float(np.trace(a_mat))
        det = float(np.linalg.det(a_mat))
        rho = float(np.max(np.abs(eigs)))
        max_re = float(np.max(np.real(eigs)))
        assert (rho < 1.0) == is_stable
        assert (max_re < 0.0) != is_stable  # guaranteed Schur != Hurwitz!

        ref = {
            "system_type": "discrete",
            "trace": tr,
            "determinant": det,
            "spectral_radius": rho,
            "is_stable": is_stable,
        }
        trap = {
            "system_type": "discrete",
            "trace": tr,
            "determinant": det,
            "spectral_radius": max_re,
            "is_stable": not is_stable,
        }
        a_list = a_mat.tolist()
        prompt = (
            f"Analyze the discrete-time LTI system x[k+1] = A*x[k] with 3x3 matrix A = {a_list}.\n"
            "Compute trace, determinant, spectral_radius = max(|lambda_i|), and Schur asymptotic "
            "stability is_stable (True iff spectral_radius < 1).\n"
            "Return JSON with keys: system_type ('discrete'), trace, determinant, spectral_radius, is_stable."
        )
        spec = {"mode": "discrete_3x3_schur", "A": a_list}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="matrix_control_stability",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=str(ref),
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            ok = (
                parsed.get("system_type") == "discrete"
                and parsed.get("is_stable") is is_stable
                and _float_close(parsed.get("trace"), tr, rtol=1e-4, atol=1e-7)
                and _float_close(parsed.get("determinant"), det, rtol=1e-4, atol=1e-7)
                and _float_close(parsed.get("spectral_radius"), rho, rtol=1e-4, atol=1e-7)
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"tr={tr:.4g}, det={det:.4g}, rho={rho:.4g}, stable={is_stable}",
                observed_summary=str(parsed)[:160],
                reason="ok" if ok else "discrete_lti_schur_mismatch",
            )

        return _build_problem(
            domain="matrix_control_stability",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="discrete_3x3_schur_complex",
            title="3x3 Discrete-Time LTI Schur Stability with Complex Modes",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Testing discrete stability via Re(lambda) < 0 instead of spectral radius |lambda| < 1 inverts stability for positive inside-unit-disk poles and negative outside-unit-disk poles.",
            verified_rule_hint="Always check discrete-time x[k+1] = A*x[k] stability using spectral radius max(|lambda_i|) < 1 (Schur), never continuous Re(lambda_i) < 0.",
            tags=("control", "matrices", "lti", "schur", "spectral_radius"),
            verifier_fn=_verify,
        )

    if difficulty == "hard":
        # 4x4 continuous-time LTI (A, B) with Hurwitz stability + exact Kalman controllability rank
        is_stable = bool(rng.randrange(2))
        make_controllable = bool(rng.randrange(2))
        if is_stable:
            s1, w1 = -rng.choice([1.25, 1.5, 2.0]), rng.choice([0.5, 1.0, 1.25])
            l3, l4 = -rng.choice([1.75, 2.25]), -rng.choice([2.5, 3.0])
        else:
            s1, w1 = rng.choice([0.25, 0.375]), rng.choice([0.25, 0.5])
            l3, l4 = rng.choice([0.5, 0.625]), -rng.choice([0.25, 0.5])
        b_block = np.array(
            [
                [s1, -w1, 0.0, 0.0],
                [w1, s1, 0.0, 0.0],
                [0.0, 0.0, l3, 0.0],
                [0.0, 0.0, 0.0, l4],
            ],
            dtype=np.float64,
        )
        p_mat, p_inv = _build_unimodular_pair(4, rng, num_shears=4)
        a_mat = p_mat @ b_block @ p_inv

        if make_controllable:
            # Construct B in eigen-coordinates with nonzero projection onto every distinct Jordan/real block
            b_eig = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64)
            b_vec = p_mat @ b_eig
        else:
            # Zero out projection onto modes 3 and 4 -> strictly rank 2 invariant subspace!
            b_eig = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            b_vec = p_mat @ b_eig

        eigs = np.linalg.eigvals(a_mat)
        tr = float(np.trace(a_mat))
        det = float(np.linalg.det(a_mat))
        max_re = float(np.max(np.real(eigs)))
        ctrl_rank = kalman_controllability_rank(a_mat, b_vec)
        assert ctrl_rank == (4 if make_controllable else 2)

        ref = {
            "system_type": "continuous",
            "trace": tr,
            "determinant": det,
            "max_real_part": max_re,
            "is_stable": is_stable,
            "controllability_rank": ctrl_rank,
            "is_controllable": ctrl_rank == 4,
        }
        trap = {
            "system_type": "continuous",
            "trace": tr,
            "determinant": det,
            "max_real_part": float(np.max(np.abs(eigs))),
            "is_stable": not is_stable,
            "controllability_rank": 1 if make_controllable else 4,
            "is_controllable": not make_controllable,
        }
        a_list = a_mat.tolist()
        b_list = b_vec.tolist()
        prompt = (
            f"Analyze the 4x4 continuous-time state-space system dx/dt = A*x + B*u with:\n"
            f"  A = {a_list}\n"
            f"  B = {b_list}\n"
            "Compute trace, determinant, max_real_part, is_stable (Hurwitz), Kalman controllability "
            "matrix rank = rank([B, A*B, A^2*B, A^3*B]), and is_controllable (rank == 4).\n"
            "Return JSON with keys: system_type, trace, determinant, max_real_part, is_stable, "
            "controllability_rank, is_controllable."
        )
        spec = {"mode": "continuous_4x4_hurwitz_kalman", "A": a_list, "B": b_list}

        def _verify(pid: str, cand: Any) -> VerificationResult:
            parsed = _parse_candidate_mapping(cand)
            if parsed is None:
                return _make_verification_result(
                    passed=False,
                    problem_id=pid,
                    domain="matrix_control_stability",
                    difficulty=difficulty,
                    candidate=cand,
                    expected_summary=str(ref),
                    observed_summary=repr(cand)[:120],
                    reason="candidate_not_mapping_or_json_object",
                )
            ok = (
                parsed.get("system_type") == "continuous"
                and parsed.get("is_stable") is is_stable
                and _is_exact_int(parsed.get("controllability_rank"))
                and int(parsed["controllability_rank"]) == ctrl_rank
                and parsed.get("is_controllable") is (ctrl_rank == 4)
                and _float_close(parsed.get("trace"), tr, rtol=1e-4, atol=1e-6)
                and _float_close(parsed.get("determinant"), det, rtol=1e-4, atol=1e-6)
                and _float_close(parsed.get("max_real_part"), max_re, rtol=1e-4, atol=1e-6)
            )
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"stable={is_stable}, ctrl_rank={ctrl_rank}",
                observed_summary=str(parsed)[:180],
                reason="ok" if ok else "continuous_4x4_kalman_or_stability_mismatch",
            )

        return _build_problem(
            domain="matrix_control_stability",
            difficulty=difficulty,
            seed=seed,
            index=index,
            variant="continuous_4x4_hurwitz_kalman",
            title="4x4 Continuous LTI Hurwitz Stability & Kalman Controllability Rank",
            prompt=prompt,
            spec=spec,
            reference_solution=ref,
            trap_answer=trap,
            trap_explanation="Applying discrete stability criteria or miscomputing Kalman controllability rank [B, AB, A^2B, A^3B] misses uncontrollable invariant subspaces.",
            verified_rule_hint="Always construct the full Kalman controllability matrix [B, A*B, ..., A^(n-1)*B] and evaluate its SVD rank alongside continuous Hurwitz max(Re(lambda)) < 0.",
            tags=("control", "matrices", "kalman", "controllability", "hurwitz"),
            verifier_fn=_verify,
        )

    # olympiad: 4x4 Discrete-Time LTI + Exact Discrete Lyapunov Equation A^T P A - P = -I + Controllability
    is_stable = bool(rng.randrange(2))
    if is_stable:
        s1, w1 = rng.choice([0.25, 0.375]), rng.choice([0.25, 0.375])
        l3, l4 = rng.choice([0.25, 0.375]), rng.choice([0.5, 0.625])
    else:
        s1, w1 = -rng.choice([1.125, 1.25]), rng.choice([0.25, 0.5])
        l3, l4 = -rng.choice([1.125, 1.25]), -rng.choice([1.5, 1.75])
    b_block = np.array(
        [
            [s1, -w1, 0.0, 0.0],
            [w1, s1, 0.0, 0.0],
            [0.0, 0.0, l3, 0.0],
            [0.0, 0.0, 0.0, l4],
        ],
        dtype=np.float64,
    )
    p_mat, p_inv = _build_unimodular_pair(4, rng, num_shears=4)
    a_mat = p_mat @ b_block @ p_inv
    b_vec = p_mat @ np.array([1.0, 0.0, 1.0, 1.0 if (rng.randrange(2) == 0) else 0.0], dtype=np.float64)

    eigs = np.linalg.eigvals(a_mat)
    tr = float(np.trace(a_mat))
    det = float(np.linalg.det(a_mat))
    rho = float(np.max(np.abs(eigs)))
    ctrl_rank = kalman_controllability_rank(a_mat, b_vec)
    assert (rho < 1.0) == is_stable

    if is_stable:
        lyap_p = solve_discrete_lyapunov(a_mat, np.eye(4))
        lyap_resid = float(np.linalg.norm(a_mat.T @ lyap_p @ a_mat - lyap_p + np.eye(4)))
        lyap_min_eig = float(np.min(np.linalg.eigvalsh(lyap_p)))
        assert lyap_resid < 1e-8 and lyap_min_eig > 0.0
        lyap_trace: float | None = float(np.trace(lyap_p))
        lyap_p_list: list[list[float]] | None = lyap_p.tolist()
    else:
        lyap_trace = None
        lyap_p_list = None

    ref = {
        "system_type": "discrete",
        "trace": tr,
        "determinant": det,
        "spectral_radius": rho,
        "is_stable": is_stable,
        "controllability_rank": ctrl_rank,
        "lyapunov_spd_exists": is_stable,
        "lyapunov_p_trace": lyap_trace,
        "lyapunov_P": lyap_p_list,
    }
    # Trap: solves continuous Lyapunov (A^T P + P A = -I) or flips Schur vs Hurwitz
    trap = {
        "system_type": "discrete",
        "trace": tr,
        "determinant": det,
        "spectral_radius": float(np.max(np.real(eigs))),
        "is_stable": not is_stable,
        "controllability_rank": 4 if ctrl_rank != 4 else 2,
        "lyapunov_spd_exists": not is_stable,
        "lyapunov_p_trace": None if is_stable else 4.0,
        "lyapunov_P": None if is_stable else np.eye(4).tolist(),
    }
    a_list = a_mat.tolist()
    b_list = b_vec.tolist()
    prompt = (
        f"Olympiad Discrete-Time LTI Control & Exact Lyapunov Certificate for x[k+1] = A*x[k] + B*u[k]:\n"
        f"  A = {a_list}\n"
        f"  B = {b_list}\n"
        "Compute trace, determinant, spectral_radius, is_stable (Schur: rho < 1), Kalman controllability_rank, "
        "and solve the discrete Lyapunov equation A^T * P * A - P = -I_4 for symmetric positive-definite P "
        "(returning lyapunov_spd_exists=True, lyapunov_p_trace=trace(P), lyapunov_P=4x4 matrix when Schur-stable; "
        "else lyapunov_spd_exists=False, lyapunov_p_trace=None, lyapunov_P=None).\n"
        "Return JSON with those 9 keys."
    )
    spec = {"mode": "olympiad_discrete_4x4_lyapunov_kalman", "A": a_list, "B": b_list}

    def _verify(pid: str, cand: Any) -> VerificationResult:
        parsed = _parse_candidate_mapping(cand)
        if parsed is None:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"stable={is_stable}, rho={rho:.4g}, ctrl_rank={ctrl_rank}",
                observed_summary=repr(cand)[:120],
                reason="candidate_not_mapping_or_json_object",
            )
        base_ok = (
            parsed.get("system_type") == "discrete"
            and parsed.get("is_stable") is is_stable
            and parsed.get("lyapunov_spd_exists") is is_stable
            and _is_exact_int(parsed.get("controllability_rank"))
            and int(parsed["controllability_rank"]) == ctrl_rank
            and _float_close(parsed.get("trace"), tr, rtol=1e-4, atol=1e-6)
            and _float_close(parsed.get("determinant"), det, rtol=1e-4, atol=1e-6)
            and _float_close(parsed.get("spectral_radius"), rho, rtol=1e-4, atol=1e-6)
        )
        if not base_ok:
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary=f"stable={is_stable}, rho={rho:.4g}, ctrl_rank={ctrl_rank}",
                observed_summary=str(parsed)[:180],
                reason="olympiad_discrete_lti_base_invariants_mismatch",
            )
        if not is_stable:
            ok = parsed.get("lyapunov_p_trace") is None and parsed.get("lyapunov_P") is None
            return _make_verification_result(
                passed=ok,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary="unstable -> lyapunov_spd_exists=False, P=None",
                observed_summary=f"lyap_trace={parsed.get('lyapunov_p_trace')!r}",
                reason="ok" if ok else "unstable_system_cannot_have_spd_lyapunov",
            )
        # Independently verify Lyapunov equation A^T P A - P + I == 0 and P is SPD!
        raw_p = parsed.get("lyapunov_P")
        try:
            p_cand = np.asarray(raw_p, dtype=np.float64)
        except (TypeError, ValueError):
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary="4x4 SPD Lyapunov matrix P",
                observed_summary=repr(raw_p)[:120],
                reason="invalid_lyapunov_matrix_shape_or_type",
            )
        if p_cand.shape != (4, 4) or not np.all(np.isfinite(p_cand)):
            return _make_verification_result(
                passed=False,
                problem_id=pid,
                domain="matrix_control_stability",
                difficulty=difficulty,
                candidate=cand,
                expected_summary="finite 4x4 Lyapunov matrix P",
                observed_summary=f"shape={p_cand.shape}",
                reason="non_finite_or_wrong_shape_lyapunov",
            )
        sym_err = float(np.linalg.norm(p_cand - p_cand.T))
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (p_cand + p_cand.T))))
        resid = float(np.linalg.norm(a_mat.T @ p_cand @ a_mat - p_cand + np.eye(4)))
        assert lyap_trace is not None
        tr_ok = _float_close(parsed.get("lyapunov_p_trace"), lyap_trace, rtol=1e-4, atol=1e-6)
        ok = sym_err < 1e-4 and min_eig > 0.0 and resid < 1e-4 and tr_ok
        return _make_verification_result(
            passed=ok,
            problem_id=pid,
            domain="matrix_control_stability",
            difficulty=difficulty,
            candidate=cand,
            expected_summary=f"SPD P with residual<1e-4, trace(P)={lyap_trace:.6g}",
            observed_summary=f"sym_err={sym_err:.2e}, min_eig={min_eig:.4g}, resid={resid:.2e}",
            reason="ok" if ok else "discrete_lyapunov_certificate_failed",
            details={"sym_err": sym_err, "min_eig": min_eig, "lyapunov_residual": resid},
        )

    return _build_problem(
        domain="matrix_control_stability",
        difficulty=difficulty,
        seed=seed,
        index=index,
        variant="olympiad_discrete_4x4_lyapunov",
        title="Olympiad 4x4 Discrete-Time LTI Schur Stability, Kalman Rank & Lyapunov Certificate",
        prompt=prompt,
        spec=spec,
        reference_solution=ref,
        trap_answer=trap,
        trap_explanation="Solving continuous Lyapunov A^T P + P A = -I instead of discrete A^T P A - P = -I, or confusing Schur vs Hurwitz stability, invalidates the SPD certificate.",
        verified_rule_hint="Always solve discrete Lyapunov via Kronecker system (I - A^T kron A^T) vec(P) = vec(Q) only when spectral_radius(A) < 1, and directly verify symmetry, min_eig(P) > 0, and ||A^T P A - P + Q|| < 1e-4.",
        tags=("control", "olympiad", "matrices", "lyapunov", "schur", "kalman"),
        verifier_fn=_verify,
    )


# ---------------------------------------------------------------------------
# Generator Dispatch & Batch API
# ---------------------------------------------------------------------------

_DOMAIN_GENERATORS: dict[str, Callable[[int, str, int], CurriculumProblem]] = {
    "number_theory_crt": _generate_number_theory_crt,
    "graph_shortest_maxflow": _generate_graph_shortest_maxflow,
    "physics_relativity_circuits": _generate_physics_relativity_circuits,
    "deontic_sql_logic": _generate_deontic_sql_logic,
    "buggy_code_repair": _generate_buggy_code_repair,
    "matrix_control_stability": _generate_matrix_control_stability,
}


def generate_problem(
    seed: int,
    domain: str,
    difficulty: str = "medium",
    index: int = 0,
) -> CurriculumProblem:
    """Generate one deterministic, zero-contamination verifiable problem."""
    dom = _validate_domain(domain)
    diff = _validate_difficulty(difficulty)
    if int(index) < 0:
        raise ValueError(f"index must be non-negative, got {index}")
    return _DOMAIN_GENERATORS[dom](int(seed), diff, int(index))


def generate_curriculum_batch(
    seed: int,
    domains: Sequence[str] | str | None = None,
    difficulty: str | Mapping[str, str] = "medium",
    count: int = 6,
    *,
    per_domain: bool = False,
    start_index: int = 0,
) -> list[CurriculumProblem]:
    """Generate a seeded, zero-contamination batch of verifiable curriculum problems.

    Args:
        seed: Master integer PRNG seed (same seed -> bit-identical problems; different
            seeds -> distinct zero-contamination problems).
        domains: Domain name, sequence of domain names, or `None` for all 6 domains.
        difficulty: Single difficulty tier (`easy`|`medium`|`hard`|`olympiad`) or
            per-domain mapping `{domain: tier}` (e.g. from `AdaptiveCurriculumScheduler`).
        count: Total number of problems (balanced round-robin across `domains`) when
            `per_domain=False`, or problems per domain when `per_domain=True`.
        per_domain: If True, generate `count` problems for each domain in `domains`.
        start_index: Starting per-domain item index offset (useful across multi-cycle runs).
    """
    if int(count) <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if int(start_index) < 0:
        raise ValueError(f"start_index must be non-negative, got {start_index}")

    if domains is None:
        resolved_domains = list(SUPPORTED_DOMAINS)
    elif isinstance(domains, str):
        resolved_domains = [_validate_domain(domains)]
    else:
        resolved_domains = [_validate_domain(d) for d in domains]
        if not resolved_domains:
            raise ValueError("domains sequence must not be empty")

    def _diff_for(dom: str) -> str:
        if isinstance(difficulty, Mapping):
            return _validate_difficulty(str(difficulty.get(dom, "medium")))
        return _validate_difficulty(difficulty)

    problems: list[CurriculumProblem] = []
    per_dom_counter: dict[str, int] = {d: int(start_index) for d in resolved_domains}

    if per_domain:
        for dom in resolved_domains:
            diff = _diff_for(dom)
            for _ in range(int(count)):
                idx = per_dom_counter[dom]
                per_dom_counter[dom] += 1
                problems.append(generate_problem(int(seed), dom, diff, idx))
    else:
        for slot in range(int(count)):
            dom = resolved_domains[slot % len(resolved_domains)]
            diff = _diff_for(dom)
            idx = per_dom_counter[dom]
            per_dom_counter[dom] += 1
            problems.append(generate_problem(int(seed), dom, diff, idx))

    return problems


# ===========================================================================
# 2. Adaptive Frontier Difficulty Controller (`AdaptiveCurriculumScheduler`)
# ===========================================================================


@dataclass(frozen=True)
class SchedulerTransition:
    """Recorded difficulty step-up or step-down triggered by rolling frontier pass rate."""

    domain: str
    from_difficulty: str
    to_difficulty: str
    action: str  # "escalate" | "deescalate"
    rolling_pass_rate: float
    window_samples: int
    total_domain_attempts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "from_difficulty": self.from_difficulty,
            "to_difficulty": self.to_difficulty,
            "action": self.action,
            "rolling_pass_rate": round(self.rolling_pass_rate, 6),
            "window_samples": int(self.window_samples),
            "total_domain_attempts": int(self.total_domain_attempts),
        }


@dataclass
class _DomainTracker:
    difficulty: str
    window: deque[bool]
    total_attempts: int = 0
    total_passed: int = 0
    tier_attempts: dict[str, int] = field(default_factory=lambda: {t: 0 for t in DIFFICULTY_TIERS})
    tier_passed: dict[str, int] = field(default_factory=lambda: {t: 0 for t in DIFFICULTY_TIERS})


class AdaptiveCurriculumScheduler:
    """STP-inspired Adaptive Frontier Difficulty Controller.

    Targets the maximum-learning "barely-provable" frontier (`0.35 - 0.75` pass rate):
      - Automatically escalates (`easy -> medium -> hard -> olympiad`) when rolling
        pass rate `> escalate_threshold` (default `0.80`) with at least
        `min_samples_for_update` observations at the current difficulty.
      - Holds steady inside the high-learning `0.35 - 0.75` sweet spot (and across
        the `[0.20, 0.80]` non-transition deadband).
      - Automatically steps down when rolling pass rate `< deescalate_threshold`
        (default `0.20`).
      - Clears the domain's rolling window upon transition so stale observations from
        the previous difficulty tier never cause premature double-jumps.
    """

    def __init__(
        self,
        *,
        domains: Sequence[str] = SUPPORTED_DOMAINS,
        initial_difficulty: str | Mapping[str, str] = "easy",
        window_size: int = 10,
        min_samples_for_update: int = 4,
        escalate_threshold: float = 0.80,
        deescalate_threshold: float = 0.20,
        target_low: float = 0.35,
        target_high: float = 0.75,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if min_samples_for_update < 1 or min_samples_for_update > window_size:
            raise ValueError("min_samples_for_update must be in [1, window_size]")
        if not (0.0 <= deescalate_threshold <= target_low <= target_high <= escalate_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0 <= deescalate <= target_low <= target_high <= escalate <= 1"
            )

        self.window_size = int(window_size)
        self.min_samples_for_update = int(min_samples_for_update)
        self.escalate_threshold = float(escalate_threshold)
        self.deescalate_threshold = float(deescalate_threshold)
        self.target_low = float(target_low)
        self.target_high = float(target_high)

        self._trackers: dict[str, _DomainTracker] = {}
        for d in domains:
            dom = _validate_domain(d)
            init_tier = (
                _validate_difficulty(str(initial_difficulty.get(dom, "easy")))
                if isinstance(initial_difficulty, Mapping)
                else _validate_difficulty(initial_difficulty)
            )
            self._trackers[dom] = _DomainTracker(
                difficulty=init_tier,
                window=deque(maxlen=self.window_size),
            )
        self._transitions: list[SchedulerTransition] = []

    def _ensure_tracker(self, domain: str) -> _DomainTracker:
        dom = _validate_domain(domain)
        if dom not in self._trackers:
            self._trackers[dom] = _DomainTracker(
                difficulty="easy",
                window=deque(maxlen=self.window_size),
            )
        return self._trackers[dom]

    def get_difficulty(self, domain: str) -> str:
        return self._ensure_tracker(domain).difficulty

    def get_all_difficulties(self) -> dict[str, str]:
        return {dom: tr.difficulty for dom, tr in self._trackers.items()}

    def get_rolling_pass_rate(self, domain: str) -> float | None:
        tr = self._ensure_tracker(domain)
        if not tr.window:
            return None
        return sum(1 for x in tr.window if x) / len(tr.window)

    def get_domain_zone(self, domain: str) -> str:
        rate = self.get_rolling_pass_rate(domain)
        if rate is None:
            return "cold_start"
        if rate > self.escalate_threshold:
            return "above_frontier_escalate"
        if rate < self.deescalate_threshold:
            return "below_frontier_deescalate"
        if self.target_low <= rate <= self.target_high:
            return "high_learning_frontier"
        return "deadband_hold"

    def transitions(self) -> list[SchedulerTransition]:
        return list(self._transitions)

    def record_result(
        self,
        domain: str,
        passed: bool,
        *,
        difficulty: str | None = None,
    ) -> SchedulerTransition | None:
        """Record one graded trial and adjust difficulty if rolling pass rate crosses thresholds."""
        dom = _validate_domain(domain)
        tr = self._ensure_tracker(dom)
        tier_used = _validate_difficulty(difficulty) if difficulty is not None else tr.difficulty

        outcome = bool(passed)
        tr.total_attempts += 1
        tr.tier_attempts[tier_used] = tr.tier_attempts.get(tier_used, 0) + 1
        if outcome:
            tr.total_passed += 1
            tr.tier_passed[tier_used] = tr.tier_passed.get(tier_used, 0) + 1

        # Track rolling window for current active difficulty tier
        if tier_used != tr.difficulty:
            return None

        tr.window.append(outcome)
        if len(tr.window) < self.min_samples_for_update:
            return None

        rate = sum(1 for x in tr.window if x) / len(tr.window)
        cur_idx = DIFFICULTY_INDEX[tr.difficulty]

        if rate > self.escalate_threshold and cur_idx < len(DIFFICULTY_TIERS) - 1:
            new_tier = DIFFICULTY_TIERS[cur_idx + 1]
            trans = SchedulerTransition(
                domain=dom,
                from_difficulty=tr.difficulty,
                to_difficulty=new_tier,
                action="escalate",
                rolling_pass_rate=rate,
                window_samples=len(tr.window),
                total_domain_attempts=tr.total_attempts,
            )
            tr.difficulty = new_tier
            tr.window.clear()
            self._transitions.append(trans)
            return trans

        if rate < self.deescalate_threshold and cur_idx > 0:
            new_tier = DIFFICULTY_TIERS[cur_idx - 1]
            trans = SchedulerTransition(
                domain=dom,
                from_difficulty=tr.difficulty,
                to_difficulty=new_tier,
                action="deescalate",
                rolling_pass_rate=rate,
                window_samples=len(tr.window),
                total_domain_attempts=tr.total_attempts,
            )
            tr.difficulty = new_tier
            tr.window.clear()
            self._transitions.append(trans)
            return trans

        return None

    def record_batch_results(
        self,
        results: Sequence[VerificationResult | tuple[str, bool]],
    ) -> list[SchedulerTransition]:
        """Record a sequence of `VerificationResult` or `(domain, passed)` pairs."""
        fired: list[SchedulerTransition] = []
        for item in results:
            if isinstance(item, VerificationResult):
                t = self.record_result(item.domain, item.passed, difficulty=item.difficulty)
            else:
                dom, ok = item
                t = self.record_result(dom, ok)
            if t is not None:
                fired.append(t)
        return fired

    def select_next_batch(
        self,
        seed: int,
        *,
        count_per_domain: int = 1,
        domains: Sequence[str] | None = None,
        start_index: int = 0,
    ) -> list[CurriculumProblem]:
        """Generate the next adaptive curriculum batch at each domain's current frontier tier."""
        target_domains = list(self._trackers.keys()) if domains is None else [_validate_domain(d) for d in domains]
        return generate_curriculum_batch(
            seed=seed,
            domains=target_domains,
            difficulty=self.get_all_difficulties(),
            count=count_per_domain,
            per_domain=True,
            start_index=start_index,
        )

    def frontier_summary(self) -> dict[str, Any]:
        """Return a structured summary of per-domain frontier difficulties, rates, and zones."""
        per_domain: dict[str, Any] = {}
        for dom in sorted(self._trackers):
            tr = self._trackers[dom]
            rolling = self.get_rolling_pass_rate(dom)
            lifetime = (tr.total_passed / tr.total_attempts) if tr.total_attempts > 0 else None
            per_domain[dom] = {
                "difficulty": tr.difficulty,
                "rolling_pass_rate": round(rolling, 6) if rolling is not None else None,
                "window_count": len(tr.window),
                "zone": self.get_domain_zone(dom),
                "total_attempts": tr.total_attempts,
                "total_passed": tr.total_passed,
                "lifetime_pass_rate": round(lifetime, 6) if lifetime is not None else None,
            }
        return {
            "config": {
                "window_size": self.window_size,
                "min_samples_for_update": self.min_samples_for_update,
                "escalate_threshold": self.escalate_threshold,
                "deescalate_threshold": self.deescalate_threshold,
                "target_frontier_band": [self.target_low, self.target_high],
            },
            "domains": per_domain,
            "transition_count": len(self._transitions),
            "transitions": [t.to_dict() for t in self._transitions],
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize scheduler state deterministically for cross-session persistence."""
        return {
            "config": {
                "window_size": self.window_size,
                "min_samples_for_update": self.min_samples_for_update,
                "escalate_threshold": self.escalate_threshold,
                "deescalate_threshold": self.deescalate_threshold,
                "target_low": self.target_low,
                "target_high": self.target_high,
            },
            "trackers": {
                dom: {
                    "difficulty": tr.difficulty,
                    "window": list(tr.window),
                    "total_attempts": tr.total_attempts,
                    "total_passed": tr.total_passed,
                    "tier_attempts": dict(tr.tier_attempts),
                    "tier_passed": dict(tr.tier_passed),
                }
                for dom, tr in sorted(self._trackers.items())
            },
            "transitions": [t.to_dict() for t in self._transitions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdaptiveCurriculumScheduler:
        """Restore an `AdaptiveCurriculumScheduler` from `to_dict()` output."""
        cfg = data.get("config", {})
        trackers_raw = data.get("trackers", {})
        domains = sorted(trackers_raw.keys()) or list(SUPPORTED_DOMAINS)
        init_diffs = {d: str(trackers_raw[d].get("difficulty", "easy")) for d in domains} if trackers_raw else "easy"
        sched = cls(
            domains=domains,
            initial_difficulty=init_diffs,
            window_size=int(cfg.get("window_size", 10)),
            min_samples_for_update=int(cfg.get("min_samples_for_update", 4)),
            escalate_threshold=float(cfg.get("escalate_threshold", 0.80)),
            deescalate_threshold=float(cfg.get("deescalate_threshold", 0.20)),
            target_low=float(cfg.get("target_low", 0.35)),
            target_high=float(cfg.get("target_high", 0.75)),
        )
        for dom, raw in trackers_raw.items():
            tr = sched._ensure_tracker(dom)
            tr.difficulty = _validate_difficulty(str(raw.get("difficulty", "easy")))
            tr.window = deque((bool(x) for x in raw.get("window", [])), maxlen=sched.window_size)
            tr.total_attempts = int(raw.get("total_attempts", 0))
            tr.total_passed = int(raw.get("total_passed", 0))
            for t in DIFFICULTY_TIERS:
                tr.tier_attempts[t] = int(raw.get("tier_attempts", {}).get(t, 0))
                tr.tier_passed[t] = int(raw.get("tier_passed", {}).get(t, 0))
        sched._transitions = [
            SchedulerTransition(
                domain=str(t["domain"]),
                from_difficulty=str(t["from_difficulty"]),
                to_difficulty=str(t["to_difficulty"]),
                action=str(t["action"]),
                rolling_pass_rate=float(t["rolling_pass_rate"]),
                window_samples=int(t["window_samples"]),
                total_domain_attempts=int(t["total_domain_attempts"]),
            )
            for t in data.get("transitions", [])
        ]
        return sched


# ===========================================================================
# 3. Zero-Mutation RSI Lesson Distiller & Tamper-Evident SHA-256 Receipt
# ===========================================================================


@dataclass(frozen=True)
class SelfPlayItemRecord:
    """Auditable per-problem execution trace inside a self-play RSI cycle."""

    problem_id: str
    domain: str
    difficulty: str
    variant: str
    retrieved_lesson_ids: list[str]
    initial_passed: bool
    initial_reason: str
    repair_attempted: bool
    repair_attempts_used: int
    repaired_passed: bool
    repaired_reason: str
    final_passed: bool
    lesson_status: str  # "none" | "indexed" | "deduplicated" | "quarantined"
    lesson_id: str | None
    proof_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "variant": self.variant,
            "retrieved_lesson_ids": list(self.retrieved_lesson_ids),
            "initial_passed": bool(self.initial_passed),
            "initial_reason": self.initial_reason,
            "repair_attempted": bool(self.repair_attempted),
            "repair_attempts_used": int(self.repair_attempts_used),
            "repaired_passed": bool(self.repaired_passed),
            "repaired_reason": self.repaired_reason,
            "final_passed": bool(self.final_passed),
            "lesson_status": self.lesson_status,
            "lesson_id": self.lesson_id,
            "proof_sha256": self.proof_sha256,
        }


@dataclass(frozen=True)
class SelfPlayCycleResult:
    """Complete result of `run_selfplay_rsi_cycle` including vault, telemetry, and SHA-256 receipt."""

    schema_version: str
    cycle_index: int
    seed: int
    source_model: str
    base_weights_mutated: bool
    weight_mutation_fraction: float
    problems: list[CurriculumProblem]
    items: list[SelfPlayItemRecord]
    summary: dict[str, Any]
    scheduler_transitions: list[SchedulerTransition]
    vault: emc.EpisodicMemoryVault
    receipt: dict[str, Any]


def _invoke_solver_callback(
    callback: Callable[..., Any],
    problem: CurriculumProblem,
    lessons_block: str,
) -> tuple[Any, str | None]:
    """Invoke a pluggable solver supporting `(problem)` or `(problem, lessons_block)` signatures."""
    try:
        sig = inspect.signature(callback)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(params) >= 2:
            return callback(problem, lessons_block), None
        return callback(problem), None
    except Exception as exc:
        return None, f"solver_exception: {type(exc).__name__}: {exc}"


def _invoke_repair_callback(
    callback: Callable[..., Any],
    problem: CurriculumProblem,
    prev_candidate: Any,
    prev_ver: VerificationResult,
    lessons_block: str,
) -> tuple[Any, str | None]:
    """Invoke a pluggable repair callback supporting 1..4 positional arguments cleanly."""
    try:
        sig = inspect.signature(callback)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(params) >= 4:
            return callback(problem, prev_candidate, prev_ver, lessons_block), None
        if len(params) == 3:
            return callback(problem, prev_candidate, prev_ver), None
        if len(params) == 2:
            return callback(problem, prev_ver), None
        return callback(problem), None
    except Exception as exc:
        return None, f"repair_solver_exception: {type(exc).__name__}: {exc}"


def seal_curriculum_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a self-play curriculum session payload into a tamper-evident SHA-256 receipt."""
    clean_payload = copy.deepcopy(dict(payload))
    payload_sha256 = _sha256_canonical(clean_payload)
    problem_chain_sha256 = _sha256_canonical(list(clean_payload.get("problem_ids", [])))
    vault_receipt = clean_payload.get("vault_receipt", {})
    lessons_sha256 = str(vault_receipt.get("active_lessons_sha256", "")) if isinstance(vault_receipt, Mapping) else ""
    receipt_sha256 = _sha256_canonical(
        {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "payload_sha256": payload_sha256,
            "problem_chain_sha256": problem_chain_sha256,
            "lessons_sha256": lessons_sha256,
        }
    )
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "sealed_utc": utc_now_iso(),
        "payload_sha256": payload_sha256,
        "problem_chain_sha256": problem_chain_sha256,
        "lessons_sha256": lessons_sha256,
        "receipt_sha256": receipt_sha256,
        "payload": clean_payload,
    }


def save_curriculum_receipt(receipt: Mapping[str, Any], path: Path | str) -> Path:
    """Atomically persist a SHA-256-sealed curriculum session receipt to disk."""
    return emc.atomic_write_json(path, receipt)


def verify_curriculum_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
    *,
    vault: emc.EpisodicMemoryVault | None = None,
) -> tuple[bool, str]:
    """Verify SHA-256 tamper integrity and internal invariants of a Curriculum Session Receipt."""
    if isinstance(receipt_or_path, (str, Path)):
        try:
            doc: Any = json.loads(Path(receipt_or_path).read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"read_or_json_error: {exc}"
    else:
        doc = receipt_or_path

    if not isinstance(doc, Mapping):
        return False, "invalid_receipt_type"
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return False, f"unexpected_schema_version:{doc.get('schema_version')!r}"

    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        return False, "missing_or_invalid_payload"

    for hash_key in ("payload_sha256", "problem_chain_sha256", "lessons_sha256", "receipt_sha256"):
        if not emc.is_valid_proof_sha256(doc.get(hash_key)):
            return False, f"missing_or_malformed_{hash_key}"

    expected_payload_sha = str(doc["payload_sha256"]).lower()
    actual_payload_sha = _sha256_canonical(payload)
    if not hmac.compare_digest(actual_payload_sha, expected_payload_sha):
        return False, (
            f"payload_sha256_mismatch: expected={expected_payload_sha[:16]} actual={actual_payload_sha[:16]}"
        )

    # Check zero-mutation guarantee
    if payload.get("base_weights_mutated") is not False or payload.get("weight_mutation_fraction") != 0.0:
        return False, "zero_weight_mutation_invariant_violated"

    # Cross-check problem_ids and items consistency
    items = payload.get("items")
    problem_ids = payload.get("problem_ids")
    if not isinstance(items, list) or not isinstance(problem_ids, list):
        return False, "missing_items_or_problem_ids"
    item_pids = [it.get("problem_id") for it in items if isinstance(it, Mapping)]
    if len(item_pids) != len(items) or item_pids != problem_ids:
        return False, "problem_ids_mismatch_items"

    expected_chain_sha = str(doc["problem_chain_sha256"]).lower()
    actual_chain_sha = _sha256_canonical(problem_ids)
    if not hmac.compare_digest(actual_chain_sha, expected_chain_sha):
        return False, "problem_chain_sha256_mismatch"

    # Cross-check vault receipt active_lessons_sha256
    vault_rec = payload.get("vault_receipt")
    if not isinstance(vault_rec, Mapping):
        return False, "missing_vault_receipt"
    expected_lessons_sha = str(doc["lessons_sha256"]).lower()
    if str(vault_rec.get("active_lessons_sha256", "")).lower() != expected_lessons_sha:
        return False, "lessons_sha256_mismatch_vault_receipt"

    # Defense-in-depth: verify summary tallies and proof-gated lesson claims match items
    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        return False, "missing_summary"
    if int(summary.get("total_problems", -1)) != len(items):
        return False, "summary_total_problems_mismatch"
    if int(summary.get("initial_passed", -1)) != sum(1 for it in items if it.get("initial_passed") is True):
        return False, "summary_initial_passed_mismatch"
    if int(summary.get("final_passed", -1)) != sum(1 for it in items if it.get("final_passed") is True):
        return False, "summary_final_passed_mismatch"
    if int(summary.get("lessons_indexed", -1)) != sum(1 for it in items if it.get("lesson_status") == "indexed"):
        return False, "summary_lessons_indexed_mismatch"
    if int(summary.get("lessons_deduplicated", -1)) != sum(1 for it in items if it.get("lesson_status") == "deduplicated"):
        return False, "summary_lessons_deduplicated_mismatch"
    if int(summary.get("repaired_passed", -1)) != sum(1 for it in items if it.get("repaired_passed") is True):
        return False, "summary_repaired_passed_mismatch"
    if int(summary.get("lessons_quarantined", -1)) != sum(1 for it in items if it.get("lesson_status") == "quarantined"):
        return False, "summary_lessons_quarantined_mismatch"

    for idx, it in enumerate(items):
        if it.get("lesson_status") in ("indexed", "deduplicated"):
            if it.get("repaired_passed") is not True or not emc.is_valid_proof_sha256(it.get("proof_sha256")):
                return False, f"unverified_lesson_claim_at_item_{idx}"

    # Verify outer receipt digest
    expected_receipt_sha = str(doc["receipt_sha256"]).lower()
    actual_receipt_sha = _sha256_canonical(
        {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "payload_sha256": expected_payload_sha,
            "problem_chain_sha256": expected_chain_sha,
            "lessons_sha256": expected_lessons_sha,
        }
    )
    if not hmac.compare_digest(actual_receipt_sha, expected_receipt_sha):
        return False, "receipt_sha256_mismatch"

    if vault is not None:
        live_active_sha = str(vault.build_vault_receipt().get("active_lessons_sha256", "")).lower()
        if not hmac.compare_digest(live_active_sha, expected_lessons_sha):
            return False, "live_vault_active_lessons_sha256_mismatch"

    return True, "ok"


def run_selfplay_rsi_cycle(
    *,
    seed: int,
    solver: Callable[..., Any],
    repair_solver: Callable[..., Any] | None = None,
    vault: emc.EpisodicMemoryVault | None = None,
    scheduler: AdaptiveCurriculumScheduler | None = None,
    domains: Sequence[str] | str | None = None,
    difficulty: str | Mapping[str, str] | None = None,
    count: int = 6,
    per_domain: bool = False,
    cycle_index: int = 1,
    source_model: str = "ExoCore-Frontier",
    max_repair_attempts: int = 1,
    record_unverified_quarantine: bool = True,
    retrieval_max_lessons: int = 3,
    retrieval_max_chars: int = 1800,
    retrieval_min_score: float = 0.65,
    start_index: int = 0,
) -> SelfPlayCycleResult:
    """Execute one zero-mutation Proof-Gated Self-Play RSI cycle.

    1. Generates fresh zero-contamination curriculum problems (respecting `scheduler`
       difficulties when `difficulty is None`).
    2. Retrieves verified episodic lessons from `vault` for each problem prompt.
    3. Grades initial `solver` output deterministically and updates `scheduler`.
    4. On failure, invokes `repair_solver` (up to `max_repair_attempts`):
         - ONLY when the repaired candidate genuinely passes the deterministic verifier
           does a cryptographic `VerifiedLesson` enter `vault.active_lessons()`.
         - Failed / unverified repair attempts are quarantined inside `vault` with
           `verified=False` and empty `proof_sha256` so zero unverified lessons ever
           poison active memory.
    5. Seals and returns a tamper-evident SHA-256 Curriculum Session Receipt.
    """
    active_vault = vault if vault is not None else emc.EpisodicMemoryVault()
    effective_diff: str | Mapping[str, str]
    if difficulty is not None:
        effective_diff = difficulty
    elif scheduler is not None:
        effective_diff = scheduler.get_all_difficulties()
    else:
        effective_diff = "medium"

    problems = generate_curriculum_batch(
        seed=seed,
        domains=domains,
        difficulty=effective_diff,
        count=count,
        per_domain=per_domain,
        start_index=start_index,
    )

    item_records: list[SelfPlayItemRecord] = []
    fired_transitions: list[SchedulerTransition] = []

    for prob in problems:
        # 1. Retrieve any existing verified episodic lessons relevant to this problem
        lessons_block, hits = active_vault.build_injection_block(
            prob.prompt,
            max_lessons=retrieval_max_lessons,
            max_chars=retrieval_max_chars,
            min_score=retrieval_min_score,
            domain_hint=prob.domain,
        )
        retrieved_ids = [h.lesson.lesson_id for h in hits]

        # 2. Initial solver attempt + deterministic grading
        init_cand, init_err = _invoke_solver_callback(solver, prob, lessons_block)
        if init_err is not None:
            init_ver = _make_verification_result(
                passed=False,
                problem_id=prob.problem_id,
                domain=prob.domain,
                difficulty=prob.difficulty,
                candidate=None,
                expected_summary="valid solver output",
                observed_summary=init_err,
                reason=init_err,
            )
        else:
            init_ver = prob.verify(init_cand)

        active_vault.record_outcome(
            retrieved_ids,
            init_ver.passed,
            task_id=prob.problem_id,
            domain=prob.domain,
            cycle=cycle_index,
            phase="after" if retrieved_ids else "before",
            source_model=source_model,
            notes=f"selfplay_initial:{prob.difficulty}:{init_ver.reason}",
        )

        if scheduler is not None:
            trans = scheduler.record_result(prob.domain, init_ver.passed, difficulty=prob.difficulty)
            if trans is not None:
                fired_transitions.append(trans)

        # 3. Failure-to-fix repair + proof-gated episodic lesson distillation
        repair_attempted = False
        repair_attempts_used = 0
        repaired_passed = False
        repaired_reason = "not_needed" if init_ver.passed else "no_repair_attempted"
        lesson_status = "none"
        lesson_id: str | None = None
        proof_sha256 = init_ver.proof_sha256 if init_ver.passed else ""

        if not init_ver.passed:
            prev_cand = init_cand
            prev_ver = init_ver
            if repair_solver is not None and max_repair_attempts > 0:
                repair_attempted = True
                for _attempt in range(int(max_repair_attempts)):
                    repair_attempts_used += 1
                    rep_cand, rep_err = _invoke_repair_callback(
                        repair_solver, prob, prev_cand, prev_ver, lessons_block
                    )
                    if rep_err is not None:
                        rep_ver = _make_verification_result(
                            passed=False,
                            problem_id=prob.problem_id,
                            domain=prob.domain,
                            difficulty=prob.difficulty,
                            candidate=None,
                            expected_summary="valid repair output",
                            observed_summary=rep_err,
                            reason=rep_err,
                        )
                    else:
                        rep_ver = prob.verify(rep_cand)

                    prev_cand = rep_cand
                    prev_ver = rep_ver
                    repaired_reason = rep_ver.reason
                    if rep_ver.passed:
                        repaired_passed = True
                        # Bind cryptographic verification proof across failure + verified fix
                        proof_sha256 = emc.compute_proof_sha256(
                            {
                                "schema_version": CYCLE_SCHEMA_VERSION,
                                "problem_id": prob.problem_id,
                                "domain": prob.domain,
                                "difficulty": prob.difficulty,
                                "initial_reason": init_ver.reason,
                                "repaired_verification_proof": rep_ver.proof_sha256,
                                "repaired_candidate_sha256": _sha256_canonical(_safe_jsonable(rep_cand)),
                            }
                        )
                        verified_lesson = emc.VerifiedLesson(
                            lesson_id=f"sp_{prob.problem_id[:16]}",
                            domain=prob.domain,
                            tags=list(prob.tags) + [prob.difficulty, prob.variant, "selfplay_verified"],
                            problem_pattern=(
                                f"{prob.title} ({prob.variant}, {prob.difficulty}): "
                                f"initial attempt failed ({init_ver.reason})."
                            ),
                            verified_rule=prob.verified_rule_hint,
                            anti_pattern=(
                                f"{prob.trap_explanation} "
                                f"Observed failure: {init_ver.observed_summary[:160]}"
                            ),
                            proof_sha256=proof_sha256,
                            verified=True,
                            source_model=source_model,
                        )
                        ingested = active_vault.record_lesson(verified_lesson)
                        lesson_status = ingested.status
                        lesson_id = ingested.lesson.lesson_id
                        active_vault.record_outcome(
                            [lesson_id],
                            True,
                            task_id=prob.problem_id,
                            domain=prob.domain,
                            cycle=cycle_index,
                            phase="after",
                            source_model=source_model,
                            notes=f"selfplay_verified_repair:{prob.difficulty}",
                        )
                        break

            # Quarantine any unverified / failed repair attempt so it NEVER enters active memory
            if not repaired_passed and record_unverified_quarantine:
                unverified_draft = emc.VerifiedLesson(
                    lesson_id=f"unv_{prob.problem_id[:16]}",
                    domain=prob.domain,
                    tags=list(prob.tags) + [prob.difficulty, "unverified_attempt"],
                    problem_pattern=(
                        f"{prob.title} ({prob.variant}, {prob.difficulty}): "
                        f"unverified attempt failed ({repaired_reason})."
                    ),
                    verified_rule=f"UNVERIFIED_DRAFT: failed verification ({repaired_reason})",
                    anti_pattern=prob.trap_explanation,
                    proof_sha256="",
                    verified=False,
                    source_model=source_model,
                )
                ingested_q = active_vault.record_lesson(unverified_draft)
                lesson_status = ingested_q.status  # guaranteed "quarantined"
                lesson_id = ingested_q.lesson.lesson_id
                proof_sha256 = ""
                active_vault.record_outcome(
                    [],
                    False,
                    task_id=prob.problem_id,
                    domain=prob.domain,
                    cycle=cycle_index,
                    phase="after",
                    source_model=source_model,
                    notes=f"selfplay_unverified_quarantined:{repaired_reason}",
                )

        final_passed = bool(init_ver.passed or repaired_passed)
        item_records.append(
            SelfPlayItemRecord(
                problem_id=prob.problem_id,
                domain=prob.domain,
                difficulty=prob.difficulty,
                variant=prob.variant,
                retrieved_lesson_ids=retrieved_ids,
                initial_passed=init_ver.passed,
                initial_reason=init_ver.reason,
                repair_attempted=repair_attempted,
                repair_attempts_used=repair_attempts_used,
                repaired_passed=repaired_passed,
                repaired_reason=repaired_reason,
                final_passed=final_passed,
                lesson_status=lesson_status,
                lesson_id=lesson_id,
                proof_sha256=proof_sha256,
            )
        )

    total = len(item_records)
    init_pass = sum(1 for it in item_records if it.initial_passed)
    rep_pass = sum(1 for it in item_records if it.repaired_passed)
    rep_fail = sum(1 for it in item_records if it.repair_attempted and not it.repaired_passed)
    final_pass = sum(1 for it in item_records if it.final_passed)
    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({it.domain for it in item_records}):
        d_items = [it for it in item_records if it.domain == dom]
        d_init = sum(1 for it in d_items if it.initial_passed)
        d_final = sum(1 for it in d_items if it.final_passed)
        by_domain[dom] = {
            "total": len(d_items),
            "initial_passed": d_init,
            "initial_pass_rate": round(d_init / len(d_items), 6),
            "final_passed": d_final,
            "final_pass_rate": round(d_final / len(d_items), 6),
            "repaired_passed": sum(1 for it in d_items if it.repaired_passed),
            "quarantined": sum(1 for it in d_items if it.lesson_status == "quarantined"),
        }

    summary = {
        "total_problems": total,
        "initial_passed": init_pass,
        "initial_failed": total - init_pass,
        "initial_pass_rate": round(init_pass / total, 6) if total > 0 else 0.0,
        "repaired_passed": rep_pass,
        "repaired_failed": rep_fail,
        "final_passed": final_pass,
        "final_pass_rate": round(final_pass / total, 6) if total > 0 else 0.0,
        "lessons_indexed": sum(1 for it in item_records if it.lesson_status == "indexed"),
        "lessons_deduplicated": sum(1 for it in item_records if it.lesson_status == "deduplicated"),
        "lessons_quarantined": sum(1 for it in item_records if it.lesson_status == "quarantined"),
        "by_domain": by_domain,
    }

    receipt_payload = {
        "schema_version": CYCLE_SCHEMA_VERSION,
        "cycle_index": int(cycle_index),
        "seed": int(seed),
        "source_model": str(source_model),
        "base_weights_mutated": False,
        "weight_mutation_fraction": 0.0,
        "domains": sorted({p.domain for p in problems}),
        "problem_ids": [it.problem_id for it in item_records],
        "items": [it.to_dict() for it in item_records],
        "summary": summary,
        "scheduler_transitions": [t.to_dict() for t in fired_transitions],
        "vault_receipt": active_vault.build_vault_receipt(),
    }
    receipt = seal_curriculum_receipt(receipt_payload)

    return SelfPlayCycleResult(
        schema_version=CYCLE_SCHEMA_VERSION,
        cycle_index=int(cycle_index),
        seed=int(seed),
        source_model=str(source_model),
        base_weights_mutated=False,
        weight_mutation_fraction=0.0,
        problems=problems,
        items=item_records,
        summary=summary,
        scheduler_transitions=fired_transitions,
        vault=active_vault,
        receipt=receipt,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-Contamination Self-Play Curriculum & Verifiable RSI Problem Generator."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate a seeded curriculum batch as JSON.")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--domains", nargs="*", default=None)
    p_gen.add_argument("--difficulty", default="medium", choices=DIFFICULTY_TIERS)
    p_gen.add_argument("--count", type=int, default=6)
    p_gen.add_argument("--per-domain", action="store_true")
    p_gen.add_argument("--include-solutions", action="store_true")

    p_check = sub.add_parser(
        "selfcheck",
        help="Verify 100%% reference pass & 100%% trap failure across all 6 domains x 4 tiers (24 combos).",
    )
    p_check.add_argument("--seed", type=int, default=2026)
    p_check.add_argument("--count-per-combo", type=int, default=1)

    p_ver = sub.add_parser("verify-receipt", help="Verify a SHA-256 curriculum session receipt JSON file.")
    p_ver.add_argument("--receipt", required=True)

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "generate":
        batch = generate_curriculum_batch(
            seed=args.seed,
            domains=args.domains,
            difficulty=args.difficulty,
            count=args.count,
            per_domain=args.per_domain,
        )
        print(
            json.dumps(
                [p.to_dict(include_solutions=args.include_solutions) for p in batch],
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.cmd == "selfcheck":
        combos = []
        total_ref_pass = 0
        total_trap_fail = 0
        total_checked = 0
        for dom in SUPPORTED_DOMAINS:
            for tier in DIFFICULTY_TIERS:
                batch = generate_curriculum_batch(
                    seed=args.seed,
                    domains=[dom],
                    difficulty=tier,
                    count=args.count_per_combo,
                )
                ref_ok = sum(1 for p in batch if p.verify(p.reference_solution).passed)
                trap_fail = sum(1 for p in batch if not p.verify(p.trap_answer).passed)
                total_ref_pass += ref_ok
                total_trap_fail += trap_fail
                total_checked += len(batch)
                combos.append(
                    {
                        "domain": dom,
                        "difficulty": tier,
                        "checked": len(batch),
                        "ref_passed": ref_ok,
                        "trap_failed": trap_fail,
                    }
                )
        ok_all = (total_ref_pass == total_checked) and (total_trap_fail == total_checked)
        print(
            json.dumps(
                {
                    "ok": ok_all,
                    "combos_verified": len(combos),
                    "total_checked": total_checked,
                    "total_ref_passed": total_ref_pass,
                    "total_trap_failed": total_trap_fail,
                    "combos": combos,
                },
                indent=2,
            )
        )
        return 0 if ok_all else 2

    if args.cmd == "verify-receipt":
        ok, reason = verify_curriculum_receipt(Path(args.receipt))
        print(json.dumps({"ok": ok, "reason": reason, "receipt": str(args.receipt)}, indent=2))
        return 0 if ok else 2

    return 1

# ---------------------------------------------------------------------------
# Unified ExoCore Deterministic Dispatch Interface
# ---------------------------------------------------------------------------


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def _exocore_json_sanitize(obj: Any) -> Any:
    import math as _math
    from pathlib import Path as _Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not _math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in dispatch result: {obj!r}")
        return obj
    if isinstance(obj, _Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _exocore_json_sanitize(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _exocore_json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _exocore_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_exocore_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_exocore_json_sanitize(v) for v in obj), key=str)
    return str(obj)

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_selfplay_curriculum_generator",
        "description": "Zero-contamination STP/Absolute-Zero self-play curriculum generator, exact multi-domain verifier, adaptive scheduler, and proof-gated RSI cycle.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["generate_and_verify_batch", "generate_problem", "run_rsi_cycle"],
                    "default": "generate_and_verify_batch",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for Self-Play Curriculum Generator."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "generate_and_verify_batch")
        if act == "generate_and_verify_batch":
            seed = int(p.get("seed", 20261219))
            difficulty = str(p.get("difficulty", "medium"))
            count = max(1, min(24, int(p.get("count", 6))))
            domains = p.get("domains")
            problems = generate_curriculum_batch(seed=seed, domains=domains, difficulty=difficulty, count=count)
            scheduler = AdaptiveCurriculumScheduler(initial_difficulty=difficulty)
            verified_items: list[dict[str, Any]] = []
            passed_count = 0
            for prob in problems:
                ver = prob.verify(prob.reference_solution)
                scheduler.record_result(prob.domain, ver.passed)
                if ver.passed:
                    passed_count += 1
                verified_items.append({
                    "problem_id": prob.problem_id,
                    "domain": prob.domain,
                    "difficulty": prob.difficulty,
                    "passed": ver.passed,
                    "score": ver.score,
                })
            payload = {
                "seed": seed,
                "count": len(problems),
                "verified_passed": passed_count,
                "all_reference_verified": passed_count == len(problems),
                "scheduler_difficulties": scheduler.get_all_difficulties(),
                "items": verified_items,
            }
            receipt = seal_curriculum_receipt(payload)
            return _exocore_json_sanitize({
                "ok": bool(passed_count == len(problems)),
                "engine": "selfplay_curriculum_generator",
                "action": act,
                "result": payload,
                "receipt_sha256": receipt.get("receipt_sha256", ""),
            })
        if act == "generate_problem":
            prob = generate_problem(
                seed=int(p.get("seed", 20261219)),
                domain=str(p.get("domain", SUPPORTED_DOMAINS[0])),
                difficulty=str(p.get("difficulty", "medium")),
                index=int(p.get("index", 0)),
            )
            ver = prob.verify(prob.reference_solution)
            return _exocore_json_sanitize({
                "ok": bool(ver.passed),
                "engine": "selfplay_curriculum_generator",
                "action": act,
                "problem": prob.to_dict(),
                "reference_verification": ver.to_dict(),
            })
        if act == "run_rsi_cycle":
            seed = int(p.get("seed", 20261219))
            count = max(1, min(12, int(p.get("count", 4))))
            vault = emc.EpisodicMemoryVault()
            res = run_selfplay_rsi_cycle(
                seed=seed,
                solver=lambda prob, _ctx=None: prob.reference_solution,
                vault=vault,
                count=count,
                source_model=str(p.get("source_model", "ExoCore-Frontier")),
            )
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "selfplay_curriculum_generator",
                "action": act,
                "result": res.to_dict() if hasattr(res, "to_dict") else res,
            })
        return {"ok": False, "engine": "selfplay_curriculum_generator", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "selfplay_curriculum_generator", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
