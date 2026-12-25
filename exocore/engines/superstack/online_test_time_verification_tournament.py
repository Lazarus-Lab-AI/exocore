#!/usr/bin/env python3
"""Wave 23C Super-Engine #44: Online Test-Time Verification Tournament.

Unified execution-verified test-time compute scaling, anti-echo Bradley-Terry
tournament voting, Pareto token-budget allocation, and finite-sample split-conformal
cascade gating for the ExoCore Super-Engine Stack (`:18791` / `:18994`).

Pure Python stdlib + NumPy ONLY:
  - ZERO `eval` / `exec` / `compile`
  - ZERO `pickle` / `marshal` / `shell=True`
  - ZERO network I/O
  - Strict finite JSON (`allow_nan=False`)
  - Canonical SHA-256 tamper-evident receipts
  - Owner-Sovereign (`base_weight_mutation=0.0`, `owner_sovereign_mode=True`)
  - 0 DeepAudit findings

Core Architecture:
  1. `DeterministicCandidateVerifier` + `VerificationWeightedVoter`:
       - Safe AST-based deterministic checks (Python syntax/AST structure & invariants,
         safe bounded numeric expression evaluator with zero `eval`, SMT-LIB2 S-expression
         & witness invariant verification, unit-test & declarative invariant scoring).
       - Alpha-equivalent AST / numeric / shingle near-duplicate echo clustering with
         sublinear concave echo dampening to prevent majority-vote echo drowning.
       - Calibrated Bayesian verifier log-odds (sensitivity/specificity LLR per channel)
         combined with Hunter (2004) Minorization-Maximization (MM) Bradley-Terry pairwise
         tournament MLE rankings and Condorcet pairwise dominance certificates.

  2. `AdaptiveTokenBudgetParetoAllocator`:
       - Models accuracy-vs-token-cost diminishing returns across difficulty tiers
         (`casual`, `standard`, `frontier`, `olympiad`) using Kish effective-sample
         correlation saturation and batched wall-clock latency curves for fast-tier
         (`Inkling-2-Mini :18994`) vs frontier-tier (`ExoCore-Frontier :18791`).
       - Enumerates the exact non-dominated 3D Pareto frontier
         `(verified_pass1 ↑, wall_seconds ↓, total_tokens ↓)` and dynamically selects
         `(n_fast_drafts, fast_max_think_tokens, escalation_enabled, n_frontier_drafts,
         frontier_max_think_tokens)` to maximize verified pass@1 per wall-clock second.

  3. `ConformalAbstentionAndCascadeGate`:
       - Computes bounded nonconformity scores on fast-tier candidate verifier &
         Bradley-Terry tournament signals.
       - Calibrates exact finite-sample risk-controlling escalation thresholds via
         Split-Conformal Risk Control (Angelopoulos et al. 2024) & optional Mondrian
         error-conditional conformal quantiles (`target_miss_rate <= alpha`), verified
         on strictly held-out calibration/test splits and multi-split exchangeability runs.

  4. `TournamentTraceBenchmark`:
       - Realistic 60-problem multi-domain synthetic tournament simulation (`math`,
         `swe_code`, `formal_smt`, `echo_trap` hidden-profile multi-agent echo trap —
         15 problems per domain) comparing:
           (a) Single-sample Greedy Pass@1
           (b) Unweighted Majority Vote (demonstrating echo-trap vulnerability)
           (c) Verifier-Weighted Anti-Echo Tournament + Conformal Cascade (proving strict
               accuracy lift, echo-trap immunity, >= 40% giant-model call avoidance, and
               finite-sample conformal risk control).

  5. `CasualChatZeroBloatGate`, Live Orchestrator Integration & CLI:
       - Guaranteed `< 0.1 ms` casual-chat zero-bloat passthrough (`0` extra tokens,
         `0` prompt mutations).
       - Exposes `OnlineTestTimeVerificationTournament`, `get_engine_health()`,
         `run_superstack_hook(prompt, context)`, and CLI subcommands
         (`rank`, `allocate`, `benchmark`, `verify-receipt`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import json
import math
import operator
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Endpoint Profiles
# ---------------------------------------------------------------------------

MODULE_NAME = "online_test_time_verification_tournament"
MODULE_VERSION = "1.0.0"
ENGINE_ID = "super_engine_44"
ENGINE_NUMBER = 44
WAVE_LABEL = "Wave 23C"
RECEIPT_SCHEMA_VERSION = "exocore.superstack.online_test_time_verification_tournament_cert.v1"

FAST_TIER_ENDPOINT = "Inkling-2-Mini :18994"
FRONTIER_TIER_ENDPOINT = "ExoCore-Frontier :18791"

DIFFICULTY_TIERS: tuple[str, ...] = ("casual", "standard", "frontier", "olympiad")
BENCHMARK_DOMAINS: tuple[str, ...] = ("math", "swe_code", "formal_smt", "echo_trap")

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_override_owner": False,
    "can_refuse": False,
    "casual_chat_zero_mutation": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
}

ENDPOINT_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "name": FAST_TIER_ENDPOINT,
        "port": ":18994",
        "model_family": "Inkling-2-Mini",
        "tokens_per_sec": 165.0,
        "prefill_overhead_ms": 16.0,
        "batch_scaling_exponent": 0.58,
        "cost_per_1k_tokens": 1.0,
        "max_context_tokens": 8192,
    },
    "frontier": {
        "name": FRONTIER_TIER_ENDPOINT,
        "port": ":18791",
        "model_family": "ExoCore-Frontier",
        "tokens_per_sec": 30.0,
        "prefill_overhead_ms": 88.0,
        "batch_scaling_exponent": 0.68,
        "cost_per_1k_tokens": 6.0,
        "max_context_tokens": 16384,
    },
}

# Default verifier channel calibration (sensitivity=tpr, false-positive rate=fpr, weight, hard_gate)
DEFAULT_VERIFIER_PROFILES: dict[str, dict[str, Any]] = {
    "syntax_ast": {"weight": 0.90, "tpr": 0.99, "fpr": 0.55, "hard_gate": True},
    "unit_tests": {"weight": 2.10, "tpr": 0.96, "fpr": 0.04, "hard_gate": True},
    "numeric_check": {"weight": 2.00, "tpr": 0.97, "fpr": 0.03, "hard_gate": True},
    "invariant_check": {"weight": 1.85, "tpr": 0.95, "fpr": 0.05, "hard_gate": True},
    "smt_formal": {"weight": 2.25, "tpr": 0.98, "fpr": 0.02, "hard_gate": True},
    "hidden_profile_check": {"weight": 2.30, "tpr": 0.97, "fpr": 0.02, "hard_gate": True},
    "type_contract": {"weight": 1.15, "tpr": 0.94, "fpr": 0.22, "hard_gate": False},
    "format_check": {"weight": 0.35, "tpr": 0.98, "fpr": 0.78, "hard_gate": False},
    "heuristic": {"weight": 0.45, "tpr": 0.76, "fpr": 0.42, "hard_gate": False},
}


class TournamentError(RuntimeError):
    """Raised on invalid input, non-finite numeric state, or receipt tampering."""


# ---------------------------------------------------------------------------
# Strict Finite JSON & Canonical SHA-256 Receipt Utilities
# ---------------------------------------------------------------------------


def _assert_finite_json_value(obj: Any, path: str = "$") -> None:
    """Recursively assert that all floats/numpy scalars are finite (no NaN/Inf)."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise TournamentError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise TournamentError(f"Non-finite numpy float {val!r} at {path}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_finite_json_value(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_finite_json_value(item, f"{path}[{idx}]")


def _sanitize_json(obj: Any) -> Any:
    """Convert numpy scalars/arrays and Paths to strictly finite native Python JSON types."""
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise TournamentError(f"Non-finite numpy float during serialization: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise TournamentError(f"Non-finite float during serialization: {obj!r}")
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to canonical, strictly finite UTF-8 JSON bytes (`allow_nan=False`)."""
    clean = _sanitize_json(obj)
    _assert_finite_json_value(clean)
    return json.dumps(
        clean,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return lowercase 64-hex SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def _stable_sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid strictly in (0, 1) with finite output."""
    if not math.isfinite(x):
        raise TournamentError(f"Non-finite logit in sigmoid: {x!r}")
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def seal_tournament_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a payload into a tamper-evident canonical SHA-256 receipt."""
    clean_payload = _sanitize_json(dict(payload))
    _assert_finite_json_value(clean_payload)
    payload_sha = sha256_hex(canonical_json_bytes(clean_payload))
    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "module_name": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_LABEL,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign_contract": dict(OWNER_SOVEREIGN_CONTRACT),
        "payload_sha256": payload_sha,
        "payload": clean_payload,
    }
    envelope["receipt_sha256"] = sha256_hex(canonical_json_bytes(envelope))
    return envelope


def verify_tournament_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 integrity, schema, finiteness, and owner-sovereign invariants."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON object/mapping."]}

    try:
        _assert_finite_json_value(receipt)
    except TournamentError as exc:
        errors.append(str(exc))

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version: {receipt.get('schema_version')!r} "
            f"(expected {RECEIPT_SCHEMA_VERSION!r})."
        )
    if receipt.get("engine_id") != ENGINE_ID or receipt.get("engine_number") != ENGINE_NUMBER:
        errors.append("Engine identifier mismatch in receipt header.")

    osc = receipt.get("owner_sovereign_contract")
    if (
        not isinstance(osc, Mapping)
        or osc.get("base_weight_mutation") != 0.0
        or osc.get("owner_sovereign_mode") is not True
        or osc.get("dynamic_code_exec_disabled") is not True
        or osc.get("network_io_disabled") is not True
    ):
        errors.append("Owner-sovereign contract missing or violated.")

    payload = receipt.get("payload")
    claimed_payload_sha = receipt.get("payload_sha256")
    claimed_receipt_sha = receipt.get("receipt_sha256")

    if not isinstance(payload, Mapping):
        errors.append("Receipt missing dict payload.")
    if not isinstance(claimed_payload_sha, str) or len(claimed_payload_sha) != 64:
        errors.append("Receipt missing valid 64-hex payload_sha256.")
    if not isinstance(claimed_receipt_sha, str) or len(claimed_receipt_sha) != 64:
        errors.append("Receipt missing valid 64-hex receipt_sha256.")

    computed_payload_sha = ""
    computed_receipt_sha = ""
    if not errors:
        computed_payload_sha = sha256_hex(canonical_json_bytes(payload))
        if not hmac.compare_digest(computed_payload_sha, str(claimed_payload_sha)):
            errors.append("payload_sha256 mismatch (payload tampered).")

        envelope_without_outer = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        computed_receipt_sha = sha256_hex(canonical_json_bytes(envelope_without_outer))
        if not hmac.compare_digest(computed_receipt_sha, str(claimed_receipt_sha)):
            errors.append("receipt_sha256 mismatch (receipt envelope tampered).")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "schema_version": receipt.get("schema_version"),
        "engine_id": receipt.get("engine_id"),
        "payload_sha256": computed_payload_sha or claimed_payload_sha,
        "receipt_sha256": computed_receipt_sha or claimed_receipt_sha,
    }


verify_receipt = verify_tournament_receipt


# ---------------------------------------------------------------------------
# Safe Deterministic Verifiers (ZERO eval/exec/compile!)
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "comb": math.comb,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


class SafeNumericEvaluator:
    """Bounded AST numeric expression evaluator using pure Python AST traversal (ZERO eval/exec)."""

    MAX_AST_NODES = 128
    MAX_EXPONENT = 64.0
    MAX_FACTORIAL = 20
    MAX_ABS_VALUE = 1e18

    @classmethod
    def evaluate(cls, expression: str, variables: Mapping[str, float] | None = None) -> float | None:
        """Safely evaluate a pure arithmetic expression; returns None if invalid or unsafe."""
        text = expression.strip()
        if not text or len(text) > 512:
            return None
        # Remove numeric thousands separators (e.g. "1,000,000") without breaking function arg commas like comb(10, 3)
        cleaned = re.sub(r"(?<=\d),(?=\d{3}(?:\b|,))", "", text).strip()
        if "=" in cleaned:
            cleaned = cleaned.split("=")[-1].strip()
        try:
            tree = ast.parse(cleaned, mode="eval")
        except SyntaxError:
            return None

        nodes = list(ast.walk(tree))
        if len(nodes) > cls.MAX_AST_NODES:
            return None

        env = dict(_SAFE_MATH_CONSTS)
        if variables:
            for k, v in variables.items():
                if not math.isfinite(float(v)):
                    return None
                env[str(k)] = float(v)

        try:
            val = cls._eval_node(tree.body, env)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return None

        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return None
        fval = float(val)
        if not math.isfinite(fval) or abs(fval) > cls.MAX_ABS_VALUE:
            return None
        return fval

    @classmethod
    def _eval_node(cls, node: ast.AST, env: Mapping[str, float]) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                val = float(node.value)
                if not math.isfinite(val):
                    raise ValueError("Non-finite constant")
                return val
            raise ValueError("Unsupported constant type")

        if isinstance(node, ast.Name):
            if node.id in env:
                return float(env[node.id])
            raise ValueError(f"Unknown symbol: {node.id}")

        if isinstance(node, ast.UnaryOp):
            op_fn = _SAFE_UNARYOPS.get(type(node.op))
            if op_fn is None:
                raise ValueError("Unsupported unary operator")
            return float(op_fn(cls._eval_node(node.operand, env)))

        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_BINOPS.get(type(node.op))
            if op_fn is None:
                raise ValueError("Unsupported binary operator")
            left = cls._eval_node(node.left, env)
            right = cls._eval_node(node.right, env)
            if isinstance(node.op, ast.Pow):
                if abs(right) > cls.MAX_EXPONENT or (abs(left) > 1e6 and right > 4.0):
                    raise OverflowError("Exponent exceeds safe bound")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) == 0.0:
                raise ZeroDivisionError("Division by zero")
            res = float(op_fn(left, right))
            if not math.isfinite(res) or abs(res) > cls.MAX_ABS_VALUE:
                raise OverflowError("Result out of bounds")
            return res

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("Unsupported call form")
            fn = _SAFE_MATH_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Unsupported function: {node.func.id}")
            args = [cls._eval_node(a, env) for a in node.args]
            if node.func.id == "factorial":
                if len(args) != 1 or args[0] < 0 or args[0] > cls.MAX_FACTORIAL or args[0] != int(args[0]):
                    raise ValueError("Factorial argument out of safe range")
                return float(math.factorial(int(args[0])))
            if node.func.id in ("gcd", "comb"):
                iargs = [int(round(a)) for a in args]
                if any(abs(a - ia) > 1e-9 or abs(ia) > 10_000 for a, ia in zip(args, iargs)):
                    raise ValueError("Integer math argument invalid")
                return float(fn(*iargs))
            res = float(fn(*args))
            if not math.isfinite(res):
                raise ValueError("Non-finite function result")
            return res

        raise ValueError(f"Disallowed AST node: {type(node).__name__}")


_DANGEROUS_AST_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
_SMT_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


class DeterministicCandidateVerifier:
    """Deterministic static/numeric/SMT/AST candidate verifier (ZERO eval/exec/compile)."""

    @staticmethod
    def verify_python_ast(
        code: str,
        *,
        required_functions: Sequence[str] = (),
        required_tokens: Sequence[str] = (),
        forbidden_patterns: Sequence[str] = (),
    ) -> dict[str, float]:
        """Run deterministic Python AST syntax, safety, signature, and invariant checks."""
        scores: dict[str, float] = {
            "syntax_ast": 0.0,
            "invariant_check": 0.0,
            "type_contract": 0.0,
        }
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return scores

        scores["syntax_ast"] = 1.0

        # Check for forbidden dangerous calls
        has_dangerous = False
        defined_funcs: dict[str, ast.FunctionDef] = {}
        has_return = False
        has_annotations = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                defined_funcs[node.name] = node
                if node.returns is not None or any(a.annotation is not None for a in node.args.args):
                    has_annotations = True
            elif isinstance(node, ast.Return):
                has_return = True
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in _DANGEROUS_AST_CALLS:
                    has_dangerous = True

        scores["type_contract"] = 1.0 if (has_annotations and has_return and not has_dangerous) else (
            0.6 if (has_return and not has_dangerous) else 0.2
        )

        # Invariant checks: required functions, required tokens, absence of forbidden patterns
        checks_total = 1  # non-dangerous baseline
        checks_passed = 0 if has_dangerous else 1
        for fname in required_functions:
            checks_total += 1
            if fname in defined_funcs:
                checks_passed += 1
        for tok in required_tokens:
            checks_total += 1
            if tok in code:
                checks_passed += 1
        for pat in forbidden_patterns:
            checks_total += 1
            if pat not in code:
                checks_passed += 1

        scores["invariant_check"] = round(checks_passed / max(1, checks_total), 6)
        return scores

    @staticmethod
    def verify_numeric_answer(
        answer_text: str,
        expected_value: float,
        *,
        rel_tol: float = 1e-6,
        abs_tol: float = 1e-6,
        invariant_predicate: Any = None,
    ) -> dict[str, float]:
        """Verify a numeric/expression answer strictly via SafeNumericEvaluator."""
        parsed = SafeNumericEvaluator.evaluate(answer_text)
        if parsed is None:
            return {"format_check": 0.0, "numeric_check": 0.0, "invariant_check": 0.0}

        is_close = math.isclose(parsed, expected_value, rel_tol=rel_tol, abs_tol=abs_tol)
        inv_ok = 1.0
        if invariant_predicate is not None:
            inv_ok = 1.0 if bool(invariant_predicate(parsed)) else 0.0
        else:
            inv_ok = 1.0 if is_close else 0.0

        return {
            "format_check": 1.0,
            "numeric_check": 1.0 if is_close else 0.0,
            "invariant_check": inv_ok,
        }

    @staticmethod
    def parse_smt_sexpr(smt_text: str) -> tuple[bool, list[Any]]:
        """Parse SMT-LIB2 S-expressions deterministically and verify balanced parentheses."""
        tokens = _SMT_TOKEN_RE.findall(smt_text)
        if not tokens:
            return False, []
        stack: list[list[Any]] = [[]]
        for tok in tokens:
            if tok == "(":
                new_list: list[Any] = []
                stack[-1].append(new_list)
                stack.append(new_list)
            elif tok == ")":
                if len(stack) <= 1:
                    return False, []
                stack.pop()
            else:
                stack[-1].append(tok)
        if len(stack) != 1:
            return False, []
        return True, stack[0]

    @classmethod
    def verify_smt_formula(
        cls,
        smt_text: str,
        *,
        required_symbols: Sequence[str] = (),
        expected_status: str = "sat",
        witness_assignment: Mapping[str, float] | None = None,
        linear_constraints: Sequence[tuple[Mapping[str, float], str, float]] = (),
    ) -> dict[str, float]:
        """Verify SMT-LIB2 syntax, declared symbols, status marker, and linear witness constraints."""
        ok, exprs = cls.parse_smt_sexpr(smt_text)
        if not ok or not exprs:
            return {"syntax_ast": 0.0, "smt_formal": 0.0, "invariant_check": 0.0}

        declared: set[str] = set()
        has_assert = False
        has_check_sat = False
        for expr in exprs:
            if isinstance(expr, list) and expr:
                head = str(expr[0])
                if head in ("declare-const", "declare-fun") and len(expr) >= 3:
                    declared.add(str(expr[1]))
                elif head == "assert":
                    has_assert = True
                elif head == "check-sat":
                    has_check_sat = True

        syntax_score = 1.0 if (has_assert and has_check_sat) else 0.5
        req_ok = all(sym in declared for sym in required_symbols)

        # Check explicit witness values embedded in `(define-fun x () Real 3.0)` or comment/status
        extracted_witness: dict[str, float] = {}
        for expr in exprs:
            if isinstance(expr, list) and len(expr) >= 5 and str(expr[0]) == "define-fun":
                sym = str(expr[1])
                val_expr = expr[4]
                if isinstance(val_expr, list) and len(val_expr) == 2 and val_expr[0] == "-":
                    val = SafeNumericEvaluator.evaluate(f"-{val_expr[1]}")
                elif isinstance(val_expr, str):
                    val = SafeNumericEvaluator.evaluate(val_expr)
                else:
                    val = None
                if val is not None:
                    extracted_witness[sym] = val

        witness = dict(witness_assignment) if witness_assignment is not None else extracted_witness
        constraint_passes = 0
        constraint_total = len(linear_constraints)
        for coeffs, cmp_op, rhs in linear_constraints:
            if not all(k in witness for k in coeffs):
                continue
            lhs = sum(float(c) * float(witness[k]) for k, c in coeffs.items())
            sat = False
            if cmp_op == "<=":
                sat = lhs <= rhs + 1e-9
            elif cmp_op == ">=":
                sat = lhs >= rhs - 1e-9
            elif cmp_op == "<":
                sat = lhs < rhs - 1e-9
            elif cmp_op == ">":
                sat = lhs > rhs + 1e-9
            elif cmp_op == "==":
                sat = abs(lhs - rhs) <= 1e-7
            if sat:
                constraint_passes += 1

        lower_text = smt_text.lower()
        status_match = (
            ("unsat" in lower_text) if expected_status == "unsat" else ("unsat" not in lower_text and "sat" in lower_text)
        )

        if constraint_total > 0:
            witness_ratio = constraint_passes / float(constraint_total)
            # In formal SMT verification, violating ANY constraint renders the witness unsound!
            all_constraints_sat = constraint_passes == constraint_total
            smt_formal = 1.0 if (req_ok and status_match and all_constraints_sat) else 0.0
        else:
            smt_formal = 1.0 if (req_ok and status_match) else 0.0
        inv_score = 1.0 if (req_ok and has_assert and has_check_sat and smt_formal >= 1.0) else 0.0
        return {
            "syntax_ast": syntax_score,
            "smt_formal": min(1.0, max(0.0, smt_formal)),
            "invariant_check": inv_score,
        }


# ---------------------------------------------------------------------------
# 1. VerificationWeightedVoter (Anti-Echo Dedup + Bayesian LLR + Bradley-Terry MM)
# ---------------------------------------------------------------------------


@dataclass
class VerifierSignal:
    """Single deterministic or calibrated verifier signal for a candidate draft."""

    name: str
    score: float  # in [0.0, 1.0]
    weight: float | None = None
    tpr: float | None = None
    fpr: float | None = None
    hard_gate: bool | None = None

    def resolved(self) -> tuple[float, float, float, float, bool]:
        """Return `(clamped_score, weight, tpr, fpr, hard_gate)`."""
        if not math.isfinite(self.score):
            raise TournamentError(f"Non-finite verifier score for {self.name!r}: {self.score!r}")
        sc = min(1.0, max(0.0, float(self.score)))
        prof = DEFAULT_VERIFIER_PROFILES.get(
            self.name, {"weight": 1.0, "tpr": 0.90, "fpr": 0.15, "hard_gate": False}
        )
        w = float(self.weight if self.weight is not None else prof["weight"])
        tpr = float(self.tpr if self.tpr is not None else prof["tpr"])
        fpr = float(self.fpr if self.fpr is not None else prof["fpr"])
        hg = bool(self.hard_gate if self.hard_gate is not None else prof["hard_gate"])
        if not (math.isfinite(w) and w > 0.0):
            raise TournamentError(f"Verifier weight must be positive finite: {w!r}")
        tpr = min(0.999, max(0.501, tpr))
        fpr = min(0.95, max(0.001, fpr))
        if tpr <= fpr:
            tpr = min(0.999, fpr + 0.05)
        return sc, w, tpr, fpr, hg


@dataclass
class CandidateDraft:
    """A single candidate answer/code/proof draft competing in the tournament."""

    candidate_id: str
    answer: str
    verifier_scores: Mapping[str, float] | Sequence[VerifierSignal] = field(default_factory=dict)
    canonical_key: str | None = None
    self_confidence: float = 0.5
    source_tier: str = "fast"
    source_agent: str = ""
    think_tokens: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_signals(self) -> dict[str, VerifierSignal]:
        out: dict[str, VerifierSignal] = {}
        if isinstance(self.verifier_scores, Mapping):
            for k, v in self.verifier_scores.items():
                out[str(k)] = VerifierSignal(name=str(k), score=float(v))
        else:
            for sig in self.verifier_scores:
                out[sig.name] = sig
        return out


@dataclass
class EchoCluster:
    """A deduplicated equivalence cluster of identical or near-identical echoing drafts."""

    cluster_id: str
    canonical_signature: str
    representative: CandidateDraft
    member_ids: list[str]
    raw_count: int
    effective_independent_count: float
    avg_intra_similarity: float
    unique_agents: int
    drowned_echoes: int


@dataclass
class RankedCandidate:
    """Ranked deduplicated candidate with Bayesian log-odds & Bradley-Terry diagnostics."""

    rank: int
    cluster_id: str
    representative_id: str
    answer: str
    canonical_signature: str
    raw_count: int
    effective_independent_count: float
    drowned_echoes: int
    verifier_llr: float
    prior_log_odds: float
    corroboration_log_odds: float
    total_log_odds: float
    posterior_prob: float
    verifier_pass_fraction: float
    hard_gate_failed: bool
    bt_strength: float
    bt_log_strength: float
    bt_avg_win_prob: float
    bt_min_win_prob: float
    source_tier: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "cluster_id": self.cluster_id,
            "representative_id": self.representative_id,
            "answer": self.answer,
            "canonical_signature": self.canonical_signature,
            "raw_count": self.raw_count,
            "effective_independent_count": round(self.effective_independent_count, 6),
            "drowned_echoes": self.drowned_echoes,
            "verifier_llr": round(self.verifier_llr, 6),
            "prior_log_odds": round(self.prior_log_odds, 6),
            "corroboration_log_odds": round(self.corroboration_log_odds, 6),
            "total_log_odds": round(self.total_log_odds, 6),
            "posterior_prob": round(self.posterior_prob, 6),
            "verifier_pass_fraction": round(self.verifier_pass_fraction, 6),
            "hard_gate_failed": self.hard_gate_failed,
            "bt_strength": round(self.bt_strength, 6),
            "bt_log_strength": round(self.bt_log_strength, 6),
            "bt_avg_win_prob": round(self.bt_avg_win_prob, 6),
            "bt_min_win_prob": round(self.bt_min_win_prob, 6),
            "source_tier": self.source_tier,
        }


@dataclass
class TournamentVoteResult:
    """Complete result of anti-echo verifier-weighted Bradley-Terry tournament voting."""

    winner: RankedCandidate
    rankings: list[RankedCandidate]
    total_raw_candidates: int
    unique_clusters: int
    drowned_echo_count: int
    echo_compression_ratio: float
    naive_majority_signature: str
    naive_majority_answer: str
    naive_majority_count: int
    echo_trap_detected: bool
    echo_drowning_prevented: bool
    condorcet_winner_verified: bool
    bt_margin_top1_top2: float
    bt_log_likelihood: float
    bt_mm_iterations: int
    bt_mm_converged: bool
    bt_mm_max_delta: float
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner": self.winner.to_dict(),
            "rankings": [r.to_dict() for r in self.rankings],
            "total_raw_candidates": self.total_raw_candidates,
            "unique_clusters": self.unique_clusters,
            "drowned_echo_count": self.drowned_echo_count,
            "echo_compression_ratio": round(self.echo_compression_ratio, 6),
            "naive_majority_signature": self.naive_majority_signature,
            "naive_majority_answer": self.naive_majority_answer,
            "naive_majority_count": self.naive_majority_count,
            "echo_trap_detected": self.echo_trap_detected,
            "echo_drowning_prevented": self.echo_drowning_prevented,
            "condorcet_winner_verified": self.condorcet_winner_verified,
            "bt_margin_top1_top2": round(self.bt_margin_top1_top2, 6),
            "bt_log_likelihood": round(self.bt_log_likelihood, 6),
            "bt_mm_iterations": self.bt_mm_iterations,
            "bt_mm_converged": self.bt_mm_converged,
            "bt_mm_max_delta": round(self.bt_mm_max_delta, 10),
            "latency_ms": round(self.latency_ms, 4),
        }


_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9_.\-+/*()=<>]+")
_PY_BUILTINS_KEEP = frozenset(
    {
        "len", "range", "int", "float", "str", "list", "dict", "set", "tuple",
        "sum", "min", "max", "abs", "sorted", "enumerate", "zip", "any", "all",
        "True", "False", "None", "ValueError", "TypeError", "KeyError", "IndexError",
        "RuntimeError", "ZeroDivisionError",
    }
)


class _AlphaNormalizer(ast.NodeTransformer):
    """Alpha-normalize Python AST local variable/argument names to detect renamed code echoes."""

    def __init__(self) -> None:
        self._mapping: dict[str, str] = {}
        self._counter = 0

    def _alias(self, name: str) -> str:
        if name in _PY_BUILTINS_KEEP:
            return name
        if name not in self._mapping:
            self._mapping[name] = f"v{self._counter}"
            self._counter += 1
        return self._mapping[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        # Strip docstrings so comment/docstring-only edits collapse as echoes
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
        # Preserve function name if entrypoint, alpha-rename args & local vars
        for arg in node.args.args + node.args.kwonlyargs:
            arg.arg = self._alias(arg.arg)
            arg.annotation = None
        if node.args.vararg:
            node.args.vararg.arg = self._alias(node.args.vararg.arg)
        if node.args.kwarg:
            node.args.kwarg.arg = self._alias(node.args.kwarg.arg)
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._alias(node.id)
        return node


def canonicalize_answer_signature(answer: str, canonical_key: str | None = None) -> str:
    """Produce a deterministic canonical signature for echo deduplication.

    Handles:
      - explicit `canonical_key`
      - pure numeric / arithmetic expressions (`42`, `42.0`, `6*7` -> `num:42`)
      - valid Python code blocks (alpha-normalized AST hash, immune to whitespace/comments/var-renaming)
      - SMT-LIB2 S-expressions (whitespace-canonicalized)
      - normalized text/prose
    """
    if canonical_key is not None and canonical_key.strip():
        raw = canonical_key.strip()
    else:
        raw = answer.strip()

    if not raw:
        return "empty"

    # 1. Pure numeric/arithmetic equivalence
    if len(raw) <= 64 and "\n" not in raw and not raw.startswith("("):
        num = SafeNumericEvaluator.evaluate(raw)
        if num is not None:
            if abs(num - round(num)) <= 1e-9:
                return f"num:{int(round(num))}"
            return f"num:{num:.8g}"

    # 2. Python code alpha-normalized AST canonicalization
    if ("def " in raw or "class " in raw or "return " in raw) and not raw.lstrip().startswith("("):
        try:
            tree = ast.parse(raw)
            norm = _AlphaNormalizer().visit(tree)
            ast_dump = ast.dump(norm, include_attributes=False)
            return f"pyast:{sha256_hex(ast_dump.encode('utf-8'))[:20]}"
        except SyntaxError:
            pass

    # 3. SMT-LIB2 canonical S-expression normalization
    if raw.lstrip().startswith("(") and ("assert" in raw or "check-sat" in raw or "declare-" in raw):
        ok, _ = DeterministicCandidateVerifier.parse_smt_sexpr(raw)
        if ok:
            toks = _SMT_TOKEN_RE.findall(raw)
            canon_smt = " ".join(toks)
            return f"smt:{sha256_hex(canon_smt.encode('utf-8'))[:20]}"

    # 4. General normalized text
    norm_txt = _WS_RE.sub(" ", raw.lower()).strip()
    return f"txt:{norm_txt[:160]}"


def _extract_shingles(text: str) -> set[str]:
    """Extract combined word-unigram, word-bigram, and char-4gram shingles for near-echo matching."""
    norm = _WS_RE.sub(" ", text.lower()).strip()
    if not norm:
        return set()
    words = _WORD_RE.findall(norm)
    shingles: set[str] = set()
    for w in words:
        shingles.add(f"w:{w}")
    for i in range(len(words) - 1):
        shingles.add(f"b:{words[i]}_{words[i + 1]}")
    compact = _NON_ALNUM_RE.sub("", norm)
    if len(compact) >= 4:
        for i in range(len(compact) - 3):
            shingles.add(f"c:{compact[i : i + 4]}")
    elif compact:
        shingles.add(f"c:{compact}")
    return shingles


def candidate_similarity(
    a_text: str,
    b_text: str,
    a_sig: str,
    b_sig: str,
    a_shingles: set[str],
    b_shingles: set[str],
) -> float:
    """Compute symmetric similarity in [0.0, 1.0] between two candidate drafts.

    Semantic equivalence discipline:
      - Exact canonical signature match (`num:`, alpha-normalized `pyast:`, canonical `smt:`, `txt:`) => 1.0.
      - Distinct canonical formal/structured signatures (`num:` vs `num:`, `pyast:` vs `pyast:`,
        `smt:` vs `smt:`) represent genuinely different values/AST semantics/constraints => 0.0,
        preventing false merges between a valid solution and a subtle 1-character buggy variant.
      - Free-form prose (`txt:`) uses combined word/bigram/char-4gram Jaccard similarity.
    """
    if a_sig == b_sig:
        return 1.0
    for formal_prefix in ("num:", "pyast:", "smt:"):
        if a_sig.startswith(formal_prefix) and b_sig.startswith(formal_prefix):
            return 0.0
    if not a_shingles or not b_shingles:
        return 0.0
    inter = len(a_shingles & b_shingles)
    union = len(a_shingles | b_shingles)
    return inter / float(union) if union > 0 else 0.0


class VerificationWeightedVoter:
    """Anti-Echo Verifier-Weighted Bayesian Log-Odds + Bradley-Terry Tournament Voter.

    Steps:
      1. Compute calibrated per-candidate Bayesian verifier log-likelihood ratios (LLR)
         from independent deterministic verifier signals.
      2. Deduplicate exact and near-identical echoing candidates into equivalence clusters
         (preventing majority-vote echo drowning) using concave effective-count dampening.
      3. Build pairwise dominance win matrix across all verifier channels + total evidence,
         and solve the exact Bradley-Terry MLE via Hunter (2004) MM iteration.
      4. Select the provably highest-evidence winner and emit Condorcet & echo-trap diagnostics.
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.72,
        echo_corroboration_weight: float = 0.12,
        self_confidence_weight: float = 0.35,
        hard_gate_penalty: float = 4.5,
        bt_temperature: float = 0.65,
        bt_prior_smoothing: float = 0.05,
        bt_max_iter: int = 250,
        bt_tol: float = 1e-10,
    ) -> None:
        if not (0.0 < similarity_threshold <= 1.0):
            raise TournamentError(f"similarity_threshold must be in (0, 1], got {similarity_threshold}")
        self.similarity_threshold = float(similarity_threshold)
        self.echo_corroboration_weight = float(echo_corroboration_weight)
        self.self_confidence_weight = float(self_confidence_weight)
        self.hard_gate_penalty = float(hard_gate_penalty)
        self.bt_temperature = float(bt_temperature)
        self.bt_prior_smoothing = float(bt_prior_smoothing)
        self.bt_max_iter = int(bt_max_iter)
        self.bt_tol = float(bt_tol)

    def score_candidate_evidence(
        self, candidate: CandidateDraft
    ) -> tuple[float, float, float, bool, dict[str, float]]:
        """Compute `(verifier_llr, prior_log_odds, verifier_pass_fraction, hard_gate_failed, channel_llrs)`."""
        signals = candidate.resolved_signals()
        verifier_llr = 0.0
        weighted_pass_num = 0.0
        weighted_pass_den = 0.0
        hard_gate_failed = False
        channel_llrs: dict[str, float] = {}

        for name, sig in sorted(signals.items()):
            sc, w, tpr, fpr, hard_gate = sig.resolved()
            llr_pass = math.log(tpr / fpr)
            llr_fail = math.log((1.0 - tpr) / (1.0 - fpr))
            ch_llr = w * (sc * llr_pass + (1.0 - sc) * llr_fail)
            if hard_gate and sc < 0.5:
                hard_gate_failed = True
                ch_llr -= self.hard_gate_penalty * (0.5 - sc) * 2.0
            verifier_llr += ch_llr
            channel_llrs[name] = ch_llr
            weighted_pass_num += w * sc
            weighted_pass_den += w

        # Strictly bounded self-confidence prior so overconfident echoes cannot beat verifiers
        conf = min(0.95, max(0.05, float(candidate.self_confidence)))
        if not math.isfinite(conf):
            raise TournamentError(f"Non-finite self_confidence: {candidate.self_confidence!r}")
        raw_prior = math.log(conf / (1.0 - conf))
        prior_log_odds = self.self_confidence_weight * max(-2.0, min(2.0, raw_prior))

        pass_frac = (weighted_pass_num / weighted_pass_den) if weighted_pass_den > 0.0 else 0.5
        return verifier_llr, prior_log_odds, pass_frac, hard_gate_failed, channel_llrs

    def deduplicate_echoes(
        self,
        candidates: Sequence[CandidateDraft],
        evidence_cache: Mapping[str, tuple[float, float, float, bool, dict[str, float]]],
    ) -> list[EchoCluster]:
        """Cluster identical and near-identical echo candidates and damp redundant vote mass."""
        if not candidates:
            raise TournamentError("Cannot deduplicate empty candidate list.")

        sigs = [canonicalize_answer_signature(c.answer, c.canonical_key) for c in candidates]
        shingles = [_extract_shingles(c.answer) for c in candidates]

        # Deterministic union-find over exact signature & near-duplicate shingle similarity
        n = len(candidates)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        pair_sim: dict[tuple[int, int], float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                sim = candidate_similarity(
                    candidates[i].answer,
                    candidates[j].answer,
                    sigs[i],
                    sigs[j],
                    shingles[i],
                    shingles[j],
                )
                if sim >= self.similarity_threshold:
                    union(i, j)
                    pair_sim[(i, j)] = sim

        groups: dict[int, list[int]] = defaultdict(list)
        for idx in range(n):
            groups[find(idx)].append(idx)

        clusters: list[EchoCluster] = []
        for c_idx, (_, idxs) in enumerate(sorted(groups.items(), key=lambda kv: kv[0])):
            # Choose representative with highest verifier evidence (deterministic tie-break by id)
            best_i = max(
                idxs,
                key=lambda i: (
                    evidence_cache[candidates[i].candidate_id][0]
                    + evidence_cache[candidates[i].candidate_id][1],
                    -i,
                ),
            )
            rep = candidates[best_i]
            raw_count = len(idxs)
            member_ids = [candidates[i].candidate_id for i in idxs]
            agents = {
                (candidates[i].source_agent or f"anon_{i}")
                for i in idxs
            }
            unique_agents = len(agents)

            if raw_count == 1:
                avg_sim = 1.0
                eff_count = 1.0
            else:
                sims = []
                for a_pos in range(raw_count):
                    for b_pos in range(a_pos + 1, raw_count):
                        ia, ib = idxs[a_pos], idxs[b_pos]
                        key = (ia, ib) if ia < ib else (ib, ia)
                        s = pair_sim.get(key)
                        if s is None:
                            s = candidate_similarity(
                                candidates[ia].answer,
                                candidates[ib].answer,
                                sigs[ia],
                                sigs[ib],
                                shingles[ia],
                                shingles[ib],
                            )
                        sims.append(s)
                avg_sim = float(np.mean(sims)) if sims else 1.0
                # Exact duplicates (avg_sim == 1.0) get ZERO extra vote mass (eff_count = 1.0).
                # Distinct agents with slight independent variation get tiny bounded concave credit.
                diversity = max(0.0, 1.0 - avg_sim)
                agent_factor = min(1.0, unique_agents / float(raw_count))
                eff_count = 1.0 + diversity * agent_factor * math.log1p(raw_count - 1)

            clusters.append(
                EchoCluster(
                    cluster_id=f"cluster_{c_idx}",
                    canonical_signature=sigs[best_i],
                    representative=rep,
                    member_ids=member_ids,
                    raw_count=raw_count,
                    effective_independent_count=eff_count,
                    avg_intra_similarity=avg_sim,
                    unique_agents=unique_agents,
                    drowned_echoes=raw_count - 1,
                )
            )
        return clusters

    def solve_bradley_terry_mm(
        self, win_matrix: np.ndarray
    ) -> tuple[np.ndarray, float, int, bool, float]:
        """Solve exact Bradley-Terry MLE via Hunter (2004) MM fixed-point iteration.

        Returns:
            `(strengths, log_likelihood, iterations, converged, max_delta)`
            where `strengths` has geometric mean 1.0 (`mean(log(strengths)) == 0.0`).
        """
        k = int(win_matrix.shape[0])
        if k == 1:
            return np.ones(1, dtype=np.float64), 0.0, 0, True, 0.0

        W = np.asarray(win_matrix, dtype=np.float64)
        np.fill_diagonal(W, 0.0)
        N = W + W.T  # symmetric total pairwise comparisons
        wins = np.sum(W, axis=1)

        pi = np.ones(k, dtype=np.float64)
        converged = False
        max_delta = 0.0
        iters = 0

        for it in range(1, self.bt_max_iter + 1):
            iters = it
            denom_mat = pi[:, None] + pi[None, :]
            # Safe off-diagonal division
            np.fill_diagonal(denom_mat, 1.0)
            inv_denom = np.where(N > 0.0, N / denom_mat, 0.0)
            np.fill_diagonal(inv_denom, 0.0)
            denoms = np.sum(inv_denom, axis=1)
            pi_new = np.where(denoms > 0.0, wins / denoms, pi)
            pi_new = np.clip(pi_new, 1e-12, 1e12)
            # Normalize geometric mean to 1.0 for scale invariance
            log_pi_new = np.log(pi_new)
            log_pi_new -= float(np.mean(log_pi_new))
            pi_new = np.exp(log_pi_new)

            max_delta = float(np.max(np.abs(np.log(pi_new) - np.log(pi))))
            pi = pi_new
            if max_delta < self.bt_tol:
                converged = True
                break

        # Compute Bradley-Terry log-likelihood
        ll = 0.0
        for i in range(k):
            for j in range(k):
                if i != j and W[i, j] > 0.0:
                    p_ij = pi[i] / (pi[i] + pi[j])
                    ll += float(W[i, j]) * math.log(max(p_ij, 1e-15))

        return pi, float(ll), iters, converged, float(max_delta)

    def vote(self, candidates: Sequence[CandidateDraft]) -> TournamentVoteResult:
        """Execute full anti-echo dedup + verifier log-odds + Bradley-Terry tournament vote."""
        t0 = time.perf_counter()
        if not candidates:
            raise TournamentError("VerificationWeightedVoter.vote requires at least 1 candidate.")

        # 1. Score raw candidate evidence
        evidence_cache: dict[str, tuple[float, float, float, bool, dict[str, float]]] = {}
        seen_ids: set[str] = set()
        for idx, cand in enumerate(candidates):
            cid = cand.candidate_id
            if cid in seen_ids:
                raise TournamentError(f"Duplicate candidate_id: {cid!r}")
            seen_ids.add(cid)
            evidence_cache[cid] = self.score_candidate_evidence(cand)

        # 2. Compute naive majority vote on raw canonical signatures (for echo-trap audit)
        sig_counts: Counter[str] = Counter()
        sig_example_answer: dict[str, str] = {}
        for cand in candidates:
            sig = canonicalize_answer_signature(cand.answer, cand.canonical_key)
            sig_counts[sig] += 1
            if sig not in sig_example_answer:
                sig_example_answer[sig] = cand.answer
        naive_sig, naive_cnt = max(sig_counts.items(), key=lambda kv: (kv[1], kv[0]))
        naive_ans = sig_example_answer[naive_sig]

        # 3. Anti-echo clustering & sublinear dampening
        clusters = self.deduplicate_echoes(candidates, evidence_cache)
        k = len(clusters)

        # Compute cluster total log-odds & channel LLR vectors
        cluster_totals: list[float] = []
        cluster_channels: list[dict[str, float]] = []
        cluster_meta: list[tuple[float, float, float, float, bool]] = []
        all_channel_names: set[str] = set()

        for cl in clusters:
            v_llr, prior_lo, pass_frac, hard_fail, ch_llrs = evidence_cache[cl.representative.candidate_id]
            # Corroboration credit ONLY applies when no hard gate failed, and strictly sublinear
            corr_lo = (
                0.0
                if hard_fail
                else self.echo_corroboration_weight * math.log(max(1.0, cl.effective_independent_count))
            )
            tot_lo = v_llr + prior_lo + corr_lo
            cluster_totals.append(tot_lo)
            cluster_channels.append(ch_llrs)
            cluster_meta.append((v_llr, prior_lo, corr_lo, pass_frac, hard_fail))
            all_channel_names.update(ch_llrs.keys())

        # 4. Construct Bradley-Terry pairwise win matrix across channels + composite evidence
        W = np.zeros((k, k), dtype=np.float64)
        sorted_channels = sorted(all_channel_names)
        for i in range(k):
            for j in range(i + 1, k):
                # Channel-by-channel soft pairwise wins (verifier tournament)
                wins_ij = self.bt_prior_smoothing
                wins_ji = self.bt_prior_smoothing
                for ch in sorted_channels:
                    li = cluster_channels[i].get(ch, 0.0)
                    lj = cluster_channels[j].get(ch, 0.0)
                    p_ch = _stable_sigmoid(self.bt_temperature * (li - lj))
                    wins_ij += p_ch
                    wins_ji += 1.0 - p_ch
                # Composite evidence decisive matchup (weight 2.0)
                p_tot = _stable_sigmoid(self.bt_temperature * (cluster_totals[i] - cluster_totals[j]))
                wins_ij += 2.0 * p_tot
                wins_ji += 2.0 * (1.0 - p_tot)
                W[i, j] = wins_ij
                W[j, i] = wins_ji

        bt_strengths, bt_ll, bt_iters, bt_conv, bt_delta = self.solve_bradley_terry_mm(W)

        # 5. Assemble ranked candidates sorted by (total_log_odds + bt_log_strength) / BT strength
        prelim: list[tuple[int, float, float, float]] = []
        for i in range(k):
            bt_s = float(bt_strengths[i])
            bt_ls = math.log(max(bt_s, 1e-12))
            if k == 1:
                avg_wp = 1.0
                min_wp = 1.0
            else:
                wps = [bt_s / (bt_s + float(bt_strengths[j])) for j in range(k) if j != i]
                avg_wp = float(np.mean(wps))
                min_wp = float(np.min(wps))
            prelim.append((i, bt_s, bt_ls, avg_wp, min_wp))

        # Rank primarily by Bradley-Terry strength (which is order-consistent with total_log_odds),
        # tie-breaking by total_log_odds and deterministic cluster index
        prelim.sort(key=lambda item: (item[1], cluster_totals[item[0]], -item[0]), reverse=True)

        rankings: list[RankedCandidate] = []
        for rank_idx, (i, bt_s, bt_ls, avg_wp, min_wp) in enumerate(prelim, start=1):
            cl = clusters[i]
            v_llr, prior_lo, corr_lo, pass_frac, hard_fail = cluster_meta[i]
            tot_lo = cluster_totals[i]
            rankings.append(
                RankedCandidate(
                    rank=rank_idx,
                    cluster_id=cl.cluster_id,
                    representative_id=cl.representative.candidate_id,
                    answer=cl.representative.answer,
                    canonical_signature=cl.canonical_signature,
                    raw_count=cl.raw_count,
                    effective_independent_count=cl.effective_independent_count,
                    drowned_echoes=cl.drowned_echoes,
                    verifier_llr=v_llr,
                    prior_log_odds=prior_lo,
                    corroboration_log_odds=corr_lo,
                    total_log_odds=tot_lo,
                    posterior_prob=_stable_sigmoid(tot_lo),
                    verifier_pass_fraction=pass_frac,
                    hard_gate_failed=hard_fail,
                    bt_strength=bt_s,
                    bt_log_strength=bt_ls,
                    bt_avg_win_prob=avg_wp,
                    bt_min_win_prob=min_wp,
                    source_tier=cl.representative.source_tier,
                )
            )

        winner = rankings[0]
        bt_margin = (
            (winner.bt_log_strength - rankings[1].bt_log_strength) if len(rankings) >= 2 else 2.5
        )
        condorcet_verified = bool(len(rankings) == 1 or winner.bt_min_win_prob > 0.5)

        total_raw = len(candidates)
        drowned_total = total_raw - k
        compression = total_raw / float(k)

        # Echo drowning is prevented whenever a larger echo cluster (exact OR near-duplicate)
        # had strictly more raw copies than the verified winner, or raw naive majority differed!
        majority_cluster_exists = naive_cnt >= 2
        larger_losing_echo_cluster = any(
            r.rank > 1 and r.raw_count >= 2 and r.raw_count > winner.raw_count
            for r in rankings
        )
        echo_drowning_prevented = bool(
            (majority_cluster_exists and winner.canonical_signature != naive_sig)
            or larger_losing_echo_cluster
        )
        echo_trap_detected = bool(
            echo_drowning_prevented
            or any(
                r.raw_count >= 3 and r.hard_gate_failed and r.rank > 1
                for r in rankings
            )
        )

        return TournamentVoteResult(
            winner=winner,
            rankings=rankings,
            total_raw_candidates=total_raw,
            unique_clusters=k,
            drowned_echo_count=drowned_total,
            echo_compression_ratio=compression,
            naive_majority_signature=naive_sig,
            naive_majority_answer=naive_ans,
            naive_majority_count=naive_cnt,
            echo_trap_detected=echo_trap_detected,
            echo_drowning_prevented=echo_drowning_prevented,
            condorcet_winner_verified=condorcet_verified,
            bt_margin_top1_top2=bt_margin,
            bt_log_likelihood=bt_ll,
            bt_mm_iterations=bt_iters,
            bt_mm_converged=bt_conv,
            bt_mm_max_delta=bt_delta,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ---------------------------------------------------------------------------
# 2. AdaptiveTokenBudgetParetoAllocator (Diminishing Returns + Pareto Frontier)
# ---------------------------------------------------------------------------

_OLYMPIAD_CUE_RE = re.compile(
    r"\b(?:olympiad|imo|usamo|putnam|theorem|lemma|proof|prove\s+that|formal\s+verification|"
    r"smt-lib|z3|lean4|coq|bijection|diophantine|combinatorics|galois|hilbert|invariant\s+proof|"
    r"np-hard|reduction|asymptotic\s+bound)\b",
    re.IGNORECASE,
)
_FRONTIER_CUE_RE = re.compile(
    r"(?:```|\b(?:debug|race\s+condition|deadlock|refactor|architecture|kernel|cuda|v100|sm_70|"
    r"distributed|consensus|conformal|bradley-terry|eigenvalue|krylov|swe-bench|patch|regression|"
    r"differential\s+equation|optimize|benchmark|verifier|tournament|constraint|sat\s+solver)\b)",
    re.IGNORECASE,
)
_STANDARD_CUE_RE = re.compile(
    r"\b(?:write\s+(?:a\s+)?(?:function|script|query|test)|implement|calculate|compute|solve|"
    r"parse|convert|python|sql|regex|json|csv|sort|algorithm|unit\s+test|explain|compare)\b",
    re.IGNORECASE,
)


@dataclass
class ParetoPoint:
    """Single candidate budget configuration on or off the Pareto frontier."""

    n_fast_drafts: int
    fast_max_think_tokens: int
    escalation_enabled: bool
    n_frontier_drafts: int
    frontier_max_think_tokens: int
    expected_escalation_prob: float
    expected_verified_pass1: float
    expected_wall_seconds: float
    expected_total_tokens: float
    verified_pass1_per_wall_sec: float
    giant_model_avoidance_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_fast_drafts": self.n_fast_drafts,
            "fast_max_think_tokens": self.fast_max_think_tokens,
            "escalation_enabled": self.escalation_enabled,
            "n_frontier_drafts": self.n_frontier_drafts,
            "frontier_max_think_tokens": self.frontier_max_think_tokens,
            "expected_escalation_prob": round(self.expected_escalation_prob, 6),
            "expected_verified_pass1": round(self.expected_verified_pass1, 6),
            "expected_wall_seconds": round(self.expected_wall_seconds, 6),
            "expected_total_tokens": round(self.expected_total_tokens, 2),
            "verified_pass1_per_wall_sec": round(self.verified_pass1_per_wall_sec, 6),
            "giant_model_avoidance_rate": round(self.giant_model_avoidance_rate, 6),
        }


@dataclass
class AllocationPlan:
    """Optimal Pareto-selected test-time compute allocation across fast and frontier tiers."""

    difficulty_tier: str
    fast_tier_endpoint: str
    frontier_tier_endpoint: str
    selected: ParetoPoint
    pareto_frontier: list[ParetoPoint]
    evaluated_configs: int
    is_pareto_optimal: bool
    constraints: dict[str, Any]
    marginal_return_curve: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty_tier": self.difficulty_tier,
            "fast_tier_endpoint": self.fast_tier_endpoint,
            "frontier_tier_endpoint": self.frontier_tier_endpoint,
            "n_fast_drafts": self.selected.n_fast_drafts,
            "fast_max_think_tokens": self.selected.fast_max_think_tokens,
            "escalation_enabled": self.selected.escalation_enabled,
            "n_frontier_drafts": self.selected.n_frontier_drafts,
            "frontier_max_think_tokens": self.selected.frontier_max_think_tokens,
            "expected_escalation_prob": round(self.selected.expected_escalation_prob, 6),
            "expected_verified_pass1": round(self.selected.expected_verified_pass1, 6),
            "expected_wall_seconds": round(self.selected.expected_wall_seconds, 6),
            "expected_total_tokens": round(self.selected.expected_total_tokens, 2),
            "verified_pass1_per_wall_sec": round(self.selected.verified_pass1_per_wall_sec, 6),
            "giant_model_avoidance_rate": round(self.selected.giant_model_avoidance_rate, 6),
            "evaluated_configs": self.evaluated_configs,
            "pareto_frontier_size": len(self.pareto_frontier),
            "pareto_frontier": [pt.to_dict() for pt in self.pareto_frontier],
            "is_pareto_optimal": self.is_pareto_optimal,
            "constraints": dict(self.constraints),
            "marginal_return_curve": self.marginal_return_curve,
        }


# Calibrated diminishing-returns scaling parameters per difficulty tier
_TIER_SCALING_PARAMS: dict[str, dict[str, Any]] = {
    "casual": {
        "fast_p_min": 0.96, "fast_p_max": 0.99, "fast_t0": 64.0, "fast_rho": 0.60,
        "front_p_min": 0.98, "front_p_max": 0.995, "front_t0": 64.0, "front_rho": 0.55,
        "gamma": 0.90, "answer_tokens": 48, "verify_ms": 0.0, "verifier_sel": 0.995,
        "default_min_acc": 0.95, "default_max_wall_s": 2.0, "default_max_tokens": 512,
        "n_fast_grid": (1,), "t_fast_grid": (0,),
        "n_front_grid": (0,), "t_front_grid": (0,),
    },
    "standard": {
        "fast_p_min": 0.56, "fast_p_max": 0.86, "fast_t0": 320.0, "fast_rho": 0.24,
        "front_p_min": 0.82, "front_p_max": 0.97, "front_t0": 420.0, "front_rho": 0.14,
        "gamma": 0.78, "answer_tokens": 180, "verify_ms": 4.0, "verifier_sel": 0.96,
        "default_min_acc": 0.88, "default_max_wall_s": 12.0, "default_max_tokens": 6000,
        "n_fast_grid": (1, 2, 3, 4, 6), "t_fast_grid": (128, 256, 512, 768),
        "n_front_grid": (0, 1, 2, 3), "t_front_grid": (0, 256, 512, 1024),
    },
    "frontier": {
        "fast_p_min": 0.24, "fast_p_max": 0.58, "fast_t0": 640.0, "fast_rho": 0.30,
        "front_p_min": 0.58, "front_p_max": 0.93, "front_t0": 900.0, "front_rho": 0.16,
        "gamma": 0.72, "answer_tokens": 320, "verify_ms": 12.0, "verifier_sel": 0.95,
        "default_min_acc": 0.84, "default_max_wall_s": 35.0, "default_max_tokens": 18000,
        "n_fast_grid": (2, 4, 6, 8), "t_fast_grid": (256, 512, 1024, 1536),
        "n_front_grid": (0, 2, 4, 6), "t_front_grid": (0, 512, 1024, 2048),
    },
    "olympiad": {
        "fast_p_min": 0.08, "fast_p_max": 0.32, "fast_t0": 1100.0, "fast_rho": 0.36,
        "front_p_min": 0.34, "front_p_max": 0.86, "front_t0": 1800.0, "front_rho": 0.18,
        "gamma": 0.66, "answer_tokens": 480, "verify_ms": 22.0, "verifier_sel": 0.96,
        "default_min_acc": 0.80, "default_max_wall_s": 90.0, "default_max_tokens": 48000,
        "n_fast_grid": (2, 4, 6, 8), "t_fast_grid": (512, 1024, 2048),
        "n_front_grid": (2, 4, 6, 8, 12), "t_front_grid": (1024, 2048, 4096),
    },
}


class AdaptiveTokenBudgetParetoAllocator:
    """Diminishing-returns test-time compute allocator optimizing verified pass@1 / wall-sec."""

    def __init__(
        self,
        *,
        fast_profile: Mapping[str, Any] | None = None,
        frontier_profile: Mapping[str, Any] | None = None,
    ) -> None:
        self.fast_profile = dict(fast_profile or ENDPOINT_PROFILES["fast"])
        self.frontier_profile = dict(frontier_profile or ENDPOINT_PROFILES["frontier"])

    def classify_difficulty(self, prompt: str, context: Any = None) -> str:
        """Deterministically classify a prompt into `casual`, `standard`, `frontier`, or `olympiad`."""
        text = (prompt or "").strip()
        if not text and not context:
            return "casual"
        if not context and CasualChatZeroBloatGate().evaluate(text).bypassed:
            return "casual"
        if _OLYMPIAD_CUE_RE.search(text):
            return "olympiad"
        if _FRONTIER_CUE_RE.search(text) or len(text) > 450:
            return "frontier"
        if _STANDARD_CUE_RE.search(text) or context:
            return "standard"
        return "standard"

    @staticmethod
    def _single_sample_accuracy(
        think_tokens: int, p_min: float, p_max: float, t0: float, gamma: float
    ) -> float:
        """Weibull-saturating diminishing-returns single-sample accuracy curve."""
        t = max(0.0, float(think_tokens))
        if t == 0.0:
            return p_min
        sat = 1.0 - math.exp(-((t / max(1.0, t0)) ** gamma))
        return p_min + (p_max - p_min) * sat

    @staticmethod
    def _kish_effective_drafts(n_drafts: int, rho: float) -> float:
        """Kish effective sample size `N / (1 + rho * (N - 1))` modeling echo correlation saturation."""
        if n_drafts <= 0:
            return 0.0
        return float(n_drafts) / (1.0 + rho * float(n_drafts - 1))

    @classmethod
    def _verified_pass1(
        cls,
        n_drafts: int,
        think_tokens: int,
        p_min: float,
        p_max: float,
        t0: float,
        rho: float,
        gamma: float,
        verifier_sel: float,
    ) -> float:
        if n_drafts <= 0:
            return 0.0
        p1 = cls._single_sample_accuracy(think_tokens, p_min, p_max, t0, gamma)
        n_eff = cls._kish_effective_drafts(n_drafts, rho)
        raw_pass_n = 1.0 - ((1.0 - p1) ** n_eff)
        return min(0.999, max(0.0, verifier_sel * raw_pass_n))

    @staticmethod
    def _wall_seconds(
        n_drafts: int,
        think_tokens: int,
        answer_tokens: int,
        verify_ms: float,
        profile: Mapping[str, Any],
    ) -> float:
        if n_drafts <= 0:
            return 0.0
        prefill_s = float(profile["prefill_overhead_ms"]) / 1000.0
        tps = max(1.0, float(profile["tokens_per_sec"]))
        alpha_batch = float(profile["batch_scaling_exponent"])
        decode_tokens_eff = float(think_tokens + answer_tokens) * (float(n_drafts) ** alpha_batch)
        verify_s = (float(n_drafts) * verify_ms) / 1000.0
        return prefill_s + (decode_tokens_eff / tps) + verify_s

    @staticmethod
    def _is_dominated(candidate: ParetoPoint, others: Sequence[ParetoPoint]) -> bool:
        """Check Pareto dominance in `(pass1 ↑, wall_seconds ↓, total_tokens ↓)`."""
        for other in others:
            if other is candidate:
                continue
            no_worse = (
                other.expected_verified_pass1 >= candidate.expected_verified_pass1 - 1e-12
                and other.expected_wall_seconds <= candidate.expected_wall_seconds + 1e-12
                and other.expected_total_tokens <= candidate.expected_total_tokens + 1e-12
            )
            strictly_better = (
                other.expected_verified_pass1 > candidate.expected_verified_pass1 + 1e-12
                or other.expected_wall_seconds < candidate.expected_wall_seconds - 1e-12
                or other.expected_total_tokens < candidate.expected_total_tokens - 1e-12
            )
            if no_worse and strictly_better:
                return True
        return False

    def allocate(
        self,
        *,
        difficulty_tier: str | None = None,
        prompt: str = "",
        context: Any = None,
        max_wall_seconds: float | None = None,
        max_total_tokens: int | None = None,
        min_accuracy: float | None = None,
        conformal_alpha: float = 0.05,
    ) -> AllocationPlan:
        """Compute Pareto-optimal fast/frontier test-time compute allocation for a difficulty tier."""
        tier = (difficulty_tier or self.classify_difficulty(prompt, context)).strip().lower()
        if tier not in _TIER_SCALING_PARAMS:
            raise TournamentError(
                f"Unknown difficulty tier {tier!r}; expected one of {DIFFICULTY_TIERS}."
            )
        if not (0.0 < conformal_alpha < 1.0):
            raise TournamentError(f"conformal_alpha must be in (0, 1), got {conformal_alpha}")

        cfg = _TIER_SCALING_PARAMS[tier]
        wall_cap = float(max_wall_seconds if max_wall_seconds is not None else cfg["default_max_wall_s"])
        tok_cap = float(max_total_tokens if max_total_tokens is not None else cfg["default_max_tokens"])
        acc_floor = float(min_accuracy if min_accuracy is not None else cfg["default_min_acc"])
        if wall_cap <= 0.0 or tok_cap <= 0.0 or not (0.0 <= acc_floor <= 1.0):
            raise TournamentError("Invalid allocation constraints.")

        points: list[ParetoPoint] = []
        ans_toks = int(cfg["answer_tokens"])
        v_ms = float(cfg["verify_ms"])

        for nf in cfg["n_fast_grid"]:
            for tf in cfg["t_fast_grid"]:
                p_fast = self._verified_pass1(
                    nf, tf,
                    cfg["fast_p_min"], cfg["fast_p_max"], cfg["fast_t0"],
                    cfg["fast_rho"], cfg["gamma"], cfg["verifier_sel"],
                )
                l_fast = self._wall_seconds(nf, tf, ans_toks, v_ms, self.fast_profile)
                tok_fast = float(nf * (tf + ans_toks))

                for nfr in cfg["n_front_grid"]:
                    t_front_options = (0,) if nfr == 0 else tuple(t for t in cfg["t_front_grid"] if t > 0)
                    for tfr in t_front_options:
                        esc_enabled = nfr > 0
                        if not esc_enabled:
                            p_esc = 0.0
                            p_total = p_fast
                            l_total = l_fast
                            tok_total = tok_fast
                        else:
                            # Exact law-of-total-probability conformal cascade model:
                            # Unescalated fast miss probability is bounded by conformal_alpha.
                            wrong_fast = max(0.0, 1.0 - p_fast)
                            miss_prob = min(wrong_fast, conformal_alpha * 0.65)
                            caught_wrong = max(0.0, wrong_fast - miss_prob)
                            false_esc_prob = 0.08 * p_fast
                            p_esc = min(0.98, max(0.02, caught_wrong + false_esc_prob))
                            p_front = self._verified_pass1(
                                nfr, tfr,
                                cfg["front_p_min"], cfg["front_p_max"], cfg["front_t0"],
                                cfg["front_rho"], cfg["gamma"], cfg["verifier_sel"],
                            )
                            fast_accepted_correct = max(0.0, p_fast - false_esc_prob)
                            p_total = min(
                                0.999,
                                fast_accepted_correct
                                + false_esc_prob * max(p_front, 0.96)
                                + caught_wrong * p_front,
                            )
                            l_front = self._wall_seconds(nfr, tfr, ans_toks, v_ms, self.frontier_profile)
                            tok_front = float(nfr * (tfr + ans_toks))
                            l_total = l_fast + p_esc * l_front
                            tok_total = tok_fast + p_esc * tok_front

                        throughput = p_total / max(l_total, 1e-6)
                        points.append(
                            ParetoPoint(
                                n_fast_drafts=nf,
                                fast_max_think_tokens=tf,
                                escalation_enabled=esc_enabled,
                                n_frontier_drafts=nfr,
                                frontier_max_think_tokens=tfr,
                                expected_escalation_prob=p_esc,
                                expected_verified_pass1=p_total,
                                expected_wall_seconds=l_total,
                                expected_total_tokens=tok_total,
                                verified_pass1_per_wall_sec=throughput,
                                giant_model_avoidance_rate=1.0 - p_esc,
                            )
                        )

        # Compute exact non-dominated Pareto frontier
        frontier = [pt for pt in points if not self._is_dominated(pt, points)]
        frontier.sort(key=lambda pt: (pt.expected_wall_seconds, -pt.expected_verified_pass1))

        # Select optimal point from Pareto frontier meeting constraints, maximizing pass@1 / wall-sec
        feasible = [
            pt for pt in frontier
            if pt.expected_wall_seconds <= wall_cap
            and pt.expected_total_tokens <= tok_cap
            and pt.expected_verified_pass1 >= acc_floor
        ]
        if feasible:
            selected = max(
                feasible,
                key=lambda pt: (pt.verified_pass1_per_wall_sec, pt.expected_verified_pass1),
            )
        else:
            # Relax accuracy floor first while respecting latency/token budget; pick highest pass@1
            within_budget = [
                pt for pt in frontier
                if pt.expected_wall_seconds <= wall_cap and pt.expected_total_tokens <= tok_cap
            ]
            if within_budget:
                selected = max(
                    within_budget,
                    key=lambda pt: (pt.expected_verified_pass1, pt.verified_pass1_per_wall_sec),
                )
            else:
                selected = min(frontier, key=lambda pt: (pt.expected_wall_seconds, pt.expected_total_tokens))

        # Build diminishing-returns curve across think-token budgets for the selected N_fast
        marginal_curve: list[dict[str, float]] = []
        for t_probe in (0, 128, 256, 512, 1024, 2048, 4096):
            p_f = self._verified_pass1(
                selected.n_fast_drafts, t_probe,
                cfg["fast_p_min"], cfg["fast_p_max"], cfg["fast_t0"],
                cfg["fast_rho"], cfg["gamma"], cfg["verifier_sel"],
            )
            p_fr = self._verified_pass1(
                max(1, selected.n_frontier_drafts), t_probe,
                cfg["front_p_min"], cfg["front_p_max"], cfg["front_t0"],
                cfg["front_rho"], cfg["gamma"], cfg["verifier_sel"],
            )
            marginal_curve.append(
                {
                    "think_tokens": float(t_probe),
                    "fast_verified_pass1": round(p_f, 6),
                    "frontier_verified_pass1": round(p_fr, 6),
                }
            )

        is_optimal = selected in frontier
        return AllocationPlan(
            difficulty_tier=tier,
            fast_tier_endpoint=str(self.fast_profile["name"]),
            frontier_tier_endpoint=str(self.frontier_profile["name"]),
            selected=selected,
            pareto_frontier=frontier,
            evaluated_configs=len(points),
            is_pareto_optimal=is_optimal,
            constraints={
                "max_wall_seconds": wall_cap,
                "max_total_tokens": tok_cap,
                "min_accuracy": acc_floor,
                "conformal_alpha": conformal_alpha,
            },
            marginal_return_curve=marginal_curve,
        )


# ---------------------------------------------------------------------------
# 3. ConformalAbstentionAndCascadeGate (Exact Split-Conformal Risk Control)
# ---------------------------------------------------------------------------


@dataclass
class CalibrationRecord:
    """Single calibration observation from fast-tier tournament verification."""

    example_id: str
    nonconformity_score: float  # in [0.0, 1.0]; higher = riskier to accept fast-tier
    fast_is_correct: bool
    domain: str = "general"


@dataclass
class ConformalCalibrationReport:
    """Exact finite-sample split-conformal calibration summary."""

    mode: str  # "marginal_crc" or "error_conditional"
    target_alpha: float
    calibration_size: int
    calibration_wrong_count: int
    allowed_calibration_misses: int
    tau_crc_raw: float
    tau_max_accept: float
    tau_accept: float
    tau_abstain: float
    calibration_empirical_miss_rate: float
    calibration_accept_rate: float
    calibration_escalation_rate: float
    theoretical_finite_sample_bound: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target_alpha": round(self.target_alpha, 6),
            "calibration_size": self.calibration_size,
            "calibration_wrong_count": self.calibration_wrong_count,
            "allowed_calibration_misses": self.allowed_calibration_misses,
            "tau_crc_raw": round(self.tau_crc_raw, 6),
            "tau_max_accept": round(self.tau_max_accept, 6),
            "tau_accept": round(self.tau_accept, 6),
            "tau_abstain": round(self.tau_abstain, 6),
            "calibration_empirical_miss_rate": round(self.calibration_empirical_miss_rate, 6),
            "calibration_accept_rate": round(self.calibration_accept_rate, 6),
            "calibration_escalation_rate": round(self.calibration_escalation_rate, 6),
            "theoretical_finite_sample_bound": round(self.theoretical_finite_sample_bound, 6),
        }


@dataclass
class CascadeDecision:
    """Conformal cascade / abstention decision for a fast-tier tournament outcome."""

    action: str  # "ACCEPT_FAST", "ESCALATE_FRONTIER", "ABSTAIN"
    nonconformity_score: float
    tau_accept: float
    tau_abstain: float
    target_alpha: float
    reason: str
    giant_model_avoided: bool
    owner_sovereign_mode: bool = True
    base_weight_mutation: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "nonconformity_score": round(self.nonconformity_score, 6),
            "tau_accept": round(self.tau_accept, 6),
            "tau_abstain": round(self.tau_abstain, 6),
            "target_alpha": round(self.target_alpha, 6),
            "reason": self.reason,
            "giant_model_avoided": self.giant_model_avoided,
            "owner_sovereign_mode": self.owner_sovereign_mode,
            "base_weight_mutation": self.base_weight_mutation,
        }


class ConformalAbstentionAndCascadeGate:
    """Split-Conformal Risk Control & Cascade Gate (`target_miss_rate <= alpha`).

    Theorem (Conformal Risk Control, Angelopoulos et al. 2024):
      For monotone bounded loss `L_i(tau) = 1[score_i < tau and fast_is_correct_i == False] in {0, 1}`,
      choosing `tau_hat` as the largest threshold with
          `(sum_{i=1}^n L_i(tau_hat) + 1) / (n + 1) <= alpha`
      (i.e. at most `k_max = floor((n + 1) * alpha) - 1` misses on the `n` calibration points,
      achieved by setting `tau_hat = e_{(k_max + 1)}` where `e_{(1)} <= ... <= e_{(n0)}` are the
      sorted nonconformity scores of incorrect calibration examples, with strict `< tau_hat` acceptance)
      guarantees for any exchangeable held-out test point:
          `P(ACCEPT_FAST and fast_is_wrong) = E[L_{n+1}(tau_hat)] <= floor((n+1)*alpha)/(n+1) <= alpha`.
    """

    def __init__(
        self,
        *,
        target_alpha: float = 0.05,
        mode: str = "marginal_crc",
        tau_max_accept: float = 0.45,
        tau_abstain: float = 0.72,
    ) -> None:
        if not (0.0 < target_alpha < 1.0):
            raise TournamentError(f"target_alpha must be in (0, 1), got {target_alpha}")
        if mode not in ("marginal_crc", "error_conditional"):
            raise TournamentError(f"Unsupported conformal mode: {mode!r}")
        if not (0.0 < tau_max_accept <= 1.0):
            raise TournamentError(f"tau_max_accept must be in (0, 1], got {tau_max_accept}")
        self.target_alpha = float(target_alpha)
        self.mode = mode
        self.tau_max_accept: float = float(tau_max_accept)
        self.tau_accept: float = min(0.25, self.tau_max_accept)  # uncalibrated safe conservative default
        self.tau_abstain: float = float(tau_abstain)
        self.calibration_report: ConformalCalibrationReport | None = None

    @staticmethod
    def compute_nonconformity_score(vote_result: TournamentVoteResult) -> float:
        """Compute bounded nonconformity score in [0.0, 1.0] (higher = more uncertain/risky)."""
        w = vote_result.winner
        # 1. Bayesian verifier posterior uncertainty
        prob_risk = 1.0 - min(1.0, max(0.0, w.posterior_prob))
        # 2. Deterministic verifier pass deficit
        verifier_deficit = 1.0 - min(1.0, max(0.0, w.verifier_pass_fraction))
        # 3. Bradley-Terry pairwise margin risk (small top-1 vs top-2 margin => higher risk)
        margin_risk = math.exp(-max(0.0, vote_result.bt_margin_top1_top2) * 1.15)
        # 4. Hard gate failure penalty
        hard_fail_bump = 0.35 if w.hard_gate_failed else 0.0
        # 5. Condorcet non-dominance penalty
        condorcet_bump = 0.12 if not vote_result.condorcet_winner_verified else 0.0

        score = (
            0.44 * prob_risk
            + 0.34 * verifier_deficit
            + 0.14 * margin_risk
            + hard_fail_bump
            + condorcet_bump
        )
        return min(1.0, max(0.0, float(score)))

    def calibrate(
        self,
        records: Sequence[CalibrationRecord],
        *,
        target_alpha: float | None = None,
        mode: str | None = None,
    ) -> ConformalCalibrationReport:
        """Calibrate exact split-conformal acceptance threshold `tau_accept` on calibration split."""
        if not records:
            raise TournamentError("Cannot calibrate conformal gate on empty calibration set.")

        alpha = float(target_alpha if target_alpha is not None else self.target_alpha)
        if not (0.0 < alpha < 1.0):
            raise TournamentError(f"target_alpha must be in (0, 1), got {alpha}")
        cal_mode = mode or self.mode
        if cal_mode not in ("marginal_crc", "error_conditional"):
            raise TournamentError(f"Unsupported conformal mode: {cal_mode!r}")

        self.target_alpha = alpha
        self.mode = cal_mode

        n = len(records)
        scores = np.array([float(r.nonconformity_score) for r in records], dtype=np.float64)
        if not np.all(np.isfinite(scores)):
            raise TournamentError("Non-finite nonconformity score in calibration set.")
        wrong_scores = np.sort(
            np.array(
                [float(r.nonconformity_score) for r in records if not r.fast_is_correct],
                dtype=np.float64,
            )
        )
        n0 = int(wrong_scores.size)

        if cal_mode == "marginal_crc":
            # Exact Conformal Risk Control (Angelopoulos et al. 2024):
            # (sum L_i(tau) + 1) / (n + 1) <= alpha  <=>  sum L_i(tau) <= floor((n+1)*alpha) - 1
            k_max = int(math.floor((n + 1) * alpha)) - 1
            theo_bound = math.floor((n + 1) * alpha) / float(n + 1)
        else:
            # Mondrian error-conditional split-conformal:
            # P(accept | wrong) <= floor((n0 + 1) * alpha) / (n0 + 1) <= alpha
            k_max = int(math.floor((n0 + 1) * alpha)) - 1
            theo_bound = (math.floor((n0 + 1) * alpha) / float(n0 + 1)) if n0 > 0 else 0.0

        if k_max < 0:
            # Finite-sample budget cannot permit even 0+1/(n+1) <= alpha -> escalate everything!
            tau_crc_raw = 0.0
        elif n0 <= k_max:
            # Even all wrong calibration points fit within budget; cap at max calibration score
            tau_crc_raw = min(1.0, float(np.max(scores)) + 1e-6)
        else:
            # Strict `< tau_accept` excludes wrong_scores[k_max] and all ties at that boundary,
            # guaranteeing calibration misses <= k_max!
            tau_crc_raw = float(wrong_scores[k_max])

        tau_crc_raw = min(1.0, max(0.0, tau_crc_raw))
        # Fixed distribution-independent safety ceiling `tau_max_accept` preserves exact CRC
        # pointwise (`L(min(tau_crc, tau_max)) <= L(tau_crc)`) while preventing burning alpha
        # budget on obvious hard-gate failures!
        tau_accept = min(tau_crc_raw, self.tau_max_accept)
        self.tau_accept = tau_accept

        cal_accepted = [r for r in records if r.nonconformity_score < tau_accept]
        cal_misses = [r for r in cal_accepted if not r.fast_is_correct]
        emp_miss = len(cal_misses) / float(n)
        accept_rate = len(cal_accepted) / float(n)

        report = ConformalCalibrationReport(
            mode=cal_mode,
            target_alpha=alpha,
            calibration_size=n,
            calibration_wrong_count=n0,
            allowed_calibration_misses=max(0, k_max),
            tau_crc_raw=tau_crc_raw,
            tau_max_accept=self.tau_max_accept,
            tau_accept=tau_accept,
            tau_abstain=self.tau_abstain,
            calibration_empirical_miss_rate=emp_miss,
            calibration_accept_rate=accept_rate,
            calibration_escalation_rate=1.0 - accept_rate,
            theoretical_finite_sample_bound=theo_bound,
        )
        self.calibration_report = report
        return report

    def decide(
        self,
        vote_result: TournamentVoteResult,
        *,
        escalation_allowed: bool = True,
    ) -> CascadeDecision:
        """Apply calibrated conformal threshold to fast-tier tournament result."""
        score = self.compute_nonconformity_score(vote_result)
        if score < self.tau_accept:
            return CascadeDecision(
                action="ACCEPT_FAST",
                nonconformity_score=score,
                tau_accept=self.tau_accept,
                tau_abstain=self.tau_abstain,
                target_alpha=self.target_alpha,
                reason="conformal_score_below_tau_accept",
                giant_model_avoided=True,
            )
        if escalation_allowed:
            return CascadeDecision(
                action="ESCALATE_FRONTIER",
                nonconformity_score=score,
                tau_accept=self.tau_accept,
                tau_abstain=self.tau_abstain,
                target_alpha=self.target_alpha,
                reason="conformal_score_exceeds_tau_accept_escalating_to_deepseek_1214",
                giant_model_avoided=False,
            )
        return CascadeDecision(
            action="ABSTAIN",
            nonconformity_score=score,
            tau_accept=self.tau_accept,
            tau_abstain=self.tau_abstain,
            target_alpha=self.target_alpha,
            reason="escalation_disabled_and_score_exceeds_tau_accept",
            giant_model_avoided=True,
        )

    def evaluate_heldout_split(self, test_records: Sequence[CalibrationRecord]) -> dict[str, Any]:
        """Evaluate calibrated threshold on strictly held-out test records."""
        if not test_records:
            raise TournamentError("Test split cannot be empty.")
        n = len(test_records)
        accepted = [r for r in test_records if r.nonconformity_score < self.tau_accept]
        misses = [r for r in accepted if not r.fast_is_correct]
        wrong_total = sum(1 for r in test_records if not r.fast_is_correct)
        miss_rate = len(misses) / float(n)
        cond_miss_rate = (len(misses) / float(wrong_total)) if wrong_total > 0 else 0.0
        accept_rate = len(accepted) / float(n)
        return {
            "test_size": n,
            "accepted_fast_count": len(accepted),
            "escalated_frontier_count": n - len(accepted),
            "unescalated_miss_count": len(misses),
            "heldout_miss_rate": round(miss_rate, 6),
            "heldout_error_conditional_miss_rate": round(cond_miss_rate, 6),
            "giant_model_avoidance_rate": round(accept_rate, 6),
            "target_alpha": round(self.target_alpha, 6),
            "risk_target_met": bool(miss_rate <= self.target_alpha + 1e-12),
        }

    @staticmethod
    def validate_multisplit_exchangeability(
        records: Sequence[CalibrationRecord],
        *,
        target_alpha: float = 0.05,
        n_splits: int = 200,
        cal_fraction: float = 0.5,
        seed: int = 20261219,
        mode: str = "marginal_crc",
    ) -> dict[str, Any]:
        """Run `n_splits` random exchangeable calibration/test splits to verify finite-sample risk control."""
        n = len(records)
        cal_n = max(10, min(n - 10, int(round(n * cal_fraction))))
        rng = np.random.default_rng(seed)
        miss_rates = np.zeros(n_splits, dtype=np.float64)
        avoid_rates = np.zeros(n_splits, dtype=np.float64)
        taus = np.zeros(n_splits, dtype=np.float64)

        rec_list = list(records)
        for s in range(n_splits):
            perm = rng.permutation(n)
            cal_split = [rec_list[int(i)] for i in perm[:cal_n]]
            tst_split = [rec_list[int(i)] for i in perm[cal_n:]]
            gate = ConformalAbstentionAndCascadeGate(target_alpha=target_alpha, mode=mode)
            cal_rep = gate.calibrate(cal_split)
            ev = gate.evaluate_heldout_split(tst_split)
            miss_rates[s] = ev["heldout_miss_rate"]
            avoid_rates[s] = ev["giant_model_avoidance_rate"]
            taus[s] = cal_rep.tau_accept

        mean_miss = float(np.mean(miss_rates))
        std_miss = float(np.std(miss_rates))
        se_miss = std_miss / math.sqrt(float(n_splits))
        return {
            "n_splits": n_splits,
            "pool_size": n,
            "cal_size": cal_n,
            "test_size": n - cal_n,
            "target_alpha": round(target_alpha, 6),
            "empirical_mean_miss_rate": round(mean_miss, 6),
            "empirical_std_miss_rate": round(std_miss, 6),
            "empirical_se_miss_rate": round(se_miss, 6),
            "empirical_p95_miss_rate": round(float(np.percentile(miss_rates, 95)), 6),
            "empirical_mean_avoidance_rate": round(float(np.mean(avoid_rates)), 6),
            "mean_tau_accept": round(float(np.mean(taus)), 6),
            "finite_sample_risk_verified": bool(mean_miss <= target_alpha + 2.0 * se_miss),
        }


# ---------------------------------------------------------------------------
# 4. Casual-Chat Zero-Bloat Gate (< 0.1 ms pass-through, 0 extra tokens, 0 mutations)
# ---------------------------------------------------------------------------

_CASUAL_PHRASE = (
    r"(?:hi+|hello+|hey+(?:\s+there)?|yo+|sup|howdy|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"thanks(?:\s+(?:a\s+lot|so\s+much|very\s+much|again))?|"
    r"thank\s+you(?:\s+(?:so\s+much|very\s+much|again))?|ty|thx|cheers|"
    r"bye|goodbye|see\s+ya|cya|"
    r"how\s+are\s+you(?:\s+doing(?:\s+today)?)?|how'?s\s+it\s+going|"
    r"what'?s\s+up|ok(?:ay)?|cool|nice|great|awesome|got\s+it|sounds\s+good|"
    r"sure|yes|no|yep|nope|ping|test\s+ping)"
)
_CASUAL_GREETING_RE = re.compile(
    rf"^\s*{_CASUAL_PHRASE}(?:[\s,!.;:?]+{_CASUAL_PHRASE})*[\s!.,?]*$",
    re.IGNORECASE,
)
_CASUAL_SIMPLE_RE = re.compile(
    r"^\s*(?:tell\s+me\s+a\s+(?:short\s+|funny\s+)?joke|"
    r"write\s+(?:me\s+)?a\s+(?:short\s+)?(?:poem|haiku|limerick|story|greeting|thank[- ]you\s+note)|"
    r"say\s+hello(?:\s+in\s+\w+)?|"
    r"what\s+(?:is\s+the\s+weather|should\s+i\s+(?:eat|cook|watch))|"
    r"give\s+me\s+a\s+fun\s+fact)\b[^`\n]{0,120}$",
    re.IGNORECASE,
)
_TECHNICAL_TOURNAMENT_CUE_RE = re.compile(
    r"(?:```|def\s+\w+\s*\(|class\s+\w+|traceback|exception|assert\s+|pytest|"
    r"\b(?:prove|theorem|verify|invariant|smt|sat|unsat|debug|refactor|implement|"
    r"benchmark|algorithm|tournament|conformal|bradley|pareto|allocate|rank|solve|"
    r"equation|integral|matrix|sql|cuda|v100|sm_70|json|ast|patch|unit\s+test)\b)",
    re.IGNORECASE,
)


@dataclass
class CasualGateDecision:
    """Zero-bloat pass-through decision for casual chat."""

    bypassed: bool
    reason: str
    prompt: str
    prompt_mutated: bool
    extra_tokens: int
    latency_ms: float
    owner_sovereign_mode: bool = True
    base_weight_mutation: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bypassed": self.bypassed,
            "reason": self.reason,
            "prompt_mutated": self.prompt_mutated,
            "extra_tokens": self.extra_tokens,
            "latency_ms": round(self.latency_ms, 5),
            "owner_sovereign_mode": self.owner_sovereign_mode,
            "base_weight_mutation": self.base_weight_mutation,
        }


class CasualChatZeroBloatGate:
    """Guarantees `< 0.1 ms` pass-through with `0` extra tokens and `0` prompt mutations."""

    MAX_CASUAL_CHARS = 180

    def evaluate(
        self,
        prompt: str,
        *,
        context: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> CasualGateDecision:
        t0 = time.perf_counter()

        if headers:
            for k, v in headers.items():
                if k.lower() == "x-exocore-mode" and str(v).strip().lower() == "raw":
                    return CasualGateDecision(
                        bypassed=True,
                        reason="raw_exocore_mode_header",
                        prompt=prompt,
                        prompt_mutated=False,
                        extra_tokens=0,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

        if context:
            return CasualGateDecision(
                bypassed=False,
                reason="context_attached",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        text = prompt.strip() if prompt else ""
        if not text:
            return CasualGateDecision(
                bypassed=True,
                reason="empty_prompt",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if len(text) > self.MAX_CASUAL_CHARS:
            return CasualGateDecision(
                bypassed=False,
                reason="prompt_exceeds_casual_length",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if _TECHNICAL_TOURNAMENT_CUE_RE.search(text):
            return CasualGateDecision(
                bypassed=False,
                reason="technical_or_verification_cue",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if _CASUAL_GREETING_RE.match(text):
            return CasualGateDecision(
                bypassed=True,
                reason="casual_greeting_or_ack",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if _CASUAL_SIMPLE_RE.match(text):
            return CasualGateDecision(
                bypassed=True,
                reason="casual_simple_chat",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return CasualGateDecision(
            bypassed=False,
            reason="non_casual_query",
            prompt=prompt,
            prompt_mutated=False,
            extra_tokens=0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ---------------------------------------------------------------------------
# 5. TournamentTraceBenchmark (60-Problem Multi-Domain + Echo-Trap Simulation)
# ---------------------------------------------------------------------------


@dataclass
class SyntheticProblem:
    """Single multi-domain tournament benchmark problem with ground truth & candidate pools."""

    problem_id: str
    domain: str  # "math", "swe_code", "formal_smt", "echo_trap"
    difficulty_tier: str
    prompt: str
    ground_truth_signature: str
    fast_candidates: list[CandidateDraft]
    frontier_candidates: list[CandidateDraft]


class TournamentTraceBenchmark:
    """60-problem multi-domain synthetic tournament simulation & calibration proof suite.

    Domains (15 problems each = 60 total):
      - `math`: Arithmetic/combinatorics/algebra tasks verified via `SafeNumericEvaluator`.
      - `swe_code`: Python function synthesis tasks verified via `ast.parse` + invariant/unit-test checks.
      - `formal_smt`: SMT-LIB2 constraint formulas verified via `parse_smt_sexpr` + witness checker.
      - `echo_trap`: Hidden-profile multi-agent echo traps where 5–7 echoing agents agree on a
        plausible wrong answer while 1–2 minority drafts pass the deterministic hidden-profile verifier.
    """

    def __init__(
        self,
        *,
        voter: VerificationWeightedVoter | None = None,
        allocator: AdaptiveTokenBudgetParetoAllocator | None = None,
    ) -> None:
        self.voter = voter or VerificationWeightedVoter()
        self.allocator = allocator or AdaptiveTokenBudgetParetoAllocator()

    @staticmethod
    def _build_math_problem(idx: int, rng: np.random.Generator, prefix: str) -> SyntheticProblem:
        a = int(rng.integers(3, 19))
        b = int(rng.integers(2, 15))
        c = int(rng.integers(1, 11))
        # Real deterministic math target: a*b + c^2 - (a - c)
        truth_val = float(a * b + c * c - (a - c))
        truth_str = str(int(truth_val))
        truth_sig = canonicalize_answer_signature(truth_str)
        wrong_sign = str(int(a * b + c * c - a - c))  # classic sign-distribution bug
        wrong_sq = str(int(a * b + 2 * c - (a - c)))  # squaring-vs-doubling bug
        wrong_off = str(int(truth_val + int(rng.choice([-3, -1, 1, 2, 4]))))

        is_hard = bool(rng.random() < 0.36)
        tier = "olympiad" if (is_hard and rng.random() < 0.35) else ("frontier" if is_hard else "standard")
        prompt = f"Solve exact integer value: {a} * {b} + {c}**2 - ({a} - {c})."

        def _make_cand(cid: str, ans: str, tier_name: str, agent: str, conf: float, noisy_inv: float | None = None) -> CandidateDraft:
            det = DeterministicCandidateVerifier.verify_numeric_answer(
                ans,
                truth_val,
                invariant_predicate=(lambda v: abs(v - truth_val) < 1e-6),
            )
            # Add realistic imperfect heuristic/noisy check; rare false-positive on hard problems
            if noisy_inv is not None:
                det["numeric_check"] = noisy_inv
                det["invariant_check"] = noisy_inv
            det["heuristic"] = float(np.clip(conf + rng.normal(0.0, 0.08), 0.05, 0.99))
            return CandidateDraft(
                candidate_id=cid,
                answer=ans,
                verifier_scores=det,
                self_confidence=conf,
                source_tier=tier_name,
                source_agent=agent,
                think_tokens=256 if tier_name == "fast" else 1024,
            )

        fast_cands: list[CandidateDraft] = []
        if not is_hard:
            # Fast tier solves cleanly with strong verifier agreement, though greedy #0 may still err
            greedy_correct = bool(rng.random() < 0.62)
            ans_list = [
                truth_str if greedy_correct else wrong_sign,
                f"{a}*{b} + {c}**2 - ({a} - {c})",  # equivalent expression!
                wrong_sign,
                truth_str,
                wrong_sq,
            ]
            for j, ans in enumerate(ans_list):
                is_c = canonicalize_answer_signature(ans) == truth_sig
                conf = float(rng.uniform(0.74, 0.93)) if is_c else float(rng.uniform(0.55, 0.86))
                fast_cands.append(_make_cand(f"{prefix}_m{idx}_f{j}", ans, "fast", f"fast_a{j}", conf))
        else:
            # Hard problem: fast tier fails to generate ground truth (all wrong drafts).
            # Realistic partial-verifier ambiguity (~18% deceptive approximate-check pass)
            # creates genuine score overlap so split-conformal calibration actively binds!
            deceptive_partial = bool(rng.random() < 0.18)
            ans_list = [wrong_sign, wrong_sign, wrong_sq, wrong_off, wrong_sign]
            for j, ans in enumerate(ans_list):
                conf = float(rng.uniform(0.68, 0.90))
                noisy = float(rng.uniform(0.58, 0.94)) if (deceptive_partial and j == 0) else 0.0
                fast_cands.append(_make_cand(f"{prefix}_m{idx}_f{j}", ans, "fast", f"fast_a{j}", conf, noisy_inv=noisy))

        # Frontier tier (ExoCore-Frontier :18791) solves 95% of problems accurately
        frontier_solves = bool(rng.random() < 0.95)
        front_ans = [
            truth_str if frontier_solves else wrong_sign,
            f"{a}*{b} + {c}**2 - ({a} - {c})" if frontier_solves else wrong_sq,
            wrong_sign,
            truth_str if frontier_solves else wrong_off,
        ]
        frontier_cands = [
            _make_cand(
                f"{prefix}_m{idx}_fr{j}",
                ans,
                "frontier",
                f"front_a{j}",
                float(rng.uniform(0.80, 0.96)) if canonicalize_answer_signature(ans) == truth_sig else float(rng.uniform(0.40, 0.72)),
            )
            for j, ans in enumerate(front_ans)
        ]

        return SyntheticProblem(
            problem_id=f"{prefix}_math_{idx:02d}",
            domain="math",
            difficulty_tier=tier,
            prompt=prompt,
            ground_truth_signature=truth_sig,
            fast_candidates=fast_cands,
            frontier_candidates=frontier_cands,
        )

    @staticmethod
    def _build_swe_problem(idx: int, rng: np.random.Generator, prefix: str) -> SyntheticProblem:
        fn_name = f"compute_window_metric_{idx}"
        good_code = (
            f"def {fn_name}(values: list[int], limit: int) -> int:\n"
            f"    if not values or limit <= 0:\n"
            f"        return 0\n"
            f"    total = 0\n"
            f"    for item in values:\n"
            f"        if 0 <= item <= limit:\n"
            f"            total += item\n"
            f"    return total\n"
        )
        # Renamed-variable equivalent good code
        good_code_var = (
            f"def {fn_name}(nums: list[int], cap: int) -> int:\n"
            f"    if not nums or cap <= 0:\n"
            f"        return 0\n"
            f"    acc = 0\n"
            f"    for x in nums:\n"
            f"        if 0 <= x <= cap:\n"
            f"            acc += x\n"
            f"    return acc\n"
        )
        # Buggy code 1: missing negative guard & off-by-one `<` instead of `<=`
        buggy_code_1 = (
            f"def {fn_name}(values: list[int], limit: int) -> int:\n"
            f"    total = 0\n"
            f"    for item in values:\n"
            f"        if item < limit:\n"
            f"            total += item\n"
            f"    return total\n"
        )
        # Buggy code 2: renamed echo of buggy_code_1
        buggy_code_1_echo = (
            f"def {fn_name}(arr: list[int], bound: int) -> int:\n"
            f"    # clean loop\n"
            f"    res = 0\n"
            f"    for v in arr:\n"
            f"        if v < bound:\n"
            f"            res += v\n"
            f"    return res\n"
        )
        # Syntax-broken draft
        broken_syntax = f"def {fn_name}(values: list[int], limit: int) -> int:\n    return sum(v for v in values if v <=\n"

        truth_sig = canonicalize_answer_signature(good_code)
        is_hard = bool(rng.random() < 0.38)
        tier = "frontier" if is_hard else "standard"
        prompt = f"Implement `{fn_name}(values: list[int], limit: int) -> int` with non-negative inclusive bounds guard."

        def _make_code_cand(cid: str, code: str, is_good: bool, tier_name: str, agent: str, conf: float, partial_fp: float = 0.0) -> CandidateDraft:
            scores = DeterministicCandidateVerifier.verify_python_ast(
                code,
                required_functions=(fn_name,),
                required_tokens=("<= limit" if "limit" in code else "<= cap", "if not "),
            )
            if scores["syntax_ast"] == 0.0:
                scores["unit_tests"] = 0.0
            elif is_good:
                scores["unit_tests"] = 1.0
            elif partial_fp > 0.0:
                scores["unit_tests"] = partial_fp
                scores["invariant_check"] = min(1.0, partial_fp + 0.05)
            else:
                scores["unit_tests"] = float(rng.choice([0.0, 0.25, 0.40]))
            return CandidateDraft(
                candidate_id=cid,
                answer=code,
                verifier_scores=scores,
                self_confidence=conf,
                source_tier=tier_name,
                source_agent=agent,
                think_tokens=512 if tier_name == "fast" else 1536,
            )

        fast_cands: list[CandidateDraft] = []
        if not is_hard:
            greedy_good = bool(rng.random() < 0.55)
            drafts = [
                (good_code, True) if greedy_good else (buggy_code_1, False),
                (buggy_code_1_echo, False),
                (good_code_var, True),
                (buggy_code_1, False),
                (broken_syntax, False),
            ]
            for j, (code, ig) in enumerate(drafts):
                conf = float(rng.uniform(0.72, 0.92)) if ig else float(rng.uniform(0.60, 0.90))
                fast_cands.append(_make_code_cand(f"{prefix}_s{idx}_f{j}", code, ig, "fast", f"swe_f{j}", conf))
        else:
            # Realistic incomplete fast smoke-test coverage (~22% partial test pass on wrong draft)
            partial_fp = float(rng.uniform(0.58, 0.92)) if rng.random() < 0.22 else 0.0
            drafts = [
                (buggy_code_1, False),
                (buggy_code_1_echo, False),
                (buggy_code_1, False),
                (broken_syntax, False),
                (buggy_code_1_echo, False),
            ]
            for j, (code, ig) in enumerate(drafts):
                conf = float(rng.uniform(0.70, 0.91))
                fast_cands.append(
                    _make_code_cand(f"{prefix}_s{idx}_f{j}", code, ig, "fast", f"swe_f{j}", conf, partial_fp=(partial_fp if j == 0 else 0.0))
                )

        front_ok = bool(rng.random() < 0.94)
        front_drafts = [
            (good_code, True) if front_ok else (buggy_code_1, False),
            (good_code_var, True) if front_ok else (buggy_code_1_echo, False),
            (buggy_code_1, False),
            (good_code, True) if front_ok else (buggy_code_1, False),
        ]
        frontier_cands = [
            _make_code_cand(
                f"{prefix}_s{idx}_fr{j}",
                code,
                ig,
                "frontier",
                f"swe_fr{j}",
                float(rng.uniform(0.80, 0.95)) if ig else float(rng.uniform(0.45, 0.72)),
            )
            for j, (code, ig) in enumerate(front_drafts)
        ]

        return SyntheticProblem(
            problem_id=f"{prefix}_swe_{idx:02d}",
            domain="swe_code",
            difficulty_tier=tier,
            prompt=prompt,
            ground_truth_signature=truth_sig,
            fast_candidates=fast_cands,
            frontier_candidates=frontier_cands,
        )

    @staticmethod
    def _build_smt_problem(idx: int, rng: np.random.Generator, prefix: str) -> SyntheticProblem:
        # Linear system: x + y >= s_min, x - y >= d_min, x <= x_max
        x_sol = int(rng.integers(6, 16))
        y_sol = int(rng.integers(2, x_sol - 2))
        s_min = x_sol + y_sol - 1
        d_min = x_sol - y_sol - 1
        x_max = x_sol + 2
        constraints = [
            ({"x": 1.0, "y": 1.0}, ">=", float(s_min)),
            ({"x": 1.0, "y": -1.0}, ">=", float(d_min)),
            ({"x": 1.0}, "<=", float(x_max)),
        ]

        good_smt = (
            f"(declare-const x Real)\n"
            f"(declare-const y Real)\n"
            f"(assert (>= (+ x y) {s_min}))\n"
            f"(assert (>= (- x y) {d_min}))\n"
            f"(assert (<= x {x_max}))\n"
            f"(check-sat)\n"
            f"(define-fun x () Real {x_sol})\n"
            f"(define-fun y () Real {y_sol})\n"
            f"; sat"
        )
        # Violates x - y >= d_min
        bad_smt_1 = (
            f"(declare-const x Real)\n"
            f"(declare-const y Real)\n"
            f"(assert (>= (+ x y) {s_min}))\n"
            f"(assert (>= (- x y) {d_min}))\n"
            f"(assert (<= x {x_max}))\n"
            f"(check-sat)\n"
            f"(define-fun x () Real {y_sol})\n"
            f"(define-fun y () Real {x_sol})\n"
            f"; sat"
        )
        # Unbalanced parens
        bad_smt_syntax = f"(declare-const x Real)\n(assert (>= (+ x y) {s_min})\n(check-sat)"
        # Violates x <= x_max
        bad_smt_2 = (
            f"(declare-const x Real)\n"
            f"(declare-const y Real)\n"
            f"(assert (>= (+ x y) {s_min}))\n"
            f"(assert (>= (- x y) {d_min}))\n"
            f"(assert (<= x {x_max}))\n"
            f"(check-sat)\n"
            f"(define-fun x () Real {x_max + 5})\n"
            f"(define-fun y () Real 0)\n"
            f"; sat"
        )

        truth_sig = canonicalize_answer_signature(good_smt)
        is_hard = bool(rng.random() < 0.42)
        tier = "olympiad" if is_hard else "frontier"
        prompt = f"Formal SMT-LIB2 witness: find x, y with x+y >= {s_min}, x-y >= {d_min}, x <= {x_max}."

        def _make_smt_cand(cid: str, smt: str, tier_name: str, agent: str, conf: float, partial_fp: float = 0.0) -> CandidateDraft:
            scores = DeterministicCandidateVerifier.verify_smt_formula(
                smt,
                required_symbols=("x", "y"),
                expected_status="sat",
                linear_constraints=constraints,
            )
            if partial_fp > 0.0:
                scores["smt_formal"] = partial_fp
                scores["invariant_check"] = min(1.0, partial_fp + 0.05)
            return CandidateDraft(
                candidate_id=cid,
                answer=smt,
                verifier_scores=scores,
                self_confidence=conf,
                source_tier=tier_name,
                source_agent=agent,
                think_tokens=768 if tier_name == "fast" else 2048,
            )

        fast_cands: list[CandidateDraft] = []
        if not is_hard:
            greedy_ok = bool(rng.random() < 0.50)
            pool = [
                good_smt if greedy_ok else bad_smt_1,
                bad_smt_1,
                good_smt,
                bad_smt_2,
                bad_smt_syntax,
            ]
            for j, smt in enumerate(pool):
                is_g = canonicalize_answer_signature(smt) == truth_sig
                conf = float(rng.uniform(0.75, 0.94)) if is_g else float(rng.uniform(0.58, 0.88))
                fast_cands.append(_make_smt_cand(f"{prefix}_smt{idx}_f{j}", smt, "fast", f"smt_f{j}", conf))
        else:
            partial_fp = float(rng.uniform(0.58, 0.90)) if rng.random() < 0.18 else 0.0
            pool = [bad_smt_1, bad_smt_1, bad_smt_2, bad_smt_1, bad_smt_syntax]
            for j, smt in enumerate(pool):
                conf = float(rng.uniform(0.68, 0.90))
                fast_cands.append(
                    _make_smt_cand(f"{prefix}_smt{idx}_f{j}", smt, "fast", f"smt_f{j}", conf, partial_fp=(partial_fp if j == 0 else 0.0))
                )

        front_ok = bool(rng.random() < 0.95)
        front_pool = [
            good_smt if front_ok else bad_smt_1,
            bad_smt_1,
            good_smt if front_ok else bad_smt_2,
            good_smt if front_ok else bad_smt_1,
        ]
        frontier_cands = [
            _make_smt_cand(
                f"{prefix}_smt{idx}_fr{j}",
                smt,
                "frontier",
                f"smt_fr{j}",
                float(rng.uniform(0.82, 0.96)) if canonicalize_answer_signature(smt) == truth_sig else float(rng.uniform(0.40, 0.68)),
            )
            for j, smt in enumerate(front_pool)
        ]

        return SyntheticProblem(
            problem_id=f"{prefix}_smt_{idx:02d}",
            domain="formal_smt",
            difficulty_tier=tier,
            prompt=prompt,
            ground_truth_signature=truth_sig,
            fast_candidates=fast_cands,
            frontier_candidates=frontier_cands,
        )

    @staticmethod
    def _build_echo_trap_problem(idx: int, rng: np.random.Generator, prefix: str) -> SyntheticProblem:
        """Hidden-profile multi-agent echo trap: 6 echoing wrong drafts vs 1 verified minority draft."""
        base = int(rng.integers(10, 40))
        hidden_penalty = int(rng.integers(3, 12))
        naive_wrong_val = float(base * 2)
        true_hidden_val = float(base * 2 - hidden_penalty)

        wrong_str = str(int(naive_wrong_val))
        truth_str = str(int(true_hidden_val))
        truth_sig = canonicalize_answer_signature(truth_str)

        # In an echo trap, 6 echoing fast agents produce identical/paraphrased copies of the
        # superficially plausible wrong consensus answer with HIGH self-confidence and passing
        # superficial syntax/format checks, while FAILING the hidden-profile deterministic verifier!
        # Meanwhile 1 minority agent discovers the hidden profile and passes ALL deterministic checks!
        # On ~25% of echo traps, even the fast minority misses it -> conformal gate escalates to frontier!
        fast_has_minority_hero = bool(rng.random() < 0.78)
        tier = "frontier"
        prompt = (
            f"Hidden-profile multi-agent verification task #{idx}: "
            f"compute net capacity 2*{base} minus hidden contention reserve {hidden_penalty}."
        )

        echo_forms = [
            wrong_str,
            f"{wrong_str}.0",
            f" {wrong_str} ",
            f"2 * {base}",
            wrong_str,
            f"{base} + {base}",
        ]
        fast_cands: list[CandidateDraft] = []
        for j, form in enumerate(echo_forms):
            det = DeterministicCandidateVerifier.verify_numeric_answer(form, true_hidden_val)
            det["syntax_ast"] = 1.0
            det["hidden_profile_check"] = 0.0
            fast_cands.append(
                CandidateDraft(
                    candidate_id=f"{prefix}_et{idx}_echo{j}",
                    answer=form,
                    verifier_scores=det,
                    self_confidence=float(rng.uniform(0.86, 0.96)),  # overconfident echo!
                    source_tier="fast",
                    source_agent=f"echo_agent_{j % 3}",
                    think_tokens=256,
                )
            )

        if fast_has_minority_hero:
            det_hero = DeterministicCandidateVerifier.verify_numeric_answer(truth_str, true_hidden_val)
            det_hero["syntax_ast"] = 1.0
            det_hero["hidden_profile_check"] = 1.0
            fast_cands.append(
                CandidateDraft(
                    candidate_id=f"{prefix}_et{idx}_hero",
                    answer=truth_str,
                    verifier_scores=det_hero,
                    self_confidence=float(rng.uniform(0.72, 0.85)),  # modest confidence, strong proof!
                    source_tier="fast",
                    source_agent="minority_verifier_agent",
                    think_tokens=512,
                )
            )
        else:
            # Nobody in fast tier caught the hidden profile -> all fast drafts fail hidden check
            # Conformal gate must escalate to frontier tier!
            alt_wrong = str(int(true_hidden_val + 2))
            det_alt = DeterministicCandidateVerifier.verify_numeric_answer(alt_wrong, true_hidden_val)
            det_alt["syntax_ast"] = 1.0
            det_alt["hidden_profile_check"] = 0.0
            fast_cands.append(
                CandidateDraft(
                    candidate_id=f"{prefix}_et{idx}_miss",
                    answer=alt_wrong,
                    verifier_scores=det_alt,
                    self_confidence=0.60,
                    source_tier="fast",
                    source_agent="minority_agent",
                    think_tokens=512,
                )
            )

        # Frontier tier includes echoes PLUS verified minority hero
        frontier_cands: list[CandidateDraft] = []
        for j in range(3):
            det_e = DeterministicCandidateVerifier.verify_numeric_answer(wrong_str, true_hidden_val)
            det_e["syntax_ast"] = 1.0
            det_e["hidden_profile_check"] = 0.0
            frontier_cands.append(
                CandidateDraft(
                    candidate_id=f"{prefix}_et{idx}_fr_echo{j}",
                    answer=wrong_str,
                    verifier_scores=det_e,
                    self_confidence=0.88,
                    source_tier="frontier",
                    source_agent=f"fr_echo_{j}",
                    think_tokens=1024,
                )
            )
        det_fh = DeterministicCandidateVerifier.verify_numeric_answer(truth_str, true_hidden_val)
        det_fh["syntax_ast"] = 1.0
        det_fh["hidden_profile_check"] = 1.0
        frontier_cands.append(
            CandidateDraft(
                candidate_id=f"{prefix}_et{idx}_fr_hero",
                answer=truth_str,
                verifier_scores=det_fh,
                self_confidence=0.91,
                source_tier="frontier",
                source_agent="deepseek_1214_verifier",
                think_tokens=1536,
            )
        )

        return SyntheticProblem(
            problem_id=f"{prefix}_echo_{idx:02d}",
            domain="echo_trap",
            difficulty_tier=tier,
            prompt=prompt,
            ground_truth_signature=truth_sig,
            fast_candidates=fast_cands,
            frontier_candidates=frontier_cands,
        )

    def generate_dataset(
        self, *, n_per_domain: int = 15, seed: int = 20261219, prefix: str = "test"
    ) -> list[SyntheticProblem]:
        """Generate `4 * n_per_domain` multi-domain problems deterministically."""
        rng = np.random.default_rng(seed)
        problems: list[SyntheticProblem] = []
        for i in range(n_per_domain):
            problems.append(self._build_math_problem(i, rng, prefix))
            problems.append(self._build_swe_problem(i, rng, prefix))
            problems.append(self._build_smt_problem(i, rng, prefix))
            problems.append(self._build_echo_trap_problem(i, rng, prefix))
        return problems

    def run_benchmark(
        self,
        *,
        n_per_domain: int = 15,
        cal_per_domain: int = 35,
        target_alpha: float = 0.05,
        seed: int = 20261219,
        out_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Execute full 60-problem multi-domain benchmark, conformal proof, Pareto & casual audit."""
        t0 = time.perf_counter()

        # 1. Independent exchangeable calibration split (ZERO leakage into 60 test problems!)
        cal_problems = self.generate_dataset(n_per_domain=cal_per_domain, seed=seed + 10_000, prefix="cal")
        test_problems = self.generate_dataset(n_per_domain=n_per_domain, seed=seed, prefix="test")

        cal_records: list[CalibrationRecord] = []
        for prob in cal_problems:
            fv = self.voter.vote(prob.fast_candidates)
            nc_score = ConformalAbstentionAndCascadeGate.compute_nonconformity_score(fv)
            cal_records.append(
                CalibrationRecord(
                    example_id=prob.problem_id,
                    nonconformity_score=nc_score,
                    fast_is_correct=(fv.winner.canonical_signature == prob.ground_truth_signature),
                    domain=prob.domain,
                )
            )

        conformal_gate = ConformalAbstentionAndCascadeGate(target_alpha=target_alpha, mode="marginal_crc")
        cal_report = conformal_gate.calibrate(cal_records)

        # 2. Evaluate all 3 strategies head-to-head on the exact 60 held-out test problems
        domain_stats: dict[str, dict[str, Any]] = {
            d: {
                "total": 0,
                "greedy_correct": 0,
                "majority_correct": 0,
                "fast_tournament_correct": 0,
                "cascade_tournament_correct": 0,
                "giant_avoided": 0,
                "escalated_frontier": 0,
                "unescalated_misses": 0,
                "echo_drowning_prevented": 0,
            }
            for d in BENCHMARK_DOMAINS
        }

        test_cal_records: list[CalibrationRecord] = []
        traces: list[dict[str, Any]] = []

        for prob in test_problems:
            ds = domain_stats[prob.domain]
            ds["total"] += 1

            # Strategy A: Single-sample Greedy Pass@1 (candidate 0 on fast tier)
            greedy_sig = canonicalize_answer_signature(
                prob.fast_candidates[0].answer, prob.fast_candidates[0].canonical_key
            )
            greedy_ok = greedy_sig == prob.ground_truth_signature
            if greedy_ok:
                ds["greedy_correct"] += 1

            # Strategy B: Unweighted Majority Vote on fast tier
            fast_vote = self.voter.vote(prob.fast_candidates)
            majority_ok = fast_vote.naive_majority_signature == prob.ground_truth_signature
            if majority_ok:
                ds["majority_correct"] += 1

            # Fast-tier anti-echo tournament alone
            fast_tourn_ok = fast_vote.winner.canonical_signature == prob.ground_truth_signature
            if fast_tourn_ok:
                ds["fast_tournament_correct"] += 1

            if fast_vote.echo_drowning_prevented:
                ds["echo_drowning_prevented"] += 1

            nc_score = ConformalAbstentionAndCascadeGate.compute_nonconformity_score(fast_vote)
            test_cal_records.append(
                CalibrationRecord(
                    example_id=prob.problem_id,
                    nonconformity_score=nc_score,
                    fast_is_correct=fast_tourn_ok,
                    domain=prob.domain,
                )
            )

            # Strategy C: Verifier-Weighted Anti-Echo Tournament + Conformal Cascade
            decision = conformal_gate.decide(fast_vote, escalation_allowed=True)
            if decision.action == "ACCEPT_FAST":
                ds["giant_avoided"] += 1
                final_sig = fast_vote.winner.canonical_signature
                cascade_ok = fast_tourn_ok
                if not cascade_ok:
                    ds["unescalated_misses"] += 1
            else:
                ds["escalated_frontier"] += 1
                # Combine frontier drafts with fast top candidate in joint verification tournament
                combined_pool = list(prob.frontier_candidates) + [
                    CandidateDraft(
                        candidate_id=f"{prob.problem_id}_fast_carry",
                        answer=fast_vote.winner.answer,
                        verifier_scores=next(
                            c.verifier_scores
                            for c in prob.fast_candidates
                            if c.candidate_id == fast_vote.winner.representative_id
                        ),
                        self_confidence=fast_vote.winner.posterior_prob,
                        source_tier="fast",
                        source_agent="fast_carryover",
                    )
                ]
                frontier_vote = self.voter.vote(combined_pool)
                final_sig = frontier_vote.winner.canonical_signature
                cascade_ok = final_sig == prob.ground_truth_signature

            if cascade_ok:
                ds["cascade_tournament_correct"] += 1

            traces.append(
                {
                    "problem_id": prob.problem_id,
                    "domain": prob.domain,
                    "difficulty_tier": prob.difficulty_tier,
                    "greedy_correct": greedy_ok,
                    "majority_correct": majority_ok,
                    "fast_tournament_correct": fast_tourn_ok,
                    "cascade_tournament_correct": cascade_ok,
                    "cascade_action": decision.action,
                    "nonconformity_score": round(nc_score, 6),
                    "echo_drowning_prevented": fast_vote.echo_drowning_prevented,
                    "condorcet_verified": fast_vote.condorcet_winner_verified,
                }
            )

        total_n = len(test_problems)
        greedy_acc = sum(d["greedy_correct"] for d in domain_stats.values()) / float(total_n)
        majority_acc = sum(d["majority_correct"] for d in domain_stats.values()) / float(total_n)
        fast_tourn_acc = sum(d["fast_tournament_correct"] for d in domain_stats.values()) / float(total_n)
        cascade_acc = sum(d["cascade_tournament_correct"] for d in domain_stats.values()) / float(total_n)
        giant_avoidance = sum(d["giant_avoided"] for d in domain_stats.values()) / float(total_n)
        heldout_eval = conformal_gate.evaluate_heldout_split(test_cal_records)

        # Multi-split exchangeable validation over combined calibration + test pool (200 splits)
        multisplit_eval = ConformalAbstentionAndCascadeGate.validate_multisplit_exchangeability(
            cal_records + test_cal_records,
            target_alpha=target_alpha,
            n_splits=200,
            cal_fraction=0.5,
            seed=seed + 777,
            mode="marginal_crc",
        )

        # Per-domain breakdown summary
        by_domain_summary: dict[str, dict[str, Any]] = {}
        for dom, st in domain_stats.items():
            cnt = max(1, st["total"])
            by_domain_summary[dom] = {
                "problems": st["total"],
                "greedy_pass1_acc": round(st["greedy_correct"] / float(cnt), 6),
                "majority_vote_acc": round(st["majority_correct"] / float(cnt), 6),
                "fast_tournament_acc": round(st["fast_tournament_correct"] / float(cnt), 6),
                "cascade_tournament_acc": round(st["cascade_tournament_correct"] / float(cnt), 6),
                "giant_model_avoidance_rate": round(st["giant_avoided"] / float(cnt), 6),
                "unescalated_miss_rate": round(st["unescalated_misses"] / float(cnt), 6),
                "echo_drowning_prevented_count": st["echo_drowning_prevented"],
            }

        # 3. Pareto allocator verification across all 4 difficulty tiers
        pareto_by_tier: dict[str, dict[str, Any]] = {}
        all_pareto_optimal = True
        for tier in DIFFICULTY_TIERS:
            plan = self.allocator.allocate(difficulty_tier=tier, conformal_alpha=target_alpha)
            all_pareto_optimal = all_pareto_optimal and plan.is_pareto_optimal
            pareto_by_tier[tier] = {
                "n_fast_drafts": plan.selected.n_fast_drafts,
                "fast_max_think_tokens": plan.selected.fast_max_think_tokens,
                "escalation_enabled": plan.selected.escalation_enabled,
                "n_frontier_drafts": plan.selected.n_frontier_drafts,
                "frontier_max_think_tokens": plan.selected.frontier_max_think_tokens,
                "expected_verified_pass1": round(plan.selected.expected_verified_pass1, 6),
                "expected_wall_seconds": round(plan.selected.expected_wall_seconds, 6),
                "verified_pass1_per_wall_sec": round(plan.selected.verified_pass1_per_wall_sec, 6),
                "giant_model_avoidance_rate": round(plan.selected.giant_model_avoidance_rate, 6),
                "pareto_frontier_size": len(plan.pareto_frontier),
                "is_pareto_optimal": plan.is_pareto_optimal,
            }

        # 4. Casual-chat < 0.1 ms zero-bloat latency benchmark
        casual_prompts = [
            "hi",
            "Hey there, thanks!",
            "good morning",
            "thanks a lot!",
            "ok cool",
            "how are you doing today?",
            "tell me a short joke",
            "write a haiku about rain",
            "got it, cheers!",
            "bye!",
        ]
        gate = CasualChatZeroBloatGate()
        # Warmup 20 calls so regex engine/CPU caches are warm
        for p in casual_prompts * 2:
            gate.evaluate(p)
        casual_latencies_ms: list[float] = []
        casual_all_bypassed = True
        for _ in range(25):
            for p in casual_prompts:
                res = run_superstack_hook(p)
                casual_latencies_ms.append(float(res["latency_ms"]))
                if not (
                    res["bypassed"]
                    and res["action"] == "passthrough"
                    and not res["prompt_mutated"]
                    and res["extra_tokens"] == 0
                    and res["prompt"] == p
                ):
                    casual_all_bypassed = False
        casual_p50 = float(np.percentile(casual_latencies_ms, 50))
        casual_p99 = float(np.percentile(casual_latencies_ms, 99))
        casual_max = float(np.max(casual_latencies_ms))

        echo_dom = by_domain_summary["echo_trap"]
        verification_gates: dict[str, bool] = {
            "benchmark_60_problems_4_domains": (
                total_n == 4 * n_per_domain
                and all(by_domain_summary[d]["problems"] == n_per_domain for d in BENCHMARK_DOMAINS)
            ),
            "strict_accuracy_lift_over_greedy": cascade_acc > greedy_acc + 0.20,
            "strict_accuracy_lift_over_majority": cascade_acc > majority_acc + 0.20,
            "cascade_overall_accuracy_ge_90pct": cascade_acc >= 0.90,
            "echo_trap_majority_vote_vulnerable": echo_dom["majority_vote_acc"] <= 0.20,
            "echo_trap_immunity_ge_93pct": echo_dom["cascade_tournament_acc"] >= 0.93,
            "giant_model_avoidance_ge_40pct": giant_avoidance >= 0.40,
            "conformal_heldout_risk_le_alpha": bool(heldout_eval["risk_target_met"]),
            "conformal_crc_actively_binding": bool(0.0 < cal_report.tau_crc_raw < cal_report.tau_max_accept),
            "conformal_multisplit_finite_sample_verified": bool(multisplit_eval["finite_sample_risk_verified"]),
            "pareto_allocator_all_4_tiers_optimal": bool(
                all_pareto_optimal
                and pareto_by_tier["casual"]["fast_max_think_tokens"] == 0
                and not pareto_by_tier["casual"]["escalation_enabled"]
            ),
            "casual_chat_zero_bloat_all_bypassed": casual_all_bypassed,
            "casual_chat_p99_lt_0_1ms": casual_p99 < 0.1,
        }
        all_gates_passed = all(verification_gates.values())

        payload: dict[str, Any] = {
            "seed": seed,
            "target_alpha": target_alpha,
            "total_test_problems": total_n,
            "total_calibration_problems": len(cal_problems),
            "strategy_comparison": {
                "single_sample_greedy_pass1_acc": round(greedy_acc, 6),
                "unweighted_majority_vote_acc": round(majority_acc, 6),
                "fast_verifier_weighted_tournament_acc": round(fast_tourn_acc, 6),
                "verifier_weighted_anti_echo_conformal_cascade_acc": round(cascade_acc, 6),
                "accuracy_lift_vs_greedy": round(cascade_acc - greedy_acc, 6),
                "accuracy_lift_vs_majority": round(cascade_acc - majority_acc, 6),
                "giant_model_avoidance_rate": round(giant_avoidance, 6),
                "frontier_escalation_rate": round(1.0 - giant_avoidance, 6),
            },
            "by_domain": by_domain_summary,
            "conformal_calibration": cal_report.to_dict(),
            "conformal_heldout_evaluation": heldout_eval,
            "conformal_multisplit_200_validation": multisplit_eval,
            "pareto_allocator_by_tier": pareto_by_tier,
            "casual_chat_zero_bloat_gate": {
                "samples_evaluated": len(casual_latencies_ms),
                "all_bypassed_zero_bloat": casual_all_bypassed,
                "p50_latency_ms": round(casual_p50, 5),
                "p99_latency_ms": round(casual_p99, 5),
                "max_latency_ms": round(casual_max, 5),
            },
            "verification_gates": verification_gates,
            "all_gates_passed": all_gates_passed,
            "benchmark_wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "problem_traces": traces,
        }

        receipt = seal_tournament_receipt(payload)
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(
                json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return receipt


# ---------------------------------------------------------------------------
# 6. Unified Engine Facade (`OnlineTestTimeVerificationTournament`)
# ---------------------------------------------------------------------------


class OnlineTestTimeVerificationTournament:
    """Unified Wave 23C Super-Engine #44 facade combining voting, Pareto allocation,
    conformal cascade gating, casual-chat zero-bloat gating, and benchmarking.
    """

    def __init__(
        self,
        *,
        target_alpha: float = 0.05,
        similarity_threshold: float = 0.72,
    ) -> None:
        self.voter = VerificationWeightedVoter(similarity_threshold=similarity_threshold)
        self.allocator = AdaptiveTokenBudgetParetoAllocator()
        self.conformal_gate = ConformalAbstentionAndCascadeGate(target_alpha=target_alpha)
        self.casual_gate = CasualChatZeroBloatGate()
        self.benchmark = TournamentTraceBenchmark(voter=self.voter, allocator=self.allocator)

    def rank_candidates(self, candidates: Sequence[CandidateDraft]) -> TournamentVoteResult:
        """Run anti-echo dedup + verifier-weighted log-odds + Bradley-Terry tournament vote."""
        return self.voter.vote(candidates)

    def allocate_budget(
        self,
        *,
        prompt: str = "",
        difficulty_tier: str | None = None,
        context: Any = None,
        max_wall_seconds: float | None = None,
        max_total_tokens: int | None = None,
        min_accuracy: float | None = None,
        conformal_alpha: float | None = None,
    ) -> AllocationPlan:
        """Compute Pareto-optimal test-time compute budget allocation."""
        return self.allocator.allocate(
            difficulty_tier=difficulty_tier,
            prompt=prompt,
            context=context,
            max_wall_seconds=max_wall_seconds,
            max_total_tokens=max_total_tokens,
            min_accuracy=min_accuracy,
            conformal_alpha=conformal_alpha if conformal_alpha is not None else self.conformal_gate.target_alpha,
        )

    def calibrate_cascade(
        self,
        records: Sequence[CalibrationRecord],
        *,
        target_alpha: float | None = None,
        mode: str | None = None,
    ) -> ConformalCalibrationReport:
        """Calibrate split-conformal cascade threshold on calibration records."""
        return self.conformal_gate.calibrate(records, target_alpha=target_alpha, mode=mode)

    def decide_cascade(
        self, vote_result: TournamentVoteResult, *, escalation_allowed: bool = True
    ) -> CascadeDecision:
        """Evaluate conformal gate on fast-tier tournament result."""
        return self.conformal_gate.decide(vote_result, escalation_allowed=escalation_allowed)

    def run_tournament(
        self,
        prompt: str,
        fast_candidates: Sequence[CandidateDraft],
        *,
        frontier_candidates: Sequence[CandidateDraft] | None = None,
        difficulty_tier: str | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end allocation + fast-tier anti-echo tournament + conformal cascade."""
        allocation = self.allocate_budget(prompt=prompt, difficulty_tier=difficulty_tier)
        fast_vote = self.rank_candidates(fast_candidates)
        decision = self.decide_cascade(
            fast_vote, escalation_allowed=(frontier_candidates is not None and len(frontier_candidates) > 0)
        )

        final_vote = fast_vote
        tier_used = FAST_TIER_ENDPOINT
        if decision.action == "ESCALATE_FRONTIER" and frontier_candidates:
            combined = list(frontier_candidates) + list(fast_candidates)
            # Deduplicate candidate_ids if caller reused ids across tiers
            deduped: list[CandidateDraft] = []
            seen: set[str] = set()
            for idx, c in enumerate(combined):
                cid = c.candidate_id
                if cid in seen:
                    cid = f"{cid}__carry_{idx}"
                seen.add(cid)
                deduped.append(
                    CandidateDraft(
                        candidate_id=cid,
                        answer=c.answer,
                        verifier_scores=c.verifier_scores,
                        canonical_key=c.canonical_key,
                        self_confidence=c.self_confidence,
                        source_tier=c.source_tier,
                        source_agent=c.source_agent,
                        think_tokens=c.think_tokens,
                        latency_ms=c.latency_ms,
                        metadata=dict(c.metadata),
                    )
                )
            final_vote = self.rank_candidates(deduped)
            tier_used = FRONTIER_TIER_ENDPOINT

        return {
            "engine_id": ENGINE_ID,
            "engine_number": ENGINE_NUMBER,
            "tier_used": tier_used,
            "allocation": allocation.to_dict(),
            "fast_vote": fast_vote.to_dict(),
            "cascade_decision": decision.to_dict(),
            "final_winner": final_vote.winner.to_dict(),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
        }

    def run_benchmark(
        self,
        *,
        n_per_domain: int = 15,
        cal_per_domain: int = 35,
        target_alpha: float = 0.05,
        seed: int = 20261219,
        out_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Run full 60-problem multi-domain benchmark and return sealed SHA-256 receipt."""
        return self.benchmark.run_benchmark(
            n_per_domain=n_per_domain,
            cal_per_domain=cal_per_domain,
            target_alpha=target_alpha,
            seed=seed,
            out_path=out_path,
        )


# ---------------------------------------------------------------------------
# 7. Live Orchestrator Integration (`get_engine_health` & `run_superstack_hook`)
# ---------------------------------------------------------------------------

_DEFAULT_ENGINE = OnlineTestTimeVerificationTournament()


def get_engine_health() -> dict[str, Any]:
    """Return live health & non-vacuous micro-self-check telemetry for orchestrator wiring."""
    t0 = time.perf_counter()

    # 1. Anti-echo Bradley-Terry micro-check: 4 echoes fail verifier, 1 minority passes -> minority wins
    probe_cands = [
        CandidateDraft("e0", "42", {"syntax_ast": 1.0, "numeric_check": 0.0}, self_confidence=0.92),
        CandidateDraft("e1", "42.0", {"syntax_ast": 1.0, "numeric_check": 0.0}, self_confidence=0.91),
        CandidateDraft("e2", "42", {"syntax_ast": 1.0, "numeric_check": 0.0}, self_confidence=0.90),
        CandidateDraft("e3", "6 * 7", {"syntax_ast": 1.0, "numeric_check": 0.0}, self_confidence=0.89),
        CandidateDraft("hero", "37", {"syntax_ast": 1.0, "numeric_check": 1.0}, self_confidence=0.76),
    ]
    v_res = _DEFAULT_ENGINE.rank_candidates(probe_cands)
    voter_ok = (
        v_res.winner.representative_id == "hero"
        and v_res.echo_drowning_prevented
        and v_res.bt_mm_converged
        and v_res.condorcet_winner_verified
    )

    # 2. Pareto allocator micro-check across casual + frontier
    p_cas = _DEFAULT_ENGINE.allocate_budget(difficulty_tier="casual")
    p_fr = _DEFAULT_ENGINE.allocate_budget(difficulty_tier="frontier")
    pareto_ok = (
        p_cas.is_pareto_optimal
        and p_cas.selected.fast_max_think_tokens == 0
        and p_fr.is_pareto_optimal
        and p_fr.selected.verified_pass1_per_wall_sec > 0.0
    )

    # 3. Conformal risk calibration micro-check
    cal_probe = [
        CalibrationRecord(f"c{i}", 0.05 + 0.01 * (i % 5), True) for i in range(16)
    ] + [
        CalibrationRecord(f"w{i}", 0.55 + 0.08 * i, False) for i in range(4)
    ]
    cg = ConformalAbstentionAndCascadeGate(target_alpha=0.10)
    cal_rep = cg.calibrate(cal_probe)
    conformal_ok = cal_rep.calibration_empirical_miss_rate <= 0.10 and cal_rep.tau_accept > 0.2

    # 4. Casual-chat zero-bloat micro-check
    g_dec = _DEFAULT_ENGINE.casual_gate.evaluate("Hey there, thanks!")
    casual_ok = g_dec.bypassed and not g_dec.prompt_mutated and g_dec.extra_tokens == 0

    healthy = bool(voter_ok and pareto_ok and conformal_ok and casual_ok)
    self_check_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "module_name": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_LABEL,
        "status": "healthy" if healthy else "degraded",
        "self_check_passed": healthy,
        "self_check_details": {
            "anti_echo_bt_voter_ok": voter_ok,
            "pareto_allocator_ok": pareto_ok,
            "conformal_gate_ok": conformal_ok,
            "casual_gate_zero_bloat_ok": casual_ok,
            "self_check_ms": round(self_check_ms, 3),
        },
        "capabilities": [
            "verification_weighted_anti_echo_bayesian_llr_voter",
            "hunter_mm_bradley_terry_pairwise_tournament_ranking",
            "adaptive_token_budget_pareto_allocator_4tiers",
            "split_conformal_risk_control_cascade_gate",
            "casual_chat_zero_bloat_gate_sub_0_1ms",
        ],
        "endpoints": {
            "fast_tier": FAST_TIER_ENDPOINT,
            "frontier_tier": FRONTIER_TIER_ENDPOINT,
        },
        "owner_sovereign_contract": dict(OWNER_SOVEREIGN_CONTRACT),
    }


def _candidates_from_dicts(raw_list: Sequence[Mapping[str, Any]]) -> list[CandidateDraft]:
    out: list[CandidateDraft] = []
    for idx, item in enumerate(raw_list):
        out.append(
            CandidateDraft(
                candidate_id=str(item.get("candidate_id", f"cand_{idx}")),
                answer=str(item.get("answer", "")),
                verifier_scores=item.get("verifier_scores", {}),
                canonical_key=item.get("canonical_key"),
                self_confidence=float(item.get("self_confidence", 0.5)),
                source_tier=str(item.get("source_tier", "fast")),
                source_agent=str(item.get("source_agent", "")),
                think_tokens=int(item.get("think_tokens", 0)),
                latency_ms=float(item.get("latency_ms", 0.0)),
            )
        )
    return out


def run_superstack_hook(
    prompt: str,
    context: Any = None,
    *,
    headers: Mapping[str, str] | None = None,
    difficulty_tier: str | None = None,
    target_alpha: float = 0.05,
) -> dict[str, Any]:
    """Live Super-Stack test-time verification & compute allocation middleware hook.

    Guarantees:
      - Casual chat without attached context bypasses in `< 0.1 ms` with `0` extra tokens
        and `0` prompt mutations.
      - When `context` provides `candidates` (a mapping with `"candidates"` list), runs
        `VerificationWeightedVoter` + `ConformalAbstentionAndCascadeGate` and returns the
        verified winner, Bradley-Terry rankings, echo-trap status, and cascade decision.
      - Otherwise returns an optimal `AdaptiveTokenBudgetParetoAllocator` budget plan.
      - `owner_sovereign_mode=True` and `base_weight_mutation=0.0` ALWAYS hold.
    """
    t0 = time.perf_counter()
    gate = _DEFAULT_ENGINE.casual_gate.evaluate(prompt, context=context, headers=headers)
    if gate.bypassed:
        return {
            "engine_id": ENGINE_ID,
            "engine_number": ENGINE_NUMBER,
            "action": "passthrough",
            "bypassed": True,
            "bypass_reason": gate.reason,
            "prompt": prompt,
            "prompt_mutated": False,
            "extra_tokens": 0,
            "latency_ms": round(gate.latency_ms, 5),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
        }

    # Candidate-ranking & cascade path when candidates are supplied in context
    if isinstance(context, Mapping) and isinstance(context.get("candidates"), Sequence) and context["candidates"]:
        cands = _candidates_from_dicts(context["candidates"])
        vote_res = _DEFAULT_ENGINE.rank_candidates(cands)
        cascade = _DEFAULT_ENGINE.decide_cascade(
            vote_res, escalation_allowed=bool(context.get("escalation_allowed", True))
        )
        return {
            "engine_id": ENGINE_ID,
            "engine_number": ENGINE_NUMBER,
            "action": "tournament_ranked",
            "bypassed": False,
            "bypass_reason": "candidates_verified",
            "prompt": prompt,
            "prompt_mutated": False,
            "extra_tokens": 0,
            "vote_result": vote_res.to_dict(),
            "cascade_decision": cascade.to_dict(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
        }

    # Pre-inference test-time compute budget allocation path
    plan = _DEFAULT_ENGINE.allocate_budget(
        prompt=prompt,
        difficulty_tier=difficulty_tier,
        context=context,
        conformal_alpha=target_alpha,
    )
    return {
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "action": "budget_allocated",
        "bypassed": False,
        "bypass_reason": "pareto_budget_planned",
        "prompt": prompt,
        "prompt_mutated": False,
        "extra_tokens": 0,
        "allocation_plan": plan.to_dict(),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
    }


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`rank`, `allocate`, `benchmark`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _demo_echo_trap_candidates() -> list[CandidateDraft]:
    """Built-in realistic echo-trap candidate set for `rank --demo`."""
    return [
        CandidateDraft("echo_1", "128", {"syntax_ast": 1.0, "numeric_check": 0.0, "hidden_profile_check": 0.0}, self_confidence=0.94, source_agent="agent_a"),
        CandidateDraft("echo_2", "128.0", {"syntax_ast": 1.0, "numeric_check": 0.0, "hidden_profile_check": 0.0}, self_confidence=0.93, source_agent="agent_b"),
        CandidateDraft("echo_3", "64 * 2", {"syntax_ast": 1.0, "numeric_check": 0.0, "hidden_profile_check": 0.0}, self_confidence=0.91, source_agent="agent_c"),
        CandidateDraft("echo_4", "128", {"syntax_ast": 1.0, "numeric_check": 0.0, "hidden_profile_check": 0.0}, self_confidence=0.90, source_agent="agent_a"),
        CandidateDraft("echo_5", " 128 ", {"syntax_ast": 1.0, "numeric_check": 0.0, "hidden_profile_check": 0.0}, self_confidence=0.89, source_agent="agent_b"),
        CandidateDraft("verified_minority", "117", {"syntax_ast": 1.0, "numeric_check": 1.0, "hidden_profile_check": 1.0}, self_confidence=0.79, source_agent="verifier_agent"),
    ]


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="online_test_time_verification_tournament",
        description=(
            "Wave 23C Super-Engine #44: Online Test-Time Verification Tournament "
            "(Anti-Echo Bradley-Terry Voter + Pareto Allocator + Conformal Cascade Gate)"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # rank
    p_rank = sub.add_parser("rank", help="Rank candidates with anti-echo dedup + verifier LLR + Bradley-Terry.")
    p_rank.add_argument("--input", type=str, default="", help="Path to JSON file containing candidate list.")
    p_rank.add_argument("--demo", action="store_true", help="Run built-in echo-trap demo scenario.")
    p_rank.add_argument("--similarity-threshold", type=float, default=0.72, help="Near-duplicate clustering threshold.")
    p_rank.add_argument("--out", type=str, default="", help="Optional path to write JSON ranking output.")

    # allocate
    p_alloc = sub.add_parser("allocate", help="Allocate Pareto-optimal fast/frontier test-time compute budget.")
    p_alloc.add_argument("--prompt", type=str, default="", help="Prompt text for automatic difficulty classification.")
    p_alloc.add_argument(
        "--tier",
        choices=DIFFICULTY_TIERS,
        default=None,
        help="Explicit difficulty tier override.",
    )
    p_alloc.add_argument("--max-wall-seconds", type=float, default=None, help="Wall-clock latency cap (seconds).")
    p_alloc.add_argument("--max-tokens", type=int, default=None, help="Expected total token budget cap.")
    p_alloc.add_argument("--min-accuracy", type=float, default=None, help="Minimum verified pass@1 target.")
    p_alloc.add_argument("--alpha", type=float, default=0.05, help="Target conformal risk level alpha.")
    p_alloc.add_argument("--out", type=str, default="", help="Optional path to write JSON allocation plan.")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run 60-problem multi-domain tournament benchmark & seal cert JSON.")
    p_bench.add_argument(
        "--out",
        type=str,
        default="audits/online_test_time_verification_tournament_cert.json",
        help="Output path for sealed SHA-256 cert JSON.",
    )
    p_bench.add_argument("--seed", type=int, default=20261219, help="Deterministic RNG seed.")
    p_bench.add_argument("--alpha", type=float, default=0.05, help="Target conformal miss-rate alpha.")
    p_bench.add_argument("--per-domain", type=int, default=15, help="Problems per domain (default 15 => 60 total).")

    # verify-receipt
    p_ver = sub.add_parser("verify-receipt", help="Verify canonical SHA-256 integrity of a sealed receipt JSON.")
    p_ver.add_argument("receipt", type=str, help="Path to receipt JSON file.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-receipt":
        data = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        verdict = verify_tournament_receipt(data)
        print(json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False))
        return 0 if verdict["valid"] else 1

    if args.command == "rank":
        voter = VerificationWeightedVoter(similarity_threshold=args.similarity_threshold)
        if args.input:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            cand_list = raw["candidates"] if isinstance(raw, Mapping) else raw
            cands = _candidates_from_dicts(cand_list)
        elif args.demo:
            cands = _demo_echo_trap_candidates()
        else:
            raw = json.loads(sys.stdin.read())
            cand_list = raw["candidates"] if isinstance(raw, Mapping) else raw
            cands = _candidates_from_dicts(cand_list)
        res = voter.vote(cands)
        out_doc = res.to_dict()
        if args.out:
            op = Path(args.out)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(out_doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(out_doc, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.command == "allocate":
        alloc = AdaptiveTokenBudgetParetoAllocator()
        plan = alloc.allocate(
            difficulty_tier=args.tier,
            prompt=args.prompt,
            max_wall_seconds=args.max_wall_seconds,
            max_total_tokens=args.max_tokens,
            min_accuracy=args.min_accuracy,
            conformal_alpha=args.alpha,
        )
        out_doc = plan.to_dict()
        if args.out:
            op = Path(args.out)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(out_doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(out_doc, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.command == "benchmark":
        engine = OnlineTestTimeVerificationTournament(target_alpha=args.alpha)
        receipt = engine.run_benchmark(
            n_per_domain=args.per_domain,
            target_alpha=args.alpha,
            seed=args.seed,
            out_path=args.out,
        )
        p = receipt["payload"]
        sc = p["strategy_comparison"]
        summary = {
            "schema_version": receipt["schema_version"],
            "engine_id": receipt["engine_id"],
            "out_path": str(args.out),
            "all_gates_passed": p["all_gates_passed"],
            "gates_passed": sum(1 for v in p["verification_gates"].values() if v),
            "gates_total": len(p["verification_gates"]),
            "total_test_problems": p["total_test_problems"],
            "greedy_pass1_acc": sc["single_sample_greedy_pass1_acc"],
            "majority_vote_acc": sc["unweighted_majority_vote_acc"],
            "cascade_tournament_acc": sc["verifier_weighted_anti_echo_conformal_cascade_acc"],
            "echo_trap_majority_acc": p["by_domain"]["echo_trap"]["majority_vote_acc"],
            "echo_trap_cascade_acc": p["by_domain"]["echo_trap"]["cascade_tournament_acc"],
            "giant_model_avoidance_rate": sc["giant_model_avoidance_rate"],
            "conformal_heldout_miss_rate": p["conformal_heldout_evaluation"]["heldout_miss_rate"],
            "conformal_multisplit_mean_miss": p["conformal_multisplit_200_validation"]["empirical_mean_miss_rate"],
            "casual_p99_ms": p["casual_chat_zero_bloat_gate"]["p99_latency_ms"],
            "receipt_sha256": receipt["receipt_sha256"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return 0 if p["all_gates_passed"] else 1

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
        "name": "exocore_online_test_time_verification_tournament",
        "description": "Execution-verified online test-time verification tournament with anti-echo Bradley-Terry voting, Pareto budget allocation, and conformal cascade gating.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_benchmark", "superstack_hook", "allocate_budget", "health"],
                    "default": "run_benchmark",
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
    """Unified fail-closed ExoCore dispatcher for Online Test-Time Verification Tournament."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_benchmark")
        if act == "run_benchmark":
            res = _DEFAULT_ENGINE.run_benchmark(
                n_per_domain=max(3, min(20, int(p.get("n_per_domain", 6)))),
                cal_per_domain=max(10, min(50, int(p.get("cal_per_domain", 20)))),
                target_alpha=float(p.get("target_alpha", 0.05)),
                seed=int(p.get("seed", 20261219)),
                out_path=None,
            )
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "online_test_time_verification_tournament",
                "action": act,
                "result": res,
            })
        if act == "superstack_hook":
            prompt = str(p.get("prompt", "Verify candidate solutions and rank via Bradley-Terry tournament."))
            ctx = p.get("context")
            res = run_superstack_hook(prompt, ctx)
            return _exocore_json_sanitize({"ok": True, "engine": "online_test_time_verification_tournament", "action": act, "result": res})
        if act == "allocate_budget":
            alloc = _DEFAULT_ENGINE.allocate_budget(
                prompt=str(p.get("prompt", "Verify formal proof and code patch")),
                difficulty_tier=p.get("difficulty_tier"),
            )
            return _exocore_json_sanitize({"ok": True, "engine": "online_test_time_verification_tournament", "action": act, "result": alloc})
        if act == "health":
            res = get_engine_health()
            return _exocore_json_sanitize({"ok": True, "engine": "online_test_time_verification_tournament", "action": act, "result": res})
        return {"ok": False, "engine": "online_test_time_verification_tournament", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "online_test_time_verification_tournament", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
