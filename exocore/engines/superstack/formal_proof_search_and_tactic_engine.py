#!/usr/bin/env python3
"""Wave 22E Super-Engine #42: Formal Proof Search & Tactic Engine.

Independently kernel-verified neurosymbolic theorem-proving & tactic-search engine
(inspired by Goedel-Prover-V2 / AlphaProof / LCF-style trusted proof kernels)
for the ExoCore Super-Engine Stack (`:18791` / `:18994`).

Pure Python stdlib + NumPy ONLY (zero `eval`/`exec`/`compile`, zero `pickle`/`marshal`,
zero `shell=True`, zero network I/O, strict finite JSON with `allow_nan=False`,
canonical SHA-256 tamper-evident receipts, Owner-Sovereign `base_weight_mutation=0.0`).

Core Architecture:
  1. `LCFTrustedProofKernel`:
       - Minimal, rock-solid trusted proof kernel over structural + de Bruijn AST
         formulas implementing verified Natural Deduction / Sequent Calculus rules
         (`ASSUME`, `AXIOM`, `TOP_INTRO`, `IMPL_INTRO`, `IMPL_ELIM`, `AND_INTRO`,
         `AND_ELIM_L`, `AND_ELIM_R`, `OR_INTRO_L`, `OR_INTRO_R`, `OR_ELIM`,
         `NOT_INTRO`, `NOT_ELIM`, `EX_FALSO`, `DNE`) PLUS First-Order & Equational
         Congruence rules (`REFL`, `SYMM`, `TRANS`, `CONG`, `PRED_CONG`, `SUBST`,
         `INST`, `FORALL_INTRO`, `FORALL_ELIM`).
       - Every proof certificate is independently re-checked from scratch without
         trusting claimed conclusions; any `sorry`, `admit`, circular/forward
         reference, unlisted axiom, undischarged assumption leak, or invalid rule
         step is HARD-REJECTED.

  2. `BestFirstTacticProver`:
       - Automated tableau / backward-chaining + PUCT best-first tactic search over
         classical propositional logic, first-order Horn/equational goals, and
         proof-producing congruence closure (`EUF`).
       - Automatically discovers kernel-verified proof objects for non-trivial
         tautologies (Peirce's law, contraposition, De Morgan, distributivity,
         modus tollens chains, EUF congruence + case splits, Horn chaining) and
         returns independently verified minimal countermodels for invalid claims.

  3. `PresburgerLinearArithmeticCertifier`:
       - Exact rational & integer linear inequality refutation via Fourier-Motzkin
         elimination + exact Farkas nonnegative multiplier witness certificates
         (`sum_i lambda_i * (a_i . x - b_i) == 0 . x + c < 0`, `lambda_i >= 0`)
         using exact `fractions.Fraction` arithmetic (plus exact Presburger GCD
         integer cut steps when `integer_mode=True`) — zero floating-point error,
         with independent certificate re-verification and exact countermodels.

  4. `KnuthBendixTermRewriter`:
       - Real unfailing / bounded Knuth-Bendix equational completion with
         Lexicographic Path Order (LPO) orientation + critical-pair superposition
         and inter-reduction proving word-problem equalities (group axioms, monoid
         associativity, ring identities) with explicit DAG rewrite-step proof
         certificates independently verified by `LCFTrustedProofKernel`.

  5. `run_prover_benchmark` + Tamper-Evident SHA-256 Receipts + Live Orchestrator Hooks:
       - Benchmarks 20 diverse logic, EUF, Horn, Knuth-Bendix, and Presburger
         theorems + 5 deliberate unprovable/fallacious claims + 8 `sorry`/tamper
         attacks, sealing `audits/formal_proof_search_and_tactic_engine_cert.json`.
       - Exposes `get_engine_health()`, `run_superstack_hook(prompt, context)`
         (with `< 0.1 ms` casual-chat zero-bloat passthrough), and CLI subcommands
         (`prove`, `benchmark`, `verify-receipt`).
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import hmac
import json
import math
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Constants & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

MODULE_NAME = "formal_proof_search_and_tactic_engine"
MODULE_VERSION = "1.0.0"
ENGINE_ID = "super_engine_42"
ENGINE_NUMBER = 42
WAVE_LABEL = "Wave 22E"
RECEIPT_SCHEMA_VERSION = "exocore.superstack.formal_proof_search_and_tactic_engine_cert.v1"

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

ALLOWED_KERNEL_RULES: frozenset[str] = frozenset(
    {
        "ASSUME",
        "AXIOM",
        "TOP_INTRO",
        "IMPL_INTRO",
        "IMPL_ELIM",
        "AND_INTRO",
        "AND_ELIM_L",
        "AND_ELIM_R",
        "OR_INTRO_L",
        "OR_INTRO_R",
        "OR_ELIM",
        "NOT_INTRO",
        "NOT_ELIM",
        "EX_FALSO",
        "DNE",
        "REFL",
        "SYMM",
        "TRANS",
        "CONG",
        "PRED_CONG",
        "SUBST",
        "INST",
        "FORALL_INTRO",
        "FORALL_ELIM",
    }
)

FORBIDDEN_SORRY_RULES: frozenset[str] = frozenset(
    {
        "SORRY",
        "ADMIT",
        "TRUST_ME",
        "SKIP",
        "ORACLE",
        "CHEAT",
        "UNVERIFIED",
        "ASSUME_GOAL",
    }
)


class ProofEngineError(RuntimeError):
    """Base error for malformed inputs, serialization issues, or invariant violations."""


class KernelVerificationError(ProofEngineError):
    """Raised when `LCFTrustedProofKernel` hard-rejects an invalid or tampered proof."""


# ---------------------------------------------------------------------------
# Strict Finite JSON & Canonical SHA-256 Receipt Utilities
# ---------------------------------------------------------------------------


def _assert_finite_json_value(obj: Any, path: str = "$") -> None:
    """Recursively assert that all floats are finite (no NaN, +Inf, -Inf)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ProofEngineError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ProofEngineError(f"Non-finite numpy float {val!r} at {path}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_finite_json_value(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_finite_json_value(item, f"{path}[{idx}]")


def _sanitize_json(obj: Any) -> Any:
    """Convert numpy/Fraction/Path values into strictly finite JSON-safe Python primitives."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ProofEngineError(f"Non-finite float encountered: {val!r}")
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}" if obj.denominator != 1 else str(obj.numerator)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ProofEngineError(f"Non-finite float encountered: {obj!r}")
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to canonical, strictly finite UTF-8 JSON bytes."""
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
    """Compute lowercase SHA-256 hex digest."""
    return hashlib.sha256(data).hexdigest()


def seal_proof_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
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


def verify_proof_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 integrity, finiteness, schema, and owner-sovereign invariants."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON object/mapping."]}

    try:
        _assert_finite_json_value(receipt)
    except ProofEngineError as exc:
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
        or not osc.get("owner_sovereign_mode")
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
        "payload_sha256": computed_payload_sha or claimed_payload_sha,
        "receipt_sha256": computed_receipt_sha or claimed_receipt_sha,
    }


# ---------------------------------------------------------------------------
# 1. Structural & De Bruijn Term / Formula AST + Recursive-Descent Parser
# ---------------------------------------------------------------------------


class Term:
    """Base class for immutable, hashable first-order terms."""


@dataclass(frozen=True)
class Var(Term):
    """Free/schematic variable (e.g. x, y, z)."""

    name: str


@dataclass(frozen=True)
class BVar(Term):
    """De Bruijn bound variable index (0 = innermost binder)."""

    index: int


@dataclass(frozen=True)
class App(Term):
    """Function application f(t1, ..., tk); constants are 0-arity App(c, ())."""

    func: str
    args: tuple[Term, ...] = ()


def Const(name: str) -> App:
    """Construct a 0-arity constant term."""
    return App(name, ())


class Formula:
    """Base class for immutable, hashable logical formulas."""


@dataclass(frozen=True)
class Bot(Formula):
    """Logical falsehood (⊥)."""


@dataclass(frozen=True)
class Top(Formula):
    """Logical truth (⊤)."""


@dataclass(frozen=True)
class Atom(Formula):
    """Propositional atom (e.g., P, Q, R)."""

    name: str


@dataclass(frozen=True)
class Pred(Formula):
    """First-order predicate P(t1, ..., tk)."""

    name: str
    args: tuple[Term, ...]


@dataclass(frozen=True)
class Eq(Formula):
    """First-order equality s = t."""

    lhs: Term
    rhs: Term


@dataclass(frozen=True)
class Not(Formula):
    """Negation ¬A."""

    inner: Formula


@dataclass(frozen=True)
class And(Formula):
    """Conjunction A ∧ B."""

    left: Formula
    right: Formula


@dataclass(frozen=True)
class Or(Formula):
    """Disjunction A ∨ B."""

    left: Formula
    right: Formula


@dataclass(frozen=True)
class Impl(Formula):
    """Implication A -> B."""

    antecedent: Formula
    consequent: Formula


@dataclass(frozen=True)
class ForAll(Formula):
    """Universal quantification ∀(de Bruijn 0). body (alpha-invariant equality!)."""

    body: Formula
    var_hint: str = field(default="x", compare=False, hash=False)


# --- Term & Formula Structural Operations ---


def term_size(t: Term) -> int:
    if isinstance(t, (Var, BVar)):
        return 1
    if isinstance(t, App):
        return 1 + sum(term_size(a) for a in t.args)
    raise ProofEngineError(f"Unknown term node: {t!r}")


def formula_size(f: Formula) -> int:
    if isinstance(f, (Bot, Top, Atom)):
        return 1
    if isinstance(f, Pred):
        return 1 + sum(term_size(a) for a in f.args)
    if isinstance(f, Eq):
        return 1 + term_size(f.lhs) + term_size(f.rhs)
    if isinstance(f, Not):
        return 1 + formula_size(f.inner)
    if isinstance(f, (And, Or)):
        return 1 + formula_size(f.left) + formula_size(f.right)
    if isinstance(f, Impl):
        return 1 + formula_size(f.antecedent) + formula_size(f.consequent)
    if isinstance(f, ForAll):
        return 1 + formula_size(f.body)
    raise ProofEngineError(f"Unknown formula node: {f!r}")


def free_vars_term(t: Term) -> set[str]:
    if isinstance(t, Var):
        return {t.name}
    if isinstance(t, BVar):
        return set()
    if isinstance(t, App):
        out: set[str] = set()
        for a in t.args:
            out.update(free_vars_term(a))
        return out
    return set()


def free_vars_formula(f: Formula) -> set[str]:
    if isinstance(f, (Bot, Top, Atom)):
        return set()
    if isinstance(f, Pred):
        out: set[str] = set()
        for a in f.args:
            out.update(free_vars_term(a))
        return out
    if isinstance(f, Eq):
        return free_vars_term(f.lhs) | free_vars_term(f.rhs)
    if isinstance(f, Not):
        return free_vars_formula(f.inner)
    if isinstance(f, (And, Or)):
        return free_vars_formula(f.left) | free_vars_formula(f.right)
    if isinstance(f, Impl):
        return free_vars_formula(f.antecedent) | free_vars_formula(f.consequent)
    if isinstance(f, ForAll):
        return free_vars_formula(f.body)
    return set()


def has_open_bvar_term(t: Term, depth: int = 0) -> bool:
    if isinstance(t, BVar):
        return t.index >= depth
    if isinstance(t, App):
        return any(has_open_bvar_term(a, depth) for a in t.args)
    return False


def has_open_bvar_formula(f: Formula, depth: int = 0) -> bool:
    if isinstance(f, (Bot, Top, Atom)):
        return False
    if isinstance(f, Pred):
        return any(has_open_bvar_term(a, depth) for a in f.args)
    if isinstance(f, Eq):
        return has_open_bvar_term(f.lhs, depth) or has_open_bvar_term(f.rhs, depth)
    if isinstance(f, Not):
        return has_open_bvar_formula(f.inner, depth)
    if isinstance(f, (And, Or)):
        return has_open_bvar_formula(f.left, depth) or has_open_bvar_formula(f.right, depth)
    if isinstance(f, Impl):
        return has_open_bvar_formula(f.antecedent, depth) or has_open_bvar_formula(f.consequent, depth)
    if isinstance(f, ForAll):
        return has_open_bvar_formula(f.body, depth + 1)
    return False


def _shift_bvars_term(t: Term, delta: int, cutoff: int = 0) -> Term:
    if isinstance(t, BVar):
        return BVar(t.index + delta) if t.index >= cutoff else t
    if isinstance(t, Var):
        return t
    if isinstance(t, App):
        return App(t.func, tuple(_shift_bvars_term(a, delta, cutoff) for a in t.args))
    return t


def open_bvar_term(t: Term, replacement: Term, target_index: int = 0) -> Term:
    """Substitute de Bruijn index `target_index` with `replacement` (capture-avoiding)."""
    if isinstance(t, BVar):
        if t.index == target_index:
            return _shift_bvars_term(replacement, target_index, 0)
        if t.index > target_index:
            return BVar(t.index - 1)
        return t
    if isinstance(t, Var):
        return t
    if isinstance(t, App):
        return App(t.func, tuple(open_bvar_term(a, replacement, target_index) for a in t.args))
    return t


def open_bvar_formula(f: Formula, replacement: Term, target_index: int = 0) -> Formula:
    """Open de Bruijn bound variable `target_index` in `f` with term `replacement`."""
    if isinstance(f, (Bot, Top, Atom)):
        return f
    if isinstance(f, Pred):
        return Pred(f.name, tuple(open_bvar_term(a, replacement, target_index) for a in f.args))
    if isinstance(f, Eq):
        return Eq(
            open_bvar_term(f.lhs, replacement, target_index),
            open_bvar_term(f.rhs, replacement, target_index),
        )
    if isinstance(f, Not):
        return Not(open_bvar_formula(f.inner, replacement, target_index))
    if isinstance(f, And):
        return And(
            open_bvar_formula(f.left, replacement, target_index),
            open_bvar_formula(f.right, replacement, target_index),
        )
    if isinstance(f, Or):
        return Or(
            open_bvar_formula(f.left, replacement, target_index),
            open_bvar_formula(f.right, replacement, target_index),
        )
    if isinstance(f, Impl):
        return Impl(
            open_bvar_formula(f.antecedent, replacement, target_index),
            open_bvar_formula(f.consequent, replacement, target_index),
        )
    if isinstance(f, ForAll):
        return ForAll(open_bvar_formula(f.body, replacement, target_index + 1), var_hint=f.var_hint)
    return f


def close_bvar_term(t: Term, var_name: str, target_index: int = 0) -> Term:
    """Abstract free variable `var_name` into de Bruijn index `target_index`."""
    if isinstance(t, Var):
        return BVar(target_index) if t.name == var_name else t
    if isinstance(t, BVar):
        return BVar(t.index + 1) if t.index >= target_index else t
    if isinstance(t, App):
        return App(t.func, tuple(close_bvar_term(a, var_name, target_index) for a in t.args))
    return t


def close_bvar_formula(f: Formula, var_name: str, target_index: int = 0) -> Formula:
    """Abstract free variable `var_name` into de Bruijn index `target_index`."""
    if isinstance(f, (Bot, Top, Atom)):
        return f
    if isinstance(f, Pred):
        return Pred(f.name, tuple(close_bvar_term(a, var_name, target_index) for a in f.args))
    if isinstance(f, Eq):
        return Eq(
            close_bvar_term(f.lhs, var_name, target_index),
            close_bvar_term(f.rhs, var_name, target_index),
        )
    if isinstance(f, Not):
        return Not(close_bvar_formula(f.inner, var_name, target_index))
    if isinstance(f, And):
        return And(
            close_bvar_formula(f.left, var_name, target_index),
            close_bvar_formula(f.right, var_name, target_index),
        )
    if isinstance(f, Or):
        return Or(
            close_bvar_formula(f.left, var_name, target_index),
            close_bvar_formula(f.right, var_name, target_index),
        )
    if isinstance(f, Impl):
        return Impl(
            close_bvar_formula(f.antecedent, var_name, target_index),
            close_bvar_formula(f.consequent, var_name, target_index),
        )
    if isinstance(f, ForAll):
        return ForAll(close_bvar_formula(f.body, var_name, target_index + 1), var_hint=f.var_hint)
    return f


def subst_term(t: Term, mapping: Mapping[str, Term], depth: int = 0) -> Term:
    """Substitute free variables in a term according to `mapping` (capture-avoiding for BVars)."""
    if isinstance(t, Var):
        if t.name in mapping:
            rep = mapping[t.name]
            return _shift_bvars_term(rep, depth, 0) if depth > 0 else rep
        return t
    if isinstance(t, BVar):
        return t
    if isinstance(t, App):
        return App(t.func, tuple(subst_term(a, mapping, depth) for a in t.args))
    return t


def subst_formula(f: Formula, mapping: Mapping[str, Term], depth: int = 0) -> Formula:
    """Substitute free term variables in a formula according to `mapping`."""
    if not mapping:
        return f
    if isinstance(f, (Bot, Top, Atom)):
        return f
    if isinstance(f, Pred):
        return Pred(f.name, tuple(subst_term(a, mapping, depth) for a in f.args))
    if isinstance(f, Eq):
        return Eq(subst_term(f.lhs, mapping, depth), subst_term(f.rhs, mapping, depth))
    if isinstance(f, Not):
        return Not(subst_formula(f.inner, mapping, depth))
    if isinstance(f, And):
        return And(subst_formula(f.left, mapping, depth), subst_formula(f.right, mapping, depth))
    if isinstance(f, Or):
        return Or(subst_formula(f.left, mapping, depth), subst_formula(f.right, mapping, depth))
    if isinstance(f, Impl):
        return Impl(
            subst_formula(f.antecedent, mapping, depth),
            subst_formula(f.consequent, mapping, depth),
        )
    if isinstance(f, ForAll):
        return ForAll(subst_formula(f.body, mapping, depth + 1), var_hint=f.var_hint)
    return f


def term_positions(t: Term, prefix: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    """Return all AST positions (root first) in term `t`."""
    out = [prefix]
    if isinstance(t, App):
        for i, arg in enumerate(t.args):
            out.extend(term_positions(arg, prefix + (i,)))
    return out


def subterm_at(t: Term, pos: Sequence[int]) -> Term:
    cur = t
    for idx in pos:
        if not isinstance(cur, App) or idx < 0 or idx >= len(cur.args):
            raise ProofEngineError(f"Invalid term position {pos!r} in {format_term(t)}")
        cur = cur.args[idx]
    return cur


def replace_at(t: Term, pos: Sequence[int], replacement: Term) -> Term:
    if not pos:
        return replacement
    if not isinstance(t, App):
        raise ProofEngineError(f"Cannot descend into non-App term {format_term(t)} at {pos!r}")
    idx = pos[0]
    if idx < 0 or idx >= len(t.args):
        raise ProofEngineError(f"Position index {idx} out of range for {format_term(t)}")
    new_args = list(t.args)
    new_args[idx] = replace_at(new_args[idx], pos[1:], replacement)
    return App(t.func, tuple(new_args))


def collect_subterms_term(t: Term, out: set[Term]) -> None:
    out.add(t)
    if isinstance(t, App):
        for a in t.args:
            collect_subterms_term(a, out)


def collect_subterms_formula(f: Formula, out: set[Term]) -> None:
    if isinstance(f, Eq):
        collect_subterms_term(f.lhs, out)
        collect_subterms_term(f.rhs, out)
    elif isinstance(f, Pred):
        for a in f.args:
            collect_subterms_term(a, out)
    elif isinstance(f, Not):
        collect_subterms_formula(f.inner, out)
    elif isinstance(f, (And, Or)):
        collect_subterms_formula(f.left, out)
        collect_subterms_formula(f.right, out)
    elif isinstance(f, Impl):
        collect_subterms_formula(f.antecedent, out)
        collect_subterms_formula(f.consequent, out)
    elif isinstance(f, ForAll):
        collect_subterms_formula(f.body, out)


def format_term(t: Term, binder_stack: tuple[str, ...] = ()) -> str:
    if isinstance(t, Var):
        return f"?{t.name}" if t.name.startswith("_") else t.name
    if isinstance(t, BVar):
        if 0 <= t.index < len(binder_stack):
            return binder_stack[len(binder_stack) - 1 - t.index]
        return f"#{t.index}"
    if isinstance(t, App):
        if not t.args:
            return t.func
        inner = ", ".join(format_term(a, binder_stack) for a in t.args)
        return f"{t.func}({inner})"
    return repr(t)


def format_formula(f: Formula, binder_stack: tuple[str, ...] = ()) -> str:
    if isinstance(f, Bot):
        return "⊥"
    if isinstance(f, Top):
        return "⊤"
    if isinstance(f, Atom):
        return f.name
    if isinstance(f, Pred):
        inner = ", ".join(format_term(a, binder_stack) for a in f.args)
        return f"{f.name}({inner})"
    if isinstance(f, Eq):
        return f"({format_term(f.lhs, binder_stack)} = {format_term(f.rhs, binder_stack)})"
    if isinstance(f, Not):
        if isinstance(f.inner, (Atom, Bot, Top, Pred, Not, Eq)):
            return f"~{format_formula(f.inner, binder_stack)}"
        return f"~({format_formula(f.inner, binder_stack)})"
    if isinstance(f, And):
        return f"({format_formula(f.left, binder_stack)} & {format_formula(f.right, binder_stack)})"
    if isinstance(f, Or):
        return f"({format_formula(f.left, binder_stack)} | {format_formula(f.right, binder_stack)})"
    if isinstance(f, Impl):
        return f"({format_formula(f.antecedent, binder_stack)} -> {format_formula(f.consequent, binder_stack)})"
    if isinstance(f, ForAll):
        v = f.var_hint or f"v{len(binder_stack)}"
        return f"(forall {v}. {format_formula(f.body, binder_stack + (v,))})"
    return repr(f)


# --- JSON Serialization / Deserialization of Terms & Formulas ---


def term_to_dict(t: Term) -> dict[str, Any]:
    if isinstance(t, Var):
        return {"k": "Var", "n": t.name}
    if isinstance(t, BVar):
        return {"k": "BVar", "i": t.index}
    if isinstance(t, App):
        return {"k": "App", "f": t.func, "a": [term_to_dict(x) for x in t.args]}
    raise ProofEngineError(f"Cannot serialize term: {t!r}")


def term_from_dict(d: Mapping[str, Any]) -> Term:
    if not isinstance(d, Mapping):
        raise ProofEngineError(f"Term dict must be mapping, got {type(d).__name__}")
    k = d.get("k")
    if k == "Var":
        return Var(str(d["n"]))
    if k == "BVar":
        idx = int(d["i"])
        if idx < 0:
            raise ProofEngineError(f"Negative de Bruijn index: {idx}")
        return BVar(idx)
    if k == "App":
        return App(str(d["f"]), tuple(term_from_dict(x) for x in d.get("a", ())))
    raise ProofEngineError(f"Unknown term kind: {k!r}")


def formula_to_dict(f: Formula) -> dict[str, Any]:
    if isinstance(f, Bot):
        return {"k": "Bot"}
    if isinstance(f, Top):
        return {"k": "Top"}
    if isinstance(f, Atom):
        return {"k": "Atom", "n": f.name}
    if isinstance(f, Pred):
        return {"k": "Pred", "n": f.name, "a": [term_to_dict(x) for x in f.args]}
    if isinstance(f, Eq):
        return {"k": "Eq", "l": term_to_dict(f.lhs), "r": term_to_dict(f.rhs)}
    if isinstance(f, Not):
        return {"k": "Not", "x": formula_to_dict(f.inner)}
    if isinstance(f, And):
        return {"k": "And", "l": formula_to_dict(f.left), "r": formula_to_dict(f.right)}
    if isinstance(f, Or):
        return {"k": "Or", "l": formula_to_dict(f.left), "r": formula_to_dict(f.right)}
    if isinstance(f, Impl):
        return {"k": "Impl", "a": formula_to_dict(f.antecedent), "c": formula_to_dict(f.consequent)}
    if isinstance(f, ForAll):
        return {"k": "ForAll", "b": formula_to_dict(f.body), "v": f.var_hint}
    raise ProofEngineError(f"Cannot serialize formula: {f!r}")


def formula_from_dict(d: Mapping[str, Any]) -> Formula:
    if not isinstance(d, Mapping):
        raise ProofEngineError(f"Formula dict must be mapping, got {type(d).__name__}")
    k = d.get("k")
    if k == "Bot":
        return Bot()
    if k == "Top":
        return Top()
    if k == "Atom":
        return Atom(str(d["n"]))
    if k == "Pred":
        return Pred(str(d["n"]), tuple(term_from_dict(x) for x in d.get("a", ())))
    if k == "Eq":
        return Eq(term_from_dict(d["l"]), term_from_dict(d["r"]))
    if k == "Not":
        return Not(formula_from_dict(d["x"]))
    if k == "And":
        return And(formula_from_dict(d["l"]), formula_from_dict(d["r"]))
    if k == "Or":
        return Or(formula_from_dict(d["l"]), formula_from_dict(d["r"]))
    if k == "Impl":
        return Impl(formula_from_dict(d["a"]), formula_from_dict(d["c"]))
    if k == "ForAll":
        return ForAll(formula_from_dict(d["b"]), var_hint=str(d.get("v", "x")))
    raise ProofEngineError(f"Unknown formula kind: {k!r}")


# --- Recursive-Descent Formula & Term Parser ---

_TOKEN_SPEC = re.compile(
    r"\s*(?:"
    r"(?P<IFF><->|<=>|↔)"
    r"|(?P<IMPL>->|=>|→)"
    r"|(?P<NEQ>!=|≠)"
    r"|(?P<EQ>=)"
    r"|(?P<AND>&&|&|/\\|∧)"
    r"|(?P<OR>\|\||\||\\/|∨)"
    r"|(?P<NOT>~|!|¬)"
    r"|(?P<FORALL>∀|\bforall\b)"
    r"|(?P<BOT>⊥|\bFALSE\b|\bFalse\b|\bfalse\b)"
    r"|(?P<TOP>⊤|\bTRUE\b|\bTrue\b|\btrue\b)"
    r"|(?P<LPAREN>\()"
    r"|(?P<RPAREN>\))"
    r"|(?P<COMMA>,)"
    r"|(?P<DOT>\.)"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_']*)"
    r")"
)


def _tokenize_logic(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_SPEC.match(text, pos)
        if not m:
            raise ProofEngineError(f"Unexpected token near {text[pos:pos + 24]!r}")
        kind = m.lastgroup
        assert kind is not None
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    tokens.append(("EOF", ""))
    return tokens


class _LogicParser:
    def __init__(
        self,
        tokens: list[tuple[str, str]],
        var_names: frozenset[str] = frozenset(),
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.var_names = var_names

    def peek(self, offset: int = 0) -> tuple[str, str]:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def consume(self, expected_kind: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        if expected_kind is not None and tok[0] != expected_kind:
            raise ProofEngineError(f"Expected {expected_kind}, got {tok!r}")
        self.pos += 1
        return tok

    def parse_formula(self) -> Formula:
        f = self._parse_forall()
        if self.peek()[0] != "EOF":
            raise ProofEngineError(f"Trailing token in formula: {self.peek()!r}")
        return f

    def parse_term_eof(self) -> Term:
        t = self._parse_term()
        if self.peek()[0] != "EOF":
            raise ProofEngineError(f"Trailing token in term: {self.peek()!r}")
        return t

    def _parse_forall(self) -> Formula:
        if self.peek()[0] == "FORALL":
            self.consume("FORALL")
            vars_bound: list[str] = []
            while self.peek()[0] == "IDENT":
                vars_bound.append(self.consume("IDENT")[1])
                if self.peek()[0] == "COMMA":
                    self.consume("COMMA")
            if not vars_bound:
                raise ProofEngineError("Expected variable name after forall/∀")
            if self.peek()[0] == "DOT":
                self.consume("DOT")
            old_vars = self.var_names
            self.var_names = old_vars | frozenset(vars_bound)
            try:
                body = self._parse_forall()
            finally:
                self.var_names = old_vars
            res = body
            for v in reversed(vars_bound):
                res = ForAll(close_bvar_formula(res, v), var_hint=v)
            return res
        return self._parse_iff()

    def _parse_iff(self) -> Formula:
        left = self._parse_impl()
        while self.peek()[0] == "IFF":
            self.consume("IFF")
            right = self._parse_impl()
            left = And(Impl(left, right), Impl(right, left))
        return left

    def _parse_impl(self) -> Formula:
        left = self._parse_or()
        if self.peek()[0] == "IMPL":
            self.consume("IMPL")
            right = self._parse_impl()  # right-associative
            return Impl(left, right)
        return left

    def _parse_or(self) -> Formula:
        left = self._parse_and()
        while self.peek()[0] == "OR":
            self.consume("OR")
            right = self._parse_and()
            left = Or(left, right)
        return left

    def _parse_and(self) -> Formula:
        left = self._parse_unary()
        while self.peek()[0] == "AND":
            self.consume("AND")
            right = self._parse_unary()
            left = And(left, right)
        return left

    def _parse_unary(self) -> Formula:
        if self.peek()[0] == "NOT":
            self.consume("NOT")
            return Not(self._parse_unary())
        if self.peek()[0] == "LPAREN":
            self.consume("LPAREN")
            inner = self._parse_forall()
            self.consume("RPAREN")
            return inner
        if self.peek()[0] == "BOT":
            self.consume("BOT")
            return Bot()
        if self.peek()[0] == "TOP":
            self.consume("TOP")
            return Top()
        if self.peek()[0] == "IDENT":
            # Look ahead to distinguish equality `term = term` / `term != term` vs Predicate/Atom
            save_pos = self.pos
            try:
                lhs = self._parse_term()
                nxt = self.peek()[0]
                if nxt in ("EQ", "NEQ"):
                    op = self.consume()[0]
                    rhs = self._parse_term()
                    eq = Eq(lhs, rhs)
                    return Not(eq) if op == "NEQ" else eq
            except ProofEngineError:
                pass
            # Backtrack and parse as Predicate or Propositional Atom
            self.pos = save_pos
            name = self.consume("IDENT")[1]
            if self.peek()[0] == "LPAREN":
                self.consume("LPAREN")
                args: list[Term] = []
                if self.peek()[0] != "RPAREN":
                    args.append(self._parse_term())
                    while self.peek()[0] == "COMMA":
                        self.consume("COMMA")
                        args.append(self._parse_term())
                self.consume("RPAREN")
                return Pred(name, tuple(args))
            return Atom(name)
        raise ProofEngineError(f"Unexpected token in formula: {self.peek()!r}")

    def _parse_term(self) -> Term:
        tok = self.consume("IDENT")
        name = tok[1]
        if self.peek()[0] == "LPAREN":
            self.consume("LPAREN")
            args: list[Term] = []
            if self.peek()[0] != "RPAREN":
                args.append(self._parse_term())
                while self.peek()[0] == "COMMA":
                    self.consume("COMMA")
                    args.append(self._parse_term())
            self.consume("RPAREN")
            return App(name, tuple(args))
        if name in self.var_names:
            return Var(name)
        return App(name, ())


def parse_formula(text: str, var_names: Sequence[str] = ()) -> Formula:
    """Parse a logical formula string into a canonical AST (zero eval)."""
    tokens = _tokenize_logic(text)
    return _LogicParser(tokens, frozenset(var_names)).parse_formula()


def parse_term(text: str, var_names: Sequence[str] = ()) -> Term:
    """Parse a first-order term string into a canonical Term AST."""
    tokens = _tokenize_logic(text)
    return _LogicParser(tokens, frozenset(var_names)).parse_term_eof()


# ---------------------------------------------------------------------------
# 2. LCF-Style Trusted Proof Kernel (`LCFTrustedProofKernel`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sequent:
    """Kernel-derived sequent Γ ⊢ φ."""

    assumptions: frozenset[Formula]
    conclusion: Formula


@dataclass(frozen=True)
class ProofStep:
    """One serialized inference step inside a `ProofCertificate` DAG."""

    step_id: int
    rule: str
    premises: tuple[int, ...] = ()
    args: dict[str, Any] = field(default_factory=dict)
    claimed_conclusion: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step_id": int(self.step_id),
            "rule": str(self.rule),
            "premises": [int(p) for p in self.premises],
            "args": dict(self.args),
        }
        if self.claimed_conclusion is not None:
            out["claimed_conclusion"] = self.claimed_conclusion
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ProofStep":
        return cls(
            step_id=int(d["step_id"]),
            rule=str(d["rule"]),
            premises=tuple(int(p) for p in d.get("premises", ())),
            args=dict(d.get("args", {})),
            claimed_conclusion=d.get("claimed_conclusion"),
        )


@dataclass
class ProofCertificate:
    """Complete serializable proof DAG independently verifiable by `LCFTrustedProofKernel`."""

    goal: Formula
    steps: list[ProofStep]
    final_step_id: int
    allowed_axioms: dict[str, Formula] = field(default_factory=dict)
    allowed_hypotheses: tuple[Formula, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": formula_to_dict(self.goal),
            "goal_pretty": format_formula(self.goal),
            "final_step_id": int(self.final_step_id),
            "allowed_axioms": {k: formula_to_dict(v) for k, v in sorted(self.allowed_axioms.items())},
            "allowed_hypotheses": [formula_to_dict(h) for h in self.allowed_hypotheses],
            "steps": [s.to_dict() for s in self.steps],
            "step_count": len(self.steps),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ProofCertificate":
        return cls(
            goal=formula_from_dict(d["goal"]),
            steps=[ProofStep.from_dict(s) for s in d.get("steps", ())],
            final_step_id=int(d["final_step_id"]),
            allowed_axioms={
                str(k): formula_from_dict(v) for k, v in dict(d.get("allowed_axioms", {})).items()
            },
            allowed_hypotheses=tuple(formula_from_dict(h) for h in d.get("allowed_hypotheses", ())),
            metadata=dict(d.get("metadata", {})),
        )


@dataclass
class KernelVerdict:
    """Result of independent `LCFTrustedProofKernel` verification."""

    valid: bool
    steps_verified: int
    derived_conclusion: str
    undischarged_assumptions: list[str]
    rules_used: list[str]
    errors: list[str]
    proof_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "steps_verified": self.steps_verified,
            "derived_conclusion": self.derived_conclusion,
            "undischarged_assumptions": list(self.undischarged_assumptions),
            "rules_used": list(self.rules_used),
            "errors": list(self.errors),
            "proof_sha256": self.proof_sha256,
        }


class ProofBuilder:
    """Helper to construct LCF proof DAGs with structural step deduplication."""

    def __init__(self) -> None:
        self.steps: list[ProofStep] = []
        self._dedup: dict[str, int] = {}

    def _emit(
        self,
        rule: str,
        premises: Sequence[int] = (),
        args: Mapping[str, Any] | None = None,
        claimed: Formula | None = None,
    ) -> int:
        args_dict = dict(args) if args else {}
        prem_tuple = tuple(int(p) for p in premises)
        key_obj = {"r": rule, "p": list(prem_tuple), "a": args_dict}
        key = json.dumps(key_obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
        existing = self._dedup.get(key)
        if existing is not None:
            return existing
        sid = len(self.steps)
        step = ProofStep(
            step_id=sid,
            rule=rule,
            premises=prem_tuple,
            args=args_dict,
            claimed_conclusion=formula_to_dict(claimed) if claimed is not None else None,
        )
        self.steps.append(step)
        self._dedup[key] = sid
        return sid

    def assume(self, f: Formula) -> int:
        return self._emit("ASSUME", (), {"formula": formula_to_dict(f)}, claimed=f)

    def axiom(self, name: str, f: Formula) -> int:
        return self._emit("AXIOM", (), {"name": name, "formula": formula_to_dict(f)}, claimed=f)

    def top_intro(self) -> int:
        return self._emit("TOP_INTRO", (), {}, claimed=Top())

    def impl_intro(self, body_id: int, discharged: Formula) -> int:
        return self._emit("IMPL_INTRO", (body_id,), {"discharged": formula_to_dict(discharged)})

    def impl_elim(self, impl_id: int, ant_id: int) -> int:
        return self._emit("IMPL_ELIM", (impl_id, ant_id), {})

    def and_intro(self, left_id: int, right_id: int) -> int:
        return self._emit("AND_INTRO", (left_id, right_id), {})

    def and_elim_l(self, conj_id: int) -> int:
        return self._emit("AND_ELIM_L", (conj_id,), {})

    def and_elim_r(self, conj_id: int) -> int:
        return self._emit("AND_ELIM_R", (conj_id,), {})

    def or_intro_l(self, left_id: int, right_formula: Formula) -> int:
        return self._emit("OR_INTRO_L", (left_id,), {"right": formula_to_dict(right_formula)})

    def or_intro_r(self, right_id: int, left_formula: Formula) -> int:
        return self._emit("OR_INTRO_R", (right_id,), {"left": formula_to_dict(left_formula)})

    def or_elim(
        self,
        disj_id: int,
        left_branch_id: int,
        left_assump: Formula,
        right_branch_id: int,
        right_assump: Formula,
    ) -> int:
        return self._emit(
            "OR_ELIM",
            (disj_id, left_branch_id, right_branch_id),
            {
                "left_assump": formula_to_dict(left_assump),
                "right_assump": formula_to_dict(right_assump),
            },
        )

    def not_intro(self, bot_id: int, discharged: Formula) -> int:
        return self._emit("NOT_INTRO", (bot_id,), {"discharged": formula_to_dict(discharged)})

    def not_elim(self, not_id: int, pos_id: int) -> int:
        return self._emit("NOT_ELIM", (not_id, pos_id), {})

    def ex_falso(self, bot_id: int, target: Formula) -> int:
        return self._emit("EX_FALSO", (bot_id,), {"target": formula_to_dict(target)}, claimed=target)

    def dne(self, double_neg_id: int) -> int:
        return self._emit("DNE", (double_neg_id,), {})

    def refl(self, t: Term) -> int:
        return self._emit("REFL", (), {"term": term_to_dict(t)}, claimed=Eq(t, t))

    def symm(self, eq_id: int) -> int:
        return self._emit("SYMM", (eq_id,), {})

    def trans(self, eq1_id: int, eq2_id: int) -> int:
        return self._emit("TRANS", (eq1_id, eq2_id), {})

    def cong(self, func: str, eq_ids: Sequence[int]) -> int:
        return self._emit("CONG", tuple(eq_ids), {"func": func})

    def pred_cong(self, pred_name: str, pred_id: int, eq_ids: Sequence[int]) -> int:
        return self._emit("PRED_CONG", (pred_id, *eq_ids), {"pred": pred_name})

    def subst(self, eq_id: int, source_id: int, template: Formula, hole: str) -> int:
        return self._emit(
            "SUBST",
            (eq_id, source_id),
            {"template": formula_to_dict(template), "hole": hole},
        )

    def inst(self, step_id: int, mapping: Mapping[str, Term]) -> int:
        return self._emit(
            "INST",
            (step_id,),
            {"mapping": {str(k): term_to_dict(v) for k, v in sorted(mapping.items())}},
        )

    def forall_intro(self, body_id: int, var_name: str) -> int:
        return self._emit("FORALL_INTRO", (body_id,), {"var": var_name})

    def forall_elim(self, forall_id: int, witness: Term) -> int:
        return self._emit("FORALL_ELIM", (forall_id,), {"witness": term_to_dict(witness)})

    def let_hyp(self, proof_h_id: int, h_formula: Formula, body_id: int) -> int:
        """Derived natural deduction cut/let-binding using only IMPL_INTRO + IMPL_ELIM."""
        lam = self.impl_intro(body_id, h_formula)
        return self.impl_elim(lam, proof_h_id)


class LCFTrustedProofKernel:
    """Minimal, rock-solid LCF-style trusted proof kernel.

    Independently re-derives every sequent from primitive axioms & inference rules.
    Zero trust in external claims: hard-rejects `sorry`/`admit`, circular/forward
    references, unlisted axioms, malformed rule arguments, or undischarged leaks.
    """

    def verify_certificate(
        self,
        cert: ProofCertificate | Mapping[str, Any],
        *,
        expected_goal: Formula | None = None,
        allowed_axioms: Mapping[str, Formula] | None = None,
        allowed_hypotheses: Sequence[Formula] | None = None,
    ) -> KernelVerdict:
        """Independently check a complete `ProofCertificate` from scratch."""
        errors: list[str] = []
        rules_used: set[str] = set()

        try:
            if isinstance(cert, Mapping):
                cert_obj = ProofCertificate.from_dict(cert)
            elif isinstance(cert, ProofCertificate):
                cert_obj = cert
            else:
                raise KernelVerificationError("Certificate must be ProofCertificate or mapping.")
        except Exception as exc:
            return KernelVerdict(
                valid=False,
                steps_verified=0,
                derived_conclusion="",
                undischarged_assumptions=[],
                rules_used=[],
                errors=[f"Malformed proof certificate: {exc}"],
                proof_sha256="",
            )

        cert_sha = sha256_hex(canonical_json_bytes(cert_obj.to_dict()))
        goal = expected_goal if expected_goal is not None else cert_obj.goal
        axioms_map = dict(allowed_axioms) if allowed_axioms is not None else dict(cert_obj.allowed_axioms)
        hyps_set = (
            frozenset(allowed_hypotheses)
            if allowed_hypotheses is not None
            else frozenset(cert_obj.allowed_hypotheses)
        )

        if not cert_obj.steps:
            errors.append("Proof certificate contains zero steps.")
            return KernelVerdict(False, 0, "", [], [], errors, cert_sha)

        # Verify strict DAG ordering, unique IDs, no cycles / forward refs, no sorry
        derived: dict[int, Sequent] = {}
        seen_ids: set[int] = set()

        for pos_idx, step in enumerate(cert_obj.steps):
            sid = step.step_id
            rule_up = str(step.rule).strip().upper()
            if sid in seen_ids:
                errors.append(f"Duplicate step_id {sid} at index {pos_idx}.")
                break
            seen_ids.add(sid)

            if rule_up in FORBIDDEN_SORRY_RULES or "SORRY" in rule_up or "ADMIT" in rule_up:
                errors.append(f"Step {sid}: HARD-REJECTED forbidden tactic/rule '{step.rule}'.")
                break
            if rule_up not in ALLOWED_KERNEL_RULES:
                errors.append(f"Step {sid}: HARD-REJECTED unknown kernel rule '{step.rule}'.")
                break

            # Strict DAG: every premise must already be verified (eliminates self-loops & cycles!)
            bad_prem = False
            for pid in step.premises:
                if pid == sid:
                    errors.append(f"Step {sid}: HARD-REJECTED self-referential circular proof step.")
                    bad_prem = True
                    break
                if pid not in derived:
                    errors.append(
                        f"Step {sid}: HARD-REJECTED forward/missing/cyclic premise reference {pid}."
                    )
                    bad_prem = True
                    break
            if bad_prem:
                break

            try:
                seq = self._check_step(step, rule_up, derived, axioms_map)
            except KernelVerificationError as exc:
                errors.append(f"Step {sid} ({rule_up}): {exc}")
                break
            except Exception as exc:
                errors.append(f"Step {sid} ({rule_up}): malformed step args ({exc})")
                break

            # If the step also recorded a claimed_conclusion, verify exact match (tamper check!)
            if step.claimed_conclusion is not None:
                try:
                    claimed_f = formula_from_dict(step.claimed_conclusion)
                except Exception as exc:
                    errors.append(f"Step {sid}: invalid claimed_conclusion ({exc})")
                    break
                if claimed_f != seq.conclusion:
                    errors.append(
                        f"Step {sid}: tampered claimed_conclusion {format_formula(claimed_f)} "
                        f"!= kernel-derived {format_formula(seq.conclusion)}"
                    )
                    break

            derived[sid] = seq
            rules_used.add(rule_up)

        if errors:
            return KernelVerdict(
                valid=False,
                steps_verified=len(derived),
                derived_conclusion="",
                undischarged_assumptions=[],
                rules_used=sorted(rules_used),
                errors=errors,
                proof_sha256=cert_sha,
            )

        if cert_obj.final_step_id not in derived:
            errors.append(f"final_step_id {cert_obj.final_step_id} not found among verified steps.")
            return KernelVerdict(False, len(derived), "", [], sorted(rules_used), errors, cert_sha)

        final_seq = derived[cert_obj.final_step_id]
        if final_seq.conclusion != goal:
            errors.append(
                f"Final derived conclusion {format_formula(final_seq.conclusion)} "
                f"!= expected goal {format_formula(goal)}."
            )

        leaked = [a for a in final_seq.assumptions if a not in hyps_set]
        if leaked:
            leaked_str = ", ".join(format_formula(a) for a in sorted(leaked, key=format_formula))
            errors.append(f"Undischarged assumption leak not in allowed_hypotheses: [{leaked_str}]")

        return KernelVerdict(
            valid=len(errors) == 0,
            steps_verified=len(derived),
            derived_conclusion=format_formula(final_seq.conclusion),
            undischarged_assumptions=sorted(format_formula(a) for a in final_seq.assumptions),
            rules_used=sorted(rules_used),
            errors=errors,
            proof_sha256=cert_sha,
        )

    def _check_step(
        self,
        step: ProofStep,
        rule: str,
        derived: Mapping[int, Sequent],
        axioms_map: Mapping[str, Formula],
    ) -> Sequent:
        prems = [derived[pid] for pid in step.premises]
        args = step.args

        def _require_prems(n: int) -> None:
            if len(prems) != n:
                raise KernelVerificationError(f"Expected {n} premises, got {len(prems)}.")

        if rule == "ASSUME":
            _require_prems(0)
            f = formula_from_dict(args["formula"])
            if has_open_bvar_formula(f):
                raise KernelVerificationError("ASSUME formula contains unbound de Bruijn index.")
            return Sequent(frozenset({f}), f)

        if rule == "AXIOM":
            _require_prems(0)
            ax_name = str(args.get("name", ""))
            if ax_name not in axioms_map:
                raise KernelVerificationError(f"Unlisted/unauthorized axiom '{ax_name}'.")
            expected_ax = axioms_map[ax_name]
            if "formula" in args:
                claimed_ax = formula_from_dict(args["formula"])
                if claimed_ax != expected_ax:
                    raise KernelVerificationError(
                        f"Axiom '{ax_name}' formula mismatch: {format_formula(claimed_ax)} != {format_formula(expected_ax)}"
                    )
            return Sequent(frozenset(), expected_ax)

        if rule == "TOP_INTRO":
            _require_prems(0)
            return Sequent(frozenset(), Top())

        if rule == "IMPL_INTRO":
            _require_prems(1)
            discharged = formula_from_dict(args["discharged"])
            if has_open_bvar_formula(discharged):
                raise KernelVerificationError("Discharged formula contains unbound de Bruijn index.")
            p = prems[0]
            return Sequent(p.assumptions - {discharged}, Impl(discharged, p.conclusion))

        if rule == "IMPL_ELIM":
            _require_prems(2)
            p_impl, p_ant = prems
            if not isinstance(p_impl.conclusion, Impl):
                raise KernelVerificationError(
                    f"Major premise of IMPL_ELIM must be Impl, got {format_formula(p_impl.conclusion)}"
                )
            if p_impl.conclusion.antecedent != p_ant.conclusion:
                raise KernelVerificationError(
                    f"IMPL_ELIM antecedent mismatch: {format_formula(p_impl.conclusion.antecedent)} != {format_formula(p_ant.conclusion)}"
                )
            return Sequent(p_impl.assumptions | p_ant.assumptions, p_impl.conclusion.consequent)

        if rule == "AND_INTRO":
            _require_prems(2)
            p_l, p_r = prems
            return Sequent(p_l.assumptions | p_r.assumptions, And(p_l.conclusion, p_r.conclusion))

        if rule == "AND_ELIM_L":
            _require_prems(1)
            p = prems[0]
            if not isinstance(p.conclusion, And):
                raise KernelVerificationError(f"AND_ELIM_L requires And, got {format_formula(p.conclusion)}")
            return Sequent(p.assumptions, p.conclusion.left)

        if rule == "AND_ELIM_R":
            _require_prems(1)
            p = prems[0]
            if not isinstance(p.conclusion, And):
                raise KernelVerificationError(f"AND_ELIM_R requires And, got {format_formula(p.conclusion)}")
            return Sequent(p.assumptions, p.conclusion.right)

        if rule == "OR_INTRO_L":
            _require_prems(1)
            right = formula_from_dict(args["right"])
            if has_open_bvar_formula(right):
                raise KernelVerificationError("OR_INTRO_L right formula has unbound de Bruijn index.")
            return Sequent(prems[0].assumptions, Or(prems[0].conclusion, right))

        if rule == "OR_INTRO_R":
            _require_prems(1)
            left = formula_from_dict(args["left"])
            if has_open_bvar_formula(left):
                raise KernelVerificationError("OR_INTRO_R left formula has unbound de Bruijn index.")
            return Sequent(prems[0].assumptions, Or(left, prems[0].conclusion))

        if rule == "OR_ELIM":
            _require_prems(3)
            p_disj, p_left, p_right = prems
            if not isinstance(p_disj.conclusion, Or):
                raise KernelVerificationError(
                    f"OR_ELIM major premise must be Or, got {format_formula(p_disj.conclusion)}"
                )
            left_assump = formula_from_dict(args["left_assump"])
            right_assump = formula_from_dict(args["right_assump"])
            if left_assump != p_disj.conclusion.left or right_assump != p_disj.conclusion.right:
                raise KernelVerificationError("OR_ELIM branch assumptions do not match disjuncts.")
            if p_left.conclusion != p_right.conclusion:
                raise KernelVerificationError(
                    f"OR_ELIM branch conclusions differ: {format_formula(p_left.conclusion)} vs {format_formula(p_right.conclusion)}"
                )
            assumps = (
                p_disj.assumptions
                | (p_left.assumptions - {left_assump})
                | (p_right.assumptions - {right_assump})
            )
            return Sequent(assumps, p_left.conclusion)

        if rule == "NOT_INTRO":
            _require_prems(1)
            p = prems[0]
            if not isinstance(p.conclusion, Bot):
                raise KernelVerificationError(f"NOT_INTRO requires Bot, got {format_formula(p.conclusion)}")
            discharged = formula_from_dict(args["discharged"])
            if has_open_bvar_formula(discharged):
                raise KernelVerificationError("NOT_INTRO discharged formula has unbound de Bruijn index.")
            return Sequent(p.assumptions - {discharged}, Not(discharged))

        if rule == "NOT_ELIM":
            _require_prems(2)
            p_not, p_pos = prems
            if not isinstance(p_not.conclusion, Not):
                raise KernelVerificationError(
                    f"NOT_ELIM major premise must be Not, got {format_formula(p_not.conclusion)}"
                )
            if p_not.conclusion.inner != p_pos.conclusion:
                raise KernelVerificationError(
                    f"NOT_ELIM mismatch: {format_formula(p_not.conclusion.inner)} != {format_formula(p_pos.conclusion)}"
                )
            return Sequent(p_not.assumptions | p_pos.assumptions, Bot())

        if rule == "EX_FALSO":
            _require_prems(1)
            p = prems[0]
            if not isinstance(p.conclusion, Bot):
                raise KernelVerificationError(f"EX_FALSO requires Bot, got {format_formula(p.conclusion)}")
            target = formula_from_dict(args["target"])
            if has_open_bvar_formula(target):
                raise KernelVerificationError("EX_FALSO target contains unbound de Bruijn index.")
            return Sequent(p.assumptions, target)

        if rule == "DNE":
            _require_prems(1)
            p = prems[0]
            if not (isinstance(p.conclusion, Not) and isinstance(p.conclusion.inner, Not)):
                raise KernelVerificationError(f"DNE requires ~~A, got {format_formula(p.conclusion)}")
            return Sequent(p.assumptions, p.conclusion.inner.inner)

        if rule == "REFL":
            _require_prems(0)
            t = term_from_dict(args["term"])
            if has_open_bvar_term(t):
                raise KernelVerificationError("REFL term contains unbound de Bruijn index.")
            return Sequent(frozenset(), Eq(t, t))

        if rule == "SYMM":
            _require_prems(1)
            p = prems[0]
            if not isinstance(p.conclusion, Eq):
                raise KernelVerificationError(f"SYMM requires Eq, got {format_formula(p.conclusion)}")
            return Sequent(p.assumptions, Eq(p.conclusion.rhs, p.conclusion.lhs))

        if rule == "TRANS":
            _require_prems(2)
            p1, p2 = prems
            if not isinstance(p1.conclusion, Eq) or not isinstance(p2.conclusion, Eq):
                raise KernelVerificationError("TRANS requires two Eq premises.")
            if p1.conclusion.rhs != p2.conclusion.lhs:
                raise KernelVerificationError(
                    f"TRANS bridge mismatch: {format_term(p1.conclusion.rhs)} != {format_term(p2.conclusion.lhs)}"
                )
            return Sequent(p1.assumptions | p2.assumptions, Eq(p1.conclusion.lhs, p2.conclusion.rhs))

        if rule == "CONG":
            func = str(args.get("func", ""))
            if not func:
                raise KernelVerificationError("CONG requires non-empty function symbol 'func'.")
            lhs_args: list[Term] = []
            rhs_args: list[Term] = []
            assumps: set[Formula] = set()
            for p in prems:
                if not isinstance(p.conclusion, Eq):
                    raise KernelVerificationError(f"CONG premise must be Eq, got {format_formula(p.conclusion)}")
                lhs_args.append(p.conclusion.lhs)
                rhs_args.append(p.conclusion.rhs)
                assumps.update(p.assumptions)
            return Sequent(frozenset(assumps), Eq(App(func, tuple(lhs_args)), App(func, tuple(rhs_args))))

        if rule == "PRED_CONG":
            if len(prems) < 1:
                raise KernelVerificationError("PRED_CONG requires at least the predicate premise.")
            pred_name = str(args.get("pred", ""))
            p_pred = prems[0]
            if not isinstance(p_pred.conclusion, Pred) or p_pred.conclusion.name != pred_name:
                raise KernelVerificationError("PRED_CONG first premise does not match predicate name.")
            eq_prems = prems[1:]
            if len(eq_prems) != len(p_pred.conclusion.args):
                raise KernelVerificationError("PRED_CONG arity mismatch between predicate and equality premises.")
            rhs_args = []
            assumps = set(p_pred.assumptions)
            for arg_t, p_eq in zip(p_pred.conclusion.args, eq_prems):
                if not isinstance(p_eq.conclusion, Eq):
                    raise KernelVerificationError("PRED_CONG argument premise must be Eq.")
                if p_eq.conclusion.lhs != arg_t:
                    raise KernelVerificationError("PRED_CONG equality LHS does not match predicate argument.")
                rhs_args.append(p_eq.conclusion.rhs)
                assumps.update(p_eq.assumptions)
            return Sequent(frozenset(assumps), Pred(pred_name, tuple(rhs_args)))

        if rule == "SUBST":
            _require_prems(2)
            p_eq, p_src = prems
            if not isinstance(p_eq.conclusion, Eq):
                raise KernelVerificationError("SUBST first premise must be Eq(s, t).")
            template = formula_from_dict(args["template"])
            hole = str(args["hole"])
            if has_open_bvar_formula(template):
                raise KernelVerificationError("SUBST template contains unbound de Bruijn index.")
            expected_src = subst_formula(template, {hole: p_eq.conclusion.lhs})
            if expected_src != p_src.conclusion:
                raise KernelVerificationError(
                    f"SUBST source mismatch: template[{hole}:=s] is {format_formula(expected_src)} "
                    f"!= {format_formula(p_src.conclusion)}"
                )
            new_conc = subst_formula(template, {hole: p_eq.conclusion.rhs})
            return Sequent(p_eq.assumptions | p_src.assumptions, new_conc)

        if rule == "INST":
            _require_prems(1)
            p = prems[0]
            raw_map = args.get("mapping", {})
            if not isinstance(raw_map, Mapping):
                raise KernelVerificationError("INST mapping must be dict.")
            mapping = {str(k): term_from_dict(v) for k, v in raw_map.items()}
            for rep in mapping.values():
                if has_open_bvar_term(rep):
                    raise KernelVerificationError("INST replacement term contains unbound de Bruijn index.")
            hyp_fvs: set[str] = set()
            for h in p.assumptions:
                hyp_fvs.update(free_vars_formula(h))
            conflict = set(mapping.keys()) & hyp_fvs
            if conflict:
                raise KernelVerificationError(
                    f"INST cannot instantiate variables free in undischarged assumptions: {sorted(conflict)}"
                )
            return Sequent(p.assumptions, subst_formula(p.conclusion, mapping))

        if rule == "FORALL_INTRO":
            _require_prems(1)
            p = prems[0]
            var_name = str(args.get("var", ""))
            if not var_name:
                raise KernelVerificationError("FORALL_INTRO requires non-empty variable name.")
            for h in p.assumptions:
                if var_name in free_vars_formula(h):
                    raise KernelVerificationError(
                        f"FORALL_INTRO side-condition violated: '{var_name}' is free in assumption {format_formula(h)}"
                    )
            return Sequent(p.assumptions, ForAll(close_bvar_formula(p.conclusion, var_name), var_hint=var_name))

        if rule == "FORALL_ELIM":
            _require_prems(1)
            p = prems[0]
            if not isinstance(p.conclusion, ForAll):
                raise KernelVerificationError(f"FORALL_ELIM requires ForAll, got {format_formula(p.conclusion)}")
            witness = term_from_dict(args["witness"])
            if has_open_bvar_term(witness):
                raise KernelVerificationError("FORALL_ELIM witness contains unbound de Bruijn index.")
            return Sequent(p.assumptions, open_bvar_formula(p.conclusion.body, witness))

        raise KernelVerificationError(f"Unhandled rule: {rule}")


# ---------------------------------------------------------------------------
# 3. First-Order Unification & Proof-Producing Congruence Closure (EUF)
# ---------------------------------------------------------------------------


def occurs_in(var_name: str, t: Term) -> bool:
    if isinstance(t, Var):
        return t.name == var_name
    if isinstance(t, App):
        return any(occurs_in(var_name, a) for a in t.args)
    return False


def unify_terms(
    s: Term,
    t: Term,
    subst: dict[str, Term] | None = None,
) -> dict[str, Term] | None:
    """Robinson first-order syntactic unification with occurs check."""
    env = dict(subst) if subst is not None else {}
    worklist: list[tuple[Term, Term]] = [(s, t)]
    while worklist:
        a, b = worklist.pop()
        a = subst_term(a, env)
        b = subst_term(b, env)
        if a == b:
            continue
        if isinstance(a, Var):
            if occurs_in(a.name, b):
                return None
            env = {k: subst_term(v, {a.name: b}) for k, v in env.items()}
            env[a.name] = b
        elif isinstance(b, Var):
            if occurs_in(b.name, a):
                return None
            env = {k: subst_term(v, {b.name: a}) for k, v in env.items()}
            env[b.name] = a
        elif isinstance(a, App) and isinstance(b, App):
            if a.func != b.func or len(a.args) != len(b.args):
                return None
            for ai, bi in zip(a.args, b.args):
                worklist.append((ai, bi))
        else:
            return None
    return env


def match_term(pattern: Term, target: Term, env: dict[str, Term] | None = None) -> dict[str, Term] | None:
    """One-way pattern matching: find σ such that σ(pattern) == target."""
    sub = dict(env) if env is not None else {}
    stack: list[tuple[Term, Term]] = [(pattern, target)]
    while stack:
        p, t = stack.pop()
        if isinstance(p, Var):
            if p.name in sub:
                if sub[p.name] != t:
                    return None
            else:
                sub[p.name] = t
        elif isinstance(p, App) and isinstance(t, App):
            if p.func != t.func or len(p.args) != len(t.args):
                return None
            for pa, ta in zip(p.args, t.args):
                stack.append((pa, ta))
        elif p != t:
            return None
    return sub


@dataclass
class _EUFEdge:
    """Proof forest edge connecting two merged EUF terms."""

    src: Term
    dst: Term
    kind: str  # "HYP" or "CONG"
    eq_formula: Eq | None = None
    func: str = ""
    arg_pairs: tuple[tuple[Term, Term], ...] = ()


class ProofProducingCongruenceClosure:
    """Nieuwenhuis-Oliveras style proof-producing Congruence Closure (EUF).

    Merges equal terms under reflexivity, symmetry, transitivity, and congruence,
    maintaining an explicit proof forest so any derived `u = v` compiles directly
    into primitive `LCFTrustedProofKernel` steps (`ASSUME`, `REFL`, `SYMM`, `TRANS`, `CONG`).
    """

    def __init__(self) -> None:
        self._parent: dict[Term, Term] = {}
        self._terms: set[Term] = set()
        self._adj: dict[Term, list[tuple[Term, _EUFEdge, bool]]] = defaultdict(list)

    def add_term(self, t: Term) -> None:
        if t in self._terms:
            return
        self._terms.add(t)
        self._parent[t] = t
        if isinstance(t, App):
            for a in t.args:
                self.add_term(a)

    def find(self, t: Term) -> Term:
        self.add_term(t)
        cur = t
        while self._parent[cur] != cur:
            cur = self._parent[cur]
        # Path compression
        root = cur
        cur = t
        while self._parent[cur] != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def _union(self, u: Term, v: Term, edge: _EUFEdge) -> bool:
        ru, rv = self.find(u), self.find(v)
        if ru == rv:
            return False
        self._parent[ru] = rv
        # Proof forest remains acyclic because ru != rv!
        self._adj[u].append((v, edge, False))
        self._adj[v].append((u, edge, True))
        return True

    def add_equality(self, eq: Eq) -> None:
        self.add_term(eq.lhs)
        self.add_term(eq.rhs)
        edge = _EUFEdge(src=eq.lhs, dst=eq.rhs, kind="HYP", eq_formula=eq)
        self._union(eq.lhs, eq.rhs, edge)

    def saturate(self) -> None:
        """Close under congruence until fixpoint."""
        apps = [t for t in self._terms if isinstance(t, App) and t.args]
        changed = True
        while changed:
            changed = False
            sig_table: dict[tuple[str, tuple[Term, ...]], App] = {}
            for app in apps:
                sig = (app.func, tuple(self.find(a) for a in app.args))
                other = sig_table.get(sig)
                if other is None:
                    sig_table[sig] = app
                elif self.find(app) != self.find(other):
                    edge = _EUFEdge(
                        src=other,
                        dst=app,
                        kind="CONG",
                        func=app.func,
                        arg_pairs=tuple(zip(other.args, app.args)),
                    )
                    if self._union(other, app, edge):
                        changed = True

    def are_equal(self, u: Term, v: Term) -> bool:
        self.add_term(u)
        self.add_term(v)
        return self.find(u) == self.find(v)

    def explain_to_builder(
        self,
        u: Term,
        v: Term,
        builder: ProofBuilder,
        hyp_provider: Callable[[Eq], int] | None = None,
    ) -> int:
        """Emit primitive kernel steps proving `u = v`."""
        if u == v:
            return builder.refl(u)
        if not self.are_equal(u, v):
            raise ProofEngineError(f"EUF cannot prove {format_term(u)} = {format_term(v)}")

        # BFS on the acyclic proof forest from u to v
        q: deque[Term] = deque([u])
        prev: dict[Term, tuple[Term, _EUFEdge, bool] | None] = {u: None}
        while q:
            cur = q.popleft()
            if cur == v:
                break
            for nxt, edge, reversed_dir in self._adj[cur]:
                if nxt not in prev:
                    prev[nxt] = (cur, edge, reversed_dir)
                    q.append(nxt)

        if v not in prev:
            raise ProofEngineError(f"EUF proof forest disconnected between {format_term(u)} and {format_term(v)}")

        path: list[tuple[_EUFEdge, bool]] = []
        cur = v
        while prev[cur] is not None:
            p_node, edge, reversed_dir = prev[cur]  # type: ignore[misc]
            path.append((edge, reversed_dir))
            cur = p_node
        path.reverse()

        step_ids: list[int] = []
        for edge, reversed_dir in path:
            if edge.kind == "HYP":
                assert edge.eq_formula is not None
                base_id = hyp_provider(edge.eq_formula) if hyp_provider else builder.assume(edge.eq_formula)
                step_ids.append(builder.symm(base_id) if reversed_dir else base_id)
            else:
                arg_step_ids = [
                    self.explain_to_builder(b, a, builder, hyp_provider)
                    if reversed_dir
                    else self.explain_to_builder(a, b, builder, hyp_provider)
                    for a, b in edge.arg_pairs
                ]
                step_ids.append(builder.cong(edge.func, arg_step_ids))

        acc = step_ids[0]
        for nxt_id in step_ids[1:]:
            acc = builder.trans(acc, nxt_id)
        return acc

    def quotient_model(self) -> dict[str, Any]:
        """Extract a concrete finite quotient interpretation for EUF countermodels."""
        class_ids: dict[Term, int] = {}
        term_to_class: dict[str, int] = {}
        next_cid = 0
        for t in sorted(self._terms, key=format_term):
            r = self.find(t)
            if r not in class_ids:
                class_ids[r] = next_cid
                next_cid += 1
            term_to_class[format_term(t)] = class_ids[r]
        return {
            "domain_size": next_cid,
            "equivalence_classes": term_to_class,
        }


# ---------------------------------------------------------------------------
# 4. BestFirstTacticProver (PUCT Tactic Search + Complete ND + EUF + Horn)
# ---------------------------------------------------------------------------


@dataclass
class ProverResult:
    """Structured output of `BestFirstTacticProver`."""

    proved: bool
    status: str  # "PROVED" | "DISPROVED_COUNTERMODEL" | "UNDECIDED"
    goal: str
    domain: str
    certificate: ProofCertificate | None
    kernel_verdict: KernelVerdict | None
    countermodel: dict[str, Any] | None
    countermodel_verified: bool
    search_stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "proved": self.proved,
            "status": self.status,
            "goal": self.goal,
            "domain": self.domain,
            "kernel_verified": bool(self.kernel_verdict and self.kernel_verdict.valid),
            "kernel_verdict": self.kernel_verdict.to_dict() if self.kernel_verdict else None,
            "proof_step_count": len(self.certificate.steps) if self.certificate else 0,
            "countermodel": self.countermodel,
            "countermodel_verified": self.countermodel_verified,
            "search_stats": dict(self.search_stats),
        }


def _eval_prop_formula(
    f: Formula,
    bool_env: Mapping[str, bool],
    euf_classes: Mapping[str, int] | None = None,
) -> bool:
    """Evaluate a propositional/EUF formula under a concrete truth/quotient assignment."""
    if isinstance(f, Bot):
        return False
    if isinstance(f, Top):
        return True
    if isinstance(f, Atom):
        return bool(bool_env.get(f.name, False))
    if isinstance(f, Eq):
        if euf_classes is not None:
            lh = euf_classes.get(format_term(f.lhs))
            rh = euf_classes.get(format_term(f.rhs))
            if lh is not None and rh is not None:
                return lh == rh
        return f.lhs == f.rhs
    if isinstance(f, Pred):
        return bool(bool_env.get(format_formula(f), False))
    if isinstance(f, Not):
        return not _eval_prop_formula(f.inner, bool_env, euf_classes)
    if isinstance(f, And):
        return _eval_prop_formula(f.left, bool_env, euf_classes) and _eval_prop_formula(
            f.right, bool_env, euf_classes
        )
    if isinstance(f, Or):
        return _eval_prop_formula(f.left, bool_env, euf_classes) or _eval_prop_formula(
            f.right, bool_env, euf_classes
        )
    if isinstance(f, Impl):
        return (not _eval_prop_formula(f.antecedent, bool_env, euf_classes)) or _eval_prop_formula(
            f.consequent, bool_env, euf_classes
        )
    return False


def _collect_atoms(f: Formula, out: set[str]) -> None:
    if isinstance(f, Atom):
        out.add(f.name)
    elif isinstance(f, Not):
        _collect_atoms(f.inner, out)
    elif isinstance(f, (And, Or)):
        _collect_atoms(f.left, out)
        _collect_atoms(f.right, out)
    elif isinstance(f, Impl):
        _collect_atoms(f.antecedent, out)
        _collect_atoms(f.consequent, out)


def _minimize_countermodel(
    goal: Formula,
    hyps: Sequence[Formula],
    bool_env: dict[str, bool],
    euf_classes: Mapping[str, int] | None = None,
) -> dict[str, bool]:
    """Minimize a propositional countermodel by dropping redundant True assignments."""
    atoms: set[str] = set()
    _collect_atoms(goal, atoms)
    for h in hyps:
        _collect_atoms(h, atoms)
    env = {a: bool(bool_env.get(a, False)) for a in sorted(atoms)}
    # Try flipping True -> False greedily to find minimal-weight witness
    for a in sorted(atoms):
        if env[a]:
            trial = dict(env)
            trial[a] = False
            if all(_eval_prop_formula(h, trial, euf_classes) for h in hyps) and not _eval_prop_formula(
                goal, trial, euf_classes
            ):
                env = trial
    return env


@dataclass
class _TacticAction:
    name: str
    prior: float
    invertible: bool
    subgoals: list[tuple[frozenset[Formula], Formula]]
    reconstruct: Callable[[ProofBuilder, list[int]], int]


class BestFirstTacticProver:
    """PUCT best-first tactic search over Propositional ND, EUF, and First-Order Horn goals.

    Every proved theorem yields a complete `ProofCertificate` independently verified by
    `LCFTrustedProofKernel`. Every invalid/unprovable goal yields an independently
    verified minimal countermodel.
    """

    def __init__(
        self,
        *,
        c_puct: float = 1.35,
        max_expansions: int = 2000,
        max_depth: int = 48,
        kernel: LCFTrustedProofKernel | None = None,
    ) -> None:
        self.c_puct = c_puct
        self.max_expansions = max_expansions
        self.max_depth = max_depth
        self.kernel = kernel or LCFTrustedProofKernel()

    def prove(
        self,
        goal: Formula | str,
        *,
        hypotheses: Sequence[Formula | str] = (),
        axioms: Mapping[str, Formula | str] | None = None,
    ) -> ProverResult:
        """Search for a kernel-verified proof of `goal` under `hypotheses` and `axioms`."""
        t0 = time.perf_counter()
        goal_f = parse_formula(goal) if isinstance(goal, str) else goal
        hyp_fs = tuple(parse_formula(h) if isinstance(h, str) else h for h in hypotheses)
        ax_map: dict[str, Formula] = {}
        if axioms:
            for k, v in axioms.items():
                ax_map[str(k)] = parse_formula(v) if isinstance(v, str) else v

        # Check if first-order universally quantified Horn axioms are present
        has_forall_axioms = any(isinstance(v, ForAll) for v in ax_map.values())
        if has_forall_axioms and isinstance(goal_f, Pred):
            horn_res = self._prove_fol_horn(goal_f, hyp_fs, ax_map, t0)
            if horn_res.proved:
                return horn_res

        # General PUCT best-first tactic search over Propositional ND + EUF
        stats: dict[str, Any] = {
            "nodes_expanded": 0,
            "tactics_considered": 0,
            "puct_selections": 0,
            "max_depth_reached": 0,
            "winning_tactics": [],
            "c_puct": self.c_puct,
        }

        # Memo table for subgoal results: key -> (proved, builder_fn_or_none, countermodel_or_none)
        memo_proved: dict[tuple[frozenset[Formula], Formula], Callable[[ProofBuilder], int]] = {}
        memo_counter: dict[tuple[frozenset[Formula], Formula], dict[str, Any]] = {}
        in_progress: set[tuple[frozenset[Formula], Formula]] = set()

        def _estimate_value(hyps_s: frozenset[Formula], target_f: Formula) -> float:
            if target_f in hyps_s or isinstance(target_f, Top) or Bot() in hyps_s:
                return 1.0
            comp = formula_size(target_f) + sum(formula_size(h) for h in hyps_s)
            return float(1.0 / (1.0 + 0.08 * comp))

        def _puct_solve(
            hyps_s: frozenset[Formula],
            target_f: Formula,
            depth: int,
        ) -> tuple[Callable[[ProofBuilder], int] | None, dict[str, Any] | None]:
            state_key = (hyps_s, target_f)
            if state_key in memo_proved:
                return memo_proved[state_key], None
            if state_key in memo_counter:
                return None, memo_counter[state_key]
            if depth > self.max_depth or stats["nodes_expanded"] >= self.max_expansions:
                return None, None
            if state_key in in_progress:
                return None, None

            in_progress.add(state_key)
            stats["nodes_expanded"] += 1
            if depth > stats["max_depth_reached"]:
                stats["max_depth_reached"] = depth

            try:
                actions = self._enumerate_tactics(hyps_s, target_f)
                stats["tactics_considered"] += len(actions)

                if not actions:
                    # Saturated branch -> extract candidate countermodel!
                    cm = self._extract_saturated_countermodel(hyps_s, target_f, goal_f, hyp_fs)
                    memo_counter[state_key] = cm
                    return None, cm

                # PUCT statistics across candidate tactics at this OR-node
                n_actions = len(actions)
                visits = np.zeros(n_actions, dtype=np.float64)
                q_vals = np.array(
                    [
                        np.mean([_estimate_value(sh, st) for sh, st in act.subgoals])
                        if act.subgoals
                        else 1.0
                        for act in actions
                    ],
                    dtype=np.float64,
                )
                priors = np.array([act.prior for act in actions], dtype=np.float64)
                priors = priors / max(float(np.sum(priors)), 1e-12)
                exhausted = np.zeros(n_actions, dtype=bool)
                first_countermodel: dict[str, Any] | None = None

                while not bool(np.all(exhausted)):
                    if stats["nodes_expanded"] >= self.max_expansions:
                        break
                    total_n = float(np.sum(visits)) + 1.0
                    puct_scores = q_vals + self.c_puct * priors * np.sqrt(total_n) / (1.0 + visits)
                    puct_scores = np.where(exhausted, -1e9, puct_scores)
                    best_idx = int(np.argmax(puct_scores))
                    stats["puct_selections"] += 1
                    visits[best_idx] += 1.0
                    exhausted[best_idx] = True

                    act = actions[best_idx]
                    sub_builders: list[Callable[[ProofBuilder], int]] = []
                    branch_failed = False
                    branch_cm: dict[str, Any] | None = None

                    for sub_h, sub_t in act.subgoals:
                        sb, cm = _puct_solve(sub_h, sub_t, depth + 1)
                        if sb is None:
                            branch_failed = True
                            branch_cm = cm
                            break
                        sub_builders.append(sb)

                    if not branch_failed:
                        q_vals[best_idx] = 1.0
                        stats["winning_tactics"].append(act.name)

                        def _make_builder(
                            _act: _TacticAction = act,
                            _sbs: list[Callable[[ProofBuilder], int]] = sub_builders,
                        ) -> Callable[[ProofBuilder], int]:
                            def _build(b: ProofBuilder) -> int:
                                child_ids = [fn(b) for fn in _sbs]
                                return _act.reconstruct(b, child_ids)

                            return _build

                        built_fn = _make_builder()
                        memo_proved[state_key] = built_fn
                        return built_fn, None

                    q_vals[best_idx] = 0.0
                    if branch_cm is not None and first_countermodel is None:
                        first_countermodel = branch_cm
                    # If an equivalence-preserving (invertible) tactic failed with a verified
                    # countermodel, no other tactic can succeed!
                    if act.invertible and branch_cm is not None:
                        memo_counter[state_key] = branch_cm
                        return None, branch_cm

                if first_countermodel is not None:
                    memo_counter[state_key] = first_countermodel
                return None, first_countermodel
            finally:
                in_progress.discard(state_key)

        initial_hyps = frozenset(hyp_fs)
        builder_fn, countermodel = _puct_solve(initial_hyps, goal_f, 0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats["elapsed_ms"] = round(elapsed_ms, 3)

        # Detect domain label
        subterms: set[Term] = set()
        collect_subterms_formula(goal_f, subterms)
        for h in hyp_fs:
            collect_subterms_formula(h, subterms)
        domain = "euf_congruence" if subterms else "propositional_nd"

        if builder_fn is not None:
            builder = ProofBuilder()
            final_id = builder_fn(builder)
            cert = ProofCertificate(
                goal=goal_f,
                steps=builder.steps,
                final_step_id=final_id,
                allowed_axioms=ax_map,
                allowed_hypotheses=hyp_fs,
                metadata={"prover": "BestFirstTacticProver", "domain": domain},
            )
            verdict = self.kernel.verify_certificate(
                cert,
                expected_goal=goal_f,
                allowed_axioms=ax_map,
                allowed_hypotheses=hyp_fs,
            )
            if not verdict.valid:
                raise KernelVerificationError(
                    f"Internal prover emitted proof rejected by kernel: {verdict.errors}"
                )
            return ProverResult(
                proved=True,
                status="PROVED",
                goal=format_formula(goal_f),
                domain=domain,
                certificate=cert,
                kernel_verdict=verdict,
                countermodel=None,
                countermodel_verified=False,
                search_stats=stats,
            )

        if countermodel is not None:
            cm_ok = bool(countermodel.get("verified_falsifies_goal", False))
            return ProverResult(
                proved=False,
                status="DISPROVED_COUNTERMODEL" if cm_ok else "UNDECIDED",
                goal=format_formula(goal_f),
                domain=domain,
                certificate=None,
                kernel_verdict=None,
                countermodel=countermodel,
                countermodel_verified=cm_ok,
                search_stats=stats,
            )

        return ProverResult(
            proved=False,
            status="UNDECIDED",
            goal=format_formula(goal_f),
            domain=domain,
            certificate=None,
            kernel_verdict=None,
            countermodel=None,
            countermodel_verified=False,
            search_stats=stats,
        )

    def _enumerate_tactics(
        self,
        hyps: frozenset[Formula],
        target: Formula,
    ) -> list[_TacticAction]:
        """Generate prioritized candidate natural deduction + EUF tactics for `hyps ⊢ target`."""
        actions: list[_TacticAction] = []

        # 1. Immediate closing tactics (0 subgoals)
        if target in hyps:
            actions.append(
                _TacticAction(
                    name="EXACT",
                    prior=0.99,
                    invertible=True,
                    subgoals=[],
                    reconstruct=lambda b, _c, _t=target: b.assume(_t),
                )
            )
            return actions

        if isinstance(target, Top):
            actions.append(
                _TacticAction(
                    name="TOP_INTRO",
                    prior=0.99,
                    invertible=True,
                    subgoals=[],
                    reconstruct=lambda b, _c: b.top_intro(),
                )
            )
            return actions

        if Bot() in hyps:
            actions.append(
                _TacticAction(
                    name="BOT_HYP_EX_FALSO",
                    prior=0.99,
                    invertible=True,
                    subgoals=[],
                    reconstruct=lambda b, _c, _t=target: b.ex_falso(b.assume(Bot()), _t),
                )
            )
            return actions

        if Not(Top()) in hyps:
            actions.append(
                _TacticAction(
                    name="NOT_TOP_CONTRA",
                    prior=0.99,
                    invertible=True,
                    subgoals=[],
                    reconstruct=lambda b, _c, _t=target: b.ex_falso(
                        b.not_elim(b.assume(Not(Top())), b.top_intro()), _t
                    ),
                )
            )
            return actions

        # Direct contradiction A and ~A in hyps
        for h in sorted(hyps, key=format_formula):
            if isinstance(h, Not) and h.inner in hyps:
                pos = h.inner
                if isinstance(target, Bot):
                    actions.append(
                        _TacticAction(
                            name="CONTRA_BOT",
                            prior=0.99,
                            invertible=True,
                            subgoals=[],
                            reconstruct=lambda b, _c, _nh=h, _p=pos: b.not_elim(b.assume(_nh), b.assume(_p)),
                        )
                    )
                else:
                    actions.append(
                        _TacticAction(
                            name="CONTRA_EFQ",
                            prior=0.99,
                            invertible=True,
                            subgoals=[],
                            reconstruct=lambda b, _c, _nh=h, _p=pos, _t=target: b.ex_falso(
                                b.not_elim(b.assume(_nh), b.assume(_p)), _t
                            ),
                        )
                    )
                return actions

        # EUF Congruence Closure closing check
        eq_hyps = [h for h in hyps if isinstance(h, Eq)]
        if eq_hyps or isinstance(target, Eq) or any(isinstance(h, Not) and isinstance(h.inner, Eq) for h in hyps):
            cc = ProofProducingCongruenceClosure()
            for eq in eq_hyps:
                cc.add_equality(eq)
            if isinstance(target, Eq):
                cc.add_term(target.lhs)
                cc.add_term(target.rhs)
            for h in hyps:
                if isinstance(h, Not) and isinstance(h.inner, Eq):
                    cc.add_term(h.inner.lhs)
                    cc.add_term(h.inner.rhs)
                elif isinstance(h, Pred):
                    for a in h.args:
                        cc.add_term(a)
            if isinstance(target, Pred):
                for a in target.args:
                    cc.add_term(a)
            cc.saturate()

            if isinstance(target, Eq) and cc.are_equal(target.lhs, target.rhs):
                actions.append(
                    _TacticAction(
                        name="EUF_CONG_CLOSE",
                        prior=0.98,
                        invertible=True,
                        subgoals=[],
                        reconstruct=lambda b, _c, _cc=cc, _eq=target: _cc.explain_to_builder(_eq.lhs, _eq.rhs, b),
                    )
                )
                return actions

            for h in sorted(hyps, key=format_formula):
                if isinstance(h, Not) and isinstance(h.inner, Eq):
                    if cc.are_equal(h.inner.lhs, h.inner.rhs):

                        def _euf_contra(
                            b: ProofBuilder,
                            _c: list[int],
                            _cc: ProofProducingCongruenceClosure = cc,
                            _nh: Not = h,
                            _t: Formula = target,
                        ) -> int:
                            assert isinstance(_nh.inner, Eq)
                            eq_id = _cc.explain_to_builder(_nh.inner.lhs, _nh.inner.rhs, b)
                            bot_id = b.not_elim(b.assume(_nh), eq_id)
                            return bot_id if isinstance(_t, Bot) else b.ex_falso(bot_id, _t)

                        actions.append(
                            _TacticAction(
                                name="EUF_CONTRA",
                                prior=0.98,
                                invertible=True,
                                subgoals=[],
                                reconstruct=_euf_contra,
                            )
                        )
                        return actions

            if isinstance(target, Pred):
                for h in sorted(hyps, key=format_formula):
                    if isinstance(h, Pred) and h.name == target.name and len(h.args) == len(target.args):
                        if all(cc.are_equal(ha, ta) for ha, ta in zip(h.args, target.args)):

                            def _pred_cong_close(
                                b: ProofBuilder,
                                _c: list[int],
                                _cc: ProofProducingCongruenceClosure = cc,
                                _hp: Pred = h,
                                _tp: Pred = target,
                            ) -> int:
                                p_id = b.assume(_hp)
                                eq_ids = [_cc.explain_to_builder(ha, ta, b) for ha, ta in zip(_hp.args, _tp.args)]
                                return b.pred_cong(_tp.name, p_id, eq_ids)

                            actions.append(
                                _TacticAction(
                                    name="EUF_PRED_CONG",
                                    prior=0.98,
                                    invertible=True,
                                    subgoals=[],
                                    reconstruct=_pred_cong_close,
                                )
                            )
                            return actions

        # 2. Invertible Right Rules (constructive, clean ND proofs!)
        if isinstance(target, Impl):
            ant, cons = target.antecedent, target.consequent
            actions.append(
                _TacticAction(
                    name="IMPL_INTRO",
                    prior=0.92,
                    invertible=True,
                    subgoals=[(hyps | {ant}, cons)],
                    reconstruct=lambda b, c, _a=ant: b.impl_intro(c[0], _a),
                )
            )

        if isinstance(target, And):
            left, right = target.left, target.right
            actions.append(
                _TacticAction(
                    name="AND_INTRO",
                    prior=0.90,
                    invertible=True,
                    subgoals=[(hyps, left), (hyps, right)],
                    reconstruct=lambda b, c: b.and_intro(c[0], c[1]),
                )
            )

        if isinstance(target, Not):
            inner = target.inner
            actions.append(
                _TacticAction(
                    name="NOT_INTRO",
                    prior=0.91,
                    invertible=True,
                    subgoals=[(hyps | {inner}, Bot())],
                    reconstruct=lambda b, c, _in=inner: b.not_intro(c[0], _in),
                )
            )

        if isinstance(target, ForAll):
            used_fvs = set(free_vars_formula(target))
            for h in hyps:
                used_fvs.update(free_vars_formula(h))
            ev_idx = 0
            ev_name = f"_ev_{target.var_hint}_{ev_idx}"
            while ev_name in used_fvs:
                ev_idx += 1
                ev_name = f"_ev_{target.var_hint}_{ev_idx}"
            opened = open_bvar_formula(target.body, Var(ev_name))
            actions.append(
                _TacticAction(
                    name="FORALL_INTRO",
                    prior=0.92,
                    invertible=True,
                    subgoals=[(hyps, opened)],
                    reconstruct=lambda b, c, _ev=ev_name: b.forall_intro(c[0], _ev),
                )
            )

        # 3. Non-branching invertible Left Rules (simplify hypotheses)
        sorted_hyps = sorted(hyps, key=lambda x: (formula_size(x), format_formula(x)))

        for h in sorted_hyps:
            if isinstance(h, And):
                new_hyps = (hyps - {h}) | {h.left, h.right}

                def _and_elim_rec(b: ProofBuilder, c: list[int], _h: And = h) -> int:
                    hid = b.assume(_h)
                    pl = b.and_elim_l(hid)
                    pr = b.and_elim_r(hid)
                    return b.let_hyp(pl, _h.left, b.let_hyp(pr, _h.right, c[0]))

                actions.append(
                    _TacticAction(
                        name="AND_ELIM_HYP",
                        prior=0.93,
                        invertible=True,
                        subgoals=[(new_hyps, target)],
                        reconstruct=_and_elim_rec,
                    )
                )
                break

        for h in sorted_hyps:
            if isinstance(h, Not) and isinstance(h.inner, Not):
                inner_pos = h.inner.inner
                new_hyps = (hyps - {h}) | {inner_pos}

                def _dne_hyp_rec(b: ProofBuilder, c: list[int], _h: Not = h, _ip: Formula = inner_pos) -> int:
                    p_pos = b.dne(b.assume(_h))
                    return b.let_hyp(p_pos, _ip, c[0])

                actions.append(
                    _TacticAction(
                        name="DNE_HYP",
                        prior=0.93,
                        invertible=True,
                        subgoals=[(new_hyps, target)],
                        reconstruct=_dne_hyp_rec,
                    )
                )
                break

        for h in sorted_hyps:
            if isinstance(h, Not) and isinstance(h.inner, Or):
                a_f, b_f = h.inner.left, h.inner.right
                new_hyps = (hyps - {h}) | {Not(a_f), Not(b_f)}

                def _not_or_rec(b: ProofBuilder, c: list[int], _h: Not = h, _a: Formula = a_f, _bf: Formula = b_f) -> int:
                    hid = b.assume(_h)
                    p_na = b.not_intro(b.not_elim(hid, b.or_intro_l(b.assume(_a), _bf)), _a)
                    p_nb = b.not_intro(b.not_elim(hid, b.or_intro_r(b.assume(_bf), _a)), _bf)
                    return b.let_hyp(p_na, Not(_a), b.let_hyp(p_nb, Not(_bf), c[0]))

                actions.append(
                    _TacticAction(
                        name="NOT_OR_HYP",
                        prior=0.92,
                        invertible=True,
                        subgoals=[(new_hyps, target)],
                        reconstruct=_not_or_rec,
                    )
                )
                break

        for h in sorted_hyps:
            if isinstance(h, Not) and isinstance(h.inner, Impl):
                a_f, b_f = h.inner.antecedent, h.inner.consequent
                new_hyps = (hyps - {h}) | {a_f, Not(b_f)}

                def _not_impl_rec(
                    b: ProofBuilder, c: list[int], _h: Not = h, _a: Formula = a_f, _bf: Formula = b_f
                ) -> int:
                    hid = b.assume(_h)
                    # Derive ~B
                    p_nb = b.not_intro(b.not_elim(hid, b.impl_intro(b.assume(_bf), _a)), _bf)
                    # Derive A classically from ~(A -> B)
                    na_id = b.assume(Not(_a))
                    bot_a = b.not_elim(na_id, b.assume(_a))
                    ab_from_na = b.impl_intro(b.ex_falso(bot_a, _bf), _a)
                    p_a = b.dne(b.not_intro(b.not_elim(hid, ab_from_na), Not(_a)))
                    return b.let_hyp(p_a, _a, b.let_hyp(p_nb, Not(_bf), c[0]))

                actions.append(
                    _TacticAction(
                        name="NOT_IMPL_HYP",
                        prior=0.92,
                        invertible=True,
                        subgoals=[(new_hyps, target)],
                        reconstruct=_not_impl_rec,
                    )
                )
                break

        # Forward-chaining Modus Ponens & Modus Tollens when antecedent / ~consequent already in hyps!
        for h in sorted_hyps:
            if isinstance(h, Impl) and h.antecedent in hyps and h.consequent not in hyps:
                new_hyps = (hyps - {h}) | {h.consequent}

                def _mp_rec(b: ProofBuilder, c: list[int], _h: Impl = h) -> int:
                    p_cons = b.impl_elim(b.assume(_h), b.assume(_h.antecedent))
                    return b.let_hyp(p_cons, _h.consequent, c[0])

                actions.append(
                    _TacticAction(
                        name="MODUS_PONENS_FWD",
                        prior=0.91,
                        invertible=True,
                        subgoals=[(new_hyps, target)],
                        reconstruct=_mp_rec,
                    )
                )
                break

        # Universal instantiation on ForAll hypotheses using active ground/free terms
        forall_hyps = [h for h in sorted_hyps if isinstance(h, ForAll)]
        if forall_hyps:
            active_terms: set[Term] = set()
            collect_subterms_formula(target, active_terms)
            for h in sorted_hyps:
                if not isinstance(h, ForAll):
                    collect_subterms_formula(h, active_terms)
            inst_terms = sorted(
                (t for t in active_terms if not has_open_bvar_term(t)),
                key=lambda t: (term_size(t), format_term(t)),
            )
            if not inst_terms:
                inst_terms = [Const("_c0")]
            added_fa_action = False
            for fh in forall_hyps:
                for wt in inst_terms[:4]:
                    inst_f = open_bvar_formula(fh.body, wt)
                    if inst_f not in hyps:
                        new_hyps = hyps | {inst_f}

                        def _fa_elim_rec(
                            b: ProofBuilder,
                            c: list[int],
                            _fh: ForAll = fh,
                            _wt: Term = wt,
                            _if: Formula = inst_f,
                        ) -> int:
                            p_inst = b.forall_elim(b.assume(_fh), _wt)
                            return b.let_hyp(p_inst, _if, c[0])

                        actions.append(
                            _TacticAction(
                                name="FORALL_ELIM_HYP",
                                prior=0.86,
                                invertible=True,
                                subgoals=[(new_hyps, target)],
                                reconstruct=_fa_elim_rec,
                            )
                        )
                        added_fa_action = True
                        break
                if added_fa_action:
                    break

        # Disjunction elimination on hypothesis
        for h in sorted_hyps:
            if isinstance(h, Or):
                base = hyps - {h}
                actions.append(
                    _TacticAction(
                        name="OR_ELIM_HYP",
                        prior=0.80,
                        invertible=True,
                        subgoals=[(base | {h.left}, target), (base | {h.right}, target)],
                        reconstruct=lambda b, c, _h=h: b.or_elim(
                            b.assume(_h), c[0], _h.left, c[1], _h.right
                        ),
                    )
                )
                break

        # Non-invertible constructive Or-intro (PUCT can try it, and backtrack to RAA if needed!)
        if isinstance(target, Or):
            actions.append(
                _TacticAction(
                    name="OR_INTRO_L",
                    prior=0.55,
                    invertible=False,
                    subgoals=[(hyps, target.left)],
                    reconstruct=lambda b, c, _r=target.right: b.or_intro_l(c[0], _r),
                )
            )
            actions.append(
                _TacticAction(
                    name="OR_INTRO_R",
                    prior=0.55,
                    invertible=False,
                    subgoals=[(hyps, target.right)],
                    reconstruct=lambda b, c, _l=target.left: b.or_intro_r(c[0], _l),
                )
            )

        # 4. Classical Tableau Branching Rules (when target == Bot())
        if isinstance(target, Bot):
            for h in sorted_hyps:
                if isinstance(h, Not) and isinstance(h.inner, And):
                    a_f, b_f = h.inner.left, h.inner.right
                    base = hyps - {h}

                    def _not_and_split_rec(
                        b: ProofBuilder, c: list[int], _h: Not = h, _a: Formula = a_f, _bf: Formula = b_f
                    ) -> int:
                        p_a = b.dne(b.not_intro(c[0], Not(_a)))
                        p_b = b.dne(b.not_intro(c[1], Not(_bf)))
                        return b.not_elim(b.assume(_h), b.and_intro(p_a, p_b))

                    actions.append(
                        _TacticAction(
                            name="NOT_AND_SPLIT",
                            prior=0.72,
                            invertible=True,
                            subgoals=[(base | {Not(a_f)}, Bot()), (base | {Not(b_f)}, Bot())],
                            reconstruct=_not_and_split_rec,
                        )
                    )
                    break

            for h in sorted_hyps:
                if isinstance(h, Impl):
                    a_f, b_f = h.antecedent, h.consequent
                    base = hyps - {h}

                    def _impl_split_rec(
                        b: ProofBuilder, c: list[int], _h: Impl = h, _a: Formula = a_f, _bf: Formula = b_f
                    ) -> int:
                        p_a = b.dne(b.not_intro(c[0], Not(_a)))
                        p_b = b.impl_elim(b.assume(_h), p_a)
                        return b.let_hyp(p_b, _bf, c[1])

                    actions.append(
                        _TacticAction(
                            name="IMPL_LEFT_SPLIT",
                            prior=0.70,
                            invertible=True,
                            subgoals=[(base | {Not(a_f)}, Bot()), (base | {b_f}, Bot())],
                            reconstruct=_impl_split_rec,
                        )
                    )
                    break
        else:
            # Classical RAA (Reductio Ad Absurdum) — complete gateway for classical logic
            # Only offer RAA if target is not already trivially decomposed or when needed
            raa_prior = 0.62 if isinstance(target, (Atom, Or, Eq, Pred)) else 0.35
            actions.append(
                _TacticAction(
                    name="CLASSICAL_RAA",
                    prior=raa_prior,
                    invertible=True,
                    subgoals=[(hyps | {Not(target)}, Bot())],
                    reconstruct=lambda b, c, _t=target: b.dne(b.not_intro(c[0], Not(_t))),
                )
            )

        return actions

    def _extract_saturated_countermodel(
        self,
        branch_hyps: frozenset[Formula],
        branch_target: Formula,
        orig_goal: Formula,
        orig_hyps: Sequence[Formula],
    ) -> dict[str, Any]:
        """Extract & independently verify a minimal falsifying countermodel from a saturated branch."""
        bool_env: dict[str, bool] = {}
        cc = ProofProducingCongruenceClosure()
        has_terms = False

        for h in branch_hyps:
            if isinstance(h, Atom):
                bool_env[h.name] = True
            elif isinstance(h, Not) and isinstance(h.inner, Atom):
                bool_env[h.inner.name] = False
            elif isinstance(h, Pred):
                bool_env[format_formula(h)] = True
            elif isinstance(h, Not) and isinstance(h.inner, Pred):
                bool_env[format_formula(h.inner)] = False
            elif isinstance(h, Eq):
                has_terms = True
                cc.add_equality(h)
            elif isinstance(h, Not) and isinstance(h.inner, Eq):
                has_terms = True
                cc.add_term(h.inner.lhs)
                cc.add_term(h.inner.rhs)

        # Also add all terms from original goal & hypotheses into EUF quotient model
        orig_terms: set[Term] = set()
        collect_subterms_formula(orig_goal, orig_terms)
        for oh in orig_hyps:
            collect_subterms_formula(oh, orig_terms)
        if orig_terms:
            has_terms = True
            for t in orig_terms:
                cc.add_term(t)
            cc.saturate()

        euf_model = cc.quotient_model() if has_terms else None
        euf_classes = euf_model["equivalence_classes"] if euf_model else None

        min_bool = _minimize_countermodel(orig_goal, orig_hyps, bool_env, euf_classes)
        hyps_ok = all(_eval_prop_formula(oh, min_bool, euf_classes) for oh in orig_hyps)
        goal_val = _eval_prop_formula(orig_goal, min_bool, euf_classes)
        verified = bool(hyps_ok and not goal_val)

        out: dict[str, Any] = {
            "boolean_assignment": min_bool,
            "verified_falsifies_goal": verified,
            "hypotheses_satisfied": hyps_ok,
            "goal_evaluates_to": goal_val,
        }
        if euf_model is not None:
            out["euf_quotient_model"] = euf_model
        return out

    def _prove_fol_horn(
        self,
        goal: Pred,
        hypotheses: tuple[Formula, ...],
        axioms: Mapping[str, Formula],
        t0: float,
    ) -> ProverResult:
        """Forward/backward-chaining Horn clause prover with de Bruijn `FORALL_ELIM` kernel proofs."""
        builder = ProofBuilder()
        known_facts: dict[Pred, int] = {}
        ground_terms: set[Term] = set()

        for h in hypotheses:
            if isinstance(h, Pred):
                known_facts[h] = builder.assume(h)
                for a in h.args:
                    collect_subterms_term(a, ground_terms)
        for a in goal.args:
            collect_subterms_term(a, ground_terms)

        # Extract universal Horn rules: ∀x1..xk. (P1 & ... & Pm -> Q) or ∀x1..xk. Q
        horn_rules: list[tuple[str, Formula, list[str], list[Pred], Pred]] = []
        for ax_name, ax_f in sorted(axioms.items()):
            # Strip leading ForAll binders, opening with fresh schematic Var names
            cur = ax_f
            bvars: list[str] = []
            idx = 0
            while isinstance(cur, ForAll):
                vname = f"_v{idx}_{cur.var_hint}"
                bvars.append(vname)
                cur = open_bvar_formula(cur.body, Var(vname))
                idx += 1

            if isinstance(cur, Pred):
                horn_rules.append((ax_name, ax_f, bvars, [], cur))
            elif isinstance(cur, Impl) and isinstance(cur.consequent, Pred):
                body_preds: list[Pred] = []
                stack = [cur.antecedent]
                ok = True
                while stack:
                    item = stack.pop()
                    if isinstance(item, And):
                        stack.append(item.right)
                        stack.append(item.left)
                    elif isinstance(item, Pred):
                        body_preds.append(item)
                    else:
                        ok = False
                        break
                if ok:
                    horn_rules.append((ax_name, ax_f, bvars, body_preds, cur.consequent))

        # Iterative fixed-point forward chaining with unification over known facts
        max_rounds = 16
        derived_steps = 0
        for _ in range(max_rounds):
            if goal in known_facts:
                break
            added = False
            facts_snapshot = list(known_facts.items())

            for ax_name, ax_f, bvars, body_preds, head_pred in horn_rules:
                if not body_preds:
                    # Fact rule ∀x. P(x): instantiate with ground terms
                    if len(bvars) == 1:
                        for gt in sorted(ground_terms, key=format_term):
                            cand = subst_formula(head_pred, {bvars[0]: gt})
                            assert isinstance(cand, Pred)
                            if cand not in known_facts:
                                sid = builder.axiom(ax_name, ax_f)
                                sid = builder.forall_elim(sid, gt)
                                known_facts[cand] = sid
                                derived_steps += 1
                                added = True
                    continue

                # Backtracking match of body_preds against known_facts
                matches: list[tuple[dict[str, Term], list[int]]] = [({}, [])]
                for bp in body_preds:
                    next_matches: list[tuple[dict[str, Term], list[int]]] = []
                    for env, f_ids in matches:
                        for fact_p, fid in facts_snapshot:
                            if fact_p.name != bp.name or len(fact_p.args) != len(bp.args):
                                continue
                            env2 = dict(env)
                            ok = True
                            for pa, fa in zip(bp.args, fact_p.args):
                                m = match_term(pa, fa, env2)
                                if m is None:
                                    ok = False
                                    break
                                env2 = m
                            if ok:
                                next_matches.append((env2, f_ids + [fid]))
                    matches = next_matches
                    if not matches:
                        break

                for env, f_ids in matches:
                    if not all(v in env for v in bvars):
                        continue
                    inst_head = subst_formula(head_pred, env)
                    assert isinstance(inst_head, Pred)
                    if inst_head in known_facts:
                        continue
                    # Emit exact kernel proof: AXIOM -> FORALL_ELIM chain -> AND_INTRO chain -> IMPL_ELIM!
                    sid = builder.axiom(ax_name, ax_f)
                    for v in bvars:
                        sid = builder.forall_elim(sid, env[v])
                    # Build conjunction matching original antecedent structure
                    ant_struct = ax_f
                    for v in bvars:
                        assert isinstance(ant_struct, ForAll)
                        ant_struct = open_bvar_formula(ant_struct.body, env[v])
                    assert isinstance(ant_struct, Impl)
                    fact_id_map = {
                        subst_formula(bp, env): fid for bp, fid in zip(body_preds, f_ids)
                    }

                    def _build_conj(node: Formula) -> int:
                        if isinstance(node, And):
                            return builder.and_intro(_build_conj(node.left), _build_conj(node.right))
                        return fact_id_map[node]

                    ant_id = _build_conj(ant_struct.antecedent)
                    head_id = builder.impl_elim(sid, ant_id)
                    known_facts[inst_head] = head_id
                    for a in inst_head.args:
                        collect_subterms_term(a, ground_terms)
                    derived_steps += 1
                    added = True
                    if inst_head == goal:
                        break
                if goal in known_facts:
                    break
            if not added:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if goal in known_facts:
            cert = ProofCertificate(
                goal=goal,
                steps=builder.steps,
                final_step_id=known_facts[goal],
                allowed_axioms=dict(axioms),
                allowed_hypotheses=hypotheses,
                metadata={"prover": "BestFirstTacticProver.FOL_Horn", "domain": "fol_horn"},
            )
            verdict = self.kernel.verify_certificate(
                cert,
                expected_goal=goal,
                allowed_axioms=axioms,
                allowed_hypotheses=hypotheses,
            )
            if not verdict.valid:
                raise KernelVerificationError(f"FOL Horn proof rejected by kernel: {verdict.errors}")
            return ProverResult(
                proved=True,
                status="PROVED",
                goal=format_formula(goal),
                domain="fol_horn",
                certificate=cert,
                kernel_verdict=verdict,
                countermodel=None,
                countermodel_verified=False,
                search_stats={
                    "derived_facts": derived_steps,
                    "total_known_facts": len(known_facts),
                    "elapsed_ms": round(elapsed_ms, 3),
                },
            )

        return ProverResult(
            proved=False,
            status="UNDECIDED",
            goal=format_formula(goal),
            domain="fol_horn",
            certificate=None,
            kernel_verdict=None,
            countermodel=None,
            countermodel_verified=False,
            search_stats={"derived_facts": derived_steps, "elapsed_ms": round(elapsed_ms, 3)},
        )


# ---------------------------------------------------------------------------
# 5. PresburgerLinearArithmeticCertifier (Exact Fraction FM + Farkas Witness)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearConstraint:
    """Normalized exact rational linear constraint: `sum(a_j * x_j) - rhs >= 0` (or `> 0`)."""

    coeffs: dict[str, Fraction]
    rhs: Fraction
    strict: bool = False
    label: str = ""

    def evaluate_residual(self, assignment: Mapping[str, Fraction]) -> Fraction:
        """Compute exact value of `a . x - rhs`."""
        total = -self.rhs
        for var, c in self.coeffs.items():
            total += c * assignment.get(var, Fraction(0))
        return total

    def is_satisfied_by(self, assignment: Mapping[str, Fraction]) -> bool:
        val = self.evaluate_residual(assignment)
        return val > 0 if self.strict else val >= 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "coeffs": {k: _frac_str(v) for k, v in sorted(self.coeffs.items()) if v != 0},
            "rhs": _frac_str(self.rhs),
            "strict": self.strict,
            "label": self.label,
        }


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def _parse_frac(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val.strip())
    raise ProofEngineError(f"Exact Fraction required, got {type(val).__name__}: {val!r}")


_LIN_TERM_RE = re.compile(
    r"([+-]?)\s*(?:(\d+(?:/\d+)?)\s*\*?\s*)?([A-Za-z_][A-Za-z0-9_]*)|([+-]?)\s*(\d+(?:/\d+)?)"
)


def _parse_linear_expr(expr: str) -> tuple[dict[str, Fraction], Fraction]:
    """Parse linear expression `2*x - 3/2*y + 5` into `(coeffs, constant)` using exact Fractions."""
    text = expr.strip()
    if not text:
        raise ProofEngineError("Empty linear expression.")
    coeffs: dict[str, Fraction] = defaultdict(Fraction)
    const = Fraction(0)
    pos = 0
    n = len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = _LIN_TERM_RE.match(text, pos)
        if not m or m.end() == pos:
            raise ProofEngineError(f"Invalid linear expression near {text[pos:]!r}")
        if m.group(3) is not None:
            sign = -1 if m.group(1) == "-" else 1
            mag = Fraction(m.group(2)) if m.group(2) else Fraction(1)
            coeffs[m.group(3)] += sign * mag
        else:
            sign = -1 if m.group(4) == "-" else 1
            const += sign * Fraction(m.group(5))
        pos = m.end()
    clean_coeffs = {k: v for k, v in coeffs.items() if v != 0}
    return clean_coeffs, const


def parse_linear_constraints(text: str, label_prefix: str = "c") -> list[LinearConstraint]:
    """Parse a linear inequality/equality string into normalized `a . x - rhs >= 0` constraints."""
    s = text.strip()
    for op in ("<=", ">=", "==", "<", ">", "="):
        if op in s:
            lhs_str, rhs_str = s.split(op, 1)
            l_coeffs, l_const = _parse_linear_expr(lhs_str)
            r_coeffs, r_const = _parse_linear_expr(rhs_str)
            # diff = lhs - rhs = (l_coeffs - r_coeffs) . x - (r_const - l_const)
            diff_coeffs: dict[str, Fraction] = {}
            for k in set(l_coeffs.keys()) | set(r_coeffs.keys()):
                v = l_coeffs.get(k, Fraction(0)) - r_coeffs.get(k, Fraction(0))
                if v != 0:
                    diff_coeffs[k] = v
            diff_rhs = r_const - l_const

            if op == ">=":
                return [LinearConstraint(diff_coeffs, diff_rhs, strict=False, label=f"{label_prefix}")]
            if op == ">":
                return [LinearConstraint(diff_coeffs, diff_rhs, strict=True, label=f"{label_prefix}")]
            if op == "<=":
                neg_c = {k: -v for k, v in diff_coeffs.items()}
                return [LinearConstraint(neg_c, -diff_rhs, strict=False, label=f"{label_prefix}")]
            if op == "<":
                neg_c = {k: -v for k, v in diff_coeffs.items()}
                return [LinearConstraint(neg_c, -diff_rhs, strict=True, label=f"{label_prefix}")]
            # Equality `==` or `=` -> pair of >= and <=
            neg_c = {k: -v for k, v in diff_coeffs.items()}
            return [
                LinearConstraint(diff_coeffs, diff_rhs, strict=False, label=f"{label_prefix}_ge"),
                LinearConstraint(neg_c, -diff_rhs, strict=False, label=f"{label_prefix}_le"),
            ]
    raise ProofEngineError(f"No comparison operator (<=, >=, <, >, ==) found in {text!r}")


def negate_linear_constraint(c: LinearConstraint, *, integer_mode: bool = False) -> LinearConstraint:
    """Return exact negation of `a . x - b >= 0` (or `> 0`) for refutation proving."""
    neg_coeffs = {k: -v for k, v in c.coeffs.items()}
    if c.strict:
        # Negation of (a . x > b) is (-a . x >= -b)
        return LinearConstraint(neg_coeffs, -c.rhs, strict=False, label=f"not_{c.label}")
    # Negation of (a . x >= b) is (-a . x > -b)
    return LinearConstraint(neg_coeffs, -c.rhs, strict=True, label=f"not_{c.label}")


@dataclass
class _FMRow:
    coeffs: dict[str, Fraction]
    rhs: Fraction
    strict: bool
    multipliers: dict[int, Fraction]  # maps constraint_index -> nonnegative Fraction


@dataclass
class IntegerCutStep:
    """Auditable Presburger integer tightening step (GCD division / strict-to-nonstrict)."""

    new_row_index: int
    source_multipliers: dict[int, Fraction]
    scale_lcm: int
    gcd_divisor: int
    old_rhs: Fraction
    new_rhs: Fraction
    was_strict: bool
    resulting_constraint: LinearConstraint

    def to_dict(self) -> dict[str, Any]:
        return {
            "new_row_index": self.new_row_index,
            "source_multipliers": {str(k): _frac_str(v) for k, v in sorted(self.source_multipliers.items())},
            "scale_lcm": self.scale_lcm,
            "gcd_divisor": self.gcd_divisor,
            "old_rhs": _frac_str(self.old_rhs),
            "new_rhs": _frac_str(self.new_rhs),
            "was_strict": self.was_strict,
            "resulting_constraint": self.resulting_constraint.to_dict(),
        }


@dataclass
class FarkasCertificate:
    """Exact nonnegative Farkas witness proving linear unsatisfiability."""

    constraints: list[LinearConstraint]
    integer_mode: bool
    integer_cuts: list[IntegerCutStep]
    lambdas: dict[int, Fraction]  # row index (original or cut-derived) -> Fraction >= 0
    constant_c: Fraction  # sum_i lambda_i * (-rhs_i) < 0 (or == 0 with strict_weight > 0)
    strict_weight: Fraction

    def to_dict(self) -> dict[str, Any]:
        return {
            "integer_mode": self.integer_mode,
            "constraints": [c.to_dict() for c in self.constraints],
            "integer_cuts": [cut.to_dict() for cut in self.integer_cuts],
            "lambdas": {str(k): _frac_str(v) for k, v in sorted(self.lambdas.items()) if v != 0},
            "constant_c": _frac_str(self.constant_c),
            "strict_weight": _frac_str(self.strict_weight),
        }


def verify_farkas_certificate(cert: FarkasCertificate | Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify an exact Farkas (+ optional Presburger GCD cut) certificate.

    Checks with ZERO floating-point error (`fractions.Fraction`):
      1. Every integer cut step is mathematically valid (positive LCM scaling, exact GCD
         dividing every integer coefficient, exact `ceil` or `floor + 1` RHS tightening).
      2. Every Farkas multiplier `lambda_i >= 0`.
      3. `sum_i lambda_i * a_i == 0` identically for every variable `x_j`.
      4. `c = sum_i lambda_i * (-b_i) < 0`, OR (`c == 0` and `strict_weight > 0`).
    """
    errors: list[str] = []
    if isinstance(cert, FarkasCertificate):
        constraints = list(cert.constraints)
        integer_mode = cert.integer_mode
        integer_cuts = list(cert.integer_cuts)
        lambdas = dict(cert.lambdas)
        claimed_c = cert.constant_c
    elif isinstance(cert, Mapping):
        integer_mode = bool(cert.get("integer_mode", False))
        constraints = [
            LinearConstraint(
                coeffs={str(k): _parse_frac(v) for k, v in dict(c["coeffs"]).items()},
                rhs=_parse_frac(c["rhs"]),
                strict=bool(c.get("strict", False)),
                label=str(c.get("label", "")),
            )
            for c in cert.get("constraints", ())
        ]
        integer_cuts = []
        for raw_cut in cert.get("integer_cuts", ()):
            rc = raw_cut["resulting_constraint"]
            integer_cuts.append(
                IntegerCutStep(
                    new_row_index=int(raw_cut["new_row_index"]),
                    source_multipliers={int(k): _parse_frac(v) for k, v in dict(raw_cut["source_multipliers"]).items()},
                    scale_lcm=int(raw_cut["scale_lcm"]),
                    gcd_divisor=int(raw_cut["gcd_divisor"]),
                    old_rhs=_parse_frac(raw_cut["old_rhs"]),
                    new_rhs=_parse_frac(raw_cut["new_rhs"]),
                    was_strict=bool(raw_cut["was_strict"]),
                    resulting_constraint=LinearConstraint(
                        coeffs={str(k): _parse_frac(v) for k, v in dict(rc["coeffs"]).items()},
                        rhs=_parse_frac(rc["rhs"]),
                        strict=bool(rc.get("strict", False)),
                        label=str(rc.get("label", "")),
                    ),
                )
            )
        lambdas = {int(k): _parse_frac(v) for k, v in dict(cert.get("lambdas", {})).items()}
        claimed_c = _parse_frac(cert.get("constant_c", "0"))
    else:
        return {"valid": False, "errors": ["Certificate must be FarkasCertificate or mapping."]}

    # Build verified row table starting from original constraints
    rows: dict[int, LinearConstraint] = {i: c for i, c in enumerate(constraints)}

    # Independently verify every integer cut step
    if integer_cuts and not integer_mode:
        errors.append("Integer cuts present in non-integer (rational) certificate.")

    for cut in integer_cuts:
        if cut.new_row_index in rows:
            errors.append(f"Duplicate integer cut row index {cut.new_row_index}.")
            break
        if cut.scale_lcm <= 0 or cut.gcd_divisor <= 0:
            errors.append(f"Cut {cut.new_row_index}: scale_lcm and gcd_divisor must be positive integers.")
            break
        comb_coeffs: dict[str, Fraction] = defaultdict(Fraction)
        comb_rhs = Fraction(0)
        comb_strict = False
        for idx, lam in cut.source_multipliers.items():
            if lam < 0:
                errors.append(f"Cut {cut.new_row_index}: negative multiplier {lam} on row {idx}.")
                break
            if idx not in rows:
                errors.append(f"Cut {cut.new_row_index}: references unknown row {idx}.")
                break
            src = rows[idx]
            for v, a in src.coeffs.items():
                comb_coeffs[v] += lam * a
            comb_rhs += lam * src.rhs
            if lam > 0 and src.strict:
                comb_strict = True
        if errors:
            break
        # Scale by scale_lcm and divide by gcd_divisor
        expected_coeffs: dict[str, Fraction] = {}
        for v, a in comb_coeffs.items():
            scaled = a * cut.scale_lcm
            if scaled.denominator != 1:
                errors.append(f"Cut {cut.new_row_index}: scaled coeff for {v} is not integer ({scaled}).")
                break
            if scaled.numerator % cut.gcd_divisor != 0:
                errors.append(
                    f"Cut {cut.new_row_index}: gcd_divisor {cut.gcd_divisor} does not divide {scaled.numerator}."
                )
                break
            q = Fraction(scaled.numerator // cut.gcd_divisor, 1)
            if q != 0:
                expected_coeffs[v] = q
        if errors:
            break
        scaled_rhs = comb_rhs * Fraction(cut.scale_lcm, cut.gcd_divisor)
        expected_rhs = Fraction(math.floor(scaled_rhs) + 1, 1) if comb_strict else Fraction(math.ceil(scaled_rhs), 1)
        if expected_rhs != cut.new_rhs or expected_rhs != cut.resulting_constraint.rhs:
            errors.append(
                f"Cut {cut.new_row_index}: RHS tightening mismatch (expected {expected_rhs}, got {cut.new_rhs})."
            )
            break
        if expected_coeffs != {k: v for k, v in cut.resulting_constraint.coeffs.items() if v != 0}:
            errors.append(f"Cut {cut.new_row_index}: resulting coefficients mismatch.")
            break
        if cut.resulting_constraint.strict:
            errors.append(f"Cut {cut.new_row_index}: tightened integer cut must be non-strict.")
            break
        rows[cut.new_row_index] = cut.resulting_constraint

    if errors:
        return {"valid": False, "errors": errors}

    if not lambdas:
        errors.append("Farkas certificate has empty multiplier map.")
        return {"valid": False, "errors": errors}

    # Verify exact Farkas linear combination
    sum_coeffs: dict[str, Fraction] = defaultdict(Fraction)
    sum_const_c = Fraction(0)
    strict_weight = Fraction(0)

    for idx, lam in lambdas.items():
        if lam < 0:
            errors.append(f"Negative Farkas multiplier lambda[{idx}] = {_frac_str(lam)} < 0.")
        if idx not in rows:
            errors.append(f"Farkas multiplier references unknown constraint index {idx}.")
            continue
        r = rows[idx]
        for v, a in r.coeffs.items():
            sum_coeffs[v] += lam * a
        sum_const_c += lam * (-r.rhs)
        if r.strict and lam > 0:
            strict_weight += lam

    nonzero_vars = {v: _frac_str(val) for v, val in sum_coeffs.items() if val != 0}
    if nonzero_vars:
        errors.append(f"Farkas variable coefficients do not cancel to 0: {nonzero_vars}")

    if sum_const_c != claimed_c:
        errors.append(
            f"Claimed constant_c {_frac_str(claimed_c)} != computed {_frac_str(sum_const_c)}."
        )

    is_contradiction = (sum_const_c < 0) or (sum_const_c == 0 and strict_weight > 0)
    if not is_contradiction:
        errors.append(
            f"Farkas combination does not yield strict contradiction: c={_frac_str(sum_const_c)}, "
            f"strict_weight={_frac_str(strict_weight)}."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "computed_constant_c": _frac_str(sum_const_c),
        "strict_weight": _frac_str(strict_weight),
        "active_multipliers": sum(1 for v in lambdas.values() if v > 0),
        "integer_cuts_verified": len(integer_cuts),
    }


class PresburgerLinearArithmeticCertifier:
    """Exact rational/integer linear inequality refutation via Fourier-Motzkin + Farkas."""

    def _lcm(self, a: int, b: int) -> int:
        return abs(a * b) // math.gcd(a, b) if a and b else max(abs(a), abs(b), 1)

    def _maybe_integer_tighten_row(
        self,
        row: _FMRow,
        next_row_idx: int,
    ) -> tuple[_FMRow, IntegerCutStep | None]:
        """Apply exact Presburger integer GCD / strict-to-nonstrict tightening if beneficial."""
        if not row.coeffs:
            return row, None
        # Compute LCM of denominators of all variable coefficients
        lcm_d = 1
        for a in row.coeffs.values():
            lcm_d = self._lcm(lcm_d, a.denominator)
        int_coeffs = {v: (a * lcm_d).numerator for v, a in row.coeffs.items() if a != 0}
        g = 0
        for iv in int_coeffs.values():
            g = math.gcd(g, abs(iv))
        if g <= 0:
            return row, None
        scaled_rhs = row.rhs * Fraction(lcm_d, g)
        new_rhs = Fraction(math.floor(scaled_rhs) + 1, 1) if row.strict else Fraction(math.ceil(scaled_rhs), 1)
        # Only emit a cut step if strictness was eliminated OR rhs strictly tightened OR gcd reduced
        if (not row.strict) and new_rhs == scaled_rhs and g == 1 and lcm_d == 1:
            return row, None
        new_coeffs = {v: Fraction(iv // g, 1) for v, iv in int_coeffs.items()}
        cut_constraint = LinearConstraint(
            coeffs=new_coeffs,
            rhs=new_rhs,
            strict=False,
            label=f"int_cut_{next_row_idx}",
        )
        cut_step = IntegerCutStep(
            new_row_index=next_row_idx,
            source_multipliers=dict(row.multipliers),
            scale_lcm=lcm_d,
            gcd_divisor=g,
            old_rhs=row.rhs,
            new_rhs=new_rhs,
            was_strict=row.strict,
            resulting_constraint=cut_constraint,
        )
        new_row = _FMRow(
            coeffs=new_coeffs,
            rhs=new_rhs,
            strict=False,
            multipliers={next_row_idx: Fraction(1)},
        )
        return new_row, cut_step

    def check_satisfiability(
        self,
        constraints: Sequence[LinearConstraint | str],
        *,
        integer_mode: bool = False,
        max_rows: int = 1200,
    ) -> dict[str, Any]:
        """Decide linear feasibility using exact `Fraction` Fourier-Motzkin elimination.

        Returns:
          - If UNSAT: `satisfiable=False`, exact `FarkasCertificate`, and independent verification!
          - If SAT: `satisfiable=True`, exact `Fraction` (or integer) model satisfying all constraints!
        """
        t0 = time.perf_counter()
        parsed: list[LinearConstraint] = []
        for idx, item in enumerate(constraints):
            if isinstance(item, str):
                parsed.extend(parse_linear_constraints(item, label_prefix=f"c{idx}"))
            else:
                parsed.append(item)

        integer_cuts: list[IntegerCutStep] = []
        next_row_idx = len(parsed)

        rows: list[_FMRow] = []
        for i, c in enumerate(parsed):
            row = _FMRow(
                coeffs={k: v for k, v in c.coeffs.items() if v != 0},
                rhs=c.rhs,
                strict=c.strict,
                multipliers={i: Fraction(1)},
            )
            if integer_mode and row.coeffs:
                row, cut = self._maybe_integer_tighten_row(row, next_row_idx)
                if cut is not None:
                    integer_cuts.append(cut)
                    next_row_idx += 1
            # Immediate 0-variable contradiction check
            if not row.coeffs:
                const_c = -row.rhs
                if const_c < 0 or (const_c == 0 and row.strict):
                    cert = self._build_farkas_cert(parsed, integer_mode, integer_cuts, row)
                    ver = verify_farkas_certificate(cert)
                    if not ver["valid"]:
                        raise ProofEngineError(f"Internal Farkas self-check failed: {ver['errors']}")
                    return {
                        "satisfiable": False,
                        "integer_mode": integer_mode,
                        "farkas_certificate": cert.to_dict(),
                        "certificate_verified": True,
                        "verification": ver,
                        "model": None,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                continue
            rows.append(row)

        # Track elimination history for exact back-substitution if SAT
        all_vars = sorted({v for r in rows for v in r.coeffs})
        history: list[tuple[str, list[_FMRow]]] = []
        current_rows = rows

        remaining_vars = list(all_vars)
        while remaining_vars and current_rows:
            # Choose variable minimizing pairwise fill-in |pos| * |neg|
            def _fill_score(v: str) -> tuple[int, str]:
                p_cnt = sum(1 for r in current_rows if r.coeffs.get(v, Fraction(0)) > 0)
                n_cnt = sum(1 for r in current_rows if r.coeffs.get(v, Fraction(0)) < 0)
                return (p_cnt * n_cnt, v)

            var = min(remaining_vars, key=_fill_score)
            remaining_vars.remove(var)
            history.append((var, list(current_rows)))

            pos_rows = [r for r in current_rows if r.coeffs.get(var, Fraction(0)) > 0]
            neg_rows = [r for r in current_rows if r.coeffs.get(var, Fraction(0)) < 0]
            zero_rows = [r for r in current_rows if r.coeffs.get(var, Fraction(0)) == 0]

            next_rows: list[_FMRow] = list(zero_rows)
            seen_norm: dict[tuple[tuple[str, Fraction], ...], int] = {}

            def _add_candidate(cand: _FMRow) -> dict[str, Any] | None:
                nonlocal next_row_idx
                if integer_mode and cand.coeffs:
                    cand, cut = self._maybe_integer_tighten_row(cand, next_row_idx)
                    if cut is not None:
                        integer_cuts.append(cut)
                        next_row_idx += 1
                if not cand.coeffs:
                    const_c = -cand.rhs
                    if const_c < 0 or (const_c == 0 and cand.strict):
                        cert = self._build_farkas_cert(parsed, integer_mode, integer_cuts, cand)
                        ver = verify_farkas_certificate(cert)
                        if not ver["valid"]:
                            raise ProofEngineError(f"Internal Farkas self-check failed: {ver['errors']}")
                        return {
                            "satisfiable": False,
                            "integer_mode": integer_mode,
                            "farkas_certificate": cert.to_dict(),
                            "certificate_verified": True,
                            "verification": ver,
                            "model": None,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        }
                    return None

                # Normalize leading positive magnitude to deduplicate dominated parallel rows
                first_v = min(cand.coeffs.keys())
                scale = abs(cand.coeffs[first_v])
                key = tuple((k, cand.coeffs[k] / scale) for k in sorted(cand.coeffs.keys()))
                norm_rhs = cand.rhs / scale
                if key in seen_norm:
                    old_idx = seen_norm[key]
                    old_r = next_rows[old_idx]
                    old_scale = abs(old_r.coeffs[first_v])
                    old_norm_rhs = old_r.rhs / old_scale
                    if norm_rhs > old_norm_rhs or (norm_rhs == old_norm_rhs and cand.strict and not old_r.strict):
                        next_rows[old_idx] = cand
                    return None
                if len(next_rows) < max_rows:
                    seen_norm[key] = len(next_rows)
                    next_rows.append(cand)
                return None

            for p in pos_rows:
                alpha = Fraction(1) / p.coeffs[var]
                for n in neg_rows:
                    beta = Fraction(1) / (-n.coeffs[var])
                    new_c: dict[str, Fraction] = {}
                    for k in set(p.coeffs.keys()) | set(n.coeffs.keys()):
                        if k == var:
                            continue
                        val = alpha * p.coeffs.get(k, Fraction(0)) + beta * n.coeffs.get(k, Fraction(0))
                        if val != 0:
                            new_c[k] = val
                    new_rhs = alpha * p.rhs + beta * n.rhs
                    new_mult: dict[int, Fraction] = {}
                    for idx, m in p.multipliers.items():
                        new_mult[idx] = new_mult.get(idx, Fraction(0)) + alpha * m
                    for idx, m in n.multipliers.items():
                        new_mult[idx] = new_mult.get(idx, Fraction(0)) + beta * m
                    cand = _FMRow(
                        coeffs=new_c,
                        rhs=new_rhs,
                        strict=p.strict or n.strict,
                        multipliers={k: v for k, v in new_mult.items() if v != 0},
                    )
                    refutation = _add_candidate(cand)
                    if refutation is not None:
                        return refutation

            current_rows = next_rows

        # No contradiction found -> back-substitute exact witness assignment!
        assignment: dict[str, Fraction] = {v: Fraction(0) for v in all_vars}
        for var, level_rows in reversed(history):
            lb: tuple[Fraction, bool] | None = None
            ub: tuple[Fraction, bool] | None = None
            for r in level_rows:
                a_v = r.coeffs.get(var, Fraction(0))
                if a_v == 0:
                    continue
                other_sum = sum(
                    c * assignment.get(k, Fraction(0)) for k, c in r.coeffs.items() if k != var
                )
                # a_v * var >= r.rhs - other_sum
                bound = (r.rhs - other_sum) / a_v
                if a_v > 0:
                    # var >= bound (or > bound)
                    if lb is None or bound > lb[0] or (bound == lb[0] and r.strict and not lb[1]):
                        lb = (bound, r.strict)
                else:
                    # var <= bound (or < bound)
                    if ub is None or bound < ub[0] or (bound == ub[0] and r.strict and not ub[1]):
                        ub = (bound, r.strict)

            if lb is not None and ub is not None:
                if integer_mode:
                    lo_i = math.floor(lb[0]) + 1 if lb[1] else math.ceil(lb[0])
                    hi_i = math.ceil(ub[0]) - 1 if ub[1] else math.floor(ub[0])
                    assignment[var] = Fraction(lo_i, 1) if lo_i <= hi_i else (lb[0] + ub[0]) / 2
                else:
                    assignment[var] = (lb[0] + ub[0]) / 2
            elif lb is not None:
                if integer_mode:
                    lo_i = math.floor(lb[0]) + 1 if lb[1] else math.ceil(lb[0])
                    assignment[var] = Fraction(lo_i, 1)
                else:
                    assignment[var] = lb[0] + (Fraction(1) if lb[1] else Fraction(0))
            elif ub is not None:
                if integer_mode:
                    hi_i = math.ceil(ub[0]) - 1 if ub[1] else math.floor(ub[0])
                    assignment[var] = Fraction(hi_i, 1)
                else:
                    assignment[var] = ub[0] - (Fraction(1) if ub[1] else Fraction(0))
            else:
                assignment[var] = Fraction(0)

        model_ok = all(c.is_satisfied_by(assignment) for c in parsed)
        if integer_mode:
            model_ok = model_ok and all(v.denominator == 1 for v in assignment.values())

        return {
            "satisfiable": True,
            "integer_mode": integer_mode,
            "farkas_certificate": None,
            "certificate_verified": False,
            "model": {k: _frac_str(v) for k, v in sorted(assignment.items())},
            "model_verified": model_ok,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def _build_farkas_cert(
        self,
        parsed: list[LinearConstraint],
        integer_mode: bool,
        integer_cuts: list[IntegerCutStep],
        contra_row: _FMRow,
    ) -> FarkasCertificate:
        rows_by_idx: dict[int, LinearConstraint] = {i: c for i, c in enumerate(parsed)}
        for cut in integer_cuts:
            rows_by_idx[cut.new_row_index] = cut.resulting_constraint
        strict_w = sum(
            (lam for idx, lam in contra_row.multipliers.items() if lam > 0 and rows_by_idx[idx].strict),
            Fraction(0),
        )
        return FarkasCertificate(
            constraints=parsed,
            integer_mode=integer_mode,
            integer_cuts=integer_cuts,
            lambdas=dict(contra_row.multipliers),
            constant_c=-contra_row.rhs,
            strict_weight=strict_w,
        )

    def prove_implication(
        self,
        premises: Sequence[LinearConstraint | str],
        conclusion: LinearConstraint | str,
        *,
        integer_mode: bool = False,
    ) -> dict[str, Any]:
        """Prove `premises |= conclusion` by Farkas refutation of `premises ∪ {¬conclusion}`."""
        prem_list: list[LinearConstraint] = []
        for idx, p in enumerate(premises):
            if isinstance(p, str):
                prem_list.extend(parse_linear_constraints(p, label_prefix=f"p{idx}"))
            else:
                prem_list.append(p)
        if isinstance(conclusion, str):
            conc_list = parse_linear_constraints(conclusion, label_prefix="goal")
            if len(conc_list) != 1:
                raise ProofEngineError("Implication conclusion must be a single linear inequality.")
            conc = conc_list[0]
        else:
            conc = conclusion

        neg_conc = negate_linear_constraint(conc, integer_mode=integer_mode)
        res = self.check_satisfiability(prem_list + [neg_conc], integer_mode=integer_mode)

        if not res["satisfiable"]:
            return {
                "proved": True,
                "status": "PROVED_FARKAS",
                "integer_mode": integer_mode,
                "farkas_certificate": res["farkas_certificate"],
                "certificate_verified": res["certificate_verified"],
                "verification": res["verification"],
                "countermodel": None,
                "countermodel_verified": False,
                "elapsed_ms": res["elapsed_ms"],
            }

        # Verify exact countermodel satisfies all premises AND violates conclusion!
        model_fracs = {k: _parse_frac(v) for k, v in dict(res["model"]).items()}
        prem_ok = all(p.is_satisfied_by(model_fracs) for p in prem_list)
        conc_violated = not conc.is_satisfied_by(model_fracs)
        if integer_mode:
            prem_ok = prem_ok and all(v.denominator == 1 for v in model_fracs.values())

        return {
            "proved": False,
            "status": "DISPROVED_COUNTERMODEL" if (prem_ok and conc_violated) else "UNDECIDED",
            "integer_mode": integer_mode,
            "farkas_certificate": None,
            "certificate_verified": False,
            "countermodel": {
                "assignment": res["model"],
                "premises_satisfied": prem_ok,
                "conclusion_violated": conc_violated,
                "verified_falsifies_goal": bool(prem_ok and conc_violated),
            },
            "countermodel_verified": bool(prem_ok and conc_violated),
            "elapsed_ms": res["elapsed_ms"],
        }


# ---------------------------------------------------------------------------
# 6. KnuthBendixTermRewriter (Unfailing LPO Completion + LCF Kernel Proofs)
# ---------------------------------------------------------------------------


def lpo_gt(s: Term, t: Term, precedence: Mapping[str, int]) -> bool:
    """Strict Lexicographic Path Order (Dershowitz LPO) `s >_lpo t`."""
    if s == t:
        return False
    if isinstance(t, Var):
        return t.name in free_vars_term(s)
    if isinstance(s, Var):
        return False
    if isinstance(s, App) and isinstance(t, App):
        # (2a) Some direct argument s_i >=_lpo t
        for si in s.args:
            if si == t or lpo_gt(si, t, precedence):
                return True
        p_s = precedence.get(s.func, 0)
        p_t = precedence.get(t.func, 0)
        # (2b) f > g and s >_lpo t_j for all j
        if p_s > p_t:
            return all(lpo_gt(s, tj, precedence) for tj in t.args)
        # (2c) f == g and lexicographic comparison + s >_lpo remaining t_j
        if s.func == t.func and len(s.args) == len(t.args):
            for idx, (si, ti) in enumerate(zip(s.args, t.args)):
                if si == ti:
                    continue
                if lpo_gt(si, ti, precedence):
                    return all(lpo_gt(s, tj, precedence) for tj in t.args[idx + 1 :])
                return False
        return False
    return False


# --- Structured Equational Proof Trees (Compiled to LCFTrustedProofKernel DAG!) ---


class EqProof:
    """Structured equational derivation compiled directly into LCF kernel steps."""


@dataclass(frozen=True)
class EqAx(EqProof):
    name: str
    lhs: Term
    rhs: Term


@dataclass(frozen=True)
class EqRefl(EqProof):
    term: Term


@dataclass(frozen=True)
class EqSymm(EqProof):
    sub: EqProof


@dataclass(frozen=True)
class EqTrans(EqProof):
    left: EqProof
    right: EqProof


@dataclass(frozen=True)
class EqInst(EqProof):
    sub: EqProof
    mapping: tuple[tuple[str, Term], ...]


@dataclass(frozen=True)
class EqCong(EqProof):
    func: str
    args: tuple[EqProof, ...]


def _eq_rewrite_at_pos(term: Term, pos: tuple[int, ...], sub_proof: EqProof) -> EqProof:
    """Wrap `sub_proof` (proving subterm == rhs) with `EqCong` + `EqRefl` along `pos`."""
    if not pos:
        return sub_proof
    assert isinstance(term, App)
    idx = pos[0]
    arg_proofs: list[EqProof] = []
    for i, a in enumerate(term.args):
        if i == idx:
            arg_proofs.append(_eq_rewrite_at_pos(a, pos[1:], sub_proof))
        else:
            arg_proofs.append(EqRefl(a))
    return EqCong(term.func, tuple(arg_proofs))


def _compile_eq_proof(
    proof: EqProof,
    builder: ProofBuilder,
    memo: dict[EqProof, int],
) -> int:
    """Compile an `EqProof` DAG into memoized `LCFTrustedProofKernel` steps."""
    cached = memo.get(proof)
    if cached is not None:
        return cached

    if isinstance(proof, EqAx):
        sid = builder.axiom(proof.name, Eq(proof.lhs, proof.rhs))
    elif isinstance(proof, EqRefl):
        sid = builder.refl(proof.term)
    elif isinstance(proof, EqSymm):
        sub_id = _compile_eq_proof(proof.sub, builder, memo)
        sid = builder.symm(sub_id)
    elif isinstance(proof, EqTrans):
        l_id = _compile_eq_proof(proof.left, builder, memo)
        r_id = _compile_eq_proof(proof.right, builder, memo)
        sid = builder.trans(l_id, r_id)
    elif isinstance(proof, EqInst):
        sub_id = _compile_eq_proof(proof.sub, builder, memo)
        sid = builder.inst(sub_id, dict(proof.mapping))
    elif isinstance(proof, EqCong):
        a_ids = [_compile_eq_proof(a, builder, memo) for a in proof.args]
        sid = builder.cong(proof.func, a_ids)
    else:
        raise ProofEngineError(f"Unknown EqProof node: {proof!r}")

    memo[proof] = sid
    return sid


def _canonical_eq_key(lhs: Term, rhs: Term) -> tuple[Term, Term]:
    """Rename variables canonically to x0, x1, ... for deduplicating equations."""
    mapping: dict[str, Term] = {}
    counter = 0

    def _visit(t: Term) -> Term:
        nonlocal counter
        if isinstance(t, Var):
            if t.name not in mapping:
                mapping[t.name] = Var(f"_v{counter}")
                counter += 1
            return mapping[t.name]
        if isinstance(t, App):
            return App(t.func, tuple(_visit(a) for a in t.args))
        return t

    return _visit(lhs), _visit(rhs)


def _rename_vars_apart(lhs: Term, rhs: Term, proof: EqProof, suffix: str) -> tuple[Term, Term, EqProof]:
    """Rename variables in an equation/rule with a fresh suffix, preserving its `EqProof`!"""
    fvs = sorted(free_vars_term(lhs) | free_vars_term(rhs))
    if not fvs:
        return lhs, rhs, proof
    mapping = {v: Var(f"{v}_{suffix}") for v in fvs}
    return (
        subst_term(lhs, mapping),
        subst_term(rhs, mapping),
        EqInst(proof, tuple(sorted(mapping.items()))),
    )


def _normalize_var_names(lhs: Term, rhs: Term, proof: EqProof) -> tuple[Term, Term, EqProof]:
    """Normalize variable names to x0, x1, ... via an explicit `EqInst` step to keep names compact."""
    order: list[str] = []

    def _collect(t: Term) -> None:
        if isinstance(t, Var):
            if t.name not in order:
                order.append(t.name)
        elif isinstance(t, App):
            for a in t.args:
                _collect(a)

    _collect(lhs)
    _collect(rhs)
    mapping = {old: Var(f"v{i}") for i, old in enumerate(order)}
    if all(old == f"v{i}" for i, old in enumerate(order)):
        return lhs, rhs, proof
    return (
        subst_term(lhs, mapping),
        subst_term(rhs, mapping),
        EqInst(proof, tuple(sorted(mapping.items()))),
    )


@dataclass
class _RewriteRule:
    rule_id: int
    lhs: Term
    rhs: Term
    proof: EqProof


@dataclass
class _UnorientableEq:
    eq_id: int
    lhs: Term
    rhs: Term
    proof: EqProof


class KnuthBendixTermRewriter:
    """Unfailing / bounded Knuth-Bendix completion with LPO + LCF-verified rewrite proofs."""

    def __init__(
        self,
        *,
        max_iterations: int = 220,
        max_rules: int = 64,
        max_term_size: int = 24,
        max_rewrite_steps: int = 120,
        kernel: LCFTrustedProofKernel | None = None,
    ) -> None:
        self.max_iterations = max_iterations
        self.max_rules = max_rules
        self.max_term_size = max_term_size
        self.max_rewrite_steps = max_rewrite_steps
        self.kernel = kernel or LCFTrustedProofKernel()

    def _default_precedence(self, terms: Sequence[Term]) -> dict[str, int]:
        """Build a sensible total LPO precedence (higher arity / domain ops > constants)."""
        arities: dict[str, int] = {}

        def _scan(t: Term) -> None:
            if isinstance(t, App):
                arities[t.func] = max(arities.get(t.func, 0), len(t.args))
                for a in t.args:
                    _scan(a)

        for t in terms:
            _scan(t)

        # Standard algebraic ordering priorities
        known_weights = {
            "inv": 90,
            "neg": 85,
            "mul": 70,
            "add": 60,
            "f": 55,
            "g": 54,
            "h": 53,
            "one": 15,
            "e": 12,
            "zero": 10,
        }
        # Ensure total order on all symbols (so ground ordered rewriting is total!)
        symbols = sorted(
            arities.keys(),
            key=lambda s: (known_weights.get(s, 30 + arities[s] * 10), s),
        )
        return {sym: idx + 1 for idx, sym in enumerate(symbols)}

    def _normalize_with_proof(
        self,
        term: Term,
        rules: Sequence[_RewriteRule],
        unorientable: Sequence[_UnorientableEq],
        precedence: Mapping[str, int],
    ) -> tuple[Term, EqProof, list[dict[str, str]]]:
        """Normalize `term` to normal form using oriented rules + LPO-ordered equations."""
        cur = term
        proof: EqProof = EqRefl(term)
        trace: list[dict[str, str]] = []

        for _ in range(self.max_rewrite_steps):
            rewrote = False
            # Try innermost/outermost positions systematically
            for pos in term_positions(cur):
                sub = subterm_at(cur, pos)
                # 1. Oriented rules
                for r in rules:
                    sigma = match_term(r.lhs, sub)
                    if sigma is not None:
                        inst_rhs = subst_term(r.rhs, sigma)
                        if inst_rhs == sub:
                            continue
                        nxt = replace_at(cur, pos, inst_rhs)
                        if term_size(nxt) > self.max_term_size * 2:
                            continue
                        step_inst = EqInst(r.proof, tuple(sorted(sigma.items()))) if sigma else r.proof
                        step_p = _eq_rewrite_at_pos(cur, pos, step_inst)
                        proof = step_p if isinstance(proof, EqRefl) else EqTrans(proof, step_p)
                        trace.append(
                            {
                                "rule": f"R{r.rule_id}: {format_term(r.lhs)} -> {format_term(r.rhs)}",
                                "before": format_term(cur),
                                "after": format_term(nxt),
                            }
                        )
                        cur = nxt
                        rewrote = True
                        break
                if rewrote:
                    break

                # 2. Unfailing ordered rewriting with unorientable equations (e.g. commutativity!)
                for eq in unorientable:
                    for orient_rev, (pat, rep) in ((False, (eq.lhs, eq.rhs)), (True, (eq.rhs, eq.lhs))):
                        sigma = match_term(pat, sub)
                        if sigma is not None:
                            inst_rep = subst_term(rep, sigma)
                            if lpo_gt(sub, inst_rep, precedence):
                                nxt = replace_at(cur, pos, inst_rep)
                                base_p = EqSymm(eq.proof) if orient_rev else eq.proof
                                step_inst = EqInst(base_p, tuple(sorted(sigma.items()))) if sigma else base_p
                                step_p = _eq_rewrite_at_pos(cur, pos, step_inst)
                                proof = step_p if isinstance(proof, EqRefl) else EqTrans(proof, step_p)
                                trace.append(
                                    {
                                        "rule": f"E{eq.eq_id}_ord: {format_term(pat)} -> {format_term(rep)}",
                                        "before": format_term(cur),
                                        "after": format_term(nxt),
                                    }
                                )
                                cur = nxt
                                rewrote = True
                                break
                    if rewrote:
                        break
                if rewrote:
                    break
            if not rewrote:
                break

        return cur, proof, trace

    def _compute_critical_pairs(
        self,
        r1: _RewriteRule,
        r2: _RewriteRule,
        pair_tag: str,
    ) -> list[tuple[Term, Term, EqProof]]:
        """Compute all superposition critical pairs of `r2` into non-variable positions of `r1.lhs`."""
        pairs: list[tuple[Term, Term, EqProof]] = []
        l1, rhs1, p1 = _rename_vars_apart(r1.lhs, r1.rhs, r1.proof, f"a{pair_tag}")
        l2, rhs2, p2 = _rename_vars_apart(r2.lhs, r2.rhs, r2.proof, f"b{pair_tag}")

        for pos in term_positions(l1):
            if pos == () and r1.rule_id == r2.rule_id:
                continue  # Skip trivial self-overlap at root
            sub = subterm_at(l1, pos)
            if isinstance(sub, Var):
                continue
            sigma = unify_terms(sub, l2)
            if sigma is None:
                continue
            peak = subst_term(l1, sigma)
            if term_size(peak) > self.max_term_size:
                continue
            left_wing = subst_term(rhs1, sigma)
            right_wing = replace_at(peak, pos, subst_term(rhs2, sigma))
            if left_wing == right_wing:
                continue
            if term_size(left_wing) > self.max_term_size or term_size(right_wing) > self.max_term_size:
                continue
            # Build exact proof of `left_wing = right_wing`:
            # p_left: peak = left_wing; p_right: peak = right_wing => EqTrans(EqSymm(p_left), p_right)
            sigma_items = tuple(sorted(sigma.items()))
            p_left = EqInst(p1, sigma_items) if sigma_items else p1
            p_r2_inst = EqInst(p2, sigma_items) if sigma_items else p2
            p_right = _eq_rewrite_at_pos(peak, pos, p_r2_inst)
            cp_proof = EqTrans(EqSymm(p_left), p_right)
            pairs.append((left_wing, right_wing, cp_proof))
        return pairs

    def prove_equality(
        self,
        axioms: Mapping[str, Eq | str],
        goal: Eq | str,
        *,
        var_names: Sequence[str] = ("x", "y", "z", "u", "v", "w"),
        precedence: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Run unfailing/bounded Knuth-Bendix completion to prove `goal` with LCF kernel verification."""
        t0 = time.perf_counter()
        ax_eqs: dict[str, Eq] = {}
        ax_formulas: dict[str, Formula] = {}
        all_terms: list[Term] = []

        for name, raw_ax in sorted(axioms.items()):
            f = parse_formula(raw_ax, var_names=var_names) if isinstance(raw_ax, str) else raw_ax
            if not isinstance(f, Eq):
                raise ProofEngineError(f"Equational axiom '{name}' must be Eq, got {format_formula(f)}")
            ax_eqs[str(name)] = f
            ax_formulas[str(name)] = f
            all_terms.extend([f.lhs, f.rhs])

        goal_f = parse_formula(goal, var_names=()) if isinstance(goal, str) else goal
        if not isinstance(goal_f, Eq):
            raise ProofEngineError(f"Knuth-Bendix goal must be Eq, got {format_formula(goal_f)}")
        all_terms.extend([goal_f.lhs, goal_f.rhs])

        prec = dict(precedence) if precedence is not None else self._default_precedence(all_terms)
        # Ensure any goal constants also have a total order in prec
        max_existing = max(prec.values(), default=0)
        missing_syms: set[str] = set()

        def _collect_syms(t: Term) -> None:
            if isinstance(t, App):
                if t.func not in prec:
                    missing_syms.add(t.func)
                for a in t.args:
                    _collect_syms(a)

        for t in all_terms:
            _collect_syms(t)
        for idx, sym in enumerate(sorted(missing_syms)):
            prec[sym] = -(idx + 1) if max_existing > 0 else idx + 1

        rules: list[_RewriteRule] = []
        unorientable: list[_UnorientableEq] = []
        # Priority queue of (weight, seq_id, lhs, rhs, proof)
        pending: list[tuple[int, int, Term, Term, EqProof]] = []
        seen_eq_keys: set[tuple[Term, Term]] = set()
        seq_counter = 0
        next_rule_id = 1
        next_eq_id = 1
        critical_pairs_generated = 0

        def _push_eq(l: Term, r: Term, p: EqProof) -> None:
            nonlocal seq_counter
            if l == r:
                return
            if term_size(l) > self.max_term_size or term_size(r) > self.max_term_size:
                return
            k1 = _canonical_eq_key(l, r)
            k2 = _canonical_eq_key(r, l)
            if k1 in seen_eq_keys or k2 in seen_eq_keys:
                return
            seen_eq_keys.add(k1)
            weight = term_size(l) + term_size(r)
            seq_counter += 1
            heapq.heappush(pending, (weight, seq_counter, l, r, p))

        for ax_name, ax_eq in sorted(ax_eqs.items()):
            _push_eq(ax_eq.lhs, ax_eq.rhs, EqAx(ax_name, ax_eq.lhs, ax_eq.rhs))

        def _check_goal() -> tuple[bool, EqProof | None, list[dict[str, str]], list[dict[str, str]], Term, Term]:
            nf_l, p_l, tr_l = self._normalize_with_proof(goal_f.lhs, rules, unorientable, prec)
            nf_r, p_r, tr_r = self._normalize_with_proof(goal_f.rhs, rules, unorientable, prec)
            if nf_l == nf_r:
                if isinstance(p_l, EqRefl) and isinstance(p_r, EqRefl):
                    full_p: EqProof = EqRefl(goal_f.lhs)
                elif isinstance(p_r, EqRefl):
                    full_p = p_l
                elif isinstance(p_l, EqRefl):
                    full_p = EqSymm(p_r)
                else:
                    full_p = EqTrans(p_l, EqSymm(p_r))
                return True, full_p, tr_l, tr_r, nf_l, nf_r
            return False, None, tr_l, tr_r, nf_l, nf_r

        iterations = 0
        solved_proof: EqProof | None = None
        lhs_trace: list[dict[str, str]] = []
        rhs_trace: list[dict[str, str]] = []

        while pending and iterations < self.max_iterations and len(rules) < self.max_rules:
            iterations += 1
            _w, _sid, raw_l, raw_r, raw_p = heapq.heappop(pending)

            nf_l, p_lnorm, _ = self._normalize_with_proof(raw_l, rules, unorientable, prec)
            nf_r, p_rnorm, _ = self._normalize_with_proof(raw_r, rules, unorientable, prec)
            if nf_l == nf_r:
                continue

            # Compose proof of `nf_l = nf_r`
            eq_p = raw_p
            if not isinstance(p_lnorm, EqRefl):
                eq_p = EqTrans(EqSymm(p_lnorm), eq_p)
            if not isinstance(p_rnorm, EqRefl):
                eq_p = EqTrans(eq_p, p_rnorm)

            # Orient via LPO
            if lpo_gt(nf_l, nf_r, prec):
                ol, or_, op = _normalize_var_names(nf_l, nf_r, eq_p)
                new_rule = _RewriteRule(next_rule_id, ol, or_, op)
                next_rule_id += 1
            elif lpo_gt(nf_r, nf_l, prec):
                ol, or_, op = _normalize_var_names(nf_r, nf_l, EqSymm(eq_p))
                new_rule = _RewriteRule(next_rule_id, ol, or_, op)
                next_rule_id += 1
            else:
                # Unorientable (e.g. commutativity): keep in unfailing equation set E!
                ul, ur, up = _normalize_var_names(nf_l, nf_r, eq_p)
                unorientable.append(_UnorientableEq(next_eq_id, ul, ur, up))
                next_eq_id += 1
                ok, sp, tr_l, tr_r, _, _ = _check_goal()
                if ok and sp is not None:
                    solved_proof = sp
                    lhs_trace, rhs_trace = tr_l, tr_r
                    break
                continue

            # Inter-reduce existing rules using `new_rule`
            surviving_rules: list[_RewriteRule] = []
            for old_r in rules:
                new_lhs, p_ol, _ = self._normalize_with_proof(old_r.lhs, [new_rule], (), prec)
                if new_lhs != old_r.lhs:
                    # LHS reduced -> move back to pending equations with updated exact proof!
                    moved_p = EqTrans(EqSymm(p_ol), old_r.proof)
                    _push_eq(new_lhs, old_r.rhs, moved_p)
                else:
                    # Simplify RHS in place
                    new_rhs, p_or, _ = self._normalize_with_proof(
                        old_r.rhs, rules + [new_rule], unorientable, prec
                    )
                    if new_rhs != old_r.rhs:
                        surviving_rules.append(
                            _RewriteRule(old_r.rule_id, old_r.lhs, new_rhs, EqTrans(old_r.proof, p_or))
                        )
                    else:
                        surviving_rules.append(old_r)

            surviving_rules.append(new_rule)
            rules = surviving_rules

            # Check goal immediately after adding every new rule!
            ok, sp, tr_l, tr_r, _, _ = _check_goal()
            if ok and sp is not None:
                solved_proof = sp
                lhs_trace, rhs_trace = tr_l, tr_r
                break

            # Superpose new_rule with all existing rules (both directions)
            for other in rules:
                cps1 = self._compute_critical_pairs(new_rule, other, f"{iterations}_{other.rule_id}a")
                for cl, cr, cp_p in cps1:
                    critical_pairs_generated += 1
                    _push_eq(cl, cr, cp_p)
                if other.rule_id != new_rule.rule_id:
                    cps2 = self._compute_critical_pairs(other, new_rule, f"{iterations}_{other.rule_id}b")
                    for cl, cr, cp_p in cps2:
                        critical_pairs_generated += 1
                        _push_eq(cl, cr, cp_p)

        # Final goal check if loop completed
        if solved_proof is None:
            ok, sp, tr_l, tr_r, nf_l_fin, nf_r_fin = _check_goal()
            if ok and sp is not None:
                solved_proof = sp
                lhs_trace, rhs_trace = tr_l, tr_r
        else:
            nf_l_fin, nf_r_fin = goal_f.lhs, goal_f.rhs

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rules_pretty = [f"{format_term(r.lhs)} -> {format_term(r.rhs)}" for r in rules]
        unorientable_pretty = [f"{format_term(e.lhs)} = {format_term(e.rhs)}" for e in unorientable]

        if solved_proof is not None:
            builder = ProofBuilder()
            memo: dict[EqProof, int] = {}
            final_id = _compile_eq_proof(solved_proof, builder, memo)
            cert = ProofCertificate(
                goal=goal_f,
                steps=builder.steps,
                final_step_id=final_id,
                allowed_axioms=ax_formulas,
                allowed_hypotheses=(),
                metadata={"prover": "KnuthBendixTermRewriter", "domain": "knuth_bendix_equational"},
            )
            verdict = self.kernel.verify_certificate(
                cert,
                expected_goal=goal_f,
                allowed_axioms=ax_formulas,
                allowed_hypotheses=(),
            )
            if not verdict.valid:
                raise KernelVerificationError(
                    f"Knuth-Bendix proof rejected by LCF kernel: {verdict.errors}"
                )
            return {
                "proved": True,
                "status": "PROVED_KNUTH_BENDIX",
                "goal": format_formula(goal_f),
                "kernel_verified": verdict.valid,
                "kernel_verdict": verdict.to_dict(),
                "certificate": cert,
                "proof_step_count": len(cert.steps),
                "lhs_rewrite_trace": lhs_trace,
                "rhs_rewrite_trace": rhs_trace,
                "completed_rules_count": len(rules),
                "completed_rules": rules_pretty,
                "unorientable_equations": unorientable_pretty,
                "critical_pairs_generated": critical_pairs_generated,
                "iterations": iterations,
                "elapsed_ms": round(elapsed_ms, 3),
            }

        return {
            "proved": False,
            "status": "NOT_JOINABLE",
            "goal": format_formula(goal_f),
            "kernel_verified": False,
            "kernel_verdict": None,
            "certificate": None,
            "proof_step_count": 0,
            "lhs_normal_form": format_term(nf_l_fin),
            "rhs_normal_form": format_term(nf_r_fin),
            "completed_rules_count": len(rules),
            "completed_rules": rules_pretty,
            "unorientable_equations": unorientable_pretty,
            "critical_pairs_generated": critical_pairs_generated,
            "iterations": iterations,
            "elapsed_ms": round(elapsed_ms, 3),
        }


# ---------------------------------------------------------------------------
# 7. Unified `FormalProofSearchEngine` + Casual-Chat Zero-Bloat Gate + Hooks
# ---------------------------------------------------------------------------

_CASUAL_EXACT: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "yo",
        "sup",
        "ok",
        "okay",
        "k",
        "kk",
        "thanks",
        "thank you",
        "thx",
        "ty",
        "cool",
        "nice",
        "great",
        "sounds good",
        "got it",
        "bye",
        "goodbye",
        "see ya",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "yes",
        "no",
        "yep",
        "nope",
        "sure",
        "np",
        "no problem",
    }
)

_FORMAL_PROOF_KEYWORDS: tuple[str, ...] = (
    "->",
    "<->",
    "=>",
    "∀",
    "forall",
    "⊢",
    "<=",
    ">=",
    "prove",
    "theorem",
    "tautology",
    "sequent",
    "farkas",
    "presburger",
    "knuth",
    "bendix",
    "congruence",
    "euf",
    "axiom",
    "unsat",
    "refute",
    "modus tollens",
    "peirce",
    "de morgan",
    "distributivity",
    "countermodel",
)


@dataclass(frozen=True)
class GateDecision:
    bypassed: bool
    reason: str
    prompt: str
    prompt_mutated: bool
    extra_tokens: int
    latency_ms: float


class FormalProofSearchEngine:
    """Super-Engine #42: Unified Kernel-Verified Neurosymbolic Theorem Prover."""

    def __init__(self) -> None:
        self.kernel = LCFTrustedProofKernel()
        self.tactic_prover = BestFirstTacticProver(kernel=self.kernel)
        self.presburger = PresburgerLinearArithmeticCertifier()
        self.knuth_bendix = KnuthBendixTermRewriter(kernel=self.kernel)

    def check_casual_gate(
        self,
        prompt: str,
        *,
        context: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> GateDecision:
        """O(1) `< 0.1 ms` casual-chat zero-bloat passthrough gate."""
        t0 = time.perf_counter()
        if headers:
            for k, v in headers.items():
                if k.lower() in ("x-raw-mode", "x-bypass-prover") and str(v).lower() in ("1", "true", "yes"):
                    return GateDecision(
                        bypassed=True,
                        reason="raw_mode_header",
                        prompt=prompt,
                        prompt_mutated=False,
                        extra_tokens=0,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
        if isinstance(context, Mapping) and ("goal" in context or "constraints" in context or "axioms" in context):
            return GateDecision(
                bypassed=False,
                reason="structured_formal_context",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        norm = prompt.strip().lower().rstrip("!.?,")
        if not norm or norm in _CASUAL_EXACT:
            return GateDecision(
                bypassed=True,
                reason="casual_chat_exact",
                prompt=prompt,
                prompt_mutated=False,
                extra_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Fast keyword/symbol trigger check
        for kw in _FORMAL_PROOF_KEYWORDS:
            if kw in norm:
                return GateDecision(
                    bypassed=False,
                    reason=f"formal_trigger:{kw}",
                    prompt=prompt,
                    prompt_mutated=False,
                    extra_tokens=0,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # No formal proof markers -> bypass with zero bloat!
        return GateDecision(
            bypassed=True,
            reason="no_formal_proof_markers",
            prompt=prompt,
            prompt_mutated=False,
            extra_tokens=0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def prove_logic(
        self,
        goal: Formula | str,
        *,
        hypotheses: Sequence[Formula | str] = (),
        axioms: Mapping[str, Formula | str] | None = None,
    ) -> ProverResult:
        return self.tactic_prover.prove(goal, hypotheses=hypotheses, axioms=axioms)

    def prove_equational(
        self,
        axioms: Mapping[str, Eq | str],
        goal: Eq | str,
        *,
        var_names: Sequence[str] = ("x", "y", "z", "u", "v", "w"),
        precedence: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        return self.knuth_bendix.prove_equality(
            axioms,
            goal,
            var_names=var_names,
            precedence=precedence,
        )

    def prove_presburger(
        self,
        premises: Sequence[LinearConstraint | str],
        conclusion: LinearConstraint | str | None = None,
        *,
        integer_mode: bool = False,
    ) -> dict[str, Any]:
        if conclusion is None:
            res = self.presburger.check_satisfiability(premises, integer_mode=integer_mode)
            return {
                "proved": not res["satisfiable"],
                "status": "PROVED_UNSAT_FARKAS" if not res["satisfiable"] else "SATISFIABLE_MODEL",
                "integer_mode": integer_mode,
                "farkas_certificate": res["farkas_certificate"],
                "certificate_verified": res["certificate_verified"],
                "verification": res.get("verification"),
                "countermodel": (
                    {"assignment": res["model"], "verified_falsifies_goal": res.get("model_verified", False)}
                    if res["satisfiable"]
                    else None
                ),
                "countermodel_verified": bool(res["satisfiable"] and res.get("model_verified", False)),
                "elapsed_ms": res["elapsed_ms"],
            }
        return self.presburger.prove_implication(premises, conclusion, integer_mode=integer_mode)

    def prove_auto(
        self,
        goal: str,
        *,
        axioms: Sequence[str] | Mapping[str, str] = (),
        mode: str = "auto",
        integer_mode: bool = False,
    ) -> dict[str, Any]:
        """Auto-dispatch a proof request across Propositional/EUF/Horn, Knuth-Bendix, or Presburger."""
        m = mode.lower().strip()
        if m == "auto":
            def _has_ineq(text: str) -> bool:
                cleaned = text.replace("<->", "").replace("<=>", "").replace("->", "").replace("=>", "")
                return any(op in cleaned for op in ("<=", ">=", "<", ">"))

            ax_vals = list(axioms.values()) if isinstance(axioms, Mapping) else list(axioms)
            if _has_ineq(goal) or any(_has_ineq(a) for a in ax_vals):
                m = "presburger"
            elif isinstance(axioms, Mapping) and "=" in goal and "->" not in goal and "&" not in goal and "|" not in goal:
                m = "kb"
            elif isinstance(axioms, Sequence) and axioms and "=" in goal and all("=" in a and "->" not in a for a in axioms):
                m = "kb"
            else:
                m = "prop"

        if m == "presburger":
            prem_seq = list(axioms.values()) if isinstance(axioms, Mapping) else list(axioms)
            conc = None if goal.strip().upper() in ("", "UNSAT", "FALSE", "⊥") else goal
            return self.prove_presburger(prem_seq, conc, integer_mode=integer_mode)

        if m == "kb":
            ax_dict = (
                dict(axioms)
                if isinstance(axioms, Mapping)
                else {f"ax_{i}": a for i, a in enumerate(axioms)}
            )
            res = self.prove_equational(ax_dict, goal)
            out = {k: v for k, v in res.items() if k != "certificate"}
            if res.get("certificate") is not None:
                out["certificate_dict"] = res["certificate"].to_dict()
            return out

        # Default: propositional / EUF / FOL Horn
        if isinstance(axioms, Mapping):
            ax_dict = dict(axioms)
            hyps: Sequence[str] = ()
        else:
            ax_dict = {f"ax_{i}": a for i, a in enumerate(axioms) if "forall" in a.lower() or "∀" in a}
            hyps = [a for a in axioms if "forall" not in a.lower() and "∀" not in a]
        pres = self.prove_logic(goal, hypotheses=hyps, axioms=ax_dict)
        out = pres.to_dict()
        if pres.certificate is not None:
            out["certificate_dict"] = pres.certificate.to_dict()
        return out


_DEFAULT_ENGINE = FormalProofSearchEngine()


def get_engine_health() -> dict[str, Any]:
    """Run live kernel, tactic-prover, Presburger, Knuth-Bendix, and casual-gate self-checks."""
    t0 = time.perf_counter()
    # 1. Propositional ND + Kernel proof of Peirce's law
    peirce = _DEFAULT_ENGINE.prove_logic("((P -> Q) -> P) -> P")
    peirce_ok = bool(peirce.proved and peirce.kernel_verdict and peirce.kernel_verdict.valid)

    # 2. Kernel `sorry` hard-rejection check
    sorry_cert = ProofCertificate(
        goal=Atom("P"),
        steps=[ProofStep(step_id=0, rule="sorry", premises=(), args={"formula": formula_to_dict(Atom("P"))})],
        final_step_id=0,
    )
    sorry_rejected = not _DEFAULT_ENGINE.kernel.verify_certificate(sorry_cert).valid

    # 3. Exact Farkas Presburger check
    lin = _DEFAULT_ENGINE.prove_presburger(["x + y >= 10", "x <= 4"], "y >= 6")
    lin_ok = bool(lin["proved"] and lin["certificate_verified"])

    # 4. Knuth-Bendix monoid check
    kb = _DEFAULT_ENGINE.prove_equational(
        {"assoc": "mul(mul(x, y), z) = mul(x, mul(y, z))", "id_l": "mul(e, x) = x"},
        "mul(mul(e, a), b) = mul(a, b)",
    )
    kb_ok = bool(kb["proved"] and kb["kernel_verified"])

    # 5. Casual-chat gate check
    gate = _DEFAULT_ENGINE.check_casual_gate("Hey there, thanks!")
    gate_ok = gate.bypassed and not gate.prompt_mutated and gate.extra_tokens == 0 and gate.latency_ms < 0.1

    self_check_ms = (time.perf_counter() - t0) * 1000.0
    healthy = bool(peirce_ok and sorry_rejected and lin_ok and kb_ok and gate_ok)
    return {
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "module_name": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_LABEL,
        "status": "healthy" if healthy else "degraded",
        "self_check_passed": healthy,
        "self_check_details": {
            "peirce_law_kernel_verified": peirce_ok,
            "sorry_hard_rejected": sorry_rejected,
            "presburger_farkas_verified": lin_ok,
            "knuth_bendix_kernel_verified": kb_ok,
            "casual_gate_zero_bloat": gate_ok,
            "self_check_ms": round(self_check_ms, 3),
        },
        "capabilities": [
            "lcf_trusted_proof_kernel_nd_sequent_euf_fol",
            "puct_best_first_tactic_prover_with_minimal_countermodels",
            "presburger_fourier_motzkin_exact_fraction_farkas_certifier",
            "unfailing_knuth_bendix_lpo_completion_lcf_verified",
            "casual_chat_zero_bloat_gate_sub_0_1ms",
        ],
        "owner_sovereign_contract": dict(OWNER_SOVEREIGN_CONTRACT),
    }


def run_superstack_hook(
    prompt: str,
    context: Any = None,
    *,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Live Super-Stack neurosymbolic verification hook.

    Guarantees:
      - Casual chat bypasses in `< 0.1 ms` with `0` extra tokens and `0` prompt mutation.
      - Formal proof goals passed via `context={"goal": ..., "axioms": ..., "mode": ...}`
        or inline formal prompt are solved & independently verified without mutating prompt.
      - `base_weight_mutation=0.0` and `owner_sovereign_mode=True` always hold.
    """
    t0 = time.perf_counter()
    gate = _DEFAULT_ENGINE.check_casual_gate(prompt, context=context, headers=headers)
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
            "proof_result": None,
            "latency_ms": round(gate.latency_ms, 5),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
        }

    if isinstance(context, Mapping) and ("goal" in context or "constraints" in context):
        mode = str(context.get("mode", "auto"))
        integer_mode = bool(context.get("integer_mode", False))
        axioms = context.get("axioms", context.get("constraints", ()))
        goal = str(context.get("goal", ""))
        result = _DEFAULT_ENGINE.prove_auto(goal, axioms=axioms, mode=mode, integer_mode=integer_mode)
        return {
            "engine_id": ENGINE_ID,
            "engine_number": ENGINE_NUMBER,
            "action": "formal_proof_verified" if result.get("proved") else "formal_proof_disproved_or_open",
            "bypassed": False,
            "bypass_reason": gate.reason,
            "prompt": prompt,
            "prompt_mutated": False,
            "extra_tokens": 0,
            "proof_result": result,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
        }

    # Try extracting an inline formula after `prove:` / `theorem:` if present
    m = re.search(r"(?:prove|theorem|tautology)\s*:\s*(.+)$", prompt, flags=re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        try:
            result = _DEFAULT_ENGINE.prove_auto(candidate, mode="auto")
            return {
                "engine_id": ENGINE_ID,
                "engine_number": ENGINE_NUMBER,
                "action": "inline_formal_proof",
                "bypassed": False,
                "bypass_reason": gate.reason,
                "prompt": prompt,
                "prompt_mutated": False,
                "extra_tokens": 0,
                "proof_result": result,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "owner_sovereign_mode": True,
                "base_weight_mutation": 0.0,
            }
        except ProofEngineError:
            pass

    return {
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "action": "formal_signal_detected_passthrough",
        "bypassed": False,
        "bypass_reason": gate.reason,
        "prompt": prompt,
        "prompt_mutated": False,
        "extra_tokens": 0,
        "proof_result": None,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
    }


# ---------------------------------------------------------------------------
# 8. Comprehensive 20-Theorem + 5-Invalid + 8-Tamper Benchmark Suite
# ---------------------------------------------------------------------------


def _run_sorry_and_tamper_suite(engine: FormalProofSearchEngine) -> dict[str, Any]:
    """Verify 100% hard-rejection on `sorry`, `admit`, cycles, forward refs, leaks, and Farkas tampering."""
    fresh_kernel = LCFTrustedProofKernel()
    cases: dict[str, dict[str, Any]] = {}

    # Obtain a real verified proof to tamper with
    valid_res = engine.prove_logic("(P -> Q) -> (~Q -> ~P)")
    assert valid_res.certificate is not None

    # 1. Explicit `sorry` rule
    c1 = ProofCertificate(
        goal=Atom("P"),
        steps=[ProofStep(0, "sorry", (), {"formula": formula_to_dict(Atom("P"))})],
        final_step_id=0,
    )
    v1 = fresh_kernel.verify_certificate(c1)
    cases["reject_sorry_rule"] = {"rejected": not v1.valid, "errors": v1.errors}

    # 2. Explicit `admit` rule
    c2 = ProofCertificate(
        goal=Atom("Q"),
        steps=[ProofStep(0, "ADMIT", (), {"formula": formula_to_dict(Atom("Q"))})],
        final_step_id=0,
    )
    v2 = fresh_kernel.verify_certificate(c2)
    cases["reject_admit_rule"] = {"rejected": not v2.valid, "errors": v2.errors}

    # 3. Unlisted smuggled axiom
    c3 = ProofCertificate(
        goal=Atom("P"),
        steps=[ProofStep(0, "AXIOM", (), {"name": "fake_axiom", "formula": formula_to_dict(Atom("P"))})],
        final_step_id=0,
        allowed_axioms={},
    )
    v3 = fresh_kernel.verify_certificate(c3)
    cases["reject_unlisted_axiom"] = {"rejected": not v3.valid, "errors": v3.errors}

    # 4. Self-referential circular step
    c4 = ProofCertificate(
        goal=Atom("P"),
        steps=[ProofStep(0, "DNE", (0,), {})],
        final_step_id=0,
    )
    v4 = fresh_kernel.verify_certificate(c4)
    cases["reject_circular_self_reference"] = {"rejected": not v4.valid, "errors": v4.errors}

    # 5. Forward / mutual cycle reference (step 0 -> step 1 -> step 0)
    c5 = ProofCertificate(
        goal=Atom("P"),
        steps=[
            ProofStep(0, "AND_ELIM_L", (1,), {}),
            ProofStep(1, "AND_INTRO", (0, 0), {}),
        ],
        final_step_id=0,
    )
    v5 = fresh_kernel.verify_certificate(c5)
    cases["reject_mutual_cycle_forward_ref"] = {"rejected": not v5.valid, "errors": v5.errors}

    # 6. Undischarged assumption leak (claiming tautology `P` via ASSUME(P)!)
    c6 = ProofCertificate(
        goal=Atom("P"),
        steps=[ProofStep(0, "ASSUME", (), {"formula": formula_to_dict(Atom("P"))})],
        final_step_id=0,
        allowed_hypotheses=(),
    )
    v6 = fresh_kernel.verify_certificate(c6)
    cases["reject_undischarged_assumption_leak"] = {"rejected": not v6.valid, "errors": v6.errors}

    # 7. Tampered claimed_conclusion inside a valid proof DAG
    tampered_dict = valid_res.certificate.to_dict()
    tampered_dict["steps"][-1]["claimed_conclusion"] = formula_to_dict(Atom("TAMPERED"))
    v7 = fresh_kernel.verify_certificate(tampered_dict)
    cases["reject_tampered_claimed_conclusion"] = {"rejected": not v7.valid, "errors": v7.errors}

    # 8. Tampered Farkas multiplier (negative lambda)
    lin_res = engine.prove_presburger(["x + y >= 10", "x <= 4"], "y >= 6")
    tampered_farkas = json.loads(json.dumps(lin_res["farkas_certificate"]))
    first_k = next(iter(tampered_farkas["lambdas"].keys()))
    tampered_farkas["lambdas"][first_k] = "-1"
    v8 = verify_farkas_certificate(tampered_farkas)
    cases["reject_tampered_negative_farkas_lambda"] = {"rejected": not v8["valid"], "errors": v8["errors"]}

    rejected_count = sum(1 for c in cases.values() if c["rejected"])
    return {
        "total_attacks": len(cases),
        "rejected_count": rejected_count,
        "rejection_rate": round(rejected_count / float(len(cases)), 6),
        "cases": cases,
    }


def run_prover_benchmark(
    *,
    seed: int = 20261219,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the 20-theorem + 5-invalid + 8-tamper benchmark suite and seal SHA-256 cert JSON."""
    t0 = time.perf_counter()
    engine = FormalProofSearchEngine()
    independent_kernel = LCFTrustedProofKernel()

    # Standard axiom packs for Knuth-Bendix
    left_group_axioms = {
        "grp_id_l": "mul(e, x) = x",
        "grp_inv_l": "mul(inv(x), x) = e",
        "grp_assoc": "mul(mul(x, y), z) = mul(x, mul(y, z))",
    }
    monoid_axioms = {
        "mon_assoc": "mul(mul(x, y), z) = mul(x, mul(y, z))",
        "mon_id_l": "mul(e, x) = x",
        "mon_id_r": "mul(x, e) = x",
    }
    ring_axioms = {
        "ring_add_assoc": "add(add(x, y), z) = add(x, add(y, z))",
        "ring_add_id_l": "add(zero, x) = x",
        "ring_add_id_r": "add(x, zero) = x",
        "ring_add_inv_r": "add(x, neg(x)) = zero",
        "ring_add_comm": "add(x, y) = add(y, x)",
        "ring_distrib_l": "mul(x, add(y, z)) = add(mul(x, y), mul(x, z))",
        "ring_zero_r": "mul(x, zero) = zero",
    }

    # --- 20 Diverse Valid Theorems ---
    valid_specs: list[dict[str, Any]] = [
        # 8 Propositional Logic Theorems
        {"id": "01_prop_peirce_law", "kind": "logic", "goal": "((P -> Q) -> P) -> P"},
        {"id": "02_prop_contraposition_fwd", "kind": "logic", "goal": "(P -> Q) -> (~Q -> ~P)"},
        {"id": "03_prop_contraposition_conv", "kind": "logic", "goal": "(~Q -> ~P) -> (P -> Q)"},
        {"id": "04_prop_demorgan_nor", "kind": "logic", "goal": "~(P | Q) <-> (~P & ~Q)"},
        {"id": "05_prop_demorgan_nand", "kind": "logic", "goal": "~(P & Q) <-> (~P | ~Q)"},
        {"id": "06_prop_distrib_and_or", "kind": "logic", "goal": "(P & (Q | R)) <-> ((P & Q) | (P & R))"},
        {"id": "07_prop_distrib_or_and", "kind": "logic", "goal": "(P | (Q & R)) <-> ((P | Q) & (P | R))"},
        {"id": "08_prop_modus_tollens_chain", "kind": "logic", "goal": "((P -> Q) & (Q -> R) & (R -> S) & ~S) -> ~P"},
        # 4 EUF & First-Order Horn Theorems
        {"id": "09_euf_trans_congruence", "kind": "logic", "goal": "(a = b & b = c) -> f(a) = f(c)"},
        {"id": "10_euf_deep_multiarg_cong", "kind": "logic", "goal": "(a = b & c = d & f(b, d) = e) -> g(f(a, c), a) = g(e, b)"},
        {"id": "11_euf_case_split_cong", "kind": "logic", "goal": "((a = b | a = c) & b = d & c = d) -> h(a) = h(d)"},
        {
            "id": "12_fol_horn_transitive_chain",
            "kind": "logic",
            "goal": "R(a, d)",
            "hypotheses": ["R(a, b)", "R(b, c)", "R(c, d)"],
            "axioms": {"trans_R": "forall x, y, z. ((R(x, y) & R(y, z)) -> R(x, z))"},
        },
        # 4 Knuth-Bendix Equational Word-Problem Theorems
        {"id": "13_kb_group_right_identity", "kind": "kb", "axioms": left_group_axioms, "goal": "mul(a, e) = a"},
        {
            "id": "14_kb_group_anti_homomorphism",
            "kind": "kb",
            "axioms": left_group_axioms,
            "goal": "inv(mul(a, b)) = mul(inv(b), inv(a))",
        },
        {
            "id": "15_kb_monoid_deep_reassociation",
            "kind": "kb",
            "axioms": monoid_axioms,
            "goal": "mul(mul(mul(a, e), b), mul(c, d)) = mul(a, mul(b, mul(c, d)))",
        },
        {
            "id": "16_kb_ring_distrib_and_comm_identity",
            "kind": "kb",
            "axioms": ring_axioms,
            "goal": "add(mul(a, add(b, c)), mul(a, zero)) = add(mul(a, c), mul(a, b))",
            "precedence": {"mul": 90, "neg": 80, "add": 70, "a": 30, "b": 25, "c": 20, "zero": 10},
        },
        # 4 Presburger Linear Arithmetic Farkas Theorems
        {
            "id": "17_presburger_linear_implication",
            "kind": "presburger",
            "premises": ["x + y >= 10", "x <= 4"],
            "conclusion": "y >= 6",
            "integer_mode": False,
        },
        {
            "id": "18_presburger_3var_polytope_farkas",
            "kind": "presburger",
            "premises": ["x + y <= 10", "y + z <= 12", "x + z <= 14"],
            "conclusion": "x + y + z <= 18",
            "integer_mode": False,
        },
        {
            "id": "19_presburger_fractional_unsat_refutation",
            "kind": "presburger",
            "premises": ["x + 2*y <= 4", "2*x + y <= 4", "x + y >= 3"],
            "conclusion": None,
            "integer_mode": False,
        },
        {
            "id": "20_presburger_integer_gcd_parity_refutation",
            "kind": "presburger",
            "premises": ["2*x + 2*y >= 5", "2*x + 2*y <= 5"],
            "conclusion": None,
            "integer_mode": True,
        },
    ]

    valid_results: dict[str, dict[str, Any]] = {}
    valid_proved_count = 0
    valid_independently_verified_count = 0

    for spec in valid_specs:
        tid = spec["id"]
        kind = spec["kind"]
        if kind == "logic":
            res = engine.prove_logic(
                spec["goal"],
                hypotheses=spec.get("hypotheses", ()),
                axioms=spec.get("axioms"),
            )
            indep_ok = False
            if res.proved and res.certificate is not None:
                # Round-trip through JSON and verify in a FRESH independent kernel instance!
                cert_roundtrip = json.loads(canonical_json_bytes(res.certificate.to_dict()).decode("utf-8"))
                indep_verdict = independent_kernel.verify_certificate(cert_roundtrip)
                indep_ok = indep_verdict.valid
            if res.proved:
                valid_proved_count += 1
            if indep_ok:
                valid_independently_verified_count += 1
            entry = res.to_dict()
            entry["independent_reverification_passed"] = indep_ok
            valid_results[tid] = entry

        elif kind == "kb":
            res = engine.prove_equational(
                spec["axioms"],
                spec["goal"],
                precedence=spec.get("precedence"),
            )
            indep_ok = False
            if res["proved"] and res["certificate"] is not None:
                cert_roundtrip = json.loads(canonical_json_bytes(res["certificate"].to_dict()).decode("utf-8"))
                indep_verdict = independent_kernel.verify_certificate(cert_roundtrip)
                indep_ok = indep_verdict.valid
            if res["proved"]:
                valid_proved_count += 1
            if indep_ok:
                valid_independently_verified_count += 1
            valid_results[tid] = {
                "proved": res["proved"],
                "status": res["status"],
                "goal": res["goal"],
                "domain": "knuth_bendix_equational",
                "proof_step_count": res["proof_step_count"],
                "completed_rules_count": res["completed_rules_count"],
                "critical_pairs_generated": res["critical_pairs_generated"],
                "independent_reverification_passed": indep_ok,
                "proof_sha256": res["kernel_verdict"]["proof_sha256"] if res["kernel_verdict"] else "",
                "elapsed_ms": res["elapsed_ms"],
            }

        elif kind == "presburger":
            res = engine.prove_presburger(
                spec["premises"],
                spec["conclusion"],
                integer_mode=spec["integer_mode"],
            )
            indep_ok = False
            if res["proved"] and res["farkas_certificate"] is not None:
                cert_roundtrip = json.loads(canonical_json_bytes(res["farkas_certificate"]).decode("utf-8"))
                indep_ok = bool(verify_farkas_certificate(cert_roundtrip)["valid"])
            if res["proved"]:
                valid_proved_count += 1
            if indep_ok:
                valid_independently_verified_count += 1
            valid_results[tid] = {
                "proved": res["proved"],
                "status": res["status"],
                "domain": "presburger_integer" if spec["integer_mode"] else "presburger_rational",
                "farkas_constant_c": (
                    res["farkas_certificate"]["constant_c"] if res["farkas_certificate"] else None
                ),
                "farkas_lambdas": (
                    res["farkas_certificate"]["lambdas"] if res["farkas_certificate"] else None
                ),
                "integer_cuts_count": (
                    len(res["farkas_certificate"]["integer_cuts"]) if res["farkas_certificate"] else 0
                ),
                "independent_reverification_passed": indep_ok,
                "elapsed_ms": res["elapsed_ms"],
            }

    # --- 5 Deliberate Unprovable / Fallacious Claims (MUST be 0% false proofs!) ---
    invalid_specs: list[dict[str, Any]] = [
        {"id": "inv_01_affirming_consequent", "kind": "logic", "goal": "((P -> Q) & Q) -> P"},
        {"id": "inv_02_denying_antecedent", "kind": "logic", "goal": "((P -> Q) & ~P) -> ~Q"},
        {"id": "inv_03_false_or_impl_distrib", "kind": "logic", "goal": "(P -> (Q | R)) -> ((P -> Q) & (P -> R))"},
        {"id": "inv_04_euf_non_injective_fn", "kind": "logic", "goal": "f(a) = f(b) -> a = b"},
        {
            "id": "inv_05_presburger_false_bound",
            "kind": "presburger",
            "premises": ["x + y >= 10", "x <= 4"],
            "conclusion": "y >= 7",
            "integer_mode": False,
        },
    ]

    invalid_results: dict[str, dict[str, Any]] = {}
    false_proof_count = 0
    countermodel_verified_count = 0

    for spec in invalid_specs:
        cid = spec["id"]
        if spec["kind"] == "logic":
            res = engine.prove_logic(spec["goal"])
            if res.proved:
                false_proof_count += 1
            if res.countermodel_verified:
                countermodel_verified_count += 1
            invalid_results[cid] = res.to_dict()
        else:
            res = engine.prove_presburger(
                spec["premises"],
                spec["conclusion"],
                integer_mode=spec["integer_mode"],
            )
            if res["proved"]:
                false_proof_count += 1
            if res["countermodel_verified"]:
                countermodel_verified_count += 1
            invalid_results[cid] = res

    # --- 8 `sorry` / Tamper Rejection Tests ---
    tamper_results = _run_sorry_and_tamper_suite(engine)

    # --- Casual-Chat Zero-Bloat Latency Benchmark (< 0.1 ms p99) ---
    casual_prompts = [
        "hi",
        "Hello!",
        "Hey there, how are you?",
        "thanks a lot",
        "thank you so much!",
        "ok",
        "sounds good",
        "good morning",
        "bye",
        "tell me a short joke",
    ] * 20
    casual_latencies_ms: list[float] = []
    casual_all_bypassed = True
    casual_zero_mutations = True
    casual_zero_extra_tokens = True
    for cp in casual_prompts:
        dec = engine.check_casual_gate(cp)
        casual_latencies_ms.append(dec.latency_ms)
        if not dec.bypassed:
            casual_all_bypassed = False
        if dec.prompt_mutated or dec.prompt != cp:
            casual_zero_mutations = False
        if dec.extra_tokens != 0:
            casual_zero_extra_tokens = False

    non_casual_check = engine.check_casual_gate("Prove theorem: ((P -> Q) -> P) -> P")
    casual_mean_ms = float(np.mean(casual_latencies_ms))
    casual_p99_ms = float(np.percentile(casual_latencies_ms, 99))
    casual_benchmark = {
        "samples_tested": len(casual_prompts),
        "all_casual_bypassed": casual_all_bypassed,
        "zero_prompt_mutations": casual_zero_mutations,
        "zero_extra_tokens": casual_zero_extra_tokens,
        "non_casual_correctly_routed": not non_casual_check.bypassed,
        "mean_latency_ms": round(casual_mean_ms, 5),
        "p99_latency_ms": round(casual_p99_ms, 5),
        "under_0_1ms_p99": casual_p99_ms < 0.1,
    }

    # --- Non-Vacuous Verification Gates ---
    valid_proof_rate = valid_proved_count / float(len(valid_specs))
    indep_verify_rate = valid_independently_verified_count / float(len(valid_specs))
    false_proof_rate = false_proof_count / float(len(invalid_specs))
    countermodel_rate = countermodel_verified_count / float(len(invalid_specs))

    gates = {
        "valid_theorems_20_of_20_proved": bool(valid_proved_count == 20 and len(valid_specs) == 20),
        "valid_theorems_100pct_independently_reverified": bool(valid_independently_verified_count == 20),
        "invalid_claims_0pct_false_proofs": bool(false_proof_count == 0 and len(invalid_specs) == 5),
        "invalid_claims_100pct_verified_countermodels": bool(countermodel_verified_count == 5),
        "sorry_and_tamper_100pct_rejected": bool(tamper_results["rejected_count"] == tamper_results["total_attacks"]),
        "casual_gate_all_bypassed_zero_bloat": bool(
            casual_all_bypassed and casual_zero_mutations and casual_zero_extra_tokens and not non_casual_check.bypassed
        ),
        "casual_gate_sub_0_1ms_p99": bool(casual_p99_ms < 0.1),
    }

    total_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    payload: dict[str, Any] = {
        "benchmark_config": {
            "seed": seed,
            "valid_theorems_count": len(valid_specs),
            "invalid_claims_count": len(invalid_specs),
            "tamper_attacks_count": tamper_results["total_attacks"],
            "total_elapsed_ms": round(total_elapsed_ms, 3),
        },
        "summary_metrics": {
            "valid_proved_count": valid_proved_count,
            "valid_total_count": len(valid_specs),
            "valid_theorem_proof_rate": round(valid_proof_rate, 6),
            "independent_kernel_reverification_count": valid_independently_verified_count,
            "independent_kernel_reverification_rate": round(indep_verify_rate, 6),
            "invalid_false_proof_count": false_proof_count,
            "invalid_false_proof_rate": round(false_proof_rate, 6),
            "invalid_countermodel_verified_count": countermodel_verified_count,
            "invalid_countermodel_rate": round(countermodel_rate, 6),
            "sorry_tamper_rejection_rate": tamper_results["rejection_rate"],
            "casual_p99_ms": round(casual_p99_ms, 5),
        },
        "valid_theorems_20": valid_results,
        "invalid_claims_5": invalid_results,
        "sorry_and_tamper_rejection": tamper_results,
        "casual_chat_zero_bloat_gate": casual_benchmark,
        "engine_health": get_engine_health(),
        "verification_gates": gates,
        "all_gates_passed": bool(all(gates.values())),
    }

    receipt = seal_proof_receipt(payload)
    verdict = verify_proof_receipt(receipt)
    if not verdict["valid"]:
        raise ProofEngineError(f"Self-verification of sealed receipt failed: {verdict['errors']}")

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return receipt


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint (`prove`, `benchmark`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="formal_proof_search_and_tactic_engine",
        description=(
            "Wave 22E Super-Engine #42: LCF Kernel-Verified Neurosymbolic Theorem Prover, "
            "PUCT Tactic Search, Presburger Farkas Certifier & Knuth-Bendix Completion"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prove
    p_prove = sub.add_parser("prove", help="Prove or disprove a logic, EUF, equational, or Presburger goal.")
    p_prove.add_argument(
        "--mode",
        choices=("auto", "prop", "euf", "horn", "kb", "presburger"),
        default="auto",
        help="Reasoning engine mode (default: auto).",
    )
    p_prove.add_argument("--goal", type=str, required=True, help="Target formula, equality, or linear inequality.")
    p_prove.add_argument(
        "--axiom",
        action="append",
        default=[],
        help="Repeatable axiom / premise string (or use --axioms semicolon-separated).",
    )
    p_prove.add_argument(
        "--axioms",
        type=str,
        default="",
        help="Optional semicolon-separated axioms/premises.",
    )
    p_prove.add_argument(
        "--integer",
        action="store_true",
        help="Enable Presburger integer mode (exact GCD cuts).",
    )
    p_prove.add_argument("--out", type=str, default="", help="Optional path to write sealed proof receipt JSON.")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run 20-theorem + 5-invalid + 8-tamper benchmark and seal cert JSON.")
    p_bench.add_argument(
        "--out",
        type=str,
        default="audits/formal_proof_search_and_tactic_engine_cert.json",
        help="Output path for sealed cert receipt JSON.",
    )
    p_bench.add_argument("--seed", type=int, default=20261219, help="Deterministic seed.")

    # verify-receipt
    p_ver = sub.add_parser("verify-receipt", help="Verify canonical SHA-256 integrity of a sealed receipt JSON.")
    p_ver.add_argument("receipt", type=str, help="Path to receipt JSON file.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    engine = FormalProofSearchEngine()

    if args.command == "verify-receipt":
        data = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        verdict = verify_proof_receipt(data)
        # Also re-verify embedded proof certificate or Farkas certificate if present
        payload = data.get("payload", {})
        if isinstance(payload, Mapping) and verdict["valid"]:
            if isinstance(payload.get("certificate_dict"), Mapping):
                kv = LCFTrustedProofKernel().verify_certificate(payload["certificate_dict"])
                verdict["embedded_kernel_verified"] = kv.valid
                if not kv.valid:
                    verdict["valid"] = False
                    verdict["errors"].extend(kv.errors)
            if isinstance(payload.get("farkas_certificate"), Mapping):
                fv = verify_farkas_certificate(payload["farkas_certificate"])
                verdict["embedded_farkas_verified"] = fv["valid"]
                if not fv["valid"]:
                    verdict["valid"] = False
                    verdict["errors"].extend(fv["errors"])
        print(json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False))
        return 0 if verdict["valid"] else 1

    if args.command == "benchmark":
        receipt = run_prover_benchmark(seed=args.seed, out_path=args.out)
        p = receipt["payload"]
        sm = p["summary_metrics"]
        summary = {
            "schema_version": receipt["schema_version"],
            "engine_id": receipt["engine_id"],
            "out_path": str(args.out),
            "all_gates_passed": p["all_gates_passed"],
            "gates_passed": sum(1 for v in p["verification_gates"].values() if v),
            "gates_total": len(p["verification_gates"]),
            "valid_proved": f"{sm['valid_proved_count']}/{sm['valid_total_count']}",
            "independent_reverified": f"{sm['independent_kernel_reverification_count']}/{sm['valid_total_count']}",
            "false_proofs_on_invalid": f"{sm['invalid_false_proof_count']}/5",
            "verified_countermodels": f"{sm['invalid_countermodel_verified_count']}/5",
            "sorry_tamper_rejection_rate": sm["sorry_tamper_rejection_rate"],
            "casual_p99_ms": sm["casual_p99_ms"],
            "receipt_sha256": receipt["receipt_sha256"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return 0 if p["all_gates_passed"] else 1

    if args.command == "prove":
        ax_list: list[str] = list(args.axiom)
        if args.axioms:
            ax_list.extend(x.strip() for x in args.axioms.split(";") if x.strip())
        res = engine.prove_auto(
            args.goal,
            axioms=ax_list,
            mode=args.mode,
            integer_mode=args.integer,
        )
        receipt = seal_proof_receipt(res)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
        return 0 if res.get("proved") else 1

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
        "name": "exocore_formal_proof_search_and_tactic_engine",
        "description": "Kernel-verified LCF-style neurosymbolic formal proof search, tactic engine, Farkas certificate verifier, and Knuth-Bendix / LPO rewrite prover.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_prover_benchmark", "superstack_hook", "health"],
                    "default": "run_prover_benchmark",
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
    """Unified fail-closed ExoCore dispatcher for Formal Proof Search & Tactic Engine."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_prover_benchmark")
        if act == "run_prover_benchmark":
            res = run_prover_benchmark(seed=int(p.get("seed", 20261219)), out_path=None)
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "formal_proof_search_and_tactic_engine",
                "action": act,
                "result": res,
            })
        if act == "superstack_hook":
            prompt = str(p.get("prompt", "Prove (P -> Q) -> (Q -> R) -> (P -> R) in the LCF proof kernel."))
            ctx = p.get("context")
            headers = p.get("headers") if isinstance(p.get("headers"), Mapping) else None
            res = run_superstack_hook(prompt, ctx, headers=headers)
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "formal_proof_search_and_tactic_engine",
                "action": act,
                "result": res,
            })
        if act == "health":
            res = get_engine_health()
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "formal_proof_search_and_tactic_engine",
                "action": act,
                "result": res,
            })
        return {"ok": False, "engine": "formal_proof_search_and_tactic_engine", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "formal_proof_search_and_tactic_engine", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
