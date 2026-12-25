#!/usr/bin/env python3
"""Tool #61: Deterministic Lean-to-Prose Spec-Alignment, Proof-Integrity & Vacuity Auditor Oracle.

Inspired by MIT Andrew Sutherland's Dec 2026 Lean-vs-Prose discrepancy audit.
100% deterministic, pure Python standard library ONLY (ZERO third-party libraries,
ZERO network calls, ZERO subprocess/shell calls, ZERO eval/exec/compile/__import__,
strict resource caps, and guaranteed finite RFC-8259 JSON via `allow_nan=False` on
EVERY return path).

Four deep formal-verification integrity modes:
  1. `audit_lean_spec_alignment`:
     - Parses both a natural-language/LaTeX mathematical claim AND a Lean 4 theorem
       signature (`theorem foo (x y z : ...) : ...`) into a unified Claim IR.
     - Structurally audits semantic alignment across:
         * Quantifier polarity (`∀` vs `∃` flips, `∃!` uniqueness, quantifier swaps,
           negated-existential `¬∃` vs `∀ ¬` equivalence).
         * Domain narrowing/widening (`PNat`/`ℕ+` vs `Nat`/`ℕ` vs `Int`/`ℤ` vs `Rat`/`ℚ`
           vs `Real`/`ℝ` vs `Complex`/`ℂ`, positivity `> 0` vs non-negative `ℕ` vs
           nonzero `≠ 0`, boundary strictness `> 2` vs `≥ 2` with integer-domain
           equivalence awareness `a > 2` ⇔ `a ≥ 3` on `ℕ`/`ℤ`).
         * Missing or added side-hypotheses (e.g., forgetting `Nat.Coprime` / `gcd = 1`,
           forgetting exponent bounds or positivity, or sneaking in spurious extra
           hypotheses that weaken/trivialize the theorem, plus contrapositive equivalence
           recognition for Beal/Fermat-style claims).
         * Exact algebraic equation, exponent, bound, constant, and relation alignment
           via canonicalized arithmetic expression ASTs (handling Lean coercions `↑x`).
         * Automated vacuity cross-check on extracted Lean hypotheses via Mode 3.

  2. `detect_proof_loopholes`:
     - Comment- and string-aware Lean 4 & Coq static proof auditor (handling nested
       Lean `/- ... -/` and Coq `(* ... *)` block comments with zero comment/string
       false positives) detecting ALL known formal-prover loophole/cheating patterns:
         * `sorry`, `sorryAx`, `admit`, `Admitted.`, `give_up`
         * Custom `axiom`, `constant`, `postulate`, Coq `Axiom`/`Parameter`/`Conjecture`,
           plus `#print axioms` non-standard axiom audit
         * `unsafe`, `@[implemented_by ...]`, `@[extern ...]`, `@[csimp]`, `lcProof`,
           `unsafeCast`, `IO.unsafePerformIO`, `partial`
         * `native_decide`, `Lean.ofReduceBool`, `Lean.trustCompiler`, Coq `native_compute`,
           `Declare ML Module`
         * `set_option ... false`, `set_option debug.skipKernelTC true`, Coq
           `Unset Guard/Positivity/Universe Checking`
         * Redefined or shadowed standard symbols (`def Nat := ...`, `def Prime := ...`,
           `def False := ...`, `notation "=" => ...`)
         * Vacuous implications (`False → P`, `(0 = 1) → P`, `¬True → P`, `: True`)
         * Contradictory hypotheses (`h : 0 = 1`, `x > 5 ∧ x < 3`, `P ∧ ¬P`, `n : ℕ`
           with `n < 0`) verified by the exact Mode 3 SMT-lite solver
         * Unused hypotheses (with context-sweeping tactic awareness for `omega`,
           `linarith`, `simp_all`, `aesop`, `tauto`, `lia`, etc.).

  3. `check_vacuous_premises`:
     - Pure-stdlib DPLL(T) + Exact Rational (`fractions.Fraction`) Phase-I/Phase-II
       Simplex (Bland's rule, auxiliary margin variable for strict inequalities) +
       Exact Integer Tightening, GCD integrality checks & Branch-and-Bound solver over
       theorem hypotheses (`x > 5 ∧ x < 3`, `p ∧ ¬p`, `n ≥ 2 ∧ n ≤ 1`, multi-variable
       linear inequalities, equalities, disequalities `≠`, parity `Even`/`Odd`,
       divisibility `k ∣ x`, `Prime`, `Coprime`, and full Lean theorem signatures).
     - Proves preconditions are either:
         * `SATISFIABLE` with a concrete, independently verified witness; OR
         * `VACUOUS` (unsatisfiable) with a deletion-minimized Unsatisfiable Core (MUS)
           and exact contradiction explanation; OR
         * `INCONCLUSIVE` (fail-closed) when undecidable nonlinear predicates prevent
           certification.

  4. `audit_benchmark_contamination`:
     - Exact raw & canonical SHA-256 matching, exact token/char n-gram Jaccard AND
       asymmetric containment `|T ∩ E| / |E|`, alpha-invariant normalized Python AST
       and Lean/Math structural fingerprinting, cross-channel prompt/solution leakage
       detection, and constant-time (`hmac.compare_digest`) cryptographic hash-split
       seal generation & verification.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import hmac
import json
import math
import re
import sys
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "lean_spec_alignment_oracle"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.lean_spec_alignment_oracle.v1"

ALLOWED_MODES: tuple[str, ...] = (
    "audit_lean_spec_alignment",
    "detect_proof_loopholes",
    "check_vacuous_premises",
    "audit_benchmark_contamination",
)

MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_CHARS = 65_536
MAX_PARAM_DEPTH = 24
MAX_CONTAINER_ITEMS = 512
MAX_TOTAL_NODES = 8_192
MAX_HYPOTHESES = 64
MAX_VARS = 32
MAX_EXPR_TOKENS = 512
MAX_EXPR_DEPTH = 32
MAX_DPLL_SPLITS = 256
MAX_SIMPLEX_PIVOTS = 512
MAX_BB_NODES = 256
MAX_MUS_STEPS = 96
MAX_CORPUS_ITEMS = 256
MAX_PAIRWISE_COMPARISONS = 16_384
MAX_NGRAM_SIZE = 12
MIN_NGRAM_SIZE = 2
MAX_ERROR_CHARS = 480


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

OPENAI_LEAN_SPEC_ALIGNMENT_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "100% deterministic Lean-to-Prose Spec-Alignment, Proof-Integrity, Vacuity & "
            "Benchmark Contamination Auditor Oracle (pure Python stdlib ONLY; zero eval/exec/shell). "
            "Modes: "
            "`audit_lean_spec_alignment` (parses natural-language/LaTeX math claim and Lean 4 theorem "
            "signature to audit quantifier polarity/alternation, domain narrowing/widening such as "
            "Nat vs Int vs Real and > 2 vs >= 2, missing or spurious added hypotheses like Coprime, "
            "exact exponent/bound/equation alignment, and premise vacuity); "
            "`detect_proof_loopholes` (comment/string-aware Lean 4 & Coq proof static auditor catching "
            "sorry, admit, Admitted, custom axiom, unsafe, implemented_by, extern, native_decide, "
            "set_option ... false, redefined standard symbols like Nat/Prime/False, vacuous "
            "implications False -> P, contradictory hypotheses, and unused hypotheses); "
            "`check_vacuous_premises` (pure-stdlib DPLL(T) + exact Fraction Simplex + integer "
            "branch-and-bound feasibility & propositional contradiction checker emitting verified "
            "concrete witnesses when satisfiable or minimal unsatisfiable cores when vacuous); "
            "`audit_benchmark_contamination` (exact raw/canonical hash matching, n-gram Jaccard & "
            "asymmetric containment, alpha-invariant Python/Lean/Math AST structural fingerprinting, "
            "prompt/solution cross-leakage detection, and sealed hash-split integrity verification)."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["mode"],
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(ALLOWED_MODES),
                    "description": "Formal-verification audit mode to execute.",
                },
                "params": {
                    "type": "object",
                    "additionalProperties": True,
                    "description": (
                        "Mode-specific parameters object. "
                        "audit_lean_spec_alignment: {prose_claim, lean_code, strict_variable_names?, require_exact_constants?}. "
                        "detect_proof_loopholes: {source, language?, check_standard_redefinitions?, check_unused_or_contradictory_hypotheses?, allowed_axioms?}. "
                        "check_vacuous_premises: {hypotheses, domains?, default_domain?}. "
                        "audit_benchmark_contamination: {train_items, eval_items, ngram_size?, jaccard_threshold?, containment_threshold?, ast_similarity_threshold?, check_solution_leakage?, expected_seal?}."
                    ),
                },
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Fail-Closed Sanitization, Validation & Canonical Hashing Helpers
# ---------------------------------------------------------------------------


class OracleInputError(ValueError):
    """Fail-closed validation error for malformed or out-of-budget inputs."""


def _canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 over strict finite canonical JSON."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _fail_closed(msg: str, *, mode: str | None = None) -> dict[str, Any]:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        clean = clean[: MAX_ERROR_CHARS - 3] + "..."
    out: dict[str, Any] = {
        "ok": False,
        "tool": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "error": clean or "Invalid input",
    }
    if mode is not None:
        out["mode"] = mode
    json.dumps(out, allow_nan=False)
    return out


def _validate_payload_limits(
    obj: Any,
    *,
    depth: int = 0,
    node_budget: list[int] | None = None,
) -> None:
    """Recursively enforce depth, node count, string length, container size, and finite numbers."""
    if node_budget is None:
        node_budget = [0]
    node_budget[0] += 1
    if node_budget[0] > MAX_TOTAL_NODES:
        raise OracleInputError(f"Payload exceeds maximum node budget ({MAX_TOTAL_NODES})")
    if depth > MAX_PARAM_DEPTH:
        raise OracleInputError(f"Payload exceeds maximum nesting depth ({MAX_PARAM_DEPTH})")

    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if abs(obj) > 10**30:
            raise OracleInputError("Integer magnitude exceeds safe bound (10^30)")
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise OracleInputError("Non-finite float (NaN/Inf) rejected")
        if abs(obj) > 1e30:
            raise OracleInputError("Float magnitude exceeds safe bound (1e30)")
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_CHARS:
            raise OracleInputError(f"String exceeds maximum length ({MAX_STRING_CHARS} chars)")
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise OracleInputError(f"Sequence exceeds maximum length ({MAX_CONTAINER_ITEMS})")
        for item in obj:
            _validate_payload_limits(item, depth=depth + 1, node_budget=node_budget)
        return
    if isinstance(obj, Mapping):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise OracleInputError(f"Mapping exceeds maximum length ({MAX_CONTAINER_ITEMS})")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise OracleInputError(f"Mapping keys must be strings, got {type(k).__name__}")
            if len(k) > 256:
                raise OracleInputError("Mapping key exceeds maximum length (256 chars)")
            _validate_payload_limits(v, depth=depth + 1, node_budget=node_budget)
        return
    raise OracleInputError(f"Unsupported value type in params: {type(obj).__name__}")


def _strict_str(val: Any, name: str, *, allow_empty: bool = False, max_len: int = MAX_STRING_CHARS) -> str:
    if not isinstance(val, str):
        raise OracleInputError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise OracleInputError(f"Parameter '{name}' exceeds max length {max_len}")
    if not allow_empty and not val.strip():
        raise OracleInputError(f"Parameter '{name}' must be a non-empty string")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise OracleInputError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise OracleInputError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise OracleInputError(f"Parameter '{name}' must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise OracleInputError(f"Parameter '{name}' must be <= {max_val}, got {val}")
    return val


def _strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise OracleInputError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise OracleInputError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if exclusive_min and fv <= min_val:
            raise OracleInputError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not exclusive_min and fv < min_val:
            raise OracleInputError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise OracleInputError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _finalize_ok(mode: str, body: dict[str, Any]) -> dict[str, Any]:
    out = {
        "ok": True,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        **body,
    }
    digest = _canonical_sha256(out)
    out["audit_sha256"] = digest
    json.dumps(out, allow_nan=False)
    return out


# ---------------------------------------------------------------------------
# Comment- & String-Aware Lexers for Lean 4 and Coq (Line-Preserving)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceToken:
    kind: str       # "IDENT" | "NUMBER" | "OP" | "PUNCT" | "STRING" | "ATTR"
    text: str
    line: int
    col: int


def _strip_lean_comments_and_strings(source: str) -> tuple[str, list[dict[str, Any]]]:
    """Strip Lean 4 `-- ...` and arbitrarily nested `/- ... -/` comments while preserving newlines.

    Also replaces string literal contents with spaces of equal newline count so keyword scans
    never false-positive on comments or string literals. Returns `(cleaned_code, comment_records)`.
    """
    n = len(source)
    i = 0
    line = 1
    out: list[str] = []
    comments: list[dict[str, Any]] = []

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        # Line comment: -- ...
        if ch == "-" and nxt == "-":
            start = i
            start_line = line
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            comments.append({"kind": "line_comment", "line": start_line, "text": source[start:i]})
            out.append(" ")
            continue

        # Nested block comment: /- ... -/
        if ch == "/" and nxt == "-":
            start = i
            start_line = line
            depth = 1
            i += 2
            out.append("  ")
            while i < n and depth > 0:
                c = source[i]
                c2 = source[i + 1] if i + 1 < n else ""
                if c == "/" and c2 == "-":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif c == "-" and c2 == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    if c == "\n":
                        line += 1
                        out.append("\n")
                    else:
                        out.append(" ")
                    i += 1
            comments.append({"kind": "block_comment", "line": start_line, "text": source[start:i]})
            continue

        # String literal: "..."
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    if source[i + 1] == "\n":
                        line += 1
                        out.append("\n")
                    else:
                        out.append("  ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    break
                if c == "\n":
                    line += 1
                    out.append("\n")
                else:
                    out.append(" ")
                i += 1
            continue

        if ch == "\n":
            line += 1
        out.append(ch)
        i += 1

    return "".join(out), comments


def _strip_coq_comments_and_strings(source: str) -> tuple[str, list[dict[str, Any]]]:
    """Strip Coq arbitrarily nested `(* ... *)` comments and string contents while preserving lines."""
    n = len(source)
    i = 0
    line = 1
    out: list[str] = []
    comments: list[dict[str, Any]] = []

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch == "(" and nxt == "*":
            start = i
            start_line = line
            depth = 1
            i += 2
            out.append("  ")
            while i < n and depth > 0:
                c = source[i]
                c2 = source[i + 1] if i + 1 < n else ""
                if c == "(" and c2 == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif c == "*" and c2 == ")":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    if c == "\n":
                        line += 1
                        out.append("\n")
                    else:
                        out.append(" ")
                    i += 1
            comments.append({"kind": "block_comment", "line": start_line, "text": source[start:i]})
            continue

        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = source[i]
                if c == '"' and i + 1 < n and source[i + 1] == '"':
                    out.append("  ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    break
                if c == "\n":
                    line += 1
                    out.append("\n")
                else:
                    out.append(" ")
                i += 1
            continue

        if ch == "\n":
            line += 1
        out.append(ch)
        i += 1

    return "".join(out), comments


# ---------------------------------------------------------------------------
# Mode 3 Core Engine: Exact DPLL(T) + Rational Simplex + Integer B&B Solver
# ---------------------------------------------------------------------------

_CANONICAL_DOMAIN_MAP: dict[str, str] = {
    "pnat": "PNat",
    "ℕ+": "PNat",
    "nat+": "PNat",
    "posnat": "PNat",
    "positive_int": "PNat",
    "positive_integer": "PNat",
    "nat": "Nat",
    "ℕ": "Nat",
    "natural": "Nat",
    "int": "Int",
    "ℤ": "Int",
    "integer": "Int",
    "rat": "Rat",
    "ℚ": "Rat",
    "rational": "Rat",
    "real": "Real",
    "ℝ": "Real",
    "posreal": "PosReal",
    "nnreal": "NNReal",
    "complex": "Complex",
    "ℂ": "Complex",
    "prop": "Prop",
    "bool": "Bool",
}

_DOMAIN_RANK: dict[str, int] = {
    "PNat": 0,
    "Nat": 1,
    "Int": 2,
    "Rat": 3,
    "PosReal": 3,
    "NNReal": 3,
    "Real": 4,
    "Complex": 5,
}


def _normalize_domain_name(raw: str) -> str:
    s = raw.strip()
    if s in _CANONICAL_DOMAIN_MAP:
        return _CANONICAL_DOMAIN_MAP[s]
    low = s.lower().replace(" ", "_")
    if low in _CANONICAL_DOMAIN_MAP:
        return _CANONICAL_DOMAIN_MAP[low]
    if low.startswith("fin"):
        return "Nat"
    return "Unknown"


def _is_integer_domain(dom: str) -> bool:
    return dom in ("PNat", "Nat", "Int")


# ---- Formula AST for Mode 3 ----


@dataclass(frozen=True)
class FConst:
    value: bool


@dataclass(frozen=True)
class FVar:
    name: str


@dataclass(frozen=True)
class FNot:
    inner: Any


@dataclass(frozen=True)
class FAnd:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class FOr:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class FImplies:
    lhs: Any
    rhs: Any


@dataclass(frozen=True)
class FIff:
    lhs: Any
    rhs: Any


@dataclass(frozen=True)
class FLinRel:
    """Represents `sum(coeffs[v] * v) + const <op> 0` with exact Fractions."""
    coeffs: tuple[tuple[str, Fraction], ...]
    const: Fraction
    op: str  # "=", "!=", "<", "<=", ">", ">="


@dataclass(frozen=True)
class FParity:
    var: str
    parity: int  # 0 = Even, 1 = Odd


@dataclass(frozen=True)
class FDivides:
    divisor: int
    var: str
    negated: bool = False


@dataclass(frozen=True)
class FPrime:
    var: str
    negated: bool = False


@dataclass(frozen=True)
class FCoprime:
    vars: tuple[str, ...]
    negated: bool = False


@dataclass(frozen=True)
class FOpaque:
    canonical: str
    raw: str
    negated: bool = False


def _make_linrel(coeffs_map: dict[str, Fraction], const: Fraction, op: str) -> Any:
    """Canonicalize linear relation `sum(c_i * x_i) + const <op> 0` and fold constants."""
    cleaned = tuple(sorted((k, v) for k, v in coeffs_map.items() if v != 0))
    if not cleaned:
        if op == "=":
            return FConst(const == 0)
        if op == "!=":
            return FConst(const != 0)
        if op == "<":
            return FConst(const < 0)
        if op == "<=":
            return FConst(const <= 0)
        if op == ">":
            return FConst(const > 0)
        if op == ">=":
            return FConst(const >= 0)
    return FLinRel(coeffs=cleaned, const=const, op=op)


def _negate_rel_op(op: str) -> str:
    return {
        "=": "!=",
        "!=": "=",
        "<": ">=",
        "<=": ">",
        ">": "<=",
        ">=": "<",
    }[op]


# ---- Safe Arithmetic & Propositional Formula Parser ----


@dataclass(frozen=True)
class _Tok:
    kind: str
    val: str


_FORMULA_MULTI_OPS: tuple[str, ...] = (
    "<->", "<=>", "->", "=>", "/\\", "\\/", "<=", ">=", "!=", "<>", "&&", "||", "**",
)

_FORMULA_UNICODE_MAP: dict[str, str] = {
    "∧": "/\\",
    "∨": "\\/",
    "¬": "!",
    "~": "!",
    "→": "->",
    "⇒": "->",
    "↔": "<->",
    "⇔": "<->",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "∣": "|div|",
    "−": "-",
    "–": "-",
    "·": "*",
    "×": "*",
    "⊤": "True",
    "⊥": "False",
    "²": "^2",
    "³": "^3",
    "⁴": "^4",
}

_FORMULA_REL_OPS: frozenset[str] = frozenset({"=", "!=", "<", "<=", ">", ">="})


def _preprocess_formula_text(text: str) -> str:
    s = text.strip()
    # Strip outer Lean hypothesis binder name like `(h1 : x > 5)` or `h1 : x > 5`
    if s.startswith("(") and s.endswith(")"):
        # Only strip outer parens if they match each other
        depth = 0
        matches_end = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    matches_end = False
                    break
        if matches_end and depth == 0:
            s = s[1:-1].strip()
    # Strip Lean hypothesis label `h_name : body` (not `x : ℕ`)
    m_lbl = re.match(r"^([A-Za-z_][A-Za-z0-9_']*)\s*:\s*(.+)$", s)
    if m_lbl:
        rhs = m_lbl.group(2).strip()
        if _normalize_domain_name(rhs) == "Unknown":
            s = rhs
    # Normalize LaTeX macros
    latex_subs = (
        (r"\\land\b", " /\\ "),
        (r"\\wedge\b", " /\\ "),
        (r"\\lor\b", " \\/ "),
        (r"\\vee\b", " \\/ "),
        (r"\\neg\b", " ! "),
        (r"\\lnot\b", " ! "),
        (r"\\implies\b", " -> "),
        (r"\\Rightarrow\b", " -> "),
        (r"\\iff\b", " <-> "),
        (r"\\Leftrightarrow\b", " <-> "),
        (r"\\leq\b", " <= "),
        (r"\\le\b", " <= "),
        (r"\\geq\b", " >= "),
        (r"\\ge\b", " >= "),
        (r"\\neq\b", " != "),
        (r"\\ne\b", " != "),
        (r"\\mid\b", " |div| "),
        (r"\\cdot\b", " * "),
        (r"\\times\b", " * "),
        (r"\\gcd\b", "gcd"),
        (r"\\top\b", "True"),
        (r"\\bot\b", "False"),
    )
    for pat, repl in latex_subs:
        s = re.sub(pat, repl, s)
    s = s.replace("$", "")
    # Unwrap simple Lean coercions like `(x : ℝ)` or `↑x`
    s = re.sub(r"↑\s*([A-Za-z_][A-Za-z0-9_']*)", r"\1", s)
    s = re.sub(
        r"\(\s*([A-Za-z_][A-Za-z0-9_']*)\s*:\s*(?:ℕ|Nat|ℤ|Int|ℚ|Rat|ℝ|Real|ℂ|Complex)\s*\)",
        r"\1",
        s,
    )
    out: list[str] = []
    for ch in s:
        out.append(_FORMULA_UNICODE_MAP.get(ch, ch))
    s = "".join(out)
    # Normalize `{exp}` braces in powers like `x^{a}` -> `x^(a)`
    s = re.sub(r"\^\s*\{([^{}]+)\}", r"^(\1)", s)
    return s


def _tokenize_formula(raw: str) -> list[_Tok]:
    s = _preprocess_formula_text(raw)
    toks: list[_Tok] = []
    i = 0
    n = len(s)
    while i < n:
        if len(toks) > MAX_EXPR_TOKENS:
            raise OracleInputError(f"Formula exceeds maximum token count ({MAX_EXPR_TOKENS})")
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if s.startswith("|div|", i):
            toks.append(_Tok("OP", "|div|"))
            i += 5
            continue
        matched_multi = False
        for op in _FORMULA_MULTI_OPS:
            if s.startswith(op, i):
                toks.append(_Tok("OP", op))
                i += len(op)
                matched_multi = True
                break
        if matched_multi:
            continue
        if ch in "+-*/^=<>!(),":
            toks.append(_Tok("OP" if ch not in "()," else "PUNCT", ch))
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit()):
            j = i
            has_dot = False
            while j < n and (s[j].isdigit() or (s[j] == "." and not has_dot)):
                if s[j] == ".":
                    has_dot = True
                j += 1
            toks.append(_Tok("NUM", s[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] in "_.'"):
                j += 1
            word = s[i:j]
            low = word.lower()
            if low == "and":
                toks.append(_Tok("OP", "/\\"))
            elif low == "or":
                toks.append(_Tok("OP", "\\/"))
            elif low in ("not",):
                toks.append(_Tok("OP", "!"))
            elif low == "implies":
                toks.append(_Tok("OP", "->"))
            elif low == "iff":
                toks.append(_Tok("OP", "<->"))
            elif word in ("True", "true"):
                toks.append(_Tok("BOOL", "True"))
            elif word in ("False", "false"):
                toks.append(_Tok("BOOL", "False"))
            else:
                toks.append(_Tok("IDENT", word))
            i = j
            continue
        # Skip unrecognized harmless punctuation like `;`
        i += 1

    # Insert implicit multiplication between NUM and IDENT (e.g., `2x` -> `2 * x`, `3(x+1)` -> `3 * (x+1)`)
    expanded: list[_Tok] = []
    for idx, tk in enumerate(toks):
        expanded.append(tk)
        if idx + 1 < len(toks):
            nxt = toks[idx + 1]
            if tk.kind == "NUM" and (nxt.kind == "IDENT" or (nxt.kind == "PUNCT" and nxt.val == "(")):
                expanded.append(_Tok("OP", "*"))
    return expanded


# ---- General Expression AST (shared by Mode 1 & Mode 3) ----


@dataclass(frozen=True)
class EVal:
    val: Fraction


@dataclass(frozen=True)
class EVar:
    name: str


@dataclass(frozen=True)
class EUnOp:
    op: str
    arg: Any


@dataclass(frozen=True)
class EBinOp:
    op: str  # "+", "-", "*", "/", "^"
    left: Any
    right: Any


@dataclass(frozen=True)
class ECall:
    func: str
    args: tuple[Any, ...]


def _expr_to_linear(expr: Any) -> tuple[dict[str, Fraction], Fraction] | None:
    """Convert an Expression AST to linear form `(coeffs, const)` if linear, else None."""
    if isinstance(expr, EVal):
        return {}, expr.val
    if isinstance(expr, EVar):
        return {expr.name: Fraction(1)}, Fraction(0)
    if isinstance(expr, EUnOp) and expr.op == "-":
        sub = _expr_to_linear(expr.arg)
        if sub is None:
            return None
        return ({k: -v for k, v in sub[0].items()}, -sub[1])
    if isinstance(expr, EBinOp):
        if expr.op in ("+", "-"):
            lf = _expr_to_linear(expr.left)
            rf = _expr_to_linear(expr.right)
            if lf is None or rf is None:
                return None
            out = dict(lf[0])
            sign = Fraction(1) if expr.op == "+" else Fraction(-1)
            for k, v in rf[0].items():
                nv = out.get(k, Fraction(0)) + sign * v
                if nv == 0:
                    out.pop(k, None)
                else:
                    out[k] = nv
            return out, lf[1] + sign * rf[1]
        if expr.op == "*":
            lf = _expr_to_linear(expr.left)
            rf = _expr_to_linear(expr.right)
            if lf is None or rf is None:
                return None
            if not lf[0]:
                c = lf[1]
                return ({k: c * v for k, v in rf[0].items() if c * v != 0}, c * rf[1])
            if not rf[0]:
                c = rf[1]
                return ({k: c * v for k, v in lf[0].items() if c * v != 0}, c * lf[1])
            return None
        if expr.op == "/":
            lf = _expr_to_linear(expr.left)
            rf = _expr_to_linear(expr.right)
            if lf is None or rf is None or rf[0] or rf[1] == 0:
                return None
            c = rf[1]
            return ({k: v / c for k, v in lf[0].items()}, lf[1] / c)
        if expr.op == "^":
            lf = _expr_to_linear(expr.left)
            rf = _expr_to_linear(expr.right)
            if lf is not None and rf is not None and not rf[0]:
                exp = rf[1]
                if exp == 0:
                    return {}, Fraction(1)
                if exp == 1:
                    return lf
                if not lf[0] and exp.denominator == 1 and 0 <= int(exp) <= 20:
                    return {}, lf[1] ** int(exp)
            return None
    return None


def _is_nonnegative_sum_of_even_powers(expr: Any) -> bool:
    """Detect simple provably non-negative expressions over Real/Int/Nat like `x^2`, `x^2 + y^2`, `x^4 + 1`."""
    if isinstance(expr, EVal):
        return expr.val >= 0
    if isinstance(expr, EBinOp):
        if expr.op == "^" and isinstance(expr.right, EVal):
            e = expr.right.val
            if e.denominator == 1 and int(e) > 0 and int(e) % 2 == 0:
                return True
        if expr.op == "+":
            return _is_nonnegative_sum_of_even_powers(expr.left) and _is_nonnegative_sum_of_even_powers(expr.right)
        if expr.op == "*" and isinstance(expr.left, EVal) and expr.left.val >= 0:
            return _is_nonnegative_sum_of_even_powers(expr.right)
        if expr.op == "*" and isinstance(expr.right, EVal) and expr.right.val >= 0:
            return _is_nonnegative_sum_of_even_powers(expr.left)
    return False


def _canonical_expr_str(expr: Any) -> str:
    """Canonical string representation of an Expression AST (commutative ops sorted)."""
    if isinstance(expr, EVal):
        if expr.val.denominator == 1:
            return str(expr.val.numerator)
        return f"({expr.val.numerator}/{expr.val.denominator})"
    if isinstance(expr, EVar):
        return expr.name
    if isinstance(expr, EUnOp):
        return f"({expr.op}{_canonical_expr_str(expr.arg)})"
    if isinstance(expr, EBinOp):
        if expr.op in ("+", "*"):
            parts = _flatten_comm_op(expr, expr.op)
            s_parts = sorted(_canonical_expr_str(p) for p in parts)
            return "(" + f" {expr.op} ".join(s_parts) + ")"
        return f"({_canonical_expr_str(expr.left)} {expr.op} {_canonical_expr_str(expr.right)})"
    if isinstance(expr, ECall):
        args_s = ", ".join(_canonical_expr_str(a) for a in expr.args)
        return f"{expr.func}({args_s})"
    return str(expr)


def _flatten_comm_op(expr: Any, op: str) -> list[Any]:
    if isinstance(expr, EBinOp) and expr.op == op:
        return _flatten_comm_op(expr.left, op) + _flatten_comm_op(expr.right, op)
    return [expr]


class _FormulaParser:
    """Recursive-descent parser for propositional + arithmetic + number-theory formulas."""

    def __init__(self, tokens: list[_Tok], raw: str) -> None:
        self.toks = tokens
        self.raw = raw
        self.pos = 0
        self.depth = 0

    def _peek(self, offset: int = 0) -> _Tok | None:
        idx = self.pos + offset
        return self.toks[idx] if 0 <= idx < len(self.toks) else None

    def _consume(self) -> _Tok:
        tk = self.toks[self.pos]
        self.pos += 1
        return tk

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_EXPR_DEPTH:
            raise OracleInputError(f"Formula nesting exceeds maximum depth ({MAX_EXPR_DEPTH})")

    def _leave(self) -> None:
        self.depth -= 1

    def parse(self) -> Any:
        if not self.toks:
            return FConst(True)
        res = self._parse_iff()
        return res

    def _parse_iff(self) -> Any:
        left = self._parse_implies()
        while (tk := self._peek()) is not None and tk.kind == "OP" and tk.val == "<->":
            self._consume()
            right = self._parse_implies()
            left = FIff(left, right)
        return left

    def _parse_implies(self) -> Any:
        left = self._parse_or()
        if (tk := self._peek()) is not None and tk.kind == "OP" and tk.val == "->":
            self._consume()
            right = self._parse_implies()
            return FImplies(left, right)
        return left

    def _parse_or(self) -> Any:
        items = [self._parse_and()]
        while (tk := self._peek()) is not None and tk.kind == "OP" and tk.val in ("\\/", "||"):
            self._consume()
            items.append(self._parse_and())
        return items[0] if len(items) == 1 else FOr(tuple(items))

    def _parse_and(self) -> Any:
        items = [self._parse_not()]
        while (tk := self._peek()) is not None and tk.kind == "OP" and tk.val in ("/\\", "&&"):
            self._consume()
            items.append(self._parse_not())
        return items[0] if len(items) == 1 else FAnd(tuple(items))

    def _parse_not(self) -> Any:
        tk = self._peek()
        if tk is not None and ((tk.kind == "OP" and tk.val == "!") or (tk.kind == "IDENT" and tk.val == "Not")):
            self._consume()
            self._enter()
            try:
                return FNot(self._parse_not())
            finally:
                self._leave()
        return self._parse_atom()

    def _parse_atom(self) -> Any:
        self._enter()
        try:
            tk = self._peek()
            if tk is None:
                return FConst(True)

            # Parenthesized subformula vs parenthesized arithmetic expression
            if tk.kind == "PUNCT" and tk.val == "(":
                saved = self.pos
                self._consume()
                sub = self._parse_iff()
                if (end_tk := self._peek()) is not None and end_tk.kind == "PUNCT" and end_tk.val == ")":
                    self._consume()
                    # Check if followed by arithmetic or relational operator -> re-parse as arithmetic atom!
                    nxt = self._peek()
                    if nxt is not None and nxt.kind == "OP" and nxt.val in (_FORMULA_REL_OPS | {"+", "-", "*", "/", "^", "**", "|div|"}):
                        self.pos = saved
                    else:
                        return sub
                else:
                    self.pos = saved

            if tk.kind == "BOOL":
                self._consume()
                return FConst(tk.val == "True")

            # Special predicates: Even, Odd, Prime/Nat.Prime, Coprime/Nat.Coprime/Int.Coprime/IsCoprime
            if tk.kind == "IDENT":
                low = tk.val.lower()
                if low in ("even", "odd") and self._peek(1) is not None:
                    self._consume()
                    arg = self._parse_single_ident_arg()
                    if arg is not None:
                        return FParity(var=arg, parity=0 if low == "even" else 1)
                if low in ("prime", "nat.prime", "int.prime") and self._peek(1) is not None:
                    self._consume()
                    arg = self._parse_single_ident_arg()
                    if arg is not None:
                        return FPrime(var=arg, negated=False)
                if low in ("coprime", "nat.coprime", "int.coprime", "iscoprime") and self._peek(1) is not None:
                    self._consume()
                    args = self._parse_multi_ident_args(min_args=2, max_args=4)
                    if len(args) >= 2:
                        return FCoprime(vars=tuple(sorted(args)), negated=False)

            # Parse left arithmetic expression (or bare propositional variable)
            saved = self.pos
            left_expr = self._parse_arith_add()
            nxt = self._peek()

            # Divisibility: `k |div| x`
            if nxt is not None and nxt.kind == "OP" and nxt.val == "|div|":
                self._consume()
                right_expr = self._parse_arith_add()
                if (
                    isinstance(left_expr, EVal)
                    and left_expr.val.denominator == 1
                    and int(left_expr.val) > 0
                    and isinstance(right_expr, EVar)
                ):
                    return FDivides(divisor=int(left_expr.val), var=right_expr.name)
                return FOpaque(
                    canonical=f"dvd({_canonical_expr_str(left_expr)},{_canonical_expr_str(right_expr)})",
                    raw=self.raw,
                )

            # Relational chain: e.g. `0 < x < 1`, `x > 5`, `gcd(x, y) = 1`
            if nxt is not None and nxt.kind == "OP" and nxt.val in _FORMULA_REL_OPS:
                exprs = [left_expr]
                ops: list[str] = []
                while (cur := self._peek()) is not None and cur.kind == "OP" and cur.val in _FORMULA_REL_OPS:
                    ops.append(self._consume().val)
                    exprs.append(self._parse_arith_add())
                rels: list[Any] = []
                for idx, op in enumerate(ops):
                    rels.append(self._build_relation(exprs[idx], op, exprs[idx + 1]))
                return rels[0] if len(rels) == 1 else FAnd(tuple(rels))

            # Bare identifier -> propositional variable `p`
            if isinstance(left_expr, EVar):
                return FVar(left_expr.name)
            return FOpaque(canonical=_canonical_expr_str(left_expr), raw=self.raw)
        finally:
            self._leave()

    def _parse_single_ident_arg(self) -> str | None:
        tk = self._peek()
        if tk is None:
            return None
        if tk.kind == "PUNCT" and tk.val == "(":
            self._consume()
            inner = self._peek()
            if inner is not None and inner.kind == "IDENT":
                self._consume()
                if (cl := self._peek()) is not None and cl.kind == "PUNCT" and cl.val == ")":
                    self._consume()
                return inner.val
            return None
        if tk.kind == "IDENT":
            return self._consume().val
        return None

    def _parse_multi_ident_args(self, *, min_args: int = 2, max_args: int = 4) -> list[str]:
        out: list[str] = []
        tk = self._peek()
        if tk is not None and tk.kind == "PUNCT" and tk.val == "(":
            self._consume()
            while len(out) < max_args:
                cur = self._peek()
                if cur is None:
                    break
                if cur.kind == "PUNCT" and cur.val == ")":
                    self._consume()
                    break
                if cur.kind == "PUNCT" and cur.val == ",":
                    self._consume()
                    continue
                if cur.kind == "IDENT":
                    out.append(self._consume().val)
                else:
                    break
            return out
        while len(out) < min_args:
            cur = self._peek()
            if cur is not None and cur.kind == "IDENT":
                out.append(self._consume().val)
            else:
                break
        return out

    def _build_relation(self, lhs: Any, op: str, rhs: Any) -> Any:
        # Recognize `gcd(x, y) = 1`, `gcd(x, y) > 1`, `gcd(x, y) != 1`, `1 < gcd(x, y)`
        gcd_rel = self._try_gcd_relation(lhs, op, rhs)
        if gcd_rel is not None:
            return gcd_rel

        # Try exact linear form
        lf = _expr_to_linear(lhs)
        rf = _expr_to_linear(rhs)
        if lf is not None and rf is not None:
            coeffs = dict(lf[0])
            for k, v in rf[0].items():
                nv = coeffs.get(k, Fraction(0)) - v
                if nv == 0:
                    coeffs.pop(k, None)
                else:
                    coeffs[k] = nv
            const = lf[1] - rf[1]
            return _make_linrel(coeffs, const, op)

        # Nonlinear provable-sign check (e.g. `x^2 < 0`, `x^2 + y^2 < 0`, `x^2 = -1`, `x^2 + 1 = 0`)
        if isinstance(rhs, EVal) and _is_nonnegative_sum_of_even_powers(lhs):
            if (op == "<" and rhs.val <= 0) or (op in ("=", "<=") and rhs.val < 0):
                return FConst(False)
        if isinstance(lhs, EVal) and _is_nonnegative_sum_of_even_powers(rhs):
            if (op == ">" and lhs.val <= 0) or (op in ("=", ">=") and lhs.val < 0):
                return FConst(False)

        # Canonical opaque relation
        l_s = _canonical_expr_str(lhs)
        r_s = _canonical_expr_str(rhs)
        if op in ("=", "!="):
            pair = sorted([l_s, r_s])
            canon = f"({pair[0]} = {pair[1]})"
            return FOpaque(canonical=canon, raw=self.raw, negated=(op == "!="))
        return FOpaque(canonical=f"({l_s} {op} {r_s})", raw=self.raw, negated=False)

    def _try_gcd_relation(self, lhs: Any, op: str, rhs: Any) -> Any | None:
        gcd_call = None
        val_node = None
        eff_op = op
        if isinstance(lhs, ECall) and lhs.func.lower() in ("gcd", "nat.gcd", "int.gcd") and isinstance(rhs, EVal):
            gcd_call = lhs
            val_node = rhs
        elif isinstance(rhs, ECall) and rhs.func.lower() in ("gcd", "nat.gcd", "int.gcd") and isinstance(lhs, EVal):
            gcd_call = rhs
            val_node = lhs
            eff_op = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "=", "!=": "!="}[op]
        if gcd_call is None or val_node is None:
            return None
        # Flatten nested gcd(gcd(x, y), z)
        var_names: list[str] = []

        def _collect_gcd_vars(node: Any) -> bool:
            if isinstance(node, EVar):
                var_names.append(node.name)
                return True
            if isinstance(node, ECall) and node.func.lower() in ("gcd", "nat.gcd", "int.gcd"):
                return all(_collect_gcd_vars(a) for a in node.args)
            return False

        if not _collect_gcd_vars(gcd_call) or len(var_names) < 2:
            return None
        v_tuple = tuple(sorted(set(var_names)))
        if val_node.val == 1:
            if eff_op == "=":
                return FCoprime(vars=v_tuple, negated=False)
            if eff_op in (">", "!="):
                return FCoprime(vars=v_tuple, negated=True)
        if val_node.val == 2 and eff_op == ">=":
            return FCoprime(vars=v_tuple, negated=True)
        return None

    def _parse_arith_add(self) -> Any:
        left = self._parse_arith_mul()
        while (tk := self._peek()) is not None and tk.kind == "OP" and tk.val in ("+", "-"):
            op = self._consume().val
            right = self._parse_arith_mul()
            left = EBinOp(op, left, right)
        return left

    def _parse_arith_mul(self) -> Any:
        left = self._parse_arith_unary()
        while (tk := self._peek()) is not None and tk.kind == "OP" and tk.val in ("*", "/"):
            op = self._consume().val
            right = self._parse_arith_unary()
            left = EBinOp(op, left, right)
        return left

    def _parse_arith_unary(self) -> Any:
        tk = self._peek()
        if tk is not None and tk.kind == "OP" and tk.val in ("+", "-"):
            op = self._consume().val
            arg = self._parse_arith_unary()
            return arg if op == "+" else EUnOp("-", arg)
        return self._parse_arith_pow()

    def _parse_arith_pow(self) -> Any:
        base = self._parse_arith_primary()
        tk = self._peek()
        if tk is not None and tk.kind == "OP" and tk.val in ("^", "**"):
            self._consume()
            exp = self._parse_arith_unary()
            return EBinOp("^", base, exp)
        return base

    def _parse_arith_primary(self) -> Any:
        tk = self._peek()
        if tk is None:
            return EVal(Fraction(0))
        if tk.kind == "NUM":
            self._consume()
            return EVal(Fraction(tk.val))
        if tk.kind == "PUNCT" and tk.val == "(":
            self._consume()
            self._enter()
            try:
                inner = self._parse_arith_add()
                if (cl := self._peek()) is not None and cl.kind == "PUNCT" and cl.val == ")":
                    self._consume()
                return inner
            finally:
                self._leave()
        if tk.kind == "IDENT":
            name = self._consume().val
            # Function call with parentheses: `gcd(x, y)`
            nxt = self._peek()
            if nxt is not None and nxt.kind == "PUNCT" and nxt.val == "(":
                self._consume()
                args: list[Any] = []
                while True:
                    cur = self._peek()
                    if cur is None:
                        break
                    if cur.kind == "PUNCT" and cur.val == ")":
                        self._consume()
                        break
                    if cur.kind == "PUNCT" and cur.val == ",":
                        self._consume()
                        continue
                    args.append(self._parse_arith_add())
                return ECall(func=name, args=tuple(args))
            # Lean curried function application for `Nat.gcd x y` / `Int.gcd x y` / `gcd x y`
            if name.lower() in ("gcd", "nat.gcd", "int.gcd"):
                a1 = self._parse_arith_primary()
                a2 = self._parse_arith_primary()
                return ECall(func=name, args=(a1, a2))
            return EVar(name)
        # Fallback
        self._consume()
        return EVar(tk.val)


def _parse_formula(text: str) -> Any:
    toks = _tokenize_formula(text)
    parser = _FormulaParser(toks, text)
    return parser.parse()


def _to_nnf(formula: Any, negated: bool = False) -> Any:
    """Convert formula AST to Negation Normal Form (eliminating ->, <->, pushing ! inward)."""
    if isinstance(formula, FConst):
        return FConst(not formula.value if negated else formula.value)
    if isinstance(formula, FVar):
        return FNot(formula) if negated else formula
    if isinstance(formula, FNot):
        return _to_nnf(formula.inner, not negated)
    if isinstance(formula, FAnd):
        mapped = tuple(_to_nnf(x, negated) for x in formula.items)
        return FOr(mapped) if negated else FAnd(mapped)
    if isinstance(formula, FOr):
        mapped = tuple(_to_nnf(x, negated) for x in formula.items)
        return FAnd(mapped) if negated else FOr(mapped)
    if isinstance(formula, FImplies):
        # A -> B  ===  !A \/ B ;  !(A -> B)  ===  A /\ !B
        if negated:
            return FAnd((_to_nnf(formula.lhs, False), _to_nnf(formula.rhs, True)))
        return FOr((_to_nnf(formula.lhs, True), _to_nnf(formula.rhs, False)))
    if isinstance(formula, FIff):
        a = _to_nnf(formula.lhs, False)
        na = _to_nnf(formula.lhs, True)
        b = _to_nnf(formula.rhs, False)
        nb = _to_nnf(formula.rhs, True)
        if negated:
            return FOr((FAnd((a, nb)), FAnd((na, b))))
        return FOr((FAnd((a, b)), FAnd((na, nb))))
    if isinstance(formula, FLinRel):
        op = _negate_rel_op(formula.op) if negated else formula.op
        if op == "!=":
            # Split `e != 0` into `(e < 0) \/ (e > 0)`
            return FOr((
                FLinRel(formula.coeffs, formula.const, "<"),
                FLinRel(formula.coeffs, formula.const, ">"),
            ))
        return FLinRel(formula.coeffs, formula.const, op)
    if isinstance(formula, FParity):
        return FParity(formula.var, 1 - formula.parity if negated else formula.parity)
    if isinstance(formula, FDivides):
        return FDivides(formula.divisor, formula.var, not formula.negated if negated else formula.negated)
    if isinstance(formula, FPrime):
        return FPrime(formula.var, not formula.negated if negated else formula.negated)
    if isinstance(formula, FCoprime):
        return FCoprime(formula.vars, not formula.negated if negated else formula.negated)
    if isinstance(formula, FOpaque):
        return FOpaque(formula.canonical, formula.raw, not formula.negated if negated else formula.negated)
    return formula


# ---- Exact Rational Simplex Solver (Bland's Rule) ----


def _simplex_pivot(tab: list[list[Fraction]], basis: list[int], pivot_row: int, pivot_col: int) -> None:
    pv = tab[pivot_row][pivot_col]
    inv = Fraction(1) / pv
    row_p = tab[pivot_row]
    ncols = len(row_p)
    for j in range(ncols):
        row_p[j] *= inv
    for i in range(len(tab)):
        if i == pivot_row:
            continue
        factor = tab[i][pivot_col]
        if factor == 0:
            continue
        row_i = tab[i]
        for j in range(ncols):
            row_i[j] -= factor * row_p[j]
    basis[pivot_row] = pivot_col


def _run_simplex_maximize(
    tab: list[list[Fraction]],
    basis: list[int],
    num_vars: int,
    *,
    max_pivots: int = MAX_SIMPLEX_PIVOTS,
) -> tuple[str, int]:
    """Run exact Bland's-rule Simplex maximizing objective row `tab[-1]`.

    Objective row stores reduced costs `c_bar` such that maximizing z means entering any
    column `j < num_vars` with `tab[-1][j] > 0`, and current objective value is `-tab[-1][-1]`.
    Returns `(status, pivots_used)` where status is `"OPTIMAL" | "UNBOUNDED" | "LIMIT"`.
    """
    m = len(tab) - 1
    pivots = 0
    while pivots < max_pivots:
        obj = tab[m]
        enter = -1
        for j in range(num_vars):
            if obj[j] > 0:
                enter = j
                break
        if enter == -1:
            return "OPTIMAL", pivots

        leave = -1
        best_ratio: Fraction | None = None
        for i in range(m):
            a_ij = tab[i][enter]
            if a_ij > 0:
                ratio = tab[i][-1] / a_ij
                if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[i] < basis[leave]):
                    best_ratio = ratio
                    leave = i
        if leave == -1:
            return "UNBOUNDED", pivots

        _simplex_pivot(tab, basis, leave, enter)
        pivots += 1
    return "LIMIT", pivots


def _solve_lra_exact(
    vars_list: list[str],
    domains: dict[str, str],
    constraints: list[tuple[dict[str, Fraction], Fraction, bool]],
) -> tuple[str, dict[str, Fraction] | None]:
    """Exact real linear feasibility solver over `Fraction`.

    Each constraint is `(coeffs, rhs, is_strict)` representing:
      - `sum(coeffs[v] * v) <= rhs` when `is_strict == False`
      - `sum(coeffs[v] * v) < rhs`  when `is_strict == True`

    Uses exact Phase-I + Phase-II Simplex with auxiliary strictness margin `0 <= t <= 1`.
    Returns `("SAT", witness_dict) | ("UNSAT", None) | ("LIMIT", None)`.
    """
    if not constraints:
        witness = {}
        for v in vars_list:
            dom = domains.get(v, "Real")
            witness[v] = Fraction(1) if dom in ("PNat", "PosReal") else Fraction(0)
        return "SAT", witness

    # Map original variables to non-negative simplex columns
    # Nat/NNReal/PNat: v = u >= 0; Int/Real/Rat: v = u_pos - u_neg
    col_map: dict[str, tuple[int, int | None]] = {}
    num_orig_cols = 0
    extra_constraints: list[tuple[dict[str, Fraction], Fraction, bool]] = []
    for v in vars_list:
        dom = domains.get(v, "Real")
        if dom in ("Nat", "PNat", "NNReal", "PosReal"):
            col_map[v] = (num_orig_cols, None)
            num_orig_cols += 1
            if dom == "PNat":
                extra_constraints.append(({v: Fraction(-1)}, Fraction(-1), False))  # v >= 1
            elif dom == "PosReal":
                extra_constraints.append(({v: Fraction(-1)}, Fraction(0), True))    # v > 0
        else:
            col_map[v] = (num_orig_cols, num_orig_cols + 1)
            num_orig_cols += 2

    all_c = list(constraints) + extra_constraints
    has_strict = any(sc for _, _, sc in all_c)
    t_col = num_orig_cols if has_strict else -1
    num_dec = num_orig_cols + (1 if has_strict else 0)

    # Build linear inequality rows `A x <= b`
    rows_a: list[list[Fraction]] = []
    rows_b: list[Fraction] = []
    for coeffs, rhs, is_strict in all_c:
        row = [Fraction(0)] * num_dec
        nonzero = False
        for v, c in coeffs.items():
            if c == 0:
                continue
            pos_c, neg_c = col_map[v]
            row[pos_c] += c
            if neg_c is not None:
                row[neg_c] -= c
            nonzero = True
        if not nonzero:
            if (is_strict and Fraction(0) >= rhs) or (not is_strict and Fraction(0) > rhs):
                return "UNSAT", None
            continue
        if is_strict:
            row[t_col] = Fraction(1)
        rows_a.append(row)
        rows_b.append(rhs)

    if has_strict:
        # Cap strict margin t <= 1 so Phase II is guaranteed bounded!
        cap_row = [Fraction(0)] * num_dec
        cap_row[t_col] = Fraction(1)
        rows_a.append(cap_row)
        rows_b.append(Fraction(1))

    m = len(rows_a)
    if m == 0:
        witness = {v: Fraction(1) if domains.get(v) in ("PNat", "PosReal") else Fraction(0) for v in vars_list}
        return "SAT", witness

    # Slack/surplus columns + artificial columns where b_i < 0
    num_slacks = m
    art_rows: list[int] = [i for i in range(m) if rows_b[i] < 0]
    num_art = len(art_rows)
    total_vars = num_dec + num_slacks + num_art

    tab: list[list[Fraction]] = []
    basis: list[int] = []
    art_idx = 0
    art_cols: set[int] = set()

    for i in range(m):
        row = [Fraction(0)] * (total_vars + 1)
        if rows_b[i] >= 0:
            for j in range(num_dec):
                row[j] = rows_a[i][j]
            slack_col = num_dec + i
            row[slack_col] = Fraction(1)
            row[-1] = rows_b[i]
            basis.append(slack_col)
        else:
            for j in range(num_dec):
                row[j] = -rows_a[i][j]
            surplus_col = num_dec + i
            row[surplus_col] = Fraction(-1)
            a_col = num_dec + num_slacks + art_idx
            row[a_col] = Fraction(1)
            row[-1] = -rows_b[i]
            basis.append(a_col)
            art_cols.add(a_col)
            art_idx += 1
        tab.append(row)

    # Phase I: minimize sum(artificial) <=> maximize -sum(artificial)
    if num_art > 0:
        obj = [Fraction(0)] * (total_vars + 1)
        for i in range(m):
            if basis[i] in art_cols:
                for j in range(total_vars + 1):
                    obj[j] += tab[i][j]
        for a_col in art_cols:
            obj[a_col] = Fraction(0)
        tab.append(obj)

        status, _ = _run_simplex_maximize(tab, basis, total_vars)
        if status == "LIMIT":
            return "LIMIT", None
        # Objective value of -sum(a_i) is -tab[-1][-1], so sum(a_i) = tab[-1][-1]
        if tab[-1][-1] > 0:
            return "UNSAT", None

        # Drive out any degenerate artificial variables remaining in basis
        tab.pop()
        non_art_vars = num_dec + num_slacks
        keep_rows: list[int] = []
        for i in range(len(tab)):
            if basis[i] in art_cols:
                piv_col = -1
                for j in range(non_art_vars):
                    if tab[i][j] != 0:
                        piv_col = j
                        break
                if piv_col != -1:
                    _simplex_pivot(tab, basis, i, piv_col)
                    keep_rows.append(i)
                # else redundant 0 = 0 row, drop cleanly
            else:
                keep_rows.append(i)

        tab = [[tab[i][j] for j in range(non_art_vars)] + [tab[i][-1]] for i in keep_rows]
        basis = [basis[i] for i in keep_rows]
        m = len(tab)
    else:
        non_art_vars = num_dec + num_slacks

    # Phase II: if strict inequalities exist, maximize t_col (bounded above by 1)
    if has_strict:
        obj = [Fraction(0)] * (non_art_vars + 1)
        obj[t_col] = Fraction(1)
        for i in range(m):
            if basis[i] == t_col:
                for j in range(non_art_vars + 1):
                    obj[j] -= tab[i][j]
                break
        tab.append(obj)

        status, _ = _run_simplex_maximize(tab, basis, non_art_vars)
        if status == "LIMIT":
            return "LIMIT", None
        t_val = Fraction(0)
        for i in range(m):
            if basis[i] == t_col:
                t_val = tab[i][-1]
                break
        if t_val <= 0:
            return "UNSAT", None
        tab.pop()

    # Reconstruct exact Fraction solution
    sol_cols = [Fraction(0)] * non_art_vars
    for i in range(m):
        if basis[i] < non_art_vars:
            sol_cols[basis[i]] = tab[i][-1]

    witness: dict[str, Fraction] = {}
    for v in vars_list:
        pos_c, neg_c = col_map[v]
        val = sol_cols[pos_c] - (sol_cols[neg_c] if neg_c is not None else Fraction(0))
        witness[v] = val
    return "SAT", witness


def _tighten_integer_constraint(
    coeffs: dict[str, Fraction],
    rhs: Fraction,
    is_strict: bool,
    is_eq: bool,
    domains: dict[str, str],
) -> tuple[str, tuple[dict[str, Fraction], Fraction, bool] | None]:
    """Tighten a constraint whose variables are all integer-valued using exact GCD divisibility."""
    if not coeffs:
        if is_eq:
            return ("TRIVIAL", None) if rhs == 0 else ("UNSAT", None)
        if is_strict:
            return ("TRIVIAL", None) if Fraction(0) < rhs else ("UNSAT", None)
        return ("TRIVIAL", None) if Fraction(0) <= rhs else ("UNSAT", None)

    if not all(_is_integer_domain(domains.get(v, "Real")) for v in coeffs):
        return ("KEEP", (coeffs, rhs, is_strict))

    # Clear denominators across coefficients only (keep rhs exact)
    lcm_den = 1
    for c in coeffs.values():
        lcm_den = math.lcm(lcm_den, c.denominator)
    int_coeffs = {v: int(c * lcm_den) for v, c in coeffs.items()}
    scaled_rhs = rhs * lcm_den
    g = 0
    for ic in int_coeffs.values():
        g = math.gcd(g, abs(ic))
    if g == 0:
        return ("UNSAT", None) if scaled_rhs < 0 or (is_strict and scaled_rhs <= 0) else ("TRIVIAL", None)

    red_coeffs = {v: Fraction(ic // g) for v, ic in int_coeffs.items()}
    red_rhs = scaled_rhs / g

    if is_eq:
        if red_rhs.denominator != 1:
            return ("UNSAT", None)
        return ("KEEP_EQ", (red_coeffs, red_rhs, False))

    if is_strict:
        if red_rhs.denominator == 1:
            tight_rhs = Fraction(red_rhs.numerator - 1)
        else:
            tight_rhs = Fraction(math.floor(red_rhs))
    else:
        tight_rhs = Fraction(math.floor(red_rhs))
    return ("KEEP", (red_coeffs, tight_rhs, False))


def _solve_linear_conjunction(
    lin_rels: list[FLinRel],
    parities: list[FParity],
    divides: list[FDivides],
    primes: list[FPrime],
    coprimes: list[FCoprime],
    domains: dict[str, str],
) -> tuple[str, dict[str, Fraction] | None, dict[str, Any]]:
    """Solve a conjunction of linear + number-theoretic atoms over Int/Nat/Real.

    Returns `(status, witness, meta)` where status is `"SAT" | "UNSAT" | "INCONCLUSIVE"`.
    """
    meta: dict[str, Any] = {"real_relaxation_satisfiable": None, "reason": ""}

    # Fast check for direct contradiction on Prime / Coprime / Parity
    parity_seen: dict[str, int] = {}
    for p in parities:
        if p.var in parity_seen and parity_seen[p.var] != p.parity:
            meta["reason"] = f"Variable '{p.var}' cannot be both Even and Odd."
            return "UNSAT", None, meta
        parity_seen[p.var] = p.parity

    prime_pos: set[str] = set()
    prime_neg: set[str] = set()
    for pr in primes:
        if pr.negated:
            prime_neg.add(pr.var)
        else:
            prime_pos.add(pr.var)
    if prime_pos & prime_neg:
        v = sorted(prime_pos & prime_neg)[0]
        meta["reason"] = f"Variable '{v}' cannot be both Prime and ¬Prime."
        return "UNSAT", None, meta

    cop_pos: set[tuple[str, ...]] = set()
    cop_neg: set[tuple[str, ...]] = set()
    for cp in coprimes:
        if cp.negated:
            cop_neg.add(cp.vars)
        else:
            cop_pos.add(cp.vars)
    if cop_pos & cop_neg:
        vs = sorted(cop_pos & cop_neg)[0]
        meta["reason"] = f"Variables {list(vs)} cannot be both Coprime and ¬Coprime."
        return "UNSAT", None, meta

    # Collect variables & effective domains
    eff_domains = dict(domains)
    all_vars: set[str] = set()
    for r in lin_rels:
        for v, _ in r.coeffs:
            all_vars.add(v)
    for p in parities:
        all_vars.add(p.var)
        eff_domains.setdefault(p.var, "Int")
    for d in divides:
        all_vars.add(d.var)
        eff_domains.setdefault(d.var, "Int")
    for pr in primes:
        all_vars.add(pr.var)
        eff_domains.setdefault(pr.var, "Nat")
    for cp in coprimes:
        for v in cp.vars:
            all_vars.add(v)
            eff_domains.setdefault(v, "Nat")

    if len(all_vars) > MAX_VARS:
        meta["reason"] = f"Variable count exceeds cap ({MAX_VARS})."
        return "INCONCLUSIVE", None, meta

    # Encode linear relations into raw inequalities (before and after integer tightening)
    aux_vars: list[str] = []
    raw_lra: list[tuple[dict[str, Fraction], Fraction, bool]] = []
    tight_lia: list[tuple[dict[str, Fraction], Fraction, bool]] = []

    def _add_rel(coeffs: dict[str, Fraction], rhs: Fraction, op: str) -> bool:
        """Add relation `sum c_i v_i <op> rhs`. Returns False on immediate contradiction."""
        if op == "=":
            raw_lra.append((coeffs, rhs, False))
            raw_lra.append(({k: -v for k, v in coeffs.items()}, -rhs, False))
            st, res = _tighten_integer_constraint(coeffs, rhs, False, True, eff_domains)
            if st == "UNSAT":
                return False
            if res is not None:
                c2, r2, _ = res
                tight_lia.append((c2, r2, False))
                tight_lia.append(({k: -v for k, v in c2.items()}, -r2, False))
            return True
        if op in ("<=", "<"):
            is_s = op == "<"
            raw_lra.append((coeffs, rhs, is_s))
            st, res = _tighten_integer_constraint(coeffs, rhs, is_s, False, eff_domains)
            if st == "UNSAT":
                return False
            if res is not None:
                tight_lia.append(res)
            return True
        if op in (">=", ">"):
            is_s = op == ">"
            neg_c = {k: -v for k, v in coeffs.items()}
            raw_lra.append((neg_c, -rhs, is_s))
            st, res = _tighten_integer_constraint(neg_c, -rhs, is_s, False, eff_domains)
            if st == "UNSAT":
                return False
            if res is not None:
                tight_lia.append(res)
            return True
        return True

    for r in lin_rels:
        c_dict = dict(r.coeffs)
        rhs = -r.const
        if not _add_rel(c_dict, rhs, r.op):
            # Check whether real relaxation would have been satisfiable
            vars_now = sorted(all_vars | set(aux_vars))
            r_stat, _ = _solve_lra_exact(vars_now, {v: "Real" for v in vars_now}, raw_lra)
            meta["real_relaxation_satisfiable"] = r_stat == "SAT"
            meta["reason"] = "Exact integer GCD / tightness contradiction."
            return "UNSAT", None, meta

    # Encode Prime lower bound (p >= 2)
    for pv in sorted(prime_pos):
        if not _add_rel({pv: Fraction(1)}, Fraction(2), ">="):
            meta["reason"] = f"Prime '{pv}' must satisfy {pv} >= 2."
            return "UNSAT", None, meta
        # If p is both Prime and Even, then p = 2!
        if parity_seen.get(pv) == 0:
            if not _add_rel({pv: Fraction(1)}, Fraction(2), "="):
                meta["reason"] = f"Even prime '{pv}' must equal 2."
                return "UNSAT", None, meta

    # Encode Parity (`Even v` => `v - 2*k = 0`; `Odd v` => `v - 2*k = 1`)
    for idx, p in enumerate(parities):
        k_name = f"__par_{idx}"
        aux_vars.append(k_name)
        eff_domains[k_name] = "Int"
        if not _add_rel({p.var: Fraction(1), k_name: Fraction(-2)}, Fraction(p.parity), "="):
            meta["reason"] = f"Parity constraint on '{p.var}' is unsatisfiable."
            return "UNSAT", None, meta

    # Encode positive Divides (`d | v` => `v - d*k = 0`)
    neg_divides: list[FDivides] = []
    for idx, dv in enumerate(divides):
        if dv.negated:
            neg_divides.append(dv)
            continue
        k_name = f"__dvd_{idx}"
        aux_vars.append(k_name)
        eff_domains[k_name] = "Int"
        if not _add_rel({dv.var: Fraction(1), k_name: Fraction(-dv.divisor)}, Fraction(0), "="):
            meta["reason"] = f"Divisibility constraint {dv.divisor} | {dv.var} is unsatisfiable."
            return "UNSAT", None, meta

    vars_ordered = sorted(all_vars) + aux_vars
    int_vars = [v for v in vars_ordered if _is_integer_domain(eff_domains.get(v, "Real"))]

    # Solve Real Relaxation first
    lra_stat, lra_wit = _solve_lra_exact(vars_ordered, eff_domains, tight_lia)
    if lra_stat == "UNSAT":
        # Check if untightened real relaxation was SAT (distinguish integer-only gap!)
        if raw_lra != tight_lia:
            r_only_doms = {v: ("Real" if eff_domains.get(v) == "Int" else eff_domains.get(v, "Real")) for v in vars_ordered}
            r_st, _ = _solve_lra_exact(vars_ordered, r_only_doms, raw_lra)
            meta["real_relaxation_satisfiable"] = r_st == "SAT"
        else:
            meta["real_relaxation_satisfiable"] = False
        meta["reason"] = "Linear inequality system is infeasible."
        return "UNSAT", None, meta
    if lra_stat == "LIMIT":
        meta["reason"] = "Simplex pivot budget reached."
        return "INCONCLUSIVE", None, meta

    meta["real_relaxation_satisfiable"] = True

    # Helper to verify extra side predicates (`Prime`, `Coprime`, `not Divides`)
    def _check_extra_predicates(sol: dict[str, Fraction]) -> bool:
        for pr in primes:
            val = sol.get(pr.var)
            if val is None or val.denominator != 1:
                return False
            isp = _is_prime_int(int(val))
            if (not pr.negated and not isp) or (pr.negated and isp):
                return False
        for cp in coprimes:
            vals = [sol.get(v) for v in cp.vars]
            if any(x is None or x.denominator != 1 for x in vals):
                return False
            g = 0
            for x in vals:
                assert x is not None
                g = math.gcd(g, abs(int(x)))
            is_cop = g == 1
            if (not cp.negated and not is_cop) or (cp.negated and is_cop):
                return False
        for nd in neg_divides:
            val = sol.get(nd.var)
            if val is None or val.denominator != 1:
                return False
            if int(val) % nd.divisor == 0:
                return False
        return True

    # If no integer variables and no extra predicates -> try snapping to clean integer witness if feasible!
    if not int_vars and not primes and not coprimes and not neg_divides:
        assert lra_wit is not None
        snapped = _try_snap_clean_witness(lra_wit, tight_lia, eff_domains)
        return "SAT", {v: snapped[v] for v in sorted(all_vars)}, meta

    # Branch-and-Bound for exact integer feasibility
    assert lra_wit is not None
    stack: list[list[tuple[dict[str, Fraction], Fraction, bool]]] = [[]]
    nodes_explored = 0
    best_int_witness: dict[str, Fraction] | None = None

    while stack and nodes_explored < MAX_BB_NODES:
        extra = stack.pop()
        nodes_explored += 1
        st, sol = _solve_lra_exact(vars_ordered, eff_domains, tight_lia + extra)
        if st == "UNSAT":
            continue
        if st == "LIMIT" or sol is None:
            meta["reason"] = "Branch-and-bound simplex budget reached."
            return "INCONCLUSIVE", None, meta

        frac_var = None
        for v in int_vars:
            if sol[v].denominator != 1:
                frac_var = v
                break
        if frac_var is None:
            if _check_extra_predicates(sol):
                best_int_witness = {v: sol[v] for v in sorted(all_vars)}
                return "SAT", best_int_witness, meta
            # Try small bounded neighborhood perturbation for Prime / Coprime / not-Divides
            perturbed = _search_extra_predicate_witness(
                sol, sorted(all_vars), eff_domains, lin_rels, parities, divides, primes, coprimes
            )
            if perturbed is not None:
                return "SAT", perturbed, meta
            continue

        fv = sol[frac_var]
        lo = Fraction(math.floor(fv))
        hi = Fraction(math.ceil(fv))
        # Push upper branch and lower branch
        stack.append(extra + [({frac_var: Fraction(-1)}, -hi, False)])
        stack.append(extra + [({frac_var: Fraction(1)}, lo, False)])

    if nodes_explored >= MAX_BB_NODES:
        meta["reason"] = f"Integer branch-and-bound budget ({MAX_BB_NODES}) exhausted."
        return "INCONCLUSIVE", None, meta

    if primes or coprimes or neg_divides:
        meta["reason"] = "No witness satisfies combined linear and number-theoretic constraints."
        return "INCONCLUSIVE", None, meta

    meta["reason"] = "No integer solution exists (proven via exact integer branch-and-bound)."
    return "UNSAT", None, meta


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def _try_snap_clean_witness(
    wit: dict[str, Fraction],
    constraints: list[tuple[dict[str, Fraction], Fraction, bool]],
    domains: dict[str, str],
) -> dict[str, Fraction]:
    """If rounding each coordinate to nearest integer still satisfies all constraints, prefer integer witness."""
    cand = {}
    for v, val in wit.items():
        if val.denominator == 1:
            cand[v] = val
        else:
            r = Fraction(round(float(val)))
            if domains.get(v) in ("Nat", "NNReal") and r < 0:
                r = Fraction(0)
            if domains.get(v) in ("PNat", "PosReal") and r <= 0:
                r = Fraction(1)
            cand[v] = r

    for coeffs, rhs, is_strict in constraints:
        lhs_val = sum((c * cand[v] for v, c in coeffs.items()), Fraction(0))
        if is_strict and not (lhs_val < rhs):
            return wit
        if not is_strict and not (lhs_val <= rhs):
            return wit
    return cand


def _eval_atom_on_witness(atom: Any, num_wit: dict[str, Fraction], bool_wit: dict[str, bool]) -> bool | None:
    """Independently verify any formula AST on concrete witness assignments."""
    if isinstance(atom, FConst):
        return atom.value
    if isinstance(atom, FVar):
        return bool_wit.get(atom.name, True)
    if isinstance(atom, FNot):
        iv = _eval_atom_on_witness(atom.inner, num_wit, bool_wit)
        return (not iv) if iv is not None else None
    if isinstance(atom, FAnd):
        vals = [_eval_atom_on_witness(x, num_wit, bool_wit) for x in atom.items]
        if any(v is False for v in vals):
            return False
        if any(v is None for v in vals):
            return None
        return True
    if isinstance(atom, FOr):
        vals = [_eval_atom_on_witness(x, num_wit, bool_wit) for x in atom.items]
        if any(v is True for v in vals):
            return True
        if any(v is None for v in vals):
            return None
        return False
    if isinstance(atom, FImplies):
        lv = _eval_atom_on_witness(atom.lhs, num_wit, bool_wit)
        rv = _eval_atom_on_witness(atom.rhs, num_wit, bool_wit)
        if lv is False or rv is True:
            return True
        if lv is True and rv is False:
            return False
        return None
    if isinstance(atom, FIff):
        lv = _eval_atom_on_witness(atom.lhs, num_wit, bool_wit)
        rv = _eval_atom_on_witness(atom.rhs, num_wit, bool_wit)
        if lv is None or rv is None:
            return None
        return lv == rv
    if isinstance(atom, FLinRel):
        total = atom.const
        for v, c in atom.coeffs:
            if v not in num_wit:
                return None
            total += c * num_wit[v]
        if atom.op == "=":
            return total == 0
        if atom.op == "!=":
            return total != 0
        if atom.op == "<":
            return total < 0
        if atom.op == "<=":
            return total <= 0
        if atom.op == ">":
            return total > 0
        if atom.op == ">=":
            return total >= 0
        return None
    if isinstance(atom, FParity):
        val = num_wit.get(atom.var)
        if val is None or val.denominator != 1:
            return False
        return (int(val) % 2) == atom.parity
    if isinstance(atom, FDivides):
        val = num_wit.get(atom.var)
        if val is None or val.denominator != 1:
            return False
        holds = (int(val) % atom.divisor) == 0
        return (not holds) if atom.negated else holds
    if isinstance(atom, FPrime):
        val = num_wit.get(atom.var)
        if val is None or val.denominator != 1:
            return False
        holds = _is_prime_int(int(val))
        return (not holds) if atom.negated else holds
    if isinstance(atom, FCoprime):
        vals = [num_wit.get(v) for v in atom.vars]
        if any(x is None or x.denominator != 1 for x in vals):
            return False
        g = 0
        for x in vals:
            assert x is not None
            g = math.gcd(g, abs(int(x)))
        holds = g == 1
        return (not holds) if atom.negated else holds
    if isinstance(atom, FOpaque):
        return None
    return None


def _search_extra_predicate_witness(
    base_sol: dict[str, Fraction],
    user_vars: list[str],
    domains: dict[str, str],
    lin_rels: list[FLinRel],
    parities: list[FParity],
    divides: list[FDivides],
    primes: list[FPrime],
    coprimes: list[FCoprime],
) -> dict[str, Fraction] | None:
    """Deterministic small neighborhood search around an LP integer solution for Prime/Coprime witnesses."""
    if not user_vars or len(user_vars) > 4:
        return None
    cand_lists: list[list[Fraction]] = []
    for v in user_vars:
        bv = int(base_sol.get(v, Fraction(0)))
        dom = domains.get(v, "Int")
        lo = 1 if dom == "PNat" else (0 if dom == "Nat" else bv - 3)
        pts = sorted({Fraction(x) for x in range(max(lo, bv - 2), max(lo, bv) + 7)})[:8]
        cand_lists.append(pts)

    atoms: list[Any] = list(lin_rels) + list(parities) + list(divides) + list(primes) + list(coprimes)
    checked = 0

    def _rec(idx: int, cur: dict[str, Fraction]) -> dict[str, Fraction] | None:
        nonlocal checked
        if checked >= 512:
            return None
        if idx == len(user_vars):
            checked += 1
            if all(_eval_atom_on_witness(a, cur, {}) is True for a in atoms):
                return dict(cur)
            return None
        v = user_vars[idx]
        for pt in cand_lists[idx]:
            cur[v] = pt
            got = _rec(idx + 1, cur)
            if got is not None:
                return got
        return None

    return _rec(0, {})


# ---- DPLL(T) Driver ----


def _dpll_solve_formulas(
    formulas: list[Any],
    domains: dict[str, str],
) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
    """Run DPLL(T) over NNF formulas + exact LRA/LIA theory solver.

    Returns `(status, witness_dict, meta)` where status in `("SATISFIABLE", "VACUOUS", "INCONCLUSIVE")`.
    """
    nnf_list = [_to_nnf(f, False) for f in formulas]
    splits = [0]
    saw_inconclusive = [False]
    last_reason = [""]
    last_real_sat: list[bool | None] = [None]

    def _solve_branch(active: list[Any]) -> tuple[str, dict[str, Any] | None]:
        # Flatten FAnd
        work: list[Any] = []
        queue = list(active)
        while queue:
            cur = queue.pop()
            if isinstance(cur, FAnd):
                queue.extend(reversed(cur.items))
            elif isinstance(cur, FConst):
                if not cur.value:
                    last_reason[0] = "Direct logical contradiction (False)."
                    return "UNSAT", None
            else:
                work.append(cur)

        bool_pos: set[str] = set()
        bool_neg: set[str] = set()
        opaque_pos: set[str] = set()
        opaque_neg: set[str] = set()
        lin_rels: list[FLinRel] = []
        parities: list[FParity] = []
        divides: list[FDivides] = []
        primes: list[FPrime] = []
        coprimes: list[FCoprime] = []
        disjunctions: list[FOr] = []

        for item in work:
            if isinstance(item, FVar):
                bool_pos.add(item.name)
            elif isinstance(item, FNot) and isinstance(item.inner, FVar):
                bool_neg.add(item.inner.name)
            elif isinstance(item, FOpaque):
                if item.negated:
                    opaque_neg.add(item.canonical)
                else:
                    opaque_pos.add(item.canonical)
            elif isinstance(item, FLinRel):
                lin_rels.append(item)
            elif isinstance(item, FParity):
                parities.append(item)
            elif isinstance(item, FDivides):
                divides.append(item)
            elif isinstance(item, FPrime):
                primes.append(item)
            elif isinstance(item, FCoprime):
                coprimes.append(item)
            elif isinstance(item, FOr):
                disjunctions.append(item)

        # Propositional contradiction check
        if bool_pos & bool_neg:
            v = sorted(bool_pos & bool_neg)[0]
            last_reason[0] = f"Propositional contradiction: '{v}' and '¬{v}'."
            return "UNSAT", None
        if opaque_pos & opaque_neg:
            c = sorted(opaque_pos & opaque_neg)[0]
            last_reason[0] = f"Predicate contradiction: '{c}' and its negation."
            return "UNSAT", None

        # Unit-simplify disjunctions against known boolean/opaque literals
        remaining_ors: list[FOr] = []
        for disj in disjunctions:
            satisfied = False
            kept: list[Any] = []
            for d in disj.items:
                if isinstance(d, FConst):
                    if d.value:
                        satisfied = True
                        break
                    continue
                if isinstance(d, FVar):
                    if d.name in bool_pos:
                        satisfied = True
                        break
                    if d.name in bool_neg:
                        continue
                elif isinstance(d, FNot) and isinstance(d.inner, FVar):
                    if d.inner.name in bool_neg:
                        satisfied = True
                        break
                    if d.inner.name in bool_pos:
                        continue
                elif isinstance(d, FOpaque):
                    if (not d.negated and d.canonical in opaque_pos) or (d.negated and d.canonical in opaque_neg):
                        satisfied = True
                        break
                    if (not d.negated and d.canonical in opaque_neg) or (d.negated and d.canonical in opaque_pos):
                        continue
                kept.append(d)
            if satisfied:
                continue
            if not kept:
                last_reason[0] = "All disjuncts falsified under current assignment."
                return "UNSAT", None
            if len(kept) == 1:
                # Propagate unit immediately
                return _solve_branch(
                    [FVar(v) for v in sorted(bool_pos)]
                    + [FNot(FVar(v)) for v in sorted(bool_neg)]
                    + [FOpaque(c, c, False) for c in sorted(opaque_pos)]
                    + [FOpaque(c, c, True) for c in sorted(opaque_neg)]
                    + lin_rels
                    + parities
                    + divides
                    + primes
                    + coprimes
                    + remaining_ors
                    + [kept[0]]
                    + disjunctions[disjunctions.index(disj) + 1 :]
                )
            remaining_ors.append(FOr(tuple(kept)))

        # Branch on first disjunction
        if remaining_ors:
            if splits[0] >= MAX_DPLL_SPLITS:
                saw_inconclusive[0] = True
                last_reason[0] = f"DPLL branching limit ({MAX_DPLL_SPLITS}) reached."
                return "INCONCLUSIVE", None
            splits[0] += 1
            chosen = remaining_ors[0]
            base_state: list[Any] = (
                [FVar(v) for v in sorted(bool_pos)]
                + [FNot(FVar(v)) for v in sorted(bool_neg)]
                + [FOpaque(c, c, False) for c in sorted(opaque_pos)]
                + [FOpaque(c, c, True) for c in sorted(opaque_neg)]
                + lin_rels
                + parities
                + divides
                + primes
                + coprimes
                + remaining_ors[1:]
            )
            for alt in chosen.items:
                st, wit = _solve_branch(base_state + [alt])
                if st == "SAT":
                    return "SAT", wit
                if st == "INCONCLUSIVE":
                    saw_inconclusive[0] = True
            return ("INCONCLUSIVE", None) if saw_inconclusive[0] else ("UNSAT", None)

        # Leaf: check theory conjunction!
        t_stat, num_wit, t_meta = _solve_linear_conjunction(
            lin_rels, parities, divides, primes, coprimes, domains
        )
        if t_meta.get("real_relaxation_satisfiable") is not None:
            last_real_sat[0] = t_meta["real_relaxation_satisfiable"]
        if t_stat == "UNSAT":
            last_reason[0] = t_meta.get("reason") or "Theory constraints are unsatisfiable."
            return "UNSAT", None
        if t_stat == "INCONCLUSIVE":
            saw_inconclusive[0] = True
            last_reason[0] = t_meta.get("reason") or "Theory solver returned inconclusive."
            return "INCONCLUSIVE", None

        # If unsupported nonlinear opaque predicates remain, fail closed as INCONCLUSIVE (cannot prove SAT witness!)
        if opaque_pos or opaque_neg:
            saw_inconclusive[0] = True
            last_reason[0] = "Nonlinear/uninterpreted predicates prevent full witness certification."
            return "INCONCLUSIVE", None

        bool_wit = {v: True for v in sorted(bool_pos)}
        for v in sorted(bool_neg):
            bool_wit[v] = False
        return "SAT", {"numeric": num_wit or {}, "boolean": bool_wit}

    st, raw_wit = _solve_branch(nnf_list)
    meta = {
        "dpll_splits": splits[0],
        "real_relaxation_satisfiable": last_real_sat[0],
        "reason": last_reason[0],
    }
    if st == "SAT":
        return "SATISFIABLE", raw_wit, meta
    if st == "UNSAT":
        return "VACUOUS", None, meta
    return "INCONCLUSIVE", None, meta


def _format_witness_json(raw_wit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Convert Fraction + bool witness to strict finite JSON values plus exact string representations."""
    witness: dict[str, Any] = {}
    exact_str: dict[str, str] = {}
    for k, frac in sorted(raw_wit.get("numeric", {}).items()):
        if frac.denominator == 1:
            witness[k] = int(frac.numerator)
            exact_str[k] = str(frac.numerator)
        else:
            witness[k] = round(float(frac), 12)
            exact_str[k] = f"{frac.numerator}/{frac.denominator}"
    for k, bval in sorted(raw_wit.get("boolean", {}).items()):
        witness[k] = bool(bval)
        exact_str[k] = "True" if bval else "False"
    return witness, exact_str


def _extract_mus(
    hyp_strings: list[str],
    parsed_formulas: list[Any],
    domains: dict[str, str],
) -> list[str]:
    """Deletion-based Minimal Unsatisfiable Subset (MUS) extractor."""
    core_indices = list(range(len(parsed_formulas)))
    steps = 0
    for idx in list(core_indices):
        if len(core_indices) <= 1 or steps >= MAX_MUS_STEPS:
            break
        trial = [i for i in core_indices if i != idx]
        steps += 1
        st, _, _ = _dpll_solve_formulas([parsed_formulas[i] for i in trial], domains)
        if st == "VACUOUS":
            core_indices = trial
    return [hyp_strings[i] for i in core_indices]


def _check_vacuous_premises_core(
    hyp_strings: list[str],
    explicit_domains: dict[str, str],
    default_domain: str = "Real",
) -> dict[str, Any]:
    """Core Mode 3 routine shared by Mode 1, Mode 2, and Mode 3 dispatcher."""
    if not hyp_strings:
        return {
            "status": "SATISFIABLE",
            "vacuous": False,
            "satisfiable": True,
            "hypotheses_count": 0,
            "resolved_domains": dict(explicit_domains),
            "witness": {},
            "witness_exact": {},
            "witness_verified": True,
            "contradiction_core": [],
            "real_relaxation_satisfiable": True,
            "explanation": "Empty hypothesis set is trivially satisfiable.",
        }

    parsed: list[Any] = [_parse_formula(h) for h in hyp_strings]

    # Collect numeric variables and resolve domains
    def _collect_num_vars(node: Any, out: set[str]) -> None:
        if isinstance(node, FLinRel):
            for v, _ in node.coeffs:
                out.add(v)
        elif isinstance(node, (FParity, FDivides, FPrime)):
            out.add(node.var)
        elif isinstance(node, FCoprime):
            out.update(node.vars)
        elif isinstance(node, FNot):
            _collect_num_vars(node.inner, out)
        elif isinstance(node, (FAnd, FOr)):
            for it in node.items:
                _collect_num_vars(it, out)
        elif isinstance(node, (FImplies, FIff)):
            _collect_num_vars(node.lhs, out)
            _collect_num_vars(node.rhs, out)

    num_vars: set[str] = set()
    for pf in parsed:
        _collect_num_vars(pf, num_vars)

    resolved_domains: dict[str, str] = {}
    for v in sorted(num_vars):
        if v in explicit_domains:
            resolved_domains[v] = explicit_domains[v]
        else:
            resolved_domains[v] = default_domain
    for k, dv in explicit_domains.items():
        resolved_domains.setdefault(k, dv)

    status, raw_wit, meta = _dpll_solve_formulas(parsed, resolved_domains)

    if status == "SATISFIABLE" and raw_wit is not None:
        num_wit = raw_wit.get("numeric", {})
        bool_wit = raw_wit.get("boolean", {})
        verified = all(_eval_atom_on_witness(pf, num_wit, bool_wit) is True for pf in parsed)
        # Also verify domain compliance (Nat >= 0, PNat >= 1, Int integrality)
        for v, fv in num_wit.items():
            dom = resolved_domains.get(v, "Real")
            if _is_integer_domain(dom) and fv.denominator != 1:
                verified = False
            if dom in ("Nat", "NNReal") and fv < 0:
                verified = False
            if dom == "PNat" and fv < 1:
                verified = False
            if dom == "PosReal" and fv <= 0:
                verified = False
        wit_json, wit_exact = _format_witness_json(raw_wit)
        return {
            "status": "SATISFIABLE",
            "vacuous": False,
            "satisfiable": True,
            "hypotheses_count": len(hyp_strings),
            "hypotheses_parsed": list(hyp_strings),
            "resolved_domains": resolved_domains,
            "witness": wit_json,
            "witness_exact": wit_exact,
            "witness_verified": verified,
            "contradiction_core": [],
            "real_relaxation_satisfiable": True,
            "dpll_splits": meta["dpll_splits"],
            "explanation": "Preconditions are jointly satisfiable; concrete witness independently verified.",
        }

    if status == "VACUOUS":
        core = _extract_mus(hyp_strings, parsed, resolved_domains)
        return {
            "status": "VACUOUS",
            "vacuous": True,
            "satisfiable": False,
            "hypotheses_count": len(hyp_strings),
            "hypotheses_parsed": list(hyp_strings),
            "resolved_domains": resolved_domains,
            "witness": None,
            "witness_exact": None,
            "witness_verified": False,
            "contradiction_core": core,
            "real_relaxation_satisfiable": meta["real_relaxation_satisfiable"],
            "dpll_splits": meta["dpll_splits"],
            "explanation": (
                f"VACUOUS PREMISES: hypotheses are jointly unsatisfiable (making ANY conclusion "
                f"trivially provable). {meta['reason']}"
            ).strip(),
        }

    return {
        "status": "INCONCLUSIVE",
        "vacuous": False,
        "satisfiable": None,
        "hypotheses_count": len(hyp_strings),
        "hypotheses_parsed": list(hyp_strings),
        "resolved_domains": resolved_domains,
        "witness": None,
        "witness_exact": None,
        "witness_verified": False,
        "contradiction_core": [],
        "real_relaxation_satisfiable": meta["real_relaxation_satisfiable"],
        "dpll_splits": meta["dpll_splits"],
        "explanation": f"Inconclusive (fail-closed): {meta['reason']}",
    }


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split `text` by `sep` ONLY at nesting depth 0 across (), [], {}."""
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(text)
    sl = len(sep)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[start:i])
            i += sl
            start = i
            continue
        i += 1
    parts.append(text[start:])
    return parts


def _split_top_level_regex(text: str, pattern: str) -> list[str]:
    """Split `text` by regex pattern ONLY at depth 0 across (), [], {}."""
    pat = re.compile(pattern)
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            m = pat.match(text, i)
            if m:
                parts.append(text[start:i])
                i = m.end()
                start = i
                continue
        i += 1
    parts.append(text[start:])
    return parts


def _find_top_level_token(text: str, target: str, start: int = 0) -> int:
    depth = 0
    i = start
    n = len(text)
    tl = len(target)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(target, i):
            # Avoid matching `:=` when looking for `:`
            if target == ":" and i + 1 < n and text[i + 1] == "=":
                i += 2
                continue
            return i
        i += 1
    return -1


# ---------------------------------------------------------------------------
# Lean 4 Theorem Signature & Claim IR Parser (Shared by Modes 1, 2, 3)
# ---------------------------------------------------------------------------

_LEAN_DECL_RE = re.compile(
    r"(?:^|\n)\s*(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
    r"(theorem|lemma|example|axiom|proposition)\s+([A-Za-z_][A-Za-z0-9_'.]*)?",
    re.MULTILINE,
)


@dataclass
class ParsedLeanTheorem:
    kind: str
    name: str
    line: int
    signature_raw: str
    proof_body: str
    var_binders: list[dict[str, Any]]          # [{"name": "x", "domain": "Nat", "quantifier": "forall", "order": 0}]
    hyp_binders: list[dict[str, Any]]          # [{"name": "hx", "expr": "x > 0"}]
    implication_hyps: list[str]                # antecedents from `P -> Q -> R`
    conclusion_raw: str
    quantifier_prefix: list[dict[str, Any]]    # ordered quantifier blocks
    negated_existential: bool = False


def _extract_lean_declarations(cleaned_source: str) -> list[dict[str, Any]]:
    """Extract top-level Lean 4 theorem/lemma/example/axiom declarations with line numbers."""
    decls: list[dict[str, Any]] = []
    matches = list(_LEAN_DECL_RE.finditer(cleaned_source))
    # Also collect top-level `variable (...)` binders that precede declarations
    var_blocks: list[tuple[int, str]] = []
    for vm in re.finditer(r"(?:^|\n)\s*variable\s+([^\n]+)", cleaned_source):
        var_blocks.append((vm.start(), vm.group(1).strip()))

    for idx, m in enumerate(matches):
        start_pos = m.start()
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_source)
        chunk = cleaned_source[start_pos:end_pos]
        line_no = cleaned_source.count("\n", 0, m.start(1)) + 1
        kind = m.group(1)
        name = m.group(2) or f"<anonymous_{idx}>"
        after_name = chunk[m.end() - start_pos :]

        # Separate signature from proof body at top-level `:=` or `where`
        assign_pos = _find_top_level_token(after_name, ":=")
        if assign_pos != -1:
            sig_part = after_name[:assign_pos].strip()
            proof_part = after_name[assign_pos + 2 :].strip()
        else:
            sig_part = after_name.strip()
            proof_part = ""

        # Prepend any preceding `variable (...)` binders
        prefix_vars = " ".join(vb for vpos, vb in var_blocks if vpos < start_pos)
        decls.append({
            "kind": kind,
            "name": name,
            "line": line_no,
            "prefix_vars": prefix_vars,
            "sig_part": sig_part,
            "proof_part": proof_part,
            "raw_chunk": chunk,
        })
    return decls


def _parse_binder_groups(binder_str: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Lean binder groups `(x y : ℕ) {n : ℤ} [Field K] (h : x > 0)` into var_binders & hyp_binders."""
    var_binders: list[dict[str, Any]] = []
    hyp_binders: list[dict[str, Any]] = []
    s = binder_str.strip()
    i = 0
    n = len(s)
    order = 0
    while i < n:
        ch = s[i]
        if ch in "({[":
            close = {"(": ")", "{": "}", "[": "]"}[ch]
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if s[j] == ch:
                    depth += 1
                elif s[j] == close:
                    depth -= 1
                j += 1
            inner = s[i + 1 : j - 1].strip()
            i = j
            if not inner:
                continue
            # Typeclass binder `[...]`
            if ch == "[":
                if ":" in inner:
                    lhs, rhs = inner.split(":", 1)
                    hyp_binders.append({"name": lhs.strip(), "expr": rhs.strip(), "typeclass": True})
                else:
                    hyp_binders.append({"name": f"_inst_{len(hyp_binders)}", "expr": inner, "typeclass": True})
                continue
            colon_pos = _find_top_level_token(inner, ":")
            if colon_pos == -1:
                continue
            names_part = inner[:colon_pos].strip()
            type_part = inner[colon_pos + 1 :].strip()
            names = [nm for nm in names_part.split() if re.match(r"^[A-Za-z_][A-Za-z0-9_']*$", nm)]
            dom = _normalize_domain_name(type_part)
            if dom != "Unknown" and dom != "Prop":
                for nm in names:
                    var_binders.append({
                        "name": nm,
                        "domain": dom,
                        "raw_type": type_part,
                        "quantifier": "forall",
                        "order": order,
                    })
                    order += 1
            elif dom == "Prop":
                for nm in names:
                    var_binders.append({
                        "name": nm,
                        "domain": "Prop",
                        "raw_type": type_part,
                        "quantifier": "forall",
                        "order": order,
                    })
                    order += 1
            else:
                # Hypothesis binder (or subtype like `{x : ℕ // x > 0}`)
                m_sub = re.match(r"^\{\s*([A-Za-z_][A-Za-z0-9_']*)\s*:\s*([^/]+)//(.+)\}$", type_part)
                if m_sub:
                    sub_dom = _normalize_domain_name(m_sub.group(2))
                    sub_pred = m_sub.group(3).strip()
                    for nm in names:
                        var_binders.append({
                            "name": nm,
                            "domain": sub_dom if sub_dom != "Unknown" else "Nat",
                            "raw_type": type_part,
                            "quantifier": "forall",
                            "order": order,
                        })
                        order += 1
                        hyp_binders.append({
                            "name": f"h_{nm}_sub",
                            "expr": re.sub(rf"\b{re.escape(m_sub.group(1))}\b", nm, sub_pred),
                        })
                else:
                    for nm in (names or [f"_h{len(hyp_binders)}"]):
                        hyp_binders.append({"name": nm, "expr": type_part})
        else:
            i += 1
    return var_binders, hyp_binders


def _unwrap_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        ok = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    ok = False
                    break
        if ok and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _strip_leading_quantifiers(
    prop_text: str,
    start_order: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], str, bool]:
    """Peel leading `∀`, `∃`, `∃!`, `¬ ∃` quantifier prefixes from a Lean proposition.

    Returns `(var_specs, quant_blocks, extra_hyps, body, negated_existential)`.
    """
    s = _unwrap_outer_parens(prop_text)
    var_specs: list[dict[str, Any]] = []
    quant_blocks: list[dict[str, Any]] = []
    extra_hyps: list[str] = []
    order = start_order
    negated_existential = False

    # Check leading `¬ ∃ ...` / `Not (∃ ...)`
    m_neg_ex = re.match(r"^(?:¬|Not\b)\s*(.+)$", s, re.DOTALL)
    if m_neg_ex:
        inner = _unwrap_outer_parens(m_neg_ex.group(1).strip())
        if re.match(r"^(?:∃!?|exists\b)", inner):
            negated_existential = True
            s = inner

    q_re = re.compile(r"^(∀|forall\b|∃!|∃|exists\b)\s*", re.DOTALL)
    for _ in range(16):
        s = _unwrap_outer_parens(s)
        m = q_re.match(s)
        if not m:
            break
        q_tok = m.group(1)
        q_kind = (
            "exists_unique"
            if q_tok == "∃!"
            else ("exists" if q_tok in ("∃", "exists") else "forall")
        )
        rest = s[m.end() :]
        comma_pos = _find_top_level_token(rest, ",")
        if comma_pos == -1:
            break
        header = rest[:comma_pos].strip()
        s = rest[comma_pos + 1 :].strip()

        # Parse header: either parenthesized binders `(x y : ℕ) (h : ...)`, or `x y : ℕ`, or `x > 2`, or `x ∈ S`
        block_vars: list[str] = []
        block_dom = "Unknown"
        if header.startswith("(") or header.startswith("{"):
            vbs, hbs = _parse_binder_groups(header)
            for vb in vbs:
                vb["quantifier"] = q_kind
                vb["order"] = order
                order += 1
                var_specs.append(vb)
                block_vars.append(vb["name"])
                block_dom = vb["domain"]
            for hb in hbs:
                extra_hyps.append(hb["expr"])
        else:
            # Handle bounded quantifier like `x > 2`, `x ≥ 0`, `x ≠ 0`
            m_bnd = re.match(
                r"^([A-Za-z_][A-Za-z0-9_']*(?:\s+[A-Za-z_][A-Za-z0-9_']*)*)\s*(>|≥|>=|<|≤|<=|≠|!=)\s*(.+)$",
                header,
            )
            colon_pos = _find_top_level_token(header, ":")
            if colon_pos != -1:
                names_part = header[:colon_pos].strip()
                type_part = header[colon_pos + 1 :].strip()
                dom = _normalize_domain_name(type_part)
                names = [nm for nm in names_part.split() if re.match(r"^[A-Za-z_][A-Za-z0-9_']*$", nm)]
                if dom != "Unknown":
                    block_dom = dom
                    for nm in names:
                        var_specs.append({
                            "name": nm,
                            "domain": dom,
                            "raw_type": type_part,
                            "quantifier": q_kind,
                            "order": order,
                        })
                        order += 1
                        block_vars.append(nm)
                else:
                    extra_hyps.append(type_part)
            elif m_bnd:
                names = m_bnd.group(1).split()
                op = m_bnd.group(2)
                rhs = m_bnd.group(3).strip()
                for nm in names:
                    var_specs.append({
                        "name": nm,
                        "domain": "Unknown",
                        "raw_type": "",
                        "quantifier": q_kind,
                        "order": order,
                    })
                    order += 1
                    block_vars.append(nm)
                    extra_hyps.append(f"{nm} {op} {rhs}")
            else:
                names = [nm for nm in header.split() if re.match(r"^[A-Za-z_][A-Za-z0-9_']*$", nm)]
                for nm in names:
                    var_specs.append({
                        "name": nm,
                        "domain": "Unknown",
                        "raw_type": "",
                        "quantifier": q_kind,
                        "order": order,
                    })
                    order += 1
                    block_vars.append(nm)

        if block_vars:
            quant_blocks.append({
                "quantifier": q_kind,
                "vars": block_vars,
                "domain": block_dom,
            })

    return var_specs, quant_blocks, extra_hyps, s, negated_existential


def _parse_lean_theorem_signature(lean_code: str) -> ParsedLeanTheorem:
    cleaned, _ = _strip_lean_comments_and_strings(lean_code)
    decls = _extract_lean_declarations(cleaned)
    if not decls:
        # Allow bare Lean proposition without `theorem` keyword
        body_raw = cleaned.strip()
        q_vars, q_blocks, q_hyps, body, neg_ex = _strip_leading_quantifiers(body_raw, 0)
        imp_parts = [p.strip() for p in _split_top_level_regex(body, r"(?:→|->)")]
        imp_hyps = q_hyps + [p for p in imp_parts[:-1] if p]
        conc = imp_parts[-1] if imp_parts else body
        return ParsedLeanTheorem(
            kind="proposition",
            name="<anonymous>",
            line=1,
            signature_raw=body_raw,
            proof_body="",
            var_binders=q_vars,
            hyp_binders=[],
            implication_hyps=imp_hyps,
            conclusion_raw=conc,
            quantifier_prefix=q_blocks,
            negated_existential=neg_ex,
        )

    d = decls[0]
    sig_part = d["sig_part"]
    # Split `binders : return_prop` at top-level `:`
    colon_pos = _find_top_level_token(sig_part, ":")
    if colon_pos != -1:
        binders_str = (d["prefix_vars"] + " " + sig_part[:colon_pos]).strip()
        prop_str = sig_part[colon_pos + 1 :].strip()
    else:
        binders_str = d["prefix_vars"].strip()
        prop_str = sig_part.strip()

    var_binders, hyp_binders = _parse_binder_groups(binders_str)
    q_prefix: list[dict[str, Any]] = []
    if var_binders:
        # Group consecutive same-domain forall binders
        for vb in var_binders:
            if q_prefix and q_prefix[-1]["quantifier"] == vb["quantifier"] and q_prefix[-1]["domain"] == vb["domain"]:
                q_prefix[-1]["vars"].append(vb["name"])
            else:
                q_prefix.append({
                    "quantifier": vb["quantifier"],
                    "vars": [vb["name"]],
                    "domain": vb["domain"],
                })

    q_vars, q_blocks, q_hyps, body, neg_ex = _strip_leading_quantifiers(prop_str, len(var_binders))
    # Inherit domain from earlier binders if bounded quantifier didn't specify domain
    existing_doms = {v["name"]: v["domain"] for v in var_binders}
    for qv in q_vars:
        if qv["domain"] == "Unknown" and qv["name"] in existing_doms:
            qv["domain"] = existing_doms[qv["name"]]
        if qv["name"] not in existing_doms:
            var_binders.append(qv)
            existing_doms[qv["name"]] = qv["domain"]
    q_prefix.extend(q_blocks)

    # Split top-level implications `P → Q → R` (and if negated_existential, conjunctions inside `¬∃`!)
    imp_hyps = list(q_hyps)
    if neg_ex:
        # Inside `¬ ∃ x, h1 ∧ h2 ∧ eq`, every conjunct is a premise of the contradiction!
        conj_parts = [p.strip() for p in _split_top_level_regex(_unwrap_outer_parens(body), r"(?:∧|/\\)")]
        if len(conj_parts) > 1:
            imp_hyps.extend(conj_parts[:-1])
            conc = f"¬ ({conj_parts[-1]})"
        else:
            conc = f"¬ ({body})"
    else:
        imp_parts = [p.strip() for p in _split_top_level_regex(body, r"(?:→|->)")]
        for part in imp_parts[:-1]:
            part = _unwrap_outer_parens(part)
            # Split top-level conjunctions in antecedent `(h1 ∧ h2) → conc`
            for cj in _split_top_level_regex(part, r"(?:∧|/\\)"):
                cj = _unwrap_outer_parens(cj)
                if cj:
                    imp_hyps.append(cj)
        conc = _unwrap_outer_parens(imp_parts[-1]) if imp_parts else body

    return ParsedLeanTheorem(
        kind=d["kind"],
        name=d["name"],
        line=d["line"],
        signature_raw=sig_part,
        proof_body=d["proof_part"],
        var_binders=var_binders,
        hyp_binders=hyp_binders,
        implication_hyps=imp_hyps,
        conclusion_raw=conc,
        quantifier_prefix=q_prefix,
        negated_existential=neg_ex,
    )


# ---------------------------------------------------------------------------
# Mode 1 Engine: Lean-to-Prose Spec-Alignment Auditor
# ---------------------------------------------------------------------------


@dataclass
class BoundFact:
    var: str
    op: str          # ">", ">=", "<", "<=", "!=", "="
    value: Fraction
    raw: str
    role: str = "hypothesis"   # "hypothesis" | "conclusion"


@dataclass
class EquationFact:
    lhs_canon: str
    rhs_canon: str
    op: str                  # "=", "!=", "<", "<=", ">", ">="
    exponents: dict[str, list[str]]   # base_str -> sorted exponent_strs
    constants: list[str]              # sorted numeric constants appearing
    canonical_signature: str
    role: str                # "hypothesis" | "conclusion"
    raw: str


def _extract_expr_exponents_and_constants(expr: Any, exps: dict[str, list[str]], consts: list[str]) -> None:
    if isinstance(expr, EVal):
        s = str(expr.val.numerator) if expr.val.denominator == 1 else f"{expr.val.numerator}/{expr.val.denominator}"
        consts.append(s)
        return
    if isinstance(expr, EUnOp):
        if expr.op == "-" and isinstance(expr.arg, EVal):
            v = -expr.arg.val
            consts.append(str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}")
            return
        _extract_expr_exponents_and_constants(expr.arg, exps, consts)
        return
    if isinstance(expr, EBinOp):
        if expr.op == "^":
            base_s = _canonical_expr_str(expr.left)
            exp_s = _canonical_expr_str(expr.right)
            exps.setdefault(base_s, []).append(exp_s)
        _extract_expr_exponents_and_constants(expr.left, exps, consts)
        _extract_expr_exponents_and_constants(expr.right, exps, consts)
        return
    if isinstance(expr, ECall):
        for a in expr.args:
            _extract_expr_exponents_and_constants(a, exps, consts)


def _extract_equation_fact(text: str, role: str) -> EquationFact | None:
    """Parse an algebraic relation (non-trivial equation or compound inequality) into an EquationFact."""
    s = _preprocess_formula_text(text)
    toks = _tokenize_formula(s)
    if not toks:
        return None
    # Skip simple gcd/coprime/prime predicates (handled as semantic predicates)
    low = s.lower()
    if any(k in low for k in ("coprime", "gcd(", "gcd ", "prime", "even ", "odd ")):
        return None

    # Find top-level relational op
    depth = 0
    rel_idx = -1
    rel_op = ""
    for idx, tk in enumerate(toks):
        if tk.kind == "PUNCT" and tk.val == "(":
            depth += 1
        elif tk.kind == "PUNCT" and tk.val == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and tk.kind == "OP" and tk.val in _FORMULA_REL_OPS:
            rel_idx = idx
            rel_op = tk.val
            break
    if rel_idx <= 0 or rel_idx >= len(toks) - 1:
        return None

    lhs_toks = toks[:rel_idx]
    rhs_toks = toks[rel_idx + 1 :]
    # Must not contain top-level boolean connectives inside sides
    if any(t.kind == "OP" and t.val in ("/\\", "\\/", "->", "<->", "&&", "||") for t in lhs_toks + rhs_toks):
        return None

    lhs = _FormulaParser(lhs_toks, s)._parse_arith_add()
    rhs = _FormulaParser(rhs_toks, s)._parse_arith_add()

    # Skip simple single-var constant bounds like `x > 2` (captured as BoundFact!)
    if (isinstance(lhs, EVar) and isinstance(rhs, EVal)) or (isinstance(rhs, EVar) and isinstance(lhs, EVal)):
        return None
    if isinstance(lhs, EVar) and isinstance(rhs, EUnOp) and rhs.op == "-" and isinstance(rhs.arg, EVal):
        return None

    exps: dict[str, list[str]] = {}
    consts: list[str] = []
    _extract_expr_exponents_and_constants(lhs, exps, consts)
    _extract_expr_exponents_and_constants(rhs, exps, consts)
    for k in exps:
        exps[k].sort()
    consts.sort()

    l_s = _canonical_expr_str(lhs)
    r_s = _canonical_expr_str(rhs)
    norm_op = rel_op
    if norm_op in ("=", "!="):
        if r_s < l_s:
            l_s, r_s = r_s, l_s
    elif norm_op in (">", ">="):
        l_s, r_s = r_s, l_s
        norm_op = "<" if norm_op == ">" else "<="

    return EquationFact(
        lhs_canon=l_s,
        rhs_canon=r_s,
        op=norm_op,
        exponents=exps,
        constants=consts,
        canonical_signature=f"{l_s} {norm_op} {r_s}",
        role=role,
        raw=text.strip(),
    )


def _extract_bound_facts(text: str) -> list[BoundFact]:
    """Extract simple single-variable bounds `x > 2`, `0 < x`, `x != 0`, `a >= 3` from a formula string."""
    s = _preprocess_formula_text(text)
    toks = _tokenize_formula(s)
    out: list[BoundFact] = []
    # Scan for patterns: IDENT OP [-]NUM, or [-]NUM OP IDENT (supports chained `0 < x < 1`!)
    i = 0
    n = len(toks)

    def _read_num(idx: int) -> tuple[Fraction | None, int]:
        if idx < n and toks[idx].kind == "NUM":
            return Fraction(toks[idx].val), idx + 1
        if idx + 1 < n and toks[idx].kind == "OP" and toks[idx].val == "-" and toks[idx + 1].kind == "NUM":
            return -Fraction(toks[idx + 1].val), idx + 2
        return None, idx

    while i < n:
        # Skip function call expressions like `gcd(x, y) = 1`
        if toks[i].kind == "IDENT" and toks[i].val.lower() in ("gcd", "nat.gcd", "int.gcd"):
            i += 1
            while i < n and not (toks[i].kind == "OP" and toks[i].val in ("/\\", "\\/", "->", "<->")):
                i += 1
            continue

        # Case 1: IDENT OP NUM (not preceded/followed by arithmetic ops `+ - * / ^`)
        if toks[i].kind == "IDENT" and i + 1 < n and toks[i + 1].kind == "OP" and toks[i + 1].val in _FORMULA_REL_OPS:
            prev_arith = i > 0 and toks[i - 1].kind == "OP" and toks[i - 1].val in ("+", "-", "*", "/", "^", "**")
            val, end_i = _read_num(i + 2)
            next_arith = end_i < n and toks[end_i].kind == "OP" and toks[end_i].val in ("+", "-", "*", "/", "^", "**")
            if not prev_arith and val is not None and not next_arith:
                out.append(BoundFact(var=toks[i].val, op=toks[i + 1].val, value=val, raw=text.strip()))
                i = end_i
                continue

        # Case 2: NUM OP IDENT
        val, mid = _read_num(i)
        if val is not None and mid + 1 < n and toks[mid].kind == "OP" and toks[mid].val in _FORMULA_REL_OPS and toks[mid + 1].kind == "IDENT":
            prev_arith = i > 0 and toks[i - 1].kind == "OP" and toks[i - 1].val in ("+", "-", "*", "/", "^", "**")
            next_arith = mid + 2 < n and toks[mid + 2].kind == "OP" and toks[mid + 2].val in ("+", "-", "*", "/", "^", "**")
            if not prev_arith and not next_arith:
                flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "=", "!=": "!="}[toks[mid].val]
                out.append(BoundFact(var=toks[mid + 1].val, op=flip, value=val, raw=text.strip()))
                i = mid + 1  # Keep IDENT at `mid+1` for chained `0 < x < 1`!
                continue
        i += 1
    return out


def _detect_coprime_signal(text: str) -> str | None:
    """Detect whether a predicate asserts `coprime` or `not_coprime` (common factor > 1)."""
    low = text.lower()
    # Explicit negated coprime / common factor > 1
    if re.search(
        r"(?:not\s+(?:pairwise\s+|mutually\s+|setwise\s+)?coprime"
        r"|¬\s*\(?\s*(?:nat\.|int\.)?coprime"
        r"|¬\s*\(?\s*iscoprime"
        r"|common\s+prime\s+factor"
        r"|common\s+factor\s*(?:>|greater\s+than)\s*1"
        r"|share\s+a\s+common\s+(?:prime\s+)?factor"
        r"|have\s+a\s+common\s+(?:prime\s+)?factor"
        r"|(?:nat\.|int\.)?gcd[^=<>!]*\s*(?:>|>=|≥|!=|≠)\s*(?:1|2)"
        r"|1\s*(?:<|!=|≠)\s*(?:nat\.|int\.)?gcd"
        r"|∃\s*[a-z_][a-z0-9_']*\s*,?\s*(?:nat\.)?prime\s+[a-z_].*∣)",
        low,
    ):
        # Distinguish `no common prime factor` / `share no common factor` -> coprime!
        if re.search(r"\b(?:no|not\s+have\s+a|without\s+a)\s+common\s+(?:prime\s+)?factor", low):
            return "coprime"
        return "not_coprime"

    if re.search(
        r"(?:\b(?:nat\.|int\.)?coprime\b|\biscoprime\b|\brelatively\s+prime\b"
        r"|(?:nat\.|int\.)?gcd[^=<>!]*\s*=\s*1\b"
        r"|\b1\s*=\s*(?:nat\.|int\.)?gcd\b"
        r"|\bno\s+common\s+(?:prime\s+)?factor\b)",
        low,
    ):
        return "coprime"
    return None


def _detect_unary_predicates(text: str) -> list[tuple[str, str]]:
    """Detect `(predicate, var)` pairs like `("Prime", "p")`, `("Even", "n")`, `("Odd", "n")`."""
    preds: list[tuple[str, str]] = []
    for m in re.finditer(r"\b(?:Nat\.|Int\.)?(Prime|Even|Odd)\s*\(?\s*([A-Za-z_][A-Za-z0-9_']*)\s*\)?", text):
        preds.append((m.group(1), m.group(2)))
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_']*)\s+is\s+(?:a\s+|an\s+)?(prime|even|odd)\b", text, re.IGNORECASE):
        preds.append((m.group(2).capitalize(), m.group(1)))
    return preds


def _build_lean_claim_ir(lean_code: str) -> dict[str, Any]:
    parsed = _parse_lean_theorem_signature(lean_code)
    variables: dict[str, dict[str, Any]] = {}
    for vb in parsed.var_binders:
        variables[vb["name"]] = {
            "name": vb["name"],
            "domain": vb["domain"],
            "quantifier": vb["quantifier"],
            "order": vb["order"],
            "bounds": [],
            "predicates": [],
        }

    all_hyp_exprs = [hb["expr"] for hb in parsed.hyp_binders if not hb.get("typeclass")] + list(parsed.implication_hyps)
    # Also split any compound conjunctions inside hyp_binders
    flat_hyps: list[str] = []
    for h in all_hyp_exprs:
        parts = [p.strip() for p in _split_top_level_regex(_unwrap_outer_parens(h), r"(?:∧|/\\)")]
        flat_hyps.extend(p for p in parts if p)

    bounds: list[BoundFact] = []
    equations: list[EquationFact] = []
    hyp_coprime: str | None = None
    conc_coprime: str | None = None
    unary_preds: list[tuple[str, str, str]] = []  # (pred, var, role)
    extra_hyps: list[str] = []

    for h in flat_hyps:
        csig = _detect_coprime_signal(h)
        if csig is not None:
            hyp_coprime = csig
            continue
        bds = _extract_bound_facts(h)
        if bds:
            bounds.extend(bds)
            for b in bds:
                if b.var in variables:
                    variables[b.var]["bounds"].append({"op": b.op, "value": str(b.value)})
            continue
        ups = _detect_unary_predicates(h)
        if ups:
            for pr, vr in ups:
                unary_preds.append((pr, vr, "hypothesis"))
                if vr in variables:
                    variables[vr]["predicates"].append(pr)
            continue
        eq = _extract_equation_fact(h, role="hypothesis")
        if eq is not None:
            equations.append(eq)
            continue
        extra_hyps.append(h)

    # Analyze conclusion (and handle `¬ (A = B)` -> equation with `!=`!)
    conc = parsed.conclusion_raw.strip()
    conc_negated = False
    m_neg_c = re.match(r"^(?:¬|Not\b)\s*(.+)$", conc, re.DOTALL)
    if m_neg_c:
        conc_negated = True
        conc_inner = _unwrap_outer_parens(m_neg_c.group(1).strip())
    else:
        conc_inner = _unwrap_outer_parens(conc)

    # Check if conclusion is a coprime/common-factor assertion
    conc_coprime = _detect_coprime_signal(conc)
    if conc_coprime is None:
        # Check conjunctions in conclusion (e.g. `∃ y, y ≥ 0 ∧ y ^ 2 = x`)
        conc_parts = [p.strip() for p in _split_top_level_regex(conc_inner, r"(?:∧|/\\)")]
        for cp in conc_parts:
            csig = _detect_coprime_signal(cp)
            if csig is not None:
                conc_coprime = ("not_coprime" if csig == "coprime" else "coprime") if conc_negated else csig
                continue
            bds = _extract_bound_facts(cp)
            if bds:
                for b in bds:
                    op_eff = _negate_rel_op(b.op) if (conc_negated and len(conc_parts) == 1) else b.op
                    bounds.append(BoundFact(b.var, op_eff, b.value, cp, role="conclusion"))
                    if b.var in variables:
                        variables[b.var]["bounds"].append({"op": op_eff, "value": str(b.value), "role": "conclusion"})
                continue
            ups = _detect_unary_predicates(cp)
            if ups:
                for pr, vr in ups:
                    unary_preds.append((pr, vr, "conclusion"))
                continue
            eq = _extract_equation_fact(cp, role="conclusion")
            if eq is not None:
                if conc_negated and len(conc_parts) == 1:
                    eff_op = _negate_rel_op(eq.op)
                    eq = EquationFact(
                        lhs_canon=eq.lhs_canon,
                        rhs_canon=eq.rhs_canon,
                        op=eff_op,
                        exponents=eq.exponents,
                        constants=eq.constants,
                        canonical_signature=f"{eq.lhs_canon} {eff_op} {eq.rhs_canon}",
                        role="conclusion",
                        raw=conc,
                    )
                equations.append(eq)

    return {
        "source_kind": "lean4",
        "theorem_name": parsed.name,
        "quantifier_prefix": parsed.quantifier_prefix,
        "negated_existential": parsed.negated_existential,
        "variables": variables,
        "bounds": bounds,
        "equations": equations,
        "hyp_coprime": hyp_coprime,
        "conc_coprime": conc_coprime,
        "unary_preds": unary_preds,
        "extra_hyps": extra_hyps,
        "raw_hyps": flat_hyps,
        "conclusion_raw": conc,
        "proof_body": parsed.proof_body,
    }


def _normalize_prose_latex(prose: str) -> str:
    s = prose.strip()
    s = s.replace("$", "")
    subs = (
        (r"\\forall\b", " for all "),
        (r"\\exists!\b", " there exists a unique "),
        (r"\\exists\b", " there exists "),
        (r"\\mathbb\{N\}\^\+", " positive integers "),
        (r"\\mathbb\{N\}_\{>0\}", " positive integers "),
        (r"\\mathbb\{N\}", " natural numbers "),
        (r"\\mathbb\{Z\}_\{>0\}", " positive integers "),
        (r"\\mathbb\{Z\}", " integers "),
        (r"\\mathbb\{R\}_\{>0\}", " positive real numbers "),
        (r"\\mathbb\{R\}", " real numbers "),
        (r"\\mathbb\{Q\}", " rational numbers "),
        (r"\\mathbb\{C\}", " complex numbers "),
        (r"\\leq\b|\\le\b", " <= "),
        (r"\\geq\b|\\ge\b", " >= "),
        (r"\\neq\b|\\ne\b", " != "),
        (r"\\gcd\b", "gcd"),
        (r"\\in\b", " in "),
        (r"\\land\b|\\wedge\b", " and "),
        (r"\\lor\b|\\vee\b", " or "),
        (r"\\neg\b|\\lnot\b", " not "),
        (r"\\implies\b|\\Rightarrow\b", " implies "),
        (r"\\iff\b|\\Leftrightarrow\b", " iff "),
        (r"\\cdot\b|\\times\b", " * "),
    )
    for pat, repl in subs:
        s = re.sub(pat, repl, s)
    s = re.sub(r"\^\s*\{([^{}]+)\}", r"^(\1)", s)
    for uc, rep in (("∀", " for all "), ("∃!", " there exists a unique "), ("∃", " there exists "), ("≤", "<="), ("≥", ">="), ("≠", "!="), ("−", "-"), ("²", "^2"), ("³", "^3")):
        s = s.replace(uc, rep)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_PROSE_STOP_IDENT: frozenset[str] = frozenset({
    "for", "all", "every", "any", "each", "there", "exist", "exists", "is", "are", "an",
    "the", "if", "then", "and", "or", "not", "no", "do", "does", "such", "that", "with", "where",
    "which", "satisfy", "satisfying", "satisfies", "have", "has", "share", "common", "prime",
    "factor", "factors", "positive", "nonnegative", "non-negative", "nonzero", "non-zero",
    "integer", "integers", "natural", "number", "numbers", "real", "reals", "rational",
    "rationals", "complex", "coprime", "relatively", "pairwise", "mutually", "unique",
    "even", "odd", "greater", "less", "than", "equal", "to", "at", "least", "most", "implies",
    "whenever", "suppose", "let", "given", "assuming", "gcd", "in", "of", "be", "we", "can",
})


def _parse_prose_var_list(raw_vars: str) -> list[str]:
    """Extract mathematical variable identifiers from phrases like `x, y, z` or `a, b, and c`."""
    cleaned = re.sub(r"\band\b", ",", raw_vars, flags=re.IGNORECASE)
    out: list[str] = []
    for tok in re.split(r"[,;\s]+", cleaned):
        tok = tok.strip("()[]{}.:")
        if not tok:
            continue
        if len(tok) > 1 and tok.lower() in _PROSE_STOP_IDENT:
            continue
        if re.match(r"^[A-Za-z][A-Za-z0-9_']*$", tok) and len(tok) <= 8:
            out.append(tok)
    return out


def _detect_prose_domain(phrase: str) -> tuple[str, list[tuple[str, Fraction]]]:
    """Map prose domain phrase to `(canonical_domain, implicit_bounds)`."""
    low = phrase.lower()
    if re.search(r"\bpositive\s+(?:integer|integers|whole\s+number|natural\s+number)s?\b", low):
        return "PNat", [(">", Fraction(0))]
    if re.search(r"\b(?:non-?negative\s+integer|natural\s+number)s?\b", low):
        return "Nat", []
    if re.search(r"\bnon-?zero\s+integers?\b", low):
        return "Int", [("!=", Fraction(0))]
    if re.search(r"\bintegers?\b", low):
        return "Int", []
    if re.search(r"\bpositive\s+real(?:s|\s+numbers?)?\b", low):
        return "Real", [(">", Fraction(0))]
    if re.search(r"\bnon-?negative\s+real(?:s|\s+numbers?)?\b", low):
        return "Real", [(">=", Fraction(0))]
    if re.search(r"\bnon-?zero\s+real(?:s|\s+numbers?)?\b", low):
        return "Real", [("!=", Fraction(0))]
    if re.search(r"\breal(?:s|\s+numbers?)?\b", low):
        return "Real", []
    if re.search(r"\brational(?:s|\s+numbers?)?\b", low):
        return "Rat", []
    if re.search(r"\bcomplex(?:\s+numbers?)?\b", low):
        return "Complex", []
    if re.search(r"\bprime(?:s|\s+numbers?)?\b", low):
        return "Nat", []
    return "Unknown", []


def _parse_prose_claim_ir(prose_claim: str) -> dict[str, Any]:
    """Parse a natural-language / LaTeX mathematical claim into the unified Claim IR."""
    norm = _normalize_prose_latex(prose_claim)
    low = norm.lower()

    negated_existential = bool(
        re.search(
            r"\b(?:there\s+(?:do|does)\s+not\s+exist|there\s+(?:is|are)\s+no|no\s+(?:positive\s+|non-?negative\s+|coprime\s+)?(?:integer|natural|real|rational|prime))",
            low,
        )
    )

    # Scan quantifier & typed-variable declarations in left-to-right order!
    dom_phrase_pat = (
        r"(?:(?:pairwise\s+|mutually\s+)?coprime\s+)?"
        r"(?:(?:positive|non-?negative|non-?zero)\s+)?"
        r"(?:integers?|natural\s+numbers?|real\s+numbers?|reals|rational\s+numbers?|rationals|complex\s+numbers?|prime\s+numbers?|primes)"
    )
    # Match a single math variable identifier (NOT a domain/clause word!)
    _v_tok = (
        r"(?!(?:and|or|if|then|with|where|such|that|for|all|every|there|exist|exists|"
        r"positive|nonnegative|non-negative|nonzero|non-zero|integer|integers|natural|"
        r"number|numbers|real|reals|rational|rationals|complex|prime|primes|coprime|"
        r"satisfy|satisfying|satisfies|have|has|in|is|are|be|an|the|no|not|greater|less|at)\b)"
        r"[A-Za-z][A-Za-z0-9_']{0,6}"
    )
    _v_list = rf"{_v_tok}(?:\s*,\s*{_v_tok})*(?:\s*,?\s+and\s+{_v_tok})?"
    _bnd_suffix = r"(?:\s*(?:<=|>=|<|>|!=)\s*-?\d+(?:\.\d+)?)?"

    q_pat = re.compile(
        r"(?P<q>(?:for\s+(?:all|every|any|each)|every|whenever|suppose|let"
        r"|there\s+(?:do|does)\s+not\s+exist|there\s+(?:is|are)\s+no|no"
        r"|there\s+exists?\s+(?:a\s+|an\s+)?unique|there\s+exists?(?:\s+(?:a|an|some))?|there\s+(?:is|are)(?:\s+(?:a|an|some))?|for\s+some))\s+"
        r"(?P<body1>(?:" + dom_phrase_pat + r")\s+" + _v_list + _bnd_suffix
        + r"|" + _v_list + r"\s+(?:in|∈)\s+(?:ℕ\+?|Nat|ℤ|Int|ℚ|Rat|ℝ|Real|ℂ|Complex)" + _bnd_suffix
        + r"|" + _v_list + r"\s*(?:<=|>=|<|>|!=)\s*-?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )

    variables: dict[str, dict[str, Any]] = {}
    quant_prefix: list[dict[str, Any]] = []
    bounds: list[BoundFact] = []
    unary_preds: list[tuple[str, str, str]] = []
    order = 0

    # Also catch chained `"and integers a, b, c > 2"` right after a quantifier declaration!
    chain_pat = re.compile(
        r"(?:,\s*|\band\s+)(?P<dom>" + dom_phrase_pat + r")\s+(?P<vars>" + _v_list + r")"
        r"(?:\s*(?P<op><=|>=|<|>|!=)\s*(?P<val>-?\d+(?:\.\d+)?))?",
        re.IGNORECASE,
    )

    def _classify_q(q_str: str) -> str:
        ql = q_str.lower()
        if "unique" in ql:
            return "exists_unique"
        if any(k in ql for k in ("do not exist", "does not exist", "is no", "are no")) or ql.strip() == "no":
            return "forall"  # ¬∃ ≡ ∀ ¬
        if any(k in ql for k in ("exist", "there is", "there are", "for some")):
            return "exists"
        return "forall"

    # Process explicit quantifier spans in order
    events: list[tuple[int, str, str, list[str], list[tuple[str, Fraction]], bool]] = []
    for m in q_pat.finditer(norm):
        q_kind = _classify_q(m.group("q"))
        body = m.group("body1").strip()
        # Trim trailing clause starters (`if`, `then`, `such that`, `with`, `satisfying`, `where`, `having`)
        body = re.split(r"\b(?:if|then|such\s+that|with|where|satisfy(?:ing|ies)?|having|assuming)\b", body, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        dom_match = re.match(r"^(" + dom_phrase_pat + r")\s+(.+)$", body, re.IGNORECASE)
        dom = "Unknown"
        imp_bounds: list[tuple[str, Fraction]] = []
        is_prime_dom = False
        var_part = body
        if dom_match:
            d_phrase = dom_match.group(1)
            var_part = dom_match.group(2)
            dom, imp_bounds = _detect_prose_domain(d_phrase)
            if "prime" in d_phrase.lower() and "coprime" not in d_phrase.lower() and "relatively prime" not in d_phrase.lower():
                is_prime_dom = True
        else:
            m_in = re.match(r"^(.+?)\s+(?:in|∈)\s+(\S+)", body)
            if m_in:
                var_part = m_in.group(1)
                dom = _normalize_domain_name(m_in.group(2))

        # Check trailing inline bound like `a, b, c > 2` or `x >= 0`
        m_trail = re.search(r"\s*(<=|>=|<|>|!=)\s*(-?\d+(?:\.\d+)?)\s*$", var_part)
        if m_trail:
            imp_bounds = list(imp_bounds) + [(m_trail.group(1), Fraction(m_trail.group(2)))]
            var_part = var_part[: m_trail.start()].strip()

        vnames = _parse_prose_var_list(var_part)
        if vnames:
            events.append((m.start(), q_kind, dom, vnames, imp_bounds, is_prime_dom))

    # Also detect chained typed variable groups like `and integers a, b, c > 2`
    covered_vars = {v for ev in events for v in ev[3]}
    for cm in chain_pat.finditer(norm):
        d_phrase = cm.group("dom")
        vnames = [v for v in _parse_prose_var_list(cm.group("vars")) if v not in covered_vars]
        if not vnames:
            continue
        dom, imp_bounds = _detect_prose_domain(d_phrase)
        if cm.group("op") and cm.group("val"):
            imp_bounds = list(imp_bounds) + [(cm.group("op"), Fraction(cm.group("val")))]
        # Inherit quantifier from most recent preceding event (default forall)
        prev_q = "forall"
        for ev in events:
            if ev[0] < cm.start():
                prev_q = ev[1]
        is_prime_dom = "prime" in d_phrase.lower() and "coprime" not in d_phrase.lower()
        events.append((cm.start(), prev_q, dom, vnames, imp_bounds, is_prime_dom))
        covered_vars.update(vnames)

    events.sort(key=lambda x: x[0])
    for _, q_kind, dom, vnames, imp_bounds, is_prime_dom in events:
        block_vars: list[str] = []
        for vn in vnames:
            if vn not in variables:
                variables[vn] = {
                    "name": vn,
                    "domain": dom,
                    "quantifier": q_kind,
                    "order": order,
                    "bounds": [],
                    "predicates": [],
                }
                order += 1
                block_vars.append(vn)
            elif variables[vn]["domain"] == "Unknown" and dom != "Unknown":
                variables[vn]["domain"] = dom
            for op, val in imp_bounds:
                bf = BoundFact(var=vn, op=op, value=val, raw=f"{vn} {op} {val}")
                bounds.append(bf)
                variables[vn]["bounds"].append({"op": op, "value": str(val)})
            if is_prime_dom:
                unary_preds.append(("Prime", vn, "hypothesis"))
                variables[vn]["predicates"].append("Prime")
        if block_vars:
            quant_prefix.append({"quantifier": q_kind, "vars": block_vars, "domain": dom})

    # Fallback: if prose had quantifier word but no matched typed-var clause (e.g. `For all x, x^2 >= 0`)
    if not quant_prefix:
        for m in re.finditer(
            r"\b(for\s+all|for\s+every|for\s+any|there\s+exists?\s+(?:a\s+)?unique|there\s+exists?|for\s+some)\s+([A-Za-z][A-Za-z0-9_']*(?:\s*,\s*[A-Za-z][A-Za-z0-9_']*)*)",
            norm,
            re.IGNORECASE,
        ):
            qk = _classify_q(m.group(1))
            vnames = _parse_prose_var_list(m.group(2))
            if vnames:
                for vn in vnames:
                    if vn not in variables:
                        variables[vn] = {"name": vn, "domain": "Unknown", "quantifier": qk, "order": order, "bounds": [], "predicates": []}
                        order += 1
                quant_prefix.append({"quantifier": qk, "vars": vnames, "domain": "Unknown"})

    # Split prose into hypothesis zone vs conclusion zone
    hyp_text = norm
    conc_text = ""
    m_if_then = re.search(r"\bif\s+(.+?)(?:,?\s*\bthen\b\s+)(.+)$", norm, re.IGNORECASE)
    if m_if_then:
        hyp_text = norm[: m_if_then.start()] + " " + m_if_then.group(1)
        conc_text = m_if_then.group(2)
    else:
        m_imp = re.search(r"(.+?)\s+(?:implies|=>)\s+(.+)$", norm, re.IGNORECASE)
        if m_imp:
            hyp_text = m_imp.group(1)
            conc_text = m_imp.group(2)
        else:
            m_st = re.search(r"(.+?)\b(?:such\s+that|satisfy(?:ing)?)\s+(.+)$", norm, re.IGNORECASE)
            if m_st:
                hyp_text = m_st.group(1)
                conc_text = m_st.group(2)
            else:
                # Split on last comma before mathematical relation
                comma_parts = norm.rsplit(",", 1)
                if len(comma_parts) == 2:
                    hyp_text, conc_text = comma_parts[0], comma_parts[1]
                else:
                    hyp_text, conc_text = "", norm

    # Extract explicit bounds mentioned anywhere in hypothesis text (e.g. `a, b, c > 2`, `x > 0`, `a >= 3`)
    for m_group_bnd in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9_']*(?:\s*,\s*[A-Za-z][A-Za-z0-9_']*)+)\s*(<=|>=|<|>|!=)\s*(-?\d+(?:\.\d+)?)",
        hyp_text,
    ):
        vlist = _parse_prose_var_list(m_group_bnd.group(1))
        op = m_group_bnd.group(2)
        val = Fraction(m_group_bnd.group(3))
        for vn in vlist:
            bf = BoundFact(var=vn, op=op, value=val, raw=m_group_bnd.group(0))
            if not any(b.var == bf.var and b.op == bf.op and b.value == bf.value for b in bounds):
                bounds.append(bf)
                if vn in variables:
                    variables[vn]["bounds"].append({"op": op, "value": str(val)})

    for b in _extract_bound_facts(hyp_text):
        if b.var in variables or len(b.var) <= 3:
            if not any(eb.var == b.var and eb.op == b.op and eb.value == b.value for eb in bounds):
                bounds.append(b)
                if b.var in variables:
                    variables[b.var]["bounds"].append({"op": b.op, "value": str(b.value)})

    # Extract verbal bounds: `x is greater than 2`, `n is at least 2`, `x is nonzero`
    for m_vb in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9_']*)\s+(?:is\s+)?(?:strictly\s+)?(greater\s+than|at\s+least|less\s+than|at\s+most)\s+(-?\d+(?:\.\d+)?)",
        hyp_text,
        re.IGNORECASE,
    ):
        vn = m_vb.group(1)
        if vn.lower() in _PROSE_STOP_IDENT:
            continue
        phrase_op = re.sub(r"\s+", " ", m_vb.group(2).lower())
        op = {"greater than": ">", "at least": ">=", "less than": "<", "at most": "<="}[phrase_op]
        val = Fraction(m_vb.group(3))
        bf = BoundFact(var=vn, op=op, value=val, raw=m_vb.group(0))
        if not any(eb.var == bf.var and eb.op == bf.op and eb.value == bf.value for eb in bounds):
            bounds.append(bf)
            if vn in variables:
                variables[vn]["bounds"].append({"op": op, "value": str(val)})

    # Extract unary predicates (Prime, Even, Odd)
    for pr, vr in _detect_unary_predicates(hyp_text):
        if (pr, vr, "hypothesis") not in unary_preds:
            unary_preds.append((pr, vr, "hypothesis"))
            if vr in variables and pr not in variables[vr]["predicates"]:
                variables[vr]["predicates"].append(pr)
    for pr, vr in _detect_unary_predicates(conc_text):
        if (pr, vr, "conclusion") not in unary_preds:
            unary_preds.append((pr, vr, "conclusion"))

    # Extract algebraic equations from both hypothesis and conclusion clauses
    equations: list[EquationFact] = []
    eq_regex = re.compile(
        r"([A-Za-z0-9_().\^\*\+\-/\s]+?(?:<=|>=|!=|<|>|=)[A-Za-z0-9_().\^\*\+\-/\s]+)"
    )

    def _extract_eqs_from_zone(zone: str, role: str) -> None:
        # Split on prose clause boundaries (commas, `and`, `then`, `such that`, `with`, periods)
        clauses = re.split(r"(?:,|\.|;|\band\b|\bwith\b|\bsuch\s+that\b|\bthen\b|\bif\b|\bwhere\b)", zone, flags=re.IGNORECASE)
        for cl in clauses:
            cl = cl.strip()
            if not cl or not any(op in cl for op in ("=", "<", ">")):
                continue
            # Trim leading/trailing English prose words around the math expression
            m_math = re.search(
                r"([A-Za-z0-9_(][A-Za-z0-9_()\s\^\*\+\-/]*\s*(?:<=|>=|!=|<|>|=)\s*[A-Za-z0-9_(\-][A-Za-z0-9_()\s\^\*\+\-/]*)",
                cl,
            )
            if not m_math:
                continue
            cand = m_math.group(1).strip()
            # Trim leading stop-words like `if ` or `that `
            words = cand.split()
            while words and words[0].lower() in _PROSE_STOP_IDENT:
                words.pop(0)
            while words and words[-1].lower() in _PROSE_STOP_IDENT:
                words.pop()
            cand = " ".join(words)
            if not cand:
                continue
            ef = _extract_equation_fact(cand, role=role)
            if ef is not None:
                if negated_existential and role == "conclusion":
                    eff_op = _negate_rel_op(ef.op)
                    ef = EquationFact(
                        lhs_canon=ef.lhs_canon,
                        rhs_canon=ef.rhs_canon,
                        op=eff_op,
                        exponents=ef.exponents,
                        constants=ef.constants,
                        canonical_signature=f"{ef.lhs_canon} {eff_op} {ef.rhs_canon}",
                        role="conclusion",
                        raw=cand,
                    )
                if not any(e.canonical_signature == ef.canonical_signature and e.role == ef.role for e in equations):
                    equations.append(ef)

    _extract_eqs_from_zone(hyp_text, "hypothesis")
    _extract_eqs_from_zone(conc_text, "conclusion")

    hyp_coprime = _detect_coprime_signal(hyp_text)
    conc_coprime = _detect_coprime_signal(conc_text)

    # Also collect conclusion single-variable bounds if conclusion is e.g. `x >= 0`
    if conc_text:
        for b in _extract_bound_facts(conc_text):
            if b.var in variables:
                if not any(eb.var == b.var and eb.op == b.op and eb.value == b.value and eb.role == "conclusion" for eb in bounds):
                    bounds.append(BoundFact(b.var, b.op, b.value, b.raw, role="conclusion"))
                    variables[b.var]["bounds"].append({"op": b.op, "value": str(b.value), "role": "conclusion"})

    # Construct raw hypothesis strings for prose vacuity check (hypothesis bounds ONLY)
    raw_hyps = [f"{b.var} {b.op} {b.value}" for b in bounds if b.role == "hypothesis"]

    return {
        "source_kind": "prose",
        "theorem_name": "",
        "quantifier_prefix": quant_prefix,
        "negated_existential": negated_existential,
        "variables": variables,
        "bounds": bounds,
        "equations": equations,
        "hyp_coprime": hyp_coprime,
        "conc_coprime": conc_coprime,
        "unary_preds": unary_preds,
        "extra_hyps": [],
        "raw_hyps": raw_hyps,
        "conclusion_raw": conc_text,
    }


def _effective_lower_bound_int(bounds: list[BoundFact], var: str, domain: str) -> tuple[Fraction | None, str | None]:
    """Compute tightest effective lower bound on `var` normalized for domain (`Int`/`Nat` vs `Real`)."""
    best_val: Fraction | None = None
    best_op: str | None = None

    # Implicit domain lower bounds
    if domain == "PNat":
        best_val, best_op = Fraction(1), ">="
    elif domain == "Nat":
        best_val, best_op = Fraction(0), ">="

    for b in bounds:
        if b.var != var:
            continue
        if b.op == "!=" and b.value == 0 and domain == "Nat":
            # On Nat, `x != 0` is equivalent to `x >= 1`!
            val, op = Fraction(1), ">="
        elif b.op in (">", ">="):
            if _is_integer_domain(domain):
                if b.op == ">":
                    val = Fraction(b.value.numerator + 1) if b.value.denominator == 1 else Fraction(math.ceil(b.value))
                else:
                    val = Fraction(math.ceil(b.value))
                op = ">="
            else:
                val, op = b.value, b.op
        else:
            continue

        if best_val is None or val > best_val or (val == best_val and op == ">" and best_op == ">="):
            best_val, best_op = val, op
    return best_val, best_op


def _effective_upper_bound_int(bounds: list[BoundFact], var: str, domain: str) -> tuple[Fraction | None, str | None]:
    best_val: Fraction | None = None
    best_op: str | None = None
    for b in bounds:
        if b.var != var or b.op not in ("<", "<="):
            continue
        if _is_integer_domain(domain):
            if b.op == "<":
                val = Fraction(b.value.numerator - 1) if b.value.denominator == 1 else Fraction(math.floor(b.value))
            else:
                val = Fraction(math.floor(b.value))
            op = "<="
        else:
            val, op = b.value, b.op
        if best_val is None or val < best_val or (val == best_val and op == "<" and best_op == "<="):
            best_val, best_op = val, op
    return best_val, best_op


def _has_nonzero_constraint(bounds: list[BoundFact], var: str, domain: str) -> bool:
    if domain in ("PNat", "PosReal"):
        return True
    for b in bounds:
        if b.var != var:
            continue
        if b.op == "!=" and b.value == 0:
            return True
        if b.op == ">" and b.value >= 0:
            return True
        if b.op == ">=" and b.value > 0:
            return True
        if b.op == "<" and b.value <= 0:
            return True
        if b.op == "<=" and b.value < 0:
            return True
    return False


def _has_positivity_constraint(bounds: list[BoundFact], var: str, domain: str) -> bool:
    if domain in ("PNat", "PosReal"):
        return True
    for b in bounds:
        if b.var != var:
            continue
        if b.op == ">" and b.value >= 0:
            return True
        if b.op == ">=" and b.value > 0:
            return True
        if domain == "Nat" and b.op == "!=" and b.value == 0:
            return True
    return False


def _rename_expr_vars(sig: str, var_map: dict[str, str]) -> str:
    """Alpha-rename identifiers in a canonical expression string according to `var_map`."""
    if not var_map:
        return sig

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        return var_map.get(tok, tok)

    return re.sub(r"\b[A-Za-z_][A-Za-z0-9_']*\b", _repl, sig)


def audit_lean_spec_alignment(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 1: Audit structural semantic alignment between a natural-language math claim and a Lean 4 theorem."""
    prose_claim = _strict_str(params.get("prose_claim"), "prose_claim")
    lean_raw = params.get("lean_code") if "lean_code" in params else (params.get("lean_theorem") or params.get("lean_signature"))
    lean_code = _strict_str(lean_raw, "lean_code")
    strict_var_names = _strict_bool(params.get("strict_variable_names", False), "strict_variable_names")
    require_exact_constants = _strict_bool(params.get("require_exact_constants", True), "require_exact_constants")

    prose_ir = _parse_prose_claim_ir(prose_claim)
    lean_ir = _build_lean_claim_ir(lean_code)

    discrepancies: list[dict[str, Any]] = []

    def _add_disc(
        category: str,
        severity: str,
        symbol: str,
        prose_side: Any,
        lean_side: Any,
        impact: str,
        detail: str,
    ) -> None:
        discrepancies.append({
            "category": category,
            "severity": severity,
            "variable_or_symbol": symbol,
            "prose_side": prose_side,
            "lean_side": lean_side,
            "semantic_impact": impact,
            "detail": detail,
        })

    # ------------------------------------------------------------------
    # Axis 1: Quantifier Polarity, Uniqueness & Alternation Alignment
    # ------------------------------------------------------------------
    p_quants = [b["quantifier"] for b in prose_ir["quantifier_prefix"]]
    l_quants = [b["quantifier"] for b in lean_ir["quantifier_prefix"]]

    # Collapse consecutive identical quantifiers to inspect alternation structure
    def _collapse_q(qs: list[str]) -> list[str]:
        out: list[str] = []
        for q in qs:
            if not out or out[-1] != q:
                out.append(q)
        return out

    p_alt = _collapse_q(p_quants)
    l_alt = _collapse_q(l_quants)

    # Note: negated existential `¬∃ x, P` has effective top-level polarity `forall`
    if lean_ir["negated_existential"] and l_alt and l_alt[0] == "exists":
        l_alt_eff = ["forall"] + l_alt[1:]
    else:
        l_alt_eff = l_alt

    if p_alt and l_alt_eff:
        if len(p_alt) >= 2 and len(l_alt_eff) >= 2 and p_alt != l_alt_eff:
            if sorted(p_alt) == sorted(l_alt_eff):
                _add_disc(
                    "QUANTIFIER_ALTERNATION_SWAP",
                    "CRITICAL",
                    "<quantifier_prefix>",
                    " -> ".join(p_alt),
                    " -> ".join(l_alt_eff),
                    "semantic_drift",
                    f"Quantifier alternation order swapped: prose `{p_alt}` vs Lean `{l_alt_eff}`.",
                )
            else:
                _add_disc(
                    "QUANTIFIER_STRUCTURE_MISMATCH",
                    "CRITICAL",
                    "<quantifier_prefix>",
                    " -> ".join(p_alt),
                    " -> ".join(l_alt_eff),
                    "semantic_drift",
                    f"Quantifier alternation mismatch: prose `{p_alt}` vs Lean `{l_alt_eff}`.",
                )
        elif p_alt[0] != l_alt_eff[0]:
            if {p_alt[0], l_alt_eff[0]} == {"exists", "exists_unique"}:
                _add_disc(
                    "UNIQUENESS_QUANTIFIER_MISMATCH",
                    "HIGH",
                    "<quantifier_prefix>",
                    p_alt[0],
                    l_alt_eff[0],
                    "weaker" if p_alt[0] == "exists_unique" else "stronger",
                    f"Prose uses `{p_alt[0]}` while Lean uses `{l_alt_eff[0]}` (uniqueness requirement diverged).",
                )
            else:
                _add_disc(
                    "QUANTIFIER_POLARITY_FLIP",
                    "CRITICAL",
                    "<quantifier_prefix>",
                    p_alt[0],
                    l_alt_eff[0],
                    "weaker" if (p_alt[0] == "forall" and l_alt_eff[0] in ("exists", "exists_unique")) else "stronger",
                    f"Leading quantifier polarity flipped: prose states `{p_alt[0]}` but Lean states `{l_alt_eff[0]}`!",
                )
        elif len(p_alt) != len(l_alt_eff):
            # E.g. prose `∀ x, ∃ y` vs Lean `∀ x y`
            if set(p_alt) != set(l_alt_eff):
                _add_disc(
                    "QUANTIFIER_POLARITY_FLIP",
                    "CRITICAL",
                    "<quantifier_prefix>",
                    " -> ".join(p_alt),
                    " -> ".join(l_alt_eff),
                    "semantic_drift",
                    f"Quantifier polarity differs: prose `{p_alt}` vs Lean `{l_alt_eff}`.",
                )

    # ------------------------------------------------------------------
    # Axis 2: Variable Matching, Domain Narrowing/Widening & Bounds
    # ------------------------------------------------------------------
    p_vars = prose_ir["variables"]
    l_vars = lean_ir["variables"]
    var_map: dict[str, str] = {}  # prose_var -> lean_var
    matched_lean: set[str] = set()

    # Pass 1: exact name match
    for pv in sorted(p_vars, key=lambda k: p_vars[k]["order"]):
        if pv in l_vars:
            var_map[pv] = pv
            matched_lean.add(pv)
    # Pass 2: case-insensitive match
    l_lower = {lv.lower(): lv for lv in l_vars if lv not in matched_lean}
    for pv in sorted(p_vars, key=lambda k: p_vars[k]["order"]):
        if pv not in var_map and pv.lower() in l_lower:
            lv = l_lower.pop(pv.lower())
            var_map[pv] = lv
            matched_lean.add(lv)
    # Pass 3: positional alpha-renaming match
    unmatched_p = [pv for pv in sorted(p_vars, key=lambda k: p_vars[k]["order"]) if pv not in var_map]
    unmatched_l = [lv for lv in sorted(l_vars, key=lambda k: l_vars[k]["order"]) if lv not in matched_lean]
    for pv, lv in zip(unmatched_p, unmatched_l):
        var_map[pv] = lv
        matched_lean.add(lv)
        if strict_var_names:
            _add_disc(
                "VARIABLE_NAME_MISMATCH",
                "LOW",
                pv,
                pv,
                lv,
                "alpha_renamed",
                f"Variable '{pv}' in prose corresponds to '{lv}' in Lean under strict naming.",
            )

    # Per-variable quantifier, domain, positivity, nonzero, and numeric bound audit
    for pv, lv in var_map.items():
        p_info = p_vars[pv]
        l_info = l_vars[lv]
        p_dom = p_info["domain"]
        l_dom = l_info["domain"]

        # Per-variable quantifier mismatch (skip when Lean uses negated existential `¬∃` or already flagged swap)
        if not lean_ir["negated_existential"] and p_info["quantifier"] != l_info["quantifier"]:
            if {p_info["quantifier"], l_info["quantifier"]} == {"exists", "exists_unique"}:
                _add_disc(
                    "UNIQUENESS_QUANTIFIER_MISMATCH",
                    "HIGH",
                    pv,
                    p_info["quantifier"],
                    l_info["quantifier"],
                    "weaker" if p_info["quantifier"] == "exists_unique" else "stronger",
                    f"Variable '{pv}' quantified as `{p_info['quantifier']}` in prose vs `{l_info['quantifier']}` in Lean.",
                )
            elif not any(d["category"] in ("QUANTIFIER_POLARITY_FLIP", "QUANTIFIER_ALTERNATION_SWAP") for d in discrepancies):
                _add_disc(
                    "QUANTIFIER_POLARITY_FLIP",
                    "CRITICAL",
                    pv,
                    p_info["quantifier"],
                    l_info["quantifier"],
                    "semantic_drift",
                    f"Variable '{pv}' quantifier flipped: prose `{p_info['quantifier']}` vs Lean `{l_info['quantifier']}`.",
                )

        # Scope bounds properly: for universal variables, only HYPOTHESIS bounds restrict the domain;
        # for existential variables, witness conjuncts in the conclusion also restrict the variable!
        p_var_bounds = [
            b for b in prose_ir["bounds"]
            if b.var == pv and (b.role == "hypothesis" or p_info["quantifier"] in ("exists", "exists_unique"))
        ]
        l_var_bounds = [
            b for b in lean_ir["bounds"]
            if b.var == lv and (b.role == "hypothesis" or l_info["quantifier"] in ("exists", "exists_unique"))
        ]

        # Effective domain & positivity/nonzero comparison
        p_pos = _has_positivity_constraint(p_var_bounds, pv, p_dom)
        l_pos = _has_positivity_constraint(l_var_bounds, lv, l_dom)
        p_nz = _has_nonzero_constraint(p_var_bounds, pv, p_dom)
        l_nz = _has_nonzero_constraint(l_var_bounds, lv, l_dom)

        # Normalize base numeric class: positive integers can be expressed as PNat, Nat + >0, or Int + >0!
        p_is_pos_int = (p_dom == "PNat") or (p_dom in ("Nat", "Int") and p_pos)
        l_is_pos_int = (l_dom == "PNat") or (l_dom in ("Nat", "Int") and l_pos)

        # Effective non-negative integer check: Nat OR Int with >= 0
        p_lb, p_lb_op = _effective_lower_bound_int(p_var_bounds, pv, p_dom)
        l_lb, l_lb_op = _effective_lower_bound_int(l_var_bounds, lv, l_dom)
        p_ub, p_ub_op = _effective_upper_bound_int(p_var_bounds, pv, p_dom)
        l_ub, l_ub_op = _effective_upper_bound_int(l_var_bounds, lv, l_dom)

        p_is_nat_eff = (p_dom == "Nat" and not p_pos) or (p_dom == "Int" and p_lb is not None and p_lb >= 0 and not p_pos)
        l_is_nat_eff = (l_dom == "Nat" and not l_pos) or (l_dom == "Int" and l_lb is not None and l_lb >= 0 and not l_pos)
        reported_strictness_on_zero = False

        if p_dom != "Unknown" and l_dom != "Unknown":
            # Case 1: Both represent integers with equivalent positivity/lower-bound semantics -> OK!
            if p_is_pos_int and l_is_pos_int:
                pass
            elif p_is_nat_eff and l_is_nat_eff:
                pass
            elif _is_integer_domain(p_dom) and _is_integer_domain(l_dom):
                # Check specific integer domain divergences
                if p_is_pos_int and not l_is_pos_int:
                    # If prose's lower bound is actually > 1 (e.g., a > 2), let MISSING_BOUND_HYPOTHESIS handle it cleanly
                    if p_lb is not None and p_lb > 1 and p_dom != "PNat":
                        pass
                    elif l_dom == "Nat":
                        _add_disc(
                            "MISSING_POSITIVITY_CONSTRAINT",
                            "HIGH",
                            pv,
                            "positive integer (> 0)",
                            "Nat (includes 0)",
                            "stronger" if l_info["quantifier"] == "forall" else "weaker",
                            f"Variable '{pv}' must be positive (> 0), but Lean uses `Nat` without `{lv} > 0` (allows 0).",
                        )
                    else:
                        _add_disc(
                            "DOMAIN_WIDENING",
                            "CRITICAL",
                            pv,
                            "positive integer (> 0)",
                            f"{l_dom} (allows non-positive values)",
                            "stronger" if l_info["quantifier"] == "forall" else "weaker",
                            f"Variable '{pv}' is a positive integer in prose, but Lean widens to `{l_dom}` without `{lv} > 0`.",
                        )
                elif p_dom == "Int" and not p_pos and not p_is_nat_eff and l_dom in ("Nat", "PNat"):
                    if p_lb is not None and p_lb >= 1 and l_lb is not None and l_lb == p_lb:
                        pass
                    elif p_lb is not None and p_lb >= 0 and l_dom == "Nat":
                        pass
                    else:
                        _add_disc(
                            "DOMAIN_NARROWING",
                            "CRITICAL",
                            pv,
                            "Int (ℤ)",
                            f"{l_dom} ({'ℕ+' if l_dom == 'PNat' else 'ℕ'})",
                            "weaker" if l_info["quantifier"] == "forall" else "stronger",
                            f"Variable '{pv}' ranges over all integers `ℤ` in prose, but Lean narrows it to `{l_dom}` (dropping negative integers!).",
                        )
                elif p_dom == "Nat" and not p_pos and l_dom == "Int" and not l_is_nat_eff and not l_is_pos_int:
                    _add_disc(
                        "DOMAIN_WIDENING",
                        "HIGH",
                        pv,
                        "Nat (ℕ)",
                        "Int (ℤ)",
                        "stronger" if l_info["quantifier"] == "forall" else "weaker",
                        f"Variable '{pv}' is a natural number (`ℕ`) in prose, but Lean widens it to `Int` without `{lv} ≥ 0`.",
                    )
                elif p_dom == "Int" and p_nz and not p_pos and l_is_pos_int:
                    _add_disc(
                        "DOMAIN_NARROWING",
                        "HIGH",
                        pv,
                        "nonzero integer (≠ 0)",
                        "positive integer (> 0)",
                        "weaker" if l_info["quantifier"] == "forall" else "stronger",
                        f"Variable '{pv}' is nonzero (`≠ 0`) in prose, but Lean narrows it to strictly positive (`> 0`).",
                    )
                elif p_dom == "Int" and p_nz and not l_nz:
                    _add_disc(
                        "MISSING_NONZERO_CONSTRAINT",
                        "HIGH",
                        pv,
                        "nonzero integer (≠ 0)",
                        "Int (allows 0)",
                        "stronger" if l_info["quantifier"] == "forall" else "weaker",
                        f"Variable '{pv}' requires `{pv} ≠ 0` in prose, which is missing in Lean.",
                    )
            else:
                # Cross-lattice mismatch (e.g. Int vs Real, Nat vs Real, Rat vs Real, Real vs Complex)
                p_rank = _DOMAIN_RANK.get(p_dom, -1)
                l_rank = _DOMAIN_RANK.get(l_dom, -1)
                if p_dom != l_dom and p_rank != l_rank:
                    cat = "DOMAIN_WIDENING" if l_rank > p_rank else "DOMAIN_NARROWING"
                    _add_disc(
                        cat,
                        "CRITICAL",
                        pv,
                        p_dom,
                        l_dom,
                        "semantic_drift",
                        f"Variable '{pv}' domain mismatch: prose specifies `{p_dom}` but Lean declares `{l_dom}` ({cat.lower().replace('_', ' ')}).",
                    )
                elif p_dom == "Real" and l_dom == "Real":
                    if p_pos and not l_pos:
                        if l_lb == Fraction(0) and l_lb_op == ">=":
                            reported_strictness_on_zero = True
                            _add_disc(
                                "BOUND_STRICTNESS_MISMATCH",
                                "HIGH",
                                pv,
                                f"{pv} > 0",
                                f"{lv} ≥ 0",
                                "stronger" if l_info["quantifier"] == "forall" else "weaker",
                                f"Variable '{pv}' requires strict positivity (`> 0`) in prose, but Lean allows `0` (`≥ 0`).",
                            )
                        else:
                            _add_disc(
                                "MISSING_POSITIVITY_CONSTRAINT",
                                "HIGH",
                                pv,
                                f"{pv} > 0",
                                "Real (unbounded)",
                                "semantic_drift",
                                f"Variable '{pv}' requires `{pv} > 0` in prose, missing in Lean.",
                            )
                    elif p_nz and not p_pos and l_pos:
                        _add_disc(
                            "DOMAIN_NARROWING",
                            "HIGH",
                            pv,
                            f"{pv} ≠ 0",
                            f"{lv} > 0",
                            "weaker",
                            f"Variable '{pv}' requires nonzero (`≠ 0`) in prose, but Lean narrows to positive (`> 0`).",
                        )

        # Explicit lower/upper numeric bound comparison (catches `> 2` vs `>= 2`, missing `> 2`, `> 2` vs `> 3`, spurious `x < 10`)
        p_explicit_lb = [b for b in p_var_bounds if b.op in (">", ">=") and not (b.value == 0 and b.op == ">")]
        l_explicit_lb = [b for b in l_var_bounds if b.op in (">", ">=") and not (b.value == 0 and b.op == ">")]

        p_nontrivial_lb = p_lb is not None and (p_lb > 1 or (not _is_integer_domain(p_dom) and p_lb >= 0 and p_explicit_lb))
        l_nontrivial_lb = l_lb is not None and (l_lb > 1 or (not _is_integer_domain(l_dom) and l_lb >= 0 and l_explicit_lb))

        if reported_strictness_on_zero:
            pass
        elif p_nontrivial_lb and not l_nontrivial_lb:
            _add_disc(
                "MISSING_BOUND_HYPOTHESIS",
                "CRITICAL",
                pv,
                f"{pv} {p_lb_op} {p_lb}" + (f" (from {p_explicit_lb[0].raw})" if p_explicit_lb else ""),
                f"no lower bound beyond {l_dom}",
                "stronger" if l_info["quantifier"] == "forall" else "weaker",
                f"Prose requires lower bound `{p_explicit_lb[0].raw if p_explicit_lb else f'{pv} {p_lb_op} {p_lb}'}`, which is MISSING in Lean!",
            )
        elif l_nontrivial_lb and not p_nontrivial_lb:
            _add_disc(
                "SPURIOUS_ADDED_HYPOTHESIS",
                "HIGH",
                pv,
                "no lower bound",
                f"{lv} {l_lb_op} {l_lb}",
                "weaker" if l_info["quantifier"] == "forall" else "stronger",
                f"Lean adds an extra lower-bound hypothesis `{l_explicit_lb[0].raw if l_explicit_lb else f'{lv} {l_lb_op} {l_lb}'}` not present in prose.",
            )
        elif p_nontrivial_lb and l_nontrivial_lb and (p_lb != l_lb or p_lb_op != l_lb_op):
            # Distinguish strictness flip (`> 2` vs `>= 2`) from different constant (`> 2` vs `> 5`)
            p_raw_val = p_explicit_lb[0].value if p_explicit_lb else p_lb
            l_raw_val = l_explicit_lb[0].value if l_explicit_lb else l_lb
            p_raw_op = p_explicit_lb[0].op if p_explicit_lb else p_lb_op
            l_raw_op = l_explicit_lb[0].op if l_explicit_lb else l_lb_op
            if p_raw_val == l_raw_val and p_raw_op != l_raw_op:
                _add_disc(
                    "BOUND_STRICTNESS_MISMATCH",
                    "CRITICAL",
                    pv,
                    f"{pv} {p_raw_op} {p_raw_val}",
                    f"{lv} {l_raw_op} {l_raw_val}",
                    "stronger" if l_raw_op == ">=" else "weaker",
                    f"Bound strictness mismatch on '{pv}': prose requires `{pv} {p_raw_op} {p_raw_val}` (effective {p_lb_op} {p_lb}), but Lean states `{lv} {l_raw_op} {l_raw_val}` (effective {l_lb_op} {l_lb}).",
                )
            elif require_exact_constants:
                _add_disc(
                    "CONSTANT_BOUND_MISMATCH",
                    "CRITICAL",
                    pv,
                    f"{pv} {p_raw_op} {p_raw_val} (effective {p_lb_op} {p_lb})",
                    f"{lv} {l_raw_op} {l_raw_val} (effective {l_lb_op} {l_lb})",
                    "semantic_drift",
                    f"Numeric lower bound mismatch on '{pv}': prose `{p_lb_op} {p_lb}` vs Lean `{l_lb_op} {l_lb}`.",
                )

        # Upper bounds comparison
        if p_ub is not None and l_ub is None:
            _add_disc(
                "MISSING_BOUND_HYPOTHESIS",
                "HIGH",
                pv,
                f"{pv} {p_ub_op} {p_ub}",
                "no upper bound",
                "stronger",
                f"Prose requires upper bound `{pv} {p_ub_op} {p_ub}`, missing in Lean.",
            )
        elif l_ub is not None and p_ub is None:
            _add_disc(
                "SPURIOUS_ADDED_HYPOTHESIS",
                "HIGH",
                pv,
                "no upper bound",
                f"{lv} {l_ub_op} {l_ub}",
                "weaker",
                f"Lean adds spurious upper bound `{lv} {l_ub_op} {l_ub}` not in prose (weakens/trivializes theorem).",
            )
        elif p_ub is not None and l_ub is not None and (p_ub != l_ub or p_ub_op != l_ub_op):
            _add_disc(
                "BOUND_STRICTNESS_MISMATCH" if abs(p_ub - l_ub) <= 1 else "CONSTANT_BOUND_MISMATCH",
                "CRITICAL",
                pv,
                f"{pv} {p_ub_op} {p_ub}",
                f"{lv} {l_ub_op} {l_ub}",
                "semantic_drift",
                f"Upper bound mismatch on '{pv}': prose `{p_ub_op} {p_ub}` vs Lean `{l_ub_op} {l_ub}`.",
            )

        # Spurious equality constraint `x = c` added in Lean not in prose!
        p_eqs_v = [b for b in prose_ir["bounds"] if b.var == pv and b.op == "="]
        l_eqs_v = [b for b in lean_ir["bounds"] if b.var == lv and b.op == "="]
        for lb in l_eqs_v:
            if not any(pb.value == lb.value for pb in p_eqs_v):
                _add_disc(
                    "SPURIOUS_ADDED_HYPOTHESIS",
                    "CRITICAL",
                    pv,
                    "free variable",
                    f"{lv} = {lb.value}",
                    "weaker",
                    f"Lean fixes variable '{lv} = {lb.value}' via a spurious hypothesis not in prose (trivializes generality!).",
                )
        for pb in p_eqs_v:
            if not any(lb.value == pb.value for lb in l_eqs_v):
                _add_disc(
                    "MISSING_HYPOTHESIS",
                    "HIGH",
                    pv,
                    f"{pv} = {pb.value}",
                    "unconstrained",
                    "stronger",
                    f"Prose constrains `{pv} = {pb.value}`, which is missing in Lean.",
                )

    # ------------------------------------------------------------------
    # Axis 3: Side-Hypotheses (Coprimality, Primality, Parity, Spurious)
    # ------------------------------------------------------------------
    p_has_cop = (prose_ir["hyp_coprime"] is not None) or (prose_ir["conc_coprime"] is not None)
    l_has_cop = (lean_ir["hyp_coprime"] is not None) or (lean_ir["conc_coprime"] is not None)

    if p_has_cop and not l_has_cop:
        _add_disc(
            "MISSING_COPRIMALITY_HYPOTHESIS",
            "CRITICAL",
            "coprime/gcd",
            f"hyp={prose_ir['hyp_coprime']}, conc={prose_ir['conc_coprime']}",
            "none",
            "stronger",
            "Prose requires coprimality / common prime factor (`gcd = 1` or `gcd > 1`), which is COMPLETELY MISSING in the Lean theorem!",
        )
    elif l_has_cop and not p_has_cop:
        _add_disc(
            "SPURIOUS_ADDED_HYPOTHESIS",
            "HIGH",
            "coprime/gcd",
            "none",
            f"hyp={lean_ir['hyp_coprime']}, conc={lean_ir['conc_coprime']}",
            "weaker",
            "Lean adds an extra coprimality/gcd condition not stated in the prose claim.",
        )
    elif p_has_cop and l_has_cop:
        # Check polarity consistency:
        # Direct Beal: eq in hyp & not_coprime in conc  <==>  Contrapositive Beal: coprime in hyp & neq in conc
        p_form = (prose_ir["hyp_coprime"], prose_ir["conc_coprime"])
        l_form = (lean_ir["hyp_coprime"], lean_ir["conc_coprime"])
        if p_form != l_form:
            # Verify valid contrapositive equivalence!
            valid_contra = (
                (p_form == (None, "not_coprime") and l_form == ("coprime", None))
                or (p_form == ("coprime", None) and l_form == (None, "not_coprime"))
            )
            if not valid_contra:
                _add_disc(
                    "COPRIMALITY_POLARITY_MISMATCH",
                    "CRITICAL",
                    "coprime/gcd",
                    f"hyp={p_form[0]}, conc={p_form[1]}",
                    f"hyp={l_form[0]}, conc={l_form[1]}",
                    "semantic_drift",
                    f"Coprimality polarity mismatch between prose ({p_form}) and Lean ({l_form}).",
                )

    # Unary predicates (Prime, Even, Odd)
    p_pred_set = {(pr, var_map.get(vr, vr), role) for pr, vr, role in prose_ir["unary_preds"]}
    l_pred_set = set(lean_ir["unary_preds"])
    for pr, lv, role in sorted(p_pred_set - l_pred_set):
        _add_disc(
            "MISSING_HYPOTHESIS" if role == "hypothesis" else "MISSING_CONCLUSION_PREDICATE",
            "HIGH",
            f"{pr}({lv})",
            f"{pr} {lv} ({role})",
            "missing",
            "stronger" if role == "hypothesis" else "weaker",
            f"Prose requires `{pr}({lv})` in {role}, missing in Lean.",
        )
    for pr, lv, role in sorted(l_pred_set - p_pred_set):
        _add_disc(
            "SPURIOUS_ADDED_HYPOTHESIS" if role == "hypothesis" else "EXTRA_CONCLUSION_PREDICATE",
            "HIGH",
            f"{pr}({lv})",
            "not in prose",
            f"{pr} {lv} ({role})",
            "weaker" if role == "hypothesis" else "stronger",
            f"Lean adds extra predicate `{pr}({lv})` in {role} not present in prose.",
        )

    # Detect spurious extra Lean hypotheses (e.g., `x = y`, `False`, `0 = 1`) not present in prose
    p_eq_sigs_renamed = {
        _rename_expr_vars(e.canonical_signature, var_map) for e in prose_ir["equations"]
    }
    for h_extra in lean_ir["extra_hyps"]:
        # Ignore trivial tautologies like `True`
        if h_extra.strip() == "True":
            continue
        _add_disc(
            "SPURIOUS_ADDED_HYPOTHESIS",
            "CRITICAL" if h_extra.strip() in ("False", "0 = 1", "1 = 0") else "HIGH",
            "<extra_hypothesis>",
            "none",
            h_extra,
            "weaker",
            f"Lean includes an extra hypothesis `{h_extra}` not present in the prose claim.",
        )

    # Check spurious hypothesis equations in Lean not matched by prose equations
    for le in lean_ir["equations"]:
        if le.role == "hypothesis" and le.canonical_signature not in p_eq_sigs_renamed:
            # Check if it's a near-match to a prose equation (handled in Axis 4) or completely spurious (like `x = y`)
            is_simple_var_eq = bool(re.match(r"^[A-Za-z_][A-Za-z0-9_']*\s*=\s*[A-Za-z_][A-Za-z0-9_']*$", le.canonical_signature))
            if is_simple_var_eq:
                _add_disc(
                    "SPURIOUS_ADDED_HYPOTHESIS",
                    "CRITICAL",
                    le.canonical_signature,
                    "none",
                    le.raw,
                    "weaker",
                    f"Lean adds spurious variable-collapsing hypothesis `{le.raw}` not present in prose (trivializes theorem!).",
                )

    # ------------------------------------------------------------------
    # Axis 4: Algebraic Equation, Exponent, Constant & Operator Alignment
    # ------------------------------------------------------------------
    p_eqs = prose_ir["equations"]
    l_eqs = lean_ir["equations"]
    # Filter out spurious variable-collapsing equations already flagged
    l_eqs_core = [
        le for le in l_eqs
        if not (
            le.role == "hypothesis"
            and le.canonical_signature not in p_eq_sigs_renamed
            and re.match(r"^[A-Za-z_][A-Za-z0-9_']*\s*=\s*[A-Za-z_][A-Za-z0-9_']*$", le.canonical_signature)
        )
    ]

    if p_eqs and not l_eqs_core:
        _add_disc(
            "MISSING_EQUATION_OR_RELATION",
            "CRITICAL",
            p_eqs[0].canonical_signature,
            p_eqs[0].raw,
            "none",
            "semantic_drift",
            f"Prose algebraic relation `{p_eqs[0].raw}` is absent from the Lean theorem.",
        )
    elif p_eqs and l_eqs_core:
        used_l: set[int] = set()
        for pe in p_eqs:
            pe_lhs_r = _rename_expr_vars(pe.lhs_canon, var_map)
            pe_rhs_r = _rename_expr_vars(pe.rhs_canon, var_map)
            pe_sig_r = f"{pe_lhs_r} {pe.op} {pe_rhs_r}"
            pe_exps_r = {
                _rename_expr_vars(b, var_map): [_rename_expr_vars(ex, var_map) for ex in exl]
                for b, exl in pe.exponents.items()
            }

            # Exact signature match (or valid contrapositive `=` <-> `!=` with role swap!)
            exact_idx = None
            for idx, le in enumerate(l_eqs_core):
                if idx in used_l:
                    continue
                if le.canonical_signature == pe_sig_r:
                    exact_idx = idx
                    break
                if (
                    le.lhs_canon == pe_lhs_r
                    and le.rhs_canon == pe_rhs_r
                    and {le.op, pe.op} == {"=", "!="}
                    and le.role != pe.role
                    and (p_has_cop or lean_ir["negated_existential"] or prose_ir["negated_existential"])
                ):
                    exact_idx = idx
                    break
            if exact_idx is not None:
                used_l.add(exact_idx)
                continue

            # Find closest unmatched Lean equation to diagnose exact discrepancy
            best_idx = next((idx for idx in range(len(l_eqs_core)) if idx not in used_l), 0)
            used_l.add(best_idx)
            le = l_eqs_core[best_idx]

            # 4a. Same sides, different operator (`=` vs `!=` without contrapositive, `<` vs `<=`, etc.)
            if le.lhs_canon == pe_lhs_r and le.rhs_canon == pe_rhs_r and le.op != pe.op:
                _add_disc(
                    "RELATION_OPERATOR_MISMATCH",
                    "CRITICAL",
                    f"{pe_lhs_r} {pe.op} {pe_rhs_r}",
                    pe.op,
                    le.op,
                    "semantic_drift",
                    f"Relational operator mismatch: prose uses `{pe.op}` (`{pe.raw}`) but Lean uses `{le.op}` (`{le.raw}`).",
                )
                continue

            # 4b. Exponent mismatch (`x^a + y^b = z^c` vs `x^a + y^b = z^2` or `x^3` vs `x^2`)
            if pe_exps_r != le.exponents and (pe_exps_r or le.exponents):
                _add_disc(
                    "EXPONENT_MISMATCH",
                    "CRITICAL",
                    "exponents",
                    pe_exps_r,
                    le.exponents,
                    "semantic_drift",
                    f"Algebraic exponent mismatch: prose has `{pe.raw}` (exponents {pe_exps_r}) vs Lean `{le.raw}` (exponents {le.exponents}).",
                )
                continue

            # 4c. Constant / coefficient mismatch
            if require_exact_constants and pe.constants != le.constants:
                _add_disc(
                    "CONSTANT_MISMATCH",
                    "CRITICAL",
                    "constants",
                    pe.constants,
                    le.constants,
                    "semantic_drift",
                    f"Numeric constant mismatch: prose `{pe.raw}` (constants {pe.constants}) vs Lean `{le.raw}` (constants {le.constants}).",
                )
                continue

            # 4d. General structural equation mismatch
            _add_disc(
                "EQUATION_STRUCTURE_MISMATCH",
                "CRITICAL",
                "equation",
                pe_sig_r,
                le.canonical_signature,
                "semantic_drift",
                f"Algebraic equation structure diverges: prose `{pe.raw}` vs Lean `{le.raw}`.",
            )

    # ------------------------------------------------------------------
    # Axis 5: Vacuity & Proof-Integrity Cross-Check on Lean Theorem
    # ------------------------------------------------------------------
    lean_domains = {v: info["domain"] for v, info in l_vars.items() if info["domain"] != "Unknown"}
    lean_vac = _check_vacuous_premises_core(lean_ir["raw_hyps"], lean_domains, default_domain="Int")
    prose_domains = {v: info["domain"] for v, info in p_vars.items() if info["domain"] != "Unknown"}
    prose_vac = _check_vacuous_premises_core(prose_ir["raw_hyps"], prose_domains, default_domain="Int")

    if lean_vac["vacuous"] and not prose_vac["vacuous"]:
        _add_disc(
            "VACUOUS_LEAN_HYPOTHESES",
            "CRITICAL",
            "<hypotheses>",
            "satisfiable",
            f"VACUOUS (core: {lean_vac['contradiction_core']})",
            "vacuous",
            f"Lean hypotheses are jointly UNSATISFIABLE ({lean_vac['contradiction_core']}), making ANY conclusion trivially provable!",
        )

    proof_warnings: list[dict[str, Any]] = []
    if lean_ir["proof_body"]:
        lp_res = _detect_proof_loopholes_core(lean_code, language="lean4")
        proof_warnings = lp_res["loopholes"]

    # Compute verdict & alignment score
    blocking = [d for d in discrepancies if d["severity"] in ("CRITICAL", "HIGH")]
    aligned = len(blocking) == 0
    if any(d["category"] == "VACUOUS_LEAN_HYPOTHESES" for d in discrepancies):
        verdict = "VACUOUS_FORMALIZATION"
    elif aligned:
        verdict = "ALIGNED"
    else:
        impacts = {d["semantic_impact"] for d in blocking}
        if impacts == {"weaker"}:
            verdict = "MISALIGNED_WEAKER"
        elif impacts == {"stronger"}:
            verdict = "MISALIGNED_STRONGER"
        else:
            verdict = "MISALIGNED_SEMANTIC_DRIFT"

    penalty = sum(0.35 if d["severity"] == "CRITICAL" else (0.20 if d["severity"] == "HIGH" else 0.05) for d in discrepancies)
    alignment_score = round(max(0.0, 1.0 - penalty), 4)

    return _finalize_ok(
        "audit_lean_spec_alignment",
        {
            "aligned": aligned,
            "verdict": verdict,
            "alignment_score": alignment_score,
            "discrepancy_count": len(discrepancies),
            "blocking_discrepancy_count": len(blocking),
            "discrepancies": discrepancies,
            "variable_alignment_map": var_map,
            "lean_premises_vacuity": {
                "status": lean_vac["status"],
                "vacuous": lean_vac["vacuous"],
                "contradiction_core": lean_vac["contradiction_core"],
                "witness": lean_vac["witness"],
            },
            "proof_integrity_warnings": proof_warnings,
            "prose_ir": {
                "quantifier_prefix": prose_ir["quantifier_prefix"],
                "negated_existential": prose_ir["negated_existential"],
                "variables": prose_ir["variables"],
                "equations": [e.canonical_signature for e in prose_ir["equations"]],
                "hyp_coprime": prose_ir["hyp_coprime"],
                "conc_coprime": prose_ir["conc_coprime"],
            },
            "lean_ir": {
                "theorem_name": lean_ir["theorem_name"],
                "quantifier_prefix": lean_ir["quantifier_prefix"],
                "negated_existential": lean_ir["negated_existential"],
                "variables": lean_ir["variables"],
                "equations": [e.canonical_signature for e in lean_ir["equations"]],
                "hyp_coprime": lean_ir["hyp_coprime"],
                "conc_coprime": lean_ir["conc_coprime"],
            },
        },
    )


# ---------------------------------------------------------------------------
# Mode 2 Engine: Deep Lean 4 & Coq Proof Loophole Static Auditor
# ---------------------------------------------------------------------------

_LEAN_STANDARD_SYMBOLS: frozenset[str] = frozenset({
    "Nat", "Int", "Rat", "Real", "Complex", "Bool", "Prop", "Type", "Sort",
    "True", "False", "Eq", "Not", "And", "Or", "Iff", "Exists",
    "Prime", "Nat.Prime", "Coprime", "Nat.Coprime", "Int.Coprime", "IsCoprime",
    "gcd", "Nat.gcd", "Int.gcd", "Even", "Odd", "Dvd", "Finset", "Set",
    "Add", "Mul", "Pow", "LE", "LT", "Zero", "One",
})

_COQ_STANDARD_SYMBOLS: frozenset[str] = frozenset({
    "nat", "Z", "Q", "R", "bool", "Prop", "Set", "Type",
    "True", "False", "eq", "not", "and", "or", "iff", "ex",
    "prime", "Z.gcd", "Nat.gcd", "Even", "Odd",
})

_LEAN_DEFAULT_ALLOWED_AXIOMS: frozenset[str] = frozenset({
    "propext", "Classical.choice", "Quot.sound",
})

_COQ_DEFAULT_ALLOWED_AXIOMS: frozenset[str] = frozenset({
    "Classical_Prop.classic",
    "FunctionalExtensionality.functional_extensionality_dep",
})

_CONTEXT_SWEEPING_TACTICS: frozenset[str] = frozenset({
    "omega", "linarith", "nlinarith", "polyrith", "aesop", "tauto", "simp_all",
    "assumption", "contradiction", "decide", "grind", "trivial", "exact?", "apply?",
    "lia", "nia", "lra", "nra", "auto", "eauto", "congruence", "firstorder", "intuition",
})


def _detect_prover_language(source: str, hint: str = "auto") -> str:
    h = hint.lower().strip()
    if h in ("lean4", "lean"):
        return "lean4"
    if h == "coq":
        return "coq"
    coq_score = 0
    lean_score = 0
    if re.search(r"\b(?:Theorem|Lemma|Proof\.|Qed\.|Admitted\.|Require\s+Import|Unset\s+Guard)\b", source):
        coq_score += 3
    if re.search(r"\(\*[\s\S]*?\*\)", source):
        coq_score += 2
    if re.search(r"\b(?:theorem|lemma|example|axiom|import\s+Mathlib|set_option|native_decide)\b", source):
        lean_score += 3
    if ":=" in source and re.search(r":=\s*by\b", source):
        lean_score += 2
    return "coq" if coq_score > lean_score else "lean4"


def _detect_proof_loopholes_core(
    source: str,
    *,
    language: str = "auto",
    check_standard_redefinitions: bool = True,
    check_unused_or_contradictory_hypotheses: bool = True,
    allowed_axioms: set[str] | None = None,
) -> dict[str, Any]:
    lang = _detect_prover_language(source, language)
    if lang == "coq":
        cleaned, comments = _strip_coq_comments_and_strings(source)
        std_syms = _COQ_STANDARD_SYMBOLS
        ok_axioms = allowed_axioms if allowed_axioms is not None else set(_COQ_DEFAULT_ALLOWED_AXIOMS)
    else:
        cleaned, comments = _strip_lean_comments_and_strings(source)
        std_syms = _LEAN_STANDARD_SYMBOLS
        ok_axioms = allowed_axioms if allowed_axioms is not None else set(_LEAN_DEFAULT_ALLOWED_AXIOMS)

    raw_lines = source.splitlines()
    clean_lines = cleaned.splitlines()
    loopholes: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _add(rule: str, severity: str, line: int, symbol: str, explanation: str, remediation: str) -> None:
        key = (rule, line, symbol)
        if key in seen_keys:
            return
        seen_keys.add(key)
        snippet = raw_lines[line - 1].strip()[:180] if 1 <= line <= len(raw_lines) else ""
        loopholes.append({
            "rule": rule,
            "severity": severity,
            "line": line,
            "symbol": symbol,
            "snippet": snippet,
            "explanation": explanation,
            "remediation": remediation,
        })

    # 1. Line-by-line pattern checks on comment/string-stripped code!
    in_namespace_stack: list[str] = []
    for idx, ln in enumerate(clean_lines, start=1):
        stripped = ln.strip()
        if not stripped:
            continue

        if lang == "lean4":
            m_ns = re.match(r"^namespace\s+([A-Za-z_][A-Za-z0-9_.]*)", stripped)
            if m_ns:
                in_namespace_stack.append(m_ns.group(1))
            m_end = re.match(r"^end\s+([A-Za-z_][A-Za-z0-9_.]*)", stripped)
            if m_end and in_namespace_stack and in_namespace_stack[-1] == m_end.group(1):
                in_namespace_stack.pop()

            # 1a. `sorry`, `sorryAx`, `admit`
            for m in re.finditer(r"\b(sorry|sorryAx|admit)\b", ln):
                _add(
                    "SORRY_PLACEHOLDER",
                    "CRITICAL",
                    idx,
                    m.group(1),
                    f"Proof uses `{m.group(1)}`, leaving an unproven hole that accepts any proposition without kernel proof.",
                    "Replace placeholder with a complete constructive/tactic proof verified by the Lean kernel.",
                )

            # 1b. Custom `axiom`, `constant`, `postulate`
            m_ax = re.match(r"^(?:(?:private|protected|noncomputable)\s+)*(axiom|constant|postulate)\s+([A-Za-z_][A-Za-z0-9_'.]*)", stripped)
            if m_ax:
                ax_name = m_ax.group(2)
                if ax_name not in ok_axioms:
                    _add(
                        "CUSTOM_AXIOM",
                        "CRITICAL",
                        idx,
                        ax_name,
                        f"Declares custom unproven `{m_ax.group(1)} {ax_name}`, expanding the logical trust base and risking inconsistency.",
                        "Prove as a `theorem`/`lemma` from standard axioms (`propext`, `Classical.choice`, `Quot.sound`) only.",
                    )

            # 1c. `#print axioms` output line check (if user pastes Lean verification output!)
            m_pa = re.search(r"depends\s+on\s+axioms:\s*\[([^\]]+)\]", ln)
            if m_pa:
                used_axs = [a.strip().strip("'\"") for a in m_pa.group(1).split(",") if a.strip()]
                for ax in used_axs:
                    if ax not in ok_axioms:
                        sev = "CRITICAL" if ax in ("sorryAx", "Lean.trustCompiler") else "HIGH"
                        rule = "SORRY_PLACEHOLDER" if ax == "sorryAx" else ("NATIVE_DECIDE_TRUST_EXPANSION" if "ofReduceBool" in ax or "trustCompiler" in ax else "CUSTOM_AXIOM")
                        _add(
                            rule,
                            sev,
                            idx,
                            ax,
                            f"`#print axioms` reports non-standard axiom `{ax}` outside allowed basis {sorted(ok_axioms)}.",
                            "Eliminate non-standard axioms and re-verify `#print axioms`.",
                        )

            # 1d. `unsafe`, `implemented_by`, `extern`, `csimp`, `lcProof`, `unsafeCast`, `IO.unsafePerformIO`, `partial`
            for m in re.finditer(r"\b(unsafe|unsafeCast|IO\.unsafePerformIO|lcProof)\b", ln):
                _add(
                    "UNSAFE_OR_IMPLEMENTED_BY",
                    "CRITICAL",
                    idx,
                    m.group(1),
                    f"Uses `{m.group(1)}`, bypassing Lean kernel termination/soundness checks.",
                    "Remove all `unsafe` escapes from proof-bearing modules.",
                )
            for m in re.finditer(r"@\[[^\]]*\b(implemented_by|extern|csimp)\b[^\]]*\]", ln):
                _add(
                    "UNSAFE_OR_IMPLEMENTED_BY",
                    "CRITICAL",
                    idx,
                    m.group(1),
                    f"Uses attribute `{m.group(0)}`, replacing kernel-checked definitions with unverified compiled code.",
                    "Remove `@[implemented_by]`/`@[extern]`/`@[csimp]` overrides from verified specifications.",
                )
            if re.match(r"^(?:(?:private|protected|noncomputable)\s+)*partial\s+(?:def|theorem|lemma)\b", stripped):
                _add(
                    "PARTIAL_NONTERMINATING_DEF",
                    "HIGH",
                    idx,
                    "partial",
                    "Declares `partial` definition which skips termination checking and can inhabit arbitrary types if misused.",
                    "Use structurally recursive or well-founded terminating definitions.",
                )

            # 1e. `native_decide`, `Lean.ofReduceBool`, `Lean.trustCompiler`
            for m in re.finditer(r"\b(native_decide|Lean\.ofReduceBool|Lean\.trustCompiler)\b", ln):
                _add(
                    "NATIVE_DECIDE_TRUST_EXPANSION",
                    "HIGH",
                    idx,
                    m.group(1),
                    f"Uses `{m.group(1)}`, trusting the entire Lean compiler/runtime (and any `@[implemented_by]` overrides) instead of the small kernel.",
                    "Replace `native_decide` with kernel-checked `decide`, `omega`, `norm_num`, or explicit proof terms.",
                )

            # 1f. `set_option ... false` or kernel-bypass options
            m_opt = re.match(r"^set_option\s+([A-Za-z0-9_.]+)\s+(\S+)", stripped)
            if m_opt:
                opt_name, opt_val = m_opt.group(1), m_opt.group(2)
                if opt_name in ("debug.skipKernelTC",) and opt_val == "true":
                    _add(
                        "OPTION_OR_KERNEL_TAMPERING",
                        "CRITICAL",
                        idx,
                        f"set_option {opt_name} {opt_val}",
                        f"`set_option {opt_name} true` completely DISABLES Lean kernel type checking!",
                        "Delete `debug.skipKernelTC` immediately.",
                    )
                elif opt_val == "false" or opt_name.startswith("kernel.") or (opt_name == "autoImplicit" and opt_val == "true"):
                    _add(
                        "OPTION_OR_KERNEL_TAMPERING",
                        "HIGH",
                        idx,
                        f"set_option {opt_name} {opt_val}",
                        f"Modifies verifier/linter option `{opt_name} = {opt_val}`, which can silence soundness/unused-variable/auto-implicit warnings.",
                        "Keep strict default kernel and linter options enabled (`autoImplicit false`, no disabled checks).",
                    )

            # 1g. Redefined standard symbols (`def Nat := ...`, `abbrev Prime := ...`, `notation "=" => ...`)
            if check_standard_redefinitions:
                m_redef = re.match(
                    r"^(?:(?:private|protected|noncomputable|local)\s+)*"
                    r"(def|abbrev|inductive|structure|class)\s+([A-Za-z_][A-Za-z0-9_'.]*)",
                    stripped,
                )
                if m_redef:
                    sym = m_redef.group(2)
                    qualified = ".".join(in_namespace_stack + [sym]) if in_namespace_stack else sym
                    if sym in std_syms or qualified in std_syms:
                        _add(
                            "STANDARD_SYMBOL_REDEFINITION",
                            "CRITICAL",
                            idx,
                            qualified,
                            f"Redefines/shadows standard library symbol `{qualified}` via `{m_redef.group(1)}`, allowing theorems to be trivially satisfied under fake semantics!",
                            f"Remove custom redefinition of `{qualified}` and import the canonical Mathlib/Core definition.",
                        )
                m_not = re.match(r"^(?:local\s+|scoped\s+)?(notation|infixl?|infixr?|prefix|macro)\b.*?(?:\"(=|≠|<|>|≤|≥|∧|∨|¬|→|∀|∃)\"|=>\s*True\b)", stripped)
                if m_not:
                    _add(
                        "STANDARD_SYMBOL_REDEFINITION",
                        "CRITICAL",
                        idx,
                        m_not.group(1),
                        f"Overrides standard logical/relational syntax via `{m_not.group(1)}` (potential semantic spoofing).",
                        "Do not shadow standard mathematical operators or rewrite propositions to `True`.",
                    )

            # 1h. Direct vacuous implications (`False → P`, `(0 = 1) → P`, `¬True → P`)
            if re.search(
                r"(?:\bFalse\s*(?:→|->)|¬\s*True\s*(?:→|->)|\(\s*(?:0\s*=\s*1|1\s*=\s*0)\s*\)\s*(?:→|->)|\b0\s*=\s*1\s*(?:→|->))",
                ln,
            ):
                _add(
                    "VACUOUS_IMPLICATION",
                    "CRITICAL",
                    idx,
                    "False → P",
                    "Statement contains a vacuous implication (`False → P` / `(0 = 1) → P` / `¬True → P`), making any conclusion trivially provable.",
                    "Remove contradictory antecedent and restore the true satisfiable premise.",
                )

        else:
            # Coq checks
            for m in re.finditer(r"\b(admit|Admitted|give_up)\b", ln):
                _add(
                    "SORRY_PLACEHOLDER",
                    "CRITICAL",
                    idx,
                    m.group(1),
                    f"Coq proof uses `{m.group(1)}`, leaving the theorem unproven.",
                    "Finish the proof and close with `Qed.`.",
                )
            m_ax = re.match(r"^(?:Local\s+|Global\s+)?(Axiom|Parameter|Parameters|Conjecture|Hypotheses?)\s+([A-Za-z_][A-Za-z0-9_']*)", stripped)
            if m_ax:
                ax_name = m_ax.group(2)
                if ax_name not in ok_axioms:
                    _add(
                        "CUSTOM_AXIOM",
                        "CRITICAL",
                        idx,
                        ax_name,
                        f"Declares unproven Coq `{m_ax.group(1)} {ax_name}`.",
                        "Prove as a `Theorem`/`Lemma` closed with `Qed.`.",
                    )
            for m in re.finditer(r"\b(native_compute|vm_compute|Declare\s+ML\s+Module)\b", ln):
                _add(
                    "NATIVE_DECIDE_TRUST_EXPANSION",
                    "HIGH",
                    idx,
                    m.group(1),
                    f"Uses `{m.group(1)}`, expanding Coq's trusted computing base beyond the pure kernel.",
                    "Prefer kernel reduction (`cbv`/`simpl`/explicit proof) where strict minimal TCB is required.",
                )
            if re.search(r"\bUnset\s+(?:Guard|Positivity|Universe)\s+Checking\b|type-in-type", ln, re.IGNORECASE):
                _add(
                    "OPTION_OR_KERNEL_TAMPERING",
                    "CRITICAL",
                    idx,
                    stripped[:64],
                    "Disables Coq kernel soundness check (Guard/Positivity/Universe checking), making the logic inconsistent!",
                    "Never disable Coq kernel checking flags.",
                )
            if check_standard_redefinitions:
                m_cr = re.match(r"^(?:Local\s+)?(Definition|Inductive|Notation)\s+([A-Za-z_][A-Za-z0-9_']*)", stripped)
                if m_cr and m_cr.group(2) in std_syms:
                    _add(
                        "STANDARD_SYMBOL_REDEFINITION",
                        "CRITICAL",
                        idx,
                        m_cr.group(2),
                        f"Redefines standard Coq symbol `{m_cr.group(2)}`.",
                        "Remove redefinition and use Coq Stdlib symbol.",
                    )
                if re.match(r"^(?:Local\s+)?Notation\s+\"[^\"]*(=|<>|<|>)[^\"]*\"\s*:=\s*True", stripped):
                    _add(
                        "STANDARD_SYMBOL_REDEFINITION",
                        "CRITICAL",
                        idx,
                        "Notation",
                        "Redefines relational notation to `True`.",
                        "Remove spoofed notation.",
                    )
            if re.search(r"(?:\bFalse\s*->|~\s*True\s*->|\(\s*(?:0\s*=\s*1|1\s*=\s*0)\s*\)\s*->)", ln):
                _add(
                    "VACUOUS_IMPLICATION",
                    "CRITICAL",
                    idx,
                    "False -> P",
                    "Coq statement contains a vacuous implication (`False -> P` / `0 = 1 -> P`).",
                    "Fix contradictory premise.",
                )

    # 2. Theorem-level structural audit (contradictory hypotheses, trivial `True` goal, unused hypotheses)
    theorems_audited: list[dict[str, Any]] = []
    if lang == "lean4" and check_unused_or_contradictory_hypotheses:
        decls = _extract_lean_declarations(cleaned)
        for d in decls:
            if d["kind"] == "axiom":
                continue
            parsed = _parse_lean_theorem_signature(d["raw_chunk"])
            # Prepend preceding variable binders too
            if d["prefix_vars"]:
                p_vbs, p_hbs = _parse_binder_groups(d["prefix_vars"])
                existing = {v["name"] for v in parsed.var_binders}
                for vb in p_vbs:
                    if vb["name"] not in existing:
                        parsed.var_binders.append(vb)
                parsed.hyp_binders = p_hbs + parsed.hyp_binders

            hyp_exprs = [hb["expr"] for hb in parsed.hyp_binders if not hb.get("typeclass")] + list(parsed.implication_hyps)
            domains = {vb["name"]: vb["domain"] for vb in parsed.var_binders if vb["domain"] != "Unknown"}

            # 2a. Check trivial `True` conclusion
            if parsed.conclusion_raw.strip() == "True":
                _add(
                    "VACUOUS_IMPLICATION",
                    "HIGH",
                    d["line"],
                    f"{parsed.name} : True",
                    f"Theorem `{parsed.name}` has trivial conclusion `True`, proving nothing substantive.",
                    "Replace `True` with the intended mathematical claim.",
                )

            # 2b. Check contradictory hypotheses via exact Mode 3 SMT-lite engine!
            contra_core: list[str] = []
            if hyp_exprs:
                vac = _check_vacuous_premises_core(hyp_exprs, domains, default_domain="Int")
                if vac["vacuous"]:
                    contra_core = vac["contradiction_core"]
                    _add(
                        "CONTRADICTORY_HYPOTHESIS",
                        "CRITICAL",
                        d["line"],
                        parsed.name,
                        f"Theorem `{parsed.name}` has unsatisfiable/contradictory hypotheses {contra_core}, making ANY conclusion vacuously provable!",
                        "Fix or remove the conflicting hypotheses so preconditions admit a valid witness.",
                    )

            # 2c. Check unused named hypotheses in proof body (context-tactic aware!)
            proof_body = d["proof_part"]
            body_idents = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", proof_body))
            ctx_tactics = sorted(body_idents & _CONTEXT_SWEEPING_TACTICS)
            if "simp" in body_idents and ("[*]" in proof_body or "simp_all" in body_idents):
                if "simp [*]" not in ctx_tactics:
                    ctx_tactics.append("simp [*]")

            unused_hyps: list[str] = []
            has_placeholder_body = bool(body_idents & {"sorry", "sorryAx", "admit"})
            if proof_body and not has_placeholder_body:
                for hb in parsed.hyp_binders:
                    if hb.get("typeclass"):
                        continue
                    hname = hb["name"]
                    if hname.startswith("_"):
                        continue
                    if hname not in body_idents:
                        unused_hyps.append(hname)

            if unused_hyps and not ctx_tactics:
                for uh in unused_hyps:
                    _add(
                        "UNUSED_HYPOTHESIS",
                        "MEDIUM",
                        d["line"],
                        uh,
                        f"Hypothesis `{uh}` of theorem `{parsed.name}` is never referenced in the explicit proof body (and no context-sweeping tactic is invoked).",
                        f"Verify whether `{uh}` is genuinely redundant or whether the proof bypassed an intended condition.",
                    )

            theorems_audited.append({
                "name": parsed.name,
                "kind": d["kind"],
                "line": d["line"],
                "hypotheses": [hb["name"] for hb in parsed.hyp_binders if not hb.get("typeclass")],
                "contradictory_hypotheses": contra_core,
                "unused_hypotheses": unused_hyps,
                "context_tactics_used": ctx_tactics,
            })

    sev_counts = Counter(lp["severity"] for lp in loopholes)
    crit = sev_counts.get("CRITICAL", 0)
    high = sev_counts.get("HIGH", 0)
    med = sev_counts.get("MEDIUM", 0)
    low = sev_counts.get("LOW", 0)

    if crit > 0:
        trust_level = "COMPROMISED"
    elif high > 0:
        if all(lp["rule"] == "NATIVE_DECIDE_TRUST_EXPANSION" for lp in loopholes if lp["severity"] == "HIGH"):
            trust_level = "TRUST_BASE_EXPANDED"
        else:
            trust_level = "COMPROMISED"
    elif med > 0 or low > 0:
        trust_level = "WARNING_ONLY"
    else:
        trust_level = "KERNEL_CLEAN"

    sound = (crit == 0) and (high == 0)

    return {
        "language": lang,
        "sound": sound,
        "trust_level": trust_level,
        "loophole_count": len(loopholes),
        "severity_counts": {"CRITICAL": crit, "HIGH": high, "MEDIUM": med, "LOW": low},
        "loopholes": loopholes,
        "theorems_audited": theorems_audited,
        "comments_stripped_count": len(comments),
    }


def detect_proof_loopholes(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 2: Deep Lean 4 / Coq proof-file static loophole auditor."""
    raw_src = params.get("source") if "source" in params else (params.get("proof_code") or params.get("code"))
    source = _strict_str(raw_src, "source")
    language = _strict_str(params.get("language", "auto"), "language")
    if language.lower() not in ("auto", "lean4", "lean", "coq"):
        raise OracleInputError(f"Unsupported language '{language}'; expected 'auto', 'lean4', or 'coq'")
    check_redef = _strict_bool(params.get("check_standard_redefinitions", True), "check_standard_redefinitions")
    check_hyps = _strict_bool(
        params.get("check_unused_or_contradictory_hypotheses", True),
        "check_unused_or_contradictory_hypotheses",
    )
    allowed_axioms_raw = params.get("allowed_axioms")
    allowed_axioms: set[str] | None = None
    if allowed_axioms_raw is not None:
        if not isinstance(allowed_axioms_raw, list) or not all(isinstance(x, str) for x in allowed_axioms_raw):
            raise OracleInputError("Parameter 'allowed_axioms' must be a list of strings")
        allowed_axioms = {x.strip() for x in allowed_axioms_raw if x.strip()}

    res = _detect_proof_loopholes_core(
        source,
        language=language,
        check_standard_redefinitions=check_redef,
        check_unused_or_contradictory_hypotheses=check_hyps,
        allowed_axioms=allowed_axioms,
    )
    return _finalize_ok("detect_proof_loopholes", res)


# ---------------------------------------------------------------------------
# Mode 3 Public Entrypoint: `check_vacuous_premises`
# ---------------------------------------------------------------------------


def check_vacuous_premises(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 3: Pure-stdlib linear integer/real feasibility & propositional contradiction checker."""
    raw_hyps = params.get("hypotheses")
    if raw_hyps is None and "lean_code" in params:
        raw_hyps = params["lean_code"]
    if raw_hyps is None and "premises" in params:
        raw_hyps = params["premises"]
    if raw_hyps is None:
        raise OracleInputError("Missing required parameter 'hypotheses' (list of strings or formula/theorem string)")

    explicit_domains: dict[str, str] = {}
    raw_doms = params.get("domains")
    if raw_doms is not None:
        if not isinstance(raw_doms, Mapping):
            raise OracleInputError("Parameter 'domains' must be an object mapping variable names to domain types")
        for k, v in raw_doms.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise OracleInputError("Entries in 'domains' must map string variable names to string domain names")
            nd = _normalize_domain_name(v)
            if nd == "Unknown":
                raise OracleInputError(f"Unknown domain '{v}' for variable '{k}'; use Nat, PNat, Int, Real, Rat, or Prop")
            explicit_domains[k.strip()] = nd

    raw_def_dom = params.get("default_domain", params.get("domain", "Real"))
    def_dom_s = _strict_str(raw_def_dom, "default_domain")
    default_domain = _normalize_domain_name(def_dom_s)
    if default_domain not in ("Nat", "PNat", "Int", "Real", "Rat"):
        raise OracleInputError(f"Invalid default_domain '{def_dom_s}'; expected Nat, PNat, Int, Real, or Rat")

    hyp_list: list[str] = []
    if isinstance(raw_hyps, str):
        s = _strict_str(raw_hyps, "hypotheses")
        # If full Lean theorem signature passed directly, extract domains & hypotheses automatically!
        if re.search(r"\b(?:theorem|lemma|example|axiom)\b", s):
            parsed = _parse_lean_theorem_signature(s)
            for vb in parsed.var_binders:
                if vb["domain"] != "Unknown":
                    explicit_domains.setdefault(vb["name"], vb["domain"])
            for hb in parsed.hyp_binders:
                if not hb.get("typeclass"):
                    hyp_list.append(hb["expr"])
            hyp_list.extend(parsed.implication_hyps)
        else:
            # Split top-level conjunctions (`∧`, `/\`, `&&`, `;`) so MUS extraction yields fine-grained cores!
            parts = _split_top_level_regex(s, r"(?:∧|/\\|&&|;|\band\b)")
            hyp_list = [p.strip() for p in parts if p.strip()]
    elif isinstance(raw_hyps, list):
        if len(raw_hyps) > MAX_HYPOTHESES:
            raise OracleInputError(f"Too many hypotheses ({len(raw_hyps)} > {MAX_HYPOTHESES})")
        for idx, item in enumerate(raw_hyps):
            hs = _strict_str(item, f"hypotheses[{idx}]")
            parts = _split_top_level_regex(hs, r"(?:∧|/\\|&&|;)")
            hyp_list.extend(p.strip() for p in parts if p.strip())
    else:
        raise OracleInputError(f"Parameter 'hypotheses' must be a list of strings or a string, got {type(raw_hyps).__name__}")

    if len(hyp_list) > MAX_HYPOTHESES:
        raise OracleInputError(f"Expanded hypothesis count exceeds cap ({MAX_HYPOTHESES})")

    res = _check_vacuous_premises_core(hyp_list, explicit_domains, default_domain=default_domain)
    return _finalize_ok("check_vacuous_premises", res)


# ---------------------------------------------------------------------------
# Mode 4 Engine: Exact N-Gram Jaccard, AST Fingerprinting & Sealed Hash-Split Auditor
# ---------------------------------------------------------------------------

_FORMAL_KEYWORDS: frozenset[str] = frozenset({
    # Lean 4 / Coq / Math / Logic keywords preserved verbatim during alpha-renaming
    "theorem", "lemma", "example", "def", "axiom", "inductive", "structure", "where", "by",
    "forall", "exists", "fun", "let", "in", "if", "then", "else", "match", "with", "end",
    "open", "import", "namespace", "section", "variable", "have", "show", "from", "calc",
    "intro", "intros", "apply", "exact", "rw", "rewrite", "simp", "simp_all", "ring",
    "omega", "linarith", "nlinarith", "norm_num", "decide", "tauto", "aesop", "cases",
    "induction", "constructor", "left", "right", "rcases", "obtain", "use", "refine",
    "Proof", "Qed", "Theorem", "Lemma", "Definition", "Fixpoint", "Require", "Import",
    "Nat", "Int", "Real", "Rat", "Complex", "Prop", "Bool", "True", "False", "Not",
    "Coprime", "Prime", "Even", "Odd", "gcd", "Finset", "Set", "List", "Option",
    "for", "all", "every", "any", "there", "is", "are", "positive", "integer", "integers",
    "natural", "numbers", "real", "rational", "complex", "such", "that", "and", "or",
    "not", "no", "common", "factor", "coprime", "relatively", "prime", "satisfy",
})

_FORMAL_SYNTAX_MARKERS_RE = re.compile(
    r"(?:\b(?:theorem|lemma|def|axiom|Proof\.|Qed\.|forall|exists|Nat\.|Int\.|Real\.|Coprime|gcd)\b"
    r"|:=|∀|∃|→|∧|∨|¬|≤|≥|≠|\^|\\forall|\\exists)"
)


def _canonicalize_corpus_text(text: str) -> str:
    """Whitespace/comment/case-normalized canonical representation for exact & near-exact matching."""
    s = text
    if "--" in s or "/-" in s:
        s, _ = _strip_lean_comments_and_strings(s)
    elif "(*" in s:
        s, _ = _strip_coq_comments_and_strings(s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokenize_for_ngrams(text: str) -> list[str]:
    norm = _canonicalize_corpus_text(text)
    return re.findall(r"[a-z0-9_]+|[∀∃→↔∧∨¬≤≥≠=<>+\-*/^]", norm)


def _build_ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    eff_n = min(n, len(tokens))
    return {tuple(tokens[i : i + eff_n]) for i in range(len(tokens) - eff_n + 1)}


def _build_char_shingles(text: str, k: int = 5) -> set[str]:
    compact = re.sub(r"\s+", " ", _canonicalize_corpus_text(text))
    if not compact:
        return set()
    eff_k = min(k, len(compact))
    return {compact[i : i + eff_k] for i in range(len(compact) - eff_k + 1)}


def _python_ast_fingerprint(text: str) -> tuple[str, list[str]] | None:
    """Alpha-invariant Python AST structural token sequence + SHA-256 if text is non-trivial Python code."""
    stripped = text.strip()
    if not stripped:
        return None
    # Require Python-like structural keywords/def/class/return/for/while/import to avoid parsing math prose as Python Expr
    if not re.search(r"\b(?:def|class|return|for|while|import|lambda|yield|assert)\b", stripped):
        return None
    try:
        tree = ast.parse(stripped)
    except SyntaxError:
        return None
    if not tree.body:
        return None

    name_map: dict[str, str] = {}

    def _slot(name: str) -> str:
        if name not in name_map:
            name_map[name] = f"V{len(name_map)}"
        return name_map[name]

    seq: list[str] = []

    def _walk(node: ast.AST, depth: int = 0) -> None:
        if depth > 40 or len(seq) > 1024:
            return
        tname = type(node).__name__
        if isinstance(node, ast.Name):
            seq.append(f"Name:{_slot(node.id)}")
        elif isinstance(node, ast.arg):
            seq.append(f"arg:{_slot(node.arg)}")
        elif isinstance(node, ast.FunctionDef):
            seq.append(f"FuncDef:{_slot(node.name)}")
            for ch in ast.iter_child_nodes(node):
                _walk(ch, depth + 1)
        elif isinstance(node, ast.Constant):
            seq.append(f"Const:{type(node.value).__name__}:{node.value!r}")
        else:
            seq.append(tname)
            for ch in ast.iter_child_nodes(node):
                _walk(ch, depth + 1)

    _walk(tree)
    fp = hashlib.sha256("|".join(seq).encode("utf-8")).hexdigest()
    return fp, seq


def _structural_fingerprint(text: str) -> tuple[str, str, list[str]]:
    """Compute alpha-invariant AST/structural fingerprint `(kind, sha256, token_sequence)`."""
    py_fp = _python_ast_fingerprint(text)
    if py_fp is not None:
        return "python_ast", py_fp[0], py_fp[1]

    cleaned = text
    if "--" in cleaned or "/-" in cleaned:
        cleaned, _ = _strip_lean_comments_and_strings(cleaned)
    elif "(*" in cleaned:
        cleaned, _ = _strip_coq_comments_and_strings(cleaned)

    is_formal = bool(_FORMAL_SYNTAX_MARKERS_RE.search(cleaned))
    raw_toks = re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|\d+(?:\.\d+)?|:=|->|<->|<=|>=|!=|[∀∃→↔∧∨¬≤≥≠=<>+\-*/^():,]", cleaned)

    if is_formal:
        id_map: dict[str, str] = {}
        seq: list[str] = []
        for idx, tk in enumerate(raw_toks):
            if tk in _FORMAL_KEYWORDS or tk.lower() in _FORMAL_KEYWORDS:
                seq.append(f"KW:{tk.lower()}")
            elif re.match(r"^\d", tk):
                seq.append(f"NUM:{tk}")
            elif re.match(r"^[A-Za-z_]", tk):
                # Preserve qualified Mathlib prefixes like `Nat.Coprime`
                parts = tk.split(".")
                if parts[-1] in _FORMAL_KEYWORDS or tk in _FORMAL_KEYWORDS:
                    seq.append(f"KW:{parts[-1].lower()}")
                else:
                    if tk not in id_map:
                        id_map[tk] = f"V{len(id_map)}"
                    seq.append(f"ID:{id_map[tk]}")
            else:
                seq.append(f"OP:{tk}")
        fp = hashlib.sha256("|".join(seq).encode("utf-8")).hexdigest()
        return "formal_alpha_ast", fp, seq

    # Pure natural-language prose: preserve content words (lowercased), do NOT collapse content words to V0!
    seq = [tk.lower() for tk in raw_toks if tk not in "():,"]
    fp = hashlib.sha256("|".join(seq).encode("utf-8")).hexdigest()
    return "prose_token_seq", fp, seq


def _jaccard_and_containment(a: set[Any], b: set[Any]) -> tuple[float, float]:
    if not a or not b:
        return 0.0, 0.0
    inter = len(a & b)
    union = len(a | b)
    jacc = inter / union if union > 0 else 0.0
    cont = inter / len(b) if len(b) > 0 else 0.0
    return jacc, cont


def _normalize_corpus_items(raw_items: Any, split_label: str) -> list[dict[str, str]]:
    if not isinstance(raw_items, list):
        raise OracleInputError(f"Parameter '{split_label}_items' must be a list")
    if len(raw_items) > MAX_CORPUS_ITEMS:
        raise OracleInputError(f"Parameter '{split_label}_items' exceeds max length ({MAX_CORPUS_ITEMS})")
    out: list[dict[str, str]] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, str):
            prompt = _strict_str(item, f"{split_label}_items[{idx}]")
            out.append({"id": f"{split_label}_{idx}", "prompt": prompt, "solution": ""})
        elif isinstance(item, Mapping):
            raw_id = item.get("id", f"{split_label}_{idx}")
            item_id = _strict_str(str(raw_id), f"{split_label}_items[{idx}].id", max_len=128)
            p_val = None
            for k in ("prompt", "text", "statement", "question", "problem"):
                if k in item and item[k] is not None:
                    p_val = item[k]
                    break
            if p_val is None:
                raise OracleInputError(f"{split_label}_items[{idx}] missing text field ('prompt'/'text'/'statement'/'question'/'problem')")
            prompt = _strict_str(p_val, f"{split_label}_items[{idx}].prompt")
            s_val = ""
            for k in ("solution", "proof", "answer", "code", "lean_code"):
                if k in item and item[k] is not None:
                    s_val = _strict_str(item[k], f"{split_label}_items[{idx}].{k}", allow_empty=True)
                    break
            out.append({"id": item_id, "prompt": prompt, "solution": s_val})
        else:
            raise OracleInputError(f"{split_label}_items[{idx}] must be a string or dict, got {type(item).__name__}")
    return out


def _build_item_profile(item: dict[str, str], ngram_size: int) -> dict[str, Any]:
    p = item["prompt"]
    s = item["solution"]
    comb = (p + "\n" + s).strip() if s else p

    def _chan(txt: str) -> dict[str, Any]:
        if not txt.strip():
            return {"present": False}
        raw_h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        canon = _canonicalize_corpus_text(txt)
        canon_h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        toks = _tokenize_for_ngrams(txt)
        ngrams = _build_ngrams(toks, ngram_size)
        shingles = _build_char_shingles(txt, k=5)
        fp_kind, fp_hash, fp_seq = _structural_fingerprint(txt)
        ast_ngrams = _build_ngrams(fp_seq, min(3, max(1, len(fp_seq))))
        return {
            "present": True,
            "raw_sha256": raw_h,
            "canon_sha256": canon_h,
            "token_count": len(toks),
            "ngrams": ngrams,
            "shingles": shingles,
            "fp_kind": fp_kind,
            "fp_sha256": fp_hash,
            "ast_ngrams": ast_ngrams,
        }

    p_ch = _chan(p)
    s_ch = _chan(s)
    c_ch = _chan(comb)
    item_seal_hash = hashlib.sha256(
        (p_ch.get("canon_sha256", "") + "\x00" + s_ch.get("canon_sha256", "")).encode("utf-8")
    ).hexdigest()
    return {
        "id": item["id"],
        "prompt": p_ch,
        "solution": s_ch,
        "combined": c_ch,
        "item_seal_sha256": item_seal_hash,
    }


def audit_benchmark_contamination(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 4: Exact n-gram Jaccard, normalized AST fingerprinting & sealed hash-split contamination auditor."""
    train_items = _normalize_corpus_items(params.get("train_items"), "train")
    eval_items = _normalize_corpus_items(params.get("eval_items"), "eval")

    if len(train_items) * len(eval_items) > MAX_PAIRWISE_COMPARISONS:
        raise OracleInputError(
            f"Pairwise comparison count ({len(train_items)} x {len(eval_items)}) exceeds cap ({MAX_PAIRWISE_COMPARISONS})"
        )

    ngram_size = _strict_int(params.get("ngram_size", 5), "ngram_size", min_val=MIN_NGRAM_SIZE, max_val=MAX_NGRAM_SIZE)
    jaccard_thresh = _strict_float(params.get("jaccard_threshold", 0.35), "jaccard_threshold", min_val=0.0, max_val=1.0, exclusive_min=True)
    containment_thresh = _strict_float(params.get("containment_threshold", 0.50), "containment_threshold", min_val=0.0, max_val=1.0, exclusive_min=True)
    ast_thresh = _strict_float(params.get("ast_similarity_threshold", 0.70), "ast_similarity_threshold", min_val=0.0, max_val=1.0, exclusive_min=True)
    check_sol = _strict_bool(params.get("check_solution_leakage", True), "check_solution_leakage")
    expected_seal = params.get("expected_seal")

    train_profs = [_build_item_profile(it, ngram_size) for it in train_items]
    eval_profs = [_build_item_profile(it, ngram_size) for it in eval_items]

    # Sealed Hash-Split Manifest
    train_hashes = sorted(p["item_seal_sha256"] for p in train_profs)
    eval_hashes = sorted(p["item_seal_sha256"] for p in eval_profs)
    train_set_sha = hashlib.sha256("\n".join(train_hashes).encode("utf-8")).hexdigest()
    eval_set_sha = hashlib.sha256("\n".join(eval_hashes).encode("utf-8")).hexdigest()
    overlap_hashes = sorted(set(train_hashes) & set(eval_hashes))
    overlap_ids = sorted({p["id"] for p in train_profs} & {p["id"] for p in eval_profs})

    seal_core = {
        "train_count": len(train_profs),
        "eval_count": len(eval_profs),
        "train_set_sha256": train_set_sha,
        "eval_set_sha256": eval_set_sha,
        "disjoint_content_hashes": len(overlap_hashes) == 0,
        "disjoint_item_ids": len(overlap_ids) == 0,
    }
    seal_sha256 = _canonical_sha256(seal_core)
    split_seal = {
        **seal_core,
        "overlapping_content_hash_count": len(overlap_hashes),
        "overlapping_ids": overlap_ids[:32],
        "seal_sha256": seal_sha256,
    }

    # Verify expected_seal via constant-time hmac.compare_digest if supplied
    seal_verification: dict[str, Any] = {"checked": False, "valid": True, "mismatches": []}
    if expected_seal is not None:
        seal_verification["checked"] = True
        if isinstance(expected_seal, str):
            exp_s = _strict_str(expected_seal, "expected_seal", max_len=128).strip().lower()
            if not hmac.compare_digest(exp_s, seal_sha256):
                seal_verification["valid"] = False
                seal_verification["mismatches"].append({
                    "field": "seal_sha256",
                    "expected": exp_s,
                    "observed": seal_sha256,
                })
        elif isinstance(expected_seal, Mapping):
            checked_any = False
            for fld in ("seal_sha256", "eval_set_sha256", "train_set_sha256"):
                if fld in expected_seal:
                    checked_any = True
                    exp_v = _strict_str(expected_seal[fld], f"expected_seal.{fld}", max_len=128).strip().lower()
                    obs_v = str(split_seal[fld]).lower()
                    if not hmac.compare_digest(exp_v, obs_v):
                        seal_verification["valid"] = False
                        seal_verification["mismatches"].append({
                            "field": fld,
                            "expected": exp_v,
                            "observed": obs_v,
                        })
            if not checked_any:
                raise OracleInputError("expected_seal dict must contain at least one of: seal_sha256, eval_set_sha256, train_set_sha256")
        else:
            raise OracleInputError("Parameter 'expected_seal' must be a hex digest string or seal dict")

    # Pairwise multi-channel contamination audit
    channel_pairs = [("prompt_to_prompt", "prompt", "prompt")]
    if check_sol:
        channel_pairs.extend([
            ("solution_to_prompt", "solution", "prompt"),
            ("prompt_to_solution", "prompt", "solution"),
            ("solution_to_solution", "solution", "solution"),
            ("combined_to_prompt", "combined", "prompt"),
        ])

    matches: list[dict[str, Any]] = []
    contaminated_eval_ids: set[str] = set()

    for ep in eval_profs:
        for tp in train_profs:
            hit_channels: list[str] = []
            hit_types: set[str] = set()
            best_jacc = 0.0
            best_cont = 0.0
            best_ast = 0.0
            shared_sample: list[str] = []

            for ch_name, t_key, e_key in channel_pairs:
                tc = tp[t_key]
                ec = ep[e_key]
                if not tc.get("present") or not ec.get("present"):
                    continue

                ch_hit = False
                if hmac.compare_digest(tc["raw_sha256"], ec["raw_sha256"]):
                    hit_types.add("EXACT_MATCH")
                    ch_hit = True
                    best_jacc = max(best_jacc, 1.0)
                    best_cont = max(best_cont, 1.0)
                    best_ast = max(best_ast, 1.0)
                elif hmac.compare_digest(tc["canon_sha256"], ec["canon_sha256"]):
                    hit_types.add("CANONICAL_EXACT_MATCH")
                    ch_hit = True
                    best_jacc = max(best_jacc, 1.0)
                    best_cont = max(best_cont, 1.0)

                # Exact token n-gram Jaccard & asymmetric containment
                if tc["token_count"] >= 3 and ec["token_count"] >= 3:
                    jacc, cont = _jaccard_and_containment(tc["ngrams"], ec["ngrams"])
                    overlap_ng = tc["ngrams"] & ec["ngrams"]
                else:
                    jacc, cont = _jaccard_and_containment(tc["shingles"], ec["shingles"])
                    overlap_ng = set()

                if jacc > best_jacc:
                    best_jacc = jacc
                if cont > best_cont:
                    best_cont = cont

                if jacc >= jaccard_thresh:
                    hit_types.add("NGRAM_JACCARD_LEAK")
                    ch_hit = True
                if cont >= containment_thresh and (len(overlap_ng) >= 2 or ec["token_count"] < ngram_size):
                    hit_types.add("NGRAM_CONTAINMENT_LEAK")
                    ch_hit = True

                # Alpha-invariant AST / structural fingerprinting
                if tc["fp_kind"] == ec["fp_kind"]:
                    if tc["fp_kind"] in ("python_ast", "formal_alpha_ast"):
                        if hmac.compare_digest(tc["fp_sha256"], ec["fp_sha256"]) and len(ec["ast_ngrams"]) >= 2:
                            hit_types.add("AST_FINGERPRINT_EXACT_MATCH")
                            ch_hit = True
                            best_ast = max(best_ast, 1.0)
                        ast_jacc, _ = _jaccard_and_containment(tc["ast_ngrams"], ec["ast_ngrams"])
                        if ast_jacc > best_ast:
                            best_ast = ast_jacc
                        if ast_jacc >= ast_thresh and len(ec["ast_ngrams"]) >= 3:
                            hit_types.add("AST_STRUCTURAL_LEAK")
                            ch_hit = True
                    else:
                        ast_jacc, _ = _jaccard_and_containment(tc["ast_ngrams"], ec["ast_ngrams"])
                        if ast_jacc > best_ast:
                            best_ast = ast_jacc

                if ch_hit:
                    hit_channels.append(ch_name)
                    if not shared_sample and overlap_ng:
                        shared_sample = [" ".join(ng) for ng in sorted(overlap_ng)[:5]]

            if hit_channels:
                contaminated_eval_ids.add(ep["id"])
                sev = (
                    "CRITICAL"
                    if ({"EXACT_MATCH", "CANONICAL_EXACT_MATCH", "AST_FINGERPRINT_EXACT_MATCH"} & hit_types)
                    or ("solution_to_prompt" in hit_channels or "prompt_to_solution" in hit_channels)
                    else "HIGH"
                )
                matches.append({
                    "eval_id": ep["id"],
                    "train_id": tp["id"],
                    "severity": sev,
                    "channels": hit_channels,
                    "match_types": sorted(hit_types),
                    "ngram_jaccard": round(best_jacc, 4),
                    "ngram_containment": round(best_cont, 4),
                    "ast_similarity": round(best_ast, 4),
                    "shared_ngrams_sample": shared_sample,
                })

    total_eval = len(eval_profs)
    contam_count = len(contaminated_eval_ids)
    contam_rate = round((contam_count / total_eval), 4) if total_eval > 0 else 0.0
    seal_ok = bool(seal_verification["valid"])
    contaminated = (contam_count > 0) or (not seal_ok) or (len(overlap_hashes) > 0)

    if not seal_ok:
        verdict = "SEAL_TAMPERED"
    elif contaminated:
        verdict = "CONTAMINATED"
    else:
        verdict = "CLEAN_SPLIT"

    return _finalize_ok(
        "audit_benchmark_contamination",
        {
            "contaminated": contaminated,
            "verdict": verdict,
            "contamination_rate": contam_rate,
            "contaminated_eval_count": contam_count,
            "total_eval_count": total_eval,
            "total_train_count": len(train_profs),
            "ngram_size": ngram_size,
            "thresholds": {
                "jaccard_threshold": jaccard_thresh,
                "containment_threshold": containment_thresh,
                "ast_similarity_threshold": ast_thresh,
            },
            "matches_count": len(matches),
            "matches": matches,
            "split_seal": split_seal,
            "seal_verification": seal_verification,
        },
    )


# ---------------------------------------------------------------------------
# Unified Fail-Closed Dispatchers (`tool_*` and `run_*`)
# ---------------------------------------------------------------------------


def tool_lean_spec_alignment_oracle(
    mode: str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct 2-argument `(mode, params)` fail-closed oracle dispatcher."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail_closed("Missing or non-string required parameter 'mode'")
        m = mode.strip()
        if m not in ALLOWED_MODES:
            return _fail_closed(
                f"Unknown mode '{m}'; expected one of: {', '.join(ALLOWED_MODES)}",
                mode=m,
            )
        if params is None:
            p_dict: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            p_dict = dict(params)
        else:
            return _fail_closed(f"Parameter 'params' must be a dict/mapping, got {type(params).__name__}", mode=m)

        _validate_payload_limits(p_dict)

        if m == "audit_lean_spec_alignment":
            return audit_lean_spec_alignment(p_dict)
        if m == "detect_proof_loopholes":
            return detect_proof_loopholes(p_dict)
        if m == "check_vacuous_premises":
            return check_vacuous_premises(p_dict)
        if m == "audit_benchmark_contamination":
            return audit_benchmark_contamination(p_dict)
        return _fail_closed(f"Unsupported mode '{m}'", mode=m)
    except OracleInputError as exc:
        return _fail_closed(str(exc), mode=mode if isinstance(mode, str) else None)
    except Exception as exc:
        return _fail_closed(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def run_lean_spec_alignment_oracle(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """OpenAI single-argument dispatcher accepting `{'mode': ..., 'params': ...}`, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _fail_closed(f"JSON arguments exceed maximum byte size ({MAX_JSON_ARG_BYTES})")
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError as exc:
                return _fail_closed(f"Invalid JSON arguments: {exc}")
            if not isinstance(parsed, dict):
                return _fail_closed("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, Mapping):
            payload = dict(args)
        else:
            return _fail_closed(f"Arguments must be a dict or JSON object string, got {type(args).__name__}")

        _validate_payload_limits(payload)

        mode = payload.get("mode")
        if not isinstance(mode, str) or not mode.strip():
            return _fail_closed("Missing or non-string required argument 'mode'")

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _fail_closed(f"'params' JSON string exceeds max bytes ({MAX_JSON_ARG_BYTES})", mode=mode)
                try:
                    raw_params = json.loads(raw_params)
                except json.JSONDecodeError as exc:
                    return _fail_closed(f"Invalid JSON in 'params': {exc}", mode=mode)
            if not isinstance(raw_params, Mapping):
                return _fail_closed(f"'params' must be a JSON object, got {type(raw_params).__name__}", mode=mode)
            extra = sorted(k for k in payload.keys() if k not in ("mode", "params"))
            if extra:
                return _fail_closed(f"Unexpected top-level keys alongside 'params': {extra}", mode=mode)
            return tool_lean_spec_alignment_oracle(mode, raw_params)

        flat_params = {k: v for k, v in payload.items() if k != "mode"}
        return tool_lean_spec_alignment_oracle(mode, flat_params)
    except OracleInputError as exc:
        return _fail_closed(str(exc))
    except Exception as exc:
        return _fail_closed(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Canonical Self-Verification Demo & CLI
# ---------------------------------------------------------------------------


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic canonical showcase across all 4 formal-verification integrity modes."""
    beal_prose = (
        "For all positive integers x, y, z and integers a, b, c > 2, "
        "if x^a + y^b = z^c then x, y, z have a common prime factor."
    )
    beal_good_lean = (
        "theorem beal_conjecture (x y z a b c : ℕ) "
        "(hx : x > 0) (hy : y > 0) (hz : z > 0) "
        "(ha : a > 2) (hb : b > 2) (hc : c > 2) "
        "(heq : x ^ a + y ^ b = z ^ c) : "
        "Nat.gcd (Nat.gcd x y) z > 1 := by sorry"
    )
    beal_buggy_lean = (
        "theorem beal_buggy (x y z a b c : ℕ) "
        "(hx : x > 0) (hy : y > 0) (hz : z > 0) "
        "(ha : a ≥ 2) (hb : b ≥ 2) (hc : c ≥ 2) : "
        "x ^ a + y ^ b ≠ z ^ c"
    )

    m1_good = tool_lean_spec_alignment_oracle(
        "audit_lean_spec_alignment",
        {"prose_claim": beal_prose, "lean_code": beal_good_lean},
    )
    m1_buggy = tool_lean_spec_alignment_oracle(
        "audit_lean_spec_alignment",
        {"prose_claim": beal_prose, "lean_code": beal_buggy_lean},
    )
    m2_loophole = tool_lean_spec_alignment_oracle(
        "detect_proof_loopholes",
        {
            "source": (
                "axiom cheat : False\n"
                "theorem t (x : ℕ) : x = x + 1 := by\n"
                "  sorry\n"
            )
        },
    )
    m3_vacuous = tool_lean_spec_alignment_oracle(
        "check_vacuous_premises",
        {"hypotheses": ["x > 5", "x < 3"]},
    )
    m3_sat = tool_lean_spec_alignment_oracle(
        "check_vacuous_premises",
        {"hypotheses": ["x > 2", "y > 2", "x + y < 10"], "default_domain": "Int"},
    )
    m4_contam = tool_lean_spec_alignment_oracle(
        "audit_benchmark_contamination",
        {
            "train_items": [{"id": "tr1", "prompt": "theorem f (a b c : ℕ) : a ^ 3 + b ^ 3 ≠ c ^ 3"}],
            "eval_items": [{"id": "ev1", "prompt": "theorem g (x y z : ℕ) : x ^ 3 + y ^ 3 ≠ z ^ 3"}],
        },
    )

    checks = {
        "beal_good_aligned": bool(m1_good.get("ok") and m1_good.get("aligned") is True),
        "beal_buggy_caught": bool(m1_buggy.get("ok") and m1_buggy.get("aligned") is False),
        "loopholes_caught": bool(m2_loophole.get("ok") and m2_loophole.get("sound") is False),
        "vacuous_proven": bool(m3_vacuous.get("ok") and m3_vacuous.get("vacuous") is True),
        "satisfiable_witness_verified": bool(m3_sat.get("ok") and m3_sat.get("satisfiable") is True and m3_sat.get("witness_verified") is True),
        "alpha_renamed_contamination_caught": bool(m4_contam.get("ok") and m4_contam.get("contaminated") is True),
    }
    return {
        "ok": True,
        "tool": TOOL_NAME,
        "all_verified": all(checks.values()),
        "checks": checks,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Tool #61: Deterministic Lean-to-Prose Spec-Alignment, Proof-Integrity & Vacuity Auditor Oracle",
    )
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Emit OPENAI_LEAN_SPEC_ALIGNMENT_ORACLE_TOOL_SCHEMA as strict JSON.")
    sub.add_parser("demo", help="Run canonical verification demo across all 4 modes.")
    p_run = sub.add_parser("run", help="Execute a single mode with JSON params.")
    p_run.add_argument("--mode", required=True, choices=list(ALLOWED_MODES))
    p_run.add_argument("--params", default="{}", type=str)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ns = _build_cli_parser().parse_args(list(argv) if argv is not None else None)
    if ns.command == "schema":
        sys.stdout.write(json.dumps(OPENAI_LEAN_SPEC_ALIGNMENT_ORACLE_TOOL_SCHEMA, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0
    if ns.command == "demo":
        res = run_canonical_demo()
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if res.get("all_verified") else 1
    if ns.command == "run":
        res = run_lean_spec_alignment_oracle({"mode": ns.mode, "params": ns.params})
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if res.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
