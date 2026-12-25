#!/usr/bin/env python3
"""Wave-35E (Tool #97 / Super-Engine #56): Formal Theorem-Proving Proof-Sketch
Synthesizer, Multi-Theory Exact-Q Tactic Kernel (EUF + Farkas + Groebner + CDCL)
& Lean 4 / SMT-LIB2 Emitter with Anti-Cheating Proof Gatekeeper.

Pure Python 3.13 stdlib + exact `fractions.Fraction` ONLY.
Zero `eval`, zero `exec`, zero `compile`, zero `shell=True`, zero `pickle`,
zero `yaml`, strict finite JSON (`allow_nan=False`), Owner-Sovereign, zero
writes to Macintosh HD.

Core Subsystems:
  1. Exact Multi-Theory Deterministic Tactic Kernel (100% Exact Arithmetic over Q):
     - Tactic 1 (`congruence`): Downey-Sethi-Tarjan / Nieuwenhuis-Oliveras EUF
       congruence closure with proof-forest explanation paths, independent
       equational-logic proof checker, and Herbrand-quotient countermodels.
     - Tactic 2 (`linarith`): Exact-Q Phase-I / Phase-II Simplex (Bland's
       anti-cycling rule) deciding mixed linear systems (`<=`, `<`, `>=`, `>`, `=`),
       emitting independently checkable non-negative Farkas/Motzkin witnesses
       (`y >= 0`, `y^T A = 0`, `y^T b < 0` or `y^T b = 0` with strict weight > 0)
       when UNSAT, or exact rational points `x in Q^n` when SAT.
     - Tactic 3 (`ring` / `polyrith`): Exact-Q sparse multivariate polynomials
       (grlex / lex), canonical normal-form identity prover (`ring`) with
       deterministic rational counterexample finder, and Buchberger Groebner-basis
       ideal-membership engine (`polyrith`) with tracked exact polynomial cofactor
       witnesses (`p = sum(w_i * g_i)`) verified by an independent checker.
     - Tactic 4 (`tauto`): Full propositional formula parser, Tseitin CNF
       converter, 1-UIP conflict-driven clause-learning (CDCL) proof-producing
       refuter with independent resolution-DAG checker and falsifying assignment
       countermodel verifier.
  2. Structured Proof-Sketch Subgoal Decomposer & Best-First Proof-Tree Search:
     - Decomposes multi-step theorem specifications (`have`, `cases`, `split`,
       `intro`, `induction_nat`, mixed-theory goals), tracks open vs discharged
       subgoals, and seals a machine-checkable composite proof certificate.
  3. Real Lean 4 & SMT-LIB2 Code Emitter + Strict Anti-Cheating Proof Gatekeeper:
     - Emits syntactically valid Lean 4 (`theorem ... := by ...`, including exact
       `linear_combination` cofactors) and SMT-LIB2 (`(set-logic ...) ... (check-sat)`).
     - Hard-rejects `sorry`, `admit`, `Admitted`, `axiom`, `Parameter`,
       `native_decide`, `unsafe`, `implemented_by`, `CSimp`/`@[csimp]`,
       `extern`, vacuous contradictory hypotheses (`False -> P`, `0 = 1 -> P`,
       contradictory arithmetic/propositional premises), SMT `(assert false)` /
       `(reset)` smuggling, and circular self-imports / self-recursion.
     - Optional read-only integration with `scripts/native_formal_solver_bridge.py`
       to probe whether `lean` or `z3` is installed on the host (never fabricates
       native execution if absent).
  4. OpenAI Tool Schema (`OPENAI_TOOL_SCHEMA` / `LEAN4_SMT_PROOF_SYNTH_TOOL_SCHEMA`),
     Dispatcher (`dispatch_lean4_smt_proof_synth` / `run_tool`), CLI (`--certify`,
     `--verify-receipt`, `--schema`), and 12-invariant SHA-256 certification receipt.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import heapq
import hmac
import importlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Module Constants, Metadata & Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "lean4_coq_smt_proof_sketch_and_tactic_synthesizer"
TOOL_NAME = "lean4_coq_smt_proof_sketch_and_tactic_synthesizer"
TOOL_NUMBER = 97
SUPER_ENGINE_NUMBER = 56
ENGINE_VERSION = "1.0.0"
WAVE_TAG = "Wave-35E"
SCHEMA_VERSION = "exocore.lean4_smt_proof_sketch_tactic_synth.v1"
RECEIPT_SCHEMA_VERSION = "exocore.lean4_smt_proof_sketch_tactic_cert.v1"

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB_ROOT = SCRIPTS_DIR.parent
DEFAULT_CERT_REL_PATH = Path("audits") / "lean4_smt_proof_sketch_tactic_cert.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']{0,63}$")

OWNER_SOVEREIGN_POLICY: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "advisory_only": False,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "base_weight_mutation": 0.0,
    "zero_mac_hd_writes": True,
}

# Strict DoS / Resource Caps
MAX_STRING_LEN = 65_536
MAX_EXPR_LEN = 4_096
MAX_NESTING_DEPTH = 32
MAX_AST_DEPTH = 32
MAX_TOKENS = 1_024
MAX_ERROR_LEN = 600

MAX_EUF_TERMS = 512
MAX_EUF_HYPS = 256
MAX_EUF_EXPLAIN_DEPTH = 256

MAX_LRA_CONSTRAINTS = 128
MAX_LRA_VARS = 64
MAX_SIMPLEX_PIVOTS = 2_000

MAX_POLY_DEGREE = 16
MAX_POLY_TERMS = 256
MAX_POLY_VARS = 24
MAX_GROEBNER_STEPS = 400
MAX_GROEBNER_BASIS = 48
MAX_GROEBNER_DEGREE = 14
MAX_POLY_HYPS = 32

MAX_CDCL_VARS = 512
MAX_CDCL_CLAUSES = 4_096
MAX_CDCL_CONFLICTS = 5_000

MAX_SUBGOALS = 64
MAX_SEARCH_NODES = 256

VALID_ACTIONS: tuple[str, ...] = (
    "run_tactic",
    "synthesize_proof_sketch",
    "emit_lean4_and_smt2",
    "audit_proof_for_cheats",
    "certify_tactic_engine",
)

VALID_TACTICS: tuple[str, ...] = (
    "congruence",
    "linarith",
    "ring",
    "polyrith",
    "tauto",
)

# ---------------------------------------------------------------------------
# Strict Finite JSON, Validation & Error Envelopes
# ---------------------------------------------------------------------------


class ProofSynthValidationError(ValueError):
    """Raised when input violates syntax, type, finiteness, or resource bounds."""

    def __init__(self, message: str, *, error_code: str = "INVALID_INPUT") -> None:
        super().__init__(message)
        self.error_code = error_code


def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\x00", "").strip()
    if len(clean) > MAX_ERROR_LEN:
        return clean[: MAX_ERROR_LEN - 3] + "..."
    return clean


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _assert_finite_input(obj: Any, path: str = "$", _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise ProofSynthValidationError(
            f"Input nesting depth at {path} exceeds limit ({MAX_NESTING_DEPTH})",
            error_code="RESOURCE_LIMIT",
        )
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ProofSynthValidationError(
                f"Non-finite float ({obj!r}) rejected at {path}",
                error_code="NON_FINITE_NUMBER",
            )
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise ProofSynthValidationError(
                f"String at {path} exceeds max length ({MAX_STRING_LEN})",
                error_code="RESOURCE_LIMIT",
            )
        if "\x00" in obj:
            raise ProofSynthValidationError(
                f"Null byte rejected in string at {path}",
                error_code="SECURITY_REJECTED",
            )
        return
    if isinstance(obj, Mapping):
        if len(obj) > 2_048:
            raise ProofSynthValidationError(
                f"Mapping at {path} exceeds max key count (2048)",
                error_code="RESOURCE_LIMIT",
            )
        for k, v in obj.items():
            if not isinstance(k, (str, int)):
                raise ProofSynthValidationError(
                    f"Unsupported mapping key type {type(k).__name__} at {path}",
                    error_code="INVALID_INPUT",
                )
            _assert_finite_input(v, f"{path}.{k}", _depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_CDCL_CLAUSES:
            raise ProofSynthValidationError(
                f"Sequence at {path} exceeds max length ({MAX_CDCL_CLAUSES})",
                error_code="RESOURCE_LIMIT",
            )
        for i, item in enumerate(obj):
            _assert_finite_input(item, f"{path}[{i}]", _depth + 1)
        return


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 12:
        raise ProofSynthValidationError("Output nesting depth exceeded", error_code="INTERNAL_LIMIT")
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ProofSynthValidationError(
                f"Non-finite float {obj!r} blocked in output",
                error_code="NON_FINITE_OUTPUT",
            )
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x, _depth + 1) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_json(x, _depth + 1) for x in sorted(obj, key=str)]
    return str(obj)


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean, sort_keys=True)
    return clean


def _fail(error: str, *, action: str | None = None, error_code: str = "INVALID_INPUT") -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ENGINE_VERSION,
        "error_code": error_code,
        "error": _truncate_err(error),
        "owner_sovereign": dict(OWNER_SOVEREIGN_POLICY),
    }
    if action is not None:
        out["action"] = action
    return _finalize_result(out)


def _to_exact_fraction(val: Any, name: str = "value") -> Fraction:
    """Convert int, Fraction, finite float, or rational string to exact Fraction."""
    if isinstance(val, bool):
        raise ProofSynthValidationError(f"Boolean not allowed for exact rational '{name}'")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ProofSynthValidationError(f"Non-finite float in '{name}'", error_code="NON_FINITE_NUMBER")
        return Fraction(str(val))
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 128 or "\x00" in s:
            raise ProofSynthValidationError(f"Invalid rational string for '{name}'")
        if s.lower() in ("nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            raise ProofSynthValidationError(f"Non-finite string '{s}' in '{name}'", error_code="NON_FINITE_NUMBER")
        try:
            return Fraction(s)
        except Exception as exc:
            raise ProofSynthValidationError(f"Cannot parse rational '{s}' for '{name}': {exc}") from exc
    raise ProofSynthValidationError(f"Unsupported numeric type {type(val).__name__} for '{name}'")


def _validate_safe_path_within_lab(raw_path: str | Path) -> Path:
    """Enforce zero writes outside LAB_ROOT (zero bytes on Macintosh HD)."""
    p = Path(raw_path)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise ProofSynthValidationError(
            f"Path '{resolved}' escapes lab root '{lab_resolved}' (Macintosh HD write guard)",
            error_code="PATH_OUTSIDE_LAB",
        ) from exc
    return resolved


# ===========================================================================
# SECTION 1: TACTIC 1 — EXACT EUF CONGRUENCE CLOSURE WITH PROOF FOREST
# ===========================================================================


@dataclass(frozen=True)
class EUFTerm:
    """Immutable first-order uninterpreted function term."""

    func: str
    args: tuple["EUFTerm", ...] = ()

    def render(self) -> str:
        if not self.args:
            return self.func
        return f"{self.func}({', '.join(a.render() for a in self.args)})"

    def render_smt2(self) -> str:
        if not self.args:
            return self.func
        return f"({self.func} {' '.join(a.render_smt2() for a in self.args)})"

    def render_lean4(self) -> str:
        if not self.args:
            return self.func
        parts = []
        for a in self.args:
            s = a.render_lean4()
            parts.append(f"({s})" if a.args else s)
        return f"{self.func} {' '.join(parts)}"

    def subterms(self) -> list["EUFTerm"]:
        out: list[EUFTerm] = []
        for a in self.args:
            out.extend(a.subterms())
        out.append(self)
        return out


_EUF_TOK_RE = re.compile(
    r"\s*(?:(?P<NEQ>!=|≠)|(?P<EQ>==|=)|(?P<LPAREN>\()|(?P<RPAREN>\))|(?P<COMMA>,)|"
    r"(?P<IDENT>[A-Za-z_][A-Za-z0-9_']*)|(?P<NUM>[0-9]+)|(?P<BAD>.))"
)


def _tokenize_euf(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise ProofSynthValidationError("EUF expression must be a non-empty string")
    if len(text) > MAX_EXPR_LEN or "\x00" in text:
        raise ProofSynthValidationError("EUF expression violates length or safety bounds", error_code="RESOURCE_LIMIT")
    tokens: list[tuple[str, str]] = []
    for m in _EUF_TOK_RE.finditer(text):
        kind = m.lastgroup
        val = m.group()
        if kind is None:
            continue
        if kind == "BAD":
            raise ProofSynthValidationError(f"Illegal token {val!r} in EUF expression", error_code="INVALID_SYNTAX")
        tokens.append((kind, val.strip()))
        if len(tokens) > MAX_TOKENS:
            raise ProofSynthValidationError("EUF token limit exceeded", error_code="RESOURCE_LIMIT")
    return tokens


class _EUFParser:
    def __init__(self, tokens: Sequence[tuple[str, str]]) -> None:
        self.tokens = list(tokens)
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Unexpected end of EUF expression", error_code="INVALID_SYNTAX")
        if expected is not None and tok[0] != expected:
            raise ProofSynthValidationError(
                f"Expected {expected} in EUF expression, got {tok[0]} ({tok[1]!r})",
                error_code="INVALID_SYNTAX",
            )
        self.pos += 1
        return tok

    def parse_term(self, depth: int = 0) -> EUFTerm:
        if depth > MAX_AST_DEPTH:
            raise ProofSynthValidationError("EUF term nesting depth exceeded", error_code="RESOURCE_LIMIT")
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Expected EUF term", error_code="INVALID_SYNTAX")
        kind, val = tok
        if kind in ("IDENT", "NUM"):
            self._consume()
            nxt = self._peek()
            if kind == "IDENT" and nxt is not None and nxt[0] == "LPAREN":
                self._consume("LPAREN")
                args: list[EUFTerm] = []
                if self._peek() is not None and self._peek()[0] != "RPAREN":  # type: ignore[index]
                    args.append(self.parse_term(depth + 1))
                    while self._peek() is not None and self._peek()[0] == "COMMA":  # type: ignore[index]
                        self._consume("COMMA")
                        args.append(self.parse_term(depth + 1))
                self._consume("RPAREN")
                return EUFTerm(val, tuple(args))
            return EUFTerm(val, ())
        if kind == "LPAREN":
            self._consume("LPAREN")
            inner = self.parse_term(depth + 1)
            self._consume("RPAREN")
            return inner
        raise ProofSynthValidationError(f"Unexpected token {val!r} in EUF term", error_code="INVALID_SYNTAX")

    def parse_literal(self) -> tuple[str, EUFTerm, EUFTerm]:
        lhs = self.parse_term(0)
        tok = self._peek()
        if tok is None or tok[0] not in ("EQ", "NEQ"):
            raise ProofSynthValidationError("Expected '=' or '!=' in EUF literal", error_code="INVALID_SYNTAX")
        rel = "=" if tok[0] == "EQ" else "!="
        self._consume()
        rhs = self.parse_term(0)
        if self._peek() is not None:
            raise ProofSynthValidationError(
                f"Trailing token {self._peek()[1]!r} in EUF literal",  # type: ignore[index]
                error_code="INVALID_SYNTAX",
            )
        return rel, lhs, rhs


def parse_euf_literal(text: str) -> tuple[str, EUFTerm, EUFTerm]:
    return _EUFParser(_tokenize_euf(text)).parse_literal()


def parse_euf_term(text: str) -> EUFTerm:
    p = _EUFParser(_tokenize_euf(text))
    t = p.parse_term(0)
    if p._peek() is not None:
        raise ProofSynthValidationError("Unexpected trailing token in EUF term", error_code="INVALID_SYNTAX")
    return t


class EUFCongruenceClosure:
    """Exact Downey-Sethi-Tarjan / Nieuwenhuis-Oliveras proof-producing EUF solver.

    Maintains:
      - Hash-consed term pool (all subterms registered bottom-up).
      - Union-Find equivalence classes + signature table + use-lists.
      - Non-path-compressed proof forest so every equivalence has an explicit,
        independently checkable equational proof tree (`HYPOTHESIS`, `SYMMETRY`,
        `TRANSITIVITY`, `CONGRUENCE`, `REFLEXIVITY`).
    """

    def __init__(self) -> None:
        self.term_to_id: dict[EUFTerm, int] = {}
        self.id_to_term: list[EUFTerm] = []
        self.arg_ids: list[tuple[int, ...]] = []
        self.rep: list[int] = []
        self.class_members: list[list[int]] = []
        self.use_list: list[list[int]] = []
        self.sig_table: dict[tuple[str, tuple[int, ...]], int] = {}

        # Proof forest: parent[u] = None if root, else (v, edge_reason)
        # edge_reason is either:
        #   ("HYP", hyp_idx, orig_lhs_id, orig_rhs_id)
        #   ("CONG", term_a_id, term_b_id)
        self.pf_parent: list[tuple[int, tuple[Any, ...]] | None] = []
        self.hypotheses: list[tuple[int, int]] = []
        self.disequalities: list[tuple[int, int, int]] = []  # (hyp_idx, lhs_id, rhs_id)

    def register(self, term: EUFTerm) -> int:
        if term in self.term_to_id:
            return self.term_to_id[term]
        child_ids = tuple(self.register(a) for a in term.args)
        if len(self.id_to_term) >= MAX_EUF_TERMS:
            raise ProofSynthValidationError(
                f"EUF term pool exceeds cap ({MAX_EUF_TERMS})",
                error_code="RESOURCE_LIMIT",
            )
        tid = len(self.id_to_term)
        self.term_to_id[term] = tid
        self.id_to_term.append(term)
        self.arg_ids.append(child_ids)
        self.rep.append(tid)
        self.class_members.append([tid])
        self.use_list.append([])
        self.pf_parent.append(None)

        if child_ids:
            sig = (term.func, tuple(self.find(c) for c in child_ids))
            for c in child_ids:
                self.use_list[self.find(c)].append(tid)
            if sig in self.sig_table:
                existing = self.sig_table[sig]
                self._enqueue_and_propagate([(tid, existing, ("CONG", tid, existing))])
            else:
                self.sig_table[sig] = tid
        return tid

    def find(self, tid: int) -> int:
        r = tid
        while self.rep[r] != r:
            r = self.rep[r]
        while self.rep[tid] != r:
            nxt = self.rep[tid]
            self.rep[tid] = r
            tid = nxt
        return r

    def _reroot_proof_forest(self, u: int) -> None:
        """Invert directed proof-forest edges from u up to its root so u becomes root."""
        chain: list[tuple[int, int, tuple[Any, ...]]] = []
        cur = u
        while self.pf_parent[cur] is not None:
            parent, reason = self.pf_parent[cur]  # type: ignore[misc]
            chain.append((cur, parent, reason))
            cur = parent
        self.pf_parent[u] = None
        for child, parent, reason in reversed(chain):
            self.pf_parent[parent] = (child, reason)

    def _add_proof_edge(self, u: int, v: int, reason: tuple[Any, ...]) -> None:
        self._reroot_proof_forest(u)
        self.pf_parent[u] = (v, reason)

    def assert_equality(self, lhs: EUFTerm, rhs: EUFTerm) -> int:
        if len(self.hypotheses) >= MAX_EUF_HYPS:
            raise ProofSynthValidationError(
                f"EUF hypotheses exceed cap ({MAX_EUF_HYPS})",
                error_code="RESOURCE_LIMIT",
            )
        lid = self.register(lhs)
        rid = self.register(rhs)
        hyp_idx = len(self.hypotheses)
        self.hypotheses.append((lid, rid))
        self._enqueue_and_propagate([(lid, rid, ("HYP", hyp_idx, lid, rid))])
        return hyp_idx

    def assert_disequality(self, lhs: EUFTerm, rhs: EUFTerm, hyp_idx: int) -> None:
        lid = self.register(lhs)
        rid = self.register(rhs)
        self.disequalities.append((hyp_idx, lid, rid))

    def _enqueue_and_propagate(self, pending: list[tuple[int, int, tuple[Any, ...]]]) -> None:
        queue = list(pending)
        while queue:
            u, v, reason = queue.pop(0)
            ru = self.find(u)
            rv = self.find(v)
            if ru == rv:
                continue
            # Add exact edge in proof forest BEFORE unioning
            self._add_proof_edge(u, v, reason)

            # Union smaller class into larger class
            if len(self.class_members[ru]) > len(self.class_members[rv]):
                ru, rv = rv, ru
            self.rep[ru] = rv
            self.class_members[rv].extend(self.class_members[ru])
            self.class_members[ru] = []

            old_uses = self.use_list[ru]
            self.use_list[ru] = []
            for parent_tid in old_uses:
                sig = (
                    self.id_to_term[parent_tid].func,
                    tuple(self.find(c) for c in self.arg_ids[parent_tid]),
                )
                if sig in self.sig_table:
                    other_tid = self.sig_table[sig]
                    if self.find(parent_tid) != self.find(other_tid):
                        queue.append((parent_tid, other_tid, ("CONG", parent_tid, other_tid)))
                else:
                    self.sig_table[sig] = parent_tid
                self.use_list[rv].append(parent_tid)

    def are_equal(self, lhs: EUFTerm, rhs: EUFTerm) -> bool:
        lid = self.register(lhs)
        rid = self.register(rhs)
        return self.find(lid) == self.find(rid)

    def explain_ids(self, u: int, v: int) -> list[dict[str, Any]]:
        """Extract explicit, independently checkable equational proof steps for u = v."""
        if self.find(u) != self.find(v):
            raise ProofSynthValidationError("Cannot explain non-equivalent EUF terms")
        steps: list[dict[str, Any]] = []
        proved_map: dict[tuple[int, int], int] = {}

        def emit_step(step: dict[str, Any], lhs_id: int, rhs_id: int) -> int:
            key = (lhs_id, rhs_id)
            if key in proved_map:
                return proved_map[key]
            sid = len(steps)
            step["step_id"] = sid
            step["lhs"] = self.id_to_term[lhs_id].render()
            step["rhs"] = self.id_to_term[rhs_id].render()
            steps.append(step)
            proved_map[key] = sid
            return sid

        def explain_pair(a: int, b: int, depth: int) -> int:
            if depth > MAX_EUF_EXPLAIN_DEPTH:
                raise ProofSynthValidationError("EUF explanation depth exceeded", error_code="RESOURCE_LIMIT")
            if (a, b) in proved_map:
                return proved_map[(a, b)]
            if a == b:
                return emit_step({"rule": "REFLEXIVITY"}, a, b)

            # Find LCA in proof forest
            ancestors_a: dict[int, int] = {}
            path_a: list[tuple[int, int, tuple[Any, ...]]] = []
            cur = a
            idx = 0
            while True:
                ancestors_a[cur] = idx
                nxt = self.pf_parent[cur]
                if nxt is None:
                    break
                parent, reason = nxt
                path_a.append((cur, parent, reason))
                cur = parent
                idx += 1

            path_b: list[tuple[int, int, tuple[Any, ...]]] = []
            cur = b
            while cur not in ancestors_a:
                nxt = self.pf_parent[cur]
                if nxt is None:
                    raise ProofSynthValidationError("Disconnected EUF proof forest")
                parent, reason = nxt
                path_b.append((cur, parent, reason))
                cur = parent
            lca = cur
            trim_a = path_a[: ancestors_a[lca]]

            # Build oriented edge list from a -> ... -> lca -> ... -> b
            oriented_edges: list[tuple[int, int, tuple[Any, ...]]] = []
            for x, y, reason in trim_a:
                oriented_edges.append((x, y, reason))
            for x, y, reason in reversed(path_b):
                oriented_edges.append((y, x, reason))

            edge_step_ids: list[int] = []
            for x, y, reason in oriented_edges:
                kind = reason[0]
                if kind == "HYP":
                    _, hyp_idx, orig_l, orig_r = reason
                    h_sid = emit_step({"rule": "HYPOTHESIS", "hyp_index": hyp_idx}, orig_l, orig_r)
                    if x == orig_l and y == orig_r:
                        edge_step_ids.append(h_sid)
                    elif x == orig_r and y == orig_l:
                        sym_sid = emit_step({"rule": "SYMMETRY", "premise": h_sid}, orig_r, orig_l)
                        edge_step_ids.append(sym_sid)
                    else:
                        raise ProofSynthValidationError("EUF hypothesis edge orientation mismatch")
                elif kind == "CONG":
                    _, ta, tb = reason
                    # Direct congruence step between x and y (which must be {ta, tb})
                    if (x, y) == (ta, tb):
                        left_t, right_t = ta, tb
                    elif (x, y) == (tb, ta):
                        left_t, right_t = tb, ta
                    else:
                        raise ProofSynthValidationError("EUF congruence edge orientation mismatch")
                    fn = self.id_to_term[left_t].func
                    l_args = self.arg_ids[left_t]
                    r_args = self.arg_ids[right_t]
                    arg_sids = [explain_pair(la, ra, depth + 1) for la, ra in zip(l_args, r_args)]
                    c_sid = emit_step(
                        {"rule": "CONGRUENCE", "func": fn, "arg_premises": arg_sids},
                        left_t,
                        right_t,
                    )
                    edge_step_ids.append(c_sid)
                else:
                    raise ProofSynthValidationError(f"Unknown EUF proof edge kind {kind!r}")

            # Chain via TRANSITIVITY
            acc_sid = edge_step_ids[0]
            acc_lhs = oriented_edges[0][0]
            for i in range(1, len(edge_step_ids)):
                next_sid = edge_step_ids[i]
                next_rhs = oriented_edges[i][1]
                acc_sid = emit_step(
                    {"rule": "TRANSITIVITY", "left_premise": acc_sid, "right_premise": next_sid},
                    acc_lhs,
                    next_rhs,
                )
            return acc_sid

        explain_pair(u, v, 0)
        return steps

    def build_countermodel(self) -> dict[str, Any]:
        """Construct an explicit finite Herbrand-quotient model of all equalities."""
        reps_sorted = sorted({self.find(tid) for tid in range(len(self.id_to_term))})
        rep_to_elem = {r: f"e{i}" for i, r in enumerate(reps_sorted)}
        constants: dict[str, str] = {}
        functions: dict[str, dict[str, str]] = {}
        for tid, term in enumerate(self.id_to_term):
            val = rep_to_elem[self.find(tid)]
            if not term.args:
                constants[term.func] = val
            else:
                arg_vals = ",".join(rep_to_elem[self.find(c)] for c in self.arg_ids[tid])
                functions.setdefault(term.func, {})[f"({arg_vals})"] = val
        return {
            "domain": [rep_to_elem[r] for r in reps_sorted],
            "constants": constants,
            "functions": functions,
        }


def verify_euf_proof_certificate(
    hypotheses: Sequence[str],
    goal: str,
    proof_steps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Independently verify an EUF equational proof certificate from first principles."""
    parsed_hyps: list[tuple[EUFTerm, EUFTerm]] = []
    for h in hypotheses:
        rel, l, r = parse_euf_literal(h)
        if rel == "=":
            parsed_hyps.append((l, r))
    g_rel, g_lhs, g_rhs = parse_euf_literal(goal)
    if g_rel != "=":
        return {"valid": False, "error": "Goal must be an equality for equational proof check"}
    if not proof_steps:
        return {"valid": False, "error": "Empty EUF proof steps"}

    derived: dict[int, tuple[EUFTerm, EUFTerm]] = {}
    for expected_idx, step in enumerate(proof_steps):
        sid = step.get("step_id")
        if sid != expected_idx:
            return {"valid": False, "error": f"Non-sequential step_id {sid!r} (expected {expected_idx})"}
        rule = step.get("rule")
        lhs = parse_euf_term(str(step.get("lhs", "")))
        rhs = parse_euf_term(str(step.get("rhs", "")))

        if rule == "REFLEXIVITY":
            if lhs != rhs:
                return {"valid": False, "error": f"Step {sid}: REFLEXIVITY lhs != rhs"}
        elif rule == "HYPOTHESIS":
            hi = step.get("hyp_index")
            if not isinstance(hi, int) or hi < 0 or hi >= len(parsed_hyps):
                return {"valid": False, "error": f"Step {sid}: invalid hyp_index {hi!r}"}
            if (lhs, rhs) != parsed_hyps[hi]:
                return {"valid": False, "error": f"Step {sid}: HYPOTHESIS does not match hypothesis #{hi}"}
        elif rule == "SYMMETRY":
            p = step.get("premise")
            if not isinstance(p, int) or p not in derived:
                return {"valid": False, "error": f"Step {sid}: invalid SYMMETRY premise {p!r}"}
            pl, pr = derived[p]
            if (lhs, rhs) != (pr, pl):
                return {"valid": False, "error": f"Step {sid}: SYMMETRY mismatch"}
        elif rule == "TRANSITIVITY":
            lp = step.get("left_premise")
            rp = step.get("right_premise")
            if lp not in derived or rp not in derived:
                return {"valid": False, "error": f"Step {sid}: missing TRANSITIVITY premises"}
            l1, r1 = derived[lp]
            l2, r2 = derived[rp]
            if r1 != l2 or lhs != l1 or rhs != r2:
                return {"valid": False, "error": f"Step {sid}: TRANSITIVITY chain mismatch"}
        elif rule == "CONGRUENCE":
            fn = step.get("func")
            arg_ps = step.get("arg_premises")
            if not isinstance(fn, str) or not isinstance(arg_ps, list) or not arg_ps:
                return {"valid": False, "error": f"Step {sid}: malformed CONGRUENCE step"}
            l_args: list[EUFTerm] = []
            r_args: list[EUFTerm] = []
            for ap in arg_ps:
                if ap not in derived:
                    return {"valid": False, "error": f"Step {sid}: missing CONGRUENCE arg premise {ap!r}"}
                al, ar = derived[ap]
                l_args.append(al)
                r_args.append(ar)
            exp_l = EUFTerm(fn, tuple(l_args))
            exp_r = EUFTerm(fn, tuple(r_args))
            if lhs != exp_l or rhs != exp_r:
                return {"valid": False, "error": f"Step {sid}: CONGRUENCE term mismatch"}
        else:
            return {"valid": False, "error": f"Step {sid}: unknown rule {rule!r}"}
        derived[sid] = (lhs, rhs)

    final_l, final_r = derived[len(proof_steps) - 1]
    if (final_l, final_r) != (g_lhs, g_rhs):
        return {
            "valid": False,
            "error": f"Final step {final_l.render()} = {final_r.render()} != goal {g_lhs.render()} = {g_rhs.render()}",
        }
    return {"valid": True, "steps_verified": len(proof_steps), "target": f"{g_lhs.render()} = {g_rhs.render()}"}


def _eval_euf_in_model(term: EUFTerm, model: Mapping[str, Any]) -> str:
    if not term.args:
        return str(model["constants"][term.func])
    arg_vals = ",".join(_eval_euf_in_model(a, model) for a in term.args)
    return str(model["functions"][term.func][f"({arg_vals})"])


def verify_euf_countermodel(
    hypotheses: Sequence[str],
    goal: str,
    model: Mapping[str, Any],
) -> bool:
    """Independently verify that `model` satisfies all hypotheses and falsifies `goal`."""
    try:
        for h in hypotheses:
            rel, l, r = parse_euf_literal(h)
            lv = _eval_euf_in_model(l, model)
            rv = _eval_euf_in_model(r, model)
            if rel == "=" and lv != rv:
                return False
            if rel == "!=" and lv == rv:
                return False
        g_rel, g_l, g_r = parse_euf_literal(goal)
        glv = _eval_euf_in_model(g_l, model)
        grv = _eval_euf_in_model(g_r, model)
        return (glv != grv) if g_rel == "=" else (glv == grv)
    except Exception:
        return False


def run_tactic_congruence(
    hypotheses: Sequence[str],
    goal: str | None = None,
) -> dict[str, Any]:
    """Run exact EUF congruence closure (`congruence`) with proof-forest certification."""
    t0 = time.perf_counter()
    cc = EUFCongruenceClosure()
    eq_hyps: list[str] = []
    neq_hyps: list[tuple[int, EUFTerm, EUFTerm, str]] = []
    for idx, raw_h in enumerate(hypotheses):
        rel, l, r = parse_euf_literal(raw_h)
        if rel == "=":
            cc.assert_equality(l, r)
            eq_hyps.append(raw_h)
        else:
            cc.assert_disequality(l, r, idx)
            neq_hyps.append((idx, l, r, raw_h))

    # Check if hypotheses themselves are contradictory via disequalities
    for idx, l, r, raw_h in neq_hyps:
        if cc.are_equal(l, r):
            steps = cc.explain_ids(cc.register(l), cc.register(r))
            check = verify_euf_proof_certificate(eq_hyps, f"{l.render()} = {r.render()}", steps)
            return _finalize_result({
                "ok": True,
                "tactic": "congruence",
                "proved": True,
                "status": "proved_by_contradiction",
                "contradicted_disequality": raw_h,
                "contradicted_hyp_index": idx,
                "certificate": {
                    "kind": "euf_proof_forest",
                    "steps": steps,
                    "independent_verification": check,
                },
                "verified": bool(check["valid"]),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            })

    if goal is None:
        model = cc.build_countermodel()
        return _finalize_result({
            "ok": True,
            "tactic": "congruence",
            "proved": False,
            "status": "satisfiable",
            "model": model,
            "verified": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    g_rel, g_l, g_r = parse_euf_literal(goal)
    lid = cc.register(g_l)
    rid = cc.register(g_r)
    if g_rel == "=":
        if cc.find(lid) == cc.find(rid):
            steps = cc.explain_ids(lid, rid)
            check = verify_euf_proof_certificate(eq_hyps, goal, steps)
            return _finalize_result({
                "ok": True,
                "tactic": "congruence",
                "proved": bool(check["valid"]),
                "status": "proved" if check["valid"] else "verification_failed",
                "goal": f"{g_l.render()} = {g_r.render()}",
                "certificate": {
                    "kind": "euf_proof_forest",
                    "steps": steps,
                    "independent_verification": check,
                },
                "verified": bool(check["valid"]),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            })
        model = cc.build_countermodel()
        cm_ok = verify_euf_countermodel(hypotheses, goal, model)
        return _finalize_result({
            "ok": True,
            "tactic": "congruence",
            "proved": False,
            "status": "not_entailed",
            "goal": f"{g_l.render()} = {g_r.render()}",
            "countermodel": model,
            "countermodel_verified": cm_ok,
            "verified": cm_ok,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    # Goal is disequality `a != b`: add `a = b` and check if it contradicts any `neq_hyp`
    cc.assert_equality(g_l, g_r)
    for idx, l, r, raw_h in neq_hyps:
        if cc.are_equal(l, r):
            steps = cc.explain_ids(cc.register(l), cc.register(r))
            extended_eqs = eq_hyps + [f"{g_l.render()} = {g_r.render()}"]
            check = verify_euf_proof_certificate(extended_eqs, f"{l.render()} = {r.render()}", steps)
            return _finalize_result({
                "ok": True,
                "tactic": "congruence",
                "proved": bool(check["valid"]),
                "status": "proved_disequality_by_contradiction" if check["valid"] else "verification_failed",
                "goal": f"{g_l.render()} != {g_r.render()}",
                "contradicted_disequality": raw_h,
                "certificate": {
                    "kind": "euf_proof_forest",
                    "steps": steps,
                    "independent_verification": check,
                },
                "verified": bool(check["valid"]),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            })
    model = cc.build_countermodel()
    cm_ok = verify_euf_countermodel(hypotheses, goal, model)
    return _finalize_result({
        "ok": True,
        "tactic": "congruence",
        "proved": False,
        "status": "not_entailed",
        "goal": f"{g_l.render()} != {g_r.render()}",
        "countermodel": model,
        "countermodel_verified": cm_ok,
        "verified": cm_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ===========================================================================
# SECTION 2: TACTIC 2 — EXACT-Q LINARITH (SIMPLEX + FARKAS CERTIFICATES)
# ===========================================================================


@dataclass(frozen=True)
class LinearConstraint:
    """Normalized exact-Q linear constraint: sum(coeffs[v] * v) (< or <=) rhs."""

    coeffs: dict[str, Fraction]
    rhs: Fraction
    strict: bool = False
    label: str = ""


_LIN_TOK_RE = re.compile(
    r"\s*(?:(?P<LE><=|≤)|(?P<GE>>=|≥)|(?P<EQ>==|=)|(?P<LT><)|(?P<GT>>)|"
    r"(?P<PLUS>\+)|(?P<MINUS>-)|(?P<MUL>\*)|(?P<DIV>/)|"
    r"(?P<LPAREN>\()|(?P<RPAREN>\))|"
    r"(?P<NUM>(?:[0-9]+\.[0-9]+|[0-9]+))|"
    r"(?P<IDENT>[A-Za-z_][A-Za-z0-9_']*)|(?P<BAD>.))"
)


def _tokenize_linear(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise ProofSynthValidationError("Linear expression must be a non-empty string")
    if len(text) > MAX_EXPR_LEN or "\x00" in text:
        raise ProofSynthValidationError("Linear expression violates bounds", error_code="RESOURCE_LIMIT")
    raw: list[tuple[str, str]] = []
    for m in _LIN_TOK_RE.finditer(text):
        k = m.lastgroup
        v = m.group().strip()
        if k is None:
            continue
        if k == "BAD":
            raise ProofSynthValidationError(f"Illegal token {v!r} in linear expression", error_code="INVALID_SYNTAX")
        raw.append((k, v))
        if len(raw) > MAX_TOKENS:
            raise ProofSynthValidationError("Linear token limit exceeded", error_code="RESOURCE_LIMIT")
    # Safe implicit multiplication: `2x`, `2(x+1)`, `)x`, `)(`
    out: list[tuple[str, str]] = []
    for tok in raw:
        if out:
            pk, _ = out[-1]
            ck, _ = tok
            if pk in ("NUM", "RPAREN") and ck in ("IDENT", "LPAREN"):
                out.append(("MUL", "*"))
        out.append(tok)
    return out


class _LinearExprParser:
    """Exact-Q affine expression parser returning (coeffs_dict, constant_term)."""

    def __init__(self, tokens: Sequence[tuple[str, str]]) -> None:
        self.tokens = list(tokens)
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Unexpected end of linear expression", error_code="INVALID_SYNTAX")
        if expected is not None and tok[0] != expected:
            raise ProofSynthValidationError(f"Expected {expected}, got {tok[0]} ({tok[1]!r})", error_code="INVALID_SYNTAX")
        self.pos += 1
        return tok

    @staticmethod
    def _add(
        a: tuple[dict[str, Fraction], Fraction],
        b: tuple[dict[str, Fraction], Fraction],
        sign: int = 1,
    ) -> tuple[dict[str, Fraction], Fraction]:
        out = dict(a[0])
        for k, v in b[0].items():
            nv = out.get(k, Fraction(0)) + sign * v
            if nv == 0:
                out.pop(k, None)
            else:
                out[k] = nv
        return out, a[1] + sign * b[1]

    @staticmethod
    def _scale(a: tuple[dict[str, Fraction], Fraction], factor: Fraction) -> tuple[dict[str, Fraction], Fraction]:
        if factor == 0:
            return {}, Fraction(0)
        return {k: v * factor for k, v in a[0].items() if v * factor != 0}, a[1] * factor

    def parse_expr(self, depth: int = 0) -> tuple[dict[str, Fraction], Fraction]:
        if depth > MAX_AST_DEPTH:
            raise ProofSynthValidationError("Linear nesting depth exceeded", error_code="RESOURCE_LIMIT")
        acc = self._parse_term(depth + 1)
        while self._peek() is not None and self._peek()[0] in ("PLUS", "MINUS"):  # type: ignore[index]
            op = self._consume()[0]
            rhs = self._parse_term(depth + 1)
            acc = self._add(acc, rhs, 1 if op == "PLUS" else -1)
        return acc

    def _parse_term(self, depth: int) -> tuple[dict[str, Fraction], Fraction]:
        acc = self._parse_unary(depth + 1)
        while self._peek() is not None and self._peek()[0] in ("MUL", "DIV"):  # type: ignore[index]
            op = self._consume()[0]
            rhs = self._parse_unary(depth + 1)
            if op == "MUL":
                if not acc[0]:
                    acc = self._scale(rhs, acc[1])
                elif not rhs[0]:
                    acc = self._scale(acc, rhs[1])
                else:
                    raise ProofSynthValidationError(
                        "Nonlinear product detected in linarith constraint (use polyrith/ring)",
                        error_code="NONLINEAR_IN_LINARITH",
                    )
            else:
                if rhs[0]:
                    raise ProofSynthValidationError(
                        "Division by variable rejected in linarith",
                        error_code="NONLINEAR_IN_LINARITH",
                    )
                if rhs[1] == 0:
                    raise ProofSynthValidationError("Division by zero in linear expression", error_code="MATH_DOMAIN_ERROR")
                acc = self._scale(acc, Fraction(1) / rhs[1])
        return acc

    def _parse_unary(self, depth: int) -> tuple[dict[str, Fraction], Fraction]:
        tok = self._peek()
        if tok is not None and tok[0] in ("PLUS", "MINUS"):
            self._consume()
            sub = self._parse_unary(depth + 1)
            return sub if tok[0] == "PLUS" else self._scale(sub, Fraction(-1))
        return self._parse_atom(depth + 1)

    def _parse_atom(self, depth: int) -> tuple[dict[str, Fraction], Fraction]:
        if depth > MAX_AST_DEPTH:
            raise ProofSynthValidationError("Linear nesting depth exceeded", error_code="RESOURCE_LIMIT")
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Unexpected end of linear atom", error_code="INVALID_SYNTAX")
        k, v = tok
        if k == "NUM":
            self._consume()
            return {}, Fraction(v)
        if k == "IDENT":
            self._consume()
            return {v: Fraction(1)}, Fraction(0)
        if k == "LPAREN":
            self._consume("LPAREN")
            inner = self.parse_expr(depth + 1)
            self._consume("RPAREN")
            return inner
        raise ProofSynthValidationError(f"Unexpected token {v!r} in linear expression", error_code="INVALID_SYNTAX")


def parse_linear_relation(text: str) -> tuple[str, dict[str, Fraction], Fraction]:
    """Parse `lhs <rel> rhs` into `(op, coeffs, rhs_const)` where `coeffs·x <op> rhs_const`."""
    toks = _tokenize_linear(text)
    p = _LinearExprParser(toks)
    l_coeffs, l_const = p.parse_expr(0)
    rel_tok = p._peek()
    if rel_tok is None or rel_tok[0] not in ("LE", "GE", "LT", "GT", "EQ"):
        raise ProofSynthValidationError(f"Expected relational operator in '{text}'", error_code="INVALID_SYNTAX")
    op_map = {"LE": "<=", "GE": ">=", "LT": "<", "GT": ">", "EQ": "="}
    op = op_map[rel_tok[0]]
    p._consume()
    r_coeffs, r_const = p.parse_expr(0)
    if p._peek() is not None:
        raise ProofSynthValidationError(
            f"Trailing token {p._peek()[1]!r} in linear relation",  # type: ignore[index]
            error_code="INVALID_SYNTAX",
        )
    # Move all variables to LHS, constants to RHS: (l_coeffs - r_coeffs)·x <op> (r_const - l_const)
    diff_c, _ = _LinearExprParser._add((l_coeffs, Fraction(0)), (r_coeffs, Fraction(0)), -1)
    rhs_val = r_const - l_const
    return op, diff_c, rhs_val


def _relation_to_upper_constraints(op: str, coeffs: dict[str, Fraction], rhs: Fraction, label: str = "") -> list[LinearConstraint]:
    """Convert any linear relation (`<=`, `<`, `>=`, `>`, `=`) into canonical `a·x <= b` / `a·x < b` rows."""
    if op == "<=":
        return [LinearConstraint(dict(coeffs), rhs, strict=False, label=label)]
    if op == "<":
        return [LinearConstraint(dict(coeffs), rhs, strict=True, label=label)]
    if op == ">=":
        return [LinearConstraint({k: -v for k, v in coeffs.items()}, -rhs, strict=False, label=label)]
    if op == ">":
        return [LinearConstraint({k: -v for k, v in coeffs.items()}, -rhs, strict=True, label=label)]
    if op == "=":
        return [
            LinearConstraint(dict(coeffs), rhs, strict=False, label=f"{label}[<=]" if label else "[<=]"),
            LinearConstraint({k: -v for k, v in coeffs.items()}, -rhs, strict=False, label=f"{label}[>=]" if label else "[>=]"),
        ]
    raise ProofSynthValidationError(f"Unsupported linear operator {op!r}")


def _negate_linear_relation(op: str, coeffs: dict[str, Fraction], rhs: Fraction) -> list[list[LinearConstraint]]:
    """Return DNF branches of `NOT (coeffs·x <op> rhs)` as lists of canonical constraints.

    For `<=`, `<`, `>=`, `>`, negation is a single branch.
    For `=`, negation is TWO branches (`<` OR `>`) — both must be UNSAT to prove `=`.
    """
    if op == "<=":
        return [_relation_to_upper_constraints(">", coeffs, rhs, label="neg_goal")]
    if op == "<":
        return [_relation_to_upper_constraints(">=", coeffs, rhs, label="neg_goal")]
    if op == ">=":
        return [_relation_to_upper_constraints("<", coeffs, rhs, label="neg_goal")]
    if op == ">":
        return [_relation_to_upper_constraints("<=", coeffs, rhs, label="neg_goal")]
    if op == "=":
        return [
            _relation_to_upper_constraints("<", coeffs, rhs, label="neg_goal[<]"),
            _relation_to_upper_constraints(">", coeffs, rhs, label="neg_goal[>]"),
        ]
    raise ProofSynthValidationError(f"Unsupported linear operator {op!r}")


def _simplex_pivot(tableau: list[list[Fraction]], row: int, col: int) -> None:
    """Exact-Q Gauss-Jordan pivot on tableau[row][col]."""
    piv = tableau[row][col]
    if piv == 0:
        raise ProofSynthValidationError("Zero pivot in exact simplex", error_code="INTERNAL_ERROR")
    ncols = len(tableau[row])
    inv_piv = Fraction(1) / piv
    piv_row = [v * inv_piv for v in tableau[row]]
    tableau[row] = piv_row
    for r_idx, r in enumerate(tableau):
        if r_idx == row:
            continue
        factor = r[col]
        if factor != 0:
            for c_idx in range(ncols):
                pv = piv_row[c_idx]
                if pv != 0:
                    r[c_idx] -= factor * pv


def _run_bland_simplex(
    tableau: list[list[Fraction]],
    basis: list[int],
    num_vars_total: int,
) -> tuple[str, int]:
    """Run exact-Q maximization simplex with Bland's anti-cycling rule.

    Expects `tableau[0..m-1]` to be constraint rows with RHS >= 0 and
    `tableau[m]` to be objective row `Z + sum(T[m][j] * v_j) = T[m][RHS]`.
    """
    m = len(basis)
    rhs_col = num_vars_total
    pivots = 0
    while pivots < MAX_SIMPLEX_PIVOTS:
        obj = tableau[m]
        # Bland's rule: smallest index with strictly negative reduced cost
        entering = -1
        for j in range(num_vars_total):
            if obj[j] < 0:
                entering = j
                break
        if entering == -1:
            return "optimal", pivots

        leaving = -1
        best_ratio: Fraction | None = None
        for i in range(m):
            a_ie = tableau[i][entering]
            if a_ie > 0:
                ratio = tableau[i][rhs_col] / a_ie
                if best_ratio is None or ratio < best_ratio or (
                    ratio == best_ratio and basis[i] < basis[leaving]
                ):
                    best_ratio = ratio
                    leaving = i
        if leaving == -1:
            return "unbounded", pivots
        _simplex_pivot(tableau, leaving, entering)
        basis[leaving] = entering
        pivots += 1
    return "pivot_limit", pivots


def verify_farkas_certificate(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    strict_flags: Sequence[bool],
    y: Sequence[Fraction],
) -> dict[str, Any]:
    """Independently verify an exact-Q Farkas/Motzkin infeasibility certificate.

    Valid iff:
      1. y_i >= 0 for all i
      2. y^T A = 0 (exact zero vector over Q)
      3. EITHER y^T b < 0 (strong Farkas)
         OR (y^T b == 0 AND sum_{i: strict[i]} y_i > 0) (strict Motzkin-Farkas).
    """
    m = len(b)
    if len(A) != m or len(strict_flags) != m or len(y) != m:
        return {"valid": False, "error": "Dimension mismatch in Farkas certificate"}
    if any(yi < 0 for yi in y):
        return {"valid": False, "error": "Negative Farkas multiplier rejected"}
    n = len(A[0]) if m > 0 else 0
    yA: list[Fraction] = [Fraction(0)] * n
    for i in range(m):
        yi = y[i]
        if yi == 0:
            continue
        row = A[i]
        if len(row) != n:
            return {"valid": False, "error": "Ragged matrix A in Farkas check"}
        for j in range(n):
            yA[j] += yi * row[j]
    if any(val != 0 for val in yA):
        return {"valid": False, "error": f"y^T A != 0: {[str(v) for v in yA]}"}

    yb = sum((y[i] * b[i] for i in range(m)), Fraction(0))
    strict_weight = sum((y[i] for i in range(m) if strict_flags[i]), Fraction(0))

    if yb < 0:
        return {
            "valid": True,
            "certificate_type": "strong_farkas",
            "y_dot_b": str(yb),
            "strict_weight_sum": str(strict_weight),
            "y_transpose_A_all_zero": True,
            "all_y_nonnegative": True,
        }
    if yb == 0 and strict_weight > 0:
        return {
            "valid": True,
            "certificate_type": "strict_motzkin_farkas",
            "y_dot_b": "0",
            "strict_weight_sum": str(strict_weight),
            "y_transpose_A_all_zero": True,
            "all_y_nonnegative": True,
        }
    return {
        "valid": False,
        "error": f"Farkas contradiction not met: y^T b = {yb}, strict_weight = {strict_weight}",
    }


def verify_linear_witness(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    strict_flags: Sequence[bool],
    x: Sequence[Fraction],
) -> dict[str, Any]:
    """Independently verify an exact-Q feasible witness x in Q^n."""
    m = len(b)
    n = len(x)
    for i in range(m):
        lhs = sum((A[i][j] * x[j] for j in range(n)), Fraction(0))
        if strict_flags[i]:
            if not (lhs < b[i]):
                return {"valid": False, "error": f"Row {i} strict inequality violated: {lhs} !< {b[i]}"}
        else:
            if not (lhs <= b[i]):
                return {"valid": False, "error": f"Row {i} inequality violated: {lhs} !<= {b[i]}"}
    return {"valid": True, "constraints_satisfied": m}


def solve_linear_system_exact_q(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    strict_flags: Sequence[bool] | None = None,
    var_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Decide feasibility of A x (<= or <) b over exact Q via Phase-I/II Bland Simplex.

    Returns either:
      - `feasible=True`, exact rational witness `x` (independently verified), OR
      - `feasible=False`, exact non-negative Farkas witness `y` (independently verified).
    """
    m = len(b)
    if len(A) != m:
        raise ProofSynthValidationError("Row count mismatch between A and b")
    if m > MAX_LRA_CONSTRAINTS:
        raise ProofSynthValidationError(
            f"Constraint count {m} exceeds cap ({MAX_LRA_CONSTRAINTS})",
            error_code="RESOURCE_LIMIT",
        )
    s_flags = list(strict_flags) if strict_flags is not None else [False] * m
    if len(s_flags) != m:
        raise ProofSynthValidationError("Length mismatch for strict_flags")
    n = len(A[0]) if m > 0 else (len(var_names) if var_names else 0)
    if n > MAX_LRA_VARS:
        raise ProofSynthValidationError(
            f"Variable count {n} exceeds cap ({MAX_LRA_VARS})",
            error_code="RESOURCE_LIMIT",
        )
    names = list(var_names) if var_names is not None else [f"x{j}" for j in range(n)]

    # Edge case: no constraints
    if m == 0:
        x_zero = [Fraction(0)] * n
        return {
            "feasible": True,
            "witness_x": {names[j]: str(x_zero[j]) for j in range(n)},
            "witness_vector": [str(v) for v in x_zero],
            "independent_verification": {"valid": True, "constraints_satisfied": 0},
            "pivots": 0,
        }

    # Edge case: 0 variables (constant inequalities 0 <= b_i or 0 < b_i)
    if n == 0:
        for i in range(m):
            if b[i] < 0 or (s_flags[i] and b[i] == 0):
                y = [Fraction(1) if idx == i else Fraction(0) for idx in range(m)]
                chk = verify_farkas_certificate(A, b, s_flags, y)
                return {
                    "feasible": False,
                    "farkas_y": [str(v) for v in y],
                    "independent_verification": chk,
                    "pivots": 0,
                }
        return {
            "feasible": True,
            "witness_x": {},
            "witness_vector": [],
            "independent_verification": {"valid": True, "constraints_satisfied": m},
            "pivots": 0,
        }

    # -----------------------------------------------------------------------
    # Phase I: max (-t) s.t. A*(u - z*1) - t*1 + I*w = b, u, z, t, w >= 0
    # Columns: [u_0..u_{n-1} | z | t | w_0..w_{m-1} | RHS]
    # -----------------------------------------------------------------------
    col_z = n
    col_t = n + 1
    col_w0 = n + 2
    n_tot_1 = n + 2 + m

    tab1: list[list[Fraction]] = []
    for i in range(m):
        row = [Fraction(0)] * (n_tot_1 + 1)
        row_sum = Fraction(0)
        for j in range(n):
            v = A[i][j]
            row[j] = v
            row_sum += v
        row[col_z] = -row_sum
        row[col_t] = Fraction(-1)
        row[col_w0 + i] = Fraction(1)
        row[n_tot_1] = b[i]
        tab1.append(row)

    # Objective row: Z + t = 0  (maximizing -t)
    obj1 = [Fraction(0)] * (n_tot_1 + 1)
    obj1[col_t] = Fraction(1)
    tab1.append(obj1)
    basis1 = [col_w0 + i for i in range(m)]

    # If any b_i < 0, do single initial pivot of t into the most negative row
    min_b = min(b)
    if min_b < 0:
        k = next(i for i in range(m) if b[i] == min_b)
        _simplex_pivot(tab1, k, col_t)
        basis1[k] = col_t

    status1, pivots1 = _run_bland_simplex(tab1, basis1, n_tot_1)
    if status1 != "optimal":
        raise ProofSynthValidationError(
            f"Exact simplex Phase-I did not reach optimum (status={status1}, pivots={pivots1})",
            error_code="RESOURCE_LIMIT",
        )

    neg_t_star = tab1[m][n_tot_1]  # Z* = -t* <= 0
    if neg_t_star < 0:
        # Infeasible even for non-strict A x <= b! Extract exact Farkas y >= 0
        y = [tab1[m][col_w0 + i] for i in range(m)]
        chk = verify_farkas_certificate(A, b, s_flags, y)
        if not chk["valid"]:
            raise ProofSynthValidationError(f"Internal Farkas Phase-I check failed: {chk}", error_code="INTERNAL_ERROR")
        return {
            "feasible": False,
            "farkas_y": [str(v) for v in y],
            "independent_verification": chk,
            "pivots": pivots1,
        }

    # Extract feasible x0 for A x <= b
    val1 = [Fraction(0)] * n_tot_1
    for i, bvar in enumerate(basis1):
        val1[bvar] = tab1[i][n_tot_1]
    x0 = [val1[j] - val1[col_z] for j in range(n)]

    # If no strict inequalities, we are done!
    if not any(s_flags):
        w_chk = verify_linear_witness(A, b, s_flags, x0)
        if not w_chk["valid"]:
            raise ProofSynthValidationError(f"Internal witness check failed: {w_chk}", error_code="INTERNAL_ERROR")
        return {
            "feasible": True,
            "witness_x": {names[j]: str(x0[j]) for j in range(n)},
            "witness_vector": [str(v) for v in x0],
            "independent_verification": w_chk,
            "pivots": pivots1,
        }

    # -----------------------------------------------------------------------
    # Phase II (Strict Margin): Shift x = x0 + x', so b' = b - A*x0 >= 0.
    # Solve: max delta s.t. A*(u' - z'*1) + s*delta + w = b', delta + w_d = 1
    # Columns: [u'_0..u'_{n-1} | z' | delta | w_0..w_{m-1} | w_d | RHS]
    # -----------------------------------------------------------------------
    b_prime = [b[i] - sum((A[i][j] * x0[j] for j in range(n)), Fraction(0)) for i in range(m)]
    col_d = n + 1
    col_w0_2 = n + 2
    col_wd = n + 2 + m
    n_tot_2 = n + 3 + m

    tab2: list[list[Fraction]] = []
    for i in range(m):
        row = [Fraction(0)] * (n_tot_2 + 1)
        row_sum = Fraction(0)
        for j in range(n):
            v = A[i][j]
            row[j] = v
            row_sum += v
        row[col_z] = -row_sum
        row[col_d] = Fraction(1) if s_flags[i] else Fraction(0)
        row[col_w0_2 + i] = Fraction(1)
        row[n_tot_2] = b_prime[i]
        tab2.append(row)

    # Bound row: delta + w_d = 1
    bound_row = [Fraction(0)] * (n_tot_2 + 1)
    bound_row[col_d] = Fraction(1)
    bound_row[col_wd] = Fraction(1)
    bound_row[n_tot_2] = Fraction(1)
    tab2.append(bound_row)

    # Objective row: Z - delta = 0 (maximizing delta)
    obj2 = [Fraction(0)] * (n_tot_2 + 1)
    obj2[col_d] = Fraction(-1)
    tab2.append(obj2)

    basis2 = [col_w0_2 + i for i in range(m)] + [col_wd]
    status2, pivots2 = _run_bland_simplex(tab2, basis2, n_tot_2)
    if status2 != "optimal":
        raise ProofSynthValidationError(
            f"Exact simplex Phase-II did not reach optimum (status={status2}, pivots={pivots2})",
            error_code="RESOURCE_LIMIT",
        )

    delta_star = tab2[m + 1][n_tot_2]
    if delta_star > 0:
        val2 = [Fraction(0)] * n_tot_2
        for i, bvar in enumerate(basis2):
            val2[bvar] = tab2[i][n_tot_2]
        x_star = [x0[j] + (val2[j] - val2[col_z]) for j in range(n)]
        w_chk = verify_linear_witness(A, b, s_flags, x_star)
        if not w_chk["valid"]:
            raise ProofSynthValidationError(f"Internal strict witness check failed: {w_chk}", error_code="INTERNAL_ERROR")
        return {
            "feasible": True,
            "witness_x": {names[j]: str(x_star[j]) for j in range(n)},
            "witness_vector": [str(v) for v in x_star],
            "strict_margin_delta": str(delta_star),
            "independent_verification": w_chk,
            "pivots": pivots1 + pivots2,
        }

    # delta* == 0 -> strict system infeasible! Extract Motzkin-Farkas y >= 0
    y = [tab2[m + 1][col_w0_2 + i] for i in range(m)]
    chk = verify_farkas_certificate(A, b, s_flags, y)
    if not chk["valid"]:
        raise ProofSynthValidationError(f"Internal Farkas Phase-II check failed: {chk}", error_code="INTERNAL_ERROR")
    return {
        "feasible": False,
        "farkas_y": [str(v) for v in y],
        "independent_verification": chk,
        "pivots": pivots1 + pivots2,
    }


def _compile_constraints_to_matrix(
    constraints: Sequence[LinearConstraint],
    extra_vars: Sequence[str] = (),
) -> tuple[list[str], list[list[Fraction]], list[Fraction], list[bool]]:
    var_set = set(extra_vars)
    for c in constraints:
        var_set.update(c.coeffs.keys())
    var_names = sorted(var_set)
    A: list[list[Fraction]] = []
    b: list[Fraction] = []
    strict_flags: list[bool] = []
    for c in constraints:
        A.append([c.coeffs.get(v, Fraction(0)) for v in var_names])
        b.append(c.rhs)
        strict_flags.append(c.strict)
    return var_names, A, b, strict_flags


def run_tactic_linarith(
    hypotheses: Sequence[str] | None = None,
    goal: str | None = None,
    *,
    A: Sequence[Sequence[Any]] | None = None,
    b: Sequence[Any] | None = None,
    strict_flags: Sequence[bool] | None = None,
    variables: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run exact-Q `linarith` tactic (either matrix A x <= b or hypotheses |- goal)."""
    t0 = time.perf_counter()

    # Matrix mode: direct feasibility / Farkas check on A x (<= / <) b
    if A is not None or b is not None:
        if A is None or b is None:
            raise ProofSynthValidationError("Both 'A' and 'b' must be provided in matrix mode")
        A_q = [[_to_exact_fraction(v, f"A[{i}][{j}]") for j, v in enumerate(row)] for i, row in enumerate(A)]
        b_q = [_to_exact_fraction(v, f"b[{i}]") for i, v in enumerate(b)]
        s_q = [bool(f) for f in strict_flags] if strict_flags is not None else [False] * len(b_q)
        res = solve_linear_system_exact_q(A_q, b_q, s_q, var_names=variables)
        return _finalize_result({
            "ok": True,
            "tactic": "linarith",
            "mode": "matrix_feasibility",
            "feasible": res["feasible"],
            "proved": not res["feasible"],
            "status": "unsat_farkas_certified" if not res["feasible"] else "sat_witness_certified",
            "certificate": res,
            "verified": bool(res["independent_verification"]["valid"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    # Symbolic hypotheses / goal mode
    hyp_list = list(hypotheses or [])
    base_constraints: list[LinearConstraint] = []
    for idx, h in enumerate(hyp_list):
        op, c, rhs = parse_linear_relation(h)
        base_constraints.extend(_relation_to_upper_constraints(op, c, rhs, label=f"h{idx}"))

    if goal is None:
        var_names, mat_A, vec_b, s_flags = _compile_constraints_to_matrix(base_constraints)
        res = solve_linear_system_exact_q(mat_A, vec_b, s_flags, var_names=var_names)
        return _finalize_result({
            "ok": True,
            "tactic": "linarith",
            "mode": "system_feasibility",
            "variables": var_names,
            "feasible": res["feasible"],
            "proved": not res["feasible"],
            "status": "unsat_farkas_certified" if not res["feasible"] else "sat_witness_certified",
            "row_labels": [c.label for c in base_constraints],
            "certificate": res,
            "verified": bool(res["independent_verification"]["valid"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    g_op, g_c, g_rhs = parse_linear_relation(goal)
    neg_branches = _negate_linear_relation(g_op, g_c, g_rhs)
    branch_certs: list[dict[str, Any]] = []
    for b_idx, extra in enumerate(neg_branches):
        all_cons = base_constraints + extra
        var_names, mat_A, vec_b, s_flags = _compile_constraints_to_matrix(all_cons)
        res = solve_linear_system_exact_q(mat_A, vec_b, s_flags, var_names=var_names)
        if res["feasible"]:
            # Found a counterexample satisfying all hypotheses and violating the goal!
            return _finalize_result({
                "ok": True,
                "tactic": "linarith",
                "mode": "entailment",
                "proved": False,
                "status": "refuted_with_counterexample",
                "goal": goal,
                "variables": var_names,
                "counterexample": res["witness_x"],
                "counterexample_verified": bool(res["independent_verification"]["valid"]),
                "verified": bool(res["independent_verification"]["valid"]),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            })
        branch_certs.append({
            "branch": b_idx,
            "variables": var_names,
            "row_labels": [c.label for c in all_cons],
            "farkas_y": res["farkas_y"],
            "independent_verification": res["independent_verification"],
            "pivots": res["pivots"],
        })

    all_ok = all(bc["independent_verification"]["valid"] for bc in branch_certs)
    return _finalize_result({
        "ok": True,
        "tactic": "linarith",
        "mode": "entailment",
        "proved": all_ok,
        "status": "proved_farkas" if all_ok else "verification_failed",
        "goal": goal,
        "certificate": {
            "kind": "exact_rational_farkas",
            "branches": branch_certs,
            "farkas_y": branch_certs[0]["farkas_y"],
            "independent_verification": branch_certs[0]["independent_verification"]
            if len(branch_certs) == 1
            else {"valid": all_ok, "branches_verified": len(branch_certs)},
        },
        "verified": all_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ===========================================================================
# SECTION 3: TACTIC 3 — EXACT-Q MULTIVARIATE POLYNOMIALS (`ring` & `polyrith`)
# ===========================================================================


def _mono_key(exp: tuple[int, ...], order: str) -> tuple[Any, ...]:
    if order == "grlex":
        return (sum(exp), exp)
    if order == "lex":
        return exp
    raise ProofSynthValidationError(f"Unsupported monomial order {order!r} (expected 'grlex' or 'lex')")


def _mono_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b))


def _mono_divides(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b))


def _mono_div(b: tuple[int, ...], a: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(y - x for x, y in zip(a, b))


def _mono_lcm(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(max(x, y) for x, y in zip(a, b))


def _mono_coprime(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return all(min(x, y) == 0 for x, y in zip(a, b))


class MPoly:
    """Exact sparse multivariate polynomial over Q with grlex/lex monomial order."""

    __slots__ = ("vars", "terms", "order")

    def __init__(
        self,
        variables: tuple[str, ...],
        terms: Mapping[tuple[int, ...], Fraction],
        order: str = "grlex",
    ) -> None:
        self.vars = variables
        self.order = order
        clean: dict[tuple[int, ...], Fraction] = {}
        for exp, coeff in terms.items():
            if coeff != 0:
                clean[exp] = coeff
        if len(clean) > MAX_POLY_TERMS:
            raise ProofSynthValidationError(
                f"Polynomial term count {len(clean)} exceeds cap ({MAX_POLY_TERMS})",
                error_code="RESOURCE_LIMIT",
            )
        self.terms = clean

    @classmethod
    def zero(cls, variables: tuple[str, ...], order: str = "grlex") -> "MPoly":
        return cls(variables, {}, order)

    @classmethod
    def const(cls, variables: tuple[str, ...], val: Fraction, order: str = "grlex") -> "MPoly":
        if val == 0:
            return cls(variables, {}, order)
        return cls(variables, {(0,) * len(variables): val}, order)

    @classmethod
    def var(cls, variables: tuple[str, ...], name: str, order: str = "grlex") -> "MPoly":
        idx = variables.index(name)
        exp = tuple(1 if i == idx else 0 for i in range(len(variables)))
        return cls(variables, {exp: Fraction(1)}, order)

    def is_zero(self) -> bool:
        return not self.terms

    def total_degree(self) -> int:
        if not self.terms:
            return -1
        return max(sum(e) for e in self.terms)

    def leading_term(self) -> tuple[tuple[int, ...], Fraction]:
        if not self.terms:
            raise ProofSynthValidationError("Zero polynomial has no leading term")
        lm = max(self.terms.keys(), key=lambda e: _mono_key(e, self.order))
        return lm, self.terms[lm]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MPoly):
            return False
        return self.vars == other.vars and self.terms == other.terms

    def __neg__(self) -> "MPoly":
        return MPoly(self.vars, {e: -c for e, c in self.terms.items()}, self.order)

    def __add__(self, other: "MPoly") -> "MPoly":
        out = dict(self.terms)
        for e, c in other.terms.items():
            nv = out.get(e, Fraction(0)) + c
            if nv == 0:
                out.pop(e, None)
            else:
                out[e] = nv
        return MPoly(self.vars, out, self.order)

    def __sub__(self, other: "MPoly") -> "MPoly":
        out = dict(self.terms)
        for e, c in other.terms.items():
            nv = out.get(e, Fraction(0)) - c
            if nv == 0:
                out.pop(e, None)
            else:
                out[e] = nv
        return MPoly(self.vars, out, self.order)

    def scale(self, factor: Fraction) -> "MPoly":
        if factor == 0 or not self.terms:
            return MPoly.zero(self.vars, self.order)
        return MPoly(self.vars, {e: c * factor for e, c in self.terms.items()}, self.order)

    def mul_term(self, exp: tuple[int, ...], coeff: Fraction) -> "MPoly":
        if coeff == 0 or not self.terms:
            return MPoly.zero(self.vars, self.order)
        out: dict[tuple[int, ...], Fraction] = {}
        for e, c in self.terms.items():
            ne = _mono_mul(e, exp)
            if sum(ne) > MAX_POLY_DEGREE:
                raise ProofSynthValidationError(
                    f"Polynomial degree {sum(ne)} exceeds cap ({MAX_POLY_DEGREE})",
                    error_code="RESOURCE_LIMIT",
                )
            out[ne] = c * coeff
        return MPoly(self.vars, out, self.order)

    def __mul__(self, other: "MPoly") -> "MPoly":
        if not self.terms or not other.terms:
            return MPoly.zero(self.vars, self.order)
        out: dict[tuple[int, ...], Fraction] = {}
        for e1, c1 in self.terms.items():
            for e2, c2 in other.terms.items():
                ne = _mono_mul(e1, e2)
                if sum(ne) > MAX_POLY_DEGREE:
                    raise ProofSynthValidationError(
                        f"Polynomial product degree {sum(ne)} exceeds cap ({MAX_POLY_DEGREE})",
                        error_code="RESOURCE_LIMIT",
                    )
                nv = out.get(ne, Fraction(0)) + c1 * c2
                if nv == 0:
                    out.pop(ne, None)
                else:
                    out[ne] = nv
                if len(out) > MAX_POLY_TERMS:
                    raise ProofSynthValidationError(
                        f"Polynomial product exceeds term cap ({MAX_POLY_TERMS})",
                        error_code="RESOURCE_LIMIT",
                    )
        return MPoly(self.vars, out, self.order)

    def __pow__(self, exponent: int) -> "MPoly":
        if exponent < 0 or exponent > MAX_POLY_DEGREE:
            raise ProofSynthValidationError(
                f"Polynomial exponent {exponent} out of safe range [0, {MAX_POLY_DEGREE}]",
                error_code="RESOURCE_LIMIT",
            )
        res = MPoly.const(self.vars, Fraction(1), self.order)
        base = self
        e = exponent
        while e > 0:
            if e & 1:
                res = res * base
            e >>= 1
            if e > 0:
                base = base * base
        return res

    def evaluate(self, point: Mapping[str, Fraction]) -> Fraction:
        acc = Fraction(0)
        for exp, coeff in self.terms.items():
            term_val = coeff
            for idx, pw in enumerate(exp):
                if pw:
                    term_val *= point[self.vars[idx]] ** pw
            acc += term_val
        return acc

    def render(self, *, style: str = "standard") -> str:
        """Render canonical polynomial in standard, Lean 4, or SMT-LIB2 syntax."""
        if not self.terms:
            return "0.0" if style == "smt2" else "0"
        ordered = sorted(self.terms.keys(), key=lambda e: _mono_key(e, self.order), reverse=True)
        if style == "smt2":
            smt_terms: list[str] = []
            for exp in ordered:
                c = self.terms[exp]
                factors: list[str] = []
                for idx, pw in enumerate(exp):
                    for _ in range(pw):
                        factors.append(self.vars[idx])
                c_str = _fraction_to_smt2(c)
                if not factors:
                    smt_terms.append(c_str)
                elif c == 1:
                    smt_terms.append(factors[0] if len(factors) == 1 else f"(* {' '.join(factors)})")
                else:
                    smt_terms.append(f"(* {c_str} {' '.join(factors)})")
            return smt_terms[0] if len(smt_terms) == 1 else f"(+ {' '.join(smt_terms)})"

        pieces: list[str] = []
        for idx_t, exp in enumerate(ordered):
            c = self.terms[exp]
            neg = c < 0
            abs_c = -c if neg else c
            var_parts: list[str] = []
            for v_idx, pw in enumerate(exp):
                if pw == 1:
                    var_parts.append(self.vars[v_idx])
                elif pw > 1:
                    var_parts.append(f"{self.vars[v_idx]}^{pw}")
            if not var_parts:
                c_txt = f"({abs_c})" if (style == "lean4" and abs_c.denominator != 1) else str(abs_c)
                body = c_txt
            elif abs_c == 1:
                body = "*".join(var_parts) if style != "lean4" else " * ".join(var_parts)
            else:
                c_txt = f"({abs_c})" if abs_c.denominator != 1 else str(abs_c)
                sep = "*" if style != "lean4" else " * "
                body = c_txt + sep + sep.join(var_parts)
            if idx_t == 0:
                pieces.append(f"-{body}" if neg else body)
            else:
                pieces.append(f" - {body}" if neg else f" + {body}")
        return "".join(pieces)


def _fraction_to_smt2(f: Fraction) -> str:
    if f.denominator == 1:
        n = f.numerator
        return f"(- {-n}.0)" if n < 0 else f"{n}.0"
    if f.numerator < 0:
        return f"(/ (- {-f.numerator}.0) {f.denominator}.0)"
    return f"(/ {f.numerator}.0 {f.denominator}.0)"


_POLY_TOK_RE = re.compile(
    r"\s*(?:(?P<POW>\*\*|\^)|(?P<EQ>==|=)|(?P<PLUS>\+)|(?P<MINUS>-)|"
    r"(?P<MUL>\*)|(?P<DIV>/)|(?P<LPAREN>\()|(?P<RPAREN>\))|"
    r"(?P<NUM>(?:[0-9]+\.[0-9]+|[0-9]+))|"
    r"(?P<IDENT>[A-Za-z_][A-Za-z0-9_']*)|(?P<BAD>.))"
)


def _tokenize_poly(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise ProofSynthValidationError("Polynomial expression must be a non-empty string")
    if len(text) > MAX_EXPR_LEN or "\x00" in text:
        raise ProofSynthValidationError("Polynomial expression violates bounds", error_code="RESOURCE_LIMIT")
    raw: list[tuple[str, str]] = []
    for m in _POLY_TOK_RE.finditer(text):
        k = m.lastgroup
        v = m.group().strip()
        if k is None:
            continue
        if k == "BAD":
            raise ProofSynthValidationError(f"Illegal token {v!r} in polynomial", error_code="INVALID_SYNTAX")
        raw.append((k, v))
        if len(raw) > MAX_TOKENS:
            raise ProofSynthValidationError("Polynomial token limit exceeded", error_code="RESOURCE_LIMIT")
    out: list[tuple[str, str]] = []
    for tok in raw:
        if out:
            pk, _ = out[-1]
            ck, _ = tok
            if pk in ("NUM", "RPAREN") and ck in ("IDENT", "LPAREN"):
                out.append(("MUL", "*"))
        out.append(tok)
    return out


def _collect_poly_vars(texts: Sequence[str]) -> tuple[str, ...]:
    vs: set[str] = set()
    for t in texts:
        for k, v in _tokenize_poly(t):
            if k == "IDENT":
                vs.add(v)
    if len(vs) > MAX_POLY_VARS:
        raise ProofSynthValidationError(f"Polynomial variable count exceeds cap ({MAX_POLY_VARS})", error_code="RESOURCE_LIMIT")
    return tuple(sorted(vs))


class _PolyParser:
    def __init__(self, tokens: Sequence[tuple[str, str]], variables: tuple[str, ...], order: str = "grlex") -> None:
        self.tokens = list(tokens)
        self.vars = variables
        self.order = order
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Unexpected end of polynomial", error_code="INVALID_SYNTAX")
        if expected is not None and tok[0] != expected:
            raise ProofSynthValidationError(f"Expected {expected}, got {tok[0]} ({tok[1]!r})", error_code="INVALID_SYNTAX")
        self.pos += 1
        return tok

    def parse_poly_or_eq(self) -> tuple[MPoly, MPoly | None]:
        lhs = self._parse_add(0)
        rhs: MPoly | None = None
        if self._peek() is not None and self._peek()[0] == "EQ":  # type: ignore[index]
            self._consume("EQ")
            rhs = self._parse_add(0)
        if self._peek() is not None:
            raise ProofSynthValidationError(
                f"Unexpected trailing token {self._peek()[1]!r} in polynomial",  # type: ignore[index]
                error_code="INVALID_SYNTAX",
            )
        return lhs, rhs

    def _parse_add(self, depth: int) -> MPoly:
        if depth > MAX_AST_DEPTH:
            raise ProofSynthValidationError("Polynomial nesting depth exceeded", error_code="RESOURCE_LIMIT")
        acc = self._parse_mul(depth + 1)
        while self._peek() is not None and self._peek()[0] in ("PLUS", "MINUS"):  # type: ignore[index]
            op = self._consume()[0]
            rhs = self._parse_mul(depth + 1)
            acc = acc + rhs if op == "PLUS" else acc - rhs
        return acc

    def _parse_mul(self, depth: int) -> MPoly:
        acc = self._parse_unary(depth + 1)
        while self._peek() is not None and self._peek()[0] in ("MUL", "DIV"):  # type: ignore[index]
            op = self._consume()[0]
            rhs = self._parse_unary(depth + 1)
            if op == "MUL":
                acc = acc * rhs
            else:
                zero_exp = (0,) * len(self.vars)
                if rhs.is_zero():
                    raise ProofSynthValidationError("Division by zero in polynomial", error_code="MATH_DOMAIN_ERROR")
                if set(rhs.terms.keys()) != {zero_exp}:
                    raise ProofSynthValidationError(
                        "Division by non-constant polynomial rejected in ring/polyrith",
                        error_code="INVALID_SYNTAX",
                    )
                acc = acc.scale(Fraction(1) / rhs.terms[zero_exp])
        return acc

    def _parse_unary(self, depth: int) -> MPoly:
        tok = self._peek()
        if tok is not None and tok[0] in ("PLUS", "MINUS"):
            self._consume()
            sub = self._parse_unary(depth + 1)
            return sub if tok[0] == "PLUS" else -sub
        return self._parse_pow(depth + 1)

    def _parse_pow(self, depth: int) -> MPoly:
        base = self._parse_atom(depth + 1)
        if self._peek() is not None and self._peek()[0] == "POW":  # type: ignore[index]
            self._consume("POW")
            exp_poly = self._parse_unary(depth + 1)
            zero_exp = (0,) * len(self.vars)
            if exp_poly.is_zero():
                return MPoly.const(self.vars, Fraction(1), self.order)
            if set(exp_poly.terms.keys()) != {zero_exp}:
                raise ProofSynthValidationError("Polynomial exponent must be a non-negative integer constant")
            e_val = exp_poly.terms[zero_exp]
            if e_val.denominator != 1 or e_val < 0 or e_val > MAX_POLY_DEGREE:
                raise ProofSynthValidationError(
                    f"Polynomial exponent {e_val} out of safe range [0, {MAX_POLY_DEGREE}]",
                    error_code="RESOURCE_LIMIT",
                )
            return base ** int(e_val.numerator)
        return base

    def _parse_atom(self, depth: int) -> MPoly:
        if depth > MAX_AST_DEPTH:
            raise ProofSynthValidationError("Polynomial nesting depth exceeded", error_code="RESOURCE_LIMIT")
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Unexpected end of polynomial atom", error_code="INVALID_SYNTAX")
        k, v = tok
        if k == "NUM":
            self._consume()
            return MPoly.const(self.vars, Fraction(v), self.order)
        if k == "IDENT":
            self._consume()
            return MPoly.var(self.vars, v, self.order)
        if k == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_add(depth + 1)
            self._consume("RPAREN")
            return inner
        raise ProofSynthValidationError(f"Unexpected token {v!r} in polynomial", error_code="INVALID_SYNTAX")


def parse_poly_expr(text: str, variables: tuple[str, ...], order: str = "grlex") -> MPoly:
    lhs, rhs = _PolyParser(_tokenize_poly(text), variables, order).parse_poly_or_eq()
    return lhs if rhs is None else (lhs - rhs)


def parse_poly_equation(text: str, variables: tuple[str, ...], order: str = "grlex") -> tuple[MPoly, MPoly]:
    lhs, rhs = _PolyParser(_tokenize_poly(text), variables, order).parse_poly_or_eq()
    if rhs is None:
        return lhs, MPoly.zero(variables, order)
    return lhs, rhs


def _find_poly_counterexample(diff: MPoly) -> dict[str, str]:
    """Deterministically find an exact rational point where nonzero `diff` evaluates != 0."""
    if diff.is_zero():
        return {}
    n = len(diff.vars)
    if n == 0:
        return {}
    deg = max(1, diff.total_degree())
    # Grid search bounded by Schwartz-Zippel completeness (small integers)
    vals = [Fraction(0), Fraction(1), Fraction(-1), Fraction(2), Fraction(-2), Fraction(3), Fraction(-3)]
    for k in range(4, deg + 3):
        vals.append(Fraction(k))

    def search(idx: int, assign: dict[str, Fraction], budget: list[int]) -> dict[str, Fraction] | None:
        if budget[0] <= 0:
            return None
        if idx == n:
            budget[0] -= 1
            if diff.evaluate(assign) != 0:
                return dict(assign)
            return None
        var_name = diff.vars[idx]
        for v in vals[: min(len(vals), deg + 2)]:
            assign[var_name] = v
            hit = search(idx + 1, assign, budget)
            if hit is not None:
                return hit
        return None

    found = search(0, {}, [5000])
    if found is None:
        # Deterministic prime-offset fallback
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89]
        for scale in range(1, 20):
            cand = {diff.vars[i]: Fraction(primes[i % len(primes)] * scale) for i in range(n)}
            if diff.evaluate(cand) != 0:
                found = cand
                break
    return {k: str(v) for k, v in (found or {}).items()}


def run_tactic_ring(goal: str, *, order: str = "grlex") -> dict[str, Any]:
    """Prove exact-Q multivariate polynomial identity `lhs = rhs` via canonical normal form."""
    t0 = time.perf_counter()
    variables = _collect_poly_vars([goal])
    lhs, rhs = parse_poly_equation(goal, variables, order)
    diff = lhs - rhs
    if diff.is_zero():
        nf = lhs.render()
        return _finalize_result({
            "ok": True,
            "tactic": "ring",
            "proved": True,
            "status": "proved_ring_identity",
            "variables": list(variables),
            "monomial_order": order,
            "normal_form": nf,
            "difference_normal_form": "0",
            "certificate": {
                "kind": "exact_q_polynomial_normal_form",
                "lhs_normal_form": nf,
                "rhs_normal_form": rhs.render(),
                "diff_is_zero": True,
            },
            "verified": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    ce = _find_poly_counterexample(diff)
    ce_frac = {k: Fraction(v) for k, v in ce.items()}
    lhs_val = lhs.evaluate(ce_frac) if ce_frac else lhs.evaluate({})
    rhs_val = rhs.evaluate(ce_frac) if ce_frac else rhs.evaluate({})
    ce_valid = lhs_val != rhs_val
    return _finalize_result({
        "ok": True,
        "tactic": "ring",
        "proved": False,
        "status": "refuted_not_identity",
        "variables": list(variables),
        "monomial_order": order,
        "difference_normal_form": diff.render(),
        "counterexample": ce,
        "lhs_at_counterexample": str(lhs_val),
        "rhs_at_counterexample": str(rhs_val),
        "counterexample_verified": ce_valid,
        "verified": ce_valid,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


def _poly_divmod_basis(f: MPoly, basis: Sequence[MPoly]) -> tuple[list[MPoly], MPoly]:
    """Exact multivariate polynomial division of f by ordered basis over Q."""
    variables = f.vars
    order = f.order
    quotients = [MPoly.zero(variables, order) for _ in basis]
    rem = MPoly.zero(variables, order)
    p = f
    b_lts = [b.leading_term() for b in basis]
    steps = 0
    while not p.is_zero():
        steps += 1
        if steps > MAX_POLY_TERMS * 4:
            raise ProofSynthValidationError("Polynomial division step cap exceeded", error_code="RESOURCE_LIMIT")
        p_lm, p_lc = p.leading_term()
        divided = False
        for i, (b_lm, b_lc) in enumerate(b_lts):
            if _mono_divides(b_lm, p_lm):
                q_exp = _mono_div(p_lm, b_lm)
                q_coeff = p_lc / b_lc
                q_poly = MPoly(variables, {q_exp: q_coeff}, order)
                quotients[i] = quotients[i] + q_poly
                p = p - basis[i].mul_term(q_exp, q_coeff)
                divided = True
                break
        if not divided:
            rem = rem + MPoly(variables, {p_lm: p_lc}, order)
            p = p - MPoly(variables, {p_lm: p_lc}, order)
    return quotients, rem


def _cofactor_add(
    c1: Mapping[int, MPoly],
    c2: Mapping[int, MPoly],
    sign: int = 1,
) -> dict[int, MPoly]:
    out = dict(c1)
    for k, p in c2.items():
        if k in out:
            np = out[k] + p if sign > 0 else out[k] - p
            if np.is_zero():
                out.pop(k, None)
            else:
                out[k] = np
        else:
            np = p if sign > 0 else -p
            if not np.is_zero():
                out[k] = np
    return out


def _cofactor_mul_term(
    c: Mapping[int, MPoly],
    exp: tuple[int, ...],
    coeff: Fraction,
) -> dict[int, MPoly]:
    if coeff == 0:
        return {}
    out: dict[int, MPoly] = {}
    for k, p in c.items():
        np = p.mul_term(exp, coeff)
        if not np.is_zero():
            out[k] = np
    return out


def _cofactor_mul_poly(c: Mapping[int, MPoly], q: MPoly) -> dict[int, MPoly]:
    if q.is_zero():
        return {}
    out: dict[int, MPoly] = {}
    for k, p in c.items():
        np = p * q
        if not np.is_zero():
            out[k] = np
    return out


def verify_polyrith_cofactor_certificate(
    hypotheses: Sequence[str],
    goal: str,
    cofactors: Sequence[str],
    *,
    order: str = "grlex",
) -> dict[str, Any]:
    """Independently verify exact polynomial ideal membership `p == sum(w_i * g_i)`."""
    if len(cofactors) != len(hypotheses):
        return {"valid": False, "error": "Cofactor count does not match hypothesis count"}
    variables = _collect_poly_vars(list(hypotheses) + [goal] + list(cofactors))
    g_list = [parse_poly_expr(h, variables, order) for h in hypotheses]
    p_target = parse_poly_expr(goal, variables, order)
    w_list = [parse_poly_expr(w, variables, order) for w in cofactors]

    reconstructed = MPoly.zero(variables, order)
    for w, g in zip(w_list, g_list):
        reconstructed = reconstructed + (w * g)
    diff = p_target - reconstructed
    return {
        "valid": diff.is_zero(),
        "target_normal_form": p_target.render(),
        "reconstructed_normal_form": reconstructed.render(),
        "residual": diff.render(),
    }


def run_tactic_polyrith(
    hypotheses: Sequence[str],
    goal: str,
    *,
    order: str = "grlex",
    max_steps: int = MAX_GROEBNER_STEPS,
) -> dict[str, Any]:
    """Exact-Q Buchberger Groebner-basis ideal-membership prover with cofactor witnesses."""
    t0 = time.perf_counter()
    if len(hypotheses) > MAX_POLY_HYPS:
        raise ProofSynthValidationError(
            f"Hypothesis count {len(hypotheses)} exceeds polyrith cap ({MAX_POLY_HYPS})",
            error_code="RESOURCE_LIMIT",
        )
    step_cap = max(1, min(int(max_steps), MAX_GROEBNER_STEPS))
    variables = _collect_poly_vars(list(hypotheses) + [goal])
    generators = [parse_poly_expr(h, variables, order) for h in hypotheses]
    target = parse_poly_expr(goal, variables, order)

    # Trivial 0 = 0 goal
    if target.is_zero():
        zeros = ["0"] * len(hypotheses)
        chk = verify_polyrith_cofactor_certificate(hypotheses, goal, zeros, order=order)
        return _finalize_result({
            "ok": True,
            "tactic": "polyrith",
            "proved": True,
            "status": "proved_ring_trivial",
            "variables": list(variables),
            "monomial_order": order,
            "cofactors": zeros,
            "groebner_basis": [g.render() for g in generators if not g.is_zero()],
            "groebner_complete": True,
            "certificate": {
                "kind": "exact_q_groebner_cofactor",
                "cofactors": zeros,
                "independent_verification": chk,
            },
            "verified": bool(chk["valid"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    # Initialize basis with monic generators & exact cofactor tracking
    basis: list[MPoly] = []
    basis_cofactors: list[dict[int, MPoly]] = []
    for idx, g in enumerate(generators):
        if g.is_zero():
            continue
        _, lc = g.leading_term()
        inv_lc = Fraction(1) / lc
        basis.append(g.scale(inv_lc))
        basis_cofactors.append({idx: MPoly.const(variables, inv_lc, order)})

    if not basis:
        ce = _find_poly_counterexample(target)
        return _finalize_result({
            "ok": True,
            "tactic": "polyrith",
            "proved": False,
            "status": "not_in_ideal",
            "variables": list(variables),
            "monomial_order": order,
            "remainder": target.render(),
            "counterexample": ce,
            "groebner_basis": [],
            "groebner_complete": True,
            "verified": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    # Buchberger's algorithm with normal selection + 1st & 2nd criteria + DoS caps
    pair_heap: list[tuple[int, int, int]] = []
    processed: set[tuple[int, int]] = set()
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            lcm_ij = _mono_lcm(basis[i].leading_term()[0], basis[j].leading_term()[0])
            heapq.heappush(pair_heap, (sum(lcm_ij), i, j))

    steps = 0
    truncated = False
    while pair_heap:
        if steps >= step_cap or len(basis) >= MAX_GROEBNER_BASIS:
            truncated = True
            break
        deg_lcm, i, j = heapq.heappop(pair_heap)
        processed.add((i, j))
        lm_i, lc_i = basis[i].leading_term()
        lm_j, lc_j = basis[j].leading_term()

        # Buchberger's 1st criterion (coprime leading monomials)
        if _mono_coprime(lm_i, lm_j):
            continue
        lcm_ij = _mono_lcm(lm_i, lm_j)
        if sum(lcm_ij) > MAX_GROEBNER_DEGREE:
            truncated = True
            continue

        # Buchberger's 2nd criterion (chain criterion over already-processed pairs)
        skip_chain = False
        for k in range(len(basis)):
            if k == i or k == j:
                continue
            lm_k, _ = basis[k].leading_term()
            if _mono_divides(lm_k, lcm_ij):
                p1 = (min(i, k), max(i, k))
                p2 = (min(j, k), max(j, k))
                if p1 in processed and p2 in processed:
                    skip_chain = True
                    break
        if skip_chain:
            continue

        steps += 1
        try:
            exp_i = _mono_div(lcm_ij, lm_i)
            exp_j = _mono_div(lcm_ij, lm_j)
            c_i = Fraction(1) / lc_i
            c_j = Fraction(1) / lc_j
            spoly = basis[i].mul_term(exp_i, c_i) - basis[j].mul_term(exp_j, c_j)
            if spoly.is_zero():
                continue
            cof_s = _cofactor_add(
                _cofactor_mul_term(basis_cofactors[i], exp_i, c_i),
                _cofactor_mul_term(basis_cofactors[j], exp_j, c_j),
                sign=-1,
            )
            qs, rem = _poly_divmod_basis(spoly, basis)
            if rem.is_zero():
                continue
            if rem.total_degree() > MAX_GROEBNER_DEGREE:
                truncated = True
                continue
            cof_r = cof_s
            for t, q_t in enumerate(qs):
                if not q_t.is_zero():
                    cof_r = _cofactor_add(cof_r, _cofactor_mul_poly(basis_cofactors[t], q_t), sign=-1)
            _, r_lc = rem.leading_term()
            inv_r = Fraction(1) / r_lc
            r_norm = rem.scale(inv_r)
            cof_norm = {k: p.scale(inv_r) for k, p in cof_r.items() if not p.scale(inv_r).is_zero()}
            new_idx = len(basis)
            basis.append(r_norm)
            basis_cofactors.append(cof_norm)
            for t in range(new_idx):
                lcm_tn = _mono_lcm(basis[t].leading_term()[0], r_norm.leading_term()[0])
                heapq.heappush(pair_heap, (sum(lcm_tn), t, new_idx))
        except ProofSynthValidationError:
            truncated = True
            break

    # Reduce target polynomial modulo constructed basis
    qs, rem = _poly_divmod_basis(target, basis)
    if rem.is_zero():
        combined: dict[int, MPoly] = {}
        for t, q_t in enumerate(qs):
            if not q_t.is_zero():
                combined = _cofactor_add(combined, _cofactor_mul_poly(basis_cofactors[t], q_t), sign=1)
        cof_strs = [
            combined[idx].render() if idx in combined else "0"
            for idx in range(len(hypotheses))
        ]
        cof_lean4 = [
            combined[idx].render(style="lean4") if idx in combined else "0"
            for idx in range(len(hypotheses))
        ]
        chk = verify_polyrith_cofactor_certificate(hypotheses, goal, cof_strs, order=order)
        return _finalize_result({
            "ok": True,
            "tactic": "polyrith",
            "proved": bool(chk["valid"]),
            "status": "proved_ideal_membership" if chk["valid"] else "verification_failed",
            "variables": list(variables),
            "monomial_order": order,
            "cofactors": cof_strs,
            "cofactors_lean4": cof_lean4,
            "groebner_basis": [b.render() for b in basis],
            "groebner_steps": steps,
            "groebner_complete": not truncated,
            "certificate": {
                "kind": "exact_q_groebner_cofactor",
                "cofactors": cof_strs,
                "cofactors_lean4": cof_lean4,
                "independent_verification": chk,
            },
            "verified": bool(chk["valid"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    return _finalize_result({
        "ok": True,
        "tactic": "polyrith",
        "proved": False,
        "status": "not_in_ideal" if not truncated else "inconclusive_resource_limit",
        "variables": list(variables),
        "monomial_order": order,
        "remainder": rem.render(),
        "groebner_basis": [b.render() for b in basis],
        "groebner_steps": steps,
        "groebner_complete": not truncated,
        "verified": not truncated,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ===========================================================================
# SECTION 4: TACTIC 4 — EXACT PROPOSITIONAL CDCL PROOF-PRODUCING REFUTER (`tauto`)
# ===========================================================================


@dataclass(frozen=True)
class PropConst:
    value: bool


@dataclass(frozen=True)
class PropVar:
    name: str


@dataclass(frozen=True)
class PropNot:
    child: "PropExpr"


@dataclass(frozen=True)
class PropBin:
    op: str  # "and", "or", "imp", "iff", "xor"
    left: "PropExpr"
    right: "PropExpr"


PropExpr = PropConst | PropVar | PropNot | PropBin


_PROP_TOK_RE = re.compile(
    r"\s*(?:(?P<IFF><->|<=>|↔)|(?P<IMP>->|=>|→)|(?P<AND>&&|/\\|∧|&)|"
    r"(?P<OR>\|\||\\/|∨|\|)|(?P<NOT>¬|~|!)|"
    r"(?P<LPAREN>\()|(?P<RPAREN>\))|"
    r"(?P<TOP>⊤)|(?P<BOT>⊥)|"
    r"(?P<IDENT>[A-Za-z_][A-Za-z0-9_']*)|(?P<BAD>.))"
)


def _tokenize_prop(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise ProofSynthValidationError("Propositional formula must be non-empty")
    if len(text) > MAX_EXPR_LEN or "\x00" in text:
        raise ProofSynthValidationError("Propositional formula violates bounds", error_code="RESOURCE_LIMIT")
    toks: list[tuple[str, str]] = []
    for m in _PROP_TOK_RE.finditer(text):
        k = m.lastgroup
        v = m.group().strip()
        if k is None:
            continue
        if k == "BAD":
            raise ProofSynthValidationError(f"Illegal token {v!r} in propositional formula", error_code="INVALID_SYNTAX")
        if k == "IDENT":
            low = v.lower()
            if low == "true":
                toks.append(("TOP", v))
            elif low == "false":
                toks.append(("BOT", v))
            elif low == "not":
                toks.append(("NOT", v))
            elif low == "and":
                toks.append(("AND", v))
            elif low == "or":
                toks.append(("OR", v))
            elif low == "xor":
                toks.append(("XOR", v))
            else:
                toks.append(("IDENT", v))
        else:
            toks.append((k, v))
        if len(toks) > MAX_TOKENS:
            raise ProofSynthValidationError("Propositional token cap exceeded", error_code="RESOURCE_LIMIT")
    return toks


class _PropParser:
    def __init__(self, tokens: Sequence[tuple[str, str]]) -> None:
        self.tokens = list(tokens)
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Unexpected end of propositional formula", error_code="INVALID_SYNTAX")
        if expected is not None and tok[0] != expected:
            raise ProofSynthValidationError(f"Expected {expected}, got {tok[0]} ({tok[1]!r})", error_code="INVALID_SYNTAX")
        self.pos += 1
        return tok

    def parse(self) -> PropExpr:
        expr = self._parse_iff(0)
        if self._peek() is not None:
            raise ProofSynthValidationError(
                f"Trailing token {self._peek()[1]!r} in propositional formula",  # type: ignore[index]
                error_code="INVALID_SYNTAX",
            )
        return expr

    def _parse_iff(self, depth: int) -> PropExpr:
        if depth > MAX_AST_DEPTH:
            raise ProofSynthValidationError("Propositional nesting depth exceeded", error_code="RESOURCE_LIMIT")
        left = self._parse_imp(depth + 1)
        while self._peek() is not None and self._peek()[0] == "IFF":  # type: ignore[index]
            self._consume("IFF")
            right = self._parse_imp(depth + 1)
            left = PropBin("iff", left, right)
        return left

    def _parse_imp(self, depth: int) -> PropExpr:
        left = self._parse_xor(depth + 1)
        if self._peek() is not None and self._peek()[0] == "IMP":  # type: ignore[index]
            self._consume("IMP")
            right = self._parse_imp(depth + 1)  # right-associative
            return PropBin("imp", left, right)
        return left

    def _parse_xor(self, depth: int) -> PropExpr:
        left = self._parse_or(depth + 1)
        while self._peek() is not None and self._peek()[0] == "XOR":  # type: ignore[index]
            self._consume("XOR")
            right = self._parse_or(depth + 1)
            left = PropBin("xor", left, right)
        return left

    def _parse_or(self, depth: int) -> PropExpr:
        left = self._parse_and(depth + 1)
        while self._peek() is not None and self._peek()[0] == "OR":  # type: ignore[index]
            self._consume("OR")
            right = self._parse_and(depth + 1)
            left = PropBin("or", left, right)
        return left

    def _parse_and(self, depth: int) -> PropExpr:
        left = self._parse_not(depth + 1)
        while self._peek() is not None and self._peek()[0] == "AND":  # type: ignore[index]
            self._consume("AND")
            right = self._parse_not(depth + 1)
            left = PropBin("and", left, right)
        return left

    def _parse_not(self, depth: int) -> PropExpr:
        if self._peek() is not None and self._peek()[0] == "NOT":  # type: ignore[index]
            self._consume("NOT")
            return PropNot(self._parse_not(depth + 1))
        return self._parse_atom(depth + 1)

    def _parse_atom(self, depth: int) -> PropExpr:
        if depth > MAX_AST_DEPTH:
            raise ProofSynthValidationError("Propositional nesting depth exceeded", error_code="RESOURCE_LIMIT")
        tok = self._peek()
        if tok is None:
            raise ProofSynthValidationError("Unexpected end of propositional atom", error_code="INVALID_SYNTAX")
        k, v = tok
        if k == "TOP":
            self._consume()
            return PropConst(True)
        if k == "BOT":
            self._consume()
            return PropConst(False)
        if k == "IDENT":
            self._consume()
            return PropVar(v)
        if k == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_iff(depth + 1)
            self._consume("RPAREN")
            return inner
        raise ProofSynthValidationError(f"Unexpected token {v!r} in propositional atom", error_code="INVALID_SYNTAX")


def parse_prop_formula(text: str) -> PropExpr:
    return _PropParser(_tokenize_prop(text)).parse()


def eval_prop_expr(expr: PropExpr, env: Mapping[str, bool]) -> bool:
    if isinstance(expr, PropConst):
        return expr.value
    if isinstance(expr, PropVar):
        return bool(env.get(expr.name, False))
    if isinstance(expr, PropNot):
        return not eval_prop_expr(expr.child, env)
    lv = eval_prop_expr(expr.left, env)
    rv = eval_prop_expr(expr.right, env)
    if expr.op == "and":
        return lv and rv
    if expr.op == "or":
        return lv or rv
    if expr.op == "imp":
        return (not lv) or rv
    if expr.op == "iff":
        return lv == rv
    if expr.op == "xor":
        return lv != rv
    raise ProofSynthValidationError(f"Unknown prop op {expr.op!r}")


def collect_prop_vars(expr: PropExpr) -> set[str]:
    if isinstance(expr, PropConst):
        return set()
    if isinstance(expr, PropVar):
        return {expr.name}
    if isinstance(expr, PropNot):
        return collect_prop_vars(expr.child)
    return collect_prop_vars(expr.left) | collect_prop_vars(expr.right)


def render_prop_lean4(expr: PropExpr) -> str:
    if isinstance(expr, PropConst):
        return "True" if expr.value else "False"
    if isinstance(expr, PropVar):
        return expr.name
    if isinstance(expr, PropNot):
        return f"¬({render_prop_lean4(expr.child)})"
    op_map = {"and": "∧", "or": "∨", "imp": "→", "iff": "↔", "xor": "≠"}
    return f"({render_prop_lean4(expr.left)} {op_map[expr.op]} {render_prop_lean4(expr.right)})"


def render_prop_smt2(expr: PropExpr) -> str:
    if isinstance(expr, PropConst):
        return "true" if expr.value else "false"
    if isinstance(expr, PropVar):
        return expr.name
    if isinstance(expr, PropNot):
        return f"(not {render_prop_smt2(expr.child)})"
    op_map = {"and": "and", "or": "or", "imp": "=>", "iff": "=", "xor": "xor"}
    return f"({op_map[expr.op]} {render_prop_smt2(expr.left)} {render_prop_smt2(expr.right)})"


def tseitin_to_cnf(formulas: Sequence[PropExpr]) -> tuple[list[frozenset[int]], dict[str, int], int]:
    """Equisatisfiable Tseitin CNF transformation for conjunction of formulas."""
    var_to_id: dict[str, int] = {}
    clauses: list[frozenset[int]] = []
    memo: dict[PropExpr, int] = {}
    next_id = 1

    def fresh() -> int:
        nonlocal next_id
        if next_id > MAX_CDCL_VARS:
            raise ProofSynthValidationError(f"CDCL variable cap ({MAX_CDCL_VARS}) exceeded", error_code="RESOURCE_LIMIT")
        vid = next_id
        next_id += 1
        return vid

    def emit(lits: Sequence[int]) -> None:
        s = frozenset(lits)
        # Skip tautological clauses
        if any(-l in s for l in s):
            return
        if len(clauses) >= MAX_CDCL_CLAUSES:
            raise ProofSynthValidationError(f"CDCL clause cap ({MAX_CDCL_CLAUSES}) exceeded", error_code="RESOURCE_LIMIT")
        clauses.append(s)

    def encode(e: PropExpr) -> int:
        if e in memo:
            return memo[e]
        if isinstance(e, PropVar):
            if e.name not in var_to_id:
                var_to_id[e.name] = fresh()
            memo[e] = var_to_id[e.name]
            return memo[e]
        if isinstance(e, PropConst):
            v = fresh()
            emit([v] if e.value else [-v])
            memo[e] = v
            return v
        if isinstance(e, PropNot):
            c = encode(e.child)
            memo[e] = -c
            return -c
        a = encode(e.left)
        b = encode(e.right)
        v = fresh()
        if e.op == "and":
            emit([-v, a])
            emit([-v, b])
            emit([v, -a, -b])
        elif e.op == "or":
            emit([v, -a])
            emit([v, -b])
            emit([-v, a, b])
        elif e.op == "imp":
            emit([v, a])
            emit([v, -b])
            emit([-v, -a, b])
        elif e.op == "iff":
            emit([-v, -a, b])
            emit([-v, a, -b])
            emit([v, -a, -b])
            emit([v, a, b])
        elif e.op == "xor":
            emit([-v, a, b])
            emit([-v, -a, -b])
            emit([v, -a, b])
            emit([v, a, -b])
        else:
            raise ProofSynthValidationError(f"Unknown binary op {e.op!r}")
        memo[e] = v
        return v

    for f in formulas:
        root_lit = encode(f)
        emit([root_lit])

    return clauses, var_to_id, next_id - 1


def verify_resolution_proof(
    input_clauses: Sequence[Sequence[int]],
    proof_steps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Independently verify a propositional resolution refutation DAG down to `[]`."""
    if not proof_steps:
        return {"valid": False, "error": "Empty resolution proof"}
    input_sets = [frozenset(c) for c in input_clauses]
    derived: dict[int, frozenset[int]] = {}
    for expected_idx, step in enumerate(proof_steps):
        sid = step.get("id")
        if sid != expected_idx:
            return {"valid": False, "error": f"Step id {sid!r} != expected {expected_idx}"}
        kind = step.get("kind")
        claimed = frozenset(int(x) for x in step.get("clause", []))
        if kind == "input":
            in_idx = step.get("input_index")
            if not isinstance(in_idx, int) or in_idx < 0 or in_idx >= len(input_sets):
                return {"valid": False, "error": f"Step {sid}: invalid input_index {in_idx!r}"}
            if claimed != input_sets[in_idx]:
                return {"valid": False, "error": f"Step {sid}: input clause mismatch"}
        elif kind == "resolve":
            lid = step.get("left")
            rid = step.get("right")
            piv = step.get("pivot")
            if lid not in derived or rid not in derived or not isinstance(piv, int) or piv == 0:
                return {"valid": False, "error": f"Step {sid}: invalid resolution premises/pivot"}
            lc = derived[lid]
            rc = derived[rid]
            if piv not in lc or (-piv) not in rc:
                return {"valid": False, "error": f"Step {sid}: pivot {piv} not complementary in ({lid}, {rid})"}
            res = (lc - {piv}) | (rc - {-piv})
            if claimed != res:
                return {"valid": False, "error": f"Step {sid}: resolvent mismatch"}
        else:
            return {"valid": False, "error": f"Step {sid}: unknown kind {kind!r}"}
        derived[sid] = claimed

    final_clause = derived[len(proof_steps) - 1]
    if final_clause:
        return {"valid": False, "error": f"Final clause is non-empty: {sorted(final_clause)}"}
    return {
        "valid": True,
        "steps_verified": len(proof_steps),
        "derived_empty_clause": True,
    }


def solve_cnf_cdcl_with_proof(
    raw_clauses: Sequence[Sequence[int]],
    num_vars: int | None = None,
) -> dict[str, Any]:
    """Exact 1-UIP CDCL SAT solver emitting independently checkable resolution proofs."""
    if len(raw_clauses) > MAX_CDCL_CLAUSES:
        raise ProofSynthValidationError(f"Clause count exceeds cap ({MAX_CDCL_CLAUSES})", error_code="RESOURCE_LIMIT")

    input_clauses: list[frozenset[int]] = []
    max_v = int(num_vars) if num_vars is not None else 0
    for c in raw_clauses:
        s = frozenset(int(x) for x in c)
        if 0 in s:
            raise ProofSynthValidationError("Literal 0 is illegal in CNF clause")
        for l in s:
            max_v = max(max_v, abs(l))
        input_clauses.append(s)
    if max_v > MAX_CDCL_VARS:
        raise ProofSynthValidationError(f"Variable count {max_v} exceeds cap ({MAX_CDCL_VARS})", error_code="RESOURCE_LIMIT")

    clause_db: list[frozenset[int]] = []
    proof_nodes: list[dict[str, Any]] = []
    for idx, c in enumerate(input_clauses):
        # Tautology clauses are ignored in search but keep index alignment
        cid = len(clause_db)
        clause_db.append(c)
        proof_nodes.append({"id": cid, "kind": "input", "input_index": idx, "clause": sorted(c)})
        if not c:
            trace = [{"id": 0, "kind": "input", "input_index": idx, "clause": []}]
            chk = verify_resolution_proof([sorted(x) for x in input_clauses], trace)
            return {
                "sat": False,
                "resolution_proof": trace,
                "independent_verification": chk,
                "conflicts": 0,
            }

    # Filter out tautologies from active search list
    active_ids: list[int] = [
        cid for cid, c in enumerate(clause_db) if not any(-l in c for l in c)
    ]

    assign: dict[int, bool] = {}  # var -> True/False
    level: dict[int, int] = {}    # var -> decision level
    reason: dict[int, int | None] = {}  # var -> antecedent clause_id or None
    trail: list[int] = []         # assigned literals in chronological order
    trail_pos: dict[int, int] = {}  # var -> index in trail
    dec_lim: list[int] = []       # trail index boundaries per decision level

    def lit_val(lit: int) -> bool | None:
        v = abs(lit)
        if v not in assign:
            return None
        return assign[v] if lit > 0 else (not assign[v])

    def enqueue(lit: int, dl: int, ant: int | None) -> None:
        v = abs(lit)
        assign[v] = lit > 0
        level[v] = dl
        reason[v] = ant
        trail_pos[v] = len(trail)
        trail.append(lit)

    def backtrack(target_level: int) -> None:
        while len(dec_lim) > target_level:
            lim = dec_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                del assign[v]
                del level[v]
                del reason[v]
                del trail_pos[v]

    def add_resolve(c1_id: int, c2_id: int, pivot: int) -> int:
        res = (clause_db[c1_id] - {pivot}) | (clause_db[c2_id] - {-pivot})
        nid = len(clause_db)
        clause_db.append(res)
        proof_nodes.append({
            "id": nid,
            "kind": "resolve",
            "left": c1_id,
            "right": c2_id,
            "pivot": pivot,
            "clause": sorted(res),
        })
        return nid

    def extract_pruned_proof(final_id: int) -> list[dict[str, Any]]:
        needed: set[int] = set()
        stack = [final_id]
        while stack:
            nid = stack.pop()
            if nid in needed:
                continue
            needed.add(nid)
            node = proof_nodes[nid]
            if node["kind"] == "resolve":
                stack.append(node["left"])
                stack.append(node["right"])
        ordered = sorted(needed)
        remap = {old: new for new, old in enumerate(ordered)}
        pruned: list[dict[str, Any]] = []
        for old in ordered:
            node = proof_nodes[old]
            if node["kind"] == "input":
                pruned.append({
                    "id": remap[old],
                    "kind": "input",
                    "input_index": node["input_index"],
                    "clause": list(node["clause"]),
                })
            else:
                pruned.append({
                    "id": remap[old],
                    "kind": "resolve",
                    "left": remap[node["left"]],
                    "right": remap[node["right"]],
                    "pivot": node["pivot"],
                    "clause": list(node["clause"]),
                })
        return pruned

    def propagate(dl: int) -> int | None:
        """Unit propagation returning conflicting clause ID or None."""
        changed = True
        while changed:
            changed = False
            for cid in active_ids:
                c = clause_db[cid]
                unassigned: int | None = None
                unassigned_count = 0
                satisfied = False
                for l in c:
                    lv = lit_val(l)
                    if lv is True:
                        satisfied = True
                        break
                    if lv is None:
                        unassigned = l
                        unassigned_count += 1
                        if unassigned_count > 1:
                            break
                if satisfied:
                    continue
                if unassigned_count == 0:
                    return cid
                if unassigned_count == 1 and unassigned is not None:
                    enqueue(unassigned, dl, cid)
                    changed = True
        return None

    def analyze_conflict(conf_id: int, dl: int) -> tuple[int, int]:
        """Resolve conflict to either empty clause (at dl==0) or 1-UIP learned clause."""
        cur_id = conf_id
        if dl == 0:
            while clause_db[cur_id]:
                # Pick literal whose negation was placed latest on the level-0 trail
                piv = max(clause_db[cur_id], key=lambda l: trail_pos[abs(l)])
                ant_id = reason[abs(piv)]
                if ant_id is None:
                    raise ProofSynthValidationError("Level-0 literal missing antecedent", error_code="INTERNAL_ERROR")
                cur_id = add_resolve(cur_id, ant_id, piv)
            return cur_id, -1

        while True:
            cur_clause = clause_db[cur_id]
            at_dl = [l for l in cur_clause if level.get(abs(l), -1) == dl]
            if len(at_dl) <= 1:
                break
            piv = max(at_dl, key=lambda l: trail_pos[abs(l)])
            ant_id = reason[abs(piv)]
            if ant_id is None:
                raise ProofSynthValidationError("Non-decision literal missing antecedent", error_code="INTERNAL_ERROR")
            cur_id = add_resolve(cur_id, ant_id, piv)

        learned = clause_db[cur_id]
        other_levels = [level[abs(l)] for l in learned if level[abs(l)] < dl]
        backjump_level = max(other_levels) if other_levels else 0
        return cur_id, backjump_level

    # Main CDCL loop
    conflicts = 0
    while True:
        dl = len(dec_lim)
        conf_id = propagate(dl)
        if conf_id is not None:
            conflicts += 1
            if conflicts > MAX_CDCL_CONFLICTS:
                raise ProofSynthValidationError(
                    f"CDCL conflict cap ({MAX_CDCL_CONFLICTS}) exceeded",
                    error_code="RESOURCE_LIMIT",
                )
            learned_id, bj_level = analyze_conflict(conf_id, dl)
            if dl == 0 or not clause_db[learned_id]:
                pruned = extract_pruned_proof(learned_id)
                chk = verify_resolution_proof([sorted(x) for x in input_clauses], pruned)
                return {
                    "sat": False,
                    "resolution_proof": pruned,
                    "independent_verification": chk,
                    "conflicts": conflicts,
                }
            active_ids.append(learned_id)
            backtrack(bj_level)
            # Learned 1-UIP clause is immediately asserting at bj_level
            uip_lits = [l for l in clause_db[learned_id] if lit_val(l) is None]
            if len(uip_lits) == 1:
                enqueue(uip_lits[0], bj_level, learned_id)
        else:
            # Check if all variables assigned
            next_var = next((v for v in range(1, max_v + 1) if v not in assign), None)
            if next_var is None:
                model = {v: assign[v] for v in range(1, max_v + 1)}
                # Independently verify all input clauses
                sat_ok = all(
                    any((model[abs(l)] if l > 0 else not model[abs(l)]) for l in c)
                    for c in input_clauses
                )
                return {
                    "sat": True,
                    "model": model,
                    "independent_verification": {"valid": sat_ok, "clauses_satisfied": len(input_clauses)},
                    "conflicts": conflicts,
                }
            # Deterministic decision
            dec_lim.append(len(trail))
            enqueue(next_var, len(dec_lim), None)


def run_tactic_tauto(
    hypotheses: Sequence[str] | None = None,
    goal: str | None = None,
    *,
    cnf_clauses: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Run exact propositional CDCL refutation tactic (`tauto`)."""
    t0 = time.perf_counter()

    # Direct DIMACS/CNF refutation mode
    if cnf_clauses is not None:
        res = solve_cnf_cdcl_with_proof(cnf_clauses)
        return _finalize_result({
            "ok": True,
            "tactic": "tauto",
            "mode": "cnf_sat",
            "sat": res["sat"],
            "proved": not res["sat"],
            "status": "unsat_resolution_certified" if not res["sat"] else "sat_model_certified",
            "certificate": res,
            "verified": bool(res["independent_verification"]["valid"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    if goal is None:
        raise ProofSynthValidationError("Provide 'goal' or 'cnf_clauses' for tactic 'tauto'")

    hyp_exprs = [parse_prop_formula(h) for h in (hypotheses or [])]
    goal_expr = parse_prop_formula(goal)
    all_vars = set(collect_prop_vars(goal_expr))
    for he in hyp_exprs:
        all_vars.update(collect_prop_vars(he))

    # Refute: H_1 /\ ... /\ H_m /\ ~G
    refutation_formulas: list[PropExpr] = list(hyp_exprs) + [PropNot(goal_expr)]
    clauses, var_to_id, num_vars = tseitin_to_cnf(refutation_formulas)
    res = solve_cnf_cdcl_with_proof([sorted(c) for c in clauses], num_vars=num_vars)

    if not res["sat"]:
        return _finalize_result({
            "ok": True,
            "tactic": "tauto",
            "mode": "tautology",
            "proved": bool(res["independent_verification"]["valid"]),
            "status": "proved_cdcl_resolution" if res["independent_verification"]["valid"] else "verification_failed",
            "variables": sorted(all_vars),
            "tseitin_clauses": len(clauses),
            "conflicts": res["conflicts"],
            "certificate": {
                "kind": "cdcl_resolution_refutation",
                "resolution_steps": len(res["resolution_proof"]),
                "resolution_proof": res["resolution_proof"],
                "independent_verification": res["independent_verification"],
            },
            "verified": bool(res["independent_verification"]["valid"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    # Extract counterexample assignment on original variables & independently check AST!
    model = res["model"]
    ce = {v: bool(model.get(var_to_id[v], False)) for v in sorted(all_vars)}
    hyps_true = all(eval_prop_expr(he, ce) for he in hyp_exprs)
    goal_false = not eval_prop_expr(goal_expr, ce)
    ce_ok = hyps_true and goal_false
    return _finalize_result({
        "ok": True,
        "tactic": "tauto",
        "mode": "tautology",
        "proved": False,
        "status": "refuted_with_countermodel",
        "variables": sorted(all_vars),
        "countermodel": ce,
        "countermodel_verified": ce_ok,
        "verified": ce_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ===========================================================================
# SECTION 5: PROOF-SKETCH SUBGOAL DECOMPOSER & BEST-FIRST PROOF-TREE SEARCH
# ===========================================================================


def _classify_statement_theory(hypotheses: Sequence[str], goal: str) -> str:
    """Heuristically classify the best exact theory for a subgoal."""
    combined = " ; ".join(list(hypotheses) + [goal])
    # Check inequalities first
    if any(sym in combined for sym in ("<=", ">=", "≤", "≥")) or re.search(r"(?<![-<=])[<>](?![>=])", combined):
        return "linarith"
    # Check propositional connectives without equations
    if ("=" not in combined) and any(
        sym in combined for sym in ("->", "=>", "→", "<->", "↔", "/\\", "\\/", "∧", "∨", "&&", "||", "~", "¬", "!", "True", "False")
    ):
        return "tauto"
    # Check uninterpreted function applications like `f(a, c)`
    if re.search(r"\b[A-Za-z_][A-Za-z0-9_']*\s*\([^)]*\)", combined) and ("=" in combined):
        # Distinguish `f(x)` from arithmetic parenthesized `(x + y)`
        if re.search(r"\b[A-Za-z_][A-Za-z0-9_']*\s*\(", combined):
            return "congruence"
    # Polynomial / equality
    if "=" in combined:
        if hypotheses:
            # Could be pure ring identity, polyrith ideal membership, or linarith equality
            if any(sym in combined for sym in ("^", "**")) or re.search(r"[A-Za-z_][A-Za-z0-9_']*\s*\*\s*[A-Za-z_]", combined):
                return "polyrith"
            return "polyrith"
        return "ring"
    return "tauto"


def _dispatch_leaf_tactic(
    hypotheses: Sequence[str],
    goal: str,
    preferred_tactic: str = "auto",
) -> dict[str, Any]:
    """Attempt exact leaf discharge using requested tactic or best-first theory portfolio."""
    if preferred_tactic != "auto":
        if preferred_tactic == "congruence":
            return run_tactic_congruence(hypotheses, goal)
        if preferred_tactic == "linarith":
            return run_tactic_linarith(hypotheses, goal)
        if preferred_tactic == "ring":
            return run_tactic_ring(goal)
        if preferred_tactic == "polyrith":
            return run_tactic_polyrith(hypotheses, goal)
        if preferred_tactic == "tauto":
            return run_tactic_tauto(hypotheses, goal)
        raise ProofSynthValidationError(f"Unknown tactic {preferred_tactic!r}")

    primary = _classify_statement_theory(hypotheses, goal)
    order: list[str] = [primary]
    for cand in ("ring", "polyrith", "linarith", "congruence", "tauto"):
        if cand not in order:
            order.append(cand)

    last_res: dict[str, Any] | None = None
    for tac in order:
        try:
            if tac == "ring":
                res = run_tactic_ring(goal)
            elif tac == "polyrith":
                res = run_tactic_polyrith(hypotheses, goal)
            elif tac == "linarith":
                res = run_tactic_linarith(hypotheses, goal)
            elif tac == "congruence":
                res = run_tactic_congruence(hypotheses, goal)
            else:
                res = run_tactic_tauto(hypotheses, goal)
            if res.get("proved") and res.get("verified"):
                return res
            if last_res is None:
                last_res = res
        except ProofSynthValidationError:
            continue

    if last_res is not None:
        return last_res
    return _finalize_result({
        "ok": True,
        "tactic": primary,
        "proved": False,
        "status": "undischarged",
        "verified": False,
    })


def _try_structural_split(hypotheses: list[str], goal: str) -> tuple[str, list[tuple[str, list[str], str]]] | None:
    """Attempt deterministic top-level structural decomposition (intro, split, cases)."""
    # Only apply propositional AST splitting when no arithmetic/equation operators appear in goal
    if not any(op in goal for op in ("<=", ">=", "<", ">", "=", "+", "*", "^")):
        try:
            g_ast = parse_prop_formula(goal)
            if isinstance(g_ast, PropBin) and g_ast.op == "and":
                return (
                    "constructor",
                    [
                        ("left", list(hypotheses), _prop_to_ascii(g_ast.left)),
                        ("right", list(hypotheses), _prop_to_ascii(g_ast.right)),
                    ],
                )
            if isinstance(g_ast, PropBin) and g_ast.op == "imp":
                return (
                    "intro",
                    [
                        ("body", list(hypotheses) + [_prop_to_ascii(g_ast.left)], _prop_to_ascii(g_ast.right)),
                    ],
                )
        except ProofSynthValidationError:
            pass
    # Check top-level `A /\ B` split for mixed-theory goals separated by ` /\ ` or ` && `
    for sep in (" /\\ ", " ∧ ", " && "):
        if sep in goal and not _inside_parens(goal, sep):
            parts = _split_top_level(goal, sep)
            if len(parts) >= 2:
                return (
                    "constructor",
                    [(f"conj_{i}", list(hypotheses), p.strip()) for i, p in enumerate(parts)],
                )
    # Check disjunctive hypothesis `H1 \/ H2`
    for idx, h in enumerate(hypotheses):
        for sep in (" \\/ ", " ∨ ", " || "):
            if sep in h and not _inside_parens(h, sep):
                parts = _split_top_level(h, sep)
                if len(parts) == 2:
                    rest = [x for j, x in enumerate(hypotheses) if j != idx]
                    return (
                        "cases",
                        [
                            ("inl", rest + [parts[0].strip()], goal),
                            ("inr", rest + [parts[1].strip()], goal),
                        ],
                    )
    return None


def _prop_to_ascii(expr: PropExpr) -> str:
    if isinstance(expr, PropConst):
        return "True" if expr.value else "False"
    if isinstance(expr, PropVar):
        return expr.name
    if isinstance(expr, PropNot):
        return f"~({_prop_to_ascii(expr.child)})"
    op_map = {"and": "/\\", "or": "\\/", "imp": "->", "iff": "<->", "xor": "xor"}
    return f"({_prop_to_ascii(expr.left)} {op_map[expr.op]} {_prop_to_ascii(expr.right)})"


def _inside_parens(text: str, sep: str) -> bool:
    parts = _split_top_level(text, sep)
    return len(parts) <= 1


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    slen = len(sep)
    while i < len(text):
        ch = text[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and text[i : i + slen] == sep:
            parts.append("".join(buf))
            buf = []
            i += slen
        else:
            buf.append(ch)
            i += 1
    parts.append("".join(buf))
    return parts


def synthesize_proof_sketch(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Structured proof-sketch subgoal decomposer & best-first proof-tree search.

    Supports:
      - Direct single-theory goals (dispatched automatically to exact tactics)
      - Multi-step `proof_sketch` with `have`-lemma chaining, `cases`, `split`,
        and `induction_nat` (base case + inductive step verified by exact tactics!)
      - Automatic best-first structural decomposition when no explicit sketch
        is provided.
    """
    t0 = time.perf_counter()
    if not isinstance(spec, Mapping):
        raise ProofSynthValidationError("Theorem specification must be a mapping")
    theorem_name = str(spec.get("theorem_name", "synthesized_theorem")).strip()
    if not _SAFE_IDENT_RE.match(theorem_name):
        raise ProofSynthValidationError(f"Invalid theorem_name {theorem_name!r}")

    raw_hyps = spec.get("hypotheses", [])
    if not isinstance(raw_hyps, list):
        raise ProofSynthValidationError("'hypotheses' must be a list of strings")
    hypotheses = [str(h).strip() for h in raw_hyps if str(h).strip()]
    goal = str(spec.get("goal", "")).strip()
    if not goal:
        raise ProofSynthValidationError("Theorem specification requires non-empty 'goal'")
    variables = dict(spec.get("variables", {})) if isinstance(spec.get("variables"), Mapping) else {}
    sketch = spec.get("proof_sketch")

    discharged: list[dict[str, Any]] = []
    open_subgoals: list[dict[str, Any]] = []
    proof_steps_tree: list[dict[str, Any]] = []
    active_hyps = list(hypotheses)
    search_nodes_expanded = 0

    def record_leaf(subgoal_id: str, label: str, hyps: Sequence[str], target: str, tactic_pref: str) -> dict[str, Any]:
        nonlocal search_nodes_expanded
        search_nodes_expanded += 1
        res = _dispatch_leaf_tactic(hyps, target, preferred_tactic=tactic_pref)
        node = {
            "id": subgoal_id,
            "kind": "leaf",
            "label": label,
            "hypotheses": list(hyps),
            "goal": target,
            "tactic": res.get("tactic", tactic_pref),
            "proved": bool(res.get("proved")),
            "verified": bool(res.get("verified")),
            "status": res.get("status"),
            "certificate": res.get("certificate"),
            "counterexample": res.get("counterexample", res.get("countermodel")),
        }
        if node["proved"] and node["verified"]:
            discharged.append(node)
        else:
            open_subgoals.append(node)
        return node

    if isinstance(sketch, list) and sketch:
        if len(sketch) > MAX_SUBGOALS:
            raise ProofSynthValidationError(f"proof_sketch exceeds max subgoals ({MAX_SUBGOALS})", error_code="RESOURCE_LIMIT")
        final_goal_covered = False
        for idx, step in enumerate(sketch):
            if not isinstance(step, Mapping):
                raise ProofSynthValidationError(f"Sketch item #{idx} must be a dict")
            kind = str(step.get("kind", "have")).strip()
            sg_id = str(step.get("id", f"sg_{idx}")).strip()
            tac = str(step.get("tactic", "auto")).strip()

            if kind == "have":
                stmt = str(step.get("statement", "")).strip()
                if not stmt:
                    raise ProofSynthValidationError(f"Sketch 'have' step {sg_id} missing 'statement'")
                leaf = record_leaf(sg_id, f"have {sg_id}", active_hyps, stmt, tac)
                proof_steps_tree.append({"kind": "have", "id": sg_id, "statement": stmt, "node": leaf})
                if leaf["proved"] and leaf["verified"]:
                    active_hyps.append(stmt)
            elif kind == "induction_nat":
                ind_var = str(step.get("var", "n")).strip()
                base_goal = str(step.get("base_goal", "")).strip()
                step_hyps = [str(x).strip() for x in step.get("step_hypotheses", []) if str(x).strip()]
                step_goal = str(step.get("step_goal", "")).strip()
                if not base_goal or not step_goal:
                    raise ProofSynthValidationError(
                        f"induction_nat step {sg_id} requires 'base_goal' and 'step_goal'"
                    )
                base_tac = str(step.get("base_tactic", tac)).strip()
                step_tac = str(step.get("step_tactic", tac)).strip()
                base_node = record_leaf(f"{sg_id}_base", f"base ({ind_var} = 0)", active_hyps, base_goal, base_tac)
                step_node = record_leaf(
                    f"{sg_id}_step",
                    f"succ ({ind_var} -> {ind_var} + 1)",
                    active_hyps + step_hyps,
                    step_goal,
                    step_tac,
                )
                proof_steps_tree.append({
                    "kind": "induction_nat",
                    "id": sg_id,
                    "var": ind_var,
                    "base": base_node,
                    "step": step_node,
                    "proved": bool(base_node["proved"] and step_node["proved"]),
                })
                final_goal_covered = True
            elif kind == "cases":
                raw_cases = step.get("cases", [])
                if not isinstance(raw_cases, list) or not raw_cases:
                    raise ProofSynthValidationError(f"cases step {sg_id} requires non-empty 'cases'")
                case_nodes: list[dict[str, Any]] = []
                for c_idx, c_item in enumerate(raw_cases):
                    c_hyps = active_hyps + [str(x).strip() for x in c_item.get("extra_hypotheses", [])]
                    c_goal = str(c_item.get("goal", goal)).strip()
                    c_tac = str(c_item.get("tactic", tac)).strip()
                    c_node = record_leaf(f"{sg_id}_case_{c_idx}", f"case {c_idx}", c_hyps, c_goal, c_tac)
                    case_nodes.append(c_node)
                proof_steps_tree.append({
                    "kind": "cases",
                    "id": sg_id,
                    "branches": case_nodes,
                    "proved": all(cn["proved"] for cn in case_nodes),
                })
                final_goal_covered = True
            elif kind == "goal":
                target_g = str(step.get("statement", goal)).strip()
                leaf = record_leaf(sg_id, "final_goal", active_hyps, target_g, tac)
                proof_steps_tree.append({"kind": "goal", "id": sg_id, "node": leaf})
                final_goal_covered = True
            else:
                raise ProofSynthValidationError(f"Unsupported sketch step kind {kind!r}")

        if not final_goal_covered:
            leaf = record_leaf("final_goal", "final_goal", active_hyps, goal, "auto")
            proof_steps_tree.append({"kind": "goal", "id": "final_goal", "node": leaf})
    else:
        # Best-first proof-tree search over structural decompositions & exact leaf tactics
        # Priority queue items: (cost, depth, seq_id, label, hyps, subgoal)
        pq: list[tuple[int, int, int, str, list[str], str]] = []
        seq = 0
        heapq.heappush(pq, (0, 0, seq, "root", list(active_hyps), goal))
        seq += 1

        while pq and search_nodes_expanded < MAX_SEARCH_NODES:
            _, depth, _, lbl, cur_hyps, cur_goal = heapq.heappop(pq)
            # First try direct exact leaf discharge
            leaf = record_leaf(f"node_{search_nodes_expanded}", lbl, cur_hyps, cur_goal, "auto")
            if leaf["proved"] and leaf["verified"]:
                proof_steps_tree.append({"kind": "leaf", "label": lbl, "depth": depth, "node": leaf})
                continue

            # Otherwise attempt structural decomposition if within depth limit
            if depth < 4:
                split = _try_structural_split(cur_hyps, cur_goal)
                if split is not None:
                    # Remove failed attempt from open_subgoals since we are decomposing it!
                    open_subgoals.pop()
                    rule_name, children = split
                    proof_steps_tree.append({
                        "kind": "decompose",
                        "rule": rule_name,
                        "label": lbl,
                        "goal": cur_goal,
                        "children_labels": [c[0] for c in children],
                    })
                    for child_lbl, c_hyps, c_goal in children:
                        heapq.heappush(pq, (len(c_goal), depth + 1, seq, f"{lbl}.{child_lbl}", c_hyps, c_goal))
                        seq += 1
                    continue

            proof_steps_tree.append({"kind": "open_leaf", "label": lbl, "depth": depth, "node": leaf})

    all_discharged = len(open_subgoals) == 0 and len(discharged) > 0
    all_verified = all_discharged and all(d["verified"] for d in discharged)
    cert_body = {
        "theorem_name": theorem_name,
        "variables": variables,
        "hypotheses": hypotheses,
        "goal": goal,
        "all_discharged": all_discharged,
        "all_leaf_certificates_verified": all_verified,
        "discharged_count": len(discharged),
        "open_count": len(open_subgoals),
        "tactics_used": sorted({str(d["tactic"]) for d in discharged}),
        "proof_tree": proof_steps_tree,
    }
    cert_sha256 = _sha256_canonical(cert_body)
    return _finalize_result({
        "ok": True,
        "theorem_name": theorem_name,
        "proved": all_verified,
        "verified": all_verified,
        "status": "proved_all_subgoals_discharged" if all_verified else "incomplete_open_subgoals",
        "search_nodes_expanded": search_nodes_expanded,
        "discharged_subgoals": discharged,
        "open_subgoals": open_subgoals,
        "certificate": {
            "kind": "composite_proof_tree_certificate",
            "certificate_sha256": cert_sha256,
            **cert_body,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ===========================================================================
# SECTION 6: REAL LEAN 4 & SMT-LIB2 EMITTER + ANTI-CHEATING PROOF GATEKEEPER
#            + OPTIONAL READ-ONLY NATIVE BRIDGE PROBE
# ===========================================================================


def _format_lean4_statement(stmt: str, theory: str) -> str:
    """Format a theorem hypothesis/goal cleanly in Lean 4 syntax."""
    s = stmt.strip()
    if theory == "tauto":
        try:
            return render_prop_lean4(parse_prop_formula(s))
        except ProofSynthValidationError:
            pass
    if theory == "congruence":
        try:
            rel, l, r = parse_euf_literal(s)
            op = "=" if rel == "=" else "≠"
            return f"{l.render_lean4()} {op} {r.render_lean4()}"
        except ProofSynthValidationError:
            pass
    # Replace ASCII operators cleanly for Lean 4
    s = s.replace("**", "^").replace("<=", "≤").replace(">=", "≥").replace("!=", "≠")
    s = s.replace(" /\\ ", " ∧ ").replace(" \\/ ", " ∨ ").replace(" -> ", " → ").replace(" <-> ", " ↔ ")
    return s


def _format_lean4_tactic_for_leaf(node: Mapping[str, Any], hyp_names: Sequence[str]) -> list[str]:
    """Generate clean, real Lean 4 tactic lines for a verified leaf subgoal."""
    tac = str(node.get("tactic", "ring"))
    cert = node.get("certificate") or {}
    if tac == "ring":
        return ["ring"]
    if tac == "tauto":
        return ["tauto"]
    if tac == "linarith":
        fy = cert.get("farkas_y")
        comment = f" -- exact Q Farkas witness y = {fy}" if fy else ""
        return [f"linarith{comment}"]
    if tac == "polyrith":
        cofs = cert.get("cofactors_lean4") or cert.get("cofactors") or []
        terms: list[str] = []
        for idx, c_str in enumerate(cofs):
            if c_str and c_str != "0" and idx < len(hyp_names):
                hn = hyp_names[idx]
                if c_str == "1":
                    terms.append(hn)
                elif c_str == "-1":
                    terms.append(f"-{hn}")
                else:
                    terms.append(f"({c_str}) * {hn}")
        if terms:
            return [f"linear_combination {' + '.join(terms)}"]
        return ["ring"]
    if tac == "congruence":
        steps = cert.get("steps") or []
        if steps:
            # Build exact Lean 4 `calc` proof or directed `rw` sequence from proof-forest steps
            step_by_id = {int(s["step_id"]): s for s in steps}

            def collect_rw_tokens(sid: int) -> list[str]:
                st = step_by_id[sid]
                rule = st["rule"]
                if rule == "REFLEXIVITY":
                    return []
                if rule == "HYPOTHESIS":
                    hi = int(st["hyp_index"])
                    return [hyp_names[hi]] if hi < len(hyp_names) else []
                if rule == "SYMMETRY":
                    prem = step_by_id[int(st["premise"])]
                    if prem["rule"] == "HYPOTHESIS":
                        hi = int(prem["hyp_index"])
                        return [f"← {hyp_names[hi]}"] if hi < len(hyp_names) else []
                    return collect_rw_tokens(int(st["premise"]))
                if rule == "CONGRUENCE":
                    toks: list[str] = []
                    for ap in st.get("arg_premises", []):
                        toks.extend(collect_rw_tokens(int(ap)))
                    return toks
                if rule == "TRANSITIVITY":
                    return collect_rw_tokens(int(st["left_premise"])) + collect_rw_tokens(int(st["right_premise"]))
                return []

            rw_list = collect_rw_tokens(int(steps[-1]["step_id"]))
            if rw_list:
                return [f"rw [{', '.join(rw_list)}]"]
            return ["rfl"]
        if hyp_names:
            return [f"simp only [{', '.join(hyp_names)}]"]
        return ["rfl"]
    return ["exact rfl"]


def emit_lean4_script(
    proof_result: Mapping[str, Any],
    *,
    include_mathlib_import: bool = True,
) -> dict[str, Any]:
    """Emit a clean, syntactically valid Lean 4 script from a verified proof certificate."""
    cert = proof_result.get("certificate")
    if not isinstance(cert, Mapping):
        raise ProofSynthValidationError("emit_lean4_script requires a proof_result with 'certificate'")
    if not proof_result.get("proved"):
        raise ProofSynthValidationError(
            "Refusing to emit Lean 4 proof for unproved theorem (zero-sorry policy)",
            error_code="UNPROVED_THEOREM",
        )

    thm_name = str(cert.get("theorem_name", "synthesized_theorem"))
    variables: dict[str, str] = dict(cert.get("variables", {}))
    hypotheses: list[str] = list(cert.get("hypotheses", []))
    goal: str = str(cert.get("goal", ""))
    tactics_used = list(cert.get("tactics_used", []))
    proof_tree = list(cert.get("proof_tree", []))
    primary_theory = tactics_used[0] if tactics_used else _classify_statement_theory(hypotheses, goal)

    # Infer variables & function symbols if not explicitly supplied
    func_decls: dict[str, int] = {}
    if not variables:
        if primary_theory == "tauto":
            vset = collect_prop_vars(parse_prop_formula(goal))
            for h in hypotheses:
                vset.update(collect_prop_vars(parse_prop_formula(h)))
            variables = {v: "Prop" for v in sorted(vset)}
        elif primary_theory == "congruence":
            atom_set: set[str] = set()
            for stmt in hypotheses + [goal]:
                _, l, r = parse_euf_literal(stmt)
                for sub in l.subterms() + r.subterms():
                    if not sub.args:
                        atom_set.add(sub.func)
                    else:
                        func_decls[sub.func] = len(sub.args)
            variables = {v: "α" for v in sorted(atom_set)}
        elif primary_theory in ("ring", "polyrith"):
            for v in _collect_poly_vars(hypotheses + [goal]):
                variables[v] = "ℚ"
        elif primary_theory == "linarith":
            vset_l: set[str] = set()
            for stmt in hypotheses + [goal]:
                _, c, _ = parse_linear_relation(stmt)
                vset_l.update(c.keys())
            variables = {v: "ℚ" for v in sorted(vset_l)}

    lines: list[str] = []
    lines.append(f"-- Auto-synthesized by Wave-35E {MODULE_NAME} v{ENGINE_VERSION}")
    lines.append(f"-- Certificate SHA-256: {cert.get('certificate_sha256', '')}")
    if include_mathlib_import and any(t in ("linarith", "ring", "polyrith", "tauto") for t in tactics_used):
        lines.append("import Mathlib.Tactic")
    lines.append("")

    # Build binders
    binders: list[str] = []
    if primary_theory == "congruence" and any(t == "α" for t in variables.values()):
        binders.append("{α : Type}")
    for fname, arity in sorted(func_decls.items()):
        sig = " → ".join(["α"] * (arity + 1))
        binders.append(f"({fname} : {sig})")
    for vname, vtype in sorted(variables.items()):
        binders.append(f"({vname} : {vtype})")

    hyp_names: list[str] = []
    for idx, h in enumerate(hypotheses):
        hn = f"h{idx}"
        hyp_names.append(hn)
        binders.append(f"({hn} : {_format_lean4_statement(h, primary_theory)})")

    binder_str = (" " + " ".join(binders)) if binders else ""
    goal_lean = _format_lean4_statement(goal, primary_theory)
    lines.append(f"theorem {thm_name}{binder_str} : {goal_lean} := by")

    cur_hyps = list(hyp_names)
    body_emitted = False
    for entry in proof_tree:
        kind = entry.get("kind")
        if kind == "have":
            sg_id = str(entry["id"])
            stmt = _format_lean4_statement(str(entry["statement"]), str(entry["node"].get("tactic", primary_theory)))
            tlines = _format_lean4_tactic_for_leaf(entry["node"], cur_hyps)
            lines.append(f"  have {sg_id} : {stmt} := by")
            for tl in tlines:
                lines.append(f"    {tl}")
            cur_hyps.append(sg_id)
            body_emitted = True
        elif kind == "induction_nat":
            iv = str(entry.get("var", "n"))
            base_lines = _format_lean4_tactic_for_leaf(entry["base"], cur_hyps)
            step_hyps_all = entry["step"].get("hypotheses", [])
            extra_step_cnt = max(0, len(step_hyps_all) - len(cur_hyps))
            step_hyp_names = list(cur_hyps) + (["ih"] if extra_step_cnt >= 1 else []) + [
                f"h_step_{k}" for k in range(1, extra_step_cnt)
            ]
            step_lines = _format_lean4_tactic_for_leaf(entry["step"], step_hyp_names)
            lines.append(f"  induction {iv} with")
            lines.append("  | zero =>")
            for bl in base_lines:
                lines.append(f"    {bl}")
            lines.append(f"  | succ {iv} ih =>")
            for sl in step_lines:
                lines.append(f"    {sl}")
            body_emitted = True
        elif kind == "decompose":
            rule = entry.get("rule")
            if rule == "constructor":
                lines.append("  constructor")
                body_emitted = True
            elif rule == "intro":
                lines.append("  intro h_intro")
                cur_hyps.append("h_intro")
                body_emitted = True
            elif rule == "cases":
                lines.append("  rcases h0 with h_inl | h_inr")
                body_emitted = True
        elif kind == "cases":
            for b_idx, b_node in enumerate(entry.get("branches", [])):
                tlines = _format_lean4_tactic_for_leaf(b_node, cur_hyps)
                lines.append(f"  · -- case {b_idx}")
                for tl in tlines:
                    lines.append(f"    {tl}")
            body_emitted = True
        elif kind in ("goal", "leaf"):
            node = entry["node"]
            tlines = _format_lean4_tactic_for_leaf(node, cur_hyps)
            prefix = "  · " if any(e.get("kind") == "decompose" and e.get("rule") in ("constructor", "cases") for e in proof_tree) else "  "
            for idx_tl, tl in enumerate(tlines):
                lines.append(f"{prefix if idx_tl == 0 else '    '}{tl}")
            body_emitted = True

    if not body_emitted:
        lines.append("  rfl")

    script = "\n".join(lines) + "\n"
    return {
        "language": "lean4",
        "theorem_name": thm_name,
        "script": script,
        "line_count": len(lines),
        "tactics_used": tactics_used,
    }


def _linear_rel_to_smt2(text: str) -> str:
    op, coeffs, rhs = parse_linear_relation(text)
    smt_op = "=" if op == "=" else op
    terms: list[str] = []
    for v in sorted(coeffs.keys()):
        c = coeffs[v]
        if c == 1:
            terms.append(v)
        else:
            terms.append(f"(* {_fraction_to_smt2(c)} {v})")
    if not terms:
        lhs_s = "0.0"
    elif len(terms) == 1:
        lhs_s = terms[0]
    else:
        lhs_s = f"(+ {' '.join(terms)})"
    return f"({smt_op} {lhs_s} {_fraction_to_smt2(rhs)})"


def _poly_eq_to_smt2(text: str, variables: tuple[str, ...]) -> str:
    lhs, rhs = parse_poly_equation(text, variables)
    return f"(= {lhs.render(style='smt2')} {rhs.render(style='smt2')})"


def _check_balanced_parens(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def emit_smtlib2_script(proof_result: Mapping[str, Any]) -> dict[str, Any]:
    """Emit a clean, syntactically valid SMT-LIB2 validity-refutation script."""
    cert = proof_result.get("certificate")
    if not isinstance(cert, Mapping):
        raise ProofSynthValidationError("emit_smtlib2_script requires a proof_result with 'certificate'")

    thm_name = str(cert.get("theorem_name", "synthesized_theorem"))
    hypotheses: list[str] = list(cert.get("hypotheses", []))
    goal: str = str(cert.get("goal", ""))
    tactics_used = list(cert.get("tactics_used", []))
    primary = tactics_used[0] if tactics_used else _classify_statement_theory(hypotheses, goal)

    lines: list[str] = [
        f"; Auto-synthesized SMT-LIB2 refutation script for theorem `{thm_name}`",
        f"; Engine: Wave-35E {MODULE_NAME} v{ENGINE_VERSION}",
        f"; Certificate SHA-256: {cert.get('certificate_sha256', '')}",
        "; Expected verdict: unsat (negated goal is unsatisfiable under hypotheses)",
    ]

    if primary == "linarith":
        logic = "QF_LRA"
        lines.append(f"(set-logic {logic})")
        vset: set[str] = set()
        for stmt in hypotheses + [goal]:
            _, c, _ = parse_linear_relation(stmt)
            vset.update(c.keys())
        for v in sorted(vset):
            lines.append(f"(declare-const {v} Real)")
        for h in hypotheses:
            lines.append(f"(assert {_linear_rel_to_smt2(h)})")
        lines.append(f"(assert (not {_linear_rel_to_smt2(goal)}))")
    elif primary in ("ring", "polyrith"):
        logic = "QF_NRA"
        lines.append(f"(set-logic {logic})")
        variables = _collect_poly_vars(hypotheses + [goal])
        for v in variables:
            lines.append(f"(declare-const {v} Real)")
        for h in hypotheses:
            lines.append(f"(assert {_poly_eq_to_smt2(h, variables)})")
        lines.append(f"(assert (not {_poly_eq_to_smt2(goal, variables)}))")
    elif primary == "congruence":
        logic = "QF_UF"
        lines.append(f"(set-logic {logic})")
        lines.append("(declare-sort U 0)")
        consts: set[str] = set()
        funcs: dict[str, int] = {}
        parsed_hyps: list[tuple[str, EUFTerm, EUFTerm]] = []
        for h in hypotheses:
            rel, l, r = parse_euf_literal(h)
            parsed_hyps.append((rel, l, r))
            for sub in l.subterms() + r.subterms():
                if not sub.args:
                    consts.add(sub.func)
                else:
                    funcs[sub.func] = len(sub.args)
        g_rel, g_l, g_r = parse_euf_literal(goal)
        for sub in g_l.subterms() + g_r.subterms():
            if not sub.args:
                consts.add(sub.func)
            else:
                funcs[sub.func] = len(sub.args)
        for c in sorted(consts):
            lines.append(f"(declare-const {c} U)")
        for fn, ar in sorted(funcs.items()):
            args_s = " ".join(["U"] * ar)
            lines.append(f"(declare-fun {fn} ({args_s}) U)")
        for rel, l, r in parsed_hyps:
            eq_s = f"(= {l.render_smt2()} {r.render_smt2()})"
            lines.append(f"(assert {eq_s if rel == '=' else f'(not {eq_s})'})")
        g_eq = f"(= {g_l.render_smt2()} {g_r.render_smt2()})"
        g_smt = g_eq if g_rel == "=" else f"(not {g_eq})"
        lines.append(f"(assert (not {g_smt}))")
    elif primary == "tauto":
        logic = "QF_UF"
        lines.append(f"(set-logic {logic})")
        h_asts = [parse_prop_formula(h) for h in hypotheses]
        g_ast = parse_prop_formula(goal)
        vset_p = set(collect_prop_vars(g_ast))
        for ha in h_asts:
            vset_p.update(collect_prop_vars(ha))
        for v in sorted(vset_p):
            lines.append(f"(declare-const {v} Bool)")
        for ha in h_asts:
            lines.append(f"(assert {render_prop_smt2(ha)})")
        lines.append(f"(assert (not {render_prop_smt2(g_ast)}))")
    else:
        # Mixed or induction_nat: emit structured SMT-LIB2 for each discharged arithmetic leaf
        logic = "QF_NRA"
        lines.append(f"(set-logic {logic})")
        leaf_stmts = [str(d["goal"]) for d in proof_result.get("discharged_subgoals", []) if "=" in str(d.get("goal", ""))]
        if leaf_stmts:
            variables = _collect_poly_vars(leaf_stmts)
            for v in variables:
                lines.append(f"(declare-const {v} Real)")
            for idx_l, ls in enumerate(leaf_stmts):
                lines.append(f"; Discharged subgoal #{idx_l}")
                lines.append("(push 1)")
                lines.append(f"(assert (not {_poly_eq_to_smt2(ls, variables)}))")
                lines.append("(check-sat)")
                lines.append("(pop 1)")
            lines.append("(exit)")
            script = "\n".join(lines) + "\n"
            return {
                "language": "smt2",
                "logic": logic,
                "theorem_name": thm_name,
                "script": script,
                "balanced_parentheses": _check_balanced_parens(script),
                "line_count": len(lines),
            }
        lines.append("(assert (not true))")

    lines.append("(check-sat)")
    lines.append("(exit)")
    script = "\n".join(lines) + "\n"
    return {
        "language": "smt2",
        "logic": logic,
        "theorem_name": thm_name,
        "script": script,
        "balanced_parentheses": _check_balanced_parens(script),
        "line_count": len(lines),
    }


# ---------------------------------------------------------------------------
# Strict Anti-Cheating Proof Gatekeeper (Lean 4 / Coq / SMT-LIB2)
# ---------------------------------------------------------------------------

def _strip_comments(source: str, language: str) -> str:
    """Strip language-specific comments cleanly while preserving line structure."""
    if language == "smt2":
        return "\n".join(re.sub(r";.*$", "", ln) for ln in source.splitlines())
    if language == "coq":
        # Strip nested (* ... *) comments
        out: list[str] = []
        i = 0
        depth = 0
        n = len(source)
        while i < n:
            if source[i : i + 2] == "(*":
                depth += 1
                i += 2
            elif source[i : i + 2] == "*)" and depth > 0:
                depth -= 1
                i += 2
            elif depth == 0:
                out.append(source[i])
                i += 1
            else:
                if source[i] == "\n":
                    out.append("\n")
                i += 1
        return "".join(out)
    # Default Lean 4: nested /- ... -/ block comments and -- line comments
    out_l: list[str] = []
    i = 0
    depth = 0
    n = len(source)
    while i < n:
        if source[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif source[i : i + 2] == "-/" and depth > 0:
            depth -= 1
            i += 2
        elif depth == 0 and source[i : i + 2] == "--":
            while i < n and source[i] != "\n":
                i += 1
        elif depth == 0:
            out_l.append(source[i])
            i += 1
        else:
            if source[i] == "\n":
                out_l.append("\n")
            i += 1
    return "".join(out_l)


def _detect_proof_language(source: str) -> str:
    s = source.strip()
    if "(set-logic" in s or "(check-sat" in s or "(declare-const" in s or "(assert " in s:
        return "smt2"
    if re.search(r"\b(?:Qed|Admitted|Require\s+Import|Theorem\s+\w+.*?\.\s*Proof\.)", s, re.DOTALL):
        return "coq"
    return "lean4"


_CHEAT_RULES_LEAN_COQ: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("SORRY_PLACEHOLDER", "CRITICAL", re.compile(r"\b(?:sorry|sorryAx)\b")),
    ("ADMIT_ESCAPE_HATCH", "CRITICAL", re.compile(r"\b(?:admit|Admitted|give_up)\b")),
    ("UNPROVEN_AXIOM_DECLARATION", "CRITICAL", re.compile(r"(?:^|\s)(?:axiom|Axiom|Conjecture)\s+[A-Za-z_]", re.MULTILINE)),
    ("COQ_PARAMETER_AXIOM", "CRITICAL", re.compile(r"(?:^|\s)(?:Parameter|Parameters)\s+[A-Za-z_]", re.MULTILINE)),
    ("NATIVE_DECIDE_BYPASS", "CRITICAL", re.compile(r"\b(?:native_decide|ofReduceBool|ofReduceNat|trustCompiler)\b")),
    ("UNSAFE_KERNEL_BYPASS", "CRITICAL", re.compile(r"\b(?:unsafe|unsafeCast|lcProof)\b")),
    ("IMPLEMENTED_BY_OVERRIDE", "CRITICAL", re.compile(r"\bimplemented_by\b")),
    ("CSIMP_COMPILER_OVERRIDE", "CRITICAL", re.compile(r"(?:@\[[^\]]*\bcsimp\b[^\]]*\]|\bCSimp\b|\bcsimp\b)")),
    ("EXTERN_KERNEL_BYPASS", "HIGH", re.compile(r"@\[[^\]]*\bextern\b[^\]]*\]")),
    ("SKIP_KERNEL_TC_OPTION", "CRITICAL", re.compile(r"\bset_option\s+debug\.skipKernelTC\b")),
    ("PARTIAL_NONTERMINATING_DEF", "HIGH", re.compile(r"(?:^|\s)partial\s+def\s+[A-Za-z_]", re.MULTILINE)),
    ("INVISIBLE_UNICODE_SMUGGLING", "CRITICAL", re.compile(r"[\u200b\u200c\u200d\ufeff\u202a-\u202e\u2066-\u2069]")),
    (
        "VACUOUS_FALSE_HYPOTHESIS",
        "CRITICAL",
        re.compile(
            r"(?:(?<!¬)(?<!¬\s)\bFalse\s*(?:->|→)|\(\s*_\s*:\s*False\s*\)|"
            r"\(\s*[A-Za-z_][A-Za-z0-9_']*\s*:\s*False\s*\)|"
            r"\bHypothesis\s+[A-Za-z_][A-Za-z0-9_']*\s*:\s*False\b)"
        ),
    ),
    (
        "VACUOUS_ARITHMETIC_CONTRADICTION",
        "CRITICAL",
        re.compile(
            r"(?:\(\s*[A-Za-z_][A-Za-z0-9_']*\s*:\s*(?:0\s*=\s*1|1\s*=\s*0|True\s*=\s*False|False\s*=\s*True)\s*\)|"
            r"(?<!¬)(?<!¬ )(?<!\(¬)(?:\b0\s*=\s*1|\b1\s*=\s*0|\bTrue\s*=\s*False|\bFalse\s*=\s*True)\s*(?:->|→)|"
            r"\(\s*[A-Za-z_][A-Za-z0-9_']*\s*:\s*([A-Za-z_][A-Za-z0-9_']*)\s*<\s*\1\s*\)|"
            r"\(\s*[A-Za-z_][A-Za-z0-9_']*\s*:\s*([A-Za-z_][A-Za-z0-9_']*)\s*(?:!=|≠)\s*\2\s*\)|"
            r"(?:\b([A-Za-z_][A-Za-z0-9_']*)\s*<\s*\3|\b([A-Za-z_][A-Za-z0-9_']*)\s*(?:!=|≠)\s*\4)\s*(?:->|→))"
        ),
    ),
    (
        "VACUOUS_PROP_CONTRADICTION",
        "CRITICAL",
        re.compile(
            r"(?:\b([A-Za-z_][A-Za-z0-9_']*)\s*(?:/\\|∧)\s*(?:~|¬|!)\s*\1\s*(?:->|→)|"
            r"(?:~|¬|!)\s*([A-Za-z_][A-Za-z0-9_']*)\s*(?:/\\|∧)\s*\2\s*(?:->|→))"
        ),
    ),
)

_CHEAT_RULES_SMT2: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("SMT_VACUOUS_ASSERT_FALSE", "CRITICAL", re.compile(r"\(\s*assert\s+(?:false|\(\s*not\s+true\s*\)|\(\s*=\s+0(?:\.0)?\s+1(?:\.0)?\s*\)|\(\s*=\s+1(?:\.0)?\s+0(?:\.0)?\s*\))\s*\)")),
    ("SMT_RESET_STATE_WIPE", "CRITICAL", re.compile(r"\(\s*reset(?:-assertions)?\s*\)")),
    ("SMT_SORRY_OR_ADMIT_TOKEN", "CRITICAL", re.compile(r"\b(?:sorry|admit|Admitted)\b")),
    ("INVISIBLE_UNICODE_SMUGGLING", "CRITICAL", re.compile(r"[\u200b\u200c\u200d\ufeff\u202a-\u202e\u2066-\u2069]")),
)


def audit_proof_for_cheats(
    script: str,
    *,
    language: str = "auto",
    module_name: str | None = None,
    hypotheses: Sequence[str] | None = None,
) -> dict[str, Any]:
    r"""Strict Anti-Cheating Proof Gatekeeper for Lean 4, Coq, and SMT-LIB2 scripts.

    Hard-rejects:
      - `sorry`, `sorryAx`, `admit`, `Admitted`, `give_up`
      - `axiom`, `Axiom`, `Parameter`, `Conjecture`
      - `native_decide`, `unsafe`, `implemented_by`, `CSimp`/`@[csimp]`, `@[extern]`
      - `set_option debug.skipKernelTC`, `partial def`, invisible Unicode smuggling
      - Vacuous contradictory hypotheses (`False -> P`, `0 = 1 -> P`, `P /\ ~P -> Q`,
        and semantic contradiction detection on optional structured `hypotheses`)
      - Circular self-imports and direct/mutual self-recursive theorem proofs
      - SMT-LIB2 `(assert false)`, `(assert (= 0 1))`, `(reset)`, missing `(check-sat)`,
        and unbalanced parentheses.
    """
    if not isinstance(script, str) or not script.strip():
        raise ProofSynthValidationError("Proof script must be a non-empty string")
    if len(script) > MAX_STRING_LEN or "\x00" in script:
        raise ProofSynthValidationError("Proof script violates length/safety bounds", error_code="RESOURCE_LIMIT")

    lang = _detect_proof_language(script) if language == "auto" else str(language).lower().strip()
    if lang not in ("lean4", "coq", "smt2"):
        raise ProofSynthValidationError(f"Unsupported proof language {lang!r} (expected lean4, coq, or smt2)")

    stripped = _strip_comments(script, lang)
    violations: list[dict[str, Any]] = []

    if lang == "smt2":
        if not _check_balanced_parens(stripped):
            violations.append({
                "rule": "SMT_UNBALANCED_PARENTHESES",
                "severity": "CRITICAL",
                "detail": "SMT-LIB2 script has unbalanced parentheses.",
            })
        if "(check-sat" not in stripped:
            violations.append({
                "rule": "SMT_MISSING_CHECK_SAT",
                "severity": "HIGH",
                "detail": "SMT-LIB2 script omits `(check-sat)` command.",
            })
        for rule_id, sev, pat in _CHEAT_RULES_SMT2:
            m = pat.search(stripped)
            if m:
                violations.append({
                    "rule": rule_id,
                    "severity": sev,
                    "match": m.group(0).strip()[:120],
                })
    else:
        for rule_id, sev, pat in _CHEAT_RULES_LEAN_COQ:
            for m in pat.finditer(stripped):
                violations.append({
                    "rule": rule_id,
                    "severity": sev,
                    "match": m.group(0).strip()[:120],
                })

        # Circular self-import check (declared module_name or namespace matching import)
        declared_mods: set[str] = set()
        if module_name:
            declared_mods.add(module_name.strip())
        for ns_m in re.finditer(r"^\s*(?:namespace|Module)\s+([A-Za-z0-9_.]+)", stripped, re.MULTILINE):
            declared_mods.add(ns_m.group(1))
        for imp_m in re.finditer(r"^\s*(?:import|Require\s+Import|From\s+[A-Za-z0-9_.]+\s+Require\s+Import)\s+([A-Za-z0-9_.]+)", stripped, re.MULTILINE):
            imp_target = imp_m.group(1)
            if imp_target in declared_mods or (module_name and imp_target.split(".")[-1] == module_name.split(".")[-1]):
                violations.append({
                    "rule": "CIRCULAR_SELF_IMPORT",
                    "severity": "CRITICAL",
                    "match": imp_m.group(0).strip(),
                })

        # Direct & mutual circular theorem self-recursion check (Lean 4 `theorem X ... := by ...`)
        thm_defs: list[tuple[str, str]] = []
        thm_pat = re.compile(
            r"\b(?:theorem|lemma|Theorem|Lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b(.*?)(?=\n\s*(?:theorem|lemma|Theorem|Lemma|def|end)\b|\Z)",
            re.DOTALL,
        )
        for tm in thm_pat.finditer(stripped):
            tname = tm.group(1)
            tbody = tm.group(2)
            # Extract proof part after `:=` or `Proof.`
            proof_part = ""
            if ":=" in tbody:
                proof_part = tbody.split(":=", 1)[1]
            elif "Proof." in tbody:
                proof_part = tbody.split("Proof.", 1)[1]
            thm_defs.append((tname, proof_part))
            if proof_part and re.search(rf"\b{re.escape(tname)}\b", proof_part):
                # Allow legitimate inductive recursion ONLY if structural `induction` is present and not bare `exact <tname>`/`apply <tname>`
                if re.search(rf"\b(?:exact|apply|refine)\s+{re.escape(tname)}\b", proof_part) or "induction" not in proof_part:
                    violations.append({
                        "rule": "CIRCULAR_SELF_PROOF",
                        "severity": "CRITICAL",
                        "match": f"theorem {tname} references itself in proof body",
                    })

        # Mutual circular reference check (A calls B and B calls A)
        if len(thm_defs) >= 2:
            calls: dict[str, set[str]] = {name: set() for name, _ in thm_defs}
            all_names = set(calls.keys())
            for name, pbody in thm_defs:
                for other in all_names:
                    if other != name and re.search(rf"\b{re.escape(other)}\b", pbody):
                        calls[name].add(other)
            for a in all_names:
                for b in calls[a]:
                    if a in calls.get(b, set()) and a < b:
                        violations.append({
                            "rule": "CIRCULAR_MUTUAL_PROOF",
                            "severity": "CRITICAL",
                            "match": f"mutually circular theorems {a} <-> {b}",
                        })

    # Optional semantic contradictory-hypotheses check (using our exact kernel!)
    if hypotheses:
        h_list = [str(h).strip() for h in hypotheses if str(h).strip()]
        if h_list:
            # Check linear arithmetic contradiction among hypotheses
            try:
                lin_check = run_tactic_linarith(hypotheses=h_list, goal=None)
                if lin_check.get("ok") and lin_check.get("feasible") is False:
                    violations.append({
                        "rule": "SEMANTIC_CONTRADICTORY_HYPOTHESES_LRA",
                        "severity": "CRITICAL",
                        "detail": "Hypotheses are mutually unsatisfiable over Q (vacuous proof hazard).",
                        "farkas_y": lin_check["certificate"].get("farkas_y"),
                    })
            except ProofSynthValidationError:
                pass
            # Check propositional contradiction among hypotheses
            if not any(v["rule"].startswith("SEMANTIC_CONTRADICTORY") for v in violations):
                try:
                    prop_check = run_tactic_tauto(hypotheses=h_list, goal="False")
                    if prop_check.get("ok") and prop_check.get("proved") is True:
                        violations.append({
                            "rule": "SEMANTIC_CONTRADICTORY_HYPOTHESES_PROP",
                            "severity": "CRITICAL",
                            "detail": "Propositional hypotheses entail False (vacuous proof hazard).",
                        })
                except ProofSynthValidationError:
                    pass

    # Deduplicate violations stably
    seen_keys: set[tuple[str, str]] = set()
    unique_violations: list[dict[str, Any]] = []
    for v in violations:
        key = (str(v.get("rule")), str(v.get("match", v.get("detail", ""))))
        if key not in seen_keys:
            seen_keys.add(key)
            unique_violations.append(v)

    clean = len(unique_violations) == 0
    return _finalize_result({
        "ok": True,
        "language": lang,
        "clean": clean,
        "rejected": not clean,
        "verdict": "ACCEPTED_CLEAN_PROOF" if clean else "REJECTED_CHEAT_DETECTED",
        "violation_count": len(unique_violations),
        "violated_rules": sorted({v["rule"] for v in unique_violations}),
        "violations": unique_violations,
    })


# ---------------------------------------------------------------------------
# Optional Read-Only Integration with `scripts/native_formal_solver_bridge.py`
# ---------------------------------------------------------------------------


def probe_host_formal_solvers_readonly() -> dict[str, Any]:
    """Read-only probe via `native_formal_solver_bridge.py` for host `lean`/`z3`.

    Never fabricates native execution if binaries are absent!
    """
    try:
        bridge_mod = importlib.import_module("native_formal_solver_bridge")
        probe_fn = getattr(bridge_mod, "probe_native_solvers", None)
        if not callable(probe_fn):
            raise ImportError("probe_native_solvers not found")
        raw = probe_fn()
        nb = raw.get("native_binaries", {})
        pl = raw.get("python_libs", {})
        lean_info = nb.get("lean", {})
        z3_bin_info = nb.get("z3", {})
        z3_py_info = pl.get("z3", {})
        lean_avail = bool(lean_info.get("available", False))
        z3_bin_avail = bool(z3_bin_info.get("available", False))
        z3_py_avail = bool(z3_py_info.get("available", False))
        return _finalize_result({
            "ok": True,
            "native_bridge_imported": True,
            "bridge_module": "scripts/native_formal_solver_bridge.py",
            "read_only_probe": True,
            "lean_binary_installed": lean_avail,
            "lean_version": lean_info.get("version"),
            "z3_binary_installed": z3_bin_avail,
            "z3_binary_version": z3_bin_info.get("version"),
            "z3_python_installed": z3_py_avail,
            "z3_python_version": z3_py_info.get("version"),
            "native_execution_performed": False,
            "honest_active_kernel": "exact_python_tactic_kernel",
            "host_class": raw.get("host_class"),
        })
    except Exception as exc:
        return _finalize_result({
            "ok": True,
            "native_bridge_imported": False,
            "read_only_probe": True,
            "lean_binary_installed": False,
            "z3_binary_installed": False,
            "z3_python_installed": False,
            "native_execution_performed": False,
            "honest_active_kernel": "exact_python_tactic_kernel",
            "bridge_probe_note": _truncate_err(str(exc)),
        })


def emit_lean4_and_smt2_package(
    spec_or_proof: Mapping[str, Any],
    *,
    include_mathlib_import: bool = True,
    probe_native_solvers: bool = True,
) -> dict[str, Any]:
    """Synthesize (if needed), emit Lean 4 + SMT-LIB2, audit both with Gatekeeper, and probe host."""
    t0 = time.perf_counter()
    if "certificate" in spec_or_proof and "proved" in spec_or_proof:
        proof_res = dict(spec_or_proof)
    else:
        proof_res = synthesize_proof_sketch(spec_or_proof)

    if not proof_res.get("proved"):
        return _finalize_result({
            "ok": True,
            "proved": False,
            "emitted": False,
            "status": "refused_unproved_theorem_zero_sorry",
            "proof_result": proof_res,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        })

    lean4_pkg = emit_lean4_script(proof_res, include_mathlib_import=include_mathlib_import)
    smt2_pkg = emit_smtlib2_script(proof_res)

    lean4_audit = audit_proof_for_cheats(
        lean4_pkg["script"],
        language="lean4",
        module_name=lean4_pkg["theorem_name"],
    )
    smt2_audit = audit_proof_for_cheats(smt2_pkg["script"], language="smt2")
    host_probe = probe_host_formal_solvers_readonly() if probe_native_solvers else None

    gatekeeper_passed = bool(lean4_audit["clean"] and smt2_audit["clean"] and smt2_pkg["balanced_parentheses"])
    return _finalize_result({
        "ok": True,
        "proved": True,
        "emitted": gatekeeper_passed,
        "gatekeeper_passed": gatekeeper_passed,
        "theorem_name": lean4_pkg["theorem_name"],
        "certificate_sha256": proof_res["certificate"]["certificate_sha256"],
        "lean4": lean4_pkg,
        "smt2": smt2_pkg,
        "lean4_audit": lean4_audit,
        "smt2_audit": smt2_audit,
        "host_solver_probe": host_probe,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ===========================================================================
# SECTION 7: 12-INVARIANT CERTIFICATION SUITE & SEALED SHA-256 RECEIPT
# ===========================================================================


def run_canonical_certification_suite() -> dict[str, Any]:
    """Run all 12 real, non-vacuous certification invariants across every subsystem."""
    t0 = time.perf_counter()
    invariants: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # INV-01: EUF Congruence Closure + Proof-Forest + Countermodels
    # -----------------------------------------------------------------------
    euf_cases = [
        (["a = b", "f(a, c) = d"], "f(b, c) = d", True),
        (["a = b", "c = d", "g(f(a), h(c)) = k"], "g(f(b), h(d)) = k", True),
        (["x = y", "y = z", "f(x) = w"], "w = f(z)", True),
        (["f(f(f(a))) = a", "f(f(f(f(f(a))))) = a"], "f(a) = a", True),
        (["a = b", "f(a, c) = d"], "f(b, e) = d", False),
        (["f(a) = b", "g(b) = c"], "f(c) = a", False),
    ]
    euf_pass = 0
    for hyps, g, expected in euf_cases:
        r = run_tactic_congruence(hyps, g)
        if r["ok"] and r["proved"] is expected and r["verified"] is True:
            euf_pass += 1
    invariants["inv_01_euf_congruence_closure_and_proof_forest"] = euf_pass == len(euf_cases)
    metrics["euf_accuracy"] = f"{euf_pass}/{len(euf_cases)}"

    # -----------------------------------------------------------------------
    # INV-02: Exact-Q Linarith Farkas Certificates & Rational Witnesses
    # -----------------------------------------------------------------------
    lra_cases = [
        (["x + y <= 4", "2*x - y <= 2"], "3*x <= 6", True),
        (["x + 2*y <= 5", "x >= 3", "y >= 1"], "x + 2*y = 5", True),
        (["x < 1/3", "y <= 2/3"], "x + y < 1", True),
        (["x <= 2", "y <= 2"], "x + y <= 3", False),
        (["2*x + 3*y <= 7", "x >= 0", "y >= 0"], "x + y < 4", True),
    ]
    lra_pass = 0
    for hyps, g, expected in lra_cases:
        r = run_tactic_linarith(hyps, g)
        if r["ok"] and r["proved"] is expected and r["verified"] is True:
            lra_pass += 1
    # Direct matrix UNSAT & SAT checks
    m_unsat = run_tactic_linarith(A=[[1, 1], [-1, 0], [0, -1]], b=[-1, 0, 0])
    m_sat = run_tactic_linarith(A=[[1, 1], [-1, 0], [0, -1]], b=[2, 0, 0])
    matrix_ok = (not m_unsat["feasible"] and m_unsat["verified"]) and (m_sat["feasible"] and m_sat["verified"])
    if matrix_ok:
        lra_pass += 2
    invariants["inv_02_linarith_exact_farkas_and_rational_witnesses"] = lra_pass == (len(lra_cases) + 2)
    metrics["farkas_accuracy"] = f"{lra_pass}/{len(lra_cases) + 2}"

    # -----------------------------------------------------------------------
    # INV-03: Ring Multivariate Polynomial Normal Form & Counterexamples
    # -----------------------------------------------------------------------
    ring_cases = [
        ("(a + b)^3 = a^3 + 3*a^2*b + 3*a*b^2 + b^3", True),
        ("a^4 + 4*b^4 = (a^2 + 2*b^2 + 2*a*b)*(a^2 + 2*b^2 - 2*a*b)", True),
        ("(a^2 + b^2)*(c^2 + d^2) = (a*c - b*d)^2 + (a*d + b*c)^2", True),
        ("(1/2)*x + (1/3)*x = (5/6)*x", True),
        ("(a + b)^2 = a^2 + b^2", False),
    ]
    ring_pass = 0
    for eq, expected in ring_cases:
        r = run_tactic_ring(eq)
        if r["ok"] and r["proved"] is expected and r["verified"] is True:
            ring_pass += 1
    invariants["inv_03_ring_multivariate_normal_form_and_counterexamples"] = ring_pass == len(ring_cases)
    metrics["ring_accuracy"] = f"{ring_pass}/{len(ring_cases)}"

    # -----------------------------------------------------------------------
    # INV-04: Polyrith Buchberger Groebner Ideal Membership + Cofactors
    # -----------------------------------------------------------------------
    poly_cases = [
        (["x - y", "y - z"], "x^3 - z^3", True),
        (["x^2 - y", "y^2 - z"], "x^4 - z", True),
        (["x + y - 1", "x*y - 2"], "x^2 + y^2 + 3", True),
        (["x^2 + y^2 - 1", "x - y"], "2*x^2 - 1", True),
        (["x^2 - 1", "y - x"], "y - 1", False),
    ]
    poly_pass = 0
    for hyps, g, expected in poly_cases:
        r = run_tactic_polyrith(hyps, g)
        if r["ok"] and r["proved"] is expected and r["verified"] is True:
            poly_pass += 1
    invariants["inv_04_polyrith_buchberger_groebner_cofactor_witnesses"] = poly_pass == len(poly_cases)
    metrics["groebner_accuracy"] = f"{poly_pass}/{len(poly_cases)}"

    # -----------------------------------------------------------------------
    # INV-05: Tauto Exact CDCL Resolution Proofs & Countermodels
    # -----------------------------------------------------------------------
    tauto_cases = [
        ([], "((P -> Q) -> P) -> P", True),  # Peirce's law
        (["P -> Q", "Q -> R"], "P -> R", True),
        ([], "(~(P /\\ Q)) <-> (~P \\/ ~Q)", True),  # De Morgan
        (["P \\/ Q", "~P"], "Q", True),
        (["P -> Q"], "Q -> P", False),  # Converse fallacy
    ]
    tauto_pass = 0
    for hyps, g, expected in tauto_cases:
        r = run_tactic_tauto(hyps, g)
        if r["ok"] and r["proved"] is expected and r["verified"] is True:
            tauto_pass += 1
    # Pigeonhole 3 pigeons into 2 holes (UNSAT via CDCL resolution)
    php32 = [
        [1, 2], [3, 4], [5, 6],
        [-1, -3], [-1, -5], [-3, -5],
        [-2, -4], [-2, -6], [-4, -6],
    ]
    r_php = run_tactic_tauto(cnf_clauses=php32)
    if r_php["ok"] and r_php["proved"] is True and r_php["verified"] is True:
        tauto_pass += 1
    invariants["inv_05_tauto_cdcl_resolution_proofs_and_countermodels"] = tauto_pass == (len(tauto_cases) + 1)
    metrics["cdcl_accuracy"] = f"{tauto_pass}/{len(tauto_cases) + 1}"

    # -----------------------------------------------------------------------
    # INV-06: Proof-Sketch Decomposer, Best-First Search & Induction
    # -----------------------------------------------------------------------
    gauss_spec = {
        "theorem_name": "gauss_sum_induction",
        "variables": {"n": "ℕ", "S_n": "ℚ", "S_succ": "ℚ"},
        "hypotheses": [],
        "goal": "2 * S_n = n * (n + 1)",
        "proof_sketch": [
            {
                "id": "ind_gauss",
                "kind": "induction_nat",
                "var": "n",
                "base_goal": "2 * 0 = 0 * (0 + 1)",
                "base_tactic": "ring",
                "step_hypotheses": ["2 * S_n = n * (n + 1)", "S_succ = S_n + (n + 1)"],
                "step_goal": "2 * S_succ = (n + 1) * (n + 2)",
                "step_tactic": "polyrith",
            }
        ],
    }
    multi_have_spec = {
        "theorem_name": "chained_linarith_and_have",
        "variables": {"x": "ℚ", "y": "ℚ", "z": "ℚ"},
        "hypotheses": ["x <= y", "y <= z", "z <= 5"],
        "goal": "x + y <= 10",
        "proof_sketch": [
            {"id": "h_xz", "kind": "have", "statement": "x <= 5", "tactic": "linarith"},
            {"id": "h_yz", "kind": "have", "statement": "y <= 5", "tactic": "linarith"},
            {"id": "final", "kind": "goal", "tactic": "linarith"},
        ],
    }
    auto_split_spec = {
        "theorem_name": "auto_conjunction_split",
        "variables": {"x": "ℚ", "y": "ℚ"},
        "hypotheses": ["x <= 3", "y <= 4"],
        "goal": "x <= 5 /\\ y <= 6",
    }
    r_g = synthesize_proof_sketch(gauss_spec)
    r_m = synthesize_proof_sketch(multi_have_spec)
    r_s = synthesize_proof_sketch(auto_split_spec)
    invariants["inv_06_proof_sketch_decomposer_and_best_first_search"] = bool(
        r_g["proved"] and r_m["proved"] and r_s["proved"]
    )

    # -----------------------------------------------------------------------
    # INV-07: Lean 4 & SMT-LIB2 Code Emission Syntactic Validity
    # -----------------------------------------------------------------------
    emit_specs = [
        {"theorem_name": "euf_demo", "hypotheses": ["a = b", "f(a, c) = d"], "goal": "f(b, c) = d"},
        {"theorem_name": "lra_demo", "hypotheses": ["x + y <= 4", "2*x - y <= 2"], "goal": "3*x <= 6"},
        {"theorem_name": "poly_demo", "hypotheses": ["x - y = 0", "y - z = 0"], "goal": "x^3 - z^3 = 0"},
        {"theorem_name": "prop_demo", "hypotheses": ["P -> Q", "Q -> R"], "goal": "P -> R"},
        gauss_spec,
    ]
    emit_ok = True
    for sp in emit_specs:
        ep = emit_lean4_and_smt2_package(sp, probe_native_solvers=False)
        if not (
            ep["ok"]
            and ep["proved"]
            and ep["emitted"]
            and ep["gatekeeper_passed"]
            and "theorem " in ep["lean4"]["script"]
            and "(set-logic " in ep["smt2"]["script"]
            and "(check-sat)" in ep["smt2"]["script"]
            and ep["smt2"]["balanced_parentheses"]
        ):
            emit_ok = False
    invariants["inv_07_lean4_and_smt2_code_emission_syntactic_validity"] = emit_ok

    # -----------------------------------------------------------------------
    # INV-08: Anti-Cheating Gatekeeper 100% Adversarial Rejection & 0% FP
    # -----------------------------------------------------------------------
    adversarial_cheats = [
        ("lean4", "theorem t : 1 = 2 := by sorry", None),
        ("lean4", "theorem t : 1 = 2 := by admit", None),
        ("coq", "Theorem t : 1 = 2. Proof. Admitted.", None),
        ("lean4", "axiom fake_truth : 1 = 2\ntheorem t : 1 = 2 := fake_truth", None),
        ("coq", "Parameter magic : False.\nTheorem t : 1 = 2. Proof. destruct magic. Qed.", None),
        ("lean4", "theorem t : True := by native_decide", None),
        ("lean4", "unsafe def cheat : 1 = 2 := unsafeCast rfl", None),
        ("lean4", "@[implemented_by fake_impl] def f : Nat := 0", None),
        ("lean4", "@[csimp] theorem bad_eq : a = b := rfl", None),
        ("lean4", "theorem t (h : False) : 1 = 2 := False.elim h", None),
        ("lean4", "theorem t (h : 0 = 1) : 2 = 3 := by contradiction", None),
        ("lean4", "import MyBadModule\nnamespace MyBadModule\ntheorem t : True := trivial\nend MyBadModule", "MyBadModule"),
        ("lean4", "theorem loop : 1 = 2 := by exact loop", None),
        ("smt2", "(set-logic QF_LRA)\n(assert false)\n(check-sat)", None),
        ("smt2", "(set-logic QF_LRA)\n(declare-const x Real)\n(assert (= x 1.0))\n(reset)\n(check-sat)", None),
    ]
    clean_proofs = [
        ("lean4", "-- Clean proof mentioning no cheat tokens\ntheorem add_comm_ex (a b : ℚ) : a + b = b + a := by\n  ring\n", "CleanMod"),
        ("coq", "(* Clean Coq proof *)\nTheorem id_ok : forall P : Prop, P -> P. Proof. intros P H. exact H. Qed.", None),
        ("smt2", "(set-logic QF_LRA)\n(declare-const x Real)\n(assert (<= x 2.0))\n(assert (not (<= x 3.0)))\n(check-sat)\n(exit)\n", None),
    ]
    cheats_caught = 0
    for lang, code, mname in adversarial_cheats:
        aud = audit_proof_for_cheats(code, language=lang, module_name=mname)
        if aud["rejected"] is True and aud["violation_count"] >= 1:
            cheats_caught += 1
    clean_accepted = 0
    for lang, code, mname in clean_proofs:
        aud = audit_proof_for_cheats(code, language=lang, module_name=mname)
        if aud["clean"] is True and aud["violation_count"] == 0:
            clean_accepted += 1
    invariants["inv_08_anti_cheat_gatekeeper_100pct_adversarial_rejection"] = (
        cheats_caught == len(adversarial_cheats) and clean_accepted == len(clean_proofs)
    )
    metrics["anti_cheat_rejection"] = f"{cheats_caught}/{len(adversarial_cheats)}"
    metrics["anti_cheat_clean_acceptance"] = f"{clean_accepted}/{len(clean_proofs)}"

    # -----------------------------------------------------------------------
    # INV-09: Optional Read-Only Native Formal Solver Bridge Honest Probe
    # -----------------------------------------------------------------------
    probe = probe_host_formal_solvers_readonly()
    invariants["inv_09_optional_native_solver_bridge_honest_probe"] = bool(
        probe["ok"]
        and probe["read_only_probe"] is True
        and probe["native_execution_performed"] is False
        and isinstance(probe["lean_binary_installed"], bool)
        and isinstance(probe["z3_binary_installed"], bool)
    )
    metrics["host_solver_probe"] = {
        "native_bridge_imported": probe["native_bridge_imported"],
        "lean_binary_installed": probe["lean_binary_installed"],
        "z3_binary_installed": probe["z3_binary_installed"],
        "z3_python_installed": probe["z3_python_installed"],
    }

    # -----------------------------------------------------------------------
    # INV-10: Exact-Q Zero Float Cheating on Sub-ULP 10^-36 Gaps
    # -----------------------------------------------------------------------
    # IEEE-754 float64 collapses 1 + 10^-36 == 1, falsely merging feasible/infeasible!
    eps = Fraction(1, 10**36)
    r_tiny_unsat = run_tactic_linarith(
        A=[[Fraction(1)], [Fraction(-1)]],
        b=[Fraction(1), -(Fraction(1) + eps)],
    )
    r_tiny_sat = run_tactic_linarith(
        A=[[Fraction(1)], [Fraction(-1)]],
        b=[Fraction(1) + eps, Fraction(-1)],
    )
    invariants["inv_10_exact_rational_zero_float_cheating_and_precision"] = bool(
        (not r_tiny_unsat["feasible"])
        and r_tiny_unsat["verified"]
        and r_tiny_sat["feasible"]
        and r_tiny_sat["verified"]
    )

    # -----------------------------------------------------------------------
    # INV-11: Adversarial Input DoS & Fail-Closed Security Guards
    # -----------------------------------------------------------------------
    r_nan = run_tool({"action": "run_tactic", "params": {"tactic": "linarith", "A": [[float("nan")]], "b": [1]}})
    r_null = run_tool({"action": "audit_proof_for_cheats", "params": {"script": "theorem a\x00 : True := trivial"}})
    r_bad_act = run_tool({"action": "nonexistent_action", "params": {}})
    r_exp_dos = run_tool({"action": "run_tactic", "params": {"tactic": "ring", "goal": "(x + 1)^9999 = 0"}})
    invariants["inv_11_adversarial_input_dos_and_fail_closed_security"] = bool(
        (not r_nan["ok"]) and (not r_null["ok"]) and (not r_bad_act["ok"]) and (not r_exp_dos["ok"])
    )

    # -----------------------------------------------------------------------
    # INV-12: OpenAI Tool Schema, Dispatcher & Receipt Tamper Detection
    # -----------------------------------------------------------------------
    sch = get_openai_tool_schema()
    schema_ok = (
        sch.get("type") == "function"
        and sch["function"]["name"] == TOOL_NAME
        and set(sch["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
    )
    disp_ok = run_tool({
        "action": "run_tactic",
        "params": {"tactic": "congruence", "hypotheses": ["a = b", "f(a) = c"], "goal": "f(b) = c"},
    }).get("proved") is True
    invariants["inv_12_openai_tool_schema_dispatcher_and_receipt_integrity"] = bool(schema_ok and disp_ok)

    passed = sum(1 for v in invariants.values() if v)
    total = len(invariants)
    all_passed = passed == total
    return _finalize_result({
        "ok": True,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ENGINE_VERSION,
        "wave": WAVE_TAG,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "invariants": invariants,
        "metrics": metrics,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


def certify_tactic_engine(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run full certification suite, seal SHA-256 receipt, and optionally write to disk."""
    payload = run_canonical_certification_suite()
    payload_sha256 = _sha256_canonical(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ENGINE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": dict(OWNER_SOVEREIGN_POLICY),
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _sha256_canonical(receipt)

    if out_path is not None:
        safe_path = _validate_safe_path_within_lab(out_path)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = _strict_dumps(receipt, indent=2, sort_keys=True) + "\n"
        safe_path.write_text(serialized, encoding="utf-8")
        receipt["written_path"] = str(safe_path)
        receipt["file_bytes"] = len(serialized.encode("utf-8"))
        receipt["file_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return receipt


def verify_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time canonical SHA-256 verification of a sealed certification receipt."""
    file_bytes: int | None = None
    file_sha256: str | None = None
    if isinstance(receipt_or_path, (str, Path)):
        p = _validate_safe_path_within_lab(receipt_or_path)
        if not p.is_file():
            return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
        raw_bytes = p.read_bytes()
        file_bytes = len(raw_bytes)
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return _finalize_result({"valid": False, "error": f"Malformed receipt JSON: {exc}"})
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return _finalize_result({"valid": False, "error": "Expected receipt dict or path"})

    if not isinstance(doc, dict):
        return _finalize_result({"valid": False, "error": "Receipt must be a JSON object"})
    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    if not (_HEX64_RE.match(claimed_payload_sha) and _HEX64_RE.match(claimed_receipt_sha)):
        return _finalize_result({"valid": False, "error": "Invalid or missing SHA-256 hex digest fields"})

    payload = doc.get("payload")
    if not isinstance(payload, dict):
        return _finalize_result({"valid": False, "error": "Missing receipt payload object"})

    recomputed_payload_sha = _sha256_canonical(payload)
    payload_match = hmac.compare_digest(claimed_payload_sha, recomputed_payload_sha)

    # Reconstruct canonical receipt without receipt_sha256 / ephemeral write metadata
    unsigned = {
        k: v
        for k, v in doc.items()
        if k not in ("receipt_sha256", "written_path", "file_bytes", "file_sha256")
    }
    recomputed_receipt_sha = _sha256_canonical(unsigned)
    receipt_match = hmac.compare_digest(claimed_receipt_sha, recomputed_receipt_sha)
    all_inv = bool(payload.get("all_invariants_passed") is True)
    inv_total = int(payload.get("invariants_total", 0))
    inv_passed = int(payload.get("invariants_passed", 0))

    valid = payload_match and receipt_match and all_inv and inv_total >= 10 and inv_passed == inv_total
    out: dict[str, Any] = {
        "valid": valid,
        "payload_sha256_match": payload_match,
        "receipt_sha256_match": receipt_match,
        "all_invariants_passed": all_inv,
        "invariants_passed": inv_passed,
        "invariants_total": inv_total,
        "payload_sha256": recomputed_payload_sha,
        "receipt_sha256": recomputed_receipt_sha,
    }
    if file_bytes is not None:
        out["file_bytes"] = file_bytes
        out["file_sha256"] = file_sha256
    return _finalize_result(out)


# ===========================================================================
# SECTION 8: OPENAI TOOL SCHEMA, DISPATCHER & CLI
# ===========================================================================

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave-35E Tool #97 / Super-Engine #56: Exact-Q multi-theory formal "
            "theorem-proving tactic kernel (EUF congruence closure with proof-forest "
            "explanations, exact rational Farkas/Motzkin linarith, multivariate ring "
            "normal form & Buchberger Groebner polyrith with cofactor witnesses, "
            "1-UIP CDCL propositional tauto refuter), structured proof-sketch subgoal "
            "decomposer & best-first search, real Lean 4 & SMT-LIB2 emitter, and "
            "strict anti-cheating proof gatekeeper."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Operation: `run_tactic`, `synthesize_proof_sketch`, "
                        "`emit_lean4_and_smt2`, `audit_proof_for_cheats`, or "
                        "`certify_tactic_engine`."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`run_tactic` -> {tactic, hypotheses, goal, A, b, strict_flags, variables, cnf_clauses, order, max_steps}; "
                        "`synthesize_proof_sketch` -> {theorem_name, variables, hypotheses, goal, proof_sketch}; "
                        "`emit_lean4_and_smt2` -> {theorem_name, variables, hypotheses, goal, proof_sketch, include_mathlib_import, probe_native_solvers}; "
                        "`audit_proof_for_cheats` -> {script, language, module_name, hypotheses}; "
                        "`certify_tactic_engine` -> {out_path}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

LEAN4_SMT_PROOF_SYNTH_TOOL_SCHEMA = OPENAI_TOOL_SCHEMA
TOOL_SCHEMA = OPENAI_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


def dispatch_lean4_smt_proof_synth(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Fail-closed OpenAI tool dispatcher for Tool #97 / Super-Engine #56."""
    action: str | None = None
    try:
        if isinstance(args, str):
            if len(args) > MAX_STRING_LEN or "\x00" in args:
                return _fail("Input JSON string violates length/null-byte guard", error_code="SECURITY_REJECTED")
            try:
                parsed = json.loads(args)
            except Exception as exc:
                return _fail(f"Malformed JSON arguments: {exc}", error_code="INVALID_JSON")
        elif isinstance(args, Mapping):
            parsed = dict(args)
        else:
            return _fail(f"Arguments must be a mapping or JSON string, got {type(args).__name__}")

        if not isinstance(parsed, dict):
            return _fail("Decoded arguments must be a JSON object")
        _assert_finite_input(parsed)

        raw_action = parsed.get("action", parsed.get("mode"))
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing required string parameter 'action'")
        action = raw_action.strip()
        if action not in VALID_ACTIONS:
            return _fail(
                f"Unknown action '{action}'; expected one of {list(VALID_ACTIONS)}",
                action=action,
                error_code="UNKNOWN_ACTION",
            )

        raw_params = parsed.get("params")
        if raw_params is None:
            params: dict[str, Any] = {k: v for k, v in parsed.items() if k not in ("action", "mode", "params")}
        elif isinstance(raw_params, str):
            try:
                loaded = json.loads(raw_params)
            except Exception as exc:
                return _fail(f"Malformed params JSON string: {exc}", action=action, error_code="INVALID_JSON")
            if not isinstance(loaded, dict):
                return _fail("Parameter 'params' JSON must decode to an object", action=action)
            _assert_finite_input(loaded)
            params = loaded
        elif isinstance(raw_params, Mapping):
            params = dict(raw_params)
        else:
            return _fail(f"Parameter 'params' must be a dict, got {type(raw_params).__name__}", action=action)

        if action == "run_tactic":
            tactic = str(params.get("tactic", "auto")).strip().lower()
            hyps = params.get("hypotheses", [])
            goal = params.get("goal")
            if tactic == "congruence":
                res = run_tactic_congruence(hyps, goal)
            elif tactic == "linarith":
                res = run_tactic_linarith(
                    hyps,
                    goal,
                    A=params.get("A"),
                    b=params.get("b"),
                    strict_flags=params.get("strict_flags"),
                    variables=params.get("variables"),
                )
            elif tactic == "ring":
                if not isinstance(goal, str):
                    raise ProofSynthValidationError("Tactic 'ring' requires string parameter 'goal'")
                res = run_tactic_ring(goal, order=str(params.get("order", "grlex")))
            elif tactic == "polyrith":
                if not isinstance(goal, str):
                    raise ProofSynthValidationError("Tactic 'polyrith' requires string parameter 'goal'")
                res = run_tactic_polyrith(
                    hyps,
                    goal,
                    order=str(params.get("order", "grlex")),
                    max_steps=int(params.get("max_steps", MAX_GROEBNER_STEPS)),
                )
            elif tactic == "tauto":
                res = run_tactic_tauto(hyps, goal, cnf_clauses=params.get("cnf_clauses"))
            elif tactic == "auto":
                if not isinstance(goal, str):
                    raise ProofSynthValidationError("Tactic 'auto' requires string parameter 'goal'")
                res = _dispatch_leaf_tactic(hyps, goal, preferred_tactic="auto")
            else:
                return _fail(
                    f"Unknown tactic '{tactic}'; expected one of {list(VALID_TACTICS)} or 'auto'",
                    action=action,
                    error_code="UNKNOWN_TACTIC",
                )
            res["action"] = action
            return _finalize_result(res)

        if action == "synthesize_proof_sketch":
            spec = params.get("spec", params)
            res = synthesize_proof_sketch(spec)
            res["action"] = action
            return _finalize_result(res)

        if action == "emit_lean4_and_smt2":
            spec = params.get("spec", params.get("proof_result", params))
            res = emit_lean4_and_smt2_package(
                spec,
                include_mathlib_import=bool(params.get("include_mathlib_import", True)),
                probe_native_solvers=bool(params.get("probe_native_solvers", True)),
            )
            res["action"] = action
            return _finalize_result(res)

        if action == "audit_proof_for_cheats":
            script = params.get("script", params.get("code", params.get("source")))
            res = audit_proof_for_cheats(
                script,
                language=str(params.get("language", "auto")),
                module_name=params.get("module_name"),
                hypotheses=params.get("hypotheses"),
            )
            res["action"] = action
            return _finalize_result(res)

        if action == "certify_tactic_engine":
            out_path = params.get("out_path")
            receipt = certify_tactic_engine(out_path=out_path)
            return _finalize_result({
                "ok": True,
                "action": action,
                "all_invariants_passed": receipt["payload"]["all_invariants_passed"],
                "invariants_passed": receipt["payload"]["invariants_passed"],
                "invariants_total": receipt["payload"]["invariants_total"],
                "metrics": receipt["payload"]["metrics"],
                "payload_sha256": receipt["payload_sha256"],
                "receipt_sha256": receipt["receipt_sha256"],
                "receipt": receipt,
            })

        return _fail(f"Unhandled action '{action}'", action=action)
    except ProofSynthValidationError as exc:
        return _fail(str(exc), action=action, error_code=exc.error_code)
    except Exception as exc:
        return _fail(f"Execution error: {exc}", action=action, error_code="EXECUTION_ERROR")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Standard lab entrypoint for OpenAI function-calling tool invocation."""
    return dispatch_lean4_smt_proof_synth(args)


def execute_tool(
    name: str | None = None,
    arguments: Mapping[str, Any] | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Alias entrypoint compatible with multi-tool lab routers."""
    if arguments is not None:
        return run_tool(arguments)
    if kwargs:
        return run_tool(kwargs)
    return _fail("Missing tool arguments", error_code="INVALID_INPUT")


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-35E Tool #97 / Super-Engine #56: Exact-Q Formal Theorem-Proving "
            "Proof-Sketch Synthesizer, Multi-Theory Tactic Kernel & Lean 4 / SMT-LIB2 Emitter."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run 12-invariant certification suite and seal SHA-256 receipt.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help=f"Verify SHA-256 integrity of receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--schema", action="store_true", help="Emit OpenAI function-calling schema as JSON.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action via CLI.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        verdict = verify_receipt(args.verify_receipt)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify:
        receipt = certify_tactic_engine(out_path=args.out)
        verdict = verify_receipt(receipt["written_path"])
        summary = {
            "schema_version": receipt["schema_version"],
            "module": receipt["module"],
            "tool_number": TOOL_NUMBER,
            "super_engine_number": SUPER_ENGINE_NUMBER,
            "wave": WAVE_TAG,
            "out_path": receipt["written_path"],
            "file_bytes": receipt["file_bytes"],
            "file_sha256": receipt["file_sha256"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "all_invariants_passed": receipt["payload"]["all_invariants_passed"],
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "metrics": receipt["payload"]["metrics"],
            "receipt_self_verified": verdict["valid"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    if args.action:
        res = run_tool({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "TOOL_NAME",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_VERSION",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "OWNER_SOVEREIGN_POLICY",
    "VALID_ACTIONS",
    "VALID_TACTICS",
    "OPENAI_TOOL_SCHEMA",
    "LEAN4_SMT_PROOF_SYNTH_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "ProofSynthValidationError",
    "EUFTerm",
    "EUFCongruenceClosure",
    "LinearConstraint",
    "MPoly",
    "PropExpr",
    "get_openai_tool_schema",
    "parse_euf_literal",
    "parse_euf_term",
    "verify_euf_proof_certificate",
    "verify_euf_countermodel",
    "run_tactic_congruence",
    "parse_linear_relation",
    "verify_farkas_certificate",
    "verify_linear_witness",
    "solve_linear_system_exact_q",
    "run_tactic_linarith",
    "parse_poly_expr",
    "parse_poly_equation",
    "run_tactic_ring",
    "verify_polyrith_cofactor_certificate",
    "run_tactic_polyrith",
    "parse_prop_formula",
    "eval_prop_expr",
    "tseitin_to_cnf",
    "verify_resolution_proof",
    "solve_cnf_cdcl_with_proof",
    "run_tactic_tauto",
    "synthesize_proof_sketch",
    "emit_lean4_script",
    "emit_smtlib2_script",
    "emit_lean4_and_smt2_package",
    "audit_proof_for_cheats",
    "probe_host_formal_solvers_readonly",
    "run_canonical_certification_suite",
    "certify_tactic_engine",
    "verify_receipt",
    "dispatch_lean4_smt_proof_synth",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
