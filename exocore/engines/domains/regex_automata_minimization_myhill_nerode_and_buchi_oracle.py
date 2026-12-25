#!/usr/bin/env python3
"""Wave-53A — Tool #155:
Exact Regex -> Thompson NFA -> Subset DFA -> Hopcroft Minimization,
Myhill-Nerode Distinguishing-Suffix Witness, Pumping/Census Matrix Power,
and Omega-Regular Buchi Automaton Emptiness & Lasso Verifier Oracle
(`regex_automata_minimization_myhill_nerode_and_buchi_oracle.py`).

100% deterministic, zero-fabrication formal-language & automata-theory oracle
built purely on Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO
`re` backtracking DoS, ZERO `eval`/`exec`/`pickle`/`yaml`/`subprocess`/network;
strict fail-closed input & resource caps; constant-time SHA-256 receipt sealing;
strict RFC-8259 finite JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path; Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems (Zero Stubs):
  1. Safe Recursive-Descent Regex Parser:
     - Supports union `|`, concatenation, Kleene star `*`, plus `+`, optional `?`,
       grouping `(...)`, epsilon `ε` / `""`, empty language `∅`, and escaped or
       character literals with strict depth/length/AST-node bounds.
     - Immune to catastrophic backtracking (zero `re` module usage).
  2. Thompson ε-NFA -> Exact ε-Closure Subset DFA -> Hopcroft O(n log n) Minimal DFA:
     - Exact Thompson construction with strict NFA state cap.
     - Exact ε-closure subset construction with strict DFA state cap (defends
       against exponential NFA->DFA blowup inputs like `(a|b)*a(a|b)^k`).
     - Genuine Hopcroft O(|Σ| n log n) partition refinement with canonical
       lexicographic BFS state renumbering (isomorphism invariant: equivalent
       languages yield bit-for-bit identical canonical minimal DFAs).
  3. Explicit Myhill-Nerode Distinguishing-Suffix Witness Table:
     - Exact level-by-level reverse pair-graph BFS producing the shortest
       lexicographically smallest distinguishing suffix w_{p,q} for EVERY pair
       of distinct states (p, q) in the minimal DFA.
     - Independently verified on BOTH minimal DFA and original Thompson NFA/DFA
       along canonical access strings x_p, x_q.
  4. Exact DFA Equivalence, Inclusion, Boolean Operations & Shortest Counterexamples:
     - Product-automaton BFS over unified alphabet proving L(A) = L(B),
       L(A) ⊆ L(B), L(B) ⊆ L(A), L(A) ∩ L(B) = ∅, or emitting exact shortest
       independently verified counterexample strings w ∈ L(A) △ L(B),
       L(A) \\ L(B), L(B) \\ L(A), and L(A) ∩ L(B).
     - Exact complement, intersection, union, difference, symmetric difference.
  5. Pumping-Lemma, Structure, Star-Height & Transition-Matrix Census Analyzer:
     - Exact shortest accepted word, finiteness/infiniteness (cycle in live
       subgraph), exact finite cardinality & longest word when finite, and
       explicit Pumping-Lemma decomposition (u, v, w) with |v| >= 1, |uv| <= p
       and verified pumped words u v^k w ∈ L when infinite.
     - Exact Brzozowski left-quotient count (= |Q_min|), syntactic star-height,
       exact cycle rank (bitmask DP on live SCCs <= 12), and exact language
       star-height (finite, star-height-1, cycle-rank-1, and McNaughton
       pure-group theorem).
     - Exact language census c(n) = e_0^T M^n 1_F via arbitrary-precision Python
       integer matrix exponentiation + NumPy int64 cross-check + bounded brute
       force parity.
  6. ω-Regular Büchi Automaton Emptiness, Accepting Lasso & 2-Track Intersection:
     - Strictly iterative Tarjan SCC decomposition (zero recursion-limit risk)
       checking for reachable non-trivial SCCs intersecting F.
     - Emits explicitly verified ultimate-periodic ω-word lassos `prefix · (cycle)^ω`
       checked by independent `verify_buchi_lasso`, or explicit SCC emptiness proof.
     - Exact 2-track Choueka synchronous product Büchi intersection B_1 ∩ B_2
       with independent lasso projection verification on B_∩, B_1, and B_2.
  7. Independent Machine-Checked Witness Verifier (`verify_automata_witness`):
     - Re-verifies SHA-256 digest integrity, bounded NFA-vs-DFA equivalence,
       Myhill-Nerode pairwise distinguishability, equivalence counterexamples,
       pumping-lemma witnesses, transition-matrix census, and Büchi lassos /
       emptiness, rejecting both digest tampering and semantic witness forgery.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "regex_automata_minimization_myhill_nerode_and_buchi_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-53A"
TOOL_NUMBER = 155
SCHEMA_VERSION = "exocore.regex_automata_buchi_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.regex_automata_buchi_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "regex_automata_buchi_oracle_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "regex_to_minimal_dfa",
    "myhill_nerode_witness",
    "dfa_equivalence_and_operations",
    "pumping_lemma_and_census",
    "buchi_emptiness_and_lasso",
    "buchi_intersection",
    "verify_automata_witness",
    "certify_regex_automata_buchi_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 20
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_INT = 1_000_000_000

# Automata-specific combinatorial caps so adversarial fuzzer inputs never hang or OOM
MAX_REGEX_LEN = 512
MAX_REGEX_DEPTH = 48
MAX_AST_NODES = 1_024
MAX_ALPHABET_SIZE = 64
MAX_NFA_STATES = 2_048
MAX_DFA_STATES = 512
MAX_ALLOWED_DFA_STATES = 1_024
MAX_PRODUCT_STATES = 4_096
MAX_MYHILL_NERODE_STATES = 80
MAX_TEST_WORDS = 256
MAX_TEST_WORD_LEN = 2_048
MAX_BOUNDED_CHECK_WORDS = 1_024
MAX_CENSUS_N = 200
MAX_CENSUS_LENGTHS_COUNT = 64
MAX_PUMP_EXPONENTS = 16
MAX_PUMP_K = 20
MAX_EXACT_CYCLE_RANK_SCC = 12
MAX_BUCHI_STATES = 1_024
MAX_BUCHI_TRANSITIONS = 16_384
MAX_BUCHI_PRODUCT_STATES = 4_096
MAX_FINITE_ENUM = 64

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "base_weight_mutation": 0.0,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}

_SENSITIVE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/var/root",
    "/private/etc",
    "/.ssh/",
)

_UNSET = object()


class AutomataOracleError(ValueError):
    """Fail-closed validation, parsing, or combinatorial cap error."""


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

REGEX_AUTOMATA_BUCHI_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Deterministic formal-language and automata-theory oracle: safe recursive-descent "
            "regex parser (zero backtracking DoS), Thompson ε-NFA -> subset DFA -> Hopcroft "
            "O(n log n) canonical minimal DFA, explicit Myhill-Nerode pairwise distinguishing-"
            "suffix witnesses, exact DFA equivalence/inclusion/boolean operations with shortest "
            "counterexamples, Pumping-Lemma & transition-matrix language census, and ω-regular "
            "Büchi automaton Tarjan-SCC emptiness, accepting lasso verification, and 2-track "
            "synchronous product intersection with SHA-256 tamper-evident witness verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "The formal-language / automata oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: regex / alphabet / dfa / automaton_a / "
                        "automaton_b / operation / census_lengths / pump_exponents / buchi / "
                        "buchi_a / buchi_b / certificate."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

TOOL_SCHEMA = REGEX_AUTOMATA_BUCHI_ORACLE_SCHEMA
OPENAI_TOOL_SCHEMA = REGEX_AUTOMATA_BUCHI_ORACLE_SCHEMA


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a copy of the Owner-Sovereign invariant contract."""
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(REGEX_AUTOMATA_BUCHI_ORACLE_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON, SHA-256 Sealing & Input Hardening Utilities
# ---------------------------------------------------------------------------

def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize strictly finite RFC-8259 JSON (rejects NaN/Infinity)."""
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False, ensure_ascii=False)


def _canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 digest over strictly finite sorted JSON."""
    raw = _strict_dumps(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _truncate_error(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[: MAX_ERROR_CHARS - 3] + "..."
    return clean


def _validate_safe_out_path(path: Path) -> Path:
    resolved = path.resolve()
    s = str(resolved)
    for frag in _SENSITIVE_PATH_FRAGMENTS:
        if frag in s:
            raise AutomataOracleError(f"Refusing to write to sensitive path: {s}")
    return resolved


def _validate_payload_structure(obj: Any, *, depth: int = 0, counter: list[int] | None = None) -> None:
    """Fail-closed recursive structural validator rejecting NaN/Inf, deep nesting, and huge payloads."""
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_TOTAL_PARAM_NODES:
        raise AutomataOracleError(f"Payload exceeds maximum node budget ({MAX_TOTAL_PARAM_NODES})")
    if depth > MAX_NESTING_DEPTH:
        raise AutomataOracleError(f"Payload nesting depth exceeds maximum ({MAX_NESTING_DEPTH})")

    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if abs(obj) > MAX_SAFE_INT:
            raise AutomataOracleError(f"Integer magnitude exceeds safe bound ({MAX_SAFE_INT})")
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AutomataOracleError("Non-finite float (NaN/Inf) is forbidden")
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise AutomataOracleError(f"String exceeds maximum length ({MAX_STRING_LEN})")
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _validate_payload_structure(item, depth=depth + 1, counter=counter)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, (str, int)) or isinstance(k, bool):
                raise AutomataOracleError(f"Mapping key must be str or int, got {type(k).__name__}")
            if isinstance(k, str) and len(k) > MAX_STRING_LEN:
                raise AutomataOracleError(f"Mapping key exceeds maximum length ({MAX_STRING_LEN})")
            _validate_payload_structure(v, depth=depth + 1, counter=counter)
        return
    raise AutomataOracleError(f"Unsupported payload value type: {type(obj).__name__}")


def _require_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise AutomataOracleError(f"Parameter '{name}' must be an int, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise AutomataOracleError(f"Parameter '{name}' must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise AutomataOracleError(f"Parameter '{name}' must be <= {max_val}, got {val}")
    return val


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AutomataOracleError(f"Parameter '{name}' must be a bool, got {type(val).__name__}")
    return val


def _seal_witness(action: str, body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 witness digest and Owner-Sovereign contract."""
    payload = copy.deepcopy(body)
    payload["schema_version"] = SCHEMA_VERSION
    payload["tool"] = TOOL_NAME
    payload["tool_number"] = TOOL_NUMBER
    payload["action"] = action
    payload["base_weight_mutation"] = 0.0
    payload_sha = _canonical_sha256(payload)
    out = dict(payload)
    out["ok"] = True
    out["witness_sha256"] = payload_sha
    out["owner_sovereign"] = owner_sovereign_contract()
    # Final strict finite JSON guard
    _strict_dumps(out)
    return out


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Seal a certification receipt with payload_sha256 and receipt_sha256."""
    payload_copy = copy.deepcopy(payload)
    payload_sha = _canonical_sha256(payload_copy)
    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_copy,
        "payload_sha256": payload_sha,
    }
    envelope["receipt_sha256"] = _canonical_sha256(envelope)
    _strict_dumps(envelope)
    return envelope


def _fail(action: str, error: str, *, error_code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    res = {
        "ok": False,
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "action": action,
        "error_code": error_code,
        "error": _truncate_error(error),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    _strict_dumps(res)
    return res


# ---------------------------------------------------------------------------
# 1. Safe Recursive-Descent Regex Parser (Zero Backtracking, Zero `re`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegexNode:
    kind: str  # "EMPTY", "EPS", "CHAR", "CONCAT", "UNION", "STAR", "PLUS", "OPT"
    value: str = ""
    children: tuple["RegexNode", ...] = ()


_EPS_CHAR = "\u03b5"     # ε
_EMPTY_CHAR = "\u2205"   # ∅
_METACHARS = frozenset({"|", "*", "+", "?", "(", ")", "\\"})
_QUANTIFIERS = frozenset({"*", "+", "?"})


class _SafeRegexParser:
    """Strict bounded recursive-descent parser for formal regular expressions.

    Grammar:
        expr   := concat ('|' concat)*
        concat := postfix+ | ε
        postfix := atom ('*' | '+' | '?')?
        atom   := '(' expr ')' | literal | 'ε' | '∅' | '\\' escaped_char

    Consecutive unparenthesized postfix quantifiers (e.g. `a**`, `a+?`) are
    rejected explicitly so ambiguous non-greedy/double-quantifier syntax never
    silently alters semantics; parenthesized nesting like `(a*)*` is supported
    up to `MAX_REGEX_DEPTH` without any backtracking DoS.
    """

    def __init__(self, pattern: str, *, max_depth: int = MAX_REGEX_DEPTH, max_nodes: int = MAX_AST_NODES) -> None:
        if not isinstance(pattern, str):
            raise AutomataOracleError(f"Regex pattern must be a string, got {type(pattern).__name__}")
        if len(pattern) > MAX_REGEX_LEN:
            raise AutomataOracleError(f"Regex length {len(pattern)} exceeds maximum ({MAX_REGEX_LEN})")
        self.pattern = pattern
        self.n = len(pattern)
        self.pos = 0
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.node_count = 0
        self.literals: set[str] = set()

    def _mk(self, kind: str, value: str = "", children: tuple[RegexNode, ...] = ()) -> RegexNode:
        self.node_count += 1
        if self.node_count > self.max_nodes:
            raise AutomataOracleError(f"Regex AST node count exceeds maximum ({self.max_nodes})")
        return RegexNode(kind=kind, value=value, children=children)

    def parse(self) -> tuple[RegexNode, tuple[str, ...]]:
        if self.n == 0:
            return self._mk("EPS"), ()
        node = self._parse_expr(depth=0)
        if self.pos != self.n:
            ch = self.pattern[self.pos]
            raise AutomataOracleError(f"Unexpected character '{ch}' at position {self.pos} (unbalanced parentheses?)")
        return node, tuple(sorted(self.literals))

    def _parse_expr(self, depth: int) -> RegexNode:
        if depth > self.max_depth:
            raise AutomataOracleError(f"Regex nesting depth exceeds maximum ({self.max_depth})")
        branches = [self._parse_concat(depth)]
        while self.pos < self.n and self.pattern[self.pos] == "|":
            self.pos += 1
            branches.append(self._parse_concat(depth))
        if len(branches) == 1:
            return branches[0]
        acc = branches[0]
        for b in branches[1:]:
            acc = self._mk("UNION", children=(acc, b))
        return acc

    def _parse_concat(self, depth: int) -> RegexNode:
        items: list[RegexNode] = []
        while self.pos < self.n:
            ch = self.pattern[self.pos]
            if ch in ("|", ")"):
                break
            if ch in _QUANTIFIERS:
                raise AutomataOracleError(f"Orphan quantifier '{ch}' with no preceding atom at position {self.pos}")
            items.append(self._parse_postfix(depth))
        if not items:
            return self._mk("EPS")
        acc = items[0]
        for item in items[1:]:
            acc = self._mk("CONCAT", children=(acc, item))
        return acc

    def _parse_postfix(self, depth: int) -> RegexNode:
        node = self._parse_atom(depth)
        if self.pos < self.n and self.pattern[self.pos] in _QUANTIFIERS:
            q = self.pattern[self.pos]
            self.pos += 1
            if self.pos < self.n and self.pattern[self.pos] in _QUANTIFIERS:
                q2 = self.pattern[self.pos]
                raise AutomataOracleError(
                    f"Consecutive unparenthesized quantifier '{q}{q2}' at position {self.pos}; "
                    "use explicit parentheses (e.g. `(a*)*`)"
                )
            if q == "*":
                node = self._mk("STAR", children=(node,))
            elif q == "+":
                node = self._mk("PLUS", children=(node,))
            else:
                node = self._mk("OPT", children=(node,))
        return node

    def _parse_atom(self, depth: int) -> RegexNode:
        if self.pos >= self.n:
            raise AutomataOracleError("Unexpected end of regex while expecting atom")
        ch = self.pattern[self.pos]
        if ch == "(":
            if depth + 1 > self.max_depth:
                raise AutomataOracleError(f"Regex parenthesized nesting depth exceeds maximum ({self.max_depth})")
            self.pos += 1
            inner = self._parse_expr(depth + 1)
            if self.pos >= self.n or self.pattern[self.pos] != ")":
                raise AutomataOracleError(f"Unclosed '(' starting before position {self.pos}")
            self.pos += 1
            return inner
        if ch == "\\":
            self.pos += 1
            if self.pos >= self.n:
                raise AutomataOracleError("Dangling trailing backslash '\\' at end of regex")
            esc = self.pattern[self.pos]
            self.pos += 1
            if esc == "e":
                return self._mk("EPS")
            self.literals.add(esc)
            return self._mk("CHAR", value=esc)
        if ch in (")", "|") or ch in _QUANTIFIERS:
            raise AutomataOracleError(f"Unexpected metacharacter '{ch}' at position {self.pos}")
        self.pos += 1
        if ch == _EPS_CHAR:
            return self._mk("EPS")
        if ch == _EMPTY_CHAR:
            return self._mk("EMPTY")
        self.literals.add(ch)
        return self._mk("CHAR", value=ch)


def parse_regex(pattern: str) -> tuple[RegexNode, tuple[str, ...]]:
    """Parse a formal regex string into (AST, sorted_literals)."""
    return _SafeRegexParser(pattern).parse()


def compute_syntactic_star_height(node: RegexNode) -> int:
    """Compute exact syntactic star-height of a regex AST (iterative post-order)."""
    memo: dict[int, int] = {}
    stack: list[tuple[RegexNode, bool]] = [(node, False)]
    while stack:
        cur, visited = stack.pop()
        nid = id(cur)
        if visited:
            if cur.kind in ("EMPTY", "EPS", "CHAR"):
                memo[nid] = 0
            elif cur.kind in ("UNION", "CONCAT"):
                memo[nid] = max(memo[id(c)] for c in cur.children)
            elif cur.kind in ("STAR", "PLUS"):
                memo[nid] = 1 + memo[id(cur.children[0])]
            elif cur.kind == "OPT":
                memo[nid] = memo[id(cur.children[0])]
            else:
                memo[nid] = 0
        else:
            stack.append((cur, True))
            for ch in cur.children:
                stack.append((ch, False))
    return memo[id(node)]


# ---------------------------------------------------------------------------
# 2. Thompson ε-NFA, Subset Construction DFA, Hopcroft O(n log n) Minimization
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EpsilonNFA:
    num_states: int
    alphabet: tuple[str, ...]
    start: int
    accept_states: frozenset[int]
    transitions: dict[int, dict[str, tuple[int, ...]]]
    eps_transitions: dict[int, tuple[int, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_states": self.num_states,
            "alphabet": list(self.alphabet),
            "start": self.start,
            "accept_states": sorted(self.accept_states),
            "transitions": {
                str(s): {sym: list(dsts) for sym, dsts in sorted(edge_map.items())}
                for s, edge_map in sorted(self.transitions.items())
                if edge_map
            },
            "eps_transitions": {
                str(s): list(dsts)
                for s, dsts in sorted(self.eps_transitions.items())
                if dsts
            },
        }


@dataclass(frozen=True)
class CompleteDFA:
    num_states: int
    alphabet: tuple[str, ...]
    start: int
    accept_states: frozenset[int]
    # transitions[state_idx][sym_idx] = next_state_idx
    transitions: tuple[tuple[int, ...], ...]
    state_labels: tuple[str, ...] = ()

    def sym_index(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.alphabet)}

    def to_dict(self) -> dict[str, Any]:
        trans_dict: dict[str, dict[str, int]] = {}
        for q in range(self.num_states):
            row = self.transitions[q]
            trans_dict[str(q)] = {self.alphabet[i]: row[i] for i in range(len(self.alphabet))}
        out: dict[str, Any] = {
            "num_states": self.num_states,
            "states": list(range(self.num_states)),
            "alphabet": list(self.alphabet),
            "start": self.start,
            "accept_states": sorted(self.accept_states),
            "transitions": trans_dict,
        }
        if self.state_labels:
            out["state_labels"] = list(self.state_labels)
        return out


def _normalize_alphabet(
    raw_alphabet: Any,
    required_symbols: Sequence[str] = (),
    *,
    single_char_only: bool = False,
) -> tuple[str, ...]:
    syms: list[str] = []
    seen: set[str] = set()
    if raw_alphabet is not None:
        if not isinstance(raw_alphabet, (list, tuple)):
            raise AutomataOracleError(f"Parameter 'alphabet' must be a list of strings, got {type(raw_alphabet).__name__}")
        for item in raw_alphabet:
            if not isinstance(item, str) or len(item) == 0:
                raise AutomataOracleError("Every alphabet symbol must be a non-empty string")
            if single_char_only and len(item) != 1:
                raise AutomataOracleError(f"Regex alphabet symbol must be a single character, got {item!r}")
            if item not in seen:
                seen.add(item)
                syms.append(item)
    for req in required_symbols:
        if raw_alphabet is not None and req not in seen:
            raise AutomataOracleError(f"Symbol {req!r} used in regex/transitions is not in declared alphabet {sorted(seen)}")
        if req not in seen:
            seen.add(req)
            syms.append(req)
    if len(syms) > MAX_ALPHABET_SIZE:
        raise AutomataOracleError(f"Alphabet size {len(syms)} exceeds maximum ({MAX_ALPHABET_SIZE})")
    return tuple(sorted(syms))


def build_thompson_nfa(ast: RegexNode, alphabet: tuple[str, ...]) -> EpsilonNFA:
    """Exact iterative Thompson construction from Regex AST -> ε-NFA."""
    next_state = 0
    sym_edges: dict[int, dict[str, list[int]]] = {}
    eps_edges: dict[int, list[int]] = {}

    def new_state() -> int:
        nonlocal next_state
        if next_state >= MAX_NFA_STATES:
            raise AutomataOracleError(f"Thompson NFA state count exceeds cap ({MAX_NFA_STATES})")
        s = next_state
        next_state += 1
        return s

    def add_eps(u: int, v: int) -> None:
        eps_edges.setdefault(u, []).append(v)

    def add_sym(u: int, c: str, v: int) -> None:
        sym_edges.setdefault(u, {}).setdefault(c, []).append(v)

    # Iterative post-order construction yielding (frag_start, frag_accept) per AST node
    frags: dict[int, tuple[int, int]] = {}
    stack: list[tuple[RegexNode, bool]] = [(ast, False)]
    while stack:
        node, visited = stack.pop()
        if not visited:
            stack.append((node, True))
            for child in reversed(node.children):
                stack.append((child, False))
            continue

        nid = id(node)
        if node.kind == "EMPTY":
            s, f = new_state(), new_state()
            frags[nid] = (s, f)
        elif node.kind == "EPS":
            s, f = new_state(), new_state()
            add_eps(s, f)
            frags[nid] = (s, f)
        elif node.kind == "CHAR":
            s, f = new_state(), new_state()
            add_sym(s, node.value, f)
            frags[nid] = (s, f)
        elif node.kind == "CONCAT":
            s1, f1 = frags[id(node.children[0])]
            s2, f2 = frags[id(node.children[1])]
            add_eps(f1, s2)
            frags[nid] = (s1, f2)
        elif node.kind == "UNION":
            s1, f1 = frags[id(node.children[0])]
            s2, f2 = frags[id(node.children[1])]
            s, f = new_state(), new_state()
            add_eps(s, s1)
            add_eps(s, s2)
            add_eps(f1, f)
            add_eps(f2, f)
            frags[nid] = (s, f)
        elif node.kind == "STAR":
            s1, f1 = frags[id(node.children[0])]
            s, f = new_state(), new_state()
            add_eps(s, s1)
            add_eps(s, f)
            add_eps(f1, s1)
            add_eps(f1, f)
            frags[nid] = (s, f)
        elif node.kind == "PLUS":
            s1, f1 = frags[id(node.children[0])]
            s, f = new_state(), new_state()
            add_eps(s, s1)
            add_eps(f1, s1)
            add_eps(f1, f)
            frags[nid] = (s, f)
        elif node.kind == "OPT":
            s1, f1 = frags[id(node.children[0])]
            s, f = new_state(), new_state()
            add_eps(s, s1)
            add_eps(s, f)
            add_eps(f1, f)
            frags[nid] = (s, f)
        else:
            raise AutomataOracleError(f"Unknown Regex AST node kind: {node.kind}")

    start_s, accept_s = frags[id(ast)]
    frozen_trans: dict[int, dict[str, tuple[int, ...]]] = {
        u: {c: tuple(sorted(set(vs))) for c, vs in cmap.items()}
        for u, cmap in sym_edges.items()
    }
    frozen_eps: dict[int, tuple[int, ...]] = {
        u: tuple(sorted(set(vs))) for u, vs in eps_edges.items()
    }
    return EpsilonNFA(
        num_states=next_state,
        alphabet=alphabet,
        start=start_s,
        accept_states=frozenset({accept_s}),
        transitions=frozen_trans,
        eps_transitions=frozen_eps,
    )


def compute_eps_closures(nfa: EpsilonNFA) -> tuple[frozenset[int], ...]:
    """Precompute exact ε-closure for every state of an EpsilonNFA iteratively."""
    closures: list[frozenset[int]] = []
    for s in range(nfa.num_states):
        visited = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nfa.eps_transitions.get(u, ()):
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        closures.append(frozenset(visited))
    return tuple(closures)


def _word_to_symbols(word: str | Sequence[str], alphabet: tuple[str, ...]) -> tuple[str, ...]:
    """Convert a string (for single-char alphabets) or symbol sequence into a validated symbol tuple."""
    alpha_set = set(alphabet)
    if isinstance(word, str):
        if len(word) > MAX_TEST_WORD_LEN:
            raise AutomataOracleError(f"Word length {len(word)} exceeds cap ({MAX_TEST_WORD_LEN})")
        if len(word) == 0:
            return ()
        if all(len(a) == 1 for a in alphabet):
            syms = tuple(word)
        elif word in alpha_set:
            syms = (word,)
        else:
            raise AutomataOracleError(f"Cannot tokenize string {word!r} over multi-character alphabet; pass a list of symbols")
    elif isinstance(word, (list, tuple)):
        if len(word) > MAX_TEST_WORD_LEN:
            raise AutomataOracleError(f"Word length {len(word)} exceeds cap ({MAX_TEST_WORD_LEN})")
        syms_list: list[str] = []
        for ch in word:
            if not isinstance(ch, str):
                raise AutomataOracleError(f"Word symbol must be str, got {type(ch).__name__}")
            syms_list.append(ch)
        syms = tuple(syms_list)
    else:
        raise AutomataOracleError(f"Word must be str or list[str], got {type(word).__name__}")

    for ch in syms:
        if ch not in alpha_set:
            raise AutomataOracleError(f"Symbol {ch!r} not in alphabet {list(alphabet)}")
    return syms


def _format_word(syms: Sequence[str], alphabet: tuple[str, ...]) -> str | list[str]:
    if all(len(a) == 1 for a in alphabet):
        return "".join(syms)
    return list(syms)


def simulate_nfa(
    nfa: EpsilonNFA,
    word: str | Sequence[str],
    *,
    closures: tuple[frozenset[int], ...] | None = None,
) -> bool:
    """Exact ε-NFA membership simulation (O(|word| * |Q_NFA|), zero backtracking)."""
    syms = _word_to_symbols(word, nfa.alphabet)
    if closures is None:
        closures = compute_eps_closures(nfa)
    current: set[int] = set(closures[nfa.start])
    for ch in syms:
        nxt: set[int] = set()
        for q in current:
            for target in nfa.transitions.get(q, {}).get(ch, ()):
                nxt.update(closures[target])
        current = nxt
        if not current:
            return False
    return bool(current & nfa.accept_states)


def simulate_dfa(dfa: CompleteDFA, word: str | Sequence[str]) -> tuple[bool, int]:
    """Exact DFA membership simulation returning (accepted, final_state)."""
    syms = _word_to_symbols(word, dfa.alphabet)
    sidx = dfa.sym_index()
    state = dfa.start
    for ch in syms:
        state = dfa.transitions[state][sidx[ch]]
    return (state in dfa.accept_states), state


def simulate_dfa_from_state(dfa: CompleteDFA, start_state: int, word: str | Sequence[str]) -> int:
    """Compute δ*(start_state, word) on a CompleteDFA."""
    if start_state < 0 or start_state >= dfa.num_states:
        raise AutomataOracleError(f"Invalid DFA state {start_state}")
    syms = _word_to_symbols(word, dfa.alphabet)
    sidx = dfa.sym_index()
    state = start_state
    for ch in syms:
        state = dfa.transitions[state][sidx[ch]]
    return state


def subset_construction_nfa_to_dfa(
    nfa: EpsilonNFA,
    *,
    max_states: int = MAX_DFA_STATES,
) -> tuple[CompleteDFA, list[list[int]]]:
    """Exact ε-closure subset construction from EpsilonNFA to reachable CompleteDFA."""
    if max_states < 1 or max_states > MAX_ALLOWED_DFA_STATES:
        raise AutomataOracleError(f"max_dfa_states must be in [1, {MAX_ALLOWED_DFA_STATES}], got {max_states}")
    closures = compute_eps_closures(nfa)
    start_subset = closures[nfa.start]

    subset_to_id: dict[frozenset[int], int] = {start_subset: 0}
    subsets: list[frozenset[int]] = [start_subset]
    trans_rows: list[tuple[int, ...]] = []
    accept_ids: set[int] = set()
    if start_subset & nfa.accept_states:
        accept_ids.add(0)

    queue: deque[int] = deque([0])
    while queue:
        sid = queue.popleft()
        cur_sub = subsets[sid]
        row: list[int] = []
        for sym in nfa.alphabet:
            nxt: set[int] = set()
            for q in cur_sub:
                for dst in nfa.transitions.get(q, {}).get(sym, ()):
                    nxt.update(closures[dst])
            nxt_frozen = frozenset(nxt)
            if nxt_frozen not in subset_to_id:
                if len(subsets) >= max_states:
                    raise AutomataOracleError(
                        f"Subset-construction DFA state explosion exceeded cap ({max_states} states)"
                    )
                nid = len(subsets)
                subset_to_id[nxt_frozen] = nid
                subsets.append(nxt_frozen)
                if nxt_frozen & nfa.accept_states:
                    accept_ids.add(nid)
                queue.append(nid)
            row.append(subset_to_id[nxt_frozen])
        trans_rows.append(tuple(row))

    dfa = CompleteDFA(
        num_states=len(subsets),
        alphabet=nfa.alphabet,
        start=0,
        accept_states=frozenset(accept_ids),
        transitions=tuple(trans_rows),
        state_labels=tuple(f"S{i}" for i in range(len(subsets))),
    )
    return dfa, [sorted(s) for s in subsets]


def restrict_dfa_to_reachable(dfa: CompleteDFA) -> tuple[CompleteDFA, dict[int, int]]:
    """Trim unreachable states via canonical lexicographic BFS from start."""
    old_to_new: dict[int, int] = {dfa.start: 0}
    order: list[int] = [dfa.start]
    q: deque[int] = deque([dfa.start])
    while q:
        u = q.popleft()
        for v in dfa.transitions[u]:
            if v not in old_to_new:
                old_to_new[v] = len(order)
                order.append(v)
                q.append(v)

    new_trans = tuple(
        tuple(old_to_new[v] for v in dfa.transitions[old_u])
        for old_u in order
    )
    new_accept = frozenset(old_to_new[u] for u in order if u in dfa.accept_states)
    new_labels = tuple(
        dfa.state_labels[old_u] if dfa.state_labels and old_u < len(dfa.state_labels) else f"q{i}"
        for i, old_u in enumerate(order)
    )
    return (
        CompleteDFA(
            num_states=len(order),
            alphabet=dfa.alphabet,
            start=0,
            accept_states=new_accept,
            transitions=new_trans,
            state_labels=new_labels,
        ),
        old_to_new,
    )


def hopcroft_minimize_dfa(dfa: CompleteDFA) -> tuple[CompleteDFA, dict[int, int], list[list[int]]]:
    """Exact Hopcroft O(|Σ| n log n) partition-refinement minimization with canonical BFS numbering.

    Returns:
      (minimal_dfa, orig_reachable_to_min_map, equivalence_classes_of_reachable_states)
    """
    trimmed, orig_to_trim = restrict_dfa_to_reachable(dfa)
    n = trimmed.num_states
    num_syms = len(trimmed.alphabet)
    accept = trimmed.accept_states

    # Special case: all states accepting or none accepting -> 1-state minimal DFA
    if len(accept) == 0 or len(accept) == n:
        min_dfa = CompleteDFA(
            num_states=1,
            alphabet=trimmed.alphabet,
            start=0,
            accept_states=frozenset({0}) if len(accept) == n else frozenset(),
            transitions=(tuple(0 for _ in range(num_syms)),),
            state_labels=("q0",),
        )
        orig_map = {orig_q: 0 for orig_q in orig_to_trim}
        return min_dfa, orig_map, [sorted(orig_to_trim.keys())]

    # Build inverse transition adjacency lists: inv[c_idx][dst] -> list of src
    inv: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(num_syms)]
    for u in range(n):
        row = trimmed.transitions[u]
        for c_idx in range(num_syms):
            inv[c_idx][row[c_idx]].append(u)

    # Initial partition: {F, Q \ F}
    b_accept = set(accept)
    b_reject = set(range(n)) - b_accept
    blocks: list[set[int]] = [b_accept, b_reject]
    state_block: list[int] = [0 if q in b_accept else 1 for q in range(n)]

    # Initialize worklist with the smaller block
    init_bid = 0 if len(b_accept) <= len(b_reject) else 1
    worklist: deque[int] = deque([init_bid])
    in_worklist: set[int] = {init_bid}

    while worklist:
        splitter_id = worklist.popleft()
        in_worklist.discard(splitter_id)
        # Snapshot splitter so splitting splitter_id itself mid-loop preserves correctness
        splitter_snapshot = tuple(blocks[splitter_id])
        for c_idx in range(num_syms):
            inv_c = inv[c_idx]
            hits: dict[int, list[int]] = {}
            for dst in splitter_snapshot:
                for src in inv_c[dst]:
                    bid = state_block[src]
                    if bid in hits:
                        hits[bid].append(src)
                    else:
                        hits[bid] = [src]
            for bid, inter_list in hits.items():
                block = blocks[bid]
                if len(inter_list) == len(block):
                    continue
                inter = set(inter_list)
                diff = block - inter
                # Keep larger piece at bid, allocate smaller piece at new_id -> O(n log n) state moves
                if len(inter) < len(diff) or (len(inter) == len(diff) and min(inter) < min(diff)):
                    smaller, larger = inter, diff
                else:
                    smaller, larger = diff, inter
                blocks[bid] = larger
                new_id = len(blocks)
                blocks.append(smaller)
                for s in smaller:
                    state_block[s] = new_id
                # If bid was already in worklist, both pieces are now in worklist;
                # otherwise only the smaller piece (new_id) enters worklist.
                worklist.append(new_id)
                in_worklist.add(new_id)

    # Verify congruence invariant (every pair of states in the same block transitions identically)
    for bid, block in enumerate(blocks):
        rep = next(iter(block))
        rep_row = tuple(state_block[trimmed.transitions[rep][c]] for c in range(num_syms))
        for s in block:
            s_row = tuple(state_block[trimmed.transitions[s][c]] for c in range(num_syms))
            if s_row != rep_row:
                raise AutomataOracleError("Internal Hopcroft partition congruence invariant failed")

    # Canonical lexicographic BFS numbering starting from the start block
    start_bid = state_block[trimmed.start]
    bid_to_canon: dict[int, int] = {start_bid: 0}
    canon_order: list[int] = [start_bid]
    q_bfs: deque[int] = deque([start_bid])
    while q_bfs:
        cur_bid = q_bfs.popleft()
        rep = next(iter(blocks[cur_bid]))
        for c_idx in range(num_syms):
            nxt_bid = state_block[trimmed.transitions[rep][c_idx]]
            if nxt_bid not in bid_to_canon:
                bid_to_canon[nxt_bid] = len(canon_order)
                canon_order.append(nxt_bid)
                q_bfs.append(nxt_bid)

    k = len(canon_order)
    min_trans_list: list[tuple[int, ...]] = []
    min_accept: set[int] = set()
    for canon_id, bid in enumerate(canon_order):
        rep = next(iter(blocks[bid]))
        if rep in accept:
            min_accept.add(canon_id)
        min_trans_list.append(
            tuple(bid_to_canon[state_block[trimmed.transitions[rep][c_idx]]] for c_idx in range(num_syms))
        )

    min_dfa = CompleteDFA(
        num_states=k,
        alphabet=trimmed.alphabet,
        start=0,
        accept_states=frozenset(min_accept),
        transitions=tuple(min_trans_list),
        state_labels=tuple(f"q{i}" for i in range(k)),
    )

    trim_to_orig: dict[int, int] = {t: o for o, t in orig_to_trim.items()}
    orig_to_min: dict[int, int] = {
        orig_q: bid_to_canon[state_block[trim_q]]
        for orig_q, trim_q in orig_to_trim.items()
    }
    classes: list[list[int]] = [
        sorted(trim_to_orig[t] for t in blocks[bid]) for bid in canon_order
    ]
    return min_dfa, orig_to_min, classes


def parse_explicit_dfa(spec: Any, *, override_alphabet: tuple[str, ...] | None = None) -> CompleteDFA:
    """Parse and strictly validate an explicit DFA dict into a CompleteDFA."""
    if not isinstance(spec, Mapping):
        raise AutomataOracleError(f"DFA specification must be a dict, got {type(spec).__name__}")

    raw_states = spec.get("states")
    if not isinstance(raw_states, (list, tuple)) or len(raw_states) == 0:
        raise AutomataOracleError("DFA 'states' must be a non-empty list")
    if len(raw_states) > MAX_DFA_STATES:
        raise AutomataOracleError(f"DFA state count {len(raw_states)} exceeds cap ({MAX_DFA_STATES})")

    # Preserve exact label mapping while rejecting bool/float/unhashable/ambiguous duplicate labels
    str_to_idx: dict[str, int] = {}
    labels: list[str] = []
    for st in raw_states:
        if isinstance(st, bool) or not isinstance(st, (int, str)):
            raise AutomataOracleError(f"DFA state id must be int or str, got {type(st).__name__}")
        key = str(st)
        if not key:
            raise AutomataOracleError("DFA state id cannot be empty string")
        if key in str_to_idx:
            raise AutomataOracleError(f"Duplicate or ambiguous DFA state id: {st!r}")
        str_to_idx[key] = len(labels)
        labels.append(key)

    def resolve_state(val: Any, field: str) -> int:
        if isinstance(val, bool) or not isinstance(val, (int, str)):
            raise AutomataOracleError(f"DFA '{field}' state id must be int or str, got {type(val).__name__}")
        key = str(val)
        if key not in str_to_idx:
            raise AutomataOracleError(f"DFA '{field}' references unknown state {val!r}")
        return str_to_idx[key]

    if "start" not in spec:
        raise AutomataOracleError("DFA missing required field 'start'")
    start_idx = resolve_state(spec["start"], "start")

    raw_accept = spec.get("accept_states", [])
    if not isinstance(raw_accept, (list, tuple)):
        raise AutomataOracleError("DFA 'accept_states' must be a list")
    accept_set: set[int] = {resolve_state(a, "accept_states") for a in raw_accept}

    raw_alpha = spec.get("alphabet")
    if raw_alpha is None:
        raise AutomataOracleError("DFA missing required field 'alphabet'")
    alphabet = _normalize_alphabet(raw_alpha)
    if override_alphabet is not None:
        # Unify with override alphabet (must be superset)
        merged = tuple(sorted(set(alphabet) | set(override_alphabet)))
        if len(merged) > MAX_ALPHABET_SIZE:
            raise AutomataOracleError(f"Unified alphabet size {len(merged)} exceeds cap ({MAX_ALPHABET_SIZE})")
        alphabet = merged

    sidx = {sym: i for i, sym in enumerate(alphabet)}
    raw_trans = spec.get("transitions")
    if raw_trans is None:
        raise AutomataOracleError("DFA missing required field 'transitions'")

    n = len(labels)
    num_syms = len(alphabet)
    table: list[list[int | None]] = [[None for _ in range(num_syms)] for _ in range(n)]

    if isinstance(raw_trans, Mapping):
        for src_raw, edge_map in raw_trans.items():
            src_idx = resolve_state(src_raw, "transitions")
            if not isinstance(edge_map, Mapping):
                raise AutomataOracleError(f"Transitions for state {src_raw!r} must be a dict")
            for sym, dst_raw in edge_map.items():
                if not isinstance(sym, str) or sym not in sidx:
                    raise AutomataOracleError(f"Transition symbol {sym!r} not in DFA alphabet {list(alphabet)}")
                dst_idx = resolve_state(dst_raw, "transitions")
                c_i = sidx[sym]
                if table[src_idx][c_i] is not None and table[src_idx][c_i] != dst_idx:
                    raise AutomataOracleError(f"Nondeterministic DFA transition at ({src_raw!r}, {sym!r})")
                table[src_idx][c_i] = dst_idx
    elif isinstance(raw_trans, (list, tuple)):
        for triple in raw_trans:
            if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                raise AutomataOracleError("DFA transition list items must be [src, sym, dst] triples")
            src_raw, sym, dst_raw = triple
            src_idx = resolve_state(src_raw, "transitions")
            if not isinstance(sym, str) or sym not in sidx:
                raise AutomataOracleError(f"Transition symbol {sym!r} not in DFA alphabet {list(alphabet)}")
            dst_idx = resolve_state(dst_raw, "transitions")
            c_i = sidx[sym]
            if table[src_idx][c_i] is not None and table[src_idx][c_i] != dst_idx:
                raise AutomataOracleError(f"Nondeterministic DFA transition at ({src_raw!r}, {sym!r})")
            table[src_idx][c_i] = dst_idx
    else:
        raise AutomataOracleError("DFA 'transitions' must be a dict or list of [src, sym, dst] triples")

    # Complete partial DFA via explicit dead/sink state if any transition is omitted
    has_missing = any(cell is None for row in table for cell in row)
    if has_missing:
        if n + 1 > MAX_DFA_STATES:
            raise AutomataOracleError(f"Completing partial DFA exceeds state cap ({MAX_DFA_STATES})")
        sink_idx = n
        labels.append("__sink__")
        for row in table:
            for c_i in range(num_syms):
                if row[c_i] is None:
                    row[c_i] = sink_idx
        table.append([sink_idx for _ in range(num_syms)])

    final_trans = tuple(tuple(int(c) for c in row) for row in table)  # type: ignore[arg-type]
    return CompleteDFA(
        num_states=len(labels),
        alphabet=alphabet,
        start=start_idx,
        accept_states=frozenset(accept_set),
        transitions=final_trans,
        state_labels=tuple(labels),
    )


def complete_dfa_over_alphabet(dfa: CompleteDFA, target_alphabet: tuple[str, ...]) -> CompleteDFA:
    """Lift a CompleteDFA to a superset alphabet by sending unseen symbols to a dead state."""
    if dfa.alphabet == target_alphabet:
        return dfa
    if not set(dfa.alphabet).issubset(set(target_alphabet)):
        raise AutomataOracleError("Target alphabet must be a superset of DFA alphabet")
    if len(target_alphabet) > MAX_ALPHABET_SIZE:
        raise AutomataOracleError(f"Alphabet size {len(target_alphabet)} exceeds cap ({MAX_ALPHABET_SIZE})")
    old_sidx = dfa.sym_index()
    extra_syms = set(target_alphabet) - set(dfa.alphabet)
    if not extra_syms:
        # Only re-order columns
        new_trans = tuple(
            tuple(dfa.transitions[q][old_sidx[sym]] for sym in target_alphabet)
            for q in range(dfa.num_states)
        )
        return CompleteDFA(
            num_states=dfa.num_states,
            alphabet=target_alphabet,
            start=dfa.start,
            accept_states=dfa.accept_states,
            transitions=new_trans,
            state_labels=dfa.state_labels,
        )
    if dfa.num_states + 1 > MAX_ALLOWED_DFA_STATES:
        raise AutomataOracleError(f"Lifting DFA to superset alphabet exceeds state cap ({MAX_ALLOWED_DFA_STATES})")
    sink = dfa.num_states
    rows: list[tuple[int, ...]] = []
    for q in range(dfa.num_states):
        rows.append(tuple(dfa.transitions[q][old_sidx[sym]] if sym in old_sidx else sink for sym in target_alphabet))
    rows.append(tuple(sink for _ in target_alphabet))
    labels = tuple(dfa.state_labels) + ("__sink__",) if dfa.state_labels else tuple(f"q{i}" for i in range(sink + 1))
    return CompleteDFA(
        num_states=sink + 1,
        alphabet=target_alphabet,
        start=dfa.start,
        accept_states=dfa.accept_states,
        transitions=tuple(rows),
        state_labels=labels,
    )


def _compile_automaton_input(
    params: Mapping[str, Any],
    *,
    regex_key: str = "regex",
    dfa_key: str = "dfa",
    alphabet_override: tuple[str, ...] | None = None,
    max_dfa_states: int = MAX_DFA_STATES,
) -> tuple[CompleteDFA, EpsilonNFA | None, RegexNode | None, CompleteDFA | None]:
    """Compile either a regex or explicit DFA into (complete_dfa, optional_nfa, optional_ast, optional_subset_dfa)."""
    has_regex = regex_key in params and params[regex_key] is not None
    has_dfa = dfa_key in params and params[dfa_key] is not None
    if has_regex and has_dfa:
        raise AutomataOracleError(f"Provide either '{regex_key}' or '{dfa_key}', not both")
    if not has_regex and not has_dfa:
        raise AutomataOracleError(f"Missing required input: provide '{regex_key}' or '{dfa_key}'")

    if has_regex:
        pattern = params[regex_key]
        ast, literals = parse_regex(pattern)
        raw_alpha = params.get("alphabet")
        if alphabet_override is not None and raw_alpha is None:
            alphabet = _normalize_alphabet(list(alphabet_override), literals, single_char_only=True)
        else:
            alphabet = _normalize_alphabet(raw_alpha, literals, single_char_only=True)
            if alphabet_override is not None:
                alphabet = tuple(sorted(set(alphabet) | set(alphabet_override)))
        nfa = build_thompson_nfa(ast, alphabet)
        sub_dfa, _ = subset_construction_nfa_to_dfa(nfa, max_states=max_dfa_states)
        return sub_dfa, nfa, ast, sub_dfa

    dfa = parse_explicit_dfa(params[dfa_key], override_alphabet=alphabet_override)
    return dfa, None, None, None


# ---------------------------------------------------------------------------
# 3. Canonical Access Strings & Myhill-Nerode Distinguishing-Suffix Table
# ---------------------------------------------------------------------------

def compute_access_strings(dfa: CompleteDFA) -> dict[int, tuple[str, ...]]:
    """Compute the exact shortest lexicographically smallest access string x_q for every reachable state q."""
    access: dict[int, tuple[str, ...]] = {dfa.start: ()}
    q: deque[int] = deque([dfa.start])
    while q:
        u = q.popleft()
        prefix = access[u]
        for c_idx, v in enumerate(dfa.transitions[u]):
            if v not in access:
                access[v] = prefix + (dfa.alphabet[c_idx],)
                q.append(v)
    return access


def compute_myhill_nerode_witnesses(
    min_dfa: CompleteDFA,
    *,
    original_nfa: EpsilonNFA | None = None,
    original_dfa: CompleteDFA | None = None,
) -> dict[str, Any]:
    """Compute and independently verify exact shortest Myhill-Nerode distinguishing suffixes for all state pairs."""
    k = min_dfa.num_states
    if k > MAX_MYHILL_NERODE_STATES:
        raise AutomataOracleError(
            f"Minimal DFA has {k} states, exceeding Myhill-Nerode pairwise table cap ({MAX_MYHILL_NERODE_STATES})"
        )

    access = compute_access_strings(min_dfa)
    if len(access) != k:
        raise AutomataOracleError("Minimal DFA contains unreachable states")

    num_syms = len(min_dfa.alphabet)
    inv: list[list[list[int]]] = [[[] for _ in range(k)] for _ in range(num_syms)]
    for u in range(k):
        row = min_dfa.transitions[u]
        for c_idx in range(num_syms):
            inv[c_idx][row[c_idx]].append(u)

    # Level-by-level radix-sorted reverse BFS on unordered state pairs (p < q):
    # guarantees BOTH exact minimum length AND lexicographically smallest suffix!
    dist_suffix: dict[tuple[int, int], tuple[str, ...]] = {}
    current_level: list[tuple[int, int]] = []
    for p in range(k):
        p_acc = p in min_dfa.accept_states
        for q in range(p + 1, k):
            if p_acc != (q in min_dfa.accept_states):
                dist_suffix[(p, q)] = ()
                current_level.append((p, q))

    while current_level:
        next_level: list[tuple[int, int]] = []
        for c_idx in range(num_syms):
            sym = min_dfa.alphabet[c_idx]
            inv_c = inv[c_idx]
            for u, v in current_level:
                suf = (sym,) + dist_suffix[(u, v)]
                preds_u = inv_c[u]
                preds_v = inv_c[v]
                if not preds_u or not preds_v:
                    continue
                for pu in preds_u:
                    for pv in preds_v:
                        if pu == pv:
                            continue
                        pair = (pu, pv) if pu < pv else (pv, pu)
                        if pair not in dist_suffix:
                            dist_suffix[pair] = suf
                            next_level.append(pair)
        current_level = next_level

    expected_pairs = k * (k - 1) // 2
    if len(dist_suffix) != expected_pairs:
        raise AutomataOracleError(
            f"DFA is NOT minimal: only {len(dist_suffix)}/{expected_pairs} pairs are distinguishable"
        )

    # Independent verification of every access string and every distinguishing suffix
    closures = compute_eps_closures(original_nfa) if original_nfa is not None else None
    nfa_verified_checks = 0
    orig_dfa_verified_checks = 0
    min_dfa_verified_checks = 0

    access_formatted: dict[str, str | list[str]] = {}
    for q in range(k):
        xq = access[q]
        reached = simulate_dfa_from_state(min_dfa, min_dfa.start, xq)
        if reached != q:
            raise AutomataOracleError(f"Access string verification failed for state {q}")
        acc_min = reached in min_dfa.accept_states
        if original_nfa is not None:
            if simulate_nfa(original_nfa, xq, closures=closures) != acc_min:
                raise AutomataOracleError(f"NFA vs minimal DFA mismatch on access string for state {q}")
            nfa_verified_checks += 1
        if original_dfa is not None:
            acc_orig, _ = simulate_dfa(original_dfa, xq)
            if acc_orig != acc_min:
                raise AutomataOracleError(f"Original DFA vs minimal DFA mismatch on access string for state {q}")
            orig_dfa_verified_checks += 1
        access_formatted[str(q)] = _format_word(xq, min_dfa.alphabet)

    witness_table: list[dict[str, Any]] = []
    max_suffix_len = 0
    for p in range(k):
        xp = access[p]
        for q in range(p + 1, k):
            xq = access[q]
            w = dist_suffix[(p, q)]
            if len(w) > max_suffix_len:
                max_suffix_len = len(w)
            p_end = simulate_dfa_from_state(min_dfa, p, w)
            q_end = simulate_dfa_from_state(min_dfa, q, w)
            p_acc = p_end in min_dfa.accept_states
            q_acc = q_end in min_dfa.accept_states
            if p_acc == q_acc:
                raise AutomataOracleError(f"Distinguishing suffix verification failed for pair ({p}, {q})")

            full_p = xp + w
            full_q = xq + w
            full_p_acc, _ = simulate_dfa(min_dfa, full_p)
            full_q_acc, _ = simulate_dfa(min_dfa, full_q)
            if full_p_acc != p_acc or full_q_acc != q_acc or full_p_acc == full_q_acc:
                raise AutomataOracleError(f"Full representative separation failed for pair ({p}, {q})")
            min_dfa_verified_checks += 1

            nfa_pair_ok: bool | None = None
            if original_nfa is not None:
                nfa_p = simulate_nfa(original_nfa, full_p, closures=closures)
                nfa_q = simulate_nfa(original_nfa, full_q, closures=closures)
                if nfa_p != p_acc or nfa_q != q_acc:
                    raise AutomataOracleError(f"NFA separation mismatch on pair ({p}, {q})")
                nfa_pair_ok = True
                nfa_verified_checks += 2

            if original_dfa is not None:
                od_p, _ = simulate_dfa(original_dfa, full_p)
                od_q, _ = simulate_dfa(original_dfa, full_q)
                if od_p != p_acc or od_q != q_acc:
                    raise AutomataOracleError(f"Original DFA separation mismatch on pair ({p}, {q})")
                orig_dfa_verified_checks += 2

            entry: dict[str, Any] = {
                "pair": [p, q],
                "suffix": _format_word(w, min_dfa.alphabet),
                "suffix_length": len(w),
                "p_representative_plus_suffix": _format_word(full_p, min_dfa.alphabet),
                "q_representative_plus_suffix": _format_word(full_q, min_dfa.alphabet),
                "p_accepts": p_acc,
                "q_accepts": q_acc,
            }
            if nfa_pair_ok is not None:
                entry["nfa_verified"] = True
            witness_table.append(entry)

    return {
        "myhill_nerode_index": k,
        "total_distinct_pairs": expected_pairs,
        "all_pairs_distinguished": True,
        "all_states_reachable": True,
        "maximally_minimal_proven": True,
        "max_distinguishing_suffix_length": max_suffix_len,
        "access_strings": access_formatted,
        "distinguishing_witnesses": witness_table,
        "verification_stats": {
            "min_dfa_pairs_verified": min_dfa_verified_checks,
            "nfa_checks_verified": nfa_verified_checks,
            "original_dfa_checks_verified": orig_dfa_verified_checks,
        },
    }


def _bounded_nfa_dfa_equivalence_check(
    nfa: EpsilonNFA,
    min_dfa: CompleteDFA,
    *,
    subset_dfa: CompleteDFA | None = None,
    max_length: int | None = None,
    max_words: int = MAX_BOUNDED_CHECK_WORDS,
) -> dict[str, Any]:
    """Exhaustively verify NFA vs minimal DFA (and optional subset DFA) over all short strings up to cap."""
    closures = compute_eps_closures(nfa)
    alpha = min_dfa.alphabet
    tested = 0
    accepted_count = 0
    max_len_fully_checked = -1

    # Always test empty string first
    def check_one(syms: tuple[str, ...]) -> None:
        nonlocal tested, accepted_count
        a_nfa = simulate_nfa(nfa, syms, closures=closures)
        a_min, _ = simulate_dfa(min_dfa, syms)
        if a_nfa != a_min:
            raise AutomataOracleError(f"NFA vs minimal DFA mismatch on word {syms!r}: nfa={a_nfa}, min_dfa={a_min}")
        if subset_dfa is not None:
            a_sub, _ = simulate_dfa(subset_dfa, syms)
            if a_sub != a_min:
                raise AutomataOracleError(f"Subset DFA vs minimal DFA mismatch on word {syms!r}")
        tested += 1
        if a_min:
            accepted_count += 1

    check_one(())
    max_len_fully_checked = 0

    if len(alpha) > 0:
        cap_len = 8 if max_length is None else min(max_length, 16)
        current_layer: list[tuple[str, ...]] = [()]
        for length in range(1, cap_len + 1):
            next_count = len(current_layer) * len(alpha)
            if tested + next_count > max_words:
                break
            next_layer: list[tuple[str, ...]] = []
            for pref in current_layer:
                for ch in alpha:
                    w = pref + (ch,)
                    check_one(w)
                    next_layer.append(w)
            current_layer = next_layer
            max_len_fully_checked = length

    return {
        "all_matched": True,
        "words_tested": tested,
        "words_accepted": accepted_count,
        "max_length_exhaustively_checked": max_len_fully_checked,
    }


# ---------------------------------------------------------------------------
# 4. Product Automaton: Equivalence, Inclusion, Boolean Ops & Counterexamples
# ---------------------------------------------------------------------------

def build_product_dfa(
    dfa_a: CompleteDFA,
    dfa_b: CompleteDFA,
    mode: str,
    *,
    max_states: int = MAX_PRODUCT_STATES,
) -> tuple[CompleteDFA, tuple[tuple[int, int], ...]]:
    """Build exact reachable synchronous product DFA A × B for boolean operation `mode`."""
    if dfa_a.alphabet != dfa_b.alphabet:
        raise AutomataOracleError("Product DFA requires identical unified alphabets")

    def is_accept(qa: int, qb: int) -> bool:
        fa = qa in dfa_a.accept_states
        fb = qb in dfa_b.accept_states
        if mode == "intersection":
            return fa and fb
        if mode == "union":
            return fa or fb
        if mode == "difference":
            return fa and (not fb)
        if mode == "reverse_difference":
            return (not fa) and fb
        if mode == "symmetric_difference":
            return fa != fb
        raise AutomataOracleError(f"Unknown product DFA mode: {mode}")

    start_pair = (dfa_a.start, dfa_b.start)
    pair_to_id: dict[tuple[int, int], int] = {start_pair: 0}
    pairs: list[tuple[int, int]] = [start_pair]
    trans_rows: list[tuple[int, ...]] = []
    accept_ids: set[int] = set()
    if is_accept(*start_pair):
        accept_ids.add(0)

    num_syms = len(dfa_a.alphabet)
    q: deque[int] = deque([0])
    while q:
        pid = q.popleft()
        qa, qb = pairs[pid]
        row_a = dfa_a.transitions[qa]
        row_b = dfa_b.transitions[qb]
        row: list[int] = []
        for c_idx in range(num_syms):
            nxt = (row_a[c_idx], row_b[c_idx])
            if nxt not in pair_to_id:
                if len(pairs) >= max_states:
                    raise AutomataOracleError(
                        f"Product automaton reachable states exceeded cap ({max_states})"
                    )
                nid = len(pairs)
                pair_to_id[nxt] = nid
                pairs.append(nxt)
                if is_accept(*nxt):
                    accept_ids.add(nid)
                q.append(nid)
            row.append(pair_to_id[nxt])
        trans_rows.append(tuple(row))

    prod = CompleteDFA(
        num_states=len(pairs),
        alphabet=dfa_a.alphabet,
        start=0,
        accept_states=frozenset(accept_ids),
        transitions=tuple(trans_rows),
        state_labels=tuple(f"({qa},{qb})" for qa, qb in pairs),
    )
    return prod, tuple(pairs)


def complement_dfa(dfa: CompleteDFA) -> CompleteDFA:
    """Exact complement of a CompleteDFA over its alphabet Σ."""
    comp_accept = frozenset(q for q in range(dfa.num_states) if q not in dfa.accept_states)
    return CompleteDFA(
        num_states=dfa.num_states,
        alphabet=dfa.alphabet,
        start=dfa.start,
        accept_states=comp_accept,
        transitions=dfa.transitions,
        state_labels=dfa.state_labels,
    )


def find_shortest_accepted_word(dfa: CompleteDFA) -> tuple[str, ...] | None:
    """Exact BFS shortest (and lexicographically smallest) accepted word, or None if empty."""
    if dfa.start in dfa.accept_states:
        return ()
    visited: set[int] = {dfa.start}
    parent: dict[int, tuple[int, str]] = {}
    q: deque[int] = deque([dfa.start])
    while q:
        u = q.popleft()
        row = dfa.transitions[u]
        for c_idx, v in enumerate(row):
            if v not in visited:
                visited.add(v)
                parent[v] = (u, dfa.alphabet[c_idx])
                if v in dfa.accept_states:
                    # Reconstruct word
                    syms: list[str] = []
                    cur = v
                    while cur != dfa.start:
                        prev, ch = parent[cur]
                        syms.append(ch)
                        cur = prev
                    syms.reverse()
                    return tuple(syms)
                q.append(v)
    return None


def analyze_dfa_equivalence_and_ops(
    dfa_a: CompleteDFA,
    dfa_b: CompleteDFA,
    *,
    nfa_a: EpsilonNFA | None = None,
    nfa_b: EpsilonNFA | None = None,
    operation: str = "all",
) -> dict[str, Any]:
    """Exact equivalence, inclusion, disjointness, boolean closures & verified shortest counterexamples."""
    valid_ops = (
        "equivalence",
        "inclusion",
        "intersection",
        "union",
        "difference",
        "symmetric_difference",
        "complement",
        "all",
    )
    if operation not in valid_ops:
        raise AutomataOracleError(f"Unsupported operation {operation!r}; expected one of {list(valid_ops)}")

    unified_alpha = tuple(sorted(set(dfa_a.alphabet) | set(dfa_b.alphabet)))
    if len(unified_alpha) > MAX_ALPHABET_SIZE:
        raise AutomataOracleError(f"Unified alphabet size {len(unified_alpha)} exceeds cap ({MAX_ALPHABET_SIZE})")

    a_u = complete_dfa_over_alphabet(dfa_a, unified_alpha)
    b_u = complete_dfa_over_alphabet(dfa_b, unified_alpha)
    min_a, _, _ = hopcroft_minimize_dfa(a_u)
    min_b, _, _ = hopcroft_minimize_dfa(b_u)

    # Single reachable product skeleton covers all binary predicates cleanly
    prod_symdiff, pairs = build_product_dfa(min_a, min_b, "symmetric_difference")
    reachable_product_states = prod_symdiff.num_states

    def _witness_for_predicate(pred_accept: frozenset[int]) -> tuple[str, ...] | None:
        p_dfa = CompleteDFA(
            num_states=prod_symdiff.num_states,
            alphabet=unified_alpha,
            start=prod_symdiff.start,
            accept_states=pred_accept,
            transitions=prod_symdiff.transitions,
        )
        return find_shortest_accepted_word(p_dfa)

    acc_symdiff = frozenset(i for i, (qa, qb) in enumerate(pairs) if (qa in min_a.accept_states) != (qb in min_b.accept_states))
    acc_a_minus_b = frozenset(i for i, (qa, qb) in enumerate(pairs) if (qa in min_a.accept_states) and (qb not in min_b.accept_states))
    acc_b_minus_a = frozenset(i for i, (qa, qb) in enumerate(pairs) if (qa not in min_a.accept_states) and (qb in min_b.accept_states))
    acc_inter = frozenset(i for i, (qa, qb) in enumerate(pairs) if (qa in min_a.accept_states) and (qb in min_b.accept_states))
    acc_union = frozenset(i for i, (qa, qb) in enumerate(pairs) if (qa in min_a.accept_states) or (qb in min_b.accept_states))

    w_symdiff = _witness_for_predicate(acc_symdiff)
    w_a_minus_b = _witness_for_predicate(acc_a_minus_b)
    w_b_minus_a = _witness_for_predicate(acc_b_minus_a)
    w_inter = _witness_for_predicate(acc_inter)

    closures_a = compute_eps_closures(nfa_a) if nfa_a is not None else None
    closures_b = compute_eps_closures(nfa_b) if nfa_b is not None else None

    def _verify_witness(w: tuple[str, ...] | None, expect_a: bool | None, expect_b: bool | None, label: str) -> dict[str, Any] | None:
        if w is None:
            return None
        in_a, _ = simulate_dfa(a_u, w)
        in_b, _ = simulate_dfa(b_u, w)
        in_min_a, _ = simulate_dfa(min_a, w)
        in_min_b, _ = simulate_dfa(min_b, w)
        if in_a != in_min_a or in_b != in_min_b:
            raise AutomataOracleError(f"Minimization parity mismatch on {label} witness")
        if expect_a is not None and in_a != expect_a:
            raise AutomataOracleError(f"Witness verification failed for {label} on A")
        if expect_b is not None and in_b != expect_b:
            raise AutomataOracleError(f"Witness verification failed for {label} on B")
        if expect_a is None and expect_b is None and in_a == in_b:
            raise AutomataOracleError(f"Symmetric-difference witness failed to separate A and B")
        if nfa_a is not None and set(w).issubset(set(nfa_a.alphabet)):
            if simulate_nfa(nfa_a, w, closures=closures_a) != in_a:
                raise AutomataOracleError(f"NFA A disagrees with DFA A on {label} witness")
        if nfa_b is not None and set(w).issubset(set(nfa_b.alphabet)):
            if simulate_nfa(nfa_b, w, closures=closures_b) != in_b:
                raise AutomataOracleError(f"NFA B disagrees with DFA B on {label} witness")
        return {
            "word": _format_word(w, unified_alpha),
            "length": len(w),
            "in_A": in_a,
            "in_B": in_b,
            "verified": True,
        }

    symdiff_witness = _verify_witness(w_symdiff, None, None, "symmetric_difference")
    a_minus_b_witness = _verify_witness(w_a_minus_b, True, False, "A_minus_B")
    b_minus_a_witness = _verify_witness(w_b_minus_a, False, True, "B_minus_A")
    inter_witness = _verify_witness(w_inter, True, True, "intersection")

    equivalent = w_symdiff is None
    a_subset_b = w_a_minus_b is None
    b_subset_a = w_b_minus_a is None
    disjoint = w_inter is None

    # Cross-check equivalence against bit-for-bit canonical minimal DFA equality!
    canonical_identical = (
        min_a.num_states == min_b.num_states
        and min_a.start == min_b.start
        and min_a.accept_states == min_b.accept_states
        and min_a.transitions == min_b.transitions
    )
    if equivalent != canonical_identical:
        raise AutomataOracleError("Equivalence vs canonical Hopcroft isomorphism invariant mismatch")

    if equivalent:
        relation = "EQUAL"
    elif a_subset_b:
        relation = "STRICT_SUBSET"
    elif b_subset_a:
        relation = "STRICT_SUPERSET"
    elif disjoint:
        relation = "DISJOINT"
    else:
        relation = "INCOMPARABLE_OVERLAPPING"

    result: dict[str, Any] = {
        "alphabet": list(unified_alpha),
        "operation": operation,
        "reachable_product_states": reachable_product_states,
        "equivalent": equivalent,
        "canonical_minimal_dfas_identical": canonical_identical,
        "a_subset_b": a_subset_b,
        "b_subset_a": b_subset_a,
        "disjoint": disjoint,
        "language_relation": relation,
        "shortest_counterexample": symdiff_witness,
        "witness_a_minus_b": a_minus_b_witness,
        "witness_b_minus_a": b_minus_a_witness,
        "witness_intersection": inter_witness,
        "minimal_dfa_a": min_a.to_dict(),
        "minimal_dfa_b": min_b.to_dict(),
    }

    def _minimized_product(acc_set: frozenset[int]) -> dict[str, Any]:
        p = CompleteDFA(
            num_states=prod_symdiff.num_states,
            alphabet=unified_alpha,
            start=prod_symdiff.start,
            accept_states=acc_set,
            transitions=prod_symdiff.transitions,
        )
        m, _, _ = hopcroft_minimize_dfa(p)
        return m.to_dict()

    if operation in ("intersection", "all"):
        result["intersection_minimal_dfa"] = _minimized_product(acc_inter)
    if operation in ("union", "all"):
        result["union_minimal_dfa"] = _minimized_product(acc_union)
    if operation in ("difference", "all"):
        result["difference_minimal_dfa"] = _minimized_product(acc_a_minus_b)
    if operation in ("symmetric_difference", "all"):
        result["symmetric_difference_minimal_dfa"] = _minimized_product(acc_symdiff)
    if operation in ("complement", "all"):
        comp_a, _, _ = hopcroft_minimize_dfa(complement_dfa(min_a))
        comp_b, _, _ = hopcroft_minimize_dfa(complement_dfa(min_b))
        result["complement_a_minimal_dfa"] = comp_a.to_dict()
        result["complement_b_minimal_dfa"] = comp_b.to_dict()

    return result


# ---------------------------------------------------------------------------
# 5. Iterative Tarjan SCC, Pumping Lemma, Star-Height & Exact Matrix Census
# ---------------------------------------------------------------------------

def iterative_tarjan_scc(nodes: Sequence[int], adj: Mapping[int, Sequence[int]]) -> list[list[int]]:
    """Strictly iterative Tarjan's SCC decomposition in O(|V| + |E|), zero recursion limit risk."""
    node_set = set(nodes)
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for root in sorted(node_set):
        if root in indices:
            continue
        call_stack: list[list[int]] = [[root, 0]]
        indices[root] = index_counter
        lowlink[root] = index_counter
        index_counter += 1
        tarjan_stack.append(root)
        on_stack.add(root)

        while call_stack:
            frame = call_stack[-1]
            v = frame[0]
            nbrs = adj.get(v, ())
            if frame[1] < len(nbrs):
                w = nbrs[frame[1]]
                frame[1] += 1
                if w not in node_set:
                    continue
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append([w, 0])
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    comp.sort()
                    sccs.append(comp)
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

    sccs.sort(key=lambda c: c[0])
    return sccs


def _compute_cycle_rank_scc(nodes: list[int], adj: dict[int, list[int]]) -> tuple[int, bool]:
    """Compute digraph cycle rank of a single SCC. Exact via bitmask DP for |V| <= 12, upper bound otherwise."""
    m = len(nodes)
    if m == 0:
        return 0, True
    if m == 1:
        u = nodes[0]
        return (1 if u in adj.get(u, ()) else 0), True

    idx = {u: i for i, u in enumerate(nodes)}
    local_adj = [[idx[v] for v in adj.get(u, ()) if v in idx] for u in nodes]

    if m <= MAX_EXACT_CYCLE_RANK_SCC:
        memo: dict[int, int] = {}

        def _exact_cr(mask: int) -> int:
            if mask == 0:
                return 0
            if mask in memo:
                return memo[mask]
            active = [i for i in range(m) if (mask >> i) & 1]
            sub_adj = {i: [j for j in local_adj[i] if (mask >> j) & 1] for i in active}
            sccs = iterative_tarjan_scc(active, sub_adj)
            non_trivial: list[list[int]] = []
            for comp in sccs:
                if len(comp) > 1 or (len(comp) == 1 and comp[0] in sub_adj[comp[0]]):
                    non_trivial.append(comp)
            if not non_trivial:
                memo[mask] = 0
                return 0
            if len(non_trivial) == 1 and len(non_trivial[0]) == len(active):
                if len(active) == 1:
                    memo[mask] = 1
                    return 1
                best = len(active)
                for i in active:
                    val = 1 + _exact_cr(mask ^ (1 << i))
                    if val < best:
                        best = val
                        if best == 1:
                            break
                memo[mask] = best
                return best
            best_scc = 0
            for comp in non_trivial:
                cmask = 0
                for i in comp:
                    cmask |= 1 << i
                val = _exact_cr(cmask)
                if val > best_scc:
                    best_scc = val
            memo[mask] = best_scc
            return best_scc

        return _exact_cr((1 << m) - 1), True

    # Greedy max-degree elimination upper bound for large SCCs
    def _upper_cr(active_nodes: list[int]) -> int:
        active_set = set(active_nodes)
        sub_adj = {i: [j for j in local_adj[i] if j in active_set] for i in active_nodes}
        sccs = iterative_tarjan_scc(active_nodes, sub_adj)
        non_trivial = [c for c in sccs if len(c) > 1 or (len(c) == 1 and c[0] in sub_adj[c[0]])]
        if not non_trivial:
            return 0
        best_scc = 0
        for comp in non_trivial:
            if len(comp) == 1:
                best_scc = max(best_scc, 1)
                continue
            comp_set = set(comp)
            # Remove vertex with highest in+out degree inside SCC
            in_deg = {u: 0 for u in comp}
            out_deg = {u: 0 for u in comp}
            for u in comp:
                for v in sub_adj[u]:
                    if v in comp_set:
                        out_deg[u] += 1
                        in_deg[v] += 1
            pivot = max(comp, key=lambda u: (in_deg[u] + out_deg[u], -u))
            rem = [u for u in comp if u != pivot]
            best_scc = max(best_scc, 1 + _upper_cr(rem))
        return best_scc

    return _upper_cr(list(range(m))), False


def _is_pure_group_dfa(min_dfa: CompleteDFA) -> bool:
    """Check if every symbol induces a bijection (permutation) on Q_min (McNaughton pure-group condition)."""
    k = min_dfa.num_states
    if k == 0 or len(min_dfa.alphabet) == 0:
        return False
    for c_idx in range(len(min_dfa.alphabet)):
        targets = {min_dfa.transitions[q][c_idx] for q in range(k)}
        if len(targets) != k:
            return False
    return True


def _int_mat_mul(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    """Exact arbitrary-precision Python integer matrix multiplication."""
    n = len(A)
    res = [[0] * n for _ in range(n)]
    for i in range(n):
        row_a = A[i]
        row_r = res[i]
        for k in range(n):
            aik = row_a[k]
            if aik == 0:
                continue
            row_b = B[k]
            for j in range(n):
                row_r[j] += aik * row_b[j]
    return res


def _int_mat_pow(M: list[list[int]], exp: int) -> list[list[int]]:
    """Exact binary exponentiation of square integer matrix M^exp."""
    n = len(M)
    result = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in M]
    e = exp
    while e > 0:
        if e & 1:
            result = _int_mat_mul(result, base)
        e >>= 1
        if e > 0:
            base = _int_mat_mul(base, base)
    return result


def build_transition_matrix(dfa: CompleteDFA) -> list[list[int]]:
    """Build exact integer adjacency matrix M where M[i][j] = |{c in Σ : δ(i, c) = j}|."""
    k = dfa.num_states
    M = [[0] * k for _ in range(k)]
    for u in range(k):
        for v in dfa.transitions[u]:
            M[u][v] += 1
    return M


def compute_exact_language_census(
    dfa: CompleteDFA,
    lengths: Sequence[int],
) -> dict[str, Any]:
    """Compute exact string count c(n) = e_0^T M^n 1_F with NumPy int64 & bounded brute-force cross-checks."""
    k = dfa.num_states
    M = build_transition_matrix(dfa)
    accept_vec = [1 if q in dfa.accept_states else 0 for q in range(k)]

    M_np = np.array(M, dtype=np.int64)
    f_np = np.array(accept_vec, dtype=np.int64)
    alpha_size = len(dfa.alphabet)

    counts: dict[str, int] = {}
    numpy_cross_checked: list[int] = []
    brute_force_cross_checked: list[int] = []

    for n in sorted(set(lengths)):
        Mn = _int_mat_pow(M, n)
        exact_cnt = sum(Mn[dfa.start][j] * accept_vec[j] for j in range(k))
        counts[str(n)] = exact_cnt

        # Safe exact NumPy int64 cross-check when |Σ|^n fits safely below 2^60
        if alpha_size == 0 or (n == 0) or (alpha_size > 0 and n * math.log2(max(alpha_size, 1)) < 58.0):
            Mn_np = np.linalg.matrix_power(M_np, n)
            np_cnt = int(Mn_np[dfa.start] @ f_np)
            if np_cnt != exact_cnt:
                raise AutomataOracleError(f"NumPy vs exact integer census mismatch at length {n}: {np_cnt} != {exact_cnt}")
            numpy_cross_checked.append(n)

        # Independent brute-force cross-check when |Σ|^n <= 512
        if n == 0 or (alpha_size > 0 and (alpha_size ** n) <= 512):
            bf = 0
            if n == 0:
                bf = 1 if dfa.start in dfa.accept_states else 0
            else:
                # Iterative enumeration of Σ^n
                words: list[tuple[str, ...]] = [()]
                for _ in range(n):
                    words = [w + (c,) for w in words for c in dfa.alphabet]
                for w in words:
                    acc, _ = simulate_dfa(dfa, w)
                    if acc:
                        bf += 1
            if bf != exact_cnt:
                raise AutomataOracleError(f"Brute-force vs matrix-power census mismatch at length {n}: {bf} != {exact_cnt}")
            brute_force_cross_checked.append(n)

    return {
        "transition_matrix": M,
        "counts_by_length": counts,
        "numpy_int64_cross_checked_lengths": numpy_cross_checked,
        "brute_force_cross_checked_lengths": brute_force_cross_checked,
    }


def analyze_pumping_and_structure(
    min_dfa: CompleteDFA,
    *,
    original_nfa: EpsilonNFA | None = None,
    regex_ast: RegexNode | None = None,
    census_lengths: Sequence[int] | None = None,
    pump_exponents: Sequence[int] = (0, 1, 2, 3, 4, 5),
) -> dict[str, Any]:
    """Full Pumping-Lemma, finiteness/cardinality, Brzozowski quotient, star-height & exact matrix census analyzer."""
    k = min_dfa.num_states
    num_syms = len(min_dfa.alphabet)

    # Shortest accepted word / emptiness
    shortest_syms = find_shortest_accepted_word(min_dfa)
    is_empty = shortest_syms is None

    # Compute live (reachable & co-reachable) states
    inv_nodes: dict[int, list[int]] = {q: [] for q in range(k)}
    adj_nodes: dict[int, list[int]] = {q: [] for q in range(k)}
    for u in range(k):
        seen_v: set[int] = set()
        for v in min_dfa.transitions[u]:
            if v not in seen_v:
                seen_v.add(v)
                adj_nodes[u].append(v)
                inv_nodes[v].append(u)

    # Co-reachable from accept_states
    coreach: set[int] = set(min_dfa.accept_states)
    q_co: deque[int] = deque(sorted(coreach))
    while q_co:
        u = q_co.popleft()
        for prev in inv_nodes[u]:
            if prev not in coreach:
                coreach.add(prev)
                q_co.append(prev)

    # Since min_dfa is reachable from start, live = coreach
    live_states = sorted(coreach)
    live_set = set(live_states)
    live_adj = {u: [v for v in adj_nodes[u] if v in live_set] for u in live_states}

    # Decompose live subgraph into SCCs via iterative Tarjan
    live_sccs = iterative_tarjan_scc(live_states, live_adj)
    cyclic_sccs = [
        c for c in live_sccs
        if len(c) > 1 or (len(c) == 1 and c[0] in live_adj[c[0]])
    ]
    is_infinite = len(cyclic_sccs) > 0
    is_finite = not is_infinite

    pumping_witness: dict[str, Any] | None = None
    finite_summary: dict[str, Any] | None = None

    if is_infinite:
        # Find shortest live path from start to ANY state in ANY cyclic SCC.
        # Because u is a shortest path in the live subgraph to the cyclic SCC, u hits
        # the SCC for the first time at q_c; then a shortest non-empty cycle v inside
        # that SCC from q_c back to q_c is simple and internally disjoint from u,
        # GUARANTEEING |v| >= 1 and |u v| <= |Q_live| <= |Q_min| = p!
        cycle_node_to_scc: dict[int, set[int]] = {}
        for comp in cyclic_sccs:
            cs = set(comp)
            for node in comp:
                cycle_node_to_scc[node] = cs

        # BFS in live subgraph from start to first vertex in cycle_node_to_scc
        u_path: dict[int, tuple[str, ...]] = {min_dfa.start: ()}
        q_bfs: deque[int] = deque([min_dfa.start])
        q_c: int | None = None
        if min_dfa.start in cycle_node_to_scc:
            q_c = min_dfa.start
        else:
            while q_bfs and q_c is None:
                cur = q_bfs.popleft()
                for c_idx, nxt in enumerate(min_dfa.transitions[cur]):
                    if nxt not in live_set:
                        continue
                    if nxt not in u_path:
                        u_path[nxt] = u_path[cur] + (min_dfa.alphabet[c_idx],)
                        if nxt in cycle_node_to_scc:
                            q_c = nxt
                            break
                        q_bfs.append(nxt)
        if q_c is None:
            raise AutomataOracleError("Internal error: cyclic live SCC not reachable from start")
        u_syms = u_path[q_c]
        scc_set = cycle_node_to_scc[q_c]

        # Shortest non-empty simple cycle v from q_c back to q_c within scc_set
        v_syms: tuple[str, ...] | None = None
        # Check direct self-loop first
        for c_idx, nxt in enumerate(min_dfa.transitions[q_c]):
            if nxt == q_c:
                v_syms = (min_dfa.alphabet[c_idx],)
                break
        if v_syms is None:
            v_parent: dict[int, tuple[int, str]] = {}
            v_visited: set[int] = set()
            vq: deque[int] = deque()
            for c_idx, nxt in enumerate(min_dfa.transitions[q_c]):
                if nxt in scc_set and nxt not in v_visited:
                    v_visited.add(nxt)
                    v_parent[nxt] = (q_c, min_dfa.alphabet[c_idx])
                    vq.append(nxt)
            while vq and v_syms is None:
                cur = vq.popleft()
                for c_idx, nxt in enumerate(min_dfa.transitions[cur]):
                    if nxt not in scc_set:
                        continue
                    if nxt == q_c:
                        cyc: list[str] = [min_dfa.alphabet[c_idx]]
                        back = cur
                        while back != q_c:
                            prev, ch = v_parent[back]
                            cyc.append(ch)
                            back = prev
                        cyc.reverse()
                        v_syms = tuple(cyc)
                        break
                    if nxt not in v_visited:
                        v_visited.add(nxt)
                        v_parent[nxt] = (cur, min_dfa.alphabet[c_idx])
                        vq.append(nxt)
        if v_syms is None or len(v_syms) == 0:
            raise AutomataOracleError("Internal error: failed to extract non-empty cycle from cyclic SCC")

        # Shortest suffix w from q_c to an accepting state
        w_syms: tuple[str, ...] | None = None
        if q_c in min_dfa.accept_states:
            w_syms = ()
        else:
            w_visited: set[int] = {q_c}
            w_parent: dict[int, tuple[int, str]] = {}
            wq: deque[int] = deque([q_c])
            while wq and w_syms is None:
                cur = wq.popleft()
                for c_idx, nxt in enumerate(min_dfa.transitions[cur]):
                    if nxt not in live_set:
                        continue
                    if nxt not in w_visited:
                        w_visited.add(nxt)
                        w_parent[nxt] = (cur, min_dfa.alphabet[c_idx])
                        if nxt in min_dfa.accept_states:
                            suf_list: list[str] = []
                            back = nxt
                            while back != q_c:
                                prev, ch = w_parent[back]
                                suf_list.append(ch)
                                back = prev
                            suf_list.reverse()
                            w_syms = tuple(suf_list)
                            break
                        wq.append(nxt)
        if w_syms is None:
            raise AutomataOracleError("Internal error: failed to extract accepting suffix from live cycle state")

        # Verify all Pumping Lemma conditions and simulate pumped words u v^k w
        p_len = k
        end_u = simulate_dfa_from_state(min_dfa, min_dfa.start, u_syms)
        end_uv = simulate_dfa_from_state(min_dfa, end_u, v_syms)
        end_uvw = simulate_dfa_from_state(min_dfa, end_uv, w_syms)
        if end_u != q_c or end_uv != q_c or end_uvw not in min_dfa.accept_states:
            raise AutomataOracleError("Pumping-lemma transition closure check failed")
        if len(v_syms) < 1 or (len(u_syms) + len(v_syms)) > p_len:
            raise AutomataOracleError(
                f"Pumping-lemma length bound violated: |u|={len(u_syms)}, |v|={len(v_syms)}, p={p_len}"
            )

        closures = compute_eps_closures(original_nfa) if original_nfa is not None else None
        pumped_samples: list[dict[str, Any]] = []
        for exp_k in sorted(set(pump_exponents)):
            pumped = u_syms + (v_syms * exp_k) + w_syms
            acc_min, _ = simulate_dfa(min_dfa, pumped)
            if not acc_min:
                raise AutomataOracleError(f"Pumped word u v^{exp_k} w rejected by minimal DFA")
            nfa_ok: bool | None = None
            if original_nfa is not None:
                if not simulate_nfa(original_nfa, pumped, closures=closures):
                    raise AutomataOracleError(f"Pumped word u v^{exp_k} w rejected by original NFA")
                nfa_ok = True
            entry: dict[str, Any] = {
                "k": exp_k,
                "word": _format_word(pumped, min_dfa.alphabet),
                "length": len(pumped),
                "accepted_by_minimal_dfa": True,
            }
            if nfa_ok is not None:
                entry["accepted_by_nfa"] = True
            pumped_samples.append(entry)

        pumping_witness = {
            "pumping_length_p": p_len,
            "cycle_state": q_c,
            "u": _format_word(u_syms, min_dfa.alphabet),
            "v": _format_word(v_syms, min_dfa.alphabet),
            "w": _format_word(w_syms, min_dfa.alphabet),
            "len_u": len(u_syms),
            "len_v": len(v_syms),
            "len_uv": len(u_syms) + len(v_syms),
            "len_w": len(w_syms),
            "satisfies_v_nonempty": len(v_syms) >= 1,
            "satisfies_uv_le_p": (len(u_syms) + len(v_syms)) <= p_len,
            "pumped_words": pumped_samples,
            "all_pumped_verified": True,
        }
    else:
        # Finite language: live subgraph is a DAG -> exact cardinality & exact longest word via topological DP
        if is_empty:
            finite_summary = {
                "exact_cardinality": 0,
                "longest_word": None,
                "longest_word_length": None,
                "enumerated_words": [],
            }
        else:
            in_deg = {u: 0 for u in live_states}
            for u in live_states:
                for v in live_adj[u]:
                    in_deg[v] += 1
            topo_q = deque(sorted(u for u in live_states if in_deg[u] == 0))
            topo: list[int] = []
            while topo_q:
                u = topo_q.popleft()
                topo.append(u)
                for v in live_adj[u]:
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        topo_q.append(v)
            if len(topo) != len(live_states):
                raise AutomataOracleError("Internal error: finite live subgraph was not a DAG")

            # Bottom-up DAG DP: count_from[u] = number of accepted strings starting at u
            count_from: dict[int, int] = {u: (1 if u in min_dfa.accept_states else 0) for u in live_states}
            longest_from: dict[int, tuple[int, tuple[str, ...]]] = {}
            for u in reversed(topo):
                best_len = 0 if u in min_dfa.accept_states else -1
                best_word: tuple[str, ...] = ()
                for c_idx, v in enumerate(min_dfa.transitions[u]):
                    if v not in live_set:
                        continue
                    count_from[u] += count_from[v]
                    v_len, v_word = longest_from[v]
                    if v_len >= 0 and v_len + 1 > best_len:
                        best_len = v_len + 1
                        best_word = (min_dfa.alphabet[c_idx],) + v_word
                longest_from[u] = (best_len, best_word)

            total_card = count_from[min_dfa.start]
            long_len, long_syms = longest_from[min_dfa.start]
            enumerated: list[str | list[str]] | None = None
            if total_card <= MAX_FINITE_ENUM:
                # Exact iterative DFS enumeration in sorted symbol order
                words_acc: list[tuple[str, ...]] = []
                enum_stack: list[tuple[int, tuple[str, ...]]] = [(min_dfa.start, ())]
                while enum_stack:
                    u, pref = enum_stack.pop()
                    if u in min_dfa.accept_states:
                        words_acc.append(pref)
                    for c_idx in range(num_syms - 1, -1, -1):
                        v = min_dfa.transitions[u][c_idx]
                        if v in live_set:
                            enum_stack.append((v, pref + (min_dfa.alphabet[c_idx],)))
                words_acc.sort(key=lambda s: (len(s), s))
                enumerated = [_format_word(w, min_dfa.alphabet) for w in words_acc]
            finite_summary = {
                "exact_cardinality": total_card,
                "longest_word": _format_word(long_syms, min_dfa.alphabet),
                "longest_word_length": long_len,
                "enumerated_words": enumerated,
            }

    # Exact cycle rank & star-height analysis
    cycle_rank = 0
    cycle_rank_exact = True
    for comp in cyclic_sccs:
        cr, is_ex = _compute_cycle_rank_scc(comp, live_adj)
        if cr > cycle_rank:
            cycle_rank = cr
        if not is_ex:
            cycle_rank_exact = False

    syntactic_sh = compute_syntactic_star_height(regex_ast) if regex_ast is not None else None
    pure_group = _is_pure_group_dfa(min_dfa) and (len(live_states) == k) and (not is_empty)

    if is_finite:
        sh_lb = 0
        sh_ub = 0
        sh_method = "exact_finite_language"
    else:
        sh_ub = cycle_rank if syntactic_sh is None else min(cycle_rank, syntactic_sh)
        if pure_group and cycle_rank_exact and len(min_dfa.accept_states) < k:
            # McNaughton (1967) Pure-Group Star-Height Theorem: h(L) == cycle_rank(D_min)
            sh_lb = cycle_rank
            sh_ub = cycle_rank
            sh_method = "exact_mcnaughton_pure_group_theorem"
        else:
            sh_lb = 1
            if sh_lb == sh_ub:
                sh_method = "exact_eggan_cycle_rank_and_regex_bound"
            else:
                sh_method = "eggan_cycle_rank_upper_bound"

    sh_exact = sh_lb == sh_ub

    # Exact transition-matrix language census
    if census_lengths is None:
        census_lengths = list(range(0, 11))
    census = compute_exact_language_census(min_dfa, census_lengths)

    return {
        "alphabet": list(min_dfa.alphabet),
        "minimal_dfa": min_dfa.to_dict(),
        "is_empty": is_empty,
        "is_finite": is_finite,
        "is_infinite": is_infinite,
        "shortest_accepted_word": None if shortest_syms is None else _format_word(shortest_syms, min_dfa.alphabet),
        "shortest_accepted_length": None if shortest_syms is None else len(shortest_syms),
        "brzozowski_quotient_count": k,
        "brzozowski_nonempty_quotient_count": len(live_states),
        "live_state_count": len(live_states),
        "star_height": {
            "exact": sh_exact,
            "value": sh_lb if sh_exact else None,
            "lower_bound": sh_lb,
            "upper_bound": sh_ub,
            "dfa_cycle_rank": cycle_rank,
            "dfa_cycle_rank_exact": cycle_rank_exact,
            "syntactic_star_height": syntactic_sh,
            "is_pure_group_automaton": pure_group,
            "method": sh_method,
        },
        "pumping_lemma_witness": pumping_witness,
        "finite_language_summary": finite_summary,
        "language_census": census,
    }


# ---------------------------------------------------------------------------
# 6. ω-Regular Büchi Automaton Emptiness, Accepting Lasso & 2-Track Product
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BuchiAutomaton:
    num_states: int
    state_labels: tuple[str, ...]
    alphabet: tuple[str, ...]
    start_states: frozenset[int]
    accept_states: frozenset[int]
    # transitions[src] = tuple of (sym, dst) sorted canonically
    transitions: tuple[tuple[tuple[str, int], ...], ...]

    def to_dict(self) -> dict[str, Any]:
        triples: list[list[Any]] = []
        for u in range(self.num_states):
            for sym, v in self.transitions[u]:
                triples.append([self.state_labels[u], sym, self.state_labels[v]])
        return {
            "num_states": self.num_states,
            "states": list(self.state_labels),
            "alphabet": list(self.alphabet),
            "start_states": [self.state_labels[s] for s in sorted(self.start_states)],
            "accept_states": [self.state_labels[s] for s in sorted(self.accept_states)],
            "transitions": triples,
        }


def get_buchi_preset(name: str) -> dict[str, Any]:
    """Deterministic built-in ω-regular Büchi automaton presets."""
    presets: dict[str, dict[str, Any]] = {
        "gf_a": {
            # Infinitely often 'a' over {a, b}
            "states": ["q0", "q1"],
            "alphabet": ["a", "b"],
            "start_states": ["q0"],
            "accept_states": ["q1"],
            "transitions": [
                ["q0", "a", "q1"],
                ["q0", "b", "q0"],
                ["q1", "a", "q1"],
                ["q1", "b", "q0"],
            ],
        },
        "gf_b": {
            # Infinitely often 'b' over {a, b}
            "states": ["p0", "p1"],
            "alphabet": ["a", "b"],
            "start_states": ["p0"],
            "accept_states": ["p1"],
            "transitions": [
                ["p0", "a", "p0"],
                ["p0", "b", "p1"],
                ["p1", "a", "p0"],
                ["p1", "b", "p1"],
            ],
        },
        "fg_a": {
            # Eventually always 'a' over {a, b} (classic nondeterministic Büchi automaton!)
            "states": ["s0", "s1"],
            "alphabet": ["a", "b"],
            "start_states": ["s0"],
            "accept_states": ["s1"],
            "transitions": [
                ["s0", "a", "s0"],
                ["s0", "b", "s0"],
                ["s0", "a", "s1"],
                ["s1", "a", "s1"],
            ],
        },
        "infinitely_often_ab": {
            # Substring "ab" occurs infinitely often over {a, b}
            "states": ["q0", "q1", "q2"],
            "alphabet": ["a", "b"],
            "start_states": ["q0"],
            "accept_states": ["q2"],
            "transitions": [
                ["q0", "a", "q1"],
                ["q0", "b", "q0"],
                ["q1", "a", "q1"],
                ["q1", "b", "q2"],
                ["q2", "a", "q1"],
                ["q2", "b", "q0"],
            ],
        },
        "empty_no_cycle_accept": {
            # Accepting state is reachable but lies in a trivial SCC (cannot loop)
            "states": ["q0", "q1", "q2"],
            "alphabet": ["a", "b"],
            "start_states": ["q0"],
            "accept_states": ["q1"],
            "transitions": [
                ["q0", "a", "q0"],
                ["q0", "b", "q1"],
                ["q1", "a", "q2"],
                ["q1", "b", "q2"],
                ["q2", "a", "q2"],
                ["q2", "b", "q2"],
            ],
        },
        "empty_unreachable_accept": {
            # Accepting self-loop exists but is unreachable from start_states
            "states": ["q0", "q1", "q_dead_acc"],
            "alphabet": ["a", "b"],
            "start_states": ["q0"],
            "accept_states": ["q_dead_acc"],
            "transitions": [
                ["q0", "a", "q1"],
                ["q1", "b", "q0"],
                ["q_dead_acc", "a", "q_dead_acc"],
            ],
        },
    }
    if name not in presets:
        raise AutomataOracleError(f"Unknown Büchi preset {name!r}; valid presets: {sorted(presets.keys())}")
    return copy.deepcopy(presets[name])


def parse_buchi_automaton(spec: Any) -> BuchiAutomaton:
    """Parse and strictly validate a Büchi automaton spec (supports dict or triple-list transitions)."""
    if isinstance(spec, str):
        spec = get_buchi_preset(spec)
    if not isinstance(spec, Mapping):
        raise AutomataOracleError(f"Büchi automaton spec must be a dict or preset name, got {type(spec).__name__}")

    raw_states = spec.get("states")
    if not isinstance(raw_states, (list, tuple)) or len(raw_states) == 0:
        raise AutomataOracleError("Büchi 'states' must be a non-empty list")
    if len(raw_states) > MAX_BUCHI_STATES:
        raise AutomataOracleError(f"Büchi state count {len(raw_states)} exceeds cap ({MAX_BUCHI_STATES})")

    str_to_idx: dict[str, int] = {}
    labels: list[str] = []
    for st in raw_states:
        if isinstance(st, bool) or not isinstance(st, (int, str)):
            raise AutomataOracleError(f"Büchi state id must be int or str, got {type(st).__name__}")
        key = str(st)
        if not key:
            raise AutomataOracleError("Büchi state id cannot be empty")
        if key in str_to_idx:
            raise AutomataOracleError(f"Duplicate or ambiguous Büchi state id: {st!r}")
        str_to_idx[key] = len(labels)
        labels.append(key)

    def resolve(val: Any, field: str) -> int:
        if isinstance(val, bool) or not isinstance(val, (int, str)):
            raise AutomataOracleError(f"Büchi '{field}' state id must be int or str, got {type(val).__name__}")
        key = str(val)
        if key not in str_to_idx:
            raise AutomataOracleError(f"Büchi '{field}' references unknown state {val!r}")
        return str_to_idx[key]

    raw_alpha = spec.get("alphabet")
    if raw_alpha is None:
        raise AutomataOracleError("Büchi automaton missing required field 'alphabet'")
    alphabet = _normalize_alphabet(raw_alpha)
    alpha_set = set(alphabet)

    if "start_states" in spec and spec["start_states"] is not None:
        raw_starts = spec["start_states"]
        if not isinstance(raw_starts, (list, tuple)):
            raise AutomataOracleError("Büchi 'start_states' must be a list")
        starts = frozenset(resolve(s, "start_states") for s in raw_starts)
    elif "start" in spec and spec["start"] is not None:
        starts = frozenset({resolve(spec["start"], "start")})
    else:
        raise AutomataOracleError("Büchi automaton missing required field 'start_states' (or 'start')")

    raw_accept = spec.get("accept_states", [])
    if not isinstance(raw_accept, (list, tuple)):
        raise AutomataOracleError("Büchi 'accept_states' must be a list")
    accepts = frozenset(resolve(a, "accept_states") for a in raw_accept)

    raw_trans = spec.get("transitions")
    if raw_trans is None:
        raise AutomataOracleError("Büchi automaton missing required field 'transitions'")

    edge_sets: list[set[tuple[str, int]]] = [set() for _ in range(len(labels))]
    total_edges = 0

    def add_edge(src: int, sym: Any, dst: int) -> None:
        nonlocal total_edges
        if not isinstance(sym, str) or sym not in alpha_set:
            raise AutomataOracleError(f"Büchi transition symbol {sym!r} not in alphabet {list(alphabet)}")
        pair = (sym, dst)
        if pair not in edge_sets[src]:
            total_edges += 1
            if total_edges > MAX_BUCHI_TRANSITIONS:
                raise AutomataOracleError(f"Büchi transitions exceed cap ({MAX_BUCHI_TRANSITIONS})")
            edge_sets[src].add(pair)

    if isinstance(raw_trans, Mapping):
        for src_raw, sym_map in raw_trans.items():
            src_i = resolve(src_raw, "transitions")
            if not isinstance(sym_map, Mapping):
                raise AutomataOracleError(f"Büchi transitions for {src_raw!r} must be a dict")
            for sym, dsts in sym_map.items():
                if isinstance(dsts, (list, tuple)):
                    for d in dsts:
                        add_edge(src_i, sym, resolve(d, "transitions"))
                else:
                    add_edge(src_i, sym, resolve(dsts, "transitions"))
    elif isinstance(raw_trans, (list, tuple)):
        for item in raw_trans:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise AutomataOracleError("Büchi transition list items must be [src, sym, dst] triples")
            src_i = resolve(item[0], "transitions")
            dst_i = resolve(item[2], "transitions")
            add_edge(src_i, item[1], dst_i)
    else:
        raise AutomataOracleError("Büchi 'transitions' must be a dict or list of [src, sym, dst] triples")

    frozen_trans = tuple(tuple(sorted(es, key=lambda x: (x[0], x[1]))) for es in edge_sets)
    return BuchiAutomaton(
        num_states=len(labels),
        state_labels=tuple(labels),
        alphabet=alphabet,
        start_states=starts,
        accept_states=accepts,
        transitions=frozen_trans,
    )


def verify_buchi_lasso(buchi_or_spec: BuchiAutomaton | Mapping[str, Any], lasso: Any) -> dict[str, Any]:
    """Independent machine-checked verifier for a Büchi accepting lasso `stem · (cycle)^ω`.

    Re-simulates every single transition in both the stem and the cycle against the raw
    Büchi transition relation, checks loop closure, checks non-empty cycle length, and
    verifies an accepting state F is visited infinitely often on the cycle (including
    2x unrolled finite-prefix visit indices).
    """
    failures: list[str] = []
    try:
        buchi = buchi_or_spec if isinstance(buchi_or_spec, BuchiAutomaton) else parse_buchi_automaton(buchi_or_spec)
    except AutomataOracleError as exc:
        return {"valid": False, "failures": [f"Invalid Büchi spec: {exc}"]}

    if not isinstance(lasso, Mapping):
        return {"valid": False, "failures": ["Lasso must be a dict"]}

    label_to_idx = {lbl: i for i, lbl in enumerate(buchi.state_labels)}
    edge_lookup: set[tuple[int, str, int]] = set()
    for u in range(buchi.num_states):
        for sym, v in buchi.transitions[u]:
            edge_lookup.add((u, sym, v))

    def _to_state_idx(val: Any, context: str) -> int | None:
        if isinstance(val, bool) or not isinstance(val, (int, str)):
            failures.append(f"{context}: invalid state type {type(val).__name__}")
            return None
        s = str(val)
        if s not in label_to_idx:
            failures.append(f"{context}: unknown state {val!r}")
            return None
        return label_to_idx[s]

    raw_stem_states = lasso.get("stem_states")
    raw_cycle_states = lasso.get("cycle_states")
    raw_stem_word = lasso.get("stem_word")
    raw_cycle_word = lasso.get("cycle_word")

    if not isinstance(raw_stem_states, (list, tuple)) or len(raw_stem_states) < 1:
        return {"valid": False, "failures": ["stem_states must be a non-empty list"]}
    if not isinstance(raw_cycle_states, (list, tuple)) or len(raw_cycle_states) < 2:
        return {"valid": False, "failures": ["cycle_states must have length >= 2 (non-empty cycle)"]}

    try:
        stem_syms = _word_to_symbols(raw_stem_word, buchi.alphabet)
        cycle_syms = _word_to_symbols(raw_cycle_word, buchi.alphabet)
    except AutomataOracleError as exc:
        return {"valid": False, "failures": [f"Invalid lasso word: {exc}"]}

    if len(cycle_syms) < 1:
        failures.append("cycle_word must be non-empty")
    if len(raw_stem_states) != len(stem_syms) + 1:
        failures.append(f"len(stem_states)={len(raw_stem_states)} != len(stem_word)+1={len(stem_syms)+1}")
    if len(raw_cycle_states) != len(cycle_syms) + 1:
        failures.append(f"len(cycle_states)={len(raw_cycle_states)} != len(cycle_word)+1={len(cycle_syms)+1}")

    stem_idx = [_to_state_idx(x, "stem_states") for x in raw_stem_states]
    cycle_idx = [_to_state_idx(x, "cycle_states") for x in raw_cycle_states]
    if failures:
        return {"valid": False, "failures": failures}

    s_ids = [int(x) for x in stem_idx]  # type: ignore[arg-type]
    c_ids = [int(x) for x in cycle_idx]  # type: ignore[arg-type]

    # 1. Stem starts in Q_0
    if s_ids[0] not in buchi.start_states:
        failures.append(f"Stem start state {buchi.state_labels[s_ids[0]]!r} is not in start_states")

    # 2. Stem transitions
    for i, sym in enumerate(stem_syms):
        if (s_ids[i], sym, s_ids[i + 1]) not in edge_lookup:
            failures.append(
                f"Invalid stem transition at step {i}: "
                f"({buchi.state_labels[s_ids[i]]!r}, {sym!r}, {buchi.state_labels[s_ids[i + 1]]!r})"
            )

    # 3. Stem-to-cycle hinge and loop closure
    if c_ids[0] != s_ids[-1]:
        failures.append(
            f"Cycle start {buchi.state_labels[c_ids[0]]!r} != stem end {buchi.state_labels[s_ids[-1]]!r}"
        )
    if c_ids[-1] != c_ids[0]:
        failures.append(
            f"Cycle does not close: end {buchi.state_labels[c_ids[-1]]!r} != start {buchi.state_labels[c_ids[0]]!r}"
        )

    # 4. Cycle transitions
    for j, sym in enumerate(cycle_syms):
        if (c_ids[j], sym, c_ids[j + 1]) not in edge_lookup:
            failures.append(
                f"Invalid cycle transition at step {j}: "
                f"({buchi.state_labels[c_ids[j]]!r}, {sym!r}, {buchi.state_labels[c_ids[j + 1]]!r})"
            )

    # 5. Büchi acceptance: at least one state on the cycle belongs to F
    accepting_on_cycle = [buchi.state_labels[q] for q in c_ids[:-1] if q in buchi.accept_states]
    if not accepting_on_cycle:
        failures.append("Cycle visits ZERO accepting states (violates Büchi acceptance Inf(ρ) ∩ F ≠ ∅)")

    # 6. Unrolled 2x cycle trace check verifying periodic revisitation of F
    unrolled_states = s_ids[:-1] + c_ids[:-1] + c_ids[:-1] + [c_ids[0]]
    accept_positions = [idx for idx, q in enumerate(unrolled_states) if q in buchi.accept_states]
    if not failures and len(accept_positions) < 2:
        failures.append("Unrolled 2x lasso did not visit accepting states at least twice")

    return {
        "valid": len(failures) == 0,
        "stem_length": len(stem_syms),
        "cycle_length": len(cycle_syms),
        "accepting_states_on_cycle": sorted(set(accepting_on_cycle)),
        "unrolled_2x_accept_positions": accept_positions,
        "failures": failures,
    }


def check_buchi_emptiness_and_extract_lasso(buchi: BuchiAutomaton) -> dict[str, Any]:
    """Exact iterative Tarjan SCC Büchi emptiness checker + independently verified accepting lasso."""
    # Step 1: BFS from start_states to compute reachable states & shortest-path stem tree
    reach_set: set[int] = set(buchi.start_states)
    stem_parent: dict[int, tuple[int, str]] = {}
    stem_dist: dict[int, int] = {s: 0 for s in buchi.start_states}
    bfs_q: deque[int] = deque(sorted(buchi.start_states))

    while bfs_q:
        u = bfs_q.popleft()
        for sym, v in buchi.transitions[u]:
            if v not in reach_set:
                reach_set.add(v)
                stem_parent[v] = (u, sym)
                stem_dist[v] = stem_dist[u] + 1
                bfs_q.append(v)

    reach_nodes = sorted(reach_set)
    adj_nodes: dict[int, list[int]] = {
        u: sorted({v for _, v in buchi.transitions[u] if v in reach_set})
        for u in reach_nodes
    }

    # Step 2: Iterative Tarjan SCC decomposition on reachable subgraph
    sccs = iterative_tarjan_scc(reach_nodes, adj_nodes)

    scc_report: list[dict[str, Any]] = []
    accepting_sccs: list[list[int]] = []
    for comp in sccs:
        is_nontrivial = len(comp) > 1 or (len(comp) == 1 and comp[0] in adj_nodes[comp[0]])
        acc_in_comp = [q for q in comp if q in buchi.accept_states]
        has_accept = len(acc_in_comp) > 0
        if is_nontrivial and has_accept:
            accepting_sccs.append(comp)
        scc_report.append({
            "states": [buchi.state_labels[q] for q in comp],
            "size": len(comp),
            "is_nontrivial": is_nontrivial,
            "accepting_states": [buchi.state_labels[q] for q in acc_in_comp],
            "is_accepting_scc": is_nontrivial and has_accept,
        })

    if not accepting_sccs:
        return {
            "buchi": buchi.to_dict(),
            "is_empty": True,
            "reachable_state_count": len(reach_nodes),
            "scc_count": len(sccs),
            "accepting_scc_count": 0,
            "sccs": scc_report,
            "lasso": None,
            "lasso_verification": None,
            "emptiness_proof": {
                "all_reachable_nontrivial_sccs_disjoint_from_F": True,
                "reachable_accepting_states": [
                    buchi.state_labels[q] for q in reach_nodes if q in buchi.accept_states
                ],
                "verified": True,
            },
        }

    # Step 3: Choose canonical accepting hinge state f with minimum stem distance
    candidates: list[tuple[int, int, set[int]]] = []
    for comp in accepting_sccs:
        comp_set = set(comp)
        for f in comp:
            if f in buchi.accept_states:
                candidates.append((stem_dist[f], f, comp_set))
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, hinge_f, hinge_scc = candidates[0]

    # Reconstruct shortest stem from Q_0 to hinge_f
    stem_states_idx: list[int] = [hinge_f]
    stem_syms_list: list[str] = []
    cur = hinge_f
    while cur not in buchi.start_states:
        prev, sym = stem_parent[cur]
        stem_syms_list.append(sym)
        stem_states_idx.append(prev)
        cur = prev
    stem_states_idx.reverse()
    stem_syms_list.reverse()

    # Extract shortest non-empty cycle from hinge_f back to hinge_f inside hinge_scc
    cycle_states_idx: list[int] | None = None
    cycle_syms_list: list[str] | None = None
    # Check direct self-loop first
    for sym, v in buchi.transitions[hinge_f]:
        if v == hinge_f:
            cycle_states_idx = [hinge_f, hinge_f]
            cycle_syms_list = [sym]
            break

    if cycle_states_idx is None:
        cyc_parent: dict[int, tuple[int, str]] = {}
        cyc_visited: set[int] = set()
        cq: deque[int] = deque()
        for sym, v in buchi.transitions[hinge_f]:
            if v in hinge_scc and v not in cyc_visited:
                cyc_visited.add(v)
                cyc_parent[v] = (hinge_f, sym)
                cq.append(v)
        while cq and cycle_states_idx is None:
            u = cq.popleft()
            for sym, v in buchi.transitions[u]:
                if v not in hinge_scc:
                    continue
                if v == hinge_f:
                    c_st = [hinge_f, u]
                    c_sy = [sym]
                    back = u
                    while back != hinge_f:
                        prev, p_sym = cyc_parent[back]
                        c_sy.append(p_sym)
                        c_st.append(prev)
                        back = prev
                    c_st.reverse()
                    c_sy.reverse()
                    cycle_states_idx = c_st
                    cycle_syms_list = c_sy
                    break
                if v not in cyc_visited:
                    cyc_visited.add(v)
                    cyc_parent[v] = (u, sym)
                    cq.append(v)

    if cycle_states_idx is None or cycle_syms_list is None:
        raise AutomataOracleError("Internal error: failed to reconstruct cycle inside accepting SCC")

    stem_word_fmt = _format_word(stem_syms_list, buchi.alphabet)
    cycle_word_fmt = _format_word(cycle_syms_list, buchi.alphabet)
    if isinstance(stem_word_fmt, str) and isinstance(cycle_word_fmt, str):
        omega_notation = f"{stem_word_fmt}({cycle_word_fmt})^ω"
    else:
        omega_notation = f"{stem_word_fmt} · ({cycle_word_fmt})^ω"

    lasso = {
        "stem_word": stem_word_fmt,
        "cycle_word": cycle_word_fmt,
        "stem_states": [buchi.state_labels[q] for q in stem_states_idx],
        "cycle_states": [buchi.state_labels[q] for q in cycle_states_idx],
        "accepting_state_on_cycle": buchi.state_labels[hinge_f],
        "omega_word_notation": omega_notation,
    }
    lasso_ver = verify_buchi_lasso(buchi, lasso)
    if not lasso_ver["valid"]:
        raise AutomataOracleError(f"Constructed Büchi lasso failed independent verification: {lasso_ver['failures']}")

    return {
        "buchi": buchi.to_dict(),
        "is_empty": False,
        "reachable_state_count": len(reach_nodes),
        "scc_count": len(sccs),
        "accepting_scc_count": len(accepting_sccs),
        "sccs": scc_report,
        "lasso": lasso,
        "lasso_verification": lasso_ver,
        "emptiness_proof": None,
    }


def intersect_buchi_automata(
    buchi_a: BuchiAutomaton,
    buchi_b: BuchiAutomaton,
    *,
    max_states: int = MAX_BUCHI_PRODUCT_STATES,
) -> dict[str, Any]:
    """Exact 2-track Choueka synchronous product Büchi intersection B_1 ∩ B_2 with projected lasso verification."""
    common_alpha = tuple(sorted(set(buchi_a.alphabet) & set(buchi_b.alphabet)))

    # Index transitions by (state, sym) -> list of dst states
    trans_a: list[dict[str, list[int]]] = [{} for _ in range(buchi_a.num_states)]
    for u in range(buchi_a.num_states):
        for sym, v in buchi_a.transitions[u]:
            trans_a[u].setdefault(sym, []).append(v)
    trans_b: list[dict[str, list[int]]] = [{} for _ in range(buchi_b.num_states)]
    for u in range(buchi_b.num_states):
        for sym, v in buchi_b.transitions[u]:
            trans_b[u].setdefault(sym, []).append(v)

    # 2-track states: (q1, q2, track) with track in {0, 1}.
    # Track 0 switches to track 1 upon leaving q1 ∈ F_1.
    # Track 1 switches to track 0 upon leaving q2 ∈ F_2.
    # Product accept set: F_∩ = { (q1, q2, 1) : q2 ∈ F_2 }.
    triple_to_id: dict[tuple[int, int, int], int] = {}
    triples: list[tuple[int, int, int]] = []
    start_ids: set[int] = set()
    accept_ids: set[int] = set()
    q_bfs: deque[int] = deque()

    for s1 in sorted(buchi_a.start_states):
        for s2 in sorted(buchi_b.start_states):
            st = (s1, s2, 0)
            if st not in triple_to_id:
                if len(triples) >= max_states:
                    raise AutomataOracleError(f"Büchi product state count exceeded cap ({max_states})")
                nid = len(triples)
                triple_to_id[st] = nid
                triples.append(st)
                start_ids.add(nid)
                q_bfs.append(nid)

    edge_sets: list[set[tuple[str, int]]] = [set() for _ in range(len(triples))]
    total_edges = 0

    while q_bfs:
        pid = q_bfs.popleft()
        q1, q2, track = triples[pid]
        if track == 0:
            next_track = 1 if q1 in buchi_a.accept_states else 0
        else:
            next_track = 0 if q2 in buchi_b.accept_states else 1

        for sym in common_alpha:
            dsts1 = trans_a[q1].get(sym)
            if not dsts1:
                continue
            dsts2 = trans_b[q2].get(sym)
            if not dsts2:
                continue
            for n1 in dsts1:
                for n2 in dsts2:
                    nxt = (n1, n2, next_track)
                    if nxt not in triple_to_id:
                        if len(triples) >= max_states:
                            raise AutomataOracleError(f"Büchi product state count exceeded cap ({max_states})")
                        nid = len(triples)
                        triple_to_id[nxt] = nid
                        triples.append(nxt)
                        edge_sets.append(set())
                        if next_track == 1 and n2 in buchi_b.accept_states:
                            accept_ids.add(nid)
                        q_bfs.append(nid)
                    nid = triple_to_id[nxt]
                    edge = (sym, nid)
                    if edge not in edge_sets[pid]:
                        total_edges += 1
                        if total_edges > MAX_BUCHI_TRANSITIONS:
                            raise AutomataOracleError(f"Büchi product transitions exceeded cap ({MAX_BUCHI_TRANSITIONS})")
                        edge_sets[pid].add(edge)

    if not triples:
        # No start states in at least one input
        prod_buchi = BuchiAutomaton(
            num_states=1,
            state_labels=("empty_product",),
            alphabet=common_alpha,
            start_states=frozenset(),
            accept_states=frozenset(),
            transitions=((),),
        )
        emptiness = check_buchi_emptiness_and_extract_lasso(prod_buchi)
        return {
            "common_alphabet": list(common_alpha),
            "buchi_a": buchi_a.to_dict(),
            "buchi_b": buchi_b.to_dict(),
            "product_buchi": prod_buchi.to_dict(),
            "is_empty": True,
            "lasso": None,
            "projected_lasso_a": None,
            "projected_lasso_b": None,
            "verifications": {"product": None, "projected_a": None, "projected_b": None},
            "emptiness_proof": emptiness["emptiness_proof"],
        }

    labels = tuple(
        f"({buchi_a.state_labels[q1]},{buchi_b.state_labels[q2]},t{t})"
        for q1, q2, t in triples
    )
    prod_buchi = BuchiAutomaton(
        num_states=len(triples),
        state_labels=labels,
        alphabet=common_alpha,
        start_states=frozenset(start_ids),
        accept_states=frozenset(accept_ids),
        transitions=tuple(tuple(sorted(es, key=lambda x: (x[0], x[1]))) for es in edge_sets),
    )

    emptiness = check_buchi_emptiness_and_extract_lasso(prod_buchi)
    proj_a: dict[str, Any] | None = None
    proj_b: dict[str, Any] | None = None
    ver_a: dict[str, Any] | None = None
    ver_b: dict[str, Any] | None = None

    if not emptiness["is_empty"]:
        label_to_triple = {labels[i]: triples[i] for i in range(len(triples))}
        p_lasso = emptiness["lasso"]
        stem_a_states = [buchi_a.state_labels[label_to_triple[lbl][0]] for lbl in p_lasso["stem_states"]]
        cycle_a_states = [buchi_a.state_labels[label_to_triple[lbl][0]] for lbl in p_lasso["cycle_states"]]
        stem_b_states = [buchi_b.state_labels[label_to_triple[lbl][1]] for lbl in p_lasso["stem_states"]]
        cycle_b_states = [buchi_b.state_labels[label_to_triple[lbl][1]] for lbl in p_lasso["cycle_states"]]

        proj_a = {
            "stem_word": p_lasso["stem_word"],
            "cycle_word": p_lasso["cycle_word"],
            "stem_states": stem_a_states,
            "cycle_states": cycle_a_states,
        }
        proj_b = {
            "stem_word": p_lasso["stem_word"],
            "cycle_word": p_lasso["cycle_word"],
            "stem_states": stem_b_states,
            "cycle_states": cycle_b_states,
        }
        ver_a = verify_buchi_lasso(buchi_a, proj_a)
        ver_b = verify_buchi_lasso(buchi_b, proj_b)
        if not ver_a["valid"] or not ver_b["valid"]:
            raise AutomataOracleError(
                f"Projected Büchi intersection lasso failed verification: A={ver_a['failures']}, B={ver_b['failures']}"
            )

    return {
        "common_alphabet": list(common_alpha),
        "buchi_a": buchi_a.to_dict(),
        "buchi_b": buchi_b.to_dict(),
        "product_buchi": prod_buchi.to_dict(),
        "product_state_count": prod_buchi.num_states,
        "is_empty": emptiness["is_empty"],
        "lasso": emptiness["lasso"],
        "projected_lasso_a": proj_a,
        "projected_lasso_b": proj_b,
        "verifications": {
            "product": emptiness["lasso_verification"],
            "projected_a": ver_a,
            "projected_b": ver_b,
        },
        "emptiness_proof": emptiness["emptiness_proof"],
    }


# ---------------------------------------------------------------------------
# 7. Independent Machine-Checked Witness Verifier (`verify_automata_witness`)
# ---------------------------------------------------------------------------

def verify_automata_witness(
    certificate: Any,
    *,
    verify_bounded_length: int = 5,
    require_digest: bool = True,
) -> dict[str, Any]:
    """Independently machine-check an emitted automata witness/certificate for BOTH
    SHA-256 tamper integrity AND deep mathematical validity.

    Checks:
      1. SHA-256 digest parity (rejects any modified payload or digest).
      2. Bounded NFA-vs-DFA equivalence (when regex or NFA + minimal DFA are present).
      3. Myhill-Nerode pairwise distinguishability & access-string reachability.
      4. Equivalence / inclusion counterexamples & canonical product emptiness.
      5. Pumping-lemma decomposition & exact transition-matrix language census e_0^T M^n 1_F.
      6. Büchi accepting lasso transitions/acceptance (plus projected intersection lassos)
         and independent Tarjan SCC emptiness re-verification.
    """
    failures: list[str] = []
    checks_run: dict[str, bool] = {}

    if not isinstance(certificate, Mapping):
        return {
            "valid": False,
            "tamper_detected": True,
            "sha256_valid": False,
            "semantic_valid": False,
            "checks_run": {},
            "failures": [f"Certificate must be a dict, got {type(certificate).__name__}"],
        }

    # --- Check 1: SHA-256 Integrity ---
    sha256_valid = True
    if "witness_sha256" in certificate:
        claimed_sha = certificate.get("witness_sha256")
        if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
            sha256_valid = False
            failures.append("Malformed witness_sha256 digest")
        else:
            body = {
                k: v for k, v in certificate.items()
                if k not in ("ok", "witness_sha256", "owner_sovereign")
            }
            try:
                recomputed = _canonical_sha256(body)
                if not hmac.compare_digest(claimed_sha, recomputed):
                    sha256_valid = False
                    failures.append("SHA-256 digest mismatch: certificate payload was tampered with")
            except Exception as exc:
                sha256_valid = False
                failures.append(f"Non-canonical / non-finite certificate payload: {exc}")
        checks_run["sha256_integrity"] = sha256_valid
    elif "payload_sha256" in certificate and "receipt_sha256" in certificate:
        # Certification receipt envelope
        rec_ver = verify_regex_automata_buchi_receipt(certificate)
        sha256_valid = bool(rec_ver["valid"])
        checks_run["receipt_sha256_integrity"] = sha256_valid
        if not sha256_valid:
            failures.extend(rec_ver.get("failures", ["Receipt SHA-256 verification failed"]))
        return {
            "valid": sha256_valid,
            "tamper_detected": not sha256_valid,
            "sha256_valid": sha256_valid,
            "semantic_valid": sha256_valid,
            "checks_run": checks_run,
            "failures": failures,
        }
    elif require_digest:
        sha256_valid = False
        checks_run["sha256_integrity"] = False
        failures.append("Missing required witness_sha256 digest")

    # --- Check 2: Minimal DFA + NFA Bounded Equivalence ---
    min_dfa_obj: CompleteDFA | None = None
    nfa_obj: EpsilonNFA | None = None

    if isinstance(certificate.get("minimal_dfa"), Mapping):
        try:
            min_dfa_obj = parse_explicit_dfa(certificate["minimal_dfa"])
            if (
                "minimal_dfa_state_count" in certificate
                and certificate["minimal_dfa_state_count"] != min_dfa_obj.num_states
            ):
                checks_run["minimal_dfa_well_formed"] = False
                failures.append(
                    f"Claimed minimal_dfa_state_count={certificate['minimal_dfa_state_count']} "
                    f"!= minimal_dfa.num_states={min_dfa_obj.num_states}"
                )
            else:
                checks_run["minimal_dfa_well_formed"] = True
        except AutomataOracleError as exc:
            checks_run["minimal_dfa_well_formed"] = False
            failures.append(f"Invalid minimal_dfa: {exc}")

    if isinstance(certificate.get("regex"), str) and min_dfa_obj is not None:
        try:
            ast, lits = parse_regex(certificate["regex"])
            alpha = _normalize_alphabet(list(min_dfa_obj.alphabet), lits, single_char_only=True)
            nfa_obj = build_thompson_nfa(ast, alpha)
            _bounded_nfa_dfa_equivalence_check(
                nfa_obj,
                min_dfa_obj,
                max_length=min(max(verify_bounded_length, 0), 8),
                max_words=512,
            )
            checks_run["nfa_vs_dfa_bounded_equivalence"] = True
        except AutomataOracleError as exc:
            checks_run["nfa_vs_dfa_bounded_equivalence"] = False
            failures.append(f"NFA vs DFA equivalence check failed: {exc}")

    # --- Check 3: Myhill-Nerode Pairwise Distinguishability ---
    mn_section = certificate.get("myhill_nerode")
    if mn_section is None and "distinguishing_witnesses" in certificate:
        mn_section = certificate
    if isinstance(mn_section, Mapping) and min_dfa_obj is not None and "distinguishing_witnesses" in mn_section:
        mn_ok = True
        try:
            k = min_dfa_obj.num_states
            claimed_idx = mn_section.get("myhill_nerode_index")
            if claimed_idx != k:
                mn_ok = False
                failures.append(f"Claimed Myhill-Nerode index {claimed_idx} != minimal DFA state count {k}")

            acc_map = mn_section.get("access_strings")
            if not isinstance(acc_map, Mapping) or len(acc_map) != k:
                mn_ok = False
                failures.append("Missing or incomplete Myhill-Nerode access_strings")
            else:
                for q in range(k):
                    xq = acc_map.get(str(q))
                    if xq is None:
                        mn_ok = False
                        failures.append(f"Missing access string for state {q}")
                        continue
                    end_q = simulate_dfa_from_state(min_dfa_obj, min_dfa_obj.start, xq)
                    if end_q != q:
                        mn_ok = False
                        failures.append(f"Access string {xq!r} reaches state {end_q}, expected {q}")

            raw_pairs = mn_section.get("distinguishing_witnesses")
            expected_pairs = {(p, q) for p in range(k) for q in range(p + 1, k)}
            seen_pairs: set[tuple[int, int]] = set()
            closures = compute_eps_closures(nfa_obj) if nfa_obj is not None else None
            if not isinstance(raw_pairs, list):
                mn_ok = False
                failures.append("distinguishing_witnesses must be a list")
            else:
                for item in raw_pairs:
                    if not isinstance(item, Mapping):
                        mn_ok = False
                        failures.append("Malformed distinguishing witness item")
                        continue
                    pair = item.get("pair")
                    if not isinstance(pair, list) or len(pair) != 2:
                        mn_ok = False
                        failures.append(f"Malformed pair field: {pair!r}")
                        continue
                    p, q = pair[0], pair[1]
                    if isinstance(p, bool) or isinstance(q, bool) or not isinstance(p, int) or not isinstance(q, int):
                        mn_ok = False
                        failures.append(f"Invalid pair indices: {pair!r}")
                        continue
                    norm_pair = (p, q) if p < q else (q, p)
                    if norm_pair not in expected_pairs:
                        mn_ok = False
                        failures.append(f"Out-of-range Myhill-Nerode pair: {pair!r}")
                        continue
                    seen_pairs.add(norm_pair)
                    suf = item.get("suffix")
                    w_syms = _word_to_symbols(suf, min_dfa_obj.alphabet)
                    if "suffix_length" in item and item.get("suffix_length") != len(w_syms):
                        mn_ok = False
                        failures.append(f"Claimed suffix_length mismatches actual suffix length for pair ({p}, {q})")
                    p_end = simulate_dfa_from_state(min_dfa_obj, p, w_syms)
                    q_end = simulate_dfa_from_state(min_dfa_obj, q, w_syms)
                    p_acc = p_end in min_dfa_obj.accept_states
                    q_acc = q_end in min_dfa_obj.accept_states
                    if p_acc == q_acc:
                        mn_ok = False
                        failures.append(f"Suffix {suf!r} fails to distinguish states ({p}, {q})")
                    if item.get("p_accepts") != p_acc or item.get("q_accepts") != q_acc:
                        mn_ok = False
                        failures.append(f"Claimed acceptance booleans mismatch simulation for pair ({p}, {q})")
                    if isinstance(acc_map, Mapping) and str(p) in acc_map and str(q) in acc_map:
                        xp_syms = _word_to_symbols(acc_map[str(p)], min_dfa_obj.alphabet)
                        xq_syms = _word_to_symbols(acc_map[str(q)], min_dfa_obj.alphabet)
                        exp_p_full = _format_word(xp_syms + w_syms, min_dfa_obj.alphabet)
                        exp_q_full = _format_word(xq_syms + w_syms, min_dfa_obj.alphabet)
                        if "p_representative_plus_suffix" in item and item["p_representative_plus_suffix"] != exp_p_full:
                            mn_ok = False
                            failures.append(f"Claimed p_representative_plus_suffix mismatch for pair ({p}, {q})")
                        if "q_representative_plus_suffix" in item and item["q_representative_plus_suffix"] != exp_q_full:
                            mn_ok = False
                            failures.append(f"Claimed q_representative_plus_suffix mismatch for pair ({p}, {q})")
                        if nfa_obj is not None:
                            if simulate_nfa(nfa_obj, xp_syms + w_syms, closures=closures) != p_acc:
                                mn_ok = False
                                failures.append(f"NFA disagrees with minimal DFA on x_{p}+w for pair ({p}, {q})")
                            if simulate_nfa(nfa_obj, xq_syms + w_syms, closures=closures) != q_acc:
                                mn_ok = False
                                failures.append(f"NFA disagrees with minimal DFA on x_{q}+w for pair ({p}, {q})")
                if seen_pairs != expected_pairs:
                    mn_ok = False
                    failures.append(
                        f"Incomplete Myhill-Nerode witness table: covered {len(seen_pairs)}/{len(expected_pairs)} pairs"
                    )
        except AutomataOracleError as exc:
            mn_ok = False
            failures.append(f"Myhill-Nerode verification error: {exc}")
        checks_run["myhill_nerode_pairwise"] = mn_ok

    # --- Check 4: Equivalence / Inclusion Counterexamples ---
    if isinstance(certificate.get("minimal_dfa_a"), Mapping) and isinstance(certificate.get("minimal_dfa_b"), Mapping):
        eq_ok = True
        try:
            da = parse_explicit_dfa(certificate["minimal_dfa_a"])
            db = parse_explicit_dfa(certificate["minimal_dfa_b"])
            alpha = tuple(sorted(set(da.alphabet) | set(db.alphabet)))
            da_u = complete_dfa_over_alphabet(da, alpha)
            db_u = complete_dfa_over_alphabet(db, alpha)
            recheck = analyze_dfa_equivalence_and_ops(da_u, db_u, operation="equivalence")
            if certificate.get("equivalent") != recheck["equivalent"]:
                eq_ok = False
                failures.append(
                    f"Claimed equivalent={certificate.get('equivalent')} disagrees with product BFS ({recheck['equivalent']})"
                )
            if "a_subset_b" in certificate and certificate.get("a_subset_b") != recheck["a_subset_b"]:
                eq_ok = False
                failures.append("Claimed a_subset_b disagrees with product BFS")
            if "b_subset_a" in certificate and certificate.get("b_subset_a") != recheck["b_subset_a"]:
                eq_ok = False
                failures.append("Claimed b_subset_a disagrees with product BFS")

            ce = certificate.get("shortest_counterexample")
            if recheck["equivalent"]:
                if ce is not None:
                    eq_ok = False
                    failures.append("Equivalent automata should not have a counterexample")
            else:
                if not isinstance(ce, Mapping) or "word" not in ce:
                    eq_ok = False
                    failures.append("Non-equivalent automata missing shortest_counterexample")
                else:
                    in_a, _ = simulate_dfa(da_u, ce["word"])
                    in_b, _ = simulate_dfa(db_u, ce["word"])
                    if in_a == in_b:
                        eq_ok = False
                        failures.append(f"Claimed counterexample {ce['word']!r} does NOT separate A and B")
                    if ce.get("in_A") != in_a or ce.get("in_B") != in_b:
                        eq_ok = False
                        failures.append("Claimed counterexample membership booleans mismatch simulation")
                    w_syms = _word_to_symbols(ce["word"], alpha)
                    if len(w_syms) != recheck["shortest_counterexample"]["length"]:
                        eq_ok = False
                        failures.append(
                            f"Counterexample length {len(w_syms)} is not minimal (exact shortest is "
                            f"{recheck['shortest_counterexample']['length']})"
                        )
        except AutomataOracleError as exc:
            eq_ok = False
            failures.append(f"Equivalence verification error: {exc}")
        checks_run["equivalence_and_counterexample"] = eq_ok
    elif isinstance(certificate.get("minimal_dfa_a"), Mapping) and isinstance(certificate.get("complement_a_minimal_dfa"), Mapping):
        comp_ok = True
        try:
            da = parse_explicit_dfa(certificate["minimal_dfa_a"])
            dc = parse_explicit_dfa(certificate["complement_a_minimal_dfa"])
            expected_comp, _, _ = hopcroft_minimize_dfa(complement_dfa(da))
            recheck_comp = analyze_dfa_equivalence_and_ops(dc, expected_comp, operation="equivalence")
            if not recheck_comp["equivalent"]:
                comp_ok = False
                failures.append("Claimed complement_a_minimal_dfa does not equal exact complement of minimal_dfa_a")
        except AutomataOracleError as exc:
            comp_ok = False
            failures.append(f"Complement verification error: {exc}")
        checks_run["complement_exactness"] = comp_ok

    # --- Check 5: Pumping-Lemma Witness & Exact Language Census ---
    if min_dfa_obj is not None and "language_census" in certificate and isinstance(certificate["language_census"], Mapping):
        cen_ok = True
        try:
            claimed_counts = certificate["language_census"].get("counts_by_length")
            if not isinstance(claimed_counts, Mapping):
                cen_ok = False
                failures.append("Missing language_census.counts_by_length")
            else:
                M = build_transition_matrix(min_dfa_obj)
                acc_vec = [1 if q in min_dfa_obj.accept_states else 0 for q in range(min_dfa_obj.num_states)]
                for k_str, claimed_val in claimed_counts.items():
                    n_len = int(k_str)
                    if n_len < 0 or n_len > MAX_CENSUS_N:
                        cen_ok = False
                        failures.append(f"Census length {n_len} out of bounds")
                        continue
                    Mn = _int_mat_pow(M, n_len)
                    exact_val = sum(Mn[min_dfa_obj.start][j] * acc_vec[j] for j in range(min_dfa_obj.num_states))
                    if claimed_val != exact_val:
                        cen_ok = False
                        failures.append(f"Census mismatch at length {n_len}: claimed {claimed_val}, exact {exact_val}")
        except Exception as exc:
            cen_ok = False
            failures.append(f"Census verification error: {exc}")
        checks_run["language_census_matrix_power"] = cen_ok

    if min_dfa_obj is not None and certificate.get("pumping_lemma_witness") is not None:
        pump_ok = True
        pw = certificate["pumping_lemma_witness"]
        if not isinstance(pw, Mapping):
            pump_ok = False
            failures.append("pumping_lemma_witness must be a dict")
        else:
            try:
                u_s = _word_to_symbols(pw["u"], min_dfa_obj.alphabet)
                v_s = _word_to_symbols(pw["v"], min_dfa_obj.alphabet)
                w_s = _word_to_symbols(pw["w"], min_dfa_obj.alphabet)
                if len(v_s) < 1:
                    pump_ok = False
                    failures.append("Pumping witness v is empty")
                if len(u_s) + len(v_s) > min_dfa_obj.num_states:
                    pump_ok = False
                    failures.append("Pumping witness violates |uv| <= |Q_min|")
                qc = simulate_dfa_from_state(min_dfa_obj, min_dfa_obj.start, u_s)
                if simulate_dfa_from_state(min_dfa_obj, qc, v_s) != qc:
                    pump_ok = False
                    failures.append("Pumping witness v does not form a cycle on q_c")
                if simulate_dfa_from_state(min_dfa_obj, qc, w_s) not in min_dfa_obj.accept_states:
                    pump_ok = False
                    failures.append("Pumping witness w does not reach an accepting state")
                for exp_k in range(0, 6):
                    acc, _ = simulate_dfa(min_dfa_obj, u_s + v_s * exp_k + w_s)
                    if not acc:
                        pump_ok = False
                        failures.append(f"Pumped word u v^{exp_k} w rejected by minimal DFA")
            except Exception as exc:
                pump_ok = False
                failures.append(f"Pumping witness verification error: {exc}")
        checks_run["pumping_lemma_witness"] = pump_ok

    if min_dfa_obj is not None and ("is_finite" in certificate or "shortest_accepted_word" in certificate):
        struct_ok = True
        try:
            re_struct = analyze_pumping_and_structure(min_dfa_obj, census_lengths=[0])
            if "is_empty" in certificate and certificate["is_empty"] != re_struct["is_empty"]:
                struct_ok = False
                failures.append("Claimed is_empty disagrees with minimal DFA reachability")
            if "is_finite" in certificate and certificate["is_finite"] != re_struct["is_finite"]:
                struct_ok = False
                failures.append("Claimed is_finite disagrees with minimal DFA live-cycle analysis")
            if "is_infinite" in certificate and certificate["is_infinite"] != re_struct["is_infinite"]:
                struct_ok = False
                failures.append("Claimed is_infinite disagrees with minimal DFA live-cycle analysis")
            if "shortest_accepted_word" in certificate and certificate["shortest_accepted_word"] != re_struct["shortest_accepted_word"]:
                struct_ok = False
                failures.append("Claimed shortest_accepted_word disagrees with BFS shortest word")
            fls = certificate.get("finite_language_summary")
            if isinstance(fls, Mapping) and re_struct["is_finite"]:
                if fls.get("exact_cardinality") != re_struct["finite_language_summary"]["exact_cardinality"]:
                    struct_ok = False
                    failures.append("Claimed finite exact_cardinality disagrees with DAG DP")
        except Exception as exc:
            struct_ok = False
            failures.append(f"Structure verification error: {exc}")
        checks_run["regular_structure_consistency"] = struct_ok

    # --- Check 6: Büchi Automaton Lasso / Emptiness / Intersection ---
    if isinstance(certificate.get("buchi"), Mapping):
        buchi_ok = True
        try:
            b_obj = parse_buchi_automaton(certificate["buchi"])
            recheck = check_buchi_emptiness_and_extract_lasso(b_obj)
            claimed_empty = certificate.get("is_empty")
            if claimed_empty != recheck["is_empty"]:
                buchi_ok = False
                failures.append(f"Claimed Büchi is_empty={claimed_empty} != exact Tarjan result {recheck['is_empty']}")
            if not claimed_empty:
                ver = verify_buchi_lasso(b_obj, certificate.get("lasso"))
                if not ver["valid"]:
                    buchi_ok = False
                    failures.extend([f"Büchi lasso failure: {f}" for f in ver["failures"]])
            else:
                if certificate.get("lasso") is not None:
                    buchi_ok = False
                    failures.append("Empty Büchi automaton cannot claim a non-null lasso")
        except AutomataOracleError as exc:
            buchi_ok = False
            failures.append(f"Büchi verification error: {exc}")
        checks_run["buchi_emptiness_and_lasso"] = buchi_ok

    if isinstance(certificate.get("product_buchi"), Mapping) and isinstance(certificate.get("buchi_a"), Mapping) and isinstance(certificate.get("buchi_b"), Mapping):
        bi_ok = True
        try:
            ba = parse_buchi_automaton(certificate["buchi_a"])
            bb = parse_buchi_automaton(certificate["buchi_b"])
            bp = parse_buchi_automaton(certificate["product_buchi"])
            recheck_prod = check_buchi_emptiness_and_extract_lasso(bp)
            recheck_inter = intersect_buchi_automata(ba, bb)
            claimed_empty = certificate.get("is_empty")
            if claimed_empty != recheck_prod["is_empty"] or claimed_empty != recheck_inter["is_empty"]:
                bi_ok = False
                failures.append("Büchi intersection is_empty disagrees with independent 2-track product recomputation")
            if not claimed_empty:
                vp = verify_buchi_lasso(bp, certificate.get("lasso"))
                va = verify_buchi_lasso(ba, certificate.get("projected_lasso_a"))
                vb = verify_buchi_lasso(bb, certificate.get("projected_lasso_b"))
                if not vp["valid"] or not va["valid"] or not vb["valid"]:
                    bi_ok = False
                    failures.extend(vp["failures"] + va["failures"] + vb["failures"])
                pa = certificate.get("projected_lasso_a")
                pb = certificate.get("projected_lasso_b")
                pl = certificate.get("lasso")
                if isinstance(pa, Mapping) and isinstance(pb, Mapping) and isinstance(pl, Mapping):
                    if pa.get("stem_word") != pl.get("stem_word") or pb.get("stem_word") != pl.get("stem_word"):
                        bi_ok = False
                        failures.append("Projected Büchi stem words do not match product lasso stem_word")
                    if pa.get("cycle_word") != pl.get("cycle_word") or pb.get("cycle_word") != pl.get("cycle_word"):
                        bi_ok = False
                        failures.append("Projected Büchi cycle words do not match product lasso cycle_word")
        except AutomataOracleError as exc:
            bi_ok = False
            failures.append(f"Büchi intersection verification error: {exc}")
        checks_run["buchi_intersection_2track"] = bi_ok

    semantic_checks = {k: v for k, v in checks_run.items() if k not in ("sha256_integrity", "receipt_sha256_integrity")}
    if not semantic_checks:
        failures.append("Certificate contained no verifiable automata witness fields")
    semantic_valid = bool(semantic_checks) and all(semantic_checks.values()) and (
        len([f for f in failures if "SHA-256" not in f and "witness_sha256" not in f]) == 0
    )
    overall_valid = sha256_valid and semantic_valid and len(failures) == 0
    return {
        "valid": overall_valid,
        "tamper_detected": not overall_valid,
        "sha256_valid": sha256_valid,
        "semantic_valid": semantic_valid,
        "checks_run": checks_run,
        "failures": failures,
    }


def verify_regex_automata_buchi_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify canonical SHA-256 integrity of a certification receipt dict or JSON file."""
    failures: list[str] = []
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.exists():
            return {"valid": False, "failures": [f"Receipt file not found: {p}"]}
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"valid": False, "failures": [f"Failed to parse receipt JSON: {exc}"]}
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "failures": [f"Invalid receipt input type: {type(receipt_or_path).__name__}"]}

    if not isinstance(doc, dict):
        return {"valid": False, "failures": ["Receipt must be a JSON object"]}

    payload = doc.get("payload")
    claimed_payload_sha = doc.get("payload_sha256")
    claimed_receipt_sha = doc.get("receipt_sha256")
    if not isinstance(payload, dict):
        failures.append("Missing or invalid 'payload' object")
    if not isinstance(claimed_payload_sha, str) or len(claimed_payload_sha) != 64:
        failures.append("Missing or malformed 'payload_sha256'")
    if not isinstance(claimed_receipt_sha, str) or len(claimed_receipt_sha) != 64:
        failures.append("Missing or malformed 'receipt_sha256'")

    if not failures:
        try:
            recomputed_payload_sha = _canonical_sha256(payload)
            if not hmac.compare_digest(claimed_payload_sha, recomputed_payload_sha):
                failures.append("payload_sha256 mismatch (payload was tampered)")
            env_without_rsha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
            recomputed_receipt_sha = _canonical_sha256(env_without_rsha)
            if not hmac.compare_digest(claimed_receipt_sha, recomputed_receipt_sha):
                failures.append("receipt_sha256 mismatch (envelope was tampered)")
        except Exception as exc:
            failures.append(f"Canonical JSON serialization failed: {exc}")

    return {
        "valid": len(failures) == 0,
        "schema_version": doc.get("schema_version"),
        "payload_sha256": claimed_payload_sha if not failures else None,
        "receipt_sha256": claimed_receipt_sha if not failures else None,
        "all_invariants_passed": bool(payload.get("all_invariants_passed")) if isinstance(payload, dict) else False,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Action Implementations
# ---------------------------------------------------------------------------

def _action_regex_to_minimal_dfa(params: Mapping[str, Any]) -> dict[str, Any]:
    if "regex" not in params or params["regex"] is None:
        raise AutomataOracleError("Action 'regex_to_minimal_dfa' requires string parameter 'regex'")
    pattern = params["regex"]
    ast, literals = parse_regex(pattern)
    alphabet = _normalize_alphabet(params.get("alphabet"), literals, single_char_only=True)
    max_dfa_states = _require_int(
        params.get("max_dfa_states", MAX_DFA_STATES),
        "max_dfa_states",
        min_val=1,
        max_val=MAX_ALLOWED_DFA_STATES,
    )
    include_nfa = _require_bool(params.get("include_nfa", True), "include_nfa")
    include_mn = _require_bool(params.get("include_myhill_nerode", True), "include_myhill_nerode")
    verify_len = params.get("verify_bounded_length")
    if verify_len is not None:
        verify_len = _require_int(verify_len, "verify_bounded_length", min_val=0, max_val=12)

    nfa = build_thompson_nfa(ast, alphabet)
    sub_dfa, subset_sets = subset_construction_nfa_to_dfa(nfa, max_states=max_dfa_states)
    min_dfa, sub_to_min, eq_classes = hopcroft_minimize_dfa(sub_dfa)

    bounded = _bounded_nfa_dfa_equivalence_check(
        nfa,
        min_dfa,
        subset_dfa=sub_dfa,
        max_length=verify_len,
    )

    test_results: list[dict[str, Any]] | None = None
    if "test_words" in params and params["test_words"] is not None:
        raw_words = params["test_words"]
        if not isinstance(raw_words, (list, tuple)):
            raise AutomataOracleError("Parameter 'test_words' must be a list of strings")
        if len(raw_words) > MAX_TEST_WORDS:
            raise AutomataOracleError(f"test_words count {len(raw_words)} exceeds cap ({MAX_TEST_WORDS})")
        closures = compute_eps_closures(nfa)
        test_results = []
        for w in raw_words:
            syms = _word_to_symbols(w, alphabet)
            acc_nfa = simulate_nfa(nfa, syms, closures=closures)
            acc_sub, _ = simulate_dfa(sub_dfa, syms)
            acc_min, end_st = simulate_dfa(min_dfa, syms)
            if acc_nfa != acc_sub or acc_sub != acc_min:
                raise AutomataOracleError(f"NFA/DFA disagreement on test word {w!r}")
            test_results.append({
                "word": _format_word(syms, alphabet),
                "accepted": acc_min,
                "minimal_dfa_end_state": end_st,
                "nfa_dfa_parity": True,
            })

    mn_report: dict[str, Any] | None = None
    if include_mn and min_dfa.num_states <= MAX_MYHILL_NERODE_STATES:
        mn_report = compute_myhill_nerode_witnesses(min_dfa, original_nfa=nfa, original_dfa=sub_dfa)

    body: dict[str, Any] = {
        "regex": pattern,
        "alphabet": list(alphabet),
        "syntactic_star_height": compute_syntactic_star_height(ast),
        "thompson_nfa_state_count": nfa.num_states,
        "subset_dfa_state_count": sub_dfa.num_states,
        "minimal_dfa_state_count": min_dfa.num_states,
        "state_reduction_from_subset": sub_dfa.num_states - min_dfa.num_states,
        "minimal_dfa": min_dfa.to_dict(),
        "hopcroft_equivalence_classes": eq_classes,
        "subset_to_minimal_map": {str(k): v for k, v in sorted(sub_to_min.items())},
        "bounded_equivalence_verification": bounded,
        "myhill_nerode": mn_report,
    }
    if include_nfa:
        body["thompson_nfa"] = nfa.to_dict()
        body["subset_dfa_nfa_subsets"] = subset_sets
    if test_results is not None:
        body["test_word_results"] = test_results

    return _seal_witness("regex_to_minimal_dfa", body)


def _action_myhill_nerode_witness(params: Mapping[str, Any]) -> dict[str, Any]:
    max_dfa_states = _require_int(
        params.get("max_dfa_states", MAX_DFA_STATES),
        "max_dfa_states",
        min_val=1,
        max_val=MAX_ALLOWED_DFA_STATES,
    )
    orig_dfa, nfa, _, _ = _compile_automaton_input(params, max_dfa_states=max_dfa_states)
    min_dfa, orig_to_min, eq_classes = hopcroft_minimize_dfa(orig_dfa)
    mn = compute_myhill_nerode_witnesses(min_dfa, original_nfa=nfa, original_dfa=orig_dfa)

    body: dict[str, Any] = {
        "input_dfa_state_count": orig_dfa.num_states,
        "minimal_dfa_state_count": min_dfa.num_states,
        "was_already_minimal": (orig_dfa.num_states == min_dfa.num_states and len(orig_to_min) == orig_dfa.num_states),
        "minimal_dfa": min_dfa.to_dict(),
        "hopcroft_equivalence_classes": eq_classes,
        "myhill_nerode": mn,
    }
    if "regex" in params and params["regex"] is not None:
        body["regex"] = params["regex"]
    return _seal_witness("myhill_nerode_witness", body)


def _extract_side_automaton(
    params: Mapping[str, Any],
    side: str,
    *,
    alphabet_override: tuple[str, ...] | None,
    max_dfa_states: int,
) -> tuple[CompleteDFA, EpsilonNFA | None]:
    nested_key = f"automaton_{side}"
    regex_key = f"regex_{side}"
    dfa_key = f"dfa_{side}"

    if nested_key in params and params[nested_key] is not None:
        sub = params[nested_key]
        if isinstance(sub, str):
            sub = {"regex": sub}
        if not isinstance(sub, Mapping):
            raise AutomataOracleError(f"Parameter '{nested_key}' must be a dict or regex string")
        dfa, nfa, _, _ = _compile_automaton_input(
            sub,
            alphabet_override=alphabet_override,
            max_dfa_states=max_dfa_states,
        )
        return dfa, nfa

    if (regex_key in params and params[regex_key] is not None) or (dfa_key in params and params[dfa_key] is not None):
        dfa, nfa, _, _ = _compile_automaton_input(
            params,
            regex_key=regex_key,
            dfa_key=dfa_key,
            alphabet_override=alphabet_override,
            max_dfa_states=max_dfa_states,
        )
        return dfa, nfa

    raise AutomataOracleError(
        f"Missing automaton {side.upper()}: provide '{nested_key}', '{regex_key}', or '{dfa_key}'"
    )


def _action_dfa_equivalence_and_operations(params: Mapping[str, Any]) -> dict[str, Any]:
    op = params.get("operation", "all")
    if not isinstance(op, str):
        raise AutomataOracleError("Parameter 'operation' must be a string")
    max_dfa_states = _require_int(
        params.get("max_dfa_states", MAX_DFA_STATES),
        "max_dfa_states",
        min_val=1,
        max_val=MAX_ALLOWED_DFA_STATES,
    )
    alpha_override: tuple[str, ...] | None = None
    if params.get("alphabet") is not None:
        alpha_override = _normalize_alphabet(params["alphabet"])

    if op == "complement" and not any(
        k in params and params[k] is not None for k in ("automaton_b", "regex_b", "dfa_b")
    ):
        # Unary complement convenience
        if any(k in params and params[k] is not None for k in ("automaton_a", "regex_a", "dfa_a")):
            dfa_a, _ = _extract_side_automaton(params, "a", alphabet_override=alpha_override, max_dfa_states=max_dfa_states)
        else:
            dfa_a, _, _, _ = _compile_automaton_input(params, alphabet_override=alpha_override, max_dfa_states=max_dfa_states)
        min_a, _, _ = hopcroft_minimize_dfa(dfa_a)
        comp_a, _, _ = hopcroft_minimize_dfa(complement_dfa(min_a))
        double_comp, _, _ = hopcroft_minimize_dfa(complement_dfa(comp_a))
        involution_ok = (
            double_comp.num_states == min_a.num_states
            and double_comp.accept_states == min_a.accept_states
            and double_comp.transitions == min_a.transitions
        )
        if not involution_ok:
            raise AutomataOracleError("Complement involution verification failed")
        return _seal_witness(
            "dfa_equivalence_and_operations",
            {
                "operation": "complement",
                "alphabet": list(min_a.alphabet),
                "minimal_dfa_a": min_a.to_dict(),
                "complement_a_minimal_dfa": comp_a.to_dict(),
                "double_complement_involution_verified": True,
            },
        )

    dfa_a, nfa_a = _extract_side_automaton(params, "a", alphabet_override=alpha_override, max_dfa_states=max_dfa_states)
    dfa_b, nfa_b = _extract_side_automaton(params, "b", alphabet_override=alpha_override, max_dfa_states=max_dfa_states)
    body = analyze_dfa_equivalence_and_ops(dfa_a, dfa_b, nfa_a=nfa_a, nfa_b=nfa_b, operation=op)
    return _seal_witness("dfa_equivalence_and_operations", body)


def _action_pumping_lemma_and_census(params: Mapping[str, Any]) -> dict[str, Any]:
    max_dfa_states = _require_int(
        params.get("max_dfa_states", MAX_DFA_STATES),
        "max_dfa_states",
        min_val=1,
        max_val=MAX_ALLOWED_DFA_STATES,
    )
    orig_dfa, nfa, ast, _ = _compile_automaton_input(params, max_dfa_states=max_dfa_states)
    min_dfa, _, _ = hopcroft_minimize_dfa(orig_dfa)

    census_lengths: list[int]
    if "census_lengths" in params and params["census_lengths"] is not None:
        raw_cl = params["census_lengths"]
        if not isinstance(raw_cl, (list, tuple)) or len(raw_cl) == 0:
            raise AutomataOracleError("Parameter 'census_lengths' must be a non-empty list of non-negative ints")
        if len(raw_cl) > MAX_CENSUS_LENGTHS_COUNT:
            raise AutomataOracleError(f"census_lengths count exceeds cap ({MAX_CENSUS_LENGTHS_COUNT})")
        census_lengths = [_require_int(x, "census_lengths[]", min_val=0, max_val=MAX_CENSUS_N) for x in raw_cl]
    else:
        max_len = _require_int(params.get("max_census_length", 10), "max_census_length", min_val=0, max_val=MAX_CENSUS_N)
        if max_len + 1 > MAX_CENSUS_LENGTHS_COUNT:
            raise AutomataOracleError(
                f"max_census_length={max_len} requests more than {MAX_CENSUS_LENGTHS_COUNT} entries; "
                "pass explicit 'census_lengths' list for sparse large lengths up to 200"
            )
        census_lengths = list(range(0, max_len + 1))

    pump_exponents: list[int]
    if "pump_exponents" in params and params["pump_exponents"] is not None:
        raw_pe = params["pump_exponents"]
        if not isinstance(raw_pe, (list, tuple)) or len(raw_pe) == 0:
            raise AutomataOracleError("Parameter 'pump_exponents' must be a non-empty list of non-negative ints")
        if len(raw_pe) > MAX_PUMP_EXPONENTS:
            raise AutomataOracleError(f"pump_exponents count exceeds cap ({MAX_PUMP_EXPONENTS})")
        pump_exponents = [_require_int(x, "pump_exponents[]", min_val=0, max_val=MAX_PUMP_K) for x in raw_pe]
    else:
        pump_exponents = [0, 1, 2, 3, 4, 5]

    body = analyze_pumping_and_structure(
        min_dfa,
        original_nfa=nfa,
        regex_ast=ast,
        census_lengths=census_lengths,
        pump_exponents=pump_exponents,
    )
    if "regex" in params and params["regex"] is not None:
        body["regex"] = params["regex"]
    return _seal_witness("pumping_lemma_and_census", body)


def _action_buchi_emptiness_and_lasso(params: Mapping[str, Any]) -> dict[str, Any]:
    if "preset" in params and params["preset"] is not None:
        if not isinstance(params["preset"], str):
            raise AutomataOracleError("Parameter 'preset' must be a string")
        b_spec: Any = get_buchi_preset(params["preset"])
    elif "buchi" in params and params["buchi"] is not None:
        b_spec = params["buchi"]
    elif "states" in params and "transitions" in params:
        b_spec = params
    else:
        raise AutomataOracleError("Action 'buchi_emptiness_and_lasso' requires 'buchi' dict or 'preset' name")

    buchi = parse_buchi_automaton(b_spec)
    body = check_buchi_emptiness_and_extract_lasso(buchi)
    return _seal_witness("buchi_emptiness_and_lasso", body)


def _action_buchi_intersection(params: Mapping[str, Any]) -> dict[str, Any]:
    if "buchi_a" not in params or params["buchi_a"] is None:
        raise AutomataOracleError("Action 'buchi_intersection' requires 'buchi_a'")
    if "buchi_b" not in params or params["buchi_b"] is None:
        raise AutomataOracleError("Action 'buchi_intersection' requires 'buchi_b'")
    max_states = _require_int(
        params.get("max_product_states", MAX_BUCHI_PRODUCT_STATES),
        "max_product_states",
        min_val=1,
        max_val=MAX_BUCHI_PRODUCT_STATES,
    )
    ba = parse_buchi_automaton(params["buchi_a"])
    bb = parse_buchi_automaton(params["buchi_b"])
    body = intersect_buchi_automata(ba, bb, max_states=max_states)
    return _seal_witness("buchi_intersection", body)


def _action_verify_automata_witness(params: Mapping[str, Any]) -> dict[str, Any]:
    cert = params.get("certificate")
    if cert is None:
        cert = params.get("witness")
    if cert is None:
        raise AutomataOracleError("Action 'verify_automata_witness' requires 'certificate' (or 'witness') dict")
    verify_len = _require_int(params.get("verify_bounded_length", 5), "verify_bounded_length", min_val=0, max_val=8)
    require_digest = _require_bool(params.get("require_digest", True), "require_digest")
    verdict = verify_automata_witness(cert, verify_bounded_length=verify_len, require_digest=require_digest)
    return _seal_witness("verify_automata_witness", verdict)


# ---------------------------------------------------------------------------
# Public Fuzzer-Safe Dispatcher (Supports `(action, payload)` AND `(dict,)`)
# ---------------------------------------------------------------------------

def _execute_action(action: str, params: Mapping[str, Any]) -> dict[str, Any]:
    if action == "regex_to_minimal_dfa":
        return _action_regex_to_minimal_dfa(params)
    if action == "myhill_nerode_witness":
        return _action_myhill_nerode_witness(params)
    if action == "dfa_equivalence_and_operations":
        return _action_dfa_equivalence_and_operations(params)
    if action == "pumping_lemma_and_census":
        return _action_pumping_lemma_and_census(params)
    if action == "buchi_emptiness_and_lasso":
        return _action_buchi_emptiness_and_lasso(params)
    if action == "buchi_intersection":
        return _action_buchi_intersection(params)
    if action == "verify_automata_witness":
        return _action_verify_automata_witness(params)
    if action == "certify_regex_automata_buchi_suite":
        cert = certify_regex_automata_buchi_oracle(out_path=None)
        return _seal_witness(
            "certify_regex_automata_buchi_suite",
            {
                "all_invariants_passed": cert["payload"]["all_invariants_passed"],
                "invariants_passed": cert["payload"]["invariants_passed"],
                "invariants_total": cert["payload"]["invariants_total"],
                "checks": cert["payload"]["checks"],
                "summary": cert["payload"]["summary"],
                "payload_sha256": cert["payload_sha256"],
                "receipt_sha256": cert["receipt_sha256"],
            },
        )
    raise AutomataOracleError(f"Unknown action {action!r}; valid actions: {list(SUPPORTED_ACTIONS)}")


def dispatch_regex_automata_minimization_myhill_nerode_and_buchi_oracle(
    action: Any,
    payload: Any = _UNSET,
) -> dict[str, Any]:
    """Fuzzer-hardened dispatcher accepting EITHER `(action: str, payload: dict)`
    OR single-argument OpenAI tool-call dict / JSON string `{'action': ..., 'params': ...}`.

    Never raises uncaught exceptions; always returns strictly finite RFC-8259 JSON dicts.
    """
    resolved_action = ""
    try:
        raw_params: Any
        if payload is _UNSET:
            # Single-argument calling convention: dict, JSON string, or bare action name
            if isinstance(action, str):
                raw_bytes = action.encode("utf-8", errors="ignore")
                if len(raw_bytes) > MAX_JSON_ARG_BYTES:
                    return _fail("", f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                stripped = action.strip()
                if stripped in VALID_ACTIONS:
                    resolved_action = stripped
                    raw_params = {}
                else:
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        return _fail("", f"Invalid JSON arguments: {exc.msg}")
                    if not isinstance(parsed, dict):
                        return _fail("", "JSON arguments must decode to a JSON object")
                    action_obj = parsed
                    raw_act = action_obj.get("action")
                    if raw_act is None:
                        raw_act = action_obj.get("mode")
                    if not isinstance(raw_act, str) or not raw_act.strip():
                        return _fail("", "Missing or invalid required string field 'action'")
                    resolved_action = raw_act.strip()
                    raw_params = _unpack_params_from_envelope(action_obj)
            elif isinstance(action, Mapping):
                raw_act = action.get("action")
                if raw_act is None:
                    raw_act = action.get("mode")
                if not isinstance(raw_act, str) or not raw_act.strip():
                    return _fail("", "Missing or invalid required string field 'action'")
                resolved_action = raw_act.strip()
                raw_params = _unpack_params_from_envelope(action)
            else:
                return _fail("", f"Expected (action, payload) or dict/JSON string, got {type(action).__name__}")
        else:
            # Two-argument calling convention: (action: str, payload: dict)
            if not isinstance(action, str) or not action.strip():
                return _fail("", f"Argument 'action' must be a non-empty string, got {type(action).__name__}")
            if len(action) > MAX_STRING_LEN:
                return _fail("", f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
            resolved_action = action.strip()
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(resolved_action, f"JSON payload exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                try:
                    parsed_p = json.loads(payload)
                except json.JSONDecodeError as exc:
                    return _fail(resolved_action, f"Invalid JSON payload: {exc.msg}")
                if not isinstance(parsed_p, dict):
                    return _fail(resolved_action, "JSON payload must decode to a JSON object")
                raw_params = parsed_p
            elif isinstance(payload, Mapping):
                raw_params = dict(payload)
            else:
                return _fail(resolved_action, f"Argument 'payload' must be a dict, got {type(payload).__name__}")

        if len(resolved_action) > MAX_STRING_LEN:
            return _fail("", f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")

        # Validate structure, nesting, types, finite floats, and byte budget BEFORE execution
        _validate_payload_structure(raw_params)
        serialized_size = len(_strict_dumps(raw_params).encode("utf-8"))
        if serialized_size > MAX_JSON_ARG_BYTES:
            return _fail(resolved_action, f"Payload JSON size ({serialized_size} bytes) exceeds cap ({MAX_JSON_ARG_BYTES})")

        return _execute_action(resolved_action, raw_params)
    except AutomataOracleError as exc:
        return _fail(resolved_action, str(exc), error_code="AUTOMATA_ORACLE_ERROR")
    except Exception as exc:
        return _fail(resolved_action, f"{type(exc).__name__}: {exc}", error_code="INTERNAL_ERROR")


def _unpack_params_from_envelope(envelope: Mapping[str, Any]) -> dict[str, Any]:
    base = {k: v for k, v in envelope.items() if k not in ("action", "mode", "params")}
    if "params" in envelope:
        rp = envelope["params"]
        if isinstance(rp, str):
            if len(rp.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                raise AutomataOracleError(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            try:
                rp = json.loads(rp)
            except json.JSONDecodeError as exc:
                raise AutomataOracleError(f"Invalid JSON in 'params': {exc.msg}") from exc
        if not isinstance(rp, Mapping):
            raise AutomataOracleError(f"'params' must be a JSON object, got {type(rp).__name__}")
        base.update(rp)
    return base


# Concise aliases
dispatch_regex_automata_buchi_oracle = dispatch_regex_automata_minimization_myhill_nerode_and_buchi_oracle
dispatch = dispatch_regex_automata_minimization_myhill_nerode_and_buchi_oracle
run_tool = dispatch_regex_automata_minimization_myhill_nerode_and_buchi_oracle
execute_tool = dispatch_regex_automata_minimization_myhill_nerode_and_buchi_oracle


# ---------------------------------------------------------------------------
# Helper: Construct Binary Divisibility-by-k DFA (and Non-Minimal Twin)
# ---------------------------------------------------------------------------

def build_mod_k_binary_dfa_spec(k: int, *, duplicate_states: bool = False) -> dict[str, Any]:
    """Construct exact DFA accepting binary representations (MSB-first, ε=0) divisible by k."""
    if not duplicate_states:
        return {
            "states": list(range(k)),
            "alphabet": ["0", "1"],
            "start": 0,
            "accept_states": [0],
            "transitions": {
                str(r): {"0": (2 * r) % k, "1": (2 * r + 1) % k}
                for r in range(k)
            },
        }
    # Deliberately non-minimal 2k-state DFA with two identical copies (layer 0 & layer 1)
    # alternating between copies so Hopcroft must collapse 2k -> k states!
    trans: dict[str, dict[str, int]] = {}
    for layer in (0, 1):
        nxt_layer = 1 - layer
        for r in range(k):
            s_id = layer * k + r
            trans[str(s_id)] = {
                "0": nxt_layer * k + ((2 * r) % k),
                "1": nxt_layer * k + ((2 * r + 1) % k),
            }
    return {
        "states": list(range(2 * k)),
        "alphabet": ["0", "1"],
        "start": 0,
        "accept_states": [0, k],
        "transitions": trans,
    }


# ---------------------------------------------------------------------------
# 16-Invariant Certification Suite (`--certify`)
# ---------------------------------------------------------------------------

def certify_regex_automata_buchi_oracle(
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run all 16 independent mathematical invariants and optionally write SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV-01: Thompson NFA -> Subset DFA -> Hopcroft Minimal DFA parity on (a|b)*abb
    r_abb = dispatch("regex_to_minimal_dfa", {"regex": "(a|b)*abb", "verify_bounded_length": 8})
    inv01 = (
        r_abb["ok"] is True
        and r_abb["minimal_dfa_state_count"] == 4
        and r_abb["bounded_equivalence_verification"]["all_matched"] is True
        and r_abb["bounded_equivalence_verification"]["words_tested"] == 511
        and r_abb["bounded_equivalence_verification"]["max_length_exhaustively_checked"] == 8
    )
    checks["inv01_thompson_nfa_subset_dfa_hopcroft_parity_abb"] = inv01
    summary["abb_nfa_states"] = r_abb.get("thompson_nfa_state_count")
    summary["abb_subset_dfa_states"] = r_abb.get("subset_dfa_state_count")
    summary["abb_minimal_dfa_states"] = r_abb.get("minimal_dfa_state_count")
    summary["abb_exhaustive_words_verified"] = r_abb.get("bounded_equivalence_verification", {}).get("words_tested")

    # INV-02: Myhill-Nerode pairwise distinguishing witnesses on (a|b)*abb (6 pairs)
    mn_abb = r_abb.get("myhill_nerode") or {}
    inv02 = (
        inv01
        and mn_abb.get("myhill_nerode_index") == 4
        and mn_abb.get("total_distinct_pairs") == 6
        and mn_abb.get("all_pairs_distinguished") is True
        and mn_abb.get("maximally_minimal_proven") is True
        and mn_abb.get("verification_stats", {}).get("nfa_checks_verified", 0) == 16  # 4 access + 6*2 pairs
        and len(mn_abb.get("distinguishing_witnesses", [])) == 6
    )
    checks["inv02_myhill_nerode_pairwise_witnesses_abb"] = inv02
    summary["abb_myhill_nerode_pairs"] = mn_abb.get("total_distinct_pairs")

    # INV-03: Myhill-Nerode & Hopcroft minimization on duplicated 2k -> k mod-k binary divisibility DFAs (k=3,5,7)
    inv03 = True
    mod_k_pairs: dict[str, int] = {}
    for k_mod in (3, 5, 7):
        dup_spec = build_mod_k_binary_dfa_spec(k_mod, duplicate_states=True)
        rm = dispatch("myhill_nerode_witness", {"dfa": dup_spec})
        if not rm["ok"] or rm["input_dfa_state_count"] != 2 * k_mod or rm["minimal_dfa_state_count"] != k_mod:
            inv03 = False
            break
        mn_m = rm["myhill_nerode"]
        expected_p = k_mod * (k_mod - 1) // 2
        if not mn_m["all_pairs_distinguished"] or mn_m["total_distinct_pairs"] != expected_p:
            inv03 = False
            break
        mod_k_pairs[f"mod_{k_mod}"] = expected_p
        # Independently verify divisibility on integers 0..127
        min_d = parse_explicit_dfa(rm["minimal_dfa"])
        for val in range(128):
            bits = bin(val)[2:]
            acc, _ = simulate_dfa(min_d, bits)
            if acc != (val % k_mod == 0):
                inv03 = False
                break
    checks["inv03_myhill_nerode_mod_k_binary_divisibility_exact_k_states"] = inv03
    summary["mod_k_verified_pairs"] = mod_k_pairs

    # INV-04: Kleene algebra equivalences & bit-for-bit canonical minimal DFA isomorphism
    kleene_pairs = [
        ("(a|b)*", "(a*b*)*"),
        ("((a*)*)*", "a*"),
        ("a+", "aa*"),
        ("(a?b?)*", "(a|b)*"),
        ("a(ba)*", "(ab)*a"),
        ("(a|b)*abb", "(a*b*)*abb"),
    ]
    inv04 = True
    for ra, rb in kleene_pairs:
        req = dispatch("dfa_equivalence_and_operations", {"regex_a": ra, "regex_b": rb, "operation": "equivalence"})
        if (
            not req["ok"]
            or req["equivalent"] is not True
            or req["canonical_minimal_dfas_identical"] is not True
            or req["shortest_counterexample"] is not None
            or req["language_relation"] != "EQUAL"
        ):
            inv04 = False
            break
    checks["inv04_regex_kleene_algebra_equivalences_canonical_isomorphism"] = inv04
    summary["kleene_identities_proved"] = len(kleene_pairs)

    # INV-05: Non-equivalence & strict inclusion exact shortest counterexamples
    r_diff1 = dispatch("dfa_equivalence_and_operations", {"regex_a": "(a|b)*abb", "regex_b": "(a|b)*aba"})
    r_sub1 = dispatch("dfa_equivalence_and_operations", {"regex_a": "a*b*", "regex_b": "(a|b)*"})
    r_sub2 = dispatch("dfa_equivalence_and_operations", {"regex_a": "a+", "regex_b": "a*"})
    inv05 = (
        r_diff1["ok"] and r_diff1["equivalent"] is False
        and r_diff1["shortest_counterexample"]["length"] == 3
        and r_diff1["shortest_counterexample"]["verified"] is True
        and r_sub1["ok"] and r_sub1["a_subset_b"] is True and r_sub1["b_subset_a"] is False
        and r_sub1["language_relation"] == "STRICT_SUBSET"
        and r_sub1["witness_b_minus_a"]["word"] == "ba"
        and r_sub2["ok"] and r_sub2["a_subset_b"] is True and r_sub2["b_subset_a"] is False
        and r_sub2["witness_b_minus_a"]["word"] == ""
    )
    checks["inv05_non_equivalence_and_inclusion_shortest_counterexamples"] = inv05

    # INV-06: Boolean closure — complement involution, De Morgan laws, intersection minimal DFA
    r_bool = dispatch("dfa_equivalence_and_operations", {
        "regex_a": "(a|b)*a(a|b)*",
        "regex_b": "(a|b)*b(a|b)*",
        "operation": "all",
    })
    r_comp_union = dispatch("dfa_equivalence_and_operations", {
        "dfa": r_bool["union_minimal_dfa"],
        "operation": "complement",
    })
    r_inter_comps = dispatch("dfa_equivalence_and_operations", {
        "dfa_a": r_bool["complement_a_minimal_dfa"],
        "dfa_b": r_bool["complement_b_minimal_dfa"],
        "operation": "intersection",
    })
    r_demorgan = dispatch("dfa_equivalence_and_operations", {
        "dfa_a": r_comp_union["complement_a_minimal_dfa"],
        "dfa_b": r_inter_comps["intersection_minimal_dfa"],
        "operation": "equivalence",
    })
    inv06 = (
        r_bool["ok"]
        and r_bool["intersection_minimal_dfa"]["num_states"] == 4
        and r_comp_union["ok"] and r_comp_union["double_complement_involution_verified"] is True
        and r_inter_comps["ok"]
        and r_demorgan["ok"] and r_demorgan["equivalent"] is True
    )
    checks["inv06_boolean_closure_de_morgan_and_complement_involution"] = inv06

    # INV-07: Pumping Lemma infinite witness & finite exact cardinality / empty language
    r_p_inf = dispatch("pumping_lemma_and_census", {"regex": "(a|b)*abb"})
    r_p_fin = dispatch("pumping_lemma_and_census", {"regex": "(a|b)(a|b)?(a|b)?"})
    r_p_emp = dispatch("pumping_lemma_and_census", {"regex": _EMPTY_CHAR, "alphabet": ["a", "b"]})
    pw_inf = r_p_inf.get("pumping_lemma_witness") or {}
    inv07 = (
        r_p_inf["ok"] and r_p_inf["is_infinite"] is True and r_p_inf["shortest_accepted_word"] == "abb"
        and pw_inf.get("satisfies_v_nonempty") is True
        and pw_inf.get("satisfies_uv_le_p") is True
        and pw_inf.get("all_pumped_verified") is True
        and len(pw_inf.get("pumped_words", [])) == 6
        and r_p_fin["ok"] and r_p_fin["is_finite"] is True
        and r_p_fin["finite_language_summary"]["exact_cardinality"] == 14
        and r_p_fin["finite_language_summary"]["longest_word_length"] == 3
        and r_p_fin["star_height"]["value"] == 0
        and r_p_emp["ok"] and r_p_emp["is_empty"] is True and r_p_emp["is_finite"] is True
        and r_p_emp["finite_language_summary"]["exact_cardinality"] == 0
    )
    checks["inv07_pumping_lemma_infinite_witness_and_finite_cardinality"] = inv07

    # INV-08: Exact transition-matrix language census (Fibonacci language + mod-3 binary exact formula)
    fib_lens = list(range(0, 21)) + [50, 100]
    r_fib = dispatch("pumping_lemma_and_census", {"regex": "(a|ba)*b?", "census_lengths": fib_lens})
    # Exact Fibonacci: F_0=0, F_1=1, F_2=1, F_3=2, ... -> no consecutive 'b's of length n has count F_{n+2}
    fibs = [0, 1]
    for _ in range(105):
        fibs.append(fibs[-1] + fibs[-2])
    fib_counts = r_fib.get("language_census", {}).get("counts_by_length", {})
    fib_ok = r_fib["ok"] and all(fib_counts.get(str(n)) == fibs[n + 2] for n in fib_lens)

    m3_lens = list(range(0, 31)) + [64, 100]
    r_m3 = dispatch("pumping_lemma_and_census", {
        "dfa": build_mod_k_binary_dfa_spec(3),
        "census_lengths": m3_lens,
    })
    m3_counts = r_m3.get("language_census", {}).get("counts_by_length", {})
    # Exact spectral closed form of e_0^T M^n e_0 (eigenvalues 2, 1, -1):
    # c(n) = (2 * 2^n + 3 + (-1)^n) // 6 == (2^n + 2) // 3 == floor((2^n - 1) / 3) + 1
    m3_ok = r_m3["ok"] and all(
        m3_counts.get(str(n)) == (2 * (2**n) + 3 + ((-1) ** n)) // 6
        for n in m3_lens
    )
    inv08 = fib_ok and m3_ok
    checks["inv08_transition_matrix_language_census_exact_fibonacci_and_mod3"] = inv08
    summary["fibonacci_census_n100_digits"] = len(str(fib_counts.get("100", 0)))

    # INV-09: Brzozowski quotient count & exact star-height (finite=0, abb=1, even-1s=2, mod-3=2 McNaughton)
    even_ones_dfa = {
        "states": [0, 1],
        "alphabet": ["0", "1"],
        "start": 0,
        "accept_states": [0],
        "transitions": {"0": {"0": 0, "1": 1}, "1": {"0": 1, "1": 0}},
    }
    r_even = dispatch("pumping_lemma_and_census", {"dfa": even_ones_dfa})
    inv09 = (
        r_p_fin["brzozowski_quotient_count"] == r_p_fin["minimal_dfa"]["num_states"]
        and r_p_fin["star_height"]["exact"] is True and r_p_fin["star_height"]["value"] == 0
        and r_p_inf["brzozowski_quotient_count"] == 4
        and r_p_inf["star_height"]["exact"] is True and r_p_inf["star_height"]["value"] == 1
        and r_even["ok"] and r_even["star_height"]["exact"] is True
        and r_even["star_height"]["value"] == 2
        and r_even["star_height"]["is_pure_group_automaton"] is True
        and r_m3["star_height"]["exact"] is True and r_m3["star_height"]["value"] == 2
        and r_m3["star_height"]["is_pure_group_automaton"] is True
    )
    checks["inv09_brzozowski_quotients_and_star_height_mcnaughton"] = inv09

    # INV-10: Büchi non-empty iterative Tarjan SCC & independently verified accepting lasso
    r_gf_a = dispatch("buchi_emptiness_and_lasso", {"preset": "gf_a"})
    r_fg_a = dispatch("buchi_emptiness_and_lasso", {"preset": "fg_a"})
    r_ab_inf = dispatch("buchi_emptiness_and_lasso", {"preset": "infinitely_often_ab"})
    inv10 = (
        r_gf_a["ok"] and r_gf_a["is_empty"] is False and r_gf_a["lasso_verification"]["valid"] is True
        and r_fg_a["ok"] and r_fg_a["is_empty"] is False and r_fg_a["lasso_verification"]["valid"] is True
        and r_ab_inf["ok"] and r_ab_inf["is_empty"] is False and r_ab_inf["lasso_verification"]["valid"] is True
    )
    checks["inv10_buchi_nonempty_tarjan_scc_and_verified_accepting_lasso"] = inv10
    summary["buchi_infinitely_often_ab_lasso"] = r_ab_inf.get("lasso", {}).get("omega_word_notation")

    # INV-11: Büchi emptiness detection & SCC proof (trivial accepting SCC + unreachable accepting cycle)
    r_emp1 = dispatch("buchi_emptiness_and_lasso", {"preset": "empty_no_cycle_accept"})
    r_emp2 = dispatch("buchi_emptiness_and_lasso", {"preset": "empty_unreachable_accept"})
    inv11 = (
        r_emp1["ok"] and r_emp1["is_empty"] is True and r_emp1["lasso"] is None
        and r_emp1["emptiness_proof"]["verified"] is True
        and r_emp2["ok"] and r_emp2["is_empty"] is True and r_emp2["lasso"] is None
        and r_emp2["emptiness_proof"]["verified"] is True
    )
    checks["inv11_buchi_emptiness_detection_and_scc_proof"] = inv11

    # INV-12: Büchi 2-track Choueka synchronous product intersection (GF(a) ∩ GF(b) != ∅; FG(a) ∩ GF(b) == ∅)
    r_bi_nonempty = dispatch("buchi_intersection", {"buchi_a": "gf_a", "buchi_b": "gf_b"})
    r_bi_empty = dispatch("buchi_intersection", {"buchi_a": "fg_a", "buchi_b": "gf_b"})
    inv12 = (
        r_bi_nonempty["ok"] and r_bi_nonempty["is_empty"] is False
        and r_bi_nonempty["verifications"]["product"]["valid"] is True
        and r_bi_nonempty["verifications"]["projected_a"]["valid"] is True
        and r_bi_nonempty["verifications"]["projected_b"]["valid"] is True
        and "a" in r_bi_nonempty["lasso"]["cycle_word"]
        and "b" in r_bi_nonempty["lasso"]["cycle_word"]
        and r_bi_empty["ok"] and r_bi_empty["is_empty"] is True
        and r_bi_empty["lasso"] is None
    )
    checks["inv12_buchi_synchronous_product_intersection_2track_exact"] = inv12
    summary["buchi_gf_a_and_gf_b_lasso"] = r_bi_nonempty.get("lasso", {}).get("omega_word_notation")

    # INV-13: ReDoS immunity — nested stars ((((a*)*)*)*)b linear DFA & 500-char non-matching input
    t_redos0 = time.perf_counter()
    r_redos = dispatch("regex_to_minimal_dfa", {
        "regex": "((((a*)*)*)*)b",
        "test_words": ["a" * 500 + "a", "a" * 500 + "b", "b"],
    })
    redos_ms = (time.perf_counter() - t_redos0) * 1000.0
    tw_res = r_redos.get("test_word_results", [])
    inv13 = (
        r_redos["ok"] is True
        and r_redos["minimal_dfa_state_count"] == 3
        and len(tw_res) == 3
        and tw_res[0]["accepted"] is False
        and tw_res[1]["accepted"] is True
        and tw_res[2]["accepted"] is True
        and redos_ms < 500.0
    )
    checks["inv13_redos_immunity_nested_stars_linear_dfa"] = inv13
    summary["redos_nested_star_500char_ms"] = round(redos_ms, 3)

    # INV-14: Independent witness verifier (`verify_automata_witness`) & 5-vector tamper rejection
    valid_certs = [r_abb, r_diff1, r_fib, r_gf_a, r_emp1, r_bi_nonempty]
    all_valid_ok = all(verify_automata_witness(c)["valid"] is True for c in valid_certs)

    # Tamper 1: mutate payload field without re-signing -> SHA-256 rejection
    t1 = copy.deepcopy(r_abb)
    t1["minimal_dfa_state_count"] = 99
    v1 = verify_automata_witness(t1)

    # Tamper 2: semantic forgery — wrong distinguishing suffix (even with require_digest=False!)
    t2 = copy.deepcopy(r_abb)
    t2["myhill_nerode"]["distinguishing_witnesses"][0]["suffix"] = ""
    if t2["myhill_nerode"]["distinguishing_witnesses"][0]["p_accepts"] != t2["myhill_nerode"]["distinguishing_witnesses"][0]["q_accepts"]:
        # Pick a pair with non-empty suffix to corrupt
        for item in t2["myhill_nerode"]["distinguishing_witnesses"]:
            if item["suffix_length"] > 0:
                item["suffix"] = ""
                break
    v2 = verify_automata_witness(t2, require_digest=False)

    # Tamper 3: semantic forgery — corrupt census count
    t3 = copy.deepcopy(r_fib)
    t3["language_census"]["counts_by_length"]["10"] = 999999
    v3 = verify_automata_witness(t3, require_digest=False)

    # Tamper 4: semantic forgery — corrupt Büchi lasso cycle to non-accepting self-loop
    t4 = copy.deepcopy(r_gf_a)
    t4["lasso"] = {
        "stem_word": "",
        "cycle_word": "b",
        "stem_states": ["q0"],
        "cycle_states": ["q0", "q0"],
    }
    v4 = verify_automata_witness(t4, require_digest=False)

    # Tamper 5: semantic forgery — corrupt equivalence counterexample to non-separating word
    t5 = copy.deepcopy(r_diff1)
    t5["shortest_counterexample"]["word"] = "aaa"
    v5 = verify_automata_witness(t5, require_digest=False)

    inv14 = (
        all_valid_ok
        and (v1["valid"] is False and v1["sha256_valid"] is False)
        and (v2["valid"] is False and v2["semantic_valid"] is False)
        and (v3["valid"] is False and v3["semantic_valid"] is False)
        and (v4["valid"] is False and v4["semantic_valid"] is False)
        and (v5["valid"] is False and v5["semantic_valid"] is False)
    )
    checks["inv14_independent_witness_verifier_and_tamper_rejection"] = inv14

    # INV-15: Adversarial fuzzer inputs — malformed regexes, deep nesting, blowup cap, NaN/Inf, wrong types
    adversarial_calls = [
        ("regex_to_minimal_dfa", {"regex": "(a|b"}),
        ("regex_to_minimal_dfa", {"regex": "a)"}),
        ("regex_to_minimal_dfa", {"regex": "*a"}),
        ("regex_to_minimal_dfa", {"regex": "a**"}),
        ("regex_to_minimal_dfa", {"regex": "a\\"}),
        ("regex_to_minimal_dfa", {"regex": "(" * 60 + "a*" + ")" * 60}),
        ("regex_to_minimal_dfa", {"regex": "(a|b)*a" + "(a|b)" * 12, "max_dfa_states": 128}),
        ("myhill_nerode_witness", {"dfa": {"states": [0], "alphabet": ["a"], "start": 99, "accept_states": [], "transitions": {}}}),
        ("buchi_emptiness_and_lasso", {"buchi": {"states": ["q0"], "alphabet": ["a"], "start_states": ["q0"], "accept_states": ["q0"], "transitions": [["q0", "z", "q0"]]}}),
        ("regex_to_minimal_dfa", {"regex": "a", "bad_float": float("nan")}),
        ("regex_to_minimal_dfa", {"regex": "a", "bad_float": float("inf")}),
        ("nonexistent_action", {}),
    ]
    inv15 = True
    for act, pl in adversarial_calls:
        res = dispatch(act, pl)
        if res.get("ok") is not False or not isinstance(res.get("error"), str):
            inv15 = False
            break
        # Verify strict finite JSON output
        _strict_dumps(res)
    # Wrong top-level types
    for bad in (None, 123, [1, 2], "{invalid json"):
        res_bad = dispatch(bad)
        if res_bad.get("ok") is not False:
            inv15 = False
            break
    checks["inv15_adversarial_fuzzer_caps_malformed_inputs_and_finite_json"] = inv15

    # INV-16: Schema, dual dispatcher aliases/signatures, SHA-256 determinism & Owner-Sovereign contract
    d1 = dispatch_regex_automata_minimization_myhill_nerode_and_buchi_oracle("regex_to_minimal_dfa", {"regex": "(a|b)*abb"})
    d2 = dispatch_regex_automata_buchi_oracle({"action": "regex_to_minimal_dfa", "params": {"regex": "(a|b)*abb"}})
    schema = get_openai_tool_schema()
    inv16 = (
        d1["ok"] is True and d2["ok"] is True
        and d1["witness_sha256"] == d2["witness_sha256"]
        and d1["base_weight_mutation"] == 0.0
        and d1["owner_sovereign"]["owner_sovereign_mode"] is True
        and schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(SUPPORTED_ACTIONS)
    )
    checks["inv16_schema_dispatch_determinism_sha256_and_owner_sovereign"] = inv16

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    passed_count = sum(1 for v in checks.values() if v)
    total_count = len(checks)
    all_passed = passed_count == total_count
    summary["elapsed_ms"] = elapsed_ms
    summary["base_weight_mutation"] = 0.0

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_receipt(payload)

    if out_path is not None:
        p = Path(out_path)
        if not p.is_absolute():
            p = LAB_ROOT / p
        p = _validate_safe_out_path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_regex_automata_buchi_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-53A Tool #155: Exact Regex -> Thompson NFA -> Subset DFA -> Hopcroft "
            "Minimization, Myhill-Nerode Witness, Pumping/Census & ω-Regular Büchi Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 16-invariant certification suite.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic certification demo without disk writes.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_regex_automata_buchi_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_regex_automata_buchi_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_regex_automata_buchi_oracle(out_path=out_p)
        verdict = verify_regex_automata_buchi_receipt(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
            "tool_number": cert["tool_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(out_summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "REGEX_AUTOMATA_BUCHI_ORACLE_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "AutomataOracleError",
    "RegexNode",
    "EpsilonNFA",
    "CompleteDFA",
    "BuchiAutomaton",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "parse_regex",
    "compute_syntactic_star_height",
    "build_thompson_nfa",
    "compute_eps_closures",
    "simulate_nfa",
    "simulate_dfa",
    "simulate_dfa_from_state",
    "subset_construction_nfa_to_dfa",
    "restrict_dfa_to_reachable",
    "hopcroft_minimize_dfa",
    "parse_explicit_dfa",
    "complete_dfa_over_alphabet",
    "compute_access_strings",
    "compute_myhill_nerode_witnesses",
    "build_product_dfa",
    "complement_dfa",
    "find_shortest_accepted_word",
    "analyze_dfa_equivalence_and_ops",
    "iterative_tarjan_scc",
    "build_transition_matrix",
    "compute_exact_language_census",
    "analyze_pumping_and_structure",
    "get_buchi_preset",
    "parse_buchi_automaton",
    "verify_buchi_lasso",
    "check_buchi_emptiness_and_extract_lasso",
    "intersect_buchi_automata",
    "verify_automata_witness",
    "verify_regex_automata_buchi_receipt",
    "build_mod_k_binary_dfa_spec",
    "dispatch_regex_automata_minimization_myhill_nerode_and_buchi_oracle",
    "dispatch_regex_automata_buchi_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_regex_automata_buchi_oracle",
    "certify_oracle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
