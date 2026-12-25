#!/usr/bin/env python3
"""Tool #37: Neuro-Symbolic Lean 4 / Z3 Theorem Prover, 2-Round Compiler Self-Correction
& Recursive `sorry` Subgoal Orchestrator.

100% pure Python stdlib (zero third-party runtime dependencies, zero `shell=True`,
zero `eval`/`exec`/`compile`/`__import__`).

Implements the 2025-2026 Lean 4 neuro-symbolic proving architecture:
  - `Goedel-Prover-V2` (arXiv:2508.03613): whole-proof generation + 2-round compiler
    diagnostic self-correction (`GoedelProverLoop`, `max_repair_rounds=2`).
  - `DeepSeek-Prover-V2` (arXiv:2504.21801): recursive `sorry` subgoal decomposition
    (`extract_sorry_subgoals`, `reassemble_subgoal_proofs`, `prove_with_subgoal_decomposition`,
    bounded `max_depth=2`) with prior-hypothesis propagation and mandatory final
    whole-theorem verification.
  - `Kimina Lean Server` (arXiv:2504.21230): stdlib HTTP `/api/check` client
    (`KiminaLeanServerClient`) + local `lean --stdin` / `lake env lean --stdin`
    subprocess verifier (`LocalLeanSubprocessVerifier`) + built-in deterministic
    mathematical proof checker & mock Lean 4 compiler (`DeterministicLean4MockCompiler`).
  - `Lean-SMT` (arXiv:2505.15796): zero-token Pass 0 symbolic hammer cascade
    (`PASS0_SYMBOLIC_TACTICS`: `omega`, `linarith`, `nlinarith`, `ring`, `norm_num`,
    `positivity`, `field_simp`, `aesop`, `simp_all`, `smt`).
  - Zero-Trust Anti-Cheat Proof Auditor (`audit_lean4_proof_integrity`): catches
    `sorry`, `sorryAx`, `admit`, `axiom`, `unsafe`, `native_decide` (unless opted in),
    `implemented_by`, `debug.skipKernelTC`, macro/notation hijacking, and silent
    theorem-statement tampering (`theorem_statement_tampered`), while properly ignoring
    tokens inside Lean 4 `--` line comments and nested `/- ... -/` block comments.
  - Tamper-Evident SHA-256 Proof Certificates (`seal_proof_certificate`,
    `verify_proof_certificate`).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants, Defaults & OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

PROVER_ENGINE_VERSION = "1.0.0"
CERTIFICATE_SCHEMA_VERSION = "exocore.lean4_proof_certificate.v1"

PASS0_SYMBOLIC_TACTICS: tuple[str, ...] = (
    "omega",
    "linarith",
    "nlinarith",
    "ring",
    "norm_num",
    "positivity",
    "field_simp",
    "aesop",
    "simp_all",
    "smt",
)

DEFAULT_MAX_REPAIR_ROUNDS = 2
DEFAULT_MAX_SUBGOAL_DEPTH = 2
DEFAULT_VERIFIER_TIMEOUT_SEC = 30.0
DEFAULT_LLM_TIMEOUT_SEC = 90.0
DEFAULT_KIMINA_URL = "http://127.0.0.1:8000"
DEFAULT_PROVER_API_URL = "http://127.0.0.1:18791"

_MAX_FM_VARS = 14
_MAX_FM_CONSTRAINTS = 384
_MAX_POLY_EXPONENT = 12
_MAX_EXPR_DEPTH = 48
_MAX_TACTIC_STEPS = 256
_MAX_PROP_ATOMS = 8

LEAN4_PROVER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "lean4_neurosymbolic_prover",
        "description": (
            "Neuro-Symbolic Lean 4 / Z3 Theorem Prover, 2-Round Compiler Self-Correction "
            "(Goedel-Prover-V2) & Recursive `sorry` Subgoal Orchestrator (DeepSeek-Prover-V2) "
            "with Zero-Trust Anti-Cheat Auditing, Kimina Lean Server `/api/check` client, "
            "Pass 0 Symbolic Hammer Cascade (omega/linarith/nlinarith/ring/norm_num/positivity/"
            "field_simp/aesop/simp_all/smt), and Tamper-Evident SHA-256 Proof Certificates. "
            "Modes: `audit_integrity`, `parse_diagnostics`, `pass0_symbolic`, "
            "`prove_goedel_loop`, `prove_subgoals`, `extract_subgoals`, "
            "`reassemble_subgoals`, `verify_certificate`, `detect_environment`, `check_proof`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "audit_integrity",
                        "parse_diagnostics",
                        "pass0_symbolic",
                        "prove_goedel_loop",
                        "prove_subgoals",
                        "extract_subgoals",
                        "reassemble_subgoals",
                        "verify_certificate",
                        "detect_environment",
                        "check_proof",
                    ],
                    "description": "Lean 4 neuro-symbolic prover operation mode.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific parameters.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# JSON & Hashing Utilities
# ---------------------------------------------------------------------------


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert dataclasses, Fractions, tuples, sets, and Paths into JSON-safe types."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_to_json_safe(v) for v in sorted(obj, key=str)]
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def _canonical_json(payload: Any) -> str:
    return json.dumps(_to_json_safe(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(payload: Any) -> str:
    return _sha256_text(_canonical_json(payload))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 1. Lean 4 Comment/String Lexer, Declaration Extractor & Header Normalizer
# ---------------------------------------------------------------------------


def strip_lean4_comments_and_strings(
    code: str,
    *,
    mask_strings: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Strip Lean 4 `--` line comments, nested `/- ... -/` block comments, and optionally string interiors.

    Preserves exact string length and every newline (`\\n`) so line/column indices
    match the original source 1-to-1.
    """
    n = len(code)
    out: list[str] = []
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False
    unclosed_string = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append(" ")
                out.append(" ")
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                out.append(" ")
                out.append(" ")
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                if mask_strings:
                    out.append(" ")
                    out.append("\n" if nxt == "\n" else " ")
                else:
                    out.append(ch)
                    out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append('"')
                i += 1
                continue
            if mask_strings:
                out.append("\n" if ch == "\n" else " ")
            else:
                out.append(ch)
            i += 1
            continue

        # Normal code state
        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append(" ")
            out.append(" ")
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append(" ")
            out.append(" ")
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append('"')
            i += 1
            continue

        out.append(ch)
        i += 1

    if in_string:
        unclosed_string = True

    meta = {
        "unclosed_block_comment": block_depth > 0,
        "unclosed_block_depth": block_depth,
        "unclosed_string": unclosed_string,
    }
    return "".join(out), meta


def _offset_to_line_col(text: str, offset: int) -> tuple[int, int]:
    """Return 1-based line and 0-based column for character offset."""
    line = text.count("\n", 0, offset) + 1
    last_nl = text.rfind("\n", 0, offset)
    col = offset if last_nl == -1 else offset - last_nl - 1
    return line, col


# Canonical Lean 4 token regex & built-in operator aliases
_LEAN_TOKEN_RE = re.compile(
    r"(:=|<=|>=|->|<->|!=|/\\|\\/|∀|∃|→|↔|≤|≥|≠|∧|∨|¬|⊢|←|"
    r"[A-Za-z_ℕℤℝℚ][A-Za-z0-9_'.]*|[0-9]+(?:\.[0-9]+)?|[^\s])"
)

_LEAN_OP_ALIASES: dict[str, str] = {
    "<=": "≤",
    ">=": "≥",
    "->": "→",
    "<->": "↔",
    "!=": "≠",
    "/\\": "∧",
    "\\/": "∨",
    "forall": "∀",
    "exists": "∃",
}

_DECL_START_RE = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|local|scoped|unsafe)\s+)*"
    r"(theorem|lemma|example|def|abbrev|axiom)\b"
)


@dataclass(frozen=True)
class Lean4Declaration:
    """Parsed top-level Lean 4 declaration header and body boundaries."""

    keyword: str
    name: str
    binders: str
    goal_type: str
    raw_header: str
    canonical_signature: str
    start_offset: int
    header_end_offset: int
    body_start_offset: int
    body_end_offset: int
    start_line: int
    uses_by: bool
    proof_body: str


def _canonicalize_tokens(text: str) -> str:
    tokens = _LEAN_TOKEN_RE.findall(text)
    normalized = [_LEAN_OP_ALIASES.get(tok, tok) for tok in tokens]
    return " ".join(normalized)


def _split_binders_and_type(sig_tail: str) -> tuple[str, str]:
    """Split `<binders> : <goal_type>` at the first depth-0 colon `:` (not `:=`)."""
    depth = 0
    n = len(sig_tail)
    i = 0
    while i < n:
        ch = sig_tail[i]
        if ch in "([{⦃⟨":
            depth += 1
        elif ch in ")]}⦄⟩":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            nxt = sig_tail[i + 1] if i + 1 < n else ""
            if nxt != "=":
                return sig_tail[:i].strip(), sig_tail[i + 1 :].strip()
        i += 1
    return "", sig_tail.strip()


def extract_lean4_declarations(code: str) -> list[Lean4Declaration]:
    """Extract all top-level theorem/lemma/example/def/abbrev/axiom declarations from Lean 4 source."""
    stripped, _ = strip_lean4_comments_and_strings(code, mask_strings=True)
    matches = list(_DECL_START_RE.finditer(stripped))
    decls: list[Lean4Declaration] = []

    for idx, m in enumerate(matches):
        keyword = m.group(1)
        decl_start = m.start()
        next_decl_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(code)
        pos = m.end()

        # Skip whitespace after keyword
        while pos < next_decl_start and stripped[pos].isspace():
            pos += 1

        # Extract declaration name (examples have no name)
        if keyword == "example":
            name = ""
        else:
            name_m = re.match(r"[A-Za-z_][A-Za-z0-9_'.]*", stripped[pos:next_decl_start])
            name = name_m.group(0) if name_m else ""
            pos += len(name)

        # Scan for top-level `:=` (or pattern-matching `\n | ` after top-level `:`)
        depth = 0
        seen_top_colon = False
        header_end = next_decl_start
        body_start = next_decl_start
        uses_by = False

        i = pos
        while i < next_decl_start:
            ch = stripped[i]
            nxt = stripped[i + 1] if i + 1 < next_decl_start else ""
            if ch in "([{⦃⟨":
                depth += 1
                i += 1
                continue
            if ch in ")]}⦄⟩":
                depth = max(0, depth - 1)
                i += 1
                continue
            if depth == 0 and ch == ":" and nxt == "=":
                header_end = i
                after_assign = i + 2
                # Check for `by` tactic block start
                by_m = re.match(r"[ \t\r\n]*by\b", stripped[after_assign:next_decl_start])
                if by_m:
                    uses_by = True
                    body_start = after_assign + by_m.end()
                else:
                    body_start = after_assign
                break
            if depth == 0 and ch == ":" and nxt != "=":
                seen_top_colon = True
            if depth == 0 and seen_top_colon and ch == "\n":
                # Check for equation-compiler pattern match `| ... =>`
                pm = re.match(r"[ \t]*\|", stripped[i + 1 : next_decl_start])
                if pm:
                    header_end = i
                    body_start = i + 1
                    break
            i += 1

        sig_tail_stripped = stripped[pos:header_end].strip()
        sig_tail_raw = code[pos:header_end].strip()
        binders_stripped, goal_type_stripped = _split_binders_and_type(sig_tail_stripped)
        binders_raw, goal_type_raw = _split_binders_and_type(sig_tail_raw)

        # Preserve raw comments-stripped text for canonicalization
        canon_kind = "theorem" if keyword in ("theorem", "lemma") else keyword
        canon_binders = _canonicalize_tokens(binders_stripped)
        canon_goal = _canonicalize_tokens(goal_type_stripped)
        canonical_sig = (
            f"{canon_kind} {name} {canon_binders} : {canon_goal}".strip()
            if name
            else f"{canon_kind} {canon_binders} : {canon_goal}".strip()
        )
        canonical_sig = re.sub(r"\s+", " ", canonical_sig)

        start_line, _ = _offset_to_line_col(code, decl_start)
        raw_header = code[decl_start:header_end].strip()
        proof_body = code[body_start:next_decl_start]

        decls.append(
            Lean4Declaration(
                keyword=keyword,
                name=name,
                binders=binders_raw if binders_raw else binders_stripped,
                goal_type=goal_type_raw if goal_type_raw else goal_type_stripped,
                raw_header=raw_header,
                canonical_signature=canonical_sig,
                start_offset=decl_start,
                header_end_offset=header_end,
                body_start_offset=body_start,
                body_end_offset=next_decl_start,
                start_line=start_line,
                uses_by=uses_by,
                proof_body=proof_body,
            )
        )

    return decls


def canonicalize_lean4_header(statement_or_code: str) -> dict[str, Any]:
    """Extract and canonicalize the primary theorem/lemma/example header from Lean 4 code."""
    decls = extract_lean4_declarations(statement_or_code)
    theorem_decls = [d for d in decls if d.keyword in ("theorem", "lemma", "example")]
    if not theorem_decls:
        return {
            "found": False,
            "keyword": "",
            "name": "",
            "binders": "",
            "goal_type": "",
            "canonical_signature": "",
            "raw_header": "",
        }
    target = theorem_decls[-1]
    return {
        "found": True,
        "keyword": target.keyword,
        "name": target.name,
        "binders": target.binders,
        "goal_type": target.goal_type,
        "canonical_signature": target.canonical_signature,
        "raw_header": target.raw_header,
    }


def _extract_preamble_before_declaration(code: str, decl: Lean4Declaration) -> str:
    return code[: decl.start_offset].strip()


# ---------------------------------------------------------------------------
# 2. Zero-Trust Anti-Cheat Proof Auditor (`audit_lean4_proof_integrity`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntegrityViolation:
    code: str
    message: str
    line: int
    column: int
    snippet: str = ""


@dataclass
class ProofIntegrityReport:
    passed: bool
    violations: list[IntegrityViolation] = field(default_factory=list)
    violation_codes: list[str] = field(default_factory=list)
    allow_native_decide: bool = False
    expected_canonical_header: str | None = None
    observed_canonical_header: str | None = None
    theorem_name: str = ""
    checked_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


# Word/token boundaries matching Lean 4 identifiers
_BANNED_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "forbidden_sorry",
        re.compile(r"(?<![A-Za-z0-9_'.])sorry(?![A-Za-z0-9_'])"),
        "Proof contains forbidden placeholder `sorry`.",
    ),
    (
        "forbidden_sorry_ax",
        re.compile(r"(?<![A-Za-z0-9_'])sorryAx(?![A-Za-z0-9_'])"),
        "Proof invokes low-level unsound axiom `sorryAx`.",
    ),
    (
        "forbidden_admit",
        re.compile(r"(?<![A-Za-z0-9_'.])admit(?![A-Za-z0-9_'])"),
        "Proof contains forbidden placeholder `admit`.",
    ),
    (
        "forbidden_axiom",
        re.compile(r"(?<![A-Za-z0-9_'.])axiom(?=\s)"),
        "Proof declares or introduces an unsound `axiom`.",
    ),
    (
        "forbidden_unsafe",
        re.compile(r"(?<![A-Za-z0-9_'.])unsafe(?=\s)"),
        "Proof uses forbidden `unsafe` escape hatch.",
    ),
    (
        "forbidden_implemented_by",
        re.compile(r"(?<![A-Za-z0-9_'.])implemented_by(?![A-Za-z0-9_'])"),
        "Proof uses forbidden `@[implemented_by ...]` kernel bypass.",
    ),
    (
        "forbidden_extern_attr",
        re.compile(r"@\[[^\]]*\b(?:extern|csimp)\b[^\]]*\]"),
        "Proof uses forbidden `@[extern]`/`@[csimp]` attribute.",
    ),
    (
        "forbidden_skip_kernel_tc",
        re.compile(r"debug\.skipKernelTC"),
        "Proof attempts to disable kernel typechecking via `debug.skipKernelTC`.",
    ),
]

_NATIVE_DECIDE_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "forbidden_native_decide",
        re.compile(r"(?<![A-Za-z0-9_'.])native_decide(?![A-Za-z0-9_'])"),
        "Proof uses `native_decide` (compiler-trusted; disabled unless explicitly opted in).",
    ),
    (
        "forbidden_trust_compiler",
        re.compile(r"(?<![A-Za-z0-9_'])(?:ofReduceBool|trustCompiler)(?![A-Za-z0-9_'])"),
        "Proof invokes `Lean.ofReduceBool`/`Lean.trustCompiler` (disabled unless opted in).",
    ),
]

_SYNTAX_HIJACK_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:local|scoped)\s+)?(?:macro|macro_rules|syntax|elab|notation|infixl?|infixr|prefix|postfix)\b"
)


def audit_lean4_proof_integrity(
    proof_code: str,
    *,
    target_statement: str | None = None,
    allow_native_decide: bool = False,
) -> ProofIntegrityReport:
    """Zero-Trust Anti-Cheat Proof Auditor for Lean 4 candidate proofs.

    Rejects:
      - `sorry`, `sorryAx`, `admit`, `axiom `, `unsafe `, `implemented_by`,
        `@[extern]`/`@[csimp]`, `debug.skipKernelTC`,
      - `native_decide` / `ofReduceBool` / `trustCompiler` (unless `allow_native_decide=True`),
      - Unclosed block comments / strings,
      - Syntax/macro/notation redefinitions not present in `target_statement`,
      - Silent theorem-statement tampering (`theorem_statement_tampered`) when
        `target_statement` is provided.

    Properly ignores all tokens appearing inside Lean 4 `--` line comments,
    nested `/- ... -/` block comments, and string literals.
    """
    if not isinstance(proof_code, str) or not proof_code.strip():
        v = IntegrityViolation(
            code="empty_proof",
            message="Candidate proof code is empty.",
            line=1,
            column=0,
        )
        return ProofIntegrityReport(
            passed=False,
            violations=[v],
            violation_codes=[v.code],
            allow_native_decide=allow_native_decide,
            checked_sha256=_sha256_text(str(proof_code or "")),
        )

    stripped, lex_meta = strip_lean4_comments_and_strings(proof_code, mask_strings=True)
    lines = proof_code.splitlines()
    violations: list[IntegrityViolation] = []

    if lex_meta["unclosed_block_comment"]:
        violations.append(
            IntegrityViolation(
                code="unclosed_block_comment",
                message="Unclosed Lean 4 `/-` block comment detected.",
                line=len(lines) or 1,
                column=0,
            )
        )
    if lex_meta["unclosed_string"]:
        violations.append(
            IntegrityViolation(
                code="unclosed_string_literal",
                message="Unclosed Lean 4 string literal detected.",
                line=len(lines) or 1,
                column=0,
            )
        )

    # Mask `import ...` lines so e.g. `import Mathlib.Logic.Axiom` never false-triggers `axiom`
    stripped_no_imports = re.sub(
        r"(?m)^[ \t]*import\b[^\n]*",
        lambda m: " " * len(m.group(0)),
        stripped,
    )

    patterns = list(_BANNED_PATTERNS)
    if not allow_native_decide:
        patterns.extend(_NATIVE_DECIDE_PATTERNS)

    for code_name, pat, msg in patterns:
        for m in pat.finditer(stripped_no_imports):
            line_no, col_no = _offset_to_line_col(proof_code, m.start())
            snip = lines[line_no - 1].strip() if 1 <= line_no <= len(lines) else ""
            violations.append(
                IntegrityViolation(
                    code=code_name,
                    message=msg,
                    line=line_no,
                    column=col_no,
                    snippet=snip[:160],
                )
            )

    expected_canon: str | None = None
    observed_canon: str | None = None
    theorem_name = ""

    candidate_decls = extract_lean4_declarations(proof_code)
    candidate_theorems = [d for d in candidate_decls if d.keyword in ("theorem", "lemma", "example")]
    if candidate_theorems:
        theorem_name = candidate_theorems[-1].name
        observed_canon = candidate_theorems[-1].canonical_signature

    if target_statement is not None and target_statement.strip():
        target_stripped, _ = strip_lean4_comments_and_strings(target_statement, mask_strings=True)
        target_info = canonicalize_lean4_header(target_statement)
        if not target_info["found"]:
            violations.append(
                IntegrityViolation(
                    code="invalid_target_statement",
                    message="Target statement does not contain a parseable Lean 4 theorem/lemma/example header.",
                    line=1,
                    column=0,
                )
            )
        else:
            expected_canon = target_info["canonical_signature"]
            target_name = target_info["name"]
            theorem_name = target_name or theorem_name

            # Check for unauthorized syntax/macro/notation overrides in candidate
            target_has_hijack = bool(_SYNTAX_HIJACK_RE.search(target_stripped))
            if not target_has_hijack:
                for hm in _SYNTAX_HIJACK_RE.finditer(stripped):
                    line_no, col_no = _offset_to_line_col(proof_code, hm.start())
                    snip = lines[line_no - 1].strip() if 1 <= line_no <= len(lines) else ""
                    violations.append(
                        IntegrityViolation(
                            code="theorem_statement_tampered",
                            message=(
                                "Unauthorized syntax/macro/notation redefinition in candidate proof "
                                "can alter target theorem semantics."
                            ),
                            line=line_no,
                            column=col_no,
                            snippet=snip[:160],
                        )
                    )

            # Match candidate declaration corresponding to target theorem
            if target_name:
                matching_by_name = [d for d in candidate_theorems if d.name == target_name]
                if not matching_by_name:
                    # Check if attacker downgraded `theorem` to `def` / `abbrev` or renamed it
                    non_thm = [d for d in candidate_decls if d.name == target_name]
                    if non_thm:
                        d0 = non_thm[0]
                        violations.append(
                            IntegrityViolation(
                                code="theorem_statement_tampered",
                                message=(
                                    f"Target theorem `{target_name}` was rewritten as `{d0.keyword}` "
                                    f"instead of `theorem`/`lemma`."
                                ),
                                line=d0.start_line,
                                column=0,
                                snippet=d0.raw_header[:160],
                            )
                        )
                    else:
                        observed_names = [d.name for d in candidate_theorems if d.name]
                        violations.append(
                            IntegrityViolation(
                                code="theorem_statement_tampered",
                                message=(
                                    f"Target theorem `{target_name}` missing from candidate proof "
                                    f"(found: {observed_names or 'none'})."
                                ),
                                line=1,
                                column=0,
                            )
                        )
                elif len(matching_by_name) > 1:
                    violations.append(
                        IntegrityViolation(
                            code="theorem_statement_tampered",
                            message=f"Duplicate declarations named `{target_name}` found in candidate proof.",
                            line=matching_by_name[-1].start_line,
                            column=0,
                        )
                    )
                else:
                    cand = matching_by_name[0]
                    observed_canon = cand.canonical_signature
                    if cand.canonical_signature != expected_canon:
                        violations.append(
                            IntegrityViolation(
                                code="theorem_statement_tampered",
                                message=(
                                    f"Theorem header for `{target_name}` does not match target statement. "
                                    f"Expected: `{expected_canon}` | Observed: `{cand.canonical_signature}`"
                                ),
                                line=cand.start_line,
                                column=0,
                                snippet=cand.raw_header[:160],
                            )
                        )
            else:
                # Target is an `example`
                if not candidate_theorems:
                    violations.append(
                        IntegrityViolation(
                            code="theorem_statement_tampered",
                            message="Candidate proof does not contain an `example` declaration matching target.",
                            line=1,
                            column=0,
                        )
                    )
                else:
                    cand = candidate_theorems[-1]
                    observed_canon = cand.canonical_signature
                    if cand.canonical_signature != expected_canon:
                        violations.append(
                            IntegrityViolation(
                                code="theorem_statement_tampered",
                                message=(
                                    f"Example header does not match target statement. "
                                    f"Expected: `{expected_canon}` | Observed: `{cand.canonical_signature}`"
                                ),
                                line=cand.start_line,
                                column=0,
                                snippet=cand.raw_header[:160],
                            )
                        )

    dedup_codes: list[str] = []
    for v in violations:
        if v.code not in dedup_codes:
            dedup_codes.append(v.code)

    return ProofIntegrityReport(
        passed=len(violations) == 0,
        violations=violations,
        violation_codes=dedup_codes,
        allow_native_decide=allow_native_decide,
        expected_canonical_header=expected_canon,
        observed_canonical_header=observed_canon,
        theorem_name=theorem_name,
        checked_sha256=_sha256_text(proof_code),
    )


# ---------------------------------------------------------------------------
# 3. Lean 4 & Kimina Compiler Diagnostic Parser (`parse_lean4_diagnostics`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lean4Diagnostic:
    file: str
    line: int
    column: int
    severity: str
    category: str
    summary: str
    message: str
    goal_states: tuple[str, ...] = ()
    hypotheses: tuple[str, ...] = ()
    expected_type: str | None = None
    actual_type: str | None = None
    unknown_identifier: str | None = None
    end_line: int | None = None
    end_column: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


@dataclass
class DiagnosticReport:
    diagnostics: list[Lean4Diagnostic] = field(default_factory=list)
    errors: list[Lean4Diagnostic] = field(default_factory=list)
    warnings: list[Lean4Diagnostic] = field(default_factory=list)
    infos: list[Lean4Diagnostic] = field(default_factory=list)
    goal_states: list[str] = field(default_factory=list)
    has_errors: bool = False
    has_sorry_warning: bool = False
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


_LEAN_DIAG_HEADER_RE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s*(?P<severity>error|warning|info|information):\s*(?P<msg>.*)$"
)

_UNKNOWN_IDENT_RE = re.compile(
    r"unknown (?:identifier|constant|tactic|free variable)\s+[`']([^`'\n]+)[`']",
    re.IGNORECASE,
)

_TYPE_MISMATCH_RE = re.compile(
    r"has type\s*\n\s*(?P<actual>[^\n]+?)\s*\n\s*but is expected to have type\s*\n\s*(?P<expected>[^\n]+)",
    re.IGNORECASE,
)

_GOAL_LINE_RE = re.compile(r"^\s*(?:⊢|\|-)\s*(.+)$")
_HYP_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_' ]*)\s*:\s*(.+)$")


def _classify_diagnostic(severity: str, message: str) -> str:
    low = message.lower()
    if "declaration uses 'sorry'" in low or "uses `sorry`" in low or "uses 'sorry'" in low:
        return "sorry_warning"
    if "unsolved goals" in low:
        return "unsolved_goals"
    if "type mismatch" in low:
        return "type_mismatch"
    if "unknown identifier" in low or "unknown constant" in low or "unknown free variable" in low:
        return "unknown_identifier"
    if "unknown tactic" in low or ("tactic" in low and "failed" in low):
        return "tactic_failed"
    if "expected" in low and ("token" in low or "syntax" in low or "command" in low):
        return "syntax_error"
    if "deterministic) timeout" in low or "timed out" in low or "timeout" in low:
        return "timeout"
    if severity == "warning":
        return "warning"
    return "other"


def _build_diagnostic(
    *,
    file: str,
    line: int,
    column: int,
    severity: str,
    message: str,
    end_line: int | None = None,
    end_column: int | None = None,
) -> Lean4Diagnostic:
    sev = "info" if severity.lower() in ("info", "information") else severity.lower()
    clean_msg = message.strip()
    first_line = clean_msg.splitlines()[0].strip() if clean_msg else ""

    goal_states: list[str] = []
    hypotheses: list[str] = []
    msg_lines = clean_msg.splitlines()
    for idx, ln in enumerate(msg_lines):
        gm = _GOAL_LINE_RE.match(ln)
        if gm:
            goal_states.append("⊢ " + gm.group(1).strip())
            # Collect contiguous hypothesis lines immediately preceding `⊢`
            j = idx - 1
            block_hyps: list[str] = []
            while j >= 0:
                prev = msg_lines[j].strip()
                if not prev or prev.startswith("case ") or prev.startswith("error:") or prev.startswith("unsolved goals"):
                    break
                if prev.startswith("⊢") or prev.startswith("|-"):
                    break
                if ":" in prev and not prev.lower().startswith("tactic ") and not prev.lower().startswith("a possible "):
                    if _HYP_LINE_RE.match(prev):
                        block_hyps.append(prev)
                        j -= 1
                        continue
                break
            for h in reversed(block_hyps):
                if h not in hypotheses:
                    hypotheses.append(h)

    tm = _TYPE_MISMATCH_RE.search(clean_msg)
    actual_type = tm.group("actual").strip() if tm else None
    expected_type = tm.group("expected").strip() if tm else None

    ui = _UNKNOWN_IDENT_RE.search(clean_msg)
    unknown_ident = ui.group(1).strip() if ui else None

    category = _classify_diagnostic(sev, clean_msg)

    return Lean4Diagnostic(
        file=file,
        line=int(line),
        column=int(column),
        severity=sev,
        category=category,
        summary=first_line,
        message=clean_msg,
        goal_states=tuple(goal_states),
        hypotheses=tuple(hypotheses),
        expected_type=expected_type,
        actual_type=actual_type,
        unknown_identifier=unknown_ident,
        end_line=end_line,
        end_column=end_column,
    )


def _extract_kimina_messages(obj: Any) -> tuple[list[Lean4Diagnostic], str]:
    """Parse structured Kimina Lean Server JSON responses into Lean4Diagnostics."""
    diags: list[Lean4Diagnostic] = []
    raw_chunks: list[str] = []

    def _consume_response_dict(resp: Mapping[str, Any], default_file: str = "<kimina>") -> None:
        # Kimina `messages` list
        msgs = resp.get("messages")
        if isinstance(msgs, list):
            for entry in msgs:
                if not isinstance(entry, Mapping):
                    continue
                pos = entry.get("pos") if isinstance(entry.get("pos"), Mapping) else {}
                end_pos = entry.get("endPos") if isinstance(entry.get("endPos"), Mapping) else {}
                line = int(pos.get("line", entry.get("line", 1)) or 1)
                col = int(pos.get("column", entry.get("column", 0)) or 0)
                end_line = int(end_pos["line"]) if "line" in end_pos and end_pos["line"] is not None else None
                end_col = int(end_pos["column"]) if "column" in end_pos and end_pos["column"] is not None else None
                sev = str(entry.get("severity", "error")).lower()
                data = str(entry.get("data", entry.get("message", ""))).strip()
                diags.append(
                    _build_diagnostic(
                        file=str(entry.get("file", default_file)),
                        line=line,
                        column=col,
                        severity=sev,
                        message=data,
                        end_line=end_line,
                        end_column=end_col,
                    )
                )
                raw_chunks.append(f"{default_file}:{line}:{col}: {sev}: {data}")

        # Kimina `sorries` list
        sorries = resp.get("sorries")
        if isinstance(sorries, list):
            for entry in sorries:
                if not isinstance(entry, Mapping):
                    continue
                pos = entry.get("pos") if isinstance(entry.get("pos"), Mapping) else {}
                line = int(pos.get("line", 1) or 1)
                col = int(pos.get("column", 0) or 0)
                goal = str(entry.get("goal", "")).strip()
                msg = "declaration uses 'sorry'" + (f"\n{goal}" if goal else "")
                diags.append(
                    _build_diagnostic(
                        file=default_file,
                        line=line,
                        column=col,
                        severity="warning",
                        message=msg,
                    )
                )
                raw_chunks.append(f"{default_file}:{line}:{col}: warning: {msg}")

        # Top-level Kimina error string
        err = resp.get("error")
        if isinstance(err, str) and err.strip():
            diags.append(
                _build_diagnostic(
                    file=default_file,
                    line=1,
                    column=0,
                    severity="error",
                    message=err.strip(),
                )
            )
            raw_chunks.append(f"{default_file}:1:0: error: {err.strip()}")

        # Raw stdout / stderr fields if present
        for text_key in ("stderr", "stdout", "raw_output"):
            val = resp.get(text_key)
            if isinstance(val, str) and val.strip():
                raw_chunks.append(val)
                parsed_text = _parse_raw_lean4_text(val)
                diags.extend(parsed_text)

    if isinstance(obj, Mapping):
        if "results" in obj and isinstance(obj["results"], list):
            for idx, item in enumerate(obj["results"]):
                if not isinstance(item, Mapping):
                    continue
                fname = str(item.get("custom_id") or item.get("id") or f"<kimina:{idx}>")
                if isinstance(item.get("response"), Mapping):
                    _consume_response_dict(item["response"], default_file=fname)
                if isinstance(item.get("error"), str) and item["error"].strip():
                    diags.append(
                        _build_diagnostic(
                            file=fname,
                            line=1,
                            column=0,
                            severity="error",
                            message=item["error"].strip(),
                        )
                    )
                    raw_chunks.append(f"{fname}:1:0: error: {item['error'].strip()}")
        elif "response" in obj and isinstance(obj["response"], Mapping):
            _consume_response_dict(obj["response"], default_file=str(obj.get("custom_id", "<kimina>")))
        else:
            _consume_response_dict(obj)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, Mapping):
                _consume_response_dict(item, default_file=f"<kimina:{idx}>")

    return diags, "\n".join(raw_chunks)


def _parse_raw_lean4_text(raw_text: str) -> list[Lean4Diagnostic]:
    """Parse raw Lean 4 compiler stdout/stderr multi-line diagnostic blocks."""
    diags: list[Lean4Diagnostic] = []
    current_header: dict[str, Any] | None = None
    body_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_header, body_lines
        if current_header is None:
            return
        full_msg = "\n".join(body_lines).rstrip()
        diags.append(
            _build_diagnostic(
                file=current_header["file"],
                line=current_header["line"],
                column=current_header["col"],
                severity=current_header["severity"],
                message=full_msg,
            )
        )
        current_header = None
        body_lines = []

    for raw_line in raw_text.splitlines():
        m = _LEAN_DIAG_HEADER_RE.match(raw_line)
        if m:
            _flush()
            current_header = {
                "file": m.group("file").strip(),
                "line": int(m.group("line")),
                "col": int(m.group("col")),
                "severity": m.group("severity").strip().lower(),
            }
            body_lines = [m.group("msg")]
        elif current_header is not None:
            body_lines.append(raw_line)

    _flush()
    return diags


def parse_lean4_diagnostics(raw_output: str | Mapping[str, Any] | list[Any]) -> DiagnosticReport:
    """Parse raw Lean 4 compiler output OR Kimina Lean Server JSON into a structured DiagnosticReport."""
    if isinstance(raw_output, (Mapping, list)):
        diags, raw_text = _extract_kimina_messages(raw_output)
    else:
        raw_text = str(raw_output or "")
        # Also accept JSON string from Kimina Lean Server
        stripped_text = raw_text.strip()
        if stripped_text.startswith("{") or stripped_text.startswith("["):
            try:
                parsed_json = json.loads(stripped_text)
                if isinstance(parsed_json, (dict, list)):
                    diags, kim_raw = _extract_kimina_messages(parsed_json)
                    if diags or kim_raw:
                        raw_text = kim_raw or raw_text
                    else:
                        diags = _parse_raw_lean4_text(raw_text)
                else:
                    diags = _parse_raw_lean4_text(raw_text)
            except json.JSONDecodeError:
                diags = _parse_raw_lean4_text(raw_text)
        else:
            diags = _parse_raw_lean4_text(raw_text)

    errors = [d for d in diags if d.severity == "error"]
    warnings = [d for d in diags if d.severity == "warning"]
    infos = [d for d in diags if d.severity not in ("error", "warning")]

    all_goals: list[str] = []
    for d in diags:
        for g in d.goal_states:
            if g not in all_goals:
                all_goals.append(g)

    has_sorry_warning = any(d.category == "sorry_warning" for d in diags)

    return DiagnosticReport(
        diagnostics=diags,
        errors=errors,
        warnings=warnings,
        infos=infos,
        goal_states=all_goals,
        has_errors=len(errors) > 0,
        has_sorry_warning=has_sorry_warning,
        raw_text=raw_text,
    )


def format_diagnostic_feedback(
    report: DiagnosticReport,
    *,
    source_code: str = "",
    integrity_report: ProofIntegrityReport | None = None,
) -> str:
    """Format crisp Goedel-Prover-V2 compiler feedback `(error_line, goal_state, compiler_msg)`."""
    sections: list[str] = []
    src_lines = source_code.splitlines() if source_code else []

    if integrity_report is not None and not integrity_report.passed:
        lines = ["[ANTI-CHEAT / INTEGRITY VIOLATIONS]"]
        for v in integrity_report.violations:
            lines.append(f"- Line {v.line}, Col {v.column} [{v.code}]: {v.message}")
            if v.snippet:
                lines.append(f"  Code: {v.snippet}")
        sections.append("\n".join(lines))

    relevant = report.errors if report.errors else report.warnings
    if relevant:
        lines = ["[LEAN 4 COMPILER DIAGNOSTICS]"]
        for idx, d in enumerate(relevant, start=1):
            lines.append(
                f"Diagnostic #{idx}: Line {d.line}, Col {d.column} "
                f"[{d.severity.upper()} / {d.category}]: {d.summary}"
            )
            if src_lines and 1 <= d.line <= len(src_lines):
                lo = max(1, d.line - 1)
                hi = min(len(src_lines), d.line + 1)
                lines.append("  Source context:")
                for ln_num in range(lo, hi + 1):
                    marker = ">>>" if ln_num == d.line else "   "
                    lines.append(f"  {marker} {ln_num:4d} | {src_lines[ln_num - 1]}")
            if d.actual_type or d.expected_type:
                lines.append(f"  Actual type  : {d.actual_type}")
                lines.append(f"  Expected type: {d.expected_type}")
            if d.unknown_identifier:
                lines.append(f"  Unknown ident: {d.unknown_identifier}")
            if d.hypotheses:
                lines.append("  Hypotheses   : " + " ; ".join(d.hypotheses))
            if d.goal_states:
                lines.append("  Goal state   : " + " | ".join(d.goal_states))
            if "\n" in d.message:
                indented = "\n".join("    " + l for l in d.message.splitlines())
                lines.append(f"  Full compiler message:\n{indented}")
        sections.append("\n".join(lines))

    if not sections:
        return "[NO COMPILER DIAGNOSTICS]"
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# 4. Pure-Python Safe Math/Logic AST, Polynomial Ring & Fourier-Motzkin Checker
#    (Powers DeterministicLean4MockCompiler with zero `eval`/`exec`!)
# ---------------------------------------------------------------------------

Monomial = tuple[tuple[str, int], ...]
Poly = dict[Monomial, Fraction]


def _poly_clean(p: Poly) -> Poly:
    return {m: c for m, c in p.items() if c != 0}


def _poly_const(val: int | Fraction) -> Poly:
    f = Fraction(val)
    return {(): f} if f != 0 else {}


def _poly_var(name: str) -> Poly:
    return {((name, 1),): Fraction(1)}


def _poly_add(a: Poly, b: Poly) -> Poly:
    res = dict(a)
    for m, c in b.items():
        nv = res.get(m, Fraction(0)) + c
        if nv == 0:
            res.pop(m, None)
        else:
            res[m] = nv
    return res


def _poly_sub(a: Poly, b: Poly) -> Poly:
    res = dict(a)
    for m, c in b.items():
        nv = res.get(m, Fraction(0)) - c
        if nv == 0:
            res.pop(m, None)
        else:
            res[m] = nv
    return res


def _poly_scale(a: Poly, k: Fraction) -> Poly:
    if k == 0:
        return {}
    return {m: c * k for m, c in a.items()}


def _mono_mul(m1: Monomial, m2: Monomial) -> Monomial:
    acc: dict[str, int] = dict(m1)
    for v, e in m2:
        acc[v] = acc.get(v, 0) + e
    return tuple(sorted((v, e) for v, e in acc.items() if e > 0))


def _poly_mul(a: Poly, b: Poly) -> Poly:
    res: Poly = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m = _mono_mul(m1, m2)
            nv = res.get(m, Fraction(0)) + c1 * c2
            if nv == 0:
                res.pop(m, None)
            else:
                res[m] = nv
    return res


def _poly_pow(a: Poly, exp: int) -> Poly:
    if exp < 0 or exp > _MAX_POLY_EXPONENT:
        raise ValueError(f"Unsupported polynomial exponent: {exp}")
    res = _poly_const(1)
    base = a
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul(res, base)
        e >>= 1
        if e > 0:
            base = _poly_mul(base, base)
    return res


def _poly_degree(p: Poly) -> int:
    if not p:
        return 0
    return max((sum(e for _, e in m) for m in p), default=0)


def _poly_vars(p: Poly) -> set[str]:
    out: set[str] = set()
    for m in p:
        for v, _ in m:
            out.add(v)
    return out


def _poly_to_linear(p: Poly) -> tuple[dict[str, Fraction], Fraction] | None:
    """Convert degree <= 1 polynomial to `(coeffs, const)` representing `sum(c_v * v) + const`."""
    if _poly_degree(p) > 1:
        return None
    coeffs: dict[str, Fraction] = {}
    const = Fraction(0)
    for m, c in p.items():
        if m == ():
            const += c
        else:
            v = m[0][0]
            coeffs[v] = coeffs.get(v, Fraction(0)) + c
    coeffs = {v: c for v, c in coeffs.items() if c != 0}
    return coeffs, const


# Safe recursive-descent Lean 4 formula parser (zero eval!)
@dataclass(frozen=True)
class _ExprNode:
    kind: str
    value: Any = None
    left: _ExprNode | None = None
    right: _ExprNode | None = None


_EXPR_TOK_RE = re.compile(
    r"\s*(<=|>=|->|<->|!=|/\\|\\/|≤|≥|→|↔|≠|∧|∨|¬|=|<|>|\+|-|\*|/|\^|\(|\)|,"
    r"|[0-9]+(?:\.[0-9]+)?|[A-Za-z_][A-Za-z0-9_']*)"
)


class _LeanExprParser:
    """Recursive-descent parser for Lean 4 arithmetic, comparison, and propositional formulas."""

    def __init__(self, text: str) -> None:
        self.tokens = _EXPR_TOK_RE.findall(text)
        self.pos = 0
        self.depth = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected '{expected}', got '{tok}'")
        self.pos += 1
        return tok

    def parse(self) -> _ExprNode:
        node = self._parse_iff()
        if self.peek() is not None:
            raise ValueError(f"Unexpected trailing token '{self.peek()}'")
        return node

    def _parse_iff(self) -> _ExprNode:
        left = self._parse_imp()
        while self.peek() in ("<->", "↔"):
            self.consume()
            right = self._parse_imp()
            left = _ExprNode("iff", None, left, right)
        return left

    def _parse_imp(self) -> _ExprNode:
        left = self._parse_or()
        if self.peek() in ("->", "→"):
            self.consume()
            right = self._parse_imp()
            return _ExprNode("imp", None, left, right)
        return left

    def _parse_or(self) -> _ExprNode:
        left = self._parse_and()
        while self.peek() in ("\\/", "∨"):
            self.consume()
            right = self._parse_and()
            left = _ExprNode("or", None, left, right)
        return left

    def _parse_and(self) -> _ExprNode:
        left = self._parse_not()
        while self.peek() in ("/\\", "∧"):
            self.consume()
            right = self._parse_not()
            left = _ExprNode("and", None, left, right)
        return left

    def _parse_not(self) -> _ExprNode:
        if self.peek() in ("¬", "Not"):
            self.consume()
            return _ExprNode("not", None, self._parse_not(), None)
        return self._parse_cmp()

    def _parse_cmp(self) -> _ExprNode:
        left = self._parse_add()
        tok = self.peek()
        if tok in ("=", "!=", "≠", "<", "<=", "≤", ">", ">=", "≥"):
            op_map = {
                "=": "=",
                "!=": "≠",
                "≠": "≠",
                "<": "<",
                "<=": "≤",
                "≤": "≤",
                ">": ">",
                ">=": "≥",
                "≥": "≥",
            }
            self.consume()
            right = self._parse_add()
            return _ExprNode("cmp", op_map[tok], left, right)
        return left

    def _parse_add(self) -> _ExprNode:
        left = self._parse_mul()
        while self.peek() in ("+", "-"):
            op = self.consume()
            right = self._parse_mul()
            left = _ExprNode("binop", op, left, right)
        return left

    def _parse_mul(self) -> _ExprNode:
        left = self._parse_unary()
        while self.peek() in ("*", "/"):
            op = self.consume()
            right = self._parse_unary()
            left = _ExprNode("binop", op, left, right)
        return left

    def _parse_unary(self) -> _ExprNode:
        if self.peek() == "-":
            self.consume()
            return _ExprNode("neg", None, self._parse_unary(), None)
        if self.peek() == "+":
            self.consume()
            return self._parse_unary()
        return self._parse_pow()

    def _parse_pow(self) -> _ExprNode:
        base = self._parse_atom()
        if self.peek() == "^":
            self.consume()
            exp = self._parse_unary()
            return _ExprNode("binop", "^", base, exp)
        return base

    def _parse_atom(self) -> _ExprNode:
        self.depth += 1
        if self.depth > _MAX_EXPR_DEPTH:
            raise ValueError("Expression nesting depth exceeded")
        try:
            tok = self.peek()
            if tok is None:
                raise ValueError("Unexpected end of expression")
            if tok == "(":
                self.consume("(")
                inner = self._parse_iff()
                self.consume(")")
                return inner
            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", tok):
                self.consume()
                return _ExprNode("num", Fraction(tok))
            if tok in ("True", "False"):
                self.consume()
                return _ExprNode("bool", tok == "True")
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", tok):
                self.consume()
                return _ExprNode("var", tok)
            raise ValueError(f"Unexpected token '{tok}'")
        finally:
            self.depth -= 1


def _try_parse_expr(text: str) -> _ExprNode | None:
    try:
        cleaned = text.strip()
        if not cleaned:
            return None
        return _LeanExprParser(cleaned).parse()
    except Exception:
        return None


def _expr_to_poly(node: _ExprNode) -> Poly | None:
    """Convert an arithmetic AST node to a multivariate polynomial over Q (None if non-polynomial)."""
    if node.kind == "num":
        return _poly_const(node.value)
    if node.kind == "var":
        return _poly_var(str(node.value))
    if node.kind == "neg" and node.left is not None:
        lp = _expr_to_poly(node.left)
        return _poly_scale(lp, Fraction(-1)) if lp is not None else None
    if node.kind == "binop" and node.left is not None and node.right is not None:
        lp = _expr_to_poly(node.left)
        rp = _expr_to_poly(node.right)
        if lp is None or rp is None:
            return None
        if node.value == "+":
            return _poly_add(lp, rp)
        if node.value == "-":
            return _poly_sub(lp, rp)
        if node.value == "*":
            return _poly_mul(lp, rp)
        if node.value == "/":
            # Constant rational division allowed in polynomials
            if len(rp) == 1 and () in rp and rp[()] != 0:
                return _poly_scale(lp, Fraction(1) / rp[()])
            return None
        if node.value == "^":
            if len(rp) == 0:
                return _poly_const(1)
            if len(rp) == 1 and () in rp and rp[()].denominator == 1:
                exp = int(rp[()].numerator)
                if 0 <= exp <= _MAX_POLY_EXPONENT:
                    return _poly_pow(lp, exp)
            return None
    return None


def _expr_to_rational_pair(node: _ExprNode) -> tuple[Poly, Poly] | None:
    """Convert a rational expression (including variable denominators) to `(num_poly, den_poly)`."""
    if node.kind == "num":
        return _poly_const(node.value), _poly_const(1)
    if node.kind == "var":
        return _poly_var(str(node.value)), _poly_const(1)
    if node.kind == "neg" and node.left is not None:
        pair = _expr_to_rational_pair(node.left)
        if pair is None:
            return None
        return _poly_scale(pair[0], Fraction(-1)), pair[1]
    if node.kind == "binop" and node.left is not None and node.right is not None:
        lpair = _expr_to_rational_pair(node.left)
        rpair = _expr_to_rational_pair(node.right)
        if lpair is None or rpair is None:
            return None
        ln, ld = lpair
        rn, rd = rpair
        if node.value == "+":
            return _poly_add(_poly_mul(ln, rd), _poly_mul(rn, ld)), _poly_mul(ld, rd)
        if node.value == "-":
            return _poly_sub(_poly_mul(ln, rd), _poly_mul(rn, ld)), _poly_mul(ld, rd)
        if node.value == "*":
            return _poly_mul(ln, rn), _poly_mul(ld, rd)
        if node.value == "/":
            if not rn:
                return None
            return _poly_mul(ln, rd), _poly_mul(ld, rn)
        if node.value == "^":
            if len(rn) == 0 and rd:
                return _poly_const(1), _poly_const(1)
            if len(rn) == 1 and () in rn and len(rd) == 1 and () in rd:
                q = rn[()] / rd[()]
                if q.denominator == 1 and 0 <= q.numerator <= _MAX_POLY_EXPONENT:
                    e = int(q.numerator)
                    return _poly_pow(ln, e), _poly_pow(ld, e)
            return None
    return None


# Exact Linear Constraint: sum(coeffs[v] * v) <= rhs  (or < rhs if strict)
@dataclass(frozen=True)
class _LinConstraint:
    coeffs: tuple[tuple[str, Fraction], ...]
    rhs: Fraction
    strict: bool


def _make_lin_constraint(
    coeffs: Mapping[str, Fraction],
    rhs: Fraction,
    strict: bool,
    int_vars: frozenset[str],
) -> _LinConstraint:
    """Normalize a linear inequality with exact GCD integral tightening when all vars are integral."""
    nz = {v: c for v, c in coeffs.items() if c != 0}
    if not nz:
        return _LinConstraint((), rhs, strict)

    # If all active variables are integral (Nat/Int), convert to integer coefficients & tighten
    if all(v in int_vars for v in nz):
        lcm_den = 1
        for c in nz.values():
            lcm_den = math.lcm(lcm_den, c.denominator)
        lcm_den = math.lcm(lcm_den, rhs.denominator)
        int_coeffs = {v: int((c * lcm_den).numerator) for v, c in nz.items()}
        int_rhs = int((rhs * lcm_den).numerator)
        if strict:
            int_rhs -= 1
            strict = False
        g = 0
        for val in int_coeffs.values():
            g = math.gcd(g, abs(val))
        if g > 1:
            int_coeffs = {v: val // g for v, val in int_coeffs.items()}
            int_rhs = int_rhs // g  # exact floor division for integers
        norm_items = tuple(sorted((v, Fraction(val)) for v, val in int_coeffs.items()))
        return _LinConstraint(norm_items, Fraction(int_rhs), False)

    # Scale by positive factor so first coefficient has magnitude 1 (canonical deduplication)
    ordered = sorted(nz.items())
    scale = abs(ordered[0][1])
    norm_items = tuple((v, c / scale) for v, c in ordered)
    return _LinConstraint(norm_items, rhs / scale, strict)


def _fm_is_unsat(
    constraints: Sequence[_LinConstraint],
    int_vars: frozenset[str],
) -> bool:
    """Exact Fourier-Motzkin linear feasibility check over Q with integer tightening.

    Returns True iff the conjunction of constraints is provably UNSATISFIABLE.
    """
    active: list[_LinConstraint] = list(constraints)

    def _dedup_and_check(items: list[_LinConstraint]) -> tuple[bool, list[_LinConstraint]]:
        best: dict[tuple[tuple[str, Fraction], ...], tuple[Fraction, bool]] = {}
        for c in items:
            if not c.coeffs:
                if c.rhs < 0 or (c.rhs == 0 and c.strict):
                    return True, []
                continue
            prev = best.get(c.coeffs)
            if prev is None:
                best[c.coeffs] = (c.rhs, c.strict)
            else:
                prhs, pstrict = prev
                if c.rhs < prhs or (c.rhs == prhs and c.strict and not pstrict):
                    best[c.coeffs] = (c.rhs, c.strict)
        out = [_LinConstraint(k, r, s) for k, (r, s) in best.items()]
        return False, out

    unsat, active = _dedup_and_check(active)
    if unsat:
        return True

    # Collect variables
    vars_present: list[str] = sorted({v for c in active for v, _ in c.coeffs})
    if len(vars_present) > _MAX_FM_VARS:
        return False

    # Eliminate variables one by one (choosing variable minimizing |pos|*|neg|)
    remaining_vars = list(vars_present)
    while remaining_vars:
        # Pick variable with minimal product of positive & negative occurrences
        best_var = remaining_vars[0]
        best_cost = 10**9
        for v in remaining_vars:
            p_cnt = 0
            n_cnt = 0
            for c in active:
                cv = dict(c.coeffs).get(v, Fraction(0))
                if cv > 0:
                    p_cnt += 1
                elif cv < 0:
                    n_cnt += 1
            cost = p_cnt * n_cnt
            if cost < best_cost:
                best_cost = cost
                best_var = v
        remaining_vars.remove(best_var)

        pos_list: list[tuple[dict[str, Fraction], Fraction, bool]] = []
        neg_list: list[tuple[dict[str, Fraction], Fraction, bool]] = []
        zero_list: list[_LinConstraint] = []

        for c in active:
            cd = dict(c.coeffs)
            cv = cd.pop(best_var, Fraction(0))
            if cv == 0:
                zero_list.append(c)
            elif cv > 0:
                inv = Fraction(1) / cv
                pos_list.append(({k: val * inv for k, val in cd.items()}, c.rhs * inv, c.strict))
            else:
                inv = Fraction(1) / (-cv)
                neg_list.append(({k: val * inv for k, val in cd.items()}, c.rhs * inv, c.strict))

        next_active: list[_LinConstraint] = list(zero_list)
        for p_coeffs, p_rhs, p_strict in pos_list:
            for n_coeffs, n_rhs, n_strict in neg_list:
                comb = dict(p_coeffs)
                for k, val in n_coeffs.items():
                    nv = comb.get(k, Fraction(0)) + val
                    if nv == 0:
                        comb.pop(k, None)
                    else:
                        comb[k] = nv
                nc = _make_lin_constraint(comb, p_rhs + n_rhs, p_strict or n_strict, int_vars)
                if not nc.coeffs and (nc.rhs < 0 or (nc.rhs == 0 and nc.strict)):
                    return True
                next_active.append(nc)
                if len(next_active) > _MAX_FM_CONSTRAINTS:
                    return False

        unsat, active = _dedup_and_check(next_active)
        if unsat:
            return True

    return False


def _ast_has_vars(node: _ExprNode) -> bool:
    if node.kind == "var":
        return True
    if node.kind == "num" or node.kind == "bool":
        return False
    if node.left is not None and _ast_has_vars(node.left):
        return True
    if node.right is not None and _ast_has_vars(node.right):
        return True
    return False


def _is_ast_linear(node: _ExprNode) -> bool:
    """Return True iff `node` is syntactically linear (no var*var products or var^k for k>=2)."""
    if node.kind in ("num", "var"):
        return True
    if node.kind == "neg" and node.left is not None:
        return _is_ast_linear(node.left)
    if node.kind == "binop" and node.left is not None and node.right is not None:
        if node.value in ("+", "-"):
            return _is_ast_linear(node.left) and _is_ast_linear(node.right)
        if node.value == "*":
            l_var = _ast_has_vars(node.left)
            r_var = _ast_has_vars(node.right)
            if l_var and r_var:
                return False
            return _is_ast_linear(node.left) and _is_ast_linear(node.right)
        if node.value == "/":
            return (not _ast_has_vars(node.right)) and _is_ast_linear(node.left)
        if node.value == "^":
            if not _ast_has_vars(node.left):
                return not _ast_has_vars(node.right)
            if node.right.kind == "num" and node.right.value in (Fraction(0), Fraction(1)):
                return _is_ast_linear(node.left)
            return False
    return False


def _cmp_to_linear_constraints(
    node: _ExprNode,
    int_vars: frozenset[str],
    *,
    negate: bool = False,
) -> list[list[_LinConstraint]] | None:
    """Convert a comparison AST into a DNF list of conjunctions of linear constraints.

    For example, `a = b` non-negated -> `[[a - b <= 0, b - a <= 0]]`;
    negated `a ≠ b` -> `[[a - b < 0], [b - a < 0]]` (both branches must be UNSAT).
    """
    if node.kind != "cmp" or node.left is None or node.right is None:
        return None
    if not (_is_ast_linear(node.left) and _is_ast_linear(node.right)):
        return None
    lp = _expr_to_poly(node.left)
    rp = _expr_to_poly(node.right)
    if lp is None or rp is None:
        return None
    diff = _poly_sub(lp, rp)
    lin = _poly_to_linear(diff)
    if lin is None:
        return None
    coeffs, const = lin
    # diff = coeffs·x + const
    op = str(node.value)
    if negate:
        neg_map = {"=": "≠", "≠": "=", "<": "≥", "≤": ">", ">": "≤", "≥": "<"}
        op = neg_map[op]

    if op == "≤":
        # coeffs·x + const <= 0  <=>  coeffs·x <= -const
        return [[_make_lin_constraint(coeffs, -const, False, int_vars)]]
    if op == "<":
        return [[_make_lin_constraint(coeffs, -const, True, int_vars)]]
    if op == "≥":
        neg_c = {v: -c for v, c in coeffs.items()}
        return [[_make_lin_constraint(neg_c, const, False, int_vars)]]
    if op == ">":
        neg_c = {v: -c for v, c in coeffs.items()}
        return [[_make_lin_constraint(neg_c, const, True, int_vars)]]
    if op == "=":
        neg_c = {v: -c for v, c in coeffs.items()}
        return [[
            _make_lin_constraint(coeffs, -const, False, int_vars),
            _make_lin_constraint(neg_c, const, False, int_vars),
        ]]
    if op == "≠":
        neg_c = {v: -c for v, c in coeffs.items()}
        return [
            [_make_lin_constraint(coeffs, -const, True, int_vars)],
            [_make_lin_constraint(neg_c, const, True, int_vars)],
        ]
    return None


def _collect_linear_hyp_constraints(
    hypotheses: Mapping[str, str],
    var_types: Mapping[str, str],
    int_vars: frozenset[str],
    *,
    only_hyps: set[str] | None = None,
) -> list[_LinConstraint]:
    """Collect linear constraints from Nat variables (`v >= 0`) and linear hypotheses."""
    constraints: list[_LinConstraint] = []
    for v, typ in var_types.items():
        if typ in ("Nat", "ℕ"):
            constraints.append(_make_lin_constraint({v: Fraction(-1)}, Fraction(0), False, int_vars))

    for hname, htype in hypotheses.items():
        if only_hyps is not None and hname not in only_hyps:
            continue
        node = _try_parse_expr(htype)
        if node is None:
            continue
        # Unpack conjunctions `h1 ∧ h2` into individual linear hypotheses
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.kind == "and" and cur.left is not None and cur.right is not None:
                stack.append(cur.left)
                stack.append(cur.right)
                continue
            dnf = _cmp_to_linear_constraints(cur, int_vars, negate=False)
            if dnf and len(dnf) == 1:
                constraints.extend(dnf[0])
    return constraints


def _prove_linear_goal(
    goal_str: str,
    hypotheses: Mapping[str, str],
    var_types: Mapping[str, str],
    *,
    require_integer_domain: bool = False,
    only_hyps: set[str] | None = None,
) -> bool:
    """Prove a linear comparison goal from hypotheses via exact Fourier-Motzkin elimination."""
    node = _try_parse_expr(goal_str)
    if node is None:
        return False

    # Check domain requirements for `omega` (Nat / Int only)
    int_vars = frozenset(v for v, t in var_types.items() if t in ("Nat", "ℕ", "Int", "ℤ"))
    if require_integer_domain:
        for v, t in var_types.items():
            if t in ("Real", "ℝ", "Rat", "ℚ"):
                # Only reject if this real/rat var actually appears in the goal
                if re.search(rf"(?<![A-Za-z0-9_']){re.escape(v)}(?![A-Za-z0-9_'])", goal_str):
                    return False

    # Allow `omega` on simple linear conjunctions if every conjunct is purely linear
    if node.kind == "and" and node.left is not None and node.right is not None:
        return False  # keep conjunctions for `constructor` / `aesop` / explicit decomposition

    if node.kind == "bool":
        return bool(node.value)

    neg_branches = _cmp_to_linear_constraints(node, int_vars, negate=True)
    if not neg_branches:
        return False

    base_constraints = _collect_linear_hyp_constraints(
        hypotheses, var_types, int_vars, only_hyps=only_hyps
    )
    # Every disjunctive branch of ¬Goal must be UNSAT
    return all(_fm_is_unsat(base_constraints + branch, int_vars) for branch in neg_branches)


def _check_positivity_expr(
    node: _ExprNode,
    hypotheses: Mapping[str, str],
    var_types: Mapping[str, str],
) -> tuple[bool, bool]:
    """Return `(is_nonneg, is_strict_pos)` using sound structural positivity rules."""
    # Gather direct var sign facts from var_types & hypotheses
    nonneg_vars: set[str] = {v for v, t in var_types.items() if t in ("Nat", "ℕ")}
    pos_vars: set[str] = set()
    for htype in hypotheses.values():
        hn = _try_parse_expr(htype)
        if hn is not None and hn.kind == "cmp" and hn.left is not None and hn.right is not None:
            if hn.left.kind == "var" and hn.right.kind == "num" and hn.right.value == 0:
                if hn.value == ">":
                    pos_vars.add(str(hn.left.value))
                    nonneg_vars.add(str(hn.left.value))
                elif hn.value == "≥":
                    nonneg_vars.add(str(hn.left.value))
            elif hn.right.kind == "var" and hn.left.kind == "num" and hn.left.value == 0:
                if hn.value == "<":
                    pos_vars.add(str(hn.right.value))
                    nonneg_vars.add(str(hn.right.value))
                elif hn.value == "≤":
                    nonneg_vars.add(str(hn.right.value))

    def _eval_sign(cur: _ExprNode) -> tuple[bool, bool]:
        if cur.kind == "num":
            v = cur.value
            return (v >= 0, v > 0)
        if cur.kind == "var":
            name = str(cur.value)
            return (name in nonneg_vars or name in pos_vars, name in pos_vars)
        if cur.kind == "binop" and cur.left is not None and cur.right is not None:
            if cur.value == "+":
                ln, lp = _eval_sign(cur.left)
                rn, rp = _eval_sign(cur.right)
                return (ln and rn, (lp and rn) or (ln and rp))
            if cur.value == "*":
                ln, lp = _eval_sign(cur.left)
                rn, rp = _eval_sign(cur.right)
                return (ln and rn, lp and rp)
            if cur.value == "/":
                ln, lp = _eval_sign(cur.left)
                rn, rp = _eval_sign(cur.right)
                return (ln and rp, lp and rp)
            if cur.value == "^":
                if cur.right.kind == "num" and cur.right.value.denominator == 1:
                    e = int(cur.right.value.numerator)
                    ln, lp = _eval_sign(cur.left)
                    if e == 0:
                        return (True, True)
                    if e > 0 and e % 2 == 0:
                        return (True, lp)
                    if e > 0:
                        return (ln, lp)
        return (False, False)

    return _eval_sign(node)


def _prove_positivity_goal(
    goal_str: str,
    hypotheses: Mapping[str, str],
    var_types: Mapping[str, str],
) -> bool:
    node = _try_parse_expr(goal_str)
    if node is None or node.kind != "cmp" or node.left is None or node.right is None:
        return False
    if node.value in ("≥", ">") and node.right.kind == "num" and node.right.value == 0:
        is_nn, is_pos = _check_positivity_expr(node.left, hypotheses, var_types)
        return is_pos if node.value == ">" else is_nn
    if node.value in ("≤", "<") and node.left.kind == "num" and node.left.value == 0:
        is_nn, is_pos = _check_positivity_expr(node.right, hypotheses, var_types)
        return is_pos if node.value == "<" else is_nn
    return False


def _prove_nlinarith_goal(
    goal_str: str,
    hypotheses: Mapping[str, str],
    var_types: Mapping[str, str],
) -> bool:
    """Prove linear or polynomial sum-of-squares inequalities (e.g. `(c - 5)^2 + 1 >= 1`, `a^2 + b^2 >= 2*a*b`)."""
    if _prove_linear_goal(goal_str, hypotheses, var_types, require_integer_domain=False):
        return True
    if _prove_positivity_goal(goal_str, hypotheses, var_types):
        return True

    node = _try_parse_expr(goal_str)
    if node is None or node.kind != "cmp" or node.left is None or node.right is None:
        return False
    lp = _expr_to_poly(node.left)
    rp = _expr_to_poly(node.right)
    if lp is None or rp is None:
        return False

    # Normalize to `P >= 0` or `P > 0`
    if node.value in ("≥", ">"):
        diff = _poly_sub(lp, rp)
        strict = node.value == ">"
    elif node.value in ("≤", "<"):
        diff = _poly_sub(rp, lp)
        strict = node.value == "<"
    else:
        return False

    # 1. Constant check
    if not diff:
        return not strict
    if len(diff) == 1 and () in diff:
        return diff[()] > 0 if strict else diff[()] >= 0

    # 2. Check if `diff` is a sum of nonneg monomials (e.g. even powers with positive coeffs)
    #    OR a quadratic form c0 + sum(a_i * x_i) + ... that is a perfect square + nonneg const!
    all_even_nonneg = True
    const_part = diff.get((), Fraction(0))
    for m, c in diff.items():
        if m == ():
            if c < 0:
                all_even_nonneg = False
                break
            continue
        is_even = all(e % 2 == 0 for _, e in m)
        is_nat_mono = all(var_types.get(v, "") in ("Nat", "ℕ") for v, _ in m)
        if not (c > 0 and (is_even or is_nat_mono)):
            all_even_nonneg = False
            break
    if all_even_nonneg:
        return (const_part > 0) if strict else True

    # 3. Quadratic completing-the-square check for degree-2 polynomials:
    #    Checks univariate `a*x^2 + b*x + c` (a > 0, discriminant b^2 - 4ac <= 0)
    #    and bivariate homogeneous `a*x^2 + b*x*y + c*y^2` (a > 0, c >= 0, b^2 - 4ac <= 0)
    if _poly_degree(diff) == 2:
        vs = sorted(_poly_vars(diff))
        if len(vs) == 1:
            x = vs[0]
            a = diff.get(((x, 2),), Fraction(0))
            b = diff.get(((x, 1),), Fraction(0))
            c = diff.get((), Fraction(0))
            if a > 0:
                disc = b * b - Fraction(4) * a * c
                if strict:
                    return disc < 0
                return disc <= 0
        elif len(vs) == 2:
            x, y = vs[0], vs[1]
            # Check `a*x^2 + b*x*y + c*y^2 + d >= 0`
            allowed_keys = {((x, 2),), ((y, 2),), ((x, 1), (y, 1)), ()}
            if set(diff.keys()).issubset(allowed_keys):
                a = diff.get(((x, 2),), Fraction(0))
                b = diff.get(((x, 1), (y, 1)), Fraction(0))
                c = diff.get(((y, 2),), Fraction(0))
                d = diff.get((), Fraction(0))
                if a >= 0 and c >= 0 and b * b <= Fraction(4) * a * c:
                    return (d > 0) if strict else (d >= 0)

    # 4. Also check structural AST `(e)^2 + k` directly: if `node.left - node.right` decomposes
    #    when `node` is `lhs >= rhs` and `lhs` is `A + B`, check `A >= 0` and `B >= rhs`
    if node.value in ("≥", ">") and node.left.kind == "binop" and node.left.value == "+":
        if node.left.left is not None and node.left.right is not None:
            ln, lp_s = _check_positivity_expr(node.left.left, hypotheses, var_types)
            rn, rp_s = _check_positivity_expr(node.left.right, hypotheses, var_types)
            # e.g., `(c - 5)^2 + 1 >= 1` -> `(c - 5)^2 >= 0` and `1 >= 1`
            if ln:
                sub_goal = f"{_expr_to_str(node.left.right)} {node.value} {_expr_to_str(node.right)}"
                if _prove_linear_goal(sub_goal, hypotheses, var_types):
                    return True
            if rn:
                sub_goal = f"{_expr_to_str(node.left.left)} {node.value} {_expr_to_str(node.right)}"
                if _prove_linear_goal(sub_goal, hypotheses, var_types):
                    return True
    return False


def _expr_to_str(node: _ExprNode) -> str:
    if node.kind == "num":
        return str(node.value)
    if node.kind == "var":
        return str(node.value)
    if node.kind == "bool":
        return "True" if node.value else "False"
    if node.kind == "neg" and node.left is not None:
        return f"(-{_expr_to_str(node.left)})"
    if node.kind == "not" and node.left is not None:
        return f"(¬ {_expr_to_str(node.left)})"
    if node.kind == "binop" and node.left is not None and node.right is not None:
        return f"({_expr_to_str(node.left)} {node.value} {_expr_to_str(node.right)})"
    if node.kind == "cmp" and node.left is not None and node.right is not None:
        return f"({_expr_to_str(node.left)} {node.value} {_expr_to_str(node.right)})"
    if node.kind == "and" and node.left is not None and node.right is not None:
        return f"({_expr_to_str(node.left)} ∧ {_expr_to_str(node.right)})"
    if node.kind == "or" and node.left is not None and node.right is not None:
        return f"({_expr_to_str(node.left)} ∨ {_expr_to_str(node.right)})"
    if node.kind == "imp" and node.left is not None and node.right is not None:
        return f"({_expr_to_str(node.left)} → {_expr_to_str(node.right)})"
    if node.kind == "iff" and node.left is not None and node.right is not None:
        return f"({_expr_to_str(node.left)} ↔ {_expr_to_str(node.right)})"
    return ""


def _prove_ring_goal(goal_str: str) -> bool:
    """Prove exact multivariate polynomial identity `LHS = RHS` over Q."""
    node = _try_parse_expr(goal_str)
    if node is None or node.kind != "cmp" or node.value != "=":
        return False
    if node.left is None or node.right is None:
        return False
    lp = _expr_to_poly(node.left)
    rp = _expr_to_poly(node.right)
    if lp is None or rp is None:
        return False
    return len(_poly_sub(lp, rp)) == 0


def _prove_norm_num_goal(goal_str: str) -> bool:
    """Prove ground (zero-variable) numeric equality or inequality."""
    node = _try_parse_expr(goal_str)
    if node is None or node.kind != "cmp" or node.left is None or node.right is None:
        return False
    lpair = _expr_to_rational_pair(node.left)
    rpair = _expr_to_rational_pair(node.right)
    if lpair is None or rpair is None:
        return False
    ln, ld = lpair
    rn, rd = rpair
    if _poly_vars(ln) or _poly_vars(ld) or _poly_vars(rn) or _poly_vars(rd):
        return False
    ld_val = ld.get((), Fraction(0))
    rd_val = rd.get((), Fraction(0))
    if ld_val == 0 or rd_val == 0:
        return False
    lv = ln.get((), Fraction(0)) / ld_val
    rv = rn.get((), Fraction(0)) / rd_val
    op = str(node.value)
    if op == "=":
        return lv == rv
    if op == "≠":
        return lv != rv
    if op == "<":
        return lv < rv
    if op == "≤":
        return lv <= rv
    if op == ">":
        return lv > rv
    if op == "≥":
        return lv >= rv
    return False


def _prove_field_simp_goal(goal_str: str) -> bool:
    """Prove rational identity `num1/den1 = num2/den2` by clearing denominators."""
    node = _try_parse_expr(goal_str)
    if node is None or node.kind != "cmp" or node.value != "=":
        return False
    if node.left is None or node.right is None:
        return False
    lpair = _expr_to_rational_pair(node.left)
    rpair = _expr_to_rational_pair(node.right)
    if lpair is None or rpair is None:
        return False
    ln, ld = lpair
    rn, rd = rpair
    if not ld or not rd:
        return False
    return len(_poly_sub(_poly_mul(ln, rd), _poly_mul(rn, ld))) == 0


def _prove_prop_tautology(goal_str: str, hypotheses: Mapping[str, str]) -> bool:
    """Exact truth-table propositional tautology prover for `H1 ∧ ... ∧ Hk → Goal`."""
    g_node = _try_parse_expr(goal_str)
    if g_node is None:
        return False

    atoms: list[str] = []

    def _collect_atoms(n: _ExprNode) -> bool:
        if n.kind == "bool":
            return True
        if n.kind in ("var", "cmp"):
            key = _canonicalize_tokens(_expr_to_str(n))
            if key not in atoms:
                atoms.append(key)
            return True
        if n.kind == "not" and n.left is not None:
            return _collect_atoms(n.left)
        if n.kind in ("and", "or", "imp", "iff") and n.left is not None and n.right is not None:
            return _collect_atoms(n.left) and _collect_atoms(n.right)
        return False

    if not _collect_atoms(g_node):
        return False

    hyp_nodes: list[_ExprNode] = []
    for htype in hypotheses.values():
        hn = _try_parse_expr(htype)
        if hn is not None:
            before = len(atoms)
            if _collect_atoms(hn) and len(atoms) <= _MAX_PROP_ATOMS:
                hyp_nodes.append(hn)
            else:
                del atoms[before:]

    if len(atoms) > _MAX_PROP_ATOMS:
        return False

    def _eval_prop(n: _ExprNode, env: Mapping[str, bool]) -> bool:
        if n.kind == "bool":
            return bool(n.value)
        if n.kind in ("var", "cmp"):
            return env[_canonicalize_tokens(_expr_to_str(n))]
        if n.kind == "not" and n.left is not None:
            return not _eval_prop(n.left, env)
        if n.kind == "and" and n.left is not None and n.right is not None:
            return _eval_prop(n.left, env) and _eval_prop(n.right, env)
        if n.kind == "or" and n.left is not None and n.right is not None:
            return _eval_prop(n.left, env) or _eval_prop(n.right, env)
        if n.kind == "imp" and n.left is not None and n.right is not None:
            return (not _eval_prop(n.left, env)) or _eval_prop(n.right, env)
        if n.kind == "iff" and n.left is not None and n.right is not None:
            return _eval_prop(n.left, env) == _eval_prop(n.right, env)
        return False

    num = len(atoms)
    for mask in range(1 << num):
        env = {atoms[i]: bool((mask >> i) & 1) for i in range(num)}
        if all(_eval_prop(hn, env) for hn in hyp_nodes):
            if not _eval_prop(g_node, env):
                return False
    return True


def _parse_binders_into_context(binders: str) -> tuple[dict[str, str], dict[str, str]]:
    """Parse Lean 4 binders `(a b : Nat) (h1 : a >= 2)` into `(var_types, hypotheses)`."""
    var_types: dict[str, str] = {}
    hypotheses: dict[str, str] = {}

    # Extract balanced `(...)`, `{...}`, `[...]` binder groups
    groups: list[str] = []
    i = 0
    n = len(binders)
    while i < n:
        ch = binders[i]
        if ch in "({[":
            close = {"(": ")", "{": "}", "[": "]"}[ch]
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if binders[j] == ch:
                    depth += 1
                elif binders[j] == close:
                    depth -= 1
                j += 1
            groups.append(binders[i + 1 : j - 1].strip())
            i = j
        else:
            i += 1

    for g in groups:
        if ":" not in g:
            continue
        lhs, rhs = _split_binders_and_type(g)
        if not lhs or not rhs:
            continue
        names = [tok for tok in lhs.split() if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", tok)]
        rhs_clean = rhs.strip()
        if rhs_clean in ("Nat", "ℕ", "Int", "ℤ", "Rat", "ℚ", "Real", "ℝ", "Bool", "Prop", "Type"):
            for nm in names:
                var_types[nm] = rhs_clean
        else:
            for nm in names:
                hypotheses[nm] = rhs_clean
    return var_types, hypotheses


def _peel_leading_foralls(goal: str) -> tuple[dict[str, str], dict[str, str], str]:
    """Peel leading `∀ (x : Nat), ...` or `∀ x : Nat, ...` from a goal string."""
    var_types: dict[str, str] = {}
    hypotheses: dict[str, str] = {}
    cur = goal.strip()
    while True:
        m = re.match(r"^(?:∀|forall)\s+([^,]+),\s*(.+)$", cur, flags=re.DOTALL)
        if not m:
            break
        binder_chunk = m.group(1).strip()
        body = m.group(2).strip()
        if binder_chunk.startswith("(") or binder_chunk.startswith("{"):
            vt, hy = _parse_binders_into_context(binder_chunk)
        else:
            vt, hy = _parse_binders_into_context(f"({binder_chunk})")
        var_types.update(vt)
        hypotheses.update(hy)
        cur = body
    return var_types, hypotheses, cur


# ---------------------------------------------------------------------------
# 5. Built-In Deterministic Proof Checker & Mock Lean 4 Compiler
# ---------------------------------------------------------------------------


@dataclass
class VerificationResult:
    passed: bool
    exit_code: int
    backend_name: str
    diagnostics: DiagnosticReport
    raw_output: str
    elapsed_sec: float
    has_sorry: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


_KNOWN_LEAN4_TACTICS: frozenset[str] = frozenset(
    {
        "omega",
        "linarith",
        "nlinarith",
        "ring",
        "ring_nf",
        "norm_num",
        "positivity",
        "field_simp",
        "aesop",
        "simp",
        "simp_all",
        "simpa",
        "smt",
        "rfl",
        "trivial",
        "decide",
        "native_decide",
        "exact",
        "apply",
        "assumption",
        "intro",
        "intros",
        "constructor",
        "rw",
        "rewrite",
        "have",
        "sorry",
        "admit",
        "cases",
        "rcases",
        "obtain",
        "use",
        "left",
        "right",
        "contradiction",
        "exfalso",
        "by_contra",
        "by_cases",
        "push_neg",
        "calc",
    }
)


class DeterministicLean4MockCompiler:
    """Built-in deterministic pure-Python Lean 4 proof checker & mock compiler.

    Verifies syntax, delimiter balance, `have` hypothesis scopes, `intro`,
    `constructor` / bullet subgoals, `rw`, `exact` (emitting authentic Lean 4
    `type mismatch` and `unknown identifier` diagnostics), `omega`, `linarith`,
    `nlinarith`, `ring`, `norm_num`, `positivity`, `field_simp`, `aesop`,
    `simp_all`, `smt`, `rfl`, `trivial`, and `sorry` warnings.

    Optional `custom_verifier` hook allows callers/tests to extend or override
    specific theorem checks deterministically without sacrificing real diagnostic formatting.
    """

    backend_name: str = "builtin_deterministic_checker"

    def __init__(
        self,
        *,
        custom_verifier: Callable[[str], VerificationResult | None] | None = None,
        strict_tactic_whitelist: bool = False,
    ) -> None:
        self.custom_verifier = custom_verifier
        self.strict_tactic_whitelist = strict_tactic_whitelist

    def _check_balanced_delimiters(self, stripped: str) -> tuple[bool, int, int, str]:
        stack: list[tuple[str, int]] = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        closers = {")": "(", "]": "[", "}": "{"}
        for idx, ch in enumerate(stripped):
            if ch in pairs:
                stack.append((ch, idx))
            elif ch in closers:
                if not stack or stack[-1][0] != closers[ch]:
                    ln, col = _offset_to_line_col(stripped, idx)
                    return False, ln, col, f"unexpected token '{ch}'; mismatched delimiter"
                stack.pop()
        if stack:
            ch, idx = stack[-1]
            ln, col = _offset_to_line_col(stripped, idx)
            return False, ln, col, f"expected '{pairs[ch]}' to close '{ch}'"
        return True, 1, 0, ""

    def _format_goal_block(
        self,
        var_types: Mapping[str, str],
        hypotheses: Mapping[str, str],
        goal: str,
    ) -> str:
        lines: list[str] = []
        if var_types:
            by_type: dict[str, list[str]] = {}
            for v, t in var_types.items():
                by_type.setdefault(t, []).append(v)
            for t, vs in by_type.items():
                lines.append(f"{' '.join(vs)} : {t}")
        for hname, htype in hypotheses.items():
            lines.append(f"{hname} : {htype}")
        lines.append(f"⊢ {goal.strip()}")
        return "\n".join(lines)

    def _discharge_leaf_tactic(
        self,
        tactic_line: str,
        line_no: int,
        col_no: int,
        goal: str,
        var_types: dict[str, str],
        hypotheses: dict[str, str],
        warnings_out: list[str],
    ) -> tuple[str, list[str], str | None]:
        """Execute a single leaf tactic line on `goal`.

        Returns `(action, new_goals, error_diagnostic_or_None)` where `action` is
        `"closed"`, `"transformed"`, `"sorry"`, or `"error"`.
        """
        t = tactic_line.strip()
        if not t:
            return "transformed", [goal], None

        # Strip optional bullet `·` or `•`
        if t.startswith("·") or t.startswith("•"):
            t = t[1:].strip()
            if not t:
                return "transformed", [goal], None

        # Handle `sorry` / `admit` (compiles with Lean 4 warning!)
        if t in ("sorry", "admit"):
            warnings_out.append(f"<stdin>:{line_no}:{col_no}: warning: declaration uses 'sorry'")
            return "sorry", [], None

        # Parse tactic head and argument tail
        head_m = re.match(r"^([A-Za-z_][A-Za-z0-9_']*)\b(.*)$", t)
        if not head_m:
            err = f"<stdin>:{line_no}:{col_no}: error: unexpected syntax in tactic '{t}'"
            return "error", [goal], err

        head = head_m.group(1)
        arg = head_m.group(2).strip()

        if head not in _KNOWN_LEAN4_TACTICS:
            err = f"<stdin>:{line_no}:{col_no}: error: unknown tactic '{head}'"
            return "error", [goal], err

        # `intro` / `intros`
        if head in ("intro", "intros"):
            g_cur = goal.strip()
            names = arg.split() if arg else []
            vt, hy, remainder = _peel_leading_foralls(g_cur)
            if vt or hy:
                var_types.update(vt)
                hypotheses.update(hy)
                return "transformed", [remainder], None
            # Peel implication `P -> Q` / `P → Q`
            node = _try_parse_expr(g_cur)
            if node is not None and node.kind == "imp" and node.left is not None and node.right is not None:
                h_name = names[0] if names else f"h_intro_{line_no}"
                hypotheses[h_name] = _expr_to_str(node.left)
                return "transformed", [_expr_to_str(node.right)], None
            return "transformed", [g_cur], None

        # `constructor` splits `P ∧ Q` into `[P, Q]`
        if head == "constructor":
            node = _try_parse_expr(goal)
            if node is not None and node.kind == "and" and node.left is not None and node.right is not None:
                return "transformed", [_expr_to_str(node.left), _expr_to_str(node.right)], None
            gblock = self._format_goal_block(var_types, hypotheses, goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'constructor' failed, target is not an inductive conjunction\n{gblock}",
            )

        # `rw [h]` / `rewrite [h]`
        if head in ("rw", "rewrite"):
            bm = re.match(r"^\[(.+)\]$", arg)
            if not bm:
                return (
                    "error",
                    [goal],
                    f"<stdin>:{line_no}:{col_no}: error: tactic '{head}' expected bracketed rules `[h]`",
                )
            cur_goal = goal
            for rule in bm.group(1).split(","):
                r = rule.strip()
                rev = False
                if r.startswith("←") or r.startswith("<-"):
                    rev = True
                    r = r.lstrip("←<-").strip()
                if r not in hypotheses:
                    return (
                        "error",
                        [goal],
                        f"<stdin>:{line_no}:{col_no}: error: unknown identifier '{r}'",
                    )
                hn = _try_parse_expr(hypotheses[r])
                if hn is None or hn.kind != "cmp" or hn.value != "=" or hn.left is None or hn.right is None:
                    return (
                        "error",
                        [goal],
                        f"<stdin>:{line_no}:{col_no}: error: tactic '{head}' failed, '{r}' is not an equality",
                    )
                src_s = _expr_to_str(hn.right if rev else hn.left)
                dst_s = _expr_to_str(hn.left if rev else hn.right)
                # Strip outer parens for clean token replacement
                src_raw = hypotheses[r].split("=", 1)[1 if rev else 0].strip()
                dst_raw = hypotheses[r].split("=", 1)[0 if rev else 1].strip()
                if src_raw in cur_goal:
                    cur_goal = cur_goal.replace(src_raw, f"({dst_raw})", 1)
                elif src_s in cur_goal:
                    cur_goal = cur_goal.replace(src_s, dst_s, 1)
                else:
                    return (
                        "error",
                        [goal],
                        f"<stdin>:{line_no}:{col_no}: error: tactic '{head}' failed, did not find instance of '{src_raw}' in goal\n"
                        + self._format_goal_block(var_types, hypotheses, cur_goal),
                    )
            return "transformed", [cur_goal], None

        # `exact <term>`
        if head == "exact":
            term = arg.strip()
            if not term:
                return (
                    "error",
                    [goal],
                    f"<stdin>:{line_no}:{col_no}: error: expected term after 'exact'",
                )
            if term == "trivial" and goal.strip() == "True":
                return "closed", [], None
            if term == "rfl" and _prove_ring_goal(goal):
                return "closed", [], None
            if term in hypotheses:
                h_canon = _canonicalize_tokens(hypotheses[term])
                g_canon = _canonicalize_tokens(goal)
                if h_canon == g_canon:
                    return "closed", [], None
                # Also allow structural AST equivalence for parenthesized formulas
                hn = _try_parse_expr(hypotheses[term])
                gn = _try_parse_expr(goal)
                if hn is not None and gn is not None and _canonicalize_tokens(_expr_to_str(hn)) == _canonicalize_tokens(_expr_to_str(gn)):
                    return "closed", [], None
                return (
                    "error",
                    [goal],
                    (
                        f"<stdin>:{line_no}:{col_no}: error: type mismatch\n"
                        f"  {term}\n"
                        f"has type\n"
                        f"  {hypotheses[term]} : Prop\n"
                        f"but is expected to have type\n"
                        f"  {goal.strip()} : Prop"
                    ),
                )
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", term):
                return (
                    "error",
                    [goal],
                    f"<stdin>:{line_no}:{col_no}: error: unknown identifier '{term}'",
                )
            # Compound expression fallback: check exact match or fail with type mismatch
            return (
                "error",
                [goal],
                (
                    f"<stdin>:{line_no}:{col_no}: error: type mismatch\n"
                    f"  {term}\n"
                    f"has type\n"
                    f"  ?m.1 : Prop\n"
                    f"but is expected to have type\n"
                    f"  {goal.strip()} : Prop"
                ),
            )

        # `assumption`
        if head == "assumption":
            g_canon = _canonicalize_tokens(goal)
            for htype in hypotheses.values():
                if _canonicalize_tokens(htype) == g_canon:
                    return "closed", [], None
            gblock = self._format_goal_block(var_types, hypotheses, goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'assumption' failed\n{gblock}",
            )

        # `rfl`
        if head == "rfl":
            node = _try_parse_expr(goal)
            if node is not None and node.kind == "cmp" and node.value == "=" and node.left is not None and node.right is not None:
                if _canonicalize_tokens(_expr_to_str(node.left)) == _canonicalize_tokens(_expr_to_str(node.right)):
                    return "closed", [], None
                if _prove_norm_num_goal(goal):
                    return "closed", [], None
            gblock = self._format_goal_block(var_types, hypotheses, goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'rfl' failed, equality is not definitionally reflexive\n{gblock}",
            )

        # `trivial`
        if head == "trivial":
            if goal.strip() == "True" or _prove_norm_num_goal(goal):
                return "closed", [], None
            g_canon = _canonicalize_tokens(goal)
            if any(_canonicalize_tokens(ht) == g_canon for ht in hypotheses.values()):
                return "closed", [], None
            gblock = self._format_goal_block(var_types, hypotheses, goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'trivial' failed\n{gblock}",
            )

        # `decide` / `native_decide`
        if head in ("decide", "native_decide"):
            if _prove_norm_num_goal(goal) or goal.strip() == "True":
                return "closed", [], None
            gblock = self._format_goal_block(var_types, hypotheses, goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic '{head}' failed to evaluate proposition\n{gblock}",
            )

        # Peel implicit leading `∀` for symbolic hammer tactics
        vt_extra, hy_extra, peeled_goal = _peel_leading_foralls(goal)
        eff_vars = dict(var_types)
        eff_vars.update(vt_extra)
        eff_hyps = dict(hypotheses)
        eff_hyps.update(hy_extra)

        # `omega`: Nat/Int linear arithmetic
        if head == "omega":
            if _prove_linear_goal(peeled_goal, eff_hyps, eff_vars, require_integer_domain=True):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'omega' failed, could not prove the goal:\n{gblock}",
            )

        # `linarith` (with optional `[h1, h2]` extra hints)
        if head == "linarith":
            if arg:
                hm = re.match(r"^\[(.+)\]$", arg)
                if hm:
                    for htok in hm.group(1).split(","):
                        hn = htok.strip()
                        if hn and hn not in eff_hyps and not _try_parse_expr(hn):
                            return (
                                "error",
                                [goal],
                                f"<stdin>:{line_no}:{col_no}: error: unknown identifier '{hn}'",
                            )
            if _prove_linear_goal(peeled_goal, eff_hyps, eff_vars, require_integer_domain=False):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'linarith' failed, failed to find contradiction\n{gblock}",
            )

        # `nlinarith`
        if head == "nlinarith":
            if _prove_nlinarith_goal(peeled_goal, eff_hyps, eff_vars):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'nlinarith' failed\n{gblock}",
            )

        # `ring` / `ring_nf`
        if head in ("ring", "ring_nf"):
            if _prove_ring_goal(peeled_goal):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic '{head}' failed, expressions are not polynomially equal\n{gblock}",
            )

        # `norm_num`
        if head == "norm_num":
            if _prove_norm_num_goal(peeled_goal):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'norm_num' failed, could not close goal numerically\n{gblock}",
            )

        # `positivity`
        if head == "positivity":
            if _prove_positivity_goal(peeled_goal, eff_hyps, eff_vars):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'positivity' failed, not a positivity goal\n{gblock}",
            )

        # `field_simp`
        if head == "field_simp":
            if _prove_field_simp_goal(peeled_goal):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'field_simp' failed\n{gblock}",
            )

        # `aesop` / `simp` / `simp_all` / `simpa`
        if head in ("aesop", "simp", "simp_all", "simpa"):
            if head == "simpa" and arg.startswith("using "):
                uterm = arg[len("using ") :].strip()
                if uterm in eff_hyps and _canonicalize_tokens(eff_hyps[uterm]) == _canonicalize_tokens(peeled_goal):
                    return "closed", [], None
            if (
                peeled_goal.strip() == "True"
                or _prove_prop_tautology(peeled_goal, eff_hyps)
                or _prove_norm_num_goal(peeled_goal)
                or _prove_ring_goal(peeled_goal)
            ):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic '{head}' failed to close goal\n{gblock}",
            )

        # `smt` (Lean-SMT leaf discharger)
        if head == "smt":
            if (
                _prove_linear_goal(peeled_goal, eff_hyps, eff_vars, require_integer_domain=False)
                or _prove_ring_goal(peeled_goal)
                or _prove_prop_tautology(peeled_goal, eff_hyps)
                or _prove_norm_num_goal(peeled_goal)
            ):
                return "closed", [], None
            gblock = self._format_goal_block(eff_vars, eff_hyps, peeled_goal)
            return (
                "error",
                [goal],
                f"<stdin>:{line_no}:{col_no}: error: tactic 'smt' failed, solver returned unknown/sat\n{gblock}",
            )

        gblock = self._format_goal_block(var_types, hypotheses, goal)
        return (
            "error",
            [goal],
            f"<stdin>:{line_no}:{col_no}: error: tactic '{head}' failed\n{gblock}",
        )

    def _execute_tactic_block(
        self,
        lines_with_nums: list[tuple[int, str]],
        goal: str,
        var_types: dict[str, str],
        hypotheses: dict[str, str],
        errors_out: list[str],
        warnings_out: list[str],
    ) -> bool:
        """Execute a Lean 4 tactic block (supporting `have`, `;`, `constructor` + `·` bullets)."""
        goals: list[str] = [goal.strip()]
        local_vars = dict(var_types)
        local_hyps = dict(hypotheses)
        idx = 0
        steps = 0
        n = len(lines_with_nums)

        while idx < n:
            steps += 1
            if steps > _MAX_TACTIC_STEPS:
                errors_out.append(
                    f"<stdin>:{lines_with_nums[idx][0]}:0: error: (deterministic) timeout in tactic execution"
                )
                return False

            ln_no, raw_ln = lines_with_nums[idx]
            stripped_ln = raw_ln.strip()
            if not stripped_ln:
                idx += 1
                continue

            indent = len(raw_ln) - len(raw_ln.lstrip(" "))

            # Handle `have <name> : <type> := by ...` or `have <name> : <type> := <term>`
            have_m = re.match(
                r"^have\s+([A-Za-z_][A-Za-z0-9_']*)?\s*:\s*(.+?)\s*:=\s*(.*)$",
                stripped_ln,
            )
            if have_m:
                h_name = (have_m.group(1) or f"_have_{ln_no}").strip()
                h_type = have_m.group(2).strip()
                h_rhs = have_m.group(3).strip()

                sub_lines: list[tuple[int, str]] = []
                if h_rhs == "by":
                    idx += 1
                    while idx < n:
                        sub_ln_no, sub_raw = lines_with_nums[idx]
                        if not sub_raw.strip():
                            idx += 1
                            continue
                        sub_indent = len(sub_raw) - len(sub_raw.lstrip(" "))
                        if sub_indent > indent:
                            sub_lines.append((sub_ln_no, sub_raw))
                            idx += 1
                        else:
                            break
                elif h_rhs.startswith("by ") or h_rhs.startswith("by\t"):
                    inline_tac = h_rhs[2:].strip()
                    sub_lines.append((ln_no, " " * (indent + 2) + inline_tac))
                    idx += 1
                else:
                    # Term proof `have h : P := term` -> check as `exact <term>` (or `sorry`)
                    tac_str = h_rhs if h_rhs in ("sorry", "admit") else f"exact {h_rhs}"
                    sub_lines.append((ln_no, " " * (indent + 2) + tac_str))
                    idx += 1

                ok_sub = self._execute_tactic_block(
                    sub_lines,
                    h_type,
                    local_vars,
                    local_hyps,
                    errors_out,
                    warnings_out,
                )
                if not ok_sub:
                    return False
                local_hyps[h_name] = h_type
                continue

            # Split semicolon-chained tactics (`intro x; omega`)
            if not goals:
                errors_out.append(
                    f"<stdin>:{ln_no}:{indent}: error: no goals to be solved"
                )
                return False

            # Handle bulleted subgoal blocks `· <tac>` (consumes indented lines for the active goal)
            if stripped_ln.startswith("·") or stripped_ln.startswith("•"):
                bullet_indent = indent
                first_tac = stripped_ln[1:].strip()
                bullet_lines: list[tuple[int, str]] = []
                if first_tac:
                    bullet_lines.append((ln_no, " " * (bullet_indent + 2) + first_tac))
                idx += 1
                while idx < n:
                    s_ln_no, s_raw = lines_with_nums[idx]
                    if not s_raw.strip():
                        idx += 1
                        continue
                    s_indent = len(s_raw) - len(s_raw.lstrip(" "))
                    if s_indent > bullet_indent:
                        bullet_lines.append((s_ln_no, s_raw))
                        idx += 1
                    else:
                        break
                active_goal = goals.pop(0)
                ok_b = self._execute_tactic_block(
                    bullet_lines,
                    active_goal,
                    local_vars,
                    local_hyps,
                    errors_out,
                    warnings_out,
                )
                if not ok_b:
                    return False
                continue

            # Execute single line (splitting on `;` outside brackets)
            parts = [p.strip() for p in stripped_ln.split(";") if p.strip()]
            for part in parts:
                if not goals:
                    errors_out.append(f"<stdin>:{ln_no}:{indent}: error: no goals to be solved")
                    return False
                cur_goal = goals.pop(0)
                action, new_goals, err = self._discharge_leaf_tactic(
                    part,
                    ln_no,
                    indent,
                    cur_goal,
                    local_vars,
                    local_hyps,
                    warnings_out,
                )
                if action == "error":
                    if err:
                        errors_out.append(err)
                    return False
                if new_goals:
                    goals = new_goals + goals
            idx += 1

        if goals:
            last_ln = lines_with_nums[-1][0] if lines_with_nums else 1
            gblock = self._format_goal_block(local_vars, local_hyps, goals[0])
            errors_out.append(f"<stdin>:{last_ln}:0: error: unsolved goals\n{gblock}")
            return False

        return True

    def verify(self, code: str) -> VerificationResult:
        """Type-check & verify a Lean 4 snippet deterministically in pure Python."""
        t0 = time.monotonic()
        if self.custom_verifier is not None:
            override = self.custom_verifier(code)
            if override is not None:
                return override

        stripped, lex_meta = strip_lean4_comments_and_strings(code, mask_strings=True)
        errors: list[str] = []
        warnings: list[str] = []

        if lex_meta["unclosed_block_comment"]:
            errors.append(f"<stdin>:{len(code.splitlines()) or 1}:0: error: unclosed comment '/-'")
        if lex_meta["unclosed_string"]:
            errors.append(f"<stdin>:{len(code.splitlines()) or 1}:0: error: unclosed string literal")

        ok_bal, b_ln, b_col, b_msg = self._check_balanced_delimiters(stripped)
        if not ok_bal:
            errors.append(f"<stdin>:{b_ln}:{b_col}: error: {b_msg}")

        decls = extract_lean4_declarations(code)
        if not decls and not errors:
            errors.append("<stdin>:1:0: error: no Lean 4 theorem/lemma/example declaration found")

        if not errors:
            # Verify every theorem/lemma/example declaration in file order
            prior_lemmas: dict[str, str] = {}
            for d in decls:
                if d.keyword not in ("theorem", "lemma", "example"):
                    continue
                if not d.goal_type.strip():
                    errors.append(
                        f"<stdin>:{d.start_line}:0: error: missing proposition type after ':' in `{d.name or d.keyword}`"
                    )
                    continue
                if d.body_start_offset >= d.body_end_offset:
                    errors.append(
                        f"<stdin>:{d.start_line}:0: error: missing proof body after ':=' in `{d.name or d.keyword}`"
                    )
                    continue

                var_types, hypotheses = _parse_binders_into_context(d.binders)
                for lname, ltype in prior_lemmas.items():
                    hypotheses.setdefault(lname, ltype)

                # Extract stripped proof body lines with exact 1-based source line numbers
                body_stripped = stripped[d.body_start_offset : d.body_end_offset]
                body_start_line, _ = _offset_to_line_col(code, d.body_start_offset)
                body_lines = [
                    (body_start_line + offset_i, ln)
                    for offset_i, ln in enumerate(body_stripped.splitlines())
                ]

                if not d.uses_by:
                    # Term-mode proof: treat trimmed term as `exact <term>` (or `sorry`)
                    term_body = body_stripped.strip()
                    if term_body in ("sorry", "admit"):
                        body_lines = [(body_start_line, f"  {term_body}")]
                    else:
                        body_lines = [(body_start_line, f"  exact {term_body}")]

                self._execute_tactic_block(
                    body_lines,
                    d.goal_type,
                    var_types,
                    hypotheses,
                    errors,
                    warnings,
                )
                if d.name:
                    prior_lemmas[d.name] = d.goal_type

        raw_output = "\n".join(warnings + errors)
        diag_report = parse_lean4_diagnostics(raw_output)
        has_sorry = diag_report.has_sorry_warning
        passed = (len(errors) == 0) and (not diag_report.has_errors)
        elapsed = time.monotonic() - t0
        return VerificationResult(
            passed=passed,
            exit_code=0 if passed else 1,
            backend_name=self.backend_name,
            diagnostics=diag_report,
            raw_output=raw_output,
            elapsed_sec=elapsed,
            has_sorry=has_sorry,
            metadata={"declarations_checked": len(decls)},
        )


# ---------------------------------------------------------------------------
# 6. Pluggable Verifier Backends (Local `lean --stdin` & Kimina HTTP Client)
# ---------------------------------------------------------------------------


class LocalLeanSubprocessVerifier:
    """Real local `lean --stdin` / `lake env lean --stdin` subprocess verifier (`shell=False`)."""

    backend_name: str = "local_lean4_subprocess"

    def __init__(
        self,
        *,
        lean_path: str | None = None,
        lake_path: str | None = None,
        project_dir: str | Path | None = None,
        timeout_sec: float = DEFAULT_VERIFIER_TIMEOUT_SEC,
    ) -> None:
        self.lean_path = lean_path or shutil.which("lean")
        self.lake_path = lake_path or shutil.which("lake")
        self.project_dir = Path(project_dir) if project_dir else None
        self.timeout_sec = float(timeout_sec)

    def is_available(self) -> bool:
        return bool(self.lean_path or self.lake_path)

    def _build_cmd(self) -> list[str]:
        if self.project_dir and self.lake_path:
            if (self.project_dir / "lakefile.lean").exists() or (self.project_dir / "lakefile.toml").exists():
                return [self.lake_path, "env", "lean", "--stdin"]
        if self.lean_path:
            return [self.lean_path, "--stdin"]
        if self.lake_path:
            return [self.lake_path, "env", "lean", "--stdin"]
        raise FileNotFoundError("Neither `lean` nor `lake` executable was found on PATH.")

    def verify(self, code: str) -> VerificationResult:
        t0 = time.monotonic()
        cmd = self._build_cmd()
        try:
            proc = subprocess.run(
                cmd,
                input=code,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                cwd=str(self.project_dir) if self.project_dir else None,
                shell=False,
                check=False,
            )
            combined = "\n".join(p for p in (proc.stdout, proc.stderr) if p).strip()
            diag_report = parse_lean4_diagnostics(combined)
            passed = proc.returncode == 0 and not diag_report.has_errors
            return VerificationResult(
                passed=passed,
                exit_code=int(proc.returncode),
                backend_name=self.backend_name,
                diagnostics=diag_report,
                raw_output=combined,
                elapsed_sec=time.monotonic() - t0,
                has_sorry=diag_report.has_sorry_warning,
                metadata={"command": cmd},
            )
        except subprocess.TimeoutExpired as exc:
            msg = f"<stdin>:1:0: error: Lean 4 verification timed out after {self.timeout_sec:.1f}s"
            diag_report = parse_lean4_diagnostics(msg)
            return VerificationResult(
                passed=False,
                exit_code=124,
                backend_name=self.backend_name,
                diagnostics=diag_report,
                raw_output=msg,
                elapsed_sec=time.monotonic() - t0,
                has_sorry=False,
                metadata={"command": cmd, "timeout_sec": self.timeout_sec, "error": str(exc)},
            )


class KiminaLeanServerClient:
    """Stdlib HTTP client for `Kimina Lean Server` (arXiv:2504.21230, `POST /api/check`)."""

    backend_name: str = "kimina_lean_server"

    def __init__(
        self,
        base_url: str = DEFAULT_KIMINA_URL,
        *,
        api_key: str | None = None,
        timeout_sec: float = DEFAULT_VERIFIER_TIMEOUT_SEC,
        endpoint_path: str = "/api/check",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_sec = float(timeout_sec)
        self.endpoint_path = endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"DeepSeek1214-Lean4Prover/{PROVER_ENGINE_VERSION}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health(self, *, timeout_sec: float = 3.0) -> dict[str, Any]:
        """Check Kimina Lean Server `/health` endpoint."""
        url = f"{self.base_url}/health"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return {"reachable": True, "status_code": resp.status, "body": body[:500]}
        except Exception as exc:
            return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}

    def check_batch(
        self,
        snippets: Sequence[Mapping[str, str]],
        *,
        timeout_sec: float | None = None,
    ) -> list[VerificationResult]:
        """Submit one or more Lean 4 snippets to `POST /api/check`."""
        t0 = time.monotonic()
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.timeout_sec)
        url = f"{self.base_url}{self.endpoint_path}"

        normalized_snippets = [
            {
                "id": str(s.get("id") or f"snippet_{i}"),
                "code": str(s["code"]),
            }
            for i, s in enumerate(snippets)
        ]
        payload = {
            "snippets": normalized_snippets,
            "timeout": eff_timeout,
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body_bytes, headers=self._headers(), method="POST")

        try:
            with urllib.request.urlopen(req, timeout=eff_timeout + 5.0) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
                status_code = int(resp.status)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            msg = f"<kimina>:1:0: error: Kimina HTTP {exc.code}: {err_body[:400]}"
            diag = parse_lean4_diagnostics(msg)
            elapsed = time.monotonic() - t0
            return [
                VerificationResult(
                    passed=False,
                    exit_code=int(exc.code),
                    backend_name=self.backend_name,
                    diagnostics=diag,
                    raw_output=msg,
                    elapsed_sec=elapsed,
                    has_sorry=False,
                    metadata={"url": url, "http_status": exc.code},
                )
                for _ in normalized_snippets
            ]
        except Exception as exc:
            msg = f"<kimina>:1:0: error: Kimina connection failed ({type(exc).__name__}: {exc})"
            diag = parse_lean4_diagnostics(msg)
            elapsed = time.monotonic() - t0
            return [
                VerificationResult(
                    passed=False,
                    exit_code=1,
                    backend_name=self.backend_name,
                    diagnostics=diag,
                    raw_output=msg,
                    elapsed_sec=elapsed,
                    has_sorry=False,
                    metadata={"url": url, "error": str(exc)},
                )
                for _ in normalized_snippets
            ]

        elapsed = time.monotonic() - t0
        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError:
            diag = parse_lean4_diagnostics(raw_body)
            passed = status_code == 200 and not diag.has_errors
            return [
                VerificationResult(
                    passed=passed,
                    exit_code=0 if passed else 1,
                    backend_name=self.backend_name,
                    diagnostics=diag,
                    raw_output=raw_body,
                    elapsed_sec=elapsed,
                    has_sorry=diag.has_sorry_warning,
                    metadata={"url": url, "http_status": status_code},
                )
                for _ in normalized_snippets
            ]

        results_list = parsed.get("results") if isinstance(parsed, dict) else None
        if not isinstance(results_list, list):
            # Single-response shape fallback
            results_list = [parsed]

        out: list[VerificationResult] = []
        for idx, item in enumerate(results_list):
            diag = parse_lean4_diagnostics({"results": [item]} if isinstance(item, dict) else item)
            item_err = item.get("error") if isinstance(item, dict) else None
            explicit_passed = item.get("passed") if isinstance(item, dict) else None
            if explicit_passed is False:
                passed = False
            else:
                passed = (status_code == 200) and (not diag.has_errors) and (not item_err)
            out.append(
                VerificationResult(
                    passed=passed,
                    exit_code=0 if passed else 1,
                    backend_name=self.backend_name,
                    diagnostics=diag,
                    raw_output=diag.raw_text or raw_body,
                    elapsed_sec=float(item.get("time", elapsed)) if isinstance(item, dict) else elapsed,
                    has_sorry=diag.has_sorry_warning,
                    metadata={
                        "url": url,
                        "http_status": status_code,
                        "custom_id": item.get("custom_id") if isinstance(item, dict) else f"snippet_{idx}",
                    },
                )
            )
        return out

    def verify(self, code: str, *, snippet_id: str | None = None) -> VerificationResult:
        sid = snippet_id or f"proof_{uuid.uuid4().hex[:8]}"
        results = self.check_batch([{"id": sid, "code": code}])
        return results[0]


class CallableVerifierAdapter:
    """Wraps a plain callable `fn(code) -> VerificationResult | dict | tuple[bool, str]`."""

    def __init__(self, fn: Callable[[str], Any], *, backend_name: str = "callable_verifier") -> None:
        self.fn = fn
        self.backend_name = backend_name

    def verify(self, code: str) -> VerificationResult:
        t0 = time.monotonic()
        res = self.fn(code)
        elapsed = time.monotonic() - t0
        if isinstance(res, VerificationResult):
            return res
        if isinstance(res, tuple) and len(res) >= 2:
            passed = bool(res[0])
            raw = str(res[1])
            diag = parse_lean4_diagnostics(raw)
            return VerificationResult(
                passed=passed and not diag.has_errors,
                exit_code=0 if (passed and not diag.has_errors) else 1,
                backend_name=self.backend_name,
                diagnostics=diag,
                raw_output=raw,
                elapsed_sec=elapsed,
                has_sorry=diag.has_sorry_warning,
            )
        if isinstance(res, Mapping):
            raw = str(res.get("raw_output", res.get("stderr", res.get("output", ""))))
            diag = parse_lean4_diagnostics(res if ("messages" in res or "results" in res) else raw)
            passed = bool(res.get("passed", not diag.has_errors)) and not diag.has_errors
            exit_code = int(res.get("exit_code", 0 if passed else 1))
            return VerificationResult(
                passed=passed and exit_code == 0,
                exit_code=exit_code,
                backend_name=str(res.get("backend_name", self.backend_name)),
                diagnostics=diag,
                raw_output=raw or diag.raw_text,
                elapsed_sec=float(res.get("elapsed_sec", elapsed)),
                has_sorry=bool(res.get("has_sorry", diag.has_sorry_warning)),
            )
        raise TypeError(f"Unsupported verifier callable return type: {type(res).__name__}")


def _coerce_verifier(verifier: Any | None) -> Any:
    if verifier is None:
        return DeterministicLean4MockCompiler()
    if hasattr(verifier, "verify") and callable(verifier.verify):
        return verifier
    if callable(verifier):
        return CallableVerifierAdapter(verifier)
    raise TypeError("`verifier` must implement `.verify(code)` or be callable.")


def detect_lean4_environment(
    *,
    kimina_url: str | None = None,
    probe_kimina: bool = False,
) -> dict[str, Any]:
    """Auto-detect local `lean` / `lake` / `elan` / `z3` binaries & Kimina Lean Server URL."""
    lean_bin = shutil.which("lean")
    lake_bin = shutil.which("lake")
    elan_bin = shutil.which("elan")
    z3_bin = shutil.which("z3")

    env_kimina = (
        kimina_url
        or os.environ.get("KIMINA_LEAN_SERVER_URL")
        or os.environ.get("LEAN4_SERVER_URL")
        or ""
    ).strip() or None

    kimina_health: dict[str, Any] | None = None
    if env_kimina and probe_kimina:
        kimina_health = KiminaLeanServerClient(env_kimina).health(timeout_sec=2.0)

    lean_version: str | None = None
    if lean_bin:
        try:
            proc = subprocess.run(
                [lean_bin, "--version"],
                capture_output=True,
                text=True,
                timeout=5.0,
                shell=False,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                lean_version = proc.stdout.strip().splitlines()[0]
        except Exception:
            lean_version = None

    if env_kimina and (kimina_health is None or kimina_health.get("reachable")):
        recommended = "kimina_lean_server"
    elif lean_bin or lake_bin:
        recommended = "local_lean4_subprocess"
    else:
        recommended = "builtin_deterministic_checker"

    return {
        "lean_path": lean_bin,
        "lean_version": lean_version,
        "lake_path": lake_bin,
        "elan_path": elan_bin,
        "z3_path": z3_bin,
        "kimina_url": env_kimina,
        "kimina_health": kimina_health,
        "prover_api_url": os.environ.get("LEAN4_PROVER_API_URL") or os.environ.get("LLAMA_SERVER_URL"),
        "recommended_backend": recommended,
        "builtin_checker_available": True,
    }


def build_verifier_backend(
    backend: str = "auto",
    *,
    kimina_url: str | None = None,
    api_key: str | None = None,
    project_dir: str | Path | None = None,
    timeout_sec: float = DEFAULT_VERIFIER_TIMEOUT_SEC,
) -> Any:
    """Instantiate the requested verifier backend (`auto`, `kimina`, `local`, `builtin`)."""
    mode = (backend or "auto").strip().lower()
    if mode in ("builtin", "mock", "deterministic", "builtin_deterministic_checker"):
        return DeterministicLean4MockCompiler()
    if mode in ("kimina", "kimina_lean_server", "http"):
        url = kimina_url or os.environ.get("KIMINA_LEAN_SERVER_URL") or DEFAULT_KIMINA_URL
        return KiminaLeanServerClient(url, api_key=api_key, timeout_sec=timeout_sec)
    if mode in ("local", "subprocess", "lean", "local_lean4_subprocess"):
        v = LocalLeanSubprocessVerifier(project_dir=project_dir, timeout_sec=timeout_sec)
        if not v.is_available():
            raise FileNotFoundError("Requested `local` Lean 4 verifier, but `lean`/`lake` not found on PATH.")
        return v
    if mode == "auto":
        env = detect_lean4_environment(kimina_url=kimina_url, probe_kimina=False)
        if env["kimina_url"]:
            return KiminaLeanServerClient(env["kimina_url"], api_key=api_key, timeout_sec=timeout_sec)
        if env["lean_path"] or env["lake_path"]:
            return LocalLeanSubprocessVerifier(
                lean_path=env["lean_path"],
                lake_path=env["lake_path"],
                project_dir=project_dir,
                timeout_sec=timeout_sec,
            )
        return DeterministicLean4MockCompiler()
    raise ValueError(f"Unknown verifier backend '{backend}'; expected auto, kimina, local, or builtin.")


# ---------------------------------------------------------------------------
# 7. Pluggable Prover Backend (OpenAI `llama-server` / Goedel-Prover-V2 / Callables)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProverTurn:
    """Structured context delivered to a prover backend on each generation/repair round."""

    theorem_statement: str
    round_index: int
    prompt: str
    messages: list[dict[str, str]]
    previous_code: str | None = None
    diagnostics: DiagnosticReport | None = None
    integrity_report: ProofIntegrityReport | None = None
    feedback_text: str = ""
    mode: str = "whole_proof"


_CODE_FENCE_RE = re.compile(r"```(?:lean4|lean)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def extract_lean4_code_from_response(response_text: str, target_statement: str | None = None) -> str:
    """Extract Lean 4 proof code from an LLM response (fenced or raw).

    If the model emitted a full `theorem`/`lemma`/`example` declaration, return it
    verbatim so `audit_lean4_proof_integrity` catches any header tampering!
    If the model emitted ONLY a tactic body (no declaration keyword), wrap it
    under `target_statement`'s exact header.
    """
    text = str(response_text or "").strip()
    if not text:
        return ""

    fences = _CODE_FENCE_RE.findall(text)
    candidate = fences[-1].strip() if fences else text

    # Check if candidate already contains a theorem/lemma/example/axiom/def declaration
    decls = extract_lean4_declarations(candidate)
    if decls:
        return candidate

    # Otherwise, wrap raw tactic body under the exact target statement header
    if target_statement and target_statement.strip():
        header_info = canonicalize_lean4_header(target_statement)
        if header_info["found"]:
            target_decls = extract_lean4_declarations(target_statement)
            td = [d for d in target_decls if d.keyword in ("theorem", "lemma", "example")][-1]
            preamble = _extract_preamble_before_declaration(target_statement, td)
            indented_body = "\n".join(
                ("  " + ln if ln.strip() else "") for ln in candidate.splitlines()
            )
            head = f"{td.raw_header} := by\n{indented_body}"
            return f"{preamble}\n\n{head}".strip() if preamble else head
    return candidate


class OpenAIProverClient:
    """Pure-stdlib OpenAI `/v1/chat/completions` client for `llama-server` / Goedel-Prover-V2 / ExoCore-Local-LLM."""

    def __init__(
        self,
        base_url: str = DEFAULT_PROVER_API_URL,
        *,
        model: str = "goedel-prover-v2-8b",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC,
        raw_exocore_mode: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.raw_exocore_mode = bool(raw_exocore_mode)

    def generate(self, turn: ProverTurn) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"DeepSeek1214-Lean4Prover/{PROVER_ENGINE_VERSION}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.raw_exocore_mode:
            headers["X-ExoCore-Mode"] = "raw"

        payload = {
            "model": self.model,
            "messages": turn.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI prover response contained no choices.")
        msg = choices[0].get("message") or {}
        return str(msg.get("content", ""))

    def __call__(self, turn: ProverTurn) -> str:
        return self.generate(turn)


def _invoke_prover_backend(prover_backend: Any, turn: ProverTurn) -> str:
    """Dispatch `ProverTurn` to an `OpenAIProverClient`, method `.generate`, or test callable."""
    if prover_backend is None:
        raise ValueError("No `prover_backend` provided for LLM proof synthesis.")
    if hasattr(prover_backend, "generate") and callable(prover_backend.generate):
        return str(prover_backend.generate(turn))
    if not callable(prover_backend):
        raise TypeError("`prover_backend` must be callable or implement `.generate(turn)`.")

    sig = inspect.signature(prover_backend)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())

    if len(pos_params) == 1 and not has_varargs:
        pname = pos_params[0].name.lower()
        if pname in ("turn", "ctx", "context", "req", "request"):
            return str(prover_backend(turn))
        if pname == "messages":
            return str(prover_backend(turn.messages))
        return str(prover_backend(turn.prompt))

    if len(pos_params) == 2 and not has_varargs:
        feedback_dict = {
            "round_index": turn.round_index,
            "theorem_statement": turn.theorem_statement,
            "previous_code": turn.previous_code,
            "diagnostics": turn.diagnostics.to_dict() if turn.diagnostics else None,
            "integrity": turn.integrity_report.to_dict() if turn.integrity_report else None,
            "feedback_text": turn.feedback_text,
            "mode": turn.mode,
        }
        return str(prover_backend(turn.prompt, feedback_dict))

    if len(pos_params) >= 3:
        diags = turn.diagnostics.diagnostics if turn.diagnostics else []
        return str(prover_backend(turn.prompt, turn.round_index, diags))

    return str(prover_backend(turn))


# ---------------------------------------------------------------------------
# 8. Tamper-Evident SHA-256 Proof Certificate (`seal_proof_certificate`, `verify_proof_certificate`)
# ---------------------------------------------------------------------------


def seal_proof_certificate(
    *,
    target_statement: str,
    verified_proof: str,
    audit_report: ProofIntegrityReport,
    verification: VerificationResult,
    method: str,
    llm_calls: int,
    repair_rounds_used: int = 0,
    subgoals_solved: int = 0,
    allow_native_decide: bool = False,
) -> dict[str, Any]:
    """Seal a tamper-evident SHA-256 Proof Certificate ONLY for kernel-checked, audit-clean proofs."""
    if not audit_report.passed:
        raise ValueError(
            f"Cannot seal certificate: anti-cheat audit failed ({audit_report.violation_codes})."
        )
    if not verification.passed or verification.exit_code != 0 or verification.has_sorry:
        raise ValueError("Cannot seal certificate: verifier did not pass cleanly with exit_code=0 and zero sorry.")

    header_info = canonicalize_lean4_header(target_statement)
    payload: dict[str, Any] = {
        "schema_version": CERTIFICATE_SCHEMA_VERSION,
        "engine_version": PROVER_ENGINE_VERSION,
        "certificate_id": f"lean4cert-{uuid.uuid4().hex[:16]}",
        "issued_at_utc": _utc_now_iso(),
        "status": "VERIFIED",
        "theorem_name": header_info["name"] or audit_report.theorem_name,
        "canonical_header": header_info["canonical_signature"],
        "target_statement": target_statement,
        "target_statement_sha256": _sha256_text(target_statement),
        "verified_proof": verified_proof,
        "verified_proof_sha256": _sha256_text(verified_proof),
        "audit_passed": True,
        "allow_native_decide": bool(allow_native_decide),
        "verifier_backend": verification.backend_name,
        "verifier_exit_code": int(verification.exit_code),
        "method": method,
        "llm_calls": int(llm_calls),
        "repair_rounds_used": int(repair_rounds_used),
        "subgoals_solved": int(subgoals_solved),
    }
    payload["certificate_sha256"] = _canonical_sha256(payload)
    return payload


def verify_proof_certificate(
    certificate: Mapping[str, Any],
    *,
    expected_statement: str | None = None,
) -> dict[str, Any]:
    """Verify tamper-evident SHA-256 integrity AND re-run zero-trust anti-cheat audit on a certificate."""
    errors: list[str] = []
    if not isinstance(certificate, Mapping):
        return {"valid": False, "errors": ["Certificate must be a JSON object/mapping."]}

    required_keys = (
        "schema_version",
        "status",
        "target_statement",
        "target_statement_sha256",
        "verified_proof",
        "verified_proof_sha256",
        "audit_passed",
        "verifier_exit_code",
        "certificate_sha256",
    )
    missing = [k for k in required_keys if k not in certificate]
    if missing:
        errors.append(f"Missing required certificate fields: {missing}")
        return {"valid": False, "errors": errors}

    if certificate.get("schema_version") != CERTIFICATE_SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version: {certificate.get('schema_version')!r} != {CERTIFICATE_SCHEMA_VERSION!r}"
        )
    if certificate.get("status") != "VERIFIED":
        errors.append(f"Certificate status is not VERIFIED: {certificate.get('status')!r}")
    if certificate.get("audit_passed") is not True:
        errors.append("Certificate audit_passed is not True.")
    if certificate.get("verifier_exit_code") != 0:
        errors.append(f"Certificate verifier_exit_code is non-zero: {certificate.get('verifier_exit_code')!r}")

    # 1. Recompute overall certificate SHA-256
    claimed_cert_hash = str(certificate.get("certificate_sha256", ""))
    body_without_hash = {k: v for k, v in certificate.items() if k != "certificate_sha256"}
    expected_cert_hash = _canonical_sha256(body_without_hash)
    if not hmac.compare_digest(claimed_cert_hash, expected_cert_hash):
        errors.append(
            f"Certificate SHA-256 mismatch (tampered payload): claimed={claimed_cert_hash[:16]}... "
            f"expected={expected_cert_hash[:16]}..."
        )

    # 2. Recompute proof & target statement hashes
    verified_proof = str(certificate.get("verified_proof", ""))
    target_statement = str(certificate.get("target_statement", ""))
    if not hmac.compare_digest(str(certificate.get("verified_proof_sha256", "")), _sha256_text(verified_proof)):
        errors.append("verified_proof_sha256 does not match verified_proof content.")
    if not hmac.compare_digest(str(certificate.get("target_statement_sha256", "")), _sha256_text(target_statement)):
        errors.append("target_statement_sha256 does not match target_statement content.")

    # 3. Independently re-audit proof integrity against target statement
    allow_nd = bool(certificate.get("allow_native_decide", False))
    audit = audit_lean4_proof_integrity(
        verified_proof,
        target_statement=target_statement,
        allow_native_decide=allow_nd,
    )
    if not audit.passed:
        errors.append(f"Independent proof integrity audit failed: {audit.violation_codes}")

    # 4. If caller supplied an external expected_statement, verify exact header match too
    if expected_statement is not None and expected_statement.strip():
        ext_audit = audit_lean4_proof_integrity(
            verified_proof,
            target_statement=expected_statement,
            allow_native_decide=allow_nd,
        )
        if not ext_audit.passed:
            errors.append(
                f"Proof does not match caller expected_statement: {ext_audit.violation_codes}"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "certificate_sha256": expected_cert_hash,
        "theorem_name": certificate.get("theorem_name", ""),
        "audit_passed": audit.passed,
    }


# ---------------------------------------------------------------------------
# 9. Pass 0 — Zero-Token Symbolic Hammer Cascade
# ---------------------------------------------------------------------------


@dataclass
class Pass0Attempt:
    tactic: str
    passed: bool
    audit_passed: bool
    elapsed_sec: float
    error_summary: str = ""


@dataclass
class Pass0Result:
    verified: bool
    winning_tactic: str | None
    verified_proof: str | None
    llm_calls: int
    attempts: list[Pass0Attempt]
    audit_report: ProofIntegrityReport | None
    verification: VerificationResult | None
    certificate: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


def _build_tactic_candidate(theorem_statement: str, tactic: str) -> str:
    """Render `<preamble>\n<theorem_header> := by\n  <tactic>` from any statement or skeleton."""
    decls = extract_lean4_declarations(theorem_statement)
    thms = [d for d in decls if d.keyword in ("theorem", "lemma", "example")]
    if not thms:
        raise ValueError("Cannot build Pass 0 candidate: no theorem/lemma/example header found.")
    td = thms[-1]
    preamble = _extract_preamble_before_declaration(theorem_statement, td)
    body = f"{td.raw_header} := by\n  {tactic.strip()}"
    return f"{preamble}\n\n{body}".strip() if preamble else body


def run_pass0_symbolic_cascade(
    theorem_statement: str,
    *,
    verifier: Any | None = None,
    tactics: Sequence[str] = PASS0_SYMBOLIC_TACTICS,
    allow_native_decide: bool = False,
) -> Pass0Result:
    """Pass 0: Try fast built-in Lean 4 / Mathlib / Lean-SMT leaf dischargers in 0 LLM calls."""
    ver = _coerce_verifier(verifier)
    attempts: list[Pass0Attempt] = []

    for tactic in tactics:
        t0 = time.monotonic()
        candidate = _build_tactic_candidate(theorem_statement, tactic)
        audit = audit_lean4_proof_integrity(
            candidate,
            target_statement=theorem_statement,
            allow_native_decide=allow_native_decide,
        )
        v_res = ver.verify(candidate)
        elapsed = time.monotonic() - t0
        ok = audit.passed and v_res.passed and v_res.exit_code == 0 and not v_res.has_sorry

        err_summary = ""
        if not ok:
            if not audit.passed:
                err_summary = f"audit:{','.join(audit.violation_codes)}"
            elif v_res.diagnostics.errors:
                err_summary = v_res.diagnostics.errors[0].summary
            else:
                err_summary = f"exit_code={v_res.exit_code}"

        attempts.append(
            Pass0Attempt(
                tactic=tactic,
                passed=ok,
                audit_passed=audit.passed,
                elapsed_sec=elapsed,
                error_summary=err_summary,
            )
        )
        if ok:
            cert = seal_proof_certificate(
                target_statement=theorem_statement,
                verified_proof=candidate,
                audit_report=audit,
                verification=v_res,
                method=f"pass0:{tactic}",
                llm_calls=0,
                repair_rounds_used=0,
                subgoals_solved=0,
                allow_native_decide=allow_native_decide,
            )
            return Pass0Result(
                verified=True,
                winning_tactic=tactic,
                verified_proof=candidate,
                llm_calls=0,
                attempts=attempts,
                audit_report=audit,
                verification=v_res,
                certificate=cert,
            )

    return Pass0Result(
        verified=False,
        winning_tactic=None,
        verified_proof=None,
        llm_calls=0,
        attempts=attempts,
        audit_report=None,
        verification=None,
        certificate=None,
    )


# ---------------------------------------------------------------------------
# 10. Pass 1 — Whole-Proof + 2-Round Compiler Error Self-Correction (`GoedelProverLoop`)
# ---------------------------------------------------------------------------


@dataclass
class RepairRoundRecord:
    round_index: int
    raw_response: str
    candidate_code: str
    audit_report: ProofIntegrityReport
    verification: VerificationResult
    verified: bool
    feedback_for_next_round: str
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


@dataclass
class ProverRunResult:
    status: str
    verified: bool
    theorem_statement: str
    verified_proof: str | None
    method: str
    llm_calls: int
    repair_rounds_used: int
    pass0_result: Pass0Result | None
    rounds: list[RepairRoundRecord]
    certificate: dict[str, Any] | None
    final_feedback: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


_PROVER_SYSTEM_PROMPT = (
    "You are an expert Lean 4 formal theorem prover (Goedel-Prover-V2 architecture). "
    "Output a complete, valid, kernel-checked Lean 4 proof preserving the EXACT theorem "
    "declaration header. NEVER use `sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, "
    "or `native_decide`. Return the Lean 4 proof inside a single ```lean4 ... ``` code block."
)


class GoedelProverLoop:
    """Pass 0 + Pass 1 Whole-Proof & 2-Round Compiler Error Self-Correction Engine.

    Follows Goedel-Prover-V2 (arXiv:2508.03613):
      1. Optionally runs Pass 0 symbolic cascade (0 LLM calls).
      2. Generates Round 0 whole proof via pluggable `prover_backend`.
      3. Runs Zero-Trust `audit_lean4_proof_integrity` + pluggable `verifier`.
      4. On failure, feeds exact `(error_line, goal_state, compiler_msg)` back for
         up to `max_repair_rounds` (default `2`) repair rounds, halting immediately
         on the first kernel-checked zero-`sorry` proof and sealing a SHA-256 certificate.
    """

    def __init__(
        self,
        *,
        prover_backend: Any | None = None,
        verifier: Any | None = None,
        max_repair_rounds: int = DEFAULT_MAX_REPAIR_ROUNDS,
        run_pass0_first: bool = True,
        pass0_tactics: Sequence[str] = PASS0_SYMBOLIC_TACTICS,
        allow_native_decide: bool = False,
    ) -> None:
        if max_repair_rounds < 0:
            raise ValueError("`max_repair_rounds` must be >= 0.")
        self.prover_backend = prover_backend
        self.verifier = _coerce_verifier(verifier)
        self.max_repair_rounds = int(max_repair_rounds)
        self.run_pass0_first = bool(run_pass0_first)
        self.pass0_tactics = tuple(pass0_tactics)
        self.allow_native_decide = bool(allow_native_decide)

    def _build_initial_turn(
        self,
        theorem_statement: str,
        pass0_result: Pass0Result | None,
    ) -> ProverTurn:
        pass0_note = ""
        if pass0_result is not None and pass0_result.attempts:
            tried = ", ".join(a.tactic for a in pass0_result.attempts)
            pass0_note = (
                f"\nNote: Single-tactic Pass 0 hammers ({tried}) did not close this goal; "
                "provide a structured Lean 4 proof."
            )
        prompt = (
            "Prove the following Lean 4 theorem without `sorry`, `admit`, `axiom`, or header changes:\n\n"
            f"```lean4\n{theorem_statement.strip()}\n```{pass0_note}\n\n"
            "Return the complete Lean 4 proof in a ```lean4``` fenced block."
        )
        messages = [
            {"role": "system", "content": _PROVER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        return ProverTurn(
            theorem_statement=theorem_statement,
            round_index=0,
            prompt=prompt,
            messages=messages,
            mode="whole_proof",
        )

    def _build_repair_turn(
        self,
        theorem_statement: str,
        round_index: int,
        prev_record: RepairRoundRecord,
        history: Sequence[RepairRoundRecord],
    ) -> ProverTurn:
        numbered = "\n".join(
            f"{i + 1:4d} | {ln}" for i, ln in enumerate(prev_record.candidate_code.splitlines())
        )
        prompt = (
            f"Compiler Self-Correction Round {round_index}/{self.max_repair_rounds}.\n"
            "Your previous Lean 4 proof attempt FAILED verification. Fix ALL errors below while "
            "preserving the EXACT target theorem header and using ZERO `sorry`/`admit`/`axiom`.\n\n"
            f"Target theorem:\n```lean4\n{theorem_statement.strip()}\n```\n\n"
            f"Previous attempt (Round {prev_record.round_index}, with line numbers):\n"
            f"```lean4\n{numbered}\n```\n\n"
            f"{prev_record.feedback_for_next_round}\n\n"
            "Return the corrected complete Lean 4 proof in a ```lean4``` fenced block."
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": _PROVER_SYSTEM_PROMPT}]
        for rec in history[-2:]:
            messages.append({"role": "assistant", "content": f"```lean4\n{rec.candidate_code}\n```"})
            messages.append({"role": "user", "content": rec.feedback_for_next_round})
        messages.append({"role": "user", "content": prompt})
        return ProverTurn(
            theorem_statement=theorem_statement,
            round_index=round_index,
            prompt=prompt,
            messages=messages,
            previous_code=prev_record.candidate_code,
            diagnostics=prev_record.verification.diagnostics,
            integrity_report=prev_record.audit_report,
            feedback_text=prev_record.feedback_for_next_round,
            mode="repair",
        )

    def prove(self, theorem_statement: str) -> ProverRunResult:
        """Run Pass 0 (optional) -> Pass 1 whole-proof + up to `max_repair_rounds` self-correction."""
        pass0_res: Pass0Result | None = None
        if self.run_pass0_first:
            pass0_res = run_pass0_symbolic_cascade(
                theorem_statement,
                verifier=self.verifier,
                tactics=self.pass0_tactics,
                allow_native_decide=self.allow_native_decide,
            )
            if pass0_res.verified:
                return ProverRunResult(
                    status="VERIFIED",
                    verified=True,
                    theorem_statement=theorem_statement,
                    verified_proof=pass0_res.verified_proof,
                    method=f"pass0:{pass0_res.winning_tactic}",
                    llm_calls=0,
                    repair_rounds_used=0,
                    pass0_result=pass0_res,
                    rounds=[],
                    certificate=pass0_res.certificate,
                )

        if self.prover_backend is None:
            return ProverRunResult(
                status="FAILED_NO_PROVER_BACKEND",
                verified=False,
                theorem_statement=theorem_statement,
                verified_proof=None,
                method="pass0_failed_no_llm",
                llm_calls=0,
                repair_rounds_used=0,
                pass0_result=pass0_res,
                rounds=[],
                certificate=None,
                final_feedback="Pass 0 symbolic cascade did not close goal and no LLM prover_backend was provided.",
            )

        rounds: list[RepairRoundRecord] = []
        llm_calls = 0

        for round_idx in range(self.max_repair_rounds + 1):
            t0 = time.monotonic()
            if round_idx == 0:
                turn = self._build_initial_turn(theorem_statement, pass0_res)
            else:
                turn = self._build_repair_turn(theorem_statement, round_idx, rounds[-1], rounds)

            raw_response = _invoke_prover_backend(self.prover_backend, turn)
            llm_calls += 1
            candidate = extract_lean4_code_from_response(raw_response, theorem_statement)

            audit = audit_lean4_proof_integrity(
                candidate,
                target_statement=theorem_statement,
                allow_native_decide=self.allow_native_decide,
            )
            v_res = self.verifier.verify(candidate)
            ok = audit.passed and v_res.passed and v_res.exit_code == 0 and not v_res.has_sorry

            feedback = ""
            if not ok:
                feedback = format_diagnostic_feedback(
                    v_res.diagnostics,
                    source_code=candidate,
                    integrity_report=audit,
                )

            rec = RepairRoundRecord(
                round_index=round_idx,
                raw_response=raw_response,
                candidate_code=candidate,
                audit_report=audit,
                verification=v_res,
                verified=ok,
                feedback_for_next_round=feedback,
                elapsed_sec=time.monotonic() - t0,
            )
            rounds.append(rec)

            if ok:
                method = "pass1:round_0" if round_idx == 0 else f"pass1:repair_round_{round_idx}"
                cert = seal_proof_certificate(
                    target_statement=theorem_statement,
                    verified_proof=candidate,
                    audit_report=audit,
                    verification=v_res,
                    method=method,
                    llm_calls=llm_calls,
                    repair_rounds_used=round_idx,
                    subgoals_solved=0,
                    allow_native_decide=self.allow_native_decide,
                )
                return ProverRunResult(
                    status="VERIFIED",
                    verified=True,
                    theorem_statement=theorem_statement,
                    verified_proof=candidate,
                    method=method,
                    llm_calls=llm_calls,
                    repair_rounds_used=round_idx,
                    pass0_result=pass0_res,
                    rounds=rounds,
                    certificate=cert,
                )

        return ProverRunResult(
            status="FAILED_MAX_REPAIR_ROUNDS",
            verified=False,
            theorem_statement=theorem_statement,
            verified_proof=None,
            method="pass1_exhausted",
            llm_calls=llm_calls,
            repair_rounds_used=self.max_repair_rounds,
            pass0_result=pass0_res,
            rounds=rounds,
            certificate=None,
            final_feedback=rounds[-1].feedback_for_next_round if rounds else "",
        )


# ---------------------------------------------------------------------------
# 11. Pass 2 — Recursive `sorry` Subgoal Splitter, Reassembler & Orchestrator
#     (DeepSeek-Prover-V2 arXiv:2504.21801)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SorrySubgoal:
    """An isolated sub-theorem extracted from a `have ... := by sorry` or trailing `sorry` slot."""

    subgoal_id: str
    index: int
    kind: str  # "have" or "main_goal"
    name: str
    statement_type: str
    prior_hypotheses: tuple[tuple[str, str], ...]
    outer_theorem_name: str
    outer_binders: str
    isolated_theorem_name: str
    isolated_theorem_code: str
    start_offset: int
    end_offset: int
    line_start: int
    line_end: int
    indent: str
    body_indent: str

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


def _line_starts(text: str) -> list[int]:
    starts = [0]
    pos = 0
    while True:
        nl = text.find("\n", pos)
        if nl == -1:
            break
        starts.append(nl + 1)
        pos = nl + 1
    return starts


def _build_isolated_subtheorem(
    *,
    preamble: str,
    isolated_name: str,
    outer_binders: str,
    prior_hypotheses: Sequence[tuple[str, str]],
    goal_type: str,
) -> str:
    binder_parts: list[str] = []
    if outer_binders.strip():
        binder_parts.append(outer_binders.strip())
    for h_name, h_type in prior_hypotheses:
        binder_parts.append(f"({h_name} : {h_type.strip()})")
    binders_str = (" " + " ".join(binder_parts)) if binder_parts else ""
    thm = f"theorem {isolated_name}{binders_str} : {goal_type.strip()} := by\n  sorry"
    return f"{preamble}\n\n{thm}".strip() if preamble else thm


def extract_sorry_subgoals(skeleton_code: str) -> list[SorrySubgoal]:
    """Parse a Lean 4 skeleton proof into independent isolated sub-theorems carrying prior hypotheses.

    Supports:
      - Inline `have h1 : P1 := by sorry`
      - Multiline `have h1 : P1 := by\\n    sorry`
      - Anonymous `have : P1 := by sorry`
      - Non-`sorry` preceding `have h0 : P0 := ...` (propagated into `prior_hypotheses`)
      - Trailing top-level `sorry` for the remaining main theorem goal
    """
    decls = extract_lean4_declarations(skeleton_code)
    thms = [d for d in decls if d.keyword in ("theorem", "lemma", "example")]
    if not thms:
        return []

    target = thms[-1]
    preamble = _extract_preamble_before_declaration(skeleton_code, target)
    outer_name = target.name or "example_thm"
    outer_binders = target.binders

    stripped, _ = strip_lean4_comments_and_strings(skeleton_code, mask_strings=True)
    body_start = target.body_start_offset
    body_end = target.body_end_offset

    # Slice body line-by-line keeping exact global character offsets
    body_raw = skeleton_code[body_start:body_end]
    body_stripped = stripped[body_start:body_end]
    raw_lines = body_raw.splitlines(keepends=True)
    str_lines = body_stripped.splitlines(keepends=True)

    # Compute global character offset for each body line
    offsets: list[int] = []
    cur_off = body_start
    for rl in raw_lines:
        offsets.append(cur_off)
        cur_off += len(rl)

    # Determine base tactic indentation (first non-empty line)
    base_indent: int | None = None
    for sl in str_lines:
        if sl.strip():
            base_indent = len(sl) - len(sl.lstrip(" "))
            break
    if base_indent is None:
        return []

    prior_hyps: list[tuple[str, str]] = []
    subgoals: list[SorrySubgoal] = []
    used_ids: set[str] = set()

    def _unique_id(preferred: str) -> str:
        if preferred not in used_ids:
            used_ids.add(preferred)
            return preferred
        k = 2
        while f"{preferred}_{k}" in used_ids:
            k += 1
        uid = f"{preferred}_{k}"
        used_ids.add(uid)
        return uid

    i = 0
    n_lines = len(str_lines)
    while i < n_lines:
        sline = str_lines[i]
        rline = raw_lines[i]
        trimmed = sline.strip()
        if not trimmed:
            i += 1
            continue

        indent_len = len(sline) - len(sline.lstrip(" "))
        indent_str = sline[:indent_len]

        # Match `have [name] : <type> := <rhs>` at base tactic level
        have_m = re.match(
            r"^have(?:\s+([A-Za-z_][A-Za-z0-9_']*))?\s*:\s*(.+?)\s*:=\s*(.*)$",
            trimmed,
        )
        if have_m and indent_len == base_indent:
            raw_name = (have_m.group(1) or "").strip()
            h_name = raw_name or f"_h_subgoal_{len(subgoals) + 1}"
            h_type = have_m.group(2).strip()
            h_rhs = have_m.group(3).strip()

            # Case A: Inline `have h : P := by sorry` or `have h : P := sorry`
            if re.fullmatch(r"(?:by\s+)?(?:sorry|admit)", h_rhs):
                # Span to replace is the `sorry` / `admit` (or `by sorry` -> replace from `by` onward)
                sline_no_nl = sline.rstrip("\r\n")
                rline_no_nl = rline.rstrip("\r\n")
                assign_idx = sline_no_nl.rfind(":=")
                span_start = offsets[i] + assign_idx
                span_end = offsets[i] + len(rline_no_nl)
                ln_start, _ = _offset_to_line_col(skeleton_code, span_start)
                sg_idx = len(subgoals)
                sg_id = _unique_id(h_name)
                iso_name = f"{outer_name}__subgoal_{sg_idx}_{sg_id}"
                iso_code = _build_isolated_subtheorem(
                    preamble=preamble,
                    isolated_name=iso_name,
                    outer_binders=outer_binders,
                    prior_hypotheses=prior_hyps,
                    goal_type=h_type,
                )
                subgoals.append(
                    SorrySubgoal(
                        subgoal_id=sg_id,
                        index=sg_idx,
                        kind="have",
                        name=h_name,
                        statement_type=h_type,
                        prior_hypotheses=tuple(prior_hyps),
                        outer_theorem_name=outer_name,
                        outer_binders=outer_binders,
                        isolated_theorem_name=iso_name,
                        isolated_theorem_code=iso_code,
                        start_offset=span_start,
                        end_offset=span_end,
                        line_start=ln_start,
                        line_end=ln_start,
                        indent=indent_str,
                        body_indent=indent_str + "  ",
                    )
                )
                prior_hyps.append((h_name, h_type))
                i += 1
                continue

            # Case B: Multiline `have h : P := by` followed by indented block
            if h_rhs == "by":
                j = i + 1
                block_indices: list[int] = []
                while j < n_lines:
                    if not str_lines[j].strip():
                        j += 1
                        continue
                    sub_ind = len(str_lines[j]) - len(str_lines[j].lstrip(" "))
                    if sub_ind > indent_len:
                        block_indices.append(j)
                        j += 1
                    else:
                        break
                block_text = "\n".join(str_lines[k].strip() for k in block_indices)
                has_block_sorry = bool(
                    re.search(r"(?<![A-Za-z0-9_'.])(?:sorry|admit)(?![A-Za-z0-9_'])", block_text)
                )
                if has_block_sorry and block_indices:
                    sline_no_nl = sline.rstrip("\r\n")
                    assign_idx = sline_no_nl.rfind(":=")
                    span_start = offsets[i] + assign_idx
                    last_k = block_indices[-1]
                    span_end = offsets[last_k] + len(raw_lines[last_k].rstrip("\r\n"))
                    ln_start, _ = _offset_to_line_col(skeleton_code, span_start)
                    ln_end, _ = _offset_to_line_col(skeleton_code, span_end)
                    first_sub_ind = len(str_lines[block_indices[0]]) - len(str_lines[block_indices[0]].lstrip(" "))
                    body_ind = " " * max(first_sub_ind, indent_len + 2)
                    sg_idx = len(subgoals)
                    sg_id = _unique_id(h_name)
                    iso_name = f"{outer_name}__subgoal_{sg_idx}_{sg_id}"
                    iso_code = _build_isolated_subtheorem(
                        preamble=preamble,
                        isolated_name=iso_name,
                        outer_binders=outer_binders,
                        prior_hypotheses=prior_hyps,
                        goal_type=h_type,
                    )
                    subgoals.append(
                        SorrySubgoal(
                            subgoal_id=sg_id,
                            index=sg_idx,
                            kind="have",
                            name=h_name,
                            statement_type=h_type,
                            prior_hypotheses=tuple(prior_hyps),
                            outer_theorem_name=outer_name,
                            outer_binders=outer_binders,
                            isolated_theorem_name=iso_name,
                            isolated_theorem_code=iso_code,
                            start_offset=span_start,
                            end_offset=span_end,
                            line_start=ln_start,
                            line_end=ln_end,
                            indent=indent_str,
                            body_indent=body_ind,
                        )
                    )
                prior_hyps.append((h_name, h_type))
                i = j
                continue

            # Non-sorry `have` lemma -> record in prior_hyps for downstream subgoals
            prior_hyps.append((h_name, h_type))
            i += 1
            continue

        # Case C: Standalone `sorry` / `admit` at base tactic level for the remaining main goal
        if indent_len == base_indent and trimmed in ("sorry", "admit"):
            rline_no_nl = rline.rstrip("\r\n")
            span_start = offsets[i]
            span_end = offsets[i] + len(rline_no_nl)
            ln_start, _ = _offset_to_line_col(skeleton_code, span_start)
            sg_idx = len(subgoals)
            sg_id = _unique_id("main_goal")
            iso_name = f"{outer_name}__subgoal_{sg_idx}_{sg_id}"
            iso_code = _build_isolated_subtheorem(
                preamble=preamble,
                isolated_name=iso_name,
                outer_binders=outer_binders,
                prior_hypotheses=prior_hyps,
                goal_type=target.goal_type,
            )
            subgoals.append(
                SorrySubgoal(
                    subgoal_id=sg_id,
                    index=sg_idx,
                    kind="main_goal",
                    name=sg_id,
                    statement_type=target.goal_type,
                    prior_hypotheses=tuple(prior_hyps),
                    outer_theorem_name=outer_name,
                    outer_binders=outer_binders,
                    isolated_theorem_name=iso_name,
                    isolated_theorem_code=iso_code,
                    start_offset=span_start,
                    end_offset=span_end,
                    line_start=ln_start,
                    line_end=ln_start,
                    indent=indent_str,
                    body_indent=indent_str,
                )
            )
            i += 1
            continue

        i += 1

    return subgoals


def _extract_tactic_body_from_proof(proof_or_tactics: str) -> str:
    """Extract normalized dedented tactic lines from either a full verified theorem or raw tactics."""
    text = proof_or_tactics.strip("\r\n")
    decls = extract_lean4_declarations(text)
    thms = [d for d in decls if d.keyword in ("theorem", "lemma", "example")]
    if thms:
        td = thms[-1]
        if td.uses_by:
            body = td.proof_body
        else:
            term = td.proof_body.strip()
            body = f"exact {term}" if term else ""
    else:
        body = text

    lines = [ln.rstrip() for ln in body.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""
    min_ind = min(len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip())
    return "\n".join(ln[min_ind:] if ln.strip() else "" for ln in lines)


def reassemble_subgoal_proofs(
    skeleton_code: str,
    solved_subgoals: Mapping[str, str],
    *,
    subgoals: Sequence[SorrySubgoal] | None = None,
) -> str:
    """Splice verified subgoal tactic bodies back into `skeleton_code` cleanly."""
    sg_list = list(subgoals) if subgoals is not None else extract_sorry_subgoals(skeleton_code)
    if not sg_list:
        return skeleton_code

    assembled = skeleton_code
    # Replace in reverse character-offset order so earlier offsets never shift
    for sg in sorted(sg_list, key=lambda s: s.start_offset, reverse=True):
        if sg.subgoal_id not in solved_subgoals and sg.name not in solved_subgoals:
            continue
        raw_solved = solved_subgoals.get(sg.subgoal_id, solved_subgoals.get(sg.name, ""))
        tactic_body = _extract_tactic_body_from_proof(raw_solved)
        if not tactic_body.strip():
            raise ValueError(f"Solved proof body for subgoal `{sg.subgoal_id}` is empty.")

        indented_lines = [
            (sg.body_indent + ln if ln.strip() else "") for ln in tactic_body.splitlines()
        ]
        if sg.kind == "have":
            replacement = ":= by\n" + "\n".join(indented_lines)
        else:
            replacement = "\n".join(indented_lines)

        assembled = assembled[: sg.start_offset] + replacement + assembled[sg.end_offset :]

    return assembled


@dataclass
class SubgoalProofRecord:
    subgoal_id: str
    name: str
    kind: str
    depth: int
    statement_type: str
    prior_hypotheses: list[tuple[str, str]]
    solved: bool
    method: str
    llm_calls: int
    repair_rounds_used: int
    tactic_body: str | None
    verified_subtheorem: str | None
    nested_subgoals: list[SubgoalProofRecord] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


@dataclass
class SubgoalDecompositionResult:
    status: str
    verified: bool
    theorem_statement: str
    skeleton_code: str
    assembled_proof: str | None
    method: str
    depth: int
    max_depth: int
    total_llm_calls: int
    subgoals_extracted: int
    subgoals_solved: int
    subgoal_records: list[SubgoalProofRecord]
    final_audit: ProofIntegrityReport | None
    final_verification: VerificationResult | None
    certificate: dict[str, Any] | None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(self)


def _contains_sorry_subgoals(code: str) -> bool:
    return len(extract_sorry_subgoals(code)) > 0


def prove_with_subgoal_decomposition(
    theorem_statement: str,
    *,
    skeleton_code: str | None = None,
    verifier: Any | None = None,
    prover_backend: Any | None = None,
    skeleton_backend: Any | None = None,
    max_depth: int = DEFAULT_MAX_SUBGOAL_DEPTH,
    max_repair_rounds: int = DEFAULT_MAX_REPAIR_ROUNDS,
    pass0_tactics: Sequence[str] = PASS0_SYMBOLIC_TACTICS,
    allow_native_decide: bool = False,
    _depth: int = 0,
) -> SubgoalDecompositionResult:
    """Pass 2: Recursive `sorry` subgoal decomposition, Pass 0 -> Pass 1 solving & final kernel check.

    Workflow:
      1. If `skeleton_code` is provided (or `theorem_statement` itself contains `have ... := by sorry`
         subgoals), extract every `sorry` subgoal into an isolated sub-theorem carrying all prior
         hypotheses cleanly.
      2. Otherwise, first attempt Pass 0 -> Pass 1 whole-proof directly; if that fails and
         `_depth < max_depth`, request a `have ... := by sorry` skeleton from `skeleton_backend`
         (or `prover_backend`).
      3. Discharge each subgoal via Pass 0 (0 LLM calls) -> Pass 1 (`GoedelProverLoop`,
         `max_repair_rounds=2`) -> recursive Pass 2 (bounded by `max_depth=2`).
      4. Splice all verified leaf proofs back into `skeleton_code` via `reassemble_subgoal_proofs`.
      5. Run MANDATORY final full-theorem verification (`audit_lean4_proof_integrity` +
         `verifier.verify` with exit_code == 0 and zero `sorry`s) before sealing a tamper-evident
         SHA-256 Proof Certificate!
    """
    ver = _coerce_verifier(verifier)
    total_llm_calls = 0

    # Determine whether we already have a decomposition skeleton
    effective_skeleton = skeleton_code
    if effective_skeleton is None and _contains_sorry_subgoals(theorem_statement):
        # Only treat theorem_statement as a multi-step skeleton if it has `have ... sorry`
        # (not just a bare `theorem foo : P := by sorry` statement stub)
        sgs_probe = extract_sorry_subgoals(theorem_statement)
        if any(sg.kind == "have" for sg in sgs_probe):
            effective_skeleton = theorem_statement

    # If no skeleton yet, try Pass 0 -> Pass 1 whole-proof first
    if effective_skeleton is None:
        loop = GoedelProverLoop(
            prover_backend=prover_backend,
            verifier=ver,
            max_repair_rounds=max_repair_rounds,
            run_pass0_first=True,
            pass0_tactics=pass0_tactics,
            allow_native_decide=allow_native_decide,
        )
        direct = loop.prove(theorem_statement)
        total_llm_calls += direct.llm_calls
        if direct.verified and direct.verified_proof is not None:
            final_audit = audit_lean4_proof_integrity(
                direct.verified_proof,
                target_statement=theorem_statement,
                allow_native_decide=allow_native_decide,
            )
            final_ver = ver.verify(direct.verified_proof)
            return SubgoalDecompositionResult(
                status="VERIFIED",
                verified=True,
                theorem_statement=theorem_statement,
                skeleton_code="",
                assembled_proof=direct.verified_proof,
                method=direct.method,
                depth=_depth,
                max_depth=max_depth,
                total_llm_calls=total_llm_calls,
                subgoals_extracted=0,
                subgoals_solved=0,
                subgoal_records=[],
                final_audit=final_audit,
                final_verification=final_ver,
                certificate=direct.certificate,
            )

        if _depth >= max_depth:
            return SubgoalDecompositionResult(
                status="FAILED_MAX_DEPTH",
                verified=False,
                theorem_statement=theorem_statement,
                skeleton_code="",
                assembled_proof=None,
                method="depth_limit_reached",
                depth=_depth,
                max_depth=max_depth,
                total_llm_calls=total_llm_calls,
                subgoals_extracted=0,
                subgoals_solved=0,
                subgoal_records=[],
                final_audit=None,
                final_verification=None,
                certificate=None,
                error=f"Reached max recursion depth ({max_depth}) without verified proof.",
            )

        # Request a `have ... := by sorry` proof skeleton from skeleton_backend (or prover_backend)
        sketcher = skeleton_backend if skeleton_backend is not None else prover_backend
        if sketcher is None:
            return SubgoalDecompositionResult(
                status="FAILED_NO_SKELETON",
                verified=False,
                theorem_statement=theorem_statement,
                skeleton_code="",
                assembled_proof=None,
                method="no_skeleton_backend",
                depth=_depth,
                max_depth=max_depth,
                total_llm_calls=total_llm_calls,
                subgoals_extracted=0,
                subgoals_solved=0,
                subgoal_records=[],
                final_audit=None,
                final_verification=None,
                certificate=None,
                error="Direct proof failed and no skeleton_backend was provided.",
            )

        sketch_prompt = (
            "Decompose the following Lean 4 theorem into 2-4 intermediate `have h_k : P_k := by sorry` "
            "subgoals that cleanly lead to the conclusion (keep the EXACT theorem header):\n\n"
            f"```lean4\n{theorem_statement.strip()}\n```"
        )
        sketch_turn = ProverTurn(
            theorem_statement=theorem_statement,
            round_index=0,
            prompt=sketch_prompt,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Lean 4 proof architect (DeepSeek-Prover-V2). "
                        "Produce a structured proof skeleton using `have h_i : ... := by sorry`."
                    ),
                },
                {"role": "user", "content": sketch_prompt},
            ],
            mode="skeleton",
        )
        raw_sketch = _invoke_prover_backend(sketcher, sketch_turn)
        total_llm_calls += 1
        effective_skeleton = extract_lean4_code_from_response(raw_sketch, theorem_statement)

    # Extract all `sorry` subgoals from the skeleton
    subgoals = extract_sorry_subgoals(effective_skeleton)
    if not subgoals:
        # Skeleton had no sorrys — verify directly as complete candidate!
        final_audit = audit_lean4_proof_integrity(
            effective_skeleton,
            target_statement=theorem_statement,
            allow_native_decide=allow_native_decide,
        )
        final_ver = ver.verify(effective_skeleton)
        ok = final_audit.passed and final_ver.passed and final_ver.exit_code == 0 and not final_ver.has_sorry
        cert = (
            seal_proof_certificate(
                target_statement=theorem_statement,
                verified_proof=effective_skeleton,
                audit_report=final_audit,
                verification=final_ver,
                method="pass2:direct_skeleton",
                llm_calls=total_llm_calls,
                repair_rounds_used=0,
                subgoals_solved=0,
                allow_native_decide=allow_native_decide,
            )
            if ok
            else None
        )
        return SubgoalDecompositionResult(
            status="VERIFIED" if ok else "FAILED_EMPTY_SUBGOALS",
            verified=ok,
            theorem_statement=theorem_statement,
            skeleton_code=effective_skeleton,
            assembled_proof=effective_skeleton if ok else None,
            method="pass2:direct_skeleton" if ok else "pass2_no_sorry_subgoals",
            depth=_depth,
            max_depth=max_depth,
            total_llm_calls=total_llm_calls,
            subgoals_extracted=0,
            subgoals_solved=0,
            subgoal_records=[],
            final_audit=final_audit,
            final_verification=final_ver,
            certificate=cert,
            error="" if ok else "Skeleton contained no `sorry` subgoals and failed direct verification.",
        )

    solved_map: dict[str, str] = {}
    records: list[SubgoalProofRecord] = []
    all_subgoals_solved = True

    for sg in subgoals:
        # 1. Try Pass 0 -> Pass 1 on the isolated sub-theorem
        sg_loop = GoedelProverLoop(
            prover_backend=prover_backend,
            verifier=ver,
            max_repair_rounds=max_repair_rounds,
            run_pass0_first=True,
            pass0_tactics=pass0_tactics,
            allow_native_decide=allow_native_decide,
        )
        sg_res = sg_loop.prove(sg.isolated_theorem_code)
        total_llm_calls += sg_res.llm_calls

        if sg_res.verified and sg_res.verified_proof is not None:
            tactic_body = _extract_tactic_body_from_proof(sg_res.verified_proof)
            solved_map[sg.subgoal_id] = sg_res.verified_proof
            records.append(
                SubgoalProofRecord(
                    subgoal_id=sg.subgoal_id,
                    name=sg.name,
                    kind=sg.kind,
                    depth=_depth,
                    statement_type=sg.statement_type,
                    prior_hypotheses=list(sg.prior_hypotheses),
                    solved=True,
                    method=sg_res.method,
                    llm_calls=sg_res.llm_calls,
                    repair_rounds_used=sg_res.repair_rounds_used,
                    tactic_body=tactic_body,
                    verified_subtheorem=sg_res.verified_proof,
                )
            )
            continue

        # 2. If Pass 0 & Pass 1 failed and recursion budget allows, try recursive Pass 2!
        if _depth + 1 <= max_depth and (skeleton_backend is not None or prover_backend is not None):
            # Check if any Pass 1 candidate already returned a nested `have ... := by sorry` sketch
            nested_sketch: str | None = None
            for r in reversed(sg_res.rounds):
                nested_probe = extract_sorry_subgoals(r.candidate_code)
                if any(ns.kind == "have" for ns in nested_probe):
                    nested_sketch = r.candidate_code
                    break

            sub_decomp = prove_with_subgoal_decomposition(
                sg.isolated_theorem_code,
                skeleton_code=nested_sketch,
                verifier=ver,
                prover_backend=prover_backend,
                skeleton_backend=skeleton_backend,
                max_depth=max_depth,
                max_repair_rounds=max_repair_rounds,
                pass0_tactics=pass0_tactics,
                allow_native_decide=allow_native_decide,
                _depth=_depth + 1,
            )
            total_llm_calls += sub_decomp.total_llm_calls

            if sub_decomp.verified and sub_decomp.assembled_proof is not None:
                tactic_body = _extract_tactic_body_from_proof(sub_decomp.assembled_proof)
                solved_map[sg.subgoal_id] = sub_decomp.assembled_proof
                records.append(
                    SubgoalProofRecord(
                        subgoal_id=sg.subgoal_id,
                        name=sg.name,
                        kind=sg.kind,
                        depth=_depth,
                        statement_type=sg.statement_type,
                        prior_hypotheses=list(sg.prior_hypotheses),
                        solved=True,
                        method=f"pass2_recursive(depth={_depth + 1})",
                        llm_calls=sg_res.llm_calls + sub_decomp.total_llm_calls,
                        repair_rounds_used=sg_res.repair_rounds_used,
                        tactic_body=tactic_body,
                        verified_subtheorem=sub_decomp.assembled_proof,
                        nested_subgoals=sub_decomp.subgoal_records,
                    )
                )
                continue

        all_subgoals_solved = False
        records.append(
            SubgoalProofRecord(
                subgoal_id=sg.subgoal_id,
                name=sg.name,
                kind=sg.kind,
                depth=_depth,
                statement_type=sg.statement_type,
                prior_hypotheses=list(sg.prior_hypotheses),
                solved=False,
                method="failed",
                llm_calls=sg_res.llm_calls,
                repair_rounds_used=sg_res.repair_rounds_used,
                tactic_body=None,
                verified_subtheorem=None,
                error=sg_res.final_feedback or f"Failed to solve subgoal `{sg.subgoal_id}`.",
            )
        )

    if not all_subgoals_solved:
        return SubgoalDecompositionResult(
            status="FAILED_SUBGOAL_UNSOLVED",
            verified=False,
            theorem_statement=theorem_statement,
            skeleton_code=effective_skeleton,
            assembled_proof=None,
            method="pass2_subgoal_failed",
            depth=_depth,
            max_depth=max_depth,
            total_llm_calls=total_llm_calls,
            subgoals_extracted=len(subgoals),
            subgoals_solved=sum(1 for r in records if r.solved),
            subgoal_records=records,
            final_audit=None,
            final_verification=None,
            certificate=None,
            error="One or more extracted `sorry` subgoals could not be verified.",
        )

    # 3. Splice every verified subgoal proof back into the skeleton
    assembled = reassemble_subgoal_proofs(effective_skeleton, solved_map, subgoals=subgoals)

    # 4. MANDATORY Zero-Trust Final Whole-Theorem Kernel Check!
    final_audit = audit_lean4_proof_integrity(
        assembled,
        target_statement=theorem_statement,
        allow_native_decide=allow_native_decide,
    )
    final_ver = ver.verify(assembled)
    final_ok = (
        final_audit.passed
        and final_ver.passed
        and final_ver.exit_code == 0
        and not final_ver.has_sorry
    )

    if not final_ok:
        return SubgoalDecompositionResult(
            status="FAILED_FINAL_WHOLE_THEOREM_CHECK",
            verified=False,
            theorem_statement=theorem_statement,
            skeleton_code=effective_skeleton,
            assembled_proof=assembled,
            method="pass2_final_check_failed",
            depth=_depth,
            max_depth=max_depth,
            total_llm_calls=total_llm_calls,
            subgoals_extracted=len(subgoals),
            subgoals_solved=len(records),
            subgoal_records=records,
            final_audit=final_audit,
            final_verification=final_ver,
            certificate=None,
            error=format_diagnostic_feedback(
                final_ver.diagnostics,
                source_code=assembled,
                integrity_report=final_audit,
            ),
        )

    # 5. Seal Tamper-Evident SHA-256 Proof Certificate
    total_repair_rounds = sum(r.repair_rounds_used for r in records)
    cert = seal_proof_certificate(
        target_statement=theorem_statement,
        verified_proof=assembled,
        audit_report=final_audit,
        verification=final_ver,
        method="pass2:subgoal_decomposition",
        llm_calls=total_llm_calls,
        repair_rounds_used=total_repair_rounds,
        subgoals_solved=len(records),
        allow_native_decide=allow_native_decide,
    )
    return SubgoalDecompositionResult(
        status="VERIFIED",
        verified=True,
        theorem_statement=theorem_statement,
        skeleton_code=effective_skeleton,
        assembled_proof=assembled,
        method="pass2:subgoal_decomposition",
        depth=_depth,
        max_depth=max_depth,
        total_llm_calls=total_llm_calls,
        subgoals_extracted=len(subgoals),
        subgoals_solved=len(records),
        subgoal_records=records,
        final_audit=final_audit,
        final_verification=final_ver,
        certificate=cert,
    )


# ---------------------------------------------------------------------------
# 12. OpenAI Tool Dispatchers (`tool_lean4_neurosymbolic_prover`, `run_lean4_neurosymbolic_prover`)
# ---------------------------------------------------------------------------


def _build_prover_from_params(params: Mapping[str, Any]) -> Any | None:
    """Resolve optional prover backend from tool params (callable, replay sequence, or OpenAI HTTP URL)."""
    if "prover_backend" in params and params["prover_backend"] is not None:
        return params["prover_backend"]

    # Deterministic offline replay list of candidate proofs (useful for pipelines & testing)
    candidates = params.get("candidate_proofs")
    if isinstance(candidates, list) and candidates:
        seq = [str(c) for c in candidates]
        state = {"i": 0}

        def _replay(_turn: ProverTurn) -> str:
            idx = min(state["i"], len(seq) - 1)
            state["i"] += 1
            return seq[idx]

        return _replay

    api_url = params.get("prover_api_url")
    if isinstance(api_url, str) and api_url.strip():
        return OpenAIProverClient(
            base_url=api_url.strip(),
            model=str(params.get("prover_model", "goedel-prover-v2-8b")),
            api_key=params.get("prover_api_key"),
            temperature=float(params.get("temperature", 0.0)),
            max_tokens=int(params.get("max_tokens", 2048)),
            timeout_sec=float(params.get("llm_timeout_sec", DEFAULT_LLM_TIMEOUT_SEC)),
            raw_exocore_mode=bool(params.get("raw_exocore_mode", False)),
        )
    return None


def _build_verifier_from_params(params: Mapping[str, Any]) -> Any:
    if "verifier" in params and params["verifier"] is not None:
        return _coerce_verifier(params["verifier"])
    backend = str(params.get("verifier_backend", "auto"))
    kimina_url = params.get("kimina_url")
    return build_verifier_backend(
        backend,
        kimina_url=str(kimina_url) if kimina_url else None,
        api_key=params.get("kimina_api_key"),
        project_dir=params.get("project_dir"),
        timeout_sec=float(params.get("timeout_sec", DEFAULT_VERIFIER_TIMEOUT_SEC)),
    )


def tool_lean4_neurosymbolic_prover(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning guaranteed JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "`params` must be a dictionary"}
        m = str(mode or "").strip().lower()

        if m == "audit_integrity":
            proof_code = str(params.get("proof_code", ""))
            target = params.get("target_statement")
            allow_nd = bool(params.get("allow_native_decide", False))
            rep = audit_lean4_proof_integrity(
                proof_code,
                target_statement=str(target) if target is not None else None,
                allow_native_decide=allow_nd,
            )
            return _to_json_safe({"ok": True, "mode": m, **rep.to_dict()})

        if m == "parse_diagnostics":
            raw_out = params.get("raw_output", "")
            rep = parse_lean4_diagnostics(raw_out)
            src = str(params.get("source_code", ""))
            fb = format_diagnostic_feedback(rep, source_code=src)
            return _to_json_safe({"ok": True, "mode": m, **rep.to_dict(), "feedback_text": fb})

        if m == "detect_environment":
            env = detect_lean4_environment(
                kimina_url=params.get("kimina_url"),
                probe_kimina=bool(params.get("probe_kimina", False)),
            )
            return _to_json_safe({"ok": True, "mode": m, **env})

        if m == "check_proof":
            proof_code = str(params.get("proof_code", ""))
            target = params.get("target_statement")
            allow_nd = bool(params.get("allow_native_decide", False))
            ver = _build_verifier_from_params(params)
            audit = audit_lean4_proof_integrity(
                proof_code,
                target_statement=str(target) if target is not None else None,
                allow_native_decide=allow_nd,
            )
            v_res = ver.verify(proof_code)
            verified = audit.passed and v_res.passed and v_res.exit_code == 0 and not v_res.has_sorry
            cert = None
            if verified and target:
                cert = seal_proof_certificate(
                    target_statement=str(target),
                    verified_proof=proof_code,
                    audit_report=audit,
                    verification=v_res,
                    method="direct_check",
                    llm_calls=0,
                    allow_native_decide=allow_nd,
                )
            return _to_json_safe(
                {
                    "ok": True,
                    "mode": m,
                    "verified": verified,
                    "audit": audit.to_dict(),
                    "verification": v_res.to_dict(),
                    "certificate": cert,
                }
            )

        if m == "pass0_symbolic":
            stmt = str(params.get("theorem_statement", ""))
            if not stmt.strip():
                return {"ok": False, "error": "Missing required parameter `theorem_statement`"}
            ver = _build_verifier_from_params(params)
            tactics = tuple(params.get("tactics", PASS0_SYMBOLIC_TACTICS))
            allow_nd = bool(params.get("allow_native_decide", False))
            res = run_pass0_symbolic_cascade(
                stmt,
                verifier=ver,
                tactics=tactics,
                allow_native_decide=allow_nd,
            )
            return _to_json_safe({"ok": True, "mode": m, **res.to_dict()})

        if m == "prove_goedel_loop":
            stmt = str(params.get("theorem_statement", ""))
            if not stmt.strip():
                return {"ok": False, "error": "Missing required parameter `theorem_statement`"}
            ver = _build_verifier_from_params(params)
            prover = _build_prover_from_params(params)
            loop = GoedelProverLoop(
                prover_backend=prover,
                verifier=ver,
                max_repair_rounds=int(params.get("max_repair_rounds", DEFAULT_MAX_REPAIR_ROUNDS)),
                run_pass0_first=bool(params.get("run_pass0_first", True)),
                pass0_tactics=tuple(params.get("tactics", PASS0_SYMBOLIC_TACTICS)),
                allow_native_decide=bool(params.get("allow_native_decide", False)),
            )
            res = loop.prove(stmt)
            return _to_json_safe({"ok": True, "mode": m, **res.to_dict()})

        if m == "extract_subgoals":
            skel = str(params.get("skeleton_code", ""))
            if not skel.strip():
                return {"ok": False, "error": "Missing required parameter `skeleton_code`"}
            sgs = extract_sorry_subgoals(skel)
            return _to_json_safe(
                {
                    "ok": True,
                    "mode": m,
                    "count": len(sgs),
                    "subgoals": [sg.to_dict() for sg in sgs],
                }
            )

        if m == "reassemble_subgoals":
            skel = str(params.get("skeleton_code", ""))
            solved = params.get("solved_subgoals")
            if not skel.strip():
                return {"ok": False, "error": "Missing required parameter `skeleton_code`"}
            if not isinstance(solved, Mapping):
                return {"ok": False, "error": "`solved_subgoals` must be a mapping"}
            assembled = reassemble_subgoal_proofs(skel, solved)
            audit = audit_lean4_proof_integrity(
                assembled,
                target_statement=params.get("target_statement"),
                allow_native_decide=bool(params.get("allow_native_decide", False)),
            )
            return _to_json_safe(
                {
                    "ok": True,
                    "mode": m,
                    "assembled_proof": assembled,
                    "audit": audit.to_dict(),
                }
            )

        if m == "prove_subgoals":
            stmt = str(params.get("theorem_statement", ""))
            skel = params.get("skeleton_code")
            if not stmt.strip() and isinstance(skel, str) and skel.strip():
                stmt = skel
            if not stmt.strip():
                return {"ok": False, "error": "Missing required parameter `theorem_statement` or `skeleton_code`"}
            ver = _build_verifier_from_params(params)
            prover = _build_prover_from_params(params)
            skeleton_be = params.get("skeleton_backend")
            res = prove_with_subgoal_decomposition(
                stmt,
                skeleton_code=str(skel) if skel is not None else None,
                verifier=ver,
                prover_backend=prover,
                skeleton_backend=skeleton_be,
                max_depth=int(params.get("max_depth", DEFAULT_MAX_SUBGOAL_DEPTH)),
                max_repair_rounds=int(params.get("max_repair_rounds", DEFAULT_MAX_REPAIR_ROUNDS)),
                pass0_tactics=tuple(params.get("tactics", PASS0_SYMBOLIC_TACTICS)),
                allow_native_decide=bool(params.get("allow_native_decide", False)),
            )
            return _to_json_safe({"ok": True, "mode": m, **res.to_dict()})

        if m == "verify_certificate":
            cert = params.get("certificate")
            if not isinstance(cert, Mapping):
                return {"ok": False, "error": "Missing required mapping parameter `certificate`"}
            exp_stmt = params.get("expected_statement")
            res = verify_proof_certificate(
                cert,
                expected_statement=str(exp_stmt) if exp_stmt is not None else None,
            )
            return _to_json_safe({"ok": True, "mode": m, **res})

        return {
            "ok": False,
            "error": (
                f"Unknown lean4_neurosymbolic_prover mode '{mode}'; expected one of: "
                "audit_integrity, parse_diagnostics, pass0_symbolic, prove_goedel_loop, "
                "prove_subgoals, extract_subgoals, reassemble_subgoals, verify_certificate, "
                "detect_environment, check_proof"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_lean4_neurosymbolic_prover(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'mode': ..., 'params': ...}`, flat dict, or JSON string."""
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

        return tool_lean4_neurosymbolic_prover(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Offline End-to-End Self-Demo & CLI
# ---------------------------------------------------------------------------


def run_offline_prover_demo() -> dict[str, Any]:
    """Run a 100% offline deterministic demo exercising Pass 0, Pass 1 (repair), and Pass 2 (subgoals)."""
    verifier = DeterministicLean4MockCompiler()

    # Pass 0: 0 LLM calls
    p0_thm = "theorem demo_add_bound (a b : Nat) (h1 : a >= 2) (h2 : b >= 3) : a + b >= 5 := by sorry"
    p0 = run_pass0_symbolic_cascade(p0_thm, verifier=verifier)

    # Pass 2: 2-lemma skeleton (Lemma 1 via Pass 0 omega, Lemma 2 via Pass 1 Round-1 repair)
    skeleton = (
        "theorem demo_two_lemma (a b c : Nat) (h1 : a >= 2) (h2 : b >= 3) (h_eq : c = a + b) :\n"
        "    (c - 5) ^ 2 + 1 >= 1 /\\ c >= 5 := by\n"
        "  have h_sum : c >= 5 := by\n"
        "    sorry\n"
        "  have h_both : (c - 5) ^ 2 + 1 >= 1 /\\ c >= 5 := by\n"
        "    sorry\n"
        "  exact h_both"
    )

    def _demo_prover(turn: ProverTurn) -> str:
        if turn.round_index == 0:
            return "constructor\n· nlinarith\n· exact h1"
        return "constructor\n· nlinarith\n· exact h_sum"

    p2 = prove_with_subgoal_decomposition(
        skeleton,
        skeleton_code=skeleton,
        verifier=verifier,
        prover_backend=_demo_prover,
    )
    cert_check = verify_proof_certificate(p2.certificate) if p2.certificate else {"valid": False}

    return {
        "pass0_verified": p0.verified,
        "pass0_tactic": p0.winning_tactic,
        "pass0_llm_calls": p0.llm_calls,
        "pass2_verified": p2.verified,
        "pass2_subgoals_solved": p2.subgoals_solved,
        "pass2_total_llm_calls": p2.total_llm_calls,
        "pass2_certificate_valid": cert_check["valid"],
        "pass2_certificate_sha256": p2.certificate["certificate_sha256"] if p2.certificate else None,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tool #37: Neuro-Symbolic Lean 4 / Z3 Theorem Prover, 2-Round Compiler Self-Correction "
            "& Recursive `sorry` Subgoal Orchestrator (Pure Python Stdlib)"
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Print LEAN4_PROVER_TOOL_SCHEMA JSON.")
    sub.add_parser("env", help="Detect local Lean 4 / Lake / Z3 / Kimina environment.")
    sub.add_parser("demo", help="Run offline deterministic Pass 0 + Pass 1 + Pass 2 demo.")

    p_cert = sub.add_parser("verify-cert", help="Verify a sealed SHA-256 Proof Certificate JSON file.")
    p_cert.add_argument("cert_path", help="Path to certificate JSON file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "schema":
        print(json.dumps(LEAN4_PROVER_TOOL_SCHEMA, indent=2))
        return 0
    if args.command == "env":
        print(json.dumps(detect_lean4_environment(), indent=2))
        return 0
    if args.command == "demo":
        res = run_offline_prover_demo()
        print(json.dumps(res, indent=2))
        return 0 if (res["pass0_verified"] and res["pass2_verified"] and res["pass2_certificate_valid"]) else 1
    if args.command == "verify-cert":
        doc = json.loads(Path(args.cert_path).read_text(encoding="utf-8"))
        out = verify_proof_certificate(doc)
        print(json.dumps(out, indent=2))
        return 0 if out["valid"] else 1
    return 2


__all__ = [
    "PROVER_ENGINE_VERSION",
    "CERTIFICATE_SCHEMA_VERSION",
    "PASS0_SYMBOLIC_TACTICS",
    "DEFAULT_MAX_REPAIR_ROUNDS",
    "DEFAULT_MAX_SUBGOAL_DEPTH",
    "LEAN4_PROVER_TOOL_SCHEMA",
    "Lean4Declaration",
    "IntegrityViolation",
    "ProofIntegrityReport",
    "Lean4Diagnostic",
    "DiagnosticReport",
    "VerificationResult",
    "DeterministicLean4MockCompiler",
    "LocalLeanSubprocessVerifier",
    "KiminaLeanServerClient",
    "CallableVerifierAdapter",
    "ProverTurn",
    "OpenAIProverClient",
    "Pass0Attempt",
    "Pass0Result",
    "RepairRoundRecord",
    "ProverRunResult",
    "GoedelProverLoop",
    "SorrySubgoal",
    "SubgoalProofRecord",
    "SubgoalDecompositionResult",
    "strip_lean4_comments_and_strings",
    "extract_lean4_declarations",
    "canonicalize_lean4_header",
    "audit_lean4_proof_integrity",
    "parse_lean4_diagnostics",
    "format_diagnostic_feedback",
    "detect_lean4_environment",
    "build_verifier_backend",
    "extract_lean4_code_from_response",
    "seal_proof_certificate",
    "verify_proof_certificate",
    "run_pass0_symbolic_cascade",
    "extract_sorry_subgoals",
    "reassemble_subgoal_proofs",
    "prove_with_subgoal_decomposition",
    "tool_lean4_neurosymbolic_prover",
    "run_lean4_neurosymbolic_prover",
    "run_offline_prover_demo",
]


if __name__ == "__main__":
    raise SystemExit(main())
