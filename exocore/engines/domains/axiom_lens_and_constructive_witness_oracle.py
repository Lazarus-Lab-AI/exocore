#!/usr/bin/env python3
"""Wave 30A Tool #85: Axiom-Lens, Premise-Smuggling Auditor, Constructive BHK
Witness Extractor + Kripke Countermodel Certifier, Mace4-Style SAT Finite-Model
Axiom Independence Finder & Simpson Reverse-Math / Exact Hyperreal Transfer Oracle.

100% pure Python standard library ONLY (ZERO third-party dependencies, ZERO
eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network,
strict fail-closed input/resource caps, constant-time SHA-256 receipts, and
guaranteed strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)`
on EVERY return path).

Four Deterministic Formal-Foundations Modes:
  1. `audit_axiom_footprint_and_smuggling`:
     - Comment- and string-aware declarative Lean 4 tokenizer & parser classifying
       proofs into 4 strict axiom tiers:
         * Tier 0 (Pure Constructive / ML-IL)
         * Tier 1 (Standard Lean Classical Triad: propext/Classical.choice/Quot.sound)
         * Tier 2 (Extra Accepted Mathlib/Univalence)
         * Tier 3 (Custom / Unaudited Axioms or sorry)
     - Computes Premise-Smuggling & Vacuity Scores detecting Prop-valued postulates
       smuggled into `structure` fields, `class` constraints, `variable` binders,
       uninstantiated structures ("Zero-Axiom Mirage"), and `False`-implying or
       pairwise-contradictory antecedents.
     - Detects eliminable classical tactics (`by_contra`, `Classical.em`,
       `by_cases`, `push_neg`, `Classical.choose`) on decidable finite/arithmetic
       domains (`Nat`, `Int`, `Bool`, `Fin`, `List`, `Decidable`) with constructive
       replacement hints.

  2. `constructive_witness_extract_and_check`:
     - Strict typed natural-deduction proof-tree verifier across Minimal Logic
       (`ML`), Intuitionistic Logic (`IL` with `ex_falso`), and Classical Logic
       (`CL` with `dne`/`lem`/`peirce`).
     - Terminating Dyckhoff `G4ip` (LJT) intuitionistic/minimal decision procedure
       that automatically synthesizes kernel-checked ND proof trees.
     - Curry-Howard BHK Witness Compiler with capture-avoiding bounded beta-
       normalizer and concrete executable witness verification.
     - Glivenko (`~~phi`) and Godel-Gentzen (`phi^g`) negative translations with
       independent `IL` proof certification.
     - Finite rooted-poset Kripke countermodel searcher & independent zero-trust
       forcing/monotonicity certifier falsifying non-intuitionistic laws (`LEM`,
       `DNE`, Peirce, Dummett, Weak LEM).

  3. `finite_model_axiom_independence`:
     - Pure-stdlib Mace4-style finite-model finder over `D_n = {0, ..., n-1}`
       using Tseitin/Mace4 equational flattening, Least-Number-Heuristic (LNH)
       symmetry breaking, and an embedded 2-watched-literal 1-UIP CDCL SAT solver.
     - Performs full leave-one-out axiom independence ablation & conjecture
       falsification over canonical algebraic/logical theories (`group_commutativity`
       -> discovers non-abelian S_3 at n=6; `heyting_boolean_lem` -> 3-element
       Heyting chain at n=3; `loop_associativity` -> non-associative loop at n=5;
       `partial_order_totality` -> incomparable pair at n=2; `ring_commutativity`
       -> non-commutative ring at n=4; `metric_triangle_ineq` -> non-metric
       distance at n=3) AND custom user-specified first-order axiom systems.
     - Independently verifies EVERY discovered Cayley/relation model via a
       zero-trust brute-force first-order evaluator returning explicit falsifying
       assignment witnesses.

  4. `reverse_math_and_multilens_reframer`:
     - Simpson Reverse Mathematics Big-Five classifier (`RCA_0`, `WKL_0`, `ACA_0`,
       `ATR_0`, `Pi1_1-CA_0`, plus `RT^2_2` non-Big-Five zoo & `ZFC`) with exact
       equivalence theorems and 6-lens (`L1`-`L6`) strategy routing.
     - Exact rational truncated Levi-Civita / Laurent hyperreal ring (`HyperFrac`
       over `fractions.Fraction`) computing exact non-standard derivatives
       `st((f(x+eps)-f(x))/eps)`, exact finite and infinite (`omega = 1/eps`)
       limits, and certified Archimedean standard `eps`-`delta` transfer bounds.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Module Metadata & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "axiom_lens_and_constructive_witness_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 85
WAVE_TAG = "Wave-30A"
SCHEMA_VERSION = "exocore.axiom_lens_and_constructive_witness_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.axiom_lens_and_constructive_witness_oracle_receipt.v1"
DEFAULT_CERT_REL_PATH = "audits/axiom_lens_and_constructive_witness_oracle_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "audit_axiom_footprint_and_smuggling",
    "constructive_witness_extract_and_check",
    "finite_model_axiom_independence",
    "reverse_math_and_multilens_reframer",
)
VALID_ACTIONS = SUPPORTED_ACTIONS

# Strict global security & resource caps (enforced BEFORE allocations/loops)
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 32_768
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_INPUT_LIST_LEN = 2_048
MAX_FORMULA_LEN = 2_048
MAX_FORMULA_ATOMS = 8
MAX_PROOF_NODES = 512
MAX_PROOF_DEPTH = 48
MAX_BETA_STEPS = 256
MAX_LJT_STEPS = 12_000
MAX_KRIPKE_WORLDS = 5
MAX_DOMAIN_SIZE = 7
MAX_FO_AXIOMS = 24
MAX_SAT_VARS = 40_000
MAX_SAT_CLAUSES = 180_000
MAX_SAT_CONFLICTS = 60_000
MAX_HYPER_ORDER = 10
MAX_HYPER_DEGREE = 16
MAX_ABS_NUM = 1_000_000_000

# Security rejection patterns for code/path injection payloads
_INJECTION_PATTERNS: tuple[str, ...] = (
    "__import__",
    "os.system",
    "os.popen",
    "subprocess.",
    "builtins.",
    "open('/etc/",
    'open("/etc/',
    "../etc/passwd",
    "/etc/passwd",
    "169.254.169.254",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% pure Python stdlib deterministic Wave-30A Tool #85: Axiom-Footprint & "
            "Premise-Smuggling Auditor, Constructive BHK Witness Extractor + Kripke Countermodel "
            "Certifier, Mace4-Style SAT Finite-Model Axiom Independence Finder & Simpson "
            "Reverse-Math / Exact Hyperreal Transfer Oracle (zero third-party deps, zero "
            "eval/exec/shell=True/pickle/yaml, strict finite JSON on every return path). "
            "Modes: "
            "`audit_axiom_footprint_and_smuggling` (Lean 4 declarative parser classifying Tier 0 "
            "Constructive / Tier 1 Standard Classical Triad / Tier 2 Extra Mathlib-Univalence / "
            "Tier 3 Custom-or-sorry, Premise-Smuggling & Vacuity Score, Zero-Axiom Mirage check, "
            "and eliminable classical tactics on decidable domains); "
            "`constructive_witness_extract_and_check` (typed natural-deduction proof verifier for "
            "ML/IL/CL, automatic LJT/G4ip intuitionistic prover, Curry-Howard BHK lambda witness "
            "compiler + beta-normalizer + witness evaluator, Glivenko/Godel-Gentzen negative "
            "translation with IL proof check, and finite Kripke countermodel certifier); "
            "`finite_model_axiom_independence` (Mace4-style SAT finite-model finder over D_n with "
            "leave-one-out axiom independence search & zero-trust FO verification for groups/S_3, "
            "Heyting-vs-Boolean, loops, posets, rings, metrics & custom FOL axiom sets); "
            "`reverse_math_and_multilens_reframer` (Simpson Big-Five classifier RCA_0..Pi1_1-CA_0 "
            "+ RT^2_2 zoo, 6-lens strategy router, and exact Fraction Levi-Civita HyperFrac "
            "infinitesimal calculus with certified standard eps-delta transfer bounds)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Axiom-lens oracle mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "`audit_axiom_footprint_and_smuggling` -> {lean_source, print_axioms_output?, "
                        "advertised_zero_axioms?}; "
                        "`constructive_witness_extract_and_check` -> {formula, logic?, proof_tree?, "
                        "check_kripke?, max_worlds?, compute_negative_translation?, witness_inputs?}; "
                        "`finite_model_axiom_independence` -> {preset?, signature?, axioms?, "
                        "candidate_axiom?, conjecture?, ablate_all?, min_domain_size?, "
                        "max_domain_size?, max_conflicts?}; "
                        "`reverse_math_and_multilens_reframer` -> {theorem?, statement?, lean_source?, "
                        "expression?, op?, x0?, eps_std?, truncation_order?, order?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
AXIOM_LENS_AND_CONSTRUCTIVE_WITNESS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_AXIOM_LENS_AND_CONSTRUCTIVE_WITNESS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization, SHA-256 Receipts & Fail-Closed Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 4:
        raise ValueError("Output nesting depth exceeded safe serialization cap")
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in output: {obj!r}")
        return obj
    if isinstance(obj, Fraction):
        return {
            "num": int(obj.numerator),
            "den": int(obj.denominator),
            "exact": f"{obj.numerator}/{obj.denominator}" if obj.denominator != 1 else str(obj.numerator),
            "approx": float(obj),
        }
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
    if isinstance(obj, set):
        return [_sanitize_json(v, _depth + 1) for v in sorted(obj, key=str)]
    raise ValueError(f"Unsupported type for strict JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean)
    return clean


def _fail(error: str, *, mode: str | None = None, error_code: str = "INVALID_INPUT") -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "error_code": error_code,
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)[:128]
    return _finalize_result(payload)


def _contains_injection_marker(text: str) -> str | None:
    low = text.lower()
    for pat in _INJECTION_PATTERNS:
        if pat.lower() in low:
            return pat
    return None


def _check_input_nesting(obj: Any, _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Input nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if isinstance(obj, dict):
        if len(obj) > MAX_INPUT_LIST_LEN:
            raise ValueError(f"Input dictionary exceeds maximum key count ({MAX_INPUT_LIST_LEN})")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Dictionary keys must be strings, got {type(k).__name__}")
            if len(k) > MAX_STRING_LEN:
                raise ValueError(f"Dictionary key exceeds maximum length ({MAX_STRING_LEN})")
            if k in ("path", "file_path", "repo_root", "target", "work_base_dir") and isinstance(v, str):
                if ".." in v or "/etc/" in v or v.startswith("/"):
                    raise ValueError(f"Filesystem path parameter '{k}' is disallowed in declarative oracle")
            _check_input_nesting(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_INPUT_LIST_LEN:
            raise ValueError(f"Input list exceeds maximum length ({MAX_INPUT_LIST_LEN})")
        for item in obj:
            _check_input_nesting(item, _depth + 1)
    elif isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise ValueError(f"Input string exceeds maximum length ({MAX_STRING_LEN})")
        marker = _contains_injection_marker(obj)
        if marker is not None:
            raise ValueError(f"Disallowed security/injection marker detected in input: {marker!r}")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point input rejected: {obj!r}")
        if abs(obj) > 1e100:
            raise ValueError(f"Floating-point magnitude exceeds safe bound: {obj!r}")
    elif isinstance(obj, int) and not isinstance(obj, bool):
        if abs(obj) > 10**30:
            raise ValueError("Integer magnitude exceeds safe bound (10^30)")


def _as_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise ValueError(f"Parameter '{name}'={val} out of allowed bounds [{min_val}, {max_val}]")
    return val


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _as_str(val: Any, name: str, *, max_len: int = MAX_STRING_LEN, allow_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' length {len(val)} exceeds cap {max_len}")
    if not allow_empty and not val.strip():
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    marker = _contains_injection_marker(val)
    if marker is not None:
        raise ValueError(f"Parameter '{name}' rejected due to disallowed marker {marker!r}")
    return val


def _as_fraction(val: Any, name: str, *, min_val: Fraction | None = None, max_val: Fraction | None = None) -> Fraction:
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a rational number (not bool)")
    if isinstance(val, Fraction):
        out = val
    elif isinstance(val, int):
        if abs(val) > MAX_ABS_NUM:
            raise ValueError(f"Parameter '{name}' integer magnitude exceeds {MAX_ABS_NUM}")
        out = Fraction(val, 1)
    elif isinstance(val, float):
        if not math.isfinite(val) or abs(val) > MAX_ABS_NUM:
            raise ValueError(f"Parameter '{name}' float is non-finite or out of range")
        out = Fraction(val).limit_denominator(1_000_000)
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 64 or not re.fullmatch(r"[+-]?\d+(?:/[+-]?\d+|\.\d+)?", s):
            raise ValueError(f"Parameter '{name}' is not a valid rational literal: {val!r}")
        out = Fraction(s)
        if abs(out.numerator) > MAX_ABS_NUM * 1000 or abs(out.denominator) > MAX_ABS_NUM * 1000:
            raise ValueError(f"Parameter '{name}' rational components exceed safe bound")
    else:
        raise ValueError(f"Parameter '{name}' must be numeric or rational string, got {type(val).__name__}")
    if min_val is not None and out < min_val:
        raise ValueError(f"Parameter '{name}'={out} is below minimum {min_val}")
    if max_val is not None and out > max_val:
        raise ValueError(f"Parameter '{name}'={out} exceeds maximum {max_val}")
    return out


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_bytes = _strict_dumps(clean_payload, sort_keys=True).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    envelope = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    envelope_bytes = _strict_dumps(envelope, sort_keys=True).encode("utf-8")
    envelope["receipt_sha256"] = hashlib.sha256(envelope_bytes).hexdigest()
    return _finalize_result(envelope)


def verify_axiom_lens_receipt(receipt_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Constant-time SHA-256 verification of a sealed certification receipt."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "reason": "Receipt file does not exist"})
            data = json.loads(p.read_text(encoding="utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
        else:
            return _finalize_result({"valid": False, "reason": "Receipt must be a mapping or file path"})

        if not isinstance(data, dict) or "payload" not in data:
            return _finalize_result({"valid": False, "reason": "Missing 'payload' in receipt"})
        claimed_payload_hash = str(data.get("payload_sha256", ""))
        claimed_receipt_hash = str(data.get("receipt_sha256", ""))
        if len(claimed_payload_hash) != 64 or len(claimed_receipt_hash) != 64:
            return _finalize_result({"valid": False, "reason": "Malformed SHA-256 digest length"})

        calc_payload_hash = hashlib.sha256(
            _strict_dumps(data["payload"], sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope_copy = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_hash = hashlib.sha256(
            _strict_dumps(envelope_copy, sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_ok = hmac.compare_digest(claimed_payload_hash, calc_payload_hash)
        receipt_ok = hmac.compare_digest(claimed_receipt_hash, calc_receipt_hash)
        return _finalize_result({
            "valid": bool(payload_ok and receipt_ok),
            "payload_sha256_match": bool(payload_ok),
            "receipt_sha256_match": bool(receipt_ok),
            "schema_version": data.get("schema_version"),
        })
    except Exception as exc:
        return _finalize_result({"valid": False, "reason": _truncate_err(str(exc))})


# ===========================================================================
# MODE 1: `audit_axiom_footprint_and_smuggling`
# ===========================================================================
STANDARD_LEAN_TRIAD: frozenset[str] = frozenset({
    "propext",
    "Classical.choice",
    "Quot.sound",
})

TIER2_ACCEPTED_EXTRA_AXIOMS: frozenset[str] = frozenset({
    "Univalence",
    "univalence",
    "ua",
    "HoTT.Univalence",
    "PropositionalResizing",
    "CountableChoice",
    "DependentChoice",
    "GrothendieckUniverse",
    "InaccessibleCardinal",
    "UltrafilterLemma",
    "MarkovPrinciple",
    "Mathlib.Univalence",
    "Mathlib.Choice.CountableChoice",
    "Mathlib.Choice.DependentChoice",
    "FunExt",
})

TIER3_UNSOUND_OR_UNAUDITED_MARKERS: frozenset[str] = frozenset({
    "sorryAx",
    "sorry",
    "admit",
})

CLASSICAL_TACTIC_PATTERNS: tuple[tuple[str, str], ...] = (
    ("by_contra", "Proof by contradiction (uses Classical.byContradiction / Classical.choice)"),
    ("Classical.em", "Explicit Law of Excluded Middle"),
    ("Classical.byCases", "Classical case split on arbitrary Prop"),
    ("Classical.choose", "Hilbert epsilon / Axiom of Choice witness extraction"),
    ("Classical.indefiniteDescription", "Classical indefinite description"),
    ("Classical.choice", "Direct Axiom of Choice invocation"),
    ("by_cases", "Case split (imports Classical.em unless Decidable instance exists)"),
    ("push_neg", "Classical quantifier/connective negation pushing"),
    ("contrapose", "Classical contraposition"),
    ("not_not", "Double-negation elimination"),
    ("Nonempty.some", "Choice extraction from Nonempty"),
    ("tauto", "Classical propositional tautology tactic"),
)

DECIDABLE_DOMAIN_TOKENS: frozenset[str] = frozenset({
    "Nat", "ℕ", "Int", "ℤ", "Bool", "Fin", "List", "BitVec", "Char",
    "String", "ZMod", "Decidable", "DecidableEq", "DecidablePred", "Fintype",
    "UInt8", "UInt16", "UInt32", "UInt64",
})

ANALYTIC_UNDECIDABLE_TOKENS: frozenset[str] = frozenset({
    "Real", "ℝ", "Complex", "ℂ", "Filter", "TopologicalSpace", "Measure",
    "Ultrafilter", "Banach", "Hilbert", "Smooth", "Differentiable",
    "Continuous", "IsCompact", "Tendsto", "Set",
})

PROP_INDICATOR_TOKENS: tuple[str, ...] = (
    "=", "≠", "≤", "≥", "<", ">", "∀", "∃", "↔", "∧", "∨", "¬",
    "Prop", "False", "True", "Is", "Has", "Nonempty", "Inhabited",
    "Symmetric", "Positive", "Gaussian", "Relativistic", "Born",
    "Continuous", "Measurable", "Monotone", "Injective", "Surjective",
    "Bijective", "Commutative", "Associative", "Distributive",
)

PROP_FIELD_PREFIXES: tuple[str, ...] = (
    "h_", "h", "ax_", "axiom_", "law_", "prop_", "cond_", "inv_",
    "assoc", "comm", "dist", "pos", "symm", "refl", "trans", "antisymm",
    "unique", "nonneg", "bound", "norm", "ent", "born", "gauss",
)


def _strip_lean_comments_and_strings(source: str) -> tuple[str, list[str]]:
    """Linear-time Lean 4 comment & string stripper (nested /- -/, line --, strings)."""
    n = len(source)
    out: list[str] = []
    comments: list[str] = []
    i = 0
    while i < n:
        ch = source[i]
        # Line comment --
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            start = i
            while i < n and source[i] != "\n":
                i += 1
            comments.append(source[start:i])
            out.append(" ")
            continue
        # Nested block comment /- ... -/
        if ch == "/" and i + 1 < n and source[i + 1] == "-":
            start = i
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "-":
                    depth += 1
                    i += 2
                elif source[i] == "-" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            comments.append(source[start:i])
            out.append(" ")
            continue
        # String literal "..."
        if ch == '"':
            out.append('""')
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), comments


def _extract_balanced_binders(header: str) -> list[tuple[str, str, str]]:
    """Extract `(name : Type)`, `{name : Type}`, `[Type]` binders linearly."""
    binders: list[tuple[str, str, str]] = []
    pairs = {"(": ")", "{": "}", "[": "]"}
    n = len(header)
    i = 0
    while i < n:
        ch = header[i]
        if ch in pairs:
            close = pairs[ch]
            depth = 1
            start = i + 1
            i += 1
            while i < n and depth > 0:
                if header[i] == ch:
                    depth += 1
                elif header[i] == close:
                    depth -= 1
                i += 1
            content = header[start : i - 1].strip()
            if content:
                if ":" in content:
                    lhs, rhs = content.split(":", 1)
                    binders.append((ch, lhs.strip(), rhs.strip()))
                else:
                    binders.append((ch, "", content))
        else:
            i += 1
    return binders


def _looks_like_prop_type(field_name: str, type_expr: str) -> bool:
    t = type_expr.strip()
    if not t:
        return False
    # Explicit data types like `Type`, `Type u`, `Sort`, `Nat`, `α → α → α` without Prop markers
    if re.fullmatch(r"(?:Type(?:\s+\w+)?|Sort(?:\s+\w+)?|Nat|ℕ|Int|ℤ|Bool|Float|Real|ℝ|String)", t):
        return False
    if any(tok in t for tok in ("=", "≠", "≤", "≥", "<", ">", "∀", "∃", "↔", "∧", "∨", "¬", "False", "True", "Prop")):
        return True
    if any(re.search(rf"\b{re.escape(tok)}", t) for tok in (
        "Is", "Has", "Nonempty", "Continuous", "Measurable", "Symmetric", "Positive",
        "Gaussian", "Relativistic", "Born", "Monotone", "Injective", "Surjective",
        "Bijective", "Commutative", "Associative", "Distributive", "Linear", "Bounded",
        "Compact", "Converges", "Equiv",
    )):
        return True
    fname = field_name.strip().lower()
    if fname and any(fname.startswith(p) and (len(fname) > len(p) or p in ("assoc", "comm", "symm", "refl", "trans")) for p in PROP_FIELD_PREFIXES):
        if "->" in t or "→" in t or " " in t:
            return True
    return False


def _detect_contradictory_hypotheses(hyp_exprs: list[str]) -> list[dict[str, str]]:
    """Detect direct False, impossible arithmetic, and pairwise-contradictory hypotheses."""
    findings: list[dict[str, str]] = []
    norm_hyps = [re.sub(r"\s+", " ", h.strip()) for h in hyp_exprs if h.strip()]

    # Direct vacuity triggers
    for h in norm_hyps:
        if h == "False" or re.search(r"\bFalse\b", h) and "→" not in h and "->" not in h and "¬" not in h:
            findings.append({"kind": "direct_false_hypothesis", "witness": h})
        if re.fullmatch(r"0\s*=\s*1|1\s*=\s*0|True\s*=\s*False|False\s*=\s*True", h):
            findings.append({"kind": "absurd_equality", "witness": h})
        else:
            # Ground false integer equality (e.g. `2 + 2 = 5`, `3 * 4 = 11`, `7 = 8`)
            h_clean = h.strip("() ")
            m_int_eq = re.fullmatch(r"(-?\d+)\s*=\s*(-?\d+)", h_clean)
            if m_int_eq and int(m_int_eq.group(1)) != int(m_int_eq.group(2)):
                findings.append({"kind": "absurd_equality", "witness": h})
            else:
                m_arith = re.fullmatch(r"(-?\d+)\s*([+\-*])\s*(-?\d+)\s*=\s*(-?\d+)", h_clean)
                if m_arith:
                    lhs_a, op_s, lhs_b, rhs_c = int(m_arith.group(1)), m_arith.group(2), int(m_arith.group(3)), int(m_arith.group(4))
                    val = (lhs_a + lhs_b) if op_s == "+" else ((lhs_a - lhs_b) if op_s == "-" else (lhs_a * lhs_b))
                    if val != rhs_c:
                        findings.append({"kind": "absurd_equality", "witness": h})
        # Irreflexive strict inequality x < x or x > x or x ≠ x
        m_irref = re.fullmatch(r"([A-Za-z_]\w*)\s*(?:<|>|≠|!=)\s*\1", h)
        if m_irref:
            findings.append({"kind": "irreflexive_contradiction", "witness": h})
        # Negative Nat literal check (e.g. `n < 0` where Nat is present)
        if re.fullmatch(r"[A-Za-z_]\w*\s*<\s*0", h):
            findings.append({"kind": "nat_lt_zero_candidate", "witness": h})

    # Negation pairs: P and ¬P / Not P
    pos_set: set[str] = set()
    neg_map: dict[str, str] = {}
    eq_map: dict[tuple[str, str], str] = {}
    neq_map: dict[tuple[str, str], str] = {}
    lt_pairs: dict[tuple[str, str], str] = {}
    eq_const: dict[str, list[tuple[int, str]]] = {}
    lower_bound: dict[str, list[tuple[int, bool, str]]] = {}  # var -> (val, strict, raw)
    upper_bound: dict[str, list[tuple[int, bool, str]]] = {}

    for h in norm_hyps:
        stripped = h.strip("() ")
        m_neg = re.fullmatch(r"(?:¬|Not\s+|~)\s*\(?([^()]+)\)?", stripped)
        if m_neg:
            inner = m_neg.group(1).strip()
            neg_map[inner] = h
        else:
            pos_set.add(stripped)

        m_eq = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*([A-Za-z0-9_-]+)", stripped)
        if m_eq:
            a, b = m_eq.group(1), m_eq.group(2)
            eq_map[(a, b)] = h
            eq_map[(b, a)] = h
            if re.fullmatch(r"-?\d+", b):
                eq_const.setdefault(a, []).append((int(b), h))
        m_neq = re.fullmatch(r"([A-Za-z_]\w*)\s*(?:≠|!=)\s*([A-Za-z0-9_-]+)", stripped)
        if m_neq:
            a, b = m_neq.group(1), m_neq.group(2)
            neq_map[(a, b)] = h
            neq_map[(b, a)] = h

        m_lt = re.fullmatch(r"([A-Za-z_]\w*)\s*<\s*([A-Za-z_]\w*)", stripped)
        if m_lt:
            lt_pairs[(m_lt.group(1), m_lt.group(2))] = h
        m_gt = re.fullmatch(r"([A-Za-z_]\w*)\s*>\s*([A-Za-z_]\w*)", stripped)
        if m_gt:
            lt_pairs[(m_gt.group(2), m_gt.group(1))] = h

        m_v_cmp = re.fullmatch(r"([A-Za-z_]\w*)\s*(<=|≤|<|>=|≥|>)\s*(-?\d+)", stripped)
        if m_v_cmp:
            var, op, num_s = m_v_cmp.group(1), m_v_cmp.group(2), int(m_v_cmp.group(3))
            if op in (">", ">=", "≥"):
                lower_bound.setdefault(var, []).append((num_s, op == ">", h))
            else:
                upper_bound.setdefault(var, []).append((num_s, op == "<", h))

    for inner, neg_h in neg_map.items():
        if inner in pos_set:
            findings.append({"kind": "direct_negation_pair", "witness": f"{inner} AND {neg_h}"})
    for pair, eq_h in eq_map.items():
        if pair in neq_map and pair[0] <= pair[1]:
            findings.append({"kind": "equality_disequality_pair", "witness": f"{eq_h} AND {neq_map[pair]}"})
    for (a, b), h1 in lt_pairs.items():
        if (b, a) in lt_pairs and a < b:
            findings.append({"kind": "strict_order_cycle", "witness": f"{h1} AND {lt_pairs[(b, a)]}"})
    for var, vals in eq_const.items():
        distinct = {v: raw for v, raw in vals}
        if len(distinct) >= 2:
            items = sorted(distinct.items())
            findings.append({"kind": "conflicting_constant_equalities", "witness": f"{items[0][1]} AND {items[1][1]}"})
    for var in set(lower_bound) & set(upper_bound):
        for lb, lb_strict, h_lb in lower_bound[var]:
            for ub, ub_strict, h_ub in upper_bound[var]:
                if lb > ub or (lb == ub and (lb_strict or ub_strict)):
                    findings.append({"kind": "unsatisfiable_interval_bounds", "witness": f"{h_lb} AND {h_ub}"})
    # Also check eq_const against bounds
    for var, vals in eq_const.items():
        for cval, h_eq in vals:
            for lb, lb_strict, h_lb in lower_bound.get(var, []):
                if cval < lb or (lb_strict and cval <= lb):
                    findings.append({"kind": "equality_violates_lower_bound", "witness": f"{h_eq} AND {h_lb}"})
            for ub, ub_strict, h_ub in upper_bound.get(var, []):
                if cval > ub or (ub_strict and cval >= ub):
                    findings.append({"kind": "equality_violates_upper_bound", "witness": f"{h_eq} AND {h_ub}"})

    # Deduplicate while preserving order
    seen: set[tuple[str, str]] = set()
    uniq: list[dict[str, str]] = []
    for f in findings:
        key = (f["kind"], f["witness"])
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def solve_audit_axiom_footprint_and_smuggling(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1: Lean 4 Axiom-Footprint Tiering, Premise-Smuggling & Eliminable-Classicality Audit."""
    lean_source = _as_str(params.get("lean_source", ""), "lean_source", max_len=MAX_STRING_LEN, allow_empty=True)
    print_axioms_output = _as_str(
        params.get("print_axioms_output", ""),
        "print_axioms_output",
        max_len=8_192,
        allow_empty=True,
    )
    if not lean_source.strip() and not print_axioms_output.strip():
        raise ValueError("Provide non-empty 'lean_source' and/or 'print_axioms_output'")
    advertised_zero_axioms = _as_bool(params.get("advertised_zero_axioms", False), "advertised_zero_axioms")

    cleaned, comments = _strip_lean_comments_and_strings(lean_source)
    lines = cleaned.splitlines()

    # 1. Parse explicit `#print axioms` output if provided
    printed_axioms: list[str] = []
    print_axioms_claims_empty = False
    if print_axioms_output.strip():
        if re.search(r"does\s+not\s+depend\s+on\s+any\s+axioms", print_axioms_output, re.IGNORECASE):
            print_axioms_claims_empty = True
        for m in re.finditer(r"depends\s+on\s+axioms:\s*\[([^\]]*)\]", print_axioms_output):
            raw_list = [tok.strip() for tok in m.group(1).split(",") if tok.strip()]
            printed_axioms.extend(raw_list)

    # 2. Scan Lean source for custom `axiom`, `sorry`, `admit`, `unsafe`, `implemented_by`, `native_decide`
    custom_axioms: list[dict[str, Any]] = []
    tier2_axioms_found: list[str] = []
    tier1_axioms_found: list[str] = []
    unsound_markers: list[dict[str, Any]] = []
    uses_ex_falso = False

    for lineno, line in enumerate(lines, start=1):
        m_ax = re.match(r"^\s*(?:private\s+|protected\s+)?axiom\s+([A-Za-z_][\w.']*)\s*(.*)$", line)
        if m_ax:
            ax_name = m_ax.group(1)
            ax_sig = m_ax.group(2).strip()
            if ax_name in STANDARD_LEAN_TRIAD:
                tier1_axioms_found.append(ax_name)
            elif ax_name in TIER2_ACCEPTED_EXTRA_AXIOMS or ax_name.startswith(("HoTT.", "Mathlib.")):
                tier2_axioms_found.append(ax_name)
            else:
                custom_axioms.append({"name": ax_name, "line": lineno, "signature": ax_sig[:200]})

        for tok in ("sorry", "sorryAx", "admit"):
            if re.search(rf"\b{tok}\b", line):
                unsound_markers.append({"marker": tok, "line": lineno})
        if re.search(r"\bunsafe\b", line):
            unsound_markers.append({"marker": "unsafe", "line": lineno})
        if re.search(r"implemented_by", line):
            unsound_markers.append({"marker": "implemented_by", "line": lineno})
        if re.search(r"\bnative_decide\b", line):
            unsound_markers.append({"marker": "native_decide_compiler_trust", "line": lineno})
        if re.search(r"\b(?:False\.elim|absurd|exfalso|nomatch)\b", line):
            uses_ex_falso = True
        if re.search(r"\bopen\s+Classical\b", line):
            tier1_axioms_found.append("Classical.choice")
        for std_ax in STANDARD_LEAN_TRIAD:
            if re.search(rf"\b{re.escape(std_ax)}\b", line):
                tier1_axioms_found.append(std_ax)
        for t2_ax in TIER2_ACCEPTED_EXTRA_AXIOMS:
            if re.search(rf"\b{re.escape(t2_ax)}\b", line):
                tier2_axioms_found.append(t2_ax)

    # Integrate printed axioms
    for ax in printed_axioms:
        if ax in STANDARD_LEAN_TRIAD:
            tier1_axioms_found.append(ax)
        elif ax in TIER2_ACCEPTED_EXTRA_AXIOMS or ax.startswith(("HoTT.", "Mathlib.")):
            tier2_axioms_found.append(ax)
        elif ax in TIER3_UNSOUND_OR_UNAUDITED_MARKERS:
            unsound_markers.append({"marker": ax, "line": 0})
        else:
            custom_axioms.append({"name": ax, "line": 0, "signature": "from #print axioms"})

    # 3. Parse `structure` and `class` declarations for smuggled Prop postulates
    structures: list[dict[str, Any]] = []
    all_smuggled_hyps: list[str] = []
    struct_re = re.compile(r"^\s*(?:private\s+|protected\s+)?(structure|class)\s+([A-Za-z_][\w']*)\b(.*)$")
    top_decl_re = re.compile(
        r"^\s*(?:@\[.*?\]\s*)?(?:private\s+|protected\s+|noncomputable\s+|partial\s+)?"
        r"(?:structure|class|inductive|theorem|lemma|def|abbrev|instance|example|axiom|variable|section|namespace|end|open|#print)\b"
    )

    idx = 0
    while idx < len(lines):
        m_st = struct_re.match(lines[idx])
        if m_st:
            kind = m_st.group(1)
            name = m_st.group(2)
            header = m_st.group(3)
            start_line = idx + 1
            fields: list[dict[str, Any]] = []
            # Also inspect structure header binders
            for b_open, b_lhs, b_rhs in _extract_balanced_binders(header):
                if _looks_like_prop_type(b_lhs, b_rhs):
                    fields.append({"name": b_lhs or "<header_constraint>", "type": b_rhs[:160], "is_prop_postulate": True})
                    all_smuggled_hyps.append(b_rhs)

            idx += 1
            base_indent = len(lines[start_line - 1]) - len(lines[start_line - 1].lstrip(" \t"))
            while idx < len(lines):
                ln = lines[idx]
                cur_indent = len(ln) - len(ln.lstrip(" \t"))
                if ln.strip() and cur_indent <= base_indent and top_decl_re.match(ln):
                    break
                m_fld = re.match(r"^\s+([A-Za-z_][\w']*)\s*:\s*(.+)$", ln)
                if m_fld:
                    fname, ftype = m_fld.group(1), m_fld.group(2).strip()
                    is_prop = _looks_like_prop_type(fname, ftype)
                    fields.append({"name": fname, "type": ftype[:160], "is_prop_postulate": is_prop})
                    if is_prop:
                        all_smuggled_hyps.append(ftype)
                idx += 1

            # Check whether this structure/class has an explicit inhabited witness in the file
            witness_pat = re.compile(
                rf"\b(?:instance|example|def)\b[^\n]*:\s*(?:Nonempty\s+)?{re.escape(name)}\b"
            )
            has_witness = bool(witness_pat.search(cleaned))
            prop_fields = [f for f in fields if f["is_prop_postulate"]]
            data_fields = [f for f in fields if not f["is_prop_postulate"]]
            structures.append({
                "kind": kind,
                "name": name,
                "line": start_line,
                "total_fields": len(fields),
                "data_field_count": len(data_fields),
                "prop_postulate_count": len(prop_fields),
                "prop_postulates": prop_fields,
                "has_inhabited_witness": has_witness,
                "uninstantiated_smuggling_risk": bool(len(prop_fields) >= 2 and not has_witness),
            })
            continue
        idx += 1

    # 4. Parse `variable` binders
    variable_postulates: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, start=1):
        m_var = re.match(r"^\s*variable\s+(.+)$", line)
        if m_var:
            for b_open, b_lhs, b_rhs in _extract_balanced_binders(m_var.group(1)):
                is_prop = _looks_like_prop_type(b_lhs, b_rhs) or b_open == "["
                if is_prop:
                    variable_postulates.append({
                        "line": lineno,
                        "binder": b_open,
                        "name": b_lhs or "<anonymous>",
                        "type": b_rhs[:160],
                    })
                    all_smuggled_hyps.append(b_rhs)

    # 5. Parse `theorem` / `lemma` / `def` blocks: hypotheses, vacuity, classical tactics
    declarations: list[dict[str, Any]] = []
    eliminable_classical: list[dict[str, Any]] = []
    classical_tactics_found: list[dict[str, Any]] = []
    decl_re = re.compile(
        r"^\s*(?:private\s+|protected\s+|noncomputable\s+)?(theorem|lemma|def|example)\s*([A-Za-z_][\w']*|\s*)\b(.*)$"
    )
    struct_names = {s["name"]: s for s in structures}

    idx = 0
    while idx < len(lines):
        m_decl = decl_re.match(lines[idx])
        if m_decl:
            dkind = m_decl.group(1)
            dname = m_decl.group(2).strip() or f"<anonymous_{idx + 1}>"
            start_line = idx + 1
            base_indent = len(lines[idx]) - len(lines[idx].lstrip(" \t"))
            block_lines = [lines[idx]]
            idx += 1
            while idx < len(lines):
                ln = lines[idx]
                cur_indent = len(ln) - len(ln.lstrip(" \t"))
                if ln.strip() and cur_indent <= base_indent and top_decl_re.match(ln):
                    break
                block_lines.append(ln)
                idx += 1
            block_text = "\n".join(block_lines)
            # Split header vs proof body at `:=`
            if ":=" in block_text:
                header_part, body_part = block_text.split(":=", 1)
            else:
                header_part, body_part = block_text, ""

            binders = _extract_balanced_binders(header_part)
            prop_var_names: set[str] = set()
            for _, b_lhs, b_rhs in binders:
                if b_rhs.strip() == "Prop":
                    for pv in b_lhs.split():
                        prop_var_names.add(pv.strip())

            prop_hyps: list[str] = []
            bundled_struct_refs: list[str] = []
            for b_open, b_lhs, b_rhs in binders:
                rhs_clean = b_rhs.strip()
                is_prop_hyp = (
                    _looks_like_prop_type(b_lhs, rhs_clean)
                    or rhs_clean in prop_var_names
                    or (
                        bool(re.fullmatch(r"h(?:[0-9_]\w*|[A-Z]\w*)?", b_lhs.strip()))
                        and rhs_clean not in ("Prop", "Type", "Nat", "ℕ", "Int", "ℤ", "Bool", "Real", "ℝ", "String")
                    )
                )
                if is_prop_hyp and rhs_clean != "Prop":
                    prop_hyps.append(rhs_clean)
                for sname in struct_names:
                    if re.search(rf"\b{re.escape(sname)}\b", b_rhs):
                        bundled_struct_refs.append(sname)
                        for pf in struct_names[sname]["prop_postulates"]:
                            prop_hyps.append(pf["type"])

            # Also check arrow-chained hypotheses before final conclusion in header
            # e.g. `theorem foo : False -> 0 = 1` or `∀ n : Nat, n < 0 → False`
            if ":" in header_part:
                sig_after_colon = header_part.split(":", 1)[1]
                arrow_parts = [p.strip() for p in re.split(r"(?:→|->)", sig_after_colon) if p.strip()]
                if len(arrow_parts) >= 2:
                    for ant in arrow_parts[:-1]:
                        if _looks_like_prop_type("", ant) and ant not in prop_hyps:
                            prop_hyps.append(ant)

            contradictions = _detect_contradictory_hypotheses(prop_hyps)
            # Filter nat_lt_zero_candidate unless Nat/ℕ appears in header
            has_nat = bool(re.search(r"\b(?:Nat|ℕ)\b", header_part))
            contradictions = [
                c for c in contradictions
                if c["kind"] != "nat_lt_zero_candidate" or has_nat
            ]

            # Detect classical tactics in body
            has_decidable_domain = any(re.search(rf"\b{re.escape(tok)}\b", header_part + " " + body_part) for tok in DECIDABLE_DOMAIN_TOKENS)
            has_analytic_domain = any(re.search(rf"\b{re.escape(tok)}\b", header_part + " " + body_part) for tok in ANALYTIC_UNDECIDABLE_TOKENS)

            decl_classical: list[dict[str, Any]] = []
            for tactic_name, reason in CLASSICAL_TACTIC_PATTERNS:
                if re.search(rf"\b{re.escape(tactic_name)}\b", body_part):
                    tier1_axioms_found.append("Classical.choice")
                    is_eliminable = bool(has_decidable_domain and not has_analytic_domain)
                    replacement = (
                        "Use `decide`, `omega`, or `if h : P then ... else ...` via `Decidable` instance"
                        if is_eliminable
                        else "Likely genuinely non-constructive over analytic/infinite domain; keep under Tier 1"
                    )
                    entry = {
                        "declaration": dname,
                        "line": start_line,
                        "tactic": tactic_name,
                        "reason": reason,
                        "eliminable_on_decidable_domain": is_eliminable,
                        "constructive_hint": replacement,
                    }
                    decl_classical.append(entry)
                    classical_tactics_found.append(entry)
                    if is_eliminable:
                        eliminable_classical.append(entry)

            declarations.append({
                "kind": dkind,
                "name": dname,
                "line": start_line,
                "hypothesis_count": len(prop_hyps),
                "bundled_structure_refs": sorted(set(bundled_struct_refs)),
                "vacuity_contradictions": contradictions,
                "classical_tactics": [c["tactic"] for c in decl_classical],
            })
            continue
        idx += 1

    # Also check global contradictions across all smuggled structure/variable postulates
    global_contradictions = _detect_contradictory_hypotheses(all_smuggled_hyps)
    if not re.search(r"\b(?:Nat|ℕ)\b", cleaned):
        global_contradictions = [c for c in global_contradictions if c["kind"] != "nat_lt_zero_candidate"]
    decl_contradictions = [c for d in declarations for c in d["vacuity_contradictions"]]
    all_contradictions = global_contradictions + decl_contradictions

    # 6. Deduplicate axiom sets & assign strict 4-tier classification
    tier1_unique = sorted(set(tier1_axioms_found))
    tier2_unique = sorted(set(tier2_axioms_found))
    tier3_custom_names = sorted({a["name"] for a in custom_axioms})
    tier3_unsound_names = sorted({m["marker"] for m in unsound_markers})

    if tier3_custom_names or tier3_unsound_names:
        tier_level = 3
        tier_code = "TIER_3_CUSTOM_OR_SORRY"
        tier_label = "Tier 3 (Custom / Unaudited Axioms or sorry)"
    elif tier2_unique:
        tier_level = 2
        tier_code = "TIER_2_EXTRA_ACCEPTED_MATHLIB_UNIVALENCE"
        tier_label = "Tier 2 (Extra Accepted Mathlib/Univalence)"
    elif tier1_unique:
        tier_level = 1
        tier_code = "TIER_1_STANDARD_LEAN_CLASSICAL"
        tier_label = "Tier 1 (Standard Lean Classical Triad: propext/Classical.choice/Quot.sound)"
    else:
        tier_level = 0
        tier_code = "TIER_0_PURE_CONSTRUCTIVE"
        tier_label = "Tier 0 (Pure Constructive / ML-IL)"

    constructive_subtier = "N/A"
    if tier_level == 0:
        constructive_subtier = "IL (Intuitionistic with ex_falso)" if uses_ex_falso else "ML (Pure Minimal Logic)"

    # 7. Compute Premise-Smuggling & Vacuity Scores
    struct_prop_total = sum(s["prop_postulate_count"] for s in structures)
    uninstantiated_struct_props = sum(
        s["prop_postulate_count"] for s in structures if not s["has_inhabited_witness"]
    )
    var_prop_total = len(variable_postulates)
    thm_hyp_total = sum(d["hypothesis_count"] for d in declarations)
    smuggled_postulate_count = struct_prop_total + var_prop_total
    global_axiom_count = len(tier1_unique) + len(tier2_unique) + len(tier3_custom_names)

    # Smuggling score in [0.0, 1.0]: weighted combination of uninstantiated structure postulates,
    # variable-scoped postulates, and high premise-to-global-axiom ratio.
    raw_smug = (
        0.18 * uninstantiated_struct_props
        + 0.08 * (struct_prop_total - uninstantiated_struct_props)
        + 0.12 * var_prop_total
        + (0.15 if (advertised_zero_axioms or print_axioms_claims_empty) and smuggled_postulate_count >= 2 else 0.0)
        + (0.04 * max(0, thm_hyp_total - 2))
    )
    smuggling_score = round(min(1.0, raw_smug), 4)
    vacuity_score = round(min(1.0, 0.65 * len(all_contradictions) + (0.25 if uninstantiated_struct_props >= 3 else 0.0)), 4)

    zero_axiom_mirage = bool(
        len(tier3_custom_names) == 0
        and len(tier3_unsound_names) == 0
        and (smuggled_postulate_count >= 2 or uninstantiated_struct_props >= 2)
        and (
            tier_level <= 1
            or print_axioms_claims_empty
            or advertised_zero_axioms
            or any("0 custom axiom" in c.lower() or "zero axiom" in c.lower() or "single axiom" in c.lower() for c in comments)
        )
    )
    premise_to_global_ratio = round(
        float(smuggled_postulate_count + thm_hyp_total) / float(max(1, global_axiom_count)),
        4,
    )

    return _finalize_result({
        "ok": True,
        "verified": True,
        "mode": "audit_axiom_footprint_and_smuggling",
        "axiom_tier": {
            "tier_level": tier_level,
            "tier_code": tier_code,
            "tier_label": tier_label,
            "constructive_subtier": constructive_subtier,
        },
        "axioms_detected": {
            "tier1_standard_triad": tier1_unique,
            "tier2_extra_accepted": tier2_unique,
            "tier3_custom_axioms": custom_axioms,
            "tier3_unsound_markers": unsound_markers,
            "print_axioms_claims_empty": print_axioms_claims_empty,
            "total_global_axioms": global_axiom_count,
        },
        "premise_smuggling_audit": {
            "smuggling_score": smuggling_score,
            "vacuity_score": vacuity_score,
            "zero_axiom_mirage_detected": zero_axiom_mirage,
            "vacuous_antecedent_detected": bool(len(all_contradictions) > 0),
            "premise_to_global_axiom_ratio": premise_to_global_ratio,
            "structure_prop_postulate_count": struct_prop_total,
            "uninstantiated_structure_postulate_count": uninstantiated_struct_props,
            "variable_postulate_count": var_prop_total,
            "theorem_hypothesis_count": thm_hyp_total,
            "structures": structures,
            "variable_postulates": variable_postulates,
            "vacuity_contradictions": all_contradictions,
        },
        "eliminable_classicality_audit": {
            "classical_tactics_count": len(classical_tactics_found),
            "eliminable_count": len(eliminable_classical),
            "all_classical_tactics": classical_tactics_found,
            "eliminable_tactics": eliminable_classical,
        },
        "declarations": declarations,
    })


# ===========================================================================
# MODE 2: `constructive_witness_extract_and_check`
# ===========================================================================
# Propositional Formula AST (frozen dataclasses -> hashable & immutable)
@dataclass(frozen=True)
class FAtom:
    name: str


@dataclass(frozen=True)
class FBot:
    pass


@dataclass(frozen=True)
class FTop:
    pass


@dataclass(frozen=True)
class FAnd:
    left: Formula
    right: Formula


@dataclass(frozen=True)
class FOr:
    left: Formula
    right: Formula


@dataclass(frozen=True)
class FImp:
    left: Formula
    right: Formula


Formula = FAtom | FBot | FTop | FAnd | FOr | FImp
BOT = FBot()
TOP = FTop()


def _f_neg(phi: Formula) -> FImp:
    return FImp(phi, BOT)


def _formula_str(phi: Formula, prec: int = 0) -> str:
    if isinstance(phi, FAtom):
        return phi.name
    if isinstance(phi, FBot):
        return "False"
    if isinstance(phi, FTop):
        return "True"
    if isinstance(phi, FImp):
        if isinstance(phi.right, FBot):
            inner = _formula_str(phi.left, 4)
            return f"~{inner}"
        s = f"{_formula_str(phi.left, 2)} -> {_formula_str(phi.right, 1)}"
        return f"({s})" if prec > 1 else s
    if isinstance(phi, FOr):
        s = f"{_formula_str(phi.left, 2)} | {_formula_str(phi.right, 2)}"
        return f"({s})" if prec > 2 else s
    if isinstance(phi, FAnd):
        s = f"{_formula_str(phi.left, 3)} & {_formula_str(phi.right, 3)}"
        return f"({s})" if prec > 3 else s
    raise ValueError(f"Unknown formula node: {phi!r}")


def _formula_atoms(phi: Formula) -> list[str]:
    found: set[str] = set()
    stack: list[Formula] = [phi]
    while stack:
        cur = stack.pop()
        if isinstance(cur, FAtom):
            found.add(cur.name)
        elif isinstance(cur, (FAnd, FOr, FImp)):
            stack.append(cur.left)
            stack.append(cur.right)
    return sorted(found)


def _tokenize_prop(src: str) -> list[tuple[str, str]]:
    if len(src) > MAX_FORMULA_LEN:
        raise ValueError(f"Formula length exceeds maximum ({MAX_FORMULA_LEN})")
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if src.startswith(("<->", "<=>"), i):
            tokens.append(("IFF", "<->"))
            i += 3
        elif ch == "↔":
            tokens.append(("IFF", "<->"))
            i += 1
        elif src.startswith(("->", "=>"), i):
            tokens.append(("IMP", "->"))
            i += 2
        elif ch == "→":
            tokens.append(("IMP", "->"))
            i += 1
        elif src.startswith(("/\\", "&&"), i):
            tokens.append(("AND", "&"))
            i += 2
        elif ch in ("&", "∧"):
            tokens.append(("AND", "&"))
            i += 1
        elif src.startswith(("\\/", "||"), i):
            tokens.append(("OR", "|"))
            i += 2
        elif ch in ("|", "∨"):
            tokens.append(("OR", "|"))
            i += 1
        elif ch in ("~", "!", "¬"):
            tokens.append(("NOT", "~"))
            i += 1
        elif ch == "(":
            tokens.append(("LP", "("))
            i += 1
        elif ch == ")":
            tokens.append(("RP", ")"))
            i += 1
        elif ch == "⊥":
            tokens.append(("BOT", "False"))
            i += 1
        elif ch == "⊤":
            tokens.append(("TOP", "True"))
            i += 1
        elif ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word in ("False", "Bot", "bot", "FALSE"):
                tokens.append(("BOT", "False"))
            elif word in ("True", "Top", "top", "TRUE"):
                tokens.append(("TOP", "True"))
            elif word.lower() == "not":
                tokens.append(("NOT", "~"))
            elif word.lower() == "and":
                tokens.append(("AND", "&"))
            elif word.lower() == "or":
                tokens.append(("OR", "|"))
            else:
                tokens.append(("ATOM", word))
            i = j
        else:
            raise ValueError(f"Unexpected character {ch!r} in propositional formula at pos {i}")
    return tokens


class _PropParser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, kind: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of propositional formula")
        if kind is not None and tok[0] != kind:
            raise ValueError(f"Expected {kind}, got {tok[0]} ({tok[1]!r})")
        self.pos += 1
        return tok

    def parse(self) -> Formula:
        if not self.tokens:
            raise ValueError("Empty propositional formula")
        res = self._parse_iff()
        if self.pos != len(self.tokens):
            raise ValueError(f"Unexpected trailing token {self.tokens[self.pos][1]!r}")
        return res

    def _parse_iff(self) -> Formula:
        left = self._parse_imp()
        while self._peek() and self._peek()[0] == "IFF":  # type: ignore[index]
            self._consume("IFF")
            right = self._parse_imp()
            left = FAnd(FImp(left, right), FImp(right, left))
        return left

    def _parse_imp(self) -> Formula:
        self.depth += 1
        if self.depth > MAX_PROOF_DEPTH:
            raise ValueError("Propositional formula nesting depth exceeded")
        try:
            left = self._parse_or()
            if self._peek() and self._peek()[0] == "IMP":  # type: ignore[index]
                self._consume("IMP")
                right = self._parse_imp()
                return FImp(left, right)
            return left
        finally:
            self.depth -= 1

    def _parse_or(self) -> Formula:
        left = self._parse_and()
        while self._peek() and self._peek()[0] == "OR":  # type: ignore[index]
            self._consume("OR")
            right = self._parse_and()
            left = FOr(left, right)
        return left

    def _parse_and(self) -> Formula:
        left = self._parse_unary()
        while self._peek() and self._peek()[0] == "AND":  # type: ignore[index]
            self._consume("AND")
            right = self._parse_unary()
            left = FAnd(left, right)
        return left

    def _parse_unary(self) -> Formula:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of formula while parsing term")
        if tok[0] == "NOT":
            self._consume("NOT")
            return _f_neg(self._parse_unary())
        if tok[0] == "LP":
            self._consume("LP")
            self.depth += 1
            if self.depth > MAX_PROOF_DEPTH:
                raise ValueError("Parenthesis nesting depth exceeded")
            try:
                inner = self._parse_iff()
                self._consume("RP")
                return inner
            finally:
                self.depth -= 1
        if tok[0] == "BOT":
            self._consume("BOT")
            return BOT
        if tok[0] == "TOP":
            self._consume("TOP")
            return TOP
        if tok[0] == "ATOM":
            return FAtom(self._consume("ATOM")[1])
        raise ValueError(f"Unexpected token {tok[1]!r} in formula")


def parse_prop_formula(text: str) -> Formula:
    s = _as_str(text, "formula", max_len=MAX_FORMULA_LEN)
    phi = _PropParser(_tokenize_prop(s)).parse()
    atoms = _formula_atoms(phi)
    if len(atoms) > MAX_FORMULA_ATOMS:
        raise ValueError(f"Formula has {len(atoms)} distinct atoms, exceeding cap {MAX_FORMULA_ATOMS}")
    return phi


# Classical truth-table evaluator (exact, <= 2^8 = 256 rows)
def _eval_classical(phi: Formula, env: Mapping[str, bool]) -> bool:
    if isinstance(phi, FAtom):
        return bool(env[phi.name])
    if isinstance(phi, FBot):
        return False
    if isinstance(phi, FTop):
        return True
    if isinstance(phi, FAnd):
        return _eval_classical(phi.left, env) and _eval_classical(phi.right, env)
    if isinstance(phi, FOr):
        return _eval_classical(phi.left, env) or _eval_classical(phi.right, env)
    if isinstance(phi, FImp):
        return (not _eval_classical(phi.left, env)) or _eval_classical(phi.right, env)
    raise ValueError(f"Unknown formula: {phi!r}")


def _check_classical_tautology(phi: Formula) -> tuple[bool, dict[str, bool] | None]:
    atoms = _formula_atoms(phi)
    n = len(atoms)
    for mask in range(1 << n):
        env = {atoms[i]: bool((mask >> i) & 1) for i in range(n)}
        if not _eval_classical(phi, env):
            return False, env
    return True, None


# ---------------------------------------------------------------------------
# BHK / Curry-Howard Lambda Calculus Terms, Capture-Avoiding Beta-Normalizer
# & Concrete Executable Witness Evaluator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TVar:
    name: str


@dataclass(frozen=True)
class TUnit:
    pass


@dataclass(frozen=True)
class TLam:
    var: str
    body: Term


@dataclass(frozen=True)
class TApp:
    fn: Term
    arg: Term


@dataclass(frozen=True)
class TPair:
    left: Term
    right: Term


@dataclass(frozen=True)
class TFst:
    pair: Term


@dataclass(frozen=True)
class TSnd:
    pair: Term


@dataclass(frozen=True)
class TInl:
    val: Term


@dataclass(frozen=True)
class TInr:
    val: Term


@dataclass(frozen=True)
class TCase:
    disj: Term
    lvar: str
    lbody: Term
    rvar: str
    rbody: Term


@dataclass(frozen=True)
class TAbsurd:
    bot: Term


@dataclass(frozen=True)
class TClassicalOracle:
    kind: str
    args: tuple[Term, ...]


Term = TVar | TUnit | TLam | TApp | TPair | TFst | TSnd | TInl | TInr | TCase | TAbsurd | TClassicalOracle


def _term_str(t: Term) -> str:
    if isinstance(t, TVar):
        return t.name
    if isinstance(t, TUnit):
        return "()"
    if isinstance(t, TLam):
        return f"(fun {t.var} => {_term_str(t.body)})"
    if isinstance(t, TApp):
        return f"({_term_str(t.fn)} {_term_str(t.arg)})"
    if isinstance(t, TPair):
        return f"<{_term_str(t.left)}, {_term_str(t.right)}>"
    if isinstance(t, TFst):
        return f"fst({_term_str(t.pair)})"
    if isinstance(t, TSnd):
        return f"snd({_term_str(t.pair)})"
    if isinstance(t, TInl):
        return f"inl({_term_str(t.val)})"
    if isinstance(t, TInr):
        return f"inr({_term_str(t.val)})"
    if isinstance(t, TCase):
        return f"case({_term_str(t.disj)}, {t.lvar} => {_term_str(t.lbody)}, {t.rvar} => {_term_str(t.rbody)})"
    if isinstance(t, TAbsurd):
        return f"absurd({_term_str(t.bot)})"
    if isinstance(t, TClassicalOracle):
        inner = ", ".join(_term_str(a) for a in t.args)
        return f"CLASSICAL_{t.kind}({inner})"
    raise ValueError(f"Unknown term: {t!r}")


def _free_vars(t: Term) -> set[str]:
    if isinstance(t, TVar):
        return {t.name}
    if isinstance(t, TUnit):
        return set()
    if isinstance(t, TLam):
        return _free_vars(t.body) - {t.var}
    if isinstance(t, TApp):
        return _free_vars(t.fn) | _free_vars(t.arg)
    if isinstance(t, TPair):
        return _free_vars(t.left) | _free_vars(t.right)
    if isinstance(t, (TFst, TSnd)):
        return _free_vars(t.pair)
    if isinstance(t, (TInl, TInr)):
        return _free_vars(t.val)
    if isinstance(t, TCase):
        return _free_vars(t.disj) | (_free_vars(t.lbody) - {t.lvar}) | (_free_vars(t.rbody) - {t.rvar})
    if isinstance(t, TAbsurd):
        return _free_vars(t.bot)
    if isinstance(t, TClassicalOracle):
        out: set[str] = set()
        for a in t.args:
            out |= _free_vars(a)
        return out
    return set()


def _fresh_var(base: str, avoid: set[str]) -> str:
    stem = re.sub(r"_\d+$", "", base) or "v"
    if stem not in avoid:
        return stem
    k = 1
    while f"{stem}_{k}" in avoid:
        k += 1
    return f"{stem}_{k}"


def _subst(t: Term, var: str, repl: Term) -> Term:
    if isinstance(t, TVar):
        return repl if t.name == var else t
    if isinstance(t, TUnit):
        return t
    if isinstance(t, TLam):
        if t.var == var:
            return t
        if t.var in _free_vars(repl):
            avoid = _free_vars(t.body) | _free_vars(repl) | {var}
            nv = _fresh_var(t.var, avoid)
            new_body = _subst(t.body, t.var, TVar(nv))
            return TLam(nv, _subst(new_body, var, repl))
        return TLam(t.var, _subst(t.body, var, repl))
    if isinstance(t, TApp):
        return TApp(_subst(t.fn, var, repl), _subst(t.arg, var, repl))
    if isinstance(t, TPair):
        return TPair(_subst(t.left, var, repl), _subst(t.right, var, repl))
    if isinstance(t, TFst):
        return TFst(_subst(t.pair, var, repl))
    if isinstance(t, TSnd):
        return TSnd(_subst(t.pair, var, repl))
    if isinstance(t, TInl):
        return TInl(_subst(t.val, var, repl))
    if isinstance(t, TInr):
        return TInr(_subst(t.val, var, repl))
    if isinstance(t, TCase):
        nd = _subst(t.disj, var, repl)
        rv_fv = _free_vars(repl)
        if t.lvar == var:
            lv, lb = t.lvar, t.lbody
        elif t.lvar in rv_fv:
            lv = _fresh_var(t.lvar, _free_vars(t.lbody) | rv_fv | {var})
            lb = _subst(_subst(t.lbody, t.lvar, TVar(lv)), var, repl)
        else:
            lv, lb = t.lvar, _subst(t.lbody, var, repl)
        if t.rvar == var:
            rv, rb = t.rvar, t.rbody
        elif t.rvar in rv_fv:
            rv = _fresh_var(t.rvar, _free_vars(t.rbody) | rv_fv | {var})
            rb = _subst(_subst(t.rbody, t.rvar, TVar(rv)), var, repl)
        else:
            rv, rb = t.rvar, _subst(t.rbody, var, repl)
        return TCase(nd, lv, lb, rv, rb)
    if isinstance(t, TAbsurd):
        return TAbsurd(_subst(t.bot, var, repl))
    if isinstance(t, TClassicalOracle):
        return TClassicalOracle(t.kind, tuple(_subst(a, var, repl) for a in t.args))
    return t


def _beta_step(t: Term) -> tuple[Term, bool]:
    if isinstance(t, TApp):
        if isinstance(t.fn, TLam):
            return _subst(t.fn.body, t.fn.var, t.arg), True
        nf, ch = _beta_step(t.fn)
        if ch:
            return TApp(nf, t.arg), True
        na, ch2 = _beta_step(t.arg)
        if ch2:
            return TApp(t.fn, na), True
        return t, False
    if isinstance(t, TFst):
        if isinstance(t.pair, TPair):
            return t.pair.left, True
        np, ch = _beta_step(t.pair)
        return (TFst(np), True) if ch else (t, False)
    if isinstance(t, TSnd):
        if isinstance(t.pair, TPair):
            return t.pair.right, True
        np, ch = _beta_step(t.pair)
        return (TSnd(np), True) if ch else (t, False)
    if isinstance(t, TCase):
        if isinstance(t.disj, TInl):
            return _subst(t.lbody, t.lvar, t.disj.val), True
        if isinstance(t.disj, TInr):
            return _subst(t.rbody, t.rvar, t.disj.val), True
        nd, ch = _beta_step(t.disj)
        if ch:
            return TCase(nd, t.lvar, t.lbody, t.rvar, t.rbody), True
        nl, ch2 = _beta_step(t.lbody)
        if ch2:
            return TCase(t.disj, t.lvar, nl, t.rvar, t.rbody), True
        nr, ch3 = _beta_step(t.rbody)
        if ch3:
            return TCase(t.disj, t.lvar, t.lbody, t.rvar, nr), True
        return t, False
    if isinstance(t, TLam):
        nb, ch = _beta_step(t.body)
        return (TLam(t.var, nb), True) if ch else (t, False)
    if isinstance(t, TPair):
        nl, ch = _beta_step(t.left)
        if ch:
            return TPair(nl, t.right), True
        nr, ch2 = _beta_step(t.right)
        return (TPair(t.left, nr), True) if ch2 else (t, False)
    if isinstance(t, TInl):
        nv, ch = _beta_step(t.val)
        return (TInl(nv), True) if ch else (t, False)
    if isinstance(t, TInr):
        nv, ch = _beta_step(t.val)
        return (TInr(nv), True) if ch else (t, False)
    if isinstance(t, TAbsurd):
        nb, ch = _beta_step(t.bot)
        return (TAbsurd(nb), True) if ch else (t, False)
    return t, False


def _normalize_term(t: Term, max_steps: int = MAX_BETA_STEPS) -> tuple[Term, int, bool]:
    cur = t
    for step in range(max_steps):
        nxt, changed = _beta_step(cur)
        if not changed:
            return cur, step, True
        cur = nxt
    return cur, max_steps, False


def _json_to_witness_term(obj: Any) -> Term:
    """Convert declarative JSON witness values into BHK Term values for execution testing."""
    if isinstance(obj, str):
        return TVar(obj)
    if isinstance(obj, dict):
        if "pair" in obj and isinstance(obj["pair"], list) and len(obj["pair"]) == 2:
            return TPair(_json_to_witness_term(obj["pair"][0]), _json_to_witness_term(obj["pair"][1]))
        if "inl" in obj:
            return TInl(_json_to_witness_term(obj["inl"]))
        if "inr" in obj:
            return TInr(_json_to_witness_term(obj["inr"]))
        if "unit" in obj:
            return TUnit()
    raise ValueError(f"Unsupported witness input encoding: {obj!r}")


# ---------------------------------------------------------------------------
# Strict Natural-Deduction Proof-Tree Verifier (ML / IL / CL)
# ---------------------------------------------------------------------------
def _verify_nd_proof(
    node: Mapping[str, Any],
    ctx: dict[str, Formula],
    logic: str,
    goal_hint: Formula | None = None,
    _state: dict[str, Any] | None = None,
    _depth: int = 0,
) -> tuple[Formula, Term]:
    if _state is None:
        _state = {"nodes": 0, "ex_falso_steps": 0, "classical_steps": []}
    if _depth > MAX_PROOF_DEPTH:
        raise ValueError(f"Proof tree depth exceeds cap ({MAX_PROOF_DEPTH})")
    _state["nodes"] += 1
    if _state["nodes"] > MAX_PROOF_NODES:
        raise ValueError(f"Proof tree node count exceeds cap ({MAX_PROOF_NODES})")
    if not isinstance(node, Mapping):
        raise ValueError("Proof tree node must be a dict")

    rule = str(node.get("rule", "")).strip().lower()
    if not rule:
        raise ValueError("Proof tree node missing required 'rule'")

    if rule == "var":
        vname = _as_str(node.get("name", ""), "var.name", max_len=64)
        if vname not in ctx:
            raise ValueError(f"Unbound hypothesis variable '{vname}' in proof context")
        return ctx[vname], TVar(vname)

    if rule == "top_intro":
        return TOP, TUnit()

    if rule in ("imp_intro", "neg_intro"):
        vname = _as_str(node.get("var", ""), f"{rule}.var", max_len=64)
        if "arg_type" in node and node["arg_type"] is not None:
            arg_ty = parse_prop_formula(node["arg_type"])
        elif isinstance(goal_hint, FImp):
            arg_ty = goal_hint.left
        else:
            raise ValueError(f"'{rule}' requires 'arg_type' when goal is not an implication")
        body_hint = goal_hint.right if isinstance(goal_hint, FImp) else (BOT if rule == "neg_intro" else None)
        new_ctx = dict(ctx)
        new_ctx[vname] = arg_ty
        ret_ty, body_term = _verify_nd_proof(node["body"], new_ctx, logic, body_hint, _state, _depth + 1)
        if rule == "neg_intro" and ret_ty != BOT:
            raise ValueError(f"'neg_intro' body must prove False, got {_formula_str(ret_ty)}")
        return FImp(arg_ty, ret_ty), TLam(vname, body_term)

    if rule in ("imp_elim", "neg_elim"):
        fn_key = "fn" if "fn" in node else "neg"
        fn_ty, fn_term = _verify_nd_proof(node[fn_key], ctx, logic, None, _state, _depth + 1)
        if not isinstance(fn_ty, FImp):
            raise ValueError(f"'{rule}' expects implication/negation, got {_formula_str(fn_ty)}")
        arg_ty, arg_term = _verify_nd_proof(node["arg"], ctx, logic, fn_ty.left, _state, _depth + 1)
        if arg_ty != fn_ty.left:
            raise ValueError(
                f"'{rule}' argument type mismatch: expected {_formula_str(fn_ty.left)}, got {_formula_str(arg_ty)}"
            )
        if rule == "neg_elim" and fn_ty.right != BOT:
            raise ValueError(f"'neg_elim' expects negation (~A), got {_formula_str(fn_ty)}")
        return fn_ty.right, TApp(fn_term, arg_term)

    if rule == "and_intro":
        lh = goal_hint.left if isinstance(goal_hint, FAnd) else None
        rh = goal_hint.right if isinstance(goal_hint, FAnd) else None
        lt, lterm = _verify_nd_proof(node["left"], ctx, logic, lh, _state, _depth + 1)
        rt, rterm = _verify_nd_proof(node["right"], ctx, logic, rh, _state, _depth + 1)
        return FAnd(lt, rt), TPair(lterm, rterm)

    if rule in ("and_elim_l", "and_elim_r"):
        pt, pterm = _verify_nd_proof(node["pair"], ctx, logic, None, _state, _depth + 1)
        if not isinstance(pt, FAnd):
            raise ValueError(f"'{rule}' expects conjunction, got {_formula_str(pt)}")
        return (pt.left, TFst(pterm)) if rule == "and_elim_l" else (pt.right, TSnd(pterm))

    if rule == "or_intro_l":
        lh = goal_hint.left if isinstance(goal_hint, FOr) else None
        lt, lterm = _verify_nd_proof(node["value"], ctx, logic, lh, _state, _depth + 1)
        if "right_type" in node and node["right_type"] is not None:
            rt = parse_prop_formula(node["right_type"])
        elif isinstance(goal_hint, FOr):
            rt = goal_hint.right
        else:
            raise ValueError("'or_intro_l' requires 'right_type'")
        return FOr(lt, rt), TInl(lterm)

    if rule == "or_intro_r":
        rh = goal_hint.right if isinstance(goal_hint, FOr) else None
        rt, rterm = _verify_nd_proof(node["value"], ctx, logic, rh, _state, _depth + 1)
        if "left_type" in node and node["left_type"] is not None:
            lt = parse_prop_formula(node["left_type"])
        elif isinstance(goal_hint, FOr):
            lt = goal_hint.left
        else:
            raise ValueError("'or_intro_r' requires 'left_type'")
        return FOr(lt, rt), TInr(rterm)

    if rule == "or_elim":
        dt, dterm = _verify_nd_proof(node["disj"], ctx, logic, None, _state, _depth + 1)
        if not isinstance(dt, FOr):
            raise ValueError(f"'or_elim' expects disjunction, got {_formula_str(dt)}")
        lv = _as_str(node.get("left_var", "l"), "or_elim.left_var", max_len=64)
        rv = _as_str(node.get("right_var", "r"), "or_elim.right_var", max_len=64)
        lctx = dict(ctx)
        lctx[lv] = dt.left
        rctx = dict(ctx)
        rctx[rv] = dt.right
        lt, lterm = _verify_nd_proof(node["left_body"], lctx, logic, goal_hint, _state, _depth + 1)
        rt, rterm = _verify_nd_proof(node["right_body"], rctx, logic, lt, _state, _depth + 1)
        if lt != rt:
            raise ValueError(f"'or_elim' branch mismatch: left={_formula_str(lt)}, right={_formula_str(rt)}")
        return lt, TCase(dterm, lv, lterm, rv, rterm)

    if rule == "ex_falso":
        if logic == "ML":
            raise ValueError("Rule 'ex_falso' (Ex Falso Quodlibet) is FORBIDDEN in Minimal Logic (ML)")
        _state["ex_falso_steps"] += 1
        bt, bterm = _verify_nd_proof(node["bot"], ctx, logic, BOT, _state, _depth + 1)
        if bt != BOT:
            raise ValueError(f"'ex_falso' requires proof of False, got {_formula_str(bt)}")
        if "target" in node and node["target"] is not None:
            tgt = parse_prop_formula(node["target"])
        elif goal_hint is not None:
            tgt = goal_hint
        else:
            raise ValueError("'ex_falso' requires 'target' formula")
        return tgt, TAbsurd(bterm)

    if rule == "dne":
        if logic in ("ML", "IL"):
            raise ValueError(f"Classical rule 'dne' (Double Negation Elimination) is FORBIDDEN in {logic}")
        _state["classical_steps"].append({"rule": "dne", "node_index": _state["nodes"]})
        pt, pterm = _verify_nd_proof(node["proof"], ctx, logic, None, _state, _depth + 1)
        if not (isinstance(pt, FImp) and pt.right == BOT and isinstance(pt.left, FImp) and pt.left.right == BOT):
            raise ValueError(f"'dne' expects ~~A, got {_formula_str(pt)}")
        return pt.left.left, TClassicalOracle("DNE", (pterm,))

    if rule == "lem":
        if logic in ("ML", "IL"):
            raise ValueError(f"Classical rule 'lem' (Law of Excluded Middle) is FORBIDDEN in {logic}")
        _state["classical_steps"].append({"rule": "lem", "node_index": _state["nodes"]})
        a = parse_prop_formula(node["formula"])
        return FOr(a, _f_neg(a)), TClassicalOracle("LEM", ())

    if rule == "peirce":
        if logic in ("ML", "IL"):
            raise ValueError(f"Classical rule 'peirce' (Peirce's Law) is FORBIDDEN in {logic}")
        _state["classical_steps"].append({"rule": "peirce", "node_index": _state["nodes"]})
        a = parse_prop_formula(node["formula_a"])
        b = parse_prop_formula(node["formula_b"])
        return FImp(FImp(FImp(a, b), a), a), TClassicalOracle("PEIRCE", ())

    raise ValueError(f"Unknown natural-deduction rule: {rule!r}")


# ---------------------------------------------------------------------------
# Terminating Contraction-Free Intuitionistic / Minimal Prover (Dyckhoff G4ip / LJT)
# Synthesizes a genuine ND proof tree verified by `_verify_nd_proof`!
# ---------------------------------------------------------------------------
def _ljt_prove(goal: Formula, *, allow_ex_falso: bool) -> dict[str, Any] | None:
    """Terminating Dyckhoff G4ip (LJT) decision procedure synthesizing an ND proof tree."""
    counter = [0]
    steps = [0]

    def fresh(prefix: str = "h") -> str:
        counter[0] += 1
        return f"{prefix}{counter[0]}"

    def search(ctx: tuple[tuple[str, Formula], ...], tgt: Formula) -> dict[str, Any] | None:
        steps[0] += 1
        if steps[0] > MAX_LJT_STEPS:
            return None

        # 0. Direct match (Axiom) or TopR
        if tgt == TOP:
            return {"rule": "top_intro"}
        for vn, vf in ctx:
            if vf == tgt:
                return {"rule": "var", "name": vn}
        if allow_ex_falso:
            for vn, vf in ctx:
                if vf == BOT:
                    return {"rule": "ex_falso", "bot": {"rule": "var", "name": vn}, "target": _formula_str(tgt)}

        # 1. Invertible Right rules: AndR, ImpR
        if isinstance(tgt, FAnd):
            p1 = search(ctx, tgt.left)
            if p1 is None:
                return None
            p2 = search(ctx, tgt.right)
            if p2 is None:
                return None
            return {"rule": "and_intro", "left": p1, "right": p2}

        if isinstance(tgt, FImp):
            v = fresh("x")
            body = search(ctx + ((v, tgt.left),), tgt.right)
            if body is None:
                return None
            return {"rule": "imp_intro", "var": v, "arg_type": _formula_str(tgt.left), "body": body}

        # 2. Invertible Left rules: TopL, AndL, OrL, and Dyckhoff Imp-Left reductions
        for i, (vn, vf) in enumerate(ctx):
            rest = ctx[:i] + ctx[i + 1 :]
            if vf == TOP:
                return search(rest, tgt)
            if isinstance(vf, FAnd):
                vl, vr = fresh("l"), fresh("r")
                sub = search(rest + ((vl, vf.left), (vr, vf.right)), tgt)
                if sub is None:
                    return None
                return _nd_subst(
                    _nd_subst(sub, vl, {"rule": "and_elim_l", "pair": {"rule": "var", "name": vn}}),
                    vr,
                    {"rule": "and_elim_r", "pair": {"rule": "var", "name": vn}},
                )
            if isinstance(vf, FOr):
                vl, vr = fresh("cl"), fresh("cr")
                pl = search(rest + ((vl, vf.left),), tgt)
                if pl is None:
                    return None
                pr = search(rest + ((vr, vf.right),), tgt)
                if pr is None:
                    return None
                return {
                    "rule": "or_elim",
                    "disj": {"rule": "var", "name": vn},
                    "left_var": vl,
                    "left_body": pl,
                    "right_var": vr,
                    "right_body": pr,
                }
            if isinstance(vf, FImp):
                ant, cons = vf.left, vf.right
                # (Top -> B) => B
                if ant == TOP:
                    vb = fresh("b")
                    sub = search(rest + ((vb, cons),), tgt)
                    if sub is None:
                        return None
                    return _nd_subst(sub, vb, {"rule": "imp_elim", "fn": {"rule": "var", "name": vn}, "arg": {"rule": "top_intro"}})
                # (Bot -> B): useless in IL (if ex_falso allowed, vacuous); keep in ML only if Bot derivable
                if ant == BOT and allow_ex_falso:
                    return search(rest, tgt)
                # ((C & D) -> B) => (C -> (D -> B))
                if isinstance(ant, FAnd):
                    vc_db = fresh("cur")
                    curried = FImp(ant.left, FImp(ant.right, cons))
                    sub = search(rest + ((vc_db, curried),), tgt)
                    if sub is None:
                        return None
                    x1, x2 = fresh("a"), fresh("b")
                    curry_term = {
                        "rule": "imp_intro",
                        "var": x1,
                        "arg_type": _formula_str(ant.left),
                        "body": {
                            "rule": "imp_intro",
                            "var": x2,
                            "arg_type": _formula_str(ant.right),
                            "body": {
                                "rule": "imp_elim",
                                "fn": {"rule": "var", "name": vn},
                                "arg": {"rule": "and_intro", "left": {"rule": "var", "name": x1}, "right": {"rule": "var", "name": x2}},
                            },
                        },
                    }
                    return _nd_subst(sub, vc_db, curry_term)
                # ((C | D) -> B) => (C -> B), (D -> B)
                if isinstance(ant, FOr):
                    v1, v2 = fresh("ol"), fresh("or")
                    sub = search(rest + ((v1, FImp(ant.left, cons)), (v2, FImp(ant.right, cons))), tgt)
                    if sub is None:
                        return None
                    x1, x2 = fresh("a"), fresh("b")
                    t1 = {
                        "rule": "imp_intro",
                        "var": x1,
                        "arg_type": _formula_str(ant.left),
                        "body": {
                            "rule": "imp_elim",
                            "fn": {"rule": "var", "name": vn},
                            "arg": {"rule": "or_intro_l", "value": {"rule": "var", "name": x1}, "right_type": _formula_str(ant.right)},
                        },
                    }
                    t2 = {
                        "rule": "imp_intro",
                        "var": x2,
                        "arg_type": _formula_str(ant.right),
                        "body": {
                            "rule": "imp_elim",
                            "fn": {"rule": "var", "name": vn},
                            "arg": {"rule": "or_intro_r", "value": {"rule": "var", "name": x2}, "left_type": _formula_str(ant.left)},
                        },
                    }
                    return _nd_subst(_nd_subst(sub, v1, t1), v2, t2)

        # 3. Modus ponens on atomic/Bot antecedent in context (p, p -> B => B)
        atom_vars = {vf: vn for vn, vf in ctx if isinstance(vf, (FAtom, FBot))}
        for i, (vn, vf) in enumerate(ctx):
            if isinstance(vf, FImp) and isinstance(vf.left, (FAtom, FBot)) and vf.left in atom_vars:
                rest = ctx[:i] + ctx[i + 1 :]
                vb = fresh("mp")
                sub = search(rest + ((vb, vf.right),), tgt)
                if sub is not None:
                    return _nd_subst(
                        sub,
                        vb,
                        {"rule": "imp_elim", "fn": {"rule": "var", "name": vn}, "arg": {"rule": "var", "name": atom_vars[vf.left]}},
                    )
                return None

        # 4. Non-invertible choices: OrR1, OrR2, and Dyckhoff Imp-Imp-Left ((C -> D) -> B)
        if isinstance(tgt, FOr):
            pl = search(ctx, tgt.left)
            if pl is not None:
                return {"rule": "or_intro_l", "value": pl, "right_type": _formula_str(tgt.right)}
            pr = search(ctx, tgt.right)
            if pr is not None:
                return {"rule": "or_intro_r", "value": pr, "left_type": _formula_str(tgt.left)}

        # Dyckhoff rule for ((C -> D) -> B) in context:
        # Premise 1: rest, (D -> B), C |- D   (yielding proof of C -> D using only vn!)
        # Premise 2: rest, B |- tgt
        for i, (vn, vf) in enumerate(ctx):
            if isinstance(vf, FImp) and isinstance(vf.left, FImp):
                c_form, d_form = vf.left.left, vf.left.right
                b_form = vf.right
                rest = ctx[:i] + ctx[i + 1 :]
                v_db = fresh("db")
                v_c = fresh("c")
                p_d = search(rest + ((v_db, FImp(d_form, b_form)), (v_c, c_form)), d_form)
                if p_d is None:
                    continue
                v_b = fresh("res")
                p_tgt = search(rest + ((v_b, b_form),), tgt)
                if p_tgt is None:
                    continue
                # Construct actual ND term for v_db : D -> B from vn : (C -> D) -> B:
                #   fun d:D => vn (fun _:C => d)
                vd_arg = fresh("d")
                vc_ign = fresh("u")
                db_impl = {
                    "rule": "imp_intro",
                    "var": vd_arg,
                    "arg_type": _formula_str(d_form),
                    "body": {
                        "rule": "imp_elim",
                        "fn": {"rule": "var", "name": vn},
                        "arg": {
                            "rule": "imp_intro",
                            "var": vc_ign,
                            "arg_type": _formula_str(c_form),
                            "body": {"rule": "var", "name": vd_arg},
                        },
                    },
                }
                p_d_clean = _nd_subst(p_d, v_db, db_impl)
                c_to_d_proof = {
                    "rule": "imp_intro",
                    "var": v_c,
                    "arg_type": _formula_str(c_form),
                    "body": p_d_clean,
                }
                b_proof = {"rule": "imp_elim", "fn": {"rule": "var", "name": vn}, "arg": c_to_d_proof}
                return _nd_subst(p_tgt, v_b, b_proof)

        return None

    return search((), goal)


def _nd_subst(tree: dict[str, Any], var_name: str, repl: dict[str, Any]) -> dict[str, Any]:
    """Substitute a free hypothesis variable in an ND proof tree dictionary."""
    rule = tree.get("rule")
    if rule == "var":
        return copy.deepcopy(repl) if tree.get("name") == var_name else tree
    out = dict(tree)
    if rule in ("imp_intro", "neg_intro"):
        if tree.get("var") != var_name:
            out["body"] = _nd_subst(tree["body"], var_name, repl)
    elif rule in ("imp_elim", "neg_elim"):
        fk = "fn" if "fn" in tree else "neg"
        out[fk] = _nd_subst(tree[fk], var_name, repl)
        out["arg"] = _nd_subst(tree["arg"], var_name, repl)
    elif rule == "and_intro":
        out["left"] = _nd_subst(tree["left"], var_name, repl)
        out["right"] = _nd_subst(tree["right"], var_name, repl)
    elif rule in ("and_elim_l", "and_elim_r"):
        out["pair"] = _nd_subst(tree["pair"], var_name, repl)
    elif rule in ("or_intro_l", "or_intro_r"):
        out["value"] = _nd_subst(tree["value"], var_name, repl)
    elif rule == "or_elim":
        out["disj"] = _nd_subst(tree["disj"], var_name, repl)
        if tree.get("left_var") != var_name:
            out["left_body"] = _nd_subst(tree["left_body"], var_name, repl)
        if tree.get("right_var") != var_name:
            out["right_body"] = _nd_subst(tree["right_body"], var_name, repl)
    elif rule == "ex_falso":
        out["bot"] = _nd_subst(tree["bot"], var_name, repl)
    return out


# Godel-Gentzen Negative Translation
def _godel_gentzen_translate(phi: Formula) -> Formula:
    if isinstance(phi, FAtom):
        return _f_neg(_f_neg(phi))
    if isinstance(phi, (FBot, FTop)):
        return phi
    if isinstance(phi, FAnd):
        return FAnd(_godel_gentzen_translate(phi.left), _godel_gentzen_translate(phi.right))
    if isinstance(phi, FImp):
        return FImp(_godel_gentzen_translate(phi.left), _godel_gentzen_translate(phi.right))
    if isinstance(phi, FOr):
        return _f_neg(FAnd(_f_neg(_godel_gentzen_translate(phi.left)), _f_neg(_godel_gentzen_translate(phi.right))))
    raise ValueError(f"Unknown formula: {phi!r}")


# ---------------------------------------------------------------------------
# Finite Rooted-Poset Kripke Countermodel Searcher & Independent Certifier
# ---------------------------------------------------------------------------
def _canonical_rooted_posets(max_worlds: int) -> list[tuple[str, int, tuple[tuple[int, int], ...]]]:
    """Return canonical rooted posets (root=0) up to max_worlds (reflexive-transitive closures)."""
    raw: list[tuple[str, int, list[tuple[int, int]]]] = [
        ("singleton_1", 1, []),
        ("chain_2", 2, [(0, 1)]),
        ("chain_3", 3, [(0, 1), (1, 2)]),
        ("fork_3", 3, [(0, 1), (0, 2)]),
        ("chain_4", 4, [(0, 1), (1, 2), (2, 3)]),
        ("diamond_4", 4, [(0, 1), (0, 2), (1, 3), (2, 3)]),
        ("fork_4", 4, [(0, 1), (0, 2), (0, 3)]),
        ("y_tree_4", 4, [(0, 1), (1, 2), (1, 3)]),
        ("claw_4", 4, [(0, 1), (0, 2), (1, 3)]),
        ("fork_5", 5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
        ("diamond_top_5", 5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]),
        ("crown_root_5", 5, [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4)]),
    ]
    out: list[tuple[str, int, tuple[tuple[int, int], ...]]] = []
    for name, nw, covers in raw:
        if nw > max_worlds:
            continue
        reach = [[i == j for j in range(nw)] for i in range(nw)]
        for u, v in covers:
            reach[u][v] = True
        for k in range(nw):
            for i in range(nw):
                if reach[i][k]:
                    for j in range(nw):
                        if reach[k][j]:
                            reach[i][j] = True
        rel = tuple((i, j) for i in range(nw) for j in range(nw) if reach[i][j])
        out.append((name, nw, rel))
    return out


def _monotone_upsets(nw: int, rel: tuple[tuple[int, int], ...]) -> list[int]:
    """Enumerate all upward-closed subsets of worlds as bitmasks."""
    upper: list[int] = [0] * nw
    for u, v in rel:
        upper[u] |= 1 << v
    upsets: list[int] = []
    for mask in range(1 << nw):
        ok = True
        for w in range(nw):
            if (mask >> w) & 1:
                if (mask & upper[w]) != upper[w]:
                    ok = False
                    break
        if ok:
            upsets.append(mask)
    return upsets


def _kripke_forces(phi: Formula, w: int, upper_list: list[list[int]], val_masks: Mapping[str, int]) -> bool:
    if isinstance(phi, FAtom):
        return bool((val_masks[phi.name] >> w) & 1)
    if isinstance(phi, FBot):
        return False
    if isinstance(phi, FTop):
        return True
    if isinstance(phi, FAnd):
        return _kripke_forces(phi.left, w, upper_list, val_masks) and _kripke_forces(phi.right, w, upper_list, val_masks)
    if isinstance(phi, FOr):
        return _kripke_forces(phi.left, w, upper_list, val_masks) or _kripke_forces(phi.right, w, upper_list, val_masks)
    if isinstance(phi, FImp):
        for wp in upper_list[w]:
            if _kripke_forces(phi.left, wp, upper_list, val_masks) and not _kripke_forces(phi.right, wp, upper_list, val_masks):
                return False
        return True
    raise ValueError(f"Unknown formula: {phi!r}")


def _verify_kripke_countermodel_independent(
    phi: Formula,
    n_worlds: int,
    rel: tuple[tuple[int, int], ...],
    valuation: Mapping[int, list[str]],
) -> dict[str, Any]:
    """Zero-trust independent verifier checking poset axioms, monotonicity, and 0 ⊮ phi."""
    rel_set = set(rel)
    reflexive = all((w, w) in rel_set for w in range(n_worlds))
    antisymmetric = all(u == v for (u, v) in rel_set if (v, u) in rel_set)
    transitive = all(
        (u, z) in rel_set
        for (u, v) in rel_set
        for z in range(n_worlds)
        if (v, z) in rel_set
    )
    rooted_at_0 = all((0, w) in rel_set for w in range(n_worlds))
    monotone = all(
        set(valuation[u]).issubset(set(valuation[v]))
        for (u, v) in rel_set
    )
    upper_list = [[v for v in range(n_worlds) if (u, v) in rel_set] for u in range(n_worlds)]
    atoms = _formula_atoms(phi)
    val_masks = {
        a: sum((1 << w) for w in range(n_worlds) if a in valuation[w])
        for a in atoms
    }
    forces_at_root = _kripke_forces(phi, 0, upper_list, val_masks)
    forces_by_world = {f"w{w}": _kripke_forces(phi, w, upper_list, val_masks) for w in range(n_worlds)}
    certified = bool(reflexive and antisymmetric and transitive and rooted_at_0 and monotone and (not forces_at_root))
    return {
        "certified": certified,
        "poset_axioms": {
            "reflexive": reflexive,
            "antisymmetric": antisymmetric,
            "transitive": transitive,
            "rooted_at_w0": rooted_at_0,
        },
        "valuation_monotone": monotone,
        "forces_at_root_w0": forces_at_root,
        "forces_by_world": forces_by_world,
    }


def _find_kripke_countermodel(phi: Formula, max_worlds: int = 4) -> dict[str, Any]:
    atoms = _formula_atoms(phi)
    posets = _canonical_rooted_posets(max_worlds)
    frames_checked = 0
    valuations_checked = 0
    max_valuations = 25_000

    for frame_name, nw, rel in posets:
        frames_checked += 1
        upsets = _monotone_upsets(nw, rel)
        upper_list = [[v for (u, v) in rel if u == w] for w in range(nw)]

        # Iterate over cartesian product of upsets for each atom
        if not atoms:
            valuations_checked += 1
            if not _kripke_forces(phi, 0, upper_list, {}):
                val_dict = {w: [] for w in range(nw)}
                cert = _verify_kripke_countermodel_independent(phi, nw, rel, val_dict)
                return {
                    "countermodel_found": True,
                    "frame_name": frame_name,
                    "worlds": [f"w{w}" for w in range(nw)],
                    "accessibility": [[f"w{u}", f"w{v}"] for (u, v) in rel],
                    "valuation": {f"w{w}": val_dict[w] for w in range(nw)},
                    "independent_verification": cert,
                    "frames_checked": frames_checked,
                    "valuations_checked": valuations_checked,
                }
            continue

        # Bounded iterative product
        k = len(atoms)
        idxs = [0] * k
        num_up = len(upsets)
        while valuations_checked < max_valuations:
            valuations_checked += 1
            val_masks = {atoms[j]: upsets[idxs[j]] for j in range(k)}
            if not _kripke_forces(phi, 0, upper_list, val_masks):
                val_dict = {
                    w: [a for a in atoms if (val_masks[a] >> w) & 1]
                    for w in range(nw)
                }
                cert = _verify_kripke_countermodel_independent(phi, nw, rel, val_dict)
                return {
                    "countermodel_found": True,
                    "frame_name": frame_name,
                    "worlds": [f"w{w}" for w in range(nw)],
                    "accessibility": [[f"w{u}", f"w{v}"] for (u, v) in rel],
                    "valuation": {f"w{w}": val_dict[w] for w in range(nw)},
                    "independent_verification": cert,
                    "frames_checked": frames_checked,
                    "valuations_checked": valuations_checked,
                }
            # Increment mixed-radix counter
            pos = k - 1
            while pos >= 0:
                idxs[pos] += 1
                if idxs[pos] < num_up:
                    break
                idxs[pos] = 0
                pos -= 1
            if pos < 0:
                break

    return {
        "countermodel_found": False,
        "holds_on_all_checked_kripke_frames": True,
        "max_worlds_checked": max_worlds,
        "frames_checked": frames_checked,
        "valuations_checked": valuations_checked,
    }


def solve_constructive_witness_extract_and_check(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2: ML/IL/CL Proof Verification, BHK Witness Extraction, Negative Translation & Kripke Falsifier."""
    formula_str = _as_str(params.get("formula", ""), "formula", max_len=MAX_FORMULA_LEN)
    logic = _as_str(params.get("logic", "IL"), "logic", max_len=16).upper()
    if logic not in ("ML", "IL", "CL"):
        raise ValueError(f"Unsupported logic profile '{logic}'; expected one of ML, IL, CL")
    check_kripke = _as_bool(params.get("check_kripke", True), "check_kripke")
    max_worlds = _as_int(params.get("max_worlds", 4), "max_worlds", min_val=1, max_val=MAX_KRIPKE_WORLDS)
    compute_neg_trans = _as_bool(params.get("compute_negative_translation", True), "compute_negative_translation")

    phi = parse_prop_formula(formula_str)
    canonical_formula = _formula_str(phi)

    # 1. Decide validity across ML, IL, CL
    cl_valid, cl_counter = _check_classical_tautology(phi)
    ml_auto_tree = _ljt_prove(phi, allow_ex_falso=False)
    il_auto_tree = ml_auto_tree if ml_auto_tree is not None else _ljt_prove(phi, allow_ex_falso=True)

    # Verify auto-synthesized trees through our zero-trust ND checker!
    ml_provable = False
    il_provable = False
    if ml_auto_tree is not None:
        ty_ml, _ = _verify_nd_proof(ml_auto_tree, {}, "ML", phi)
        ml_provable = (ty_ml == phi)
    if il_auto_tree is not None:
        ty_il, _ = _verify_nd_proof(il_auto_tree, {}, "IL", phi)
        il_provable = (ty_il == phi)

    # 2. Verify user-provided proof_tree (if any) OR use auto-synthesized proof tree
    user_proof_supplied = "proof_tree" in params and params["proof_tree"] is not None
    proof_verification: dict[str, Any]
    extracted_term: Term | None = None
    normalized_term: Term | None = None
    beta_steps = 0
    beta_converged = False

    if user_proof_supplied:
        raw_tree = params["proof_tree"]
        if not isinstance(raw_tree, dict):
            raise ValueError("'proof_tree' must be a dict representing a natural-deduction proof node")
        st: dict[str, Any] = {"nodes": 0, "ex_falso_steps": 0, "classical_steps": []}
        try:
            inferred_ty, raw_term = _verify_nd_proof(raw_tree, {}, logic, phi, st)
            if inferred_ty != phi:
                proof_verification = {
                    "proof_accepted": False,
                    "requested_logic": logic,
                    "rejection_reason": (
                        f"Proof proves {_formula_str(inferred_ty)}, not target {canonical_formula}"
                    ),
                    "nodes_checked": st["nodes"],
                }
            else:
                extracted_term = raw_term
                normalized_term, beta_steps, beta_converged = _normalize_term(raw_term)
                proof_verification = {
                    "proof_accepted": True,
                    "requested_logic": logic,
                    "proven_formula": _formula_str(inferred_ty),
                    "nodes_checked": st["nodes"],
                    "ex_falso_steps": st["ex_falso_steps"],
                    "classical_steps": st["classical_steps"],
                    "is_pure_constructive_witness": bool(len(st["classical_steps"]) == 0),
                }
        except ValueError as exc:
            proof_verification = {
                "proof_accepted": False,
                "requested_logic": logic,
                "rejection_reason": _truncate_err(str(exc)),
                "nodes_checked": st["nodes"],
            }
    else:
        chosen_tree = ml_auto_tree if logic == "ML" else (il_auto_tree if logic == "IL" else il_auto_tree)
        if chosen_tree is not None:
            st = {"nodes": 0, "ex_falso_steps": 0, "classical_steps": []}
            inferred_ty, raw_term = _verify_nd_proof(chosen_tree, {}, logic, phi, st)
            extracted_term = raw_term
            normalized_term, beta_steps, beta_converged = _normalize_term(raw_term)
            proof_verification = {
                "proof_accepted": bool(inferred_ty == phi),
                "synthesized_automatically": True,
                "requested_logic": logic,
                "proven_formula": _formula_str(inferred_ty),
                "nodes_checked": st["nodes"],
                "ex_falso_steps": st["ex_falso_steps"],
                "classical_steps": st["classical_steps"],
                "is_pure_constructive_witness": True,
                "synthesized_proof_tree": chosen_tree,
            }
        else:
            proof_verification = {
                "proof_accepted": False,
                "synthesized_automatically": True,
                "requested_logic": logic,
                "rejection_reason": (
                    f"Formula {canonical_formula} is classically valid ONLY (unprovable in {logic})"
                    if cl_valid and logic in ("ML", "IL")
                    else (
                        f"Formula {canonical_formula} is provable in CL (classical tautology) without constructive witness"
                        if cl_valid and logic == "CL"
                        else f"Formula {canonical_formula} is not a tautology (falsified classically)"
                    )
                ),
            }

    # 3. Concrete BHK witness execution if witness_inputs provided
    witness_execution: dict[str, Any] = {"executed": False}
    if normalized_term is not None and "witness_inputs" in params and params["witness_inputs"] is not None:
        raw_inputs = params["witness_inputs"]
        if not isinstance(raw_inputs, list) or len(raw_inputs) > 16:
            raise ValueError("'witness_inputs' must be a list of at most 16 witness arguments")
        applied: Term = normalized_term
        for inp in raw_inputs:
            applied = TApp(applied, _json_to_witness_term(inp))
        eval_res, eval_steps, eval_conv = _normalize_term(applied)
        witness_execution = {
            "executed": True,
            "applied_term": _term_str(applied),
            "evaluated_output": _term_str(eval_res),
            "beta_steps": eval_steps,
            "converged": eval_conv,
        }

    # 4. Glivenko & Godel-Gentzen Negative Translations (certified in IL!)
    negative_translations: dict[str, Any] = {}
    if compute_neg_trans:
        gliv_phi = _f_neg(_f_neg(phi))
        gg_phi = _godel_gentzen_translate(phi)
        gliv_tree = _ljt_prove(gliv_phi, allow_ex_falso=True)
        gg_tree = _ljt_prove(gg_phi, allow_ex_falso=True)

        gliv_verified = False
        gliv_term_str = None
        if gliv_tree is not None:
            gty, gterm = _verify_nd_proof(gliv_tree, {}, "IL", gliv_phi)
            if gty == gliv_phi:
                gliv_verified = True
                gnorm, _, _ = _normalize_term(gterm)
                gliv_term_str = _term_str(gnorm)

        gg_verified = False
        gg_term_str = None
        if gg_tree is not None:
            ggty, ggterm = _verify_nd_proof(gg_tree, {}, "IL", gg_phi)
            if ggty == gg_phi:
                gg_verified = True
                ggnorm, _, _ = _normalize_term(ggterm)
                gg_term_str = _term_str(ggnorm)

        negative_translations = {
            "glivenko_double_negation": {
                "formula": _formula_str(gliv_phi),
                "il_verified": gliv_verified,
                "bhk_witness_term": gliv_term_str,
            },
            "godel_gentzen": {
                "formula": _formula_str(gg_phi),
                "il_verified": gg_verified,
                "bhk_witness_term": gg_term_str,
            },
        }

    # 5. Finite Kripke Countermodel Certifier
    kripke_result: dict[str, Any] = {"checked": False}
    if check_kripke:
        kripke_result = _find_kripke_countermodel(phi, max_worlds=max_worlds)
        kripke_result["checked"] = True

    # Classify exact fragment status
    if ml_provable:
        exact_fragment = "ML_MINIMAL_CONSTRUCTIVE"
    elif il_provable:
        exact_fragment = "IL_INTUITIONISTIC_CONSTRUCTIVE"
    elif cl_valid:
        exact_fragment = "CL_ONLY_NON_CONSTRUCTIVE"
    else:
        exact_fragment = "NOT_TAUTOLOGY_INVALID"

    overall_verified = bool(
        (il_provable and kripke_result.get("holds_on_all_checked_kripke_frames", True))
        or ((not il_provable) and kripke_result.get("countermodel_found", False) and kripke_result.get("independent_verification", {}).get("certified", False))
        or (not check_kripke)
    )

    return _finalize_result({
        "ok": True,
        "verified": overall_verified,
        "mode": "constructive_witness_extract_and_check",
        "formula": canonical_formula,
        "atoms": _formula_atoms(phi),
        "requested_logic": logic,
        "fragment_classification": exact_fragment,
        "provability": {
            "minimal_ML": ml_provable,
            "intuitionistic_IL": il_provable,
            "classical_CL": cl_valid,
            "classical_counterexample": cl_counter,
        },
        "proof_verification": proof_verification,
        "bhk_witness": {
            "extracted": normalized_term is not None and bool(proof_verification.get("is_pure_constructive_witness", False)),
            "raw_lambda_term": _term_str(extracted_term) if extracted_term is not None else None,
            "normal_lambda_term": _term_str(normalized_term) if normalized_term is not None else None,
            "beta_reduction_steps": beta_steps,
            "beta_converged": beta_converged,
            "execution": witness_execution,
        },
        "negative_translations": negative_translations,
        "kripke_countermodel": kripke_result,
    })


# ===========================================================================
# MODE 3: `finite_model_axiom_independence` (Mace4-Style Pure-Stdlib CDCL SAT)
# ===========================================================================
# 1. Pure-stdlib 2-Watched-Literal 1-UIP CDCL SAT Solver
class _CDCLSolver:
    """Self-contained pure-Python CDCL SAT solver (2WL, 1-UIP learning, backjumping, VSIDS)."""

    def __init__(self, num_vars: int, max_conflicts: int = MAX_SAT_CONFLICTS) -> None:
        self.num_vars = num_vars
        self.max_conflicts = max_conflicts
        self.clauses: list[list[int]] = []
        self.watches: dict[int, list[int]] = {}
        self.assigns: list[int] = [0] * (num_vars + 1)  # 0=unassigned, 1=True, -1=False
        self.level: list[int] = [0] * (num_vars + 1)
        self.reason: list[int] = [-1] * (num_vars + 1)
        self.trail: list[int] = []
        self.trail_lim: list[int] = []
        self.qhead = 0
        self.activity: list[float] = [0.0] * (num_vars + 1)
        self.var_inc = 1.0
        self.saved_phase: list[int] = [1] * (num_vars + 1)
        self.conflicts = 0
        self.unsat_flag = False
        self.aborted = False

    def _lit_val(self, lit: int) -> int:
        v = self.assigns[abs(lit)]
        return v if lit > 0 else -v

    def add_clause(self, lits: Sequence[int]) -> None:
        if self.unsat_flag:
            return
        seen: set[int] = set()
        clean: list[int] = []
        for lit in lits:
            if -lit in seen:
                return  # tautology
            if lit not in seen:
                seen.add(lit)
                clean.append(lit)
        if not clean:
            self.unsat_flag = True
            return
        if len(clean) == 1:
            lit = clean[0]
            val = self._lit_val(lit)
            if val == -1:
                self.unsat_flag = True
                return
            if val == 0:
                self._enqueue(lit, -1)
            return
        cid = len(self.clauses)
        self.clauses.append(clean)
        self.watches.setdefault(clean[0], []).append(cid)
        self.watches.setdefault(clean[1], []).append(cid)
        for lit in clean:
            self.activity[abs(lit)] += 1.0

    def _enqueue(self, lit: int, reason_cid: int) -> bool:
        v = abs(lit)
        sign = 1 if lit > 0 else -1
        cur = self.assigns[v]
        if cur != 0:
            return cur == sign
        self.assigns[v] = sign
        self.saved_phase[v] = sign
        self.level[v] = len(self.trail_lim)
        self.reason[v] = reason_cid
        self.trail.append(lit)
        return True

    def _propagate(self) -> int:
        assigns = self.assigns
        clauses = self.clauses
        watches = self.watches
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            neg_p = -p
            wlist = watches.get(neg_p)
            if not wlist:
                continue
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                cl = clauses[cid]
                if cl[0] == neg_p:
                    cl[0], cl[1] = cl[1], cl[0]
                first = cl[0]
                v0 = assigns[abs(first)]
                if (v0 == 1 and first > 0) or (v0 == -1 and first < 0):
                    i += 1
                    continue
                found = False
                for j in range(2, len(cl)):
                    lj = cl[j]
                    vj = assigns[abs(lj)]
                    if not ((vj == -1 and lj > 0) or (vj == 1 and lj < 0)):
                        cl[1], cl[j] = lj, cl[1]
                        watches.setdefault(lj, []).append(cid)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                if v0 != 0:
                    return cid  # conflict!
                self._enqueue(first, cid)
                i += 1
        return -1

    def _bump(self, v: int) -> None:
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            for k in range(1, self.num_vars + 1):
                self.activity[k] *= 1e-100
            self.var_inc *= 1e-100

    def _analyze(self, confl_cid: int) -> tuple[list[int], int]:
        cur_lvl = len(self.trail_lim)
        seen = [False] * (self.num_vars + 1)
        learnt: list[int] = [0]
        path_c = 0
        p = 0
        idx = len(self.trail) - 1
        cid = confl_cid
        while True:
            cl = self.clauses[cid]
            start = 0 if p == 0 else 1
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v] and self.level[v] > 0:
                    seen[v] = True
                    self._bump(v)
                    if self.level[v] == cur_lvl:
                        path_c += 1
                    else:
                        learnt.append(q)
            while not seen[abs(self.trail[idx])]:
                idx -= 1
            p = self.trail[idx]
            idx -= 1
            seen[abs(p)] = False
            path_c -= 1
            if path_c <= 0:
                break
            cid = self.reason[abs(p)]
        learnt[0] = -p
        self.var_inc /= 0.95
        if len(learnt) == 1:
            return learnt, 0
        # Move highest-decision-level literal to position 1
        max_i = 1
        max_lvl = self.level[abs(learnt[1])]
        for j in range(2, len(learnt)):
            lv = self.level[abs(learnt[j])]
            if lv > max_lvl:
                max_lvl = lv
                max_i = j
        learnt[1], learnt[max_i] = learnt[max_i], learnt[1]
        return learnt, max_lvl

    def _backtrack(self, target_lvl: int) -> None:
        if len(self.trail_lim) <= target_lvl:
            return
        lim = self.trail_lim[target_lvl]
        while len(self.trail) > lim:
            lit = self.trail.pop()
            v = abs(lit)
            self.assigns[v] = 0
            self.reason[v] = -1
        del self.trail_lim[target_lvl:]
        self.qhead = len(self.trail)

    def _pick_branch_var(self) -> int:
        best_v = 0
        best_act = -1.0
        assigns = self.assigns
        act = self.activity
        for v in range(1, self.num_vars + 1):
            if assigns[v] == 0 and act[v] > best_act:
                best_act = act[v]
                best_v = v
        return best_v

    def solve(self) -> dict[int, bool] | None:
        if self.unsat_flag:
            return None
        while True:
            confl = self._propagate()
            if confl != -1:
                self.conflicts += 1
                if self.conflicts > self.max_conflicts:
                    self.aborted = True
                    return None
                if not self.trail_lim:
                    return None  # UNSAT
                learnt, bt_lvl = self._analyze(confl)
                self._backtrack(bt_lvl)
                if len(learnt) == 1:
                    self._enqueue(learnt[0], -1)
                else:
                    cid = len(self.clauses)
                    self.clauses.append(learnt)
                    self.watches.setdefault(learnt[0], []).append(cid)
                    self.watches.setdefault(learnt[1], []).append(cid)
                    self._enqueue(learnt[0], cid)
            else:
                v = self._pick_branch_var()
                if v == 0:
                    return {k: (self.assigns[k] == 1) for k in range(1, self.num_vars + 1)}
                self.trail_lim.append(len(self.trail))
                lit = v if self.saved_phase[v] >= 0 else -v
                self._enqueue(lit, -1)


# 2. First-Order Logic AST & Parser for Mace4-Style Finite Model Search
@dataclass(frozen=True)
class FOTermVar:
    name: str


@dataclass(frozen=True)
class FOTermApp:
    func: str
    args: tuple[FOTerm, ...]


FOTerm = FOTermVar | FOTermApp


@dataclass(frozen=True)
class FOEq:
    left: FOTerm
    right: FOTerm
    negated: bool = False


@dataclass(frozen=True)
class FOPred:
    pred: str
    args: tuple[FOTerm, ...]


@dataclass(frozen=True)
class FONot:
    inner: FOFormula


@dataclass(frozen=True)
class FOAnd:
    left: FOFormula
    right: FOFormula


@dataclass(frozen=True)
class FOOr:
    left: FOFormula
    right: FOFormula


@dataclass(frozen=True)
class FOImp:
    left: FOFormula
    right: FOFormula


@dataclass(frozen=True)
class FOIff:
    left: FOFormula
    right: FOFormula


@dataclass(frozen=True)
class FOQuant:
    kind: str  # "forall" | "exists"
    vars: tuple[str, ...]
    body: FOFormula


FOFormula = FOEq | FOPred | FONot | FOAnd | FOOr | FOImp | FOIff | FOQuant


def _tokenize_fol(src: str) -> list[tuple[str, str]]:
    if len(src) > MAX_FORMULA_LEN:
        raise ValueError(f"FOL formula length exceeds cap ({MAX_FORMULA_LEN})")
    toks: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if src.startswith(("<->", "<=>"), i):
            toks.append(("IFF", "<->"))
            i += 3
        elif src.startswith(("->", "=>"), i):
            toks.append(("IMP", "->"))
            i += 2
        elif src.startswith("!=", i):
            toks.append(("NEQ", "!="))
            i += 2
        elif ch == "≠":
            toks.append(("NEQ", "!="))
            i += 1
        elif ch == "=":
            toks.append(("EQ", "="))
            i += 1
        elif src.startswith(("/\\", "&&"), i):
            toks.append(("AND", "&"))
            i += 2
        elif ch in ("&", "∧"):
            toks.append(("AND", "&"))
            i += 1
        elif src.startswith(("\\/", "||"), i):
            toks.append(("OR", "|"))
            i += 2
        elif ch in ("|", "∨"):
            toks.append(("OR", "|"))
            i += 1
        elif ch in ("~", "!", "¬"):
            toks.append(("NOT", "~"))
            i += 1
        elif ch == "(":
            toks.append(("LP", "("))
            i += 1
        elif ch == ")":
            toks.append(("RP", ")"))
            i += 1
        elif ch == ",":
            toks.append(("COMMA", ","))
            i += 1
        elif ch == ".":
            toks.append(("DOT", "."))
            i += 1
        elif ch == "∀":
            toks.append(("FORALL", "forall"))
            i += 1
        elif ch == "∃":
            toks.append(("EXISTS", "exists"))
            i += 1
        elif ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word == "forall":
                toks.append(("FORALL", "forall"))
            elif word == "exists":
                toks.append(("EXISTS", "exists"))
            else:
                toks.append(("IDENT", word))
            i = j
        else:
            raise ValueError(f"Unexpected character {ch!r} in FOL formula at pos {i}")
    return toks


class _FOLParser:
    def __init__(
        self,
        tokens: list[tuple[str, str]],
        constants: set[str],
        functions: Mapping[str, int],
        predicates: Mapping[str, int],
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.constants = constants
        self.functions = functions
        self.predicates = predicates
        self.depth = 0

    def _peek(self, offset: int = 0) -> tuple[str, str] | None:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def _consume(self, kind: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of FOL formula")
        if kind is not None and tok[0] != kind:
            raise ValueError(f"Expected {kind}, got {tok[0]} ({tok[1]!r})")
        self.pos += 1
        return tok

    def parse(self) -> FOFormula:
        if not self.tokens:
            raise ValueError("Empty FOL formula")
        res = self._parse_iff()
        if self.pos != len(self.tokens):
            raise ValueError(f"Unexpected trailing token {self.tokens[self.pos][1]!r} in FOL formula")
        return res

    def _parse_iff(self) -> FOFormula:
        left = self._parse_imp()
        while self._peek() and self._peek()[0] == "IFF":  # type: ignore[index]
            self._consume("IFF")
            right = self._parse_imp()
            left = FOIff(left, right)
        return left

    def _parse_imp(self) -> FOFormula:
        left = self._parse_or()
        if self._peek() and self._peek()[0] == "IMP":  # type: ignore[index]
            self._consume("IMP")
            right = self._parse_imp()
            return FOImp(left, right)
        return left

    def _parse_or(self) -> FOFormula:
        left = self._parse_and()
        while self._peek() and self._peek()[0] == "OR":  # type: ignore[index]
            self._consume("OR")
            right = self._parse_and()
            left = FOOr(left, right)
        return left

    def _parse_and(self) -> FOFormula:
        left = self._parse_unary()
        while self._peek() and self._peek()[0] == "AND":  # type: ignore[index]
            self._consume("AND")
            right = self._parse_unary()
            left = FOAnd(left, right)
        return left

    def _parse_unary(self) -> FOFormula:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of FOL formula")
        if tok[0] in ("FORALL", "EXISTS"):
            qkind = self._consume()[1]
            qvars: list[str] = [self._consume("IDENT")[1]]
            while self._peek() and self._peek()[0] == "COMMA":  # type: ignore[index]
                self._consume("COMMA")
                qvars.append(self._consume("IDENT")[1])
            self._consume("DOT")
            body = self._parse_iff()
            return FOQuant(qkind, tuple(qvars), body)
        if tok[0] == "NOT":
            self._consume("NOT")
            return FONot(self._parse_unary())
        if tok[0] == "LP":
            self._consume("LP")
            self.depth += 1
            if self.depth > MAX_PROOF_DEPTH:
                raise ValueError("FOL formula parenthesis depth exceeded")
            try:
                inner = self._parse_iff()
                self._consume("RP")
                return inner
            finally:
                self.depth -= 1
        return self._parse_atom()

    def _parse_atom(self) -> FOFormula:
        tok = self._peek()
        if tok is None or tok[0] != "IDENT":
            raise ValueError(f"Expected predicate or term in FOL atom, got {tok!r}")
        name = tok[1]
        if name in self.predicates:
            self._consume("IDENT")
            self._consume("LP")
            args: list[FOTerm] = []
            if self._peek() and self._peek()[0] != "RP":  # type: ignore[index]
                args.append(self._parse_term())
                while self._peek() and self._peek()[0] == "COMMA":  # type: ignore[index]
                    self._consume("COMMA")
                    args.append(self._parse_term())
            self._consume("RP")
            if len(args) != self.predicates[name]:
                raise ValueError(f"Predicate '{name}' expects {self.predicates[name]} args, got {len(args)}")
            return FOPred(name, tuple(args))
        lhs = self._parse_term()
        op = self._peek()
        if op is None or op[0] not in ("EQ", "NEQ"):
            raise ValueError(f"Expected '=' or '!=' after term, got {op!r}")
        self._consume()
        rhs = self._parse_term()
        return FOEq(lhs, rhs, negated=(op[0] == "NEQ"))

    def _parse_term(self) -> FOTerm:
        tok = self._consume("IDENT")
        name = tok[1]
        if self._peek() and self._peek()[0] == "LP":  # type: ignore[index]
            if name not in self.functions:
                raise ValueError(f"Undeclared function symbol '{name}'")
            self._consume("LP")
            args: list[FOTerm] = []
            if self._peek() and self._peek()[0] != "RP":  # type: ignore[index]
                args.append(self._parse_term())
                while self._peek() and self._peek()[0] == "COMMA":  # type: ignore[index]
                    self._consume("COMMA")
                    args.append(self._parse_term())
            self._consume("RP")
            if len(args) != self.functions[name]:
                raise ValueError(f"Function '{name}' expects {self.functions[name]} args, got {len(args)}")
            return FOTermApp(name, tuple(args))
        if name in self.constants:
            return FOTermApp(name, ())
        if name in self.functions:
            raise ValueError(f"Function '{name}' used without arguments")
        return FOTermVar(name)


def _fo_free_vars_term(t: FOTerm) -> set[str]:
    if isinstance(t, FOTermVar):
        return {t.name}
    out: set[str] = set()
    for a in t.args:
        out |= _fo_free_vars_term(a)
    return out


def _fo_free_vars(f: FOFormula) -> set[str]:
    if isinstance(f, FOEq):
        return _fo_free_vars_term(f.left) | _fo_free_vars_term(f.right)
    if isinstance(f, FOPred):
        out: set[str] = set()
        for a in f.args:
            out |= _fo_free_vars_term(a)
        return out
    if isinstance(f, FONot):
        return _fo_free_vars(f.inner)
    if isinstance(f, (FOAnd, FOOr, FOImp, FOIff)):
        return _fo_free_vars(f.left) | _fo_free_vars(f.right)
    if isinstance(f, FOQuant):
        return _fo_free_vars(f.body) - set(f.vars)
    return set()


def _close_universally(f: FOFormula) -> FOFormula:
    fv = sorted(_fo_free_vars(f))
    if not fv:
        return f
    return FOQuant("forall", tuple(fv), f)


# 3. Zero-Trust Independent First-Order Model Evaluator over D_n
def _eval_fo_term(
    t: FOTerm,
    env: Mapping[str, int],
    consts: Mapping[str, int],
    funcs: Mapping[str, dict[tuple[int, ...], int]],
) -> int:
    if isinstance(t, FOTermVar):
        return env[t.name]
    if not t.args:
        return consts[t.func]
    arg_vals = tuple(_eval_fo_term(a, env, consts, funcs) for a in t.args)
    return funcs[t.func][arg_vals]


def _eval_fo_formula(
    f: FOFormula,
    n: int,
    env: dict[str, int],
    consts: Mapping[str, int],
    funcs: Mapping[str, dict[tuple[int, ...], int]],
    preds: Mapping[str, set[tuple[int, ...]]],
) -> bool:
    if isinstance(f, FOEq):
        lv = _eval_fo_term(f.left, env, consts, funcs)
        rv = _eval_fo_term(f.right, env, consts, funcs)
        return (lv != rv) if f.negated else (lv == rv)
    if isinstance(f, FOPred):
        av = tuple(_eval_fo_term(a, env, consts, funcs) for a in f.args)
        return av in preds[f.pred]
    if isinstance(f, FONot):
        return not _eval_fo_formula(f.inner, n, env, consts, funcs, preds)
    if isinstance(f, FOAnd):
        return _eval_fo_formula(f.left, n, env, consts, funcs, preds) and _eval_fo_formula(f.right, n, env, consts, funcs, preds)
    if isinstance(f, FOOr):
        return _eval_fo_formula(f.left, n, env, consts, funcs, preds) or _eval_fo_formula(f.right, n, env, consts, funcs, preds)
    if isinstance(f, FOImp):
        return (not _eval_fo_formula(f.left, n, env, consts, funcs, preds)) or _eval_fo_formula(f.right, n, env, consts, funcs, preds)
    if isinstance(f, FOIff):
        return _eval_fo_formula(f.left, n, env, consts, funcs, preds) == _eval_fo_formula(f.right, n, env, consts, funcs, preds)
    if isinstance(f, FOQuant):
        qvars = f.vars
        def rec(i: int) -> bool:
            if i == len(qvars):
                return _eval_fo_formula(f.body, n, env, consts, funcs, preds)
            vn = qvars[i]
            prev = env.get(vn)
            if f.kind == "forall":
                for val in range(n):
                    env[vn] = val
                    if not rec(i + 1):
                        if prev is None:
                            del env[vn]
                        else:
                            env[vn] = prev
                        return False
                if prev is None:
                    del env[vn]
                else:
                    env[vn] = prev
                return True
            for val in range(n):
                env[vn] = val
                if rec(i + 1):
                    if prev is None:
                        del env[vn]
                    else:
                        env[vn] = prev
                    return True
            if prev is None:
                del env[vn]
            else:
                env[vn] = prev
            return False
        return rec(0)
    raise ValueError(f"Unknown FO formula node: {f!r}")


def _find_falsifying_assignment(
    f: FOFormula,
    n: int,
    consts: Mapping[str, int],
    funcs: Mapping[str, dict[tuple[int, ...], int]],
    preds: Mapping[str, set[tuple[int, ...]]],
) -> dict[str, int] | None:
    """Extract an explicit tuple of domain values falsifying a universally quantified axiom."""
    qvars: list[str] = []
    body = f
    while isinstance(body, FOQuant) and body.kind == "forall":
        qvars.extend(body.vars)
        body = body.body
    if not qvars:
        return {} if not _eval_fo_formula(body, n, {}, consts, funcs, preds) else None
    env: dict[str, int] = {}
    def rec(i: int) -> dict[str, int] | None:
        if i == len(qvars):
            if not _eval_fo_formula(body, n, env, consts, funcs, preds):
                return dict(env)
            return None
        vn = qvars[i]
        for val in range(n):
            env[vn] = val
            got = rec(i + 1)
            if got is not None:
                return got
        return None
    return rec(0)


# 4. Mace4-Style Equational/Relational CNF Grounder with Tseitin Flattening & LNH Symmetry Breaking
class _Mace4Encoder:
    """Grounds finite-domain FOL axioms into compact CNF with term flattening & LNH symmetry breaking."""

    def __init__(
        self,
        n: int,
        constants: Sequence[str],
        functions: Mapping[str, int],
        predicates: Mapping[str, int],
        max_conflicts: int = MAX_SAT_CONFLICTS,
    ) -> None:
        self.n = n
        self.constants = list(constants)
        self.functions = dict(functions)
        self.predicates = dict(predicates)
        self.max_conflicts = max_conflicts
        self.next_var = 1
        self.clauses: list[list[int]] = []
        self.const_vars: dict[str, list[int]] = {}
        self.func_vars: dict[tuple[str, tuple[int, ...]], list[int]] = {}
        self.pred_vars: dict[tuple[str, tuple[int, ...]], int] = {}
        self.term_cache: dict[tuple[Any, ...], list[int]] = {}
        self._skolem_counter = 0
        self._lnh_used = 0  # number of domain elements already reachable by symmetry-broken constants

        # Allocate constants with LNH symmetry breaking (c_0 = 0, c_1 in {0, 1}, ...)
        for c in self.constants:
            self._alloc_constant(c, symmetry_break=True)

        # Allocate function cells + totality + functionality
        for fname, arity in self.functions.items():
            for args in _domain_tuples(n, arity):
                vec = [self._new_var() for _ in range(n)]
                self.func_vars[(fname, args)] = vec
                self._add_exactly_one(vec)

        # Allocate predicate cells
        for pname, arity in self.predicates.items():
            for args in _domain_tuples(n, arity):
                self.pred_vars[(pname, args)] = self._new_var()

    def _new_var(self) -> int:
        v = self.next_var
        if v > MAX_SAT_VARS:
            raise ValueError(f"SAT variable budget exceeded ({MAX_SAT_VARS})")
        self.next_var += 1
        return v

    def _add_clause(self, lits: Sequence[int]) -> None:
        if len(self.clauses) >= MAX_SAT_CLAUSES:
            raise ValueError(f"SAT clause budget exceeded ({MAX_SAT_CLAUSES})")
        self.clauses.append(list(lits))

    def _add_exactly_one(self, vec: Sequence[int]) -> None:
        self._add_clause(list(vec))
        m = len(vec)
        for i in range(m):
            vi = -vec[i]
            for j in range(i + 1, m):
                self._add_clause([vi, -vec[j]])

    def _alloc_constant(self, cname: str, *, symmetry_break: bool) -> list[int]:
        if cname in self.const_vars:
            return self.const_vars[cname]
        vec = [self._new_var() for _ in range(self.n)]
        self.const_vars[cname] = vec
        self._add_exactly_one(vec)
        if symmetry_break and self._lnh_used < self.n:
            # LNH: new constant can WLOG be in {0, ..., _lnh_used}
            for d in range(self._lnh_used + 1, self.n):
                self._add_clause([-vec[d]])
            self._lnh_used += 1
        return vec

    def _ground_term_key(self, t: FOTerm, env: Mapping[str, int]) -> Any:
        if isinstance(t, FOTermVar):
            return ("D", env[t.name])
        if not t.args:
            return ("C", t.func)
        return ("F", t.func, tuple(self._ground_term_key(a, env) for a in t.args))

    def _encode_ground_term(self, key: Any) -> tuple[int | None, list[int] | None]:
        """Return (fixed_val, None) if concrete domain element, else (None, onehot_vars)."""
        if key[0] == "D":
            return key[1], None
        if key[0] == "C":
            return None, self.const_vars[key[1]]
        if key in self.term_cache:
            return None, self.term_cache[key]

        _, fname, arg_keys = key
        enc_args = [self._encode_ground_term(ak) for ak in arg_keys]
        if all(fv is not None for fv, _ in enc_args):
            tup = tuple(fv for fv, _ in enc_args)  # type: ignore[misc]
            return None, self.func_vars[(fname, tup)]

        # Nested term: allocate one-hot domain vector `out_vec` and link via Mace4 flattening!
        out_vec = [self._new_var() for _ in range(self.n)]
        self._add_exactly_one(out_vec)
        self.term_cache[key] = out_vec

        # Link: if arg_0 = a_0 & ... & f(a_0,...) = w => out = w
        arg_domains = [
            [fv] if fv is not None else list(range(self.n))
            for fv, _ in enc_args
        ]
        for tup in _cartesian(arg_domains):
            prem: list[int] = []
            for idx_a, (fv, avec) in enumerate(enc_args):
                if fv is None and avec is not None:
                    prem.append(-avec[tup[idx_a]])
            fvec = self.func_vars[(fname, tup)]
            for w in range(self.n):
                # prem & fvec[w] => out_vec[w]
                self._add_clause(prem + [-fvec[w], out_vec[w]])
        return None, out_vec

    def _encode_atom_lit(self, f: FOEq | FOPred, env: Mapping[str, int]) -> int:
        """Encode ground atomic formula to a single Tseitin literal `p` (p <-> atom)."""
        if isinstance(f, FOEq):
            lk = self._ground_term_key(f.left, env)
            rk = self._ground_term_key(f.right, env)
            lfv, lvec = self._encode_ground_term(lk)
            rfv, rvec = self._encode_ground_term(rk)

            # Fast paths!
            if lfv is not None and rfv is not None:
                eq_lit = self._new_var()
                self._add_clause([eq_lit] if lfv == rfv else [-eq_lit])
                return -eq_lit if f.negated else eq_lit
            if lfv is not None and rvec is not None:
                eq_lit = rvec[lfv]
                return -eq_lit if f.negated else eq_lit
            if rfv is not None and lvec is not None:
                eq_lit = lvec[rfv]
                return -eq_lit if f.negated else eq_lit
            assert lvec is not None and rvec is not None
            eq_lit = self._new_var()
            # eq_lit <-> OR_w (lvec[w] & rvec[w])
            # Equivalently (since lvec, rvec are exactly-one!):
            #   eq_lit & lvec[w] => rvec[w]
            #   ~eq_lit & lvec[w] => ~rvec[w]
            for w in range(self.n):
                self._add_clause([-eq_lit, -lvec[w], rvec[w]])
                self._add_clause([eq_lit, -lvec[w], -rvec[w]])
            return -eq_lit if f.negated else eq_lit

        # Predicate atom P(t1, ..., tk)
        akeys = [self._ground_term_key(a, env) for a in f.args]
        enc_args = [self._encode_ground_term(ak) for ak in akeys]
        if all(fv is not None for fv, _ in enc_args):
            tup = tuple(fv for fv, _ in enc_args)  # type: ignore[misc]
            return self.pred_vars[(f.pred, tup)]
        plit = self._new_var()
        arg_domains = [
            [fv] if fv is not None else list(range(self.n))
            for fv, _ in enc_args
        ]
        for tup in _cartesian(arg_domains):
            prem: list[int] = []
            for idx_a, (fv, avec) in enumerate(enc_args):
                if fv is None and avec is not None:
                    prem.append(-avec[tup[idx_a]])
            cell = self.pred_vars[(f.pred, tup)]
            self._add_clause(prem + [-cell, plit])
            self._add_clause(prem + [cell, -plit])
        return plit

    def _encode_formula_lit(self, f: FOFormula, env: dict[str, int]) -> int:
        if isinstance(f, (FOEq, FOPred)):
            return self._encode_atom_lit(f, env)
        if isinstance(f, FONot):
            return -self._encode_formula_lit(f.inner, env)
        if isinstance(f, FOAnd):
            a = self._encode_formula_lit(f.left, env)
            b = self._encode_formula_lit(f.right, env)
            z = self._new_var()
            self._add_clause([-z, a])
            self._add_clause([-z, b])
            self._add_clause([z, -a, -b])
            return z
        if isinstance(f, FOOr):
            a = self._encode_formula_lit(f.left, env)
            b = self._encode_formula_lit(f.right, env)
            z = self._new_var()
            self._add_clause([-a, z])
            self._add_clause([-b, z])
            self._add_clause([-z, a, b])
            return z
        if isinstance(f, FOImp):
            a = self._encode_formula_lit(f.left, env)
            b = self._encode_formula_lit(f.right, env)
            z = self._new_var()
            self._add_clause([a, z])
            self._add_clause([-b, z])
            self._add_clause([-z, -a, b])
            return z
        if isinstance(f, FOIff):
            a = self._encode_formula_lit(f.left, env)
            b = self._encode_formula_lit(f.right, env)
            z = self._new_var()
            self._add_clause([-z, -a, b])
            self._add_clause([-z, a, -b])
            self._add_clause([z, -a, -b])
            self._add_clause([z, a, b])
            return z
        if isinstance(f, FOQuant):
            sub_lits: list[int] = []
            qvars = f.vars
            for tup in _domain_tuples(self.n, len(qvars)):
                saved = {vn: env.get(vn) for vn in qvars}
                for vn, val in zip(qvars, tup):
                    env[vn] = val
                sub_lits.append(self._encode_formula_lit(f.body, env))
                for vn, prev in saved.items():
                    if prev is None:
                        env.pop(vn, None)
                    else:
                        env[vn] = prev
            z = self._new_var()
            if f.kind == "forall":
                for sl in sub_lits:
                    self._add_clause([-z, sl])
                self._add_clause([z] + [-sl for sl in sub_lits])
            else:
                for sl in sub_lits:
                    self._add_clause([-sl, z])
                self._add_clause([-z] + sub_lits)
            return z
        raise ValueError(f"Unknown FO node: {f!r}")

    def _assert_top_eq(self, eq: FOEq, env: Mapping[str, int]) -> None:
        """Ultra-compact top-level equation assertion without unnecessary Tseitin vars."""
        lk = self._ground_term_key(eq.left, env)
        rk = self._ground_term_key(eq.right, env)
        lfv, lvec = self._encode_ground_term(lk)
        rfv, rvec = self._encode_ground_term(rk)

        if not eq.negated:
            if lfv is not None and rfv is not None:
                if lfv != rfv:
                    self._add_clause([])
                return
            if lfv is not None and rvec is not None:
                self._add_clause([rvec[lfv]])
                return
            if rfv is not None and lvec is not None:
                self._add_clause([lvec[rfv]])
                return
            assert lvec is not None and rvec is not None
            for w in range(self.n):
                self._add_clause([-lvec[w], rvec[w]])
                self._add_clause([-rvec[w], lvec[w]])
        else:
            if lfv is not None and rfv is not None:
                if lfv == rfv:
                    self._add_clause([])
                return
            if lfv is not None and rvec is not None:
                self._add_clause([-rvec[lfv]])
                return
            if rfv is not None and lvec is not None:
                self._add_clause([-lvec[rfv]])
                return
            assert lvec is not None and rvec is not None
            for w in range(self.n):
                self._add_clause([-lvec[w], -rvec[w]])

    def assert_formula(self, f: FOFormula, *, is_negated_target: bool = False) -> None:
        """Assert a closed FO formula; Skolemizes top-level existentials (with LNH) cleanly!"""
        # Negated universal target ~(forall x1..xk. body) == exists x1..xk. ~body -> Skolemize!
        cur = f
        if is_negated_target:
            while isinstance(cur, FOQuant) and cur.kind == "forall":
                # Replace universal vars with fresh LNH Skolem constants!
                subst_map: dict[str, FOTerm] = {}
                for vn in cur.vars:
                    self._skolem_counter += 1
                    sk_name = f"__sk_{self._skolem_counter}"
                    self._alloc_constant(sk_name, symmetry_break=True)
                    subst_map[vn] = FOTermApp(sk_name, ())
                cur = _fo_subst_vars(cur.body, subst_map)
            self.assert_formula(FONot(cur), is_negated_target=False)
            return

        # Strip double negations / De Morgan on top-level
        if isinstance(cur, FONot) and isinstance(cur.inner, FONot):
            self.assert_formula(cur.inner.inner)
            return
        if isinstance(cur, FONot) and isinstance(cur.inner, FOEq):
            self._assert_top_eq(FOEq(cur.inner.left, cur.inner.right, negated=not cur.inner.negated), {})
            return
        if isinstance(cur, FOAnd):
            self.assert_formula(cur.left)
            self.assert_formula(cur.right)
            return
        if isinstance(cur, FOQuant) and cur.kind == "exists":
            subst_map = {}
            for vn in cur.vars:
                self._skolem_counter += 1
                sk_name = f"__sk_{self._skolem_counter}"
                self._alloc_constant(sk_name, symmetry_break=True)
                subst_map[vn] = FOTermApp(sk_name, ())
            self.assert_formula(_fo_subst_vars(cur.body, subst_map))
            return
        if isinstance(cur, FOQuant) and cur.kind == "forall":
            qvars: list[str] = []
            body = cur
            while isinstance(body, FOQuant) and body.kind == "forall":
                qvars.extend(body.vars)
                body = body.body
            for tup in _domain_tuples(self.n, len(qvars)):
                env = dict(zip(qvars, tup))
                if isinstance(body, FOEq):
                    self._assert_top_eq(body, env)
                elif isinstance(body, FOImp) and isinstance(body.left, FOEq) and not body.left.negated and isinstance(body.right, FOEq) and not body.right.negated:
                    # Common cancellation / Horn pattern: t1 = t2 -> u1 = u2
                    lit_l = self._encode_atom_lit(body.left, env)
                    lit_r = self._encode_atom_lit(body.right, env)
                    self._add_clause([-lit_l, lit_r])
                else:
                    lit = self._encode_formula_lit(body, env)
                    self._add_clause([lit])
            return
        if isinstance(cur, FOEq):
            self._assert_top_eq(cur, {})
            return
        lit = self._encode_formula_lit(cur, {})
        self._add_clause([lit])

    def solve_model(self) -> tuple[dict[str, Any] | None, dict[str, int | bool]]:
        solver = _CDCLSolver(self.next_var - 1, max_conflicts=self.max_conflicts)
        for cl in self.clauses:
            solver.add_clause(cl)
        sat_model = solver.solve()
        stats = {
            "sat_vars": self.next_var - 1,
            "sat_clauses": len(self.clauses),
            "sat_conflicts": solver.conflicts,
            "budget_aborted": solver.aborted,
        }
        if sat_model is None:
            return None, stats

        consts_out: dict[str, int] = {}
        for c in self.constants:
            vec = self.const_vars[c]
            consts_out[c] = next(d for d in range(self.n) if sat_model.get(vec[d], False))

        funcs_out: dict[str, dict[tuple[int, ...], int]] = {}
        for fname, arity in self.functions.items():
            tbl: dict[tuple[int, ...], int] = {}
            for args in _domain_tuples(self.n, arity):
                vec = self.func_vars[(fname, args)]
                tbl[args] = next(d for d in range(self.n) if sat_model.get(vec[d], False))
            funcs_out[fname] = tbl

        preds_out: dict[str, set[tuple[int, ...]]] = {}
        for pname, arity in self.predicates.items():
            pset: set[tuple[int, ...]] = set()
            for args in _domain_tuples(self.n, arity):
                if sat_model.get(self.pred_vars[(pname, args)], False):
                    pset.add(args)
            preds_out[pname] = pset

        return {"n": self.n, "constants": consts_out, "functions": funcs_out, "predicates": preds_out}, stats


def _domain_tuples(n: int, arity: int) -> list[tuple[int, ...]]:
    if arity == 0:
        return [()]
    res: list[tuple[int, ...]] = [()]
    for _ in range(arity):
        res = [t + (d,) for t in res for d in range(n)]
    return res


def _cartesian(lists: list[list[int]]) -> list[tuple[int, ...]]:
    res: list[tuple[int, ...]] = [()]
    for lst in lists:
        res = [t + (x,) for t in res for x in lst]
    return res


def _fo_subst_term(t: FOTerm, smap: Mapping[str, FOTerm]) -> FOTerm:
    if isinstance(t, FOTermVar):
        return smap.get(t.name, t)
    return FOTermApp(t.func, tuple(_fo_subst_term(a, smap) for a in t.args))


def _fo_subst_vars(f: FOFormula, smap: Mapping[str, FOTerm]) -> FOFormula:
    if isinstance(f, FOEq):
        return FOEq(_fo_subst_term(f.left, smap), _fo_subst_term(f.right, smap), f.negated)
    if isinstance(f, FOPred):
        return FOPred(f.pred, tuple(_fo_subst_term(a, smap) for a in f.args))
    if isinstance(f, FONot):
        return FONot(_fo_subst_vars(f.inner, smap))
    if isinstance(f, FOAnd):
        return FOAnd(_fo_subst_vars(f.left, smap), _fo_subst_vars(f.right, smap))
    if isinstance(f, FOOr):
        return FOOr(_fo_subst_vars(f.left, smap), _fo_subst_vars(f.right, smap))
    if isinstance(f, FOImp):
        return FOImp(_fo_subst_vars(f.left, smap), _fo_subst_vars(f.right, smap))
    if isinstance(f, FOIff):
        return FOIff(_fo_subst_vars(f.left, smap), _fo_subst_vars(f.right, smap))
    if isinstance(f, FOQuant):
        filtered = {k: v for k, v in smap.items() if k not in f.vars}
        return FOQuant(f.kind, f.vars, _fo_subst_vars(f.body, filtered))
    return f


def _format_model_json(model: dict[str, Any], functions: Mapping[str, int], predicates: Mapping[str, int]) -> dict[str, Any]:
    n = model["n"]
    ftables: dict[str, Any] = {}
    for fname, arity in functions.items():
        tbl = model["functions"][fname]
        if arity == 1:
            ftables[fname] = [tbl[(i,)] for i in range(n)]
        elif arity == 2:
            ftables[fname] = [[tbl[(i, j)] for j in range(n)] for i in range(n)]
    pmatrices: dict[str, Any] = {}
    for pname, arity in predicates.items():
        pset = model["predicates"][pname]
        if arity == 1:
            pmatrices[pname] = [int((i,) in pset) for i in range(n)]
        elif arity == 2:
            pmatrices[pname] = [[int((i, j) in pset) for j in range(n)] for i in range(n)]
    return {
        "domain_size": n,
        "domain": list(range(n)),
        "constants": dict(model["constants"]),
        "cayley_tables": ftables,
        "relation_matrices": pmatrices,
    }


# Canonical First-Order Axiom Presets (100% declarative axioms — ZERO hardcoded models!)
FINITE_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "group_commutativity": {
        "description": "Group axioms (associativity, identity, inverse) + candidate commutativity (smallest non-abelian model: S_3 at n=6)",
        "signature": {"constants": ["e"], "functions": {"mul": 2, "inv": 1}, "predicates": {}},
        "axioms": [
            {"name": "left_id", "formula": "mul(e, x) = x"},
            {"name": "right_id", "formula": "mul(x, e) = x"},
            {"name": "left_inv", "formula": "mul(inv(x), x) = e"},
            {"name": "right_inv", "formula": "mul(x, inv(x)) = e"},
            {"name": "assoc", "formula": "mul(mul(x, y), z) = mul(x, mul(y, z))"},
            {"name": "commutativity", "formula": "mul(x, y) = mul(y, x)"},
        ],
        "default_candidate": "commutativity",
        "default_max_n": 6,
    },
    "heyting_boolean_lem": {
        "description": "Bounded Heyting algebra axioms + candidate Boolean LEM x | ~x = 1 (smallest countermodel: 3-element chain at n=3)",
        "signature": {"constants": ["zero", "one"], "functions": {"join": 2, "meet": 2, "imp": 2}, "predicates": {}},
        "axioms": [
            {"name": "join_comm", "formula": "join(x, y) = join(y, x)"},
            {"name": "join_assoc", "formula": "join(join(x, y), z) = join(x, join(y, z))"},
            {"name": "meet_comm", "formula": "meet(x, y) = meet(y, x)"},
            {"name": "meet_assoc", "formula": "meet(meet(x, y), z) = meet(x, meet(y, z))"},
            {"name": "absorb_jm", "formula": "join(x, meet(x, y)) = x"},
            {"name": "absorb_mj", "formula": "meet(x, join(x, y)) = x"},
            {"name": "bot_bound", "formula": "meet(zero, x) = zero"},
            {"name": "top_bound", "formula": "join(one, x) = one"},
            {"name": "heyting_resid", "formula": "meet(meet(z, x), y) = meet(z, x) <-> meet(z, imp(x, y)) = z"},
            {"name": "boolean_lem", "formula": "join(x, imp(x, zero)) = one"},
        ],
        "default_candidate": "boolean_lem",
        "default_max_n": 4,
    },
    "loop_associativity": {
        "description": "Loop axioms (identity + left/right cancellation) + candidate associativity (smallest non-associative loop: n=5)",
        "signature": {"constants": ["e"], "functions": {"mul": 2}, "predicates": {}},
        "axioms": [
            {"name": "left_id", "formula": "mul(e, x) = x"},
            {"name": "right_id", "formula": "mul(x, e) = x"},
            {"name": "left_cancel", "formula": "mul(x, y) = mul(x, z) -> y = z"},
            {"name": "right_cancel", "formula": "mul(x, z) = mul(y, z) -> x = y"},
            {"name": "associativity", "formula": "mul(mul(x, y), z) = mul(x, mul(y, z))"},
        ],
        "default_candidate": "associativity",
        "default_max_n": 5,
    },
    "quasigroup_associativity": {
        "description": "Quasigroup Latin-square cancellation axioms + candidate associativity (smallest non-associative quasigroup: n=3)",
        "signature": {"constants": [], "functions": {"mul": 2}, "predicates": {}},
        "axioms": [
            {"name": "left_cancel", "formula": "mul(x, y) = mul(x, z) -> y = z"},
            {"name": "right_cancel", "formula": "mul(x, z) = mul(y, z) -> x = y"},
            {"name": "associativity", "formula": "mul(mul(x, y), z) = mul(x, mul(y, z))"},
        ],
        "default_candidate": "associativity",
        "default_max_n": 4,
    },
    "partial_order_totality": {
        "description": "Partial order axioms (reflexive, antisymmetric, transitive) + candidate totality (smallest non-total poset: n=2)",
        "signature": {"constants": [], "functions": {}, "predicates": {"le": 2}},
        "axioms": [
            {"name": "reflexive", "formula": "le(x, x)"},
            {"name": "antisymmetric", "formula": "(le(x, y) & le(y, x)) -> x = y"},
            {"name": "transitive", "formula": "(le(x, y) & le(y, z)) -> le(x, z)"},
            {"name": "totality", "formula": "le(x, y) | le(y, x)"},
        ],
        "default_candidate": "totality",
        "default_max_n": 4,
    },
    "ring_commutativity": {
        "description": "Associative ring (rng) axioms + candidate multiplicative commutativity (smallest non-commutative ring: n=4)",
        "signature": {"constants": ["zero"], "functions": {"add": 2, "neg": 1, "mul": 2}, "predicates": {}},
        "axioms": [
            {"name": "add_id", "formula": "add(zero, x) = x"},
            {"name": "add_comm", "formula": "add(x, y) = add(y, x)"},
            {"name": "add_assoc", "formula": "add(add(x, y), z) = add(x, add(y, z))"},
            {"name": "add_inv", "formula": "add(neg(x), x) = zero"},
            {"name": "mul_assoc", "formula": "mul(mul(x, y), z) = mul(x, mul(y, z))"},
            {"name": "dist_l", "formula": "mul(x, add(y, z)) = add(mul(x, y), mul(x, z))"},
            {"name": "dist_r", "formula": "mul(add(x, y), z) = add(mul(x, z), mul(y, z))"},
            {"name": "commutativity", "formula": "mul(x, y) = mul(y, x)"},
        ],
        "default_candidate": "commutativity",
        "default_max_n": 4,
    },
    "metric_symmetry": {
        "description": "Discrete quasi-metric axioms (zero self-distance, positive definiteness, ultrametric/order) + candidate symmetry",
        "signature": {"constants": ["z0"], "functions": {"dist": 2}, "predicates": {}},
        "axioms": [
            {"name": "zero_self", "formula": "dist(x, x) = z0"},
            {"name": "pos_def", "formula": "dist(x, y) = z0 -> x = y"},
            {"name": "symmetry", "formula": "dist(x, y) = dist(y, x)"},
        ],
        "default_candidate": "symmetry",
        "default_max_n": 4,
    },
}

# Convenient preset aliases
_PRESET_ALIASES: dict[str, str] = {
    "group_axioms": "group_commutativity",
    "heyting_algebra": "heyting_boolean_lem",
    "quasigroup": "quasigroup_associativity",
    "loop": "loop_associativity",
    "partial_order": "partial_order_totality",
    "ring_axioms": "ring_commutativity",
}


def _search_finite_model(
    constants: Sequence[str],
    functions: Mapping[str, int],
    predicates: Mapping[str, int],
    pos_axioms: list[tuple[str, FOFormula]],
    neg_axiom: tuple[str, FOFormula] | None,
    min_n: int,
    max_n: int,
    max_conflicts: int,
) -> dict[str, Any]:
    """Search D_n for n=min_n..max_n; independently verify every discovered model."""
    tested_sizes: list[dict[str, Any]] = []
    for n in range(min_n, max_n + 1):
        enc = _Mace4Encoder(n, constants, functions, predicates, max_conflicts=max_conflicts)
        for _, ax_f in pos_axioms:
            enc.assert_formula(ax_f, is_negated_target=False)
        if neg_axiom is not None:
            enc.assert_formula(neg_axiom[1], is_negated_target=True)
        model, stats = enc.solve_model()
        tested_sizes.append({"n": n, "found": model is not None, **stats})
        if model is not None:
            # Zero-trust independent brute-force verification!
            pos_checks = {
                ax_name: _eval_fo_formula(ax_f, n, {}, model["constants"], model["functions"], model["predicates"])
                for ax_name, ax_f in pos_axioms
            }
            all_pos_hold = all(pos_checks.values())
            neg_falsified = True
            falsifying_witness: dict[str, int] | None = None
            if neg_axiom is not None:
                neg_holds = _eval_fo_formula(
                    neg_axiom[1], n, {}, model["constants"], model["functions"], model["predicates"]
                )
                neg_falsified = not neg_holds
                falsifying_witness = _find_falsifying_assignment(
                    neg_axiom[1], n, model["constants"], model["functions"], model["predicates"]
                )
            independent_ok = bool(all_pos_hold and neg_falsified)
            return {
                "found": True,
                "domain_size": n,
                "model": _format_model_json(model, functions, predicates),
                "independent_verification": {
                    "verified": independent_ok,
                    "all_retained_axioms_satisfied": all_pos_hold,
                    "retained_axiom_checks": pos_checks,
                    "held_out_axiom_falsified": neg_falsified if neg_axiom is not None else None,
                    "falsifying_assignment": falsifying_witness,
                },
                "search_trace": tested_sizes,
            }
    return {
        "found": False,
        "max_domain_size_searched": max_n,
        "search_trace": tested_sizes,
    }


def solve_finite_model_axiom_independence(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3: Mace4-Style SAT Finite-Model Finder & Leave-One-Out Axiom Independence Engine."""
    preset_raw = params.get("preset")
    if preset_raw is not None:
        pkey = _as_str(preset_raw, "preset", max_len=64).lower()
        pkey = _PRESET_ALIASES.get(pkey, pkey)
        if pkey not in FINITE_MODEL_PRESETS:
            raise ValueError(
                f"Unknown finite-model preset '{preset_raw}'; expected one of: {sorted(FINITE_MODEL_PRESETS)}"
            )
        pdef = FINITE_MODEL_PRESETS[pkey]
        sig = copy.deepcopy(pdef["signature"])
        raw_axioms = copy.deepcopy(pdef["axioms"])
        default_cand = pdef["default_candidate"]
        default_max_n = pdef["default_max_n"]
        theory_name = pkey
    else:
        theory_name = "custom"
        sig = params.get("signature")
        raw_axioms = params.get("axioms")
        if not isinstance(sig, dict) or not isinstance(raw_axioms, list) or not raw_axioms:
            raise ValueError("Provide either 'preset' or custom 'signature' (dict) and non-empty 'axioms' (list)")
        default_cand = None
        default_max_n = 4

    constants_raw = sig.get("constants", [])
    functions_raw = sig.get("functions", {})
    predicates_raw = sig.get("predicates", {})
    if not isinstance(constants_raw, list) or not isinstance(functions_raw, dict) or not isinstance(predicates_raw, dict):
        raise ValueError("'signature' must have constants: list, functions: dict, predicates: dict")

    constants = [_as_str(c, "signature.constants[]", max_len=32) for c in constants_raw]
    functions: dict[str, int] = {}
    for fn, ar in functions_raw.items():
        functions[_as_str(fn, "function_name", max_len=32)] = _as_int(ar, f"functions[{fn}]", min_val=1, max_val=2)
    predicates: dict[str, int] = {}
    for pn, ar in predicates_raw.items():
        predicates[_as_str(pn, "predicate_name", max_len=32)] = _as_int(ar, f"predicates[{pn}]", min_val=1, max_val=2)

    if len(constants) + len(functions) + len(predicates) == 0:
        raise ValueError("Signature must declare at least one constant, function, or predicate")
    if len(raw_axioms) > MAX_FO_AXIOMS:
        raise ValueError(f"Axiom count {len(raw_axioms)} exceeds cap {MAX_FO_AXIOMS}")

    const_set = set(constants)
    parsed_axioms: list[tuple[str, str, FOFormula]] = []
    seen_ax_names: set[str] = set()
    for idx, item in enumerate(raw_axioms):
        if not isinstance(item, dict):
            raise ValueError(f"Axiom {idx} must be a dict {{name, formula}}")
        aname = _as_str(item.get("name", f"ax_{idx}"), f"axioms[{idx}].name", max_len=64)
        aform_s = _as_str(item.get("formula", ""), f"axioms[{idx}].formula", max_len=MAX_FORMULA_LEN)
        if aname in seen_ax_names:
            raise ValueError(f"Duplicate axiom name '{aname}'")
        seen_ax_names.add(aname)
        parsed = _close_universally(_FOLParser(_tokenize_fol(aform_s), const_set, functions, predicates).parse())
        parsed_axioms.append((aname, aform_s, parsed))

    min_n = _as_int(params.get("min_domain_size", 2), "min_domain_size", min_val=1, max_val=MAX_DOMAIN_SIZE)
    max_n = _as_int(params.get("max_domain_size", default_max_n), "max_domain_size", min_val=min_n, max_val=MAX_DOMAIN_SIZE)
    max_conflicts = _as_int(params.get("max_conflicts", MAX_SAT_CONFLICTS), "max_conflicts", min_val=100, max_val=MAX_SAT_CONFLICTS)
    ablate_all = _as_bool(params.get("ablate_all", False), "ablate_all")
    check_consistency = _as_bool(params.get("check_consistency", True), "check_consistency")

    # 1. Step A: Consistency / Non-Vacuity check of full axiom set Gamma
    consistency_res: dict[str, Any] = {"checked": False}
    if check_consistency:
        cons_search = _search_finite_model(
            constants, functions, predicates,
            [(n_, f_) for n_, _, f_ in parsed_axioms],
            None,
            min_n=1,
            max_n=min(max_n, 4),
            max_conflicts=max_conflicts,
        )
        consistency_res = {
            "checked": True,
            "non_vacuous_model_found": bool(cons_search["found"]),
            "witness_domain_size": cons_search.get("domain_size"),
            "independent_verification": cons_search.get("independent_verification"),
        }

    # 2. Step B: Optional conjecture falsification check (Gamma U {~T})
    conjecture_res: dict[str, Any] | None = None
    if "conjecture" in params and params["conjecture"] is not None:
        raw_conj = params["conjecture"]
        if isinstance(raw_conj, str):
            cname, cform_s = "conjecture", _as_str(raw_conj, "conjecture", max_len=MAX_FORMULA_LEN)
        elif isinstance(raw_conj, dict):
            cname = _as_str(raw_conj.get("name", "conjecture"), "conjecture.name", max_len=64)
            cform_s = _as_str(raw_conj.get("formula", ""), "conjecture.formula", max_len=MAX_FORMULA_LEN)
        else:
            raise ValueError("'conjecture' must be a formula string or dict {name, formula}")
        c_parsed = _close_universally(_FOLParser(_tokenize_fol(cform_s), const_set, functions, predicates).parse())
        c_search = _search_finite_model(
            constants, functions, predicates,
            [(n_, f_) for n_, _, f_ in parsed_axioms],
            (cname, c_parsed),
            min_n=min_n,
            max_n=max_n,
            max_conflicts=max_conflicts,
        )
        conjecture_res = {
            "name": cname,
            "formula": cform_s,
            "status": (
                "FALSIFIED_BY_FINITE_COUNTERMODEL"
                if c_search["found"]
                else f"NO_FINITE_COUNTERMODEL_UP_TO_N_{max_n}"
            ),
            **c_search,
        }

    # 3. Step C: Leave-one-out axiom independence ablation
    candidate_axiom = params.get("candidate_axiom")
    if candidate_axiom is not None:
        cand_name = _as_str(candidate_axiom, "candidate_axiom", max_len=64)
        if cand_name not in seen_ax_names:
            raise ValueError(f"candidate_axiom '{cand_name}' not found in axioms: {sorted(seen_ax_names)}")
        targets = [ax for ax in parsed_axioms if ax[0] == cand_name]
    elif ablate_all:
        targets = list(parsed_axioms)
    elif default_cand is not None:
        targets = [ax for ax in parsed_axioms if ax[0] == default_cand]
    elif conjecture_res is None:
        targets = list(parsed_axioms)
    else:
        targets = []

    independence_results: list[dict[str, Any]] = []
    all_found_verified = True
    for t_name, t_str, t_form in targets:
        retained = [(n_, f_) for n_, _, f_ in parsed_axioms if n_ != t_name]
        srch = _search_finite_model(
            constants, functions, predicates,
            retained,
            (t_name, t_form),
            min_n=min_n,
            max_n=max_n,
            max_conflicts=max_conflicts,
        )
        if srch["found"]:
            iv = srch["independent_verification"]
            if not iv["verified"]:
                all_found_verified = False
            status = "INDEPENDENT_CERTIFIED" if iv["verified"] else "VERIFICATION_FAILED"
        else:
            status = f"NO_FINITE_COUNTERMODEL_UP_TO_N_{max_n}"
        independence_results.append({
            "held_out_axiom": t_name,
            "held_out_formula": t_str,
            "status": status,
            "independent": bool(srch["found"] and srch["independent_verification"]["verified"]),
            **srch,
        })

    if conjecture_res is not None and conjecture_res["found"]:
        if not conjecture_res["independent_verification"]["verified"]:
            all_found_verified = False

    certified_independent_axioms = [r["held_out_axiom"] for r in independence_results if r["independent"]]

    return _finalize_result({
        "ok": True,
        "verified": bool(all_found_verified),
        "mode": "finite_model_axiom_independence",
        "theory": theory_name,
        "signature": {"constants": constants, "functions": functions, "predicates": predicates},
        "axiom_count": len(parsed_axioms),
        "domain_search_bounds": {"min_n": min_n, "max_n": max_n},
        "consistency_non_vacuity": consistency_res,
        "conjecture_falsification": conjecture_res,
        "independence_ablation": independence_results,
        "certified_independent_axioms": certified_independent_axioms,
    })


# ===========================================================================
# MODE 4: `reverse_math_and_multilens_reframer`
# ===========================================================================
# 1. Exact Rational Truncated Levi-Civita / Laurent Series Hyperreal Ring (`HyperFrac`)
class HyperFrac:
    """Exact truncated rational Laurent series sum_{k=v}^{v+P-1} c_k * eps^k over Q.

    eps > 0 is an exact positive infinitesimal; omega = eps^(-1) is an exact infinite hyperreal.
    Standard part st(x) = c_0 when v >= 0, else INFINITE.
    """

    __slots__ = ("val", "coeffs", "prec")

    def __init__(self, val: int, coeffs: Sequence[Fraction], prec: int = 6) -> None:
        self.prec = max(2, min(MAX_HYPER_ORDER, int(prec)))
        c_list = [Fraction(x) for x in coeffs]
        # Normalize leading zeros
        shift = 0
        while shift < len(c_list) and c_list[shift] == 0:
            shift += 1
        if shift == len(c_list):
            self.val = 0
            self.coeffs: tuple[Fraction, ...] = ()
        else:
            self.val = int(val) + shift
            trimmed = c_list[shift : shift + self.prec]
            while trimmed and trimmed[-1] == 0:
                trimmed.pop()
            self.coeffs = tuple(trimmed)

    @classmethod
    def const(cls, q: Fraction | int, prec: int = 6) -> HyperFrac:
        fq = Fraction(q)
        return cls(0, () if fq == 0 else (fq,), prec=prec)

    @classmethod
    def eps(cls, prec: int = 6) -> HyperFrac:
        return cls(1, (Fraction(1),), prec=prec)

    @classmethod
    def omega(cls, prec: int = 6) -> HyperFrac:
        return cls(-1, (Fraction(1),), prec=prec)

    def is_zero(self) -> bool:
        return len(self.coeffs) == 0

    def is_infinitesimal(self) -> bool:
        return self.is_zero() or self.val > 0

    def is_finite(self) -> bool:
        return self.is_zero() or self.val >= 0

    def is_infinite(self) -> bool:
        return (not self.is_zero()) and self.val < 0

    def sign(self) -> int:
        if self.is_zero():
            return 0
        return 1 if self.coeffs[0] > 0 else -1

    def coeff(self, k: int) -> Fraction:
        if self.is_zero():
            return Fraction(0)
        idx = k - self.val
        if 0 <= idx < len(self.coeffs):
            return self.coeffs[idx]
        return Fraction(0)

    def standard_part(self) -> Fraction | None:
        if self.is_infinite():
            return None
        return self.coeff(0)

    def __neg__(self) -> HyperFrac:
        return HyperFrac(self.val, tuple(-c for c in self.coeffs), prec=self.prec)

    def __add__(self, other: HyperFrac) -> HyperFrac:
        prec = min(self.prec, other.prec)
        if self.is_zero():
            return HyperFrac(other.val, other.coeffs, prec=prec)
        if other.is_zero():
            return HyperFrac(self.val, self.coeffs, prec=prec)
        v_min = min(self.val, other.val)
        v_max = max(self.val + len(self.coeffs), other.val + len(other.coeffs))
        span = min(v_max - v_min, prec + abs(self.val - other.val) + 1)
        out = [self.coeff(v_min + i) + other.coeff(v_min + i) for i in range(span)]
        return HyperFrac(v_min, out, prec=prec)

    def __sub__(self, other: HyperFrac) -> HyperFrac:
        return self + (-other)

    def __mul__(self, other: HyperFrac) -> HyperFrac:
        prec = min(self.prec, other.prec)
        if self.is_zero() or other.is_zero():
            return HyperFrac(0, (), prec=prec)
        out = [Fraction(0)] * prec
        for i, ci in enumerate(self.coeffs):
            if ci == 0:
                continue
            for j, cj in enumerate(other.coeffs):
                if i + j >= prec:
                    break
                if cj != 0:
                    out[i + j] += ci * cj
        return HyperFrac(self.val + other.val, out, prec=prec)

    def inv(self) -> HyperFrac:
        if self.is_zero():
            raise ZeroDivisionError("Division by exact zero HyperFrac")
        prec = self.prec
        c0 = self.coeffs[0]
        inv_c0 = Fraction(1, 1) / c0
        # Solve (1 + sum_{k>=1} a_k eps^k) * (sum_{m>=0} b_m eps^m) = 1
        a = [c * inv_c0 for c in self.coeffs]
        b = [Fraction(0)] * prec
        b[0] = Fraction(1)
        for m in range(1, prec):
            acc = Fraction(0)
            for k in range(1, min(m + 1, len(a))):
                acc += a[k] * b[m - k]
            b[m] = -acc
        return HyperFrac(-self.val, [x * inv_c0 for x in b], prec=prec)

    def __truediv__(self, other: HyperFrac) -> HyperFrac:
        return self * other.inv()

    def __pow__(self, exponent: int) -> HyperFrac:
        if isinstance(exponent, bool) or not isinstance(exponent, int):
            raise ValueError("HyperFrac exponent must be an integer")
        if abs(exponent) > MAX_HYPER_DEGREE:
            raise ValueError(f"HyperFrac exponent |{exponent}| exceeds cap {MAX_HYPER_DEGREE}")
        if exponent == 0:
            return HyperFrac.const(1, prec=self.prec)
        if exponent < 0:
            return self.inv() ** (-exponent)
        res = HyperFrac.const(1, prec=self.prec)
        base = self
        e = exponent
        while e > 0:
            if e & 1:
                res = res * base
            e >>= 1
            if e > 0:
                base = base * base
        return res

    def to_dict(self) -> dict[str, Any]:
        terms: list[dict[str, Any]] = []
        parts: list[str] = []
        for idx, c in enumerate(self.coeffs):
            if c == 0:
                continue
            k = self.val + idx
            c_str = f"{c.numerator}/{c.denominator}" if c.denominator != 1 else str(c.numerator)
            terms.append({"power_of_eps": k, "coeff": c_str})
            if k == 0:
                parts.append(c_str)
            elif k == 1:
                parts.append(f"({c_str})*eps")
            elif k == -1:
                parts.append(f"({c_str})*omega")
            elif k > 1:
                parts.append(f"({c_str})*eps^{k}")
            else:
                parts.append(f"({c_str})*omega^{-k}")
        st = self.standard_part()
        return {
            "valuation": self.val if not self.is_zero() else None,
            "is_zero": self.is_zero(),
            "is_finite": self.is_finite(),
            "is_infinitesimal": self.is_infinitesimal(),
            "is_infinite": self.is_infinite(),
            "sign": self.sign(),
            "standard_part": st,
            "series_str": " + ".join(parts) if parts else "0",
            "terms": terms,
        }


# Safe Rational Function AST & Recursive-Descent Parser (ZERO eval!)
@dataclass(frozen=True)
class EConst:
    val: Fraction


@dataclass(frozen=True)
class EVar:
    name: str


@dataclass(frozen=True)
class ENeg:
    inner: Expr


@dataclass(frozen=True)
class EBin:
    op: str  # +, -, *, /, ^
    left: Expr
    right: Expr


Expr = EConst | EVar | ENeg | EBin


def _tokenize_expr(src: str) -> list[tuple[str, str]]:
    if len(src) > 512:
        raise ValueError("Expression length exceeds cap (512)")
    toks: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if src.startswith("**", i):
            toks.append(("POW", "^"))
            i += 2
        elif ch == "^":
            toks.append(("POW", "^"))
            i += 1
        elif ch in "+-*/()":
            toks.append((ch, ch))
            i += 1
        elif ch.isdigit() or ch == ".":
            j = i
            dots = 0
            while j < n and (src[j].isdigit() or src[j] == "."):
                if src[j] == ".":
                    dots += 1
                j += 1
            if dots > 1:
                raise ValueError(f"Malformed number literal in expression at pos {i}")
            toks.append(("NUM", src[i:j]))
            i = j
        elif ch.isalpha():
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word not in ("x", "t", "n"):
                raise ValueError(f"Only variable 'x' (or 't'/'n') allowed in exact HyperFrac expression, got {word!r}")
            toks.append(("VAR", word))
            i = j
        else:
            raise ValueError(f"Disallowed character {ch!r} in rational expression")
    return toks


class _ExprParser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, kind: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of rational expression")
        if kind is not None and tok[0] != kind:
            raise ValueError(f"Expected {kind}, got {tok[1]!r}")
        self.pos += 1
        return tok

    def parse(self) -> Expr:
        if not self.tokens:
            raise ValueError("Empty expression")
        e = self._parse_add()
        if self.pos != len(self.tokens):
            raise ValueError(f"Unexpected trailing token {self.tokens[self.pos][1]!r}")
        return e

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self._peek() and self._peek()[0] in ("+", "-"):  # type: ignore[index]
            op = self._consume()[0]
            right = self._parse_mul()
            left = EBin(op, left, right)
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_unary()
        while self._peek() and self._peek()[0] in ("*", "/"):  # type: ignore[index]
            op = self._consume()[0]
            right = self._parse_unary()
            left = EBin(op, left, right)
        return left

    def _parse_unary(self) -> Expr:
        if self._peek() and self._peek()[0] == "-":  # type: ignore[index]
            self._consume("-")
            return ENeg(self._parse_unary())
        if self._peek() and self._peek()[0] == "+":  # type: ignore[index]
            self._consume("+")
            return self._parse_unary()
        return self._parse_pow()

    def _parse_pow(self) -> Expr:
        base = self._parse_atom()
        if self._peek() and self._peek()[0] == "POW":  # type: ignore[index]
            self._consume("POW")
            exp_expr = self._parse_unary()
            return EBin("^", base, exp_expr)
        return base

    def _parse_atom(self) -> Expr:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if tok[0] == "NUM":
            self._consume("NUM")
            q = Fraction(tok[1])
            if abs(q.numerator) > MAX_ABS_NUM or abs(q.denominator) > MAX_ABS_NUM:
                raise ValueError("Expression constant exceeds safe rational bound")
            return EConst(q)
        if tok[0] == "VAR":
            return EVar(self._consume("VAR")[1])
        if tok[0] == "(":
            self._consume("(")
            self.depth += 1
            if self.depth > MAX_PROOF_DEPTH:
                raise ValueError("Expression parenthesis depth exceeded")
            try:
                inner = self._parse_add()
                self._consume(")")
                return inner
            finally:
                self.depth -= 1
        raise ValueError(f"Unexpected token {tok[1]!r} in expression")


def _eval_expr_hyper(e: Expr, x_val: HyperFrac, prec: int) -> HyperFrac:
    if isinstance(e, EConst):
        return HyperFrac.const(e.val, prec=prec)
    if isinstance(e, EVar):
        return x_val
    if isinstance(e, ENeg):
        return -_eval_expr_hyper(e.inner, x_val, prec)
    if isinstance(e, EBin):
        lv = _eval_expr_hyper(e.left, x_val, prec)
        if e.op == "^":
            # Exponent must evaluate to an exact integer constant
            rv = _eval_expr_hyper(e.right, x_val, prec)
            st = rv.standard_part()
            if st is None or not rv.is_finite() or len(rv.coeffs) > 1 or rv.val != 0 and not rv.is_zero() or st.denominator != 1:
                raise ValueError("Exponent in exact HyperFrac expression must be a constant integer")
            return lv ** int(st.numerator)
        rv = _eval_expr_hyper(e.right, x_val, prec)
        if e.op == "+":
            return lv + rv
        if e.op == "-":
            return lv - rv
        if e.op == "*":
            return lv * rv
        if e.op == "/":
            return lv / rv
    raise ValueError(f"Unknown expr node: {e!r}")


def _eval_expr_rational(e: Expr, x_val: Fraction) -> Fraction:
    if isinstance(e, EConst):
        return e.val
    if isinstance(e, EVar):
        return x_val
    if isinstance(e, ENeg):
        return -_eval_expr_rational(e.inner, x_val)
    if isinstance(e, EBin):
        lv = _eval_expr_rational(e.left, x_val)
        rv = _eval_expr_rational(e.right, x_val)
        if e.op == "+":
            return lv + rv
        if e.op == "-":
            return lv - rv
        if e.op == "*":
            return lv * rv
        if e.op == "/":
            if rv == 0:
                raise ZeroDivisionError("Rational evaluation division by zero")
            return lv / rv
        if e.op == "^":
            if rv.denominator != 1 or abs(rv.numerator) > MAX_HYPER_DEGREE:
                raise ValueError("Exponent must be a bounded integer")
            n_exp = int(rv.numerator)
            if n_exp < 0 and lv == 0:
                raise ZeroDivisionError("Zero raised to negative power")
            return lv ** n_exp
    raise ValueError(f"Unknown expr node: {e!r}")


# Exact univariate rational-function decomposition P(h) / Q(h) around x0 for certified eps-delta transfer!
def _poly_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    m = max(len(a), len(b))
    out = [(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(m)]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    return _poly_add(a, [-c for c in b])


def _poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if not a or not b:
        return [Fraction(0)]
    if len(a) + len(b) - 2 > MAX_HYPER_DEGREE * 2:
        raise ValueError("Polynomial degree exceeded safe exact certification cap")
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ci in enumerate(a):
        if ci == 0:
            continue
        for j, cj in enumerate(b):
            if cj != 0:
                out[i + j] += ci * cj
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_pow(a: list[Fraction], n: int) -> list[Fraction]:
    res = [Fraction(1)]
    base = list(a)
    e = n
    while e > 0:
        if e & 1:
            res = _poly_mul(res, base)
        e >>= 1
        if e > 0:
            base = _poly_mul(base, base)
    return res


def _expr_to_rat_in_h(e: Expr, x0: Fraction) -> tuple[list[Fraction], list[Fraction]]:
    """Convert f(x0 + h) into exact polynomial quotient P(h) / Q(h) with coefficients in Q."""
    if isinstance(e, EConst):
        return [e.val], [Fraction(1)]
    if isinstance(e, EVar):
        return [x0, Fraction(1)], [Fraction(1)]
    if isinstance(e, ENeg):
        p, q = _expr_to_rat_in_h(e.inner, x0)
        return [-c for c in p], q
    if isinstance(e, EBin):
        p1, q1 = _expr_to_rat_in_h(e.left, x0)
        if e.op == "^":
            p2, q2 = _expr_to_rat_in_h(e.right, x0)
            if len(p2) != 1 or len(q2) != 1 or q2[0] == 0:
                raise ValueError("Exponent must be constant integer")
            exp_q = p2[0] / q2[0]
            if exp_q.denominator != 1 or abs(exp_q.numerator) > MAX_HYPER_DEGREE:
                raise ValueError("Exponent must be bounded integer")
            n = int(exp_q.numerator)
            if n == 0:
                return [Fraction(1)], [Fraction(1)]
            if n > 0:
                return _poly_pow(p1, n), _poly_pow(q1, n)
            return _poly_pow(q1, -n), _poly_pow(p1, -n)
        p2, q2 = _expr_to_rat_in_h(e.right, x0)
        if e.op == "+":
            return _poly_add(_poly_mul(p1, q2), _poly_mul(p2, q1)), _poly_mul(q1, q2)
        if e.op == "-":
            return _poly_sub(_poly_mul(p1, q2), _poly_mul(p2, q1)), _poly_mul(q1, q2)
        if e.op == "*":
            return _poly_mul(p1, p2), _poly_mul(q1, q2)
        if e.op == "/":
            return _poly_mul(p1, q2), _poly_mul(q1, p2)
    raise ValueError(f"Unknown expr node: {e!r}")


def _poly_trim_leading_zeros_h(p: list[Fraction]) -> tuple[int, list[Fraction]]:
    """Factor out lowest power h^k from P(h): returns (k, P(h)/h^k)."""
    k = 0
    while k < len(p) and p[k] == 0:
        k += 1
    if k == len(p):
        return 0, [Fraction(0)]
    return k, p[k:]


def _certify_eps_delta_transfer(expr: Expr, x0: Fraction, eps_std: Fraction, f_x0: Fraction, deriv_x0: Fraction) -> dict[str, Any]:
    """Derive exact rational delta > 0 for BOTH continuity and derivative limits via majorant bounds!

    For f(x0 + h) = P(h) / Q(h) with Q(0) != 0 (after cancelling common factors of h):
      1. Continuity: f(x0 + h) - f(x0) = h * N_c(h) / Q(h).
         Choose r1 <= 1 so that sum_{k>=1} |Q_k| r1^k <= |Q_0| / 2 => |Q(h)| >= |Q_0| / 2 for |h| <= r1.
         Let M_c = sum_k |N_{c,k}| r1^k / (|Q_0|/2). Then |f(x0+h) - f(x0)| <= M_c * |h|.
         Setting delta_cont = min(r1, eps_std / M_c) certifies |f(x0+h) - f(x0)| <= eps_std for ALL |h| <= delta_cont!
      2. Derivative: (f(x0 + h) - f(x0)) / h - f'(x0) = h * N_d(h) / Q(h).
         Let M_d = sum_k |N_{d,k}| r1^k / (|Q_0|/2).
         Setting delta_deriv = min(r1, eps_std / M_d) certifies |(f(x0+h)-f(x0))/h - f'(x0)| <= eps_std for ALL 0 < |h| <= delta_deriv!
    """
    P, Q = _expr_to_rat_in_h(expr, x0)
    kp, P_red = _poly_trim_leading_zeros_h(P)
    kq, Q_red = _poly_trim_leading_zeros_h(Q)
    common = min(kp, kq)
    P_c = [Fraction(0)] * (kp - common) + P_red
    Q_c = [Fraction(0)] * (kq - common) + Q_red
    if Q_c[0] == 0:
        return {"certified": False, "reason": "Pole at x0; function is not locally bounded at x0"}

    q0_abs = abs(Q_c[0])
    # Choose safe radius r1 <= 1 such that sum_{k>=1} |Q_k| r1^k <= q0_abs / 2
    q_tail_l1 = sum(abs(c) for c in Q_c[1:])
    if q_tail_l1 == 0:
        r1 = Fraction(1, 1)
    else:
        r1 = min(Fraction(1, 1), q0_abs / (2 * q_tail_l1))
    q_min = q0_abs / 2

    # Continuity numerator: P_c(h) - f(x0)*Q_c(h) = h * N_c(h)
    diff_c = _poly_sub(P_c, [f_x0 * c for c in Q_c])
    assert diff_c[0] == 0
    N_c = diff_c[1:] if len(diff_c) > 1 else [Fraction(0)]
    M_c = sum(abs(c) * (r1 ** k) for k, c in enumerate(N_c)) / q_min
    delta_cont = r1 if M_c == 0 else min(r1, eps_std / M_c)

    # Derivative numerator: N_c(h) - f'(x0)*Q_c(h) = h * N_d(h)
    diff_d = _poly_sub(N_c, [deriv_x0 * c for c in Q_c])
    assert diff_d[0] == 0
    N_d = diff_d[1:] if len(diff_d) > 1 else [Fraction(0)]
    M_d = sum(abs(c) * (r1 ** k) for k, c in enumerate(N_d)) / q_min
    delta_deriv = r1 if M_d == 0 else min(r1, eps_std / M_d)

    # Independent exact rational spot-verification at boundary & interior fractions (+-delta, +-delta/2, +-delta/3)
    cont_checks: list[dict[str, Any]] = []
    deriv_checks: list[dict[str, Any]] = []
    all_spot_ok = True
    for factor in (Fraction(1, 1), Fraction(-1, 1), Fraction(1, 2), Fraction(-1, 2), Fraction(1, 3)):
        hc = delta_cont * factor
        # Avoid exact zero in denominator of original unreduced expression if removable singularity
        try:
            err_c = abs(_eval_expr_rational(expr, x0 + hc) - f_x0)
            ok_c = err_c <= eps_std
            if not ok_c:
                all_spot_ok = False
            cont_checks.append({"h": hc, "abs_error": err_c, "within_eps": ok_c})
        except ZeroDivisionError:
            # Removable singularity at x0 only occurs at h=0, never h != 0 unless pole at x0+hc
            all_spot_ok = False
            cont_checks.append({"h": hc, "within_eps": False})

        hd = delta_deriv * factor
        try:
            dq = (_eval_expr_rational(expr, x0 + hd) - f_x0) / hd
            err_d = abs(dq - deriv_x0)
            ok_d = err_d <= eps_std
            if not ok_d:
                all_spot_ok = False
            deriv_checks.append({"h": hd, "abs_error": err_d, "within_eps": ok_d})
        except ZeroDivisionError:
            all_spot_ok = False
            deriv_checks.append({"h": hd, "within_eps": False})

    return {
        "certified": bool(all_spot_ok and delta_cont > 0 and delta_deriv > 0),
        "eps_std": eps_std,
        "safe_denominator_radius_r1": r1,
        "continuity_transfer": {
            "lipschitz_majorant_M": M_c,
            "certified_delta": delta_cont,
            "guarantee": f"|x - x0| <= {delta_cont} => |f(x) - f(x0)| <= {eps_std}",
            "exact_spot_checks": cont_checks,
        },
        "derivative_transfer": {
            "quadratic_remainder_majorant_M": M_d,
            "certified_delta": delta_deriv,
            "guarantee": f"0 < |x - x0| <= {delta_deriv} => |(f(x) - f(x0))/(x - x0) - f'(x0)| <= {eps_std}",
            "exact_spot_checks": deriv_checks,
        },
    }


def _run_hyperreal_analysis(params: dict[str, Any]) -> dict[str, Any]:
    expr_s = _as_str(params["expression"], "expression", max_len=512)
    op = _as_str(params.get("op", "derivative_and_transfer"), "op", max_len=64).lower()
    prec = _as_int(params.get("truncation_order", 6), "truncation_order", min_val=3, max_val=MAX_HYPER_ORDER)
    expr = _ExprParser(_tokenize_expr(expr_s)).parse()

    eps_h = HyperFrac.eps(prec=prec)
    omega_h = HyperFrac.omega(prec=prec)

    if op == "limit_infinity":
        val_inf = _eval_expr_hyper(expr, omega_h, prec=prec)
        st = val_inf.standard_part()
        return {
            "ok": True,
            "verified": True,
            "op": "limit_infinity",
            "expression": expr_s,
            "hyperreal_eval_at_omega": val_inf.to_dict(),
            "limit_at_infinity": st if st is not None else "INFINITE",
            "limit_is_finite": st is not None,
        }

    x0 = _as_fraction(params.get("x0", 0), "x0")
    x0_h = HyperFrac.const(x0, prec=prec)
    fx_eps = _eval_expr_hyper(expr, x0_h + eps_h, prec=prec)
    lim_x0 = fx_eps.standard_part()

    if op == "limit":
        return {
            "ok": True,
            "verified": True,
            "op": "limit",
            "expression": expr_s,
            "x0": x0,
            "hyperreal_eval_at_x0_plus_eps": fx_eps.to_dict(),
            "exact_limit": lim_x0 if lim_x0 is not None else "INFINITE",
            "limit_is_finite": lim_x0 is not None,
        }

    if lim_x0 is None:
        return {
            "ok": True,
            "verified": True,
            "op": op,
            "expression": expr_s,
            "x0": x0,
            "pole_detected": True,
            "hyperreal_eval_at_x0_plus_eps": fx_eps.to_dict(),
            "derivative_exists": False,
        }

    # Exact non-standard difference quotient: (f(x0 + eps) - st(f(x0 + eps))) / eps
    diff_quot = (fx_eps - HyperFrac.const(lim_x0, prec=prec)) / eps_h
    deriv_exact = diff_quot.standard_part()

    # Higher Taylor derivatives via exact series coefficients f(x0 + eps) = sum (f^(k)(x0)/k!) eps^k
    taylor_derivs: dict[str, Any] = {}
    fact = 1
    for k in range(0, min(prec - 1, 5)):
        if k > 1:
            fact *= k
        ck = fx_eps.coeff(k)
        taylor_derivs[f"f^({k})(x0)"] = ck * fact

    eps_std = _as_fraction(
        params.get("eps_std", Fraction(1, 100)),
        "eps_std",
        min_val=Fraction(1, 10**9),
        max_val=Fraction(10**6, 1),
    )
    transfer_cert = (
        _certify_eps_delta_transfer(expr, x0, eps_std, lim_x0, deriv_exact)
        if deriv_exact is not None
        else {"certified": False, "reason": "Derivative is infinite at x0"}
    )

    return {
        "ok": True,
        "verified": bool(deriv_exact is not None and transfer_cert.get("certified", False)),
        "op": op,
        "expression": expr_s,
        "x0": x0,
        "f_x0_standard_part": lim_x0,
        "hyperreal_f_x0_plus_eps": fx_eps.to_dict(),
        "difference_quotient_hyperreal": diff_quot.to_dict(),
        "exact_derivative": deriv_exact,
        "taylor_derivatives_at_x0": taylor_derivs,
        "standard_eps_delta_transfer": transfer_cert,
    }


# 2. Simpson Reverse Mathematics Big-Five Catalog + Multi-Lens Strategy Router
REVERSE_MATH_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "intermediate_value_theorem",
        "canonical_name": "Intermediate Value Theorem (IVT)",
        "aliases": ("ivt", "intermediate value", "bolzano theorem", "bisection root"),
        "minimal_subsystem": "RCA_0",
        "big_five_upper_bound": "RCA_0",
        "rank": 1,
        "equivalence_theorem": "Provable directly in RCA_0 (Simpson II.6.6) via computable bisection; constructively provable for locally non-constant functions.",
        "computational_witness": True,
        "recommended_lenses": ["L2_CONSTRUCTIVE_IL", "L6_FINITISM_BOUNDED", "L3_REVERSE_MATH_RCA0"],
        "prover_strategy": "Use direct computable bisection witness / decidable root bracketing; avoid unnecessary Classical.choice.",
    },
    {
        "id": "baire_category_theorem",
        "canonical_name": "Baire Category Theorem (Complete Separable Metric Spaces)",
        "aliases": ("baire category", "baire theorem"),
        "minimal_subsystem": "RCA_0",
        "big_five_upper_bound": "RCA_0",
        "rank": 1,
        "equivalence_theorem": "Provable in RCA_0 (Simpson II.5.8) via nested closed balls with shrinking rational radii.",
        "computational_witness": True,
        "recommended_lenses": ["L2_CONSTRUCTIVE_IL", "L3_REVERSE_MATH_RCA0"],
        "prover_strategy": "Construct nested rational balls iteratively; computable sequence converges in RCA_0.",
    },
    {
        "id": "algebraic_closure_countable_field",
        "canonical_name": "Existence of Algebraic Closure of Countable Fields",
        "aliases": ("algebraic closure", "fundamental theorem of algebra", "fta"),
        "minimal_subsystem": "RCA_0",
        "big_five_upper_bound": "RCA_0",
        "rank": 1,
        "equivalence_theorem": "Provable in RCA_0 (Simpson II.9.4 / II.9.7 for uniqueness with splitting algorithm).",
        "computational_witness": True,
        "recommended_lenses": ["L2_CONSTRUCTIVE_IL", "L4_CATEGORICAL_ALGEBRAIC"],
        "prover_strategy": "Explicit Kronecker polynomial-quotient tower construction; no compactness or Choice needed.",
    },
    {
        "id": "heine_borel",
        "canonical_name": "Heine-Borel Covering Theorem for [0, 1]",
        "aliases": ("heine-borel", "heine borel", "compactness of [0,1]", "finite subcover"),
        "minimal_subsystem": "WKL_0",
        "big_five_upper_bound": "WKL_0",
        "rank": 2,
        "equivalence_theorem": "Equivalent to WKL_0 over RCA_0 (Simpson IV.1.2): every countable open cover of [0,1] has a finite subcover.",
        "computational_witness": False,
        "recommended_lenses": ["L5_NONSTANDARD_HYPERREAL", "L3_REVERSE_MATH_WKL0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Do not search for a single computable subcover index; use binary-tree compactness (WKL_0) or Robinson non-standard compactness (every x in *[0,1] is infinitely close to st(x)).",
    },
    {
        "id": "weak_konig_lemma",
        "canonical_name": "Weak Konig's Lemma (Infinite Binary Tree Has Infinite Path)",
        "aliases": (
            "weak konig's lemma",
            "weak könig's lemma",
            "weak konig lemma",
            "weak könig lemma",
            "weak konig",
            "weak könig",
            "wkl",
            "binary tree path",
        ),
        "minimal_subsystem": "WKL_0",
        "big_five_upper_bound": "WKL_0",
        "rank": 2,
        "equivalence_theorem": "Defining axiom of WKL_0 over RCA_0 (Simpson IV.1): every infinite subtree of 2^{<N} has an infinite path.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_WKL0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Kleene tree shows computable binary trees can lack computable paths; invoke WKL_0 / compactness directly.",
    },
    {
        "id": "extreme_value_theorem",
        "canonical_name": "Extreme Value Theorem / Uniform Continuity on [0, 1]",
        "aliases": ("extreme value", "attains maximum", "uniform continuity on [0,1]", "maximum of continuous"),
        "minimal_subsystem": "WKL_0",
        "big_five_upper_bound": "WKL_0",
        "rank": 2,
        "equivalence_theorem": "Attaining the supremum on [0,1] and uniform continuity on [0,1] are each equivalent to WKL_0 over RCA_0 (Simpson IV.2.2, IV.2.3).",
        "computational_witness": False,
        "recommended_lenses": ["L5_NONSTANDARD_HYPERREAL", "L3_REVERSE_MATH_WKL0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Use Hyperreal Transfer (partition [0,1] into H hyperfinite steps 1/H and take standard part of maximum!) or WKL_0 compactness.",
    },
    {
        "id": "peano_ode_existence",
        "canonical_name": "Peano Existence Theorem for Ordinary Differential Equations",
        "aliases": ("peano ode", "peano existence", "ode existence", "y' = f(x,y)"),
        "minimal_subsystem": "WKL_0",
        "big_five_upper_bound": "WKL_0",
        "rank": 2,
        "equivalence_theorem": "Equivalent to WKL_0 over RCA_0 (Simpson IV.8.1): local existence of solution to y' = f(x,y) for continuous f.",
        "computational_witness": False,
        "recommended_lenses": ["L5_NONSTANDARD_HYPERREAL", "L3_REVERSE_MATH_WKL0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Euler polygonal approximation + WKL_0 compactness (note: Picard-Lindelof with Lipschitz f drops down to RCA_0!).",
    },
    {
        "id": "brouwer_fixed_point",
        "canonical_name": "Brouwer Fixed Point Theorem",
        "aliases": ("brouwer", "fixed point theorem", "sperner"),
        "minimal_subsystem": "WKL_0",
        "big_five_upper_bound": "WKL_0",
        "rank": 2,
        "equivalence_theorem": "Equivalent to WKL_0 over RCA_0 (Shioji-Tanaka 1990; Simpson IV.7): every continuous f : [0,1]^n -> [0,1]^n has a fixed point.",
        "computational_witness": False,
        "recommended_lenses": ["L6_FINITISM_BOUNDED", "L3_REVERSE_MATH_WKL0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Use finite Sperner's Lemma (provable constructively in RCA_0/L6) + WKL_0 compactness limit for exact fixed point.",
    },
    {
        "id": "hahn_banach_separable",
        "canonical_name": "Hahn-Banach Theorem (Separable Banach Spaces)",
        "aliases": ("hahn-banach", "hahn banach"),
        "minimal_subsystem": "WKL_0",
        "big_five_upper_bound": "WKL_0",
        "rank": 2,
        "equivalence_theorem": "Equivalent to WKL_0 over RCA_0 for separable Banach spaces (Brown-Simpson 1986; Simpson IV.9.2). Non-separable version requires AC/Ultrafilter Lemma.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_WKL0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Separable case uses WKL_0 tree of rational functional extensions; non-separable requires Zorn's Lemma (L1).",
    },
    {
        "id": "godel_completeness",
        "canonical_name": "Godel Completeness & Compactness Theorem (Countable FOL)",
        "aliases": ("godel completeness", "gödel completeness", "completeness theorem", "compactness of fol"),
        "minimal_subsystem": "WKL_0",
        "big_five_upper_bound": "WKL_0",
        "rank": 2,
        "equivalence_theorem": "Equivalent to WKL_0 over RCA_0 (Simpson IV.3.3): every consistent countable set of sentences has a model.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_WKL0", "L6_FINITISM_BOUNDED"],
        "prover_strategy": "Henkin completion tree via WKL_0; check finite models first via L6 Mode 3.",
    },
    {
        "id": "ramsey_rt22",
        "canonical_name": "Ramsey's Theorem for Pairs and 2 Colors (RT^2_2)",
        "aliases": (
            "ramsey's theorem for pairs",
            "ramsey theorem for pairs",
            "rt^2_2",
            "rt22",
            "rt_2^2",
            "ramsey for pairs",
            "ramsey pairs",
            "ramsey rt^2_2",
            "ramsey rt2",
        ),
        "minimal_subsystem": "RT2_2_NON_BIG_FIVE",
        "big_five_upper_bound": "ACA_0",
        "rank": 2.5,
        "equivalence_theorem": (
            "Famously STRICTLY BETWEEN RCA_0 and ACA_0 and INCOMPARABLE with WKL_0! "
            "Not equivalent to any Big-Five subsystem (Jockusch 1972: WKL_0 -/-> RT^2_2; "
            "Seetapun-Slaman 1995: RT^2_2 -/-> ACA_0; Liu 2012: RT^2_2 -/-> WKL_0; "
            "Cholak-Jockusch-Slaman 2001)."
        ),
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_ZOO", "L1_CLASSICAL_ZFC", "L6_FINITISM_BOUNDED"],
        "prover_strategy": "Decompose into COH (cohesiveness) + stable Ramsey SRT^2_2; minimal Big-Five envelope is ACA_0.",
    },
    {
        "id": "bolzano_weierstrass",
        "canonical_name": "Bolzano-Weierstrass Theorem",
        "aliases": ("bolzano-weierstrass", "bolzano weierstrass", "convergent subsequence"),
        "minimal_subsystem": "ACA_0",
        "big_five_upper_bound": "ACA_0",
        "rank": 3,
        "equivalence_theorem": "Equivalent to ACA_0 over RCA_0 (Simpson III.2.2): every bounded sequence of real numbers has a convergent subsequence.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_ACA0", "L5_NONSTANDARD_HYPERREAL", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Requires Turing-jump / arithmetical comprehension (ACA_0) to decide which half-interval holds infinitely many indices; invoke classical Filter/subsequence lemmas in Lean.",
    },
    {
        "id": "konig_lemma",
        "canonical_name": "Konig's Infinity Lemma (Finitely Branching Trees)",
        "aliases": ("konig's lemma", "könig's lemma", "konig lemma", "könig lemma", "finitely branching tree"),
        "minimal_subsystem": "ACA_0",
        "big_five_upper_bound": "ACA_0",
        "rank": 3,
        "equivalence_theorem": "Equivalent to ACA_0 over RCA_0 (Simpson III.7.2): every infinite finitely branching tree has an infinite path (without explicit bounding function on branching).",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_ACA0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Unlike WKL_0 (bounded branching), arbitrary finite branching encodes halting sets -> requires ACA_0 classical choice.",
    },
    {
        "id": "monotone_convergence",
        "canonical_name": "Monotone Convergence / Least Upper Bound Principle",
        "aliases": ("monotone convergence", "least upper bound", "supremum principle", "dedekind complete", "cauchy completeness"),
        "minimal_subsystem": "ACA_0",
        "big_five_upper_bound": "ACA_0",
        "rank": 3,
        "equivalence_theorem": "Equivalent to ACA_0 over RCA_0 (Simpson III.2.2): every bounded increasing sequence of reals has a limit.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_ACA0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Specker sequences prove computable bounded monotone sequences need not have computable limits; use classical `Real.sSup` / ACA_0.",
    },
    {
        "id": "ramsey_rt32",
        "canonical_name": "Ramsey's Theorem for Triples (RT^3_2 and RT^n_k, n >= 3)",
        "aliases": (
            "ramsey's theorem for triples",
            "ramsey theorem for triples",
            "rt^3_2",
            "rt32",
            "rt_2^3",
            "ramsey triples",
            "ramsey rt^3_2",
        ),
        "minimal_subsystem": "ACA_0",
        "big_five_upper_bound": "ACA_0",
        "rank": 3,
        "equivalence_theorem": "Equivalent to ACA_0 over RCA_0 (Jockusch 1972; Simpson III.7.6) for every fixed n >= 3 and k >= 2.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_ACA0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Iterated Erdős-Rado pigeonhole jump requires ACA_0; use classical infinite-branching induction.",
    },
    {
        "id": "maximal_ideal_vector_basis",
        "canonical_name": "Existence of Maximal Ideals / Vector-Space Bases (Countable)",
        "aliases": ("maximal ideal", "vector space basis", "hamel basis countable"),
        "minimal_subsystem": "ACA_0",
        "big_five_upper_bound": "ACA_0",
        "rank": 3,
        "equivalence_theorem": "Equivalent to ACA_0 over RCA_0 (Simpson III.5.5, III.4.3) for countable rings/vector spaces (uncountable requires Zorn's Lemma / AC).",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_ACA0", "L4_CATEGORICAL_ALGEBRAIC", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Deciding linear independence / ideal membership across infinitely many generators requires one Turing jump (ACA_0).",
    },
    {
        "id": "well_order_comparability",
        "canonical_name": "Comparability of Countable Well-Orderings / Open Determinacy / Ulm's Theorem",
        "aliases": ("well-ordering comparability", "well order comparability", "open determinacy", "clopen determinacy", "ulm's theorem", "luzin separation", "perfect set theorem"),
        "minimal_subsystem": "ATR_0",
        "big_five_upper_bound": "ATR_0",
        "rank": 4,
        "equivalence_theorem": "Equivalent to ATR_0 over RCA_0 (Simpson V.6.8, V.8.7, V.7.3): arithmetical transfinite recursion along any countable well-ordering.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_ATR0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Requires transfinite recursion along countable ordinals; route to Deep Socket with well-founded induction (`WellFounded.fix`).",
    },
    {
        "id": "cantor_bendixson",
        "canonical_name": "Cantor-Bendixson Theorem",
        "aliases": ("cantor-bendixson", "cantor bendixson", "perfect kernel", "scattered set", "kondo uniformization", "silver dichotomy"),
        "minimal_subsystem": "Pi1_1-CA_0",
        "big_five_upper_bound": "Pi1_1-CA_0",
        "rank": 5,
        "equivalence_theorem": "Equivalent to Pi1_1-CA_0 over RCA_0 (Simpson VI.1.6): every closed subset of a complete separable metric space is the union of a perfect set and a countable set.",
        "computational_witness": False,
        "recommended_lenses": ["L3_REVERSE_MATH_PI11CA0", "L1_CLASSICAL_ZFC"],
        "prover_strategy": "Requires Pi^1_1 comprehension (hyperjump / largest perfect subtree); route directly to full classical ZFC/Mathlib engine.",
    },
    {
        "id": "zorn_tychonoff_ac",
        "canonical_name": "Zorn's Lemma / Tychonoff's Theorem / Full Axiom of Choice",
        "aliases": ("zorn", "tychonoff", "ultrafilter lemma", "banach-tarski", "axiom of choice", "well-ordering theorem"),
        "minimal_subsystem": "ZFC",
        "big_five_upper_bound": "ZFC_BEYOND_BIG_FIVE",
        "rank": 6,
        "equivalence_theorem": "Requires full Axiom of Choice (ZFC) or Boolean Prime Ideal / Ultrafilter theorem beyond second-order arithmetic.",
        "computational_witness": False,
        "recommended_lenses": ["L1_CLASSICAL_ZFC", "L4_CATEGORICAL_ALGEBRAIC"],
        "prover_strategy": "Accept Tier-1 Classical.choice upfront (`zorn_subset`, `Ultrafilter`); audit final spec alignment and non-vacuity via Mode 1.",
    },
)


def _classify_reverse_math(query_text: str) -> dict[str, Any]:
    low = query_text.lower()
    # 1. Exact/alias match against Simpson catalog (longest alias match first so 'weak konig' beats 'konig'!)
    best_match: dict[str, Any] | None = None
    best_len = 0
    matched_alias = ""
    for entry in REVERSE_MATH_CATALOG:
        for alias in entry["aliases"]:
            if alias in low and len(alias) > best_len:
                best_len = len(alias)
                best_match = entry
                matched_alias = alias

    if best_match is not None:
        return {
            "match_method": "simpson_catalog_exact",
            "matched_alias": matched_alias,
            "theorem_id": best_match["id"],
            "canonical_name": best_match["canonical_name"],
            "minimal_subsystem": best_match["minimal_subsystem"],
            "big_five_upper_bound": best_match["big_five_upper_bound"],
            "reverse_math_rank": best_match["rank"],
            "equivalence_theorem": best_match["equivalence_theorem"],
            "computational_witness_exists": best_match["computational_witness"],
            "recommended_lenses": best_match["recommended_lenses"],
            "prover_strategy": best_match["prover_strategy"],
        }

    # 2. Structural / AST heuristic classifier for arbitrary Lean/math statements
    indicators: list[str] = []
    if any(k in low for k in ("zorn", "ultrafilter", "arbitrary product", "uncountable basis", "banach-tarski")):
        sub, bound, rank = "ZFC", "ZFC_BEYOND_BIG_FIVE", 6
        indicators.append("uncountable_choice_operator")
        lenses = ["L1_CLASSICAL_ZFC", "L4_CATEGORICAL_ALGEBRAIC"]
        strat = "Use full Classical.choice / Zorn's Lemma in Lean Mathlib."
    elif any(k in low for k in ("perfect kernel", "cantor-bendixson", "coanalytic", "hyperjump", "pi1_1", "divisible and reduced")):
        sub, bound, rank = "Pi1_1-CA_0", "Pi1_1-CA_0", 5
        indicators.append("pi1_1_comprehension_signature")
        lenses = ["L3_REVERSE_MATH_PI11CA0", "L1_CLASSICAL_ZFC"]
        strat = "Requires Pi^1_1-CA_0 strength; use classical Mathlib transfinite/descriptive set theory."
    elif any(k in low for k in ("transfinite", "well-order", "wellfounded", "ordinal", "determinacy", "analytic set")):
        sub, bound, rank = "ATR_0", "ATR_0", 4
        indicators.append("transfinite_recursion_signature")
        lenses = ["L3_REVERSE_MATH_ATR0", "L1_CLASSICAL_ZFC"]
        strat = "Use well-founded transfinite recursion (`WellFounded.fix`)."
    elif any(k in low for k in ("subsequence", "supremum", "ssup", "converges", "cauchy", "liminf", "limsup", "turing jump", "maximal ideal")):
        sub, bound, rank = "ACA_0", "ACA_0", 3
        indicators.append("arithmetical_comprehension_or_sequential_limit")
        lenses = ["L3_REVERSE_MATH_ACA0", "L5_NONSTANDARD_HYPERREAL", "L1_CLASSICAL_ZFC"]
        strat = "Sequential limit / supremum requires ACA_0; invoke classical Filter/Tendsto or non-standard transfer."
    elif any(k in low for k in ("compact", "open cover", "subcover", "binary tree", "continuous on [0,1]", "fixed point", "ode", "separable banach")):
        sub, bound, rank = "WKL_0", "WKL_0", 2
        indicators.append("binary_tree_compactness_signature")
        lenses = ["L5_NONSTANDARD_HYPERREAL", "L3_REVERSE_MATH_WKL0", "L1_CLASSICAL_ZFC"]
        strat = "Compactness principle (WKL_0): avoid brute-force computable witness search; use finite subcover or Hyperreal compactness."
    else:
        sub, bound, rank = "RCA_0", "RCA_0", 1
        indicators.append("computable_finitary_or_arithmetic_core")
        lenses = ["L2_CONSTRUCTIVE_IL", "L6_FINITISM_BOUNDED", "L3_REVERSE_MATH_RCA0"]
        strat = "Computable core (RCA_0): target zero-axiom constructive witness (`decide`, `omega`, `ring`, BHK extraction)."

    return {
        "match_method": "structural_indicator_classifier",
        "matched_indicators": indicators,
        "minimal_subsystem": sub,
        "big_five_upper_bound": bound,
        "reverse_math_rank": rank,
        "equivalence_theorem": f"Classified structurally at {sub} strength based on indicators: {indicators}",
        "computational_witness_exists": bool(rank <= 1),
        "recommended_lenses": lenses,
        "prover_strategy": strat,
    }


def solve_reverse_math_and_multilens_reframer(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 4: Simpson Reverse-Math Big-Five Classifier + Exact HyperFrac Non-Standard Transfer Engine."""
    theorem_q = _as_str(params.get("theorem", ""), "theorem", max_len=MAX_FORMULA_LEN, allow_empty=True)
    statement_q = _as_str(params.get("statement", ""), "statement", max_len=MAX_STRING_LEN, allow_empty=True)
    lean_q = _as_str(params.get("lean_source", ""), "lean_source", max_len=MAX_STRING_LEN, allow_empty=True)
    has_expr = "expression" in params and params["expression"] is not None

    combined_q = " ".join(x for x in (theorem_q, statement_q, lean_q) if x.strip()).strip()
    if not combined_q and not has_expr:
        raise ValueError("Provide at least one of 'theorem', 'statement', 'lean_source', or 'expression'")

    rev_math: dict[str, Any] | None = _classify_reverse_math(combined_q) if combined_q else None
    hyper_res: dict[str, Any] | None = _run_hyperreal_analysis(params) if has_expr else None

    # Build 6-Lens Reframing Schedule
    lens_schedule = [
        {"lens": "L1_CLASSICAL_ZFC", "role": "Maximal classical power (LEM/Choice/Zorn)"},
        {"lens": "L2_CONSTRUCTIVE_IL", "role": "BHK / Curry-Howard witness extraction & Kripke check"},
        {"lens": "L3_REVERSE_MATH", "role": "Simpson Big-Five strength calibration (RCA_0..Pi1_1-CA_0)"},
        {"lens": "L4_CATEGORICAL_UNIVALENT", "role": "Representation-invariant transport along equivalences"},
        {"lens": "L5_NONSTANDARD_HYPERREAL", "role": "Exact Levi-Civita HyperFrac infinitesimal calculus + eps-delta transfer"},
        {"lens": "L6_FINITISM_FINITE_MODEL", "role": "Mace4 SAT finite-model falsification & axiom independence"},
    ]

    verified = True
    if hyper_res is not None and not hyper_res.get("verified", False):
        verified = False

    return _finalize_result({
        "ok": True,
        "verified": verified,
        "mode": "reverse_math_and_multilens_reframer",
        "reverse_mathematics": rev_math,
        "hyperreal_transfer": hyper_res,
        "six_lens_matrix": lens_schedule,
    })


# ===========================================================================
# Unified Tool Dispatch, Canonical Demo, Certification & CLI
# ===========================================================================
_MODE_HANDLERS = {
    "audit_axiom_footprint_and_smuggling": solve_audit_axiom_footprint_and_smuggling,
    "constructive_witness_extract_and_check": solve_constructive_witness_extract_and_check,
    "finite_model_axiom_independence": solve_finite_model_axiom_independence,
    "reverse_math_and_multilens_reframer": solve_reverse_math_and_multilens_reframer,
}


def tool_axiom_lens_and_constructive_witness_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct 2-argument fail-closed dispatcher."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Invalid required string argument 'mode'")
        m = mode.strip()
        if m not in _MODE_HANDLERS:
            return _fail(
                f"Unsupported mode '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}",
                mode=m,
                error_code="UNKNOWN_MODE",
            )
        if not isinstance(params, dict):
            return _fail(f"'params' must be a dict, got {type(params).__name__}", mode=m)
        _check_input_nesting(params)
        res = _MODE_HANDLERS[m](params)
        res.setdefault("oracle", ORACLE_NAME)
        res.setdefault("tool_number", TOOL_NUMBER)
        res.setdefault("schema_version", SCHEMA_VERSION)
        return _finalize_result(res)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=str(mode) if isinstance(mode, str) else None)


def dispatch_axiom_lens_and_constructive_witness_oracle(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{mode|action, params}`, flat dict, or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            payload = dict(arguments)
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_nesting(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided")
            chosen_mode = raw_mode
        elif raw_mode is not None:
            chosen_mode = raw_mode
        elif raw_action is not None:
            chosen_mode = raw_action
        else:
            return _fail("Missing required string argument 'mode' (or 'action')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'mode'")
        if len(chosen_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = chosen_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)", mode=mode)
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}", mode=mode)
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_axiom_lens_and_constructive_witness_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #85."""
    return dispatch_axiom_lens_and_constructive_witness_oracle(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(mode, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_axiom_lens_and_constructive_witness_oracle({"mode": arguments, "params": dict(params)})
    return dispatch_axiom_lens_and_constructive_witness_oracle(arguments)


run_axiom_lens_and_constructive_witness_oracle = dispatch_axiom_lens_and_constructive_witness_oracle


def run_canonical_demo() -> dict[str, Any]:
    """Run end-to-end deterministic verification across all 4 modes (zero mocks/stubs)."""
    # Mode 1: Smuggled-structure Zero-Axiom Mirage + eliminable by_contra on Nat
    smuggled_lean = """
    -- Claims 0 custom axioms!
    structure MinimalPhysics where
      carrier : Type
      dot : carrier -> carrier -> carrier
      h_pos : ∀ x, dot x x >= 0
      h_gauss : ∀ x, IsGaussian x
      h_born : ∀ x, BornRule x

    theorem mirage_thm (M : MinimalPhysics) (n : Nat) : n = n := by
      by_contra h
      exact h rfl
    """
    r_m1 = tool_axiom_lens_and_constructive_witness_oracle(
        "audit_axiom_footprint_and_smuggling",
        {"lean_source": smuggled_lean, "advertised_zero_axioms": True},
    )

    # Mode 2a: Constructive BHK witness for `(A & B) -> (B & A)` with concrete execution
    r_m2_ok = tool_axiom_lens_and_constructive_witness_oracle(
        "constructive_witness_extract_and_check",
        {
            "formula": "(A & B) -> (B & A)",
            "logic": "ML",
            "witness_inputs": [{"pair": ["a0", "b0"]}],
        },
    )
    # Mode 2b: LEM fails IL, Kripke countermodel certified, Glivenko `~~(P | ~P)` IL-verified
    r_m2_lem = tool_axiom_lens_and_constructive_witness_oracle(
        "constructive_witness_extract_and_check",
        {"formula": "P | ~P", "logic": "IL", "max_worlds": 3},
    )

    # Mode 3a: Mace4 SAT discovers S_3 (order 6) proving group commutativity independence
    r_m3_s3 = tool_axiom_lens_and_constructive_witness_oracle(
        "finite_model_axiom_independence",
        {"preset": "group_commutativity", "min_domain_size": 2, "max_domain_size": 6},
    )
    # Mode 3b: Mace4 SAT discovers 3-element Heyting chain proving Boolean LEM independence
    r_m3_heyt = tool_axiom_lens_and_constructive_witness_oracle(
        "finite_model_axiom_independence",
        {"preset": "heyting_boolean_lem", "min_domain_size": 2, "max_domain_size": 3},
    )

    # Mode 4: Simpson Reverse Math + Exact HyperFrac derivative & eps-delta transfer
    r_m4_rm = tool_axiom_lens_and_constructive_witness_oracle(
        "reverse_math_and_multilens_reframer",
        {
            "theorem": "Heine-Borel compactness of [0,1]",
            "expression": "(x^3 + 2*x) / (x + 1)",
            "x0": 1,
            "eps_std": "1/100",
        },
    )
    r_m4_rt22 = tool_axiom_lens_and_constructive_witness_oracle(
        "reverse_math_and_multilens_reframer",
        {"theorem": "Ramsey's theorem for pairs RT^2_2"},
    )

    s3_entry = r_m3_s3.get("independence_ablation", [{}])[0]
    heyt_entry = r_m3_heyt.get("independence_ablation", [{}])[0]

    checks = {
        "m1_smuggling_mirage_and_eliminable_by_contra": bool(
            r_m1.get("ok")
            and r_m1["premise_smuggling_audit"]["zero_axiom_mirage_detected"] is True
            and r_m1["premise_smuggling_audit"]["structure_prop_postulate_count"] >= 3
            and r_m1["eliminable_classicality_audit"]["eliminable_count"] >= 1
        ),
        "m2_bhk_witness_swap_verified": bool(
            r_m2_ok.get("ok")
            and r_m2_ok["provability"]["minimal_ML"] is True
            and r_m2_ok["bhk_witness"]["extracted"] is True
            and r_m2_ok["bhk_witness"]["execution"]["evaluated_output"] == "<b0, a0>"
        ),
        "m2_lem_kripke_countermodel_and_glivenko_il": bool(
            r_m2_lem.get("ok")
            and r_m2_lem["provability"]["intuitionistic_IL"] is False
            and r_m2_lem["provability"]["classical_CL"] is True
            and r_m2_lem["kripke_countermodel"]["countermodel_found"] is True
            and r_m2_lem["kripke_countermodel"]["independent_verification"]["certified"] is True
            and r_m2_lem["negative_translations"]["glivenko_double_negation"]["il_verified"] is True
        ),
        "m3_group_commutativity_s3_order6_certified": bool(
            r_m3_s3.get("ok")
            and s3_entry.get("independent") is True
            and s3_entry.get("domain_size") == 6
            and s3_entry.get("independent_verification", {}).get("verified") is True
        ),
        "m3_heyting_boolean_lem_order3_certified": bool(
            r_m3_heyt.get("ok")
            and heyt_entry.get("independent") is True
            and heyt_entry.get("domain_size") == 3
            and heyt_entry.get("independent_verification", {}).get("verified") is True
        ),
        "m4_reverse_math_and_hyperfrac_transfer_certified": bool(
            r_m4_rm.get("ok")
            and r_m4_rm.get("verified") is True
            and r_m4_rm["reverse_mathematics"]["minimal_subsystem"] == "WKL_0"
            and r_m4_rm["hyperreal_transfer"]["exact_derivative"]["exact"] == "7/4"
            and r_m4_rm["hyperreal_transfer"]["standard_eps_delta_transfer"]["certified"] is True
            and r_m4_rt22["reverse_mathematics"]["minimal_subsystem"] == "RT2_2_NON_BIG_FIVE"
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result({
        "ok": all_ok,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "summary": {
            "m1_smuggling_score": r_m1["premise_smuggling_audit"]["smuggling_score"],
            "m1_eliminable_classical": r_m1["eliminable_classicality_audit"]["eliminable_count"],
            "m2_swap_witness": r_m2_ok["bhk_witness"]["normal_lambda_term"],
            "m2_lem_kripke_frame": r_m2_lem["kripke_countermodel"].get("frame_name"),
            "m3_s3_domain_size": s3_entry.get("domain_size"),
            "m3_heyting_domain_size": heyt_entry.get("domain_size"),
            "m4_heine_borel_subsystem": r_m4_rm["reverse_mathematics"]["minimal_subsystem"],
            "m4_exact_derivative": r_m4_rm["hyperreal_transfer"]["exact_derivative"]["exact"],
            "m4_rt22_subsystem": r_m4_rt22["reverse_mathematics"]["minimal_subsystem"],
        },
    })


def certify_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run full canonical verification suite and seal a tamper-evident SHA-256 receipt."""
    demo = run_canonical_demo()
    receipt = _seal_receipt(demo)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 30A Tool #85: Axiom-Footprint & Premise-Smuggling Auditor, Constructive BHK "
            "Witness Extractor + Kripke Countermodel Certifier, Mace4-Style SAT Finite-Model "
            "Axiom Independence Finder & Simpson Reverse-Math / Exact Hyperreal Transfer Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("demo", "schema", "run", "certify", "verify-receipt"),
        default=None,
        help="Subcommand: demo, schema, run, certify, or verify-receipt.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full certification and seal SHA-256 receipt.")
    parser.add_argument("--schema", action="store_true", help="Emit OpenAI function-calling TOOL_SCHEMA as JSON.")
    parser.add_argument("--demo", action="store_true", help="Run end-to-end deterministic verification demo.")
    parser.add_argument("--mode", "--action", dest="mode", type=str, default="", help="Oracle mode name for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of mode parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--verify-receipt", type=str, default="", help="Verify SHA-256 integrity of a receipt JSON file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_axiom_lens_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_axiom_lens_receipt(receipt)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": sum(1 for v in receipt["payload"]["checks"].values() if v),
            "checks_total": len(receipt["payload"]["checks"]),
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --mode for run command"), indent=2))
            return 1
        res = dispatch_axiom_lens_and_constructive_witness_oracle({"mode": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave 30A Tool #85 Axiom-Lens & Constructive-Witness Oracle DEMO] "
                f"SmugScore={s['m1_smuggling_score']} | ElimClass={s['m1_eliminable_classical']} | "
                f"SwapBHK={s['m2_swap_witness']} | LEMKripke={s['m2_lem_kripke_frame']} | "
                f"S3_n={s['m3_s3_domain_size']} | Heyting_n={s['m3_heyting_domain_size']} | "
                f"HB={s['m4_heine_borel_subsystem']} | d/dx={s['m4_exact_derivative']} | "
                f"RT22={s['m4_rt22_subsystem']} | ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ORACLE_NAME",
    "MODULE_NAME",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "AXIOM_LENS_AND_CONSTRUCTIVE_WITNESS_ORACLE_TOOL_SCHEMA",
    "OPENAI_AXIOM_LENS_AND_CONSTRUCTIVE_WITNESS_ORACLE_TOOL_SCHEMA",
    "FINITE_MODEL_PRESETS",
    "REVERSE_MATH_CATALOG",
    "HyperFrac",
    "get_openai_tool_schema",
    "parse_prop_formula",
    "solve_audit_axiom_footprint_and_smuggling",
    "solve_constructive_witness_extract_and_check",
    "solve_finite_model_axiom_independence",
    "solve_reverse_math_and_multilens_reframer",
    "tool_axiom_lens_and_constructive_witness_oracle",
    "dispatch_axiom_lens_and_constructive_witness_oracle",
    "run_axiom_lens_and_constructive_witness_oracle",
    "run_tool",
    "execute_tool",
    "verify_axiom_lens_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
