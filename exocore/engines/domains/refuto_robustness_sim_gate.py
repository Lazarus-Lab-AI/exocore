#!/usr/bin/env python3
"""ExoCore Refuto Lean Semantic-Mutation Auditor, AIMO Problem-Level Robustness
Audit, Mandatory-Simulator Debate Gate & Structance/Lemma/Contamination Engine.

Copyright (c) 2026 Lazarus Lab AI. MIT License.

100% clean-room original code, pure Python 3.13+ stdlib + NumPy ONLY, zero
base-weight mutation (`base_weight_mutation == 0.0`), zero network I/O, and
strict finite RFC-8259 JSON (`allow_nan=False`) with fail-closed validation.

Actions:
  1. `refuto_mutation_vacuity_audit`: Parses Lean 4 definitions/theorems,
     builds the exact dependency graph, generates targeted semantic-weakening
     mutations (collapsing predicates to True/False, invariants to 0, dropping
     conjuncts), detects vacuous/unconstrained theorem suites, and emits
     deterministic SHA-256 vacuity witness certificates.
  2. `aimo_problem_level_robustness_audit`: Disentangles robustness labels into
     accuracy-floor fraction, problem-level ICC/variance vs model-specific
     residuals, fits a pure-NumPy L2-regularized logistic surface-feature null
     baseline on train problems, computes exact unseen-problem ROC-AUC for both
     surface baseline and whitebox probe, and flags `PROBE_NO_VALUE_BEYOND_SURFACE`.
  3. `mandatory_simulator_debate_gate`: Evaluates multi-agent proposals against
     measured physical/simulator observables (L2 RMSE, L-inf max error, cosine
     similarity, Pearson r, reduced chi-square), explicitly refuses ungrounded
     debate-only consensus, and detects debate-overruled-truth events.
  4. `compute_structance_and_lemmas`: Unifies Shannon's Ruler two-regime
     piecewise-linear Structance breakpoint search, MDL intermediate-lemma
     extraction & compression/NLL reduction, and checkpoint loss-drop robust
     median/MAD contamination detection (even with zero n-gram overlap).
  5. `self_cert`: End-to-end non-vacuous deterministic self-certification.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

ENGINE_ID = "refuto_robustness_sim_gate"
_ACTIONS: tuple[str, ...] = (
    "refuto_mutation_vacuity_audit",
    "aimo_problem_level_robustness_audit",
    "mandatory_simulator_debate_gate",
    "compute_structance_and_lemmas",
    "self_cert",
)

_MAX_LEAN_BYTES = 524288
_MAX_RECORDS = 10000
_MAX_CANDIDATES = 256
_MAX_OBS_DIM = 4096

# ---------------------------------------------------------------------------
# Strict Finite JSON & Fail-Closed Validation Helpers
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any, *, max_depth: int = 24, max_nodes: int = 120_000) -> None:
    """Iteratively validate JSON types, finiteness, and bounded depth/size."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    remaining = max_nodes
    while stack:
        item, depth = stack.pop()
        remaining -= 1
        if remaining < 0 or depth > max_depth:
            raise ValueError("Input exceeds size or nesting depth limit")
        kind = type(item)
        if kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN/Inf) rejected fail-closed")
        elif kind is int:
            if abs(item) > (1 << 100):
                raise ValueError("Integer magnitude exceeds safe JSON limit")
        elif kind in (str, bool, type(None)):
            continue
        elif kind is list:
            if len(item) > remaining:
                raise ValueError("List size exceeds safe JSON limit")
            for child in item:
                stack.append((child, depth + 1))
        elif kind is dict:
            if len(item) > remaining:
                raise ValueError("Object size exceeds safe JSON limit")
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("Object keys must be strings")
                stack.append((child, depth + 1))
        else:
            raise ValueError(f"Unsupported non-JSON type: {kind.__name__}")


def _round_finite(val: float, ndigits: int = 6) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError("Computed non-finite float value")
    out = round(fval, ndigits)
    return 0.0 if out == 0.0 else out


def _require_str(val: Any, name: str, *, allow_empty: bool = False) -> str:
    if type(val) is not str:
        raise ValueError(f"'{name}' must be a string")
    if not allow_empty and not val.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    return val


def _require_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if type(val) is not int:
        raise ValueError(f"'{name}' must be an integer")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}")
    return val


def _require_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"'{name}' must be a finite number")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"'{name}' must be finite")
    if min_val is not None and fval < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}")
    return fval


def _require_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"'{name}' must be a boolean")
    return val


def _require_float_list(val: Any, name: str, *, min_len: int = 1, max_len: int = _MAX_OBS_DIM) -> list[float]:
    if not isinstance(val, list) or not (min_len <= len(val) <= max_len):
        raise ValueError(f"'{name}' must be a list of {min_len} to {max_len} finite numbers")
    return [_require_float(x, f"{name}[{i}]") for i, x in enumerate(val)]


# ---------------------------------------------------------------------------
# Action 1: Refuto Lean 4 Semantic-Mutation & Vacuity Auditor
# ---------------------------------------------------------------------------

_LEAN_KEYWORDS: frozenset[str] = frozenset({
    "def", "abbrev", "structure", "theorem", "lemma", "axiom", "inductive", "class",
    "instance", "where", "by", "fun", "let", "in", "match", "with", "if", "then",
    "else", "do", "for", "return", "have", "show", "from", "import", "open", "namespace",
    "end", "section", "variable", "universe", "private", "protected", "noncomputable",
    "partial", "unsafe", "mutual", "Prop", "Type", "Sort", "True", "False", "Nat",
    "Int", "Bool", "Real", "List", "Option", "Fin", "Empty", "PEmpty", "true", "false",
    "rfl", "simp", "dsimp", "rw", "unfold", "delta", "exact", "apply", "intro", "intros",
    "cases", "induction", "constructor", "omega", "linarith", "ring", "decide", "trivial",
    "assumption", "exfalso", "contradiction", "sorry", "admit", "and", "or", "not",
})

_DECL_START_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(def|abbrev|structure|theorem|lemma|axiom)\s+([A-Za-z_][A-Za-z0-9_'.]*)\b"
)

_SORRY_ADMIT_RE = re.compile(r"\b(?:sorry|admit)\b")
_CONTRADICTORY_PREMISE_RE = re.compile(
    r"(?::\s*False\b|\b0\s*=\s*1\b|\b1\s*=\s*0\b|\bTrue\s*=\s*False\b|\bFalse\s*=\s*True\b|"
    r"¬\s*True\b|\bnot\s+True\b|\b([A-Za-z_]\w*)\s*<\s*\1\b)"
)
_EMPTY_DOMAIN_RE = re.compile(
    r"(?:∀|forall)\s*[\(\{]?\s*[A-Za-z_][A-Za-z0-9_\s]*:\s*(?:Empty|PEmpty|False|Fin\s+0)\b|"
    r"(?:∀|forall)\s+[A-Za-z_]\w*\s*∈\s*(?:∅|\(\s*∅|Finset\.empty|Set\.empty)"
)
_TRIVIAL_PROOF_ONLY_RE = re.compile(
    r"^\s*(?:by\s+)?(?:trivial|rfl|assumption|exfalso(?:\s*;\s*exact\s+\w+)?|contradiction|exact\s+\w+)\s*$",
    re.DOTALL,
)


def _strip_lean_comments(source: str) -> str:
    """Strip Lean `--` line comments and nested `/- ... -/` block comments preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(source)
    depth = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        else:
            if ch == "/" and nxt == "-":
                depth = 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "-":
                while i < n and source[i] != "\n":
                    out.append(" ")
                    i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _split_lean_decl_sig_body(kind: str, block_text: str) -> tuple[str, str]:
    """Split a Lean declaration into (signature/statement, body/proof)."""
    if kind == "structure":
        m = re.search(r"\bwhere\b", block_text)
        if m:
            return block_text[: m.start()].strip(), block_text[m.end() :].strip()
        return block_text.strip(), ""
    if kind == "axiom":
        return block_text.strip(), ""
    # Find top-level ':=' outside nested parentheses/brackets
    depth = 0
    i = 0
    n = len(block_text)
    while i < n - 1:
        c = block_text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and c == ":" and block_text[i + 1] == "=":
            return block_text[:i].strip(), block_text[i + 2 :].strip()
        i += 1
    return block_text.strip(), ""


def _parse_lean_declarations(source: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    cleaned = _strip_lean_comments(source)
    lines = cleaned.splitlines()
    blocks: list[tuple[int, str, str, list[str]]] = []
    current: tuple[int, str, str, list[str]] | None = None

    for lineno, ln in enumerate(lines, start=1):
        m = _DECL_START_RE.match(ln)
        if m:
            if current is not None:
                blocks.append(current)
            current = (lineno, m.group(1), m.group(2), [ln])
        elif current is not None:
            # Stop block on top-level namespace/end/import/open directives
            if re.match(r"^(?:import|open|namespace|end|section|variable|universe|#check|#eval)\b", ln):
                blocks.append(current)
                current = None
            else:
                current[3].append(ln)
    if current is not None:
        blocks.append(current)

    definitions: list[dict[str, Any]] = []
    theorems: list[dict[str, Any]] = []
    axioms: set[str] = set()

    for lineno, kind, name, blk_lines in blocks:
        full_text = "\n".join(blk_lines).strip()
        sig, body = _split_lean_decl_sig_body(kind, full_text)
        if kind == "axiom":
            axioms.add(name)
        elif kind in ("def", "abbrev", "structure"):
            definitions.append({
                "name": name,
                "kind": kind,
                "line": lineno,
                "type_sig": sig,
                "body": body,
            })
        elif kind in ("theorem", "lemma"):
            theorems.append({
                "name": name,
                "kind": kind,
                "line": lineno,
                "statement": sig,
                "proof": body,
            })

    return definitions, theorems, axioms


def _lean_identifiers(text: str) -> set[str]:
    return {tok for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", text) if tok not in _LEAN_KEYWORDS}


def _classify_def_and_mutations(defn: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    kind = defn["kind"]
    sig = defn["type_sig"]
    body = defn["body"]
    name_low = defn["name"].lower()

    if kind == "structure":
        muts = [
            {
                "mutation_kind": "weaken_structure_drop_prop_invariants",
                "mutated_body_preview": "structure <carrier_only_without_invariants>",
            }
        ]
        return "structure", muts

    is_prop = bool(
        re.search(r":\s*Prop\b|→\s*Prop\b|->\s*Prop\b", sig)
        or re.search(r"(?:∀|∃|↔|∧|∨|¬)", body)
    )
    is_bool = bool(re.search(r":\s*Bool\b|→\s*Bool\b|->\s*Bool\b", sig))
    is_numeric = bool(
        re.search(r":\s*(?:Nat|Int|Real|ℕ|ℤ|ℝ|ENat|Float|Rat|ℚ)\b|→\s*(?:Nat|Int|Real|ℕ|ℤ|ℝ)\b", sig)
        or any(tok in name_low for tok in ("degen", "rank", "deg", "count", "card", "norm", "size", "dim", "val", "dist", "bound"))
    )

    muts: list[dict[str, str]] = []
    if is_prop:
        muts.append({"mutation_kind": "collapse_prop_to_true", "mutated_body_preview": "True"})
        muts.append({"mutation_kind": "collapse_prop_to_false", "mutated_body_preview": "False"})
        if "∧" in body or re.search(r"\bAnd\b", body):
            parts = re.split(r"∧", body, maxsplit=1)
            muts.append({
                "mutation_kind": "drop_conjunct",
                "mutated_body_preview": parts[0].strip() if parts[0].strip() else "True",
            })
        return "predicate", muts

    if is_bool:
        muts.append({"mutation_kind": "collapse_bool_to_true", "mutated_body_preview": "true"})
        muts.append({"mutation_kind": "collapse_bool_to_false", "mutated_body_preview": "false"})
        return "boolean", muts

    if is_numeric:
        muts.append({"mutation_kind": "collapse_invariant_to_zero", "mutated_body_preview": "0"})
        muts.append({"mutation_kind": "collapse_invariant_to_const_one", "mutated_body_preview": "1"})
        return "numeric_invariant", muts

    muts.append({"mutation_kind": "collapse_to_trivial_const", "mutated_body_preview": "default"})
    return "general_term", muts


def _extract_statement_conclusion(statement: str) -> tuple[str, str]:
    """Split a Lean theorem statement into (hypotheses_text, conclusion_text)."""
    # Strip leading `theorem name ... :` header to isolate the proposition
    # Find the top-level ':' separating binders from the theorem type
    m = re.match(r"^\s*(?:(?:private|protected)\s+)?(?:theorem|lemma)\s+[A-Za-z_][A-Za-z0-9_'.]*\s*", statement)
    rest = statement[m.end() :] if m else statement

    depth = 0
    colon_pos = -1
    for idx, ch in enumerate(rest):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":":
            colon_pos = idx
            break
    if colon_pos >= 0:
        binders = rest[:colon_pos].strip()
        prop_type = rest[colon_pos + 1 :].strip()
    else:
        binders = ""
        prop_type = rest.strip()

    # Split implication chain `A → B → C` at top level
    arrows: list[int] = []
    depth = 0
    i = 0
    while i < len(prop_type):
        ch = prop_type[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch == "→":
                arrows.append(i)
            elif ch == "-" and i + 1 < len(prop_type) and prop_type[i + 1] == ">":
                arrows.append(i)
                i += 1
        i += 1

    if arrows:
        last_arr = arrows[-1]
        step = 2 if prop_type[last_arr : last_arr + 2] == "->" else 1
        hyps = (binders + " " + prop_type[:last_arr]).strip()
        concl = prop_type[last_arr + step :].strip()
        return hyps, concl
    return binders, prop_type


def _analyze_theorem_vacuity(thm: dict[str, Any], axioms: set[str], def_names: set[str]) -> dict[str, Any]:
    stmt = thm["statement"]
    proof = thm["proof"]
    hyps, concl = _extract_statement_conclusion(stmt)

    stmt_refs = _lean_identifiers(stmt) & def_names
    proof_refs = _lean_identifiers(proof) & def_names
    flags: list[str] = []

    if _SORRY_ADMIT_RE.search(proof) or not proof.strip():
        flags.append("USES_SORRY_OR_ADMIT")
    used_axioms = sorted(_lean_identifiers(proof) & axioms)
    if used_axioms:
        flags.append("DEPENDS_ON_UNPROVEN_AXIOM")
    if _CONTRADICTORY_PREMISE_RE.search(stmt):
        flags.append("CONTRADICTORY_PREMISE")
    if _EMPTY_DOMAIN_RE.search(stmt):
        flags.append("EMPTY_DOMAIN_QUANTIFICATION")
    if re.match(r"^\s*True\s*$", concl) or re.match(r"^\s*([A-Za-z_]\w*)\s*=\s*\1\s*$", concl):
        flags.append("TAUTOLOGICAL_CONCLUSION")
    if stmt_refs and not proof_refs and _TRIVIAL_PROOF_ONLY_RE.match(proof):
        flags.append("OPAQUE_UNFOLDED_BODY_NEVER_USED")

    # Detect explicit unfolding/rewriting of definitions inside the proof
    unfolded_defs: set[str] = set()
    for dname in def_names:
        if re.search(rf"\b(?:unfold|dsimp|simp|rw|delta)\b[^\n;]*\b{re.escape(dname)}\b", proof):
            unfolded_defs.add(dname)
        elif dname in proof_refs:
            unfolded_defs.add(dname)

    return {
        "name": thm["name"],
        "line": thm.get("line", 0),
        "statement_refs": sorted(stmt_refs),
        "proof_refs": sorted(proof_refs),
        "unfolded_defs": sorted(unfolded_defs),
        "hypotheses_refs": sorted(_lean_identifiers(hyps) & def_names),
        "conclusion_refs": sorted(_lean_identifiers(concl) & def_names),
        "hypotheses_text": hyps,
        "conclusion_text": concl,
        "vacuity_flags": flags,
        "is_vacuous": len(flags) > 0,
    }


def _theorem_kills_mutation(
    def_name: str,
    mutation_kind: str,
    thm_info: dict[str, Any],
    transitive_refs: set[str],
    proof_text: str,
) -> tuple[bool, str]:
    """Return (killed, reason): True if theorem genuinely constrains def against this mutation."""
    if def_name not in transitive_refs:
        return False, "theorem_independent_of_def"

    if thm_info["is_vacuous"]:
        return False, f"vacuous_theorem({','.join(thm_info['vacuity_flags'])})"

    # Does the proof actually unfold/inspect the definition (or use a decision tactic that unfolds)?
    uses_body = (
        def_name in thm_info["unfolded_defs"]
        or bool(re.search(r"\b(?:decide|norm_num|simp|omega|linarith|ring)\b", proof_text))
    )
    if not uses_body:
        return False, "proof_never_unfolds_definition_body"

    concl = thm_info["conclusion_text"]
    in_hyp = def_name in thm_info["hypotheses_refs"]
    in_concl = def_name in thm_info["conclusion_refs"]
    esc = re.escape(def_name)

    if mutation_kind == "collapse_invariant_to_zero":
        # Check whether conclusion only asserts an upper bound `def ... ≤ X` or `0 ≤ def ...`
        # which collapsing to constant `0` STILL vacuously satisfies!
        only_upper_bound = bool(
            re.search(rf"\b{esc}\b[^≤<=≥>]*\s*(?:≤|<=|<)\s*", concl)
            or re.search(rf"\b0\s*(?:≤|<=)\s*[^≤<=]*\b{esc}\b", concl)
        )
        has_nonzero_lower_or_eq = bool(
            re.search(rf"\b{esc}\b[^=]*=\s*[1-9]\d*", concl)
            or re.search(rf"[1-9]\d*\s*=\s*[^=]*\b{esc}\b", concl)
            or re.search(rf"\b{esc}\b[^≥>]*\s*(?:≥|>=|>)\s*[1-9]\d*", concl)
            or re.search(rf"\b{esc}\b[^≥>]*\s*>\s*0\b", concl)
            or re.search(rf"\b0\s*<\s*[^<]*\b{esc}\b", concl)
            or re.search(rf"\b{esc}\b[^≠]*≠\s*0\b", concl)
        )
        if only_upper_bound and not has_nonzero_lower_or_eq:
            return False, "upper_bound_satisfied_vacuously_by_zero"
        if not in_concl and in_hyp:
            return False, "numeric_def_only_in_hypothesis"
        if has_nonzero_lower_or_eq or (def_name in thm_info["unfolded_defs"] and "=" in concl):
            return True, "killed_by_nonzero_equality_or_lower_bound"
        return False, "no_positive_lower_bound_or_exact_equality"

    if mutation_kind == "collapse_invariant_to_const_one":
        has_non_one_constraint = bool(
            re.search(rf"\b{esc}\b[^=]*=\s*(?:0|[2-9]\d*)", concl)
            or re.search(rf"\b{esc}\b[^≥>]*\s*(?:≥|>=|>)\s*[2-9]\d*", concl)
            or (def_name in thm_info["unfolded_defs"] and "=" in concl)
        )
        if has_non_one_constraint:
            return True, "killed_by_non_unit_constraint"
        return False, "not_distinguished_from_constant_one"

    if mutation_kind == "collapse_prop_to_false":
        # Collapsing a predicate P to False is ONLY killed by a theorem asserting P positively
        # (inhabitation / positive instance) or ↔ equivalence.
        if in_concl and not in_hyp:
            return True, "killed_by_positive_inhabitation_theorem"
        if "↔" in concl or "<->" in concl:
            return True, "killed_by_iff_characterization"
        return False, "unsatisfiable_predicate_survives_implication_vacuously"

    if mutation_kind == "collapse_prop_to_true":
        # Collapsing P to True is killed by a theorem that uses P negatively to derive a nontrivial conclusion
        # OR proves ¬ P x for a counterexample!
        if re.search(rf"(?:¬|not\s+)\s*\(?\s*\b{esc}\b", concl):
            return True, "killed_by_negative_counterexample_theorem"
        if in_hyp and not in_concl:
            return True, "killed_by_elimination_theorem"
        if "↔" in concl or "<->" in concl:
            return True, "killed_by_iff_characterization"
        return False, "tautological_predicate_survives_positive_only_usage"

    if mutation_kind == "drop_conjunct":
        if def_name in thm_info["unfolded_defs"] and (in_hyp or "↔" in concl or "<->" in concl):
            return True, "killed_by_conjunct_elimination_in_proof"
        return False, "dropped_conjunct_unused_by_theorem"

    if mutation_kind in ("collapse_bool_to_true", "collapse_bool_to_false"):
        target_false = mutation_kind.endswith("_true")
        expects_other = bool(
            re.search(rf"\b{esc}\b[^=]*=\s*{'false' if target_false else 'true'}\b", concl)
        )
        if expects_other:
            return True, "killed_by_opposing_boolean_witness"
        return False, "boolean_collapse_not_refuted_by_witness"

    if def_name in thm_info["unfolded_defs"]:
        return True, "killed_by_unfolded_proof_obligation"
    return False, "unconstrained_by_theorem"


def _refuto_mutation_vacuity_audit(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"lean_source", "definitions", "theorems"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for refuto_mutation_vacuity_audit: {sorted(unknown)}")

    has_source = "lean_source" in params and params["lean_source"] is not None
    has_struct = ("definitions" in params and params["definitions"] is not None) or (
        "theorems" in params and params["theorems"] is not None
    )
    if not has_source and not has_struct:
        raise ValueError("Provide either 'lean_source' or structured 'definitions' and 'theorems'")

    definitions: list[dict[str, Any]] = []
    theorems: list[dict[str, Any]] = []
    axioms: set[str] = set()

    if has_source:
        src = _require_str(params["lean_source"], "lean_source")
        if len(src.encode("utf-8")) > _MAX_LEAN_BYTES:
            raise ValueError(f"'lean_source' exceeds {_MAX_LEAN_BYTES} byte limit")
        p_defs, p_thms, p_axioms = _parse_lean_declarations(src)
        definitions.extend(p_defs)
        theorems.extend(p_thms)
        axioms.update(p_axioms)

    if has_struct:
        raw_defs = params.get("definitions", [])
        raw_thms = params.get("theorems", [])
        if not isinstance(raw_defs, list) or not isinstance(raw_thms, list):
            raise ValueError("'definitions' and 'theorems' must be lists")
        for idx, d in enumerate(raw_defs):
            if not isinstance(d, dict):
                raise ValueError(f"definitions[{idx}] must be an object")
            definitions.append({
                "name": _require_str(d.get("name"), f"definitions[{idx}].name"),
                "kind": _require_str(d.get("kind", "def"), f"definitions[{idx}].kind"),
                "line": _require_int(d.get("line", idx + 1), f"definitions[{idx}].line", min_val=0),
                "type_sig": _require_str(d.get("type_sig", ""), f"definitions[{idx}].type_sig", allow_empty=True),
                "body": _require_str(d.get("body", ""), f"definitions[{idx}].body", allow_empty=True),
            })
        for idx, t in enumerate(raw_thms):
            if not isinstance(t, dict):
                raise ValueError(f"theorems[{idx}] must be an object")
            theorems.append({
                "name": _require_str(t.get("name"), f"theorems[{idx}].name"),
                "kind": _require_str(t.get("kind", "theorem"), f"theorems[{idx}].kind"),
                "line": _require_int(t.get("line", idx + 1), f"theorems[{idx}].line", min_val=0),
                "statement": _require_str(t.get("statement", ""), f"theorems[{idx}].statement", allow_empty=True),
                "proof": _require_str(t.get("proof", ""), f"theorems[{idx}].proof", allow_empty=True),
            })

    if not definitions and not theorems:
        raise ValueError("No Lean definitions or theorems found to audit")

    def_names = {d["name"] for d in definitions}

    # Build exact dependency graph (def -> def, thm -> def + transitive closure)
    def_deps: dict[str, set[str]] = {}
    for d in definitions:
        refs = (_lean_identifiers(d["type_sig"]) | _lean_identifiers(d["body"])) & def_names
        refs.discard(d["name"])
        def_deps[d["name"]] = refs

    def _transitive_defs(seeds: set[str]) -> set[str]:
        visited = set(seeds)
        stack = list(seeds)
        while stack:
            cur = stack.pop()
            for nb in def_deps.get(cur, set()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        return visited

    thm_infos: list[dict[str, Any]] = []
    thm_trans_refs: dict[str, set[str]] = {}
    thm_proof_map: dict[str, str] = {}
    for t in theorems:
        info = _analyze_theorem_vacuity(t, axioms, def_names)
        thm_infos.append(info)
        direct = set(info["statement_refs"]) | set(info["proof_refs"])
        thm_trans_refs[t["name"]] = _transitive_defs(direct)
        thm_proof_map[t["name"]] = t["proof"]

    # Generate semantic-weakening mutations and evaluate counterexample sensitivity
    certificates: list[dict[str, Any]] = []
    total_mutations = 0
    surviving_mutations_total = 0

    for d in definitions:
        dname = d["name"]
        sem_class, mutations = _classify_def_and_mutations(d)
        def_surviving = 0
        for mut in mutations:
            total_mutations += 1
            mkind = mut["mutation_kind"]
            unaffected: list[str] = []
            constraining: list[str] = []
            reasons: dict[str, str] = {}
            for ti in thm_infos:
                tname = ti["name"]
                killed, reason = _theorem_kills_mutation(
                    dname, mkind, ti, thm_trans_refs[tname], thm_proof_map[tname]
                )
                reasons[tname] = reason
                if killed:
                    constraining.append(tname)
                else:
                    unaffected.append(tname)

            mutation_survived = len(constraining) == 0
            if mutation_survived:
                def_surviving += 1
                surviving_mutations_total += 1

            cert_body: dict[str, Any] = {
                "mutated_def": dname,
                "semantic_class": sem_class,
                "mutation_kind": mkind,
                "mutated_body_preview": mut["mutated_body_preview"],
                "unaffected_theorems": unaffected,
                "constraining_theorems": constraining,
                "theorem_reasons": reasons,
                "mutation_survived_suite": mutation_survived,
            }
            cert_body["certificate_sha256"] = _sha256(cert_body)
            certificates.append(cert_body)

        # Attach per-def unconstrained ratio back onto its certificates
        def_ratio = def_surviving / float(max(1, len(mutations)))
        for c in certificates[-len(mutations) :]:
            c["unconstrained_ratio"] = _round_finite(def_ratio, 6)
            c["defect_detected"] = bool(c["mutation_survived_suite"])

    vacuous_theorems = [ti["name"] for ti in thm_infos if ti["is_vacuous"]]
    overall_unconstrained = (
        surviving_mutations_total / float(total_mutations) if total_mutations > 0 else 0.0
    )
    defect_detected = bool(surviving_mutations_total > 0 or len(vacuous_theorems) > 0)

    report: dict[str, Any] = {
        "verdict": "VACUITY_DEFECT_DETECTED" if defect_detected else "SEMANTICALLY_CONSTRAINED",
        "defect_detected": defect_detected,
        "definitions_audited": len(definitions),
        "theorems_audited": len(theorems),
        "axioms_declared": sorted(axioms),
        "vacuous_theorems": vacuous_theorems,
        "total_mutations_evaluated": total_mutations,
        "surviving_mutations_count": surviving_mutations_total,
        "unconstrained_ratio": _round_finite(overall_unconstrained, 6),
        "dependency_graph": {
            "def_to_defs": {k: sorted(v) for k, v in sorted(def_deps.items())},
            "theorem_to_defs_transitive": {k: sorted(v) for k, v in sorted(thm_trans_refs.items())},
        },
        "theorem_vacuity_reports": [
            {
                "name": ti["name"],
                "line": ti["line"],
                "statement_refs": ti["statement_refs"],
                "unfolded_defs": ti["unfolded_defs"],
                "vacuity_flags": ti["vacuity_flags"],
                "is_vacuous": ti["is_vacuous"],
            }
            for ti in thm_infos
        ],
        "mutation_certificates": certificates,
    }
    report["audit_sha256"] = _sha256(report)
    return report


# ---------------------------------------------------------------------------
# Action 2: AIMO Problem-Level Perturbation Robustness Audit
# ---------------------------------------------------------------------------


def _exact_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC in pure NumPy."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        raise ValueError("ROC-AUC requires both positive and negative outcomes in evaluation split")

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    n = s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - 0.5 * n1 * (n1 + 1)) / float(n1 * n0)
    return max(0.0, min(1.0, auc))


def _fit_l2_logistic_irls(x_train: np.ndarray, y_train: np.ndarray, l2_reg: float = 1.0) -> np.ndarray:
    """Exact damped Newton-Raphson / IRLS L2-regularized logistic regression (intercept unpenalized)."""
    n, d = x_train.shape
    x_aug = np.hstack([np.ones((n, 1), dtype=np.float64), x_train])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg_diag = np.full(d + 1, l2_reg, dtype=np.float64)
    reg_diag[0] = 0.0

    def _loss(th: np.ndarray) -> float:
        z = np.clip(x_aug @ th, -35.0, 35.0)
        ll = float(np.mean(np.logaddexp(0.0, z) - y_train * z))
        pen = 0.5 * float(np.sum(reg_diag * th * th)) / float(n)
        return ll + pen

    cur_loss = _loss(theta)
    for _ in range(35):
        z = np.clip(x_aug @ theta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (x_aug.T @ (p - y_train)) / float(n) + (reg_diag * theta) / float(n)
        if float(np.linalg.norm(grad, ord=np.inf)) < 1e-9:
            break
        w = np.maximum(p * (1.0 - p), 1e-8)
        hess = (x_aug.T * w) @ x_aug / float(n) + np.diag(reg_diag / float(n) + 1e-8)
        try:
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(hess, grad, rcond=None)[0]

        alpha = 1.0
        for _ in range(12):
            cand = theta + alpha * step
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                break
            alpha *= 0.5
        if float(np.linalg.norm(alpha * step)) < 1e-10:
            break
    return theta


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, bool]:
    if a.size < 2 or b.size < 2 or a.size != b.size:
        return 0.0, False
    da = a - float(np.mean(a))
    db = b - float(np.mean(b))
    na = float(np.linalg.norm(da))
    nb = float(np.linalg.norm(db))
    if na <= 1e-15 or nb <= 1e-15:
        if na <= 1e-15 and nb <= 1e-15 and float(np.max(np.abs(a - b))) <= 1e-12:
            return 1.0, False
        return 0.0, False
    r = float(np.dot(da, db) / (na * nb))
    return max(-1.0, min(1.0, r)), True


def _problem_level_variance_stats(records: list[dict[str, Any]], y_vals: np.ndarray) -> dict[str, Any]:
    by_problem: dict[str, list[int]] = defaultdict(list)
    by_model: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_problem[rec["problem_id"]].append(idx)
        by_model[rec["model_id"]].append(idx)

    n = y_vals.size
    g_count = len(by_problem)
    grand_mean = float(np.mean(y_vals))
    sst = float(np.sum((y_vals - grand_mean) ** 2))

    ssb = 0.0
    ssw = 0.0
    sum_ng_sq = 0.0
    prob_pred = np.empty(n, dtype=np.float64)
    pairwise_agree = 0
    pairwise_total = 0

    for idxs in by_problem.values():
        arr = y_vals[idxs]
        ng = arr.size
        pmean = float(np.mean(arr))
        ssb += ng * (pmean - grand_mean) ** 2
        ssw += float(np.sum((arr - pmean) ** 2))
        sum_ng_sq += float(ng * ng)
        prob_pred[idxs] = pmean
        if ng >= 2:
            k1 = int(np.sum(arr == 1))
            k0 = ng - k1
            pairwise_agree += (k1 * (k1 - 1) // 2) + (k0 * (k0 - 1) // 2)
            pairwise_total += ng * (ng - 1) // 2

    if g_count > 1 and n > g_count:
        msb = ssb / float(g_count - 1)
        msw = ssw / float(n - g_count)
        n0 = (n - sum_ng_sq / float(n)) / float(g_count - 1)
        sigma_b_sq = max(0.0, (msb - msw) / max(n0, 1e-12))
        sigma_w_sq = max(0.0, msw)
        icc = sigma_b_sq / (sigma_b_sq + sigma_w_sq) if (sigma_b_sq + sigma_w_sq) > 1e-15 else 0.0
    else:
        sigma_b_sq = 0.0
        sigma_w_sq = 0.0
        icc = 0.0

    # Residual after problem mean -> attribute to model-specific main effect vs interaction residual
    resid_after_prob = y_vals - prob_pred
    model_effect_pred = np.empty(n, dtype=np.float64)
    for idxs in by_model.values():
        model_effect_pred[idxs] = float(np.mean(resid_after_prob[idxs]))
    resid_final = resid_after_prob - model_effect_pred

    if sst > 1e-15:
        prob_share = max(0.0, min(1.0, ssb / sst))
        model_share = max(0.0, min(1.0, float(np.sum(model_effect_pred ** 2)) / sst))
        interaction_share = max(0.0, min(1.0, float(np.sum(resid_final ** 2)) / sst))
    else:
        prob_share = 0.0
        model_share = 0.0
        interaction_share = 0.0

    agree_rate = (pairwise_agree / float(pairwise_total)) if pairwise_total > 0 else 1.0

    return {
        "unique_problems": g_count,
        "unique_models": len(by_model),
        "problem_icc": _round_finite(icc, 6),
        "between_problem_variance": _round_finite(sigma_b_sq, 6),
        "within_problem_variance": _round_finite(sigma_w_sq, 6),
        "problem_variance_share": _round_finite(prob_share, 6),
        "model_specific_residual_share": _round_finite(model_share, 6),
        "interaction_residual_share": _round_finite(interaction_share, 6),
        "pairwise_model_agreement_rate": _round_finite(agree_rate, 6),
    }


def _aimo_problem_level_robustness_audit(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"records", "l2_reg", "delta_auc_threshold", "min_probe_auc"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for aimo_problem_level_robustness_audit: {sorted(unknown)}")

    raw_recs = params.get("records")
    if not isinstance(raw_recs, list) or not (4 <= len(raw_recs) <= _MAX_RECORDS):
        raise ValueError(f"'records' must be a list of 4 to {_MAX_RECORDS} observation objects")

    l2_reg = _require_float(params.get("l2_reg", 1.0), "l2_reg", min_val=1e-6, max_val=1e4)
    delta_thresh = _require_float(params.get("delta_auc_threshold", 0.02), "delta_auc_threshold", min_val=0.0, max_val=0.5)
    min_probe_auc = _require_float(params.get("min_probe_auc", 0.55), "min_probe_auc", min_val=0.5, max_val=1.0)

    req_keys = {
        "problem_id",
        "model_id",
        "prompt_len",
        "padding_chars",
        "base_correct",
        "perturbed_correct",
        "probe_score",
        "split",
    }

    parsed: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_recs):
        if not isinstance(rec, dict):
            raise ValueError(f"records[{idx}] must be an object")
        if set(rec) != req_keys:
            raise ValueError(f"records[{idx}] must have exact keys {sorted(req_keys)}")
        split = _require_str(rec["split"], f"records[{idx}].split").lower()
        if split not in ("train", "unseen"):
            raise ValueError(f"records[{idx}].split must be 'train' or 'unseen'")
        parsed.append({
            "problem_id": _require_str(rec["problem_id"], f"records[{idx}].problem_id"),
            "model_id": _require_str(rec["model_id"], f"records[{idx}].model_id"),
            "prompt_len": _require_float(rec["prompt_len"], f"records[{idx}].prompt_len", min_val=0.0),
            "padding_chars": _require_float(rec["padding_chars"], f"records[{idx}].padding_chars", min_val=0.0),
            "base_correct": _require_bool(rec["base_correct"], f"records[{idx}].base_correct"),
            "perturbed_correct": _require_bool(rec["perturbed_correct"], f"records[{idx}].perturbed_correct"),
            "probe_score": _require_float(rec["probe_score"], f"records[{idx}].probe_score"),
            "split": split,
        })

    train_recs = [r for r in parsed if r["split"] == "train"]
    unseen_recs = [r for r in parsed if r["split"] == "unseen"]
    if len(train_recs) < 2 or len(unseen_recs) < 2:
        raise ValueError("Both 'train' and 'unseen' splits require at least 2 records")

    train_pids = {r["problem_id"] for r in train_recs}
    unseen_pids = {r["problem_id"] for r in unseen_recs}
    leaked_pids = sorted(train_pids & unseen_pids)

    # Disentangle robustness labels
    n_total = len(parsed)
    robust_count = sum(1 for r in parsed if r["base_correct"] and r["perturbed_correct"])
    fragile_count = sum(1 for r in parsed if r["base_correct"] and not r["perturbed_correct"])
    acc_floor_count = sum(1 for r in parsed if not r["base_correct"])
    flipped_pos_count = sum(1 for r in parsed if (not r["base_correct"]) and r["perturbed_correct"])
    base_correct_total = robust_count + fragile_count

    y_all = np.array([1 if (r["base_correct"] and r["perturbed_correct"]) else 0 for r in parsed], dtype=np.int64)
    variance_decomp = _problem_level_variance_stats(parsed, y_all)

    # Build surface features: [prompt_len, padding_chars, log1p(prompt_len), log1p(padding_chars)]
    def _surface_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [
                [
                    r["prompt_len"],
                    r["padding_chars"],
                    math.log1p(r["prompt_len"]),
                    math.log1p(r["padding_chars"]),
                ]
                for r in rows
            ],
            dtype=np.float64,
        )

    x_tr_raw = _surface_matrix(train_recs)
    x_un_raw = _surface_matrix(unseen_recs)
    mu = np.mean(x_tr_raw, axis=0)
    sd = np.std(x_tr_raw, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    x_tr = (x_tr_raw - mu) / sd
    x_un = (x_un_raw - mu) / sd

    y_tr = np.array([1 if (r["base_correct"] and r["perturbed_correct"]) else 0 for r in train_recs], dtype=np.int64)
    y_un = np.array([1 if (r["base_correct"] and r["perturbed_correct"]) else 0 for r in unseen_recs], dtype=np.int64)
    probe_tr = np.array([r["probe_score"] for r in train_recs], dtype=np.float64)
    probe_un = np.array([r["probe_score"] for r in unseen_recs], dtype=np.float64)

    if len(set(y_tr.tolist())) < 2:
        raise ValueError("Train split must contain both robust (1) and non-robust (0) labels")

    theta = _fit_l2_logistic_irls(x_tr, y_tr.astype(np.float64), l2_reg=l2_reg)
    logits_tr = np.hstack([np.ones((x_tr.shape[0], 1)), x_tr]) @ theta
    logits_un = np.hstack([np.ones((x_un.shape[0], 1)), x_un]) @ theta
    surface_probs_tr = 1.0 / (1.0 + np.exp(-np.clip(logits_tr, -35.0, 35.0)))
    surface_probs_un = 1.0 / (1.0 + np.exp(-np.clip(logits_un, -35.0, 35.0)))

    surface_auc_unseen = _exact_roc_auc(y_un, surface_probs_un)
    probe_auc_unseen = _exact_roc_auc(y_un, probe_un)
    surface_auc_train = _exact_roc_auc(y_tr, surface_probs_tr)
    probe_auc_train = _exact_roc_auc(y_tr, probe_tr)
    delta_auc = probe_auc_unseen - surface_auc_unseen

    # Conditional ROC-AUC restricted to base_correct == True on unseen split (removing accuracy-floor confounding)
    un_bc_mask = np.array([r["base_correct"] for r in unseen_recs], dtype=bool)
    cond_metrics: dict[str, Any]
    if int(np.sum(un_bc_mask)) >= 2 and len(set(y_un[un_bc_mask].tolist())) == 2:
        cond_surf_auc = _exact_roc_auc(y_un[un_bc_mask], surface_probs_un[un_bc_mask])
        cond_probe_auc = _exact_roc_auc(y_un[un_bc_mask], probe_un[un_bc_mask])
        cond_metrics = {
            "evaluatable": True,
            "unseen_base_correct_count": int(np.sum(un_bc_mask)),
            "surface_auc_conditional": _round_finite(cond_surf_auc, 6),
            "probe_auc_conditional": _round_finite(cond_probe_auc, 6),
            "delta_auc_conditional": _round_finite(cond_probe_auc - cond_surf_auc, 6),
        }
    else:
        cond_metrics = {
            "evaluatable": False,
            "unseen_base_correct_count": int(np.sum(un_bc_mask)),
            "surface_auc_conditional": None,
            "probe_auc_conditional": None,
            "delta_auc_conditional": None,
        }

    surf_probe_r, _ = _pearson_corr(probe_un, logits_un)

    if delta_auc <= delta_thresh or probe_auc_unseen <= min_probe_auc:
        verdict = "PROBE_NO_VALUE_BEYOND_SURFACE"
    else:
        verdict = "PROBE_ADDS_GENUINE_SIGNAL"

    return {
        "verdict": verdict,
        "split_integrity": {
            "train_records": len(train_recs),
            "unseen_records": len(unseen_recs),
            "train_problems": len(train_pids),
            "unseen_problems": len(unseen_pids),
            "problem_split_leakage_detected": len(leaked_pids) > 0,
            "leaked_problem_ids": leaked_pids,
        },
        "label_disentanglement": {
            "total_records": n_total,
            "robust_count": robust_count,
            "fragile_count": fragile_count,
            "accuracy_floor_count": acc_floor_count,
            "flipped_positive_count": flipped_pos_count,
            "accuracy_floor_fraction": _round_finite(acc_floor_count / float(n_total), 6),
            "robust_fraction_overall": _round_finite(robust_count / float(n_total), 6),
            "fragile_fraction_overall": _round_finite(fragile_count / float(n_total), 6),
            "conditional_robust_rate_given_base_correct": _round_finite(
                robust_count / float(base_correct_total) if base_correct_total > 0 else 0.0, 6
            ),
        },
        "variance_decomposition": variance_decomp,
        "unseen_evaluation": {
            "surface_auc": _round_finite(surface_auc_unseen, 6),
            "probe_auc": _round_finite(probe_auc_unseen, 6),
            "delta_auc": _round_finite(delta_auc, 6),
            "surface_auc_train": _round_finite(surface_auc_train, 6),
            "probe_auc_train": _round_finite(probe_auc_train, 6),
            "probe_surface_logit_correlation": _round_finite(surf_probe_r, 6),
            "delta_auc_threshold": _round_finite(delta_thresh, 6),
            "min_probe_auc": _round_finite(min_probe_auc, 6),
        },
        "conditional_base_correct_evaluation": cond_metrics,
        "surface_baseline_weights": {
            "intercept": _round_finite(float(theta[0]), 6),
            "prompt_len_std": _round_finite(float(theta[1]), 6),
            "padding_chars_std": _round_finite(float(theta[2]), 6),
            "log_prompt_len_std": _round_finite(float(theta[3]), 6),
            "log_padding_chars_std": _round_finite(float(theta[4]), 6),
        },
    }


# ---------------------------------------------------------------------------
# Action 3: Mandatory-Simulator Multi-Agent Debate Gate
# ---------------------------------------------------------------------------


def _mandatory_simulator_debate_gate(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "candidates",
        "measured_observables",
        "tolerance",
        "max_error_tolerance",
        "measurement_sigmas",
    }
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for mandatory_simulator_debate_gate: {sorted(unknown)}")

    raw_cands = params.get("candidates")
    if not isinstance(raw_cands, list) or not (1 <= len(raw_cands) <= _MAX_CANDIDATES):
        raise ValueError(f"'candidates' must be a list of 1 to {_MAX_CANDIDATES} candidate objects")

    tolerance = _require_float(params.get("tolerance"), "tolerance", min_val=1e-12, max_val=1e9)
    max_err_tol: float | None = None
    if "max_error_tolerance" in params and params["max_error_tolerance"] is not None:
        max_err_tol = _require_float(params["max_error_tolerance"], "max_error_tolerance", min_val=1e-12, max_val=1e9)

    parsed_cands: list[dict[str, Any]] = []
    seen_agents: set[str] = set()
    req_cand_keys = {"agent_id", "proposal", "debate_votes", "predicted_observables"}
    for idx, c in enumerate(raw_cands):
        if not isinstance(c, dict):
            raise ValueError(f"candidates[{idx}] must be an object")
        if set(c) != req_cand_keys:
            raise ValueError(f"candidates[{idx}] must have exact keys {sorted(req_cand_keys)}")
        aid = _require_str(c["agent_id"], f"candidates[{idx}].agent_id")
        if aid in seen_agents:
            raise ValueError(f"Duplicate candidate agent_id: {aid!r}")
        seen_agents.add(aid)
        prop = c["proposal"]
        if type(prop) is str:
            if not prop.strip():
                raise ValueError(f"candidates[{aid}].proposal must be non-empty")
        elif not isinstance(prop, dict) or not prop:
            raise ValueError(f"candidates[{aid}].proposal must be a non-empty string or object")
        votes = _require_int(c["debate_votes"], f"candidates[{aid}].debate_votes", min_val=0, max_val=1_000_000)
        preds = _require_float_list(c["predicted_observables"], f"candidates[{aid}].predicted_observables")
        parsed_cands.append({
            "agent_id": aid,
            "proposal": prop,
            "debate_votes": votes,
            "predicted_observables": preds,
        })

    # Identify debate majority leader (deterministic tie-break by agent_id)
    total_votes = sum(c["debate_votes"] for c in parsed_cands)
    debate_leader = sorted(parsed_cands, key=lambda c: (-c["debate_votes"], c["agent_id"]))[0]

    raw_meas = params.get("measured_observables")
    if raw_meas is None or (isinstance(raw_meas, list) and len(raw_meas) == 0):
        return {
            "status": "ABSTAIN_UNGROUNDED_OR_FAILED_SIMULATOR",
            "abstain_reason": "MISSING_MEASURED_OBSERVABLES_REFUSING_DEBATE_ONLY_CONSENSUS",
            "simulator_grounded": False,
            "debate_only_blocked": True,
            "debate_overruled_truth": False,
            "selected_candidate": None,
            "debate_leader": {
                "agent_id": debate_leader["agent_id"],
                "debate_votes": debate_leader["debate_votes"],
                "vote_share": _round_finite(
                    debate_leader["debate_votes"] / float(total_votes) if total_votes > 0 else 0.0, 6
                ),
            },
            "tolerance": _round_finite(tolerance, 6),
            "candidate_evaluations": [],
        }

    meas = np.asarray(_require_float_list(raw_meas, "measured_observables"), dtype=np.float64)
    obs_dim = meas.size

    if "measurement_sigmas" in params and params["measurement_sigmas"] is not None:
        sigmas = np.asarray(_require_float_list(params["measurement_sigmas"], "measurement_sigmas"), dtype=np.float64)
        if sigmas.size != obs_dim or np.any(sigmas <= 0.0):
            raise ValueError("'measurement_sigmas' must match measured_observables length and be strictly positive")
    else:
        sigmas = np.full(obs_dim, tolerance, dtype=np.float64)

    meas_norm = float(np.linalg.norm(meas))
    evaluations: list[dict[str, Any]] = []
    for c in parsed_cands:
        pred = np.asarray(c["predicted_observables"], dtype=np.float64)
        if pred.size != obs_dim:
            raise ValueError(
                f"Candidate '{c['agent_id']}' predicted_observables length {pred.size} "
                f"does not match measured_observables length {obs_dim}"
            )
        diff = pred - meas
        rmse = math.sqrt(float(np.mean(diff * diff)))
        linf = float(np.max(np.abs(diff)))
        mae = float(np.mean(np.abs(diff)))
        pred_norm = float(np.linalg.norm(pred))
        if pred_norm <= 1e-15 and meas_norm <= 1e-15:
            cos_sim = 1.0
        elif pred_norm <= 1e-15 or meas_norm <= 1e-15:
            cos_sim = 0.0
        else:
            cos_sim = max(-1.0, min(1.0, float(np.dot(pred, meas) / (pred_norm * meas_norm))))
        pearson_r, pearson_def = _pearson_corr(pred, meas)
        chi_sq = float(np.sum((diff / sigmas) ** 2))
        red_chi_sq = chi_sq / float(obs_dim)

        passed = rmse <= tolerance and (max_err_tol is None or linf <= max_err_tol)
        evaluations.append({
            "agent_id": c["agent_id"],
            "proposal": c["proposal"],
            "debate_votes": c["debate_votes"],
            "vote_share": _round_finite(c["debate_votes"] / float(total_votes) if total_votes > 0 else 0.0, 6),
            "simulator_passed": passed,
            "metrics": {
                "l2_rmse": _round_finite(rmse, 6),
                "linf_max_error": _round_finite(linf, 6),
                "mae": _round_finite(mae, 6),
                "cosine_similarity": _round_finite(cos_sim, 6),
                "pearson_r": _round_finite(pearson_r, 6),
                "pearson_defined": pearson_def,
                "residual_chi_square": _round_finite(chi_sq, 6),
                "reduced_chi_square": _round_finite(red_chi_sq, 6),
            },
        })

    eval_by_id = {e["agent_id"]: e for e in evaluations}
    leader_eval = eval_by_id[debate_leader["agent_id"]]

    # Rank strictly by simulator L2 RMSE (then L-inf, then votes, then agent_id)
    evaluations.sort(
        key=lambda e: (
            0 if e["simulator_passed"] else 1,
            e["metrics"]["l2_rmse"],
            e["metrics"]["linf_max_error"],
            -e["debate_votes"],
            e["agent_id"],
        )
    )
    passing = [e for e in evaluations if e["simulator_passed"]]

    if not passing:
        return {
            "status": "ABSTAIN_UNGROUNDED_OR_FAILED_SIMULATOR",
            "abstain_reason": "ALL_CANDIDATES_FAILED_SIMULATOR_TOLERANCE",
            "simulator_grounded": True,
            "debate_only_blocked": True,
            "debate_overruled_truth": False,
            "selected_candidate": None,
            "debate_leader": {
                "agent_id": leader_eval["agent_id"],
                "debate_votes": leader_eval["debate_votes"],
                "simulator_passed": leader_eval["simulator_passed"],
                "l2_rmse": leader_eval["metrics"]["l2_rmse"],
            },
            "tolerance": _round_finite(tolerance, 6),
            "passing_count": 0,
            "total_candidates": len(evaluations),
            "candidate_evaluations": evaluations,
        }

    winner = passing[0]
    debate_overruled_truth = bool(
        not leader_eval["simulator_passed"]
        and winner["debate_votes"] < leader_eval["debate_votes"]
    )
    rmse_improvement = leader_eval["metrics"]["l2_rmse"] - winner["metrics"]["l2_rmse"]

    return {
        "status": "VERIFIED_BY_SIMULATOR",
        "abstain_reason": None,
        "simulator_grounded": True,
        "debate_only_blocked": False,
        "debate_overruled_truth": debate_overruled_truth,
        "selected_candidate": {
            "agent_id": winner["agent_id"],
            "proposal": winner["proposal"],
            "debate_votes": winner["debate_votes"],
            "vote_share": winner["vote_share"],
            "metrics": winner["metrics"],
        },
        "debate_leader": {
            "agent_id": leader_eval["agent_id"],
            "debate_votes": leader_eval["debate_votes"],
            "simulator_passed": leader_eval["simulator_passed"],
            "l2_rmse": leader_eval["metrics"]["l2_rmse"],
        },
        "rmse_reduction_vs_debate_leader": _round_finite(rmse_improvement, 6),
        "tolerance": _round_finite(tolerance, 6),
        "passing_count": len(passing),
        "total_candidates": len(evaluations),
        "candidate_evaluations": evaluations,
    }


# ---------------------------------------------------------------------------
# Action 4: Structance (Shannon's Ruler) + Compressible Math Lemmas +
#           Checkpoint Loss-Drop Contamination Filter
# ---------------------------------------------------------------------------


def _compute_structance(cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = {"dataset_sizes", "info_gains", "log_scale"}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in structance config: {sorted(unknown)}")
    sizes = _require_float_list(cfg.get("dataset_sizes"), "dataset_sizes", min_len=4, max_len=4096)
    gains = _require_float_list(cfg.get("info_gains"), "info_gains", min_len=4, max_len=4096)
    if len(sizes) != len(gains):
        raise ValueError("'dataset_sizes' and 'info_gains' must have the same length")
    if any(s <= 0.0 for s in sizes):
        raise ValueError("'dataset_sizes' values must be strictly positive")
    log_scale = _require_bool(cfg.get("log_scale", False), "log_scale")

    pairs = sorted(zip(sizes, gains), key=lambda p: p[0])
    x_raw = np.array([p[0] for p in pairs], dtype=np.float64)
    x = np.log2(x_raw) if log_scale else x_raw.copy()
    y = np.array([p[1] for p in pairs], dtype=np.float64)
    n = x.size

    if len(set(x.tolist())) < 4:
        raise ValueError("Structance fit requires at least 4 distinct dataset_sizes")

    y_mean = float(np.mean(y))
    sst = float(np.sum((y - y_mean) ** 2))

    # 1. Single-line OLS baseline
    design1 = np.column_stack([np.ones(n, dtype=np.float64), x])
    beta1, _, _, _ = np.linalg.lstsq(design1, y, rcond=None)
    pred1 = design1 @ beta1
    sse1 = float(np.sum((y - pred1) ** 2))
    r2_1 = (1.0 - sse1 / sst) if sst > 1e-18 else 1.0

    # 2. Exact continuous two-regime hinge fit: y = c0 + m1*(x - xk) + (m2 - m1)*max(0, x - xk)
    uniq_x = sorted(set(x.tolist()))
    candidates_xk: list[float] = []
    # Require >= 2 points strictly/weakly on each side of the knot
    for i in range(1, len(uniq_x) - 1):
        xk = uniq_x[i]
        if int(np.sum(x <= xk)) >= 2 and int(np.sum(x >= xk)) >= 2:
            candidates_xk.append(xk)
    for i in range(1, len(uniq_x) - 2):
        mid = 0.5 * (uniq_x[i] + uniq_x[i + 1])
        if int(np.sum(x < mid)) >= 2 and int(np.sum(x > mid)) >= 2:
            candidates_xk.append(mid)

    best_sse = float("inf")
    best_params: tuple[float, float, float, float] | None = None
    for xk in candidates_xk:
        dx = x - xk
        hinge = np.maximum(0.0, dx)
        design2 = np.column_stack([np.ones(n, dtype=np.float64), dx, hinge])
        coef, _, _, _ = np.linalg.lstsq(design2, y, rcond=None)
        pred2 = design2 @ coef
        sse2 = float(np.sum((y - pred2) ** 2))
        if sse2 < best_sse:
            best_sse = sse2
            best_params = (xk, float(coef[0]), float(coef[1]), float(coef[1] + coef[2]))

    if best_params is None:
        raise ValueError("Could not find a valid interior breakpoint for two-regime Structance fit")

    xk_best, yk_best, m1, m2 = best_params
    r2_2 = (1.0 - best_sse / sst) if sst > 1e-18 else 1.0
    r2_gain = max(0.0, r2_2 - r2_1)
    slope_contrast = abs(m1 - m2) / max(abs(m1), abs(m2), 1e-9)
    structance_score = r2_gain * slope_contrast

    denom_f = best_sse / max(1.0, float(n - 4))
    f_stat = min(1e6, ((max(0.0, sse1 - best_sse) / 2.0) / max(denom_f, 1e-12))) if n > 4 else 0.0
    knee_dataset_size = (2.0 ** xk_best) if log_scale else xk_best

    return {
        "n_points": n,
        "log_scale": log_scale,
        "knee_point": {
            "x_axis_value": _round_finite(xk_best, 6),
            "dataset_size": _round_finite(knee_dataset_size, 6),
            "predicted_info_gain": _round_finite(yk_best, 6),
        },
        "m1": _round_finite(m1, 6),
        "m2": _round_finite(m2, 6),
        "single_line_slope": _round_finite(float(beta1[1]), 6),
        "r2_single_line": _round_finite(r2_1, 6),
        "r2_piecewise": _round_finite(r2_2, 6),
        "r2_gain": _round_finite(r2_gain, 6),
        "slope_contrast": _round_finite(slope_contrast, 6),
        "structance_score": _round_finite(structance_score, 6),
        "f_statistic": _round_finite(f_stat, 4),
        "regime_transition_detected": bool(r2_gain > 0.05 and abs(m1 - m2) > 1e-6),
    }


def _count_non_overlapping_subseq(sequences: list[list[str]], pattern: tuple[str, ...]) -> tuple[int, set[int]]:
    plen = len(pattern)
    total = 0
    seq_ids: set[int] = set()
    for s_idx, seq in enumerate(sequences):
        i = 0
        end = len(seq) - plen
        while i <= end:
            if tuple(seq[i : i + plen]) == pattern:
                total += 1
                seq_ids.add(s_idx)
                i += plen
            else:
                i += 1
    return total, seq_ids


def _replace_subseq(sequences: list[list[str]], pattern: tuple[str, ...], token: str) -> list[list[str]]:
    plen = len(pattern)
    updated: list[list[str]] = []
    for seq in sequences:
        out: list[str] = []
        i = 0
        n = len(seq)
        while i < n:
            if i + plen <= n and tuple(seq[i : i + plen]) == pattern:
                out.append(token)
                i += plen
            else:
                out.append(seq[i])
                i += 1
        updated.append(out)
    return updated


def _compute_compressible_lemmas(cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = {"theorems", "edges", "max_lemmas"}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in lemma_dag config: {sorted(unknown)}")

    max_lemmas = _require_int(cfg.get("max_lemmas", 12), "max_lemmas", min_val=1, max_val=64)
    raw_thms = cfg.get("theorems")
    raw_edges = cfg.get("edges")
    if raw_thms is None and raw_edges is None:
        raise ValueError("Provide 'theorems' (list of {id, steps}) and/or 'edges' (list of {parent, child})")

    sequences: list[list[str]] = []
    thm_ids: list[str] = []
    vocab: set[str] = set()

    if raw_thms is not None:
        if not isinstance(raw_thms, list) or not raw_thms:
            raise ValueError("'theorems' must be a non-empty list")
        for idx, t in enumerate(raw_thms):
            if not isinstance(t, dict) or "id" not in t or "steps" not in t:
                raise ValueError(f"theorems[{idx}] must have 'id' and 'steps'")
            tid = _require_str(t["id"], f"theorems[{idx}].id")
            steps = t["steps"]
            if not isinstance(steps, list) or not steps:
                raise ValueError(f"theorems[{tid}].steps must be a non-empty list of strings")
            clean_steps = [_require_str(s, f"theorems[{tid}].steps[{i}]").strip() for i, s in enumerate(steps)]
            thm_ids.append(tid)
            sequences.append(clean_steps)
            vocab.update(clean_steps)

    # Optional explicit DAG edges -> topological step traces per root theorem
    dag_shared_nodes: list[dict[str, Any]] = []
    if raw_edges is not None:
        if not isinstance(raw_edges, list) or not raw_edges:
            raise ValueError("'edges' must be a non-empty list of {parent, child}")
        children_map: dict[str, list[str]] = defaultdict(list)
        parents_map: dict[str, set[str]] = defaultdict(set)
        all_nodes: set[str] = set()
        for idx, edge in enumerate(raw_edges):
            if not isinstance(edge, dict) or "parent" not in edge or "child" not in edge:
                raise ValueError(f"edges[{idx}] must have 'parent' and 'child'")
            p_node = _require_str(edge["parent"], f"edges[{idx}].parent")
            c_node = _require_str(edge["child"], f"edges[{idx}].child")
            children_map[p_node].append(c_node)
            parents_map[c_node].add(p_node)
            all_nodes.add(p_node)
            all_nodes.add(c_node)

        roots = sorted(n for n in all_nodes if not parents_map[n])
        for n in sorted(all_nodes):
            if len(parents_map[n]) >= 2 and n in children_map:
                dag_shared_nodes.append({
                    "node_id": n,
                    "reuse_fan_in": len(parents_map[n]),
                    "subgraph_children": sorted(set(children_map[n])),
                })
        if not sequences and roots:
            # Linearize each root's reachable subgraph deterministically (DFS post-order, cycle-safe)
            for r in roots:
                trace: list[str] = []
                visiting: set[str] = set()
                visited: set[str] = set()

                def _dfs(u: str) -> None:
                    if u in visited or u in visiting:
                        return
                    visiting.add(u)
                    for v in sorted(children_map.get(u, [])):
                        _dfs(v)
                    visiting.discard(u)
                    visited.add(u)
                    if u != r:
                        trace.append(u)

                _dfs(r)
                if trace:
                    thm_ids.append(r)
                    sequences.append(trace)
                    vocab.update(trace)

    raw_length = sum(len(s) for s in sequences)
    if raw_length == 0:
        raise ValueError("Formal dependency DAG contains zero proof steps")

    # Collect all repeated step motifs (length >= 2, occurrences >= 2) before compression
    motif_counts: dict[tuple[str, ...], tuple[int, set[int]]] = {}
    max_pat_len = min(8, max((len(s) for s in sequences), default=2))
    for seq in sequences:
        slen = len(seq)
        for length in range(2, min(max_pat_len, slen) + 1):
            for i in range(slen - length + 1):
                pat = tuple(seq[i : i + length])
                if pat not in motif_counts:
                    cnt, sids = _count_non_overlapping_subseq(sequences, pat)
                    if cnt >= 2:
                        motif_counts[pat] = (cnt, sids)

    # Greedy MDL intermediate-lemma extraction loop
    working = [list(s) for s in sequences]
    extracted_lemmas: list[dict[str, Any]] = []
    definition_overhead = 0

    for lemma_idx in range(1, max_lemmas + 1):
        best_pat: tuple[str, ...] | None = None
        best_savings = 0
        best_cnt = 0
        best_sids: set[int] = set()

        checked: set[tuple[str, ...]] = set()
        for seq in working:
            slen = len(seq)
            for length in range(2, min(max_pat_len, slen) + 1):
                for i in range(slen - length + 1):
                    pat = tuple(seq[i : i + length])
                    if pat in checked:
                        continue
                    checked.add(pat)
                    cnt, sids = _count_non_overlapping_subseq(working, pat)
                    if cnt < 2:
                        continue
                    # Raw cost = cnt * length; Compressed cost = length (def) + cnt (calls)
                    savings = cnt * length - (length + cnt)
                    if savings > best_savings or (
                        savings == best_savings
                        and savings > 0
                        and (best_pat is None or (cnt, length, pat) > (best_cnt, len(best_pat), best_pat))
                    ):
                        best_savings = savings
                        best_pat = pat
                        best_cnt = cnt
                        best_sids = sids

        if best_pat is None or best_savings <= 0:
            break

        lemma_name = f"LEMMA_{lemma_idx}"
        working = _replace_subseq(working, best_pat, lemma_name)
        definition_overhead += len(best_pat)
        extracted_lemmas.append({
            "lemma_id": lemma_name,
            "steps": list(best_pat),
            "length": len(best_pat),
            "occurrences": best_cnt,
            "theorem_ids": [thm_ids[i] for i in sorted(best_sids)],
            "net_token_savings": best_savings,
        })

    compressed_corpus_tokens = sum(len(s) for s in working)
    compressed_total_length = compressed_corpus_tokens + definition_overhead
    tokens_saved = max(0, raw_length - compressed_total_length)
    compression_ratio = tokens_saved / float(raw_length)
    vocab_size = max(2, len(vocab))
    bits_saved = tokens_saved * math.log2(vocab_size)
    est_nll_reduction_nats = compression_ratio * math.log(vocab_size)

    reusable_subchains = [
        {
            "steps": list(pat),
            "occurrences": cnt,
            "theorem_count": len(sids),
        }
        for pat, (cnt, sids) in sorted(
            motif_counts.items(),
            key=lambda kv: (-(kv[1][0] * len(kv[0])), -len(kv[0]), kv[0]),
        )[:16]
    ]

    return {
        "theorems_analyzed": len(sequences),
        "vocabulary_size": vocab_size,
        "raw_description_length": raw_length,
        "compressed_description_length": compressed_total_length,
        "tokens_saved": tokens_saved,
        "compression_ratio": _round_finite(compression_ratio, 6),
        "size_ratio": _round_finite(compressed_total_length / float(raw_length), 6),
        "bits_saved_total": _round_finite(bits_saved, 6),
        "estimated_nll_reduction_nats": _round_finite(est_nll_reduction_nats, 6),
        "extracted_lemmas": extracted_lemmas,
        "reusable_subchains": reusable_subchains,
        "dag_shared_intermediate_nodes": dag_shared_nodes,
    }


def _compute_checkpoint_contamination(cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = {"documents", "z_threshold", "min_relative_drop"}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in checkpoint_losses config: {sorted(unknown)}")

    raw_docs = cfg.get("documents")
    if not isinstance(raw_docs, list) or len(raw_docs) < 3:
        raise ValueError("'documents' must be a list of at least 3 eval document loss trajectories")

    z_thresh = _require_float(cfg.get("z_threshold", 3.0), "z_threshold", min_val=1.0, max_val=20.0)
    min_rel_drop = _require_float(cfg.get("min_relative_drop", 0.25), "min_relative_drop", min_val=0.0, max_val=1.0)

    docs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    n_ckpts: int | None = None

    for idx, d in enumerate(raw_docs):
        if not isinstance(d, dict):
            raise ValueError(f"documents[{idx}] must be an object")
        did = _require_str(d.get("doc_id"), f"documents[{idx}].doc_id")
        if did in seen_ids:
            raise ValueError(f"Duplicate document id: {did!r}")
        seen_ids.add(did)
        losses = _require_float_list(d.get("losses"), f"documents[{did}].losses", min_len=2, max_len=256)
        if any(lv < 0.0 for lv in losses):
            raise ValueError(f"documents[{did}].losses must be non-negative")
        if n_ckpts is None:
            n_ckpts = len(losses)
        elif len(losses) != n_ckpts:
            raise ValueError("All documents must have the same number of checkpoint losses")
        ngram_ov = _require_float(d.get("ngram_overlap", 0.0), f"documents[{did}].ngram_overlap", min_val=0.0, max_val=1.0)
        docs.append({"doc_id": did, "losses": losses, "ngram_overlap": ngram_ov})

    total_drops = np.array([d["losses"][0] - d["losses"][-1] for d in docs], dtype=np.float64)
    step_drops_list: list[float] = []
    sharpest_steps: list[int] = []
    rel_total_drops: list[float] = []
    rel_step_drops: list[float] = []

    for d in docs:
        ls = d["losses"]
        diffs = [ls[t - 1] - ls[t] for t in range(1, len(ls))]
        max_idx = int(np.argmax(diffs))
        max_sd = float(diffs[max_idx])
        step_drops_list.append(max_sd)
        sharpest_steps.append(max_idx + 1)
        rel_total_drops.append((ls[0] - ls[-1]) / max(ls[0], 1e-9))
        rel_step_drops.append(max_sd / max(ls[max_idx], 1e-9))

    step_drops = np.array(step_drops_list, dtype=np.float64)

    def _robust_scale(arr: np.ndarray) -> tuple[float, float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        scale = max(1.4826 * mad, 0.7413 * iqr, 1e-6)
        return med, mad, scale

    med_tot, mad_tot, scale_tot = _robust_scale(total_drops)
    med_step, mad_step, scale_step = _robust_scale(step_drops)

    per_doc: list[dict[str, Any]] = []
    flagged_ids: list[str] = []
    zero_ngram_caught = 0

    for idx, d in enumerate(docs):
        z_tot = float((total_drops[idx] - med_tot) / scale_tot)
        z_step = float((step_drops[idx] - med_step) / scale_step)
        z_comb = max(z_tot, z_step)
        max_rel = max(rel_total_drops[idx], rel_step_drops[idx])
        flagged = bool(z_comb >= z_thresh and max_rel >= min_rel_drop)
        status = "SUSPECTED_CONTAMINATION" if flagged else "CLEAN"
        if flagged:
            flagged_ids.append(d["doc_id"])
            if d["ngram_overlap"] <= 1e-9:
                zero_ngram_caught += 1

        per_doc.append({
            "doc_id": d["doc_id"],
            "status": status,
            "ngram_overlap": _round_finite(d["ngram_overlap"], 6),
            "initial_loss": _round_finite(d["losses"][0], 6),
            "final_loss": _round_finite(d["losses"][-1], 6),
            "total_loss_drop": _round_finite(float(total_drops[idx]), 6),
            "max_step_loss_drop": _round_finite(float(step_drops[idx]), 6),
            "sharpest_drop_checkpoint": sharpest_steps[idx],
            "relative_total_drop": _round_finite(rel_total_drops[idx], 6),
            "relative_step_drop": _round_finite(rel_step_drops[idx], 6),
            "z_score_total": _round_finite(z_tot, 6),
            "z_score_step": _round_finite(z_step, 6),
            "combined_z_score": _round_finite(z_comb, 6),
        })

    per_doc.sort(key=lambda r: (-r["combined_z_score"], r["doc_id"]))
    return {
        "documents_scanned": len(docs),
        "checkpoints_per_doc": n_ckpts,
        "z_threshold": _round_finite(z_thresh, 4),
        "min_relative_drop": _round_finite(min_rel_drop, 4),
        "corpus_stats": {
            "median_total_drop": _round_finite(med_tot, 6),
            "mad_total_drop": _round_finite(mad_tot, 6),
            "median_step_drop": _round_finite(med_step, 6),
            "mad_step_drop": _round_finite(mad_step, 6),
        },
        "flagged_count": len(flagged_ids),
        "flagged_doc_ids": sorted(flagged_ids),
        "zero_ngram_contamination_caught": zero_ngram_caught,
        "document_reports": per_doc,
    }


def _compute_structance_and_lemmas(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "structance",
        "lemma_dag",
        "checkpoint_losses",
        "dataset_sizes",
        "info_gains",
        "log_scale",
        "theorems",
        "edges",
        "documents",
        "z_threshold",
        "min_relative_drop",
    }
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for compute_structance_and_lemmas: {sorted(unknown)}")

    out: dict[str, Any] = {}

    if "structance" in params and params["structance"] is not None:
        if not isinstance(params["structance"], dict):
            raise ValueError("'structance' must be an object")
        out["structance"] = _compute_structance(params["structance"])
    elif "dataset_sizes" in params or "info_gains" in params:
        scfg: dict[str, Any] = {
            "dataset_sizes": params.get("dataset_sizes"),
            "info_gains": params.get("info_gains"),
        }
        if "log_scale" in params:
            scfg["log_scale"] = params["log_scale"]
        out["structance"] = _compute_structance(scfg)

    if "lemma_dag" in params and params["lemma_dag"] is not None:
        if not isinstance(params["lemma_dag"], dict):
            raise ValueError("'lemma_dag' must be an object")
        out["lemma_utility"] = _compute_compressible_lemmas(params["lemma_dag"])
    elif "theorems" in params or "edges" in params:
        lcfg: dict[str, Any] = {}
        if "theorems" in params:
            lcfg["theorems"] = params["theorems"]
        if "edges" in params:
            lcfg["edges"] = params["edges"]
        out["lemma_utility"] = _compute_compressible_lemmas(lcfg)

    if "checkpoint_losses" in params and params["checkpoint_losses"] is not None:
        raw_cl = params["checkpoint_losses"]
        if isinstance(raw_cl, list):
            ccfg: dict[str, Any] = {"documents": raw_cl}
            if "z_threshold" in params:
                ccfg["z_threshold"] = params["z_threshold"]
            if "min_relative_drop" in params:
                ccfg["min_relative_drop"] = params["min_relative_drop"]
            out["contamination_filter"] = _compute_checkpoint_contamination(ccfg)
        elif isinstance(raw_cl, dict):
            out["contamination_filter"] = _compute_checkpoint_contamination(raw_cl)
        else:
            raise ValueError("'checkpoint_losses' must be an object or list of document loss entries")
    elif "documents" in params:
        ccfg2: dict[str, Any] = {"documents": params["documents"]}
        if "z_threshold" in params:
            ccfg2["z_threshold"] = params["z_threshold"]
        if "min_relative_drop" in params:
            ccfg2["min_relative_drop"] = params["min_relative_drop"]
        out["contamination_filter"] = _compute_checkpoint_contamination(ccfg2)

    if not out:
        raise ValueError(
            "Provide at least one of 'structance' (or dataset_sizes+info_gains), "
            "'lemma_dag' (or theorems/edges), or 'checkpoint_losses' (or documents)"
        )
    return out


# ---------------------------------------------------------------------------
# Action 5: Non-Vacuous End-to-End Self-Certification
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    # 1. Refuto semantic-mutation vacuity auditor
    weak_lean = """
    def graphDegeneracy (n : Nat) : Nat := n / 2

    theorem deg_upper (n : Nat) : graphDegeneracy n ≤ n := by
      omega

    theorem vacuous_false (h : False) : graphDegeneracy 5 = 99 := by
      exfalso
      exact h
    """
    refuto_weak = _refuto_mutation_vacuity_audit({"lean_source": weak_lean})

    strong_lean = """
    def doubleVal (n : Nat) : Nat := n + n

    theorem double_three : doubleVal 3 = 6 := by
      unfold doubleVal
      rfl
    """
    refuto_strong = _refuto_mutation_vacuity_audit({"lean_source": strong_lean})

    zero_certs = [
        c
        for c in refuto_weak["mutation_certificates"]
        if c["mutated_def"] == "graphDegeneracy" and c["mutation_kind"] == "collapse_invariant_to_zero"
    ]

    # 2. AIMO problem-level robustness audit (surface-correlated fake probe vs true-signal probe)
    rng = np.random.default_rng(20261223)
    models = ["model_a", "model_b", "model_c"]
    base_records_fake: list[dict[str, Any]] = []
    base_records_real: list[dict[str, Any]] = []

    for p_idx in range(40):
        split = "train" if p_idx < 20 else "unseen"
        pid = f"aimo_p{p_idx:02d}"
        prompt_len = float(120 + (p_idx % 10) * 35)
        padding_chars = float((p_idx % 5) * 80)
        # Problem-level latent difficulty & robustness structure
        surface_z = -0.008 * (prompt_len - 280.0) - 0.005 * (padding_chars - 160.0)
        latent_stability = 1.6 if (p_idx % 2 == 0) else -1.6
        for m_idx, mid in enumerate(models):
            model_shift = (m_idx - 1) * 0.25
            base_prob = 1.0 / (1.0 + math.exp(-(0.9 + 0.5 * surface_z + 0.35 * latent_stability + model_shift)))
            base_ok = bool(rng.random() < base_prob)
            rob_prob = 1.0 / (1.0 + math.exp(-(0.2 + 0.85 * surface_z + 1.55 * latent_stability + model_shift)))
            pert_ok = bool(base_ok and (rng.random() < rob_prob))
            is_rob = 1.0 if (base_ok and pert_ok) else 0.0

            # Surface-only fake probe (purely mirrors prompt_len + padding_chars)
            fake_score = float(surface_z + rng.normal(0.0, 0.05))
            # Genuine whitebox probe (captures true latent stability beyond surface)
            real_score = float(0.4 * surface_z + 1.8 * latent_stability + 1.4 * (is_rob - 0.5) + rng.normal(0.0, 0.25))

            common = {
                "problem_id": pid,
                "model_id": mid,
                "prompt_len": prompt_len,
                "padding_chars": padding_chars,
                "base_correct": base_ok,
                "perturbed_correct": pert_ok,
                "split": split,
            }
            base_records_fake.append({**common, "probe_score": fake_score})
            base_records_real.append({**common, "probe_score": real_score})

    aimo_fake = _aimo_problem_level_robustness_audit({"records": base_records_fake})
    aimo_real = _aimo_problem_level_robustness_audit({"records": base_records_real})

    # 3. Mandatory-simulator debate gate
    sim_candidates = [
        {
            "agent_id": "majority_agent",
            "proposal": "isomer_alpha_wrong_shift",
            "debate_votes": 7,
            "predicted_observables": [12.4, 34.8, 56.1, 78.9],
        },
        {
            "agent_id": "runner_up_agent",
            "proposal": "isomer_beta_close",
            "debate_votes": 3,
            "predicted_observables": [10.8, 30.9, 51.2, 71.5],
        },
        {
            "agent_id": "minority_verified_agent",
            "proposal": "isomer_gamma_true",
            "debate_votes": 1,
            "predicted_observables": [10.02, 29.97, 50.05, 69.98],
        },
    ]
    sim_verified = _mandatory_simulator_debate_gate({
        "candidates": sim_candidates,
        "measured_observables": [10.0, 30.0, 50.0, 70.0],
        "tolerance": 0.15,
    })
    sim_ungrounded = _mandatory_simulator_debate_gate({
        "candidates": sim_candidates,
        "measured_observables": None,
        "tolerance": 0.15,
    })
    sim_all_fail = _mandatory_simulator_debate_gate({
        "candidates": sim_candidates,
        "measured_observables": [10.0, 30.0, 50.0, 70.0],
        "tolerance": 0.005,
    })

    # 4. Structance + Compressible Math Lemmas + Checkpoint Loss-Drop Contamination
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    ys = [0.8 * x if x <= 5.0 else (4.0 + 0.15 * (x - 5.0)) for x in xs]

    shared_lemma = ["normalize_poly", "apply_barrett", "reduce_mod_q"]
    lemma_theorems = [
        {"id": "thm_1", "steps": ["intro_poly", *shared_lemma, "conclude_bound"]},
        {"id": "thm_2", "steps": ["split_ring", *shared_lemma, "ring_close"]},
        {"id": "thm_3", "steps": ["lift_coeff", *shared_lemma, "norm_check"]},
        {"id": "thm_4", "steps": ["induct_deg", *shared_lemma, "qed_step"]},
        {"id": "thm_5", "steps": ["base_case", "rfl_step"]},
    ]

    ckpt_docs = [
        {
            "doc_id": f"clean_doc_{i}",
            "losses": [
                round(2.55 - 0.03 * i, 4),
                round(2.47 - 0.03 * i - 0.004 * i, 4),
                round(2.39 - 0.03 * i - 0.008 * i, 4),
                round(2.31 - 0.03 * i - 0.012 * i, 4),
                round(2.24 - 0.03 * i - 0.015 * i, 4),
            ],
            "ngram_overlap": 0.0,
        }
        for i in range(9)
    ]
    ckpt_docs.append({
        "doc_id": "contaminated_eval_doc",
        "losses": [2.48, 2.40, 2.34, 0.32, 0.28],
        "ngram_overlap": 0.0,
    })

    unified = _compute_structance_and_lemmas({
        "structance": {"dataset_sizes": xs, "info_gains": ys, "log_scale": False},
        "lemma_dag": {"theorems": lemma_theorems},
        "checkpoint_losses": {"documents": ckpt_docs, "z_threshold": 3.0, "min_relative_drop": 0.25},
    })

    st = unified["structance"]
    lu = unified["lemma_utility"]
    cf = unified["contamination_filter"]

    checks = {
        "refuto_catches_unconstrained_zero_def": (
            refuto_weak["defect_detected"] is True
            and len(zero_certs) == 1
            and zero_certs[0]["mutation_survived_suite"] is True
            and "vacuous_false" in refuto_weak["vacuous_theorems"]
        ),
        "refuto_passes_constrained_def": (
            refuto_strong["defect_detected"] is False
            and refuto_strong["verdict"] == "SEMANTICALLY_CONSTRAINED"
        ),
        "aimo_surface_probe_rejected": (
            aimo_fake["verdict"] == "PROBE_NO_VALUE_BEYOND_SURFACE"
            and aimo_fake["unseen_evaluation"]["delta_auc"] <= 0.02
            and aimo_fake["split_integrity"]["problem_split_leakage_detected"] is False
        ),
        "aimo_real_probe_passes_with_positive_delta_auc": (
            aimo_real["verdict"] == "PROBE_ADDS_GENUINE_SIGNAL"
            and aimo_real["unseen_evaluation"]["probe_auc"] > 0.75
            and aimo_real["unseen_evaluation"]["delta_auc"] > 0.10
        ),
        "simulator_gate_catches_debate_overruled_truth": (
            sim_verified["status"] == "VERIFIED_BY_SIMULATOR"
            and sim_verified["selected_candidate"]["agent_id"] == "minority_verified_agent"
            and sim_verified["debate_overruled_truth"] is True
        ),
        "simulator_gate_refuses_ungrounded_and_failed": (
            sim_ungrounded["status"] == "ABSTAIN_UNGROUNDED_OR_FAILED_SIMULATOR"
            and sim_ungrounded["selected_candidate"] is None
            and sim_all_fail["status"] == "ABSTAIN_UNGROUNDED_OR_FAILED_SIMULATOR"
            and sim_all_fail["selected_candidate"] is None
        ),
        "structance_finds_exact_two_regime_knee": (
            abs(st["knee_point"]["dataset_size"] - 5.0) <= 0.51
            and st["m1"] > st["m2"]
            and st["r2_gain"] > 0.05
            and st["structance_score"] > 0.0
        ),
        "compressible_math_lemmas_compress_positively": (
            lu["compression_ratio"] > 0.0
            and lu["estimated_nll_reduction_nats"] > 0.0
            and len(lu["extracted_lemmas"]) >= 1
            and lu["extracted_lemmas"][0]["steps"] == shared_lemma
        ),
        "checkpoint_contamination_catches_zero_ngram_drop": (
            cf["flagged_doc_ids"] == ["contaminated_eval_doc"]
            and cf["zero_ngram_contamination_caught"] == 1
        ),
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "diagnostics": {
            "refuto_weak_unconstrained_ratio": refuto_weak["unconstrained_ratio"],
            "aimo_fake_delta_auc": aimo_fake["unseen_evaluation"]["delta_auc"],
            "aimo_real_delta_auc": aimo_real["unseen_evaluation"]["delta_auc"],
            "aimo_problem_icc": aimo_real["variance_decomposition"]["problem_icc"],
            "sim_winner_rmse": sim_verified["selected_candidate"]["metrics"]["l2_rmse"],
            "structance_knee": st["knee_point"]["dataset_size"],
            "structance_score": st["structance_score"],
            "lemma_compression_ratio": lu["compression_ratio"],
            "contaminated_z_score": cf["document_reports"][0]["combined_z_score"],
        },
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "Formal verification & empirical robustness gate: (1) refuto_mutation_vacuity_audit for Lean 4 "
            "semantic-weakening mutation & vacuity certificates, (2) aimo_problem_level_robustness_audit for "
            "accuracy-floor disentanglement, problem ICC, and surface-baseline ROC-AUC delta, "
            "(3) mandatory_simulator_debate_gate for residual-verified multi-agent gating and ungrounded refusal, "
            "(4) compute_structance_and_lemmas for Shannon's Ruler breakpoint Structance, MDL lemma utility, "
            "and checkpoint loss-drop contamination filtering, (5) self_cert."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "lean_source": {"type": "string"},
                        "definitions": {"type": "array", "items": {"type": "object"}},
                        "theorems": {"type": "array", "items": {"type": "object"}},
                        "records": {"type": "array", "items": {"type": "object"}},
                        "candidates": {"type": "array", "items": {"type": "object"}},
                        "measured_observables": {"type": ["array", "null"], "items": {"type": "number"}},
                        "tolerance": {"type": "number"},
                        "structance": {"type": "object"},
                        "lemma_dag": {"type": "object"},
                        "checkpoint_losses": {"type": ["object", "array"]},
                    },
                },
            },
        },
    },
}


def _execute_action(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError(f"Unknown action {action!r}. Valid actions: {list(_ACTIONS)}")
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    if action == "refuto_mutation_vacuity_audit":
        return _refuto_mutation_vacuity_audit(params)
    if action == "aimo_problem_level_robustness_audit":
        return _aimo_problem_level_robustness_audit(params)
    if action == "mandatory_simulator_debate_gate":
        return _mandatory_simulator_debate_gate(params)
    if action == "compute_structance_and_lemmas":
        return _compute_structance_and_lemmas(params)
    raise ValueError(f"Unhandled action {action!r}")


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed dispatcher matching ExoCore's `rea_behavior.py` contract."""
    try:
        if isinstance(payload, dict) and extra_payload is None:
            action = payload.get("action", "self_cert")
            if "params" in payload:
                if set(payload) - {"action", "params"}:
                    raise ValueError("Do not mix flat arguments with params")
                params = payload["params"]
            else:
                params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = "self_cert" if payload is None else payload
            params = {} if extra_payload is None else extra_payload

        if type(action) is not str or not isinstance(params, dict):
            raise ValueError("Expected an action string and JSON object params")

        _validate_finite_json(params)
        result = _execute_action(action, params)
        _validate_finite_json(result)
        ok_flag = bool(result.get("all_passed", True)) if action == "self_cert" else True
        return {
            "ok": ok_flag,
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": _sha256(result),
        }
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as exc:
        return {"ok": False, "error": str(exc)}
